//! Bit-exactness & Turbo bandwidth benchmark for Hexagon v75 4-HVX Q4_G32 GEMV.
//! Tests exact Gemma 4 E4B `gate_proj` shape: [10240, 2560] (~14.75 MB).

use std::ffi::c_void;
use std::time::Instant;

use aegon_core::quant::{q4_g32_scales_offset, q4_g32_total_bytes, quantize_act_q8_g32, quantize_matrix_q4_g32};
use aegon_cpu::kernels::q4_g32_gemv_pool;
use aegon_cpu::pool::CpuPool;
use aegon_hexagon::fastrpc::{FastRpc, RemoteArg, RemoteBuf};

const UTIMER_HZ: f64 = 19_200_000.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dsp_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/data/local/tmp/aegon".to_string());

    let rpc = FastRpc::load(Some(&dsp_dir))?;
    rpc.enable_unsigned_pd()?;
    let uri = "file:///libaegon_dsp_skel.so?aegon_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    let handle = rpc.open(uri)?;
    println!("Opened {uri} handle=0x{handle:016x}");

    // Init persistent 4-HVX pool + 8 MB VTCM + Turbo power vote
    let init_params = [4u32, 8u32 * 1024 * 1024];
    let mut init_out = [0u64; 4];
    let mut init_args = [
        RemoteArg {
            buf: RemoteBuf {
                pv: init_params.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(&init_params),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: init_out.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&init_out),
            },
        },
    ];
    rpc.invoke(handle, 2, 1, 1, &mut init_args)?;
    println!(
        "DSP init: status={} vtcm={:.2} MB threads={} power_vote_mask=0x{:x}",
        init_out[0],
        init_out[1] as f64 / (1024.0 * 1024.0),
        init_out[2],
        init_out[3]
    );

    // Prepare exact Gemma 4 E4B `gate_proj` matrix [10240, 2560]
    let rows = 10240usize;
    let cols = 2560usize;
    let sc_off = q4_g32_scales_offset(rows, cols);
    let total = q4_g32_total_bytes(rows, cols);

    let mut w_f32 = vec![0.0f32; rows * cols];
    for i in 0..w_f32.len() {
        let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
        w_f32[i] = v * 0.1;
    }
    let mat_cpu = quantize_matrix_q4_g32(&w_f32, rows, cols);
    drop(w_f32);

    let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.13).sin()) * 0.7).collect();

    // CPU reference
    let mut xq = vec![0i8; cols];
    let mut xsc = vec![0.0f32; cols / 32];
    let mut xsum = vec![0i32; cols / 32];
    quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);
    let mut y_ref = vec![0.0f32; rows];
    let pool = CpuPool::new(8);
    q4_g32_gemv_pool(&pool, &mat_cpu, rows, cols, &xq, &xsc, &xsum, &mut y_ref); // warmup
    let t_cpu = Instant::now();
    for _ in 0..10 {
        q4_g32_gemv_pool(&pool, &mat_cpu, rows, cols, &xq, &xsc, &xsum, &mut y_ref);
    }
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3 / 10.0;
    let cpu_gbps = (total as f64) / (cpu_ms * 1e-3) / 1e9;
    println!("CPU 8T Q4_G32 GEMV [{rows}x{cols}]: {cpu_ms:.3} ms ({cpu_gbps:.2} GB/s)");

    // Copy matrix, x, y into rpcmem
    let mat_rpc = rpc.alloc_rpcmem(total)?;
    let x_rpc = rpc.alloc_rpcmem(cols * 4)?;
    let y_rpc = rpc.alloc_rpcmem(rows * 4)?;
    unsafe {
        std::ptr::copy_nonoverlapping(mat_cpu.as_ptr(), mat_rpc, total);
        std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_rpc, cols * 4);
    }

    let iters = 20u32;
    let params = [rows as u32, cols as u32, sc_off as u32, iters];
    let mut stats = [0u64; 4];
    let mut args = [
        RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
        RemoteArg {
            buf: RemoteBuf {
                pv: params.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(&params),
            },
        },
        RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
        RemoteArg {
            buf: RemoteBuf {
                pv: stats.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&stats),
            },
        },
    ];

    // Warmup
    let warmup_p = [rows as u32, cols as u32, sc_off as u32, 2u32];
    args[2].buf.pv = warmup_p.as_ptr() as *mut c_void;
    rpc.invoke(handle, 3, 3, 2, &mut args)?;

    // Timed run
    args[2].buf.pv = params.as_ptr() as *mut c_void;
    let t_wall = Instant::now();
    rpc.invoke(handle, 3, 3, 2, &mut args)?;
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let y_dsp = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
    let mut max_diff = 0.0f32;
    let mut worst_i = 0usize;
    for i in 0..rows {
        let d = (y_dsp[i] - y_ref[i]).abs();
        if d > max_diff {
            max_diff = d;
            worst_i = i;
        }
    }

    let dsp_s = (stats[1] as f64 / UTIMER_HZ) / iters as f64;
    let dsp_gbps = (stats[2] as f64 / iters as f64) / dsp_s / 1e9;
    let mhz = (stats[0] as f64 / (stats[1] as f64 / UTIMER_HZ)) / 1e6;
    println!(
        "DSP 4-HVX Q4_G32 GEMV [{rows}x{cols}]: {:.3} ms (wall {:.3} ms) -> {dsp_gbps:.2} GB/s (~{mhz:.0} MHz)",
        dsp_s * 1e3,
        wall_ms
    );
    println!(
        "Verification vs CPU oracle: max_abs_diff = {max_diff:.6} (worst row {worst_i}: dsp={} ref={})",
        y_dsp[worst_i], y_ref[worst_i]
    );

    rpc.free_rpcmem(mat_rpc);
    rpc.free_rpcmem(x_rpc);
    rpc.free_rpcmem(y_rpc);
    rpc.close(handle);
    Ok(())
}
