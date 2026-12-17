//! Bit-exactness & Turbo bandwidth benchmark for Hexagon v75 4-HVX Q4_G32 GEMV.
//! Tests exact Gemma 4 E4B `gate_proj` shape: [10240, 2560] (~14.75 MB).

use std::ffi::c_void;
use std::time::Instant;

use aegon_core::quant::{
    f16_to_f32, q2_g32_scales_offset, q2_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
    quantize_act_q8_g32, quantize_matrix_q4_g32, quantize_row_q2_g32,
};
use aegon_cpu::kernels::q4_g32_gemv_pool;
use aegon_cpu::pool::CpuPool;
use aegon_hexagon::fastrpc::{FastRpc, RemoteArg, RemoteBuf};

const UTIMER_HZ: f64 = 19_200_000.0;

fn quantize_matrix_q2_g32_local(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(cols % 32, 0);
    let sc_off = q2_g32_scales_offset(rows, cols);
    let total = q2_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let n_groups = cols / 32;
    let mut sc_tmp = vec![0u16; n_groups];
    for r in 0..rows {
        let row_f32 = &src[r * cols..(r + 1) * cols];
        let qs_row = &mut out[r * (cols / 4)..(r + 1) * (cols / 4)];
        quantize_row_q2_g32(row_f32, qs_row, &mut sc_tmp);
        let sc_dst = &mut out[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2];
        for (g, &h) in sc_tmp.iter().enumerate() {
            let b = h.to_le_bytes();
            sc_dst[g * 2] = b[0];
            sc_dst[g * 2 + 1] = b[1];
        }
    }
    out
}

fn q2_g32_gemv_ref(mat: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let sc_off = q2_g32_scales_offset(rows, cols);
    let n_groups = cols / 32;
    let mut xq = vec![0i8; cols];
    let mut xsc = vec![0.0f32; n_groups];
    let mut xsum = vec![0i32; n_groups];
    quantize_act_q8_g32(x, &mut xq, &mut xsc, &mut xsum);
    for r in 0..rows {
        let qs_row = &mat[r * (cols / 4)..(r + 1) * (cols / 4)];
        let sc_row = &mat[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2];
        let mut acc = 0.0f32;
        for g in 0..n_groups {
            let wsc = f16_to_f32(u16::from_le_bytes([sc_row[g * 2], sc_row[g * 2 + 1]]));
            let mut dot_u2 = 0i32;
            for j in 0..8 {
                let b = qs_row[g * 8 + j];
                dot_u2 += ((b & 3) as i32) * (xq[g * 32 + j] as i32)
                    + (((b >> 2) & 3) as i32) * (xq[g * 32 + j + 8] as i32)
                    + (((b >> 4) & 3) as i32) * (xq[g * 32 + j + 16] as i32)
                    + (((b >> 6) & 3) as i32) * (xq[g * 32 + j + 24] as i32);
            }
            acc += (dot_u2 as f32 - 1.5 * xsum[g] as f32) * wsc * xsc[g];
        }
        out[r] = acc;
    }
}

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

    // Probe Hardware User DMA (Q6_dmstart_A / Q6_R_dmwait -> 8 MB VTCM) vs l2fetch!
    if std::env::var_os("AEGON_BENCH_UDMA").is_some() {
        for &(mode, label) in &[(1u32, "UDMA src_bypass=1"), (2u32, "UDMA src_bypass=0")] {
            unsafe { std::ptr::write_bytes(y_rpc, 0, rows * 4) };
            let udma_warm = [rows as u32, cols as u32, sc_off as u32, 2u32, 0u32, mode];
            let udma_run = [rows as u32, cols as u32, sc_off as u32, iters, 0u32, mode];
            args[2].buf.pv = udma_warm.as_ptr() as *mut c_void;
            args[2].buf.n_len = std::mem::size_of_val(&udma_warm);
            rpc.invoke(handle, 3, 3, 2, &mut args)?;
            args[2].buf.pv = udma_run.as_ptr() as *mut c_void;
            let t_u = Instant::now();
            rpc.invoke(handle, 3, 3, 2, &mut args)?;
            let u_wall_ms = t_u.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let u_s = (stats[1] as f64 / UTIMER_HZ) / iters as f64;
            let u_gbps = (stats[2] as f64 / iters as f64) / u_s / 1e9;
            let u_mhz = (stats[0] as f64 / (stats[1] as f64 / UTIMER_HZ)) / 1e6;
            let mut u_max_diff = 0.0f32;
            for i in 0..rows {
                let d = (y_dsp[i] - y_ref[i]).abs();
                if d > u_max_diff { u_max_diff = d; }
            }
            println!(
                "DSP 4-HVX {label} [{rows}x{cols}]: {:.3} ms (wall {:.3} ms) -> {u_gbps:.2} GB/s (~{u_mhz:.0} MHz) max_diff={u_max_diff:.6} dm_status=0x{:x}",
                u_s * 1e3, u_wall_ms, stats[3]
            );
        }
    }

    // Probe Batched B=32 Q4_G32 GEMM (VTCM-backed prefill throughput in GOPS!)
    {
        let batch = 32usize;
        let x_b_rpc = rpc.alloc_rpcmem(batch * cols * 4)?;
        let y_b_rpc = rpc.alloc_rpcmem(batch * rows * 4)?;
        unsafe {
            let xb = std::slice::from_raw_parts_mut(x_b_rpc as *mut f32, batch * cols);
            for t in 0..batch {
                xb[t * cols..(t + 1) * cols].copy_from_slice(&x);
            }
        }
        let b_params = [rows as u32, cols as u32, sc_off as u32, batch as u32, 0u32, 0u32];
        let mut b_stats = [0u64; 4];
        let mut b_args = [
            RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
            RemoteArg { buf: RemoteBuf { pv: x_b_rpc.cast(), n_len: batch * cols * 4 } },
            RemoteArg { buf: RemoteBuf { pv: b_params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&b_params) } },
            RemoteArg { buf: RemoteBuf { pv: y_b_rpc.cast(), n_len: batch * rows * 4 } },
            RemoteArg { buf: RemoteBuf { pv: b_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&b_stats) } },
        ];
        rpc.invoke(handle, 10, 3, 2, &mut b_args)?; // warmup
        let t_b = Instant::now();
        let b_iters = 10;
        let mut b_ticks = 0u64;
        for _ in 0..b_iters {
            rpc.invoke(handle, 10, 3, 2, &mut b_args)?;
            b_ticks += b_stats[1];
        }
        let b_wall_ms = t_b.elapsed().as_secs_f64() * 1e3 / b_iters as f64;
        let b_s = (b_ticks as f64 / UTIMER_HZ) / b_iters as f64;
        let macs = 2.0 * (rows as f64) * (cols as f64) * (batch as f64);
        let gops = macs / b_s / 1e9;
        let yb = unsafe { std::slice::from_raw_parts(y_b_rpc as *const f32, batch * rows) };
        let mut b_diff = 0.0f32;
        for t in 0..batch {
            for r in 0..rows {
                let d = (yb[t * rows + r] - y_ref[r]).abs();
                if d > b_diff { b_diff = d; }
            }
        }
        println!(
            "DSP 4-HVX Batched Q4 GEMM B={batch} [{rows}x{cols}]: {:.3} ms (wall {:.3} ms) -> {gops:.1} GOPS (max_diff={b_diff:.6})",
            b_s * 1e3, b_wall_ms
        );
        rpc.free_rpcmem(x_b_rpc);
        rpc.free_rpcmem(y_b_rpc);
    }

    // Probe Batched B=32 Q4_G32 GEMM for exact Gemma 4 E2B shape [6144 x 1536]
    {
        let batch = 32usize;
        let e2b_rows = 6144usize;
        let e2b_cols = 1536usize;
        let e2b_sc_off = q4_g32_scales_offset(e2b_rows, e2b_cols);
        let e2b_total = q4_g32_total_bytes(e2b_rows, e2b_cols);

        let mut w_e2b = vec![0.0f32; e2b_rows * e2b_cols];
        for i in 0..w_e2b.len() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            w_e2b[i] = v * 0.1;
        }
        let mat_e2b = quantize_matrix_q4_g32(&w_e2b, e2b_rows, e2b_cols);
        drop(w_e2b);

        let x_e2b: Vec<f32> = (0..e2b_cols).map(|i| ((i as f32 * 0.17).sin()) * 0.7).collect();
        let mut xq_e = vec![0i8; e2b_cols];
        let mut xsc_e = vec![0.0f32; e2b_cols / 32];
        let mut xsum_e = vec![0i32; e2b_cols / 32];
        quantize_act_q8_g32(&x_e2b, &mut xq_e, &mut xsc_e, &mut xsum_e);
        let mut y_ref_e2b = vec![0.0f32; e2b_rows];
        q4_g32_gemv_pool(&pool, &mat_e2b, e2b_rows, e2b_cols, &xq_e, &xsc_e, &xsum_e, &mut y_ref_e2b);

        let mat_e2b_rpc = rpc.alloc_rpcmem(e2b_total)?;
        let x_b_rpc = rpc.alloc_rpcmem(batch * e2b_cols * 4)?;
        let y_b_rpc = rpc.alloc_rpcmem(batch * e2b_rows * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat_e2b.as_ptr(), mat_e2b_rpc, e2b_total);
            let xb = std::slice::from_raw_parts_mut(x_b_rpc as *mut f32, batch * e2b_cols);
            for t in 0..batch {
                xb[t * e2b_cols..(t + 1) * e2b_cols].copy_from_slice(&x_e2b);
            }
        }
        let b_params = [e2b_rows as u32, e2b_cols as u32, e2b_sc_off as u32, batch as u32, 0u32, 0u32];
        let mut b_stats = [0u64; 4];
        let mut b_args = [
            RemoteArg { buf: RemoteBuf { pv: mat_e2b_rpc.cast(), n_len: e2b_total } },
            RemoteArg { buf: RemoteBuf { pv: x_b_rpc.cast(), n_len: batch * e2b_cols * 4 } },
            RemoteArg { buf: RemoteBuf { pv: b_params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&b_params) } },
            RemoteArg { buf: RemoteBuf { pv: y_b_rpc.cast(), n_len: batch * e2b_rows * 4 } },
            RemoteArg { buf: RemoteBuf { pv: b_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&b_stats) } },
        ];
        rpc.invoke(handle, 10, 3, 2, &mut b_args)?; // warmup
        let t_b = Instant::now();
        let b_iters = 10;
        let mut b_ticks = 0u64;
        for _ in 0..b_iters {
            rpc.invoke(handle, 10, 3, 2, &mut b_args)?;
            b_ticks += b_stats[1];
        }
        let b_wall_ms = t_b.elapsed().as_secs_f64() * 1e3 / b_iters as f64;
        let b_s = (b_ticks as f64 / UTIMER_HZ) / b_iters as f64;
        let macs = 2.0 * (e2b_rows as f64) * (e2b_cols as f64) * (batch as f64);
        let gops = macs / b_s / 1e9;
        let yb = unsafe { std::slice::from_raw_parts(y_b_rpc as *const f32, batch * e2b_rows) };
        let mut b_diff = 0.0f32;
        for t in 0..batch {
            for r in 0..e2b_rows {
                let d = (yb[t * e2b_rows + r] - y_ref_e2b[r]).abs();
                if d > b_diff { b_diff = d; }
            }
        }
        println!(
            "DSP 4-HVX Batched Q4 GEMM B={batch} [{e2b_rows}x{e2b_cols}]: {:.3} ms (wall {:.3} ms) -> {gops:.1} GOPS (max_diff={b_diff:.6})",
            b_s * 1e3, b_wall_ms
        );
        rpc.free_rpcmem(mat_e2b_rpc);
        rpc.free_rpcmem(x_b_rpc);
        rpc.free_rpcmem(y_b_rpc);
    }

    // Probe pure-HVX Q2_G32 GEMV (Method 11) for exact Qwen4 MoE shapes [512 x 2048] and [2048 x 512]
    for &(q2_rows, q2_cols) in &[(512usize, 2048usize), (2048usize, 512usize)] {
        let q2_sc_off = q2_g32_scales_offset(q2_rows, q2_cols);
        let q2_total = q2_g32_total_bytes(q2_rows, q2_cols);

        let mut w_q2 = vec![0.0f32; q2_rows * q2_cols];
        for i in 0..w_q2.len() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            w_q2[i] = v * 0.15;
        }
        let mat_q2 = quantize_matrix_q2_g32_local(&w_q2, q2_rows, q2_cols);
        drop(w_q2);

        let x_q2: Vec<f32> = (0..q2_cols).map(|i| ((i as f32 * 0.19).cos()) * 0.8).collect();
        let mut y_ref_q2 = vec![0.0f32; q2_rows];
        q2_g32_gemv_ref(&mat_q2, q2_rows, q2_cols, &x_q2, &mut y_ref_q2);

        let mat_q2_rpc = rpc.alloc_rpcmem(q2_total)?;
        let x_q2_rpc = rpc.alloc_rpcmem(q2_cols * 4)?;
        let y_q2_rpc = rpc.alloc_rpcmem(q2_rows * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat_q2.as_ptr(), mat_q2_rpc, q2_total);
            std::ptr::copy_nonoverlapping(x_q2.as_ptr() as *const u8, x_q2_rpc, q2_cols * 4);
        }

        let q2_params = [q2_rows as u32, q2_cols as u32, q2_sc_off as u32, 0u32];
        let mut q2_stats = [0u64; 4];
        let mut q2_args = [
            RemoteArg { buf: RemoteBuf { pv: mat_q2_rpc.cast(), n_len: q2_total } },
            RemoteArg { buf: RemoteBuf { pv: x_q2_rpc.cast(), n_len: q2_cols * 4 } },
            RemoteArg { buf: RemoteBuf { pv: q2_params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&q2_params) } },
            RemoteArg { buf: RemoteBuf { pv: y_q2_rpc.cast(), n_len: q2_rows * 4 } },
            RemoteArg { buf: RemoteBuf { pv: q2_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&q2_stats) } },
        ];
        rpc.invoke(handle, 11, 3, 2, &mut q2_args)?; // warmup
        let q2_iters = 50usize;
        let mut q2_ticks = 0u64;
        let mut q2_cycles = 0u64;
        let t_q2 = Instant::now();
        for _ in 0..q2_iters {
            rpc.invoke(handle, 11, 3, 2, &mut q2_args)?;
            q2_cycles += q2_stats[0];
            q2_ticks += q2_stats[1];
        }
        let q2_wall_ms = t_q2.elapsed().as_secs_f64() * 1e3 / q2_iters as f64;
        let q2_s = (q2_ticks as f64 / UTIMER_HZ) / q2_iters as f64;
        let q2_gbps = (q2_total as f64) / q2_s / 1e9;
        let q2_mhz = (q2_cycles as f64 / (q2_ticks as f64 / UTIMER_HZ)) / 1e6;

        let y_q2_dsp = unsafe { std::slice::from_raw_parts(y_q2_rpc as *const f32, q2_rows) };
        let mut q2_max_diff = 0.0f32;
        let mut q2_worst_r = 0usize;
        for r in 0..q2_rows {
            let d = (y_q2_dsp[r] - y_ref_q2[r]).abs();
            if d > q2_max_diff {
                q2_max_diff = d;
                q2_worst_r = r;
            }
        }
        println!(
            "DSP 4-HVX Q2_G32 GEMV [{q2_rows}x{q2_cols}]: {:.3} ms (wall {:.3} ms) -> {q2_gbps:.2} GB/s (~{q2_mhz:.0} MHz) max_abs_diff={q2_max_diff:.6} (worst row {q2_worst_r}: dsp={} ref={})",
            q2_s * 1e3, q2_wall_ms, y_q2_dsp[q2_worst_r], y_ref_q2[q2_worst_r]
        );

        rpc.free_rpcmem(mat_q2_rpc);
        rpc.free_rpcmem(x_q2_rpc);
        rpc.free_rpcmem(y_q2_rpc);
    }

    rpc.free_rpcmem(mat_rpc);
    rpc.free_rpcmem(x_rpc);
    rpc.free_rpcmem(y_rpc);
    rpc.close(handle);
    Ok(())
}
