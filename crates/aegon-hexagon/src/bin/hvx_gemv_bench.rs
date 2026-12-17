//! Bit-exactness & Turbo bandwidth benchmark for Hexagon v75 4-HVX Q4_G32 GEMV.
//! Tests exact Gemma 4 E4B `gate_proj` shape: [10240, 2560] (~14.75 MB).

use std::ffi::c_void;
use std::time::Instant;

use aegon_core::quant::{
    f16_to_f32, q2_g32_scales_offset, q2_g32_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes, quantize_act_q8_g32,
    quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_q2_g32,
};
use aegon_cpu::kernels::{q3_g32_gemv_pool, q4_g32_gemv_pool};
use aegon_cpu::pool::CpuPool;
use aegon_hexagon::fastrpc::{FastRpc, RemoteArg, RemoteBuf};

const UTIMER_HZ: f64 = 19_200_000.0;
const UDMA_CANARY_FLOATS: usize = 64;
const UDMA_CANARY_BITS: u32 = 0xDEAD_BEEF;
const UDMA_MAX_ABS_TOL: f32 = 0.0006;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UdmaProbeTest {
    pass: u64,
    dm_status: u64,
    timeout_flag: u64,
    bytes: u64,
    cycles: u64,
    utimer_ticks: u64,
    mismatch_count: u64,
    first_bad_off: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UdmaProbeReport {
    version: u64,
    overall_pass: u64,
    g_udma_ok_val: u64,
    g_udma_dis_val: u64,
    n_threads: u64,
    vtcm_bytes: u64,
    src_bypass: u64,
    dstate_mask: u64,
    tests: [UdmaProbeTest; 4],
}

#[inline]
fn udma_probe_pattern_byte(idx: u32) -> u8 {
    (((idx.wrapping_mul(2654435761u32)) >> 24) ^ (idx & 0xFF) ^ 0xA5) as u8
}

fn fill_output_with_canary(y_rpc: *mut u8, rows: usize) {
    unsafe {
        let slice = std::slice::from_raw_parts_mut(y_rpc as *mut u32, rows + UDMA_CANARY_FLOATS);
        slice[..rows].fill(0u32);
        slice[rows..].fill(UDMA_CANARY_BITS);
    }
}

fn check_canary(y_rpc: *const u8, rows: usize, label: &str) -> Result<(), Box<dyn std::error::Error>> {
    let slice = unsafe { std::slice::from_raw_parts(y_rpc as *const u32, rows + UDMA_CANARY_FLOATS) };
    for (i, &bits) in slice[rows..].iter().enumerate() {
        if bits != UDMA_CANARY_BITS {
            return Err(format!(
                "OOB write detected after output buffer in {label}: canary[{i}] = 0x{bits:08x} != 0x{UDMA_CANARY_BITS:08x}"
            )
            .into());
        }
    }
    Ok(())
}

fn run_udma_probe_once(
    rpc: &FastRpc,
    handle: u64,
    src_rpc: *mut u8,
    src_bytes: usize,
    flags: u32,
    timeout_ms: u32,
    bw_iters: u32,
    tag: &str,
) -> Result<UdmaProbeReport, Box<dyn std::error::Error>> {
    let params = [flags, timeout_ms, bw_iters, 0u32];
    let mut rep = UdmaProbeReport::default();
    let mut args = [
        RemoteArg {
            buf: RemoteBuf {
                pv: src_rpc.cast(),
                n_len: src_bytes,
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: params.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(&params),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: (&mut rep as *mut UdmaProbeReport).cast(),
                n_len: std::mem::size_of::<UdmaProbeReport>(),
            },
        },
    ];
    rpc.invoke(handle, 20, 2, 1, &mut args)?;
    println!(
        "UDMA Probe [{tag}]: overall_pass={} g_udma_ok={} g_udma_disabled={} threads={} vtcm={:.2} MB src_bypass={}",
        rep.overall_pass,
        rep.g_udma_ok_val,
        rep.g_udma_dis_val,
        rep.n_threads,
        rep.vtcm_bytes as f64 / (1024.0 * 1024.0),
        rep.src_bypass
    );
    let names = [
        "1D-small+chain+dmwait",
        "1D-dmlink            ",
        "2D-strided           ",
        "1D-1MB-DDR->VTCM-BW  ",
    ];
    for (i, t) in rep.tests.iter().enumerate() {
        let secs = t.utimer_ticks as f64 / UTIMER_HZ;
        let gbps = if secs > 0.0 {
            (t.bytes as f64) / secs / 1e9
        } else {
            0.0
        };
        let dstate_all = (rep.dstate_mask >> i) & 1;
        let dstate_any = (rep.dstate_mask >> (4 + i)) & 1;
        let dstate_bits = ((rep.dstate_mask >> (8 + 8 * i)) & 0xff) as u32;
        println!(
            "  [{i}] {}: pass={} dm_status=0x{:08x} timeout={} bytes={} cycles={} time={:.3} ms ({:.2} GB/s) mismatches={} first_bad={} dstate(all={},any={},bits=0x{:02x})",
            names[i],
            t.pass,
            t.dm_status,
            t.timeout_flag,
            t.bytes,
            t.cycles,
            secs * 1e3,
            gbps,
            t.mismatch_count,
            t.first_bad_off,
            dstate_all,
            dstate_any,
            dstate_bits
        );
    }
    Ok(rep)
}

fn run_udma_probe_pair(
    rpc: &FastRpc,
    handle: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== UDMA Hardware Probe (Method 20) ===");
    let probe_bytes = 1024usize * 1024usize;
    let probe_src = rpc.alloc_rpcmem(probe_bytes)?;
    unsafe {
        let dst = std::slice::from_raw_parts_mut(probe_src, probe_bytes);
        for (i, b) in dst.iter_mut().enumerate() {
            *b = udma_probe_pattern_byte(i as u32);
        }
    }
    if let Ok(v) = std::env::var("AEGON_UDMA_PROBE_FLAGS") {
        let f = u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap_or(0);
        let r = run_udma_probe_once(rpc, handle, probe_src, probe_bytes, f, 100u32, 1u32, "staged");
        println!("staged flags=0x{f:x} -> {:?}", r.as_ref().map(|r| (r.tests[0].pass, r.tests[0].dm_status, r.tests[0].timeout_flag, r.tests[0].mismatch_count, r.tests[0].first_bad_off, r.tests[0].utimer_ticks)).map_err(|e| e.to_string()));
        rpc.free_rpcmem(probe_src);
        std::process::exit(0);
    }
    let rep_b1 = run_udma_probe_once(rpc, handle, probe_src, probe_bytes, 0x7u32, 100u32, 16u32, "src_bypass=1")?;
    let rep_b0 = run_udma_probe_once(rpc, handle, probe_src, probe_bytes, 0x0u32, 100u32, 16u32, "src_bypass=0")?;
    rpc.free_rpcmem(probe_src);

    if rep_b1.overall_pass == 0 || rep_b0.overall_pass == 0 {
        return Err(format!(
            "UDMA probe failed: bypass1_pass={} bypass0_pass={} g_udma_disabled={}",
            rep_b1.overall_pass, rep_b0.overall_pass, rep_b0.g_udma_dis_val
        )
        .into());
    }
    Ok(())
}

fn run_udma_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
    let shapes: &[(usize, usize)] = &[
        (10240, 2560),
        (2560, 10240),
        (6144, 1536),
        (1536, 12288),
        (2048, 6144),
        (512, 2048),
    ];
    let iters = 20u32;

    println!("\n=== UDMA Ping-Pong vs l2fetch Benchmark (Q4_G32, Q3_G32, Q2_G32) ===");
    for &(rows, cols) in shapes {
        // Deterministic weights & activations shared across all 3 formats for this shape
        let mut w_f32 = vec![0.0f32; rows * cols];
        for (i, w) in w_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            *w = v * 0.08;
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.13).sin()) * 0.65).collect();

        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; cols / 32];
        let mut xsum = vec![0i32; cols / 32];
        quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);

        let x_rpc = rpc.alloc_rpcmem(cols * 4)?;
        let y_rpc = rpc.alloc_rpcmem((rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_rpc, cols * 4);
        }

        // ---- 1. Q4_G32 (Method 3) ----
        {
            let sc_off = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q4_g32(&w_f32, rows, cols);
            let mut y_ref = vec![0.0f32; rows];
            q4_g32_gemv_pool(pool, &mat, rows, cols, &xq, &xsc, &xsum, &mut y_ref);

            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };

            let mut stats = [0u64; 4];
            let mut run_q4 = |mode: u32, n_it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [rows as u32, cols as u32, sc_off as u32, n_it, 0u32, mode];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 3, 3, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("Q4_G32 [{rows}x{cols}] mode={mode}"))?;
                let s = (stats[1] as f64 / UTIMER_HZ) / n_it as f64;
                let gbps = (stats[2] as f64 / n_it as f64) / s / 1e9;
                Ok((s * 1e3, gbps, stats[3]))
            };

            let _ = run_q4(0, 2)?;
            let (l2_ms, l2_gbps, _) = run_q4(0, iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
            let l2_diff = y_l2
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if l2_diff > UDMA_MAX_ABS_TOL {
                rpc.free_rpcmem(mat_rpc);
                rpc.free_rpcmem(x_rpc);
                rpc.free_rpcmem(y_rpc);
                return Err(format!("Q4_G32 l2fetch [{rows}x{cols}] max_abs_diff={l2_diff:.6} > {UDMA_MAX_ABS_TOL}").into());
            }

            for &(mode, tag) in &[(1u32, "bypass=1"), (2u32, "bypass=0")] {
                let _ = run_q4(mode, 2)?;
                let (u_ms, u_gbps, u_st) = run_q4(mode, iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let speedup = l2_ms / u_ms;
                println!(
                    "Q4_G32 [{rows:>5}x{cols:<5}] {tag}: l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | speedup={speedup:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                );
                if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > UDMA_MAX_ABS_TOL || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "Q4_G32 UDMA {tag} [{rows}x{cols}] FAILED: diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                    )
                    .into());
                }
            }
            rpc.free_rpcmem(mat_rpc);
        }

        // ---- 2. Q3_G32 (Method 19, batch=1) ----
        {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q3_g32(&w_f32, rows, cols);
            let mut y_ref = vec![0.0f32; rows];
            q3_g32_gemv_pool(pool, &mat, rows, cols, &xq, &xsc, &xsum, &mut y_ref);

            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };

            let mut stats = [0u64; 4];
            let mut run_q3 = |mode: u32, n_it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [rows as u32, cols as u32, hi1_off as u32, sc_off as u32, 1u32, n_it, 0u32, mode];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 19, 3, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("Q3_G32 [{rows}x{cols}] mode={mode}"))?;
                let s = (stats[1] as f64 / UTIMER_HZ) / n_it as f64;
                let gbps = (stats[2] as f64 / n_it as f64) / s / 1e9;
                Ok((s * 1e3, gbps, stats[3]))
            };

            let _ = run_q3(0, 2)?;
            let (l2_ms, l2_gbps, _) = run_q3(0, iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
            let l2_diff = y_l2
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if l2_diff > UDMA_MAX_ABS_TOL {
                rpc.free_rpcmem(mat_rpc);
                rpc.free_rpcmem(x_rpc);
                rpc.free_rpcmem(y_rpc);
                return Err(format!("Q3_G32 l2fetch [{rows}x{cols}] max_abs_diff={l2_diff:.6} > {UDMA_MAX_ABS_TOL}").into());
            }

            for &(mode, tag) in &[(1u32, "bypass=1"), (2u32, "bypass=0")] {
                let _ = run_q3(mode, 2)?;
                let (u_ms, u_gbps, u_st) = run_q3(mode, iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let speedup = l2_ms / u_ms;
                println!(
                    "Q3_G32 [{rows:>5}x{cols:<5}] {tag}: l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | speedup={speedup:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                );
                if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > UDMA_MAX_ABS_TOL || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "Q3_G32 UDMA {tag} [{rows}x{cols}] FAILED: diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                    )
                    .into());
                }
            }
            rpc.free_rpcmem(mat_rpc);
        }

        // ---- 3. Q2_G32 (Method 11, extended 6-u32 params) ----
        {
            let sc_off = q2_g32_scales_offset(rows, cols);
            let total = q2_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q2_g32_local(&w_f32, rows, cols);
            let mut y_ref = vec![0.0f32; rows];
            q2_g32_gemv_ref(&mat, rows, cols, &x, &mut y_ref);

            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };

            let mut stats = [0u64; 4];
            let mut run_q2 = |mode: u32, n_it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [rows as u32, cols as u32, sc_off as u32, 0u32, n_it, mode];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 11, 3, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("Q2_G32 [{rows}x{cols}] mode={mode}"))?;
                let s = (stats[1] as f64 / UTIMER_HZ) / n_it as f64;
                let gbps = (stats[2] as f64 / n_it as f64) / s / 1e9;
                Ok((s * 1e3, gbps, stats[3]))
            };

            let _ = run_q2(0, 2)?;
            let (l2_ms, l2_gbps, _) = run_q2(0, iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
            let l2_diff = y_l2
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if l2_diff > UDMA_MAX_ABS_TOL {
                rpc.free_rpcmem(mat_rpc);
                rpc.free_rpcmem(x_rpc);
                rpc.free_rpcmem(y_rpc);
                return Err(format!("Q2_G32 l2fetch [{rows}x{cols}] max_abs_diff={l2_diff:.6} > {UDMA_MAX_ABS_TOL}").into());
            }

            for &(mode, tag) in &[(1u32, "bypass=1"), (2u32, "bypass=0")] {
                let _ = run_q2(mode, 2)?;
                let (u_ms, u_gbps, u_st) = run_q2(mode, iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let speedup = l2_ms / u_ms;
                println!(
                    "Q2_G32 [{rows:>5}x{cols:<5}] {tag}: l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | speedup={speedup:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                );
                if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > UDMA_MAX_ABS_TOL || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "Q2_G32 UDMA {tag} [{rows}x{cols}] FAILED: diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                    )
                    .into());
                }
            }
            rpc.free_rpcmem(mat_rpc);
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_rpc);
    }

    println!("=== ALL UDMA PROBE & GEMV VERIFICATION CHECKS PASSED ===");
    Ok(())
}

#[inline]
fn cpu_glu_act(g: f32, u: f32, is_silu: bool) -> f32 {
    if is_silu {
        (g / (1.0f32 + (-g).exp())) * u
    } else {
        let inner = 0.7978845608f32 * (g + 0.044715f32 * g * g * g);
        0.5f32 * g * (1.0f32 + inner.tanh()) * u
    }
}

fn run_udma_glu_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Gemma4-like (GeGLU) and Qwen-like (SwiGLU) fused gate+up+GLU+quant shapes.
    // All cols are multiples of 512 (valid for both Q4_G32 and Q3_G32) and rows multiples of 32.
    let cases: &[(usize, usize, bool, &str)] = &[
        (6144, 1536, false, "Gemma4-E2B-GeGLU"),
        (10240, 2560, false, "Gemma4-E4B-GeGLU"),
        (6144, 2048, true, "Qwen3.5-2B-SwiGLU"),
        (9216, 2560, true, "Qwen3.5-4B-SwiGLU"),
        (1024, 2048, true, "Qwen4-Shexp-SwiGLU"),
    ];
    let iters = 15u32;

    println!("\n=== UDMA Fused Gate+Up+GLU+Quant Benchmark (Method 21: Q4_G32 & Q3_G32) ===");
    for &(rows, cols, is_silu, label) in cases {
        let mut wg_f32 = vec![0.0f32; rows * cols];
        let mut wu_f32 = vec![0.0f32; rows * cols];
        for i in 0..(rows * cols) {
            let vg = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            let vu = ((i.wrapping_mul(22695477).wrapping_add(1) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            wg_f32[i] = vg * 0.012;
            wu_f32[i] = vu * 0.012;
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.13).sin()) * 0.30).collect();

        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; cols / 32];
        let mut xsum = vec![0i32; cols / 32];
        quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);

        let x_rpc = rpc.alloc_rpcmem(cols * 4)?;
        let y_rpc = rpc.alloc_rpcmem((rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_rpc, cols * 4);
        }

        // ---- 1. Q4_G32 fused GLU+quant (dst_is_q3=0) ----
        {
            let sc_off = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let mg = quantize_matrix_q4_g32(&wg_f32, rows, cols);
            let mu = quantize_matrix_q4_g32(&wu_f32, rows, cols);

            let mut g_ref = vec![0.0f32; rows];
            let mut u_ref = vec![0.0f32; rows];
            q4_g32_gemv_pool(pool, &mg, rows, cols, &xq, &xsc, &xsum, &mut g_ref);
            q4_g32_gemv_pool(pool, &mu, rows, cols, &xq, &xsc, &xsum, &mut u_ref);
            let y_ref: Vec<f32> = g_ref
                .iter()
                .zip(u_ref.iter())
                .map(|(&g, &u)| cpu_glu_act(g, u, is_silu))
                .collect();

            let gate_rpc = rpc.alloc_rpcmem(total)?;
            let up_rpc = rpc.alloc_rpcmem(total)?;
            unsafe {
                std::ptr::copy_nonoverlapping(mg.as_ptr(), gate_rpc, total);
                std::ptr::copy_nonoverlapping(mu.as_ptr(), up_rpc, total);
            }

            let mut stats = [0u64; 4];
            let mut run_glu_q4 = |mode: u32, n_it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [
                    rows as u32,
                    cols as u32,
                    0u32,
                    sc_off as u32,
                    0u32, // is_q3 = 0
                    if is_silu { 1u32 } else { 0u32 },
                    0u32, // dst_is_q3 = 0
                    n_it,
                    mode,
                ];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: gate_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: up_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 21, 4, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("Q4_GLU {label} [{rows}x{cols}] mode={mode}"))?;
                let s = (stats[1] as f64 / UTIMER_HZ) / n_it as f64;
                let gbps = (stats[2] as f64 / n_it as f64) / s / 1e9;
                Ok((s * 1e3, gbps, stats[3]))
            };

            let _ = run_glu_q4(0, 2)?;
            let (l2_ms, l2_gbps, _) = run_glu_q4(0, iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
            let l2_diff = y_l2.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            if l2_diff > UDMA_MAX_ABS_TOL {
                rpc.free_rpcmem(gate_rpc);
                rpc.free_rpcmem(up_rpc);
                rpc.free_rpcmem(x_rpc);
                rpc.free_rpcmem(y_rpc);
                return Err(format!("Q4_GLU l2fetch {label} [{rows}x{cols}] max_abs_diff={l2_diff:.6} > {UDMA_MAX_ABS_TOL}").into());
            }

            for &(mode, tag) in &[(1u32, "bypass=1"), (2u32, "bypass=0")] {
                let _ = run_glu_q4(mode, 2)?;
                let (u_ms, u_gbps, u_st) = run_glu_q4(mode, iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let speedup = l2_ms / u_ms;
                println!(
                    "Q4_GLU {label:<18} [{rows:>5}x{cols:<4}] {tag}: l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | speedup={speedup:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                );
                if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > UDMA_MAX_ABS_TOL || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(gate_rpc);
                    rpc.free_rpcmem(up_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "Q4_GLU UDMA {tag} {label} [{rows}x{cols}] FAILED: diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                    )
                    .into());
                }
            }
            rpc.free_rpcmem(gate_rpc);
            rpc.free_rpcmem(up_rpc);
        }

        // ---- 2. Q3_G32 fused GLU+quant (dst_is_q3=1) ----
        {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            let mg = quantize_matrix_q3_g32(&wg_f32, rows, cols);
            let mu = quantize_matrix_q3_g32(&wu_f32, rows, cols);

            let mut g_ref = vec![0.0f32; rows];
            let mut u_ref = vec![0.0f32; rows];
            q3_g32_gemv_pool(pool, &mg, rows, cols, &xq, &xsc, &xsum, &mut g_ref);
            q3_g32_gemv_pool(pool, &mu, rows, cols, &xq, &xsc, &xsum, &mut u_ref);
            let y_ref: Vec<f32> = g_ref
                .iter()
                .zip(u_ref.iter())
                .map(|(&g, &u)| cpu_glu_act(g, u, is_silu))
                .collect();

            let gate_rpc = rpc.alloc_rpcmem(total)?;
            let up_rpc = rpc.alloc_rpcmem(total)?;
            unsafe {
                std::ptr::copy_nonoverlapping(mg.as_ptr(), gate_rpc, total);
                std::ptr::copy_nonoverlapping(mu.as_ptr(), up_rpc, total);
            }

            let mut stats = [0u64; 4];
            let mut run_glu_q3 = |mode: u32, n_it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [
                    rows as u32,
                    cols as u32,
                    hi1_off as u32,
                    sc_off as u32,
                    1u32, // is_q3 = 1
                    if is_silu { 1u32 } else { 0u32 },
                    1u32, // dst_is_q3 = 1
                    n_it,
                    mode,
                ];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: gate_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: up_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 21, 4, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("Q3_GLU {label} [{rows}x{cols}] mode={mode}"))?;
                let s = (stats[1] as f64 / UTIMER_HZ) / n_it as f64;
                let gbps = (stats[2] as f64 / n_it as f64) / s / 1e9;
                Ok((s * 1e3, gbps, stats[3]))
            };

            let _ = run_glu_q3(0, 2)?;
            let (l2_ms, l2_gbps, _) = run_glu_q3(0, iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
            let l2_diff = y_l2.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            if l2_diff > UDMA_MAX_ABS_TOL {
                rpc.free_rpcmem(gate_rpc);
                rpc.free_rpcmem(up_rpc);
                rpc.free_rpcmem(x_rpc);
                rpc.free_rpcmem(y_rpc);
                return Err(format!("Q3_GLU l2fetch {label} [{rows}x{cols}] max_abs_diff={l2_diff:.6} > {UDMA_MAX_ABS_TOL}").into());
            }

            for &(mode, tag) in &[(1u32, "bypass=1"), (2u32, "bypass=0")] {
                let _ = run_glu_q3(mode, 2)?;
                let (u_ms, u_gbps, u_st) = run_glu_q3(mode, iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let speedup = l2_ms / u_ms;
                println!(
                    "Q3_GLU {label:<18} [{rows:>5}x{cols:<4}] {tag}: l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | speedup={speedup:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                );
                if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > UDMA_MAX_ABS_TOL || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(gate_rpc);
                    rpc.free_rpcmem(up_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "Q3_GLU UDMA {tag} {label} [{rows}x{cols}] FAILED: diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                    )
                    .into());
                }
            }
            rpc.free_rpcmem(gate_rpc);
            rpc.free_rpcmem(up_rpc);
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_rpc);
    }

    println!("=== ALL UDMA FUSED GLU VERIFICATION CHECKS PASSED ===");
    Ok(())
}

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

fn gqa_attn_f32_ref(
    q: &[f32],
    k: &[f32], // head-major [n_kv][kv_cap][hd]
    v: &[f32], // head-major [n_kv][kv_cap][hd]
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    kv_cap: usize,
    is_sliding: bool,
    start_pos: usize,
    seq_len: usize,
    out: &mut [f32],
) {
    let scale = 1.0f32 / (hd as f32).sqrt();
    let gqa = n_heads / n_kv;
    let mut scores = vec![0.0f32; seq_len];
    for h in 0..n_heads {
        let kvh = h / gqa;
        let qh = &q[h * hd..(h + 1) * hd];
        let k_head = &k[kvh * kv_cap * hd..(kvh + 1) * kv_cap * hd];
        let v_head = &v[kvh * kv_cap * hd..(kvh + 1) * kv_cap * hd];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let slot = if is_sliding { (start_pos + t) % kv_cap } else { start_pos + t };
            let ks = &k_head[slot * hd..(slot + 1) * hd];
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += qh[d] * ks[d];
            }
            let sc = dot * scale;
            scores[t] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum_e = 0.0f32;
        for t in 0..seq_len {
            let e = (scores[t] - max_s).exp();
            scores[t] = e;
            sum_e += e;
        }
        let inv_e = 1.0f32 / sum_e;
        let oh = &mut out[h * hd..(h + 1) * hd];
        oh.fill(0.0);
        for t in 0..seq_len {
            let w = scores[t] * inv_e;
            let slot = if is_sliding { (start_pos + t) % kv_cap } else { start_pos + t };
            let vs = &v_head[slot * hd..(slot + 1) * hd];
            for d in 0..hd {
                oh[d] += w * vs[d];
            }
        }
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

    // Dedicated UDMA probe + GEMV (AEGON_BENCH_UDMA=1) and/or fused GLU (AEGON_BENCH_UDMA_GLU=1) mode
    let bench_udma = std::env::var("AEGON_BENCH_UDMA")
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
        .is_some();
    let bench_udma_glu = std::env::var("AEGON_BENCH_UDMA_GLU")
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
        .is_some();
    if bench_udma || bench_udma_glu {
        let pool = CpuPool::new(8);
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            run_udma_probe_pair(&rpc, handle)?;
            if bench_udma {
                run_udma_bench_suite(&rpc, handle, &pool)?;
            }
            if bench_udma_glu {
                run_udma_glu_bench_suite(&rpc, handle, &pool)?;
            }
            Ok(())
        })();
        rpc.close(handle);
        return res;
    }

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

    // Verify single-DRAM-pass B = 2, 3, 4 speculative verify GEMM exactness + zero OOB writes across all shapes!
    for &(v_rows, v_cols, v_label) in &[
        (2560usize, 256usize, "ple_proj-256"),
        (1024usize, 1536usize, "e2b-1536"),
        (1024usize, 2048usize, "blk64-2048"),
        (1024usize, 2560usize, "e4b-2560"),
        (512usize, 9216usize, "qwen35-4b-9216"),
        (512usize, 12288usize, "e2b-double-12288"),
    ] {
        let v_sc_off = q4_g32_scales_offset(v_rows, v_cols);
        let v_total = q4_g32_total_bytes(v_rows, v_cols);
        let mut w_v = vec![0.0f32; v_rows * v_cols];
        for i in 0..w_v.len() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            w_v[i] = v * 0.1;
        }
        let mat_v = quantize_matrix_q4_g32(&w_v, v_rows, v_cols);
        drop(w_v);

        let mat_v_rpc = rpc.alloc_rpcmem(v_total)?;
        unsafe { std::ptr::copy_nonoverlapping(mat_v.as_ptr(), mat_v_rpc, v_total) };

        // 4 DISTINCT token inputs + CPU references
        let mut xs_v = vec![0.0f32; 4 * v_cols];
        let mut refs_v = vec![0.0f32; 4 * v_rows];
        let mut xq_v = vec![0i8; v_cols];
        let mut xsc_v = vec![0.0f32; v_cols / 32];
        let mut xsum_v = vec![0i32; v_cols / 32];
        for t in 0..4 {
            for i in 0..v_cols {
                xs_v[t * v_cols + i] = ((i as f32 * (0.11 + 0.05 * t as f32) + t as f32).sin()) * 0.7;
            }
            let xt = &xs_v[t * v_cols..(t + 1) * v_cols];
            quantize_act_q8_g32(xt, &mut xq_v, &mut xsc_v, &mut xsum_v);
            q4_g32_gemv_pool(&pool, &mat_v, v_rows, v_cols, &xq_v, &xsc_v, &xsum_v, &mut refs_v[t * v_rows..(t + 1) * v_rows]);
        }

        let x_v_rpc = rpc.alloc_rpcmem(4 * v_cols * 4)?;
        let y_v_rpc = rpc.alloc_rpcmem(4 * v_rows * 4)?;
        unsafe { std::ptr::copy_nonoverlapping(xs_v.as_ptr() as *const u8, x_v_rpc, 4 * v_cols * 4) };

        for &vb in &[2usize, 3usize, 4usize] {
            let sentinel = 12345.625f32;
            unsafe {
                let y_all = std::slice::from_raw_parts_mut(y_v_rpc as *mut f32, 4 * v_rows);
                y_all.fill(sentinel);
            }
            let v_params = [v_rows as u32, v_cols as u32, v_sc_off as u32, vb as u32, 0u32, 0u32];
            let mut v_stats = [0u64; 4];
            let mut v_args = [
                RemoteArg { buf: RemoteBuf { pv: mat_v_rpc.cast(), n_len: v_total } },
                RemoteArg { buf: RemoteBuf { pv: x_v_rpc.cast(), n_len: vb * v_cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: v_params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&v_params) } },
                RemoteArg { buf: RemoteBuf { pv: y_v_rpc.cast(), n_len: vb * v_rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: v_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&v_stats) } },
            ];
            rpc.invoke(handle, 10, 3, 2, &mut v_args)?;
            let y_all = unsafe { std::slice::from_raw_parts(y_v_rpc as *const f32, 4 * v_rows) };
            let mut v_diff = 0.0f32;
            for t in 0..vb {
                for r in 0..v_rows {
                    let d = (y_all[t * v_rows + r] - refs_v[t * v_rows + r]).abs();
                    if d > v_diff { v_diff = d; }
                }
            }
            for idx in vb * v_rows..4 * v_rows {
                if y_all[idx] != sentinel {
                    return Err(format!("OOB write detected on {v_label} B={vb} at idx={idx}: got {}", y_all[idx]).into());
                }
            }
            let v_ms = (v_stats[1] as f64 / UTIMER_HZ) * 1e3;
            println!("DSP 4-HVX SpecVerify Q4 GEMM [{v_label}] B={vb} [{v_rows}x{v_cols}]: {v_ms:.3} ms max_diff={v_diff:.6}");
            let tol = 1e-3f32 * ((v_cols as f32 / 2560.0).sqrt()).max(1.0);
            if v_diff >= tol {
                return Err(format!("SpecVerify Q4 GEMM oracle failed on {v_label} B={vb}: max_diff={v_diff:.6} >= {tol:.6}").into());
            }
        }
        rpc.free_rpcmem(mat_v_rpc);
        rpc.free_rpcmem(x_v_rpc);
        rpc.free_rpcmem(y_v_rpc);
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

    // Probe Zero-Shuffle Native FP16 Head-Major GQA Attention (Method 17):
    // Oracle verification vs CPU FP32 reference (must be < 2e-3) + latency & effective GB/s!
    let attn_cases: &[(usize, usize, usize, usize, bool, usize, usize, &str)] = &[
        (8, 2, 256, 1024, false, 0, 1024, "E4B-sliding/Qwen35-2B"),
        (16, 4, 256, 1024, false, 0, 1024, "Qwen35-4B-full"),
        (8, 2, 512, 1024, false, 0, 1024, "Gemma4-E4B-full"),
        (8, 1, 512, 1024, false, 0, 1024, "Gemma4-E2B-full"),
        (8, 2, 256, 512, true, 500, 544, "Gemma4-sliding-wrap"),
    ];
    for &(n_heads, n_kv, hd, seq_len, is_sliding, start_pos, kv_cap, label) in attn_cases {
        let q_len = n_heads * hd;
        let kv_elems = n_kv * kv_cap * hd;
        let mut q_cpu = vec![0.0f32; q_len];
        let mut k_cpu = vec![0.0f32; kv_elems];
        let mut v_cpu = vec![0.0f32; kv_elems];
        for i in 0..q_len {
            let r = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            q_cpu[i] = r * 1.2;
        }
        for i in 0..kv_elems {
            let rk = ((i.wrapping_mul(22695477).wrapping_add(1) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            let rv = ((i.wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            k_cpu[i] = rk * 1.1;
            v_cpu[i] = rv * 0.8;
        }
        // Spike one token per KV head so softmax exercises both sharp peaks and tiny tail weights!
        for kvh in 0..n_kv {
            let peak_slot = if is_sliding { (start_pos + 17) % kv_cap } else { start_pos + 17 };
            let qh = &q_cpu[(kvh * (n_heads / n_kv)) * hd..(kvh * (n_heads / n_kv) + 1) * hd];
            let ks = &mut k_cpu[(kvh * kv_cap + peak_slot) * hd..(kvh * kv_cap + peak_slot + 1) * hd];
            for d in 0..hd {
                ks[d] = qh[d] * 0.7;
            }
        }

        let mut out_ref = vec![0.0f32; q_len];
        gqa_attn_f32_ref(
            &q_cpu, &k_cpu, &v_cpu,
            n_heads, n_kv, hd, kv_cap, is_sliding, start_pos, seq_len,
            &mut out_ref,
        );

        let q_rpc = rpc.alloc_rpcmem(q_len * 4)?;
        let k_rpc = rpc.alloc_rpcmem(kv_elems * 4)?;
        let v_rpc = rpc.alloc_rpcmem(kv_elems * 4)?;
        let out_rpc = rpc.alloc_rpcmem(q_len * 4)?;
        let kv_hf_bytes = 2 * kv_elems * 2;
        let kv_hf_rpc = rpc.alloc_rpcmem(kv_hf_bytes)?;
        unsafe {
            std::ptr::copy_nonoverlapping(q_cpu.as_ptr() as *const u8, q_rpc, q_len * 4);
            std::ptr::copy_nonoverlapping(k_cpu.as_ptr() as *const u8, k_rpc, kv_elems * 4);
            std::ptr::copy_nonoverlapping(v_cpu.as_ptr() as *const u8, v_rpc, kv_elems * 4);
        }

        let warm_p = [
            n_heads as u32, n_kv as u32, hd as u32, seq_len as u32,
            2u32, is_sliding as u32, start_pos as u32, kv_cap as u32,
        ];
        let bench_iters = 50u32;
        let run_p = [
            n_heads as u32, n_kv as u32, hd as u32, seq_len as u32,
            bench_iters, is_sliding as u32, start_pos as u32, kv_cap as u32,
        ];
        let mut a_stats = [0u64; 4];
        let mut a_args = [
            RemoteArg { buf: RemoteBuf { pv: q_rpc.cast(), n_len: q_len * 4 } },
            RemoteArg { buf: RemoteBuf { pv: k_rpc.cast(), n_len: kv_elems * 4 } },
            RemoteArg { buf: RemoteBuf { pv: v_rpc.cast(), n_len: kv_elems * 4 } },
            RemoteArg { buf: RemoteBuf { pv: warm_p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&warm_p) } },
            RemoteArg { buf: RemoteBuf { pv: out_rpc.cast(), n_len: q_len * 4 } },
            RemoteArg { buf: RemoteBuf { pv: kv_hf_rpc.cast(), n_len: kv_hf_bytes } },
            RemoteArg { buf: RemoteBuf { pv: a_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&a_stats) } },
        ];
        rpc.invoke(handle, 17, 4, 3, &mut a_args)?; // warmup

        a_args[3].buf.pv = run_p.as_ptr() as *mut c_void;
        let t_a = Instant::now();
        rpc.invoke(handle, 17, 4, 3, &mut a_args)?;
        let a_wall_ms = t_a.elapsed().as_secs_f64() * 1e3 / bench_iters as f64;
        let a_s = (a_stats[1] as f64 / UTIMER_HZ) / bench_iters as f64;
        let a_gbps = (a_stats[2] as f64 / bench_iters as f64) / a_s / 1e9;
        let a_mhz = if a_stats[1] > 0 {
            (a_stats[0] as f64 / (a_stats[1] as f64 / UTIMER_HZ)) / 1e6
        } else {
            0.0
        };

        let out_dsp = unsafe { std::slice::from_raw_parts(out_rpc as *const f32, q_len) };
        let mut a_max_diff = 0.0f32;
        let mut a_worst = 0usize;
        for i in 0..q_len {
            let d = (out_dsp[i] - out_ref[i]).abs();
            if d > a_max_diff {
                a_max_diff = d;
                a_worst = i;
            }
        }
        println!(
            "DSP 4-HVX FP16 GQA [{label}] (H={n_heads},KV={n_kv},hd={hd},L={seq_len},g_sz={}): {:.3} ms (wall {:.3} ms) -> {a_gbps:.2} GB/s (~{a_mhz:.0} MHz) max_abs_diff={a_max_diff:.6} (worst[{a_worst}]: dsp={} ref={})",
            a_stats[3], a_s * 1e3, a_wall_ms, out_dsp[a_worst], out_ref[a_worst]
        );
        if a_max_diff >= 2e-3 {
            return Err(format!(
                "FP16 GQA oracle failed on {label}: max_abs_diff={a_max_diff:.6} >= 2e-3"
            ).into());
        }

        rpc.free_rpcmem(q_rpc);
        rpc.free_rpcmem(k_rpc);
        rpc.free_rpcmem(v_rpc);
        rpc.free_rpcmem(out_rpc);
        rpc.free_rpcmem(kv_hf_rpc);
    }

    // Probe pure-HVX Q3_G32 GEMV (B=1) + Batched GEMM (B=2, 3, 4, 32) via Method 19 across all target shapes!
    // Oracle verification against aegon_cpu::kernels::q3_g32_gemv_pool (max_abs_diff < 5e-4) + GB/s & GOPS + OOB check!
    let q3_cases: &[(usize, usize, &str)] = &[
        (1024, 1536, "e2b-1536"),
        (1024, 2048, "blk64-2048"),
        (10240, 2560, "e4b-gate-2560"),
        (1536, 6144, "e2b-down-6144"),
        (512, 9216, "qwen35-4b-9216"),
        (2560, 10240, "e4b-down-10240"),
        (1536, 12288, "e2b-double-12288"),
    ];
    for &(q3_rows, q3_cols, q3_label) in q3_cases {
        let q3_hi1_off = q3_g32_hi1_offset(q3_rows, q3_cols);
        let q3_sc_off = q3_g32_scales_offset(q3_rows, q3_cols);
        let q3_total = q3_g32_total_bytes(q3_rows, q3_cols);

        let mut w_q3 = vec![0.0f32; q3_rows * q3_cols];
        for i in 0..w_q3.len() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            w_q3[i] = v * 0.08;
        }
        let mat_q3 = quantize_matrix_q3_g32(&w_q3, q3_rows, q3_cols);
        drop(w_q3);

        // Prepare 32 distinct token inputs + CPU oracle references (first 4 distinct + cycled across 32)
        let max_b = 32usize;
        let mut xs_q3 = vec![0.0f32; max_b * q3_cols];
        let mut refs_q3 = vec![0.0f32; 4 * q3_rows];
        let mut xq_q3 = vec![0i8; q3_cols];
        let mut xsc_q3 = vec![0.0f32; q3_cols / 32];
        let mut xsum_q3 = vec![0i32; q3_cols / 32];
        for t in 0..4 {
            for i in 0..q3_cols {
                xs_q3[t * q3_cols + i] = ((i as f32 * (0.13 + 0.04 * t as f32) + t as f32 * 0.7).sin()) * 0.65;
            }
            let xt = &xs_q3[t * q3_cols..(t + 1) * q3_cols];
            quantize_act_q8_g32(xt, &mut xq_q3, &mut xsc_q3, &mut xsum_q3);
            q3_g32_gemv_pool(
                &pool,
                &mat_q3,
                q3_rows,
                q3_cols,
                &xq_q3,
                &xsc_q3,
                &xsum_q3,
                &mut refs_q3[t * q3_rows..(t + 1) * q3_rows],
            );
        }
        for t in 4..max_b {
            let src_t = t & 3;
            let (left, right) = xs_q3.split_at_mut(t * q3_cols);
            right[..q3_cols].copy_from_slice(&left[src_t * q3_cols..(src_t + 1) * q3_cols]);
        }

        let mat_q3_rpc = rpc.alloc_rpcmem(q3_total)?;
        let x_q3_rpc = rpc.alloc_rpcmem(max_b * q3_cols * 4)?;
        let y_q3_rpc = rpc.alloc_rpcmem(max_b * q3_rows * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat_q3.as_ptr(), mat_q3_rpc, q3_total);
            std::ptr::copy_nonoverlapping(xs_q3.as_ptr() as *const u8, x_q3_rpc, max_b * q3_cols * 4);
        }

        for &qb in &[1usize, 2usize, 3usize, 4usize, 32usize] {
            let sentinel = 98765.25f32;
            if qb <= 4 {
                unsafe {
                    let y_all = std::slice::from_raw_parts_mut(y_q3_rpc as *mut f32, 4 * q3_rows);
                    y_all.fill(sentinel);
                }
            }
            let q3_warm = [
                q3_rows as u32,
                q3_cols as u32,
                q3_hi1_off as u32,
                q3_sc_off as u32,
                qb as u32,
                2u32,
                0u32,
            ];
            let bench_iters = if qb == 1 { 20u32 } else if qb <= 4 { 10u32 } else { 5u32 };
            let q3_run = [
                q3_rows as u32,
                q3_cols as u32,
                q3_hi1_off as u32,
                q3_sc_off as u32,
                qb as u32,
                bench_iters,
                0u32,
            ];
            let mut q3_stats = [0u64; 4];
            let mut q3_args = [
                RemoteArg { buf: RemoteBuf { pv: mat_q3_rpc.cast(), n_len: q3_total } },
                RemoteArg { buf: RemoteBuf { pv: x_q3_rpc.cast(), n_len: qb * q3_cols * 4 } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: q3_warm.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&q3_warm),
                    },
                },
                RemoteArg { buf: RemoteBuf { pv: y_q3_rpc.cast(), n_len: qb * q3_rows * 4 } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: q3_stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&q3_stats),
                    },
                },
            ];
            rpc.invoke(handle, 19, 3, 2, &mut q3_args)?; // warmup

            q3_args[2].buf.pv = q3_run.as_ptr() as *mut c_void;
            let t_q3 = Instant::now();
            rpc.invoke(handle, 19, 3, 2, &mut q3_args)?;
            let wall_ms = t_q3.elapsed().as_secs_f64() * 1e3 / bench_iters as f64;
            let dsp_s = (q3_stats[1] as f64 / UTIMER_HZ) / bench_iters as f64;
            let gbps = (q3_stats[2] as f64 / bench_iters as f64) / dsp_s / 1e9;
            let gops = (2.0 * (q3_rows as f64) * (q3_cols as f64) * (qb as f64)) / dsp_s / 1e9;
            let mhz = if q3_stats[1] > 0 {
                (q3_stats[0] as f64 / (q3_stats[1] as f64 / UTIMER_HZ)) / 1e6
            } else {
                0.0
            };

            let y_all = unsafe { std::slice::from_raw_parts(y_q3_rpc as *const f32, max_b * q3_rows) };
            let mut max_diff = 0.0f32;
            let mut worst_t = 0usize;
            let mut worst_r = 0usize;
            for t in 0..qb {
                let ref_slice = &refs_q3[(t & 3) * q3_rows..((t & 3) + 1) * q3_rows];
                for r in 0..q3_rows {
                    let d = (y_all[t * q3_rows + r] - ref_slice[r]).abs();
                    if d > max_diff {
                        max_diff = d;
                        worst_t = t;
                        worst_r = r;
                    }
                }
            }
            if qb <= 4 {
                for idx in qb * q3_rows..4 * q3_rows {
                    if y_all[idx] != sentinel {
                        return Err(format!(
                            "Q3_G32 OOB write detected on {q3_label} B={qb} at idx={idx}: got {}",
                            y_all[idx]
                        )
                        .into());
                    }
                }
            }
            println!(
                "DSP 4-HVX Q3_G32 [{q3_label}] B={qb:<2} [{q3_rows}x{q3_cols}]: {:.3} ms (wall {:.3} ms) -> {gbps:.2} GB/s, {gops:.1} GOPS (~{mhz:.0} MHz) max_abs_diff={max_diff:.6} (worst[t={worst_t},r={worst_r}]: dsp={} ref={})",
                dsp_s * 1e3,
                wall_ms,
                y_all[worst_t * q3_rows + worst_r],
                refs_q3[(worst_t & 3) * q3_rows + worst_r]
            );
            let q3_tol = 5e-4f32 * ((q3_cols as f32 / 2560.0).sqrt()).max(1.0);
            if max_diff >= q3_tol {
                return Err(format!(
                    "Q3_G32 oracle failed on {q3_label} B={qb}: max_abs_diff={max_diff:.6} >= {q3_tol:.6}"
                )
                .into());
            }
        }

        rpc.free_rpcmem(mat_q3_rpc);
        rpc.free_rpcmem(x_q3_rpc);
        rpc.free_rpcmem(y_q3_rpc);
    }

    rpc.free_rpcmem(mat_rpc);
    rpc.free_rpcmem(x_rpc);
    rpc.free_rpcmem(y_rpc);
    rpc.close(handle);
    Ok(())
}
