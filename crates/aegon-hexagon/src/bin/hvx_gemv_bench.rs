//! Bit-exactness & Turbo bandwidth benchmark for Hexagon v75 4-HVX Q4_G32 GEMV.
//! Tests exact Gemma 4 E4B `gate_proj` shape: [10240, 2560] (~14.75 MB).

use std::ffi::c_void;
use std::time::Instant;

use aegon_core::quant::{
    f16_to_f32, f32_to_f16, fwht_inplace, q2_g32_scales_offset, q2_g32_total_bytes,
    q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes, quantize_act_q8_g32,
    quantize_matrix_q2_g32, quantize_matrix_q2_g64, quantize_matrix_q3_g32,
    quantize_matrix_q4_g32, quantize_row_q2_g32,
};
use aegon_cpu::kernels::{q2_g32_gemv_pool, q2_g64_gemv_pool, q3_g32_gemv_pool, q4_g32_gemv_pool};
use aegon_cpu::pool::CpuPool;
use aegon_hexagon::fastrpc::{FastRpc, RemoteArg, RemoteBuf};

const UTIMER_HZ: f64 = 19_200_000.0;
const UDMA_CANARY_FLOATS: usize = 64;
const UDMA_CANARY_BITS: u32 = 0xDEAD_BEEF;
const UDMA_MAX_ABS_TOL: f32 = 0.0006;
/// `lm_head` shapes: the l2fetch kernel itself can pass 0.0006 vs CPU; UDMA must still match l2fetch to 1e-6.
const LM_HEAD_CPU_TOL: f32 = 1e-3;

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

fn run_udma_batch_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Real Gemma 4 E2B/E4B & Qwen3.5 2B/4B SpecVerify shapes + odd-row boundary checks
    let cases: &[(usize, usize, &[usize])] = &[
        (10240, 2560, &[2, 3, 4, 8, 16, 32]),
        (2560, 10240, &[2, 3, 4, 8, 16, 32]),
        (6144, 1536,  &[2, 3, 4, 8, 16, 32]),
        (2048, 6144,  &[2, 3, 4, 8, 16, 32]),
        (9216, 2560,  &[2, 3, 4, 8, 16, 32]),
        (2561, 2560,  &[2, 3, 4, 8, 16, 32]),
        (1537, 1536,  &[2, 3, 4, 8, 16, 32]),
    ];
    let max_b = 32usize;
    // The strict tolerance covers SpecVerify (B <= 4) on every shape and all batches on [10240x2560].
    // The wide-batch sweep on the other shapes reaches tokens whose f16-scale rounding in the HVX
    // kernel itself (l2fetch path included, see `l2_cpu`) exceeds 6e-4; UDMA must still match
    // l2fetch exactly there.
    let cpu_tol = |rows: usize, cols: usize, batch: usize| -> f32 {
        if batch <= 4 || (rows, cols) == (10240, 2560) { UDMA_MAX_ABS_TOL } else { 1e-3 }
    };
    let iters_q4 = 10usize;
    let iters_q3 = 10u32;

    println!("\n=== UDMA Ping-Pong vs l2fetch Batched SpecVerify/Prefill GEMM (Q4_G32 & Q3_G32) ===");
    for &(rows, cols, batches) in cases {
        let mut w_f32 = vec![0.0f32; rows * cols];
        for (i, w) in w_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            *w = v * 0.08;
        }
        let mut x_all = vec![0.0f32; max_b * cols];
        for t in 0..max_b {
            for c in 0..cols {
                x_all[t * cols + c] = (((c as f32) * 0.13 + (t as f32) * 0.71).sin()) * 0.65;
            }
        }

        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }

        // ---- 1. Q4_G32 Batched GEMM (Method 10) ----
        {
            let sc_off = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q4_g32(&w_f32, rows, cols);
            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };

            let mat_bytes = total as f64;
            let mut stats = [0u64; 4];

            for &batch in batches {
                let mut y_ref = vec![0.0f32; batch * rows];
                let mut xq = vec![0i8; cols];
                let mut xsc = vec![0.0f32; cols / 32];
                let mut xsum = vec![0i32; cols / 32];
                for t in 0..batch {
                    quantize_act_q8_g32(&x_all[t * cols..(t + 1) * cols], &mut xq, &mut xsc, &mut xsum);
                    q4_g32_gemv_pool(pool, &mat, rows, cols, &xq, &xsc, &xsum, &mut y_ref[t * rows..(t + 1) * rows]);
                }

                let mut run_q4_b = |udma_req: u32, n_it: usize| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                    fill_output_with_canary(y_rpc, batch * rows);
                    let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, 0u32, udma_req];
                    let mut ticks = 0u64;
                    let mut st_acc = 0u64;
                    for _ in 0..n_it {
                        let mut args = [
                            RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                            RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                            RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                            RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: batch * rows * 4 } },
                            RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                        ];
                        rpc.invoke(handle, 10, 3, 2, &mut args)?;
                        ticks += stats[1];
                        st_acc |= stats[3];
                    }
                    check_canary(y_rpc, batch * rows, &format!("Q4_GEMM_B [{rows}x{cols}] B={batch} req={udma_req}"))?;
                    let s = (ticks as f64 / UTIMER_HZ) / n_it as f64;
                    let gbps = mat_bytes / s / 1e9;
                    Ok((s * 1e3, gbps, st_acc))
                };

                let _ = run_q4_b(3, 2)?;
                let (l2_ms, l2_gbps, _) = run_q4_b(3, iters_q4)?;
                let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) }.to_vec();

                let _ = run_q4_b(1, 2)?;
                let (u_ms, u_gbps, u_st) = run_q4_b(1, iters_q4)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) };

                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let l2_cpu = y_l2.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let speedup = l2_ms / u_ms;
                println!(
                    "Q4_GEMM_B [{rows:>5}x{cols:<5}] B={batch:<2}: l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | speedup={speedup:.2}x | diff_cpu={diff_cpu:.6} l2_cpu={l2_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                );
                if diff_cpu > cpu_tol(rows, cols, batch) || diff_l2 > 1e-6 || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "Q4_GEMM_B UDMA [{rows}x{cols}] B={batch} FAILED: diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                    ).into());
                }
            }
            rpc.free_rpcmem(mat_rpc);
        }

        // ---- 2. Q3_G32 Batched GEMM (Method 19, batch>1) ----
        {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q3_g32(&w_f32, rows, cols);
            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };

            let mut stats = [0u64; 4];

            for &batch in batches {
                let mut y_ref = vec![0.0f32; batch * rows];
                let mut xq = vec![0i8; cols];
                let mut xsc = vec![0.0f32; cols / 32];
                let mut xsum = vec![0i32; cols / 32];
                for t in 0..batch {
                    quantize_act_q8_g32(&x_all[t * cols..(t + 1) * cols], &mut xq, &mut xsc, &mut xsum);
                    q3_g32_gemv_pool(pool, &mat, rows, cols, &xq, &xsc, &xsum, &mut y_ref[t * rows..(t + 1) * rows]);
                }

                let mut run_q3_b = |mode: u32, n_it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                    fill_output_with_canary(y_rpc, batch * rows);
                    let p = [rows as u32, cols as u32, hi1_off as u32, sc_off as u32, batch as u32, n_it, 0u32, mode];
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: batch * rows * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    rpc.invoke(handle, 19, 3, 2, &mut args)?;
                    check_canary(y_rpc, batch * rows, &format!("Q3_GEMM_B [{rows}x{cols}] B={batch} mode={mode}"))?;
                    let s = (stats[1] as f64 / UTIMER_HZ) / n_it as f64;
                    let gbps = (stats[2] as f64 / n_it as f64) / s / 1e9;
                    Ok((s * 1e3, gbps, stats[3]))
                };

                let _ = run_q3_b(0, 2)?;
                let (l2_ms, l2_gbps, _) = run_q3_b(0, iters_q3)?;
                let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) }.to_vec();

                let _ = run_q3_b(1, 2)?;
                let (u_ms, u_gbps, u_st) = run_q3_b(1, iters_q3)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) };

                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let l2_cpu = y_l2.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let speedup = l2_ms / u_ms;
                println!(
                    "Q3_GEMM_B [{rows:>5}x{cols:<5}] B={batch:<2}: l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | speedup={speedup:.2}x | diff_cpu={diff_cpu:.6} l2_cpu={l2_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                );
                if diff_cpu > cpu_tol(rows, cols, batch) || diff_l2 > 1e-6 || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "Q3_GEMM_B UDMA [{rows}x{cols}] B={batch} FAILED: diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}"
                    ).into());
                }
            }
            rpc.free_rpcmem(mat_rpc);
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_rpc);
    }

    println!("=== ALL UDMA BATCHED SPECVERIFY/PREFILL VERIFICATION CHECKS PASSED ===");
    Ok(())
}

/// Quantize a synthetic `[rows, cols]` Q4_G32 matrix in small row chunks so large `lm_head`
/// shapes (e.g. `65536 x 2560`) never allocate a 671 MB temporary `Vec<f32>`.
fn quantize_synthetic_q4_g32_chunked(rows: usize, cols: usize) -> Vec<u8> {
    let sc_off = q4_g32_scales_offset(rows, cols);
    let total = q4_g32_total_bytes(rows, cols);
    let mut mat = vec![0u8; total];
    let q_stride = cols / 2;
    let sc_stride = (cols / 32) * 2;
    let chunk_rows = 1024usize;
    let mut w_chunk = vec![0.0f32; chunk_rows.min(rows) * cols];
    let mut r0 = 0usize;
    while r0 < rows {
        let nr = (rows - r0).min(chunk_rows);
        let n_el = nr * cols;
        for local_i in 0..n_el {
            let i = r0 * cols + local_i;
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            w_chunk[local_i] = v * 0.08;
        }
        let sub = quantize_matrix_q4_g32(&w_chunk[..n_el], nr, cols);
        let sub_sc_off = q4_g32_scales_offset(nr, cols);
        mat[r0 * q_stride..(r0 + nr) * q_stride].copy_from_slice(&sub[..nr * q_stride]);
        mat[sc_off + r0 * sc_stride..sc_off + (r0 + nr) * sc_stride]
            .copy_from_slice(&sub[sub_sc_off..sub_sc_off + nr * sc_stride]);
        r0 += nr;
    }
    mat
}

fn run_udma_tile_sweep_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Sweep UDMA tile_rows caps (64/128/256) across Q4/Q3/Q2 GEMV and Q4/Q3 batched GEMM (B=2,4).
    // Production default stays 64; VTCM slot budgets still bound effective tile_rows cleanly.
    let shapes: &[(usize, usize)] = &[
        (6144, 1536),
        (6144, 2048),
        (10240, 2560),
        (2560, 10240),
    ];
    let tile_caps: &[u32] = &[64, 128, 256];
    let gemv_iters = 20u32;
    let batch_iters = 10usize;
    let max_b = 4usize;

    println!("\n=== UDMA Tile-Size Cap Sweep (AEGON_BENCH_UDMA_TILE=1: caps 64 / 128 / 256) ===");
    for &(rows, cols) in shapes {
        let mut w_f32 = vec![0.0f32; rows * cols];
        for (i, w) in w_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            *w = v * 0.08;
        }
        let mut x_all = vec![0.0f32; max_b * cols];
        for t in 0..max_b {
            for c in 0..cols {
                x_all[t * cols + c] = (((c as f32) * 0.13 + (t as f32) * 0.71).sin()) * 0.65;
            }
        }
        let x0 = &x_all[..cols];
        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; cols / 32];
        let mut xsum = vec![0i32; cols / 32];
        quantize_act_q8_g32(x0, &mut xq, &mut xsc, &mut xsum);

        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }

        // ---- 1. Q4_G32 GEMV (Method 3) + Batched B=2,4 (Method 10) ----
        {
            let sc_off = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q4_g32(&w_f32, rows, cols);
            let mut y_ref = vec![0.0f32; rows];
            q4_g32_gemv_pool(pool, &mat, rows, cols, &xq, &xsc, &xsum, &mut y_ref);

            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };
            let mut stats = [0u64; 4];

            let mut run_q4 = |mode: u32, cap: u32, n_it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [rows as u32, cols as u32, sc_off as u32, n_it, 0u32, mode, cap];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 3, 3, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("TILE Q4 [{rows}x{cols}] mode={mode} cap={cap}"))?;
                let s = (stats[1] as f64 / UTIMER_HZ) / n_it as f64;
                let gbps = (stats[2] as f64 / n_it as f64) / s / 1e9;
                Ok((s * 1e3, gbps, stats[3]))
            };

            let _ = run_q4(0, 64, 2)?;
            let (l2_ms, l2_gbps, _) = run_q4(0, 64, gemv_iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
            for &cap in tile_caps {
                let _ = run_q4(1, cap, 2)?;
                let (u_ms, u_gbps, u_st) = run_q4(1, cap, gemv_iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let eff_rows = ((96 * 1024 / (cols / 2)).min(31 * 1024 / ((cols / 32) * 2)).min(cap as usize)) & !1usize;
                println!(
                    "TILE Q4_GEMV   [{rows:>5}x{cols:<5}] cap={cap:<3} (eff={eff_rows:<3}): l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | {:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}",
                    l2_ms / u_ms
                );
                if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > 1e-6 || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!("TILE Q4_GEMV [{rows}x{cols}] cap={cap} FAILED").into());
                }
            }

            for &batch in &[2usize, 4usize] {
                let mut y_ref_b = vec![0.0f32; batch * rows];
                for t in 0..batch {
                    quantize_act_q8_g32(&x_all[t * cols..(t + 1) * cols], &mut xq, &mut xsc, &mut xsum);
                    q4_g32_gemv_pool(pool, &mat, rows, cols, &xq, &xsc, &xsum, &mut y_ref_b[t * rows..(t + 1) * rows]);
                }
                let mat_bytes = total as f64;
                let mut run_q4_b = |udma_req: u32, cap: u32, n_it: usize| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                    fill_output_with_canary(y_rpc, batch * rows);
                    let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, 0u32, udma_req, cap];
                    let mut ticks = 0u64;
                    let mut st_acc = 0u64;
                    for _ in 0..n_it {
                        let mut args = [
                            RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                            RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                            RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                            RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: batch * rows * 4 } },
                            RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                        ];
                        rpc.invoke(handle, 10, 3, 2, &mut args)?;
                        ticks += stats[1];
                        st_acc |= stats[3];
                    }
                    check_canary(y_rpc, batch * rows, &format!("TILE Q4_B{batch} [{rows}x{cols}] req={udma_req} cap={cap}"))?;
                    let s = (ticks as f64 / UTIMER_HZ) / n_it as f64;
                    Ok((s * 1e3, mat_bytes / s / 1e9, st_acc))
                };
                let _ = run_q4_b(3, 64, 2)?;
                let (l2_ms, l2_gbps, _) = run_q4_b(3, 64, batch_iters)?;
                let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) }.to_vec();
                for &cap in tile_caps {
                    let _ = run_q4_b(1, cap, 2)?;
                    let (u_ms, u_gbps, u_st) = run_q4_b(1, cap, batch_iters)?;
                    let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) };
                    let diff_cpu = y_u.iter().zip(y_ref_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                    let sw_flags = (u_st >> 32) as u32;
                    let eff_rows = ((96 * 1024 / (cols / 2)).min(31 * 1024 / ((cols / 32) * 2)).min(cap as usize)) & !1usize;
                    println!(
                        "TILE Q4_B{batch:<5} [{rows:>5}x{cols:<5}] cap={cap:<3} (eff={eff_rows:<3}): l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | {:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}",
                        l2_ms / u_ms
                    );
                    if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > 1e-6 || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                        rpc.free_rpcmem(mat_rpc);
                        rpc.free_rpcmem(x_rpc);
                        rpc.free_rpcmem(y_rpc);
                        return Err(format!("TILE Q4_B{batch} [{rows}x{cols}] cap={cap} FAILED").into());
                    }
                }
            }
            rpc.free_rpcmem(mat_rpc);
        }

        // ---- 2. Q3_G32 GEMV & Batched B=2,4 (Method 19) ----
        {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q3_g32(&w_f32, rows, cols);
            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };
            let mut stats = [0u64; 4];

            for &batch in &[1usize, 2usize, 4usize] {
                let mut y_ref_b = vec![0.0f32; batch * rows];
                for t in 0..batch {
                    quantize_act_q8_g32(&x_all[t * cols..(t + 1) * cols], &mut xq, &mut xsc, &mut xsum);
                    q3_g32_gemv_pool(pool, &mat, rows, cols, &xq, &xsc, &xsum, &mut y_ref_b[t * rows..(t + 1) * rows]);
                }
                let n_it = if batch == 1 { gemv_iters } else { batch_iters as u32 };
                let mut run_q3 = |mode: u32, cap: u32, it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                    fill_output_with_canary(y_rpc, batch * rows);
                    let p = [rows as u32, cols as u32, hi1_off as u32, sc_off as u32, batch as u32, it, 0u32, mode, cap];
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: batch * rows * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    rpc.invoke(handle, 19, 3, 2, &mut args)?;
                    check_canary(y_rpc, batch * rows, &format!("TILE Q3_B{batch} [{rows}x{cols}] mode={mode} cap={cap}"))?;
                    let s = (stats[1] as f64 / UTIMER_HZ) / it as f64;
                    let gbps = (stats[2] as f64 / it as f64) / s / 1e9;
                    Ok((s * 1e3, gbps, stats[3]))
                };
                let _ = run_q3(0, 64, 2)?;
                let (l2_ms, l2_gbps, _) = run_q3(0, 64, n_it)?;
                let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) }.to_vec();
                for &cap in tile_caps {
                    let _ = run_q3(1, cap, 2)?;
                    let (u_ms, u_gbps, u_st) = run_q3(1, cap, n_it)?;
                    let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) };
                    let diff_cpu = y_u.iter().zip(y_ref_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                    let sw_flags = (u_st >> 32) as u32;
                    let eff_rows = ((64 * 1024 / (cols / 4))
                        .min(32 * 1024 / (cols / 8))
                        .min(31 * 1024 / ((cols / 32) * 2))
                        .min(cap as usize))
                        & !1usize;
                    let tag = if batch == 1 { "Q3_GEMV  ".to_string() } else { format!("Q3_B{batch:<5}") };
                    println!(
                        "TILE {tag} [{rows:>5}x{cols:<5}] cap={cap:<3} (eff={eff_rows:<3}): l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | {:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}",
                        l2_ms / u_ms
                    );
                    if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > 1e-6 || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                        rpc.free_rpcmem(mat_rpc);
                        rpc.free_rpcmem(x_rpc);
                        rpc.free_rpcmem(y_rpc);
                        return Err(format!("TILE Q3_B{batch} [{rows}x{cols}] cap={cap} FAILED").into());
                    }
                }
            }
            rpc.free_rpcmem(mat_rpc);
        }

        // ---- 3. Q2_G32 GEMV (Method 11, 7-u32 params) ----
        {
            let sc_off = q2_g32_scales_offset(rows, cols);
            let total = q2_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q2_g32_local(&w_f32, rows, cols);
            let mut y_ref = vec![0.0f32; rows];
            q2_g32_gemv_ref(&mat, rows, cols, x0, &mut y_ref);
            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };
            let mut stats = [0u64; 4];

            let mut run_q2 = |mode: u32, cap: u32, it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [rows as u32, cols as u32, sc_off as u32, 0u32, it, mode, cap];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 11, 3, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("TILE Q2 [{rows}x{cols}] mode={mode} cap={cap}"))?;
                let s = (stats[1] as f64 / UTIMER_HZ) / it as f64;
                let gbps = (stats[2] as f64 / it as f64) / s / 1e9;
                Ok((s * 1e3, gbps, stats[3]))
            };
            let _ = run_q2(0, 64, 2)?;
            let (l2_ms, l2_gbps, _) = run_q2(0, 64, gemv_iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
            for &cap in tile_caps {
                let _ = run_q2(1, cap, 2)?;
                let (u_ms, u_gbps, u_st) = run_q2(1, cap, gemv_iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                let eff_rows = ((96 * 1024 / (cols / 4)).min(31 * 1024 / ((cols / 32) * 2)).min(cap as usize)) & !1usize;
                println!(
                    "TILE Q2_GEMV   [{rows:>5}x{cols:<5}] cap={cap:<3} (eff={eff_rows:<3}): l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | {:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}",
                    l2_ms / u_ms
                );
                if diff_cpu > UDMA_MAX_ABS_TOL || diff_l2 > 1e-6 || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!("TILE Q2_GEMV [{rows}x{cols}] cap={cap} FAILED").into());
                }
            }
            rpc.free_rpcmem(mat_rpc);
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_rpc);
    }

    println!("=== ALL UDMA TILE-SIZE CAP SWEEP CHECKS PASSED ===");
    Ok(())
}

fn run_udma_lm_head_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Large-vocab lm_head shapes (65536 rows x hidden_size 2560/2048/1536):
    // Q4_G32 GEMV (Method 3) + Batched B=1..4 (Method 10), comparing l2fetch vs UDMA (cap=64, 128).
    let shapes: &[(usize, usize)] = &[
        (65536, 2560),
        (65536, 2048),
        (65536, 1536),
    ];
    let max_b = 4usize;
    let gemv_iters = 10u32;
    let batch_iters = 6usize;

    println!("\n=== lm_head Q4_G32 Benchmark (65536 x {{2560, 2048, 1536}}, GEMV & Batched B=1..4) ===");
    for &(rows, cols) in shapes {
        let sc_off = q4_g32_scales_offset(rows, cols);
        let total = q4_g32_total_bytes(rows, cols);
        let mat = quantize_synthetic_q4_g32_chunked(rows, cols);

        let mut x_all = vec![0.0f32; max_b * cols];
        for t in 0..max_b {
            for c in 0..cols {
                x_all[t * cols + c] = (((c as f32) * 0.13 + (t as f32) * 0.71).sin()) * 0.65;
            }
        }

        let mat_rpc = rpc.alloc_rpcmem(total)?;
        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total);
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }

        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; cols / 32];
        let mut xsum = vec![0i32; cols / 32];
        let mut y_ref_all = vec![0.0f32; max_b * rows];
        for t in 0..max_b {
            quantize_act_q8_g32(&x_all[t * cols..(t + 1) * cols], &mut xq, &mut xsc, &mut xsum);
            q4_g32_gemv_pool(pool, &mat, rows, cols, &xq, &xsc, &xsum, &mut y_ref_all[t * rows..(t + 1) * rows]);
        }

        let mat_bytes = total as f64;
        let mut stats = [0u64; 4];

        // ---- 1. Method 3 Q4_G32 GEMV (B=1) ----
        {
            let y_ref = &y_ref_all[..rows];
            let mut run_m3 = |mode: u32, cap: u32, n_it: u32| -> Result<(f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [rows as u32, cols as u32, sc_off as u32, n_it, 0u32, mode, cap];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 3, 3, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("LM_HEAD M3 [{rows}x{cols}] mode={mode} cap={cap}"))?;
                let s = (stats[1] as f64 / UTIMER_HZ) / n_it as f64;
                let gbps = (stats[2] as f64 / n_it as f64) / s / 1e9;
                Ok((s * 1e3, gbps, stats[3]))
            };
            let _ = run_m3(0, 64, 1)?;
            let (l2_ms, l2_gbps, _) = run_m3(0, 64, gemv_iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
            for &(mode, cap, tag) in &[(1u32, 64u32, "byp1/t64"), (1u32, 128u32, "byp1/t128"), (2u32, 64u32, "byp0/t64")] {
                let _ = run_m3(mode, cap, 1)?;
                let (u_ms, u_gbps, u_st) = run_m3(mode, cap, gemv_iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                println!(
                    "LM_HEAD Q4_M3  [{rows}x{cols:<4}] {tag:<9}: l2={l2_ms:.3}ms ({l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms ({u_gbps:>5.2} GB/s) | {:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}",
                    l2_ms / u_ms
                );
                if diff_cpu > LM_HEAD_CPU_TOL || diff_l2 > 1e-6 || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!("LM_HEAD Q4_M3 [{rows}x{cols}] {tag} FAILED").into());
                }
            }
        }

        // ---- 2. Method 10 Q4_G32 Batched GEMM (B=1..4) ----
        for batch in 1..=max_b {
            let y_ref = &y_ref_all[..batch * rows];
            let mut run_m10 = |udma_req: u32, cap: u32, n_it: usize| -> Result<(f64, f64, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, batch * rows);
                let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, 0u32, udma_req, cap];
                let mut ticks = 0u64;
                let mut st_acc = 0u64;
                let t_wall0 = Instant::now();
                for _ in 0..n_it {
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: batch * rows * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    rpc.invoke(handle, 10, 3, 2, &mut args)?;
                    ticks += stats[1];
                    st_acc |= stats[3];
                }
                let wall_ms = (t_wall0.elapsed().as_secs_f64() * 1e3) / n_it as f64;
                check_canary(y_rpc, batch * rows, &format!("LM_HEAD M10 [{rows}x{cols}] B={batch} req={udma_req} cap={cap}"))?;
                let s = (ticks as f64 / UTIMER_HZ) / n_it as f64;
                Ok((s * 1e3, wall_ms, mat_bytes / s / 1e9, st_acc))
            };
            let _ = run_m10(3, 64, 1)?;
            let (l2_ms, l2_wall, l2_gbps, _) = run_m10(3, 64, batch_iters)?;
            let y_l2 = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) }.to_vec();
            for &cap in &[64u32, 128u32] {
                let _ = run_m10(1, cap, 1)?;
                let (u_ms, u_wall, u_gbps, u_st) = run_m10(1, cap, batch_iters)?;
                let y_u = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) };
                let diff_cpu = y_u.iter().zip(y_ref.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let diff_l2 = y_u.iter().zip(y_l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dm_raw = (u_st & 0xFFFF_FFFF) as u32;
                let sw_flags = (u_st >> 32) as u32;
                println!(
                    "LM_HEAD Q4_M10 [{rows}x{cols:<4}] B={batch} t{cap:<3}: l2={l2_ms:.3}ms (wall={l2_wall:.3}ms {l2_gbps:>5.2} GB/s) | udma={u_ms:.3}ms (wall={u_wall:.3}ms {u_gbps:>5.2} GB/s) | {:.2}x | diff_cpu={diff_cpu:.6} diff_l2={diff_l2:.6} dm=0x{dm_raw:08x} fl=0x{sw_flags:x}",
                    l2_ms / u_ms
                );
                if diff_cpu > LM_HEAD_CPU_TOL || diff_l2 > 1e-6 || (sw_flags & 0x7) != 0 || (sw_flags & 0x8) == 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!("LM_HEAD Q4_M10 [{rows}x{cols}] B={batch} t{cap} FAILED").into());
                }
            }
        }

        rpc.free_rpcmem(mat_rpc);
        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_rpc);
    }

    println!("=== ALL LM_HEAD Q4_G32 BENCHMARK CHECKS PASSED ===");
    Ok(())
}

fn compare_bits_exact(got: &[f32], exp: &[f32]) -> (usize, usize, u32, u32, f32) {
    let mut mismatches = 0usize;
    let mut first_idx = 0usize;
    let mut first_got = 0u32;
    let mut first_exp = 0u32;
    let mut max_abs = 0.0f32;
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        let gb = g.to_bits();
        let eb = e.to_bits();
        let d = (g - e).abs();
        if d > max_abs || d.is_nan() {
            max_abs = d;
        }
        if gb != eb {
            if mismatches == 0 {
                first_idx = i;
                first_got = gb;
                first_exp = eb;
            }
            mismatches += 1;
        }
    }
    (mismatches, first_idx, first_got, first_exp, max_abs)
}

/// Real-silicon bit-for-bit verification of batched GEMM (B=2, 3, 4) against single-row GEMV
/// across Q4_G32 and Q3_G32, both UDMA (bypass=1, bypass=0) and l2fetch, on all 4 dense model
/// shapes plus odd row tails and PLE cols=256 shapes.
fn run_verify_batch_exact_suite(
    rpc: &FastRpc,
    handle: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    // (label, rows, cols, run_q3)
    let shapes: &[(&str, usize, usize, bool)] = &[
        // Dense model FFN & attention shapes (Gemma 4 E2B/E4B, Qwen3.5-2B/4B)
        ("E4B_gate",  10240,  2560, true),
        ("E4B_down",   2560, 10240, true),
        ("E2B_gate",   6144,  1536, true),
        ("E2B_down",   1536,  6144, true),
        ("Q2B_gate",   6144,  2048, true),
        ("Q2B_down",   2048,  6144, true),
        ("Q4B_gate",   9216,  2560, true),
        ("Q4B_down",   2560,  9216, true),
        ("E4B_attn",   2048,  2560, true),
        ("Q4B_attnQ",  4096,  2560, true),
        ("Q4B_attnO",  2560,  4096, true),
        ("E2B_attnKV",  512,  1536, true),
        ("Q2B_attn",   2560,  2048, true),
        // Odd row tails across all rem_hvx dispatch paths
        ("odd_2560",     17,  2560, true),
        ("odd_1536",     33,  1536, true),
        ("odd_9216",     17,  9216, true),
        ("odd_6144",     17,  6144, true),
        ("odd_10240",    17, 10240, true),
        ("odd_512",      17,   512, true),
        // Gemma 4 PLE cols=256 shapes (Q4_G32 only)
        ("E2B_ple",    1536,   256, false),
        ("E4B_ple",    2560,   256, false),
        ("odd_256",      17,   256, false),
        // Qwen4-35B-A3B MoE dense trunk & shared-expert Q4_G32 shapes (incl. cols=512 & cols=256)
        ("Q4M_hcDn",    260,  8192, false),
        ("Q4M_hcUp",   8192,   256, false),
        ("Q4M_shDn",   2048,   512, false),
        ("Q4M_shGU",    512,  2048, false),
        ("Q4M_qkvG",  12288,  2048, false),
        ("Q4M_ssmO",   2048,  4096, false),
    ];
    let max_b = 4usize;

    println!("\n=== Bit-for-Bit Batched (B=2,3,4) vs Single-Row (B=1) Verification (Q4_G32 & Q3_G32, UDMA & l2fetch) ===");
    for &(label, rows, cols, run_q3) in shapes {
        let mut w_f32 = vec![0.0f32; rows * cols];
        for (i, w) in w_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            *w = v * 0.09;
        }
        let mut x_all = vec![0.0f32; max_b * cols];
        for t in 0..max_b {
            for c in 0..cols {
                x_all[t * cols + c] =
                    (((c as f32) * (0.11 + 0.03 * t as f32) + (t as f32) * 0.73).sin()) * 0.75
                        + (((c as f32) * 0.05 - (t as f32) * 0.29).cos()) * 0.25;
            }
        }

        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }

        let bench_iters = if rows >= 2048 && cols >= 1536 { 10u32 } else { 3u32 };

        // ---- 1. Q4_G32: Method 3 (single-row) vs Method 10 (batched B=2,3,4) ----
        {
            let sc_off = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q4_g32(&w_f32, rows, cols);
            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };
            let mut stats = [0u64; 4];

            let mut run_q4_m3 = |t: usize, mode: u32, n_it: u32| -> Result<(Vec<f32>, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, rows);
                let p = [rows as u32, cols as u32, sc_off as u32, n_it, 0u32, mode];
                let x_ptr = unsafe { x_rpc.add(t * cols * 4) };
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_ptr.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 3, 3, 2, &mut args)?;
                check_canary(y_rpc, rows, &format!("EXACT Q4 M3 [{label}] t={t} mode={mode}"))?;
                let y = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, rows) }.to_vec();
                let ms = ((stats[1] as f64 / UTIMER_HZ) / n_it as f64) * 1e3;
                Ok((y, ms, stats[3]))
            };

            let mut y_ref_b1 = vec![0.0f32; max_b * rows];
            let mut b1_l2_ms = 0.0f64;
            let mut b1_udma_ms = 0.0f64;
            for t in 0..max_b {
                let it = if t == 0 { bench_iters } else { 1 };
                if t == 0 {
                    let _ = run_q4_m3(0, 0, 1)?;
                    let _ = run_q4_m3(0, 1, 1)?;
                }
                let (yl2, l2_ms, _) = run_q4_m3(t, 0, it)?;
                let (yu, u_ms, u_st) = run_q4_m3(t, 1, it)?;
                if t == 0 {
                    b1_l2_ms = l2_ms;
                    b1_udma_ms = u_ms;
                }
                let sw_flags = (u_st >> 32) as u32;
                let (mm, idx, gb, eb, mad) = compare_bits_exact(&yu, &yl2);
                if mm != 0 || (sw_flags & 0x7) != 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "EXACT Q4 M3 B=1 UDMA vs l2fetch [{label} {rows}x{cols}] t={t} FAILED: bit_mismatches={mm} first_idx={idx} got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e} fl=0x{sw_flags:x}"
                    ).into());
                }
                y_ref_b1[t * rows..(t + 1) * rows].copy_from_slice(&yl2);
            }

            let mut run_q4_m10 = |batch: usize, udma_req: u32, n_it: u32| -> Result<(Vec<f32>, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, batch * rows);
                let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, 0u32, udma_req];
                let mut ticks = 0u64;
                let mut st_acc = 0u64;
                for _ in 0..n_it {
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: batch * rows * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    rpc.invoke(handle, 10, 3, 2, &mut args)?;
                    ticks += stats[1];
                    st_acc |= stats[3];
                }
                check_canary(y_rpc, batch * rows, &format!("EXACT Q4 M10 [{label}] B={batch} req={udma_req}"))?;
                let y = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) }.to_vec();
                let ms = ((ticks as f64 / UTIMER_HZ) / n_it as f64) * 1e3;
                Ok((y, ms, st_acc))
            };

            let mut line = format!(
                "EXACT Q4_G32 [{label:<10} {rows:>5}x{cols:<5}] B1(l2={b1_l2_ms:.3}ms udma={b1_udma_ms:.3}ms)"
            );
            for batch in 2..=max_b {
                let ref_slice = &y_ref_b1[..batch * rows];
                let _ = run_q4_m10(batch, 3, 1)?;
                let (y_l2, l2_ms, _) = run_q4_m10(batch, 3, bench_iters)?;
                let (mm_l2, idx, gb, eb, mad) = compare_bits_exact(&y_l2, ref_slice);
                if mm_l2 != 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "EXACT Q4 M10 l2fetch [{label} {rows}x{cols}] B={batch} FAILED: bit_mismatches={mm_l2} first_idx={idx} (t={},r={}) got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e}",
                        idx / rows, idx % rows
                    ).into());
                }
                let mut u1_ms_val = 0.0f64;
                for &(req, tag) in &[(1u32, "udma_byp1"), (2u32, "udma_byp0")] {
                    let _ = run_q4_m10(batch, req, 1)?;
                    let (y_u, u_ms, u_st) = run_q4_m10(batch, req, bench_iters)?;
                    if req == 1 {
                        u1_ms_val = u_ms;
                    }
                    let sw_flags = (u_st >> 32) as u32;
                    let (mm_u, idx, gb, eb, mad) = compare_bits_exact(&y_u, ref_slice);
                    if mm_u != 0 || (sw_flags & 0x7) != 0 {
                        rpc.free_rpcmem(mat_rpc);
                        rpc.free_rpcmem(x_rpc);
                        rpc.free_rpcmem(y_rpc);
                        return Err(format!(
                            "EXACT Q4 M10 {tag} [{label} {rows}x{cols}] B={batch} FAILED: bit_mismatches={mm_u} first_idx={idx} (t={},r={}) got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e} fl=0x{sw_flags:x}",
                            idx / rows, idx % rows
                        ).into());
                    }
                }
                line.push_str(&format!(
                    " | B{batch}(l2={l2_ms:.3}ms u={u1_ms_val:.3}ms {:.2}x 0-bit)",
                    u1_ms_val / b1_udma_ms.max(1e-9)
                ));
            }
            println!("{line}");
            rpc.free_rpcmem(mat_rpc);
        }

        // ---- 2. Q3_G32: Method 19 B=1 (single-row) vs Method 19 B=2,3,4 ----
        if run_q3 {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            let mat = quantize_matrix_q3_g32(&w_f32, rows, cols);
            let mat_rpc = rpc.alloc_rpcmem(total)?;
            unsafe { std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total) };
            let mut stats = [0u64; 4];

            let mut run_q3_m19 = |t_off: usize, batch: usize, mode: u32, n_it: u32| -> Result<(Vec<f32>, f64, u64), Box<dyn std::error::Error>> {
                fill_output_with_canary(y_rpc, batch * rows);
                let p = [rows as u32, cols as u32, hi1_off as u32, sc_off as u32, batch as u32, n_it, 0u32, mode];
                let x_ptr = unsafe { x_rpc.add(t_off * cols * 4) };
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                    RemoteArg { buf: RemoteBuf { pv: x_ptr.cast(), n_len: batch * cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: batch * rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 19, 3, 2, &mut args)?;
                check_canary(y_rpc, batch * rows, &format!("EXACT Q3 M19 [{label}] B={batch} mode={mode}"))?;
                let y = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) }.to_vec();
                let ms = ((stats[1] as f64 / UTIMER_HZ) / n_it as f64) * 1e3;
                Ok((y, ms, stats[3]))
            };

            let mut y_ref_b1 = vec![0.0f32; max_b * rows];
            let mut b1_l2_ms = 0.0f64;
            let mut b1_udma_ms = 0.0f64;
            for t in 0..max_b {
                let it = if t == 0 { bench_iters } else { 1 };
                if t == 0 {
                    let _ = run_q3_m19(0, 1, 0, 1)?;
                    let _ = run_q3_m19(0, 1, 1, 1)?;
                }
                let (yl2, l2_ms, _) = run_q3_m19(t, 1, 0, it)?;
                let (yu, u_ms, u_st) = run_q3_m19(t, 1, 1, it)?;
                if t == 0 {
                    b1_l2_ms = l2_ms;
                    b1_udma_ms = u_ms;
                }
                let sw_flags = (u_st >> 32) as u32;
                let (mm, idx, gb, eb, mad) = compare_bits_exact(&yu, &yl2);
                if mm != 0 || (sw_flags & 0x7) != 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "EXACT Q3 M19 B=1 UDMA vs l2fetch [{label} {rows}x{cols}] t={t} FAILED: bit_mismatches={mm} first_idx={idx} got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e} fl=0x{sw_flags:x}"
                    ).into());
                }
                y_ref_b1[t * rows..(t + 1) * rows].copy_from_slice(&yl2);
            }

            let mut line = format!(
                "EXACT Q3_G32 [{label:<10} {rows:>5}x{cols:<5}] B1(l2={b1_l2_ms:.3}ms udma={b1_udma_ms:.3}ms)"
            );
            for batch in 2..=max_b {
                let ref_slice = &y_ref_b1[..batch * rows];
                let _ = run_q3_m19(0, batch, 0, 1)?;
                let (y_l2, l2_ms, _) = run_q3_m19(0, batch, 0, bench_iters)?;
                let (mm_l2, idx, gb, eb, mad) = compare_bits_exact(&y_l2, ref_slice);
                if mm_l2 != 0 {
                    rpc.free_rpcmem(mat_rpc);
                    rpc.free_rpcmem(x_rpc);
                    rpc.free_rpcmem(y_rpc);
                    return Err(format!(
                        "EXACT Q3 M19 l2fetch [{label} {rows}x{cols}] B={batch} FAILED: bit_mismatches={mm_l2} first_idx={idx} (t={},r={}) got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e}",
                        idx / rows, idx % rows
                    ).into());
                }
                let mut u1_ms_val = 0.0f64;
                for &(mode, tag) in &[(1u32, "udma_byp1"), (2u32, "udma_byp0")] {
                    let _ = run_q3_m19(0, batch, mode, 1)?;
                    let (y_u, u_ms, u_st) = run_q3_m19(0, batch, mode, bench_iters)?;
                    if mode == 1 {
                        u1_ms_val = u_ms;
                    }
                    let sw_flags = (u_st >> 32) as u32;
                    let (mm_u, idx, gb, eb, mad) = compare_bits_exact(&y_u, ref_slice);
                    if mm_u != 0 || (sw_flags & 0x7) != 0 {
                        rpc.free_rpcmem(mat_rpc);
                        rpc.free_rpcmem(x_rpc);
                        rpc.free_rpcmem(y_rpc);
                        return Err(format!(
                            "EXACT Q3 M19 {tag} [{label} {rows}x{cols}] B={batch} FAILED: bit_mismatches={mm_u} first_idx={idx} (t={},r={}) got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e} fl=0x{sw_flags:x}",
                            idx / rows, idx % rows
                        ).into());
                    }
                }
                line.push_str(&format!(
                    " | B{batch}(l2={l2_ms:.3}ms u={u1_ms_val:.3}ms {:.2}x 0-bit)",
                    u1_ms_val / b1_udma_ms.max(1e-9)
                ));
            }
            println!("{line}");
            rpc.free_rpcmem(mat_rpc);
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_rpc);
    }

    // ---- 3. Q2_G32 & Q2_G64 Trunk + Multi-Token MoE (Method 23 moe_mode=0 & moe_mode=1) ----
    println!("\n=== Bit-for-Bit Batched (B=2,3,4) vs Single-Row (B=1) Verification (Q2_G32 & Q2_G64 Trunk + MoE) ===");
    let q2_shapes: &[(&str, bool, usize, usize, u32)] = &[
        ("Q2G32_expGU_h0", false,  512, 2048, 0),
        ("Q2G32_expDn_h0", false, 2048,  512, 0),
        ("Q2G32_expGU_h6", false,  512, 2048, 6),
        ("Q2G32_expDn_h6", false, 2048,  512, 6),
        ("Q2G32_odd512",   false,   33,  512, 0),
        ("Q2G64_expGU_h0", true,   512, 2048, 0),
        ("Q2G64_expDn_h0", true,  2048,  512, 0),
        ("Q2G64_expDn_h6", true,  2048,  512, 6),
        ("Q2G64_odd512",   true,    33,  512, 0),
    ];
    for &(label, is_g64, rows, cols, had_log2) in q2_shapes {
        let mut w_f32 = vec![0.0f32; rows * cols];
        for (i, w) in w_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            *w = v * 0.09;
        }
        let mut x_all = vec![0.0f32; max_b * cols];
        for t in 0..max_b {
            for c in 0..cols {
                x_all[t * cols + c] =
                    (((c as f32) * (0.09 + 0.04 * t as f32) + (t as f32) * 0.61).sin()) * 0.65
                        + (((c as f32) * 0.03 - (t as f32) * 0.37).cos()) * 0.25;
            }
        }
        let (mat, sc_off, total) = if is_g64 {
            (
                quantize_matrix_q2_g64(&w_f32, rows, cols),
                q2_g64_scales_offset(rows, cols),
                q2_g64_total_bytes(rows, cols),
            )
        } else {
            (
                quantize_matrix_q2_g32(&w_f32, rows, cols),
                q2_g32_scales_offset(rows, cols),
                q2_g32_total_bytes(rows, cols),
            )
        };
        let mat_rpc = rpc.alloc_rpcmem(total)?;
        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total);
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }
        let mut stats = [0u64; 4];
        let bench_iters = if rows >= 512 { 10u32 } else { 3u32 };

        let mut run_q2_m23 = |t_off: usize, batch: usize, moe_mode: u32, n_it: u32| -> Result<(Vec<f32>, f64), Box<dyn std::error::Error>> {
            fill_output_with_canary(y_rpc, batch * rows);
            let p = [
                rows as u32,
                cols as u32,
                sc_off as u32,
                u32::from(is_g64),
                had_log2,
                batch as u32,
                n_it,
                0u32,
                moe_mode,
            ];
            let x_ptr = unsafe { x_rpc.add(t_off * cols * 4) };
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } },
                RemoteArg { buf: RemoteBuf { pv: x_ptr.cast(), n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                RemoteArg { buf: RemoteBuf { pv: y_rpc.cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            rpc.invoke(handle, 23, 3, 2, &mut args)?;
            check_canary(y_rpc, batch * rows, &format!("EXACT Q2 M23 [{label}] B={batch} moe={moe_mode}"))?;
            let y = unsafe { std::slice::from_raw_parts(y_rpc as *const f32, batch * rows) }.to_vec();
            let ms = ((stats[1] as f64 / UTIMER_HZ) / n_it as f64) * 1e3;
            Ok((y, ms))
        };

        let mut y_ref_b1 = vec![0.0f32; max_b * rows];
        let mut b1_trunk_ms = 0.0f64;
        let mut b1_moe_ms = 0.0f64;
        for t in 0..max_b {
            let it = if t == 0 { bench_iters } else { 1 };
            if t == 0 {
                let _ = run_q2_m23(0, 1, 0, 1)?;
                let _ = run_q2_m23(0, 1, 1, 1)?;
            }
            let (yt, t_ms) = run_q2_m23(t, 1, 0, it)?;
            let (ym, m_ms) = run_q2_m23(t, 1, 1, it)?;
            if t == 0 {
                b1_trunk_ms = t_ms;
                b1_moe_ms = m_ms;
            }
            let (mm, idx, gb, eb, mad) = compare_bits_exact(&ym, &yt);
            if mm != 0 {
                rpc.free_rpcmem(mat_rpc);
                rpc.free_rpcmem(x_rpc);
                rpc.free_rpcmem(y_rpc);
                return Err(format!(
                    "EXACT Q2 M23 B=1 moe vs trunk [{label} {rows}x{cols}] t={t} FAILED: bit_mismatches={mm} first_idx={idx} got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e}"
                ).into());
            }
            y_ref_b1[t * rows..(t + 1) * rows].copy_from_slice(&yt);
        }

        let mut line = format!(
            "EXACT Q2 [{label:<14} {rows:>4}x{cols:<4}] B1(tr={b1_trunk_ms:.3}ms moe={b1_moe_ms:.3}ms)"
        );
        for batch in 2..=max_b {
            let ref_slice = &y_ref_b1[..batch * rows];
            let _ = run_q2_m23(0, batch, 0, 1)?;
            let (y_tr, tr_ms) = run_q2_m23(0, batch, 0, bench_iters)?;
            let (mm_tr, idx, gb, eb, mad) = compare_bits_exact(&y_tr, ref_slice);
            if mm_tr != 0 {
                rpc.free_rpcmem(mat_rpc);
                rpc.free_rpcmem(x_rpc);
                rpc.free_rpcmem(y_rpc);
                return Err(format!(
                    "EXACT Q2 M23 trunk [{label} {rows}x{cols}] B={batch} FAILED: bit_mismatches={mm_tr} first_idx={idx} (t={},r={}) got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e}",
                    idx / rows, idx % rows
                ).into());
            }
            let _ = run_q2_m23(0, batch, 1, 1)?;
            let (y_moe, moe_ms) = run_q2_m23(0, batch, 1, bench_iters)?;
            let (mm_moe, idx, gb, eb, mad) = compare_bits_exact(&y_moe, ref_slice);
            if mm_moe != 0 {
                rpc.free_rpcmem(mat_rpc);
                rpc.free_rpcmem(x_rpc);
                rpc.free_rpcmem(y_rpc);
                return Err(format!(
                    "EXACT Q2 M23 moe [{label} {rows}x{cols}] B={batch} FAILED: bit_mismatches={mm_moe} first_idx={idx} (t={},r={}) got=0x{gb:08x} exp=0x{eb:08x} max_abs={mad:.3e}",
                    idx / rows, idx % rows
                ).into());
            }
            line.push_str(&format!(
                " | B{batch}(tr={tr_ms:.3}ms moe={moe_ms:.3}ms {:.2}x 0-bit)",
                moe_ms / b1_moe_ms.max(1e-9)
            ));
        }
        println!("{line}");
        rpc.free_rpcmem(mat_rpc);
        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_rpc);
    }

    println!("=== ALL BIT-EXACT BATCHED VS SINGLE-ROW CHECKS PASSED (0 DIFFERING BITS) ===");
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

fn fill_random_q2_matrix_blob(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    is_g64: bool,
    seed: u64,
    scale_lut: &[u16; 256],
) {
    let q_bytes = rows * (cols / 4);
    let sc_off = if is_g64 {
        q2_g64_scales_offset(rows, cols)
    } else {
        q2_g32_scales_offset(rows, cols)
    };
    let n_sc = rows * (cols / if is_g64 { 64 } else { 32 });
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut i = 0usize;
    while i + 8 <= q_bytes {
        dst[i..i + 8].copy_from_slice(&next_u64().to_le_bytes());
        i += 8;
    }
    while i < q_bytes {
        dst[i] = (next_u64() & 0xFF) as u8;
        i += 1;
    }
    dst[q_bytes..sc_off].fill(0);
    let sc_bytes = &mut dst[sc_off..sc_off + n_sc * 2];
    for g in 0..n_sc {
        let h = scale_lut[(next_u64() & 0xFF) as usize];
        sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
    }
    dst[sc_off + n_sc * 2..].fill(0);
}

fn run_experts_bench_suite(
    rpc: &FastRpc,
    handle: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Method 26: Q2_G32 & Q2_G64 MoE Experts DDR Benchmark & Bit-Exact Verification ===");
    let hs = 2048usize;
    let inter = 512usize;
    let num_pool_experts = 64usize;

    // 256 finite non-zero f16 scales (positive & negative, varied magnitudes)
    let mut scale_lut = [0u16; 256];
    for i in 0..256usize {
        let sign = if (i & 1) == 0 { 1.0f32 } else { -1.0f32 };
        let mag = 0.004f32 + ((i as f32) / 255.0) * 0.14f32;
        scale_lut[i] = f32_to_f16(sign * mag);
    }

    let x: Vec<f32> = (0..hs)
        .map(|i| (i as f32 * 0.17).sin() * 0.8 + (i as f32 * 0.053).cos() * 0.4)
        .collect();
    let mut out_slots = vec![0.0f32; 16 * hs];

    struct ExpCase {
        label: &'static str,
        top_k: usize,
        had_log2: u32,
        iters: u32,
        slots: &'static [u32],
    }
    let cases: &[ExpCase] = &[
        ExpCase { label: "k8_had0", top_k: 8, had_log2: 0, iters: 16, slots: &[5, 1, 7, 0, 6, 2, 4, 3] },
        ExpCase { label: "k8_had6", top_k: 8, had_log2: 6, iters: 16, slots: &[7, 3, 0, 5, 2, 6, 1, 4] },
        ExpCase { label: "k8_had7", top_k: 8, had_log2: 7, iters: 16, slots: &[3, 7, 1, 4, 0, 6, 2, 5] },
        ExpCase { label: "k5_had0", top_k: 5, had_log2: 0, iters: 16, slots: &[11, 2, 14, 0, 7] },
        ExpCase { label: "k5_had7", top_k: 5, had_log2: 7, iters: 16, slots: &[9, 4, 15, 1, 6] },
        ExpCase { label: "k1_had0", top_k: 1, had_log2: 0, iters: 64, slots: &[13] },
        ExpCase { label: "k1_had6", top_k: 1, had_log2: 6, iters: 64, slots: &[3] },
    ];

    let mut any_fail = false;
    for &is_g64 in &[false, true] {
        let fmt_name = if is_g64 { "Q2_G64" } else { "Q2_G32" };
        let gate_bytes = if is_g64 {
            q2_g64_total_bytes(inter, hs)
        } else {
            q2_g32_total_bytes(inter, hs)
        };
        let up_bytes = gate_bytes;
        let down_bytes = if is_g64 {
            q2_g64_total_bytes(hs, inter)
        } else {
            q2_g32_total_bytes(hs, inter)
        };
        let exp_stride = gate_bytes + up_bytes + down_bytes;
        let pool_bytes = exp_stride * num_pool_experts;

        println!(
            "\n--- {fmt_name} [{inter}x{hs} + {hs}x{inter}]: {num_pool_experts} distinct experts = {:.2} MB in rpcmem ---",
            pool_bytes as f64 / (1024.0 * 1024.0)
        );
        let pool_ptr = rpc.alloc_rpcmem(pool_bytes)?;
        let pool_slice = unsafe { std::slice::from_raw_parts_mut(pool_ptr, pool_bytes) };
        for e in 0..num_pool_experts {
            let base = e * exp_stride;
            let s0 = (e as u64).wrapping_mul(0x1000_0000_01B3u64) ^ if is_g64 { 0x6400 } else { 0x3200 };
            fill_random_q2_matrix_blob(&mut pool_slice[base..base + gate_bytes], inter, hs, is_g64, s0 ^ 1, &scale_lut);
            fill_random_q2_matrix_blob(&mut pool_slice[base + gate_bytes..base + gate_bytes + up_bytes], inter, hs, is_g64, s0 ^ 2, &scale_lut);
            fill_random_q2_matrix_blob(&mut pool_slice[base + gate_bytes + up_bytes..base + exp_stride], hs, inter, is_g64, s0 ^ 3, &scale_lut);
        }

        for c in cases {
            let mut params = [0u32; 42];
            params[0] = is_g64 as u32;
            params[1] = hs as u32;
            params[2] = inter as u32;
            params[3] = c.top_k as u32;
            params[4] = c.had_log2;
            params[5] = gate_bytes as u32;
            params[6] = up_bytes as u32;
            params[7] = down_bytes as u32;
            params[8] = num_pool_experts as u32;
            params[9] = c.iters;
            for k in 0..c.top_k {
                params[10 + k] = c.slots[k];
                params[26 + k] = (0.125f32 + k as f32 * 0.03125f32).to_bits();
            }

            let mut stats = [0u64; 8];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: pool_ptr as *mut c_void, n_len: pool_bytes } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: x.len() * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: out_slots.as_mut_ptr() as *mut c_void, n_len: out_slots.len() * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr() as *mut c_void, n_len: std::mem::size_of_val(&stats) } },
            ];
            rpc.invoke(handle, 26, 3, 2, &mut args)?;

            let old_s = stats[0] as f64 / UTIMER_HZ;
            let new_s = stats[1] as f64 / UTIMER_HZ;
            let diff_words = stats[2];
            let canary = stats[3];
            let tot_bytes = stats[4] as f64;
            let first_diff = stats[5];
            let old_ms = old_s * 1e3 / c.iters as f64;
            let new_ms = new_s * 1e3 / c.iters as f64;
            let old_gbps = if old_s > 0.0 { tot_bytes / old_s / 1e9 } else { 0.0 };
            let new_gbps = if new_s > 0.0 { tot_bytes / new_s / 1e9 } else { 0.0 };
            let ratio = if new_s > 0.0 { old_s / new_s } else { 0.0 };

            println!(
                "  {fmt_name} {:<8} (k={}, had={}, it={:2}): old={:6.3} ms ({:5.2} GB/s) | new={:6.3} ms ({:5.2} GB/s) | ratio={:.2}x | diff_words={} | canary=0x{:x}",
                c.label, c.top_k, c.had_log2, c.iters, old_ms, old_gbps, new_ms, new_gbps, ratio, diff_words, canary
            );
            if diff_words != 0 || canary != 0 {
                println!(
                    "    FAIL: diff_words={diff_words} first_diff=0x{first_diff:x} canary=0x{canary:x}"
                );
                any_fail = true;
            }
        }
        rpc.free_rpcmem(pool_ptr);
    }

    if any_fail {
        return Err("Q2 experts bit-identity or canary verification FAILED".into());
    }
    println!("\nALL Q2_G32 & Q2_G64 expert benchmarks passed (0 diff_words, 0 canary errors).");
    Ok(())
}

fn fill_random_q4_matrix_blob(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    seed: u64,
    scale_lut: &[u16; 256],
) {
    let q_bytes = rows * (cols / 2);
    let sc_off = q4_g32_scales_offset(rows, cols);
    let n_sc = rows * (cols / 32);
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut i = 0usize;
    while i + 8 <= q_bytes {
        dst[i..i + 8].copy_from_slice(&next_u64().to_le_bytes());
        i += 8;
    }
    while i < q_bytes {
        dst[i] = (next_u64() & 0xFF) as u8;
        i += 1;
    }
    dst[q_bytes..sc_off].fill(0);
    let sc_bytes = &mut dst[sc_off..sc_off + n_sc * 2];
    for g in 0..n_sc {
        let h = scale_lut[(next_u64() & 0xFF) as usize];
        sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
    }
    dst[sc_off + n_sc * 2..].fill(0);
}

fn run_q4_short_bench_suite(
    rpc: &FastRpc,
    handle: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Method 28: Q4_G32 Short-Row DDR Benchmark & Bit-Exact Verification (--q4short) ===");

    let mut scale_lut = [0u16; 256];
    for i in 0..256usize {
        let sign = if (i & 1) == 0 { 1.0f32 } else { -1.0f32 };
        let mag = 0.004f32 + ((i as f32) / 255.0) * 0.14f32;
        scale_lut[i] = f32_to_f16(sign * mag);
    }

    struct Q4ShortCase {
        label: &'static str,
        rows: usize,
        cols: usize,
        mode: u32, // 0=GEMV l2fetch, 1=GEMV UDMA, 2=GLU l2fetch, 3=GLU UDMA
        num_pool: usize,
        iters: u32,
    }
    // Pool sizes >= 36 MB per shape (except quick odd-row verification cases) so all weights
    // stream from DDR past L2+SLC while keeping total wall time well under 30 s on phone.
    let cases: &[Q4ShortCase] = &[
        Q4ShortCase { label: "gemv_2048x512_l2",  rows: 2048, cols: 512,  mode: 0, num_pool: 64, iters: 64 },
        Q4ShortCase { label: "gemv_2048x512_udma", rows: 2048, cols: 512, mode: 1, num_pool: 64, iters: 64 },
        Q4ShortCase { label: "gemv_8192x256_l2",  rows: 8192, cols: 256,  mode: 0, num_pool: 32, iters: 32 },
        Q4ShortCase { label: "gemv_8192x256_udma", rows: 8192, cols: 256, mode: 1, num_pool: 32, iters: 32 },
        Q4ShortCase { label: "gemv_512x2048_l2",  rows: 512,  cols: 2048, mode: 0, num_pool: 64, iters: 64 },
        Q4ShortCase { label: "gemv_512x2048_udma", rows: 512, cols: 2048, mode: 1, num_pool: 64, iters: 64 },
        Q4ShortCase { label: "glu_512x2048_l2",   rows: 512,  cols: 2048, mode: 2, num_pool: 32, iters: 32 },
        Q4ShortCase { label: "glu_512x2048_udma", rows: 512,  cols: 2048, mode: 3, num_pool: 32, iters: 32 },
        Q4ShortCase { label: "gemv_2048x1024_l2", rows: 2048, cols: 1024, mode: 0, num_pool: 32, iters: 32 },
        Q4ShortCase { label: "gemv_2048x1024_udma", rows: 2048, cols: 1024, mode: 1, num_pool: 32, iters: 32 },
        Q4ShortCase { label: "odd_2051x512_l2",   rows: 2051, cols: 512,  mode: 0, num_pool: 2,  iters: 4  },
        Q4ShortCase { label: "odd_2051x512_udma", rows: 2051, cols: 512,  mode: 1, num_pool: 2,  iters: 4  },
        Q4ShortCase { label: "odd_515x2048_l2",   rows: 515,  cols: 2048, mode: 0, num_pool: 2,  iters: 4  },
        Q4ShortCase { label: "odd_515x2048_udma", rows: 515,  cols: 2048, mode: 1, num_pool: 2,  iters: 4  },
        Q4ShortCase { label: "odd_259x256_l2",    rows: 259,  cols: 256,  mode: 0, num_pool: 2,  iters: 4  },
        Q4ShortCase { label: "odd_259x256_udma",  rows: 259,  cols: 256,  mode: 1, num_pool: 2,  iters: 4  },
    ];

    let mut any_fail = false;
    for (ci, c) in cases.iter().enumerate() {
        let is_glu = c.mode == 2 || c.mode == 3;
        let is_udma = c.mode == 1 || c.mode == 3;
        let sc_off = q4_g32_scales_offset(c.rows, c.cols);
        let raw_mat_bytes = q4_g32_total_bytes(c.rows, c.cols);
        let mat_bytes = (raw_mat_bytes + 127) & !127;
        let slot_stride = if is_glu { mat_bytes * 2 } else { mat_bytes };
        let pool_bytes = slot_stride * c.num_pool;

        let x: Vec<f32> = (0..c.cols)
            .map(|i| (i as f32 * 0.17 + ci as f32).sin() * 0.65 + (i as f32 * 0.053).cos() * 0.35)
            .collect();
        let mut y_out = vec![0.0f32; c.rows];

        let pool_ptr = rpc.alloc_rpcmem(pool_bytes)?;
        let pool_slice = unsafe { std::slice::from_raw_parts_mut(pool_ptr, pool_bytes) };
        for s in 0..c.num_pool {
            let base = s * slot_stride;
            let s0 = (ci as u64)
                .wrapping_mul(0xD1B5_4A32_D192_ED03u64)
                .wrapping_add((s as u64).wrapping_mul(0x1000_0000_01B3u64))
                ^ 0x4432_0000u64;
            fill_random_q4_matrix_blob(&mut pool_slice[base..base + mat_bytes], c.rows, c.cols, s0 ^ 1, &scale_lut);
            if is_glu {
                fill_random_q4_matrix_blob(
                    &mut pool_slice[base + mat_bytes..base + slot_stride],
                    c.rows,
                    c.cols,
                    s0 ^ 2,
                    &scale_lut,
                );
            }
        }

        let params: [u32; 10] = [
            c.mode,
            c.rows as u32,
            c.cols as u32,
            sc_off as u32,
            mat_bytes as u32,
            c.num_pool as u32,
            c.iters,
            0u32, // auto UDMA default mode
            1u32, // SwiGLU
            0u32,
        ];
        let mut stats = [0u64; 8];
        let mut args = [
            RemoteArg { buf: RemoteBuf { pv: pool_ptr as *mut c_void, n_len: pool_bytes } },
            RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: x.len() * 4 } },
            RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
            RemoteArg { buf: RemoteBuf { pv: y_out.as_mut_ptr() as *mut c_void, n_len: y_out.len() * 4 } },
            RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr() as *mut c_void, n_len: std::mem::size_of_val(&stats) } },
        ];
        let invoke_res = rpc.invoke(handle, 28, 3, 2, &mut args);
        rpc.free_rpcmem(pool_ptr);
        invoke_res?;

        let old_ticks = stats[0];
        let new_ticks = stats[1];
        let diff_words = stats[2];
        let canary = stats[3];
        let tot_bytes = stats[4] as f64;
        let first_diff = stats[5];
        let udma_old = (stats[6] & 0xFFFF_FFFF) as u32;
        let udma_new = (stats[6] >> 32) as u32;

        let old_s = old_ticks as f64 / UTIMER_HZ;
        let new_s = new_ticks as f64 / UTIMER_HZ;
        let old_ms = old_s * 1e3 / c.iters as f64;
        let new_ms = new_s * 1e3 / c.iters as f64;
        let old_gbps = if old_s > 0.0 { tot_bytes / old_s / 1e9 } else { 0.0 };
        let new_gbps = if new_s > 0.0 { tot_bytes / new_s / 1e9 } else { 0.0 };
        let ratio = if new_s > 0.0 { old_s / new_s } else { 0.0 };

        println!(
            "  {:<20} [{:4}x{:<4}] pool={:5.1}MB it={:2}: old={:7.3}ms ({:5.2} GB/s, {:8} ticks) | new={:7.3}ms ({:5.2} GB/s, {:8} ticks) | ratio={:.2}x | diff={} | canary=0x{:x} | udma=0x{:x}/0x{:x}",
            c.label,
            c.rows,
            c.cols,
            pool_bytes as f64 / (1024.0 * 1024.0),
            c.iters,
            old_ms,
            old_gbps,
            old_ticks,
            new_ms,
            new_gbps,
            new_ticks,
            ratio,
            diff_words,
            canary,
            udma_old,
            udma_new
        );
        if diff_words != 0 || canary != 0 {
            println!("    FAIL: diff_words={diff_words} first_diff=0x{first_diff:x} canary=0x{canary:x}");
            any_fail = true;
        }
        if is_udma && [udma_old, udma_new].iter().any(|f| (f & 0x7) != 0 || (f & 0x8) == 0) {
            println!("    FAIL: UDMA path did not execute cleanly (udma_old=0x{udma_old:x} udma_new=0x{udma_new:x})");
            any_fail = true;
        }
    }

    if any_fail {
        return Err("Q4 short-row bit-identity, canary, or UDMA verification FAILED".into());
    }
    println!("\nALL Q4_G32 short-row benchmarks passed (0 diff_words, 0 canary errors).");
    Ok(())
}

/// Repeat one large Q4 GEMV and compare every result bit for bit, with and without an idle step-link call
/// spinning on another DSP thread. Catches results that depend on how the DSP schedules its threads.
fn run_link_stress(rpc: &FastRpc, handle: u64) -> Result<(), Box<dyn std::error::Error>> {
    use aegon_hexagon::step_link::{METHOD_STEP_LINK_SERVE, StepLinkMem};
    let (rows, cols, secs) = (8192usize, 2048usize, 6u64);
    let sc_off = q4_g32_scales_offset(rows, cols);
    let total = q4_g32_total_bytes(rows, cols);
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i.wrapping_mul(1664525) >> 13) & 0xff) as f32 / 1600.0 - 0.08).collect();
    let mat = quantize_matrix_q4_g32(&w, rows, cols);
    let x: Vec<f32> = (0..cols).map(|c| (c as f32 * 0.13).sin() * 0.65).collect();
    let mat_rpc = rpc.alloc_rpcmem(total)?;
    let link_size = std::mem::size_of::<StepLinkMem>();
    let link_rpc = rpc.alloc_rpcmem(link_size)?;
    // SAFETY: both buffers were just allocated with these sizes.
    unsafe {
        std::ptr::copy_nonoverlapping(mat.as_ptr(), mat_rpc, total);
        std::ptr::write_bytes(link_rpc, 0, link_size);
    }
    aegon_hexagon::step_link::cache_write_back(link_rpc, link_size);
    let mat_va = rpc.map_static(rpc.to_fd(mat_rpc)?, mat_rpc as u64, total)? as u32;
    let link_va = rpc.map_static(rpc.to_fd(link_rpc)?, link_rpc as u64, link_size)? as u32;
    let mut sync = [RemoteArg { buf: RemoteBuf { pv: mat_rpc.cast(), n_len: total } }];
    rpc.invoke(handle, 6, 1, 0, &mut sync)?;

    let gemv = |udma: u32, y: &mut [f32]| -> Result<u64, String> {
        let p = [rows as u32, cols as u32, sc_off as u32, 1, mat_va, udma];
        let (mut dummy, mut stats) = ([0u32; 1], [0u64; 4]);
        let mut args = [
            RemoteArg { buf: RemoteBuf { pv: dummy.as_mut_ptr().cast(), n_len: 4 } },
            RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: cols * 4 } },
            RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
            RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: rows * 4 } },
            RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: 32 } },
        ];
        rpc.invoke(handle, 10, 3, 2, &mut args)?;
        Ok(stats[3] >> 32)
    };
    let mut y_ref = vec![0.0f32; rows];
    gemv(3, &mut y_ref)?;
    let mut bad_total = 0u64;
    // Idle limit of the link call in 19.2 MHz ticks: 0 = no link; short limits start and end it all the time.
    let full = (secs * 19_200_000) as u32;
    for (name, udma, idle_ticks) in [
        ("udma, no link", 1, 0),
        ("udma, idle link", 1, full),
        ("udma, restarting link", 1, 2_000),
        ("l2fetch, idle link", 3, full),
        ("l2fetch, restarting link", 3, 2_000),
    ] {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let stop = &stop;
        let (runs, bad, rows_bad, flags) = std::thread::scope(|s| -> Result<(u64, u64, u64, u64), String> {
            let idle = (idle_ticks > 0).then(|| {
                s.spawn(move || -> Result<(), String> {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        let p = [link_va, 0u32, idle_ticks];
                        let mut args = [RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: 12 } }];
                        rpc.invoke_untimed(handle, METHOD_STEP_LINK_SERVE, 1, 0, &mut args)?;
                    }
                    Ok(())
                })
            });
            let t0 = std::time::Instant::now();
            let (mut runs, mut bad, mut rows_bad, mut flags) = (0u64, 0u64, 0u64, 0u64);
            let mut y = vec![0.0f32; rows];
            while t0.elapsed().as_secs_f32() < secs as f32 - 0.5 {
                flags |= gemv(udma, &mut y)?;
                let n = y.iter().zip(&y_ref).filter(|(a, b)| a.to_bits() != b.to_bits()).count() as u64;
                runs += 1;
                bad += (n > 0) as u64;
                rows_bad += n;
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(t) = idle {
                t.join().map_err(|_| "link thread panicked")??;
            }
            Ok((runs, bad, rows_bad, flags))
        })?;
        println!("  {name:<25} runs={runs} wrong={bad} (rows {rows_bad}) flags=0x{flags:x}");
        bad_total += bad;
    }
    if bad_total > 0 {
        return Err(format!("{bad_total} wrong results").into());
    }
    println!("link stress passed");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args_cli: Vec<String> = std::env::args().collect();
    let dsp_dir = args_cli
        .get(1)
        .filter(|s| !s.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "/data/local/tmp/aegon".to_string());
    let only_sub3 = args_cli.iter().any(|a| a == "--only-sub3");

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
    let bench_udma_batch = std::env::var("AEGON_BENCH_UDMA_BATCH")
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
        .is_some();
    let bench_udma_tile = std::env::var("AEGON_BENCH_UDMA_TILE")
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
        .is_some();
    let bench_lm_head = std::env::var("AEGON_BENCH_LM_HEAD")
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
        .is_some();
    let verify_batch_exact = args_cli.iter().any(|a| a == "--verify-batch-exact")
        || std::env::var("AEGON_VERIFY_BATCH_EXACT")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
            .is_some();
    let bench_experts = args_cli.iter().any(|a| a == "--experts")
        || std::env::var("AEGON_BENCH_EXPERTS")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
            .is_some();
    if bench_experts {
        let res = run_experts_bench_suite(&rpc, handle);
        rpc.close(handle);
        return res;
    }
    if args_cli.iter().any(|a| a == "--linkstress") {
        let res = run_link_stress(&rpc, handle);
        rpc.close(handle);
        return res;
    }
    let bench_q4short = args_cli.iter().any(|a| a == "--q4short")
        || std::env::var("AEGON_BENCH_Q4SHORT")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
            .is_some();
    if bench_q4short {
        let res = run_q4_short_bench_suite(&rpc, handle);
        rpc.close(handle);
        return res;
    }
    if bench_udma
        || bench_udma_glu
        || bench_udma_batch
        || bench_udma_tile
        || bench_lm_head
        || verify_batch_exact
    {
        let pool = CpuPool::new(8);
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            run_udma_probe_pair(&rpc, handle)?;
            if verify_batch_exact {
                run_verify_batch_exact_suite(&rpc, handle)?;
            }
            if bench_udma {
                run_udma_bench_suite(&rpc, handle, &pool)?;
            }
            if bench_udma_glu {
                run_udma_glu_bench_suite(&rpc, handle, &pool)?;
            }
            if bench_udma_batch {
                run_udma_batch_bench_suite(&rpc, handle, &pool)?;
            }
            if bench_udma_tile {
                run_udma_tile_sweep_suite(&rpc, handle, &pool)?;
            }
            if bench_lm_head {
                run_udma_lm_head_bench_suite(&rpc, handle, &pool)?;
            }
            Ok(())
        })();
        rpc.close(handle);
        return res;
    }

    let pool = CpuPool::new(8);
    if !only_sub3 {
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
    } // end !only_sub3

    // === Sub-3-Bit + Hadamard (FWHT + Q2_G32 + Q2_G64 + Fused Q2 GLU) ===
    // 1. Pure-HVX FWHT Oracle & Benchmark (Method 22)
    println!("\n=== Method 22: Pure-HVX FWHT (B=64 / B=128) Oracle & Benchmark ===");
    for &(cols_h, had_log2, batch_h) in &[
        (2048usize, 6u32, 1usize),
        (2048usize, 7u32, 1usize),
        (2560usize, 6u32, 1usize),
        (2560usize, 7u32, 1usize),
        (10240usize, 6u32, 1usize),
        (10240usize, 7u32, 1usize),
        (2560usize, 6u32, 4usize),
        (2560usize, 7u32, 4usize),
    ] {
        let n_el = batch_h * cols_h;
        let x_h: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32 * 0.19 + 0.3).sin()) * 1.3 + ((i as f32 * 0.07).cos()) * 0.4)
            .collect();
        let mut y_ref_h = x_h.clone();
        for t in 0..batch_h {
            fwht_inplace(&mut y_ref_h[t * cols_h..(t + 1) * cols_h], had_log2);
        }

        let x_h_rpc = rpc.alloc_rpcmem(n_el * 4)?;
        let y_h_rpc = rpc.alloc_rpcmem(n_el * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(x_h.as_ptr() as *const u8, x_h_rpc, n_el * 4);
        }
        let iters_h = 100u32;
        let warm_p = [cols_h as u32, had_log2, batch_h as u32, 5u32];
        let run_p = [cols_h as u32, had_log2, batch_h as u32, iters_h];
        let mut h_stats = [0u64; 4];
        let mut h_args = [
            RemoteArg { buf: RemoteBuf { pv: x_h_rpc.cast(), n_len: n_el * 4 } },
            RemoteArg { buf: RemoteBuf { pv: warm_p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&warm_p) } },
            RemoteArg { buf: RemoteBuf { pv: y_h_rpc.cast(), n_len: n_el * 4 } },
            RemoteArg { buf: RemoteBuf { pv: h_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&h_stats) } },
        ];
        rpc.invoke(handle, 22, 2, 2, &mut h_args)?;
        h_args[1].buf.pv = run_p.as_ptr() as *mut c_void;
        rpc.invoke(handle, 22, 2, 2, &mut h_args)?;

        let y_dsp_h = unsafe { std::slice::from_raw_parts(y_h_rpc as *const f32, n_el) };
        let mut max_diff = 0.0f32;
        for i in 0..n_el {
            let d = (y_dsp_h[i] - y_ref_h[i]).abs();
            if d > max_diff { max_diff = d; }
        }
        let dsp_us = ((h_stats[1] as f64 / UTIMER_HZ) / iters_h as f64) * 1e6;
        println!(
            "DSP 4-HVX FWHT B={} [batch={batch_h} x {cols_h:<5}]: {:6.2} us/call  max_abs_diff={max_diff:.2e}",
            1u32 << had_log2,
            dsp_us
        );
        if max_diff >= 1e-5 {
            return Err(format!(
                "FWHT oracle failed for B={} cols={cols_h} batch={batch_h}: max_abs_diff={max_diff:.2e}",
                1u32 << had_log2
            ).into());
        }
        rpc.free_rpcmem(x_h_rpc);
        rpc.free_rpcmem(y_h_rpc);
    }

    // 2. Pure-HVX Q2_G32 & Q2_G64 Trunk GEMV + Batched GEMM + Fused FWHT (Method 23)
    println!("\n=== Method 23: Pure-HVX Q2_G32 / Q2_G64 Trunk GEMV & GEMM + FWHT Oracle & Benchmark ===");
    let q2_shapes: &[(&str, bool, usize, usize, u32, &[usize])] = &[
        ("Q2_G32_512_odd_h6",  false,   513,   512, 6, &[1, 2, 3, 4, 8]),
        ("Q2_G32_1536_odd_h7", false,  1027,  1536, 7, &[1, 2, 3, 4, 8]),
        ("Q2_G32_E4B_gate_h0", false, 10240,  2560, 0, &[1]),
        ("Q2_G32_E4B_gate_h6", false, 10240,  2560, 6, &[1, 4, 8]),
        ("Q2_G32_E4B_down_h7", false,  2560, 10240, 7, &[1, 4]),
        ("Q2_G64_512_odd_h6",  true,    513,   512, 6, &[1, 2, 3, 4, 8]),
        ("Q2_G64_1536_odd_h7", true,   1027,  1536, 7, &[1, 2, 3, 4, 8]),
        ("Q2_G64_4096_al_h6",  true,   2048,  4096, 6, &[1, 4, 8]),
        ("Q2_G64_E4B_gate_h0", true,  10240,  2560, 0, &[1]),
        ("Q2_G64_E4B_gate_h6", true,  10240,  2560, 6, &[1, 2, 3, 4, 8]),
        ("Q2_G64_E4B_down_h7", true,   2560, 10240, 7, &[1, 4]),
        ("Q2_G64_Q35_down_h6", true,   2560,  9216, 6, &[1, 4]),
    ];
    for &(label, is_g64, q2_rows, q2_cols, had_log2, batches) in q2_shapes {
        let mut w_q2 = vec![0.0f32; q2_rows * q2_cols];
        for i in 0..w_q2.len() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            w_q2[i] = v * 0.1;
        }
        let (mat_q2, sc_off_q2, total_q2) = if is_g64 {
            (
                quantize_matrix_q2_g64(&w_q2, q2_rows, q2_cols),
                q2_g64_scales_offset(q2_rows, q2_cols),
                q2_g64_total_bytes(q2_rows, q2_cols),
            )
        } else {
            (
                quantize_matrix_q2_g32(&w_q2, q2_rows, q2_cols),
                q2_g32_scales_offset(q2_rows, q2_cols),
                q2_g32_total_bytes(q2_rows, q2_cols),
            )
        };
        drop(w_q2);

        let max_b = batches.iter().copied().max().unwrap_or(1).max(4);
        let mut xs_q2 = vec![0.0f32; max_b * q2_cols];
        let mut refs_q2 = vec![0.0f32; 4 * q2_rows];
        let mut xq_t = vec![0i8; q2_cols];
        let mut xsc_t = vec![0.0f32; q2_cols / 32];
        let mut xsum_t = vec![0i32; q2_cols / 32];
        for t in 0..4usize {
            let x_slice: Vec<f32> = (0..q2_cols)
                .map(|i| ((i as f32 * (0.11 + 0.03 * t as f32) + t as f32).sin()) * 0.7)
                .collect();
            for b_slot in (t..max_b).step_by(4) {
                xs_q2[b_slot * q2_cols..(b_slot + 1) * q2_cols].copy_from_slice(&x_slice);
            }
            let mut x_rot = x_slice;
            if had_log2 != 0 {
                fwht_inplace(&mut x_rot, had_log2);
            }
            quantize_act_q8_g32(&x_rot, &mut xq_t, &mut xsc_t, &mut xsum_t);
            let out_ref = &mut refs_q2[t * q2_rows..(t + 1) * q2_rows];
            if is_g64 {
                q2_g64_gemv_pool(&pool, &mat_q2, q2_rows, q2_cols, &xq_t, &xsc_t, &xsum_t, out_ref);
            } else {
                q2_g32_gemv_pool(&pool, &mat_q2, q2_rows, q2_cols, &xq_t, &xsc_t, &xsum_t, out_ref);
            }
        }

        let mat_q2_rpc = rpc.alloc_rpcmem(total_q2)?;
        let x_q2_rpc = rpc.alloc_rpcmem(max_b * q2_cols * 4)?;
        let y_q2_rpc = rpc.alloc_rpcmem(max_b * q2_rows * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat_q2.as_ptr(), mat_q2_rpc, total_q2);
            std::ptr::copy_nonoverlapping(xs_q2.as_ptr() as *const u8, x_q2_rpc, max_b * q2_cols * 4);
        }

        let sentinel = 1337.25f32;
        for &qb in batches {
            unsafe {
                let y_mut = std::slice::from_raw_parts_mut(y_q2_rpc as *mut f32, max_b * q2_rows);
                y_mut.fill(sentinel);
            }
            let bench_iters = if q2_rows >= 2560 && qb == 1 { 20u32 } else { 5u32 };
            let q2_warm = [
                q2_rows as u32,
                q2_cols as u32,
                sc_off_q2 as u32,
                is_g64 as u32,
                had_log2,
                qb as u32,
                2u32,
                0u32,
            ];
            let q2_run = [
                q2_rows as u32,
                q2_cols as u32,
                sc_off_q2 as u32,
                is_g64 as u32,
                had_log2,
                qb as u32,
                bench_iters,
                0u32,
            ];
            let mut q2_stats = [0u64; 4];
            let mut q2_args = [
                RemoteArg { buf: RemoteBuf { pv: mat_q2_rpc.cast(), n_len: total_q2 } },
                RemoteArg { buf: RemoteBuf { pv: x_q2_rpc.cast(), n_len: qb * q2_cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: q2_warm.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&q2_warm) } },
                RemoteArg { buf: RemoteBuf { pv: y_q2_rpc.cast(), n_len: qb * q2_rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: q2_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&q2_stats) } },
            ];
            rpc.invoke(handle, 23, 3, 2, &mut q2_args)?;
            q2_args[2].buf.pv = q2_run.as_ptr() as *mut c_void;
            let t_q2 = Instant::now();
            rpc.invoke(handle, 23, 3, 2, &mut q2_args)?;
            let wall_ms = t_q2.elapsed().as_secs_f64() * 1e3 / bench_iters as f64;
            let dsp_s = (q2_stats[1] as f64 / UTIMER_HZ) / bench_iters as f64;
            let gbps = (q2_stats[2] as f64 / bench_iters as f64) / dsp_s / 1e9;
            let gops = (2.0 * (q2_rows as f64) * (q2_cols as f64) * (qb as f64)) / dsp_s / 1e9;

            let y_all = unsafe { std::slice::from_raw_parts(y_q2_rpc as *const f32, max_b * q2_rows) };
            let mut max_diff = 0.0f32;
            let mut worst_t = 0usize;
            let mut worst_r = 0usize;
            for t in 0..qb {
                let ref_slice = &refs_q2[(t & 3) * q2_rows..((t & 3) + 1) * q2_rows];
                for r in 0..q2_rows {
                    let d = (y_all[t * q2_rows + r] - ref_slice[r]).abs();
                    if d > max_diff {
                        max_diff = d;
                        worst_t = t;
                        worst_r = r;
                    }
                }
            }
            if qb <= 4 {
                for idx in qb * q2_rows..4 * q2_rows {
                    if y_all[idx] != sentinel {
                        return Err(format!(
                            "Q2 OOB write detected on {label} B={qb} at idx={idx}: got {}",
                            y_all[idx]
                        ).into());
                    }
                }
            }
            println!(
                "DSP 4-HVX [{label:<19}] B={qb:<2} [{q2_rows:>5}x{q2_cols:<5}]: {:.3} ms (wall {:.3} ms) -> {gbps:5.2} GB/s, {gops:6.1} GOPS  max_abs_diff={max_diff:.6} (worst[t={worst_t},r={worst_r}]: dsp={:.5} ref={:.5})",
                dsp_s * 1e3,
                wall_ms,
                y_all[worst_t * q2_rows + worst_r],
                refs_q2[(worst_t & 3) * q2_rows + worst_r]
            );
            let q2_tol = 1.5e-3f32 * ((q2_cols as f32 / 2560.0).sqrt()).max(1.0);
            if max_diff >= q2_tol {
                return Err(format!(
                    "Q2 oracle failed on {label} B={qb}: max_abs_diff={max_diff:.6} >= {q2_tol:.6}"
                ).into());
            }
        }
        rpc.free_rpcmem(mat_q2_rpc);
        rpc.free_rpcmem(x_q2_rpc);
        rpc.free_rpcmem(y_q2_rpc);
    }

    // 3. Fused Q2_G32 / Q2_G64 Gate+Up+GLU+FWHT+Quant+Down Oracle & Benchmark (Method 24)
    println!("\n=== Method 24: Fused Q2 Gate+Up+GLU+FWHT+Quant+Down Oracle & Benchmark ===");
    let glu_cases: &[(&str, bool, bool, usize, usize, u32, u32)] = &[
        ("Q2_G32_GeGLU_h6",  false, false,  2048, 1024, 6, 6),
        ("Q2_G32_SwiGLU_h7", false, true,   2048, 1024, 7, 7),
        ("Q2_G64_GeGLU_h6",  true,  false,  2048, 1024, 6, 6),
        ("Q2_G64_SwiGLU_h7", true,  true,   2048, 1024, 7, 7),
        ("Q2_G64_E4B_GeGLU", true,  false, 10240, 2560, 6, 7),
    ];
    for &(label, is_g64, is_silu, inter, hs, gu_had, dn_had) in glu_cases {
        let mk_w = |r: usize, c: usize, seed: usize| -> Vec<f32> {
            (0..r * c)
                .map(|i| {
                    let v = ((i.wrapping_add(seed).wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
                    v * 0.1
                })
                .collect()
        };
        let wg_f = mk_w(inter, hs, 17);
        let wu_f = mk_w(inter, hs, 53);
        let wd_f = mk_w(hs, inter, 97);
        let (mg, mu, md, g_sc, u_sc, d_sc) = if is_g64 {
            (
                quantize_matrix_q2_g64(&wg_f, inter, hs),
                quantize_matrix_q2_g64(&wu_f, inter, hs),
                quantize_matrix_q2_g64(&wd_f, hs, inter),
                q2_g64_scales_offset(inter, hs),
                q2_g64_scales_offset(inter, hs),
                q2_g64_scales_offset(hs, inter),
            )
        } else {
            (
                quantize_matrix_q2_g32(&wg_f, inter, hs),
                quantize_matrix_q2_g32(&wu_f, inter, hs),
                quantize_matrix_q2_g32(&wd_f, hs, inter),
                q2_g32_scales_offset(inter, hs),
                q2_g32_scales_offset(inter, hs),
                q2_g32_scales_offset(hs, inter),
            )
        };
        let x_in: Vec<f32> = (0..hs).map(|i| ((i as f32 * 0.13).sin()) * 0.7).collect();
        let mut x_rot = x_in.clone();
        if gu_had != 0 { fwht_inplace(&mut x_rot, gu_had); }
        let mut xq_h = vec![0i8; hs];
        let mut xsc_h = vec![0.0f32; hs / 32];
        let mut xsum_h = vec![0i32; hs / 32];
        quantize_act_q8_g32(&x_rot, &mut xq_h, &mut xsc_h, &mut xsum_h);
        let mut gate_ref = vec![0.0f32; inter];
        let mut up_ref = vec![0.0f32; inter];
        if is_g64 {
            q2_g64_gemv_pool(&pool, &mg, inter, hs, &xq_h, &xsc_h, &xsum_h, &mut gate_ref);
            q2_g64_gemv_pool(&pool, &mu, inter, hs, &xq_h, &xsc_h, &xsum_h, &mut up_ref);
        } else {
            q2_g32_gemv_pool(&pool, &mg, inter, hs, &xq_h, &xsc_h, &xsum_h, &mut gate_ref);
            q2_g32_gemv_pool(&pool, &mu, inter, hs, &xq_h, &xsc_h, &xsum_h, &mut up_ref);
        }
        let mut act_ref = vec![0.0f32; inter];
        for i in 0..inter {
            let g = gate_ref[i];
            let a = if is_silu {
                g / (1.0 + (-g).exp())
            } else {
                const SQRT_2_OVER_PI: f32 = 0.7978845608;
                0.5 * g * (1.0 + (SQRT_2_OVER_PI * (g + 0.044715 * g * g * g)).tanh())
            };
            act_ref[i] = a * up_ref[i];
        }
        if dn_had != 0 { fwht_inplace(&mut act_ref, dn_had); }
        let mut aq = vec![0i8; inter];
        let mut asc = vec![0.0f32; inter / 32];
        let mut asum = vec![0i32; inter / 32];
        quantize_act_q8_g32(&act_ref, &mut aq, &mut asc, &mut asum);
        let mut y_ref_g = vec![0.0f32; hs];
        if is_g64 {
            q2_g64_gemv_pool(&pool, &md, hs, inter, &aq, &asc, &asum, &mut y_ref_g);
        } else {
            q2_g32_gemv_pool(&pool, &md, hs, inter, &aq, &asc, &asum, &mut y_ref_g);
        }

        let g_rpc = rpc.alloc_rpcmem(mg.len())?;
        let u_rpc = rpc.alloc_rpcmem(mu.len())?;
        let d_rpc = rpc.alloc_rpcmem(md.len())?;
        let x_rpc_g = rpc.alloc_rpcmem(hs * 4)?;
        let y_rpc_g = rpc.alloc_rpcmem(hs * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mg.as_ptr(), g_rpc, mg.len());
            std::ptr::copy_nonoverlapping(mu.as_ptr(), u_rpc, mu.len());
            std::ptr::copy_nonoverlapping(md.as_ptr(), d_rpc, md.len());
            std::ptr::copy_nonoverlapping(x_in.as_ptr() as *const u8, x_rpc_g, hs * 4);
        }
        let iters_g = if inter >= 10240 { 10u32 } else { 5u32 };
        let warm_g = [inter as u32, hs as u32, g_sc as u32, u_sc as u32, d_sc as u32, is_g64 as u32, is_silu as u32, gu_had, dn_had, 2u32];
        let run_g = [inter as u32, hs as u32, g_sc as u32, u_sc as u32, d_sc as u32, is_g64 as u32, is_silu as u32, gu_had, dn_had, iters_g];
        let mut g_stats = [0u64; 4];
        let mut g_args = [
            RemoteArg { buf: RemoteBuf { pv: g_rpc.cast(), n_len: mg.len() } },
            RemoteArg { buf: RemoteBuf { pv: u_rpc.cast(), n_len: mu.len() } },
            RemoteArg { buf: RemoteBuf { pv: d_rpc.cast(), n_len: md.len() } },
            RemoteArg { buf: RemoteBuf { pv: x_rpc_g.cast(), n_len: hs * 4 } },
            RemoteArg { buf: RemoteBuf { pv: warm_g.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&warm_g) } },
            RemoteArg { buf: RemoteBuf { pv: y_rpc_g.cast(), n_len: hs * 4 } },
            RemoteArg { buf: RemoteBuf { pv: g_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&g_stats) } },
        ];
        rpc.invoke(handle, 24, 5, 2, &mut g_args)?;
        g_args[4].buf.pv = run_g.as_ptr() as *mut c_void;
        rpc.invoke(handle, 24, 5, 2, &mut g_args)?;

        let y_dsp_g = unsafe { std::slice::from_raw_parts(y_rpc_g as *const f32, hs) };
        let mut max_diff = 0.0f32;
        for i in 0..hs {
            let d = (y_dsp_g[i] - y_ref_g[i]).abs();
            if d > max_diff { max_diff = d; }
        }
        let dsp_s = (g_stats[1] as f64 / UTIMER_HZ) / iters_g as f64;
        let gbps = (g_stats[2] as f64 / iters_g as f64) / dsp_s / 1e9;
        println!(
            "DSP 4-HVX Fused GLU [{label:<17}] [{hs}->{inter}->{hs}]: {:.3} ms -> {gbps:5.2} GB/s  max_abs_diff={max_diff:.6}",
            dsp_s * 1e3
        );
        // Two-stage Q2 GEMV -> GLU (hvx_gelu_tanh via x*sigmoid_fast(2u)) -> FWHT -> Q8_G32
        // re-quant -> down GEMV compares DSP f16 activation scales (x_sc_hf = f16(0.5*scale))
        // and fast GeLU against the CPU f32-scale / exact f32::tanh reference. Even sub-1e-3
        // deltas from f16 x_sc rounding or fast-tanh vs f32::tanh occasionally flip an
        // intermediate int8 Q8_G32 bucket by +/-1 after FWHT, adding up to ~1e-2 at the down
        // projection output (verified via hvx_host_verify op=5: Q2_G32_GeGLU_h6 drops from
        // 7.52e-3 to 8e-6 when the reference uses the same f16 x_sc + hvx_gelu_tanh).
        if max_diff >= 1.5e-2 {
            return Err(format!("Fused Q2 GLU oracle failed on {label}: max_abs_diff={max_diff:.6}").into());
        }
        rpc.free_rpcmem(g_rpc);
        rpc.free_rpcmem(u_rpc);
        rpc.free_rpcmem(d_rpc);
        rpc.free_rpcmem(x_rpc_g);
        rpc.free_rpcmem(y_rpc_g);
    }

    rpc.close(handle);
    Ok(())
}
