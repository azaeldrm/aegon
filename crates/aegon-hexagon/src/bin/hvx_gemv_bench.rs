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
use aegon_hexagon::fastrpc::{
    format_hmx_init_status, read_hexagon_hmx_env, read_hvx_udma_env, FastRpc, RemoteArg, RemoteBuf,
};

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
const _: () = {
    assert!(
        std::mem::size_of::<UdmaProbeTest>() == 64,
        "UdmaProbeTest must match DSP udma_probe_test_t (64 bytes)"
    );
    assert!(
        std::mem::size_of::<UdmaProbeReport>() == 320,
        "UdmaProbeReport must match DSP udma_probe_report_t (320 bytes)"
    );
};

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

/// Rearrange Q4_G32 nibble payload into the striped word layout expected by Method 30
/// (matches `q4_stripe_rearrange_weights` in `q4_stripe_hvx.inc`; scales unchanged).
fn q4_stripe_rearrange_matrix(legacy_mat: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut striped = legacy_mat.to_vec();
    aegon_hexagon::q4_stripe_rearrange_in_place(&mut striped, rows, cols);
    striped
}

/// Rearrange Q3_G32 `lo2` and `hi1` payloads into the 2-way striped word layout
/// expected by Method 30 subop=1/2 (matches `q3_stripe_rearrange_weights` in `q3_stripe_hvx.inc`; scales unchanged).
fn q3_stripe_rearrange_matrix(legacy_mat: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut striped = legacy_mat.to_vec();
    aegon_hexagon::q3_stripe_rearrange_in_place(&mut striped, rows, cols);
    striped
}

fn run_q4_stripe_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    wide_mode: bool,
    shape_filter: Option<&str>,
    use_l2fetch: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let shapes_core: &[(&str, usize, usize)] = &[
        ("10240x2560", 10240, 2560),
        ("9216x2560",   9216, 2560),
        ("6144x2048",   6144, 2048),
        ("4096x2560",   4096, 2560),
        ("2048x2560",   2048, 2560),
        ("2560x2048",   2560, 2048),
        ("17x2560",       17, 2560),
        ("17x2048",       17, 2048),
    ];
    let shapes_wide: &[(&str, usize, usize)] = &[
        ("6144x1536",   6144,  1536),
        ("12288x1536", 12288,  1536),
        ("2560x4096",   2560,  4096),
        ("1536x4096",   1536,  4096),
        ("2048x6144",   2048,  6144),
        ("1536x6144",   1536,  6144),
        ("2560x9216",   2560,  9216),
        ("2560x10240",  2560, 10240),
        ("1536x12288",  1536, 12288),
        ("17x1536",       17,  1536),
    ];
    let shapes = if wide_mode { shapes_wide } else { shapes_core };
    let suite_flag = if wide_mode { "--q4wide" } else { "--q4stripe" };
    let max_b = 4usize;
    let warmup = 2usize;
    let repeats = 51usize;
    let udma_req = if use_l2fetch { 3u32 } else { 1u32 };
    let mode_tag = if use_l2fetch { "l2fetch" } else { "UDMA" };
    let dummy_rpc = rpc.alloc_rpcmem(128)?;
    let mut keep_mapped: Vec<*mut u8> = Vec::new();
    let mut any_fail = false;

    println!("\n=== Method 30: Striped-Weight Q4_G32 {mode_tag} Benchmark & Bit-Exact Verification ({suite_flag}) ===");
    println!("  (interleaved old vs new {mode_tag}, median of {repeats} repeats, bit-exact vs old B=1)");

    for &(label, rows, cols) in shapes {
        if let Some(flt) = shape_filter {
            if !label.contains(flt) {
                continue;
            }
        }
        let sc_off = q4_g32_scales_offset(rows, cols);
        let total = q4_g32_total_bytes(rows, cols);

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

        let mat_old = quantize_matrix_q4_g32(&w_f32, rows, cols);
        let mat_new = q4_stripe_rearrange_matrix(&mat_old, rows, cols);

        let mat_old_rpc = rpc.alloc_rpcmem(total)?;
        let mat_new_rpc = rpc.alloc_rpcmem(total)?;
        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_old_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        let y_new_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat_old.as_ptr(), mat_old_rpc, total);
            std::ptr::copy_nonoverlapping(mat_new.as_ptr(), mat_new_rpc, total);
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }

        let va_old = rpc.map_static(rpc.to_fd(mat_old_rpc)?, mat_old_rpc as u64, total)? as u32;
        let va_new = rpc.map_static(rpc.to_fd(mat_new_rpc)?, mat_new_rpc as u64, total)? as u32;
        keep_mapped.push(mat_old_rpc);
        keep_mapped.push(mat_new_rpc);
        let mut sync_old = [RemoteArg { buf: RemoteBuf { pv: mat_old_rpc.cast(), n_len: total } }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_old)?;
        let mut sync_new = [RemoteArg { buf: RemoteBuf { pv: mat_new_rpc.cast(), n_len: total } }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_new)?;

        let mut stats = [0u64; 4];

        // Collect exact B=1 reference outputs (Method 3 UDMA) for every token 0..max_b
        let mut y_ref_b1 = vec![0.0f32; max_b * rows];
        for t in 0..max_b {
            fill_output_with_canary(y_old_rpc, rows);
            let p = [rows as u32, cols as u32, sc_off as u32, 1u32, va_old, 1u32];
            let x_ptr = unsafe { x_rpc.add(t * cols * 4) };
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                RemoteArg { buf: RemoteBuf { pv: x_ptr.cast(), n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            rpc.invoke(handle, 3, 3, 2, &mut args)?;
            check_canary(y_old_rpc, rows, &format!("Q4_STRIPE ref B=1 [{label}] t={t}"))?;
            let slice = unsafe { std::slice::from_raw_parts(y_old_rpc as *const f32, rows) };
            y_ref_b1[t * rows..(t + 1) * rows].copy_from_slice(slice);
        }

        for batch in 1..=max_b {
            let n_out = batch * rows;
            let mut old_ticks = Vec::with_capacity(repeats);
            let mut new_ticks = Vec::with_capacity(repeats);
            let mut fl_old_acc = 0u32;
            let mut fl_new_acc = 0u32;

            let run_old = |check: bool| -> Result<(u64, u32), Box<dyn std::error::Error>> {
                if check {
                    fill_output_with_canary(y_old_rpc, n_out);
                }
                let mut st = [0u64; 4];
                if batch == 1 {
                    let old_mode = if use_l2fetch { 0u32 } else { 1u32 };
                    let p = [rows as u32, cols as u32, sc_off as u32, 1u32, va_old, old_mode];
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: rows * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                    ];
                    rpc.invoke(handle, 3, 3, 2, &mut args)?;
                } else {
                    let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, va_old, udma_req];
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: n_out * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                    ];
                    rpc.invoke(handle, 10, 3, 2, &mut args)?;
                }
                if check {
                    check_canary(y_old_rpc, n_out, &format!("Q4_STRIPE old [{label}] B={batch}"))?;
                }
                Ok((st[1], (st[3] >> 32) as u32))
            };

            let run_new = |check: bool| -> Result<(u64, u32), Box<dyn std::error::Error>> {
                if check {
                    fill_output_with_canary(y_new_rpc, n_out);
                }
                let mut st = [0u64; 4];
                let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, va_new, udma_req];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_new_rpc.cast(), n_len: n_out * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                ];
                rpc.invoke(handle, 30, 3, 2, &mut args)?;
                if check {
                    check_canary(y_new_rpc, n_out, &format!("Q4_STRIPE new [{label}] B={batch}"))?;
                }
                Ok((st[1], (st[3] >> 32) as u32))
            };

            // Warmup + initial canary check
            for _ in 0..warmup {
                let _ = run_old(true)?;
                let _ = run_new(true)?;
            }

            // Interleaved timed repeats (alternate old-first vs new-first)
            for rep in 0..repeats {
                let check = rep + 1 == repeats;
                if (rep & 1) == 0 {
                    let (t_old, fl_o) = run_old(check)?;
                    let (t_new, fl_n) = run_new(check)?;
                    old_ticks.push(t_old);
                    new_ticks.push(t_new);
                    fl_old_acc |= fl_o;
                    fl_new_acc |= fl_n;
                } else {
                    let (t_new, fl_n) = run_new(check)?;
                    let (t_old, fl_o) = run_old(check)?;
                    old_ticks.push(t_old);
                    new_ticks.push(t_new);
                    fl_old_acc |= fl_o;
                    fl_new_acc |= fl_n;
                }
            }

            old_ticks.sort_unstable();
            new_ticks.sort_unstable();
            let old_ms = (old_ticks[repeats / 2] as f64 / UTIMER_HZ) * 1e3;
            let new_ms = (new_ticks[repeats / 2] as f64 / UTIMER_HZ) * 1e3;
            let ratio = if new_ms > 0.0 { old_ms / new_ms } else { 0.0 };

            let y_new = unsafe { std::slice::from_raw_parts(y_new_rpc as *const f32, n_out) };
            let (diff_words, first_idx, first_got, first_exp, max_abs) =
                compare_bits_exact(y_new, &y_ref_b1[..n_out]);
            let mut diff_bits = 0usize;
            for (&g, &e) in y_new.iter().zip(y_ref_b1[..n_out].iter()) {
                diff_bits += (g.to_bits() ^ e.to_bits()).count_ones() as usize;
            }

            let udma_ok = if use_l2fetch {
                true
            } else {
                (fl_old_acc & 0x7) == 0
                    && (fl_old_acc & 0x8) != 0
                    && (fl_new_acc & 0x7) == 0
                    && (fl_new_acc & 0x8) != 0
            };
            println!(
                "Q4_STRIPE [{label:<10}] B={batch}: old={old_ms:.3}ms new={new_ms:.3}ms ratio={ratio:.2}x diff_bits={diff_bits} (words={diff_words}) fl_old=0x{fl_old_acc:x} fl_new=0x{fl_new_acc:x}"
            );
            if diff_bits != 0 || !udma_ok {
                println!(
                    "  FAIL [{label}] B={batch}: diff_bits={diff_bits} diff_words={diff_words} first_idx={first_idx} got=0x{first_got:08x} exp=0x{first_exp:08x} max_abs={max_abs:.6} fl_old=0x{fl_old_acc:x} fl_new=0x{fl_new_acc:x}"
                );
                any_fail = true;
            }
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_old_rpc);
        rpc.free_rpcmem(y_new_rpc);
    }

    rpc.free_rpcmem(dummy_rpc);
    for p in keep_mapped {
        rpc.free_rpcmem(p);
    }
    if any_fail {
        return Err("Q4 striped-weight benchmark/verification FAILED".into());
    }
    println!("\nALL Q4_G32 striped-weight benchmarks passed (0 differing bits, 0 canary errors, UDMA clean).");
    Ok(())
}

fn run_q3_stripe_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    wide_mode: bool,
    shape_filter: Option<&str>,
    use_l2fetch: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let shapes_core: &[(&str, usize, usize)] = &[
        ("10240x2560", 10240, 2560),
        ("9216x2560",   9216, 2560),
        ("6144x2048",   6144, 2048),
        ("6144x1536",   6144, 1536),
        ("12288x1536", 12288, 1536),
        ("17x2560",       17, 2560),
        ("17x2048",       17, 2048),
        ("17x1536",       17, 1536),
    ];
    let shapes_wide: &[(&str, usize, usize)] = &[
        ("2560x4096",   2560,  4096),
        ("2048x6144",   2048,  6144),
        ("1536x6144",   1536,  6144),
        ("2560x9216",   2560,  9216),
        ("2560x10240",  2560, 10240),
        ("1536x12288",  1536, 12288),
        ("17x9216",       17,  9216),
    ];
    let shapes = if wide_mode { shapes_wide } else { shapes_core };
    let suite_flag = if wide_mode { "--q3wide" } else { "--q3stripe" };
    let max_b = 4usize;
    let warmup = 2usize;
    let repeats = 51usize;
    let udma_req = if use_l2fetch { 3u32 } else { 1u32 };
    let old_udma = if use_l2fetch { 0u32 } else { 1u32 };
    let mode_tag = if use_l2fetch { "l2fetch" } else { "UDMA" };
    let dummy_rpc = rpc.alloc_rpcmem(128)?;
    let mut keep_mapped: Vec<*mut u8> = Vec::new();
    let mut any_fail = false;

    println!("\n=== Method 30 subop=1: Striped-Weight Q3_G32 {mode_tag} Benchmark & Bit-Exact Verification ({suite_flag}) ===");
    println!("  (interleaved old Method 19 vs new Method 30 subop=1, median of {repeats} repeats, bit-exact vs old B=1)");

    for &(label, rows, cols) in shapes {
        if let Some(flt) = shape_filter {
            if !label.contains(flt) {
                continue;
            }
        }
        let hi1_off = q3_g32_hi1_offset(rows, cols);
        let sc_off = q3_g32_scales_offset(rows, cols);
        let total = q3_g32_total_bytes(rows, cols);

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

        let mat_old = quantize_matrix_q3_g32(&w_f32, rows, cols);
        let mat_new = q3_stripe_rearrange_matrix(&mat_old, rows, cols);

        let mat_old_rpc = rpc.alloc_rpcmem(total)?;
        let mat_new_rpc = rpc.alloc_rpcmem(total)?;
        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_old_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        let y_new_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat_old.as_ptr(), mat_old_rpc, total);
            std::ptr::copy_nonoverlapping(mat_new.as_ptr(), mat_new_rpc, total);
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }

        let va_old = rpc.map_static(rpc.to_fd(mat_old_rpc)?, mat_old_rpc as u64, total)? as u32;
        let va_new = rpc.map_static(rpc.to_fd(mat_new_rpc)?, mat_new_rpc as u64, total)? as u32;
        keep_mapped.push(mat_old_rpc);
        keep_mapped.push(mat_new_rpc);
        let mut sync_old = [RemoteArg { buf: RemoteBuf { pv: mat_old_rpc.cast(), n_len: total } }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_old)?;
        let mut sync_new = [RemoteArg { buf: RemoteBuf { pv: mat_new_rpc.cast(), n_len: total } }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_new)?;

        let mut stats = [0u64; 4];

        // Exact B=1 reference (Method 19) for every token 0..max_b
        let mut y_ref_b1 = vec![0.0f32; max_b * rows];
        for t in 0..max_b {
            fill_output_with_canary(y_old_rpc, rows);
            let p = [rows as u32, cols as u32, hi1_off as u32, sc_off as u32, 1u32, 1u32, va_old, old_udma];
            let x_ptr = unsafe { x_rpc.add(t * cols * 4) };
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                RemoteArg { buf: RemoteBuf { pv: x_ptr.cast(), n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            rpc.invoke(handle, 19, 3, 2, &mut args)?;
            check_canary(y_old_rpc, rows, &format!("Q3_STRIPE ref B=1 [{label}] t={t}"))?;
            let slice = unsafe { std::slice::from_raw_parts(y_old_rpc as *const f32, rows) };
            y_ref_b1[t * rows..(t + 1) * rows].copy_from_slice(slice);
        }

        for batch in 1..=max_b {
            let n_out = batch * rows;
            let mut old_ticks = Vec::with_capacity(repeats);
            let mut new_ticks = Vec::with_capacity(repeats);
            let mut fl_old_acc = 0u32;
            let mut fl_new_acc = 0u32;

            let run_old = |check: bool| -> Result<(u64, u32), Box<dyn std::error::Error>> {
                if check {
                    fill_output_with_canary(y_old_rpc, n_out);
                }
                let mut st = [0u64; 4];
                let p = [rows as u32, cols as u32, hi1_off as u32, sc_off as u32, batch as u32, 1u32, va_old, old_udma];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: n_out * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                ];
                rpc.invoke(handle, 19, 3, 2, &mut args)?;
                if check {
                    check_canary(y_old_rpc, n_out, &format!("Q3_STRIPE old [{label}] B={batch}"))?;
                }
                Ok((st[1], (st[3] >> 32) as u32))
            };

            let run_new = |check: bool| -> Result<(u64, u32), Box<dyn std::error::Error>> {
                if check {
                    fill_output_with_canary(y_new_rpc, n_out);
                }
                let mut st = [0u64; 4];
                let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, va_new, udma_req, 64u32, 1u32, hi1_off as u32];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_new_rpc.cast(), n_len: n_out * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                ];
                rpc.invoke(handle, 30, 3, 2, &mut args)?;
                if check {
                    check_canary(y_new_rpc, n_out, &format!("Q3_STRIPE new [{label}] B={batch}"))?;
                }
                Ok((st[1], (st[3] >> 32) as u32))
            };

            for _ in 0..warmup {
                let _ = run_old(true)?;
                let _ = run_new(true)?;
            }
            for rep in 0..repeats {
                let check = rep + 1 == repeats;
                if (rep & 1) == 0 {
                    let (t_old, fl_o) = run_old(check)?;
                    let (t_new, fl_n) = run_new(check)?;
                    old_ticks.push(t_old);
                    new_ticks.push(t_new);
                    fl_old_acc |= fl_o;
                    fl_new_acc |= fl_n;
                } else {
                    let (t_new, fl_n) = run_new(check)?;
                    let (t_old, fl_o) = run_old(check)?;
                    old_ticks.push(t_old);
                    new_ticks.push(t_new);
                    fl_old_acc |= fl_o;
                    fl_new_acc |= fl_n;
                }
            }

            old_ticks.sort_unstable();
            new_ticks.sort_unstable();
            let old_ms = (old_ticks[repeats / 2] as f64 / UTIMER_HZ) * 1e3;
            let new_ms = (new_ticks[repeats / 2] as f64 / UTIMER_HZ) * 1e3;
            let ratio = if new_ms > 0.0 { old_ms / new_ms } else { 0.0 };

            let y_new = unsafe { std::slice::from_raw_parts(y_new_rpc as *const f32, n_out) };
            let (diff_words, first_idx, first_got, first_exp, max_abs) =
                compare_bits_exact(y_new, &y_ref_b1[..n_out]);
            let mut diff_bits = 0usize;
            for (&g, &e) in y_new.iter().zip(y_ref_b1[..n_out].iter()) {
                diff_bits += (g.to_bits() ^ e.to_bits()).count_ones() as usize;
            }

            let udma_ok = if use_l2fetch {
                true
            } else {
                (fl_old_acc & 0x7) == 0
                    && (fl_old_acc & 0x8) != 0
                    && (fl_new_acc & 0x7) == 0
                    && (fl_new_acc & 0x8) != 0
            };
            println!(
                "Q3_STRIPE [{label:<10}] B={batch}: old={old_ms:.3}ms new={new_ms:.3}ms ratio={ratio:.2}x diff_bits={diff_bits} (words={diff_words}) fl_old=0x{fl_old_acc:x} fl_new=0x{fl_new_acc:x}"
            );
            if diff_bits != 0 || !udma_ok {
                println!(
                    "  FAIL [{label}] B={batch}: diff_bits={diff_bits} diff_words={diff_words} first_idx={first_idx} got=0x{first_got:08x} exp=0x{first_exp:08x} max_abs={max_abs:.6} fl_old=0x{fl_old_acc:x} fl_new=0x{fl_new_acc:x}"
                );
                any_fail = true;
            }
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_old_rpc);
        rpc.free_rpcmem(y_new_rpc);
    }

    rpc.free_rpcmem(dummy_rpc);
    for p in keep_mapped {
        rpc.free_rpcmem(p);
    }
    if any_fail {
        return Err("Q3 striped-weight benchmark/verification FAILED".into());
    }
    println!("\nALL Q3_G32 striped-weight benchmarks passed (0 differing bits, 0 canary errors, UDMA clean).");
    Ok(())
}

fn run_glu_stripe_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    is_q3: bool,
    shape_filter: Option<&str>,
    use_l2fetch: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // (label, rows=inter, cols=hs, is_silu, dst_dtype: 0=Q4, 1=Q3, dst_had_log2)
    let shapes_q3: &[(&str, usize, usize, u32, u32, u32)] = &[
        ("10240x2560", 10240, 2560, 0, 1, 0), // Gemma 4 E4B GeGLU
        ("9216x2560",   9216, 2560, 1, 1, 0), // Qwen3.5-4B SwiGLU
        ("6144x2048",   6144, 2048, 1, 1, 0), // Qwen3.5-2B SwiGLU
        ("6144x1536",   6144, 1536, 0, 1, 0), // Gemma 4 E2B L1..14 GeGLU
        ("12288x1536", 12288, 1536, 0, 1, 0), // Gemma 4 E2B L15..32 GeGLU
    ];
    let shapes_q4: &[(&str, usize, usize, u32, u32, u32)] = &[
        ("10240x2560", 10240, 2560, 0, 0, 0), // Gemma 4 E4B edge L0/L40/L41
        ("9216x2560",   9216, 2560, 1, 0, 0), // Qwen3.5-4B edge L0/L30/L31
        ("6144x2048",   6144, 2048, 1, 0, 0), // Qwen3.5-2B edge L0/L22/L23
        ("6144x1536",   6144, 1536, 0, 0, 0), // Gemma 4 E2B edge L0
        ("12288x1536", 12288, 1536, 0, 0, 0), // Gemma 4 E2B edge L33/L34
    ];
    let shapes = if is_q3 { shapes_q3 } else { shapes_q4 };
    let tag = if is_q3 { "Q3_GLU" } else { "Q4_GLU" };
    let subop_new = if is_q3 { 2u32 } else { 3u32 };
    let subop_old = if is_q3 { 4u32 } else { 5u32 };
    let max_b = 4usize;
    let warmup = 2usize;
    let repeats = 31usize;
    let udma_req = if use_l2fetch { 3u32 } else { 1u32 };
    let mode_tag = if use_l2fetch { "l2fetch" } else { "UDMA" };
    let dummy_rpc = rpc.alloc_rpcmem(128)?;
    let mut keep_mapped: Vec<*mut u8> = Vec::new();
    let mut any_fail = false;

    println!("\n=== Method 30 subop={subop_new}/{subop_old}: Striped Fused {tag} {mode_tag} Benchmark & Bit-Exact Verification ===");
    println!("  (interleaved legacy vs striped fused gate+up+GLU+quant, median of {repeats} repeats, 0-bit exact on quantized dst)");

    for &(label, rows, cols, is_silu, dst_dtype, dst_had) in shapes {
        if let Some(flt) = shape_filter {
            if !label.contains(flt) {
                continue;
            }
        }
        let hi1_off = if is_q3 { q3_g32_hi1_offset(rows, cols) } else { 0 };
        let sc_off = if is_q3 { q3_g32_scales_offset(rows, cols) } else { q4_g32_scales_offset(rows, cols) };
        let one_bytes = if is_q3 { q3_g32_total_bytes(rows, cols) } else { q4_g32_total_bytes(rows, cols) };
        let up_off = (one_bytes + 127) & !127;
        let total = up_off + one_bytes;

        let mut wg_f32 = vec![0.0f32; rows * cols];
        let mut wu_f32 = vec![0.0f32; rows * cols];
        for (i, w) in wg_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            *w = v * 0.08;
        }
        for (i, w) in wu_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(22695477).wrapping_add(1) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            *w = v * 0.08;
        }
        let mut x_all = vec![0.0f32; max_b * cols];
        for t in 0..max_b {
            for c in 0..cols {
                x_all[t * cols + c] =
                    (((c as f32) * (0.11 + 0.03 * t as f32) + (t as f32) * 0.73).sin()) * 0.75
                        + (((c as f32) * 0.05 - (t as f32) * 0.29).cos()) * 0.25;
            }
        }

        let (g_old, u_old, g_new, u_new) = if is_q3 {
            let go = quantize_matrix_q3_g32(&wg_f32, rows, cols);
            let uo = quantize_matrix_q3_g32(&wu_f32, rows, cols);
            let gn = q3_stripe_rearrange_matrix(&go, rows, cols);
            let un = q3_stripe_rearrange_matrix(&uo, rows, cols);
            (go, uo, gn, un)
        } else {
            let go = quantize_matrix_q4_g32(&wg_f32, rows, cols);
            let uo = quantize_matrix_q4_g32(&wu_f32, rows, cols);
            let gn = q4_stripe_rearrange_matrix(&go, rows, cols);
            let un = q4_stripe_rearrange_matrix(&uo, rows, cols);
            (go, uo, gn, un)
        };

        let mat_old_rpc = rpc.alloc_rpcmem(total)?;
        let mat_new_rpc = rpc.alloc_rpcmem(total)?;
        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let tok_out_bytes = rows + (rows / 16) + (rows / 8);
        let max_out_bytes = max_b * tok_out_bytes;
        let out_old_rpc = rpc.alloc_rpcmem(max_out_bytes + 256)?;
        let out_new_rpc = rpc.alloc_rpcmem(max_out_bytes + 256)?;
        unsafe {
            std::ptr::copy_nonoverlapping(g_old.as_ptr(), mat_old_rpc, one_bytes);
            std::ptr::copy_nonoverlapping(u_old.as_ptr(), mat_old_rpc.add(up_off), one_bytes);
            std::ptr::copy_nonoverlapping(g_new.as_ptr(), mat_new_rpc, one_bytes);
            std::ptr::copy_nonoverlapping(u_new.as_ptr(), mat_new_rpc.add(up_off), one_bytes);
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }

        let va_old = rpc.map_static(rpc.to_fd(mat_old_rpc)?, mat_old_rpc as u64, total)? as u32;
        let va_new = rpc.map_static(rpc.to_fd(mat_new_rpc)?, mat_new_rpc as u64, total)? as u32;
        keep_mapped.push(mat_old_rpc);
        keep_mapped.push(mat_new_rpc);
        let mut sync_old = [RemoteArg { buf: RemoteBuf { pv: mat_old_rpc.cast(), n_len: total } }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_old)?;
        let mut sync_new = [RemoteArg { buf: RemoteBuf { pv: mat_new_rpc.cast(), n_len: total } }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_new)?;

        for batch in 1..=max_b {
            let out_bytes = batch * tok_out_bytes;
            let mut old_ticks = Vec::with_capacity(repeats);
            let mut new_ticks = Vec::with_capacity(repeats);
            let mut fl_old_acc = 0u32;
            let mut fl_new_acc = 0u32;

            let run_one = |subop: u32, va: u32, out_ptr: *mut u8| -> Result<(u64, u32), Box<dyn std::error::Error>> {
                let mut st = [0u64; 4];
                let p = [
                    rows as u32, cols as u32, sc_off as u32, batch as u32, va, udma_req, 64u32,
                    subop, hi1_off as u32, up_off as u32, is_silu, dst_dtype, dst_had, 0u32,
                ];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: out_ptr.cast(), n_len: out_bytes } },
                    RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                ];
                rpc.invoke(handle, 30, 3, 2, &mut args)?;
                Ok((st[1], (st[3] >> 32) as u32))
            };

            for _ in 0..warmup {
                let _ = run_one(subop_old, va_old, out_old_rpc)?;
                let _ = run_one(subop_new, va_new, out_new_rpc)?;
            }
            for rep in 0..repeats {
                if (rep & 1) == 0 {
                    let (to, fo) = run_one(subop_old, va_old, out_old_rpc)?;
                    let (tn, fn_) = run_one(subop_new, va_new, out_new_rpc)?;
                    old_ticks.push(to); new_ticks.push(tn);
                    fl_old_acc |= fo; fl_new_acc |= fn_;
                } else {
                    let (tn, fn_) = run_one(subop_new, va_new, out_new_rpc)?;
                    let (to, fo) = run_one(subop_old, va_old, out_old_rpc)?;
                    old_ticks.push(to); new_ticks.push(tn);
                    fl_old_acc |= fo; fl_new_acc |= fn_;
                }
            }

            old_ticks.sort_unstable();
            new_ticks.sort_unstable();
            let old_ms = (old_ticks[repeats / 2] as f64 / UTIMER_HZ) * 1e3;
            let new_ms = (new_ticks[repeats / 2] as f64 / UTIMER_HZ) * 1e3;
            let ratio = if new_ms > 0.0 { old_ms / new_ms } else { 0.0 };

            let got = unsafe { std::slice::from_raw_parts(out_new_rpc as *const u8, out_bytes) };
            let exp = unsafe { std::slice::from_raw_parts(out_old_rpc as *const u8, out_bytes) };
            let mut diff_bits = 0usize;
            let mut diff_bytes = 0usize;
            let mut first_off = 0usize;
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                if g != e {
                    if diff_bytes == 0 { first_off = i; }
                    diff_bytes += 1;
                    diff_bits += (g ^ e).count_ones() as usize;
                }
            }

            let udma_ok = if use_l2fetch {
                true
            } else {
                (fl_old_acc & 0x7) == 0
                    && (fl_old_acc & 0x8) != 0
                    && (fl_new_acc & 0x7) == 0
                    && (fl_new_acc & 0x8) != 0
            };
            let act_name = if is_silu != 0 { "SwiGLU" } else { "GeGLU" };
            println!(
                "{tag} [{label:<10} {act_name:<6}] B={batch}: old={old_ms:.3}ms new={new_ms:.3}ms ratio={ratio:.2}x diff_bits={diff_bits} (bytes={diff_bytes}/{out_bytes}) fl_old=0x{fl_old_acc:x} fl_new=0x{fl_new_acc:x}"
            );
            if diff_bits != 0 || !udma_ok {
                println!(
                    "  FAIL {tag} [{label}] B={batch}: first_off={first_off} got=0x{:02x} exp=0x{:02x} fl_old=0x{fl_old_acc:x} fl_new=0x{fl_new_acc:x}",
                    got[first_off], exp[first_off]
                );
                any_fail = true;
            }
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(out_old_rpc);
        rpc.free_rpcmem(out_new_rpc);
    }

    rpc.free_rpcmem(dummy_rpc);
    for p in keep_mapped {
        rpc.free_rpcmem(p);
    }
    if any_fail {
        return Err(format!("{tag} striped-weight benchmark/verification FAILED").into());
    }
    println!("\nALL {tag} striped-weight benchmarks passed (0 differing bits, UDMA clean).");
    Ok(())
}

fn run_prefill_stripe_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    is_q3: bool,
    shape_filter: Option<&str>,
    use_l2fetch: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let shapes: &[(&str, usize, usize)] = if is_q3 {
        &[
            ("10240x2560", 10240,  2560),
            ("6144x2048",   6144,  2048),
            ("6144x1536",   6144,  1536),
        ]
    } else {
        &[
            ("10240x2560", 10240,  2560),
            ("6144x2048",   6144,  2048),
            ("6144x1536",   6144,  1536),
            ("2560x4096",   2560,  4096),
            ("2560x9216",   2560,  9216),
            ("2560x10240",  2560, 10240),
        ]
    };
    let batches: &[usize] = if is_q3 { &[7, 8, 16, 32] } else { &[8, 16, 32] };
    let max_b = 32usize;
    let warmup = 1usize;
    let repeats = 15usize;
    let udma_req = if use_l2fetch { 3u32 } else { 1u32 };
    let old_q3_udma = if use_l2fetch { 0u32 } else { 1u32 };
    let mode_tag = if use_l2fetch { "l2fetch" } else { "UDMA" };
    let tag = if is_q3 { "Q3_PREFILL" } else { "Q4_PREFILL" };
    let dummy_rpc = rpc.alloc_rpcmem(128)?;
    let mut keep_mapped: Vec<*mut u8> = Vec::new();
    let mut any_fail = false;

    println!("\n=== Striped {tag} B=8/16/32 {mode_tag} Benchmark & Bit-Exact Verification ===");
    println!("  (interleaved legacy vs striped, median of {repeats} repeats, 0-bit exact vs old B=1)");

    for &(label, rows, cols) in shapes {
        if let Some(flt) = shape_filter {
            if !label.contains(flt) {
                continue;
            }
        }
        let hi1_off = if is_q3 { q3_g32_hi1_offset(rows, cols) } else { 0 };
        let sc_off = if is_q3 { q3_g32_scales_offset(rows, cols) } else { q4_g32_scales_offset(rows, cols) };
        let total = if is_q3 { q3_g32_total_bytes(rows, cols) } else { q4_g32_total_bytes(rows, cols) };

        let mut w_f32 = vec![0.0f32; rows * cols];
        for (i, w) in w_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
            *w = v * 0.09;
        }
        let mut x_all = vec![0.0f32; max_b * cols];
        for t in 0..max_b {
            for c in 0..cols {
                x_all[t * cols + c] =
                    (((c as f32) * (0.11 + 0.01 * t as f32) + (t as f32) * 0.53).sin()) * 0.75
                        + (((c as f32) * 0.05 - (t as f32) * 0.19).cos()) * 0.25;
            }
        }

        let (mat_old, mat_new) = if is_q3 {
            let mo = quantize_matrix_q3_g32(&w_f32, rows, cols);
            let mn = q3_stripe_rearrange_matrix(&mo, rows, cols);
            (mo, mn)
        } else {
            let mo = quantize_matrix_q4_g32(&w_f32, rows, cols);
            let mn = q4_stripe_rearrange_matrix(&mo, rows, cols);
            (mo, mn)
        };

        let mat_old_rpc = rpc.alloc_rpcmem(total)?;
        let mat_new_rpc = rpc.alloc_rpcmem(total)?;
        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_old_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        let y_new_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat_old.as_ptr(), mat_old_rpc, total);
            std::ptr::copy_nonoverlapping(mat_new.as_ptr(), mat_new_rpc, total);
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }

        let va_old = rpc.map_static(rpc.to_fd(mat_old_rpc)?, mat_old_rpc as u64, total)? as u32;
        let va_new = rpc.map_static(rpc.to_fd(mat_new_rpc)?, mat_new_rpc as u64, total)? as u32;
        keep_mapped.push(mat_old_rpc);
        keep_mapped.push(mat_new_rpc);
        let mut sync_old = [RemoteArg { buf: RemoteBuf { pv: mat_old_rpc.cast(), n_len: total } }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_old)?;
        let mut sync_new = [RemoteArg { buf: RemoteBuf { pv: mat_new_rpc.cast(), n_len: total } }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_new)?;

        // Collect B=1 exact ref for every token 0..max_b
        let mut y_ref_b1 = vec![0.0f32; max_b * rows];
        let mut stats = [0u64; 4];
        for t in 0..max_b {
            let x_ptr = unsafe { x_rpc.add(t * cols * 4) };
            if is_q3 {
                let p = [rows as u32, cols as u32, hi1_off as u32, sc_off as u32, 1u32, 1u32, va_old, old_q3_udma];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                    RemoteArg { buf: RemoteBuf { pv: x_ptr.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 19, 3, 2, &mut args)?;
            } else {
                let old_m = if use_l2fetch { 0u32 } else { 1u32 };
                let p = [rows as u32, cols as u32, sc_off as u32, 1u32, va_old, old_m];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                    RemoteArg { buf: RemoteBuf { pv: x_ptr.cast(), n_len: cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                    RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                rpc.invoke(handle, 3, 3, 2, &mut args)?;
            }
            let slice = unsafe { std::slice::from_raw_parts(y_old_rpc as *const f32, rows) };
            y_ref_b1[t * rows..(t + 1) * rows].copy_from_slice(slice);
        }

        for &batch in batches {
            let n_out = batch * rows;
            let mut old_ticks = Vec::with_capacity(repeats);
            let mut new_ticks = Vec::with_capacity(repeats);
            let mut fl_old_acc = 0u32;
            let mut fl_new_acc = 0u32;

            let run_old = |check: bool| -> Result<(u64, u32), Box<dyn std::error::Error>> {
                if check { fill_output_with_canary(y_old_rpc, n_out); }
                let mut st = [0u64; 4];
                if is_q3 {
                    let p = [rows as u32, cols as u32, hi1_off as u32, sc_off as u32, batch as u32, 1u32, va_old, old_q3_udma];
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: n_out * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                    ];
                    rpc.invoke(handle, 19, 3, 2, &mut args)?;
                } else {
                    let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, va_old, udma_req];
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_old_rpc.cast(), n_len: n_out * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                    ];
                    rpc.invoke(handle, 10, 3, 2, &mut args)?;
                }
                if check { check_canary(y_old_rpc, n_out, &format!("{tag} old [{label}] B={batch}"))?; }
                Ok((st[1], (st[3] >> 32) as u32))
            };

            let run_new = |check: bool| -> Result<(u64, u32), Box<dyn std::error::Error>> {
                if check { fill_output_with_canary(y_new_rpc, n_out); }
                let mut st = [0u64; 4];
                if is_q3 {
                    let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, va_new, udma_req, 64u32, 1u32, hi1_off as u32];
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_new_rpc.cast(), n_len: n_out * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                    ];
                    rpc.invoke(handle, 30, 3, 2, &mut args)?;
                } else {
                    let p = [rows as u32, cols as u32, sc_off as u32, batch as u32, va_new, udma_req, 64u32, 0u32];
                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                        RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: p.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&p) } },
                        RemoteArg { buf: RemoteBuf { pv: y_new_rpc.cast(), n_len: n_out * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: st.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&st) } },
                    ];
                    rpc.invoke(handle, 30, 3, 2, &mut args)?;
                }
                if check { check_canary(y_new_rpc, n_out, &format!("{tag} new [{label}] B={batch}"))?; }
                Ok((st[1], (st[3] >> 32) as u32))
            };

            for _ in 0..warmup {
                let _ = run_old(true)?;
                let _ = run_new(true)?;
            }
            for rep in 0..repeats {
                let check = rep + 1 == repeats;
                if (rep & 1) == 0 {
                    let (to, fo) = run_old(check)?;
                    let (tn, fn_) = run_new(check)?;
                    old_ticks.push(to); new_ticks.push(tn);
                    fl_old_acc |= fo; fl_new_acc |= fn_;
                } else {
                    let (tn, fn_) = run_new(check)?;
                    let (to, fo) = run_old(check)?;
                    old_ticks.push(to); new_ticks.push(tn);
                    fl_old_acc |= fo; fl_new_acc |= fn_;
                }
            }

            old_ticks.sort_unstable();
            new_ticks.sort_unstable();
            let old_ms = (old_ticks[repeats / 2] as f64 / UTIMER_HZ) * 1e3;
            let new_ms = (new_ticks[repeats / 2] as f64 / UTIMER_HZ) * 1e3;
            let ratio = if new_ms > 0.0 { old_ms / new_ms } else { 0.0 };

            let y_new = unsafe { std::slice::from_raw_parts(y_new_rpc as *const f32, n_out) };
            let (diff_words, first_idx, first_got, first_exp, max_abs) =
                compare_bits_exact(y_new, &y_ref_b1[..n_out]);
            let mut diff_bits = 0usize;
            for (&g, &e) in y_new.iter().zip(y_ref_b1[..n_out].iter()) {
                diff_bits += (g.to_bits() ^ e.to_bits()).count_ones() as usize;
            }
            println!(
                "{tag} [{label:<10}] B={batch:<2}: old={old_ms:.3}ms new={new_ms:.3}ms ratio={ratio:.2}x diff_bits={diff_bits} (words={diff_words}) fl_old=0x{fl_old_acc:x} fl_new=0x{fl_new_acc:x}"
            );
            if diff_bits != 0 {
                println!(
                    "  FAIL {tag} [{label}] B={batch}: first_idx={first_idx} got=0x{first_got:08x} exp=0x{first_exp:08x} max_abs={max_abs:.6}"
                );
                any_fail = true;
            }
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_old_rpc);
        rpc.free_rpcmem(y_new_rpc);
    }

    rpc.free_rpcmem(dummy_rpc);
    for p in keep_mapped {
        rpc.free_rpcmem(p);
    }
    if any_fail {
        return Err(format!("{tag} benchmark/verification FAILED").into());
    }
    println!("\nALL {tag} benchmarks passed (0 differing bits, 0 canary errors).");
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

struct MappedRpcBuf<'a> {
    rpc: &'a FastRpc,
    ptr: *mut u8,
    va: u64,
    size: usize,
}

impl<'a> MappedRpcBuf<'a> {
    fn alloc(rpc: &'a FastRpc, handle: u64, size: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let ptr = rpc.alloc_rpcmem(size)?;
        let fd = match rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                rpc.free_rpcmem(ptr);
                return Err(e.into());
            }
        };
        let va = match rpc.map_static(fd, ptr as u64, size) {
            Ok(va) => va,
            Err(e) => {
                rpc.free_rpcmem(ptr);
                return Err(e.into());
            }
        };
        let mut me = Self { rpc, ptr, va, size };
        me.sync_to_dsp(handle)?;
        Ok(me)
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` was allocated with `self.size` bytes via rpcmem.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` was allocated with `self.size` bytes via rpcmem.
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }

    fn sync_to_dsp(&mut self, handle: u64) -> Result<(), Box<dyn std::error::Error>> {
        let mut sync = [RemoteArg {
            buf: RemoteBuf {
                pv: self.ptr.cast(),
                n_len: self.size,
            },
        }];
        self.rpc.invoke(handle, 6, 1, 0, &mut sync)?;
        Ok(())
    }

    fn va_u32(&self) -> u32 {
        self.va as u32
    }
}

impl Drop for MappedRpcBuf<'_> {
    fn drop(&mut self) {
        self.rpc.unmap_static(self.va, self.size);
        self.rpc.free_rpcmem(self.ptr);
    }
}

#[inline]
fn q8_g32_layout(rows: usize, cols: usize) -> (usize, usize, usize, usize) {
    let qs_bytes = rows * cols;
    let sc_off = (qs_bytes + 127) & !127;
    let sc_bytes = rows * (cols / 32) * 2;
    let total_bytes = sc_off + sc_bytes;
    let stride_128 = (total_bytes + 127) & !127;
    let weight_bytes = qs_bytes + sc_bytes;
    (sc_off, total_bytes, stride_128, weight_bytes)
}

fn fill_q8_matrix_blob(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    seed: u64,
    scale_lut: &[u16; 256],
    extreme: bool,
) {
    let qs_bytes = rows * cols;
    let (sc_off, total_bytes, _, _) = q8_g32_layout(rows, cols);
    let n_sc = rows * (cols / 32);
    if extreme {
        for (i, b) in dst[..qs_bytes].iter_mut().enumerate() {
            *b = if (i & 3) == 0 {
                (-128i8) as u8
            } else if (i & 3) == 1 {
                127u8
            } else if (i & 3) == 2 {
                (-128i8) as u8
            } else {
                (-127i8) as u8
            };
        }
        dst[qs_bytes..sc_off].fill(0);
        let sc_bytes = &mut dst[sc_off..sc_off + n_sc * 2];
        let p_sc = f32_to_f16(0.0078125f32).to_le_bytes();
        let n_sc_b = f32_to_f16(-0.0078125f32).to_le_bytes();
        for g in 0..n_sc {
            let b = if (g & 3) == 0 { n_sc_b } else { p_sc };
            sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&b);
        }
    } else {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut i = 0usize;
        while i + 8 <= qs_bytes {
            dst[i..i + 8].copy_from_slice(&next_u64().to_le_bytes());
            i += 8;
        }
        while i < qs_bytes {
            dst[i] = (next_u64() & 0xFF) as u8;
            i += 1;
        }
        dst[qs_bytes..sc_off].fill(0);
        let sc_bytes = &mut dst[sc_off..sc_off + n_sc * 2];
        for g in 0..n_sc {
            let h = scale_lut[(next_u64() & 0xFF) as usize];
            sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    dst[total_bytes..].fill(0);
}

fn cpu_q8_g32_gemv_ref(
    mat: &[u8],
    sc_off: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let n_groups = cols / 32;
    let mut xq = vec![0i8; cols];
    let mut xsc = vec![0.0f32; n_groups];
    let mut xsum = vec![0i32; n_groups];
    quantize_act_q8_g32(x, &mut xq, &mut xsc, &mut xsum);

    let mut y = vec![0.0f32; rows];
    let mut l1 = vec![0.0f32; rows];
    let sc_bytes = &mat[sc_off..];
    for r in 0..rows {
        let wq = &mat[r * cols..(r + 1) * cols];
        let ws_off = r * n_groups * 2;
        let mut acc = 0.0f32;
        let mut norm1 = 0.0f32;
        for g in 0..n_groups {
            let mut dot = 0i32;
            let base = g * 32;
            for j in 0..32 {
                dot += (wq[base + j] as i8 as i32) * (xq[base + j] as i32);
            }
            let ws_bits = u16::from_le_bytes([sc_bytes[ws_off + g * 2], sc_bytes[ws_off + g * 2 + 1]]);
            let term = (dot as f32) * (f16_to_f32(ws_bits) * xsc[g]);
            acc += term;
            norm1 += term.abs();
        }
        y[r] = acc;
        l1[r] = norm1;
    }
    (y, l1)
}

fn invoke_q8_bench_call(
    rpc: &FastRpc,
    handle: u64,
    mode: u32,
    rows: usize,
    cols: usize,
    pool_va: u32,
    sc_off: usize,
    mat_stride: usize,
    num_pool: usize,
    iters: u32,
    udma_mode: u32,
    n_clusters: usize,
    total_clusters: usize,
    slot0: usize,
    quant_each: u32,
    x: &[f32],
    cluster_ids: &[u32],
    y_out: &mut [f32],
) -> Result<[u64; 8], Box<dyn std::error::Error>> {
    let params: [u32; 14] = [
        3u32, // MTP_SUBOP_Q8_BENCH
        mode,
        rows as u32,
        cols as u32,
        pool_va,
        sc_off as u32,
        mat_stride as u32,
        num_pool as u32,
        iters,
        udma_mode,
        n_clusters as u32,
        total_clusters as u32,
        slot0 as u32,
        quant_each,
    ];
    let dummy_cids = [0u32; 1];
    let cids = if cluster_ids.is_empty() { &dummy_cids[..] } else { cluster_ids };
    let mut stats = [0u64; 8];
    let mut args = [
        RemoteArg {
            buf: RemoteBuf {
                pv: params.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(&params),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: x.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(x),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: cids.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(cids),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: y_out.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(y_out),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: stats.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&stats),
            },
        },
    ];
    rpc.invoke(handle, 31, 3, 2, &mut args)?;
    Ok(stats)
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if (n & 1) == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn count_diff_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn run_q8_gate_bench_suite(
    rpc: &FastRpc,
    handle: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Method 31 Sub-op 3: Q8_G32 HVX Kernel Gate Verification & Interleaved DDR Benchmark (--q8-gate) ===");
    run_udma_probe_pair(rpc, handle)?;

    let mut scale_lut = [0u16; 256];
    for i in 0..256usize {
        let sign = if (i & 1) == 0 { 1.0f32 } else { -1.0f32 };
        let mag = 0.002f32 + ((i as f32) / 255.0) * 0.08f32;
        scale_lut[i] = f32_to_f16(sign * mag);
    }

    // Part 1: On-device odd-row & extreme (-128/127) verification (UDMA == l2fetch == ref oracle, 0 diff bits)
    println!("\n--- Part 1: On-Device Odd-Row & Extreme (-128/127) Verification ---");
    let edge_cases: &[(&str, usize, usize, bool)] = &[
        ("odd_ext_259x256",  259,  256, true),
        ("odd_rnd_259x256",  259,  256, false),
        ("odd_ext_65x512",    65,  512, true),
        ("odd_rnd_65x1024",   65, 1024, false),
        ("odd_ext_39x2048",   39, 2048, true),
        ("odd_rnd_33x3072",   33, 3072, false),
        ("odd_rnd_33x5120",   33, 5120, false),
        ("odd_ext_35x6144",   35, 6144, true),
    ];
    let mut any_fail = false;
    for (ei, &(label, rows, cols, extreme)) in edge_cases.iter().enumerate() {
        let (sc_off, _total, stride, _wbytes) = q8_g32_layout(rows, cols);
        let mut buf = MappedRpcBuf::alloc(rpc, handle, stride)?;
        fill_q8_matrix_blob(buf.as_mut_slice(), rows, cols, 0xA100_0000 + ei as u64, &scale_lut, extreme);
        buf.sync_to_dsp(handle)?;

        let x: Vec<f32> = if extreme {
            (0..cols).map(|i| if (i & 1) == 0 { -1.0f32 } else { 1.0f32 }).collect()
        } else {
            (0..cols)
                .map(|i| (i as f32 * 0.13 + ei as f32).sin() * 0.75 + (i as f32 * 0.041).cos() * 0.35)
                .collect()
        };

        let mut y_ref = vec![0.0f32; rows];
        let mut y_l2 = vec![0.0f32; rows];
        let mut y_udma = vec![0.0f32; rows];
        let st_ref = invoke_q8_bench_call(rpc, handle, 2, rows, cols, buf.va_u32(), sc_off, stride, 1, 1, 0, 0, 0, 0, 0, &x, &[], &mut y_ref)?;
        let st_l2 = invoke_q8_bench_call(rpc, handle, 0, rows, cols, buf.va_u32(), sc_off, stride, 1, 1, 0, 0, 0, 0, 0, &x, &[], &mut y_l2)?;
        let st_udma = invoke_q8_bench_call(rpc, handle, 1, rows, cols, buf.va_u32(), sc_off, stride, 1, 1, 1, 0, 0, 0, 0, &x, &[], &mut y_udma)?;

        let diff_l2 = count_diff_bits(&y_l2, &y_ref);
        let diff_udma = count_diff_bits(&y_udma, &y_ref);
        let canary = st_ref[4] + st_l2[4] + st_udma[4];
        let uflags = (st_udma[3] >> 32) as u32;
        let (y_cpu, y_l1) = cpu_q8_g32_gemv_ref(buf.as_slice(), sc_off, rows, cols, &x);
        let max_cpu_rel = y_udma
            .iter()
            .zip(y_cpu.iter().zip(y_l1.iter()))
            .map(|(&h, (&c, &l1))| (h - c).abs() / (1.0f32 + l1))
            .fold(0.0f32, f32::max);

        println!(
            "  {:<18} [{:4}x{:<4}] diff_l2={} diff_udma={} canary={} uflags=0x{:x} cpu_rel_l1={:.6}",
            label, rows, cols, diff_l2, diff_udma, canary, uflags, max_cpu_rel
        );
        if diff_l2 != 0 || diff_udma != 0 || canary != 0 || (uflags & 0x7) != 0 || (uflags & 0x8) == 0 || max_cpu_rel > 0.00055 {
            println!("    FAIL on {label}!");
            any_fail = true;
        }
    }

    // Part 2: Interleaved DDR-streaming benchmark (median of 35 samples per shape, UDMA vs l2fetch)
    const SAMPLES: usize = 35;
    const MIN_POOL_BYTES: usize = 36 * 1024 * 1024;
    println!("\n--- Part 2: Interleaved DDR-Streaming Per-Shape Benchmark (median of {SAMPLES}, pool >= 36 MB) ---");

    struct ShapeDef {
        label: &'static str,
        rows: usize,
        cols: usize,
    }
    let shapes: &[ShapeDef] = &[
        ShapeDef { label: "g4_q_slid",     rows: 1024, cols:  256 },
        ShapeDef { label: "g4_e2b_post",   rows: 1536, cols:  256 },
        ShapeDef { label: "g4_gu_qfull",   rows: 2048, cols:  256 },
        ShapeDef { label: "g4_e4b_post",   rows: 2560, cols:  256 },
        ShapeDef { label: "g4_head_4096",  rows: 4096, cols:  256 },
        ShapeDef { label: "g4_o_slid",     rows:  256, cols: 1024 },
        ShapeDef { label: "g4_down_ofull", rows:  256, cols: 2048 },
        ShapeDef { label: "q2b_kv",        rows:  512, cols: 2048 },
        ShapeDef { label: "q2b_o",         rows: 2048, cols: 2048 },
        ShapeDef { label: "q2b_q",         rows: 4096, cols: 2048 },
        ShapeDef { label: "q2b_gu",        rows: 6144, cols: 2048 },
        ShapeDef { label: "g4_e2b_pre",    rows:  256, cols: 3072 },
        ShapeDef { label: "q2b_fc",        rows: 2048, cols: 4096 },
        ShapeDef { label: "g4_e4b_pre",    rows:  256, cols: 5120 },
        ShapeDef { label: "q2b_down",      rows: 2048, cols: 6144 },
    ];

    struct ShapeRes {
        udma_ms: f64,
        l2_ms: f64,
    }
    let mut res_map: std::collections::HashMap<(usize, usize), ShapeRes> = std::collections::HashMap::new();

    for (si, sh) in shapes.iter().enumerate() {
        let (sc_off, _total, stride, wbytes) = q8_g32_layout(sh.rows, sh.cols);
        let mut num_pool = (MIN_POOL_BYTES + stride - 1) / stride;
        if num_pool < 4 {
            num_pool = 4;
        }
        // Keep num_pool even so disjoint slot_u / slot_l pairs walk the full >= 36 MB pool cleanly
        if (num_pool & 1) == 1 {
            num_pool += 1;
        }
        let pool_bytes = num_pool * stride;

        let mut pool = MappedRpcBuf::alloc(rpc, handle, pool_bytes)?;
        {
            let slice = pool.as_mut_slice();
            // Fill slot 0 with full pseudo-random Q8 matrix, then copy with distinct salt per slot for fast setup
            fill_q8_matrix_blob(&mut slice[0..stride], sh.rows, sh.cols, 0xB200_0000 + si as u64, &scale_lut, false);
            for s in 1..num_pool {
                let dst_off = s * stride;
                slice.copy_within(0..stride, dst_off);
                // Mutate first/last byte so every slot is unique
                slice[dst_off] = slice[dst_off].wrapping_add(s as u8);
            }
        }
        pool.sync_to_dsp(handle)?;

        let x: Vec<f32> = (0..sh.cols)
            .map(|i| (i as f32 * 0.17 + si as f32).sin() * 0.65 + (i as f32 * 0.053).cos() * 0.35)
            .collect();

        // Exactness check on slot 0: UDMA == l2fetch == ref_oracle (0 differing bits) + CPU scalar tolerance
        let mut y_ref = vec![0.0f32; sh.rows];
        let mut y_l2 = vec![0.0f32; sh.rows];
        let mut y_udma = vec![0.0f32; sh.rows];
        let st_ref = invoke_q8_bench_call(rpc, handle, 2, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, 0, 0, &x, &[], &mut y_ref)?;
        let st_l2 = invoke_q8_bench_call(rpc, handle, 0, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, 0, 0, &x, &[], &mut y_l2)?;
        let st_udma = invoke_q8_bench_call(rpc, handle, 1, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, 0, 0, &x, &[], &mut y_udma)?;

        let diff_l2 = count_diff_bits(&y_l2, &y_ref);
        let diff_udma = count_diff_bits(&y_udma, &y_ref);
        let mut canary_bad = st_ref[4] + st_l2[4] + st_udma[4];
        let mut uflags = (st_udma[3] >> 32) as u32;
        let (y_cpu, y_l1) = cpu_q8_g32_gemv_ref(&pool.as_slice()[0..stride], sc_off, sh.rows, sh.cols, &x);
        let max_cpu_rel = y_udma
            .iter()
            .zip(y_cpu.iter().zip(y_l1.iter()))
            .map(|(&h, (&c, &l1))| (h - c).abs() / (1.0f32 + l1))
            .fold(0.0f32, f32::max);

        // 2 warmup interleaved pairs
        for w in 0..2usize {
            let su = (2 * w) % num_pool;
            let sl = (2 * w + 1) % num_pool;
            let _ = invoke_q8_bench_call(rpc, handle, 1, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, su, 0, &x, &[], &mut y_udma)?;
            let _ = invoke_q8_bench_call(rpc, handle, 0, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, sl, 0, &x, &[], &mut y_l2)?;
        }

        // 35 interleaved DDR samples (disjoint slots + alternating order per sample)
        let mut udma_ms_samples = Vec::with_capacity(SAMPLES);
        let mut l2_ms_samples = Vec::with_capacity(SAMPLES);
        for k in 0..SAMPLES {
            let su = (2 * (k + 2)) % num_pool;
            let sl = (2 * (k + 2) + 1) % num_pool;
            let (st_u, st_l) = if (k & 1) == 0 {
                let u = invoke_q8_bench_call(rpc, handle, 1, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, su, 0, &x, &[], &mut y_udma)?;
                let l = invoke_q8_bench_call(rpc, handle, 0, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, sl, 0, &x, &[], &mut y_l2)?;
                (u, l)
            } else {
                let l = invoke_q8_bench_call(rpc, handle, 0, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, sl, 0, &x, &[], &mut y_l2)?;
                let u = invoke_q8_bench_call(rpc, handle, 1, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, su, 0, &x, &[], &mut y_udma)?;
                (u, l)
            };
            canary_bad += st_u[4] + st_l[4];
            uflags |= (st_u[3] >> 32) as u32;
            udma_ms_samples.push(st_u[1] as f64 / UTIMER_HZ * 1e3);
            l2_ms_samples.push(st_l[1] as f64 / UTIMER_HZ * 1e3);
        }

        let udma_med = median_f64(&mut udma_ms_samples);
        let l2_med = median_f64(&mut l2_ms_samples);
        let udma_gbps = (wbytes as f64) / (udma_med * 1e-3) / 1e9;
        let l2_gbps = (wbytes as f64) / (l2_med * 1e-3) / 1e9;
        res_map.insert((sh.rows, sh.cols), ShapeRes { udma_ms: udma_med, l2_ms: l2_med });

        println!(
            "  {:<14} [{:4}x{:<4}] {:6.1}KB pool={:4.0}MB | UDMA={:6.4}ms ({:5.2} GB/s) | l2={:6.4}ms ({:5.2} GB/s) | diff={}/{} can={} ufl=0x{:x} cpu={:.5}",
            sh.label,
            sh.rows,
            sh.cols,
            wbytes as f64 / 1024.0,
            pool_bytes as f64 / (1024.0 * 1024.0),
            udma_med,
            udma_gbps,
            l2_med,
            l2_gbps,
            diff_udma,
            diff_l2,
            canary_bad,
            uflags,
            max_cpu_rel
        );
        if diff_udma != 0 || diff_l2 != 0 || canary_bad != 0 || (uflags & 0x7) != 0 || (uflags & 0x8) == 0 || max_cpu_rel > 0.00055 {
            println!("    FAIL on {}!", sh.label);
            any_fail = true;
        }
    }

    // Part 2b: Gemma 4 Clustered Embedding Head: 32 x [128, 256] gathered from real 2048-cluster (262144 x 256 = 71.3 MB) table
    let (cl_udma_med, cl_l2_med) = {
        let total_clusters = 2048usize;
        let rows_per_cl = 128usize;
        let n_clusters = 32usize;
        let total_rows = total_clusters * rows_per_cl;
        let cols = 256usize;
        let (sc_off, _total, stride, _full_wbytes) = q8_g32_layout(total_rows, cols);
        let active_wbytes = n_clusters * rows_per_cl * (cols + cols / 16);

        let mut emb = MappedRpcBuf::alloc(rpc, handle, stride)?;
        {
            // Fill first 16 clusters with random bytes, tile across 2048 clusters (~0.1s setup)
            let slice = emb.as_mut_slice();
            let block_rows = 16 * rows_per_cl;
            let block_q = block_rows * cols;
            let block_s = block_rows * (cols / 32) * 2;
            let mut s = 0xC300_1234_5678_9ABCu64;
            let mut next_u64 = || -> u64 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            let mut i = 0usize;
            while i + 8 <= block_q {
                slice[i..i + 8].copy_from_slice(&next_u64().to_le_bytes());
                i += 8;
            }
            for g in 0..(block_s / 2) {
                let h = scale_lut[(next_u64() & 0xFF) as usize];
                slice[sc_off + g * 2..sc_off + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
            for b in 1..(total_clusters / 16) {
                let q_dst = b * block_q;
                slice.copy_within(0..block_q, q_dst);
                slice[q_dst] = slice[q_dst].wrapping_add(b as u8);
                let s_dst = sc_off + b * block_s;
                slice.copy_within(sc_off..sc_off + block_s, s_dst);
            }
        }
        emb.sync_to_dsp(handle)?;

        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.19).sin() * 0.72 + (i as f32 * 0.043).cos() * 0.31).collect();
        let make_cids = |seed: usize| -> Vec<u32> {
            (0..n_clusters)
                .map(|j| ((seed * 37 + j * 61 + 13) % total_clusters) as u32)
                .collect()
        };

        let cids0 = make_cids(0);
        let out_rows = n_clusters * rows_per_cl;
        let mut y_ref = vec![0.0f32; out_rows];
        let mut y_l2 = vec![0.0f32; out_rows];
        let mut y_udma = vec![0.0f32; out_rows];
        let st_ref = invoke_q8_bench_call(rpc, handle, 5, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cids0, &mut y_ref)?;
        let st_l2 = invoke_q8_bench_call(rpc, handle, 3, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cids0, &mut y_l2)?;
        let st_udma = invoke_q8_bench_call(rpc, handle, 4, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 1, n_clusters, total_clusters, 0, 0, &x, &cids0, &mut y_udma)?;

        let diff_l2 = count_diff_bits(&y_l2, &y_ref);
        let diff_udma = count_diff_bits(&y_udma, &y_ref);
        let mut canary_bad = st_ref[4] + st_l2[4] + st_udma[4];
        let mut uflags = (st_udma[3] >> 32) as u32;

        // Warmup
        for w in 0..2usize {
            let cu = make_cids(100 + 2 * w);
            let cl = make_cids(100 + 2 * w + 1);
            let _ = invoke_q8_bench_call(rpc, handle, 4, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 1, n_clusters, total_clusters, 0, 0, &x, &cu, &mut y_udma)?;
            let _ = invoke_q8_bench_call(rpc, handle, 3, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cl, &mut y_l2)?;
        }

        let mut udma_ms_samples = Vec::with_capacity(SAMPLES);
        let mut l2_ms_samples = Vec::with_capacity(SAMPLES);
        for k in 0..SAMPLES {
            let cu = make_cids(200 + 2 * k);
            let cl = make_cids(200 + 2 * k + 1);
            let (st_u, st_l) = if (k & 1) == 0 {
                let u = invoke_q8_bench_call(rpc, handle, 4, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 1, n_clusters, total_clusters, 0, 0, &x, &cu, &mut y_udma)?;
                let l = invoke_q8_bench_call(rpc, handle, 3, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cl, &mut y_l2)?;
                (u, l)
            } else {
                let l = invoke_q8_bench_call(rpc, handle, 3, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cl, &mut y_l2)?;
                let u = invoke_q8_bench_call(rpc, handle, 4, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 1, n_clusters, total_clusters, 0, 0, &x, &cu, &mut y_udma)?;
                (u, l)
            };
            canary_bad += st_u[4] + st_l[4];
            uflags |= (st_u[3] >> 32) as u32;
            udma_ms_samples.push(st_u[1] as f64 / UTIMER_HZ * 1e3);
            l2_ms_samples.push(st_l[1] as f64 / UTIMER_HZ * 1e3);
        }

        let u_med = median_f64(&mut udma_ms_samples);
        let l_med = median_f64(&mut l2_ms_samples);
        let u_gbps = (active_wbytes as f64) / (u_med * 1e-3) / 1e9;
        let l_gbps = (active_wbytes as f64) / (l_med * 1e-3) / 1e9;
        println!(
            "  {:<14} [32x128x256] {:6.1}KB tbl={:4.0}MB | UDMA={:6.4}ms ({:5.2} GB/s) | l2={:6.4}ms ({:5.2} GB/s) | diff={}/{} can={} ufl=0x{:x}",
            "g4_clust_head",
            active_wbytes as f64 / 1024.0,
            stride as f64 / (1024.0 * 1024.0),
            u_med,
            u_gbps,
            l_med,
            l_gbps,
            diff_udma,
            diff_l2,
            canary_bad,
            uflags
        );
        if diff_udma != 0 || diff_l2 != 0 || canary_bad != 0 || (uflags & 0x7) != 0 || (uflags & 0x8) == 0 {
            println!("    FAIL on g4_clust_head!");
            any_fail = true;
        }
        (u_med, l_med)
    };

    // Part 2c: Activation quantization overhead probe (quant_each=1 vs quant_each=0 on [2048, 256] and [2048, 2048])
    println!("\n--- Part 2c: Activation Q8 Quantization Overhead Probe (quant_each=1 - quant_each=0) ---");
    for &(label, rows, cols) in &[("quant_256", 2048usize, 256usize), ("quant_2048", 2048usize, 2048usize)] {
        let (sc_off, _t, stride, _) = q8_g32_layout(rows, cols);
        let num_pool = ((MIN_POOL_BYTES + stride - 1) / stride).max(4);
        let mut pool = MappedRpcBuf::alloc(rpc, handle, num_pool * stride)?;
        fill_q8_matrix_blob(&mut pool.as_mut_slice()[0..stride], rows, cols, 0xD400, &scale_lut, false);
        pool.sync_to_dsp(handle)?;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).sin() * 0.7).collect();
        let mut y = vec![0.0f32; rows];
        let mut q0_ms = Vec::with_capacity(SAMPLES);
        let mut q1_ms = Vec::with_capacity(SAMPLES);
        for k in 0..SAMPLES {
            let s0 = (2 * k) % num_pool;
            let s1 = (2 * k + 1) % num_pool;
            let st0 = invoke_q8_bench_call(rpc, handle, 1, rows, cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, s0, 0, &x, &[], &mut y)?;
            let st1 = invoke_q8_bench_call(rpc, handle, 1, rows, cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, s1, 1, &x, &[], &mut y)?;
            q0_ms.push(st0[1] as f64 / UTIMER_HZ * 1e3);
            q1_ms.push(st1[1] as f64 / UTIMER_HZ * 1e3);
        }
        let m0 = median_f64(&mut q0_ms);
        let m1 = median_f64(&mut q1_ms);
        println!("  {:<14} [{:4}x{:<4}] q0={:.4}ms q1={:.4}ms -> quant_delta={:+.4}ms ({:+.1} us)", label, rows, cols, m0, m1, m1 - m0, (m1 - m0) * 1e3);
    }

    // Part 3: Summed 3-token draft matrix time estimates for all 3 real drafters
    println!("\n--- Part 3: Summed 3-Token Draft Matrix Estimates (from measured medians) ---");
    let get = |r: usize, c: usize| -> (f64, f64, f64) {
        let v = &res_map[&(r, c)];
        (v.udma_ms, v.l2_ms, v.udma_ms.min(v.l2_ms))
    };

    // Gemma 4 E2B (per token: pre[256x3072], 3x q[1024x256], 3x o[256x1024], 1x q[2048x256],
    // 1x o[256x2048], 8x gu[2048x256], 4x down[256x2048], centroids[2048x256], head[32x128x256];
    // post_proj[1536x256] runs on steps 0..K-2 => 2x for K=3, 3x if full)
    let sum_g4 = |name: &str, pre_cols: usize, post_rows: usize| {
        let (pre_u, pre_l, pre_b) = get(256, pre_cols);
        let (qs_u, qs_l, qs_b) = get(1024, 256);
        let (os_u, os_l, os_b) = get(256, 1024);
        let (qf_u, qf_l, qf_b) = get(2048, 256);
        let (of_u, of_l, of_b) = get(256, 2048);
        let (post_u, post_l, post_b) = get(post_rows, 256);
        let (h4k_u, h4k_l, h4k_b) = get(4096, 256);
        let cl_b = cl_udma_med.min(cl_l2_med);

        // Per token without post_proj:
        // 1*pre + 3*q_slid + 3*o_slid + 10*(2048x256: 1 q_full + 8 gate/up + 1 centroids) + 5*(256x2048: 1 o_full + 4 down) + head
        let tok_u = pre_u + 3.0 * qs_u + 3.0 * os_u + 10.0 * qf_u + 5.0 * of_u + cl_udma_med;
        let tok_l = pre_l + 3.0 * qs_l + 3.0 * os_l + 10.0 * qf_l + 5.0 * of_l + cl_l2_med;
        let tok_b = pre_b + 3.0 * qs_b + 3.0 * os_b + 10.0 * qf_b + 5.0 * of_b + cl_b;

        let k3_exact_u = 3.0 * tok_u + 2.0 * post_u;
        let k3_exact_l = 3.0 * tok_l + 2.0 * post_l;
        let k3_exact_b = 3.0 * tok_b + 2.0 * post_b;

        let k3_full_u = 3.0 * (tok_u + post_u);
        let k3_full_l = 3.0 * (tok_l + post_l);
        let k3_full_b = 3.0 * (tok_b + post_b);

        let k3_contig_u = k3_exact_u + 3.0 * (h4k_u - cl_udma_med);
        let k3_contig_l = k3_exact_l + 3.0 * (h4k_l - cl_l2_med);
        let k3_contig_b = k3_exact_b + 3.0 * (h4k_b - cl_b);

        println!(
            "  {name:<16} 3-tok (2x post, clustered head): UDMA={k3_exact_u:.3}ms | l2={k3_exact_l:.3}ms | best={k3_exact_b:.3}ms"
        );
        println!(
            "  {name:<16} 3-tok (3x post, clustered head): UDMA={k3_full_u:.3}ms | l2={k3_full_l:.3}ms | best={k3_full_b:.3}ms"
        );
        println!(
            "  {name:<16} 3-tok (2x post, contig 4096 head): UDMA={k3_contig_u:.3}ms | l2={k3_contig_l:.3}ms | best={k3_contig_b:.3}ms"
        );
    };
    sum_g4("Gemma4-E2B", 3072, 1536);
    sum_g4("Gemma4-E4B", 5120, 2560);

    // Qwen3.5-2B Q8_G32 trunk (1L): fc[2048x4096] + q[4096x2048] + 2*kv[512x2048] + o[2048x2048] + 2*gu[6144x2048] + down[2048x6144]
    {
        let (fc_u, fc_l, fc_b) = get(2048, 4096);
        let (q_u, q_l, q_b) = get(4096, 2048);
        let (kv_u, kv_l, kv_b) = get(512, 2048);
        let (o_u, o_l, o_b) = get(2048, 2048);
        let (gu_u, gu_l, gu_b) = get(6144, 2048);
        let (dn_u, dn_l, dn_b) = get(2048, 6144);
        let tok_u = fc_u + q_u + 2.0 * kv_u + o_u + 2.0 * gu_u + dn_u;
        let tok_l = fc_l + q_l + 2.0 * kv_l + o_l + 2.0 * gu_l + dn_l;
        let tok_b = fc_b + q_b + 2.0 * kv_b + o_b + 2.0 * gu_b + dn_b;
        let cmt_u = fc_u + 2.0 * kv_u;
        let cmt_l = fc_l + 2.0 * kv_l;
        let cmt_b = fc_b + 2.0 * kv_b;
        println!(
            "  {:<16} 3-tok Q8 trunk (excl Q4 64K head): UDMA={:.3}ms | l2={:.3}ms | best={:.3}ms (1-tok={:.3}ms, 1-pair commit fc+kv={:.3}/{:.3}/{:.3}ms)",
            "Qwen3.5-2B",
            3.0 * tok_u,
            3.0 * tok_l,
            3.0 * tok_b,
            tok_b,
            cmt_u,
            cmt_l,
            cmt_b
        );
    }

    if any_fail {
        return Err("Q8_G32 gate verification FAILED".into());
    }
    println!("\nALL Q8_G32 gate checks passed (0 diff_bits, 0 canary errors, UDMA clean).");
    Ok(())
}

/// Exact f64 CPU reference for Q4_G32 batched GEMM:
///   out[t * rows + r] = sum_k ((q(r, k) * f16_to_f64(scale(r, k/32))) * x[t * cols + k])
/// computed from the dequantized Q4_G32 weights and the original f32 activations.
fn cpu_q4_g32_gemm_f64_ref(
    mat_plain: &[u8],
    sc_off: usize,
    rows: usize,
    cols: usize,
    batch: usize,
    x_all: &[f32],
) -> Vec<f64> {
    let q_stride = cols / 2;
    let n_groups = cols / 32;
    let sc_bytes = &mat_plain[sc_off..];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    let mut out = vec![0.0f64; batch * rows];

    // Partition rows across worker threads (each writes disjoint columns r of out[t * rows + r])
    let chunk_rows = (rows + n_threads - 1) / n_threads;
    let partials: Vec<(usize, Vec<f64>)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + chunk_rows).min(rows);
            handles.push(scope.spawn(move || {
                let nr = r1 - r0;
                let mut local = vec![0.0f64; batch * nr];
                let mut w_row = vec![0.0f64; cols];
                for r in r0..r1 {
                    let q_row = &mat_plain[r * q_stride..(r + 1) * q_stride];
                    let s_row = &sc_bytes[r * n_groups * 2..(r + 1) * n_groups * 2];
                    for g in 0..n_groups {
                        let h = u16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]);
                        let sc = f16_to_f32(h) as f64;
                        let qb = &q_row[g * 16..(g + 1) * 16];
                        let w_dst = &mut w_row[g * 32..(g + 1) * 32];
                        for j in 0..16 {
                            let b = qb[j];
                            let lo = ((b & 0x0f) as i32 - 8) as f64;
                            let hi = ((b >> 4) as i32 - 8) as f64;
                            w_dst[j] = lo * sc;
                            w_dst[16 + j] = hi * sc;
                        }
                    }
                    let lr = r - r0;
                    for t in 0..batch {
                        let x_row = &x_all[t * cols..(t + 1) * cols];
                        let mut sum = 0.0f64;
                        for k in 0..cols {
                            sum += w_row[k] * (x_row[k] as f64);
                        }
                        local[t * nr + lr] = sum;
                    }
                }
                (r0, local)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (r0, local) in partials {
        let nr = local.len() / batch;
        for t in 0..batch {
            out[t * rows + r0..t * rows + r0 + nr]
                .copy_from_slice(&local[t * nr..(t + 1) * nr]);
        }
    }
    out
}

fn error_vs_f64_ref(got: &[f32], reference: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), reference.len());
    let mut max_abs = 0.0f64;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    for (&g, &r) in got.iter().zip(reference.iter()) {
        let d = (g as f64) - r;
        let ad = d.abs();
        if ad > max_abs {
            max_abs = ad;
        }
        sum_sq_err += d * d;
        sum_sq_ref += r * r;
    }
    let rel_rms = if sum_sq_ref > 0.0 {
        (sum_sq_err / sum_sq_ref).sqrt()
    } else {
        sum_sq_err.sqrt()
    };
    (max_abs, rel_rms)
}

fn run_hmx_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    shape_filter: Option<&str>,
    striped: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    const AEGON_GEMV_FLAG_STRIPE: u32 = 2;
    const AEGON_GEMV_FLAG_HMX_BENCH: u32 = 8;
    const SHAPES: &[(&str, usize, usize)] = &[
        ("1536x6144", 1536, 6144),
        ("6144x1536", 6144, 1536),
        ("1536x1536", 1536, 1536),
        ("1536x512", 1536, 512),
        ("1536x256", 1536, 256),
        ("1536x3072", 1536, 3072),
        ("1536x12288", 1536, 12288),
        ("12288x1536", 12288, 1536),
    ];
    const BATCHES: &[usize] = &[32, 64, 128];
    const SAMPLES: usize = 5;

    let layout_tag = if striped { "striped" } else { "plain" };
    let base_flag = if striped { AEGON_GEMV_FLAG_STRIPE } else { 0u32 };
    let dummy_rpc = rpc.alloc_rpcmem(128)?;
    let mut keep_mapped: Vec<*mut u8> = Vec::new();

    println!(
        "\n=== FP16 HMX vs HVX Q4_G32 Batched GEMM Benchmark (layout={layout_tag}, median of {SAMPLES} runs) ==="
    );
    println!(
        "  shape         B  |  HVX ms (GOPS)  |  HMX ms (GOPS)  spdup | act_us wexp_us(w/c/t) hmx_us(GOPS) cvt_us | HVX max/relRMS | HMX max/relRMS"
    );

    for &(label, rows, cols) in SHAPES {
        if let Some(flt) = shape_filter {
            if !label.contains(flt) {
                continue;
            }
        }
        let sc_off = q4_g32_scales_offset(rows, cols);
        let total = q4_g32_total_bytes(rows, cols);

        let mut w_f32 = vec![0.0f32; rows * cols];
        for (i, w) in w_f32.iter_mut().enumerate() {
            let v = ((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32
                / 128.0
                - 1.0;
            *w = v * 0.09;
        }
        let mat_plain = quantize_matrix_q4_g32(&w_f32, rows, cols);
        let mat_dsp = if striped {
            q4_stripe_rearrange_matrix(&mat_plain, rows, cols)
        } else {
            mat_plain.clone()
        };

        let max_b = *BATCHES.last().unwrap();
        let mut x_all = vec![0.0f32; max_b * cols];
        for t in 0..max_b {
            let row_scale = 0.5f32 + ((t % 7) as f32) * 0.35;
            for c in 0..cols {
                x_all[t * cols + c] = row_scale
                    * ((((c as f32) * (0.11 + 0.017 * t as f32) + (t as f32) * 0.73).sin())
                        * 0.75
                        + (((c as f32) * 0.05 - (t as f32) * 0.29).cos()) * 0.25);
            }
        }

        let mat_rpc = rpc.alloc_rpcmem(total)?;
        let x_rpc = rpc.alloc_rpcmem(max_b * cols * 4)?;
        let y_hvx_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        let y_hmx_rpc = rpc.alloc_rpcmem((max_b * rows + UDMA_CANARY_FLOATS) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mat_dsp.as_ptr(), mat_rpc, total);
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_rpc, max_b * cols * 4);
        }
        let va = rpc.map_static(rpc.to_fd(mat_rpc)?, mat_rpc as u64, total)? as u32;
        keep_mapped.push(mat_rpc);
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: mat_rpc.cast(),
                n_len: total,
            },
        }];
        rpc.invoke(handle, 6, 1, 0, &mut sync_args)?;

        for &batch in BATCHES {
            let n_out = batch * rows;
            let ref_f64 = cpu_q4_g32_gemm_f64_ref(
                &mat_plain,
                sc_off,
                rows,
                cols,
                batch,
                &x_all[..batch * cols],
            );

            // 1. HVX reference output + canary check
            fill_output_with_canary(y_hvx_rpc, n_out);
            let p_hvx = [
                rows as u32,
                cols as u32,
                sc_off as u32,
                batch as u32,
                va,
                0u32,
                0u32,
                base_flag,
            ];
            let mut st_hvx = [0u64; 4];
            let mut args_hvx = [
                RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: p_hvx.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&p_hvx),
                    },
                },
                RemoteArg { buf: RemoteBuf { pv: y_hvx_rpc.cast(), n_len: n_out * 4 } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: st_hvx.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&st_hvx),
                    },
                },
            ];
            rpc.invoke(handle, 10, 3, 2, &mut args_hvx)?;
            check_canary(y_hvx_rpc, n_out, &format!("HMX-bench HVX [{label}] B={batch}"))?;
            let y_hvx = unsafe { std::slice::from_raw_parts(y_hvx_rpc as *const f32, n_out) };
            let (hvx_mad, hvx_rms) = error_vs_f64_ref(y_hvx, &ref_f64);

            // 2. HMX breakdown bench: 1 warmup + SAMPLES runs
            let p_hmx = [
                rows as u32,
                cols as u32,
                sc_off as u32,
                batch as u32,
                va,
                0u32,
                0u32,
                base_flag | AEGON_GEMV_FLAG_HMX_BENCH,
            ];
            let mut st_hmx = [0u64; 16];
            let mut hvx_ticks_v = Vec::with_capacity(SAMPLES);
            let mut hmx_ticks_v = Vec::with_capacity(SAMPLES);
            let mut act_ticks_v = Vec::with_capacity(SAMPLES);
            let mut wexp_ticks_v = Vec::with_capacity(SAMPLES);
            let mut wexp_cyc_v = Vec::with_capacity(SAMPLES);
            let mut hmx_only_ticks_v = Vec::with_capacity(SAMPLES);
            let mut cvt_ticks_v = Vec::with_capacity(SAMPLES);
            let mut hmx_ran = 0u64;
            let mut hmx_meta = 0u64;

            for it in 0..(SAMPLES + 1) {
                if it == 0 {
                    fill_output_with_canary(y_hmx_rpc, n_out);
                }
                let mut args_hmx = [
                    RemoteArg { buf: RemoteBuf { pv: dummy_rpc.cast(), n_len: 128 } },
                    RemoteArg { buf: RemoteBuf { pv: x_rpc.cast(), n_len: batch * cols * 4 } },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: p_hmx.as_ptr() as *mut c_void,
                            n_len: std::mem::size_of_val(&p_hmx),
                        },
                    },
                    RemoteArg { buf: RemoteBuf { pv: y_hmx_rpc.cast(), n_len: n_out * 4 } },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: st_hmx.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&st_hmx),
                        },
                    },
                ];
                rpc.invoke(handle, 10, 3, 2, &mut args_hmx)?;
                if it == 0 {
                    check_canary(y_hmx_rpc, n_out, &format!("HMX-bench HMX [{label}] B={batch}"))?;
                    hmx_ran = st_hmx[2] & 1;
                    hmx_meta = st_hmx[2];
                } else {
                    hmx_ticks_v.push(st_hmx[1] as f64);
                    act_ticks_v.push(st_hmx[4] as f64);
                    wexp_cyc_v.push(st_hmx[5] as f64);
                    wexp_ticks_v.push(st_hmx[6] as f64);
                    hmx_only_ticks_v.push(st_hmx[8] as f64);
                    cvt_ticks_v.push(st_hmx[10] as f64);
                    hvx_ticks_v.push(st_hmx[12] as f64);
                }
            }

            let y_hmx = unsafe { std::slice::from_raw_parts(y_hmx_rpc as *const f32, n_out) };
            let (hmx_mad, hmx_rms) = error_vs_f64_ref(y_hmx, &ref_f64);

            let ops = 2.0 * (batch as f64) * (rows as f64) * (cols as f64);
            let hvx_s = median_f64(&mut hvx_ticks_v) / UTIMER_HZ;
            let hmx_s = median_f64(&mut hmx_ticks_v) / UTIMER_HZ;
            let act_us = median_f64(&mut act_ticks_v) / UTIMER_HZ * 1e6;
            let wexp_us = median_f64(&mut wexp_ticks_v) / UTIMER_HZ * 1e6;
            let wexp_cyc = median_f64(&mut wexp_cyc_v);
            let hmx_only_s = median_f64(&mut hmx_only_ticks_v) / UTIMER_HZ;
            let cvt_us = median_f64(&mut cvt_ticks_v) / UTIMER_HZ * 1e6;

            let hvx_gops = if hvx_s > 0.0 { ops / hvx_s / 1e9 } else { 0.0 };
            let hmx_gops = if hmx_s > 0.0 { ops / hmx_s / 1e9 } else { 0.0 };
            let hmx_only_gops = if hmx_only_s > 0.0 { ops / hmx_only_s / 1e9 } else { 0.0 };
            let spdup = if hmx_s > 0.0 { hvx_s / hmx_s } else { 0.0 };
            let w_per_cyc_thr = if wexp_cyc > 0.0 {
                (rows as f64 * cols as f64) / (wexp_cyc * 4.0)
            } else {
                0.0
            };

            let tag = if hmx_ran == 1 {
                let slots = (hmx_meta >> 32) & 0xff;
                let kch = (hmx_meta >> 48) & 0xff;
                format!("s{slots}k{kch}")
            } else {
                format!("OFF(step={})", (hmx_meta >> 40) & 0xff)
            };

            println!(
                "  {:<11} {:3} | {:6.3}ms ({:6.1}) | {:6.3}ms ({:6.1}) {:5.2}x | {:5.0} {:6.0}({:4.1}) {:6.0}({:6.0}) {:5.0} | {:.2e}/{:.2e} | {:.2e}/{:.2e} [{tag}]",
                label,
                batch,
                hvx_s * 1e3,
                hvx_gops,
                hmx_s * 1e3,
                hmx_gops,
                spdup,
                act_us,
                wexp_us,
                w_per_cyc_thr,
                hmx_only_s * 1e6,
                hmx_only_gops,
                cvt_us,
                hvx_mad,
                hvx_rms,
                hmx_mad,
                hmx_rms,
            );
        }

        rpc.free_rpcmem(x_rpc);
        rpc.free_rpcmem(y_hvx_rpc);
        rpc.free_rpcmem(y_hmx_rpc);
    }

    rpc.free_rpcmem(dummy_rpc);
    for ptr in keep_mapped {
        rpc.free_rpcmem(ptr);
    }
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

    // Init persistent 4-HVX pool + 8 MB VTCM + Turbo power vote (+ UDMA + HMX via env)
    let udma_flag = read_hvx_udma_env();
    let hmx_flag = read_hexagon_hmx_env();
    let init_params = [4u32, 8u32 * 1024 * 1024, udma_flag, hmx_flag];
    let mut init_out = [0u64; 6];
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
    let udma_hi = (init_out[4] >> 32) as u32;
    let udma_on = (udma_hi & 0x3) == 0x3;
    println!(
        "DSP init: status={} vtcm={:.2} MB threads={} power_vote_mask=0x{:x} | UDMA={} (mode {}) | {}",
        init_out[0],
        init_out[1] as f64 / (1024.0 * 1024.0),
        init_out[2],
        init_out[3],
        if udma_on { "on" } else { "off" },
        (udma_hi >> 5) & 0x7,
        format_hmx_init_status(hmx_flag, init_out[5])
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
    let shape_filter_owned: Option<String> = args_cli
        .iter()
        .find_map(|a| a.strip_prefix("--shape=").map(|s| s.to_string()));
    let shape_filter = shape_filter_owned.as_deref();
    let bench_l2fetch = args_cli.iter().any(|a| a == "--l2fetch");
    let bench_q4stripe = args_cli.iter().any(|a| a == "--q4stripe")
        || std::env::var("AEGON_BENCH_Q4STRIPE")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
            .is_some();
    if bench_q4stripe {
        let res = run_q4_stripe_bench_suite(&rpc, handle, false, shape_filter, bench_l2fetch);
        rpc.close(handle);
        return res;
    }
    if args_cli.iter().any(|a| a == "--q4wide") {
        let res = run_q4_stripe_bench_suite(&rpc, handle, true, shape_filter, bench_l2fetch);
        rpc.close(handle);
        return res;
    }
    let bench_q3stripe = args_cli.iter().any(|a| a == "--q3stripe");
    if bench_q3stripe {
        let res = run_q3_stripe_bench_suite(&rpc, handle, false, shape_filter, bench_l2fetch);
        rpc.close(handle);
        return res;
    }
    if args_cli.iter().any(|a| a == "--q3wide") {
        let res = run_q3_stripe_bench_suite(&rpc, handle, true, shape_filter, bench_l2fetch);
        rpc.close(handle);
        return res;
    }
    let bench_q3glu = args_cli.iter().any(|a| a == "--q3glu");
    if bench_q3glu {
        let res = run_glu_stripe_bench_suite(&rpc, handle, true, shape_filter, bench_l2fetch);
        rpc.close(handle);
        return res;
    }
    let bench_q4glu = args_cli.iter().any(|a| a == "--q4glu");
    if bench_q4glu {
        let res = run_glu_stripe_bench_suite(&rpc, handle, false, shape_filter, bench_l2fetch);
        rpc.close(handle);
        return res;
    }
    if args_cli.iter().any(|a| a == "--q4prefill") {
        let res = run_prefill_stripe_bench_suite(&rpc, handle, false, shape_filter, bench_l2fetch);
        rpc.close(handle);
        return res;
    }
    if args_cli.iter().any(|a| a == "--q3prefill") {
        let res = run_prefill_stripe_bench_suite(&rpc, handle, true, shape_filter, bench_l2fetch);
        rpc.close(handle);
        return res;
    }
    let bench_q8gate = args_cli.iter().any(|a| a == "--q8-gate")
        || std::env::var("AEGON_BENCH_Q8_GATE")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
            .is_some();
    if bench_q8gate {
        let res = run_q8_gate_bench_suite(&rpc, handle);
        rpc.close(handle);
        return res;
    }
    let bench_hmx = args_cli.iter().any(|a| a == "--hmx")
        || std::env::var("AEGON_BENCH_HMX")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
            .is_some();
    if bench_hmx {
        let striped = args_cli.iter().any(|a| a == "--striped");
        let res = run_hmx_bench_suite(&rpc, handle, shape_filter, striped);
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
