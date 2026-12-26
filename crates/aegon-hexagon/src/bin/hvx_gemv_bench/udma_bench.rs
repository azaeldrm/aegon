use super::*;

pub(super) fn run_udma_bench_suite(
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
pub(super) fn cpu_glu_act(g: f32, u: f32, is_silu: bool) -> f32 {
    if is_silu {
        (g / (1.0f32 + (-g).exp())) * u
    } else {
        let inner = 0.797_884_6_f32 * (g + 0.044715f32 * g * g * g);
        0.5f32 * g * (1.0f32 + inner.tanh()) * u
    }
}

pub(super) fn run_udma_glu_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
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
                    0u32,
                    if is_silu { 1u32 } else { 0u32 },
                    0u32,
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
                    1u32,
                    if is_silu { 1u32 } else { 0u32 },
                    1u32,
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

pub(super) fn run_udma_batch_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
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

