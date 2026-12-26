use super::*;

pub(super) fn quantize_synthetic_q4_g32_chunked(rows: usize, cols: usize) -> Vec<u8> {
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

pub(super) fn run_udma_tile_sweep_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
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

pub(super) fn run_udma_lm_head_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    pool: &CpuPool,
) -> Result<(), Box<dyn std::error::Error>> {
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

