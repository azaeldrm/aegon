use super::*;

pub(super) fn compare_bits_exact(got: &[f32], exp: &[f32]) -> (usize, usize, u32, u32, f32) {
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

pub(super) fn run_verify_batch_exact_suite(
    rpc: &FastRpc,
    handle: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let shapes: &[(&str, usize, usize, bool)] = &[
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
        ("odd_2560",     17,  2560, true),
        ("odd_1536",     33,  1536, true),
        ("odd_9216",     17,  9216, true),
        ("odd_6144",     17,  6144, true),
        ("odd_10240",    17, 10240, true),
        ("odd_512",      17,   512, true),
        ("E2B_ple",    1536,   256, false),
        ("E4B_ple",    2560,   256, false),
        ("odd_256",      17,   256, false),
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

