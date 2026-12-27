use super::*;

pub(super) fn q4_stripe_rearrange_matrix(legacy_mat: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut striped = legacy_mat.to_vec();
    aegon_hexagon::q4_stripe_rearrange_in_place(&mut striped, rows, cols);
    striped
}

pub(super) fn q3_stripe_rearrange_matrix(legacy_mat: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut striped = legacy_mat.to_vec();
    aegon_hexagon::q3_stripe_rearrange_in_place(&mut striped, rows, cols);
    striped
}

pub(super) fn run_q4_stripe_bench_suite(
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
        if let Some(flt) = shape_filter
            && !label.contains(flt)
        {
            continue;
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

pub(super) fn run_q3_stripe_bench_suite(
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
        if let Some(flt) = shape_filter
            && !label.contains(flt)
        {
            continue;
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

pub(super) fn run_glu_stripe_bench_suite(
    rpc: &FastRpc,
    handle: u64,
    is_q3: bool,
    shape_filter: Option<&str>,
    use_l2fetch: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let shapes_q3: &[(&str, usize, usize, u32, u32, u32)] = &[
        ("10240x2560", 10240, 2560, 0, 1, 0),
        ("9216x2560",   9216, 2560, 1, 1, 0),
        ("6144x2048",   6144, 2048, 1, 1, 0),
        ("6144x1536",   6144, 1536, 0, 1, 0),
        ("12288x1536", 12288, 1536, 0, 1, 0),
    ];
    let shapes_q4: &[(&str, usize, usize, u32, u32, u32)] = &[
        ("10240x2560", 10240, 2560, 0, 0, 0),
        ("9216x2560",   9216, 2560, 1, 0, 0),
        ("6144x2048",   6144, 2048, 1, 0, 0),
        ("6144x1536",   6144, 1536, 0, 0, 0),
        ("12288x1536", 12288, 1536, 0, 0, 0),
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
        if let Some(flt) = shape_filter
            && !label.contains(flt)
        {
            continue;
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

pub(super) fn run_prefill_stripe_bench_suite(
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
        if let Some(flt) = shape_filter
            && !label.contains(flt)
        {
            continue;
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

pub(super) fn run_link_stress(rpc: &FastRpc, handle: u64) -> Result<(), Box<dyn std::error::Error>> {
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

