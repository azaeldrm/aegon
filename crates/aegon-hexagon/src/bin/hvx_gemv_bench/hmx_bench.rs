use super::*;

pub(super) fn cpu_q4_g32_gemm_f64_ref(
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

    let chunk_rows = rows.div_ceil(n_threads);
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

pub(super) fn error_vs_f64_ref(got: &[f32], reference: &[f64]) -> (f64, f64) {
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

pub(super) fn run_hmx_bench_suite(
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
        if let Some(flt) = shape_filter
            && !label.contains(flt)
        {
            continue;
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

