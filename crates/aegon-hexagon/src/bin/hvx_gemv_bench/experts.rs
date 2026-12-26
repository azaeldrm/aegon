use super::*;

pub(super) fn quantize_matrix_q2_g32_local(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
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

pub(super) fn q2_g32_gemv_ref(mat: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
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

pub(super) fn gqa_attn_f32_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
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

pub(super) fn fill_random_q2_matrix_blob(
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

pub(super) fn run_experts_bench_suite(
    rpc: &FastRpc,
    handle: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Method 26: Q2_G32 & Q2_G64 MoE Experts DDR Benchmark & Bit-Exact Verification ===");
    let hs = 2048usize;
    let inter = 512usize;
    let num_pool_experts = 64usize;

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

pub(super) fn fill_random_q4_matrix_blob(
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

pub(super) fn run_q4_short_bench_suite(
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
        mode: u32,
        num_pool: usize,
        iters: u32,
    }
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
            0u32,
            1u32,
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

