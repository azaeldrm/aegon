use super::*;
use aegon_core::gguf::GgmlType;
use aegon_core::gguf_quant::dequantize_gguf_row;
use aegon_core::quant::{q4_g32_scales_offset, q4_g32_total_bytes, quantize_row_q4_g32};

#[repr(C)]
struct Q4GemvPush {
    rows: u32,
    cols: u32,
    qs_word_off: u32,
    sc_word_off: u32,
    x_vec4_off: u32,
    y_f32_off: u32,
    alpha: f32,
    add_to_y: u32,
}

#[repr(C)]
struct Q4GemmPush {
    rows: u32,
    cols: u32,
    qs_word_off: u32,
    sc_word_off: u32,
    x_vec4_off: u32,
    y_f32_off: u32,
    batch: u32,
    y_row_stride: u32,
}

#[repr(C)]
struct Q2kGemvPush {
    rows: u32,
    cols: u32,
    w_word_off: u32,
    x_f32_off: u32,
    y_f32_off: u32,
    alpha: f32,
}

#[test]
fn vulkan_q4_gemv_gemm_and_q2k_accuracy() {
    let vk = match VkContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping Vulkan test (no ICD): {e}");
            return;
        }
    };
    eprintln!("Testing Vulkan on: {} (UMA={})", vk.device_name, vk.is_uma);

    // 1. Test Q4_G32 GEMV & batched GEMM (batch=4) against exact float dot product
    let rows = 128usize;
    let cols = 512usize;
    let sc_off = q4_g32_scales_offset(rows, cols);
    let total = q4_g32_total_bytes(rows, cols);
    let mut slab = vec![0u8; total];
    let mut w_deq = vec![0.0f32; rows * cols];
    let mut sc_tmp = vec![0u16; cols / 32];

    let (qs_all, sc_rest) = slab.split_at_mut(sc_off);
    for r in 0..rows {
        let mut row_f = vec![0.0f32; cols];
        for c in 0..cols {
            row_f[c] = (((r * 17 + c * 31) % 251) as f32 - 125.0) * 0.01;
        }
        let q_dst = &mut qs_all[r * (cols / 2)..(r + 1) * (cols / 2)];
        quantize_row_q4_g32(&row_f, q_dst, &mut sc_tmp);
        let s_dst = &mut sc_rest[r * (cols / 32) * 2..(r + 1) * (cols / 32) * 2];
        for (g, &h) in sc_tmp.iter().enumerate() {
            s_dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            let sc = aegon_core::quant::f16_to_f32(h);
            for j in 0..16 {
                let b = q_dst[g * 16 + j];
                w_deq[r * cols + g * 32 + j] = ((b & 0x0f) as i32 - 8) as f32 * sc;
                w_deq[r * cols + g * 32 + 16 + j] = ((b >> 4) as i32 - 8) as f32 * sc;
            }
        }
    }

    let batch = 4usize;
    let mut x_host = vec![0.0f32; batch * cols];
    for t in 0..batch {
        for c in 0..cols {
            x_host[t * cols + c] = (((t * 53 + c * 13) % 199) as f32 - 99.0) * 0.02;
        }
    }

    let w_buf = vk.upload_device_buffer(&slab).unwrap();
    let x_bytes = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, batch * cols * 4) };
    let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
    let y_buf = vk.alloc_buffer(batch * rows * 4, true).unwrap();

    // Q4 GEMV (token 0)
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_q4_gemv,
        &[&w_buf, &x_buf, &y_buf],
        &Q4GemvPush {
            rows: rows as u32,
            cols: cols as u32,
            qs_word_off: 0,
            sc_word_off: (sc_off / 4) as u32,
            x_vec4_off: 0,
            y_f32_off: 0,
            alpha: 1.0,
            add_to_y: 0,
        },
        ((rows + 3) / 4) as u32,
        1,
        1,
    )
    .unwrap();
    vk.submit_and_wait().unwrap();

    let y_slice = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
    let mut max_err = 0.0f32;
    for r in 0..rows {
        let expected: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum();
        let err = (y_slice[r] - expected).abs();
        if err > max_err {
            max_err = err;
        }
    }
    assert!(max_err < 1e-3, "vk_q4_gemv max_err={max_err}");

    // Q4 GEMM (batch = 4 tokens)
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_q4_gemm,
        &[&w_buf, &x_buf, &y_buf],
        &Q4GemmPush {
            rows: rows as u32,
            cols: cols as u32,
            qs_word_off: 0,
            sc_word_off: (sc_off / 4) as u32,
            x_vec4_off: 0,
            y_f32_off: 0,
            batch: batch as u32,
            y_row_stride: rows as u32,
        },
        ((rows + 3) / 4) as u32,
        ((batch + 3) / 4) as u32,
        1,
    )
    .unwrap();
    vk.submit_and_wait().unwrap();

    let y_all = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, batch * rows) };
    let mut max_gemm_err = 0.0f32;
    for t in 0..batch {
        for r in 0..rows {
            let expected: f32 = (0..cols)
                .map(|c| w_deq[r * cols + c] * x_host[t * cols + c])
                .sum();
            let err = (y_all[t * rows + r] - expected).abs();
            if err > max_gemm_err {
                max_gemm_err = err;
            }
        }
    }
    assert!(max_gemm_err < 1e-3, "vk_q4_gemm max_err={max_gemm_err}");

    // 2. Test lossless native Q2_K GEMV against exact dequantize_gguf_row(Q2K)
    let q2_rows = 32usize;
    let q2_cols = 512usize;
    let q2_stride = GgmlType::Q2K.row_bytes(q2_cols).unwrap();
    let mut q2_raw = vec![0u8; q2_rows * q2_stride];
    for (i, b) in q2_raw.iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xff) as u8;
    }
    // Set valid finite f16 d / dmin in each 84B block
    let d_bits = aegon_core::quant::f32_to_f16(0.05).to_le_bytes();
    let dm_bits = aegon_core::quant::f32_to_f16(0.02).to_le_bytes();
    for blk in q2_raw.chunks_exact_mut(84) {
        blk[80..82].copy_from_slice(&d_bits);
        blk[82..84].copy_from_slice(&dm_bits);
    }
    let q2_buf = vk.upload_device_buffer(&q2_raw).unwrap();
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_q2k_gemv,
        &[&q2_buf, &x_buf, &y_buf],
        &Q2kGemvPush {
            rows: q2_rows as u32,
            cols: q2_cols as u32,
            w_word_off: 0,
            x_f32_off: 0,
            y_f32_off: 0,
            alpha: 1.0,
        },
        ((q2_rows + 3) / 4) as u32,
        1,
        1,
    )
    .unwrap();
    vk.submit_and_wait().unwrap();

    let y_q2 = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, q2_rows) };
    let mut max_q2_err = 0.0f32;
    let mut row_f = vec![0.0f32; q2_cols];
    for r in 0..q2_rows {
        dequantize_gguf_row(
            GgmlType::Q2K,
            &q2_raw[r * q2_stride..(r + 1) * q2_stride],
            &mut row_f,
        )
        .unwrap();
        let expected: f32 = (0..q2_cols).map(|c| row_f[c] * x_host[c]).sum();
        let err = (y_q2[r] - expected).abs();
        if err > max_q2_err {
            max_q2_err = err;
        }
    }
    assert!(max_q2_err < 1e-3, "vk_q2k_gemv max_err={max_q2_err}");

    // 3. Test Q2_G32 (2.5 bpw SoA) GEMV against exact dequantized float dot product
    let q2g_rows = 64usize;
    let q2g_cols = 512usize;
    let q2g_sc_off = aegon_core::quant::q2_g32_scales_offset(q2g_rows, q2g_cols);
    let q2g_tot = aegon_core::quant::q2_g32_total_bytes(q2g_rows, q2g_cols);
    let mut q2g_slab = vec![0u8; q2g_tot];
    let mut q2g_deq = vec![0.0f32; q2g_rows * q2g_cols];
    let mut q2g_sc = vec![0u16; q2g_cols / 32];
    for r in 0..q2g_rows {
        let mut rf = vec![0.0f32; q2g_cols];
        for c in 0..q2g_cols {
            rf[c] = (((r * 23 + c * 41) % 211) as f32 - 105.0) * 0.015;
        }
        let qd = &mut q2g_slab[r * (q2g_cols / 4)..(r + 1) * (q2g_cols / 4)];
        aegon_core::quant::quantize_row_q2_g32(&rf, qd, &mut q2g_sc);
        let sd = &mut q2g_slab[q2g_sc_off + r * (q2g_cols / 32) * 2..q2g_sc_off + (r + 1) * (q2g_cols / 32) * 2];
        for (g, &h) in q2g_sc.iter().enumerate() {
            sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
        aegon_core::quant::dequantize_row_q2_g32(
            &q2g_slab[r * (q2g_cols / 4)..(r + 1) * (q2g_cols / 4)],
            &q2g_slab[q2g_sc_off + r * (q2g_cols / 32) * 2..q2g_sc_off + (r + 1) * (q2g_cols / 32) * 2],
            &mut q2g_deq[r * q2g_cols..(r + 1) * q2g_cols],
        );
    }
    let q2g_buf = vk.upload_device_buffer(&q2g_slab).unwrap();
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_q2g32_gemv,
        &[&q2g_buf, &x_buf, &y_buf],
        &crate::ops::Q2g32GemvPush {
            rows: q2g_rows as u32,
            cols: q2g_cols as u32,
            qs_word_off: 0,
            sc_word_off: (q2g_sc_off / 4) as u32,
            x_vec4_off: 0,
            y_f32_off: 0,
            alpha: 1.0,
            add_to_y: 0,
        },
        ((q2g_rows + 15) / 16) as u32,
        1,
        1,
    )
    .unwrap();
    vk.submit_and_wait().unwrap();
    let y_q2g = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, q2g_rows) };
    let mut max_q2g_err = 0.0f32;
    for r in 0..q2g_rows {
        let expected: f32 = (0..q2g_cols).map(|c| q2g_deq[r * q2g_cols + c] * x_host[c]).sum();
        let err = (y_q2g[r] - expected).abs();
        if err > max_q2g_err {
            max_q2g_err = err;
        }
    }
    // Also test fused Q2_G32 gate+up+SiLU (`p_q2g32_gemv_glu`)
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_q2g32_gemv_glu,
        &[&q2g_buf, &x_buf, &y_buf],
        &crate::ops::Q2g32GemvGluPush {
            rows: q2g_rows as u32,
            cols: q2g_cols as u32,
            g_qs_word_off: 0,
            g_sc_word_off: (q2g_sc_off / 4) as u32,
            u_qs_word_off: 0,
            u_sc_word_off: (q2g_sc_off / 4) as u32,
            x_vec4_off: 0,
            y_f32_off: 0,
            mode: 0,
        },
        ((q2g_rows + 3) / 4) as u32,
        1,
        1,
    )
    .unwrap();
    vk.submit_and_wait().unwrap();
    let y_q2g_glu = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, q2g_rows) };
    let mut max_q2g_glu_err = 0.0f32;
    let mut max_q2g_glu_rel = 0.0f32;
    for r in 0..q2g_rows {
        let g: f32 = (0..q2g_cols).map(|c| q2g_deq[r * q2g_cols + c] * x_host[c]).sum();
        let expected = (g / (1.0 + (-g.clamp(-20.0, 20.0)).exp())) * g;
        let err = (y_q2g_glu[r] - expected).abs();
        let rel = err / expected.abs().max(1.0);
        if err > max_q2g_glu_err { max_q2g_glu_err = err; }
        if rel > max_q2g_glu_rel { max_q2g_glu_rel = rel; }
    }
    vk.free_buffer(q2g_buf);
    assert!(max_q2g_err < 1e-3, "vk_q2g32_gemv max_err={max_q2g_err}");
    assert!(max_q2g_glu_rel < 1e-4, "vk_q2g32_gemv_glu max_err={max_q2g_glu_err} rel={max_q2g_glu_rel}");
    eprintln!(
        "Vulkan shader accuracy PASS: q4_gemv={max_err:.2e}, q4_gemm={max_gemm_err:.2e}, q2k_gemv={max_q2_err:.2e}, q2g32_gemv={max_q2g_err:.2e}, q2g32_glu_rel={max_q2g_glu_rel:.2e}"
    );

    vk.free_buffer(q2_buf);
    vk.free_buffer(w_buf);
    vk.free_buffer(x_buf);
    vk.free_buffer(y_buf);
}

#[test]
fn vulkan_dp4a_gemm_and_q8_kv_attn_accuracy() {
    let vk = match VkContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping Vulkan DP4A/Q8KV test (no ICD): {e}");
            return;
        }
    };
    eprintln!(
        "Testing DP4A & Q8 KV on: {} (UMA={}, DP4A={})",
        vk.device_name, vk.is_uma, vk.has_dp4a
    );

    // 1. Test hardware INT8 DP4A (vk_quant_act + vk_q4_gemm_dp4a) against FP32 reference
    if let Some(p_dp4a) = &vk.p_q4_gemm_dp4a {
        let rows = 128usize;
        let cols = 512usize;
        let batch = 8usize;
        let n_groups = cols / 32;
        let sc_off = q4_g32_scales_offset(rows, cols);
        let total = q4_g32_total_bytes(rows, cols);
        let mut slab = vec![0u8; total];
        let mut w_deq = vec![0.0f32; rows * cols];
        let mut sc_tmp = vec![0u16; n_groups];
        let (qs_all, sc_rest) = slab.split_at_mut(sc_off);
        for r in 0..rows {
            let mut row_f = vec![0.0f32; cols];
            for c in 0..cols {
                row_f[c] = (((r * 17 + c * 31) % 251) as f32 - 125.0) * 0.01;
            }
            let q_dst = &mut qs_all[r * (cols / 2)..(r + 1) * (cols / 2)];
            quantize_row_q4_g32(&row_f, q_dst, &mut sc_tmp);
            let s_dst = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
            for (g, &h) in sc_tmp.iter().enumerate() {
                s_dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                let sc = aegon_core::quant::f16_to_f32(h);
                for j in 0..16 {
                    let b = q_dst[g * 16 + j];
                    w_deq[r * cols + g * 32 + j] = ((b & 0x0f) as i32 - 8) as f32 * sc;
                    w_deq[r * cols + g * 32 + 16 + j] = ((b >> 4) as i32 - 8) as f32 * sc;
                }
            }
        }
        let mut x_host = vec![0.0f32; batch * cols];
        for t in 0..batch {
            for c in 0..cols {
                x_host[t * cols + c] = (((t * 53 + c * 13) % 199) as f32 - 99.0) * 0.02;
            }
        }
        let w_buf = vk.upload_device_buffer(&slab).unwrap();
        let x_bytes = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, batch * cols * 4) };
        let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
        let q_buf = vk.alloc_buffer(batch * n_groups * 32, false).unwrap();
        let m_buf = vk.alloc_buffer(batch * n_groups * 8, false).unwrap();
        let y_buf = vk.alloc_buffer(batch * rows * 4, true).unwrap();
        let tot_grp = (batch * n_groups) as u32;
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_quant_act,
            &[&x_buf, &q_buf, &m_buf],
            &crate::ops::QuantActPush {
                total_groups: tot_grp,
                x_vec4_off: 0,
                q_word_off: 0,
                meta_vec2_off: 0,
            },
            (tot_grp + 7) / 8,
            1,
            1,
        )
        .unwrap();
        vk.barrier();
        vk.dispatch(
            p_dp4a,
            &[&w_buf, &q_buf, &m_buf, &y_buf],
            &crate::ops::Q4GemmDp4aPush {
                rows: rows as u32,
                cols: cols as u32,
                qs_word_off: 0,
                sc_word_off: (sc_off / 4) as u32,
                q_uvec4_off: 0,
                meta_vec2_off: 0,
                y_f32_off: 0,
                batch: batch as u32,
                y_row_stride: rows as u32,
            },
            ((rows + 3) / 4) as u32,
            ((batch + 3) / 4) as u32,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();

        let y_dp4a = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, batch * rows) };
        let mut max_abs_f32 = 0.0f32;
        let mut max_abs_q8 = 0.0f32;
        let mut x_q = vec![0i8; cols];
        let mut x_sc = vec![0.0f32; n_groups];
        let mut x_sum = vec![0i32; n_groups];
        for t in 0..batch {
            aegon_core::quant::quantize_act_q8_g32(
                &x_host[t * cols..(t + 1) * cols],
                &mut x_q,
                &mut x_sc,
                &mut x_sum,
            );
            for r in 0..rows {
                let expected_f32: f32 = (0..cols)
                    .map(|c| w_deq[r * cols + c] * x_host[t * cols + c])
                    .sum();
                let mut expected_q8 = 0.0f32;
                for g in 0..n_groups {
                    let s_off = sc_off + (r * n_groups + g) * 2;
                    let wsc = aegon_core::quant::f16_to_f32(u16::from_le_bytes([slab[s_off], slab[s_off + 1]]));
                    let q_off = r * (cols / 2) + g * 16;
                    let mut idot = 0i32;
                    for j in 0..16 {
                        let b = slab[q_off + j];
                        idot += (b & 0x0f) as i32 * x_q[g * 32 + j] as i32;
                        idot += (b >> 4) as i32 * x_q[g * 32 + 16 + j] as i32;
                    }
                    expected_q8 += wsc * (idot as f32 - 8.0 * x_sum[g] as f32) * x_sc[g];
                }
                let err_f32 = (y_dp4a[t * rows + r] - expected_f32).abs();
                let err_q8 = (y_dp4a[t * rows + r] - expected_q8).abs();
                if err_f32 > max_abs_f32 { max_abs_f32 = err_f32; }
                if err_q8 > max_abs_q8 { max_abs_q8 = err_q8; }
            }
        }
        eprintln!("Vulkan DP4A Q4xQ8 GEMM PASS: vs_q8_exact={max_abs_q8:.2e}, vs_f32={max_abs_f32:.4}");
        assert!(max_abs_q8 < 5e-3, "DP4A vs exact Q8xQ4 max_err={max_abs_q8}");

        // Also verify 32x32 shared-memory tiled DP4A GEMM against the exact same Q8xQ4 reference
        if let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled {
            let y_tiled_buf = vk.alloc_buffer(batch * rows * 4, true).unwrap();
            vk.begin_batch().unwrap();
            vk.dispatch(
                p_tiled,
                &[&w_buf, &q_buf, &m_buf, &y_tiled_buf],
                &crate::ops::Q4GemmDp4aPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: 0,
                    sc_word_off: (sc_off / 4) as u32,
                    q_uvec4_off: 0,
                    meta_vec2_off: 0,
                    y_f32_off: 0,
                    batch: batch as u32,
                    y_row_stride: rows as u32,
                },
                ((rows + 31) / 32) as u32,
                ((batch + 31) / 32) as u32,
                1,
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            let y_tiled = unsafe { std::slice::from_raw_parts(y_tiled_buf.mapped as *const f32, batch * rows) };
            let mut max_tiled_diff = 0.0f32;
            for i in 0..(batch * rows) {
                let d = (y_tiled[i] - y_dp4a[i]).abs();
                if d > max_tiled_diff { max_tiled_diff = d; }
            }
            eprintln!("Vulkan DP4A 32x32 Tiled GEMM PASS: max_diff_vs_4x4={max_tiled_diff:.2e}");
            assert!(max_tiled_diff < 1e-4, "DP4A tiled vs 4x4 max_diff={max_tiled_diff}");
            vk.free_buffer(y_tiled_buf);
        }

        // Also verify 64x32 FP16 f16vec4 tiled GEMM against exact FP32 Q4 dequant reference!
        if let Some(p_f16) = &vk.p_q4_gemm_f16 {
            let y_f16_buf = vk.alloc_buffer(batch * rows * 4, true).unwrap();
            vk.begin_batch().unwrap();
            vk.dispatch(
                p_f16,
                &[&w_buf, &x_buf, &y_f16_buf],
                &crate::ops::Q4GemmPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: 0,
                    sc_word_off: (sc_off / 4) as u32,
                    x_vec4_off: 0,
                    y_f32_off: 0,
                    batch: batch as u32,
                    y_row_stride: rows as u32,
                },
                ((rows + 31) / 32) as u32,
                ((batch + 31) / 32) as u32,
                1,
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            let y_f16 = unsafe { std::slice::from_raw_parts(y_f16_buf.mapped as *const f32, batch * rows) };
            let mut max_f16_err = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    let expected_f32: f32 = (0..cols)
                        .map(|c| w_deq[r * cols + c] * x_host[t * cols + c])
                        .sum();
                    let e = (y_f16[t * rows + r] - expected_f32).abs();
                    if e > max_f16_err { max_f16_err = e; }
                }
            }
            eprintln!("Vulkan FP16 32x32 Tiled GEMM PASS: max_err_vs_f32={max_f16_err:.4}");
            assert!(max_f16_err < 0.05, "FP16 64x32 tiled GEMM max_err={max_f16_err}");
            vk.free_buffer(y_f16_buf);
        }

        // Also verify fused gate+up+GeGLU/SiLU decode shader (`p_q4_gemv_glu`) against FP32 reference!
        {
            let y_glu_buf = vk.alloc_buffer(rows * 4, true).unwrap();
            for mode in [0u32, 1u32] {
                vk.begin_batch().unwrap();
                vk.dispatch_q4_gemv_glu(
                    &w_buf, &x_buf, &y_glu_buf,
                    &crate::ops::Q4GemvGluPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        g_qs_word_off: 0,
                        g_sc_word_off: (sc_off / 4) as u32,
                        u_qs_word_off: 0,
                        u_sc_word_off: (sc_off / 4) as u32,
                        x_vec4_off: 0,
                        y_f32_off: 0,
                        mode,
                    },
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let y_glu = unsafe { std::slice::from_raw_parts(y_glu_buf.mapped as *const f32, rows) };
                let mut max_glu_err = 0.0f32;
                for r in 0..rows {
                    let g: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum();
                    let expected = if mode == 0 {
                        (g / (1.0 + (-g).exp())) * g
                    } else {
                        let c = 0.7978845608f32 * (g + 0.044715f32 * g * g * g);
                        (0.5f32 * g * (1.0 + c.tanh())) * g
                    };
                    let e = (y_glu[r] - expected).abs();
                    if e > max_glu_err { max_glu_err = e; }
                }
                eprintln!("Vulkan Fused Q4 GEMV+GLU (mode={mode}, f16={}) PASS: max_err={max_glu_err:.4}", vk.has_f16);
                assert!(max_glu_err < 0.05, "p_q4_gemv_glu mode={mode} max_err={max_glu_err}");
            }
            vk.free_buffer(y_glu_buf);
        }

        vk.free_buffer(w_buf);
        vk.free_buffer(x_buf);
        vk.free_buffer(q_buf);
        vk.free_buffer(m_buf);
        vk.free_buffer(y_buf);
    }

    // 2. Test Q8_G32 KV cache (vk_qknorm_rope_q8 + vk_attn_q8) vs FP32 (vk_qknorm_rope + vk_attn)
    let n_heads = 8u32;
    let n_kv = 2u32;
    let hd = 256u32;
    let kv_stride = n_kv * hd;
    let kv_cap = 16u32;
    let seq_len = 8u32;
    let q_dim = (n_heads * hd) as usize;
    let kv_dim = kv_stride as usize;

    let in_buf = vk.alloc_buffer((q_dim + kv_dim * 2) * 4, true).unwrap();
    let param_buf = vk.alloc_buffer(hd as usize * 2 * 4, true).unwrap();
    let out_f32 = vk.alloc_buffer((q_dim * 2) * 4, true).unwrap();
    let out_q8 = vk.alloc_buffer((q_dim * 2) * 4, true).unwrap();
    let kv_f32 = vk.alloc_buffer((kv_cap as usize) * kv_dim * 2 * 4, false).unwrap();
    let q8_words = (kv_cap as usize) * (kv_dim / 4);
    let sc_words = (kv_cap as usize) * (kv_dim / 64);
    let k_q8_off = 0u32;
    let k_sc_off = q8_words as u32;
    let v_q8_off = k_sc_off + sc_words as u32;
    let v_sc_off = v_q8_off + q8_words as u32;
    let kv_q8 = vk.alloc_buffer((v_sc_off as usize + sc_words) * 4, false).unwrap();

    let norms = vec![1.0f32; hd as usize * 2];
    unsafe {
        ptr::copy_nonoverlapping(norms.as_ptr() as *const u8, param_buf.mapped, norms.len() * 4);
    }

    for pos in 0..seq_len {
        let mut host_in = vec![0.0f32; q_dim + kv_dim * 2];
        for i in 0..host_in.len() {
            host_in[i] = (((pos as usize * 97 + i * 29) % 211) as f32 - 105.0) * 0.015;
        }
        unsafe {
            ptr::copy_nonoverlapping(host_in.as_ptr() as *const u8, in_buf.mapped, host_in.len() * 4);
        }
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_qknorm_rope,
            &[&in_buf, &param_buf, &out_f32, &kv_f32],
            &crate::ops::QkNormRopePush {
                n_heads, n_kv, hd,
                rope_angles: hd / 2, rope_pair_stride: hd / 2, rope_denom: hd,
                q_in_off: 0, k_in_off: q_dim as u32, v_in_off: (q_dim + kv_dim) as u32,
                q_out_off: 0, gate_out_off: u32::MAX,
                q_norm_off: 0, k_norm_off: hd,
                kv_k_off: 0, kv_v_off: kv_cap * kv_stride,
                kv_slot: pos, kv_stride, pos, rope_theta: 10000.0, eps: 1e-6, norm_v: 1,
            },
            n_heads + n_kv, 1, 1,
        ).unwrap();
        vk.dispatch(
            &vk.p_qknorm_rope_q8,
            &[&in_buf, &param_buf, &out_q8, &kv_q8],
            &crate::ops::QkNormRopeQ8Push {
                n_heads, n_kv, hd,
                rope_angles: hd / 2, rope_pair_stride: hd / 2, rope_denom: hd,
                q_in_off: 0, k_in_off: q_dim as u32, v_in_off: (q_dim + kv_dim) as u32,
                q_out_off: 0, gate_out_off: u32::MAX,
                q_norm_off: 0, k_norm_off: hd,
                kv_k_q8_off: k_q8_off, kv_k_sc_off: k_sc_off,
                kv_v_q8_off: v_q8_off, kv_v_sc_off: v_sc_off,
                kv_slot: pos, kv_stride, pos, rope_theta: 10000.0, eps: 1e-6, norm_v: 1,
            },
            n_heads + n_kv, 1, 1,
        ).unwrap();
        vk.barrier();
        if pos + 1 == seq_len {
            vk.dispatch(
                &vk.p_attn,
                &[&out_f32, &kv_f32, &kv_f32, &out_f32, &out_f32],
                &crate::ops::AttnPush {
                    n_heads, n_kv, hd, kv_stride, kv_cap, is_sliding: 0,
                    start_pos: 0, seq_len, q_off: 0, k_off: 0, v_off: kv_cap * kv_stride,
                    gate_off: u32::MAX, out_off: q_dim as u32, scale: 1.0 / (hd as f32).sqrt(),
                },
                n_heads, 1, 1,
            ).unwrap();
            vk.dispatch_attn_q8(
                &out_q8,
                &kv_q8,
                &out_q8,
                &out_q8,
                &crate::ops::AttnQ8Push {
                    n_heads, n_kv, hd, kv_stride, kv_cap, is_sliding: 0,
                    start_pos: 0, seq_len, q_off: 0,
                    k_q8_off, k_sc_off, v_q8_off, v_sc_off,
                    gate_off: u32::MAX, out_off: q_dim as u32, scale: 1.0 / (hd as f32).sqrt(),
                },
                1,
                None,
            ).unwrap();
        }
        vk.submit_and_wait().unwrap();
    }
    let res_f32 = unsafe { std::slice::from_raw_parts((out_f32.mapped as *const f32).add(q_dim), q_dim) };
    let res_q8 = unsafe { std::slice::from_raw_parts((out_q8.mapped as *const f32).add(q_dim), q_dim) };
    let mut max_kv_err = 0.0f32;
    for i in 0..q_dim {
        let e = (res_f32[i] - res_q8[i]).abs();
        if e > max_kv_err { max_kv_err = e; }
    }
    eprintln!("Vulkan Q8_G32 KV Attention PASS: max_err={max_kv_err:.5}");
    assert!(max_kv_err < 0.02, "Q8 KV attn max_err={max_kv_err}");

    vk.free_buffer(in_buf);
    vk.free_buffer(param_buf);
    vk.free_buffer(out_f32);
    vk.free_buffer(out_q8);
    vk.free_buffer(kv_f32);
    vk.free_buffer(kv_q8);

    // 3. Fused MoE top_k reduction + shared-expert scale (`vk_hc_ops` mode = 4)
    let hs = 2048usize;
    let top_k = 8usize;
    let sh_scale = 0.73f32;
    let a_off = 0u32;
    let b_off = hs as u32;
    let c_off = (hs + top_k * hs) as u32;
    let mut host = vec![0.0f32; hs + top_k * hs + 16];
    for i in 0..hs {
        host[i] = ((i * 17 % 101) as f32 - 50.0) * 0.02;
    }
    let weights = [0.24f32, 0.19, 0.16, 0.13, 0.10, 0.08, 0.06, 0.04];
    for k in 0..top_k {
        host[c_off as usize + k] = weights[k];
        for i in 0..hs {
            host[b_off as usize + k * hs + i] = (((k * 37 + i * 13) % 127) as f32 - 63.0) * 0.03;
        }
    }
    let mut ref_out = vec![0.0f32; hs];
    for i in 0..hs {
        let mut acc = host[i] * sh_scale;
        for k in 0..top_k {
            acc += weights[k] * host[b_off as usize + k * hs + i];
        }
        ref_out[i] = acc;
    }
    let hc_buf = vk.alloc_buffer(host.len() * 4, true).unwrap();
    unsafe { ptr::copy_nonoverlapping(host.as_ptr() as *const u8, hc_buf.mapped, host.len() * 4); }
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_hc_ops,
        &[&hc_buf],
        &crate::ops::HcOpsPush {
            mode: 4, hs: hs as u32, hc: 4, lr: top_k as u32,
            a_off, b_off, c_off, d_off: 0, alpha: sh_scale,
        },
        (hs as u32 + 63) / 64, 1, 1,
    ).unwrap();
    vk.submit_and_wait().unwrap();
    let got = unsafe { std::slice::from_raw_parts(hc_buf.mapped as *const f32, hs) };
    let mut max_moe_err = 0.0f32;
    for i in 0..hs {
        let e = (got[i] - ref_out[i]).abs();
        if e > max_moe_err { max_moe_err = e; }
    }
    vk.free_buffer(hc_buf);
    assert!(max_moe_err < 1e-5, "vk_hc_ops mode=4 max_err={max_moe_err}");

    // 4. Test fused Post-RMSNorm + Residual Add + Layer Scalar + Next Pre-RMSNorm (`p_rmsnorm_fuse`)
    {
        let batch = 3usize;
        let n = 1536usize;
        let eps = 1e-6f32;
        let mut x_h = vec![0.0f32; batch * n];
        let mut h_h = vec![0.0f32; batch * n];
        let mut w1_h = vec![0.0f32; n];
        let mut w2_h = vec![0.0f32; n];
        for i in 0..batch * n {
            x_h[i] = (((i * 29 + 7) % 199) as f32 - 99.0) * 0.013;
            h_h[i] = (((i * 41 + 13) % 197) as f32 - 98.0) * 0.017;
        }
        for i in 0..n {
            w1_h[i] = 0.7 + ((i * 19 % 53) as f32) * 0.015;
            w2_h[i] = 0.8 + ((i * 23 % 47) as f32) * 0.012;
        }
        let x_off = 0u32;
        let h_off = (batch * n) as u32;
        let y_off = (2 * batch * n) as u32;
        let act_buf = vk.alloc_buffer(3 * batch * n * 4, true).unwrap();
        let w1_buf = vk.alloc_buffer(n * 4, true).unwrap();
        let w2_buf = vk.alloc_buffer(n * 4, true).unwrap();
        unsafe {
            ptr::copy_nonoverlapping(w1_h.as_ptr() as *const u8, w1_buf.mapped, n * 4);
            ptr::copy_nonoverlapping(w2_h.as_ptr() as *const u8, w2_buf.mapped, n * 4);
        }
        for &(use_w1, use_w2, x_scale, h_scale) in &[
            (true, true, 1.0f32, 0.83f32),
            (true, false, std::f32::consts::FRAC_1_SQRT_2, 1.0f32),
            (false, true, 1.0f32, 1.0f32),
        ] {
            unsafe {
                ptr::copy_nonoverlapping(x_h.as_ptr() as *const u8, act_buf.mapped, batch * n * 4);
                ptr::copy_nonoverlapping(h_h.as_ptr() as *const u8, act_buf.mapped.add(h_off as usize * 4), batch * n * 4);
            }
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&act_buf, &w1_buf, &w2_buf],
                &crate::ops::RmsNormFusePush {
                    group_size: n as u32,
                    x_off,
                    h_off,
                    y_off,
                    w1_off: if use_w1 { 0 } else { u32::MAX },
                    w2_off: if use_w2 { 0 } else { u32::MAX },
                    eps,
                    x_scale,
                    h_scale,
                },
                batch as u32, 1, 1,
            ).unwrap();
            vk.submit_and_wait().unwrap();
            let got_h = unsafe { std::slice::from_raw_parts((act_buf.mapped as *const f32).add(h_off as usize), batch * n) };
            let got_y = unsafe { std::slice::from_raw_parts((act_buf.mapped as *const f32).add(y_off as usize), batch * n) };
            let mut max_h_err = 0.0f32;
            let mut max_y_err = 0.0f32;
            let mut first_bad = None;
            for t in 0..batch {
                let xs = &x_h[t * n..(t + 1) * n];
                let hs = &h_h[t * n..(t + 1) * n];
                let inv1 = if use_w1 {
                    let ss: f32 = xs.iter().map(|v| v * v).sum();
                    1.0 / (ss / n as f32 + eps).sqrt()
                } else { 1.0 };
                let mut h_ref = vec![0.0f32; n];
                for i in 0..n {
                    let dx = if use_w1 { xs[i] * inv1 * w1_h[i] * x_scale } else { xs[i] * x_scale };
                    h_ref[i] = (hs[i] + dx) * h_scale;
                    let eh = (got_h[t * n + i] - h_ref[i]).abs();
                    if eh > max_h_err { max_h_err = eh; }
                    if eh > 1e-3 && first_bad.is_none() {
                        first_bad = Some(("h", t, i, got_h[t * n + i], h_ref[i]));
                    }
                }
                if use_w2 {
                    let ss2: f32 = h_ref.iter().map(|v| v * v).sum();
                    let inv2 = 1.0 / (ss2 / n as f32 + eps).sqrt();
                    for i in 0..n {
                        let y_ref = h_ref[i] * inv2 * w2_h[i];
                        let ey = (got_y[t * n + i] - y_ref).abs();
                        if ey > max_y_err { max_y_err = ey; }
                        if ey > 1e-3 && first_bad.is_none() {
                            first_bad = Some(("y", t, i, got_y[t * n + i], y_ref));
                        }
                    }
                }
            }
            let max_err = max_h_err.max(max_y_err);
            assert!(max_err < 1e-4, "p_rmsnorm_fuse (w1={use_w1}, w2={use_w2}) h_err={max_h_err} y_err={max_y_err} first={first_bad:?}");
        }
        vk.free_buffer(act_buf);
        vk.free_buffer(w1_buf);
        vk.free_buffer(w2_buf);
    }

    // 5. Test zero-idle coalesced `p_q4_gemv_flat` & `p_q4_gemv_glu_flat` across all non-64 group shapes!
    for &(rows, cols) in &[(64usize, 256usize), (64, 1536), (64, 2560), (32, 9216)] {
        let n_groups = cols / 32;
        let sz = q4_g32_total_bytes(rows, cols);
        let sc_off = q4_g32_scales_offset(rows, cols);
        let mut w_soa = vec![0u8; sz];
        let mut w_deq = vec![0.0f32; rows * cols];
        let mut sc_tmp = vec![0u16; n_groups];
        let (qs_all, sc_rest) = w_soa.split_at_mut(sc_off);
        for r in 0..rows {
            let mut row_f = vec![0.0f32; cols];
            for c in 0..cols {
                row_f[c] = ((((r * cols + c) * 31 + 11) % 251) as f32 - 125.0) * 0.008;
            }
            let q_dst = &mut qs_all[r * (cols / 2)..(r + 1) * (cols / 2)];
            quantize_row_q4_g32(&row_f, q_dst, &mut sc_tmp);
            let s_dst = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
            for (g, &h) in sc_tmp.iter().enumerate() {
                s_dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                let sc = aegon_core::quant::f16_to_f32(h);
                for j in 0..16 {
                    let b = q_dst[g * 16 + j];
                    w_deq[r * cols + g * 32 + j] = ((b & 0x0f) as i32 - 8) as f32 * sc;
                    w_deq[r * cols + g * 32 + 16 + j] = ((b >> 4) as i32 - 8) as f32 * sc;
                }
            }
        }
        let mut x_host = vec![0.0f32; cols];
        let mut ple_host = vec![0.0f32; rows];
        for i in 0..cols {
            x_host[i] = (((i * 17 + 3) % 193) as f32 - 96.0) * 0.012;
        }
        for i in 0..rows {
            ple_host[i] = (((i * 13 + 5) % 97) as f32 - 48.0) * 0.03;
        }

        let w_buf = vk.upload_device_buffer(&w_soa).unwrap();
        let x_buf = vk.alloc_buffer(cols * 4, true).unwrap();
        let y_buf = vk.alloc_buffer(rows * 2 * 4, true).unwrap();
        unsafe {
            ptr::copy_nonoverlapping(x_host.as_ptr() as *const u8, x_buf.mapped, cols * 4);
            ptr::copy_nonoverlapping(ple_host.as_ptr() as *const u8, y_buf.mapped.add(rows * 4), rows * 4);
        }

        // Plain GEMV via dispatch_q4_gemv (hits p_q4_gemv_flat!)
        vk.begin_batch().unwrap();
        vk.dispatch_q4_gemv(
            &w_buf, &x_buf, &y_buf,
            &crate::ops::Q4GemvPush {
                rows: rows as u32, cols: cols as u32,
                qs_word_off: 0, sc_word_off: (sc_off / 4) as u32,
                x_vec4_off: 0, y_f32_off: 0, alpha: 0.75, add_to_y: 0,
            },
        ).unwrap();
        vk.submit_and_wait().unwrap();
        let y_got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
        let mut max_err = 0.0f32;
        let mut bad_info = None;
        for r in 0..rows {
            let ref_v: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum::<f32>() * 0.75;
            let e = (y_got[r] - ref_v).abs();
            if e > max_err { max_err = e; }
            if e > 1e-3 && bad_info.is_none() {
                bad_info = Some((r, y_got[r], ref_v));
            }
        }
        assert!(max_err < 1e-3, "p_q4_gemv_flat ({rows}x{cols}) max_err={max_err} first_bad={bad_info:?} y0..4={:?}", &y_got[..4]);

        // Fused gelu_tanh(y) * ple via add_to_y = rows
        vk.begin_batch().unwrap();
        vk.dispatch_q4_gemv(
            &w_buf, &x_buf, &y_buf,
            &crate::ops::Q4GemvPush {
                rows: rows as u32, cols: cols as u32,
                qs_word_off: 0, sc_word_off: (sc_off / 4) as u32,
                x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: rows as u32,
            },
        ).unwrap();
        vk.submit_and_wait().unwrap();
        let y_got2 = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
        let mut max_ple_err = 0.0f32;
        for r in 0..rows {
            let v: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum();
            let inner = (0.79788456f32 * (v + 0.044715f32 * v * v * v)).clamp(-10.0, 10.0);
            let ref_v = (0.5f32 * v * (1.0 + inner.tanh())) * ple_host[r];
            max_ple_err = max_ple_err.max((y_got2[r] - ref_v).abs());
        }
        assert!(max_ple_err < 1e-3, "p_q4_gemv_flat+ple ({rows}x{cols}) max_err={max_ple_err}");

        // Fused gate+up+GLU via dispatch_q4_gemv_glu (hits p_q4_gemv_glu_flat for cols>=1536!)
        if cols >= 1536 {
            for mode in [0u32, 1u32] {
                vk.begin_batch().unwrap();
                vk.dispatch_q4_gemv_glu(
                    &w_buf, &x_buf, &y_buf,
                    &crate::ops::Q4GemvGluPush {
                        rows: rows as u32, cols: cols as u32,
                        g_qs_word_off: 0, g_sc_word_off: (sc_off / 4) as u32,
                        u_qs_word_off: 0, u_sc_word_off: (sc_off / 4) as u32,
                        x_vec4_off: 0, y_f32_off: 0, mode,
                    },
                ).unwrap();
                vk.submit_and_wait().unwrap();
                let y_glu = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
                let mut max_glu_err = 0.0f32;
                for r in 0..rows {
                    let g: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum();
                    let ref_v = if mode == 0 {
                        (g / (1.0 + (-g).exp())) * g
                    } else {
                        let c = 0.7978845608f32 * (g + 0.044715f32 * g * g * g);
                        (0.5f32 * g * (1.0 + c.tanh())) * g
                    };
                    max_glu_err = max_glu_err.max((y_glu[r] - ref_v).abs());
                }
                assert!(max_glu_err < 1e-3, "p_q4_gemv_glu_flat ({rows}x{cols}, mode={mode}) max_err={max_glu_err}");
            }
        }
        eprintln!("Vulkan Flat Q4 GEMV & GLU ({rows}x{cols}) PASS: gemv_err={max_err:.6} ple_err={max_ple_err:.6}");

        vk.free_buffer(w_buf);
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
    }
}

#[test]
fn vulkan_q3g32_gemv_glu_and_dp4a_gemm_accuracy() {
    let vk = match VkContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping Vulkan Q3_G32 test (no ICD): {e}");
            return;
        }
    };
    eprintln!(
        "Testing Vulkan Q3_G32 on: {} (UMA={}, DP4A={}, Q3_TILED={})",
        vk.device_name,
        vk.is_uma,
        vk.has_dp4a,
        vk.p_q3g32_gemm_dp4a_tiled.is_some()
    );

    let pool = aegon_cpu::pool::CpuPool::new(4);
    let shapes: &[(usize, usize)] = &[(67, 1536), (64, 2048), (73, 2560)];
    let batches: &[usize] = &[1, 3, 4, 32, 37];

    let mut worst_gemv = 0.0f32;
    let mut worst_ple = 0.0f32;
    let mut worst_glu_silu = 0.0f32;
    let mut worst_glu_gelu = 0.0f32;
    let mut worst_gemm_dp4a = 0.0f32;
    let mut worst_gemm_dp4a_exact = 0.0f32;

    for &(rows, cols) in shapes {
        let n_groups = cols / 32;
        let hi1_off = aegon_core::quant::q3_g32_hi1_offset(rows, cols);
        let sc_off = aegon_core::quant::q3_g32_scales_offset(rows, cols);
        let mat_bytes_len = aegon_core::quant::q3_g32_total_bytes(rows, cols);

        // Generate two distinct deterministic matrices (gate & up) packed into ONE slab
        let mut wg_f32 = vec![0.0f32; rows * cols];
        let mut wu_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                wg_f32[idx] = ((((idx * 37 + 11) % 251) as f32 - 125.0) * 0.004)
                    + (((r * 13 + c * 7) % 97) as f32 - 48.0) * 0.002;
                wu_f32[idx] = ((((idx * 29 + 19) % 241) as f32 - 120.0) * 0.004)
                    - (((r * 17 + c * 11) % 89) as f32 - 44.0) * 0.002;
            }
        }
        let wg_q3 = aegon_core::quant::quantize_matrix_q3_g32(&wg_f32, rows, cols);
        let wu_q3 = aegon_core::quant::quantize_matrix_q3_g32(&wu_f32, rows, cols);
        assert_eq!(wg_q3.len(), mat_bytes_len);
        assert_eq!(wu_q3.len(), mat_bytes_len);

        // Pack both into one 128B-aligned slab to verify both zero & non-zero offsets!
        let u_byte_off = aegon_core::format::align_up(
            mat_bytes_len as u64,
            aegon_core::format::DATA_ALIGN,
        ) as usize;
        let mut slab_bytes = vec![0u8; u_byte_off + mat_bytes_len];
        slab_bytes[..mat_bytes_len].copy_from_slice(&wg_q3);
        slab_bytes[u_byte_off..u_byte_off + mat_bytes_len].copy_from_slice(&wu_q3);

        let g_qs_w = 0u32;
        let g_hi1_w = (hi1_off / 4) as u32;
        let g_sc_w = (sc_off / 4) as u32;
        let u_qs_w = (u_byte_off / 4) as u32;
        let u_hi1_w = ((u_byte_off + hi1_off) / 4) as u32;
        let u_sc_w = ((u_byte_off + sc_off) / 4) as u32;

        // Exact dequantized matrices for FP32 GEMV/GLU reference
        let mut wg_deq = vec![0.0f32; rows * cols];
        let mut wu_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            aegon_core::quant::dequantize_row_q3_g32_bytes(
                &wg_q3[r * (cols / 4)..(r + 1) * (cols / 4)],
                &wg_q3[hi1_off + r * (cols / 8)..hi1_off + (r + 1) * (cols / 8)],
                &wg_q3[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2],
                &mut wg_deq[r * cols..(r + 1) * cols],
            );
            aegon_core::quant::dequantize_row_q3_g32_bytes(
                &wu_q3[r * (cols / 4)..(r + 1) * (cols / 4)],
                &wu_q3[hi1_off + r * (cols / 8)..hi1_off + (r + 1) * (cols / 8)],
                &wu_q3[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2],
                &mut wu_deq[r * cols..(r + 1) * cols],
            );
        }

        let max_batch = *batches.iter().max().unwrap();
        let mut x_host = vec![0.0f32; max_batch * cols];
        for t in 0..max_batch {
            for c in 0..cols {
                let tf = t as f32;
                let cf = c as f32;
                x_host[t * cols + c] =
                    ((tf * 0.371 + cf * 0.193).cos() + 0.35 * (tf * 0.613 - cf * 0.117).sin()) * 0.85;
            }
        }
        let mut ple_host = vec![0.0f32; rows];
        for r in 0..rows {
            ple_host[r] = (((r * 19 + 7) % 103) as f32 - 51.0) * 0.025;
        }

        let w_buf = vk.upload_device_buffer(&slab_bytes).unwrap();
        let x_bytes = unsafe {
            std::slice::from_raw_parts(x_host.as_ptr() as *const u8, max_batch * cols * 4)
        };
        let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
        let y_stride_pad = rows + 5;
        let y_buf = vk.alloc_buffer((max_batch * y_stride_pad + rows).max(rows * 2) * 4, true).unwrap();
        let q_buf = vk.alloc_buffer(max_batch * n_groups * 32, true).unwrap();
        let m_buf = vk.alloc_buffer(max_batch * n_groups * 8, true).unwrap();

        // 1. Plain GEMV (alpha = 0.75, add_to_y = 0) on both W_g and W_u
        let alpha = 0.75f32;
        vk.begin_batch().unwrap();
        vk.cmd_q3g32_gemv(
            &w_buf,
            &x_buf,
            &y_buf,
            &Q3g32GemvPush {
                rows: rows as u32,
                cols: cols as u32,
                qs_word_off: g_qs_w,
                hi1_word_off: g_hi1_w,
                sc_word_off: g_sc_w,
                x_vec4_off: 0,
                y_f32_off: 0,
                alpha,
                add_to_y: 0,
            },
        )
        .unwrap();
        vk.cmd_q3g32_gemv(
            &w_buf,
            &x_buf,
            &y_buf,
            &Q3g32GemvPush {
                rows: rows as u32,
                cols: cols as u32,
                qs_word_off: u_qs_w,
                hi1_word_off: u_hi1_w,
                sc_word_off: u_sc_w,
                x_vec4_off: 0,
                y_f32_off: rows as u32,
                alpha: 1.0,
                add_to_y: 0,
            },
        )
        .unwrap();
        vk.submit_and_wait().unwrap();

        let y_gemv = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows * 2) };
        let mut shape_gemv_err = 0.0f32;
        for r in 0..rows {
            let ref_g: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_host[c]).sum::<f32>() * alpha;
            let ref_u: f32 = (0..cols).map(|c| wu_deq[r * cols + c] * x_host[c]).sum();
            shape_gemv_err = shape_gemv_err
                .max((y_gemv[r] - ref_g).abs())
                .max((y_gemv[rows + r] - ref_u).abs());
        }
        worst_gemv = worst_gemv.max(shape_gemv_err);
        assert!(
            shape_gemv_err < 5e-4,
            "vk_q3g32_gemv ({rows}x{cols}) max_abs_diff={shape_gemv_err}"
        );

        // Also verify vk_q3g32_gemv matches aegon_cpu::kernels::q3_g32_gemv_pool on exact Q8-quantized x
        {
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; n_groups];
            let mut xsum = vec![0i32; n_groups];
            aegon_core::quant::quantize_act_q8_g32(&x_host[..cols], &mut xq, &mut xsc, &mut xsum);
            let mut cpu_out = vec![0.0f32; rows];
            aegon_cpu::kernels::q3_g32_gemv_pool(&pool, &wg_q3, rows, cols, &xq, &xsc, &xsum, &mut cpu_out);
            let x_q8_f32: Vec<f32> = (0..cols).map(|c| xq[c] as f32 * xsc[c / 32]).collect();
            let x_q8_buf = vk
                .upload_device_buffer(unsafe {
                    std::slice::from_raw_parts(x_q8_f32.as_ptr() as *const u8, cols * 4)
                })
                .unwrap();
            vk.begin_batch().unwrap();
            vk.cmd_q3g32_gemv(
                &w_buf,
                &x_q8_buf,
                &y_buf,
                &Q3g32GemvPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: g_qs_w,
                    hi1_word_off: g_hi1_w,
                    sc_word_off: g_sc_w,
                    x_vec4_off: 0,
                    y_f32_off: 0,
                    alpha: 1.0,
                    add_to_y: 0,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            let y_got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
            let mut pool_diff = 0.0f32;
            for r in 0..rows {
                pool_diff = pool_diff.max((y_got[r] - cpu_out[r]).abs());
            }
            vk.free_buffer(x_q8_buf);
            worst_gemv = worst_gemv.max(pool_diff);
            assert!(
                pool_diff < 5e-4,
                "vk_q3g32_gemv vs q3_g32_gemv_pool ({rows}x{cols}) max_abs_diff={pool_diff}"
            );
        }

        // 2. GEMV with add_to_y > 0 (Gemma 4 PLE gelu_tanh epilogue)
        unsafe {
            ptr::copy_nonoverlapping(
                ple_host.as_ptr() as *const u8,
                y_buf.mapped.add(rows * 4),
                rows * 4,
            );
        }
        vk.begin_batch().unwrap();
        vk.cmd_q3g32_gemv(
            &w_buf,
            &x_buf,
            &y_buf,
            &Q3g32GemvPush {
                rows: rows as u32,
                cols: cols as u32,
                qs_word_off: g_qs_w,
                hi1_word_off: g_hi1_w,
                sc_word_off: g_sc_w,
                x_vec4_off: 0,
                y_f32_off: 0,
                alpha: 1.0,
                add_to_y: rows as u32,
            },
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        let y_ple = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
        let mut shape_ple_err = 0.0f32;
        for r in 0..rows {
            let v: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_host[c]).sum();
            let inner = (0.79788456f32 * (v + 0.044715f32 * v * v * v)).clamp(-10.0, 10.0);
            let ref_v = (0.5f32 * v * (1.0 + inner.tanh())) * ple_host[r];
            shape_ple_err = shape_ple_err.max((y_ple[r] - ref_v).abs());
        }
        worst_ple = worst_ple.max(shape_ple_err);
        assert!(
            shape_ple_err < 5e-4,
            "vk_q3g32_gemv+ple ({rows}x{cols}) max_abs_diff={shape_ple_err}"
        );

        // 3. Fused Q3_G32 GEMV+GLU (mode = 0 SiLU & mode = 1 GeLU_tanh)
        for mode in [0u32, 1u32] {
            vk.begin_batch().unwrap();
            vk.cmd_q3g32_gemv_glu(
                &w_buf,
                &x_buf,
                &y_buf,
                &Q3g32GemvGluPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    g_qs_word_off: g_qs_w,
                    g_hi1_word_off: g_hi1_w,
                    g_sc_word_off: g_sc_w,
                    u_qs_word_off: u_qs_w,
                    u_hi1_word_off: u_hi1_w,
                    u_sc_word_off: u_sc_w,
                    x_vec4_off: 0,
                    y_f32_off: 0,
                    mode,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            let y_glu = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
            let mut shape_glu_err = 0.0f32;
            for r in 0..rows {
                let g: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_host[c]).sum();
                let u: f32 = (0..cols).map(|c| wu_deq[r * cols + c] * x_host[c]).sum();
                let ref_v = if mode == 0 {
                    (g / (1.0 + (-g.clamp(-20.0, 20.0)).exp())) * u
                } else {
                    let c = (0.7978845608f32 * (g + 0.044715f32 * g * g * g)).clamp(-10.0, 10.0);
                    (0.5f32 * g * (1.0 + c.tanh())) * u
                };
                shape_glu_err = shape_glu_err.max((y_glu[r] - ref_v).abs());
            }
            if mode == 0 {
                worst_glu_silu = worst_glu_silu.max(shape_glu_err);
            } else {
                worst_glu_gelu = worst_glu_gelu.max(shape_glu_err);
            }
            assert!(
                shape_glu_err < 5e-4,
                "vk_q3g32_gemv_glu ({rows}x{cols}, mode={mode}) max_abs_diff={shape_glu_err}"
            );
        }

        // 4. Batched Q3_G32 INT8 DP4A Tiled GEMM paired with vk_quant_act.comp
        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; n_groups];
        let mut xsum = vec![0i32; n_groups];
        let mut cpu_ref = vec![0.0f32; rows];
        for &batch in batches {
            let stride = if batch == 37 { y_stride_pad } else { rows };
            let tot_grp = (batch * n_groups) as u32;
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_quant_act,
                &[&x_buf, &q_buf, &m_buf],
                &crate::ops::QuantActPush {
                    total_groups: tot_grp,
                    x_vec4_off: 0,
                    q_word_off: 0,
                    meta_vec2_off: 0,
                },
                (tot_grp + 7) / 8,
                1,
                1,
            )
            .unwrap();
            vk.barrier();
            vk.cmd_q3g32_gemm_dp4a_tiled(
                &w_buf,
                &x_buf,
                &q_buf,
                &m_buf,
                &y_buf,
                0,
                &Q3g32GemmDp4aPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: u_qs_w,
                    hi1_word_off: u_hi1_w,
                    sc_word_off: u_sc_w,
                    q_uvec4_off: 0,
                    meta_vec2_off: 0,
                    y_f32_off: 0,
                    batch: batch as u32,
                    y_row_stride: stride as u32,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();

            let y_got = unsafe {
                std::slice::from_raw_parts(y_buf.mapped as *const f32, batch * stride)
            };
            if vk.p_q3g32_gemm_dp4a_tiled.is_some() {
                let q_gpu = unsafe {
                    std::slice::from_raw_parts(q_buf.mapped as *const i8, batch * cols)
                };
                let mut batch_err = 0.0f32;
                let mut batch_err_gpu_q = 0.0f32;
                let mut q_mismatches = 0usize;
                for t in 0..batch {
                    aegon_core::quant::quantize_act_q8_g32(
                        &x_host[t * cols..(t + 1) * cols],
                        &mut xq,
                        &mut xsc,
                        &mut xsum,
                    );
                    let mut xq_gpu = vec![0i8; cols];
                    let mut xsum_gpu = vec![0i32; n_groups];
                    for g in 0..n_groups {
                        let mut s = 0i32;
                        for j in 0..32 {
                            let v = q_gpu[t * cols + g * 32 + j];
                            xq_gpu[g * 32 + j] = v;
                            s += v as i32;
                            if v != xq[g * 32 + j] {
                                q_mismatches += 1;
                            }
                        }
                        xsum_gpu[g] = s;
                    }
                    aegon_cpu::kernels::q3_g32_gemv_pool(
                        &pool,
                        &wu_q3,
                        rows,
                        cols,
                        &xq_gpu,
                        &xsc,
                        &xsum_gpu,
                        &mut cpu_ref,
                    );
                    for r in 0..rows {
                        let e = (y_got[t * stride + r] - cpu_ref[r]).abs();
                        if e > batch_err_gpu_q {
                            batch_err_gpu_q = e;
                        }
                    }
                    aegon_cpu::kernels::q3_g32_gemv_pool(
                        &pool,
                        &wu_q3,
                        rows,
                        cols,
                        &xq,
                        &xsc,
                        &xsum,
                        &mut cpu_ref,
                    );
                    for r in 0..rows {
                        let e = (y_got[t * stride + r] - cpu_ref[r]).abs();
                        if e > batch_err {
                            batch_err = e;
                        }
                    }
                }
                worst_gemm_dp4a = worst_gemm_dp4a.max(batch_err);
                worst_gemm_dp4a_exact = worst_gemm_dp4a_exact.max(batch_err_gpu_q);
                assert!(
                    batch_err_gpu_q < 5e-4,
                    "vk_q3g32_gemm_dp4a_tiled exact ({rows}x{cols}, batch={batch}) max_abs_diff={batch_err_gpu_q}"
                );
                assert!(
                    batch_err < 5e-3,
                    "vk_q3g32_gemm_dp4a_tiled ({rows}x{cols}, batch={batch}) max_abs_diff={batch_err} (q_mismatches={q_mismatches})"
                );
            } else {
                let mut batch_err = 0.0f32;
                for t in 0..batch {
                    for r in 0..rows {
                        let expected: f32 = (0..cols)
                            .map(|c| wu_deq[r * cols + c] * x_host[t * cols + c])
                            .sum();
                        let e = (y_got[t * stride + r] - expected).abs();
                        if e > batch_err {
                            batch_err = e;
                        }
                    }
                }
                worst_gemm_dp4a = worst_gemm_dp4a.max(batch_err);
                assert!(
                    batch_err < 5e-4,
                    "vk_q3g32_gemm fallback ({rows}x{cols}, batch={batch}) max_abs_diff={batch_err}"
                );
            }
        }

        vk.free_buffer(w_buf);
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
        vk.free_buffer(q_buf);
        vk.free_buffer(m_buf);
    }

    eprintln!(
        "Vulkan Q3_G32 accuracy PASS: gemv={worst_gemv:.2e}, ple={worst_ple:.2e}, glu_silu={worst_glu_silu:.2e}, glu_gelu={worst_glu_gelu:.2e}, dp4a_gemm_vs_cpu_q8={worst_gemm_dp4a:.2e}, dp4a_gemm_vs_gpu_q8={worst_gemm_dp4a_exact:.2e}"
    );
}

#[test]
fn vulkan_q2g32_gemm_dp4a_vs_gemv() {
    let vk = match VkContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping Vulkan Q2_G32 GEMM test (no ICD): {e}");
            return;
        }
    };
    eprintln!(
        "Testing Vulkan Q2_G32 DP4A GEMM & GLU on: {} (UMA={}, DP4A={})",
        vk.device_name, vk.is_uma, vk.has_dp4a
    );

    let shapes: &[(usize, usize)] = &[(512, 2048), (2048, 512), (67, 512)];
    let batches: &[usize] = &[1, 2, 3, 4, 7, 16, 33];
    let mut worst_gemm = 0.0f32;
    let mut worst_glu = 0.0f32;

    for &(rows, cols) in shapes {
        let n_groups = cols / 32;
        let sc_off = aegon_core::quant::q2_g32_scales_offset(rows, cols);
        let mat_bytes = aegon_core::quant::q2_g32_total_bytes(rows, cols);

        let build_q2 = |seed: usize| -> Vec<u8> {
            let mut buf = vec![0u8; mat_bytes];
            let (qs_all, sc_rest) = buf.split_at_mut(sc_off);
            let mut row_f = vec![0.0f32; cols];
            let mut sc_u16 = vec![0u16; n_groups];
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    row_f[c] = ((((idx * (29 + seed) + 13) % 251) as f32 - 125.0) * 0.0004)
                        + (((r * 17 + c * (5 + seed)) % 97) as f32 - 48.0) * 0.0002;
                }
                let q_dst = &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)];
                aegon_core::quant::quantize_row_q2_g32(&row_f, q_dst, &mut sc_u16);
                let s_dst = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
                for (g, &h) in sc_u16.iter().enumerate() {
                    s_dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            buf
        };

        let wg_q2 = build_q2(0);
        let wu_q2 = build_q2(7);
        let u_byte_off = aegon_core::format::align_up(
            mat_bytes as u64,
            aegon_core::format::DATA_ALIGN,
        ) as usize;
        let mut slab_bytes = vec![0u8; u_byte_off + mat_bytes];
        slab_bytes[..mat_bytes].copy_from_slice(&wg_q2);
        slab_bytes[u_byte_off..u_byte_off + mat_bytes].copy_from_slice(&wu_q2);

        let g_qs_w = 0u32;
        let g_sc_w = (sc_off / 4) as u32;
        let u_qs_w = (u_byte_off / 4) as u32;
        let u_sc_w = ((u_byte_off + sc_off) / 4) as u32;

        let max_batch = *batches.iter().max().unwrap();
        let mut x_host = vec![0.0f32; max_batch * cols];
        let mut x_q8_f32 = vec![0.0f32; max_batch * cols];
        let mut xq_tmp = vec![0i8; cols];
        let mut xsc_tmp = vec![0.0f32; n_groups];
        let mut xsum_tmp = vec![0i32; n_groups];
        for t in 0..max_batch {
            for c in 0..cols {
                let tf = t as f32;
                let cf = c as f32;
                x_host[t * cols + c] =
                    ((tf * 0.371 + cf * 0.193).cos() + 0.35 * (tf * 0.613 - cf * 0.117).sin()) * 0.35;
            }
            aegon_core::quant::quantize_act_q8_g32(
                &x_host[t * cols..(t + 1) * cols],
                &mut xq_tmp,
                &mut xsc_tmp,
                &mut xsum_tmp,
            );
            for c in 0..cols {
                x_q8_f32[t * cols + c] = (xq_tmp[c] as f32) * xsc_tmp[c / 32];
            }
        }

        let w_buf = vk.upload_device_buffer(&slab_bytes).unwrap();
        let x_bytes = unsafe {
            std::slice::from_raw_parts(x_host.as_ptr() as *const u8, max_batch * cols * 4)
        };
        let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
        let xq8_bytes = unsafe {
            std::slice::from_raw_parts(x_q8_f32.as_ptr() as *const u8, max_batch * cols * 4)
        };
        let x_q8_buf = vk.upload_device_buffer(xq8_bytes).unwrap();
        let y_stride_pad = rows + 5;
        let y_gemm_buf = vk.alloc_buffer(max_batch * y_stride_pad * 4, true).unwrap();
        let y_ref_buf = vk.alloc_buffer(max_batch * rows * 4, true).unwrap();
        let y_ref_q8_buf = vk.alloc_buffer(max_batch * rows * 4, true).unwrap();
        let q_buf = vk.alloc_buffer(max_batch * n_groups * 32, false).unwrap();
        let m_buf = vk.alloc_buffer(max_batch * n_groups * 8, false).unwrap();

        for &batch in batches {
            let stride = if batch == 33 { y_stride_pad } else { rows };
            let tot_grp = (batch * n_groups) as u32;

            // 1. Plain Q2_G32 DP4A GEMM vs per-token vk_q2g32_gemv (both FP32 x and Q8-matched x)
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_quant_act,
                &[&x_buf, &q_buf, &m_buf],
                &crate::ops::QuantActPush {
                    total_groups: tot_grp,
                    x_vec4_off: 0,
                    q_word_off: 0,
                    meta_vec2_off: 0,
                },
                (tot_grp + 7) / 8,
                1,
                1,
            )
            .unwrap();
            vk.barrier();
            vk.cmd_q2g32_gemm_dp4a(
                &w_buf,
                &x_buf,
                &q_buf,
                &m_buf,
                &y_gemm_buf,
                0,
                &crate::ops::Q2g32GemmDp4aPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: u_qs_w,
                    sc_word_off: u_sc_w,
                    q_uvec4_off: 0,
                    meta_vec2_off: 0,
                    y_f32_off: 0,
                    batch: batch as u32,
                    y_row_stride: stride as u32,
                },
            )
            .unwrap();
            for t in 0..batch {
                vk.dispatch(
                    &vk.p_q2g32_gemv,
                    &[&w_buf, &x_buf, &y_ref_buf],
                    &crate::ops::Q2g32GemvPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: u_qs_w,
                        sc_word_off: u_sc_w,
                        x_vec4_off: (t * cols / 4) as u32,
                        y_f32_off: (t * rows) as u32,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                    ((rows + 15) / 16) as u32,
                    1,
                    1,
                )
                .unwrap();
                vk.dispatch(
                    &vk.p_q2g32_gemv,
                    &[&w_buf, &x_q8_buf, &y_ref_q8_buf],
                    &crate::ops::Q2g32GemvPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: u_qs_w,
                        sc_word_off: u_sc_w,
                        x_vec4_off: (t * cols / 4) as u32,
                        y_f32_off: (t * rows) as u32,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                    ((rows + 15) / 16) as u32,
                    1,
                    1,
                )
                .unwrap();
            }
            vk.submit_and_wait().unwrap();

            let y_got = unsafe {
                std::slice::from_raw_parts(y_gemm_buf.mapped as *const f32, batch * stride)
            };
            let y_ref = unsafe {
                std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, batch * rows)
            };
            let y_ref_q8 = unsafe {
                std::slice::from_raw_parts(y_ref_q8_buf.mapped as *const f32, batch * rows)
            };
            let mut diff = 0.0f32;
            let mut diff_q8 = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    diff = diff.max((y_got[t * stride + r] - y_ref[t * rows + r]).abs());
                    diff_q8 = diff_q8.max((y_got[t * stride + r] - y_ref_q8[t * rows + r]).abs());
                }
            }
            worst_gemm = worst_gemm.max(diff);
            assert!(
                diff_q8 < 5e-4,
                "vk_q2g32_gemm_dp4a vs q8-matched gemv ({rows}x{cols}, batch={batch}) max_abs_diff={diff_q8}"
            );
            assert!(
                diff < 5e-3,
                "vk_q2g32_gemm_dp4a vs fp32 gemv ({rows}x{cols}, batch={batch}) max_abs_diff={diff}"
            );

            // 2. Fused gate+up+SiLU Q2_G32 DP4A GEMM vs per-token vk_q2g32_gemv_glu
            vk.begin_batch().unwrap();
            vk.cmd_q2g32_gemm_dp4a_glu(
                &w_buf,
                &x_buf,
                &q_buf,
                &m_buf,
                &y_gemm_buf,
                0,
                &crate::ops::Q2g32GemmDp4aGluPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    g_qs_word_off: g_qs_w,
                    g_sc_word_off: g_sc_w,
                    u_qs_word_off: u_qs_w,
                    u_sc_word_off: u_sc_w,
                    q_uvec4_off: 0,
                    meta_vec2_off: 0,
                    y_f32_off: 0,
                    batch: batch as u32,
                    y_row_stride: stride as u32,
                },
            )
            .unwrap();
            for t in 0..batch {
                vk.dispatch(
                    &vk.p_q2g32_gemv_glu,
                    &[&w_buf, &x_buf, &y_ref_buf],
                    &crate::ops::Q2g32GemvGluPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        g_qs_word_off: g_qs_w,
                        g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w,
                        u_sc_word_off: u_sc_w,
                        x_vec4_off: (t * cols / 4) as u32,
                        y_f32_off: (t * rows) as u32,
                        mode: 0,
                    },
                    ((rows + 3) / 4) as u32,
                    1,
                    1,
                )
                .unwrap();
            }
            vk.submit_and_wait().unwrap();

            let y_got = unsafe {
                std::slice::from_raw_parts(y_gemm_buf.mapped as *const f32, batch * stride)
            };
            let y_ref = unsafe {
                std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, batch * rows)
            };
            let mut glu_diff = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    glu_diff = glu_diff.max((y_got[t * stride + r] - y_ref[t * rows + r]).abs());
                }
            }
            worst_glu = worst_glu.max(glu_diff);
            assert!(
                glu_diff < 5e-3,
                "vk_q2g32_gemm_dp4a_glu vs gemv_glu ({rows}x{cols}, batch={batch}) max_abs_diff={glu_diff}"
            );

            // 3. Exact FP32 multi-token vk_q2g32_gemm & vk_q2g32_gemm_glu vs per-token GEMV
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_q2g32_gemm,
                &[&w_buf, &x_buf, &y_gemm_buf],
                &crate::ops::Q2g32GemmPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: u_qs_w,
                    sc_word_off: u_sc_w,
                    x_vec4_off: 0,
                    y_f32_off: 0,
                    batch: batch as u32,
                    y_row_stride: stride as u32,
                },
                ((rows + 15) / 16) as u32,
                ((batch + 3) / 4) as u32,
                1,
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            let y_f32_got = unsafe {
                std::slice::from_raw_parts(y_gemm_buf.mapped as *const f32, batch * stride)
            };
            // Re-run reference gemv into y_ref_buf (y_ref_buf currently holds glu ref)
            vk.begin_batch().unwrap();
            for t in 0..batch {
                vk.dispatch(
                    &vk.p_q2g32_gemv,
                    &[&w_buf, &x_buf, &y_ref_buf],
                    &crate::ops::Q2g32GemvPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: u_qs_w,
                        sc_word_off: u_sc_w,
                        x_vec4_off: (t * cols / 4) as u32,
                        y_f32_off: (t * rows) as u32,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                    ((rows + 15) / 16) as u32,
                    1,
                    1,
                )
                .unwrap();
            }
            vk.submit_and_wait().unwrap();
            let y_f32_ref = unsafe {
                std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, batch * rows)
            };
            let mut f32_diff = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    f32_diff = f32_diff.max((y_f32_got[t * stride + r] - y_f32_ref[t * rows + r]).abs());
                }
            }
            assert!(
                f32_diff < 1e-4,
                "vk_q2g32_gemm (FP32) vs gemv ({rows}x{cols}, batch={batch}) max_abs_diff={f32_diff}"
            );

            // Also test indirect token gather via idx_off (shuffled token order)
            let idx_buf = vk.alloc_buffer((batch * 4).max(256), true).unwrap();
            let mut perm: Vec<u32> = (0..batch as u32).map(|t| (t * 7 + 3) % (batch as u32)).collect();
            unsafe {
                ptr::copy_nonoverlapping(perm.as_ptr(), idx_buf.mapped as *mut u32, batch);
            }

            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_q2g32_gemm_glu,
                &[&w_buf, &x_buf, &y_gemm_buf, &idx_buf],
                &crate::ops::Q2g32GemmGluPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    g_qs_word_off: g_qs_w,
                    g_sc_word_off: g_sc_w,
                    u_qs_word_off: u_qs_w,
                    u_sc_word_off: u_sc_w,
                    x_vec4_off: 0,
                    y_f32_off: 0,
                    batch: batch as u32,
                    y_row_stride: stride as u32,
                    idx_off: 0,
                },
                ((rows + 1) / 2) as u32,
                ((batch + 3) / 4) as u32,
                1,
            )
            .unwrap();
            for t in 0..batch {
                vk.dispatch(
                    &vk.p_q2g32_gemv_glu,
                    &[&w_buf, &x_buf, &y_ref_buf],
                    &crate::ops::Q2g32GemvGluPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        g_qs_word_off: g_qs_w,
                        g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w,
                        u_sc_word_off: u_sc_w,
                        x_vec4_off: (perm[t] as usize * cols / 4) as u32,
                        y_f32_off: (t * rows) as u32,
                        mode: 0,
                    },
                    ((rows + 3) / 4) as u32,
                    1,
                    1,
                )
                .unwrap();
            }
            vk.submit_and_wait().unwrap();
            let y_glu_f32_got = unsafe {
                std::slice::from_raw_parts(y_gemm_buf.mapped as *const f32, batch * stride)
            };
            let y_glu_f32_ref = unsafe {
                std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, batch * rows)
            };
            let mut glu_f32_diff = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    glu_f32_diff = glu_f32_diff.max((y_glu_f32_got[t * stride + r] - y_glu_f32_ref[t * rows + r]).abs());
                }
            }
            vk.free_buffer(idx_buf);
            perm.clear();
            assert!(
                glu_f32_diff < 1e-6,
                "vk_q2g32_gemm_glu (FP32 indirect) vs gemv_glu ({rows}x{cols}, batch={batch}) max_abs_diff={glu_f32_diff}"
            );
        }

        vk.free_buffer(w_buf);
        vk.free_buffer(x_buf);
        vk.free_buffer(x_q8_buf);
        vk.free_buffer(y_gemm_buf);
        vk.free_buffer(y_ref_buf);
        vk.free_buffer(y_ref_q8_buf);
        vk.free_buffer(q_buf);
        vk.free_buffer(m_buf);
    }
    eprintln!(
        "Vulkan Q2_G32 DP4A GEMM accuracy PASS: gemm_vs_gemv={worst_gemm:.2e}, glu_vs_gemv_glu={worst_glu:.2e}"
    );
}

#[test]
fn vulkan_fwht_and_fused_quant_accuracy() {
    let vk = match VkContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping Vulkan FWHT test (no ICD): {e}");
            return;
        }
    };
    eprintln!(
        "Testing Vulkan FWHT & fused quant on: {} (UMA={}, DP4A={})",
        vk.device_name, vk.is_uma, vk.has_dp4a
    );

    let dims = [1536usize, 2048, 2560, 6144, 9216, 10240, 12288];
    let mut worst_fwht = 0.0f32;
    let mut worst_inv = 0.0f32;
    let mut worst_dot_rel = 0.0f32;
    let mut worst_meta = 0.0f32;
    let mut total_fused_q_mismatches = 0usize;

    for &had_log2 in &[6u32, 7u32] {
        for &dim in &dims {
            // Include heavy-tailed outliers to stress dynamic range & butterfly order
            let mut x_host = vec![0.0f32; dim];
            let mut w_host = vec![0.0f32; dim];
            for c in 0..dim {
                let cf = c as f32;
                let mut xv = (cf * 0.137 + had_log2 as f32).sin() * 0.7
                    + (cf * 0.043).cos() * 0.3;
                if c % 127 == 13 {
                    xv *= 18.0;
                }
                x_host[c] = xv;
                w_host[c] = (cf * 0.211 - 0.5).cos() * 0.4 + (cf * 0.071).sin() * 0.25;
            }

            let mut x_ref = x_host.clone();
            aegon_core::quant::fwht_inplace(&mut x_ref, had_log2);

            let x_bytes = unsafe {
                std::slice::from_raw_parts(x_host.as_ptr() as *const u8, dim * 4)
            };
            let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
            let y_buf = vk.alloc_buffer(dim * 4, true).unwrap();

            // 1. Out-of-place FWHT vs aegon_core::quant::fwht_inplace
            vk.begin_batch().unwrap();
            vk.cmd_fwht(&x_buf, &y_buf, 0, 0, dim as u32, had_log2).unwrap();
            vk.submit_and_wait().unwrap();

            let y_got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, dim) };
            let mut dim_err = 0.0f32;
            for c in 0..dim {
                dim_err = dim_err.max((y_got[c] - x_ref[c]).abs());
            }
            worst_fwht = worst_fwht.max(dim_err);
            assert!(
                dim_err < 1e-5,
                "vk_fwht (B={}, dim={dim}) max_err={dim_err}",
                1u32 << had_log2
            );

            // 2. Dot product invariance: dot(W·H, x·H_gpu) == dot(W, x) to FP32 precision
            let mut w_rot = w_host.clone();
            aegon_core::quant::hadamard_rotate_rows(&mut w_rot, 1, dim, had_log2);
            let dot_unrot: f64 = (0..dim).map(|c| w_host[c] as f64 * x_host[c] as f64).sum();
            let dot_rot: f64 = (0..dim).map(|c| w_rot[c] as f64 * y_got[c] as f64).sum();
            let rel = ((dot_rot - dot_unrot).abs() / dot_unrot.abs().max(1.0)) as f32;
            worst_dot_rel = worst_dot_rel.max(rel);
            assert!(
                rel < 1e-5,
                "dot(W·H, x·H_gpu) vs dot(W, x) (B={}, dim={dim}): unrot={dot_unrot}, rot={dot_rot}, rel={rel}",
                1u32 << had_log2
            );

            // 3. In-place involution: H * (H * x) == x
            vk.begin_batch().unwrap();
            vk.cmd_fwht(&y_buf, &y_buf, 0, 0, dim as u32, had_log2).unwrap();
            vk.submit_and_wait().unwrap();
            let y_inv = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, dim) };
            let mut inv_err = 0.0f32;
            for c in 0..dim {
                inv_err = inv_err.max((y_inv[c] - x_host[c]).abs());
            }
            worst_inv = worst_inv.max(inv_err);
            assert!(
                inv_err < 1e-5,
                "vk_fwht in-place involution (B={}, dim={dim}) max_err={inv_err}",
                1u32 << had_log2
            );

            // 4. Fused vk_quant_act_had vs separate vk_fwht + vk_quant_act (batched = 3)
            let batch = 3usize;
            let mut xb_host = vec![0.0f32; batch * dim];
            for t in 0..batch {
                for c in 0..dim {
                    xb_host[t * dim + c] =
                        ((t as f32 * 0.53 + c as f32 * 0.17).sin() + 0.25 * (c as f32 * 0.09).cos())
                            * if (c + t * 19) % 131 == 7 { 12.0 } else { 1.0 };
                }
            }
            let xb_buf = vk
                .upload_device_buffer(unsafe {
                    std::slice::from_raw_parts(xb_host.as_ptr() as *const u8, batch * dim * 4)
                })
                .unwrap();
            let rot_buf = vk.alloc_buffer(batch * dim * 4, false).unwrap();
            let q_sep = vk.alloc_buffer(batch * dim, true).unwrap();
            let m_sep = vk.alloc_buffer(batch * (dim / 32) * 8, true).unwrap();
            let q_fus = vk.alloc_buffer(batch * dim, true).unwrap();
            let m_fus = vk.alloc_buffer(batch * (dim / 32) * 8, true).unwrap();

            vk.begin_batch().unwrap();
            vk.cmd_fwht(&xb_buf, &rot_buf, 0, 0, (batch * dim) as u32, had_log2)
                .unwrap();
            vk.barrier();
            vk.cmd_quant_act(&rot_buf, &q_sep, &m_sep, 0, 0, 0, (batch * dim) as u32, 0)
                .unwrap();
            vk.cmd_quant_act(&xb_buf, &q_fus, &m_fus, 0, 0, 0, (batch * dim) as u32, had_log2)
                .unwrap();
            vk.submit_and_wait().unwrap();

            let qs = unsafe { std::slice::from_raw_parts(q_sep.mapped as *const i8, batch * dim) };
            let qf = unsafe { std::slice::from_raw_parts(q_fus.mapped as *const i8, batch * dim) };
            let ms = unsafe { std::slice::from_raw_parts(m_sep.mapped as *const f32, batch * (dim / 32) * 2) };
            let mf = unsafe { std::slice::from_raw_parts(m_fus.mapped as *const f32, batch * (dim / 32) * 2) };

            for i in 0..(batch * dim) {
                if qs[i] != qf[i] {
                    total_fused_q_mismatches += 1;
                }
            }
            for i in 0..(batch * (dim / 32) * 2) {
                worst_meta = worst_meta.max((ms[i] - mf[i]).abs());
            }

            vk.free_buffer(xb_buf);
            vk.free_buffer(rot_buf);
            vk.free_buffer(q_sep);
            vk.free_buffer(m_sep);
            vk.free_buffer(q_fus);
            vk.free_buffer(m_fus);
            vk.free_buffer(x_buf);
            vk.free_buffer(y_buf);
        }
    }
    assert_eq!(
        total_fused_q_mismatches, 0,
        "vk_quant_act_had q_out diverged from vk_fwht + vk_quant_act ({total_fused_q_mismatches} mismatches)"
    );
    assert!(worst_meta < 1e-5, "vk_quant_act_had meta max_err={worst_meta}");
    eprintln!(
        "Vulkan FWHT & fused quant PASS (B=64,128; 7 dims): fwht={worst_fwht:.2e}, involution={worst_inv:.2e}, dot_rel={worst_dot_rel:.2e}, fused_q_mismatches={total_fused_q_mismatches}, meta_diff={worst_meta:.2e}"
    );
}

#[test]
fn vulkan_q2g32_q2g64_gemv_glu_and_dp4a_gemm_accuracy() {
    let vk = match VkContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping Vulkan Q2_G32/Q2_G64 test (no ICD): {e}");
            return;
        }
    };
    eprintln!(
        "Testing Vulkan Q2_G32 & Q2_G64 on: {} (UMA={}, DP4A={}, Q2G32_TILED={}, Q2G64_TILED={})",
        vk.device_name,
        vk.is_uma,
        vk.has_dp4a,
        vk.p_q2g32_gemm_dp4a_tiled.is_some(),
        vk.p_q2g64_gemm_dp4a_tiled.is_some(),
    );

    let pool = aegon_cpu::pool::CpuPool::new(4);
    let shapes: &[(usize, usize)] = &[(67, 1536), (64, 2048), (73, 2560)];
    let batches: &[usize] = &[1, 3, 4, 8, 32, 37];

    for &is_g64 in &[false, true] {
        let label = if is_g64 { "Q2_G64" } else { "Q2_G32" };
        let mut worst_gemv = 0.0f32;
        let mut worst_ple = 0.0f32;
        let mut worst_glu_silu = 0.0f32;
        let mut worst_glu_gelu = 0.0f32;
        let mut worst_gemm_cpu = 0.0f32;
        let mut worst_gemm_exact = 0.0f32;

        for &had_log2 in &[0u32, 6u32, 7u32] {
            for &(rows, cols) in shapes {
                let n_q8 = cols / 32;
                let sc_off = if is_g64 {
                    aegon_core::quant::q2_g64_scales_offset(rows, cols)
                } else {
                    aegon_core::quant::q2_g32_scales_offset(rows, cols)
                };
                let mat_bytes_len = if is_g64 {
                    aegon_core::quant::q2_g64_total_bytes(rows, cols)
                } else {
                    aegon_core::quant::q2_g32_total_bytes(rows, cols)
                };

                let mut wg_f32 = vec![0.0f32; rows * cols];
                let mut wu_f32 = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        let idx = r * cols + c;
                        wg_f32[idx] = ((((idx * 37 + 11) % 251) as f32 - 125.0) * 0.004)
                            + (((r * 13 + c * 7) % 97) as f32 - 48.0) * 0.002;
                        wu_f32[idx] = ((((idx * 29 + 19) % 241) as f32 - 120.0) * 0.004)
                            - (((r * 17 + c * 11) % 89) as f32 - 44.0) * 0.002;
                    }
                }
                if had_log2 > 0 {
                    aegon_core::quant::hadamard_rotate_rows(&mut wg_f32, rows, cols, had_log2);
                    aegon_core::quant::hadamard_rotate_rows(&mut wu_f32, rows, cols, had_log2);
                }

                let wg_q2 = if is_g64 {
                    aegon_core::quant::quantize_matrix_q2_g64(&wg_f32, rows, cols)
                } else {
                    aegon_core::quant::quantize_matrix_q2_g32(&wg_f32, rows, cols)
                };
                let wu_q2 = if is_g64 {
                    aegon_core::quant::quantize_matrix_q2_g64(&wu_f32, rows, cols)
                } else {
                    aegon_core::quant::quantize_matrix_q2_g32(&wu_f32, rows, cols)
                };
                assert_eq!(wg_q2.len(), mat_bytes_len);

                let u_byte_off = aegon_core::format::align_up(
                    mat_bytes_len as u64,
                    aegon_core::format::DATA_ALIGN,
                ) as usize;
                let mut slab_bytes = vec![0u8; u_byte_off + mat_bytes_len];
                slab_bytes[..mat_bytes_len].copy_from_slice(&wg_q2);
                slab_bytes[u_byte_off..u_byte_off + mat_bytes_len].copy_from_slice(&wu_q2);

                let kind = if is_g64 { MatKind::Q2G64 } else { MatKind::Q2G32 };
                let mat_g = MatSlice {
                    qs_word_off: 0,
                    hi1_word_off: 0,
                    sc_word_off: (sc_off / 4) as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    kind,
                    had_log2,
                };
                let mat_u = MatSlice {
                    qs_word_off: (u_byte_off / 4) as u32,
                    hi1_word_off: 0,
                    sc_word_off: ((u_byte_off + sc_off) / 4) as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    kind,
                    had_log2,
                };

                // Dequantized rotated weights for exact FP32 reference
                let mut wg_deq = vec![0.0f32; rows * cols];
                let mut wu_deq = vec![0.0f32; rows * cols];
                let sc_row_bytes = if is_g64 { (cols / 64) * 2 } else { (cols / 32) * 2 };
                for r in 0..rows {
                    if is_g64 {
                        aegon_core::quant::dequantize_row_q2_g64(
                            &wg_q2[r * (cols / 4)..(r + 1) * (cols / 4)],
                            &wg_q2[sc_off + r * sc_row_bytes..sc_off + (r + 1) * sc_row_bytes],
                            &mut wg_deq[r * cols..(r + 1) * cols],
                        );
                        aegon_core::quant::dequantize_row_q2_g64(
                            &wu_q2[r * (cols / 4)..(r + 1) * (cols / 4)],
                            &wu_q2[sc_off + r * sc_row_bytes..sc_off + (r + 1) * sc_row_bytes],
                            &mut wu_deq[r * cols..(r + 1) * cols],
                        );
                    } else {
                        aegon_core::quant::dequantize_row_q2_g32(
                            &wg_q2[r * (cols / 4)..(r + 1) * (cols / 4)],
                            &wg_q2[sc_off + r * sc_row_bytes..sc_off + (r + 1) * sc_row_bytes],
                            &mut wg_deq[r * cols..(r + 1) * cols],
                        );
                        aegon_core::quant::dequantize_row_q2_g32(
                            &wu_q2[r * (cols / 4)..(r + 1) * (cols / 4)],
                            &wu_q2[sc_off + r * sc_row_bytes..sc_off + (r + 1) * sc_row_bytes],
                            &mut wu_deq[r * cols..(r + 1) * cols],
                        );
                    }
                }

                let max_batch = *batches.iter().max().unwrap();
                let mut x_host = vec![0.0f32; max_batch * cols];
                let mut x_rot_host = vec![0.0f32; max_batch * cols];
                for t in 0..max_batch {
                    for c in 0..cols {
                        let tf = t as f32;
                        let cf = c as f32;
                        x_host[t * cols + c] = ((tf * 0.371 + cf * 0.193).cos()
                            + 0.35 * (tf * 0.613 - cf * 0.117).sin())
                            * 0.85;
                    }
                    x_rot_host[t * cols..(t + 1) * cols]
                        .copy_from_slice(&x_host[t * cols..(t + 1) * cols]);
                    if had_log2 > 0 {
                        aegon_core::quant::fwht_inplace(
                            &mut x_rot_host[t * cols..(t + 1) * cols],
                            had_log2,
                        );
                    }
                }
                let mut ple_host = vec![0.0f32; rows];
                for r in 0..rows {
                    ple_host[r] = (((r * 19 + 7) % 103) as f32 - 51.0) * 0.025;
                }

                let w_buf = vk.upload_device_buffer(&slab_bytes).unwrap();
                let act_elems = max_batch * cols * 2; // [x_unrot | x_rot]
                let act_buf = vk.alloc_buffer(act_elems * 4, true).unwrap();
                unsafe {
                    ptr::copy_nonoverlapping(
                        x_host.as_ptr() as *const u8,
                        act_buf.mapped,
                        max_batch * cols * 4,
                    );
                }
                let rot_off = (max_batch * cols) as u32;
                let y_stride_pad = rows + 5;
                let y_buf = vk
                    .alloc_buffer((max_batch * y_stride_pad + rows).max(rows * 2) * 4, true)
                    .unwrap();
                let q_buf = vk.alloc_buffer(max_batch * n_q8 * 32, true).unwrap();
                let m_buf = vk.alloc_buffer(max_batch * n_q8 * 8, true).unwrap();

                // 1. Plain GEMV (alpha = 0.75 & 1.0) with online GPU FWHT when had_log2 > 0
                let alpha = 0.75f32;
                vk.begin_batch().unwrap();
                let x_off = if had_log2 > 0 {
                    vk.cmd_fwht(&act_buf, &act_buf, 0, rot_off, cols as u32, had_log2)
                        .unwrap();
                    vk.barrier();
                    rot_off
                } else {
                    0
                };
                vk.dispatch_mat_gemv(&w_buf, &mat_g, None, &act_buf, &y_buf, x_off / 4, 0, alpha, 0)
                    .unwrap();
                vk.dispatch_mat_gemv(&w_buf, &mat_u, None, &act_buf, &y_buf, x_off / 4, rows as u32, 1.0, 0)
                    .unwrap();
                vk.submit_and_wait().unwrap();

                let y_gemv = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows * 2) };
                let mut shape_gemv_err = 0.0f32;
                for r in 0..rows {
                    let ref_g: f32 = (0..cols)
                        .map(|c| wg_deq[r * cols + c] * x_rot_host[c])
                        .sum::<f32>()
                        * alpha;
                    let ref_u: f32 = (0..cols)
                        .map(|c| wu_deq[r * cols + c] * x_rot_host[c])
                        .sum();
                    shape_gemv_err = shape_gemv_err
                        .max((y_gemv[r] - ref_g).abs())
                        .max((y_gemv[rows + r] - ref_u).abs());
                }
                worst_gemv = worst_gemv.max(shape_gemv_err);
                assert!(
                    shape_gemv_err < 5e-4,
                    "{label} GEMV (had={had_log2}, {rows}x{cols}) max_err={shape_gemv_err}"
                );

                // 2. GEMV + PLE gelu_tanh epilogue (add_to_y > 0)
                unsafe {
                    ptr::copy_nonoverlapping(
                        ple_host.as_ptr() as *const u8,
                        y_buf.mapped.add(rows * 4),
                        rows * 4,
                    );
                }
                vk.begin_batch().unwrap();
                vk.dispatch_mat_gemv(
                    &w_buf,
                    &mat_g,
                    None,
                    &act_buf,
                    &y_buf,
                    x_off / 4,
                    0,
                    1.0,
                    rows as u32,
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let y_ple = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
                let mut shape_ple_err = 0.0f32;
                for r in 0..rows {
                    let v: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_rot_host[c]).sum();
                    let inner = (0.79788456f32 * (v + 0.044715f32 * v * v * v)).clamp(-10.0, 10.0);
                    let ref_v = (0.5f32 * v * (1.0 + inner.tanh())) * ple_host[r];
                    shape_ple_err = shape_ple_err.max((y_ple[r] - ref_v).abs());
                }
                worst_ple = worst_ple.max(shape_ple_err);
                assert!(
                    shape_ple_err < 5e-4,
                    "{label} GEMV+PLE (had={had_log2}, {rows}x{cols}) max_err={shape_ple_err}"
                );

                // 3. Fused GEMV+GLU (mode = 0 SiLU & mode = 1 GeLU_tanh)
                for mode in [0u32, 1u32] {
                    vk.begin_batch().unwrap();
                    vk.dispatch_mat_gemv_glu(
                        &w_buf,
                        &mat_g,
                        &mat_u,
                        &act_buf,
                        &y_buf,
                        x_off / 4,
                        0,
                        rows as u32,
                        mode,
                    )
                    .unwrap();
                    vk.submit_and_wait().unwrap();
                    let y_glu = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
                    let mut shape_glu_err = 0.0f32;
                    for r in 0..rows {
                        let g: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_rot_host[c]).sum();
                        let u: f32 = (0..cols).map(|c| wu_deq[r * cols + c] * x_rot_host[c]).sum();
                        let ref_v = if mode == 0 {
                            (g / (1.0 + (-g.clamp(-20.0, 20.0)).exp())) * u
                        } else {
                            let c = (0.7978845608f32 * (g + 0.044715f32 * g * g * g)).clamp(-10.0, 10.0);
                            (0.5f32 * g * (1.0 + c.tanh())) * u
                        };
                        shape_glu_err = shape_glu_err.max((y_glu[r] - ref_v).abs());
                    }
                    if mode == 0 {
                        worst_glu_silu = worst_glu_silu.max(shape_glu_err);
                    } else {
                        worst_glu_gelu = worst_glu_gelu.max(shape_glu_err);
                    }
                    assert!(
                        shape_glu_err < 5e-4,
                        "{label} GLU (had={had_log2}, mode={mode}, {rows}x{cols}) max_err={shape_glu_err}"
                    );
                }

                // 4. Batched DP4A GEMM (prepare_batch_input fuses FWHT + Q8_G32 quant!) vs CPU kernels
                let mut xq = vec![0i8; cols];
                let mut xsc = vec![0.0f32; n_q8];
                let mut xsum = vec![0i32; n_q8];
                let mut cpu_ref = vec![0.0f32; rows];
                for &batch in batches {
                    let stride = if batch == 37 { y_stride_pad } else { rows };
                    vk.begin_batch().unwrap();
                    let gx = vk
                        .prepare_batch_input(
                            &act_buf,
                            &q_buf,
                            &m_buf,
                            0,
                            rot_off,
                            cols as u32,
                            batch as u32,
                            had_log2,
                            &[&mat_u],
                        )
                        .unwrap();
                    vk.dispatch_mat_gemm(
                        &w_buf,
                        &mat_u,
                        None,
                        &act_buf,
                        &q_buf,
                        &m_buf,
                        &y_buf,
                        gx,
                        0,
                        batch as u32,
                        stride as u32,
                    )
                    .unwrap();
                    vk.submit_and_wait().unwrap();

                    let y_got = unsafe {
                        std::slice::from_raw_parts(y_buf.mapped as *const f32, batch * stride)
                    };
                    let q_gpu = unsafe {
                        std::slice::from_raw_parts(q_buf.mapped as *const i8, batch * cols)
                    };
                    let m_gpu = unsafe {
                        std::slice::from_raw_parts(m_buf.mapped as *const f32, batch * n_q8 * 2)
                    };
                    let mut batch_err_cpu = 0.0f32;
                    let mut batch_err_exact = 0.0f32;
                    for t in 0..batch {
                        aegon_core::quant::quantize_act_q8_g32(
                            &x_rot_host[t * cols..(t + 1) * cols],
                            &mut xq,
                            &mut xsc,
                            &mut xsum,
                        );
                        if is_g64 {
                            aegon_cpu::kernels::q2_g64_gemv_pool(
                                &pool, &wu_q2, rows, cols, &xq, &xsc, &xsum, &mut cpu_ref,
                            );
                        } else {
                            aegon_cpu::kernels::q2_g32_gemv_pool(
                                &pool, &wu_q2, rows, cols, &xq, &xsc, &xsum, &mut cpu_ref,
                            );
                        }
                        for r in 0..rows {
                            batch_err_cpu = batch_err_cpu.max((y_got[t * stride + r] - cpu_ref[r]).abs());
                        }

                        if mat_u.needs_dp4a_quant(&vk, batch as u32) {
                            let mut xq_gpu = vec![0i8; cols];
                            let mut xsc_gpu = vec![0.0f32; n_q8];
                            let mut xsum_gpu = vec![0i32; n_q8];
                            for g in 0..n_q8 {
                                xsc_gpu[g] = m_gpu[(t * n_q8 + g) * 2];
                                let mut s = 0i32;
                                for j in 0..32 {
                                    let v = q_gpu[t * cols + g * 32 + j];
                                    xq_gpu[g * 32 + j] = v;
                                    s += v as i32;
                                }
                                xsum_gpu[g] = s;
                            }
                            if is_g64 {
                                aegon_cpu::kernels::q2_g64_gemv_pool(
                                    &pool, &wu_q2, rows, cols, &xq_gpu, &xsc_gpu, &xsum_gpu, &mut cpu_ref,
                                );
                            } else {
                                aegon_cpu::kernels::q2_g32_gemv_pool(
                                    &pool, &wu_q2, rows, cols, &xq_gpu, &xsc_gpu, &xsum_gpu, &mut cpu_ref,
                                );
                            }
                            for r in 0..rows {
                                batch_err_exact =
                                    batch_err_exact.max((y_got[t * stride + r] - cpu_ref[r]).abs());
                            }
                        }
                    }
                    worst_gemm_cpu = worst_gemm_cpu.max(batch_err_cpu);
                    worst_gemm_exact = worst_gemm_exact.max(batch_err_exact);
                    assert!(
                        batch_err_exact < 5e-4,
                        "{label} DP4A GEMM exact (had={had_log2}, {rows}x{cols}, b={batch}) max_err={batch_err_exact}"
                    );
                    assert!(
                        batch_err_cpu < 5e-3,
                        "{label} DP4A GEMM vs CPU Q8 (had={had_log2}, {rows}x{cols}, b={batch}) max_err={batch_err_cpu}"
                    );
                }

                vk.free_buffer(w_buf);
                vk.free_buffer(act_buf);
                vk.free_buffer(y_buf);
                vk.free_buffer(q_buf);
                vk.free_buffer(m_buf);
            }
        }

        eprintln!(
            "Vulkan {label} accuracy PASS (had=0,6,7): gemv={worst_gemv:.2e}, ple={worst_ple:.2e}, glu_silu={worst_glu_silu:.2e}, glu_gelu={worst_glu_gelu:.2e}, dp4a_vs_cpu_q8={worst_gemm_cpu:.2e}, dp4a_vs_gpu_q8={worst_gemm_exact:.2e}"
        );
    }
}

#[test]
fn vk_kv_vhf_export_import_bit_exact_random_and_edges() {
    use aegon_core::handoff::{
        f16_head_major_to_q8g32, f32_to_f16_fast, pack_f16_to_vhf_bytes,
        q8g32_to_f16_head_major,
    };

    let vk = match VkContext::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[skip] no Vulkan device: {e}");
            return;
        }
    };
    assert!(vk.has_kv_vhf_pipelines(), "kv_vhf pipelines should compile on Vulkan 1.1+");
    assert!(vk.max_storage_buffer_range >= 128 * 1024 * 1024);
    assert!(vk.max_push_constants_size >= 128);
    assert!(vk.min_storage_buffer_offset_alignment.is_power_of_two());
    assert!(vk.non_coherent_atom_size.is_power_of_two());

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn next_f16_finite(&mut self) -> u16 {
            let raw = (self.next_u32() & 0xFFFF) as u16;
            if (raw & 0x7C00) == 0x7C00 {
                raw & !0x0400 // turn Inf/NaN into finite
            } else {
                raw
            }
        }
    }
    let mut rng = Rng(0xA360_1234_5678_9ABC);

    // --- 1. Exhaustive edge-value groups for BOTH Import (Vhf -> Q8_G32) and Export (Q8_G32 -> Vhf) ---
    let n_kv = 2usize;
    let hd = 256usize;
    let cap = 32usize;
    let pos = 19usize; // partial lane/WG blocks
    let kv_dim = n_kv * hd;
    let q8_words = cap * (kv_dim / 4);
    let sc_words = cap * (kv_dim / 64);

    let mut lin_f16 = vec![0u16; n_kv * cap * hd];
    // Fill random finite FP16 across all live slots first.
    for v in &mut lin_f16 {
        *v = rng.next_f16_finite();
    }

    // Inject targeted edge-case 32-element groups into head 0, slots 0..16:
    let set_group = |buf: &mut [u16], h: usize, slot: usize, grp: usize, vals: &[u16; 32]| {
        let o = (h * cap + slot) * hd + grp * 32;
        buf[o..o + 32].copy_from_slice(vals);
    };
    // Group 0: all +0.0
    set_group(&mut lin_f16, 0, 0, 0, &[0x0000; 32]);
    // Group 1: all -0.0
    set_group(&mut lin_f16, 0, 0, 1, &[0x8000; 32]);
    // Group 2: mixed +0.0 / -0.0
    let mut g_z = [0u16; 32];
    for i in 0..32 {
        g_z[i] = if i & 1 == 0 { 0x0000 } else { 0x8000 };
    }
    set_group(&mut lin_f16, 0, 0, 2, &g_z);
    // Group 3: all tiny positive subnormals (0x0001..0x0020) -> subnormal amax!
    let mut g_den = [0u16; 32];
    for i in 0..32 {
        g_den[i] = (i as u16) + 1;
    }
    set_group(&mut lin_f16, 0, 0, 3, &g_den);
    // Group 4: mixed +/- subnormals up to 0x03FF / 0x83FF
    let mut g_den2 = [0u16; 32];
    for i in 0..32 {
        let mag = if i == 31 { 0x03FF } else { ((i * 31 + 1) as u16) & 0x03FF };
        g_den2[i] = mag | if i & 1 == 1 { 0x8000 } else { 0 };
    }
    set_group(&mut lin_f16, 0, 0, 4, &g_den2);
    // Group 5: +-max (65504.0 = 0x7BFF, -65504.0 = 0xFBFF) + subnormals + zeros
    let mut g_max = [0u16; 32];
    for i in 0..32 {
        g_max[i] = match i % 5 {
            0 => 0x7BFF,
            1 => 0xFBFF,
            2 => 0x0001,
            3 => 0x8001,
            _ => 0x0000,
        };
    }
    set_group(&mut lin_f16, 0, 0, 5, &g_max);
    // Group 6: all-equal groups (positive normal, negative normal, subnormal, max)
    set_group(&mut lin_f16, 0, 0, 6, &[f32_to_f16_fast(1.375); 32]);
    set_group(&mut lin_f16, 0, 0, 7, &[f32_to_f16_fast(-0.3); 32]);
    set_group(&mut lin_f16, 0, 1, 0, &[0x0001; 32]);
    set_group(&mut lin_f16, 0, 1, 1, &[0xFBFF; 32]);
    // Group: all NaN (qNaN, sNaN, -NaN)
    let mut g_nan = [0x7E00u16; 32];
    for i in 0..32 {
        g_nan[i] = match i % 3 {
            0 => 0x7E00,
            1 => 0x7C01,
            _ => 0xFE01,
        };
    }
    set_group(&mut lin_f16, 0, 1, 2, &g_nan);
    // Group: mixed NaN + finite values (NaN must be ignored in amax and quantized to 0!)
    let mut g_nan_mix = [f32_to_f16_fast(2.5); 32];
    g_nan_mix[0] = 0x7E00;
    g_nan_mix[7] = 0xFE01;
    g_nan_mix[15] = f32_to_f16_fast(-4.0);
    g_nan_mix[31] = 0x7C01;
    set_group(&mut lin_f16, 0, 1, 3, &g_nan_mix);
    // Group: +-Inf mixed with finite (amax=+Inf -> inv=0 -> all codes 0, sc=0x7C00)
    let mut g_inf = [f32_to_f16_fast(1.0); 32];
    g_inf[3] = 0x7C00;
    g_inf[9] = 0xFC00;
    set_group(&mut lin_f16, 0, 1, 4, &g_inf);
    // Groups: exact halfway ties (k + 0.5) / 127 * amax across even/odd k, +/-!
    // With amax = 127.0 (exact in FP16 = 0x57F0!), value (k + 0.5) is exact in FP16 for k <= 126!
    let mut g_ties_pos = [0u16; 32];
    let mut g_ties_neg = [0u16; 32];
    g_ties_pos[0] = f32_to_f16_fast(127.0);
    g_ties_neg[0] = f32_to_f16_fast(-127.0);
    for i in 1..32 {
        g_ties_pos[i] = f32_to_f16_fast((i as f32) - 0.5); // 0.5, 1.5, 2.5, ..., 30.5
        g_ties_neg[i] = f32_to_f16_fast(-((i as f32) - 0.5)); // -0.5, -1.5, ..., -30.5
    }
    set_group(&mut lin_f16, 0, 1, 5, &g_ties_pos);
    set_group(&mut lin_f16, 0, 1, 6, &g_ties_neg);
    // Non-power-of-two amax values (e.g. 3.0, 7.0, 0.3, 65504.0) to stress exact_f16_inv
    let mut g_npt = [0u16; 32];
    g_npt[0] = f32_to_f16_fast(3.0);
    for i in 1..32 {
        g_npt[i] = f32_to_f16_fast(((i as f32) - 16.0) * (3.0 / 16.0));
    }
    set_group(&mut lin_f16, 0, 1, 7, &g_npt);

    // Pack into HVX Vhf bytes
    let mut vhf_in = vec![0u8; n_kv * cap * hd * 2];
    pack_f16_to_vhf_bytes(&lin_f16, &mut vhf_in);

    // CPU reference Import: Vhf (lin_f16) -> Q8_G32
    let mut ref_q8 = vec![0u32; q8_words];
    let mut ref_sc = vec![0u32; sc_words];
    f16_head_major_to_q8g32(&lin_f16, n_kv, hd, cap, false, cap, false, 0..pos, &mut ref_q8, &mut ref_sc);

    // GPU Import with non-zero aligned SSBO offsets!
    let align = (vk.min_storage_buffer_offset_alignment as usize).max(128);
    let in_off = align;
    let kv_off = align;
    let in_host = vk.alloc_host_cached_buffer(in_off + vhf_in.len()).unwrap();
    let kv_host = vk.alloc_host_cached_buffer(kv_off + (q8_words + sc_words) * 4).unwrap();
    unsafe {
        ptr::write_bytes(kv_host.buf.mapped, 0xCC, kv_off + (q8_words + sc_words) * 4);
        ptr::copy_nonoverlapping(vhf_in.as_ptr(), in_host.buf.mapped.add(in_off), vhf_in.len());
    }
    vk.flush_host_buf(&in_host, in_off, vhf_in.len()).unwrap();

    vk.begin_batch().unwrap();
    vk.cmd_kv_import_vhf(
        &in_host.buf,
        in_off as u64,
        vhf_in.len() as u64,
        &kv_host.buf,
        kv_off as u64,
        ((q8_words + sc_words) * 4) as u64,
        &KvImportVhfPush {
            in_off: 0,
            q8_off: 0,
            sc_off: q8_words as u32,
            n_kv: n_kv as u32,
            hd: hd as u32,
            src_cap: cap as u32,
            src_sliding: 0,
            src_head_stride: cap as u32,
            dst_cap: cap as u32,
            dst_sliding: 0,
            pos_start: 0,
            pos_count: pos as u32,
        },
    )
    .unwrap();
    vk.submit_and_wait().unwrap();
    vk.invalidate_host_buf(&kv_host, kv_off, (q8_words + sc_words) * 4).unwrap();

    let gpu_kv = unsafe {
        std::slice::from_raw_parts(kv_host.buf.mapped.add(kv_off) as *const u32, q8_words + sc_words)
    };
    let gpu_q8 = &gpu_kv[..q8_words];
    let gpu_sc = &gpu_kv[q8_words..];

    let live_q8_words = pos * (kv_dim / 4);
    let live_sc_words = pos * (kv_dim / 64);
    for i in 0..live_sc_words {
        assert_eq!(
            gpu_sc[i], ref_sc[i],
            "GPU import sc word mismatch at {i}: gpu=0x{:08x} ref=0x{:08x}",
            gpu_sc[i], ref_sc[i]
        );
    }
    for i in 0..live_q8_words {
        assert_eq!(
            gpu_q8[i], ref_q8[i],
            "GPU import q8 word mismatch at {i}: gpu=0x{:08x} ref=0x{:08x}",
            gpu_q8[i], ref_q8[i]
        );
    }

    // --- 2. Export (Q8_G32 -> Vhf) with edge q8=-128, subnormal/zero/max scales + SWA wrap & odd hd ---
    // Test multiple shapes: hd=64 (1 block), hd=192 (3 blocks), hd=256 (4 blocks), hd=512 (8 blocks)
    // and multiple ring/linear & cap mismatch scenarios!
    let cases: &[(usize, usize, usize, bool, usize, bool, usize)] = &[
        // (n_kv, hd, src_cap, src_sliding, dst_cap, dst_sliding, pos)
        (1, 64, 32, false, 32, false, 1),
        (2, 64, 32, false, 32, false, 7),
        (1, 192, 64, false, 64, false, 63),
        (2, 256, 640, true, 544, true, 37),    // SWA before wrap
        (2, 256, 640, true, 544, true, 544),   // SWA exact dst_cap
        (2, 256, 640, true, 544, true, 545),   // SWA +1 wrap
        (2, 256, 640, true, 544, true, 700),   // SWA wrapped beyond src_cap
        (2, 256, 640, true, 544, true, 1283),  // SWA multi-wrap
        (2, 256, 544, true, 640, true, 700),   // Hex -> Vk SWA wrap (src_cap < dst_cap)
        (2, 512, 16, true, 16, true, 37),      // small cap multi-wrap, hd=512
        (4, 256, 130, false, 130, false, 129), // Qwen3.5-4B n_kv=4 partial block
    ];

    for &(cn_kv, chd, src_cap, src_sl, dst_cap, dst_sl, cpos) in cases {
        let ckv_dim = cn_kv * chd;
        let cq8_w = src_cap * (ckv_dim / 4);
        let csc_w = src_cap * (ckv_dim / 64);
        let mut src_q8 = vec![0u32; cq8_w];
        let mut src_sc = vec![0u32; csc_w];
        for w in &mut src_q8 {
            *w = rng.next_u32();
        }
        // Inject -128 (0x80) bytes and zero bytes into slot 0 to verify clamp(-127)
        src_q8[0] = 0x80_81_7F_00;
        for w in &mut src_sc {
            let lo = rng.next_f16_finite() & 0x7FFF;
            let hi = rng.next_f16_finite() & 0x7FFF;
            *w = (lo as u32) | ((hi as u32) << 16);
        }
        // Edge scales: zero (0x0000), smallest subnormal (0x0001), largest subnormal (0x03FF), max finite (0x7BFF)
        src_sc[0] = 0x0001_0000;
        if src_sc.len() > 1 {
            src_sc[1] = 0x7BFF_03FF;
        }

        let src_start = if src_sl { cpos.saturating_sub(src_cap) } else { 0 };
        let dst_start = if dst_sl { cpos.saturating_sub(dst_cap) } else { 0 };
        let live_start = src_start.max(dst_start);
        let live_range = live_start..cpos;
        let dst_stride = if dst_sl { cpos.min(dst_cap) } else { cpos };

        // CPU reference Export: Q8_G32 -> canonical f16 -> Vhf bytes
        let mut ref_f16 = vec![0u16; cn_kv * dst_cap * chd];
        q8g32_to_f16_head_major(
            &src_q8, &src_sc, cn_kv, chd, src_cap, src_sl, dst_cap, dst_sl, live_range.clone(),
            &mut ref_f16,
        );
        let mut ref_vhf = vec![0u8; cn_kv * dst_stride * chd * 2];
        for h in 0..cn_kv {
            for p in live_range.clone() {
                let ds = if dst_sl { p % dst_cap } else { p };
                let fo = (h * dst_cap + ds) * chd;
                let vo = (h * dst_stride + ds) * chd * 2;
                pack_f16_to_vhf_bytes(&ref_f16[fo..fo + chd], &mut ref_vhf[vo..vo + chd * 2]);
            }
        }

        // GPU Export
        let kv_b = vk.alloc_host_cached_buffer((cq8_w + csc_w) * 4).unwrap();
        let out_b = vk.alloc_host_cached_buffer(ref_vhf.len()).unwrap();
        unsafe {
            ptr::copy_nonoverlapping(src_q8.as_ptr() as *const u8, kv_b.buf.mapped, cq8_w * 4);
            ptr::copy_nonoverlapping(src_sc.as_ptr() as *const u8, kv_b.buf.mapped.add(cq8_w * 4), csc_w * 4);
            ptr::write_bytes(out_b.buf.mapped, 0xA5, ref_vhf.len());
        }
        vk.flush_host_buf(&kv_b, 0, (cq8_w + csc_w) * 4).unwrap();

        vk.begin_batch().unwrap();
        vk.cmd_kv_export_vhf(
            &kv_b.buf,
            0,
            ((cq8_w + csc_w) * 4) as u64,
            &out_b.buf,
            0,
            ref_vhf.len() as u64,
            &KvExportVhfPush {
                q8_off: 0,
                sc_off: cq8_w as u32,
                out_off: 0,
                n_kv: cn_kv as u32,
                hd: chd as u32,
                src_cap: src_cap as u32,
                src_sliding: u32::from(src_sl),
                dst_cap: dst_cap as u32,
                dst_sliding: u32::from(dst_sl),
                dst_head_stride: dst_stride as u32,
                pos_start: live_start as u32,
                pos_count: live_range.len() as u32,
            },
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        vk.invalidate_host_buf(&out_b, 0, ref_vhf.len()).unwrap();

        let gpu_vhf = unsafe { std::slice::from_raw_parts(out_b.buf.mapped, ref_vhf.len()) };
        for h in 0..cn_kv {
            for p in live_range.clone() {
                let ds = if dst_sl { p % dst_cap } else { p };
                let vo = (h * dst_stride + ds) * chd * 2;
                assert_eq!(
                    &gpu_vhf[vo..vo + chd * 2],
                    &ref_vhf[vo..vo + chd * 2],
                    "GPU export Vhf bit mismatch: n_kv={cn_kv} hd={chd} ({src_cap},{src_sl})->({dst_cap},{dst_sl}) pos={cpos} h={h} p={p}"
                );
            }
        }

        // Also roundtrip that exact GPU-exported Vhf through GPU Import into a fresh Q8_G32 buffer
        // and verify bit-for-bit equality against CPU f16_head_major_to_q8g32!
        let dq8_w = dst_cap * (ckv_dim / 4);
        let dsc_w = dst_cap * (ckv_dim / 64);
        let mut ref_imp_q8 = vec![0u32; dq8_w];
        let mut ref_imp_sc = vec![0u32; dsc_w];
        f16_head_major_to_q8g32(
            &ref_f16, cn_kv, chd, dst_cap, dst_sl, dst_cap, dst_sl, live_range.clone(),
            &mut ref_imp_q8, &mut ref_imp_sc,
        );

        let imp_kv_b = vk.alloc_host_cached_buffer((dq8_w + dsc_w) * 4).unwrap();
        unsafe { ptr::write_bytes(imp_kv_b.buf.mapped, 0x55, (dq8_w + dsc_w) * 4); }
        vk.flush_host_buf(&out_b, 0, ref_vhf.len()).unwrap();
        vk.begin_batch().unwrap();
        vk.cmd_kv_import_vhf(
            &out_b.buf,
            0,
            ref_vhf.len() as u64,
            &imp_kv_b.buf,
            0,
            ((dq8_w + dsc_w) * 4) as u64,
            &KvImportVhfPush {
                in_off: 0,
                q8_off: 0,
                sc_off: dq8_w as u32,
                n_kv: cn_kv as u32,
                hd: chd as u32,
                src_cap: dst_cap as u32,
                src_sliding: u32::from(dst_sl),
                src_head_stride: dst_stride as u32,
                dst_cap: dst_cap as u32,
                dst_sliding: u32::from(dst_sl),
                pos_start: live_start as u32,
                pos_count: live_range.len() as u32,
            },
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        vk.invalidate_host_buf(&imp_kv_b, 0, (dq8_w + dsc_w) * 4).unwrap();

        let got_imp = unsafe {
            std::slice::from_raw_parts(imp_kv_b.buf.mapped as *const u32, dq8_w + dsc_w)
        };
        let q8_row_w = ckv_dim / 4;
        let sc_row_w = ckv_dim / 64;
        for p in live_range.clone() {
            let ds = if dst_sl { p % dst_cap } else { p };
            assert_eq!(
                &got_imp[dq8_w + ds * sc_row_w..dq8_w + (ds + 1) * sc_row_w],
                &ref_imp_sc[ds * sc_row_w..(ds + 1) * sc_row_w],
                "GPU roundtrip import sc mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
            );
            assert_eq!(
                &got_imp[ds * q8_row_w..(ds + 1) * q8_row_w],
                &ref_imp_q8[ds * q8_row_w..(ds + 1) * q8_row_w],
                "GPU roundtrip import q8 mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
            );
        }

        vk.free_host_buffer(kv_b);
        vk.free_host_buffer(out_b);
        vk.free_host_buffer(imp_kv_b);
    }

    let (cached, coherent) = (in_host.is_cached, in_host.is_coherent);
    vk.free_host_buffer(in_host);
    vk.free_host_buffer(kv_host);
    eprintln!(
        "Vulkan KV Vhf export/import bit-exact PASS (host_cached={cached}, host_coherent={coherent}, all edge groups + {} shape/wrap cases)",
        cases.len()
    );
}

#[test]
fn vk_kv_q8_export_import_bit_exact_random_and_edges() {
    use aegon_core::handoff::{
        kv_q8_scale_offset, kv_q8_tensor_bytes, q8g32_head_to_slot_major,
        q8g32_slot_to_head_major,
    };
    let vk = match VkContext::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[skip] vk_kv_q8_export_import_bit_exact_random_and_edges: {e}");
            return;
        }
    };
    assert!(vk.has_kv_q8_pipelines(), "vk_kv_export_q8 / vk_kv_import_q8 must compile on Vulkan 1.1");

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
    }
    let mut rng = Rng(0xA360_0832_C0DE_0001);

    let cases: &[(usize, usize, usize, bool, usize, bool, usize)] = &[
        // (n_kv, hd, src_cap, src_sliding, dst_cap, dst_sliding, pos)
        (1, 64, 32, false, 32, false, 1),
        (2, 64, 32, false, 32, false, 7),
        (1, 128, 48, false, 64, false, 48),
        (1, 192, 64, false, 64, false, 63),
        (2, 256, 640, true, 544, true, 37),    // SWA before wrap
        (2, 256, 640, true, 544, true, 544),   // SWA exact dst_cap
        (2, 256, 640, true, 544, true, 545),   // SWA +1 wrap
        (2, 256, 640, true, 544, true, 700),   // SWA wrapped beyond src_cap
        (2, 256, 640, true, 544, true, 1283),  // SWA multi-wrap
        (2, 256, 544, true, 640, true, 700),   // Hex -> Vk SWA wrap (src_cap < dst_cap)
        (2, 512, 16, true, 16, true, 37),      // small cap multi-wrap, hd=512
        (4, 256, 130, false, 130, false, 129), // Qwen3.5-4B n_kv=4 partial block
    ];

    let align = (vk.min_storage_buffer_offset_alignment as usize).max(128);
    for &(cn_kv, chd, src_cap, src_sl, dst_cap, dst_sl, cpos) in cases {
        let ckv_dim = cn_kv * chd;
        let cq8_w = src_cap * (ckv_dim / 4);
        let csc_w = src_cap * (ckv_dim / 64);
        let mut src_q8: Vec<u32> = (0..cq8_w).map(|_| rng.next_u32()).collect();
        let mut src_sc: Vec<u32> = (0..csc_w).map(|_| rng.next_u32()).collect();
        // Inject edge byte patterns (-128, -127, 127, 0) and edge scale bit patterns
        src_q8[0] = 0x80_81_7F_00;
        src_sc[0] = 0x7FFF_0000;

        let src_start = if src_sl { cpos.saturating_sub(src_cap) } else { 0 };
        let dst_start = if dst_sl { cpos.saturating_sub(dst_cap) } else { 0 };
        let live_start = src_start.max(dst_start);
        let live_range = live_start..cpos;
        let dst_stride = if dst_sl { cpos.min(dst_cap) } else { cpos };

        // CPU reference Export: slot-major -> head-major (with stride = dst_stride)
        let mut ref_q = vec![0u8; cn_kv * dst_stride * chd];
        let mut ref_sc = vec![0u16; cn_kv * dst_stride * (chd / 32)];
        // Note: q8g32_slot_to_head_major uses dst_cap as head stride; verify per-live-slot match!
        let mut ref_q_full = vec![0u8; cn_kv * dst_cap * chd];
        let mut ref_sc_full = vec![0u16; cn_kv * dst_cap * (chd / 32)];
        q8g32_slot_to_head_major(
            &src_q8,
            &src_sc,
            cn_kv,
            chd,
            src_cap,
            src_sl,
            dst_cap,
            dst_sl,
            live_range.clone(),
            &mut ref_q_full,
            &mut ref_sc_full,
        );
        for h in 0..cn_kv {
            for p in live_range.clone() {
                let ds = if dst_sl { p % dst_cap } else { p };
                let s_q = (h * dst_cap + ds) * chd;
                let d_q = (h * dst_stride + ds) * chd;
                ref_q[d_q..d_q + chd].copy_from_slice(&ref_q_full[s_q..s_q + chd]);
                let s_s = (h * dst_cap + ds) * (chd / 32);
                let d_s = (h * dst_stride + ds) * (chd / 32);
                ref_sc[d_s..d_s + chd / 32].copy_from_slice(&ref_sc_full[s_s..s_s + chd / 32]);
            }
        }

        let out_sc_off = kv_q8_scale_offset(cn_kv, dst_stride, chd);
        let out_bytes = kv_q8_tensor_bytes(cn_kv, dst_stride, chd);
        let kv_b = vk.alloc_host_cached_buffer(align + (cq8_w + csc_w) * 4).unwrap();
        let out_b = vk.alloc_host_cached_buffer(align + out_bytes).unwrap();
        unsafe {
            ptr::copy_nonoverlapping(src_q8.as_ptr() as *const u8, kv_b.buf.mapped.add(align), cq8_w * 4);
            ptr::copy_nonoverlapping(src_sc.as_ptr() as *const u8, kv_b.buf.mapped.add(align + cq8_w * 4), csc_w * 4);
            ptr::write_bytes(out_b.buf.mapped, 0xA5, align + out_bytes);
        }
        vk.flush_host_buf(&kv_b, align, (cq8_w + csc_w) * 4).unwrap();

        vk.begin_batch().unwrap();
        vk.cmd_kv_export_q8(
            &kv_b.buf,
            align as u64,
            ((cq8_w + csc_w) * 4) as u64,
            &out_b.buf,
            align as u64,
            out_bytes as u64,
            &KvExportQ8Push {
                q8_off: 0,
                sc_off: cq8_w as u32,
                out_q8_off: 0,
                out_sc_off: (out_sc_off / 4) as u32,
                n_kv: cn_kv as u32,
                hd: chd as u32,
                src_cap: src_cap as u32,
                src_sliding: u32::from(src_sl),
                dst_cap: dst_cap as u32,
                dst_sliding: u32::from(dst_sl),
                dst_head_stride: dst_stride as u32,
                pos_start: live_start as u32,
                pos_count: live_range.len() as u32,
            },
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        vk.invalidate_host_buf(&out_b, align, out_bytes).unwrap();

        let gpu_out = unsafe { std::slice::from_raw_parts(out_b.buf.mapped.add(align), out_bytes) };
        let gpu_q = &gpu_out[..cn_kv * dst_stride * chd];
        let gpu_sc_bytes = &gpu_out[out_sc_off..out_sc_off + cn_kv * dst_stride * (chd / 16)];
        let ref_sc_bytes = unsafe {
            std::slice::from_raw_parts(ref_sc.as_ptr() as *const u8, ref_sc.len() * 2)
        };
        for h in 0..cn_kv {
            for p in live_range.clone() {
                let ds = if dst_sl { p % dst_cap } else { p };
                let qo = (h * dst_stride + ds) * chd;
                let so = (h * dst_stride + ds) * (chd / 16);
                assert_eq!(
                    &gpu_q[qo..qo + chd],
                    &ref_q[qo..qo + chd],
                    "GPU Q8 export q mismatch: n_kv={cn_kv} hd={chd} ({src_cap},{src_sl})->({dst_cap},{dst_sl}) pos={cpos} h={h} p={p}"
                );
                assert_eq!(
                    &gpu_sc_bytes[so..so + chd / 16],
                    &ref_sc_bytes[so..so + chd / 16],
                    "GPU Q8 export sc mismatch: n_kv={cn_kv} hd={chd} ({src_cap},{src_sl})->({dst_cap},{dst_sl}) pos={cpos} h={h} p={p}"
                );
            }
        }

        // Roundtrip through GPU Import into a fresh slot-major Q8_G32 buffer and verify
        // bit-for-bit equality against BOTH the original live rows AND CPU q8g32_head_to_slot_major!
        let dq8_w = src_cap * (ckv_dim / 4);
        let dsc_w = src_cap * (ckv_dim / 64);
        let mut ref_imp_q8 = vec![0u32; dq8_w];
        let mut ref_imp_sc = vec![0u32; dsc_w];
        q8g32_head_to_slot_major(
            &ref_q_full,
            &ref_sc_full,
            cn_kv,
            chd,
            dst_cap,
            dst_sl,
            src_cap,
            src_sl,
            live_range.clone(),
            &mut ref_imp_q8,
            &mut ref_imp_sc,
        );

        let imp_kv_b = vk.alloc_host_cached_buffer(align + (dq8_w + dsc_w) * 4).unwrap();
        unsafe { ptr::write_bytes(imp_kv_b.buf.mapped, 0x55, align + (dq8_w + dsc_w) * 4); }
        vk.flush_host_buf(&out_b, align, out_bytes).unwrap();
        vk.begin_batch().unwrap();
        vk.cmd_kv_import_q8(
            &out_b.buf,
            align as u64,
            out_bytes as u64,
            &imp_kv_b.buf,
            align as u64,
            ((dq8_w + dsc_w) * 4) as u64,
            &KvImportQ8Push {
                in_q8_off: 0,
                in_sc_off: (out_sc_off / 4) as u32,
                q8_off: 0,
                sc_off: dq8_w as u32,
                n_kv: cn_kv as u32,
                hd: chd as u32,
                src_cap: dst_cap as u32,
                src_sliding: u32::from(dst_sl),
                src_head_stride: dst_stride as u32,
                dst_cap: src_cap as u32,
                dst_sliding: u32::from(src_sl),
                pos_start: live_start as u32,
                pos_count: live_range.len() as u32,
            },
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        vk.invalidate_host_buf(&imp_kv_b, align, (dq8_w + dsc_w) * 4).unwrap();

        let got_imp = unsafe {
            std::slice::from_raw_parts(imp_kv_b.buf.mapped.add(align) as *const u32, dq8_w + dsc_w)
        };
        let q8_row_w = ckv_dim / 4;
        let sc_row_w = ckv_dim / 64;
        for p in live_range.clone() {
            let ss = if src_sl { p % src_cap } else { p };
            assert_eq!(
                &got_imp[ss * q8_row_w..(ss + 1) * q8_row_w],
                &src_q8[ss * q8_row_w..(ss + 1) * q8_row_w],
                "GPU Q8 roundtrip vs original q8 mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
            );
            assert_eq!(
                &got_imp[dq8_w + ss * sc_row_w..dq8_w + (ss + 1) * sc_row_w],
                &src_sc[ss * sc_row_w..(ss + 1) * sc_row_w],
                "GPU Q8 roundtrip vs original sc mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
            );
            assert_eq!(
                &got_imp[ss * q8_row_w..(ss + 1) * q8_row_w],
                &ref_imp_q8[ss * q8_row_w..(ss + 1) * q8_row_w],
                "GPU Q8 roundtrip vs CPU ref q8 mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
            );
            assert_eq!(
                &got_imp[dq8_w + ss * sc_row_w..dq8_w + (ss + 1) * sc_row_w],
                &ref_imp_sc[ss * sc_row_w..(ss + 1) * sc_row_w],
                "GPU Q8 roundtrip vs CPU ref sc mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
            );
        }

        vk.free_host_buffer(kv_b);
        vk.free_host_buffer(out_b);
        vk.free_host_buffer(imp_kv_b);
    }
    eprintln!(
        "Vulkan KV Q8 export/import bit-exact PASS ({} shape/wrap cases)",
        cases.len()
    );
}

#[test]
fn test_qknorm_rope_mrope_matches_cpu() {
    let vk = match VkContext::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[test_qknorm_rope_mrope_matches_cpu] skipping: {e}");
            return;
        }
    };
    let n_heads = 4u32;
    let n_kv = 2u32;
    let hd = 256u32;
    let rotary_dim = 64u32;
    let sections = [11usize, 11, 10];
    let rope_theta = 10_000_000.0f32;
    let eps = 1e-6f32;
    let q_dim = (n_heads * hd) as usize;
    let kv_dim = (n_kv * hd) as usize;
    let ropes: &[[u32; 3]] = &[
        [3, 3, 3],
        [4, 4, 4],
        [4, 4, 5],
        [4, 5, 4],
        [4, 5, 6],
        [7, 7, 7],
    ];
    let batch = ropes.len();

    let q_in_off = 0u32;
    let k_in_off = (batch * q_dim) as u32;
    let v_in_off = k_in_off + (batch * kv_dim) as u32;
    let rope_off = v_in_off + (batch * kv_dim) as u32;
    let in_len = rope_off as usize + 2 + 3 * batch;

    let in_buf = vk.alloc_buffer(in_len * 4, true).unwrap();
    let param_buf = vk.alloc_buffer(hd as usize * 2 * 4, true).unwrap();
    let out_q8 = vk.alloc_buffer((batch * q_dim) * 4, true).unwrap();
    let out_f32 = vk.alloc_buffer(q_dim * 4, true).unwrap();
    let kv_cap = batch as u32;
    let q8_w = batch * (kv_dim / 4);
    let sc_w = batch * (kv_dim / 64);
    let kv_q8 = vk.alloc_buffer(2 * (q8_w + sc_w) * 4, true).unwrap();
    let kv_f32 = vk.alloc_buffer(2 * kv_dim * 4, true).unwrap();

    let mut host_in = vec![0.0f32; in_len];
    for i in 0..rope_off as usize {
        host_in[i] = (((i * 37 + 13) % 199) as f32 - 99.0) * 0.02;
    }
    host_in[rope_off as usize] = (3 * sections[1]) as f32;
    host_in[rope_off as usize + 1] = (3 * sections[2]) as f32;
    for (t, r) in ropes.iter().enumerate() {
        host_in[rope_off as usize + 2 + t * 3] = r[0] as f32;
        host_in[rope_off as usize + 2 + t * 3 + 1] = r[1] as f32;
        host_in[rope_off as usize + 2 + t * 3 + 2] = r[2] as f32;
    }
    let mut norms = vec![0.0f32; hd as usize * 2];
    for (i, v) in norms.iter_mut().enumerate() {
        *v = 0.7 + ((i * 19) % 41) as f32 * 0.015;
    }
    unsafe {
        ptr::copy_nonoverlapping(host_in.as_ptr() as *const u8, in_buf.mapped, in_len * 4);
        ptr::copy_nonoverlapping(norms.as_ptr() as *const u8, param_buf.mapped, norms.len() * 4);
    }

    // Dispatch batched vk_qknorm_rope_q8 with M-RoPE table
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_qknorm_rope_q8,
        &[&in_buf, &param_buf, &out_q8, &kv_q8],
        &crate::ops::QkNormRopeQ8Push {
            n_heads, n_kv, hd,
            rope_angles: rotary_dim / 2, rope_pair_stride: rotary_dim / 2, rope_denom: rotary_dim,
            q_in_off, k_in_off, v_in_off,
            q_out_off: 0, gate_out_off: u32::MAX,
            q_norm_off: 0, k_norm_off: hd,
            kv_k_q8_off: 0, kv_k_sc_off: q8_w as u32,
            kv_v_q8_off: (q8_w + sc_w) as u32, kv_v_sc_off: (2 * q8_w + sc_w) as u32,
            kv_slot: 0, kv_stride: kv_dim as u32,
            pos: rope_off | 0x8000_0000,
            rope_theta, eps, norm_v: 0,
        },
        n_heads + n_kv, kv_cap, 1,
    ).unwrap();
    vk.submit_and_wait().unwrap();

    let got_q_batch = unsafe { std::slice::from_raw_parts(out_q8.mapped as *const f32, batch * q_dim) };

    // Also test single-token vk_qknorm_rope on token 4 ([4, 5, 6])
    let tok4_rope_off = rope_off;
    host_in[tok4_rope_off as usize + 2] = ropes[4][0] as f32;
    host_in[tok4_rope_off as usize + 3] = ropes[4][1] as f32;
    host_in[tok4_rope_off as usize + 4] = ropes[4][2] as f32;
    unsafe {
        ptr::copy_nonoverlapping(host_in.as_ptr() as *const u8, in_buf.mapped, in_len * 4);
    }
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_qknorm_rope,
        &[&in_buf, &param_buf, &out_f32, &kv_f32],
        &crate::ops::QkNormRopePush {
            n_heads, n_kv, hd,
            rope_angles: rotary_dim / 2, rope_pair_stride: rotary_dim / 2, rope_denom: rotary_dim,
            q_in_off: q_in_off + 4 * q_dim as u32,
            k_in_off: k_in_off + 4 * kv_dim as u32,
            v_in_off: v_in_off + 4 * kv_dim as u32,
            q_out_off: 0, gate_out_off: u32::MAX,
            q_norm_off: 0, k_norm_off: hd,
            kv_k_off: 0, kv_v_off: kv_dim as u32,
            kv_slot: 0, kv_stride: kv_dim as u32,
            pos: tok4_rope_off | 0x8000_0000,
            rope_theta, eps, norm_v: 0,
        },
        n_heads + n_kv, 1, 1,
    ).unwrap();
    vk.submit_and_wait().unwrap();

    let got_q_f32 = unsafe { std::slice::from_raw_parts(out_f32.mapped as *const f32, q_dim) };
    let got_k_f32 = unsafe { std::slice::from_raw_parts(kv_f32.mapped as *const f32, kv_dim) };

    let ref_mrope = |src: &[f32], norm: &[f32], rope: [u32; 3]| -> Vec<f32> {
        let hd_u = hd as usize;
        let ss: f32 = src.iter().map(|&x| x * x).sum();
        let inv = 1.0 / (ss / hd_u as f32 + eps).sqrt();
        let mut v: Vec<f32> = src.iter().zip(norm.iter()).map(|(&x, &w)| x * inv * w).collect();
        let half = (rotary_dim / 2) as usize;
        for i in 0..half {
            let inv_f = 1.0 / rope_theta.powf((2 * i) as f32 / rotary_dim as f32);
            let p = rope[aegon_core::vision::mrope_axis(i, sections)] as f32;
            let ang = p * inv_f;
            let (c, s) = (ang.cos(), ang.sin());
            let (x0, x1) = (v[i], v[i + half]);
            v[i] = x0 * c - x1 * s;
            v[i + half] = x1 * c + x0 * s;
        }
        v
    };

    let mut max_err = 0.0f32;
    for (t, &rp) in ropes.iter().enumerate() {
        for h in 0..n_heads as usize {
            let src = &host_in[q_in_off as usize + t * q_dim + h * hd as usize..q_in_off as usize + t * q_dim + (h + 1) * hd as usize];
            let expected = ref_mrope(src, &norms[..hd as usize], rp);
            let got = &got_q_batch[t * q_dim + h * hd as usize..t * q_dim + (h + 1) * hd as usize];
            for (&a, &b) in got.iter().zip(expected.iter()) {
                max_err = max_err.max((a - b).abs());
            }
        }
    }
    for h in 0..n_heads as usize {
        let src = &host_in[q_in_off as usize + 4 * q_dim + h * hd as usize..q_in_off as usize + 4 * q_dim + (h + 1) * hd as usize];
        let expected = ref_mrope(src, &norms[..hd as usize], ropes[4]);
        for (&a, &b) in got_q_f32[h * hd as usize..(h + 1) * hd as usize].iter().zip(expected.iter()) {
            max_err = max_err.max((a - b).abs());
        }
    }
    for kh in 0..n_kv as usize {
        let src = &host_in[k_in_off as usize + 4 * kv_dim + kh * hd as usize..k_in_off as usize + 4 * kv_dim + (kh + 1) * hd as usize];
        let expected = ref_mrope(src, &norms[hd as usize..], ropes[4]);
        for (&a, &b) in got_k_f32[kh * hd as usize..(kh + 1) * hd as usize].iter().zip(expected.iter()) {
            max_err = max_err.max((a - b).abs());
        }
    }
    assert!(max_err < 1e-4, "M-RoPE shader mismatch vs CPU: max_err={max_err:.3e}");

    vk.free_buffer(in_buf);
    vk.free_buffer(param_buf);
    vk.free_buffer(out_q8);
    vk.free_buffer(out_f32);
    vk.free_buffer(kv_q8);
    vk.free_buffer(kv_f32);
}

#[test]
fn desc_cache_buffer_reuse_safety() {
    let vk = VkContext::new().expect("VkContext::new");
    let n = 64usize;
    let w_buf = vk.alloc_buffer(n * 4, true).unwrap();
    let y_buf = vk.alloc_buffer(n * 4, true).unwrap();
    unsafe {
        let wp = std::slice::from_raw_parts_mut(w_buf.mapped as *mut f32, n);
        for (i, v) in wp.iter_mut().enumerate() {
            *v = 1.0 + (i as f32) * 0.01;
        }
    }
    let push = crate::ops::RmsNormPush {
        group_size: n as u32,
        x_off: 0,
        w_off: 0,
        y_off: 0,
        eps: 1e-6,
    };

    // 1. Verify cache hit on repeated dispatch with identical buffers.
    let x0 = vk.alloc_buffer(n * 4, true).unwrap();
    unsafe {
        let xp = std::slice::from_raw_parts_mut(x0.mapped as *mut f32, n);
        for (i, v) in xp.iter_mut().enumerate() {
            *v = (i as f32) + 1.0;
        }
    }
    vk.begin_batch().unwrap();
    vk.dispatch(&vk.p_rmsnorm, &[&x0, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
    vk.barrier();
    vk.dispatch(&vk.p_rmsnorm, &[&x0, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
    vk.submit_and_wait().unwrap();
    let (hits1, misses1, ev1, live1) = vk.desc_cache_stats();
    assert!(hits1 >= 1, "expected at least 1 cache hit, got {hits1}");
    assert!(misses1 >= 1, "expected at least 1 cache miss, got {misses1}");
    assert_eq!(live1, 1, "expected 1 live cache entry, got {live1}");
    vk.free_buffer(x0);
    let (_, _, ev2, live2) = vk.desc_cache_stats();
    assert!(ev2 > ev1, "free_buffer must evict cached descriptor sets");
    assert_eq!(live2, 0, "expected 0 live entries after freeing x0, got {live2}");

    // 2. Repeated alloc -> dispatch -> free with changing signs/values so driver reuses
    // VkBuffer handles; every output must match the newly allocated buffer, never stale data.
    for round in 0..32u32 {
        let xb = vk.alloc_buffer(n * 4, true).unwrap();
        let sign = if (round & 1) == 0 { 1.0f32 } else { -1.0f32 };
        let shift = (round as f32) * 0.25 + 1.0;
        let mut host_x = vec![0.0f32; n];
        for i in 0..n {
            host_x[i] = sign * (shift + (i as f32) * 0.1);
        }
        unsafe {
            ptr::copy_nonoverlapping(host_x.as_ptr(), xb.mapped as *mut f32, n);
        }
        vk.begin_batch().unwrap();
        vk.dispatch(&vk.p_rmsnorm, &[&xb, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
        vk.submit_and_wait().unwrap();

        let got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, n) };
        let ss: f32 = host_x.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / n as f32 + 1e-6).sqrt();
        for i in 0..n {
            let want = host_x[i] * inv * (1.0 + (i as f32) * 0.01);
            let err = (got[i] - want).abs();
            assert!(
                err < 1e-4,
                "round {round} idx {i}: got {} want {want} (stale descriptor handle reuse?)",
                got[i]
            );
        }
        vk.free_buffer(xb);
        let (_, _, _, live_now) = vk.desc_cache_stats();
        assert_eq!(live_now, 0, "round {round}: cache entry leaked after free_buffer");
    }

    // 3. Verify custom pipeline shares the 3-binding descriptor set cleanly with p_rmsnorm,
    //    survives destroy_compute_pipeline, and evicts when x_tmp is freed.
    let custom_pipe = vk
        .create_compute_pipeline(
            include_bytes!(concat!(env!("OUT_DIR"), "/vk_rmsnorm.spv")),
            3,
            std::mem::size_of::<crate::ops::RmsNormPush>() as u32,
        )
        .unwrap();
    let x_tmp = vk.alloc_buffer(n * 4, true).unwrap();
    vk.begin_batch().unwrap();
    vk.dispatch(&custom_pipe, &[&x_tmp, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
    let (hits_before, _, _, live_before) = vk.desc_cache_stats();
    assert_eq!(live_before, 1);
    vk.barrier();
    vk.dispatch(&vk.p_rmsnorm, &[&x_tmp, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
    let (hits_after, _, _, live_shared) = vk.desc_cache_stats();
    assert_eq!(live_shared, 1, "shared 3-binding DSL should reuse one descriptor set");
    assert_eq!(hits_after, hits_before + 1, "p_rmsnorm should hit custom_pipe's cached set");
    vk.submit_and_wait().unwrap();
    vk.destroy_compute_pipeline(custom_pipe);

    vk.free_buffer(x_tmp);
    let (_, _, _, live_after_free) = vk.desc_cache_stats();
    assert_eq!(live_after_free, 0);
    vk.free_buffer(w_buf);
    vk.free_buffer(y_buf);
}

#[test]
fn q2g64_and_q3g32_moe_shaders_match_reference() {
    let vk = match VkContext::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skipping Vulkan test: {e}");
            return;
        }
    };
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next_f32 = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
    };

    // Test Q2_G64 and Q3_G32 at exact Qwen4-35B MoE dimensions:
    // gate/up: (512, 2048), down: (2048, 512)
    for &(rows, cols) in &[(512usize, 2048usize), (2048usize, 512usize)] {
        let max_b = 7usize;
        let x_host: Vec<f32> = (0..max_b * cols).map(|_| next_f32() * 0.5).collect();
        let x_buf = vk.alloc_buffer(x_host.len() * 4, true).unwrap();
        unsafe {
            ptr::copy_nonoverlapping(x_host.as_ptr(), x_buf.mapped as *mut f32, x_host.len());
        }
        let y_got_buf = vk.alloc_buffer(max_b * rows * 4, true).unwrap();
        let y_ref_buf = vk.alloc_buffer(max_b * rows * 4, true).unwrap();
        let idx_buf = vk.alloc_buffer(64 * 4, true).unwrap();
        let perm: Vec<u32> = (0..16u32).map(|i| (i * 5 + 1) % (max_b as u32)).collect();
        unsafe {
            ptr::copy_nonoverlapping(perm.as_ptr(), idx_buf.mapped as *mut u32, perm.len());
        }

        // --- Q2_G64 ---
        let g_f32: Vec<f32> = (0..rows * cols).map(|_| next_f32() * 0.25).collect();
        let u_f32: Vec<f32> = (0..rows * cols).map(|_| next_f32() * 0.25).collect();
        let gq = aegon_core::quant::quantize_matrix_q2_g64(&g_f32, rows, cols);
        let uq = aegon_core::quant::quantize_matrix_q2_g64(&u_f32, rows, cols);
        let q2_sc_off = aegon_core::quant::q2_g64_scales_offset(rows, cols);
        let mut raw2 = Vec::new();
        let g_qs_w = 0u32;
        let g_sc_w = (q2_sc_off / 4) as u32;
        raw2.extend_from_slice(&gq);
        while raw2.len() % 128 != 0 { raw2.push(0); }
        let u_base = raw2.len();
        let u_qs_w = (u_base / 4) as u32;
        let u_sc_w = ((u_base + q2_sc_off) / 4) as u32;
        raw2.extend_from_slice(&uq);
        while raw2.len() % 256 != 0 { raw2.push(0); }
        let w_q2 = vk.upload_device_buffer(&raw2).unwrap();

        // Q2_G64 moe_gemv vs reference gemv
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_q2g64_moe_gemv,
            &[&w_q2, &x_buf, &y_got_buf],
            &crate::ops::Q2g32GemvPush {
                rows: rows as u32, cols: cols as u32,
                qs_word_off: g_qs_w, sc_word_off: g_sc_w,
                x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: 0,
            },
            ((rows + 15) / 16) as u32, 1, 1,
        ).unwrap();
        vk.cmd_q2g64_gemv(
            &w_q2, &x_buf, &y_ref_buf,
            &crate::ops::Q2g32GemvPush {
                rows: rows as u32, cols: cols as u32,
                qs_word_off: g_qs_w, sc_word_off: g_sc_w,
                x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: 0,
            },
        ).unwrap();
        vk.submit_and_wait().unwrap();
        let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, rows) };
        let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, rows) };
        let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "q2g64_moe_gemv ({rows}x{cols}) max_diff={diff}");

        // Q2_G64 moe_gemm (batch=1..7) & moe_gemm_glu (batch=1..7, with idx_off=3)
        for &b in &[1usize, 2, 3, 4, 7] {
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_q2g64_moe_gemm,
                &[&w_q2, &x_buf, &y_got_buf],
                &crate::ops::Q2g32GemmPush {
                    rows: rows as u32, cols: cols as u32,
                    qs_word_off: g_qs_w, sc_word_off: g_sc_w,
                    x_vec4_off: 0, y_f32_off: 0, batch: b as u32, y_row_stride: rows as u32,
                },
                ((rows + 15) / 16) as u32, ((b + 3) / 4) as u32, 1,
            ).unwrap();
            for t in 0..b {
                vk.cmd_q2g64_gemv(
                    &w_q2, &x_buf, &y_ref_buf,
                    &crate::ops::Q2g32GemvPush {
                        rows: rows as u32, cols: cols as u32,
                        qs_word_off: g_qs_w, sc_word_off: g_sc_w,
                        x_vec4_off: (t * cols / 4) as u32, y_f32_off: (t * rows) as u32,
                        alpha: 1.0, add_to_y: 0,
                    },
                ).unwrap();
            }
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, b * rows) };
            let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, b * rows) };
            let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "q2g64_moe_gemm ({rows}x{cols}, b={b}) max_diff={diff}");

            let idx_off = 3usize;
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_q2g64_moe_gemm_glu,
                &[&w_q2, &x_buf, &y_got_buf, &idx_buf],
                &crate::ops::Q2g32GemmGluPush {
                    rows: rows as u32, cols: cols as u32,
                    g_qs_word_off: g_qs_w, g_sc_word_off: g_sc_w,
                    u_qs_word_off: u_qs_w, u_sc_word_off: u_sc_w,
                    x_vec4_off: 0, y_f32_off: 0, batch: b as u32, y_row_stride: rows as u32,
                    idx_off: idx_off as u32,
                },
                ((rows + 3) / 4) as u32, b as u32, 1,
            ).unwrap();
            for t in 0..b {
                let src_t = perm[idx_off + t] as usize;
                vk.cmd_q2g64_gemv_glu(
                    &w_q2, &x_buf, &y_ref_buf,
                    &crate::ops::Q2g32GemvGluPush {
                        rows: rows as u32, cols: cols as u32,
                        g_qs_word_off: g_qs_w, g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w, u_sc_word_off: u_sc_w,
                        x_vec4_off: (src_t * cols / 4) as u32, y_f32_off: (t * rows) as u32,
                        mode: 0,
                    },
                ).unwrap();
            }
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, b * rows) };
            let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, b * rows) };
            let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "q2g64_moe_gemm_glu ({rows}x{cols}, b={b}) max_diff={diff}");
        }
        vk.free_buffer(w_q2);

        // --- Q3_G32 ---
        let gq3 = aegon_core::quant::quantize_matrix_q3_g32(&g_f32, rows, cols);
        let uq3 = aegon_core::quant::quantize_matrix_q3_g32(&u_f32, rows, cols);
        let q3_hi_off = aegon_core::quant::q3_g32_hi1_offset(rows, cols);
        let q3_sc_off = aegon_core::quant::q3_g32_scales_offset(rows, cols);
        let mut raw3 = Vec::new();
        let g_qs_w = 0u32;
        let g_hi_w = (q3_hi_off / 4) as u32;
        let g_sc_w = (q3_sc_off / 4) as u32;
        raw3.extend_from_slice(&gq3);
        while raw3.len() % 128 != 0 { raw3.push(0); }
        let u_base = raw3.len();
        let u_qs_w = (u_base / 4) as u32;
        let u_hi_w = ((u_base + q3_hi_off) / 4) as u32;
        let u_sc_w = ((u_base + q3_sc_off) / 4) as u32;
        raw3.extend_from_slice(&uq3);
        while raw3.len() % 256 != 0 { raw3.push(0); }
        let w_q3 = vk.upload_device_buffer(&raw3).unwrap();

        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_q3g32_moe_gemv,
            &[&w_q3, &x_buf, &y_got_buf],
            &Q3g32GemvPush {
                rows: rows as u32, cols: cols as u32,
                qs_word_off: g_qs_w, hi1_word_off: g_hi_w, sc_word_off: g_sc_w,
                x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: 0,
            },
            ((rows + 15) / 16) as u32, 1, 1,
        ).unwrap();
        vk.cmd_q3g32_gemv(
            &w_q3, &x_buf, &y_ref_buf,
            &Q3g32GemvPush {
                rows: rows as u32, cols: cols as u32,
                qs_word_off: g_qs_w, hi1_word_off: g_hi_w, sc_word_off: g_sc_w,
                x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: 0,
            },
        ).unwrap();
        vk.submit_and_wait().unwrap();
        let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, rows) };
        let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, rows) };
        let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "q3g32_moe_gemv ({rows}x{cols}) max_diff={diff}");

        for &b in &[1usize, 2, 3, 4, 7] {
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_q3g32_moe_gemm,
                &[&w_q3, &x_buf, &y_got_buf],
                &crate::ops::Q3g32GemmPush {
                    rows: rows as u32, cols: cols as u32,
                    qs_word_off: g_qs_w, hi1_word_off: g_hi_w, sc_word_off: g_sc_w,
                    x_vec4_off: 0, y_f32_off: 0, batch: b as u32, y_row_stride: rows as u32,
                },
                ((rows + 15) / 16) as u32, ((b + 3) / 4) as u32, 1,
            ).unwrap();
            for t in 0..b {
                vk.cmd_q3g32_gemv(
                    &w_q3, &x_buf, &y_ref_buf,
                    &Q3g32GemvPush {
                        rows: rows as u32, cols: cols as u32,
                        qs_word_off: g_qs_w, hi1_word_off: g_hi_w, sc_word_off: g_sc_w,
                        x_vec4_off: (t * cols / 4) as u32, y_f32_off: (t * rows) as u32,
                        alpha: 1.0, add_to_y: 0,
                    },
                ).unwrap();
            }
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, b * rows) };
            let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, b * rows) };
            let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "q3g32_moe_gemm ({rows}x{cols}, b={b}) max_diff={diff}");

            let idx_off = 3usize;
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_q3g32_moe_gemm_glu,
                &[&w_q3, &x_buf, &y_got_buf, &idx_buf],
                &crate::ops::Q3g32GemmGluPush {
                    rows: rows as u32, cols: cols as u32,
                    g_qs_word_off: g_qs_w, g_hi1_word_off: g_hi_w, g_sc_word_off: g_sc_w,
                    u_qs_word_off: u_qs_w, u_hi1_word_off: u_hi_w, u_sc_word_off: u_sc_w,
                    x_vec4_off: 0, y_f32_off: 0, batch: b as u32, y_row_stride: rows as u32,
                    idx_off: idx_off as u32,
                },
                ((rows + 3) / 4) as u32, b as u32, 1,
            ).unwrap();
            for t in 0..b {
                let src_t = perm[idx_off + t] as usize;
                vk.cmd_q3g32_gemv_glu(
                    &w_q3, &x_buf, &y_ref_buf,
                    &Q3g32GemvGluPush {
                        rows: rows as u32, cols: cols as u32,
                        g_qs_word_off: g_qs_w, g_hi1_word_off: g_hi_w, g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w, u_hi1_word_off: u_hi_w, u_sc_word_off: u_sc_w,
                        x_vec4_off: (src_t * cols / 4) as u32, y_f32_off: (t * rows) as u32,
                        mode: 0,
                    },
                ).unwrap();
            }
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, b * rows) };
            let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, b * rows) };
            let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "q3g32_moe_gemm_glu ({rows}x{cols}, b={b}) max_diff={diff}");
        }
        vk.free_buffer(w_q3);
        vk.free_buffer(x_buf);
        vk.free_buffer(y_got_buf);
        vk.free_buffer(y_ref_buf);
        vk.free_buffer(idx_buf);
    }
}

#[test]
fn split_submit_bit_exact() {
    let vk = VkContext::new().expect("VkContext::new");
    let n = 128usize;
    let rounds = 8usize;
    let w_buf = vk.alloc_buffer(n * 4, true).unwrap();
    let a_buf = vk.alloc_buffer(n * 4, true).unwrap();
    let b_buf = vk.alloc_buffer(n * 4, true).unwrap();
    let mut init_x = vec![0.0f32; n];
    unsafe {
        let wp = std::slice::from_raw_parts_mut(w_buf.mapped as *mut f32, n);
        for i in 0..n {
            wp[i] = 0.75 + ((i % 13) as f32) * 0.04;
            init_x[i] = ((i as f32) - 41.5) * 0.17;
        }
    }
    let push = crate::ops::RmsNormPush {
        group_size: n as u32,
        x_off: 0,
        w_off: 0,
        y_off: 0,
        eps: 1e-6,
    };

    // 1. Reference: single submission
    unsafe { ptr::copy_nonoverlapping(init_x.as_ptr(), a_buf.mapped as *mut f32, n); }
    vk.begin_batch().unwrap();
    for r in 0..rounds {
        let (src, dst) = if (r & 1) == 0 { (&a_buf, &b_buf) } else { (&b_buf, &a_buf) };
        vk.dispatch(&vk.p_rmsnorm, &[src, &w_buf, dst], &push, 1, 1, 1).unwrap();
        if r + 1 < rounds {
            vk.barrier();
        }
    }
    vk.submit_and_wait().unwrap();
    let ref_out = unsafe { std::slice::from_raw_parts(a_buf.mapped as *const f32, n) }.to_vec();

    // 2. Multi-submit: split_submit() between every dispatch without fence waits
    let splits_before = vk.split_submit_count();
    unsafe { ptr::copy_nonoverlapping(init_x.as_ptr(), a_buf.mapped as *mut f32, n); }
    vk.begin_batch().unwrap();
    for r in 0..rounds {
        if r > 0 {
            vk.split_submit().unwrap();
        }
        let (src, dst) = if (r & 1) == 0 { (&a_buf, &b_buf) } else { (&b_buf, &a_buf) };
        vk.dispatch(&vk.p_rmsnorm, &[src, &w_buf, dst], &push, 1, 1, 1).unwrap();
    }
    vk.submit_and_wait().unwrap();
    let got_out = unsafe { std::slice::from_raw_parts(a_buf.mapped as *const f32, n) }.to_vec();
    let splits_after = vk.split_submit_count();
    assert_eq!(splits_after - splits_before, (rounds - 1) as u64);

    for i in 0..n {
        assert_eq!(
            got_out[i].to_bits(),
            ref_out[i].to_bits(),
            "split_submit mismatch at idx {i}: got={} ref={}",
            got_out[i],
            ref_out[i]
        );
    }

    vk.free_buffer(a_buf);
    vk.free_buffer(b_buf);
    vk.free_buffer(w_buf);
}

#[test]
fn device_lost_gates_subsequent_ops() {
    let vk = VkContext::new().expect("VkContext::new");
    assert!(!vk.is_device_lost());
    vk.force_device_lost_for_test();
    assert!(vk.is_device_lost());

    let e1 = vk.begin_batch().unwrap_err();
    assert!(e1.contains("VK_ERROR_DEVICE_LOST"), "unexpected begin_batch err: {e1}");
    let e2 = vk.alloc_buffer(64, false).err().expect("alloc_buffer must fail on lost device");
    assert!(e2.contains("VK_ERROR_DEVICE_LOST"), "unexpected alloc_buffer err: {e2}");
    let e3 = vk.split_submit().unwrap_err();
    assert!(e3.contains("VK_ERROR_DEVICE_LOST"), "unexpected split_submit err: {e3}");
    let e4 = vk.submit_async().unwrap_err();
    assert!(e4.contains("VK_ERROR_DEVICE_LOST"), "unexpected submit_async err: {e4}");
    let e5 = vk.wait_fence().unwrap_err();
    assert!(e5.contains("VK_ERROR_DEVICE_LOST"), "unexpected wait_fence err: {e5}");
}

#[cfg(debug_assertions)]
#[test]
fn sync_range_tracker_compute_barrier_does_not_clear_transfer_hazards() {
    let buf: VkBuffer = 0x1000;
    let sz = 1024u64;

    // 1. Compute write -> barrier() -> Transfer read MUST panic (RAW).
    let raw_res = std::panic::catch_unwind(|| {
        let mut t = SyncRangeTracker::default();
        t.on_begin();
        t.record_op("hc_ops", SyncStage::Compute, &[], &[(buf, sz, 0, 256, None)]);
        t.on_barrier_compute();
        t.record_op("cmd_copy", SyncStage::Transfer, &[(buf, sz, 0, 256, None)], &[]);
    });
    assert!(raw_res.is_err(), "compute write -> barrier() -> transfer read must be flagged as RAW");

    // 2. Compute write -> barrier_transfer() -> Transfer read MUST succeed.
    {
        let mut t = SyncRangeTracker::default();
        t.on_begin();
        t.record_op("hc_ops", SyncStage::Compute, &[], &[(buf, sz, 0, 256, None)]);
        t.on_barrier_transfer();
        t.record_op("cmd_copy", SyncStage::Transfer, &[(buf, sz, 0, 256, None)], &[]);
        t.on_submit();
        t.on_wait_fence();
    }

    // 3. Compute write -> barrier() -> Compute read -> barrier_transfer() -> Transfer read MUST succeed,
    //    whereas Compute write -> barrier() -> Compute read -> Transfer read MUST still panic.
    let chained_res = std::panic::catch_unwind(|| {
        let mut t = SyncRangeTracker::default();
        t.on_begin();
        t.record_op("w1", SyncStage::Compute, &[], &[(buf, sz, 0, 256, None)]);
        t.on_barrier_compute();
        t.record_op("r1", SyncStage::Compute, &[(buf, sz, 0, 256, None)], &[]);
        t.record_op("cmd_copy", SyncStage::Transfer, &[(buf, sz, 0, 256, None)], &[]);
    });
    assert!(
        chained_res.is_err(),
        "compute write -> barrier() -> compute read -> transfer read must still flag RAW"
    );

    // 4. Compute read -> barrier() -> Transfer write MUST panic (WAR).
    let war_res = std::panic::catch_unwind(|| {
        let mut t = SyncRangeTracker::default();
        t.on_begin();
        t.record_op("r1", SyncStage::Compute, &[(buf, sz, 0, 256, None)], &[]);
        t.on_barrier_compute();
        t.record_op("cmd_copy", SyncStage::Transfer, &[], &[(buf, sz, 0, 256, None)]);
    });
    assert!(war_res.is_err(), "compute read -> barrier() -> transfer write must be flagged as WAR");

    // 5. Compute write -> barrier() -> Transfer write MUST panic (WAW).
    let waw_res = std::panic::catch_unwind(|| {
        let mut t = SyncRangeTracker::default();
        t.on_begin();
        t.record_op("w1", SyncStage::Compute, &[], &[(buf, sz, 0, 256, None)]);
        t.on_barrier_compute();
        t.record_op("cmd_fill_zero", SyncStage::Transfer, &[], &[(buf, sz, 0, 256, None)]);
    });
    assert!(waw_res.is_err(), "compute write -> barrier() -> transfer write must be flagged as WAW");

    // 6. Transfer write -> barrier() -> Compute read MUST still panic (RAW).
    let t2c_res = std::panic::catch_unwind(|| {
        let mut t = SyncRangeTracker::default();
        t.on_begin();
        t.record_op("cmd_copy", SyncStage::Transfer, &[], &[(buf, sz, 0, 256, None)]);
        t.on_barrier_compute();
        t.record_op("r1", SyncStage::Compute, &[(buf, sz, 0, 256, None)], &[]);
    });
    assert!(t2c_res.is_err(), "transfer write -> barrier() -> compute read must be flagged as RAW");
}

#[test]
fn vk_pipeline_cache_uses_explicit_and_scoped_paths() {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let pid = std::process::id();
    let explicit_path = std::env::temp_dir().join(format!("aegon_vk_cache_explicit_{pid}_{ts}.bin"));
    let scoped_path = std::env::temp_dir().join(format!("aegon_vk_cache_scoped_{pid}_{ts}.bin"));
    let _ = std::fs::remove_file(&explicit_path);
    let _ = std::fs::remove_file(&scoped_path);

    let vk1 = match VkContext::new_with_cache_path(Some(&explicit_path)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skipping vk_pipeline_cache_uses_explicit_and_scoped_paths: {e}");
            return;
        }
    };
    drop(vk1);
    assert!(
        explicit_path.is_file() && std::fs::metadata(&explicit_path).unwrap().len() > 0,
        "expected explicit pipeline cache file to be written at {}",
        explicit_path.display()
    );

    let vk2 = with_vk_cache_path(Some(&scoped_path), VkContext::new)
        .expect("VkContext::new inside with_vk_cache_path");
    drop(vk2);
    assert!(
        scoped_path.is_file() && std::fs::metadata(&scoped_path).unwrap().len() > 0,
        "expected scoped pipeline cache file to be written at {}",
        scoped_path.display()
    );
    // Verify thread-local override was restored to None after with_vk_cache_path exited.
    assert!(VK_CACHE_PATH_OVERRIDE.with(|cell| cell.borrow().is_none()));

    let _ = std::fs::remove_file(&explicit_path);
    let _ = std::fs::remove_file(&scoped_path);
}
