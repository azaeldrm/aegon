use super::*;
use crate::quant::{
    q2_g32_scales_offset, q2_g32_total_bytes, q2_g64_scales_offset, q2_g64_total_bytes,
    quantize_matrix_q2_g32, quantize_matrix_q2_g64,
};

fn gen_normal(n: usize, seed: u64) -> Vec<f32> {
    let mut st = seed;
    let mut next_u01 = || -> f32 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f32::consts::PI * u2;
        out.push(r * th.cos());
        if out.len() < n {
            out.push(r * th.sin());
        }
    }
    out
}

#[test]
fn kernels_match_scalar_reference() {
    let m = 19usize;
    let n = 37usize;
    let k = 29usize;
    let a = gen_normal(m * k, 0x1111_2222_3333_4444);
    let b = gen_normal(k * n, 0x5555_6666_7777_8888);
    let c_init = gen_normal(m * (n + 5), 0x9999_aaaa_bbbb_cccc);

    let mut c_fast = c_init.clone();
    let mut c_ref = c_init.clone();
    sgemm_sub_strided(&mut c_fast, n + 5, &a, k, &b, n, m, n, k);
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                c_ref[i * (n + 5) + j] -= a[i * k + p] * b[p * n + j];
            }
        }
    }
    for idx in 0..c_fast.len() {
        assert!(
            (c_fast[idx] - c_ref[idx]).abs() < 1e-4,
            "sgemm_sub mismatch at {idx}: {} vs {}",
            c_fast[idx],
            c_ref[idx]
        );
    }

    let b_nt = gen_normal(n * k, 0x1234_5678_9abc_def0);
    let mut d_fast = vec![0.0f32; m * n];
    let mut d_ref = vec![0.0f32; m * n];
    sgemm_nt(&mut d_fast, &a, &b_nt, m, n, k);
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += a[i * k + p] * b_nt[j * k + p];
            }
            d_ref[i * n + j] = s;
        }
    }
    for idx in 0..d_fast.len() {
        assert!(
            (d_fast[idx] - d_ref[idx]).abs() < 1e-4,
            "sgemm_nt mismatch at {idx}: {} vs {}",
            d_fast[idx],
            d_ref[idx]
        );
    }
}

#[test]
fn hessian_and_reverse_cholesky_inverse_are_exact() {
    let n_rows = 300usize;
    let cols = 128usize;
    let x = gen_normal(n_rows * cols, 0xfeed_face_cafe_babe);
    let weights: Vec<f32> = (0..n_rows).map(|i| 0.25 + ((i % 7) as f32) * 0.1).collect();

    let h_fast = compute_hessian(&x, n_rows, cols, Some(&weights), 4);
    let z: f64 = weights.iter().map(|&w| w as f64).sum();
    let mut h_ref = vec![0.0f64; cols * cols];
    for t in 0..n_rows {
        let wt = weights[t] as f64;
        for i in 0..cols {
            for j in 0..cols {
                h_ref[i * cols + j] += wt * (x[t * cols + i] as f64) * (x[t * cols + j] as f64);
            }
        }
    }
    for v in &mut h_ref {
        *v /= z;
    }
    for i in 0..(cols * cols) {
        assert!(
            (h_fast[i] - h_ref[i]).abs() < 1e-5,
            "hessian mismatch at {i}: {} vs {}",
            h_fast[i],
            h_ref[i]
        );
    }

    let damp_ratio = 0.01f64;
    let u = compute_hinv_chol(&h_fast, cols, damp_ratio);
    let mean_diag: f64 = (0..cols).map(|i| h_fast[i * cols + i]).sum::<f64>() / cols as f64;
    let mut h_damped = h_fast.clone();
    for i in 0..cols {
        h_damped[i * cols + i] += damp_ratio * mean_diag;
    }
    let mut p = vec![0.0f64; cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            let mut s = 0.0f64;
            for k in 0..=i.min(j) {
                s += (u[k * cols + i] as f64) * (u[k * cols + j] as f64);
            }
            p[i * cols + j] = s;
        }
    }
    let mut max_err = 0.0f64;
    for i in 0..cols {
        for j in 0..cols {
            let mut s = 0.0f64;
            for k in 0..cols {
                s += h_damped[i * cols + k] * p[k * cols + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((s - target).abs());
        }
    }
    assert!(max_err < 1e-4, "H_damped * U^T U max_err = {max_err}");
}

#[test]
fn gptq_with_identity_hessian_matches_rtn_bytes() {
    for use_g64 in [false, true] {
        let rows = 32usize;
        let cols = 256usize;
        let w_orig = gen_normal(rows * cols, 0xabcd_ef01_2345_6789);
        let mut id_u = vec![0.0f32; cols * cols];
        for i in 0..cols {
            id_u[i * cols + i] = 1.0;
        }
        let (total, sc_off, rtn_bytes) = if use_g64 {
            (
                q2_g64_total_bytes(rows, cols),
                q2_g64_scales_offset(rows, cols),
                quantize_matrix_q2_g64(&w_orig, rows, cols),
            )
        } else {
            (
                q2_g32_total_bytes(rows, cols),
                q2_g32_scales_offset(rows, cols),
                quantize_matrix_q2_g32(&w_orig, rows, cols),
            )
        };

        let mut w_work = w_orig.clone();
        let mut gptq_bytes = vec![0xAAu8; total];
        let mut w_deq = vec![0.0f32; rows * cols];
        gptq_quantize_q2(
            &mut w_work,
            rows,
            cols,
            &id_u,
            use_g64,
            &mut gptq_bytes,
            sc_off,
            Some(&mut w_deq),
        );
        assert_eq!(
            gptq_bytes, rtn_bytes,
            "H=I GPTQ must match RTN byte-for-byte (use_g64={use_g64})"
        );

        let n_groups = if use_g64 { cols / 64 } else { cols / 32 };
        let q_stride = cols / 4;
        let s_stride = n_groups * 2;
        let mut row_deq = vec![0.0f32; cols];
        for r in 0..rows {
            let qs = &gptq_bytes[r * q_stride..(r + 1) * q_stride];
            let sc = &gptq_bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
            if use_g64 {
                dequantize_row_q2_g64(qs, sc, &mut row_deq);
            } else {
                dequantize_row_q2_g32(qs, sc, &mut row_deq);
            }
            assert_eq!(&w_deq[r * cols..(r + 1) * cols], &row_deq[..]);
        }
    }
}

#[test]
fn gptq_beats_rtn_on_correlated_calibration_data() {
    for use_g64 in [false, true] {
        let rows = 64usize;
        let cols = 256usize;
        let n_tok = 512usize;
        let rank = 64usize;
        let z = gen_normal(n_tok * rank, 0x1010_2020_3030_4040);
        let f = gen_normal(rank * cols, 0x5050_6060_7070_8080);
        let eps = gen_normal(n_tok * cols, 0x9090_a0a0_b0b0_c0c0);
        let mut x = vec![0.0f32; n_tok * cols];
        for t in 0..n_tok {
            for c in 0..cols {
                let mut s = 0.0f32;
                for k in 0..rank {
                    s += z[t * rank + k] * f[k * cols + c];
                }
                x[t * cols + c] = s / (rank as f32).sqrt() + 0.1 * eps[t * cols + c];
            }
            fwht_inplace(&mut x[t * cols..(t + 1) * cols], 6);
        }

        let mut w_orig = gen_normal(rows * cols, 0xdead_beef_0123_4567);
        for r in 0..rows {
            fwht_inplace(&mut w_orig[r * cols..(r + 1) * cols], 6);
        }

        let h = compute_hessian(&x, n_tok, cols, None, 2);
        let u = compute_hinv_chol(&h, cols, GPTQ_DAMP_GATE_UP);

        let (total, sc_off) = if use_g64 {
            (q2_g64_total_bytes(rows, cols), q2_g64_scales_offset(rows, cols))
        } else {
            (q2_g32_total_bytes(rows, cols), q2_g32_scales_offset(rows, cols))
        };
        let mut w_work = w_orig.clone();
        let mut dst = vec![0u8; total];
        let mut w_gptq = vec![0.0f32; rows * cols];
        gptq_quantize_q2(
            &mut w_work,
            rows,
            cols,
            &u,
            use_g64,
            &mut dst,
            sc_off,
            Some(&mut w_gptq),
        );

        let mut w_rtn = vec![0.0f32; rows * cols];
        rtn_quantize_dequant_q2(&w_orig, rows, cols, use_g64, &mut w_rtn);

        let mut y_true = vec![0.0f32; n_tok * rows];
        let mut y_rtn = vec![0.0f32; n_tok * rows];
        let mut y_gptq = vec![0.0f32; n_tok * rows];
        sgemm_nt(&mut y_true, &x, &w_orig, n_tok, rows, cols);
        sgemm_nt(&mut y_rtn, &x, &w_rtn, n_tok, rows, cols);
        sgemm_nt(&mut y_gptq, &x, &w_gptq, n_tok, rows, cols);

        let mut acc = ErrorAccum::default();
        let ones = vec![1.0f32; n_tok];
        accum_weighted_output_error(&mut acc, &y_true, &y_rtn, &y_gptq, &ones, rows);
        assert!(
            acc.gptq_rel() < acc.rtn_rel() * 0.75,
            "expected substantial GPTQ gain (use_g64={use_g64}): rtn={:.5} gptq={:.5}",
            acc.rtn_rel(),
            acc.gptq_rel()
        );
    }
}

#[test]
fn ledoit_wolf_shrinkage_adapts_to_spectrum_and_sample_size() {
    let cols = 64usize;
    let n_rows = 128usize;
    let x_iso = gen_normal(n_rows * cols, 0xaaaa_bbbb_cccc_dddd);
    let mut h_iso = compute_hessian(&x_iso, n_rows, cols, None, 1);
    let alpha_iso = ledoit_wolf_shrink_inplace(&mut h_iso, cols, &x_iso, n_rows, None);
    assert!(
        alpha_iso > 0.7,
        "expected strong shrinkage on finite isotropic sample, got alpha={alpha_iso}"
    );

    let rank = 4usize;
    let z = gen_normal(n_rows * rank, 0x1357_2468_aaaa_bbbb);
    let f = gen_normal(rank * cols, 0x2468_1357_cccc_dddd);
    let mut x_lr = vec![0.0f32; n_rows * cols];
    for t in 0..n_rows {
        for c in 0..cols {
            let mut s = 0.0f32;
            for k in 0..rank {
                s += z[t * rank + k] * f[k * cols + c];
            }
            x_lr[t * cols + c] = s;
        }
    }
    let mut h_lr = compute_hessian(&x_lr, n_rows, cols, None, 1);
    let alpha_lr = ledoit_wolf_shrink_inplace(&mut h_lr, cols, &x_lr, n_rows, None);
    assert!(
        alpha_lr < 0.15,
        "expected minimal shrinkage on low-rank signal, got alpha={alpha_lr}"
    );
}

#[test]
fn gptq_q3_g32_identity_matches_rtn_and_beats_rtn_on_correlated_data() {
    use crate::quant::{q3_g32_total_bytes, quantize_matrix_q3_g32};

    let rows = 64usize;
    let cols = 256usize;
    let w_orig = gen_normal(rows * cols, 0x3333_4444_5555_6666);

    let mut id_u = vec![0.0f32; cols * cols];
    for i in 0..cols {
        id_u[i * cols + i] = 1.0;
    }
    let hi1_off = q3_g32_hi1_offset(rows, cols);
    let sc_off = q3_g32_scales_offset(rows, cols);
    let total = q3_g32_total_bytes(rows, cols);
    let rtn_bytes = quantize_matrix_q3_g32(&w_orig, rows, cols);

    let mut w_work = w_orig.clone();
    let mut gptq_bytes = vec![0x55u8; total];
    let mut w_deq = vec![0.0f32; rows * cols];
    gptq_quantize_q3_g32(
        &mut w_work,
        rows,
        cols,
        &id_u,
        &mut gptq_bytes,
        hi1_off,
        sc_off,
        Some(&mut w_deq),
    );
    assert_eq!(
        gptq_bytes, rtn_bytes,
        "H=I Q3_G32 GPTQ must match quantize_matrix_q3_g32 byte-for-byte"
    );
    let mut row_deq = vec![0.0f32; cols];
    for r in 0..rows {
        dequantize_row_q3_g32_bytes(
            &gptq_bytes[r * (cols / 4)..(r + 1) * (cols / 4)],
            &gptq_bytes[hi1_off + r * (cols / 8)..hi1_off + (r + 1) * (cols / 8)],
            &gptq_bytes[sc_off + r * (cols / 32) * 2..sc_off + (r + 1) * (cols / 32) * 2],
            &mut row_deq,
        );
        assert_eq!(&w_deq[r * cols..(r + 1) * cols], &row_deq[..]);
    }

    let n_tok = 512usize;
    let rank = 64usize;
    let z = gen_normal(n_tok * rank, 0x7777_8888_9999_aaaa);
    let f = gen_normal(rank * cols, 0xbbbb_cccc_dddd_eeee);
    let eps = gen_normal(n_tok * cols, 0x1122_3344_5566_7788);
    let mut x = vec![0.0f32; n_tok * cols];
    for t in 0..n_tok {
        for c in 0..cols {
            let mut s = 0.0f32;
            for k in 0..rank {
                s += z[t * rank + k] * f[k * cols + c];
            }
            x[t * cols + c] = s / (rank as f32).sqrt() + 0.1 * eps[t * cols + c];
        }
        fwht_inplace(&mut x[t * cols..(t + 1) * cols], 6);
    }
    let mut w_rot = w_orig.clone();
    for r in 0..rows {
        fwht_inplace(&mut w_rot[r * cols..(r + 1) * cols], 6);
    }

    let h = compute_hessian(&x, n_tok, cols, None, 2);
    let u = compute_hinv_chol(&h, cols, GPTQ_DAMP_Q3_GATE_UP);
    let mut w_work2 = w_rot.clone();
    let mut dst2 = vec![0u8; total];
    let mut w_gptq = vec![0.0f32; rows * cols];
    gptq_quantize_q3_g32(
        &mut w_work2,
        rows,
        cols,
        &u,
        &mut dst2,
        hi1_off,
        sc_off,
        Some(&mut w_gptq),
    );
    let mut w_rtn = vec![0.0f32; rows * cols];
    rtn_quantize_dequant_fmt(&w_rot, rows, cols, ExpertDType::Q3G32, &mut w_rtn);

    let mut y_true = vec![0.0f32; n_tok * rows];
    let mut y_rtn = vec![0.0f32; n_tok * rows];
    let mut y_gptq = vec![0.0f32; n_tok * rows];
    sgemm_nt(&mut y_true, &x, &w_rot, n_tok, rows, cols);
    sgemm_nt(&mut y_rtn, &x, &w_rtn, n_tok, rows, cols);
    sgemm_nt(&mut y_gptq, &x, &w_gptq, n_tok, rows, cols);

    let mut acc = ErrorAccum::default();
    let ones = vec![1.0f32; n_tok];
    accum_weighted_output_error(&mut acc, &y_true, &y_rtn, &y_gptq, &ones, rows);
    assert!(
        acc.gptq_rel() < acc.rtn_rel() * 0.70,
        "expected substantial Q3_G32 GPTQ gain: rtn={:.5} gptq={:.5}",
        acc.rtn_rel(),
        acc.gptq_rel()
    );
}

#[test]
fn mixed_allocator_respects_budget_pins_shrinkage_and_layer_norm() {
    let hs = 2048usize;
    let inter = 512usize;
    let num_layers = 2usize;
    let num_experts = 10usize;

    let mut sens = Vec::new();
    for l in 0..num_layers {
        let scale = if l == 0 { 1.0 } else { 100.0 };
        for e in 0..num_experts {
            let mult = (e + 1) as f64;
            let sig = scale * mult * 10.0;
            let err_q2 = scale * mult * 4.0;
            let err_q3 = scale * mult * 1.0;
            let s_max = if l == 0 && e == 0 {
                999.0f32
            } else if l == 0 && e == 1 {
                500.0f32
            } else {
                1.0f32
            };
            sens.push(ExpertSensitivity {
                layer: l,
                expert: e,
                n_fit: 100,
                sig,
                err_q2g64: err_q2,
                err_q3g32: err_q3,
                s_max,
            });
        }
    }

    let plan_raw = allocate_mixed_experts(
        &sens,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 1.00,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: false,
            pin_super: 2,
            pin_edge_layers: 0,
        },
    )
    .unwrap();
    assert!(plan_raw.total_expert_bytes <= plan_raw.budget_bytes);
    assert_eq!(plan_raw.total_q3, 4);
    assert_eq!(plan_raw.total_q2g64, 16);
    assert_eq!(plan_raw.pinned_super.len(), 2);
    assert_eq!(plan_raw.dtypes[0][0], ExpertDType::Q3G32);
    assert_eq!(plan_raw.dtypes[0][1], ExpertDType::Q3G32);
    assert_eq!(plan_raw.dtypes[1][9], ExpertDType::Q3G32);
    assert_eq!(plan_raw.dtypes[1][8], ExpertDType::Q3G32);

    let plan_ln = allocate_mixed_experts(
        &sens,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 1.00,
            alpha: 0.5,
            layer_normalized: true,
            per_layer: false,
            pin_super: 0,
            pin_edge_layers: 0,
        },
    )
    .unwrap();
    assert!(plan_ln.total_expert_bytes <= plan_ln.budget_bytes);
    assert_eq!(plan_ln.layers[0].q3_count, 2);
    assert_eq!(plan_ln.layers[1].q3_count, 2);
    assert_eq!(plan_ln.dtypes[0][9], ExpertDType::Q3G32);
    assert_eq!(plan_ln.dtypes[1][9], ExpertDType::Q3G32);

    assert!(allocate_mixed_experts(
        &sens,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 0.50,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: false,
            pin_super: 0,
            pin_edge_layers: 0,
        },
    )
    .is_err());

    let plan_tight = allocate_mixed_experts(
        &sens,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 0.93,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: false,
            pin_super: 5,
            pin_edge_layers: 0,
        },
    )
    .unwrap();
    assert!(
        plan_tight.total_expert_bytes <= plan_tight.budget_bytes,
        "pinned super experts exceeded budget: {} > {}",
        plan_tight.total_expert_bytes,
        plan_tight.budget_bytes
    );
    assert_eq!(plan_tight.total_q3, 1);
    assert_eq!(plan_tight.pinned_super.len(), 1);
    assert_eq!(plan_tight.dtypes[0][0], ExpertDType::Q3G32);

    let plan_floor = allocate_mixed_experts(
        &sens,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 0.90,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: false,
            pin_super: 5,
            pin_edge_layers: 0,
        },
    )
    .unwrap();
    assert!(plan_floor.total_expert_bytes <= plan_floor.budget_bytes);
    assert_eq!(plan_floor.total_q3, 0);
    assert_eq!(plan_floor.pinned_super.len(), 0);
}

#[test]
fn mixed_allocator_first_moe_layer_high_budgets_and_pin_edge_layers() {
    let hs = 2048usize;
    let inter = 512usize;
    let first_moe_layer = 1usize;
    let num_layers = 4usize;
    let num_experts = 10usize;

    let mut sens = Vec::new();
    for l in first_moe_layer..num_layers {
        let scale = if l == 2 { 50.0 } else { 1.0 };
        for e in 0..num_experts {
            let is_cold = l == 1 && e == 0;
            sens.push(ExpertSensitivity {
                layer: l,
                expert: e,
                n_fit: if is_cold { 0 } else { 64 },
                sig: if is_cold { 0.0 } else { scale * (e + 1) as f64 * 10.0 },
                err_q2g64: if is_cold { 0.0 } else { scale * (e + 1) as f64 * 4.0 },
                err_q3g32: if is_cold { 0.0 } else { scale * (e + 1) as f64 * 1.0 },
                s_max: if is_cold { 0.0 } else { 1.0 },
            });
        }
    }

    for (budget, exp_q3) in [(1.00, 6usize), (1.15, 15), (1.30, 24), (1.40, 30)] {
        let plan = allocate_mixed_experts_from_layer(
            &sens,
            first_moe_layer,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget,
                alpha: 0.0,
                layer_normalized: false,
                per_layer: false,
                pin_super: 0,
                pin_edge_layers: 0,
            },
        )
        .unwrap();
        assert_eq!(plan.first_moe_layer, 1);
        assert!(plan.dtypes[0].is_empty());
        assert_eq!(plan.layers.len(), 3);
        assert_eq!(plan.layers.iter().map(|s| s.layer).collect::<Vec<_>>(), vec![1, 2, 3]);
        assert!(plan.layer_summary(0).is_none());
        assert_eq!(plan.layer_summary(2).unwrap().layer, 2);
        assert_eq!(plan.total_q3, exp_q3, "budget={budget}");
        assert_eq!(plan.total_q2g64, 30 - exp_q3, "budget={budget}");
        assert!(plan.total_expert_bytes <= plan.budget_bytes);
    }

    let plan_edge = allocate_mixed_experts_from_layer(
        &sens,
        first_moe_layer,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 1.30,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: false,
            pin_super: 0,
            pin_edge_layers: 1,
        },
    )
    .unwrap();
    assert_eq!(plan_edge.layer_summary(1).unwrap().q3_count, 10);
    assert_eq!(plan_edge.layer_summary(3).unwrap().q3_count, 10);
    assert_eq!(plan_edge.layer_summary(2).unwrap().q3_count, 4);
    assert_eq!(plan_edge.total_q3, 24);
}

#[test]
fn trunk_hess_triu_f64_roundtrip_and_fwht_rotation_exact() {
    let cols = 128usize;
    let n_tok = 96usize;
    let mut state = 0x51a7_9921_f00d_beefu64;
    let mut next_f64 = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f64) / ((1u64 << 31) as f64);
        u * 2.0 - 1.0
    };

    let mut x = vec![0.0f64; n_tok * cols];
    for t in 0..n_tok {
        for c in 0..cols {
            let scale = if c == 7 || c == 73 { 18.0 } else { 1.0 };
            x[t * cols + c] = next_f64() * scale;
        }
    }
    let mut h = vec![0.0f64; cols * cols];
    for t in 0..n_tok {
        let row = &x[t * cols..(t + 1) * cols];
        for i in 0..cols {
            for j in 0..cols {
                h[i * cols + j] += row[i] * row[j];
            }
        }
    }
    for v in &mut h {
        *v /= n_tok as f64;
    }

    let tmp_path = std::env::temp_dir().join(format!(
        "aegon_triu_f64_test_{}.triu.f64",
        std::process::id()
    ));
    write_triu_f64_hessian(&tmp_path, &h, cols).unwrap();
    let h_loaded = load_triu_f64_hessian(&tmp_path, cols).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    for i in 0..cols * cols {
        assert_eq!(h_loaded[i].to_bits(), h[i].to_bits());
    }

    let mut h_rot = h_loaded;
    rotate_hessian_fwht_f64(&mut h_rot, cols, 6).unwrap();

    let mut x_rot = x.clone();
    for t in 0..n_tok {
        fwht_inplace_f64(&mut x_rot[t * cols..(t + 1) * cols], 6);
    }
    let mut h_ref = vec![0.0f64; cols * cols];
    for t in 0..n_tok {
        let row = &x_rot[t * cols..(t + 1) * cols];
        for i in 0..cols {
            for j in 0..cols {
                h_ref[i * cols + j] += row[i] * row[j];
            }
        }
    }
    for v in &mut h_ref {
        *v /= n_tok as f64;
    }
    let max_diff = h_rot
        .iter()
        .zip(h_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff < 1e-11,
        "rotate_hessian_fwht_f64 max_diff={max_diff:e} exceeds 1e-11"
    );
}

#[test]
fn compute_hinv_chol_parallel_matches_scalar() {
    let cols = 320usize;
    let mut state = 0x7712_4455_8899_aabb_u64;
    let mut next_f64 = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as f64) / ((1u64 << 31) as f64) - 0.5
    };
    let n_tok = 400usize;
    let mut x = vec![0.0f64; n_tok * cols];
    for v in &mut x {
        *v = next_f64();
    }
    let mut h = vec![0.0f64; cols * cols];
    for t in 0..n_tok {
        let row = &x[t * cols..(t + 1) * cols];
        for i in 0..cols {
            let ri = row[i];
            for j in i..cols {
                h[i * cols + j] += ri * row[j];
            }
        }
    }
    for i in 0..cols {
        h[i * cols + i] /= n_tok as f64;
        for j in (i + 1)..cols {
            let v = h[i * cols + j] / (n_tok as f64);
            h[i * cols + j] = v;
            h[j * cols + i] = v;
        }
    }

    let u_scalar = compute_hinv_chol(&h, cols, GPTQ_DAMP_Q4_TRUNK);
    let u_par = compute_hinv_chol_parallel(&h, cols, GPTQ_DAMP_Q4_TRUNK, 4);
    assert_eq!(u_scalar.len(), u_par.len());
    let max_diff = u_scalar
        .iter()
        .zip(u_par.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "compute_hinv_chol_parallel vs scalar max_diff={max_diff:e}"
    );
}

#[test]
fn gptq_q4_g32_mse_identity_matches_rtn_and_reduces_weighted_mse() {
    use crate::quant::{
        dequantize_row_q4_g32, q4_g32_scales_offset, q4_g32_total_bytes,
        quantize_row_q4_g32_mse,
    };
    let rows = 96usize;
    let cols = 256usize;
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((state >> 33) as f32) / ((1u64 << 31) as f32)) - 0.5
    };

    let mut w_orig = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            w_orig[r * cols + c] = if r == 0 && c < 32 { 0.0 } else { next_f32() * 0.4 };
        }
    }

    let mut id = vec![0.0f32; cols * cols];
    for i in 0..cols {
        id[i * cols + i] = 1.0;
    }
    let sc_off = q4_g32_scales_offset(rows, cols);
    let tot = q4_g32_total_bytes(rows, cols);
    let mut dst_gptq = vec![0u8; tot];
    let mut w_work = w_orig.clone();
    gptq_quantize_q4_g32_mse(&mut w_work, rows, cols, &id, &mut dst_gptq, sc_off, None);

    let mut dst_par = vec![0u8; tot];
    let mut w_work_par = w_orig.clone();
    gptq_quantize_q4_g32_mse_parallel(
        &mut w_work_par,
        rows,
        cols,
        &id,
        &mut dst_par,
        sc_off,
        4,
    );
    assert_eq!(dst_gptq, dst_par, "parallel Q4 GPTQ must be bit-identical");

    let mut dst_rtn = vec![0u8; tot];
    let q_stride = cols / 2;
    let n_groups = cols / 32;
    let s_stride = n_groups * 2;
    {
        let (qs_p, sc_p) = dst_rtn.split_at_mut(sc_off);
        let mut sc_tmp = vec![0u16; n_groups];
        for r in 0..rows {
            quantize_row_q4_g32_mse(
                &w_orig[r * cols..(r + 1) * cols],
                &mut qs_p[r * q_stride..(r + 1) * q_stride],
                &mut sc_tmp,
            );
            for (g, &h) in sc_tmp.iter().enumerate() {
                sc_p[r * s_stride + g * 2..r * s_stride + g * 2 + 2]
                    .copy_from_slice(&h.to_le_bytes());
            }
        }
    }
    assert_eq!(dst_gptq, dst_rtn, "Q4 GPTQ with U=I must match RTN bit-for-bit");

    let n_tok = 512usize;
    let mut x = vec![0.0f32; n_tok * cols];
    for t in 0..n_tok {
        let z0 = next_f32() * 6.0;
        let z1 = next_f32() * 4.0;
        for c in 0..cols {
            let corr = if c % 4 == 0 { z0 } else if c % 4 == 1 { z1 } else { 0.0 };
            x[t * cols + c] = corr + next_f32() * 0.5;
        }
    }
    let mut h = vec![0.0f64; cols * cols];
    for t in 0..n_tok {
        let xt = &x[t * cols..(t + 1) * cols];
        for i in 0..cols {
            let xi = xt[i] as f64;
            for j in i..cols {
                h[i * cols + j] += xi * (xt[j] as f64);
            }
        }
    }
    for i in 0..cols {
        h[i * cols + i] /= n_tok as f64;
        for j in (i + 1)..cols {
            let v = h[i * cols + j] / (n_tok as f64);
            h[i * cols + j] = v;
            h[j * cols + i] = v;
        }
    }
    let u = compute_hinv_chol(&h, cols, GPTQ_DAMP_Q4_TRUNK);
    let mut w_g = w_orig.clone();
    let mut w_deq_g = vec![0.0f32; rows * cols];
    gptq_quantize_q4_g32_mse(
        &mut w_g,
        rows,
        cols,
        &u,
        &mut dst_gptq,
        sc_off,
        Some(&mut w_deq_g),
    );

    let (qs_p, sc_p) = dst_gptq.split_at(sc_off);
    let mut row_deq = vec![0.0f32; cols];
    for r in 0..rows {
        dequantize_row_q4_g32(
            &qs_p[r * q_stride..(r + 1) * q_stride],
            &sc_p[r * s_stride..(r + 1) * s_stride],
            &mut row_deq,
        );
        for c in 0..cols {
            assert_eq!(row_deq[c].to_bits(), w_deq_g[r * cols + c].to_bits());
        }
    }

    let (qs_r, sc_r) = dst_rtn.split_at(sc_off);
    let mut mse_rtn = 0.0f64;
    let mut mse_gptq = 0.0f64;
    for r in 0..rows {
        dequantize_row_q4_g32(
            &qs_r[r * q_stride..(r + 1) * q_stride],
            &sc_r[r * s_stride..(r + 1) * s_stride],
            &mut row_deq,
        );
        for t in 0..n_tok {
            let xt = &x[t * cols..(t + 1) * cols];
            let mut er = 0.0f64;
            let mut eg = 0.0f64;
            for c in 0..cols {
                let xv = xt[c] as f64;
                let wv = w_orig[r * cols + c] as f64;
                er += (wv - row_deq[c] as f64) * xv;
                eg += (wv - w_deq_g[r * cols + c] as f64) * xv;
            }
            mse_rtn += er * er;
            mse_gptq += eg * eg;
        }
    }
    assert!(
        mse_gptq < mse_rtn * 0.75,
        "expected Q4 GPTQ ({mse_gptq:.3e}) << RTN ({mse_rtn:.3e})"
    );
}

#[test]
fn trunk_hess_factorization_rejects_bad_and_reports_escalated_damping() {
    let cols = 64usize;
    let dir = std::env::temp_dir().join(format!(
        "aegon_trunk_hess_err_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("meta.txt"),
        "version=1\nformat=triu_f64_le\nmodel=test\ntokens=100\ndocs=1\nlayers=1\nfirst_moe_layer=1\nhidden=64\nattn_o_cols=64\ndense_inter=64\nshared_inter=0\n",
    )
    .unwrap();
    let th = TrunkHessDir::open(&dir).unwrap();

    let p_zero = dir.join("zero.triu.f64");
    write_triu_f64_hessian(&p_zero, &vec![0.0f64; cols * cols], cols).unwrap();
    let err_zero = th
        .load_hinv_chol(&p_zero, cols, 6, GPTQ_DAMP_Q4_TRUNK, 2)
        .unwrap_err();
    assert!(
        err_zero.contains("zero.triu.f64"),
        "error must name Hessian file: {err_zero}"
    );

    let p_nan = dir.join("nan.triu.f64");
    let mut h_nan = vec![0.0f64; cols * cols];
    for i in 0..cols {
        h_nan[i * cols + i] = 1.0;
    }
    h_nan[3 * cols + 5] = f64::NAN;
    h_nan[5 * cols + 3] = f64::NAN;
    write_triu_f64_hessian(&p_nan, &h_nan, cols).unwrap();
    let err_nan = th
        .load_hinv_chol(&p_nan, cols, 0, GPTQ_DAMP_Q4_TRUNK, 2)
        .unwrap_err();
    assert!(
        err_nan.contains("nan.triu.f64"),
        "error must name Hessian file: {err_nan}"
    );

    let p_fail = dir.join("indef_fail.triu.f64");
    let mut h_fail = vec![0.0f64; cols * cols];
    for i in 0..cols {
        h_fail[i * cols + i] = 1.0;
    }
    h_fail[1] = 1000.0;
    h_fail[cols] = 1000.0;
    write_triu_f64_hessian(&p_fail, &h_fail, cols).unwrap();
    let err_fail = th
        .load_hinv_chol(&p_fail, cols, 0, GPTQ_DAMP_Q4_TRUNK, 2)
        .unwrap_err();
    assert!(
        err_fail.contains("indef_fail.triu.f64"),
        "error must name Hessian file: {err_fail}"
    );

    let p_esc = dir.join("escalated.triu.f64");
    let mut h_esc = vec![0.0f64; cols * cols];
    for i in 0..cols {
        h_esc[i * cols + i] = 1.0;
    }
    h_esc[1] = 1.02;
    h_esc[cols] = 1.02;
    write_triu_f64_hessian(&p_esc, &h_esc, cols).unwrap();
    let (u_esc, mult) = th
        .load_hinv_chol_with_mult(&p_esc, cols, 0, GPTQ_DAMP_Q4_TRUNK, 2)
        .unwrap();
    assert_eq!(u_esc.len(), cols * cols);
    assert!(mult > 1.0, "expected escalated damping mult > 1.0, got {mult}");
    let u_esc2 = th
        .load_hinv_chol(&p_esc, cols, 0, GPTQ_DAMP_Q4_TRUNK, 2)
        .unwrap();
    assert_eq!(u_esc, u_esc2);

    let u_id = compute_hinv_chol(&vec![0.0f64; cols * cols], cols, GPTQ_DAMP_GATE_UP);
    for i in 0..cols {
        for j in 0..cols {
            assert_eq!(u_id[i * cols + j], if i == j { 1.0 } else { 0.0 });
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mixed_allocator_per_layer_equal_counts_remainder_ties_and_conflicts() {
    let hs = 2048usize;
    let inter = 512usize;
    let first_moe_layer = 1usize;
    let num_layers = 4usize;
    let num_experts = 10usize;

    let mut sens = Vec::new();
    for l in first_moe_layer..num_layers {
        let l_scale = match l {
            1 => 1.0,
            2 => 50.0,
            _ => 1000.0,
        };
        for e in 0..num_experts {
            let rank_val = match e {
                4 | 5 => 50.0,
                9 => 100.0,
                8 => 90.0,
                7 => 80.0,
                _ => (e + 1) as f64,
            };
            sens.push(ExpertSensitivity {
                layer: l,
                expert: e,
                n_fit: 64,
                sig: l_scale * 100.0,
                err_q2g64: l_scale * rank_val * 2.0,
                err_q3g32: l_scale * rank_val,
                s_max: if l == 3 && e == 0 { 99.0 } else { 1.0 },
            });
        }
    }

    let cfg_eq = MixedAllocConfig {
        budget: 1.10,
        alpha: 0.5,
        layer_normalized: false,
        per_layer: true,
        pin_super: 0,
        pin_edge_layers: 0,
    };
    let p_eq = allocate_mixed_experts_from_layer(
        &sens,
        first_moe_layer,
        num_layers,
        num_experts,
        hs,
        inter,
        cfg_eq,
    )
    .unwrap();
    assert!(p_eq.total_expert_bytes <= p_eq.budget_bytes);
    assert_eq!(p_eq.total_q3, 12);
    for l in first_moe_layer..num_layers {
        assert_eq!(p_eq.layer_summary(l).unwrap().q3_count, 4);
        assert_eq!(p_eq.dtypes[l][9], ExpertDType::Q3G32);
        assert_eq!(p_eq.dtypes[l][8], ExpertDType::Q3G32);
        assert_eq!(p_eq.dtypes[l][7], ExpertDType::Q3G32);
        assert_eq!(p_eq.dtypes[l][4], ExpertDType::Q3G32, "tie must pick lower expert id 4");
        assert_eq!(p_eq.dtypes[l][5], ExpertDType::Q2G64, "tie loser 5 must stay Q2_G64");
    }

    let mut sens_rev = sens.clone();
    sens_rev.reverse();
    let p_eq_rev = allocate_mixed_experts_from_layer(
        &sens_rev,
        first_moe_layer,
        num_layers,
        num_experts,
        hs,
        inter,
        cfg_eq,
    )
    .unwrap();
    assert_eq!(p_eq.dtypes, p_eq_rev.dtypes);
    assert_eq!(p_eq.total_expert_bytes, p_eq_rev.total_expert_bytes);

    let p_rem = allocate_mixed_experts_from_layer(
        &sens,
        first_moe_layer,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 0.90 + 11.0 / 60.0 + 1e-6,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: true,
            pin_super: 0,
            pin_edge_layers: 0,
        },
    )
    .unwrap();
    assert!(p_rem.total_expert_bytes <= p_rem.budget_bytes);
    assert_eq!(p_rem.total_q3, 11);
    assert_eq!(p_rem.layer_summary(1).unwrap().q3_count, 4);
    assert_eq!(p_rem.layer_summary(2).unwrap().q3_count, 4);
    assert_eq!(p_rem.layer_summary(3).unwrap().q3_count, 3);

    let mut sens_15b = Vec::with_capacity(27 * 160);
    for l in 1..28usize {
        for e in 0..160usize {
            sens_15b.push(ExpertSensitivity {
                layer: l,
                expert: e,
                n_fit: 32,
                sig: (l as f64) * 10.0,
                err_q2g64: (l as f64) * ((e + 1) as f64) * 2.0,
                err_q3g32: (l as f64) * ((e + 1) as f64),
                s_max: if l == 27 && e < 20 { 50.0 } else { 1.0 },
            });
        }
    }
    let p_15b = allocate_mixed_experts_from_layer(
        &sens_15b,
        1,
        28,
        160,
        2048,
        512,
        MixedAllocConfig {
            budget: 1.215,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: true,
            pin_super: 20,
            pin_edge_layers: 0,
        },
    )
    .unwrap();
    assert!(p_15b.total_expert_bytes <= p_15b.budget_bytes);
    assert_eq!(p_15b.total_q3, 2721);
    for l in 1..=21 {
        assert_eq!(p_15b.layer_summary(l).unwrap().q3_count, 101, "layer {l}");
    }
    for l in 22..=27 {
        assert_eq!(p_15b.layer_summary(l).unwrap().q3_count, 100, "layer {l}");
    }
    let p_floor = allocate_mixed_experts_from_layer(
        &sens_15b,
        1,
        28,
        160,
        2048,
        512,
        MixedAllocConfig {
            budget: 0.90,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: true,
            pin_super: 20,
            pin_edge_layers: 0,
        },
    )
    .unwrap();
    assert!(p_floor.total_expert_bytes <= p_floor.budget_bytes);
    assert_eq!(p_floor.total_q3, 0);

    assert!(allocate_mixed_experts_from_layer(
        &sens,
        first_moe_layer,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 1.10,
            alpha: 0.5,
            layer_normalized: true,
            per_layer: true,
            pin_super: 0,
            pin_edge_layers: 0,
        },
    )
    .is_err());
    assert!(allocate_mixed_experts_from_layer(
        &sens,
        first_moe_layer,
        num_layers,
        num_experts,
        hs,
        inter,
        MixedAllocConfig {
            budget: 1.10,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: true,
            pin_super: 0,
            pin_edge_layers: 1,
        },
    )
    .is_err());
}
