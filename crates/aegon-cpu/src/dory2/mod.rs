mod model;
mod session;

pub use aegon_core::dory2::Dory2KvMode;
pub use model::Dory2CpuModel;
pub use session::{Dory2CpuSession, Dory2CpuSnapshot};

use aegon_core::gguf::GgmlType;
use aegon_core::quant::{fwht_inplace, quantize_act_q8_g32};
use aegon_core::weights::TensorView;

use crate::kernels::gemv_view_pool;
use crate::pool::CpuPool;

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub(crate) fn view_dims(view: TensorView<'_>) -> (usize, usize) {
    match view {
        TensorView::AegonQ4Soa { rows, cols, .. }
        | TensorView::AegonQ4RowPacked { rows, cols, .. }
        | TensorView::AegonQ8RowPacked { rows, cols, .. }
        | TensorView::AegonQ3Soa { rows, cols, .. }
        | TensorView::AegonQ2G32Soa { rows, cols, .. }
        | TensorView::AegonQ2G64Soa { rows, cols, .. }
        | TensorView::AegonFitq { rows, cols, .. }
        | TensorView::Gguf { rows, cols, .. } => (rows, cols),
    }
}

#[inline]
pub(crate) fn view_needs_q8(view: TensorView<'_>) -> bool {
    !matches!(
        view,
        TensorView::AegonFitq { .. }
            | TensorView::Gguf {
                ggml_type: GgmlType::F32 | GgmlType::F16 | GgmlType::BF16,
                ..
            }
    )
}

pub(crate) struct ActScratch {
    pub rot_buf: Vec<f32>,
    pub act_q: Vec<i8>,
    pub act_sc: Vec<f32>,
    pub act_sum: Vec<i32>,
}

impl ActScratch {
    pub(crate) fn new(max_k: usize) -> Self {
        Self {
            rot_buf: vec![0.0f32; max_k],
            act_q: vec![0i8; max_k],
            act_sc: vec![0.0f32; max_k / 32],
            act_sum: vec![0i32; max_k / 32],
        }
    }
}

#[inline]
pub(crate) fn linear_view_pool(
    pool: &CpuPool,
    view: TensorView<'_>,
    had_log2: u32,
    x: &[f32],
    act: &mut ActScratch,
    out: &mut [f32],
) {
    let cols = x.len();
    let x_use = if had_log2 > 0 {
        let r = &mut act.rot_buf[..cols];
        r.copy_from_slice(x);
        fwht_inplace(r, had_log2);
        &act.rot_buf[..cols]
    } else {
        x
    };
    if view_needs_q8(view) {
        let ng = cols / 32;
        quantize_act_q8_g32(
            x_use,
            &mut act.act_q[..cols],
            &mut act.act_sc[..ng],
            &mut act.act_sum[..ng],
        );
    }
    gemv_view_pool(
        pool,
        view,
        x_use,
        &act.act_q[..cols],
        &act.act_sc[..cols / 32],
        &act.act_sum[..cols / 32],
        out,
    );
}

#[inline]
pub fn gdp_key_head_for_value_head(
    value_head: usize,
    value_heads: usize,
    key_heads: usize,
) -> usize {
    debug_assert!(value_head < value_heads);
    debug_assert!(key_heads > 0 && value_heads.is_multiple_of(key_heads));
    value_head / (value_heads / key_heads)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gdp_recurrence_step<F>(
    v_in: &[f32],
    k_in: &[f32],
    q_in: &[f32],
    beta_in: &[f32],
    decay: &[f32],
    writes: usize,
    hv: usize,
    dv: usize,
    hk: usize,
    dk: usize,
    s_mat: &mut [f32],
    out: &mut [f32],
    key_head_fn: F,
) where
    F: Fn(usize) -> usize,
{
    let vd = hv * dv;
    let kd = hk * dk;
    debug_assert_eq!(v_in.len(), writes * vd);
    debug_assert_eq!(k_in.len(), writes * kd);
    debug_assert_eq!(q_in.len(), kd);
    debug_assert_eq!(beta_in.len(), writes * hv);
    debug_assert_eq!(decay.len(), hv);
    debug_assert_eq!(s_mat.len(), hv * dv * dk);
    debug_assert_eq!(out.len(), vd);

    for h in 0..hv {
        let kh = key_head_fn(h);
        debug_assert!(kh < hk);
        let s_head = &mut s_mat[h * dv * dk..(h + 1) * dv * dk];
        let dec = decay[h];
        for sv in s_head.iter_mut() {
            *sv *= dec;
        }
        for s in 0..writes {
            let ks = &k_in[s * kd + kh * dk..s * kd + (kh + 1) * dk];
            let vs = &v_in[s * vd + h * dv..s * vd + (h + 1) * dv];
            let beta = sigmoid(beta_in[s * hv + h]);
            for r in 0..dv {
                let row = &mut s_head[r * dk..(r + 1) * dk];
                let mut pred = 0.0f32;
                for c in 0..dk {
                    pred += row[c] * ks[c];
                }
                let d = (vs[r] - pred) * beta;
                for c in 0..dk {
                    row[c] += d * ks[c];
                }
            }
        }
        let qh = &q_in[kh * dk..(kh + 1) * dk];
        let out_h = &mut out[h * dv..(h + 1) * dv];
        for r in 0..dv {
            let row = &s_head[r * dk..(r + 1) * dk];
            let mut acc = 0.0f32;
            for c in 0..dk {
                acc += row[c] * qh[c];
            }
            out_h[r] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdp_head_mapping_blocks_not_modulo() {
        let (hv, dv, hk, dk, writes) = (8usize, 4usize, 2usize, 4usize, 3usize);
        let expected_map = [0usize, 0, 0, 0, 1, 1, 1, 1];
        for (h, &exp) in expected_map.iter().enumerate() {
            assert_eq!(gdp_key_head_for_value_head(h, hv, hk), exp);
        }

        let mut v_in = vec![0.0f32; writes * hv * dv];
        let mut k_in = vec![0.0f32; writes * hk * dk];
        let mut q_in = vec![0.0f32; hk * dk];
        let beta_in = vec![0.8f32; writes * hv];
        let decay = vec![0.9f32; hv];
        for s in 0..writes {
            for h in 0..hv {
                for r in 0..dv {
                    v_in[(s * hv + h) * dv + r] = ((s + 1) * (h + 1) + r) as f32 * 0.1;
                }
            }
            k_in[s * hk * dk + s % dk] = 1.0;
            k_in[s * hk * dk + dk + (s + 2) % dk] = -0.7;
        }
        q_in[0] = 1.0;
        q_in[dk + 2] = 1.0;

        let mut s_block = vec![0.0f32; hv * dv * dk];
        let mut out_block = vec![0.0f32; hv * dv];
        gdp_recurrence_step(
            &v_in,
            &k_in,
            &q_in,
            &beta_in,
            &decay,
            writes,
            hv,
            dv,
            hk,
            dk,
            &mut s_block,
            &mut out_block,
            |h| gdp_key_head_for_value_head(h, hv, hk),
        );

        let mut s_mod = vec![0.0f32; hv * dv * dk];
        let mut out_mod = vec![0.0f32; hv * dv];
        gdp_recurrence_step(
            &v_in,
            &k_in,
            &q_in,
            &beta_in,
            &decay,
            writes,
            hv,
            dv,
            hk,
            dk,
            &mut s_mod,
            &mut out_mod,
            |h| h % hk,
        );

        let mut expected = vec![0.0f32; hv * dv];
        for h in 0..hv {
            let kh = h / (hv / hk);
            let mut s_ref = vec![0.0f32; dv * dk];
            for s in 0..writes {
                let ks = &k_in[s * hk * dk + kh * dk..s * hk * dk + (kh + 1) * dk];
                let vs = &v_in[(s * hv + h) * dv..(s * hv + h + 1) * dv];
                let beta = sigmoid(beta_in[s * hv + h]);
                for r in 0..dv {
                    let mut pred = 0.0f32;
                    for c in 0..dk {
                        pred += s_ref[r * dk + c] * ks[c];
                    }
                    let d = (vs[r] - pred) * beta;
                    for c in 0..dk {
                        s_ref[r * dk + c] += d * ks[c];
                    }
                }
            }
            let qh = &q_in[kh * dk..(kh + 1) * dk];
            for r in 0..dv {
                let mut acc = 0.0f32;
                for c in 0..dk {
                    acc += s_ref[r * dk + c] * qh[c];
                }
                expected[h * dv + r] = acc;
            }
        }

        let max_err = |got: &[f32]| -> f32 {
            got.iter()
                .zip(expected.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        let err_block = max_err(&out_block);
        let err_mod = max_err(&out_mod);
        assert!(err_block < 1e-6, "block head mapping error {err_block}");
        assert!(
            err_mod > 0.1,
            "swapping h / ratio for h % key_heads must fail the reference check (err={err_mod})"
        );
    }
}
