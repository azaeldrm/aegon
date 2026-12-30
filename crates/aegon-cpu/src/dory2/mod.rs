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

    fn rng_u32(state: &mut u64) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 16) as u32
    }

    fn rng_f32(state: &mut u64) -> f32 {
        ((rng_u32(state) & 0x00FF_FFFF) as f32 / 8_388_608.0) - 1.0
    }

    fn sign_words(n: usize, state: &mut u64) -> Vec<u32> {
        let nw = n.div_ceil(32);
        let mut out = vec![0u32; nw];
        for (i, w) in out.iter_mut().enumerate() {
            let mut v = rng_u32(state);
            if i + 1 == nw && (n & 31) != 0 {
                v &= (1u32 << (n & 31)) - 1;
            }
            *w = v;
        }
        out
    }

    fn make_fitq_pair(
        rows: usize,
        cols: usize,
        code_name: &str,
        rot_in: usize,
        rot_out: usize,
        rng: &mut u64,
    ) -> (Vec<u8>, Vec<u8>) {
        use aegon_core::fitq::{
            FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, dequantize_fitq_matrix_f32,
            fitq_code_by_name, pack_fitq_matrix_record,
        };
        let s_row: Vec<f32> = if code_name == "plain8" {
            (0..rows).map(|r| 0.001 + 0.00002 * (r as f32)).collect()
        } else {
            (0..rows).map(|r| 0.01 + 0.0003 * (r as f32)).collect()
        };
        let in_sw = if rot_in > 1 {
            Some(sign_words(cols, rng))
        } else {
            None
        };
        let out_sw = if rot_out > 1 {
            Some(sign_words(rows, rng))
        } else {
            None
        };
        let (code_id, unit, streams_raw) = if code_name == "plain8" {
            let raw: Vec<u8> = (0..rows * cols)
                .map(|_| (rng_u32(rng) & 0xFF) as u8)
                .collect();
            (FITQ_PLAIN8_CODE_ID, 1.0f32, raw)
        } else {
            let spec = fitq_code_by_name(code_name).unwrap();
            let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
            let words: Vec<u32> = (0..nw).map(|_| rng_u32(rng)).collect();
            let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            (spec.id, spec.default_unit, raw)
        };
        let (rec, _) = pack_fitq_matrix_record(
            rows,
            cols,
            &FitqMatrixPackInput {
                code_id,
                rot_in,
                rot_out,
                unit,
                streams_or_u8: &streams_raw,
                s_row: &s_row,
                out_signs_words: out_sw.as_deref(),
                in_signs_words: in_sw.as_deref(),
            },
        )
        .unwrap();
        let w_deq = dequantize_fitq_matrix_f32(&rec).unwrap();
        let w_f32: Vec<u8> = w_deq.iter().flat_map(|v| v.to_le_bytes()).collect();
        (rec, w_f32)
    }

    fn make_f32_vec_scaled(n: usize, scale: f32, rng: &mut u64) -> Vec<u8> {
        (0..n)
            .flat_map(|_| (rng_f32(rng) * scale).to_le_bytes())
            .collect()
    }

    fn make_q4_rowpacked(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
        let stride = aegon_core::quant::q4_row_stride_bytes(cols);
        let mut out = vec![0u8; rows * stride];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for v in &mut row {
                *v = rng_f32(rng) * 0.08;
            }
            aegon_core::quant::quantize_row_packed_q4_g32(&row, &mut out[r * stride..(r + 1) * stride]);
        }
        out
    }

    fn make_q4_soa(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
        let sc_off = aegon_core::quant::q4_g32_scales_offset(rows, cols);
        let mut out = vec![0u8; aegon_core::quant::q4_g32_total_bytes(rows, cols)];
        let q_stride = cols / 2;
        let ng = cols / 32;
        let s_stride = ng * 2;
        let mut row = vec![0.0f32; cols];
        let mut sc = vec![0u16; ng];
        for r in 0..rows {
            for v in &mut row {
                *v = rng_f32(rng) * 0.08;
            }
            aegon_core::quant::quantize_row_q4_g32(
                &row,
                &mut out[r * q_stride..(r + 1) * q_stride],
                &mut sc,
            );
            let dst = &mut out[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
            for (g, &h) in sc.iter().enumerate() {
                dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        out
    }

    fn cosine_and_argmax(a: &[f32], b: &[f32]) -> (f64, usize, usize, f32) {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        let mut max_err = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            max_err = max_err.max((x - y).abs());
        }
        let cos = dot / (na * nb).sqrt().max(1e-12);
        let am = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|p, q| p.1.total_cmp(q.1))
                .unwrap()
                .0
        };
        (cos, am(a), am(b), max_err)
    }

    #[test]
    fn dory2_dense_fitq_cpu_forward_parity() {
        use aegon_core::dory2::{Dory2Config, Dory2LayerKind, Dory2Region};
        use aegon_core::format::{AegonWriter, ArchId, DType};
        use aegon_core::tokenizer::{AegonTokenizer, PreTokenizer};
        use aegon_core::weights::WeightSource;
        use std::sync::Arc;

        let vocab = 32usize;
        let hs = 64usize;
        let inter = 128usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let hd = 32usize;
        let rank = 32usize;
        let cfg = Dory2Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            gdp_value_heads: 4,
            gdp_value_dim: 16,
            gdp_key_heads: 2,
            gdp_key_dim: 16,
            gdp_writes: 3,
            conv_kernel: 4,
            n_input_layers: 2,
            n_recurrent_layers: 2,
            n_output_layers: 2,
            adapter_rank: rank,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 64,
            layer_kinds: vec![
                Dory2LayerKind::Gdp,
                Dory2LayerKind::Attention,
                Dory2LayerKind::Gdp,
                Dory2LayerKind::Mlp,
                Dory2LayerKind::Attention,
                Dory2LayerKind::Mlp,
            ],
            max_loops: 3,
            default_loops: 2,
            eos_token_ids: vec![2],
        };
        cfg.validate().unwrap();
        let cond_rows = cfg.cond_rows();
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let vd = cfg.gdp_value_total();
        let conv_ch = cfg.conv_channels();
        let gdp_in_rows = cfg.gdp_in_rows();
        assert_eq!(gdp_in_rows % 16, 0);

        let tok_bytes = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 2,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: PreTokenizer::ByteLevelGpt2,
        }
        .to_bytes();

        let pid = std::process::id();
        let fitq_path = std::env::temp_dir().join(format!("aegon_dory2_fitq_{pid}.aegon"));
        let ref_path = std::env::temp_dir().join(format!("aegon_dory2_ref_{pid}.aegon"));
        let cfg_json = cfg.to_json_bytes();
        let mut wr_fitq =
            AegonWriter::create(&fitq_path, ArchId::Dory2, &cfg_json, &tok_bytes).unwrap();
        let mut wr_ref =
            AegonWriter::create(&ref_path, ArchId::Dory2, &cfg_json, &tok_bytes).unwrap();

        let mut rng = 0xD022_F170_0001u64;
        let put_both_f32 = |wf: &mut AegonWriter, wr: &mut AegonWriter, name: &str, sh: &[u64], data: &[u8]| {
            wf.add_tensor(name, DType::F32, sh, data).unwrap();
            wr.add_tensor(name, DType::F32, sh, data).unwrap();
        };

        let emb = make_q4_rowpacked(vocab, hs, &mut rng);
        let head = make_q4_soa(vocab, hs, &mut rng);
        wr_fitq.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &emb).unwrap();
        wr_ref.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &emb).unwrap();
        wr_fitq.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &head).unwrap();
        wr_ref.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &head).unwrap();

        let ones_hs: Vec<u8> = (0..hs).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        put_both_f32(&mut wr_fitq, &mut wr_ref, "output_norm.weight", &[hs as u64], &ones_hs);
        put_both_f32(&mut wr_fitq, &mut wr_ref, "loop.entry_norm.weight", &[hs as u64], &ones_hs);
        put_both_f32(&mut wr_fitq, &mut wr_ref, "loop.base_alpha", &[hs as u64], &make_f32_vec_scaled(hs, 0.5, &mut rng));
        put_both_f32(&mut wr_fitq, &mut wr_ref, "loop.entry_gamma", &[cond_rows as u64, hs as u64], &make_f32_vec_scaled(cond_rows * hs, 0.1, &mut rng));
        put_both_f32(&mut wr_fitq, &mut wr_ref, "loop.entry_beta", &[cond_rows as u64, hs as u64], &make_f32_vec_scaled(cond_rows * hs, 0.1, &mut rng));
        put_both_f32(&mut wr_fitq, &mut wr_ref, "loop.input_mix", &[cond_rows as u64, hs as u64], &make_f32_vec_scaled(cond_rows * hs, 0.2, &mut rng));
        put_both_f32(&mut wr_fitq, &mut wr_ref, "loop.exit_gate", &[cond_rows as u64, hs as u64], &make_f32_vec_scaled(cond_rows * hs, 0.1, &mut rng));
        put_both_f32(&mut wr_fitq, &mut wr_ref, "loop.state_proj.bias", &[hs as u64], &make_f32_vec_scaled(hs, 0.1, &mut rng));

        let code_specs: [(&str, usize, usize); 6] = [
            ("fq2p5", 64, 1),
            ("fq2p5", 64, 32),
            ("fq4", 32, 1),
            ("fq4", 32, 32),
            ("plain8", 1, 1),
            ("plain8", 32, 32),
        ];
        let mut spec_idx = 0usize;
        let mut add_fitq = |wf: &mut AegonWriter, wr: &mut AegonWriter, name: &str, r: usize, c: usize, rng: &mut u64| {
            let (cn, ri, ro) = code_specs[spec_idx % code_specs.len()];
            spec_idx += 1;
            let ri = if ri <= c && c.is_multiple_of(ri) { ri } else { 1 };
            let ro = if ro <= r && r.is_multiple_of(ro) { ro } else { 1 };
            let (fb, rb) = make_fitq_pair(r, c, cn, ri, ro, rng);
            wf.add_tensor_with_flags(name, DType::Fitq, &[r as u64, c as u64], 0, &fb).unwrap();
            wr.add_tensor(name, DType::F32, &[r as u64, c as u64], &rb).unwrap();
        };

        add_fitq(&mut wr_fitq, &mut wr_ref, "loop.state_proj.weight", hs, hs, &mut rng);

        for l in 0..cfg.num_layers() {
            let p = format!("blk.{l}");
            put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.norm.weight"), &[hs as u64], &ones_hs);
            if cfg.region(l) != Dory2Region::Input {
                let rows = if cfg.region(l) == Dory2Region::Recurrent {
                    cond_rows
                } else {
                    cfg.max_loops
                };
                put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.loop_gamma"), &[rows as u64, hs as u64], &make_f32_vec_scaled(rows * hs, 0.1, &mut rng));
                put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.loop_beta"), &[rows as u64, hs as u64], &make_f32_vec_scaled(rows * hs, 0.1, &mut rng));
                put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.loop_gate"), &[rows as u64, hs as u64], &make_f32_vec_scaled(rows * hs, 0.1, &mut rng));
                put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.loop_adapter_gate"), &[rows as u64, rank as u64], &make_f32_vec_scaled(rows * rank, 0.2, &mut rng));
                add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.loop_down.weight"), rank, hs, &mut rng);
                add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.loop_up.weight"), hs, rank, &mut rng);
            }
            match cfg.layer_kinds[l] {
                Dory2LayerKind::Gdp => {
                    put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.gdp_conv.weight"), &[conv_ch as u64, cfg.conv_kernel as u64], &make_f32_vec_scaled(conv_ch * cfg.conv_kernel, 0.15, &mut rng));
                    put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.gdp_a_log"), &[cfg.gdp_value_heads as u64], &make_f32_vec_scaled(cfg.gdp_value_heads, 0.5, &mut rng));
                    put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.gdp_dt_bias"), &[cfg.gdp_value_heads as u64], &make_f32_vec_scaled(cfg.gdp_value_heads, 0.2, &mut rng));
                    let ones_vd: Vec<u8> = (0..vd).flat_map(|_| 1.0f32.to_le_bytes()).collect();
                    put_both_f32(&mut wr_fitq, &mut wr_ref, &format!("{p}.gdp_norm.weight"), &[vd as u64], &ones_vd);
                    add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.gdp_in.weight"), gdp_in_rows, hs, &mut rng);
                    add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.gdp_out.weight"), hs, vd, &mut rng);
                }
                Dory2LayerKind::Attention => {
                    add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.attn_q.weight"), q_dim, hs, &mut rng);
                    add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.attn_k.weight"), kv_dim, hs, &mut rng);
                    add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.attn_v.weight"), kv_dim, hs, &mut rng);
                    add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.attn_output.weight"), hs, q_dim, &mut rng);
                }
                Dory2LayerKind::Mlp => {
                    add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.ffn_up.weight"), inter, hs, &mut rng);
                    add_fitq(&mut wr_fitq, &mut wr_ref, &format!("{p}.ffn_down.weight"), hs, inter, &mut rng);
                }
            }
        }
        wr_fitq.finish().unwrap();
        wr_ref.finish().unwrap();

        let m_fitq = Arc::new(Dory2CpuModel::load(WeightSource::open(&fitq_path).unwrap()).unwrap());
        let m_ref = Arc::new(Dory2CpuModel::load(WeightSource::open(&ref_path).unwrap()).unwrap());
        let _ = std::fs::remove_file(&fitq_path);
        let _ = std::fs::remove_file(&ref_path);

        for loops in [2usize, 3] {
            for kv_mode in [Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
                let mut s_fitq =
                    Dory2CpuSession::with_options(Arc::clone(&m_fitq), 32, 2, loops, kv_mode).unwrap();
                let mut s_ref =
                    Dory2CpuSession::with_options(Arc::clone(&m_ref), 32, 2, loops, kv_mode).unwrap();

                let prompt = [1u32, 5, 11, 19];
                s_fitq.prefill_tokens(&prompt).unwrap();
                s_ref.prefill_tokens(&prompt).unwrap();
                let (cos, am_f, am_r, err) = cosine_and_argmax(&s_fitq.logits, &s_ref.logits);
                assert!(cos > 0.9999, "loops={loops} mode={kv_mode:?} prefill cos={cos} err={err}");
                assert_eq!(am_f, am_r, "loops={loops} mode={kv_mode:?} prefill argmax");

                for &tok in &[3u32, 9, 15] {
                    s_fitq.forward_token(tok, true).unwrap();
                    s_ref.forward_token(tok, true).unwrap();
                    let (cos, am_f, am_r, err) = cosine_and_argmax(&s_fitq.logits, &s_ref.logits);
                    assert!(cos > 0.9999, "loops={loops} mode={kv_mode:?} decode tok={tok} cos={cos} err={err}");
                    assert_eq!(am_f, am_r, "loops={loops} mode={kv_mode:?} decode tok={tok} argmax");
                }

                s_fitq.reset();
                s_ref.reset();
                let all_f = s_fitq.prefill_tokens_all_logits(&prompt).unwrap();
                let all_r = s_ref.prefill_tokens_all_logits(&prompt).unwrap();
                for t in 0..prompt.len() {
                    let (cos, am_f, am_r, err) = cosine_and_argmax(
                        &all_f[t * vocab..(t + 1) * vocab],
                        &all_r[t * vocab..(t + 1) * vocab],
                    );
                    assert!(cos > 0.9999, "loops={loops} mode={kv_mode:?} all_logits row={t} cos={cos} err={err}");
                    assert_eq!(am_f, am_r, "loops={loops} mode={kv_mode:?} all_logits row={t} argmax");
                }
            }
        }
    }
}
