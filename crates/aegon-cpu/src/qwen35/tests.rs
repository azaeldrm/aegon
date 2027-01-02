use super::*;
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::quant::{q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes, quantize_row_packed_q4_g32, quantize_row_q4_g32};

fn make_q4_soa(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    let sc_off = q4_g32_scales_offset(rows, cols);
    let total = q4_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let q_stride = cols / 2;
    let ng = cols / 32;
    let s_stride = ng * 2;
    let mut f32_row = vec![0.0f32; cols];
    let mut sc = vec![0u16; ng];
    for r in 0..rows {
        for c in 0..cols {
            f32_row[c] = ((((r * 31 + c * 17 + seed) % 29) as f32) - 14.0) * 0.03;
        }
        quantize_row_q4_g32(
            &f32_row,
            &mut out[r * q_stride..(r + 1) * q_stride],
            &mut sc,
        );
        let dst_sc = &mut out[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
        for (g, &h) in sc.iter().enumerate() {
            dst_sc[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    out
}

fn make_q4_rowpacked(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    let stride = q4_row_stride_bytes(cols);
    let mut out = vec![0u8; rows * stride];
    let mut f32_row = vec![0.0f32; cols];
    for r in 0..rows {
        for c in 0..cols {
            f32_row[c] = ((((r * 13 + c * 7 + seed) % 23) as f32) - 11.0) * 0.04;
        }
        quantize_row_packed_q4_g32(&f32_row, &mut out[r * stride..(r + 1) * stride]);
    }
    out
}

fn make_f32_vec(n: usize, val: f32) -> Vec<u8> {
    (0..n).flat_map(|_| val.to_le_bytes()).collect()
}

fn write_tiny_gqa_aegon(
    path: &std::path::Path,
    qk_norm: bool,
    gated_attention: bool,
    attention_scale: f32,
    tie_word_embeddings: bool,
) {
    let vocab = 32usize;
    let hs = 64usize;
    let inter = 128usize;
    let n_layers = 2usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        num_hidden_layers: n_layers,
        full_attention_interval: 1,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        rotary_dim: hd,
        mrope_sections: Qwen35Config::default_mrope_sections(hd),
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings,
        eos_token_ids: vec![1],
        qk_norm,
        gated_attention,
        attention_scale,
        moe: None,
        conv_mix: None,
    };
    let dummy_tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: std::collections::HashMap::new(),
        merges: std::collections::HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelGpt2,
    };
    let mut wr = AegonWriter::create(
        path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor(
        "token_embd.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        &make_q4_rowpacked(vocab, hs, 1),
    )
    .unwrap();
    if !tie_word_embeddings {
        wr.add_tensor(
            "output.weight",
            DType::Q4G32,
            &[vocab as u64, hs as u64],
            &make_q4_soa(vocab, hs, 2),
        )
        .unwrap();
    }
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
        .unwrap();

    let q_rows = cfg.attn_q_rows();
    let kv_dim = n_kv * hd;
    let q_dim = n_heads * hd;
    for l in 0..n_layers {
        let p = format!("blk.{l}");
        wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
            .unwrap();
        wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
            .unwrap();
        wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[q_rows as u64, hs as u64], &make_q4_soa(q_rows, hs, 10 + l))
            .unwrap();
        wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &make_q4_soa(kv_dim, hs, 20 + l))
            .unwrap();
        wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &make_q4_soa(kv_dim, hs, 30 + l))
            .unwrap();
        wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], &make_q4_soa(hs, q_dim, 40 + l))
            .unwrap();
        if qk_norm {
            wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[hd as u64], &make_f32_vec(hd, 1.0))
                .unwrap();
            wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[hd as u64], &make_f32_vec(hd, 1.0))
                .unwrap();
        }
        wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::Q4G32, &[inter as u64, hs as u64], &make_q4_soa(inter, hs, 50 + l))
            .unwrap();
        wr.add_tensor(&format!("{p}.ffn_up.weight"), DType::Q4G32, &[inter as u64, hs as u64], &make_q4_soa(inter, hs, 60 + l))
            .unwrap();
        wr.add_tensor(&format!("{p}.ffn_down.weight"), DType::Q4G32, &[hs as u64, inter as u64], &make_q4_soa(hs, inter, 70 + l))
            .unwrap();
    }
    wr.finish().unwrap();
}

#[test]
fn gqa_dense_all_flag_combos_verify_batch_and_handoff() {
    let combos = [
        (false, false, 1.0 / 16.0, false),
        (false, true, 0.25, false),
        (true, false, 1.0 / 16.0, true),
        (true, true, 0.25, false),
    ];
    for (idx, &(qk_norm, gated, scale, tie)) in combos.iter().enumerate() {
        let path = std::env::temp_dir().join(format!(
            "aegon_cpu_gqa_combo_{idx}_{}.aegon",
            std::process::id()
        ));
        write_tiny_gqa_aegon(&path, qk_norm, gated, scale, tie);
        let ws = WeightSource::open(&path).unwrap();
        let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());
        let _ = std::fs::remove_file(&path);

        let prefix = [3u32, 7, 11];
        let batch = [5u32, 9, 13, 17];

        for b in 1..=4 {
            let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
            let mut bat = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
            seq.prefill_tokens(&prefix).unwrap();
            bat.prefill_tokens(&prefix).unwrap();

            let mut seq_logits = Vec::new();
            for &tok in &batch[..b] {
                seq.forward_token(tok, true).unwrap();
                seq_logits.push(seq.logits.clone());
            }

            let mut bat_logits = Vec::new();
            bat.forward_verify_batch(&batch[..b], &mut bat_logits).unwrap();
            for t in 0..b {
                let a: Vec<u32> = seq_logits[t].iter().map(|v| v.to_bits()).collect();
                let c: Vec<u32> = bat_logits[t].iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, c, "combo={idx} B={b} row={t} logits mismatch");
            }

            for l in 0..model.cfg.num_hidden_layers {
                let kv = bat.kv_layer_view(l).expect("full attn layer must expose KV view");
                assert_eq!(kv.kv_len, prefix.len() + b);
            }

            let mut hs = HandoffState::default();
            bat.export_state(&mut hs).unwrap();
            let mut dst = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
            dst.import_state(&hs).unwrap();
            assert_eq!(dst.pos, bat.pos);
            dst.forward_token(2, true).unwrap();
            bat.forward_token(2, true).unwrap();
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in dst.logits.iter().zip(bat.logits.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            let cos = dot / (na * nb).sqrt();
            assert!(cos > 0.999, "combo={idx} handoff cos={cos}");
            let argmax = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            assert_eq!(argmax(&dst.logits), argmax(&bat.logits), "combo={idx} handoff argmax");
        }
    }
}

#[test]
fn moe_router_bias_only_for_choice_and_lower_index_ties() {
    let moe = MoeFfnConfig {
        num_experts: 5,
        top_k: 2,
        expert_intermediate: 32,
        shared_intermediate: 0,
        first_moe_layer: 0,
        routed_scaling: 3.66,
        norm_eps: 1e-20,
    };
    let hs = 4usize;
    let x = [1.0f32, 0.0, 0.0, 0.0];
    let mut router_w = vec![0.0f32; 5 * hs];
    let logits_col = [-1.0f32, 1.0, 0.5, 0.0, -2.0];
    for (e, &v) in logits_col.iter().enumerate() {
        router_w[e * hs] = v;
    }
    let bias = [0.0f32, 0.0, 0.0, 0.0, 2.0];
    let mut logits_buf = vec![0.0f32; 5];
    let mut sel = Vec::new();
    route_moe_sigmoid_topk(&router_w, &bias, &moe, &x, &mut logits_buf, &mut sel);
    assert_eq!(sel.len(), 2);
    assert_eq!(sel[0].0, 4);
    assert_eq!(sel[1].0, 1);
    let s4 = sigmoid(-2.0);
    let s1 = sigmoid(1.0);
    let denom = s4 + s1 + 1e-20;
    let exp_w4 = (s4 / denom) * 3.66;
    let exp_w1 = (s1 / denom) * 3.66;
    assert!((sel[0].1 - exp_w4).abs() < 1e-6, "got {} expected {}", sel[0].1, exp_w4);
    assert!((sel[1].1 - exp_w1).abs() < 1e-6, "got {} expected {}", sel[1].1, exp_w1);
    assert!(sel[0].1 < sel[1].1);

    let moe_tie = MoeFfnConfig {
        num_experts: 6,
        top_k: 3,
        expert_intermediate: 32,
        shared_intermediate: 0,
        first_moe_layer: 0,
        routed_scaling: 2.0,
        norm_eps: 1e-20,
    };
    let zero_w = vec![0.0f32; 6 * hs];
    let tie_bias = [-0.0f32, 0.0, -0.0, 0.0, 0.0, 0.0];
    let mut tie_logits = vec![0.0f32; 6];
    route_moe_sigmoid_topk(&zero_w, &tie_bias, &moe_tie, &x, &mut tie_logits, &mut sel);
    assert_eq!(sel.iter().map(|&(e, _)| e).collect::<Vec<_>>(), vec![0, 1, 2]);
    for &(_, w) in &sel {
        assert!((w - 2.0 / 3.0).abs() < 1e-6);
    }
}

#[derive(Clone, Copy)]
enum SynthExpFmt {
    MixedQ4Q3,
    RotatedQ2,
    Bf16,
}

fn write_tiny_moe_aegon(
    path: &std::path::Path,
    fmt: SynthExpFmt,
    num_experts: usize,
    top_k: usize,
    exp_inter: usize,
    shared_inter: usize,
    first_moe_layer: usize,
    num_layers: usize,
) {
    use aegon_core::quant::{
        fwht_inplace, q2_g32_scales_offset, q2_g32_total_bytes, q3_g32_hi1_offset,
        q3_g32_scales_offset, q3_g32_total_bytes, quantize_row_q2_g32_mse, quantize_row_q3_g32,
    };
    use aegon_core::weights::aegon_expert_matrix_stride;

    let hs = 64usize;
    let dense_inter = 128usize;
    let vocab = 32usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;
    let moe = MoeFfnConfig {
        num_experts,
        top_k,
        expert_intermediate: exp_inter,
        shared_intermediate: shared_inter,
        first_moe_layer,
        routed_scaling: 3.66,
        norm_eps: 1e-20,
    };
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: dense_inter,
        num_hidden_layers: num_layers,
        full_attention_interval: 1,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        rotary_dim: hd,
        mrope_sections: Qwen35Config::default_mrope_sections(hd),
        rope_theta: 5_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
        qk_norm: false,
        gated_attention: true,
        attention_scale: Qwen35Config::default_attention_scale(hd),
        moe: Some(moe),
        conv_mix: None,
    };
    let dummy_tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: std::collections::HashMap::new(),
        merges: std::collections::HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelGpt2,
    };
    let mut wr = AegonWriter::create(
        path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();

    let make_bf16_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                let bf = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bf.to_le_bytes());
            }
        }
        out
    };
    let make_q3_soa = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let hi1_off = q3_g32_hi1_offset(rows, cols);
        let sc_off = q3_g32_scales_offset(rows, cols);
        let total = q3_g32_total_bytes(rows, cols);
        let mut out = vec![0u8; total];
        let mut row = vec![0.0f32; cols];
        let mut sc = vec![0u16; cols / 32];
        for r in 0..rows {
            for c in 0..cols {
                row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
            }
            let lo2_s = cols / 4;
            let hi1_s = cols / 8;
            let sc_s = (cols / 32) * 2;
            let (lo2_p, rest) = out.split_at_mut(hi1_off);
            let (hi1_p, sc_p) = rest.split_at_mut(sc_off - hi1_off);
            quantize_row_q3_g32(
                &row,
                &mut lo2_p[r * lo2_s..(r + 1) * lo2_s],
                &mut hi1_p[r * hi1_s..(r + 1) * hi1_s],
                &mut sc,
            );
            for (g, &h) in sc.iter().enumerate() {
                sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        out
    };
    let make_q2_rot = |rows: usize, cols: usize, seed: usize, had: u32| -> Vec<u8> {
        let sc_off = q2_g32_scales_offset(rows, cols);
        let total = q2_g32_total_bytes(rows, cols);
        let mut out = vec![0u8; total];
        let mut row = vec![0.0f32; cols];
        let mut sc = vec![0u16; cols / 32];
        let q_s = cols / 4;
        let sc_s = (cols / 32) * 2;
        for r in 0..rows {
            for c in 0..cols {
                row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
            }
            if had > 0 {
                fwht_inplace(&mut row, had);
            }
            let (q_p, sc_p) = out.split_at_mut(sc_off);
            quantize_row_q2_g32_mse(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
            for (g, &h) in sc.iter().enumerate() {
                sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        out
    };

    let is_bf16 = matches!(fmt, SynthExpFmt::Bf16);
    let add_2d = |wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, seed: usize| {
        if is_bf16 {
            wr.add_tensor(name, DType::BF16, &[rows as u64, cols as u64], &make_bf16_mat(rows, cols, seed))
                .unwrap();
        } else {
            wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &make_q4_soa(rows, cols, seed))
                .unwrap();
        }
    };

    if is_bf16 {
        wr.add_tensor("token_embd.weight", DType::BF16, &[vocab as u64, hs as u64], &make_bf16_mat(vocab, hs, 1))
            .unwrap();
    } else {
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &make_q4_rowpacked(vocab, hs, 1))
            .unwrap();
    }
    add_2d(&mut wr, "output.weight", vocab, hs, 2);
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
        .unwrap();

    let q_rows = cfg.attn_q_rows();
    let kv_dim = n_kv * hd;
    let q_dim = n_heads * hd;
    for l in 0..num_layers {
        let p = format!("blk.{l}");
        wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
            .unwrap();
        wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
            .unwrap();
        add_2d(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, 10 + l);
        add_2d(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, 20 + l);
        add_2d(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, 30 + l);
        add_2d(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, 40 + l);

        if !cfg.is_moe_layer(l) {
            add_2d(&mut wr, &format!("{p}.ffn_gate.weight"), dense_inter, hs, 50 + l);
            add_2d(&mut wr, &format!("{p}.ffn_up.weight"), dense_inter, hs, 60 + l);
            add_2d(&mut wr, &format!("{p}.ffn_down.weight"), hs, dense_inter, 70 + l);
        } else {
            let mut rw = Vec::with_capacity(num_experts * hs * 4);
            for i in 0..num_experts * hs {
                let v = (((i * 11 + l * 29) % 23) as f32 - 11.0) * 0.02;
                rw.extend_from_slice(&v.to_le_bytes());
            }
            wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[num_experts as u64, hs as u64], &rw)
                .unwrap();
            let mut rb = Vec::with_capacity(num_experts * 4);
            for e in 0..num_experts {
                let v = ((e as f32) - (num_experts as f32) * 0.5) * 0.03;
                rb.extend_from_slice(&v.to_le_bytes());
            }
            wr.add_tensor(&format!("{p}.exp_probs_b.bias"), DType::F32, &[num_experts as u64], &rb)
                .unwrap();
            if shared_inter > 0 {
                add_2d(&mut wr, &format!("{p}.ffn_gate_shexp.weight"), shared_inter, hs, 80 + l);
                add_2d(&mut wr, &format!("{p}.ffn_up_shexp.weight"), shared_inter, hs, 90 + l);
                add_2d(&mut wr, &format!("{p}.ffn_down_shexp.weight"), hs, shared_inter, 100 + l);
            }

            let (edt, had) = match fmt {
                SynthExpFmt::Bf16 => (DType::BF16, 0u32),
                SynthExpFmt::RotatedQ2 => (DType::Q2G32, 6u32),
                SynthExpFmt::MixedQ4Q3 => {
                    if l == first_moe_layer {
                        (DType::Q4G32, 0u32)
                    } else {
                        (DType::Q3G32, 0u32)
                    }
                }
            };
            for (suffix, rows, cols, base_seed) in [
                ("ffn_gate_exps.weight", exp_inter, hs, 200usize),
                ("ffn_up_exps.weight", exp_inter, hs, 400usize),
                ("ffn_down_exps.weight", hs, exp_inter, 600usize),
            ] {
                let stride = aegon_expert_matrix_stride(edt, rows, cols).unwrap();
                let mut blob = vec![0u8; num_experts * stride];
                for e in 0..num_experts {
                    let mat = match edt {
                        DType::BF16 => make_bf16_mat(rows, cols, base_seed + l * 32 + e),
                        DType::Q4G32 => make_q4_soa(rows, cols, base_seed + l * 32 + e),
                        DType::Q3G32 => make_q3_soa(rows, cols, base_seed + l * 32 + e),
                        DType::Q2G32 => make_q2_rot(rows, cols, base_seed + l * 32 + e, had),
                        _ => unreachable!(),
                    };
                    blob[e * stride..e * stride + mat.len()].copy_from_slice(&mat);
                }
                wr.add_tensor_with_flags(
                    &format!("{p}.{suffix}"),
                    edt,
                    &[num_experts as u64, rows as u64, cols as u64],
                    had,
                    &blob,
                )
                .unwrap();
            }
        }
    }
    wr.finish().unwrap();
}

#[test]
fn moe_ffn_verify_batch_bit_exact_across_formats_and_shapes() {
    let cases = [
        ("mixed_q4q3", SynthExpFmt::MixedQ4Q3, 6usize, 2usize, 64usize, 64usize, 1usize, 3usize),
        ("rot_q2_noshared", SynthExpFmt::RotatedQ2, 8usize, 4usize, 64usize, 0usize, 0usize, 2usize),
        ("bf16_moe", SynthExpFmt::Bf16, 6usize, 2usize, 64usize, 64usize, 1usize, 3usize),
    ];

    let prefix = [3u32, 7, 11];
    let batch = [5u32, 9, 13, 17];
    for (tag, fmt, n_exp, top_k, exp_inter, sh_inter, first_moe, n_layers) in cases {
        let path = std::env::temp_dir().join(format!(
            "aegon_cpu_moe_{tag}_{}.aegon",
            std::process::id()
        ));
        write_tiny_moe_aegon(&path, fmt, n_exp, top_k, exp_inter, sh_inter, first_moe, n_layers);
        let ws = WeightSource::open(&path).unwrap();
        let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());
        let _ = std::fs::remove_file(&path);

        let mut s1 = Qwen35CpuSession::new(Arc::clone(&model), 32, 1);
        let mut s4 = Qwen35CpuSession::new(Arc::clone(&model), 32, 4);
        s1.prefill_tokens(&prefix).unwrap();
        s4.prefill_tokens(&prefix).unwrap();
        let b1: Vec<u32> = s1.logits.iter().map(|v| v.to_bits()).collect();
        let b4: Vec<u32> = s4.logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(b1, b4, "{tag}: 1-thread vs 4-thread logits must be bit-identical");

        for b in 1..=4 {
            let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
            let mut bat = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
            seq.prefill_tokens(&prefix).unwrap();
            bat.prefill_tokens(&prefix).unwrap();

            let mut seq_logits = Vec::new();
            for &tok in &batch[..b] {
                seq.forward_token(tok, true).unwrap();
                seq_logits.push(seq.logits.clone());
            }

            let mut bat_logits = Vec::new();
            bat.forward_verify_batch(&batch[..b], &mut bat_logits).unwrap();
            for t in 0..b {
                let a: Vec<u32> = seq_logits[t].iter().map(|v| v.to_bits()).collect();
                let c: Vec<u32> = bat_logits[t].iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, c, "{tag}: B={b} row={t} verify logits mismatch");
            }
            if b >= 2 {
                bat.commit_verify(b, 1).unwrap();
                assert_eq!(bat.pos, prefix.len() + 1);
                let mut seq_after = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
                seq_after.prefill_tokens(&prefix).unwrap();
                seq_after.forward_token(batch[0], false).unwrap();
                seq_after.forward_token(2, true).unwrap();
                bat.forward_token(2, true).unwrap();
                let a: Vec<u32> = seq_after.logits.iter().map(|v| v.to_bits()).collect();
                let c: Vec<u32> = bat.logits.iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, c, "{tag}: B={b} post-commit_verify(keep=1) mismatch");
            }
        }
    }
}

#[test]
fn shortconv_step_matches_causal_depthwise_reference() {
    let hs = 4usize;
    let k = 7usize;
    let conv_w: Vec<f32> = (0..hs * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let seq_len = 10usize;
    let mut hist = vec![0.0f32; (k - 1) * hs];
    let mut u_hist_all: Vec<Vec<f32>> = Vec::new();
    let mut y_out = vec![0.0f32; hs];
    for t in 0..seq_len {
        let bcx: Vec<f32> = (0..3 * hs)
            .map(|i| (((t * 7 + i * 3) % 13) as f32 - 6.0) * 0.15)
            .collect();
        let u_cur: Vec<f32> = (0..hs).map(|d| bcx[d] * bcx[2 * hs + d]).collect();
        u_hist_all.push(u_cur);

        shortconv_step_cpu(hs, k, &conv_w, &mut hist, &bcx, &mut y_out, None);

        for d in 0..hs {
            let mut acc = 0.0f32;
            for j in 0..k {
                let src_t = (t as isize) - ((k - 1) as isize) + (j as isize);
                let u_val = if src_t >= 0 { u_hist_all[src_t as usize][d] } else { 0.0 };
                acc += conv_w[d * k + j] * u_val;
            }
            let want = bcx[hs + d] * acc;
            assert!(
                (y_out[d] - want).abs() < 1e-6,
                "t={t} d={d} got={} want={want}",
                y_out[d]
            );
        }
    }
}

#[test]
fn lfm3_partial_rope_reorder_dot_product_equivalence() {
    let hd = 128usize;
    let rdim = 64usize;
    let half = hd / 2;
    let r_half = rdim / 2;
    let mut perm = Vec::with_capacity(hd);
    perm.extend(0..r_half);
    perm.extend(half..half + r_half);
    perm.extend(r_half..half);
    perm.extend(half + r_half..hd);

    let q_orig: Vec<f32> = (0..hd).map(|i| ((i * 13 + 5) % 29) as f32 * 0.07 - 1.0).collect();
    let k_orig: Vec<f32> = (0..hd).map(|i| ((i * 17 + 11) % 31) as f32 * 0.06 - 0.9).collect();

    let lfm3_inv: Vec<f32> = (0..half)
        .map(|d| if d < r_half { 1.0 / (1_000_000.0f32).powf((2 * d) as f32 / hd as f32) } else { 0.0 })
        .collect();
    let aegon_inv: Vec<f32> = (0..r_half)
        .map(|d| 1.0 / (1000.0f32).powf((2 * d) as f32 / rdim as f32))
        .collect();

    for (pq, pk) in [(0usize, 0usize), (7, 3), (255, 19), (512, 300)] {
        let mut q1 = q_orig.clone();
        let mut k1 = k_orig.clone();
        let cos_q1: Vec<f32> = lfm3_inv.iter().map(|&f| (pq as f32 * f).cos()).collect();
        let sin_q1: Vec<f32> = lfm3_inv.iter().map(|&f| (pq as f32 * f).sin()).collect();
        let cos_k1: Vec<f32> = lfm3_inv.iter().map(|&f| (pk as f32 * f).cos()).collect();
        let sin_k1: Vec<f32> = lfm3_inv.iter().map(|&f| (pk as f32 * f).sin()).collect();
        apply_partial_rope(&mut q1, hd, &cos_q1, &sin_q1);
        apply_partial_rope(&mut k1, hd, &cos_k1, &sin_k1);
        let dot_ref: f32 = q1.iter().zip(k1.iter()).map(|(a, b)| a * b).sum();

        let mut q2: Vec<f32> = perm.iter().map(|&i| q_orig[i]).collect();
        let mut k2: Vec<f32> = perm.iter().map(|&i| k_orig[i]).collect();
        let cos_q2: Vec<f32> = aegon_inv.iter().map(|&f| (pq as f32 * f).cos()).collect();
        let sin_q2: Vec<f32> = aegon_inv.iter().map(|&f| (pq as f32 * f).sin()).collect();
        let cos_k2: Vec<f32> = aegon_inv.iter().map(|&f| (pk as f32 * f).cos()).collect();
        let sin_k2: Vec<f32> = aegon_inv.iter().map(|&f| (pk as f32 * f).sin()).collect();
        apply_partial_rope(&mut q2, rdim, &cos_q2, &sin_q2);
        apply_partial_rope(&mut k2, rdim, &cos_k2, &sin_k2);
        let dot_aegon: f32 = q2.iter().zip(k2.iter()).map(|(a, b)| a * b).sum();

        assert!(
            (dot_ref - dot_aegon).abs() < 1e-4,
            "pq={pq} pk={pk} dot_ref={dot_ref} dot_aegon={dot_aegon}"
        );
    }
}

#[test]
fn conv_mix_lfm3_long_window_256_verify_rollback_and_handoff() {
    use aegon_core::config::ConvMixConfig;

    let hs = 64usize;
    let inter = 128usize;
    let vocab = 32usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;
    let conv_k = 7usize;
    let sw = 256usize;
    let kinds = vec![
        DenseLayerKind::ShortConv,
        DenseLayerKind::FullAttn,
        DenseLayerKind::SlidingAttn,
    ];
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        num_hidden_layers: kinds.len(),
        full_attention_interval: 1,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        rotary_dim: 8,
        mrope_sections: Qwen35Config::default_mrope_sections(8),
        rope_theta: 1000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: true,
        eos_token_ids: vec![1],
        qk_norm: true,
        gated_attention: false,
        attention_scale: Qwen35Config::default_attention_scale(hd),
        moe: None,
        conv_mix: Some(ConvMixConfig {
            layer_kinds: kinds.clone(),
            conv_kernel: conv_k,
            sandwich_norm: true,
            head_gate: true,
            sliding_window: sw,
            sliding_rope_theta: 10000.0,
        }),
    };
    let dummy_tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: std::collections::HashMap::new(),
        merges: std::collections::HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
    };
    let path = std::env::temp_dir().join(format!(
        "aegon_cpu_lfm3_sw256_{}.aegon",
        std::process::id()
    ));
    let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg.to_json_bytes(), &dummy_tok.to_bytes()).unwrap();
    wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &make_q4_rowpacked(vocab, hs, 1)).unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();

    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    for (l, &k) in kinds.iter().enumerate() {
        let p = format!("blk.{l}");
        wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
        wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
        wr.add_tensor(&format!("{p}.post_op_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
        wr.add_tensor(&format!("{p}.post_ffn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
        if k == DenseLayerKind::ShortConv {
            wr.add_tensor(&format!("{p}.shortconv.in_proj.weight"), DType::Q4G32, &[(3 * hs) as u64, hs as u64], &make_q4_soa(3 * hs, hs, 10 + l)).unwrap();
            wr.add_tensor(&format!("{p}.shortconv.out_proj.weight"), DType::Q4G32, &[hs as u64, hs as u64], &make_q4_soa(hs, hs, 20 + l)).unwrap();
            let cw: Vec<u8> = (0..hs * conv_k).flat_map(|i| (((i % 7) as f32 - 3.0) * 0.1).to_le_bytes()).collect();
            wr.add_tensor(&format!("{p}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &cw).unwrap();
        } else {
            wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[q_dim as u64, hs as u64], &make_q4_soa(q_dim, hs, 30 + l)).unwrap();
            wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &make_q4_soa(kv_dim, hs, 40 + l)).unwrap();
            wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &make_q4_soa(kv_dim, hs, 50 + l)).unwrap();
            wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], &make_q4_soa(hs, q_dim, 60 + l)).unwrap();
            wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[hd as u64], &make_f32_vec(hd, 1.0)).unwrap();
            wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[hd as u64], &make_f32_vec(hd, 1.0)).unwrap();
            let hg: Vec<u8> = (0..n_heads * hs).flat_map(|i| (((i % 9) as f32 - 4.0) * 0.05).to_le_bytes()).collect();
            wr.add_tensor(&format!("{p}.attn_head_gate.weight"), DType::F32, &[n_heads as u64, hs as u64], &hg).unwrap();
        }
        wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::Q4G32, &[inter as u64, hs as u64], &make_q4_soa(inter, hs, 70 + l)).unwrap();
        wr.add_tensor(&format!("{p}.ffn_up.weight"), DType::Q4G32, &[inter as u64, hs as u64], &make_q4_soa(inter, hs, 80 + l)).unwrap();
        wr.add_tensor(&format!("{p}.ffn_down.weight"), DType::Q4G32, &[hs as u64, inter as u64], &make_q4_soa(hs, inter, 90 + l)).unwrap();
    }
    wr.finish().unwrap();

    let ws = WeightSource::open(&path).unwrap();
    let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());
    let _ = std::fs::remove_file(&path);

    let prefix: Vec<u32> = (0..265).map(|i| (i % vocab) as u32).collect();
    let batch = [5u32, 9, 13, 17];

    for b in 1..=4 {
        let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
        let mut bat = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
        seq.prefill_tokens(&prefix).unwrap();
        bat.prefill_tokens(&prefix).unwrap();

        let mut seq_logits = Vec::new();
        for &tok in &batch[..b] {
            seq.forward_token(tok, true).unwrap();
            seq_logits.push(seq.logits.clone());
        }
        let mut bat_logits = Vec::new();
        bat.forward_verify_batch(&batch[..b], &mut bat_logits).unwrap();
        for t in 0..b {
            let a: Vec<u32> = seq_logits[t].iter().map(|v| v.to_bits()).collect();
            let c: Vec<u32> = bat_logits[t].iter().map(|v| v.to_bits()).collect();
            assert_eq!(a, c, "LFM3 sw=256 B={b} row={t} verify logits mismatch");
        }
        if b >= 2 {
            let keep = if b >= 3 { 2 } else { 1 };
            bat.commit_verify(b, keep).unwrap();
            assert_eq!(bat.pos, prefix.len() + keep);
            let mut seq_after = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
            seq_after.prefill_tokens(&prefix).unwrap();
            for &tok in &batch[..keep] {
                seq_after.forward_token(tok, false).unwrap();
            }
            seq_after.forward_token(3, true).unwrap();
            bat.forward_token(3, true).unwrap();
            let a: Vec<u32> = seq_after.logits.iter().map(|v| v.to_bits()).collect();
            let c: Vec<u32> = bat.logits.iter().map(|v| v.to_bits()).collect();
            assert_eq!(a, c, "LFM3 B={b} keep={keep} post-rollback mismatch");
        }
    }

    let mut src = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
    src.prefill_tokens(&prefix).unwrap();
    let mut hs_state = HandoffState::default();
    src.export_state(&mut hs_state).unwrap();
    match &hs_state.layers[0] {
        HandoffLayerState::Recurrent(r) => {
            assert_eq!(r.conv.len(), (conv_k - 1) * hs);
            assert!(r.s.is_empty());
        }
        other => panic!("expected ShortConv Recurrent state, got {other:?}"),
    }
    match &hs_state.layers[2] {
        HandoffLayerState::Kv(kv) => {
            assert!(kv.sliding && kv.cap == sw);
        }
        other => panic!("expected SlidingAttn Kv state, got {other:?}"),
    }
    let mut dst = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
    dst.import_state(&hs_state).unwrap();
    src.forward_token(4, true).unwrap();
    dst.forward_token(4, true).unwrap();
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in dst.logits.iter().zip(src.logits.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let cos = dot / (na * nb).sqrt();
    assert!(cos > 0.999, "LFM3 handoff cos={cos}");
}

#[test]
fn aux_hidden_tap_chunked_prefill_and_verify_b8_match_sequential() {
    use aegon_core::config::ConvMixConfig;
    use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink};

    struct RecordingSink {
        chunks: Vec<(usize, usize)>,
        aux: Vec<f32>,
    }
    impl AuxHiddenSink for RecordingSink {
        fn on_aux_chunk(
            &mut self,
            start_pos: usize,
            count: usize,
            chunk: AuxHiddenChunk<'_>,
        ) -> Result<(), String> {
            self.chunks.push((start_pos, count));
            match chunk {
                AuxHiddenChunk::HostF32(sl) => {
                    self.aux.extend_from_slice(sl);
                    Ok(())
                }
                AuxHiddenChunk::DeviceBuffer { .. } => {
                    Err("CPU test expected HostF32".into())
                }
            }
        }
    }

    let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 16, 3);
    let layer_kinds = vec![
        DenseLayerKind::ShortConv,
        DenseLayerKind::FullAttn,
        DenseLayerKind::ShortConv,
        DenseLayerKind::FullAttn,
    ];
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        num_hidden_layers: layer_kinds.len(),
        num_attention_heads: nh,
        num_key_value_heads: nkv,
        head_dim: hd,
        rotary_dim: hd,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        full_attention_interval: 1,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_v_heads: 0,
        ssm_num_k_heads: 0,
        ssm_inner_size: 0,
        eos_token_ids: vec![0],
        mrope_sections: [0, 0, 0],
        tie_word_embeddings: true,
        gated_attention: false,
        qk_norm: true,
        attention_scale: 1.0 / (hd as f32).sqrt(),
        moe: None,
        conv_mix: Some(ConvMixConfig {
            layer_kinds: layer_kinds.clone(),
            conv_kernel: conv_k,
            sandwich_norm: false,
            head_gate: false,
            sliding_window: 0,
            sliding_rope_theta: 0.0,
        }),
    };

    let mut seed = 0x5151_7777u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.25
    };
    let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| next_f()).collect() };
    let ones = |n: usize| -> Vec<f32> { vec![1.0f32; n] };
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    tensors.push(("token_embd.weight".into(), vec![vocab, hs], mk(vocab * hs)));
    tensors.push(("output_norm.weight".into(), vec![hs], ones(hs)));
    for (l, &k) in layer_kinds.iter().enumerate() {
        tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hs], ones(hs)));
        tensors.push((format!("blk.{l}.post_attention_norm.weight"), vec![hs], ones(hs)));
        if k == DenseLayerKind::ShortConv {
            tensors.push((format!("blk.{l}.shortconv.in_proj.weight"), vec![3 * hs, hs], mk(3 * hs * hs)));
            tensors.push((format!("blk.{l}.shortconv.out_proj.weight"), vec![hs, hs], mk(hs * hs)));
            tensors.push((format!("blk.{l}.shortconv.conv.weight"), vec![hs, conv_k], mk(hs * conv_k)));
        } else {
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![q_dim, hs], mk(q_dim * hs)));
            tensors.push((format!("blk.{l}.attn_k.weight"), vec![kv_dim, hs], mk(kv_dim * hs)));
            tensors.push((format!("blk.{l}.attn_v.weight"), vec![kv_dim, hs], mk(kv_dim * hs)));
            tensors.push((format!("blk.{l}.attn_output.weight"), vec![hs, q_dim], mk(hs * q_dim)));
            tensors.push((format!("blk.{l}.attn_q_norm.weight"), vec![hd], ones(hd)));
            tensors.push((format!("blk.{l}.attn_k_norm.weight"), vec![hd], ones(hd)));
        }
        tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![inter, hs], mk(inter * hs)));
        tensors.push((format!("blk.{l}.ffn_up.weight"), vec![inter, hs], mk(inter * hs)));
        tensors.push((format!("blk.{l}.ffn_down.weight"), vec![hs, inter], mk(hs * inter)));
    }

    let dummy_tok = aegon_core::tokenizer::AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 0,
        eos_id: 0,
        is_gpt2_byte_bpe: false,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
    };
    let tmp_path = std::env::temp_dir().join(format!(
        "aegon_test_aux_tap_b8_{}.aegon",
        std::process::id()
    ));
    let mut w = aegon_core::format::AegonWriter::create(
        &tmp_path,
        aegon_core::format::ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    for (name, shape, data) in &tensors {
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        w.add_tensor(name, aegon_core::format::DType::F32, &shape_u64, &raw)
            .unwrap();
    }
    w.finish().unwrap();
    let ws = WeightSource::open(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());

    let tap_layers = [0usize, 2, 3];
    let aux_dim = tap_layers.len() * hs;
    let prompt: Vec<u32> = (0..140).map(|i| ((i * 7 + 3) % vocab) as u32).collect();

    let mut pre = Qwen35CpuSession::new(Arc::clone(&model), 200, 2);
    pre.set_aux_hidden_layers(&tap_layers).unwrap();
    let mut sink = RecordingSink { chunks: Vec::new(), aux: Vec::new() };
    pre.prefill_tokens_with_aux(&prompt, Some(&mut sink)).unwrap();
    assert_eq!(sink.chunks, vec![(0, 64), (64, 64), (128, 12)]);
    assert_eq!(sink.aux.len(), prompt.len() * aux_dim);

    let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 200, 2);
    seq.set_aux_hidden_layers(&tap_layers).unwrap();
    let mut seq_aux = Vec::with_capacity(prompt.len() * aux_dim);
    for (i, &t) in prompt.iter().enumerate() {
        seq.forward_token(t, i + 1 == prompt.len()).unwrap();
        seq_aux.extend_from_slice(seq.verify_aux_hidden(0));
    }
    assert_eq!(
        sink.aux.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        seq_aux.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "chunked prefill aux tap must match sequential bit-for-bit"
    );

    let batch_toks: [u32; 8] = [1, 5, 2, 9, 3, 11, 4, 7];
    assert!(pre.can_speculative_verify(8));
    let mut bat_logits = Vec::new();
    pre.forward_verify_batch(&batch_toks, &mut bat_logits).unwrap();
    for (r, &t) in batch_toks.iter().enumerate() {
        seq.forward_token(t, true).unwrap();
        assert_eq!(
            bat_logits[r].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "B=8 verify logits row {r} mismatch"
        );
        assert_eq!(
            pre.verify_aux_hidden(r).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq.verify_aux_hidden(0).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "B=8 verify aux hidden row {r} mismatch"
        );
    }

    pre.set_aux_hidden_layers(&[]).unwrap();
    assert!(pre.verify_aux_hidden(0).is_empty());
    assert!(pre.set_aux_hidden_layers(&[99]).is_err());
    assert!(pre.set_aux_hidden_layers(&[1, 1]).is_err());
}

#[test]
fn gqa_dense_moe_packed_records_cpu_parity_with_3d_layout() {
    use aegon_core::config::{MoeFfnConfig, Qwen35Config};
    use aegon_core::format::{
        AegonWriter, ArchId, DType, EXPERT_ALIGN, ExpertDType, TENSOR_FLAG_EXPERT_ALIGN_4K,
        align_up, encode_expert_map_entry,
    };
    use aegon_core::quant::{
        fwht_inplace, q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset,
        q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
        q4_row_stride_bytes, quantize_row_packed_q4_g32, quantize_row_q2_g64,
        quantize_row_q3_g32, quantize_row_q4_g32_mse,
    };
    use aegon_core::weights::aegon_expert_matrix_stride;

    let hs = 64usize;
    let dense_inter = 128usize;
    let exp_inter = 64usize;
    let shared_inter = 64usize;
    let num_experts = 6usize;
    let top_k = 2usize;
    let num_layers = 3usize;
    let first_moe_layer = 1usize;
    let vocab = 32usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;

    let cfg = Qwen35Config {
        num_hidden_layers: num_layers,
        hidden_size: hs,
        intermediate_size: dense_inter,
        vocab_size: vocab,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        rotary_dim: hd,
        mrope_sections: [0, 0, 0],
        rope_theta: 5_000_000.0,
        rms_norm_eps: 1e-6,
        full_attention_interval: 1,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
        qk_norm: false,
        gated_attention: true,
        attention_scale: (hd as f32).recip().sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k,
            expert_intermediate: exp_inter,
            shared_intermediate: shared_inter,
            first_moe_layer,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
    };

    let dummy_tok = aegon_core::tokenizer::AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: false,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
    };
    let tok_bytes = dummy_tok.to_bytes();
    let cfg_bytes = cfg.to_json_bytes();

    let make_f32_vec = |n: usize, val: f32| -> Vec<u8> {
        (0..n).flat_map(|_| val.to_le_bytes()).collect()
    };
    let make_q4_rp = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let rs = q4_row_stride_bytes(cols);
        let mut out = vec![0u8; rows * rs];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for c in 0..cols {
                row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
            }
            quantize_row_packed_q4_g32(&row, &mut out[r * rs..(r + 1) * rs]);
        }
        out
    };
    let quantize_mat = |dt: ExpertDType, rows: usize, cols: usize, seed: usize, had: u32| -> Vec<u8> {
        let mut row = vec![0.0f32; cols];
        match dt {
            ExpertDType::Q2G64 => {
                let sc_off = q2_g64_scales_offset(rows, cols);
                let mut out = vec![0u8; q2_g64_total_bytes(rows, cols)];
                let mut sc = vec![0u16; cols / 64];
                let q_s = cols / 4;
                let sc_s = (cols / 64) * 2;
                for r in 0..rows {
                    for c in 0..cols {
                        row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                    }
                    if had > 0 { fwht_inplace(&mut row, had); }
                    let (q_p, sc_p) = out.split_at_mut(sc_off);
                    quantize_row_q2_g64(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                    for (g, &h) in sc.iter().enumerate() {
                        sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                out
            }
            ExpertDType::Q3G32 => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let mut out = vec![0u8; q3_g32_total_bytes(rows, cols)];
                let mut sc = vec![0u16; cols / 32];
                let lo2_s = cols / 4;
                let hi1_s = cols / 8;
                let sc_s = (cols / 32) * 2;
                for r in 0..rows {
                    for c in 0..cols {
                        row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                    }
                    if had > 0 { fwht_inplace(&mut row, had); }
                    let (lo2_p, rest) = out.split_at_mut(hi1_off);
                    let (hi1_p, sc_p) = rest.split_at_mut(sc_off - hi1_off);
                    quantize_row_q3_g32(
                        &row,
                        &mut lo2_p[r * lo2_s..(r + 1) * lo2_s],
                        &mut hi1_p[r * hi1_s..(r + 1) * hi1_s],
                        &mut sc,
                    );
                    for (g, &h) in sc.iter().enumerate() {
                        sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                out
            }
            ExpertDType::Q4G32 => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
                let mut sc = vec![0u16; cols / 32];
                let q_s = cols / 2;
                let sc_s = (cols / 32) * 2;
                for r in 0..rows {
                    for c in 0..cols {
                        row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                    }
                    if had > 0 { fwht_inplace(&mut row, had); }
                    let (q_p, sc_p) = out.split_at_mut(sc_off);
                    quantize_row_q4_g32_mse(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                    for (g, &h) in sc.iter().enumerate() {
                        sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                out
            }
            ExpertDType::Q2G32 => unreachable!(),
        }
    };

    let write_trunk = |wr: &mut AegonWriter| {
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &make_q4_rp(vocab, hs, 1)).unwrap();
        wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, vocab, hs, 2, 0)).unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
        let q_rows = cfg.attn_q_rows();
        let kv_dim = n_kv * hd;
        let q_dim = n_heads * hd;
        for l in 0..num_layers {
            let p = format!("blk.{l}");
            wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[q_rows as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, q_rows, hs, 10 + l, 0)).unwrap();
            wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, kv_dim, hs, 20 + l, 0)).unwrap();
            wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, kv_dim, hs, 30 + l, 0)).unwrap();
            wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], &quantize_mat(ExpertDType::Q4G32, hs, q_dim, 40 + l, 0)).unwrap();
            if !cfg.is_moe_layer(l) {
                wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::Q4G32, &[dense_inter as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, dense_inter, hs, 50 + l, 0)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_up.weight"), DType::Q4G32, &[dense_inter as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, dense_inter, hs, 60 + l, 0)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_down.weight"), DType::Q4G32, &[hs as u64, dense_inter as u64], &quantize_mat(ExpertDType::Q4G32, hs, dense_inter, 70 + l, 0)).unwrap();
            } else {
                let rw: Vec<u8> = (0..num_experts * hs)
                    .flat_map(|i| ((((i * 11 + l * 29) % 23) as f32 - 11.0) * 0.02).to_le_bytes())
                    .collect();
                let rb: Vec<u8> = (0..num_experts)
                    .flat_map(|e| (((e as f32) - (num_experts as f32) * 0.5) * 0.03).to_le_bytes())
                    .collect();
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[num_experts as u64, hs as u64], &rw).unwrap();
                wr.add_tensor(&format!("{p}.exp_probs_b.bias"), DType::F32, &[num_experts as u64], &rb).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[shared_inter as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, shared_inter, hs, 80 + l, 0)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[shared_inter as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, shared_inter, hs, 90 + l, 0)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, shared_inter as u64], &quantize_mat(ExpertDType::Q4G32, hs, shared_inter, 100 + l, 0)).unwrap();
            }
        }
    };

    let prompt = [2u32, 7, 13, 5, 19];
    for (tag, edt, had) in [
        ("q2g64_rot", ExpertDType::Q2G64, 6u32),
        ("q2g64_unrot", ExpertDType::Q2G64, 0u32),
        ("q3g32_rot", ExpertDType::Q3G32, 6u32),
        ("q3g32_unrot", ExpertDType::Q3G32, 0u32),
        ("q4g32_unrot", ExpertDType::Q4G32, 0u32),
    ] {
        let p3d = std::env::temp_dir().join(format!("aegon_cpu_gqa_3d_{tag}_{}.aegon", std::process::id()));
        let ppk = std::env::temp_dir().join(format!("aegon_cpu_gqa_pk_{tag}_{}.aegon", std::process::id()));

        {
            let mut w3 = AegonWriter::create(&p3d, ArchId::GqaDense, &cfg_bytes, &tok_bytes).unwrap();
            let mut wp = AegonWriter::create(&ppk, ArchId::GqaDense, &cfg_bytes, &tok_bytes).unwrap();
            write_trunk(&mut w3);
            write_trunk(&mut wp);

            let g_stride = aegon_expert_matrix_stride(edt.dtype(), exp_inter, hs).unwrap();
            let d_stride = aegon_expert_matrix_stride(edt.dtype(), hs, exp_inter).unwrap();
            let rec_payload = edt.record_bytes(hs, exp_inter);
            let rec_stride = align_up(rec_payload as u64, EXPERT_ALIGN) as usize;

            for l in first_moe_layer..num_layers {
                let p = format!("blk.{l}");
                let mut g3 = vec![0u8; num_experts * g_stride];
                let mut u3 = vec![0u8; num_experts * g_stride];
                let mut d3 = vec![0u8; num_experts * d_stride];
                let mut pk = vec![0u8; num_experts * rec_stride];
                for e in 0..num_experts {
                    let gm = quantize_mat(edt, exp_inter, hs, 200 + l * 32 + e, had);
                    let um = quantize_mat(edt, exp_inter, hs, 400 + l * 32 + e, had);
                    let dm = quantize_mat(edt, hs, exp_inter, 600 + l * 32 + e, had);
                    g3[e * g_stride..e * g_stride + gm.len()].copy_from_slice(&gm);
                    u3[e * g_stride..e * g_stride + um.len()].copy_from_slice(&um);
                    d3[e * d_stride..e * d_stride + dm.len()].copy_from_slice(&dm);

                    let base = e * rec_stride;
                    pk[base..base + gm.len()].copy_from_slice(&gm);
                    pk[base + gm.len()..base + gm.len() + um.len()].copy_from_slice(&um);
                    pk[base + gm.len() + um.len()..base + rec_payload].copy_from_slice(&dm);
                }
                w3.add_tensor_with_flags(&format!("{p}.ffn_gate_exps.weight"), edt.dtype(), &[num_experts as u64, exp_inter as u64, hs as u64], had, &g3).unwrap();
                w3.add_tensor_with_flags(&format!("{p}.ffn_up_exps.weight"), edt.dtype(), &[num_experts as u64, exp_inter as u64, hs as u64], had, &u3).unwrap();
                w3.add_tensor_with_flags(&format!("{p}.ffn_down_exps.weight"), edt.dtype(), &[num_experts as u64, hs as u64, exp_inter as u64], had, &d3).unwrap();
                wp.add_tensor_with_flags(&edt.tensor_name(l), edt.dtype(), &[num_experts as u64, rec_stride as u64], had | TENSOR_FLAG_EXPERT_ALIGN_4K, &pk).unwrap();
            }
            w3.finish().unwrap();
            wp.finish().unwrap();
        }

        let m3 = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p3d).unwrap()).unwrap());
        let mp = Arc::new(Qwen35CpuModel::load(WeightSource::open(&ppk).unwrap()).unwrap());
        let _ = std::fs::remove_file(&p3d);
        let _ = std::fs::remove_file(&ppk);

        let mut s3 = Qwen35CpuSession::new(Arc::clone(&m3), 64, 2);
        let mut sp = Qwen35CpuSession::new(Arc::clone(&mp), 64, 2);
        for (i, &t) in prompt.iter().enumerate() {
            let want = i + 1 == prompt.len();
            s3.forward_token(t, want).unwrap();
            sp.forward_token(t, want).unwrap();
        }
        assert!(sp.logits.iter().all(|v| v.is_finite()), "{tag}: non-finite decode logits");
        assert_eq!(
            sp.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s3.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{tag}: packed-record decode logits diverged from 3D layout"
        );

        let mut b3 = Qwen35CpuSession::new(Arc::clone(&m3), 64, 2);
        let mut bp = Qwen35CpuSession::new(Arc::clone(&mp), 64, 2);
        b3.prefill_tokens(&prompt).unwrap();
        bp.prefill_tokens(&prompt).unwrap();
        assert!(bp.logits.iter().all(|v| v.is_finite()), "{tag}: non-finite prefill logits");
        assert_eq!(
            bp.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b3.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{tag}: packed-record prefill logits diverged from 3D layout"
        );
    }

    let pmix = std::env::temp_dir().join(format!("aegon_cpu_gqa_mixed_{}.aegon", std::process::id()));
    {
        let mut wm = AegonWriter::create(&pmix, ArchId::GqaDense, &cfg_bytes, &tok_bytes).unwrap();
        write_trunk(&mut wm);
        let layer_fmts: [(usize, u32, [ExpertDType; 6]); 2] = [
            (1, 6, [ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q4G32, ExpertDType::Q3G32, ExpertDType::Q2G64]),
            (2, 0, [ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q4G32, ExpertDType::Q3G32]),
        ];
        for (l, had, dts) in layer_fmts {
            let mut map_u16 = vec![0u16; num_experts];
            for fmt in [ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q4G32] {
                let eids: Vec<usize> = dts.iter().enumerate().filter_map(|(e, &d)| (d == fmt).then_some(e)).collect();
                if eids.is_empty() { continue; }
                let rec_payload = fmt.record_bytes(hs, exp_inter);
                let rec_stride = align_up(rec_payload as u64, EXPERT_ALIGN) as usize;
                let mut blob = vec![0u8; eids.len() * rec_stride];
                for (li, &e) in eids.iter().enumerate() {
                    map_u16[e] = encode_expert_map_entry(fmt, li).unwrap();
                    let gm = quantize_mat(fmt, exp_inter, hs, 200 + l * 32 + e, had);
                    let um = quantize_mat(fmt, exp_inter, hs, 400 + l * 32 + e, had);
                    let dm = quantize_mat(fmt, hs, exp_inter, 600 + l * 32 + e, had);
                    let base = li * rec_stride;
                    blob[base..base + gm.len()].copy_from_slice(&gm);
                    blob[base + gm.len()..base + gm.len() + um.len()].copy_from_slice(&um);
                    blob[base + gm.len() + um.len()..base + rec_payload].copy_from_slice(&dm);
                }
                wm.add_tensor_with_flags(&fmt.tensor_name(l), fmt.dtype(), &[eids.len() as u64, rec_stride as u64], had | TENSOR_FLAG_EXPERT_ALIGN_4K, &blob).unwrap();
            }
            let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            wm.add_tensor(&format!("blk.{l}.exps_map"), DType::U16, &[num_experts as u64], &map_bytes).unwrap();
        }
        wm.finish().unwrap();
    }
    let mm = Arc::new(Qwen35CpuModel::load(WeightSource::open(&pmix).unwrap()).unwrap());
    let _ = std::fs::remove_file(&pmix);
    let mut s_seq = Qwen35CpuSession::new(Arc::clone(&mm), 64, 2);
    for (i, &t) in prompt.iter().enumerate() {
        s_seq.forward_token(t, i + 1 == prompt.len()).unwrap();
    }
    let mut s_pre = Qwen35CpuSession::new(Arc::clone(&mm), 64, 2);
    s_pre.prefill_tokens(&prompt).unwrap();
    assert!(s_seq.logits.iter().all(|v| v.is_finite()));
    assert_eq!(
        s_pre.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s_seq.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "mixed packed-record prefill vs decode logits mismatch"
    );
}

#[test]
fn gqa_dense_moe_rotated_trunk_had64_and_packed_experts_cpu_parity() {
    use aegon_core::config::MoeFfnConfig;
    use aegon_core::format::{
        AegonWriter, ArchId, DType, EXPERT_ALIGN, ExpertDType, TENSOR_FLAG_EXPERT_ALIGN_4K,
        align_up, encode_expert_map_entry,
    };
    use aegon_core::quant::{
        fwht_inplace, q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset,
        q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
        q4_row_stride_bytes, quantize_row_packed_q4_g32, quantize_row_q2_g64,
        quantize_row_q3_g32, quantize_row_q4_g32_mse,
    };

    let vocab = 64usize;
    let hs = 128usize;
    let dense_inter = 128usize;
    let exp_inter = 128usize;
    let shared_inter = 128usize;
    let num_experts = 6usize;
    let top_k = 2usize;
    let num_layers = 3usize;
    let first_moe_layer = 1usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 32usize;

    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: dense_inter,
        num_hidden_layers: num_layers,
        full_attention_interval: 1,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        rotary_dim: hd,
        mrope_sections: Qwen35Config::default_mrope_sections(hd),
        rope_theta: 5_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
        qk_norm: false,
        gated_attention: true,
        attention_scale: 1.0 / (hd as f32).sqrt(),
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k,
            expert_intermediate: exp_inter,
            shared_intermediate: shared_inter,
            first_moe_layer,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
        conv_mix: None,
    };
    let cfg_bytes = cfg.to_json_bytes();
    let mut tok_bytes = Vec::new();
    tok_bytes.extend_from_slice(b"AEGTOK1\0");
    tok_bytes.extend_from_slice(&(vocab as u32).to_le_bytes());
    tok_bytes.extend_from_slice(&0u32.to_le_bytes());
    tok_bytes.extend_from_slice(&0u32.to_le_bytes());
    tok_bytes.extend_from_slice(&1u32.to_le_bytes());
    tok_bytes.extend_from_slice(&1u32.to_le_bytes());
    for b in 0..256u32 {
        tok_bytes.extend_from_slice(&(b % vocab as u32).to_le_bytes());
    }
    for id in 0..vocab {
        let s = format!("t{id}");
        tok_bytes.extend_from_slice(&(s.len() as u16).to_le_bytes());
        tok_bytes.extend_from_slice(s.as_bytes());
    }
    tok_bytes.push(0);

    let make_f32_vec = |n: usize, val: f32| -> Vec<u8> {
        (0..n).flat_map(|_| val.to_le_bytes()).collect()
    };
    let hash_f32 = |seed: usize, r: usize, c: usize, scale: f32| -> f32 {
        let mut x = (seed as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (r as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        let u = ((x >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let make_q4_rp = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let rs = q4_row_stride_bytes(cols);
        let mut out = vec![0u8; rows * rs];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for c in 0..cols {
                row[c] = hash_f32(seed, r, c, 0.35);
            }
            quantize_row_packed_q4_g32(&row, &mut out[r * rs..(r + 1) * rs]);
        }
        out
    };
    let quantize_mat = |edt: ExpertDType, rows: usize, cols: usize, seed: usize, had: u32| -> Vec<u8> {
        let mut row = vec![0.0f32; cols];
        match edt {
            ExpertDType::Q2G64 => {
                let sc_off = q2_g64_scales_offset(rows, cols);
                let mut out = vec![0u8; q2_g64_total_bytes(rows, cols)];
                let mut sc = vec![0u16; cols / 64];
                let q_s = cols / 4;
                let sc_s = (cols / 64) * 2;
                for r in 0..rows {
                    for c in 0..cols {
                        row[c] = hash_f32(seed, r, c, 0.12);
                    }
                    if had > 0 { fwht_inplace(&mut row, had); }
                    let (q_p, sc_p) = out.split_at_mut(sc_off);
                    quantize_row_q2_g64(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                    for (g, &h) in sc.iter().enumerate() {
                        sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                out
            }
            ExpertDType::Q3G32 => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let mut out = vec![0u8; q3_g32_total_bytes(rows, cols)];
                let mut sc = vec![0u16; cols / 32];
                let lo2_s = cols / 4;
                let hi1_s = cols / 8;
                let sc_s = (cols / 32) * 2;
                for r in 0..rows {
                    for c in 0..cols {
                        row[c] = hash_f32(seed, r, c, 0.12);
                    }
                    if had > 0 { fwht_inplace(&mut row, had); }
                    let (lo2_p, rest) = out.split_at_mut(hi1_off);
                    let (hi1_p, sc_p) = rest.split_at_mut(sc_off - hi1_off);
                    quantize_row_q3_g32(
                        &row,
                        &mut lo2_p[r * lo2_s..(r + 1) * lo2_s],
                        &mut hi1_p[r * hi1_s..(r + 1) * hi1_s],
                        &mut sc,
                    );
                    for (g, &h) in sc.iter().enumerate() {
                        sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                out
            }
            ExpertDType::Q4G32 => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
                let mut sc = vec![0u16; cols / 32];
                let q_s = cols / 2;
                let sc_s = (cols / 32) * 2;
                for r in 0..rows {
                    for c in 0..cols {
                        row[c] = hash_f32(seed, r, c, 0.12);
                    }
                    if had > 0 { fwht_inplace(&mut row, had); }
                    let (q_p, sc_p) = out.split_at_mut(sc_off);
                    quantize_row_q4_g32_mse(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                    for (g, &h) in sc.iter().enumerate() {
                        sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                out
            }
            ExpertDType::Q2G32 => unreachable!(),
        }
    };

    let make_bf16_mat = |rows: usize, cols: usize, seed: usize, had: u32| -> Vec<u8> {
        let mut row = vec![0.0f32; cols];
        let mut out = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                row[c] = hash_f32(seed, r, c, 0.12);
            }
            if had > 0 {
                fwht_inplace(&mut row, had);
            }
            for &v in &row {
                let b = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        out
    };

    let build_file = |tag: &str, trunk_had: u32, trunk_bf16: bool, mismatch_qkv: bool| -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "aegon_cpu_rot_trunk_{tag}_{}.aegon",
            std::process::id()
        ));
        let mut wr = AegonWriter::create(&p, ArchId::GqaDense, &cfg_bytes, &tok_bytes).unwrap();
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &make_q4_rp(vocab, hs, 1)).unwrap();
        let lm_dt = if trunk_bf16 { DType::BF16 } else { DType::Q4G32 };
        let lm_bytes = if trunk_bf16 {
            make_bf16_mat(vocab, hs, 2, 0)
        } else {
            quantize_mat(ExpertDType::Q4G32, vocab, hs, 2, 0)
        };
        wr.add_tensor("output.weight", lm_dt, &[vocab as u64, hs as u64], &lm_bytes).unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();

        let add_trunk = |wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, seed: usize, had: u32| {
            if trunk_bf16 {
                wr.add_tensor_with_flags(name, DType::BF16, &[rows as u64, cols as u64], had, &make_bf16_mat(rows, cols, seed, had)).unwrap();
            } else {
                wr.add_tensor_with_flags(name, DType::Q4G32, &[rows as u64, cols as u64], had, &quantize_mat(ExpertDType::Q4G32, rows, cols, seed, had)).unwrap();
            }
        };

        let q_rows = cfg.attn_q_rows();
        let kv_dim = n_kv * hd;
        let q_dim = n_heads * hd;
        for l in 0..num_layers {
            let pfx = format!("blk.{l}");
            wr.add_tensor(&format!("{pfx}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            wr.add_tensor(&format!("{pfx}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            let k_had = if mismatch_qkv && l == 0 { 0 } else { trunk_had };
            add_trunk(&mut wr, &format!("{pfx}.attn_q.weight"), q_rows, hs, 10 + l, trunk_had);
            add_trunk(&mut wr, &format!("{pfx}.attn_k.weight"), kv_dim, hs, 20 + l, k_had);
            add_trunk(&mut wr, &format!("{pfx}.attn_v.weight"), kv_dim, hs, 30 + l, trunk_had);
            add_trunk(&mut wr, &format!("{pfx}.attn_output.weight"), hs, q_dim, 40 + l, trunk_had);
            if !cfg.is_moe_layer(l) {
                add_trunk(&mut wr, &format!("{pfx}.ffn_gate.weight"), dense_inter, hs, 50 + l, trunk_had);
                add_trunk(&mut wr, &format!("{pfx}.ffn_up.weight"), dense_inter, hs, 60 + l, trunk_had);
                add_trunk(&mut wr, &format!("{pfx}.ffn_down.weight"), hs, dense_inter, 70 + l, trunk_had);
            } else {
                let rw: Vec<u8> = (0..num_experts * hs)
                    .flat_map(|i| ((((i * 11 + l * 29) % 23) as f32 - 11.0) * 0.02).to_le_bytes())
                    .collect();
                let rb: Vec<u8> = (0..num_experts)
                    .flat_map(|e| ((e as f32) * 0.5).to_le_bytes())
                    .collect();
                wr.add_tensor(&format!("{pfx}.ffn_gate_inp.weight"), DType::F32, &[num_experts as u64, hs as u64], &rw).unwrap();
                wr.add_tensor(&format!("{pfx}.exp_probs_b.bias"), DType::F32, &[num_experts as u64], &rb).unwrap();
                add_trunk(&mut wr, &format!("{pfx}.ffn_gate_shexp.weight"), shared_inter, hs, 80 + l, trunk_had);
                add_trunk(&mut wr, &format!("{pfx}.ffn_up_shexp.weight"), shared_inter, hs, 90 + l, trunk_had);
                add_trunk(&mut wr, &format!("{pfx}.ffn_down_shexp.weight"), hs, shared_inter, 100 + l, trunk_had);

                let dts = [ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q3G32];
                let exp_had = 6u32;
                let mut map_u16 = vec![0u16; num_experts];
                for fmt in [ExpertDType::Q2G64, ExpertDType::Q3G32] {
                    let eids: Vec<usize> = dts.iter().enumerate().filter_map(|(e, &d)| (d == fmt).then_some(e)).collect();
                    let rec_payload = fmt.record_bytes(hs, exp_inter);
                    let rec_stride = align_up(rec_payload as u64, EXPERT_ALIGN) as usize;
                    let mut blob = vec![0u8; eids.len() * rec_stride];
                    for (li, &e) in eids.iter().enumerate() {
                        map_u16[e] = encode_expert_map_entry(fmt, li).unwrap();
                        let gm = quantize_mat(fmt, exp_inter, hs, 200 + l * 32 + e, exp_had);
                        let um = quantize_mat(fmt, exp_inter, hs, 400 + l * 32 + e, exp_had);
                        let dm = quantize_mat(fmt, hs, exp_inter, 600 + l * 32 + e, exp_had);
                        let base = li * rec_stride;
                        blob[base..base + gm.len()].copy_from_slice(&gm);
                        blob[base + gm.len()..base + gm.len() + um.len()].copy_from_slice(&um);
                        blob[base + gm.len() + um.len()..base + rec_payload].copy_from_slice(&dm);
                    }
                    wr.add_tensor_with_flags(&fmt.tensor_name(l), fmt.dtype(), &[eids.len() as u64, rec_stride as u64], exp_had | TENSOR_FLAG_EXPERT_ALIGN_4K, &blob).unwrap();
                }
                let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                wr.add_tensor(&format!("{pfx}.exps_map"), DType::U16, &[num_experts as u64], &map_bytes).unwrap();
            }
        }
        wr.finish().unwrap();
        p
    };

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    };

    let p_bf_u = build_file("bf_unrot", 0, true, false);
    let p_bf_r = build_file("bf_rot64", 6, true, false);
    let p_q4_u = build_file("q4_unrot", 0, false, false);
    let p_q4_r = build_file("q4_rot64", 6, false, false);
    let p_bad = build_file("bad_qkv", 6, false, true);

    assert!(Qwen35CpuModel::load(WeightSource::open(&p_bad).unwrap()).is_err());

    let m_bf_u = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p_bf_u).unwrap()).unwrap());
    let m_bf_r = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p_bf_r).unwrap()).unwrap());
    let m_q4_u = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p_q4_u).unwrap()).unwrap());
    let m_q4_r = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p_q4_r).unwrap()).unwrap());
    for p in [&p_bf_u, &p_bf_r, &p_q4_u, &p_q4_r, &p_bad] {
        let _ = std::fs::remove_file(p);
    }

    let prompt = [3u32, 11, 19, 7, 25];
    let mut s_bf_u = Qwen35CpuSession::new(Arc::clone(&m_bf_u), 64, 2);
    let mut s_bf_r = Qwen35CpuSession::new(Arc::clone(&m_bf_r), 64, 2);
    for (i, &t) in prompt.iter().enumerate() {
        let want = i + 1 == prompt.len();
        s_bf_u.forward_token(t, want).unwrap();
        s_bf_r.forward_token(t, want).unwrap();
    }
    let cos_bf = cosine(&s_bf_u.logits, &s_bf_r.logits);
    assert!(
        cos_bf > 0.9999,
        "BF16 rotated trunk had64 must match unrotated BF16 trunk: cos={cos_bf:.6}"
    );

    let mut s_q4_u = Qwen35CpuSession::new(Arc::clone(&m_q4_u), 64, 2);
    let mut s_q4_r = Qwen35CpuSession::new(Arc::clone(&m_q4_r), 64, 2);
    for (i, &t) in prompt.iter().enumerate() {
        let want = i + 1 == prompt.len();
        s_q4_u.forward_token(t, want).unwrap();
        s_q4_r.forward_token(t, want).unwrap();
    }
    let mut s_q4_r_pre = Qwen35CpuSession::new(Arc::clone(&m_q4_r), 64, 2);
    s_q4_r_pre.prefill_tokens(&prompt).unwrap();
    assert!(s_q4_r.logits.iter().all(|v| v.is_finite()));
    assert_eq!(
        s_q4_r_pre.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s_q4_r.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "rotated trunk+shared+packed-experts prefill vs decode logits mismatch"
    );
    let cos_q4_vs_bf = cosine(&s_bf_u.logits, &s_q4_r.logits);
    assert!(
        cos_q4_vs_bf > 0.95,
        "Q4 rotated trunk vs BF16 reference cosine too low: {cos_q4_vs_bf:.6}"
    );
}

fn fitq_test_rng_u32(state: &mut u64) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 16) as u32
}

fn fitq_test_sign_words(n: usize, rng: &mut u64) -> Vec<u32> {
    (0..n.div_ceil(32)).map(|_| fitq_test_rng_u32(rng)).collect()
}

fn make_fitq_dense_matrix(
    rows: usize,
    cols: usize,
    code_name: &str,
    rot_in: usize,
    rot_out: usize,
    rng: &mut u64,
) -> (Vec<u8>, Vec<u8>) {
    use aegon_core::fitq::{
        FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, dequantize_fitq_matrix_f32, fitq_code_by_name,
        pack_fitq_matrix_record,
    };

    let s_row: Vec<f32> = if code_name == "plain8" {
        (0..rows).map(|r| 0.001 + 0.00002 * (r as f32)).collect()
    } else {
        (0..rows).map(|r| 0.01 + 0.0004 * (r as f32)).collect()
    };
    let in_sw = if rot_in > 1 {
        Some(fitq_test_sign_words(cols, rng))
    } else {
        None
    };
    let out_sw = if rot_out > 1 {
        Some(fitq_test_sign_words(rows, rng))
    } else {
        None
    };
    let (code_id, unit, streams_raw) = if code_name == "plain8" {
        let raw: Vec<u8> = (0..rows * cols)
            .map(|_| (fitq_test_rng_u32(rng) & 0xFF) as u8)
            .collect();
        (FITQ_PLAIN8_CODE_ID, 1.0f32, raw)
    } else {
        let spec = fitq_code_by_name(code_name).unwrap();
        let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
        let words: Vec<u32> = (0..nw).map(|_| fitq_test_rng_u32(rng)).collect();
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
    let w_f32_bytes: Vec<u8> = w_deq.iter().flat_map(|v| v.to_le_bytes()).collect();
    (rec, w_f32_bytes)
}

fn build_dense_fitq_and_ref_pair(
    fitq_path: &std::path::Path,
    ref_path: &std::path::Path,
    layer_specs: &[[(&str, usize, usize); 7]; 2],
    seed: u64,
) {
    let vocab = 32usize;
    let hs = 64usize;
    let inter = 128usize;
    let n_layers = 2usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        num_hidden_layers: n_layers,
        full_attention_interval: 1,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        rotary_dim: hd,
        mrope_sections: Qwen35Config::default_mrope_sections(hd),
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
        qk_norm: true,
        gated_attention: false,
        attention_scale: 1.0 / (hd as f32).sqrt(),
        moe: None,
        conv_mix: None,
    };
    let dummy_tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: std::collections::HashMap::new(),
        merges: std::collections::HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelGpt2,
    };
    let cfg_json = cfg.to_json_bytes();
    let tok_bytes = dummy_tok.to_bytes();
    let mut wr_fitq =
        AegonWriter::create(fitq_path, ArchId::GqaDense, &cfg_json, &tok_bytes).unwrap();
    let mut wr_ref =
        AegonWriter::create(ref_path, ArchId::GqaDense, &cfg_json, &tok_bytes).unwrap();

    let emb = make_q4_rowpacked(vocab, hs, 1);
    let head = make_q4_soa(vocab, hs, 2);
    let out_norm = make_f32_vec(hs, 1.0);
    for wr in [&mut wr_fitq, &mut wr_ref] {
        wr.add_tensor(
            "token_embd.weight",
            DType::Q4G32,
            &[vocab as u64, hs as u64],
            &emb,
        )
        .unwrap();
        wr.add_tensor(
            "output.weight",
            DType::Q4G32,
            &[vocab as u64, hs as u64],
            &head,
        )
        .unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &out_norm)
            .unwrap();
    }

    let q_rows = cfg.attn_q_rows();
    let kv_dim = n_kv * hd;
    let q_dim = n_heads * hd;
    let mut rng = seed;
    for l in 0..n_layers {
        let p = format!("blk.{l}");
        let norm_hs = make_f32_vec(hs, 1.0);
        let norm_hd = make_f32_vec(hd, 1.0);
        for wr in [&mut wr_fitq, &mut wr_ref] {
            wr.add_tensor(
                &format!("{p}.attn_norm.weight"),
                DType::F32,
                &[hs as u64],
                &norm_hs,
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.post_attention_norm.weight"),
                DType::F32,
                &[hs as u64],
                &norm_hs,
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.attn_q_norm.weight"),
                DType::F32,
                &[hd as u64],
                &norm_hd,
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.attn_k_norm.weight"),
                DType::F32,
                &[hd as u64],
                &norm_hd,
            )
            .unwrap();
        }
        let tensors: [(&str, usize, usize); 7] = [
            ("attn_q.weight", q_rows, hs),
            ("attn_k.weight", kv_dim, hs),
            ("attn_v.weight", kv_dim, hs),
            ("attn_output.weight", hs, q_dim),
            ("ffn_gate.weight", inter, hs),
            ("ffn_up.weight", inter, hs),
            ("ffn_down.weight", hs, inter),
        ];
        for (i, (suffix, rows, cols)) in tensors.iter().enumerate() {
            let (code_name, rot_in, rot_out) = layer_specs[l][i];
            let (fitq_bytes, ref_bytes) =
                make_fitq_dense_matrix(*rows, *cols, code_name, rot_in, rot_out, &mut rng);
            let name = format!("{p}.{suffix}");
            wr_fitq
                .add_tensor_with_flags(
                    &name,
                    DType::Fitq,
                    &[*rows as u64, *cols as u64],
                    0,
                    &fitq_bytes,
                )
                .unwrap();
            wr_ref
                .add_tensor(&name, DType::F32, &[*rows as u64, *cols as u64], &ref_bytes)
                .unwrap();
        }
    }
    wr_fitq.finish().unwrap();
    wr_ref.finish().unwrap();
}

fn max_abs_diff_slice(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn check_dense_fitq_model_parity(
    fitq_model: &Arc<Qwen35CpuModel>,
    ref_model: &Arc<Qwen35CpuModel>,
    label: &str,
) -> (f32, f32, f32) {
    let prompt = [2u32, 5, 8, 11, 14, 17];
    let decode_toks = [20u32, 3, 9, 15];
    let verify_toks = [4u32, 10, 16, 22];
    let reverify_toks = [7u32, 13, 19];

    let mut s_fitq = Qwen35CpuSession::new(Arc::clone(fitq_model), 64, 2);
    let mut s_ref = Qwen35CpuSession::new(Arc::clone(ref_model), 64, 2);
    let mut s_seq = Qwen35CpuSession::new(Arc::clone(fitq_model), 64, 2);

    s_fitq.prefill_tokens(&prompt).unwrap();
    s_ref.prefill_tokens(&prompt).unwrap();
    s_seq.prefill_tokens(&prompt).unwrap();

    let mut max_logit = s_ref.logits.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let mut max_ref_err = max_abs_diff_slice(&s_fitq.logits, &s_ref.logits);

    for &tok in &decode_toks {
        s_fitq.forward_token(tok, true).unwrap();
        s_ref.forward_token(tok, true).unwrap();
        s_seq.forward_token(tok, true).unwrap();
        max_logit = max_logit.max(s_ref.logits.iter().fold(0.0f32, |m, &v| m.max(v.abs())));
        let err = max_abs_diff_slice(&s_fitq.logits, &s_ref.logits);
        max_ref_err = max_ref_err.max(err);
    }

    let mut s_seq_keep2 = Qwen35CpuSession::new(Arc::clone(fitq_model), 64, 2);
    s_seq_keep2.prefill_tokens(&prompt).unwrap();
    for &tok in &decode_toks {
        s_seq_keep2.forward_token(tok, false).unwrap();
    }
    for &tok in &verify_toks[..2] {
        s_seq_keep2.forward_token(tok, false).unwrap();
    }

    let mut seq_logits = Vec::new();
    for &tok in &verify_toks {
        s_seq.forward_token(tok, true).unwrap();
        seq_logits.push(s_seq.logits.clone());
    }

    let mut fitq_batch_logits = Vec::new();
    let mut ref_batch_logits = Vec::new();
    s_fitq
        .forward_verify_batch(&verify_toks, &mut fitq_batch_logits)
        .unwrap();
    s_ref
        .forward_verify_batch(&verify_toks, &mut ref_batch_logits)
        .unwrap();

    let mut max_seq_err = 0.0f32;
    for t in 0..verify_toks.len() {
        max_logit = max_logit.max(ref_batch_logits[t].iter().fold(0.0f32, |m, &v| m.max(v.abs())));
        let err_ref = max_abs_diff_slice(&fitq_batch_logits[t], &ref_batch_logits[t]);
        let err_seq = max_abs_diff_slice(&fitq_batch_logits[t], &seq_logits[t]);
        max_ref_err = max_ref_err.max(err_ref);
        max_seq_err = max_seq_err.max(err_seq);
    }

    s_fitq.commit_verify(verify_toks.len(), 2).unwrap();
    s_ref.commit_verify(verify_toks.len(), 2).unwrap();

    let mut seq_reverify_logits = Vec::new();
    for &tok in &reverify_toks {
        s_seq_keep2.forward_token(tok, true).unwrap();
        seq_reverify_logits.push(s_seq_keep2.logits.clone());
    }

    let mut fitq_rev_logits = Vec::new();
    let mut ref_rev_logits = Vec::new();
    s_fitq
        .forward_verify_batch(&reverify_toks, &mut fitq_rev_logits)
        .unwrap();
    s_ref
        .forward_verify_batch(&reverify_toks, &mut ref_rev_logits)
        .unwrap();

    for t in 0..reverify_toks.len() {
        max_logit = max_logit.max(ref_rev_logits[t].iter().fold(0.0f32, |m, &v| m.max(v.abs())));
        let err_ref = max_abs_diff_slice(&fitq_rev_logits[t], &ref_rev_logits[t]);
        let err_seq = max_abs_diff_slice(&fitq_rev_logits[t], &seq_reverify_logits[t]);
        max_ref_err = max_ref_err.max(err_ref);
        max_seq_err = max_seq_err.max(err_seq);
    }
    eprintln!(
        "fitq_parity_detail label={label} max_logit={max_logit:.3} max_ref_err={max_ref_err:.3e} max_seq_err={max_seq_err:.3e}"
    );
    (max_ref_err, max_seq_err, max_logit)
}

#[test]
fn gqa_dense_fitq_all_codes_and_rot_out_parity() {
    let codes: Vec<&str> = aegon_core::fitq::FITQ_CODES
        .iter()
        .map(|c| c.name)
        .chain(std::iter::once("plain8"))
        .collect();
    assert_eq!(codes.len(), 16);
    let mut worst_ref = 0.0f32;
    let mut worst_seq = 0.0f32;
    for (idx, &code) in codes.iter().enumerate() {
        let fitq_path = std::env::temp_dir().join(format!(
            "aegon_cpu_fitq_{code}_{}.aegon",
            std::process::id()
        ));
        let ref_path = std::env::temp_dir().join(format!(
            "aegon_cpu_fitq_ref_{code}_{}.aegon",
            std::process::id()
        ));
        let specs = [[(code, 64, 1); 7], [(code, 64, 32); 7]];
        build_dense_fitq_and_ref_pair(
            &fitq_path,
            &ref_path,
            &specs,
            0xC0DE_1000_0000_0001u64.wrapping_add(idx as u64 * 0x9E37_79B9),
        );
        let fitq_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&fitq_path).unwrap()).unwrap());
        let ref_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&ref_path).unwrap()).unwrap());
        let _ = std::fs::remove_file(&fitq_path);
        let _ = std::fs::remove_file(&ref_path);

        let (max_ref_err, max_seq_err, _max_logit) =
            check_dense_fitq_model_parity(&fitq_model, &ref_model, code);
        worst_ref = worst_ref.max(max_ref_err);
        worst_seq = worst_seq.max(max_seq_err);
    }
    assert!(worst_ref <= 1e-5, "worst ref err {worst_ref} > 1e-5");
    assert!(worst_seq <= 1e-5, "worst seq err {worst_seq} > 1e-5");
}

#[test]
#[should_panic(expected = "FITQ dense matvec failed during pooled GEMM")]
fn gemm_fitq_pool_reports_worker_error_without_deadlock() {
    use aegon_core::fitq::{FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record};

    let rows = 32usize;
    let cols = 64usize;
    let spec = fitq_code_by_name("fq2").unwrap();
    let streams = vec![0u8; (rows / 16) * (cols / 16) * spec.words_per_tile * 4];
    let s_row = vec![0.02f32; rows];
    let (mut bad, hdr) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 1,
            rot_out: 1,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: None,
            in_signs_words: None,
        },
    )
    .unwrap();
    let off = (hdr.srow_off_w as usize) * 4;
    bad[off..off + 4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());

    let pool = crate::pool::CpuPool::new(4);
    let batch = 8usize;
    let x_f32 = vec![0.25f32; batch * cols];
    let mut out = vec![1.0f32; batch * rows];
    crate::kernels::gemm_view_pool(
        &pool,
        aegon_core::weights::TensorView::AegonFitq {
            bytes: &bad,
            rows,
            cols,
        },
        batch,
        &x_f32,
        &[],
        &[],
        &[],
        &mut out,
    );
}

#[test]
fn gqa_dense_fitq_mixed_codes_prefill_decode_verify() {
    let fitq_path = std::env::temp_dir().join(format!(
        "aegon_cpu_fitq_mixed_{}.aegon",
        std::process::id()
    ));
    let ref_path = std::env::temp_dir().join(format!(
        "aegon_cpu_fitq_mixed_ref_{}.aegon",
        std::process::id()
    ));
    let specs = [
        [
            ("fq1p5", 64, 1),
            ("fq2", 64, 1),
            ("fq2p5", 64, 1),
            ("fq3", 64, 1),
            ("fq3p5", 64, 1),
            ("fq4", 64, 1),
            ("plain8", 64, 1),
        ],
        [
            ("fq1p5", 64, 32),
            ("fq2", 64, 32),
            ("fq2p5", 64, 32),
            ("fq3", 64, 32),
            ("fq3p5", 64, 32),
            ("fq4", 64, 32),
            ("plain8", 64, 32),
        ],
    ];
    build_dense_fitq_and_ref_pair(&fitq_path, &ref_path, &specs, 0xFACE_B00C_DEAD_BEEFu64);
    let fitq_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&fitq_path).unwrap()).unwrap());
    let ref_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&ref_path).unwrap()).unwrap());
    let _ = std::fs::remove_file(&fitq_path);
    let _ = std::fs::remove_file(&ref_path);

    let (max_ref_err, max_seq_err, _max_logit) =
        check_dense_fitq_model_parity(&fitq_model, &ref_model, "mixed");
    assert!(max_ref_err <= 1e-5, "mixed ref err {max_ref_err} > 1e-5");
    assert!(max_seq_err <= 1e-5, "mixed seq err {max_seq_err} > 1e-5");
}

fn build_synth_fitq_expert_record(
    hs: usize,
    inter: usize,
    code_name: &str,
    gu_ri: usize,
    gu_ro: usize,
    dn_ri: usize,
    dn_ro: usize,
    seed: u64,
) -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>) {
    use aegon_core::fitq::{
        FitqMatrixPackInput, decode_packed_rotated_f32, decode_signs, fitq_code_by_name,
        pack_fitq_expert_record_from_parts, unrotate_weight_f64_to_f32,
    };
    let cs = fitq_code_by_name(code_name).unwrap();
    let gen_streams = |rows: usize, cols: usize, s: u64| -> Vec<u8> {
        let nw = (rows / 16) * (cols / 16) * cs.words_per_tile;
        (0..nw)
            .flat_map(|w| {
                ((s as u32).wrapping_mul(0x9E37_79B9) ^ (w as u32).wrapping_mul(0x85EB_CA6B))
                    .to_le_bytes()
            })
            .collect()
    };
    let to_u32 = |raw: &[u8]| -> Vec<u32> {
        raw.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let gu_raw = gen_streams(2 * inter, hs, seed + 1);
    let dn_raw = gen_streams(hs, inter, seed + 2);
    let gu_sr: Vec<f32> = (0..2 * inter)
        .map(|r| 0.015 + 0.0005 * ((r + seed as usize) % 13) as f32)
        .collect();
    let dn_sr: Vec<f32> = (0..hs)
        .map(|r| 0.012 + 0.0004 * ((r + seed as usize) % 11) as f32)
        .collect();
    let gu_in_sw = (gu_ri > 1).then(|| vec![0x5A3C_96F0u32 ^ (seed as u32); hs.div_ceil(32)]);
    let gu_out_sw = (gu_ro > 1).then(|| vec![0x33CC_0F55u32 ^ (seed as u32); (2 * inter).div_ceil(32)]);
    let dn_in_sw = (dn_ri > 1).then(|| vec![0xA55A_3C69u32 ^ (seed as u32); inter.div_ceil(32)]);
    let dn_out_sw = (dn_ro > 1).then(|| vec![0xF00F_1234u32 ^ (seed as u32); hs.div_ceil(32)]);

    let gu_in = FitqMatrixPackInput {
        code_id: cs.id,
        rot_in: gu_ri,
        rot_out: gu_ro,
        unit: cs.default_unit,
        streams_or_u8: &gu_raw,
        s_row: &gu_sr,
        out_signs_words: gu_out_sw.as_deref(),
        in_signs_words: gu_in_sw.as_deref(),
    };
    let dn_in = FitqMatrixPackInput {
        code_id: cs.id,
        rot_in: dn_ri,
        rot_out: dn_ro,
        unit: cs.default_unit,
        streams_or_u8: &dn_raw,
        s_row: &dn_sr,
        out_signs_words: dn_out_sw.as_deref(),
        in_signs_words: dn_in_sw.as_deref(),
    };
    let (rec, _hdr) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();

    let gu_rot =
        decode_packed_rotated_f32(cs, 2 * inter, hs, &to_u32(&gu_raw), cs.default_unit, &gu_sr)
            .unwrap();
    let dn_rot =
        decode_packed_rotated_f32(cs, hs, inter, &to_u32(&dn_raw), cs.default_unit, &dn_sr)
            .unwrap();
    let gu_in_neg = gu_in_sw.as_deref().map(|w| decode_signs(w, hs, gu_ri).unwrap());
    let gu_out_neg = gu_out_sw
        .as_deref()
        .map(|w| decode_signs(w, 2 * inter, gu_ro).unwrap());
    let dn_in_neg = dn_in_sw
        .as_deref()
        .map(|w| decode_signs(w, inter, dn_ri).unwrap());
    let dn_out_neg = dn_out_sw.as_deref().map(|w| decode_signs(w, hs, dn_ro).unwrap());
    let g_w = unrotate_weight_f64_to_f32(
        &gu_rot[..inter * hs],
        inter,
        hs,
        gu_ri,
        gu_in_neg.as_deref(),
        gu_ro,
        gu_out_neg.as_deref().map(|s| &s[..inter]),
    )
    .unwrap();
    let u_w = unrotate_weight_f64_to_f32(
        &gu_rot[inter * hs..],
        inter,
        hs,
        gu_ri,
        gu_in_neg.as_deref(),
        gu_ro,
        gu_out_neg.as_deref().map(|s| &s[inter..]),
    )
    .unwrap();
    let d_w = unrotate_weight_f64_to_f32(
        &dn_rot,
        hs,
        inter,
        dn_ri,
        dn_in_neg.as_deref(),
        dn_ro,
        dn_out_neg.as_deref(),
    )
    .unwrap();
    (rec, g_w, u_w, d_w)
}

#[allow(clippy::too_many_arguments)]
fn write_tiny_fitq_moe_aegon(
    path: &std::path::Path,
    hs: usize,
    exp_inter: usize,
    shared_inter: usize,
    num_experts: usize,
    top_k: usize,
    first_moe_layer: usize,
    num_layers: usize,
    dense_layer_has_fitq: bool,
    expert_specs: &[(&str, usize, usize, usize, usize)],
) -> Vec<Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
    use aegon_core::format::{EXPERT_ALIGN, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up, encode_fitq_layer_dir};
    let vocab = 32usize;
    let dense_inter = 64usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = hs / n_heads;
    let moe = MoeFfnConfig {
        num_experts,
        top_k,
        expert_intermediate: exp_inter,
        shared_intermediate: shared_inter,
        first_moe_layer,
        routed_scaling: 3.66,
        norm_eps: 1e-20,
    };
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: dense_inter,
        num_hidden_layers: num_layers,
        full_attention_interval: 1,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        rotary_dim: hd,
        mrope_sections: Qwen35Config::default_mrope_sections(hd),
        rope_theta: 5_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
        qk_norm: false,
        gated_attention: true,
        attention_scale: Qwen35Config::default_attention_scale(hd),
        moe: Some(moe),
        conv_mix: None,
    };
    let dummy_tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: std::collections::HashMap::new(),
        merges: std::collections::HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelGpt2,
    };
    let mut wr = AegonWriter::create(
        path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    let make_f32_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        (0..rows * cols)
            .flat_map(|i| ((((i * 13 + seed * 19) % 31) as f32 - 15.0) * 0.015).to_le_bytes())
            .collect()
    };
    wr.add_tensor(
        "token_embd.weight",
        DType::F32,
        &[vocab as u64, hs as u64],
        &make_f32_mat(vocab, hs, 1),
    )
    .unwrap();
    wr.add_tensor(
        "output.weight",
        DType::F32,
        &[vocab as u64, hs as u64],
        &make_f32_mat(vocab, hs, 2),
    )
    .unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
        .unwrap();

    let q_rows = cfg.attn_q_rows();
    let kv_dim = n_kv * hd;
    let q_dim = n_heads * hd;
    let mut ref_weights = Vec::new();
    for l in 0..num_layers {
        let p = format!("blk.{l}");
        wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
            .unwrap();
        wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
            .unwrap();
        wr.add_tensor(&format!("{p}.attn_q.weight"), DType::F32, &[q_rows as u64, hs as u64], &make_f32_mat(q_rows, hs, 10 + l))
            .unwrap();
        wr.add_tensor(&format!("{p}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &make_f32_mat(kv_dim, hs, 20 + l))
            .unwrap();
        wr.add_tensor(&format!("{p}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &make_f32_mat(kv_dim, hs, 30 + l))
            .unwrap();
        wr.add_tensor(&format!("{p}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &make_f32_mat(hs, q_dim, 40 + l))
            .unwrap();

        let write_fitq = cfg.is_moe_layer(l) || (dense_layer_has_fitq && l == 0);
        if !cfg.is_moe_layer(l) {
            wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::F32, &[dense_inter as u64, hs as u64], &make_f32_mat(dense_inter, hs, 50 + l))
                .unwrap();
            wr.add_tensor(&format!("{p}.ffn_up.weight"), DType::F32, &[dense_inter as u64, hs as u64], &make_f32_mat(dense_inter, hs, 60 + l))
                .unwrap();
            wr.add_tensor(&format!("{p}.ffn_down.weight"), DType::F32, &[hs as u64, dense_inter as u64], &make_f32_mat(hs, dense_inter, 70 + l))
                .unwrap();
        } else {
            let mut rw = Vec::with_capacity(num_experts * hs * 4);
            for i in 0..num_experts * hs {
                let v = (((i * 11 + l * 29) % 23) as f32 - 11.0) * 0.025;
                rw.extend_from_slice(&v.to_le_bytes());
            }
            wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[num_experts as u64, hs as u64], &rw)
                .unwrap();
            let mut rb = Vec::with_capacity(num_experts * 4);
            for e in 0..num_experts {
                let v = ((e as f32) - (num_experts as f32) * 0.5) * 0.03;
                rb.extend_from_slice(&v.to_le_bytes());
            }
            wr.add_tensor(&format!("{p}.exp_probs_b.bias"), DType::F32, &[num_experts as u64], &rb)
                .unwrap();
            if shared_inter > 0 {
                wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::F32, &[shared_inter as u64, hs as u64], &make_f32_mat(shared_inter, hs, 80 + l))
                    .unwrap();
                wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::F32, &[shared_inter as u64, hs as u64], &make_f32_mat(shared_inter, hs, 90 + l))
                    .unwrap();
                wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::F32, &[hs as u64, shared_inter as u64], &make_f32_mat(hs, shared_inter, 100 + l))
                    .unwrap();
            }
        }
        if write_fitq {
            let mut recs = Vec::with_capacity(num_experts);
            let mut layer_refs = Vec::with_capacity(num_experts);
            let dir_bytes = align_up((16 + num_experts * 16) as u64, EXPERT_ALIGN);
            let mut cur_rel = dir_bytes;
            let mut entries = Vec::with_capacity(num_experts);
            for eid in 0..num_experts {
                let (cname, gu_ri, gu_ro, dn_ri, dn_ro) = expert_specs[(l + eid) % expert_specs.len()];
                let (rec, g_w, u_w, d_w) = build_synth_fitq_expert_record(
                    hs,
                    exp_inter,
                    cname,
                    gu_ri,
                    gu_ro,
                    dn_ri,
                    dn_ro,
                    (l * 100 + eid + 1) as u64,
                );
                let plen = rec.len() as u32;
                let pad_len = align_up(rec.len() as u64, EXPERT_ALIGN) as u32;
                entries.push((cur_rel, plen, pad_len));
                cur_rel += pad_len as u64;
                recs.push(rec);
                layer_refs.push((g_w, u_w, d_w));
            }
            let dir = encode_fitq_layer_dir(&entries);
            let tidx = wr
                .begin_streaming_tensor_with_flags(
                    &format!("{p}.exps_fitq"),
                    DType::Fitq,
                    &[cur_rel],
                    TENSOR_FLAG_EXPERT_ALIGN_4K,
                )
                .unwrap();
            wr.write_tensor_chunk(tidx, &dir).unwrap();
            for (rec, &(_, _, pad_len)) in recs.iter().zip(entries.iter()) {
                wr.write_tensor_chunk(tidx, rec).unwrap();
                let pad = pad_len as usize - rec.len();
                if pad > 0 {
                    wr.write_tensor_chunk(tidx, &vec![0u8; pad]).unwrap();
                }
            }
            ref_weights.push(layer_refs);
        } else {
            ref_weights.push(Vec::new());
        }
    }
    wr.finish().unwrap();
    ref_weights
}

#[test]
fn gqa_dense_moe_fitq_mixed_codes_verify_batch_and_f32_ref() {
    let hs = 64usize;
    let inter = 64usize;
    let num_experts = 6usize;
    let specs: [(&str, usize, usize, usize, usize); 6] = [
        ("fq1p5", 64, 1, 1, 1),
        ("fq2", 64, 32, 64, 32),
        ("fq2p5", 64, 1, 64, 1),
        ("fq3", 1, 1, 64, 32),
        ("fq3p5", 64, 32, 1, 32),
        ("fq4", 64, 64, 64, 64),
    ];
    let path = std::env::temp_dir().join(format!(
        "aegon_cpu_gqa_moe_fitq_{}.aegon",
        std::process::id()
    ));
    let ref_weights = write_tiny_fitq_moe_aegon(&path, hs, inter, 64, num_experts, 3, 1, 3, false, &specs);
    let ws = WeightSource::open(&path).unwrap();
    let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());
    let _ = std::fs::remove_file(&path);

    let x_in: Vec<f32> = (0..hs).map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.08).collect();
    let selected: Vec<(usize, f32)> = (0..num_experts)
        .map(|e| (e, ((e + 1) as f32) / ((num_experts * (num_experts + 1) / 2) as f32)))
        .collect();
    let pool = CpuPool::new(2);
    let mut eouts = vec![0.0f32; num_experts * hs];
    let mut got_sum = vec![0.0f32; hs];
    crate::qwen4_moe::run_fitq_moe_experts_parallel(
        &pool,
        &model.weights,
        1,
        &selected,
        &x_in,
        inter,
        hs,
        &mut eouts,
        &mut got_sum,
    )
    .unwrap();

    let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
        let mut y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += (w[r * cols + c] as f64) * (x[c] as f64);
            }
            y[r] = acc as f32;
        }
        y
    };
    let mut ref_sum = vec![0.0f32; hs];
    for &(eid, w) in &selected {
        let (ref g_w, ref u_w, ref d_w) = ref_weights[1][eid];
        let g = matvec(g_w, inter, hs, &x_in);
        let u = matvec(u_w, inter, hs, &x_in);
        let mid: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| silu(gv) * uv).collect();
        let d = matvec(d_w, hs, inter, &mid);
        for i in 0..hs {
            ref_sum[i] += w * d[i];
        }
    }
    let (mut dot, mut na, mut nb, mut max_diff) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for i in 0..hs {
        dot += (got_sum[i] as f64) * (ref_sum[i] as f64);
        na += (got_sum[i] as f64) * (got_sum[i] as f64);
        nb += (ref_sum[i] as f64) * (ref_sum[i] as f64);
        max_diff = max_diff.max((got_sum[i] - ref_sum[i]).abs());
    }
    let cos = dot / (na * nb).sqrt();
    assert!(cos > 0.9999, "fitq moe ref cos={cos} max_diff={max_diff}");
    assert!(max_diff < 0.05, "fitq moe ref max_diff={max_diff} cos={cos}");

    let prefix = [3u32, 7, 11];
    let batch = [5u32, 9, 13, 17];
    let mut s1 = Qwen35CpuSession::new(Arc::clone(&model), 32, 1);
    let mut s4 = Qwen35CpuSession::new(Arc::clone(&model), 32, 4);
    s1.prefill_tokens(&prefix).unwrap();
    s4.prefill_tokens(&prefix).unwrap();
    let b1: Vec<u32> = s1.logits.iter().map(|v| v.to_bits()).collect();
    let b4: Vec<u32> = s4.logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(b1, b4, "fitq moe 1-thread vs 4-thread logits must be bit-identical");

    for b in 1..=4 {
        let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
        let mut bat = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
        seq.prefill_tokens(&prefix).unwrap();
        bat.prefill_tokens(&prefix).unwrap();
        let mut seq_logits = Vec::new();
        for &tok in &batch[..b] {
            seq.forward_token(tok, true).unwrap();
            seq_logits.push(seq.logits.clone());
        }
        let mut bat_logits = Vec::new();
        bat.forward_verify_batch(&batch[..b], &mut bat_logits).unwrap();
        for t in 0..b {
            let a: Vec<u32> = seq_logits[t].iter().map(|v| v.to_bits()).collect();
            let c: Vec<u32> = bat_logits[t].iter().map(|v| v.to_bits()).collect();
            assert_eq!(a, c, "fitq moe B={b} row={t} verify logits mismatch");
        }
        if b >= 2 {
            bat.commit_verify(b, 1).unwrap();
            let mut seq_after = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
            seq_after.prefill_tokens(&prefix).unwrap();
            seq_after.forward_token(batch[0], false).unwrap();
            seq_after.forward_token(2, true).unwrap();
            bat.forward_token(2, true).unwrap();
            let a: Vec<u32> = seq_after.logits.iter().map(|v| v.to_bits()).collect();
            let c: Vec<u32> = bat.logits.iter().map(|v| v.to_bits()).collect();
            assert_eq!(a, c, "fitq moe B={b} post-commit_verify(keep=1) mismatch");
        }
    }
}

#[test]
fn gqa_dense_moe_fitq_top_k_12_and_16_and_dense_rejection() {
    let path = std::env::temp_dir().join(format!(
        "aegon_cpu_gqa_moe_fitq_topk_{}.aegon",
        std::process::id()
    ));
    let specs: [(&str, usize, usize, usize, usize); 6] = [
        ("fq1p5", 64, 1, 1, 1),
        ("fq2", 64, 32, 64, 32),
        ("fq2p5", 64, 1, 64, 1),
        ("fq3", 1, 1, 64, 32),
        ("fq3p5", 64, 32, 1, 32),
        ("fq4", 64, 64, 64, 64),
    ];
    write_tiny_fitq_moe_aegon(&path, 64, 64, 32, 16, 16, 1, 2, false, &specs);

    let run_with_k = |k: usize| -> Vec<f32> {
        let model = aegon_core::config::with_moe_top_k(Some(k), || {
            let ws = WeightSource::open(&path).unwrap();
            Arc::new(Qwen35CpuModel::load(ws).unwrap())
        });
        assert_eq!(model.cfg.moe.as_ref().unwrap().top_k, k);
        let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 16, 2);
        let mut bat = Qwen35CpuSession::new(Arc::clone(&model), 16, 2);
        seq.prefill_tokens(&[1, 4]).unwrap();
        bat.prefill_tokens(&[1, 4]).unwrap();
        seq.forward_token(7, true).unwrap();
        let mut bat_logits = Vec::new();
        bat.forward_verify_batch(&[7, 9], &mut bat_logits).unwrap();
        let a: Vec<u32> = seq.logits.iter().map(|v| v.to_bits()).collect();
        let c: Vec<u32> = bat_logits[0].iter().map(|v| v.to_bits()).collect();
        assert_eq!(a, c, "top_k={k} single vs verify row 0 mismatch");
        seq.logits
    };
    let logits_12 = run_with_k(12);
    let logits_16 = run_with_k(16);
    assert!(
        max_abs_diff_slice(&logits_12, &logits_16) > 1e-4,
        "top_k=12 and top_k=16 should produce distinct logits"
    );
    let _ = std::fs::remove_file(&path);

    let bad_path = std::env::temp_dir().join(format!(
        "aegon_cpu_gqa_moe_fitq_bad_dense_{}.aegon",
        std::process::id()
    ));
    write_tiny_fitq_moe_aegon(&bad_path, 64, 64, 32, 2, 1, 1, 2, true, &specs);
    let err = WeightSource::open(&bad_path)
        .err()
        .expect("dense layer with exps_fitq must be rejected");
    assert!(err.contains("outside MoE layer range"), "unexpected error: {err}");
    let _ = std::fs::remove_file(&bad_path);
}
