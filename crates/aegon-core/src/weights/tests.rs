use super::*;
use crate::format::AegonWriter;
use crate::quant::{quantize_matrix_q3_g32, quantize_matrix_q4_g32};

#[test]
fn aegon_q3_g32_weight_source_roundtrip() {
    let rows = 16usize;
    let cols = 512usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.17).sin()) * 0.6)
        .collect();
    let q3_bytes = quantize_matrix_q3_g32(&w, rows, cols);
    let q4_bytes = quantize_matrix_q4_g32(&w, rows, cols);

    let path = std::env::temp_dir().join(format!(
        "aegon_q3_roundtrip_test_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::Gemma4Text, b"{}", b"").unwrap();
        wr.add_tensor("l1.gate", DType::Q3G32, &[rows as u64, cols as u64], &q3_bytes)
            .unwrap();
        wr.add_tensor("l0.gate", DType::Q4G32, &[rows as u64, cols as u64], &q4_bytes)
            .unwrap();
        wr.finish().unwrap();
    }

    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert!(ws.is_q3_g32("l1.gate"));
    assert!(!ws.is_q3_g32("l0.gate"));
    assert!(!ws.is_q3_g32("missing"));

    assert!(matches!(
        ws.matrix("l1.gate").unwrap(),
        TensorView::AegonQ3Soa { rows: 16, cols: 512, .. }
    ));
    assert_eq!(ws.q3_soa_size_bytes("l1.gate").unwrap(), q3_bytes.len());
    let mut copy_q3 = vec![0u8; ws.q3_soa_size_bytes("l1.gate").unwrap()];
    assert_eq!(ws.write_matrix_as_q3_soa("l1.gate", &mut copy_q3).unwrap(), (rows, cols));
    assert_eq!(copy_q3, q3_bytes);

    let mut repacked_q3 = vec![0u8; ws.q3_soa_size_bytes("l0.gate").unwrap()];
    assert_eq!(
        ws.write_matrix_as_q3_soa("l0.gate", &mut repacked_q3).unwrap(),
        (rows, cols)
    );
    assert_eq!(repacked_q3.len(), q3_g32_total_bytes(rows, cols));

    let mut repacked_q4 = vec![0u8; ws.q4_soa_size_bytes("l1.gate").unwrap()];
    assert_eq!(
        ws.write_matrix_as_q4_soa("l1.gate", &mut repacked_q4).unwrap(),
        (rows, cols)
    );
    let mut row_f32 = vec![0.0f32; cols];
    ws.lookup_row_f32("l1.gate", 3, &mut row_f32).unwrap();
    let mut ref_row = vec![0.0f32; cols];
    let hi1_off = q3_g32_hi1_offset(rows, cols);
    let sc_off = q3_g32_scales_offset(rows, cols);
    dequantize_row_q3_g32_bytes(
        &q3_bytes[3 * (cols / 4)..4 * (cols / 4)],
        &q3_bytes[hi1_off + 3 * (cols / 8)..hi1_off + 4 * (cols / 8)],
        &q3_bytes[sc_off + 3 * (cols / 32) * 2..sc_off + 4 * (cols / 32) * 2],
        &mut ref_row,
    );
    assert_eq!(row_f32, ref_row);
}

#[test]
fn aegon_q2_and_hadamard_weight_source_roundtrip() {
    use crate::quant::{quantize_matrix_q2_g32, quantize_matrix_q2_g64};
    let rows = 16usize;
    let cols = 512usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.23).sin()) * 0.5)
        .collect();
    let q2_32 = quantize_matrix_q2_g32(&w, rows, cols);
    let q2_64 = quantize_matrix_q2_g64(&w, rows, cols);

    let path = std::env::temp_dir().join(format!(
        "aegon_q2_had_roundtrip_test_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenDense, b"{}", b"").unwrap();
        wr.add_tensor_with_flags("blk.1.ffn_gate.weight", DType::Q2G64, &[rows as u64, cols as u64], 6, &q2_64)
            .unwrap();
        wr.add_tensor_with_flags("blk.1.ffn_down.weight", DType::Q2G32, &[rows as u64, cols as u64], 7, &q2_32)
            .unwrap();
        wr.finish().unwrap();
    }

    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert!(ws.is_q2_g64("blk.1.ffn_gate.weight"));
    assert!(!ws.is_q2_g32("blk.1.ffn_gate.weight"));
    assert_eq!(ws.hadamard_log2("blk.1.ffn_gate.weight"), 6);

    assert!(ws.is_q2_g32("blk.1.ffn_down.weight"));
    assert!(!ws.is_q2_g64("blk.1.ffn_down.weight"));
    assert_eq!(ws.hadamard_log2("blk.1.ffn_down.weight"), 7);

    assert_eq!(ws.hadamard_log2("missing"), 0);

    assert!(matches!(
        ws.matrix("blk.1.ffn_gate.weight").unwrap(),
        TensorView::AegonQ2G64Soa { rows: 16, cols: 512, .. }
    ));
    assert!(matches!(
        ws.matrix("blk.1.ffn_down.weight").unwrap(),
        TensorView::AegonQ2G32Soa { rows: 16, cols: 512, .. }
    ));

    let mut dst64 = vec![0u8; ws.q2_g64_soa_size_bytes("blk.1.ffn_gate.weight").unwrap()];
    assert_eq!(ws.write_matrix_as_q2_g64_soa("blk.1.ffn_gate.weight", &mut dst64).unwrap(), (rows, cols));
    assert_eq!(dst64, q2_64);

    let mut dst32 = vec![0u8; ws.q2_g32_soa_size_bytes("blk.1.ffn_down.weight").unwrap()];
    assert_eq!(ws.write_matrix_as_q2_g32_soa("blk.1.ffn_down.weight", &mut dst32).unwrap(), (rows, cols));
    assert_eq!(dst32, q2_32);
}

#[test]
fn mixed_and_homogeneous_expert_format_roundtrip_and_legacy_compat() {
    let hs = 64usize;
    let inter = 64usize;
    let s_q2g64 = ExpertDType::Q2G64.record_bytes(hs, inter);
    let s_q2g32 = ExpertDType::Q2G32.record_bytes(hs, inter);
    let s_q3g32 = ExpertDType::Q3G32.record_bytes(hs, inter);
    let s_q4g32 = ExpertDType::Q4G32.record_bytes(hs, inter);
    assert!(s_q2g64 < s_q2g32 && s_q2g32 < s_q3g32 && s_q3g32 < s_q4g32);

    let make_rec = |len: usize, tag: u8| -> Vec<u8> {
        (0..len).map(|i| tag.wrapping_add((i % 251) as u8)).collect()
    };

    let path = std::env::temp_dir().join(format!(
        "aegon_mixed_experts_rt_{}.aegon",
        std::process::id()
    ));
    let l0_e0 = make_rec(s_q2g32, 10);
    let l0_e1 = make_rec(s_q2g32, 11);
    let l0_e2 = make_rec(s_q2g32, 12);
    let l0_e3 = make_rec(s_q2g32, 13);
    let mut l0_blob = Vec::new();
    for b in [&l0_e0, &l0_e1, &l0_e2, &l0_e3] {
        l0_blob.extend_from_slice(b);
    }

    let l1_recs: Vec<Vec<u8>> = (0..4).map(|e| make_rec(s_q3g32, 20 + e as u8)).collect();
    let mut l1_blob = Vec::new();
    for b in &l1_recs {
        l1_blob.extend_from_slice(b);
    }

    let l2_e0 = make_rec(s_q2g64, 30);
    let l2_e1 = make_rec(s_q3g32, 31);
    let l2_e2 = make_rec(s_q2g64, 32);
    let l2_e3 = make_rec(s_q3g32, 33);
    let mut l2_q2 = Vec::new();
    l2_q2.extend_from_slice(&l2_e0);
    l2_q2.extend_from_slice(&l2_e2);
    let mut l2_q3 = Vec::new();
    l2_q3.extend_from_slice(&l2_e1);
    l2_q3.extend_from_slice(&l2_e3);
    let l2_map_u16 = [
        encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
        encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
        encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
        encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
    ];
    let l2_map_bytes: Vec<u8> = l2_map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();

    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, b"{}", b"").unwrap();
        wr.add_tensor("blk.0.exps_q2g32", DType::Q2G32, &[4, s_q2g32 as u64], &l0_blob)
            .unwrap();
        wr.add_tensor_with_flags("blk.1.exps_q3g32", DType::Q3G32, &[4, s_q3g32 as u64], 6, &l1_blob)
            .unwrap();
        wr.add_tensor_with_flags("blk.2.exps_q2g64", DType::Q2G64, &[2, s_q2g64 as u64], 6, &l2_q2)
            .unwrap();
        wr.add_tensor_with_flags("blk.2.exps_q3g32", DType::Q3G32, &[2, s_q3g32 as u64], 6, &l2_q3)
            .unwrap();
        wr.add_tensor("blk.2.exps_map", DType::U16, &[4], &l2_map_bytes)
            .unwrap();
        wr.finish().unwrap();
    }

    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(ws.max_expert_bytes(), s_q3g32);
    assert!(ws.has_aegon_experts(0));
    assert!(ws.has_aegon_experts(1));
    assert!(ws.has_aegon_experts(2));
    assert!(!ws.has_aegon_experts(3));

    assert_eq!(ws.layer_expert_had_log2(0), 0);
    assert_eq!(ws.layer_expert_dtypes(0).unwrap(), vec![ExpertDType::Q2G32; 4]);
    assert_eq!(ws.expert_bytes(0, 0).unwrap(), l0_e0.as_slice());
    assert_eq!(ws.expert_bytes(0, 2).unwrap(), l0_e2.as_slice());
    assert_eq!(ws.aegon_q2g32_expert(0, 2).unwrap(), l0_e2.as_slice());
    let (dt, off, len, had) = ws.expert_location(0, 3).unwrap();
    assert_eq!((dt, len, had), (ExpertDType::Q2G32, s_q2g32, 0));
    assert!(off > 0);

    assert_eq!(ws.layer_expert_had_log2(1), 6);
    assert_eq!(ws.layer_expert_dtypes(1).unwrap(), vec![ExpertDType::Q3G32; 4]);
    for e in 0..4 {
        assert_eq!(ws.expert_bytes(1, e).unwrap(), l1_recs[e].as_slice());
        assert_eq!(ws.aegon_q3g32_expert(1, e).unwrap(), l1_recs[e].as_slice());
    }

    assert_eq!(ws.layer_expert_had_log2(2), 6);
    assert_eq!(
        ws.layer_expert_dtypes(2).unwrap(),
        vec![
            ExpertDType::Q2G64,
            ExpertDType::Q3G32,
            ExpertDType::Q2G64,
            ExpertDType::Q3G32
        ]
    );
    assert_eq!(ws.expert_bytes(2, 0).unwrap(), l2_e0.as_slice());
    assert_eq!(ws.expert_bytes(2, 1).unwrap(), l2_e1.as_slice());
    assert_eq!(ws.expert_bytes(2, 2).unwrap(), l2_e2.as_slice());
    assert_eq!(ws.expert_bytes(2, 3).unwrap(), l2_e3.as_slice());
    let (dt1, _, len1, had1) = ws.expert_location(2, 1).unwrap();
    assert_eq!((dt1, len1, had1), (ExpertDType::Q3G32, s_q3g32, 6));
    assert!(ws.expert_location(2, 4).is_err());
}

#[test]
fn mixed_expert_map_validation_rejects_malformed_files() {
    let s_q2 = ExpertDType::Q2G64.record_bytes(64, 64);
    let s_q3 = ExpertDType::Q3G32.record_bytes(64, 64);
    let p_q2 = vec![0u8; 2 * s_q2];
    let p_q3 = vec![0u8; 2 * s_q3];
    let u16_bytes = |vals: &[u16]| -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    };

    let check_err = |tag: &str, build: &dyn Fn(&mut AegonWriter)| {
        let path = std::env::temp_dir().join(format!(
            "aegon_bad_exps_{tag}_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, b"{}", b"").unwrap();
            build(&mut wr);
            wr.finish().unwrap();
        }
        let res = WeightSource::open(&path);
        let _ = std::fs::remove_file(&path);
        assert!(res.is_err(), "expected validation failure for case '{tag}'");
    };

    check_err("missing_map", &|wr| {
        wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
        wr.add_tensor("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], &p_q3).unwrap();
    });

    check_err("dup_entry", &|wr| {
        wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
        wr.add_tensor("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], &p_q3).unwrap();
        let map = u16_bytes(&[
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
        ]);
        wr.add_tensor("blk.0.exps_map", DType::U16, &[4], &map).unwrap();
    });

    check_err("oob_local_idx", &|wr| {
        wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
        wr.add_tensor("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], &p_q3).unwrap();
        let map = u16_bytes(&[
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q2G64, 2).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
        ]);
        wr.add_tensor("blk.0.exps_map", DType::U16, &[4], &map).unwrap();
    });

    check_err("absent_fmt", &|wr| {
        wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
        let map = u16_bytes(&[
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
        ]);
        wr.add_tensor("blk.0.exps_map", DType::U16, &[2], &map).unwrap();
    });

    check_err("len_mismatch", &|wr| {
        wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
        wr.add_tensor("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], &p_q3).unwrap();
        let map = u16_bytes(&[
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
        ]);
        wr.add_tensor("blk.0.exps_map", DType::U16, &[2], &map).unwrap();
    });

    check_err("mismatched_had", &|wr| {
        wr.add_tensor_with_flags("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], 6, &p_q2)
            .unwrap();
        wr.add_tensor_with_flags("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], 0, &p_q3)
            .unwrap();
        let map = u16_bytes(&[
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
        ]);
        wr.add_tensor("blk.0.exps_map", DType::U16, &[4], &map).unwrap();
    });

    check_err("wrong_map_dtype", &|wr| {
        wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
        let map = u16_bytes(&[
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
        ]);
        wr.add_tensor("blk.0.exps_map", DType::F16, &[2], &map).unwrap();
    });

    check_err("map_only", &|wr| {
        let map = u16_bytes(&[0u16, 1u16]);
        wr.add_tensor("blk.0.exps_map", DType::U16, &[2], &map).unwrap();
    });

    check_err("wrong_exp_dtype", &|wr| {
        wr.add_tensor("blk.0.exps_q3g32", DType::Q2G32, &[2, s_q3 as u64], &p_q3).unwrap();
    });
}

#[test]
fn aegon_matrix_explicit_dtype_dispatch() {
    use crate::quant::f32_to_f16;
    let path = std::env::temp_dir().join(format!(
        "aegon_weights_dtype_dispatch_{}.aegon",
        std::process::id()
    ));
    let f32_vals = [1.25f32, -2.5, 3.0, 4.5, -0.5, 0.25, 6.0, -7.0];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect();
    let q4_bytes = vec![0u8; q4_g32_total_bytes(2, 32)];
    let q4_rp_bytes = vec![0u8; 2 * q4_row_stride_bytes(32)];
    let q8_bytes = vec![0u8; 2 * 32 + 4];
    let q8_ple_vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.03125 - 1.0).collect();
    let mut q8_ple_bytes = vec![0u8; 2 * q8_row_stride_bytes(32)];
    for r in 0..2 {
        let rs = q8_row_stride_bytes(32);
        crate::quant::quantize_row_packed_q8_g32(
            &q8_ple_vals[r * 32..(r + 1) * 32],
            &mut q8_ple_bytes[r * rs..(r + 1) * rs],
        );
    }
    let q8_ple_bad = vec![0u8; 2 * q8_row_stride_bytes(32) - 1];
    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenDense, b"{}", b"").unwrap();
        wr.add_tensor("m_f32", DType::F32, &[2, 4], &f32_bytes).unwrap();
        wr.add_tensor("m_f16", DType::F16, &[2, 4], &f16_bytes).unwrap();
        wr.add_tensor("m_q4", DType::Q4G32, &[2, 32], &q4_bytes).unwrap();
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[2, 32], &q4_rp_bytes).unwrap();
        wr.add_tensor("per_layer_token_embd.weight", DType::Q8G32, &[2, 32], &q8_ple_bytes).unwrap();
        wr.add_tensor("ple", DType::Q8G32, &[2, 32], &q8_ple_bad).unwrap();
        wr.add_tensor("m_q8", DType::Q8G32, &[2, 32], &q8_bytes).unwrap();
        wr.add_tensor("m_u16", DType::U16, &[2, 4], &[0u8; 16]).unwrap();
        wr.add_tensor("vec_1d", DType::F32, &[4], &f32_bytes[..16]).unwrap();
        wr.finish().unwrap();
    }
    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert!(matches!(
        ws.matrix("m_f32").unwrap(),
        TensorView::Gguf { ggml_type: GgmlType::F32, rows: 2, cols: 4, .. }
    ));
    assert!(matches!(
        ws.matrix("m_f16").unwrap(),
        TensorView::Gguf { ggml_type: GgmlType::F16, rows: 2, cols: 4, .. }
    ));
    assert!(matches!(
        ws.matrix("m_q4").unwrap(),
        TensorView::AegonQ4Soa { rows: 2, cols: 32, .. }
    ));
    assert!(matches!(
        ws.matrix("token_embd.weight").unwrap(),
        TensorView::AegonQ4RowPacked { rows: 2, cols: 32, .. }
    ));
    assert!(matches!(
        ws.matrix("per_layer_token_embd.weight").unwrap(),
        TensorView::AegonQ8RowPacked { rows: 2, cols: 32, .. }
    ));
    assert!(ws.matrix("ple").is_err());
    assert!(ws.matrix("m_q8").is_err());
    assert!(ws.matrix("m_u16").is_err());
    assert!(ws.matrix("vec_1d").is_err());

    let mut row1 = [0.0f32; 4];
    ws.lookup_row_f32("m_f32", 1, &mut row1).unwrap();
    assert_eq!(row1, [-0.5, 0.25, 6.0, -7.0]);
    ws.lookup_row_f32("m_f16", 1, &mut row1).unwrap();
    assert_eq!(row1, [-0.5, 0.25, 6.0, -7.0]);
}

#[test]
fn gqa_dense_moe_format_index_accepts_contract_and_validates() {
    use crate::config::{MoeFfnConfig, Qwen35Config};
    use crate::format::TENSOR_FLAG_EXPERT_ALIGN_4K;

    let hs = 64usize;
    let inter = 64usize;
    let num_experts = 6usize;
    let cfg = Qwen35Config {
        num_hidden_layers: 3,
        hidden_size: hs,
        intermediate_size: 128,
        vocab_size: 64,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rotary_dim: 16,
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
        attention_scale: 0.25,
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k: 2,
            expert_intermediate: inter,
            shared_intermediate: 64,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
    };
    let cfg_bytes = cfg.to_json_bytes();

    let p_q2 = ExpertDType::Q2G64.record_bytes(hs, inter);
    let p_q3 = ExpertDType::Q3G32.record_bytes(hs, inter);
    let p_q4 = ExpertDType::Q4G32.record_bytes(hs, inter);
    let s_q2 = align_up(p_q2 as u64, EXPERT_ALIGN) as usize;
    let s_q3 = align_up(p_q3 as u64, EXPERT_ALIGN) as usize;
    let s_q4 = align_up(p_q4 as u64, EXPERT_ALIGN) as usize;

    let make_padded = |payload_len: usize, stride: usize, tag: u8| -> Vec<u8> {
        let mut v = vec![0u8; stride];
        for (i, b) in v[..payload_len].iter_mut().enumerate() {
            *b = tag.wrapping_add((i % 251) as u8);
        }
        v
    };

    let mut l1_q2 = Vec::new();
    for tag in [10u8, 11, 13, 14] {
        l1_q2.extend_from_slice(&make_padded(p_q2, s_q2, tag));
    }
    let mut l1_q3 = Vec::new();
    for tag in [12u8, 15] {
        l1_q3.extend_from_slice(&make_padded(p_q3, s_q3, tag));
    }
    let l1_map_u16 = [
        encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
        encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
        encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
        encode_expert_map_entry(ExpertDType::Q2G64, 2).unwrap(),
        encode_expert_map_entry(ExpertDType::Q2G64, 3).unwrap(),
        encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
    ];
    let l1_map_bytes: Vec<u8> = l1_map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut l2_q4 = Vec::new();
    for e in 0..num_experts {
        l2_q4.extend_from_slice(&make_padded(p_q4, s_q4, 40 + e as u8));
    }

    let path = std::env::temp_dir().join(format!(
        "aegon_gqa_dense_moe_idx_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg_bytes, b"").unwrap();
        wr.add_tensor_with_flags(
            "blk.1.exps_q2g64",
            DType::Q2G64,
            &[4, s_q2 as u64],
            6 | TENSOR_FLAG_EXPERT_ALIGN_4K,
            &l1_q2,
        )
        .unwrap();
        wr.add_tensor_with_flags(
            "blk.1.exps_q3g32",
            DType::Q3G32,
            &[2, s_q3 as u64],
            6 | TENSOR_FLAG_EXPERT_ALIGN_4K,
            &l1_q3,
        )
        .unwrap();
        wr.add_tensor("blk.1.exps_map", DType::U16, &[num_experts as u64], &l1_map_bytes)
            .unwrap();
        wr.add_tensor_with_flags(
            "blk.2.exps_q4g32",
            DType::Q4G32,
            &[num_experts as u64, s_q4 as u64],
            TENSOR_FLAG_EXPERT_ALIGN_4K,
            &l2_q4,
        )
        .unwrap();
        wr.finish().unwrap();
    }

    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(ws.arch(), ModelArch::GqaDense);
    assert!(!ws.has_aegon_experts(0));
    assert!(ws.has_aegon_experts(1));
    assert!(ws.has_aegon_experts(2));
    assert_eq!(ws.max_expert_bytes(), p_q4);
    assert_eq!(ws.max_expert_padded_bytes(), s_q4);
    assert_eq!(ws.layer_expert_had_log2(0), 0);
    assert_eq!(ws.layer_expert_had_log2(1), 6);
    assert_eq!(ws.layer_expert_had_log2(2), 0);
    assert_eq!(
        ws.layer_expert_dtypes(1).unwrap(),
        vec![
            ExpertDType::Q2G64,
            ExpertDType::Q2G64,
            ExpertDType::Q3G32,
            ExpertDType::Q2G64,
            ExpertDType::Q2G64,
            ExpertDType::Q3G32,
        ]
    );
    let loc_1_2 = ws.aegon_expert_location(1, 2).unwrap();
    assert!(loc_1_2.aligned_4k);
    assert_eq!(loc_1_2.file_offset % EXPERT_ALIGN, 0);
    assert_eq!(loc_1_2.payload_len, p_q3);
    assert_eq!(loc_1_2.padded_len, s_q3);
    assert_eq!(ws.expert_bytes(1, 2).unwrap(), &l1_q3[..p_q3]);
    assert_eq!(ws.expert_bytes(1, 5).unwrap(), &l1_q3[s_q3..s_q3 + p_q3]);
    assert_eq!(ws.expert_bytes(2, 3).unwrap(), &l2_q4[3 * s_q4..3 * s_q4 + p_q4]);

    let bad0 = std::env::temp_dir().join(format!(
        "aegon_gqa_dense_moe_bad0_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&bad0, ArchId::GqaDense, &cfg_bytes, b"").unwrap();
        wr.add_tensor_with_flags(
            "blk.0.exps_q4g32",
            DType::Q4G32,
            &[num_experts as u64, s_q4 as u64],
            TENSOR_FLAG_EXPERT_ALIGN_4K,
            &l2_q4,
        )
        .unwrap();
        wr.finish().unwrap();
    }
    assert!(WeightSource::open(&bad0).is_err());
    let _ = std::fs::remove_file(&bad0);

    let mut dense_cfg = cfg.clone();
    dense_cfg.moe = None;
    let bad_dense = std::env::temp_dir().join(format!(
        "aegon_gqa_dense_nomoe_bad_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&bad_dense, ArchId::GqaDense, &dense_cfg.to_json_bytes(), b"").unwrap();
        wr.add_tensor_with_flags(
            "blk.1.exps_q4g32",
            DType::Q4G32,
            &[num_experts as u64, s_q4 as u64],
            TENSOR_FLAG_EXPERT_ALIGN_4K,
            &l2_q4,
        )
        .unwrap();
        wr.finish().unwrap();
    }
    assert!(WeightSource::open(&bad_dense).is_err());
    let _ = std::fs::remove_file(&bad_dense);
}

#[test]
fn write_matrix_as_unrotated_q4_soa_matches_rotated_q3_and_passthrough() {
    use crate::quant::{dequantize_row_q4_g32, fwht_inplace, hadamard_rotate_rows};

    let rows = 16usize;
    let cols = 256usize;
    let had_log2 = 6u32;
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_f32 = || -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state & 0x00ff_ffff) as f32 / 8_388_608.0) - 1.0
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| next_f32() * 0.5).collect();
    let mut w_rot = w.clone();
    hadamard_rotate_rows(&mut w_rot, rows, cols, had_log2);
    let q3_rot_bytes = quantize_matrix_q3_g32(&w_rot, rows, cols);
    let q3_plain_bytes = quantize_matrix_q3_g32(&w, rows, cols);
    let q4_plain_bytes = quantize_matrix_q4_g32(&w, rows, cols);

    let path = std::env::temp_dir().join(format!(
        "aegon_unrot_q4_test_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, b"{}", b"").unwrap();
        wr.add_tensor_with_flags("hc_rot", DType::Q3G32, &[rows as u64, cols as u64], had_log2, &q3_rot_bytes)
            .unwrap();
        wr.add_tensor_with_flags("hc_plain_q3", DType::Q3G32, &[rows as u64, cols as u64], 0, &q3_plain_bytes)
            .unwrap();
        wr.add_tensor_with_flags("hc_plain_q4", DType::Q4G32, &[rows as u64, cols as u64], 0, &q4_plain_bytes)
            .unwrap();
        wr.add_tensor_with_flags("hc_bad_cols", DType::Q3G32, &[rows as u64, 32], 6, &vec![0u8; q3_g32_total_bytes(rows, 32)])
            .unwrap();
        wr.finish().unwrap();
    }
    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let mut unrot_q4 = vec![0u8; ws.q4_soa_size_bytes("hc_rot").unwrap()];
    assert_eq!(ws.write_matrix_as_unrotated_q4_soa("hc_rot", &mut unrot_q4).unwrap(), (rows, cols));

    let x: Vec<f32> = (0..cols).map(|_| next_f32() * 0.7).collect();
    let mut x_rot = x.clone();
    fwht_inplace(&mut x_rot, had_log2);

    let sc_off = q4_g32_scales_offset(rows, cols);
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    let mut y_unrot = vec![0.0f32; rows];
    let mut y_rot = vec![0.0f32; rows];
    let mut row_buf = vec![0.0f32; cols];
    for r in 0..rows {
        dequantize_row_q4_g32(
            &unrot_q4[r * q_stride..(r + 1) * q_stride],
            &unrot_q4[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
            &mut row_buf,
        );
        y_unrot[r] = row_buf.iter().zip(&x).map(|(a, b)| a * b).sum();
        ws.lookup_row_f32("hc_rot", r, &mut row_buf).unwrap();
        y_rot[r] = row_buf.iter().zip(&x_rot).map(|(a, b)| a * b).sum();
    }
    let diff_sq: f32 = y_unrot.iter().zip(&y_rot).map(|(a, b)| (a - b) * (a - b)).sum();
    let ref_sq: f32 = y_rot.iter().map(|b| b * b).sum();
    let rel_l2 = (diff_sq / ref_sq.max(1e-12)).sqrt();
    let mut ref_q4_deq = vec![0.0f32; cols];
    let mut w_rot_deq = vec![0.0f32; cols];
    let mut w_plain_q4_deq = vec![0.0f32; cols];
    let (mut dq_w, mut ref_w, mut dq_p, mut ref_p) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for r in 0..rows {
        dequantize_row_q4_g32(
            &unrot_q4[r * q_stride..(r + 1) * q_stride],
            &unrot_q4[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
            &mut ref_q4_deq,
        );
        ws.lookup_row_f32("hc_rot", r, &mut w_rot_deq).unwrap();
        fwht_inplace(&mut w_rot_deq, had_log2);
        dequantize_row_q4_g32(
            &q4_plain_bytes[r * q_stride..(r + 1) * q_stride],
            &q4_plain_bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
            &mut w_plain_q4_deq,
        );
        for c in 0..cols {
            let d = ref_q4_deq[c] - w_rot_deq[c];
            dq_w += d * d;
            ref_w += w_rot_deq[c] * w_rot_deq[c];
            let dp = w_plain_q4_deq[c] - w[r * cols + c];
            dq_p += dp * dp;
            ref_p += w[r * cols + c] * w[r * cols + c];
        }
    }
    let w_q4_rel = (dq_w / ref_w.max(1e-12)).sqrt();
    let base_q4_rel = (dq_p / ref_p.max(1e-12)).sqrt();
    assert!(rel_l2 < 1e-1, "unrotated q4 vs rotated q3 rel_l2={rel_l2:.4e}");
    assert!(
        w_q4_rel <= base_q4_rel * 1.25,
        "unrotated q4 error {w_q4_rel:.4e} exceeded baseline {base_q4_rel:.4e}"
    );

    let mut via_unrot_q3 = vec![0u8; ws.q4_soa_size_bytes("hc_plain_q3").unwrap()];
    let mut via_q4_q3 = vec![0u8; ws.q4_soa_size_bytes("hc_plain_q3").unwrap()];
    assert_eq!(ws.write_matrix_as_unrotated_q4_soa("hc_plain_q3", &mut via_unrot_q3).unwrap(), (rows, cols));
    assert_eq!(ws.write_matrix_as_q4_soa("hc_plain_q3", &mut via_q4_q3).unwrap(), (rows, cols));
    assert_eq!(via_unrot_q3, via_q4_q3);

    let mut via_unrot_q4 = vec![0u8; ws.q4_soa_size_bytes("hc_plain_q4").unwrap()];
    assert_eq!(ws.write_matrix_as_unrotated_q4_soa("hc_plain_q4", &mut via_unrot_q4).unwrap(), (rows, cols));
    assert_eq!(via_unrot_q4, q4_plain_bytes);

    let mut bad_dst = vec![0u8; ws.q4_soa_size_bytes("hc_bad_cols").unwrap()];
    assert!(ws.write_matrix_as_unrotated_q4_soa("hc_bad_cols", &mut bad_dst).is_err());
}

#[test]
fn write_matrix_as_q4_soa_zeros_alignment_padding_gaps() {
    let rows = 1usize;
    let cols = 64usize;
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) - 32.0) * 0.05).collect();
    let q3_bytes = quantize_matrix_q3_g32(&w, rows, cols);
    let path = std::env::temp_dir().join(format!(
        "aegon_q4_soa_pad_zero_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, b"{}", b"").unwrap();
        wr.add_tensor_with_flags("m_q3", DType::Q3G32, &[rows as u64, cols as u64], 0, &q3_bytes)
            .unwrap();
        wr.finish().unwrap();
    }
    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let sc_off = q4_g32_scales_offset(rows, cols);
    let expected = q4_g32_total_bytes(rows, cols);
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    assert!(rows * q_stride < sc_off);
    assert!(sc_off + rows * s_stride <= expected);

    let mut dst = vec![0xAAu8; expected];
    assert_eq!(ws.write_matrix_as_q4_soa("m_q3", &mut dst).unwrap(), (rows, cols));
    assert!(dst[rows * q_stride..sc_off].iter().all(|&b| b == 0));
    assert!(dst[sc_off + rows * s_stride..expected].iter().all(|&b| b == 0));
}

#[test]
fn aegon_fitq_matrix_weight_source_roundtrip() {
    use crate::fitq::{
        FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record,
    };

    let rows = 32usize;
    let cols = 64usize;
    let spec = fitq_code_by_name("fq2").unwrap();
    let streams = vec![0x01u8; (rows / 16) * (cols / 16) * spec.words_per_tile * 4];
    let s_row: Vec<f32> = (0..rows).map(|r| 0.01 * (r as f32 + 1.0)).collect();
    let in_signs = vec![0x1234_5678u32; cols.div_ceil(32)];
    let out_signs = vec![0x8765_4321u32; rows.div_ceil(32)];
    let (blob_fq2, hdr_fq2) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 64,
            rot_out: 32,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: Some(&out_signs),
            in_signs_words: Some(&in_signs),
        },
    )
    .unwrap();
    let (blob_p8, hdr_p8) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: FITQ_PLAIN8_CODE_ID,
            rot_in: 1,
            rot_out: 1,
            unit: 1.0,
            streams_or_u8: &vec![128u8; rows * cols],
            s_row: &s_row,
            out_signs_words: None,
            in_signs_words: None,
        },
    )
    .unwrap();

    let path = std::env::temp_dir().join(format!(
        "aegon_fitq_matrix_ws_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::GqaDense, b"{}", b"").unwrap();
        wr.add_tensor_with_flags(
            "blk.0.attn_q.weight",
            DType::Fitq,
            &[rows as u64, cols as u64],
            0,
            &blob_fq2,
        )
        .unwrap();
        wr.add_tensor_with_flags(
            "blk.0.ffn_down.weight",
            DType::Fitq,
            &[rows as u64, cols as u64],
            0,
            &blob_p8,
        )
        .unwrap();
        wr.finish().unwrap();
    }

    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert!(ws.is_fitq("blk.0.attn_q.weight"));
    assert!(ws.is_fitq("blk.0.ffn_down.weight"));
    assert!(!ws.is_fitq("missing"));
    assert_eq!(ws.matrix_shape("blk.0.attn_q.weight").unwrap(), (rows, cols));
    assert_eq!(ws.fitq_matrix_size_bytes("blk.0.attn_q.weight").unwrap(), blob_fq2.len());
    let (got_bytes, got_hdr) = ws.fitq_matrix_bytes("blk.0.attn_q.weight").unwrap();
    assert_eq!(got_bytes, blob_fq2.as_slice());
    assert_eq!(got_hdr, hdr_fq2);
    let (got_p8, got_p8_hdr) = ws.fitq_matrix_bytes("blk.0.ffn_down.weight").unwrap();
    assert_eq!(got_p8, blob_p8.as_slice());
    assert_eq!(got_p8_hdr, hdr_p8);

    assert!(matches!(
        ws.matrix("blk.0.attn_q.weight").unwrap(),
        TensorView::AegonFitq { rows: 32, cols: 64, .. }
    ));
    let mut row_buf = vec![0.0f32; cols];
    assert!(ws.lookup_row_f32("blk.0.attn_q.weight", 0, &mut row_buf).is_err());
    assert!(ws.read_matrix_row_f32("blk.0.attn_q.weight", 0, &mut row_buf).is_err());
    let mut q4_dst = vec![0u8; q4_g32_total_bytes(rows, cols)];
    assert!(ws.write_matrix_rows_as_q4_soa("blk.0.attn_q.weight", 0, rows, &mut q4_dst).is_err());
}

#[test]
fn weight_source_rejects_malformed_fitq_matrix_at_load() {
    use crate::fitq::{FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record};

    let rows = 48usize;
    let cols = 48usize;
    let spec = fitq_code_by_name("fq2").unwrap();
    let streams = vec![0u8; (rows / 16) * (cols / 16) * spec.words_per_tile * 4];
    let s_row = vec![0.02f32; rows];
    let signs = vec![0x0000_FFFFu32, 0x0000_FFFFu32];
    let (good, hdr) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 16,
            rot_out: 16,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: Some(&signs),
            in_signs_words: Some(&signs),
        },
    )
    .unwrap();

    let set_word = |buf: &mut [u8], idx: usize, val: u32| {
        buf[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
    };
    let mut bad_srow_nan = good.clone();
    set_word(&mut bad_srow_nan, hdr.srow_off_w as usize, f32::NAN.to_bits());
    let mut bad_srow_sub = good.clone();
    set_word(&mut bad_srow_sub, hdr.srow_off_w as usize + 1, 1e-40f32.to_bits());
    let mut bad_sign_tail = good.clone();
    set_word(&mut bad_sign_tail, hdr.in_signs_off_w as usize + 1, 0x0001_0000u32);
    let mut bad_overlap = good.clone();
    set_word(&mut bad_overlap, 9, hdr.streams_off_w);
    let mut bad_magic = good.clone();
    set_word(&mut bad_magic, 0, 0xDEAD_BEEFu32);
    let bad_trunc = good[..good.len() - 128].to_vec();

    let path = std::env::temp_dir().join(format!(
        "aegon_fitq_bad_ws_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::GqaDense, b"{}", b"").unwrap();
        for (name, blob) in [
            ("blk.0.bad_nan.weight", &bad_srow_nan),
            ("blk.0.bad_sub.weight", &bad_srow_sub),
            ("blk.0.bad_sign.weight", &bad_sign_tail),
            ("blk.0.bad_overlap.weight", &bad_overlap),
            ("blk.0.bad_magic.weight", &bad_magic),
            ("blk.0.bad_trunc.weight", &bad_trunc),
        ] {
            wr.add_tensor_with_flags(name, DType::Fitq, &[rows as u64, cols as u64], 0, blob)
                .unwrap();
        }
        wr.finish().unwrap();
    }

    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    for name in [
        "blk.0.bad_nan.weight",
        "blk.0.bad_sub.weight",
        "blk.0.bad_sign.weight",
        "blk.0.bad_overlap.weight",
        "blk.0.bad_magic.weight",
        "blk.0.bad_trunc.weight",
    ] {
        assert!(ws.fitq_matrix_bytes(name).is_err(), "{name} should fail fitq_matrix_bytes");
        assert!(ws.matrix(name).is_err(), "{name} should fail matrix()");
    }
    for name in [
        "blk.0.bad_overlap.weight",
        "blk.0.bad_magic.weight",
        "blk.0.bad_trunc.weight",
    ] {
        assert!(
            ws.fitq_matrix_size_bytes(name).is_err(),
            "{name} should fail fitq_matrix_size_bytes"
        );
    }
}

#[test]
fn weight_source_fitq_size_and_load_are_fast_on_large_matrix() {
    use crate::fitq::{FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record};
    use std::time::Instant;

    let rows = 4096usize;
    let cols = 4096usize;
    let spec = fitq_code_by_name("fq2p5").unwrap();
    let streams = vec![0xA5u8; (rows / 16) * (cols / 16) * spec.words_per_tile * 4];
    let s_row = vec![0.025f32; rows];
    let signs = vec![0x55AA_55AAu32; cols / 32];
    let (blob, hdr) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 128,
            rot_out: 1,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: None,
            in_signs_words: Some(&signs),
        },
    )
    .unwrap();

    let path = std::env::temp_dir().join(format!(
        "aegon_fitq_fast_ws_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::GqaDense, b"{}", b"").unwrap();
        wr.add_tensor_with_flags(
            "blk.0.attn_q.weight",
            DType::Fitq,
            &[rows as u64, cols as u64],
            0,
            &blob,
        )
        .unwrap();
        wr.finish().unwrap();
    }

    let ws = WeightSource::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let t0 = Instant::now();
    for _ in 0..32 {
        assert_eq!(ws.fitq_matrix_size_bytes("blk.0.attn_q.weight").unwrap(), blob.len());
    }
    let size_ms = t0.elapsed().as_millis();
    assert!(
        size_ms < 250,
        "32x fitq_matrix_size_bytes on 4096x4096 took {size_ms}ms (expected O(1) header check)"
    );

    let t1 = Instant::now();
    let (got, got_hdr) = ws.fitq_matrix_bytes("blk.0.attn_q.weight").unwrap();
    let load_ms = t1.elapsed().as_millis();
    assert_eq!(got.len(), blob.len());
    assert_eq!(got_hdr, hdr);
    assert!(
        load_ms < 250,
        "fitq_matrix_bytes on 4096x4096 took {load_ms}ms (expected O(rows) check without tile decode)"
    );
}
