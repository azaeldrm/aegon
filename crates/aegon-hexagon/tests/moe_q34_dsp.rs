use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use aegon_core::config::{MoeFfnConfig, Qwen35Config};
use aegon_core::handoff::{HandoffState, KvLayerF16, LayerState, VhfTransferView, f32_to_f16_fast};
use aegon_hexagon::qwen35_dsp::{
    Qwen35HexLayerOff, Qwen35HexStateLayout, build_qwen35_hexagon_vhf_layers,
    export_qwen35_state_from_bytes, import_qwen35_state_into_bytes, import_qwen35_vhf_into_bytes,
    validate_qwen35_hexagon_config,
};

fn minicpm5_15b_moe_config() -> Qwen35Config {
    Qwen35Config {
        vocab_size: 130_560,
        hidden_size: 2048,
        intermediate_size: 8192,
        num_hidden_layers: 28,
        full_attention_interval: 1,
        num_attention_heads: 32,
        num_key_value_heads: 2,
        head_dim: 128,
        rotary_dim: 128,
        mrope_sections: [0, 0, 0],
        rope_theta: 5_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: false,
        gated_attention: true,
        attention_scale: 1.0 / 128.0f32.sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts: 160,
            top_k: 16,
            expert_intermediate: 512,
            shared_intermediate: 512,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
    }
}

fn lfm25_8b_moe_config() -> Qwen35Config {
    Qwen35Config {
        vocab_size: 65_536,
        hidden_size: 2048,
        intermediate_size: 0,
        num_hidden_layers: 24,
        full_attention_interval: 1,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: [0, 0, 0],
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: true,
        eos_token_ids: vec![2],
        qk_norm: false,
        gated_attention: false,
        attention_scale: 1.0 / 64.0f32.sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts: 32,
            top_k: 4,
            expert_intermediate: 1792,
            shared_intermediate: 0,
            first_moe_layer: 0,
            routed_scaling: 1.0,
            norm_eps: 1e-20,
        }),
    }
}

fn build_moe_q34_verifier() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("dsp/aegon_dsp");
        let src = dsp_dir.join("hvx_moe_q34_verify.c");
        let out = std::env::temp_dir().join(format!(
            "aegon_hvx_moe_q34_verify_{}",
            std::process::id()
        ));
        let status = Command::new("cc")
            .args([
                "-O0",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-I",
            ])
            .arg(&dsp_dir)
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .args(["-lpthread", "-lm"])
            .status()
            .expect("failed to invoke host C compiler for hvx_moe_q34_verify.c");
        assert!(status.success(), "compiling hvx_moe_q34_verify.c failed");
        out
    })
}

fn run_moe_verifier(flag: &str) {
    let bin = build_moe_q34_verifier();
    let output = Command::new(bin)
        .arg(flag)
        .output()
        .expect("failed to execute hvx_moe_q34_verify");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "hvx_moe_q34_verify {flag} failed (code {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );
}

#[test]
fn moe_q34_config_validation_accepts_minicpm5_and_lfm25_and_rejects_bad_shapes() {
    validate_qwen35_hexagon_config(&minicpm5_15b_moe_config()).unwrap();
    validate_qwen35_hexagon_config(&lfm25_8b_moe_config()).unwrap();

    let mut bad_topk = minicpm5_15b_moe_config();
    bad_topk.moe.as_mut().unwrap().top_k = 17;
    assert!(validate_qwen35_hexagon_config(&bad_topk).is_err());

    let mut bad_exp = minicpm5_15b_moe_config();
    bad_exp.moe.as_mut().unwrap().num_experts = 600;
    assert!(validate_qwen35_hexagon_config(&bad_exp).is_err());

    let mut bad_inter = lfm25_8b_moe_config();
    bad_inter.moe.as_mut().unwrap().expert_intermediate = 300;
    assert!(validate_qwen35_hexagon_config(&bad_inter).is_err());

    let mut bad_hs = minicpm5_15b_moe_config();
    bad_hs.hidden_size = 4096;
    assert!(validate_qwen35_hexagon_config(&bad_hs).is_err());

    // C3-01: MoE trunk fixed g_l2_scratch limits (attn_out<=4096, k/v<=2048, shexp<=2048)
    let mut bad_qdim = minicpm5_15b_moe_config();
    bad_qdim.num_attention_heads = 64; // q_dim = 64 * 128 = 8192 > 4096
    assert!(validate_qwen35_hexagon_config(&bad_qdim).is_err());

    let mut bad_kvdim = minicpm5_15b_moe_config();
    bad_kvdim.num_key_value_heads = 32; // kv_dim = 32 * 128 = 4096 > 2048
    assert!(validate_qwen35_hexagon_config(&bad_kvdim).is_err());

    let mut bad_shexp = minicpm5_15b_moe_config();
    bad_shexp.moe.as_mut().unwrap().shared_intermediate = 4096; // > 2048
    assert!(validate_qwen35_hexagon_config(&bad_shexp).is_err());
}

#[test]
fn minicpm5_15b_vhf_kv_handoff_roundtrip_28_layers() {
    let cfg = minicpm5_15b_moe_config();
    let cap = 2048usize;
    let layout = Qwen35HexStateLayout::from_config(&cfg, cap);
    assert_eq!(layout.layers.len(), 28);
    assert_eq!(layout.conv_len, 0);
    assert_eq!(layout.s_len, 0);
    // 28 layers * 2 (K+V) * 2 kv_heads * 2048 ctx * 128 hd * 2B = 58,720,256 B (~56 MiB)
    assert!(layout.total_bytes >= 58_720_256 && layout.total_bytes < 60 * 1024 * 1024);
    for off in &layout.layers {
        assert!(matches!(off, Qwen35HexLayerOff::FullAttn { .. }));
    }

    let pos = 37usize;
    let mut src_state = HandoffState {
        arch: "qwen35".into(),
        pos,
        rope_delta: 0,
        layers: Vec::with_capacity(28),
        logits: Vec::new(),
    };
    for l in 0..28 {
        let mut kv = KvLayerF16::new(cfg.num_key_value_heads, cfg.head_dim, cap, false);
        for h in 0..cfg.num_key_value_heads {
            for p in 0..pos {
                let base = (h * cap + p) * cfg.head_dim;
                for d in 0..cfg.head_dim {
                    kv.k[base + d] = f32_to_f16_fast(((l * 13 + h * 7 + p * 3 + d) % 97) as f32 * 0.01);
                    kv.v[base + d] = f32_to_f16_fast(-(((l * 11 + h * 5 + p * 2 + d) % 89) as f32 * 0.01));
                }
            }
        }
        src_state.layers.push(LayerState::Kv(kv));
    }

    // 1. Canonical import -> export roundtrip
    let mut hex_buf = vec![0u8; layout.total_bytes];
    import_qwen35_state_into_bytes(&layout, &mut hex_buf, cap, &src_state).unwrap();
    let mut roundtrip = HandoffState::default();
    export_qwen35_state_from_bytes(&layout, &hex_buf, pos, &[], &mut roundtrip).unwrap();
    assert_eq!(roundtrip.pos, pos);
    assert_eq!(roundtrip.layers.len(), 28);
    for (l, (a, b)) in src_state.layers.iter().zip(roundtrip.layers.iter()).enumerate() {
        match (a, b) {
            (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                assert_eq!(ka.k, kb.k, "layer {l} K mismatch");
                assert_eq!(ka.v, kb.v, "layer {l} V mismatch");
            }
            _ => panic!("expected Kv layer"),
        }
    }

    // 2. Zero-shuffle direct Vhf transfer view import -> byte-exact!
    let vhf_layers = build_qwen35_hexagon_vhf_layers(&layout, &hex_buf, pos).unwrap();
    let view = VhfTransferView {
        arch: "qwen35",
        pos,
        rope_delta: 0,
        layers: &vhf_layers,
        logits: &[],
    };
    let mut dst_hex_buf = vec![0u8; layout.total_bytes];
    import_qwen35_vhf_into_bytes(&layout, &mut dst_hex_buf, cap, &view).unwrap();
    assert_eq!(hex_buf, dst_hex_buf, "Zero-Shuffle Vhf transfer must be byte-exact");
}

#[test]
fn hvx_host_moe_q34_router_sigmoid_bias_and_ties() {
    run_moe_verifier("--test-router");
}

#[test]
fn hvx_host_moe_q34_minicpm5_15b_oracle_split_step_link_argmax() {
    run_moe_verifier("--test-minicpm5-oracle-split");
}

#[test]
fn hvx_host_moe_q34_minicpm5_15b_verify_b2_b4_and_rollback() {
    run_moe_verifier("--test-minicpm5-verify-b2-b4");
}

#[test]
fn hvx_host_moe_q34_minicpm5_15b_prefill_noncanon_b20() {
    run_moe_verifier("--test-minicpm5-prefill-noncanon");
}

#[test]
fn hvx_host_moe_q34_lfm25_8b_generic_shape_no_shexp() {
    run_moe_verifier("--test-lfm25-8b");
}

#[test]
fn hvx_host_moe_q34_real_archive_experts_match_aegon_core() {
    let path = std::path::Path::new("/srv/code/aegon/.local/models/minicpm5-15b-q3m.aegon");
    if !path.exists() {
        return;
    }
    use aegon_core::quant::{
        dequantize_row_q3_g32_bytes, dequantize_row_q4_g32, q3_g32_hi1_offset,
        q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
    };
    use aegon_core::weights::{TensorView, WeightSource};
    use aegon_hexagon::{q3_stripe_rearrange_in_place, q4_stripe_rearrange_in_place};

    let weights = WeightSource::open(path).expect("open minicpm5-15b-q3m.aegon");
    let hs = 2048usize;
    let inter = 512usize;

    // Deterministic synthetic input vector
    let mut x = vec![0.0f32; hs];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for v in &mut x {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = (((s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
    }

    let core_gemv = |view: TensorView<'_>, inp: &[f32]| -> Vec<f32> {
        match view {
            TensorView::AegonQ4Soa { bytes, rows, cols } => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let q_stride = cols / 2;
                let sc_stride = (cols / 32) * 2;
                let mut row_f32 = vec![0.0f32; cols];
                let mut out = vec![0.0f32; rows];
                for r in 0..rows {
                    dequantize_row_q4_g32(
                        &bytes[r * q_stride..(r + 1) * q_stride],
                        &bytes[sc_off + r * sc_stride..sc_off + (r + 1) * sc_stride],
                        &mut row_f32,
                    );
                    out[r] = row_f32.iter().zip(inp).map(|(&w, &a)| (w as f64) * (a as f64)).sum::<f64>() as f32;
                }
                out
            }
            TensorView::AegonQ3Soa { bytes, rows, cols } => {
                let hi_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let lo_stride = cols / 4;
                let hi_stride = cols / 8;
                let sc_stride = (cols / 32) * 2;
                let mut row_f32 = vec![0.0f32; cols];
                let mut out = vec![0.0f32; rows];
                for r in 0..rows {
                    dequantize_row_q3_g32_bytes(
                        &bytes[r * lo_stride..(r + 1) * lo_stride],
                        &bytes[hi_off + r * hi_stride..hi_off + (r + 1) * hi_stride],
                        &bytes[sc_off + r * sc_stride..sc_off + (r + 1) * sc_stride],
                        &mut row_f32,
                    );
                    out[r] = row_f32.iter().zip(inp).map(|(&w, &a)| (w as f64) * (a as f64)).sum::<f64>() as f32;
                }
                out
            }
            _ => panic!("expected AegonQ4Soa or AegonQ3Soa"),
        }
    };

    // Test BOTH real Layer 1 Expert 0 (Q4_G32, fmt=6) AND real Layer 3 Expert 0 (Q3_G32, fmt=7)!
    for &(layer, eid, exp_fmt, is_q3) in &[(1usize, 0usize, 6u32, false), (3usize, 0usize, 7u32, true)] {
        let gv = weights.expert_matrix(&format!("blk.{layer}.ffn_gate_exps.weight"), eid).unwrap();
        let uv = weights.expert_matrix(&format!("blk.{layer}.ffn_up_exps.weight"), eid).unwrap();
        let dv = weights.expert_matrix(&format!("blk.{layer}.ffn_down_exps.weight"), eid).unwrap();

        let gate = core_gemv(gv, &x);
        let up = core_gemv(uv, &x);
        let hidden: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let y_cpu = core_gemv(dv, &hidden);

        let raw_bytes = |v: TensorView<'_>| -> Vec<u8> {
            match v {
                TensorView::AegonQ4Soa { bytes, .. } | TensorView::AegonQ3Soa { bytes, .. } => bytes.to_vec(),
                _ => unreachable!(),
            }
        };
        let mut g_buf = raw_bytes(gv);
        let mut u_buf = raw_bytes(uv);
        let mut d_buf = raw_bytes(dv);
        if is_q3 {
            assert_eq!(g_buf.len(), q3_g32_total_bytes(inter, hs));
            assert_eq!(d_buf.len(), q3_g32_total_bytes(hs, inter));
            q3_stripe_rearrange_in_place(&mut g_buf, inter, hs);
            q3_stripe_rearrange_in_place(&mut u_buf, inter, hs);
            q3_stripe_rearrange_in_place(&mut d_buf, hs, inter);
        } else {
            assert_eq!(g_buf.len(), q4_g32_total_bytes(inter, hs));
            assert_eq!(d_buf.len(), q4_g32_total_bytes(hs, inter));
            q4_stripe_rearrange_in_place(&mut g_buf, inter, hs);
            q4_stripe_rearrange_in_place(&mut u_buf, inter, hs);
            q4_stripe_rearrange_in_place(&mut d_buf, hs, inter);
        }

        let fix_path = std::env::temp_dir().join(format!(
            "aegon_real_exp_l{layer}_e{eid}_{}.bin",
            std::process::id()
        ));
        let mut blob = Vec::new();
        for w in [exp_fmt, hs as u32, inter as u32, g_buf.len() as u32, u_buf.len() as u32, d_buf.len() as u32] {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        for &v in &x { blob.extend_from_slice(&v.to_le_bytes()); }
        for &v in &y_cpu { blob.extend_from_slice(&v.to_le_bytes()); }
        blob.extend_from_slice(&g_buf);
        blob.extend_from_slice(&u_buf);
        blob.extend_from_slice(&d_buf);
        std::fs::write(&fix_path, &blob).expect("write real expert fixture");

        let bin = build_moe_q34_verifier();
        let output = Command::new(bin)
            .args(["--test-real-archive-expert", fix_path.to_str().unwrap()])
            .output()
            .expect("run real archive expert check");
        let _ = std::fs::remove_file(&fix_path);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "real archive expert L{layer} E{eid} (fmt={exp_fmt}) failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
}

#[test]
fn minicpm5_15b_q3m_real_archive_contract_and_va_budget() {
    let path = std::path::Path::new("/srv/code/aegon/.local/models/minicpm5-15b-q3m.aegon");
    if !path.exists() {
        return;
    }
    use aegon_core::format::DType;
    use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};
    use aegon_core::weights::{TensorView, WeightSource};
    use aegon_hexagon::qwen35_dsp::{
        HEXAGON_MAX_MAPPED_RPCMEM_BYTES, check_qwen35_hexagon_memory_budget,
    };

    let weights = WeightSource::open(path).expect("open minicpm5-15b-q3m.aegon");
    let cfg = weights.load_qwen35_config().expect("load qwen35 config");
    validate_qwen35_hexagon_config(&cfg).expect("validate hexagon config");
    let moe = cfg.moe.as_ref().expect("moe config");
    assert_eq!(cfg.num_hidden_layers, 28);
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.intermediate_size, 8192);
    assert_eq!(moe.num_experts, 160);
    assert_eq!(moe.top_k, 16);
    assert_eq!(moe.expert_intermediate, 512);
    assert_eq!(moe.shared_intermediate, 512);
    assert_eq!(moe.first_moe_layer, 1);

    // Verify Layer 0 dense tensors + Layers 1..27 MoE trunk & mixed Q4/Q3 3D expert tensors
    let mut n_q4_layers = 0usize;
    let mut n_q3_layers = 0usize;
    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let _ = weights.read_f32_vec(&format!("{p}.attn_norm.weight")).unwrap();
        let _ = weights.read_f32_vec(&format!("{p}.post_attention_norm.weight")).unwrap();
        let _ = weights.matrix(&format!("{p}.attn_q.weight")).unwrap();
        let _ = weights.matrix(&format!("{p}.attn_k.weight")).unwrap();
        let _ = weights.matrix(&format!("{p}.attn_v.weight")).unwrap();
        let _ = weights.matrix(&format!("{p}.attn_output.weight")).unwrap();
        if !cfg.is_moe_layer(l) {
            let _ = weights.matrix(&format!("{p}.ffn_gate.weight")).unwrap();
            let _ = weights.matrix(&format!("{p}.ffn_up.weight")).unwrap();
            let _ = weights.matrix(&format!("{p}.ffn_down.weight")).unwrap();
        } else {
            let rw = weights.read_f32_vec(&format!("{p}.ffn_gate_inp.weight")).unwrap();
            assert_eq!(rw.len(), moe.num_experts * cfg.hidden_size);
            let rb = weights.read_f32_vec(&format!("{p}.exp_probs_b.bias")).unwrap();
            assert_eq!(rb.len(), moe.num_experts);
            let _ = weights.matrix(&format!("{p}.ffn_gate_shexp.weight")).unwrap();
            let _ = weights.matrix(&format!("{p}.ffn_up_shexp.weight")).unwrap();
            let _ = weights.matrix(&format!("{p}.ffn_down_shexp.weight")).unwrap();

            let gt = weights.aegon_expert_tensor(&format!("{p}.ffn_gate_exps.weight")).unwrap();
            let ut = weights.aegon_expert_tensor(&format!("{p}.ffn_up_exps.weight")).unwrap();
            let dt = weights.aegon_expert_tensor(&format!("{p}.ffn_down_exps.weight")).unwrap();
            assert_eq!(gt.dtype, ut.dtype);
            assert_eq!(gt.dtype, dt.dtype);
            assert_eq!(gt.num_experts, 160);
            assert_eq!((gt.rows, gt.cols), (512, 2048));
            assert_eq!((dt.rows, dt.cols), (2048, 512));
            assert_eq!(gt.had_log2, 0);
            let expect_q4 = matches!(l, 1 | 2 | 26 | 27);
            if expect_q4 {
                assert_eq!(gt.dtype, DType::Q4G32, "layer {l} should be Q4G32");
                n_q4_layers += 1;
            } else {
                assert_eq!(gt.dtype, DType::Q3G32, "layer {l} should be Q3G32");
                n_q3_layers += 1;
            }
            // Spot-check zero-copy expert_matrix view
            match weights.expert_matrix(&format!("{p}.ffn_gate_exps.weight"), 0).unwrap() {
                TensorView::AegonQ4Soa { bytes, .. } if expect_q4 => {
                    assert_eq!(bytes.len(), q4_g32_total_bytes(512, 2048));
                }
                TensorView::AegonQ3Soa { bytes, .. } if !expect_q4 => {
                    assert_eq!(bytes.len(), q3_g32_total_bytes(512, 2048));
                }
                _ => panic!("unexpected expert_matrix view on layer {l}"),
            }
        }
    }
    assert_eq!(n_q4_layers, 4);
    assert_eq!(n_q3_layers, 23);

    // Check output_norm + untied output.weight + VA budget at max_ctx=2048
    let _ = weights.read_f32_vec("output_norm.weight").unwrap();
    let lm_sz = weights.q4_soa_size_bytes("output.weight").unwrap() as u64;
    let state_layout = Qwen35HexStateLayout::from_config(&cfg, 2048);
    // Conservative upper bound on static trunk slabs (~500 MB) + lm_head (~143 MB)
    let est_static = 520 * 1024 * 1024u64 + lm_sz;
    check_qwen35_hexagon_memory_budget(est_static, state_layout.total_bytes as u64, 0).unwrap();
    let va_for_cache = HEXAGON_MAX_MAPPED_RPCMEM_BYTES - est_static - state_layout.total_bytes as u64;
    let slot_stride = ((3 * q4_g32_total_bytes(512, 2048) + 128 + 4095) & !4095) as u64;
    let slots = va_for_cache / slot_stride;
    assert!(slots >= 850, "expected >= 850 expert cache slots in 2.3 GiB VA, got {slots}");
}
