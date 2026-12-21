use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use aegon_core::config::Qwen35Config;
use aegon_core::format::DATA_ALIGN;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, LayerState, VhfTransferView, f32_to_f16_fast,
};
use aegon_hexagon::qwen35_dsp::{
    HEXAGON_MAX_MAPPED_RPCMEM_BYTES, Qwen35HexLayerOff, Qwen35HexStateLayout,
    build_qwen35_hexagon_vhf_layers, check_qwen35_hexagon_memory_budget,
    export_qwen35_state_from_bytes, fill_qwen35_mrope_aux, import_qwen35_state_into_bytes,
    import_qwen35_vhf_into_bytes, validate_qwen35_hexagon_config,
    validate_qwen35_hexagon_norm_quant_tails, vhf_pack_f16_row_to_le_bytes,
    vhf_unpack_le_bytes_to_f16_row,
};

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn minicpm5_2b_config() -> Qwen35Config {
    Qwen35Config {
        vocab_size: 130_560,
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 42,
        full_attention_interval: 1,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 128,
        rotary_dim: 128,
        mrope_sections: [0, 0, 0],
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: true,
        eos_token_ids: vec![],
        qk_norm: false,
        gated_attention: false,
        attention_scale: 1.0 / 128.0f32.sqrt(),
        moe: None,
        conv_mix: None,
    }
}

fn granite_3b_config() -> Qwen35Config {
    Qwen35Config {
        vocab_size: 100_352,
        hidden_size: 2560,
        intermediate_size: 8192,
        num_hidden_layers: 40,
        full_attention_interval: 1,
        num_attention_heads: 40,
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
        eos_token_ids: vec![],
        qk_norm: false,
        gated_attention: false,
        attention_scale: 1.0 / 64.0,
        moe: None,
        conv_mix: None,
    }
}

fn granite_8b_config() -> Qwen35Config {
    Qwen35Config {
        vocab_size: 100_352,
        hidden_size: 4096,
        intermediate_size: 12_800,
        num_hidden_layers: 40,
        full_attention_interval: 1,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        rotary_dim: 128,
        mrope_sections: [0, 0, 0],
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: true,
        eos_token_ids: vec![],
        qk_norm: false,
        gated_attention: false,
        attention_scale: 1.0 / 128.0,
        moe: None,
        conv_mix: None,
    }
}

fn minicpm5_15b_attn_config() -> Qwen35Config {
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
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: true,
        eos_token_ids: vec![],
        qk_norm: false,
        gated_attention: true,
        attention_scale: 1.0 / 128.0f32.sqrt(),
        moe: None,
        conv_mix: None,
    }
}

fn build_gqa_dense_verifier() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("dsp/aegon_dsp");
        let src = dsp_dir.join("hvx_gqa_dense_verify.c");
        let out = std::env::temp_dir().join(format!(
            "aegon_hvx_gqa_dense_verify_{}",
            std::process::id()
        ));
        let status = Command::new("cc")
            .args([
                "-O0",
                "-Wall",
                "-Wextra",
                "-Wno-psabi",
                "-Wno-unused-function",
                "-Wno-unused-parameter",
                "-Werror",
            ])
            .arg(format!("-I{}", dsp_dir.display()))
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .arg("-lm")
            .status()
            .expect("failed to invoke host C compiler `cc`");
        assert!(status.success(), "compiling hvx_gqa_dense_verify.c failed");
        out
    })
}

fn run_verifier(flag: &str, expected_pass: &str) {
    let out = Command::new(build_gqa_dense_verifier())
        .arg(flag)
        .output()
        .unwrap_or_else(|e| panic!("failed to run hvx_gqa_dense_verify {flag}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "hvx_gqa_dense_verify {flag} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains(expected_pass),
        "expected {expected_pass:?} in stdout:\n{stdout}"
    );
}

#[test]
fn gqa_dense_state_layout_and_vhf_roundtrip_all_four_shapes() {
    let configs = [
        ("minicpm5_2b", minicpm5_2b_config()),
        ("granite_3b", granite_3b_config()),
        ("granite_8b", granite_8b_config()),
        ("minicpm5_15b", minicpm5_15b_attn_config()),
    ];
    let mut rng = Lcg(0x9E37_79B9_7F4A_7C15);

    for (name, cfg) in &configs {
        let kv_cap = 32usize;
        let pos = 7usize;
        let layout = Qwen35HexStateLayout::from_config(cfg, kv_cap);
        assert_eq!(layout.conv_len, 0, "{name}: conv_len must be 0");
        assert_eq!(layout.s_len, 0, "{name}: s_len must be 0");
        assert_eq!(layout.layers.len(), cfg.num_hidden_layers, "{name}: layer count");

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (l, loff) in layout.layers.iter().enumerate() {
            match *loff {
                Qwen35HexLayerOff::FullAttn { k_off, v_off } => {
                    assert_eq!(k_off % DATA_ALIGN as usize, 0, "{name} l={l} k_off alignment");
                    assert_eq!(v_off % DATA_ALIGN as usize, 0, "{name} l={l} v_off alignment");
                }
                other => {
                    panic!("{name}: unexpected non-FullAttn layer at {l}: {other:?}");
                }
            }
            let mut kv = KvLayerF16::new(cfg.num_key_value_heads, cfg.head_dim, kv_cap, false);
            for h in 0..cfg.num_key_value_heads {
                for p in 0..pos {
                    let o = kv.offset(h, p);
                    for d in 0..cfg.head_dim {
                        kv.k[o + d] = f32_to_f16_fast(rng.f32() * 3.0);
                        kv.v[o + d] = f32_to_f16_fast(rng.f32() * 3.0);
                    }
                }
            }
            layers.push(LayerState::Kv(kv));
        }

        // Verify Vhf pack/unpack roundtrip on hd=64 & hd=128
        let hd = cfg.head_dim;
        let row: Vec<u16> = (0..hd).map(|_| f32_to_f16_fast(rng.f32() * 2.0)).collect();
        let mut packed = vec![0u8; hd * 2];
        let mut unpacked = vec![0u16; hd];
        vhf_pack_f16_row_to_le_bytes(&row, &mut packed);
        vhf_unpack_le_bytes_to_f16_row(&packed, &mut unpacked);
        assert_eq!(row, unpacked, "{name}: Vhf pack/unpack roundtrip");

        let state = HandoffState {
            arch: "qwen35".to_string(),
            pos,
            rope_delta: 0,
            layers,
            logits: vec![0.25f32; cfg.vocab_size],
        };
        let mut buf = vec![0u8; layout.total_bytes];
        import_qwen35_state_into_bytes(&layout, &mut buf, kv_cap, &state)
            .unwrap_or_else(|e| panic!("{name}: import failed: {e}"));

        let mut exported = HandoffState::default();
        export_qwen35_state_from_bytes(&layout, &buf, pos, &state.logits, &mut exported)
            .unwrap_or_else(|e| panic!("{name}: export failed: {e}"));
        assert_eq!(exported.layers.len(), state.layers.len());
        for (l, (a, b)) in state.layers.iter().zip(exported.layers.iter()).enumerate() {
            match (a, b) {
                (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                    assert_eq!(ka.k, kb.k, "{name} l={l} K mismatch");
                    assert_eq!(ka.v, kb.v, "{name} l={l} V mismatch");
                }
                _ => panic!("{name} l={l} expected Kv"),
            }
        }

        // Direct Vhf fast-path import/export parity
        let vhf_layers = build_qwen35_hexagon_vhf_layers(&layout, &buf, pos)
            .unwrap_or_else(|e| panic!("{name}: build Vhf layers failed: {e}"));
        let view = VhfTransferView {
            arch: "qwen35",
            pos,
            rope_delta: 0,
            layers: &vhf_layers,
            logits: &state.logits,
        };
        let mut buf2 = vec![0u8; layout.total_bytes];
        import_qwen35_vhf_into_bytes(&layout, &mut buf2, kv_cap, &view)
            .unwrap_or_else(|e| panic!("{name}: direct Vhf import failed: {e}"));
        assert_eq!(buf, buf2, "{name}: direct Vhf byte roundtrip mismatch");
    }
}

#[test]
fn gqa_dense_full_width_rope_aux_rotary_dim_64_and_128() {
    for &(rot, theta) in &[(64usize, 1_000_000.0f32), (128usize, 1_000_000.0f32)] {
        let half = rot / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|k| 1.0 / theta.powf((2 * k) as f32 / rot as f32))
            .collect();
        for &pos in &[0u32, 1, 17, 2047] {
            let mut aux = [0.0f32; 128];
            fill_qwen35_mrope_aux(&inv_freq, [0, 0, 0], [pos; 3], &mut aux);
            for k in 0..half {
                let ang = pos as f32 * inv_freq[k];
                assert_eq!(aux[k].to_bits(), ang.cos().to_bits(), "cos rot={rot} pos={pos} k={k}");
                assert_eq!(aux[64 + k].to_bits(), ang.sin().to_bits(), "sin rot={rot} pos={pos} k={k}");
            }
            for k in half..64 {
                assert_eq!(aux[k], 0.0);
                assert_eq!(aux[64 + k], 0.0);
            }
        }
    }
}

#[test]
fn gqa_dense_config_validation_and_memory_budget() {
    assert!(validate_qwen35_hexagon_config(&minicpm5_2b_config()).is_ok());
    assert!(validate_qwen35_hexagon_config(&granite_3b_config()).is_ok());
    assert!(validate_qwen35_hexagon_config(&granite_8b_config()).is_ok());
    assert!(validate_qwen35_hexagon_config(&minicpm5_15b_attn_config()).is_ok());

    let mut bad = minicpm5_2b_config();
    bad.head_dim = 96;
    assert!(validate_qwen35_hexagon_config(&bad).is_err());

    let mut bad = minicpm5_2b_config();
    bad.rotary_dim = 192;
    bad.head_dim = 256;
    assert!(validate_qwen35_hexagon_config(&bad).is_err());

    let mut bad = granite_8b_config();
    bad.hidden_size = 4352;
    assert!(validate_qwen35_hexagon_config(&bad).is_err());

    let mut bad = minicpm5_2b_config();
    bad.full_attention_interval = 4; // DeltaNet present with ssm_* == 0
    assert!(validate_qwen35_hexagon_config(&bad).is_err());

    // C3-02: dims with % 512 == 256 are valid for plain Q4 (8-group tail); they are rejected
    // only for multi-format / FWHT weights (see c3_02_norm_quant_tails_reject_only_multi_format).
    let mut bad_hs_256 = minicpm5_2b_config();
    bad_hs_256.hidden_size = 768;
    assert!(validate_qwen35_hexagon_config(&bad_hs_256).is_ok());

    let mut bad_inter_256 = minicpm5_2b_config();
    bad_inter_256.intermediate_size = 1792;
    assert!(validate_qwen35_hexagon_config(&bad_inter_256).is_ok());

    let mut bad_qdim_256 = granite_3b_config();
    bad_qdim_256.num_attention_heads = 12; // 12 * 64 = 768 (% 512 == 256), divisible by n_kv=4
    bad_qdim_256.num_key_value_heads = 4;
    assert!(validate_qwen35_hexagon_config(&bad_qdim_256).is_ok());

    // Memory budget check: MiniCPM5-2B (~1.17 GiB slabs+state) & Granite 3B (~1.89 GiB) fit;
    // Granite 8B Q4 (~4.69 GiB) & Q3 (~3.66 GiB) fail early with a clear message.
    let m2b_slabs = 1_170_000_000u64;
    let m2b_state = Qwen35HexStateLayout::from_config(&minicpm5_2b_config(), 2048).total_bytes as u64;
    assert!(check_qwen35_hexagon_memory_budget(m2b_slabs, m2b_state, 0).is_ok());

    let g3b_slabs = 1_860_000_000u64;
    let g3b_state = Qwen35HexStateLayout::from_config(&granite_3b_config(), 2048).total_bytes as u64;
    assert!(check_qwen35_hexagon_memory_budget(g3b_slabs, g3b_state, 0).is_ok());

    let g8b_q4_slabs = 4_700_000_000u64;
    let g8b_state = Qwen35HexStateLayout::from_config(&granite_8b_config(), 2048).total_bytes as u64;
    let err = check_qwen35_hexagon_memory_budget(g8b_q4_slabs, g8b_state, 0).unwrap_err();
    assert!(err.contains("32-bit CDSP address window"), "unexpected error: {err}");

    let g8b_q3_slabs = 3_600_000_000u64;
    assert!(check_qwen35_hexagon_memory_budget(g8b_q3_slabs, g8b_state, 0).is_err());
    assert!(HEXAGON_MAX_MAPPED_RPCMEM_BYTES < 2_500_000_000);
}

#[test]
fn hvx_host_gqa_dense_rope_vhf_and_gate() {
    run_verifier("--test-rope-gate", "ROPE_GATE PASS");
}

#[test]
fn hvx_host_gqa_dense_attention_ratios_uneven_and_scale() {
    run_verifier("--test-attn-kernels", "ATTN_KERNELS PASS");
}

#[test]
fn hvx_host_gqa_dense_full_slab_all_flag_combos_hd64_hd128() {
    run_verifier("--test-full-slab-flags", "FULL_SLAB_FLAGS PASS");
}

#[test]
fn hvx_host_gqa_dense_target_shapes_striped_and_b32_l2() {
    run_verifier("--test-target-shapes", "TARGET_SHAPES PASS");
}

#[test]
fn hvx_host_gqa_dense_method29_and_method18_restore_noop() {
    run_verifier("--test-method29-restore", "METHOD29_RESTORE PASS");
}

#[test]
fn hvx_host_qwen35_hybrid_parity_and_method18_restore() {
    run_verifier("--test-hybrid-parity", "QWEN35_HYBRID_PARITY PASS");
}

#[test]
fn c3_02_norm_quant_tails_reject_only_multi_format() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};
    use aegon_core::weights::WeightSource;

    let mut cfg = minicpm5_2b_config();
    cfg.hidden_size = 768; // % 512 == 256
    let write = |tag: &str, dtype: DType, bytes: usize| -> WeightSource {
        let p = std::env::temp_dir().join(format!("aegon_c302_{tag}_{}.aegon", std::process::id()));
        {
            let mut w = AegonWriter::create(&p, ArchId::GqaDense, b"{}", b"").unwrap();
            w.add_tensor("blk.0.attn_q.weight", dtype, &[512, 768], &vec![0u8; bytes]).unwrap();
            w.finish().unwrap();
        }
        let ws = WeightSource::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        ws
    };
    let q4 = write("q4", DType::Q4G32, q4_g32_total_bytes(512, 768));
    assert!(validate_qwen35_hexagon_norm_quant_tails(&cfg, &q4).is_ok());
    let q3 = write("q3", DType::Q3G32, q3_g32_total_bytes(512, 768));
    assert!(validate_qwen35_hexagon_norm_quant_tails(&cfg, &q3).is_err());

    // 512-aligned widths never need the check, whatever the format.
    let mut aligned = minicpm5_2b_config();
    aligned.hidden_size = 1024;
    aligned.intermediate_size = 4096;
    aligned.num_attention_heads = 16;
    aligned.head_dim = 64;
    assert!(validate_qwen35_hexagon_norm_quant_tails(&aligned, &q3).is_ok());
}
