use super::*;
use aegon_core::config::{ConvMixConfig, DenseLayerKind};
use aegon_core::format::{AegonWriter, ArchId};

#[test]
fn load_allows_zero_full_attention_interval_when_conv_mix_present() {
    let base_cfg = Qwen35Config {
        vocab_size: 16,
        hidden_size: 64,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        full_attention_interval: 0,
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
        attention_scale: 1.0 / 8.0,
        moe: None,
        conv_mix: None,
    };
    let tok = AegonTokenizer {
        vocab: (0..16).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..16).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: vec![],
        byte_tokens: [0u32; 256],
        bos_id: 1,
        eos_id: 0,
        is_gpt2_byte_bpe: false,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
    };
    let tok_bytes = tok.to_bytes();

    let p_none = std::env::temp_dir().join(format!("aegon_vk_q35_fai0_none_{}.aegon", std::process::id()));
    {
        let wr = AegonWriter::create(&p_none, ArchId::GqaDense, &base_cfg.to_json_bytes(), &tok_bytes).unwrap();
        wr.finish().unwrap();
    }
    let err_plan = planned_qwen35_vulkan_bytes(&WeightSource::open(&p_none).unwrap(), 64).unwrap_err();
    assert!(err_plan.contains("invalid full_attention_interval=0"), "unexpected planner err: {err_plan}");
    let err_load = Qwen35VulkanModel::load(WeightSource::open(&p_none).unwrap(), 64).err().unwrap();
    assert!(err_load.contains("invalid full_attention_interval=0"), "unexpected load err: {err_load}");
    let _ = std::fs::remove_file(&p_none);

    let mut cfg_cm = base_cfg;
    cfg_cm.conv_mix = Some(ConvMixConfig {
        layer_kinds: vec![DenseLayerKind::ShortConv, DenseLayerKind::FullAttn],
        conv_kernel: 3,
        sandwich_norm: false,
        head_gate: false,
        sliding_window: 0,
        sliding_rope_theta: 0.0,
    });
    let p_cm = std::env::temp_dir().join(format!("aegon_vk_q35_fai0_cm_{}.aegon", std::process::id()));
    {
        let wr = AegonWriter::create(&p_cm, ArchId::GqaDense, &cfg_cm.to_json_bytes(), &tok_bytes).unwrap();
        wr.finish().unwrap();
    }
    let err_plan_cm = planned_qwen35_vulkan_bytes(&WeightSource::open(&p_cm).unwrap(), 64).err();
    if let Some(e) = &err_plan_cm {
        assert!(!e.contains("invalid full_attention_interval=0"), "planner rejected conv_mix fai=0: {e}");
    }
    let err_load_cm = Qwen35VulkanModel::load(WeightSource::open(&p_cm).unwrap(), 64).err().unwrap();
    assert!(
        !err_load_cm.contains("invalid full_attention_interval=0"),
        "load must allow full_attention_interval=0 when conv_mix is Some, got: {err_load_cm}"
    );
    let _ = std::fs::remove_file(&p_cm);
}
