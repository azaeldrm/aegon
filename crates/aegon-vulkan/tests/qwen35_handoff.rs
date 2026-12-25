use std::path::Path;
use std::sync::Arc;

use aegon_core::handoff::{
    HandoffState, KvLayerF16, KvStateHandoff, LayerState, copy_kv_remap, f16_head_major_to_q8g32,
    f32_to_f16_fast, q8g32_to_f16_head_major,
};
use aegon_core::quant::f16_to_f32;
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};

const QWEN35_2B_PATH: &str = "/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf";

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

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn qwen35_vk_q8g32_layout_and_cap_8192_vs_2048() {
    let n_kv = 2usize;
    let hd = 256usize;
    let vk_cap = 8192usize;
    let hex_cap = 2048usize;
    let pos = 305usize;
    let kv_dim = n_kv * hd;
    let kv_q8_words = vk_cap * (kv_dim / 4);
    let kv_sc_words = vk_cap * (kv_dim / 64);

    let mut rng = Lcg(99);
    let mut hex_kv = KvLayerF16::new(n_kv, hd, hex_cap, false);
    for h in 0..n_kv {
        for p in 0..pos {
            let o = hex_kv.offset(h, p);
            for d in 0..hd {
                hex_kv.k[o + d] = f32_to_f16_fast(rng.f32() * 3.0);
                hex_kv.v[o + d] = f32_to_f16_fast(rng.f32() * 3.0);
            }
        }
    }

    let mut kv_buf = vec![0u32; 2 * (kv_q8_words + kv_sc_words)];
    let (k_q8, r1) = kv_buf.split_at_mut(kv_q8_words);
    let (k_sc, r2) = r1.split_at_mut(kv_sc_words);
    let (v_q8, v_sc) = r2.split_at_mut(kv_q8_words);
    f16_head_major_to_q8g32(&hex_kv.k, n_kv, hd, hex_cap, false, vk_cap, false, 0..pos, k_q8, k_sc);
    f16_head_major_to_q8g32(&hex_kv.v, n_kv, hd, hex_cap, false, vk_cap, false, 0..pos, v_q8, v_sc);

    let mut vk_exported = KvLayerF16::new(n_kv, hd, vk_cap, false);
    q8g32_to_f16_head_major(k_q8, k_sc, n_kv, hd, vk_cap, false, vk_cap, false, 0..pos, &mut vk_exported.k);
    q8g32_to_f16_head_major(v_q8, v_sc, n_kv, hd, vk_cap, false, vk_cap, false, 0..pos, &mut vk_exported.v);

    let mut hex_back = KvLayerF16::new(n_kv, hd, hex_cap, false);
    copy_kv_remap(&vk_exported, &mut hex_back, pos).unwrap();

    for h in 0..n_kv {
        for p in 0..pos {
            let o = hex_kv.offset(h, p);
            for g in 0..(hd / 32) {
                let amax_k = (0..32)
                    .map(|i| f16_to_f32(hex_kv.k[o + g * 32 + i]).abs())
                    .fold(0.0f32, f32::max);
                let amax_v = (0..32)
                    .map(|i| f16_to_f32(hex_kv.v[o + g * 32 + i]).abs())
                    .fold(0.0f32, f32::max);
                for i in 0..32 {
                    let dk = (f16_to_f32(hex_kv.k[o + g * 32 + i]) - f16_to_f32(hex_back.k[o + g * 32 + i])).abs();
                    let dv = (f16_to_f32(hex_kv.v[o + g * 32 + i]) - f16_to_f32(hex_back.v[o + g * 32 + i])).abs();
                    assert!(dk <= amax_k / 127.0 * 0.52 + 2e-3, "K err {dk} h={h} p={p}");
                    assert!(dv <= amax_v / 127.0 * 0.52 + 2e-3, "V err {dv} h={h} p={p}");
                }
            }
        }
    }
}

fn build_300_token_prompt(model: &Qwen35VulkanModel) -> Vec<u32> {
    let base = concat!(
        "In heterogeneous mobile inference on Snapdragon SoCs, splitting prefill and decode ",
        "across compute accelerators yields dramatic latency and efficiency improvements. ",
        "During prompt processing, the Adreno GPU executes high-throughput matrix multiplications ",
        "using packed integer dot products across batched tokens, while during autoregressive token ",
        "generation, the Hexagon v75 NPU streams quantized weights directly through its HVX vector ",
        "units and tightly coupled memory at sustained LPDDR5X bandwidth. ",
        "For hybrid sequence models like Qwen3.5 that interleave three Gated DeltaNet linear ",
        "recurrent layers with one full grouped-query attention layer, transferring session state ",
        "cleanly requires moving both the causal depthwise convolution histories, the per-head ",
        "recurrent state matrices, and the full-attention key-value caches without numerical drift. ",
        "Question: summarize the two-phase heterogeneous execution strategy and explain why ",
        "preserving exact recurrent state alongside quantized attention caches is critical.\nAnswer:"
    );
    let mut text = String::new();
    let mut toks = Vec::new();
    while toks.len() < 280 {
        text.push_str(base);
        text.push('\n');
        toks = model.tokenizer.encode(&text, true);
    }
    toks.truncate(300);
    toks
}

#[test]
fn qwen35_2b_vulkan_handoff_gpu_roundtrip_and_cpu_parity() {
    let model_path = Path::new(QWEN35_2B_PATH);
    if !model_path.exists() {
        eprintln!("[skip] model absent: {}", model_path.display());
        return;
    }

    let weights = WeightSource::open(model_path).expect("open Qwen3.5-2B GGUF");
    let model = match Qwen35VulkanModel::load(weights, 8192) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[skip] Vulkan device unavailable: {e}");
            return;
        }
    };

    let prompt = build_300_token_prompt(&model);
    assert!(
        prompt.len() >= 250 && prompt.len() <= 350,
        "unexpected prompt len {}",
        prompt.len()
    );

    let mut sess_a = Qwen35VulkanSession::new(Arc::clone(&model), 8192).unwrap();
    sess_a.prefill_tokens(&prompt).unwrap();
    let tok0_a = argmax(&sess_a.logits) as u32;
    let a_prefill_logits = sess_a.logits.clone();
    let mut a_tokens = Vec::with_capacity(16);
    let mut a_step1_logits = Vec::new();
    let mut cur = tok0_a;
    for step in 0..16 {
        sess_a.forward_token(cur, true).unwrap();
        if step == 0 {
            a_step1_logits = sess_a.logits.clone();
        }
        cur = argmax(&sess_a.logits) as u32;
        a_tokens.push(cur);
    }

    let mut sess_b = Qwen35VulkanSession::new(Arc::clone(&model), 8192).unwrap();
    sess_b.prefill_tokens(&prompt).unwrap();
    let mut exported = HandoffState::default();
    sess_b.export_state(&mut exported).unwrap();
    assert_eq!(exported.arch, "qwen35");
    assert_eq!(exported.pos, prompt.len());
    assert_eq!(exported.layers.len(), model.cfg.num_hidden_layers);
    assert_eq!(exported.logits.len(), model.cfg.vocab_size);
    drop(sess_b);

    let mut sess_c = Qwen35VulkanSession::new(Arc::clone(&model), 2048).unwrap();
    sess_c.import_state(&exported).unwrap();
    assert_eq!(sess_c.pos, prompt.len());
    assert_eq!(argmax(&sess_c.logits) as u32, tok0_a);
    assert_eq!(max_abs_diff(&a_prefill_logits, &sess_c.logits), 0.0);

    assert!(sess_c.commit_verify(2, 1).is_err());

    let mut reexported = HandoffState::default();
    sess_c.export_state(&mut reexported).unwrap();
    for (l, (ea, eb)) in exported.layers.iter().zip(reexported.layers.iter()).enumerate() {
        if let (LayerState::Recurrent(ra), LayerState::Recurrent(rb)) = (ea, eb) {
            for (i, (x, y)) in ra.conv.iter().zip(rb.conv.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "DeltaNet conv not bit-exact at l={l} i={i}");
            }
            for (i, (x, y)) in ra.s.iter().zip(rb.s.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "DeltaNet S not bit-exact at l={l} i={i}");
            }
        }
    }

    let mut bad_state = exported.clone();
    bad_state.arch = "wrong".to_string();
    assert!(sess_c.import_state(&bad_state).is_err());
    assert_eq!(sess_c.pos, prompt.len());

    let mut c_tokens = Vec::with_capacity(16);
    let mut c_step1_logits = Vec::new();
    let mut cur = argmax(&sess_c.logits) as u32;
    for step in 0..16 {
        sess_c.forward_token(cur, true).unwrap();
        if step == 0 {
            c_step1_logits = sess_c.logits.clone();
        }
        cur = argmax(&sess_c.logits) as u32;
        c_tokens.push(cur);
    }

    let step1_diff = max_abs_diff(&a_step1_logits, &c_step1_logits);
    let step1_argmax_a = argmax(&a_step1_logits);
    let step1_argmax_c = argmax(&c_step1_logits);
    eprintln!(
        "[qwen35-2b VK->VK] prompt_toks={} step1_max_abs_diff={step1_diff:.6} step1_argmax=({step1_argmax_a},{step1_argmax_c}) tokens_match={}",
        prompt.len(),
        a_tokens == c_tokens
    );
    assert_eq!(step1_argmax_a, step1_argmax_c, "first-step argmax mismatch");
    assert!(step1_diff < 5e-3, "first-step logits max_abs_diff {step1_diff} >= 5e-3");
    assert_eq!(c_tokens, a_tokens, "16 greedy decoded tokens diverged:\n  A={a_tokens:?}\n  C={c_tokens:?}");

    let cpu_weights = WeightSource::open(model_path).expect("reopen GGUF for CPU");
    let cpu_model = Arc::new(Qwen35CpuModel::load(cpu_weights).expect("load Qwen3.5-2B CPU"));
    let mut cpu_sess = Qwen35CpuSession::new(cpu_model, 2048, 0);
    cpu_sess.import_state(&exported).unwrap();
    let mut cpu_tokens = Vec::with_capacity(4);
    let mut cpu_step1_diff = 0.0f32;
    let mut cur = argmax(&cpu_sess.logits) as u32;
    for step in 0..4 {
        cpu_sess.forward_token(cur, true).unwrap();
        if step == 0 {
            cpu_step1_diff = max_abs_diff(&a_step1_logits, &cpu_sess.logits);
        }
        cur = argmax(&cpu_sess.logits) as u32;
        cpu_tokens.push(cur);
    }
    eprintln!(
        "[qwen35-2b VK->CPU] step1_max_abs_diff={cpu_step1_diff:.6} cpu_tokens={cpu_tokens:?} vk_tokens={:?}",
        &a_tokens[..4]
    );
    assert_eq!(cpu_tokens, a_tokens[..4], "CPU decode after Vulkan export diverged");
}

#[test]
fn qwen4_moe_vulkan_f16_state_handoff_roundtrip() {
    use aegon_core::config::Qwen4MoeConfig;
    use aegon_core::format::{AegonWriter, ArchId, DType, ExpertDType};
    use aegon_core::quant::{
        q4_row_stride_bytes, quantize_matrix_q3_g32, quantize_matrix_q4_g32,
        quantize_row_packed_q4_g32,
    };
    use aegon_core::tokenizer::AegonTokenizer;
    use aegon_vulkan::qwen4_moe_vk::{Qwen4MoeVulkanModel, Qwen4MoeVulkanSession};
    use aegon_vulkan::vk::VkContext;

    if VkContext::new().is_err() {
        eprintln!("[skip] qwen4_moe_vulkan_f16_state_handoff_roundtrip: no Vulkan device");
        return;
    }

    let hs = 64usize;
    let hc = 2usize;
    let hc_hs = hs * hc;
    let hc_lr = 64usize;
    let inter = 64usize;
    let n_layers = 2usize;
    let n_experts = 4usize;
    let topk = 2usize;
    let vocab = 16usize;

    let cfg = Qwen4MoeConfig {
        vocab_size: vocab,
        hidden_size: hs,
        num_hidden_layers: n_layers,
        hc_count: hc,
        hc_lowrank: hc_lr,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 64,
        rotary_dim: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers: vec![false, false],
        indexer_n_heads: 1,
        indexer_head_dim: 32,
        indexer_budget: 64,
        indexer_compress_ratio: 4,
        ssm_conv_kernel: 4,
        ssm_state_size: 32,
        ssm_num_k_heads: 2,
        ssm_num_v_heads: 2,
        ssm_inner_size: 64,
        num_experts: n_experts,
        num_experts_per_tok: topk,
        moe_intermediate_size: inter,
        shared_expert_intermediate_size: inter,
        ple_layers: vec![],
        ple_ngram_size: 3,
        ple_heads_per_ngram: 2,
        ple_head_dim: 32,
        ple_conv_kernel: 4,
        ple_eos_token_id: 1,
        ple_layer_multipliers: vec![],
        ple_head_offsets: vec![],
        ple_head_vocab_sizes: vec![],
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
    };
    let tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: vec![],
        byte_tokens: [0u32; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
    };
    let mut rng = Lcg(42);
    let mut gen_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| rng.f32() * scale).collect()
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let path = std::env::temp_dir().join(format!(
        "aegon_vk_q4m_f16handoff_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
        let emb_vals = gen_vec(vocab * hs, 1.0);
        let rs = q4_row_stride_bytes(hs);
        let mut emb_out = vec![0u8; vocab * rs];
        for r in 0..vocab {
            quantize_row_packed_q4_g32(&emb_vals[r * hs..(r + 1) * hs], &mut emb_out[r * rs..(r + 1) * rs]);
        }
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &emb_out).unwrap();
        wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &quantize_matrix_q4_g32(&gen_vec(vocab * hs, 0.4), vocab, hs)).unwrap();
        wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
        wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &quantize_matrix_q4_g32(&gen_vec(hc_lr * hc_hs, 0.4), hc_lr, hc_hs)).unwrap();
        wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &quantize_matrix_q4_g32(&gen_vec(hc_hs * hc_lr, 0.4), hc_hs, hc_lr)).unwrap();
        for l in 0..n_layers {
            let p = format!("blk.{l}");
            wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &quantize_matrix_q4_g32(&gen_vec((hc_lr + hc) * hc_hs, 0.4), hc_lr + hc, hc_hs)).unwrap();
            wr.add_tensor(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &quantize_matrix_q4_g32(&gen_vec(hc_hs * hc_lr, 0.4), hc_hs, hc_lr)).unwrap();
            wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[256, hs as u64], &quantize_matrix_q4_g32(&gen_vec(256 * hs, 0.4), 256, hs)).unwrap();
            wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[64, hs as u64], &quantize_matrix_q4_g32(&gen_vec(64 * hs, 0.4), 64, hs)).unwrap();
            wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[64, hs as u64], &quantize_matrix_q4_g32(&gen_vec(64 * hs, 0.4), 64, hs)).unwrap();
            wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, 128], &quantize_matrix_q4_g32(&gen_vec(hs * 128, 0.4), hs, 128)).unwrap();
            wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
            wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &quantize_matrix_q4_g32(&gen_vec((hc_lr + hc) * hc_hs, 0.4), hc_lr + hc, hc_hs)).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &quantize_matrix_q4_g32(&gen_vec(hc_hs * hc_lr, 0.4), hc_hs, hc_lr)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, 0.35))).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, 0.2))).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &quantize_matrix_q4_g32(&gen_vec(inter * hs, 0.4), inter, hs)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &quantize_matrix_q4_g32(&gen_vec(inter * hs, 0.4), inter, hs)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, inter as u64], &quantize_matrix_q4_g32(&gen_vec(hs * inter, 0.4), hs, inter)).unwrap();
            let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
            let mut blob = Vec::new();
            for _ in 0..n_experts {
                blob.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(inter * hs, 0.4), inter, hs));
                blob.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(inter * hs, 0.4), inter, hs));
                blob.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(hs * inter, 0.4), hs, inter));
            }
            wr.add_tensor(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[n_experts as u64, stride as u64], &blob).unwrap();
        }
        wr.finish().unwrap();
    }

    let model = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&path).unwrap(), 64).unwrap());
    let _ = std::fs::remove_file(&path);
    let prompt = [2u32, 5, 7, 3, 11, 4, 9, 6, 13, 8];

    let mut sess_a = Qwen4MoeVulkanSession::new(Arc::clone(&model), 64, 2).unwrap();
    sess_a.prefill_tokens(&prompt).unwrap();
    let tok0 = argmax(&sess_a.logits) as u32;
    let ref_step0 = sess_a.logits.clone();
    sess_a.forward_token(tok0, true).unwrap();
    let ref_step1 = sess_a.logits.clone();

    let mut sess_b = Qwen4MoeVulkanSession::new(Arc::clone(&model), 64, 2).unwrap();
    sess_b.prefill_tokens(&prompt).unwrap();
    let mut st_f16 = HandoffState::default();
    sess_b.export_state(&mut st_f16).unwrap();
    assert_eq!(st_f16.pos, prompt.len());

    let mut sess_d = Qwen4MoeVulkanSession::new(Arc::clone(&model), 32, 2).unwrap();
    sess_d.import_state(&st_f16).unwrap();
    assert_eq!(max_abs_diff(&sess_d.logits, &ref_step0), 0.0);
    let mut bad = st_f16.clone();
    bad.layers[1] = LayerState::None;
    assert!(sess_d.import_state(&bad).is_err());
    assert_eq!(sess_d.pos, prompt.len());
    sess_d.forward_token(tok0, true).unwrap();
    assert_eq!(argmax(&sess_d.logits), argmax(&ref_step1));
}
