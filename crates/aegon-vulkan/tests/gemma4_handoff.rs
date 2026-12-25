use std::path::Path;
use std::sync::Arc;

use aegon_core::handoff::{HandoffState, KvStateHandoff, LayerState};
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_vulkan::gemma4_vk::{Gemma4VulkanModel, Gemma4VulkanSession};
use aegon_vulkan::vk::VkContext;

const E2B_MODEL_PATH: &str = "/tmp/gemma-4-E2B.aegon";
const E4B_MODEL_PATH: &str = "/srv/code/aegon/.local/models/gemma-4-e4b-q4.aegon";

fn argmax(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn build_prompt_tokens(model: &Gemma4VulkanModel, min_len: usize) -> Vec<u32> {
    let seed = "The quick brown fox jumps over the lazy dog while engineers inspect sliding window attention caches, KV ring buffers, rotary position embeddings, and quantized group scales across heterogeneous mobile accelerators. ";
    let mut text = String::new();
    let mut tokens = Vec::new();
    while tokens.len() < min_len {
        text.push_str(seed);
        let mut t = vec![model.cfg.bos_token_id];
        t.extend(model.tokenizer.encode(&text, false));
        tokens = t;
    }
    tokens.truncate(min_len);
    tokens
}

fn run_gpu_handoff_suite(model_path: &str, label: &str, test_cpu: bool) {
    if !Path::new(model_path).exists() {
        eprintln!("[skip] {label}: model not found at {model_path}");
        return;
    }
    if VkContext::new().is_err() {
        eprintln!("[skip] {label}: no Vulkan device available");
        return;
    }

    let max_ctx = 2048usize;
    let ws = WeightSource::open(Path::new(model_path)).expect("open model weights");
    let model = Arc::new(Gemma4VulkanModel::load(ws, max_ctx).expect("load vulkan model"));
    let prompt = build_prompt_tokens(&model, 600);
    assert!(
        prompt.len() > model.cfg.sliding_window,
        "prompt ({}) must exceed sliding_window ({}) to test SWA ring wrap",
        prompt.len(),
        model.cfg.sliding_window
    );

    let mut sess_a = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_a");
    sess_a.prefill_tokens(&prompt).expect("sess_a prefill");
    let a_step0_logits = sess_a.logits.clone();
    let mut tokens_a = Vec::with_capacity(16);
    let mut tok = argmax(&sess_a.logits);
    tokens_a.push(tok);
    let mut a_step1_logits = Vec::new();
    for step in 1..16 {
        sess_a.forward_token(tok, true).expect("sess_a decode");
        if step == 1 {
            a_step1_logits = sess_a.logits.clone();
        }
        tok = argmax(&sess_a.logits);
        tokens_a.push(tok);
    }
    drop(sess_a);

    let mut sess_b = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_b");
    sess_b.prefill_tokens(&prompt).expect("sess_b prefill");
    let mut state = HandoffState::default();
    sess_b.export_state(&mut state).expect("sess_b export");
    assert_eq!(state.arch, "gemma4");
    assert_eq!(state.pos, prompt.len());
    assert_eq!(state.layers.len(), model.cfg.first_kv_shared_layer());
    assert_eq!(state.logits.len(), model.cfg.vocab_size);
    drop(sess_b);

    let mut sess_c = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_c");
    sess_c.import_state(&state).expect("sess_c import");
    assert_eq!(sess_c.pos, prompt.len());
    let step0_diff = max_abs_diff(&sess_c.logits, &a_step0_logits);

    let mut tokens_c = Vec::with_capacity(16);
    let mut tok_c = argmax(&sess_c.logits);
    tokens_c.push(tok_c);
    let mut c_step1_logits = Vec::new();
    for step in 1..16 {
        sess_c.forward_token(tok_c, true).expect("sess_c decode");
        if step == 1 {
            c_step1_logits = sess_c.logits.clone();
        }
        tok_c = argmax(&sess_c.logits);
        tokens_c.push(tok_c);
    }

    let step1_diff = max_abs_diff(&c_step1_logits, &a_step1_logits);
    let step1_argmax_match = argmax(&c_step1_logits) == argmax(&a_step1_logits);
    eprintln!(
        "[{label} handoff @ pos={}] step0_logits_max_diff={step0_diff:.3e} step1_logits_max_diff={step1_diff:.3e} step1_argmax_match={step1_argmax_match} tokens_match={}",
        prompt.len(),
        tokens_c == tokens_a,
    );
    assert_eq!(
        tokens_c, tokens_a,
        "{label}: imported session greedy tokens diverged: C={tokens_c:?} vs A={tokens_a:?}"
    );
    assert!(step1_argmax_match, "{label}: step-1 argmax mismatch");
    assert!(
        step1_diff < 5e-3,
        "{label}: step-1 logits max_abs_diff exceeded 5e-3: {step1_diff}"
    );
    drop(sess_c);

    if test_cpu {
        let cpu_ws = WeightSource::open(Path::new(model_path)).expect("open cpu weights");
        let cpu_model = Arc::new(Gemma4CpuModel::load(cpu_ws).expect("load cpu model"));
        let mut cpu_sess = Gemma4CpuSession::new(cpu_model, max_ctx, 0);
        cpu_sess.import_state(&state).expect("cpu import");
        assert_eq!(cpu_sess.pos, prompt.len());
        let mut cpu_tokens = Vec::with_capacity(4);
        let mut ct = argmax(&cpu_sess.logits);
        cpu_tokens.push(ct);
        let mut cpu_step1_logits = Vec::new();
        for step in 1..4 {
            cpu_sess.forward_token(ct, true).expect("cpu decode");
            if step == 1 {
                cpu_step1_logits = cpu_sess.logits.clone();
            }
            ct = argmax(&cpu_sess.logits);
            cpu_tokens.push(ct);
        }
        let cpu_step1_diff = max_abs_diff(&cpu_step1_logits, &a_step1_logits);
        eprintln!(
            "[{label} vk->cpu @ pos={}] cpu_tokens={cpu_tokens:?} vk_tokens={:?} step1_logits_max_diff={cpu_step1_diff:.3e}",
            prompt.len(),
            &tokens_a[..4],
        );
        assert_eq!(cpu_tokens, tokens_a[..4], "{label}: CPU decode after Vulkan import diverged");
    }
}

#[test]
fn gemma4_e2b_vulkan_handoff_roundtrip_and_cpu() {
    run_gpu_handoff_suite(E2B_MODEL_PATH, "Gemma4-E2B", true);
}

#[test]
fn gemma4_e4b_vulkan_handoff_roundtrip() {
    run_gpu_handoff_suite(E4B_MODEL_PATH, "Gemma4-E4B", false);
}

#[test]
fn gemma4_vulkan_import_validation() {
    if !Path::new(E2B_MODEL_PATH).exists() {
        eprintln!("[skip] validation: model not found at {E2B_MODEL_PATH}");
        return;
    }
    if VkContext::new().is_err() {
        eprintln!("[skip] validation: no Vulkan device available");
        return;
    }
    let max_ctx = 256usize;
    let ws = WeightSource::open(Path::new(E2B_MODEL_PATH)).expect("open E2B");
    let model = Arc::new(Gemma4VulkanModel::load(ws, max_ctx).expect("load E2B"));
    let mut sess = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess");
    sess.forward_token(model.cfg.bos_token_id, true).expect("forward bos");
    let orig_pos = sess.pos;
    let orig_logits = sess.logits.clone();

    let mut valid = HandoffState::default();
    sess.export_state(&mut valid).expect("export");

    let mut bad = valid.clone();
    bad.arch = "qwen35".into();
    assert!(sess.import_state(&bad).is_err());
    assert_eq!(sess.pos, orig_pos);
    assert_eq!(sess.logits, orig_logits);

    let mut bad = valid.clone();
    bad.pos = max_ctx + 1;
    assert!(sess.import_state(&bad).is_err());
    assert_eq!(sess.pos, orig_pos);

    let mut bad = valid.clone();
    bad.layers.push(LayerState::None);
    assert!(sess.import_state(&bad).is_err());
    assert_eq!(sess.pos, orig_pos);

    let mut bad = valid.clone();
    bad.logits.pop();
    assert!(sess.import_state(&bad).is_err());
    assert_eq!(sess.pos, orig_pos);
    assert_eq!(sess.logits, orig_logits);
}
