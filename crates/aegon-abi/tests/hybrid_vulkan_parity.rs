//! Host multi-turn equivalence tests for [`HybridSession`] without Hexagon hardware.
//!
//! Instantiates `HybridSession` with Vulkan as both prefill and decode backends (two separate
//! Vulkan sessions sharing one loaded model) and verifies that a multi-turn conversation:
//!   Turn 1: 600-token prefill (>= threshold -> prefill side + handoff) -> 16 decode steps
//!   Turn 2: 10-token prefill (< threshold -> decode side, no handoff) -> 8 decode steps
//!   Turn 3: 100-token prefill (>= threshold -> resync decode->prefill + prefill + handoff) -> 16 decode steps
//! produces the exact same greedy token stream as a single uninterrupted Vulkan session.
//!
//! Skips cleanly (prints a note and passes) when the model file or a Vulkan device is absent.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon::{HybridBackendSession, HybridConfig, HybridSession};
use aegon_core::weights::WeightSource;
use aegon_vulkan::{
    Gemma4VulkanModel, Gemma4VulkanSession, Qwen35VulkanModel, Qwen35VulkanSession,
};

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn make_token_chunk(
    base_tokens: &[u32],
    target_len: usize,
    offset: usize,
) -> Vec<u32> {
    assert!(!base_tokens.is_empty());
    (0..target_len)
        .map(|i| base_tokens[(offset + i) % base_tokens.len()])
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn run_multiturn_parity<S>(
    label: &str,
    mut hybrid: HybridSession<S, S>,
    mut reference: S,
    turn1: &[u32],
    turn2: &[u32],
    turn3: &[u32],
    expect_gpu_handoffs: u32,
) where
    S: HybridBackendSession,
{
    let t0 = Instant::now();
    let mut worst_logit_diff = 0.0f32;

    // --- Turn 1: 600-token long prefill (>= 32) -> prefill backend + handoff -> decode 16 ---
    hybrid.prefill_tokens(turn1).expect("hybrid turn1 prefill");
    reference.prefill_tokens(turn1).expect("ref turn1 prefill");

    assert_eq!(hybrid.pos(), turn1.len());
    assert_eq!(reference.pos(), turn1.len());
    assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 1);
    assert_eq!(hybrid.handoff_stats().decode_to_prefill_count, 0);
    worst_logit_diff = worst_logit_diff.max(max_abs_diff(hybrid.logits(), reference.logits()));

    let mut h_tok = argmax(hybrid.logits());
    let mut r_tok = argmax(reference.logits());
    assert_eq!(
        h_tok, r_tok,
        "[{label}] turn1 post-prefill token mismatch: hybrid={h_tok} ref={r_tok}"
    );
    let mut turn1_tokens = vec![h_tok];
    for step in 0..16 {
        hybrid
            .forward_token(h_tok, true)
            .expect("hybrid turn1 decode");
        reference
            .forward_token(r_tok, true)
            .expect("ref turn1 decode");
        worst_logit_diff = worst_logit_diff.max(max_abs_diff(hybrid.logits(), reference.logits()));
        h_tok = argmax(hybrid.logits());
        r_tok = argmax(reference.logits());
        assert_eq!(
            h_tok, r_tok,
            "[{label}] turn1 decode step {step} mismatch: hybrid={h_tok} ref={r_tok}"
        );
        turn1_tokens.push(h_tok);
    }

    // --- Turn 2: 10-token short prefill (< 32) -> decode backend directly, NO handoff -> decode 8 ---
    hybrid.prefill_tokens(turn2).expect("hybrid turn2 prefill");
    reference.prefill_tokens(turn2).expect("ref turn2 prefill");

    assert_eq!(hybrid.pos(), reference.pos());
    assert_eq!(
        hybrid.handoff_stats().prefill_to_decode_count,
        1,
        "[{label}] turn2 short prefill must not trigger prefill->decode handoff"
    );
    assert_eq!(
        hybrid.handoff_stats().decode_to_prefill_count,
        0,
        "[{label}] turn2 short prefill must not trigger decode->prefill resync"
    );
    worst_logit_diff = worst_logit_diff.max(max_abs_diff(hybrid.logits(), reference.logits()));

    h_tok = argmax(hybrid.logits());
    r_tok = argmax(reference.logits());
    assert_eq!(
        h_tok, r_tok,
        "[{label}] turn2 post-prefill token mismatch: hybrid={h_tok} ref={r_tok}"
    );
    let mut turn2_tokens = vec![h_tok];
    for step in 0..8 {
        hybrid
            .forward_token(h_tok, true)
            .expect("hybrid turn2 decode");
        reference
            .forward_token(r_tok, true)
            .expect("ref turn2 decode");
        worst_logit_diff = worst_logit_diff.max(max_abs_diff(hybrid.logits(), reference.logits()));
        h_tok = argmax(hybrid.logits());
        r_tok = argmax(reference.logits());
        assert_eq!(
            h_tok, r_tok,
            "[{label}] turn2 decode step {step} mismatch: hybrid={h_tok} ref={r_tok}"
        );
        turn2_tokens.push(h_tok);
    }

    // --- Turn 3: 100-token long prefill (>= 32) -> resync decode->prefill + prefill + handoff -> decode 16 ---
    hybrid.prefill_tokens(turn3).expect("hybrid turn3 prefill");
    reference.prefill_tokens(turn3).expect("ref turn3 prefill");

    assert_eq!(hybrid.pos(), reference.pos());
    assert_eq!(
        hybrid.handoff_stats().decode_to_prefill_count,
        1,
        "[{label}] turn3 long prefill must trigger decode->prefill resync"
    );
    assert_eq!(
        hybrid.handoff_stats().prefill_to_decode_count,
        2,
        "[{label}] turn3 long prefill must trigger prefill->decode handoff"
    );
    assert_eq!(
        hybrid.handoff_stats().gpu_handoff_count,
        expect_gpu_handoffs,
        "[{label}] unexpected gpu_handoff_count"
    );
    worst_logit_diff = worst_logit_diff.max(max_abs_diff(hybrid.logits(), reference.logits()));

    h_tok = argmax(hybrid.logits());
    r_tok = argmax(reference.logits());
    assert_eq!(
        h_tok, r_tok,
        "[{label}] turn3 post-prefill token mismatch: hybrid={h_tok} ref={r_tok}"
    );
    let mut turn3_tokens = vec![h_tok];
    for step in 0..16 {
        hybrid
            .forward_token(h_tok, true)
            .expect("hybrid turn3 decode");
        reference
            .forward_token(r_tok, true)
            .expect("ref turn3 decode");
        worst_logit_diff = worst_logit_diff.max(max_abs_diff(hybrid.logits(), reference.logits()));
        h_tok = argmax(hybrid.logits());
        r_tok = argmax(reference.logits());
        assert_eq!(
            h_tok, r_tok,
            "[{label}] turn3 decode step {step} mismatch: hybrid={h_tok} ref={r_tok}"
        );
        turn3_tokens.push(h_tok);
    }

    assert_eq!(
        worst_logit_diff, 0.0,
        "[{label}] expected exact 0.0 logit diff across all 3 turns, got {worst_logit_diff}"
    );

    let hs = hybrid.handoff_stats();
    eprintln!(
        "[{label}] PASS in {:.2}s: final_pos={}, handoffs={} (gpu={}, vk->dec {:.1}ms, dec->vk {:.1}ms | gpu={:.1}ms memcpy={:.1}ms sync={:.1}ms, {:.2} MiB), max_logit_diff={worst_logit_diff:.1e}, matched {}/{}/{} tokens",
        t0.elapsed().as_secs_f64(),
        hybrid.pos(),
        hs.handoff_count,
        hs.gpu_handoff_count,
        hs.prefill_to_decode_ms,
        hs.decode_to_prefill_ms,
        hs.handoff_gpu_ms,
        hs.handoff_memcpy_ms,
        hs.handoff_sync_ms,
        hs.total_handoff_bytes as f64 / (1024.0 * 1024.0),
        turn1_tokens.len(),
        turn2_tokens.len(),
        turn3_tokens.len(),
    );
}

#[test]
fn gemma4_e2b_hybrid_vulkan_multiturn_parity() {
    let path = Path::new("/tmp/gemma-4-E2B.aegon");
    if !path.exists() {
        eprintln!(
            "[gemma4_e2b_hybrid_vulkan_multiturn_parity] skipping: {} not found",
            path.display()
        );
        return;
    }

    let weights = match WeightSource::open(path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("[gemma4_e2b_hybrid_vulkan_multiturn_parity] skipping: open failed: {e}");
            return;
        }
    };
    let model = match Gemma4VulkanModel::load(weights, 2048) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[gemma4_e2b_hybrid_vulkan_multiturn_parity] skipping: Vulkan unavailable: {e}");
            return;
        }
    };

    let sample_text = "<|turn>user\nYou are verifying multi-turn KV cache handoff across sliding-window and full-attention layers in Aegon. \
The mission code is ORION-9472 and the telemetry archive resides in sector 7G. \
Summarize how Vulkan batched prefill cooperates with Hexagon decode across turns while preserving exact token parity. ";
    let mut seed_tokens = model.tokenizer.encode(sample_text, true);
    if seed_tokens.is_empty() {
        seed_tokens = vec![2, 100, 200, 300, 400];
    }
    let body_tokens = &seed_tokens[1.min(seed_tokens.len() - 1)..];
    let mut turn1 = vec![seed_tokens[0]];
    turn1.extend(make_token_chunk(body_tokens, 599, 0));
    let turn2 = make_token_chunk(body_tokens, 10, 17);
    let turn3 = make_token_chunk(body_tokens, 100, 31);

    let prefill_sess = Gemma4VulkanSession::new(Arc::clone(&model), 2048, 0).expect("vk prefill");
    let decode_sess = Gemma4VulkanSession::new(Arc::clone(&model), 2048, 0).expect("vk decode");
    let reference = Gemma4VulkanSession::new(Arc::clone(&model), 2048, 0).expect("vk ref");

    let cfg = HybridConfig {
        keep_prefill: true,
        prefill_min_tokens: 32,
        verbose: true,
        prefill_label: "vk_prefill",
        decode_label: "vk_decode",
    };
    let mut hybrid_gpu = HybridSession::new(Some(prefill_sess), decode_sess, cfg.clone(), None);
    hybrid_gpu.set_gpu_handoff(true);
    run_multiturn_parity(
        "gemma4-e2b-vk-hybrid-gpu",
        hybrid_gpu,
        reference,
        &turn1,
        &turn2,
        &turn3,
        3,
    );

    // Also verify AEGON_HYBRID_GPU_HANDOFF=0 (CPU reference path) produces exact 0.0 logit diff.
    let prefill_cpu = Gemma4VulkanSession::new(Arc::clone(&model), 2048, 0).expect("vk prefill cpu");
    let decode_cpu = Gemma4VulkanSession::new(Arc::clone(&model), 2048, 0).expect("vk decode cpu");
    let ref_cpu = Gemma4VulkanSession::new(Arc::clone(&model), 2048, 0).expect("vk ref cpu");
    let mut hybrid_cpu = HybridSession::new(Some(prefill_cpu), decode_cpu, cfg, None);
    hybrid_cpu.set_gpu_handoff(false);
    run_multiturn_parity(
        "gemma4-e2b-vk-hybrid-cpu",
        hybrid_cpu,
        ref_cpu,
        &turn1,
        &turn2,
        &turn3,
        0,
    );
}

#[test]
fn qwen35_2b_hybrid_vulkan_multiturn_parity() {
    let path = Path::new("/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf");
    if !path.exists() {
        eprintln!(
            "[qwen35_2b_hybrid_vulkan_multiturn_parity] skipping: {} not found",
            path.display()
        );
        return;
    }

    let weights = match WeightSource::open(path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("[qwen35_2b_hybrid_vulkan_multiturn_parity] skipping: open failed: {e}");
            return;
        }
    };
    let model = match Qwen35VulkanModel::load(weights, 2048) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[qwen35_2b_hybrid_vulkan_multiturn_parity] skipping: Vulkan unavailable: {e}");
            return;
        }
    };

    let sample_text = "<|im_start|>user\nVerify multi-turn KV and Gated DeltaNet recurrent state handoff in Aegon. \
The mission code is ORION-9472 and the telemetry archive resides in sector 7G. \
Explain how Vulkan batched prefill and decode handoff preserve exact outputs across short and long turns. ";
    let mut seed_tokens = model.tokenizer.encode(sample_text, false);
    if seed_tokens.is_empty() {
        seed_tokens = vec![100, 200, 300, 400];
    }
    let turn1 = make_token_chunk(&seed_tokens, 600, 0);
    let turn2 = make_token_chunk(&seed_tokens, 10, 11);
    let turn3 = make_token_chunk(&seed_tokens, 100, 23);

    let prefill_sess = Qwen35VulkanSession::new(Arc::clone(&model), 2048).expect("vk prefill");
    let decode_sess = Qwen35VulkanSession::new(Arc::clone(&model), 2048).expect("vk decode");
    let reference = Qwen35VulkanSession::new(Arc::clone(&model), 2048).expect("vk ref");

    let cfg = HybridConfig {
        keep_prefill: true,
        prefill_min_tokens: 32,
        verbose: true,
        prefill_label: "vk_prefill",
        decode_label: "vk_decode",
    };
    let mut hybrid_gpu = HybridSession::new(Some(prefill_sess), decode_sess, cfg.clone(), None);
    hybrid_gpu.set_gpu_handoff(true);
    run_multiturn_parity(
        "qwen35-2b-vk-hybrid-gpu",
        hybrid_gpu,
        reference,
        &turn1,
        &turn2,
        &turn3,
        3,
    );

    let prefill_cpu = Qwen35VulkanSession::new(Arc::clone(&model), 2048).expect("vk prefill cpu");
    let decode_cpu = Qwen35VulkanSession::new(Arc::clone(&model), 2048).expect("vk decode cpu");
    let ref_cpu = Qwen35VulkanSession::new(Arc::clone(&model), 2048).expect("vk ref cpu");
    let mut hybrid_cpu = HybridSession::new(Some(prefill_cpu), decode_cpu, cfg, None);
    hybrid_cpu.set_gpu_handoff(false);
    run_multiturn_parity(
        "qwen35-2b-vk-hybrid-cpu",
        hybrid_cpu,
        ref_cpu,
        &turn1,
        &turn2,
        &turn3,
        0,
    );
}
