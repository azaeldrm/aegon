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
use aegon_core::vision::{ImageEmbeds, PrefillSpan};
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

fn make_scaled_random_image(grid_w: usize, grid_h: usize, dim: usize, target_rms: f32, seed: u64) -> ImageEmbeds {
    let n = grid_w * grid_h * dim;
    let mut state = seed;
    let mut data = Vec::with_capacity(n);
    let mut sum_sq = 0.0f64;
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
        sum_sq += (u as f64) * (u as f64);
        data.push(u);
    }
    let rms = (sum_sq / n as f64).sqrt() as f32;
    let scale = if rms > 0.0 { target_rms / rms } else { 1.0 };
    for v in &mut data {
        *v *= scale;
    }
    ImageEmbeds { data, dim, grid_w, grid_h }
}

fn run_multimodal_multiturn_parity<S>(
    label: &str,
    mut hybrid: HybridSession<S, S>,
    mut reference: S,
    pre: &[u32],
    img: &ImageEmbeds,
    post: &[u32],
    short_turn2: &[u32],
    long_turn3: &[u32],
    expect_gpu_handoffs: u32,
) where
    S: HybridBackendSession,
{
    let spans1 = [PrefillSpan::Tokens(pre), PrefillSpan::Image(img), PrefillSpan::Tokens(post)];
    hybrid.prefill_spans(&spans1).expect("hybrid turn1 prefill_spans");
    reference.prefill_spans(&spans1).expect("ref turn1 prefill_spans");
    assert_eq!(hybrid.pos(), reference.pos());
    assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 1);
    assert_eq!(max_abs_diff(hybrid.logits(), reference.logits()), 0.0, "[{label}] turn1 prefill diff");

    let mut tok = argmax(hybrid.logits());
    for step in 0..8 {
        hybrid.forward_token(tok, true).expect("hybrid turn1 decode");
        reference.forward_token(tok, true).expect("ref turn1 decode");
        assert_eq!(max_abs_diff(hybrid.logits(), reference.logits()), 0.0, "[{label}] turn1 decode {step} diff");
        tok = argmax(hybrid.logits());
    }

    // Turn 2: short text turn (< 32) on decode side directly
    hybrid.prefill_tokens(short_turn2).expect("hybrid turn2");
    reference.prefill_tokens(short_turn2).expect("ref turn2");
    assert_eq!(hybrid.handoff_stats().decode_to_prefill_count, 0);
    assert_eq!(max_abs_diff(hybrid.logits(), reference.logits()), 0.0, "[{label}] turn2 prefill diff");
    tok = argmax(hybrid.logits());
    for step in 0..4 {
        hybrid.forward_token(tok, true).expect("hybrid turn2 decode");
        reference.forward_token(tok, true).expect("ref turn2 decode");
        assert_eq!(max_abs_diff(hybrid.logits(), reference.logits()), 0.0, "[{label}] turn2 decode {step} diff");
        tok = argmax(hybrid.logits());
    }

    // Turn 3: long turn (>= 32) triggers decode->prefill resync (carrying rope_delta!) + prefill + handoff
    hybrid.prefill_tokens(long_turn3).expect("hybrid turn3");
    reference.prefill_tokens(long_turn3).expect("ref turn3");
    assert_eq!(hybrid.handoff_stats().decode_to_prefill_count, 1);
    assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 2);
    assert_eq!(hybrid.handoff_stats().gpu_handoff_count, expect_gpu_handoffs);
    assert_eq!(max_abs_diff(hybrid.logits(), reference.logits()), 0.0, "[{label}] turn3 prefill diff");
    tok = argmax(hybrid.logits());
    for step in 0..8 {
        hybrid.forward_token(tok, true).expect("hybrid turn3 decode");
        reference.forward_token(tok, true).expect("ref turn3 decode");
        assert_eq!(max_abs_diff(hybrid.logits(), reference.logits()), 0.0, "[{label}] turn3 decode {step} diff");
        tok = argmax(hybrid.logits());
    }
    eprintln!("[{label}] PASS (exact 0.0 logit diff across image turn + short turn + resync turn)");
}

#[test]
#[ignore]
fn gemma4_e2b_hybrid_vulkan_multimodal_parity() {
    let model_path = std::env::var("AEGON_GEMMA4_E2B_MODEL")
        .expect("set AEGON_GEMMA4_E2B_MODEL to Gemma 4 E2B model path");
    let model = Arc::new(
        Gemma4VulkanModel::load(WeightSource::open(Path::new(&model_path)).unwrap(), 512).unwrap(),
    );
    let hs = model.cfg.hidden_size;
    let mut row = vec![0.0f32; hs];
    model.weights.lookup_row_f32("embed", 100, &mut row).unwrap();
    let rms = ((row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / hs as f64).sqrt() as f32)
        * (hs as f32).sqrt();
    let img = make_scaled_random_image(6, 4, hs, rms, 0x1111_2222);

    let pre = model.tokenizer.encode("<|turn>user\nDescribe this image:", true);
    let post = model.tokenizer.encode("\nGive three details.<turn|>\n<|turn>model\n", false);
    let turn2 = make_token_chunk(&post, 10, 0);
    let turn3 = make_token_chunk(&post, 40, 2);

    let cfg = HybridConfig {
        keep_prefill: true,
        prefill_min_tokens: 32,
        verbose: true,
        prefill_label: "vk_prefill",
        decode_label: "vk_decode",
    };

    for (gpu, exp_gpu, label) in [
        (true, 3u32, "gemma4-e2b-multimodal-hybrid-gpu"),
        (false, 0u32, "gemma4-e2b-multimodal-hybrid-cpu"),
    ] {
        let p = Gemma4VulkanSession::new(Arc::clone(&model), 512, 0).unwrap();
        let d = Gemma4VulkanSession::new(Arc::clone(&model), 512, 0).unwrap();
        let r = Gemma4VulkanSession::new(Arc::clone(&model), 512, 0).unwrap();
        let mut h = HybridSession::new(Some(p), d, cfg.clone(), None);
        h.set_gpu_handoff(gpu);
        run_multimodal_multiturn_parity(label, h, r, &pre, &img, &post, &turn2, &turn3, exp_gpu);
    }
}

#[test]
#[ignore]
fn qwen35_2b_hybrid_vulkan_multimodal_parity() {
    let model_path = std::env::var("AEGON_QWEN35_2B_MODEL")
        .expect("set AEGON_QWEN35_2B_MODEL to Qwen3.5-2B model path");
    let model = Arc::new(
        Qwen35VulkanModel::load(WeightSource::open(Path::new(&model_path)).unwrap(), 512).unwrap(),
    );
    let hs = model.cfg.hidden_size;
    let mut row = vec![0.0f32; hs];
    model.weights.lookup_row_f32("token_embd.weight", 100, &mut row).unwrap();
    let rms = (row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / hs as f64).sqrt() as f32;
    let img = make_scaled_random_image(6, 4, hs, rms, 0x3333_4444);

    let pre = model.tokenizer.encode("<|im_start|>user\nDescribe this image:", false);
    let post = model.tokenizer.encode("\nGive three details.<|im_end|>\n<|im_start|>assistant\n", false);
    let turn2 = make_token_chunk(&post, 10, 0);
    let turn3 = make_token_chunk(&post, 40, 2);

    let cfg = HybridConfig {
        keep_prefill: true,
        prefill_min_tokens: 32,
        verbose: true,
        prefill_label: "vk_prefill",
        decode_label: "vk_decode",
    };

    for (gpu, exp_gpu, label) in [
        (true, 3u32, "qwen35-2b-multimodal-hybrid-gpu"),
        (false, 0u32, "qwen35-2b-multimodal-hybrid-cpu"),
    ] {
        let p = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
        let d = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
        let r = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
        let mut h = HybridSession::new(Some(p), d, cfg.clone(), None);
        h.set_gpu_handoff(gpu);
        run_multimodal_multiturn_parity(label, h, r, &pre, &img, &post, &turn2, &turn3, exp_gpu);
    }
}
