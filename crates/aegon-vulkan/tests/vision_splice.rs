//! Proof tests for multimodal span prefill (`prefill_spans`) across CPU and Vulkan.
//!
//! All tests that load model weights are `#[ignore]` and read paths from environment variables:
//! - `AEGON_GEMMA4_E2B_MODEL`: path to Gemma 4 E2B `.gguf` or `.aegon`
//! - `AEGON_QWEN35_2B_MODEL`: path to Qwen3.5-2B `.gguf` or `.aegon`
//! - `AEGON_SPLICE_BASELINE_DIR`: directory for bit-identical text-only baseline files
//! - `AEGON_SPLICE_RECORD_BASELINE=1`: write baseline files instead of verifying against them

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use aegon_core::handoff::{HandoffState, KvStateHandoff};
use aegon_core::vision::{ImageEmbeds, PrefillSpan};
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_vulkan::{Gemma4VulkanModel, Gemma4VulkanSession, Qwen35VulkanModel, Qwen35VulkanSession};

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn make_prompt(base: &[u32], len: usize) -> Vec<u32> {
    assert!(!base.is_empty());
    let mut out = Vec::with_capacity(len);
    out.push(base[0]);
    let body = if base.len() > 1 { &base[1..] } else { base };
    for i in 0..len.saturating_sub(1) {
        out.push(body[i % body.len()]);
    }
    out
}

/// Deterministic pseudo-random `ImageEmbeds` scaled to match `target_rms`.
fn make_random_embeds(grid_w: usize, grid_h: usize, dim: usize, target_rms: f32, seed: u64) -> ImageEmbeds {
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
    let cur_rms = (sum_sq / n as f64).sqrt() as f32;
    let scale = if cur_rms > 0.0 { target_rms / cur_rms } else { 1.0 };
    for v in &mut data {
        *v *= scale;
    }
    ImageEmbeds { data, dim, grid_w, grid_h }
}

fn write_u32_f32_record(path: &Path, tokens: &[u32], logit_steps: &[Vec<f32>]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create baseline dir");
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for &t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    bytes.extend_from_slice(&(logit_steps.len() as u32).to_le_bytes());
    for step in logit_steps {
        bytes.extend_from_slice(&(step.len() as u32).to_le_bytes());
        for &v in step {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    fs::write(path, bytes).expect("write baseline file");
}

fn read_u32_f32_record(path: &Path) -> (Vec<u32>, Vec<Vec<f32>>) {
    let data = fs::read(path).expect("read baseline file");
    let mut cur = 0usize;
    let read_u32 = |c: &mut usize| -> u32 {
        let v = u32::from_le_bytes(data[*c..*c + 4].try_into().unwrap());
        *c += 4;
        v
    };
    let n_toks = read_u32(&mut cur) as usize;
    let mut tokens = Vec::with_capacity(n_toks);
    for _ in 0..n_toks {
        tokens.push(read_u32(&mut cur));
    }
    let n_steps = read_u32(&mut cur) as usize;
    let mut steps = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        let len = read_u32(&mut cur) as usize;
        let mut step = Vec::with_capacity(len);
        for _ in 0..len {
            step.push(f32::from_bits(read_u32(&mut cur)));
        }
        steps.push(step);
    }
    assert_eq!(cur, data.len());
    (tokens, steps)
}

fn check_or_record_baseline(name: &str, tokens: &[u32], logit_steps: &[Vec<f32>]) {
    let dir = PathBuf::from(
        std::env::var("AEGON_SPLICE_BASELINE_DIR")
            .unwrap_or_else(|_| "/tmp/aegon-splice-baseline".to_string()),
    );
    let path = dir.join(format!("{name}.bin"));
    if std::env::var("AEGON_SPLICE_RECORD_BASELINE").as_deref() == Ok("1") {
        write_u32_f32_record(&path, tokens, logit_steps);
        eprintln!("[{name}] recorded baseline to {} (tokens={tokens:?})", path.display());
        return;
    }
    let (exp_tokens, exp_steps) = read_u32_f32_record(&path);
    assert_eq!(tokens, exp_tokens.as_slice(), "[{name}] greedy token stream diverged");
    assert_eq!(logit_steps.len(), exp_steps.len(), "[{name}] logit step count mismatch");
    for (s, (got, exp)) in logit_steps.iter().zip(exp_steps.iter()).enumerate() {
        assert_eq!(got.len(), exp.len(), "[{name}] step {s} vocab len mismatch");
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "[{name}] step {s} logit[{i}] bit mismatch: got={g} ({:#010x}) exp={e} ({:#010x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
    eprintln!(
        "[{name}] BIT-IDENTICAL to baseline across {} logit vectors and {} tokens",
        logit_steps.len(),
        tokens.len()
    );
}

#[test]
#[ignore]
fn proof1_text_only_baseline_gemma4_e2b() {
    let model_path = PathBuf::from(
        std::env::var("AEGON_GEMMA4_E2B_MODEL")
            .expect("set AEGON_GEMMA4_E2B_MODEL to Gemma 4 E2B model path"),
    );
    let sample = "<|turn>user\nExplain how deterministic attention and rotary positional embeddings preserve exact token parity across long prompts in a compact transformer decoder. ";

    // CPU
    {
        let w = WeightSource::open(&model_path).expect("open weights");
        let model = Arc::new(Gemma4CpuModel::load(w).expect("load gemma4 cpu"));
        let base = model.tokenizer.encode(sample, true);
        let prompt = make_prompt(&base, 300);
        let mut sess = Gemma4CpuSession::new(Arc::clone(&model), 512, 0);
        sess.prefill_tokens(&prompt).expect("cpu prefill");
        let mut steps = vec![sess.logits.clone()];
        let mut toks = Vec::with_capacity(16);
        for _ in 0..16 {
            let next = argmax(&sess.logits);
            toks.push(next);
            sess.forward_token(next, true).expect("cpu decode");
            steps.push(sess.logits.clone());
        }
        check_or_record_baseline("gemma4_e2b_cpu", &toks, &steps);
    }

    // Vulkan
    {
        let w = WeightSource::open(&model_path).expect("open weights");
        let model = Arc::new(Gemma4VulkanModel::load(w, 512).expect("load gemma4 vk"));
        let base = model.tokenizer.encode(sample, true);
        let prompt = make_prompt(&base, 300);
        let mut sess = Gemma4VulkanSession::new(Arc::clone(&model), 512, 0).expect("vk sess");
        sess.prefill_tokens(&prompt).expect("vk prefill");
        let mut steps = vec![sess.logits.clone()];
        let mut toks = Vec::with_capacity(16);
        for _ in 0..16 {
            let next = argmax(&sess.logits);
            toks.push(next);
            sess.forward_token(next, true).expect("vk decode");
            steps.push(sess.logits.clone());
        }
        check_or_record_baseline("gemma4_e2b_vk", &toks, &steps);
    }
}

#[test]
#[ignore]
fn proof1_text_only_baseline_qwen35_2b() {
    let model_path = PathBuf::from(
        std::env::var("AEGON_QWEN35_2B_MODEL")
            .expect("set AEGON_QWEN35_2B_MODEL to Qwen3.5-2B model path"),
    );
    let sample = "<|im_start|>user\nExplain how gated recurrent layers and full attention cooperate across long prompts while keeping rotary positions deterministic. ";

    // CPU
    {
        let w = WeightSource::open(&model_path).expect("open weights");
        let model = Arc::new(Qwen35CpuModel::load(w).expect("load qwen35 cpu"));
        let base = model.tokenizer.encode(sample, false);
        let prompt = make_prompt(&base, 300);
        let mut sess = Qwen35CpuSession::new(Arc::clone(&model), 512, 0);
        sess.prefill_tokens(&prompt).expect("cpu prefill");
        let mut steps = vec![sess.logits.clone()];
        let mut toks = Vec::with_capacity(16);
        for _ in 0..16 {
            let next = argmax(&sess.logits);
            toks.push(next);
            sess.forward_token(next, true).expect("cpu decode");
            steps.push(sess.logits.clone());
        }
        check_or_record_baseline("qwen35_2b_cpu", &toks, &steps);
    }

    // Vulkan
    {
        let w = WeightSource::open(&model_path).expect("open weights");
        let model = Arc::new(Qwen35VulkanModel::load(w, 512).expect("load qwen35 vk"));
        let base = model.tokenizer.encode(sample, false);
        let prompt = make_prompt(&base, 300);
        let mut sess = Qwen35VulkanSession::new(Arc::clone(&model), 512).expect("vk sess");
        sess.prefill_tokens(&prompt).expect("vk prefill");
        let mut steps = vec![sess.logits.clone()];
        let mut toks = Vec::with_capacity(16);
        for _ in 0..16 {
            let next = argmax(&sess.logits);
            toks.push(next);
            sess.forward_token(next, true).expect("vk decode");
            steps.push(sess.logits.clone());
        }
        check_or_record_baseline("qwen35_2b_vk", &toks, &steps);
    }
}

#[test]
#[ignore]
fn proof2_real_token_embeds_equivalence_gemma4_e2b() {
    let model_path = PathBuf::from(
        std::env::var("AEGON_GEMMA4_E2B_MODEL")
            .expect("set AEGON_GEMMA4_E2B_MODEL to Gemma 4 E2B model path"),
    );
    let w_cpu = WeightSource::open(&model_path).expect("open weights");
    let cpu_model = Arc::new(Gemma4CpuModel::load(w_cpu).expect("load gemma4 cpu"));
    let w_vk = WeightSource::open(&model_path).expect("open weights");
    let vk_model = Arc::new(Gemma4VulkanModel::load(w_vk, 256).expect("load gemma4 vk"));

    let hs = cpu_model.cfg.hidden_size;
    let emb_scale = (hs as f32).sqrt();
    let mut tok0_scaled = vec![0.0f32; hs];
    cpu_model.weights.lookup_row_f32("embed", 0, &mut tok0_scaled).unwrap();
    for v in &mut tok0_scaled {
        *v *= emb_scale;
    }

    // Build 1x1 (tests len <= 2 short fallback) and 3x2 (tests batched prefill) from token id 0
    // so the PLE id-0 lookup matches token id 0 identically.
    let img_1x1 = ImageEmbeds { data: tok0_scaled.clone(), dim: hs, grid_w: 1, grid_h: 1 };
    let mut data_3x2 = Vec::with_capacity(6 * hs);
    for _ in 0..6 {
        data_3x2.extend_from_slice(&tok0_scaled);
    }
    let img_3x2 = ImageEmbeds { data: data_3x2, dim: hs, grid_w: 3, grid_h: 2 };

    let pre = cpu_model.tokenizer.encode("<|turn>user\nDescribe:", true);
    let post = cpu_model.tokenizer.encode(" briefly.", false);

    // 1. Short input (len <= 2): single image row and [token, image] on both CPU and Vulkan
    for (label, spans, tokens) in [
        ("gemma4-1x1-only", vec![PrefillSpan::Image(&img_1x1)], vec![0u32]),
        ("gemma4-tok-plus-1x1", vec![PrefillSpan::Tokens(&pre[..1]), PrefillSpan::Image(&img_1x1)], vec![pre[0], 0u32]),
    ] {
        let mut c_img = Gemma4CpuSession::new(Arc::clone(&cpu_model), 256, 0);
        let mut c_tok = Gemma4CpuSession::new(Arc::clone(&cpu_model), 256, 0);
        c_img.prefill_spans(&spans).unwrap();
        c_tok.prefill_tokens(&tokens).unwrap();
        assert_eq!(max_abs_diff(&c_img.logits, &c_tok.logits), 0.0, "[{label}] CPU mismatch");

        let mut v_img = Gemma4VulkanSession::new(Arc::clone(&vk_model), 256, 0).unwrap();
        let mut v_tok = Gemma4VulkanSession::new(Arc::clone(&vk_model), 256, 0).unwrap();
        v_img.prefill_spans(&spans).unwrap();
        v_tok.prefill_tokens(&tokens).unwrap();
        assert_eq!(max_abs_diff(&v_img.logits, &v_tok.logits), 0.0, "[{label}] Vulkan mismatch");
    }

    // 2. Batched mixed prompt with 3x2 grid of token-0 embeddings
    let mut tok_all = pre.clone();
    tok_all.extend_from_slice(&[0; 6]);
    tok_all.extend_from_slice(&post);
    let spans = [PrefillSpan::Tokens(&pre), PrefillSpan::Image(&img_3x2), PrefillSpan::Tokens(&post)];

    let mut c_img = Gemma4CpuSession::new(Arc::clone(&cpu_model), 256, 0);
    let mut c_tok = Gemma4CpuSession::new(Arc::clone(&cpu_model), 256, 0);
    c_img.prefill_spans(&spans).unwrap();
    c_tok.prefill_tokens(&tok_all).unwrap();
    assert_eq!(max_abs_diff(&c_img.logits, &c_tok.logits), 0.0, "[gemma4-3x2] CPU mismatch");

    let mut v_img = Gemma4VulkanSession::new(Arc::clone(&vk_model), 256, 0).unwrap();
    let mut v_tok = Gemma4VulkanSession::new(Arc::clone(&vk_model), 256, 0).unwrap();
    v_img.prefill_spans(&spans).unwrap();
    v_tok.prefill_tokens(&tok_all).unwrap();
    assert_eq!(max_abs_diff(&v_img.logits, &v_tok.logits), 0.0, "[gemma4-3x2] Vulkan mismatch");

    // 3. Invalid width rejected before mutating state
    let bad = ImageEmbeds { data: vec![0.0; hs - 16], dim: hs - 16, grid_w: 1, grid_h: 1 };
    let prev_pos = v_img.pos;
    let prev_logits = v_img.logits.clone();
    assert!(c_img.prefill_spans(&[PrefillSpan::Image(&bad)]).is_err());
    assert_eq!(c_img.pos, prev_pos);
    assert!(v_img.prefill_spans(&[PrefillSpan::Image(&bad)]).is_err());
    assert_eq!(v_img.pos, prev_pos);
    assert_eq!(v_img.logits, prev_logits);
    eprintln!("[proof2 gemma4] PASS (exact 0.0 diff on 1x1, [tok,1x1], and batched 3x2; bad width rejected)");
}

#[test]
#[ignore]
fn proof2_real_token_embeds_equivalence_qwen35_2b() {
    let model_path = PathBuf::from(
        std::env::var("AEGON_QWEN35_2B_MODEL")
            .expect("set AEGON_QWEN35_2B_MODEL to Qwen3.5-2B model path"),
    );
    let w_cpu = WeightSource::open(&model_path).expect("open weights");
    let cpu_model = Arc::new(Qwen35CpuModel::load(w_cpu).expect("load qwen35 cpu"));
    assert_eq!(cpu_model.cfg.mrope_sections, [11, 11, 10], "expected GGUF mrope_sections [11,11,10]");
    let w_vk = WeightSource::open(&model_path).expect("open weights");
    let vk_model = Arc::new(Qwen35VulkanModel::load(w_vk, 256).expect("load qwen35 vk"));
    assert_eq!(vk_model.cfg.mrope_sections, [11, 11, 10]);

    let hs = cpu_model.cfg.hidden_size;
    let pre = cpu_model.tokenizer.encode("<|im_start|>user\nDescribe:", false);
    let post = cpu_model.tokenizer.encode(" briefly.", false);
    let mid_tok = pre[pre.len() - 1];

    let mut tok_emb = vec![0.0f32; hs];
    cpu_model.weights.lookup_row_f32("token_embd.weight", mid_tok as usize, &mut tok_emb).unwrap();
    let img_1x1 = ImageEmbeds { data: tok_emb.clone(), dim: hs, grid_w: 1, grid_h: 1 };

    // 1. Short input (len <= 2) + batched mixed prompt with 1x1 image (same positions as text!)
    let mut tok_all = pre.clone();
    tok_all.push(mid_tok);
    tok_all.extend_from_slice(&post);
    for (label, spans, tokens) in [
        ("qwen35-1x1-only", vec![PrefillSpan::Image(&img_1x1)], vec![mid_tok]),
        ("qwen35-tok-plus-1x1", vec![PrefillSpan::Tokens(&pre[..1]), PrefillSpan::Image(&img_1x1)], vec![pre[0], mid_tok]),
        ("qwen35-batched-1x1", vec![PrefillSpan::Tokens(&pre), PrefillSpan::Image(&img_1x1), PrefillSpan::Tokens(&post)], tok_all),
    ] {
        let mut c_img = Qwen35CpuSession::new(Arc::clone(&cpu_model), 256, 0);
        let mut c_tok = Qwen35CpuSession::new(Arc::clone(&cpu_model), 256, 0);
        c_img.prefill_spans(&spans).unwrap();
        c_tok.prefill_tokens(&tokens).unwrap();
        assert_eq!(c_img.rope_delta, 0);
        assert_eq!(max_abs_diff(&c_img.logits, &c_tok.logits), 0.0, "[{label}] CPU mismatch");

        let mut v_img = Qwen35VulkanSession::new(Arc::clone(&vk_model), 256).unwrap();
        let mut v_tok = Qwen35VulkanSession::new(Arc::clone(&vk_model), 256).unwrap();
        v_img.prefill_spans(&spans).unwrap();
        v_tok.prefill_tokens(&tokens).unwrap();
        assert_eq!(v_img.rope_delta, 0);
        assert_eq!(max_abs_diff(&v_img.logits, &v_tok.logits), 0.0, "[{label}] Vulkan mismatch");
    }

    // 2. Short 2x1 image (len == 2, non-uniform M-RoPE [p,p,p], [p,p,p+1]) CPU vs Vulkan
    let mut data_2x1 = Vec::with_capacity(2 * hs);
    let mut row2 = vec![0.0f32; hs];
    cpu_model.weights.lookup_row_f32("token_embd.weight", pre[0] as usize, &mut row2).unwrap();
    data_2x1.extend_from_slice(&tok_emb);
    data_2x1.extend_from_slice(&row2);
    let img_2x1 = ImageEmbeds { data: data_2x1, dim: hs, grid_w: 2, grid_h: 1 };
    {
        let mut c_s = Qwen35CpuSession::new(Arc::clone(&cpu_model), 256, 0);
        let mut v_s = Qwen35VulkanSession::new(Arc::clone(&vk_model), 256).unwrap();
        c_s.prefill_spans(&[PrefillSpan::Image(&img_2x1)]).unwrap();
        v_s.prefill_spans(&[PrefillSpan::Image(&img_2x1)]).unwrap();
        assert_eq!(c_s.rope_delta, 0); // 2 slots, max(2,1) = 2 -> delta 0
        assert_eq!(v_s.rope_delta, 0);
        let cos = cosine_sim(&c_s.logits, &v_s.logits);
        assert_eq!(argmax(&c_s.logits), argmax(&v_s.logits), "[qwen35-2x1] top token mismatch");
        assert!(cos > 0.999, "[qwen35-2x1] cosine_sim {cos} <= 0.999");
    }

    // 3. Larger 3x2 grid of real token embeddings: CPU vs Vulkan + verify rope_delta = -3 + speculative verify
    let mut data_3x2 = Vec::with_capacity(6 * hs);
    for k in 0..6 {
        let mut r = vec![0.0f32; hs];
        let tid = pre[k % pre.len()] as usize;
        cpu_model.weights.lookup_row_f32("token_embd.weight", tid, &mut r).unwrap();
        data_3x2.extend_from_slice(&r);
    }
    let img_3x2 = ImageEmbeds { data: data_3x2, dim: hs, grid_w: 3, grid_h: 2 };
    let spans_3x2 = [PrefillSpan::Tokens(&pre), PrefillSpan::Image(&img_3x2), PrefillSpan::Tokens(&post)];
    let mut c_s = Qwen35CpuSession::new(Arc::clone(&cpu_model), 256, 0);
    let mut v_s = Qwen35VulkanSession::new(Arc::clone(&vk_model), 256).unwrap();
    c_s.prefill_spans(&spans_3x2).unwrap();
    v_s.prefill_spans(&spans_3x2).unwrap();
    assert_eq!(c_s.rope_delta, -3);
    assert_eq!(v_s.rope_delta, -3);
    let cos = cosine_sim(&c_s.logits, &v_s.logits);
    assert_eq!(argmax(&c_s.logits), argmax(&v_s.logits), "[qwen35-3x2] top token mismatch");
    assert!(cos > 0.999, "[qwen35-3x2] cosine_sim {cos} <= 0.999");

    // Verify forward_verify_batch + commit_verify with rope_delta = -3 matches single-step forward_token
    let mut v_ref = Qwen35VulkanSession::new(Arc::clone(&vk_model), 256).unwrap();
    v_ref.prefill_spans(&spans_3x2).unwrap();
    let draft = [argmax(&v_s.logits), post[0], post[1]];
    let mut v_logits = Vec::new();
    v_s.forward_verify_batch(&draft, &mut v_logits).unwrap();
    v_s.commit_verify(3, 2).unwrap();
    assert_eq!(v_s.rope_delta, -3);
    for (idx, &tok) in draft[..2].iter().enumerate() {
        v_ref.forward_token(tok, true).unwrap();
        let c = cosine_sim(&v_logits[idx], &v_ref.logits);
        assert_eq!(argmax(&v_logits[idx]), argmax(&v_ref.logits), "verify step {idx} argmax mismatch");
        assert!(c > 0.9995, "verify step {idx} cosine_sim {c}");
    }
    let next_tok = argmax(&v_ref.logits);
    v_s.forward_token(next_tok, true).unwrap();
    v_ref.forward_token(next_tok, true).unwrap();
    assert_eq!(argmax(&v_s.logits), argmax(&v_ref.logits), "post-commit_verify argmax mismatch");
    assert!(cosine_sim(&v_s.logits, &v_ref.logits) > 0.9995);

    // Invalid width rejected without mutating pos/rope_delta; reset clears rope_delta
    let bad = ImageEmbeds { data: vec![0.0; hs - 16], dim: hs - 16, grid_w: 1, grid_h: 1 };
    let prev_pos = v_s.pos;
    assert!(v_s.prefill_spans(&[PrefillSpan::Image(&bad)]).is_err());
    assert_eq!(v_s.pos, prev_pos);
    assert_eq!(v_s.rope_delta, -3);
    v_s.reset();
    assert_eq!(v_s.pos, 0);
    assert_eq!(v_s.rope_delta, 0);
    eprintln!("[proof2 qwen35] PASS (1x1 exact 0.0 diff; 2x1 & 3x2 cos={cos:.6}; verify+commit_verify with rope_delta=-3 ok)");
}

#[test]
#[ignore]
fn proof3_mixed_6x4_cpu_vulkan_parity_both_families() {
    let g_path = PathBuf::from(
        std::env::var("AEGON_GEMMA4_E2B_MODEL")
            .expect("set AEGON_GEMMA4_E2B_MODEL to Gemma 4 E2B model path"),
    );
    let q_path = PathBuf::from(
        std::env::var("AEGON_QWEN35_2B_MODEL")
            .expect("set AEGON_QWEN35_2B_MODEL to Qwen3.5-2B model path"),
    );

    // --- Gemma 4 E2B ---
    {
        let cpu_m = Arc::new(Gemma4CpuModel::load(WeightSource::open(Path::new(&g_path)).unwrap()).unwrap());
        let vk_m = Arc::new(Gemma4VulkanModel::load(WeightSource::open(Path::new(&g_path)).unwrap(), 512).unwrap());
        let hs = cpu_m.cfg.hidden_size;
        let mut sample_row = vec![0.0f32; hs];
        cpu_m.weights.lookup_row_f32("embed", 100, &mut sample_row).unwrap();
        let rms = ((sample_row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / hs as f64).sqrt() as f32)
            * (hs as f32).sqrt();
        let img = make_random_embeds(6, 4, hs, rms, 0x1234_5678);

        let pre = cpu_m.tokenizer.encode("<|turn>user\nAnalyze this image carefully:", true);
        let post = cpu_m.tokenizer.encode("\nWhat are the key details?<turn|>\n<|turn>model\n", false);
        let followup = cpu_m.tokenizer.encode("<turn|>\n<|turn>user\nSummarize in one sentence.<turn|>\n<|turn>model\n", false);

        let mut c = Gemma4CpuSession::new(Arc::clone(&cpu_m), 512, 0);
        let mut v = Gemma4VulkanSession::new(Arc::clone(&vk_m), 512, 0).unwrap();
        let spans = [PrefillSpan::Tokens(&pre), PrefillSpan::Image(&img), PrefillSpan::Tokens(&post)];
        c.prefill_spans(&spans).unwrap();
        v.prefill_spans(&spans).unwrap();

        let cos0 = cosine_sim(&c.logits, &v.logits);
        let top0_c = argmax(&c.logits);
        let top0_v = argmax(&v.logits);
        assert_eq!(top0_c, top0_v, "[gemma4 6x4] prefill top token mismatch: cpu={top0_c} vk={top0_v}");
        assert!(cos0 > 0.999, "[gemma4 6x4] prefill cos={cos0:.6} <= 0.999");

        let mut min_cos = cos0;
        let mut tok = top0_c;
        for step in 0..8 {
            c.forward_token(tok, true).unwrap();
            v.forward_token(tok, true).unwrap();
            let cs = cosine_sim(&c.logits, &v.logits);
            min_cos = min_cos.min(cs);
            let tc = argmax(&c.logits);
            let tv = argmax(&v.logits);
            assert_eq!(tc, tv, "[gemma4 6x4] decode step {step} top mismatch: cpu={tc} vk={tv} cos={cs:.6}");
            assert!(cs > 0.999, "[gemma4 6x4] decode step {step} cos={cs:.6} <= 0.999");
            tok = tc;
        }

        // Follow-up turn
        c.prefill_tokens(&followup).unwrap();
        v.prefill_tokens(&followup).unwrap();
        let cos_f = cosine_sim(&c.logits, &v.logits);
        min_cos = min_cos.min(cos_f);
        assert_eq!(argmax(&c.logits), argmax(&v.logits), "[gemma4 6x4] followup prefill top mismatch");
        assert!(cos_f > 0.999, "[gemma4 6x4] followup prefill cos={cos_f:.6} <= 0.999");
        let mut ftok = argmax(&c.logits);
        for step in 0..4 {
            c.forward_token(ftok, true).unwrap();
            v.forward_token(ftok, true).unwrap();
            let cs = cosine_sim(&c.logits, &v.logits);
            min_cos = min_cos.min(cs);
            assert_eq!(argmax(&c.logits), argmax(&v.logits), "[gemma4 6x4] followup decode {step} top mismatch");
            assert!(cs > 0.999, "[gemma4 6x4] followup decode {step} cos={cs:.6} <= 0.999");
            ftok = argmax(&c.logits);
        }
        eprintln!("[proof3 gemma4 6x4] PASS: min_cos={min_cos:.6} (prefill={cos0:.6}, followup={cos_f:.6})");
    }

    // --- Qwen3.5-2B ---
    {
        let cpu_m = Arc::new(Qwen35CpuModel::load(WeightSource::open(&q_path).unwrap()).unwrap());
        let vk_m = Arc::new(Qwen35VulkanModel::load(WeightSource::open(&q_path).unwrap(), 512).unwrap());
        let hs = cpu_m.cfg.hidden_size;
        let mut sample_row = vec![0.0f32; hs];
        cpu_m.weights.lookup_row_f32("token_embd.weight", 100, &mut sample_row).unwrap();
        let rms = (sample_row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / hs as f64).sqrt() as f32;
        let img = make_random_embeds(6, 4, hs, rms, 0x8765_4321);

        let pre = cpu_m.tokenizer.encode("<|im_start|>user\nAnalyze this image carefully:", false);
        let post = cpu_m.tokenizer.encode("\nWhat are the key details?<|im_end|>\n<|im_start|>assistant\n", false);
        let followup = cpu_m.tokenizer.encode("<|im_end|>\n<|im_start|>user\nSummarize in one sentence.<|im_end|>\n<|im_start|>assistant\n", false);

        let mut c = Qwen35CpuSession::new(Arc::clone(&cpu_m), 512, 0);
        let mut v = Qwen35VulkanSession::new(Arc::clone(&vk_m), 512).unwrap();
        let spans = [PrefillSpan::Tokens(&pre), PrefillSpan::Image(&img), PrefillSpan::Tokens(&post)];
        c.prefill_spans(&spans).unwrap();
        v.prefill_spans(&spans).unwrap();
        // 6x4 = 24 KV slots, M-RoPE advances by max(6, 4) = 6 -> rope_delta = -18
        assert_eq!(c.rope_delta, -18);
        assert_eq!(v.rope_delta, -18);

        let cos0 = cosine_sim(&c.logits, &v.logits);
        let top0_c = argmax(&c.logits);
        let top0_v = argmax(&v.logits);
        assert_eq!(top0_c, top0_v, "[qwen35 6x4] prefill top token mismatch: cpu={top0_c} vk={top0_v}");
        assert!(cos0 > 0.999, "[qwen35 6x4] prefill cos={cos0:.6} <= 0.999");

        let mut min_cos = cos0;
        let mut cos_after8 = cos0;
        let mut tok = top0_c;
        for step in 0..8 {
            c.forward_token(tok, true).unwrap();
            v.forward_token(tok, true).unwrap();
            let cs = cosine_sim(&c.logits, &v.logits);
            min_cos = min_cos.min(cs);
            cos_after8 = cs;
            let tc = argmax(&c.logits);
            let tv = argmax(&v.logits);
            assert_eq!(tc, tv, "[qwen35 6x4] decode step {step} top mismatch: cpu={tc} vk={tv} cos={cs:.6}");
            assert!(cs > 0.995, "[qwen35 6x4] decode step {step} cos={cs:.6} <= 0.995");
            tok = tc;
        }
        assert!(cos_after8 > 0.999, "[qwen35 6x4] after 8 greedy tokens cos={cos_after8:.6} <= 0.999");

        // Handoff round-trip preserves rope_delta on CPU and Vulkan
        let mut hs_buf = HandoffState::default();
        v.export_state(&mut hs_buf).unwrap();
        assert_eq!(hs_buf.rope_delta, -18);
        let mut v_rt = Qwen35VulkanSession::new(Arc::clone(&vk_m), 512).unwrap();
        v_rt.import_state(&hs_buf).unwrap();
        assert_eq!(v_rt.rope_delta, -18);

        // Follow-up turn on both original CPU, original Vulkan, and handoff-imported Vulkan
        c.prefill_tokens(&followup).unwrap();
        v.prefill_tokens(&followup).unwrap();
        v_rt.prefill_tokens(&followup).unwrap();
        assert_eq!(c.rope_delta, -18);
        assert_eq!(v.rope_delta, -18);
        assert_eq!(v_rt.rope_delta, -18);
        let cos_f = cosine_sim(&c.logits, &v.logits);
        min_cos = min_cos.min(cos_f);
        assert_eq!(argmax(&c.logits), argmax(&v.logits), "[qwen35 6x4] followup prefill top mismatch");
        assert!(cos_f > 0.999, "[qwen35 6x4] followup prefill cos={cos_f:.6} <= 0.999");
        assert_eq!(max_abs_diff(&v.logits, &v_rt.logits), 0.0, "[qwen35 6x4] handoff roundtrip followup diff");

        let mut cos_f_end = cos_f;
        let mut ftok = argmax(&c.logits);
        for step in 0..4 {
            c.forward_token(ftok, true).unwrap();
            v.forward_token(ftok, true).unwrap();
            v_rt.forward_token(ftok, true).unwrap();
            let cs = cosine_sim(&c.logits, &v.logits);
            min_cos = min_cos.min(cs);
            cos_f_end = cs;
            assert_eq!(argmax(&c.logits), argmax(&v.logits), "[qwen35 6x4] followup decode {step} top mismatch");
            assert!(cs > 0.995, "[qwen35 6x4] followup decode {step} cos={cs:.6} <= 0.995");
            assert_eq!(max_abs_diff(&v.logits, &v_rt.logits), 0.0);
            ftok = argmax(&c.logits);
        }
        assert!(cos_f_end > 0.999, "[qwen35 6x4] followup end cos={cos_f_end:.6} <= 0.999");
        eprintln!("[proof3 qwen35 6x4] PASS: prefill={cos0:.6} after8={cos_after8:.6} followup={cos_f:.6} followup_end={cos_f_end:.6} min_step={min_cos:.6} (rope_delta=-18 preserved)");
    }
}
