//! Synthetic (no-model-files) and real-model GPU vs CPU tests for `Qwen35MtpVulkanDrafter`.
//!
//! Covers:
//! 1. Synthetic small drafter + own Q8_G32 KV cache: `kv_len` = 0, 1, 63, 64, 65, 256, 600,
//!    `k` = 1..=8, `Q8G32` and `Q4G32`, batched `commit` inside `draft()`, `rollback`,
//!    Turn 2 + `reset()`, image position offsets (`rope_offset`), and shortlist + extra gathered set.
//! 2. Target `lm_head` + embed fetch across Q4_G32, Q3_G32, Q2_G32, Q2_G64, multi-chunk slabs,
//!    Hadamard rotation (`had_log2 = 6`), and gathered `extra_head` across chunk boundaries.
//! 3. Real Qwen3.5-2B (`Q4_K_M.gguf` and `q3_m.aegon`) and Qwen3.5-4B (`Q4_K_M.gguf`):
//!    3 prompts (>= 60 positions) comparing CPU vs GPU across Q4/Q8 weights, 32K/64K shortlist,
//!    and extra gathered set on/off, plus Turn 2 and reset parity.

use std::path::Path;
use std::sync::Arc;

use aegon_core::mtp::{MtpDrafter, MtpQuantFormat};
use aegon_core::mtp_weights::{SafetensorDtype, SafetensorsFile, encode_safetensors};
use aegon_core::quant::{
    dequantize_row_q2_g32, dequantize_row_q2_g64, dequantize_row_q3_g32_bytes,
    dequantize_row_q4_g32, f16_to_f32, fwht_inplace, q2_g32_scales_offset, q2_g32_total_bytes,
    q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes, quantize_matrix_q2_g32,
    quantize_matrix_q2_g64, quantize_matrix_q3_g32, quantize_row_q4_g32,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::mtp_qwen35::{FastQwen35MtpDrafter, Qwen35MtpConfig, Qwen35MtpDrafter};
use aegon_cpu::test_ref::{RefKeyBuilder, Sha256, get_or_compute};
use aegon_vulkan::mtp_qwen35_vk::{
    Qwen35MtpGpuConfig, Qwen35MtpVulkanDrafter, Qwen35TargetHeadGpu,
};
use aegon_vulkan::ops::SlabBuilder;
use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};
use aegon_vulkan::vk::{MatKind, MatSlice, MixedLmHeadChunk, VkContext};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn q8_roundtrip_matrix(vals: &mut [f32], rows: usize, cols: usize) {
    let n_groups = cols / 32;
    let mut qs = vec![0u8; cols];
    let mut sc = vec![0u8; n_groups * 2];
    for r in 0..rows {
        let row = &mut vals[r * cols..(r + 1) * cols];
        aegon_core::mtp_weights::quantize_row_q8_g32(row, &mut qs, &mut sc);
        for g in 0..n_groups {
            let s = f16_to_f32(u16::from_le_bytes([sc[g * 2], sc[g * 2 + 1]]));
            for j in 0..32 {
                row[g * 32 + j] = (qs[g * 32 + j] as i8) as f32 * s;
            }
        }
    }
}

fn push_f32_tensor(
    rng: &mut Rng,
    out: &mut Vec<(String, SafetensorDtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    scale: f32,
    bias: f32,
    q8_exact: bool,
) {
    let n: usize = shape.iter().product();
    let mut vals: Vec<f32> = (0..n).map(|_| rng.f32(scale) + bias).collect();
    if q8_exact && shape.len() == 2 && shape[1] % 32 == 0 {
        q8_roundtrip_matrix(&mut vals, shape[0], shape[1]);
    }
    out.push((name, SafetensorDtype::F32, shape, f32_to_le_bytes(&vals)));
}

fn build_synthetic_qwen_safetensors(
    cfg: &Qwen35MtpConfig,
    seed: u64,
    q8_exact: bool,
) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim;
    let q_dim = cfg.num_attention_heads * hd;
    let kv_dim = cfg.num_key_value_heads * hd;

    let mut owned: Vec<(String, SafetensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    // Norms are zero-centered in Qwen3.5 safetensors (runtime adds +1.0).
    push_f32_tensor(&mut rng, &mut owned, "mtp.pre_fc_norm_embedding.weight".into(), vec![h], 0.08, 0.0, false);
    push_f32_tensor(&mut rng, &mut owned, "mtp.pre_fc_norm_hidden.weight".into(), vec![h], 0.08, 0.0, false);
    push_f32_tensor(&mut rng, &mut owned, "mtp.fc.weight".into(), vec![h, 2 * h], 0.05, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.input_layernorm.weight".into(), vec![h], 0.08, 0.0, false);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.self_attn.q_proj.weight".into(), vec![q_dim * 2, h], 0.05, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, h], 0.05, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, h], 0.05, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.self_attn.o_proj.weight".into(), vec![h, q_dim], 0.05, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.self_attn.q_norm.weight".into(), vec![hd], 0.08, 0.0, false);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.self_attn.k_norm.weight".into(), vec![hd], 0.08, 0.0, false);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.post_attention_layernorm.weight".into(), vec![h], 0.08, 0.0, false);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.mlp.gate_proj.weight".into(), vec![inter, h], 0.05, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.mlp.up_proj.weight".into(), vec![inter, h], 0.05, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned, "mtp.layers.0.mlp.down_proj.weight".into(), vec![h, inter], 0.05, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned, "mtp.norm.weight".into(), vec![h], 0.08, 0.0, false);

    let refs: Vec<(&str, SafetensorDtype, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
        .collect();
    encode_safetensors(&refs)
}

fn rel_l2(a: &[f32], b: &[f32]) -> (f64, f32) {
    let (mut num, mut den, mut max_abs) = (0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        max_abs = max_abs.max(d);
        num += (d as f64) * (d as f64);
        den += (y as f64) * (y as f64);
    }
    ((num / den.max(1e-12)).sqrt(), max_abs)
}

#[test]
fn synthetic_gpu_matches_cpu_kv_lens_k1_to_8_commit_turn2_reset_and_rope_offset() {
    let vk = Arc::new(VkContext::new().expect("Vulkan context required"));

    let h = 256usize;
    let inter = 512usize;
    let vocab = 1024usize;
    let cfg = Qwen35MtpConfig {
        vocab_size: vocab,
        hidden_size: h,
        intermediate_size: inter,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 128,
        rotary_dim: 32,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
    };

    let st_bytes = build_synthetic_qwen_safetensors(&cfg, 0xA360_BEEF, true);
    let mut st_ref = SafetensorsFile::from_bytes(st_bytes.clone()).unwrap();
    let max_ctx = 800usize;
    let mut f32_ref = Qwen35MtpDrafter::from_parts(cfg.clone(), &mut st_ref, max_ctx, 2).unwrap();
    let st = SafetensorsFile::from_bytes(st_bytes).unwrap();

    // Build structured embedding/lm_head table with clear top-1 margins to avoid random noise ties.
    let mut rng = Rng::new(0x1234_5678);
    let mut flat_emb = vec![0.0f32; vocab * h];
    for tok in 0..vocab {
        let is_anchor = tok % 37 == 0;
        let gain = if is_anchor { 0.35 } else { 0.12 };
        for d in 0..h {
            flat_emb[tok * h + d] = rng.f32(gain);
        }
        if is_anchor {
            let group = tok / 37;
            let a0 = (group * 7) % h;
            let a1 = (group * 7 + 1) % h;
            let a2 = (group * 7 + 2) % h;
            flat_emb[tok * h + a0] += 3.5;
            flat_emb[tok * h + a1] -= 2.5;
            flat_emb[tok * h + a2] += 1.8;
        }
    }

    let make_gpu = |quant_fmt: MtpQuantFormat, shortlist_n: usize, use_extra: bool| {
        let mut sb = SlabBuilder::new();
        sb.push_f32_slice(&flat_emb);
        let emb_buf = sb.upload(&vk).unwrap();
        Qwen35MtpVulkanDrafter::from_parts(
            Arc::clone(&vk),
            cfg.clone(),
            &st,
            Qwen35TargetHeadGpu::OwnedF32 {
                buf: emb_buf,
                vocab: vocab as u32,
                cols: h as u32,
            },
            Qwen35MtpGpuConfig {
                quant_fmt,
                shortlist_n,
                use_extra_shortlist: use_extra,
            },
            max_ctx,
            2,
        )
        .unwrap()
    };

    let embed_fn = |tok: u32, out: &mut [f32]| -> Result<(), String> {
        let off = (tok as usize) * h;
        out.copy_from_slice(&flat_emb[off..off + h]);
        Ok(())
    };
    let lm_argmax_and_prob = |hid: &[f32], prefix_n: usize, extra: &[u32]| -> (u32, f32) {
        let mut best_t = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        let mut scores = Vec::with_capacity(prefix_n + extra.len());
        for t in 0..prefix_n {
            let row = &flat_emb[t * h..(t + 1) * h];
            let dot: f32 = hid.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
            scores.push((t as u32, dot));
            if dot > best_v {
                best_v = dot;
                best_t = t as u32;
            }
        }
        for &tok in extra {
            let t = tok as usize;
            if t >= prefix_n && t < vocab {
                let row = &flat_emb[t * h..(t + 1) * h];
                let dot: f32 = hid.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
                scores.push((tok, dot));
                if dot > best_v || (dot == best_v && tok < best_t) {
                    best_v = dot;
                    best_t = tok;
                }
            }
        }
        let mut sum_exp = 0.0f32;
        for &(_, v) in &scores {
            let d = v - best_v;
            if d > -20.0 {
                sum_exp += d.exp();
            }
        }
        (best_t, if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 })
    };

    // Synthetic prompt sequence of 601 tokens + hidden states (covers kv_len 0..600).
    let mut p_rng = Rng::new(0x9876_5432);
    let seq_toks: Vec<u32> = (0..610).map(|i| ((i * 29 + 7) % vocab) as u32).collect();
    let seq_hids: Vec<f32> = (0..610 * h).map(|_| p_rng.f32(0.5)).collect();

    // --- 1. Q8 GPU vs F32 CPU reference across kv_len = [0, 1, 63, 64, 65, 256, 600] & k = 1..=8 ---
    let mut gpu_q8 = make_gpu(MtpQuantFormat::Q8G32, vocab, false);

    for &kv_len in &[0usize, 1, 63, 64, 65, 256, 600] {
        f32_ref.reset();
        gpu_q8.reset();

        if kv_len > 0 {
            // Batched prompt fill on GPU (exercises >64 staging chunking at kv_len=65, 256, 600!).
            gpu_q8
                .prefill_prompt(
                    &seq_toks[..kv_len + 1],
                    &seq_hids[..(kv_len + 1) * h],
                    kv_len,
                )
                .unwrap();
            assert_eq!(gpu_q8.kv_len(), kv_len);
            assert_eq!(gpu_q8.rope_offset(), 1);
            for i in 0..kv_len {
                f32_ref
                    .prefill_step(
                        seq_toks[i + 1],
                        &seq_hids[i * h..(i + 1) * h],
                        embed_fn,
                    )
                    .unwrap();
            }
        }

        let last_tok = seq_toks[kv_len + 2];
        let last_hid = &seq_hids[(kv_len + 1) * h..(kv_len + 2) * h];
        let ks: &[usize] = if kv_len == 64 || kv_len == 256 || kv_len == 600 {
            &[1, 2, 3, 4, 5, 6, 7, 8]
        } else {
            &[1, 3, 5, 8]
        };

        for &k in ks {
            f32_ref.rollback(kv_len);
            gpu_q8.rollback(kv_len);

            let mut ref_ids = Vec::new();
            let mut ref_probs = Vec::new();
            let mut cur_h = last_hid.to_vec();
            let mut nxt_h = vec![0.0f32; h];
            let mut tok = last_tok;
            let mut emb_tmp = vec![0.0f32; h];
            for step in 0..k {
                embed_fn(tok, &mut emb_tmp).unwrap();
                f32_ref
                    .step_embed(&emb_tmp, &cur_h, 1 + kv_len + step, &mut nxt_h)
                    .unwrap();
                let (pred, prob) = lm_argmax_and_prob(&nxt_h, vocab, &[]);
                ref_ids.push(pred);
                ref_probs.push(prob);
                tok = pred;
                if step + 1 < k {
                    std::mem::swap(&mut cur_h, &mut nxt_h);
                }
            }

            let mut gpu_ids = Vec::new();
            let mut gpu_probs = Vec::new();
            let mut gpu_last_h = vec![0.0f32; h];
            gpu_q8
                .draft_with_hidden(
                    last_tok,
                    last_hid,
                    k,
                    &mut gpu_ids,
                    &mut gpu_probs,
                    Some(&mut gpu_last_h),
                )
                .unwrap();

            // Draft commits step 0 and discards speculative steps 1..k.
            assert_eq!(gpu_q8.kv_len(), kv_len + 1);

            let (rl2, max_abs) = rel_l2(&gpu_last_h, &nxt_h);
            assert_eq!(
                gpu_ids, ref_ids,
                "[Q8 kv_len={kv_len} k={k}] token IDs mismatch: gpu={gpu_ids:?} ref={ref_ids:?} (rel_l2={rl2:.4e})"
            );
            for s in 0..k {
                let p_diff = (gpu_probs[s] - ref_probs[s]).abs();
                assert!(
                    p_diff < 5e-3,
                    "[Q8 kv_len={kv_len} k={k} step={s}] prob mismatch: gpu={} ref={} diff={p_diff}",
                    gpu_probs[s],
                    ref_probs[s]
                );
            }
            if k == 1 {
                // Q8_G32 KV quantization introduces ~1e-3 relative error on attention V, very tight.
                assert!(
                    rl2 < 5e-3 && max_abs < 3e-2,
                    "[Q8 kv_len={kv_len} k=1] hidden mismatch vs F32 ref: rel_l2={rl2:.4e} max_abs={max_abs:.4e}"
                );
            }
        }
        eprintln!("[synthetic Q8] kv_len={kv_len}: PASS across k=1..=8");
    }

    // --- 2. Batched commit inside draft(), rollback, Turn 2, and reset() (both Q8 and Q4!) ---
    for &fmt in &[MtpQuantFormat::Q8G32, MtpQuantFormat::Q4G32] {
        let mut d_live = make_gpu(fmt, vocab, false);
        let mut d_fresh = make_gpu(fmt, vocab, false);

        // Turn 1 prefill (10 tokens -> 9 KV slots)
        d_live
            .prefill_prompt(&seq_toks[..10], &seq_hids[..10 * h], usize::MAX)
            .unwrap();
        assert_eq!(d_live.kv_len(), 9);

        // Round 1: draft k=4 -> keeps slot 9 (kv_len=10), then commit 3 accepted -> queued!
        let (mut g1, mut p1) = (Vec::new(), Vec::new());
        d_live
            .draft(seq_toks[10], &seq_hids[9 * h..10 * h], 4, &mut g1, &mut p1)
            .unwrap();
        assert_eq!(d_live.kv_len(), 10);
        assert_eq!(d_live.gpu_kv_len(), 10);

        d_live
            .commit(&seq_toks[11..14], &seq_hids[10 * h..13 * h])
            .unwrap();
        // Commit must be queued (0 GPU submits yet!)
        assert_eq!(d_live.kv_len(), 13);
        assert_eq!(d_live.gpu_kv_len(), 10);

        // Roll back 1 slot inside pending queue, then re-commit it
        d_live.rollback(12);
        assert_eq!(d_live.kv_len(), 12);
        assert_eq!(d_live.gpu_kv_len(), 10);
        d_live
            .commit(&seq_toks[13..14], &seq_hids[12 * h..13 * h])
            .unwrap();
        assert_eq!(d_live.kv_len(), 13);

        // Round 2: draft k=3 batches those 3 pending commits + step 0 into ONE submit -> gpu_kv_len == 14
        let (mut g2, mut p2) = (Vec::new(), Vec::new());
        d_live
            .draft(seq_toks[14], &seq_hids[13 * h..14 * h], 3, &mut g2, &mut p2)
            .unwrap();
        assert_eq!(d_live.kv_len(), 14);
        assert_eq!(d_live.gpu_kv_len(), 14);

        // Turn 2 contiguous commit (8 new prompt tokens) -> queued, flushed on next draft!
        d_live
            .commit(&seq_toks[15..23], &seq_hids[14 * h..22 * h])
            .unwrap();
        assert_eq!(d_live.kv_len(), 22);
        assert_eq!(d_live.gpu_kv_len(), 14);
        let (mut g3, mut p3) = (Vec::new(), Vec::new());
        d_live
            .draft(seq_toks[23], &seq_hids[22 * h..23 * h], 3, &mut g3, &mut p3)
            .unwrap();
        assert_eq!(d_live.kv_len(), 23);
        assert_eq!(d_live.gpu_kv_len(), 23);

        // Compare bit-identical KV state & next draft against fresh drafter fed 0..24 at once!
        d_fresh
            .prefill_prompt(&seq_toks[..24], &seq_hids[..24 * h], usize::MAX)
            .unwrap();
        assert_eq!(d_fresh.kv_len(), 23);
        assert!(
            d_live.state_equals(&mut d_fresh).unwrap(),
            "[{fmt:?}] mixed-round + Turn 2 GPU KV state != fresh drafter"
        );
        let (mut g_live_next, mut p_live_next) = (Vec::new(), Vec::new());
        let (mut g_fresh_next, mut p_fresh_next) = (Vec::new(), Vec::new());
        d_live
            .draft(seq_toks[24], &seq_hids[23 * h..24 * h], 5, &mut g_live_next, &mut p_live_next)
            .unwrap();
        d_fresh
            .draft(seq_toks[24], &seq_hids[23 * h..24 * h], 5, &mut g_fresh_next, &mut p_fresh_next)
            .unwrap();
        assert_eq!(g_live_next, g_fresh_next, "[{fmt:?}] next draft ids differ after Turn 2");

        // Test reset(): after reset(), re-running Turn 1 must be bit-identical to original Turn 1!
        d_live.reset();
        assert_eq!(d_live.kv_len(), 0);
        assert_eq!(d_live.rope_offset(), 1);
        d_live
            .prefill_prompt(&seq_toks[..10], &seq_hids[..10 * h], usize::MAX)
            .unwrap();
        let (mut g1_after_reset, mut p1_after_reset) = (Vec::new(), Vec::new());
        d_live
            .draft(
                seq_toks[10],
                &seq_hids[9 * h..10 * h],
                4,
                &mut g1_after_reset,
                &mut p1_after_reset,
            )
            .unwrap();
        assert_eq!(g1, g1_after_reset, "[{fmt:?}] post-reset draft mismatch");
        assert_eq!(p1, p1_after_reset, "[{fmt:?}] post-reset prob mismatch");
        eprintln!("[synthetic {fmt:?}] batched commit + rollback + Turn 2 + reset: PASS");
    }

    // --- 3. Image position offsets (rope_offset > 1) ---
    {
        let mut gpu_img = make_gpu(MtpQuantFormat::Q8G32, vocab, false);
        let first_pos = 120usize; // e.g., 120 image tokens preceded a 6-token text tail
        gpu_img
            .prefill_prompt_window(
                &seq_toks[..20],
                first_pos,
                &seq_toks[14..20],
                &seq_hids[14 * h..20 * h],
                true,
            )
            .unwrap();
        assert_eq!(gpu_img.kv_len(), 5);
        assert_eq!(gpu_img.rope_offset(), 121);

        f32_ref.reset();
        let mut emb_tmp = vec![0.0f32; h];
        let mut out_tmp = vec![0.0f32; h];
        for i in 0..5 {
            embed_fn(seq_toks[15 + i], &mut emb_tmp).unwrap();
            f32_ref
                .step_embed(&emb_tmp, &seq_hids[(14 + i) * h..(15 + i) * h], 121 + i, &mut out_tmp)
                .unwrap();
        }
        let mut ref_ids = Vec::new();
        f32_ref
            .draft_at_pos(
                seq_toks[20],
                &seq_hids[19 * h..20 * h],
                121 + 5,
                4,
                embed_fn,
                |hid| Ok(lm_argmax_and_prob(hid, vocab, &[]).0),
                &mut ref_ids,
            )
            .unwrap();

        let (mut gpu_ids, mut gpu_probs) = (Vec::new(), Vec::new());
        gpu_img
            .draft(seq_toks[20], &seq_hids[19 * h..20 * h], 4, &mut gpu_ids, &mut gpu_probs)
            .unwrap();
        assert_eq!(
            gpu_ids, ref_ids,
            "[image rope_offset=121] draft mismatch: gpu={gpu_ids:?} ref={ref_ids:?}"
        );
        eprintln!("[synthetic image rope_offset=121] PASS: {gpu_ids:?}");
    }

    // --- 4. Shortlist prefix + gathered extra set (extra_ids >= shortlist_n) ---
    {
        let prefix_n = 256usize;
        // Pick a high token ID >= prefix_n and boost its row strongly so it wins argmax if in extra_ids.
        let mut boosted_emb = flat_emb.clone();
        let high_tok = 777u32;
        // Compute what hidden state step 0 produces, then align row 777 with that direction!
        let mut probe_gpu = make_gpu(MtpQuantFormat::Q8G32, vocab, false);
        let mut probe_h = vec![0.0f32; h];
        let (mut tmp_i, mut tmp_p) = (Vec::new(), Vec::new());
        probe_gpu
            .draft_with_hidden(5, &seq_hids[..h], 1, &mut tmp_i, &mut tmp_p, Some(&mut probe_h))
            .unwrap();
        for d in 0..h {
            boosted_emb[high_tok as usize * h + d] = probe_h[d] * 8.0;
        }

        let make_boosted = |use_extra: bool| {
            let mut sb = SlabBuilder::new();
            sb.push_f32_slice(&boosted_emb);
            let emb_buf = sb.upload(&vk).unwrap();
            Qwen35MtpVulkanDrafter::from_parts(
                Arc::clone(&vk),
                cfg.clone(),
                &st,
                Qwen35TargetHeadGpu::OwnedF32 {
                    buf: emb_buf,
                    vocab: vocab as u32,
                    cols: h as u32,
                },
                Qwen35MtpGpuConfig {
                    quant_fmt: MtpQuantFormat::Q8G32,
                    shortlist_n: prefix_n,
                    use_extra_shortlist: use_extra,
                },
                max_ctx,
                2,
            )
            .unwrap()
        };

        let mut g_no_extra = make_boosted(false);
        g_no_extra.record_history_token(high_tok);
        let (mut ids0, mut probs0) = (Vec::new(), Vec::new());
        g_no_extra
            .draft(5, &seq_hids[..h], 1, &mut ids0, &mut probs0)
            .unwrap();
        assert!(
            (ids0[0] as usize) < prefix_n,
            "without extra shortlist, predicted id {} >= prefix_n {prefix_n}",
            ids0[0]
        );

        let mut g_with_extra = make_boosted(true);
        g_with_extra.record_history_token(high_tok);
        g_with_extra.record_history_token(900);
        let (mut ids1, mut probs1) = (Vec::new(), Vec::new());
        g_with_extra
            .draft(5, &seq_hids[..h], 1, &mut ids1, &mut probs1)
            .unwrap();
        assert_eq!(
            ids1[0], high_tok,
            "with extra shortlist, expected boosted high token {high_tok}, got {}",
            ids1[0]
        );
        assert!(probs1[0] > 0.9, "expected high prob for boosted token, got {}", probs1[0]);
        eprintln!("[synthetic extra_head] PASS: no_extra={} vs with_extra={} (p={:.4})", ids0[0], ids1[0], probs1[0]);
    }
}

#[test]
fn target_head_and_embed_all_quant_formats_and_hadamard() {
    let vk = Arc::new(VkContext::new().expect("Vulkan context required"));

    let h = 128usize;
    let vocab = 128usize;
    let prefix_n = 64usize; // split across 2 chunks: [0..64) and [64..128), extra_ids in chunk 1!
    let cfg = Qwen35MtpConfig {
        vocab_size: vocab,
        hidden_size: h,
        intermediate_size: 256,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 64,
        rotary_dim: 32,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
    };

    let st_bytes = build_synthetic_qwen_safetensors(&cfg, 0x5555, true);
    let mut st_ref = SafetensorsFile::from_bytes(st_bytes.clone()).unwrap();
    let mut f32_ref = Qwen35MtpDrafter::from_parts(cfg.clone(), &mut st_ref, 64, 1).unwrap();
    let st = SafetensorsFile::from_bytes(st_bytes).unwrap();

    let mut rng = Rng::new(0x2468_1357);
    let mut raw_emb = vec![0.0f32; vocab * h];
    for tok in 0..vocab {
        let gain = if tok % 11 == 0 { 1.1 } else { 0.3 };
        for d in 0..h {
            raw_emb[tok * h + d] = rng.f32(gain);
        }
        raw_emb[tok * h + ((tok * 5) % h)] += 1.5;
    }

    let cases: &[(&str, MatKind, u32)] = &[
        ("Q4_G32_split2", MatKind::Q4G32, 0),
        ("Q4_G32_had6", MatKind::Q4G32, 6),
        ("Q3_G32_split2", MatKind::Q3G32, 0),
        ("Q2_G32_split2", MatKind::Q2G32, 0),
        ("Q2_G64_split2", MatKind::Q2G64, 0),
    ];

    let prompt_toks = [3u32, 70, 12, 95, 44];
    let prompt_hids: Vec<f32> = (0..5 * h).map(|i| ((i as f32) * 0.17).sin() * 0.4).collect();

    for &(label, kind, had_log2) in cases {
        let mut src = raw_emb.clone();
        if had_log2 > 0 {
            for r in 0..vocab {
                fwht_inplace(&mut src[r * h..(r + 1) * h], had_log2);
            }
        }

        let half = vocab / 2;
        let mut chunks = Vec::new();
        let mut deq_table = vec![0.0f32; vocab * h];

        for &(r0, r1) in &[(0usize, half), (half, vocab)] {
            let rows = r1 - r0;
            let slice = &src[r0 * h..r1 * h];
            let (slab_bytes, mat) = match kind {
                MatKind::Q4G32 => {
                    let sc_off = q4_g32_scales_offset(rows, h);
                    let total = q4_g32_total_bytes(rows, h);
                    let mut buf = vec![0u8; total];
                    let n_g = h / 32;
                    let mut sc_tmp = vec![0u16; n_g];
                    for lr in 0..rows {
                        quantize_row_q4_g32(
                            &slice[lr * h..(lr + 1) * h],
                            &mut buf[lr * (h / 2)..(lr + 1) * (h / 2)],
                            &mut sc_tmp,
                        );
                        let sd = &mut buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2];
                        for (g, &hv) in sc_tmp.iter().enumerate() {
                            let b = hv.to_le_bytes();
                            sd[g * 2] = b[0];
                            sd[g * 2 + 1] = b[1];
                        }
                        let deq = &mut deq_table[(r0 + lr) * h..(r0 + lr + 1) * h];
                        dequantize_row_q4_g32(
                            &buf[lr * (h / 2)..(lr + 1) * (h / 2)],
                            &buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2],
                            deq,
                        );
                        if had_log2 > 0 {
                            fwht_inplace(deq, had_log2);
                        }
                    }
                    (
                        buf,
                        MatSlice {
                            qs_word_off: 0,
                            hi1_word_off: 0,
                            sc_word_off: (sc_off / 4) as u32,
                            rows: rows as u32,
                            cols: h as u32,
                            kind,
                            had_log2,
                        },
                    )
                }
                MatKind::Q3G32 => {
                    let buf = quantize_matrix_q3_g32(slice, rows, h);
                    let hi1_off = q3_g32_hi1_offset(rows, h);
                    let sc_off = q3_g32_scales_offset(rows, h);
                    let _ = q3_g32_total_bytes(rows, h);
                    let n_g = h / 32;
                    for lr in 0..rows {
                        dequantize_row_q3_g32_bytes(
                            &buf[lr * (h / 4)..(lr + 1) * (h / 4)],
                            &buf[hi1_off + lr * (h / 8)..hi1_off + (lr + 1) * (h / 8)],
                            &buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2],
                            &mut deq_table[(r0 + lr) * h..(r0 + lr + 1) * h],
                        );
                    }
                    (
                        buf,
                        MatSlice {
                            qs_word_off: 0,
                            hi1_word_off: (hi1_off / 4) as u32,
                            sc_word_off: (sc_off / 4) as u32,
                            rows: rows as u32,
                            cols: h as u32,
                            kind,
                            had_log2,
                        },
                    )
                }
                MatKind::Q2G32 => {
                    let buf = quantize_matrix_q2_g32(slice, rows, h);
                    let sc_off = q2_g32_scales_offset(rows, h);
                    let _ = q2_g32_total_bytes(rows, h);
                    let n_g = h / 32;
                    for lr in 0..rows {
                        dequantize_row_q2_g32(
                            &buf[lr * (h / 4)..(lr + 1) * (h / 4)],
                            &buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2],
                            &mut deq_table[(r0 + lr) * h..(r0 + lr + 1) * h],
                        );
                    }
                    (
                        buf,
                        MatSlice {
                            qs_word_off: 0,
                            hi1_word_off: 0,
                            sc_word_off: (sc_off / 4) as u32,
                            rows: rows as u32,
                            cols: h as u32,
                            kind,
                            had_log2,
                        },
                    )
                }
                MatKind::Q2G64 => {
                    let buf = quantize_matrix_q2_g64(slice, rows, h);
                    let sc_off = q2_g64_scales_offset(rows, h);
                    let _ = q2_g64_total_bytes(rows, h);
                    let n_g = h / 64;
                    for lr in 0..rows {
                        dequantize_row_q2_g64(
                            &buf[lr * (h / 4)..(lr + 1) * (h / 4)],
                            &buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2],
                            &mut deq_table[(r0 + lr) * h..(r0 + lr + 1) * h],
                        );
                    }
                    (
                        buf,
                        MatSlice {
                            qs_word_off: 0,
                            hi1_word_off: 0,
                            sc_word_off: (sc_off / 4) as u32,
                            rows: rows as u32,
                            cols: h as u32,
                            kind,
                            had_log2,
                        },
                    )
                }
            };
            let mut sb = SlabBuilder::new();
            sb.data = slab_bytes;
            let slab = sb.upload(&vk).unwrap();
            chunks.push(MixedLmHeadChunk {
                slab,
                mat,
                row_start: r0 as u32,
            });
        }

        let mut gpu = Qwen35MtpVulkanDrafter::from_parts(
            Arc::clone(&vk),
            cfg.clone(),
            &st,
            Qwen35TargetHeadGpu::OwnedChunks(chunks),
            Qwen35MtpGpuConfig {
                quant_fmt: MtpQuantFormat::Q8G32,
                shortlist_n: prefix_n,
                use_extra_shortlist: true,
            },
            64,
            1,
        )
        .unwrap();

        // Prefill includes tokens from BOTH chunks (3, 12, 44 in chunk 0; 70, 95 in chunk 1!).
        gpu.prefill_prompt(&prompt_toks, &prompt_hids, usize::MAX).unwrap();
        assert_eq!(gpu.extra_ids(), &[70, 95]);

        let (mut gpu_ids, mut gpu_probs) = (Vec::new(), Vec::new());
        let mut gpu_h = vec![0.0f32; h];
        gpu.draft_with_hidden(
            95,
            &prompt_hids[4 * h..5 * h],
            3,
            &mut gpu_ids,
            &mut gpu_probs,
            Some(&mut gpu_h),
        )
        .unwrap();

        // Run F32 reference with exact dequantized table and same shortlist (0..64 U {70, 95}).
        f32_ref.reset();
        let deq_embed = |tok: u32, out: &mut [f32]| -> Result<(), String> {
            out.copy_from_slice(&deq_table[tok as usize * h..(tok as usize + 1) * h]);
            Ok(())
        };
        for i in 0..4 {
            f32_ref
                .prefill_step(prompt_toks[i + 1], &prompt_hids[i * h..(i + 1) * h], deq_embed)
                .unwrap();
        }
        let extra = [70u32, 95];
        let mut ref_ids = Vec::new();
        f32_ref
            .draft(
                95,
                &prompt_hids[4 * h..5 * h],
                3,
                deq_embed,
                |hid| {
                    let mut best_t = 0u32;
                    let mut best_v = f32::NEG_INFINITY;
                    for t in 0..prefix_n {
                        let dot: f32 = hid
                            .iter()
                            .zip(&deq_table[t * h..(t + 1) * h])
                            .map(|(a, b)| a * b)
                            .sum();
                        if dot > best_v {
                            best_v = dot;
                            best_t = t as u32;
                        }
                    }
                    for &et in &extra {
                        let t = et as usize;
                        let dot: f32 = hid
                            .iter()
                            .zip(&deq_table[t * h..(t + 1) * h])
                            .map(|(a, b)| a * b)
                            .sum();
                        if dot > best_v || (dot == best_v && et < best_t) {
                            best_v = dot;
                            best_t = et;
                        }
                    }
                    Ok(best_t)
                },
                &mut ref_ids,
            )
            .unwrap();

        assert_eq!(
            gpu_ids, ref_ids,
            "[{label}] chunked embed + prefix/extra head mismatch: gpu={gpu_ids:?} ref={ref_ids:?}"
        );
        eprintln!("[target_head_and_embed {label}] PASS: ids={gpu_ids:?} probs={gpu_probs:?}");
    }
}

fn read_prompt(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

#[derive(Default)]
struct EvalResult {
    n_pos: usize,
    top1_agree: usize,
    p1: usize,
    acc_k3: usize,
    acc_k5: usize,
    acc_k8: usize,
}

fn eval_real_model(
    label: &str,
    model_path: &str,
    draft_dir: &str,
    est_target_plain_ms: f64,
    est_target_b4_ms: f64,
    est_target_b6_ms: f64,
) -> Option<f64> {
    if !Path::new(model_path).is_file() || !Path::new(draft_dir).is_dir() {
        eprintln!("[skip] {label}: missing {model_path} or {draft_dir}");
        return None;
    }

    let prompts = [
        read_prompt("/srv/code/aegon/.local/missions/vk-speed/raw/phone/prose2.txt"),
        read_prompt("/srv/code/aegon/.local/missions/vk-speed/raw/phone/needle.txt"),
        read_prompt("/srv/code/aegon/.local/missions/vk-speed/raw/phone/needle_long.txt"),
    ];

    let ws = WeightSource::open(Path::new(model_path)).unwrap();
    let max_ctx = 2048usize;
    let model = Arc::new(Qwen35VulkanModel::load(ws.clone(), max_ctx).unwrap());
    let h = model.cfg.hidden_size;
    let gen_steps = 40usize; // 40 positions x 3 prompts => 3 * (40 - 8) = 96 full k=8 positions!

    // 1. Collect ground-truth target traces (prompt tokens, prefill hidden window, generated tokens & hiddens).
    struct PromptTrace {
        prompt_ids: Vec<u32>,
        first_pos: usize,
        prefill_h: Vec<f32>,
        gen_toks: Vec<u32>,     // len = gen_steps + 1 (tok_0 from prefill + gen_steps decoded)
        gen_hids: Vec<Vec<f32>>, // gen_hids[i] produced gen_toks[i]
    }

    let mut traces = Vec::with_capacity(prompts.len());
    let mut sess = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx).unwrap();
    sess.set_prefill_hidden_window(FastQwen35MtpDrafter::RECOMMENDED_PROMPT_WINDOW + 1);

    for p in &prompts {
        sess.reset();
        let pids = model.tokenizer.encode(p, true);
        sess.prefill_tokens(&pids).unwrap();
        let (first_pos, ph_slice) = sess.prefill_hidden();
        let prefill_h = ph_slice.to_vec();
        let mut tok = sess
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let mut gen_toks = Vec::with_capacity(gen_steps + 1);
        let mut gen_hids = Vec::with_capacity(gen_steps + 1);
        gen_toks.push(tok);
        gen_hids.push(sess.verify_hidden(0).to_vec());
        for _ in 0..gen_steps {
            tok = sess.forward_token_argmax(tok).unwrap();
            gen_toks.push(tok);
            gen_hids.push(sess.verify_hidden(0).to_vec());
        }
        traces.push(PromptTrace {
            prompt_ids: pids,
            first_pos,
            prefill_h,
            gen_toks,
            gen_hids,
        });
    }
    drop(sess);

    // 2. Run CPU reference (FastQwen35MtpDrafter: Q8_G32 + 64K + extra), cached by trace + oracle hash.
    let mut trace_hasher = Sha256::new();
    for tr in &traces {
        trace_hasher.update(&(tr.prompt_ids.len() as u64).to_le_bytes());
        for &id in &tr.prompt_ids {
            trace_hasher.update(&id.to_le_bytes());
        }
        trace_hasher.update(&(tr.first_pos as u64).to_le_bytes());
        trace_hasher.update(&(tr.prefill_h.len() as u64).to_le_bytes());
        for &v in &tr.prefill_h {
            trace_hasher.update(&v.to_bits().to_le_bytes());
        }
        trace_hasher.update(&(tr.gen_toks.len() as u64).to_le_bytes());
        for &id in &tr.gen_toks {
            trace_hasher.update(&id.to_le_bytes());
        }
        trace_hasher.update(&(tr.gen_hids.len() as u64).to_le_bytes());
        for hv in &tr.gen_hids {
            trace_hasher.update(&(hv.len() as u64).to_le_bytes());
            for &v in hv {
                trace_hasher.update(&v.to_bits().to_le_bytes());
            }
        }
    }
    let trace_digest = trace_hasher.finalize();
    let mut kb = RefKeyBuilder::new("mtp_qwen35_gpu::eval_real_model_cpu");
    kb.field_path("model", Path::new(model_path))
        .field_path("draft_dir", Path::new(draft_dir))
        .field_u64("max_ctx", max_ctx as u64)
        .field_u64("gen_steps", gen_steps as u64)
        .field_u64("quant", FastQwen35MtpDrafter::RECOMMENDED_QUANT as u64)
        .field_u64("shortlist_n", FastQwen35MtpDrafter::RECOMMENDED_SHORTLIST_N as u64)
        .field_u64("prompt_win", FastQwen35MtpDrafter::RECOMMENDED_PROMPT_WINDOW as u64)
        .field_bytes("traces_sha256", &trace_digest);
    let key = kb.finish();

    let (cpu_top1_per_pos, cpu_eval) = get_or_compute(
        "mtp_qwen35_gpu",
        &key,
        |(top1, ev): &(Vec<u32>, EvalResult), w| {
            w.write_u32_slice(top1);
            w.write_usize(ev.n_pos);
            w.write_usize(ev.p1);
            w.write_usize(ev.acc_k3);
            w.write_usize(ev.acc_k5);
            w.write_usize(ev.acc_k8);
        },
        |r| {
            let top1 = r.read_u32_vec()?;
            let ev = EvalResult {
                n_pos: r.read_usize()?,
                top1_agree: 0,
                p1: r.read_usize()?,
                acc_k3: r.read_usize()?,
                acc_k5: r.read_usize()?,
                acc_k8: r.read_usize()?,
            };
            Some((top1, ev))
        },
        || {
            let mut cpu = FastQwen35MtpDrafter::load_for_target(
                draft_dir,
                &model.cfg,
                ws.clone(),
                FastQwen35MtpDrafter::RECOMMENDED_QUANT,
                FastQwen35MtpDrafter::RECOMMENDED_SHORTLIST_N,
                max_ctx,
                4,
            )
            .unwrap();

            let mut top1_per_pos: Vec<u32> = Vec::new();
            let mut eval = EvalResult::default();
            let (mut d_ids, mut d_conf) = (Vec::new(), Vec::new());

            for tr in &traces {
                let win_toks = &tr.prompt_ids[tr.first_pos..];
                cpu.prefill_prompt_window(&tr.prompt_ids, tr.first_pos, win_toks, &tr.prefill_h, true)
                    .unwrap();
                let eval_steps = gen_steps - 8;
                for step in 0..eval_steps {
                    cpu.draft(tr.gen_toks[step], &tr.gen_hids[step], 8, &mut d_ids, &mut d_conf)
                        .unwrap();
                    top1_per_pos.push(d_ids[0]);
                    eval.n_pos += 1;
                    let mut acc = 0usize;
                    for j in 0..8 {
                        if d_ids[j] == tr.gen_toks[step + 1 + j] {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    if acc >= 1 {
                        eval.p1 += 1;
                    }
                    eval.acc_k3 += acc.min(3);
                    eval.acc_k5 += acc.min(5);
                    eval.acc_k8 += acc.min(8);
                }
            }
            (top1_per_pos, eval)
        },
    );
    let (mut d_ids, mut d_conf) = (Vec::new(), Vec::new());

    let n = cpu_eval.n_pos as f64;
    let cpu_p1 = 100.0 * cpu_eval.p1 as f64 / n;
    let cpu_k3_mean = cpu_eval.acc_k3 as f64 / n;
    let cpu_k3_pct = 100.0 * cpu_k3_mean / 3.0;
    let cpu_k5_mean = cpu_eval.acc_k5 as f64 / n;
    let cpu_k8_mean = cpu_eval.acc_k8 as f64 / n;

    eprintln!(
        "\n=== REAL MODEL ABLATION: {label} (n={n} positions across prose2/needle/needle_long) ==="
    );
    eprintln!(
        "  CPU Q8+64K+extra : P1={cpu_p1:5.2}%  K3={cpu_k3_pct:5.2}% ({cpu_k3_mean:.3})  K5={cpu_k5_mean:.3}  K8={cpu_k8_mean:.3}"
    );

    // 3. Sweep GPU configs: Q8 vs Q4 (and Q4_MSE), 32K vs 64K, extra on vs off.
    let configs: &[(&str, MtpQuantFormat, usize, bool)] = &[
        ("Q8 + 64K + extra", MtpQuantFormat::Q8G32, 65_536, true),
        ("Q8 + 64K (no ex)", MtpQuantFormat::Q8G32, 65_536, false),
        ("Q8 + 32K + extra", MtpQuantFormat::Q8G32, 32_768, true),
        ("Q8 + 32K (no ex)", MtpQuantFormat::Q8G32, 32_768, false),
        ("Q4 + 64K + extra", MtpQuantFormat::Q4G32, 65_536, true),
        ("Q4 + 64K (no ex)", MtpQuantFormat::Q4G32, 65_536, false),
        ("Q4 + 32K + extra", MtpQuantFormat::Q4G32, 32_768, true),
        ("Q4 + 32K (no ex)", MtpQuantFormat::Q4G32, 32_768, false),
    ];

    let mut q8_64k_delta = 0.0f64;
    let mut q8_64k_agree = 0.0f64;
    for &(name, fmt, sl_n, use_ex) in configs {
        let mut gpu = Qwen35MtpVulkanDrafter::load_for_target(
            draft_dir,
            Arc::clone(&model),
            Qwen35MtpGpuConfig {
                quant_fmt: fmt,
                shortlist_n: sl_n,
                use_extra_shortlist: use_ex,
            },
            max_ctx,
            4,
        )
        .unwrap();

        let mut ev = EvalResult::default();
        let mut idx = 0usize;
        for tr in &traces {
            let win_toks = &tr.prompt_ids[tr.first_pos..];
            gpu.prefill_prompt_window(&tr.prompt_ids, tr.first_pos, win_toks, &tr.prefill_h, true)
                .unwrap();
            let eval_steps = gen_steps - 8;
            for step in 0..eval_steps {
                gpu.draft(tr.gen_toks[step], &tr.gen_hids[step], 8, &mut d_ids, &mut d_conf)
                    .unwrap();
                if d_ids[0] == cpu_top1_per_pos[idx] {
                    ev.top1_agree += 1;
                }
                idx += 1;
                ev.n_pos += 1;
                let mut acc = 0usize;
                for j in 0..8 {
                    if d_ids[j] == tr.gen_toks[step + 1 + j] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                if acc >= 1 {
                    ev.p1 += 1;
                }
                ev.acc_k3 += acc.min(3);
                ev.acc_k5 += acc.min(5);
                ev.acc_k8 += acc.min(8);
            }
        }

        let agree = 100.0 * ev.top1_agree as f64 / n;
        let p1 = 100.0 * ev.p1 as f64 / n;
        let k3_m = ev.acc_k3 as f64 / n;
        let k3_pct = 100.0 * k3_m / 3.0;
        let k5_m = ev.acc_k5 as f64 / n;
        let k8_m = ev.acc_k8 as f64 / n;
        let dk3 = k3_pct - cpu_k3_pct;
        let bpt_mb = gpu.estimated_bytes_per_token() as f64 / 1e6;
        // Phone 50 GB/s bandwidth model: draft_ms/tok = bytes / 50e9 * 1000
        let est_draft_ms = bpt_mb / 50.0;
        // Batched commit of avg accepted tokens reads fc+k+v (~25% of layer weight bytes) once per round.
        let est_commit_ms = (gpu.weight_vram_bytes() as f64 * 0.25 / 1e6) / 50.0;
        let tps_k3 = (1.0 + k3_m) / ((est_target_b4_ms + 3.0 * est_draft_ms + est_commit_ms) / 1000.0);
        let tps_k5 = (1.0 + k5_m) / ((est_target_b6_ms + 5.0 * est_draft_ms + est_commit_ms) / 1000.0);
        let plain_tps = 1000.0 / est_target_plain_ms;
        let vram_mib = gpu.total_vram_bytes() as f64 / (1024.0 * 1024.0);

        eprintln!(
            "  GPU {name:16} : agree={agree:5.1}% P1={p1:5.2}% K3={k3_pct:5.2}% ({k3_m:.3}, Δ={dk3:+5.2}pp) K5={k5_m:.3} K8={k8_m:.3} | {bpt_mb:5.1}MB/t (~{est_draft_ms:.2}ms/t) VRAM={vram_mib:5.1}MiB | est tok/s K3={tps_k3:4.1} K5={tps_k5:4.1} (plain={plain_tps:.1})"
        );
        if fmt == MtpQuantFormat::Q8G32 && sl_n == 65_536 && use_ex {
            q8_64k_delta = dk3;
            q8_64k_agree = agree;
        }
    }

    // Matching-config GPU (Q8 + 64K + extra) must closely agree with CPU on top-1 and K=3.
    // On `.aegon` checkpoints both share identical `lm_head` weights (tight ±1.5 pp); on `.gguf`
    // CPU reads 6.56-bpw Q6_K while GPU borrows target's 4.50-bpw Q4_G32 `lm_chunks` (±3.5 pp per
    // model, checked to ±1.5 pp mean across all checkpoints by the caller).
    let is_aegon = model_path.ends_with(".aegon");
    let min_delta = if is_aegon { -1.5 } else { -3.5 };
    assert!(
        q8_64k_agree >= 90.0,
        "[{label}] GPU Q8+64K+extra top-1 agree={q8_64k_agree:.1}% < 90.0% vs CPU"
    );
    assert!(
        q8_64k_delta >= min_delta && q8_64k_delta <= 3.5,
        "[{label}] GPU Q8+64K+extra ΔK3={q8_64k_delta:+.2} pp outside [{min_delta:+.1}, +3.5] pp vs CPU"
    );

    // 4. Verify Turn 2 and reset() on the real model!
    {
        let mut gpu = Qwen35MtpVulkanDrafter::load_for_target(
            draft_dir,
            Arc::clone(&model),
            Qwen35MtpGpuConfig::default_config(),
            max_ctx,
            4,
        )
        .unwrap();
        let tr0 = &traces[0];
        let win_toks = &tr0.prompt_ids[tr0.first_pos..];
        gpu.prefill_prompt_window(&tr0.prompt_ids, tr0.first_pos, win_toks, &tr0.prefill_h, true)
            .unwrap();
        let (mut t1_ids, mut t1_p) = (Vec::new(), Vec::new());
        gpu.draft(tr0.gen_toks[0], &tr0.gen_hids[0], 3, &mut t1_ids, &mut t1_p)
            .unwrap();
        // Simulate Turn 2 contiguous commit + draft
        let mut flat_h = Vec::with_capacity(2 * h);
        flat_h.extend_from_slice(&tr0.gen_hids[1]);
        flat_h.extend_from_slice(&tr0.gen_hids[2]);
        gpu.commit(&tr0.gen_toks[1..3], &flat_h).unwrap();
        let (mut t2_ids, mut t2_p) = (Vec::new(), Vec::new());
        gpu.draft(tr0.gen_toks[3], &tr0.gen_hids[3], 3, &mut t2_ids, &mut t2_p)
            .unwrap();
        assert_eq!(t2_ids.len(), 3);
        assert!(t2_p.iter().all(|&p| p > 0.0 && p <= 1.0));

        // Reset and replay Turn 1 -> must produce exact same Turn 1 draft!
        gpu.reset();
        gpu.prefill_prompt_window(&tr0.prompt_ids, tr0.first_pos, win_toks, &tr0.prefill_h, true)
            .unwrap();
        let (mut t1_again, mut t1_p_again) = (Vec::new(), Vec::new());
        gpu.draft(tr0.gen_toks[0], &tr0.gen_hids[0], 3, &mut t1_again, &mut t1_p_again)
            .unwrap();
        assert_eq!(t1_ids, t1_again, "[{label}] post-reset Turn 1 draft mismatch");
        assert_eq!(t1_p, t1_p_again, "[{label}] post-reset Turn 1 prob mismatch");
    }
    Some(q8_64k_delta)
}

#[test]
fn real_qwen35_2b_and_4b_ablation_and_acceptance_parity() {
    // Estimated S24 Ultra (Adreno 750) target step times for expected tok/s ranking:
    // Qwen3.5-2B Q4 (~1.28 GB): ~30 ms plain, ~40 ms B=4, ~47 ms B=6
    // Qwen3.5-2B Q3 (~0.97 GB): ~25 ms plain, ~34 ms B=4, ~40 ms B=6
    // Qwen3.5-4B Q4 (~2.74 GB): ~62 ms plain, ~82 ms B=4, ~96 ms B=6
    let mut deltas = Vec::new();
    if let Some(d) = eval_real_model(
        "Qwen3.5-2B-Q4_K_M",
        "/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf",
        "/srv/code/aegon/.local/models/mtp/Qwen3.5-2B-mtp",
        30.0,
        40.0,
        47.0,
    ) {
        deltas.push(d);
    }
    if let Some(d) = eval_real_model(
        "Qwen3.5-2B-q3_m",
        "/tmp/aegon-w3-vk/Qwen3.5-2B-q3_m.aegon",
        "/srv/code/aegon/.local/models/mtp/Qwen3.5-2B-mtp",
        25.0,
        34.0,
        40.0,
    ) {
        deltas.push(d);
    }
    if let Some(d) = eval_real_model(
        "Qwen3.5-4B-Q4_K_M",
        "/srv/code/aegon/.local/models/unsloth/Qwen3.5-4B-Q4_K_M.gguf",
        "/srv/code/aegon/.local/models/mtp/Qwen3.5-4B-mtp",
        62.0,
        82.0,
        96.0,
    ) {
        deltas.push(d);
    }
    if !deltas.is_empty() {
        let mean_delta = deltas.iter().sum::<f64>() / deltas.len() as f64;
        eprintln!(
            "\n=== REAL MODEL SUMMARY: mean GPU Q8+64K+extra ΔK3 across {} checkpoints = {mean_delta:+.2} pp ===",
            deltas.len()
        );
        assert!(
            mean_delta.abs() <= 1.5,
            "mean GPU Q8+64K+extra ΔK3={mean_delta:+.2} pp exceeds ±1.5 pp vs CPU"
        );
    }
}
