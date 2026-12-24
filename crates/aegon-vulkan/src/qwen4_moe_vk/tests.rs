use super::*;
use aegon_core::mtp::NgramDrafter;
use aegon_core::sampler::Sampler;
use std::path::Path;
use std::time::Instant;

fn argmax(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[test]
fn qwen4_moe_vk_batched_prefill_and_verify_e2e() {
    let default_path = "/tmp/Qwen4-35B-A3B.aegon";
    let model_path = match std::env::var("AEGON_QWEN4_MODEL") {
        Ok(p) if !p.trim().is_empty() => p,
        _ if Path::new(default_path).exists() => default_path.to_string(),
        _ => {
            eprintln!(
                "skipping qwen4_moe_vk_batched_prefill_and_verify_e2e: AEGON_QWEN4_MODEL unset and {default_path} not found"
            );
            return;
        }
    };
    if !Path::new(&model_path).exists() {
        eprintln!("skipping qwen4_moe_vk_batched_prefill_and_verify_e2e: {model_path} not found");
        return;
    }

    let weights = WeightSource::open(Path::new(&model_path)).expect("open Qwen4 model");
    let model = Arc::new(Qwen4MoeVulkanModel::load(weights, 1024).expect("load Qwen4 VK model"));
    eprintln!(
        "Loaded Qwen4 MoE VK model: {} on {} (layers={}, experts={}, top_k={}, ple_layers={:?})",
        model_path,
        model.vk.device_name,
        model.cfg.num_hidden_layers,
        model.cfg.num_experts,
        model.cfg.num_experts_per_tok,
        model.cfg.ple_layers,
    );

    // ~100-token grounded prompt with repeated identifiers so NgramDrafter gets real matches
    let prompt = concat!(
        "<|im_start|>user\n",
        "Telemetry Entry 1: Mission ORION-9472 launched from Pad 39A with fuel pressure 412.5 psi.\n",
        "Telemetry Entry 2: Mission ORION-9472 reached orbital insertion at T+512 seconds.\n",
        "Telemetry Entry 3: Mission ORION-9472 confirmed beacon ORION-9472 on primary channel Alpha-7.\n",
        "Repeat the exact mission code, pad number, fuel pressure, and primary channel verbatim.<|im_end|>\n",
        "<|im_start|>assistant\n<think>\n</think>\n"
    );
    let prompt_ids = model.tokenizer.encode(prompt, true);
    eprintln!("Prompt tokens: {}", prompt_ids.len());
    assert!(
        prompt_ids.len() >= 64,
        "expected ~100 prompt tokens, got {}",
        prompt_ids.len()
    );

    let n_gen = 32usize;
    let n_layers = model.cfg.num_hidden_layers as f64;

    // 1. Baseline: fresh session with per-token forward_token prefill + 32 greedy tokens
    let (ref_logits, ref_tokens, ref_prefill_s, ref_decode_s) = {
        let mut s_ref = Qwen4MoeVulkanSession::new(Arc::clone(&model), 1024, 4)
            .expect("create baseline session");
        let t0 = Instant::now();
        for (i, &tok) in prompt_ids.iter().enumerate() {
            s_ref
                .forward_token(tok, i + 1 == prompt_ids.len())
                .expect("baseline forward_token");
        }
        let prefill_s = t0.elapsed().as_secs_f64();
        let logits_snap = s_ref.logits.clone();
        let first_tok = argmax(&logits_snap) as u32;

        let mut out_toks = Vec::with_capacity(n_gen);
        out_toks.push(first_tok);
        let mut cur = first_tok;
        let td0 = Instant::now();
        for _ in 1..n_gen {
            s_ref.forward_token(cur, true).expect("baseline decode");
            cur = argmax(&s_ref.logits) as u32;
            out_toks.push(cur);
        }
        let decode_s = td0.elapsed().as_secs_f64();
        let (h, m, ra, ur) = s_ref.expert_cache_stats();
        eprintln!(
            "[Baseline per-token] prefill={:.2} tok/s ({:.2}s) | decode={:.2} tok/s ({:.2}s) | cache hit={:.1}% ({}/{}) | reads/layer={:.1}",
            prompt_ids.len() as f64 / prefill_s,
            prefill_s,
            (n_gen - 1) as f64 / decode_s,
            decode_s,
            100.0 * h as f64 / (h + m).max(1) as f64,
            h,
            h + m,
            ur as f64 / (n_layers * (prompt_ids.len() + n_gen - 1) as f64),
        );
        let _ = ra;
        (logits_snap, out_toks, prefill_s, decode_s)
    };

    // 2. Batched prefill_tokens on a fresh session + 32 greedy decode tokens
    let (batched_prefill_s, prefill_routed, prefill_unique, _bat_toks) = {
        let mut s_bat = Qwen4MoeVulkanSession::new(Arc::clone(&model), 1024, 4)
            .expect("create batched session");
        let t0 = Instant::now();
        s_bat.prefill_tokens(&prompt_ids).expect("batched prefill_tokens");
        let prefill_s = t0.elapsed().as_secs_f64();
        let (h, m, ra, ur) = s_bat.expert_cache_stats();

        let mut max_diff = 0.0f32;
        for (&a, &b) in ref_logits.iter().zip(s_bat.logits.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        let ref_arg = argmax(&ref_logits);
        let bat_arg = argmax(&s_bat.logits);
        eprintln!(
            "[Batched prefill] prefill={:.2} tok/s ({:.2}s, {:.2}x vs baseline) | final logits max_abs_diff={:.5} | argmax ref={} bat={} | expert reads: {} -> {} ({:.1}% saved, {:.1} -> {:.1} reads/layer/tok) | cache hit={:.1}%",
            prompt_ids.len() as f64 / prefill_s,
            prefill_s,
            ref_prefill_s / prefill_s,
            max_diff,
            ref_arg,
            bat_arg,
            ra,
            ur,
            100.0 * (1.0 - ur as f64 / ra.max(1) as f64),
            ra as f64 / (n_layers * prompt_ids.len() as f64),
            ur as f64 / (n_layers * prompt_ids.len() as f64),
            100.0 * h as f64 / (h + m).max(1) as f64,
        );
        assert_eq!(
            bat_arg, ref_arg,
            "prefill_tokens argmax mismatch (bat={bat_arg} vs ref={ref_arg}, max_abs_diff={max_diff})"
        );

        let mut out_toks = Vec::with_capacity(n_gen);
        let mut cur = bat_arg as u32;
        out_toks.push(cur);
        for _ in 1..n_gen {
            s_bat.forward_token(cur, true).expect("batched continuation decode");
            cur = argmax(&s_bat.logits) as u32;
            out_toks.push(cur);
        }
        assert_eq!(
            out_toks, ref_tokens,
            "32-token greedy continuation after prefill_tokens diverged from per-token baseline"
        );
        (prefill_s, ra, ur, out_toks)
    };

    // 3. Speculative verify path on a fresh session: NgramDrafter + forced-wrong drafts for rollback!
    {
        let mut s_ver = Qwen4MoeVulkanSession::new(Arc::clone(&model), 1024, 4)
            .expect("create verify session");
        assert!(s_ver.can_speculative_verify(4));
        for (i, &tok) in prompt_ids.iter().enumerate() {
            s_ver.forward_token(tok, i + 1 == prompt_ids.len()).expect("verify session ref prefill");
        }
        let (_, _, ra0, ur0) = s_ver.expert_cache_stats();

        let mut drafter = NgramDrafter::new(3);
        drafter.extend_tokens(&prompt_ids);
        let mut sampler = Sampler::new(0.0, 1, 1.0, 0);

        let first_tok = argmax(&s_ver.logits) as u32;
        let mut out_toks = vec![first_tok];
        drafter.push_token(first_tok);
        let mut cur = first_tok;
        let mut verify_logits: Vec<Vec<f32>> = Vec::new();
        let mut draft_buf: Vec<u32> = Vec::new();
        let mut step_idx = 0usize;
        let mut rollbacks = 0usize;
        let mut full_accepts = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;

        let tv0 = Instant::now();
        while out_toks.len() < n_gen {
            let rem = n_gen - out_toks.len();
            let max_d = rem.min(3);
            draft_buf.clear();

            // Inject deliberate wrong drafts on early steps to guarantee all rollback paths (keep=1, 2, 3) run!
            if step_idx == 0 && max_d >= 3 {
                // Force immediate rejection at draft 0 -> keep = 1
                draft_buf.extend_from_slice(&[1, 2, 3]);
            } else if step_idx == 1 && max_d >= 3 && out_toks.len() + 1 < ref_tokens.len() {
                // Force accept draft 0, reject draft 1 -> keep = 2
                let true_next = ref_tokens[out_toks.len()];
                draft_buf.extend_from_slice(&[true_next, (true_next + 7) % 1000 + 10, 42]);
            } else if step_idx == 2 && max_d >= 3 && out_toks.len() + 2 < ref_tokens.len() {
                // Force accept drafts 0 & 1, reject draft 2 -> keep = 3
                let t0 = ref_tokens[out_toks.len()];
                let t1 = ref_tokens[out_toks.len() + 1];
                draft_buf.extend_from_slice(&[t0, t1, (t1 + 11) % 1000 + 10]);
            } else {
                drafter.draft(&mut draft_buf);
                draft_buf.truncate(max_d);
            }
            step_idx += 1;

            if draft_buf.is_empty() {
                s_ver.forward_token(cur, true).expect("verify fallback forward_token");
                let next = argmax(&s_ver.logits) as u32;
                out_toks.push(next);
                drafter.push_token(next);
                cur = next;
            } else {
                let mut batch = Vec::with_capacity(1 + draft_buf.len());
                batch.push(cur);
                batch.extend_from_slice(&draft_buf);
                s_ver
                    .forward_verify_batch(&batch, &mut verify_logits)
                    .expect("forward_verify_batch");
                let refs: Vec<&[f32]> = verify_logits[..batch.len()]
                    .iter()
                    .map(|v| v.as_slice())
                    .collect();
                let outcome = aegon_core::mtp::verify_draft_with_sampler(
                    &draft_buf,
                    &refs,
                    &mut sampler,
                );
                s_ver
                    .commit_verify(batch.len(), outcome.keep_tokens)
                    .expect("commit_verify");

                total_drafted += draft_buf.len();
                total_accepted += outcome.accepted_drafts;
                if outcome.keep_tokens < batch.len() {
                    rollbacks += 1;
                } else {
                    full_accepts += 1;
                }

                for &em in &outcome.emitted {
                    if out_toks.len() < n_gen {
                        out_toks.push(em);
                        drafter.push_token(em);
                    }
                }
                cur = *outcome.emitted.last().unwrap();
            }
        }
        let verify_s = tv0.elapsed().as_secs_f64();
        let (_, _, ra1, ur1) = s_ver.expert_cache_stats();
        let v_ra = ra1 - ra0;
        let v_ur = ur1 - ur0;
        eprintln!(
            "[Verify B=2..4] decode={:.2} tok/s ({:.2}s, {:.2}x vs baseline) | drafted={} accepted={} rollbacks={} full_accepts={} | expert reads: {} -> {} ({:.1}% saved)",
            (n_gen - 1) as f64 / verify_s,
            verify_s,
            ref_decode_s / verify_s,
            total_drafted,
            total_accepted,
            rollbacks,
            full_accepts,
            v_ra,
            v_ur,
            100.0 * (1.0 - v_ur as f64 / v_ra.max(1) as f64),
        );
        assert!(rollbacks >= 3, "expected forced-wrong rollbacks to trigger, got {rollbacks}");
        assert_eq!(
            out_toks, ref_tokens,
            "32-token greedy decode via forward_verify_batch+commit_verify diverged from plain greedy decode!"
        );
    }
    // 4. L+1 Lookahead ON vs OFF exact-output equivalence (--temp 0) + prefetch hit/waste metrics
    {
        let (off_logits, off_tokens, off_stats) = {
            let mut s_off = Qwen4MoeVulkanSession::new_with_lookahead(
                Arc::clone(&model),
                1024,
                4,
                false,
            )
            .expect("create lookahead=off session");
            s_off.prefill_tokens(&prompt_ids).expect("lookahead=off prefill");
            let lsnap = s_off.logits.clone();
            let mut cur = argmax(&lsnap) as u32;
            let mut toks = vec![cur];
            for _ in 1..n_gen {
                s_off.forward_token(cur, true).expect("lookahead=off decode");
                cur = argmax(&s_off.logits) as u32;
                toks.push(cur);
            }
            (lsnap, toks, s_off.cache_stats())
        };
        let (on_logits, on_tokens, on_stats) = {
            let mut s_on = Qwen4MoeVulkanSession::new_with_lookahead(
                Arc::clone(&model),
                1024,
                4,
                true,
            )
            .expect("create lookahead=on session");
            s_on.prefill_tokens(&prompt_ids).expect("lookahead=on prefill");
            let lsnap = s_on.logits.clone();
            let mut cur = argmax(&lsnap) as u32;
            let mut toks = vec![cur];
            for _ in 1..n_gen {
                s_on.forward_token(cur, true).expect("lookahead=on decode");
                cur = argmax(&s_on.logits) as u32;
                toks.push(cur);
            }
            (lsnap, toks, s_on.cache_stats())
        };
        let mut la_diff = 0.0f32;
        for (&a, &b) in off_logits.iter().zip(on_logits.iter()) {
            la_diff = la_diff.max((a - b).abs());
        }
        eprintln!(
            "[Lookahead ON vs OFF] logits max_abs_diff={la_diff:.6} | OFF: hit={:.1}% pf_issued={} | ON: hit={:.1}% pf_issued={} pf_hits={} pf_wasted={} pf_hit_rate={:.1}%",
            100.0 * off_stats.hit_rate(),
            off_stats.prefetch_issued,
            100.0 * on_stats.hit_rate(),
            on_stats.prefetch_issued,
            on_stats.prefetch_hits,
            on_stats.prefetch_wasted,
            100.0 * on_stats.prefetch_hit_rate(),
        );
        assert_eq!(off_stats.prefetch_issued, 0, "lookahead=off must not issue prefetches");
        assert!(on_stats.prefetch_issued > 0, "lookahead=on should issue L+1 prefetches");
        assert_eq!(
            on_tokens, off_tokens,
            "lookahead=on 32-token greedy output diverged from lookahead=off!"
        );
        assert_eq!(
            on_tokens, ref_tokens,
            "lookahead=on 32-token greedy output diverged from baseline!"
        );
        assert!(la_diff == 0.0, "expected bit-exact logits for lookahead on vs off, got {la_diff}");
    }
    let _ = (batched_prefill_s, prefill_routed, prefill_unique);
}

#[test]
fn synthetic_qwen4_moe_vk_mixed_experts_cpu_and_batch_parity() {
    use aegon_core::format::{AegonWriter, ArchId, DType, encode_expert_map_entry};
    use aegon_core::quant::{
        fwht_inplace, q4_row_stride_bytes, quantize_matrix_q2_g32, quantize_matrix_q2_g64,
        quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
    };
    use aegon_cpu::qwen4_moe::{Qwen4MoeCpuModel, Qwen4MoeCpuSession};

    let gen_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = 2.0 * (((s >> 33) as f32) / ((1u64 << 31) as f32)) - 1.0;
                u * scale
            })
            .collect()
    };
    let pack_expert_record = |dt: ExpertDType,
                              wg: &[f32],
                              wu: &[f32],
                              wd: &[f32],
                              hs: usize,
                              inter: usize|
     -> Vec<u8> {
        let mut out = Vec::with_capacity(dt.record_bytes(hs, inter));
        match dt {
            ExpertDType::Q2G64 => {
                out.extend_from_slice(&quantize_matrix_q2_g64(wg, inter, hs));
                out.extend_from_slice(&quantize_matrix_q2_g64(wu, inter, hs));
                out.extend_from_slice(&quantize_matrix_q2_g64(wd, hs, inter));
            }
            ExpertDType::Q2G32 => {
                out.extend_from_slice(&quantize_matrix_q2_g32(wg, inter, hs));
                out.extend_from_slice(&quantize_matrix_q2_g32(wu, inter, hs));
                out.extend_from_slice(&quantize_matrix_q2_g32(wd, hs, inter));
            }
            ExpertDType::Q3G32 => {
                out.extend_from_slice(&quantize_matrix_q3_g32(wg, inter, hs));
                out.extend_from_slice(&quantize_matrix_q3_g32(wu, inter, hs));
                out.extend_from_slice(&quantize_matrix_q3_g32(wd, hs, inter));
            }
            ExpertDType::Q4G32 => {
                out.extend_from_slice(&quantize_matrix_q4_g32(wg, inter, hs));
                out.extend_from_slice(&quantize_matrix_q4_g32(wu, inter, hs));
                out.extend_from_slice(&quantize_matrix_q4_g32(wd, hs, inter));
            }
        }
        out
    };

    let hs = 64usize;
    let hc = 2usize;
    let hc_hs = hs * hc;
    let hc_lr = 32usize;
    let inter = 64usize;
    let n_layers = 2usize;
    let n_experts = 6usize;
    let topk = 4usize;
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
    let cfg_bytes = cfg.to_json_bytes();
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
    let tok_bytes = tok.to_bytes();

    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
        quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.35), r, c)
    };
    let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
        let vals = gen_vec(r * c, seed, 1.0);
        let rs = q4_row_stride_bytes(c);
        let mut out = vec![0u8; r * rs];
        for row in 0..r {
            quantize_row_packed_q4_g32(
                &vals[row * c..(row + 1) * c],
                &mut out[row * rs..(row + 1) * rs],
            );
        }
        out
    };

    let layer_hads = [6u32, 0u32];
    let mut layer_exp_w: Vec<Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>> = Vec::new();
    for l in 0..n_layers {
        let had = layer_hads[l];
        let mut exps = Vec::new();
        for e in 0..n_experts {
            let base_seed = 1000 + (l as u64) * 100 + (e as u64) * 3;
            let mut wg = gen_vec(inter * hs, base_seed, 0.6);
            let mut wu = gen_vec(inter * hs, base_seed + 1, 0.6);
            let mut wd = gen_vec(hs * inter, base_seed + 2, 0.6);
            if had > 0 {
                for r in 0..inter {
                    fwht_inplace(&mut wg[r * hs..(r + 1) * hs], had);
                    fwht_inplace(&mut wu[r * hs..(r + 1) * hs], had);
                }
                for r in 0..hs {
                    fwht_inplace(&mut wd[r * inter..(r + 1) * inter], had);
                }
            }
            exps.push((wg, wu, wd));
        }
        layer_exp_w.push(exps);
    }

    let write_model = |path: &Path, expert_mode: u8| {
        let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg_bytes, &tok_bytes).unwrap();
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
        wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(vocab, hs, 2)).unwrap();
        wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
        wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
        wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

        for l in 0..n_layers {
            let p = format!("blk.{l}");
            let s0 = 10 + (l as u64) * 20;
            wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s0)).unwrap();
            wr.add_tensor(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s0 + 1)).unwrap();
            wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[(2 * 64 * 2) as u64, hs as u64], &q4_mat(2 * 64 * 2, hs, s0 + 2)).unwrap();
            wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[64, hs as u64], &q4_mat(64, hs, s0 + 3)).unwrap();
            wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[64, hs as u64], &q4_mat(64, hs, s0 + 4)).unwrap();
            wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, 128], &q4_mat(hs, 128, s0 + 5)).unwrap();
            wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
            wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();

            wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s0 + 6)).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s0 + 7)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s0 + 8, 0.35))).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s0 + 9, 0.2))).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s0 + 10)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s0 + 11)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, s0 + 12)).unwrap();

            let had = layer_hads[l];
            let exps = &layer_exp_w[l];
            match expert_mode {
                0 => {
                    // Homogeneous Q3_G32 (no map)
                    let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                    let mut blob = Vec::new();
                    for (wg, wu, wd) in exps {
                        blob.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, wg, wu, wd, hs, inter));
                    }
                    wr.add_tensor_with_flags(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[n_experts as u64, stride as u64], had, &blob).unwrap();
                }
                1 => {
                    // Permuted Q3_G32 with exps_map -> bit-identical to homogeneous
                    let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                    let perm = [4usize, 1, 5, 0, 3, 2];
                    let mut blob = Vec::new();
                    let mut map_u16 = [0u16; 6];
                    for (local_idx, &eid) in perm.iter().enumerate() {
                        let (wg, wu, wd) = &exps[eid];
                        blob.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, wg, wu, wd, hs, inter));
                        map_u16[eid] = encode_expert_map_entry(ExpertDType::Q3G32, local_idx).unwrap();
                    }
                    let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                    wr.add_tensor_with_flags(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[n_experts as u64, stride as u64], had, &blob).unwrap();
                    wr.add_tensor(&format!("{p}.exps_map"), DType::U16, &[n_experts as u64], &map_bytes).unwrap();
                }
                _ => {
                    // Layer 0: all 4 formats mixed; Layer 1: Q2_G64 + Q3_G32 mixed
                    let dtypes: [ExpertDType; 6] = if l == 0 {
                        [
                            ExpertDType::Q2G64,
                            ExpertDType::Q2G32,
                            ExpertDType::Q3G32,
                            ExpertDType::Q4G32,
                            ExpertDType::Q2G64,
                            ExpertDType::Q3G32,
                        ]
                    } else {
                        [
                            ExpertDType::Q3G32,
                            ExpertDType::Q2G64,
                            ExpertDType::Q3G32,
                            ExpertDType::Q2G64,
                            ExpertDType::Q3G32,
                            ExpertDType::Q2G64,
                        ]
                    };
                    let mut buckets: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                    let mut counts = [0usize; 4];
                    let mut map_u16 = [0u16; 6];
                    for (eid, &dt) in dtypes.iter().enumerate() {
                        let fi = dt.fmt_id() as usize;
                        let local_idx = counts[fi];
                        counts[fi] += 1;
                        let (wg, wu, wd) = &exps[eid];
                        buckets[fi].extend_from_slice(&pack_expert_record(dt, wg, wu, wd, hs, inter));
                        map_u16[eid] = encode_expert_map_entry(dt, local_idx).unwrap();
                    }
                    for &dt in &ExpertDType::ALL {
                        let fi = dt.fmt_id() as usize;
                        if counts[fi] > 0 {
                            let stride = dt.record_bytes(hs, inter);
                            wr.add_tensor_with_flags(
                                &dt.tensor_name(l),
                                dt.dtype(),
                                &[counts[fi] as u64, stride as u64],
                                had,
                                &buckets[fi],
                            )
                            .unwrap();
                        }
                    }
                    let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                    wr.add_tensor(&format!("{p}.exps_map"), DType::U16, &[n_experts as u64], &map_bytes).unwrap();
                }
            }
        }
        wr.finish().unwrap();
    };

    let pid = std::process::id();
    let p_hom = std::env::temp_dir().join(format!("aegon_vk_q4m_hom_{pid}.aegon"));
    let p_map = std::env::temp_dir().join(format!("aegon_vk_q4m_map_{pid}.aegon"));
    let p_mix = std::env::temp_dir().join(format!("aegon_vk_q4m_mix_{pid}.aegon"));
    write_model(&p_hom, 0);
    write_model(&p_map, 1);
    write_model(&p_mix, 2);

    let prompt: [u32; 10] = [2, 5, 7, 3, 11, 4, 9, 6, 13, 8];
    let verify_toks: [u32; 4] = [10, 12, 3, 14];

    let (cpu_l1, cpu_l10, cpu_l14) = {
        let ws = WeightSource::open(&p_mix).unwrap();
        let model = Arc::new(Qwen4MoeCpuModel::load(ws).unwrap());
        let mut sess = Qwen4MoeCpuSession::new(model, 64, 2);
        let mut l1 = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            sess.forward_token(t, i == 0 || i + 1 == prompt.len()).unwrap();
            if i == 0 { l1 = sess.logits.clone(); }
        }
        let l10 = sess.logits.clone();
        for (i, &t) in verify_toks.iter().enumerate() {
            sess.forward_token(t, i + 1 == verify_toks.len()).unwrap();
        }
        (l1, l10, sess.logits.clone())
    };

    // 2. Vulkan on mixed model: token-by-token (lookahead ON & OFF), batched prefill, and verify batch
    let vk_mix_model = Arc::new(
        Qwen4MoeVulkanModel::load(WeightSource::open(&p_mix).unwrap(), 64).unwrap(),
    );
    let (vk_tok_l1, vk_tok_l10, vk_tok_l14) = {
        let mut sess = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&vk_mix_model), 64, 2, true).unwrap();
        let mut l1 = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            sess.forward_token(t, i == 0 || i + 1 == prompt.len()).unwrap();
            if i == 0 { l1 = sess.logits.clone(); }
        }
        let l10 = sess.logits.clone();
        for (i, &t) in verify_toks.iter().enumerate() {
            sess.forward_token(t, i + 1 == verify_toks.len()).unwrap();
        }
        (l1, l10, sess.logits.clone())
    };
    let vk_tok_nola_l10 = {
        let mut sess = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&vk_mix_model), 64, 2, false).unwrap();
        for (i, &t) in prompt.iter().enumerate() {
            sess.forward_token(t, i + 1 == prompt.len()).unwrap();
        }
        sess.logits.clone()
    };
    let (vk_bat_l10, vk_ver_l14) = {
        let mut sess = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&vk_mix_model), 64, 2, true).unwrap();
        sess.prefill_tokens(&prompt).unwrap();
        let l10 = sess.logits.clone();
        let mut ver_logits = Vec::new();
        sess.forward_verify_batch(&verify_toks, &mut ver_logits).unwrap();
        sess.commit_verify(verify_toks.len(), verify_toks.len()).unwrap();
        (l10, ver_logits[verify_toks.len() - 1].clone())
    };

    // 3. Homogeneous Q3_G32 vs permuted exps_map Q3_G32 on Vulkan (decode + batched prefill)
    let run_vk_both = |p: &Path| -> (Vec<f32>, Vec<f32>) {
        let m = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(p).unwrap(), 64).unwrap());
        let mut s1 = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&m), 64, 2, true).unwrap();
        for (i, &t) in prompt.iter().enumerate() {
            s1.forward_token(t, i + 1 == prompt.len()).unwrap();
        }
        let mut s2 = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&m), 64, 2, true).unwrap();
        s2.prefill_tokens(&prompt).unwrap();
        (s1.logits.clone(), s2.logits.clone())
    };
    let (hom_tok, hom_bat) = run_vk_both(&p_hom);
    let (map_tok, map_bat) = run_vk_both(&p_map);

    for p in [p_hom, p_map, p_mix] {
        let _ = std::fs::remove_file(&p);
    }

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };

    let d_tok1_cpu = max_diff(&vk_tok_l1, &cpu_l1);
    let d_tok_cpu = max_diff(&vk_tok_l10, &cpu_l10);
    let d_bat_tok = max_diff(&vk_bat_l10, &vk_tok_l10);
    let d_bat_cpu = max_diff(&vk_bat_l10, &cpu_l10);
    let d_ver_tok = max_diff(&vk_ver_l14, &vk_tok_l14);
    let d_ver_cpu = max_diff(&vk_ver_l14, &cpu_l14);
    let d_la = max_diff(&vk_tok_l10, &vk_tok_nola_l10);
    let l1_scale = cpu_l1.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let l10_scale = cpu_l10.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let l14_scale = cpu_l14.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!(
        "[Synthetic Mixed Qwen4-VK Parity] has_dp4a={} | l1_scale={l1_scale:.3} tok1_vs_cpu={d_tok1_cpu:.6} | l10_scale={l10_scale:.3} tok_vs_cpu={d_tok_cpu:.6} bat_vs_tok={d_bat_tok:.6} bat_vs_cpu={d_bat_cpu:.6} | l14_scale={l14_scale:.3} ver_vs_tok={d_ver_tok:.6} ver_vs_cpu={d_ver_cpu:.6} la_diff={d_la:.6}",
        vk_mix_model.vk.has_dp4a,
    );

    assert!(vk_tok_l10.iter().all(|v| v.is_finite()));
    assert!(vk_bat_l10.iter().all(|v| v.is_finite()));
    assert!(vk_ver_l14.iter().all(|v| v.is_finite()));
    let logit_scale = vk_tok_l10.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(logit_scale > 0.1, "expected non-trivial logit magnitude, got {logit_scale}");
    let tol = (0.05 * logit_scale).max(5e-2);
    assert!(d_tok_cpu < tol, "mixed Vulkan decode vs CPU mismatch: max_diff={d_tok_cpu} tol={tol}");
    assert!(d_bat_tok < tol, "mixed Vulkan batched prefill vs decode mismatch: max_diff={d_bat_tok} tol={tol}");
    assert!(d_bat_cpu < tol, "mixed Vulkan batched prefill vs CPU mismatch: max_diff={d_bat_cpu} tol={tol}");
    assert!(d_ver_tok < tol, "mixed Vulkan verify batch vs decode mismatch: max_diff={d_ver_tok} tol={tol}");
    assert!(d_ver_cpu < tol, "mixed Vulkan verify batch vs CPU mismatch: max_diff={d_ver_cpu} tol={tol}");
    assert_eq!(argmax(&vk_tok_l10), argmax(&cpu_l10), "decode argmax mismatch vs CPU");
    assert_eq!(argmax(&vk_bat_l10), argmax(&vk_tok_l10), "batched prefill argmax mismatch vs decode");
    assert_eq!(argmax(&vk_ver_l14), argmax(&vk_tok_l14), "verify batch argmax mismatch vs decode");
    assert_eq!(vk_tok_l10, vk_tok_nola_l10, "lookahead ON vs OFF must be bit-identical on mixed model");
    assert_eq!(hom_tok, map_tok, "permuted Q3_G32 map decode must match homogeneous bit-for-bit");
    assert_eq!(hom_bat, map_bat, "permuted Q3_G32 map batched prefill must match homogeneous bit-for-bit");
}

#[test]
fn synthetic_qwen4_moe_vk_rotated_lm_head_decode_parity() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{
        fwht_inplace, q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
    };

    let gen_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = 2.0 * (((s >> 33) as f32) / ((1u64 << 31) as f32)) - 1.0;
                u * scale
            })
            .collect()
    };

    let hs = 64usize;
    let hc = 2usize;
    let hc_hs = hs * hc;
    let hc_lr = 32usize;
    let inter = 64usize;
    let n_experts = 4usize;
    let topk = 2usize;
    let vocab = 16usize;

    let cfg = Qwen4MoeConfig {
        vocab_size: vocab,
        hidden_size: hs,
        num_hidden_layers: 1,
        hc_count: hc,
        hc_lowrank: hc_lr,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 64,
        rotary_dim: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers: vec![false],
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
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
        quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.35), r, c)
    };
    let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
        let vals = gen_vec(r * c, seed, 1.0);
        let rs = q4_row_stride_bytes(c);
        let mut out = vec![0u8; r * rs];
        for row in 0..r {
            quantize_row_packed_q4_g32(
                &vals[row * c..(row + 1) * c],
                &mut out[row * rs..(row + 1) * rs],
            );
        }
        out
    };

    let mut lm_w = gen_vec(vocab * hs, 2, 0.5);
    for r in 0..vocab {
        fwht_inplace(&mut lm_w[r * hs..(r + 1) * hs], 6);
    }
    let lm_q4 = quantize_matrix_q4_g32(&lm_w, vocab, hs);

    let path = std::env::temp_dir().join(format!("aegon_vk_q4m_rotlm_{}.aegon", std::process::id()));
    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
        wr.add_tensor_with_flags("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], 6, &lm_q4).unwrap();
        wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
        wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
        wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

        wr.add_tensor("blk.0.hc_attn_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
        wr.add_tensor("blk.0.hc_attn_down_inject.weight", DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, 10)).unwrap();
        wr.add_tensor("blk.0.hc_attn_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 11)).unwrap();
        wr.add_tensor("blk.0.attn_q.weight", DType::Q4G32, &[256, hs as u64], &q4_mat(256, hs, 12)).unwrap();
        wr.add_tensor("blk.0.attn_k.weight", DType::Q4G32, &[64, hs as u64], &q4_mat(64, hs, 13)).unwrap();
        wr.add_tensor("blk.0.attn_v.weight", DType::Q4G32, &[64, hs as u64], &q4_mat(64, hs, 14)).unwrap();
        wr.add_tensor("blk.0.attn_output.weight", DType::Q4G32, &[hs as u64, 128], &q4_mat(hs, 128, 15)).unwrap();
        wr.add_tensor("blk.0.attn_q_norm.weight", DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
        wr.add_tensor("blk.0.attn_k_norm.weight", DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
        wr.add_tensor("blk.0.hc_ffn_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
        wr.add_tensor("blk.0.hc_ffn_down_inject.weight", DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, 16)).unwrap();
        wr.add_tensor("blk.0.hc_ffn_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 17)).unwrap();
        wr.add_tensor("blk.0.ffn_gate_inp.weight", DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, 18, 0.35))).unwrap();
        wr.add_tensor("blk.0.ffn_gate_inp_shexp.weight", DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, 19, 0.2))).unwrap();
        wr.add_tensor("blk.0.ffn_gate_shexp.weight", DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, 20)).unwrap();
        wr.add_tensor("blk.0.ffn_up_shexp.weight", DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, 21)).unwrap();
        wr.add_tensor("blk.0.ffn_down_shexp.weight", DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, 22)).unwrap();

        let stride = ExpertDType::Q4G32.record_bytes(hs, inter);
        let mut blob = Vec::new();
        for e in 0..n_experts {
            let s = 100 + (e as u64) * 3;
            blob.extend_from_slice(&q4_mat(inter, hs, s));
            blob.extend_from_slice(&q4_mat(inter, hs, s + 1));
            blob.extend_from_slice(&q4_mat(hs, inter, s + 2));
        }
        wr.add_tensor(&ExpertDType::Q4G32.tensor_name(0), DType::Q4G32, &[n_experts as u64, stride as u64], &blob).unwrap();
        wr.finish().unwrap();
    }

    let model = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&path).unwrap(), 32).unwrap());
    let _ = std::fs::remove_file(&path);
    assert_eq!(model.lm_chunks[0].mat.had_log2, 6);

    let prompt = [2u32, 5, 7, 3];
    // Cold-cache forward_token hits the async-overlap branch on first misses; subsequent warm steps hit the zero-miss branch.
    let mut s_tok = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 32, 2, false).unwrap();
    let mut tok_logits = Vec::new();
    for &t in &prompt {
        s_tok.forward_token(t, true).unwrap();
        tok_logits.push(s_tok.logits.clone());
    }
    // Reset and run again with warm expert cache so every token takes the zero-miss branch!
    s_tok.reset();
    let mut warm_logits = Vec::new();
    for &t in &prompt {
        s_tok.forward_token(t, true).unwrap();
        warm_logits.push(s_tok.logits.clone());
    }

    // Batched prefill (LogitsMode::LastOnly) + verify batch (LogitsMode::All)
    let mut s_bat = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 32, 2, false).unwrap();
    s_bat.prefill_tokens(&prompt).unwrap();
    let bat_last = s_bat.logits.clone();

    let mut s_ver = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 32, 2, false).unwrap();
    let mut ver_logits = Vec::new();
    s_ver.forward_verify_batch(&prompt, &mut ver_logits).unwrap();

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let d_cold_warm = max_diff(&tok_logits[0], &warm_logits[0]);
    let d_last_bat = max_diff(&tok_logits[prompt.len() - 1], &bat_last);
    let d_last_ver = max_diff(&tok_logits[prompt.len() - 1], &ver_logits[prompt.len() - 1]);
    let d_first_ver = max_diff(&tok_logits[0], &ver_logits[0]);
    assert!(d_cold_warm < 1e-5, "cold vs warm rotated lm_head mismatch: {d_cold_warm}");
    assert!(d_first_ver < 1e-4, "tok0 vs verify rotated lm_head mismatch: {d_first_ver}");
    assert!(d_last_bat < 1e-4, "decode vs prefill rotated lm_head mismatch: {d_last_bat}");
    assert!(d_last_ver < 1e-4, "decode vs verify rotated lm_head mismatch: {d_last_ver}");
    assert_eq!(argmax(&tok_logits[0]), argmax(&ver_logits[0]));
    assert_eq!(argmax(&tok_logits[prompt.len() - 1]), argmax(&bat_last));
}

#[test]
fn synthetic_qwen4_moe_vk_q3_q2_trunk_verify_batch_parity() {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{
        fwht_inplace, q4_row_stride_bytes, quantize_matrix_q2_g32, quantize_matrix_q2_g64,
        quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
    };

    let gen_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = 2.0 * (((s >> 33) as f32) / ((1u64 << 31) as f32)) - 1.0;
                u * scale
            })
            .collect()
    };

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
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let q_mat = |dt: DType, r: usize, c: usize, seed: u64, had: u32| -> Vec<u8> {
        let mut vals = gen_vec(r * c, seed, 0.45);
        if had > 0 {
            for row in 0..r {
                fwht_inplace(&mut vals[row * c..(row + 1) * c], had);
            }
        }
        match dt {
            DType::Q4G32 => quantize_matrix_q4_g32(&vals, r, c),
            DType::Q3G32 => quantize_matrix_q3_g32(&vals, r, c),
            DType::Q2G32 => quantize_matrix_q2_g32(&vals, r, c),
            DType::Q2G64 => quantize_matrix_q2_g64(&vals, r, c),
            _ => unreachable!(),
        }
    };
    let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
        let vals = gen_vec(r * c, seed, 1.0);
        let rs = q4_row_stride_bytes(c);
        let mut out = vec![0u8; r * rs];
        for row in 0..r {
            quantize_row_packed_q4_g32(
                &vals[row * c..(row + 1) * c],
                &mut out[row * rs..(row + 1) * rs],
            );
        }
        out
    };

    let path = std::env::temp_dir().join(format!("aegon_vk_q4m_q32trunk_{}.aegon", std::process::id()));
    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
        wr.add_tensor("output.weight", DType::Q3G32, &[vocab as u64, hs as u64], &q_mat(DType::Q3G32, vocab, hs, 2, 0)).unwrap();
        wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
        wr.add_tensor("output_hc_down.weight", DType::Q2G32, &[hc_lr as u64, hc_hs as u64], &q_mat(DType::Q2G32, hc_lr, hc_hs, 3, 0)).unwrap();
        wr.add_tensor("output_hc_up.weight", DType::Q2G64, &[hc_hs as u64, hc_lr as u64], &q_mat(DType::Q2G64, hc_hs, hc_lr, 4, 0)).unwrap();

        for l in 0..n_layers {
            let p = format!("blk.{l}");
            let s0 = 10 + (l as u64) * 20;
            // Mix Q3G32, Q2G32, Q2G64 across trunk projections, including FWHT had_log2=6 on layer 0.
            let had = if l == 0 { 6u32 } else { 0u32 };
            wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q3G32, &[(hc_lr + hc) as u64, hc_hs as u64], had, &q_mat(DType::Q3G32, hc_lr + hc, hc_hs, s0, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q2G32, &[hc_hs as u64, hc_lr as u64], had, &q_mat(DType::Q2G32, hc_hs, hc_lr, s0 + 1, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q3G32, &[256, hs as u64], had, &q_mat(DType::Q3G32, 256, hs, s0 + 2, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q2G32, &[64, hs as u64], had, &q_mat(DType::Q2G32, 64, hs, s0 + 3, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q2G64, &[64, hs as u64], had, &q_mat(DType::Q2G64, 64, hs, s0 + 4, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q2G64, &[hs as u64, 128], had, &q_mat(DType::Q2G64, hs, 128, s0 + 5, had)).unwrap();
            wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
            wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();

            wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q2G64, &[(hc_lr + hc) as u64, hc_hs as u64], &q_mat(DType::Q2G64, hc_lr + hc, hc_hs, s0 + 6, 0)).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q3G32, &[hc_hs as u64, hc_lr as u64], &q_mat(DType::Q3G32, hc_hs, hc_lr, s0 + 7, 0)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s0 + 8, 0.35))).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s0 + 9, 0.2))).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), DType::Q3G32, &[inter as u64, hs as u64], had, &q_mat(DType::Q3G32, inter, hs, s0 + 10, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), DType::Q2G32, &[inter as u64, hs as u64], had, &q_mat(DType::Q2G32, inter, hs, s0 + 11, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), DType::Q2G64, &[hs as u64, inter as u64], had, &q_mat(DType::Q2G64, hs, inter, s0 + 12, had)).unwrap();

            let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
            let mut blob = Vec::new();
            for e in 0..n_experts {
                let s = 200 + (l as u64) * 50 + (e as u64) * 3;
                blob.extend_from_slice(&q_mat(DType::Q3G32, inter, hs, s, 0));
                blob.extend_from_slice(&q_mat(DType::Q3G32, inter, hs, s + 1, 0));
                blob.extend_from_slice(&q_mat(DType::Q3G32, hs, inter, s + 2, 0));
            }
            wr.add_tensor(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[n_experts as u64, stride as u64], &blob).unwrap();
        }
        wr.finish().unwrap();
    }

    let model = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&path).unwrap(), 64).unwrap());
    let _ = std::fs::remove_file(&path);

    let prompt = [2u32, 5, 7, 3, 11, 4, 9, 6, 13, 8];
    let verify_toks = [10u32, 12, 3, 14];

    // Sequential single-token decode (FP32 GEMV) over prompt + verify tokens
    let mut s_tok = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
    for (i, &t) in prompt.iter().enumerate() {
        s_tok.forward_token(t, i + 1 == prompt.len()).unwrap();
    }
    let tok_prefill_last = s_tok.logits.clone();
    let mut tok_ver_logits = Vec::new();
    for &t in &verify_toks {
        s_tok.forward_token(t, true).unwrap();
        tok_ver_logits.push(s_tok.logits.clone());
    }

    // Speculative verify batch (B=4 < 8) from identical prompt state — must match FP32 decode tightly!
    let mut s_ver = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
    for (i, &t) in prompt.iter().enumerate() {
        s_ver.forward_token(t, i + 1 == prompt.len()).unwrap();
    }
    let mut bat_ver_logits = Vec::new();
    s_ver.forward_verify_batch(&verify_toks, &mut bat_ver_logits).unwrap();
    s_ver.commit_verify(verify_toks.len(), verify_toks.len()).unwrap();

    // Batched prefill (B=10 >= 8) exercises the preserved DP4A prefill path for non-Q4 trunk mats.
    let mut s_pre = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
    s_pre.prefill_tokens(&prompt).unwrap();
    let bat_prefill_last = s_pre.logits.clone();

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let d_pre = max_diff(&bat_prefill_last, &tok_prefill_last);
    let d_ver: f32 = bat_ver_logits
        .iter()
        .zip(tok_ver_logits.iter())
        .map(|(a, b)| max_diff(a, b))
        .fold(0.0f32, f32::max);
    let logit_scale = tok_prefill_last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let pre_tol = (0.10 * logit_scale).max(0.10);
    eprintln!(
        "[Synthetic Q3/Q2 Trunk Parity] has_dp4a={} prefill_diff={d_pre:.7} (tol={pre_tol:.4}) verify_max_diff={d_ver:.7}",
        model.vk.has_dp4a
    );
    assert!(bat_prefill_last.iter().all(|v| v.is_finite()));
    assert!(d_pre < pre_tol, "Q3/Q2 trunk batched prefill vs decode exceeded tolerance: {d_pre} >= {pre_tol}");
    assert!(d_ver < 1e-4, "Q3/Q2 trunk verify batch vs decode drifted (Q8 DP4A leak?): {d_ver}");
    for i in 0..verify_toks.len() {
        assert_eq!(
            argmax(&bat_ver_logits[i]),
            argmax(&tok_ver_logits[i]),
            "verify token {i} argmax mismatch"
        );
    }
}

#[test]
fn qwen4_moe_vk_load_validates_expert_and_topk_bounds() {
    use aegon_core::format::{AegonWriter, ArchId};

    let base_cfg = Qwen4MoeConfig {
        vocab_size: 16,
        hidden_size: 64,
        num_hidden_layers: 1,
        hc_count: 2,
        hc_lowrank: 32,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 64,
        rotary_dim: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers: vec![false],
        indexer_n_heads: 1,
        indexer_head_dim: 32,
        indexer_budget: 64,
        indexer_compress_ratio: 4,
        ssm_conv_kernel: 4,
        ssm_state_size: 32,
        ssm_num_k_heads: 2,
        ssm_num_v_heads: 2,
        ssm_inner_size: 64,
        num_experts: 8,
        num_experts_per_tok: 2,
        moe_intermediate_size: 64,
        shared_expert_intermediate_size: 64,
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
        vocab: (0..16).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..16).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: vec![],
        byte_tokens: [0u32; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
    };
    let tok_bytes = tok.to_bytes();

    let bad_cases = [
        (0usize, 1usize, "num_experts=0"),
        (257, 4, "num_experts=257"),
        (8, 0, "num_experts_per_tok=0"),
        (32, 17, "num_experts_per_tok=17"),
        (4, 5, "num_experts_per_tok=5"),
    ];
    for (i, &(ne, tk, needle)) in bad_cases.iter().enumerate() {
        let mut cfg = base_cfg.clone();
        cfg.num_experts = ne;
        cfg.num_experts_per_tok = tk;
        let p = std::env::temp_dir().join(format!(
            "aegon_vk_q4m_badcfg_{}_{}.aegon",
            std::process::id(),
            i
        ));
        let wr = AegonWriter::create(&p, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok_bytes).unwrap();
        wr.finish().unwrap();
        let err = Qwen4MoeVulkanModel::load(WeightSource::open(&p).unwrap(), 32)
            .err()
            .expect("expected load error for out-of-bounds expert/top_k config");
        let _ = std::fs::remove_file(&p);
        assert!(err.contains(needle), "case ({ne}, {tk}): expected '{needle}' in err '{err}'");
    }
}
