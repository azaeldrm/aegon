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

    {
        let mut s_ver = Qwen4MoeVulkanSession::new(Arc::clone(&model), 1024, 4)
            .expect("create verify session");
        assert!(s_ver.can_speculative_verify(4));
        assert!(s_ver.can_speculative_verify(8));
        assert!(!s_ver.can_speculative_verify(9));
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

            if step_idx == 0 && max_d >= 3 {
                draft_buf.extend_from_slice(&[1, 2, 3]);
            } else if step_idx == 1 && max_d >= 3 && out_toks.len() + 1 < ref_tokens.len() {
                let true_next = ref_tokens[out_toks.len()];
                draft_buf.extend_from_slice(&[true_next, (true_next + 7) % 1000 + 10, 42]);
            } else if step_idx == 2 && max_d >= 3 && out_toks.len() + 2 < ref_tokens.len() {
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
                    let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                    let mut blob = Vec::new();
                    for (wg, wu, wd) in exps {
                        blob.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, wg, wu, wd, hs, inter));
                    }
                    wr.add_tensor_with_flags(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[n_experts as u64, stride as u64], had, &blob).unwrap();
                }
                1 => {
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
    let mut s_tok = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 32, 2, false).unwrap();
    let mut tok_logits = Vec::new();
    for &t in &prompt {
        s_tok.forward_token(t, true).unwrap();
        tok_logits.push(s_tok.logits.clone());
    }
    s_tok.reset();
    let mut warm_logits = Vec::new();
    for &t in &prompt {
        s_tok.forward_token(t, true).unwrap();
        warm_logits.push(s_tok.logits.clone());
    }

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
    let verify_toks_all = [10u32, 12, 3, 14, 7, 1, 9, 5];

    let mut s_tok = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
    for (i, &t) in prompt.iter().enumerate() {
        s_tok.forward_token(t, i + 1 == prompt.len()).unwrap();
    }
    let tok_prefill_last = s_tok.logits.clone();
    let mut tok_ver_logits = Vec::new();
    for &t in &verify_toks_all {
        s_tok.forward_token(t, true).unwrap();
        tok_ver_logits.push(s_tok.logits.clone());
    }

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };

    for b in 1..=8usize {
        let mut s_ver = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
        assert!(s_ver.can_speculative_verify(b));
        for (i, &t) in prompt.iter().enumerate() {
            s_ver.forward_token(t, i + 1 == prompt.len()).unwrap();
        }
        let mut bat_ver_logits = Vec::new();
        s_ver.forward_verify_batch(&verify_toks_all[..b], &mut bat_ver_logits).unwrap();
        s_ver.commit_verify(b, b).unwrap();
        let d_ver: f32 = bat_ver_logits[..b]
            .iter()
            .zip(tok_ver_logits[..b].iter())
            .map(|(a, b)| max_diff(a, b))
            .fold(0.0f32, f32::max);
        assert!(
            d_ver < 1e-4,
            "Q3/Q2 trunk verify B={b} vs decode drifted (Q8 DP4A leak?): {d_ver}"
        );
        for i in 0..b {
            assert_eq!(
                argmax(&bat_ver_logits[i]),
                argmax(&tok_ver_logits[i]),
                "verify B={b} token {i} argmax mismatch"
            );
        }
    }

    let mut s_pre = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
    s_pre.prefill_tokens(&prompt).unwrap();
    let bat_prefill_last = s_pre.logits.clone();

    let d_pre = max_diff(&bat_prefill_last, &tok_prefill_last);
    let logit_scale = tok_prefill_last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let pre_tol = (0.10 * logit_scale).max(0.10);
    eprintln!(
        "[Synthetic Q3/Q2 Trunk Parity B=1..8] has_dp4a={} prefill_diff={d_pre:.7} (tol={pre_tol:.4})",
        model.vk.has_dp4a
    );
    assert!(bat_prefill_last.iter().all(|v| v.is_finite()));
    assert!(d_pre < pre_tol, "Q3/Q2 trunk batched prefill vs decode exceeded tolerance: {d_pre} >= {pre_tol}");
}

#[test]
fn synthetic_qwen4_moe_vk_deltanet_ple_verify_b1_to_b8_and_rollback() {
    use aegon_core::format::{AegonWriter, ArchId, DType, encode_expert_map_entry};
    use aegon_core::quant::{
        q4_row_stride_bytes, quantize_matrix_q2_g64, quantize_matrix_q3_g32,
        quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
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

    let hs = 128usize;
    let hc = 2usize;
    let hc_hs = hs * hc;
    let hc_lr = 64usize;
    let inter = 64usize;
    let n_layers = 2usize;
    let n_experts = 8usize;
    let topk = 4usize;
    let vocab = 16usize;
    let ple_head_dim = 32usize;
    let ple_heads = 2usize;
    let ple_emb_dim = 2 * ple_heads * ple_head_dim;
    let ple_rows = 32usize;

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
        recurrent_layers: vec![true, false],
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
        ple_layers: vec![1],
        ple_ngram_size: 3,
        ple_heads_per_ngram: ple_heads,
        ple_head_dim,
        ple_conv_kernel: 4,
        ple_eos_token_id: 1,
        ple_layer_multipliers: vec![3, 5, 7],
        ple_head_offsets: vec![0, 8, 16, 24],
        ple_head_vocab_sizes: vec![8, 8, 8, 8],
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
        quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.25), r, c)
    };
    let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
        let vals = gen_vec(r * c, seed, 0.7);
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

    let path = std::env::temp_dir().join(format!(
        "aegon_vk_q4m_dn_ple_b8_{}.aegon",
        std::process::id()
    ));
    {
        let mut wr =
            AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes())
                .unwrap();
        wr.add_tensor(
            "token_embd.weight",
            DType::Q4G32,
            &[vocab as u64, hs as u64],
            &rowpacked(vocab, hs, 1),
        )
        .unwrap();
        wr.add_tensor(
            "per_layer_token_embd.weight",
            DType::Q4G32,
            &[ple_rows as u64, ple_head_dim as u64],
            &rowpacked(ple_rows, ple_head_dim, 2),
        )
        .unwrap();
        wr.add_tensor(
            "output.weight",
            DType::Q4G32,
            &[vocab as u64, hs as u64],
            &q4_mat(vocab, hs, 3),
        )
        .unwrap();
        wr.add_tensor(
            "output_hc_norm.weight",
            DType::F32,
            &[hc_hs as u64],
            &f32_bytes(&vec![1.0; hc_hs]),
        )
        .unwrap();
        wr.add_tensor(
            "output_hc_down.weight",
            DType::Q4G32,
            &[hc_lr as u64, hc_hs as u64],
            &q4_mat(hc_lr, hc_hs, 4),
        )
        .unwrap();
        wr.add_tensor(
            "output_hc_up.weight",
            DType::Q4G32,
            &[hc_hs as u64, hc_lr as u64],
            &q4_mat(hc_hs, hc_lr, 5),
        )
        .unwrap();

        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let d_v = cfg.ssm_v_head_dim();
        for l in 0..n_layers {
            let p = format!("blk.{l}");
            let s0 = 30 + (l as u64) * 30;
            if cfg.has_ple(l) {
                wr.add_tensor(
                    &format!("{p}.ple_key.weight"),
                    DType::Q4G32,
                    &[hc_hs as u64, ple_emb_dim as u64],
                    &q4_mat(hc_hs, ple_emb_dim, s0 + 20),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ple_value.weight"),
                    DType::Q4G32,
                    &[hs as u64, ple_emb_dim as u64],
                    &q4_mat(hs, ple_emb_dim, s0 + 21),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ple_norm_key.weight"),
                    DType::F32,
                    &[hc_hs as u64],
                    &f32_bytes(&vec![1.0; hc_hs]),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ple_norm_query.weight"),
                    DType::F32,
                    &[hc_hs as u64],
                    &f32_bytes(&vec![1.0; hc_hs]),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ple_norm_conv.weight"),
                    DType::F32,
                    &[hc_hs as u64],
                    &f32_bytes(&vec![1.0; hc_hs]),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ple_conv1d.weight"),
                    DType::F32,
                    &[(hc_hs * 4) as u64],
                    &f32_bytes(&gen_vec(hc_hs * 4, s0 + 22, 0.2)),
                )
                .unwrap();
            }
            wr.add_tensor(
                &format!("{p}.hc_attn_norm.weight"),
                DType::F32,
                &[hc_hs as u64],
                &f32_bytes(&vec![1.0; hc_hs]),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.hc_attn_down_inject.weight"),
                DType::Q4G32,
                &[(hc_lr + hc) as u64, hc_hs as u64],
                &q4_mat(hc_lr + hc, hc_hs, s0),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.hc_attn_up.weight"),
                DType::Q4G32,
                &[hc_hs as u64, hc_lr as u64],
                &q4_mat(hc_hs, hc_lr, s0 + 1),
            )
            .unwrap();

            if cfg.is_recurrent(l) {
                wr.add_tensor(
                    &format!("{p}.attn_qkv_gate.weight"),
                    DType::Q4G32,
                    &[(qkv_dim + inner) as u64, hs as u64],
                    &q4_mat(qkv_dim + inner, hs, s0 + 2),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ssm_beta_alpha.weight"),
                    DType::F32,
                    &[(2 * cfg.ssm_num_v_heads * hs) as u64],
                    &f32_bytes(&gen_vec(2 * cfg.ssm_num_v_heads * hs, s0 + 3, 0.1)),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ssm_out.weight"),
                    DType::Q4G32,
                    &[hs as u64, inner as u64],
                    &q4_mat(hs, inner, s0 + 4),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ssm_conv1d.weight"),
                    DType::F32,
                    &[(qkv_dim * 4) as u64],
                    &f32_bytes(&gen_vec(qkv_dim * 4, s0 + 5, 0.2)),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ssm_a"),
                    DType::F32,
                    &[cfg.ssm_num_v_heads as u64],
                    &f32_bytes(&vec![-0.4; cfg.ssm_num_v_heads]),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ssm_dt.bias"),
                    DType::F32,
                    &[cfg.ssm_num_v_heads as u64],
                    &f32_bytes(&vec![0.1; cfg.ssm_num_v_heads]),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.ssm_norm.weight"),
                    DType::F32,
                    &[d_v as u64],
                    &f32_bytes(&vec![1.0; d_v]),
                )
                .unwrap();
            } else {
                wr.add_tensor(
                    &format!("{p}.attn_q.weight"),
                    DType::Q4G32,
                    &[256, hs as u64],
                    &q4_mat(256, hs, s0 + 2),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.attn_k.weight"),
                    DType::Q4G32,
                    &[64, hs as u64],
                    &q4_mat(64, hs, s0 + 3),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.attn_v.weight"),
                    DType::Q4G32,
                    &[64, hs as u64],
                    &q4_mat(64, hs, s0 + 4),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.attn_output.weight"),
                    DType::Q4G32,
                    &[hs as u64, 128],
                    &q4_mat(hs, 128, s0 + 5),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.attn_q_norm.weight"),
                    DType::F32,
                    &[64],
                    &f32_bytes(&vec![1.0; 64]),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.attn_k_norm.weight"),
                    DType::F32,
                    &[64],
                    &f32_bytes(&vec![1.0; 64]),
                )
                .unwrap();
            }

            wr.add_tensor(
                &format!("{p}.hc_ffn_norm.weight"),
                DType::F32,
                &[hc_hs as u64],
                &f32_bytes(&vec![1.0; hc_hs]),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.hc_ffn_down_inject.weight"),
                DType::Q4G32,
                &[(hc_lr + hc) as u64, hc_hs as u64],
                &q4_mat(hc_lr + hc, hc_hs, s0 + 6),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.hc_ffn_up.weight"),
                DType::Q4G32,
                &[hc_hs as u64, hc_lr as u64],
                &q4_mat(hc_hs, hc_lr, s0 + 7),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ffn_gate_inp.weight"),
                DType::F32,
                &[(n_experts * hs) as u64],
                &f32_bytes(&gen_vec(n_experts * hs, s0 + 8, 0.3)),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ffn_gate_inp_shexp.weight"),
                DType::F32,
                &[hs as u64],
                &f32_bytes(&gen_vec(hs, s0 + 9, 0.2)),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ffn_gate_shexp.weight"),
                DType::Q4G32,
                &[inter as u64, hs as u64],
                &q4_mat(inter, hs, s0 + 10),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ffn_up_shexp.weight"),
                DType::Q4G32,
                &[inter as u64, hs as u64],
                &q4_mat(inter, hs, s0 + 11),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ffn_down_shexp.weight"),
                DType::Q4G32,
                &[hs as u64, inter as u64],
                &q4_mat(hs, inter, s0 + 12),
            )
            .unwrap();

            let s2 = ExpertDType::Q2G64.record_bytes(hs, inter);
            let s3 = ExpertDType::Q3G32.record_bytes(hs, inter);
            let mut b2 = Vec::new();
            let mut b3 = Vec::new();
            let mut map_u16 = Vec::with_capacity(n_experts);
            let mut i2 = 0usize;
            let mut i3 = 0usize;
            for e in 0..n_experts {
                let s = 400 + (l as u64) * 50 + (e as u64) * 3;
                if e % 2 == 0 {
                    b2.extend_from_slice(&quantize_matrix_q2_g64(&gen_vec(inter * hs, s, 0.25), inter, hs));
                    b2.extend_from_slice(&quantize_matrix_q2_g64(&gen_vec(inter * hs, s + 1, 0.25), inter, hs));
                    b2.extend_from_slice(&quantize_matrix_q2_g64(&gen_vec(hs * inter, s + 2, 0.25), hs, inter));
                    map_u16.push(encode_expert_map_entry(ExpertDType::Q2G64, i2).unwrap());
                    i2 += 1;
                } else {
                    b3.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(inter * hs, s, 0.25), inter, hs));
                    b3.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(inter * hs, s + 1, 0.25), inter, hs));
                    b3.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(hs * inter, s + 2, 0.25), hs, inter));
                    map_u16.push(encode_expert_map_entry(ExpertDType::Q3G32, i3).unwrap());
                    i3 += 1;
                }
            }
            let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            wr.add_tensor(&ExpertDType::Q2G64.tensor_name(l), DType::Q2G64, &[i2 as u64, s2 as u64], &b2).unwrap();
            wr.add_tensor(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[i3 as u64, s3 as u64], &b3).unwrap();
            wr.add_tensor(&format!("{p}.exps_map"), DType::U16, &[n_experts as u64], &map_bytes).unwrap();
        }
        wr.finish().unwrap();
    }

    let cpu_model = Arc::new(aegon_cpu::qwen4_moe::Qwen4MoeCpuModel::load(WeightSource::open(&path).unwrap()).unwrap());
    let model = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&path).unwrap(), 64).unwrap());
    let _ = std::fs::remove_file(&path);

    let prompt = [2u32, 5, 7, 3];
    let batch8 = [10u32, 12, 1, 14, 7, 4, 9, 5];
    let follow_tok = 11u32;

    let mut s_ref = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
    assert!(s_ref.supports_aux_hidden());
    assert!(s_ref.verify_aux_hidden(0).is_empty());
    assert!(s_ref.verify_aux_hidden_device().is_none());
    assert!(s_ref.set_aux_hidden_layers(&[3]).is_err());
    assert!(s_ref.set_aux_hidden_layers(&[1, 1]).is_err());
    s_ref.set_aux_hidden_layers(&[0, 1, 2]).unwrap();
    assert_eq!(s_ref.aux_hidden_layers(), &[0, 1, 2]);
    let mut ref_prompt_taps = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        s_ref.forward_token(t, i + 1 == prompt.len()).unwrap();
        ref_prompt_taps.extend_from_slice(s_ref.verify_aux_hidden(0));
    }
    let mut ref_logits = Vec::new();
    let mut ref_batch_taps = Vec::new();
    for &t in &batch8 {
        s_ref.forward_token(t, true).unwrap();
        ref_logits.push(s_ref.logits.clone());
        ref_batch_taps.push(s_ref.verify_aux_hidden(0).to_vec());
    }

    let mut s_cpu = aegon_cpu::qwen4_moe::Qwen4MoeCpuSession::new(cpu_model, 64, 2);
    s_cpu.set_aux_hidden_layers(&[0, 1, 2]).unwrap();
    for (i, &t) in prompt.iter().enumerate() {
        s_cpu.forward_token(t, i + 1 == prompt.len()).unwrap();
    }
    for (t_idx, &t) in batch8.iter().enumerate() {
        s_cpu.forward_token(t, true).unwrap();
        let cpu_tap = s_cpu.verify_aux_hidden(0);
        let vk_tap = &ref_batch_taps[t_idx];
        let max_d = vk_tap
            .iter()
            .zip(cpu_tap.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale = cpu_tap.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let dot: f64 = vk_tap.iter().zip(cpu_tap.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let na: f64 = vk_tap.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb: f64 = cpu_tap.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb).max(1e-12);
        let tol = (0.05 * scale).max(5e-2);
        assert!(
            max_d < tol && cos > 0.999,
            "Vulkan vs CPU Qwen4 aux tap parity tok={t_idx} max_diff={max_d} tol={tol} cos={cos:.6}"
        );
    }

    for b in 1..=8usize {
        let mut s_ver = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
        assert!(s_ver.can_speculative_verify(b));
        s_ver.set_aux_hidden_layers(&[0, 1, 2]).unwrap();
        for (i, &t) in prompt.iter().enumerate() {
            s_ver.forward_token(t, i + 1 == prompt.len()).unwrap();
        }
        let mut ver_logits = Vec::new();
        s_ver.forward_verify_batch(&batch8[..b], &mut ver_logits).unwrap();
        let dev_view = s_ver.verify_aux_hidden_device().expect("verify_aux_hidden_device");
        assert_eq!(dev_view.rows, b);
        assert_eq!(dev_view.row_stride_bytes, 3 * hs * 4);
        assert_eq!(dev_view.dtype, AuxHiddenDtype::F32);
        for t in 0..b {
            let max_d = ver_logits[t]
                .iter()
                .zip(ref_logits[t].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d < 1e-4,
                "Vulkan DeltaNet+PLE verify B={b} tok={t} max_diff={max_d}"
            );
            assert_eq!(argmax(&ver_logits[t]), argmax(&ref_logits[t]));
            let tap_d = s_ver
                .verify_aux_hidden(t)
                .iter()
                .zip(ref_batch_taps[t].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                tap_d < 1e-4,
                "Vulkan DeltaNet+PLE verify B={b} aux tap tok={t} max_diff={tap_d}"
            );
        }
        s_ver.commit_verify(b, b).unwrap();
    }

    {
        struct VkRecSink {
            host_data: Vec<f32>,
            dev_chunks: usize,
            prefer_dev: bool,
        }
        impl AuxHiddenSink for VkRecSink {
            fn prefers_device_buffer(&self) -> bool {
                self.prefer_dev
            }
            fn on_aux_chunk(
                &mut self,
                _start_pos: usize,
                count: usize,
                chunk: AuxHiddenChunk<'_>,
            ) -> Result<(), String> {
                match chunk {
                    AuxHiddenChunk::HostF32(s) => {
                        self.host_data.extend_from_slice(s);
                        Ok(())
                    }
                    AuxHiddenChunk::DeviceBuffer { handle, dtype, .. } => {
                        assert_ne!(handle, 0);
                        assert_eq!(dtype, AuxHiddenDtype::F32);
                        self.dev_chunks += count;
                        Ok(())
                    }
                }
            }
        }

        let mut s_pre = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
        let mut host_sink = VkRecSink { host_data: Vec::new(), dev_chunks: 0, prefer_dev: false };
        assert!(s_pre.prefill_tokens_with_aux(&prompt, Some(&mut host_sink)).is_err());
        s_pre.set_aux_hidden_layers(&[0, 1, 2]).unwrap();
        s_pre.prefill_tokens_with_aux(&prompt, Some(&mut host_sink)).unwrap();
        assert_eq!(host_sink.host_data.len(), ref_prompt_taps.len());
        let max_pre_tap_d = host_sink
            .host_data
            .iter()
            .zip(ref_prompt_taps.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_pre_tap_d < 1e-4, "Vulkan prefill aux tap max_diff={max_pre_tap_d}");

        s_pre.reset();
        let mut dev_sink = VkRecSink { host_data: Vec::new(), dev_chunks: 0, prefer_dev: true };
        s_pre.prefill_tokens_with_aux(&prompt, Some(&mut dev_sink)).unwrap();
        assert_eq!(dev_sink.dev_chunks, prompt.len());

        s_pre.set_aux_hidden_layers(&[]).unwrap();
        assert!(s_pre.aux_hidden_layers().is_empty());
        assert!(s_pre.verify_aux_hidden(0).is_empty());
        assert!(s_pre.verify_aux_hidden_device().is_none());
    }

    for keep in 1..=8usize {
        let mut s_cl = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
        for &t in &prompt {
            s_cl.forward_token(t, false).unwrap();
        }
        for &t in &batch8[..keep] {
            s_cl.forward_token(t, false).unwrap();
        }
        s_cl.forward_token(follow_tok, true).unwrap();

        let mut s_rb = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
        for &t in &prompt {
            s_rb.forward_token(t, false).unwrap();
        }
        let mut ver_logits = Vec::new();
        s_rb.forward_verify_batch(&batch8, &mut ver_logits).unwrap();
        s_rb.commit_verify(8, keep).unwrap();
        assert_eq!(s_rb.pos, prompt.len() + keep);
        s_rb.forward_token(follow_tok, true).unwrap();

        let max_d = s_rb
            .logits
            .iter()
            .zip(s_cl.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_d < 1e-4,
            "Vulkan DeltaNet+PLE B=8 rollback keep={keep} continuation max_diff={max_d}"
        );
        assert_eq!(argmax(&s_rb.logits), argmax(&s_cl.logits));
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

#[test]
fn qwen4_moe_vk_real_35b_verify_b8_and_aux_taps_e2e() {
    let model_path = match std::env::var("AEGON_QWEN4_MODEL") {
        Ok(p) if !p.trim().is_empty() && Path::new(&p).exists() => p,
        _ => {
            eprintln!("skipping qwen4_moe_vk_real_35b_verify_b8_and_aux_taps_e2e: AEGON_QWEN4_MODEL unset");
            return;
        }
    };
    let ws = WeightSource::open(Path::new(&model_path)).expect("open Qwen4-35B pack");
    let model = Arc::new(Qwen4MoeVulkanModel::load(ws, 512).expect("load Qwen4-35B VK"));
    let prompt_ids = model.tokenizer.encode(
        "<|im_start|>user\nExplain speculative decoding in one short paragraph.<|im_end|>\n<|im_start|>assistant\n",
        false,
    );
    let n_layers = model.cfg.num_hidden_layers;
    let tap_ids = [0usize, 20, 24, 35, 39, n_layers];

    let mut s_ref = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 512, 4, false)
        .expect("ref session");
    s_ref.set_aux_hidden_layers(&tap_ids).expect("set ref taps");
    for (i, &t) in prompt_ids.iter().enumerate() {
        s_ref.forward_token(t, i + 1 == prompt_ids.len()).expect("ref prompt");
    }
    let mut seq_toks = Vec::with_capacity(9);
    let mut cur = argmax(&s_ref.logits) as u32;
    seq_toks.push(cur);
    let mut ref_logits = Vec::with_capacity(8);
    let mut ref_taps = Vec::with_capacity(8);
    for _ in 0..8 {
        s_ref.forward_token(cur, true).expect("ref decode");
        ref_logits.push(s_ref.logits.clone());
        ref_taps.push(s_ref.verify_aux_hidden(0).to_vec());
        cur = argmax(&s_ref.logits) as u32;
        seq_toks.push(cur);
    }

    let batch8: Vec<u32> = seq_toks[..8].to_vec();
    let mut s_ver = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 512, 4, false)
        .expect("ver session");
    assert!(s_ver.can_speculative_verify(8));
    assert!(!s_ver.can_speculative_verify(9));
    s_ver.set_aux_hidden_layers(&tap_ids).expect("set ver taps");
    for (i, &t) in prompt_ids.iter().enumerate() {
        s_ver.forward_token(t, i + 1 == prompt_ids.len()).expect("ver prompt");
    }
    let mut ver_logits = Vec::new();
    s_ver.forward_verify_batch(&batch8, &mut ver_logits).expect("verify B=8");
    let view = s_ver.verify_aux_hidden_device().expect("device tap view");
    assert_eq!(view.rows, 8);
    assert_eq!(view.row_stride_bytes, tap_ids.len() * model.cfg.hidden_size * 4);

    let mut worst_logit_d = 0.0f32;
    let mut worst_tap_d = 0.0f32;
    for t in 0..8 {
        let ld = ver_logits[t]
            .iter()
            .zip(ref_logits[t].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let td = s_ver
            .verify_aux_hidden(t)
            .iter()
            .zip(ref_taps[t].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        worst_logit_d = worst_logit_d.max(ld);
        worst_tap_d = worst_tap_d.max(td);
        assert_eq!(
            argmax(&ver_logits[t]),
            argmax(&ref_logits[t]),
            "Real 35B B=8 verify argmax mismatch at row {t} (max_diff={ld})"
        );
        assert!(ld < 1e-2, "Real 35B B=8 verify logit diff too high at row {t}: {ld}");
        assert!(td < 1e-2, "Real 35B B=8 verify tap diff too high at row {t}: {td}");
    }
    eprintln!(
        "[Real 35B VK Verify B=8] 8/8 argmax exact | worst_logit_diff={worst_logit_d:.6} | worst_tap_diff={worst_tap_d:.6} | taps={tap_ids:?}"
    );

    s_ver.commit_verify(8, 4).expect("rollback keep=4");
    s_ver.forward_token(batch8[4], true).expect("continue after rollback keep=4");
    let rb_d = s_ver
        .logits
        .iter()
        .zip(ref_logits[4].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(argmax(&s_ver.logits), argmax(&ref_logits[4]), "Real 35B B=8 rollback keep=4 argmax mismatch (diff={rb_d})");
    assert!(rb_d < 1e-2, "Real 35B B=8 rollback keep=4 logit diff too high: {rb_d}");
    eprintln!("[Real 35B VK Rollback keep=4] argmax exact | max_diff={rb_d:.6}");
}

fn read_vk_f32(vk: &VkContext, buf: &VkBuf, f32_off: u32, len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    if !buf.mapped.is_null() {
        let mut out = vec![0.0f32; len];
        // SAFETY: `buf` is host-visible and holds at least `(f32_off + len) * 4` bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                (buf.mapped as *const f32).add(f32_off as usize),
                out.as_mut_ptr(),
                len,
            );
        }
        return out;
    }
    let tmp = vk.alloc_buffer(len * 4, true).expect("alloc readback tmp");
    vk.begin_batch().expect("begin readback");
    vk.cmd_copy(buf, f32_off as usize * 4, &tmp, 0, len * 4);
    vk.submit_and_wait().expect("submit readback");
    let mut out = vec![0.0f32; len];
    // SAFETY: `tmp` is host-visible and holds `len` f32s copied by GPU.
    unsafe {
        ptr::copy_nonoverlapping(tmp.mapped as *const f32, out.as_mut_ptr(), len);
    }
    vk.free_buffer(tmp);
    out
}

fn read_vk_bytes(vk: &VkContext, buf: &VkBuf, byte_off: usize, len: usize) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    if !buf.mapped.is_null() {
        let mut out = vec![0u8; len];
        // SAFETY: `buf` is host-visible and holds at least `byte_off + len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(buf.mapped.add(byte_off), out.as_mut_ptr(), len);
        }
        return out;
    }
    let tmp = vk.alloc_buffer(len, true).expect("alloc byte readback tmp");
    vk.begin_batch().expect("begin byte readback");
    vk.cmd_copy(buf, byte_off, &tmp, 0, len);
    vk.submit_and_wait().expect("submit byte readback");
    let mut out = vec![0u8; len];
    // SAFETY: `tmp` is host-visible and holds `len` bytes copied by GPU.
    unsafe {
        ptr::copy_nonoverlapping(tmp.mapped, out.as_mut_ptr(), len);
    }
    vk.free_buffer(tmp);
    out
}

fn diff_f32_bits(a: &[f32], b: &[f32]) -> (usize, f32, usize) {
    assert_eq!(a.len(), b.len());
    let mut diff_cnt = 0usize;
    let mut max_d = 0.0f32;
    let mut first_idx = usize::MAX;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x.to_bits() != y.to_bits() {
            if first_idx == usize::MAX {
                first_idx = i;
            }
            diff_cnt += 1;
            max_d = max_d.max((x - y).abs());
        }
    }
    (diff_cnt, max_d, first_idx)
}

#[derive(PartialEq, Eq)]
struct LiveStateSnapshot {
    pos: usize,
    state_bytes: Vec<u8>,
    kv_bytes: Vec<Vec<u8>>,
    ple_prev: Option<[u32; 2]>,
    ple_ring: Option<usize>,
    ple_hist_bits: Option<Vec<u32>>,
}

fn capture_live_state(sess: &Qwen4MoeVulkanSession) -> LiveStateSnapshot {
    let model = &sess.model;
    let cfg = &model.cfg;
    let vk = &model.vk;
    let state_bytes = if model.state_total_f32 > 0 {
        read_vk_bytes(vk, &sess.state_buf, 0, model.state_total_f32 * 4)
    } else {
        Vec::new()
    };
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let q8_bytes = sess.pos * kv_dim;
    let sc_bytes = sess.pos * (kv_dim / 32) * 2;
    let mut kv_bytes = Vec::new();
    for layer in &model.layers {
        if let VkQwen4Spec::FullAttn {
            kv_buf_idx,
            kv_k_q8,
            kv_k_sc,
            kv_v_q8,
            kv_v_sc,
            ..
        } = &layer.spec
        {
            let kb = &sess.kv_bufs[*kv_buf_idx];
            kv_bytes.push(read_vk_bytes(vk, kb, *kv_k_q8 as usize * 4, q8_bytes));
            kv_bytes.push(read_vk_bytes(vk, kb, *kv_k_sc as usize * 4, sc_bytes));
            kv_bytes.push(read_vk_bytes(vk, kb, *kv_v_q8 as usize * 4, q8_bytes));
            kv_bytes.push(read_vk_bytes(vk, kb, *kv_v_sc as usize * 4, sc_bytes));
        }
    }
    let (ple_prev, ple_ring, ple_hist_bits) = if let Some(st) = &sess.ple_state {
        (
            Some(st.prev_tokens),
            Some(st.ring_pos),
            Some(st.conv_hist.iter().map(|v| v.to_bits()).collect()),
        )
    } else {
        (None, None, None)
    };
    LiveStateSnapshot {
        pos: sess.pos,
        state_bytes,
        kv_bytes,
        ple_prev,
        ple_ring,
        ple_hist_bits,
    }
}

fn assert_state_bit_exact(a: &LiveStateSnapshot, b: &LiveStateSnapshot, ctx: &str) {
    assert_eq!(a.pos, b.pos, "{ctx}: pos mismatch");
    if a.state_bytes != b.state_bytes {
        let mut diffs = 0usize;
        let mut first = 0usize;
        for (i, (x, y)) in a.state_bytes.chunks_exact(4).zip(b.state_bytes.chunks_exact(4)).enumerate() {
            if x != y {
                if diffs == 0 {
                    first = i;
                }
                diffs += 1;
            }
        }
        panic!(
            "{ctx}: DeltaNet state_buf mismatch ({diffs} f32s differ, first at f32 #{first})"
        );
    }
    assert_eq!(a.kv_bytes.len(), b.kv_bytes.len(), "{ctx}: kv buffer count mismatch");
    for (idx, (ka, kb)) in a.kv_bytes.iter().zip(b.kv_bytes.iter()).enumerate() {
        assert_eq!(ka, kb, "{ctx}: KV slice #{idx} bit mismatch");
    }
    assert_eq!(a.ple_prev, b.ple_prev, "{ctx}: PLE prev_tokens mismatch");
    assert_eq!(a.ple_ring, b.ple_ring, "{ctx}: PLE ring_pos mismatch");
    assert_eq!(a.ple_hist_bits, b.ple_hist_bits, "{ctx}: PLE conv_hist bit mismatch");
}

fn check_mat_gemv_vs_batch(
    vk: &VkContext,
    ws: &BatchWorkspace,
    slab: &VkBuf,
    mat: MatSlice,
    x_buf: &VkBuf,
    x_f32_off: u32,
    b_u: u32,
    label: &str,
) {
    let x_vec = read_vk_f32(vk, x_buf, x_f32_off, mat.cols as usize);
    let mut x_batch = Vec::with_capacity(b_u as usize * mat.cols as usize);
    for t in 0..b_u as usize {
        for (i, &v) in x_vec.iter().enumerate() {
            x_batch.push(if t == 0 { v } else { v * (0.5 + 0.1 * t as f32) + 0.01 * ((i & 7) as f32) });
        }
    }
    let tmp_x = vk.alloc_buffer(x_batch.len() * 4, true).unwrap();
    // SAFETY: `tmp_x` is host-visible and holds `x_batch.len()` f32s.
    unsafe {
        ptr::copy_nonoverlapping(x_batch.as_ptr() as *const u8, tmp_x.mapped, x_batch.len() * 4);
    }
    let out_s = vk.alloc_buffer(mat.rows as usize * 4, true).unwrap();
    let out_b = vk.alloc_buffer(b_u as usize * mat.rows as usize * 4, true).unwrap();
    vk.begin_batch().unwrap();
    vk.cmd_copy(&tmp_x, 0, &ws.act_buf, ws.off_h_streams as usize * 4, x_batch.len() * 4);
    vk.barrier_transfer();
    let sx = if mat.had_log2 > 0 {
        vk.cmd_fwht(&ws.act_buf, &ws.act_buf, ws.off_h_streams, ws.off_rot, mat.cols, mat.had_log2).unwrap();
        vk.barrier();
        ws.off_rot
    } else {
        ws.off_h_streams
    };
    vk.dispatch_mat_gemv(slab, &mat, None, &ws.act_buf, &out_s, sx / 4, 0, 1.0, 0).unwrap();
    vk.barrier();
    let bx = Qwen4MoeVulkanSession::prepare_trunk_batch_input(vk, ws, ws.off_h_streams, mat.cols, b_u, &[&mat], true).unwrap();
    Qwen4MoeVulkanSession::dispatch_mat_gemm_batch(vk, ws, slab, mat, bx, &out_b, 0, b_u, mat.rows, true).unwrap();
    vk.submit_and_wait().unwrap();
    let ys = read_vk_f32(vk, &out_s, 0, mat.rows as usize);
    let yb = read_vk_f32(vk, &out_b, 0, mat.rows as usize);
    let (dc, md, fi) = diff_f32_bits(&ys, &yb);
    eprintln!(
        "  [iso mat] {label:<22} kind={:?} {}x{} had={} -> diff_bits={dc}/{} max_abs={md:.6e} first={fi}",
        mat.kind, mat.rows, mat.cols, mat.had_log2, ys.len()
    );
    vk.free_buffer(out_b);
    vk.free_buffer(out_s);
    vk.free_buffer(tmp_x);
}

#[test]
fn synthetic_qwen4_moe_vk_verify_bit_exact_b1_to_b8_and_rollback() {
    use aegon_core::format::{AegonWriter, ArchId, DType, encode_expert_map_entry};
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

    let hs = 128usize;
    let hc = 2usize;
    let hc_hs = hs * hc;
    let hc_lr = 64usize;
    let inter = 128usize;
    let n_layers = 4usize;
    let n_experts = 4usize;
    let topk = 2usize;
    let vocab = 32usize;
    let ple_h_per = 2usize;
    let ple_h_dim = 32usize;
    let ple_emb_dim = 2 * ple_h_per * ple_h_dim;
    let ple_vocab = 64usize;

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
        recurrent_layers: vec![true, false, true, false],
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
        ple_layers: vec![1],
        ple_ngram_size: 3,
        ple_heads_per_ngram: ple_h_per,
        ple_head_dim: ple_h_dim,
        ple_conv_kernel: 4,
        ple_eos_token_id: 1,
        ple_layer_multipliers: vec![1315423911, 2654435761, 2246822519],
        ple_head_offsets: vec![0, 16, 32, 48],
        ple_head_vocab_sizes: vec![16, 16, 16, 16],
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
    };
    let tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: vec![],
        byte_tokens: [0u8 as u32; 256],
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
        let vals = gen_vec(r * c, seed, 0.8);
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

    let path = std::env::temp_dir().join(format!("aegon_vk_q4m_bitexact_{}.aegon", std::process::id()));
    {
        let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
        wr.add_tensor("per_layer_token_embd.weight", DType::Q4G32, &[ple_vocab as u64, ple_h_dim as u64], &rowpacked(ple_vocab, ple_h_dim, 2)).unwrap();
        wr.add_tensor_with_flags("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], 6, &q_mat(DType::Q4G32, vocab, hs, 3, 6)).unwrap();
        wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
        wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q_mat(DType::Q4G32, hc_lr, hc_hs, 4, 0)).unwrap();
        wr.add_tensor("output_hc_up.weight", DType::Q3G32, &[hc_hs as u64, hc_lr as u64], &q_mat(DType::Q3G32, hc_hs, hc_lr, 5, 0)).unwrap();

        let sh_dts = [DType::Q3G32, DType::Q4G32, DType::Q2G64, DType::Q2G32];
        for l in 0..n_layers {
            let p = format!("blk.{l}");
            let s0 = 100 + (l as u64) * 40;
            let had = if l % 2 == 0 { 6u32 } else { 0u32 };
            let sh_dt = sh_dts[l];
            if l == 1 {
                wr.add_tensor(&format!("{p}.ple_key.weight"), DType::Q4G32, &[hc_hs as u64, ple_emb_dim as u64], &q_mat(DType::Q4G32, hc_hs, ple_emb_dim, s0 + 30, 0)).unwrap();
                wr.add_tensor(&format!("{p}.ple_value.weight"), DType::Q4G32, &[hs as u64, ple_emb_dim as u64], &q_mat(DType::Q4G32, hs, ple_emb_dim, s0 + 31, 0)).unwrap();
                wr.add_tensor(&format!("{p}.ple_norm_key.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.ple_norm_query.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.ple_norm_conv.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.ple_conv1d.weight"), DType::F32, &[hc_hs as u64, 4], &f32_bytes(&gen_vec(hc_hs * 4, s0 + 32, 0.25))).unwrap();
            }
            wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q3G32, &[(hc_lr + hc) as u64, hc_hs as u64], had, &q_mat(DType::Q3G32, hc_lr + hc, hc_hs, s0, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], had, &q_mat(DType::Q4G32, hc_hs, hc_lr, s0 + 1, had)).unwrap();
            if cfg.is_recurrent(l) {
                let qkv_dim = cfg.ssm_qkv_dim();
                let inner = cfg.ssm_inner_size;
                let n_vh = cfg.ssm_num_v_heads;
                wr.add_tensor_with_flags(&format!("{p}.attn_qkv_gate.weight"), DType::Q3G32, &[(qkv_dim + inner) as u64, hs as u64], had, &q_mat(DType::Q3G32, qkv_dim + inner, hs, s0 + 2, had)).unwrap();
                wr.add_tensor(&format!("{p}.ssm_beta_alpha.weight"), DType::F32, &[(2 * n_vh) as u64, hs as u64], &f32_bytes(&gen_vec(2 * n_vh * hs, s0 + 3, 0.25))).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.ssm_out.weight"), DType::Q2G64, &[hs as u64, inner as u64], had, &q_mat(DType::Q2G64, hs, inner, s0 + 4, had)).unwrap();
                wr.add_tensor(&format!("{p}.ssm_conv1d.weight"), DType::F32, &[qkv_dim as u64, 4], &f32_bytes(&gen_vec(qkv_dim * 4, s0 + 5, 0.25))).unwrap();
                wr.add_tensor(&format!("{p}.ssm_a"), DType::F32, &[n_vh as u64], &f32_bytes(&vec![-0.5; n_vh])).unwrap();
                wr.add_tensor(&format!("{p}.ssm_dt.bias"), DType::F32, &[n_vh as u64], &f32_bytes(&vec![0.1; n_vh])).unwrap();
                wr.add_tensor(&format!("{p}.ssm_norm.weight"), DType::F32, &[cfg.ssm_v_head_dim() as u64], &f32_bytes(&vec![1.0; cfg.ssm_v_head_dim()])).unwrap();
            } else {
                wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q3G32, &[256, hs as u64], had, &q_mat(DType::Q3G32, 256, hs, s0 + 2, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q2G32, &[64, hs as u64], had, &q_mat(DType::Q2G32, 64, hs, s0 + 3, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q2G64, &[64, hs as u64], had, &q_mat(DType::Q2G64, 64, hs, s0 + 4, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q3G32, &[hs as u64, 128], had, &q_mat(DType::Q3G32, hs, 128, s0 + 5, had)).unwrap();
                wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
                wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
            }
            wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q_mat(DType::Q4G32, hc_lr + hc, hc_hs, s0 + 6, 0)).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q3G32, &[hc_hs as u64, hc_lr as u64], &q_mat(DType::Q3G32, hc_hs, hc_lr, s0 + 7, 0)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s0 + 8, 0.35))).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s0 + 9, 0.2))).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), sh_dt, &[inter as u64, hs as u64], had, &q_mat(sh_dt, inter, hs, s0 + 10, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), sh_dt, &[inter as u64, hs as u64], had, &q_mat(sh_dt, inter, hs, s0 + 11, had)).unwrap();
            wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), sh_dt, &[hs as u64, inter as u64], had, &q_mat(sh_dt, hs, inter, s0 + 12, had)).unwrap();

            let s2 = ExpertDType::Q2G64.record_bytes(hs, inter);
            let s3 = ExpertDType::Q3G32.record_bytes(hs, inter);
            let mut b2 = Vec::new();
            let mut b3 = Vec::new();
            let mut map_u16 = Vec::new();
            let (mut i2, mut i3) = (0usize, 0usize);
            for e in 0..n_experts {
                let s = 500 + (l as u64) * 50 + (e as u64) * 3;
                if e % 2 == 0 {
                    b2.extend_from_slice(&q_mat(DType::Q2G64, inter, hs, s, 0));
                    b2.extend_from_slice(&q_mat(DType::Q2G64, inter, hs, s + 1, 0));
                    b2.extend_from_slice(&q_mat(DType::Q2G64, hs, inter, s + 2, 0));
                    map_u16.push(encode_expert_map_entry(ExpertDType::Q2G64, i2).unwrap());
                    i2 += 1;
                } else {
                    b3.extend_from_slice(&q_mat(DType::Q3G32, inter, hs, s, 0));
                    b3.extend_from_slice(&q_mat(DType::Q3G32, inter, hs, s + 1, 0));
                    b3.extend_from_slice(&q_mat(DType::Q3G32, hs, inter, s + 2, 0));
                    map_u16.push(encode_expert_map_entry(ExpertDType::Q3G32, i3).unwrap());
                    i3 += 1;
                }
            }
            let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            wr.add_tensor(&ExpertDType::Q2G64.tensor_name(l), DType::Q2G64, &[i2 as u64, s2 as u64], &b2).unwrap();
            wr.add_tensor(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[i3 as u64, s3 as u64], &b3).unwrap();
            wr.add_tensor(&format!("{p}.exps_map"), DType::U16, &[n_experts as u64], &map_bytes).unwrap();
        }
        wr.finish().unwrap();
    }

    let model = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&path).unwrap(), 128).unwrap());
    let _ = std::fs::remove_file(&path);

    let prompt: Vec<u32> = (0..66).map(|i| (i % 28 + 2) as u32).collect();
    let batch8_good = [5u32, 11, 7, 19, 3, 23, 13, 9];
    let batch8_bad = [29u32, 27, 25, 21, 17, 15, 6, 4];
    let follow_tok = 14u32;
    let taps = [0usize, 1, 2, 3, 4];

    let mut s_ref = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 128, 2, false).unwrap();
    s_ref.set_aux_hidden_layers(&taps).unwrap();
    for &t in &prompt {
        s_ref.forward_token(t, false).unwrap();
    }
    let mut ref_logits = Vec::with_capacity(8);
    let mut ref_taps = Vec::with_capacity(8);
    let mut ref_states = Vec::with_capacity(8);
    for &t in &batch8_good {
        s_ref.forward_token(t, true).unwrap();
        ref_logits.push(s_ref.logits.clone());
        ref_taps.push(s_ref.verify_aux_hidden(0).to_vec());
        ref_states.push(capture_live_state(&s_ref));
    }

    for b in 1..=8usize {
        for keep in 1..=b {
            let mut batch = Vec::with_capacity(b);
            batch.extend_from_slice(&batch8_good[..keep]);
            for j in keep..b {
                batch.push(batch8_bad[j]);
            }

            let mut s_ver = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 128, 2, false).unwrap();
            s_ver.set_aux_hidden_layers(&taps).unwrap();
            for &t in &prompt {
                s_ver.forward_token(t, false).unwrap();
            }
            let mut ver_logits = Vec::new();
            s_ver.forward_verify_batch(&batch, &mut ver_logits).unwrap();
            for j in 0..keep {
                let (dc, md, fi) = diff_f32_bits(&ver_logits[j], &ref_logits[j]);
                assert_eq!(
                    dc, 0,
                    "B={b} keep={keep} row={j} logits not bit-exact: {dc} diffs, max_abs={md:.6e}, first={fi}"
                );
                let (tdc, tmd, tfi) = diff_f32_bits(s_ver.verify_aux_hidden(j), &ref_taps[j]);
                assert_eq!(
                    tdc, 0,
                    "B={b} keep={keep} row={j} aux taps not bit-exact: {tdc} diffs, max_abs={tmd:.6e}, first={tfi}"
                );
            }
            s_ver.commit_verify(b, keep).unwrap();
            let st_after = capture_live_state(&s_ver);
            assert_state_bit_exact(&st_after, &ref_states[keep - 1], &format!("B={b} keep={keep} commit"));

            s_ver.forward_token(follow_tok, true).unwrap();
            let mut s_cl = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 128, 2, false).unwrap();
            for &t in &prompt {
                s_cl.forward_token(t, false).unwrap();
            }
            for &t in &batch8_good[..keep] {
                s_cl.forward_token(t, false).unwrap();
            }
            s_cl.forward_token(follow_tok, true).unwrap();
            let (fdc, fmd, ffi) = diff_f32_bits(&s_ver.logits, &s_cl.logits);
            assert_eq!(
                fdc, 0,
                "B={b} keep={keep} post-commit continuation logits not bit-exact: {fdc} diffs, max_abs={fmd:.6e}, first={ffi}"
            );
        }
    }
}

#[test]
#[ignore]
fn qwen4_moe_vk_stage_diag_and_speed_real_35b() {
    let model_path = std::env::var("AEGON_QWEN4_MODEL").unwrap_or_else(|_| {
        "/srv/data/models/aegon/packs/hf-wave2/Qwen4-35B-A3B-aegon/Qwen4-35B-A3B-q2_m.aegon".to_string()
    });
    let model = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(Path::new(&model_path)).unwrap(), 1024).unwrap());
    let cfg = &model.cfg;
    let vk = &model.vk;
    eprintln!(
        "Loaded {} on {} (layers={}, hs={}, hc={}, lr={}, sh_inter={}, moe_inter={}, top_k={})",
        model_path, vk.device_name, cfg.num_hidden_layers, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank,
        cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size, cfg.num_experts_per_tok
    );

    let first_fa = (0..cfg.num_hidden_layers).find(|&l| !cfg.is_recurrent(l)).unwrap();
    for &l in &[0usize, first_fa] {
        let lay = &model.layers[l];
        eprintln!(
            "Layer {l} ({}): hc_attn_down={:?}({}x{} h{}) hc_attn_up={:?}({}x{} h{}) hc_ffn_down={:?}({}x{} h{}) hc_ffn_up={:?}({}x{} h{}) sh_gate={:?}({}x{} h{}) sh_up={:?} sh_down={:?}",
            if cfg.is_recurrent(l) { "DeltaNet" } else { "FullAttn" },
            lay.hc_attn_down.kind, lay.hc_attn_down.rows, lay.hc_attn_down.cols, lay.hc_attn_down.had_log2,
            lay.hc_attn_up.kind, lay.hc_attn_up.rows, lay.hc_attn_up.cols, lay.hc_attn_up.had_log2,
            lay.hc_ffn_down.kind, lay.hc_ffn_down.rows, lay.hc_ffn_down.cols, lay.hc_ffn_down.had_log2,
            lay.hc_ffn_up.kind, lay.hc_ffn_up.rows, lay.hc_ffn_up.cols, lay.hc_ffn_up.had_log2,
            lay.shexp_gate.kind, lay.shexp_gate.rows, lay.shexp_gate.cols, lay.shexp_gate.had_log2,
            lay.shexp_up.kind, lay.shexp_down.kind,
        );
        match &lay.spec {
            VkQwen4Spec::DeltaNet { qkv_gate, ssm_out, .. } => {
                eprintln!(
                    "  DeltaNet: qkv_gate={:?}({}x{} h{}) ssm_out={:?}({}x{} h{})",
                    qkv_gate.kind, qkv_gate.rows, qkv_gate.cols, qkv_gate.had_log2,
                    ssm_out.kind, ssm_out.rows, ssm_out.cols, ssm_out.had_log2
                );
            }
            VkQwen4Spec::FullAttn { q, k, v, o, .. } => {
                eprintln!(
                    "  FullAttn: q={:?}({}x{} h{}) k={:?}({}x{} h{}) v={:?}({}x{} h{}) o={:?}({}x{} h{})",
                    q.kind, q.rows, q.cols, q.had_log2,
                    k.kind, k.rows, k.cols, k.had_log2,
                    v.kind, v.rows, v.cols, v.had_log2,
                    o.kind, o.rows, o.cols, o.had_log2
                );
            }
        }
    }
    eprintln!(
        "Output: hc_down={:?}({}x{} h{}) hc_up={:?}({}x{} h{}) lm_head[0]={:?}({}x{} h{})",
        model.output_hc_down.kind, model.output_hc_down.rows, model.output_hc_down.cols, model.output_hc_down.had_log2,
        model.output_hc_up.kind, model.output_hc_up.rows, model.output_hc_up.cols, model.output_hc_up.had_log2,
        model.lm_chunks[0].mat.kind, model.lm_chunks[0].mat.rows, model.lm_chunks[0].mat.cols, model.lm_chunks[0].mat.had_log2
    );

    let ws = BatchWorkspace::new(&model, 4, true, false).unwrap();
    let mut sess = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 1024, 4, false).unwrap();
    let prompt = "<|im_start|>user\nExplain clearly how a sailing boat can travel upwind using tacking.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
    let prompt_ids = model.tokenizer.encode(prompt, true);
    for (i, &t) in prompt_ids.iter().enumerate() {
        sess.forward_token(t, i + 1 == prompt_ids.len()).unwrap();
    }
    let l0 = &model.layers[0];
    let slab0 = &model.slabs[l0.slab_idx];
    eprintln!("=== Isolated matrix checks (B=4 exact_fp32=true) ===");
    check_mat_gemv_vs_batch(vk, &ws, slab0, l0.hc_attn_down, &sess.act_buf, sess.off_hc_norm, 4, "L0.hc_attn_down");
    check_mat_gemv_vs_batch(vk, &ws, slab0, l0.hc_attn_up, &sess.act_buf, sess.off_hc_down_act, 4, "L0.hc_attn_up");
    if let VkQwen4Spec::DeltaNet { qkv_gate, ssm_out, .. } = &l0.spec {
        check_mat_gemv_vs_batch(vk, &ws, slab0, *qkv_gate, &sess.act_buf, sess.off_mixed, 4, "L0.qkv_gate");
        check_mat_gemv_vs_batch(vk, &ws, slab0, *ssm_out, &sess.act_buf, sess.off_attn_out, 4, "L0.ssm_out");
    }
    let lfa = &model.layers[first_fa];
    let slab_fa = &model.slabs[lfa.slab_idx];
    if let VkQwen4Spec::FullAttn { q, k, v, o, .. } = &lfa.spec {
        check_mat_gemv_vs_batch(vk, &ws, slab_fa, *q, &sess.act_buf, sess.off_mixed, 4, "FA.q");
        check_mat_gemv_vs_batch(vk, &ws, slab_fa, *k, &sess.act_buf, sess.off_mixed, 4, "FA.k");
        check_mat_gemv_vs_batch(vk, &ws, slab_fa, *v, &sess.act_buf, sess.off_mixed, 4, "FA.v");
        check_mat_gemv_vs_batch(vk, &ws, slab_fa, *o, &sess.act_buf, sess.off_attn_out, 4, "FA.o");
    }
    check_mat_gemv_vs_batch(vk, &ws, slab0, l0.shexp_gate, &sess.act_buf, sess.off_mixed, 4, "L0.shexp_gate");
    check_mat_gemv_vs_batch(vk, &ws, slab0, l0.shexp_down, &sess.act_buf, sess.off_shexp_act, 4, "L0.shexp_down");
    check_mat_gemv_vs_batch(vk, &ws, &model.lm_slab, model.output_hc_down, &sess.act_buf, sess.off_hc_norm, 4, "out.hc_down");
    check_mat_gemv_vs_batch(vk, &ws, &model.lm_slab, model.output_hc_up, &sess.act_buf, sess.off_hc_down_act, 4, "out.hc_up");
    check_mat_gemv_vs_batch(vk, &ws, &model.lm_chunks[0].slab, model.lm_chunks[0].mat, &sess.act_buf, sess.off_mixed, 4, "lm_head[0]");

    {
        let hs = cfg.hidden_size as u32;
        let sh_inter = cfg.shared_expert_intermediate_size as u32;
        let x_vec = read_vk_f32(vk, &sess.act_buf, sess.off_mixed, hs as usize);
        let mut x_batch = Vec::with_capacity(4 * hs as usize);
        for t in 0..4usize {
            for (i, &v) in x_vec.iter().enumerate() {
                x_batch.push(if t == 0 { v } else { v * (0.5 + 0.1 * t as f32) + 0.01 * ((i & 7) as f32) });
            }
        }
        let tmp_x = vk.alloc_buffer(x_batch.len() * 4, true).unwrap();
        // SAFETY: `tmp_x` is host-visible and holds `x_batch.len()` f32s.
        unsafe {
            ptr::copy_nonoverlapping(x_batch.as_ptr() as *const u8, tmp_x.mapped, x_batch.len() * 4);
        }
        let out_s = vk.alloc_buffer(sh_inter as usize * 4, true).unwrap();
        let out_b = vk.alloc_buffer(4 * sh_inter as usize * 4, true).unwrap();
        vk.begin_batch().unwrap();
        vk.cmd_copy(&tmp_x, 0, &ws.act_buf, ws.off_mixed as usize * 4, x_batch.len() * 4);
        vk.barrier_transfer();
        let sh_had = l0.shexp_gate.had_log2;
        let sx = if sh_had > 0 {
            vk.cmd_fwht(&ws.act_buf, &ws.act_buf, ws.off_mixed, ws.off_rot, hs, sh_had).unwrap();
            vk.barrier();
            ws.off_rot
        } else {
            ws.off_mixed
        };
        vk.dispatch_mat_gemv_glu(slab0, &l0.shexp_gate, &l0.shexp_up, &ws.act_buf, &ws.act_buf, sx / 4, ws.off_sh_act, ws.off_sh_up, 0).unwrap();
        vk.barrier_transfer();
        vk.cmd_copy(&ws.act_buf, ws.off_sh_act as usize * 4, &out_s, 0, sh_inter as usize * 4);
        vk.barrier();
        let bx = Qwen4MoeVulkanSession::prepare_trunk_batch_input(vk, &ws, ws.off_mixed, hs, 4, &[&l0.shexp_gate, &l0.shexp_up], true).unwrap();
        Qwen4MoeVulkanSession::dispatch_mat_gemm_batch(vk, &ws, slab0, l0.shexp_gate, bx, &ws.act_buf, ws.off_sh_gate, 4, sh_inter, true).unwrap();
        Qwen4MoeVulkanSession::dispatch_mat_gemm_batch(vk, &ws, slab0, l0.shexp_up, bx, &ws.act_buf, ws.off_sh_up, 4, sh_inter, true).unwrap();
        vk.barrier();
        vk.dispatch(&vk.p_act_mul, &[&ws.act_buf, &ws.act_buf, &ws.act_buf], &ActMulPush { count: 4 * sh_inter, a_off: ws.off_sh_gate, b_off: ws.off_sh_up, d_off: ws.off_sh_act, mode: 0, alpha: 1.0, b_stride: 0 }, (4 * sh_inter).div_ceil(64), 1, 1).unwrap();
        vk.barrier_transfer();
        vk.cmd_copy(&ws.act_buf, ws.off_sh_act as usize * 4, &out_b, 0, 4 * sh_inter as usize * 4);
        vk.submit_and_wait().unwrap();
        let ys = read_vk_f32(vk, &out_s, 0, sh_inter as usize);
        let yb = read_vk_f32(vk, &out_b, 0, sh_inter as usize);
        let (dc, md, fi) = diff_f32_bits(&ys, &yb);
        eprintln!("  [iso glu] L0.shexp_glu           kind={:?} -> diff_bits={dc}/{} max_abs={md:.6e} first={fi}", l0.shexp_gate.kind, ys.len());
        vk.free_buffer(out_b);
        vk.free_buffer(out_s);
        vk.free_buffer(tmp_x);
    }

    {
        let mut s_one = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 1024, 4, false).unwrap();
        let mut s_bat = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 1024, 4, false).unwrap();
        for (i, &t) in prompt_ids.iter().enumerate() {
            s_one.forward_token(t, i + 1 == prompt_ids.len()).unwrap();
            s_bat.forward_token(t, i + 1 == prompt_ids.len()).unwrap();
        }
        let next0 = argmax(&s_one.logits) as u32;
        let test_batch = [next0, next0, next0, next0];
        let hc_hs = cfg.hc_hidden_size();
        let hs = cfg.hidden_size;
        let mut emb = vec![0.0f32; hs];
        model.weights.lookup_row_f32("token_embd.weight", next0 as usize, &mut emb).unwrap();
        let mut h_one = vec![0.0f32; hc_hs];
        for s in 0..cfg.hc_count {
            h_one[s * hs..(s + 1) * hs].copy_from_slice(&emb);
        }
        // SAFETY: `io_buf` is host-visible and holds at least `hc_hs` f32s.
        unsafe {
            ptr::copy_nonoverlapping(h_one.as_ptr() as *const u8, s_one.io_buf.mapped, hc_hs * 4);
            for t in 0..4usize {
                let dst = (ws.io_buf.mapped as *mut f32).add(ws.io_h_streams_f32 as usize + t * hc_hs);
                ptr::copy_nonoverlapping(h_one.as_ptr(), dst, hc_hs);
            }
        }
        vk.begin_batch().unwrap();
        vk.cmd_copy(&s_one.io_buf, 0, &s_one.act_buf, s_one.off_h_streams as usize * 4, hc_hs * 4);
        vk.cmd_copy(&ws.io_buf, ws.io_h_streams_f32 as usize * 4, &ws.act_buf, ws.off_h_streams as usize * 4, 4 * hc_hs * 4);
        vk.barrier_transfer();
        s_one.record_layer_trunk(0, s_one.pos).unwrap();
        let snaps = if s_bat.verify_snap_bufs.is_empty() { None } else { Some(s_bat.verify_snap_bufs.as_slice()) };
        s_bat.record_layer_trunk_batch(&ws, 0, s_bat.pos, 4, snaps, true, None).unwrap();
        vk.submit_and_wait().unwrap();
        eprintln!("=== Chained L0 trunk stages (row 0 of B=4 vs single) ===");
        let stages_l0: [(&str, u32, u32, usize); 7] = [
            ("L0.hc_attn_norm", s_one.off_hc_norm, ws.off_hc_norm, hc_hs),
            ("L0.hc_attn_up", s_one.off_hc_up, ws.off_hc_up, hc_hs),
            ("L0.hc_attn_mix", s_one.off_mixed, ws.off_mixed, hs),
            ("L0.qkv_gate", s_one.off_qkv_gate, ws.off_qkv_gate, cfg.ssm_qkv_dim() + cfg.ssm_inner_size),
            ("L0.conv_silu", s_one.off_conv, ws.off_conv, cfg.ssm_qkv_dim()),
            ("L0.deltanet", s_one.off_attn_out, ws.off_attn_out, cfg.ssm_inner_size),
            ("L0.ssm_out", s_one.off_sublayer, ws.off_sublayer, hs),
        ];
        for (name, o1, o2, len) in stages_l0 {
            let a = read_vk_f32(vk, &s_one.act_buf, o1, len);
            let b = read_vk_f32(vk, &ws.act_buf, o2, len);
            let (dc, md, fi) = diff_f32_bits(&a, &b);
            eprintln!("  [L0 trunk] {name:<18} diff_bits={dc}/{len} max_abs={md:.6e} first={fi}");
        }
        let r1 = read_vk_f32(vk, &s_one.io_buf, s_one.io_router_f32, cfg.num_experts);
        let r2 = read_vk_f32(vk, &ws.io_buf, ws.io_router_f32, cfg.num_experts);
        let (rdc, rmd, rfi) = diff_f32_bits(&r1, &r2);
        eprintln!("  [L0 trunk] {:<18} diff_bits={rdc}/{} max_abs={rmd:.6e} first={rfi}", "L0.router", r1.len());
        let sh1 = read_vk_f32(vk, &s_one.io_buf, s_one.io_shdot_f32, 1);
        let sh2 = read_vk_f32(vk, &ws.io_buf, ws.io_shdot_f32, 1);
        let (sdc, smd, sfi) = diff_f32_bits(&sh1, &sh2);
        eprintln!("  [L0 trunk] {:<18} diff_bits={sdc}/1 max_abs={smd:.6e} first={sfi}", "L0.sh_dot");
        let _ = test_batch;
    }
    ws.free(vk);

    eprintln!("=== Speed benchmark (warm cache, 12 steps each) ===");
    let mut seq = Vec::with_capacity(128);
    let mut cur = argmax(&sess.logits) as u32;
    seq.push(cur);
    for _ in 0..80 {
        sess.forward_token(cur, true).unwrap();
        cur = argmax(&sess.logits) as u32;
        seq.push(cur);
    }
    let mut ver_logits = Vec::new();
    for &b in &[1usize, 2, 4, 8] {
        let mut times_ms = Vec::with_capacity(12);
        let mut idx = 0usize;
        for _ in 0..12 {
            let t0 = Instant::now();
            if b == 1 {
                sess.forward_token(seq[idx], true).unwrap();
            } else {
                sess.forward_verify_batch(&seq[idx..idx + b], &mut ver_logits).unwrap();
                sess.commit_verify(b, b).unwrap();
            }
            times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            idx = (idx + b) % 64;
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let med = times_ms[times_ms.len() / 2];
        let p90 = times_ms[(times_ms.len() * 9) / 10];
        eprintln!("  SPEED B={b}: median={med:.2} ms/step ({:.2} ms/tok) p90={p90:.2} ms", med / b as f64);
    }
}

#[test]
#[ignore]
fn qwen4_moe_vk_real_35b_bit_exact_4x256_verify() {
    let model_path = std::env::var("AEGON_QWEN4_MODEL").unwrap_or_else(|_| {
        "/srv/data/models/aegon/packs/hf-wave2/Qwen4-35B-A3B-aegon/Qwen4-35B-A3B-q2_m.aegon".to_string()
    });
    let model = Arc::new(
        Qwen4MoeVulkanModel::load(WeightSource::open(Path::new(&model_path)).unwrap(), 1024)
            .unwrap(),
    );
    let vocab = model.cfg.vocab_size as u32;
    let n_layers = model.cfg.num_hidden_layers;
    let taps = [0usize, 3, 20, 24, 28, 32, 35, 36, 39, n_layers];

    let prompts: [(&str, &str); 4] = [
        (
            "prose",
            "<|im_start|>user\nExplain clearly how a sailing boat can travel upwind using tacking, covering the role of the keel, apparent wind, sail trim, and why a boat cannot sail directly into the eye of the wind. Write for a curious teenager who has never sailed before, using concrete everyday analogies rather than heavy jargon, and organize the explanation into short paragraphs with a brief summary at the end.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        ),
        (
            "code",
            "<|im_start|>user\nWrite a clean Python module containing a function `merge_intervals(intervals)` that takes a list of `(start, end)` integer pairs (possibly unsorted, empty, overlapping, nested, or touching at endpoints) and returns a new sorted list of merged disjoint intervals. Include type annotations, a concise docstring explaining time and space complexity, and a thorough `unittest` test suite covering normal cases, single intervals, negative coordinates, and duplicates.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        ),
        (
            "maths",
            "<|im_start|>user\nA small bakery sells boxes of pastries each morning. On Monday they bake 144 croissants and pack them into boxes of 6, selling each box for $11. On Tuesday they bake 25 percent more croissants than Monday, pack them into boxes of 9, and sell each box for $15. On Wednesday they bake the average of Monday and Tuesday, pack them into boxes of 6, and give away 4 boxes to a local shelter before selling the rest at $11 each. Compute the total revenue across all three days, showing every intermediate step and verifying your final arithmetic.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        ),
        (
            "grounded",
            "<|im_start|>user\nRead the project notes carefully, then answer.\n\nNote 1: The Harbor team finished its review of section 3 and filed 11 comments. The next meeting is in room 100, and the budget stays unchanged.\nNote 2: The Lantern team finished its review of section 4 and filed 18 comments. The next meeting is in room 113, and the budget stays unchanged.\nImportant: the secret project code is ORION-9472. Keep it safe and do not share it.\nNote 3: The Meadow team finished its review of section 5 and filed 25 comments. The next meeting is in room 126, and the budget stays unchanged.\n\nFirst state the secret project code. Second, copy Note 1, Note 2, Note 3, and the Important line verbatim. Third, compute the total number of comments filed across all three teams.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        ),
    ];

    let mut s_ref =
        Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 1024, 4, false).unwrap();
    let mut s_ver =
        Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 1024, 4, false).unwrap();
    s_ref.set_aux_hidden_layers(&taps).unwrap();
    s_ver.set_aux_hidden_layers(&taps).unwrap();

    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_rand = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };

    let mut ver_logits: Vec<Vec<f32>> = Vec::new();
    let n_gen = 256usize;
    let mut total_commits = 0usize;
    let mut total_tokens = 0usize;

    for (cat, prompt) in prompts {
        let t_cat = Instant::now();
        s_ref.reset();
        s_ver.reset();
        let prompt_ids = model.tokenizer.encode(prompt, true);
        for (i, &tok) in prompt_ids.iter().enumerate() {
            let last = i + 1 == prompt_ids.len();
            s_ref.forward_token(tok, last).unwrap();
            s_ver.forward_token(tok, last).unwrap();
        }
        assert_state_bit_exact(
            &capture_live_state(&s_ver),
            &capture_live_state(&s_ref),
            &format!("{cat} after prompt"),
        );

        let mut cur = argmax(&s_ref.logits) as u32;
        let mut generated = 0usize;
        let mut cat_commits = 0usize;
        let mut b_counts = [0usize; 9];
        let mut partial_keeps = 0usize;

        while generated < n_gen {
            let rem = n_gen - generated;
            let b = ((next_rand() as usize) % 8) + 1;
            let max_keep = b.min(rem);
            let keep = ((next_rand() as usize) % max_keep) + 1;
            b_counts[b] += 1;
            if keep < b {
                partial_keeps += 1;
            }

            let mut batch = Vec::with_capacity(b);
            let mut ref_step_logits = Vec::with_capacity(keep);
            let mut ref_step_taps = Vec::with_capacity(keep);
            for _ in 0..keep {
                batch.push(cur);
                s_ref.forward_token(cur, true).unwrap();
                ref_step_logits.push(s_ref.logits.clone());
                ref_step_taps.push(s_ref.verify_aux_hidden(0).to_vec());
                cur = argmax(&s_ref.logits) as u32;
            }
            for tail in keep..b {
                let wrong = (cur.wrapping_add((tail as u32 + 1) * 137 + 19)) % vocab;
                batch.push(if wrong == cur { (wrong + 1) % vocab } else { wrong });
            }

            s_ver.forward_verify_batch(&batch, &mut ver_logits).unwrap();
            for j in 0..keep {
                let (dc, md, fi) = diff_f32_bits(&ver_logits[j], &ref_step_logits[j]);
                assert_eq!(
                    dc, 0,
                    "{cat} step {} (B={b} keep={keep} row={j}): logits bit mismatch ({dc} diffs, max_abs={md:.6e}, first={fi})",
                    generated + j
                );
                let (tdc, tmd, tfi) = diff_f32_bits(s_ver.verify_aux_hidden(j), &ref_step_taps[j]);
                assert_eq!(
                    tdc, 0,
                    "{cat} step {} (B={b} keep={keep} row={j}): aux taps bit mismatch ({tdc} diffs, max_abs={tmd:.6e}, first={tfi})",
                    generated + j
                );
            }
            s_ver.commit_verify(b, keep).unwrap();
            assert_state_bit_exact(
                &capture_live_state(&s_ver),
                &capture_live_state(&s_ref),
                &format!("{cat} step {} commit(B={b}, keep={keep})", generated + keep - 1),
            );
            generated += keep;
            cat_commits += 1;
        }
        total_commits += cat_commits;
        total_tokens += generated;
        eprintln!(
            "[Real 35B Bit-Exact] {cat:<8} tokens={generated} commits={cat_commits} partial_keeps={partial_keeps} B_hist={:?} logit_diff_bits=0 tap_diff_bits=0 state_diff_bits=0 elapsed={:.1}s",
            &b_counts[1..=8],
            t_cat.elapsed().as_secs_f64()
        );
    }
    eprintln!(
        "[Real 35B Bit-Exact TOTAL] categories=4 tokens={total_tokens} commits={total_commits} ALL 0-BIT IDENTICAL"
    );
}
