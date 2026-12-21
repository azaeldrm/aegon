//! Reference verification against official Transformers BF16 outputs.
//! Usage: ref_check <model.aegon> <ref.json> [--threads N] [case_name ...]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::json::{JsonValue, parse_json};
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};

fn cosine_f64(a: &[f32], b: &[f32]) -> f64 {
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
    let denom = (na * nb).sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

fn top2(v: &[f32]) -> (usize, f32, usize, f32) {
    let mut i1 = 0usize;
    let mut v1 = f32::NEG_INFINITY;
    let mut i2 = 0usize;
    let mut v2 = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > v1 {
            i2 = i1;
            v2 = v1;
            i1 = i;
            v1 = x;
        } else if x > v2 {
            i2 = i;
            v2 = x;
        }
    }
    (i1, v1, i2, v2)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("Usage: ref_check <model.aegon> <ref.json> [--threads N] [case_name ...]");
        std::process::exit(1);
    }

    let model_path = args[0].clone();
    let ref_json_path = args[1].clone();
    let mut num_threads = 0usize;
    let mut free_max_tokens_opt: Option<usize> = None;
    let mut selected_cases: Vec<String> = Vec::new();
    let mut i = 2usize;
    while i < args.len() {
        if args[i] == "--threads" {
            i += 1;
            num_threads = args
                .get(i)
                .ok_or("--threads requires a value")?
                .parse()?;
        } else if args[i] == "--free-max-tokens" {
            i += 1;
            free_max_tokens_opt = Some(
                args.get(i)
                    .ok_or("--free-max-tokens requires a value")?
                    .parse()?,
            );
        } else {
            selected_cases.push(args[i].clone());
        }
        i += 1;
    }

    let t_load = Instant::now();
    let ws = WeightSource::open(Path::new(&model_path))?;
    let model = Arc::new(Qwen35CpuModel::load(ws)?);
    let vocab = model.cfg.vocab_size;
    eprintln!(
        "Loaded {} (vocab={}, layers={}, scale={}, qk_norm={}, gated={}) in {:.1} ms",
        model_path,
        vocab,
        model.cfg.num_hidden_layers,
        model.cfg.attention_scale,
        model.cfg.qk_norm,
        model.cfg.gated_attention,
        t_load.elapsed().as_secs_f64() * 1e3
    );

    let ref_bytes = std::fs::read(&ref_json_path)?;
    let root = parse_json(&ref_bytes)?;
    let obj = root.as_obj().ok_or("ref.json root must be an object")?;

    let mut cases: Vec<String> = if selected_cases.is_empty() {
        let mut keys: Vec<String> = obj.keys().cloned().collect();
        keys.sort();
        keys
    } else {
        selected_cases
    };
    cases.retain(|c| obj.contains_key(c));
    if cases.is_empty() {
        return Err("no matching cases in ref.json".into());
    }

    let base_prefix = ref_json_path
        .strip_suffix(".json")
        .ok_or("ref.json path must end with .json")?;

    for case_name in &cases {
        let case = &obj[case_name];
        let text = case
            .get("text")
            .and_then(JsonValue::as_str)
            .ok_or("missing text")?;
        let ids: Vec<u32> = case
            .get("ids")
            .and_then(JsonValue::as_arr)
            .ok_or("missing ids")?
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let greedy: Vec<u32> = case
            .get("greedy")
            .and_then(JsonValue::as_arr)
            .ok_or("missing greedy")?
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let n_gen = greedy.len();

        let tok_ids = model.tokenizer.encode(text, false);
        let tok_ok = tok_ids == ids;

        let logits_path = format!("{base_prefix}.{case_name}.f32");
        let raw_logits = std::fs::read(&logits_path)
            .map_err(|e| format!("read {logits_path}: {e}"))?;
        let expected_bytes = n_gen * vocab * 4;
        if raw_logits.len() != expected_bytes {
            return Err(format!(
                "{logits_path}: expected {expected_bytes} bytes ({n_gen} x {vocab}), got {}",
                raw_logits.len()
            )
            .into());
        }
        let ref_logits: Vec<f32> = raw_logits
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let free_limit = free_max_tokens_opt.unwrap_or(n_gen).max(n_gen);
        let max_ctx = (ids.len() + free_limit + 16).max(64);
        let mut session = Qwen35CpuSession::new(Arc::clone(&model), max_ctx, num_threads);

        let t0 = Instant::now();
        // 1. Teacher-forced pass
        session.prefill_tokens(&ids)?;
        let step0_logits = session.logits.clone();
        let mut cos_sum = 0.0f64;
        let mut cos_min = f64::INFINITY;
        let mut argmax_ok = 0usize;
        let mut misses: Vec<String> = Vec::new();

        for step in 0..n_gen {
            let ref_row = &ref_logits[step * vocab..(step + 1) * vocab];
            let our_row = &session.logits;
            let cos = cosine_f64(our_row, ref_row);
            cos_sum += cos;
            if cos < cos_min {
                cos_min = cos;
            }
            let (ref_i1, ref_v1, ref_i2, ref_v2) = top2(ref_row);
            let (our_i1, our_v1, _, _) = top2(our_row);
            if our_i1 as u32 == greedy[step] {
                argmax_ok += 1;
            } else {
                let ref_margin = ref_v1 - ref_v2;
                let our_gap = our_v1 - our_row[greedy[step] as usize];
                misses.push(format!(
                    "  miss step={step}: ref={}({:?}) our={}({:?}) ref_top1_margin={:.4} (ref_top2={}({:?})) our_gap={:.4} cos={:.6}",
                    greedy[step],
                    model.tokenizer.decode_token(greedy[step]),
                    our_i1,
                    model.tokenizer.decode_token(our_i1 as u32),
                    ref_margin,
                    ref_i2,
                    model.tokenizer.decode_token(ref_i2 as u32),
                    our_gap,
                    cos,
                ));
            }
            let _ = ref_i1;
            if step + 1 < n_gen {
                session.forward_token(greedy[step], true)?;
            }
        }
        let cos_mean = cos_sum / (n_gen.max(1) as f64);

        // 2. Free-running greedy pass (exact skip when all teacher-forced argmax match and no extended free_limit;
        // otherwise O(1) rollback_pos for stateless full-attention models to avoid re-prefilling).
        let free_gen: Vec<u32> = if argmax_ok == n_gen && free_limit == n_gen {
            greedy.clone()
        } else {
            if model.cfg.full_attention_interval == 1 && model.cfg.conv_mix.is_none() {
                session.rollback_pos(ids.len());
                session.logits.copy_from_slice(&step0_logits);
            } else {
                session.reset();
                session.prefill_tokens(&ids)?;
            }
            let mut fg: Vec<u32> = Vec::with_capacity(free_limit);
            for step in 0..free_limit {
                let (tok_i, _, _, _) = top2(&session.logits);
                let tok = tok_i as u32;
                fg.push(tok);
                if model.cfg.eos_token_ids.contains(&tok) || step + 1 == free_limit {
                    break;
                }
                session.forward_token(tok, true)?;
            }
            fg
        };
        let free_match = free_gen
            .iter()
            .zip(greedy.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let free_text = model.tokenizer.decode(&free_gen);
        let elapsed = t0.elapsed().as_secs_f64();

        println!(
            "CASE {case_name}: tok_exact={tok_ok} prompt={} steps={n_gen} cos_mean={cos_mean:.6} cos_min={cos_min:.6} argmax={argmax_ok}/{n_gen} free_match={free_match}/{n_gen} time={elapsed:.1}s",
            ids.len()
        );
        if case_name == "needle" {
            println!("  needle_has_ORION-9472={}", free_text.contains("ORION-9472"));
        }
        let preview: String = free_text.chars().take(160).collect();
        println!("  free_text={preview:?}");
        for m in &misses {
            println!("{m}");
        }
    }

    Ok(())
}
