//! Verification and benchmarking harness for DSpark CPU drafter.
//!
//! Modes:
//! 1. `ref-round0 <hf_target_dir> <hf_draft_dir> <ref_prefix> [--threads N]`
//!    Checks F32 drafter round 0 against `<ref_prefix>.aux.f32`, `<ref_prefix>.base.f32`, and `<ref_prefix>.json`.
//! 2. `ref-rounds <target_aegon> <hf_draft_dir> <ref_json> [--hf-head <hf_target_dir>] [--threads N]`
//!    Teacher-forces every case's `seq` through `target_aegon`, ingests aux states, and compares every
//!    round's drafted tokens and confidence logits against `<ref_json>`.
//! 3. `eval-q4 <target_aegon> <hf_draft_dir> <ref_json> [--threads N] [--max-gen N] [--long-prompt-len N]`
//!    Generates greedy rollouts on `<target_aegon>` for the reference prompts (plus an optional long
//!    prompt > 1024 tokens), then measures tokens/round and draft latency across `f32`, `q8`, `q4`
//!    and context windows `full`, `1024`, `512`, `256`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink, DSparkLoader};
use aegon_core::json::parse_json;
use aegon_core::weights::WeightSource;
use aegon_cpu::dspark::{DSparkCpuDrafter, DSparkQuantFormat, DSparkTargetHead};
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};

struct RefRound {
    p: usize,
    anchor: u32,
    draft: Vec<u32>,
    conf: Vec<f32>,
}

struct RefCase {
    name: String,
    prompt_len: usize,
    seq: Vec<u32>,
    rounds: Vec<RefRound>,
    tokens_per_round: f64,
}

fn parse_ref_json(path: &str) -> Result<(usize, Vec<usize>, Vec<RefCase>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let root = parse_json(&bytes)?;
    let cfg = root.get("config").ok_or("missing config")?;
    let gamma = cfg
        .get("gamma")
        .and_then(|v| v.as_usize())
        .ok_or("missing config.gamma")?;
    let layers: Vec<usize> = cfg
        .get("target_layer_ids")
        .and_then(|v| v.as_arr())
        .ok_or("missing config.target_layer_ids")?
        .iter()
        .map(|v| v.as_usize().ok_or("bad layer id"))
        .collect::<Result<_, _>>()?;

    let cases_obj = root
        .get("cases")
        .and_then(|v| v.as_obj())
        .ok_or("missing cases object")?;
    let mut names: Vec<String> = cases_obj.keys().cloned().collect();
    // Preserve gen_dspark.py order so cases[0] is always "math" (matching .aux.f32/.base.f32)
    names.sort_by_key(|n| match n.as_str() {
        "math" => (0, n.clone()),
        "code" => (1, n.clone()),
        "general" => (2, n.clone()),
        _ => (3, n.clone()),
    });
    let mut cases = Vec::new();
    for name in names {
        let cv = &cases_obj[&name];
        let prompt_len = cv
            .get("prompt_len")
            .and_then(|v| v.as_usize())
            .ok_or("missing prompt_len")?;
        let seq: Vec<u32> = cv
            .get("seq")
            .and_then(|v| v.as_arr())
            .ok_or("missing seq")?
            .iter()
            .map(|v| v.as_usize().map(|x| x as u32).ok_or("bad seq id"))
            .collect::<Result<_, _>>()?;
        let tokens_per_round = cv
            .get("tokens_per_round")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let mut rounds = Vec::new();
        for rv in cv
            .get("rounds")
            .and_then(|v| v.as_arr())
            .ok_or("missing rounds")?
        {
            let p = rv.get("P").and_then(|v| v.as_usize()).ok_or("missing P")?;
            let anchor = rv
                .get("anchor")
                .and_then(|v| v.as_usize())
                .ok_or("missing anchor")? as u32;
            let draft: Vec<u32> = rv
                .get("draft")
                .and_then(|v| v.as_arr())
                .ok_or("missing draft")?
                .iter()
                .map(|v| v.as_usize().map(|x| x as u32).ok_or("bad draft"))
                .collect::<Result<_, _>>()?;
            let conf: Vec<f32> = rv
                .get("conf")
                .and_then(|v| v.as_arr())
                .ok_or("missing conf")?
                .iter()
                .map(|v| v.as_f64().map(|x| x as f32).ok_or("bad conf"))
                .collect::<Result<_, _>>()?;
            rounds.push(RefRound {
                p,
                anchor,
                draft,
                conf,
            });
        }
        cases.push(RefCase {
            name: name.clone(),
            prompt_len,
            seq,
            rounds,
            tokens_per_round,
        });
    }
    Ok((gamma, layers, cases))
}

fn read_f32_file(path: &str) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{path} len {} not multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb).sqrt()
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i as u32;
        }
    }
    best_i
}

struct VecAuxSink {
    aux: Vec<f32>,
}
impl AuxHiddenSink for VecAuxSink {
    fn on_aux_chunk(
        &mut self,
        _start_pos: usize,
        _count: usize,
        chunk: AuxHiddenChunk<'_>,
    ) -> Result<(), String> {
        match chunk {
            AuxHiddenChunk::HostF32(sl) => {
                self.aux.extend_from_slice(sl);
                Ok(())
            }
            AuxHiddenChunk::DeviceBuffer { .. } => Err("unexpected device buffer".into()),
        }
    }
}

fn parse_threads(args: &[String]) -> usize {
    for i in 0..args.len() {
        if args[i] == "--threads" && i + 1 < args.len() {
            if let Ok(n) = args[i + 1].parse::<usize>() {
                return n.max(1);
            }
        }
    }
    8
}

fn cmd_ref_round0(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("usage: dspark_check ref-round0 <hf_target_dir> <hf_draft_dir> <ref_prefix> [--threads N]".into());
    }
    let hf_target = &args[1];
    let hf_draft = &args[2];
    let ref_prefix = &args[3];
    let threads = parse_threads(args);

    let (gamma, layers, cases) = parse_ref_json(&format!("{ref_prefix}.json"))?;
    let c0 = &cases[0];
    let r0 = &c0.rounds[0];
    let aux = read_f32_file(&format!("{ref_prefix}.aux.f32"))?;
    let ref_base = read_f32_file(&format!("{ref_prefix}.base.f32"))?;

    let head = DSparkTargetHead::from_hf_dir(hf_target)?;
    let loader = DSparkLoader::open(hf_draft)?;
    assert_eq!(loader.cfg().block_size, gamma);
    assert_eq!(loader.cfg().target_layer_ids, layers);

    let mut drafter = DSparkCpuDrafter::from_loader(
        &loader,
        head,
        DSparkQuantFormat::F32,
        r0.p + gamma + 16,
        threads,
    )?;
    drafter.ingest_aux_context(0, r0.p, &aux)?;
    let t0 = Instant::now();
    let det = drafter.draft_detailed(r0.anchor, gamma)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;

    let vocab = loader.cfg().vocab_size;
    let cos_all = cosine(&det.base_logits, &ref_base);
    let mut cos_min = 1.0f64;
    for s in 0..gamma {
        let cs = cosine(
            &det.base_logits[s * vocab..(s + 1) * vocab],
            &ref_base[s * vocab..(s + 1) * vocab],
        );
        cos_min = cos_min.min(cs);
    }
    let max_conf_err = det
        .conf_logits
        .iter()
        .zip(r0.conf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let exact_drafts = det.tokens == r0.draft;

    println!(
        "REF-ROUND0 case={} P={} gamma={} cos_all={:.6} cos_min={:.6} max_conf_err={:.6} draft_exact={} ms={:.1}",
        c0.name, r0.p, gamma, cos_all, cos_min, max_conf_err, exact_drafts, ms
    );
    if !exact_drafts {
        println!("  ref_draft={:?}", r0.draft);
        println!("  our_draft={:?}", det.tokens);
    }
    Ok(())
}

fn cmd_ref_rounds(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("usage: dspark_check ref-rounds <target_aegon> <hf_draft_dir> <ref_json> [--hf-head <hf_target_dir>] [--threads N]".into());
    }
    let target_aegon = &args[1];
    let hf_draft = &args[2];
    let ref_json = &args[3];
    let threads = parse_threads(args);
    let mut hf_head: Option<String> = None;
    for i in 4..args.len() {
        if args[i] == "--hf-head" && i + 1 < args.len() {
            hf_head = Some(args[i + 1].clone());
        }
    }

    let (gamma, layers, cases) = parse_ref_json(ref_json)?;
    let ws = WeightSource::open(&PathBuf::from(target_aegon))?;
    let model = Arc::new(Qwen35CpuModel::load(ws)?);
    let loader = DSparkLoader::open(hf_draft)?;
    loader.cfg().validate_against_target(&model.cfg)?;

    let head = match hf_head {
        Some(dir) => DSparkTargetHead::from_hf_dir(dir)?,
        None => DSparkTargetHead::from_weight_source(WeightSource::open(&PathBuf::from(target_aegon))?),
    };
    let mut drafter =
        DSparkCpuDrafter::from_loader(&loader, head, DSparkQuantFormat::F32, 1024, threads)?;
    let mut sess = Qwen35CpuSession::new(Arc::clone(&model), 1024, threads);
    sess.set_aux_hidden_layers(&layers)?;

    let aux_dim = loader.cfg().aux_dim();
    let mut total_rounds = 0usize;
    let mut exact_rounds = 0usize;
    let mut total_toks = 0usize;
    let mut exact_toks = 0usize;
    let mut max_conf_err = 0.0f32;

    for c in &cases {
        sess.reset();
        let mut sink = VecAuxSink { aux: Vec::new() };
        sess.prefill_tokens_with_aux(&c.seq, Some(&mut sink))?;

        drafter.reset();
        let mut c_exact = 0usize;
        let mut prev_p = 0usize;
        let mut acc_sum = 0usize;
        let mut full_cnt = 0usize;
        for r in &c.rounds {
            if r.p > prev_p {
                drafter.ingest_aux_context(
                    prev_p,
                    r.p - prev_p,
                    &sink.aux[prev_p * aux_dim..r.p * aux_dim],
                )?;
                prev_p = r.p;
            }
            let det = drafter.draft_detailed(r.anchor, gamma)?;
            total_rounds += 1;
            if det.tokens == r.draft {
                exact_rounds += 1;
                c_exact += 1;
            }
            for (&a, &b) in det.tokens.iter().zip(r.draft.iter()) {
                total_toks += 1;
                if a == b {
                    exact_toks += 1;
                }
            }
            for (&a, &b) in det.conf_logits.iter().zip(r.conf.iter()) {
                max_conf_err = max_conf_err.max((a - b).abs());
            }
            let mut acc = 0usize;
            while acc < gamma && r.p + 1 + acc < c.seq.len() && det.tokens[acc] == c.seq[r.p + 1 + acc] {
                acc += 1;
            }
            if r.p + 1 + gamma < c.seq.len() {
                acc_sum += acc + 1;
                full_cnt += 1;
            }
        }
        let tpr = acc_sum as f64 / full_cnt.max(1) as f64;
        println!(
            "  CASE {}: rounds_exact={}/{} ref_tpr={:.3} our_tpr={:.3}",
            c.name,
            c_exact,
            c.rounds.len(),
            c.tokens_per_round,
            tpr
        );
    }
    println!(
        "REF-ROUNDS TOTAL: rounds_exact={exact_rounds}/{total_rounds} toks_exact={exact_toks}/{total_toks} max_conf_err={max_conf_err:.5}"
    );
    Ok(())
}

fn eval_drafter_on_rollouts(
    drafter: &mut DSparkCpuDrafter,
    rollouts: &[(String, usize, Vec<u32>, Vec<f32>)],
    window: Option<usize>,
) -> Result<(Vec<(String, f64, f64)>, f64, f64), String> {
    drafter.set_context_window(window);
    let g = drafter.cfg.block_size;
    let aux_dim = drafter.cfg.aux_dim();
    let mut toks = Vec::new();
    let mut conf = Vec::new();
    let mut per_case = Vec::new();
    let mut all_toks = 0usize;
    let mut all_rounds = 0usize;
    let mut all_ms = 0.0f64;

    for (name, n0, seq, aux) in rollouts {
        drafter.reset();
        let mut p = *n0;
        drafter.ingest_aux_context(0, p, &aux[..p * aux_dim])?;
        let mut full_toks = 0usize;
        let mut full_rounds = 0usize;
        let mut case_ms = 0.0f64;
        let mut case_rounds = 0usize;
        while p + 1 < seq.len() {
            let t0 = Instant::now();
            drafter.draft(seq[p], g, &mut toks, &mut conf)?;
            case_ms += t0.elapsed().as_secs_f64() * 1e3;
            case_rounds += 1;
            let mut acc = 0usize;
            while acc < g && p + 1 + acc < seq.len() && toks[acc] == seq[p + 1 + acc] {
                acc += 1;
            }
            if p + 1 + g < seq.len() {
                full_toks += acc + 1;
                full_rounds += 1;
            }
            let next_p = (p + acc + 1).min(seq.len());
            if next_p > p {
                drafter.ingest_aux_context(p, next_p - p, &aux[p * aux_dim..next_p * aux_dim])?;
            }
            p = next_p;
        }
        let tpr = full_toks as f64 / full_rounds.max(1) as f64;
        let avg_ms = case_ms / case_rounds.max(1) as f64;
        per_case.push((name.clone(), tpr, avg_ms));
        all_toks += full_toks;
        all_rounds += full_rounds;
        all_ms += case_ms;
    }
    let avg_tpr = all_toks as f64 / all_rounds.max(1) as f64;
    let avg_ms = all_ms / all_rounds.max(1) as f64;
    Ok((per_case, avg_tpr, avg_ms))
}

fn cmd_eval_q4(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("usage: dspark_check eval-q4 <target_aegon> <hf_draft_dir> <ref_json> [--threads N] [--max-gen N] [--long-prompt-len N]".into());
    }
    let target_aegon = &args[1];
    let hf_draft = &args[2];
    let ref_json = &args[3];
    let threads = parse_threads(args);
    let mut max_gen = 160usize;
    let mut long_len = 1152usize;
    for i in 4..args.len() {
        if args[i] == "--max-gen" && i + 1 < args.len() {
            max_gen = args[i + 1].parse().unwrap_or(160);
        }
        if args[i] == "--long-prompt-len" && i + 1 < args.len() {
            long_len = args[i + 1].parse().unwrap_or(1152);
        }
    }

    let (_gamma, layers, cases) = parse_ref_json(ref_json)?;
    let ws = WeightSource::open(&PathBuf::from(target_aegon))?;
    let model = Arc::new(Qwen35CpuModel::load(ws)?);
    let loader = DSparkLoader::open(hf_draft)?;
    loader.cfg().validate_against_target(&model.cfg)?;

    let max_ctx = (long_len + max_gen + 64).max(2048);
    let mut sess = Qwen35CpuSession::new(Arc::clone(&model), max_ctx, threads);
    sess.set_aux_hidden_layers(&layers)?;

    // Roll out greedy sequences on the Q4 target once and record committed aux hidden states
    let mut rollouts: Vec<(String, usize, Vec<u32>, Vec<f32>)> = Vec::new();
    for c in &cases {
        let prompt = &c.seq[..c.prompt_len];
        sess.reset();
        let mut sink = VecAuxSink { aux: Vec::new() };
        sess.prefill_tokens_with_aux(prompt, Some(&mut sink))?;
        let mut seq = prompt.to_vec();
        let mut next = argmax(&sess.logits);
        seq.push(next);
        for _ in 1..max_gen {
            if model.cfg.eos_token_ids.contains(&next) {
                break;
            }
            sess.forward_token(next, true)?;
            sink.aux.extend_from_slice(sess.verify_aux_hidden(0));
            next = argmax(&sess.logits);
            seq.push(next);
        }
        // Ingest final token's aux if needed (only seq[..seq.len()-1] have target aux; last is un-fed)
        // Ensure aux has at least seq.len()-1 rows; add last row too so next_p == seq.len() stays valid
        sess.forward_token(*seq.last().unwrap(), false)?;
        sink.aux.extend_from_slice(sess.verify_aux_hidden(0));
        rollouts.push((c.name.clone(), c.prompt_len, seq, sink.aux));
    }

    // Also add one long context rollout (> 1024 tokens) so 256/512/1024 windows actually truncate!
    if long_len > 0 {
        // Repeat the math prompt body + generated context to reach ~long_len tokens cleanly
        let mut long_prompt = Vec::with_capacity(long_len);
        let base_c = &cases[0];
        // Start with BOS/chat prefix from math, pad middle with repeated tokens from cases, end with math prompt
        long_prompt.extend_from_slice(&base_c.seq[..base_c.prompt_len.min(8)]);
        while long_prompt.len() + base_c.seq.len() < long_len {
            long_prompt.extend_from_slice(&base_c.seq[1..]);
        }
        let rem = long_len.saturating_sub(long_prompt.len() + base_c.prompt_len);
        if rem > 0 {
            long_prompt.extend_from_slice(&base_c.seq[1..1 + rem.min(base_c.seq.len() - 1)]);
        }
        long_prompt.extend_from_slice(&base_c.seq[..base_c.prompt_len]);
        let n0 = long_prompt.len();

        sess.reset();
        let mut sink = VecAuxSink { aux: Vec::new() };
        sess.prefill_tokens_with_aux(&long_prompt, Some(&mut sink))?;
        let mut seq = long_prompt;
        let mut next = argmax(&sess.logits);
        seq.push(next);
        let long_gen = max_gen.min(128);
        for _ in 1..long_gen {
            if model.cfg.eos_token_ids.contains(&next) {
                break;
            }
            sess.forward_token(next, true)?;
            sink.aux.extend_from_slice(sess.verify_aux_hidden(0));
            next = argmax(&sess.logits);
            seq.push(next);
        }
        sess.forward_token(*seq.last().unwrap(), false)?;
        sink.aux.extend_from_slice(sess.verify_aux_hidden(0));
        rollouts.push((format!("long_{n0}"), n0, seq, sink.aux));
    }

    println!("=== Q4 target rollouts: {} (threads={threads}) ===", target_aegon);
    for (name, n0, seq, _) in &rollouts {
        println!("  rollout {name}: prompt={n0} gen={}", seq.len() - n0);
    }

    for fmt in [
        DSparkQuantFormat::F32,
        DSparkQuantFormat::Q8G32,
        DSparkQuantFormat::Q4G32,
    ] {
        let head = DSparkTargetHead::from_weight_source(WeightSource::open(&PathBuf::from(target_aegon))?);
        let mut drafter = DSparkCpuDrafter::from_loader(&loader, head, fmt, max_ctx, threads)?;
        let wb_mb = drafter.weight_bytes() as f64 / (1024.0 * 1024.0);
        // Evaluate on the 3 reference prompts (full context)
        let (per_case, avg_tpr, avg_ms) = eval_drafter_on_rollouts(&mut drafter, &rollouts[..3], None)?;
        let parts: Vec<String> = per_case
            .iter()
            .map(|(n, tpr, ms)| format!("{n}={tpr:.2} ({ms:.1}ms)"))
            .collect();
        println!(
            "  FORMAT {:5} ({:6.1} MiB): {} | avg={:.2} tok/round ({:.1} ms/draft)",
            fmt.as_str(),
            wb_mb,
            parts.join(", "),
            avg_tpr,
            avg_ms
        );

        // Context window sensitivity on the long rollout (> 1024 tokens) for Q4 and F32
        if rollouts.len() > 3 && matches!(fmt, DSparkQuantFormat::F32 | DSparkQuantFormat::Q4G32) {
            let mut win_parts = Vec::new();
            for win in [None, Some(1024), Some(512), Some(256)] {
                let (_, wtpr, wms) = eval_drafter_on_rollouts(&mut drafter, &rollouts[3..4], win)?;
                let label = win.map_or("full".to_string(), |w| w.to_string());
                win_parts.push(format!("{label}={wtpr:.2} ({wms:.1}ms)"));
            }
            println!(
                "    CTX-WINDOW ({}, {}): {}",
                fmt.as_str(),
                rollouts[3].0,
                win_parts.join(", ")
            );
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = match args.first().map(|s| s.as_str()) {
        Some("ref-round0") => cmd_ref_round0(&args),
        Some("ref-rounds") => cmd_ref_rounds(&args),
        Some("eval-q4") => cmd_eval_q4(&args),
        _ => Err("usage: dspark_check <ref-round0|ref-rounds|eval-q4> ...".into()),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
