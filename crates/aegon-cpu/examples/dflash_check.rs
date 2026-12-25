use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::dflash::DFlashLoader;
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink};
use aegon_core::mtp_weights::{SafetensorDtype, SafetensorsFile};
use aegon_core::weights::WeightSource;
use aegon_cpu::dflash::{DFlashCpuDrafter, DFlashQuantFormat};
use aegon_cpu::dspark::DSparkTargetHead;

fn parse_threads(args: &[String]) -> usize {
    for i in 0..args.len() {
        if args[i] == "--threads"
            && i + 1 < args.len()
            && let Ok(n) = args[i + 1].parse::<usize>()
        {
            return n.max(1);
        }
    }
    16
}

fn parse_quant(args: &[String]) -> DFlashQuantFormat {
    for i in 0..args.len() {
        if args[i] == "--quant" && i + 1 < args.len() {
            return match args[i + 1].to_ascii_lowercase().as_str() {
                "f32" => DFlashQuantFormat::F32,
                "q8" | "q8g32" => DFlashQuantFormat::Q8G32,
                "q4" | "q4g32" => DFlashQuantFormat::Q4G32,
                "q4mse" => DFlashQuantFormat::Q4G32Mse,
                _ => DFlashQuantFormat::F32,
            };
        }
    }
    DFlashQuantFormat::F32
}

fn read_i32_vec(st: &SafetensorsFile, name: &str) -> Result<(Vec<usize>, Vec<i32>), String> {
    let (info, raw) = st.tensor_bytes(name)?;
    let out = match info.dtype {
        SafetensorDtype::I32 => raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        SafetensorDtype::I64 => raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32)
            .collect(),
        other => {
            return Err(format!("tensor '{name}' expected I32/I64, got {other:?}"));
        }
    };
    Ok((info.shape.clone(), out))
}

fn read_f32_vec(st: &SafetensorsFile, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
    let (info, raw) = st.tensor_bytes(name)?;
    if info.dtype != SafetensorDtype::F32 {
        return Err(format!(
            "tensor '{name}' expected F32, got {:?}",
            info.dtype
        ));
    }
    let out = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ok((info.shape.clone(), out))
}

fn open_target_head(path: &str) -> Result<DSparkTargetHead, String> {
    let p = PathBuf::from(path);
    if p.is_dir() {
        DSparkTargetHead::from_hf_dir(&p)
    } else {
        Ok(DSparkTargetHead::from_weight_source(WeightSource::open(&p)?))
    }
}

fn eval_horizons_cached(
    drafter: &mut DFlashCpuDrafter,
    prompt_len: usize,
    seq: &[u32],
    taps: &[f32],
    horizons: &[usize],
) -> Result<(Vec<(usize, usize, f64)>, f64), String> {
    let aux_dim = drafter.cfg.aux_dim();
    let b = drafter.cfg.block_size;
    let n_pred = drafter.cfg.max_draft_tokens();

    let mut visited: Vec<usize> = Vec::new();
    let mut cache: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut total_ms = 0.0f64;
    let mut total_drafts = 0usize;

    let mut need_positions = |drafter: &mut DFlashCpuDrafter,
                              cache: &mut HashMap<usize, Vec<u32>>,
                              k: usize|
     -> Result<(usize, usize, f64), String> {
        let mut p = prompt_len;
        let mut full_toks = 0usize;
        let mut full_rounds = 0usize;
        let mut toks = Vec::new();
        let mut conf = Vec::new();
        while p + 1 < seq.len() {
            if let Entry::Vacant(e) = cache.entry(p) {
                if drafter.ctx_len() > p {
                    drafter.rollback(p);
                }
                while drafter.ctx_len() < p {
                    let cur = drafter.ctx_len();
                    let chunk = (p - cur).min(64);
                    drafter.on_aux_chunk(
                        cur,
                        chunk,
                        AuxHiddenChunk::HostF32(
                            &taps[cur * aux_dim..(cur + chunk) * aux_dim],
                        ),
                    )?;
                }
                let t0 = Instant::now();
                drafter.draft(seq[p], n_pred, &mut toks, &mut conf)?;
                total_ms += t0.elapsed().as_secs_f64() * 1e3;
                total_drafts += 1;
                visited.push(p);
                e.insert(toks.clone());
            }
            let ch = &cache[&p];
            let lim = k.min(ch.len());
            let mut acc = 0usize;
            while acc < lim && p + 1 + acc < seq.len() && ch[acc] == seq[p + 1 + acc] {
                acc += 1;
            }
            if p + b + 1 < seq.len() {
                full_toks += acc + 1;
                full_rounds += 1;
            }
            p += acc + 1;
        }
        let tpr = full_toks as f64 / full_rounds.max(1) as f64;
        Ok((full_toks, full_rounds, tpr))
    };

    drafter.reset();
    let mut out = Vec::with_capacity(horizons.len());
    for &k in horizons {
        out.push(need_positions(drafter, &mut cache, k)?);
    }
    let avg_ms = total_ms / total_drafts.max(1) as f64;
    Ok((out, avg_ms))
}

fn cmd_ref_fixtures(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err(
            "usage: dflash_check ref-fixtures <target_hf_or_aegon> <draft_dir> <fixture1.safetensors> ... [--threads N] [--quant f32|q8|q4|q4mse]"
                .into(),
        );
    }
    let target_path = &args[1];
    let draft_dir = &args[2];
    let threads = parse_threads(args);
    let fmt = parse_quant(args);

    let mut fixtures = Vec::new();
    let mut i = 3usize;
    while i < args.len() {
        if matches!(args[i].as_str(), "--threads" | "--quant") {
            i += 2;
        } else {
            fixtures.push(args[i].clone());
            i += 1;
        }
    }
    if fixtures.is_empty() {
        return Err("no fixture .safetensors paths provided".into());
    }

    let loader = DFlashLoader::open(draft_dir)?;
    let head = open_target_head(target_path)?;
    let mut drafter = DFlashCpuDrafter::from_loader(&loader, head, fmt, 4096, threads)?;

    let b = drafter.cfg.block_size;
    let n_pred = drafter.cfg.max_draft_tokens();
    let hs = drafter.cfg.hidden_size;
    let aux_dim = drafter.cfg.aux_dim();
    let top_k = drafter.cfg.selector.map_or(1, |s| s.top_k);

    let mut total_rounds = 0usize;
    let mut exact_chain_rounds = 0usize;
    let mut exact_top1_rows = 0usize;
    let mut exact_topk_rows = 0usize;
    let mut total_pred_rows = 0usize;
    let mut global_max_h_err = 0.0f32;
    let mut global_max_u_err = 0.0f32;
    let mut global_max_m_err = 0.0f32;
    let mut global_max_s_err = 0.0f32;

    for fpath in &fixtures {
        let st = SafetensorsFile::open(fpath)?;
        let (_, seq_i32) = read_i32_vec(&st, "seq_ids")?;
        let seq: Vec<u32> = seq_i32.iter().map(|&x| x as u32).collect();
        let (taps_shape, taps) = read_f32_vec(&st, "taps")?;
        if taps_shape.len() != 3 || taps_shape[1] * taps_shape[2] != aux_dim {
            return Err(format!(
                "{fpath}: taps shape {:?} incompatible with aux_dim={aux_dim}",
                taps_shape
            ));
        }
        let (_, round_pos) = read_i32_vec(&st, "round_positions")?;
        let (_, ref_hidden) = read_f32_vec(&st, "round_hidden_normed")?;
        let (_, ref_top_ids) = read_i32_vec(&st, "round_top16_ids")?;
        let (_, ref_top_logits) = read_f32_vec(&st, "round_top16_logits")?;
        let (_, ref_mass) = read_f32_vec(&st, "round_top16_mass")?;
        let (_, ref_chain) = read_i32_vec(&st, "round_chain_greedy")?;
        let ref_g_scores = if st.tensor_info("round_chain_greedy_scores").is_some() {
            Some(read_f32_vec(&st, "round_chain_greedy_scores")?.1)
        } else {
            None
        };

        drafter.reset();
        let mut ingested = 0usize;
        let mut f_max_h = 0.0f32;
        let mut f_max_s = 0.0f32;
        let mut f_chain_ok = 0usize;
        let mut f_top1_ok = 0usize;
        let mut f_topk_ok = 0usize;
        let n_rounds = round_pos.len();
        let t_fix = Instant::now();

        for (r_idx, &p_i32) in round_pos.iter().enumerate() {
            let p = p_i32 as usize;
            while ingested < p {
                let chunk = (p - ingested).min(64);
                drafter.on_aux_chunk(
                    ingested,
                    chunk,
                    AuxHiddenChunk::HostF32(
                        &taps[ingested * aux_dim..(ingested + chunk) * aux_dim],
                    ),
                )?;
                ingested += chunk;
            }
            let anchor = seq[p];
            let det = drafter.draft_detailed(anchor, n_pred)?;

            let rh = &ref_hidden[r_idx * b * hs..(r_idx + 1) * b * hs];
            let mut r_max_h = 0.0f32;
            for (&a, &b_) in det.hidden.iter().zip(rh.iter()) {
                r_max_h = r_max_h.max((a - b_).abs());
            }
            f_max_h = f_max_h.max(r_max_h);
            global_max_h_err = global_max_h_err.max(r_max_h);

            let ref_ch: Vec<u32> = ref_chain[r_idx * n_pred..(r_idx + 1) * n_pred]
                .iter()
                .map(|&x| x as u32)
                .collect();
            total_rounds += 1;
            if det.tokens == ref_ch {
                exact_chain_rounds += 1;
                f_chain_ok += 1;
            } else {
                println!(
                    "  MISMATCH {fpath} round={r_idx} P={p}: got={:?} ref={:?}",
                    det.tokens, ref_ch
                );
            }

            for d in 0..n_pred {
                total_pred_rows += 1;
                let ref_row_off = (r_idx * b + (d + 1)) * top_k;
                let our_row_off = d * top_k;
                if det.top_ids[our_row_off] == ref_top_ids[ref_row_off] as u32 {
                    exact_top1_rows += 1;
                    f_top1_ok += 1;
                }
                let mut all_k = true;
                for c in 0..top_k {
                    if det.top_ids[our_row_off + c] != ref_top_ids[ref_row_off + c] as u32 {
                        all_k = false;
                    }
                    global_max_u_err = global_max_u_err
                        .max((det.top_logits[our_row_off + c] - ref_top_logits[ref_row_off + c]).abs());
                }
                if all_k {
                    exact_topk_rows += 1;
                    f_topk_ok += 1;
                }
                global_max_m_err =
                    global_max_m_err.max((det.top_mass[d] - ref_mass[r_idx * n_pred + d]).abs());
            }

            if let Some(rgs) = &ref_g_scores {
                let ref_s = &rgs[r_idx * n_pred * top_k..(r_idx + 1) * n_pred * top_k];
                for (&a, &b_) in det.selector_scores.iter().zip(ref_s.iter()) {
                    let e = (a - b_).abs();
                    f_max_s = f_max_s.max(e);
                    global_max_s_err = global_max_s_err.max(e);
                }
            }
        }

        println!(
            "FIXTURE {} fmt={} chain_exact={}/{} top1_exact={}/{} top16_exact={}/{} max_h_err={:.3e} max_s_err={:.3e} ({:.1}s)",
            fpath,
            fmt.as_str(),
            f_chain_ok,
            n_rounds,
            f_top1_ok,
            n_rounds * n_pred,
            f_topk_ok,
            n_rounds * n_pred,
            f_max_h,
            f_max_s,
            t_fix.elapsed().as_secs_f64()
        );
        let _ = io::stdout().flush();
    }

    println!(
        "TOTAL fmt={} weight_mib={:.1} chain_exact={}/{} top1_exact={}/{} topk_exact={}/{} max_h_err={:.3e} max_u_err={:.3e} max_m_err={:.3e} max_s_err={:.3e}",
        fmt.as_str(),
        drafter.weight_bytes() as f64 / (1024.0 * 1024.0),
        exact_chain_rounds,
        total_rounds,
        exact_top1_rows,
        total_pred_rows,
        exact_topk_rows,
        total_pred_rows,
        global_max_h_err,
        global_max_u_err,
        global_max_m_err,
        global_max_s_err
    );
    Ok(())
}

fn cmd_compare_quant(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err(
            "usage: dflash_check compare-quant <target_hf_or_aegon> <draft_dir> <fixture1.safetensors> ... [--threads N]"
                .into(),
        );
    }
    let target_path = &args[1];
    let draft_dir = &args[2];
    let threads = parse_threads(args);
    let mut fixtures = Vec::new();
    let mut i = 3usize;
    while i < args.len() {
        if args[i] == "--threads" {
            i += 2;
        } else {
            fixtures.push(args[i].clone());
            i += 1;
        }
    }
    let loader = DFlashLoader::open(draft_dir)?;
    let n_pred = loader.cfg().max_draft_tokens();
    let horizons: Vec<usize> = [3usize, 5, 7, 15]
        .into_iter()
        .filter(|&k| k <= n_pred)
        .collect();

    let mut loaded_fix = Vec::new();
    for fpath in &fixtures {
        let st = SafetensorsFile::open(fpath)?;
        let (_, prompt_ids) = read_i32_vec(&st, "prompt_ids")?;
        let (_, seq_i32) = read_i32_vec(&st, "seq_ids")?;
        let seq: Vec<u32> = seq_i32.iter().map(|&x| x as u32).collect();
        let (_, taps) = read_f32_vec(&st, "taps")?;
        let label = PathBuf::from(fpath)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(fpath)
            .to_string();
        loaded_fix.push((label, prompt_ids.len(), seq, taps));
    }

    for fmt in [
        DFlashQuantFormat::F32,
        DFlashQuantFormat::Q8G32,
        DFlashQuantFormat::Q4G32,
    ] {
        let head = open_target_head(target_path)?;
        let mut drafter = DFlashCpuDrafter::from_loader(&loader, head, fmt, 4096, threads)?;
        let wb_mb = drafter.weight_bytes() as f64 / (1024.0 * 1024.0);
        let mut agg = vec![(0usize, 0usize); horizons.len()];
        let mut ms_sum = 0.0f64;

        for (label, p_len, seq, taps) in &loaded_fix {
            let (per_h, avg_ms) =
                eval_horizons_cached(&mut drafter, *p_len, seq, taps, &horizons)?;
            ms_sum += avg_ms;
            let mut row_parts = Vec::new();
            for (idx, &(t, r, tpr)) in per_h.iter().enumerate() {
                agg[idx].0 += t;
                agg[idx].1 += r;
                row_parts.push(format!("k={}={:.3}({}/{})", horizons[idx], tpr, t, r));
            }
            println!(
                "  {} {:5}: {} ({:.1}ms/draft)",
                label,
                fmt.as_str(),
                row_parts.join("  "),
                avg_ms
            );
            let _ = io::stdout().flush();
        }

        let mut mean_parts = Vec::new();
        for (idx, &(t, r)) in agg.iter().enumerate() {
            let tpr = t as f64 / r.max(1) as f64;
            mean_parts.push(format!("k={}={:.3}({}/{})", horizons[idx], tpr, t, r));
        }
        println!(
            "QUANT {:5} ({:6.1} MiB, {:.1}ms/draft): {}",
            fmt.as_str(),
            wb_mb,
            ms_sum / loaded_fix.len().max(1) as f64,
            mean_parts.join("  ")
        );
        let _ = io::stdout().flush();
    }
    Ok(())
}

fn cmd_check_load(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("usage: dflash_check check-load <draft_dir> [--qwen4-target]".into());
    }
    let dir = &args[1];
    let loader = DFlashLoader::open(dir)?;
    let cfg = loader.cfg();
    if args.iter().any(|a| a == "--qwen4-target") {
        let q4 = Qwen4MoeConfig::from_json_bytes(b"{}")?;
        cfg.validate_against_qwen4_moe(&q4)?;
    }
    println!(
        "OK {} variant={} arch={} layers={} hs={} heads={}/{} hd={} block={} sw={:?} causal={} mask={} taps={:?} vocab={}/{} tensors={} disk_mib={:.1}",
        dir,
        cfg.variant.as_str(),
        cfg.architecture,
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.block_size,
        cfg.sliding_window,
        cfg.block_causal,
        cfg.mask_token_id,
        cfg.target_layer_ids,
        cfg.draft_vocab_size,
        cfg.vocab_size,
        loader.safetensors().tensor_count(),
        loader.disk_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = match args.first().map(|s| s.as_str()) {
        Some("ref-fixtures") => cmd_ref_fixtures(&args),
        Some("compare-quant") => cmd_compare_quant(&args),
        Some("check-load") => cmd_check_load(&args),
        _ => Err("usage: dflash_check <ref-fixtures|compare-quant|check-load> ...".into()),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
