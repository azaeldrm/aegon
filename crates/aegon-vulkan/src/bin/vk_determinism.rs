//! Determinism checker for Vulkan `Qwen35VulkanModel` (LFM3, Qwen3.5, MiniCPM5, Granite, etc.).
//!
//! Usage:
//!   vk_determinism <model.aegon> <prompt file> <repeats> [decode steps, default 4]
//!
//! In one process, repeats:
//!   1. `session.reset()`
//!   2. `session.prefill_tokens(&prompt_tokens)`
//!   3. Hash exact logits bits and every live per-layer state/KV buffer range
//!   4. Run `decode_steps` single-token decodes with a fixed token list (repeat 0's greedy argmax),
//!      hashing logits bits at each step
//!
//! Prints one line per repeat (`ok` or the FIRST differing stage, layer, differing value count,
//! and max abs difference) plus a final summary count.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::chat::ChatTemplate;
use aegon_core::quant::f16_to_f32;
use aegon_core::weights::WeightSource;
use aegon_vulkan::qwen35_vk::{
    LayerBufferSlice, Qwen35VulkanModel, Qwen35VulkanSession, StateElemKind,
};

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        h = (h ^ w).wrapping_mul(0x100000001b3);
        i += 8;
    }
    while i < bytes.len() {
        h = (h ^ bytes[i] as u64).wrapping_mul(0x100000001b3);
        i += 1;
    }
    h
}

#[inline]
fn hash_f32_slice(vals: &[f32]) -> u64 {
    let bytes = unsafe {
        std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
    };
    fnv1a_64(bytes)
}

#[inline]
fn argmax_f32(vals: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn diff_f32_slices(a: &[f32], b: &[f32]) -> (usize, f32) {
    let mut n_diff = 0usize;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() {
            n_diff += 1;
            let d = (x - y).abs();
            if d.is_nan() {
                max_abs = f32::NAN;
            } else if !max_abs.is_nan() && d > max_abs {
                max_abs = d;
            }
        }
    }
    (n_diff, max_abs)
}

fn diff_state_slice(a: &[u8], b: &[u8], kind: StateElemKind) -> (usize, f32) {
    let mut n_diff = 0usize;
    let mut max_abs = 0.0f32;
    match kind {
        StateElemKind::F32 => {
            for (ca, cb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                let ua = u32::from_le_bytes([ca[0], ca[1], ca[2], ca[3]]);
                let ub = u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]);
                if ua != ub {
                    n_diff += 1;
                    let d = (f32::from_bits(ua) - f32::from_bits(ub)).abs();
                    if d.is_nan() {
                        max_abs = f32::NAN;
                    } else if !max_abs.is_nan() && d > max_abs {
                        max_abs = d;
                    }
                }
            }
        }
        StateElemKind::F16 => {
            for (ca, cb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                let ha = u16::from_le_bytes([ca[0], ca[1]]);
                let hb = u16::from_le_bytes([cb[0], cb[1]]);
                if ha != hb {
                    n_diff += 1;
                    let d = (f16_to_f32(ha) - f16_to_f32(hb)).abs();
                    if d.is_nan() {
                        max_abs = f32::NAN;
                    } else if !max_abs.is_nan() && d > max_abs {
                        max_abs = d;
                    }
                }
            }
        }
        StateElemKind::I8 => {
            for (&xa, &xb) in a.iter().zip(b.iter()) {
                if xa != xb {
                    n_diff += 1;
                    let d = ((xa as i8 as i32) - (xb as i8 as i32)).abs() as f32;
                    if d > max_abs {
                        max_abs = d;
                    }
                }
            }
        }
    }
    (n_diff, max_abs)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 || args.len() > 5 {
        eprintln!(
            "Usage: {} <model.aegon> <prompt file> <repeats> [decode steps, default 4]",
            args.first().map(|s| s.as_str()).unwrap_or("vk_determinism")
        );
        std::process::exit(2);
    }
    let model_path = &args[1];
    let prompt_path = &args[2];
    let repeats: usize = args[3].parse()?;
    let decode_steps: usize = if args.len() >= 5 { args[4].parse()? } else { 4 };
    if repeats == 0 {
        eprintln!("repeats must be >= 1");
        std::process::exit(2);
    }

    let raw_prompt = std::fs::read_to_string(prompt_path)?;
    let t_load = Instant::now();
    let weights = WeightSource::open(Path::new(model_path))?;
    let max_ctx_env: usize = std::env::var("AEGON_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);

    // Load model with enough context for prompt + decode steps.
    let tmp_tok = weights.load_tokenizer()?;
    let formatted_prompt = if std::env::var("AEGON_RAW_PROMPT").map(|v| v == "1").unwrap_or(false) {
        raw_prompt.clone()
    } else {
        ChatTemplate::from_weights(&weights)?.format_user_turn(&raw_prompt, false)
    };
    let prompt_tokens = tmp_tok.encode(&formatted_prompt, true);
    drop(tmp_tok);
    if prompt_tokens.is_empty() {
        return Err("prompt encoded to 0 tokens".into());
    }
    let max_ctx = max_ctx_env.max(prompt_tokens.len() + decode_steps + 16);

    let model = Arc::new(Qwen35VulkanModel::load(weights, max_ctx)?);
    let mut session = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx)?;
    eprintln!(
        "Loaded {} on {} (UMA={}, DP4A={}, verify={:?}) in {:.1} ms | prompt={} tok, max_ctx={}, repeats={}, decode_steps={}",
        model_path,
        model.vk.device_name,
        model.vk.is_uma,
        model.vk.has_dp4a,
        model.vk.verify_kernel,
        t_load.elapsed().as_secs_f64() * 1e3,
        prompt_tokens.len(),
        max_ctx,
        repeats,
        decode_steps
    );

    let mut ref_prefill_logits: Vec<f32> = Vec::new();
    let mut ref_prefill_logits_hash: u64 = 0;
    let mut ref_state_bytes: Vec<u8> = Vec::new();
    let mut ref_slices: Vec<LayerBufferSlice> = Vec::new();
    let mut ref_slice_hashes: Vec<u64> = Vec::new();
    let mut fixed_decode_tokens: Vec<u32> = Vec::with_capacity(decode_steps);
    let mut ref_decode_logits: Vec<Vec<f32>> = Vec::with_capacity(decode_steps);
    let mut ref_decode_hashes: Vec<u64> = Vec::with_capacity(decode_steps);

    let mut cur_state_bytes: Vec<u8> = Vec::new();
    let mut n_diff_repeats = 0usize;

    for r in 0..repeats {
        let t0 = Instant::now();
        session.reset();
        session.prefill_tokens(&prompt_tokens)?;
        let t_prefill = t0.elapsed().as_secs_f64() * 1e3;

        let slices = session.read_live_state_and_kv(&mut cur_state_bytes)?;
        let prefill_logits_hash = hash_f32_slice(&session.logits);

        if r == 0 {
            ref_prefill_logits = session.logits.clone();
            ref_prefill_logits_hash = prefill_logits_hash;
            ref_state_bytes = cur_state_bytes.clone();
            ref_slices = slices;
            ref_slice_hashes = ref_slices
                .iter()
                .map(|s| fnv1a_64(&ref_state_bytes[s.byte_offset..s.byte_offset + s.byte_len]))
                .collect();

            let mut next_tok = argmax_f32(&session.logits);
            for _step in 0..decode_steps {
                fixed_decode_tokens.push(next_tok);
                session.forward_token(next_tok, true)?;
                let h = hash_f32_slice(&session.logits);
                ref_decode_hashes.push(h);
                ref_decode_logits.push(session.logits.clone());
                next_tok = argmax_f32(&session.logits);
            }
            let tot_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!(
                "repeat 0/{repeats}: ref ok (prefill={t_prefill:.1}ms total={tot_ms:.1}ms logits={ref_prefill_logits_hash:016x} decode_toks={fixed_decode_tokens:?})"
            );
            continue;
        }

        let mut first_diff: Option<String> = None;

        // 1. Check per-layer state/KV buffer ranges in layer order.
        for (idx, s) in slices.iter().enumerate() {
            let cur_sub = &cur_state_bytes[s.byte_offset..s.byte_offset + s.byte_len];
            let h = fnv1a_64(cur_sub);
            if h != ref_slice_hashes[idx] {
                let ref_sub = &ref_state_bytes[ref_slices[idx].byte_offset
                    ..ref_slices[idx].byte_offset + ref_slices[idx].byte_len];
                let (n_diff, max_abs) = diff_state_slice(cur_sub, ref_sub, s.elem_kind);
                first_diff = Some(format!(
                    "stage=prefill_state layer={} ({}) diff_vals={} max_abs={:.6e} hash={:016x}!=ref:{:016x}",
                    s.layer, s.kind, n_diff, max_abs, h, ref_slice_hashes[idx]
                ));
                break;
            }
        }

        // 2. Check prefill logits if all layer states/KV matched.
        if first_diff.is_none() && prefill_logits_hash != ref_prefill_logits_hash {
            let (n_diff, max_abs) = diff_f32_slices(&session.logits, &ref_prefill_logits);
            first_diff = Some(format!(
                "stage=prefill_logits layer=lm_head diff_vals={} max_abs={:.6e} argmax={}!=ref:{} hash={:016x}!=ref:{:016x}",
                n_diff,
                max_abs,
                argmax_f32(&session.logits),
                argmax_f32(&ref_prefill_logits),
                prefill_logits_hash,
                ref_prefill_logits_hash
            ));
        }

        // 3. Run fixed decode steps and check logits at each step.
        for (step, &tok) in fixed_decode_tokens.iter().enumerate() {
            session.forward_token(tok, true)?;
            if first_diff.is_none() {
                let h = hash_f32_slice(&session.logits);
                if h != ref_decode_hashes[step] {
                    let (n_diff, max_abs) =
                        diff_f32_slices(&session.logits, &ref_decode_logits[step]);
                    first_diff = Some(format!(
                        "stage=decode_step_{} layer=lm_head diff_vals={} max_abs={:.6e} argmax={}!=ref:{} hash={:016x}!=ref:{:016x}",
                        step,
                        n_diff,
                        max_abs,
                        argmax_f32(&session.logits),
                        argmax_f32(&ref_decode_logits[step]),
                        h,
                        ref_decode_hashes[step]
                    ));
                }
            }
        }

        let tot_ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Some(msg) = first_diff {
            n_diff_repeats += 1;
            println!("repeat {r}/{repeats}: DIFF {msg} (prefill={t_prefill:.1}ms total={tot_ms:.1}ms)");
        } else {
            println!("repeat {r}/{repeats}: ok (prefill={t_prefill:.1}ms total={tot_ms:.1}ms)");
        }
    }

    println!(
        "SUMMARY: {}/{} repeats matched reference ({} differing)",
        repeats - n_diff_repeats,
        repeats,
        n_diff_repeats
    );
    Ok(())
}
