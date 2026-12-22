//! Measures the real cost of `forward_verify_batch` for B = 1..4 (or `SPEC_BATCHES`, up to 16)
//! against plain decode.
//!
//! Runs a plain greedy decode (recording tokens and exact logits), then replays the same token
//! stream through interleaved verify batches and commits them all, checking every verified row's
//! logits BIT-FOR-BIT against plain decode.
//!
//! Usage: spec_cost <model> <vulkan|hexagon> [dsp_dir] [tokens] [prompt]
//! Environment:
//!   SPEC_BATCHES=1-16   Comma-separated sizes or lo-hi ranges (default: 1-4; max 16)
//!   SPEC_ROUNDS=<N>     Minimum timed+warmup steps per B when SPEC_BATCHES is set (default: 7)
//!   SPEC_ARGMAX=1       Also benchmarks the greedy (argmax) API on dense sessions
//!   SPEC_ARGMAX=2       Adds a fresh session running greedy first, then full-score second
//!   AEGON_VK_Q4_VERIFY_B16=lane|b8   Select Q4_G32 B=5..16 Vulkan DP4A kernel variant

use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::ModelArch;
use aegon_core::weights::WeightSource;
use aegon_hexagon::gemma4_dsp::{Gemma4HexagonModel, Gemma4HexagonSession};
use aegon_hexagon::qwen35_dsp::{Qwen35HexagonModel, Qwen35HexagonSession};
use aegon_hexagon::qwen4_moe_dsp::{Qwen4MoeHexagonModel, Qwen4MoeHexagonSession};
use aegon_vulkan::gemma4_vk::{Gemma4VulkanModel, Gemma4VulkanSession};
use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};
use aegon_vulkan::qwen4_moe_vk::{Qwen4MoeVulkanModel, Qwen4MoeVulkanSession};

const MAX_CTX: usize = 1024;
const MAX_B: usize = 16;
const PROMPT: &str = "Explain how a sailing boat can travel against the wind, for a curious teenager.";

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

fn diff_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn flush_all() {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
}

/// `(median, p10)` in milliseconds.
fn summary(v: &mut [f64]) -> (f64, f64) {
    if v.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[v.len() / 10])
}

/// Parse `SPEC_BATCHES` (e.g. `1-16`, `1,4,8,12,16`, `1-4,8,12,16`).
/// Returns `(batches_sorted_unique, interleaved_order, explicit_env)`.
fn parse_spec_batches() -> Result<(Vec<usize>, Vec<usize>, bool), String> {
    let Ok(raw) = std::env::var("SPEC_BATCHES") else {
        return Ok((vec![1, 2, 3, 4], vec![4, 1, 2, 3], false));
    };
    if raw.trim().is_empty() {
        return Ok((vec![1, 2, 3, 4], vec![4, 1, 2, 3], false));
    }
    let mut seen = [false; MAX_B + 1];
    for part in raw.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = p.split_once('-') {
            let lo: usize = lo_s.trim().parse().map_err(|_| format!("invalid SPEC_BATCHES range '{p}'"))?;
            let hi: usize = hi_s.trim().parse().map_err(|_| format!("invalid SPEC_BATCHES range '{p}'"))?;
            if lo < 1 || hi > MAX_B || lo > hi {
                return Err(format!("SPEC_BATCHES range '{p}' out of bounds (1..={MAX_B})"));
            }
            for b in lo..=hi {
                seen[b] = true;
            }
        } else {
            let b: usize = p.parse().map_err(|_| format!("invalid SPEC_BATCHES entry '{p}'"))?;
            if b < 1 || b > MAX_B {
                return Err(format!("SPEC_BATCHES entry '{p}' out of bounds (1..={MAX_B})"));
            }
            seen[b] = true;
        }
    }
    let sorted: Vec<usize> = (1..=MAX_B).filter(|&b| seen[b]).collect();
    if sorted.is_empty() {
        return Err("SPEC_BATCHES produced an empty list".into());
    }
    // Interleave large and small batch sizes (max, min, max-1, min+1, ...) so thermal drift affects all B evenly.
    let mut order = Vec::with_capacity(sorted.len());
    let mut lo = 0usize;
    let mut hi = sorted.len() - 1;
    while lo <= hi {
        order.push(sorted[hi]);
        if hi > lo {
            order.push(sorted[lo]);
        }
        if hi == 0 {
            break;
        }
        lo += 1;
        hi -= 1;
    }
    Ok((sorted, order, true))
}

macro_rules! measure {
    ($s:expr, $ids:expr, $n:expr, $batches:expr, $order:expr, $explicit:expr, $min_rounds:expr) => {{
        let (s, ids, n, batches, order, explicit, min_rounds) =
            (&mut $s, &$ids, $n, &$batches, &$order, $explicit, $min_rounds);
        let max_b = *batches.iter().max().unwrap_or(&4);
        if n < max_b {
            return Err(format!("tokens ({n}) must be >= max batch size ({max_b})"));
        }
        for &b in batches {
            if b > 1 && !s.can_speculative_verify(b) {
                return Err(format!("session does not support verify batch size B={b}"));
            }
        }
        eprintln!("[full] prefill {} tokens + plain decode {n} tokens...", ids.len());
        flush_all();
        s.prefill_tokens(ids)?;
        let mut toks = vec![argmax(&s.logits)];
        let mut plain_logits: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut plain = Vec::new();
        for i in 0..n {
            let t = Instant::now();
            s.forward_token(toks[i], true)?;
            plain.push(t.elapsed().as_secs_f64() * 1e3);
            plain_logits.push(s.logits.clone());
            toks.push(argmax(&s.logits));
        }
        s.reset();
        s.prefill_tokens(ids)?;
        let mut ms: Vec<Vec<f64>> = vec![Vec::new(); MAX_B + 1];
        let mut bad_am: Vec<usize> = vec![0; MAX_B + 1];
        let mut bad_bit_rows: Vec<usize> = vec![0; MAX_B + 1];
        let mut bad_bit_vals: Vec<usize> = vec![0; MAX_B + 1];
        let mut total_rows: Vec<usize> = vec![0; MAX_B + 1];
        let mut out: Vec<Vec<f32>> = Vec::new();
        let mut at = 0usize;
        let mut round = 0usize;
        let mut total_checked = 0usize;

        let target_rounds = if explicit {
            min_rounds * order.len()
        } else {
            usize::MAX // single pass up to n, matching legacy default
        };
        if explicit {
            eprintln!("[full] running {min_rounds} interleaved rounds x {} sizes ({target_rounds} steps)...", order.len());
            flush_all();
        }

        loop {
            if explicit {
                if round >= target_rounds {
                    break;
                }
            } else if at + max_b > n {
                break;
            }
            let b = order[round % order.len()];
            if at + b > n {
                // Reuse the recorded token stream seamlessly from the start of generation.
                s.reset();
                s.prefill_tokens(ids)?;
                at = 0;
            }
            round += 1;
            let t = Instant::now();
            if b == 1 {
                s.forward_token(toks[at], true)?;
                ms[1].push(t.elapsed().as_secs_f64() * 1e3);
                bad_am[1] += usize::from(argmax(&s.logits) != toks[at + 1]);
                let db = diff_bits(&s.logits, &plain_logits[at]);
                if db != 0 {
                    bad_bit_rows[1] += 1;
                    bad_bit_vals[1] += db;
                }
                total_rows[1] += 1;
            } else {
                s.forward_verify_batch(&toks[at..at + b], &mut out)?;
                s.commit_verify(b, b)?;
                ms[b].push(t.elapsed().as_secs_f64() * 1e3);
                for j in 0..b {
                    bad_am[b] += usize::from(argmax(&out[j]) != toks[at + j + 1]);
                    let db = diff_bits(&out[j], &plain_logits[at + j]);
                    if db != 0 {
                        bad_bit_rows[b] += 1;
                        bad_bit_vals[b] += db;
                    }
                }
                total_rows[b] += b;
            }
            at += b;
            total_checked += b;
            if explicit && round % order.len() == 0 {
                let cyc = round / order.len();
                eprintln!("[full] completed round {cyc}/{min_rounds} ({total_checked} rows checked)");
                flush_all();
            }
        }
        // The first two steps of each size pay for allocation and warm-up.
        for v in ms.iter_mut().chain([&mut plain]) {
            if v.len() > 2 {
                v.drain(..2);
            }
        }
        let p = summary(&mut plain);
        println!("plain   median {:7.1} ms  p10 {:7.1} ms", p.0, p.1);
        for &b in batches {
            let count = ms[b].len();
            let m = summary(&mut ms[b]);
            println!(
                "B={b:<2}    median {:7.1} ms  p10 {:7.1} ms  = {:.2}x plain  ({count} steps)  bit_diff={}/{} rows ({} vals)",
                m.0,
                m.1,
                m.0 / p.0,
                bad_bit_rows[b],
                total_rows[b],
                bad_bit_vals[b]
            );
        }
        let sum_am: usize = bad_am.iter().sum();
        let sum_bit_rows: usize = bad_bit_rows.iter().sum();
        let sum_bit_vals: usize = bad_bit_vals.iter().sum();
        println!("argmax differences vs plain decode: {sum_am} of {total_checked}");
        println!("logit bit mismatches vs plain decode: {sum_bit_rows} rows ({sum_bit_vals} floats) of {total_checked}");
        println!("text: {}", s.model.tokenizer.decode(&toks).replace('\n', " "));
        flush_all();
    }};
}

macro_rules! measure_argmax {
    ($s:expr, $ids:expr, $n:expr, $batches:expr, $order:expr, $explicit:expr, $min_rounds:expr) => {{
        let (s, ids, n, batches, order, explicit, min_rounds) =
            (&mut $s, &$ids, $n, &$batches, &$order, $explicit, $min_rounds);
        let max_b = *batches.iter().max().unwrap_or(&4);
        if n < max_b {
            return Err(format!("[argmax] tokens ({n}) must be >= max batch size ({max_b})"));
        }
        for &b in batches {
            if b > 1 && !s.can_speculative_verify(b) {
                return Err(format!("[argmax] session does not support verify batch size B={b}"));
            }
        }
        eprintln!("[argmax] prefill {} tokens + plain argmax {n} tokens...", ids.len());
        flush_all();
        s.prefill_tokens(ids)?;
        let mut toks = vec![argmax(&s.logits)];
        let mut plain_am = Vec::new();
        for i in 0..n {
            let t = Instant::now();
            let next = s.forward_token_argmax(toks[i])?;
            plain_am.push(t.elapsed().as_secs_f64() * 1e3);
            toks.push(next);
        }
        s.reset();
        s.prefill_tokens(ids)?;
        let mut ms: Vec<Vec<f64>> = vec![Vec::new(); MAX_B + 1];
        let mut bad_am: Vec<usize> = vec![0; MAX_B + 1];
        let mut total_rows: Vec<usize> = vec![0; MAX_B + 1];
        let mut out: Vec<u32> = Vec::new();
        let mut at = 0usize;
        let mut round = 0usize;
        let mut total_checked = 0usize;
        let target_rounds = if explicit { min_rounds * order.len() } else { usize::MAX };
        if explicit {
            eprintln!("[argmax] running {min_rounds} interleaved rounds x {} sizes ({target_rounds} steps)...", order.len());
            flush_all();
        }

        loop {
            if explicit {
                if round >= target_rounds {
                    break;
                }
            } else if at + max_b > n {
                break;
            }
            let b = order[round % order.len()];
            if at + b > n {
                s.reset();
                s.prefill_tokens(ids)?;
                at = 0;
            }
            round += 1;
            let t = Instant::now();
            if b == 1 {
                let next = s.forward_token_argmax(toks[at])?;
                ms[1].push(t.elapsed().as_secs_f64() * 1e3);
                if next != toks[at + 1] {
                    bad_am[1] += 1;
                    println!("[argmax] B=1 step {at}: got {next}, plain decode gave {}", toks[at + 1]);
                }
                total_rows[1] += 1;
            } else {
                s.forward_verify_argmax(&toks[at..at + b], &mut out)?;
                s.commit_verify(b, b)?;
                ms[b].push(t.elapsed().as_secs_f64() * 1e3);
                for j in 0..b {
                    if out[j] != toks[at + j + 1] {
                        bad_am[b] += 1;
                        println!("[argmax] B={b} step {at}+{j}: got {}, plain decode gave {}", out[j], toks[at + j + 1]);
                    }
                }
                total_rows[b] += b;
            }
            at += b;
            total_checked += b;
            if explicit && round % order.len() == 0 {
                let cyc = round / order.len();
                eprintln!("[argmax] completed round {cyc}/{min_rounds} ({total_checked} rows checked)");
                flush_all();
            }
        }
        for v in ms.iter_mut().chain([&mut plain_am]) {
            if v.len() > 2 {
                v.drain(..2);
            }
        }
        let p = summary(&mut plain_am);
        println!("[argmax] plain   median {:7.1} ms  p10 {:7.1} ms", p.0, p.1);
        for &b in batches {
            let count = ms[b].len();
            let m = summary(&mut ms[b]);
            println!(
                "[argmax] B={b:<2}    median {:7.1} ms  p10 {:7.1} ms  = {:.2}x plain  ({count} steps)  diff={}/{}",
                m.0,
                m.1,
                m.0 / p.0,
                bad_am[b],
                total_rows[b]
            );
        }
        let sum_am: usize = bad_am.iter().sum();
        println!("[argmax] text: {}", s.model.tokenizer.decode(&toks).replace('\n', " "));
        println!("[argmax] differences vs plain decode: {sum_am} of {total_checked}");
        flush_all();
    }};
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        return Err("usage: spec_cost <model> <vulkan|hexagon> [dsp_dir] [tokens] [prompt]".into());
    }
    let dsp = a.get(3).map_or(".", String::as_str);
    let n: usize = match a.get(4) {
        Some(s) => s
            .parse::<usize>()
            .ok()
            .filter(|&v| v >= 1)
            .ok_or_else(|| format!("invalid tokens argument '{s}' (expected positive integer)"))?,
        None => 120,
    };
    let prompt = a.get(5).map_or(PROMPT, String::as_str);
    let (batches, order, explicit_batches) = parse_spec_batches()?;
    let min_rounds: usize = match std::env::var("SPEC_ROUNDS") {
        Ok(raw) if !raw.trim().is_empty() => raw
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&v| v >= 1)
            .ok_or_else(|| format!("invalid SPEC_ROUNDS '{raw}' (expected positive integer)"))?,
        _ => 7,
    };
    let (bench_argmax, bench_argmax_first) = match std::env::var("SPEC_ARGMAX") {
        Ok(raw) => match raw.trim() {
            "" | "0" => (false, false),
            "1" => (true, false),
            "2" => (true, true),
            other => return Err(format!("invalid SPEC_ARGMAX '{other}' (expected 0, 1, or 2)")),
        },
        Err(_) => (false, false),
    };

    let w = WeightSource::open(Path::new(&a[1]))?;
    let hex = match a[2].as_str() {
        "hexagon" => true,
        "vulkan" => false,
        other => return Err(format!("unknown backend {other}")),
    };
    let gemma = matches!(w.arch(), ModelArch::Gemma4);
    let text = if gemma {
        format!("<|turn>user\n{prompt}<turn|>\n<|turn>model\n")
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
    };
    println!("== {} {} | batches={:?}", a[1], a[2], batches);
    flush_all();
    macro_rules! go {
        ($m:expr, $s:ident $(, $thr:expr)?) => {{
            let m = Arc::new($m);
            let ids = m.tokenizer.encode(&text, true);
            let mut s = $s::new(m, MAX_CTX $(, $thr)?)?;
            measure!(s, ids, n, batches, order, explicit_batches, min_rounds)
        }};
    }
    macro_rules! go_vk_dense {
        ($m:expr, $s:ident, $print_kern:expr $(, $thr:expr)?) => {{
            let m = Arc::new($m);
            $print_kern(&m);
            flush_all();
            let ids = m.tokenizer.encode(&text, true);
            let mut s = $s::new(m, MAX_CTX $(, $thr)?)?;
            measure!(s, ids, n, batches, order, explicit_batches, min_rounds);
            if bench_argmax {
                s.reset();
                measure_argmax!(s, ids, n, batches, order, explicit_batches, min_rounds);
            }
            if bench_argmax_first {
                let m2 = Arc::clone(&s.model);
                let mut s = $s::new(m2, MAX_CTX $(, $thr)?)?;
                measure_argmax!(s, ids, n, batches, order, explicit_batches, min_rounds);
                s.reset();
                measure!(s, ids, n, batches, order, explicit_batches, min_rounds);
            }
        }};
    }
    match (w.arch(), hex) {
        (ModelArch::Gemma4, true) => {
            go_vk_dense!(Gemma4HexagonModel::load(w, dsp, MAX_CTX)?, Gemma4HexagonSession, |_| println!("kernel: hexagon"), 4)
        }
        (ModelArch::Gemma4, false) => {
            go_vk_dense!(Gemma4VulkanModel::load(w, MAX_CTX)?, Gemma4VulkanSession, |m: &Arc<Gemma4VulkanModel>| {
                println!("kernel: vulkan/{} ({})", m.vk.verify_kernel_label(), m.vk.device_name);
            }, 4)
        }
        (ModelArch::Qwen35 | ModelArch::GqaDense, true) => {
            go_vk_dense!(Qwen35HexagonModel::load(w, dsp, MAX_CTX)?, Qwen35HexagonSession, |_| println!("kernel: hexagon"), 4)
        }
        (ModelArch::Qwen35 | ModelArch::GqaDense, false) => {
            go_vk_dense!(Qwen35VulkanModel::load(w, MAX_CTX)?, Qwen35VulkanSession, |m: &Arc<Qwen35VulkanModel>| {
                println!("kernel: vulkan/{} ({})", m.vk.verify_kernel_label(), m.vk.device_name);
            })
        }
        (ModelArch::Qwen4Moe, true) => {
            if bench_argmax {
                return Err("SPEC_ARGMAX is only supported for dense models".into());
            }
            go!(Qwen4MoeHexagonModel::load(w, dsp, MAX_CTX)?, Qwen4MoeHexagonSession, 4)
        }
        (ModelArch::Qwen4Moe, false) => {
            if bench_argmax {
                return Err("SPEC_ARGMAX is only supported for dense models".into());
            }
            let m = Arc::new(Qwen4MoeVulkanModel::load(w, MAX_CTX)?);
            println!("kernel: vulkan/{} ({})", m.vk.verify_kernel_label(), m.vk.device_name);
            flush_all();
            let ids = m.tokenizer.encode(&text, true);
            let mut s = Qwen4MoeVulkanSession::new(m, MAX_CTX, 4)?;
            measure!(s, ids, n, batches, order, explicit_batches, min_rounds);
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        flush_all();
        std::process::exit(1);
    }
}
