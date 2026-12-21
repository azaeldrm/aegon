//! Measures the real cost of `forward_verify_batch` for B = 1..4 against plain decode.
//!
//! Runs a plain greedy decode, then replays the same tokens through verify batches and commits
//! them all, checking every verified row still predicts the recorded token.
//!
//! Usage: spec_cost <model> <vulkan|hexagon> [dsp_dir] [tokens] [prompt]
//! Environment: SPEC_ARGMAX=1 also benchmarks the greedy (argmax) API on dense sessions; SPEC_ARGMAX=2 adds a fresh
//! session that runs the greedy path first and the full-score path second.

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

/// `(median, p10)` in milliseconds.
fn summary(v: &mut [f64]) -> (f64, f64) {
    if v.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[v.len() / 10])
}

macro_rules! measure {
    ($s:expr, $ids:expr, $n:expr) => {{
        let (s, ids, n) = (&mut $s, &$ids, $n);
        s.prefill_tokens(ids)?;
        let mut toks = vec![argmax(&s.logits)];
        let mut plain = Vec::new();
        for i in 0..n {
            let t = Instant::now();
            s.forward_token(toks[i], true)?;
            plain.push(t.elapsed().as_secs_f64() * 1e3);
            toks.push(argmax(&s.logits));
        }
        s.reset();
        s.prefill_tokens(ids)?;
        let (mut at, mut round, mut bad) = (0usize, 0usize, 0usize);
        let mut ms: [Vec<f64>; 5] = Default::default();
        let mut out: Vec<Vec<f32>> = Vec::new();
        while at + 4 <= n {
            // 1 is the plain step again, so drift between the two halves shows up.
            let b = [4, 1, 2, 3][round % 4];
            round += 1;
            let t = Instant::now();
            if b == 1 {
                s.forward_token(toks[at], true)?;
                ms[1].push(t.elapsed().as_secs_f64() * 1e3);
                bad += usize::from(argmax(&s.logits) != toks[at + 1]);
            } else {
                s.forward_verify_batch(&toks[at..at + b], &mut out)?;
                s.commit_verify(b, b)?;
                ms[b].push(t.elapsed().as_secs_f64() * 1e3);
                for j in 0..b {
                    bad += usize::from(argmax(&out[j]) != toks[at + j + 1]);
                }
            }
            at += b;
        }
        // The first two steps of each size pay for allocation and warm-up.
        for v in ms.iter_mut().chain([&mut plain]) {
            let skip = v.len().min(2);
            v.drain(..skip);
        }
        let p = summary(&mut plain);
        println!("plain   median {:7.1} ms  p10 {:7.1} ms", p.0, p.1);
        for b in 1..=4 {
            let count = ms[b].len();
            let m = summary(&mut ms[b]);
            println!("B={b}     median {:7.1} ms  p10 {:7.1} ms  = {:.2}x plain  ({count} steps)", m.0, m.1, m.0 / p.0);
        }
        println!("argmax differences vs plain decode: {bad} of {at}");
        println!("text: {}", s.model.tokenizer.decode(&toks).replace('\n', " "));
    }};
}

macro_rules! measure_argmax {
    ($s:expr, $ids:expr, $n:expr) => {{
        let (s, ids, n) = (&mut $s, &$ids, $n);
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
        let (mut at, mut round, mut bad) = (0usize, 0usize, 0usize);
        let mut ms: [Vec<f64>; 5] = Default::default();
        let mut out: Vec<u32> = Vec::new();
        while at + 4 <= n {
            let b = [4, 1, 2, 3][round % 4];
            round += 1;
            let t = Instant::now();
            if b == 1 {
                let next = s.forward_token_argmax(toks[at])?;
                ms[1].push(t.elapsed().as_secs_f64() * 1e3);
                if next != toks[at + 1] {
                    bad += 1;
                    println!("[argmax] B=1 step {at}: got {next}, plain decode gave {}", toks[at + 1]);
                }
            } else {
                s.forward_verify_argmax(&toks[at..at + b], &mut out)?;
                s.commit_verify(b, b)?;
                ms[b].push(t.elapsed().as_secs_f64() * 1e3);
                for j in 0..b {
                    if out[j] != toks[at + j + 1] {
                        bad += 1;
                        println!("[argmax] B={b} step {at}+{j}: got {}, plain decode gave {}", out[j], toks[at + j + 1]);
                    }
                }
            }
            at += b;
        }
        for v in ms.iter_mut().chain([&mut plain_am]) {
            let skip = v.len().min(2);
            v.drain(..skip);
        }
        let p = summary(&mut plain_am);
        println!("[argmax] plain   median {:7.1} ms  p10 {:7.1} ms", p.0, p.1);
        for b in 1..=4 {
            let count = ms[b].len();
            let m = summary(&mut ms[b]);
            println!("[argmax] B={b}     median {:7.1} ms  p10 {:7.1} ms  = {:.2}x plain  ({count} steps)", m.0, m.1, m.0 / p.0);
        }
        println!("[argmax] text: {}", s.model.tokenizer.decode(&toks).replace('\n', " "));
        println!("[argmax] differences vs plain decode: {bad} of {at}");
    }};
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        return Err("usage: spec_cost <model> <vulkan|hexagon> [dsp_dir] [tokens] [prompt]".into());
    }
    let dsp = a.get(3).map_or(".", String::as_str);
    let n: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(120);
    let prompt = a.get(5).map_or(PROMPT, String::as_str);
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
    println!("== {} {}", a[1], a[2]);
    // SPEC_ARGMAX=2 also runs the greedy path first on a fresh session, then the full-score path on it.
    let bench_argmax_first = std::env::var("SPEC_ARGMAX").ok().as_deref() == Some("2");
    let bench_argmax = bench_argmax_first || std::env::var("SPEC_ARGMAX").ok().as_deref() == Some("1");
    macro_rules! go {
        ($m:expr, $s:ident $(, $thr:expr)?) => {{
            let m = Arc::new($m);
            let ids = m.tokenizer.encode(&text, true);
            let mut s = $s::new(m, MAX_CTX $(, $thr)?)?;
            measure!(s, ids, n)
        }};
    }
    macro_rules! go_vk_dense {
        ($m:expr, $s:ident $(, $thr:expr)?) => {{
            let m = Arc::new($m);
            let ids = m.tokenizer.encode(&text, true);
            let mut s = $s::new(m, MAX_CTX $(, $thr)?)?;
            measure!(s, ids, n);
            if bench_argmax {
                s.reset();
                measure_argmax!(s, ids, n);
            }
            if bench_argmax_first {
                let m2 = Arc::clone(&s.model);
                let mut s = $s::new(m2, MAX_CTX $(, $thr)?)?;
                measure_argmax!(s, ids, n);
                s.reset();
                measure!(s, ids, n);
            }
        }};
    }
    match (w.arch(), hex) {
        (ModelArch::Gemma4, true) => go_vk_dense!(Gemma4HexagonModel::load(w, dsp, MAX_CTX)?, Gemma4HexagonSession, 4),
        (ModelArch::Gemma4, false) => go_vk_dense!(Gemma4VulkanModel::load(w, MAX_CTX)?, Gemma4VulkanSession, 4),
        (ModelArch::Qwen35 | ModelArch::GqaDense, true) => go_vk_dense!(Qwen35HexagonModel::load(w, dsp, MAX_CTX)?, Qwen35HexagonSession, 4),
        (ModelArch::Qwen35 | ModelArch::GqaDense, false) => go_vk_dense!(Qwen35VulkanModel::load(w, MAX_CTX)?, Qwen35VulkanSession),
        (ModelArch::Qwen4Moe, true) => go!(Qwen4MoeHexagonModel::load(w, dsp, MAX_CTX)?, Qwen4MoeHexagonSession, 4),
        (ModelArch::Qwen4Moe, false) => go!(Qwen4MoeVulkanModel::load(w, MAX_CTX)?, Qwen4MoeVulkanSession, 4),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
