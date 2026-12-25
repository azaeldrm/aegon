use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use aegon_core::config::ModelArch;
use aegon_core::json::{JsonValue, parse_json};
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

const QWEN4_PRICE_PROMPTS: [(&str, &str); 4] = [
    (
        "prose",
        "Explain how speculative decoding accelerates large language model inference while preserving the exact output distribution of the target model.",
    ),
    (
        "code",
        "Write a concise Rust function implementing a fixed-capacity LRU cache with O(1) lookup and eviction, and list its key invariants.",
    ),
    (
        "math",
        "A mobile SoC streams 256 KB per MoE expert from UFS flash at 3.2 GB/s. Derive the bandwidth speedup of verifying 8 tokens together when 45 percent of experts are shared across the batch.",
    ),
    (
        "grounded",
        "Read the excerpt and answer using only the stated facts.\nExcerpt: The Hexagon v75 CDSP runs four HVX worker threads sharing an 8 MiB VTCM scratchpad. Each 128-byte vector holds 32 float32 lanes. The host maps RPCMEM buffers into a 32-bit DSP virtual address space capped at 2350 MiB, and invokes the skeleton through FastRPC.\nQuestion: How many float32 lanes fit in one HVX vector, how large is the VTCM scratchpad, and what is the DSP virtual address cap?",
    ),
];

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

fn summary(v: &mut [f64]) -> (f64, f64) {
    if v.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[v.len() / 10])
}

fn percentile_f64(vals: &[f64], num: usize, den: usize) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    let idx = ((s.len() - 1) * num) / den;
    s[idx]
}

fn percentile_u64(vals: &[u64], num: usize, den: usize) -> u64 {
    if vals.is_empty() {
        return 0;
    }
    let mut s = vals.to_vec();
    s.sort_unstable();
    let idx = ((s.len() - 1) * num) / den;
    s[idx]
}

fn read_peak_rss_kib() -> u64 {
    let Ok(txt) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    0
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_usize_array(v: &[usize]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
}

fn keeps_for_batch(b: usize) -> Vec<usize> {
    match b {
        1 => vec![1],
        2 => vec![1, 2],
        3 => vec![1, 2, 3],
        4 => vec![1, 2, 3, 4],
        5 => vec![1, 2, 4, 5],
        6 => vec![1, 3, 5, 6],
        7 => vec![1, 3, 5, 6, 7],
        8 => vec![1, 2, 4, 6, 7, 8],
        _ => vec![1, b / 2, b.saturating_sub(1).max(1), b],
    }
}

fn interleave_order(sorted: &[usize]) -> Vec<usize> {
    if sorted.is_empty() {
        return Vec::new();
    }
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
    order
}

fn parse_csv_usize(raw: &str, name: &str, min_v: usize, max_v: usize) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let v: usize = p
            .parse()
            .map_err(|_| format!("invalid {name} entry '{p}'"))?;
        if v < min_v || v > max_v {
            return Err(format!("{name} value {v} out of range ({min_v}..={max_v})"));
        }
        if !out.contains(&v) {
            out.push(v);
        }
    }
    if out.is_empty() {
        return Err(format!("{name} list is empty"));
    }
    Ok(out)
}

fn format_u32_array(v: &[u32]) -> String {
    let mut s = String::with_capacity(v.len() * 6 + 2);
    s.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
}

fn format_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.1}"),
        None => "null".to_string(),
    }
}

fn parse_temp_raw_c(raw: i64) -> Option<f64> {
    if raw == 0 || !(-50_000..=200_000).contains(&raw) {
        return None;
    }
    let c = if raw.abs() >= 1000 {
        raw as f64 / 1000.0
    } else if raw.abs() >= 100 {
        raw as f64 / 10.0
    } else {
        raw as f64
    };
    if (-40.0..=125.0).contains(&c) {
        Some(c)
    } else {
        None
    }
}

fn read_temp_file_c(path: &Path) -> Option<f64> {
    let txt = std::fs::read_to_string(path).ok()?;
    let raw = txt.trim().parse::<i64>().ok()?;
    parse_temp_raw_c(raw)
}

struct TempSensors {
    battery_path: Option<PathBuf>,
    skin_path: Option<PathBuf>,
}

impl TempSensors {
    fn probe() -> Self {
        let bat = PathBuf::from("/sys/class/power_supply/battery/temp");
        let battery_path = if read_temp_file_c(&bat).is_some() {
            Some(bat)
        } else {
            None
        };
        let mut best_skin: Option<(u8, PathBuf)> = None;
        if let Ok(rd) = std::fs::read_dir("/sys/class/thermal") {
            for entry in rd.flatten() {
                let p = entry.path();
                let Ok(kind) = std::fs::read_to_string(p.join("type")) else {
                    continue;
                };
                let k = kind.trim().to_ascii_lowercase();
                let prio = if k.contains("skin") {
                    Some(0u8)
                } else if k.contains("quiet") {
                    Some(1u8)
                } else if k.contains("xo-therm") || k.contains("xo_therm") {
                    Some(2u8)
                } else if k.contains("socd") || k.contains("battery") {
                    Some(3u8)
                } else {
                    None
                };
                let Some(pr) = prio else {
                    continue;
                };
                let tp = p.join("temp");
                if read_temp_file_c(&tp).is_some()
                    && best_skin.as_ref().is_none_or(|(b, _)| pr < *b)
                {
                    best_skin = Some((pr, tp));
                }
            }
        }
        Self {
            battery_path,
            skin_path: best_skin.map(|(_, p)| p),
        }
    }

    fn read(&self) -> (Option<f64>, Option<f64>) {
        let bat = self.battery_path.as_deref().and_then(read_temp_file_c);
        let skin = self.skin_path.as_deref().and_then(read_temp_file_c);
        (bat, skin)
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = if *state == 0 { 0x9e3779b97f4a7c15u64 } else { *state };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SchedEntry {
    Plain,
    Verify(usize),
}

fn build_interleaved_schedule(verify_batches: &[usize]) -> Vec<SchedEntry> {
    let order = interleave_order(verify_batches);
    if order.is_empty() {
        return vec![SchedEntry::Plain];
    }
    let mut sched = Vec::with_capacity(order.len() + 2);
    let mid = order.len() / 2;
    for (idx, &b) in order.iter().enumerate() {
        if idx == 1 {
            sched.push(SchedEntry::Plain);
        }
        sched.push(SchedEntry::Verify(b));
        if idx == mid && idx != 0 {
            sched.push(SchedEntry::Plain);
        }
    }
    if sched.iter().filter(|&&e| e == SchedEntry::Plain).count() < 2 {
        sched.push(SchedEntry::Plain);
    }
    if sched.iter().filter(|&&e| e == SchedEntry::Plain).count() < 2 {
        sched.insert(0, SchedEntry::Plain);
    }
    sched
}

fn build_wrong_draft_batch(
    true_slice: &[u32],
    keep: usize,
    wrong_pool: &[u32],
    vocab: usize,
    rng: &mut u64,
) -> Vec<u32> {
    let b = true_slice.len();
    let k = keep.clamp(1, b);
    let mut out = Vec::with_capacity(b);
    out.extend_from_slice(&true_slice[..k]);
    for &truth in &true_slice[k..b] {
        let mut chosen = None;
        if !wrong_pool.is_empty() {
            for _ in 0..32 {
                let idx = (xorshift64(rng) as usize) % wrong_pool.len();
                let cand = wrong_pool[idx];
                if cand != truth {
                    chosen = Some(cand);
                    break;
                }
            }
            if chosen.is_none() {
                chosen = wrong_pool.iter().copied().find(|&c| c != truth);
            }
        }
        let wrong = chosen.unwrap_or_else(|| {
            let v = vocab.max(2) as u32;
            (truth + 1) % v
        });
        out.push(wrong);
    }
    out
}

struct Qwen4CaptureArgs {
    model_path: String,
    dsp_dir: String,
    capture_path: String,
    tokens_per_prompt: usize,
    warmup: usize,
    max_ctx: usize,
    threads: usize,
    smoke: bool,
}

struct Qwen4TraceArgs {
    model_path: String,
    dsp_dir: String,
    trace_path: String,
    verify_batches: Vec<usize>,
    drafter_reserve_mib: usize,
    cooldown_ms: u64,
    seed: u64,
    max_ctx: usize,
    threads: usize,
}

enum Qwen4Mode {
    Capture(Qwen4CaptureArgs),
    Trace(Qwen4TraceArgs),
}

fn parse_qwen4_mode_args(args: &[String]) -> Result<Qwen4Mode, String> {
    let usage = "usage:\n  spec_cost <model> hexagon [dsp_dir] --capture <trace.json> [--tokens-per-prompt 256] [--warmup 32] [--max-ctx 1024] [--threads 4] [--smoke]\n  spec_cost <model> hexagon [dsp_dir] --trace <trace.json> [--batches 2,3,4,6,8] [--drafter-reserve-mib 0] [--cooldown-ms 1000] [--seed 1337] [--max-ctx 1024] [--threads 4]";
    if args.len() < 3 {
        return Err(usage.into());
    }
    if args[2] != "hexagon" {
        return Err(format!("Qwen4 pricing requires backend 'hexagon', got '{}'", args[2]));
    }
    let model_path = args[1].clone();
    let mut dsp_dir = ".".to_string();
    let mut capture_path: Option<String> = None;
    let mut trace_path: Option<String> = None;
    let mut batches = vec![2usize, 3, 4, 6, 8];
    let mut tokens_per_prompt = 256usize;
    let mut warmup = 32usize;
    let mut cooldown_ms = 1000u64;
    let mut drafter_reserve_mib = 0usize;
    let mut seed = 1337u64;
    let mut max_ctx = MAX_CTX;
    let mut threads = 4usize;
    let mut smoke = false;

    let mut i = 3usize;
    if i < args.len() && !args[i].starts_with("--") {
        dsp_dir = args[i].clone();
        i += 1;
    }
    while i < args.len() {
        match args[i].as_str() {
            "--qwen4-price" => {
                i += 1;
            }
            "--smoke" => {
                smoke = true;
                i += 1;
            }
            "--capture" => {
                let v = args.get(i + 1).ok_or("--capture requires a file path")?;
                capture_path = Some(v.clone());
                i += 2;
            }
            "--trace" => {
                let v = args.get(i + 1).ok_or("--trace requires a file path")?;
                trace_path = Some(v.clone());
                i += 2;
            }
            "--dsp-dir" => {
                let v = args.get(i + 1).ok_or("--dsp-dir requires a value")?;
                dsp_dir = v.clone();
                i += 2;
            }
            "--batches" => {
                let v = args.get(i + 1).ok_or("--batches requires a value")?;
                let mut raw = parse_csv_usize(v, "--batches", 1, 8)?;
                raw.sort_unstable();
                raw.retain(|&b| b >= 2);
                batches = raw;
                i += 2;
            }
            "--tokens-per-prompt" => {
                let v = args.get(i + 1).ok_or("--tokens-per-prompt requires a value")?;
                tokens_per_prompt = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&x| x >= 1)
                    .ok_or_else(|| format!("invalid --tokens-per-prompt '{v}'"))?;
                i += 2;
            }
            "--warmup" => {
                let v = args.get(i + 1).ok_or("--warmup requires a value")?;
                warmup = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup '{v}'"))?;
                i += 2;
            }
            "--cooldown-ms" => {
                let v = args.get(i + 1).ok_or("--cooldown-ms requires a value")?;
                cooldown_ms = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --cooldown-ms '{v}'"))?;
                i += 2;
            }
            "--drafter-reserve-mib" => {
                let v = args.get(i + 1).ok_or("--drafter-reserve-mib requires a value")?;
                drafter_reserve_mib = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&x| x <= 1024)
                    .ok_or_else(|| format!("invalid --drafter-reserve-mib '{v}' (0..=1024)"))?;
                i += 2;
            }
            "--seed" => {
                let v = args.get(i + 1).ok_or("--seed requires a value")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{v}'"))?;
                i += 2;
            }
            "--max-ctx" => {
                let v = args.get(i + 1).ok_or("--max-ctx requires a value")?;
                max_ctx = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&x| x >= 16)
                    .ok_or_else(|| format!("invalid --max-ctx '{v}'"))?;
                i += 2;
            }
            "--threads" => {
                let v = args.get(i + 1).ok_or("--threads requires a value")?;
                threads = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&x| x >= 1)
                    .ok_or_else(|| format!("invalid --threads '{v}'"))?;
                i += 2;
            }
            other => {
                return Err(format!("unknown argument '{other}'\n{usage}"));
            }
        }
    }

    match (capture_path, trace_path) {
        (Some(_), Some(_)) => Err(
            "--capture and --trace must run in separate processes so the timing run starts with a clean cache".into(),
        ),
        (Some(capture_path), None) => Ok(Qwen4Mode::Capture(Qwen4CaptureArgs {
            model_path,
            dsp_dir,
            capture_path,
            tokens_per_prompt,
            warmup,
            max_ctx,
            threads,
            smoke,
        })),
        (None, Some(trace_path)) => {
            if batches.is_empty() {
                return Err("--batches must include at least one batch size >= 2".into());
            }
            Ok(Qwen4Mode::Trace(Qwen4TraceArgs {
                model_path,
                dsp_dir,
                trace_path,
                verify_batches: batches,
                drafter_reserve_mib,
                cooldown_ms,
                seed,
                max_ctx,
                threads,
            }))
        }
        (None, None) => Err(format!("specify either --capture <file> or --trace <file>\n{usage}")),
    }
}

struct DomainTrace {
    name: String,
    prompt_ids: Vec<u32>,
    prefix_ids: Vec<u32>,
    seq_tokens: Vec<u32>,
    ref_next: Vec<u32>,
}

struct TraceFile {
    vocab_size: usize,
    warmup: usize,
    tokens_per_prompt: usize,
    domains: Vec<DomainTrace>,
}

fn write_trace_file(path: &Path, tf: &TraceFile) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir for trace {}: {e}", path.display()))?;
    }
    let mut f = std::fs::File::create(path)
        .map_err(|e| format!("create trace file {}: {e}", path.display()))?;
    writeln!(
        f,
        "{{\"version\":1,\"vocab_size\":{},\"warmup\":{},\"tokens_per_prompt\":{},\"domains\":[",
        tf.vocab_size, tf.warmup, tf.tokens_per_prompt
    )
    .map_err(|e| format!("write trace header: {e}"))?;
    for (i, d) in tf.domains.iter().enumerate() {
        let comma = if i + 1 < tf.domains.len() { "," } else { "" };
        writeln!(
            f,
            "  {{\"name\":{},\"prompt_ids\":{},\"prefix_ids\":{},\"seq_tokens\":{},\"ref_next\":{}}}{comma}",
            json_escape(&d.name),
            format_u32_array(&d.prompt_ids),
            format_u32_array(&d.prefix_ids),
            format_u32_array(&d.seq_tokens),
            format_u32_array(&d.ref_next)
        )
        .map_err(|e| format!("write trace domain: {e}"))?;
    }
    writeln!(f, "]}}").map_err(|e| format!("write trace trailer: {e}"))?;
    f.flush().map_err(|e| format!("flush trace file: {e}"))
}

fn json_u32_vec(obj: &JsonValue, key: &str) -> Result<Vec<u32>, String> {
    let arr = obj
        .get(key)
        .and_then(|v| v.as_arr())
        .ok_or_else(|| format!("trace missing array '{key}'"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let x = item
            .as_usize()
            .ok_or_else(|| format!("trace '{key}' contains non-integer"))?;
        out.push(x as u32);
    }
    Ok(out)
}

fn read_trace_file(path: &Path) -> Result<TraceFile, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("read trace file {}: {e}", path.display()))?;
    let root = parse_json(&bytes).map_err(|e| format!("parse trace JSON: {e}"))?;
    let ver = root
        .get("version")
        .and_then(|v| v.as_usize())
        .ok_or("trace missing version")?;
    if ver != 1 {
        return Err(format!("unsupported trace version {ver} (expected 1)"));
    }
    let vocab_size = root
        .get("vocab_size")
        .and_then(|v| v.as_usize())
        .ok_or("trace missing vocab_size")?;
    let warmup = root
        .get("warmup")
        .and_then(|v| v.as_usize())
        .unwrap_or(0);
    let tokens_per_prompt = root
        .get("tokens_per_prompt")
        .and_then(|v| v.as_usize())
        .unwrap_or(0);
    let dom_arr = root
        .get("domains")
        .and_then(|v| v.as_arr())
        .ok_or("trace missing domains array")?;
    let mut domains = Vec::with_capacity(dom_arr.len());
    for d in dom_arr {
        let name = d
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or("trace domain missing name")?
            .to_string();
        let prompt_ids = json_u32_vec(d, "prompt_ids")?;
        let prefix_ids = json_u32_vec(d, "prefix_ids")?;
        let seq_tokens = json_u32_vec(d, "seq_tokens")?;
        let ref_next = json_u32_vec(d, "ref_next")?;
        if seq_tokens.len() != ref_next.len() {
            return Err(format!(
                "trace domain '{name}' has mismatched seq_tokens ({}) vs ref_next ({})",
                seq_tokens.len(),
                ref_next.len()
            ));
        }
        if prefix_ids.is_empty() || seq_tokens.is_empty() {
            return Err(format!("trace domain '{name}' has empty prefix or sequence"));
        }
        domains.push(DomainTrace {
            name,
            prompt_ids,
            prefix_ids,
            seq_tokens,
            ref_next,
        });
    }
    if domains.is_empty() {
        return Err("trace file contains no domains".into());
    }
    Ok(TraceFile {
        vocab_size,
        warmup,
        tokens_per_prompt,
        domains,
    })
}

#[derive(Default)]
struct BatchAccum {
    verify_ms: Vec<f64>,
    ms_per_kept_tok: Vec<f64>,
    unique_experts: Vec<u64>,
    slot_hits: Vec<u64>,
    ram_tier_hits: Vec<u64>,
    misses: Vec<u64>,
    flash_bytes: Vec<u64>,
    flash_bytes_per_kept_tok: Vec<f64>,
    kept_tokens_total: usize,
    argmax_mismatches: usize,
    rows_checked: usize,
}

#[derive(Default)]
struct RollbackAccum {
    commit_ms: Vec<f64>,
    dsp_replay_ms: Vec<f64>,
}

fn check_verify_argmaxes(
    out: &[Vec<f32>],
    expected_next: &[u32],
) -> usize {
    let mut bad = 0usize;
    for (logits, &exp) in out.iter().zip(expected_next.iter()) {
        if argmax(logits) != exp {
            bad += 1;
        }
    }
    bad
}

fn run_qwen4_capture(cfg: Qwen4CaptureArgs) -> Result<(), String> {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    run_qwen4_capture_with_writer(cfg, &mut lock)
}

fn run_qwen4_capture_with_writer(
    cfg: Qwen4CaptureArgs,
    out: &mut dyn Write,
) -> Result<(), String> {
    let run_t0 = Instant::now();
    let sensors = TempSensors::probe();
    let w = WeightSource::open(Path::new(&cfg.model_path))?;
    if !matches!(w.arch(), ModelArch::Qwen4Moe) {
        return Err(format!(
            "--capture expects a Qwen4Moe model, got {:?}",
            w.arch()
        ));
    }

    eprintln!(
        "[qwen4-capture] loading {} (max_ctx={}, threads={}, warmup={}, tokens_per_prompt={})",
        cfg.model_path, cfg.max_ctx, cfg.threads, cfg.warmup, cfg.tokens_per_prompt
    );
    flush_all();

    let model = Arc::new(Qwen4MoeHexagonModel::load(w, &cfg.dsp_dir, cfg.max_ctx)?);
    let vocab = model.cfg.vocab_size;
    let mut sess = Qwen4MoeHexagonSession::new(Arc::clone(&model), cfg.max_ctx, cfg.threads)?;

    let mut domains = Vec::with_capacity(QWEN4_PRICE_PROMPTS.len());
    for (d_idx, &(name, prompt)) in QWEN4_PRICE_PROMPTS.iter().enumerate() {
        let prompt_ids: Vec<u32> = if cfg.smoke {
            let base = 2u32 + (d_idx as u32 % (vocab.saturating_sub(4).max(1) as u32));
            (0..4usize)
                .map(|j| ((base as usize + j) % vocab.max(1)) as u32)
                .collect()
        } else {
            let text = format!(
                "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
            );
            model.tokenizer.encode(&text, true)
        };
        let need_ctx = prompt_ids.len() + cfg.warmup + cfg.tokens_per_prompt + 1;
        if need_ctx > cfg.max_ctx {
            return Err(format!(
                "domain '{name}' needs {need_ctx} tokens > max_ctx {}",
                cfg.max_ctx
            ));
        }

        eprintln!(
            "[qwen4-capture] domain={name}: prefill={}, warmup={}, seq={}...",
            prompt_ids.len(),
            cfg.warmup,
            cfg.tokens_per_prompt
        );
        flush_all();

        sess.reset();
        sess.prefill_tokens(&prompt_ids)?;
        let mut cur = argmax(&sess.logits);
        let mut prefix_ids = prompt_ids.clone();
        for _ in 0..cfg.warmup {
            prefix_ids.push(cur);
            sess.forward_token(cur, true)?;
            cur = argmax(&sess.logits);
        }
        let mut seq_tokens = Vec::with_capacity(cfg.tokens_per_prompt);
        let mut ref_next = Vec::with_capacity(cfg.tokens_per_prompt);
        for _ in 0..cfg.tokens_per_prompt {
            seq_tokens.push(cur);
            sess.forward_token(cur, true)?;
            let nxt = argmax(&sess.logits);
            ref_next.push(nxt);
            cur = nxt;
        }
        domains.push(DomainTrace {
            name: name.to_string(),
            prompt_ids,
            prefix_ids,
            seq_tokens,
            ref_next,
        });
    }

    let tf = TraceFile {
        vocab_size: vocab,
        warmup: cfg.warmup,
        tokens_per_prompt: cfg.tokens_per_prompt,
        domains,
    };
    write_trace_file(Path::new(&cfg.capture_path), &tf)?;

    let peak_rss = read_peak_rss_kib();
    let ram_tier_bytes = sess.ram_tier_bytes_resident();
    let (bat_c, skin_c) = sensors.read();
    let elapsed_s = run_t0.elapsed().as_secs_f64();
    writeln!(
        out,
        "{{\"kind\":\"capture_done\",\"model\":{},\"trace\":{},\"domains\":{},\"warmup\":{},\"tokens_per_prompt\":{},\"ram_tier_bytes\":{ram_tier_bytes},\"peak_rss_kib\":{peak_rss},\"battery_temp_c\":{},\"skin_temp_c\":{},\"elapsed_s\":{elapsed_s:.2}}}",
        json_escape(&cfg.model_path),
        json_escape(&cfg.capture_path),
        tf.domains.len(),
        tf.warmup,
        tf.tokens_per_prompt,
        format_opt_f64(bat_c),
        format_opt_f64(skin_c)
    )
    .map_err(|e| format!("write capture_done failed: {e}"))?;
    let _ = out.flush();
    Ok(())
}

fn run_qwen4_trace(cfg: Qwen4TraceArgs) -> Result<(), String> {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    run_qwen4_trace_with_writer(cfg, &mut lock)
}

fn run_qwen4_trace_with_writer(
    cfg: Qwen4TraceArgs,
    out: &mut dyn Write,
) -> Result<(), String> {
    let run_t0 = Instant::now();
    let sensors = TempSensors::probe();
    let trace = read_trace_file(Path::new(&cfg.trace_path))?;

    let w = WeightSource::open(Path::new(&cfg.model_path))?;
    if !matches!(w.arch(), ModelArch::Qwen4Moe) {
        return Err(format!(
            "--trace expects a Qwen4Moe model, got {:?}",
            w.arch()
        ));
    }
    let max_b = *cfg.verify_batches.iter().max().unwrap_or(&2);
    let sched = build_interleaved_schedule(&cfg.verify_batches);

    eprintln!(
        "[qwen4-trace] loading {} (trace={}, reserve_mib={}, verify_batches={:?}, max_ctx={}, threads={})",
        cfg.model_path,
        cfg.trace_path,
        cfg.drafter_reserve_mib,
        cfg.verify_batches,
        cfg.max_ctx,
        cfg.threads
    );
    flush_all();

    let model = Arc::new(Qwen4MoeHexagonModel::load(w, &cfg.dsp_dir, cfg.max_ctx)?);
    let n_layers = model.cfg.num_hidden_layers;
    let top_k = model.cfg.num_experts_per_tok;
    let vocab = model.cfg.vocab_size;
    if trace.vocab_size != vocab {
        return Err(format!(
            "trace vocab_size {} does not match model vocab_size {vocab}",
            trace.vocab_size
        ));
    }
    for d in &trace.domains {
        let need = d.prefix_ids.len() + d.seq_tokens.len() + 1;
        if need > cfg.max_ctx {
            return Err(format!(
                "trace domain '{}' needs {need} tokens > max_ctx {}",
                d.name, cfg.max_ctx
            ));
        }
        if d.seq_tokens.len() < max_b {
            return Err(format!(
                "trace domain '{}' has {} seq tokens < max batch {max_b}",
                d.name,
                d.seq_tokens.len()
            ));
        }
    }

    let mut wrong_pool: Vec<u32> = Vec::new();
    for d in &trace.domains {
        wrong_pool.extend_from_slice(&d.seq_tokens);
    }

    let mut sess = Qwen4MoeHexagonSession::new(Arc::clone(&model), cfg.max_ctx, cfg.threads)?;
    sess.ensure_verify_batch_cap(max_b)?;
    if cfg.drafter_reserve_mib > 0 {
        sess.reserve_va_for_drafter(cfg.drafter_reserve_mib * 1024 * 1024)?;
    }
    for &b in &cfg.verify_batches {
        if !sess.can_speculative_verify(b) {
            return Err(format!(
                "with drafter_reserve_mib={}, session cannot verify B={b} (slots={}, snap_bytes={})",
                cfg.drafter_reserve_mib,
                sess.expert_cache_slot_count(),
                sess.snap_bytes()
            ));
        }
    }

    let reserve_mib = cfg.drafter_reserve_mib;
    let slots = sess.expert_cache_slot_count();
    let snap_bytes = sess.snap_bytes();
    eprintln!(
        "[qwen4-trace] reserve_mib={reserve_mib}: slots={slots}, snap_bytes={snap_bytes} ({:.2} MiB)",
        snap_bytes as f64 / (1024.0 * 1024.0)
    );
    flush_all();

    let mut plain_acc = BatchAccum::default();
    let mut batch_accs: BTreeMap<usize, BatchAccum> = BTreeMap::new();
    for &b in &cfg.verify_batches {
        batch_accs.insert(b, BatchAccum::default());
    }
    let mut rb_accs: BTreeMap<(usize, usize), RollbackAccum> = BTreeMap::new();
    let mut keep_cursors: BTreeMap<usize, usize> = BTreeMap::new();
    for &b in &cfg.verify_batches {
        keep_cursors.insert(b, 0);
    }

    let mut rng = cfg.seed ^ ((reserve_mib as u64).wrapping_mul(0x517cc1b727220a95));
    let mut total_rows_checked = 0usize;
    let mut total_argmax_mismatches = 0usize;
    let mut verify_out: Vec<Vec<f32>> = Vec::new();

    for (d_idx, tr) in trace.domains.iter().enumerate() {
        sess.reset();
        sess.prefill_tokens(&tr.prefix_ids)?;
        let mut at = 0usize;
        let mut step_ord = d_idx % sched.len();

        while at < tr.seq_tokens.len() {
            let rem = tr.seq_tokens.len() - at;
            let mut chosen = SchedEntry::Plain;
            for probe in 0..sched.len() {
                let cand = sched[(step_ord + probe) % sched.len()];
                let fits = match cand {
                    SchedEntry::Plain => true,
                    SchedEntry::Verify(b) => b <= rem,
                };
                if fits {
                    chosen = cand;
                    step_ord = (step_ord + probe + 1) % sched.len();
                    break;
                }
            }

            match chosen {
                SchedEntry::Plain => {
                    let (h0, m0, dio0, t2_0) = sess.cache_io_counters();
                    let t0 = Instant::now();
                    sess.forward_token(tr.seq_tokens[at], true)?;
                    let ver_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let (h1, m1, dio1, t2_1) = sess.cache_io_counters();
                    let slot_hits = h1.saturating_sub(h0);
                    let misses = m1.saturating_sub(m0);
                    let flash_bytes = dio1.saturating_sub(dio0);
                    let ram_tier_hits = t2_1.saturating_sub(t2_0);
                    let flash_per_kept = flash_bytes as f64;
                    let ok = argmax(&sess.logits) == tr.ref_next[at];
                    if !ok {
                        plain_acc.argmax_mismatches += 1;
                        total_argmax_mismatches += 1;
                    }
                    plain_acc.rows_checked += 1;
                    plain_acc.kept_tokens_total += 1;
                    total_rows_checked += 1;
                    let uniq = (n_layers * top_k) as u64;
                    plain_acc.verify_ms.push(ver_ms);
                    plain_acc.ms_per_kept_tok.push(ver_ms);
                    plain_acc.unique_experts.push(uniq);
                    plain_acc.slot_hits.push(slot_hits);
                    plain_acc.ram_tier_hits.push(ram_tier_hits);
                    plain_acc.misses.push(misses);
                    plain_acc.flash_bytes.push(flash_bytes);
                    plain_acc.flash_bytes_per_kept_tok.push(flash_per_kept);

                    let ram_tier_bytes = sess.ram_tier_bytes_resident();
                    let peak_rss = read_peak_rss_kib();
                    let (bat_c, skin_c) = sensors.read();
                    writeln!(
                        out,
                        "{{\"kind\":\"step\",\"mode\":\"plain\",\"reserve_mib\":{reserve_mib},\"domain\":{},\"batch\":1,\"keep\":1,\"pos\":{},\"verify_ms\":{ver_ms:.3},\"commit_ms\":0.000,\"dsp_replay_ms\":0.000,\"unique_experts\":{uniq},\"routed_assignments\":{uniq},\"slot_hits\":{slot_hits},\"ram_tier_hits\":{ram_tier_hits},\"misses\":{misses},\"flash_bytes\":{flash_bytes},\"flash_bytes_per_kept_tok\":{flash_per_kept:.1},\"cache_slots\":{slots},\"snap_bytes\":{snap_bytes},\"ram_tier_bytes\":{ram_tier_bytes},\"peak_rss_kib\":{peak_rss},\"battery_temp_c\":{},\"skin_temp_c\":{},\"argmax_ok\":{ok},\"rows_checked\":1}}",
                        json_escape(&tr.name),
                        tr.prefix_ids.len() + at,
                        format_opt_f64(bat_c),
                        format_opt_f64(skin_c)
                    )
                    .map_err(|e| format!("write step failed: {e}"))?;
                    at += 1;
                }
                SchedEntry::Verify(b) => {
                    let keeps = keeps_for_batch(b);
                    let kc = keep_cursors.get_mut(&b).unwrap();
                    let keep = keeps[*kc % keeps.len()];
                    *kc += 1;

                    let batch_tokens = build_wrong_draft_batch(
                        &tr.seq_tokens[at..at + b],
                        keep,
                        &wrong_pool,
                        vocab,
                        &mut rng,
                    );

                    let (h0, m0, dio0, t2_0) = sess.cache_io_counters();
                    let t_ver = Instant::now();
                    sess.forward_verify_batch(&batch_tokens, &mut verify_out)?;
                    let ver_ms = t_ver.elapsed().as_secs_f64() * 1e3;
                    let (h1, m1, dio1, t2_1) = sess.cache_io_counters();
                    let vst = sess.last_verify_stats();

                    let slot_hits = h1.saturating_sub(h0);
                    let misses = m1.saturating_sub(m0);
                    let flash_bytes = dio1.saturating_sub(dio0);
                    let ram_tier_hits = t2_1.saturating_sub(t2_0);
                    let flash_per_kept = flash_bytes as f64 / (keep as f64);

                    let bad = check_verify_argmaxes(
                        &verify_out[..keep],
                        &tr.ref_next[at..at + keep],
                    );
                    let argmax_ok = bad == 0;
                    total_rows_checked += keep;
                    total_argmax_mismatches += bad;

                    let t_com = Instant::now();
                    sess.commit_verify(b, keep)?;
                    let commit_ms = t_com.elapsed().as_secs_f64() * 1e3;
                    let dsp_replay_ms = sess.last_replay_us() as f64 / 1000.0;

                    let acc = batch_accs.get_mut(&b).unwrap();
                    acc.verify_ms.push(ver_ms);
                    acc.ms_per_kept_tok.push((ver_ms + commit_ms) / (keep as f64));
                    acc.unique_experts.push(vst.unique_experts);
                    acc.slot_hits.push(slot_hits);
                    acc.ram_tier_hits.push(ram_tier_hits);
                    acc.misses.push(misses);
                    acc.flash_bytes.push(flash_bytes);
                    acc.flash_bytes_per_kept_tok.push(flash_per_kept);
                    acc.kept_tokens_total += keep;
                    acc.argmax_mismatches += bad;
                    acc.rows_checked += keep;

                    let rba = rb_accs.entry((b, keep)).or_default();
                    rba.commit_ms.push(commit_ms);
                    rba.dsp_replay_ms.push(dsp_replay_ms);

                    let ram_tier_bytes = sess.ram_tier_bytes_resident();
                    let peak_rss = read_peak_rss_kib();
                    let (bat_c, skin_c) = sensors.read();
                    writeln!(
                        out,
                        "{{\"kind\":\"step\",\"mode\":\"verify\",\"reserve_mib\":{reserve_mib},\"domain\":{},\"batch\":{b},\"keep\":{keep},\"pos\":{},\"verify_ms\":{ver_ms:.3},\"commit_ms\":{commit_ms:.3},\"dsp_replay_ms\":{dsp_replay_ms:.3},\"unique_experts\":{},\"routed_assignments\":{},\"slot_hits\":{slot_hits},\"ram_tier_hits\":{ram_tier_hits},\"misses\":{misses},\"flash_bytes\":{flash_bytes},\"flash_bytes_per_kept_tok\":{flash_per_kept:.1},\"cache_slots\":{slots},\"snap_bytes\":{snap_bytes},\"ram_tier_bytes\":{ram_tier_bytes},\"peak_rss_kib\":{peak_rss},\"battery_temp_c\":{},\"skin_temp_c\":{},\"argmax_ok\":{argmax_ok},\"rows_checked\":{keep}}}",
                        json_escape(&tr.name),
                        tr.prefix_ids.len() + at,
                        vst.unique_experts,
                        vst.routed_assignments,
                        format_opt_f64(bat_c),
                        format_opt_f64(skin_c)
                    )
                    .map_err(|e| format!("write step failed: {e}"))?;
                    at += keep;
                }
            }
        }
        let _ = out.flush();
        eprintln!(
            "[qwen4-trace] reserve_mib={reserve_mib} finished domain={} ({}/{}), mismatches={total_argmax_mismatches}",
            tr.name,
            d_idx + 1,
            trace.domains.len()
        );
        flush_all();
        if d_idx + 1 < trace.domains.len() && cfg.cooldown_ms > 0 {
            std::thread::sleep(Duration::from_millis(cfg.cooldown_ms));
        }
    }

    let ram_tier_bytes = sess.ram_tier_bytes_resident();
    let peak_rss = read_peak_rss_kib();
    let (bat_c, skin_c) = sensors.read();

    let plain_med = percentile_f64(&plain_acc.verify_ms, 50, 100);
    let plain_p90 = percentile_f64(&plain_acc.verify_ms, 90, 100);
    let plain_sh_med = percentile_u64(&plain_acc.slot_hits, 50, 100);
    let plain_sh_p90 = percentile_u64(&plain_acc.slot_hits, 90, 100);
    let plain_t2_med = percentile_u64(&plain_acc.ram_tier_hits, 50, 100);
    let plain_t2_p90 = percentile_u64(&plain_acc.ram_tier_hits, 90, 100);
    let plain_m_med = percentile_u64(&plain_acc.misses, 50, 100);
    let plain_m_p90 = percentile_u64(&plain_acc.misses, 90, 100);
    let plain_fb_med = percentile_u64(&plain_acc.flash_bytes, 50, 100);
    let plain_fb_p90 = percentile_u64(&plain_acc.flash_bytes, 90, 100);
    let plain_fb_kept_med = percentile_f64(&plain_acc.flash_bytes_per_kept_tok, 50, 100);
    writeln!(
        out,
        "{{\"kind\":\"summary_batch\",\"reserve_mib\":{reserve_mib},\"mode\":\"plain\",\"batch\":1,\"samples\":{},\"kept_tokens_total\":{},\"verify_median_ms\":{plain_med:.3},\"verify_p90_ms\":{plain_p90:.3},\"ms_per_row_median\":{plain_med:.3},\"ms_per_kept_tok_median\":{plain_med:.3},\"speedup_vs_plain_per_row\":1.000,\"unique_experts_mean\":{:.2},\"unique_per_layer_mean\":{:.2},\"slot_hits_median\":{plain_sh_med},\"slot_hits_p90\":{plain_sh_p90},\"ram_tier_hits_median\":{plain_t2_med},\"ram_tier_hits_p90\":{plain_t2_p90},\"misses_median\":{plain_m_med},\"misses_p90\":{plain_m_p90},\"flash_bytes_median\":{plain_fb_med},\"flash_bytes_p90\":{plain_fb_p90},\"flash_bytes_per_kept_tok_median\":{plain_fb_kept_med:.1},\"flash_mib_per_kept_tok_median\":{:.3},\"flash_mib_per_row_median\":{:.3},\"cache_slots\":{slots},\"snap_bytes\":{snap_bytes},\"ram_tier_bytes\":{ram_tier_bytes},\"peak_rss_kib\":{peak_rss},\"battery_temp_c\":{},\"skin_temp_c\":{},\"argmax_mismatches\":{},\"rows_checked\":{}}}",
        plain_acc.verify_ms.len(),
        plain_acc.kept_tokens_total,
        (n_layers * top_k) as f64,
        top_k as f64,
        plain_fb_kept_med / (1024.0 * 1024.0),
        plain_fb_med as f64 / (1024.0 * 1024.0),
        format_opt_f64(bat_c),
        format_opt_f64(skin_c),
        plain_acc.argmax_mismatches,
        plain_acc.rows_checked
    )
    .map_err(|e| format!("write summary failed: {e}"))?;

    for &b in &cfg.verify_batches {
        let acc = &batch_accs[&b];
        let med = percentile_f64(&acc.verify_ms, 50, 100);
        let p90 = percentile_f64(&acc.verify_ms, 90, 100);
        let ms_per_row = med / (b as f64);
        let ms_per_kept = percentile_f64(&acc.ms_per_kept_tok, 50, 100);
        let speedup = if ms_per_row > 0.0 { plain_med / ms_per_row } else { 0.0 };
        let uniq_mean = if acc.unique_experts.is_empty() {
            0.0
        } else {
            acc.unique_experts.iter().sum::<u64>() as f64 / acc.unique_experts.len() as f64
        };
        let uniq_per_layer = uniq_mean / (n_layers.max(1) as f64);
        let sh_med = percentile_u64(&acc.slot_hits, 50, 100);
        let sh_p90 = percentile_u64(&acc.slot_hits, 90, 100);
        let t2_med = percentile_u64(&acc.ram_tier_hits, 50, 100);
        let t2_p90 = percentile_u64(&acc.ram_tier_hits, 90, 100);
        let m_med = percentile_u64(&acc.misses, 50, 100);
        let m_p90 = percentile_u64(&acc.misses, 90, 100);
        let fb_med = percentile_u64(&acc.flash_bytes, 50, 100);
        let fb_p90 = percentile_u64(&acc.flash_bytes, 90, 100);
        let fb_kept_med = percentile_f64(&acc.flash_bytes_per_kept_tok, 50, 100);
        let fb_mib_kept = fb_kept_med / (1024.0 * 1024.0);
        let fb_mib_row = (fb_med as f64 / (b as f64)) / (1024.0 * 1024.0);
        writeln!(
            out,
            "{{\"kind\":\"summary_batch\",\"reserve_mib\":{reserve_mib},\"mode\":\"verify\",\"batch\":{b},\"samples\":{},\"kept_tokens_total\":{},\"verify_median_ms\":{med:.3},\"verify_p90_ms\":{p90:.3},\"ms_per_row_median\":{ms_per_row:.3},\"ms_per_kept_tok_median\":{ms_per_kept:.3},\"speedup_vs_plain_per_row\":{speedup:.3},\"unique_experts_mean\":{uniq_mean:.2},\"unique_per_layer_mean\":{uniq_per_layer:.2},\"slot_hits_median\":{sh_med},\"slot_hits_p90\":{sh_p90},\"ram_tier_hits_median\":{t2_med},\"ram_tier_hits_p90\":{t2_p90},\"misses_median\":{m_med},\"misses_p90\":{m_p90},\"flash_bytes_median\":{fb_med},\"flash_bytes_p90\":{fb_p90},\"flash_bytes_per_kept_tok_median\":{fb_kept_med:.1},\"flash_mib_per_kept_tok_median\":{fb_mib_kept:.3},\"flash_mib_per_row_median\":{fb_mib_row:.3},\"cache_slots\":{slots},\"snap_bytes\":{snap_bytes},\"ram_tier_bytes\":{ram_tier_bytes},\"peak_rss_kib\":{peak_rss},\"battery_temp_c\":{},\"skin_temp_c\":{},\"argmax_mismatches\":{},\"rows_checked\":{}}}",
            acc.verify_ms.len(),
            acc.kept_tokens_total,
            format_opt_f64(bat_c),
            format_opt_f64(skin_c),
            acc.argmax_mismatches,
            acc.rows_checked
        )
        .map_err(|e| format!("write summary failed: {e}"))?;
    }

    for (&(b, keep), rba) in &rb_accs {
        let c_med = percentile_f64(&rba.commit_ms, 50, 100);
        let c_p90 = percentile_f64(&rba.commit_ms, 90, 100);
        let r_med = percentile_f64(&rba.dsp_replay_ms, 50, 100);
        let r_p90 = percentile_f64(&rba.dsp_replay_ms, 90, 100);
        writeln!(
            out,
            "{{\"kind\":\"summary_rollback\",\"reserve_mib\":{reserve_mib},\"batch\":{b},\"keep\":{keep},\"samples\":{},\"commit_median_ms\":{c_med:.3},\"commit_p90_ms\":{c_p90:.3},\"dsp_replay_median_ms\":{r_med:.3},\"dsp_replay_p90_ms\":{r_p90:.3},\"cache_slots\":{slots},\"peak_rss_kib\":{peak_rss}}}",
            rba.commit_ms.len()
        )
        .map_err(|e| format!("write rollback summary failed: {e}"))?;
    }

    let elapsed_s = run_t0.elapsed().as_secs_f64();
    writeln!(
        out,
        "{{\"kind\":\"done\",\"model\":{},\"trace\":{},\"reserve_mib\":{reserve_mib},\"batches\":{},\"total_rows_checked\":{total_rows_checked},\"argmax_mismatches\":{total_argmax_mismatches},\"cache_slots\":{slots},\"snap_bytes\":{snap_bytes},\"ram_tier_bytes\":{ram_tier_bytes},\"peak_rss_kib\":{peak_rss},\"battery_temp_c\":{},\"skin_temp_c\":{},\"elapsed_s\":{elapsed_s:.2}}}",
        json_escape(&cfg.model_path),
        json_escape(&cfg.trace_path),
        format_usize_array(&cfg.verify_batches),
        format_opt_f64(bat_c),
        format_opt_f64(skin_c)
    )
    .map_err(|e| format!("write done failed: {e}"))?;
    let _ = out.flush();

    if total_argmax_mismatches > 0 {
        return Err(format!(
            "qwen4-trace failed: {total_argmax_mismatches} verify argmax mismatches out of {total_rows_checked} rows"
        ));
    }
    Ok(())
}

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
            if !(1..=MAX_B).contains(&b) {
                return Err(format!("SPEC_BATCHES entry '{p}' out of bounds (1..={MAX_B})"));
            }
            seen[b] = true;
        }
    }
    let sorted: Vec<usize> = (1..=MAX_B).filter(|&b| seen[b]).collect();
    if sorted.is_empty() {
        return Err("SPEC_BATCHES produced an empty list".into());
    }
    let order = interleave_order(&sorted);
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
            usize::MAX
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
        if sum_am > 0 {
            return Err(format!("verify argmax differences vs plain decode: {sum_am} of {total_checked}"));
        }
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
        if sum_am > 0 {
            return Err(format!("[argmax] verify argmax differences vs plain decode: {sum_am} of {total_checked}"));
        }
    }};
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    if a.iter()
        .any(|x| x == "--capture" || x == "--trace" || x == "--qwen4-price")
    {
        return match parse_qwen4_mode_args(&a)? {
            Qwen4Mode::Capture(cfg) => run_qwen4_capture(cfg),
            Qwen4Mode::Trace(cfg) => run_qwen4_trace(cfg),
        };
    }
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
        (ModelArch::Dory2, _) => {
            return Err("Dory2 backend is not supported yet".into());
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    use aegon_core::config::Qwen4MoeConfig;
    use aegon_core::format::{AegonWriter, ArchId, DType, ExpertDType, encode_expert_map_entry};
    use aegon_core::quant::{
        q4_row_stride_bytes, quantize_matrix_q2_g64, quantize_matrix_q3_g32,
        quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
    };
    use aegon_core::tokenizer::{AegonTokenizer, PreTokenizer};

    const HOST_FASTRPC_SHIM_C: &str = r#"
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) return NULL;
    uintptr_t u = (uintptr_t)p;
    if (u == 0u || u + sz > (uintptr_t)0xFFFFFFFFu) {
        munmap(p, sz);
        return NULL;
    }
    memset(p, 0, sz);
    return p;
}

static void xfree_low32(void *p, size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    munmap(p, sz);
}

typedef struct {
    void *ptr;
    size_t size;
} host_alloc_t;

static pthread_mutex_t g_alloc_mu = PTHREAD_MUTEX_INITIALIZER;
static host_alloc_t g_allocs[2048];
static size_t g_alloc_n = 0;

void rpcmem_init(void) {}

void *rpcmem_alloc2(int heapid, uint32_t flags, size_t size) {
    (void)heapid; (void)flags;
    size_t sz = (size + 4095u) & ~(size_t)4095u;
    if (sz == 0) sz = 4096u;
    void *p = xalloc_low32(sz);
    pthread_mutex_lock(&g_alloc_mu);
    if (g_alloc_n < 2048) {
        g_allocs[g_alloc_n].ptr = p;
        g_allocs[g_alloc_n].size = sz;
        g_alloc_n++;
    }
    pthread_mutex_unlock(&g_alloc_mu);
    return p;
}

void *rpcmem_alloc(int heapid, uint32_t flags, int size) {
    return rpcmem_alloc2(heapid, flags, (size > 0) ? (size_t)size : 4096u);
}

void rpcmem_free(void *po) {
    if (!po) return;
    size_t sz = 0;
    pthread_mutex_lock(&g_alloc_mu);
    for (size_t i = 0; i < g_alloc_n; i++) {
        if (g_allocs[i].ptr == po) {
            sz = g_allocs[i].size;
            g_allocs[i] = g_allocs[--g_alloc_n];
            break;
        }
    }
    pthread_mutex_unlock(&g_alloc_mu);
    if (sz > 0) xfree_low32(po, sz);
}

int rpcmem_to_fd(void *po) {
    return po ? 100 : -1;
}

int remote_mem_map(int domain, int fd, int flags, uint64_t vaddrin, size_t size, uint64_t *vaddrout) {
    (void)domain; (void)flags; (void)size;
    if (fd < 0 || !vaddrout || vaddrin == 0 || vaddrin > 0xFFFFFFFFULL) return -1;
    *vaddrout = vaddrin;
    return 0;
}

int remote_mem_unmap(int domain, uint64_t vaddr, size_t size) {
    (void)domain; (void)vaddr; (void)size;
    return 0;
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    (void)req; (void)data; (void)datalen;
    return 0;
}

int remote_handle64_open(const char *uri, uint64_t *h) {
    (void)uri;
    if (!h) return -1;
    *h = 1ULL;
    return 0;
}

int remote_handle64_control(uint64_t h, uint32_t req, void *data, uint32_t datalen) {
    (void)h; (void)req; (void)data; (void)datalen;
    return 0;
}

int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    return aegon_dsp_skel_handle_invoke(h, sc, pra);
}

int remote_handle64_close(uint64_t h) {
    (void)h;
    return 0;
}
"#;

    fn gen_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut st = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            let u = ((st >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.push(u * scale);
        }
        out
    }

    fn write_synthetic_qwen4_model(path: &Path) {
        let hs = 512usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 256usize;
        let inter = 512usize;
        let n_experts = 48usize;
        let topk = 2usize;
        let vocab = 16usize;
        let ple_h = 2usize;
        let ple_hd = 32usize;
        let ple_emb_dim = 2 * ple_h * ple_hd;

        let cfg = Qwen4MoeConfig {
            vocab_size: vocab,
            hidden_size: hs,
            num_hidden_layers: 2,
            hc_count: hc,
            hc_lowrank: hc_lr,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 128,
            rotary_dim: 64,
            rope_theta: 10000000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![true, false],
            indexer_n_heads: 1,
            indexer_head_dim: 64,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 4,
            ssm_inner_size: 512,
            num_experts: n_experts,
            num_experts_per_tok: topk,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: ple_h,
            ple_head_dim: ple_hd,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![131, 257, 521],
            ple_head_offsets: vec![0, 4, 8, 12],
            ple_head_vocab_sizes: vec![4, 4, 4, 4],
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
            pre_tokenizer: PreTokenizer::LegacyQwenGpt2,
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.08), r, c)
        };
        let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 0.25);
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

        let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
        wr.add_tensor("per_layer_token_embd.weight", DType::Q4G32, &[16, ple_hd as u64], &rowpacked(16, ple_hd, 11)).unwrap();
        wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(vocab, hs, 2)).unwrap();
        wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
        wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
        wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

        for l in 0..2usize {
            let p = format!("blk.{l}");
            let s = (l as u64 + 1) * 1000;
            if l == 1 {
                wr.add_tensor(&format!("{p}.ple_key.weight"), DType::Q4G32, &[hc_hs as u64, ple_emb_dim as u64], &q4_mat(hc_hs, ple_emb_dim, s + 1)).unwrap();
                wr.add_tensor(&format!("{p}.ple_value.weight"), DType::Q4G32, &[hs as u64, ple_emb_dim as u64], &q4_mat(hs, ple_emb_dim, s + 2)).unwrap();
                wr.add_tensor(&format!("{p}.ple_norm_key.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.ple_norm_query.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.ple_norm_conv.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.ple_conv1d.weight"), DType::F32, &[hc_hs as u64, 4], &f32_bytes(&gen_vec(hc_hs * 4, s + 3, 0.1))).unwrap();
            }
            wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 5)).unwrap();
            wr.add_tensor(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 6)).unwrap();
            if l == 0 {
                let qkv_dim = cfg.ssm_qkv_dim();
                let inner = cfg.ssm_inner_size;
                wr.add_tensor(&format!("{p}.attn_qkv_gate.weight"), DType::Q4G32, &[(qkv_dim + inner) as u64, hs as u64], &q4_mat(qkv_dim + inner, hs, s + 7)).unwrap();
                wr.add_tensor(&format!("{p}.ssm_beta_alpha.weight"), DType::F32, &[(2 * cfg.ssm_num_v_heads) as u64, hs as u64], &f32_bytes(&gen_vec(2 * cfg.ssm_num_v_heads * hs, s + 8, 0.05))).unwrap();
                wr.add_tensor(&format!("{p}.ssm_out.weight"), DType::Q4G32, &[hs as u64, inner as u64], &q4_mat(hs, inner, s + 9)).unwrap();
                wr.add_tensor(&format!("{p}.ssm_conv1d.weight"), DType::F32, &[qkv_dim as u64, 4], &f32_bytes(&gen_vec(qkv_dim * 4, s + 10, 0.15))).unwrap();
                wr.add_tensor(&format!("{p}.ssm_a"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[-0.4; 4])).unwrap();
                wr.add_tensor(&format!("{p}.ssm_dt.bias"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[0.1; 4])).unwrap();
                wr.add_tensor(&format!("{p}.ssm_norm.weight"), DType::F32, &[cfg.ssm_v_head_dim() as u64], &f32_bytes(&[1.0; 128])).unwrap();
            } else {
                let q_dim = cfg.num_attention_heads * cfg.head_dim;
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[(q_dim * 2) as u64, hs as u64], &q4_mat(q_dim * 2, hs, s + 7)).unwrap();
                wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &q4_mat(kv_dim, hs, s + 8)).unwrap();
                wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &q4_mat(kv_dim, hs, s + 9)).unwrap();
                wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], &q4_mat(hs, q_dim, s + 10)).unwrap();
                wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[cfg.head_dim as u64], &f32_bytes(&[1.0; 128])).unwrap();
                wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[cfg.head_dim as u64], &f32_bytes(&[1.0; 128])).unwrap();
            }
            wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 11)).unwrap();
            wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 12)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s + 13, 0.2))).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s + 14, 0.1))).unwrap();
            wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 15)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 16)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, s + 17)).unwrap();

            let s2 = ExpertDType::Q2G64.record_bytes(hs, inter);
            let s3 = ExpertDType::Q3G32.record_bytes(hs, inter);
            let mut tpl2: Vec<Vec<u8>> = Vec::with_capacity(4);
            let mut tpl3: Vec<Vec<u8>> = Vec::with_capacity(4);
            for t in 0..4usize {
                let wg = gen_vec(inter * hs, s + 100 + t as u64 * 3, 0.08);
                let wu = gen_vec(inter * hs, s + 101 + t as u64 * 3, 0.08);
                let wd = gen_vec(hs * inter, s + 102 + t as u64 * 3, 0.08);
                let mut r2 = Vec::with_capacity(s2);
                r2.extend_from_slice(&quantize_matrix_q2_g64(&wg, inter, hs));
                r2.extend_from_slice(&quantize_matrix_q2_g64(&wu, inter, hs));
                r2.extend_from_slice(&quantize_matrix_q2_g64(&wd, hs, inter));
                tpl2.push(r2);
                let mut r3 = Vec::with_capacity(s3);
                r3.extend_from_slice(&quantize_matrix_q3_g32(&wg, inter, hs));
                r3.extend_from_slice(&quantize_matrix_q3_g32(&wu, inter, hs));
                r3.extend_from_slice(&quantize_matrix_q3_g32(&wd, hs, inter));
                tpl3.push(r3);
            }
            let mut b2 = Vec::new();
            let mut b3 = Vec::new();
            let mut map_bytes = Vec::new();
            let mut i2 = 0usize;
            let mut i3 = 0usize;
            for e in 0..n_experts {
                if e % 2 == 0 {
                    b2.extend_from_slice(&tpl2[i2 % tpl2.len()]);
                    map_bytes.extend_from_slice(&encode_expert_map_entry(ExpertDType::Q2G64, i2).unwrap().to_le_bytes());
                    i2 += 1;
                } else {
                    b3.extend_from_slice(&tpl3[i3 % tpl3.len()]);
                    map_bytes.extend_from_slice(&encode_expert_map_entry(ExpertDType::Q3G32, i3).unwrap().to_le_bytes());
                    i3 += 1;
                }
            }
            wr.add_tensor(&ExpertDType::Q2G64.tensor_name(l), DType::Q2G64, &[i2 as u64, s2 as u64], &b2).unwrap();
            wr.add_tensor(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[i3 as u64, s3 as u64], &b3).unwrap();
            wr.add_tensor(&format!("{p}.exps_map"), DType::U16, &[n_experts as u64], &map_bytes).unwrap();
        }
        wr.finish().unwrap();
    }

    #[test]
    fn qwen4_price_helpers_and_mismatch_detection() {
        assert_eq!(interleave_order(&[2, 3, 4, 6, 8]), vec![8, 2, 6, 3, 4]);
        let sched = build_interleaved_schedule(&[2, 3, 4, 6, 8]);
        let n_plain = sched.iter().filter(|&&e| e == SchedEntry::Plain).count();
        assert!(n_plain >= 2, "plain must appear >= 2x per cycle: {sched:?}");
        for b in [2usize, 3, 4, 6, 8] {
            let nb = sched.iter().filter(|&&e| e == SchedEntry::Verify(b)).count();
            assert!(n_plain >= nb, "plain count {n_plain} < B={b} count {nb}");
        }
        assert_eq!(keeps_for_batch(8), vec![1, 2, 4, 6, 7, 8]);
        assert!(keeps_for_batch(6).contains(&6));
        assert_eq!(check_verify_argmaxes(&[vec![0.1, 0.9], vec![0.8, 0.2]], &[1, 0]), 0);
        assert_eq!(check_verify_argmaxes(&[vec![0.1, 0.9], vec![0.8, 0.2]], &[1, 1]), 1);

        let truth = [10u32, 20, 30, 40, 50, 60];
        let pool = [10u32, 20, 30, 40, 50, 60, 70, 80];
        let mut rng = 42u64;
        let drafted = build_wrong_draft_batch(&truth, 3, &pool, 100, &mut rng);
        assert_eq!(&drafted[..3], &truth[..3]);
        for j in 3..6 {
            assert_ne!(drafted[j], truth[j], "row {j} beyond keep must be wrong");
            assert!(pool.contains(&drafted[j]));
        }
        let all_keep = build_wrong_draft_batch(&truth, 6, &pool, 100, &mut rng);
        assert_eq!(all_keep, truth);

        assert_eq!(parse_temp_raw_c(325), Some(32.5));
        assert_eq!(parse_temp_raw_c(34500), Some(34.5));
        assert_eq!(parse_temp_raw_c(0), None);
    }

    #[test]
    fn qwen4_price_end_to_end_on_host_hvx_emulator() {
        if let Ok(mode) = std::env::var("AEGON_SPEC_COST_EMU_MODE") {
            let model_path = std::env::var("AEGON_SPEC_COST_EMU_MODEL").unwrap();
            let dsp_dir = std::env::var("AEGON_SPEC_COST_EMU_DIR").unwrap();
            let trace_path = std::env::var("AEGON_SPEC_COST_EMU_TRACE").unwrap();
            let out_path = std::env::var("AEGON_SPEC_COST_EMU_OUT").unwrap();
            let mut file = std::fs::File::create(&out_path).unwrap();
            match mode.as_str() {
                "capture" => {
                    let args: Vec<String> = vec![
                        "spec_cost",
                        &model_path,
                        "hexagon",
                        &dsp_dir,
                        "--capture",
                        &trace_path,
                        "--smoke",
                        "--tokens-per-prompt",
                        "24",
                        "--warmup",
                        "2",
                        "--max-ctx",
                        "64",
                        "--threads",
                        "2",
                    ]
                    .into_iter()
                    .map(String::from)
                    .collect();
                    let Qwen4Mode::Capture(cfg) = parse_qwen4_mode_args(&args).unwrap() else {
                        panic!("expected capture mode");
                    };
                    run_qwen4_capture_with_writer(cfg, &mut file).unwrap();
                }
                "trace" => {
                    let reserve = std::env::var("AEGON_SPEC_COST_EMU_RESERVE").unwrap();
                    let args: Vec<String> = vec![
                        "spec_cost",
                        &model_path,
                        "hexagon",
                        &dsp_dir,
                        "--trace",
                        &trace_path,
                        "--batches",
                        "1,2,3,4,6,8",
                        "--drafter-reserve-mib",
                        &reserve,
                        "--cooldown-ms",
                        "0",
                        "--seed",
                        "1337",
                        "--max-ctx",
                        "64",
                        "--threads",
                        "2",
                    ]
                    .into_iter()
                    .map(String::from)
                    .collect();
                    let Qwen4Mode::Trace(cfg) = parse_qwen4_mode_args(&args).unwrap() else {
                        panic!("expected trace mode");
                    };
                    run_qwen4_trace_with_writer(cfg, &mut file).unwrap();
                }
                other => panic!("unexpected EMU_MODE '{other}'"),
            }
            return;
        }

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("dsp/aegon_dsp");
        let pid = std::process::id();
        let tmp_dir = std::env::temp_dir().join(format!("aegon_spec_cost_emu_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let shim_c = tmp_dir.join("host_fastrpc_shim.c");
        let shim_so = tmp_dir.join("libcdsprpc.so");
        std::fs::write(&shim_c, HOST_FASTRPC_SHIM_C).unwrap();
        let status = Command::new("cc")
            .args([
                "-O0",
                "-fPIC",
                "-shared",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-I",
            ])
            .arg(&dsp_dir)
            .arg(&shim_c)
            .arg("-o")
            .arg(&shim_so)
            .args(["-lpthread", "-lm"])
            .status()
            .expect("compile host FastRPC emulator shim");
        assert!(status.success(), "compiling host FastRPC emulator shim failed");

        let model_path = tmp_dir.join("synth_qwen4.aegon");
        write_synthetic_qwen4_model(&model_path);
        let trace_path = tmp_dir.join("trace.json");
        let cap_out = tmp_dir.join("capture.jsonl");
        let exe = std::env::current_exe().expect("current test executable");

        let run_child = |mode: &str, reserve: &str, out_p: &Path| {
            let out = Command::new(&exe)
                .args([
                    "--exact",
                    "tests::qwen4_price_end_to_end_on_host_hvx_emulator",
                    "--nocapture",
                ])
                .env("LD_LIBRARY_PATH", &tmp_dir)
                .env("AEGON_STEP_LINK", "0")
                .env("AEGON_SPEC_COST_EMU_MODE", mode)
                .env("AEGON_SPEC_COST_EMU_MODEL", &model_path)
                .env("AEGON_SPEC_COST_EMU_DIR", &tmp_dir)
                .env("AEGON_SPEC_COST_EMU_TRACE", &trace_path)
                .env("AEGON_SPEC_COST_EMU_RESERVE", reserve)
                .env("AEGON_SPEC_COST_EMU_OUT", out_p)
                .output()
                .expect("run host HVX emulator child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "child mode={mode} reserve={reserve} failed (rc={:?}):\nstderr:\n{stderr}\nstdout:\n{stdout}",
                out.status.code()
            );
            std::fs::read_to_string(out_p).unwrap_or_default()
        };

        let cap_jsonl = run_child("capture", "0", &cap_out);
        assert!(trace_path.exists(), "capture did not create trace file");
        let cap_line = cap_jsonl.lines().next().expect("capture_done JSON line");
        let cap_val = parse_json(cap_line.as_bytes()).expect("valid capture_done JSON");
        assert_eq!(cap_val.get("kind").and_then(|v| v.as_str()), Some("capture_done"));

        let mut slots_by_reserve: BTreeMap<usize, usize> = BTreeMap::new();
        for &res in &[0usize, 4usize] {
            let out_p = tmp_dir.join(format!("trace_r{res}.jsonl"));
            let jsonl = run_child("trace", &res.to_string(), &out_p);

            let mut last_pos_by_dom: BTreeMap<String, usize> = BTreeMap::new();
            let mut plain_samples = 0usize;
            let mut verify_samples: BTreeMap<usize, usize> = BTreeMap::new();
            let mut saw_keep_eq_b = false;
            let mut saw_keep_lt_b = false;
            let mut saw_done = false;

            for line in jsonl.lines() {
                assert!(!line.trim().is_empty());
                let val = parse_json(line.as_bytes())
                    .unwrap_or_else(|e| panic!("invalid JSON line '{line}': {e}"));
                let kind = val.get("kind").and_then(|v| v.as_str()).unwrap_or("");
                match kind {
                    "step" => {
                        let dom = val.get("domain").and_then(|v| v.as_str()).unwrap().to_string();
                        let pos = val.get("pos").and_then(|v| v.as_usize()).unwrap();
                        if let Some(&prev) = last_pos_by_dom.get(&dom) {
                            assert!(pos > prev, "domain {dom} revisited pos {pos} <= {prev}");
                        }
                        last_pos_by_dom.insert(dom, pos);
                        assert_eq!(val.get("argmax_ok").and_then(|v| v.as_bool()), Some(true));
                        assert!(val.get("slot_hits").is_some());
                        assert!(val.get("ram_tier_hits").is_some());
                        assert!(val.get("flash_bytes").is_some());
                        assert!(val.get("flash_bytes_per_kept_tok").is_some());
                        assert!(val.get("battery_temp_c").is_some());
                        assert!(val.get("skin_temp_c").is_some());
                    }
                    "summary_batch" => {
                        let mode = val.get("mode").and_then(|v| v.as_str()).unwrap();
                        let b = val.get("batch").and_then(|v| v.as_usize()).unwrap();
                        let samples = val.get("samples").and_then(|v| v.as_usize()).unwrap();
                        let mm = val.get("argmax_mismatches").and_then(|v| v.as_usize()).unwrap();
                        let slots = val.get("cache_slots").and_then(|v| v.as_usize()).unwrap();
                        assert_eq!(mm, 0, "summary_batch mismatch: {line}");
                        assert!(val.get("peak_rss_kib").and_then(|v| v.as_usize()).unwrap_or(0) > 0);
                        assert!(val.get("slot_hits_median").is_some());
                        assert!(val.get("ram_tier_hits_median").is_some());
                        assert!(val.get("flash_bytes_per_kept_tok_median").is_some());
                        slots_by_reserve.insert(res, slots);
                        if mode == "plain" {
                            plain_samples = samples;
                        } else {
                            verify_samples.insert(b, samples);
                        }
                    }
                    "summary_rollback" => {
                        let b = val.get("batch").and_then(|v| v.as_usize()).unwrap();
                        let k = val.get("keep").and_then(|v| v.as_usize()).unwrap();
                        assert!(b >= 2);
                        if k == b {
                            saw_keep_eq_b = true;
                            let r_med = val.get("dsp_replay_median_ms").and_then(|v| v.as_f64()).unwrap();
                            assert_eq!(r_med, 0.0, "keep==batch must skip replay");
                        } else if k < b {
                            saw_keep_lt_b = true;
                        }
                    }
                    "done" => {
                        saw_done = true;
                        assert_eq!(val.get("reserve_mib").and_then(|v| v.as_usize()), Some(res));
                        assert_eq!(val.get("argmax_mismatches").and_then(|v| v.as_usize()), Some(0));
                        assert!(val.get("total_rows_checked").and_then(|v| v.as_usize()).unwrap_or(0) > 0);
                    }
                    other => panic!("unexpected JSON kind '{other}'"),
                }
            }
            assert!(plain_samples > 0, "missing plain samples for reserve={res}");
            let mut got_b: Vec<usize> = verify_samples.keys().copied().collect();
            got_b.sort_unstable();
            assert_eq!(got_b, vec![2, 3, 4, 6, 8], "missing verify batches for reserve={res}");
            for (&b, &cnt) in &verify_samples {
                assert!(cnt > 0, "zero samples for B={b}");
                assert!(
                    plain_samples >= cnt,
                    "plain samples ({plain_samples}) < B={b} samples ({cnt}) at reserve={res}"
                );
            }
            assert!(saw_keep_eq_b, "missing keep == batch rollback summary for reserve={res}");
            assert!(saw_keep_lt_b, "missing keep < batch rollback summary for reserve={res}");
            assert!(saw_done, "missing done line for reserve={res}");
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert!(
            slots_by_reserve[&4] < slots_by_reserve[&0],
            "drafter VA reserve must reduce cache slots: {:?}",
            slots_by_reserve
        );
    }
}
