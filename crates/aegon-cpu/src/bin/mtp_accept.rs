//! Native MTP drafter oracle verifier, offline acceptance ablation harness, and standalone phone benchmark.
//!
//! Usage:
//!   mtp_accept --oracle /tmp/claude-1000/w3-mtp
//!   mtp_accept --model <gemma4-e2b|gemma4-e4b|qwen35-2b|qwen35-4b|all> [--threads 6] [--tokens 64] [--k 3]
//!   mtp_accept --dump-trace --model <name> --out <trace.bin> [--threads 6] [--tokens 64]
//!   mtp_accept --ablate --model <name> --trace <trace.bin> [--threads 6]
//!   mtp_accept --bench --trace <trace.bin> --mtp <dir> [--quant q4|q4mse|q8] [--shortlist 32768] [--threads 4] [--steps 120]

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::mtp::{KvCacheView, MtpDrafter, MtpQuantFormat};
use aegon_core::quant::quantize_matrix_q4_g32;
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_cpu::kernels::f32_gemv;
use aegon_cpu::mtp_gemma4::{
    FastGemma4MtpDrafter, Gemma4EmbedSource, Gemma4MtpDrafter, QuantMatrix,
};
use aegon_cpu::mtp_qwen35::{
    FastQwen35MtpDrafter, Qwen35HeadSource, Qwen35MtpConfig, Qwen35MtpDrafter,
};
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};

const MTP_BASE: &str = "/srv/code/aegon/.local/models/mtp";
const GGUF_BASE: &str = "/srv/code/aegon/.local/models/unsloth";
const GEMMA4_E2B_TARGET: &str = "/tmp/gemma-4-E2B.aegon";
const TRACE_MAGIC: &[u8; 8] = b"AEGMTP1\0";

const PROMPTS: [(&str, &str); 6] = [
    (
        "explain",
        "Explain in plain terms how a bicycle stays upright while moving, and why it becomes harder to balance when you slow down.",
    ),
    (
        "story",
        "Write the opening paragraph of a short story about a lighthouse keeper who hears a strange radio broadcast during a winter storm.",
    ),
    (
        "advice",
        "Give practical advice for someone preparing for their first half-marathon in twelve weeks, covering pacing, rest, and nutrition.",
    ),
    (
        "email",
        "Write a brief, polite email to a colleague rescheduling Thursday's project review meeting to Friday afternoon and asking if 2:00 PM works.",
    ),
    (
        "code",
        "Write a clean Python function that parses a list of (start, end) integer intervals and merges all overlapping or adjacent intervals.",
    ),
    (
        "grounded_copy",
        "Summarize the following release note in two sentences, preserving every version number, date, and metric verbatim:\nRelease 4.12.3 (scheduled for November 14, 2026) reduces median cold-start latency from 418 ms to 192 ms on Android 15 devices and trims peak heap usage by 27.4% across 64 KB page builds. Legacy API endpoint /v1/sync-batch remains supported until March 31, 2027, after which clients must migrate to /v2/stream-sync.",
    ),
];

/// Optional 7th long prompt (~320 tokens) stored in Qwen traces strictly for the 0/64/128/256/all
/// prompt-window ablation (excluded from the 6-prompt standard overall numbers).
const LONG_WINDOW_PROMPT: (&str, &str) = (
    "long_window_320",
    "Read the following engineering briefing carefully and then write a concise action plan covering the three highest-priority items and their deadlines.\n\n\
    Briefing: Over the past quarter, the mobile runtime team migrated three core inference pipelines from floating-point fallback kernels to quantized integer dot-product paths across Snapdragon 8 Elite and Tensor G4 devices. \
    On Snapdragon 8 Elite, moving weight storage from interleaved row-major layouts to 128-byte aligned structure-of-arrays tiles cut L2 cache misses by 38% and lowered single-token decode latency for the 2B dense model from 47.2 ms to 28.9 ms at 4 threads. \
    However, memory pressure during concurrent background sync triggered three out-of-memory kills on 8 GB phones whenever the speculative draft model kept full f32 weight copies alongside the target model. \
    To address this, the storage team proposed memory-mapping sparse embedding tables directly from safetensors files and quantizing dense linear projections row-by-row into Q4_G32 or Q8_G32 buffers at load time, targeting peak drafter RSS under 1.2x quantized weight size and load times below 500 ms. \
    Meanwhile, the server verification harness flagged an alignment regression when sliding-window attention buffers wrapped past 512 tokens during speculative rollback: overwriting slot zero before target verification completed corrupted attention scores after partial rejection. \
    Reserving 64 slack slots in the sliding ring buffer eliminates that hazard for draft lengths up to 64 while adding only 128 KB of f16 memory. \
    Deadlines: (1) Quantized drafter load path and RSS audit due January 15, 2027; (2) Sliding-window rollback wrap tests merged by January 22, 2027; (3) On-device 4-thread benchmark report for both Gemma 4 and Qwen3.5 families signed off by January 29, 2027.",
);

#[inline]
fn argmax(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> &'a [u8] {
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        s
    }

    fn read_u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }

    fn read_u32_vec(&mut self, n: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.read_u32());
        }
        out
    }

    fn read_f32_vec(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let v = f32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
            self.pos += 4;
            out.push(v);
        }
        out
    }
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_u32_slice(w: &mut impl Write, xs: &[u32]) -> Result<(), String> {
    for &v in xs {
        write_u32(w, v)?;
    }
    Ok(())
}

fn write_f32_slice(w: &mut impl Write, xs: &[f32]) -> Result<(), String> {
    for &v in xs {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ============================================================================
// Saved Trace Format (reused for fast offline ablations & target-free phone bench)
// ============================================================================

struct PromptTrace {
    name: String,
    prompt_ids: Vec<u32>,
    gen_ids: Vec<u32>,
    /// Gemma4: `[gen_len * H]`; Qwen3.5: `[(prompt_len + gen_len - 1) * H]`
    hiddens: Vec<f32>,
    /// Gemma4 only: `[total_kv_len * n_kv * head_dim]`
    sl_k: Vec<f32>,
    sl_v: Vec<f32>,
    fl_k: Vec<f32>,
    fl_v: Vec<f32>,
}

struct SavedTrace {
    arch: u32, // 0 = Gemma4, 1 = Qwen35
    hidden_size: usize,
    vocab_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
    global_head_dim: usize,
    prompts: Vec<PromptTrace>,
    embeds: HashMap<u32, Vec<f32>>,
}

impl SavedTrace {
    fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?,
        );
        f.write_all(TRACE_MAGIC).map_err(|e| e.to_string())?;
        write_u32(&mut f, self.arch)?;
        write_u32(&mut f, self.hidden_size as u32)?;
        write_u32(&mut f, self.vocab_size as u32)?;
        write_u32(&mut f, self.n_kv_heads as u32)?;
        write_u32(&mut f, self.head_dim as u32)?;
        write_u32(&mut f, self.global_head_dim as u32)?;
        write_u32(&mut f, self.prompts.len() as u32)?;

        for p in &self.prompts {
            let nb = p.name.as_bytes();
            write_u32(&mut f, nb.len() as u32)?;
            f.write_all(nb).map_err(|e| e.to_string())?;
            write_u32(&mut f, p.prompt_ids.len() as u32)?;
            write_u32_slice(&mut f, &p.prompt_ids)?;
            write_u32(&mut f, p.gen_ids.len() as u32)?;
            write_u32_slice(&mut f, &p.gen_ids)?;
            write_u32(&mut f, p.hiddens.len() as u32)?;
            write_f32_slice(&mut f, &p.hiddens)?;
            write_u32(&mut f, p.sl_k.len() as u32)?;
            write_f32_slice(&mut f, &p.sl_k)?;
            write_f32_slice(&mut f, &p.sl_v)?;
            write_u32(&mut f, p.fl_k.len() as u32)?;
            write_f32_slice(&mut f, &p.fl_k)?;
            write_f32_slice(&mut f, &p.fl_v)?;
        }

        write_u32(&mut f, self.embeds.len() as u32)?;
        for (&tok, vec) in &self.embeds {
            write_u32(&mut f, tok)?;
            write_f32_slice(&mut f, vec)?;
        }
        f.flush().map_err(|e| e.to_string())
    }

    fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut r = BinReader::new(&bytes);
        if r.read_bytes(8) != TRACE_MAGIC {
            return Err(format!("invalid trace magic in {}", path.display()));
        }
        let arch = r.read_u32();
        let hidden_size = r.read_u32() as usize;
        let vocab_size = r.read_u32() as usize;
        let n_kv_heads = r.read_u32() as usize;
        let head_dim = r.read_u32() as usize;
        let global_head_dim = r.read_u32() as usize;
        let num_prompts = r.read_u32() as usize;

        let mut prompts = Vec::with_capacity(num_prompts);
        for _ in 0..num_prompts {
            let nlen = r.read_u32() as usize;
            let name = std::str::from_utf8(r.read_bytes(nlen))
                .map_err(|e| e.to_string())?
                .to_string();
            let plen = r.read_u32() as usize;
            let prompt_ids = r.read_u32_vec(plen);
            let glen = r.read_u32() as usize;
            let gen_ids = r.read_u32_vec(glen);
            let hlen = r.read_u32() as usize;
            let hiddens = r.read_f32_vec(hlen);
            let sl_len = r.read_u32() as usize;
            let sl_k = r.read_f32_vec(sl_len);
            let sl_v = r.read_f32_vec(sl_len);
            let fl_len = r.read_u32() as usize;
            let fl_k = r.read_f32_vec(fl_len);
            let fl_v = r.read_f32_vec(fl_len);
            prompts.push(PromptTrace {
                name,
                prompt_ids,
                gen_ids,
                hiddens,
                sl_k,
                sl_v,
                fl_k,
                fl_v,
            });
        }

        let n_emb = r.read_u32() as usize;
        let mut embeds = HashMap::with_capacity(n_emb);
        for _ in 0..n_emb {
            let tok = r.read_u32();
            let vec = r.read_f32_vec(hidden_size);
            embeds.insert(tok, vec);
        }
        Ok(Self {
            arch,
            hidden_size,
            vocab_size,
            n_kv_heads,
            head_dim,
            global_head_dim,
            prompts,
            embeds,
        })
    }
}

fn dump_gemma4_trace(
    label: &str,
    target_path: &str,
    out_path: &Path,
    threads: usize,
    max_gen_tokens: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    println!("Dumping trace for {label} -> {} ...", out_path.display());
    let ws = WeightSource::open(Path::new(target_path))?;
    let model = Arc::new(Gemma4CpuModel::load(ws)?);
    let hs = model.cfg.hidden_size;
    let n_kv = model.cfg.num_key_value_heads;
    let hd_s = model.cfg.head_dim;
    let hd_f = model.cfg.global_head_dim;
    let mut session = Gemma4CpuSession::new(Arc::clone(&model), 512, threads);

    let mut prompts = Vec::new();
    let mut embeds: HashMap<u32, Vec<f32>> = HashMap::new();

    for (pname, raw_prompt) in PROMPTS {
        session.reset();
        let formatted = format!("<|turn>user\n{raw_prompt}<turn|>\n<|turn>model\n");
        let prompt_ids = model.tokenizer.encode(&formatted, true);
        for &tid in &prompt_ids[..prompt_ids.len() - 1] {
            session.forward_token(tid, false)?;
        }
        session.forward_token(*prompt_ids.last().unwrap(), true)?;

        let mut gen_ids = Vec::with_capacity(max_gen_tokens);
        let mut hiddens = Vec::with_capacity(max_gen_tokens * hs);

        let mut next_tok = argmax(&session.logits);
        for _ in 0..max_gen_tokens {
            gen_ids.push(next_tok);
            hiddens.extend_from_slice(session.last_hidden());
            if model.cfg.eos_token_ids.contains(&next_tok) || gen_ids.len() >= max_gen_tokens {
                break;
            }
            session.forward_token(next_tok, true)?;
            next_tok = argmax(&session.logits);
        }

        // Capture the full linear KV trajectory [0..session.pos) from the two shared layers
        let total_kv = session.pos;
        let (sl_view, fl_view) = session.shared_kv_views()?;
        let sl_stride = n_kv * hd_s;
        let fl_stride = n_kv * hd_f;
        let mut sl_k = Vec::with_capacity(total_kv * sl_stride);
        let mut sl_v = Vec::with_capacity(total_kv * sl_stride);
        let mut fl_k = Vec::with_capacity(total_kv * fl_stride);
        let mut fl_v = Vec::with_capacity(total_kv * fl_stride);
        for p in 0..total_kv {
            let sl_slot = if sl_view.is_sliding { p % sl_view.capacity } else { p };
            let fl_slot = if fl_view.is_sliding { p % fl_view.capacity } else { p };
            sl_k.extend_from_slice(&sl_view.k[sl_slot * sl_stride..(sl_slot + 1) * sl_stride]);
            sl_v.extend_from_slice(&sl_view.v[sl_slot * sl_stride..(sl_slot + 1) * sl_stride]);
            fl_k.extend_from_slice(&fl_view.k[fl_slot * fl_stride..(fl_slot + 1) * fl_stride]);
            fl_v.extend_from_slice(&fl_view.v[fl_slot * fl_stride..(fl_slot + 1) * fl_stride]);
        }

        for &tok in prompt_ids.iter().chain(gen_ids.iter()) {
            if !embeds.contains_key(&tok) {
                let mut e = vec![0.0f32; hs];
                model.embed_token_scaled(tok, &mut e)?;
                embeds.insert(tok, e);
            }
        }
        println!(
            "  {pname:<14} prompt={} toks, gen={} toks",
            prompt_ids.len(),
            gen_ids.len()
        );
        prompts.push(PromptTrace {
            name: pname.to_string(),
            prompt_ids,
            gen_ids,
            hiddens,
            sl_k,
            sl_v,
            fl_k,
            fl_v,
        });
    }

    let trace = SavedTrace {
        arch: 0,
        hidden_size: hs,
        vocab_size: model.cfg.vocab_size,
        n_kv_heads: n_kv,
        head_dim: hd_s,
        global_head_dim: hd_f,
        prompts,
        embeds,
    };
    trace.save(out_path)?;
    println!(
        "Saved {label} trace ({:.2} MiB) in {:.1}s",
        std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn dump_qwen35_trace(
    label: &str,
    target_path: &str,
    out_path: &Path,
    threads: usize,
    max_gen_tokens: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    println!("Dumping trace for {label} -> {} ...", out_path.display());
    let ws = WeightSource::open(Path::new(target_path))?;
    let model = Arc::new(Qwen35CpuModel::load(ws)?);
    let hs = model.cfg.hidden_size;
    let mut session = Qwen35CpuSession::new(Arc::clone(&model), 768, threads);

    let mut prompts = Vec::new();
    let mut embeds: HashMap<u32, Vec<f32>> = HashMap::new();

    // Include the 6 standard prompts + 7th long prompt (~320 tokens) for window ablation
    let mut all_p: Vec<(&str, &str)> = PROMPTS.to_vec();
    all_p.push(LONG_WINDOW_PROMPT);

    for (pname, raw_prompt) in all_p {
        session.reset();
        let formatted = format!(
            "<|im_start|>user\n{raw_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        );
        let prompt_ids = model.tokenizer.encode(&formatted, true);
        let mut hiddens = Vec::with_capacity((prompt_ids.len() + max_gen_tokens) * hs);
        let mut h_tmp = vec![0.0f32; hs];

        for (idx, &tid) in prompt_ids.iter().enumerate() {
            let is_last = idx + 1 == prompt_ids.len();
            session.forward_token(tid, is_last)?;
            if is_last {
                hiddens.extend_from_slice(session.last_hidden());
            } else {
                session.copy_last_hidden(&mut h_tmp);
                hiddens.extend_from_slice(&h_tmp);
            }
        }

        let mut gen_ids = Vec::with_capacity(max_gen_tokens);
        let mut next_tok = argmax(&session.logits);
        for _ in 0..max_gen_tokens {
            gen_ids.push(next_tok);
            if model.cfg.eos_token_ids.contains(&next_tok) || gen_ids.len() >= max_gen_tokens {
                break;
            }
            session.forward_token(next_tok, true)?;
            hiddens.extend_from_slice(session.last_hidden());
            next_tok = argmax(&session.logits);
        }

        for &tok in prompt_ids.iter().chain(gen_ids.iter()) {
            if !embeds.contains_key(&tok) {
                let mut e = vec![0.0f32; hs];
                model.embed_token(tok, &mut e)?;
                embeds.insert(tok, e);
            }
        }
        println!(
            "  {pname:<16} prompt={} toks, gen={} toks",
            prompt_ids.len(),
            gen_ids.len()
        );
        prompts.push(PromptTrace {
            name: pname.to_string(),
            prompt_ids,
            gen_ids,
            hiddens,
            sl_k: Vec::new(),
            sl_v: Vec::new(),
            fl_k: Vec::new(),
            fl_v: Vec::new(),
        });
    }

    let trace = SavedTrace {
        arch: 1,
        hidden_size: hs,
        vocab_size: model.cfg.vocab_size,
        n_kv_heads: model.cfg.num_key_value_heads,
        head_dim: model.cfg.head_dim,
        global_head_dim: 0,
        prompts,
        embeds,
    };
    trace.save(out_path)?;
    println!(
        "Saved {label} trace ({:.2} MiB) in {:.1}s",
        std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

// ============================================================================
// Multi-K Scoring & Confidence AUROC / Threshold Analysis
// ============================================================================

#[derive(Default, Clone)]
struct MultiKScore {
    n_steps: usize,
    ok: [usize; 6],
}

impl MultiKScore {
    fn record(&mut self, draft: &[u32], truth: &[u32]) {
        self.n_steps += 1;
        let mut all_ok = true;
        for j in 0..6 {
            if all_ok && j < draft.len() && j < truth.len() && draft[j] == truth[j] {
                self.ok[j] += 1;
            } else {
                all_ok = false;
            }
        }
    }

    fn p(&self, j: usize) -> f64 {
        if self.n_steps == 0 {
            0.0
        } else {
            self.ok[j] as f64 / self.n_steps as f64
        }
    }

    fn mean_k(&self, k: usize) -> f64 {
        (0..k).map(|j| self.p(j)).sum()
    }

    fn print_summary(&self, label: &str) {
        println!(
            "  {:<26} n={:<3} | P1={:5.1}% P2={:5.1}% P3={:5.1}% P4={:5.1}% P5={:5.1}% P6={:5.1}% | K1={:.3} K2={:.3} K3={:.3} K4={:.3} K5={:.3} K6={:.3}",
            label,
            self.n_steps,
            self.p(0) * 100.0,
            self.p(1) * 100.0,
            self.p(2) * 100.0,
            self.p(3) * 100.0,
            self.p(4) * 100.0,
            self.p(5) * 100.0,
            self.mean_k(1),
            self.mean_k(2),
            self.mean_k(3),
            self.mean_k(4),
            self.mean_k(5),
            self.mean_k(6),
        );
    }
}

struct ConfSample {
    /// True iff prefix up to and including this step was accepted
    accepted: bool,
    prob: f32,
    margin: f32,
}

fn compute_auroc(samples: &[(f32, bool)]) -> f64 {
    let mut pos: Vec<f32> = samples.iter().filter(|s| s.1).map(|s| s.0).collect();
    let mut neg: Vec<f32> = samples.iter().filter(|s| !s.1).map(|s| s.0).collect();
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    pos.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    neg.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut wins = 0.0f64;
    let mut ties = 0.0f64;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if p == n {
                ties += 1.0;
            }
        }
    }
    (wins + 0.5 * ties) / ((pos.len() as f64) * (neg.len() as f64))
}

fn report_confidence(label: &str, rounds: &[Vec<ConfSample>], k_eval: usize) {
    let mut prob_pairs = Vec::new();
    let mut margin_pairs = Vec::new();
    let mut acc_p_sum = 0.0f64;
    let mut acc_m_sum = 0.0f64;
    let mut acc_n = 0usize;
    let mut rej_p_sum = 0.0f64;
    let mut rej_m_sum = 0.0f64;
    let mut rej_n = 0usize;

    for r in rounds {
        for s in r.iter().take(k_eval) {
            prob_pairs.push((s.prob, s.accepted));
            margin_pairs.push((s.margin, s.accepted));
            if s.accepted {
                acc_p_sum += s.prob as f64;
                acc_m_sum += s.margin as f64;
                acc_n += 1;
            } else {
                rej_p_sum += s.prob as f64;
                rej_m_sum += s.margin as f64;
                rej_n += 1;
            }
        }
    }
    let auroc_p = compute_auroc(&prob_pairs);
    let auroc_m = compute_auroc(&margin_pairs);
    println!(
        "\nCONFIDENCE ({label}, K={k_eval}): AUROC(top1_prob)={auroc_p:.4}, AUROC(margin)={auroc_m:.4} | mean_p acc={:.3} rej={:.3} | mean_margin acc={:.2} rej={:.2}",
        if acc_n > 0 { acc_p_sum / acc_n as f64 } else { 0.0 },
        if rej_n > 0 { rej_p_sum / rej_n as f64 } else { 0.0 },
        if acc_n > 0 { acc_m_sum / acc_n as f64 } else { 0.0 },
        if rej_n > 0 { rej_m_sum / rej_n as f64 } else { 0.0 },
    );

    // Threshold sweep for early stopping: stop drafting after first token with prob < thresh
    // (or skip remaining steps in the round once a token's confidence drops below thresh)
    let total_acc: usize = rounds
        .iter()
        .map(|r| r.iter().take(k_eval).filter(|s| s.accepted).count())
        .sum();
    let total_rej: usize = rounds
        .iter()
        .map(|r| r.iter().take(k_eval).filter(|s| !s.accepted).count())
        .sum();
    let n_rounds = rounds.len().max(1) as f64;

    println!("  [top1_prob early-stop sweep, stop drafting further tokens if p < thresh]:");
    for thresh in [0.0f32, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80] {
        let mut drafted = 0usize;
        let mut accepted = 0usize;
        let mut rejected = 0usize;
        for r in rounds {
            for s in r.iter().take(k_eval) {
                drafted += 1;
                if s.accepted {
                    accepted += 1;
                } else {
                    rejected += 1;
                }
                if thresh > 0.0 && s.prob < thresh {
                    break;
                }
            }
        }
        let rej_saved = if total_rej > 0 {
            100.0 * (total_rej - rejected) as f64 / total_rej as f64
        } else {
            0.0
        };
        let acc_kept = if total_acc > 0 {
            100.0 * accepted as f64 / total_acc as f64
        } else {
            100.0
        };
        let prec = if drafted > 0 {
            100.0 * accepted as f64 / drafted as f64
        } else {
            0.0
        };
        println!(
            "    p<{thresh:.2}: mean_drafted={:.2}  mean_acc={:.3}  prec={:5.1}%  acc_kept={:5.1}%  wasted_saved={:5.1}%",
            drafted as f64 / n_rounds,
            accepted as f64 / n_rounds,
            prec,
            acc_kept,
            rej_saved
        );
    }

    println!("  [margin early-stop sweep, stop drafting further tokens if margin < thresh]:");
    for thresh in [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0] {
        let mut drafted = 0usize;
        let mut accepted = 0usize;
        let mut rejected = 0usize;
        for r in rounds {
            for s in r.iter().take(k_eval) {
                drafted += 1;
                if s.accepted {
                    accepted += 1;
                } else {
                    rejected += 1;
                }
                if thresh > 0.0 && s.margin < thresh {
                    break;
                }
            }
        }
        let rej_saved = if total_rej > 0 {
            100.0 * (total_rej - rejected) as f64 / total_rej as f64
        } else {
            0.0
        };
        let acc_kept = if total_acc > 0 {
            100.0 * accepted as f64 / total_acc as f64
        } else {
            100.0
        };
        let prec = if drafted > 0 {
            100.0 * accepted as f64 / drafted as f64
        } else {
            0.0
        };
        println!(
            "    m<{thresh:.1}: mean_drafted={:.2}  mean_acc={:.3}  prec={:5.1}%  acc_kept={:5.1}%  wasted_saved={:5.1}%",
            drafted as f64 / n_rounds,
            accepted as f64 / n_rounds,
            prec,
            acc_kept,
            rej_saved
        );
    }
}

fn score_gemma4_ref_on_trace(
    trace: &SavedTrace,
    mtp_dir: &Path,
    target_ws: &WeightSource,
    k_eval: usize,
) -> Result<MultiKScore, String> {
    let mut ref_d = Gemma4MtpDrafter::load_dir(mtp_dir)?;
    let hs = trace.hidden_size;
    let n_kv = trace.n_kv_heads;
    let hd_s = trace.head_dim;
    let hd_f = trace.global_head_dim;
    let scale = (hs as f32).sqrt();
    let mut overall = MultiKScore::default();
    let mut draft_vec = Vec::with_capacity(k_eval);

    for p in trace.prompts.iter().take(6) {
        let n_score = p.gen_ids.len().saturating_sub(6);
        let plen = p.prompt_ids.len();
        for i in 0..n_score {
            let kv_len = plen + i;
            let sl_kv = KvCacheView {
                is_sliding: false,
                capacity: kv_len,
                kv_len,
                n_kv_heads: n_kv,
                head_dim: hd_s,
                k: &p.sl_k,
                v: &p.sl_v,
            };
            let fl_kv = KvCacheView {
                is_sliding: false,
                capacity: kv_len,
                kv_len,
                n_kv_heads: n_kv,
                head_dim: hd_f,
                k: &p.fl_k,
                v: &p.fl_v,
            };
            let h = &p.hiddens[i * hs..(i + 1) * hs];
            ref_d.draft(
                p.gen_ids[i],
                h,
                kv_len,
                &sl_kv,
                &fl_kv,
                k_eval,
                |tok, out| {
                    target_ws.lookup_row_f32("embed", tok as usize, out)?;
                    for v in out.iter_mut() {
                        *v *= scale;
                    }
                    Ok(())
                },
                &mut draft_vec,
            )?;
            overall.record(&draft_vec, &p.gen_ids[i + 1..i + 1 + k_eval]);
        }
    }
    Ok(overall)
}

fn score_gemma4_fast_on_trace(
    trace: &SavedTrace,
    mtp_dir: &Path,
    target_ws: WeightSource,
    fmt: MtpQuantFormat,
    threads: usize,
    k_eval: usize,
    collect_conf: bool,
) -> Result<(MultiKScore, Vec<Vec<ConfSample>>, f64, usize), String> {
    let t_load = Instant::now();
    let mut fast = FastGemma4MtpDrafter::load_standalone(
        mtp_dir,
        Gemma4EmbedSource::TargetWeights(target_ws),
        fmt,
        512,
        threads,
    )?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let w_bytes = fast.quantized_weight_bytes();

    let hs = trace.hidden_size;
    let sl_stride = trace.n_kv_heads * trace.head_dim;
    let fl_stride = trace.n_kv_heads * trace.global_head_dim;
    let mut overall = MultiKScore::default();
    let mut rounds = Vec::new();
    let mut draft_toks = Vec::with_capacity(k_eval);
    let mut draft_probs = Vec::with_capacity(k_eval);
    let mut draft_margins = Vec::with_capacity(k_eval);

    for p in trace.prompts.iter().take(6) {
        fast.reset();
        let plen = p.prompt_ids.len();
        // Push prompt KV slots [0..plen)
        fast.push_kv_range(
            0,
            plen,
            &p.sl_k[..plen * sl_stride],
            &p.sl_v[..plen * sl_stride],
            &p.fl_k[..plen * fl_stride],
            &p.fl_v[..plen * fl_stride],
        )?;
        let n_score = p.gen_ids.len().saturating_sub(6);
        for i in 0..n_score {
            if i > 0 {
                let pos = plen + i - 1;
                fast.push_kv_range(
                    pos,
                    pos + 1,
                    &p.sl_k[pos * sl_stride..(pos + 1) * sl_stride],
                    &p.sl_v[pos * sl_stride..(pos + 1) * sl_stride],
                    &p.fl_k[pos * fl_stride..(pos + 1) * fl_stride],
                    &p.fl_v[pos * fl_stride..(pos + 1) * fl_stride],
                )?;
            }
            let h = &p.hiddens[i * hs..(i + 1) * hs];
            fast.draft_with_stats(
                p.gen_ids[i],
                h,
                k_eval,
                &mut draft_toks,
                &mut draft_probs,
                &mut draft_margins,
            )?;
            let truth = &p.gen_ids[i + 1..i + 1 + k_eval];
            overall.record(&draft_toks, truth);
            if collect_conf {
                let mut r = Vec::with_capacity(k_eval);
                let mut ok_prefix = true;
                for j in 0..k_eval {
                    ok_prefix = ok_prefix && draft_toks[j] == truth[j];
                    r.push(ConfSample {
                        accepted: ok_prefix,
                        prob: draft_probs[j],
                        margin: draft_margins[j],
                    });
                }
                rounds.push(r);
            }
        }
    }
    Ok((overall, rounds, load_ms, w_bytes))
}

fn ablate_gemma4(
    label: &str,
    target_path: &str,
    mtp_dir: &str,
    trace_path: &Path,
    threads: usize,
) -> Result<(), String> {
    println!("\n====================================================================");
    println!("ABLATION: {label} (trace={})", trace_path.display());
    let trace = SavedTrace::load(trace_path)?;
    let ws = WeightSource::open(Path::new(target_path))?;

    let ref_score = score_gemma4_ref_on_trace(&trace, Path::new(mtp_dir), &ws, 6)?;
    ref_score.print_summary("F32 reference");

    let mut q8_rounds = Vec::new();
    for (name, fmt, keep_conf) in [
        ("Q8_G32 + f16KV + mmapBF16", MtpQuantFormat::Q8G32, true),
        ("Q4_G32 + f16KV + mmapBF16", MtpQuantFormat::Q4G32, false),
        ("Q4_G32_MSE+f16KV+mmapBF16", MtpQuantFormat::Q4G32Mse, false),
    ] {
        let (sc, rds, load_ms, w_bytes) = score_gemma4_fast_on_trace(
            &trace,
            Path::new(mtp_dir),
            ws.clone(),
            fmt,
            threads,
            6,
            keep_conf,
        )?;
        sc.print_summary(name);
        println!(
            "    load={load_ms:.1} ms, quant_weights={:.2} MiB, delta_P1={:+.2}pp, delta_K3={:+.3}",
            w_bytes as f64 / (1024.0 * 1024.0),
            (sc.p(0) - ref_score.p(0)) * 100.0,
            sc.mean_k(3) - ref_score.mean_k(3),
        );
        if keep_conf {
            q8_rounds = rds;
        }
    }
    report_confidence(&format!("{label} Q8_G32"), &q8_rounds, 3);
    report_confidence(&format!("{label} Q8_G32"), &q8_rounds, 6);
    Ok(())
}

fn score_qwen35_ref_on_trace(
    trace: &SavedTrace,
    mtp_dir: &Path,
    target_ws: &WeightSource,
    threads: usize,
    k_eval: usize,
) -> Result<MultiKScore, String> {
    let mut ref_d = Qwen35MtpDrafter::load_dir(mtp_dir, 768, threads)?;
    let pool = aegon_cpu::pool::CpuPool::new(threads);
    let hs = trace.hidden_size;
    let vocab = trace.vocab_size;
    let mut logits = vec![0.0f32; vocab];
    let mut act_q = vec![0i8; hs];
    let mut act_sc = vec![0.0f32; hs / 32];
    let mut act_sum = vec![0i32; hs / 32];
    let lm_view = target_ws.matrix("token_embd.weight")?;

    let mut overall = MultiKScore::default();
    let mut draft_toks = Vec::with_capacity(k_eval);

    for p in trace.prompts.iter().take(6) {
        ref_d.reset();
        let plen = p.prompt_ids.len();
        for pos in 0..plen.saturating_sub(1) {
            let h = &p.hiddens[pos * hs..(pos + 1) * hs];
            ref_d.prefill_step(p.prompt_ids[pos + 1], h, |tok, out| {
                target_ws.lookup_row_f32("token_embd.weight", tok as usize, out)
            })?;
        }
        let n_score = p.gen_ids.len().saturating_sub(6);
        for i in 0..n_score {
            let prev_h = &p.hiddens[(plen - 1 + i) * hs..(plen + i) * hs];
            let committed = ref_d.kv_len() + 1;
            ref_d.draft(
                p.gen_ids[i],
                prev_h,
                k_eval,
                |tok, out| target_ws.lookup_row_f32("token_embd.weight", tok as usize, out),
                |hid| {
                    aegon_core::quant::quantize_act_q8_g32(hid, &mut act_q, &mut act_sc, &mut act_sum);
                    aegon_cpu::kernels::gemv_view_pool(
                        &pool, lm_view, hid, &act_q, &act_sc, &act_sum, &mut logits,
                    );
                    Ok(argmax(&logits))
                },
                &mut draft_toks,
            )?;
            overall.record(&draft_toks, &p.gen_ids[i + 1..i + 1 + k_eval]);
            ref_d.rollback(committed);
        }
    }
    Ok(overall)
}

fn score_qwen35_fast_on_trace(
    fast: &mut FastQwen35MtpDrafter,
    trace: &SavedTrace,
    prompt_indices: &[usize],
    prompt_window: usize,
    k_eval: usize,
    collect_conf: bool,
) -> Result<(MultiKScore, Vec<Vec<ConfSample>>), String> {
    let hs = trace.hidden_size;
    let mut overall = MultiKScore::default();
    let mut rounds = Vec::new();
    let mut draft_toks = Vec::with_capacity(k_eval);
    let mut draft_probs = Vec::with_capacity(k_eval);
    let mut draft_margins = Vec::with_capacity(k_eval);

    for &pidx in prompt_indices {
        let p = &trace.prompts[pidx];
        let plen = p.prompt_ids.len();
        fast.prefill_prompt(&p.prompt_ids, &p.hiddens[..plen * hs], prompt_window)?;
        let n_score = p.gen_ids.len().saturating_sub(6);
        for i in 0..n_score {
            let prev_h = &p.hiddens[(plen - 1 + i) * hs..(plen + i) * hs];
            fast.draft_with_stats(
                p.gen_ids[i],
                prev_h,
                k_eval,
                &mut draft_toks,
                &mut draft_probs,
                &mut draft_margins,
            )?;
            let truth = &p.gen_ids[i + 1..i + 1 + k_eval];
            overall.record(&draft_toks, truth);
            if collect_conf {
                let mut r = Vec::with_capacity(k_eval);
                let mut ok_prefix = true;
                for j in 0..k_eval {
                    ok_prefix = ok_prefix && draft_toks[j] == truth[j];
                    r.push(ConfSample {
                        accepted: ok_prefix,
                        prob: draft_probs[j],
                        margin: draft_margins[j],
                    });
                }
                rounds.push(r);
            }
        }
    }
    Ok((overall, rounds))
}

fn ablate_qwen35(
    label: &str,
    target_path: &str,
    mtp_dir: &str,
    trace_path: &Path,
    threads: usize,
) -> Result<(), String> {
    println!("\n====================================================================");
    println!("ABLATION: {label} (trace={})", trace_path.display());
    let trace = SavedTrace::load(trace_path)?;
    let ws = WeightSource::open(Path::new(target_path))?;
    let std6: Vec<usize> = (0..6.min(trace.prompts.len())).collect();
    let long_idx: Vec<usize> = if trace.prompts.len() > 6 { vec![6] } else { vec![] };

    let ref_score = score_qwen35_ref_on_trace(&trace, Path::new(mtp_dir), &ws, threads, 6)?;
    ref_score.print_summary("F32 ref (full 248K head)");

    // 1. Quantization format sweep (full head) + shortlist sweep (16K, 32K, 64K, full)
    let mut conf_rounds = Vec::new();
    for (qname, fmt) in [
        ("Q8_G32", MtpQuantFormat::Q8G32),
        ("Q4_G32", MtpQuantFormat::Q4G32),
        ("Q4_G32_MSE", MtpQuantFormat::Q4G32Mse),
    ] {
        let t_load = Instant::now();
        let head_src = Qwen35HeadSource::TargetWeights {
            weights: ws.clone(),
            lm_head_name: "token_embd.weight".to_string(),
        };
        let mut fast = FastQwen35MtpDrafter::load_standalone(
            mtp_dir,
            head_src,
            fmt,
            trace.vocab_size,
            768,
            threads,
        )?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
        println!(
            "  [{qname}] load={load_ms:.1} ms, quant_weights={:.2} MiB, kv_f16={:.2} MiB",
            fast.quantized_weight_bytes() as f64 / (1024.0 * 1024.0),
            fast.kv_bytes() as f64 / (1024.0 * 1024.0),
        );

        let shortlists: &[(&str, usize)] = if matches!(fmt, MtpQuantFormat::Q4G32Mse) {
            &[("32K+hist", 32_768), ("16K+hist", 16_384)]
        } else {
            &[
                ("full", trace.vocab_size),
                ("64K+hist", 65_536),
                ("32K+hist", 32_768),
                ("16K+hist", 16_384),
            ]
        };
        for &(sname, n) in shortlists {
            fast.set_shortlist_n(n);
            let want_conf = matches!(fmt, MtpQuantFormat::Q4G32) && n == 32_768;
            let (sc, rds) =
                score_qwen35_fast_on_trace(&mut fast, &trace, &std6, usize::MAX, 6, want_conf)?;
            let tag = format!("{qname} {sname}");
            sc.print_summary(&tag);
            if want_conf {
                conf_rounds = rds;
            }
        }

        // Prompt-window ablation on Q4_G32 (32K+hist): 0 / 64 / 128 / 256 / all
        if matches!(fmt, MtpQuantFormat::Q4G32) {
            fast.set_shortlist_n(32_768);
            println!("\n  [Prompt window ablation on {label} Q4_G32 32K+hist, 6 standard prompts]:");
            for (wname, w) in [
                ("win=0", 0usize),
                ("win=64", 64),
                ("win=128", 128),
                ("win=256", 256),
                ("win=all", usize::MAX),
            ] {
                let (sc, _) = score_qwen35_fast_on_trace(&mut fast, &trace, &std6, w, 6, false)?;
                sc.print_summary(wname);
            }
            if !long_idx.is_empty() {
                let lp_len = trace.prompts[6].prompt_ids.len();
                println!(
                    "\n  [Prompt window ablation on {label} Q4_G32 32K+hist, long prompt ({lp_len} toks)]:"
                );
                for (wname, w) in [
                    ("long win=0", 0usize),
                    ("long win=64", 64),
                    ("long win=128", 128),
                    ("long win=256", 256),
                    ("long win=all", usize::MAX),
                ] {
                    let (sc, _) =
                        score_qwen35_fast_on_trace(&mut fast, &trace, &long_idx, w, 6, false)?;
                    sc.print_summary(wname);
                }
            }
        }
    }

    report_confidence(&format!("{label} Q4_G32 32K+hist"), &conf_rounds, 3);
    report_confidence(&format!("{label} Q4_G32 32K+hist"), &conf_rounds, 6);
    Ok(())
}

// ============================================================================
// Standalone Phone-Ready Benchmark Mode (ZERO target model dependency!)
// ============================================================================

#[derive(Default, Clone, Copy)]
struct ProcMemKb {
    vm_rss: u64,
    vm_hwm: u64,
    rss_anon: u64,
    rss_file: u64,
}

fn read_proc_mem_kb() -> ProcMemKb {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return ProcMemKb::default();
    };
    let mut m = ProcMemKb::default();
    for line in s.lines() {
        let parse_kb = |rest: &str| {
            rest.split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
        };
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            m.vm_rss = parse_kb(rest);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            m.vm_hwm = parse_kb(rest);
        } else if let Some(rest) = line.strip_prefix("RssAnon:") {
            m.rss_anon = parse_kb(rest);
        } else if let Some(rest) = line.strip_prefix("RssFile:") {
            m.rss_file = parse_kb(rest);
        }
    }
    m
}

fn run_bench(
    trace_path: &Path,
    mtp_dir: &Path,
    fmt: MtpQuantFormat,
    shortlist_n: usize,
    threads: usize,
    k: usize,
    n_rounds: usize,
) -> Result<(), String> {
    let trace = SavedTrace::load(trace_path)?;
    let mem_before = read_proc_mem_kb();
    let t_load = Instant::now();

    if trace.arch == 0 {
        let embed_src = Gemma4EmbedSource::Table {
            hidden_size: trace.hidden_size,
            entries: trace.embeds.clone(),
            fallback: vec![0.0f32; trace.hidden_size],
        };
        let mut drafter =
            FastGemma4MtpDrafter::load_standalone(mtp_dir, embed_src, fmt, 512, threads)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

        let p = &trace.prompts[0];
        let plen = p.prompt_ids.len();
        let sl_stride = trace.n_kv_heads * trace.head_dim;
        let fl_stride = trace.n_kv_heads * trace.global_head_dim;
        drafter.push_kv_range(
            0,
            plen,
            &p.sl_k[..plen * sl_stride],
            &p.sl_v[..plen * sl_stride],
            &p.fl_k[..plen * fl_stride],
            &p.fl_v[..plen * fl_stride],
        )?;

        let mut out_toks = Vec::with_capacity(k);
        let mut out_conf = Vec::with_capacity(k);
        // Warmup 5 rounds
        for i in 0..5 {
            let idx = i % p.gen_ids.len();
            let h = &p.hiddens[idx * trace.hidden_size..(idx + 1) * trace.hidden_size];
            drafter.draft(p.gen_ids[idx], h, k, &mut out_toks, &mut out_conf)?;
        }

        let mut round_ms = Vec::with_capacity(n_rounds);
        let t_all = Instant::now();
        for i in 0..n_rounds {
            let idx = i % p.gen_ids.len();
            let h = &p.hiddens[idx * trace.hidden_size..(idx + 1) * trace.hidden_size];
            let tr = Instant::now();
            drafter.draft(p.gen_ids[idx], h, k, &mut out_toks, &mut out_conf)?;
            round_ms.push(tr.elapsed().as_secs_f64() * 1e3 / (k as f64));
        }
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        let mean_ms_tok = total_ms / ((n_rounds * k) as f64);
        round_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = round_ms[round_ms.len() / 2];
        let p95 = round_ms[(round_ms.len() * 95) / 100];
        let mem_after = read_proc_mem_kb();
        println!(
            "BENCH Gemma4 ({}, fmt={:?}, threads={threads}, kv_len={plen}, K={k}, toks={}):",
            mtp_dir.display(),
            fmt,
            n_rounds * k
        );
        println!(
            "  load={load_ms:.1} ms | quant_weights={:.2} MiB | kv_f16={:.2} MiB",
            drafter.quantized_weight_bytes() as f64 / (1024.0 * 1024.0),
            drafter.kv_mirror_bytes() as f64 / (1024.0 * 1024.0),
        );
        println!(
            "  ms/draft_tok: mean={mean_ms_tok:.3} ms  p50={p50:.3} ms  p95={p95:.3} ms"
        );
        println!(
            "  RAM: RssAnon {:.2}->{:.2} MiB (delta={:+.2} MiB), RssFile(mmap) {:.2}->{:.2} MiB, VmRSS={:.2} MiB, Peak VmHWM={:.2} MiB",
            mem_before.rss_anon as f64 / 1024.0,
            mem_after.rss_anon as f64 / 1024.0,
            (mem_after.rss_anon as f64 - mem_before.rss_anon as f64) / 1024.0,
            mem_before.rss_file as f64 / 1024.0,
            mem_after.rss_file as f64 / 1024.0,
            mem_after.vm_rss as f64 / 1024.0,
            mem_after.vm_hwm as f64 / 1024.0,
        );
    } else {
        // Standalone Qwen3.5 benchmark: construct an exact-shape Q4_G32 shortlist head [shortlist_n, H]
        // (zero target model file needed!) to measure real MTP layer + N-row head bandwidth & latency.
        let cfg = Qwen35MtpConfig::from_file(mtp_dir.join("config.json"))?;
        let h = cfg.hidden_size;
        let eff_n = shortlist_n.min(cfg.vocab_size);
        let synth_row: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.031).sin() * 0.1).collect();
        let one_row_q4 = quantize_matrix_q4_g32(&synth_row, 1, h);
        // Tile synthetic Q4_G32 rows into a realistic SoA buffer of exact size [eff_n, h]
        let sc_off = aegon_core::quant::q4_g32_scales_offset(eff_n, h);
        let total_head_bytes = aegon_core::quant::q4_g32_total_bytes(eff_n, h);
        let mut head_bytes = vec![0u8; total_head_bytes];
        let q_stride = h / 2;
        let s_stride = (h / 32) * 2;
        let one_sc_off = aegon_core::quant::q4_g32_scales_offset(1, h);
        for r in 0..eff_n {
            head_bytes[r * q_stride..(r + 1) * q_stride].copy_from_slice(&one_row_q4[..q_stride]);
            head_bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride]
                .copy_from_slice(&one_row_q4[one_sc_off..one_sc_off + s_stride]);
        }
        let head_mat = QuantMatrix {
            fmt: MtpQuantFormat::Q4G32,
            rows: eff_n,
            cols: h,
            bytes: head_bytes,
        };
        let head_bytes_len = head_mat.byte_len();
        let mem_pre_drafter = read_proc_mem_kb();
        let t_drafter = Instant::now();
        let head_src = Qwen35HeadSource::Standalone {
            hidden_size: h,
            entries: trace.embeds.clone(),
            fallback: vec![0.0f32; h],
            head_mat,
        };
        let mut drafter =
            FastQwen35MtpDrafter::load_standalone(mtp_dir, head_src, fmt, eff_n, 512, threads)?;
        let load_ms = t_drafter.elapsed().as_secs_f64() * 1e3;

        let p = &trace.prompts[0];
        let plen = p.prompt_ids.len();
        drafter.prefill_prompt(&p.prompt_ids, &p.hiddens[..plen * h], 128)?;
        let base_kv = drafter.kv_len();

        let mut out_toks = Vec::with_capacity(k);
        let mut out_conf = Vec::with_capacity(k);
        for i in 0..3 {
            drafter.rollback(base_kv);
            let idx = i % p.gen_ids.len();
            let hid = &p.hiddens[(plen - 1 + idx) * h..(plen + idx) * h];
            drafter.draft(p.gen_ids[idx], hid, k, &mut out_toks, &mut out_conf)?;
        }

        let mut round_ms = Vec::with_capacity(n_rounds);
        let t_all = Instant::now();
        for i in 0..n_rounds {
            drafter.rollback(base_kv);
            let idx = i % p.gen_ids.len();
            let hid = &p.hiddens[(plen - 1 + idx) * h..(plen + idx) * h];
            let tr = Instant::now();
            drafter.draft(p.gen_ids[idx], hid, k, &mut out_toks, &mut out_conf)?;
            round_ms.push(tr.elapsed().as_secs_f64() * 1e3 / (k as f64));
        }
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        let mean_ms_tok = total_ms / ((n_rounds * k) as f64);
        round_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = round_ms[round_ms.len() / 2];
        let p95 = round_ms[(round_ms.len() * 95) / 100];
        let mem_after = read_proc_mem_kb();
        println!(
            "BENCH Qwen3.5 ({}, fmt={:?}, shortlist={eff_n}, threads={threads}, kv_len={base_kv}, K={k}, toks={}):",
            mtp_dir.display(),
            fmt,
            n_rounds * k
        );
        println!(
            "  drafter_load={load_ms:.1} ms (total_setup={:.1} ms) | quant_weights={:.2} MiB | synth_head_q4={:.2} MiB | kv_f16={:.2} MiB",
            t_load.elapsed().as_secs_f64() * 1e3,
            drafter.quantized_weight_bytes() as f64 / (1024.0 * 1024.0),
            head_bytes_len as f64 / (1024.0 * 1024.0),
            drafter.kv_bytes() as f64 / (1024.0 * 1024.0),
        );
        println!(
            "  ms/draft_tok: mean={mean_ms_tok:.3} ms  p50={p50:.3} ms  p95={p95:.3} ms"
        );
        println!(
            "  RAM: RssAnon {:.2}->{:.2} MiB (drafter_delta={:+.2} MiB), RssFile(mmap) {:.2}->{:.2} MiB, VmRSS={:.2} MiB, Peak VmHWM={:.2} MiB",
            mem_pre_drafter.rss_anon as f64 / 1024.0,
            mem_after.rss_anon as f64 / 1024.0,
            (mem_after.rss_anon as f64 - mem_pre_drafter.rss_anon as f64) / 1024.0,
            mem_pre_drafter.rss_file as f64 / 1024.0,
            mem_after.rss_file as f64 / 1024.0,
            mem_after.vm_rss as f64 / 1024.0,
            mem_after.vm_hwm as f64 / 1024.0,
        );
    }
    Ok(())
}

// ============================================================================
// Oracle & Legacy Full-Target Acceptance Modes (preserved from w3-mtp)
// ============================================================================

fn verify_gemma4_oracle(oracle_dir: &Path, name: &str) -> Result<(), String> {
    let fixture_path = oracle_dir.join(format!("oracle_{name}.bin"));
    let bytes = std::fs::read(&fixture_path)
        .map_err(|e| format!("read {}: {e}", fixture_path.display()))?;
    let mut r = BinReader::new(&bytes);

    let bh = r.read_u32() as usize;
    let n_kv = r.read_u32() as usize;
    let hd_s = r.read_u32() as usize;
    let hd_f = r.read_u32() as usize;
    let vocab = r.read_u32() as usize;
    let kv_len = r.read_u32() as usize;
    let pos_id = r.read_u32() as usize;
    let n_steps = r.read_u32() as usize;

    let sl_k = r.read_f32_vec(kv_len * n_kv * hd_s);
    let sl_v = r.read_f32_vec(kv_len * n_kv * hd_s);
    let fl_k = r.read_f32_vec(kv_len * n_kv * hd_f);
    let fl_v = r.read_f32_vec(kv_len * n_kv * hd_f);
    let h0 = r.read_f32_vec(bh);
    let mut embeds = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        embeds.push(r.read_f32_vec(bh));
    }
    let mut ref_h = Vec::with_capacity(n_steps);
    let mut ref_logits = Vec::with_capacity(n_steps);
    let mut ref_argmax = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        ref_h.push(r.read_f32_vec(bh));
        ref_logits.push(r.read_f32_vec(vocab));
        ref_argmax.push(r.read_u32());
    }

    let mut drafter = Gemma4MtpDrafter::load_dir(Path::new(MTP_BASE).join(name))?;
    let sl_kv = KvCacheView {
        is_sliding: false,
        capacity: kv_len,
        kv_len,
        n_kv_heads: n_kv,
        head_dim: hd_s,
        k: &sl_k,
        v: &sl_v,
    };
    let fl_kv = KvCacheView {
        is_sliding: false,
        capacity: kv_len,
        kv_len,
        n_kv_heads: n_kv,
        head_dim: hd_f,
        k: &fl_k,
        v: &fl_v,
    };

    let mut cur_h = h0;
    let mut nxt_h = vec![0.0f32; bh];
    let mut logits = vec![0.0f32; vocab];
    let mut worst_h = 0.0f32;
    let mut worst_l = 0.0f32;

    for s in 0..n_steps {
        let tok = drafter.step_raw(
            &embeds[s],
            &cur_h,
            pos_id,
            &sl_kv,
            &fl_kv,
            &mut nxt_h,
            Some(&mut logits),
        )?;
        let eh = max_abs_err(&nxt_h, &ref_h[s]);
        let el = max_abs_err(&logits, &ref_logits[s]);
        worst_h = worst_h.max(eh);
        worst_l = worst_l.max(el);
        println!(
            "ORACLE {name} step={s}: max_hidden_err={eh:.3e} max_logits_err={el:.3e} argmax={tok} (ref={})",
            ref_argmax[s]
        );
        if tok != ref_argmax[s] {
            return Err(format!(
                "{name} step {s}: argmax mismatch got {tok} != ref {}",
                ref_argmax[s]
            ));
        }
        cur_h.copy_from_slice(&nxt_h);
    }

    let cost = drafter.cost_metrics();
    println!(
        "COST   {name}: disk={} B tensor={} B f32={} B linear_macs/tok={} attn_macs(kv=128)={}",
        cost.disk_bytes,
        cost.tensor_bytes,
        cost.f32_weight_bytes,
        cost.linear_macs_per_token,
        drafter.attention_macs(128, 128)
    );
    if worst_h > 1e-2 || worst_l > 1e-2 {
        return Err(format!(
            "{name}: oracle error too large (hidden={worst_h:.3e}, logits={worst_l:.3e})"
        ));
    }
    Ok(())
}

fn verify_qwen35_oracle(oracle_dir: &Path, name: &str, threads: usize) -> Result<(), String> {
    let fixture_path = oracle_dir.join(format!("oracle_{name}.bin"));
    let bytes = std::fs::read(&fixture_path)
        .map_err(|e| format!("read {}: {e}", fixture_path.display()))?;
    let mut r = BinReader::new(&bytes);

    let h = r.read_u32() as usize;
    let n_steps = r.read_u32() as usize;
    let n_logits = r.read_u32() as usize;

    let lm_head_w = r.read_f32_vec(n_logits * h);
    let mut target_h = Vec::with_capacity(3);
    for _ in 0..3 {
        target_h.push(r.read_f32_vec(h));
    }
    let mut embeds = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        embeds.push(r.read_f32_vec(h));
    }
    let mut ref_h = Vec::with_capacity(n_steps);
    let mut ref_logits = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        ref_h.push(r.read_f32_vec(h));
        ref_logits.push(r.read_f32_vec(n_logits));
    }

    let mut drafter = Qwen35MtpDrafter::load_dir(Path::new(MTP_BASE).join(name), 64, threads)?;
    let mut out_h = vec![0.0f32; h];
    let mut prev_out = vec![0.0f32; h];
    let mut logits = vec![0.0f32; n_logits];
    let mut worst_h = 0.0f32;
    let mut worst_l = 0.0f32;

    for s in 0..n_steps {
        let hid_in = if s < 3 { &target_h[s] } else { &prev_out };
        let rope_pos = s + 1;
        drafter.step_embed(&embeds[s], hid_in, rope_pos, &mut out_h)?;
        f32_gemv(&lm_head_w, n_logits, h, &out_h, &mut logits);
        let eh = max_abs_err(&out_h, &ref_h[s]);
        let el = max_abs_err(&logits, &ref_logits[s]);
        worst_h = worst_h.max(eh);
        worst_l = worst_l.max(el);
        println!(
            "ORACLE {name} step={s}: max_hidden_err={eh:.3e} max_logits_err={el:.3e}"
        );
        prev_out.copy_from_slice(&out_h);
    }

    drafter.rollback(2);
    let mut re_h2 = vec![0.0f32; h];
    let mut re_h3 = vec![0.0f32; h];
    drafter.step_embed(&embeds[2], &target_h[2], 3, &mut re_h2)?;
    drafter.step_embed(&embeds[3], &re_h2, 4, &mut re_h3)?;
    let rb_err = max_abs_err(&re_h3, &ref_h[3]);
    println!("ORACLE {name} rollback_recheck_err={rb_err:.3e}");

    if worst_h > 1e-3 || worst_l > 1e-3 || rb_err > 1e-3 {
        return Err(format!(
            "{name}: oracle error too large (hidden={worst_h:.3e}, logits={worst_l:.3e}, rb={rb_err:.3e})"
        ));
    }
    Ok(())
}

#[derive(Default, Clone)]
struct ScoreAccum {
    n_steps: usize,
    ok1: usize,
    ok2: usize,
    ok3: usize,
}

impl ScoreAccum {
    fn record(&mut self, draft: &[u32], truth: &[u32]) {
        self.n_steps += 1;
        let m1 = !draft.is_empty() && !truth.is_empty() && draft[0] == truth[0];
        let m2 = m1 && draft.len() >= 2 && truth.len() >= 2 && draft[1] == truth[1];
        let m3 = m2 && draft.len() >= 3 && truth.len() >= 3 && draft[2] == truth[2];
        if m1 {
            self.ok1 += 1;
        }
        if m2 {
            self.ok2 += 1;
        }
        if m3 {
            self.ok3 += 1;
        }
    }

    fn add_assign(&mut self, other: &ScoreAccum) {
        self.n_steps += other.n_steps;
        self.ok1 += other.ok1;
        self.ok2 += other.ok2;
        self.ok3 += other.ok3;
    }

    fn p1(&self) -> f64 {
        if self.n_steps == 0 { 0.0 } else { self.ok1 as f64 / self.n_steps as f64 }
    }
    fn p2(&self) -> f64 {
        if self.n_steps == 0 { 0.0 } else { self.ok2 as f64 / self.n_steps as f64 }
    }
    fn p3(&self) -> f64 {
        if self.n_steps == 0 { 0.0 } else { self.ok3 as f64 / self.n_steps as f64 }
    }
    fn print_row(&self, label: &str) {
        println!(
            "  {:<14} n={:<3} | P(d1)={:5.1}%  P(d1..2)={:5.1}%  P(d1..3)={:5.1}% | mean_acc K=1:{:.3}  K=2:{:.3}  K=3:{:.3}",
            label,
            self.n_steps,
            self.p1() * 100.0,
            self.p2() * 100.0,
            self.p3() * 100.0,
            self.p1(),
            self.p1() + self.p2(),
            self.p1() + self.p2() + self.p3(),
        );
    }
}

fn measure_gemma4(
    label: &str,
    target_path: &str,
    mtp_dir: &str,
    threads: usize,
    max_gen_tokens: usize,
    k: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    println!("\n============================================================");
    println!("MODEL: {label}");
    let ws = WeightSource::open(Path::new(target_path))?;
    let model = Arc::new(Gemma4CpuModel::load(ws)?);
    let mut drafter = Gemma4MtpDrafter::load_dir(Path::new(mtp_dir))?;
    let mut session = Gemma4CpuSession::new(Arc::clone(&model), 512, threads);
    let mut overall = ScoreAccum::default();

    for (pname, raw_prompt) in PROMPTS {
        session.reset();
        let formatted = format!("<|turn>user\n{raw_prompt}<turn|>\n<|turn>model\n");
        let prompt_ids = model.tokenizer.encode(&formatted, true);
        for &tid in &prompt_ids[..prompt_ids.len() - 1] {
            session.forward_token(tid, false)?;
        }
        session.forward_token(*prompt_ids.last().unwrap(), true)?;

        let mut gen_tokens = Vec::with_capacity(max_gen_tokens);
        let mut drafts = Vec::with_capacity(max_gen_tokens);
        let mut next_tok = argmax(&session.logits);
        for _ in 0..max_gen_tokens {
            gen_tokens.push(next_tok);
            if model.cfg.eos_token_ids.contains(&next_tok) {
                break;
            }
            let pos_id = session.pos;
            let (sl_kv, fl_kv) = session.shared_kv_views()?;
            let last_h = session.last_hidden().to_vec();
            let mut d_vec = Vec::with_capacity(k);
            drafter.draft(
                next_tok,
                &last_h,
                pos_id,
                &sl_kv,
                &fl_kv,
                k,
                |tok, out| model.embed_token_scaled(tok, out),
                &mut d_vec,
            )?;
            drafts.push(d_vec);
            if gen_tokens.len() >= max_gen_tokens {
                break;
            }
            session.forward_token(next_tok, true)?;
            next_tok = argmax(&session.logits);
        }

        let mut acc = ScoreAccum::default();
        let n_score = gen_tokens.len().saturating_sub(k).min(drafts.len());
        for i in 0..n_score {
            acc.record(&drafts[i], &gen_tokens[i + 1..i + 1 + k]);
        }
        overall.add_assign(&acc);
        acc.print_row(pname);
    }
    overall.print_row("OVERALL");
    println!("Elapsed: {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn measure_qwen35(
    label: &str,
    target_path: &str,
    mtp_dir: &str,
    threads: usize,
    max_gen_tokens: usize,
    k: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    println!("\n============================================================");
    println!("MODEL: {label}");
    let ws = WeightSource::open(Path::new(target_path))?;
    let model = Arc::new(Qwen35CpuModel::load(ws)?);
    let mut drafter = Qwen35MtpDrafter::load_dir(Path::new(mtp_dir), 512, threads)?;
    let mut session = Qwen35CpuSession::new(Arc::clone(&model), 512, threads);
    let hs = model.cfg.hidden_size;
    let mut mtp_logits = vec![0.0f32; model.cfg.vocab_size];
    let mut overall = ScoreAccum::default();

    for (pname, raw_prompt) in PROMPTS {
        session.reset();
        let formatted = format!(
            "<|im_start|>user\n{raw_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        );
        let prompt_ids = model.tokenizer.encode(&formatted, true);
        let mut all_tokens = Vec::with_capacity(prompt_ids.len() + max_gen_tokens);
        let mut all_hiddens = Vec::with_capacity(prompt_ids.len() + max_gen_tokens);

        for (idx, &tid) in prompt_ids.iter().enumerate() {
            let is_last = idx + 1 == prompt_ids.len();
            session.forward_token(tid, is_last)?;
            let mut h_copy = vec![0.0f32; hs];
            if is_last {
                h_copy.copy_from_slice(session.last_hidden());
            } else {
                session.copy_last_hidden(&mut h_copy);
            }
            all_tokens.push(tid);
            all_hiddens.push(h_copy);
        }

        let prompt_len = prompt_ids.len();
        let mut gen_tokens = Vec::with_capacity(max_gen_tokens);
        let mut next_tok = argmax(&session.logits);
        for _ in 0..max_gen_tokens {
            gen_tokens.push(next_tok);
            all_tokens.push(next_tok);
            if model.cfg.eos_token_ids.contains(&next_tok) || gen_tokens.len() >= max_gen_tokens {
                break;
            }
            session.forward_token(next_tok, true)?;
            all_hiddens.push(session.last_hidden().to_vec());
            next_tok = argmax(&session.logits);
        }

        drafter.reset();
        for p in 0..prompt_len.saturating_sub(1) {
            drafter.prefill_step(all_tokens[p + 1], &all_hiddens[p], |tok, out| {
                model.embed_token(tok, out)
            })?;
        }

        let mut acc = ScoreAccum::default();
        let n_score = gen_tokens.len().saturating_sub(k);
        let mut draft_toks = Vec::with_capacity(k);
        for i in 0..n_score {
            let prev_h = &all_hiddens[prompt_len - 1 + i];
            let committed = drafter.kv_len() + 1;
            drafter.draft(
                gen_tokens[i],
                prev_h,
                k,
                |tok, out| model.embed_token(tok, out),
                |hid| {
                    session.compute_lm_head(hid, &mut mtp_logits)?;
                    Ok(argmax(&mtp_logits))
                },
                &mut draft_toks,
            )?;
            acc.record(&draft_toks, &gen_tokens[i + 1..i + 1 + k]);
            drafter.rollback(committed);
        }
        overall.add_assign(&acc);
        acc.print_row(pname);
    }
    overall.print_row("OVERALL");
    println!("Elapsed: {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn parse_quant(s: &str) -> Result<MtpQuantFormat, String> {
    match s {
        "q4" | "q4_g32" => Ok(MtpQuantFormat::Q4G32),
        "q4mse" | "q4_g32_mse" => Ok(MtpQuantFormat::Q4G32Mse),
        "q8" | "q8_g32" => Ok(MtpQuantFormat::Q8G32),
        other => Err(format!("unknown --quant '{other}' (expected q4|q4mse|q8)")),
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut oracle_dir: Option<String> = None;
    let mut dump_trace = false;
    let mut ablate = false;
    let mut bench = false;
    let mut trace_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut mtp_dir: Option<String> = None;
    let mut model_sel = "all".to_string();
    let mut quant_str = "q4".to_string();
    let mut shortlist_n = 32_768usize;
    let mut threads = 4usize;
    let mut max_tokens = 64usize;
    let mut k = 3usize;
    let mut bench_rounds = 40usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--oracle" => {
                i += 1;
                oracle_dir = Some(args.get(i).ok_or("--oracle requires a dir")?.clone());
            }
            "--dump-trace" => dump_trace = true,
            "--ablate" => ablate = true,
            "--bench" => bench = true,
            "--trace" => {
                i += 1;
                trace_path = Some(args.get(i).ok_or("--trace requires a path")?.clone());
            }
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("--out requires a path")?.clone());
            }
            "--mtp" => {
                i += 1;
                mtp_dir = Some(args.get(i).ok_or("--mtp requires a dir")?.clone());
            }
            "--model" => {
                i += 1;
                model_sel = args.get(i).ok_or("--model requires a value")?.clone();
            }
            "--quant" => {
                i += 1;
                quant_str = args.get(i).ok_or("--quant requires q4|q4mse|q8")?.clone();
            }
            "--shortlist" => {
                i += 1;
                shortlist_n = args
                    .get(i)
                    .ok_or("--shortlist requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --shortlist")?;
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .ok_or("--tokens requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --tokens")?;
            }
            "--k" => {
                i += 1;
                k = args
                    .get(i)
                    .ok_or("--k requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --k")?;
            }
            "--rounds" => {
                i += 1;
                bench_rounds = args
                    .get(i)
                    .ok_or("--rounds requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --rounds")?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if let Some(dir) = oracle_dir {
        let p = Path::new(&dir);
        verify_gemma4_oracle(p, "gemma-4-E2B-it-assistant")?;
        verify_gemma4_oracle(p, "gemma-4-E4B-it-assistant")?;
        verify_qwen35_oracle(p, "Qwen3.5-2B-mtp", threads)?;
        verify_qwen35_oracle(p, "Qwen3.5-4B-mtp", threads)?;
        println!("ORACLE VERIFICATION PASSED FOR ALL 4 DRAFTERS.");
        return Ok(());
    }

    if bench {
        let tp = trace_path.ok_or("--bench requires --trace <trace.bin>")?;
        let md = mtp_dir.ok_or("--bench requires --mtp <drafter_dir>")?;
        let fmt = parse_quant(&quant_str)?;
        return run_bench(
            Path::new(&tp),
            Path::new(&md),
            fmt,
            shortlist_n,
            threads,
            k,
            bench_rounds,
        );
    }

    if dump_trace {
        let op = out_path.ok_or("--dump-trace requires --out <trace.bin>")?;
        let out = Path::new(&op);
        return match model_sel.as_str() {
            "gemma4-e2b" => dump_gemma4_trace("gemma-4-E2B-it", GEMMA4_E2B_TARGET, out, threads, max_tokens),
            "gemma4-e4b" => dump_gemma4_trace(
                "gemma-4-E4B-it",
                &format!("{GGUF_BASE}/gemma-4-E4B-it-Q4_K_M.gguf"),
                out,
                threads,
                max_tokens,
            ),
            "qwen35-2b" => dump_qwen35_trace(
                "Qwen3.5-2B",
                &format!("{GGUF_BASE}/Qwen3.5-2B-Q4_K_M.gguf"),
                out,
                threads,
                max_tokens,
            ),
            "qwen35-4b" => dump_qwen35_trace(
                "Qwen3.5-4B",
                &format!("{GGUF_BASE}/Qwen3.5-4B-Q4_K_M.gguf"),
                out,
                threads,
                max_tokens,
            ),
            other => Err(format!("unknown --model '{other}'")),
        };
    }

    if ablate {
        let tp = trace_path.ok_or("--ablate requires --trace <trace.bin>")?;
        let t = Path::new(&tp);
        return match model_sel.as_str() {
            "gemma4-e2b" => ablate_gemma4(
                "gemma-4-E2B-it",
                GEMMA4_E2B_TARGET,
                &format!("{MTP_BASE}/gemma-4-E2B-it-assistant"),
                t,
                threads,
            ),
            "gemma4-e4b" => ablate_gemma4(
                "gemma-4-E4B-it",
                &format!("{GGUF_BASE}/gemma-4-E4B-it-Q4_K_M.gguf"),
                &format!("{MTP_BASE}/gemma-4-E4B-it-assistant"),
                t,
                threads,
            ),
            "qwen35-2b" => ablate_qwen35(
                "Qwen3.5-2B",
                &format!("{GGUF_BASE}/Qwen3.5-2B-Q4_K_M.gguf"),
                &format!("{MTP_BASE}/Qwen3.5-2B-mtp"),
                t,
                threads,
            ),
            "qwen35-4b" => ablate_qwen35(
                "Qwen3.5-4B",
                &format!("{GGUF_BASE}/Qwen3.5-4B-Q4_K_M.gguf"),
                &format!("{MTP_BASE}/Qwen3.5-4B-mtp"),
                t,
                threads,
            ),
            other => Err(format!("unknown --model '{other}'")),
        };
    }

    match model_sel.as_str() {
        "gemma4-e2b" => measure_gemma4(
            "gemma-4-E2B-it",
            GEMMA4_E2B_TARGET,
            &format!("{MTP_BASE}/gemma-4-E2B-it-assistant"),
            threads,
            max_tokens,
            k,
        ),
        "gemma4-e4b" => measure_gemma4(
            "gemma-4-E4B-it",
            &format!("{GGUF_BASE}/gemma-4-E4B-it-Q4_K_M.gguf"),
            &format!("{MTP_BASE}/gemma-4-E4B-it-assistant"),
            threads,
            max_tokens,
            k,
        ),
        "qwen35-2b" => measure_qwen35(
            "Qwen3.5-2B",
            &format!("{GGUF_BASE}/Qwen3.5-2B-Q4_K_M.gguf"),
            &format!("{MTP_BASE}/Qwen3.5-2B-mtp"),
            threads,
            max_tokens,
            k,
        ),
        "qwen35-4b" => measure_qwen35(
            "Qwen3.5-4B",
            &format!("{GGUF_BASE}/Qwen3.5-4B-Q4_K_M.gguf"),
            &format!("{MTP_BASE}/Qwen3.5-4B-mtp"),
            threads,
            max_tokens,
            k,
        ),
        other => Err(format!("unknown --model '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fast-vs-reference acceptance parity test across all 6 prompts for all 4 models.
    /// Verifies that the recommended quantized drafters stay within 2.0 percentage points
    /// overall (`P(d1)` and overall `K=3` acceptance rate `mean_k(3)/3`) of the f32 reference.
    #[test]
    fn fast_vs_reference_within_2pp_all_4_models() {
        let trace_dir = Path::new("/tmp/claude-1000/w3-mtp");
        let threads = 8usize;
        let k_eval = 3usize;
        let max_drop_pp = 2.0f64;

        let gemma_cases = [
            (
                "gemma-4-E2B-it",
                GEMMA4_E2B_TARGET.to_string(),
                format!("{MTP_BASE}/gemma-4-E2B-it-assistant"),
                trace_dir.join("trace_gemma4_e2b.bin"),
            ),
            (
                "gemma-4-E4B-it",
                format!("{GGUF_BASE}/gemma-4-E4B-it-Q4_K_M.gguf"),
                format!("{MTP_BASE}/gemma-4-E4B-it-assistant"),
                trace_dir.join("trace_gemma4_e4b.bin"),
            ),
        ];

        for (label, target_path, mtp_dir, trace_path) in &gemma_cases {
            if !trace_path.exists() || !Path::new(target_path).exists() || !Path::new(mtp_dir).exists()
            {
                eprintln!("[skip] {label}: trace/model not present on this host");
                continue;
            }
            let trace = SavedTrace::load(trace_path).expect("load gemma4 trace");
            let ws = WeightSource::open(Path::new(target_path)).expect("open gemma4 target");
            let ref_sc = score_gemma4_ref_on_trace(&trace, Path::new(mtp_dir), &ws, k_eval)
                .expect("score gemma4 ref");
            let (fast_sc, _, _, _) = score_gemma4_fast_on_trace(
                &trace,
                Path::new(mtp_dir),
                ws,
                FastGemma4MtpDrafter::RECOMMENDED_QUANT,
                threads,
                k_eval,
                false,
            )
            .expect("score gemma4 fast");

            let p1_delta_pp = (fast_sc.p(0) - ref_sc.p(0)) * 100.0;
            let k3_ref_pct = ref_sc.mean_k(3) / 3.0 * 100.0;
            let k3_fast_pct = fast_sc.mean_k(3) / 3.0 * 100.0;
            let k3_delta_pp = k3_fast_pct - k3_ref_pct;
            eprintln!(
                "[fast-vs-ref] {label}: P1 ref={:.2}% fast={:.2}% ({:+.2}pp) | K=3 overall ref={:.2}% fast={:.2}% ({:+.2}pp)",
                ref_sc.p(0) * 100.0,
                fast_sc.p(0) * 100.0,
                p1_delta_pp,
                k3_ref_pct,
                k3_fast_pct,
                k3_delta_pp,
            );
            assert!(
                p1_delta_pp >= -max_drop_pp,
                "{label} P(d1) drop {p1_delta_pp:+.2}pp exceeds -{max_drop_pp}pp"
            );
            assert!(
                k3_delta_pp >= -max_drop_pp,
                "{label} K=3 overall drop {k3_delta_pp:+.2}pp exceeds -{max_drop_pp}pp"
            );
        }

        let qwen_cases = [
            (
                "Qwen3.5-2B",
                format!("{GGUF_BASE}/Qwen3.5-2B-Q4_K_M.gguf"),
                format!("{MTP_BASE}/Qwen3.5-2B-mtp"),
                trace_dir.join("trace_qwen35_2b.bin"),
            ),
            (
                "Qwen3.5-4B",
                format!("{GGUF_BASE}/Qwen3.5-4B-Q4_K_M.gguf"),
                format!("{MTP_BASE}/Qwen3.5-4B-mtp"),
                trace_dir.join("trace_qwen35_4b.bin"),
            ),
        ];
        let std6 = [0usize, 1, 2, 3, 4, 5];

        for (label, target_path, mtp_dir, trace_path) in &qwen_cases {
            if !trace_path.exists() || !Path::new(target_path).exists() || !Path::new(mtp_dir).exists()
            {
                eprintln!("[skip] {label}: trace/model not present on this host");
                continue;
            }
            let trace = SavedTrace::load(trace_path).expect("load qwen35 trace");
            let ws = WeightSource::open(Path::new(target_path)).expect("open qwen35 target");
            let ref_sc = score_qwen35_ref_on_trace(&trace, Path::new(mtp_dir), &ws, threads, k_eval)
                .expect("score qwen35 ref");
            let head_src = Qwen35HeadSource::TargetWeights {
                weights: ws,
                lm_head_name: "token_embd.weight".to_string(),
            };
            let mut fast = FastQwen35MtpDrafter::load_standalone(
                mtp_dir,
                head_src,
                FastQwen35MtpDrafter::RECOMMENDED_QUANT,
                FastQwen35MtpDrafter::RECOMMENDED_SHORTLIST_N,
                768,
                threads,
            )
            .expect("load qwen35 fast");
            let (fast_sc, _) = score_qwen35_fast_on_trace(
                &mut fast,
                &trace,
                &std6,
                FastQwen35MtpDrafter::RECOMMENDED_PROMPT_WINDOW,
                k_eval,
                false,
            )
            .expect("score qwen35 fast");

            let p1_delta_pp = (fast_sc.p(0) - ref_sc.p(0)) * 100.0;
            let k3_ref_pct = ref_sc.mean_k(3) / 3.0 * 100.0;
            let k3_fast_pct = fast_sc.mean_k(3) / 3.0 * 100.0;
            let k3_delta_pp = k3_fast_pct - k3_ref_pct;
            eprintln!(
                "[fast-vs-ref] {label}: P1 ref={:.2}% fast={:.2}% ({:+.2}pp) | K=3 overall ref={:.2}% fast={:.2}% ({:+.2}pp)",
                ref_sc.p(0) * 100.0,
                fast_sc.p(0) * 100.0,
                p1_delta_pp,
                k3_ref_pct,
                k3_fast_pct,
                k3_delta_pp,
            );
            assert!(
                p1_delta_pp >= -max_drop_pp,
                "{label} P(d1) drop {p1_delta_pp:+.2}pp exceeds -{max_drop_pp}pp"
            );
            assert!(
                k3_delta_pp >= -max_drop_pp,
                "{label} K=3 overall drop {k3_delta_pp:+.2}pp exceeds -{max_drop_pp}pp"
            );
        }
    }
}
