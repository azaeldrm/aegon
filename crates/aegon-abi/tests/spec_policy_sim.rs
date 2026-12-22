//! Multi-seed parallel simulator driving the REAL `AdaptiveSpecPolicy` and `NgramDrafter`
//! over recorded LFM3-1.7B + Q4 DSpark traces.
//!
//! Run with:
//!   CARGO_TARGET_DIR=/tmp/aegon-target-lfm3-dflash2-p \
//!     cargo test --locked --release -p aegon-abi --test spec_policy_sim -- --ignored --nocapture

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use aegon_core::json::{JsonValue, parse_json};
use aegon_core::mtp::NgramDrafter;
use aegon_core::spec_policy::{AdaptiveSpecPolicy, DraftCostModel, MAX_DRAFT_K};

const DEFAULT_TRACE_ROOT: &str = "/srv/code/aegon/.local/missions/lfm3-dflash2/traces";

/// S24 Ultra measured target verify medians (ms) for B = 1..=8 (index = K = B - 1).
const S24_TARGET_MS: [f64; 8] = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];

/// Assumed S24 Ultra DSpark draft round latency (ms) for k in 1..=7 given per-extra-token slope.
/// Stage 0 measured 16.3-17.5 ms for k <= 3; for k > 3: 17.0 + slope * (k - 3).
#[inline]
fn s24_draft_ms(k: usize, slope: f64) -> f64 {
    debug_assert!((1..=7).contains(&k));
    if k <= 3 {
        16.5 + 0.25 * (k - 1) as f64
    } else {
        17.0 + slope * (k - 3) as f64
    }
}

#[derive(Clone)]
struct StepData {
    target_next: u32,
    conf: [f32; 7],
    match_len: usize,
}

#[derive(Clone)]
struct TurnData {
    prompt_tokens: Vec<u32>,
    first_token: u32,
    steps: Vec<StepData>,
}

#[derive(Clone)]
struct TraceData {
    name: String,
    category: String,
    eos_ids: Vec<u32>,
    turns: Vec<TurnData>,
}

fn load_trace(path: &Path) -> TraceData {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let root = parse_json(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    let get_str = |v: &JsonValue, k: &str| v.get(k).and_then(|x| x.as_str()).unwrap().to_string();
    let name = get_str(&root, "name");
    let category = get_str(&root, "category");
    let eos_ids: Vec<u32> = root
        .get("eos_ids")
        .and_then(|x| x.as_arr())
        .unwrap()
        .iter()
        .map(|v| v.as_usize().unwrap() as u32)
        .collect();
    let turns = root
        .get("turns")
        .and_then(|x| x.as_arr())
        .unwrap()
        .iter()
        .map(|tv| {
            let prompt_tokens: Vec<u32> = tv
                .get("prompt_tokens")
                .and_then(|x| x.as_arr())
                .unwrap()
                .iter()
                .map(|v| v.as_usize().unwrap() as u32)
                .collect();
            let first_token = tv.get("first_token").and_then(|x| x.as_usize()).unwrap() as u32;
            let steps: Vec<StepData> = tv
                .get("steps")
                .and_then(|x| x.as_arr())
                .unwrap()
                .iter()
                .map(|sv| {
                    let target_next = sv.get("t").and_then(|x| x.as_usize()).unwrap() as u32;
                    let match_len = sv.get("m").and_then(|x| x.as_usize()).unwrap();
                    let ca = sv.get("c").and_then(|x| x.as_arr()).unwrap();
                    let mut conf = [0.0f32; 7];
                    for j in 0..7 {
                        conf[j] = ca[j].as_f64().unwrap() as f32;
                    }
                    StepData {
                        target_next,
                        conf,
                        match_len,
                    }
                })
                .collect();
            TurnData {
                prompt_tokens,
                first_token,
                steps,
            }
        })
        .collect();
    TraceData {
        name,
        category,
        eos_ids,
        turns,
    }
}

fn load_split_traces(root: &Path, split: &str) -> Vec<TraceData> {
    let dir = root.join(split);
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();
    paths.iter().map(|p| load_trace(p)).collect()
}

/// Deterministic PRNG (xorshift64*).
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        let v = self.next_u64() >> 11;
        (v as f64) / ((1u64 << 53) as f64)
    }
    /// Approximate standard normal via Box-Muller.
    #[inline]
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[derive(Clone, Copy)]
struct NoiseCfg {
    jitter_std: f64,      // e.g. 0.05 (~5%)
    spike_prob: f64,      // e.g. 0.02 (~1 spike per 50 steps)
    spike_min: f64,       // 2.0
    spike_max: f64,       // 8.0
    thermal_end_mult: f64, // 1.0 (cool) or 2.0 (slow drift to 2x heat)
    /// Per-plain-step overhead (ms) while paused with aux-gather active, and one-time wake ingest cost (ms/row).
    pause_plain_extra_ms: f64,
    pause_wake_ms_per_row: f64,
}

impl NoiseCfg {
    fn sample_mult(&self, rng: &mut Rng, progress: f64) -> f64 {
        let heat = 1.0 + (self.thermal_end_mult - 1.0) * progress.clamp(0.0, 1.0);
        let jitter = (1.0 + self.jitter_std * rng.next_normal()).clamp(0.82, 1.25);
        let spike = if self.spike_prob > 0.0 && rng.next_f64() < self.spike_prob {
            self.spike_min + (self.spike_max - self.spike_min) * rng.next_f64()
        } else {
            1.0
        };
        heat * jitter * spike
    }
}

/// Evaluate exact n-gram verification match against trace steps starting at `idx`.
fn verify_ngram(turn: &TurnData, eos_ids: &[u32], idx: usize, draft: &[u32]) -> (usize, bool) {
    let mut acc = 0usize;
    let mut hit_eos = false;
    for (j, &d) in draft.iter().enumerate() {
        let pos = idx + j;
        if pos >= turn.steps.len() {
            break;
        }
        let pred = turn.steps[pos].target_next;
        if eos_ids.contains(&pred) {
            hit_eos = true;
            break;
        }
        if pred != d {
            break;
        }
        acc += 1;
    }
    if acc == draft.len() && idx + acc < turn.steps.len() {
        let bonus = turn.steps[idx + acc].target_next;
        if eos_ids.contains(&bonus) {
            hit_eos = true;
        }
    }
    (acc, hit_eos)
}

#[derive(Default, Clone, Copy)]
struct RunMetrics {
    tokens: usize,
    total_ms: f64,
    mtp_rounds: usize,
    ngram_rounds: usize,
    plain_steps: usize,
    k_hist: [usize; 8],
    paused_steps: usize,
}

impl RunMetrics {
    fn tok_s(&self) -> f64 {
        if self.total_ms > 0.0 {
            self.tokens as f64 / (self.total_ms * 1e-3)
        } else {
            0.0
        }
    }
}

/// Simulate plain decoding (K=0 always, zero aux tap) with the given noise/drift realization.
fn sim_plain(trace: &TraceData, noise: NoiseCfg, seed: u64) -> RunMetrics {
    let mut rng = Rng::new(seed);
    let total_pos: usize = trace.turns.iter().map(|t| t.steps.len()).sum();
    let mut done_pos = 0usize;
    let mut m = RunMetrics::default();
    for turn in &trace.turns {
        for _ in 0..turn.steps.len() {
            let prog = done_pos as f64 / total_pos.max(1) as f64;
            let mult = noise.sample_mult(&mut rng, prog);
            m.total_ms += S24_TARGET_MS[0] * mult;
            m.tokens += 1;
            m.plain_steps += 1;
            m.k_hist[0] += 1;
            done_pos += 1;
        }
    }
    m
}

/// Simulate fixed-K DSpark (without n-gram) for `k in 1..=7`.
fn sim_fixed_k(trace: &TraceData, k_fixed: usize, slope: f64, noise: NoiseCfg, seed: u64) -> RunMetrics {
    let mut rng = Rng::new(seed);
    let total_pos: usize = trace.turns.iter().map(|t| t.steps.len()).sum();
    let mut done_pos = 0usize;
    let mut m = RunMetrics::default();
    for turn in &trace.turns {
        let n = turn.steps.len();
        let mut idx = 0usize;
        while idx < n {
            let rem = n - idx;
            let k = k_fixed.min(rem);
            let prog = (done_pos + idx) as f64 / total_pos.max(1) as f64;
            let t_mult = noise.sample_mult(&mut rng, prog);
            let d_mult = noise.sample_mult(&mut rng, prog);
            if k == 0 {
                m.total_ms += S24_TARGET_MS[0] * t_mult;
                m.tokens += 1;
                m.plain_steps += 1;
                m.k_hist[0] += 1;
                idx += 1;
            } else {
                let acc = turn.steps[idx].match_len.min(k);
                let emitted = (1 + acc).min(rem);
                m.total_ms += s24_draft_ms(k, slope) * d_mult + S24_TARGET_MS[k] * t_mult;
                m.tokens += emitted;
                m.mtp_rounds += 1;
                m.k_hist[k] += 1;
                idx += emitted;
            }
        }
        done_pos += n;
    }
    m
}

/// Exact DP oracle over noiseless expected timings (scaled by mean drift factor) choosing at
/// each position the optimal action among plain (K=0), DSpark (K=1..=7), or free N-gram match.
fn sim_oracle_tok_s(trace: &TraceData, slope: f64, thermal_end_mult: f64) -> f64 {
    let total_pos: usize = trace.turns.iter().map(|t| t.steps.len()).sum();
    let mut total_ms = 0.0f64;
    let mut total_toks = 0usize;
    let mut done_pos = 0usize;

    let mut ngram_history: Vec<u32> = Vec::new();
    for turn in &trace.turns {
        ngram_history.extend_from_slice(&turn.prompt_tokens);
        ngram_history.push(turn.first_token);
        let n = turn.steps.len();
        // Precompute best n-gram match at each position if history matches.
        let mut ng_acc = vec![(0usize, 0usize); n]; // (k, acc)
        let mut hist = ngram_history.clone();
        for i in 0..n {
            // Find longest suffix match (n=4,3,2) in last 2048 tokens for oracle
            let len = hist.len();
            let search_start = len.saturating_sub(2048);
            'outer: for ng_n in [4usize, 3, 2] {
                if len <= ng_n {
                    continue;
                }
                let needle = &hist[len - ng_n..len];
                let mut p = len - ng_n;
                while p > search_start {
                    p -= 1;
                    if &hist[p..p + ng_n] == needle {
                        let avail = (len - (p + ng_n)).min(7).min(n - i);
                        if avail > 0 {
                            let cand = &hist[p + ng_n..p + ng_n + avail];
                            let (acc, _) = verify_ngram(turn, &trace.eos_ids, i, cand);
                            ng_acc[i] = (avail, acc);
                            break 'outer;
                        }
                    }
                }
            }
            hist.push(turn.steps[i].target_next);
        }

        // DP backward from n -> 0 minimizing total ms
        let mut dp = vec![f64::INFINITY; n + 1];
        dp[n] = 0.0;
        for i in (0..n).rev() {
            let prog = (done_pos + i) as f64 / total_pos.max(1) as f64;
            let heat = 1.0 + (thermal_end_mult - 1.0) * prog;
            // Plain K=0
            let mut best = S24_TARGET_MS[0] * heat + dp[i + 1];
            // DSpark K=1..=7
            let rem = n - i;
            for k in 1..=7.min(rem) {
                let acc = turn.steps[i].match_len.min(k);
                let next_i = (i + 1 + acc).min(n);
                let cost = (s24_draft_ms(k, slope) + S24_TARGET_MS[k]) * heat + dp[next_i];
                if cost < best {
                    best = cost;
                }
            }
            // N-gram (free draft, verify cost S24_TARGET_MS[k])
            let (ng_k, ng_a) = ng_acc[i];
            if ng_k > 0 {
                for k in 1..=ng_k {
                    let acc = ng_a.min(k);
                    let next_i = (i + 1 + acc).min(n);
                    let cost = S24_TARGET_MS[k] * heat + dp[next_i];
                    if cost < best {
                        best = cost;
                    }
                }
            }
            dp[i] = best;
        }
        total_ms += dp[0];
        total_toks += n;
        for st in &turn.steps {
            ngram_history.push(st.target_next);
        }
        done_pos += n;
    }
    total_toks as f64 / (total_ms * 1e-3)
}

/// Drive the CURRENT `AdaptiveSpecPolicy` + `NgramDrafter` exactly as `aegon-abi` does.
fn sim_policy(trace: &TraceData, slope: f64, noise: NoiseCfg, seed: u64) -> RunMetrics {
    let mut rng = Rng::new(seed);
    let mut policy = AdaptiveSpecPolicy::with_max_k_and_cost_model(MAX_DRAFT_K, DraftCostModel::FixedPass);
    let mut ngram = NgramDrafter::new(MAX_DRAFT_K);
    let mut draft_buf = Vec::with_capacity(MAX_DRAFT_K);

    let total_pos: usize = trace.turns.iter().map(|t| t.steps.len()).sum();
    let mut done_pos = 0usize;
    let mut m = RunMetrics::default();
    let mut gathered_rows = 0usize;

    for (ti, turn) in trace.turns.iter().enumerate() {
        if ti > 0 {
            // Turn 2 prefill flushes any gathered aux rows and notifies the policy of a new turn.
            if gathered_rows > 0 {
                let prog = done_pos as f64 / total_pos.max(1) as f64;
                let d_mult = noise.sample_mult(&mut rng, prog);
                m.total_ms += (gathered_rows as f64) * noise.pause_wake_ms_per_row * d_mult;
                gathered_rows = 0;
            }
            policy.on_new_turn();
        }
        ngram.extend_tokens(&turn.prompt_tokens);
        ngram.push_token(turn.first_token);
        let n = turn.steps.len();
        let mut idx = 0usize;

        while idx < n {
            let rem = n - idx;
            let room = MAX_DRAFT_K.min(rem);
            let prog = (done_pos + idx) as f64 / total_pos.max(1) as f64;

            // 1. N-gram check (policy-gated against plain AND active DSpark rate!)
            draft_buf.clear();
            let mut ran_ngram = false;
            if room >= 1 {
                ngram.draft_adaptive(&mut draft_buf);
                let ng_k = policy.select_ngram_k(draft_buf.len().min(room), true);
                if ng_k > 0 {
                    draft_buf.truncate(ng_k);
                    let k = draft_buf.len();
                    let (acc, hit_eos) = verify_ngram(turn, &trace.eos_ids, idx, &draft_buf);
                    let t_mult = noise.sample_mult(&mut rng, prog);
                    let verify_ms = S24_TARGET_MS[k] * t_mult;
                    let emitted = (1 + acc).min(rem);
                    // Stashing pending aux rows to gather buffer costs ~pause_plain_extra_ms once per step
                    m.total_ms += verify_ms + noise.pause_plain_extra_ms;
                    gathered_rows += emitted;
                    m.tokens += emitted;
                    m.ngram_rounds += 1;
                    m.k_hist[k] += 1;
                    ngram.record_verify_outcome(k, acc);
                    policy.record_ngram_verify(k, verify_ms, acc, hit_eos);
                    for j in 0..emitted {
                        ngram.push_token(turn.steps[idx + j].target_next);
                    }
                    idx += emitted;
                    ran_ngram = true;
                }
            }
            if ran_ngram {
                continue;
            }

            // 2. MTP / DSpark path (recoverable pause!)
            if room >= 1 {
                let plan = policy.choose_draft_k(room);
                if plan.k > 0 {
                    let step = &turn.steps[idx];
                    let confs = &step.conf[..plan.k];
                    let vk = policy.select_verify_k(plan, confs);
                    let d_mult = noise.sample_mult(&mut rng, prog);
                    let t_mult = noise.sample_mult(&mut rng, prog);
                    let wake_ms = if gathered_rows > 0 {
                        let w = (gathered_rows as f64) * noise.pause_wake_ms_per_row * d_mult;
                        gathered_rows = 0;
                        w
                    } else {
                        0.0
                    };
                    let pure_draft_ms = s24_draft_ms(plan.k, slope) * d_mult;
                    if vk == 0 {
                        let plain_ms = S24_TARGET_MS[0] * t_mult;
                        m.total_ms += wake_ms + pure_draft_ms + plain_ms;
                        m.tokens += 1;
                        m.plain_steps += 1;
                        m.k_hist[0] += 1;
                        policy.record_draft_then_plain(plan.k, pure_draft_ms, plain_ms);
                        ngram.on_normal_step();
                        ngram.push_token(step.target_next);
                        idx += 1;
                    } else {
                        let acc = step.match_len.min(vk);
                        let emitted = (1 + acc).min(rem);
                        let verify_ms = S24_TARGET_MS[vk] * t_mult;
                        let hit_eos = trace.eos_ids.contains(&turn.steps[idx + emitted - 1].target_next);
                        m.total_ms += wake_ms + pure_draft_ms + verify_ms;
                        m.tokens += emitted;
                        m.mtp_rounds += 1;
                        m.k_hist[vk] += 1;
                        policy.record_mtp_verify(
                            plan.k,
                            pure_draft_ms,
                            vk,
                            verify_ms,
                            acc,
                            &confs[..vk],
                            hit_eos,
                        );
                        for _ in 0..emitted {
                            ngram.on_normal_step();
                        }
                        for j in 0..emitted {
                            ngram.push_token(turn.steps[idx + j].target_next);
                        }
                        idx += emitted;
                    }
                    continue;
                }
            }

            // 3. Plain decode step (with aux-gather copy overhead while DSpark is attached)
            let t_mult = noise.sample_mult(&mut rng, prog);
            let plain_ms = S24_TARGET_MS[0] * t_mult;
            m.total_ms += plain_ms + noise.pause_plain_extra_ms;
            gathered_rows += 1;
            if policy.is_paused() {
                m.paused_steps += 1;
            }
            m.tokens += 1;
            m.plain_steps += 1;
            m.k_hist[0] += 1;
            policy.record_plain(plain_ms);
            ngram.on_normal_step();
            ngram.push_token(turn.steps[idx].target_next);
            idx += 1;
        }
        done_pos += n;
    }
    m
}

struct PromptSummary {
    name: String,
    category: String,
    plain_tps: f64,
    policy_tps: f64,
    best_fixed_k: usize,
    best_fixed_tps: f64,
    oracle_tps: f64,
    worst_seed_ratio: f64,
    mean_mtp_rounds: f64,
    mean_ng_rounds: f64,
    mean_plain_steps: f64,
    mean_paused_steps: f64,
    mean_k_hist: [f64; 8],
}

fn run_suite(
    traces: &[TraceData],
    slope: f64,
    noise: NoiseCfg,
    num_seeds: usize,
) -> Vec<PromptSummary> {
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16);

    let mut out = Vec::with_capacity(traces.len());
    for (ti, tr) in traces.iter().enumerate() {
        let oracle_tps = sim_oracle_tok_s(tr, slope, noise.thermal_end_mult);
        let chunk = (num_seeds + n_threads - 1) / n_threads;

        let partials: Vec<(f64, f64, [f64; 8], f64, f64, f64, f64, f64, [f64; 8])> =
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for th in 0..n_threads {
                    let s0 = th * chunk;
                    let s1 = (s0 + chunk).min(num_seeds);
                    if s0 >= s1 {
                        continue;
                    }
                    handles.push(s.spawn(move || {
                        let mut sum_plain = 0.0;
                        let mut sum_pol = 0.0;
                        let mut sum_fixed = [0.0f64; 8];
                        let mut worst_ratio = f64::INFINITY;
                        let mut sum_mtp = 0.0;
                        let mut sum_ng = 0.0;
                        let mut sum_pln = 0.0;
                        let mut sum_pzd = 0.0;
                        let mut sum_kh = [0.0f64; 8];
                        for sd in s0..s1 {
                            let seed = 10000 + (ti as u64) * 1000 + (sd as u64);
                            let mp = sim_plain(tr, noise, seed);
                            let mpol = sim_policy(tr, slope, noise, seed);
                            let p_tps = mp.tok_s();
                            let pol_tps = mpol.tok_s();
                            sum_plain += p_tps;
                            sum_pol += pol_tps;
                            let ratio = pol_tps / p_tps.max(1e-9);
                            if ratio < worst_ratio {
                                worst_ratio = ratio;
                            }
                            sum_mtp += mpol.mtp_rounds as f64;
                            sum_ng += mpol.ngram_rounds as f64;
                            sum_pln += mpol.plain_steps as f64;
                            sum_pzd += mpol.paused_steps as f64;
                            for k in 0..8 {
                                sum_kh[k] += mpol.k_hist[k] as f64;
                            }
                            sum_fixed[0] += p_tps;
                            for k in 1..=7 {
                                sum_fixed[k] += sim_fixed_k(tr, k, slope, noise, seed).tok_s();
                            }
                        }
                        (sum_plain, sum_pol, sum_fixed, worst_ratio, sum_mtp, sum_ng, sum_pln, sum_pzd, sum_kh)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        let mut sum_plain = 0.0;
        let mut sum_pol = 0.0;
        let mut sum_fixed = [0.0f64; 8];
        let mut worst_ratio = f64::INFINITY;
        let mut sum_mtp = 0.0;
        let mut sum_ng = 0.0;
        let mut sum_pln = 0.0;
        let mut sum_pzd = 0.0;
        let mut sum_kh = [0.0f64; 8];
        for (sp, spol, sf, wr, sm, sng, spl, spz, skh) in partials {
            sum_plain += sp;
            sum_pol += spol;
            for k in 0..8 {
                sum_fixed[k] += sf[k];
                sum_kh[k] += skh[k];
            }
            if wr < worst_ratio {
                worst_ratio = wr;
            }
            sum_mtp += sm;
            sum_ng += sng;
            sum_pln += spl;
            sum_pzd += spz;
        }
        let inv = 1.0 / (num_seeds as f64);
        let mut best_fk = 0usize;
        let mut best_ftps = sum_fixed[0] * inv;
        for k in 1..=7 {
            let t = sum_fixed[k] * inv;
            if t > best_ftps {
                best_ftps = t;
                best_fk = k;
            }
        }
        let mut mean_kh = [0.0f64; 8];
        for k in 0..8 {
            mean_kh[k] = sum_kh[k] * inv;
        }
        out.push(PromptSummary {
            name: tr.name.clone(),
            category: tr.category.clone(),
            plain_tps: sum_plain * inv,
            policy_tps: sum_pol * inv,
            best_fixed_k: best_fk,
            best_fixed_tps: best_ftps,
            oracle_tps,
            worst_seed_ratio: worst_ratio,
            mean_mtp_rounds: sum_mtp * inv,
            mean_ng_rounds: sum_ng * inv,
            mean_plain_steps: sum_pln * inv,
            mean_paused_steps: sum_pzd * inv,
            mean_k_hist: mean_kh,
        });
    }
    out
}

fn print_suite(label: &str, rows: &[PromptSummary]) {
    eprintln!("\n=== {label} ===");
    eprintln!(
        "{:<30} {:<7} {:>6} {:>6} {:>6} {:>9} {:>6} {:>6} | {:>5} {:>4} {:>5} {:>5} | k0..k7",
        "prompt", "cat", "plain", "policy", "ratio", "bestFix", "oracle", "minR", "mtp", "ng", "pln", "pzd"
    );
    let mut sum_ratio_cat: std::collections::BTreeMap<String, (f64, usize)> =
        std::collections::BTreeMap::new();
    let mut min_mean_ratio = f64::INFINITY;
    let mut min_mean_name = String::new();
    for r in rows {
        let ratio = r.policy_tps / r.plain_tps;
        if ratio < min_mean_ratio {
            min_mean_ratio = ratio;
            min_mean_name = r.name.clone();
        }
        let e = sum_ratio_cat.entry(r.category.clone()).or_insert((0.0, 0));
        e.0 += ratio;
        e.1 += 1;
        eprintln!(
            "{:<30} {:<7} {:>6.1} {:>6.1} {:>5.2}x {:>5.1}(K{}) {:>6.1} {:>5.2}x | {:>5.1} {:>4.1} {:>5.1} {:>5.1} | [{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0}]",
            r.name,
            r.category,
            r.plain_tps,
            r.policy_tps,
            ratio,
            r.best_fixed_tps,
            r.best_fixed_k,
            r.oracle_tps,
            r.worst_seed_ratio,
            r.mean_mtp_rounds,
            r.mean_ng_rounds,
            r.mean_plain_steps,
            r.mean_paused_steps,
            r.mean_k_hist[0], r.mean_k_hist[1], r.mean_k_hist[2], r.mean_k_hist[3],
            r.mean_k_hist[4], r.mean_k_hist[5], r.mean_k_hist[6], r.mean_k_hist[7],
        );
    }
    eprint!("  Category mean speedups:");
    for (cat, (s, n)) in &sum_ratio_cat {
        eprint!("  {}={:.2}x", cat, s / (*n as f64));
    }
    eprintln!("  | worst_prompt={} ({:.3}x)", min_mean_name, min_mean_ratio);
}

fn synthetic_unprofitable_trace(name: &str, p_acc: f64, len: usize) -> TraceData {
    let mut rng = Rng::new(777_123);
    let mut steps = Vec::with_capacity(len);
    for i in 0..len {
        let mut m = 0usize;
        for _ in 0..7 {
            if rng.next_f64() < p_acc {
                m += 1;
            } else {
                break;
            }
        }
        steps.push(StepData {
            target_next: (1000 + i) as u32,
            conf: [p_acc as f32; 7],
            match_len: m,
        });
    }
    TraceData {
        name: name.to_string(),
        category: "torture".to_string(),
        eos_ids: vec![0],
        turns: vec![TurnData {
            prompt_tokens: (1..65).collect(),
            first_token: 999,
            steps,
        }],
    }
}

#[test]
#[ignore]
fn run_policy_simulator() {
    let t0 = Instant::now();
    let root = std::env::var("AEGON_TRACE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_TRACE_ROOT));
    let tune = load_split_traces(&root, "tune");
    let heldout = load_split_traces(&root, "heldout");
    let num_seeds: usize = std::env::var("AEGON_SIM_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let only_tune = std::env::var("AEGON_SIM_TUNE_ONLY").ok().as_deref() == Some("1");

    let noise_cool = NoiseCfg {
        jitter_std: 0.05,
        spike_prob: 0.02,
        spike_min: 2.0,
        spike_max: 8.0,
        thermal_end_mult: 1.0,
        // Model realistic S24 Ultra pause aux-gather copy (~0.15 ms/plain step) + wake-up ingest (~0.15 ms/row)
        pause_plain_extra_ms: 0.15,
        pause_wake_ms_per_row: 0.15,
    };
    let noise_heat = NoiseCfg {
        thermal_end_mult: 2.0,
        ..noise_cool
    };

    for slope in [0.5, 1.0, 2.0] {
        let r_tune = run_suite(&tune, slope, noise_cool, num_seeds);
        print_suite(&format!("TUNE (slope={slope:.1} ms/tok, cool+jitter+spikes, {num_seeds} seeds)"), &r_tune);
        if !only_tune {
            let r_ho = run_suite(&heldout, slope, noise_cool, num_seeds);
            print_suite(&format!("HELDOUT (slope={slope:.1} ms/tok, cool+jitter+spikes, {num_seeds} seeds)"), &r_ho);
        }
    }

    // Thermal drift (1x -> 2x) check at slope = 1.0
    let r_heat_tune = run_suite(&tune, 1.0, noise_heat, num_seeds);
    print_suite(&format!("TUNE THERMAL 1x->2x (slope=1.0, {num_seeds} seeds)"), &r_heat_tune);
    if !only_tune {
        let r_heat_ho = run_suite(&heldout, 1.0, noise_heat, num_seeds);
        print_suite(&format!("HELDOUT THERMAL 1x->2x (slope=1.0, {num_seeds} seeds)"), &r_heat_ho);
    }

    // Worst-case torture traces (256 and 1024 tokens where drafting never pays)
    let torture = vec![
        synthetic_unprofitable_trace("torture_p00_256", 0.0, 256),
        synthetic_unprofitable_trace("torture_p20_256", 0.20, 256),
        synthetic_unprofitable_trace("torture_p40_256", 0.40, 256),
        synthetic_unprofitable_trace("torture_p00_1024", 0.0, 1024),
        synthetic_unprofitable_trace("torture_p40_1024", 0.40, 1024),
    ];
    let r_tort = run_suite(&torture, 1.0, noise_cool, num_seeds);
    print_suite(&format!("TORTURE UNPROFITABLE (slope=1.0, {num_seeds} seeds)"), &r_tort);

    eprintln!("\nSimulator finished in {:.2}s", t0.elapsed().as_secs_f64());
}
