//! Adaptive speculative draft-length policy (`K in 0..=7`, default cap `3`) driven by measured
//! latency and acceptance.
//!
//! Chooses `K` per step to maximize expected tokens per millisecond from running measurements of
//! plain (`B=1`), verify (`B=2..=8`), and per-token draft time, combined with recent per-position
//! acceptance and per-step drafter confidence. Never hard-codes hardware timings.

/// Maximum number of drafted tokens supported per verification batch (`B = K + 1 <= 8`).
pub const MAX_DRAFT_K: usize = 7;

/// Default maximum draft length for `AdaptiveSpecPolicy::new()` (`B = K + 1 <= 4`).
pub const DEFAULT_MAX_DRAFT_K: usize = 3;

/// Planned draft action returned before invoking the MTP drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftPlan {
    /// Number of tokens to draft (`0` = skip drafting and run a plain step).
    pub k: usize,
    /// True when this step is measuring an uncalibrated or stale `B` (post-draft confidence
    /// trimming should preserve `k` so the timing sample is collected).
    pub is_probe: bool,
}

/// How drafting latency scales with the number of drafted tokens `k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftCostModel {
    /// Autoregressive drafter (Qwen3.5 MTP / Gemma 4 Assistant): drafting `k` tokens costs
    /// `k * t_draft_ms`.
    PerToken,
    /// Parallel block drafter (DSpark): drafting any `k >= 1` tokens pays one fixed block pass
    /// of `t_draft_ms` (`0.0` when `k == 0`).
    FixedPass,
}

/// Pure, deterministic adaptive speculative-length policy.
#[derive(Debug, Clone)]
pub struct AdaptiveSpecPolicy {
    /// Configured upper bound on drafted tokens (`<= MAX_DRAFT_K`, defaults to `DEFAULT_MAX_DRAFT_K`).
    max_k: usize,
    /// Draft latency cost model (`PerToken` by default, `FixedPass` for parallel DSpark drafters).
    cost_model: DraftCostModel,
    /// EWMA latency in ms for target batch sizes `B = 1..=8` (`index = B - 1 = K`).
    t_ms: [f64; MAX_DRAFT_K + 1],
    /// Number of timing observations recorded for each `B = 1..=8`.
    t_count: [u32; MAX_DRAFT_K + 1],
    /// EWMA drafting latency in ms (per token for `PerToken`, per block pass for `FixedPass`).
    t_draft_ms: f64,
    /// Number of draft timing observations.
    t_draft_count: u32,
    /// Per-`k` EWMA drafting latency in ms for `FixedPass` drafters (e.g. DSpark whose `lm_head`
    /// and Markov walk scale with `k` on top of the fixed transformer block pass).
    t_draft_k_ms: [f64; MAX_DRAFT_K + 1],
    t_draft_k_count: [u32; MAX_DRAFT_K + 1],
    /// Spike-clamped, thermal-normalized direct efficiency window:
    /// `obs_eff_plain_ms` accumulates `emitted * t_ms[0]` (plain time saved) and
    /// `obs_eff_actual_ms` accumulates `clamped_draft_ms + clamped_verify_ms`.
    obs_eff_plain_ms: f64,
    obs_eff_actual_ms: f64,
    obs_mtp_rounds: u32,
    /// Rounds completed since the last pause/resume transition (prevents pausing on 1 unlucky step).
    active_rounds_since_resume: u32,
    /// True while settled in a recoverable pause (`K = 0` with periodic probes).
    paused: bool,
    /// True when the most recently issued plan was a wake-up probe from pause.
    last_was_wakeup_probe: bool,
    /// Remaining fast-adaptation rounds after recovering from a pause.
    recovery_trial_rounds: u32,
    /// Conditional acceptance probability `P(accept j | accepted 0..j)` for `j in 0..7`.
    q_acc: [f64; MAX_DRAFT_K],
    /// Observations per conditional slot `j`.
    q_count: [u32; MAX_DRAFT_K],
    /// Last `step_count` at which conditional slot `j` was observed.
    last_q_step: [u64; MAX_DRAFT_K],
    /// Running calibration between drafter `top1_prob` and actual acceptance.
    ewma_conf_pred: f64,
    ewma_conf_obs: f64,
    conf_samples: u32,
    /// Conditional acceptance estimate for free N-gram drafts.
    ngram_q: f64,
    ngram_count: u32,
    ngram_last_step: u64,
    /// Total decode steps accounted for by this policy.
    step_count: u64,
    /// Last `step_count` at which `B = idx + 1` was measured.
    last_seen_step: [u64; MAX_DRAFT_K + 1],
    /// Consecutive plain steps while settled at `K = 0`.
    plain_streak: u32,
    /// Steps between cheap probes while settled at `K = 0`.
    probe_interval: u32,
    /// Snapshot of `t_ms[0]` when settling to `K = 0`, used to detect thermal shifts.
    settled_plain_ms: f64,
    /// Reference `t_ms[0]` at the last active thermal co-scaling step (prevents jitter ratcheting).
    coscale_ref_plain_ms: f64,
    /// Consecutive plain steps where `t_ms[0]` stayed >14.5% away from `settled_plain_ms`.
    plain_shift_streak: u32,
}

impl Default for AdaptiveSpecPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveSpecPolicy {
    const TIME_ALPHA: f64 = 0.25;
    const ACC_ALPHA: f64 = 0.06;
    const CONF_ALPHA: f64 = 0.05;
    /// Small gain required over plain (`K=0`) before choosing `K > 0`, preventing noise thrashing.
    const GAIN_MARGIN: f64 = 1.015;
    /// Draft timings taken before a slow one counts as evidence that drafting is slow.
    const DRAFT_WARM_SAMPLES: u32 = 3;
    /// Target timings of a batch size of which only the fastest counts.
    const TARGET_WARM_SAMPLES: u32 = 2;
    /// Largest single timing that counts, relative to the running estimate.
    const SPIKE_LIMIT: f64 = 1.25;
    /// Modest acceptance guess until real acceptance is observed.
    const ACC_PRIOR: [f64; MAX_DRAFT_K] = [0.65, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70];
    /// Weight of the acceptance prior, in observations, so one early miss cannot end drafting.
    const ACC_PRIOR_WEIGHT: f64 = 3.0;
    const INITIAL_PROBE_INTERVAL: u32 = 24;
    const FAR_PROBE_INTERVAL: u32 = 64;
    const MAX_PROBE_INTERVAL: u32 = 128;
    const COST_IMPOSSIBLE_PROBE_INTERVAL: u32 = 256;
    const PLAIN_REFRESH_STEPS: u64 = 32;
    const NEIGHBOR_REFRESH_STEPS: u64 = 48;
    /// Refresh interval for lengths `> 3` already measured to be clearly slower than `best_k`.
    const FAR_EXTENDED_REFRESH_STEPS: u64 = 512;
    /// Minimum observations at position `k` before probing an unmeasured `k + 1` above 3.
    const EXTEND_MIN_SAMPLES: u32 = 4;
    /// Minimum accepted share `P(accept all k)` needed to justify probing an unmeasured `k + 1` above 3.
    const EXTEND_MIN_ACCEPT_SHARE: f64 = 0.25;
    /// Decaying window factor (~14 rounds) for spike-clamped direct efficiency guard.
    const OBS_DECAY: f64 = 0.93;
    /// Minimum completed MTP rounds before the direct efficiency guard may trigger a pause.
    const OBS_GUARD_MIN_ROUNDS: u32 = 14;
    /// Minimum active rounds before acceptance-based pausing (unless mathematically cost-impossible).
    const MIN_PAUSE_EVIDENCE_ROUNDS: u32 = 3;
    /// Initial conditional acceptance prior for N-gram matches.
    const NGRAM_PRIOR: f64 = 0.55;
    const NGRAM_PRIOR_WEIGHT: f64 = 1.5;
    const NGRAM_ALPHA: f64 = 0.15;
    const NGRAM_PROBE_STALE_STEPS: u64 = 48;
    /// Assumed cost of each extra verify row, in plain steps, while its timing is not trustworthy.
    const NGRAM_TYPICAL_ROW_COST: f64 = 0.35;

    pub fn new() -> Self {
        Self::with_max_k(DEFAULT_MAX_DRAFT_K)
    }

    /// Construct a policy allowing up to `max_k` drafted tokens (clamped to `0..=MAX_DRAFT_K`).
    pub fn with_max_k(max_k: usize) -> Self {
        Self::with_max_k_and_cost_model(max_k, DraftCostModel::PerToken)
    }

    /// Construct a policy with an explicit `max_k` and [`DraftCostModel`].
    pub fn with_max_k_and_cost_model(max_k: usize, cost_model: DraftCostModel) -> Self {
        Self {
            max_k: max_k.min(MAX_DRAFT_K),
            cost_model,
            t_ms: [0.0; MAX_DRAFT_K + 1],
            t_count: [0; MAX_DRAFT_K + 1],
            t_draft_ms: 0.0,
            t_draft_count: 0,
            t_draft_k_ms: [0.0; MAX_DRAFT_K + 1],
            t_draft_k_count: [0; MAX_DRAFT_K + 1],
            obs_eff_plain_ms: 0.0,
            obs_eff_actual_ms: 0.0,
            obs_mtp_rounds: 0,
            active_rounds_since_resume: 0,
            paused: false,
            last_was_wakeup_probe: false,
            recovery_trial_rounds: 0,
            q_acc: Self::ACC_PRIOR,
            q_count: [0; MAX_DRAFT_K],
            last_q_step: [0; MAX_DRAFT_K],
            ewma_conf_pred: 0.70,
            ewma_conf_obs: 0.70,
            conf_samples: 0,
            ngram_q: Self::NGRAM_PRIOR,
            ngram_count: 0,
            ngram_last_step: 0,
            step_count: 0,
            last_seen_step: [0; MAX_DRAFT_K + 1],
            plain_streak: 0,
            probe_interval: Self::INITIAL_PROBE_INTERVAL,
            settled_plain_ms: 0.0,
            coscale_ref_plain_ms: 0.0,
            plain_shift_streak: 0,
        }
    }

    /// Configured upper bound on drafted tokens.
    #[inline]
    pub fn max_k(&self) -> usize {
        self.max_k
    }

    /// Configured draft cost model.
    #[inline]
    pub fn cost_model(&self) -> DraftCostModel {
        self.cost_model
    }

    /// Update `max_k` and `cost_model` and reset all learned timing/acceptance state.
    pub fn reconfigure(&mut self, max_k: usize, cost_model: DraftCostModel) {
        *self = Self::with_max_k_and_cost_model(max_k, cost_model);
    }

    pub fn reset(&mut self) {
        *self = Self::with_max_k_and_cost_model(self.max_k, self.cost_model);
    }

    /// True when the policy is currently paused at `K = 0` (issuing only rare probes).
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Alias for [`Self::is_paused`]: true when the policy has paused drafting on the current text.
    /// Unlike the legacy permanent stop, the policy can recover via periodic probes or on a new turn.
    #[inline]
    pub fn is_drafting_stopped(&self) -> bool {
        self.paused
    }

    /// Effective non-decreasing target latency for `k` using the right-min envelope over measured
    /// lengths `k..=cap`. When `B = 5..8` share an 8-row kernel (`47.4, 45.4, 46.2, 45.3 ms`),
    /// this reveals the flat step directly from timings without hard-coding device parameters.
    #[inline]
    fn eff_target_ms(&self, k: usize, cap: usize) -> f64 {
        let cap = cap.min(self.max_k);
        let mut best = self.t_ms[k];
        if best <= 0.0 {
            return 0.0;
        }
        for j in (k + 1)..=cap {
            if self.t_count[j] > 0 && self.t_ms[j] > 0.0 && self.t_ms[j] < best {
                best = self.t_ms[j];
            }
        }
        best
    }

    /// Maximum N-gram draft length worthwhile given measured target verify costs.
    /// Defaults to `DEFAULT_MAX_DRAFT_K` (3) so attaching a `max_k = 7` drafter never causes
    /// N-gram verification to jump into an expensive `B = 5..=8` verify kernel unless `B > 4`
    /// has actually been measured to beat `B = 4` on this device.
    pub fn ngram_max_k(&self, room: usize) -> usize {
        let cap = room.min(self.max_k);
        let base_cap = cap.min(DEFAULT_MAX_DRAFT_K);
        if cap <= DEFAULT_MAX_DRAFT_K || self.t_count[DEFAULT_MAX_DRAFT_K] == 0 {
            return base_cap;
        }
        let rate_for = |k: usize| -> f64 {
            let mut e_tok = 1.0;
            let mut p = 1.0;
            for _ in 0..k {
                p *= 0.85;
                e_tok += p;
            }
            e_tok / self.eff_target_ms(k, cap).max(1e-4)
        };
        let mut best = DEFAULT_MAX_DRAFT_K;
        let mut best_r = rate_for(DEFAULT_MAX_DRAFT_K);
        for k in (DEFAULT_MAX_DRAFT_K + 1)..=cap {
            if self.t_count[k] > 0 {
                let r = rate_for(k);
                if r > best_r * Self::GAIN_MARGIN {
                    best_r = r;
                    best = k;
                }
            }
        }
        best
    }

    /// Choose how many tokens (`0..=cand_len`) of a free N-gram candidate to verify, or `0` to
    /// skip N-gram and let the MTP/DSpark drafter (or plain decode) run instead.
    ///
    /// N-gram wins when it is free and accurate (e.g. quoting a document), and yields when its
    /// expected rate loses to plain decoding or to an active MTP/DSpark drafter.
    pub fn select_ngram_k(&self, cand_len: usize, has_mtp: bool) -> usize {
        let cap = cand_len.min(self.max_k);
        if cap == 0 {
            return 0;
        }
        if self.t_count[0] == 0 {
            return cap.min(DEFAULT_MAX_DRAFT_K);
        }
        let r0 = self.expected_rate(0);
        let mut competing_rate = r0 * Self::GAIN_MARGIN;
        if has_mtp && !self.paused {
            for k in 1..=self.max_k {
                if self.t_count[k] > 0 {
                    let rk = self.expected_rate(k);
                    if rk > competing_rate {
                        competing_rate = rk;
                    }
                }
            }
        }

        let ng_e_tok = |k: usize, q: f64| -> f64 {
            let mut e = 1.0;
            let mut p = 1.0;
            for _ in 0..k {
                p *= q;
                e += p;
            }
            e
        };

        // Allow an initial trial of a strong (>= 3 token) N-gram match before concluding N-gram
        // loses to an active drafter, and an occasional re-probe if N-gram went cold long ago
        // (e.g. prose transitioning into a verbatim quote).
        let initial_strong_probe = self.ngram_count == 0 && cand_len >= 3;
        let stale_probe = self.ngram_count >= 3
            && cand_len >= 3
            && self.step_count.saturating_sub(self.ngram_last_step) >= Self::NGRAM_PROBE_STALE_STEPS;
        let q_eval = if initial_strong_probe {
            self.ngram_q.max(0.85)
        } else if stale_probe {
            self.ngram_q.max(0.75)
        } else {
            self.ngram_q
        };

        let mut best_k = 0usize;
        let mut best_r = 0.0f64;

        for k in 1..=cap {
            let cost = if self.t_count[k] > 0 {
                self.eff_target_ms(k, self.max_k)
            } else if k <= DEFAULT_MAX_DRAFT_K {
                // Unmeasured short verify: use nearest lower measured target time as optimistic bound.
                let prev = (0..k).rev().find(|&j| self.t_count[j] > 0).unwrap_or(0);
                self.t_ms[prev] * (1.0 + 0.12 * ((k - prev) as f64))
            } else if q_eval >= 0.70 {
                // High-accuracy N-gram match above 3: allow flat-step probing just like DSpark
                // (measure k=4 first if unmeasured, else jump to best length under flat step).
                if self.t_count[4] == 0 {
                    if k == 4 && self.t_count[3] > 0 {
                        // Only probe k=4 if the full cand_len could beat k=3 at t_ms[3].
                        let opt_cap_r = ng_e_tok(cap, q_eval) / self.t_ms[3].max(1e-4);
                        let cur_r3 = ng_e_tok(3, q_eval) / self.t_ms[3].max(1e-4);
                        if opt_cap_r > cur_r3 * Self::GAIN_MARGIN {
                            self.t_ms[3]
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    }
                } else {
                    let prev = (1..k).rev().find(|&j| self.t_count[j] > 0).unwrap_or(4);
                    self.t_ms[prev]
                }
            } else {
                continue;
            };
            // One stalled round must not rule copying out for good: while drafting is paused nothing
            // else measures `k` again. With few or old samples, judge the cost no worse than a
            // typical one; the round this allows then refreshes the timing.
            let doubtful = k <= DEFAULT_MAX_DRAFT_K
                && (self.t_count[k] < Self::TARGET_WARM_SAMPLES
                    || self
                        .step_count
                        .saturating_sub(self.last_seen_step[k].max(self.ngram_last_step))
                        >= Self::NGRAM_PROBE_STALE_STEPS);
            let cost = if doubtful {
                cost.min(self.t_ms[0] * (1.0 + Self::NGRAM_TYPICAL_ROW_COST * k as f64))
            } else {
                cost
            };
            let rk = ng_e_tok(k, q_eval) / cost.max(1e-4);
            if rk > best_r {
                best_r = rk;
                best_k = k;
            }
        }

        if best_k > 0 && best_r >= competing_rate {
            best_k
        } else {
            0
        }
    }

    #[inline]
    fn draft_cost_ms(&self, k: usize) -> f64 {
        if k == 0 {
            0.0
        } else {
            match self.cost_model {
                DraftCostModel::PerToken => (k as f64) * self.t_draft_ms,
                DraftCostModel::FixedPass => {
                    let kk = k.min(MAX_DRAFT_K);
                    if self.t_draft_k_count[kk] > 0 {
                        return self.t_draft_k_ms[kk];
                    }
                    // Use the nearest lower measured k (never underestimate larger k below a smaller k).
                    for j in (1..kk).rev() {
                        if self.t_draft_k_count[j] > 0 {
                            return self.t_draft_k_ms[j];
                        }
                    }
                    self.t_draft_ms
                }
            }
        }
    }

    /// Start an unrelated conversation on the same model and device.
    ///
    /// Measured step costs still hold, so they are kept and the warmup rounds are not paid again.
    /// Acceptance depends on the text, so it moves halfway back to the prior and adapts quickly.
    pub fn start_conversation(&mut self) {
        for j in 0..MAX_DRAFT_K {
            self.q_acc[j] = 0.5 * (self.q_acc[j] + Self::ACC_PRIOR[j]);
            self.q_count[j] = 0;
            self.last_q_step[j] = 0;
        }
        self.ngram_q = 0.5 * (self.ngram_q + Self::NGRAM_PRIOR);
        self.ngram_count = 0;
        self.plain_streak = 0;
        self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
        self.settled_plain_ms = 0.0;
        self.coscale_ref_plain_ms = self.t_ms[0];
        self.plain_shift_streak = 0;
        self.obs_eff_plain_ms = 0.0;
        self.obs_eff_actual_ms = 0.0;
        self.obs_mtp_rounds = 0;
        self.active_rounds_since_resume = 0;
        self.paused = false;
        self.last_was_wakeup_probe = false;
        self.recovery_trial_rounds = 0;
    }

    /// Notify the policy that a follow-up user turn is starting within the same conversation.
    ///
    /// Keeps all measured hardware timings, and if drafting was paused on a hard previous turn
    /// (e.g. prose -> code), re-enables a prompt recovery trial on the new turn unless drafting is
    /// mathematically cost-impossible on this hardware.
    pub fn on_new_turn(&mut self) {
        if self.paused {
            let r0 = self.expected_rate(0);
            let mut best_max_possible = 0.0f64;
            for k in 1..=self.max_k {
                if self.t_count[k] > 0 {
                    let max_rk = ((1 + k) as f64)
                        / (self.eff_target_ms(k, self.max_k) + self.draft_cost_ms(k)).max(1e-4);
                    if max_rk > best_max_possible {
                        best_max_possible = max_rk;
                    }
                }
            }
            if r0 <= 0.0 || best_max_possible >= r0 * Self::GAIN_MARGIN {
                for j in 0..MAX_DRAFT_K {
                    self.q_acc[j] = 0.5 * (self.q_acc[j] + Self::ACC_PRIOR[j]);
                    self.q_count[j] = self.q_count[j].min(1);
                }
                self.paused = false;
                self.plain_streak = 0;
                self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
                self.settled_plain_ms = 0.0;
                self.coscale_ref_plain_ms = self.t_ms[0];
                self.plain_shift_streak = 0;
                self.obs_eff_plain_ms = 0.0;
                self.obs_eff_actual_ms = 0.0;
                self.obs_mtp_rounds = 0;
                self.active_rounds_since_resume = 0;
                self.last_was_wakeup_probe = false;
                self.recovery_trial_rounds = 3;
            }
        }
        self.ngram_q = 0.5 * (self.ngram_q + Self::NGRAM_PRIOR);
        self.ngram_count = self.ngram_count.min(1);
    }

    /// Current EWMA target time in ms for batch size `B = k + 1` (`0.0` if unmeasured).
    #[inline]
    pub fn target_ms(&self, k: usize) -> f64 {
        self.t_ms[k.min(MAX_DRAFT_K)]
    }

    /// Current EWMA per-token drafting time in ms.
    #[inline]
    pub fn draft_ms_per_tok(&self) -> f64 {
        self.t_draft_ms
    }

    /// Unconditional acceptance probabilities `[P1..P7]` derived from conditional `q_acc`.
    /// Unobserved tail slots extrapolate from the deepest observed conditional acceptance rather
    /// than staying pinned to the static prior.
    #[inline]
    pub fn unconditional_probs(&self) -> [f64; MAX_DRAFT_K] {
        let mut p = [0.0f64; MAX_DRAFT_K];
        let mut acc = 1.0;
        let mut have_obs = false;
        let mut last_q = self.q_acc[0];
        for j in 0..MAX_DRAFT_K {
            let tail_stale = j >= DEFAULT_MAX_DRAFT_K
                && self.q_count[j] > 0
                && self.step_count.saturating_sub(self.last_q_step[j]) >= 16
                && self.q_count[j] < 6;
            let qj = if self.q_count[j] > 0 && !tail_stale {
                have_obs = true;
                last_q = self.q_acc[j];
                last_q
            } else if have_obs {
                if tail_stale {
                    0.5 * (self.q_acc[j] + last_q)
                } else {
                    last_q
                }
            } else {
                self.q_acc[j]
            };
            acc *= qj;
            p[j] = acc;
        }
        p
    }

    /// Expected tokens per ms for `k in 0..=7` given current timing & acceptance estimates.
    pub fn expected_rate(&self, k: usize) -> f64 {
        let k = k.min(MAX_DRAFT_K);
        let t_target = self.eff_target_ms(k, self.max_k);
        if t_target <= 0.0 {
            return 0.0;
        }
        if k == 0 {
            return 1.0 / t_target.max(1e-4);
        }
        let p = self.unconditional_probs();
        let mut e_tok = 1.0;
        for &pj in &p[..k] {
            e_tok += pj;
        }
        let cost = t_target + self.draft_cost_ms(k);
        e_tok / cost.max(1e-4)
    }

    /// Expected tokens emitted for drafting `k` tokens under current acceptance estimates.
    #[inline]
    fn expected_tokens(&self, k: usize) -> f64 {
        let p = self.unconditional_probs();
        let mut e_tok = 1.0;
        for &pj in &p[..k.min(MAX_DRAFT_K)] {
            e_tok += pj;
        }
        e_tok
    }

    /// Optimistic flat-step target latency lower bound for an unmeasured length `k`.
    fn optimistic_target_ms(&self, k: usize) -> f64 {
        let mut bound = 0.0f64;
        if let Some(prev) = (0..k).rev().find(|&j| self.t_count[j] > 0) {
            bound = self.t_ms[prev];
        }
        if let Some(next) = ((k + 1)..=self.max_k).find(|&j| self.t_count[j] > 0) {
            if bound <= 0.0 || self.t_ms[next] < bound {
                bound = self.t_ms[next];
            }
        }
        bound
    }

    /// Pick an unmeasured length `k in 1..=cap` worth probing under a flat-step cost assumption,
    /// or `None` if no unmeasured length could beat `best_rate`.
    fn pick_unmeasured_probe(&self, cap: usize, best_k: usize, best_rate: f64, r0: f64) -> Option<usize> {
        let threshold = best_rate.max(r0) * Self::GAIN_MARGIN;

        // 1. For `FixedPass` that skipped K=1..2 warmup: if a shorter unmeasured length could beat
        //    the current best (e.g. steep B=4 cost curve), probe it.
        if self.cost_model == DraftCostModel::FixedPass {
            let short_cap = cap.min(DEFAULT_MAX_DRAFT_K.saturating_sub(1));
            for k in 1..=short_cap {
                if self.t_count[k] == 0 {
                    let t_opt = self.optimistic_target_ms(k);
                    if t_opt > 0.0 {
                        let opt_r = self.expected_tokens(k) / (t_opt + self.draft_cost_ms(k)).max(1e-4);
                        if opt_r > threshold {
                            return Some(k);
                        }
                    }
                }
            }
        }

        // 2. Probing lengths > 3: require enough acceptance evidence at the deepest observed
        //    position <= 3 so low-acceptance workloads never pay for K > 3 warmup.
        if cap <= DEFAULT_MAX_DRAFT_K || best_k == 0 {
            return None;
        }
        let check_pos = best_k.min(DEFAULT_MAX_DRAFT_K) - 1;
        let min_samples = if self.cost_model == DraftCostModel::FixedPass {
            2
        } else {
            Self::EXTEND_MIN_SAMPLES
        };
        if self.q_count[check_pos] < min_samples {
            return None;
        }
        let p = self.unconditional_probs();
        if p[check_pos] < Self::EXTEND_MIN_ACCEPT_SHARE {
            return None;
        }
        // Only extend past 3 when K=3 (or higher) is already winning among 1..=3.
        if best_k < DEFAULT_MAX_DRAFT_K {
            return None;
        }

        // Probe K=4 first if unmeasured so we discover the B=5 step height cheaply:
        // on a steep linear/quadratic curve this immediately rules out K=5..7 without paying K=7;
        // on a flat-stepped curve (e.g. 8-row kernel for B=5..8), t_ms[4] reveals the step height
        // and the very next step jumps directly to the highest-rate length (e.g. K=7)!
        if self.t_count[4] == 0 {
            let mut any_can_win = false;
            for kc in 4..=cap {
                let t_opt = self.optimistic_target_ms(kc);
                if t_opt > 0.0 {
                    let opt_r = self.expected_tokens(kc) / (t_opt + self.draft_cost_ms(kc)).max(1e-4);
                    if opt_r > threshold {
                        any_can_win = true;
                        break;
                    }
                }
            }
            return if any_can_win { Some(4) } else { None };
        }

        // Once K=4 is measured, evaluate ALL unmeasured lengths 5..=cap assuming a flat step
        // from the largest measured predecessor (`t_ms[4]` or higher) and pick the highest
        // optimistic rate!
        let mut best_cand: Option<(usize, f64)> = None;
        for kc in 5..=cap {
            if self.t_count[kc] > 0 {
                continue;
            }
            let t_opt = self.optimistic_target_ms(kc);
            if t_opt <= 0.0 {
                continue;
            }
            let opt_r = self.expected_tokens(kc) / (t_opt + self.draft_cost_ms(kc)).max(1e-4);
            if opt_r > threshold && best_cand.map_or(true, |(_, r)| opt_r > r) {
                best_cand = Some((kc, opt_r));
            }
        }
        best_cand.map(|(k, _)| k)
    }

    /// Choose how many tokens (`0..=max_k`) to draft on the upcoming step.
    pub fn choose_draft_k(&mut self, max_k: usize) -> DraftPlan {
        self.last_was_wakeup_probe = false;
        let cap = max_k.min(self.max_k);
        if cap == 0 {
            return DraftPlan { k: 0, is_probe: false };
        }

        // 1. Warmup:
        //    - `PerToken`: measure B=1..4 once each (skipping K>=2 when per-token draft >= plain).
        //    - `FixedPass`: measure B=1 (plain), then K=min(cap, 3) once! Avoids wasting K=1,2
        //      rounds on unprofitable text (K=1,2 are probed lazily only if steep B=4 makes them
        //      plausibly better, or K=1 once active for confidence trimming).
        match self.cost_model {
            DraftCostModel::PerToken => {
                let warmup_cap = cap.min(DEFAULT_MAX_DRAFT_K);
                for k in 0..=warmup_cap {
                    if self.t_count[k] == 0 {
                        if k >= 2
                            && self.t_count[0] > 0
                            && self.t_draft_count >= Self::DRAFT_WARM_SAMPLES
                            && self.t_draft_ms >= self.t_ms[0]
                        {
                            break;
                        }
                        return DraftPlan { k, is_probe: true };
                    }
                }
            }
            DraftCostModel::FixedPass => {
                if self.t_count[0] == 0 {
                    return DraftPlan { k: 0, is_probe: true };
                }
                let any_draft_measured = (1..=self.max_k).any(|j| self.t_count[j] > 0);
                let base_k = cap.min(DEFAULT_MAX_DRAFT_K);
                if !self.paused && !any_draft_measured && self.t_count[base_k] == 0 {
                    let draft_too_slow = self.t_draft_count >= Self::DRAFT_WARM_SAMPLES
                        && self.draft_cost_ms(base_k) >= (cap as f64) * self.t_ms[0];
                    if !draft_too_slow {
                        return DraftPlan { k: base_k, is_probe: true };
                    }
                }
                // Guard against an isolated spike on step 0 (`t_count[0] == 1`): if plain looked
                // slower than a multi-token verify, take one more plain sample immediately.
                if self.t_count[0] == 1 && self.t_count[base_k] > 0 && self.t_ms[0] > self.t_ms[base_k] {
                    return DraftPlan { k: 0, is_probe: true };
                }
            }
        }

        // 2. Evaluate steady-state expected tokens/ms across all measured K = 0..=cap.
        let r0 = self.expected_rate(0);
        let mut best_k = 0usize;
        let mut best_rate = r0;
        let mut best_nz_k = cap.min(DEFAULT_MAX_DRAFT_K);
        let mut best_nz_rate = -1.0f64;
        let mut best_max_possible = 0.0f64;

        for k in 1..=cap {
            if self.t_count[k] == 0 {
                continue;
            }
            let rk = self.expected_rate(k);
            let max_rk = ((1 + k) as f64)
                / (self.eff_target_ms(k, cap) + self.draft_cost_ms(k)).max(1e-4);
            if max_rk > best_max_possible {
                best_max_possible = max_rk;
            }
            if rk > best_nz_rate {
                best_nz_rate = rk;
                best_nz_k = k;
            }
            if rk > best_rate && rk >= r0 * Self::GAIN_MARGIN {
                best_rate = rk;
                best_k = k;
            }
        }

        let cost_impossible = best_max_possible > 0.0 && best_max_possible < r0 * Self::GAIN_MARGIN;

        // 2b. Spike-clamped, thermal-normalized direct efficiency guard:
        //     only triggers after solid evidence (OBS_GUARD_MIN_ROUNDS) and enters a recoverable
        //     pause rather than permanently stopping the conversation.
        let mut guard_wants_pause = false;
        if self.t_count[0] > 0
            && self.obs_mtp_rounds >= Self::OBS_GUARD_MIN_ROUNDS
            && self.obs_eff_actual_ms > 0.0
        {
            let eff_ratio = self.obs_eff_plain_ms / self.obs_eff_actual_ms;
            if eff_ratio < 0.97 {
                guard_wants_pause = true;
            }
        }

        // 2c. Solid evidence check: unless mathematically cost-impossible, do not pause after
        //     a single unlucky early round when `FixedPass` is still warming acceptance evidence,
        //     and do not pause while realized trimmed efficiency is clearly beating plain.
        let mut force_evidence_probe = false;
        if best_k == 0
            && !self.paused
            && !cost_impossible
            && self.cost_model == DraftCostModel::FixedPass
            && best_nz_rate > 0.0
        {
            let early_evidence = self.active_rounds_since_resume < Self::MIN_PAUSE_EVIDENCE_ROUNDS
                && !(self.active_rounds_since_resume >= 2 && self.q_acc[0] < 0.42);
            let trimmed_clearly_winning = self.obs_mtp_rounds >= 6
                && self.obs_eff_actual_ms > 0.0
                && (self.obs_eff_plain_ms / self.obs_eff_actual_ms) >= 1.03
                && best_nz_rate >= r0 * 0.92;
            if early_evidence {
                best_k = best_nz_k;
                best_rate = best_nz_rate;
                force_evidence_probe = true;
            } else if trimmed_clearly_winning {
                best_k = best_nz_k;
                best_rate = best_nz_rate;
            }
        }

        // 2d. Before entering pause from active drafting, refresh plain `t_ms[0]` if stale so
        //     uniform thermal drift (target + draft slowing together) never causes a false pause!
        if (best_k == 0 || guard_wants_pause)
            && !self.paused
            && !cost_impossible
            && self.step_count.saturating_sub(self.last_seen_step[0]) >= 6
        {
            return DraftPlan { k: 0, is_probe: true };
        }

        if guard_wants_pause {
            best_k = 0;
            self.obs_eff_plain_ms = 0.0;
            self.obs_eff_actual_ms = 0.0;
            self.obs_mtp_rounds = 0;
        }

        // 3. Paused / settled at K=0: stay plain, issuing only rare probes with exponential backoff.
        if best_k == 0 {
            self.paused = true;
            if self.settled_plain_ms <= 0.0 {
                self.settled_plain_ms = self.t_ms[0];
                self.plain_shift_streak = 0;
                let far_iv = if self.cost_model == DraftCostModel::FixedPass {
                    Self::FAR_PROBE_INTERVAL
                } else {
                    64
                };
                if cost_impossible {
                    self.probe_interval = self
                        .probe_interval
                        .max(Self::COST_IMPOSSIBLE_PROBE_INTERVAL);
                } else if best_nz_rate < r0 * 0.85 {
                    self.probe_interval = self.probe_interval.max(far_iv);
                }
            } else {
                let shift_triggered = match self.cost_model {
                    DraftCostModel::PerToken => {
                        (self.t_ms[0] - self.settled_plain_ms).abs() > self.settled_plain_ms * 0.145
                    }
                    // On FixedPass (GPU DSpark), target and draft heat up together; only probe
                    // early on cooling (plain dropping >20%), not repeatedly during a heat ramp.
                    DraftCostModel::FixedPass => {
                        self.t_ms[0] < self.settled_plain_ms * 0.80
                    }
                };
                if shift_triggered {
                    self.plain_shift_streak = self.plain_shift_streak.saturating_add(1);
                } else {
                    self.plain_shift_streak = 0;
                }
                if self.plain_shift_streak >= 3 && self.plain_streak >= 8 {
                    // Sustained plain latency shift (thermal cooling/throttling, not isolated jitter).
                    self.settled_plain_ms = self.t_ms[0];
                    self.plain_shift_streak = 0;
                    self.plain_streak = 0;
                    if self.cost_model == DraftCostModel::PerToken {
                        self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
                    }
                    self.last_was_wakeup_probe = true;
                    let probe_k = self.choose_pause_probe_k(cap, best_nz_k, best_nz_rate);
                    return DraftPlan {
                        k: probe_k,
                        is_probe: true,
                    };
                }
            }
            self.plain_streak += 1;
            if self.plain_streak >= self.probe_interval {
                self.plain_streak = 0;
                let (far_iv, max_iv) = if self.cost_model == DraftCostModel::FixedPass {
                    (Self::FAR_PROBE_INTERVAL, Self::MAX_PROBE_INTERVAL)
                } else {
                    (64, 128)
                };
                if cost_impossible {
                    self.probe_interval = Self::COST_IMPOSSIBLE_PROBE_INTERVAL;
                } else {
                    let base_next = if best_nz_rate < r0 * 0.85 {
                        self.probe_interval.max(far_iv)
                    } else {
                        self.probe_interval
                    };
                    self.probe_interval = (base_next * 2).min(max_iv);
                }
                self.last_was_wakeup_probe = true;
                let probe_k = self.choose_pause_probe_k(cap, best_nz_k, best_nz_rate);
                return DraftPlan {
                    k: probe_k,
                    is_probe: true,
                };
            }
            return DraftPlan { k: 0, is_probe: false };
        }

        // 4. Active drafting: reset pause state and handle refreshes / cost-step-aware probes.
        self.paused = false;
        self.plain_streak = 0;
        if self.active_rounds_since_resume >= 4 {
            self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
        }
        self.settled_plain_ms = 0.0;

        if self.step_count.saturating_sub(self.last_seen_step[0]) >= Self::PLAIN_REFRESH_STEPS {
            return DraftPlan { k: 0, is_probe: true };
        }

        // 4a. Probe an unmeasured length if it could beat `best_rate` under a flat cost step.
        if let Some(probe_k) = self.pick_unmeasured_probe(cap, best_k, best_rate, r0) {
            return DraftPlan {
                k: probe_k,
                is_probe: true,
            };
        }

        // 4b. For `FixedPass`, once actively drafting at K >= 2, measure K=1 once if unmeasured
        //     and B=4 costs meaningfully more than plain, unlocking confidence trimming down to K=1.
        if self.cost_model == DraftCostModel::FixedPass
            && best_k >= 2
            && self.t_count[1] == 0
            && self.active_rounds_since_resume >= 4
            && self.t_ms[best_k.min(3)] > self.t_ms[0] * 1.15
        {
            return DraftPlan { k: 1, is_probe: true };
        }

        // 4c. Periodic refresh of measured neighbors (and K=3/K=cap) to adapt to thermal changes.
        if best_k < cap {
            let next_k = best_k + 1;
            if self.t_count[next_k] > 0 {
                let refresh_steps = if next_k > DEFAULT_MAX_DRAFT_K
                    && self.expected_rate(next_k) < best_rate * 0.90
                {
                    Self::FAR_EXTENDED_REFRESH_STEPS
                } else {
                    Self::NEIGHBOR_REFRESH_STEPS
                };
                if self.step_count.saturating_sub(self.last_seen_step[next_k]) >= refresh_steps {
                    return DraftPlan {
                        k: next_k,
                        is_probe: true,
                    };
                }
            }
        }
        // When settled at K=3 with K=cap already measured, occasionally refresh K=cap if acceptance rose.
        if best_k == DEFAULT_MAX_DRAFT_K && cap > DEFAULT_MAX_DRAFT_K && self.t_count[cap] > 0 {
            let refresh_steps = if self.expected_rate(cap) < best_rate * 0.90 {
                Self::FAR_EXTENDED_REFRESH_STEPS
            } else {
                Self::NEIGHBOR_REFRESH_STEPS
            };
            if self.step_count.saturating_sub(self.last_seen_step[cap]) >= refresh_steps {
                return DraftPlan {
                    k: cap,
                    is_probe: true,
                };
            }
        }
        if best_k > 1
            && self.t_count[best_k - 1] > 0
            && self.step_count.saturating_sub(self.last_seen_step[best_k - 1])
                >= Self::NEIGHBOR_REFRESH_STEPS
        {
            // Skip refreshing a dominated slot inside the same flat step (e.g. K=6 when K=7 costs the same).
            let same_flat_step =
                self.eff_target_ms(best_k - 1, cap) >= self.eff_target_ms(best_k, cap) * 0.97;
            if !same_flat_step {
                return DraftPlan {
                    k: best_k - 1,
                    is_probe: true,
                };
            }
        }
        // When active at K > 3 (e.g. K=7), periodically refresh K=3 so confidence trimming has fresh B=4 timing.
        if best_k > DEFAULT_MAX_DRAFT_K
            && self.t_count[DEFAULT_MAX_DRAFT_K] > 0
            && self.step_count.saturating_sub(self.last_seen_step[DEFAULT_MAX_DRAFT_K])
                >= Self::NEIGHBOR_REFRESH_STEPS * 2
        {
            return DraftPlan {
                k: DEFAULT_MAX_DRAFT_K,
                is_probe: true,
            };
        }

        DraftPlan {
            k: best_k,
            is_probe: force_evidence_probe,
        }
    }

    fn choose_pause_probe_k(&self, cap: usize, best_nz_k: usize, best_nz_rate: f64) -> usize {
        match self.cost_model {
            DraftCostModel::FixedPass => {
                // On FixedPass, K=1 pays almost the full draft pass while capping tokens at 2;
                // probe K=min(cap, 3) (or best_nz_k capped at 3) to test acceptance cleanly.
                let k = best_nz_k.clamp(1, DEFAULT_MAX_DRAFT_K).min(cap);
                if self.t_count[k] > 0 {
                    k
                } else {
                    cap.min(DEFAULT_MAX_DRAFT_K)
                }
            }
            DraftCostModel::PerToken => {
                let r1 = self.expected_rate(1);
                let probe_k = if best_nz_k > 1 && best_nz_rate > r1 * 1.05 {
                    best_nz_k
                } else {
                    1
                };
                probe_k.min(cap)
            }
        }
    }

    /// Post-draft refinement: given the drafted per-token confidences (`top1_prob in [0, 1]`),
    /// choose how many of those drafts (`0..=confidences.len()`) to actually verify.
    ///
    /// Uses renewal-reward valuation `E[tok(k)] - R* * eff_target_ms[k]` over measured lengths
    /// `0..=m`, naturally choosing among distinct hardware cost steps (e.g., skipping intermediate
    /// rows inside a flat 8-row kernel step). Preserves `confidences.len()` on warmup/probe steps.
    pub fn select_verify_k(&self, plan: DraftPlan, confidences: &[f32]) -> usize {
        let m = confidences.len().min(self.max_k);
        if m == 0 {
            return 0;
        }
        if plan.is_probe || self.t_count[0] == 0 || self.t_count[m] == 0 {
            return m;
        }

        // Odds-scaling calibration maps mean pred -> mean obs while keeping high confidences
        // (e.g. 0.99) near 1.0 rather than artificially capping them.
        let obs = self.ewma_conf_obs.clamp(0.05, 0.95);
        let pred = self.ewma_conf_pred.clamp(0.05, 0.95);
        let odds_scale = ((obs / (1.0 - obs)) / (pred / (1.0 - pred))).clamp(0.15, 4.0);

        // Reference long-run throughput R* (tokens/ms): max of plain and best measured expected rate.
        let mut r_star = self.expected_rate(0);
        for k in 1..=self.max_k {
            if self.t_count[k] > 0 {
                let rk = self.expected_rate(k);
                if rk > r_star {
                    r_star = rk;
                }
            }
        }

        let t0 = self.eff_target_ms(0, m);
        let mut best_k = 0usize;
        let mut best_val = 1.0 - r_star * t0;
        let mut p_joint = 1.0f64;
        let mut e_tok = 1.0f64;

        for j in 0..m {
            let c = (confidences[j] as f64).clamp(0.0, 1.0);
            let p_conf = if c <= 0.0 {
                0.0
            } else if c >= 1.0 {
                0.995
            } else {
                let num = c * odds_scale;
                (num / (num + (1.0 - c))).clamp(0.0, 0.995)
            };
            // Blend calibrated confidence with empirical conditional acceptance; once calibrated,
            // trust high-confidence predictions closely so confident chains aren't diluted by mean q_acc.
            let w_conf = if self.conf_samples >= 8 { 0.95 } else { 0.65 };
            let q_prior = if self.q_count[j] > 0 {
                self.q_acc[j]
            } else {
                self.q_acc[j.min(DEFAULT_MAX_DRAFT_K - 1)]
            };
            let p_cond = (w_conf * p_conf + (1.0 - w_conf) * q_prior).clamp(0.0, 0.995);
            p_joint *= p_cond;
            e_tok += p_joint;
            let k = j + 1;
            if self.t_count[k] == 0 {
                continue;
            }
            let tk = self.eff_target_ms(k, m);
            let val = e_tok - r_star * tk;
            // Use >= so when two lengths share the exact same flat cost step (e.g. K=4..7),
            // we keep the longer draft rather than trimming inside the same cost bucket.
            if val >= best_val {
                best_val = val;
                best_k = k;
            }
        }
        best_k
    }

    /// Record a plain (`B=1`, `K=0`) target decode step.
    pub fn record_plain(&mut self, plain_ms: f64) {
        self.step_count += 1;
        let had_warm_t0 = self.t_count[0] >= Self::TARGET_WARM_SAMPLES;
        self.update_target_time(0, plain_ms);
        if had_warm_t0 && self.t_ms[0] > 0.0 {
            self.apply_thermal_coscale();
        } else if self.t_ms[0] > 0.0 {
            self.coscale_ref_plain_ms = self.t_ms[0];
        }
    }

    /// Record target verify timing for `k in 1..=7` (`B = k + 1`) without updating MTP acceptance.
    pub fn record_verify_time_only(&mut self, k: usize, verify_ms: f64) {
        let k = k.clamp(1, MAX_DRAFT_K);
        self.step_count += 1;
        self.update_target_time(k, verify_ms);
    }

    /// Record a completed N-gram verify round (updates both target verify timing and N-gram
    /// conditional acceptance so `select_ngram_k` can compare N-gram against DSpark and plain).
    pub fn record_ngram_verify(&mut self, k: usize, verify_ms: f64, accepted: usize, hit_eos: bool) {
        let k = k.clamp(1, MAX_DRAFT_K);
        self.record_verify_time_only(k, verify_ms);
        self.ngram_last_step = self.step_count;
        if hit_eos {
            return;
        }
        let acc = accepted.min(k);
        let tested = if acc < k { acc + 1 } else { k };
        for j in 0..tested {
            let obs = if j < acc { 1.0 } else { 0.0 };
            self.ngram_count = self.ngram_count.saturating_add(1);
            let alpha = (1.0 / (self.ngram_count as f64 + Self::NGRAM_PRIOR_WEIGHT))
                .max(Self::NGRAM_ALPHA);
            self.ngram_q = (1.0 - alpha) * self.ngram_q + alpha * obs;
        }
    }

    /// Record a completed MTP draft+verify round.
    ///
    /// - `drafted_for_timing`: number of tokens drafted by `MtpDrafter::draft` (for `t_draft_ms`).
    /// - `draft_ms`: elapsed drafting + sync/flush time in ms.
    /// - `verified_k`: number of drafts actually verified (`1..=7`, `B = verified_k + 1`).
    /// - `verify_ms`: elapsed target verify+commit time in ms.
    /// - `accepted`: number of drafts accepted (`0..=verified_k`).
    /// - `confidences`: per-token confidences returned by the drafter for the verified drafts.
    /// - `hit_eos`: if true, skip acceptance EWMA update so end-of-turn doesn't skew steady-state.
    pub fn record_mtp_verify(
        &mut self,
        drafted_for_timing: usize,
        draft_ms: f64,
        verified_k: usize,
        verify_ms: f64,
        accepted: usize,
        confidences: &[f32],
        hit_eos: bool,
    ) {
        self.step_count += 1;
        let clamped_draft_ms = if drafted_for_timing > 0 && draft_ms >= 0.0 {
            self.update_draft_time(drafted_for_timing, draft_ms)
        } else {
            0.0
        };
        let k = verified_k.clamp(1, MAX_DRAFT_K);
        let clamped_verify_ms = self.update_target_time(k, verify_ms);

        let acc = accepted.min(k);
        let was_wakeup = self.last_was_wakeup_probe;
        self.last_was_wakeup_probe = false;

        if !hit_eos && clamped_draft_ms.is_finite() && clamped_verify_ms.is_finite() {
            let emitted = (1 + acc) as f64;
            let t0 = self.t_ms[0].max(1e-4);
            let round_ms = (clamped_draft_ms + clamped_verify_ms).max(1e-4);
            if was_wakeup {
                // Only trigger an accelerated recovery trial when a multi-token probe (k >= 2)
                // shows a decisive throughput win (avoids thrashing on single-token K=1 coin flips).
                // Keep probe_interval backed off until recovery actually sustains >= 4 rounds.
                let probe_rate = emitted / round_ms;
                let r0 = 1.0 / t0;
                if k >= 2 && acc == k && probe_rate > r0 * 1.15 {
                    self.paused = false;
                    self.plain_streak = 0;
                    self.settled_plain_ms = 0.0;
                    self.obs_eff_plain_ms = emitted * t0;
                    self.obs_eff_actual_ms = round_ms;
                    self.obs_mtp_rounds = 1;
                    self.active_rounds_since_resume = 1;
                    self.recovery_trial_rounds = 3;
                    // Lift stale depressed acceptance estimates back up to at least the prior
                    // so the recovery trial actually gets to run instead of re-pausing immediately.
                    for j in 0..k.min(MAX_DRAFT_K) {
                        if self.q_acc[j] < Self::ACC_PRIOR[j] {
                            self.q_acc[j] = Self::ACC_PRIOR[j];
                        }
                    }
                }
            } else {
                self.obs_eff_plain_ms = self.obs_eff_plain_ms * Self::OBS_DECAY + emitted * t0;
                self.obs_eff_actual_ms = self.obs_eff_actual_ms * Self::OBS_DECAY + round_ms;
                self.obs_mtp_rounds = self.obs_mtp_rounds.saturating_add(1);
                self.active_rounds_since_resume = self.active_rounds_since_resume.saturating_add(1);
            }
        }

        if hit_eos {
            return;
        }
        // Update conditional acceptance for each tested position (0..acc accepted, acc rejected if acc < k).
        let tested = if acc < k { acc + 1 } else { k };
        let fast_alpha = if self.recovery_trial_rounds > 0 {
            self.recovery_trial_rounds -= 1;
            0.22
        } else {
            Self::ACC_ALPHA
        };
        for j in 0..tested {
            let obs = if j < acc { 1.0 } else { 0.0 };
            if self.q_count[j] == 0 && j > 0 && self.q_count[j - 1] >= 2 {
                // Seed newly reached tail positions from the empirical acceptance of their predecessor.
                self.q_acc[j] = self.q_acc[j - 1];
            } else if j >= DEFAULT_MAX_DRAFT_K
                && self.q_count[j] > 0
                && self.step_count.saturating_sub(self.last_q_step[j]) >= 24
                && self.q_count[j - 1] >= 2
            {
                self.q_acc[j] = 0.5 * (self.q_acc[j] + self.q_acc[j - 1]);
            }
            self.last_q_step[j] = self.step_count;
            self.q_count[j] = self.q_count[j].saturating_add(1);
            let alpha = (1.0 / (self.q_count[j] as f64 + Self::ACC_PRIOR_WEIGHT)).max(fast_alpha);
            self.q_acc[j] = (1.0 - alpha) * self.q_acc[j] + alpha * obs;

            if j < confidences.len() {
                let pred = (confidences[j] as f64).clamp(0.0, 1.0);
                self.conf_samples = self.conf_samples.saturating_add(1);
                let ca = (1.0 / (self.conf_samples as f64 + 1.0)).max(Self::CONF_ALPHA);
                self.ewma_conf_pred = (1.0 - ca) * self.ewma_conf_pred + ca * pred;
                self.ewma_conf_obs = (1.0 - ca) * self.ewma_conf_obs + ca * obs;
            }
        }
    }

    /// Record drafting time when post-draft confidence trimming fell back to a plain step.
    pub fn record_draft_then_plain(&mut self, drafted_for_timing: usize, draft_ms: f64, plain_ms: f64) {
        self.step_count += 1;
        let clamped_draft_ms = if drafted_for_timing > 0 && draft_ms >= 0.0 {
            self.update_draft_time(drafted_for_timing, draft_ms)
        } else {
            0.0
        };
        let had_warm_t0 = self.t_count[0] >= Self::TARGET_WARM_SAMPLES;
        let clamped_plain_ms = self.update_target_time(0, plain_ms);
        if had_warm_t0 && self.t_ms[0] > 0.0 {
            self.apply_thermal_coscale();
        } else if self.t_ms[0] > 0.0 {
            self.coscale_ref_plain_ms = self.t_ms[0];
        }
        self.last_was_wakeup_probe = false;
        if clamped_draft_ms.is_finite() && clamped_plain_ms.is_finite() {
            let t0 = self.t_ms[0].max(1e-4);
            self.obs_eff_plain_ms = self.obs_eff_plain_ms * Self::OBS_DECAY + t0;
            self.obs_eff_actual_ms =
                self.obs_eff_actual_ms * Self::OBS_DECAY + (clamped_draft_ms + clamped_plain_ms);
            self.obs_mtp_rounds = self.obs_mtp_rounds.saturating_add(1);
            self.active_rounds_since_resume = self.active_rounds_since_resume.saturating_add(1);
        }
    }

    /// Co-scale stale timing estimates only when `t_ms[0]` shifts past a hysteresis band
    /// (avoiding any jitter ratcheting while still tracking real 1x -> 2x thermal drift).
    fn apply_thermal_coscale(&mut self) {
        let cur_t0 = self.t_ms[0];
        if cur_t0 <= 0.0 {
            return;
        }
        if self.paused {
            // While paused on FixedPass, uniform heat slows plain, verify, and draft together:
            // co-scale stale estimates UP only when `t_ms[0]` rises cleanly above `settled_plain_ms`
            // (+12% hysteresis avoids jitter ratcheting while keeping ratios accurate under heat).
            if self.cost_model != DraftCostModel::FixedPass
                || self.settled_plain_ms <= 0.0
                || cur_t0 <= self.settled_plain_ms * 1.12
            {
                return;
            }
            let s = (cur_t0 / self.settled_plain_ms).clamp(1.0, 1.50);
            self.settled_plain_ms = cur_t0;
            self.coscale_ref_plain_ms = cur_t0;
            for j in 1..=MAX_DRAFT_K {
                if self.t_count[j] > 0 {
                    self.t_ms[j] *= s;
                }
                if self.t_draft_k_count[j] > 0 {
                    self.t_draft_k_ms[j] *= s;
                }
            }
            if self.t_draft_count > 0 {
                self.t_draft_ms *= s;
            }
            return;
        }
        if self.coscale_ref_plain_ms <= 0.0 {
            self.coscale_ref_plain_ms = cur_t0;
            return;
        }
        let ratio = cur_t0 / self.coscale_ref_plain_ms;
        if (ratio - 1.0).abs() < 0.10 {
            return;
        }
        let s = ratio.clamp(0.70, 1.50);
        self.coscale_ref_plain_ms = cur_t0;
        for j in 1..=MAX_DRAFT_K {
            if self.t_count[j] > 0 && self.step_count.saturating_sub(self.last_seen_step[j]) >= 16 {
                self.t_ms[j] *= s;
            }
            if self.t_draft_k_count[j] > 0
                && self.step_count.saturating_sub(self.last_seen_step[j]) >= 16
            {
                self.t_draft_k_ms[j] *= s;
            }
        }
    }

    fn update_target_time(&mut self, idx: usize, ms: f64) -> f64 {
        if !ms.is_finite() || ms < 0.0 {
            return self.t_ms[idx];
        }
        let ms = ms.max(1e-4);
        self.last_seen_step[idx] = self.step_count;
        let est = self.t_ms[idx];
        let clamped = match self.t_count[idx] {
            0 => {
                self.t_ms[idx] = ms;
                ms
            }
            // The first runs of a batch size can include one-time setup, so keep the fastest.
            n if n < Self::TARGET_WARM_SAMPLES => {
                self.t_ms[idx] = est.min(ms);
                ms.min(est * Self::SPIKE_LIMIT)
            }
            // One stalled step (200 ms instead of 80 on a phone short of memory) must not rule a
            // length out for the rest of the answer. A lasting slowdown still gets through.
            _ => {
                let c = ms.min(est * Self::SPIKE_LIMIT);
                self.t_ms[idx] = (1.0 - Self::TIME_ALPHA) * est + Self::TIME_ALPHA * c;
                c
            }
        };
        self.t_count[idx] = self.t_count[idx].saturating_add(1);
        clamped
    }

    fn update_draft_time(&mut self, drafted_k: usize, draft_ms: f64) -> f64 {
        if !draft_ms.is_finite() || draft_ms < 0.0 || drafted_k == 0 {
            return 0.0;
        }
        let clamped = match self.cost_model {
            DraftCostModel::PerToken => {
                let per_tok_ms = draft_ms / (drafted_k as f64);
                let c_per_tok = if self.t_draft_count == 0 {
                    self.t_draft_ms = per_tok_ms;
                    per_tok_ms
                } else if self.t_draft_count < Self::DRAFT_WARM_SAMPLES {
                    // The first drafts page weights in from storage, so keep the fastest of them.
                    self.t_draft_ms = self.t_draft_ms.min(per_tok_ms);
                    per_tok_ms.min(self.t_draft_ms * Self::SPIKE_LIMIT)
                } else {
                    let c = per_tok_ms.min(self.t_draft_ms * Self::SPIKE_LIMIT);
                    self.t_draft_ms = (1.0 - Self::TIME_ALPHA) * self.t_draft_ms + Self::TIME_ALPHA * c;
                    c
                };
                c_per_tok * (drafted_k as f64)
            }
            DraftCostModel::FixedPass => {
                let kk = drafted_k.min(MAX_DRAFT_K);
                let prev_k = self.t_draft_k_ms[kk];
                let ck = match self.t_draft_k_count[kk] {
                    0 => {
                        self.t_draft_k_ms[kk] = draft_ms;
                        draft_ms
                    }
                    n if n < Self::TARGET_WARM_SAMPLES => {
                        self.t_draft_k_ms[kk] = prev_k.min(draft_ms);
                        draft_ms.min(prev_k * Self::SPIKE_LIMIT)
                    }
                    _ => {
                        let c = draft_ms.min(prev_k * Self::SPIKE_LIMIT);
                        self.t_draft_k_ms[kk] = (1.0 - Self::TIME_ALPHA) * prev_k + Self::TIME_ALPHA * c;
                        c
                    }
                };
                self.t_draft_k_count[kk] = self.t_draft_k_count[kk].saturating_add(1);
                if self.t_draft_count == 0 {
                    self.t_draft_ms = draft_ms;
                } else if self.t_draft_count < Self::TARGET_WARM_SAMPLES {
                    self.t_draft_ms = self.t_draft_ms.min(draft_ms);
                } else {
                    let c = draft_ms.min(self.t_draft_ms * Self::SPIKE_LIMIT);
                    self.t_draft_ms = (1.0 - Self::TIME_ALPHA) * self.t_draft_ms + Self::TIME_ALPHA * c;
                }
                ck
            }
        };
        self.t_draft_count = self.t_draft_count.saturating_add(1);
        clamped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic PRNG for policy simulations.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_f64(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
            (v as f64) / ((1u64 << 53) as f64)
        }
    }

    /// Simulate `steps` decode rounds against a latency table `[plain, B2, B3, B4]`, per-token
    /// draft time, and conditional acceptance probabilities `[q1, q2, q3]`.
    /// Returns histogram of chosen verified `k` (`[k0, k1, k2, k3]`) over the second half of steps.
    fn simulate(
        policy: &mut AdaptiveSpecPolicy,
        table_ms: [f64; 4],
        draft_ms_per_tok: f64,
        q_true: [f64; 3],
        steps: usize,
        seed: u64,
    ) -> [usize; 4] {
        let mut rng = Rng::new(seed);
        let mut counts = [0usize; 4];
        let half = steps / 2;

        for step in 0..steps {
            let plan = policy.choose_draft_k(3);
            if plan.k == 0 {
                policy.record_plain(table_ms[0]);
                if step >= half {
                    counts[0] += 1;
                }
                continue;
            }
            // Synthesize informative confidences correlated with true acceptance.
            let mut confs = Vec::with_capacity(plan.k);
            let mut accepted = 0usize;
            let mut still_ok = true;
            for j in 0..plan.k {
                let pass = rng.next_f64() < q_true[j];
                let c = if pass {
                    (q_true[j] + 0.15).min(0.95)
                } else {
                    (q_true[j] - 0.15).max(0.15)
                };
                confs.push(c as f32);
                if still_ok && pass {
                    accepted += 1;
                } else {
                    still_ok = false;
                }
            }
            let vk = policy.select_verify_k(plan, &confs);
            let d_ms = (plan.k as f64) * draft_ms_per_tok;
            if vk == 0 {
                policy.record_draft_then_plain(plan.k, d_ms, table_ms[0]);
                if step >= half {
                    counts[0] += 1;
                }
            } else {
                let acc_v = accepted.min(vk);
                policy.record_mtp_verify(
                    plan.k,
                    d_ms,
                    vk,
                    table_ms[vk],
                    acc_v,
                    &confs[..vk],
                    false,
                );
                if step >= half {
                    counts[vk] += 1;
                }
            }
        }
        counts
    }

    #[test]
    fn hexagon_e4b_selects_k2_as_best() {
        // Phone Hexagon E4B: 69 / 95 / 116 / 150 ms, Gemma 4 draft ~0.7 ms/tok.
        // Real E4B acceptance: P1=0.739, P2=0.552 (q2=0.747), P3=0.437 (q3=0.792).
        let mut pol = AdaptiveSpecPolicy::new();
        let counts = simulate(
            &mut pol,
            [69.0, 95.0, 116.0, 150.0],
            0.7,
            [0.739, 0.747, 0.792],
            240,
            101,
        );
        // K=2 must dominate steady-state decisions.
        assert!(
            counts[2] > counts[0] && counts[2] > counts[1] && counts[2] > counts[3],
            "expected K=2 to dominate Hexagon E4B, got {counts:?} (rates: {:?})",
            (0..4).map(|k| pol.expected_rate(k)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn adreno_qwen2b_unprofitable_settles_to_k0_with_rare_probes() {
        // Phone Adreno Qwen 2B: 26 / 43 / 72 / 92 ms, draft 3.0 ms/tok.
        // P1=0.764 -> K=1 gives 1.764/46 = 38.3 tok/s vs plain 1/26 = 38.5 tok/s -> does not pay.
        let mut pol = AdaptiveSpecPolicy::new();
        let counts = simulate(
            &mut pol,
            [26.0, 43.0, 72.0, 92.0],
            3.0,
            [0.72, 0.72, 0.72],
            300,
            202,
        );
        let total: usize = counts.iter().sum();
        assert!(
            counts[0] * 100 >= total * 90,
            "expected >=90% plain steps on unprofitable Adreno Qwen 2B, got {counts:?}"
        );
        // Must still probe occasionally (not zero probes forever, and never expensive K=3).
        let probes = counts[1] + counts[2] + counts[3];
        assert!(
            probes >= 1 && probes <= 12,
            "expected rare probes, got {probes} ({counts:?})"
        );
    }

    #[test]
    fn adreno_qwen2b_high_acceptance_picks_k1_not_k2_or_k3() {
        // Same Adreno Qwen 2B table (26/43/72/92), fast draft 1.5 ms/tok, high acceptance (0.90).
        // K=0: 38.5 tok/s, K=1: 1.90/44.5 = 42.7 tok/s, K=2: 2.71/75 = 36.1 tok/s -> K=1 wins!
        let mut pol = AdaptiveSpecPolicy::new();
        let counts = simulate(
            &mut pol,
            [26.0, 43.0, 72.0, 92.0],
            1.5,
            [0.90, 0.90, 0.90],
            240,
            303,
        );
        assert!(
            counts[1] > counts[0] && counts[1] > counts[2] && counts[1] > counts[3],
            "expected K=1 to dominate Adreno Qwen 2B at high acceptance, got {counts:?}"
        );
    }

    #[test]
    fn rtx3090_e4b_and_flat_cpu_select_high_k() {
        // RTX 3090 Gemma 4 E4B: 12.6 / 15.4 / 16.5 / 19.2 ms, draft 0.65 ms/tok.
        // K=2 (128.7 tok/s) and K=3 (129.0 tok/s) are within 0.2%, both >> plain (79.4 tok/s).
        let mut pol = AdaptiveSpecPolicy::new();
        let counts = simulate(
            &mut pol,
            [12.6, 15.4, 16.5, 19.2],
            0.65,
            [0.739, 0.747, 0.792],
            240,
            404,
        );
        let total: usize = counts.iter().sum();
        assert!(
            (counts[2] + counts[3]) * 100 >= total * 85,
            "expected K=2/3 to dominate RTX 3090 E4B, got {counts:?}"
        );

        // Flat-verify curve (e.g. bandwidth-bound CPU: 100 / 115 / 125 / 135 ms, draft 1.0 ms/tok):
        // K=3 clearly dominates K=2 (19.8 vs 18.0 tok/s).
        let mut pol_cpu = AdaptiveSpecPolicy::new();
        let c_cpu = simulate(
            &mut pol_cpu,
            [100.0, 115.0, 125.0, 135.0],
            1.0,
            [0.739, 0.747, 0.792],
            240,
            405,
        );
        assert!(
            c_cpu[3] > c_cpu[0] && c_cpu[3] > c_cpu[1] && c_cpu[3] > c_cpu[2],
            "expected K=3 to dominate flat-verify CPU curve, got {c_cpu:?}"
        );
    }

    #[test]
    fn thermal_shift_adapts_from_k2_to_k0_and_back() {
        let mut pol = AdaptiveSpecPolicy::new();
        // Phase 1: cool Hexagon E4B (69/95/116/150) -> K=2 dominates.
        let c1 = simulate(
            &mut pol,
            [69.0, 95.0, 116.0, 150.0],
            0.7,
            [0.74, 0.75, 0.78],
            200,
            505,
        );
        assert!(c1[2] > c1[0], "phase 1 should favor K=2: {c1:?}");

        // Phase 2: thermal throttle makes batched verify 3x plain -> must settle to K=0.
        let c2 = simulate(
            &mut pol,
            [60.0, 160.0, 220.0, 290.0],
            0.7,
            [0.74, 0.75, 0.78],
            300,
            506,
        );
        assert!(
            c2[0] > (c2[1] + c2[2] + c2[3]) * 5,
            "phase 2 throttled should settle to K=0: {c2:?}"
        );

        // Phase 3: device cools back down -> probes detect recovery and return to K=2.
        let c3 = simulate(
            &mut pol,
            [69.0, 95.0, 116.0, 150.0],
            0.7,
            [0.74, 0.75, 0.78],
            300,
            507,
        );
        assert!(
            c3[1] + c3[2] + c3[3] > c3[0],
            "phase 3 cooled should recover speculative drafting: {c3:?}"
        );
    }

    #[test]
    fn new_conversation_skips_warmup_but_still_adapts() {
        // Unprofitable model: the second conversation must not pay the warmup rounds again.
        let slow = [30.0, 60.0, 80.0, 100.0];
        let mut pol = AdaptiveSpecPolicy::new();
        simulate(&mut pol, slow, 9.0, [0.6, 0.6, 0.6], 60, 601);
        pol.start_conversation();
        for step in 0..48 {
            assert_eq!(pol.choose_draft_k(3).k, 0, "drafted again at step {step}");
            pol.record_plain(slow[0]);
        }

        // Profitable model after a conversation that never accepted anything: drafting comes back.
        let fast = [69.0, 95.0, 116.0, 150.0];
        let mut pol = AdaptiveSpecPolicy::new();
        simulate(&mut pol, fast, 0.7, [0.02, 0.02, 0.02], 120, 602);
        pol.start_conversation();
        let c = simulate(&mut pol, fast, 0.7, [0.80, 0.80, 0.80], 200, 603);
        assert!(c[1] + c[2] + c[3] > c[0], "drafting did not come back: {c:?}");
    }

    #[test]
    fn post_draft_confidence_trims_low_confidence_steps() {
        let mut pol = AdaptiveSpecPolicy::new();
        // Warm up Hexagon E4B timings.
        pol.record_plain(69.0);
        pol.record_mtp_verify(1, 0.7, 1, 95.0, 1, &[0.9], false);
        pol.record_mtp_verify(2, 1.4, 2, 116.0, 2, &[0.9, 0.85], false);
        pol.record_mtp_verify(3, 2.1, 3, 150.0, 2, &[0.9, 0.85, 0.3], false);

        let normal = DraftPlan { k: 3, is_probe: false };
        // Very low first confidence -> trim all the way down to K=0 (plain step).
        assert_eq!(pol.select_verify_k(normal, &[0.05, 0.05, 0.05]), 0);
        // High first two, low third -> trim from K=3 to K=2.
        assert_eq!(pol.select_verify_k(normal, &[0.95, 0.90, 0.10]), 2);
        // Probe step -> never trim away the probed K.
        let probe = DraftPlan { k: 3, is_probe: true };
        assert_eq!(pol.select_verify_k(probe, &[0.05, 0.05, 0.05]), 3);
    }

    struct SimResult {
        counts: [usize; MAX_DRAFT_K + 1],
        steady_counts: [usize; MAX_DRAFT_K + 1],
        total_toks: usize,
        total_ms: f64,
        steady_toks: usize,
        steady_ms: f64,
    }

    fn simulate_k8(
        policy: &mut AdaptiveSpecPolicy,
        max_k_arg: usize,
        table_ms: [f64; MAX_DRAFT_K + 1],
        draft_ms_per_tok: f64,
        q_true: [f64; MAX_DRAFT_K],
        informative_conf: bool,
        steps: usize,
        seed: u64,
    ) -> SimResult {
        let mut rng = Rng::new(seed);
        let mut counts = [0usize; MAX_DRAFT_K + 1];
        let mut steady_counts = [0usize; MAX_DRAFT_K + 1];
        let mut total_toks = 0usize;
        let mut total_ms = 0.0f64;
        let mut steady_toks = 0usize;
        let mut steady_ms = 0.0f64;
        let half = steps / 2;

        for step in 0..steps {
            // Draw MAX_DRAFT_K uniforms per step so different policies/fixed-K share identical draws.
            let mut draws = [0.0f64; MAX_DRAFT_K];
            for d in &mut draws {
                *d = rng.next_f64();
            }
            let plan = policy.choose_draft_k(max_k_arg);
            if plan.k == 0 {
                policy.record_plain(table_ms[0]);
                counts[0] += 1;
                total_toks += 1;
                total_ms += table_ms[0];
                if step >= half {
                    steady_counts[0] += 1;
                    steady_toks += 1;
                    steady_ms += table_ms[0];
                }
                continue;
            }
            let mut confs = Vec::with_capacity(plan.k);
            let mut accepted = 0usize;
            let mut still_ok = true;
            for j in 0..plan.k {
                let pass = draws[j] < q_true[j];
                let c = if informative_conf {
                    if pass {
                        (q_true[j] + 0.15).min(0.95)
                    } else {
                        (q_true[j] - 0.15).max(0.15)
                    }
                } else {
                    q_true[j]
                };
                confs.push(c as f32);
                if still_ok && pass {
                    accepted += 1;
                } else {
                    still_ok = false;
                }
            }
            let vk = policy.select_verify_k(plan, &confs);
            let d_ms = (plan.k as f64) * draft_ms_per_tok;
            if vk == 0 {
                policy.record_draft_then_plain(plan.k, d_ms, table_ms[0]);
                counts[0] += 1;
                total_toks += 1;
                total_ms += d_ms + table_ms[0];
                if step >= half {
                    steady_counts[0] += 1;
                    steady_toks += 1;
                    steady_ms += d_ms + table_ms[0];
                }
            } else {
                let acc_v = accepted.min(vk);
                policy.record_mtp_verify(
                    plan.k,
                    d_ms,
                    vk,
                    table_ms[vk],
                    acc_v,
                    &confs[..vk],
                    false,
                );
                counts[vk] += 1;
                let emitted = 1 + acc_v;
                let step_ms = d_ms + table_ms[vk];
                total_toks += emitted;
                total_ms += step_ms;
                if step >= half {
                    steady_counts[vk] += 1;
                    steady_toks += emitted;
                    steady_ms += step_ms;
                }
            }
        }
        SimResult {
            counts,
            steady_counts,
            total_toks,
            total_ms,
            steady_toks,
            steady_ms,
        }
    }

    fn best_fixed_rate(
        table_ms: [f64; MAX_DRAFT_K + 1],
        draft_ms_per_tok: f64,
        q_true: [f64; MAX_DRAFT_K],
    ) -> (usize, f64) {
        let mut best_k = 0usize;
        let mut best_r = 1.0 / table_ms[0];
        let mut p_joint = 1.0f64;
        let mut e_tok = 1.0f64;
        for k in 1..=MAX_DRAFT_K {
            p_joint *= q_true[k - 1];
            e_tok += p_joint;
            let r = e_tok / (table_ms[k] + (k as f64) * draft_ms_per_tok);
            if r > best_r {
                best_r = r;
                best_k = k;
            }
        }
        (best_k, best_r)
    }

    #[test]
    fn default_max_k_stays_three_even_when_caller_passes_seven() {
        let mut pol = AdaptiveSpecPolicy::new();
        assert_eq!(pol.max_k(), DEFAULT_MAX_DRAFT_K);
        let flat = [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0];
        let res = simulate_k8(&mut pol, 7, flat, 0.5, [0.90; 7], true, 240, 701);
        assert_eq!(res.counts[4..].iter().sum::<usize>(), 0, "default policy must never exceed K=3: {:?}", res.counts);
        assert!(res.steady_counts[3] > res.steady_counts[2], "expected K=3 to dominate: {:?}", res.steady_counts);
    }

    #[test]
    fn no_fixed_warmup_above_three_when_acceptance_too_low() {
        // Low acceptance where K=3 barely wins over K=2 on flat cost, but P(accept all 3) = 0.5^3 = 0.125
        // is far too low to justify probing K=4..7.
        let mut pol = AdaptiveSpecPolicy::with_max_k(7);
        let flat = [20.0, 20.5, 21.0, 21.5, 22.0, 22.5, 23.0, 23.5];
        let res = simulate_k8(&mut pol, 7, flat, 0.4, [0.50; 7], false, 200, 702);
        assert_eq!(
            res.counts[4..].iter().sum::<usize>(),
            0,
            "should not pay fixed warmup for K>3 when acceptance share is low: {:?}",
            res.counts
        );
    }

    fn simulate_fixed_k(
        k: usize,
        table_ms: [f64; MAX_DRAFT_K + 1],
        draft_ms_per_tok: f64,
        q_true: [f64; MAX_DRAFT_K],
        steps: usize,
        seed: u64,
    ) -> (f64, f64) {
        let mut rng = Rng::new(seed);
        let half = steps / 2;
        let mut total_toks = 0usize;
        let mut total_ms = 0.0f64;
        let mut steady_toks = 0usize;
        let mut steady_ms = 0.0f64;
        for step in 0..steps {
            let mut draws = [0.0f64; MAX_DRAFT_K];
            for d in &mut draws {
                *d = rng.next_f64();
            }
            let mut accepted = 0usize;
            for j in 0..k {
                if draws[j] < q_true[j] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let emitted = 1 + accepted;
            let step_ms = table_ms[k] + (k as f64) * draft_ms_per_tok;
            total_toks += emitted;
            total_ms += step_ms;
            if step >= half {
                steady_toks += emitted;
                steady_ms += step_ms;
            }
        }
        ((total_toks as f64) / total_ms, (steady_toks as f64) / steady_ms)
    }

    #[test]
    fn steep_verify_cost_above_4_settles_at_3_or_less_within_2pct() {
        // Case A: B=5..8 jumps sharply above B=4, so K=3 is the true optimum.
        // Test with uninformative confidences so the <2% bound cannot hide behind confidence trimming.
        let steep_k3 = [20.0, 22.0, 24.0, 26.0, 56.0, 90.0, 125.0, 160.0];
        let q_a = [0.85; 7];
        let draft_a = 0.5;
        let (opt_k_a, _) = best_fixed_rate(steep_k3, draft_a, q_a);
        assert_eq!(opt_k_a, 3);
        let (fixed_all_a, fixed_steady_a) = simulate_fixed_k(opt_k_a, steep_k3, draft_a, q_a, 600, 801);

        let mut pol_a = AdaptiveSpecPolicy::with_max_k(7);
        let res_a = simulate_k8(&mut pol_a, 7, steep_k3, draft_a, q_a, false, 600, 801);
        let steady_total_a: usize = res_a.steady_counts.iter().sum();
        let steady_le3_a: usize = res_a.steady_counts[..=3].iter().sum();
        assert!(
            steady_le3_a * 100 >= steady_total_a * 98,
            "expected policy to settle at K<=3 on steep curve A, got steady={:?} all={:?}",
            res_a.steady_counts,
            res_a.counts
        );
        assert_eq!(
            res_a.counts[5..].iter().sum::<usize>(),
            0,
            "must never probe K>=5 once K=4 fails: {:?}",
            res_a.counts
        );
        let pol_rate_a = (res_a.total_toks as f64) / res_a.total_ms;
        let steady_rate_a = (res_a.steady_toks as f64) / res_a.steady_ms;
        assert!(
            pol_rate_a >= fixed_all_a * 0.98,
            "full-run rate {pol_rate_a:.5} lost >2% vs best fixed K={opt_k_a} ({fixed_all_a:.5}); counts={:?}",
            res_a.counts
        );
        assert!(
            steady_rate_a >= fixed_steady_a * 0.98,
            "steady-state rate {steady_rate_a:.5} lost >2% vs best fixed K={opt_k_a} ({fixed_steady_a:.5}); steady={:?}",
            res_a.steady_counts
        );

        // Case B: real Hexagon E4B curve up to B=4 with steep growth above 4, where K=2 is best.
        // Must never even probe K=4..7 because K=3 is not the winner!
        let steep_k2 = [69.0, 95.0, 116.0, 150.0, 240.0, 340.0, 440.0, 540.0];
        let q_b = [0.739, 0.747, 0.792, 0.75, 0.75, 0.75, 0.75];
        let draft_b = 0.7;
        let (opt_k_b, _) = best_fixed_rate(steep_k2, draft_b, q_b);
        assert_eq!(opt_k_b, 2);
        let (fixed_all_b, fixed_steady_b) = simulate_fixed_k(opt_k_b, steep_k2, draft_b, q_b, 600, 802);

        let mut pol_b = AdaptiveSpecPolicy::with_max_k(7);
        let res_b = simulate_k8(&mut pol_b, 7, steep_k2, draft_b, q_b, true, 600, 802);
        assert_eq!(
            res_b.counts[4..].iter().sum::<usize>(),
            0,
            "must never probe K>=4 when K=2 is best: {:?}",
            res_b.counts
        );
        let pol_rate_b = (res_b.total_toks as f64) / res_b.total_ms;
        let steady_rate_b = (res_b.steady_toks as f64) / res_b.steady_ms;
        assert!(
            pol_rate_b >= fixed_all_b * 0.98,
            "full-run rate {pol_rate_b:.5} lost >2% vs best fixed K={opt_k_b} ({fixed_all_b:.5}); counts={:?}",
            res_b.counts
        );
        assert!(
            steady_rate_b >= fixed_steady_b * 0.98,
            "steady-state rate {steady_rate_b:.5} lost >2% vs best fixed K={opt_k_b} ({fixed_steady_b:.5}); steady={:?}",
            res_b.steady_counts
        );
    }

    #[test]
    fn nearly_flat_cost_high_acceptance_reaches_5_or_more() {
        // Nearly flat verify curve with cheap GPU drafting and high acceptance -> optimal K >= 5.
        let flat = [20.0, 20.8, 21.6, 22.3, 23.0, 23.6, 24.2, 24.8];
        let q_high = [0.88; 7];
        let draft_ms = 0.4;
        let (opt_k, _) = best_fixed_rate(flat, draft_ms, q_high);
        assert!(opt_k >= 5, "test fixture should have optimal K>=5, got {opt_k}");
        let (_, fixed_k3_steady) = simulate_fixed_k(3, flat, draft_ms, q_high, 400, 901);
        let (_, fixed_opt_steady) = simulate_fixed_k(opt_k, flat, draft_ms, q_high, 400, 901);

        let mut pol = AdaptiveSpecPolicy::with_max_k(7);
        let res = simulate_k8(&mut pol, 7, flat, draft_ms, q_high, true, 400, 901);
        let steady_total: usize = res.steady_counts.iter().sum();
        let steady_ge5: usize = res.steady_counts[5..].iter().sum();
        assert!(
            steady_ge5 * 100 >= steady_total * 70,
            "expected K>=5 to dominate steady state on nearly-flat high-acceptance curve, got steady={:?} all={:?} (rates: {:?})",
            res.steady_counts,
            res.counts,
            (0..=MAX_DRAFT_K).map(|k| pol.expected_rate(k)).collect::<Vec<_>>()
        );
        let steady_rate = (res.steady_toks as f64) / res.steady_ms;
        assert!(
            steady_rate > fixed_k3_steady,
            "expected K>=5 steady rate {steady_rate:.5} to beat fixed K=3 ({fixed_k3_steady:.5})"
        );
        assert!(
            steady_rate >= fixed_opt_steady * 0.96,
            "expected steady rate {steady_rate:.5} close to fixed opt K={opt_k} ({fixed_opt_steady:.5}); steady={:?}",
            res.steady_counts
        );
    }

    /// Timings from Qwen3.5-4B on an S24 Ultra: three stalls must not end 3-token drafts.
    #[test]
    fn isolated_stalls_do_not_shorten_drafts_but_lasting_slowdown_counts() {
        let run = |stall: bool| {
            let mut p = AdaptiveSpecPolicy::new();
            let cost = [54.0, 72.0, 80.0, 86.0];
            let mut ks = Vec::new();
            for i in 0..40 {
                let k = p.choose_draft_k(3).k;
                let ms = if stall && matches!(i, 8 | 11 | 14) { 230.0 } else { cost[k] };
                if k == 0 { p.record_plain(ms) } else { p.record_mtp_verify(k, 4.0 * k as f64, k, ms, k, &[0.9; 3][..k], false) }
                ks.push(k);
            }
            (p, ks)
        };
        let (mut p, ks) = run(true);
        assert_eq!(ks[15..], run(false).1[15..], "stalls changed the chosen lengths");
        assert!(ks[15..].iter().filter(|&&k| k == 3).count() >= 20, "{ks:?}");
        for _ in 0..20 { p.record_verify_time_only(3, 172.0); }
        assert!(p.target_ms(3) > 160.0, "lasting slowdown ignored: {}", p.target_ms(3));
    }

    #[test]
    fn fixed_pass_cost_model_reaches_high_k_and_falls_back_when_unprofitable() {
        // Case A: Fixed draft pass costs 12 ms (> plain 10 ms!) which would make PerToken settle
        // to K=0, but with FixedPass + flat verify curve + high acceptance, K=5..7 wins easily!
        let flat = [10.0, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0];
        let fixed_draft_ms = 12.0;
        let q_high = [0.90; 7];
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let mut rng = Rng::new(12345);
        let mut steady_counts = [0usize; 8];
        for step in 0..300 {
            let plan = pol.choose_draft_k(7);
            if plan.k == 0 {
                pol.record_plain(flat[0]);
                if step >= 150 {
                    steady_counts[0] += 1;
                }
                continue;
            }
            let mut acc = 0usize;
            let mut confs = Vec::with_capacity(plan.k);
            let mut ok = true;
            for j in 0..plan.k {
                let pass = rng.next_f64() < q_high[j];
                confs.push(if pass { 0.92 } else { 0.20 });
                if ok && pass {
                    acc += 1;
                } else {
                    ok = false;
                }
            }
            let vk = pol.select_verify_k(plan, &confs);
            if vk == 0 {
                pol.record_draft_then_plain(plan.k, fixed_draft_ms, flat[0]);
                if step >= 150 {
                    steady_counts[0] += 1;
                }
            } else {
                let a = acc.min(vk);
                pol.record_mtp_verify(plan.k, fixed_draft_ms, vk, flat[vk], a, &confs[..vk], false);
                if step >= 150 {
                    steady_counts[vk] += 1;
                }
            }
        }
        let steady_ge5: usize = steady_counts[5..].iter().sum();
        assert!(
            steady_ge5 >= 100,
            "FixedPass should climb to K>=5 even with fixed_draft_ms > t_plain; steady={steady_counts:?}"
        );

        // Case B: Fixed draft pass too expensive for observed acceptance -> settles to K=0 plain.
        let mut pol_bad =
            AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let mut rng_b = Rng::new(67890);
        let mut plain_steady = 0usize;
        for step in 0..300 {
            let plan = pol_bad.choose_draft_k(7);
            if plan.k == 0 {
                pol_bad.record_plain(10.0);
                if step >= 100 {
                    plain_steady += 1;
                }
                continue;
            }
            let mut acc = 0usize;
            let mut confs = Vec::with_capacity(plan.k);
            let mut ok = true;
            for _ in 0..plan.k {
                let pass = rng_b.next_f64() < 0.25;
                confs.push(0.25);
                if ok && pass {
                    acc += 1;
                } else {
                    ok = false;
                }
            }
            pol_bad.record_mtp_verify(plan.k, 35.0, plan.k, 14.0, acc, &confs, false);
        }
        assert!(
            plain_steady >= 190,
            "Unprofitable FixedPass must settle to plain decoding (got {plain_steady}/200 plain steps)"
        );
    }

    #[test]
    fn phone_dspark_prose_guard_stops_losing_drafts_and_caps_ngram() {
        // Real phone MiniCPM5-2B prose2 regime (b2.log):
        // plain = 33 ms, draft(k) = 20 + 5.5*k ms (36.5 ms at k=3), verify(B=1..8) = [33, 40, 44, 48, 85, 92, 98, 105],
        // prose acceptance ~0.60/0.55/0.55 (~1.3 acc/round -> 2.3 tok in 84 ms = 36.5 ms/tok > 33 ms/tok!).
        let verify_ms = [33.0, 40.0, 44.0, 48.0, 85.0, 92.0, 98.0, 105.0];
        let q_prose = [0.60, 0.55, 0.55, 0.50, 0.50, 0.50, 0.50];
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let mut rng = Rng::new(424242);
        let mut emitted = 0usize;
        let mut total_ms = 0.0f64;
        let mut mtp_rounds = 0usize;
        while emitted < 160 {
            let plan = pol.choose_draft_k(7);
            if plan.k == 0 {
                pol.record_plain(verify_ms[0]);
                emitted += 1;
                total_ms += verify_ms[0];
                continue;
            }
            mtp_rounds += 1;
            let d_ms = 20.0 + 5.5 * (plan.k as f64);
            let mut acc = 0usize;
            let mut confs = Vec::with_capacity(plan.k);
            let mut ok = true;
            for j in 0..plan.k {
                let pass = rng.next_f64() < q_prose[j];
                confs.push(if pass { 0.80 } else { 0.35 });
                if ok && pass { acc += 1; } else { ok = false; }
            }
            let vk = pol.select_verify_k(plan, &confs);
            if vk == 0 {
                pol.record_draft_then_plain(plan.k, d_ms, verify_ms[0]);
                emitted += 1;
                total_ms += d_ms + verify_ms[0];
            } else {
                let a = acc.min(vk);
                pol.record_mtp_verify(plan.k, d_ms, vk, verify_ms[vk], a, &confs[..vk], false);
                emitted += 1 + a;
                total_ms += d_ms + verify_ms[vk];
            }
        }
        let plain_baseline_ms = (emitted as f64) * verify_ms[0];
        assert!(pol.is_drafting_stopped(), "expected guard to stop losing phone DSpark (mtp_rounds={mtp_rounds})");
        assert!(mtp_rounds <= 12, "expected fast stop within <=12 rounds, got {mtp_rounds}");
        assert!(
            total_ms <= plain_baseline_ms * 1.05,
            "net time {total_ms:.1} ms regressed >5% vs plain {plain_baseline_ms:.1} ms (mtp_rounds={mtp_rounds})"
        );

        // N-gram max_k: steep B=5..8 curve must stay capped at 3; flat curve unlocks 7.
        pol.record_verify_time_only(3, 45.0);
        pol.record_verify_time_only(7, 95.0);
        assert_eq!(pol.ngram_max_k(7), 3, "steep Adreno verify must keep N-gram at K<=3");

        let mut pol_flat = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        pol_flat.record_verify_time_only(3, 8.0);
        pol_flat.record_verify_time_only(7, 8.8);
        assert_eq!(pol_flat.ngram_max_k(7), 7, "flat RTX verify should unlock N-gram K=7");
    }

    /// Helper for FixedPass synthetic simulations with realistic cost steps, jitter, spikes, and heat drift.
    fn simulate_fixed_pass_scenario(
        policy: &mut AdaptiveSpecPolicy,
        base_target_ms: [f64; 8],
        base_draft_ms: [f64; 8], // index = k (1..=7)
        q_true: [f64; 7],
        target_tokens: usize,
        spike_every: usize,
        spike_mult: f64,
        heat_end_mult: f64,
        seed: u64,
    ) -> (usize, f64, f64, [usize; 8]) {
        let mut rng = Rng::new(seed);
        let mut emitted = 0usize;
        let mut total_ms = 0.0f64;
        let mut plain_ref_ms = 0.0f64;
        let mut hist = [0usize; 8];
        let mut round = 0usize;

        while emitted < target_tokens {
            let prog = (emitted as f64) / (target_tokens.max(1) as f64);
            let heat = 1.0 + (heat_end_mult - 1.0) * prog;
            let jitter_t = 0.95 + 0.10 * rng.next_f64();
            let jitter_d = 0.95 + 0.10 * rng.next_f64();
            let spike = if spike_every > 0 && round > 0 && round % spike_every == 0 {
                spike_mult
            } else {
                1.0
            };
            round += 1;

            let rem = target_tokens - emitted;
            let room = MAX_DRAFT_K.min(rem);
            let plan = policy.choose_draft_k(room);
            if plan.k == 0 {
                let p_ms = base_target_ms[0] * heat * jitter_t * spike;
                policy.record_plain(p_ms);
                total_ms += p_ms;
                plain_ref_ms += p_ms;
                emitted += 1;
                hist[0] += 1;
                continue;
            }
            let mut acc = 0usize;
            let mut confs = Vec::with_capacity(plan.k);
            let mut ok = true;
            for j in 0..plan.k {
                let pass = rng.next_f64() < q_true[j];
                confs.push(if pass {
                    (q_true[j] + 0.18).min(0.97) as f32
                } else {
                    (q_true[j] - 0.22).max(0.10) as f32
                });
                if ok && pass {
                    acc += 1;
                } else {
                    ok = false;
                }
            }
            let vk = policy.select_verify_k(plan, &confs);
            let d_ms = base_draft_ms[plan.k] * heat * jitter_d;
            if vk == 0 {
                let p_ms = base_target_ms[0] * heat * jitter_t * spike;
                policy.record_draft_then_plain(plan.k, d_ms, p_ms);
                total_ms += d_ms + p_ms;
                plain_ref_ms += base_target_ms[0] * heat * jitter_t * spike;
                emitted += 1;
                hist[0] += 1;
            } else {
                let a = acc.min(vk);
                let step_emit = (1 + a).min(rem);
                let v_ms = base_target_ms[vk] * heat * jitter_t * spike;
                policy.record_mtp_verify(plan.k, d_ms, vk, v_ms, a, &confs[..vk], false);
                total_ms += d_ms + v_ms;
                let plain_spike = if spike_every > 0 {
                    1.0 + (spike_mult - 1.0) / (spike_every as f64)
                } else {
                    1.0
                };
                plain_ref_ms += (step_emit as f64) * base_target_ms[0] * heat * plain_spike;
                emitted += step_emit;
                hist[vk] += 1;
            }
        }
        (emitted, total_ms, plain_ref_ms, hist)
    }

    #[test]
    fn cost_step_reaches_k7_on_code_like_acceptance() {
        // Stepped target verify table (B=5..8 share an 8-row kernel -> step at B=5, flat 5..8).
        let target = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];
        let draft = [0.0, 16.5, 16.75, 17.0, 18.0, 19.0, 20.0, 21.0];
        let q_code = [0.86; 7];
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let (_, total_ms, plain_ms, hist) =
            simulate_fixed_pass_scenario(&mut pol, target, draft, q_code, 300, 0, 1.0, 1.0, 1101);
        assert!(
            hist[7] >= 15,
            "expected policy to cross B=5 cost step and use K=7 on code-like acceptance, got hist={hist:?}"
        );
        let speedup = plain_ms / total_ms;
        assert!(
            speedup >= 1.50,
            "expected >=1.50x speedup on code-like acceptance, got {speedup:.2}x (hist={hist:?})"
        );
    }

    #[test]
    fn prose_like_acceptance_settles_without_losing() {
        let target = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];
        let draft = [0.0, 16.5, 16.75, 17.0, 18.0, 19.0, 20.0, 21.0];
        // Borderline-good prose (q ~ 0.66 -> E[3]=2.38 tok/rnd, matching LFM3 sailing prose):
        // across 10 seeds, must beat plain on average and never lose >2% on any seed.
        let (mut sum_tot_g, mut sum_pln_g) = (0.0f64, 0.0f64);
        for s in 0..10u64 {
            let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
            let (_, tot, pln, hist) = simulate_fixed_pass_scenario(
                &mut pol,
                target,
                draft,
                [0.66; 7],
                300,
                0,
                1.0,
                1.0,
                (2201 + s).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            assert!(
                tot <= pln * 1.03,
                "seed {s}: borderline prose lost >3% vs plain: tot={tot:.1} vs plain={pln:.1} hist={hist:?}"
            );
            sum_tot_g += tot;
            sum_pln_g += pln;
        }
        assert!(
            sum_tot_g < sum_pln_g,
            "borderline prose mean should beat plain: tot={sum_tot_g:.1} vs plain={sum_pln_g:.1}"
        );

        // Hard low-acceptance prose (q ~ 0.45 -> drafting loses to plain; must pause cleanly)
        let mut pol_hard = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let (_, tot_h, pln_h, hist_h) = simulate_fixed_pass_scenario(
            &mut pol_hard,
            target,
            draft,
            [0.45; 7],
            300,
            0,
            1.0,
            1.0,
            2202u64.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        assert!(
            pol_hard.is_paused(),
            "hard prose where drafting loses should pause, hist={hist_h:?}"
        );
        assert!(
            tot_h <= pln_h * 1.025,
            "hard prose regressed >2.5% vs plain: tot={tot_h:.1} vs plain={pln_h:.1} hist={hist_h:?}"
        );
    }

    #[test]
    fn pause_recovers_mid_turn_and_on_new_turn() {
        let target = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];
        let draft = [0.0, 16.5, 16.75, 17.0, 18.0, 19.0, 20.0, 21.0];
        // Phase 1: un-draftable text triggers pause
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let (_, _, _, hist1) =
            simulate_fixed_pass_scenario(&mut pol, target, draft, [0.15; 7], 120, 0, 1.0, 1.0, 3301);
        assert!(pol.is_paused(), "expected pause during phase 1: {hist1:?}");

        // Phase 2 (same turn): text switches to high-acceptance code -> periodic probe recovers!
        let (_, tot2, pln2, hist2) =
            simulate_fixed_pass_scenario(&mut pol, target, draft, [0.88; 7], 300, 0, 1.0, 1.0, 3302);
        let active2: usize = hist2[1..].iter().sum();
        assert!(
            !pol.is_paused() && active2 >= 20,
            "expected mid-turn recovery from pause when acceptance improves, got hist2={hist2:?}"
        );
        assert!(
            pln2 / tot2 >= 1.35,
            "expected strong speedup after mid-turn recovery, got {:.2}x (hist2={hist2:?})",
            pln2 / tot2
        );

        // Phase 3: pause again, then call on_new_turn() -> recovers immediately on Turn 2!
        let mut pol2 = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        simulate_fixed_pass_scenario(&mut pol2, target, draft, [0.10; 7], 120, 0, 1.0, 1.0, 3303);
        assert!(pol2.is_paused(), "expected pause before Turn 2");
        pol2.on_new_turn();
        assert!(!pol2.is_paused(), "on_new_turn should unpause for Turn 2");
        let plan = pol2.choose_draft_k(7);
        assert!(plan.k > 0, "Turn 2 should resume drafting immediately, got {plan:?}");
    }

    #[test]
    fn isolated_spikes_do_not_stop_fixed_pass_drafting() {
        let target = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];
        let draft = [0.0, 16.5, 16.75, 17.0, 18.0, 19.0, 20.0, 21.0];
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        // 6x spikes every 12 rounds on code-like acceptance must NOT pause drafting!
        let (_, tot, pln, hist) =
            simulate_fixed_pass_scenario(&mut pol, target, draft, [0.85; 7], 300, 12, 6.0, 1.0, 4401);
        assert!(
            !pol.is_paused(),
            "6x isolated spikes must not pause profitable drafting, hist={hist:?}"
        );
        assert!(
            hist[7] >= 10 && pln / tot >= 1.35,
            "expected K=7 and strong speedup despite 6x spikes, got {:.2}x hist={hist:?}",
            pln / tot
        );
    }

    #[test]
    fn bounded_probing_loss_on_zero_acceptance_text() {
        let target = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];
        let draft = [0.0, 16.5, 16.75, 17.0, 18.0, 19.0, 20.0, 21.0];
        for &len in &[256usize, 1024usize] {
            let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
            let (_, tot, pln, hist) =
                simulate_fixed_pass_scenario(&mut pol, target, draft, [0.0; 7], len, 0, 1.0, 1.0, 5501);
            let loss_pct = 100.0 * (tot - pln) / pln;
            assert!(
                loss_pct <= 2.0,
                "zero-acceptance probing+warmup loss {loss_pct:.2}% exceeded 2.0% over {len} tokens (hist={hist:?})"
            );
        }
    }

    #[test]
    fn heat_drift_preserves_speedup_and_pause_stability() {
        let target = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];
        let draft = [0.0, 16.5, 16.75, 17.0, 18.0, 19.0, 20.0, 21.0];
        // Uniform 1x -> 2x heat drift on code-like text keeps drafting active and fast.
        let mut pol_code = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let (_, tot_c, pln_c, hist_c) =
            simulate_fixed_pass_scenario(&mut pol_code, target, draft, [0.86; 7], 300, 25, 4.0, 2.0, 6601);
        assert!(
            !pol_code.is_paused() && pln_c / tot_c >= 1.45,
            "uniform 2x heat drift must not kill code drafting: {:.2}x hist={hist_c:?}",
            pln_c / tot_c
        );

        // Uniform 1x -> 2x heat drift on zero-acceptance text must NOT falsely unpause!
        let mut pol_zero = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let (_, tot_z, pln_z, hist_z) =
            simulate_fixed_pass_scenario(&mut pol_zero, target, draft, [0.0; 7], 300, 0, 1.0, 2.0, 6602);
        let loss_pct = 100.0 * (tot_z - pln_z) / pln_z;
        assert!(
            pol_zero.is_paused() && loss_pct <= 2.0,
            "uniform 2x heat drift falsely unpaused zero-acceptance text: loss={loss_pct:.2}% hist={hist_z:?}"
        );
    }

    #[test]
    fn ngram_gating_yields_to_dspark_when_losing_and_wins_when_accurate() {
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        pol.record_plain(24.1);
        pol.record_mtp_verify(3, 17.0, 3, 33.7, 3, &[0.95, 0.95, 0.95], false);
        pol.record_mtp_verify(7, 21.0, 7, 45.3, 6, &[0.95; 7], false);

        // Bad N-gram misses twice -> must yield to DSpark / plain.
        pol.record_ngram_verify(3, 33.7, 0, false);
        pol.record_ngram_verify(3, 33.7, 0, false);
        assert_eq!(
            pol.select_ngram_k(3, true),
            0,
            "losing N-gram should yield when DSpark beats it"
        );

        // High-accuracy N-gram (e.g. quoting a document) on a fresh conversation beats DSpark at K=7!
        let mut pol_q = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        pol_q.record_plain(24.1);
        pol_q.record_mtp_verify(3, 17.0, 3, 33.7, 2, &[0.8, 0.8, 0.8], false);
        pol_q.record_mtp_verify(7, 21.0, 7, 45.3, 5, &[0.85; 7], false);
        pol_q.record_ngram_verify(3, 33.7, 3, false);
        pol_q.record_ngram_verify(7, 45.3, 7, false);
        assert_eq!(
            pol_q.select_ngram_k(7, true),
            7,
            "free accurate N-gram should win at K=7 over DSpark"
        );
    }

    #[test]
    fn one_inflated_timing_does_not_lock_out_accurate_ngram() {
        // True cost of k drafts is 1 + 0.5k plain steps, so accurate copying wins. The machine was
        // busy while drafting timed each length once, and drafting then paused, so only N-gram
        // rounds can measure those lengths again.
        let true_ms = |k: usize| 100.0 + 50.0 * k as f64;
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(3, DraftCostModel::PerToken);
        pol.record_plain(100.0);
        for k in [3usize, 2, 1] {
            pol.record_mtp_verify(k, 60.0, k, true_ms(k) * 1.9, 0, &[0.5; 3][..k], false);
        }
        let mut rounds = 0;
        for _ in 0..40 {
            let k = pol.select_ngram_k(3, true);
            if k > 0 {
                pol.record_ngram_verify(k, true_ms(k), k, false);
                rounds += 1;
            } else {
                pol.record_plain(100.0);
            }
        }
        assert!(rounds >= 35, "accurate N-gram locked out: {rounds}/40 rounds");

        // The same after a longer slow spell: refused while the timings are fresh, tried again once
        // they are old.
        for k in [1usize, 2, 3] {
            for _ in 0..12 {
                pol.record_ngram_verify(k, true_ms(k) * 1.9, k, false);
            }
        }
        assert_eq!(pol.select_ngram_k(3, true), 0, "really slow verify must be refused");
        for _ in 0..AdaptiveSpecPolicy::NGRAM_PROBE_STALE_STEPS {
            pol.record_plain(100.0);
        }
        assert!(pol.select_ngram_k(3, true) > 0, "old timings must be measured again");
    }

    #[test]
    fn ngram_reprobing_is_rare_when_verify_is_really_too_slow() {
        // k = 3 really costs 4.2 plain steps: even perfect copying loses.
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(3, DraftCostModel::PerToken);
        pol.record_plain(100.0);
        let mut rounds = 0;
        for _ in 0..500 {
            let k = pol.select_ngram_k(3, true);
            if k > 0 {
                pol.record_ngram_verify(k, 105.0 * (k as f64 + 1.0), k, false);
                rounds += 1;
            } else {
                pol.record_plain(100.0);
            }
        }
        assert!(rounds <= 30, "{rounds} losing N-gram rounds in 500 steps");
    }
}
