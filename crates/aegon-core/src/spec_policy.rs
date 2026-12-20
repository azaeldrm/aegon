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
    /// Direct decaying-window observations of actual wall-clock MTP round cost (`flush+draft+verify+sync`)
    /// and actual emitted tokens (`1 + accepted`), plus unfiltered plain step EWMA, so the policy
    /// stops drafting whenever measured cost/token loses to plain decoding regardless of model bias.
    obs_mtp_ms: f64,
    obs_mtp_toks: f64,
    obs_mtp_rounds: u32,
    obs_plain_ms: f64,
    mtp_stop_strikes: u32,
    stopped_for_conversation: bool,
    /// Conditional acceptance probability `P(accept j | accepted 0..j)` for `j in 0..7`.
    q_acc: [f64; MAX_DRAFT_K],
    /// Observations per conditional slot `j`.
    q_count: [u32; MAX_DRAFT_K],
    /// Running calibration between drafter `top1_prob` and actual acceptance.
    ewma_conf_pred: f64,
    ewma_conf_obs: f64,
    conf_samples: u32,
    /// Total decode steps accounted for by this policy.
    step_count: u64,
    /// Last `step_count` at which `B = idx + 1` was measured.
    last_seen_step: [u64; MAX_DRAFT_K + 1],
    /// Consecutive plain steps while settled at `K = 0`.
    plain_streak: u32,
    /// Steps between cheap probes while settled at `K = 0` (`16 -> 32 -> 64`, or `64 -> 128` when clearly unprofitable).
    probe_interval: u32,
    /// Snapshot of `t_ms[0]` when settling to `K = 0`, used to detect thermal drift immediately.
    settled_plain_ms: f64,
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
    /// Largest single target timing that counts, relative to the running estimate.
    const SPIKE_LIMIT: f64 = 1.25;
    /// Modest acceptance guess until real acceptance is observed.
    const ACC_PRIOR: [f64; MAX_DRAFT_K] = [0.65, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70];
    /// Weight of the acceptance prior, in observations, so one early miss cannot end drafting.
    const ACC_PRIOR_WEIGHT: f64 = 3.0;
    const INITIAL_PROBE_INTERVAL: u32 = 16;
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
    /// Decaying window factor (~6-7 rounds) for direct measured MTP ms/token vs plain ms/token guard.
    const OBS_DECAY: f64 = 0.85;
    /// Minimum completed MTP rounds before the direct measured cost/token guard may halt drafting.
    const OBS_GUARD_MIN_ROUNDS: u32 = 5;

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
            obs_mtp_ms: 0.0,
            obs_mtp_toks: 0.0,
            obs_mtp_rounds: 0,
            obs_plain_ms: 0.0,
            mtp_stop_strikes: 0,
            stopped_for_conversation: false,
            q_acc: Self::ACC_PRIOR,
            q_count: [0; MAX_DRAFT_K],
            ewma_conf_pred: 0.70,
            ewma_conf_obs: 0.70,
            conf_samples: 0,
            step_count: 0,
            last_seen_step: [0; MAX_DRAFT_K + 1],
            plain_streak: 0,
            probe_interval: Self::INITIAL_PROBE_INTERVAL,
            settled_plain_ms: 0.0,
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

    /// True when the policy has determined drafting does not pay on this conversation and has
    /// stopped drafting (allowing callers to skip drafter aux-hidden syncing on plain steps).
    #[inline]
    pub fn is_drafting_stopped(&self) -> bool {
        self.stopped_for_conversation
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
            e_tok / self.t_ms[k].max(1e-4)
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
        }
        self.plain_streak = 0;
        self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
        self.settled_plain_ms = 0.0;
        self.obs_mtp_ms = 0.0;
        self.obs_mtp_toks = 0.0;
        self.obs_mtp_rounds = 0;
        self.mtp_stop_strikes = 0;
        self.stopped_for_conversation = false;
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
    #[inline]
    pub fn unconditional_probs(&self) -> [f64; MAX_DRAFT_K] {
        let mut p = [0.0f64; MAX_DRAFT_K];
        let mut acc = 1.0;
        for j in 0..MAX_DRAFT_K {
            acc *= self.q_acc[j];
            p[j] = acc;
        }
        p
    }

    /// Expected tokens per ms for `k in 0..=7` given current timing & acceptance estimates.
    pub fn expected_rate(&self, k: usize) -> f64 {
        let k = k.min(MAX_DRAFT_K);
        let t_target = self.t_ms[k];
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

    /// True when probing an unmeasured `best_k + 1` (for `best_k >= 3`) is plausibly worthwhile
    /// based on observed acceptance at position `best_k` and flat-verify optimistic cost.
    fn should_try_longer(&self, best_k: usize, best_rate: f64) -> bool {
        if best_k == 0 || best_k >= self.max_k {
            return false;
        }
        let pos = best_k - 1;
        if self.q_count[pos] < Self::EXTEND_MIN_SAMPLES {
            return false;
        }
        let p = self.unconditional_probs();
        let p_k = p[pos];
        if p_k < Self::EXTEND_MIN_ACCEPT_SHARE {
            return false;
        }
        let mut e_best = 1.0;
        for &pj in &p[..best_k] {
            e_best += pj;
        }
        let dp = p_k * self.q_acc[pos];
        let c_opt = self.t_ms[best_k] + self.draft_cost_ms(best_k + 1);
        let opt_rate = (e_best + dp) / c_opt.max(1e-4);
        opt_rate > best_rate * Self::GAIN_MARGIN
    }

    /// Choose how many tokens (`0..=max_k`) to draft on the upcoming step.
    pub fn choose_draft_k(&mut self, max_k: usize) -> DraftPlan {
        let cap = max_k.min(self.max_k);
        if cap == 0 || self.stopped_for_conversation {
            return DraftPlan { k: 0, is_probe: false };
        }

        // 1. Warmup: measure B=1 (plain), then B=2, B=3, B=4 once each so we never rely on
        //    hard-coded timings and can discover concave verify cost curves.
        //    Lengths above 3 pay no fixed warmup; they are probed lazily from Step 4 only when
        //    their predecessor is best and its accepted share makes extending plausibly worthwhile.
        //    Skip warming up K >= 2 when draft time alone makes every k >= 1 mathematically
        //    unable to beat plain decode.
        let warmup_cap = cap.min(DEFAULT_MAX_DRAFT_K);
        for k in 0..=warmup_cap {
            if self.t_count[k] == 0 {
                let draft_too_slow = match self.cost_model {
                    DraftCostModel::PerToken => self.t_draft_ms >= self.t_ms[0],
                    DraftCostModel::FixedPass => {
                        self.draft_cost_ms(k) >= (cap as f64) * self.t_ms[0]
                    }
                };
                if k >= 2
                    && self.t_count[0] > 0
                    && self.t_draft_count >= Self::DRAFT_WARM_SAMPLES
                    && draft_too_slow
                {
                    break;
                }
                return DraftPlan { k, is_probe: true };
            }
        }

        // 2. Evaluate steady-state expected tokens/ms across K = 0..=cap.
        let r0 = self.expected_rate(0);
        let mut best_k = 0usize;
        let mut best_rate = r0;
        let mut best_nz_k = 1usize;
        let mut best_nz_rate = -1.0f64;
        let mut best_max_possible = 0.0f64;

        for k in 1..=cap {
            if self.t_count[k] == 0 {
                continue;
            }
            let rk = self.expected_rate(k);
            let max_rk = ((1 + k) as f64)
                / (self.t_ms[k] + self.draft_cost_ms(k)).max(1e-4);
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

        // 2b. Direct measured cost/token guard: compare actual wall-clock ms/emitted-token with
        //     drafting (including flush + draft + verify + sync and any draft-then-plain fallbacks)
        //     against plain ms/token. Stops drafting when actual throughput does not beat plain,
        //     even if optimistic priors or per-position estimates still expect a small win.
        if self.t_count[0] > 0 && self.obs_mtp_rounds >= Self::OBS_GUARD_MIN_ROUNDS && self.obs_mtp_toks > 0.0 {
            let ref_plain_ms = if self.obs_plain_ms > 0.0 {
                self.obs_plain_ms
            } else {
                self.t_ms[0]
            };
            let measured_mtp_ms_per_tok = self.obs_mtp_ms / self.obs_mtp_toks;
            if measured_mtp_ms_per_tok >= ref_plain_ms / Self::GAIN_MARGIN {
                best_k = 0;
                self.mtp_stop_strikes = self.mtp_stop_strikes.saturating_add(1);
                let decisive_loss = measured_mtp_ms_per_tok > ref_plain_ms * 1.02;
                if self.cost_model == DraftCostModel::FixedPass
                    && (decisive_loss || self.mtp_stop_strikes >= 2)
                {
                    self.stopped_for_conversation = true;
                    return DraftPlan { k: 0, is_probe: false };
                }
                self.obs_mtp_ms = 0.0;
                self.obs_mtp_toks = 0.0;
                self.obs_mtp_rounds = 0;
            }
        }

        // 3. Settled at K=0: stay plain, issuing only rare cheap probes with exponential backoff.
        if best_k == 0 {
            let cost_impossible = best_max_possible < r0 * Self::GAIN_MARGIN;
            if self.cost_model == DraftCostModel::FixedPass && self.obs_mtp_rounds >= 3 && self.obs_mtp_toks > 0.0 {
                let ref_plain_ms = if self.obs_plain_ms > 0.0 {
                    self.obs_plain_ms
                } else {
                    self.t_ms[0]
                };
                let measured_mtp_ms_per_tok = self.obs_mtp_ms / self.obs_mtp_toks;
                if cost_impossible || measured_mtp_ms_per_tok > ref_plain_ms * 1.02 {
                    self.stopped_for_conversation = true;
                    return DraftPlan { k: 0, is_probe: false };
                }
            }
            if self.settled_plain_ms <= 0.0 {
                self.settled_plain_ms = self.t_ms[0];
                if cost_impossible {
                    self.probe_interval = self
                        .probe_interval
                        .max(Self::COST_IMPOSSIBLE_PROBE_INTERVAL);
                } else if best_nz_rate < r0 * 0.85 {
                    self.probe_interval = self.probe_interval.max(Self::FAR_PROBE_INTERVAL);
                }
            } else if (self.t_ms[0] - self.settled_plain_ms).abs() > self.settled_plain_ms * 0.15 {
                // Plain latency shifted noticeably (thermal drift): probe promptly.
                self.settled_plain_ms = self.t_ms[0];
                self.plain_streak = 0;
                self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
                return DraftPlan {
                    k: 1.min(cap),
                    is_probe: true,
                };
            }
            self.plain_streak += 1;
            if self.plain_streak >= self.probe_interval {
                self.plain_streak = 0;
                if cost_impossible {
                    self.probe_interval = Self::COST_IMPOSSIBLE_PROBE_INTERVAL;
                } else {
                    let base_next = if best_nz_rate < r0 * 0.85 {
                        self.probe_interval.max(Self::FAR_PROBE_INTERVAL)
                    } else {
                        self.probe_interval
                    };
                    self.probe_interval = (base_next * 2).min(Self::MAX_PROBE_INTERVAL);
                }
                // Prefer K=1 as the cheapest probe unless a larger K is substantially closer
                // to breaking even (concave verify curve).
                let r1 = self.expected_rate(1);
                let probe_k = if best_nz_k > 1 && best_nz_rate > r1 * 1.05 {
                    best_nz_k
                } else {
                    1
                };
                return DraftPlan {
                    k: probe_k.min(cap),
                    is_probe: true,
                };
            }
            return DraftPlan { k: 0, is_probe: false };
        }

        // 4. Active drafting: reset backoff and occasionally refresh stale plain / neighbor costs
        //    to adapt cleanly to thermal throttling or cooling.
        self.plain_streak = 0;
        self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
        self.settled_plain_ms = 0.0;

        if self.step_count.saturating_sub(self.last_seen_step[0]) >= Self::PLAIN_REFRESH_STEPS {
            return DraftPlan { k: 0, is_probe: true };
        }
        if best_k < cap {
            let next_k = best_k + 1;
            if self.t_count[next_k] == 0 {
                if self.should_try_longer(best_k, best_rate) {
                    return DraftPlan {
                        k: next_k,
                        is_probe: true,
                    };
                }
            } else {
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
        if best_k > 1
            && self.t_count[best_k - 1] > 0
            && self.step_count.saturating_sub(self.last_seen_step[best_k - 1])
                >= Self::NEIGHBOR_REFRESH_STEPS
        {
            return DraftPlan {
                k: best_k - 1,
                is_probe: true,
            };
        }

        DraftPlan {
            k: best_k,
            is_probe: false,
        }
    }

    /// Post-draft refinement: given the drafted per-token confidences (`top1_prob in [0, 1]`),
    /// choose how many of those drafts (`0..=confidences.len()`) to actually verify.
    ///
    /// Returns `0` if even `B=2` loses to a plain step on this low-confidence position.
    /// Preserves `confidences.len()` on warmup/probe steps so the target timing is measured.
    pub fn select_verify_k(&self, plan: DraftPlan, confidences: &[f32]) -> usize {
        let m = confidences.len().min(self.max_k);
        if m == 0 {
            return 0;
        }
        if plan.is_probe || self.t_count[0] == 0 {
            return m;
        }
        for k in 1..=m {
            if self.t_count[k] == 0 {
                return m;
            }
        }

        // Odds-scaling calibration maps mean pred -> mean obs while keeping high confidences
        // (e.g. 0.99) near 1.0 rather than artificially capping them.
        let obs = self.ewma_conf_obs.clamp(0.05, 0.95);
        let pred = self.ewma_conf_pred.clamp(0.05, 0.95);
        let odds_scale = ((obs / (1.0 - obs)) / (pred / (1.0 - pred))).clamp(0.15, 4.0);
        let r0 = 1.0 / self.t_ms[0].max(1e-4);
        let mut best_k = 0usize;
        let mut best_rate = r0;
        let mut p_joint = 1.0f64;
        let mut e_tok = 1.0f64;

        for j in 0..m {
            let c = (confidences[j] as f64).clamp(0.0, 1.0);
            let p_conf = if c <= 0.0 {
                0.0
            } else if c >= 1.0 {
                0.98
            } else {
                let num = c * odds_scale;
                (num / (num + (1.0 - c))).clamp(0.0, 0.98)
            };
            // Blend calibrated confidence with empirical conditional acceptance for stability.
            let w_conf = if self.conf_samples >= 6 { 0.80 } else { 0.50 };
            let p_cond = (w_conf * p_conf + (1.0 - w_conf) * self.q_acc[j]).clamp(0.0, 0.98);
            p_joint *= p_cond;
            e_tok += p_joint;
            let k = j + 1;
            let rk = e_tok / self.t_ms[k].max(1e-4);
            if rk > best_rate {
                best_rate = rk;
                best_k = k;
            }
        }
        best_k
    }

    /// Record a plain (`B=1`, `K=0`) target decode step.
    pub fn record_plain(&mut self, plain_ms: f64) {
        self.step_count += 1;
        self.update_target_time(0, plain_ms);
        self.update_obs_plain(plain_ms);
    }

    /// Record target verify timing for `k in 1..=7` (`B = k + 1`) without updating MTP acceptance
    /// (used for N-gram verify rounds so verify timings stay fresh).
    pub fn record_verify_time_only(&mut self, k: usize, verify_ms: f64) {
        let k = k.clamp(1, MAX_DRAFT_K);
        self.step_count += 1;
        self.update_target_time(k, verify_ms);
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
        if drafted_for_timing > 0 && draft_ms >= 0.0 {
            self.update_draft_time(drafted_for_timing, draft_ms);
        }
        let k = verified_k.clamp(1, MAX_DRAFT_K);
        self.update_target_time(k, verify_ms);

        let acc = accepted.min(k);
        if !hit_eos && draft_ms.is_finite() && verify_ms.is_finite() && draft_ms >= 0.0 && verify_ms >= 0.0 {
            self.obs_mtp_ms = self.obs_mtp_ms * Self::OBS_DECAY + (draft_ms + verify_ms);
            self.obs_mtp_toks = self.obs_mtp_toks * Self::OBS_DECAY + ((1 + acc) as f64);
            self.obs_mtp_rounds = self.obs_mtp_rounds.saturating_add(1);
        }

        if hit_eos {
            return;
        }
        // Update conditional acceptance for each tested position (0..acc accepted, acc rejected if acc < k).
        let tested = if acc < k { acc + 1 } else { k };
        for j in 0..tested {
            let obs = if j < acc { 1.0 } else { 0.0 };
            self.q_count[j] = self.q_count[j].saturating_add(1);
            let alpha = (1.0 / (self.q_count[j] as f64 + Self::ACC_PRIOR_WEIGHT)).max(Self::ACC_ALPHA);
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
        if drafted_for_timing > 0 && draft_ms >= 0.0 {
            self.update_draft_time(drafted_for_timing, draft_ms);
        }
        self.update_target_time(0, plain_ms);
        self.update_obs_plain(plain_ms);
        if draft_ms.is_finite() && plain_ms.is_finite() && draft_ms >= 0.0 && plain_ms >= 0.0 {
            self.obs_mtp_ms = self.obs_mtp_ms * Self::OBS_DECAY + (draft_ms + plain_ms);
            self.obs_mtp_toks = self.obs_mtp_toks * Self::OBS_DECAY + 1.0;
            self.obs_mtp_rounds = self.obs_mtp_rounds.saturating_add(1);
        }
    }

    fn update_obs_plain(&mut self, plain_ms: f64) {
        if !plain_ms.is_finite() || plain_ms <= 0.0 {
            return;
        }
        if self.obs_plain_ms <= 0.0 {
            self.obs_plain_ms = plain_ms;
        } else {
            self.obs_plain_ms = (1.0 - Self::TIME_ALPHA) * self.obs_plain_ms + Self::TIME_ALPHA * plain_ms;
        }
    }

    fn update_target_time(&mut self, idx: usize, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let ms = ms.max(1e-4);
        self.last_seen_step[idx] = self.step_count;
        let est = self.t_ms[idx];
        self.t_ms[idx] = match self.t_count[idx] {
            0 => ms,
            // The first runs of a batch size can include one-time setup, so keep the fastest.
            n if n < Self::TARGET_WARM_SAMPLES => est.min(ms),
            // One stalled step (200 ms instead of 80 on a phone short of memory) must not rule a
            // length out for the rest of the answer. A lasting slowdown still gets through.
            _ => {
                let ms = ms.min(est * Self::SPIKE_LIMIT);
                (1.0 - Self::TIME_ALPHA) * est + Self::TIME_ALPHA * ms
            }
        };
        self.t_count[idx] = self.t_count[idx].saturating_add(1);
    }

    fn update_draft_time(&mut self, drafted_k: usize, draft_ms: f64) {
        if !draft_ms.is_finite() || draft_ms < 0.0 || drafted_k == 0 {
            return;
        }
        match self.cost_model {
            DraftCostModel::PerToken => {
                let per_tok_ms = draft_ms / (drafted_k as f64);
                if self.t_draft_count == 0 {
                    self.t_draft_ms = per_tok_ms;
                } else if self.t_draft_count < Self::DRAFT_WARM_SAMPLES {
                    // The first drafts page weights in from storage, so keep the fastest of them.
                    self.t_draft_ms = self.t_draft_ms.min(per_tok_ms);
                } else {
                    self.t_draft_ms =
                        (1.0 - Self::TIME_ALPHA) * self.t_draft_ms + Self::TIME_ALPHA * per_tok_ms;
                }
            }
            DraftCostModel::FixedPass => {
                let kk = drafted_k.min(MAX_DRAFT_K);
                let prev_k = self.t_draft_k_ms[kk];
                self.t_draft_k_ms[kk] = if self.t_draft_k_count[kk] == 0 {
                    draft_ms
                } else {
                    (1.0 - Self::TIME_ALPHA) * prev_k + Self::TIME_ALPHA * draft_ms
                };
                self.t_draft_k_count[kk] = self.t_draft_k_count[kk].saturating_add(1);
                if self.t_draft_count == 0 {
                    self.t_draft_ms = draft_ms;
                } else {
                    self.t_draft_ms =
                        (1.0 - Self::TIME_ALPHA) * self.t_draft_ms + Self::TIME_ALPHA * draft_ms;
                }
            }
        }
        self.t_draft_count = self.t_draft_count.saturating_add(1);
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
}
