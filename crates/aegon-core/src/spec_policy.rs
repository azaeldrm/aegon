//! Adaptive speculative draft-length policy (`K in 0..=3`) driven by measured latency and acceptance.
//!
//! Chooses `K` per step to maximize expected tokens per millisecond from running measurements of
//! plain (`B=1`), verify (`B=2, 3, 4`), and per-token draft time, combined with recent per-position
//! acceptance and per-step drafter confidence. Never hard-codes hardware timings.

/// Maximum number of drafted tokens supported per verification batch (`B = K + 1 <= 4`).
pub const MAX_DRAFT_K: usize = 3;

/// Planned draft action returned before invoking the MTP drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftPlan {
    /// Number of tokens to draft (`0` = skip drafting and run a plain step).
    pub k: usize,
    /// True when this step is measuring an uncalibrated or stale `B` (post-draft confidence
    /// trimming should preserve `k` so the timing sample is collected).
    pub is_probe: bool,
}

/// Pure, deterministic adaptive speculative-length policy.
#[derive(Debug, Clone)]
pub struct AdaptiveSpecPolicy {
    /// EWMA latency in ms for target batch sizes `B = 1, 2, 3, 4` (`index = B - 1 = K`).
    t_ms: [f64; 4],
    /// Number of timing observations recorded for each `B = 1..=4`.
    t_count: [u32; 4],
    /// EWMA per-token drafting latency in ms.
    t_draft_ms: f64,
    /// Number of draft timing observations.
    t_draft_count: u32,
    /// Conditional acceptance probability `P(accept j | accepted 0..j)` for `j in 0..3`.
    q_acc: [f64; 3],
    /// Observations per conditional slot `j`.
    q_count: [u32; 3],
    /// Running calibration between drafter `top1_prob` and actual acceptance.
    ewma_conf_pred: f64,
    ewma_conf_obs: f64,
    conf_samples: u32,
    /// Total decode steps accounted for by this policy.
    step_count: u64,
    /// Last `step_count` at which `B = idx + 1` was measured.
    last_seen_step: [u64; 4],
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
    /// Modest acceptance guess until real acceptance is observed.
    const ACC_PRIOR: [f64; 3] = [0.65, 0.70, 0.70];
    /// Weight of the acceptance prior, in observations, so one early miss cannot end drafting.
    const ACC_PRIOR_WEIGHT: f64 = 3.0;
    const INITIAL_PROBE_INTERVAL: u32 = 16;
    const FAR_PROBE_INTERVAL: u32 = 64;
    const MAX_PROBE_INTERVAL: u32 = 128;
    const COST_IMPOSSIBLE_PROBE_INTERVAL: u32 = 256;
    const PLAIN_REFRESH_STEPS: u64 = 32;
    const NEIGHBOR_REFRESH_STEPS: u64 = 48;

    pub fn new() -> Self {
        Self {
            t_ms: [0.0; 4],
            t_count: [0; 4],
            t_draft_ms: 0.0,
            t_draft_count: 0,
            q_acc: Self::ACC_PRIOR,
            q_count: [0; 3],
            ewma_conf_pred: 0.70,
            ewma_conf_obs: 0.70,
            conf_samples: 0,
            step_count: 0,
            last_seen_step: [0; 4],
            plain_streak: 0,
            probe_interval: Self::INITIAL_PROBE_INTERVAL,
            settled_plain_ms: 0.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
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

    /// Unconditional acceptance probabilities `[P1, P2, P3]` derived from conditional `q_acc`.
    #[inline]
    pub fn unconditional_probs(&self) -> [f64; 3] {
        let p1 = self.q_acc[0];
        let p2 = p1 * self.q_acc[1];
        let p3 = p2 * self.q_acc[2];
        [p1, p2, p3]
    }

    /// Expected tokens per ms for `k in 0..=3` given current timing & acceptance estimates.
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
        let cost = t_target + (k as f64) * self.t_draft_ms;
        e_tok / cost.max(1e-4)
    }

    /// Choose how many tokens (`0..=max_k`) to draft on the upcoming step.
    pub fn choose_draft_k(&mut self, max_k: usize) -> DraftPlan {
        let cap = max_k.min(MAX_DRAFT_K);
        if cap == 0 {
            return DraftPlan { k: 0, is_probe: false };
        }

        // 1. Warmup: measure B=1 (plain), then B=2, B=3, B=4 once each so we never rely on
        //    hard-coded timings and can discover concave verify cost curves.
        //    Skip warming up K >= 2 when per-token draft time alone already exceeds plain decode
        //    time, because (1+k)/(t_plain + k*t_draft) <= 1/t_plain for every k >= 1.
        for k in 0..=cap {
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
                / (self.t_ms[k] + (k as f64) * self.t_draft_ms).max(1e-4);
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

        // 3. Settled at K=0: stay plain, issuing only rare cheap probes with exponential backoff.
        if best_k == 0 {
            let cost_impossible = best_max_possible < r0 * Self::GAIN_MARGIN;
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
        if best_k < cap
            && self.step_count.saturating_sub(self.last_seen_step[best_k + 1])
                >= Self::NEIGHBOR_REFRESH_STEPS
        {
            return DraftPlan {
                k: best_k + 1,
                is_probe: true,
            };
        }
        if best_k > 1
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
        let m = confidences.len().min(MAX_DRAFT_K);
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
    }

    /// Record target verify timing for `k in 1..=3` (`B = k + 1`) without updating MTP acceptance
    /// (used for N-gram verify rounds so verify timings stay fresh).
    pub fn record_verify_time_only(&mut self, k: usize, verify_ms: f64) {
        let k = k.clamp(1, MAX_DRAFT_K);
        self.step_count += 1;
        self.update_target_time(k, verify_ms);
    }

    /// Record a completed MTP draft+verify round.
    ///
    /// - `drafted_for_timing`: number of tokens drafted by `MtpDrafter::draft` (for `t_draft_ms`).
    /// - `draft_ms`: elapsed drafting time in ms.
    /// - `verified_k`: number of drafts actually verified (`1..=3`, `B = verified_k + 1`).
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
            let per_tok = draft_ms / (drafted_for_timing as f64);
            self.update_draft_time(per_tok);
        }
        let k = verified_k.clamp(1, MAX_DRAFT_K);
        self.update_target_time(k, verify_ms);

        if hit_eos {
            return;
        }
        let acc = accepted.min(k);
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
            self.update_draft_time(draft_ms / (drafted_for_timing as f64));
        }
        self.update_target_time(0, plain_ms);
    }

    fn update_target_time(&mut self, idx: usize, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let ms = ms.max(1e-4);
        self.last_seen_step[idx] = self.step_count;
        if self.t_count[idx] == 0 {
            self.t_ms[idx] = ms;
        } else {
            self.t_ms[idx] = (1.0 - Self::TIME_ALPHA) * self.t_ms[idx] + Self::TIME_ALPHA * ms;
        }
        self.t_count[idx] = self.t_count[idx].saturating_add(1);
    }

    fn update_draft_time(&mut self, per_tok_ms: f64) {
        if !per_tok_ms.is_finite() || per_tok_ms < 0.0 {
            return;
        }
        if self.t_draft_count == 0 {
            self.t_draft_ms = per_tok_ms;
        } else if self.t_draft_count < Self::DRAFT_WARM_SAMPLES {
            // The first drafts page weights in from storage, so keep the fastest of them.
            self.t_draft_ms = self.t_draft_ms.min(per_tok_ms);
        } else {
            self.t_draft_ms =
                (1.0 - Self::TIME_ALPHA) * self.t_draft_ms + Self::TIME_ALPHA * per_tok_ms;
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
}
