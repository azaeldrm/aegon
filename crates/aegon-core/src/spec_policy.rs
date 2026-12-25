pub const MAX_DRAFT_K: usize = 7;

pub const DEFAULT_MAX_DRAFT_K: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftPlan {
    pub k: usize,
    pub is_probe: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftCostModel {
    PerToken,
    FixedPass,
}

#[derive(Debug, Clone)]
pub struct AdaptiveSpecPolicy {
    max_k: usize,
    cost_model: DraftCostModel,
    cold_start_guard: bool,
    t_ms: [f64; MAX_DRAFT_K + 1],
    t_count: [u32; MAX_DRAFT_K + 1],
    t_draft_ms: f64,
    t_draft_count: u32,
    t_draft_k_ms: [f64; MAX_DRAFT_K + 1],
    t_draft_k_count: [u32; MAX_DRAFT_K + 1],
    obs_eff_plain_ms: f64,
    obs_eff_actual_ms: f64,
    obs_mtp_rounds: u32,
    active_rounds_since_resume: u32,
    paused: bool,
    last_was_wakeup_probe: bool,
    recovery_trial_rounds: u32,
    q_acc: [f64; MAX_DRAFT_K],
    q_count: [u32; MAX_DRAFT_K],
    last_q_step: [u64; MAX_DRAFT_K],
    ewma_conf_pred: f64,
    ewma_conf_obs: f64,
    conf_samples: u32,
    ngram_q: f64,
    ngram_count: u32,
    ngram_last_step: u64,
    step_count: u64,
    last_seen_step: [u64; MAX_DRAFT_K + 1],
    plain_streak: u32,
    probe_interval: u32,
    settled_plain_ms: f64,
    coscale_ref_plain_ms: f64,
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
    const GAIN_MARGIN: f64 = 1.015;
    const DRAFT_WARM_SAMPLES: u32 = 3;
    const TARGET_WARM_SAMPLES: u32 = 2;
    const SPIKE_LIMIT: f64 = 1.25;
    const ACC_PRIOR: [f64; MAX_DRAFT_K] = [0.65, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70];
    const ACC_PRIOR_WEIGHT: f64 = 3.0;
    const INITIAL_PROBE_INTERVAL: u32 = 24;
    const FAR_PROBE_INTERVAL: u32 = 64;
    const MAX_PROBE_INTERVAL: u32 = 128;
    const COST_IMPOSSIBLE_PROBE_INTERVAL: u32 = 256;
    const PLAIN_REFRESH_STEPS: u64 = 32;
    const NEIGHBOR_REFRESH_STEPS: u64 = 48;
    const FAR_EXTENDED_REFRESH_STEPS: u64 = 512;
    const EXTEND_MIN_SAMPLES: u32 = 4;
    const EXTEND_MIN_ACCEPT_SHARE: f64 = 0.25;
    const OBS_DECAY: f64 = 0.93;
    const OBS_GUARD_MIN_ROUNDS: u32 = 14;
    const MIN_PAUSE_EVIDENCE_ROUNDS: u32 = 3;
    const NGRAM_PRIOR: f64 = 0.55;
    const NGRAM_PRIOR_WEIGHT: f64 = 1.5;
    const NGRAM_ALPHA: f64 = 0.15;
    const NGRAM_PROBE_STALE_STEPS: u64 = 48;
    const NGRAM_TYPICAL_ROW_COST: f64 = 0.35;

    pub fn new() -> Self {
        Self::with_max_k(DEFAULT_MAX_DRAFT_K)
    }

    pub fn with_max_k(max_k: usize) -> Self {
        Self::with_max_k_and_cost_model(max_k, DraftCostModel::PerToken)
    }

    pub fn with_max_k_and_cost_model(max_k: usize, cost_model: DraftCostModel) -> Self {
        Self {
            max_k: max_k.min(MAX_DRAFT_K),
            cost_model,
            cold_start_guard: false,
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

    #[inline]
    pub fn max_k(&self) -> usize {
        self.max_k
    }

    #[inline]
    pub fn cost_model(&self) -> DraftCostModel {
        self.cost_model
    }

    #[inline]
    pub fn cold_start_guard(&self) -> bool {
        self.cold_start_guard
    }

    pub fn set_cold_start_guard(&mut self, enable: bool) {
        self.cold_start_guard = enable && self.cost_model == DraftCostModel::FixedPass;
    }

    pub fn reconfigure(&mut self, max_k: usize, cost_model: DraftCostModel) {
        *self = Self::with_max_k_and_cost_model(max_k, cost_model);
    }

    pub fn reset(&mut self) {
        let cold_start_guard = self.cold_start_guard;
        *self = Self::with_max_k_and_cost_model(self.max_k, self.cost_model);
        self.cold_start_guard = cold_start_guard;
    }

    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    #[inline]
    pub fn is_drafting_stopped(&self) -> bool {
        self.paused
    }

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
                let prev = (0..k).rev().find(|&j| self.t_count[j] > 0).unwrap_or(0);
                self.t_ms[prev] * (1.0 + 0.12 * ((k - prev) as f64))
            } else if q_eval >= 0.70 {
                if self.t_count[4] == 0 {
                    if k == 4 && self.t_count[3] > 0 {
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

    #[inline]
    pub fn target_ms(&self, k: usize) -> f64 {
        self.t_ms[k.min(MAX_DRAFT_K)]
    }

    #[inline]
    pub fn draft_ms_per_tok(&self) -> f64 {
        self.t_draft_ms
    }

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

    #[inline]
    fn expected_tokens(&self, k: usize) -> f64 {
        let p = self.unconditional_probs();
        let mut e_tok = 1.0;
        for &pj in &p[..k.min(MAX_DRAFT_K)] {
            e_tok += pj;
        }
        e_tok
    }

    fn optimistic_target_ms(&self, k: usize) -> f64 {
        let mut bound = 0.0f64;
        if let Some(prev) = (0..k).rev().find(|&j| self.t_count[j] > 0) {
            bound = self.t_ms[prev];
        }
        if let Some(next) = ((k + 1)..=self.max_k).find(|&j| self.t_count[j] > 0)
            && (bound <= 0.0 || self.t_ms[next] < bound)
        {
            bound = self.t_ms[next];
        }
        bound
    }

    fn pick_unmeasured_probe(&self, cap: usize, best_k: usize, best_rate: f64, r0: f64) -> Option<usize> {
        let threshold = best_rate.max(r0) * Self::GAIN_MARGIN;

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
        if best_k < DEFAULT_MAX_DRAFT_K {
            return None;
        }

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
            if opt_r > threshold && best_cand.is_none_or(|(_, r)| opt_r > r) {
                best_cand = Some((kc, opt_r));
            }
        }
        best_cand.map(|(k, _)| k)
    }

    pub fn choose_draft_k(&mut self, max_k: usize) -> DraftPlan {
        self.last_was_wakeup_probe = false;
        let cap = max_k.min(self.max_k);
        if cap == 0 {
            return DraftPlan { k: 0, is_probe: false };
        }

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
                if self.t_count[0] == 1 && self.t_count[base_k] > 0 && self.t_ms[0] > self.t_ms[base_k] {
                    return DraftPlan { k: 0, is_probe: true };
                }
            }
        }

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

        let enough_cost_samples =
            !(self.cost_model == DraftCostModel::FixedPass && self.cold_start_guard)
                || (1..=cap).filter(|&k| self.t_count[k] > 0).all(|k| {
                    let d_cnt = if self.t_draft_k_count[k] > 0 {
                        self.t_draft_k_count[k]
                    } else {
                        self.t_draft_count
                    };
                    self.t_count[k] >= Self::TARGET_WARM_SAMPLES
                        && d_cnt >= Self::TARGET_WARM_SAMPLES
                });
        let cost_impossible = enough_cost_samples
            && best_max_possible > 0.0
            && best_max_possible < r0 * Self::GAIN_MARGIN;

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

        self.paused = false;
        self.plain_streak = 0;
        if self.active_rounds_since_resume >= 4 {
            self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
        }
        self.settled_plain_ms = 0.0;

        if self.step_count.saturating_sub(self.last_seen_step[0]) >= Self::PLAIN_REFRESH_STEPS {
            return DraftPlan { k: 0, is_probe: true };
        }

        if let Some(probe_k) = self.pick_unmeasured_probe(cap, best_k, best_rate, r0) {
            return DraftPlan {
                k: probe_k,
                is_probe: true,
            };
        }

        if self.cost_model == DraftCostModel::FixedPass
            && best_k >= 2
            && self.t_count[1] == 0
            && self.active_rounds_since_resume >= 4
            && self.t_ms[best_k.min(3)] > self.t_ms[0] * 1.15
        {
            return DraftPlan { k: 1, is_probe: true };
        }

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
            let same_flat_step =
                self.eff_target_ms(best_k - 1, cap) >= self.eff_target_ms(best_k, cap) * 0.97;
            if !same_flat_step {
                return DraftPlan {
                    k: best_k - 1,
                    is_probe: true,
                };
            }
        }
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

    pub fn select_verify_k(&self, plan: DraftPlan, confidences: &[f32]) -> usize {
        let m = confidences.len().min(self.max_k);
        if m == 0 {
            return 0;
        }
        if plan.is_probe || self.t_count[0] == 0 || self.t_count[m] == 0 {
            return m;
        }

        let obs = self.ewma_conf_obs.clamp(0.05, 0.95);
        let pred = self.ewma_conf_pred.clamp(0.05, 0.95);
        let odds_scale = ((obs / (1.0 - obs)) / (pred / (1.0 - pred))).clamp(0.15, 4.0);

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
            if val >= best_val {
                best_val = val;
                best_k = k;
            }
        }
        best_k
    }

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

    pub fn record_verify_time_only(&mut self, k: usize, verify_ms: f64) {
        let k = k.clamp(1, MAX_DRAFT_K);
        self.step_count += 1;
        self.update_target_time(k, verify_ms);
    }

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

    fn apply_thermal_coscale(&mut self) {
        let cur_t0 = self.t_ms[0];
        if cur_t0 <= 0.0 {
            return;
        }
        if self.paused {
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
            n if n < Self::TARGET_WARM_SAMPLES => {
                self.t_ms[idx] = est.min(ms);
                ms.min(est * Self::SPIKE_LIMIT)
            }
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
        let mut pol = AdaptiveSpecPolicy::new();
        let counts = simulate(
            &mut pol,
            [69.0, 95.0, 116.0, 150.0],
            0.7,
            [0.739, 0.747, 0.792],
            240,
            101,
        );
        assert!(
            counts[2] > counts[0] && counts[2] > counts[1] && counts[2] > counts[3],
            "expected K=2 to dominate Hexagon E4B, got {counts:?} (rates: {:?})",
            (0..4).map(|k| pol.expected_rate(k)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn adreno_qwen2b_unprofitable_settles_to_k0_with_rare_probes() {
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
        let probes = counts[1] + counts[2] + counts[3];
        assert!(
            (1..=12).contains(&probes),
            "expected rare probes, got {probes} ({counts:?})"
        );
    }

    #[test]
    fn adreno_qwen2b_high_acceptance_picks_k1_not_k2_or_k3() {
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
        let c1 = simulate(
            &mut pol,
            [69.0, 95.0, 116.0, 150.0],
            0.7,
            [0.74, 0.75, 0.78],
            200,
            505,
        );
        assert!(c1[2] > c1[0], "phase 1 should favor K=2: {c1:?}");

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
        let slow = [30.0, 60.0, 80.0, 100.0];
        let mut pol = AdaptiveSpecPolicy::new();
        simulate(&mut pol, slow, 9.0, [0.6, 0.6, 0.6], 60, 601);
        pol.start_conversation();
        for step in 0..48 {
            assert_eq!(pol.choose_draft_k(3).k, 0, "drafted again at step {step}");
            pol.record_plain(slow[0]);
        }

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
        pol.record_plain(69.0);
        pol.record_mtp_verify(1, 0.7, 1, 95.0, 1, &[0.9], false);
        pol.record_mtp_verify(2, 1.4, 2, 116.0, 2, &[0.9, 0.85], false);
        pol.record_mtp_verify(3, 2.1, 3, 150.0, 2, &[0.9, 0.85, 0.3], false);

        let normal = DraftPlan { k: 3, is_probe: false };
        assert_eq!(pol.select_verify_k(normal, &[0.05, 0.05, 0.05]), 0);
        assert_eq!(pol.select_verify_k(normal, &[0.95, 0.90, 0.10]), 2);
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
            let confs = vec![0.25; plan.k];
            let mut ok = true;
            for _ in 0..plan.k {
                let pass = rng_b.next_f64() < 0.25;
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

        pol.record_verify_time_only(3, 45.0);
        pol.record_verify_time_only(7, 95.0);
        assert_eq!(pol.ngram_max_k(7), 3, "steep Adreno verify must keep N-gram at K<=3");

        let mut pol_flat = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        pol_flat.record_verify_time_only(3, 8.0);
        pol_flat.record_verify_time_only(7, 8.8);
        assert_eq!(pol_flat.ngram_max_k(7), 7, "flat RTX verify should unlock N-gram K=7");
    }

    fn simulate_fixed_pass_scenario(
        policy: &mut AdaptiveSpecPolicy,
        base_target_ms: [f64; 8],
        base_draft_ms: [f64; 8],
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
            let spike = if spike_every > 0 && round > 0 && round.is_multiple_of(spike_every) {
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
        let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let (_, _, _, hist1) =
            simulate_fixed_pass_scenario(&mut pol, target, draft, [0.15; 7], 120, 0, 1.0, 1.0, 3301);
        assert!(pol.is_paused(), "expected pause during phase 1: {hist1:?}");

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
        let mut pol_code = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        let (_, tot_c, pln_c, hist_c) =
            simulate_fixed_pass_scenario(&mut pol_code, target, draft, [0.86; 7], 300, 25, 4.0, 2.0, 6601);
        assert!(
            !pol_code.is_paused() && pln_c / tot_c >= 1.45,
            "uniform 2x heat drift must not kill code drafting: {:.2}x hist={hist_c:?}",
            pln_c / tot_c
        );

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

        pol.record_ngram_verify(3, 33.7, 0, false);
        pol.record_ngram_verify(3, 33.7, 0, false);
        assert_eq!(
            pol.select_ngram_k(3, true),
            0,
            "losing N-gram should yield when DSpark beats it"
        );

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

    #[test]
    fn dflash_cold_start_guard_recovers_from_slow_first_round() {
        let table = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];
        let draft = |k: usize| if k <= 3 { 16.5 + 0.25 * (k - 1) as f64 } else { 17.0 + (k - 3) as f64 };

        let run = |guard: bool, pre_ngram: bool| -> (usize, usize, f64, f64) {
            let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
            pol.set_cold_start_guard(guard);
            let mut mtp_rounds = 0usize;
            let mut plain_steps = 0usize;
            let mut first_mtp = true;
            if pre_ngram {
                pol.record_plain(table[0]);
                pol.record_ngram_verify(3, table[3], 2, false);
            }
            for _ in 0..120 {
                let plan = pol.choose_draft_k(7);
                if plan.k == 0 {
                    pol.record_plain(table[0]);
                    plain_steps += 1;
                } else {
                    let mult = if first_mtp { 2.5 } else { 1.0 };
                    first_mtp = false;
                    let d_ms = draft(plan.k) * mult;
                    let v_ms = table[plan.k] * mult;
                    let acc = plan.k.min(2);
                    let confs = vec![0.8f32; plan.k];
                    pol.record_mtp_verify(plan.k, d_ms, plan.k, v_ms, acc, &confs, false);
                    mtp_rounds += 1;
                }
            }
            (mtp_rounds, plain_steps, pol.target_ms(3), pol.draft_ms_per_tok())
        };

        let (base_mtp, base_pln, _, _) = run(false, false);
        assert!(base_mtp <= 1 && base_pln >= 118, "baseline should lock out after 2.5x round-1 spike: mtp={base_mtp} pln={base_pln}");

        let (guard_mtp, guard_pln, t3, d_est) = run(true, false);
        assert!(guard_mtp >= 100 && guard_pln <= 10, "cold_start_guard should recover after slow round 1: mtp={guard_mtp} pln={guard_pln}");
        assert!((t3 - table[3]).abs() < 1e-6, "min(s1,s2) should drop spiked verify time: got {t3}");
        assert!((d_est - draft(3)).abs() < 1.5, "min(s1,s2) should drop spiked draft time: got {d_est}");

        let (ng_guard_mtp, ng_guard_pln, _, _) = run(true, true);
        assert!(ng_guard_mtp >= 100 && ng_guard_pln <= 10, "cold_start_guard must also recover when n-gram preceded slow DFlash round 1: mtp={ng_guard_mtp} pln={ng_guard_pln}");
    }

    #[test]
    fn dflash_cold_start_guard_truly_unprofitable_still_settles_to_plain() {
        let mut pol_cost = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        pol_cost.set_cold_start_guard(true);
        let mut mtp_cost = 0usize;
        let mut plain_cost = 0usize;
        for _ in 0..256 {
            let plan = pol_cost.choose_draft_k(7);
            if plan.k == 0 {
                pol_cost.record_plain(24.1);
                plain_cost += 1;
            } else {
                let confs = vec![0.9f32; plan.k];
                pol_cost.record_mtp_verify(plan.k, 50.0, plan.k, 80.0, plan.k, &confs, false);
                mtp_cost += 1;
            }
        }
        assert!(pol_cost.is_paused(), "truly cost-impossible DFlash must pause");
        assert!(mtp_cost <= 3 && plain_cost >= 250, "expected <=3 rounds before settling to plain, got mtp={mtp_cost} plain={plain_cost}");

        let mut pol_zero = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        pol_zero.set_cold_start_guard(true);
        let mut mtp_zero = 0usize;
        let mut plain_zero = 0usize;
        for _ in 0..256 {
            let plan = pol_zero.choose_draft_k(7);
            if plan.k == 0 {
                pol_zero.record_plain(24.1);
                plain_zero += 1;
            } else {
                let confs = vec![0.1f32; plan.k];
                pol_zero.record_mtp_verify(plan.k, 17.0, plan.k, 33.7, 0, &confs, false);
                mtp_zero += 1;
            }
        }
        assert!(pol_zero.is_paused(), "zero-acceptance DFlash must pause");
        assert!(mtp_zero <= 6 && plain_zero >= 245, "zero-acceptance should settle quickly: mtp={mtp_zero} plain={plain_zero}");
    }

    #[test]
    fn dflash_cold_start_guard_normal_start_unchanged_and_flag_lifecycle() {
        let table = [24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3];
        let draft = |k: usize| if k <= 3 { 16.5 + 0.25 * (k - 1) as f64 } else { 17.0 + (k - 3) as f64 };
        for acc_per_round in [1usize, 2, 3, 5] {
            let run = |guard: bool| -> Vec<DraftPlan> {
                let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
                pol.set_cold_start_guard(guard);
                let mut plans = Vec::with_capacity(120);
                for _ in 0..120 {
                    let plan = pol.choose_draft_k(7);
                    plans.push(plan);
                    if plan.k == 0 {
                        pol.record_plain(table[0]);
                    } else {
                        let confs = vec![0.8f32; plan.k];
                        let acc = acc_per_round.min(plan.k);
                        pol.record_mtp_verify(plan.k, draft(plan.k), plan.k, table[plan.k], acc, &confs, false);
                    }
                }
                plans
            };
            assert_eq!(
                run(false),
                run(true),
                "normal unspiked start should be identical for acc={acc_per_round}"
            );
        }

        let mut pt = AdaptiveSpecPolicy::with_max_k_and_cost_model(3, DraftCostModel::PerToken);
        assert!(!pt.cold_start_guard());
        pt.set_cold_start_guard(true);
        assert!(!pt.cold_start_guard(), "PerToken must ignore set_cold_start_guard(true)");

        let mut fp = AdaptiveSpecPolicy::with_max_k_and_cost_model(7, DraftCostModel::FixedPass);
        assert!(!fp.cold_start_guard());
        fp.set_cold_start_guard(true);
        assert!(fp.cold_start_guard());
        fp.start_conversation();
        assert!(fp.cold_start_guard());
        fp.on_new_turn();
        assert!(fp.cold_start_guard());
        fp.reset();
        assert!(fp.cold_start_guard());
        fp.reconfigure(7, DraftCostModel::FixedPass);
        assert!(!fp.cold_start_guard(), "reconfigure must clear cold_start_guard");
    }
}
