use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwoPoolClassInfo {
    pub slot_strides: [usize; 2],
    pub total_experts: [usize; 2],
    pub max_layer_experts: [usize; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPoolBudgetPlan {
    pub total_budget_bytes: usize,
    pub slot_strides: [usize; 2],
    pub target_slots: [usize; 2],
    pub floor_slots: [usize; 2],
    pub pool_bytes: [usize; 2],
    pub slots_per_slab: [usize; 2],
    pub large_pct: f64,
}

impl TwoPoolBudgetPlan {
    #[inline]
    pub const fn total_slots(&self) -> usize {
        self.target_slots[0].saturating_add(self.target_slots[1])
    }

    #[inline]
    pub const fn total_planned_bytes(&self) -> usize {
        self.pool_bytes[0].saturating_add(self.pool_bytes[1])
    }
}

pub fn read_q3_pool_pct_env() -> Option<f64> {
    let raw = std::env::var("AEGON_MOE_Q3_POOL_PCT").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 100.0))
}

pub fn default_two_pool_large_pct(info: TwoPoolClassInfo) -> f64 {
    let s0 = info.slot_strides[0] as f64;
    let s1 = info.slot_strides[1] as f64;
    let b0 = (info.total_experts[0] as f64) * s0;
    let b1 = (info.total_experts[1] as f64) * s1;
    if b0 <= 0.0 && b1 <= 0.0 {
        return 50.0;
    }
    if b1 <= 0.0 {
        return 0.0;
    }
    if b0 <= 0.0 {
        return 100.0;
    }
    let size_ratio_boost = if s0 > 0.0 && s1 > s0 {
        (s1 / s0).sqrt()
    } else {
        1.0
    };
    let w1 = b1 * size_ratio_boost;
    (100.0 * w1 / (b0 + w1)).clamp(0.0, 100.0)
}

pub fn plan_two_pool_budget(
    info: TwoPoolClassInfo,
    total_budget_bytes: usize,
    max_slab_bytes: usize,
    top_k: usize,
    verify_batch: usize,
    large_pct_override: Option<f64>,
) -> Result<TwoPoolBudgetPlan, String> {
    let s0 = info.slot_strides[0];
    let s1 = info.slot_strides[1];
    if s0 == 0 || s1 == 0 {
        return Err("two-pool slot strides must be non-zero".into());
    }
    if info.total_experts[0] == 0 || info.total_experts[1] == 0 {
        return Err("two-pool cache requires non-zero experts in both classes".into());
    }

    let hard_floor = [
        top_k
            .max(1)
            .min(info.max_layer_experts[0].max(1))
            .min(info.total_experts[0]),
        top_k
            .max(1)
            .min(info.max_layer_experts[1].max(1))
            .min(info.total_experts[1]),
    ];
    let hard_floor_bytes = hard_floor[0]
        .saturating_mul(s0)
        .saturating_add(hard_floor[1].saturating_mul(s1));
    if total_budget_bytes < hard_floor_bytes {
        return Err(format!(
            "two-pool cache budget ({total_budget_bytes} B) below minimum decode floors \
             ({}x{s0} + {}x{s1} = {hard_floor_bytes} B)",
            hard_floor[0], hard_floor[1]
        ));
    }

    let verify_need = verify_batch.max(1).saturating_mul(top_k.max(1));
    let pref_floor = [
        verify_need
            .min(info.max_layer_experts[0].max(1))
            .saturating_add(16)
            .min(info.total_experts[0])
            .max(hard_floor[0]),
        verify_need
            .min(info.max_layer_experts[1].max(1))
            .saturating_add(16)
            .min(info.total_experts[1])
            .max(hard_floor[1]),
    ];
    let pref_floor_bytes = pref_floor[0]
        .saturating_mul(s0)
        .saturating_add(pref_floor[1].saturating_mul(s1));
    let floor_slots = if pref_floor_bytes <= total_budget_bytes {
        pref_floor
    } else {
        hard_floor
    };

    let req_pct = large_pct_override
        .unwrap_or_else(|| default_two_pool_large_pct(info))
        .clamp(0.0, 100.0);

    let max_large_by_floor0 =
        (total_budget_bytes.saturating_sub(floor_slots[0].saturating_mul(s0))) / s1;
    let max_large = max_large_by_floor0.min(info.total_experts[1]);
    let desired_large_bytes = ((total_budget_bytes as f64) * (req_pct / 100.0)).round() as usize;
    let mut large_slots = (desired_large_bytes / s1).clamp(floor_slots[1], max_large.max(floor_slots[1]));

    let rem_for_small = total_budget_bytes.saturating_sub(large_slots.saturating_mul(s1));
    let small_slots = (rem_for_small / s0)
        .clamp(floor_slots[0], info.total_experts[0]);

    let used_bytes = small_slots
        .saturating_mul(s0)
        .saturating_add(large_slots.saturating_mul(s1));
    let leftover = total_budget_bytes.saturating_sub(used_bytes);
    if leftover >= s1 && large_slots < info.total_experts[1] {
        let extra = (leftover / s1).min(info.total_experts[1] - large_slots);
        large_slots += extra;
    }

    let pool_bytes = [small_slots.saturating_mul(s0), large_slots.saturating_mul(s1)];
    let total_planned = pool_bytes[0].saturating_add(pool_bytes[1]);
    let large_pct = if total_planned > 0 {
        100.0 * (pool_bytes[1] as f64) / (total_planned as f64)
    } else {
        0.0
    };
    let slots_per_slab = [
        (max_slab_bytes.max(s0) / s0).max(1),
        (max_slab_bytes.max(s1) / s1).max(1),
    ];

    Ok(TwoPoolBudgetPlan {
        total_budget_bytes,
        slot_strides: [s0, s1],
        target_slots: [small_slots, large_slots],
        floor_slots,
        pool_bytes,
        slots_per_slab,
        large_pct,
    })
}

pub struct TwoPoolExpertCache {
    num_layers: usize,
    num_experts: usize,
    pools: [ExpertCache; 2],
    key_classes: Vec<u8>,
    last_evictions: Vec<EvictedSlot>,
    assign_scratch: [Vec<ExpertAssignment>; 2],
    sub_plans: [GroupedPlan; 2],
}

impl TwoPoolExpertCache {
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacities: [usize; 2],
        key_classes: Vec<u8>,
        max_grouped_assignments: usize,
    ) -> Self {
        assert_eq!(
            key_classes.len(),
            num_layers.saturating_mul(num_experts),
            "key_classes length must equal num_layers * num_experts"
        );
        debug_assert!(key_classes.iter().all(|&c| c <= 1));
        let p0 = ExpertCache::new(ExpertCacheConfig::new(
            num_layers,
            num_experts,
            top_k,
            capacities[0],
        ));
        let p1 = ExpertCache::new(ExpertCacheConfig::new(
            num_layers,
            num_experts,
            top_k,
            capacities[1],
        ));
        Self {
            num_layers,
            num_experts,
            pools: [p0, p1],
            key_classes,
            last_evictions: Vec::new(),
            assign_scratch: [
                Vec::with_capacity(max_grouped_assignments),
                Vec::with_capacity(max_grouped_assignments),
            ],
            sub_plans: [
                GroupedPlan::with_capacity(num_experts, max_grouped_assignments),
                GroupedPlan::with_capacity(num_experts, max_grouped_assignments),
            ],
        }
    }

    #[inline]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub const fn num_experts(&self) -> usize {
        self.num_experts
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.pools[0].capacity() + self.pools[1].capacity()
    }

    #[inline]
    pub fn class_capacities(&self) -> [usize; 2] {
        [self.pools[0].capacity(), self.pools[1].capacity()]
    }

    #[inline]
    pub fn class_of(&self, layer: usize, expert: u32) -> usize {
        self.key_classes[layer * self.num_experts + (expert as usize)] as usize
    }

    #[inline]
    fn slot_offset(&self, class: usize) -> usize {
        if class == 0 { 0 } else { self.pools[0].capacity() }
    }

    #[inline]
    pub fn slot_class(&self, global_slot: usize) -> usize {
        usize::from(global_slot >= self.pools[0].capacity())
    }

    #[inline]
    fn split_global_slot(&self, global_slot: usize) -> (usize, usize) {
        let cap0 = self.pools[0].capacity();
        if global_slot < cap0 {
            (0, global_slot)
        } else {
            (1, global_slot - cap0)
        }
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        self.pools[0].stats().combine(self.pools[1].stats())
    }

    #[inline]
    pub fn class_stats(&self) -> [CacheStats; 2] {
        [self.pools[0].stats(), self.pools[1].stats()]
    }

    #[inline]
    pub fn reset_stats(&mut self) {
        self.pools[0].reset_stats();
        self.pools[1].reset_stats();
    }

    #[inline]
    pub fn last_evictions(&self) -> &[EvictedSlot] {
        &self.last_evictions
    }

    #[inline]
    pub fn inflight_prefetches(&self) -> usize {
        self.pools[0].inflight_prefetches() + self.pools[1].inflight_prefetches()
    }

    #[inline]
    pub fn pred_protected_count(&self) -> usize {
        self.pools[0].pred_protected_count() + self.pools[1].pred_protected_count()
    }

    #[inline]
    pub fn slot_key(&self, global_slot: usize) -> Option<ExpertKey> {
        let (c, local) = self.split_global_slot(global_slot);
        self.pools[c].slot_key(local)
    }

    pub fn empty_slots(&self) -> Vec<(u8, usize)> {
        let mut out = Vec::with_capacity(self.pools[0].free_len() + self.pools[1].free_len());
        for c in 0..2 {
            let off = self.slot_offset(c);
            for (_, local) in self.pools[c].empty_slots() {
                out.push((c as u8, off + local));
            }
        }
        out
    }

    pub fn install_prewarmed_slot(&mut self, slot: usize, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.num_layers || (key.expert as usize) >= self.num_experts {
            return false;
        }
        let c = self.class_of(key.layer as usize, key.expert);
        let off = self.slot_offset(c);
        let cap = self.pools[c].capacity();
        if slot < off || slot >= off + cap {
            return false;
        }
        self.pools[c].install_prewarmed_slot(slot - off, key)
    }

    #[inline]
    pub fn freq_estimate(&self, key: ExpertKey) -> u8 {
        if (key.layer as usize) >= self.num_layers || (key.expert as usize) >= self.num_experts {
            return 0;
        }
        let c = self.class_of(key.layer as usize, key.expert);
        self.pools[c].freq_estimate(key)
    }

    #[inline]
    pub fn peek(&self, layer: usize, expert: u32) -> Option<(usize, SlotState)> {
        if layer >= self.num_layers || (expert as usize) >= self.num_experts {
            return None;
        }
        let c = self.class_of(layer, expert);
        let off = self.slot_offset(c);
        self.pools[c].peek(layer, expert).map(|(s, st)| (s + off, st))
    }

    #[inline]
    pub fn protect_predicted(&mut self, layer: usize, expert: u32) -> bool {
        if layer >= self.num_layers || (expert as usize) >= self.num_experts {
            return false;
        }
        let c = self.class_of(layer, expert);
        self.pools[c].protect_predicted(layer, expert)
    }

    #[inline]
    pub fn retire_predicted_for_layer(&mut self, layer: usize) -> usize {
        self.pools[0].retire_predicted_for_layer(layer)
            + self.pools[1].retire_predicted_for_layer(layer)
    }

    #[inline]
    pub fn retire_all_predicted(&mut self) -> usize {
        self.pools[0].retire_all_predicted() + self.pools[1].retire_all_predicted()
    }

    #[inline]
    pub fn prefetch_reserve(&mut self, layer: usize, expert: u32) -> Option<usize> {
        self.prefetch_reserve_with_eviction(layer, expert)
            .map(|(s, _)| s)
    }

    pub fn prefetch_reserve_with_eviction(
        &mut self,
        layer: usize,
        expert: u32,
    ) -> Option<(usize, Option<EvictedSlot>)> {
        if layer >= self.num_layers || (expert as usize) >= self.num_experts {
            return None;
        }
        let c = self.class_of(layer, expert);
        let off = self.slot_offset(c);
        self.pools[c]
            .prefetch_reserve_with_eviction(layer, expert)
            .map(|(s, ev)| {
                (
                    s + off,
                    ev.map(|e| EvictedSlot {
                        slot: e.slot + off,
                        key: e.key,
                        freq: e.freq,
                    }),
                )
            })
    }

    #[inline]
    pub fn prefetch_complete(&mut self, global_slot: usize) {
        let (c, local) = self.split_global_slot(global_slot);
        self.pools[c].prefetch_complete(local);
    }

    #[inline]
    pub fn prefetch_cancel(&mut self, global_slot: usize) {
        let (c, local) = self.split_global_slot(global_slot);
        self.pools[c].prefetch_cancel(local);
    }

    #[inline]
    pub fn prefetch_cancel_queued(&mut self, global_slot: usize) {
        let (c, local) = self.split_global_slot(global_slot);
        self.pools[c].prefetch_cancel_queued(local);
    }

    pub fn resize_capacities(&mut self, new_caps: [usize; 2]) -> [usize; 2] {
        self.last_evictions.clear();
        let d0 = self.pools[0].resize_capacity(new_caps[0]);
        let d1 = self.pools[1].resize_capacity(new_caps[1]);
        [d0, d1]
    }

    pub fn clear(&mut self) {
        self.pools[0].clear();
        self.pools[1].clear();
        self.last_evictions.clear();
    }

    pub fn plan_single(
        &mut self,
        layer: usize,
        experts: &[u32],
        out: &mut [SlotDecision],
    ) -> Result<SinglePlanSummary, CacheError> {
        if out.len() != experts.len() {
            return Err(CacheError::OutputLenMismatch {
                expected: experts.len(),
                got: out.len(),
            });
        }
        if layer >= self.num_layers {
            return Err(CacheError::KeyOutOfRange {
                layer,
                expert: experts.first().copied().unwrap_or(0),
                num_layers: self.num_layers,
                num_experts: self.num_experts,
            });
        }
        for &eid in experts {
            if (eid as usize) >= self.num_experts {
                return Err(CacheError::KeyOutOfRange {
                    layer,
                    expert: eid,
                    num_layers: self.num_layers,
                    num_experts: self.num_experts,
                });
            }
        }
        if experts.is_empty() {
            self.last_evictions.clear();
            return Ok(SinglePlanSummary::default());
        }

        if experts.len() <= 16 {
            let mut eids = [[0u32; 16]; 2];
            let mut pos = [[0usize; 16]; 2];
            let mut len = [0usize; 2];
            for (i, &eid) in experts.iter().enumerate() {
                let c = self.class_of(layer, eid);
                let n = len[c];
                eids[c][n] = eid;
                pos[c][n] = i;
                len[c] = n + 1;
            }
            for c in 0..2 {
                if len[c] > 0 {
                    self.pools[c].check_single_capacity(layer, &eids[c][..len[c]])?;
                }
            }
            self.last_evictions.clear();
            let mut summary = SinglePlanSummary::default();
            let mut decs = [SlotDecision::Hit(0); 16];
            for c in 0..2 {
                if len[c] == 0 {
                    continue;
                }
                let off = self.slot_offset(c);
                let s = self.pools[c].plan_single(layer, &eids[c][..len[c]], &mut decs[..len[c]])?;
                summary.hits += s.hits;
                summary.prefetch_pending += s.prefetch_pending;
                summary.misses += s.misses;
                for j in 0..len[c] {
                    out[pos[c][j]] = decs[j].offset_slot(off);
                }
                for ev in self.pools[c].last_evictions() {
                    self.last_evictions.push(EvictedSlot {
                        slot: ev.slot + off,
                        key: ev.key,
                        freq: ev.freq,
                    });
                }
            }
            return Ok(summary);
        }

        let mut eids = [Vec::new(), Vec::new()];
        let mut pos = [Vec::new(), Vec::new()];
        for (i, &eid) in experts.iter().enumerate() {
            let c = self.class_of(layer, eid);
            eids[c].push(eid);
            pos[c].push(i);
        }
        for c in 0..2 {
            if !eids[c].is_empty() {
                self.pools[c].check_single_capacity(layer, &eids[c])?;
            }
        }
        self.last_evictions.clear();
        let mut summary = SinglePlanSummary::default();
        for c in 0..2 {
            if eids[c].is_empty() {
                continue;
            }
            let off = self.slot_offset(c);
            let mut decs = vec![SlotDecision::Hit(0); eids[c].len()];
            let s = self.pools[c].plan_single(layer, &eids[c], &mut decs)?;
            summary.hits += s.hits;
            summary.prefetch_pending += s.prefetch_pending;
            summary.misses += s.misses;
            for (j, &p) in pos[c].iter().enumerate() {
                out[p] = decs[j].offset_slot(off);
            }
            for ev in self.pools[c].last_evictions() {
                self.last_evictions.push(EvictedSlot {
                    slot: ev.slot + off,
                    key: ev.key,
                    freq: ev.freq,
                });
            }
        }
        Ok(summary)
    }

    pub fn plan_grouped(
        &mut self,
        layer: usize,
        assignments: &[ExpertAssignment],
        plan: &mut GroupedPlan,
    ) -> Result<(), CacheError> {
        plan.groups.clear();
        plan.hit_groups.clear();
        plan.pending_groups.clear();
        plan.miss_groups.clear();
        plan.tokens.clear();
        plan.weights.clear();
        plan.counts.clear();
        plan.write_pos.clear();

        if layer >= self.num_layers {
            return Err(CacheError::KeyOutOfRange {
                layer,
                expert: assignments.first().map(|a| a.expert).unwrap_or(0),
                num_layers: self.num_layers,
                num_experts: self.num_experts,
            });
        }
        for a in assignments {
            if (a.expert as usize) >= self.num_experts {
                return Err(CacheError::KeyOutOfRange {
                    layer,
                    expert: a.expert,
                    num_layers: self.num_layers,
                    num_experts: self.num_experts,
                });
            }
        }
        if assignments.is_empty() {
            self.last_evictions.clear();
            return Ok(());
        }

        self.assign_scratch[0].clear();
        self.assign_scratch[1].clear();
        for &a in assignments {
            let c = self.class_of(layer, a.expert);
            self.assign_scratch[c].push(a);
        }

        for c in 0..2 {
            ExpertCache::build_grouped_csr(
                self.num_experts,
                &self.assign_scratch[c],
                &mut self.sub_plans[c],
            );
            if !self.sub_plans[c].groups.is_empty() {
                self.pools[c].check_grouped_csr_capacity(layer, &self.sub_plans[c])?;
            }
        }

        trace('G', layer, assignments.iter().map(|a| a.expert));

        self.last_evictions.clear();
        let cap0 = self.pools[0].capacity();
        for c in 0..2 {
            if self.sub_plans[c].groups.is_empty() {
                continue;
            }
            self.pools[c].commit_grouped_csr(layer, &mut self.sub_plans[c]);
            let slot_off = if c == 0 { 0 } else { cap0 };
            let grp_base = plan.groups.len();
            let tok_base = plan.tokens.len() as u32;

            plan.tokens.extend_from_slice(&self.sub_plans[c].tokens);
            plan.weights.extend_from_slice(&self.sub_plans[c].weights);
            for eg in &self.sub_plans[c].groups {
                plan.groups.push(ExpertGroup {
                    expert: eg.expert,
                    slot: eg.slot + slot_off,
                    status: eg.status,
                    tok_offset: eg.tok_offset + tok_base,
                    tok_count: eg.tok_count,
                });
            }
            for &gi in &self.sub_plans[c].hit_groups {
                plan.hit_groups.push(gi + grp_base);
            }
            for &gi in &self.sub_plans[c].pending_groups {
                plan.pending_groups.push(gi + grp_base);
            }
            for &gi in &self.sub_plans[c].miss_groups {
                plan.miss_groups.push(gi + grp_base);
            }
            for ev in self.pools[c].last_evictions() {
                self.last_evictions.push(EvictedSlot {
                    slot: ev.slot + slot_off,
                    key: ev.key,
                    freq: ev.freq,
                });
            }
        }
        Ok(())
    }
}
