use std::collections::BTreeMap;

use super::*;

pub const MAX_MULTI_POOL_CLASSES: usize = 8;

pub fn analyze_fitq_size_classes(
    layer_payload_bytes: &[&[usize]],
    num_experts: usize,
    tail_pad_bytes: usize,
) -> Option<(MultiPoolClassInfo, Vec<u8>)> {
    let num_layers = layer_payload_bytes.len();
    if num_layers == 0 || num_experts == 0 {
        return None;
    }
    let total = num_layers.checked_mul(num_experts)?;
    let mut moe_strides = Vec::with_capacity(total);
    let mut moe_layer_indices = Vec::with_capacity(num_layers);
    let mut min_stride = usize::MAX;
    let mut max_stride = 0usize;
    for (l, payloads) in layer_payload_bytes.iter().enumerate() {
        if payloads.is_empty() {
            continue;
        }
        if payloads.len() != num_experts {
            return None;
        }
        moe_layer_indices.push(l);
        for &p in *payloads {
            if p == 0 {
                return None;
            }
            let s = crate::format::align_up(p.saturating_add(tail_pad_bytes) as u64, 4096) as usize;
            min_stride = min_stride.min(s);
            max_stride = max_stride.max(s);
            moe_strides.push(s);
        }
    }
    if moe_layer_indices.is_empty() || min_stride == max_stride {
        return None;
    }
    let (info, compact_kc) = bucket_expert_strides(
        &moe_strides,
        moe_layer_indices.len(),
        num_experts,
        MAX_MULTI_POOL_CLASSES,
    );
    if info.slot_strides.len() < 2 {
        return None;
    }
    let mut key_classes = vec![0u8; total];
    for (ci, &l) in moe_layer_indices.iter().enumerate() {
        let src = &compact_kc[ci * num_experts..(ci + 1) * num_experts];
        let dst = &mut key_classes[l * num_experts..(l + 1) * num_experts];
        dst.copy_from_slice(src);
    }
    Some((info, key_classes))
}

pub fn compute_multi_pool_t2_strides(
    info: &MultiPoolClassInfo,
    key_classes: &[u8],
    layer_payload_bytes: &[&[usize]],
    num_experts: usize,
) -> Vec<usize> {
    let k = info.slot_strides.len();
    let mut max_payload_in_class = vec![0usize; k];
    for (l, payloads) in layer_payload_bytes.iter().enumerate() {
        for (e, &p) in payloads.iter().enumerate().take(num_experts) {
            let idx = l * num_experts + e;
            if let Some(&cls_u8) = key_classes.get(idx) {
                let c = cls_u8 as usize;
                if c < k {
                    max_payload_in_class[c] = max_payload_in_class[c].max(p);
                }
            }
        }
    }
    (0..k)
        .map(|c| {
            if max_payload_in_class[c] > 0 {
                max_payload_in_class[c]
                    .next_multiple_of(4096)
                    .min(info.slot_strides[c])
            } else {
                info.slot_strides[c]
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiPoolClassInfo {
    pub slot_strides: Vec<usize>,
    pub total_experts: Vec<usize>,
    pub max_layer_experts: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiPoolBudgetPlan {
    pub slot_strides: Vec<usize>,
    pub target_slots: Vec<usize>,
    pub floor_slots: Vec<usize>,
    pub slots_per_slab: Vec<usize>,
    pub pool_bytes: Vec<usize>,
    pub total_budget_bytes: usize,
}

impl MultiPoolBudgetPlan {
    #[inline]
    pub fn total_slots(&self) -> usize {
        self.target_slots.iter().copied().fold(0usize, usize::saturating_add)
    }

    #[inline]
    pub fn total_planned_bytes(&self) -> usize {
        self.pool_bytes.iter().copied().fold(0usize, usize::saturating_add)
    }
}

pub fn bucket_expert_strides(
    expert_strides: &[usize],
    num_layers: usize,
    num_experts: usize,
    max_classes: usize,
) -> (MultiPoolClassInfo, Vec<u8>) {
    let expected = num_layers.saturating_mul(num_experts);
    assert_eq!(
        expert_strides.len(),
        expected,
        "expert_strides length must equal num_layers * num_experts"
    );
    assert!(max_classes >= 1, "max_classes must be >= 1");
    assert!(
        max_classes <= MAX_MULTI_POOL_CLASSES,
        "max_classes must be <= {MAX_MULTI_POOL_CLASSES}"
    );
    if expected == 0 {
        return (
            MultiPoolClassInfo {
                slot_strides: Vec::new(),
                total_experts: Vec::new(),
                max_layer_experts: Vec::new(),
            },
            Vec::new(),
        );
    }

    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &s in expert_strides {
        assert!(s > 0, "expert stride must be > 0");
        *counts.entry(s).or_insert(0) += 1;
    }

    let mut buckets: Vec<(usize, usize)> = counts.into_iter().collect();
    while buckets.len() > max_classes {
        let mut best_i = 0usize;
        let mut best_waste = u128::MAX;
        for i in 0..buckets.len() - 1 {
            let (s_lo, c_lo) = buckets[i];
            let (s_hi, _) = buckets[i + 1];
            let waste = (c_lo as u128) * ((s_hi - s_lo) as u128);
            if waste < best_waste {
                best_waste = waste;
                best_i = i;
            }
        }
        let (_, c_lo) = buckets[best_i];
        buckets[best_i + 1].1 += c_lo;
        buckets.remove(best_i);
    }

    let k = buckets.len();
    let slot_strides: Vec<usize> = buckets.iter().map(|&(s, _)| s).collect();
    let mut total_experts = vec![0usize; k];
    let mut max_layer_experts = vec![0usize; k];
    let mut key_classes = vec![0u8; expected];

    for l in 0..num_layers {
        let mut lc = vec![0usize; k];
        for e in 0..num_experts {
            let idx = l * num_experts + e;
            let stride = expert_strides[idx];
            let cls = slot_strides.partition_point(|&bs| bs < stride);
            debug_assert!(cls < k && stride <= slot_strides[cls]);
            key_classes[idx] = cls as u8;
            total_experts[cls] += 1;
            lc[cls] += 1;
        }
        for c in 0..k {
            max_layer_experts[c] = max_layer_experts[c].max(lc[c]);
        }
    }

    (
        MultiPoolClassInfo {
            slot_strides,
            total_experts,
            max_layer_experts,
        },
        key_classes,
    )
}

pub fn plan_multi_pool_budget(
    info: &MultiPoolClassInfo,
    total_budget_bytes: usize,
    top_k: usize,
    slab_bytes: usize,
) -> MultiPoolBudgetPlan {
    let k = info.slot_strides.len();
    assert_eq!(info.total_experts.len(), k);
    assert_eq!(info.max_layer_experts.len(), k);

    let slots_per_slab: Vec<usize> = info
        .slot_strides
        .iter()
        .map(|&s| {
            let s_safe = s.max(1);
            (slab_bytes.max(s_safe) / s_safe).max(1)
        })
        .collect();

    let total_all_bytes = info
        .slot_strides
        .iter()
        .zip(info.total_experts.iter())
        .fold(0u128, |acc, (&s, &n)| acc + (s as u128) * (n as u128));

    let floor_slots: Vec<usize> = (0..k)
        .map(|c| {
            if info.total_experts[c] == 0 {
                0
            } else {
                info.max_layer_experts[c]
                    .min(top_k.max(1))
                    .max(1)
                    .min(info.total_experts[c])
            }
        })
        .collect();

    if total_all_bytes <= total_budget_bytes as u128 {
        let target_slots = info.total_experts.clone();
        let pool_bytes: Vec<usize> = (0..k)
            .map(|c| target_slots[c].saturating_mul(info.slot_strides[c]))
            .collect();
        return MultiPoolBudgetPlan {
            slot_strides: info.slot_strides.clone(),
            target_slots,
            floor_slots,
            slots_per_slab,
            pool_bytes,
            total_budget_bytes,
        };
    }

    let mut target_slots = floor_slots.clone();
    let mut used_bytes = 0usize;
    for c in 0..k {
        used_bytes = used_bytes.saturating_add(target_slots[c].saturating_mul(info.slot_strides[c]));
    }
    let rem_budget = total_budget_bytes.saturating_sub(used_bytes);
    if rem_budget > 0 {
        let mut rem_weights = vec![0u128; k];
        let mut total_weight = 0u128;
        for c in 0..k {
            let rem_n = info.total_experts[c].saturating_sub(target_slots[c]);
            let w = (rem_n as u128) * (info.slot_strides[c] as u128);
            rem_weights[c] = w;
            total_weight += w;
        }
        for c in 0..k {
            if rem_weights[c] == 0 {
                continue;
            }
            if let Some(share) = ((rem_budget as u128) * rem_weights[c]).checked_div(total_weight) {
                let extra = ((share as usize) / info.slot_strides[c])
                    .min(info.total_experts[c].saturating_sub(target_slots[c]));
                target_slots[c] += extra;
            }
        }
        let mut cur_used = 0usize;
        for c in 0..k {
            cur_used = cur_used.saturating_add(target_slots[c].saturating_mul(info.slot_strides[c]));
        }
        let mut leftover = total_budget_bytes.saturating_sub(cur_used);
        for c in 0..k {
            if info.slot_strides[c] == 0 {
                continue;
            }
            let room = info.total_experts[c].saturating_sub(target_slots[c]);
            if room == 0 {
                continue;
            }
            let extra = (leftover / info.slot_strides[c]).min(room);
            if extra > 0 {
                target_slots[c] += extra;
                leftover -= extra * info.slot_strides[c];
            }
        }
    }

    let pool_bytes: Vec<usize> = (0..k)
        .map(|c| target_slots[c].saturating_mul(info.slot_strides[c]))
        .collect();
    MultiPoolBudgetPlan {
        slot_strides: info.slot_strides.clone(),
        target_slots,
        floor_slots,
        slots_per_slab,
        pool_bytes,
        total_budget_bytes,
    }
}

pub struct MultiPoolExpertCache {
    num_layers: usize,
    num_experts: usize,
    pools: Vec<ExpertCache>,
    slot_offsets: Vec<usize>,
    key_classes: Vec<u8>,
    last_evictions: Vec<EvictedSlot>,
    assign_scratch: Vec<Vec<ExpertAssignment>>,
    sub_plans: Vec<GroupedPlan>,
}

impl MultiPoolExpertCache {
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacities: Vec<usize>,
        key_classes: Vec<u8>,
        max_grouped_assignments: usize,
    ) -> Self {
        let num_classes = capacities.len();
        assert!(
            (2..=MAX_MULTI_POOL_CLASSES).contains(&num_classes),
            "MultiPoolExpertCache requires 2..={MAX_MULTI_POOL_CLASSES} classes, got {num_classes}"
        );
        assert_eq!(
            key_classes.len(),
            num_layers.saturating_mul(num_experts),
            "key_classes length must equal num_layers * num_experts"
        );
        assert!(
            key_classes.iter().all(|&c| (c as usize) < num_classes),
            "key_classes contains out-of-range class index for {num_classes} classes"
        );

        let mut pools = Vec::with_capacity(num_classes);
        let mut slot_offsets = Vec::with_capacity(num_classes);
        let mut assign_scratch = Vec::with_capacity(num_classes);
        let mut sub_plans = Vec::with_capacity(num_classes);
        let mut acc = 0usize;
        for cap in capacities {
            slot_offsets.push(acc);
            acc += cap;
            pools.push(ExpertCache::new(ExpertCacheConfig::new(
                num_layers,
                num_experts,
                top_k,
                cap,
            )));
            assign_scratch.push(Vec::with_capacity(max_grouped_assignments));
            sub_plans.push(GroupedPlan::with_capacity(
                num_experts,
                max_grouped_assignments,
            ));
        }

        Self {
            num_layers,
            num_experts,
            pools,
            slot_offsets,
            key_classes,
            last_evictions: Vec::new(),
            assign_scratch,
            sub_plans,
        }
    }

    fn recompute_offsets(&mut self) {
        let mut acc = 0usize;
        for (i, p) in self.pools.iter().enumerate() {
            self.slot_offsets[i] = acc;
            acc += p.capacity();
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
    pub fn num_classes(&self) -> usize {
        self.pools.len()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.pools.iter().map(ExpertCache::capacity).sum()
    }

    #[inline]
    pub fn class_capacities(&self) -> Vec<usize> {
        self.pools.iter().map(ExpertCache::capacity).collect()
    }

    #[inline]
    pub fn class_of(&self, layer: usize, expert: u32) -> usize {
        self.key_classes[layer * self.num_experts + (expert as usize)] as usize
    }

    #[inline]
    fn slot_offset(&self, class: usize) -> usize {
        self.slot_offsets[class]
    }

    #[inline]
    pub fn slot_class(&self, global_slot: usize) -> usize {
        for c in (0..self.slot_offsets.len()).rev() {
            if global_slot >= self.slot_offsets[c] {
                return c;
            }
        }
        0
    }

    #[inline]
    fn split_global_slot(&self, global_slot: usize) -> (usize, usize) {
        let c = self.slot_class(global_slot);
        (c, global_slot - self.slot_offsets[c])
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        let mut combined = CacheStats::default();
        for p in &self.pools {
            combined = combined.combine(p.stats());
        }
        combined
    }

    #[inline]
    pub fn class_stats(&self) -> Vec<CacheStats> {
        self.pools.iter().map(ExpertCache::stats).collect()
    }

    #[inline]
    pub fn reset_stats(&mut self) {
        for p in &mut self.pools {
            p.reset_stats();
        }
    }

    #[inline]
    pub fn last_evictions(&self) -> &[EvictedSlot] {
        &self.last_evictions
    }

    #[inline]
    pub fn inflight_prefetches(&self) -> usize {
        self.pools.iter().map(ExpertCache::inflight_prefetches).sum()
    }

    #[inline]
    pub fn pred_protected_count(&self) -> usize {
        self.pools.iter().map(ExpertCache::pred_protected_count).sum()
    }

    #[inline]
    pub fn slot_key(&self, global_slot: usize) -> Option<ExpertKey> {
        let (c, local) = self.split_global_slot(global_slot);
        self.pools[c].slot_key(local)
    }

    pub fn empty_slots(&self) -> Vec<(u8, usize)> {
        let total_free: usize = self.pools.iter().map(ExpertCache::free_len).sum();
        let mut out = Vec::with_capacity(total_free);
        for c in 0..self.pools.len() {
            let off = self.slot_offsets[c];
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
        let off = self.slot_offsets[c];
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
        let mut total = 0usize;
        for p in &mut self.pools {
            total += p.retire_predicted_for_layer(layer);
        }
        total
    }

    #[inline]
    pub fn retire_all_predicted(&mut self) -> usize {
        let mut total = 0usize;
        for p in &mut self.pools {
            total += p.retire_all_predicted();
        }
        total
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

    pub fn resize_capacities(&mut self, new_caps: &[usize]) -> Vec<usize> {
        assert_eq!(new_caps.len(), self.pools.len());
        self.last_evictions.clear();
        let mut out = Vec::with_capacity(self.pools.len());
        for (p, &nc) in self.pools.iter_mut().zip(new_caps.iter()) {
            out.push(p.resize_capacity(nc));
        }
        self.recompute_offsets();
        out
    }

    pub fn clear(&mut self) {
        for p in &mut self.pools {
            p.clear();
        }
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

        let k = self.pools.len();
        if experts.len() <= 16 {
            let mut eids = [[0u32; 16]; MAX_MULTI_POOL_CLASSES];
            let mut pos = [[0usize; 16]; MAX_MULTI_POOL_CLASSES];
            let mut len = [0usize; MAX_MULTI_POOL_CLASSES];
            for (i, &eid) in experts.iter().enumerate() {
                let c = self.class_of(layer, eid);
                let n = len[c];
                eids[c][n] = eid;
                pos[c][n] = i;
                len[c] = n + 1;
            }
            for c in 0..k {
                if len[c] > 0 {
                    self.pools[c].check_single_capacity(layer, &eids[c][..len[c]])?;
                }
            }
            self.last_evictions.clear();
            let mut summary = SinglePlanSummary::default();
            let mut decs = [SlotDecision::Hit(0); 16];
            for c in 0..k {
                if len[c] == 0 {
                    continue;
                }
                let off = self.slot_offsets[c];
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

        let mut eids: Vec<Vec<u32>> = vec![Vec::new(); k];
        let mut pos: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (i, &eid) in experts.iter().enumerate() {
            let c = self.class_of(layer, eid);
            eids[c].push(eid);
            pos[c].push(i);
        }
        for c in 0..k {
            if !eids[c].is_empty() {
                self.pools[c].check_single_capacity(layer, &eids[c])?;
            }
        }
        self.last_evictions.clear();
        let mut summary = SinglePlanSummary::default();
        for c in 0..k {
            if eids[c].is_empty() {
                continue;
            }
            let off = self.slot_offsets[c];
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

        let k = self.pools.len();
        for buf in &mut self.assign_scratch {
            buf.clear();
        }
        for &a in assignments {
            let c = self.class_of(layer, a.expert);
            self.assign_scratch[c].push(a);
        }

        for c in 0..k {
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
        for c in 0..k {
            if self.sub_plans[c].groups.is_empty() {
                continue;
            }
            self.pools[c].commit_grouped_csr(layer, &mut self.sub_plans[c]);
            let slot_off = self.slot_offsets[c];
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
