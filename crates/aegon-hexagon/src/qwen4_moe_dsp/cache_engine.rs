use super::*;

pub(crate) fn pool_parallel_for(pool: &CpuPool, n: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    struct Ctx<'a> {
        n: usize,
        f: &'a (dyn Fn(usize, usize) + Sync),
    }
    fn worker(tid: usize, nt: usize, ctx_ptr: usize) {
        // SAFETY: `ctx_ptr` points to live `Ctx` on caller stack for the duration of `dispatch`.
        let ctx = unsafe { &*(ctx_ptr as *const Ctx<'_>) };
        let chunk = ctx.n.div_ceil(nt);
        let start = tid * chunk;
        let end = (start + chunk).min(ctx.n);
        if start < end {
            (ctx.f)(start, end);
        }
    }
    let ctx = Ctx { n, f };
    pool.dispatch(&ctx, worker);
}

#[derive(Clone, Copy)]
pub(crate) struct ExpertSlotStorage {
    #[allow(dead_code)]
    pub(crate) slab_idx: usize,
    #[allow(dead_code)]
    pub(crate) offset: usize,
    pub(crate) stride: usize,
    pub(crate) ptr: *mut u8,
    pub(crate) dsp_va: u32,
}

unsafe impl Send for ExpertSlotStorage {}
unsafe impl Sync for ExpertSlotStorage {}

pub(crate) struct HexagonCacheEngine {
    pub(crate) cache: ExpertCachePolicy,
    pub(super) direct_file: Option<DirectExpertFile>,
    pub(super) ram_tier: Option<Arc<MoeRamTier>>,
    dtype_record_bytes: [usize; 4],
    pub(super) layer_expert_dtypes: Vec<Option<Vec<ExpertDType>>>,
    pub(super) layer_fitq_payload_bytes: Vec<Option<Vec<usize>>>,
    pub(super) layer_payload_bytes: Vec<usize>,
    pub(crate) prefetch_pool: PrefetchPool,
    pub(crate) slot_stride: usize,
    pub(crate) needs_dsp_sync: Vec<bool>,
    pub(crate) needs_cpu_clean: Vec<bool>,
    pub(super) inflight_slots: Vec<(usize, usize, usize, u32, ExpertStripeSpec)>,
    pub(super) gate: PrefetchGate,
    pub(super) les_stats: PrefetchLesStats,
    last_la_submit: Option<(usize, std::time::Instant)>,
    pub(crate) grouped_plan: GroupedPlan,
    pub(crate) assignments_buf: Vec<ExpertAssignment>,
}

impl HexagonCacheEngine {
    pub(crate) fn new(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacity: usize,
        slot_stride: usize,
        prefetch_workers: usize,
    ) -> Self {
        Self::new_with_tiers(
            num_layers,
            num_experts,
            top_k,
            capacity,
            slot_stride,
            prefetch_workers,
            None,
            None,
            vec![slot_stride; num_layers],
        )
    }

    #[cfg(test)]
    pub(super) fn new_with_direct(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacity: usize,
        slot_stride: usize,
        prefetch_workers: usize,
        direct_file: Option<DirectExpertFile>,
    ) -> Self {
        Self::new_with_tiers(
            num_layers,
            num_experts,
            top_k,
            capacity,
            slot_stride,
            prefetch_workers,
            direct_file,
            None,
            vec![slot_stride; num_layers],
        )
    }

    pub(crate) fn new_with_tiers(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacity: usize,
        slot_stride: usize,
        prefetch_workers: usize,
        direct_file: Option<DirectExpertFile>,
        ram_tier: Option<Arc<MoeRamTier>>,
        layer_payload_bytes: Vec<usize>,
    ) -> Self {
        let cfg = ExpertCacheConfig::new(num_layers, num_experts, top_k, capacity);
        let prefetch_pool = if direct_file.is_some() {
            PrefetchPool::new_direct(capacity)
        } else {
            PrefetchPool::new(capacity, prefetch_workers)
        };
        Self {
            cache: ExpertCachePolicy::Single(ExpertCache::new(cfg)),
            direct_file,
            ram_tier,
            dtype_record_bytes: [0; 4],
            layer_expert_dtypes: vec![None; num_layers],
            layer_fitq_payload_bytes: vec![None; num_layers],
            layer_payload_bytes,
            prefetch_pool,
            slot_stride,
            needs_dsp_sync: vec![false; capacity],
            needs_cpu_clean: vec![false; capacity],
            inflight_slots: Vec::with_capacity(64),
            gate: PrefetchGate::from_env(),
            les_stats: PrefetchLesStats::default(),
            last_la_submit: None,
            grouped_plan: GroupedPlan::with_capacity(num_experts, Q4_PREFILL_MAX_B * top_k),
            assignments_buf: Vec::with_capacity(Q4_PREFILL_MAX_B * top_k),
        }
    }

    pub(crate) fn new_two_pool(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacities: [usize; 2],
        key_classes: Vec<u8>,
        max_slot_stride: usize,
        prefetch_workers: usize,
        direct_file: Option<DirectExpertFile>,
        ram_tier: Option<Arc<MoeRamTier>>,
        layer_payload_bytes: Vec<usize>,
    ) -> Self {
        let total_cap = capacities[0].saturating_add(capacities[1]);
        let prefetch_pool = if direct_file.is_some() {
            PrefetchPool::new_direct(total_cap)
        } else {
            PrefetchPool::new(total_cap, prefetch_workers)
        };
        let tp = TwoPoolExpertCache::new(
            num_layers,
            num_experts,
            top_k,
            capacities,
            key_classes,
            Q4_PREFILL_MAX_B * top_k,
        );
        Self {
            cache: ExpertCachePolicy::TwoPool(tp),
            direct_file,
            ram_tier,
            dtype_record_bytes: [0; 4],
            layer_expert_dtypes: vec![None; num_layers],
            layer_fitq_payload_bytes: vec![None; num_layers],
            layer_payload_bytes,
            prefetch_pool,
            slot_stride: max_slot_stride,
            needs_dsp_sync: vec![false; total_cap],
            needs_cpu_clean: vec![false; total_cap],
            inflight_slots: Vec::with_capacity(64),
            gate: PrefetchGate::from_env(),
            les_stats: PrefetchLesStats::default(),
            last_la_submit: None,
            grouped_plan: GroupedPlan::with_capacity(num_experts, Q4_PREFILL_MAX_B * top_k),
            assignments_buf: Vec::with_capacity(Q4_PREFILL_MAX_B * top_k),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_multi_pool(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacities: Vec<usize>,
        key_classes: Vec<u8>,
        max_slot_stride: usize,
        prefetch_workers: usize,
        direct_file: Option<DirectExpertFile>,
        ram_tier: Option<Arc<MoeRamTier>>,
        layer_payload_bytes: Vec<usize>,
    ) -> Self {
        let total_cap: usize = capacities.iter().copied().sum();
        let prefetch_pool = if direct_file.is_some() {
            PrefetchPool::new_direct(total_cap)
        } else {
            PrefetchPool::new(total_cap, prefetch_workers)
        };
        let mp = MultiPoolExpertCache::new(
            num_layers,
            num_experts,
            top_k,
            capacities,
            key_classes,
            Q4_PREFILL_MAX_B * top_k,
        );
        Self {
            cache: ExpertCachePolicy::MultiPool(mp),
            direct_file,
            ram_tier,
            dtype_record_bytes: [0; 4],
            layer_expert_dtypes: vec![None; num_layers],
            layer_fitq_payload_bytes: vec![None; num_layers],
            layer_payload_bytes,
            prefetch_pool,
            slot_stride: max_slot_stride,
            needs_dsp_sync: vec![false; total_cap],
            needs_cpu_clean: vec![false; total_cap],
            inflight_slots: Vec::with_capacity(64),
            gate: PrefetchGate::from_env(),
            les_stats: PrefetchLesStats::default(),
            last_la_submit: None,
            grouped_plan: GroupedPlan::with_capacity(num_experts, Q4_PREFILL_MAX_B * top_k),
            assignments_buf: Vec::with_capacity(Q4_PREFILL_MAX_B * top_k),
        }
    }

    #[inline]
    fn payload_len_for_key(&self, key: ExpertKey) -> usize {
        let l = key.layer as usize;
        if let Some(Some(fb)) = self.layer_fitq_payload_bytes.get(l)
            && let Some(&len) = fb.get(key.expert as usize)
        {
            return len;
        }
        if let Some(Some(dts)) = self.layer_expert_dtypes.get(l)
            && let Some(&dt) = dts.get(key.expert as usize)
        {
            return self.dtype_record_bytes[dt.fmt_id() as usize];
        }
        self.layer_payload_bytes
            .get(l)
            .copied()
            .unwrap_or(self.slot_stride)
    }

    #[inline]
    pub(crate) fn set_fitq_expert_payloads(&mut self, expert_names: &[ExpertNames]) {
        self.layer_fitq_payload_bytes = vec![None; self.layer_payload_bytes.len().max(expert_names.len())];
        for (l, en) in expert_names.iter().enumerate() {
            if en.is_fitq
                && l < self.layer_fitq_payload_bytes.len()
            {
                self.layer_fitq_payload_bytes[l] = en.fitq_payload_bytes.clone();
            }
        }
    }

    #[inline]
    pub(crate) fn set_mixed_expert_payloads(
        &mut self,
        hs: usize,
        inter: usize,
        expert_names: &[ExpertNames],
    ) {
        self.set_mixed_expert_payloads_offset(hs, inter, 0, expert_names.len(), expert_names);
    }

    #[inline]
    pub(crate) fn set_mixed_expert_payloads_offset(
        &mut self,
        hs: usize,
        inter: usize,
        first_moe_layer: usize,
        num_layers: usize,
        expert_names: &[ExpertNames],
    ) {
        self.dtype_record_bytes = [
            ExpertDType::Q2G64.record_bytes(hs, inter),
            ExpertDType::Q2G32.record_bytes(hs, inter),
            ExpertDType::Q3G32.record_bytes(hs, inter),
            ExpertDType::Q4G32.record_bytes(hs, inter),
        ];
        self.layer_expert_dtypes = vec![None; num_layers];
        for (rel, en) in expert_names.iter().enumerate() {
            let l = first_moe_layer + rel;
            if l < num_layers {
                self.layer_expert_dtypes[l] = en.aegon_mixed_dtypes.clone();
            }
        }
    }

    #[inline]
    pub(super) fn ram_tier_stats(&self) -> Option<RamTierStats> {
        self.ram_tier.as_ref().map(|t| t.stats())
    }

    #[inline]
    pub(super) fn check_t2_pressure_now(&self, pinned_bytes: u64) -> usize {
        self.ram_tier
            .as_ref()
            .map(|t| t.check_pressure_now(pinned_bytes))
            .unwrap_or(0)
    }

    #[inline]
    pub(super) fn maybe_check_t2_pressure(&self, pinned_bytes: u64) -> usize {
        self.ram_tier
            .as_ref()
            .map(|t| t.maybe_check_pressure(pinned_bytes))
            .unwrap_or(0)
    }

    pub(crate) fn resolve_misses_against_t2(
        &self,
        storage: &[ExpertSlotStorage],
        layer: usize,
        default_payload_bytes: usize,
        misses: &[(usize, usize, u32)],
        evictions: &[EvictedSlot],
        filled: &mut [bool],
    ) {
        let _ = self.resolve_misses_against_t2_inner(
            storage,
            layer,
            default_payload_bytes,
            misses,
            evictions,
            filled,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_misses_against_t2_inner(
        &self,
        storage: &[ExpertSlotStorage],
        layer: usize,
        default_payload_bytes: usize,
        misses: &[(usize, usize, u32)],
        evictions: &[EvictedSlot],
        filled: &mut [bool],
        deferred: bool,
    ) -> Option<T2PendingBatch> {
        let t2 = self.ram_tier.as_ref()?;
        if misses.is_empty() {
            return None;
        }
        let len_for_new = |key: ExpertKey| -> usize {
            if let Some(Some(fb)) = self.layer_fitq_payload_bytes.get(key.layer as usize)
                && let Some(&len) = fb.get(key.expert as usize)
            {
                return len;
            }
            if let Some(Some(dts)) = self.layer_expert_dtypes.get(key.layer as usize)
                && let Some(&dt) = dts.get(key.expert as usize)
            {
                return self.dtype_record_bytes[dt.fmt_id() as usize];
            }
            default_payload_bytes
        };

        let mut ev_sorted: Vec<EvictedSlot> = Vec::new();
        if evictions.len() > 8 {
            ev_sorted.extend_from_slice(evictions);
            ev_sorted.sort_unstable_by_key(|ev| ev.slot);
        }
        let find_ev = |slot: usize| -> Option<EvictedSlot> {
            if !ev_sorted.is_empty() {
                ev_sorted
                    .binary_search_by_key(&slot, |ev| ev.slot)
                    .ok()
                    .map(|idx| ev_sorted[idx])
            } else {
                evictions.iter().copied().find(|ev| ev.slot == slot)
            }
        };

        let m_len = misses.len();
        if m_len == 1 {
            let (ci, slot, eid) = misses[0];
            let new_key = ExpertKey::new(layer, eid);
            let new_len = len_for_new(new_key);
            let slot_stride = storage[slot].stride;
            debug_assert!(
                new_len <= slot_stride,
                "T2 promote new_len {new_len} > slot stride {slot_stride}"
            );
            if new_len > slot_stride {
                return None;
            }
            // SAFETY: caller guarantees `storage[slot].ptr` is exclusively owned for `slot_stride` bytes.
            let slot_buf = unsafe { std::slice::from_raw_parts_mut(storage[slot].ptr, slot_stride) };
            let hit = if let Some(ev) = find_ev(slot) {
                let old_len = self.payload_len_for_key(ev.key);
                debug_assert!(
                    old_len <= slot_stride,
                    "T2 demote old_len {old_len} > slot stride {slot_stride}"
                );
                if old_len > slot_stride {
                    try_promote_from_ram_tier(
                        Some(t2.as_ref()),
                        new_key,
                        &mut slot_buf[..new_len],
                        false,
                    )
                } else {
                    swap_or_demote_ram_tier(
                        Some(t2.as_ref()),
                        ev.key,
                        ev.freq,
                        old_len,
                        new_key,
                        new_len,
                        slot_buf,
                        false,
                    )
                }
            } else {
                try_promote_from_ram_tier(
                    Some(t2.as_ref()),
                    new_key,
                    &mut slot_buf[..new_len],
                    false,
                )
            };
            if hit {
                self.zero_hvx_tail(storage, slot, new_len);
                if self.prefetch_pool.clean_dcache() {
                    cache_write_back(storage[slot].ptr, (new_len + 128).min(slot_stride));
                }
                filled[ci] = true;
            }
            return None;
        }
        let mut ci_map: Vec<usize> = Vec::with_capacity(m_len);
        let mut old_items: Vec<Option<(ExpertKey, u8, usize)>> = Vec::with_capacity(m_len);
        let mut new_keys: Vec<ExpertKey> = Vec::with_capacity(m_len);
        let mut new_lens: Vec<usize> = Vec::with_capacity(m_len);
        let mut t1_ptrs: Vec<*mut u8> = Vec::with_capacity(m_len);
        let mut t1_strides: Vec<usize> = Vec::with_capacity(m_len);

        for &(ci, slot, eid) in misses {
            let new_key = ExpertKey::new(layer, eid);
            let new_len = len_for_new(new_key);
            let slot_stride = storage[slot].stride;
            debug_assert!(
                new_len <= slot_stride,
                "T2 promote new_len {new_len} > slot stride {slot_stride}"
            );
            if new_len > slot_stride {
                continue;
            }
            let old_item = find_ev(slot).and_then(|ev| {
                let old_len = self.payload_len_for_key(ev.key);
                debug_assert!(
                    old_len <= slot_stride,
                    "T2 demote old_len {old_len} > slot stride {slot_stride}"
                );
                if old_len <= slot_stride {
                    Some((ev.key, ev.freq, old_len))
                } else {
                    None
                }
            });
            ci_map.push(ci);
            old_items.push(old_item);
            new_keys.push(new_key);
            new_lens.push(new_len);
            t1_ptrs.push(storage[slot].ptr);
            t1_strides.push(slot_stride);
        }

        if ci_map.is_empty() {
            return None;
        }
        let mut hits = vec![false; ci_map.len()];
        let clean_dcache = self.prefetch_pool.clean_dcache();
        let on_hit = move |t1_ptr: *mut u8, new_len: usize, slot_stride: usize| {
            let tail_end = (new_len + 128).min(slot_stride);
            if new_len < tail_end {
                // SAFETY: `t1_ptr` is exclusively owned for this slot and `tail_end <= slot_stride`.
                unsafe {
                    std::ptr::write_bytes(t1_ptr.add(new_len), 0, tail_end - new_len);
                }
            }
            if clean_dcache {
                cache_write_back(t1_ptr, tail_end);
            }
        };
        let pending = if deferred {
            let (_, pending_opt) = t2.plan_resolve_batch(
                &old_items,
                &new_keys,
                &new_lens,
                &t1_ptrs,
                &t1_strides,
                &mut hits,
                &on_hit,
            );
            pending_opt.map(|p| T2PendingBatch::new(Arc::clone(t2), p, clean_dcache))
        } else {
            aegon_core::moe_prefetch::resolve_ram_tier_batch_with_runner(
                Some(t2.as_ref()),
                &old_items,
                &new_keys,
                &new_lens,
                &t1_ptrs,
                &t1_strides,
                &mut hits,
                on_hit,
                None,
            );
            None
        };
        for (idx, &is_hit) in hits.iter().enumerate() {
            if is_hit {
                filled[ci_map[idx]] = true;
            }
        }
        pending
    }

    #[inline]
    pub(crate) fn direct_pool(&self) -> Option<&PrefetchPool> {
        self.direct_file.as_ref().map(|_| &self.prefetch_pool)
    }

    #[inline]
    pub(super) fn direct_io_stats(&self) -> Option<(&'static str, DirectIoStatsSnapshot)> {
        self.direct_file
            .as_ref()
            .map(|df| (df.active_path_label(), df.stats()))
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    #[inline]
    pub(crate) fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    #[inline]
    fn zero_hvx_tail(&self, storage: &[ExpertSlotStorage], slot: usize, payload_bytes: usize) {
        let stride = storage[slot].stride;
        debug_assert!(
            payload_bytes <= stride,
            "zero_hvx_tail: payload_bytes {payload_bytes} > slot stride {stride}"
        );
        let dst = unsafe { std::slice::from_raw_parts_mut(storage[slot].ptr, stride) };
        let tail_end = (payload_bytes + 128).min(stride);
        if payload_bytes < tail_end {
            dst[payload_bytes..tail_end].fill(0);
        }
    }

    #[inline]
    fn finish_prefetched_slot(
        &mut self,
        storage: &[ExpertSlotStorage],
        slot: usize,
        payload_bytes: usize,
        stripe: ExpertStripeSpec,
    ) {
        let stride = storage[slot].stride;
        let tail_end = (payload_bytes + 128).min(stride);
        let striped = stripe.exp_fmt == EXP_FMT_Q4_STRIPE || stripe.exp_fmt == EXP_FMT_Q3_STRIPE;
        if striped {
            let dst = unsafe { std::slice::from_raw_parts_mut(storage[slot].ptr, stride) };
            stripe_expert_slot_in_place(dst, stripe);
        }
        self.zero_hvx_tail(storage, slot, payload_bytes);
        if self.prefetch_pool.clean_dcache() {
            if striped || !self.prefetch_pool.slot_was_dcache_cleaned(slot) {
                cache_write_back(storage[slot].ptr, tail_end);
            } else if payload_bytes < tail_end {
                // SAFETY: `payload_bytes < tail_end <= stride` inside `storage[slot].ptr`.
                let tail_ptr = unsafe { storage[slot].ptr.add(payload_bytes) };
                cache_write_back(tail_ptr, tail_end - payload_bytes);
            }
            self.needs_cpu_clean[slot] = false;
        } else {
            self.needs_cpu_clean[slot] = true;
        }
    }

    pub(crate) fn reap_completed_prefetches(&mut self, storage: &[ExpertSlotStorage]) {
        let mut i = 0;
        while i < self.inflight_slots.len() {
            let (slot, payload_bytes, _, _, stripe) = self.inflight_slots[i];
            match self.prefetch_pool.try_ready(slot) {
                PrefetchStatus::InFlight => {
                    i += 1;
                }
                PrefetchStatus::Ready => {
                    self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                    self.cache.prefetch_complete(slot);
                    self.inflight_slots.swap_remove(i);
                }
                PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                    self.cache.prefetch_cancel(slot);
                    self.needs_dsp_sync[slot] = false;
                    self.inflight_slots.swap_remove(i);
                }
                PrefetchStatus::Idle => {
                    self.inflight_slots.swap_remove(i);
                }
            }
        }
    }

    fn prepare_layer_prefetches(
        &mut self,
        storage: &[ExpertSlotStorage],
        layer: usize,
        picked_eids: &[u32],
    ) {
        if let Some((tgt, t0)) = self.last_la_submit
            && tgt == layer
        {
            self.gate.record_window_us(t0.elapsed().as_secs_f64() * 1e6);
            self.last_la_submit = None;
        }
        let mut i = 0usize;
        while i < self.inflight_slots.len() {
            let (slot, payload_bytes, target_layer, eid, stripe) = self.inflight_slots[i];
            if target_layer > layer {
                match self.prefetch_pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                        self.cache.prefetch_complete(slot);
                        self.inflight_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                        self.cache.prefetch_cancel(slot);
                        self.needs_dsp_sync[slot] = false;
                        self.inflight_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::Idle => {
                        self.inflight_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::InFlight => {
                        i += 1;
                        continue;
                    }
                }
            }

            let is_picked = target_layer == layer && picked_eids.contains(&eid);
            if !is_picked {
                if self.prefetch_pool.cancel_slot(slot) {
                    self.cache.prefetch_cancel_queued(slot);
                    self.needs_dsp_sync[slot] = false;
                    self.les_stats.cancelled_stale += 1;
                    self.inflight_slots.swap_remove(i);
                    continue;
                }
                match self.prefetch_pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                        self.cache.prefetch_complete(slot);
                        self.inflight_slots.swap_remove(i);
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                        self.cache.prefetch_cancel(slot);
                        self.needs_dsp_sync[slot] = false;
                        self.inflight_slots.swap_remove(i);
                    }
                    PrefetchStatus::Idle => {
                        self.inflight_slots.swap_remove(i);
                    }
                    PrefetchStatus::InFlight => {
                        i += 1;
                    }
                }
            } else {
                match self.prefetch_pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                        self.cache.prefetch_complete(slot);
                        self.inflight_slots.swap_remove(i);
                    }
                    PrefetchStatus::InFlight => {
                        if self.prefetch_pool.cancel_slot(slot) {
                            self.cache.prefetch_cancel_queued(slot);
                            self.needs_dsp_sync[slot] = false;
                            self.les_stats.cancelled_for_demand += 1;
                            self.inflight_slots.swap_remove(i);
                        } else {
                            i += 1;
                        }
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) | PrefetchStatus::Idle => {
                        self.cache.prefetch_cancel_queued(slot);
                        self.needs_dsp_sync[slot] = false;
                        self.inflight_slots.swap_remove(i);
                    }
                }
            }
        }
    }

    #[inline]
    fn retire_layer_predictions(&mut self, layer: usize) {
        let _ = self.cache.retire_predicted_for_layer(layer);
        if let Some(ref t2) = self.ram_tier {
            let _ = t2.retire_predicted_for_layer(layer);
        }
    }

    pub(crate) fn cancel_all_inflight(&mut self) {
        while let Some((slot, _, _, _, _)) = self.inflight_slots.pop() {
            let was_queued = self.prefetch_pool.cancel_slot(slot);
            if !was_queued {
                let _ = self.prefetch_pool.cancel_and_wait(slot);
                self.cache.prefetch_cancel(slot);
            } else {
                self.cache.prefetch_cancel_queued(slot);
                self.les_stats.cancelled_stale += 1;
            }
            self.needs_dsp_sync[slot] = false;
        }
        self.cache.retire_all_predicted();
        if let Some(ref t2) = self.ram_tier {
            t2.retire_all_predicted();
        }
        self.last_la_submit = None;
    }

    pub(crate) fn await_pending_slot_with_stripe(
        &mut self,
        storage: &[ExpertSlotStorage],
        slot: usize,
        payload_bytes: usize,
        stripe: ExpertStripeSpec,
    ) -> bool {
        let outcome = match self.prefetch_pool.try_ready(slot) {
            PrefetchStatus::Ready => PrefetchOutcome::Ready,
            PrefetchStatus::InFlight => {
                let t0 = std::time::Instant::now();
                let out = self.prefetch_pool.wait_slot(slot);
                let ns = t0.elapsed().as_nanos() as u64;
                self.les_stats.wait_ns += ns;
                self.les_stats.wait_events += 1;
                if moe_prof::on() {
                    moe_prof::WAIT_PREFETCH.add_ns(ns);
                }
                out
            }
            _ => self.prefetch_pool.wait_slot(slot),
        };
        let eff_stripe = if let Some(pos) = self.inflight_slots.iter().position(|&(s, _, _, _, _)| s == slot) {
            let (_, _, _, _, s_meta) = self.inflight_slots.swap_remove(pos);
            if s_meta.exp_fmt != 0 { s_meta } else { stripe }
        } else {
            stripe
        };
        match outcome {
            PrefetchOutcome::Ready => {
                self.finish_prefetched_slot(storage, slot, payload_bytes, eff_stripe);
                self.cache.prefetch_complete(slot);
                true
            }
            PrefetchOutcome::Cancelled | PrefetchOutcome::Failed(_) | PrefetchOutcome::Idle => {
                self.cache.prefetch_complete(slot);
                false
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn await_pending_slot(
        &mut self,
        storage: &[ExpertSlotStorage],
        slot: usize,
        payload_bytes: usize,
    ) -> bool {
        self.await_pending_slot_with_stripe(storage, slot, payload_bytes, ExpertStripeSpec::default())
    }

    fn submit_one_flash_prefetch<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        target_layer: usize,
        eid: u32,
        stripe: ExpertStripeSpec,
        mut build_src: F,
    ) -> bool
    where
        F: FnMut(u32) -> Option<(PrefetchSrc, usize)>,
    {
        let Some((slot, ev_opt)) = self.cache.prefetch_reserve_with_eviction(target_layer, eid)
        else {
            return false;
        };
        let slot_stride = storage[slot].stride;
        if let Some(ref t2) = self.ram_tier
            && let Some(ev) = ev_opt
        {
            let old_len = self.payload_len_for_key(ev.key);
            debug_assert!(old_len <= slot_stride, "prefetch demote old_len {old_len} > slot stride {slot_stride}");
            if old_len <= slot_stride {
                let slot_buf = unsafe { std::slice::from_raw_parts(storage[slot].ptr, old_len) };
                let _ = t2.demote(ev.key, slot_buf, ev.freq);
            }
        }
        let Some((src, payload_bytes)) = build_src(eid) else {
            self.cache.prefetch_cancel_queued(slot);
            return false;
        };
        if validate_slot_payload_fits(payload_bytes, slot_stride, "flash prefetch").is_err() {
            self.cache.prefetch_cancel_queued(slot);
            return false;
        }
        let job = PrefetchJob {
            slot,
            src,
            dst: storage[slot].ptr,
            len: slot_stride,
        };
        // SAFETY: `cache.prefetch_reserve` exclusively pins `slot` in `SlotState::Prefetching`
        // so no demand reader or writer aliases `storage[slot].ptr` until `wait_slot`/`cancel_and_wait`.
        match unsafe { self.prefetch_pool.submit(job) } {
            Ok(()) => {
                self.needs_dsp_sync[slot] = true;
                self.inflight_slots
                    .push((slot, payload_bytes, target_layer, eid, stripe));
                true
            }
            Err(_) => {
                self.cache.prefetch_cancel_queued(slot);
                self.needs_dsp_sync[slot] = false;
                false
            }
        }
    }

    pub(super) fn submit_prefetches_gated<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        next_layer: usize,
        predicted: &[(u32, f32)],
        stripe: ExpertStripeSpec,
        use_gate: bool,
        mut build_src: F,
    ) -> usize
    where
        F: FnMut(u32) -> Option<(PrefetchSrc, usize)>,
    {
        self.reap_completed_prefetches(storage);
        let ema_read_us = self.prefetch_pool.ema_read_us();
        let io_depth_base = self.prefetch_pool.pending_io_depth();
        let window_us = self.gate.layer_window_us();
        let mut issued = 0usize;

        for &(eid, prob) in predicted {
            if self.cache.peek(next_layer, eid).is_some() {
                let _ = self.cache.protect_predicted(next_layer, eid);
                self.les_stats.resident_protected += 1;
                continue;
            }
            if let Some(ref t2) = self.ram_tier
                && t2.contains_and_protect(ExpertKey::new(next_layer, eid))
            {
                self.les_stats.resident_protected += 1;
                continue;
            }
            if use_gate
                && !self.gate.should_prefetch_flash(
                    prob,
                    ema_read_us,
                    io_depth_base + issued,
                    window_us,
                    issued,
                )
            {
                self.les_stats.gated_out += 1;
                continue;
            }
            if self.submit_one_flash_prefetch(
                storage,
                next_layer,
                eid,
                stripe,
                &mut build_src,
            ) {
                issued += 1;
                self.les_stats.submitted += 1;
            }
        }
        let t2_prot = self
            .ram_tier
            .as_ref()
            .map(|t| t.pred_protected_count())
            .unwrap_or(0);
        self.les_stats
            .observe_protected(self.cache.pred_protected_count(), t2_prot);
        self.last_la_submit = Some((next_layer, std::time::Instant::now()));
        issued
    }

    pub(crate) fn submit_prefetches_with_stripe<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        next_layer: usize,
        predicted_eids: &[u32],
        payload_bytes: usize,
        stripe: ExpertStripeSpec,
        mut build_src: F,
    ) -> usize
    where
        F: FnMut(u32) -> Option<PrefetchSrc>,
    {
        let pairs: Vec<(u32, f32)> = predicted_eids.iter().map(|&e| (e, 1.0)).collect();
        self.submit_prefetches_gated(storage, next_layer, &pairs, stripe, false, |eid| {
            build_src(eid).map(|s| (s, payload_bytes))
        })
    }

    pub(super) fn submit_warmup_prefetches<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        per_layer_preds: &[Vec<(u32, f32)>],
        mut build_layer_src: F,
    ) -> usize
    where
        F: FnMut(usize, u32) -> Option<(PrefetchSrc, usize, ExpertStripeSpec)>,
    {
        if per_layer_preds.is_empty() {
            return 0;
        }
        self.cache.retire_all_predicted();
        if let Some(ref t2) = self.ram_tier {
            t2.retire_all_predicted();
        }
        let mut i = 0usize;
        while i < self.inflight_slots.len() {
            let (slot, payload_bytes, _, _, stripe) = self.inflight_slots[i];
            if self.prefetch_pool.cancel_slot(slot) {
                self.cache.prefetch_cancel_queued(slot);
                self.needs_dsp_sync[slot] = false;
                self.les_stats.cancelled_stale += 1;
                self.inflight_slots.swap_remove(i);
            } else if self.prefetch_pool.try_ready(slot) == PrefetchStatus::Ready {
                self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                self.cache.prefetch_complete(slot);
                self.inflight_slots.swap_remove(i);
            } else {
                i += 1;
            }
        }
        self.last_la_submit = None;

        let per_layer_prot_cap = self.gate.cfg.warmup_max_per_layer.max(2);
        for (layer, preds) in per_layer_preds.iter().enumerate() {
            let mut protected_in_layer = 0usize;
            for &(eid, _) in preds {
                if protected_in_layer >= per_layer_prot_cap {
                    break;
                }
                if self.cache.peek(layer, eid).is_some() {
                    if self.cache.protect_predicted(layer, eid) {
                        self.les_stats.resident_protected += 1;
                        protected_in_layer += 1;
                    }
                } else if let Some(ref t2) = self.ram_tier
                    && t2.contains_and_protect(ExpertKey::new(layer, eid))
                {
                    self.les_stats.resident_protected += 1;
                    protected_in_layer += 1;
                }
            }
        }

        let ema_read_us = self.prefetch_pool.ema_read_us();
        let io_depth = self.prefetch_pool.pending_io_depth();
        let cache_ref = &self.cache;
        let t2_ref = self.ram_tier.as_deref();
        let candidates = plan_prefill_warmup(
            per_layer_preds,
            &self.gate,
            ema_read_us,
            io_depth,
            self.gate.cfg.warmup_max_total,
            |l, e| {
                cache_ref.peek(l, e).is_some()
                    || t2_ref.is_some_and(|t2| t2.contains(ExpertKey::new(l, e)))
            },
        );

        let mut submitted = 0usize;
        for cand in candidates {
            let Some((src, payload_bytes, stripe)) = build_layer_src(cand.layer, cand.expert) else {
                continue;
            };
            let mut src_opt = Some((src, payload_bytes));
            if self.submit_one_flash_prefetch(
                storage,
                cand.layer,
                cand.expert,
                stripe,
                |_| src_opt.take(),
            ) {
                submitted += 1;
                self.les_stats.warmup_submitted += 1;
                self.les_stats.submitted += 1;
            }
        }
        let t2_prot = self
            .ram_tier
            .as_ref()
            .map(|t| t.pred_protected_count())
            .unwrap_or(0);
        self.les_stats
            .observe_protected(self.cache.pred_protected_count(), t2_prot);
        submitted
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn submit_prefetches<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        next_layer: usize,
        predicted_eids: &[u32],
        payload_bytes: usize,
        build_src: F,
    ) -> usize
    where
        F: FnMut(u32) -> Option<PrefetchSrc>,
    {
        self.submit_prefetches_with_stripe(
            storage,
            next_layer,
            predicted_eids,
            payload_bytes,
            ExpertStripeSpec::default(),
            build_src,
        )
    }

    pub(crate) fn plan_decode_layer<'a>(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        top_idx: &[u32],
        top_w: &[f32],
    ) -> Result<LayerExpertPlan<'a>, String> {
        let k_len = top_idx.len();
        let mut decisions = [SlotDecision::Hit(0); 16];
        self.plan_single_with_retry(storage, layer, top_idx, &mut decisions[..k_len])?;

        let mut filled_from_t2 = [false; 16];
        if self.ram_tier.is_some() {
            let mut miss_list: Vec<(usize, usize, u32)> = Vec::with_capacity(k_len);
            for k in 0..k_len {
                if let SlotDecision::Miss(slot) = decisions[k] {
                    miss_list.push((k, slot, top_idx[k]));
                }
            }
            if !miss_list.is_empty() {
                let evictions = self.cache.last_evictions();
                self.resolve_misses_against_t2(
                    storage,
                    layer,
                    en.max_payload_bytes(),
                    &miss_list,
                    evictions,
                    &mut filled_from_t2[..k_len],
                );
            }
        }

        let stripe = en.stripe_spec();
        let mut hits = Vec::with_capacity(k_len);
        let mut miss_exec = Vec::with_capacity(k_len);
        let mut hit_dtypes = Vec::with_capacity(k_len);
        let mut miss_dtypes = Vec::with_capacity(k_len);
        let mut miss_ptrs = Vec::with_capacity(k_len);
        let mut miss_vas = Vec::with_capacity(k_len);
        let mut miss_sync_lens = Vec::with_capacity(k_len);
        let mut miss_slot_strides = Vec::with_capacity(k_len);
        let mut miss_jobs = Vec::with_capacity(k_len);
        let mut synced_slots: Vec<usize> = Vec::with_capacity(k_len);

        for k in 0..k_len {
            let eid = top_idx[k];
            let w = top_w[k];
            let slot_k = k as u8;
            let dtype = en.expert_dtype(eid);
            match decisions[k] {
                SlotDecision::Hit(slot) => {
                    let st = &storage[slot];
                    if self.needs_dsp_sync[slot] {
                        let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                        validate_slot_payload_fits(payload_bytes, st.stride, "decode hit sync")?;
                        let sync_len = (payload_bytes + 128).min(st.stride);
                        if self.needs_cpu_clean[slot] {
                            cache_write_back(st.ptr, sync_len);
                            self.needs_cpu_clean[slot] = false;
                        }
                        self.needs_dsp_sync[slot] = false;
                        miss_exec.push((st.dsp_va, w, slot_k));
                        miss_dtypes.push(dtype);
                        if !synced_slots.contains(&slot) {
                            synced_slots.push(slot);
                            miss_ptrs.push(st.ptr as usize);
                            miss_vas.push(st.dsp_va);
                            miss_sync_lens.push(sync_len);
                            miss_slot_strides.push(st.stride);
                        }
                    } else if synced_slots.contains(&slot) {
                        miss_exec.push((st.dsp_va, w, slot_k));
                        miss_dtypes.push(dtype);
                    } else {
                        hits.push((st.dsp_va, w, slot_k));
                        hit_dtypes.push(dtype);
                    }
                }
                SlotDecision::PrefetchPending(slot) => {
                    let st = &storage[slot];
                    if synced_slots.contains(&slot) {
                        miss_exec.push((st.dsp_va, w, slot_k));
                        miss_dtypes.push(dtype);
                        continue;
                    }
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                    validate_slot_payload_fits(payload_bytes, st.stride, "decode prefetch pending")?;
                    let sync_len = (payload_bytes + 128).min(st.stride);
                    let ready =
                        self.await_pending_slot_with_stripe(storage, slot, payload_bytes, stripe);
                    if ready && self.needs_cpu_clean[slot] {
                        cache_write_back(st.ptr, sync_len);
                        self.needs_cpu_clean[slot] = false;
                    }
                    self.needs_dsp_sync[slot] = false;
                    synced_slots.push(slot);
                    miss_exec.push((st.dsp_va, w, slot_k));
                    miss_dtypes.push(dtype);
                    miss_ptrs.push(st.ptr as usize);
                    miss_vas.push(st.dsp_va);
                    miss_sync_lens.push(sync_len);
                    miss_slot_strides.push(st.stride);
                    if !ready {
                        let dst = unsafe { std::slice::from_raw_parts_mut(st.ptr, payload_bytes) };
                        if try_promote_from_ram_tier(
                            self.ram_tier.as_deref(),
                            ExpertKey::new(layer, eid),
                            dst,
                            false,
                        ) {
                            self.zero_hvx_tail(storage, slot, payload_bytes);
                            cache_write_back(st.ptr, sync_len);
                            self.needs_cpu_clean[slot] = false;
                        } else {
                            let src = build_miss_src(
                                weights,
                                layer,
                                en,
                                eid,
                                self.direct_file.as_ref(),
                            )?;
                            miss_jobs.push(MissJob {
                                dst_addr: st.ptr as usize,
                                slot_stride: st.stride,
                                src,
                            });
                            self.les_stats.demand_flash_reads += 1;
                        }
                    }
                }
                SlotDecision::Miss(slot) => {
                    let st = &storage[slot];
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                    validate_slot_payload_fits(payload_bytes, st.stride, "decode miss")?;
                    let sync_len = (payload_bytes + 128).min(st.stride);
                    self.needs_dsp_sync[slot] = false;
                    self.needs_cpu_clean[slot] = false;
                    synced_slots.push(slot);
                    miss_exec.push((st.dsp_va, w, slot_k));
                    miss_dtypes.push(dtype);
                    miss_ptrs.push(st.ptr as usize);
                    miss_vas.push(st.dsp_va);
                    miss_sync_lens.push(sync_len);
                    miss_slot_strides.push(st.stride);
                    if !filled_from_t2[k] {
                        let src = build_miss_src(
                            weights,
                            layer,
                            en,
                            eid,
                            self.direct_file.as_ref(),
                        )?;
                        miss_jobs.push(MissJob {
                            dst_addr: st.ptr as usize,
                            slot_stride: st.stride,
                            src,
                        });
                        self.les_stats.demand_flash_reads += 1;
                    }
                }
                SlotDecision::DuplicateMiss(slot) => {
                    let st = &storage[slot];
                    miss_exec.push((st.dsp_va, w, slot_k));
                    miss_dtypes.push(dtype);
                }
            }
        }

        Ok(LayerExpertPlan {
            hits,
            miss_exec,
            hit_dtypes,
            miss_dtypes,
            miss_ptrs,
            miss_vas,
            miss_sync_lens,
            miss_slot_strides,
            miss_jobs,
        })
    }

    pub(crate) fn partition_prefill_waves(
        &self,
        layer: usize,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Vec<Vec<ExpertAssignment>> {
        let total = routes.len().saturating_mul(top_k);
        if total == 0 {
            return vec![Vec::new()];
        }
        let caps: Vec<usize> = self
            .cache
            .multi_class_capacities()
            .unwrap_or_else(|| vec![self.cache.capacity()]);
        let n_classes = caps.len();
        if n_classes == 0 {
            return vec![Vec::new()];
        }

        let mut by_class: Vec<Vec<(u32, u8, Vec<ExpertAssignment>)>> =
            (0..n_classes).map(|_| Vec::new()).collect();
        let mut eid_loc: Vec<(u16, u32)> = vec![(u16::MAX, 0); 512];

        for (t, r) in routes.iter().enumerate() {
            for k in 0..top_k {
                let eid = r.top_idx[k];
                let eid_idx = eid as usize;
                if eid_idx >= eid_loc.len() {
                    eid_loc.resize(eid_idx + 1, (u16::MAX, 0));
                }
                let assign = ExpertAssignment {
                    token: t as u32,
                    expert: eid,
                    weight: r.top_w[k],
                };
                if eid_loc[eid_idx].0 == u16::MAX {
                    let cls = self.cache.class_of(layer, eid).min(n_classes - 1);
                    let tier = if self.cache.peek(layer, eid).is_some() {
                        0u8
                    } else if self
                        .ram_tier
                        .as_ref()
                        .is_some_and(|t2| t2.contains(ExpertKey::new(layer, eid)))
                    {
                        1u8
                    } else {
                        2u8
                    };
                    let idx = by_class[cls].len() as u32;
                    by_class[cls].push((eid, tier, vec![assign]));
                    eid_loc[eid_idx] = (cls as u16, idx);
                } else {
                    let (cls, idx) = eid_loc[eid_idx];
                    by_class[cls as usize][idx as usize].2.push(assign);
                }
            }
        }

        let mut n_waves = 1usize;
        let mut overflowing = false;
        for (cls, entries) in by_class.iter().enumerate() {
            if entries.len() > caps[cls] {
                overflowing = true;
                n_waves = n_waves.max(entries.len().div_ceil(caps[cls].max(1)));
            }
        }

        if !overflowing {
            let mut single = Vec::with_capacity(total);
            for (t, r) in routes.iter().enumerate() {
                for k in 0..top_k {
                    single.push(ExpertAssignment {
                        token: t as u32,
                        expert: r.top_idx[k],
                        weight: r.top_w[k],
                    });
                }
            }
            return vec![single];
        }

        for (cls, entries) in by_class.iter_mut().enumerate() {
            if entries.len() > caps[cls] {
                entries.sort_unstable_by_key(|&(eid, tier, _)| (tier, eid));
            }
        }

        let mut waves: Vec<Vec<ExpertAssignment>> = (0..n_waves).map(|_| Vec::new()).collect();
        for (cls, entries) in by_class.into_iter().enumerate() {
            let cap = caps[cls].max(1);
            for (wi, wave) in waves.iter_mut().enumerate() {
                let start = wi * cap;
                if start >= entries.len() {
                    break;
                }
                let end = (start + cap).min(entries.len());
                for (_, _, assigns) in &entries[start..end] {
                    wave.extend_from_slice(assigns);
                }
            }
        }
        waves
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_grouped_assignments<'a>(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        assignments: &[ExpertAssignment],
        routes: &[Qwen4RouteOut],
        top_k: usize,
        used_rank_mask: &mut [u16; Q4P_BIG_MAX_B],
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.assignments_buf.clear();
        self.assignments_buf.extend_from_slice(assignments);
        self.plan_grouped_inner(storage, weights, layer, en, routes, top_k, used_rank_mask, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_grouped_assignments_deferred<'a>(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        assignments: &[ExpertAssignment],
        routes: &[Qwen4RouteOut],
        top_k: usize,
        used_rank_mask: &mut [u16; Q4P_BIG_MAX_B],
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.assignments_buf.clear();
        self.assignments_buf.extend_from_slice(assignments);
        self.plan_grouped_inner(storage, weights, layer, en, routes, top_k, used_rank_mask, true)
    }

    pub(crate) fn plan_grouped_batch<'a>(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.assignments_buf.clear();
        for (t, r) in routes.iter().enumerate() {
            for k in 0..top_k {
                self.assignments_buf.push(ExpertAssignment {
                    token: t as u32,
                    expert: r.top_idx[k],
                    weight: r.top_w[k],
                });
            }
        }
        let mut used_rank_mask = [0u16; Q4P_BIG_MAX_B];
        self.plan_grouped_inner(storage, weights, layer, en, routes, top_k, &mut used_rank_mask, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_grouped_inner<'a>(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        routes: &[Qwen4RouteOut],
        top_k: usize,
        used_rank_mask: &mut [u16; Q4P_BIG_MAX_B],
        defer_t2: bool,
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.plan_grouped_with_retry(storage, layer)?;

        let stripe = en.stripe_spec();
        let n_groups = self.grouped_plan.groups.len();
        let mut filled_from_t2 = vec![false; n_groups];
        let t2_pending = if self.ram_tier.is_some() {
            let mut miss_list: Vec<(usize, usize, u32)> =
                Vec::with_capacity(self.grouped_plan.miss_groups.len());
            for &gi in &self.grouped_plan.miss_groups {
                let eg = self.grouped_plan.groups[gi];
                miss_list.push((gi, eg.slot, eg.expert));
            }
            if !miss_list.is_empty() {
                let evictions = self.cache.last_evictions();
                self.resolve_misses_against_t2_inner(
                    storage,
                    layer,
                    en.max_payload_bytes(),
                    &miss_list,
                    evictions,
                    &mut filled_from_t2,
                    defer_t2,
                )
            } else {
                None
            }
        } else {
            None
        };
        let mut hit_groups = Vec::with_capacity(n_groups);
        let mut miss_groups = Vec::with_capacity(n_groups);
        let mut miss_group_ranges = Vec::with_capacity(n_groups);
        let mut miss_ptrs = Vec::with_capacity(n_groups);
        let mut miss_sync_lens = Vec::with_capacity(n_groups);
        let mut miss_jobs = Vec::with_capacity(n_groups);

        for gi in 0..n_groups {
            let eg = self.grouped_plan.groups[gi];
            let slot = eg.slot;
            let st = storage[slot];
            let mut split_grps: Vec<Qwen4ExpGroup> = Vec::with_capacity(
                (eg.tok_count as usize).div_ceil(Q4_PREFILL_MAX_B),
            );
            {
                let toks = self.grouped_plan.group_tokens(&eg);
                let ws = self.grouped_plan.group_weights(&eg);
                for off in (0..toks.len()).step_by(Q4_PREFILL_MAX_B) {
                    let n = (toks.len() - off).min(Q4_PREFILL_MAX_B);
                    let mut grp = Qwen4ExpGroup {
                        exp_dsp_va: st.dsp_va,
                        n_toks: 0,
                        tok_idx: [0; Q4_PREFILL_MAX_B],
                        tok_k: [0; Q4_PREFILL_MAX_B],
                        tok_w: [0.0; Q4_PREFILL_MAX_B],
                    };
                    for i in 0..n {
                        let tok = toks[off + i] as usize;
                        let tk = resolve_tok_rank_k(routes, tok, eg.expert, top_k, used_rank_mask);
                        grp.tok_idx[i] = (tok & 0xFF) as u8;
                        grp.tok_k[i] = (tk & 0x0F) | (((tok >> 8) as u8) << 4);
                        grp.tok_w[i] = ws[off + i];
                    }
                    grp.n_toks = encode_group_n_toks(en, eg.expert, n as u32);
                    split_grps.push(grp);
                }
            }

            match eg.status {
                GroupStatus::Hit => {
                    if self.needs_dsp_sync[slot] {
                        let payload_bytes = expert_payload_bytes(weights, layer, en, eg.expert)?;
                        validate_slot_payload_fits(payload_bytes, st.stride, "grouped hit sync")?;
                        let sync_len = (payload_bytes + 128).min(st.stride);
                        if self.needs_cpu_clean[slot] {
                            cache_write_back(st.ptr, sync_len);
                        }
                        self.needs_dsp_sync[slot] = false;
                        self.needs_cpu_clean[slot] = false;
                        let gs = miss_groups.len();
                        miss_groups.extend_from_slice(&split_grps);
                        miss_group_ranges.push(gs..miss_groups.len());
                        miss_ptrs.push(st.ptr as usize);
                        miss_sync_lens.push(sync_len);
                        miss_jobs.push(None);
                    } else {
                        hit_groups.extend_from_slice(&split_grps);
                    }
                }
                GroupStatus::PrefetchPending => {
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eg.expert)?;
                    validate_slot_payload_fits(payload_bytes, st.stride, "grouped prefetch pending")?;
                    let sync_len = (payload_bytes + 128).min(st.stride);
                    let ready =
                        self.await_pending_slot_with_stripe(storage, slot, payload_bytes, stripe);
                    if ready && self.needs_cpu_clean[slot] {
                        cache_write_back(st.ptr, sync_len);
                    }
                    self.needs_dsp_sync[slot] = false;
                    self.needs_cpu_clean[slot] = false;
                    let gs = miss_groups.len();
                    miss_groups.extend_from_slice(&split_grps);
                    miss_group_ranges.push(gs..miss_groups.len());
                    miss_ptrs.push(st.ptr as usize);
                    miss_sync_lens.push(sync_len);
                    if ready {
                        miss_jobs.push(None);
                    } else {
                        let dst = unsafe { std::slice::from_raw_parts_mut(st.ptr, payload_bytes) };
                        if try_promote_from_ram_tier(
                            self.ram_tier.as_deref(),
                            ExpertKey::new(layer, eg.expert),
                            dst,
                            false,
                        ) {
                            self.zero_hvx_tail(storage, slot, payload_bytes);
                            if self.prefetch_pool.clean_dcache() {
                                cache_write_back(st.ptr, sync_len);
                            }
                            miss_jobs.push(None);
                        } else {
                            let src = build_miss_src(
                                weights,
                                layer,
                                en,
                                eg.expert,
                                self.direct_file.as_ref(),
                            )?;
                            miss_jobs.push(Some(MissJob {
                                dst_addr: st.ptr as usize,
                                slot_stride: st.stride,
                                src,
                            }));
                            self.les_stats.demand_flash_reads += 1;
                        }
                    }
                }
                GroupStatus::Miss => {
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eg.expert)?;
                    validate_slot_payload_fits(payload_bytes, st.stride, "grouped miss")?;
                    let sync_len = (payload_bytes + 128).min(st.stride);
                    self.needs_dsp_sync[slot] = false;
                    self.needs_cpu_clean[slot] = false;
                    let gs = miss_groups.len();
                    miss_groups.extend_from_slice(&split_grps);
                    miss_group_ranges.push(gs..miss_groups.len());
                    miss_ptrs.push(st.ptr as usize);
                    miss_sync_lens.push(sync_len);
                    if filled_from_t2[gi] {
                        miss_jobs.push(None);
                    } else {
                        let src = build_miss_src(
                            weights,
                            layer,
                            en,
                            eg.expert,
                            self.direct_file.as_ref(),
                        )?;
                        miss_jobs.push(Some(MissJob {
                            dst_addr: st.ptr as usize,
                            slot_stride: st.stride,
                            src,
                        }));
                        self.les_stats.demand_flash_reads += 1;
                    }
                }
            }
        }

        hit_groups.sort_unstable_by(|a, b| {
            (b.n_toks & 0xFFFF)
                .cmp(&(a.n_toks & 0xFFFF))
                .then_with(|| a.exp_dsp_va.cmp(&b.exp_dsp_va))
        });

        Ok(PrefillExpertPlan {
            unique_experts: n_groups as u64,
            hit_groups,
            miss_groups,
            miss_group_ranges,
            miss_ptrs,
            miss_sync_lens,
            miss_jobs,
            t2_pending,
        })
    }

    pub(crate) fn hint_next_layer_experts(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted_eids: &[u32],
    ) -> usize {
        let df = self.direct_file.clone();
        let pairs: Vec<(u32, f32)> = predicted_eids.iter().map(|&e| (e, 1.0)).collect();
        self.submit_prefetches_gated(
            storage,
            next_layer,
            &pairs,
            next_en.stripe_spec(),
            false,
            |eid| build_prefetch_src(weights, next_layer, next_en, eid, df.as_ref()),
        )
    }

    pub(crate) fn plan_single_with_retry(
        &mut self,
        storage: &[ExpertSlotStorage],
        layer: usize,
        experts: &[u32],
        out: &mut [SlotDecision],
    ) -> Result<(), String> {
        self.prepare_layer_prefetches(storage, layer, experts);
        let res = match self.cache.plan_single(layer, experts, out) {
            Ok(_) => Ok(()),
            Err(CacheError::InsufficientCapacity {
                inflight_prefetches,
                ..
            }) if inflight_prefetches > 0 => {
                self.cancel_all_inflight();
                self.cache
                    .plan_single(layer, experts, out)
                    .map(|_| ())
                    .map_err(|e| format!("ExpertCache::plan_single failed: {e}"))
            }
            Err(e) => Err(format!("ExpertCache::plan_single failed: {e}")),
        };
        if res.is_ok() {
            self.retire_layer_predictions(layer);
        }
        res
    }

    pub(crate) fn plan_grouped_with_retry(
        &mut self,
        storage: &[ExpertSlotStorage],
        layer: usize,
    ) -> Result<(), String> {
        let picked_eids: Vec<u32> = self.assignments_buf.iter().map(|a| a.expert).collect();
        self.prepare_layer_prefetches(storage, layer, &picked_eids);
        let res = self
            .cache
            .plan_grouped(layer, &self.assignments_buf, &mut self.grouped_plan);
        let out = match res {
            Ok(()) => Ok(()),
            Err(CacheError::InsufficientCapacity {
                inflight_prefetches,
                ..
            }) if inflight_prefetches > 0 => {
                self.cancel_all_inflight();
                self.cache
                    .plan_grouped(layer, &self.assignments_buf, &mut self.grouped_plan)
                    .map_err(|e| format!("ExpertCache::plan_grouped failed: {e}"))
            }
            Err(e) => Err(format!("ExpertCache::plan_grouped failed: {e}")),
        };
        if out.is_ok() {
            self.retire_layer_predictions(layer);
        }
        out
    }

    pub(crate) fn drain_prefetches(&mut self) {
        self.cancel_all_inflight();
        self.prefetch_pool.drain_all();
    }

    pub(crate) fn resize_slots(&mut self, kept_slots: usize, new_cap: usize) {
        debug_assert!(self.inflight_slots.is_empty());
        if kept_slots < self.cache.capacity() {
            self.cache.resize_capacity(kept_slots);
            self.needs_dsp_sync.truncate(kept_slots);
            self.needs_cpu_clean.truncate(kept_slots);
        }
        if new_cap != self.cache.capacity() {
            self.cache.resize_capacity(new_cap);
            self.needs_dsp_sync.resize(new_cap, false);
            self.needs_cpu_clean.resize(new_cap, false);
        }
        self.last_la_submit = None;
        self.prefetch_pool = if self.direct_file.is_some() {
            PrefetchPool::new_direct(new_cap)
        } else {
            PrefetchPool::new(new_cap, prefetch_pool_workers())
        };
    }

    pub(crate) fn resize_two_pool_slots(
        &mut self,
        old_caps: [usize; 2],
        kept_caps: [usize; 2],
        new_caps: [usize; 2],
    ) {
        debug_assert!(self.inflight_slots.is_empty());
        debug_assert_eq!(self.needs_dsp_sync.len(), old_caps[0] + old_caps[1]);
        let mut new_sync = Vec::with_capacity(new_caps[0] + new_caps[1]);
        new_sync.extend_from_slice(&self.needs_dsp_sync[..kept_caps[0]]);
        new_sync.resize(new_caps[0], false);
        new_sync.extend_from_slice(&self.needs_dsp_sync[old_caps[0]..old_caps[0] + kept_caps[1]]);
        new_sync.resize(new_caps[0] + new_caps[1], false);
        self.needs_dsp_sync = new_sync;
        let mut new_clean = Vec::with_capacity(new_caps[0] + new_caps[1]);
        new_clean.extend_from_slice(&self.needs_cpu_clean[..kept_caps[0]]);
        new_clean.resize(new_caps[0], false);
        new_clean.extend_from_slice(&self.needs_cpu_clean[old_caps[0]..old_caps[0] + kept_caps[1]]);
        new_clean.resize(new_caps[0] + new_caps[1], false);
        self.needs_cpu_clean = new_clean;

        if kept_caps != old_caps {
            self.cache.resize_two_pool_capacities(kept_caps);
        }
        if new_caps != kept_caps {
            self.cache.resize_two_pool_capacities(new_caps);
        }
        let total_cap = new_caps[0] + new_caps[1];
        self.last_la_submit = None;
        self.prefetch_pool = if self.direct_file.is_some() {
            PrefetchPool::new_direct(total_cap)
        } else {
            PrefetchPool::new(total_cap, prefetch_pool_workers())
        };
    }

    pub(crate) fn resize_multi_pool_slots(
        &mut self,
        old_caps: &[usize],
        kept_caps: &[usize],
        new_caps: &[usize],
    ) {
        debug_assert!(self.inflight_slots.is_empty());
        let old_total: usize = old_caps.iter().copied().sum();
        let new_total: usize = new_caps.iter().copied().sum();
        debug_assert_eq!(self.needs_dsp_sync.len(), old_total);
        let mut new_sync = Vec::with_capacity(new_total);
        let mut new_clean = Vec::with_capacity(new_total);
        let mut off = 0usize;
        for c in 0..old_caps.len() {
            new_sync.extend_from_slice(&self.needs_dsp_sync[off..off + kept_caps[c]]);
            new_sync.resize(new_sync.len() + new_caps[c] - kept_caps[c], false);
            new_clean.extend_from_slice(&self.needs_cpu_clean[off..off + kept_caps[c]]);
            new_clean.resize(new_clean.len() + new_caps[c] - kept_caps[c], false);
            off += old_caps[c];
        }
        self.needs_dsp_sync = new_sync;
        self.needs_cpu_clean = new_clean;
        if kept_caps != old_caps {
            self.cache.resize_multi_pool_capacities(kept_caps);
        }
        if new_caps != kept_caps {
            self.cache.resize_multi_pool_capacities(new_caps);
        }
        self.last_la_submit = None;
        self.prefetch_pool = if self.direct_file.is_some() {
            PrefetchPool::new_direct(new_total)
        } else {
            PrefetchPool::new(new_total, prefetch_pool_workers())
        };
    }
}
