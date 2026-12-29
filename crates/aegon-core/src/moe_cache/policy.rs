use super::*;

#[allow(clippy::large_enum_variant)]
pub enum ExpertCachePolicy {
    Single(ExpertCache),
    TwoPool(TwoPoolExpertCache),
    MultiPool(MultiPoolExpertCache),
}

impl ExpertCachePolicy {
    #[inline]
    pub fn capacity(&self) -> usize {
        match self {
            Self::Single(c) => c.capacity(),
            Self::TwoPool(tp) => tp.capacity(),
            Self::MultiPool(mp) => mp.capacity(),
        }
    }

    #[inline]
    pub fn class_capacities(&self) -> Option<[usize; 2]> {
        match self {
            Self::Single(_) | Self::MultiPool(_) => None,
            Self::TwoPool(tp) => Some(tp.class_capacities()),
        }
    }

    #[inline]
    pub fn multi_class_capacities(&self) -> Option<Vec<usize>> {
        match self {
            Self::Single(_) => None,
            Self::TwoPool(tp) => Some(tp.class_capacities().to_vec()),
            Self::MultiPool(mp) => Some(mp.class_capacities()),
        }
    }

    #[inline]
    pub fn is_two_pool(&self) -> bool {
        matches!(self, Self::TwoPool(_))
    }

    #[inline]
    pub fn is_multi_pool(&self) -> bool {
        matches!(self, Self::MultiPool(_))
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        match self {
            Self::Single(c) => c.stats(),
            Self::TwoPool(tp) => tp.stats(),
            Self::MultiPool(mp) => mp.stats(),
        }
    }

    #[inline]
    pub fn class_stats(&self) -> Option<[CacheStats; 2]> {
        match self {
            Self::Single(_) | Self::MultiPool(_) => None,
            Self::TwoPool(tp) => Some(tp.class_stats()),
        }
    }

    #[inline]
    pub fn multi_class_stats(&self) -> Option<Vec<CacheStats>> {
        match self {
            Self::Single(_) => None,
            Self::TwoPool(tp) => Some(tp.class_stats().to_vec()),
            Self::MultiPool(mp) => Some(mp.class_stats()),
        }
    }

    #[inline]
    pub fn reset_stats(&mut self) {
        match self {
            Self::Single(c) => c.reset_stats(),
            Self::TwoPool(tp) => tp.reset_stats(),
            Self::MultiPool(mp) => mp.reset_stats(),
        }
    }

    #[inline]
    pub fn last_evictions(&self) -> &[EvictedSlot] {
        match self {
            Self::Single(c) => c.last_evictions(),
            Self::TwoPool(tp) => tp.last_evictions(),
            Self::MultiPool(mp) => mp.last_evictions(),
        }
    }

    #[inline]
    pub fn pred_protected_count(&self) -> usize {
        match self {
            Self::Single(c) => c.pred_protected_count(),
            Self::TwoPool(tp) => tp.pred_protected_count(),
            Self::MultiPool(mp) => mp.pred_protected_count(),
        }
    }

    #[inline]
    pub fn inflight_prefetches(&self) -> usize {
        match self {
            Self::Single(c) => c.inflight_prefetches(),
            Self::TwoPool(tp) => tp.inflight_prefetches(),
            Self::MultiPool(mp) => mp.inflight_prefetches(),
        }
    }

    #[inline]
    pub fn slot_key(&self, slot: usize) -> Option<ExpertKey> {
        match self {
            Self::Single(c) => c.slot_key(slot),
            Self::TwoPool(tp) => tp.slot_key(slot),
            Self::MultiPool(mp) => mp.slot_key(slot),
        }
    }

    #[inline]
    pub fn empty_slots(&self) -> Vec<(u8, usize)> {
        match self {
            Self::Single(c) => c.empty_slots(),
            Self::TwoPool(tp) => tp.empty_slots(),
            Self::MultiPool(mp) => mp.empty_slots(),
        }
    }

    #[inline]
    pub fn install_prewarmed_slot(&mut self, slot: usize, key: ExpertKey) -> bool {
        match self {
            Self::Single(c) => c.install_prewarmed_slot(slot, key),
            Self::TwoPool(tp) => tp.install_prewarmed_slot(slot, key),
            Self::MultiPool(mp) => mp.install_prewarmed_slot(slot, key),
        }
    }

    #[inline]
    pub fn freq_estimate(&self, key: ExpertKey) -> u8 {
        match self {
            Self::Single(c) => c.freq_estimate(key),
            Self::TwoPool(tp) => tp.freq_estimate(key),
            Self::MultiPool(mp) => mp.freq_estimate(key),
        }
    }

    #[inline]
    pub fn slot_class(&self, global_slot: usize) -> usize {
        match self {
            Self::Single(_) => 0,
            Self::TwoPool(tp) => tp.slot_class(global_slot),
            Self::MultiPool(mp) => mp.slot_class(global_slot),
        }
    }

    #[inline]
    pub fn class_of(&self, layer: usize, expert: u32) -> usize {
        match self {
            Self::Single(_) => 0,
            Self::TwoPool(tp) => tp.class_of(layer, expert),
            Self::MultiPool(mp) => mp.class_of(layer, expert),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::Single(c) => c.clear(),
            Self::TwoPool(tp) => tp.clear(),
            Self::MultiPool(mp) => mp.clear(),
        }
    }

    #[inline]
    pub fn peek(&self, layer: usize, expert: u32) -> Option<(usize, SlotState)> {
        match self {
            Self::Single(c) => c.peek(layer, expert),
            Self::TwoPool(tp) => tp.peek(layer, expert),
            Self::MultiPool(mp) => mp.peek(layer, expert),
        }
    }

    #[inline]
    pub fn protect_predicted(&mut self, layer: usize, expert: u32) -> bool {
        match self {
            Self::Single(c) => c.protect_predicted(layer, expert),
            Self::TwoPool(tp) => tp.protect_predicted(layer, expert),
            Self::MultiPool(mp) => mp.protect_predicted(layer, expert),
        }
    }

    #[inline]
    pub fn retire_predicted_for_layer(&mut self, layer: usize) -> usize {
        match self {
            Self::Single(c) => c.retire_predicted_for_layer(layer),
            Self::TwoPool(tp) => tp.retire_predicted_for_layer(layer),
            Self::MultiPool(mp) => mp.retire_predicted_for_layer(layer),
        }
    }

    #[inline]
    pub fn retire_all_predicted(&mut self) -> usize {
        match self {
            Self::Single(c) => c.retire_all_predicted(),
            Self::TwoPool(tp) => tp.retire_all_predicted(),
            Self::MultiPool(mp) => mp.retire_all_predicted(),
        }
    }

    #[inline]
    pub fn prefetch_reserve_with_eviction(
        &mut self,
        layer: usize,
        expert: u32,
    ) -> Option<(usize, Option<EvictedSlot>)> {
        match self {
            Self::Single(c) => c.prefetch_reserve_with_eviction(layer, expert),
            Self::TwoPool(tp) => tp.prefetch_reserve_with_eviction(layer, expert),
            Self::MultiPool(mp) => mp.prefetch_reserve_with_eviction(layer, expert),
        }
    }

    #[inline]
    pub fn prefetch_complete(&mut self, slot: usize) {
        match self {
            Self::Single(c) => c.prefetch_complete(slot),
            Self::TwoPool(tp) => tp.prefetch_complete(slot),
            Self::MultiPool(mp) => mp.prefetch_complete(slot),
        }
    }

    #[inline]
    pub fn prefetch_cancel(&mut self, slot: usize) {
        match self {
            Self::Single(c) => c.prefetch_cancel(slot),
            Self::TwoPool(tp) => tp.prefetch_cancel(slot),
            Self::MultiPool(mp) => mp.prefetch_cancel(slot),
        }
    }

    #[inline]
    pub fn prefetch_cancel_queued(&mut self, slot: usize) {
        match self {
            Self::Single(c) => c.prefetch_cancel_queued(slot),
            Self::TwoPool(tp) => tp.prefetch_cancel_queued(slot),
            Self::MultiPool(mp) => mp.prefetch_cancel_queued(slot),
        }
    }

    #[inline]
    pub fn plan_single(
        &mut self,
        layer: usize,
        experts: &[u32],
        out: &mut [SlotDecision],
    ) -> Result<SinglePlanSummary, CacheError> {
        match self {
            Self::Single(c) => c.plan_single(layer, experts, out),
            Self::TwoPool(tp) => tp.plan_single(layer, experts, out),
            Self::MultiPool(mp) => mp.plan_single(layer, experts, out),
        }
    }

    #[inline]
    pub fn plan_grouped(
        &mut self,
        layer: usize,
        assignments: &[ExpertAssignment],
        plan: &mut GroupedPlan,
    ) -> Result<(), CacheError> {
        match self {
            Self::Single(c) => c.plan_grouped(layer, assignments, plan),
            Self::TwoPool(tp) => tp.plan_grouped(layer, assignments, plan),
            Self::MultiPool(mp) => mp.plan_grouped(layer, assignments, plan),
        }
    }

    #[inline]
    pub fn resize_capacity(&mut self, new_capacity: usize) -> usize {
        match self {
            Self::Single(c) => c.resize_capacity(new_capacity),
            Self::TwoPool(_) => {
                panic!("call resize_two_pool_capacities on TwoPool ExpertCachePolicy")
            }
            Self::MultiPool(_) => {
                panic!("call resize_multi_pool_capacities on MultiPool ExpertCachePolicy")
            }
        }
    }

    #[inline]
    pub fn resize_two_pool_capacities(&mut self, new_caps: [usize; 2]) -> [usize; 2] {
        match self {
            Self::Single(_) => panic!("call resize_capacity on Single ExpertCachePolicy"),
            Self::TwoPool(tp) => tp.resize_capacities(new_caps),
            Self::MultiPool(_) => {
                panic!("call resize_multi_pool_capacities on MultiPool ExpertCachePolicy")
            }
        }
    }

    #[inline]
    pub fn resize_multi_pool_capacities(&mut self, new_caps: &[usize]) -> Vec<usize> {
        match self {
            Self::Single(_) => panic!("call resize_capacity on Single ExpertCachePolicy"),
            Self::TwoPool(_) => {
                panic!("call resize_two_pool_capacities on TwoPool ExpertCachePolicy")
            }
            Self::MultiPool(mp) => mp.resize_capacities(new_caps),
        }
    }
}

pub const PINNED_HEADROOM_RESERVE_BYTES: u64 = 2560 * 1024 * 1024;

pub const DEVICE_CAP_8GB_BYTES: u64 = 2816 * 1024 * 1024;

pub const DEVICE_CAP_12GB_BYTES: u64 = 4352 * 1024 * 1024;

pub const DEVICE_CAP_16GB_BYTES: u64 = 7 * 1024 * 1024 * 1024;

pub const MIN_EXPERT_CACHE_SLOTS: usize = 64;

pub const TURN_HEADROOM_MIN_BYTES: u64 = 1536 * 1024 * 1024;

const _: () = {
    assert!(
        DEVICE_CAP_8GB_BYTES < DEVICE_CAP_12GB_BYTES
            && DEVICE_CAP_12GB_BYTES < DEVICE_CAP_16GB_BYTES
            && DEVICE_CAP_16GB_BYTES <= AUTO_CACHE_MAX_BYTES as u64,
        "device pinned-memory caps must increase strictly by RAM tier and not exceed AUTO_CACHE_MAX_BYTES"
    );
    assert!(
        TURN_HEADROOM_MIN_BYTES <= PINNED_HEADROOM_RESERVE_BYTES,
        "turn headroom floor must not exceed initial load reserve"
    );
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabPlan {
    pub budget_bytes: usize,
    pub slot_bytes: usize,
    pub slab_bytes: usize,
    pub slots_per_slab: usize,
    pub max_slabs: usize,
    pub remainder_slots: usize,
    pub remainder_bytes: usize,
    pub fallback_slots: usize,
    pub fallback_bytes: usize,
}

impl SlabPlan {
    #[inline]
    pub const fn total_planned_bytes(&self) -> usize {
        self.max_slabs
            .saturating_mul(self.slab_bytes)
            .saturating_add(self.remainder_bytes)
    }

    #[inline]
    pub const fn total_planned_slots(&self) -> usize {
        self.max_slabs
            .saturating_mul(self.slots_per_slab)
            .saturating_add(self.remainder_slots)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinnedBudgetError {
    MandatoryExceedsCeiling {
        trunk_pinned: u64,
        kv_pinned: u64,
        ceiling: u64,
        mem_total: Option<u64>,
        mem_available: Option<u64>,
        t2_min: u64,
    },
    InsufficientSlabHeadroom {
        trunk_pinned: u64,
        kv_pinned: u64,
        ceiling: u64,
        remaining: u64,
        min_slab_bytes: u64,
        min_slots: usize,
        slot_bytes: usize,
        mem_total: Option<u64>,
        mem_available: Option<u64>,
        t2_min: u64,
    },
}

impl fmt::Display for PinnedBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const GIB_F: f64 = (1024 * 1024 * 1024) as f64;
        match *self {
            Self::MandatoryExceedsCeiling {
                trunk_pinned,
                kv_pinned,
                ceiling,
                mem_total,
                mem_available,
                t2_min,
            } => {
                let mandatory = trunk_pinned.saturating_add(kv_pinned);
                write!(
                    f,
                    "pinned memory ceiling exceeded: mandatory trunk ({:.2} GiB) + KV/state ({:.2} GiB) = {:.2} GiB exceeds safe ceiling {:.2} GiB",
                    trunk_pinned as f64 / GIB_F,
                    kv_pinned as f64 / GIB_F,
                    mandatory as f64 / GIB_F,
                    ceiling as f64 / GIB_F,
                )?;
                if let (Some(tot), Some(avail)) = (mem_total, mem_available) {
                    write!(
                        f,
                        " (MemTotal={:.2} GiB, MemAvailable={:.2} GiB, reserve={:.2} GiB, T2_min={:.2} GiB)",
                        tot as f64 / GIB_F,
                        avail as f64 / GIB_F,
                        PINNED_HEADROOM_RESERVE_BYTES as f64 / GIB_F,
                        t2_min as f64 / GIB_F,
                    )?;
                }
                write!(f, "; refusing to allocate")
            }
            Self::InsufficientSlabHeadroom {
                trunk_pinned,
                kv_pinned,
                ceiling,
                remaining,
                min_slab_bytes,
                min_slots,
                slot_bytes,
                mem_total,
                mem_available,
                t2_min,
            } => {
                write!(
                    f,
                    "insufficient pinned headroom for MoE expert cache: remaining {:.2} GiB (ceiling {:.2} GiB - trunk {:.2} GiB - KV/state {:.2} GiB) is below minimum {} slots ({:.2} GiB @ {} KiB/slot)",
                    remaining as f64 / GIB_F,
                    ceiling as f64 / GIB_F,
                    trunk_pinned as f64 / GIB_F,
                    kv_pinned as f64 / GIB_F,
                    min_slots,
                    min_slab_bytes as f64 / GIB_F,
                    slot_bytes / 1024,
                )?;
                if let (Some(tot), Some(avail)) = (mem_total, mem_available) {
                    write!(
                        f,
                        " (MemTotal={:.2} GiB, MemAvailable={:.2} GiB, reserve={:.2} GiB, T2_min={:.2} GiB)",
                        tot as f64 / GIB_F,
                        avail as f64 / GIB_F,
                        PINNED_HEADROOM_RESERVE_BYTES as f64 / GIB_F,
                        t2_min as f64 / GIB_F,
                    )?;
                }
                write!(f, "; refusing to allocate")
            }
        }
    }
}

impl std::error::Error for PinnedBudgetError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedBudgetInput {
    pub slot_bytes: usize,
    pub max_slab_bytes: usize,
    pub trunk_pinned_bytes: u64,
    pub kv_pinned_bytes: u64,
    pub t2_min_bytes: u64,
    pub min_slots: usize,
    pub pinned_ceiling_env_mb: Option<u64>,
    pub moe_cache_env_mb: Option<usize>,
    pub legacy_cache_env_mb: Option<usize>,
    pub sys_mem: Option<(u64, u64)>,
    pub clamp_explicit_to_ceiling: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedBudgetPlan {
    pub ceiling_bytes: u64,
    pub trunk_pinned_bytes: u64,
    pub kv_pinned_bytes: u64,
    pub t2_min_bytes: u64,
    pub slab_budget_bytes: usize,
    pub clamped_from_explicit_bytes: Option<u64>,
    pub slab_plan: SlabPlan,
}

impl PinnedBudgetPlan {
    #[inline]
    pub const fn total_planned_pinned_bytes(&self) -> u64 {
        self.trunk_pinned_bytes
            .saturating_add(self.kv_pinned_bytes)
            .saturating_add(self.slab_plan.total_planned_bytes() as u64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadroomStatus {
    Safe {
        mem_total: u64,
        mem_available: u64,
        pinned_bytes: u64,
        margin_bytes: u64,
    },
    Low {
        mem_total: u64,
        mem_available: u64,
        pinned_bytes: u64,
        margin_bytes: u64,
        deficit_bytes: u64,
    },
    Unavailable,
}

impl HeadroomStatus {
    #[inline]
    pub const fn is_safe(self) -> bool {
        !matches!(self, Self::Low { .. })
    }

    #[inline]
    pub const fn deficit_bytes(self) -> u64 {
        match self {
            Self::Low { deficit_bytes, .. } => deficit_bytes,
            Self::Safe { .. } | Self::Unavailable => 0,
        }
    }
}

pub fn parse_proc_meminfo(contents: &str) -> Option<(u64, u64)> {
    let mut mem_total_kb: Option<u64> = None;
    let mut mem_avail_kb: Option<u64> = None;
    let mut mem_free_kb: u64 = 0;
    let mut buffers_kb: u64 = 0;
    let mut cached_kb: u64 = 0;

    for line in contents.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let Some(val) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        match key {
            "MemTotal:" => mem_total_kb = Some(val),
            "MemAvailable:" => mem_avail_kb = Some(val),
            "MemFree:" => mem_free_kb = val,
            "Buffers:" => buffers_kb = val,
            "Cached:" => cached_kb = val,
            _ => {}
        }
    }

    let total = mem_total_kb?.saturating_mul(1024);
    let avail = mem_avail_kb
        .unwrap_or_else(|| mem_free_kb.saturating_add(buffers_kb).saturating_add(cached_kb))
        .saturating_mul(1024);
    Some((total, avail))
}

pub fn read_system_memory() -> Option<(u64, u64)> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo(&contents)
}

pub fn read_system_memory_effective() -> Option<(u64, u64)> {
    match crate::mem_guard::mem_available_override() {
        None => read_system_memory(),
        Some(None) => None,
        Some(Some(avail)) => {
            let total = read_system_memory()
                .map(|(t, _)| t.max(avail))
                .unwrap_or(avail);
            Some((total, avail))
        }
    }
}

pub fn device_pinned_cap_bytes(mem_total: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    if mem_total <= 9 * GIB {
        let pct40 = (mem_total / 100).saturating_mul(40);
        DEVICE_CAP_8GB_BYTES.min(pct40)
    } else if mem_total <= 13 * GIB {
        DEVICE_CAP_12GB_BYTES
    } else if mem_total <= 19 * GIB {
        DEVICE_CAP_16GB_BYTES
    } else {
        let pct45 = (mem_total / 100).saturating_mul(45);
        pct45.min(AUTO_CACHE_MAX_BYTES as u64)
    }
}

pub fn pinned_ceiling_bytes(mem_total: u64, mem_available_at_load: u64, t2_min: u64) -> u64 {
    let device_cap = device_pinned_cap_bytes(mem_total);
    let reserve = PINNED_HEADROOM_RESERVE_BYTES.saturating_add(t2_min);
    let avail_cap = mem_available_at_load.saturating_sub(reserve);
    device_cap.min(avail_cap)
}

pub fn effective_mem_at_load(
    mem_at_load: Option<(u64, u64)>,
    live_mem: Option<(u64, u64)>,
    model_already_pinned: u64,
) -> Option<(u64, u64)> {
    match (mem_at_load, live_mem) {
        (Some((total, avail_at_load)), Some((_, live_avail))) => {
            let reconstructed = live_avail.saturating_add(model_already_pinned);
            Some((total, avail_at_load.min(reconstructed)))
        }
        (Some(m), None) => Some(m),
        (None, Some((total, live_avail))) => {
            Some((total, live_avail.saturating_add(model_already_pinned)))
        }
        (None, None) => None,
    }
}

pub fn check_mandatory_pinned_with(
    trunk_pinned_bytes: u64,
    kv_pinned_bytes: u64,
    t2_min_bytes: u64,
    pinned_ceiling_env_mb: Option<u64>,
    sys_mem: Option<(u64, u64)>,
) -> Result<u64, PinnedBudgetError> {
    let mandatory = trunk_pinned_bytes.saturating_add(kv_pinned_bytes);
    let ceiling = if let Some(mb) = pinned_ceiling_env_mb {
        mb.saturating_mul(1024 * 1024)
    } else if let Some((total, avail)) = sys_mem {
        pinned_ceiling_bytes(total, avail, t2_min_bytes)
    } else {
        return Ok(mandatory.saturating_add(FALLBACK_CACHE_BYTES as u64));
    };
    if mandatory > ceiling {
        return Err(PinnedBudgetError::MandatoryExceedsCeiling {
            trunk_pinned: trunk_pinned_bytes,
            kv_pinned: kv_pinned_bytes,
            ceiling,
            mem_total: sys_mem.map(|m| m.0),
            mem_available: sys_mem.map(|m| m.1),
            t2_min: t2_min_bytes,
        });
    }
    Ok(ceiling)
}

pub fn check_mandatory_pinned_for_mem(
    trunk_pinned_bytes: u64,
    kv_pinned_bytes: u64,
    t2_min_bytes: u64,
    sys_mem: Option<(u64, u64)>,
) -> Result<u64, PinnedBudgetError> {
    check_mandatory_pinned_with(
        trunk_pinned_bytes,
        kv_pinned_bytes,
        t2_min_bytes,
        read_env_u64("AEGON_PINNED_CEILING_MB"),
        sys_mem,
    )
}

pub fn plan_pinned_budget_with(input: PinnedBudgetInput) -> Result<PinnedBudgetPlan, PinnedBudgetError> {
    assert!(input.slot_bytes > 0, "slot_bytes must be > 0");
    assert!(input.max_slab_bytes > 0, "max_slab_bytes must be > 0");

    let mandatory = input.trunk_pinned_bytes.saturating_add(input.kv_pinned_bytes);
    let min_slots = input.min_slots.max(1);
    let min_slab_bytes = (min_slots as u64).saturating_mul(input.slot_bytes as u64);

    let ceiling_bytes = if let Some(mb) = input.pinned_ceiling_env_mb {
        mb.saturating_mul(1024 * 1024)
    } else if let Some((total, avail)) = input.sys_mem {
        pinned_ceiling_bytes(total, avail, input.t2_min_bytes)
    } else {
        mandatory.saturating_add(FALLBACK_CACHE_BYTES as u64)
    };

    let explicit_slab_mb = input.moe_cache_env_mb.or(input.legacy_cache_env_mb);
    let enforce_ceiling = input.clamp_explicit_to_ceiling
        || input.pinned_ceiling_env_mb.is_some()
        || explicit_slab_mb.is_none();

    let (slab_budget_u64, clamped_from_explicit_bytes) = if enforce_ceiling {
        if mandatory > ceiling_bytes {
            return Err(PinnedBudgetError::MandatoryExceedsCeiling {
                trunk_pinned: input.trunk_pinned_bytes,
                kv_pinned: input.kv_pinned_bytes,
                ceiling: ceiling_bytes,
                mem_total: input.sys_mem.map(|m| m.0),
                mem_available: input.sys_mem.map(|m| m.1),
                t2_min: input.t2_min_bytes,
            });
        }
        let remaining = ceiling_bytes - mandatory;
        if remaining < min_slab_bytes {
            return Err(PinnedBudgetError::InsufficientSlabHeadroom {
                trunk_pinned: input.trunk_pinned_bytes,
                kv_pinned: input.kv_pinned_bytes,
                ceiling: ceiling_bytes,
                remaining,
                min_slab_bytes,
                min_slots,
                slot_bytes: input.slot_bytes,
                mem_total: input.sys_mem.map(|m| m.0),
                mem_available: input.sys_mem.map(|m| m.1),
                t2_min: input.t2_min_bytes,
            });
        }
        if let Some(mb) = explicit_slab_mb {
            let requested = (mb as u64)
                .saturating_mul(1024 * 1024)
                .max(input.slot_bytes as u64);
            if requested > remaining {
                (remaining, Some(requested))
            } else {
                (requested, None)
            }
        } else {
            (remaining, None)
        }
    } else {
        let mb = explicit_slab_mb.unwrap();
        let requested = (mb as u64)
            .saturating_mul(1024 * 1024)
            .max(input.slot_bytes as u64);
        (requested, None)
    };

    let slab_budget_bytes = slab_budget_u64.min(usize::MAX as u64) as usize;
    let slab_plan = plan_slabs_for_budget(slab_budget_bytes, input.slot_bytes, input.max_slab_bytes);

    Ok(PinnedBudgetPlan {
        ceiling_bytes,
        trunk_pinned_bytes: input.trunk_pinned_bytes,
        kv_pinned_bytes: input.kv_pinned_bytes,
        t2_min_bytes: input.t2_min_bytes,
        slab_budget_bytes,
        clamped_from_explicit_bytes,
        slab_plan,
    })
}

pub fn plan_slabs_pinned_for_mem(
    slot_bytes: usize,
    max_slab_bytes: usize,
    trunk_pinned_bytes: u64,
    kv_pinned_bytes: u64,
    t2_min_bytes: u64,
    sys_mem: Option<(u64, u64)>,
) -> Result<PinnedBudgetPlan, PinnedBudgetError> {
    let plan = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes,
        trunk_pinned_bytes,
        kv_pinned_bytes,
        t2_min_bytes,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: read_env_u64("AEGON_PINNED_CEILING_MB"),
        moe_cache_env_mb: read_env_mb("AEGON_MOE_CACHE_MB"),
        legacy_cache_env_mb: read_env_mb("AEGON_EXPERT_CACHE_MB"),
        sys_mem,
        clamp_explicit_to_ceiling: cfg!(target_os = "android"),
    })?;
    if let Some(req) = plan.clamped_from_explicit_bytes {
        const GIB_F: f64 = (1024 * 1024 * 1024) as f64;
        eprintln!(
            "[aegon:moe-budget] WARNING: explicit expert cache request ({:.2} GiB) exceeds safe pinned ceiling ({:.2} GiB minus {:.2} GiB trunk + {:.2} GiB KV/state); clamped to {:.2} GiB",
            req as f64 / GIB_F,
            plan.ceiling_bytes as f64 / GIB_F,
            plan.trunk_pinned_bytes as f64 / GIB_F,
            plan.kv_pinned_bytes as f64 / GIB_F,
            plan.slab_budget_bytes as f64 / GIB_F,
        );
    }
    Ok(plan)
}

pub fn plan_slabs_pinned(
    slot_bytes: usize,
    max_slab_bytes: usize,
    trunk_pinned_bytes: u64,
    kv_pinned_bytes: u64,
    t2_min_bytes: u64,
) -> Result<PinnedBudgetPlan, PinnedBudgetError> {
    plan_slabs_pinned_for_mem(
        slot_bytes,
        max_slab_bytes,
        trunk_pinned_bytes,
        kv_pinned_bytes,
        t2_min_bytes,
        read_system_memory(),
    )
}

pub fn recheck_pinned_headroom_with(
    pinned_bytes: u64,
    margin_bytes: u64,
    pinned_ceiling_env_mb: Option<u64>,
    sys_mem: Option<(u64, u64)>,
) -> HeadroomStatus {
    let Some((mem_total, mem_available)) = sys_mem else {
        return HeadroomStatus::Unavailable;
    };
    let cap = pinned_ceiling_env_mb
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or_else(|| device_pinned_cap_bytes(mem_total));
    let avail_deficit = margin_bytes.saturating_sub(mem_available);
    let cap_deficit = pinned_bytes.saturating_sub(cap);
    let deficit_bytes = avail_deficit.max(cap_deficit);
    if deficit_bytes > 0 {
        HeadroomStatus::Low {
            mem_total,
            mem_available,
            pinned_bytes,
            margin_bytes,
            deficit_bytes,
        }
    } else {
        HeadroomStatus::Safe {
            mem_total,
            mem_available,
            pinned_bytes,
            margin_bytes,
        }
    }
}

pub fn recheck_pinned_headroom(pinned_bytes: u64, margin_bytes: u64) -> HeadroomStatus {
    recheck_pinned_headroom_with(
        pinned_bytes,
        margin_bytes,
        read_env_u64("AEGON_PINNED_CEILING_MB"),
        read_system_memory(),
    )
}

pub fn auto_budget_bytes_for_mem(
    mem_total_bytes: u64,
    mem_available_bytes: u64,
    _slot_bytes: usize,
) -> usize {
    pinned_ceiling_bytes(mem_total_bytes, mem_available_bytes, 0).min(usize::MAX as u64) as usize
}

pub fn cache_budget_bytes(slot_bytes: usize) -> usize {
    cache_budget_bytes_with(
        slot_bytes,
        read_env_mb("AEGON_MOE_CACHE_MB"),
        read_env_mb("AEGON_EXPERT_CACHE_MB"),
        read_system_memory(),
    )
}

pub fn cache_budget_bytes_with(
    slot_bytes: usize,
    moe_env_mb: Option<usize>,
    legacy_env_mb: Option<usize>,
    sys_mem: Option<(u64, u64)>,
) -> usize {
    if let Some(mb) = moe_env_mb.or(legacy_env_mb) {
        return mb.saturating_mul(1024 * 1024).max(slot_bytes);
    }
    if let Some((total, avail)) = sys_mem {
        auto_budget_bytes_for_mem(total, avail, slot_bytes)
    } else {
        FALLBACK_CACHE_BYTES.max(slot_bytes.saturating_mul(MIN_EXPERT_CACHE_SLOTS))
    }
}

fn read_env_mb(var: &str) -> Option<usize> {
    std::env::var(var)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<usize>().ok())
}

fn read_env_u64(var: &str) -> Option<u64> {
    std::env::var(var)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u64>().ok())
}

pub fn plan_slabs_for_budget(
    budget_bytes: usize,
    slot_bytes: usize,
    max_slab_bytes: usize,
) -> SlabPlan {
    assert!(slot_bytes > 0, "slot_bytes must be > 0");
    let effective_max_slab = max_slab_bytes.min(budget_bytes.max(slot_bytes));
    let slots_per_slab = (effective_max_slab / slot_bytes).max(1);
    let slab_bytes = slots_per_slab * slot_bytes;
    let max_slabs = if budget_bytes >= slab_bytes {
        budget_bytes / slab_bytes
    } else {
        1
    };
    let used_by_full = max_slabs.saturating_mul(slab_bytes);
    let leftover = budget_bytes.saturating_sub(used_by_full);
    let remainder_slots = leftover / slot_bytes;
    let remainder_bytes = remainder_slots * slot_bytes;
    let max_budget_slots = (budget_bytes / slot_bytes).max(1);
    let fallback_slots = MIN_EXPERT_CACHE_SLOTS
        .min(slots_per_slab.max(16))
        .min(max_budget_slots);
    let fallback_bytes = fallback_slots * slot_bytes;
    SlabPlan {
        budget_bytes,
        slot_bytes,
        slab_bytes,
        slots_per_slab,
        max_slabs,
        remainder_slots,
        remainder_bytes,
        fallback_slots,
        fallback_bytes,
    }
}

pub fn plan_slabs(slot_bytes: usize, max_slab_bytes: usize) -> SlabPlan {
    let budget = cache_budget_bytes(slot_bytes);
    plan_slabs_for_budget(budget, slot_bytes, max_slab_bytes)
}
