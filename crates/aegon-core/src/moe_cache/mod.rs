use std::fmt;

const NONE_IDX: u32 = u32::MAX;
const DIRECT_KEY_LIMIT: usize = 1 << 18;
const VICTIM_SCAN_WINDOW: usize = 4;

pub const AUTO_CACHE_MAX_BYTES: usize = 12 * 1024 * 1024 * 1024;
pub const FALLBACK_CACHE_BYTES: usize = 1536 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

impl ExpertKey {
    #[inline]
    pub const fn new(layer: usize, expert: u32) -> Self {
        Self {
            layer: layer as u32,
            expert,
        }
    }

    #[inline]
    pub const fn to_u64(self) -> u64 {
        ((self.layer as u64) << 32) | (self.expert as u64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Empty,
    Ready,
    Prefetching,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotDecision {
    Hit(usize),
    PrefetchPending(usize),
    Miss(usize),
    DuplicateMiss(usize),
}

impl SlotDecision {
    #[inline]
    pub const fn slot(self) -> usize {
        match self {
            Self::Hit(s) | Self::PrefetchPending(s) | Self::Miss(s) | Self::DuplicateMiss(s) => s,
        }
    }

    #[inline]
    pub const fn is_hit(self) -> bool {
        matches!(self, Self::Hit(_))
    }

    #[inline]
    pub const fn is_prefetch_pending(self) -> bool {
        matches!(self, Self::PrefetchPending(_))
    }

    #[inline]
    pub const fn needs_fill(self) -> bool {
        matches!(self, Self::Miss(_))
    }

    #[inline]
    pub const fn offset_slot(self, offset: usize) -> Self {
        match self {
            Self::Hit(s) => Self::Hit(s + offset),
            Self::PrefetchPending(s) => Self::PrefetchPending(s + offset),
            Self::Miss(s) => Self::Miss(s + offset),
            Self::DuplicateMiss(s) => Self::DuplicateMiss(s + offset),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SinglePlanSummary {
    pub hits: usize,
    pub prefetch_pending: usize,
    pub misses: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictedSlot {
    pub slot: usize,
    pub key: ExpertKey,
    pub freq: u8,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertAssignment {
    pub token: u32,
    pub expert: u32,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupStatus {
    Hit,
    PrefetchPending,
    Miss,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGroup {
    pub expert: u32,
    pub slot: usize,
    pub status: GroupStatus,
    pub tok_offset: u32,
    pub tok_count: u32,
}

#[derive(Debug, Default)]
pub struct GroupedPlan {
    pub groups: Vec<ExpertGroup>,
    pub hit_groups: Vec<usize>,
    pub pending_groups: Vec<usize>,
    pub miss_groups: Vec<usize>,
    pub tokens: Vec<u32>,
    pub weights: Vec<f32>,
    eid_to_grp: Vec<u32>,
    counts: Vec<u32>,
    write_pos: Vec<u32>,
    order_scratch: Vec<usize>,
}

impl GroupedPlan {
    pub fn with_capacity(num_experts: usize, max_assignments: usize) -> Self {
        let max_groups = num_experts.min(max_assignments.max(1));
        let eid_len = if num_experts <= DIRECT_KEY_LIMIT {
            num_experts
        } else {
            0
        };
        Self {
            groups: Vec::with_capacity(max_groups),
            hit_groups: Vec::with_capacity(max_groups),
            pending_groups: Vec::with_capacity(max_groups),
            miss_groups: Vec::with_capacity(max_groups),
            tokens: Vec::with_capacity(max_assignments),
            weights: Vec::with_capacity(max_assignments),
            eid_to_grp: vec![NONE_IDX; eid_len],
            counts: Vec::with_capacity(max_groups),
            write_pos: Vec::with_capacity(max_groups),
            order_scratch: Vec::new(),
        }
    }

    #[inline]
    pub fn group_tokens(&self, grp: &ExpertGroup) -> &[u32] {
        let s = grp.tok_offset as usize;
        &self.tokens[s..s + grp.tok_count as usize]
    }

    #[inline]
    pub fn group_weights(&self, grp: &ExpertGroup) -> &[f32] {
        let s = grp.tok_offset as usize;
        &self.weights[s..s + grp.tok_count as usize]
    }
}

fn trace(kind: char, layer: usize, experts: impl Iterator<Item = u32>) {
    use std::io::Write;
    static OUT: std::sync::OnceLock<Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>>> =
        std::sync::OnceLock::new();
    let Some(out) = OUT.get_or_init(|| {
        let path = std::env::var_os("AEGON_MOE_TRACE")?;
        let file = std::fs::File::create(path).ok()?;
        Some(std::sync::Mutex::new(std::io::BufWriter::new(file)))
    }) else {
        return;
    };
    let mut w = out.lock().unwrap();
    let _ = write!(w, "{kind} {layer}");
    for e in experts {
        let _ = write!(w, " {e}");
    }
    let _ = writeln!(w);
    if layer + 1 == 40 {
        let _ = w.flush();
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    pub prefetch_wasted: u64,
    pub prefetch_cancelled: u64,
    pub evictions: u64,
    pub promotions: u64,
}

impl CacheStats {
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    #[inline]
    pub fn prefetch_hit_rate(&self) -> f64 {
        let resolved = self.prefetch_hits + self.prefetch_wasted;
        if resolved == 0 {
            0.0
        } else {
            self.prefetch_hits as f64 / resolved as f64
        }
    }

    #[inline]
    pub const fn combine(self, other: Self) -> Self {
        Self {
            hits: self.hits.saturating_add(other.hits),
            misses: self.misses.saturating_add(other.misses),
            prefetch_issued: self.prefetch_issued.saturating_add(other.prefetch_issued),
            prefetch_hits: self.prefetch_hits.saturating_add(other.prefetch_hits),
            prefetch_wasted: self.prefetch_wasted.saturating_add(other.prefetch_wasted),
            prefetch_cancelled: self.prefetch_cancelled.saturating_add(other.prefetch_cancelled),
            evictions: self.evictions.saturating_add(other.evictions),
            promotions: self.promotions.saturating_add(other.promotions),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    OutputLenMismatch { expected: usize, got: usize },
    InsufficientCapacity {
        needed_misses: usize,
        available_evictable: usize,
        capacity: usize,
        inflight_prefetches: usize,
    },
    KeyOutOfRange {
        layer: usize,
        expert: u32,
        num_layers: usize,
        num_experts: usize,
    },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutputLenMismatch { expected, got } => {
                write!(f, "plan_single output slice len {got} != experts len {expected}")
            }
            Self::InsufficientCapacity {
                needed_misses,
                available_evictable,
                capacity,
                inflight_prefetches,
            } => write!(
                f,
                "insufficient expert cache slots for pinned epoch: need {needed_misses} misses, \
                 only {available_evictable} evictable (capacity={capacity}, inflight_prefetches={inflight_prefetches})"
            ),
            Self::KeyOutOfRange {
                layer,
                expert,
                num_layers,
                num_experts,
            } => write!(
                f,
                "expert key (layer={layer}, expert={expert}) out of range ({num_layers}x{num_experts})"
            ),
        }
    }
}

impl std::error::Error for CacheError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertCacheConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub capacity: usize,
    pub probation_capacity: Option<usize>,
}

impl ExpertCacheConfig {
    pub const fn new(num_layers: usize, num_experts: usize, top_k: usize, capacity: usize) -> Self {
        Self {
            num_layers,
            num_experts,
            top_k,
            capacity,
            probation_capacity: None,
        }
    }
}

mod multi_pool;
mod policy;
mod single_pool;
mod two_pool;

pub use multi_pool::{
    MAX_MULTI_POOL_CLASSES, MultiPoolBudgetPlan, MultiPoolClassInfo, MultiPoolExpertCache,
    analyze_fitq_size_classes, bucket_expert_strides, compute_multi_pool_t2_strides,
    plan_multi_pool_budget,
};
pub use policy::{
    DEVICE_CAP_8GB_BYTES, DEVICE_CAP_12GB_BYTES, DEVICE_CAP_16GB_BYTES, ExpertCachePolicy,
    HeadroomStatus, MIN_EXPERT_CACHE_SLOTS, PINNED_HEADROOM_RESERVE_BYTES, PinnedBudgetError,
    PinnedBudgetInput, PinnedBudgetPlan, SlabPlan, TURN_HEADROOM_MIN_BYTES,
    auto_budget_bytes_for_mem, cache_budget_bytes, cache_budget_bytes_with,
    check_mandatory_pinned_for_mem, check_mandatory_pinned_with, device_pinned_cap_bytes,
    effective_mem_at_load, parse_proc_meminfo, pinned_ceiling_bytes, plan_pinned_budget_with,
    plan_slabs, plan_slabs_for_budget, plan_slabs_pinned, plan_slabs_pinned_for_mem,
    read_system_memory, read_system_memory_effective, recheck_pinned_headroom,
    recheck_pinned_headroom_with,
};
pub use single_pool::ExpertCache;
pub use two_pool::{
    TwoPoolBudgetPlan, TwoPoolClassInfo, TwoPoolExpertCache, default_two_pool_large_pct,
    plan_two_pool_budget, read_q3_pool_pct_env,
};

#[cfg(test)]
mod tests;
