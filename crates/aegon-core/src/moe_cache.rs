//! Backend-agnostic Zipf/frequency-aware MoE expert cache slot policy.
//!
//! This module manages **slot allocation, eviction, epoch pinning, grouped-batch CSR planning,
//! speculative prefetch reservation, and RAM budget/slab sizing** without owning any device or
//! host buffer memory. Backends (Vulkan SSBO slabs, Hexagon FastRPC `rpcmem` slabs, CPU) map
//! each `slot: usize` in `0..capacity` to their own `(slab_idx, byte_off)` or `(ptr, dsp_va)`.
//!
//! # Eviction policy: Frequency-Filtered Segmented LRU (TinyLFU-SLRU)
//! - Slots are partitioned into two O(1) intrusive doubly-linked lists in a flat arena (zero
//!   heap allocation on the hot path after construction):
//!   - **Probation** (~12–15% of slots, at least `max(2 * top_k, 16)` clamped to `capacity`):
//!     receives cold misses and speculative prefetches. Single-use experts cycle through
//!     probation without disturbing hot experts.
//!   - **Protected** (~85–88% of slots): holds repeatedly accessed hot experts.
//! - A compact decayed frequency table tracks access counts per `(layer, expert)` (exact `Vec<u8>`
//!   when `num_layers * num_experts <= 262_144`, otherwise a fixed-size 4-row Count-Min Sketch),
//!   periodically halved so the policy adapts to phase shifts while preserving Zipf hot sets.
//! - Promotions from Probation to Protected duel against Protected's LRU tail by frequency
//!   (rejuvenating Protected's tail if it is strictly hotter), and victim selection inspects a
//!   small tail window in Probation to avoid evicting recently demoted hot experts.
//!
//! # Epoch pinning & prefetch safety
//! - Every `plan_single` / `plan_grouped` call advances `epoch` and pins every slot touched by
//!   that plan so later misses in the same plan never evict a sibling hit or miss slot.
//! - `prefetch_reserve` only evicts from `Free` or unpinned `Ready` slots in `Probation` (never
//!   `Protected`, never `pin_epoch == current_epoch`, never `SlotState::Prefetching`).
//! - Slots in `SlotState::Prefetching` are never evicted until the caller calls
//!   `prefetch_complete(slot)` or `prefetch_cancel(slot)`, guaranteeing zero data races between
//!   background prefetch workers and demand execution.

use std::fmt;

const NONE_IDX: u32 = u32::MAX;
const DIRECT_KEY_LIMIT: usize = 1 << 18; // 262,144 keys (1 MiB index + 256 KiB freq table)
const VICTIM_SCAN_WINDOW: usize = 4;

/// Default auto-sizing hard ceiling on hosts with large RAM (8 GiB).
pub const AUTO_CACHE_MAX_BYTES: usize = 12 * 1024 * 1024 * 1024;
/// Fallback auto-sizing budget when `/proc/meminfo` is unavailable (1.5 GiB).
pub const FALLBACK_CACHE_BYTES: usize = 1536 * 1024 * 1024;

/// Strongly-typed MoE expert identifier supporting > 4096 experts and > 4096 layers.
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

/// Lifecycle state of a cache slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    /// Slot is free and holds no expert.
    Empty,
    /// Slot holds valid, ready-to-read expert weights.
    Ready,
    /// Slot was reserved via `prefetch_reserve` and an async fill is in progress.
    /// Consumers must wait on the corresponding prefetch job before reading, and the slot
    /// cannot be evicted until `prefetch_complete` or `prefetch_cancel` is called.
    Prefetching,
}

/// Per-expert result of `ExpertCache::plan_single`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotDecision {
    /// Expert is already resident and ready in `slot`.
    Hit(usize),
    /// Expert is currently being prefetched into `slot`. Caller must wait on the prefetch
    /// job before reading `slot`, then call `prefetch_complete(slot)` (or fill synchronously
    /// on cancel/error).
    PrefetchPending(usize),
    /// Expert missed; `slot` has been reserved and pinned for the current epoch.
    /// Caller must load `(layer, expert)` weights into `slot` before executing it.
    Miss(usize),
    /// Duplicate expert ID within the same `plan_single` call whose first occurrence was
    /// `Miss(slot)`. Caller must execute it after `slot` is filled, without issuing a second
    /// copy job.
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

/// Aggregate counts returned by `ExpertCache::plan_single`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SinglePlanSummary {
    pub hits: usize,
    pub prefetch_pending: usize,
    pub misses: usize,
}

/// Record of a `Ready` expert evicted from a T1 slot so callers (e.g. T2 RAM tier)
/// can demote its bytes before the slot is overwritten.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictedSlot {
    pub slot: usize,
    pub key: ExpertKey,
    pub freq: u8,
}

/// One routed `(token, expert, weight)` entry for `ExpertCache::plan_grouped`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertAssignment {
    pub token: u32,
    pub expert: u32,
    pub weight: f32,
}

/// Cache status of a unique expert group in `GroupedPlan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupStatus {
    /// Already cached and ready in `slot`.
    Hit,
    /// Currently being prefetched into `slot`; wait on prefetcher before reading.
    PrefetchPending,
    /// Missed; `slot` has been reserved and pinned for this epoch; caller must fill before reading.
    Miss,
}

/// One unique expert group produced by `ExpertCache::plan_grouped`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGroup {
    pub expert: u32,
    pub slot: usize,
    pub status: GroupStatus,
    /// Start offset into `GroupedPlan::tokens` and `GroupedPlan::weights`.
    pub tok_offset: u32,
    /// Number of tokens routed to `expert` in this batch.
    pub tok_count: u32,
}

/// Reusable CSR-style output buffer for `ExpertCache::plan_grouped`.
///
/// Construct once via `GroupedPlan::with_capacity(num_experts, max_assignments)` and reuse
/// across layers and batches for zero per-call heap allocations on the hot path.
#[derive(Debug, Default)]
pub struct GroupedPlan {
    /// Unique experts referenced in this layer's batch.
    pub groups: Vec<ExpertGroup>,
    /// Indices into `groups` whose status is `GroupStatus::Hit`.
    pub hit_groups: Vec<usize>,
    /// Indices into `groups` whose status is `GroupStatus::PrefetchPending`.
    pub pending_groups: Vec<usize>,
    /// Indices into `groups` whose status is `GroupStatus::Miss`.
    pub miss_groups: Vec<usize>,
    /// Flat CSR array of token indices (length == `assignments.len()`).
    pub tokens: Vec<u32>,
    /// Flat CSR array of routing weights parallel to `tokens`.
    pub weights: Vec<f32>,
    // Internal reusable scratch for O(N) counting-sort CSR build.
    eid_to_grp: Vec<u32>,
    counts: Vec<u32>,
    write_pos: Vec<u32>,
    // Fallback scratch when expert IDs exceed DIRECT_KEY_LIMIT.
    order_scratch: Vec<usize>,
}

impl GroupedPlan {
    /// Pre-allocate scratch buffers for up to `num_experts` and `max_assignments` (`B * top_k`).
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

    /// Token indices routed to `grp`.
    #[inline]
    pub fn group_tokens(&self, grp: &ExpertGroup) -> &[u32] {
        let s = grp.tok_offset as usize;
        &self.tokens[s..s + grp.tok_count as usize]
    }

    /// Routing weights parallel to `group_tokens(grp)`.
    #[inline]
    pub fn group_weights(&self, grp: &ExpertGroup) -> &[f32] {
        let s = grp.tok_offset as usize;
        &self.weights[s..s + grp.tok_count as usize]
    }
}

/// Optional access trace (`AEGON_MOE_TRACE=<path>`): one line per planned layer (`S`/`G`, layer,
/// unique experts) and per predicted expert (`P`, layer, expert). Replayed by `examples/moe_sim.rs`.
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
    // Statics are never dropped, so flush once per token.
    if layer + 1 == 40 {
        let _ = w.flush();
    }
}

/// Cumulative cache statistics.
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

/// Errors returned by `ExpertCache` planning operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    /// Output slice length passed to `plan_single` does not match `experts.len()`.
    OutputLenMismatch { expected: usize, got: usize },
    /// Cache has fewer evictable slots than the number of distinct uncached experts
    /// required in a single pinned epoch (including slots held by in-flight prefetches).
    InsufficientCapacity {
        needed_misses: usize,
        available_evictable: usize,
        capacity: usize,
        inflight_prefetches: usize,
    },
    /// Key `(layer, expert)` is outside `(num_layers, num_experts)` configured on the cache.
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

/// Static configuration for `ExpertCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertCacheConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub capacity: usize,
    /// Optional explicit probation capacity; if `None`, auto-computed (~12.5% of capacity,
    /// at least `max(2 * top_k, 16)` clamped to `capacity`).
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

// ---------------------------------------------------------------------------
// Internal zero-alloc O(1) data structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Segment {
    Free,
    Probation,
    Protected,
}

#[derive(Debug, Clone, Copy)]
struct SlotNode {
    key: ExpertKey,
    state: SlotState,
    segment: Segment,
    prev: u32,
    next: u32,
    pin_epoch: u64,
    prefetched_unused: bool,
    /// Layer ID for which this slot is prediction-protected (`NONE_IDX` = not protected).
    protected_for_layer: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SegmentList {
    head: u32, // MRU
    tail: u32, // LRU
    len: usize,
}

impl SegmentList {
    const fn empty() -> Self {
        Self {
            head: NONE_IDX,
            tail: NONE_IDX,
            len: 0,
        }
    }
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Zero-alloc after construction key -> slot index map.
enum KeyIndex {
    /// O(1) direct flat table when `num_layers * num_experts <= DIRECT_KEY_LIMIT`.
    Direct {
        table: Vec<u32>,
        num_experts: usize,
    },
    /// Fixed-capacity open-addressed hash table with backward-shift deletion (no tombstones).
    Hashed {
        entries: Vec<(u64, u32)>,
        mask: usize,
    },
}

impl KeyIndex {
    fn new(num_layers: usize, num_experts: usize, capacity: usize) -> Self {
        if let Some(total) = num_layers.checked_mul(num_experts) {
            if total > 0 && total <= DIRECT_KEY_LIMIT {
                return Self::Direct {
                    table: vec![NONE_IDX; total],
                    num_experts,
                };
            }
        }
        // Load factor <= 0.25 guarantees short linear probe chains and zero resizes.
        let size = capacity.saturating_mul(4).next_power_of_two().max(16);
        Self::Hashed {
            entries: vec![(0, NONE_IDX); size],
            mask: size - 1,
        }
    }

    #[inline]
    fn get(&self, key: ExpertKey) -> Option<usize> {
        match self {
            Self::Direct { table, num_experts } => {
                let idx = (key.layer as usize) * (*num_experts) + (key.expert as usize);
                let s = table[idx];
                if s == NONE_IDX { None } else { Some(s as usize) }
            }
            Self::Hashed { entries, mask } => {
                let k = key.to_u64();
                let mut i = (splitmix64(k) as usize) & *mask;
                loop {
                    let (ek, ev) = entries[i];
                    if ev == NONE_IDX {
                        return None;
                    }
                    if ek == k {
                        return Some(ev as usize);
                    }
                    i = (i + 1) & *mask;
                }
            }
        }
    }

    #[inline]
    fn insert(&mut self, key: ExpertKey, slot: usize) {
        let sv = slot as u32;
        match self {
            Self::Direct { table, num_experts } => {
                let idx = (key.layer as usize) * (*num_experts) + (key.expert as usize);
                table[idx] = sv;
            }
            Self::Hashed { entries, mask } => {
                let k = key.to_u64();
                let mut i = (splitmix64(k) as usize) & *mask;
                loop {
                    let (ek, ev) = entries[i];
                    if ev == NONE_IDX || ek == k {
                        entries[i] = (k, sv);
                        return;
                    }
                    i = (i + 1) & *mask;
                }
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: ExpertKey) {
        match self {
            Self::Direct { table, num_experts } => {
                let idx = (key.layer as usize) * (*num_experts) + (key.expert as usize);
                table[idx] = NONE_IDX;
            }
            Self::Hashed { entries, mask } => {
                let k = key.to_u64();
                let m = *mask;
                let mut pos = (splitmix64(k) as usize) & m;
                loop {
                    let (ek, ev) = entries[pos];
                    if ev == NONE_IDX {
                        return;
                    }
                    if ek == k {
                        break;
                    }
                    pos = (pos + 1) & m;
                }
                let mut hole = pos;
                let mut cur = (hole + 1) & m;
                loop {
                    let (ck, cv) = entries[cur];
                    if cv == NONE_IDX {
                        entries[hole] = (0, NONE_IDX);
                        return;
                    }
                    let ideal = (splitmix64(ck) as usize) & m;
                    let dist_hole = hole.wrapping_sub(ideal) & m;
                    let dist_cur = cur.wrapping_sub(ideal) & m;
                    if dist_hole < dist_cur {
                        entries[hole] = (ck, cv);
                        hole = cur;
                    }
                    cur = (cur + 1) & m;
                }
            }
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Direct { table, .. } => table.fill(NONE_IDX),
            Self::Hashed { entries, .. } => entries.fill((0, NONE_IDX)),
        }
    }
}

/// Decayed frequency estimator: exact `Vec<u8>` for normal MoE keyspaces, 4-row Count-Min Sketch
/// for massive keyspaces (> 262,144 layer×expert pairs).
enum FreqTable {
    Exact {
        counts: Vec<u8>,
        num_experts: usize,
        ops: usize,
        decay_period: usize,
    },
    Sketch {
        rows: Vec<u8>, // 4 * width
        mask: usize,
        width: usize,
        ops: usize,
        decay_period: usize,
    },
}

impl FreqTable {
    fn new(num_layers: usize, num_experts: usize, capacity: usize) -> Self {
        // Decay every ~16 * capacity demand accesses so Zipf skew builds clear separation
        // while still adapting smoothly to workload shifts.
        let decay_period = capacity.saturating_mul(16).max(1024);
        if let Some(total) = num_layers.checked_mul(num_experts) {
            if total > 0 && total <= DIRECT_KEY_LIMIT {
                return Self::Exact {
                    counts: vec![0u8; total],
                    num_experts,
                    ops: 0,
                    decay_period,
                };
            }
        }
        let width = capacity.saturating_mul(4).next_power_of_two().clamp(256, 65536);
        Self::Sketch {
            rows: vec![0u8; 4 * width],
            mask: width - 1,
            width,
            ops: 0,
            decay_period,
        }
    }

    #[inline]
    fn estimate(&self, key: ExpertKey) -> u8 {
        match self {
            Self::Exact { counts, num_experts, .. } => {
                counts[(key.layer as usize) * (*num_experts) + (key.expert as usize)]
            }
            Self::Sketch { rows, mask, width, .. } => {
                let k = key.to_u64();
                let h0 = splitmix64(k);
                let h1 = splitmix64(h0 ^ 0xa076_1d64_78bd_642f);
                let i0 = (h0 as usize) & *mask;
                let i1 = ((h0 >> 32) as usize) & *mask;
                let i2 = (h1 as usize) & *mask;
                let i3 = ((h1 >> 32) as usize) & *mask;
                let w = *width;
                rows[i0]
                    .min(rows[w + i1])
                    .min(rows[2 * w + i2])
                    .min(rows[3 * w + i3])
            }
        }
    }

    #[inline]
    fn increment(&mut self, key: ExpertKey) -> u8 {
        match self {
            Self::Exact {
                counts,
                num_experts,
                ops,
                decay_period,
            } => {
                let idx = (key.layer as usize) * (*num_experts) + (key.expert as usize);
                let v = counts[idx].saturating_add(1);
                counts[idx] = v;
                *ops += 1;
                if *ops >= *decay_period {
                    *ops = 0;
                    for c in counts.iter_mut() {
                        *c >>= 1;
                    }
                    return counts[idx];
                }
                v
            }
            Self::Sketch {
                rows,
                mask,
                width,
                ops,
                decay_period,
            } => {
                let k = key.to_u64();
                let h0 = splitmix64(k);
                let h1 = splitmix64(h0 ^ 0xa076_1d64_78bd_642f);
                let i0 = (h0 as usize) & *mask;
                let i1 = ((h0 >> 32) as usize) & *mask;
                let i2 = (h1 as usize) & *mask;
                let i3 = ((h1 >> 32) as usize) & *mask;
                let w = *width;
                let v0 = rows[i0].saturating_add(1);
                let v1 = rows[w + i1].saturating_add(1);
                let v2 = rows[2 * w + i2].saturating_add(1);
                let v3 = rows[3 * w + i3].saturating_add(1);
                rows[i0] = v0;
                rows[w + i1] = v1;
                rows[2 * w + i2] = v2;
                rows[3 * w + i3] = v3;
                *ops += 1;
                if *ops >= *decay_period {
                    *ops = 0;
                    for c in rows.iter_mut() {
                        *c >>= 1;
                    }
                    return rows[i0]
                        .min(rows[w + i1])
                        .min(rows[2 * w + i2])
                        .min(rows[3 * w + i3]);
                }
                v0.min(v1).min(v2).min(v3)
            }
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Exact { counts, ops, .. } => {
                counts.fill(0);
                *ops = 0;
            }
            Self::Sketch { rows, ops, .. } => {
                rows.fill(0);
                *ops = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ExpertCache
// ---------------------------------------------------------------------------

/// Backend-agnostic Zipf/frequency-aware MoE expert cache slot policy.
pub struct ExpertCache {
    num_layers: usize,
    num_experts: usize,
    top_k: usize,
    capacity: usize,
    prob_cap: usize,
    prot_cap: usize,
    slots: Vec<SlotNode>,
    free: SegmentList,
    probation: SegmentList,
    protected: SegmentList,
    key_index: KeyIndex,
    freq: FreqTable,
    epoch: u64,
    inflight_prefetches: usize,
    pred_protected_slots: Vec<usize>,
    max_pred_protected: usize,
    stats: CacheStats,
    last_evictions: Vec<EvictedSlot>,
}

impl ExpertCache {
    /// Create a new cache slot policy with `cfg.capacity` slots.
    pub fn new(cfg: ExpertCacheConfig) -> Self {
        let cap = cfg.capacity;
        let prob_cap = if cap == 0 {
            0
        } else if let Some(p) = cfg.probation_capacity {
            p.clamp(1, cap)
        } else if cap <= 4 {
            cap
        } else {
            let min_prob = cfg.top_k.saturating_mul(2).max(16);
            let frac_prob = cap / 8; // 12.5% probation, 87.5% protected
            frac_prob.max(min_prob).min(cap)
        };
        let prot_cap = cap.saturating_sub(prob_cap);
        // Bounded prediction-protected slot cap so predicted experts can never exhaust the cache.
        let max_pred_protected = if cap <= cfg.top_k.max(1) {
            0
        } else {
            (cap / 4)
                .min(128)
                .min(cap.saturating_sub(cfg.top_k.max(1)))
                .max(1)
        };

        let mut slots = Vec::with_capacity(cap);
        for i in 0..cap {
            let prev = if i == 0 { NONE_IDX } else { (i - 1) as u32 };
            let next = if i + 1 == cap { NONE_IDX } else { (i + 1) as u32 };
            slots.push(SlotNode {
                key: ExpertKey { layer: 0, expert: 0 },
                state: SlotState::Empty,
                segment: Segment::Free,
                prev,
                next,
                pin_epoch: 0,
                prefetched_unused: false,
                protected_for_layer: NONE_IDX,
            });
        }
        let free = if cap == 0 {
            SegmentList::empty()
        } else {
            SegmentList {
                head: 0,
                tail: (cap - 1) as u32,
                len: cap,
            }
        };

        Self {
            num_layers: cfg.num_layers,
            num_experts: cfg.num_experts,
            top_k: cfg.top_k,
            capacity: cap,
            prob_cap,
            prot_cap,
            slots,
            free,
            probation: SegmentList::empty(),
            protected: SegmentList::empty(),
            key_index: KeyIndex::new(cfg.num_layers, cfg.num_experts, cap),
            freq: FreqTable::new(cfg.num_layers, cfg.num_experts, cap),
            epoch: 1,
            inflight_prefetches: 0,
            pred_protected_slots: Vec::with_capacity(max_pred_protected),
            max_pred_protected,
            stats: CacheStats::default(),
            last_evictions: Vec::new(),
        }
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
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
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    #[inline]
    pub const fn probation_capacity(&self) -> usize {
        self.prob_cap
    }

    #[inline]
    pub const fn protected_capacity(&self) -> usize {
        self.prot_cap
    }

    #[inline]
    pub const fn probation_len(&self) -> usize {
        self.probation.len
    }

    #[inline]
    pub const fn protected_len(&self) -> usize {
        self.protected.len
    }

    #[inline]
    pub const fn free_len(&self) -> usize {
        self.free.len
    }

    #[inline]
    pub const fn inflight_prefetches(&self) -> usize {
        self.inflight_prefetches
    }

    #[inline]
    pub fn pred_protected_count(&self) -> usize {
        self.pred_protected_slots.len()
    }

    #[inline]
    pub const fn max_pred_protected(&self) -> usize {
        self.max_pred_protected
    }

    #[inline]
    pub fn is_pred_protected(&self, slot: usize) -> bool {
        slot < self.capacity && self.slots[slot].protected_for_layer != NONE_IDX
    }

    /// Protect an already-resident `(layer, expert)` from eviction until `layer` consumes it
    /// or [`Self::retire_predicted_for_layer`] retires `layer`. Bounded by `max_pred_protected`
    /// so prediction protection can never exhaust slots. Returns `true` if protected.
    pub fn protect_predicted(&mut self, layer: usize, expert: u32) -> bool {
        if layer >= self.num_layers || (expert as usize) >= self.num_experts {
            return false;
        }
        let key = ExpertKey::new(layer, expert);
        let Some(slot) = self.key_index.get(key) else {
            return false;
        };
        if self.slots[slot].state == SlotState::Empty {
            return false;
        }
        self.set_pred_protected(slot, layer)
    }

    /// Release eviction protection on all slots protected for `layer`.
    /// Call right after `layer` finishes planning so unpicked predictions become evictable again.
    pub fn retire_predicted_for_layer(&mut self, layer: usize) -> usize {
        let target = layer as u32;
        let mut retired = 0usize;
        let mut i = 0usize;
        while i < self.pred_protected_slots.len() {
            let slot = self.pred_protected_slots[i];
            if self.slots[slot].protected_for_layer == target {
                self.slots[slot].protected_for_layer = NONE_IDX;
                self.pred_protected_slots.swap_remove(i);
                retired += 1;
            } else {
                i += 1;
            }
        }
        retired
    }

    /// Release eviction protection on all prediction-protected slots across all layers.
    pub fn retire_all_predicted(&mut self) -> usize {
        let retired = self.pred_protected_slots.len();
        for slot in self.pred_protected_slots.drain(..) {
            self.slots[slot].protected_for_layer = NONE_IDX;
        }
        retired
    }

    #[inline]
    fn set_pred_protected(&mut self, slot: usize, layer: usize) -> bool {
        if self.slots[slot].protected_for_layer != NONE_IDX {
            self.slots[slot].protected_for_layer = layer as u32;
            return true;
        }
        if self.pred_protected_slots.len() >= self.max_pred_protected {
            return false;
        }
        self.slots[slot].protected_for_layer = layer as u32;
        self.pred_protected_slots.push(slot);
        true
    }

    #[inline]
    fn clear_pred_protected(&mut self, slot: usize) {
        if self.slots[slot].protected_for_layer != NONE_IDX {
            self.slots[slot].protected_for_layer = NONE_IDX;
            if let Some(pos) = self.pred_protected_slots.iter().position(|&s| s == slot) {
                self.pred_protected_slots.swap_remove(pos);
            }
        }
    }

    #[inline]
    pub const fn current_epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub const fn stats(&self) -> CacheStats {
        self.stats
    }

    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = CacheStats::default();
    }

    /// Evictions recorded during the most recent `plan_single` or `plan_grouped` call.
    /// Each entry was `SlotState::Ready` immediately before the call and has now been
    /// reassigned to a demand miss slot (which the caller has not overwritten yet).
    #[inline]
    pub fn last_evictions(&self) -> &[EvictedSlot] {
        &self.last_evictions
    }

    /// Decayed frequency estimate for `key` (0..=255).
    #[inline]
    pub fn freq_estimate(&self, key: ExpertKey) -> u8 {
        if (key.layer as usize) >= self.num_layers || (key.expert as usize) >= self.num_experts {
            return 0;
        }
        self.freq.estimate(key)
    }

    #[inline]
    pub fn slot_state(&self, slot: usize) -> SlotState {
        self.slots[slot].state
    }

    #[inline]
    pub fn slot_key(&self, slot: usize) -> Option<ExpertKey> {
        let s = &self.slots[slot];
        if s.state == SlotState::Empty {
            None
        } else {
            Some(s.key)
        }
    }

    /// Clear all cached entries and frequency history. Caller must ensure no prefetch
    /// workers are currently writing to any slot before calling `clear`.
    pub fn clear(&mut self) {
        self.key_index.clear();
        self.freq.clear();
        self.probation = SegmentList::empty();
        self.protected = SegmentList::empty();
        self.inflight_prefetches = 0;
        self.pred_protected_slots.clear();
        self.last_evictions.clear();
        let cap = self.capacity;
        for (i, s) in self.slots.iter_mut().enumerate() {
            s.state = SlotState::Empty;
            s.segment = Segment::Free;
            s.prev = if i == 0 { NONE_IDX } else { (i - 1) as u32 };
            s.next = if i + 1 == cap { NONE_IDX } else { (i + 1) as u32 };
            s.pin_epoch = 0;
            s.prefetched_unused = false;
            s.protected_for_layer = NONE_IDX;
        }
        self.free = if cap == 0 {
            SegmentList::empty()
        } else {
            SegmentList {
                head: 0,
                tail: (cap - 1) as u32,
                len: cap,
            }
        };
        self.epoch = self.epoch.wrapping_add(1).max(1);
    }

    /// Resize the cache slot table to `new_capacity`, preserving resident `Ready` experts in
    /// kept slots `0..new_capacity` (maintaining MRU->LRU order and frequency history) while
    /// marking any experts in dropped slots `>= new_capacity` absent and putting any newly
    /// added slots `old_capacity..new_capacity` onto the `Free` list.
    ///
    /// Caller must cancel/drain all in-flight prefetches before calling `resize_capacity`.
    /// Returns the number of previously `Ready` experts dropped because their slot was `>= new_capacity`.
    pub fn resize_capacity(&mut self, new_capacity: usize) -> usize {
        debug_assert_eq!(
            self.inflight_prefetches, 0,
            "ExpertCache::resize_capacity requires all in-flight prefetches to be drained first"
        );
        let mut surv_prot: Vec<(usize, ExpertKey)> = Vec::new();
        let mut surv_prob: Vec<(usize, ExpertKey)> = Vec::new();
        let mut dropped = 0usize;

        let mut cur = self.protected.head;
        while cur != NONE_IDX {
            let idx = cur as usize;
            let node = self.slots[idx];
            cur = node.next;
            if node.state == SlotState::Ready {
                if idx < new_capacity {
                    surv_prot.push((idx, node.key));
                } else {
                    dropped += 1;
                }
            }
        }
        let mut cur = self.probation.head;
        while cur != NONE_IDX {
            let idx = cur as usize;
            let node = self.slots[idx];
            cur = node.next;
            if node.state == SlotState::Ready {
                if idx < new_capacity {
                    surv_prob.push((idx, node.key));
                } else {
                    dropped += 1;
                }
            }
        }

        let prob_cap = if new_capacity == 0 {
            0
        } else if new_capacity <= 4 {
            new_capacity
        } else {
            let min_prob = self.top_k.saturating_mul(2).max(16);
            let frac_prob = new_capacity / 8;
            frac_prob.max(min_prob).min(new_capacity)
        };
        let prot_cap = new_capacity.saturating_sub(prob_cap);
        let max_pred_protected = if new_capacity <= self.top_k.max(1) {
            0
        } else {
            (new_capacity / 4)
                .min(128)
                .min(new_capacity.saturating_sub(self.top_k.max(1)))
                .max(1)
        };

        self.capacity = new_capacity;
        self.prob_cap = prob_cap;
        self.prot_cap = prot_cap;
        self.probation = SegmentList::empty();
        self.protected = SegmentList::empty();
        self.free = SegmentList::empty();
        self.inflight_prefetches = 0;
        self.pred_protected_slots.clear();
        self.max_pred_protected = max_pred_protected;
        self.last_evictions.clear();
        self.key_index = KeyIndex::new(self.num_layers, self.num_experts, new_capacity);
        self.slots = vec![
            SlotNode {
                key: ExpertKey { layer: 0, expert: 0 },
                state: SlotState::Empty,
                segment: Segment::Free,
                prev: NONE_IDX,
                next: NONE_IDX,
                pin_epoch: 0,
                prefetched_unused: false,
                protected_for_layer: NONE_IDX,
            };
            new_capacity
        ];

        let mut occupied = vec![false; new_capacity];
        let keep_prot = surv_prot.len().min(prot_cap);
        for &(slot, key) in surv_prot[..keep_prot].iter().rev() {
            let s = &mut self.slots[slot];
            s.key = key;
            s.state = SlotState::Ready;
            s.pin_epoch = 0;
            s.prefetched_unused = false;
            self.key_index.insert(key, slot);
            self.push_front(Segment::Protected, slot);
            occupied[slot] = true;
        }
        // Surviving probation entries stay in MRU->LRU order; any overflow from protected
        // goes ahead of them at the MRU end of probation so hot experts aren't evicted first.
        for &(slot, key) in surv_prob.iter().rev() {
            let s = &mut self.slots[slot];
            s.key = key;
            s.state = SlotState::Ready;
            s.pin_epoch = 0;
            s.prefetched_unused = false;
            self.key_index.insert(key, slot);
            self.push_front(Segment::Probation, slot);
            occupied[slot] = true;
        }
        for &(slot, key) in surv_prot[keep_prot..].iter().rev() {
            let s = &mut self.slots[slot];
            s.key = key;
            s.state = SlotState::Ready;
            s.pin_epoch = 0;
            s.prefetched_unused = false;
            self.key_index.insert(key, slot);
            self.push_front(Segment::Probation, slot);
            occupied[slot] = true;
        }
        for slot in (0..new_capacity).rev() {
            if !occupied[slot] {
                self.push_front(Segment::Free, slot);
            }
        }
        self.epoch = self.epoch.wrapping_add(1).max(1);
        dropped
    }

    /// Check whether `(layer, expert)` is currently cached (either `Ready` or `Prefetching`).
    #[inline]
    pub fn peek(&self, layer: usize, expert: u32) -> Option<(usize, SlotState)> {
        if layer >= self.num_layers || (expert as usize) >= self.num_experts {
            return None;
        }
        let key = ExpertKey::new(layer, expert);
        self.key_index.get(key).map(|s| (s, self.slots[s].state))
    }

    /// Read-only pre-flight check for `plan_single` so multi-pool facades can validate every
    /// pool before mutating any of them.
    fn check_single_capacity(&self, layer: usize, experts: &[u32]) -> Result<(), CacheError> {
        let mut unique_hits_ready = 0usize;
        let mut unique_misses = 0usize;
        let mut unique_prefetch_hits = 0usize;
        for (i, &eid) in experts.iter().enumerate() {
            if experts[..i].contains(&eid) {
                continue;
            }
            let key = ExpertKey::new(layer, eid);
            match self.key_index.get(key) {
                Some(slot) => match self.slots[slot].state {
                    SlotState::Ready => unique_hits_ready += 1,
                    SlotState::Prefetching => unique_prefetch_hits += 1,
                    SlotState::Empty => unique_misses += 1,
                },
                None => unique_misses += 1,
            }
        }
        let other_inflight = self.inflight_prefetches.saturating_sub(unique_prefetch_hits);
        let available_evictable = self
            .capacity
            .saturating_sub(unique_hits_ready)
            .saturating_sub(unique_prefetch_hits)
            .saturating_sub(other_inflight);
        if unique_misses > available_evictable {
            return Err(CacheError::InsufficientCapacity {
                needed_misses: unique_misses,
                available_evictable,
                capacity: self.capacity,
                inflight_prefetches: self.inflight_prefetches,
            });
        }
        Ok(())
    }

    /// Plan a single token's selected experts for `layer` with zero heap allocations.
    ///
    /// Pass 1 resolves all `Hit` and `PrefetchPending` experts and pins them to the new epoch.
    /// Pass 2 reserves disjoint victim slots for all unique `Miss` experts (also pinned to this
    /// epoch). Duplicate expert IDs in `experts` map to `DuplicateMiss(slot)` when missed so
    /// callers do not issue duplicate copies.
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

        // Pre-flight capacity check so errors leave cache state untouched.
        self.check_single_capacity(layer, experts)?;

        trace('S', layer, experts.iter().copied());
        self.last_evictions.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
        }
        let cur_epoch = self.epoch;

        let mut summary = SinglePlanSummary::default();

        // Pass 1: resolve all hits and in-flight prefetches and pin them to `cur_epoch`.
        for (i, &eid) in experts.iter().enumerate() {
            let key = ExpertKey::new(layer, eid);
            if let Some(slot) = self.key_index.get(key) {
                let state = self.slots[slot].state;
                self.touch_hit(slot, key, cur_epoch);
                match state {
                    SlotState::Ready => {
                        out[i] = SlotDecision::Hit(slot);
                        summary.hits += 1;
                    }
                    SlotState::Prefetching => {
                        out[i] = SlotDecision::PrefetchPending(slot);
                        summary.prefetch_pending += 1;
                    }
                    SlotState::Empty => unreachable!("empty slot present in key_index"),
                }
            } else {
                // Sentinel until Pass 2 assigns a victim slot.
                out[i] = SlotDecision::Miss(usize::MAX);
            }
        }

        // Pass 2: assign disjoint victim slots for misses.
        for (i, &eid) in experts.iter().enumerate() {
            if !matches!(out[i], SlotDecision::Miss(usize::MAX)) {
                continue;
            }
            let key = ExpertKey::new(layer, eid);
            // Defensive: duplicate expert ID in the same `experts` slice shares the same slot.
            if let Some(slot) = self.key_index.get(key) {
                self.slots[slot].pin_epoch = cur_epoch;
                out[i] = SlotDecision::DuplicateMiss(slot);
                continue;
            }
            let slot = self
                .allocate_demand_slot(key, cur_epoch)
                .expect("pre-flight capacity check guaranteed an evictable slot");
            out[i] = SlotDecision::Miss(slot);
            summary.misses += 1;
        }

        Ok(summary)
    }

    /// Build CSR groups in `plan` from `assignments` without mutating cache state.
    fn build_grouped_csr(
        num_experts: usize,
        assignments: &[ExpertAssignment],
        plan: &mut GroupedPlan,
    ) {
        plan.groups.clear();
        plan.hit_groups.clear();
        plan.pending_groups.clear();
        plan.miss_groups.clear();
        plan.tokens.clear();
        plan.weights.clear();
        plan.counts.clear();
        plan.write_pos.clear();

        if assignments.is_empty() {
            return;
        }

        if num_experts <= DIRECT_KEY_LIMIT {
            if plan.eid_to_grp.len() < num_experts {
                plan.eid_to_grp.resize(num_experts, NONE_IDX);
            }
            for a in assignments {
                let eid = a.expert as usize;
                let g = plan.eid_to_grp[eid];
                let gi = if g == NONE_IDX {
                    let idx = plan.groups.len();
                    plan.eid_to_grp[eid] = idx as u32;
                    plan.groups.push(ExpertGroup {
                        expert: a.expert,
                        slot: 0,
                        status: GroupStatus::Miss,
                        tok_offset: 0,
                        tok_count: 0,
                    });
                    plan.counts.push(0);
                    idx
                } else {
                    g as usize
                };
                plan.counts[gi] += 1;
            }
            let mut off = 0u32;
            for (gi, grp) in plan.groups.iter_mut().enumerate() {
                let c = plan.counts[gi];
                grp.tok_offset = off;
                grp.tok_count = c;
                plan.write_pos.push(off);
                off += c;
            }
            plan.tokens.resize(off as usize, 0);
            plan.weights.resize(off as usize, 0.0);
            for a in assignments {
                let gi = plan.eid_to_grp[a.expert as usize] as usize;
                let pos = plan.write_pos[gi] as usize;
                plan.tokens[pos] = a.token;
                plan.weights[pos] = a.weight;
                plan.write_pos[gi] += 1;
            }
            for grp in &plan.groups {
                plan.eid_to_grp[grp.expert as usize] = NONE_IDX;
            }
        } else {
            plan.order_scratch.clear();
            plan.order_scratch.extend(0..assignments.len());
            plan.order_scratch
                .sort_unstable_by_key(|&i| (assignments[i].expert, assignments[i].token));
            let mut i = 0usize;
            while i < plan.order_scratch.len() {
                let eid = assignments[plan.order_scratch[i]].expert;
                let start = plan.tokens.len() as u32;
                let mut count = 0u32;
                while i < plan.order_scratch.len()
                    && assignments[plan.order_scratch[i]].expert == eid
                {
                    let a = assignments[plan.order_scratch[i]];
                    plan.tokens.push(a.token);
                    plan.weights.push(a.weight);
                    count += 1;
                    i += 1;
                }
                plan.groups.push(ExpertGroup {
                    expert: eid,
                    slot: 0,
                    status: GroupStatus::Miss,
                    tok_offset: start,
                    tok_count: count,
                });
            }
        }
    }

    /// Read-only capacity pre-flight check against a CSR `plan` built by `build_grouped_csr`.
    fn check_grouped_csr_capacity(&self, layer: usize, plan: &GroupedPlan) -> Result<(), CacheError> {
        let mut n_ready = 0usize;
        let mut n_pending = 0usize;
        let mut n_miss = 0usize;
        for grp in &plan.groups {
            let key = ExpertKey::new(layer, grp.expert);
            match self.key_index.get(key) {
                Some(slot) => match self.slots[slot].state {
                    SlotState::Ready => n_ready += 1,
                    SlotState::Prefetching => n_pending += 1,
                    SlotState::Empty => n_miss += 1,
                },
                None => n_miss += 1,
            }
        }
        let other_inflight = self.inflight_prefetches.saturating_sub(n_pending);
        let available_evictable = self
            .capacity
            .saturating_sub(n_ready)
            .saturating_sub(n_pending)
            .saturating_sub(other_inflight);
        if n_miss > available_evictable {
            return Err(CacheError::InsufficientCapacity {
                needed_misses: n_miss,
                available_evictable,
                capacity: self.capacity,
                inflight_prefetches: self.inflight_prefetches,
            });
        }
        Ok(())
    }

    /// Commit a pre-checked CSR `plan` into the cache.
    fn commit_grouped_csr(&mut self, layer: usize, plan: &mut GroupedPlan) {
        self.last_evictions.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
        }
        let cur_epoch = self.epoch;

        // Pass 1: pin all hits and in-flight prefetches.
        for (gi, grp) in plan.groups.iter_mut().enumerate() {
            let key = ExpertKey::new(layer, grp.expert);
            if let Some(slot) = self.key_index.get(key) {
                let state = self.slots[slot].state;
                self.touch_hit(slot, key, cur_epoch);
                grp.slot = slot;
                match state {
                    SlotState::Ready => {
                        grp.status = GroupStatus::Hit;
                        plan.hit_groups.push(gi);
                    }
                    SlotState::Prefetching => {
                        grp.status = GroupStatus::PrefetchPending;
                        plan.pending_groups.push(gi);
                    }
                    SlotState::Empty => unreachable!("empty slot present in key_index"),
                }
            } else {
                plan.miss_groups.push(gi);
            }
        }

        // Pass 2: reserve disjoint victim slots for all unique misses.
        for &gi in &plan.miss_groups {
            let eid = plan.groups[gi].expert;
            let key = ExpertKey::new(layer, eid);
            let slot = self
                .allocate_demand_slot(key, cur_epoch)
                .expect("pre-flight capacity check guaranteed an evictable slot");
            plan.groups[gi].slot = slot;
            plan.groups[gi].status = GroupStatus::Miss;
        }
    }

    /// Group a batch of `B * top_k` `(token, expert, weight)` assignments by unique `expert`
    /// into CSR layout in `plan`, resolving hits / pending prefetches / misses with epoch pinning.
    ///
    /// Performs zero heap allocations once `plan` has been warmed up via `GroupedPlan::with_capacity`.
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

        trace('G', layer, assignments.iter().map(|a| a.expert));
        Self::build_grouped_csr(self.num_experts, assignments, plan);

        // Pre-flight capacity check so InsufficientCapacity never leaves partial mutations.
        if let Err(e) = self.check_grouped_csr_capacity(layer, plan) {
            plan.groups.clear();
            plan.tokens.clear();
            plan.weights.clear();
            return Err(e);
        }

        self.commit_grouped_csr(layer, plan);
        Ok(())
    }

    /// Reserve a low-priority slot in **Probation** for a speculative prefetch of `(layer, expert)`.
    ///
    /// Returns `None` if:
    /// - `(layer, expert)` is already resident or already being prefetched,
    /// - `(layer, expert)` is out of range, or
    /// - no `Free` slot and no unpinned `Ready` slot in `Probation` is available (never evicts
    ///   `Protected` hot entries, never evicts slots pinned to `current_epoch`, never evicts
    ///   another in-flight `Prefetching` slot).
    ///
    /// On `Some(slot)`, the slot enters `SlotState::Prefetching` and is protected from eviction
    /// until `prefetch_complete(slot)` or `prefetch_cancel(slot)` is called.
    pub fn prefetch_reserve(&mut self, layer: usize, expert: u32) -> Option<usize> {
        self.prefetch_reserve_with_eviction(layer, expert)
            .map(|(slot, _)| slot)
    }

    /// Variant of [`Self::prefetch_reserve`] that also reports the evicted `Ready` entry (if any)
    /// so callers with a T2 RAM tier can demote the displaced slot's bytes before overwriting it.
    pub fn prefetch_reserve_with_eviction(
        &mut self,
        layer: usize,
        expert: u32,
    ) -> Option<(usize, Option<EvictedSlot>)> {
        if layer >= self.num_layers || (expert as usize) >= self.num_experts || self.capacity == 0 {
            return None;
        }
        trace('P', layer, std::iter::once(expert));
        let key = ExpertKey::new(layer, expert);
        if self.key_index.get(key).is_some() {
            return None;
        }

        // Only allocate from Free or Probation; NEVER evict Protected hot entries or
        // prediction-protected slots.
        let slot = if self.free.len > 0 {
            self.pop_free()
        } else {
            // Skip slots pinned to the currently active epoch (so L+1 prefetch never
            // clobbers a slot that layer L is still reading!), skip in-flight prefetches,
            // and skip prediction-protected slots.
            self.find_victim_in_segment(Segment::Probation, self.epoch, false)?
        };

        let evicted = if self.slots[slot].state != SlotState::Empty {
            Some(self.evict_occupied_slot(slot))
        } else {
            None
        };

        let s = &mut self.slots[slot];
        s.key = key;
        s.state = SlotState::Prefetching;
        s.pin_epoch = 0;
        s.prefetched_unused = true;
        s.protected_for_layer = NONE_IDX;
        self.key_index.insert(key, slot);
        self.push_front(Segment::Probation, slot);
        let _ = self.set_pred_protected(slot, layer);
        self.inflight_prefetches += 1;
        self.stats.prefetch_issued += 1;
        Some((slot, evicted))
    }

    /// Mark a `SlotState::Prefetching` slot as `SlotState::Ready` after its async I/O completes
    /// (or after a caller fills it synchronously following a failed prefetch).
    ///
    /// Idempotent if the slot is already `Ready`.
    pub fn prefetch_complete(&mut self, slot: usize) {
        if slot >= self.capacity {
            return;
        }
        if self.slots[slot].state == SlotState::Prefetching {
            self.slots[slot].state = SlotState::Ready;
            self.inflight_prefetches = self.inflight_prefetches.saturating_sub(1);
        }
    }

    /// Cancel a `SlotState::Prefetching` reservation and return the slot to the `Free` list.
    ///
    /// # Safety / Protocol
    /// Caller MUST guarantee no background worker thread will write to `slot`'s buffer after
    /// calling this method (e.g., call `PrefetchPool::cancel_and_wait(slot)` first).
    pub fn prefetch_cancel(&mut self, slot: usize) {
        self.prefetch_cancel_inner(slot, false);
    }

    /// Cancel a `SlotState::Prefetching` reservation that was aborted **while still queued**
    /// (before any I/O started, via `PrefetchPool::cancel_slot`). Counts as `prefetch_cancelled`
    /// rather than `prefetch_wasted` because no flash bandwidth was consumed.
    pub fn prefetch_cancel_queued(&mut self, slot: usize) {
        self.prefetch_cancel_inner(slot, true);
    }

    fn prefetch_cancel_inner(&mut self, slot: usize, cancelled_before_io: bool) {
        if slot >= self.capacity {
            return;
        }
        if self.slots[slot].state != SlotState::Prefetching {
            return;
        }
        let key = self.slots[slot].key;
        self.key_index.remove(key);
        self.clear_pred_protected(slot);
        self.unlink(slot);
        let was_unused = self.slots[slot].prefetched_unused;
        let s = &mut self.slots[slot];
        s.state = SlotState::Empty;
        s.pin_epoch = 0;
        s.prefetched_unused = false;
        self.push_front(Segment::Free, slot);
        self.inflight_prefetches = self.inflight_prefetches.saturating_sub(1);
        if was_unused {
            if cancelled_before_io {
                self.stats.prefetch_cancelled += 1;
            } else {
                self.stats.prefetch_wasted += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Internal SLRU + frequency helpers
    // -----------------------------------------------------------------------

    fn touch_hit(&mut self, slot: usize, key: ExpertKey, cur_epoch: u64) {
        let f = self.freq.increment(key);
        self.slots[slot].pin_epoch = cur_epoch;
        // Consumption releases prediction protection immediately.
        self.clear_pred_protected(slot);
        if self.slots[slot].prefetched_unused {
            self.slots[slot].prefetched_unused = false;
            self.stats.prefetch_hits += 1;
        }
        self.stats.hits += 1;

        match self.slots[slot].segment {
            Segment::Protected => {
                self.move_to_front(Segment::Protected, slot);
            }
            Segment::Probation => {
                if self.prot_cap == 0 {
                    self.move_to_front(Segment::Probation, slot);
                    return;
                }
                if self.protected.len < self.prot_cap {
                    self.unlink(slot);
                    self.push_front(Segment::Protected, slot);
                    self.stats.promotions += 1;
                } else {
                    // Duel against Protected's LRU tail by decayed frequency.
                    let ptail = self.protected.tail as usize;
                    let ptail_freq = self.freq.estimate(self.slots[ptail].key);
                    if f >= ptail_freq {
                        // Promote `slot` into Protected, demote `ptail` to Probation MRU.
                        self.unlink(ptail);
                        self.push_front(Segment::Probation, ptail);
                        self.unlink(slot);
                        self.push_front(Segment::Protected, slot);
                        self.stats.promotions += 1;
                    } else {
                        // `ptail` is strictly hotter: rejuvenate it to Protected MRU so colder
                        // Protected entries can surface to the tail, and keep `slot` at Probation MRU.
                        self.move_to_front(Segment::Protected, ptail);
                        self.move_to_front(Segment::Probation, slot);
                    }
                }
            }
            Segment::Free => unreachable!("hit slot cannot be in Free segment"),
        }
    }

    fn allocate_demand_slot(&mut self, key: ExpertKey, cur_epoch: u64) -> Option<usize> {
        let f = self.freq.increment(key);
        self.stats.misses += 1;

        // Two-pass victim selection: protect prediction-protected experts from eviction while
        // any non-protected unpinned slot exists; fall back cleanly to prediction-protected slots
        // only if no other evictable slot exists (preventing deadlock / slot exhaustion).
        let slot = if self.free.len > 0 {
            self.pop_free()
        } else if let Some(v) = self.find_victim_in_segment(Segment::Probation, cur_epoch, false) {
            v
        } else if let Some(v) = self.find_victim_in_segment(Segment::Protected, cur_epoch, false) {
            v
        } else if let Some(v) = self.find_victim_in_segment(Segment::Probation, cur_epoch, true) {
            v
        } else {
            self.find_victim_in_segment(Segment::Protected, cur_epoch, true)?
        };

        if self.slots[slot].state != SlotState::Empty {
            let ev = self.evict_occupied_slot(slot);
            self.last_evictions.push(ev);
        }

        let s = &mut self.slots[slot];
        s.key = key;
        s.state = SlotState::Ready;
        s.pin_epoch = cur_epoch;
        s.prefetched_unused = false;
        self.key_index.insert(key, slot);

        // Placement: cold entries enter Probation; previously-hot entries with remembered high
        // frequency can re-enter Protected directly if they beat Protected's LRU tail.
        if self.prot_cap > 0 {
            if self.protected.len < self.prot_cap && f >= 2 {
                self.push_front(Segment::Protected, slot);
                self.stats.promotions += 1;
                return Some(slot);
            } else if self.protected.len >= self.prot_cap && self.protected.tail != NONE_IDX {
                let ptail = self.protected.tail as usize;
                let ptail_freq = self.freq.estimate(self.slots[ptail].key);
                if f > ptail_freq {
                    self.unlink(ptail);
                    self.push_front(Segment::Probation, ptail);
                    self.push_front(Segment::Protected, slot);
                    self.stats.promotions += 1;
                    return Some(slot);
                }
            }
        }

        self.push_front(Segment::Probation, slot);
        Some(slot)
    }

    fn evict_occupied_slot(&mut self, slot: usize) -> EvictedSlot {
        let old_key = self.slots[slot].key;
        let old_freq = self.freq.estimate(old_key);
        self.key_index.remove(old_key);
        self.clear_pred_protected(slot);
        if self.slots[slot].prefetched_unused {
            self.stats.prefetch_wasted += 1;
            self.slots[slot].prefetched_unused = false;
        }
        self.stats.evictions += 1;
        self.unlink(slot);
        self.slots[slot].state = SlotState::Empty;
        EvictedSlot {
            slot,
            key: old_key,
            freq: old_freq,
        }
    }

    /// Scan from LRU tail of `seg` for an unpinned `Ready` slot, comparing up to
    /// `VICTIM_SCAN_WINDOW` eligible candidates and returning the lowest-frequency one.
    /// When `allow_pred_protected` is `false`, slots currently protected for an upcoming
    /// predicted layer are skipped.
    fn find_victim_in_segment(
        &self,
        seg: Segment,
        cur_epoch: u64,
        allow_pred_protected: bool,
    ) -> Option<usize> {
        let list = match seg {
            Segment::Probation => &self.probation,
            Segment::Protected => &self.protected,
            Segment::Free => return None,
        };
        let mut cur = list.tail;
        let mut best_slot: Option<usize> = None;
        let mut best_freq = u8::MAX;
        let mut eligible_seen = 0usize;

        while cur != NONE_IDX {
            let idx = cur as usize;
            let node = &self.slots[idx];
            let pred_ok = allow_pred_protected || node.protected_for_layer == NONE_IDX;
            if node.state == SlotState::Ready && node.pin_epoch != cur_epoch && pred_ok {
                let f = self.freq.estimate(node.key);
                if best_slot.is_none() || f < best_freq {
                    best_slot = Some(idx);
                    best_freq = f;
                    if f == 0 {
                        // Can't beat 0 frequency; take LRU-most zero-freq entry immediately.
                        break;
                    }
                }
                eligible_seen += 1;
                if eligible_seen >= VICTIM_SCAN_WINDOW {
                    break;
                }
            }
            cur = node.prev;
        }
        best_slot
    }

    #[inline]
    fn pop_free(&mut self) -> usize {
        let idx = self.free.head as usize;
        self.unlink(idx);
        idx
    }

    #[inline]
    fn list_mut(&mut self, seg: Segment) -> &mut SegmentList {
        match seg {
            Segment::Free => &mut self.free,
            Segment::Probation => &mut self.probation,
            Segment::Protected => &mut self.protected,
        }
    }

    #[inline]
    fn unlink(&mut self, idx: usize) {
        let seg = self.slots[idx].segment;
        let prev = self.slots[idx].prev;
        let next = self.slots[idx].next;
        if prev != NONE_IDX {
            self.slots[prev as usize].next = next;
        } else {
            self.list_mut(seg).head = next;
        }
        if next != NONE_IDX {
            self.slots[next as usize].prev = prev;
        } else {
            self.list_mut(seg).tail = prev;
        }
        self.list_mut(seg).len -= 1;
        self.slots[idx].prev = NONE_IDX;
        self.slots[idx].next = NONE_IDX;
    }

    #[inline]
    fn push_front(&mut self, seg: Segment, idx: usize) {
        let old_head = self.list_mut(seg).head;
        let idx_u32 = idx as u32;
        self.slots[idx].segment = seg;
        self.slots[idx].prev = NONE_IDX;
        self.slots[idx].next = old_head;
        if old_head != NONE_IDX {
            self.slots[old_head as usize].prev = idx_u32;
        } else {
            self.list_mut(seg).tail = idx_u32;
        }
        self.list_mut(seg).head = idx_u32;
        self.list_mut(seg).len += 1;
    }

    #[inline]
    fn move_to_front(&mut self, seg: Segment, idx: usize) {
        if self.list_mut(seg).head == idx as u32 {
            return;
        }
        self.unlink(idx);
        self.push_front(seg, idx);
    }
}

// ---------------------------------------------------------------------------
// Two-size-class expert cache facade (TwoPoolExpertCache & ExpertCachePolicy)
// ---------------------------------------------------------------------------

/// Two-size-class expert layout summary derived purely from a model file's expert table.
///
/// Class `0` is the smaller aligned slot stride (e.g. `Q2_G64`); class `1` is the larger aligned
/// slot stride (e.g. `Q3_G32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwoPoolClassInfo {
    /// Aligned slot stride in bytes for class 0 (smaller) and class 1 (larger).
    pub slot_strides: [usize; 2],
    /// Total number of experts in the model belonging to each class.
    pub total_experts: [usize; 2],
    /// Maximum number of experts of each class in any single layer.
    pub max_layer_experts: [usize; 2],
}

/// Resolved per-class slot capacities, floors, and byte budgets for a two-pool expert cache.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPoolBudgetPlan {
    pub total_budget_bytes: usize,
    pub slot_strides: [usize; 2],
    pub target_slots: [usize; 2],
    pub floor_slots: [usize; 2],
    pub pool_bytes: [usize; 2],
    pub slots_per_slab: [usize; 2],
    /// Effective percentage (`0.0..=100.0`) of `total_budget_bytes` assigned to class 1 (large).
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

/// Read optional `AEGON_MOE_Q3_POOL_PCT` override (`0.0..=100.0`).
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

/// Default byte share (`0.0..=100.0`) for class 1 (larger / higher-precision experts) computed
/// purely from the file's per-class expert counts and slot strides.
///
/// Starting from byte-proportional share `b_c = N_c * S_c`, weighting the larger class by
/// `sqrt(S_1 / S_0)` reflects two file-intrinsic properties: (1) each class-1 miss costs
/// `S_1 / S_0` times more flash bandwidth than a class-0 miss, and (2) mixed-precision MoE
/// packers assign higher precision to the higher-impact / higher-frequency experts.
///
/// Formula: `w0 = N0 * S0`, `w1 = N1 * S1 * sqrt(S1 / S0)`, `pct_large = 100 * w1 / (w0 + w1)`.
/// Converges smoothly to count-proportional as `S1 -> S0`, and to 0%/100% as `N1 -> 0`/`N0 -> 0`.
/// Override anytime via `AEGON_MOE_Q3_POOL_PCT`.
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

/// Partition `total_budget_bytes` between class 0 (small) and class 1 (large) respecting:
/// - `target_slots[0] * stride[0] + target_slots[1] * stride[1] <= total_budget_bytes`
/// - per-class floors (guaranteeing single-token `top_k`, and speculative `verify_batch` + 16
///   headroom whenever total budget permits)
/// - per-class caps at `info.total_experts[c]` (redistributing any excess bytes to the other pool).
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

    // If small pool hit its model-wide expert cap, donate leftover bytes back to large pool.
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

/// Two-size-class MoE expert cache facade over two disjoint [`ExpertCache`] instances.
///
/// Pool 0 (small stride) owns global slot indices `0..cap0`; Pool 1 (large stride) owns
/// global slot indices `cap0..cap0+cap1`. Every `(layer, expert)` has a fixed class in `{0, 1}`
/// so eviction, admission, promotion, and prefetch stay strictly isolated within its class.
pub struct TwoPoolExpertCache {
    num_layers: usize,
    num_experts: usize,
    pools: [ExpertCache; 2],
    /// Flat `[num_layers * num_experts]` map of `(layer, expert) -> class (0 or 1)`.
    key_classes: Vec<u8>,
    last_evictions: Vec<EvictedSlot>,
    assign_scratch: [Vec<ExpertAssignment>; 2],
    sub_plans: [GroupedPlan; 2],
}

impl TwoPoolExpertCache {
    /// Construct a two-pool cache with disjoint key classes (`key_classes.len() == num_layers * num_experts`,
    /// each entry `0` or `1`) and per-class capacities `[cap0, cap1]`.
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

    /// Resize both pools independently, preserving surviving `Ready` residents in each pool's
    /// kept local slots `0..new_caps[c]`. All in-flight prefetches must be drained first.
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

        // Stack fast path for normal top_k <= 16 (zero heap alloc); Vec fallback otherwise.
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

        // Phase 1: build per-class CSR and check capacity on BOTH pools before mutating either.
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

        // Phase 2: commit both pools and merge their disjoint CSR plans into `plan`.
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

/// Unified single-pool or two-pool expert cache policy.
///
/// Uniform files stay on [`Self::Single`] (exact unchanged [`ExpertCache`] fast path);
/// files with two distinct expert slot strides use [`Self::TwoPool`].
pub enum ExpertCachePolicy {
    Single(ExpertCache),
    TwoPool(TwoPoolExpertCache),
}

impl ExpertCachePolicy {
    #[inline]
    pub fn capacity(&self) -> usize {
        match self {
            Self::Single(c) => c.capacity(),
            Self::TwoPool(tp) => tp.capacity(),
        }
    }

    #[inline]
    pub fn class_capacities(&self) -> Option<[usize; 2]> {
        match self {
            Self::Single(_) => None,
            Self::TwoPool(tp) => Some(tp.class_capacities()),
        }
    }

    #[inline]
    pub fn is_two_pool(&self) -> bool {
        matches!(self, Self::TwoPool(_))
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        match self {
            Self::Single(c) => c.stats(),
            Self::TwoPool(tp) => tp.stats(),
        }
    }

    #[inline]
    pub fn class_stats(&self) -> Option<[CacheStats; 2]> {
        match self {
            Self::Single(_) => None,
            Self::TwoPool(tp) => Some(tp.class_stats()),
        }
    }

    #[inline]
    pub fn reset_stats(&mut self) {
        match self {
            Self::Single(c) => c.reset_stats(),
            Self::TwoPool(tp) => tp.reset_stats(),
        }
    }

    #[inline]
    pub fn last_evictions(&self) -> &[EvictedSlot] {
        match self {
            Self::Single(c) => c.last_evictions(),
            Self::TwoPool(tp) => tp.last_evictions(),
        }
    }

    #[inline]
    pub fn pred_protected_count(&self) -> usize {
        match self {
            Self::Single(c) => c.pred_protected_count(),
            Self::TwoPool(tp) => tp.pred_protected_count(),
        }
    }

    #[inline]
    pub fn inflight_prefetches(&self) -> usize {
        match self {
            Self::Single(c) => c.inflight_prefetches(),
            Self::TwoPool(tp) => tp.inflight_prefetches(),
        }
    }

    #[inline]
    pub fn slot_key(&self, slot: usize) -> Option<ExpertKey> {
        match self {
            Self::Single(c) => c.slot_key(slot),
            Self::TwoPool(tp) => tp.slot_key(slot),
        }
    }

    #[inline]
    pub fn freq_estimate(&self, key: ExpertKey) -> u8 {
        match self {
            Self::Single(c) => c.freq_estimate(key),
            Self::TwoPool(tp) => tp.freq_estimate(key),
        }
    }

    #[inline]
    pub fn slot_class(&self, global_slot: usize) -> usize {
        match self {
            Self::Single(_) => 0,
            Self::TwoPool(tp) => tp.slot_class(global_slot),
        }
    }

    #[inline]
    pub fn class_of(&self, layer: usize, expert: u32) -> usize {
        match self {
            Self::Single(_) => 0,
            Self::TwoPool(tp) => tp.class_of(layer, expert),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::Single(c) => c.clear(),
            Self::TwoPool(tp) => tp.clear(),
        }
    }

    #[inline]
    pub fn peek(&self, layer: usize, expert: u32) -> Option<(usize, SlotState)> {
        match self {
            Self::Single(c) => c.peek(layer, expert),
            Self::TwoPool(tp) => tp.peek(layer, expert),
        }
    }

    #[inline]
    pub fn protect_predicted(&mut self, layer: usize, expert: u32) -> bool {
        match self {
            Self::Single(c) => c.protect_predicted(layer, expert),
            Self::TwoPool(tp) => tp.protect_predicted(layer, expert),
        }
    }

    #[inline]
    pub fn retire_predicted_for_layer(&mut self, layer: usize) -> usize {
        match self {
            Self::Single(c) => c.retire_predicted_for_layer(layer),
            Self::TwoPool(tp) => tp.retire_predicted_for_layer(layer),
        }
    }

    #[inline]
    pub fn retire_all_predicted(&mut self) -> usize {
        match self {
            Self::Single(c) => c.retire_all_predicted(),
            Self::TwoPool(tp) => tp.retire_all_predicted(),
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
        }
    }

    #[inline]
    pub fn prefetch_complete(&mut self, slot: usize) {
        match self {
            Self::Single(c) => c.prefetch_complete(slot),
            Self::TwoPool(tp) => tp.prefetch_complete(slot),
        }
    }

    #[inline]
    pub fn prefetch_cancel(&mut self, slot: usize) {
        match self {
            Self::Single(c) => c.prefetch_cancel(slot),
            Self::TwoPool(tp) => tp.prefetch_cancel(slot),
        }
    }

    #[inline]
    pub fn prefetch_cancel_queued(&mut self, slot: usize) {
        match self {
            Self::Single(c) => c.prefetch_cancel_queued(slot),
            Self::TwoPool(tp) => tp.prefetch_cancel_queued(slot),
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
        }
    }

    #[inline]
    pub fn resize_capacity(&mut self, new_capacity: usize) -> usize {
        match self {
            Self::Single(c) => c.resize_capacity(new_capacity),
            Self::TwoPool(_) => {
                panic!("call resize_two_pool_capacities on TwoPool ExpertCachePolicy")
            }
        }
    }

    #[inline]
    pub fn resize_two_pool_capacities(&mut self, new_caps: [usize; 2]) -> [usize; 2] {
        match self {
            Self::Single(_) => panic!("call resize_capacity on Single ExpertCachePolicy"),
            Self::TwoPool(tp) => tp.resize_capacities(new_caps),
        }
    }
}

// ---------------------------------------------------------------------------
// Memory budget & slab-count sizing helpers
// ---------------------------------------------------------------------------

/// Reserved OS / Android `lmkd` / kernel atomic-allocation headroom subtracted from
/// `MemAvailable_at_load` when computing the hard pinned-memory ceiling (2.5 GiB).
pub const PINNED_HEADROOM_RESERVE_BYTES: u64 = 2560 * 1024 * 1024;

/// Hard device pinned-memory cap for <= 8 GB RAM class devices (2.75 GiB).
pub const DEVICE_CAP_8GB_BYTES: u64 = 2816 * 1024 * 1024;

/// Hard device pinned-memory cap for 12 GB RAM class devices (4.25 GiB).
///
/// Midpoint of the 4.0–4.5 GiB safety band for 12 GB Android phones (e.g. S24 Ultra,
/// `MemTotal` ~11.4 GiB): counts trunk + KV + expert slab together so total pinned
/// KGSL / `rpcmem` never starves the kernel or `lmkd`, while leaving room for T2 RAM.
pub const DEVICE_CAP_12GB_BYTES: u64 = 4352 * 1024 * 1024;

/// Hard device pinned-memory cap for 16 GB RAM class devices (7.0 GiB).
pub const DEVICE_CAP_16GB_BYTES: u64 = 7 * 1024 * 1024 * 1024;

/// Minimum usable expert-cache slot count required to run MoE inference without thrashing.
pub const MIN_EXPERT_CACHE_SLOTS: usize = 64;

/// Default minimum live `MemAvailable` headroom checked between generation turns (1.5 GiB).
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

/// Slab allocation plan returned by `plan_slabs` / `plan_slabs_for_budget`.
///
/// Backends loop `0..plan.max_slabs`, allocating `plan.slab_bytes` per slab (plus an optional
/// final `plan.remainder_bytes` slab when `plan.remainder_slots > 0`) and breaking gracefully
/// on the first allocation failure; if fewer than 16 slots succeeded, they fall back to a
/// single `plan.fallback_bytes` slab (`plan.fallback_slots` slots).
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
    /// Total bytes across all full slabs plus the optional remainder slab.
    #[inline]
    pub const fn total_planned_bytes(&self) -> usize {
        self.max_slabs
            .saturating_mul(self.slab_bytes)
            .saturating_add(self.remainder_bytes)
    }

    /// Total slots across all full slabs plus the optional remainder slab.
    #[inline]
    pub const fn total_planned_slots(&self) -> usize {
        self.max_slabs
            .saturating_mul(self.slots_per_slab)
            .saturating_add(self.remainder_slots)
    }
}

/// Error returned when a model's mandatory pinned allocations (`trunk + KV`) or the minimum
/// usable expert cache cannot fit within the hard pinned-memory ceiling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinnedBudgetError {
    /// Mandatory pinned memory (`trunk_pinned + kv_pinned`) alone exceeds the safe ceiling.
    MandatoryExceedsCeiling {
        trunk_pinned: u64,
        kv_pinned: u64,
        ceiling: u64,
        mem_total: Option<u64>,
        mem_available: Option<u64>,
        t2_min: u64,
    },
    /// Mandatory pinned memory fits, but `ceiling - trunk - kv` is below the minimum usable
    /// expert cache (`min_slots * slot_bytes`).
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

/// Inputs for pure, side-effect-free pinned-memory budget resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedBudgetInput {
    pub slot_bytes: usize,
    pub max_slab_bytes: usize,
    pub trunk_pinned_bytes: u64,
    pub kv_pinned_bytes: u64,
    pub t2_min_bytes: u64,
    /// Minimum usable cache slots (typically [`MIN_EXPERT_CACHE_SLOTS`] = 64).
    pub min_slots: usize,
    /// Optional `AEGON_PINNED_CEILING_MB` override (MiB).
    pub pinned_ceiling_env_mb: Option<u64>,
    /// Optional `AEGON_MOE_CACHE_MB` override (MiB).
    pub moe_cache_env_mb: Option<usize>,
    /// Optional `AEGON_EXPERT_CACHE_MB` legacy alias override (MiB).
    pub legacy_cache_env_mb: Option<usize>,
    /// `(MemTotal, MemAvailable_at_load)` from `/proc/meminfo`, or `None` if unavailable.
    pub sys_mem: Option<(u64, u64)>,
    /// When `true` (always on Android), explicit `AEGON_MOE_CACHE_MB` / `AEGON_EXPERT_CACHE_MB`
    /// requests are clamped so `trunk + KV + slab <= ceiling`. When `false` (desktop hosts
    /// without `AEGON_PINNED_CEILING_MB`), explicit cache overrides are honored directly.
    pub clamp_explicit_to_ceiling: bool,
}

/// Result of resolving the MoE expert-slab budget under a hard total-pinned ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedBudgetPlan {
    /// Effective hard ceiling for `trunk_pinned + kv_pinned + slab_budget`.
    pub ceiling_bytes: u64,
    /// Mandatory trunk pinned bytes accounted for.
    pub trunk_pinned_bytes: u64,
    /// Mandatory KV / recurrent-state pinned bytes accounted for.
    pub kv_pinned_bytes: u64,
    /// T2 minimum reservation subtracted from `MemAvailable`.
    pub t2_min_bytes: u64,
    /// Approved expert-slab budget in bytes.
    pub slab_budget_bytes: usize,
    /// Original explicit request in bytes if it was clamped down to fit within the ceiling.
    pub clamped_from_explicit_bytes: Option<u64>,
    /// Concrete slab allocation geometry strictly bounded by `slab_budget_bytes`.
    pub slab_plan: SlabPlan,
}

impl PinnedBudgetPlan {
    /// Maximum total pinned bytes (trunk + KV + planned expert slabs) that can be allocated.
    #[inline]
    pub const fn total_planned_pinned_bytes(&self) -> u64 {
        self.trunk_pinned_bytes
            .saturating_add(self.kv_pinned_bytes)
            .saturating_add(self.slab_plan.total_planned_bytes() as u64)
    }
}

/// Status returned by [`recheck_pinned_headroom`] / [`recheck_pinned_headroom_with`] at turn
/// boundaries (used by Stage 3 to shrink reclaimable T2; never frees T1 slabs per token).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadroomStatus {
    /// Live `MemAvailable` is above `margin_bytes` and `pinned_bytes <= effective_cap`.
    Safe {
        mem_total: u64,
        mem_available: u64,
        pinned_bytes: u64,
        margin_bytes: u64,
    },
    /// Live `MemAvailable` dropped below `margin_bytes` or `pinned_bytes` exceeds the cap.
    Low {
        mem_total: u64,
        mem_available: u64,
        pinned_bytes: u64,
        margin_bytes: u64,
        /// Bytes of headroom deficit (how much reclaimable memory should be freed to recover).
        deficit_bytes: u64,
    },
    /// `/proc/meminfo` is unavailable on this platform.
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

/// Parse Linux `/proc/meminfo` text into `(mem_total_bytes, mem_available_bytes)`.
///
/// Falls back to `MemFree + Buffers + Cached` when `MemAvailable` is absent.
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

/// Read `(mem_total_bytes, mem_available_bytes)` from `/proc/meminfo` on Linux/Android.
pub fn read_system_memory() -> Option<(u64, u64)> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo(&contents)
}

/// Read `(mem_total_bytes, mem_available_bytes)` honoring any active
/// [`crate::mem_guard::ScopedMemAvailableOverride`]. When no override is active, behaves
/// identically to [`read_system_memory`].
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

/// Device-class hard ceiling for total pinned memory (trunk + KV + expert slab) from `MemTotal`.
///
/// Thresholds account for real Linux/Android `/proc/meminfo` `MemTotal` carveouts (~92–96% of
/// nominal DRAM):
/// - `<= 9 GiB` (<= 8 GB class, e.g. 7.5 GiB): `min(2.75 GiB, MemTotal * 40%)`
/// - `(9, 13] GiB` (12 GB class, e.g. 11.4 GiB S24 Ultra): **`4.25 GiB`** (`4352 MiB`)
/// - `(13, 19] GiB` (16 GB class, e.g. 15.2 GiB): **`7.00 GiB`** (`7168 MiB`)
/// - `> 19 GiB` (>= 24 GB phones & desktop hosts): `min(MemTotal * 45%, AUTO_CACHE_MAX_BYTES (12 GiB))`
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

/// Compute the hard ceiling for total pinned memory (trunk + KV + expert slab combined).
///
/// # Formula
/// `ceiling = min(device_pinned_cap_bytes(mem_total), mem_available_at_load.saturating_sub(2.5 GiB + t2_min))`
pub fn pinned_ceiling_bytes(mem_total: u64, mem_available_at_load: u64, t2_min: u64) -> u64 {
    let device_cap = device_pinned_cap_bytes(mem_total);
    let reserve = PINNED_HEADROOM_RESERVE_BYTES.saturating_add(t2_min);
    let avail_cap = mem_available_at_load.saturating_sub(reserve);
    device_cap.min(avail_cap)
}

/// Reconstruct safe `(MemTotal, MemAvailable_before_model)` at session creation time given the
/// `/proc/meminfo` snapshot taken before `Model::load` allocated `model_already_pinned` bytes
/// and a fresh live reading.
///
/// - Prevents double-counting `model_already_pinned` on Android/UMA where `MemAvailable` already
///   dropped when trunk slabs were allocated.
/// - Prevents over-counting on discrete GPUs where VRAM does not reduce host `MemAvailable`.
/// - Still honors fresh RAM pressure from other apps between `Model::load` and `Session::new`.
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

/// Pure check that mandatory `trunk_pinned_bytes + kv_pinned_bytes` fits within the safe ceiling.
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

/// Live check that mandatory `trunk_pinned_bytes + kv_pinned_bytes` fits within the ceiling,
/// using a caller-supplied `/proc/meminfo` snapshot (or `read_system_memory()`) and
/// `AEGON_PINNED_CEILING_MB`.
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

/// Pure pinned-memory budget planner counting trunk + KV + expert slab together under a hard ceiling.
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

/// Live pinned-memory budget planner using an explicit `/proc/meminfo` snapshot (e.g. from
/// [`effective_mem_at_load`]) and environment overrides (`AEGON_PINNED_CEILING_MB`,
/// `AEGON_MOE_CACHE_MB`, `AEGON_EXPERT_CACHE_MB`).
///
/// On Android (or whenever `AEGON_PINNED_CEILING_MB` is set), explicit cache overrides above
/// `ceiling - trunk - kv` are clamped to fit and emit a warning on `stderr`.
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

/// Live pinned-memory budget planner reading `/proc/meminfo` directly.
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

/// Pure testable core of [`recheck_pinned_headroom`].
///
/// Because `pinned_bytes` is already allocated when this runs between turns, `mem_available`
/// from `/proc/meminfo` already reflects our pinned footprint. Headroom is safe iff:
/// 1. `mem_available >= margin_bytes` (default [`TURN_HEADROOM_MIN_BYTES`] = 1.5 GiB), and
/// 2. `pinned_bytes <= effective_cap` (`AEGON_PINNED_CEILING_MB` or [`device_pinned_cap_bytes`]).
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

/// Re-read `/proc/meminfo` between generation turns to check whether total pinned memory still
/// leaves sufficient live headroom for OS / `lmkd` / reclaimable T2.
pub fn recheck_pinned_headroom(pinned_bytes: u64, margin_bytes: u64) -> HeadroomStatus {
    recheck_pinned_headroom_with(
        pinned_bytes,
        margin_bytes,
        read_env_u64("AEGON_PINNED_CEILING_MB"),
        read_system_memory(),
    )
}

/// Compute the automatic expert-cache byte ceiling from `(mem_total_bytes, mem_available_bytes)`.
///
/// Delegates to [`pinned_ceiling_bytes`] (with `t2_min = 0`) so legacy callers that do not
/// pass trunk + KV bytes still respect the hard device ceiling (`<= 2.75 GiB` on 8 GB phones,
/// `4.25 GiB` on 12 GB phones, `7.0 GiB` on 16 GB phones, `12.0 GiB` max on desktop hosts)
/// and `MemAvailable - 2.5 GiB` safety reserve. Prefer [`plan_slabs_pinned`] for new code.
pub fn auto_budget_bytes_for_mem(
    mem_total_bytes: u64,
    mem_available_bytes: u64,
    _slot_bytes: usize,
) -> usize {
    pinned_ceiling_bytes(mem_total_bytes, mem_available_bytes, 0).min(usize::MAX as u64) as usize
}

/// Resolve the expert cache byte budget from environment or system RAM.
///
/// Resolution order:
/// 1. `AEGON_MOE_CACHE_MB` (preferred; integer MiB)
/// 2. `AEGON_EXPERT_CACHE_MB` (legacy alias; integer MiB)
/// 3. Auto-sizing from `/proc/meminfo` via [`auto_budget_bytes_for_mem`]
/// 4. Fallback [`FALLBACK_CACHE_BYTES`] (1.5 GiB) if `/proc/meminfo` is unavailable
pub fn cache_budget_bytes(slot_bytes: usize) -> usize {
    cache_budget_bytes_with(
        slot_bytes,
        read_env_mb("AEGON_MOE_CACHE_MB"),
        read_env_mb("AEGON_EXPERT_CACHE_MB"),
        read_system_memory(),
    )
}

/// Pure testable core of [`cache_budget_bytes`].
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

/// Compute slab geometry for an explicit `budget_bytes`, `slot_bytes` (aligned stride per slot),
/// and backend-specific `max_slab_bytes` (e.g., 112 MiB on Vulkan/Adreno, 256 MiB on Hexagon).
///
/// Guarantees `total_planned_bytes() <= budget_bytes` and `fallback_bytes <= budget_bytes`
/// whenever `budget_bytes >= slot_bytes`.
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

/// Convenience helper combining [`cache_budget_bytes`] and [`plan_slabs_for_budget`].
pub fn plan_slabs(slot_bytes: usize, max_slab_bytes: usize) -> SlabPlan {
    let budget = cache_budget_bytes(slot_bytes);
    plan_slabs_for_budget(budget, slot_bytes, max_slab_bytes)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Deterministic xorshift64* PRNG for reproducible Zipf traces.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
        }
    }

    /// Tiny CLOCK baseline matching the legacy Vulkan/Hexagon caches for head-to-head comparison.
    struct ClockBaseline {
        keys: Vec<u64>,
        used: Vec<bool>,
        pin_epoch: Vec<u64>,
        map: HashMap<u64, usize>,
        hand: usize,
        epoch: u64,
        hits: u64,
        misses: u64,
    }

    impl ClockBaseline {
        fn new(cap: usize) -> Self {
            Self {
                keys: vec![u64::MAX; cap],
                used: vec![false; cap],
                pin_epoch: vec![0; cap],
                map: HashMap::with_capacity(cap * 2),
                hand: 0,
                epoch: 1,
                hits: 0,
                misses: 0,
            }
        }

        fn access_layer(&mut self, layer: usize, experts: &[u32]) {
            self.epoch = self.epoch.wrapping_add(1);
            let cur = self.epoch;
            let mut missed = [false; 16];
            for (i, &eid) in experts.iter().enumerate() {
                let k = ExpertKey::new(layer, eid).to_u64();
                if let Some(&s) = self.map.get(&k) {
                    self.used[s] = true;
                    self.pin_epoch[s] = cur;
                    self.hits += 1;
                } else {
                    missed[i] = true;
                    self.misses += 1;
                }
            }
            let n = self.keys.len();
            for (i, &eid) in experts.iter().enumerate() {
                if !missed[i] {
                    continue;
                }
                let k = ExpertKey::new(layer, eid).to_u64();
                let s = loop {
                    let idx = self.hand;
                    self.hand += 1;
                    if self.hand >= n {
                        self.hand = 0;
                    }
                    if self.pin_epoch[idx] == cur {
                        continue;
                    }
                    if self.used[idx] {
                        self.used[idx] = false;
                        continue;
                    }
                    break idx;
                };
                if self.keys[s] != u64::MAX {
                    self.map.remove(&self.keys[s]);
                }
                self.keys[s] = k;
                self.used[s] = true;
                self.pin_epoch[s] = cur;
                self.map.insert(k, s);
            }
        }

        fn hit_rate(&self) -> f64 {
            self.hits as f64 / (self.hits + self.misses) as f64
        }
    }

    /// Build Zipf CDF over `n` items with skew `s`.
    fn zipf_cdf(n: usize, s: f64) -> Vec<f64> {
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for r in 1..=n {
            acc += 1.0 / (r as f64).powf(s);
            cdf.push(acc);
        }
        for v in &mut cdf {
            *v /= acc;
        }
        cdf
    }

    fn sample_zipf(rng: &mut Rng, cdf: &[f64]) -> usize {
        let u = rng.next_f64();
        cdf.partition_point(|&c| c < u).min(cdf.len() - 1)
    }

    #[test]
    fn zipf_trace_beats_clock_baseline_across_capacities() {
        let num_layers = 40usize;
        let num_experts = 256usize;
        let top_k = 8usize;
        let total_experts = num_layers * num_experts; // 10,240
        let num_tokens = 250usize; // 250 * 40 * 8 = 80,000 expert accesses

        // Per-layer random permutation of Zipf ranks so hot experts are spread realistically.
        let mut rng = Rng::new(0xAE60_0420_CAFE_BABE);
        let mut perms: Vec<Vec<u32>> = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let mut p: Vec<u32> = (0..num_experts as u32).collect();
            for i in (1..num_experts).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                p.swap(i, j);
            }
            perms.push(p);
        }

        for &skew in &[0.8f64, 1.0, 1.2] {
            let cdf = zipf_cdf(num_experts, skew);
            let mut trace_rng = Rng::new(0x1234_5678_9ABC_DEF0 ^ (skew.to_bits()));

            // Pre-generate deterministic trace: Vec<(layer, [u32; 8])>
            let mut trace: Vec<(usize, [u32; 8])> = Vec::with_capacity(num_tokens * num_layers);
            for _tok in 0..num_tokens {
                for layer in 0..num_layers {
                    let mut chosen = [0u32; 8];
                    let mut k = 0usize;
                    while k < top_k {
                        let rank = sample_zipf(&mut trace_rng, &cdf);
                        let eid = perms[layer][rank];
                        if !chosen[..k].contains(&eid) {
                            chosen[k] = eid;
                            k += 1;
                        }
                    }
                    trace.push((layer, chosen));
                }
            }

            for &pct in &[10usize, 20, 30] {
                let cap = total_experts * pct / 100;
                let mut cache = ExpertCache::new(ExpertCacheConfig::new(
                    num_layers,
                    num_experts,
                    top_k,
                    cap,
                ));
                let mut clock = ClockBaseline::new(cap);
                let mut out = [SlotDecision::Hit(0); 8];

                for &(layer, ref exps) in &trace {
                    cache.plan_single(layer, exps, &mut out).unwrap();
                    clock.access_layer(layer, exps);
                }

                let new_hr = cache.stats().hit_rate();
                let clk_hr = clock.hit_rate();
                println!(
                    "Zipf s={skew:.1} cap={pct}% ({cap} slots): TinyLFU-SLRU={:.2}% vs CLOCK={:.2}% (delta={:+.2} pp)",
                    new_hr * 100.0,
                    clk_hr * 100.0,
                    (new_hr - clk_hr) * 100.0
                );
                assert!(
                    new_hr > clk_hr,
                    "expected TinyLFU-SLRU ({:.4}) > CLOCK ({:.4}) at s={skew}, cap={pct}%",
                    new_hr,
                    clk_hr
                );
            }
        }
    }

    #[test]
    fn scan_resistance_protects_hot_set_against_one_off_burst() {
        let num_layers = 4;
        let num_experts = 512;
        let top_k = 8;
        let cap = 128; // ~16 probation, ~112 protected
        let mut cache = ExpertCache::new(ExpertCacheConfig::new(
            num_layers,
            num_experts,
            top_k,
            cap,
        ));
        let mut out = [SlotDecision::Hit(0); 8];

        // Establish a hot working set of 64 experts (layer 0, experts 0..64) accessed 10 times each.
        for _ in 0..10 {
            for chunk in 0..8 {
                let base = (chunk * 8) as u32;
                let exps = [
                    base,
                    base + 1,
                    base + 2,
                    base + 3,
                    base + 4,
                    base + 5,
                    base + 6,
                    base + 7,
                ];
                cache.plan_single(0, &exps, &mut out).unwrap();
            }
        }
        assert!(cache.protected_len() >= 64);

        // Now run a massive one-off scan burst of 400 cold experts (> 3x cache capacity!).
        for chunk in 0..50 {
            let base = 64 + (chunk * 8) as u32;
            let exps = [
                base,
                base + 1,
                base + 2,
                base + 3,
                base + 4,
                base + 5,
                base + 6,
                base + 7,
            ];
            cache.plan_single(1, &exps, &mut out).unwrap();
        }

        // Verify hot set survived intact!
        cache.reset_stats();
        for chunk in 0..8 {
            let base = (chunk * 8) as u32;
            let exps = [
                base,
                base + 1,
                base + 2,
                base + 3,
                base + 4,
                base + 5,
                base + 6,
                base + 7,
            ];
            let sum = cache.plan_single(0, &exps, &mut out).unwrap();
            assert_eq!(sum.hits, 8, "hot chunk {chunk} was evicted by one-off scan!");
            assert_eq!(sum.misses, 0);
        }
    }

    #[test]
    fn epoch_pinning_and_duplicate_handling() {
        // Capacity equals top_k = 8: every slot in a plan must be strictly distinct.
        let mut cache = ExpertCache::new(ExpertCacheConfig::new(2, 64, 8, 8));
        let mut out = [SlotDecision::Hit(0); 8];

        let exps1 = [0, 1, 2, 3, 4, 5, 6, 7];
        let s1 = cache.plan_single(0, &exps1, &mut out).unwrap();
        assert_eq!(s1.misses, 8);
        let mut seen_slots = [false; 8];
        for d in out {
            assert!(d.needs_fill());
            assert!(!seen_slots[d.slot()], "duplicate slot in same epoch!");
            seen_slots[d.slot()] = true;
        }

        // Replace 4 experts while keeping 4 hits: hits must keep their slots, misses take the other 4.
        let exps2 = [0, 2, 4, 6, 10, 11, 12, 13];
        let s2 = cache.plan_single(0, &exps2, &mut out).unwrap();
        assert_eq!(s2.hits, 4);
        assert_eq!(s2.misses, 4);
        let mut seen2 = [false; 8];
        for (i, d) in out.iter().enumerate() {
            if i < 4 {
                assert!(d.is_hit());
            } else {
                assert!(d.needs_fill());
            }
            assert!(!seen2[d.slot()], "evicted a sibling hit in same epoch!");
            seen2[d.slot()] = true;
        }

        // Duplicate missed expert ID in same slice: first is Miss, second is DuplicateMiss(same slot).
        let exps_dup = [20, 20, 21, 22, 23, 24, 25, 26];
        let s_dup = cache.plan_single(1, &exps_dup, &mut out).unwrap();
        assert_eq!(s_dup.misses, 7);
        assert!(matches!(out[0], SlotDecision::Miss(_)));
        assert_eq!(out[1], SlotDecision::DuplicateMiss(out[0].slot()));
    }

    #[test]
    fn grouped_plan_csr_correctness_and_hit_miss_consistency() {
        let mut cache = ExpertCache::new(ExpertCacheConfig::new(4, 256, 8, 128));
        let mut plan = GroupedPlan::with_capacity(256, 32 * 8);

        // Build B=16 tokens x top_k=4 assignments with overlapping experts.
        let mut assignments = Vec::new();
        for tok in 0..16u32 {
            for k in 0..4u32 {
                let eid = (tok * 3 + k * 7) % 32;
                let w = 0.25 + 0.01 * k as f32;
                assignments.push(ExpertAssignment {
                    token: tok,
                    expert: eid,
                    weight: w,
                });
            }
        }

        // First call: all unique experts are misses.
        cache.plan_grouped(0, &assignments, &mut plan).unwrap();
        assert!(plan.hit_groups.is_empty());
        assert_eq!(plan.miss_groups.len(), plan.groups.len());
        assert_eq!(plan.tokens.len(), assignments.len());
        assert_eq!(plan.weights.len(), assignments.len());

        // Verify every assignment appears in CSR with exact token & weight, and all slots are unique.
        let mut reconstructed: Vec<(u32, u32, u32)> = Vec::new();
        let mut slot_set = std::collections::HashSet::new();
        let mut eid_set = std::collections::HashSet::new();
        for grp in &plan.groups {
            assert!(eid_set.insert(grp.expert), "duplicate expert in GroupedPlan");
            assert!(slot_set.insert(grp.slot), "duplicate slot in GroupedPlan");
            assert_eq!(grp.status, GroupStatus::Miss);
            let toks = plan.group_tokens(grp);
            let ws = plan.group_weights(grp);
            assert_eq!(toks.len(), ws.len());
            assert_eq!(toks.len(), grp.tok_count as usize);
            for (&t, &w) in toks.iter().zip(ws.iter()) {
                reconstructed.push((t, grp.expert, w.to_bits()));
            }
        }
        let mut expected: Vec<(u32, u32, u32)> = assignments
            .iter()
            .map(|a| (a.token, a.expert, a.weight.to_bits()))
            .collect();
        reconstructed.sort_unstable();
        expected.sort_unstable();
        assert_eq!(reconstructed, expected);

        // Second call with exact same assignments: 100% hits, same slots!
        let prev_slots: HashMap<u32, usize> =
            plan.groups.iter().map(|g| (g.expert, g.slot)).collect();
        cache.plan_grouped(0, &assignments, &mut plan).unwrap();
        assert_eq!(plan.hit_groups.len(), plan.groups.len());
        assert!(plan.miss_groups.is_empty());
        for grp in &plan.groups {
            assert_eq!(grp.status, GroupStatus::Hit);
            assert_eq!(grp.slot, prev_slots[&grp.expert]);
        }
    }

    #[test]
    fn large_expert_count_over_4096_and_hashed_index() {
        // 64 layers x 8192 experts = 524,288 keys (> DIRECT_KEY_LIMIT -> exercises Hashed + Sketch).
        let mut cache = ExpertCache::new(ExpertCacheConfig::new(64, 8192, 8, 64));
        let mut out = [SlotDecision::Hit(0); 8];

        let high_eids = [4096, 5000, 6000, 7000, 8188, 8189, 8190, 8191];
        let s1 = cache.plan_single(63, &high_eids, &mut out).unwrap();
        assert_eq!(s1.misses, 8);
        let slots1: Vec<usize> = out.iter().map(|d| d.slot()).collect();

        let s2 = cache.plan_single(63, &high_eids, &mut out).unwrap();
        assert_eq!(s2.hits, 8);
        let slots2: Vec<usize> = out.iter().map(|d| d.slot()).collect();
        assert_eq!(slots1, slots2);

        // Exercise backward-shift deletion heavily via evictions across many layers.
        for layer in 0..20 {
            for blk in 0..8 {
                let base = 4096 + (blk * 8) as u32;
                let exps = [
                    base,
                    base + 1,
                    base + 2,
                    base + 3,
                    base + 4,
                    base + 5,
                    base + 6,
                    base + 7,
                ];
                cache.plan_single(layer, &exps, &mut out).unwrap();
            }
        }
        // Grouped plan fallback path (> DIRECT_KEY_LIMIT) also works cleanly.
        let mut gplan = GroupedPlan::with_capacity(8192, 16);
        let assigns = [
            ExpertAssignment { token: 0, expert: 8191, weight: 0.6 },
            ExpertAssignment { token: 1, expert: 8191, weight: 0.4 },
            ExpertAssignment { token: 0, expert: 5555, weight: 0.5 },
        ];
        cache.plan_grouped(63, &assigns, &mut gplan).unwrap();
        assert_eq!(gplan.groups.len(), 2);
        assert_eq!(gplan.tokens.len(), 3);
    }

    #[test]
    fn prefetch_lifecycle_never_evicts_protected_and_tracks_stats() {
        let mut cache = ExpertCache::new(ExpertCacheConfig {
            num_layers: 4,
            num_experts: 128,
            top_k: 4,
            capacity: 20,
            probation_capacity: Some(6), // 6 probation, 14 protected
        });
        let mut out = [SlotDecision::Hit(0); 4];

        // Fill all 14 Protected slots with hot experts (access twice each so they promote).
        for _ in 0..3 {
            for g in 0..4 {
                let base = (g * 4) as u32;
                let exps = [base, base + 1, base + 2, base + 3];
                cache.plan_single(0, &exps, &mut out).unwrap();
            }
        }
        assert_eq!(cache.protected_len(), 14);

        // Reserve a prefetch for layer 1 expert 50.
        let pslot = cache.prefetch_reserve(1, 50).expect("should reserve probation slot");
        assert_eq!(cache.slot_state(pslot), SlotState::Prefetching);
        assert_eq!(cache.inflight_prefetches(), 1);
        // Duplicate prefetch_reserve returns None.
        assert_eq!(cache.prefetch_reserve(1, 50), None);

        // Concurrent demand access while still Prefetching returns PrefetchPending and counts prefetch_hit!
        let sum = cache.plan_single(1, &[50, 51, 52, 53], &mut out).unwrap();
        assert_eq!(sum.prefetch_pending, 1);
        assert_eq!(out[0], SlotDecision::PrefetchPending(pslot));
        assert_eq!(cache.stats().prefetch_hits, 1);

        // Mark prefetch complete.
        cache.prefetch_complete(pslot);
        assert_eq!(cache.slot_state(pslot), SlotState::Ready);
        assert_eq!(cache.inflight_prefetches(), 0);

        // Reserve and cancel a prefetch -> counts prefetch_wasted and returns slot to Free.
        let cslot = cache.prefetch_reserve(2, 99).expect("reserve cancelable slot");
        cache.prefetch_cancel(cslot);
        assert_eq!(cache.slot_state(cslot), SlotState::Empty);
        assert_eq!(cache.inflight_prefetches(), 0);
        assert_eq!(cache.stats().prefetch_wasted, 1);

        // Fill ALL probation slots with in-flight prefetches; next prefetch_reserve must return
        // None rather than evicting Protected!
        let mut reserved = Vec::new();
        for e in 60..80u32 {
            if let Some(s) = cache.prefetch_reserve(3, e) {
                reserved.push(s);
            }
        }
        assert!(!reserved.is_empty());
        assert_eq!(
            cache.protected_len(),
            14,
            "prefetch_reserve must NEVER evict Protected hot entries"
        );
        for s in reserved {
            cache.prefetch_cancel(s);
        }
        assert_eq!(cache.inflight_prefetches(), 0);
    }

    #[test]
    fn meminfo_and_slab_sizing_helpers() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let sample = "\
MemTotal:       11953766 kB
MemFree:         1024000 kB
MemAvailable:    7130316 kB
Buffers:          100000 kB
Cached:          2000000 kB
";
        let (total, avail) = parse_proc_meminfo(sample).unwrap();
        assert_eq!(total, 11_953_766 * 1024);
        assert_eq!(avail, 7_130_316 * 1024);

        let slot_bytes = 983_040; // ~960 KiB Q2_G32 expert
        // 12 GB phone: ~11.4 GiB total, ~6.8 GiB avail -> hard 4.25 GiB pinned ceiling
        let b_12g = auto_budget_bytes_for_mem(total, avail, slot_bytes);
        assert_eq!(b_12g, DEVICE_CAP_12GB_BYTES as usize);

        // 125 GB server -> capped at AUTO_CACHE_MAX_BYTES (12 GiB)
        let b_125g = auto_budget_bytes_for_mem(125 * GIB, 90 * GIB, slot_bytes);
        assert_eq!(b_125g, AUTO_CACHE_MAX_BYTES);

        // Slab plan for Vulkan 112 MiB slabs
        let plan = plan_slabs_for_budget(b_12g, slot_bytes, 112 * 1024 * 1024);
        assert!(plan.slots_per_slab >= 100);
        assert_eq!(plan.slab_bytes, plan.slots_per_slab * slot_bytes);
        assert!(plan.max_slabs >= 35);
        assert!(plan.total_planned_bytes() <= b_12g);
        assert_eq!(plan.fallback_slots, 64);

        // Env precedence: AEGON_MOE_CACHE_MB overrides AEGON_EXPERT_CACHE_MB overrides auto.
        assert_eq!(
            cache_budget_bytes_with(slot_bytes, Some(4096), Some(2048), Some((total, avail))),
            4096 * 1024 * 1024
        );
        assert_eq!(
            cache_budget_bytes_with(slot_bytes, None, Some(2048), Some((total, avail))),
            2048 * 1024 * 1024
        );
        assert_eq!(
            cache_budget_bytes_with(slot_bytes, None, None, None),
            FALLBACK_CACHE_BYTES
        );
    }

    #[test]
    fn pinned_ceiling_profiles_8g_12g_16g_24g_desktop() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let slot_bytes = 983_040usize; // ~960 KiB Q2_G32 expert
        let vk_slab = 112 * 1024 * 1024;
        let hex_slab = 256 * 1024 * 1024;
        // Realistic Qwen4-35B-A3B Q2_G64/Q2_G32 mandatory footprint (2K ctx):
        // ~1.37 GiB trunk + lm_head, ~0.15 GiB DeltaNet + FullAttn KV
        let trunk = 1400 * MIB;
        let kv = 152 * MIB;

        // 8 GB phone (MemTotal = 7.5 GiB): device cap = 2.75 GiB
        assert_eq!(device_pinned_cap_bytes(7680 * MIB), DEVICE_CAP_8GB_BYTES);
        // Plenty free (5.5 GiB): min(2.75, 5.5 - 2.5) = 2.75 GiB -> 1.24 GiB slab
        assert_eq!(pinned_ceiling_bytes(7680 * MIB, 5632 * MIB, 0), DEVICE_CAP_8GB_BYTES);
        let p_8g_ok = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: vk_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((7680 * MIB, 4608 * MIB)), // 4.5 GiB avail -> ceiling 2.0 GiB
            clamp_explicit_to_ceiling: true,
        })
        .expect("8 GB phone with 4.5 GiB avail should fit");
        assert_eq!(p_8g_ok.ceiling_bytes, 2048 * MIB);
        assert_eq!(p_8g_ok.slab_budget_bytes as u64, 2048 * MIB - trunk - kv);
        assert!(p_8g_ok.total_planned_pinned_bytes() <= p_8g_ok.ceiling_bytes);

        // 12 GB S24 Ultra (MemTotal = 11.40 GiB): device cap = 4.25 GiB
        let s24_total = 11_953_766 * 1024;
        assert_eq!(device_pinned_cap_bytes(s24_total), DEVICE_CAP_12GB_BYTES);
        // Typical 6.8 GiB avail -> min(4.25, 4.30) = 4.25 GiB (NOT old 5.38 GiB!)
        let p_12g = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: vk_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((s24_total, 7_130_316 * 1024)),
            clamp_explicit_to_ceiling: true,
        })
        .expect("12 GB phone at 6.8 GiB avail should fit");
        assert_eq!(p_12g.ceiling_bytes, DEVICE_CAP_12GB_BYTES);
        assert!(p_12g.total_planned_pinned_bytes() <= DEVICE_CAP_12GB_BYTES);
        assert!(p_12g.slab_budget_bytes < 3 * GIB as usize);

        // Wave 4 low MemAvailable (1.4 GiB and 1.8 GiB) -> ceiling saturates to 0 -> clean Err
        for &low_mb in &[1434u64, 1843u64] {
            let err = plan_pinned_budget_with(PinnedBudgetInput {
                slot_bytes,
                max_slab_bytes: hex_slab,
                trunk_pinned_bytes: trunk,
                kv_pinned_bytes: kv,
                t2_min_bytes: 0,
                min_slots: MIN_EXPERT_CACHE_SLOTS,
                pinned_ceiling_env_mb: None,
                moe_cache_env_mb: None,
                legacy_cache_env_mb: None,
                sys_mem: Some((s24_total, low_mb * MIB)),
                clamp_explicit_to_ceiling: true,
            })
            .unwrap_err();
            assert!(matches!(
                err,
                PinnedBudgetError::MandatoryExceedsCeiling { ceiling: 0, .. }
            ));
        }

        // 16 GB phone (MemTotal = 15.2 GiB): device cap = 7.0 GiB
        let p16_total = 15_564 * MIB;
        assert_eq!(device_pinned_cap_bytes(p16_total), DEVICE_CAP_16GB_BYTES);
        assert_eq!(
            pinned_ceiling_bytes(p16_total, 10_240 * MIB, 0),
            DEVICE_CAP_16GB_BYTES
        );
        // Tight 16 GB phone (6.0 GiB avail) -> avail-limited to 3.5 GiB
        assert_eq!(
            pinned_ceiling_bytes(p16_total, 6 * GIB, 0),
            3584 * MIB
        );

        // 24 GB phone (MemTotal = 22.5 GiB): scales at ~45% (~10.125 GiB < 12 GiB max)
        let p24_total = 23_040 * MIB; // 22.5 GiB
        let cap_24g = device_pinned_cap_bytes(p24_total);
        assert!(cap_24g > 10 * GIB && cap_24g < 11 * GIB);
        assert_eq!(pinned_ceiling_bytes(p24_total, 16 * GIB, 0), cap_24g);

        // 125 GB desktop (MemAvailable = 90 GiB): stays at existing 12 GiB cap
        let p_desk = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: vk_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((125 * GIB, 90 * GIB)),
            clamp_explicit_to_ceiling: false,
        })
        .expect("125 GB desktop should fit");
        assert_eq!(p_desk.ceiling_bytes, AUTO_CACHE_MAX_BYTES as u64);
        assert_eq!(p_desk.slab_budget_bytes as u64, AUTO_CACHE_MAX_BYTES as u64 - trunk - kv);
        assert!(p_desk.total_planned_pinned_bytes() <= p_desk.ceiling_bytes);
    }

    #[test]
    fn pinned_budget_errors_t2_min_and_env_overrides() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let slot_bytes = 983_040usize; // 960 KiB
        let hex_slab = 256 * 1024 * 1024;
        let s24_total = 11_953_766 * 1024;
        let trunk = 1400 * MIB;
        let kv = 152 * MIB;

        // 1. Trunk + KV alone exceed ceiling -> MandatoryExceedsCeiling
        let err = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: 2 * GIB,
            kv_pinned_bytes: 512 * MIB,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: Some(2048), // 2.0 GiB ceiling < 2.5 GiB mandatory
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((s24_total, 7 * GIB)),
            clamp_explicit_to_ceiling: true,
        })
        .unwrap_err();
        assert!(matches!(err, PinnedBudgetError::MandatoryExceedsCeiling { .. }));
        assert!(err.to_string().contains("refusing to allocate"));

        // 2. Mandatory fits, but remaining (< 64 slots = 60 MiB) is too small -> InsufficientSlabHeadroom
        let err2 = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: Some(1552 + 32), // only 32 MiB left < 60 MiB min
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((s24_total, 7 * GIB)),
            clamp_explicit_to_ceiling: true,
        })
        .unwrap_err();
        assert!(matches!(err2, PinnedBudgetError::InsufficientSlabHeadroom { .. }));

        // 3. Tight remaining (128 MiB < 256 MiB Hexagon slab!) -> succeeds AND never exceeds 128 MiB!
        let p_tight = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: Some(1552 + 128),
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((s24_total, 7 * GIB)),
            clamp_explicit_to_ceiling: true,
        })
        .expect("128 MiB remaining should fit >= 64 slots");
        assert_eq!(p_tight.slab_budget_bytes, (128 * MIB) as usize);
        assert!(p_tight.slab_plan.total_planned_bytes() <= (128 * MIB) as usize);
        assert!(p_tight.slab_plan.fallback_bytes <= (128 * MIB) as usize);
        assert!(p_tight.total_planned_pinned_bytes() <= p_tight.ceiling_bytes);

        // 4. t2_min reduces ceiling and slab budget dollar-for-dollar
        let p_no_t2 = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((s24_total, 6 * GIB)), // 6.0 - 2.5 = 3.5 GiB
            clamp_explicit_to_ceiling: true,
        })
        .unwrap();
        let p_with_t2 = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 512 * MIB, // 6.0 - 2.5 - 0.5 = 3.0 GiB
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((s24_total, 6 * GIB)),
            clamp_explicit_to_ceiling: true,
        })
        .unwrap();
        assert_eq!(p_no_t2.ceiling_bytes - p_with_t2.ceiling_bytes, 512 * MIB);
        assert_eq!(
            p_no_t2.slab_budget_bytes - p_with_t2.slab_budget_bytes,
            (512 * MIB) as usize
        );

        // 5. Android explicit AEGON_MOE_CACHE_MB above ceiling -> clamped + flagged for warning
        let p_clamped = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: Some(8192), // 8 GiB explicit on 12 GB phone
            legacy_cache_env_mb: None,
            sys_mem: Some((s24_total, 7 * GIB)),
            clamp_explicit_to_ceiling: true,
        })
        .unwrap();
        assert_eq!(p_clamped.ceiling_bytes, DEVICE_CAP_12GB_BYTES);
        assert_eq!(p_clamped.slab_budget_bytes as u64, DEVICE_CAP_12GB_BYTES - trunk - kv);
        assert_eq!(p_clamped.clamped_from_explicit_bytes, Some(8192 * MIB));
        assert!(p_clamped.total_planned_pinned_bytes() <= DEVICE_CAP_12GB_BYTES);

        // 6. Android explicit AEGON_EXPERT_CACHE_MB below ceiling -> honored unclamped
        let p_small_exp = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: None,
            legacy_cache_env_mb: Some(1024),
            sys_mem: Some((s24_total, 7 * GIB)),
            clamp_explicit_to_ceiling: true,
        })
        .unwrap();
        assert_eq!(p_small_exp.slab_budget_bytes, (1024 * MIB) as usize);
        assert_eq!(p_small_exp.clamped_from_explicit_bytes, None);

        // 7. Desktop explicit AEGON_MOE_CACHE_MB without AEGON_PINNED_CEILING_MB -> honored directly
        let p_desk_exp = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: Some(14336), // 14 GiB explicit on 125 GB PC
            legacy_cache_env_mb: None,
            sys_mem: Some((125 * GIB, 90 * GIB)),
            clamp_explicit_to_ceiling: false,
        })
        .unwrap();
        assert_eq!(p_desk_exp.slab_budget_bytes, (14336 * MIB) as usize);
        assert_eq!(p_desk_exp.clamped_from_explicit_bytes, None);

        // 8. Desktop WITH explicit AEGON_PINNED_CEILING_MB -> clamps explicit AEGON_MOE_CACHE_MB
        let p_desk_ceil = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: Some(3072),
            moe_cache_env_mb: Some(4096),
            legacy_cache_env_mb: None,
            sys_mem: Some((125 * GIB, 90 * GIB)),
            clamp_explicit_to_ceiling: false,
        })
        .unwrap();
        assert_eq!(p_desk_ceil.ceiling_bytes, 3072 * MIB);
        assert_eq!(p_desk_ceil.slab_budget_bytes as u64, 3072 * MIB - trunk - kv);
        assert_eq!(p_desk_ceil.clamped_from_explicit_bytes, Some(4096 * MIB));
    }

    #[test]
    fn effective_mem_at_load_and_between_turn_headroom_recheck() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let s24_total = 11_953_766 * 1024;
        let model_trunk = 1400 * MIB;

        // UMA/Android immediate session creation: live_avail dropped by model_trunk -> no double count
        assert_eq!(
            effective_mem_at_load(
                Some((s24_total, 6800 * MIB)),
                Some((s24_total, 6800 * MIB - model_trunk)),
                model_trunk,
            ),
            Some((s24_total, 6800 * MIB))
        );
        // UMA/Android delayed session creation after another app ate 1 GiB -> tracks fresh pressure
        assert_eq!(
            effective_mem_at_load(
                Some((s24_total, 6800 * MIB)),
                Some((s24_total, 6800 * MIB - model_trunk - GIB)),
                model_trunk,
            ),
            Some((s24_total, 6800 * MIB - GIB))
        );
        // Desktop dGPU: VRAM alloc did not reduce host MemAvailable -> does not over-count
        assert_eq!(
            effective_mem_at_load(
                Some((125 * GIB, 90 * GIB)),
                Some((125 * GIB, 90 * GIB)),
                model_trunk,
            ),
            Some((125 * GIB, 90 * GIB))
        );

        // Between-turn headroom re-check: safe when live avail >= 1.5 GiB and pinned <= device cap
        let ok = recheck_pinned_headroom_with(
            4 * GIB,
            TURN_HEADROOM_MIN_BYTES,
            None,
            Some((s24_total, 2560 * MIB)),
        );
        assert!(ok.is_safe());
        assert_eq!(ok.deficit_bytes(), 0);

        // Low live MemAvailable (Wave 4 1.4 GiB < 1.5 GiB margin) -> Low with exact deficit
        let low_avail = recheck_pinned_headroom_with(
            4 * GIB,
            TURN_HEADROOM_MIN_BYTES,
            None,
            Some((s24_total, 1436 * MIB)),
        );
        assert!(!low_avail.is_safe());
        assert_eq!(low_avail.deficit_bytes(), (1536 - 1436) * MIB);

        // Pinned exceeds device cap (e.g. 5 GiB > 4.25 GiB on 12 GB phone) -> Low
        let over_cap = recheck_pinned_headroom_with(
            5 * GIB,
            TURN_HEADROOM_MIN_BYTES,
            None,
            Some((s24_total, 3 * GIB)),
        );
        assert!(!over_cap.is_safe());
        assert_eq!(over_cap.deficit_bytes(), 5 * GIB - DEVICE_CAP_12GB_BYTES);

        // Unavailable /proc/meminfo -> Unavailable (safe)
        let unavail = recheck_pinned_headroom_with(4 * GIB, TURN_HEADROOM_MIN_BYTES, None, None);
        assert_eq!(unavail, HeadroomStatus::Unavailable);
        assert!(unavail.is_safe());
    }

    #[test]
    fn grouped_plan_handles_prefetch_pending_and_capacity_error_atomically() {
        let mut cache = ExpertCache::new(ExpertCacheConfig {
            num_layers: 2,
            num_experts: 32,
            top_k: 4,
            capacity: 4,
            probation_capacity: Some(4),
        });
        let pslot = cache.prefetch_reserve(0, 5).unwrap();
        let mut gplan = GroupedPlan::with_capacity(32, 16);

        // Request 5 distinct experts when capacity is 4 -> Err(InsufficientCapacity), state untouched.
        let too_many = [
            ExpertAssignment { token: 0, expert: 1, weight: 0.2 },
            ExpertAssignment { token: 0, expert: 2, weight: 0.2 },
            ExpertAssignment { token: 0, expert: 3, weight: 0.2 },
            ExpertAssignment { token: 0, expert: 4, weight: 0.2 },
            ExpertAssignment { token: 0, expert: 5, weight: 0.2 },
        ];
        assert!(matches!(
            cache.plan_grouped(0, &too_many, &mut gplan),
            Err(CacheError::InsufficientCapacity { .. })
        ));
        assert_eq!(cache.slot_state(pslot), SlotState::Prefetching);

        // Request 4 distinct experts including the in-flight prefetched expert 5 -> succeeds!
        let fits = [
            ExpertAssignment { token: 0, expert: 5, weight: 0.5 },
            ExpertAssignment { token: 1, expert: 5, weight: 0.5 },
            ExpertAssignment { token: 0, expert: 1, weight: 0.25 },
            ExpertAssignment { token: 0, expert: 2, weight: 0.25 },
            ExpertAssignment { token: 1, expert: 3, weight: 0.5 },
        ];
        cache.plan_grouped(0, &fits, &mut gplan).unwrap();
        assert_eq!(gplan.pending_groups.len(), 1);
        assert_eq!(gplan.miss_groups.len(), 3);
        let pg = &gplan.groups[gplan.pending_groups[0]];
        assert_eq!(pg.expert, 5);
        assert_eq!(pg.slot, pslot);
        assert_eq!(pg.status, GroupStatus::PrefetchPending);
        assert_eq!(gplan.group_tokens(pg), &[0, 1]);
        cache.prefetch_complete(pslot);
        assert_eq!(cache.slot_state(pslot), SlotState::Ready);
    }

    #[test]
    fn prediction_protection_prevents_eviction_and_releases_on_consume_and_retire() {
        let mut cache = ExpertCache::new(ExpertCacheConfig {
            num_layers: 4,
            num_experts: 64,
            top_k: 4,
            capacity: 16,
            probation_capacity: Some(8),
        });
        assert!(cache.max_pred_protected() >= 2 && cache.max_pred_protected() <= 4);

        // Fill cache with layer 0 experts.
        let mut dec = [SlotDecision::Hit(0); 4];
        for chunk in 0..4 {
            let base = (chunk * 4) as u32;
            cache
                .plan_single(0, &[base, base + 1, base + 2, base + 3], &mut dec)
                .unwrap();
        }
        assert_eq!(cache.free_len(), 0);

        // Protect existing LRU tail (0, 0) BEFORE prefetching (1, 50), so prefetch_reserve
        // must skip (0, 0) and evict an unprotected slot instead!
        assert!(cache.protect_predicted(0, 0));
        let (slot_00, _) = cache.peek(0, 0).unwrap();
        assert!(cache.is_pred_protected(slot_00));
        let pf_slot = cache.prefetch_reserve(1, 50).expect("reserve prefetch");
        cache.prefetch_complete(pf_slot);
        assert!(cache.is_pred_protected(pf_slot));
        assert!(cache.peek(0, 0).is_some(), "prefetch_reserve must not evict protected (0, 0)");
        assert_eq!(cache.pred_protected_count(), 2);

        // Flood with 20 cold demand misses on layer 2 — neither protected expert may be evicted!
        for step in 0..5u32 {
            let base = 20 + step * 4;
            cache
                .plan_single(2, &[base, base + 1, base + 2, base + 3], &mut dec)
                .unwrap();
            assert!(
                cache.peek(1, 50).is_some(),
                "protected prefetched expert (1, 50) evicted at step {step}"
            );
            assert!(
                cache.peek(0, 0).is_some(),
                "protected resident expert (0, 0) evicted at step {step}"
            );
        }

        // Another prefetch also must not evict protected experts.
        let pf2 = cache.prefetch_reserve(3, 60).expect("reserve second prefetch");
        cache.prefetch_complete(pf2);
        assert!(cache.peek(1, 50).is_some());
        assert!(cache.peek(0, 0).is_some());

        // Consuming (1, 50) releases its protection immediately.
        cache.plan_single(1, &[50, 51, 52, 53], &mut dec).unwrap();
        assert!(matches!(dec[0], SlotDecision::Hit(s) if s == pf_slot));
        assert!(!cache.is_pred_protected(pf_slot));
        assert_eq!(cache.stats().prefetch_hits, 1);

        // Retiring layer 0 releases (0, 0)'s protection while leaving layer 3's intact.
        let retired = cache.retire_predicted_for_layer(0);
        assert_eq!(retired, 1);
        assert!(!cache.is_pred_protected(slot_00));
        assert!(cache.is_pred_protected(pf2));

        // Queued cancellation counts as cancelled (not wasted) and clears protection.
        let pf3 = cache.prefetch_reserve(3, 61).unwrap();
        assert!(cache.is_pred_protected(pf3));
        cache.prefetch_cancel_queued(pf3);
        assert!(!cache.is_pred_protected(pf3));
        assert_eq!(cache.stats().prefetch_cancelled, 1);
        assert_eq!(cache.stats().prefetch_wasted, 0);
    }

    #[test]
    fn random_trace_with_protection_and_prefetches_never_deadlocks_or_exhausts_slots() {
        let num_layers = 8usize;
        let num_experts = 64usize;
        let top_k = 4usize;
        let cap = 20usize;
        let mut cache = ExpertCache::new(ExpertCacheConfig::new(num_layers, num_experts, top_k, cap));

        let mut rng = 0x51a7_cafe_1234_9999u64;
        let mut next = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };

        let mut active_pf: Vec<(usize, usize)> = Vec::new();
        let mut dec = [SlotDecision::Hit(0); 4];
        for step in 0..400usize {
            let layer = step % num_layers;
            let mut picked = [0u32; 4];
            for k in 0..top_k {
                // Mix hot (0..12) and cold (12..64) experts, distinct within layer.
                loop {
                    let cand = if (next() % 100) < 60 {
                        (next() as usize % 12) as u32
                    } else {
                        (next() as usize % num_experts) as u32
                    };
                    if !picked[..k].contains(&cand) {
                        picked[k] = cand;
                        break;
                    }
                }
            }

            // Simulate start-of-layer prefetch hygiene: cancel queued stale or complete finished.
            let mut i = 0;
            while i < active_pf.len() {
                let (slot, tgt_l) = active_pf[i];
                if tgt_l <= layer {
                    if (next() & 1) == 0 {
                        cache.prefetch_cancel_queued(slot);
                    } else {
                        cache.prefetch_complete(slot);
                    }
                    active_pf.swap_remove(i);
                } else {
                    i += 1;
                }
            }

            // Demand planning MUST ALWAYS succeed (no deadlock or slot exhaustion).
            cache.plan_single(layer, &picked, &mut dec).unwrap_or_else(|e| {
                panic!("plan_single failed at step {step}: {e}");
            });
            cache.retire_predicted_for_layer(layer);

            // Submit bounded L+1 predictions + resident protections.
            let next_l = (layer + 1) % num_layers;
            for _ in 0..top_k {
                let eid = (next() as usize % num_experts) as u32;
                if cache.peek(next_l, eid).is_some() {
                    let _ = cache.protect_predicted(next_l, eid);
                } else if let Some(slot) = cache.prefetch_reserve(next_l, eid) {
                    active_pf.push((slot, next_l));
                }
            }
            assert!(cache.pred_protected_count() <= cache.max_pred_protected());
        }
        for (slot, _) in active_pf {
            cache.prefetch_cancel_queued(slot);
        }
        cache.retire_all_predicted();
        assert_eq!(cache.pred_protected_count(), 0);
        assert_eq!(cache.inflight_prefetches(), 0);
    }

    #[test]
    fn twopool_class_isolation_under_eviction_pressure() {
        let num_layers = 4usize;
        let num_experts = 64usize;
        let top_k = 4usize;
        // Even experts = class 0 (small, cap 16), odd experts = class 1 (large, cap 12).
        let mut classes = vec![0u8; num_layers * num_experts];
        for l in 0..num_layers {
            for e in 0..num_experts {
                classes[l * num_experts + e] = (e & 1) as u8;
            }
        }
        let mut tp = TwoPoolExpertCache::new(num_layers, num_experts, top_k, [16, 12], classes, 64);

        // Warm 8 class-1 experts (odd: 1, 3, 5, 7, 9, 11, 13, 15) on layer 0.
        let mut dec = [SlotDecision::Hit(0); 4];
        for _ in 0..3 {
            tp.plan_single(0, &[1, 3, 5, 7], &mut dec).unwrap();
            for d in dec {
                assert!(d.slot() >= 16 && d.slot() < 28, "class-1 must map to slots 16..28");
            }
            tp.plan_single(0, &[9, 11, 13, 15], &mut dec).unwrap();
            for d in dec {
                assert!(d.slot() >= 16 && d.slot() < 28);
            }
        }

        // Flood class-0 with 100 cold misses across all 4 layers (>> cap 16).
        for l in 0..num_layers {
            for chunk in 0..8u32 {
                let base = chunk * 8;
                let evens = [base, base + 2, base + 4, base + 6];
                tp.plan_single(l, &evens, &mut dec).unwrap();
                for d in dec {
                    assert!(d.slot() < 16, "class-0 must stay strictly in slots 0..16");
                }
            }
        }

        // Every single warmed class-1 expert MUST still be resident (100% hit)!
        tp.reset_stats();
        let s1 = tp.plan_single(0, &[1, 3, 5, 7], &mut dec).unwrap();
        let s2 = tp.plan_single(0, &[9, 11, 13, 15], &mut dec).unwrap();
        assert_eq!(s1.hits, 4);
        assert_eq!(s2.hits, 4);
        assert_eq!(tp.class_stats()[1].hits, 8);
        assert_eq!(tp.class_stats()[1].misses, 0);
        assert_eq!(tp.class_stats()[0].hits + tp.class_stats()[0].misses, 0);

        // Prefetch must also stay inside each key's class and never evict the other class.
        let pf0 = tp.prefetch_reserve(1, 0).expect("prefetch class 0");
        assert!(pf0 < 16);
        let pf1 = tp.prefetch_reserve(1, 1).expect("prefetch class 1");
        assert!(pf1 >= 16 && pf1 < 28);
        tp.prefetch_complete(pf0);
        tp.prefetch_complete(pf1);

        // Grouped planning across mixed classes produces disjoint class-correct slots.
        let mut gplan = GroupedPlan::with_capacity(num_experts, 32);
        let assigns = vec![
            ExpertAssignment { token: 0, expert: 0, weight: 0.5 },
            ExpertAssignment { token: 0, expert: 1, weight: 0.5 },
            ExpertAssignment { token: 1, expert: 0, weight: 0.4 },
            ExpertAssignment { token: 1, expert: 3, weight: 0.6 },
        ];
        tp.plan_grouped(0, &assigns, &mut gplan).unwrap();
        assert_eq!(gplan.groups.len(), 3);
        for g in &gplan.groups {
            if (g.expert & 1) == 0 {
                assert!(g.slot < 16);
            } else {
                assert!(g.slot >= 16 && g.slot < 28);
            }
        }
    }

    #[test]
    fn twopool_floors_budget_ceiling_and_override_clamping() {
        let s0 = 884_736usize; // Q2_G64 stride
        let s1 = 1_380_352usize; // Q3_G32 stride
        let info = TwoPoolClassInfo {
            slot_strides: [s0, s1],
            total_experts: [8192, 2048],
            max_layer_experts: [236, 128],
        };
        let budget = 2 * 1024 * 1024 * 1024usize; // 2 GiB
        let max_slab = 256 * 1024 * 1024usize;

        for pct_opt in [None, Some(0.0), Some(10.0), Some(35.0), Some(50.0), Some(100.0)] {
            let plan = plan_two_pool_budget(info, budget, max_slab, 8, 4, pct_opt).unwrap();
            assert!(
                plan.total_planned_bytes() <= budget,
                "pct={pct_opt:?} exceeded budget: {} > {budget}",
                plan.total_planned_bytes()
            );
            assert!(plan.target_slots[0] >= plan.floor_slots[0]);
            assert!(plan.target_slots[1] >= plan.floor_slots[1]);
            assert!(plan.floor_slots[0] >= 48);
            assert!(plan.floor_slots[1] >= 48);
            assert!(plan.target_slots[0] <= info.total_experts[0]);
            assert!(plan.target_slots[1] <= info.total_experts[1]);
            if pct_opt == Some(0.0) {
                assert_eq!(plan.target_slots[1], plan.floor_slots[1]);
            }
            if pct_opt == Some(100.0) {
                assert!(
                    plan.total_budget_bytes - plan.pool_bytes[1] < plan.floor_slots[0] * s0 + s1,
                    "100% large should leave < 1 large slot above small floor"
                );
            }
        }

        // Tiny budget below hard floors is rejected cleanly.
        assert!(plan_two_pool_budget(info, 4 * 1024 * 1024, max_slab, 8, 4, None).is_err());

        // Tight budget between hard_floor and verify_floor falls back to hard_floor (8 slots each).
        let tight = 8 * s0 + 8 * s1 + 4 * s0;
        let plan_tight = plan_two_pool_budget(info, tight, max_slab, 8, 4, Some(50.0)).unwrap();
        assert!(plan_tight.total_planned_bytes() <= tight);
        assert!(plan_tight.target_slots[0] >= 8);
        assert!(plan_tight.target_slots[1] >= 8);
    }

    #[test]
    fn twopool_shrink_and_regrow_preserves_surviving_residents_in_both_classes() {
        let num_layers = 2usize;
        let num_experts = 32usize;
        let mut classes = vec![0u8; num_layers * num_experts];
        for l in 0..num_layers {
            for e in 0..num_experts {
                classes[l * num_experts + e] = u8::from(e >= 16);
            }
        }
        let mut tp = TwoPoolExpertCache::new(num_layers, num_experts, 4, [16, 12], classes, 32);
        let mut dec = [SlotDecision::Hit(0); 4];

        // Fill 12 small (0..12) and 10 large (16..26) experts.
        tp.plan_single(0, &[0, 1, 2, 3], &mut dec).unwrap();
        tp.plan_single(0, &[4, 5, 6, 7], &mut dec).unwrap();
        tp.plan_single(0, &[8, 9, 10, 11], &mut dec).unwrap();
        tp.plan_single(0, &[16, 17, 18, 19], &mut dec).unwrap();
        tp.plan_single(0, &[20, 21, 22, 23], &mut dec).unwrap();
        tp.plan_single(0, &[24, 25, 16, 17], &mut dec).unwrap();

        // Record which keys lived in kept local slots (0..8 for small, 0..6 for large).
        let mut kept_small = Vec::new();
        for e in 0..12u32 {
            if let Some((gs, SlotState::Ready)) = tp.peek(0, e)
                && gs < 8
            {
                kept_small.push((e, gs));
            }
        }
        let mut kept_large = Vec::new();
        for e in 16..26u32 {
            if let Some((gs, SlotState::Ready)) = tp.peek(0, e)
                && (gs - 16) < 6
            {
                kept_large.push((e, gs - 16));
            }
        }
        assert!(!kept_small.is_empty());
        assert!(!kept_large.is_empty());

        // Shrink both pools to [8, 6].
        let dropped = tp.resize_capacities([8, 6]);
        assert!(dropped[0] > 0 && dropped[1] > 0);
        assert_eq!(tp.class_capacities(), [8, 6]);
        assert_eq!(tp.capacity(), 14);

        // Surviving small residents stay at same local slot; surviving large residents shift by new cap0=8!
        for &(e, local) in &kept_small {
            assert_eq!(tp.peek(0, e), Some((local, SlotState::Ready)));
        }
        for &(e, local) in &kept_large {
            assert_eq!(tp.peek(0, e), Some((8 + local, SlotState::Ready)));
        }

        // Regrow to [14, 10]: all surviving residents stay intact and new slots are usable.
        let dropped2 = tp.resize_capacities([14, 10]);
        assert_eq!(dropped2, [0, 0]);
        assert_eq!(tp.class_capacities(), [14, 10]);
        for &(e, local) in &kept_small {
            assert_eq!(tp.peek(0, e), Some((local, SlotState::Ready)));
        }
        for &(e, local) in &kept_large {
            assert_eq!(tp.peek(0, e), Some((14 + local, SlotState::Ready)));
        }
    }

    #[test]
    fn uniform_single_pool_policy_matches_legacy_expert_cache_bit_for_bit() {
        let num_layers = 4usize;
        let num_experts = 64usize;
        let top_k = 8usize;
        let cap = 48usize;

        let mut legacy = ExpertCache::new(ExpertCacheConfig::new(num_layers, num_experts, top_k, cap));
        let mut wrapped = ExpertCachePolicy::Single(ExpertCache::new(ExpertCacheConfig::new(
            num_layers, num_experts, top_k, cap,
        )));

        let mut rng = Rng::new(0x00C0_FFEE_2026_1221);
        let mut d_old = [SlotDecision::Hit(0); 8];
        let mut d_new = [SlotDecision::Hit(0); 8];
        for step in 0..200usize {
            let layer = step % num_layers;
            let mut exps = [0u32; 8];
            for k in 0..top_k {
                loop {
                    let cand = (rng.next_u64() as usize % num_experts) as u32;
                    if !exps[..k].contains(&cand) {
                        exps[k] = cand;
                        break;
                    }
                }
            }
            let s_old = legacy.plan_single(layer, &exps, &mut d_old).unwrap();
            let s_new = wrapped.plan_single(layer, &exps, &mut d_new).unwrap();
            assert_eq!(s_old, s_new, "summary diverged at step {step}");
            assert_eq!(d_old, d_new, "slot assignments diverged at step {step}");
            assert_eq!(
                legacy.last_evictions(),
                wrapped.last_evictions(),
                "evictions diverged at step {step}"
            );
        }
        assert_eq!(legacy.stats(), wrapped.stats());
    }

    /// Host-only trace simulation replaying real Qwen4-35B router traces against candidate
    /// two-pool Q3 byte shares at 1.5, 2.0, and 2.25 GiB budgets.
    ///
    /// Run with:
    /// `AEGON_TWOPOOL_SIM_CALIB=<calib dir> AEGON_TWOPOOL_SIM_MODEL=<mixed .aegon> \
    /// cargo test -p aegon-core --release twopool_real_trace_sim -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn twopool_real_trace_sim() {
        use crate::weights::{ExpertDType, WeightSource};
        use std::path::Path;

        let calib_env = std::env::var("AEGON_TWOPOOL_SIM_CALIB")
            .expect("set AEGON_TWOPOOL_SIM_CALIB to a calibration capture dir");
        let model_env = std::env::var("AEGON_TWOPOOL_SIM_MODEL")
            .expect("set AEGON_TWOPOOL_SIM_MODEL to a mixed-expert .aegon file");
        let calib_dir = Path::new(&calib_env);
        let model_path = Path::new(&model_env);
        assert!(calib_dir.exists(), "missing calib dir: {}", calib_dir.display());
        assert!(model_path.exists(), "missing mixed model: {}", model_path.display());

        // 1. Parse meta.txt
        let meta = std::fs::read_to_string(calib_dir.join("meta.txt")).unwrap();
        let mut layers = 0usize;
        let mut topk = 0usize;
        let mut num_experts = 0usize;
        let mut total_tokens = 0usize;
        let mut doc_lens: Vec<usize> = Vec::new();
        for line in meta.lines() {
            if let Some((k, v)) = line.split_once('=') {
                match k.trim() {
                    "layers" => layers = v.trim().parse().unwrap(),
                    "topk" => topk = v.trim().parse().unwrap(),
                    "experts" => num_experts = v.trim().parse().unwrap(),
                    "tokens" => total_tokens = v.trim().parse().unwrap(),
                    "doc_lens" => {
                        doc_lens = v
                            .trim()
                            .split(',')
                            .filter(|s| !s.is_empty())
                            .map(|s| s.parse::<usize>().unwrap())
                            .collect();
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(doc_lens.iter().sum::<usize>(), total_tokens);

        // 2. Read expert dtypes & strides from the real Stage 3 mixed archive
        let ws = WeightSource::open(model_path).unwrap();
        let cfg = ws.load_qwen4_moe_config().unwrap();
        let hs = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let align_stride = |rec: usize| (rec + 128).next_multiple_of(4096);
        let s_q2 = align_stride(ExpertDType::Q2G64.record_bytes(hs, inter));
        let s_q3 = align_stride(ExpertDType::Q3G32.record_bytes(hs, inter));

        let mut classes = vec![0u8; layers * num_experts];
        let mut total_c = [0usize; 2];
        let mut max_layer_c = [0usize; 2];
        let mut min_layer_c = [usize::MAX; 2];
        for l in 0..layers {
            let dts = ws.layer_expert_dtypes(l).unwrap();
            let mut lc = [0usize; 2];
            for (e, &dt) in dts.iter().enumerate() {
                let c = match dt {
                    ExpertDType::Q2G64 => 0usize,
                    ExpertDType::Q3G32 => 1usize,
                    other => panic!("unexpected dtype {other:?} at layer {l} eid {e}"),
                };
                classes[l * num_experts + e] = c as u8;
                lc[c] += 1;
                total_c[c] += 1;
            }
            for c in 0..2 {
                max_layer_c[c] = max_layer_c[c].max(lc[c]);
                min_layer_c[c] = min_layer_c[c].min(lc[c]);
            }
        }
        let info = TwoPoolClassInfo {
            slot_strides: [s_q2, s_q3],
            total_experts: total_c,
            max_layer_experts: max_layer_c,
        };
        println!(
            "Model: layers={layers} experts={num_experts} topk={topk} tokens={total_tokens} docs={}",
            doc_lens.len()
        );
        println!(
            "Classes: Q2_G64={} (per-layer {}..={}, stride={} B / {:.3} MiB), Q3_G32={} (per-layer {}..={}, stride={} B / {:.3} MiB)",
            total_c[0], min_layer_c[0], max_layer_c[0], s_q2, s_q2 as f64 / 1_048_576.0,
            total_c[1], min_layer_c[1], max_layer_c[1], s_q3, s_q3 as f64 / 1_048_576.0,
        );

        // 3. Load all layerNN.eid.u8 traces
        let mut eids_by_layer: Vec<Vec<u8>> = Vec::with_capacity(layers);
        let mut accesses_by_class = [0u64; 2];
        for l in 0..layers {
            let bytes = std::fs::read(calib_dir.join(format!("layer{l:02}.eid.u8"))).unwrap();
            assert_eq!(bytes.len(), total_tokens * topk);
            for &e in &bytes {
                accesses_by_class[classes[l * num_experts + e as usize] as usize] += 1;
            }
            eids_by_layer.push(bytes);
        }
        let tot_acc = (accesses_by_class[0] + accesses_by_class[1]) as f64;
        println!(
            "Routing mass: Q2_G64={:.2}% ({}) Q3_G32={:.2}% ({}) | per-expert Q3/Q2 hotness ratio={:.2}x",
            100.0 * accesses_by_class[0] as f64 / tot_acc,
            accesses_by_class[0],
            100.0 * accesses_by_class[1] as f64 / tot_acc,
            accesses_by_class[1],
            (accesses_by_class[1] as f64 / total_c[1] as f64)
                / (accesses_by_class[0] as f64 / total_c[0] as f64),
        );
        let byte_prop = 100.0 * (total_c[1] as f64 * s_q3 as f64)
            / (total_c[0] as f64 * s_q2 as f64 + total_c[1] as f64 * s_q3 as f64);
        println!(
            "Byte-proportional Q3 share={byte_prop:.2}%, default_two_pool_large_pct={:.2}%",
            default_two_pool_large_pct(info)
        );

        // Helper: replay all documents (cold reset per doc) AND continuous stream
        let replay = |mode_label: &str, budget_bytes: usize, pct_opt: Option<f64>, single_pool: bool| {
            let mut per_doc_hits = 0u64;
            let mut per_doc_misses = 0u64;
            let mut per_doc_c_hits = [0u64; 2];
            let mut per_doc_c_miss = [0u64; 2];
            let mut per_doc_flash_bytes = 0u64;
            let mut cont_hits = 0u64;
            let mut cont_misses = 0u64;
            let mut cont_flash_bytes = 0u64;
            let mut dec = [SlotDecision::Hit(0); 8];
            let mut ebuf = [0u32; 8];

            let (slots_desc, mut cache_per_doc, mut cache_cont) = if single_pool {
                let cap = (budget_bytes / s_q3).min(layers * num_experts);
                (
                    format!("{cap:4} (1xQ3)"),
                    ExpertCachePolicy::Single(ExpertCache::new(ExpertCacheConfig::new(
                        layers, num_experts, topk, cap,
                    ))),
                    ExpertCachePolicy::Single(ExpertCache::new(ExpertCacheConfig::new(
                        layers, num_experts, topk, cap,
                    ))),
                )
            } else {
                let plan = plan_two_pool_budget(
                    info,
                    budget_bytes,
                    256 * 1024 * 1024,
                    topk,
                    4,
                    pct_opt,
                )
                .unwrap();
                let caps = plan.target_slots;
                (
                    format!("{:4} ({:4}+{:4})", caps[0] + caps[1], caps[0], caps[1]),
                    ExpertCachePolicy::TwoPool(TwoPoolExpertCache::new(
                        layers, num_experts, topk, caps, classes.clone(), 64,
                    )),
                    ExpertCachePolicy::TwoPool(TwoPoolExpertCache::new(
                        layers, num_experts, topk, caps, classes.clone(), 64,
                    )),
                )
            };

            let mut tok_off = 0usize;
            for &dlen in &doc_lens {
                match &mut cache_per_doc {
                    ExpertCachePolicy::Single(c) => c.clear(),
                    ExpertCachePolicy::TwoPool(tp) => tp.clear(),
                }
                cache_per_doc.reset_stats();
                for t in tok_off..tok_off + dlen {
                    let row_off = t * topk;
                    for l in 0..layers {
                        let row = &eids_by_layer[l][row_off..row_off + topk];
                        for k in 0..topk {
                            ebuf[k] = row[k] as u32;
                        }
                        cache_per_doc.plan_single(l, &ebuf, &mut dec).unwrap();
                        for k in 0..topk {
                            if dec[k].needs_fill() {
                                let c = classes[l * num_experts + ebuf[k] as usize] as usize;
                                per_doc_flash_bytes += if c == 0 { s_q2 } else { s_q3 } as u64;
                            }
                        }
                        cache_cont.plan_single(l, &ebuf, &mut dec).unwrap();
                        for k in 0..topk {
                            if dec[k].needs_fill() {
                                let c = classes[l * num_experts + ebuf[k] as usize] as usize;
                                cont_flash_bytes += if c == 0 { s_q2 } else { s_q3 } as u64;
                            }
                        }
                    }
                }
                let st = cache_per_doc.stats();
                per_doc_hits += st.hits;
                per_doc_misses += st.misses;
                if let Some(cs) = cache_per_doc.class_stats() {
                    for c in 0..2 {
                        per_doc_c_hits[c] += cs[c].hits;
                        per_doc_c_miss[c] += cs[c].misses;
                    }
                }
                tok_off += dlen;
            }
            let st_cont = cache_cont.stats();
            cont_hits += st_cont.hits;
            cont_misses += st_cont.misses;

            let hr_doc = 100.0 * per_doc_hits as f64 / (per_doc_hits + per_doc_misses) as f64;
            let hr_cont = 100.0 * cont_hits as f64 / (cont_hits + cont_misses) as f64;
            let mb_tok_doc = per_doc_flash_bytes as f64 / (1_048_576.0 * total_tokens as f64);
            let mb_tok_cont = cont_flash_bytes as f64 / (1_048_576.0 * total_tokens as f64);
            let hr_c0 = if per_doc_c_hits[0] + per_doc_c_miss[0] > 0 {
                100.0 * per_doc_c_hits[0] as f64 / (per_doc_c_hits[0] + per_doc_c_miss[0]) as f64
            } else {
                0.0
            };
            let hr_c1 = if per_doc_c_hits[1] + per_doc_c_miss[1] > 0 {
                100.0 * per_doc_c_hits[1] as f64 / (per_doc_c_hits[1] + per_doc_c_miss[1]) as f64
            } else {
                0.0
            };
            println!(
                "  {mode_label:<18} | {slots_desc:<17} | doc={hr_doc:6.2}% (Q2={hr_c0:5.2}% Q3={hr_c1:5.2}%) {mb_tok_doc:5.2} MiB/tok | cont={hr_cont:6.2}% {mb_tok_cont:5.2} MiB/tok"
            );
        };

        for &gib in &[1.5f64, 2.0, 2.25] {
            let budget = (gib * 1024.0 * 1024.0 * 1024.0) as usize;
            println!("\n=== Budget {gib:.2} GiB ({:.1} MiB) ===", budget as f64 / 1_048_576.0);
            replay("single-1.32MiB", budget, None, true);
            replay("two-pool default", budget, None, false);
            for &pct in &[15.0, 20.0, 25.0, 28.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0] {
                replay(&format!("two-pool Q3={pct:4.1}%"), budget, Some(pct), false);
            }
        }
    }
}
