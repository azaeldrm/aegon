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
}

/// Aggregate counts returned by `ExpertCache::plan_single`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SinglePlanSummary {
    pub hits: usize,
    pub prefetch_pending: usize,
    pub misses: usize,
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
    stats: CacheStats,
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
            stats: CacheStats::default(),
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
        let cap = self.capacity;
        for (i, s) in self.slots.iter_mut().enumerate() {
            s.state = SlotState::Empty;
            s.segment = Segment::Free;
            s.prev = if i == 0 { NONE_IDX } else { (i - 1) as u32 };
            s.next = if i + 1 == cap { NONE_IDX } else { (i + 1) as u32 };
            s.pin_epoch = 0;
            s.prefetched_unused = false;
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

        self.capacity = new_capacity;
        self.prob_cap = prob_cap;
        self.prot_cap = prot_cap;
        self.probation = SegmentList::empty();
        self.protected = SegmentList::empty();
        self.free = SegmentList::empty();
        self.inflight_prefetches = 0;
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
            return Ok(SinglePlanSummary::default());
        }

        // Pre-flight capacity check so errors leave cache state untouched.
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

        trace('S', layer, experts.iter().copied());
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
            return Ok(());
        }

        trace('G', layer, assignments.iter().map(|a| a.expert));

        // Build CSR groups: O(N) counting sort when num_experts <= DIRECT_KEY_LIMIT,
        // else sort-by-expert fallback using reusable scratch.
        if self.num_experts <= DIRECT_KEY_LIMIT {
            if plan.eid_to_grp.len() < self.num_experts {
                plan.eid_to_grp.resize(self.num_experts, NONE_IDX);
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
            // O(unique) cleanup of eid_to_grp.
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

        // Pre-flight capacity check so InsufficientCapacity never leaves partial mutations.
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
            plan.groups.clear();
            plan.tokens.clear();
            plan.weights.clear();
            return Err(CacheError::InsufficientCapacity {
                needed_misses: n_miss,
                available_evictable,
                capacity: self.capacity,
                inflight_prefetches: self.inflight_prefetches,
            });
        }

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
        if layer >= self.num_layers || (expert as usize) >= self.num_experts || self.capacity == 0 {
            return None;
        }
        trace('P', layer, std::iter::once(expert));
        let key = ExpertKey::new(layer, expert);
        if self.key_index.get(key).is_some() {
            return None;
        }

        // Only allocate from Free or Probation; NEVER evict Protected hot entries.
        let slot = if self.free.len > 0 {
            self.pop_free()
        } else {
            // Skip slots pinned to the currently active epoch (so L+1 prefetch never
            // clobbers a slot that layer L is still reading!) and skip in-flight prefetches.
            self.find_victim_in_segment(Segment::Probation, self.epoch)?
        };

        if self.slots[slot].state != SlotState::Empty {
            self.evict_occupied_slot(slot);
        }

        let s = &mut self.slots[slot];
        s.key = key;
        s.state = SlotState::Prefetching;
        s.pin_epoch = 0;
        s.prefetched_unused = true;
        self.key_index.insert(key, slot);
        self.push_front(Segment::Probation, slot);
        self.inflight_prefetches += 1;
        self.stats.prefetch_issued += 1;
        Some(slot)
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
        if slot >= self.capacity {
            return;
        }
        if self.slots[slot].state != SlotState::Prefetching {
            return;
        }
        let key = self.slots[slot].key;
        self.key_index.remove(key);
        self.unlink(slot);
        let was_unused = self.slots[slot].prefetched_unused;
        let s = &mut self.slots[slot];
        s.state = SlotState::Empty;
        s.pin_epoch = 0;
        s.prefetched_unused = false;
        self.push_front(Segment::Free, slot);
        self.inflight_prefetches = self.inflight_prefetches.saturating_sub(1);
        if was_unused {
            self.stats.prefetch_wasted += 1;
        }
    }

    // -----------------------------------------------------------------------
    // Internal SLRU + frequency helpers
    // -----------------------------------------------------------------------

    fn touch_hit(&mut self, slot: usize, key: ExpertKey, cur_epoch: u64) {
        let f = self.freq.increment(key);
        self.slots[slot].pin_epoch = cur_epoch;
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

        let slot = if self.free.len > 0 {
            self.pop_free()
        } else if let Some(v) = self.find_victim_in_segment(Segment::Probation, cur_epoch) {
            v
        } else {
            self.find_victim_in_segment(Segment::Protected, cur_epoch)?
        };

        if self.slots[slot].state != SlotState::Empty {
            self.evict_occupied_slot(slot);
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

    fn evict_occupied_slot(&mut self, slot: usize) {
        let old_key = self.slots[slot].key;
        self.key_index.remove(old_key);
        if self.slots[slot].prefetched_unused {
            self.stats.prefetch_wasted += 1;
            self.slots[slot].prefetched_unused = false;
        }
        self.stats.evictions += 1;
        self.unlink(slot);
        self.slots[slot].state = SlotState::Empty;
    }

    /// Scan from LRU tail of `seg` for an unpinned `Ready` slot, comparing up to
    /// `VICTIM_SCAN_WINDOW` eligible candidates and returning the lowest-frequency one.
    fn find_victim_in_segment(&self, seg: Segment, cur_epoch: u64) -> Option<usize> {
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
            if node.state == SlotState::Ready && node.pin_epoch != cur_epoch {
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
// Memory budget & slab-count sizing helpers
// ---------------------------------------------------------------------------

/// Slab allocation plan returned by `plan_slabs` / `plan_slabs_for_budget`.
///
/// Backends loop `0..plan.max_slabs`, allocating `plan.slab_bytes` per slab and breaking
/// gracefully on the first allocation failure; if fewer than 16 slots succeeded, they fall
/// back to a single `plan.fallback_bytes` slab (`plan.fallback_slots` slots).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabPlan {
    pub budget_bytes: usize,
    pub slot_bytes: usize,
    pub slab_bytes: usize,
    pub slots_per_slab: usize,
    pub max_slabs: usize,
    pub fallback_slots: usize,
    pub fallback_bytes: usize,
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

/// Compute the automatic expert-cache byte budget from `(mem_total_bytes, mem_available_bytes)`.
///
/// # Formula
/// - `headroom = clamp(mem_total / 8, 1 GiB, 2 GiB)` — preserves OS / Android `lmkd` / GPU
///   driver headroom so slab allocation never triggers OOM kills.
/// - `avail_budget = mem_available.saturating_sub(headroom)`
/// - `total_cap    = mem_total * 65 / 100` (~7.4 GiB on 12 GB, ~9.9 GiB on 16 GB phones)
/// - `raw_budget   = min(avail_budget, total_cap, AUTO_CACHE_MAX_BYTES (12 GiB))`
/// - Floored at `64 * slot_bytes` (minimum usable cache when `slot_bytes > 0`).
///
/// Examples:
/// - 12 GB phone (`MemTotal = 11.4 GiB`, `MemAvailable = 6.8 GiB`): `headroom = 1.425 GiB`,
///   `avail_budget = 5.375 GiB`, `total_cap = 5.47 GiB` -> **`~5.38 GiB`**.
/// - 8 GB phone (`MemTotal = 7.5 GiB`, `MemAvailable = 4.5 GiB`): `headroom = 1.0 GiB`,
///   `avail_budget = 3.5 GiB`, `total_cap = 3.6 GiB` -> **`3.5 GiB`**.
/// - 125 GB desktop (`MemTotal = 125 GiB`, `MemAvailable = 90 GiB`): capped at **`8 GiB`**.
pub fn auto_budget_bytes_for_mem(
    mem_total_bytes: u64,
    mem_available_bytes: u64,
    slot_bytes: usize,
) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    let headroom = (mem_total_bytes / 8).clamp(GIB, 2 * GIB);
    let avail_budget = mem_available_bytes.saturating_sub(headroom);
    let total_cap = (mem_total_bytes / 100).saturating_mul(65);
    let raw = avail_budget
        .min(total_cap)
        .min(AUTO_CACHE_MAX_BYTES as u64);
    let min_floor = (slot_bytes as u64).saturating_mul(64);
    let capped = raw.max(min_floor).min(usize::MAX as u64);
    capped as usize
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
        FALLBACK_CACHE_BYTES.max(slot_bytes.saturating_mul(64))
    }
}

fn read_env_mb(var: &str) -> Option<usize> {
    std::env::var(var)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<usize>().ok())
}

/// Compute slab geometry for an explicit `budget_bytes`, `slot_bytes` (aligned stride per slot),
/// and backend-specific `max_slab_bytes` (e.g., 112 MiB on Vulkan/Adreno, 256 MiB on Hexagon).
pub fn plan_slabs_for_budget(
    budget_bytes: usize,
    slot_bytes: usize,
    max_slab_bytes: usize,
) -> SlabPlan {
    assert!(slot_bytes > 0, "slot_bytes must be > 0");
    let slots_per_slab = (max_slab_bytes / slot_bytes).max(1);
    let slab_bytes = slots_per_slab * slot_bytes;
    let max_slabs = (budget_bytes / slab_bytes).max(1);
    let fallback_slots = 64usize.min(slots_per_slab.max(16));
    let fallback_bytes = fallback_slots * slot_bytes;
    SlabPlan {
        budget_bytes,
        slot_bytes,
        slab_bytes,
        slots_per_slab,
        max_slabs,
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
        // 12 GB phone: ~11.4 GiB total, ~6.8 GiB avail -> ~5.37 GiB budget
        let b_12g = auto_budget_bytes_for_mem(total, avail, slot_bytes);
        assert!(
            b_12g >= (5 * GIB) as usize && b_12g <= (5600 * 1024 * 1024),
            "expected 5.0–5.5 GiB on 12 GB phone, got {:.2} GiB",
            b_12g as f64 / GIB as f64
        );

        // 125 GB server -> capped at AUTO_CACHE_MAX_BYTES (8 GiB)
        let b_125g = auto_budget_bytes_for_mem(125 * GIB, 90 * GIB, slot_bytes);
        assert_eq!(b_125g, AUTO_CACHE_MAX_BYTES);

        // Slab plan for Vulkan 112 MiB slabs
        let plan = plan_slabs_for_budget(b_12g, slot_bytes, 112 * 1024 * 1024);
        assert!(plan.slots_per_slab >= 100);
        assert_eq!(plan.slab_bytes, plan.slots_per_slab * slot_bytes);
        assert!(plan.max_slabs >= 45);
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
}
