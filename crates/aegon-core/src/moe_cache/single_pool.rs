use super::*;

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
    protected_for_layer: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SegmentList {
    head: u32,
    tail: u32,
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

enum KeyIndex {
    Direct {
        table: Vec<u32>,
        num_experts: usize,
    },
    Hashed {
        entries: Vec<(u64, u32)>,
        mask: usize,
    },
}

impl KeyIndex {
    fn new(num_layers: usize, num_experts: usize, capacity: usize) -> Self {
        if let Some(total) = num_layers.checked_mul(num_experts)
            && total > 0 && total <= DIRECT_KEY_LIMIT
        {
            return Self::Direct {
                table: vec![NONE_IDX; total],
                num_experts,
            };
        }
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

enum FreqTable {
    Exact {
        counts: Vec<u8>,
        num_experts: usize,
        ops: usize,
        decay_period: usize,
    },
    Sketch {
        rows: Vec<u8>,
        mask: usize,
        width: usize,
        ops: usize,
        decay_period: usize,
    },
}

impl FreqTable {
    fn new(num_layers: usize, num_experts: usize, capacity: usize) -> Self {
        let decay_period = capacity.saturating_mul(16).max(1024);
        if let Some(total) = num_layers.checked_mul(num_experts)
            && total > 0 && total <= DIRECT_KEY_LIMIT
        {
            return Self::Exact {
                counts: vec![0u8; total],
                num_experts,
                ops: 0,
                decay_period,
            };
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
            let frac_prob = cap / 8;
            frac_prob.max(min_prob).min(cap)
        };
        let prot_cap = cap.saturating_sub(prob_cap);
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

    pub fn empty_slots(&self) -> Vec<(u8, usize)> {
        let mut out = Vec::with_capacity(self.free.len);
        for (idx, s) in self.slots.iter().enumerate() {
            if s.state == SlotState::Empty {
                out.push((0, idx));
            }
        }
        out
    }

    pub fn install_prewarmed_slot(&mut self, slot: usize, key: ExpertKey) -> bool {
        if slot >= self.capacity
            || (key.layer as usize) >= self.num_layers
            || (key.expert as usize) >= self.num_experts
        {
            return false;
        }
        if self.slots[slot].state != SlotState::Empty {
            return false;
        }
        if self.key_index.get(key).is_some() {
            return false;
        }
        self.unlink(slot);
        let s = &mut self.slots[slot];
        s.key = key;
        s.state = SlotState::Ready;
        s.pin_epoch = 0;
        s.prefetched_unused = false;
        s.protected_for_layer = NONE_IDX;
        self.key_index.insert(key, slot);
        self.push_back(Segment::Probation, slot);
        true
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

    #[inline]
    pub fn last_evictions(&self) -> &[EvictedSlot] {
        &self.last_evictions
    }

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

    #[inline]
    pub fn peek(&self, layer: usize, expert: u32) -> Option<(usize, SlotState)> {
        if layer >= self.num_layers || (expert as usize) >= self.num_experts {
            return None;
        }
        let key = ExpertKey::new(layer, expert);
        self.key_index.get(key).map(|s| (s, self.slots[s].state))
    }

    pub(super) fn check_single_capacity(&self, layer: usize, experts: &[u32]) -> Result<(), CacheError> {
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

        self.check_single_capacity(layer, experts)?;

        trace('S', layer, experts.iter().copied());
        self.last_evictions.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
        }
        let cur_epoch = self.epoch;

        let mut summary = SinglePlanSummary::default();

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
                out[i] = SlotDecision::Miss(usize::MAX);
            }
        }

        for (i, &eid) in experts.iter().enumerate() {
            if !matches!(out[i], SlotDecision::Miss(usize::MAX)) {
                continue;
            }
            let key = ExpertKey::new(layer, eid);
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

    pub(super) fn build_grouped_csr(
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

    pub(super) fn check_grouped_csr_capacity(&self, layer: usize, plan: &GroupedPlan) -> Result<(), CacheError> {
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

    pub(super) fn commit_grouped_csr(&mut self, layer: usize, plan: &mut GroupedPlan) {
        self.last_evictions.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
        }
        let cur_epoch = self.epoch;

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

        if let Err(e) = self.check_grouped_csr_capacity(layer, plan) {
            plan.groups.clear();
            plan.tokens.clear();
            plan.weights.clear();
            return Err(e);
        }

        self.commit_grouped_csr(layer, plan);
        Ok(())
    }

    pub fn prefetch_reserve(&mut self, layer: usize, expert: u32) -> Option<usize> {
        self.prefetch_reserve_with_eviction(layer, expert)
            .map(|(slot, _)| slot)
    }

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

        let slot = if self.free.len > 0 {
            self.pop_free()
        } else {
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

    pub fn prefetch_complete(&mut self, slot: usize) {
        if slot >= self.capacity {
            return;
        }
        if self.slots[slot].state == SlotState::Prefetching {
            self.slots[slot].state = SlotState::Ready;
            self.inflight_prefetches = self.inflight_prefetches.saturating_sub(1);
        }
    }

    pub fn prefetch_cancel(&mut self, slot: usize) {
        self.prefetch_cancel_inner(slot, false);
    }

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

    fn touch_hit(&mut self, slot: usize, key: ExpertKey, cur_epoch: u64) {
        let f = self.freq.increment(key);
        self.slots[slot].pin_epoch = cur_epoch;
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
                    let ptail = self.protected.tail as usize;
                    let ptail_freq = self.freq.estimate(self.slots[ptail].key);
                    if f >= ptail_freq {
                        self.unlink(ptail);
                        self.push_front(Segment::Probation, ptail);
                        self.unlink(slot);
                        self.push_front(Segment::Protected, slot);
                        self.stats.promotions += 1;
                    } else {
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
    fn push_back(&mut self, seg: Segment, idx: usize) {
        let old_tail = self.list_mut(seg).tail;
        let idx_u32 = idx as u32;
        self.slots[idx].segment = seg;
        self.slots[idx].prev = old_tail;
        self.slots[idx].next = NONE_IDX;
        if old_tail != NONE_IDX {
            self.slots[old_tail as usize].next = idx_u32;
        } else {
            self.list_mut(seg).head = idx_u32;
        }
        self.list_mut(seg).tail = idx_u32;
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
