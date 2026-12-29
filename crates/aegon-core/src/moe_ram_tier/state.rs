use super::*;

pub(super) enum T2KeyIndex {
    Direct {
        table: Vec<u32>,
        num_experts: usize,
    },
    Hashed {
        map: HashMap<u64, u32>,
    },
}

impl T2KeyIndex {
    pub(super) fn new(num_layers: usize, num_experts: usize) -> Self {
        if let Some(total) = num_layers.checked_mul(num_experts)
            && total > 0
            && total <= DIRECT_KEY_LIMIT
        {
            return Self::Direct {
                table: vec![NONE_IDX; total],
                num_experts,
            };
        }
        Self::Hashed {
            map: HashMap::new(),
        }
    }

    #[inline]
    pub(super) fn get(&self, key: ExpertKey) -> Option<usize> {
        match self {
            Self::Direct { table, num_experts } => {
                let idx = (key.layer as usize) * (*num_experts) + (key.expert as usize);
                let s = table[idx];
                if s == NONE_IDX { None } else { Some(s as usize) }
            }
            Self::Hashed { map } => map.get(&key.to_u64()).map(|&s| s as usize),
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, key: ExpertKey, slot: usize) {
        let sv = slot as u32;
        match self {
            Self::Direct { table, num_experts } => {
                let idx = (key.layer as usize) * (*num_experts) + (key.expert as usize);
                table[idx] = sv;
            }
            Self::Hashed { map } => {
                map.insert(key.to_u64(), sv);
            }
        }
    }

    #[inline]
    pub(super) fn remove(&mut self, key: ExpertKey) {
        match self {
            Self::Direct { table, num_experts } => {
                let idx = (key.layer as usize) * (*num_experts) + (key.expert as usize);
                table[idx] = NONE_IDX;
            }
            Self::Hashed { map } => {
                map.remove(&key.to_u64());
            }
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Direct { table, .. } => table.fill(NONE_IDX),
            Self::Hashed { map } => map.clear(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum T2SlotState {
    Unmapped,
    Free,
    Occupied,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct T2SlotNode {
    pub(super) key: ExpertKey,
    pub(super) payload_len: u32,
    pub(super) freq: u8,
    pub(super) class: u8,
    state: T2SlotState,
    prev: u32,
    next: u32,
    pub(super) protected_for_layer: u32,
}

impl T2SlotNode {
    const fn unmapped() -> Self {
        Self {
            key: ExpertKey { layer: 0, expert: 0 },
            payload_len: 0,
            freq: 0,
            class: 0,
            state: T2SlotState::Unmapped,
            prev: NONE_IDX,
            next: NONE_IDX,
            protected_for_layer: NONE_IDX,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SlotList {
    head: u32,
    tail: u32,
    pub(super) len: usize,
}

impl SlotList {
    pub(super) const fn empty() -> Self {
        Self {
            head: NONE_IDX,
            tail: NONE_IDX,
            len: 0,
        }
    }
}

pub(super) struct AnonChunk {
    ptr: *mut u8,
    byte_len: usize,
    class: u8,
    pub(super) occupied: usize,
    pub(super) protected: usize,
    pub(super) last_touch_seq: u64,
}

// SAFETY: AnonChunk pointers are exclusively accessed while holding `MoeRamTier::state`'s Mutex.
unsafe impl Send for AnonChunk {}

#[inline]
pub(super) const fn class_for_len(
    payload_len: usize,
    num_classes: usize,
    class_strides: &[usize; MAX_T2_CLASSES],
) -> Option<usize> {
    if payload_len == 0 || num_classes == 0 {
        return None;
    }
    let limit = if num_classes <= MAX_T2_CLASSES {
        num_classes
    } else {
        MAX_T2_CLASSES
    };
    let mut c = 0usize;
    while c < limit {
        if payload_len <= class_strides[c] {
            return Some(c);
        }
        c += 1;
    }
    None
}

pub(super) struct RamTierState {
    pub(super) chunks: Vec<Option<AnonChunk>>,
    pub(super) chunks_by_class: [usize; MAX_T2_CLASSES],
    pub(super) slots: Vec<T2SlotNode>,
    free: [SlotList; MAX_T2_CLASSES],
    pub(super) lru: [SlotList; MAX_T2_CLASSES],
    pub(super) key_index: T2KeyIndex,
    pub(super) pred_protected_slots: Vec<usize>,
    max_pred_protected: usize,
    pub(super) touch_seq: u64,
    pub(super) bytes_resident: u64,
    pub(super) peak_bytes_resident: u64,
    pub(super) chunks_resident: usize,
    pub(super) chunks_allocated: u64,
    pub(super) chunks_freed_pressure: u64,
    pub(super) chunks_freed_trim: u64,
    pub(super) bytes_freed_pressure: u64,
    pub(super) bytes_freed_trim: u64,
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) demotions: u64,
    pub(super) evictions: u64,
}

impl RamTierState {
    pub(super) fn new(
        num_layers: usize,
        num_experts: usize,
        max_chunks: usize,
        max_slots_per_chunk: usize,
    ) -> Self {
        let total_slots = max_chunks.saturating_mul(max_slots_per_chunk);
        let max_pred_protected = if total_slots <= 1 {
            0
        } else {
            (total_slots / 4).clamp(1, 128)
        };
        Self {
            chunks: (0..max_chunks).map(|_| None).collect(),
            chunks_by_class: [0; MAX_T2_CLASSES],
            slots: vec![T2SlotNode::unmapped(); total_slots],
            free: [SlotList::empty(); MAX_T2_CLASSES],
            lru: [SlotList::empty(); MAX_T2_CLASSES],
            key_index: T2KeyIndex::new(num_layers, num_experts),
            pred_protected_slots: Vec::with_capacity(max_pred_protected),
            max_pred_protected,
            touch_seq: 0,
            bytes_resident: 0,
            peak_bytes_resident: 0,
            chunks_resident: 0,
            chunks_allocated: 0,
            chunks_freed_pressure: 0,
            chunks_freed_trim: 0,
            bytes_freed_pressure: 0,
            bytes_freed_trim: 0,
            hits: 0,
            misses: 0,
            demotions: 0,
            evictions: 0,
        }
    }

    #[inline]
    fn resident_slots(
        &self,
        num_classes: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
    ) -> usize {
        let mut total = 0usize;
        for c in 0..num_classes {
            total = total.saturating_add(self.chunks_by_class[c].saturating_mul(slots_per_chunk[c]));
        }
        total
    }

    #[inline]
    pub(super) fn set_pred_protected(
        &mut self,
        slot: usize,
        layer: usize,
        max_slots_per_chunk: usize,
        num_classes: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
    ) -> bool {
        if self.slots[slot].protected_for_layer != NONE_IDX {
            self.slots[slot].protected_for_layer = layer as u32;
            return true;
        }
        let resident_slots = self.resident_slots(num_classes, slots_per_chunk);
        let dyn_cap = self
            .max_pred_protected
            .min(resident_slots.saturating_sub(1));
        if dyn_cap == 0 || self.pred_protected_slots.len() >= dyn_cap {
            return false;
        }
        self.slots[slot].protected_for_layer = layer as u32;
        self.pred_protected_slots.push(slot);
        if let Some(c) = self.chunks[slot / max_slots_per_chunk].as_mut() {
            c.protected += 1;
        }
        true
    }

    #[inline]
    pub(super) fn clear_pred_protected(&mut self, slot: usize, max_slots_per_chunk: usize) {
        if self.slots[slot].protected_for_layer != NONE_IDX {
            self.slots[slot].protected_for_layer = NONE_IDX;
            if let Some(pos) = self.pred_protected_slots.iter().position(|&s| s == slot) {
                self.pred_protected_slots.swap_remove(pos);
            }
            if let Some(c) = self.chunks[slot / max_slots_per_chunk].as_mut() {
                c.protected = c.protected.saturating_sub(1);
            }
        }
    }

    #[inline]
    fn list_mut(&mut self, state: T2SlotState, cls: usize) -> &mut SlotList {
        match state {
            T2SlotState::Free => &mut self.free[cls],
            T2SlotState::Occupied => &mut self.lru[cls],
            T2SlotState::Unmapped => unreachable!("Unmapped slots are not in any list"),
        }
    }

    #[inline]
    fn unlink(&mut self, idx: usize) {
        let st = self.slots[idx].state;
        let cls = self.slots[idx].class as usize;
        let prev = self.slots[idx].prev;
        let next = self.slots[idx].next;
        if prev != NONE_IDX {
            self.slots[prev as usize].next = next;
        } else {
            self.list_mut(st, cls).head = next;
        }
        if next != NONE_IDX {
            self.slots[next as usize].prev = prev;
        } else {
            self.list_mut(st, cls).tail = prev;
        }
        self.list_mut(st, cls).len -= 1;
        self.slots[idx].prev = NONE_IDX;
        self.slots[idx].next = NONE_IDX;
    }

    #[inline]
    pub(super) fn push_front(&mut self, st: T2SlotState, cls: usize, idx: usize) {
        let old_head = self.list_mut(st, cls).head;
        let idx_u32 = idx as u32;
        self.slots[idx].state = st;
        self.slots[idx].class = cls as u8;
        self.slots[idx].prev = NONE_IDX;
        self.slots[idx].next = old_head;
        if old_head != NONE_IDX {
            self.slots[old_head as usize].prev = idx_u32;
        } else {
            self.list_mut(st, cls).tail = idx_u32;
        }
        self.list_mut(st, cls).head = idx_u32;
        self.list_mut(st, cls).len += 1;
    }

    #[inline]
    pub(super) fn push_back(&mut self, st: T2SlotState, cls: usize, idx: usize) {
        let old_tail = self.list_mut(st, cls).tail;
        let idx_u32 = idx as u32;
        self.slots[idx].state = st;
        self.slots[idx].class = cls as u8;
        self.slots[idx].prev = old_tail;
        self.slots[idx].next = NONE_IDX;
        if old_tail != NONE_IDX {
            self.slots[old_tail as usize].next = idx_u32;
        } else {
            self.list_mut(st, cls).head = idx_u32;
        }
        self.list_mut(st, cls).tail = idx_u32;
        self.list_mut(st, cls).len += 1;
    }

    #[inline]
    pub(super) fn has_free_slot(&self, cls: usize) -> bool {
        self.free[cls].head != NONE_IDX
    }

    #[inline]
    pub(super) fn has_empty_chunk_other_than(&self, exclude_cls: usize) -> bool {
        self.find_empty_chunk_other_than(exclude_cls).is_some()
    }

    #[inline]
    pub(super) fn move_to_front_lru(&mut self, idx: usize) {
        let cls = self.slots[idx].class as usize;
        if self.lru[cls].head == idx as u32 {
            return;
        }
        self.unlink(idx);
        self.push_front(T2SlotState::Occupied, cls, idx);
    }

    #[inline]
    pub(super) fn pop_free(&mut self, cls: usize) -> Option<usize> {
        if self.free[cls].head == NONE_IDX {
            return None;
        }
        let idx = self.free[cls].head as usize;
        self.unlink(idx);
        Some(idx)
    }

    #[inline]
    pub(super) fn slot_ptr(
        &self,
        slot_idx: usize,
        max_slots_per_chunk: usize,
        class_strides: &[usize; MAX_T2_CLASSES],
    ) -> *mut u8 {
        let chunk_idx = slot_idx / max_slots_per_chunk;
        let local = slot_idx % max_slots_per_chunk;
        let chunk = self.chunks[chunk_idx]
            .as_ref()
            .expect("slot belongs to a mapped chunk");
        let stride = class_strides[chunk.class as usize];
        unsafe { chunk.ptr.add(local * stride) }
    }

    pub(super) fn find_lru_victim(&self, cls: usize) -> Option<usize> {
        if let Some(s) = self.find_lru_victim_inner(cls, false) {
            return Some(s);
        }
        self.find_lru_victim_inner(cls, true)
    }

    fn find_lru_victim_inner(&self, cls: usize, allow_protected: bool) -> Option<usize> {
        let mut cur = self.lru[cls].tail;
        let mut best_slot: Option<usize> = None;
        let mut best_freq = u8::MAX;
        let mut seen = 0usize;
        while cur != NONE_IDX {
            let idx = cur as usize;
            let node = &self.slots[idx];
            if allow_protected || node.protected_for_layer == NONE_IDX {
                let f = node.freq;
                if best_slot.is_none() || f < best_freq {
                    best_slot = Some(idx);
                    best_freq = f;
                    if f == 0 {
                        break;
                    }
                }
                seen += 1;
                if seen >= VICTIM_SCAN_WINDOW {
                    break;
                }
            }
            cur = node.prev;
        }
        best_slot
    }

    fn find_empty_chunk_other_than(&self, exclude_cls: usize) -> Option<usize> {
        self.chunks.iter().position(|c_opt| {
            c_opt.as_ref().is_some_and(|c| {
                c.class as usize != exclude_cls && c.occupied == 0 && c.protected == 0
            })
        })
    }

    fn reassign_empty_chunk(
        &mut self,
        chunk_idx: usize,
        new_cls: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
    ) {
        let old_cls = self.chunks[chunk_idx]
            .as_ref()
            .expect("chunk must be resident")
            .class as usize;
        debug_assert_ne!(old_cls, new_cls);
        debug_assert_eq!(self.chunks[chunk_idx].as_ref().unwrap().occupied, 0);

        let base = chunk_idx * max_slots_per_chunk;
        for local in 0..slots_per_chunk[old_cls] {
            let slot_idx = base + local;
            if self.slots[slot_idx].state == T2SlotState::Free {
                self.unlink(slot_idx);
                self.slots[slot_idx] = T2SlotNode::unmapped();
            }
        }
        self.chunks_by_class[old_cls] = self.chunks_by_class[old_cls].saturating_sub(1);
        self.touch_seq = self.touch_seq.wrapping_add(1);
        let seq = self.touch_seq;
        if let Some(c) = self.chunks[chunk_idx].as_mut() {
            c.class = new_cls as u8;
            c.occupied = 0;
            c.protected = 0;
            c.last_touch_seq = seq;
        }
        self.chunks_by_class[new_cls] += 1;
        for local in (0..slots_per_chunk[new_cls]).rev() {
            let slot_idx = base + local;
            self.slots[slot_idx] = T2SlotNode::unmapped();
            self.push_front(T2SlotState::Free, new_cls, slot_idx);
        }
    }

    fn reclaim_coldest_chunk_for_class(
        &mut self,
        to_cls: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
    ) -> bool {
        let mut best: Option<(usize, usize, bool, bool, u64)> = None;
        for (idx, c_opt) in self.chunks.iter().enumerate() {
            let Some(c) = c_opt else { continue };
            let c_cls = c.class as usize;
            if c_cls == to_cls {
                continue;
            }
            let is_empty = c.occupied == 0;
            let no_prot = c.protected == 0;
            let replace = match best {
                None => true,
                Some((_, _, b_empty, b_no_prot, b_seq)) => {
                    (is_empty && !b_empty)
                        || (is_empty == b_empty && no_prot && !b_no_prot)
                        || (is_empty == b_empty && no_prot == b_no_prot && c.last_touch_seq < b_seq)
                }
            };
            if replace {
                best = Some((idx, c_cls, is_empty, no_prot, c.last_touch_seq));
            }
        }
        let Some((chunk_idx, from_cls, _, _, _)) = best else {
            return false;
        };

        let base = chunk_idx * max_slots_per_chunk;
        for local in 0..slots_per_chunk[from_cls] {
            let slot_idx = base + local;
            match self.slots[slot_idx].state {
                T2SlotState::Occupied => {
                    let k = self.slots[slot_idx].key;
                    self.key_index.remove(k);
                    self.clear_pred_protected(slot_idx, max_slots_per_chunk);
                    self.unlink(slot_idx);
                    self.slots[slot_idx] = T2SlotNode::unmapped();
                    self.evictions += 1;
                }
                T2SlotState::Free => {
                    self.unlink(slot_idx);
                    self.slots[slot_idx] = T2SlotNode::unmapped();
                }
                T2SlotState::Unmapped => {}
            }
        }
        self.chunks_by_class[from_cls] = self.chunks_by_class[from_cls].saturating_sub(1);
        self.touch_seq = self.touch_seq.wrapping_add(1);
        let seq = self.touch_seq;
        if let Some(c) = self.chunks[chunk_idx].as_mut() {
            c.class = to_cls as u8;
            c.occupied = 0;
            c.protected = 0;
            c.last_touch_seq = seq;
        }
        self.chunks_by_class[to_cls] += 1;
        for local in (0..slots_per_chunk[to_cls]).rev() {
            let slot_idx = base + local;
            self.slots[slot_idx] = T2SlotNode::unmapped();
            self.push_front(T2SlotState::Free, to_cls, slot_idx);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn try_grow_chunk(
        &mut self,
        cfg: &RamTierConfig,
        effective_max_bytes: u64,
        chunk_mmap_bytes: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
        cls: usize,
        mem_reader: &(dyn Fn() -> Option<(u64, u64)> + Send + Sync),
    ) -> bool {
        if self.bytes_resident.saturating_add(chunk_mmap_bytes as u64) > effective_max_bytes {
            return false;
        }
        let Some(chunk_idx) = self.chunks.iter().position(|c| c.is_none()) else {
            return false;
        };
        if let Some((_, mem_avail)) = mem_reader() {
            let needed = cfg.reserve_bytes.saturating_add(chunk_mmap_bytes as u64);
            if mem_avail < needed {
                return false;
            }
        }
        let Some(ptr) = unix_anon::alloc_anon(chunk_mmap_bytes) else {
            return false;
        };
        self.touch_seq = self.touch_seq.wrapping_add(1);
        let seq = self.touch_seq;
        self.chunks[chunk_idx] = Some(AnonChunk {
            ptr,
            byte_len: chunk_mmap_bytes,
            class: cls as u8,
            occupied: 0,
            protected: 0,
            last_touch_seq: seq,
        });
        let base = chunk_idx * max_slots_per_chunk;
        for local in (0..slots_per_chunk[cls]).rev() {
            let slot_idx = base + local;
            self.slots[slot_idx] = T2SlotNode::unmapped();
            self.push_front(T2SlotState::Free, cls, slot_idx);
        }
        self.chunks_by_class[cls] += 1;
        self.chunks_resident += 1;
        self.chunks_allocated += 1;
        self.bytes_resident = self.bytes_resident.saturating_add(chunk_mmap_bytes as u64);
        if self.bytes_resident > self.peak_bytes_resident {
            self.peak_bytes_resident = self.bytes_resident;
        }
        true
    }

    pub(super) fn free_chunk(
        &mut self,
        chunk_idx: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
        is_trim: bool,
    ) -> u64 {
        let Some(chunk) = self.chunks[chunk_idx].take() else {
            return 0;
        };
        let cls = chunk.class as usize;
        let base = chunk_idx * max_slots_per_chunk;
        for local in 0..slots_per_chunk[cls] {
            let slot_idx = base + local;
            match self.slots[slot_idx].state {
                T2SlotState::Occupied => {
                    let k = self.slots[slot_idx].key;
                    self.key_index.remove(k);
                    if self.slots[slot_idx].protected_for_layer != NONE_IDX {
                        self.slots[slot_idx].protected_for_layer = NONE_IDX;
                        if let Some(pos) =
                            self.pred_protected_slots.iter().position(|&s| s == slot_idx)
                        {
                            self.pred_protected_slots.swap_remove(pos);
                        }
                    }
                    self.unlink(slot_idx);
                    self.slots[slot_idx].state = T2SlotState::Unmapped;
                    self.slots[slot_idx].payload_len = 0;
                }
                T2SlotState::Free => {
                    self.unlink(slot_idx);
                    self.slots[slot_idx].state = T2SlotState::Unmapped;
                }
                T2SlotState::Unmapped => {}
            }
        }
        let freed = chunk.byte_len as u64;
        unsafe { unix_anon::free_anon(chunk.ptr, chunk.byte_len) };
        self.chunks_by_class[cls] = self.chunks_by_class[cls].saturating_sub(1);
        self.chunks_resident = self.chunks_resident.saturating_sub(1);
        self.bytes_resident = self.bytes_resident.saturating_sub(freed);
        if is_trim {
            self.chunks_freed_trim += 1;
            self.bytes_freed_trim = self.bytes_freed_trim.saturating_add(freed);
        } else {
            self.chunks_freed_pressure += 1;
            self.bytes_freed_pressure = self.bytes_freed_pressure.saturating_add(freed);
        }
        freed
    }

    pub(super) fn pick_coldest_chunk(&self) -> Option<usize> {
        let mut best: Option<(usize, bool, bool, u64)> = None;
        for (idx, c_opt) in self.chunks.iter().enumerate() {
            let Some(c) = c_opt else { continue };
            let is_empty = c.occupied == 0;
            let no_prot = c.protected == 0;
            let replace = match best {
                None => true,
                Some((_, b_empty, b_no_prot, b_seq)) => {
                    (is_empty && !b_empty)
                        || (is_empty == b_empty && no_prot && !b_no_prot)
                        || (is_empty == b_empty && no_prot == b_no_prot && c.last_touch_seq < b_seq)
                }
            };
            if replace {
                best = Some((idx, is_empty, no_prot, c.last_touch_seq));
            }
        }
        best.map(|(idx, _, _, _)| idx)
    }

    pub(super) fn trim_all(
        &mut self,
        max_slots_per_chunk: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
    ) -> u64 {
        let mut freed = 0u64;
        for c_idx in 0..self.chunks.len() {
            if let Some(chunk) = self.chunks[c_idx].take() {
                let cls = chunk.class as usize;
                let len = chunk.byte_len as u64;
                unsafe { unix_anon::free_anon(chunk.ptr, chunk.byte_len) };
                freed = freed.saturating_add(len);
                self.chunks_freed_trim += 1;
                self.bytes_freed_trim = self.bytes_freed_trim.saturating_add(len);
                let base = c_idx * max_slots_per_chunk;
                for local in 0..slots_per_chunk[cls] {
                    self.slots[base + local] = T2SlotNode::unmapped();
                }
            }
        }
        self.key_index.clear();
        self.pred_protected_slots.clear();
        self.free = [SlotList::empty(); MAX_T2_CLASSES];
        self.lru = [SlotList::empty(); MAX_T2_CLASSES];
        self.chunks_by_class = [0; MAX_T2_CLASSES];
        self.chunks_resident = 0;
        self.bytes_resident = 0;
        freed
    }

    #[inline]
    pub(super) fn remove_slot(&mut self, slot_idx: usize, max_slots_per_chunk: usize) {
        let cls = self.slots[slot_idx].class as usize;
        self.clear_pred_protected(slot_idx, max_slots_per_chunk);
        self.unlink(slot_idx);
        self.slots[slot_idx].payload_len = 0;
        self.push_front(T2SlotState::Free, cls, slot_idx);
        if let Some(c) = self.chunks[slot_idx / max_slots_per_chunk].as_mut() {
            c.occupied = c.occupied.saturating_sub(1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn demote_locked(
        &mut self,
        cfg: &RamTierConfig,
        effective_max_bytes: u64,
        num_classes: usize,
        class_strides: &[usize; MAX_T2_CLASSES],
        chunk_mmap_bytes: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
        mem_reader: &(dyn Fn() -> Option<(u64, u64)> + Send + Sync),
        key: ExpertKey,
        src: &[u8],
        freq: u8,
    ) -> bool {
        let Some(cls) = class_for_len(src.len(), num_classes, class_strides) else {
            return false;
        };
        if (key.layer as usize) >= cfg.num_layers || (key.expert as usize) >= cfg.num_experts {
            return false;
        }
        if let Some(existing) = self.key_index.get(key) {
            if self.slots[existing].class as usize == cls {
                let dst = self.slot_ptr(existing, max_slots_per_chunk, class_strides);
                unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
                self.slots[existing].payload_len = src.len() as u32;
                self.slots[existing].freq = freq;
                self.move_to_front_lru(existing);
                self.touch_seq = self.touch_seq.wrapping_add(1);
                let seq = self.touch_seq;
                if let Some(c) = self.chunks[existing / max_slots_per_chunk].as_mut() {
                    c.last_touch_seq = seq;
                }
                self.demotions += 1;
                return true;
            }
            self.key_index.remove(key);
            self.remove_slot(existing, max_slots_per_chunk);
        }

        let slot_idx = if let Some(s) = self.pop_free(cls) {
            s
        } else if num_classes > 1
            && let Some(empty_c) = self.find_empty_chunk_other_than(cls)
        {
            self.reassign_empty_chunk(empty_c, cls, max_slots_per_chunk, slots_per_chunk);
            match self.pop_free(cls) {
                Some(s) => s,
                None => return false,
            }
        } else if self.try_grow_chunk(
            cfg,
            effective_max_bytes,
            chunk_mmap_bytes,
            max_slots_per_chunk,
            slots_per_chunk,
            cls,
            mem_reader,
        ) {
            match self.pop_free(cls) {
                Some(s) => s,
                None => return false,
            }
        } else if let Some(victim) = self.find_lru_victim(cls) {
            let old_key = self.slots[victim].key;
            self.key_index.remove(old_key);
            self.clear_pred_protected(victim, max_slots_per_chunk);
            self.unlink(victim);
            if let Some(c) = self.chunks[victim / max_slots_per_chunk].as_mut() {
                c.occupied = c.occupied.saturating_sub(1);
            }
            self.evictions += 1;
            victim
        } else if num_classes > 1
            && self.reclaim_coldest_chunk_for_class(cls, max_slots_per_chunk, slots_per_chunk)
        {
            match self.pop_free(cls) {
                Some(s) => s,
                None => return false,
            }
        } else {
            return false;
        };

        let dst = self.slot_ptr(slot_idx, max_slots_per_chunk, class_strides);
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        self.slots[slot_idx].key = key;
        self.slots[slot_idx].payload_len = src.len() as u32;
        self.slots[slot_idx].freq = freq;
        self.key_index.insert(key, slot_idx);
        self.push_front(T2SlotState::Occupied, cls, slot_idx);
        self.touch_seq = self.touch_seq.wrapping_add(1);
        let seq = self.touch_seq;
        if let Some(c) = self.chunks[slot_idx / max_slots_per_chunk].as_mut() {
            c.occupied += 1;
            c.last_touch_seq = seq;
        }
        self.demotions += 1;
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_prewarm_insert_locked(
        &mut self,
        cfg: &RamTierConfig,
        effective_max_bytes: u64,
        num_classes: usize,
        class_strides: &[usize; MAX_T2_CLASSES],
        chunk_mmap_bytes: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: &[usize; MAX_T2_CLASSES],
        mem_reader: &(dyn Fn() -> Option<(u64, u64)> + Send + Sync),
        key: ExpertKey,
        src: &[u8],
    ) -> PrewarmInsertOutcome {
        let Some(cls) = class_for_len(src.len(), num_classes, class_strides) else {
            return PrewarmInsertOutcome::UnsupportedSize;
        };
        if (key.layer as usize) >= cfg.num_layers || (key.expert as usize) >= cfg.num_experts {
            return PrewarmInsertOutcome::UnsupportedSize;
        }
        if self.key_index.get(key).is_some() {
            return PrewarmInsertOutcome::AlreadyPresent;
        }
        if effective_max_bytes == 0 || self.bytes_resident > effective_max_bytes {
            return PrewarmInsertOutcome::CapReached;
        }
        let sys_mem = mem_reader();
        if let Some((_, mem_avail)) = sys_mem
            && mem_avail < cfg.reserve_bytes
        {
            return PrewarmInsertOutcome::MemoryPressure;
        }

        let slot_idx = if let Some(s) = self.pop_free(cls) {
            s
        } else if num_classes > 1
            && let Some(empty_c) = self.find_empty_chunk_other_than(cls)
        {
            self.reassign_empty_chunk(empty_c, cls, max_slots_per_chunk, slots_per_chunk);
            match self.pop_free(cls) {
                Some(s) => s,
                None => return PrewarmInsertOutcome::CapReached,
            }
        } else {
            if self.bytes_resident.saturating_add(chunk_mmap_bytes as u64) > effective_max_bytes {
                return PrewarmInsertOutcome::CapReached;
            }
            let Some(chunk_idx) = self.chunks.iter().position(|c| c.is_none()) else {
                return PrewarmInsertOutcome::CapReached;
            };
            if let Some((_, mem_avail)) = sys_mem {
                let needed = cfg.reserve_bytes.saturating_add(chunk_mmap_bytes as u64);
                if mem_avail < needed {
                    return PrewarmInsertOutcome::MemoryPressure;
                }
            }
            let Some(ptr) = unix_anon::alloc_anon(chunk_mmap_bytes) else {
                return PrewarmInsertOutcome::MemoryPressure;
            };
            self.touch_seq = self.touch_seq.wrapping_add(1);
            let seq = self.touch_seq;
            self.chunks[chunk_idx] = Some(AnonChunk {
                ptr,
                byte_len: chunk_mmap_bytes,
                class: cls as u8,
                occupied: 0,
                protected: 0,
                last_touch_seq: seq,
            });
            let base = chunk_idx * max_slots_per_chunk;
            for local in (0..slots_per_chunk[cls]).rev() {
                let s_idx = base + local;
                self.slots[s_idx] = T2SlotNode::unmapped();
                self.push_front(T2SlotState::Free, cls, s_idx);
            }
            self.chunks_by_class[cls] += 1;
            self.chunks_resident += 1;
            self.chunks_allocated += 1;
            self.bytes_resident = self.bytes_resident.saturating_add(chunk_mmap_bytes as u64);
            if self.bytes_resident > self.peak_bytes_resident {
                self.peak_bytes_resident = self.bytes_resident;
            }
            match self.pop_free(cls) {
                Some(s) => s,
                None => return PrewarmInsertOutcome::CapReached,
            }
        };

        let dst = self.slot_ptr(slot_idx, max_slots_per_chunk, class_strides);
        // SAFETY: `dst` points to a free resident slot of at least `class_strides[cls] >= src.len()` bytes and `src` is disjoint.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        self.slots[slot_idx].key = key;
        self.slots[slot_idx].payload_len = src.len() as u32;
        self.slots[slot_idx].freq = 0;
        self.key_index.insert(key, slot_idx);
        self.push_back(T2SlotState::Occupied, cls, slot_idx);
        if let Some(c) = self.chunks[slot_idx / max_slots_per_chunk].as_mut() {
            if c.occupied == 0 {
                self.touch_seq = self.touch_seq.wrapping_add(1);
                c.last_touch_seq = self.touch_seq;
            }
            c.occupied += 1;
        }
        PrewarmInsertOutcome::Inserted
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PcNode {
    pub(super) present: bool,
    pub(super) freq: u8,
    prev: u32,
    next: u32,
    pub(super) protected_for_layer: u32,
}

impl PcNode {
    pub(super) const fn absent() -> Self {
        Self {
            present: false,
            freq: 0,
            prev: NONE_IDX,
            next: NONE_IDX,
            protected_for_layer: NONE_IDX,
        }
    }
}

pub(super) struct PageCacheState {
    pub(super) nodes: Vec<PcNode>,
    pub(super) lru: SlotList,
    pub(super) pred_protected_slots: Vec<usize>,
    max_pred_protected: usize,
    pub(super) bytes_resident: u64,
    pub(super) peak_bytes_resident: u64,
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) demotions: u64,
    pub(super) evictions: u64,
    pub(super) kernel_reclaimed: u64,
    pub(super) entries_freed_pressure: u64,
    pub(super) entries_freed_trim: u64,
    pub(super) bytes_freed_pressure: u64,
    pub(super) bytes_freed_trim: u64,
}

impl PageCacheState {
    pub(super) fn new(total_keys: usize) -> Self {
        let max_pred_protected = if total_keys <= 1 {
            0
        } else {
            (total_keys / 4).clamp(1, 128)
        };
        Self {
            nodes: vec![PcNode::absent(); total_keys],
            lru: SlotList::empty(),
            pred_protected_slots: Vec::with_capacity(max_pred_protected),
            max_pred_protected,
            bytes_resident: 0,
            peak_bytes_resident: 0,
            hits: 0,
            misses: 0,
            demotions: 0,
            evictions: 0,
            kernel_reclaimed: 0,
            entries_freed_pressure: 0,
            entries_freed_trim: 0,
            bytes_freed_pressure: 0,
            bytes_freed_trim: 0,
        }
    }

    #[inline]
    fn unlink(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if prev != NONE_IDX {
            self.nodes[prev as usize].next = next;
        } else {
            self.lru.head = next;
        }
        if next != NONE_IDX {
            self.nodes[next as usize].prev = prev;
        } else {
            self.lru.tail = prev;
        }
        self.lru.len -= 1;
        self.nodes[idx].prev = NONE_IDX;
        self.nodes[idx].next = NONE_IDX;
    }

    #[inline]
    pub(super) fn push_front(&mut self, idx: usize) {
        let old_head = self.lru.head;
        let idx_u32 = idx as u32;
        self.nodes[idx].present = true;
        self.nodes[idx].prev = NONE_IDX;
        self.nodes[idx].next = old_head;
        if old_head != NONE_IDX {
            self.nodes[old_head as usize].prev = idx_u32;
        } else {
            self.lru.tail = idx_u32;
        }
        self.lru.head = idx_u32;
        self.lru.len += 1;
    }

    #[inline]
    pub(super) fn push_back(&mut self, idx: usize) {
        let old_tail = self.lru.tail;
        let idx_u32 = idx as u32;
        self.nodes[idx].present = true;
        self.nodes[idx].prev = old_tail;
        self.nodes[idx].next = NONE_IDX;
        if old_tail != NONE_IDX {
            self.nodes[old_tail as usize].next = idx_u32;
        } else {
            self.lru.head = idx_u32;
        }
        self.lru.tail = idx_u32;
        self.lru.len += 1;
    }

    #[inline]
    pub(super) fn move_to_front(&mut self, idx: usize) {
        if self.lru.head == idx as u32 {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }

    #[inline]
    pub(super) fn set_pred_protected(&mut self, idx: usize, layer: usize) -> bool {
        if self.nodes[idx].protected_for_layer != NONE_IDX {
            self.nodes[idx].protected_for_layer = layer as u32;
            return true;
        }
        let dyn_cap = self.max_pred_protected.min(self.lru.len.saturating_sub(1));
        if dyn_cap == 0 || self.pred_protected_slots.len() >= dyn_cap {
            return false;
        }
        self.nodes[idx].protected_for_layer = layer as u32;
        self.pred_protected_slots.push(idx);
        true
    }

    #[inline]
    pub(super) fn clear_pred_protected(&mut self, idx: usize) {
        if self.nodes[idx].protected_for_layer != NONE_IDX {
            self.nodes[idx].protected_for_layer = NONE_IDX;
            if let Some(pos) = self.pred_protected_slots.iter().position(|&s| s == idx) {
                self.pred_protected_slots.swap_remove(pos);
            }
        }
    }

    #[inline]
    pub(super) fn remove_present(&mut self, idx: usize, padded_len: u64) {
        self.clear_pred_protected(idx);
        self.unlink(idx);
        self.nodes[idx].present = false;
        self.nodes[idx].freq = 0;
        self.bytes_resident = self.bytes_resident.saturating_sub(padded_len);
    }

    pub(super) fn find_lru_victim(&self) -> Option<usize> {
        if let Some(s) = self.find_lru_victim_inner(false) {
            return Some(s);
        }
        self.find_lru_victim_inner(true)
    }

    fn find_lru_victim_inner(&self, allow_protected: bool) -> Option<usize> {
        let mut cur = self.lru.tail;
        let mut best_slot: Option<usize> = None;
        let mut best_freq = u8::MAX;
        let mut seen = 0usize;
        while cur != NONE_IDX {
            let idx = cur as usize;
            let node = &self.nodes[idx];
            if allow_protected || node.protected_for_layer == NONE_IDX {
                let f = node.freq;
                if best_slot.is_none() || f < best_freq {
                    best_slot = Some(idx);
                    best_freq = f;
                    if f == 0 {
                        break;
                    }
                }
                seen += 1;
                if seen >= VICTIM_SCAN_WINDOW {
                    break;
                }
            }
            cur = node.prev;
        }
        best_slot
    }
}
