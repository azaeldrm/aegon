use crate::moe_cache::{
    ExpertKey, HeadroomStatus, PINNED_HEADROOM_RESERVE_BYTES, TURN_HEADROOM_MIN_BYTES,
    read_system_memory, recheck_pinned_headroom_with,
};
use std::collections::HashMap;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

const NONE_IDX: u32 = u32::MAX;
const DIRECT_KEY_LIMIT: usize = 1 << 18;
const VICTIM_SCAN_WINDOW: usize = 4;

pub const DEFAULT_T2_CHUNK_BYTES: usize = 128 * 1024 * 1024;

pub const DEFAULT_PRESSURE_CHECK_INTERVAL_MS: u64 = 2000;

pub const TRIM_LEVEL_MODERATE: i32 = 10;
pub const TRIM_LEVEL_UI_HIDDEN: i32 = 20;
pub const TRIM_LEVEL_BACKGROUND: i32 = 40;
pub const TRIM_LEVEL_COMPLETE: i32 = 80;

const _: () = {
    assert!(
        DEFAULT_T2_CHUNK_BYTES > 0 && DEFAULT_T2_CHUNK_BYTES % 4096 == 0,
        "DEFAULT_T2_CHUNK_BYTES must be a non-zero multiple of the 4 KiB page size"
    );
    assert!(
        TRIM_LEVEL_MODERATE < TRIM_LEVEL_UI_HIDDEN
            && TRIM_LEVEL_UI_HIDDEN < TRIM_LEVEL_BACKGROUND
            && TRIM_LEVEL_BACKGROUND < TRIM_LEVEL_COMPLETE,
        "trim levels must stay strictly ordered from moderate to complete"
    );
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamTierMode {
    Auto,
    Disabled,
    FixedMb(usize),
}

pub fn parse_ram_tier_mode(raw: Option<&str>) -> RamTierMode {
    let Some(v) = raw else {
        return RamTierMode::Auto;
    };
    let t = v.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("auto") {
        return RamTierMode::Auto;
    }
    if t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off") {
        return RamTierMode::Disabled;
    }
    if let Ok(mb) = t.parse::<usize>() {
        return if mb == 0 {
            RamTierMode::Disabled
        } else {
            RamTierMode::FixedMb(mb)
        };
    }
    eprintln!(
        "[aegon-t2] unrecognized AEGON_MOE_RAM_TIER_MB='{t}' (expected auto|0|<N>); defaulting to auto"
    );
    RamTierMode::Auto
}

pub fn ram_tier_mode_from_env() -> RamTierMode {
    let raw = std::env::var("AEGON_MOE_RAM_TIER_MB").ok();
    parse_ram_tier_mode(raw.as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamTierConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    pub slot_stride: usize,
    pub small_slot_stride: usize,
    pub max_bytes: u64,
    pub chunk_bytes: usize,
    pub reserve_bytes: u64,
    pub turn_headroom_margin_bytes: u64,
    pub pressure_check_interval_ms: u64,
    pub register_global: bool,
}

impl RamTierConfig {
    pub const fn new(
        num_layers: usize,
        num_experts: usize,
        slot_stride: usize,
        max_bytes: u64,
    ) -> Self {
        Self {
            num_layers,
            num_experts,
            slot_stride,
            small_slot_stride: 0,
            max_bytes,
            chunk_bytes: DEFAULT_T2_CHUNK_BYTES,
            reserve_bytes: PINNED_HEADROOM_RESERVE_BYTES,
            turn_headroom_margin_bytes: TURN_HEADROOM_MIN_BYTES,
            pressure_check_interval_ms: DEFAULT_PRESSURE_CHECK_INTERVAL_MS,
            register_global: true,
        }
    }

    pub const fn new_two_class(
        num_layers: usize,
        num_experts: usize,
        small_slot_stride: usize,
        large_slot_stride: usize,
        max_bytes: u64,
    ) -> Self {
        let small = if small_slot_stride > 0 && small_slot_stride < large_slot_stride {
            small_slot_stride
        } else {
            0
        };
        Self {
            num_layers,
            num_experts,
            slot_stride: large_slot_stride,
            small_slot_stride: small,
            max_bytes,
            chunk_bytes: DEFAULT_T2_CHUNK_BYTES,
            reserve_bytes: PINNED_HEADROOM_RESERVE_BYTES,
            turn_headroom_margin_bytes: TURN_HEADROOM_MIN_BYTES,
            pressure_check_interval_ms: DEFAULT_PRESSURE_CHECK_INTERVAL_MS,
            register_global: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RamTierStats {
    pub hits: u64,
    pub misses: u64,
    pub demotions: u64,
    pub evictions: u64,
    pub bytes_resident: u64,
    pub peak_bytes_resident: u64,
    pub chunks_allocated: u64,
    pub chunks_resident: u64,
    pub chunks_freed_pressure: u64,
    pub chunks_freed_trim: u64,
    pub slots_occupied: u64,
}

impl RamTierStats {
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[cfg(unix)]
mod unix_anon {
    use std::ffi::{c_int, c_void};
    use std::ptr;

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MAP_ANONYMOUS: c_int = 0x20;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const MAP_ANONYMOUS: c_int = 0x1000;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const MADV_DONTNEED: c_int = 4;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    }

    pub fn alloc_anon(len: usize) -> Option<*mut u8> {
        if len == 0 {
            return None;
        }
        let p = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == MAP_FAILED || p.is_null() {
            None
        } else {
            Some(p as *mut u8)
        }
    }

    pub unsafe fn free_anon(ptr: *mut u8, len: usize) {
        if ptr.is_null() || len == 0 {
            return;
        }
        unsafe {
            let _ = madvise(ptr as *mut c_void, len, MADV_DONTNEED);
            let _ = munmap(ptr as *mut c_void, len);
        }
    }
}

#[cfg(not(unix))]
mod unix_anon {
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    pub fn alloc_anon(len: usize) -> Option<*mut u8> {
        let layout = Layout::from_size_align(len, 4096).ok()?;
        let p = unsafe { alloc_zeroed(layout) };
        if p.is_null() { None } else { Some(p) }
    }

    pub unsafe fn free_anon(ptr: *mut u8, len: usize) {
        if ptr.is_null() || len == 0 {
            return;
        }
        if let Ok(layout) = Layout::from_size_align(len, 4096) {
            unsafe { dealloc(ptr, layout) };
        }
    }
}

enum T2KeyIndex {
    Direct {
        table: Vec<u32>,
        num_experts: usize,
    },
    Hashed {
        map: HashMap<u64, u32>,
    },
}

impl T2KeyIndex {
    fn new(num_layers: usize, num_experts: usize) -> Self {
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
    fn get(&self, key: ExpertKey) -> Option<usize> {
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
    fn insert(&mut self, key: ExpertKey, slot: usize) {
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
    fn remove(&mut self, key: ExpertKey) {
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
enum T2SlotState {
    Unmapped,
    Free,
    Occupied,
}

#[derive(Debug, Clone, Copy)]
struct T2SlotNode {
    key: ExpertKey,
    payload_len: u32,
    freq: u8,
    class: u8,
    state: T2SlotState,
    prev: u32,
    next: u32,
    protected_for_layer: u32,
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
struct SlotList {
    head: u32,
    tail: u32,
    len: usize,
}

impl SlotList {
    const fn empty() -> Self {
        Self {
            head: NONE_IDX,
            tail: NONE_IDX,
            len: 0,
        }
    }
}

struct AnonChunk {
    ptr: *mut u8,
    byte_len: usize,
    class: u8,
    occupied: usize,
    protected: usize,
    last_touch_seq: u64,
}

// SAFETY: AnonChunk pointers are exclusively accessed while holding `MoeRamTier::state`'s Mutex.
unsafe impl Send for AnonChunk {}

#[inline]
const fn class_for_len(
    payload_len: usize,
    num_classes: usize,
    class_strides: [usize; 2],
) -> Option<usize> {
    let max_stride = if num_classes == 2 {
        class_strides[1]
    } else {
        class_strides[0]
    };
    if payload_len == 0 || payload_len > max_stride {
        return None;
    }
    if num_classes == 2 && payload_len > class_strides[0] {
        Some(1)
    } else {
        Some(0)
    }
}

struct RamTierState {
    chunks: Vec<Option<AnonChunk>>,
    chunks_by_class: [usize; 2],
    slots: Vec<T2SlotNode>,
    free: [SlotList; 2],
    lru: [SlotList; 2],
    key_index: T2KeyIndex,
    pred_protected_slots: Vec<usize>,
    max_pred_protected: usize,
    touch_seq: u64,
    bytes_resident: u64,
    peak_bytes_resident: u64,
    chunks_resident: usize,
    chunks_allocated: u64,
    chunks_freed_pressure: u64,
    chunks_freed_trim: u64,
    hits: u64,
    misses: u64,
    demotions: u64,
    evictions: u64,
}

impl RamTierState {
    fn new(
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
            chunks_by_class: [0, 0],
            slots: vec![T2SlotNode::unmapped(); total_slots],
            free: [SlotList::empty(); 2],
            lru: [SlotList::empty(); 2],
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
            hits: 0,
            misses: 0,
            demotions: 0,
            evictions: 0,
        }
    }

    #[inline]
    fn resident_slots(&self, slots_per_chunk: [usize; 2]) -> usize {
        self.chunks_by_class[0]
            .saturating_mul(slots_per_chunk[0])
            .saturating_add(self.chunks_by_class[1].saturating_mul(slots_per_chunk[1]))
    }

    #[inline]
    fn set_pred_protected(
        &mut self,
        slot: usize,
        layer: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: [usize; 2],
    ) -> bool {
        if self.slots[slot].protected_for_layer != NONE_IDX {
            self.slots[slot].protected_for_layer = layer as u32;
            return true;
        }
        let resident_slots = self.resident_slots(slots_per_chunk);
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
    fn clear_pred_protected(&mut self, slot: usize, max_slots_per_chunk: usize) {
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
    fn push_front(&mut self, st: T2SlotState, cls: usize, idx: usize) {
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
    fn move_to_front_lru(&mut self, idx: usize) {
        let cls = self.slots[idx].class as usize;
        if self.lru[cls].head == idx as u32 {
            return;
        }
        self.unlink(idx);
        self.push_front(T2SlotState::Occupied, cls, idx);
    }

    #[inline]
    fn pop_free(&mut self, cls: usize) -> Option<usize> {
        if self.free[cls].head == NONE_IDX {
            return None;
        }
        let idx = self.free[cls].head as usize;
        self.unlink(idx);
        Some(idx)
    }

    #[inline]
    fn slot_ptr(
        &self,
        slot_idx: usize,
        max_slots_per_chunk: usize,
        class_strides: [usize; 2],
    ) -> *mut u8 {
        let chunk_idx = slot_idx / max_slots_per_chunk;
        let local = slot_idx % max_slots_per_chunk;
        let chunk = self.chunks[chunk_idx]
            .as_ref()
            .expect("slot belongs to a mapped chunk");
        let stride = class_strides[chunk.class as usize];
        unsafe { chunk.ptr.add(local * stride) }
    }

    fn find_lru_victim(&self, cls: usize) -> Option<usize> {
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

    fn find_empty_chunk(&self, cls: usize) -> Option<usize> {
        self.chunks.iter().position(|c_opt| {
            c_opt
                .as_ref()
                .is_some_and(|c| c.class as usize == cls && c.occupied == 0 && c.protected == 0)
        })
    }

    fn reassign_empty_chunk(
        &mut self,
        chunk_idx: usize,
        new_cls: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: [usize; 2],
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
        from_cls: usize,
        to_cls: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: [usize; 2],
    ) -> bool {
        let mut best: Option<(usize, bool, bool, u64)> = None;
        for (idx, c_opt) in self.chunks.iter().enumerate() {
            let Some(c) = c_opt else { continue };
            if c.class as usize != from_cls {
                continue;
            }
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
        let Some((chunk_idx, _, _, _)) = best else {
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
        chunk_mmap_bytes: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: [usize; 2],
        cls: usize,
        mem_reader: &(dyn Fn() -> Option<(u64, u64)> + Send + Sync),
    ) -> bool {
        if self.bytes_resident.saturating_add(chunk_mmap_bytes as u64) > cfg.max_bytes {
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

    fn free_chunk(
        &mut self,
        chunk_idx: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: [usize; 2],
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
        } else {
            self.chunks_freed_pressure += 1;
        }
        freed
    }

    fn pick_coldest_chunk(&self) -> Option<usize> {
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

    fn trim_all(&mut self, max_slots_per_chunk: usize, slots_per_chunk: [usize; 2]) -> u64 {
        let mut freed = 0u64;
        for c_idx in 0..self.chunks.len() {
            if let Some(chunk) = self.chunks[c_idx].take() {
                let cls = chunk.class as usize;
                let len = chunk.byte_len as u64;
                unsafe { unix_anon::free_anon(chunk.ptr, chunk.byte_len) };
                freed = freed.saturating_add(len);
                self.chunks_freed_trim += 1;
                let base = c_idx * max_slots_per_chunk;
                for local in 0..slots_per_chunk[cls] {
                    self.slots[base + local] = T2SlotNode::unmapped();
                }
            }
        }
        self.key_index.clear();
        self.pred_protected_slots.clear();
        self.free = [SlotList::empty(); 2];
        self.lru = [SlotList::empty(); 2];
        self.chunks_by_class = [0, 0];
        self.chunks_resident = 0;
        self.bytes_resident = 0;
        freed
    }

    #[inline]
    fn remove_slot(&mut self, slot_idx: usize, max_slots_per_chunk: usize) {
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
    fn demote_locked(
        &mut self,
        cfg: &RamTierConfig,
        num_classes: usize,
        class_strides: [usize; 2],
        chunk_mmap_bytes: usize,
        max_slots_per_chunk: usize,
        slots_per_chunk: [usize; 2],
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
        } else if num_classes == 2
            && let Some(empty_c) = self.find_empty_chunk(1 - cls)
        {
            self.reassign_empty_chunk(empty_c, cls, max_slots_per_chunk, slots_per_chunk);
            match self.pop_free(cls) {
                Some(s) => s,
                None => return false,
            }
        } else if self.try_grow_chunk(
            cfg,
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
        } else if num_classes == 2
            && self.chunks_by_class[1 - cls] > 0
            && self.reclaim_coldest_chunk_for_class(
                1 - cls,
                cls,
                max_slots_per_chunk,
                slots_per_chunk,
            )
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
}

static LIVE_TIERS: OnceLock<Mutex<Vec<Weak<MoeRamTier>>>> = OnceLock::new();

fn registry() -> &'static Mutex<Vec<Weak<MoeRamTier>>> {
    LIVE_TIERS.get_or_init(|| Mutex::new(Vec::new()))
}

fn register_tier(tier: &Arc<MoeRamTier>) {
    let mut guard = registry().lock().unwrap();
    guard.retain(|w| w.strong_count() > 0);
    guard.push(Arc::downgrade(tier));
}

pub fn trim_all_ram_tiers(level: i32) -> u64 {
    if level < TRIM_LEVEL_MODERATE {
        return 0;
    }
    let live: Vec<Arc<MoeRamTier>> = {
        let mut guard = registry().lock().unwrap();
        let mut out = Vec::with_capacity(guard.len());
        guard.retain(|w| {
            if let Some(arc) = w.upgrade() {
                out.push(arc);
                true
            } else {
                false
            }
        });
        out
    };
    let mut total_freed = 0u64;
    for tier in live {
        if level >= TRIM_LEVEL_BACKGROUND {
            total_freed = total_freed.saturating_add(tier.trim_all());
        } else {
            total_freed = total_freed.saturating_add(tier.check_pressure_now_bytes(0));
        }
    }
    total_freed
}

pub struct MoeRamTier {
    cfg: RamTierConfig,
    num_classes: usize,
    class_strides: [usize; 2],
    chunk_mmap_bytes: usize,
    slots_per_chunk: [usize; 2],
    max_slots_per_chunk: usize,
    max_chunks: usize,
    mem_reader: Arc<dyn Fn() -> Option<(u64, u64)> + Send + Sync>,
    created_at: Instant,
    last_check_ms: AtomicU64,
    state: Mutex<RamTierState>,
}

impl MoeRamTier {
    pub fn from_env(
        num_layers: usize,
        num_experts: usize,
        slot_stride: usize,
        experts_not_in_t1: usize,
        direct_io_active: bool,
    ) -> Option<Arc<Self>> {
        Self::from_mode(
            num_layers,
            num_experts,
            slot_stride,
            experts_not_in_t1,
            direct_io_active,
            ram_tier_mode_from_env(),
        )
    }

    pub fn from_env_two_class(
        num_layers: usize,
        num_experts: usize,
        slot_strides: [usize; 2],
        experts_not_in_t1: [usize; 2],
        direct_io_active: bool,
    ) -> Option<Arc<Self>> {
        Self::from_mode_two_class(
            num_layers,
            num_experts,
            slot_strides,
            experts_not_in_t1,
            direct_io_active,
            ram_tier_mode_from_env(),
        )
    }

    pub fn from_mode_two_class(
        num_layers: usize,
        num_experts: usize,
        slot_strides: [usize; 2],
        experts_not_in_t1: [usize; 2],
        direct_io_active: bool,
        mode: RamTierMode,
    ) -> Option<Arc<Self>> {
        let [s0, s1] = slot_strides;
        let [r0, r1] = experts_not_in_t1;
        if s0 == 0 || s1 == 0 || s0 >= s1 {
            return Self::from_mode(
                num_layers,
                num_experts,
                s0.max(s1),
                r0.saturating_add(r1),
                direct_io_active,
                mode,
            );
        }
        if r0 == 0 && r1 == 0 {
            return None;
        }
        if r0 == 0 {
            return Self::from_mode(num_layers, num_experts, s1, r1, direct_io_active, mode);
        }
        if r1 == 0 {
            return Self::from_mode(num_layers, num_experts, s0, r0, direct_io_active, mode);
        }
        let remaining_bytes = (r0 as u64)
            .saturating_mul(s0 as u64)
            .saturating_add((r1 as u64).saturating_mul(s1 as u64));
        let max_bytes = match mode {
            RamTierMode::Disabled => return None,
            RamTierMode::Auto => {
                if !direct_io_active {
                    return None;
                }
                remaining_bytes
            }
            RamTierMode::FixedMb(mb) => {
                let cap = (mb as u64).saturating_mul(1024 * 1024);
                cap.min(remaining_bytes)
            }
        };
        let s1_aligned = s1.next_multiple_of(4096) as u64;
        if max_bytes < s1_aligned {
            return Self::from_mode(num_layers, num_experts, s0, r0, direct_io_active, mode);
        }
        let mut cfg = RamTierConfig::new_two_class(num_layers, num_experts, s0, s1, max_bytes);
        if max_bytes >= 2 * s1_aligned && max_bytes / (cfg.chunk_bytes as u64) < 2 {
            cfg.chunk_bytes = ((max_bytes / 2) as usize).max(s1_aligned as usize);
        } else if (cfg.chunk_bytes as u64) > max_bytes {
            cfg.chunk_bytes = max_bytes as usize;
        }
        Some(Self::new(cfg))
    }

    pub fn from_mode(
        num_layers: usize,
        num_experts: usize,
        slot_stride: usize,
        experts_not_in_t1: usize,
        direct_io_active: bool,
        mode: RamTierMode,
    ) -> Option<Arc<Self>> {
        if slot_stride == 0 || experts_not_in_t1 == 0 {
            return None;
        }
        let remaining_bytes = (experts_not_in_t1 as u64).saturating_mul(slot_stride as u64);
        let max_bytes = match mode {
            RamTierMode::Disabled => return None,
            RamTierMode::Auto => {
                if !direct_io_active {
                    return None;
                }
                remaining_bytes
            }
            RamTierMode::FixedMb(mb) => {
                let cap = (mb as u64).saturating_mul(1024 * 1024);
                cap.min(remaining_bytes)
            }
        };
        if max_bytes < slot_stride as u64 {
            return None;
        }
        let mut cfg = RamTierConfig::new(num_layers, num_experts, slot_stride, max_bytes);
        if (cfg.chunk_bytes as u64) > max_bytes {
            cfg.chunk_bytes = max_bytes as usize;
        }
        Some(Self::new(cfg))
    }

    pub fn new(cfg: RamTierConfig) -> Arc<Self> {
        Self::with_mem_reader(cfg, Arc::new(read_system_memory))
    }

    pub fn with_mem_reader(
        cfg: RamTierConfig,
        mem_reader: Arc<dyn Fn() -> Option<(u64, u64)> + Send + Sync>,
    ) -> Arc<Self> {
        assert!(cfg.slot_stride > 0, "slot_stride must be > 0");
        let two_class = cfg.small_slot_stride > 0 && cfg.small_slot_stride < cfg.slot_stride;
        let (num_classes, class_strides, chunk_mmap_bytes, slots_per_chunk, max_chunks) =
            if two_class {
                let s0 = cfg.small_slot_stride;
                let s1 = cfg.slot_stride;
                let s1_aligned = s1.next_multiple_of(4096);
                let target = cfg.chunk_bytes.max(s1_aligned);
                let cap_usize = cfg.max_bytes.min(usize::MAX as u64) as usize;
                let chunk_mmap_bytes = if cap_usize >= s1_aligned {
                    (target.min(cap_usize) & !4095).max(s1_aligned)
                } else {
                    s1_aligned
                };
                let spc0 = (chunk_mmap_bytes / s0).max(1);
                let spc1 = (chunk_mmap_bytes / s1).max(1);
                let max_chunks = if cfg.max_bytes < chunk_mmap_bytes as u64 {
                    0
                } else {
                    (cfg.max_bytes / chunk_mmap_bytes as u64).min(usize::MAX as u64) as usize
                };
                (2usize, [s0, s1], chunk_mmap_bytes, [spc0, spc1], max_chunks)
            } else {
                let target_chunk = cfg.chunk_bytes.max(cfg.slot_stride);
                let max_chunk_by_cap =
                    (cfg.max_bytes.min(usize::MAX as u64) as usize).max(cfg.slot_stride);
                let eff_chunk_target = target_chunk.min(max_chunk_by_cap);
                let spc = (eff_chunk_target / cfg.slot_stride).max(1);
                let raw_chunk_bytes = spc.saturating_mul(cfg.slot_stride);
                let chunk_mmap_bytes = raw_chunk_bytes.next_multiple_of(4096);
                let max_chunks = if cfg.max_bytes < chunk_mmap_bytes as u64 {
                    0
                } else {
                    (cfg.max_bytes / chunk_mmap_bytes as u64).min(usize::MAX as u64) as usize
                };
                (
                    1usize,
                    [cfg.slot_stride, cfg.slot_stride],
                    chunk_mmap_bytes,
                    [spc, spc],
                    max_chunks,
                )
            };
        let max_slots_per_chunk = slots_per_chunk[0].max(slots_per_chunk[1]);

        let tier = Arc::new(Self {
            cfg,
            num_classes,
            class_strides,
            chunk_mmap_bytes,
            slots_per_chunk,
            max_slots_per_chunk,
            max_chunks,
            mem_reader,
            created_at: Instant::now(),
            last_check_ms: AtomicU64::new(0),
            state: Mutex::new(RamTierState::new(
                cfg.num_layers,
                cfg.num_experts,
                max_chunks,
                max_slots_per_chunk,
            )),
        });
        if cfg.register_global {
            register_tier(&tier);
        }
        tier
    }

    #[inline]
    pub const fn is_two_class(&self) -> bool {
        self.num_classes == 2
    }

    #[inline]
    pub const fn slot_stride(&self) -> usize {
        self.cfg.slot_stride
    }

    #[inline]
    pub const fn class_strides(&self) -> [usize; 2] {
        self.class_strides
    }

    #[inline]
    pub const fn chunk_bytes(&self) -> usize {
        self.chunk_mmap_bytes
    }

    #[inline]
    pub const fn slots_per_chunk(&self) -> usize {
        self.slots_per_chunk[0]
    }

    #[inline]
    pub const fn slots_per_chunk_for_class(&self, cls: usize) -> usize {
        if cls == 0 {
            self.slots_per_chunk[0]
        } else {
            self.slots_per_chunk[1]
        }
    }

    #[inline]
    pub const fn max_chunks(&self) -> usize {
        self.max_chunks
    }

    #[inline]
    pub const fn max_bytes(&self) -> u64 {
        self.cfg.max_bytes
    }

    pub fn chunks_resident_by_class(&self) -> [usize; 2] {
        self.state.lock().unwrap().chunks_by_class
    }

    pub fn contains(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        let st = self.state.lock().unwrap();
        st.key_index.get(key).is_some()
    }

    pub fn protect_predicted(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        let mut st = self.state.lock().unwrap();
        let Some(slot_idx) = st.key_index.get(key) else {
            return false;
        };
        st.set_pred_protected(
            slot_idx,
            key.layer as usize,
            self.max_slots_per_chunk,
            self.slots_per_chunk,
        )
    }

    pub fn contains_and_protect(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        let mut st = self.state.lock().unwrap();
        let Some(slot_idx) = st.key_index.get(key) else {
            return false;
        };
        let _ = st.set_pred_protected(
            slot_idx,
            key.layer as usize,
            self.max_slots_per_chunk,
            self.slots_per_chunk,
        );
        true
    }

    pub fn is_pred_protected(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        let st = self.state.lock().unwrap();
        st.key_index
            .get(key)
            .is_some_and(|s| st.slots[s].protected_for_layer != NONE_IDX)
    }

    pub fn retire_predicted_for_layer(&self, layer: usize) -> usize {
        let mut st = self.state.lock().unwrap();
        let target = layer as u32;
        let mut retired = 0usize;
        let mut i = 0usize;
        while i < st.pred_protected_slots.len() {
            let slot = st.pred_protected_slots[i];
            if st.slots[slot].protected_for_layer == target {
                st.slots[slot].protected_for_layer = NONE_IDX;
                st.pred_protected_slots.swap_remove(i);
                if let Some(c) = st.chunks[slot / self.max_slots_per_chunk].as_mut() {
                    c.protected = c.protected.saturating_sub(1);
                }
                retired += 1;
            } else {
                i += 1;
            }
        }
        retired
    }

    pub fn retire_all_predicted(&self) -> usize {
        let mut st = self.state.lock().unwrap();
        let retired = st.pred_protected_slots.len();
        let slots: Vec<usize> = st.pred_protected_slots.drain(..).collect();
        for slot in slots {
            st.slots[slot].protected_for_layer = NONE_IDX;
            if let Some(c) = st.chunks[slot / self.max_slots_per_chunk].as_mut() {
                c.protected = c.protected.saturating_sub(1);
            }
        }
        retired
    }

    pub fn pred_protected_count(&self) -> usize {
        self.state.lock().unwrap().pred_protected_slots.len()
    }

    pub fn take_into(&self, key: ExpertKey, dst: &mut [u8]) -> Option<usize> {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return None;
        }
        let mut st = self.state.lock().unwrap();
        let Some(slot_idx) = st.key_index.get(key) else {
            st.misses += 1;
            return None;
        };
        let payload_len = st.slots[slot_idx].payload_len as usize;
        if payload_len > dst.len() {
            st.misses += 1;
            return None;
        }
        let src = st.slot_ptr(slot_idx, self.max_slots_per_chunk, self.class_strides);
        unsafe { ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), payload_len) };

        st.key_index.remove(key);
        st.remove_slot(slot_idx, self.max_slots_per_chunk);
        st.hits += 1;
        Some(payload_len)
    }

    pub fn demote(&self, key: ExpertKey, src: &[u8], freq: u8) -> bool {
        let mut st = self.state.lock().unwrap();
        st.demote_locked(
            &self.cfg,
            self.num_classes,
            self.class_strides,
            self.chunk_mmap_bytes,
            self.max_slots_per_chunk,
            self.slots_per_chunk,
            self.mem_reader.as_ref(),
            key,
            src,
            freq,
        )
    }

    pub fn swap_or_demote(
        &self,
        old_key: ExpertKey,
        old_freq: u8,
        old_len: usize,
        new_key: ExpertKey,
        new_len: usize,
        t1_slot_buf: &mut [u8],
    ) -> bool {
        debug_assert_ne!(old_key, new_key);
        let mut st = self.state.lock().unwrap();
        let new_in_range = (new_key.layer as usize) < self.cfg.num_layers
            && (new_key.expert as usize) < self.cfg.num_experts;
        if new_in_range && let Some(slot_idx) = st.key_index.get(new_key) {
            let stored_len = st.slots[slot_idx].payload_len as usize;
            let stored_cls = st.slots[slot_idx].class as usize;
            if stored_len <= t1_slot_buf.len()
                && old_len <= self.cfg.slot_stride
                && old_len <= t1_slot_buf.len()
                && (new_len == 0 || stored_len == new_len)
            {
                let old_in_range = (old_key.layer as usize) < self.cfg.num_layers
                    && (old_key.expert as usize) < self.cfg.num_experts;
                let old_cls_opt = if old_in_range && old_len > 0 {
                    class_for_len(old_len, self.num_classes, self.class_strides)
                } else {
                    None
                };

                if old_cls_opt == Some(stored_cls) {
                    let t2_ptr =
                        st.slot_ptr(slot_idx, self.max_slots_per_chunk, self.class_strides);
                    let common = old_len.min(stored_len);
                    let mut tmp = [0u8; 4096];
                    let mut off = 0usize;
                    while off < common {
                        let n = (common - off).min(tmp.len());
                        unsafe {
                            ptr::copy_nonoverlapping(
                                t1_slot_buf.as_ptr().add(off),
                                tmp.as_mut_ptr(),
                                n,
                            );
                            ptr::copy_nonoverlapping(
                                t2_ptr.add(off),
                                t1_slot_buf.as_mut_ptr().add(off),
                                n,
                            );
                            ptr::copy_nonoverlapping(tmp.as_ptr(), t2_ptr.add(off), n);
                        }
                        off += n;
                    }
                    if stored_len > common {
                        unsafe {
                            ptr::copy_nonoverlapping(
                                t2_ptr.add(common),
                                t1_slot_buf.as_mut_ptr().add(common),
                                stored_len - common,
                            );
                        }
                    } else if old_len > common {
                        unsafe {
                            ptr::copy_nonoverlapping(
                                t1_slot_buf.as_ptr().add(common),
                                t2_ptr.add(common),
                                old_len - common,
                            );
                        }
                    }

                    st.key_index.remove(new_key);
                    st.clear_pred_protected(slot_idx, self.max_slots_per_chunk);
                    if let Some(dup) = st.key_index.get(old_key) {
                        st.key_index.remove(old_key);
                        st.remove_slot(dup, self.max_slots_per_chunk);
                    }
                    st.slots[slot_idx].key = old_key;
                    st.slots[slot_idx].payload_len = old_len as u32;
                    st.slots[slot_idx].freq = old_freq;
                    st.key_index.insert(old_key, slot_idx);
                    st.move_to_front_lru(slot_idx);
                    st.touch_seq = st.touch_seq.wrapping_add(1);
                    let seq = st.touch_seq;
                    if let Some(c) = st.chunks[slot_idx / self.max_slots_per_chunk].as_mut() {
                        c.last_touch_seq = seq;
                    }
                    st.demotions += 1;
                    st.hits += 1;
                    return true;
                } else if let Some(old_cls) = old_cls_opt {
                    if let Some(dup) = st.key_index.get(old_key) {
                        st.key_index.remove(old_key);
                        st.remove_slot(dup, self.max_slots_per_chunk);
                    }
                    if let Some(dst_slot) = st.pop_free(old_cls) {
                        let dst_ptr =
                            st.slot_ptr(dst_slot, self.max_slots_per_chunk, self.class_strides);
                        let src_ptr =
                            st.slot_ptr(slot_idx, self.max_slots_per_chunk, self.class_strides);
                        unsafe {
                            ptr::copy_nonoverlapping(t1_slot_buf.as_ptr(), dst_ptr, old_len);
                            ptr::copy_nonoverlapping(src_ptr, t1_slot_buf.as_mut_ptr(), stored_len);
                        }
                        st.key_index.remove(new_key);
                        st.remove_slot(slot_idx, self.max_slots_per_chunk);

                        st.slots[dst_slot].key = old_key;
                        st.slots[dst_slot].payload_len = old_len as u32;
                        st.slots[dst_slot].freq = old_freq;
                        st.key_index.insert(old_key, dst_slot);
                        st.push_front(T2SlotState::Occupied, old_cls, dst_slot);
                        st.touch_seq = st.touch_seq.wrapping_add(1);
                        let seq = st.touch_seq;
                        if let Some(c) = st.chunks[dst_slot / self.max_slots_per_chunk].as_mut() {
                            c.occupied += 1;
                            c.last_touch_seq = seq;
                        }
                        st.demotions += 1;
                        st.hits += 1;
                        return true;
                    }
                    let old_bytes = t1_slot_buf[..old_len].to_vec();
                    let src_ptr =
                        st.slot_ptr(slot_idx, self.max_slots_per_chunk, self.class_strides);
                    unsafe {
                        ptr::copy_nonoverlapping(src_ptr, t1_slot_buf.as_mut_ptr(), stored_len);
                    }
                    st.key_index.remove(new_key);
                    st.remove_slot(slot_idx, self.max_slots_per_chunk);
                    st.demote_locked(
                        &self.cfg,
                        self.num_classes,
                        self.class_strides,
                        self.chunk_mmap_bytes,
                        self.max_slots_per_chunk,
                        self.slots_per_chunk,
                        self.mem_reader.as_ref(),
                        old_key,
                        &old_bytes,
                        old_freq,
                    );
                    st.hits += 1;
                    return true;
                } else {
                    let src_ptr =
                        st.slot_ptr(slot_idx, self.max_slots_per_chunk, self.class_strides);
                    unsafe {
                        ptr::copy_nonoverlapping(src_ptr, t1_slot_buf.as_mut_ptr(), stored_len);
                    }
                    st.key_index.remove(new_key);
                    st.remove_slot(slot_idx, self.max_slots_per_chunk);
                    st.hits += 1;
                    return true;
                }
            }
        }

        st.misses += 1;
        if old_len > 0 && old_len <= t1_slot_buf.len() {
            st.demote_locked(
                &self.cfg,
                self.num_classes,
                self.class_strides,
                self.chunk_mmap_bytes,
                self.max_slots_per_chunk,
                self.slots_per_chunk,
                self.mem_reader.as_ref(),
                old_key,
                &t1_slot_buf[..old_len],
                old_freq,
            );
        }
        false
    }

    pub fn remove(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        let mut st = self.state.lock().unwrap();
        let Some(slot_idx) = st.key_index.get(key) else {
            return false;
        };
        st.key_index.remove(key);
        st.remove_slot(slot_idx, self.max_slots_per_chunk);
        true
    }

    pub fn maybe_check_pressure(&self, pinned_bytes: u64) -> usize {
        let now_ms = self.created_at.elapsed().as_millis() as u64;
        let last = self.last_check_ms.load(Ordering::Relaxed);
        if now_ms.saturating_sub(last) < self.cfg.pressure_check_interval_ms {
            return 0;
        }
        if self
            .last_check_ms
            .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return 0;
        }
        self.check_pressure_now(pinned_bytes)
    }

    pub fn check_pressure_now(&self, pinned_bytes: u64) -> usize {
        self.check_pressure_inner(pinned_bytes).0
    }

    pub fn check_pressure_now_bytes(&self, pinned_bytes: u64) -> u64 {
        self.check_pressure_inner(pinned_bytes).1
    }

    fn check_pressure_inner(&self, pinned_bytes: u64) -> (usize, u64) {
        let sys_mem = (self.mem_reader)();
        let Some((_, mem_avail)) = sys_mem else {
            return (0, 0);
        };
        let headroom = recheck_pinned_headroom_with(
            pinned_bytes,
            self.cfg.turn_headroom_margin_bytes,
            None,
            sys_mem,
        );
        let shrink_trigger = self
            .cfg
            .reserve_bytes
            .saturating_sub(self.chunk_mmap_bytes as u64);
        let reserve_deficit = if mem_avail < shrink_trigger {
            self.cfg.reserve_bytes.saturating_sub(mem_avail)
        } else {
            0
        };
        let headroom_deficit = match headroom {
            HeadroomStatus::Low { deficit_bytes, .. } => deficit_bytes,
            HeadroomStatus::Safe { .. } | HeadroomStatus::Unavailable => 0,
        };
        let target_free_bytes = reserve_deficit.max(headroom_deficit);
        if target_free_bytes == 0 {
            return (0, 0);
        }

        let mut st = self.state.lock().unwrap();
        let mut freed_chunks = 0usize;
        let mut freed_bytes = 0u64;
        while freed_bytes < target_free_bytes && st.chunks_resident > 0 {
            let Some(c_idx) = st.pick_coldest_chunk() else {
                break;
            };
            let b = st.free_chunk(
                c_idx,
                self.max_slots_per_chunk,
                self.slots_per_chunk,
                false,
            );
            if b == 0 {
                break;
            }
            freed_chunks += 1;
            freed_bytes = freed_bytes.saturating_add(b);
        }
        (freed_chunks, freed_bytes)
    }

    pub fn trim_all(&self) -> u64 {
        let mut st = self.state.lock().unwrap();
        st.trim_all(self.max_slots_per_chunk, self.slots_per_chunk)
    }

    pub fn stats(&self) -> RamTierStats {
        let st = self.state.lock().unwrap();
        RamTierStats {
            hits: st.hits,
            misses: st.misses,
            demotions: st.demotions,
            evictions: st.evictions,
            bytes_resident: st.bytes_resident,
            peak_bytes_resident: st.peak_bytes_resident,
            chunks_allocated: st.chunks_allocated,
            chunks_resident: st.chunks_resident as u64,
            chunks_freed_pressure: st.chunks_freed_pressure,
            chunks_freed_trim: st.chunks_freed_trim,
            slots_occupied: (st.lru[0].len + st.lru[1].len) as u64,
        }
    }

    pub fn bytes_resident(&self) -> u64 {
        self.state.lock().unwrap().bytes_resident
    }

    pub fn chunks_resident(&self) -> usize {
        self.state.lock().unwrap().chunks_resident
    }
}

impl Drop for MoeRamTier {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            let _ = st.trim_all(self.max_slots_per_chunk, self.slots_per_chunk);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_cache::{ExpertCache, ExpertCacheConfig, SlotDecision};

    fn make_pattern(layer: usize, expert: u32, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        let seed = ((layer as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((expert as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        for (i, b) in v.iter_mut().enumerate() {
            let x = seed.wrapping_add((i as u64).wrapping_mul(131));
            *b = ((x ^ (x >> 13) ^ (x >> 29)) & 0xFF) as u8;
        }
        v
    }

    fn fake_mem(total: u64, avail: Arc<AtomicU64>) -> Arc<dyn Fn() -> Option<(u64, u64)> + Send + Sync> {
        Arc::new(move || Some((total, avail.load(Ordering::Acquire))))
    }

    #[test]
    fn env_mode_parsing_and_auto_gating() {
        assert_eq!(parse_ram_tier_mode(None), RamTierMode::Auto);
        assert_eq!(parse_ram_tier_mode(Some("")), RamTierMode::Auto);
        assert_eq!(parse_ram_tier_mode(Some("auto")), RamTierMode::Auto);
        assert_eq!(parse_ram_tier_mode(Some("AUTO")), RamTierMode::Auto);
        assert_eq!(parse_ram_tier_mode(Some("0")), RamTierMode::Disabled);
        assert_eq!(parse_ram_tier_mode(Some("off")), RamTierMode::Disabled);
        assert_eq!(parse_ram_tier_mode(Some("false")), RamTierMode::Disabled);
        assert_eq!(parse_ram_tier_mode(Some("512")), RamTierMode::FixedMb(512));
        assert_eq!(parse_ram_tier_mode(Some("2048")), RamTierMode::FixedMb(2048));

        assert!(MoeRamTier::from_mode(4, 32, 4096, 64, false, RamTierMode::Auto).is_none());
        assert!(MoeRamTier::from_mode(4, 32, 4096, 64, true, RamTierMode::Auto).is_some());
        assert!(MoeRamTier::from_mode(4, 32, 4096, 64, true, RamTierMode::Disabled).is_none());
        assert!(MoeRamTier::from_mode(4, 32, 4096, 0, true, RamTierMode::Auto).is_none());
        let t = MoeRamTier::from_mode(4, 256, 8192, 500, true, RamTierMode::FixedMb(1)).unwrap();
        assert_eq!(t.max_bytes(), 1024 * 1024);
    }

    #[test]
    fn t1_t2_demote_promote_round_trip_byte_identical_and_no_duplicates() {
        let slot_stride = 8192usize;
        let payload_len = 7500usize;
        let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
        let mut cfg = RamTierConfig::new(4, 32, slot_stride, 64 * 1024);
        cfg.chunk_bytes = 32 * 1024;
        cfg.register_global = false;
        let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

        assert_eq!(t2.bytes_resident(), 0);
        assert_eq!(t2.chunks_resident(), 0);

        let k0 = ExpertKey::new(0, 3);
        let k1 = ExpertKey::new(2, 17);
        let p0 = make_pattern(0, 3, payload_len);
        let p1 = make_pattern(2, 17, payload_len);

        assert!(t2.demote(k0, &p0, 5));
        assert!(t2.contains(k0));
        assert_eq!(t2.chunks_resident(), 1);
        assert_eq!(t2.bytes_resident(), 32 * 1024);

        assert!(t2.demote(k1, &p1, 2));
        assert!(t2.contains(k1));
        assert_eq!(t2.stats().demotions, 2);

        let mut dst = vec![0xEEu8; slot_stride];
        assert_eq!(t2.take_into(k0, &mut dst), Some(payload_len));
        assert_eq!(&dst[..payload_len], p0.as_slice());
        assert!(!t2.contains(k0), "no-duplicates: promoted key must be removed from T2");
        assert!(t2.contains(k1));

        assert_eq!(t2.take_into(k0, &mut dst), None);
        assert_eq!(t2.stats().hits, 1);
        assert_eq!(t2.stats().misses, 1);

        let mut slot_buf = vec![0u8; slot_stride];
        slot_buf[..payload_len].copy_from_slice(&p0);
        assert!(t2.swap_or_demote(k0, 9, payload_len, k1, payload_len, &mut slot_buf));
        assert_eq!(&slot_buf[..payload_len], p1.as_slice());
        assert!(t2.contains(k0));
        assert!(!t2.contains(k1));

        let mut check = vec![0u8; slot_stride];
        assert_eq!(t2.take_into(k0, &mut check), Some(payload_len));
        assert_eq!(&check[..payload_len], p0.as_slice());
        assert!(!t2.contains(k0));
    }

    #[test]
    fn lazy_chunk_growth_and_hard_cap_limits() {
        let slot_stride = 4096usize;
        let chunk_bytes = 16 * 1024usize;
        let max_bytes = 48 * 1024u64;
        let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
        let mut cfg = RamTierConfig::new(2, 64, slot_stride, max_bytes);
        cfg.chunk_bytes = chunk_bytes;
        cfg.register_global = false;
        let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

        assert_eq!(t2.chunks_resident(), 0);
        for e in 0..4u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
        }
        assert_eq!(t2.chunks_resident(), 1);

        for e in 4..8u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
        }
        assert_eq!(t2.chunks_resident(), 2);

        for e in 8..12u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
        }
        assert_eq!(t2.chunks_resident(), 3);
        assert_eq!(t2.bytes_resident(), max_bytes);

        for e in 12..20u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 2));
        }
        let st = t2.stats();
        assert_eq!(st.chunks_resident, 3);
        assert_eq!(st.bytes_resident, max_bytes);
        assert_eq!(st.slots_occupied, 12);
        assert_eq!(st.evictions, 8);
    }

    static GLOBAL_TRIM_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn shrink_under_simulated_memavailable_pressure_and_trim_hook() {
        let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let slot_stride = 4096usize;
        let chunk_bytes = 128 * 1024usize;
        let max_chunks = 6usize;
        let avail = Arc::new(AtomicU64::new(5 * GIB));

        let mut cfg = RamTierConfig::new(2, 256, slot_stride, (max_chunks * chunk_bytes) as u64);
        cfg.chunk_bytes = chunk_bytes;
        cfg.reserve_bytes = 2560 * MIB;
        cfg.turn_headroom_margin_bytes = 1536 * MIB;
        cfg.register_global = true;
        let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(12 * GIB, Arc::clone(&avail)));

        for e in 0..192u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
        }
        assert_eq!(t2.chunks_resident(), 6);

        avail.store(cfg.reserve_bytes - (2 * chunk_bytes) as u64, Ordering::Release);
        let freed = t2.check_pressure_now(3 * GIB);
        assert_eq!(freed, 2);
        assert_eq!(t2.chunks_resident(), 4);
        assert_eq!(t2.stats().chunks_freed_pressure, 2);

        assert!(t2.demote(ExpertKey::new(1, 0), &make_pattern(1, 0, slot_stride), 3));
        assert_eq!(t2.chunks_resident(), 4);

        assert_eq!(trim_all_ram_tiers(5), 0);
        assert_eq!(t2.chunks_resident(), 4);

        let freed_bytes = trim_all_ram_tiers(TRIM_LEVEL_BACKGROUND);
        assert!(freed_bytes >= (4 * chunk_bytes) as u64);
        assert_eq!(t2.chunks_resident(), 0);
        assert_eq!(t2.bytes_resident(), 0);
        assert_eq!(t2.stats().slots_occupied, 0);
        assert_eq!(t2.stats().chunks_freed_trim, 4);

        avail.store(6 * GIB, Ordering::Release);
        assert!(t2.demote(ExpertKey::new(1, 1), &make_pattern(1, 1, slot_stride), 4));
        assert_eq!(t2.chunks_resident(), 1);
        let mut out = vec![0u8; slot_stride];
        assert_eq!(t2.take_into(ExpertKey::new(1, 1), &mut out), Some(slot_stride));
        assert_eq!(out, make_pattern(1, 1, slot_stride));
    }

    #[test]
    fn zipf_stress_test_t1_t2_no_duplicates_and_byte_exact_against_file() {
        struct Rng(u64);
        impl Rng {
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

        let num_layers = 4usize;
        let num_experts = 64usize;
        let top_k = 4usize;
        let t1_cap = 32usize;
        let slot_stride = 4096usize;
        let payload_len = 3777usize;

        let mut file_blobs: Vec<Vec<u8>> = Vec::with_capacity(num_layers * num_experts);
        for l in 0..num_layers {
            for e in 0..num_experts as u32 {
                file_blobs.push(make_pattern(l, e, payload_len));
            }
        }

        let mut t1_cache = ExpertCache::new(ExpertCacheConfig::new(
            num_layers,
            num_experts,
            top_k,
            t1_cap,
        ));
        let mut t1_mem = vec![vec![0u8; slot_stride]; t1_cap];

        let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
        let mut cfg = RamTierConfig::new(
            num_layers,
            num_experts,
            slot_stride,
            (96 * slot_stride) as u64,
        );
        cfg.chunk_bytes = 32 * slot_stride;
        cfg.register_global = false;
        let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, Arc::clone(&avail)));

        let mut cdf = Vec::with_capacity(num_experts);
        let mut acc = 0.0;
        for r in 1..=num_experts {
            acc += 1.0 / (r as f64);
            cdf.push(acc);
        }
        for v in &mut cdf {
            *v /= acc;
        }

        let mut rng = Rng(0xAE60_7272_CAFE_1234);
        let mut out = [SlotDecision::Hit(0); 4];

        for step in 0..400usize {
            if step == 200 {
                avail.store(cfg.reserve_bytes - (2 * cfg.chunk_bytes) as u64, Ordering::Release);
                let _ = t2.check_pressure_now(0);
                avail.store(16 * 1024 * 1024 * 1024, Ordering::Release);
            } else if step == 300 {
                let _ = t2.trim_all();
            }

            for layer in 0..num_layers {
                let mut chosen = [0u32; 4];
                let mut k = 0;
                while k < top_k {
                    let u = rng.next_f64();
                    let eid = cdf.partition_point(|&c| c < u).min(num_experts - 1) as u32;
                    if !chosen[..k].contains(&eid) {
                        chosen[k] = eid;
                        k += 1;
                    }
                }

                t1_cache.plan_single(layer, &chosen, &mut out).unwrap();
                let evictions: Vec<_> = t1_cache.last_evictions().to_vec();

                let find_ev = |slot: usize| evictions.iter().copied().find(|ev| ev.slot == slot);

                let mut flash_misses = Vec::new();
                for (i, &dec) in out.iter().enumerate() {
                    if let SlotDecision::Miss(slot) = dec {
                        let new_key = ExpertKey::new(layer, chosen[i]);
                        if t2.contains(new_key) {
                            if let Some(ev) = find_ev(slot) {
                                let hit = t2.swap_or_demote(
                                    ev.key,
                                    ev.freq,
                                    payload_len,
                                    new_key,
                                    payload_len,
                                    &mut t1_mem[slot],
                                );
                                assert!(hit);
                            } else {
                                assert_eq!(
                                    t2.take_into(new_key, &mut t1_mem[slot]),
                                    Some(payload_len)
                                );
                            }
                        } else {
                            flash_misses.push((slot, new_key, find_ev(slot)));
                        }
                    }
                }
                for (slot, new_key, ev_opt) in flash_misses {
                    if let Some(ev) = ev_opt {
                        t2.demote(ev.key, &t1_mem[slot][..payload_len], ev.freq);
                    }
                    let blob = &file_blobs[(new_key.layer as usize) * num_experts + (new_key.expert as usize)];
                    t1_mem[slot][..payload_len].copy_from_slice(blob);
                }

                for (i, &dec) in out.iter().enumerate() {
                    let slot = dec.slot();
                    let expected = &file_blobs[layer * num_experts + chosen[i] as usize];
                    assert_eq!(
                        &t1_mem[slot][..payload_len],
                        expected.as_slice(),
                        "byte mismatch at step={step} layer={layer} expert={}",
                        chosen[i]
                    );
                }

                for s in 0..t1_cap {
                    if let Some(k) = t1_cache.slot_key(s) {
                        assert!(
                            !t2.contains(k),
                            "duplicate expert {k:?} found in both T1 (slot {s}) and T2 at step {step}"
                        );
                    }
                }
            }
        }

        let st = t2.stats();
        assert!(st.demotions > 100, "expected many demotions, got {}", st.demotions);
        assert!(st.hits > 100, "expected many T2 hits on Zipf trace, got {}", st.hits);
        assert!(st.chunks_freed_pressure > 0);
        assert!(st.chunks_freed_trim > 0);
    }

    #[test]
    fn t2_prediction_protection_prevents_eviction_and_releases_cleanly() {
        let slot_stride = 4096usize;
        let payload = 2048usize;
        let mut cfg = RamTierConfig::new(4, 32, slot_stride, (8 * slot_stride) as u64);
        cfg.chunk_bytes = 8 * slot_stride;
        cfg.reserve_bytes = 0;
        cfg.register_global = false;
        let t2 = MoeRamTier::new(cfg);

        for e in 0..8u32 {
            let blob = vec![(e + 1) as u8; payload];
            assert!(t2.demote(ExpertKey::new(0, e), &blob, 1));
        }

        let k0 = ExpertKey::new(0, 0);
        let k1 = ExpertKey::new(0, 1);
        assert!(t2.protect_predicted(k0));
        assert!(t2.contains_and_protect(k1));
        assert!(t2.is_pred_protected(k0));
        assert!(t2.is_pred_protected(k1));
        assert_eq!(t2.pred_protected_count(), 2);

        for e in 0..12u32 {
            let blob = vec![(100 + e) as u8; payload];
            assert!(t2.demote(ExpertKey::new(2, e), &blob, 0));
            assert!(t2.contains(k0), "protected T2 key k0 evicted at e={e}");
            assert!(t2.contains(k1), "protected T2 key k1 evicted at e={e}");
        }

        let mut dst = vec![0u8; payload];
        assert_eq!(t2.take_into(k0, &mut dst), Some(payload));
        assert_eq!(dst, vec![1u8; payload]);
        assert_eq!(t2.pred_protected_count(), 1);
        assert!(!t2.is_pred_protected(k0));

        assert_eq!(t2.retire_predicted_for_layer(0), 1);
        assert_eq!(t2.pred_protected_count(), 0);
        assert!(!t2.is_pred_protected(k1));

        for e in 12..24u32 {
            let blob = vec![(150 + e) as u8; payload];
            assert!(t2.demote(ExpertKey::new(3, e), &blob, 5));
        }
        assert!(!t2.contains(k1));
    }

    #[test]
    fn two_class_both_classes_filled_empty_chunk_migration_and_hard_cap() {
        let small_stride = 4096usize;
        let large_stride = 8192usize;
        let chunk_bytes = 32 * 1024usize;
        let max_bytes = (3 * chunk_bytes) as u64;
        let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));

        assert!(
            MoeRamTier::from_mode_two_class(4, 32, [4096, 8192], [10, 10], false, RamTierMode::Auto)
                .is_none()
        );
        assert!(
            MoeRamTier::from_mode_two_class(4, 32, [4096, 8192], [10, 10], true, RamTierMode::Disabled)
                .is_none()
        );
        let collapsed =
            MoeRamTier::from_mode_two_class(4, 32, [4096, 8192], [0, 10], true, RamTierMode::Auto)
                .unwrap();
        assert!(!collapsed.is_two_class());
        assert_eq!(collapsed.slot_stride(), 8192);
        let tc =
            MoeRamTier::from_mode_two_class(4, 32, [4096, 8192], [100, 100], true, RamTierMode::FixedMb(1))
                .unwrap();
        assert!(tc.is_two_class());
        assert_eq!(tc.class_strides(), [4096, 8192]);
        assert!(tc.max_chunks() >= 2);

        let mut cfg = RamTierConfig::new_two_class(4, 64, small_stride, large_stride, max_bytes);
        cfg.chunk_bytes = chunk_bytes;
        cfg.register_global = false;
        let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));
        assert!(t2.is_two_class());
        assert_eq!(t2.slots_per_chunk_for_class(0), 8);
        assert_eq!(t2.slots_per_chunk_for_class(1), 4);
        assert_eq!(t2.max_chunks(), 3);
        assert_eq!(t2.bytes_resident(), 0);

        for e in 0..16u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, 3900), 2));
        }
        for e in 0..4u32 {
            assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, 7800), 3));
        }
        assert_eq!(t2.chunks_resident_by_class(), [2, 1]);
        assert_eq!(t2.bytes_resident(), max_bytes);
        assert_eq!(t2.stats().slots_occupied, 20);
        assert_eq!(t2.stats().chunks_allocated, 3);

        for e in 16..24u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, 3900), 4));
            assert!(t2.bytes_resident() <= max_bytes);
        }
        for e in 4..8u32 {
            assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, 7800), 4));
            assert!(t2.bytes_resident() <= max_bytes);
        }
        assert_eq!(t2.chunks_resident_by_class(), [2, 1]);
        assert_eq!(t2.bytes_resident(), max_bytes);

        let mut dst = vec![0u8; large_stride];
        let mut taken = 0usize;
        for e in 0..24u32 {
            let k = ExpertKey::new(0, e);
            if let Some(len) = t2.take_into(k, &mut dst) {
                assert_eq!(len, 3900);
                assert_eq!(&dst[..len], make_pattern(0, e, 3900).as_slice());
                assert!(!t2.contains(k));
                taken += 1;
            }
        }
        assert_eq!(taken, 16);
        let allocs_before = t2.stats().chunks_allocated;
        for e in 10..14u32 {
            assert!(t2.demote(ExpertKey::new(2, e), &make_pattern(2, e, 7800), 2));
        }
        assert_eq!(t2.stats().chunks_allocated, allocs_before, "empty chunk must move without new mmap");
        assert_eq!(t2.chunks_resident_by_class(), [1, 2]);
        assert_eq!(t2.bytes_resident(), max_bytes);

        let _ = t2.trim_all();
        assert_eq!(t2.chunks_resident_by_class(), [0, 0]);
        for e in 0..24u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, 3900), 1));
        }
        assert_eq!(t2.chunks_resident_by_class(), [3, 0]);
        assert!(t2.demote(ExpertKey::new(3, 0), &make_pattern(3, 0, 7800), 5));
        assert_eq!(t2.chunks_resident_by_class(), [2, 1]);
        assert_eq!(t2.bytes_resident(), max_bytes);
        assert_eq!(t2.take_into(ExpertKey::new(3, 0), &mut dst), Some(7800));
        assert_eq!(&dst[..7800], make_pattern(3, 0, 7800).as_slice());
    }

    #[test]
    fn two_class_demote_promote_and_cross_class_swap_no_duplicates() {
        let small_stride = 4096usize;
        let large_stride = 8192usize;
        let small_len = 3700usize;
        let large_len = 7500usize;
        let chunk_bytes = 16 * 1024usize;
        let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
        let mut cfg = RamTierConfig::new_two_class(4, 32, small_stride, large_stride, (2 * chunk_bytes) as u64);
        cfg.chunk_bytes = chunk_bytes;
        cfg.register_global = false;
        let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

        let s0 = ExpertKey::new(0, 1);
        let s1 = ExpertKey::new(0, 2);
        let l0 = ExpertKey::new(1, 1);
        let l1 = ExpertKey::new(1, 2);
        let ps0 = make_pattern(0, 1, small_len);
        let ps1 = make_pattern(0, 2, small_len);
        let pl0 = make_pattern(1, 1, large_len);
        let pl1 = make_pattern(1, 2, large_len);

        assert!(t2.demote(s0, &ps0, 2));
        assert!(t2.demote(l0, &pl0, 2));
        assert_eq!(t2.chunks_resident_by_class(), [1, 1]);

        let mut buf = vec![0u8; large_stride];
        buf[..small_len].copy_from_slice(&ps1);
        assert!(t2.swap_or_demote(s1, 4, small_len, s0, small_len, &mut buf));
        assert_eq!(&buf[..small_len], ps0.as_slice());
        assert!(t2.contains(s1));
        assert!(!t2.contains(s0));

        buf.fill(0);
        buf[..large_len].copy_from_slice(&pl1);
        assert!(t2.swap_or_demote(l1, 5, large_len, s1, small_len, &mut buf));
        assert_eq!(&buf[..small_len], ps1.as_slice());
        assert!(t2.contains(l1));
        assert!(!t2.contains(s1));

        let s2 = ExpertKey::new(0, 3);
        let l2 = ExpertKey::new(1, 3);
        let ps2 = make_pattern(0, 3, small_len);
        let pl2 = make_pattern(1, 3, large_len);
        assert!(t2.demote(s2, &ps2, 1));
        assert_eq!(t2.stats().slots_occupied, 3);
        buf.fill(0);
        buf[..large_len].copy_from_slice(&pl2);
        assert!(t2.swap_or_demote(l2, 6, large_len, s2, small_len, &mut buf));
        assert_eq!(&buf[..small_len], ps2.as_slice());
        assert!(t2.contains(l2));
        assert!(!t2.contains(s2));
        assert!(t2.bytes_resident() <= (2 * chunk_bytes) as u64);

        buf.fill(0);
        assert_eq!(t2.take_into(l2, &mut buf), Some(large_len));
        assert_eq!(&buf[..large_len], pl2.as_slice());
        assert!(!t2.contains(l2));
    }

    #[test]
    fn two_class_pressure_release_and_trim_both_classes() {
        let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let small_stride = 4096usize;
        let large_stride = 8192usize;
        let chunk_bytes = 64 * 1024usize;
        let max_chunks = 4usize;
        let avail = Arc::new(AtomicU64::new(5 * GIB));

        let mut cfg = RamTierConfig::new_two_class(
            4,
            128,
            small_stride,
            large_stride,
            (max_chunks * chunk_bytes) as u64,
        );
        cfg.chunk_bytes = chunk_bytes;
        cfg.reserve_bytes = 2560 * MIB;
        cfg.turn_headroom_margin_bytes = 1536 * MIB;
        cfg.register_global = true;
        let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(12 * GIB, Arc::clone(&avail)));

        for e in 0..32u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, small_stride), 1));
        }
        for e in 0..16u32 {
            assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, large_stride), 2));
        }
        assert_eq!(t2.chunks_resident_by_class(), [2, 2]);
        assert_eq!(t2.bytes_resident(), (4 * chunk_bytes) as u64);

        avail.store(cfg.reserve_bytes - (2 * chunk_bytes) as u64, Ordering::Release);
        assert_eq!(t2.check_pressure_now(3 * GIB), 2);
        assert_eq!(t2.chunks_resident(), 2);
        assert_eq!(t2.chunks_resident_by_class(), [0, 2]);
        assert_eq!(t2.stats().chunks_freed_pressure, 2);

        assert!(t2.demote(ExpertKey::new(2, 0), &make_pattern(2, 0, small_stride), 3));
        assert_eq!(t2.chunks_resident(), 2);
        assert_eq!(t2.chunks_resident_by_class(), [1, 1]);

        let freed = trim_all_ram_tiers(TRIM_LEVEL_BACKGROUND);
        assert!(freed >= (2 * chunk_bytes) as u64);
        assert_eq!(t2.chunks_resident(), 0);
        assert_eq!(t2.chunks_resident_by_class(), [0, 0]);
        assert_eq!(t2.bytes_resident(), 0);
        assert_eq!(t2.stats().slots_occupied, 0);
    }

    #[test]
    fn two_class_zipf_stress_t1_t2_no_duplicates_and_byte_exact() {
        use crate::moe_cache::TwoPoolExpertCache;

        struct Rng(u64);
        impl Rng {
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

        let num_layers = 4usize;
        let num_experts = 48usize;
        let top_k = 4usize;
        let small_stride = 4096usize;
        let large_stride = 8192usize;
        let small_payload = 3800usize;
        let large_payload = 7600usize;

        let mut key_classes = vec![0u8; num_layers * num_experts];
        let mut file_blobs: Vec<Vec<u8>> = Vec::with_capacity(num_layers * num_experts);
        for l in 0..num_layers {
            for e in 0..num_experts {
                let cls = usize::from(e % 3 == 0);
                key_classes[l * num_experts + e] = cls as u8;
                let len = if cls == 0 { small_payload } else { large_payload };
                file_blobs.push(make_pattern(l, e as u32, len));
            }
        }

        let caps = [20usize, 12usize];
        let mut t1 = TwoPoolExpertCache::new(
            num_layers,
            num_experts,
            top_k,
            caps,
            key_classes.clone(),
            top_k,
        );
        let mut t1_mem = vec![vec![0u8; large_stride]; caps[0] + caps[1]];

        let chunk_bytes = 64 * 1024usize;
        let max_bytes = (4 * chunk_bytes) as u64;
        let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
        let mut cfg = RamTierConfig::new_two_class(
            num_layers,
            num_experts,
            small_stride,
            large_stride,
            max_bytes,
        );
        cfg.chunk_bytes = chunk_bytes;
        cfg.register_global = false;
        let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, Arc::clone(&avail)));

        let mut cdf = Vec::with_capacity(num_experts);
        let mut acc = 0.0;
        for r in 1..=num_experts {
            acc += 1.0 / (r as f64);
            cdf.push(acc);
        }
        for v in &mut cdf {
            *v /= acc;
        }

        let mut rng = Rng(0x2C1A_5572_BEEF_9001);
        let mut out = [SlotDecision::Hit(0); 4];
        let mut chosen = [0u32; 4];

        for step in 0..350usize {
            if step == 175 {
                avail.store(cfg.reserve_bytes - (2 * chunk_bytes) as u64, Ordering::Release);
                let _ = t2.check_pressure_now(0);
                avail.store(16 * 1024 * 1024 * 1024, Ordering::Release);
            } else if step == 260 {
                let _ = t2.trim_all();
            }

            for layer in 0..num_layers {
                let mut k = 0;
                while k < top_k {
                    let u = rng.next_f64();
                    let eid = cdf.partition_point(|&c| c < u).min(num_experts - 1) as u32;
                    if !chosen[..k].contains(&eid) {
                        chosen[k] = eid;
                        k += 1;
                    }
                }
                t1.plan_single(layer, &chosen, &mut out).unwrap();
                let evictions: Vec<_> = t1.last_evictions().to_vec();
                let find_ev = |slot: usize| evictions.iter().copied().find(|ev| ev.slot == slot);

                let mut flash_misses = Vec::new();
                for (i, &dec) in out.iter().enumerate() {
                    if let SlotDecision::Miss(slot) = dec {
                        let nk = ExpertKey::new(layer, chosen[i]);
                        let nlen = file_blobs[layer * num_experts + chosen[i] as usize].len();
                        if t2.contains(nk) {
                            if let Some(ev) = find_ev(slot) {
                                let olen =
                                    file_blobs[ev.key.layer as usize * num_experts + ev.key.expert as usize].len();
                                assert!(t2.swap_or_demote(
                                    ev.key,
                                    ev.freq,
                                    olen,
                                    nk,
                                    nlen,
                                    &mut t1_mem[slot],
                                ));
                            } else {
                                assert_eq!(t2.take_into(nk, &mut t1_mem[slot]), Some(nlen));
                            }
                        } else {
                            flash_misses.push((slot, nk, nlen, find_ev(slot)));
                        }
                    }
                }
                for (slot, nk, nlen, ev_opt) in flash_misses {
                    if let Some(ev) = ev_opt {
                        let olen =
                            file_blobs[ev.key.layer as usize * num_experts + ev.key.expert as usize].len();
                        t2.demote(ev.key, &t1_mem[slot][..olen], ev.freq);
                    }
                    let blob = &file_blobs[nk.layer as usize * num_experts + nk.expert as usize];
                    t1_mem[slot][..nlen].copy_from_slice(blob);
                }

                assert!(t2.bytes_resident() <= max_bytes);
                for (i, &dec) in out.iter().enumerate() {
                    let slot = dec.slot();
                    let expected = &file_blobs[layer * num_experts + chosen[i] as usize];
                    assert_eq!(&t1_mem[slot][..expected.len()], expected.as_slice());
                }
                for s in 0..(caps[0] + caps[1]) {
                    if let Some(k) = t1.slot_key(s) {
                        assert!(
                            !t2.contains(k),
                            "duplicate expert {k:?} in both T1 (slot {s}) and T2 at step {step}"
                        );
                    }
                }
            }
        }

        let st = t2.stats();
        let by_cls = t2.chunks_resident_by_class();
        assert!(by_cls[0] > 0 && by_cls[1] > 0, "expected both classes active, got {by_cls:?}");
        assert!(st.hits > 100);
        assert!(st.chunks_freed_pressure > 0);
        assert!(st.chunks_freed_trim > 0);
    }
}
