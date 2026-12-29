use super::*;
use std::alloc::{Layout, alloc, dealloc};
use std::fs::File;
use std::path::Path;
use std::sync::Condvar;
use std::thread::{self, JoinHandle};
use std::time::Duration;

const PREWARM_ALIGN: usize = 4096;
const DEFAULT_RESUME_GRACE_MS: u64 = 25;
const DEFAULT_HEADROOM_INTERVAL_BYTES: usize = 4 * 1024 * 1024;
const HVX_ZERO_TAIL_BYTES: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrewarmStatus {
    #[default]
    Disabled,
    Running,
    Complete,
    CapReached,
    Pressure,
    Stopped,
}

impl PrewarmStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Running => "running",
            Self::Complete => "complete",
            Self::CapReached => "cap_reached",
            Self::Pressure => "pressure",
            Self::Stopped => "stopped",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrewarmStats {
    pub experts_total: u64,
    pub experts_prewarmed: u64,
    pub t1_experts: u64,
    pub t2_experts: u64,
    pub bytes_prewarmed: u64,
    pub elapsed_ms: u64,
    pub active_ms: u64,
    pub status: PrewarmStatus,
}

impl PrewarmStats {
    #[inline]
    pub fn active_mb_per_s(&self) -> f64 {
        if self.active_ms == 0 || self.bytes_prewarmed == 0 {
            0.0
        } else {
            (self.bytes_prewarmed as f64 / (1024.0 * 1024.0)) / (self.active_ms as f64 / 1000.0)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrewarmEntry {
    pub key: ExpertKey,
    pub file_offset: u64,
    pub payload_len: u32,
    pub padded_len: u32,
    pub pool_class: u8,
}

pub struct PrewarmT1Slot {
    pub slot_idx: usize,
    pub ptr: *mut u8,
    pub stride: usize,
    pub pool_class: u8,
}

// SAFETY: Ownership of the raw T1 slot buffer is transferred exclusively through `PrewarmT1Bridge`.
unsafe impl Send for PrewarmT1Slot {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrewarmT1Completed {
    pub slot_idx: usize,
    pub key: ExpertKey,
    pub payload_len: usize,
}

type PostWriteFn = Box<dyn Fn(&mut [u8], usize, ExpertKey) + Send>;

struct PrewarmT1BridgeInner {
    num_layers: usize,
    num_experts: usize,
    free_slots: Vec<Vec<PrewarmT1Slot>>,
    completed: Vec<PrewarmT1Completed>,
    resident_keys: Vec<u64>,
}

pub struct PrewarmT1Bridge {
    inner: Mutex<PrewarmT1BridgeInner>,
    post_write: Mutex<Option<PostWriteFn>>,
}

impl PrewarmT1Bridge {
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        num_classes: usize,
        mut initial_free_slots: Vec<Vec<PrewarmT1Slot>>,
        post_write: Option<PostWriteFn>,
    ) -> Self {
        let eff_classes = num_classes.max(1);
        if initial_free_slots.len() < eff_classes {
            initial_free_slots.resize_with(eff_classes, Vec::new);
        }
        let total_keys = num_layers.saturating_mul(num_experts);
        let words = total_keys.div_ceil(64);
        Self {
            inner: Mutex::new(PrewarmT1BridgeInner {
                num_layers,
                num_experts,
                free_slots: initial_free_slots,
                completed: Vec::new(),
                resident_keys: vec![0u64; words],
            }),
            post_write: Mutex::new(post_write),
        }
    }

    pub fn drain_completed(&self) -> Vec<PrewarmT1Completed> {
        let mut inner = self.inner.lock().unwrap();
        std::mem::take(&mut inner.completed)
    }

    pub fn clear_free_slots(&self) {
        let mut inner = self.inner.lock().unwrap();
        for bucket in &mut inner.free_slots {
            bucket.clear();
        }
    }

    pub fn set_free_slots(&self, mut free_slots: Vec<Vec<PrewarmT1Slot>>) {
        let mut inner = self.inner.lock().unwrap();
        if free_slots.len() < inner.free_slots.len() {
            free_slots.resize_with(inner.free_slots.len(), Vec::new);
        }
        inner.free_slots = free_slots;
    }

    pub fn mark_resident(&self, key: ExpertKey) {
        let mut inner = self.inner.lock().unwrap();
        if (key.layer as usize) >= inner.num_layers
            || (key.expert as usize) >= inner.num_experts
        {
            return;
        }
        let idx = (key.layer as usize) * inner.num_experts + (key.expert as usize);
        inner.resident_keys[idx / 64] |= 1u64 << (idx % 64);
    }

    pub fn is_resident(&self, key: ExpertKey) -> bool {
        let inner = self.inner.lock().unwrap();
        if (key.layer as usize) >= inner.num_layers
            || (key.expert as usize) >= inner.num_experts
        {
            return false;
        }
        let idx = (key.layer as usize) * inner.num_experts + (key.expert as usize);
        (inner.resident_keys[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    pub fn has_any_free_slot(&self) -> bool {
        let inner = self.inner.lock().unwrap();
        inner.free_slots.iter().any(|b| !b.is_empty())
    }

    fn pop_free_slot(&self, pool_class: usize, min_stride: usize) -> Option<PrewarmT1Slot> {
        let mut inner = self.inner.lock().unwrap();
        let bucket = inner.free_slots.get_mut(pool_class)?;
        let pos = bucket.iter().rposition(|s| s.stride >= min_stride)?;
        Some(bucket.swap_remove(pos))
    }

    fn push_free_slot(&self, slot: PrewarmT1Slot) {
        let mut inner = self.inner.lock().unwrap();
        let cls = slot.pool_class as usize;
        if cls < inner.free_slots.len() {
            inner.free_slots[cls].push(slot);
        }
    }

    fn record_completed(&self, completed: PrewarmT1Completed) {
        let mut inner = self.inner.lock().unwrap();
        let key = completed.key;
        if (key.layer as usize) < inner.num_layers
            && (key.expert as usize) < inner.num_experts
        {
            let idx = (key.layer as usize) * inner.num_experts + (key.expert as usize);
            inner.resident_keys[idx / 64] |= 1u64 << (idx % 64);
        }
        inner.completed.push(completed);
    }
}

pub struct PrewarmConfig {
    pub path: Option<PathBuf>,
    pub entries: Vec<PrewarmEntry>,
    pub use_direct_io: bool,
    pub resume_grace_ms: u64,
    pub headroom_check_interval_bytes: usize,
    pub t1_bridge: Option<Arc<PrewarmT1Bridge>>,
    pub pinned_bytes: u64,
}

impl Default for PrewarmConfig {
    fn default() -> Self {
        Self {
            path: None,
            entries: Vec::new(),
            use_direct_io: true,
            resume_grace_ms: DEFAULT_RESUME_GRACE_MS,
            headroom_check_interval_bytes: DEFAULT_HEADROOM_INTERVAL_BYTES,
            t1_bridge: None,
            pinned_bytes: 0,
        }
    }
}

struct PrewarmControl {
    fg_active: usize,
    paused_ack: bool,
    stop: bool,
    done: bool,
    active_dur: Duration,
    active_segment_start: Option<Instant>,
    stats: PrewarmStats,
}

struct PrewarmShared {
    ctrl: Mutex<PrewarmControl>,
    cv: Condvar,
    started_at: Instant,
}

pub struct PrewarmPauseGuard<'a> {
    shared: &'a PrewarmShared,
}

impl Drop for PrewarmPauseGuard<'_> {
    fn drop(&mut self) {
        let mut ctrl = self.shared.ctrl.lock().unwrap();
        ctrl.fg_active = ctrl.fg_active.saturating_sub(1);
        if ctrl.fg_active == 0 {
            self.shared.cv.notify_all();
        }
    }
}

pub struct OwnedPrewarmPauseGuard {
    shared: Arc<PrewarmShared>,
}

impl Drop for OwnedPrewarmPauseGuard {
    fn drop(&mut self) {
        let mut ctrl = self.shared.ctrl.lock().unwrap();
        ctrl.fg_active = ctrl.fg_active.saturating_sub(1);
        if ctrl.fg_active == 0 {
            self.shared.cv.notify_all();
        }
    }
}

pub struct RamTierPrewarmer {
    shared: Arc<PrewarmShared>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl RamTierPrewarmer {
    pub fn disabled() -> Self {
        Self {
            shared: Arc::new(PrewarmShared {
                ctrl: Mutex::new(PrewarmControl {
                    fg_active: 0,
                    paused_ack: true,
                    stop: false,
                    done: true,
                    active_dur: Duration::ZERO,
                    active_segment_start: None,
                    stats: PrewarmStats {
                        status: PrewarmStatus::Disabled,
                        ..PrewarmStats::default()
                    },
                }),
                cv: Condvar::new(),
                started_at: Instant::now(),
            }),
            handle: Mutex::new(None),
        }
    }

    pub fn start(ram_tier: Arc<MoeRamTier>, mut cfg: PrewarmConfig) -> Self {
        if cfg.entries.is_empty() {
            return Self {
                shared: Arc::new(PrewarmShared {
                    ctrl: Mutex::new(PrewarmControl {
                        fg_active: 0,
                        paused_ack: true,
                        stop: false,
                        done: true,
                        active_dur: Duration::ZERO,
                        active_segment_start: None,
                        stats: PrewarmStats {
                            status: PrewarmStatus::Complete,
                            ..PrewarmStats::default()
                        },
                    }),
                    cv: Condvar::new(),
                    started_at: Instant::now(),
                }),
                handle: Mutex::new(None),
            };
        }

        cfg.entries
            .sort_unstable_by_key(|e| (e.file_offset, e.key.layer, e.key.expert));
        let experts_total = cfg.entries.len() as u64;
        let started_at = Instant::now();
        let shared = Arc::new(PrewarmShared {
            ctrl: Mutex::new(PrewarmControl {
                fg_active: 0,
                paused_ack: false,
                stop: false,
                done: false,
                active_dur: Duration::ZERO,
                active_segment_start: Some(started_at),
                stats: PrewarmStats {
                    experts_total,
                    status: PrewarmStatus::Running,
                    ..PrewarmStats::default()
                },
            }),
            cv: Condvar::new(),
            started_at,
        });

        let thread_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("aegon-prewarm".to_string())
            .spawn(move || run_prewarm_loop(thread_shared, ram_tier, cfg));

        match handle {
            Ok(jh) => Self {
                shared,
                handle: Mutex::new(Some(jh)),
            },
            Err(_) => {
                let mut ctrl = shared.ctrl.lock().unwrap();
                ctrl.active_segment_start = None;
                ctrl.done = true;
                ctrl.paused_ack = true;
                ctrl.stats.status = PrewarmStatus::Stopped;
                drop(ctrl);
                Self {
                    shared,
                    handle: Mutex::new(None),
                }
            }
        }
    }

    pub fn enter_foreground(&self) -> PrewarmPauseGuard<'_> {
        let mut ctrl = self.shared.ctrl.lock().unwrap();
        ctrl.fg_active = ctrl.fg_active.saturating_add(1);
        self.shared.cv.notify_all();
        while !ctrl.paused_ack && !ctrl.done {
            ctrl = self.shared.cv.wait(ctrl).unwrap();
        }
        PrewarmPauseGuard {
            shared: &self.shared,
        }
    }

    pub fn enter_foreground_owned(&self) -> OwnedPrewarmPauseGuard {
        let mut ctrl = self.shared.ctrl.lock().unwrap();
        ctrl.fg_active = ctrl.fg_active.saturating_add(1);
        self.shared.cv.notify_all();
        while !ctrl.paused_ack && !ctrl.done {
            ctrl = self.shared.cv.wait(ctrl).unwrap();
        }
        OwnedPrewarmPauseGuard {
            shared: Arc::clone(&self.shared),
        }
    }

    pub fn stats(&self) -> PrewarmStats {
        let ctrl = self.shared.ctrl.lock().unwrap();
        let mut stats = ctrl.stats;
        if !ctrl.done {
            let now = Instant::now();
            let elapsed_dur = now.saturating_duration_since(self.shared.started_at);
            let mut active_dur = ctrl.active_dur;
            if let Some(seg_start) = ctrl.active_segment_start {
                active_dur = active_dur.saturating_add(now.saturating_duration_since(seg_start));
            }
            let active_dur = active_dur.min(elapsed_dur);
            stats.elapsed_ms = elapsed_dur.as_millis() as u64;
            stats.active_ms = active_dur.as_millis() as u64;
        }
        stats
    }

    pub fn is_done(&self) -> bool {
        self.shared.ctrl.lock().unwrap().done
    }

    pub fn wait_until_done(&self) {
        let mut ctrl = self.shared.ctrl.lock().unwrap();
        while !ctrl.done {
            ctrl = self.shared.cv.wait(ctrl).unwrap();
        }
    }

    pub fn stop(&self) {
        {
            let mut ctrl = self.shared.ctrl.lock().unwrap();
            ctrl.stop = true;
            self.shared.cv.notify_all();
        }
        let jh = self.handle.lock().unwrap().take();
        if let Some(handle) = jh {
            let _ = handle.join();
        }
    }
}

impl Drop for RamTierPrewarmer {
    fn drop(&mut self) {
        self.stop();
    }
}

struct AlignedScratch {
    ptr: *mut u8,
    cap: usize,
}

impl AlignedScratch {
    const fn new() -> Self {
        Self {
            ptr: ptr::null_mut(),
            cap: 0,
        }
    }

    fn ensure_len(&mut self, needed: usize) -> io::Result<&mut [u8]> {
        let aligned = needed.max(PREWARM_ALIGN).next_multiple_of(PREWARM_ALIGN);
        if self.ptr.is_null() || self.cap < aligned {
            if !self.ptr.is_null() {
                let old_layout = Layout::from_size_align(self.cap, PREWARM_ALIGN).unwrap();
                // SAFETY: `self.ptr` was allocated with `old_layout`.
                unsafe { dealloc(self.ptr, old_layout) };
                self.ptr = ptr::null_mut();
                self.cap = 0;
            }
            let layout = Layout::from_size_align(aligned, PREWARM_ALIGN)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            // SAFETY: `layout` has non-zero aligned size.
            let p = unsafe { alloc(layout) };
            if p.is_null() {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "failed to allocate prewarm scratch buffer",
                ));
            }
            self.ptr = p;
            self.cap = aligned;
        }
        // SAFETY: `self.ptr` owns `self.cap >= aligned` valid writable bytes.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) })
    }
}

impl Drop for AlignedScratch {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let layout = Layout::from_size_align(self.cap, PREWARM_ALIGN).unwrap();
            // SAFETY: `self.ptr` was allocated with `layout`.
            unsafe { dealloc(self.ptr, layout) };
            self.ptr = ptr::null_mut();
            self.cap = 0;
        }
    }
}

struct PrewarmReader {
    direct: Option<File>,
    buffered: Option<File>,
    fadvise_pending: Vec<(u64, u64)>,
    fadvise_bytes: usize,
    fadvise_interval: usize,
    evict_buffered: bool,
}

impl PrewarmReader {
    fn open(path: &Path, use_direct_io: bool, fadvise_interval: usize, evict_buffered: bool) -> Self {
        let direct = if use_direct_io {
            open_odirect(path).ok()
        } else {
            None
        };
        let buffered = File::open(path).ok();
        if let Some(ref f) = buffered {
            advise_sequential(f);
        }
        Self {
            direct,
            buffered,
            fadvise_pending: Vec::new(),
            fadvise_bytes: 0,
            fadvise_interval: fadvise_interval.max(PREWARM_ALIGN),
            evict_buffered,
        }
    }

    fn is_available(&self) -> bool {
        self.direct.is_some() || self.buffered.is_some()
    }

    fn read_entry<'a>(
        &mut self,
        scratch: &'a mut AlignedScratch,
        entry: &PrewarmEntry,
    ) -> io::Result<&'a [u8]> {
        let payload_len = entry.payload_len as usize;
        if payload_len == 0 {
            return Ok(&[]);
        }
        let padded_len = (entry.padded_len as usize).max(payload_len);
        let file_aligned = entry.file_offset.is_multiple_of(PREWARM_ALIGN as u64)
            && padded_len.is_multiple_of(PREWARM_ALIGN);

        let mut direct_done = false;
        let alloc_len = if file_aligned && self.direct.is_some() {
            padded_len
        } else {
            payload_len
        };
        let buf = scratch.ensure_len(alloc_len)?;

        if file_aligned && let Some(ref df) = self.direct {
            match pread_exact(df, entry.file_offset, &mut buf[..padded_len]) {
                Ok(()) => {
                    direct_done = true;
                }
                Err(e) if matches!(e.raw_os_error(), Some(1 | 22 | 95)) => {
                    self.direct = None;
                }
                Err(e) => return Err(e),
            }
        }

        if !direct_done {
            let Some(ref bf) = self.buffered else {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "prewarm buffered file unavailable",
                ));
            };
            pread_exact(bf, entry.file_offset, &mut buf[..payload_len])?;
            if self.evict_buffered {
                self.fadvise_pending
                    .push((entry.file_offset, padded_len as u64));
                self.fadvise_bytes = self.fadvise_bytes.saturating_add(padded_len);
                if self.fadvise_bytes >= self.fadvise_interval {
                    self.flush_fadvise();
                }
            }
        }
        Ok(&buf[..payload_len])
    }

    fn flush_fadvise(&mut self) {
        if let Some(ref bf) = self.buffered {
            for (off, len) in self.fadvise_pending.drain(..) {
                advise_dontneed(bf, off, len);
            }
        } else {
            self.fadvise_pending.clear();
        }
        self.fadvise_bytes = 0;
    }
}

impl Drop for PrewarmReader {
    fn drop(&mut self) {
        if self.evict_buffered && !self.fadvise_pending.is_empty() {
            self.flush_fadvise();
        }
    }
}

fn check_stop_and_wait_paused(shared: &PrewarmShared, resume_grace: Duration) -> bool {
    let mut ctrl = shared.ctrl.lock().unwrap();
    if ctrl.stop {
        return true;
    }
    if ctrl.fg_active == 0 {
        return false;
    }
    if let Some(seg_start) = ctrl.active_segment_start.take() {
        ctrl.active_dur = ctrl
            .active_dur
            .saturating_add(Instant::now().saturating_duration_since(seg_start));
    }
    ctrl.paused_ack = true;
    shared.cv.notify_all();
    loop {
        while ctrl.fg_active > 0 && !ctrl.stop {
            ctrl = shared.cv.wait(ctrl).unwrap();
        }
        if ctrl.stop {
            return true;
        }
        if resume_grace.is_zero() {
            break;
        }
        let deadline = Instant::now() + resume_grace;
        let mut interrupted = false;
        while !ctrl.stop && ctrl.fg_active == 0 {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (next_ctrl, _) = shared
                .cv
                .wait_timeout(ctrl, deadline.saturating_duration_since(now))
                .unwrap();
            ctrl = next_ctrl;
            if ctrl.fg_active > 0 {
                interrupted = true;
                break;
            }
        }
        if ctrl.stop {
            return true;
        }
        if !interrupted && ctrl.fg_active == 0 {
            break;
        }
    }
    ctrl.paused_ack = false;
    ctrl.active_segment_start = Some(Instant::now());
    false
}

fn is_stopped(shared: &PrewarmShared) -> bool {
    shared.ctrl.lock().unwrap().stop
}

fn run_prewarm_loop(shared: Arc<PrewarmShared>, ram_tier: Arc<MoeRamTier>, cfg: PrewarmConfig) {
    lower_thread_priority();
    let initial_cap_shrinks = ram_tier.cap_shrinks();
    let resume_grace = Duration::from_millis(cfg.resume_grace_ms);
    let is_page_cache = ram_tier.is_page_cache();
    let mut reader = cfg.path.as_deref().map(|p| {
        PrewarmReader::open(
            p,
            cfg.use_direct_io,
            cfg.headroom_check_interval_bytes,
            !is_page_cache,
        )
    });
    let mut scratch = AlignedScratch::new();
    let mut pc_scratch: Vec<u8> = Vec::new();
    let mut final_status = PrewarmStatus::Complete;
    let mut t2_stop_reason: Option<PrewarmStatus> = None;
    let mut rebalanced_on_cap = false;

    if !is_page_cache && !reader.as_ref().is_some_and(PrewarmReader::is_available) {
        final_status = PrewarmStatus::Stopped;
    } else {
        for entry in &cfg.entries {
            if check_stop_and_wait_paused(&shared, resume_grace) {
                final_status = PrewarmStatus::Stopped;
                break;
            }
            let can_fill_t1 = cfg
                .t1_bridge
                .as_deref()
                .is_some_and(PrewarmT1Bridge::has_any_free_slot)
                && reader.as_ref().is_some_and(PrewarmReader::is_available);
            if t2_stop_reason.is_none() && ram_tier.cap_shrinks() > initial_cap_shrinks {
                t2_stop_reason = Some(PrewarmStatus::Pressure);
            }
            if t2_stop_reason.is_some() && !can_fill_t1 {
                break;
            }
            let payload_len = entry.payload_len as usize;
            if payload_len == 0 {
                continue;
            }
            if let Some(ref bridge) = cfg.t1_bridge
                && bridge.is_resident(entry.key)
            {
                continue;
            }
            if ram_tier.contains(entry.key) {
                continue;
            }

            if let Some(ref bridge) = cfg.t1_bridge
                && reader.as_ref().is_some_and(PrewarmReader::is_available)
                && let Some(slot) = bridge.pop_free_slot(entry.pool_class as usize, payload_len)
            {
                let Some(ref mut r) = reader else {
                    bridge.push_free_slot(slot);
                    continue;
                };
                let read_res = r.read_entry(&mut scratch, entry);
                let Ok(bytes) = read_res else {
                    bridge.push_free_slot(slot);
                    continue;
                };
                if is_stopped(&shared) {
                    bridge.push_free_slot(slot);
                    final_status = PrewarmStatus::Stopped;
                    break;
                }
                let tail_end = payload_len.saturating_add(HVX_ZERO_TAIL_BYTES).min(slot.stride);
                // SAFETY: `slot.ptr` is exclusively owned after `pop_free_slot` with length `slot.stride >= tail_end >= payload_len`.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), slot.ptr, payload_len);
                    if tail_end > payload_len {
                        ptr::write_bytes(slot.ptr.add(payload_len), 0, tail_end - payload_len);
                    }
                }
                if let Some(f) = bridge.post_write.lock().unwrap().as_ref() {
                    // SAFETY: `slot.ptr` is exclusively owned with length `slot.stride`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(slot.ptr, slot.stride) };
                    f(dst, payload_len, entry.key);
                }
                crate::moe_prefetch::cache_write_back(slot.ptr, tail_end);
                bridge.record_completed(PrewarmT1Completed {
                    slot_idx: slot.slot_idx,
                    key: entry.key,
                    payload_len,
                });
                let mut ctrl = shared.ctrl.lock().unwrap();
                ctrl.stats.t1_experts = ctrl.stats.t1_experts.saturating_add(1);
                ctrl.stats.experts_prewarmed = ctrl.stats.experts_prewarmed.saturating_add(1);
                ctrl.stats.bytes_prewarmed =
                    ctrl.stats.bytes_prewarmed.saturating_add(payload_len as u64);
                continue;
            }

            if t2_stop_reason.is_some() {
                continue;
            }

            let outcome = if is_page_cache {
                let first = ram_tier.try_prewarm_page_cache(entry.key, &mut pc_scratch);
                if first == PrewarmInsertOutcome::CapReached && !rebalanced_on_cap {
                    rebalanced_on_cap = true;
                    let reb = ram_tier.rebalance_for_turn(cfg.pinned_bytes);
                    if reb.shrunk || ram_tier.cap_shrinks() > initial_cap_shrinks {
                        PrewarmInsertOutcome::MemoryPressure
                    } else {
                        ram_tier.try_prewarm_page_cache(entry.key, &mut pc_scratch)
                    }
                } else {
                    first
                }
            } else {
                let mut headroom = ram_tier.check_prewarm_headroom(payload_len);
                if headroom == PrewarmInsertOutcome::CapReached && !rebalanced_on_cap {
                    rebalanced_on_cap = true;
                    let reb = ram_tier.rebalance_for_turn(cfg.pinned_bytes);
                    if reb.shrunk || ram_tier.cap_shrinks() > initial_cap_shrinks {
                        headroom = PrewarmInsertOutcome::MemoryPressure;
                    } else {
                        headroom = ram_tier.check_prewarm_headroom(payload_len);
                    }
                }
                match headroom {
                    PrewarmInsertOutcome::Inserted => {}
                    PrewarmInsertOutcome::CapReached => {
                        t2_stop_reason = Some(PrewarmStatus::CapReached);
                        if can_fill_t1 {
                            continue;
                        }
                        break;
                    }
                    PrewarmInsertOutcome::MemoryPressure => {
                        t2_stop_reason = Some(PrewarmStatus::Pressure);
                        if can_fill_t1 {
                            continue;
                        }
                        break;
                    }
                    PrewarmInsertOutcome::UnsupportedSize
                    | PrewarmInsertOutcome::AlreadyPresent => continue,
                }
                let Some(ref mut r) = reader else {
                    final_status = PrewarmStatus::Stopped;
                    break;
                };
                let Ok(bytes) = r.read_entry(&mut scratch, entry) else {
                    continue;
                };
                if is_stopped(&shared) {
                    final_status = PrewarmStatus::Stopped;
                    break;
                }
                if ram_tier.cap_shrinks() > initial_cap_shrinks {
                    t2_stop_reason = Some(PrewarmStatus::Pressure);
                    if can_fill_t1 {
                        continue;
                    }
                    break;
                }
                let first = ram_tier.try_prewarm_insert_anon(entry.key, bytes);
                if first == PrewarmInsertOutcome::CapReached && !rebalanced_on_cap {
                    rebalanced_on_cap = true;
                    let reb = ram_tier.rebalance_for_turn(cfg.pinned_bytes);
                    if reb.shrunk || ram_tier.cap_shrinks() > initial_cap_shrinks {
                        PrewarmInsertOutcome::MemoryPressure
                    } else {
                        ram_tier.try_prewarm_insert_anon(entry.key, bytes)
                    }
                } else {
                    first
                }
            };

            match outcome {
                PrewarmInsertOutcome::Inserted => {
                    let mut ctrl = shared.ctrl.lock().unwrap();
                    ctrl.stats.t2_experts = ctrl.stats.t2_experts.saturating_add(1);
                    ctrl.stats.experts_prewarmed = ctrl.stats.experts_prewarmed.saturating_add(1);
                    ctrl.stats.bytes_prewarmed =
                        ctrl.stats.bytes_prewarmed.saturating_add(payload_len as u64);
                }
                PrewarmInsertOutcome::AlreadyPresent | PrewarmInsertOutcome::UnsupportedSize => {
                    continue;
                }
                PrewarmInsertOutcome::CapReached => {
                    t2_stop_reason = Some(PrewarmStatus::CapReached);
                    if !can_fill_t1 {
                        break;
                    }
                }
                PrewarmInsertOutcome::MemoryPressure => {
                    t2_stop_reason = Some(PrewarmStatus::Pressure);
                    if !can_fill_t1 {
                        break;
                    }
                }
            }
        }
        if final_status == PrewarmStatus::Complete
            && let Some(reason) = t2_stop_reason
        {
            final_status = reason;
        }
    }

    drop(reader);
    drop(scratch);
    drop(pc_scratch);
    let mut ctrl = shared.ctrl.lock().unwrap();
    let now = Instant::now();
    if let Some(seg_start) = ctrl.active_segment_start.take() {
        ctrl.active_dur = ctrl
            .active_dur
            .saturating_add(now.saturating_duration_since(seg_start));
    }
    let elapsed_dur = now.saturating_duration_since(shared.started_at);
    let active_dur = ctrl.active_dur.min(elapsed_dur);
    ctrl.stats.status = final_status;
    ctrl.stats.elapsed_ms = elapsed_dur.as_millis() as u64;
    ctrl.stats.active_ms = active_dur.as_millis() as u64;
    ctrl.done = true;
    ctrl.paused_ack = true;
    shared.cv.notify_all();
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn lower_thread_priority() {
    unsafe extern "C" {
        fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    }
    const PRIO_PROCESS: i32 = 0;
    // SAFETY: lowers nice priority of the calling prewarm thread only.
    unsafe {
        let _ = setpriority(PRIO_PROCESS, 0, 10);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn lower_thread_priority() {}

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn open_odirect(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_arch = "aarch64")]
    const O_DIRECT: i32 = 0o200000;
    #[cfg(target_arch = "x86_64")]
    const O_DIRECT: i32 = 0o040000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(path)
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
fn open_odirect(_path: &Path) -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "O_DIRECT unsupported on this target",
    ))
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn advise_sequential(file: &File) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_SEQUENTIAL: i32 = 2;
    // SAFETY: `file` is an open read-only descriptor; `posix_fadvise` only hints kernel readahead.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_SEQUENTIAL);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn advise_sequential(_file: &File) {}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn advise_dontneed(file: &File, offset: u64, len: u64) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    let off = offset.min(i64::MAX as u64) as i64;
    let sz = len.min(i64::MAX as u64) as i64;
    // SAFETY: `file` is an open read-only descriptor; `posix_fadvise` only hints kernel page eviction.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), off, sz, POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn advise_dontneed(_file: &File, _offset: u64, _len: u64) {}

#[cfg(unix)]
fn pread_exact(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < dst.len() {
        match file.read_at(&mut dst[done..], offset + done as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during prewarm read",
                ));
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn pread_exact(_file: &File, _offset: u64, _dst: &mut [u8]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "positional read unsupported on this target",
    ))
}
