//! Cheap counters for where MoE decode time goes (`AEGON_PROFILE=1`; no cost otherwise).
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

/// What is being timed. With `AEGON_MOE_REPLAY=1` every decoded token runs twice from the same state:
/// `NORMAL`, then `WARM` with all its experts already in memory. `UNTIMED` is the rewind in between.
pub const NORMAL: usize = 0;
pub const WARM: usize = 1;
pub const UNTIMED: usize = 2;
static PHASE: AtomicUsize = AtomicUsize::new(NORMAL);

pub fn set_phase(phase: usize) {
    PHASE.store(phase, Relaxed);
}

/// A number of events and their total time, per phase.
pub struct Timer {
    n: [AtomicU64; 3],
    ns: [AtomicU64; 3],
}

impl Timer {
    const fn new() -> Self {
        Self { n: [const { AtomicU64::new(0) }; 3], ns: [const { AtomicU64::new(0) }; 3] }
    }
    pub fn add(&self, start: Instant) {
        self.add_ns(start.elapsed().as_nanos() as u64);
    }
    pub fn add_ns(&self, ns: u64) {
        let p = PHASE.load(Relaxed);
        self.n[p].fetch_add(1, Relaxed);
        self.ns[p].fetch_add(ns, Relaxed);
    }
    /// `(events, milliseconds)` of one phase since the last call.
    pub fn take(&self, phase: usize) -> (u64, f64) {
        (self.n[phase].swap(0, Relaxed), self.ns[phase].swap(0, Relaxed) as f64 / 1e6)
    }
}

/// Decode thread: whole steps, DSP calls, final logits, waiting for background loads, and blocking
/// on demand loads (`overlap` = the part of demand loading that ran while the DSP was also busy).
pub static STEP: Timer = Timer::new();
pub static RPC: Timer = Timer::new();
pub static LOGITS: Timer = Timer::new();
pub static WAIT_PREFETCH: Timer = Timer::new();
pub static DEMAND_SYNC: Timer = Timer::new();
pub static DEMAND_OVERLAP: Timer = Timer::new();
/// The DSP call inside `DEMAND_OVERLAP`; the rest of the overlap is waiting for loads.
pub static RPC_OVERLAP: Timer = Timer::new();
/// Predicting the next layer's experts and queueing their loads.
pub static PREDICT: Timer = Timer::new();
/// Reading and applying the n-gram embedding rows (on the CPU).
pub static NGRAM_ROWS: Timer = Timer::new();
/// DSP-side clock: expert maths, and everything else in a layer (attention, router, shared expert).
pub static DSP_EXPERTS: Timer = Timer::new();
pub static DSP_TRUNK: Timer = Timer::new();
pub static DSP_HEAD: Timer = Timer::new();
/// One expert load, split by who did it and whether its file pages were already in RAM.
pub static DEMAND_RAM: Timer = Timer::new();
pub static DEMAND_FLASH: Timer = Timer::new();
pub static PREFETCH_RAM: Timer = Timer::new();
pub static PREFETCH_FLASH: Timer = Timer::new();

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("AEGON_PROFILE").is_ok_and(|v| v != "0" && !v.is_empty()))
}

/// Start time when profiling is on.
#[inline]
pub fn start() -> Option<Instant> {
    on().then(Instant::now)
}

/// True when at least 90% of the pages of a mapped file range are in RAM.
#[cfg(unix)]
pub fn in_ram(ptr: *const u8, len: usize) -> bool {
    unsafe extern "C" {
        fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
    }
    let base = ptr as usize & !4095;
    let pages = (ptr as usize + len - base).div_ceil(4096);
    let mut v = vec![0u8; pages];
    // SAFETY: `v` holds one byte per page of the mapped range.
    let rc = unsafe { mincore(base as *mut _, pages * 4096, v.as_mut_ptr()) };
    rc == 0 && v.iter().filter(|b| **b & 1 == 1).count() * 10 >= pages * 9
}
#[cfg(not(unix))]
pub fn in_ram(_ptr: *const u8, _len: usize) -> bool {
    false
}

/// Print per-token averages of both phases since the last call and reset.
pub fn report(label: &str) {
    for (phase, name) in [(NORMAL, "normal"), (WARM, "warm")] {
        let (steps, total) = STEP.take(phase);
        let t = steps.max(1) as f64;
        let take = |x: &Timer| {
            let (n, ms) = x.take(phase);
            (n as f64 / t, ms / t)
        };
        let [rpc, rpc_ov, experts, trunk, head, logits, predict, ngram, wait, sync, overlap] = [
            &RPC, &RPC_OVERLAP, &DSP_EXPERTS, &DSP_TRUNK, &DSP_HEAD, &LOGITS, &PREDICT, &NGRAM_ROWS,
            &WAIT_PREFETCH, &DEMAND_SYNC, &DEMAND_OVERLAP,
        ]
        .map(take);
        let each = [&DEMAND_RAM, &DEMAND_FLASH, &PREFETCH_RAM, &PREFETCH_FLASH].map(|x| {
            let (n, ms) = x.take(phase);
            format!("{:.1}/tok @ {:.3} ms", n as f64 / t, ms / n.max(1) as f64)
        });
        if steps == 0 {
            continue;
        }
        // The decode thread only ever waits for loads in these three places.
        let stall = wait.1 + sync.1 + (overlap.1 - rpc_ov.1);
        let step = total / t;
        eprintln!(
            "[moe-prof {label} {name}] tokens={steps} step={step:.1} ms = load wait {stall:.1} (prefetch {:.1} in {:.1}x, sync {:.1} in {:.1}x, beyond dsp {:.1} in {:.1}x) + other {:.1} | dsp calls {:.1} ms in {:.1}x: experts {:.1} trunk {:.1} head {:.1} call overhead {:.1} | logits {:.1} predict {:.1} ngram {:.1} | loads: demand ram {} flash {}; prefetch ram {} flash {}",
            wait.1, wait.0, sync.1, sync.0, overlap.1 - rpc_ov.1, overlap.0,
            step - stall, rpc.1, rpc.0, experts.1, trunk.1, head.1, rpc.1 - experts.1 - trunk.1 - head.1, logits.1, predict.1, ngram.1,
            each[0], each[1], each[2], each[3],
        );
    }
}
