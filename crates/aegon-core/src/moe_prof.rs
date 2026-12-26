use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

pub const NORMAL: usize = 0;
pub const WARM: usize = 1;
pub const UNTIMED: usize = 2;
static PHASE: AtomicUsize = AtomicUsize::new(NORMAL);

pub fn set_phase(phase: usize) {
    PHASE.store(phase, Relaxed);
}

pub fn phase() -> usize {
    PHASE.load(Relaxed)
}

pub struct PhaseGuard(usize);

impl PhaseGuard {
    pub fn enter(phase: usize) -> Self {
        Self(PHASE.swap(phase, Relaxed))
    }
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        PHASE.store(self.0, Relaxed);
    }
}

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
    pub fn take(&self, phase: usize) -> (u64, f64) {
        (self.n[phase].swap(0, Relaxed), self.ns[phase].swap(0, Relaxed) as f64 / 1e6)
    }
}

pub static STEP: Timer = Timer::new();
pub static RPC: Timer = Timer::new();
pub static LOGITS: Timer = Timer::new();
pub static WAIT_PREFETCH: Timer = Timer::new();
pub static DEMAND_SYNC: Timer = Timer::new();
pub static DEMAND_OVERLAP: Timer = Timer::new();
pub static RPC_OVERLAP: Timer = Timer::new();
pub static PREDICT: Timer = Timer::new();
pub static NGRAM_ROWS: Timer = Timer::new();
pub static DSP_EXPERTS: Timer = Timer::new();
pub static DSP_TRUNK: Timer = Timer::new();
pub static DSP_HEAD: Timer = Timer::new();
pub static DSP_SYNC: Timer = Timer::new();
pub static SL_PAUSE: Timer = Timer::new();
pub static SL_RESTART: Timer = Timer::new();
pub static VERIFY_RPC: Timer = Timer::new();
pub static DEMAND_RAM: Timer = Timer::new();
pub static DEMAND_FLASH: Timer = Timer::new();
pub static PREFETCH_RAM: Timer = Timer::new();
pub static PREFETCH_FLASH: Timer = Timer::new();

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("AEGON_PROFILE").is_ok_and(|v| v != "0" && !v.is_empty()))
}

#[inline]
pub fn start() -> Option<Instant> {
    on().then(Instant::now)
}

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

pub fn report(label: &str) {
    for (phase, name) in [(NORMAL, "normal"), (WARM, "warm")] {
        let (steps, total) = STEP.take(phase);
        let t = steps.max(1) as f64;
        let take = |x: &Timer| {
            let (n, ms) = x.take(phase);
            (n as f64 / t, ms / t)
        };
        let [
            rpc,
            rpc_ov,
            experts,
            trunk,
            head,
            dsp_sync,
            sl_pause,
            sl_restart,
            verify_rpc,
            logits,
            predict,
            ngram,
            wait,
            sync,
            overlap,
        ] = [
            &RPC,
            &RPC_OVERLAP,
            &DSP_EXPERTS,
            &DSP_TRUNK,
            &DSP_HEAD,
            &DSP_SYNC,
            &SL_PAUSE,
            &SL_RESTART,
            &VERIFY_RPC,
            &LOGITS,
            &PREDICT,
            &NGRAM_ROWS,
            &WAIT_PREFETCH,
            &DEMAND_SYNC,
            &DEMAND_OVERLAP,
        ]
        .map(take);
        let each = [&DEMAND_RAM, &DEMAND_FLASH, &PREFETCH_RAM, &PREFETCH_FLASH].map(|x| {
            let (n, ms) = x.take(phase);
            format!("{:.1}/tok @ {:.3} ms", n as f64 / t, ms / n.max(1) as f64)
        });
        if steps == 0 {
            continue;
        }
        let stall = wait.1 + sync.1 + (overlap.1 - rpc_ov.1);
        let step = total / t;
        eprintln!(
            "[moe-prof {label} {name}] tokens={steps} step={step:.1} ms = load wait {stall:.1} (prefetch {:.1} in {:.1}x, sync {:.1} in {:.1}x, beyond dsp {:.1} in {:.1}x) + other {:.1} | dsp calls {:.1} ms in {:.1}x: experts {:.1} trunk {:.1} head {:.1} call overhead {:.1} (sync {:.1} pause {:.1} in {:.1}x restarts {:.1}x) | logits {:.1} predict {:.1} ngram {:.1} verify {:.1} in {:.1}x | loads: demand ram {} flash {}; prefetch ram {} flash {}",
            wait.1, wait.0, sync.1, sync.0, overlap.1 - rpc_ov.1, overlap.0,
            step - stall, rpc.1, rpc.0, experts.1, trunk.1, head.1, rpc.1 - experts.1 - trunk.1 - head.1,
            dsp_sync.1, sl_pause.1, sl_pause.0, sl_restart.0,
            logits.1, predict.1, ngram.1, verify_rpc.1, verify_rpc.0,
            each[0], each[1], each[2], each[3],
        );
    }
}
