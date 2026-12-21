//! Layer-ahead (`L+1`) MoE router prediction and async I/O prefetch worker pool.
//!
//! # 1. Router prediction (`L+1` lookahead)
//! [`predict_router_topk`] and [`predict_router_topk_with_scores`] estimate layer `L+1`'s top-K
//! experts from layer `L`'s residual hidden state (specifically the post-layer-`L` residual
//! hidden vector before layer `L+1`'s attention/norm, or the pre-MoE residual approximation)
//! using layer `L+1`'s RAM-resident F32 router matrix `[num_experts, hidden_size]` and optional
//! RMSNorm weight `[hidden_size]`. Because attention updates are typically small perturbations
//! on the residual stream, predicting `K = top_k` or `K = top_k + margin` lets UFS reads overlap
//! a full layer ahead of execution.
//!
//! # 2. Async I/O worker pool (`PrefetchPool`) — Ownership & Handoff Protocol
//! To guarantee **zero data races** without copying through intermediate buffers, callers MUST
//! follow this strict per-slot ownership protocol with [`crate::moe_cache::ExpertCache`]:
//!
//! 1. **Reserve**: On the orchestration thread, call `cache.prefetch_reserve(layer, eid)` ->
//!    `Some(slot)`. The cache marks `slot` as `SlotState::Prefetching` so no demand miss or
//!    other prefetch can evict or alias `slot`.
//! 2. **Submit (handoff to pool)**: Call `unsafe { pool.submit(job) }`. While the job is
//!    `Queued` or `Running`, the worker thread has **exclusive write ownership** of `dst[..len]`.
//!    Neither the CPU nor GPU/DSP may read or write `dst[..len]`.
//! 3. **Consume (handoff back to caller)**:
//!    - Poll non-blocking with `pool.try_ready(slot)` or block with `pool.wait_slot(slot)`.
//!    - On `PrefetchOutcome::Ready`: the worker's `Release` store synchronizes-with the caller's
//!      `Acquire` load, making all written bytes in `dst[..len]` visible. Call
//!      `cache.prefetch_complete(slot)` and read `slot`.
//!    - On `PrefetchOutcome::Cancelled` or `PrefetchOutcome::Failed(_)`: no worker will touch
//!      `dst[..len]` again. If the slot was demanded, fill `dst[..len]` synchronously and call
//!      `cache.prefetch_complete(slot)`; otherwise call `cache.prefetch_cancel(slot)`.
//! 4. **Cancel**: To abort a queued prefetch, call `pool.cancel_and_wait(slot)` (which cancels
//!    immediately if queued, or waits for the worker to finish if already mid-read) BEFORE
//!    calling `cache.prefetch_cancel(slot)`.
//! 5. **Teardown**: Drop `PrefetchPool` (or call `pool.drain_all()`) BEFORE freeing any backend
//!    slabs or unmapping source weight files.

use crate::moe_cache::ExpertKey;
use crate::moe_prof;
use crate::moe_ram_tier::MoeRamTier;
use std::alloc::{Layout, alloc, dealloc};
use std::collections::VecDeque;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

// ---------------------------------------------------------------------------
// 1. L+1 Router Top-K Prediction
// ---------------------------------------------------------------------------

/// Compute dot product of two equal-length `f32` slices using 8-way unrolled accumulators.
#[inline]
fn dot_f32_chunked(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 8;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    for c in 0..chunks {
        let i = c * 8;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for i in (chunks * 8)..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Apply standard RMSNorm (`x[i] * inv_rms * w[i]`) into `dst`.
#[inline]
fn rms_norm_into(hidden: &[f32], weight: &[f32], eps: f32, dst: &mut [f32]) {
    let n = hidden.len();
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(dst.len(), n);
    let sq = dot_f32_chunked(hidden, hidden);
    let inv_rms = 1.0 / (sq / (n as f32) + eps).sqrt();
    for i in 0..n {
        dst[i] = hidden[i] * inv_rms * weight[i];
    }
}

/// Predict the top-`K` (`K = out_experts.len().min(num_experts)`) experts for layer `L+1`
/// from layer `L`'s residual hidden state, returning `(count_written)` in descending score order.
///
/// # Arguments
/// - `hidden`: Layer `L`'s post-MoE residual hidden vector `[hidden_size]` (or pre-MoE residual
///   approximation when prefetching before layer `L`'s MoE finishes).
/// - `norm_weight`: Optional layer `L+1` RMSNorm weight `[hidden_size]`. If `Some(w)`, applies
///   `hidden[i] * inv_rms * w[i]` into `scratch` before routing. If `None`, uses `hidden`
///   directly (positive scalar RMS scaling is monotonic and does not affect top-K order).
/// - `rms_norm_eps`: Epsilon for RMSNorm (ignored when `norm_weight` is `None`).
/// - `router_weight`: Row-major `[num_experts, hidden_size]` F32 router gate matrix for layer `L+1`.
/// - `num_experts`: Number of rows in `router_weight`.
/// - `out_experts`: Output buffer for top-`K` expert IDs (e.g. length `top_k` or `top_k + margin`).
/// - `out_scores`: Optional parallel buffer receiving the raw router logits (length >= `K` if `Some`).
/// - `scratch`: Reusable scratch vector for RMSNorm (zero heap alloc after warmup).
pub fn predict_router_topk_with_scores(
    hidden: &[f32],
    norm_weight: Option<&[f32]>,
    rms_norm_eps: f32,
    router_weight: &[f32],
    num_experts: usize,
    out_experts: &mut [u32],
    mut out_scores: Option<&mut [f32]>,
    scratch: &mut Vec<f32>,
) -> usize {
    let hidden_size = hidden.len();
    let k = out_experts.len().min(num_experts);
    if k == 0 || hidden_size == 0 {
        return 0;
    }
    assert!(
        router_weight.len() >= num_experts * hidden_size,
        "router_weight len {} < num_experts ({}) * hidden_size ({})",
        router_weight.len(),
        num_experts,
        hidden_size
    );

    let x: &[f32] = if let Some(nw) = norm_weight {
        assert_eq!(
            nw.len(),
            hidden_size,
            "norm_weight len {} != hidden_size {}",
            nw.len(),
            hidden_size
        );
        scratch.resize(hidden_size, 0.0);
        rms_norm_into(hidden, nw, rms_norm_eps, scratch);
        scratch.as_slice()
    } else {
        hidden
    };

    top_k_by_score(
        (0..num_experts).map(|e| dot_f32_chunked(x, &router_weight[e * hidden_size..(e + 1) * hidden_size])),
        &mut out_experts[..k],
        out_scores.as_deref_mut(),
    );
    k
}

/// The `out_experts.len()` highest-scoring experts, best first; ties go to the smaller expert ID.
fn top_k_by_score(
    scores: impl Iterator<Item = f32>,
    out_experts: &mut [u32],
    mut out_scores: Option<&mut [f32]>,
) {
    let k = out_experts.len();
    // Maintain a descending-sorted top-K buffer. Fast stack path for k <= 32.
    let mut top_stack = [(u32::MAX, f32::NEG_INFINITY); 32];
    let mut top_heap: Vec<(u32, f32)> = if k > 32 {
        vec![(u32::MAX, f32::NEG_INFINITY); k]
    } else {
        Vec::new()
    };
    let top: &mut [(u32, f32)] = if k <= 32 {
        &mut top_stack[..k]
    } else {
        &mut top_heap[..k]
    };

    for (eid, score) in scores.enumerate() {
        let last = top[k - 1];
        // Strictly higher score wins; ties break deterministically toward smaller expert ID.
        if score > last.1 || (score == last.1 && (eid as u32) < last.0) {
            let mut pos = k - 1;
            while pos > 0 {
                let prev = top[pos - 1];
                if score > prev.1 || (score == prev.1 && (eid as u32) < prev.0) {
                    top[pos] = prev;
                    pos -= 1;
                } else {
                    break;
                }
            }
            top[pos] = (eid as u32, score);
        }
    }

    for i in 0..k {
        out_experts[i] = top[i].0;
        if let Some(ref mut sc) = out_scores {
            if i < sc.len() {
                sc[i] = top[i].1;
            }
        }
    }
}

/// A layer's router in 8-bit, for predictions only. The `f32` router of one layer is 2 MB, so reading
/// it for every layer costs more time than the arithmetic; this is a quarter of the size.
/// A slightly different guess only changes which experts are loaded early, never the output.
pub struct RouterI8 {
    weights: Vec<i8>,
    scales: Vec<f32>,
    hidden_size: usize,
}

impl RouterI8 {
    /// Quantize `[num_experts, hidden_size]` weights, one scale per expert.
    pub fn new(router_weight: &[f32], num_experts: usize) -> Self {
        let hidden_size = router_weight.len() / num_experts.max(1);
        let mut weights = Vec::with_capacity(num_experts * hidden_size);
        let mut scales = Vec::with_capacity(num_experts);
        for row in router_weight.chunks_exact(hidden_size.max(1)).take(num_experts) {
            let scale = row.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30) / 127.0;
            weights.extend(row.iter().map(|v| (v / scale).round() as i8));
            scales.push(scale);
        }
        Self { weights, scales, hidden_size }
    }

    /// Predict the top experts for `hidden`, best first. `scratch` is reused between calls.
    pub fn predict(
        &self,
        hidden: &[f32],
        out_experts: &mut [u32],
        out_scores: Option<&mut [f32]>,
        scratch: &mut Vec<i16>,
    ) -> usize {
        assert_eq!(hidden.len(), self.hidden_size);
        let k = out_experts.len().min(self.scales.len());
        if k == 0 {
            return 0;
        }
        // Largest range that cannot overflow the 32-bit sum, whatever the weights are.
        let range = (i32::MAX as f32 / 128.0 / self.hidden_size as f32).min(32767.0).floor();
        let x_scale = hidden.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30) / range;
        scratch.clear();
        scratch.extend(hidden.iter().map(|v| (v / x_scale) as i16));
        let scores = self.weights.chunks_exact(self.hidden_size).zip(&self.scales).map(|(row, scale)| {
            let sum: i32 = row.iter().zip(scratch.iter()).map(|(&w, &x)| w as i32 * x as i32).sum();
            sum as f32 * scale * x_scale
        });
        top_k_by_score(scores, &mut out_experts[..k], out_scores);
        k
    }
}

/// Convenience wrapper over [`predict_router_topk_with_scores`] when caller does not need scores
/// or a persistent RMSNorm scratch buffer.
pub fn predict_router_topk(
    hidden: &[f32],
    norm_weight: Option<&[f32]>,
    rms_norm_eps: f32,
    router_weight: &[f32],
    num_experts: usize,
    out_experts: &mut [u32],
) -> usize {
    let mut scratch = Vec::new();
    predict_router_topk_with_scores(
        hidden,
        norm_weight,
        rms_norm_eps,
        router_weight,
        num_experts,
        out_experts,
        None,
        &mut scratch,
    )
}

// ---------------------------------------------------------------------------
// 2. OS I/O helpers (madvise, big-core pinning, statx DIOALIGN, O_DIRECT + bounce)
// ---------------------------------------------------------------------------

/// Mode toggle controlled by `AEGON_MOE_DIRECT_IO=auto|1|0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectIoMode {
    /// Use `O_DIRECT` on one big-core I/O thread when the `.aegon` file has 4 KiB-aligned experts;
    /// fall back cleanly to legacy mmap / buffered reads otherwise.
    Auto,
    /// Force `O_DIRECT` (`AEGON_MOE_DIRECT_IO=1`); return an error if the file is unaligned or
    /// `open(O_DIRECT)` fails.
    Force,
    /// Disable `O_DIRECT` (`AEGON_MOE_DIRECT_IO=0`): keep exact legacy mmap / buffered behaviour.
    Off,
}

/// Parse a `AEGON_MOE_DIRECT_IO` value (`auto`, `1`/`true`/`on`/`force`, `0`/`false`/`off`).
pub fn parse_direct_io_mode(raw: Option<&str>) -> DirectIoMode {
    let Some(v) = raw else {
        return DirectIoMode::Auto;
    };
    let t = v.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("auto") {
        DirectIoMode::Auto
    } else if t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off") {
        DirectIoMode::Off
    } else if t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("force")
    {
        DirectIoMode::Force
    } else {
        eprintln!(
            "[aegon-dio] unrecognized AEGON_MOE_DIRECT_IO='{t}' (expected auto|1|0); defaulting to auto"
        );
        DirectIoMode::Auto
    }
}

/// Read `AEGON_MOE_DIRECT_IO` from the environment (`auto` by default).
pub fn direct_io_mode_from_env() -> DirectIoMode {
    let raw = std::env::var("AEGON_MOE_DIRECT_IO").ok();
    parse_direct_io_mode(raw.as_deref())
}

/// Initial FNV-1a 64-bit basis for `AEGON_LOGITS_HASH=1`.
pub const LOGITS_HASH_INIT: u64 = 0xcbf2_9ce4_8422_2325;

/// Fold a step's raw `f32` logits bits into an FNV-1a 64-bit running hash.
#[inline]
pub fn logits_hash_fold(mut h: u64, logits: &[f32]) -> u64 {
    for &v in logits {
        h = (h ^ (v.to_bits() as u64)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Returns `true` when `AEGON_LOGITS_HASH=1` (or `true`) is set in the environment.
#[inline]
pub fn logits_hash_env_enabled() -> bool {
    std::env::var("AEGON_LOGITS_HASH")
        .map(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

/// Pure helper selecting the highest-capacity (then highest-max-freq, then highest-ID) online CPU.
#[cfg(any(target_os = "android", test))]
fn pick_big_core_from_entries(entries: &[(usize, u64, u64)]) -> Option<usize> {
    entries
        .iter()
        .copied()
        .max_by_key(|&(cpu, cap, freq)| (cap, freq, cpu))
        .map(|(cpu, _, _)| cpu)
}

/// Discover the highest-capacity online CPU from `/sys/devices/system/cpu/cpu*`.
#[cfg(any(target_os = "android", test))]
fn discover_big_core_cpu() -> Option<usize> {
    let cpu_dir = Path::new("/sys/devices/system/cpu");
    let rd = std::fs::read_dir(cpu_dir).ok()?;
    let mut entries: Vec<(usize, u64, u64)> = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        let Some(num_str) = s.strip_prefix("cpu") else {
            continue;
        };
        if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(cpu) = num_str.parse::<usize>() else {
            continue;
        };
        let p = entry.path();
        if let Ok(online) = std::fs::read_to_string(p.join("online"))
            && online.trim() == "0"
        {
            continue;
        }
        let cap = std::fs::read_to_string(p.join("cpu_capacity"))
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let freq = std::fs::read_to_string(p.join("cpufreq/cpuinfo_max_freq"))
            .or_else(|_| std::fs::read_to_string(p.join("cpufreq/scaling_max_freq")))
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        entries.push((cpu, cap, freq));
    }
    pick_big_core_from_entries(&entries)
}

/// Pin the current thread to the highest-capacity big core on Android via raw `sched_setaffinity`.
/// No-op on non-Android platforms.
#[cfg(target_os = "android")]
fn pin_current_thread_to_big_core() -> Option<usize> {
    use std::ffi::c_long;
    unsafe extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
    }
    #[cfg(target_arch = "aarch64")]
    const SYS_SCHED_SETAFFINITY: c_long = 122;
    #[cfg(target_arch = "x86_64")]
    const SYS_SCHED_SETAFFINITY: c_long = 203;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    return None;

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let cpu = discover_big_core_cpu()?;
        let bits_per_word = usize::BITS as usize;
        let mut mask = [0usize; 16]; // 1024 CPUs on 64-bit
        let word = cpu / bits_per_word;
        if word >= mask.len() {
            return None;
        }
        mask[word] |= 1usize << (cpu % bits_per_word);
        let rc = unsafe {
            syscall(
                SYS_SCHED_SETAFFINITY,
                0 as c_long,
                std::mem::size_of_val(&mask) as c_long,
                mask.as_ptr() as c_long,
            )
        };
        if rc == 0 { Some(cpu) } else { None }
    }
}

#[cfg(not(target_os = "android"))]
fn pin_current_thread_to_big_core() -> Option<usize> {
    None
}

/// Direct I/O alignment requirements queried via `statx(STATX_DIOALIGN)` (fallback: 4096).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DioAlignInfo {
    mem_align: usize,
    offset_align: usize,
}

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn probe_dio_align(path: &Path) -> DioAlignInfo {
    use std::ffi::{CString, c_int, c_long};
    const AT_FDCWD: c_int = -100;
    const STATX_DIOALIGN: u32 = 0x0000_2000;
    #[cfg(target_arch = "x86_64")]
    const SYS_STATX: c_long = 332;
    #[cfg(target_arch = "aarch64")]
    const SYS_STATX: c_long = 291;

    unsafe extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct StatxTimestamp {
        tv_sec: i64,
        tv_nsec: u32,
        __reserved: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Statx {
        stx_mask: u32,
        stx_blksize: u32,
        stx_attributes: u64,
        stx_nlink: u32,
        stx_uid: u32,
        stx_gid: u32,
        stx_mode: u16,
        __spare0: [u16; 1],
        stx_ino: u64,
        stx_size: u64,
        stx_blocks: u64,
        stx_attributes_mask: u64,
        stx_atime: StatxTimestamp,
        stx_btime: StatxTimestamp,
        stx_ctime: StatxTimestamp,
        stx_mtime: StatxTimestamp,
        stx_rdev_major: u32,
        stx_rdev_minor: u32,
        stx_dev_major: u32,
        stx_dev_minor: u32,
        stx_mnt_id: u64,
        stx_dio_mem_align: u32,
        stx_dio_offset_align: u32,
        stx_subvol: u64,
        stx_atomic_write_unit_min: u32,
        stx_atomic_write_unit_max: u32,
        stx_atomic_write_segments_max: u32,
        stx_dio_read_offset_align: u32,
        stx_atomic_write_unit_max_opt: u32,
        __spare2: [u32; 1],
        __spare3: [u64; 8],
    }

    const _: () = assert!(std::mem::size_of::<Statx>() == 256);

    let default = DioAlignInfo {
        mem_align: 4096,
        offset_align: 4096,
    };
    let Ok(c_path) = CString::new(path.to_string_lossy().as_bytes()) else {
        return default;
    };
    let mut stx: Statx = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        syscall(
            SYS_STATX,
            AT_FDCWD as c_long,
            c_path.as_ptr() as c_long,
            0 as c_long,
            STATX_DIOALIGN as c_long,
            (&mut stx as *mut Statx) as c_long,
        )
    };
    if rc != 0 || (stx.stx_mask & STATX_DIOALIGN) == 0 {
        return default;
    }
    if stx.stx_dio_mem_align == 0 || stx.stx_dio_offset_align == 0 {
        // Filesystem explicitly reports O_DIRECT is unsupported (e.g., tmpfs).
        return default;
    }
    let mem_align = (stx.stx_dio_mem_align as usize)
        .max(4096)
        .next_power_of_two();
    let offset_align = (stx.stx_dio_offset_align.max(stx.stx_dio_read_offset_align) as usize)
        .max(4096)
        .next_power_of_two();
    DioAlignInfo {
        mem_align,
        offset_align,
    }
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
fn probe_dio_align(_path: &Path) -> DioAlignInfo {
    DioAlignInfo {
        mem_align: 4096,
        offset_align: 4096,
    }
}

/// Snapshot of direct-I/O path counters for profiling and verification.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DirectIoStatsSnapshot {
    pub direct_reads: u64,
    pub bounce_reads: u64,
    pub buffered_reads: u64,
    pub bytes_read: u64,
}

#[derive(Default)]
struct DirectIoStats {
    direct_reads: AtomicU64,
    bounce_reads: AtomicU64,
    buffered_reads: AtomicU64,
    bytes_read: AtomicU64,
}

struct DirectExpertFileInner {
    buffered: File,
    direct: Option<File>,
    mem_align: usize,
    offset_align: usize,
    force_bounce: AtomicBool,
    bounce_logged: AtomicBool,
    force_buffered: AtomicBool,
    buffered_logged: AtomicBool,
    simulate_direct_errno: AtomicI32,
    stats: DirectIoStats,
}

/// Shared file handle for aligned MoE expert `O_DIRECT` reads with permanent per-file fallback
/// to an aligned bounce buffer (on `EINVAL`/`EFAULT` from direct-to-dst reads) and buffered `pread`.
#[derive(Clone)]
pub struct DirectExpertFile {
    inner: Arc<DirectExpertFileInner>,
}

impl DirectExpertFile {
    /// Open `path` according to `mode`:
    /// - `DirectIoMode::Off`: buffered only (`has_direct() == false`).
    /// - `DirectIoMode::Auto`: open `O_DIRECT` when supported; log once and fall back to buffered on error.
    /// - `DirectIoMode::Force`: open `O_DIRECT`; log and return `Err` if `open(O_DIRECT)` fails.
    pub fn open(path: &Path, mode: DirectIoMode) -> io::Result<Self> {
        let buffered = File::open(path)?;
        let align = probe_dio_align(path);
        let (direct, force_buffered, buffered_logged) = match mode {
            DirectIoMode::Off => (None, true, true),
            DirectIoMode::Auto => match open_odirect(path) {
                Ok(df) => (Some(df), false, false),
                Err(e) => {
                    eprintln!(
                        "[aegon-dio] O_DIRECT open failed for {} ({e}); falling back to buffered/mmap reads",
                        path.display()
                    );
                    (None, true, true)
                }
            },
            DirectIoMode::Force => match open_odirect(path) {
                Ok(df) => (Some(df), false, false),
                Err(e) => {
                    eprintln!(
                        "[aegon-dio] ERROR: AEGON_MOE_DIRECT_IO=1 requested for {}, but O_DIRECT open failed: {e}",
                        path.display()
                    );
                    return Err(e);
                }
            },
        };
        Ok(Self {
            inner: Arc::new(DirectExpertFileInner {
                buffered,
                direct,
                mem_align: align.mem_align,
                offset_align: align.offset_align,
                force_bounce: AtomicBool::new(false),
                bounce_logged: AtomicBool::new(false),
                force_buffered: AtomicBool::new(force_buffered),
                buffered_logged: AtomicBool::new(buffered_logged),
                simulate_direct_errno: AtomicI32::new(0),
                stats: DirectIoStats::default(),
            }),
        })
    }

    #[inline]
    pub fn has_direct(&self) -> bool {
        self.inner.direct.is_some() && !self.inner.force_buffered.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_using_bounce(&self) -> bool {
        self.inner.force_bounce.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_using_buffered(&self) -> bool {
        self.inner.direct.is_none() || self.inner.force_buffered.load(Ordering::Acquire)
    }

    #[inline]
    pub fn alignment(&self) -> (usize, usize) {
        (self.inner.mem_align, self.inner.offset_align)
    }

    /// Force the aligned bounce buffer path (useful for A/B benchmarking in `moe_io_bench`).
    pub fn set_force_bounce(&self, force: bool) {
        self.inner.force_bounce.store(force, Ordering::Release);
    }

    /// Force buffered `pread` fallback (useful for A/B benchmarking in `moe_io_bench`).
    pub fn set_force_buffered(&self, force: bool) {
        self.inner.force_buffered.store(force, Ordering::Release);
    }

    /// Simulate an OS errno (e.g. `22` = `EINVAL`, `14` = `EFAULT`) on direct-to-dst `pread`
    /// to test the permanent bounce-buffer fallback path deterministically. Pass `0` to disable.
    pub fn set_simulate_direct_errno(&self, errno: i32) {
        self.inner
            .simulate_direct_errno
            .store(errno, Ordering::Release);
    }

    /// Return a point-in-time snapshot of direct / bounce / buffered read counters.
    pub fn stats(&self) -> DirectIoStatsSnapshot {
        DirectIoStatsSnapshot {
            direct_reads: self.inner.stats.direct_reads.load(Ordering::Relaxed),
            bounce_reads: self.inner.stats.bounce_reads.load(Ordering::Relaxed),
            buffered_reads: self.inner.stats.buffered_reads.load(Ordering::Relaxed),
            bytes_read: self.inner.stats.bytes_read.load(Ordering::Relaxed),
        }
    }

    /// Reset all read counters to zero.
    pub fn reset_stats(&self) {
        self.inner.stats.direct_reads.store(0, Ordering::Relaxed);
        self.inner.stats.bounce_reads.store(0, Ordering::Relaxed);
        self.inner.stats.buffered_reads.store(0, Ordering::Relaxed);
        self.inner.stats.bytes_read.store(0, Ordering::Relaxed);
    }

    /// Human-readable active I/O path label for profile logs.
    pub fn active_path_label(&self) -> &'static str {
        if self.is_using_buffered() {
            "buffered"
        } else if self.is_using_bounce() {
            "bounce_direct"
        } else {
            "direct"
        }
    }
}

/// Open a [`DirectExpertFile`] for `weights` according to `mode`.
///
/// - `DirectIoMode::Off`: returns `Ok(None)` (keep exact legacy mmap path).
/// - `DirectIoMode::Auto`: returns `Ok(Some(df))` when `weights` is a 4 KiB-aligned `.aegon`
///   archive and `O_DIRECT` open succeeds; otherwise logs once and returns `Ok(None)` for mmap fallback.
/// - `DirectIoMode::Force`: returns `Ok(Some(df))` or `Err(...)` if the archive is not 4 KiB-aligned
///   or `open(O_DIRECT)` fails.
pub fn open_direct_expert_file_for_weights_with_mode(
    weights: &crate::weights::WeightSource,
    mode: DirectIoMode,
) -> Result<Option<DirectExpertFile>, String> {
    if mode == DirectIoMode::Off {
        return Ok(None);
    }
    let (path, aligned_4k) = match weights {
        crate::weights::WeightSource::Aegon(af) => (Some(af.path()), af.has_aligned_4k_experts()),
        crate::weights::WeightSource::Gguf(_) => (None, false),
    };
    if !aligned_4k || path.is_none() {
        if mode == DirectIoMode::Force {
            let msg = format!(
                "AEGON_MOE_DIRECT_IO=1 requested, but model {} does not have 4 KiB-aligned .aegon experts (repack with `aegon-pack repack`)",
                path.map(|p| p.display().to_string())
                    .unwrap_or_else(|| "<non-aegon>".to_string())
            );
            eprintln!("[aegon-dio] ERROR: {msg}");
            return Err(msg);
        }
        return Ok(None);
    }
    let path = path.unwrap();
    match DirectExpertFile::open(path, mode) {
        Ok(df) => {
            if df.has_direct() {
                Ok(Some(df))
            } else {
                // Auto mode and O_DIRECT open failed (already logged once): fall back to legacy mmap.
                Ok(None)
            }
        }
        Err(e) => Err(format!(
            "AEGON_MOE_DIRECT_IO=1 failed to open {} with O_DIRECT: {e}",
            path.display()
        )),
    }
}

/// Convenience wrapper reading `AEGON_MOE_DIRECT_IO` from the environment.
pub fn open_direct_expert_file_for_weights(
    weights: &crate::weights::WeightSource,
) -> Result<Option<DirectExpertFile>, String> {
    open_direct_expert_file_for_weights_with_mode(weights, direct_io_mode_from_env())
}

/// Lazily allocated, page-aligned 4–16 MiB bounce buffer owned exclusively by the I/O thread.
struct AlignedBounceBuf {
    ptr: *mut u8,
    cap: usize,
    align: usize,
}

impl AlignedBounceBuf {
    const MIN_CAP: usize = 4 * 1024 * 1024;
    const MAX_CAP: usize = 16 * 1024 * 1024;

    fn new() -> Self {
        Self {
            ptr: ptr::null_mut(),
            cap: 0,
            align: 4096,
        }
    }

    fn ensure_cap(&mut self, min_bytes: usize, align: usize) -> io::Result<&mut [u8]> {
        let req_align = align.max(4096).next_power_of_two();
        let target = min_bytes
            .clamp(Self::MIN_CAP, Self::MAX_CAP)
            .next_multiple_of(req_align);
        if self.ptr.is_null() || self.cap < target || self.align < req_align {
            if !self.ptr.is_null() {
                let old_layout = Layout::from_size_align(self.cap, self.align).unwrap();
                unsafe { dealloc(self.ptr, old_layout) };
                self.ptr = ptr::null_mut();
                self.cap = 0;
            }
            let layout = Layout::from_size_align(target, req_align)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            let p = unsafe { alloc(layout) };
            if p.is_null() {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "failed to allocate aligned O_DIRECT bounce buffer",
                ));
            }
            self.ptr = p;
            self.cap = target;
            self.align = req_align;
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) })
    }
}

impl Drop for AlignedBounceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let layout = Layout::from_size_align(self.cap, self.align).unwrap();
            unsafe { dealloc(self.ptr, layout) };
            self.ptr = ptr::null_mut();
            self.cap = 0;
        }
    }
}

fn read_via_bounce(
    df: &File,
    bounce: &mut AlignedBounceBuf,
    mem_align: usize,
    offset: u64,
    payload_len: usize,
    padded_len: usize,
    dst: *mut u8,
) -> io::Result<()> {
    let buf = bounce.ensure_cap(padded_len, mem_align)?;
    let cap = buf.len();
    let mut done_padded = 0usize;
    while done_padded < padded_len {
        let step = (padded_len - done_padded).min(cap);
        pread_exact(df, offset + done_padded as u64, &mut buf[..step])?;
        if done_padded < payload_len {
            let copy_len = (payload_len - done_padded).min(step);
            unsafe {
                ptr::copy_nonoverlapping(buf.as_ptr(), dst.add(done_padded), copy_len);
            }
        }
        done_padded += step;
    }
    Ok(())
}

/// Read one MoE expert into `dst` (capacity `dst_cap >= payload_len`):
/// 1. Direct `O_DIRECT` `pread` straight into `dst[..padded_len]` when `dst`, `offset`, `padded_len`
///    are aligned and `dst_cap >= padded_len`.
/// 2. On `EINVAL`/`EFAULT` (e.g. `get_user_pages` refused on `rpcmem`/KGSL/BAR), permanently switch
///    this file to the 4–16 MiB aligned bounce buffer (`O_DIRECT` -> bounce -> `memcpy` `payload_len`).
/// 3. If `O_DIRECT` is unavailable or fails even into the bounce buffer (or the offset is unaligned),
///    fall back cleanly to buffered `pread` of exact `payload_len` bytes.
fn read_expert_into(
    file: &DirectExpertFile,
    bounce: &mut AlignedBounceBuf,
    offset: u64,
    payload_len: usize,
    padded_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> io::Result<()> {
    if payload_len == 0 {
        return Ok(());
    }
    if dst.is_null() || dst_cap < payload_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid direct read dst (cap={dst_cap} < payload_len={payload_len})"),
        ));
    }
    let effective_padded = padded_len.max(payload_len);

    if let Some(ref df) = file.inner.direct
        && !file.inner.force_buffered.load(Ordering::Acquire)
    {
        let mem_align = file.inner.mem_align;
        let off_align = file.inner.offset_align;
        let file_aligned = offset.is_multiple_of(off_align as u64)
            && effective_padded.is_multiple_of(off_align);
        if file_aligned {
            let dst_addr = dst as usize;
            let can_direct_dst = !file.inner.force_bounce.load(Ordering::Acquire)
                && dst_addr.is_multiple_of(mem_align)
                && (dst_cap >= effective_padded);
            if can_direct_dst {
                let sim_err = file.inner.simulate_direct_errno.load(Ordering::Acquire);
                let res = if sim_err != 0 {
                    Err(io::Error::from_raw_os_error(sim_err))
                } else {
                    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst, effective_padded) };
                    pread_exact(df, offset, dst_slice)
                };
                match res {
                    Ok(()) => {
                        file.inner.stats.direct_reads.fetch_add(1, Ordering::Relaxed);
                        file.inner
                            .stats
                            .bytes_read
                            .fetch_add(effective_padded as u64, Ordering::Relaxed);
                        return Ok(());
                    }
                    Err(e) if matches!(e.raw_os_error(), Some(14 | 22)) => {
                        // EFAULT (14) or EINVAL (22): e.g. get_user_pages refused on rpcmem/KGSL/PCIe BAR.
                        file.inner.force_bounce.store(true, Ordering::Release);
                        if !file.inner.bounce_logged.swap(true, Ordering::AcqRel) {
                            eprintln!(
                                "[aegon-dio] direct O_DIRECT pread into dst (ptr=0x{dst_addr:x}, off={offset}, len={effective_padded}) failed with errno={} ({e}); switching permanently to aligned bounce buffer",
                                e.raw_os_error().unwrap_or(-1)
                            );
                        }
                        // Immediately retry this read via bounce buffer below.
                    }
                    Err(e) => return Err(e),
                }
            }

            // Aligned bounce buffer O_DIRECT -> memcpy exact payload_len bytes to dst.
            match read_via_bounce(df, bounce, mem_align, offset, payload_len, effective_padded, dst) {
                Ok(()) => {
                    file.inner.stats.bounce_reads.fetch_add(1, Ordering::Relaxed);
                    file.inner
                        .stats
                        .bytes_read
                        .fetch_add(effective_padded as u64, Ordering::Relaxed);
                    return Ok(());
                }
                Err(e) if matches!(e.raw_os_error(), Some(1 | 22 | 95)) => {
                    // EPERM (1) / EINVAL (22) / EOPNOTSUPP (95) even on heap-aligned bounce buffer.
                    file.inner.force_buffered.store(true, Ordering::Release);
                    if !file.inner.buffered_logged.swap(true, Ordering::AcqRel) {
                        eprintln!(
                            "[aegon-dio] O_DIRECT bounce pread failed with errno={} ({e}); falling back permanently to buffered pread",
                            e.raw_os_error().unwrap_or(-1)
                        );
                    }
                    // Immediately retry via buffered pread below.
                }
                Err(e) => return Err(e),
            }
        }
    }

    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst, payload_len) };
    pread_exact(&file.inner.buffered, offset, dst_slice)?;
    file.inner.stats.buffered_reads.fetch_add(1, Ordering::Relaxed);
    file.inner
        .stats
        .bytes_read
        .fetch_add(payload_len as u64, Ordering::Relaxed);
    Ok(())
}

/// Issue non-blocking `madvise(MADV_WILLNEED)` for the page-aligned range covering `[ptr, ptr+len)`.
#[cfg(unix)]
pub fn madvise_willneed(ptr: *const u8, len: usize) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_WILLNEED: i32 = 3;
    if len == 0 || ptr.is_null() {
        return;
    }
    let page = 4096usize;
    let addr = ptr as usize;
    let aligned = addr & !(page - 1);
    let adj_len = (addr - aligned) + len;
    unsafe {
        let _ = madvise(aligned as *mut std::ffi::c_void, adj_len, MADV_WILLNEED);
    }
}

#[cfg(not(unix))]
pub fn madvise_willneed(_ptr: *const u8, _len: usize) {}

/// File handle pair for `pread` prefetching with optional `O_DIRECT` + automatic buffered fallback.
#[derive(Clone)]
pub struct PrefetchFile {
    buffered: Arc<File>,
    direct: Option<Arc<File>>,
}

impl PrefetchFile {
    /// Open `path` for async `pread` prefetching.
    ///
    /// When `try_direct` is `true` (or env `AEGON_PREFETCH_ODIRECT=1` is set) on Linux/Android
    /// x86_64/aarch64, attempts to also open an `O_DIRECT` descriptor; any open failure or
    /// unaligned read transparently falls back to buffered `pread`.
    pub fn open(path: &Path, try_direct: bool) -> io::Result<Self> {
        let buffered = Arc::new(File::open(path)?);
        let want_direct = try_direct
            || std::env::var("AEGON_PREFETCH_ODIRECT")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        let direct = if want_direct {
            open_odirect(path).ok().map(Arc::new)
        } else {
            None
        };
        Ok(Self { buffered, direct })
    }

    /// Wrap an already-opened buffered `Arc<File>` without `O_DIRECT`.
    pub fn from_buffered(file: Arc<File>) -> Self {
        Self {
            buffered: file,
            direct: None,
        }
    }

    #[inline]
    pub fn has_direct(&self) -> bool {
        self.direct.is_some()
    }

    #[inline]
    pub fn buffered(&self) -> &Arc<File> {
        &self.buffered
    }
}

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
    OpenOptions::new()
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

#[cfg(unix)]
fn pread_exact(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < dst.len() {
        match file.read_at(&mut dst[done..], offset + done as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during pread",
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
        "pread requires Unix FileExt::read_at",
    ))
}

// ---------------------------------------------------------------------------
// 3. Async Prefetch Worker Pool
// ---------------------------------------------------------------------------

const SLOT_IDLE: u8 = 0;
const SLOT_CLAIMED: u8 = 1; // transient producer state while updating generation & pushing
const SLOT_QUEUED: u8 = 2;
const SLOT_RUNNING: u8 = 3;
const SLOT_DONE: u8 = 4;
const SLOT_CANCELLED: u8 = 5;

const NUM_WAIT_STRIPES: usize = 64;

/// Non-blocking status returned by [`PrefetchPool::try_ready`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchStatus {
    /// No prefetch job has been submitted for this slot.
    Idle,
    /// Job is queued or currently being executed by a worker thread.
    InFlight,
    /// Job finished successfully; bytes in `dst[..len]` are visible (`Acquire`).
    Ready,
    /// Job was cancelled before a worker started copying.
    Cancelled,
    /// Job failed with OS error code (`errno`, or `-1` if unknown).
    Failed(i32),
}

/// Terminal outcome returned by [`PrefetchPool::wait_slot`] and [`PrefetchPool::cancel_and_wait`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchOutcome {
    /// No prefetch was active for this slot.
    Idle,
    /// Copy completed intact; bytes in `dst[..len]` are visible (`Acquire`).
    Ready,
    /// Job was cancelled before execution.
    Cancelled,
    /// Job failed with OS error code (`errno`, or `-1` if unknown).
    Failed(i32),
}

/// Errors returned by [`PrefetchPool::submit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchSubmitError {
    SlotOutOfRange { slot: usize, num_slots: usize },
    SlotBusy { slot: usize },
    LenMismatch { src_len: usize, dst_len: usize },
    PoolShutdown,
}

impl fmt::Display for PrefetchSubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SlotOutOfRange { slot, num_slots } => {
                write!(f, "prefetch slot {slot} out of range (num_slots={num_slots})")
            }
            Self::SlotBusy { slot } => {
                write!(f, "prefetch slot {slot} already has an in-flight job")
            }
            Self::LenMismatch { src_len, dst_len } => {
                write!(f, "prefetch source len {src_len} > dst len {dst_len}")
            }
            Self::PoolShutdown => write!(f, "prefetch pool is shutting down"),
        }
    }
}

impl std::error::Error for PrefetchSubmitError {}

/// Source of bytes for a [`PrefetchJob`].
#[derive(Clone)]
pub enum PrefetchSrc {
    /// Contiguous mmap slice `[ptr .. ptr + len)`. Worker issues `madvise(MADV_WILLNEED)`
    /// before copying into `dst`.
    Mmap { ptr: usize, len: usize },
    /// Up to 3 non-contiguous mmap segments (e.g., GGUF `gate + up + down`) packed
    /// sequentially into `dst`.
    MmapSegments {
        segments: [(usize, usize); 3],
        count: usize,
    },
    /// File-backed `pread` (`FileExt::read_at`) from `(file, offset, len)`.
    FileRead {
        file: Arc<File>,
        offset: u64,
        len: usize,
    },
    /// File-backed `pread` with optional `O_DIRECT` (when 4096-aligned) and automatic
    /// buffered fallback.
    FileReadOptDirect {
        file: PrefetchFile,
        offset: u64,
        len: usize,
    },
    /// Aligned `.aegon` expert read through [`DirectExpertFile`] (`O_DIRECT` straight into `dst`,
    /// automatic permanent bounce-buffer fallback on `EINVAL`/`EFAULT`, buffered fallback if needed).
    DirectRead {
        file: DirectExpertFile,
        offset: u64,
        payload_len: usize,
        padded_len: usize,
    },
    /// Lookup order on a T1 miss: try reclaimable T2 RAM tier first (`take_into` -> memcpy + free
    /// T2 copy to keep zero duplicates), falling back to `O_DIRECT` flash read on T2 miss.
    RamTierOrDirect {
        ram_tier: Arc<MoeRamTier>,
        key: ExpertKey,
        file: DirectExpertFile,
        offset: u64,
        payload_len: usize,
        padded_len: usize,
    },
}

impl PrefetchSrc {
    #[inline]
    pub fn total_len(&self) -> usize {
        match self {
            Self::Mmap { len, .. } => *len,
            Self::MmapSegments { segments, count } => {
                let c = (*count).min(3);
                let mut sum = 0usize;
                for i in 0..c {
                    sum += segments[i].1;
                }
                sum
            }
            Self::FileRead { len, .. } | Self::FileReadOptDirect { len, .. } => *len,
            Self::DirectRead { payload_len, .. } | Self::RamTierOrDirect { payload_len, .. } => {
                *payload_len
            }
        }
    }
}

/// Try to satisfy a T1 miss (demand or prefetch) from the reclaimable T2 RAM tier before falling
/// back to flash (`O_DIRECT` / mmap). On hit, copies `payload_len` bytes into `dst`, removes the
/// entry from T2 (zero duplicates), records into `moe_prof::DEMAND_RAM` / `PREFETCH_RAM`, and
/// returns `true`.
#[inline]
pub fn try_promote_from_ram_tier(
    ram_tier: Option<&MoeRamTier>,
    key: ExpertKey,
    dst: &mut [u8],
    is_prefetch: bool,
) -> bool {
    let Some(t2) = ram_tier else {
        return false;
    };
    let prof = moe_prof::on().then(Instant::now);
    let hit = t2.take_into(key, dst).is_some();
    if hit && let Some(t) = prof {
        if is_prefetch {
            moe_prof::PREFETCH_RAM.add(t);
        } else {
            moe_prof::DEMAND_RAM.add(t);
        }
    }
    hit
}

/// Atomic T1↔T2 swap-or-demote helper for a T1 slot that just evicted `old_key` and is being
/// filled with `new_key`. On T2 hit for `new_key`, swaps bytes in place, records into
/// `moe_prof::DEMAND_RAM` / `PREFETCH_RAM`, and returns `true` (no flash read needed). On T2
/// miss, demotes `old_key` into T2 and returns `false` (caller falls back to flash).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn swap_or_demote_ram_tier(
    ram_tier: Option<&MoeRamTier>,
    old_key: ExpertKey,
    old_freq: u8,
    old_len: usize,
    new_key: ExpertKey,
    new_len: usize,
    t1_slot_buf: &mut [u8],
    is_prefetch: bool,
) -> bool {
    let Some(t2) = ram_tier else {
        return false;
    };
    let prof = moe_prof::on().then(Instant::now);
    let hit = t2.swap_or_demote(old_key, old_freq, old_len, new_key, new_len, t1_slot_buf);
    if hit && let Some(t) = prof {
        if is_prefetch {
            moe_prof::PREFETCH_RAM.add(t);
        } else {
            moe_prof::DEMAND_RAM.add(t);
        }
    }
    hit
}

/// Synchronous demand-miss read request routed through the dedicated big-core direct I/O thread
/// with strict priority over queued `L+1` prefetches.
pub struct DirectReadReq {
    pub file: DirectExpertFile,
    pub offset: u64,
    pub payload_len: usize,
    pub padded_len: usize,
    pub dst: *mut u8,
    pub dst_cap: usize,
}

// Safety: caller guarantees exclusive write access to `dst[..dst_cap]` until `read_demand*` returns.
unsafe impl Send for DirectReadReq {}

/// Async copy job targeting one reserved cache slot.
pub struct PrefetchJob {
    pub slot: usize,
    pub src: PrefetchSrc,
    pub dst: *mut u8,
    pub len: usize,
}

// Safety: caller upholds the slot ownership protocol documented on `PrefetchPool::submit`.
unsafe impl Send for PrefetchJob {}

struct QueuedJob {
    job: PrefetchJob,
    generation: u64,
}

struct SlotSync {
    state: AtomicU8,
    generation: AtomicU64,
    error_code: AtomicI32,
}

impl SlotSync {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_IDLE),
            generation: AtomicU64::new(0),
            error_code: AtomicI32::new(0),
        }
    }
}

struct WaitStripe {
    lock: Mutex<()>,
    cv: Condvar,
}

impl WaitStripe {
    fn new() -> Self {
        Self {
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }
}

struct DemandWaiter {
    done: Mutex<Option<io::Result<()>>>,
    cv: Condvar,
}

struct DemandJob {
    reqs: Vec<DirectReadReq>,
    waiter: Arc<DemandWaiter>,
}

struct QueueState {
    demand_jobs: VecDeque<DemandJob>,
    jobs: VecDeque<QueuedJob>,
    shutdown: bool,
}

struct PoolShared {
    slots: Vec<SlotSync>,
    stripes: Vec<WaitStripe>,
    queue: Mutex<QueueState>,
    queue_cv: Condvar,
    shutting_down: AtomicBool,
    pinned_cpu: AtomicI32,
}

impl PoolShared {
    #[inline]
    fn notify_slot(&self, slot: usize) {
        let stripe = &self.stripes[slot & (NUM_WAIT_STRIPES - 1)];
        let _g = stripe.lock.lock().unwrap();
        stripe.cv.notify_all();
    }

    fn run_worker(&self, pin_big_core: bool) {
        if pin_big_core
            && let Some(cpu) = pin_current_thread_to_big_core()
        {
            self.pinned_cpu.store(cpu as i32, Ordering::Release);
        }
        let mut bounce = AlignedBounceBuf::new();
        loop {
            enum WorkItem {
                Demand(DemandJob),
                Prefetch(PrefetchJob),
            }
            // Pop and claim under the queue lock. Demand reads ALWAYS jump ahead of queued
            // prefetches. `submit` publishes a slot's next generation under the same lock, so a
            // stale cancelled entry can never claim a resubmitted slot.
            let item = {
                let mut q = self.queue.lock().unwrap();
                loop {
                    if let Some(d) = q.demand_jobs.pop_front() {
                        break WorkItem::Demand(d);
                    }
                    if let Some(QueuedJob { job, generation }) = q.jobs.pop_front() {
                        let sync = &self.slots[job.slot];
                        if sync.generation.load(Ordering::Acquire) == generation
                            && sync
                                .state
                                .compare_exchange(
                                    SLOT_QUEUED,
                                    SLOT_RUNNING,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                )
                                .is_ok()
                        {
                            break WorkItem::Prefetch(job);
                        }
                        continue;
                    }
                    if q.shutdown {
                        return;
                    }
                    q = self.queue_cv.wait(q).unwrap();
                }
            };
            match item {
                WorkItem::Demand(task) => {
                    let mut res = Ok(());
                    for req in &task.reqs {
                        let prof = moe_prof::on().then(Instant::now);
                        if let Err(e) = read_expert_into(
                            &req.file,
                            &mut bounce,
                            req.offset,
                            req.payload_len,
                            req.padded_len,
                            req.dst,
                            req.dst_cap,
                        ) {
                            res = Err(e);
                            break;
                        }
                        if let Some(t) = prof {
                            moe_prof::DEMAND_FLASH.add(t);
                        }
                    }
                    let mut guard = task.waiter.done.lock().unwrap();
                    *guard = Some(res);
                    task.waiter.cv.notify_one();
                }
                WorkItem::Prefetch(job) => {
                    let sync = &self.slots[job.slot];
                    let res = execute_copy(&job, &mut bounce);
                    match res {
                        Ok(()) => {
                            sync.error_code.store(0, Ordering::Relaxed);
                            sync.state.store(SLOT_DONE, Ordering::Release);
                        }
                        Err(e) => {
                            let code = e.raw_os_error().unwrap_or(-1);
                            sync.error_code.store(code, Ordering::Relaxed);
                            sync.state.store(SLOT_CANCELLED, Ordering::Release);
                        }
                    }
                    self.notify_slot(job.slot);
                }
            }
        }
    }
}

fn execute_copy(job: &PrefetchJob, bounce: &mut AlignedBounceBuf) -> io::Result<()> {
    match &job.src {
        PrefetchSrc::Mmap { ptr: src_addr, len } => {
            if *len == 0 {
                return Ok(());
            }
            let src_ptr = *src_addr as *const u8;
            let prof = moe_prof::on().then(|| (moe_prof::in_ram(src_ptr, *len), Instant::now()));
            madvise_willneed(src_ptr, *len);
            unsafe {
                ptr::copy_nonoverlapping(src_ptr, job.dst, *len);
            }
            if let Some((ram, t)) = prof {
                if ram { &moe_prof::PREFETCH_RAM } else { &moe_prof::PREFETCH_FLASH }.add(t);
            }
            Ok(())
        }
        PrefetchSrc::MmapSegments { segments, count } => {
            let c = (*count).min(3);
            for i in 0..c {
                let (addr, len) = segments[i];
                if len > 0 {
                    madvise_willneed(addr as *const u8, len);
                }
            }
            let mut off = 0usize;
            for i in 0..c {
                let (addr, len) = segments[i];
                if len > 0 {
                    unsafe {
                        ptr::copy_nonoverlapping(addr as *const u8, job.dst.add(off), len);
                    }
                    off += len;
                }
            }
            Ok(())
        }
        PrefetchSrc::FileRead { file, offset, len } => {
            if *len == 0 {
                return Ok(());
            }
            let dst_slice = unsafe { std::slice::from_raw_parts_mut(job.dst, *len) };
            pread_exact(file, *offset, dst_slice)
        }
        PrefetchSrc::FileReadOptDirect { file, offset, len } => {
            if *len == 0 {
                return Ok(());
            }
            let dst_slice = unsafe { std::slice::from_raw_parts_mut(job.dst, *len) };
            if let Some(ref df) = file.direct {
                let aligned = (*offset % 4096 == 0)
                    && (*len % 4096 == 0)
                    && ((job.dst as usize) % 4096 == 0);
                if aligned && pread_exact(df, *offset, dst_slice).is_ok() {
                    return Ok(());
                }
            }
            pread_exact(&file.buffered, *offset, dst_slice)
        }
        PrefetchSrc::DirectRead {
            file,
            offset,
            payload_len,
            padded_len,
        } => {
            let prof = moe_prof::on().then(Instant::now);
            let res = read_expert_into(
                file,
                bounce,
                *offset,
                *payload_len,
                *padded_len,
                job.dst,
                job.len,
            );
            if let Some(t) = prof {
                moe_prof::PREFETCH_FLASH.add(t);
            }
            res
        }
        PrefetchSrc::RamTierOrDirect {
            ram_tier,
            key,
            file,
            offset,
            payload_len,
            padded_len,
        } => {
            if *payload_len > 0 && job.len >= *payload_len {
                let dst_slice = unsafe { std::slice::from_raw_parts_mut(job.dst, *payload_len) };
                if try_promote_from_ram_tier(Some(ram_tier.as_ref()), *key, dst_slice, true) {
                    return Ok(());
                }
            }
            let prof = moe_prof::on().then(Instant::now);
            let res = read_expert_into(
                file,
                bounce,
                *offset,
                *payload_len,
                *padded_len,
                job.dst,
                job.len,
            );
            if let Some(t) = prof {
                moe_prof::PREFETCH_FLASH.add(t);
            }
            res
        }
    }
}

/// Background worker thread pool for overlapping `L+1` MoE expert loads with GPU/DSP compute,
/// or a single big-core-pinned direct I/O thread serving both demand misses and `L+1` prefetches.
pub struct PrefetchPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    is_direct: bool,
}

impl PrefetchPool {
    /// Spawn `num_workers` background I/O threads serving up to `num_slots` cache slots (legacy mmap path).
    pub fn new(num_slots: usize, num_workers: usize) -> Self {
        Self::new_inner(num_slots, num_workers.max(1), false)
    }

    /// Spawn **one** dedicated direct-I/O thread (`aegon-dio-io`), pinned to the highest-capacity
    /// big core on Android (no-op elsewhere). Serves both prioritized demand misses
    /// ([`Self::read_demand_batch`]) and async `L+1` prefetches ([`Self::submit`]) without
    /// multi-core UFS queue contention.
    pub fn new_direct(num_slots: usize) -> Self {
        Self::new_inner(num_slots, 1, true)
    }

    fn new_inner(num_slots: usize, n_workers: usize, is_direct: bool) -> Self {
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(SlotSync::new());
        }
        let mut stripes = Vec::with_capacity(NUM_WAIT_STRIPES);
        for _ in 0..NUM_WAIT_STRIPES {
            stripes.push(WaitStripe::new());
        }
        let shared = Arc::new(PoolShared {
            slots,
            stripes,
            queue: Mutex::new(QueueState {
                demand_jobs: VecDeque::with_capacity(8),
                jobs: VecDeque::with_capacity(64),
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            shutting_down: AtomicBool::new(false),
            pinned_cpu: AtomicI32::new(-1),
        });

        let mut workers = Vec::with_capacity(n_workers);
        for tid in 0..n_workers {
            let sh = Arc::clone(&shared);
            let name = if is_direct {
                "aegon-dio-io".to_string()
            } else {
                format!("aegon-prefetch-{tid}")
            };
            let h = thread::Builder::new()
                .name(name)
                .spawn(move || sh.run_worker(is_direct))
                .expect("failed to spawn aegon prefetch worker thread");
            workers.push(h);
        }

        Self {
            shared,
            workers,
            is_direct,
        }
    }

    #[inline]
    pub fn is_direct(&self) -> bool {
        self.is_direct
    }

    #[inline]
    pub fn pinned_cpu(&self) -> Option<usize> {
        let c = self.shared.pinned_cpu.load(Ordering::Acquire);
        if c >= 0 { Some(c as usize) } else { None }
    }

    #[inline]
    pub fn num_slots(&self) -> usize {
        self.shared.slots.len()
    }

    #[inline]
    pub fn num_workers(&self) -> usize {
        self.workers.len()
    }

    /// Execute a synchronous demand-miss batch on the dedicated I/O thread with strict priority
    /// over any queued prefetch jobs. Blocks until all requests complete or the first error occurs.
    ///
    /// # Safety
    /// Every request's `dst[..dst_cap]` must be valid, writable, and exclusively owned by the
    /// caller for the duration of this call.
    pub unsafe fn read_demand_batch(&self, reqs: Vec<DirectReadReq>) -> io::Result<()> {
        if reqs.is_empty() {
            return Ok(());
        }
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "prefetch pool is shutting down",
            ));
        }
        let waiter = Arc::new(DemandWaiter {
            done: Mutex::new(None),
            cv: Condvar::new(),
        });
        {
            let mut q = self.shared.queue.lock().unwrap();
            if q.shutdown {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "prefetch pool is shutting down",
                ));
            }
            q.demand_jobs.push_back(DemandJob {
                reqs,
                waiter: Arc::clone(&waiter),
            });
        }
        self.shared.queue_cv.notify_one();

        let mut guard = waiter.done.lock().unwrap();
        loop {
            if let Some(res) = guard.take() {
                return res;
            }
            guard = waiter.cv.wait(guard).unwrap();
        }
    }

    /// Convenience wrapper for a single prioritized demand-miss read.
    ///
    /// # Safety
    /// Same safety contract as [`Self::read_demand_batch`].
    pub unsafe fn read_demand(&self, req: DirectReadReq) -> io::Result<()> {
        unsafe { self.read_demand_batch(vec![req]) }
    }

    /// Submit a prefetch copy job for `job.slot`.
    ///
    /// # Safety
    /// - Caller must hold exclusive write reservation for `job.slot` (e.g., via
    ///   `ExpertCache::prefetch_reserve`) so `job.dst[..job.len]` is valid, writable, and not
    ///   aliased by any reader or other writer until `wait_slot(job.slot)` or
    ///   `cancel_and_wait(job.slot)` returns.
    /// - For `PrefetchSrc::Mmap` / `MmapSegments`, the source memory must remain valid and
    ///   unmodified until the job reaches a terminal state.
    pub unsafe fn submit(&self, job: PrefetchJob) -> Result<(), PrefetchSubmitError> {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(PrefetchSubmitError::PoolShutdown);
        }
        let num_slots = self.shared.slots.len();
        if job.slot >= num_slots {
            return Err(PrefetchSubmitError::SlotOutOfRange {
                slot: job.slot,
                num_slots,
            });
        }
        let src_len = job.src.total_len();
        if src_len > job.len {
            return Err(PrefetchSubmitError::LenMismatch {
                src_len,
                dst_len: job.len,
            });
        }

        let sync = &self.shared.slots[job.slot];
        // Transition terminal/idle state -> SLOT_CLAIMED so no concurrent submit can race.
        loop {
            let cur = sync.state.load(Ordering::Acquire);
            if cur == SLOT_CLAIMED || cur == SLOT_QUEUED || cur == SLOT_RUNNING {
                return Err(PrefetchSubmitError::SlotBusy { slot: job.slot });
            }
            if sync
                .state
                .compare_exchange(cur, SLOT_CLAIMED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }

        sync.error_code.store(0, Ordering::Relaxed);
        {
            let mut q = self.shared.queue.lock().unwrap();
            if q.shutdown {
                sync.state.store(SLOT_CANCELLED, Ordering::Release);
                drop(q);
                self.shared.notify_slot(job.slot);
                return Err(PrefetchSubmitError::PoolShutdown);
            }
            let generation = sync.generation.fetch_add(1, Ordering::AcqRel) + 1;
            sync.state.store(SLOT_QUEUED, Ordering::Release);
            q.jobs.push_back(QueuedJob { job, generation });
        }
        self.shared.queue_cv.notify_one();
        Ok(())
    }

    /// Non-blocking status check for `slot` (lock-free `Acquire` load).
    #[inline]
    pub fn try_ready(&self, slot: usize) -> PrefetchStatus {
        let sync = &self.shared.slots[slot];
        match sync.state.load(Ordering::Acquire) {
            SLOT_IDLE => PrefetchStatus::Idle,
            SLOT_CLAIMED | SLOT_QUEUED | SLOT_RUNNING => PrefetchStatus::InFlight,
            SLOT_DONE => PrefetchStatus::Ready,
            SLOT_CANCELLED => {
                let err = sync.error_code.load(Ordering::Relaxed);
                if err != 0 {
                    PrefetchStatus::Failed(err)
                } else {
                    PrefetchStatus::Cancelled
                }
            }
            _ => PrefetchStatus::Idle,
        }
    }

    /// Block until `slot`'s prefetch job reaches a terminal state (`Ready`, `Cancelled`, `Failed`,
    /// or `Idle`). Lock-free fast path when the job has already completed!
    pub fn wait_slot(&self, slot: usize) -> PrefetchOutcome {
        let sync = &self.shared.slots[slot];
        if let Some(out) = decode_terminal(sync, sync.state.load(Ordering::Acquire)) {
            return out;
        }
        let stripe = &self.shared.stripes[slot & (NUM_WAIT_STRIPES - 1)];
        let mut guard = stripe.lock.lock().unwrap();
        loop {
            let st = sync.state.load(Ordering::Acquire);
            if let Some(out) = decode_terminal(sync, st) {
                return out;
            }
            guard = stripe.cv.wait(guard).unwrap();
        }
    }

    /// Attempt non-blocking cancellation of a **queued** job for `slot`.
    ///
    /// Returns `true` if the job was cancelled before any worker claimed it (in which case no
    /// worker will touch `slot`'s buffer). Returns `false` if the job is already `Running`,
    /// `Done`, `Cancelled`, or `Idle` — callers must still call `wait_slot(slot)` before reusing
    /// `slot` if it was `Running` (or use [`Self::cancel_and_wait`]).
    pub fn cancel_slot(&self, slot: usize) -> bool {
        let sync = &self.shared.slots[slot];
        if sync
            .state
            .compare_exchange(
                SLOT_QUEUED,
                SLOT_CANCELLED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            sync.error_code.store(0, Ordering::Relaxed);
            self.shared.notify_slot(slot);
            true
        } else {
            false
        }
    }

    /// Cancel `slot` if still queued, or wait for its in-flight worker copy to finish.
    ///
    /// Upon return, no worker thread holds any reference to `slot`'s destination buffer.
    pub fn cancel_and_wait(&self, slot: usize) -> PrefetchOutcome {
        if self.cancel_slot(slot) {
            return PrefetchOutcome::Cancelled;
        }
        self.wait_slot(slot)
    }

    /// Reset a quiescent slot back to `Idle` (optional housekeeping; `submit` also accepts
    /// `Done` / `Cancelled` slots directly).
    pub fn reset_slot(&self, slot: usize) {
        let sync = &self.shared.slots[slot];
        let cur = sync.state.load(Ordering::Acquire);
        if cur == SLOT_DONE || cur == SLOT_CANCELLED {
            let _ = sync.state.compare_exchange(
                cur,
                SLOT_IDLE,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    /// Cancel every currently queued job across the pool (does not interrupt jobs already running).
    pub fn cancel_all_queued(&self) -> usize {
        let mut cancelled = 0usize;
        for (slot, sync) in self.shared.slots.iter().enumerate() {
            if sync
                .state
                .compare_exchange(
                    SLOT_QUEUED,
                    SLOT_CANCELLED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                sync.error_code.store(0, Ordering::Relaxed);
                self.shared.notify_slot(slot);
                cancelled += 1;
            }
        }
        cancelled
    }

    /// Cancel all queued jobs and wait for every running job to finish so all slot buffers are
    /// guaranteed quiescent.
    pub fn drain_all(&self) {
        self.cancel_all_queued();
        for slot in 0..self.shared.slots.len() {
            let _ = self.wait_slot(slot);
        }
    }
}

impl Drop for PrefetchPool {
    fn drop(&mut self) {
        self.shared.shutting_down.store(true, Ordering::Release);
        self.cancel_all_queued();
        let pending_demand: Vec<DemandJob> = {
            let mut q = self.shared.queue.lock().unwrap();
            q.shutdown = true;
            q.jobs.clear();
            q.demand_jobs.drain(..).collect()
        };
        for task in pending_demand {
            let mut g = task.waiter.done.lock().unwrap();
            *g = Some(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "prefetch pool shut down",
            )));
            task.waiter.cv.notify_one();
        }
        self.shared.queue_cv.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline]
fn decode_terminal(sync: &SlotSync, state: u8) -> Option<PrefetchOutcome> {
    match state {
        SLOT_IDLE => Some(PrefetchOutcome::Idle),
        SLOT_DONE => Some(PrefetchOutcome::Ready),
        SLOT_CANCELLED => {
            let err = sync.error_code.load(Ordering::Relaxed);
            if err != 0 {
                Some(PrefetchOutcome::Failed(err))
            } else {
                Some(PrefetchOutcome::Cancelled)
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn naive_router_topk(
        hidden: &[f32],
        norm_weight: Option<&[f32]>,
        eps: f32,
        router_weight: &[f32],
        num_experts: usize,
        k: usize,
    ) -> Vec<(u32, f32)> {
        let hs = hidden.len();
        let x: Vec<f32> = if let Some(nw) = norm_weight {
            let sq: f32 = hidden.iter().map(|&v| v * v).sum();
            let inv = 1.0 / (sq / hs as f32 + eps).sqrt();
            hidden
                .iter()
                .zip(nw.iter())
                .map(|(&h, &w)| h * inv * w)
                .collect()
        } else {
            hidden.to_vec()
        };
        let mut scores: Vec<(u32, f32)> = (0..num_experts)
            .map(|e| {
                let row = &router_weight[e * hs..(e + 1) * hs];
                let s: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
                (e as u32, s)
            })
            .collect();
        scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scores.truncate(k);
        scores
    }

    #[test]
    fn eight_bit_router_predicts_the_same_experts() {
        let (experts, hs) = (256usize, 2048usize);
        let mut seed = 1u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let router: Vec<f32> = (0..experts * hs).map(|_| rnd()).collect();
        let small = RouterI8::new(&router, experts);
        let (mut same, mut scratch, mut scratch_i) = (0, Vec::new(), Vec::new());
        for t in 0..50 {
            let mut hidden: Vec<f32> = (0..hs).map(|_| rnd()).collect();
            hidden[t] = 40.0; // Real hidden states have a few very large values.
            let (mut a, mut b) = ([0u32; 8], [0u32; 8]);
            predict_router_topk_with_scores(&hidden, None, 1e-6, &router, experts, &mut a, None, &mut scratch);
            assert_eq!(small.predict(&hidden, &mut b, None, &mut scratch_i), 8);
            same += b.iter().filter(|e| a.contains(e)).count();
        }
        assert!(same >= 390, "only {same} of 400 predictions agree");
        // The largest possible sum must not overflow.
        let ones = RouterI8::new(&vec![-1.0; 4 * hs], 4);
        let mut score = [0.0f32; 1];
        ones.predict(&vec![-3.0; hs], &mut [0], Some(&mut score), &mut scratch_i);
        assert!((score[0] - 3.0 * hs as f32).abs() < 1.0, "{}", score[0]);
    }

    #[test]
    fn router_prediction_matches_naive_reference_with_and_without_norm() {
        let hidden_size = 259; // deliberately non-multiple of 8 to test tail loop
        let num_experts = 256;
        let hidden: Vec<f32> = (0..hidden_size)
            .map(|i| ((i as f32 * 0.37).sin()) * 1.3 - 0.15)
            .collect();
        let norm_w: Vec<f32> = (0..hidden_size)
            .map(|i| 0.8 + 0.4 * ((i as f32 * 0.19).cos()))
            .collect();
        let router_w: Vec<f32> = (0..num_experts * hidden_size)
            .map(|i| ((i as f32 * 0.0137).sin()) * 0.5)
            .collect();

        // Without norm, k = 8
        let mut out_ids = [0u32; 8];
        let mut out_sc = [0.0f32; 8];
        let mut scratch = Vec::new();
        let n = predict_router_topk_with_scores(
            &hidden,
            None,
            1e-6,
            &router_w,
            num_experts,
            &mut out_ids,
            Some(&mut out_sc),
            &mut scratch,
        );
        assert_eq!(n, 8);
        let ref_no_norm = naive_router_topk(&hidden, None, 1e-6, &router_w, num_experts, 8);
        for i in 0..8 {
            assert_eq!(out_ids[i], ref_no_norm[i].0, "mismatch at rank {i}");
            assert!((out_sc[i] - ref_no_norm[i].1).abs() < 1e-4);
        }

        // With RMSNorm, k = 12 (top_k + margin)
        let mut out_ids_12 = [0u32; 12];
        let mut out_sc_12 = [0.0f32; 12];
        let n2 = predict_router_topk_with_scores(
            &hidden,
            Some(&norm_w),
            1e-6,
            &router_w,
            num_experts,
            &mut out_ids_12,
            Some(&mut out_sc_12),
            &mut scratch,
        );
        assert_eq!(n2, 12);
        let ref_norm = naive_router_topk(&hidden, Some(&norm_w), 1e-6, &router_w, num_experts, 12);
        for i in 0..12 {
            assert_eq!(out_ids_12[i], ref_norm[i].0, "normed mismatch at rank {i}");
            assert!((out_sc_12[i] - ref_norm[i].1).abs() < 1e-4);
        }
    }

    #[test]
    fn prefetch_mmap_segments_and_file_pread_checksums() {
        let slot_len = 16384usize;
        let num_slots = 8usize;
        let mut slabs = vec![0u8; num_slots * slot_len];

        // Create a temporary file with deterministic chunks.
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_prefetch_test_{}.bin",
            std::process::id()
        ));
        let mut src_data = vec![0u8; 4 * slot_len];
        for (i, b) in src_data.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
        }
        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&src_data).unwrap();
            f.flush().unwrap();
        }
        let pf = PrefetchFile::open(&tmp_path, true).unwrap();
        let pool = PrefetchPool::new(num_slots, 4);

        // Slot 0: Mmap contiguous copy
        let dst0 = slabs.as_mut_ptr();
        unsafe {
            pool.submit(PrefetchJob {
                slot: 0,
                src: PrefetchSrc::Mmap {
                    ptr: src_data.as_ptr() as usize,
                    len: slot_len,
                },
                dst: dst0,
                len: slot_len,
            })
            .unwrap();
        }

        // Slot 1: MmapSegments (3-way GGUF gate+up+down style)
        let s_a = &src_data[0..4096];
        let s_b = &src_data[slot_len..slot_len + 4096];
        let s_c = &src_data[2 * slot_len..2 * slot_len + 8192];
        let mut expected_seg = Vec::with_capacity(slot_len);
        expected_seg.extend_from_slice(s_a);
        expected_seg.extend_from_slice(s_b);
        expected_seg.extend_from_slice(s_c);
        let dst1 = unsafe { slabs.as_mut_ptr().add(1 * slot_len) };
        unsafe {
            pool.submit(PrefetchJob {
                slot: 1,
                src: PrefetchSrc::MmapSegments {
                    segments: [
                        (s_a.as_ptr() as usize, s_a.len()),
                        (s_b.as_ptr() as usize, s_b.len()),
                        (s_c.as_ptr() as usize, s_c.len()),
                    ],
                    count: 3,
                },
                dst: dst1,
                len: slot_len,
            })
            .unwrap();
        }

        // Slot 2: FileRead (buffered pread)
        let dst2 = unsafe { slabs.as_mut_ptr().add(2 * slot_len) };
        unsafe {
            pool.submit(PrefetchJob {
                slot: 2,
                src: PrefetchSrc::FileRead {
                    file: Arc::clone(pf.buffered()),
                    offset: (2 * slot_len) as u64,
                    len: slot_len,
                },
                dst: dst2,
                len: slot_len,
            })
            .unwrap();
        }

        // Slot 3: FileReadOptDirect (tries O_DIRECT if aligned, else falls back cleanly)
        let dst3 = unsafe { slabs.as_mut_ptr().add(3 * slot_len) };
        unsafe {
            pool.submit(PrefetchJob {
                slot: 3,
                src: PrefetchSrc::FileReadOptDirect {
                    file: pf.clone(),
                    offset: (3 * slot_len) as u64,
                    len: slot_len,
                },
                dst: dst3,
                len: slot_len,
            })
            .unwrap();
        }

        assert_eq!(pool.wait_slot(0), PrefetchOutcome::Ready);
        assert_eq!(pool.wait_slot(1), PrefetchOutcome::Ready);
        assert_eq!(pool.wait_slot(2), PrefetchOutcome::Ready);
        assert_eq!(pool.wait_slot(3), PrefetchOutcome::Ready);

        assert_eq!(
            fnv1a_64(&slabs[0..slot_len]),
            fnv1a_64(&src_data[0..slot_len])
        );
        assert_eq!(
            fnv1a_64(&slabs[slot_len..2 * slot_len]),
            fnv1a_64(&expected_seg)
        );
        assert_eq!(
            fnv1a_64(&slabs[2 * slot_len..3 * slot_len]),
            fnv1a_64(&src_data[2 * slot_len..3 * slot_len])
        );
        assert_eq!(
            fnv1a_64(&slabs[3 * slot_len..4 * slot_len]),
            fnv1a_64(&src_data[3 * slot_len..4 * slot_len])
        );

        drop(pool);
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn prefetch_concurrent_stress_random_cancel_and_checksums() {
        const NUM_SLOTS: usize = 64;
        const SLOT_LEN: usize = 8192;
        const NUM_BLOBS: usize = 128;
        const NUM_CLIENT_THREADS: usize = 8;
        const OPS_PER_THREAD: usize = 150;

        // Build 128 distinct source blobs + a backing temp file for pread jobs.
        let mut blobs = vec![0u8; NUM_BLOBS * SLOT_LEN];
        let mut blob_hashes = [0u64; NUM_BLOBS];
        for b in 0..NUM_BLOBS {
            let slice = &mut blobs[b * SLOT_LEN..(b + 1) * SLOT_LEN];
            for (i, byte) in slice.iter_mut().enumerate() {
                *byte = (((b + 1).wrapping_mul(251) ^ i.wrapping_mul(17) ^ (i >> 5)) & 0xFF) as u8;
            }
            blob_hashes[b] = fnv1a_64(slice);
        }

        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_prefetch_stress_{}.bin",
            std::process::id()
        ));
        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&blobs).unwrap();
            f.flush().unwrap();
        }
        let file = Arc::new(File::open(&tmp_path).unwrap());

        // Allocate slab memory owned for the entire duration of the test (freed after pool drops).
        let mut slab_mem = vec![0xAAu8; NUM_SLOTS * SLOT_LEN];
        let slab_base = slab_mem.as_mut_ptr() as usize;
        let blobs_base = blobs.as_ptr() as usize;

        let pool = Arc::new(PrefetchPool::new(NUM_SLOTS, 6));
        let ready_count = Arc::new(AtomicUsize::new(0));
        let cancel_count = Arc::new(AtomicUsize::new(0));

        // Each client thread owns a disjoint partition of 8 slots (mirroring exclusive
        // reservation from ExpertCache) and hammers submit / try_ready / cancel_and_wait / wait_slot.
        let mut handles = Vec::new();
        for tid in 0..NUM_CLIENT_THREADS {
            let pool = Arc::clone(&pool);
            let file = Arc::clone(&file);
            let ready_count = Arc::clone(&ready_count);
            let cancel_count = Arc::clone(&cancel_count);
            handles.push(thread::spawn(move || {
                let slot_start = tid * (NUM_SLOTS / NUM_CLIENT_THREADS);
                let slot_count = NUM_SLOTS / NUM_CLIENT_THREADS;
                let mut rng = (tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let mut next_u64 = || {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
                };

                for iter in 0..OPS_PER_THREAD {
                    // Submit a burst of up to 4 disjoint slots in this thread's partition.
                    let burst = ((next_u64() as usize) % 4) + 1;
                    let mut active: Vec<(usize, usize)> = Vec::with_capacity(burst);
                    for j in 0..burst {
                        let slot = slot_start + ((iter + j) % slot_count);
                        let blob_id = (next_u64() as usize) % NUM_BLOBS;
                        let dst = (slab_base + slot * SLOT_LEN) as *mut u8;
                        // Poison slot before handoff so a stale read would fail checksum!
                        unsafe {
                            ptr::write_bytes(dst, 0xCC, SLOT_LEN);
                        }
                        let src = if (next_u64() & 1) == 0 {
                            PrefetchSrc::Mmap {
                                ptr: blobs_base + blob_id * SLOT_LEN,
                                len: SLOT_LEN,
                            }
                        } else {
                            PrefetchSrc::FileRead {
                                file: Arc::clone(&file),
                                offset: (blob_id * SLOT_LEN) as u64,
                                len: SLOT_LEN,
                            }
                        };
                        unsafe {
                            pool.submit(PrefetchJob {
                                slot,
                                src,
                                dst,
                                len: SLOT_LEN,
                            })
                            .expect("disjoint slot must not be busy");
                        }
                        active.push((slot, blob_id));
                    }

                    // Randomly cancel ~35% of jobs and wait on the rest; verify checksums!
                    for (slot, blob_id) in active {
                        let do_cancel = (next_u64() % 100) < 35;
                        let outcome = if do_cancel {
                            pool.cancel_and_wait(slot)
                        } else {
                            // Also exercise non-blocking try_ready polling occasionally.
                            if pool.try_ready(slot) == PrefetchStatus::Ready {
                                PrefetchOutcome::Ready
                            } else {
                                pool.wait_slot(slot)
                            }
                        };
                        match outcome {
                            PrefetchOutcome::Ready => {
                                let dst_slice = unsafe {
                                    std::slice::from_raw_parts(
                                        (slab_base + slot * SLOT_LEN) as *const u8,
                                        SLOT_LEN,
                                    )
                                };
                                let got = fnv1a_64(dst_slice);
                                assert_eq!(
                                    got, blob_hashes[blob_id],
                                    "corrupted bytes on slot {slot} blob {blob_id}!"
                                );
                                ready_count.fetch_add(1, Ordering::Relaxed);
                            }
                            PrefetchOutcome::Cancelled => {
                                assert!(do_cancel, "unexpected cancellation on non-cancelled job");
                                cancel_count.fetch_add(1, Ordering::Relaxed);
                            }
                            other => panic!("unexpected prefetch outcome: {other:?}"),
                        }
                    }
                }
            }));
        }

        for h in handles {
            h.join().expect("stress client thread panicked");
        }
        pool.drain_all();
        drop(pool);
        // Keep slab_mem and blobs alive until after pool drops.
        drop(slab_mem);
        drop(blobs);
        let _ = std::fs::remove_file(&tmp_path);

        let r = ready_count.load(Ordering::Relaxed);
        let c = cancel_count.load(Ordering::Relaxed);
        assert!(r > 500, "expected many completed jobs, got {r}");
        assert!(c > 0, "expected some cancelled jobs in stress test, got {c}");
    }

    #[test]
    fn cache_and_prefetch_pool_end_to_end_handoff() {
        use crate::moe_cache::{ExpertCache, ExpertCacheConfig, SlotDecision, SlotState};

        let num_slots = 16usize;
        let slot_len = 4096usize;
        let mut cache = ExpertCache::new(ExpertCacheConfig::new(4, 32, 4, num_slots));
        let pool = PrefetchPool::new(num_slots, 2);
        let mut slabs = vec![0u8; num_slots * slot_len];

        // Synthetic weight blobs for layer 1 experts 0..4
        let mut src_blobs = vec![0u8; 4 * slot_len];
        for e in 0..4 {
            src_blobs[e * slot_len..(e + 1) * slot_len].fill((e as u8) + 0x11);
        }

        // Speculatively reserve & submit layer 1 experts 0..4 while layer 0 is active
        let mut l0_out = [SlotDecision::Hit(0); 4];
        cache.plan_single(0, &[0, 1, 2, 3], &mut l0_out).unwrap();

        let mut prefetched_slots = Vec::new();
        for e in 0..4u32 {
            let slot = cache.prefetch_reserve(1, e).expect("probation slot available");
            assert_eq!(cache.slot_state(slot), SlotState::Prefetching);
            // Verify L+1 prefetch did NOT clobber any of layer 0's pinned slots!
            for d in l0_out {
                assert_ne!(slot, d.slot());
            }
            unsafe {
                pool.submit(PrefetchJob {
                    slot,
                    src: PrefetchSrc::Mmap {
                        ptr: src_blobs.as_ptr().add((e as usize) * slot_len) as usize,
                        len: slot_len,
                    },
                    dst: slabs.as_mut_ptr().add(slot * slot_len),
                    len: slot_len,
                })
                .unwrap();
            }
            prefetched_slots.push((e, slot));
        }

        // Now execute layer 1 demanding [0, 1, 2, 3]
        let mut l1_out = [SlotDecision::Hit(0); 4];
        let sum = cache.plan_single(1, &[0, 1, 2, 3], &mut l1_out).unwrap();
        assert_eq!(sum.prefetch_pending, 4);
        assert_eq!(sum.misses, 0);

        for (i, d) in l1_out.iter().enumerate() {
            let slot = d.slot();
            assert_eq!(pool.wait_slot(slot), PrefetchOutcome::Ready);
            cache.prefetch_complete(slot);
            let got = &slabs[slot * slot_len..(slot + 1) * slot_len];
            assert!(got.iter().all(|&b| b == (i as u8) + 0x11));
        }
        assert_eq!(cache.stats().prefetch_hits, 4);
        assert_eq!(cache.inflight_prefetches(), 0);
        drop(pool);
    }

    struct AlignedTestBuf {
        ptr: *mut u8,
        len: usize,
    }

    impl AlignedTestBuf {
        fn new(len: usize, fill: u8) -> Self {
            let layout = Layout::from_size_align(len, 4096).unwrap();
            let ptr = unsafe { alloc(layout) };
            assert!(!ptr.is_null());
            unsafe { ptr::write_bytes(ptr, fill, len) };
            Self { ptr, len }
        }

        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for AlignedTestBuf {
        fn drop(&mut self) {
            let layout = Layout::from_size_align(self.len, 4096).unwrap();
            unsafe { dealloc(self.ptr, layout) };
        }
    }

    fn real_fs_temp_path(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        // Place under target/ (real ext4/F2FS filesystem, NOT tmpfs) so O_DIRECT is supported.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp_dio_tests");
        let _ = std::fs::create_dir_all(&dir);
        dir.join(format!("aegon_dio_{tag}_{}_{}.bin", std::process::id(), seq))
    }

    #[test]
    fn direct_io_mode_parsing_and_big_core_picker() {
        assert_eq!(parse_direct_io_mode(None), DirectIoMode::Auto);
        assert_eq!(parse_direct_io_mode(Some("")), DirectIoMode::Auto);
        assert_eq!(parse_direct_io_mode(Some("auto")), DirectIoMode::Auto);
        assert_eq!(parse_direct_io_mode(Some("AUTO")), DirectIoMode::Auto);
        assert_eq!(parse_direct_io_mode(Some("1")), DirectIoMode::Force);
        assert_eq!(parse_direct_io_mode(Some("true")), DirectIoMode::Force);
        assert_eq!(parse_direct_io_mode(Some("force")), DirectIoMode::Force);
        assert_eq!(parse_direct_io_mode(Some("0")), DirectIoMode::Off);
        assert_eq!(parse_direct_io_mode(Some("false")), DirectIoMode::Off);
        assert_eq!(parse_direct_io_mode(Some("off")), DirectIoMode::Off);

        // Snapdragon 8 Gen 3 style capacities: 2 little (300), 5 mid (750), 1 prime (1024)
        let cpus = [
            (0, 300, 2265600),
            (1, 300, 2265600),
            (2, 750, 2956800),
            (5, 750, 3148800),
            (7, 1024, 3398400),
        ];
        assert_eq!(pick_big_core_from_entries(&cpus), Some(7));

        // Without cpu_capacity (all 0), tie-break on max freq then CPU ID
        let no_cap = [(0, 0, 2400000), (3, 0, 3400000), (2, 0, 3400000)];
        assert_eq!(pick_big_core_from_entries(&no_cap), Some(3));
        assert_eq!(pick_big_core_from_entries(&[]), None);

        // Host sysfs discovery should not panic
        let _ = discover_big_core_cpu();
    }

    #[test]
    fn direct_io_aligned_bounce_einval_and_legacy_unaligned_byte_identical() {
        let tmp_path = real_fs_temp_path("all_paths");
        let padded_len = 16384usize; // 4 * 4096
        let payload_len = 14000usize; // deliberately < padded_len to verify padding safety
        let n_experts = 4usize;

        // Build deterministic file:
        // [0 .. 4 * 16384): 4 aligned experts (offset % 4096 == 0, trailing pad bytes = 0x00)
        // [65536 + 1920 .. 65536 + 1920 + payload_len): legacy unaligned expert at 1920 mod 4096
        let legacy_off = (n_experts * padded_len + 1920) as u64;
        let total_size = legacy_off as usize + padded_len;
        let mut file_bytes = vec![0u8; total_size];
        for e in 0..n_experts {
            let base = e * padded_len;
            for i in 0..payload_len {
                file_bytes[base + i] =
                    (((e + 1).wrapping_mul(73) ^ i.wrapping_mul(31) ^ (i >> 6)) & 0xFF) as u8;
            }
            // Trailing [payload_len..padded_len) stays 0x00 (matching 4 KiB-aligned packer)
        }
        // Copy expert 2's exact payload to the legacy unaligned offset (1920 mod 4096)
        let ref_exp2 = file_bytes[2 * padded_len..2 * padded_len + payload_len].to_vec();
        file_bytes[legacy_off as usize..legacy_off as usize + payload_len]
            .copy_from_slice(&ref_exp2);

        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.sync_all().unwrap();
        }

        let pool = PrefetchPool::new_direct(8);
        assert!(pool.is_direct());
        assert_eq!(pool.num_workers(), 1);

        // (1) Aligned direct O_DIRECT read (both demand + async prefetch) into 4096-aligned slots
        let df_direct = DirectExpertFile::open(&tmp_path, DirectIoMode::Force)
            .expect("O_DIRECT must open on real filesystem under target/");
        assert!(df_direct.has_direct());
        assert!(!df_direct.is_using_bounce());

        let slot0 = AlignedTestBuf::new(padded_len + 4096, 0xEE); // extra guard page after slot
        let slot1 = AlignedTestBuf::new(padded_len + 4096, 0xEE);
        unsafe {
            pool.read_demand(DirectReadReq {
                file: df_direct.clone(),
                offset: (2 * padded_len) as u64,
                payload_len,
                padded_len,
                dst: slot0.ptr,
                dst_cap: padded_len,
            })
            .expect("aligned direct demand read failed");

            pool.submit(PrefetchJob {
                slot: 1,
                src: PrefetchSrc::DirectRead {
                    file: df_direct.clone(),
                    offset: (3 * padded_len) as u64,
                    payload_len,
                    padded_len,
                },
                dst: slot1.ptr,
                len: padded_len,
            })
            .unwrap();
        }
        assert_eq!(pool.wait_slot(1), PrefetchOutcome::Ready);

        // Verify byte-exact payload AND untouched guard page beyond padded_len
        assert_eq!(&slot0.as_slice()[..payload_len], ref_exp2.as_slice());
        assert!(
            slot0.as_slice()[padded_len..].iter().all(|&b| b == 0xEE),
            "direct read overran dst_cap!"
        );
        let ref_exp3 = &file_bytes[3 * padded_len..3 * padded_len + payload_len];
        assert_eq!(&slot1.as_slice()[..payload_len], ref_exp3);
        assert!(
            slot1.as_slice()[padded_len..].iter().all(|&b| b == 0xEE),
            "prefetch direct read overran dst_cap!"
        );
        let st_dir = df_direct.stats();
        assert_eq!(st_dir.direct_reads, 2);
        assert_eq!(st_dir.bounce_reads, 0);
        assert_eq!(st_dir.buffered_reads, 0);
        assert_eq!(st_dir.bytes_read, (2 * padded_len) as u64);

        // (2) Forced bounce fallback: simulate EINVAL (22) on direct-to-dst pread
        let df_bounce = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
        df_bounce.set_simulate_direct_errno(22); // EINVAL
        let slot_b0 = AlignedTestBuf::new(padded_len + 4096, 0xDD);
        let slot_b1 = AlignedTestBuf::new(padded_len + 4096, 0xDD);
        unsafe {
            pool.read_demand(DirectReadReq {
                file: df_bounce.clone(),
                offset: (2 * padded_len) as u64,
                payload_len,
                padded_len,
                dst: slot_b0.ptr,
                dst_cap: padded_len,
            })
            .expect("bounce fallback demand read failed");
        }
        assert!(
            df_bounce.is_using_bounce(),
            "EINVAL must permanently switch file to bounce buffer"
        );
        // Disable simulated error; file must STAY in bounce mode permanently!
        df_bounce.set_simulate_direct_errno(0);
        unsafe {
            pool.submit(PrefetchJob {
                slot: 2,
                src: PrefetchSrc::DirectRead {
                    file: df_bounce.clone(),
                    offset: (2 * padded_len) as u64,
                    payload_len,
                    padded_len,
                },
                dst: slot_b1.ptr,
                len: padded_len,
            })
            .unwrap();
        }
        assert_eq!(pool.wait_slot(2), PrefetchOutcome::Ready);

        // Bounce copies exact payload_len bytes (leaving [payload_len..) untouched!)
        assert_eq!(&slot_b0.as_slice()[..payload_len], ref_exp2.as_slice());
        assert_eq!(&slot_b1.as_slice()[..payload_len], ref_exp2.as_slice());
        assert!(
            slot_b0.as_slice()[payload_len..].iter().all(|&b| b == 0xDD),
            "bounce memcpy wrote past payload_len"
        );
        let st_b = df_bounce.stats();
        assert_eq!(st_b.direct_reads, 0);
        assert_eq!(st_b.bounce_reads, 2);
        assert_eq!(st_b.buffered_reads, 0);
        assert_eq!(st_b.bytes_read, (2 * padded_len) as u64);

        // (3) Legacy unaligned offset (1920 mod 4096) falls back cleanly to buffered pread
        let slot_u = AlignedTestBuf::new(padded_len, 0xCC);
        unsafe {
            pool.read_demand(DirectReadReq {
                file: df_direct.clone(),
                offset: legacy_off,
                payload_len,
                padded_len: payload_len,
                dst: slot_u.ptr,
                dst_cap: padded_len,
            })
            .expect("unaligned offset buffered fallback failed");
        }
        assert_eq!(&slot_u.as_slice()[..payload_len], ref_exp2.as_slice());
        assert_eq!(df_direct.stats().buffered_reads, 1);

        // (4) DirectIoMode::Off (AEGON_MOE_DIRECT_IO=0) never opens O_DIRECT, stays buffered
        let df_off = DirectExpertFile::open(&tmp_path, DirectIoMode::Off).unwrap();
        assert!(!df_off.has_direct());
        assert!(df_off.is_using_buffered());
        let slot_off = AlignedTestBuf::new(padded_len, 0xBB);
        unsafe {
            pool.read_demand(DirectReadReq {
                file: df_off.clone(),
                offset: (2 * padded_len) as u64,
                payload_len,
                padded_len,
                dst: slot_off.ptr,
                dst_cap: padded_len,
            })
            .expect("DirectIoMode::Off read failed");
        }
        assert_eq!(&slot_off.as_slice()[..payload_len], ref_exp2.as_slice());
        let st_off = df_off.stats();
        assert_eq!(st_off.direct_reads, 0);
        assert_eq!(st_off.bounce_reads, 0);
        assert_eq!(st_off.buffered_reads, 1);
        assert_eq!(st_off.bytes_read, payload_len as u64);

        // Byte-identical across all 4 paths!
        assert_eq!(
            fnv1a_64(&slot0.as_slice()[..payload_len]),
            fnv1a_64(&slot_b0.as_slice()[..payload_len])
        );
        assert_eq!(
            fnv1a_64(&slot0.as_slice()[..payload_len]),
            fnv1a_64(&slot_u.as_slice()[..payload_len])
        );
        assert_eq!(
            fnv1a_64(&slot0.as_slice()[..payload_len]),
            fnv1a_64(&slot_off.as_slice()[..payload_len])
        );

        drop(pool);
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn open_direct_expert_file_for_weights_respects_mode_and_alignment() {
        use crate::format::{AegonWriter, ArchId, DType, TENSOR_FLAG_EXPERT_ALIGN_4K};
        use crate::weights::WeightSource;

        let aligned_path = real_fs_temp_path("aegon_aligned");
        let legacy_path = real_fs_temp_path("aegon_legacy");

        // Tiny valid .aegon files: one with EXPERT_ALIGN_4K, one legacy unaligned
        let cfg_json = b"{}";
        let tok_json = b"{}";
        let exp_data = vec![0x42u8; 2 * 4096];
        {
            let mut w = AegonWriter::create(&aligned_path, ArchId::QwenMoE, cfg_json, tok_json)
                .unwrap();
            w.add_tensor_with_flags(
                "blk.0.exps_q2g64",
                DType::Q2G64,
                &[2, 4096],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &exp_data,
            )
            .unwrap();
            w.finish().unwrap();
        }
        {
            let mut w =
                AegonWriter::create(&legacy_path, ArchId::QwenMoE, cfg_json, tok_json).unwrap();
            // Add a small 128-byte dummy tensor first so experts start unaligned (not % 4096)
            w.add_tensor("blk.0.dummy", DType::F32, &[32], &[0u8; 128])
                .unwrap();
            w.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, 4096], &exp_data)
                .unwrap();
            w.finish().unwrap();
        }

        let ws_aligned = WeightSource::open(&aligned_path).unwrap();
        let ws_legacy = WeightSource::open(&legacy_path).unwrap();

        // Off (AEGON_MOE_DIRECT_IO=0): both return None -> legacy mmap path unchanged
        assert!(
            open_direct_expert_file_for_weights_with_mode(&ws_aligned, DirectIoMode::Off)
                .unwrap()
                .is_none()
        );
        assert!(
            open_direct_expert_file_for_weights_with_mode(&ws_legacy, DirectIoMode::Off)
                .unwrap()
                .is_none()
        );

        // Auto: aligned returns Some(DirectExpertFile with direct), legacy returns None
        let auto_aligned =
            open_direct_expert_file_for_weights_with_mode(&ws_aligned, DirectIoMode::Auto)
                .unwrap()
                .expect("Auto mode should open DirectExpertFile for aligned .aegon");
        assert!(auto_aligned.has_direct());
        assert!(
            open_direct_expert_file_for_weights_with_mode(&ws_legacy, DirectIoMode::Auto)
                .unwrap()
                .is_none()
        );

        // Force (AEGON_MOE_DIRECT_IO=1): aligned succeeds, legacy returns Err
        let force_aligned =
            open_direct_expert_file_for_weights_with_mode(&ws_aligned, DirectIoMode::Force)
                .unwrap()
                .expect("Force mode should open DirectExpertFile for aligned .aegon");
        assert!(force_aligned.has_direct());
        assert!(
            open_direct_expert_file_for_weights_with_mode(&ws_legacy, DirectIoMode::Force).is_err()
        );

        drop(ws_aligned);
        drop(ws_legacy);
        let _ = std::fs::remove_file(&aligned_path);
        let _ = std::fs::remove_file(&legacy_path);
    }

    #[test]
    fn prefetch_ram_tier_hit_skips_flash_and_miss_falls_back_to_direct() {
        use crate::moe_ram_tier::RamTierConfig;

        let tmp_path = real_fs_temp_path("t2_lookup_order");
        let padded_len = 8192usize;
        let payload_len = 7000usize;
        let mut file_bytes = vec![0u8; 2 * padded_len];
        for i in 0..payload_len {
            file_bytes[i] = ((i.wrapping_mul(37) ^ 0x5A) & 0xFF) as u8;
            file_bytes[padded_len + i] = ((i.wrapping_mul(53) ^ 0xA5) & 0xFF) as u8;
        }
        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.flush().unwrap();
        }

        let df = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
        let pool = PrefetchPool::new_direct(4);

        let mut t2_cfg = RamTierConfig::new(2, 8, padded_len, (4 * padded_len) as u64);
        t2_cfg.chunk_bytes = 2 * padded_len;
        t2_cfg.reserve_bytes = 0;
        t2_cfg.register_global = false;
        let t2 = MoeRamTier::new(t2_cfg);

        // Put expert (0, 0) in T2; leave expert (0, 1) only on flash.
        let k0 = ExpertKey::new(0, 0);
        let k1 = ExpertKey::new(0, 1);
        assert!(t2.demote(k0, &file_bytes[..payload_len], 3));

        let dst0 = AlignedTestBuf::new(padded_len, 0xCC);
        let dst1 = AlignedTestBuf::new(padded_len, 0xDD);

        // Slot 0: T2 hit -> zero flash reads, removes k0 from T2!
        unsafe {
            pool.submit(PrefetchJob {
                slot: 0,
                src: PrefetchSrc::RamTierOrDirect {
                    ram_tier: Arc::clone(&t2),
                    key: k0,
                    file: df.clone(),
                    offset: 0,
                    payload_len,
                    padded_len,
                },
                dst: dst0.ptr,
                len: padded_len,
            })
            .unwrap();
        }
        assert_eq!(pool.wait_slot(0), PrefetchOutcome::Ready);
        assert_eq!(&dst0.as_slice()[..payload_len], &file_bytes[..payload_len]);
        assert!(!t2.contains(k0));
        assert_eq!(t2.stats().hits, 1);
        assert_eq!(df.stats().direct_reads, 0, "T2 hit must not touch flash");

        // Slot 1: T2 miss -> falls back to O_DIRECT flash read!
        unsafe {
            pool.submit(PrefetchJob {
                slot: 1,
                src: PrefetchSrc::RamTierOrDirect {
                    ram_tier: Arc::clone(&t2),
                    key: k1,
                    file: df.clone(),
                    offset: padded_len as u64,
                    payload_len,
                    padded_len,
                },
                dst: dst1.ptr,
                len: padded_len,
            })
            .unwrap();
        }
        assert_eq!(pool.wait_slot(1), PrefetchOutcome::Ready);
        assert_eq!(
            &dst1.as_slice()[..payload_len],
            &file_bytes[padded_len..padded_len + payload_len]
        );
        assert_eq!(t2.stats().misses, 1);
        assert_eq!(df.stats().direct_reads, 1);

        drop(pool);
        let _ = std::fs::remove_file(&tmp_path);
    }
}
