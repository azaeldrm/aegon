//! Pinned-memory pre-flight guard for Vulkan (UMA / Android) and Hexagon (rpcmem) model loads.
//!
//! Android's KGSL GPU allocations and Hexagon FastRPC `rpcmem` (dma-buf) allocations are
//! unreclaimable pinned system RAM. Attempting to pin more than `MemAvailable - margin` can
//! trigger an Android kernel panic rather than a clean allocation error.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Default safety margin kept free below `/proc/meminfo` `MemAvailable` (1.5 GiB).
pub const DEFAULT_MEM_MARGIN_MB: u64 = 1536;
pub const DEFAULT_MEM_MARGIN_BYTES: u64 = DEFAULT_MEM_MARGIN_MB * 1024 * 1024;

const OVERRIDE_NONE: u64 = u64::MAX;
const OVERRIDE_MISSING: u64 = u64::MAX - 1;

static MEM_AVAILABLE_OVERRIDE: AtomicU64 = AtomicU64::new(OVERRIDE_NONE);
// 0 = none, 1 = false (discrete), 2 = true (UMA / shared system RAM)
static VK_UMA_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Parse `MemAvailable` in bytes from `/proc/meminfo` text.
///
/// Falls back to `MemFree + Buffers + Cached` when `MemAvailable` is absent (older kernels)
/// and `MemFree` is present. Returns `None` if neither can be parsed.
pub fn parse_mem_available_bytes(contents: &str) -> Option<u64> {
    let mut mem_avail_kb: Option<u64> = None;
    let mut mem_free_kb: Option<u64> = None;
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
            "MemAvailable:" => mem_avail_kb = Some(val),
            "MemFree:" => mem_free_kb = Some(val),
            "Buffers:" => buffers_kb = val,
            "Cached:" => cached_kb = val,
            _ => {}
        }
    }

    if let Some(avail_kb) = mem_avail_kb {
        return Some(avail_kb.saturating_mul(1024));
    }
    mem_free_kb.map(|free_kb| {
        free_kb
            .saturating_add(buffers_kb)
            .saturating_add(cached_kb)
            .saturating_mul(1024)
    })
}

/// Parse `AEGON_MEM_MARGIN_MB` value into margin bytes.
///
/// `Some("0")` yields `0` (keeps the check active with no safety margin).
/// Missing, empty, or unparseable values fall back to [`DEFAULT_MEM_MARGIN_BYTES`] (1536 MiB).
pub fn parse_margin_bytes(env_val: Option<&str>) -> u64 {
    env_val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u64>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(DEFAULT_MEM_MARGIN_BYTES)
}

/// Read the active pinned-memory margin from `AEGON_MEM_MARGIN_MB` (default 1536 MiB).
pub fn mem_margin_bytes() -> u64 {
    let env_val = std::env::var("AEGON_MEM_MARGIN_MB").ok();
    parse_margin_bytes(env_val.as_deref())
}

/// Parse an explicit MoE expert-cache override (`AEGON_MOE_CACHE_MB` preferred, then
/// `AEGON_EXPERT_CACHE_MB`) into bytes.
pub fn parse_explicit_moe_cache_bytes(
    moe_env: Option<&str>,
    legacy_env: Option<&str>,
) -> Option<u64> {
    let parse = |v: Option<&str>| {
        v.map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|s| s.parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024))
    };
    parse(moe_env).or_else(|| parse(legacy_env))
}

/// Read an explicit MoE expert-cache override from `AEGON_MOE_CACHE_MB` / `AEGON_EXPERT_CACHE_MB`.
pub fn explicit_moe_cache_bytes() -> Option<u64> {
    let moe = std::env::var("AEGON_MOE_CACHE_MB").ok();
    let legacy = std::env::var("AEGON_EXPERT_CACHE_MB").ok();
    parse_explicit_moe_cache_bytes(moe.as_deref(), legacy.as_deref())
}

/// Result of clamping a MoE expert-cache byte budget against system RAM headroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClampedCacheBudget {
    /// Final cache byte budget to plan or allocate.
    pub budget_bytes: u64,
    /// `Some((requested_bytes, clamped_bytes))` when an explicit `AEGON_MOE_CACHE_MB` /
    /// `AEGON_EXPERT_CACHE_MB` exceeded available RAM headroom and was clamped down to fit.
    pub explicit_clamped: Option<(u64, u64)>,
}

/// Clamp a MoE expert-cache byte budget against `MemAvailable - margin - unallocated_static_bytes`.
///
/// - When `mem_available_bytes` is `None`, returns `desired_bytes` untouched.
/// - When `desired_bytes <= headroom`, returns `desired_bytes` untouched (no change when RAM is plentiful).
/// - When `desired_bytes > headroom` and `headroom >= floor_bytes`, clamps down to `headroom`
///   (and reports `explicit_clamped` if an explicit env cap was reduced).
/// - When `headroom < floor_bytes`, returns `floor_bytes.min(desired_bytes)` so the caller's
///   pinned-memory pre-flight guard refuses cleanly because not even the minimum working cache fits.
pub fn clamp_moe_cache_budget(
    desired_bytes: u64,
    explicit_bytes: Option<u64>,
    unallocated_static_bytes: u64,
    floor_bytes: u64,
    mem_available_bytes: Option<u64>,
    margin_bytes: u64,
) -> ClampedCacheBudget {
    let Some(avail) = mem_available_bytes else {
        return ClampedCacheBudget {
            budget_bytes: desired_bytes,
            explicit_clamped: None,
        };
    };
    let headroom = avail
        .saturating_sub(margin_bytes)
        .saturating_sub(unallocated_static_bytes);
    if desired_bytes <= headroom {
        return ClampedCacheBudget {
            budget_bytes: desired_bytes,
            explicit_clamped: None,
        };
    }
    if headroom >= floor_bytes {
        let explicit_clamped = explicit_bytes
            .filter(|&req| req > headroom)
            .map(|req| (req, headroom));
        ClampedCacheBudget {
            budget_bytes: headroom,
            explicit_clamped,
        }
    } else {
        ClampedCacheBudget {
            budget_bytes: floor_bytes.min(desired_bytes),
            explicit_clamped: None,
        }
    }
}

/// Emit a single stderr warning when an explicit `AEGON_MOE_CACHE_MB` / `AEGON_EXPERT_CACHE_MB`
/// was clamped to fit available memory.
pub fn warn_clamped_moe_cache(requested_bytes: u64, clamped_bytes: u64) {
    const MIB: u64 = 1024 * 1024;
    eprintln!(
        "aegon: warning: clamping MoE expert cache from {} MiB to {} MiB to fit available memory",
        requested_bytes / MIB,
        clamped_bytes / MIB,
    );
}

/// Read current `MemAvailable` in bytes, honoring any active test override before reading
/// `/proc/meminfo`.
pub fn read_mem_available_bytes() -> Option<u64> {
    match MEM_AVAILABLE_OVERRIDE.load(Ordering::Acquire) {
        OVERRIDE_NONE => {
            let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
            parse_mem_available_bytes(&contents)
        }
        OVERRIDE_MISSING => None,
        v => Some(v),
    }
}

/// Returns the active test override for `MemAvailable` (`Some(Some(bytes))` or `Some(None)`),
/// or `None` when no [`ScopedMemAvailableOverride`] is active.
#[inline]
pub fn mem_available_override() -> Option<Option<u64>> {
    match MEM_AVAILABLE_OVERRIDE.load(Ordering::Acquire) {
        OVERRIDE_NONE => None,
        OVERRIDE_MISSING => Some(None),
        v => Some(Some(v)),
    }
}

/// Returns the active test override for whether the Vulkan device shares system RAM, if any.
#[inline]
pub fn vk_shares_system_ram_override() -> Option<bool> {
    match VK_UMA_OVERRIDE.load(Ordering::Acquire) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// RAII guard that overrides `read_mem_available_bytes()` for tests without touching `/proc`.
///
/// Pass `Some(bytes)` to inject a fake `MemAvailable`, or `None` to simulate an unreadable
/// `/proc/meminfo`. Restores the previous state on drop.
pub struct ScopedMemAvailableOverride {
    prev: u64,
}

impl ScopedMemAvailableOverride {
    pub fn new(bytes: Option<u64>) -> Self {
        let encoded = match bytes {
            Some(v) => v.min(OVERRIDE_MISSING - 1),
            None => OVERRIDE_MISSING,
        };
        let prev = MEM_AVAILABLE_OVERRIDE.swap(encoded, Ordering::AcqRel);
        Self { prev }
    }
}

impl Drop for ScopedMemAvailableOverride {
    fn drop(&mut self) {
        MEM_AVAILABLE_OVERRIDE.store(self.prev, Ordering::Release);
    }
}

/// RAII guard that overrides `vk_device_shares_system_ram()` for tests (e.g. simulating an
/// Android/UMA GPU on a desktop machine with a discrete GPU). Restores previous state on drop.
pub struct ScopedVkUmaOverride {
    prev: u8,
}

impl ScopedVkUmaOverride {
    pub fn new(shares_system_ram: bool) -> Self {
        let encoded = if shares_system_ram { 2 } else { 1 };
        let prev = VK_UMA_OVERRIDE.swap(encoded, Ordering::AcqRel);
        Self { prev }
    }
}

impl Drop for ScopedVkUmaOverride {
    fn drop(&mut self) {
        VK_UMA_OVERRIDE.store(self.prev, Ordering::Release);
    }
}

fn fmt_gb(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let gib = bytes as f64 / GIB;
    if bytes > 0 && gib < 0.05 {
        format!("{gib:.2} GB")
    } else {
        format!("{gib:.1} GB")
    }
}

/// Pure pre-flight decision for pinned-memory allocations.
///
/// - `planned_bytes == 0` (e.g. discrete GPU VRAM) is always allowed.
/// - `mem_available_bytes == None` (missing `/proc/meminfo`) is allowed.
/// - Fails cleanly when `planned_bytes > mem_available_bytes.saturating_sub(margin_bytes)`.
pub fn check_pinned_memory_decision(
    planned_bytes: u64,
    mem_available_bytes: Option<u64>,
    margin_bytes: u64,
    hint: Option<&str>,
) -> Result<(), String> {
    if planned_bytes == 0 {
        return Ok(());
    }
    let Some(avail) = mem_available_bytes else {
        return Ok(());
    };
    let budget = avail.saturating_sub(margin_bytes);
    if planned_bytes <= budget {
        return Ok(());
    }
    let mut msg = format!(
        "model needs {} of pinned memory, {} available (MemAvailable {} - {} margin)",
        fmt_gb(planned_bytes),
        fmt_gb(budget),
        fmt_gb(avail),
        fmt_gb(margin_bytes),
    );
    if let Some(h) = hint {
        if !h.is_empty() {
            msg.push_str("; ");
            msg.push_str(h);
        }
    }
    Err(msg)
}

/// Run the pinned-memory pre-flight guard against the live system (or active test override).
///
/// If `/proc/meminfo` is missing or unreadable, logs a warning to `stderr` and allows the load.
pub fn check_pinned_memory(planned_bytes: u64, hint: Option<&str>) -> Result<(), String> {
    if planned_bytes == 0 {
        return Ok(());
    }
    let avail = read_mem_available_bytes();
    if avail.is_none() {
        eprintln!(
            "aegon: warning: could not read MemAvailable from /proc/meminfo; skipping pinned-memory guard"
        );
        return Ok(());
    }
    check_pinned_memory_decision(planned_bytes, avail, mem_margin_bytes(), hint)
}

/// Lifecycle strategy for `--backend hybrid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridMode {
    /// Hold Vulkan and Hexagon models resident simultaneously (`HybridModelSlot`).
    Simultaneous,
    /// Load Vulkan for prefill, export state, drop Vulkan completely, then load Hexagon
    /// (`StagedHybridModel`) so both are never pinned at the same time.
    Staged,
}

/// Pure decision selecting simultaneous vs staged hybrid lifecycle under the pinned-memory guard.
///
/// - When `force_staged` is `true` (e.g. MoE models such as GqaDense-MoE or Qwen4-MoE),
///   never allows simultaneous Vulkan + Hexagon pinning; checks `max(vk_pinned, hex_pinned)`.
/// - Otherwise checks `vk_pinned + hex_pinned`: if that fits, returns [`HybridMode::Simultaneous`]
///   (preserving existing dense hybrid behavior and speed); if only `max(vk_pinned, hex_pinned)`
///   fits, returns [`HybridMode::Staged`]; if neither fits, returns the pinned-memory error.
pub fn choose_hybrid_mode(
    force_staged: bool,
    vk_pinned: u64,
    hex_pinned: u64,
    mem_available_bytes: Option<u64>,
    margin_bytes: u64,
    hint: Option<&str>,
) -> Result<HybridMode, String> {
    if !force_staged {
        let sum = vk_pinned.saturating_add(hex_pinned);
        if check_pinned_memory_decision(sum, mem_available_bytes, margin_bytes, hint).is_ok() {
            return Ok(HybridMode::Simultaneous);
        }
    }
    let peak = vk_pinned.max(hex_pinned);
    check_pinned_memory_decision(peak, mem_available_bytes, margin_bytes, hint)?;
    Ok(HybridMode::Staged)
}

/// Live wrapper around [`choose_hybrid_mode`] using `/proc/meminfo` (or test override) and
/// `AEGON_MEM_MARGIN_MB`.
pub fn choose_hybrid_mode_live(
    force_staged: bool,
    vk_pinned: u64,
    hex_pinned: u64,
    hint: Option<&str>,
) -> Result<HybridMode, String> {
    let avail = read_mem_available_bytes();
    if avail.is_none() && (vk_pinned > 0 || hex_pinned > 0) {
        eprintln!(
            "aegon: warning: could not read MemAvailable from /proc/meminfo; skipping pinned-memory guard"
        );
    }
    choose_hybrid_mode(
        force_staged,
        vk_pinned,
        hex_pinned,
        avail,
        mem_margin_bytes(),
        hint,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn parse_meminfo_reads_mem_available() {
        let sample = "\
MemTotal:       11953766 kB
MemFree:         1024000 kB
MemAvailable:    3992576 kB
Buffers:          100000 kB
Cached:          2000000 kB
";
        assert_eq!(parse_mem_available_bytes(sample), Some(3_992_576 * 1024));
    }

    #[test]
    fn parse_meminfo_falls_back_when_mem_available_absent() {
        let sample = "\
MemTotal:       8000000 kB
MemFree:        1000000 kB
Buffers:         200000 kB
Cached:         1800000 kB
";
        assert_eq!(parse_mem_available_bytes(sample), Some(3_000_000 * 1024));
    }

    #[test]
    fn parse_meminfo_handles_empty_and_malformed() {
        assert_eq!(parse_mem_available_bytes(""), None);
        assert_eq!(parse_mem_available_bytes("MemAvailable: not_a_number kB\n"), None);
        assert_eq!(parse_mem_available_bytes("MemTotal: 12345 kB\n"), None);
    }

    #[test]
    fn parse_margin_defaults_zero_and_custom() {
        assert_eq!(parse_margin_bytes(None), 1536 * MIB);
        assert_eq!(parse_margin_bytes(Some("")), 1536 * MIB);
        assert_eq!(parse_margin_bytes(Some("bogus")), 1536 * MIB);
        assert_eq!(parse_margin_bytes(Some("0")), 0);
        assert_eq!(parse_margin_bytes(Some(" 512 ")), 512 * MIB);
    }

    #[test]
    fn decision_allows_fits_and_boundary_and_rejects_over() {
        let avail = (53 * GIB) / 10; // 5.3 GiB
        let margin = DEFAULT_MEM_MARGIN_BYTES; // 1.5 GiB
        let budget = avail - margin; // 3.8 GiB

        assert!(check_pinned_memory_decision(budget, Some(avail), margin, None).is_ok());
        assert!(check_pinned_memory_decision(0, Some(0), margin, None).is_ok());

        let err = check_pinned_memory_decision(
            (71 * GIB) / 10,
            Some(avail),
            margin,
            Some("try --backend hexagon"),
        )
        .unwrap_err();
        assert_eq!(
            err,
            "model needs 7.1 GB of pinned memory, 3.8 GB available (MemAvailable 5.3 GB - 1.5 GB margin); try --backend hexagon"
        );
    }

    #[test]
    fn decision_handles_margin_underflow_and_zero_margin() {
        // MemAvailable (1.0 GiB) < margin (1.5 GiB) -> budget saturates to 0, rejects any planned > 0.
        let err = check_pinned_memory_decision(
            512 * MIB,
            Some(GIB),
            DEFAULT_MEM_MARGIN_BYTES,
            Some("try --backend cpu"),
        )
        .unwrap_err();
        assert!(err.contains("0.0 GB available"), "got: {err}");
        assert!(err.contains("MemAvailable 1.0 GB - 1.5 GB margin"), "got: {err}");
        assert!(err.contains("try --backend cpu"), "got: {err}");

        // Margin = 0 still enforces planned <= MemAvailable.
        assert!(check_pinned_memory_decision(GIB, Some(GIB), 0, None).is_ok());
        assert!(check_pinned_memory_decision(GIB + 1, Some(GIB), 0, None).is_err());
    }

    #[test]
    fn decision_allows_when_meminfo_missing() {
        assert!(check_pinned_memory_decision(100 * GIB, None, DEFAULT_MEM_MARGIN_BYTES, None).is_ok());
        let _g = ScopedMemAvailableOverride::new(None);
        assert!(check_pinned_memory(100 * GIB, Some("try --backend cpu")).is_ok());
    }

    #[test]
    fn hybrid_mode_choice_dense_and_moe() {
        let avail = Some(5 * GIB);
        let margin = DEFAULT_MEM_MARGIN_BYTES; // budget = 3.5 GiB

        // Small dense model: 1.2 + 1.2 = 2.4 <= 3.5 -> Simultaneous (unchanged).
        assert_eq!(
            choose_hybrid_mode(false, 1200 * MIB, 1200 * MIB, avail, margin, None).unwrap(),
            HybridMode::Simultaneous
        );

        // Medium dense model: 2.2 + 2.2 = 4.4 > 3.5, peak 2.2 <= 3.5 -> Staged (no double pin).
        assert_eq!(
            choose_hybrid_mode(false, 2200 * MIB, 2200 * MIB, avail, margin, None).unwrap(),
            HybridMode::Staged
        );

        // Large dense model: peak 4.0 > 3.5 -> Err.
        assert!(choose_hybrid_mode(false, 4096 * MIB, 2000 * MIB, avail, margin, None).is_err());

        // GqaDense-MoE (force_staged = true): NEVER simultaneous even when sum fits!
        assert_eq!(
            choose_hybrid_mode(true, 100 * MIB, 100 * MIB, avail, margin, None).unwrap(),
            HybridMode::Staged
        );

        // MiniCPM5-15B on S24 Ultra: MemAvailable 3899 MiB, margin 1536 MiB -> budget 2363 MiB.
        // Vulkan 7.0 GiB, Hexagon 2.28 GiB -> peak 7.0 GiB > 2.31 GiB -> Err pointing to hexagon.
        let s24_avail = Some(3899 * MIB);
        let err = choose_hybrid_mode(
            true,
            7168 * MIB,
            2339 * MIB,
            s24_avail,
            margin,
            Some("try --backend hexagon"),
        )
        .unwrap_err();
        assert!(err.contains("try --backend hexagon"), "got: {err}");
        assert!(err.contains("7.0 GB of pinned memory"), "got: {err}");
    }

    #[test]
    fn clamp_moe_cache_budget_handles_plentiful_tight_explicit_and_floor() {
        let margin = DEFAULT_MEM_MARGIN_BYTES; // 1536 MiB
        let static_b = 700 * MIB;
        let floor_b = 64 * MIB;
        let desired_va = 1639 * MIB; // static + desired = 2339 MiB

        // 1. Plentiful RAM (4500 MiB -> headroom = 4500 - 1536 - 700 = 2264 MiB >= 1639 MiB): untouched.
        let r = clamp_moe_cache_budget(desired_va, None, static_b, floor_b, Some(4500 * MIB), margin);
        assert_eq!(r.budget_bytes, desired_va);
        assert_eq!(r.explicit_clamped, None);

        // 2. Busier phone (3200 MiB -> headroom = 3200 - 1536 - 700 = 964 MiB >= 64 MiB floor): clamped to 964 MiB.
        let r = clamp_moe_cache_budget(desired_va, None, static_b, floor_b, Some(3200 * MIB), margin);
        assert_eq!(r.budget_bytes, 964 * MIB);
        assert_eq!(r.explicit_clamped, None);
        assert!(check_pinned_memory_decision(static_b + r.budget_bytes, Some(3200 * MIB), margin, None).is_ok());

        // 3. Explicit AEGON_MOE_CACHE_MB=2048 on tight phone (3200 MiB -> headroom = 964 MiB):
        //    clamps with explicit_clamped = Some((2048 MiB, 964 MiB)) instead of refusing.
        let r = clamp_moe_cache_budget(
            2048 * MIB,
            Some(2048 * MIB),
            static_b,
            floor_b,
            Some(3200 * MIB),
            margin,
        );
        assert_eq!(r.budget_bytes, 964 * MIB);
        assert_eq!(r.explicit_clamped, Some((2048 * MIB, 964 * MIB)));
        assert!(check_pinned_memory_decision(static_b + r.budget_bytes, Some(3200 * MIB), margin, None).is_ok());

        // 4. Too little RAM (2250 MiB -> headroom = 2250 - 1536 - 700 = 14 MiB < 64 MiB floor):
        //    returns floor (64 MiB) so pre-flight guard refuses cleanly.
        let r = clamp_moe_cache_budget(desired_va, None, static_b, floor_b, Some(2250 * MIB), margin);
        assert_eq!(r.budget_bytes, floor_b);
        assert_eq!(r.explicit_clamped, None);
        assert!(check_pinned_memory_decision(static_b + r.budget_bytes, Some(2250 * MIB), margin, None).is_err());

        // 5. Missing /proc/meminfo -> untouched.
        let r = clamp_moe_cache_budget(desired_va, Some(2048 * MIB), static_b, floor_b, None, margin);
        assert_eq!(r.budget_bytes, desired_va);
        assert_eq!(r.explicit_clamped, None);

        // 6. Env parser precedence.
        assert_eq!(parse_explicit_moe_cache_bytes(Some("2048"), Some("1024")), Some(2048 * MIB));
        assert_eq!(parse_explicit_moe_cache_bytes(None, Some("1024")), Some(1024 * MIB));
        assert_eq!(parse_explicit_moe_cache_bytes(Some(""), Some(" 512 ")), Some(512 * MIB));
        assert_eq!(parse_explicit_moe_cache_bytes(None, None), None);
    }
}
