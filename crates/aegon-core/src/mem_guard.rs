use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

pub const DEFAULT_MEM_MARGIN_MB: u64 = 1536;
pub const DEFAULT_MEM_MARGIN_BYTES: u64 = DEFAULT_MEM_MARGIN_MB * 1024 * 1024;

const OVERRIDE_NONE: u64 = u64::MAX;
const OVERRIDE_MISSING: u64 = u64::MAX - 1;

static MEM_AVAILABLE_OVERRIDE: AtomicU64 = AtomicU64::new(OVERRIDE_NONE);
static VK_UMA_OVERRIDE: AtomicU8 = AtomicU8::new(0);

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

pub fn parse_margin_bytes(env_val: Option<&str>) -> u64 {
    env_val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u64>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(DEFAULT_MEM_MARGIN_BYTES)
}

pub fn mem_margin_bytes() -> u64 {
    let env_val = std::env::var("AEGON_MEM_MARGIN_MB").ok();
    parse_margin_bytes(env_val.as_deref())
}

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

pub fn explicit_moe_cache_bytes() -> Option<u64> {
    let moe = std::env::var("AEGON_MOE_CACHE_MB").ok();
    let legacy = std::env::var("AEGON_EXPERT_CACHE_MB").ok();
    parse_explicit_moe_cache_bytes(moe.as_deref(), legacy.as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClampedCacheBudget {
    pub budget_bytes: u64,
    pub explicit_clamped: Option<(u64, u64)>,
}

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

pub fn warn_clamped_moe_cache(requested_bytes: u64, clamped_bytes: u64) {
    const MIB: u64 = 1024 * 1024;
    eprintln!(
        "aegon: warning: clamping MoE expert cache from {} MiB to {} MiB to fit available memory",
        requested_bytes / MIB,
        clamped_bytes / MIB,
    );
}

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

#[inline]
pub fn mem_available_override() -> Option<Option<u64>> {
    match MEM_AVAILABLE_OVERRIDE.load(Ordering::Acquire) {
        OVERRIDE_NONE => None,
        OVERRIDE_MISSING => Some(None),
        v => Some(Some(v)),
    }
}

#[inline]
pub fn vk_shares_system_ram_override() -> Option<bool> {
    match VK_UMA_OVERRIDE.load(Ordering::Acquire) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridMode {
    Simultaneous,
    Staged,
}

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
        let avail = (53 * GIB) / 10;
        let margin = DEFAULT_MEM_MARGIN_BYTES;
        let budget = avail - margin;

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
        let margin = DEFAULT_MEM_MARGIN_BYTES;

        assert_eq!(
            choose_hybrid_mode(false, 1200 * MIB, 1200 * MIB, avail, margin, None).unwrap(),
            HybridMode::Simultaneous
        );

        assert_eq!(
            choose_hybrid_mode(false, 2200 * MIB, 2200 * MIB, avail, margin, None).unwrap(),
            HybridMode::Staged
        );

        assert!(choose_hybrid_mode(false, 4096 * MIB, 2000 * MIB, avail, margin, None).is_err());

        assert_eq!(
            choose_hybrid_mode(true, 100 * MIB, 100 * MIB, avail, margin, None).unwrap(),
            HybridMode::Staged
        );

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
        let margin = DEFAULT_MEM_MARGIN_BYTES;
        let static_b = 700 * MIB;
        let floor_b = 64 * MIB;
        let desired_va = 1639 * MIB;

        let r = clamp_moe_cache_budget(desired_va, None, static_b, floor_b, Some(4500 * MIB), margin);
        assert_eq!(r.budget_bytes, desired_va);
        assert_eq!(r.explicit_clamped, None);

        let r = clamp_moe_cache_budget(desired_va, None, static_b, floor_b, Some(3200 * MIB), margin);
        assert_eq!(r.budget_bytes, 964 * MIB);
        assert_eq!(r.explicit_clamped, None);
        assert!(check_pinned_memory_decision(static_b + r.budget_bytes, Some(3200 * MIB), margin, None).is_ok());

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

        let r = clamp_moe_cache_budget(desired_va, None, static_b, floor_b, Some(2250 * MIB), margin);
        assert_eq!(r.budget_bytes, floor_b);
        assert_eq!(r.explicit_clamped, None);
        assert!(check_pinned_memory_decision(static_b + r.budget_bytes, Some(2250 * MIB), margin, None).is_err());

        let r = clamp_moe_cache_budget(desired_va, Some(2048 * MIB), static_b, floor_b, None, margin);
        assert_eq!(r.budget_bytes, desired_va);
        assert_eq!(r.explicit_clamped, None);

        assert_eq!(parse_explicit_moe_cache_bytes(Some("2048"), Some("1024")), Some(2048 * MIB));
        assert_eq!(parse_explicit_moe_cache_bytes(None, Some("1024")), Some(1024 * MIB));
        assert_eq!(parse_explicit_moe_cache_bytes(Some(""), Some(" 512 ")), Some(512 * MIB));
        assert_eq!(parse_explicit_moe_cache_bytes(None, None), None);
    }
}
