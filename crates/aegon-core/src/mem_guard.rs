use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

pub const DEFAULT_MEM_MARGIN_MB: u64 = 1536;
pub const DEFAULT_MEM_MARGIN_BYTES: u64 = DEFAULT_MEM_MARGIN_MB * 1024 * 1024;
pub const MIN_DEFAULT_MEM_MARGIN_MB: u64 = 768;

const OVERRIDE_NONE: u64 = u64::MAX;
const OVERRIDE_MISSING: u64 = u64::MAX - 1;

static MEM_AVAILABLE_OVERRIDE: AtomicU64 = AtomicU64::new(OVERRIDE_NONE);
static MEM_TOTAL_OVERRIDE: AtomicU64 = AtomicU64::new(OVERRIDE_NONE);
static VK_UMA_OVERRIDE: AtomicU8 = AtomicU8::new(0);

fn parse_meminfo_fields(contents: &str) -> (Option<u64>, Option<u64>) {
    let mut mem_total_kb: Option<u64> = None;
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
            "MemTotal:" => mem_total_kb = Some(val),
            "MemAvailable:" => mem_avail_kb = Some(val),
            "MemFree:" => mem_free_kb = Some(val),
            "Buffers:" => buffers_kb = val,
            "Cached:" => cached_kb = val,
            _ => {}
        }
    }

    let total = mem_total_kb.map(|kb| kb.saturating_mul(1024));
    let avail = mem_avail_kb
        .map(|kb| kb.saturating_mul(1024))
        .or_else(|| {
            mem_free_kb.map(|free_kb| {
                free_kb
                    .saturating_add(buffers_kb)
                    .saturating_add(cached_kb)
                    .saturating_mul(1024)
            })
        });
    (total, avail)
}

pub fn parse_mem_available_bytes(contents: &str) -> Option<u64> {
    parse_meminfo_fields(contents).1
}

pub fn parse_proc_meminfo(contents: &str) -> Option<(u64, u64)> {
    let (total, avail) = parse_meminfo_fields(contents);
    Some((total?, avail?))
}

pub fn read_system_memory() -> Option<(u64, u64)> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo(&contents)
}

pub const fn default_mem_margin_bytes_for_total(mem_total_bytes: Option<u64>) -> u64 {
    let Some(total) = mem_total_bytes else {
        return DEFAULT_MEM_MARGIN_BYTES;
    };
    let scaled_mib = (total / (1024 * 1024)).saturating_mul(14) / 100;
    let clamped_mib = if scaled_mib < MIN_DEFAULT_MEM_MARGIN_MB {
        MIN_DEFAULT_MEM_MARGIN_MB
    } else if scaled_mib > DEFAULT_MEM_MARGIN_MB {
        DEFAULT_MEM_MARGIN_MB
    } else {
        scaled_mib
    };
    clamped_mib * (1024 * 1024)
}

pub fn parse_margin_bytes_for_total(env_val: Option<&str>, mem_total_bytes: Option<u64>) -> u64 {
    env_val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u64>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or_else(|| default_mem_margin_bytes_for_total(mem_total_bytes))
}

pub fn parse_margin_bytes(env_val: Option<&str>) -> u64 {
    parse_margin_bytes_for_total(env_val, None)
}

pub fn mem_margin_bytes() -> u64 {
    let env_val = std::env::var("AEGON_MEM_MARGIN_MB").ok();
    parse_margin_bytes_for_total(env_val.as_deref(), read_mem_total_bytes())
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

#[inline]
pub fn parse_ple_random_enabled(env_val: Option<&str>) -> bool {
    env_val
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[inline]
pub fn ple_random_enabled() -> bool {
    let raw = std::env::var("AEGON_PLE_RANDOM").ok();
    parse_ple_random_enabled(raw.as_deref())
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

pub fn read_mem_total_bytes() -> Option<u64> {
    match MEM_TOTAL_OVERRIDE.load(Ordering::Acquire) {
        OVERRIDE_NONE => {
            let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
            parse_meminfo_fields(&contents).0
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
pub fn mem_total_override() -> Option<Option<u64>> {
    match MEM_TOTAL_OVERRIDE.load(Ordering::Acquire) {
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

pub struct ScopedMemTotalOverride {
    prev: u64,
}

impl ScopedMemTotalOverride {
    pub fn new(bytes: Option<u64>) -> Self {
        let encoded = match bytes {
            Some(v) => v.min(OVERRIDE_MISSING - 1),
            None => OVERRIDE_MISSING,
        };
        let prev = MEM_TOTAL_OVERRIDE.swap(encoded, Ordering::AcqRel);
        Self { prev }
    }
}

impl Drop for ScopedMemTotalOverride {
    fn drop(&mut self) {
        MEM_TOTAL_OVERRIDE.store(self.prev, Ordering::Release);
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
    if let Some(h) = hint
        && !h.is_empty()
    {
        msg.push_str("; ");
        msg.push_str(h);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    static MEM_OVERRIDE_TEST_MU: Mutex<()> = Mutex::new(());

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
    fn parse_proc_meminfo_returns_total_and_available_or_none() {
        let sample = "\
MemTotal:       11953766 kB
MemFree:         1024000 kB
MemAvailable:    3992576 kB
Buffers:          100000 kB
Cached:          2000000 kB
";
        assert_eq!(
            parse_proc_meminfo(sample),
            Some((11_953_766 * 1024, 3_992_576 * 1024))
        );

        let no_avail = "\
MemTotal:       5493860 kB
MemFree:        1000000 kB
Buffers:         200000 kB
Cached:         1800000 kB
";
        assert_eq!(
            parse_proc_meminfo(no_avail),
            Some((5_493_860 * 1024, 3_000_000 * 1024))
        );

        assert_eq!(parse_proc_meminfo("MemAvailable: 1024 kB\n"), None);
        assert_eq!(parse_proc_meminfo("MemTotal: 5493860 kB\n"), None);
        assert_eq!(parse_proc_meminfo(""), None);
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
    fn default_mem_margin_scales_by_mem_total() {
        assert_eq!(default_mem_margin_bytes_for_total(None), 1536 * MIB);
        assert_eq!(
            default_mem_margin_bytes_for_total(Some(3686 * MIB)),
            768 * MIB
        );
        assert_eq!(
            default_mem_margin_bytes_for_total(Some(5_493_860 * 1024)),
            768 * MIB
        );
        assert_eq!(
            default_mem_margin_bytes_for_total(Some(7577 * MIB)),
            1060 * MIB
        );
        assert_eq!(
            default_mem_margin_bytes_for_total(Some(11_468 * MIB)),
            1536 * MIB
        );
        assert_eq!(
            default_mem_margin_bytes_for_total(Some(15 * GIB)),
            1536 * MIB
        );
    }

    #[test]
    fn parse_margin_bytes_for_total_prefers_env_override() {
        let s21_fe = Some(5_493_860 * 1024);
        assert_eq!(parse_margin_bytes_for_total(None, s21_fe), 768 * MIB);
        assert_eq!(parse_margin_bytes_for_total(Some(""), s21_fe), 768 * MIB);
        assert_eq!(
            parse_margin_bytes_for_total(Some("bogus"), s21_fe),
            768 * MIB
        );
        assert_eq!(parse_margin_bytes_for_total(Some("0"), s21_fe), 0);
        assert_eq!(
            parse_margin_bytes_for_total(Some("512"), s21_fe),
            512 * MIB
        );
        assert_eq!(
            parse_margin_bytes_for_total(Some("2048"), s21_fe),
            2048 * MIB
        );
    }

    #[test]
    fn check_pinned_memory_scales_for_6gb_phone_overrides() {
        let _mu = MEM_OVERRIDE_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
        let _tot = ScopedMemTotalOverride::new(Some(5_493_860 * 1024));
        let _avail = ScopedMemAvailableOverride::new(Some(2 * GIB));
        assert_eq!(read_mem_total_bytes(), Some(5_493_860 * 1024));
        assert_eq!(mem_margin_bytes(), 768 * MIB);
        assert!(check_pinned_memory(GIB, Some("try --backend cpu")).is_ok());
        assert!(check_pinned_memory(2 * GIB, Some("try --backend cpu")).is_err());
    }

    #[test]
    fn check_pinned_memory_s21_fe_cold_idle_budget() {
        let _mu = MEM_OVERRIDE_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
        let _tot = ScopedMemTotalOverride::new(Some(5_493_860 * 1024));
        let _avail = ScopedMemAvailableOverride::new(Some((21 * GIB) / 10));
        assert_eq!(mem_margin_bytes(), 768 * MIB);
        assert!(check_pinned_memory((131 * GIB) / 100, Some("try --backend cpu")).is_ok());
        assert!(check_pinned_memory((160 * GIB) / 100, Some("try --backend cpu")).is_err());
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
        let _mu = MEM_OVERRIDE_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
        assert!(check_pinned_memory_decision(100 * GIB, None, DEFAULT_MEM_MARGIN_BYTES, None).is_ok());
        let _g = ScopedMemAvailableOverride::new(None);
        assert!(check_pinned_memory(100 * GIB, Some("try --backend cpu")).is_ok());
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

    #[test]
    fn parse_ple_random_enabled_defaults_true_and_honors_zero_and_false() {
        assert!(parse_ple_random_enabled(None));
        assert!(parse_ple_random_enabled(Some("1")));
        assert!(parse_ple_random_enabled(Some("true")));
        assert!(!parse_ple_random_enabled(Some("0")));
        assert!(!parse_ple_random_enabled(Some("false")));
        assert!(!parse_ple_random_enabled(Some("FALSE")));
    }
}
