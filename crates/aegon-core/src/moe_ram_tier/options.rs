use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MincoreProbeStatus {
    Ok,
    Unsupported,
    Skipped,
}

impl MincoreProbeStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Unsupported => "unsupported",
            Self::Skipped => "skipped",
        }
    }
}

thread_local! {
    static MINCORE_PROBE_OVERRIDE: Cell<u8> = const { Cell::new(0) };
}

#[inline]
pub fn mincore_probe_override() -> Option<bool> {
    match MINCORE_PROBE_OVERRIDE.with(Cell::get) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

pub struct ScopedMincoreProbeOverride {
    prev: u8,
}

impl ScopedMincoreProbeOverride {
    pub fn new(supported: bool) -> Self {
        let encoded = if supported { 2 } else { 1 };
        let prev = MINCORE_PROBE_OVERRIDE.with(|c| c.replace(encoded));
        Self { prev }
    }
}

impl Drop for ScopedMincoreProbeOverride {
    fn drop(&mut self) {
        MINCORE_PROBE_OVERRIDE.with(|c| c.set(self.prev));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamTierBackend {
    Auto,
    Anon,
    PageCache,
}

pub fn parse_ram_tier_backend(raw: Option<&str>) -> RamTierBackend {
    let Some(v) = raw else {
        return RamTierBackend::Auto;
    };
    let t = v.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("auto") {
        return RamTierBackend::Auto;
    }
    if t.eq_ignore_ascii_case("pagecache")
        || t.eq_ignore_ascii_case("page_cache")
        || t.eq_ignore_ascii_case("file")
        || t.eq_ignore_ascii_case("pc")
    {
        return RamTierBackend::PageCache;
    }
    if t.eq_ignore_ascii_case("anon")
        || t.eq_ignore_ascii_case("anonymous")
        || t.eq_ignore_ascii_case("legacy")
    {
        return RamTierBackend::Anon;
    }
    eprintln!(
        "[aegon-t2] unrecognized AEGON_MOE_RAM_TIER_BACKEND='{t}' (expected auto|pagecache|anon); defaulting to auto"
    );
    RamTierBackend::Auto
}

thread_local! {
    static RAM_TIER_BACKEND_OVERRIDE: Cell<Option<RamTierBackend>> = const { Cell::new(None) };
}

pub struct ScopedRamTierBackendOverride {
    prev: Option<RamTierBackend>,
}

impl ScopedRamTierBackendOverride {
    pub fn new(backend: RamTierBackend) -> Self {
        let prev = RAM_TIER_BACKEND_OVERRIDE.with(|c| c.replace(Some(backend)));
        Self { prev }
    }
}

impl Drop for ScopedRamTierBackendOverride {
    fn drop(&mut self) {
        RAM_TIER_BACKEND_OVERRIDE.with(|c| c.set(self.prev));
    }
}

pub fn ram_tier_backend_from_env() -> RamTierBackend {
    if let Some(b) = RAM_TIER_BACKEND_OVERRIDE.with(Cell::get) {
        return b;
    }
    let raw = std::env::var("AEGON_MOE_RAM_TIER_BACKEND").ok();
    parse_ram_tier_backend(raw.as_deref())
}

pub fn parse_ram_tier_chunk_bytes_for_classes(raw: Option<&str>, num_classes: usize) -> usize {
    let default_bytes = if num_classes > 2 {
        DEFAULT_T2_MULTI_CLASS_CHUNK_BYTES
    } else {
        DEFAULT_T2_CHUNK_BYTES
    };
    let Some(v) = raw else {
        return default_bytes;
    };
    let t = v.trim();
    if t.is_empty() {
        return default_bytes;
    }
    if let Ok(mb) = t.parse::<usize>()
        && mb > 0
    {
        return mb
            .saturating_mul(1024 * 1024)
            .clamp(MIN_T2_CHUNK_BYTES, MAX_T2_CHUNK_BYTES)
            .next_multiple_of(4096);
    }
    eprintln!(
        "[aegon-t2] unrecognized AEGON_MOE_RAM_TIER_CHUNK_MB='{t}'; defaulting to {} MiB",
        default_bytes / (1024 * 1024)
    );
    default_bytes
}

pub fn ram_tier_chunk_bytes_from_env_for_classes(num_classes: usize) -> usize {
    let raw = std::env::var("AEGON_MOE_RAM_TIER_CHUNK_MB").ok();
    parse_ram_tier_chunk_bytes_for_classes(raw.as_deref(), num_classes)
}

pub fn parse_ram_tier_chunk_bytes(raw: Option<&str>) -> usize {
    parse_ram_tier_chunk_bytes_for_classes(raw, 1)
}

pub fn ram_tier_chunk_bytes_from_env() -> usize {
    ram_tier_chunk_bytes_from_env_for_classes(1)
}

pub fn parse_ram_tier_reserve_bytes(
    raw: Option<&str>,
    mem_guard_margin: u64,
    hysteresis_bytes: u64,
) -> u64 {
    let default_reserve = mem_guard_margin.saturating_add(hysteresis_bytes);
    let Some(v) = raw else {
        return default_reserve;
    };
    let t = v.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("auto") {
        return default_reserve;
    }
    if let Ok(mb) = t.parse::<u64>() {
        let req = mb.saturating_mul(1024 * 1024);
        return req.max(mem_guard_margin);
    }
    eprintln!(
        "[aegon-t2] unrecognized AEGON_MOE_RAM_TIER_RESERVE_MB='{t}'; defaulting to {} MiB",
        default_reserve / (1024 * 1024)
    );
    default_reserve
}

pub fn ram_tier_reserve_bytes_from_env(hysteresis_bytes: u64) -> u64 {
    let raw = std::env::var("AEGON_MOE_RAM_TIER_RESERVE_MB").ok();
    parse_ram_tier_reserve_bytes(raw.as_deref(), mem_margin_bytes(), hysteresis_bytes)
}

pub fn page_cache_auto_budget_bytes(remaining_bytes: u64, sys_mem: Option<(u64, u64)>) -> u64 {
    if remaining_bytes == 0 {
        return 0;
    }
    let Some((total, avail)) = sys_mem else {
        return remaining_bytes;
    };
    let pct_cap = (total / 100).saturating_mul(45);
    let soft_cap = avail.max(pct_cap);
    remaining_bytes.min(soft_cap)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageCacheEntryLoc {
    pub file_offset: u64,
    pub payload_len: u32,
    pub padded_len: u32,
}

#[derive(Debug, Clone)]
pub struct PageCacheSpec {
    pub path: PathBuf,
    pub locations: Vec<PageCacheEntryLoc>,
    pub min_offset: u64,
    pub max_end: u64,
}

impl PageCacheSpec {
    pub fn from_weights(
        weights: &crate::weights::WeightSource,
        num_layers: usize,
        num_experts: usize,
    ) -> Option<Self> {
        let crate::weights::WeightSource::Aegon(af) = weights else {
            return None;
        };
        let total = num_layers.checked_mul(num_experts)?;
        if total == 0 {
            return None;
        }
        let mut locations = vec![PageCacheEntryLoc::default(); total];
        let mut min_offset = u64::MAX;
        let mut max_end = 0u64;
        let mut found = 0usize;
        for l in 0..num_layers {
            let is_fitq = weights.has_fitq_experts(l);
            if !is_fitq && !weights.has_aegon_experts(l) {
                continue;
            }
            for e in 0..num_experts {
                let loc = if is_fitq {
                    weights.fitq_expert_location(l, e).ok()?
                } else {
                    weights.expert_io_location(l, e).ok()?.1
                };
                if loc.payload_len == 0 {
                    continue;
                }
                let eff_padded = loc
                    .padded_len
                    .max(loc.payload_len)
                    .next_multiple_of(4096);
                let end = loc.file_offset.checked_add(eff_padded as u64)?;
                min_offset = min_offset.min(loc.file_offset);
                max_end = max_end.max(end);
                locations[l * num_experts + e] = PageCacheEntryLoc {
                    file_offset: loc.file_offset,
                    payload_len: loc.payload_len as u32,
                    padded_len: eff_padded as u32,
                };
                found += 1;
            }
        }
        if found == 0 || min_offset >= max_end {
            return None;
        }
        let file_len = std::fs::metadata(af.path()).ok()?.len();
        if file_len < max_end {
            max_end = file_len;
        }
        if min_offset >= max_end {
            return None;
        }
        Some(Self {
            path: af.path().to_path_buf(),
            locations,
            min_offset,
            max_end,
        })
    }
}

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
pub enum PrewarmInsertOutcome {
    Inserted,
    AlreadyPresent,
    CapReached,
    MemoryPressure,
    UnsupportedSize,
}

pub fn parse_prewarm_enabled(raw: Option<&str>) -> bool {
    let Some(v) = raw else {
        return true;
    };
    let t = v.trim();
    if t.is_empty()
        || t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
    {
        return true;
    }
    if t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off") {
        return false;
    }
    eprintln!(
        "[aegon-prewarm] unrecognized AEGON_MOE_PREWARM='{t}' (expected 0|1|true|false|on|off); defaulting to on"
    );
    true
}

pub fn prewarm_enabled_from_env() -> bool {
    let raw = std::env::var("AEGON_MOE_PREWARM").ok();
    parse_prewarm_enabled(raw.as_deref())
}

pub fn parse_prewarm_wait(raw: Option<&str>) -> bool {
    let Some(v) = raw else {
        return false;
    };
    let t = v.trim();
    if t.is_empty()
        || t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
    {
        return false;
    }
    if t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on") {
        return true;
    }
    eprintln!(
        "[aegon-prewarm] unrecognized AEGON_MOE_PREWARM_WAIT='{t}' (expected 0|1|true|false|on|off); defaulting to off"
    );
    false
}

pub fn prewarm_wait_from_env() -> bool {
    let raw = std::env::var("AEGON_MOE_PREWARM_WAIT").ok();
    parse_prewarm_wait(raw.as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamTierConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    pub slot_stride: usize,
    pub class_strides: [usize; MAX_T2_CLASSES],
    pub num_classes: usize,
    pub max_bytes: u64,
    pub hard_max_bytes: u64,
    pub chunk_bytes: usize,
    pub reserve_bytes: u64,
    pub grow_hysteresis_bytes: u64,
    pub turn_headroom_margin_bytes: u64,
    pub pressure_check_interval_ms: u64,
    pub adaptive_cap: bool,
    pub register_global: bool,
}

impl RamTierConfig {
    pub const fn new(
        num_layers: usize,
        num_experts: usize,
        slot_stride: usize,
        max_bytes: u64,
    ) -> Self {
        let mut class_strides = [0usize; MAX_T2_CLASSES];
        class_strides[0] = slot_stride;
        Self {
            num_layers,
            num_experts,
            slot_stride,
            class_strides,
            num_classes: 1,
            max_bytes,
            hard_max_bytes: max_bytes,
            chunk_bytes: DEFAULT_T2_CHUNK_BYTES,
            reserve_bytes: DEFAULT_T2_RESERVE_BYTES,
            grow_hysteresis_bytes: DEFAULT_T2_HYSTERESIS_BYTES,
            turn_headroom_margin_bytes: TURN_HEADROOM_MIN_BYTES,
            pressure_check_interval_ms: DEFAULT_PRESSURE_CHECK_INTERVAL_MS,
            adaptive_cap: false,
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
        let mut class_strides = [0usize; MAX_T2_CLASSES];
        let num_classes = if small_slot_stride > 0 && small_slot_stride < large_slot_stride {
            class_strides[0] = small_slot_stride;
            class_strides[1] = large_slot_stride;
            2
        } else {
            class_strides[0] = large_slot_stride;
            1
        };
        Self {
            num_layers,
            num_experts,
            slot_stride: large_slot_stride,
            class_strides,
            num_classes,
            max_bytes,
            hard_max_bytes: max_bytes,
            chunk_bytes: DEFAULT_T2_CHUNK_BYTES,
            reserve_bytes: DEFAULT_T2_RESERVE_BYTES,
            grow_hysteresis_bytes: DEFAULT_T2_HYSTERESIS_BYTES,
            turn_headroom_margin_bytes: TURN_HEADROOM_MIN_BYTES,
            pressure_check_interval_ms: DEFAULT_PRESSURE_CHECK_INTERVAL_MS,
            adaptive_cap: false,
            register_global: true,
        }
    }

    pub fn new_multi_class(
        num_layers: usize,
        num_experts: usize,
        strides: &[usize],
        max_bytes: u64,
    ) -> Self {
        let mut uniq: Vec<usize> = strides.iter().copied().filter(|&s| s > 0).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let mut class_strides = [0usize; MAX_T2_CLASSES];
        let (num_classes, slot_stride) = if uniq.is_empty() {
            (0, 0)
        } else if uniq.len() <= MAX_T2_CLASSES {
            for (i, &s) in uniq.iter().enumerate() {
                class_strides[i] = s;
            }
            (uniq.len(), uniq[uniq.len() - 1])
        } else {
            let n = uniq.len();
            for b in 0..MAX_T2_CLASSES {
                let end = ((b + 1) * n) / MAX_T2_CLASSES;
                class_strides[b] = uniq[end - 1];
            }
            (MAX_T2_CLASSES, uniq[n - 1])
        };
        let chunk_bytes = if num_classes > 2 {
            DEFAULT_T2_MULTI_CLASS_CHUNK_BYTES
        } else {
            DEFAULT_T2_CHUNK_BYTES
        };
        Self {
            num_layers,
            num_experts,
            slot_stride,
            class_strides,
            num_classes,
            max_bytes,
            hard_max_bytes: max_bytes,
            chunk_bytes,
            reserve_bytes: DEFAULT_MEM_MARGIN_BYTES.saturating_add(chunk_bytes as u64),
            grow_hysteresis_bytes: DEFAULT_T2_HYSTERESIS_BYTES,
            turn_headroom_margin_bytes: TURN_HEADROOM_MIN_BYTES,
            pressure_check_interval_ms: DEFAULT_PRESSURE_CHECK_INTERVAL_MS,
            adaptive_cap: false,
            register_global: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RebalanceOutcome {
    pub prev_effective_max_bytes: u64,
    pub effective_max_bytes: u64,
    pub chunks_freed: usize,
    pub bytes_freed: u64,
    pub grew: bool,
    pub shrunk: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RamTierStats {
    pub hits: u64,
    pub misses: u64,
    pub demotions: u64,
    pub evictions: u64,
    pub kernel_reclaimed: u64,
    pub bytes_resident: u64,
    pub peak_bytes_resident: u64,
    pub effective_max_bytes: u64,
    pub cap_grows: u64,
    pub cap_shrinks: u64,
    pub chunks_allocated: u64,
    pub chunks_resident: u64,
    pub chunks_freed_pressure: u64,
    pub chunks_freed_trim: u64,
    pub bytes_freed_pressure: u64,
    pub bytes_freed_trim: u64,
    pub slots_occupied: u64,
    pub is_page_cache: bool,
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
