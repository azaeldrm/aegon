use crate::mem_guard::{DEFAULT_MEM_MARGIN_BYTES, mem_margin_bytes};
use crate::moe_cache::{
    ExpertKey, HeadroomStatus, TURN_HEADROOM_MIN_BYTES, read_system_memory_effective,
    recheck_pinned_headroom_with,
};
use std::cell::Cell;
use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

const NONE_IDX: u32 = u32::MAX;
const DIRECT_KEY_LIMIT: usize = 1 << 18;
const VICTIM_SCAN_WINDOW: usize = 4;

pub const MAX_T2_CLASSES: usize = 8;
pub const DEFAULT_T2_CHUNK_BYTES: usize = 64 * 1024 * 1024;
pub const DEFAULT_T2_MULTI_CLASS_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const MIN_T2_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const MAX_T2_CHUNK_BYTES: usize = 512 * 1024 * 1024;

pub const DEFAULT_T2_RESERVE_BYTES: u64 = DEFAULT_MEM_MARGIN_BYTES + DEFAULT_T2_CHUNK_BYTES as u64;
pub const DEFAULT_T2_HYSTERESIS_BYTES: u64 = 256 * 1024 * 1024;

pub const DEFAULT_PRESSURE_CHECK_INTERVAL_MS: u64 = 500;

pub const TRIM_LEVEL_MODERATE: i32 = 10;
pub const TRIM_LEVEL_RUNNING_CRITICAL: i32 = 15;
pub const TRIM_LEVEL_UI_HIDDEN: i32 = 20;
pub const TRIM_LEVEL_BACKGROUND: i32 = 40;
pub const TRIM_LEVEL_COMPLETE: i32 = 80;

const _: () = {
    assert!(
        MAX_T2_CLASSES >= 2,
        "MAX_T2_CLASSES must support at least two size classes"
    );
    assert!(
        DEFAULT_T2_CHUNK_BYTES > 0 && DEFAULT_T2_CHUNK_BYTES.is_multiple_of(4096),
        "DEFAULT_T2_CHUNK_BYTES must be a non-zero multiple of the 4 KiB page size"
    );
    assert!(
        DEFAULT_T2_MULTI_CLASS_CHUNK_BYTES >= MIN_T2_CHUNK_BYTES
            && DEFAULT_T2_MULTI_CLASS_CHUNK_BYTES <= MAX_T2_CHUNK_BYTES
            && DEFAULT_T2_MULTI_CLASS_CHUNK_BYTES.is_multiple_of(4096),
        "DEFAULT_T2_MULTI_CLASS_CHUNK_BYTES must stay within chunk bounds and be page-aligned"
    );
    assert!(
        DEFAULT_T2_RESERVE_BYTES >= DEFAULT_MEM_MARGIN_BYTES,
        "DEFAULT_T2_RESERVE_BYTES must stay at or above mem_guard default margin"
    );
    assert!(
        DEFAULT_T2_HYSTERESIS_BYTES >= DEFAULT_T2_CHUNK_BYTES as u64
            && DEFAULT_T2_HYSTERESIS_BYTES.is_multiple_of(4096),
        "DEFAULT_T2_HYSTERESIS_BYTES must cover at least one chunk and stay page-aligned"
    );
    assert!(
        TRIM_LEVEL_MODERATE < TRIM_LEVEL_RUNNING_CRITICAL
            && TRIM_LEVEL_RUNNING_CRITICAL < TRIM_LEVEL_UI_HIDDEN
            && TRIM_LEVEL_UI_HIDDEN < TRIM_LEVEL_BACKGROUND
            && TRIM_LEVEL_BACKGROUND < TRIM_LEVEL_COMPLETE,
        "trim levels must stay strictly ordered from moderate to complete"
    );
};

mod options;
mod page_cache;
mod prewarm;
mod state;
mod tier;

pub use options::{
    MincoreProbeStatus, PageCacheEntryLoc, PageCacheSpec, PrewarmInsertOutcome, RamTierBackend,
    RamTierConfig, RamTierMode, RamTierStats, RebalanceOutcome, ScopedMincoreProbeOverride,
    ScopedRamTierBackendOverride, mincore_probe_override, page_cache_auto_budget_bytes,
    parse_prewarm_enabled, parse_prewarm_wait, parse_ram_tier_backend, parse_ram_tier_chunk_bytes,
    parse_ram_tier_chunk_bytes_for_classes, parse_ram_tier_mode, parse_ram_tier_reserve_bytes,
    prewarm_enabled_from_env, prewarm_wait_from_env, ram_tier_backend_from_env,
    ram_tier_chunk_bytes_from_env, ram_tier_chunk_bytes_from_env_for_classes,
    ram_tier_mode_from_env, ram_tier_reserve_bytes_from_env,
};
use page_cache::{unix_anon, unix_page_cache};
pub use prewarm::{
    OwnedPrewarmPauseGuard, PrewarmConfig, PrewarmEntry, PrewarmPauseGuard, PrewarmStats,
    PrewarmStatus, PrewarmT1Bridge, PrewarmT1Completed, PrewarmT1Slot, RamTierPrewarmer,
};
use state::{PageCacheState, PcNode, RamTierState, SlotList, T2SlotState, class_for_len};
pub use tier::{MoeRamTier, trim_all_ram_tiers};

#[cfg(test)]
mod tests;
