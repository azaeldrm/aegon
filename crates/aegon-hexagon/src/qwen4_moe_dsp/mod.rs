use std::cell::Cell;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink};
use aegon_core::format::{DATA_ALIGN, ExpertDType, align_up};
use aegon_core::handoff::{
    HandoffState, KvFormat, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState,
    f32_to_f16_fast,
};
use aegon_core::moe_cache::{
    CacheError, CacheStats, EvictedSlot, ExpertAssignment, ExpertCache, ExpertCacheConfig,
    ExpertCachePolicy, ExpertKey, GroupStatus, GroupedPlan, HeadroomStatus,
    MultiPoolBudgetPlan, MultiPoolClassInfo, MultiPoolExpertCache, PinnedBudgetPlan, SlotDecision,
    TwoPoolBudgetPlan, TwoPoolClassInfo, TwoPoolExpertCache,
    analyze_fitq_size_classes as core_analyze_fitq_size_classes, cache_budget_bytes_with,
    check_mandatory_pinned_for_mem, compute_multi_pool_t2_strides, effective_mem_at_load,
    plan_multi_pool_budget, plan_slabs, plan_slabs_pinned_for_mem, plan_two_pool_budget,
    read_q3_pool_pct_env, read_system_memory, recheck_pinned_headroom,
};
use aegon_core::moe_prof;
use aegon_core::moe_prefetch::{
    DirectExpertFile, DirectIoStatsSnapshot, DirectReadReq, LOGITS_HASH_INIT, PrefetchGate,
    PrefetchJob, PrefetchLesStats, PrefetchOutcome, PrefetchPool, PrefetchSrc, PrefetchStatus,
    RouterI8, logits_hash_env_enabled, logits_hash_fold, open_direct_expert_file_for_weights,
    plan_prefill_warmup, swap_or_demote_ram_tier, try_promote_from_ram_tier,
};
use aegon_core::moe_ram_tier::{
    MoeRamTier, OwnedPrewarmPauseGuard, PrewarmConfig, PrewarmEntry, PrewarmStats, PrewarmStatus,
    PrewarmT1Bridge, PrewarmT1Slot, RamTierPrewarmer, RamTierStats, prewarm_enabled_from_env,
    prewarm_wait_from_env,
};
use aegon_core::quant::{f16_to_f32, q4_g32_scales_offset, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};
use aegon_cpu::kernels::{gemv_view_pool, rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{DspResourceLease, FastRpc, RemoteArg, RemoteBuf, hmx_init_ok};
use crate::qwen35_dsp::{AegonAuxTapCfg, AuxTapOwnerTracker};
use crate::step_link::{
    METHOD_STEP_LINK_SERVE, Q4_OUT_HEAD_FLAG_RET_MIXED, Q4_OUT_HEAD_FLAG_TOP2, ROUTE_BYTES,
    STEP_BYTES, STEP_LINK_HEAD_M9, STEP_LINK_HEAD_M15, Qwen4OutputHeadDesc, Qwen4PleProjDesc,
    StepLink, StepLinkMem, cache_invalidate, cache_write_back,
};
use crate::{
    AEGON_GEMV_FLAG_TOP2, DspTop2, HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
    MOE_MIN_EXPERT_CACHE_BYTES, alloc_dsp_mat, binary_search_max_ctx, copy_dsp_mat,
    dequantize_hex_q8_buf_to_f16, hash_top2_entry, hex_kv_format_from_env, hex_kv_tensor_bytes,
    hex_speculative_enabled, mat_dtype_at, max_ctx_ceiling, merge_group_had, pack_had_log2,
    pack_mat_dtype, quantize_f16_to_hex_q8_buf, validate_had_log2,
};

mod desc;
mod state;
mod plan;
mod miss_io;
mod cache_engine;
mod expert_cache;
mod model;
mod budget;
mod ple;
mod session;
mod step;
mod prefill;
mod debug;

pub(crate) use desc::*;
pub use state::*;
pub(crate) use plan::*;
pub(crate) use miss_io::*;
pub(crate) use cache_engine::*;
pub use expert_cache::*;
pub use model::*;
pub use budget::*;
pub use ple::*;
pub use prefill::Qwen4VerifyStats;
pub use session::*;

const LAYERS_PER_SLAB: usize = 8;
pub(crate) const EXPERT_CACHE_SLAB_BYTES: usize = 256 * 1024 * 1024;
pub(crate) const PREFETCH_POOL_WORKERS: usize = 4;
pub(crate) const DEFAULT_BATCH_PREFETCH_WORKERS: usize = 2;

pub(crate) fn prefetch_pool_workers() -> usize {
    std::env::var("AEGON_PREFETCH_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(1, 8))
        .unwrap_or(PREFETCH_POOL_WORKERS)
}

pub(crate) fn batch_prefetch_workers() -> usize {
    std::env::var("AEGON_BATCH_PREFETCH_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(1, 8))
        .unwrap_or(DEFAULT_BATCH_PREFETCH_WORKERS)
}
pub(crate) const Q4_PREFILL_MAX_B: usize = 32;
pub(crate) const Q4P_TRUNK_MAX_SUB_B: usize = 128;
pub(crate) const Q4P_BIG_MAX_B: usize = 512;
const Q4_PREFILL_L2_BYTES: usize = 4096 * 1024;
const Q4_PREFILL_CANONICAL_L2_BYTES: usize = 5888 * 1024;
const Q4P_OFF_SCRATCH: usize = 1700 * 1024;
pub(crate) const Q4_PREFILL_MISS_CHUNK: usize = 11;
pub(crate) const DEFAULT_VERIFY_BATCH: usize = 4;
pub(crate) const MAX_VERIFY_BATCH: usize = 8;
pub(crate) const AEGON_AUX_TAP_MAX_LAYERS: usize = 8;
const MAX_RESTORE_ENTRIES: usize = 64;
pub(crate) const MAX_BATCH_LOOKAHEAD_EXPERTS: usize = 24;

pub(crate) const Q4_LAYER_FLAG_STD_RESIDUAL: u32 = 1 << 0;
pub(crate) const Q4_LAYER_FLAG_KV_FP16: u32 = 1 << 1;
pub(crate) const Q4_LAYER_FLAG_NO_QK_NORM: u32 = 1 << 2;
pub(crate) const Q4_LAYER_FLAG_UNGATED_ATTN: u32 = 1 << 3;
pub(crate) const Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS: u32 = 1 << 4;
pub(crate) const Q4_LAYER_FLAG_NO_SHEXP_GATE: u32 = 1 << 5;
pub(crate) const Q4_LAYER_FLAG_SHORTCONV: u32 = 1 << 6;
pub(crate) const Q4_LAYER_FLAG_KV_Q8: u32 = 1 << 7;

pub(crate) const EXP_FMT_Q4_STRIPE: u32 = 6;
pub(crate) const EXP_FMT_Q3_STRIPE: u32 = 7;

pub(crate) const Q4P_FLAG_EXP_Q4_STRIPE: u32 = 1 << 6;
pub(crate) const Q4P_FLAG_EXP_Q3_STRIPE: u32 = 1 << 7;
pub(crate) const Q4P_FLAG_EXP_DN_Q4_STRIPE: u32 = 1 << 8;

const Q4_EXP_MODE_AEGON_Q2G32: u32 = 2;
const Q4_EXP_MODE_AEGON_Q2G64: u32 = 3;
const Q4_EXP_MODE_AEGON_Q3G32: u32 = 4;
const Q4_EXP_MODE_AEGON_MIXED: u32 = 5;
pub(crate) const Q4_EXP_MODE_FITQ: u32 = 8;

const Q4P_FLAG_IS_G64: u32 = 8;
const Q4P_FLAG_IS_Q3G32: u32 = 1 << 9;
const Q4P_FLAG_MIXED_DTYPE: u32 = 1 << 10;
pub(crate) const Q4P_FLAG_TRUNK_HMX: u32 = 1 << 12;
pub(crate) const Q4P_FLAG_FITQ: u32 = 1 << 13;
pub(crate) const Q4P_FLAG_FITQ_SHARED_GU: u32 = 1 << 14;
pub(crate) const Q4P_FLAG_DIRECT_ACCUM: u32 = 1 << 15;
pub(crate) const Q4P_FLAG_DSP_SYNC_GROUPS: u32 = 1 << 16;

pub(crate) fn qwen4_trunk_hmx_enabled() -> bool {
    let global_on = std::env::var("AEGON_HEXAGON_HMX")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    if !global_on {
        return false;
    }
    std::env::var("AEGON_HEXAGON_QWEN4_TRUNK_HMX")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

const _: () = {
    assert!(
        2 + Q4_PREFILL_MISS_CHUNK + 3 <= 16,
        "Method 16 inline miss chunk must keep FastRPC n_in + n_out <= 16"
    );
    let layer_flags = [
        Q4_LAYER_FLAG_STD_RESIDUAL,
        Q4_LAYER_FLAG_KV_FP16,
        Q4_LAYER_FLAG_NO_QK_NORM,
        Q4_LAYER_FLAG_UNGATED_ATTN,
        Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS,
        Q4_LAYER_FLAG_NO_SHEXP_GATE,
        Q4_LAYER_FLAG_SHORTCONV,
        Q4_LAYER_FLAG_KV_Q8,
    ];
    let mut layer_mask = 0u32;
    let mut i = 0;
    while i < layer_flags.len() {
        assert!(layer_flags[i] != 0 && (layer_mask & layer_flags[i]) == 0, "Q4_LAYER_FLAG bits must be non-zero and pairwise disjoint");
        layer_mask |= layer_flags[i];
        i += 1;
    }
    let prefill_flags = [
        Q4P_FLAG_IS_G64,
        Q4P_FLAG_EXP_Q4_STRIPE,
        Q4P_FLAG_EXP_Q3_STRIPE,
        Q4P_FLAG_EXP_DN_Q4_STRIPE,
        Q4P_FLAG_IS_Q3G32,
        Q4P_FLAG_MIXED_DTYPE,
        Q4P_FLAG_TRUNK_HMX,
        Q4P_FLAG_FITQ,
        Q4P_FLAG_FITQ_SHARED_GU,
        Q4P_FLAG_DIRECT_ACCUM,
        Q4P_FLAG_DSP_SYNC_GROUPS,
    ];
    let mut prefill_mask = 0u32;
    let mut j = 0;
    while j < prefill_flags.len() {
        assert!(prefill_flags[j] != 0 && (prefill_mask & prefill_flags[j]) == 0, "Q4P_FLAG bits must be non-zero and pairwise disjoint");
        prefill_mask |= prefill_flags[j];
        j += 1;
    }
};

#[inline]
fn debug_moe_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AEGON_DEBUG_MOE")
            .ok()
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false)
    })
}

#[inline]
fn verify_debug_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AEGON_HEXAGON_VERIFY_DEBUG")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.is_empty())
            .unwrap_or(false)
    })
}

#[inline]
fn profile_enabled() -> bool {
    std::env::var("AEGON_PROFILE")
        .ok()
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.is_empty())
        .unwrap_or(false)
}

#[inline]
fn moe_lookahead_enabled() -> bool {
    std::env::var("AEGON_MOE_LOOKAHEAD")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[cfg(unix)]
#[inline]
fn madvise_willneed(ptr: *const u8, len: usize) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_WILLNEED: i32 = 3;
    if len == 0 {
        return;
    }
    let addr = ptr as usize;
    let aligned = addr & !4095usize;
    let adj_len = len + (addr - aligned);
    unsafe {
        let _ = madvise(aligned as *mut std::ffi::c_void, adj_len, MADV_WILLNEED);
    }
}

#[cfg(not(unix))]
#[inline]
fn madvise_willneed(_ptr: *const u8, _len: usize) {}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn group_rmsnorm(x: &[f32], weight: &[f32], group_size: usize, eps: f32, out: &mut [f32]) {
    let n_groups = x.len() / group_size;
    for g in 0..n_groups {
        let off = g * group_size;
        rmsnorm(
            &x[off..off + group_size],
            &weight[off..off + group_size],
            eps,
            &mut out[off..off + group_size],
        );
    }
}

#[inline]
pub(super) fn validate_host_had_log2(name: &str, had: u32, cols: usize) -> Result<u32, String> {
    if had == 0 {
        return Ok(0);
    }
    if cols == 0 || had >= usize::BITS || !cols.is_multiple_of(1usize << had) {
        return Err(format!(
            "tensor '{name}' cols={cols} incompatible with hadamard_log2={had}"
        ));
    }
    Ok(had)
}

#[cfg(test)]
mod tests;
