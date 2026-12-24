//! 100%-GPU Vulkan Compute Qwen4-35B-A3B MoE (+ 20B Engram) inference engine.
//!
//! - Dense trunk (~1.08 GB in 5 `DEVICE_LOCAL` Vulkan slabs) + `lm_head` (~286 MB) + persistent
//!   DeltaNet/GQA state (~152 MB) execute on Vulkan GPU.
//! - Routed experts execute directly on Vulkan GPU via Q2_G32 (`.aegon`) or Q2_K/Q4_K (GGUF)
//!   kernels, backed by `aegon_core::moe_cache::ExpertCache` (TinyLFU-SLRU, bounded by a hard
//!   total-pinned ceiling via `plan_slabs_pinned_for_mem`: <= 4.25 GiB on 12 GB phones / 12 GiB
//!   host) and `L+1` async lookahead prefetching via `aegon_core::moe_prefetch::PrefetchPool`.

use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};

mod cal_dump;
use cal_dump::CalDumpWriter;

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::format::{ExpertDType, align_up};
use aegon_core::gguf::GgmlType;
use aegon_core::handoff::{
    HandoffState, KvFormat, KvLayerF16, KvLayerQ8, KvStateHandoff, LayerState,
    RecurrentLayerState, f16_head_major_to_q8g32, q8g32_head_to_slot_major,
    q8g32_slot_to_head_major, q8g32_to_f16_head_major,
};
use aegon_core::moe_cache::{
    CacheStats, ExpertAssignment, GroupStatus, GroupedPlan, HeadroomStatus,
    TURN_HEADROOM_MIN_BYTES, cache_budget_bytes_with, check_mandatory_pinned_for_mem,
    effective_mem_at_load, read_system_memory, recheck_pinned_headroom,
};
use aegon_core::moe_prefetch::{
    LOGITS_HASH_INIT, PrefetchStatus, logits_hash_env_enabled, logits_hash_fold,
    predict_router_topk_with_probs,
};
use aegon_core::moe_prof;
use aegon_core::quant::quantize_act_q8_g32;
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};
use aegon_cpu::kernels::{gemv_view_pool, rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::ops::{
    ActMulPush, AttnQ8Push, ConvSiluPush, DeltaNetPush, F32GemvPush, HcOpsBatchPush, HcOpsPush,
    MoeGatherQ8Push, Q2GemmDp4aPush, Q2g32GemmDp4aGluPush, Q2g32GemmDp4aPush, Q2g32GemmGluPush,
    Q2g32GemmPush, Q2g32GemvGluPush, Q2g32GemvPush, Q2kGemvPush, Q3g32GemmGluPush, Q3g32GemmPush,
    Q4GemmDp4aPush, Q4GemmPush,
    Q4GemvGluPush, Q4GemvPush, QkNormRopeQ8Push, QuantActPush, Qwen4ConvSiluPush,
    RmsNormBatchPush, RmsNormPush, SlabBuilder,
};
use crate::vk::{
    MatKind, MatSlice, MixedLmHeadChunk, Q3g32GemmDp4aPush, Q3g32GemvPush,
    VK_CONTEXT_SCRATCH_BYTES, VkBuf, VkContext, build_lm_head_chunks_auto, packed_f32_bytes_u64,
    packed_matrix_bytes_u64, push_matrix_auto, vk_device_shares_system_ram,
};
use crate::vk_expert_cache::{
    ExpertFormatLayout, ExpertNames, MissJob, PendingSlotInfo, StagingCopy, VkExpertCache,
    lookahead_env_enabled, madvise_willneed,
};

mod model;
mod workspace;
mod session;
mod single;
mod batch_trunk;
mod batch_moe;
mod batch;
mod handoff;

pub use model::*;
use workspace::*;
pub use session::*;

const LAYERS_PER_SLAB: usize = 3; // Keep every slab <= 85 MiB (strictly below Adreno/Mali 128 MiB maxStorageBufferRange)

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

#[cfg(test)]
mod tests;
