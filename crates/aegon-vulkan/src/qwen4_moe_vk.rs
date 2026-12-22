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

#[path = "cal_dump.rs"]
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
    CacheError, CacheStats, EvictedSlot, ExpertAssignment, ExpertCache, ExpertCacheConfig,
    ExpertKey, GroupStatus, GroupedPlan, HeadroomStatus, PinnedBudgetPlan, SlotDecision,
    TURN_HEADROOM_MIN_BYTES, cache_budget_bytes_with, check_mandatory_pinned_for_mem,
    effective_mem_at_load, plan_slabs_pinned_for_mem, read_system_memory, recheck_pinned_headroom,
};
use aegon_core::moe_prefetch::{
    DirectExpertFile, DirectIoStatsSnapshot, DirectReadReq, LOGITS_HASH_INIT, PrefetchGate,
    PrefetchJob, PrefetchLesStats, PrefetchOutcome, PrefetchPool, PrefetchSrc, PrefetchStatus,
    logits_hash_env_enabled, logits_hash_fold, open_direct_expert_file_for_weights,
    plan_prefill_warmup, predict_router_topk_with_probs, swap_or_demote_ram_tier,
    try_promote_from_ram_tier,
};
use aegon_core::moe_prof;
use aegon_core::moe_ram_tier::{MoeRamTier, RamTierStats};
use aegon_core::quant::{
    q2_g32_scales_offset, q2_g64_scales_offset, q3_g32_hi1_offset, q3_g32_scales_offset,
    q4_g32_scales_offset, quantize_act_q8_g32,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{AegonExpertLocation, TensorView, WeightSource};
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

const LAYERS_PER_SLAB: usize = 3; // Keep every slab <= 85 MiB (strictly below Adreno/Mali 128 MiB maxStorageBufferRange)
const VK_EXPERT_SLAB_BYTES: usize = 112 * 1024 * 1024; // Strictly <= 112 MiB per SSBO for Adreno 750 / Mali!
const VK_PREFETCH_STG_SLOTS: usize = 16; // Host-visible dGPU staging ring for L+1 async lookahead (>= 2 * top_k)

#[inline]
fn lookahead_env_enabled() -> bool {
    std::env::var("AEGON_MOE_LOOKAHEAD")
        .map(|v| {
            let t = v.trim();
            t != "0" && !t.eq_ignore_ascii_case("false")
        })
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

enum VkQwen4Spec {
    DeltaNet {
        qkv_gate: MatSlice,
        beta_alpha_vec4: u32,
        ssm_out: MatSlice,
        ssm_conv1d_f32: u32,
        ssm_a_f32: u32,
        ssm_dt_bias_f32: u32,
        ssm_norm_f32: u32,
        state_conv_f32: u32,
        state_s_f32: u32,
    },
    FullAttn {
        q: MatSlice,
        k: MatSlice,
        v: MatSlice,
        o: MatSlice,
        q_norm_f32: u32,
        k_norm_f32: u32,
        kv_buf_idx: usize,
        kv_k_q8: u32,
        kv_k_sc: u32,
        kv_v_q8: u32,
        kv_v_sc: u32,
    },
}

struct VkQwen4Layer {
    slab_idx: usize,
    hc_attn_norm_f32: u32,
    hc_attn_down: MatSlice,
    hc_attn_up: MatSlice,
    spec: VkQwen4Spec,
    hc_ffn_norm_f32: u32,
    hc_ffn_down: MatSlice,
    hc_ffn_up: MatSlice,
    router_vec4: u32,
    shexp_gate_inp_vec4: u32,
    shexp_gate: MatSlice,
    shexp_up: MatSlice,
    shexp_down: MatSlice,
}

struct PleLayerWeights {
    key_proj: String,
    value_proj: String,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

#[derive(Clone, Copy)]
struct ExpertFormatLayout {
    gate_words: u32,
    up_words: u32,
    gate_hi1_words: u32,
    gate_sc_words: u32,
    down_hi1_words: u32,
    down_sc_words: u32,
}

impl ExpertFormatLayout {
    fn for_dtype(dt: ExpertDType, hs: usize, inter: usize) -> Self {
        let gate_bytes = dt.gate_bytes(hs, inter);
        let up_bytes = gate_bytes;
        let (gate_hi1_off, gate_sc_off, down_hi1_off, down_sc_off) = match dt {
            ExpertDType::Q2G64 => (
                0,
                q2_g64_scales_offset(inter, hs),
                0,
                q2_g64_scales_offset(hs, inter),
            ),
            ExpertDType::Q2G32 => (
                0,
                q2_g32_scales_offset(inter, hs),
                0,
                q2_g32_scales_offset(hs, inter),
            ),
            ExpertDType::Q3G32 => (
                q3_g32_hi1_offset(inter, hs),
                q3_g32_scales_offset(inter, hs),
                q3_g32_hi1_offset(hs, inter),
                q3_g32_scales_offset(hs, inter),
            ),
            ExpertDType::Q4G32 => (
                0,
                q4_g32_scales_offset(inter, hs),
                0,
                q4_g32_scales_offset(hs, inter),
            ),
        };
        Self {
            gate_words: (gate_bytes / 4) as u32,
            up_words: (up_bytes / 4) as u32,
            gate_hi1_words: (gate_hi1_off / 4) as u32,
            gate_sc_words: (gate_sc_off / 4) as u32,
            down_hi1_words: (down_hi1_off / 4) as u32,
            down_sc_words: (down_sc_off / 4) as u32,
        }
    }
}

struct ExpertNames {
    is_aegon: bool,
    exps_had: u32,
    /// Per-expert dtype for `.aegon` layers (`len == num_experts`); empty for GGUF layers.
    expert_dtypes: Vec<ExpertDType>,
    /// Bitmask of `1u8 << dt.fmt_id()` present in this `.aegon` layer (`0` for GGUF).
    dtype_mask: u8,
    // GGUF fallback metadata (unused when `is_aegon == true`):
    gate: String,
    up: String,
    down: String,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
}

impl ExpertNames {
    #[inline]
    fn is_aegon(&self) -> bool {
        self.is_aegon
    }

    #[inline]
    fn dtype_of(&self, eid: usize) -> ExpertDType {
        self.expert_dtypes[eid]
    }
}

#[derive(Clone, Copy)]
struct ExpertSrc {
    g_src: usize,
    u_src: usize,
    d_src: usize,
    g_len: usize,
    u_len: usize,
    d_len: usize,
    total_len: usize,
    is_contiguous: bool,
}

impl ExpertSrc {
    const ZERO: Self = Self {
        g_src: 0,
        u_src: 0,
        d_src: 0,
        g_len: 0,
        u_len: 0,
        d_len: 0,
        total_len: 0,
        is_contiguous: false,
    };
}

#[derive(Clone, Copy)]
struct MissJob {
    dst: usize,
    src: ExpertSrc,
    file_offset: u64,
    payload_len: usize,
    padded_len: usize,
    aligned_4k: bool,
}

#[derive(Clone, Copy)]
struct StagingCopy {
    src_off: usize,
    dst_slab: usize,
    dst_off: usize,
    len: usize,
    slot: usize,
}

#[derive(Clone, Copy)]
struct PendingSlotInfo {
    slot: usize,
    eid: usize,
    slab_idx: usize,
    byte_off: usize,
}

struct VkExpertCache {
    vk: Arc<VkContext>,
    slabs: Vec<VkBuf>,
    slot_locs: Vec<(usize, usize)>, // slot -> (slab_idx, byte_off)
    staging: VkBuf,                 // Ping-pong host-visible staging for demand misses on dGPU (256B on UMA)
    miss_chunk_cap: usize,
    slot_stride: usize,
    cache: ExpertCache,
    // L+1 async lookahead + optional single-thread big-core O_DIRECT I/O worker + reclaimable T2 RAM tier
    lookahead: bool,
    direct_file: Option<DirectExpertFile>,
    ram_tier: Option<Arc<MoeRamTier>>,
    dtype_record_bytes: [usize; 4],
    layer_expert_dtypes: Vec<Vec<ExpertDType>>,
    layer_gguf_payload_bytes: Vec<usize>,
    prefetch_pool: Option<PrefetchPool>,
    prefetch_staging: VkBuf, // Host-visible dGPU prefetch staging ring (256B on UMA or lookahead off)
    slot_to_pf_stg: Vec<u16>,
    slot_pf_from_t2: Vec<bool>,
    slot_uma_t2_filled: Vec<bool>,
    pf_stg_busy: [bool; VK_PREFETCH_STG_SLOTS],
    pf_stg_to_release: Vec<usize>,
    active_pf_slots: Vec<(usize, usize, u32)>, // (slot, target_layer, eid)
    gate: PrefetchGate,
    les_stats: PrefetchLesStats,
    last_la_submit: Option<(usize, std::time::Instant)>,
    // dGPU-only readback staging for demoting evicted VRAM slots into T2 (256B on UMA or T2 off)
    demote_staging: VkBuf,
    demote_cap: usize,
    slot_pending_demote: Vec<Option<(ExpertKey, u8)>>,
    in_flight_demotes: Vec<(ExpertKey, u8, usize)>, // (old_key, old_freq, demote_stg_off)
}

struct VkCacheLayoutPlan {
    slot_stride: usize,
    miss_chunk_cap: usize,
    staging_bytes: usize,
    pf_stg_bytes: usize,
    budget: PinnedBudgetPlan,
}

impl VkExpertCache {
    fn compute_layout_and_plan(
        is_uma: bool,
        max_expert_bytes: usize,
        lookahead: bool,
        trunk_pinned_bytes: u64,
        kv_pinned_bytes: u64,
        t2_min_bytes: u64,
        sys_mem_at_load: Option<(u64, u64)>,
    ) -> Result<VkCacheLayoutPlan, String> {
        let slot_stride = align_up(max_expert_bytes as u64, 4096) as usize;
        // Ping-pong staging buffer on discrete GPUs: 2 banks x miss_chunk_cap slots (<= 112 MiB).
        // On UMA, CPU writes directly into mapped slabs so staging is a minimal 256B placeholder.
        let miss_chunk_cap = if is_uma {
            16usize
        } else {
            ((56 * 1024 * 1024) / slot_stride.max(1)).clamp(8, 16)
        };
        let staging_bytes = if is_uma {
            256
        } else {
            2 * miss_chunk_cap * slot_stride
        };
        let pf_stg_bytes = if lookahead && !is_uma {
            VK_PREFETCH_STG_SLOTS * slot_stride
        } else {
            256
        };
        let fixed_trunk = trunk_pinned_bytes
            .saturating_add(staging_bytes as u64)
            .saturating_add(pf_stg_bytes as u64);
        let budget = plan_slabs_pinned_for_mem(
            slot_stride,
            VK_EXPERT_SLAB_BYTES,
            fixed_trunk,
            kv_pinned_bytes,
            t2_min_bytes,
            sys_mem_at_load,
        )
        .map_err(|e| e.to_string())?;
        Ok(VkCacheLayoutPlan {
            slot_stride,
            miss_chunk_cap,
            staging_bytes,
            pf_stg_bytes,
            budget,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_plan(
        vk: Arc<VkContext>,
        weights: &WeightSource,
        expert_names: &[ExpertNames],
        hs: usize,
        moe_inter: usize,
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        lookahead: bool,
        layout: VkCacheLayoutPlan,
    ) -> Result<Self, String> {
        let direct_file = open_direct_expert_file_for_weights(weights)?;
        let VkCacheLayoutPlan {
            slot_stride,
            miss_chunk_cap,
            staging_bytes,
            pf_stg_bytes,
            budget,
        } = layout;
        let plan = budget.slab_plan;

        let mut slab_slot_counts: Vec<usize> = Vec::new();
        let mut shrunk_by_mem_guard = false;
        if vk.is_uma {
            let floor_slots = (top_k * 2).max(64);
            let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride as u64);
            let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
            // `plan` already enforces the 4.25 GiB / MemAvailable-2.5 GiB pinned ceiling;
            // only let `mem_guard` shrink further (e.g., higher AEGON_MEM_MARGIN_MB), never expand.
            let desired = (plan.total_planned_bytes() as u64).max(slot_stride as u64);
            let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
                desired,
                explicit.map(|req| req.min(desired)),
                0,
                floor_bytes,
                aegon_core::mem_guard::read_mem_available_bytes(),
                aegon_core::mem_guard::mem_margin_bytes(),
            );
            if let Some((req, actual)) = clamped.explicit_clamped {
                aegon_core::mem_guard::warn_clamped_moe_cache(req, actual);
            }
            if clamped.budget_bytes < desired {
                shrunk_by_mem_guard = true;
                let total_slots = (clamped.budget_bytes as usize / slot_stride).max(1);
                let per_slab = (VK_EXPERT_SLAB_BYTES / slot_stride).max(1);
                let full_slabs = total_slots / per_slab;
                let rem_slots = total_slots % per_slab;
                for _ in 0..full_slabs {
                    slab_slot_counts.push(per_slab);
                }
                if rem_slots > 0 {
                    slab_slot_counts.push(rem_slots);
                }
            } else {
                for _ in 0..plan.max_slabs {
                    slab_slot_counts.push(plan.slots_per_slab);
                }
            }
        } else {
            for _ in 0..plan.max_slabs {
                slab_slot_counts.push(plan.slots_per_slab);
            }
        }

        let mut slabs = Vec::new();
        let mut slot_locs = Vec::new();
        for slots_this_slab in slab_slot_counts {
            let slab_bytes = slots_this_slab * slot_stride;
            let Ok(buf) = vk.alloc_buffer(slab_bytes, vk.is_uma) else {
                break;
            };
            let slab_idx = slabs.len();
            for i in 0..slots_this_slab {
                slot_locs.push((slab_idx, i * slot_stride));
            }
            slabs.push(buf);
        }
        if !shrunk_by_mem_guard
            && slabs.len() == plan.max_slabs
            && plan.remainder_slots > 0
            && let Ok(buf) = vk.alloc_buffer(plan.remainder_bytes, vk.is_uma)
        {
            let slab_idx = slabs.len();
            for i in 0..plan.remainder_slots {
                slot_locs.push((slab_idx, i * slot_stride));
            }
            slabs.push(buf);
        }
        if slot_locs.len() < 16 {
            for s in slabs.drain(..) {
                vk.free_buffer(s);
            }
            slot_locs.clear();
            let buf = vk.alloc_buffer(plan.fallback_bytes, vk.is_uma)?;
            for i in 0..plan.fallback_slots {
                slot_locs.push((0, i * slot_stride));
            }
            slabs.push(buf);
        }

        let staging = match vk.alloc_buffer(staging_bytes, true) {
            Ok(b) => b,
            Err(e) => {
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e);
            }
        };

        let cap = slot_locs.len();
        let cache = ExpertCache::new(ExpertCacheConfig::new(num_layers, num_experts, top_k, cap));

        let dtype_record_bytes = [
            ExpertDType::Q2G64.record_bytes(hs, moe_inter),
            ExpertDType::Q2G32.record_bytes(hs, moe_inter),
            ExpertDType::Q3G32.record_bytes(hs, moe_inter),
            ExpertDType::Q4G32.record_bytes(hs, moe_inter),
        ];
        let layer_expert_dtypes: Vec<Vec<ExpertDType>> = expert_names
            .iter()
            .map(|en| en.expert_dtypes.clone())
            .collect();
        let layer_gguf_payload_bytes: Vec<usize> = expert_names
            .iter()
            .map(|en| en.gate_bytes + en.up_bytes + en.down_bytes)
            .collect();
        let total_model_experts = num_layers.saturating_mul(num_experts);
        let experts_not_in_t1 = total_model_experts.saturating_sub(cap);
        let ram_tier = MoeRamTier::from_env(
            num_layers,
            num_experts,
            slot_stride,
            experts_not_in_t1,
            direct_file.is_some(),
        );

        let prefetch_staging = match vk.alloc_buffer(pf_stg_bytes, true) {
            Ok(b) => b,
            Err(e) => {
                vk.free_buffer(staging);
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e);
            }
        };
        let (demote_cap, demote_stg_bytes) = if !vk.is_uma && ram_tier.is_some() {
            let dc = miss_chunk_cap.saturating_add(VK_PREFETCH_STG_SLOTS);
            (dc, dc.saturating_mul(slot_stride))
        } else {
            (0, 256)
        };
        let demote_staging = match vk.alloc_buffer(demote_stg_bytes, true) {
            Ok(b) => b,
            Err(e) => {
                vk.free_buffer(prefetch_staging);
                vk.free_buffer(staging);
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e);
            }
        };
        let prefetch_pool = if direct_file.is_some() {
            // Single dedicated big-core I/O thread serving both demand misses and L+1 prefetches.
            Some(PrefetchPool::new_direct(if lookahead { cap } else { 0 }))
        } else if lookahead {
            // Legacy mmap / GGUF path unchanged.
            Some(PrefetchPool::new(cap, 2))
        } else {
            None
        };

        Ok(Self {
            vk,
            slabs,
            slot_locs,
            staging,
            miss_chunk_cap,
            slot_stride,
            cache,
            lookahead,
            direct_file,
            ram_tier,
            dtype_record_bytes,
            layer_expert_dtypes,
            layer_gguf_payload_bytes,
            prefetch_pool,
            prefetch_staging,
            slot_to_pf_stg: vec![u16::MAX; cap],
            slot_pf_from_t2: vec![false; cap],
            slot_uma_t2_filled: vec![false; cap],
            pf_stg_busy: [false; VK_PREFETCH_STG_SLOTS],
            pf_stg_to_release: Vec::with_capacity(VK_PREFETCH_STG_SLOTS),
            active_pf_slots: Vec::with_capacity(VK_PREFETCH_STG_SLOTS * 2),
            gate: PrefetchGate::from_env(),
            les_stats: PrefetchLesStats::default(),
            last_la_submit: None,
            demote_staging,
            demote_cap,
            slot_pending_demote: vec![None; cap],
            in_flight_demotes: Vec::with_capacity(demote_cap),
        })
    }

    #[inline]
    fn payload_len_for_key(&self, key: ExpertKey) -> usize {
        let l = key.layer as usize;
        if let Some(dts) = self.layer_expert_dtypes.get(l)
            && let Some(&dt) = dts.get(key.expert as usize)
        {
            return self.dtype_record_bytes[dt.fmt_id() as usize];
        }
        self.layer_gguf_payload_bytes
            .get(l)
            .copied()
            .unwrap_or(self.slot_stride)
    }

    #[inline]
    fn ram_tier_stats(&self) -> Option<RamTierStats> {
        self.ram_tier.as_ref().map(|t| t.stats())
    }

    #[inline]
    fn check_t2_pressure_now(&self, pinned_bytes: u64) -> usize {
        self.ram_tier
            .as_ref()
            .map(|t| t.check_pressure_now(pinned_bytes))
            .unwrap_or(0)
    }

    #[inline]
    fn maybe_check_t2_pressure(&self, pinned_bytes: u64) -> usize {
        self.ram_tier
            .as_ref()
            .map(|t| t.maybe_check_pressure(pinned_bytes))
            .unwrap_or(0)
    }

    /// On dGPU with T2 enabled, issue `cmd_copy(slab -> demote_staging)` for any evicted VRAM
    /// slots about to be overwritten by `stg_copies`/`pf_stg_copies`, followed by a transfer
    /// barrier so readback completes before the overwrite. No-op on UMA or when T2 is disabled.
    fn record_dgpu_demote_copies(
        &mut self,
        stg_copies: &[StagingCopy],
        pf_stg_copies: &[StagingCopy],
    ) {
        if self.vk.is_uma || self.ram_tier.is_none() || self.demote_cap == 0 {
            return;
        }
        debug_assert!(self.in_flight_demotes.is_empty());
        let stride = self.slot_stride;
        let mut demote_idx = 0usize;
        for c in stg_copies.iter().chain(pf_stg_copies.iter()) {
            if let Some((old_key, old_freq)) = self.slot_pending_demote[c.slot].take()
                && demote_idx < self.demote_cap
            {
                let demote_off = demote_idx * stride;
                let old_len = self.payload_len_for_key(old_key).min(stride);
                self.vk.cmd_copy(
                    &self.slabs[c.dst_slab],
                    c.dst_off,
                    &self.demote_staging,
                    demote_off,
                    old_len,
                );
                self.in_flight_demotes.push((old_key, old_freq, demote_off));
                demote_idx += 1;
            }
        }
        if !self.in_flight_demotes.is_empty() {
            self.vk.barrier_transfer();
        }
    }

    /// After `vk.wait_fence()` completes a GPU batch that ran [`Self::record_dgpu_demote_copies`],
    /// copy each read-back evicted expert from `demote_staging` into T2, checking `cache.peek`
    /// so we never create a duplicate with T1.
    fn finish_dgpu_demotes(&mut self) {
        if self.in_flight_demotes.is_empty() {
            return;
        }
        let Some(ref t2) = self.ram_tier else {
            self.in_flight_demotes.clear();
            return;
        };
        let slot_stride = self.slot_stride;
        let mut idx = 0usize;
        while idx < self.in_flight_demotes.len() {
            let (old_key, old_freq, demote_off) = self.in_flight_demotes[idx];
            idx += 1;
            if self
                .cache
                .peek(old_key.layer as usize, old_key.expert)
                .is_some()
            {
                continue;
            }
            let old_len = self.payload_len_for_key(old_key).min(slot_stride);
            let src = unsafe {
                std::slice::from_raw_parts(self.demote_staging.mapped.add(demote_off), old_len)
            };
            let _ = t2.demote(old_key, src, old_freq);
        }
        self.in_flight_demotes.clear();
    }

    /// Two-pass UMA T2 resolution for a set of `(caller_idx, slot, eid)` misses:
    /// resolves T2-present keys first (swap/take_into) so demoting T2-miss victims can never
    /// self-evict a sibling T2 hit in the same layer/wave!
    fn resolve_uma_misses_against_t2(
        &self,
        layer: usize,
        misses: &[(usize, usize, u32)],
        evictions: &[EvictedSlot],
        filled: &mut [bool],
    ) {
        let Some(ref t2) = self.ram_tier else {
            return;
        };
        let find_ev = |slot: usize| evictions.iter().copied().find(|ev| ev.slot == slot);

        for &(ci, slot, eid) in misses {
            let new_key = ExpertKey::new(layer, eid);
            if !t2.contains(new_key) {
                continue;
            }
            let new_len = self.payload_len_for_key(new_key);
            let (dst_slab, dst_off) = self.slot_locs[slot];
            let slot_buf = unsafe {
                std::slice::from_raw_parts_mut(
                    self.slabs[dst_slab].mapped.add(dst_off),
                    self.slot_stride,
                )
            };
            let hit = if let Some(ev) = find_ev(slot) {
                let old_len = self.payload_len_for_key(ev.key);
                swap_or_demote_ram_tier(
                    Some(t2.as_ref()),
                    ev.key,
                    ev.freq,
                    old_len,
                    new_key,
                    new_len,
                    slot_buf,
                    false,
                )
            } else {
                try_promote_from_ram_tier(
                    Some(t2.as_ref()),
                    new_key,
                    &mut slot_buf[..new_len],
                    false,
                )
            };
            if hit {
                filled[ci] = true;
            }
        }

        for &(ci, slot, eid) in misses {
            if filled[ci] {
                continue;
            }
            let new_key = ExpertKey::new(layer, eid);
            let new_len = self.payload_len_for_key(new_key);
            let (dst_slab, dst_off) = self.slot_locs[slot];
            let slot_buf = unsafe {
                std::slice::from_raw_parts_mut(
                    self.slabs[dst_slab].mapped.add(dst_off),
                    self.slot_stride,
                )
            };
            let hit = if let Some(ev) = find_ev(slot) {
                let old_len = self.payload_len_for_key(ev.key);
                swap_or_demote_ram_tier(
                    Some(t2.as_ref()),
                    ev.key,
                    ev.freq,
                    old_len,
                    new_key,
                    new_len,
                    slot_buf,
                    false,
                )
            } else {
                try_promote_from_ram_tier(
                    Some(t2.as_ref()),
                    new_key,
                    &mut slot_buf[..new_len],
                    false,
                )
            };
            if hit {
                filled[ci] = true;
            }
        }
    }

    #[inline]
    fn direct_io_stats(&self) -> Option<(&'static str, DirectIoStatsSnapshot)> {
        self.direct_file
            .as_ref()
            .map(|df| (df.active_path_label(), df.stats()))
    }

    #[inline]
    fn expert_aegon_loc(
        weights: &WeightSource,
        layer: usize,
        eid: usize,
    ) -> Result<AegonExpertLocation, String> {
        weights.aegon_expert_location(layer, eid)
    }

    #[inline]
    fn total_bytes(&self) -> u64 {
        let slabs: u64 = self.slabs.iter().map(|s| s.size as u64).sum();
        slabs
            .saturating_add(self.staging.size as u64)
            .saturating_add(self.prefetch_staging.size as u64)
    }

    #[inline]
    fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    #[inline]
    fn max_resolve_wave(&self) -> usize {
        (self.cache.capacity() / 2).max(16).min(256)
    }

    #[inline]
    fn expert_src(
        weights: &WeightSource,
        layer: usize,
        en: &ExpertNames,
        eid: usize,
    ) -> Result<ExpertSrc, String> {
        if en.is_aegon() {
            let blob = weights.expert_bytes(layer, eid)?;
            let len = blob.len();
            Ok(ExpertSrc {
                g_src: blob.as_ptr() as usize,
                u_src: 0,
                d_src: 0,
                g_len: len,
                u_len: 0,
                d_len: 0,
                total_len: len,
                is_contiguous: true,
            })
        } else {
            let gs = match weights.expert_matrix(&en.gate, eid)? {
                TensorView::Gguf { bytes, .. } => bytes.as_ptr() as usize,
                _ => return Err(format!("expected GGUF tensor for {}", en.gate)),
            };
            let us = match weights.expert_matrix(&en.up, eid)? {
                TensorView::Gguf { bytes, .. } => bytes.as_ptr() as usize,
                _ => return Err(format!("expected GGUF tensor for {}", en.up)),
            };
            let ds = match weights.expert_matrix(&en.down, eid)? {
                TensorView::Gguf { bytes, .. } => bytes.as_ptr() as usize,
                _ => return Err(format!("expected GGUF tensor for {}", en.down)),
            };
            Ok(ExpertSrc {
                g_src: gs,
                u_src: us,
                d_src: ds,
                g_len: en.gate_bytes,
                u_len: en.up_bytes,
                d_len: en.down_bytes,
                total_len: en.gate_bytes + en.up_bytes + en.down_bytes,
                is_contiguous: false,
            })
        }
    }

    #[inline]
    fn expert_payload_len(
        weights: &WeightSource,
        layer: usize,
        en: &ExpertNames,
        eid: usize,
    ) -> Result<usize, String> {
        if en.is_aegon() {
            Ok(weights.expert_location(layer, eid)?.2)
        } else {
            Ok(en.gate_bytes + en.up_bytes + en.down_bytes)
        }
    }

    /// Release dGPU prefetch staging slots after the GPU batch that copied from them has completed.
    #[inline]
    fn release_pf_staging(&mut self) {
        for s in self.pf_stg_to_release.drain(..) {
            self.pf_stg_busy[s] = false;
        }
    }

    /// Release dGPU staging index associated with `slot` (no-op on UMA).
    #[inline]
    fn release_pf_slot_staging(&mut self, slot: usize) {
        let s = self.slot_to_pf_stg[slot];
        if s != u16::MAX {
            self.slot_to_pf_stg[slot] = u16::MAX;
            self.pf_stg_busy[s as usize] = false;
        }
    }

    /// Return a dGPU T2-sourced prefetch sitting in `prefetch_staging` back to T2 before cancelling.
    fn return_t2_pf_staging(&self, slot: usize) {
        let s = self.slot_to_pf_stg[slot];
        if s != u16::MAX
            && let Some(ref t2) = self.ram_tier
            && let Some(key) = self.cache.slot_key(slot)
        {
            let len = self.payload_len_for_key(key);
            let freq = self.cache.freq_estimate(key);
            let src = unsafe {
                std::slice::from_raw_parts(
                    self.prefetch_staging
                        .mapped
                        .add((s as usize) * self.slot_stride),
                    len,
                )
            };
            let _ = t2.demote(key, src, freq);
        }
    }

    /// Cancel and wait for ALL in-flight prefetches (safe before `reset()`, `Drop`, or capacity recovery).
    fn cancel_all_prefetches(&mut self) {
        if self.prefetch_pool.is_some() {
            let drained: Vec<(usize, usize, u32)> = self.active_pf_slots.drain(..).collect();
            for (slot, _, _) in drained {
                let from_t2 = self.slot_pf_from_t2[slot];
                self.slot_pf_from_t2[slot] = false;
                let was_queued = if !from_t2 {
                    let pool = self.prefetch_pool.as_ref().unwrap();
                    let q = pool.cancel_slot(slot);
                    if !q {
                        let _ = pool.cancel_and_wait(slot);
                    }
                    q
                } else {
                    false
                };
                self.slot_pending_demote[slot] = None;
                if from_t2 {
                    self.return_t2_pf_staging(slot);
                }
                if was_queued {
                    self.cache.prefetch_cancel_queued(slot);
                    self.les_stats.cancelled_stale += 1;
                } else {
                    self.cache.prefetch_cancel(slot);
                }
                self.release_pf_slot_staging(slot);
            }
            if let Some(pool) = &self.prefetch_pool {
                pool.drain_all();
            }
        }
        self.cache.retire_all_predicted();
        if let Some(ref t2) = self.ram_tier {
            t2.retire_all_predicted();
        }
        self.last_la_submit = None;
        self.in_flight_demotes.clear();
        self.release_pf_staging();
    }

    /// LES Rule 1 (start-of-layer prefetch hygiene, **100% non-blocking**):
    /// - Updates the measured layer compute window EMA if we submitted prefetches for `layer`.
    /// - Cancels **queued** prefetches for stale predictions (`target_layer < layer`, or
    ///   `target_layer == layer` and `eid` not in `picked_eids`) so they never occupy the single
    ///   flash queue; never blocks on a stale prefetch that is already `Running`.
    /// - For experts `layer` **did** pick whose prefetch is still **queued** (not started), cancels
    ///   it immediately so `plan_single`/`plan_grouped` serves it as a prioritized demand read!
    /// - Reaps already-`Ready` UMA prefetches into `SlotState::Ready` (0 wait) while keeping
    ///   future-layer (`target_layer > layer`) warm-up prefetches alive and protected.
    fn prepare_layer_prefetches(&mut self, layer: usize, picked_eids: &[u32]) {
        if let Some((tgt, t0)) = self.last_la_submit
            && tgt == layer
        {
            self.gate.record_window_us(t0.elapsed().as_secs_f64() * 1e6);
            self.last_la_submit = None;
        }
        if self.active_pf_slots.is_empty() || self.prefetch_pool.is_none() {
            return;
        }
        let is_uma = self.vk.is_uma;
        let mut i = 0usize;
        while i < self.active_pf_slots.len() {
            let (slot, target_layer, eid) = self.active_pf_slots[i];
            if target_layer > layer {
                // Future-layer prefetch (e.g. post-prefill warm-up): reap completed UMA slots
                // into Ready (preserving their prediction protection!) and leave queued/running alone.
                if is_uma {
                    let st = self.prefetch_pool.as_ref().unwrap().try_ready(slot);
                    match st {
                        PrefetchStatus::Ready => {
                            self.cache.prefetch_complete(slot);
                            self.active_pf_slots.swap_remove(i);
                            continue;
                        }
                        PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                            self.cache.prefetch_cancel(slot);
                            self.active_pf_slots.swap_remove(i);
                            continue;
                        }
                        PrefetchStatus::Idle => {
                            self.active_pf_slots.swap_remove(i);
                            continue;
                        }
                        PrefetchStatus::InFlight => {}
                    }
                }
                i += 1;
                continue;
            }

            let is_picked = target_layer == layer && picked_eids.contains(&eid);
            let from_t2 = self.slot_pf_from_t2[slot];

            if !is_picked {
                // Stale prediction for `target_layer <= layer`: cancel if queued, reap if done,
                // NEVER block if already Running on the I/O thread!
                if from_t2 {
                    self.slot_pf_from_t2[slot] = false;
                    self.return_t2_pf_staging(slot);
                    self.cache.prefetch_cancel(slot);
                    self.release_pf_slot_staging(slot);
                    self.active_pf_slots.swap_remove(i);
                    continue;
                }
                let pool = self.prefetch_pool.as_ref().unwrap();
                if pool.cancel_slot(slot) {
                    self.cache.prefetch_cancel_queued(slot);
                    self.release_pf_slot_staging(slot);
                    self.les_stats.cancelled_stale += 1;
                    self.active_pf_slots.swap_remove(i);
                    continue;
                }
                match pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        if is_uma {
                            self.cache.prefetch_complete(slot);
                        } else {
                            self.cache.prefetch_cancel(slot);
                            self.release_pf_slot_staging(slot);
                        }
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                        self.cache.prefetch_cancel(slot);
                        self.release_pf_slot_staging(slot);
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::Idle => {
                        self.release_pf_slot_staging(slot);
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::InFlight => {
                        // Actively running on I/O thread: do NOT block; reap on a later layer.
                        i += 1;
                        continue;
                    }
                }
            } else {
                // Needed by `layer`!
                if from_t2 {
                    i += 1;
                    continue;
                }
                let pool = self.prefetch_pool.as_ref().unwrap();
                match pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        if is_uma {
                            // Promote to zero-wait Hit before plan_single/plan_grouped!
                            self.cache.prefetch_complete(slot);
                            self.active_pf_slots.swap_remove(i);
                            continue;
                        }
                        // On dGPU, keep as PrefetchPending so finish_pending_slot schedules staging->slab copy (0 wait).
                        i += 1;
                        continue;
                    }
                    PrefetchStatus::InFlight => {
                        // If still queued (not started), cancel immediately and serve as a
                        // prioritized demand read (jumps ahead on I/O thread)!
                        if pool.cancel_slot(slot) {
                            self.cache.prefetch_cancel_queued(slot);
                            self.release_pf_slot_staging(slot);
                            self.les_stats.cancelled_for_demand += 1;
                            self.active_pf_slots.swap_remove(i);
                            continue;
                        }
                        // Actively running right now: keep as PrefetchPending so finish_pending_slot
                        // waits ONLY for this single slot!
                        i += 1;
                        continue;
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) | PrefetchStatus::Idle => {
                        self.cache.prefetch_cancel_queued(slot);
                        self.release_pf_slot_staging(slot);
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                }
            }
        }
    }

    /// Release remaining T1 and T2 prediction protections for `layer` once `layer` has planned.
    #[inline]
    fn retire_layer_predictions(&mut self, layer: usize) {
        let _ = self.cache.retire_predicted_for_layer(layer);
        if let Some(ref t2) = self.ram_tier {
            let _ = t2.retire_predicted_for_layer(layer);
        }
    }

    /// Non-blocking harvest of finished or queued-stale prefetches from layers `<= cur_layer`.
    /// Never calls `cancel_and_wait`: any stale prefetch currently `Running` on the I/O thread
    /// finishes asynchronously and is reaped on a subsequent layer.
    fn retire_stale_prefetches(&mut self, cur_layer: usize) {
        if self.active_pf_slots.is_empty() || self.prefetch_pool.is_none() {
            return;
        }
        let is_uma = self.vk.is_uma;
        let mut i = 0usize;
        while i < self.active_pf_slots.len() {
            let (slot, target_layer, _) = self.active_pf_slots[i];
            if is_uma {
                let st = self.prefetch_pool.as_ref().unwrap().try_ready(slot);
                match st {
                    PrefetchStatus::Ready => {
                        self.cache.prefetch_complete(slot);
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                        self.cache.prefetch_cancel(slot);
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::InFlight => {
                        if target_layer <= cur_layer
                            && self.prefetch_pool.as_ref().unwrap().cancel_slot(slot)
                        {
                            self.cache.prefetch_cancel_queued(slot);
                            self.les_stats.cancelled_stale += 1;
                            self.active_pf_slots.swap_remove(i);
                            continue;
                        }
                    }
                    PrefetchStatus::Idle => {
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                }
            } else if target_layer <= cur_layer {
                let from_t2 = self.slot_pf_from_t2[slot];
                if from_t2 {
                    self.slot_pf_from_t2[slot] = false;
                    self.return_t2_pf_staging(slot);
                    self.cache.prefetch_cancel(slot);
                    self.release_pf_slot_staging(slot);
                    self.active_pf_slots.swap_remove(i);
                    continue;
                }
                let pool = self.prefetch_pool.as_ref().unwrap();
                if pool.cancel_slot(slot) {
                    self.cache.prefetch_cancel_queued(slot);
                    self.release_pf_slot_staging(slot);
                    self.les_stats.cancelled_stale += 1;
                    self.active_pf_slots.swap_remove(i);
                    continue;
                }
                match pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        self.cache.prefetch_cancel(slot);
                        self.release_pf_slot_staging(slot);
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) | PrefetchStatus::Idle => {
                        self.cache.prefetch_cancel(slot);
                        self.release_pf_slot_staging(slot);
                        self.active_pf_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::InFlight => {
                        // Actively running on I/O thread: never block the main thread!
                    }
                }
            }
            i += 1;
        }
    }

    /// Submit a single non-resident flash prefetch for `(target_layer, eid_u32)`.
    /// Returns `true` if queued to `PrefetchPool`, `false` if slot/staging/src unavailable.
    fn submit_one_flash_prefetch(
        &mut self,
        weights: &WeightSource,
        target_layer: usize,
        en: &ExpertNames,
        eid_u32: u32,
    ) -> bool {
        let is_uma = self.vk.is_uma;
        let eid = eid_u32 as usize;

        // On dGPU, ensure a host-visible prefetch staging slot is free before reserving.
        let stg_idx = if !is_uma {
            match self.pf_stg_busy.iter().position(|&b| !b) {
                Some(idx) => idx,
                None => return false,
            }
        } else {
            0
        };

        let Some((slot, ev_opt)) = self
            .cache
            .prefetch_reserve_with_eviction(target_layer, eid_u32)
        else {
            return false;
        };
        let (slab_idx, byte_off) = self.slot_locs[slot];
        let dst = if is_uma {
            unsafe { self.slabs[slab_idx].mapped.add(byte_off) }
        } else {
            unsafe { self.prefetch_staging.mapped.add(stg_idx * self.slot_stride) }
        };

        // Demote any displaced T1 victim to T2 before overwriting (UMA directly; dGPU deferred).
        if let Some(ref t2) = self.ram_tier {
            if is_uma {
                if let Some(ev) = ev_opt {
                    let old_len = self.payload_len_for_key(ev.key);
                    let slot_buf = unsafe { std::slice::from_raw_parts(dst, old_len) };
                    let _ = t2.demote(ev.key, slot_buf, ev.freq);
                }
            } else if let Some(ev) = ev_opt {
                self.slot_pending_demote[slot] = Some((ev.key, ev.freq));
            }
        }

        let (src, job_len) = if let Some(ref df) = self.direct_file
            && en.is_aegon()
            && let Ok(loc) = Self::expert_aegon_loc(weights, target_layer, eid)
            && loc.aligned_4k
        {
            (
                PrefetchSrc::DirectRead {
                    file: df.clone(),
                    offset: loc.file_offset,
                    payload_len: loc.payload_len,
                    padded_len: loc.padded_len,
                },
                self.slot_stride,
            )
        } else {
            let Ok(exp_src) = Self::expert_src(weights, target_layer, en, eid) else {
                self.cache.prefetch_cancel_queued(slot);
                return false;
            };
            let src = if exp_src.is_contiguous {
                PrefetchSrc::Mmap {
                    ptr: exp_src.g_src,
                    len: exp_src.total_len,
                }
            } else {
                PrefetchSrc::MmapSegments {
                    segments: [
                        (exp_src.g_src, exp_src.g_len),
                        (exp_src.u_src, exp_src.u_len),
                        (exp_src.d_src, exp_src.d_len),
                    ],
                    count: 3,
                }
            };
            (src, exp_src.total_len)
        };
        let job = PrefetchJob {
            slot,
            src,
            dst,
            len: job_len,
        };
        let submitted = unsafe { self.prefetch_pool.as_ref().unwrap().submit(job) };
        if submitted.is_ok() {
            if !is_uma {
                self.pf_stg_busy[stg_idx] = true;
                self.slot_to_pf_stg[slot] = stg_idx as u16;
            }
            self.active_pf_slots.push((slot, target_layer, eid_u32));
            true
        } else {
            self.cache.prefetch_cancel_queued(slot);
            false
        }
    }

    /// Submit confidence-gated `L+1` async prefetches (LES Rules 2 & 3).
    /// - Experts already in T1 or T2 cost 0 flash I/O and are simply protected from eviction.
    /// - Non-resident experts are gated by `prob * p_lands >= min_expected_prob` and `max_per_layer`.
    /// Must be called AFTER `vk.submit_async()` of layer `L`'s final batch (while layer `L` slots
    /// remain pinned under `current_epoch`, guaranteeing zero clobbering of in-use GPU slots!).
    fn submit_lookahead_prefetches(
        &mut self,
        weights: &WeightSource,
        target_layer: usize,
        en: &ExpertNames,
        predicted_eids: &[u32],
        predicted_probs: &[f32],
    ) {
        if !self.lookahead || self.prefetch_pool.is_none() {
            return;
        }
        let (ema_read_us, io_depth_base) = {
            let pool = self.prefetch_pool.as_ref().unwrap();
            (pool.ema_read_us(), pool.pending_io_depth())
        };
        let window_us = self.gate.layer_window_us();
        let mut submitted_here = 0usize;

        for (&eid_u32, &prob) in predicted_eids.iter().zip(predicted_probs.iter()) {
            // 1. Already in T1: protect from eviction at 0 I/O cost.
            if self.cache.peek(target_layer, eid_u32).is_some() {
                let _ = self.cache.protect_predicted(target_layer, eid_u32);
                self.les_stats.resident_protected += 1;
                continue;
            }
            // 2. Already in T2: protect in T2 at 0 flash I/O / 0 T1 eviction cost!
            if let Some(ref t2) = self.ram_tier
                && t2.contains_and_protect(ExpertKey::new(target_layer, eid_u32))
            {
                self.les_stats.resident_protected += 1;
                continue;
            }
            // 3. Needs flash read: apply confidence × timing gate.
            if !self.gate.should_prefetch_flash(
                prob,
                ema_read_us,
                io_depth_base + submitted_here,
                window_us,
                submitted_here,
            ) {
                self.les_stats.gated_out += 1;
                continue;
            }
            if self.submit_one_flash_prefetch(weights, target_layer, en, eid_u32) {
                submitted_here += 1;
                self.les_stats.submitted += 1;
            }
        }

        let t2_prot = self
            .ram_tier
            .as_ref()
            .map(|t| t.pred_protected_count())
            .unwrap_or(0);
        self.les_stats
            .observe_protected(self.cache.pred_protected_count(), t2_prot);
        self.last_la_submit = Some((target_layer, std::time::Instant::now()));
    }

    /// LES Rule 4 (prediction-guided warm-up at the end of prefill):
    /// Uses the last prefill token's per-layer router probabilities to protect already-resident
    /// experts and queue top non-resident experts (layer 0 first, within the gate) so decode
    /// token 1 does not start cold. 100% lossless: only affects what is cached.
    fn submit_warmup_prefetches(
        &mut self,
        weights: &WeightSource,
        expert_names: &[ExpertNames],
        per_layer_preds: &[Vec<(u32, f32)>],
    ) {
        if !self.lookahead || self.prefetch_pool.is_none() || per_layer_preds.is_empty() {
            return;
        }
        // Clear any leftover prefill protections and cancel queued prefill prefetches (non-blocking).
        self.cache.retire_all_predicted();
        if let Some(ref t2) = self.ram_tier {
            t2.retire_all_predicted();
        }
        self.retire_stale_prefetches(usize::MAX);
        self.last_la_submit = None;

        // First protect top already-resident T1/T2 experts across early layers.
        let per_layer_prot_cap = self.gate.cfg.warmup_max_per_layer.max(2);
        for (layer, preds) in per_layer_preds.iter().enumerate() {
            let mut protected_in_layer = 0usize;
            for &(eid, _prob) in preds {
                if protected_in_layer >= per_layer_prot_cap {
                    break;
                }
                if self.cache.peek(layer, eid).is_some() {
                    if self.cache.protect_predicted(layer, eid) {
                        self.les_stats.resident_protected += 1;
                        protected_in_layer += 1;
                    }
                } else if let Some(ref t2) = self.ram_tier
                    && t2.contains_and_protect(ExpertKey::new(layer, eid))
                {
                    self.les_stats.resident_protected += 1;
                    protected_in_layer += 1;
                }
            }
        }

        // Plan flash warm-up prefetches in layer order 0, 1, 2, ... within gate & staging budget.
        let max_flash = if self.vk.is_uma {
            self.gate.cfg.warmup_max_total
        } else {
            let free_stg = self.pf_stg_busy.iter().filter(|&&b| !b).count();
            free_stg
                .min(VK_PREFETCH_STG_SLOTS / 2)
                .min(self.gate.cfg.warmup_max_total)
        };
        let (ema_read_us, io_depth) = {
            let pool = self.prefetch_pool.as_ref().unwrap();
            (pool.ema_read_us(), pool.pending_io_depth())
        };
        let cache_ref = &self.cache;
        let t2_ref = self.ram_tier.as_deref();
        let candidates = plan_prefill_warmup(
            per_layer_preds,
            &self.gate,
            ema_read_us,
            io_depth,
            max_flash,
            |l, e| {
                cache_ref.peek(l, e).is_some()
                    || t2_ref.is_some_and(|t2| t2.contains(ExpertKey::new(l, e)))
            },
        );

        for cand in candidates {
            if let Some(en) = expert_names.get(cand.layer)
                && self.submit_one_flash_prefetch(weights, cand.layer, en, cand.expert)
            {
                self.les_stats.warmup_submitted += 1;
                self.les_stats.submitted += 1;
            }
        }
        let t2_prot = self
            .ram_tier
            .as_ref()
            .map(|t| t.pred_protected_count())
            .unwrap_or(0);
        self.les_stats
            .observe_protected(self.cache.pred_protected_count(), t2_prot);
    }

    /// Complete a demanded `PrefetchPending(slot)` according to the ownership handoff protocol:
    /// waits ONLY for this single slot (timing any actual main-thread wait) -> on `Ready`,
    /// schedules dGPU staging copy (if `!is_uma`), on `Cancelled`/`Failed`, tries T2 then fills
    /// synchronously -> `cache.prefetch_complete(slot)`.
    fn finish_pending_slot(
        &mut self,
        weights: &WeightSource,
        layer: usize,
        en: &ExpertNames,
        info: PendingSlotInfo,
        pf_stg_copies: &mut Vec<StagingCopy>,
    ) -> Result<(), String> {
        let from_t2 = self.slot_pf_from_t2[info.slot];
        self.slot_pf_from_t2[info.slot] = false;
        let outcome = if from_t2 {
            PrefetchOutcome::Ready
        } else if let Some(pool) = &self.prefetch_pool {
            match pool.try_ready(info.slot) {
                PrefetchStatus::Ready => PrefetchOutcome::Ready,
                PrefetchStatus::InFlight => {
                    let t_wait = std::time::Instant::now();
                    let out = pool.wait_slot(info.slot);
                    self.les_stats.wait_ns += t_wait.elapsed().as_nanos() as u64;
                    self.les_stats.wait_events += 1;
                    out
                }
                _ => pool.wait_slot(info.slot),
            }
        } else {
            PrefetchOutcome::Cancelled
        };
        if let Some(pos) = self
            .active_pf_slots
            .iter()
            .position(|&(s, _, _)| s == info.slot)
        {
            self.active_pf_slots.swap_remove(pos);
        }
        let is_uma = self.vk.is_uma;
        let stg_slot = if !is_uma {
            let s = self.slot_to_pf_stg[info.slot];
            self.slot_to_pf_stg[info.slot] = u16::MAX;
            if s != u16::MAX {
                Some(s as usize)
            } else {
                None
            }
        } else {
            None
        };

        let copy_len = Self::expert_payload_len(weights, layer, en, info.eid)?;
        if outcome == PrefetchOutcome::Ready {
            if let Some(s) = stg_slot {
                pf_stg_copies.push(StagingCopy {
                    src_off: s * self.slot_stride,
                    dst_slab: info.slab_idx,
                    dst_off: info.byte_off,
                    len: copy_len,
                    slot: info.slot,
                });
                self.pf_stg_to_release.push(s);
            }
        } else {
            // Fallback synchronous copy if prefetch was cancelled or failed.
            let dst = if is_uma {
                unsafe { self.slabs[info.slab_idx].mapped.add(info.byte_off) }
            } else if let Some(s) = stg_slot {
                pf_stg_copies.push(StagingCopy {
                    src_off: s * self.slot_stride,
                    dst_slab: info.slab_idx,
                    dst_off: info.byte_off,
                    len: copy_len,
                    slot: info.slot,
                });
                self.pf_stg_to_release.push(s);
                unsafe { self.prefetch_staging.mapped.add(s * self.slot_stride) }
            } else {
                return Err(format!(
                    "dGPU prefetch pending slot {} missing staging slot",
                    info.slot
                ));
            };
            let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst, copy_len) };
            let t2_hit = try_promote_from_ram_tier(
                self.ram_tier.as_deref(),
                ExpertKey::new(layer, info.eid as u32),
                dst_slice,
                false,
            );
            if !t2_hit {
                self.les_stats.demand_flash_reads += 1;
                if let (Some(df), Some(pool)) = (&self.direct_file, &self.prefetch_pool)
                    && en.is_aegon()
                    && let Ok(loc) = Self::expert_aegon_loc(weights, layer, info.eid)
                    && loc.aligned_4k
                {
                    unsafe {
                        pool.read_demand(DirectReadReq {
                            file: df.clone(),
                            offset: loc.file_offset,
                            payload_len: loc.payload_len,
                            padded_len: loc.padded_len,
                            dst,
                            dst_cap: self.slot_stride,
                        })
                    }
                    .map_err(|e| format!("direct demand fallback read failed: {e}"))?;
                } else {
                    let exp_src = Self::expert_src(weights, layer, en, info.eid)?;
                    unsafe {
                        if exp_src.is_contiguous {
                            ptr::copy_nonoverlapping(
                                exp_src.g_src as *const u8,
                                dst,
                                exp_src.total_len,
                            );
                        } else {
                            ptr::copy_nonoverlapping(
                                exp_src.g_src as *const u8,
                                dst,
                                exp_src.g_len,
                            );
                            ptr::copy_nonoverlapping(
                                exp_src.u_src as *const u8,
                                dst.add(exp_src.g_len),
                                exp_src.u_len,
                            );
                            ptr::copy_nonoverlapping(
                                exp_src.d_src as *const u8,
                                dst.add(exp_src.g_len + exp_src.u_len),
                                exp_src.d_len,
                            );
                        }
                    }
                }
            }
        }
        self.cache.prefetch_complete(info.slot);
        Ok(())
    }

    /// Phase 1 (< 2 us, zero blocking I/O): resolve top-k experts through `ExpertCache::plan_single`.
    /// Promotes already-ready UMA prefetches and UMA T2 hits directly to hits; on dGPU fills
    /// staging directly on T2 hits; collects in-flight `PrefetchPending` slots into `out_pending`
    /// and flash misses into `miss_jobs` so GPU Batch A overlaps with both!
    fn plan_resolve(
        &mut self,
        weights: &WeightSource,
        layer: usize,
        en: &ExpertNames,
        selected: &[(usize, f32)],
        out_locs: &mut [(usize, usize)],
        out_copies: &mut Vec<StagingCopy>,
        out_pending: &mut Vec<PendingSlotInfo>,
    ) -> Result<(u16, [MissJob; 16], usize), String> {
        let top_k = selected.len();
        let mut eids = [0u32; 16];
        for (k, &(eid, _)) in selected.iter().enumerate() {
            eids[k] = eid as u32;
        }
        // Start-of-layer LES prefetch hygiene: cancel queued stale & queued-demanded prefetches
        // before planning so demand reads jump ahead on the single I/O thread!
        self.prepare_layer_prefetches(layer, &eids[..top_k]);
        let mut decisions = [SlotDecision::Hit(0); 16];
        if let Err(CacheError::InsufficientCapacity { .. }) =
            self.cache.plan_single(layer, &eids[..top_k], &mut decisions[..top_k])
        {
            self.cancel_all_prefetches();
            self.cache
                .plan_single(layer, &eids[..top_k], &mut decisions[..top_k])
                .map_err(|e| format!("ExpertCache::plan_single failed: {e:?}"))?;
        }
        self.retire_layer_predictions(layer);

        let is_uma = self.vk.is_uma;
        let mut uma_filled_from_t2 = [false; 16];
        if self.ram_tier.is_some() {
            if is_uma {
                let mut miss_list: Vec<(usize, usize, u32)> = Vec::with_capacity(top_k);
                for k in 0..top_k {
                    if let SlotDecision::Miss(slot) = decisions[k] {
                        miss_list.push((k, slot, eids[k]));
                    }
                }
                if !miss_list.is_empty() {
                    let evictions = self.cache.last_evictions();
                    self.resolve_uma_misses_against_t2(
                        layer,
                        &miss_list,
                        evictions,
                        &mut uma_filled_from_t2[..top_k],
                    );
                }
            } else {
                for &ev in self.cache.last_evictions() {
                    self.slot_pending_demote[ev.slot] = Some((ev.key, ev.freq));
                }
            }
        }

        out_copies.clear();
        out_pending.clear();
        let mut hit_mask = 0u16;
        let mut jobs = [MissJob {
            dst: 0,
            src: ExpertSrc::ZERO,
            file_offset: 0,
            payload_len: 0,
            padded_len: 0,
            aligned_4k: false,
        }; 16];
        let mut n_jobs = 0usize;
        let mut stg_slot = 0usize;

        for k in 0..top_k {
            let eid = selected[k].0;
            match decisions[k] {
                SlotDecision::Hit(slot) => {
                    out_locs[k] = self.slot_locs[slot];
                    hit_mask |= 1u16 << k;
                }
                SlotDecision::PrefetchPending(slot) => {
                    let (slab_idx, byte_off) = self.slot_locs[slot];
                    out_locs[k] = (slab_idx, byte_off);
                    // On UMA, if the async prefetch already finished, promote straight to a zero-wait hit!
                    let instant_uma_ready = is_uma
                        && self
                            .prefetch_pool
                            .as_ref()
                            .map(|p| p.try_ready(slot) == PrefetchStatus::Ready)
                            .unwrap_or(false);
                    if instant_uma_ready {
                        if let Some(pos) = self.active_pf_slots.iter().position(|&(s, _, _)| s == slot)
                        {
                            self.active_pf_slots.swap_remove(pos);
                        }
                        self.cache.prefetch_complete(slot);
                        hit_mask |= 1u16 << k;
                    } else if !out_pending.iter().any(|p| p.slot == slot) {
                        out_pending.push(PendingSlotInfo {
                            slot,
                            eid,
                            slab_idx,
                            byte_off,
                        });
                    }
                }
                SlotDecision::DuplicateMiss(slot) => {
                    out_locs[k] = self.slot_locs[slot];
                }
                SlotDecision::Miss(slot) => {
                    let (dst_slab, dst_off) = self.slot_locs[slot];
                    out_locs[k] = (dst_slab, dst_off);
                    if is_uma && uma_filled_from_t2[k] {
                        // Already copied from T2 into mapped UMA slab: zero flash I/O, ready for Batch A!
                        hit_mask |= 1u16 << k;
                        continue;
                    }
                    let exp_len = Self::expert_payload_len(weights, layer, en, eid)?;
                    let write_ptr = if is_uma {
                        unsafe { self.slabs[dst_slab].mapped.add(dst_off) }
                    } else {
                        let soff = stg_slot * self.slot_stride;
                        stg_slot += 1;
                        out_copies.push(StagingCopy {
                            src_off: soff,
                            dst_slab,
                            dst_off,
                            len: exp_len,
                            slot,
                        });
                        unsafe { self.staging.mapped.add(soff) }
                    };
                    if !is_uma && self.ram_tier.is_some() {
                        let dst_slice =
                            unsafe { std::slice::from_raw_parts_mut(write_ptr, exp_len) };
                        if try_promote_from_ram_tier(
                            self.ram_tier.as_deref(),
                            ExpertKey::new(layer, eid as u32),
                            dst_slice,
                            false,
                        ) {
                            // Filled into staging from T2: GPU copies staging -> slab, zero flash I/O!
                            continue;
                        }
                    }
                    let job = if self.direct_file.is_some()
                        && en.is_aegon()
                        && let Ok(loc) = Self::expert_aegon_loc(weights, layer, eid)
                        && loc.aligned_4k
                    {
                        MissJob {
                            dst: write_ptr as usize,
                            src: ExpertSrc::ZERO,
                            file_offset: loc.file_offset,
                            payload_len: loc.payload_len,
                            padded_len: loc.padded_len,
                            aligned_4k: true,
                        }
                    } else {
                        let exp_src = Self::expert_src(weights, layer, en, eid)?;
                        MissJob {
                            dst: write_ptr as usize,
                            src: exp_src,
                            file_offset: 0,
                            payload_len: 0,
                            padded_len: 0,
                            aligned_4k: false,
                        }
                    };
                    jobs[n_jobs] = job;
                    n_jobs += 1;
                }
            }
        }
        Ok((hit_mask, jobs, n_jobs))
    }

    /// Resolve a wave of grouped batch assignments through `ExpertCache::plan_grouped`.
    fn plan_grouped_wave(
        &mut self,
        layer: usize,
        assignments: &[ExpertAssignment],
        plan: &mut GroupedPlan,
    ) -> Result<(), String> {
        if let Err(CacheError::InsufficientCapacity { .. }) =
            self.cache.plan_grouped(layer, assignments, plan)
        {
            self.cancel_all_prefetches();
            self.cache
                .plan_grouped(layer, assignments, plan)
                .map_err(|e| format!("ExpertCache::plan_grouped failed: {e:?}"))?;
        }
        if self.ram_tier.is_some() {
            if self.vk.is_uma {
                let mut miss_list: Vec<(usize, usize, u32)> =
                    Vec::with_capacity(plan.miss_groups.len());
                for (mi, &gi) in plan.miss_groups.iter().enumerate() {
                    let grp = &plan.groups[gi];
                    miss_list.push((mi, grp.slot, grp.expert));
                }
                if !miss_list.is_empty() {
                    let mut filled = vec![false; miss_list.len()];
                    let evictions = self.cache.last_evictions();
                    self.resolve_uma_misses_against_t2(
                        layer,
                        &miss_list,
                        evictions,
                        &mut filled,
                    );
                    for (mi, &(_, slot, _)) in miss_list.iter().enumerate() {
                        self.slot_uma_t2_filled[slot] = filled[mi];
                    }
                }
            } else {
                for &ev in self.cache.last_evictions() {
                    self.slot_pending_demote[ev.slot] = Some((ev.key, ev.freq));
                }
            }
        }
        Ok(())
    }

    /// Build CPU `MissJob`s and dGPU `stg_copies` for a chunk of missed groups (`<= miss_chunk_cap`)
    /// using ping-pong staging bank `bank` (`0` or `1`, unused on UMA).
    fn prepare_grouped_miss_chunk(
        &mut self,
        weights: &WeightSource,
        layer: usize,
        en: &ExpertNames,
        plan: &GroupedPlan,
        miss_group_indices: &[usize],
        bank: usize,
        out_jobs: &mut Vec<MissJob>,
        out_copies: &mut Vec<StagingCopy>,
    ) -> Result<(), String> {
        out_jobs.clear();
        out_copies.clear();
        let bank_slot_base = (bank & 1) * self.miss_chunk_cap;
        for (slot_i, &gi) in miss_group_indices.iter().enumerate() {
            let grp = &plan.groups[gi];
            let eid = grp.expert as usize;
            let (dst_slab, dst_off) = self.slot_locs[grp.slot];
            if self.vk.is_uma && self.slot_uma_t2_filled[grp.slot] {
                self.slot_uma_t2_filled[grp.slot] = false;
                continue;
            }
            let exp_len = Self::expert_payload_len(weights, layer, en, eid)?;
            let dst = if self.vk.is_uma {
                unsafe { self.slabs[dst_slab].mapped.add(dst_off) as usize }
            } else {
                let soff = (bank_slot_base + slot_i) * self.slot_stride;
                out_copies.push(StagingCopy {
                    src_off: soff,
                    dst_slab,
                    dst_off,
                    len: exp_len,
                    slot: grp.slot,
                });
                unsafe { self.staging.mapped.add(soff) as usize }
            };
            if !self.vk.is_uma && self.ram_tier.is_some() {
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, exp_len) };
                if try_promote_from_ram_tier(
                    self.ram_tier.as_deref(),
                    ExpertKey::new(layer, grp.expert),
                    dst_slice,
                    false,
                ) {
                    continue;
                }
            }
            let job = if self.direct_file.is_some()
                && en.is_aegon()
                && let Ok(loc) = Self::expert_aegon_loc(weights, layer, eid)
                && loc.aligned_4k
            {
                MissJob {
                    dst,
                    src: ExpertSrc::ZERO,
                    file_offset: loc.file_offset,
                    payload_len: loc.payload_len,
                    padded_len: loc.padded_len,
                    aligned_4k: true,
                }
            } else {
                let exp_src = Self::expert_src(weights, layer, en, eid)?;
                MissJob {
                    dst,
                    src: exp_src,
                    file_offset: 0,
                    payload_len: 0,
                    padded_len: 0,
                    aligned_4k: false,
                }
            };
            out_jobs.push(job);
        }
        Ok(())
    }

    /// Phase 2 (runs in parallel with GPU Batch A!):
    /// - Aligned `.aegon` with direct I/O enabled: routes all demand misses through the ONE
    ///   dedicated big-core `O_DIRECT` thread (priority over queued `L+1` prefetches).
    /// - Legacy unaligned `.aegon` / GGUF / `AEGON_MOE_DIRECT_IO=0`: exact existing `MADV_WILLNEED`
    ///   + multi-threaded `CpuPool` mmap copy.
    fn execute_miss_jobs(&mut self, pool: &CpuPool, jobs: &[MissJob]) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        self.les_stats.demand_flash_reads += jobs.len() as u64;
        if let (Some(df), Some(dio_pool)) = (&self.direct_file, &self.prefetch_pool)
            && jobs.iter().all(|j| j.aligned_4k)
        {
            let mut reqs = Vec::with_capacity(jobs.len());
            for j in jobs {
                reqs.push(DirectReadReq {
                    file: df.clone(),
                    offset: j.file_offset,
                    payload_len: j.payload_len,
                    padded_len: j.padded_len,
                    dst: j.dst as *mut u8,
                    dst_cap: self.slot_stride,
                });
            }
            return unsafe { dio_pool.read_demand_batch(reqs) }
                .map_err(|e| format!("direct demand miss batch failed: {e}"));
        }
        struct CopyCtx<'a> {
            jobs: &'a [MissJob],
        }
        fn copy_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
            let c = unsafe { &*(ctx_ptr as *const CopyCtx<'_>) };
            let mut i = tid;
            while i < c.jobs.len() {
                let j = c.jobs[i];
                let dst = j.dst as *mut u8;
                let s = j.src;
                if s.is_contiguous {
                    madvise_willneed(s.g_src as *const u8, s.total_len);
                    unsafe {
                        ptr::copy_nonoverlapping(s.g_src as *const u8, dst, s.total_len);
                    }
                } else {
                    madvise_willneed(s.g_src as *const u8, s.g_len);
                    madvise_willneed(s.u_src as *const u8, s.u_len);
                    madvise_willneed(s.d_src as *const u8, s.d_len);
                    unsafe {
                        ptr::copy_nonoverlapping(s.g_src as *const u8, dst, s.g_len);
                        ptr::copy_nonoverlapping(s.u_src as *const u8, dst.add(s.g_len), s.u_len);
                        ptr::copy_nonoverlapping(
                            s.d_src as *const u8,
                            dst.add(s.g_len + s.u_len),
                            s.d_len,
                        );
                    }
                }
                i += n_thr;
            }
        }
        let ctx = CopyCtx { jobs };
        if jobs.len() == 1 || pool.num_threads() <= 1 {
            copy_worker(0, 1, (&ctx as *const CopyCtx<'_>) as usize);
        } else {
            pool.dispatch(&ctx, copy_worker);
        }
        Ok(())
    }
}

impl Drop for VkExpertCache {
    fn drop(&mut self) {
        // Step 5 of handoff protocol: stop/drain all prefetch workers BEFORE freeing slabs/staging!
        if let Some(pool) = &self.prefetch_pool {
            pool.drain_all();
        }
        self.prefetch_pool = None;
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        let st = std::mem::replace(
            &mut self.staging,
            VkBuf {
                buffer: 0,
                memory: 0,
                size: 0,
                mapped: ptr::null_mut(),
            },
        );
        if st.buffer != 0 {
            self.vk.free_buffer(st);
        }
        let ps = std::mem::replace(
            &mut self.prefetch_staging,
            VkBuf {
                buffer: 0,
                memory: 0,
                size: 0,
                mapped: ptr::null_mut(),
            },
        );
        if ps.buffer != 0 {
            self.vk.free_buffer(ps);
        }
        let ds = std::mem::replace(
            &mut self.demote_staging,
            VkBuf {
                buffer: 0,
                memory: 0,
                size: 0,
                mapped: ptr::null_mut(),
            },
        );
        if ds.buffer != 0 {
            self.vk.free_buffer(ds);
        }
    }
}

pub struct Qwen4MoeVulkanModel {
    pub weights: WeightSource,
    pub cfg: Qwen4MoeConfig,
    pub tokenizer: AegonTokenizer,
    pub vk: Arc<VkContext>,
    slabs: Vec<VkBuf>,
    layers: Vec<VkQwen4Layer>,
    routers_f32: Vec<Vec<f32>>, // RAM-resident F32 router matrices [num_experts * hidden_size] for L+1 lookahead
    expert_names: Vec<ExpertNames>,
    expert_layouts: [ExpertFormatLayout; 4],
    max_expert_bytes: usize,
    ple_weights: Vec<Option<PleLayerWeights>>,
    lm_slab: VkBuf,
    output_hc_norm_f32: u32,
    output_hc_down: MatSlice,
    output_hc_up: MatSlice,
    lm_chunks: Vec<MixedLmHeadChunk>,
    state_total_f32: usize,
    num_full_attn: usize,
    max_ctx: usize,
    mem_at_load: Option<(u64, u64)>,
}

unsafe impl Send for Qwen4MoeVulkanModel {}
unsafe impl Sync for Qwen4MoeVulkanModel {}

/// Metadata-only upper estimate of Vulkan device-local bytes required by a [`Qwen4MoeVulkanModel`]
/// plus its active [`Qwen4MoeVulkanSession`] (dense trunk slabs, `lm_head`, KV/DeltaNet state,
/// scratch, and planned expert cache). Allocates zero GPU buffers.
pub fn planned_qwen4_moe_vulkan_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    let hs = cfg.hidden_size;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let sh_inter = cfg.shared_expert_intermediate_size;
    let moe_inter = cfg.moe_intermediate_size;
    let top_k = cfg.num_experts_per_tok;

    let mut total = VK_CONTEXT_SCRATCH_BYTES;
    let mut st_f32 = 0u64;
    let mut num_full_attn = 0u64;
    let mut max_expert_bytes = 0usize;

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        total = total
            .saturating_add(packed_f32_bytes_u64(weights.f32_vec_bytes(&format!("{p}.hc_attn_norm.weight"))? / 4))
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.hc_attn_down_inject.weight"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.hc_attn_up.weight"))?);

        if cfg.is_recurrent(l) {
            st_f32 = st_f32
                .saturating_add(((cfg.ssm_conv_kernel.saturating_sub(1)) * qkv_dim) as u64)
                .saturating_add((cfg.ssm_num_v_heads * d_k * d_v) as u64);
            total = total
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_qkv_gate.weight"))?)
                .saturating_add(packed_f32_bytes_u64(2 * cfg.ssm_num_v_heads * hs))
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ssm_out.weight"))?)
                .saturating_add(packed_f32_bytes_u64(cfg.ssm_conv_kernel * qkv_dim))
                .saturating_add(2 * packed_f32_bytes_u64(cfg.ssm_num_v_heads))
                .saturating_add(packed_f32_bytes_u64(d_v));
        } else {
            num_full_attn += 1;
            total = total
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_q.weight"))?)
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_k.weight"))?)
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_v.weight"))?)
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_output.weight"))?)
                .saturating_add(2 * packed_f32_bytes_u64(cfg.head_dim));
        }

        total = total
            .saturating_add(packed_f32_bytes_u64(weights.f32_vec_bytes(&format!("{p}.hc_ffn_norm.weight"))? / 4))
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.hc_ffn_down_inject.weight"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.hc_ffn_up.weight"))?)
            .saturating_add(packed_f32_bytes_u64(cfg.num_experts * hs))
            .saturating_add(packed_f32_bytes_u64(hs))
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ffn_gate_shexp.weight"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ffn_up_shexp.weight"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ffn_down_shexp.weight"))?);

        if weights.has_aegon_experts(l) {
            max_expert_bytes = max_expert_bytes
                .max(weights.max_expert_bytes())
                .max(weights.max_expert_padded_bytes());
        } else {
            let gb = match weights.expert_matrix(&format!("{p}.ffn_gate_exps.weight"), 0)? {
                TensorView::Gguf { bytes, .. } => bytes.len(),
                _ => 0,
            };
            let ub = match weights.expert_matrix(&format!("{p}.ffn_up_exps.weight"), 0)? {
                TensorView::Gguf { bytes, .. } => bytes.len(),
                _ => 0,
            };
            let db = match weights.expert_matrix(&format!("{p}.ffn_down_exps.weight"), 0)? {
                TensorView::Gguf { bytes, .. } => bytes.len(),
                _ => 0,
            };
            max_expert_bytes = max_expert_bytes.max(gb + ub + db);
        }
    }

    // Output HC + lm_head chunks.
    let lm_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    total = total
        .saturating_add(packed_f32_bytes_u64(weights.f32_vec_bytes("output_hc_norm.weight")? / 4))
        .saturating_add(packed_matrix_bytes_u64(weights, "output_hc_down.weight")?)
        .saturating_add(packed_matrix_bytes_u64(weights, "output_hc_up.weight")?)
        .saturating_add(packed_matrix_bytes_u64(weights, lm_name)?);

    // Session state + FullAttn Q8_G32 KV + decode scratch + prefill BatchWorkspace (bmax = 64).
    let kv_layer_bytes = 2u64
        .saturating_mul(
            (max_ctx as u64)
                .saturating_mul((kv_dim / 4) as u64)
                .saturating_add((max_ctx as u64).saturating_mul((kv_dim / 64) as u64)),
        )
        .saturating_mul(4);
    let bmax = 64u64;
    let max_trunk_cols = hc_hs.max(inner).max(q_dim).max(hs).max(sh_inter).max(32);
    let batch_f32 = bmax.saturating_mul(
        (4 * hc_hs
            + 2 * lr
            + 2 * cfg.hc_count
            + 3 * hs
            + (qkv_dim + inner).max(q_dim * 2)
            + 2 * cfg.ssm_num_v_heads
            + qkv_dim.max(q_dim)
            + inner.max(q_dim)
            + 2 * kv_dim
            + q_dim.max(inner)
            + 3 * sh_inter
            + 3 * top_k * moe_inter
            + top_k * hs
            + max_trunk_cols
            + cfg.num_experts) as u64,
    );
    let batch_qm = bmax.saturating_mul(((max_trunk_cols + top_k * (hs + moe_inter)) * 5 / 4) as u64);
    total = total
        .saturating_add(st_f32.saturating_mul(4))
        .saturating_add(num_full_attn.saturating_mul(kv_layer_bytes))
        .saturating_add((cfg.vocab_size as u64).saturating_mul(4))
        .saturating_add(batch_f32.saturating_mul(4))
        .saturating_add(batch_qm);

    // Planned expert cache: clamp both default auto cache and explicit AEGON_MOE_CACHE_MB /
    // AEGON_EXPERT_CACHE_MB against avail - margin - static (floor at minimum working slot count).
    if max_expert_bytes > 0 {
        let slot_stride = align_up(max_expert_bytes as u64, 4096);
        let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
        let floor_slots = (cfg.num_experts_per_tok * 2)
            .max(64)
            .min(total_model_experts.max(1));
        let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride);
        let mem_avail = aegon_core::mem_guard::read_mem_available_bytes();
        let margin = aegon_core::mem_guard::mem_margin_bytes();
        let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
        let desired = if let Some(req) = explicit {
            req.max(slot_stride)
        } else {
            let sys_mem = mem_avail.map(|avail| {
                let total = read_system_memory()
                    .map(|(t, _)| t.max(avail))
                    .unwrap_or(avail);
                (total, avail)
            });
            (cache_budget_bytes_with(slot_stride as usize, None, None, sys_mem) as u64)
                .max(slot_stride)
        };
        let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
            desired,
            explicit,
            total,
            floor_bytes,
            mem_avail,
            margin,
        );
        let planned_slots = (clamped.budget_bytes / slot_stride).max(1);
        total = total.saturating_add(planned_slots.saturating_mul(slot_stride));
    }

    Ok(total)
}

impl Qwen4MoeVulkanModel {
    /// Total pinned Vulkan buffer bytes owned by the model (dense trunk slabs + `lm_slab` + `lm_head` chunks).
    #[inline]
    pub fn pinned_trunk_bytes(&self) -> u64 {
        let slabs: u64 = self.slabs.iter().map(|s| s.size as u64).sum();
        let lm_chunks: u64 = self.lm_chunks.iter().map(|c| c.slab.size as u64).sum();
        slabs
            .saturating_add(self.lm_slab.size as u64)
            .saturating_add(lm_chunks)
    }

    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let mem_at_load = read_system_memory();
        let cfg = weights.load_qwen4_moe_config()?;
        if cfg.num_experts == 0 || cfg.num_experts > 256 {
            return Err(format!(
                "unsupported Qwen4 MoE num_experts={} (expected 1..=256)",
                cfg.num_experts
            ));
        }
        if cfg.num_experts_per_tok == 0
            || cfg.num_experts_per_tok > 16
            || cfg.num_experts_per_tok > cfg.num_experts
        {
            return Err(format!(
                "unsupported Qwen4 MoE num_experts_per_tok={} for num_experts={} (expected 1..=16 and <= num_experts)",
                cfg.num_experts_per_tok, cfg.num_experts
            ));
        }
        if vk_device_shares_system_ram() {
            let planned = planned_qwen4_moe_vulkan_bytes(&weights, max_ctx)?;
            aegon_core::mem_guard::check_pinned_memory(planned, Some("try --backend hexagon"))?;
        }
        let tokenizer = weights.load_tokenizer()?;
        let mut max_expert_bytes = 0usize;

        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        // Keep DeltaNet state in state_buf (~63 MiB) and each FullAttn Q8_G32 KV cache in its own
        // per-layer VkBuf (~2.1 MiB each at 2K, ~34 MiB at 32K) strictly below Adreno 128 MiB limit!
        let mut st_f32 = 0usize;
        let mut num_full_attn = 0usize;
        let kv_q8_words = max_ctx * (kv_dim / 4);
        let kv_sc_words = max_ctx * (kv_dim / 64);
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_recurrent(l) {
                let conv_off = st_f32 as u32;
                st_f32 += (cfg.ssm_conv_kernel - 1) * qkv_dim;
                let s_off = st_f32 as u32;
                st_f32 += cfg.ssm_num_v_heads * d_k * d_v;
                layer_state_offs.push((0usize, conv_off, s_off));
            } else {
                let kv_idx = num_full_attn;
                num_full_attn += 1;
                layer_state_offs.push((kv_idx, 0u32, 0u32));
            }
        }
        let kv_layer_bytes = 2 * (kv_q8_words + kv_sc_words) * 4;
        let kv_pinned_est = (st_f32 * 4).max(256) as u64
            + (num_full_attn as u64).saturating_mul(kv_layer_bytes.max(256) as u64);
        check_mandatory_pinned_for_mem(0, kv_pinned_est, 0, mem_at_load)
            .map_err(|e| e.to_string())?;

        let vk = Arc::new(VkContext::new()?);

        let mut slabs: Vec<VkBuf> = Vec::new();
        let mut trunk_pinned_so_far = 0u64;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut routers_f32 = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_names = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_weights = Vec::with_capacity(cfg.num_hidden_layers);

        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let slab_idx = slabs.len();
            let mut sb = SlabBuilder::new();
            for l in start..end {
                let p = format!("blk.{l}");
                let hc_attn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.hc_attn_norm.weight"))?;
                let hc_attn_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_attn_down_inject.weight"))?;
                let hc_attn_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_attn_up.weight"))?;

                let spec = if cfg.is_recurrent(l) {
                    let (_, state_conv_f32, state_s_f32) = layer_state_offs[l];
                    let ba_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_beta_alpha.weight"))?;
                    VkQwen4Spec::DeltaNet {
                        qkv_gate: push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_qkv_gate.weight"))?,
                        beta_alpha_vec4: ba_f32 / 4,
                        ssm_out: push_matrix_auto(&mut sb, &weights, &format!("{p}.ssm_out.weight"))?,
                        ssm_conv1d_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_conv1d.weight"))?,
                        ssm_a_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_a"))?,
                        ssm_dt_bias_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_dt.bias"))?,
                        ssm_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_norm.weight"))?,
                        state_conv_f32,
                        state_s_f32,
                    }
                } else {
                    let (kv_buf_idx, _, _) = layer_state_offs[l];
                    let kv_k_q8 = 0u32;
                    let kv_k_sc = kv_q8_words as u32;
                    let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
                    let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
                    let q = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_q.weight"))?;
                    let k = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_k.weight"))?;
                    let v = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_v.weight"))?;
                    if k.had_log2 != q.had_log2 || v.had_log2 != q.had_log2 {
                        return Err(format!("mismatched had_log2 among {p}.attn_q/k/v.weight"));
                    }
                    let o = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_output.weight"))?;
                    VkQwen4Spec::FullAttn {
                        q,
                        k,
                        v,
                        o,
                        q_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_q_norm.weight"))?,
                        k_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_k_norm.weight"))?,
                        kv_buf_idx,
                        kv_k_q8,
                        kv_k_sc,
                        kv_v_q8,
                        kv_v_sc,
                    }
                };

                let hc_ffn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.hc_ffn_norm.weight"))?;
                let hc_ffn_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_ffn_down_inject.weight"))?;
                let hc_ffn_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_ffn_up.weight"))?;
                let router_vec = weights.read_f32_vec(&format!("{p}.ffn_gate_inp.weight"))?;
                let router_f32 = sb.push_f32_slice(&router_vec);
                routers_f32.push(router_vec);
                let sh_inp_f32 = sb.push_f32_vec(&weights, &format!("{p}.ffn_gate_inp_shexp.weight"))?;
                let shexp_gate = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_gate_shexp.weight"))?;
                let shexp_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_up_shexp.weight"))?;
                if shexp_up.had_log2 != shexp_gate.had_log2 {
                    return Err(format!("mismatched had_log2 between {p}.ffn_gate_shexp.weight and {p}.ffn_up_shexp.weight"));
                }
                let shexp_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_down_shexp.weight"))?;

                layers.push(VkQwen4Layer {
                    slab_idx,
                    hc_attn_norm_f32,
                    hc_attn_down,
                    hc_attn_up,
                    spec,
                    hc_ffn_norm_f32,
                    hc_ffn_down,
                    hc_ffn_up,
                    router_vec4: router_f32 / 4,
                    shexp_gate_inp_vec4: sh_inp_f32 / 4,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                });
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                if weights.has_aegon_experts(l) {
                    let exps_had = weights.layer_expert_had_log2(l);
                    if exps_had != 0 && exps_had != 6 && exps_had != 7 {
                        return Err(format!(
                            "unsupported had_log2={exps_had} on layer {l} .aegon experts"
                        ));
                    }
                    if exps_had > 0 {
                        let blk = 1usize << exps_had;
                        if cfg.hidden_size % blk != 0 || cfg.moe_intermediate_size % blk != 0 {
                            return Err(format!(
                                "layer {l} .aegon experts had_log2={exps_had} incompatible with hs={} moe_inter={}",
                                cfg.hidden_size, cfg.moe_intermediate_size
                            ));
                        }
                    }
                    let expert_dtypes = weights.layer_expert_dtypes(l)?;
                    if expert_dtypes.len() != cfg.num_experts {
                        return Err(format!(
                            "layer {l} .aegon expert_dtypes len {} != num_experts {}",
                            expert_dtypes.len(),
                            cfg.num_experts
                        ));
                    }
                    let mut dtype_mask = 0u8;
                    for &dt in &expert_dtypes {
                        dtype_mask |= 1u8 << dt.fmt_id();
                    }
                    if cfg.hidden_size % 32 != 0 || cfg.moe_intermediate_size % 32 != 0 {
                        return Err(format!(
                            "layer {l} .aegon experts require hs/moe_inter multiples of 32 (got hs={} moe_inter={})",
                            cfg.hidden_size, cfg.moe_intermediate_size
                        ));
                    }
                    if (dtype_mask & (1u8 << ExpertDType::Q2G64.fmt_id())) != 0
                        && (cfg.hidden_size % 64 != 0 || cfg.moe_intermediate_size % 64 != 0)
                    {
                        return Err(format!(
                            "layer {l} Q2_G64 experts require hs/moe_inter multiples of 64 (got hs={} moe_inter={})",
                            cfg.hidden_size, cfg.moe_intermediate_size
                        ));
                    }
                    max_expert_bytes = max_expert_bytes
                        .max(weights.max_expert_bytes())
                        .max(weights.max_expert_padded_bytes());
                    expert_names.push(ExpertNames {
                        is_aegon: true,
                        exps_had,
                        expert_dtypes,
                        dtype_mask,
                        gate: g_name,
                        up: u_name,
                        down: d_name,
                        gate_ty: GgmlType::Q2K,
                        up_ty: GgmlType::Q2K,
                        down_ty: GgmlType::Q2K,
                        gate_bytes: 0,
                        up_bytes: 0,
                        down_bytes: 0,
                    });
                } else {
                    let inspect_exp = |name: &str| -> Result<(GgmlType, usize), String> {
                        match weights.expert_matrix(name, 0)? {
                            TensorView::Gguf { ggml_type, bytes, .. }
                                if ggml_type == GgmlType::Q2K || ggml_type == GgmlType::Q4K =>
                            {
                                Ok((ggml_type, bytes.len()))
                            }
                            TensorView::Gguf { ggml_type, .. } => {
                                Err(format!("Vulkan Qwen4 MoE unsupported expert quant {ggml_type:?} in {name}"))
                            }
                            _ => Err(format!("expected GGUF tensor for {name}")),
                        }
                    };
                    let (gate_ty, gate_bytes) = inspect_exp(&g_name)?;
                    let (up_ty, up_bytes) = inspect_exp(&u_name)?;
                    let (down_ty, down_bytes) = inspect_exp(&d_name)?;
                    max_expert_bytes = max_expert_bytes.max(gate_bytes + up_bytes + down_bytes);
                    expert_names.push(ExpertNames {
                        is_aegon: false,
                        exps_had: 0,
                        expert_dtypes: Vec::new(),
                        dtype_mask: 0,
                        gate: g_name,
                        up: u_name,
                        down: d_name,
                        gate_ty,
                        up_ty,
                        down_ty,
                        gate_bytes,
                        up_bytes,
                        down_bytes,
                    });
                }
                if cfg.has_ple(l) {
                    ple_weights.push(Some(PleLayerWeights {
                        key_proj: format!("{p}.ple_key.weight"),
                        value_proj: format!("{p}.ple_value.weight"),
                        norm_key: weights.read_f32_vec(&format!("{p}.ple_norm_key.weight"))?,
                        norm_query: weights.read_f32_vec(&format!("{p}.ple_norm_query.weight"))?,
                        norm_conv: weights.read_f32_vec(&format!("{p}.ple_norm_conv.weight"))?,
                        conv1d: weights.read_f32_vec(&format!("{p}.ple_conv1d.weight"))?,
                    }));
                } else {
                    ple_weights.push(None);
                }
            }
            let next_trunk = trunk_pinned_so_far.saturating_add(sb.data.len() as u64);
            if let Err(e) = check_mandatory_pinned_for_mem(next_trunk, kv_pinned_est, 0, mem_at_load) {
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e.to_string());
            }
            let uploaded = match sb.upload(&vk) {
                Ok(b) => b,
                Err(e) => {
                    for s in slabs.drain(..) {
                        vk.free_buffer(s);
                    }
                    return Err(e);
                }
            };
            trunk_pinned_so_far = trunk_pinned_so_far.saturating_add(uploaded.size as u64);
            slabs.push(uploaded);
            start = end;
        }

        let mut lm_sb = SlabBuilder::new();
        let output_hc_norm_f32 = lm_sb.push_f32_vec(&weights, "output_hc_norm.weight")?;
        let output_hc_down = push_matrix_auto(&mut lm_sb, &weights, "output_hc_down.weight")?;
        let output_hc_up = push_matrix_auto(&mut lm_sb, &weights, "output_hc_up.weight")?;
        let next_trunk = trunk_pinned_so_far.saturating_add(lm_sb.data.len() as u64);
        if let Err(e) = check_mandatory_pinned_for_mem(next_trunk, kv_pinned_est, 0, mem_at_load) {
            for s in slabs.drain(..) {
                vk.free_buffer(s);
            }
            return Err(e.to_string());
        }
        let lm_slab = match lm_sb.upload(&vk) {
            Ok(b) => b,
            Err(e) => {
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e);
            }
        };
        trunk_pinned_so_far = trunk_pinned_so_far.saturating_add(lm_slab.size as u64);
        let lm_name = if cfg.tie_word_embeddings { "token_embd.weight" } else { "output.weight" };
        let lm_chunks = match build_lm_head_chunks_auto(&vk, &weights, lm_name) {
            Ok(c) => c,
            Err(e) => {
                vk.free_buffer(lm_slab);
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e);
            }
        };
        let lm_chunks_bytes: u64 = lm_chunks.iter().map(|c| c.slab.size as u64).sum();
        if let Err(e) = check_mandatory_pinned_for_mem(
            trunk_pinned_so_far.saturating_add(lm_chunks_bytes),
            kv_pinned_est,
            0,
            mem_at_load,
        ) {
            for c in lm_chunks {
                vk.free_buffer(c.slab);
            }
            vk.free_buffer(lm_slab);
            for s in slabs.drain(..) {
                vk.free_buffer(s);
            }
            return Err(e.to_string());
        }

        let expert_layouts = [
            ExpertFormatLayout::for_dtype(
                ExpertDType::Q2G64,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            ),
            ExpertFormatLayout::for_dtype(
                ExpertDType::Q2G32,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            ),
            ExpertFormatLayout::for_dtype(
                ExpertDType::Q3G32,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            ),
            ExpertFormatLayout::for_dtype(
                ExpertDType::Q4G32,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            ),
        ];

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            vk,
            slabs,
            layers,
            routers_f32,
            expert_names,
            expert_layouts,
            max_expert_bytes,
            ple_weights,
            lm_slab,
            output_hc_norm_f32,
            output_hc_down,
            output_hc_up,
            lm_chunks,
            state_total_f32: st_f32,
            num_full_attn,
            max_ctx,
            mem_at_load,
        })
    }
}

impl Drop for Qwen4MoeVulkanModel {
    fn drop(&mut self) {
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        for c in self.lm_chunks.drain(..) {
            self.vk.free_buffer(c.slab);
        }
        let lm = std::mem::replace(
            &mut self.lm_slab,
            VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
        );
        if lm.buffer != 0 {
            self.vk.free_buffer(lm);
        }
    }
}

#[derive(Clone)]
struct PleState {
    prev_tokens: [u32; 2],
    conv_hist: Vec<f32>,
    ring_pos: usize,
    state_len: usize,
    dilation: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    None,
    LastOnly,
    All,
}

struct VkExpertGroup {
    a_start: u32,
    m: u32,
    slab_idx: usize,
    byte_off: usize,
    dtype: ExpertDType,
}

struct BatchWorkspace {
    bmax: usize,
    act_buf: VkBuf,
    q_buf: VkBuf,
    m_buf: VkBuf,
    meta_buf: VkBuf,
    io_buf: VkBuf,
    // f32 offsets in act_buf
    off_h_streams: u32,
    off_hc_norm: u32,
    off_hc_down_inj: u32,
    off_hc_down_act: u32,
    off_hc_inj: u32,
    off_hc_up: u32,
    off_mixed: u32,
    off_sublayer: u32,
    off_qkv_gate: u32,
    off_beta_alpha: u32,
    off_conv: u32,
    off_z: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_sh_gate: u32,
    off_sh_up: u32,
    off_sh_act: u32,
    off_moe_acc: u32,
    off_exp_gate: u32,
    off_exp_up: u32,
    off_exp_act: u32,
    off_exp_down: u32,
    off_rot: u32,
    off_exp_in_rot: u32,
    // uvec4 / vec2 offsets in q_buf / m_buf
    q_trunk_u4: u32,
    q_exp_in_u4: u32,
    q_exp_act_u4: u32,
    m_trunk_v2: u32,
    m_exp_in_v2: u32,
    m_exp_act_v2: u32,
    // u32 offsets in meta_buf (and io_buf + io_meta_u32)
    meta_sh_u32: u32,
    meta_assign_tok_u32: u32,
    meta_tok_idx_u32: u32,
    meta_tok_w_u32: u32,
    meta_total_bytes: usize,
    // f32/u32 offsets in io_buf
    io_h_streams_f32: u32,
    io_router_f32: u32,
    io_shdot_f32: u32,
    io_hidden_f32: u32,
    io_meta_u32: u32,
    io_logits_f32: u32,
}

impl BatchWorkspace {
    fn new(
        model: &Qwen4MoeVulkanModel,
        bmax: usize,
        has_logits: bool,
        full_hidden_io: bool,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;
        let moe_inter = cfg.moe_intermediate_size;
        let top_k = cfg.num_experts_per_tok;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h_streams = cur; cur = align16(cur + (bmax * hc_hs) as u32);
        let off_hc_norm = cur; cur = align16(cur + (bmax * hc_hs) as u32);
        let off_hc_down_inj = cur; cur = align16(cur + (bmax * (lr + hc)) as u32);
        let off_hc_down_act = cur; cur = align16(cur + (bmax * lr) as u32);
        let off_hc_inj = cur; cur = align16(cur + (bmax * hc).max(16) as u32);
        let off_hc_up = cur; cur = align16(cur + (bmax * hc_hs) as u32);
        let off_mixed = cur; cur = align16(cur + (bmax * hs) as u32);
        let off_sublayer = cur; cur = align16(cur + (bmax * hs) as u32);
        let off_qkv_gate = cur; cur = align16(cur + (bmax * (qkv_dim + inner).max(q_dim * 2)) as u32);
        let off_beta_alpha = cur; cur = align16(cur + (bmax * 2 * cfg.ssm_num_v_heads) as u32);
        let off_conv = cur; cur = align16(cur + (bmax * qkv_dim.max(q_dim)) as u32);
        let off_z = cur; cur = align16(cur + (bmax * inner.max(q_dim)) as u32);
        let off_k = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let off_v = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let off_attn_out = cur; cur = align16(cur + (bmax * q_dim.max(inner)) as u32);
        let off_sh_gate = cur; cur = align16(cur + (bmax * sh_inter) as u32);
        let off_sh_up = cur; cur = align16(cur + (bmax * sh_inter) as u32);
        let off_sh_act = cur; cur = align16(cur + (bmax * sh_inter) as u32);
        let off_moe_acc = cur; cur = align16(cur + (bmax * hs) as u32);
        let off_exp_gate = cur; cur = align16(cur + (bmax * top_k * moe_inter) as u32);
        let off_exp_up = cur; cur = align16(cur + (bmax * top_k * moe_inter) as u32);
        let off_exp_act = cur; cur = align16(cur + (bmax * top_k * moe_inter) as u32);
        let off_exp_down = cur; cur = align16(cur + (bmax * top_k * hs) as u32);
        let max_trunk_cols = hc_hs.max(inner).max(q_dim).max(hs).max(sh_inter).max(32);
        let off_rot = cur; cur = align16(cur + (bmax * max_trunk_cols) as u32);
        let off_exp_in_rot = cur; cur = align16(cur + (bmax * hs) as u32);
        let act_buf = vk.alloc_buffer((cur as usize * 4).max(256), false)?;

        let q_trunk_bytes = align_up((bmax * max_trunk_cols) as u64, 256) as usize;
        let q_exp_in_bytes = align_up((bmax * top_k * hs) as u64, 256) as usize;
        let q_exp_act_bytes = align_up((bmax * top_k * moe_inter) as u64, 256) as usize;
        let q_buf = vk.alloc_buffer((q_trunk_bytes + q_exp_in_bytes + q_exp_act_bytes).max(256), false)?;

        let m_trunk_bytes = align_up((bmax * (max_trunk_cols / 32) * 8) as u64, 256) as usize;
        let m_exp_in_bytes = align_up((bmax * top_k * (hs / 32) * 8) as u64, 256) as usize;
        let m_exp_act_bytes = align_up((bmax * top_k * (moe_inter / 32) * 8) as u64, 256) as usize;
        let m_buf = vk.alloc_buffer((m_trunk_bytes + m_exp_in_bytes + m_exp_act_bytes).max(256), false)?;

        let mut mcur = 0u32;
        let meta_sh_u32 = mcur; mcur = align16(mcur + bmax as u32);
        let meta_assign_tok_u32 = mcur; mcur = align16(mcur + (bmax * top_k) as u32);
        let meta_tok_idx_u32 = mcur; mcur = align16(mcur + (bmax * top_k) as u32);
        let meta_tok_w_u32 = mcur; mcur = align16(mcur + (bmax * top_k) as u32);
        let meta_total_bytes = (mcur as usize * 4).max(256);
        let meta_buf = vk.alloc_buffer(meta_total_bytes, false)?;

        let mut icur = 0u32;
        let io_h_streams_f32 = icur; icur = align16(icur + (bmax * hc_hs) as u32);
        let io_router_f32 = icur; icur = align16(icur + (bmax * cfg.num_experts) as u32);
        let io_shdot_f32 = icur; icur = align16(icur + bmax as u32);
        let hidden_slots = if full_hidden_io { bmax } else { 1 };
        let io_hidden_f32 = icur; icur = align16(icur + (hidden_slots * hs) as u32);
        let io_meta_u32 = icur; icur = align16(icur + (meta_total_bytes / 4) as u32);
        let io_logits_f32 = icur;
        let io_total_f32 = if has_logits {
            icur as usize + bmax * cfg.vocab_size
        } else {
            icur as usize
        };
        let io_buf = vk.alloc_buffer((io_total_f32 * 4).max(256), true)?;

        Ok(Self {
            bmax,
            act_buf,
            q_buf,
            m_buf,
            meta_buf,
            io_buf,
            off_h_streams,
            off_hc_norm,
            off_hc_down_inj,
            off_hc_down_act,
            off_hc_inj,
            off_hc_up,
            off_mixed,
            off_sublayer,
            off_qkv_gate,
            off_beta_alpha,
            off_conv,
            off_z,
            off_k,
            off_v,
            off_attn_out,
            off_sh_gate,
            off_sh_up,
            off_sh_act,
            off_moe_acc,
            off_exp_gate,
            off_exp_up,
            off_exp_act,
            off_exp_down,
            off_rot,
            off_exp_in_rot,
            q_trunk_u4: 0,
            q_exp_in_u4: (q_trunk_bytes / 16) as u32,
            q_exp_act_u4: ((q_trunk_bytes + q_exp_in_bytes) / 16) as u32,
            m_trunk_v2: 0,
            m_exp_in_v2: (m_trunk_bytes / 8) as u32,
            m_exp_act_v2: ((m_trunk_bytes + m_exp_in_bytes) / 8) as u32,
            meta_sh_u32,
            meta_assign_tok_u32,
            meta_tok_idx_u32,
            meta_tok_w_u32,
            meta_total_bytes,
            io_h_streams_f32,
            io_router_f32,
            io_shdot_f32,
            io_hidden_f32,
            io_meta_u32,
            io_logits_f32,
        })
    }

    fn free(self, vk: &VkContext) {
        if self.act_buf.buffer != 0 { vk.free_buffer(self.act_buf); }
        if self.q_buf.buffer != 0 { vk.free_buffer(self.q_buf); }
        if self.m_buf.buffer != 0 { vk.free_buffer(self.m_buf); }
        if self.meta_buf.buffer != 0 { vk.free_buffer(self.meta_buf); }
        if self.io_buf.buffer != 0 { vk.free_buffer(self.io_buf); }
    }
}

pub struct Qwen4MoeVulkanSession {
    pub model: Arc<Qwen4MoeVulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pool: CpuPool,
    state_buf: VkBuf,
    kv_bufs: Vec<VkBuf>,
    act_buf: VkBuf,
    io_buf: VkBuf, // [h_streams(8192), router_logits(256), sh_dot(16), exp_w(16), hidden(2048), logits(vocab)]
    expert_cache: VkExpertCache,
    lookahead: bool,
    grouped_plan: GroupedPlan,
    pred_hidden: Vec<f32>,
    pred_eids: Vec<u32>,
    pred_probs: Vec<f32>,
    pred_scratch: Vec<f32>,
    prefill_last_preds: Vec<Vec<(u32, f32)>>,
    recording_prefill_preds: bool,
    ple_state: Option<PleState>,
    // Lazily allocated speculative verify workspace & rollback snapshots (each snap VkBuf <= 63 MiB!)
    verify_ws: Option<BatchWorkspace>,
    verify_snap_bufs: Vec<VkBuf>,
    verify_ple_snaps: Vec<PleState>,
    verify_ple_snaps_valid: bool,
    // f32 offsets inside act_buf
    off_h_streams: u32,
    off_hc_norm: u32,
    off_hc_down_inj: u32,
    off_hc_down_act: u32,
    off_hc_inj: u32,
    off_hc_up: u32,
    off_mixed: u32,
    off_sublayer: u32,
    off_qkv_gate: u32,
    off_beta_alpha: u32,
    off_conv: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_shexp_act: u32,
    off_shexp_up: u32,
    off_moe_acc: u32,
    off_exp_gate: u32,
    off_exp_up: u32,
    off_exp_act: u32,
    off_exp_down: u32,
    off_exp_w: u32,
    off_rot: u32,
    off_shexp_in_rot: u32,
    off_exp_in_rot: u32,
    io_router_f32: u32,
    io_shdot_f32: u32,
    io_exp_w_f32: u32,
    io_hidden_f32: u32,
    io_logits_f32: u32,
    cal_dump: Option<Box<CalDumpWriter>>,
    profile: bool,
    prof_tokens: u64,
    prof_gpu_us: u64,
    prof_miss_us: u64,
    prof_ple_us: u64,
    vk_prof_totals: std::collections::BTreeMap<&'static str, f64>,
    vk_prof_pre_toks: u64,
    vk_prof_dec_toks: u64,
    vk_prof_pre_groups: [u64; 4],
    vk_prof_pre_m2_groups: [u64; 4],
    vk_prof_pre_assigns: [u64; 4],
    vk_prof_pre_m2_assigns: [u64; 4],
    vk_prof_dec_assigns: [u64; 4],
    total_routed_assignments: u64,
    total_unique_expert_reads: u64,
    // PLE CPU scratch
    h_streams_host: Vec<f32>,
    emb_tmp: Vec<f32>,
    ple_emb: Vec<f32>,
    ple_key: Vec<f32>,
    ple_key_n: Vec<f32>,
    ple_query_n: Vec<f32>,
    ple_val: Vec<f32>,
    ple_gv: Vec<f32>,
    ple_gv_n: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    pub logits: Vec<f32>,
    logits_valid: bool,
    logits_hash_enabled: bool,
    logits_hash: u64,
    logits_hash_steps: u64,
    verify_hashes_after: [u64; 4],
    verify_hashes_len: usize,
}

unsafe impl Send for Qwen4MoeVulkanSession {}

impl Qwen4MoeVulkanSession {
    pub fn new(model: Arc<Qwen4MoeVulkanModel>, max_ctx: usize, num_threads: usize) -> Result<Self, String> {
        Self::new_with_speculative(model, max_ctx, num_threads, true)
    }

    pub fn new_with_speculative(
        model: Arc<Qwen4MoeVulkanModel>,
        max_ctx: usize,
        num_threads: usize,
        speculative: bool,
    ) -> Result<Self, String> {
        Self::new_with_lookahead_and_speculative(
            model,
            max_ctx,
            num_threads,
            lookahead_env_enabled(),
            speculative,
        )
    }

    #[cfg(test)]
    fn new_with_lookahead(
        model: Arc<Qwen4MoeVulkanModel>,
        max_ctx: usize,
        num_threads: usize,
        lookahead: bool,
    ) -> Result<Self, String> {
        Self::new_with_lookahead_and_speculative(model, max_ctx, num_threads, lookahead, true)
    }

    fn new_with_lookahead_and_speculative(
        model: Arc<Qwen4MoeVulkanModel>,
        max_ctx: usize,
        num_threads: usize,
        lookahead: bool,
        speculative_wanted: bool,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;
        let moe_inter = cfg.moe_intermediate_size;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let state_bytes = model.state_total_f32 * 4;
        let kv_layer_bytes = 2 * (model.max_ctx * (kv_dim / 4) + model.max_ctx * (kv_dim / 64)) * 4;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h_streams = cur; cur = align16(cur + hc_hs as u32);
        let off_hc_norm = cur; cur = align16(cur + hc_hs as u32);
        let off_hc_down_inj = cur; cur = align16(cur + (lr + cfg.hc_count) as u32);
        let off_hc_down_act = cur; cur = align16(cur + lr as u32);
        let off_exp_w = cur; cur = align16(cur + 16);
        let off_hc_inj = cur; cur = align16(cur + 16); // Guaranteed at off_exp_w + 16 for fused mode=5!
        let off_hc_up = cur; cur = align16(cur + hc_hs as u32);
        let off_mixed = cur; cur = align16(cur + hs as u32);
        let off_sublayer = cur; cur = align16(cur + hs as u32);
        let off_qkv_gate = cur; cur = align16(cur + (qkv_dim + inner).max(q_dim * 2) as u32);
        let off_beta_alpha = cur; cur = align16(cur + (2 * cfg.ssm_num_v_heads) as u32);
        let off_conv = cur; cur = align16(cur + qkv_dim.max(q_dim * 2) as u32);
        let off_k = cur; cur = align16(cur + kv_dim as u32);
        let off_v = cur; cur = align16(cur + kv_dim as u32);
        let off_attn_out = cur; cur = align16(cur + q_dim.max(inner) as u32);
        let off_shexp_act = cur; cur = align16(cur + sh_inter as u32);
        let off_shexp_up = cur; cur = align16(cur + sh_inter as u32);
        let off_moe_acc = cur; cur = align16(cur + hs as u32);
        let top_k = cfg.num_experts_per_tok;
        let off_exp_gate = cur; cur = align16(cur + (top_k * moe_inter) as u32);
        let off_exp_up = cur; cur = align16(cur + (top_k * moe_inter) as u32);
        let off_exp_act = cur; cur = align16(cur + (top_k * moe_inter) as u32);
        let off_exp_down = cur; cur = align16(cur + (top_k * hs) as u32);
        let max_rot = hc_hs.max(q_dim).max(inner).max(sh_inter).max(16);
        let off_rot = cur; cur = align16(cur + max_rot as u32);
        let off_shexp_in_rot = cur; cur = align16(cur + hs as u32);
        let off_exp_in_rot = cur; cur = align16(cur + hs as u32);

        let act_bytes = cur as usize * 4;
        let io_router_f32 = align16(hc_hs as u32);
        let io_shdot_f32 = align16(io_router_f32 + cfg.num_experts as u32);
        let io_exp_w_f32 = align16(io_shdot_f32 + 16);
        let io_hidden_f32 = align16(io_exp_w_f32 + 16);
        let io_logits_f32 = align16(io_hidden_f32 + hs as u32);
        let io_bytes = (io_logits_f32 as usize + cfg.vocab_size) * 4;

        let model_trunk_pinned = model.pinned_trunk_bytes();
        let trunk_pinned = model_trunk_pinned
            .saturating_add(act_bytes as u64)
            .saturating_add(io_bytes as u64);
        // Reserve space for the 3 lazy DeltaNet verify snapshot buffers when speculative verify is on.
        let verify_snap_reserve = if speculative_wanted && model.state_total_f32 > 0 {
            3u64.saturating_mul(state_bytes.max(256) as u64)
        } else {
            0
        };
        let kv_pinned = (state_bytes.max(256) as u64)
            .saturating_add(
                (model.num_full_attn as u64).saturating_mul(kv_layer_bytes.max(256) as u64),
            )
            .saturating_add(verify_snap_reserve);
        let eff_mem = effective_mem_at_load(
            model.mem_at_load,
            read_system_memory(),
            model_trunk_pinned,
        );

        // Plan and validate the hard pinned ceiling BEFORE allocating any session VkBufs.
        let cache_layout = VkExpertCache::compute_layout_and_plan(
            model.vk.is_uma,
            model.max_expert_bytes,
            lookahead,
            trunk_pinned,
            kv_pinned,
            0,
            eff_mem,
        )?;

        let state_buf = model.vk.alloc_buffer(state_bytes.max(256), true)?;
        unsafe { ptr::write_bytes(state_buf.mapped, 0, state_bytes) };

        let mut kv_bufs = Vec::with_capacity(model.num_full_attn);
        for _ in 0..model.num_full_attn {
            match model.vk.alloc_buffer(kv_layer_bytes.max(256), false) {
                Ok(kb) => kv_bufs.push(kb),
                Err(e) => {
                    for b in kv_bufs.drain(..) {
                        model.vk.free_buffer(b);
                    }
                    model.vk.free_buffer(state_buf);
                    return Err(e);
                }
            }
        }

        let expert_cache = match VkExpertCache::new_with_plan(
            Arc::clone(&model.vk),
            &model.weights,
            &model.expert_names,
            hs,
            moe_inter,
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            lookahead,
            cache_layout,
        ) {
            Ok(c) => c,
            Err(e) => {
                for b in kv_bufs.drain(..) {
                    model.vk.free_buffer(b);
                }
                model.vk.free_buffer(state_buf);
                return Err(e);
            }
        };

        let act_buf = match model.vk.alloc_buffer(act_bytes, false) {
            Ok(b) => b,
            Err(e) => {
                drop(expert_cache);
                for b in kv_bufs.drain(..) {
                    model.vk.free_buffer(b);
                }
                model.vk.free_buffer(state_buf);
                return Err(e);
            }
        };
        let io_buf = match model.vk.alloc_buffer(io_bytes, true) {
            Ok(b) => b,
            Err(e) => {
                model.vk.free_buffer(act_buf);
                drop(expert_cache);
                for b in kv_bufs.drain(..) {
                    model.vk.free_buffer(b);
                }
                model.vk.free_buffer(state_buf);
                return Err(e);
            }
        };
        let profile = std::env::var("AEGON_PROFILE").map(|v| v == "1").unwrap_or(false)
            || moe_prof::on();
        let logits_hash_enabled = logits_hash_env_enabled();
        let cal_dump = match std::env::var("AEGON_CAL_DUMP") {
            Ok(dir) if !dir.trim().is_empty() => Some(Box::new(CalDumpWriter::create(
                Path::new(dir.trim()),
                cfg.num_hidden_layers,
                hs,
                top_k,
                cfg.num_experts,
            )?)),
            _ => None,
        };

        let ple_state = if !cfg.ple_layers.is_empty() {
            let dilation = cfg.ple_ngram_size;
            let state_len = (cfg.ple_conv_kernel - 1) * dilation;
            Some(PleState {
                prev_tokens: [cfg.ple_eos_token_id; 2],
                conv_hist: vec![0.0f32; state_len * hc_hs],
                ring_pos: 0,
                state_len,
                dilation,
            })
        } else {
            None
        };

        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(4)
        } else {
            num_threads
        };

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            pool: CpuPool::new(n_thr),
            state_buf,
            kv_bufs,
            act_buf,
            io_buf,
            expert_cache,
            lookahead,
            grouped_plan: GroupedPlan::with_capacity(cfg.num_experts, 64 * top_k),
            pred_hidden: vec![0.0f32; hs],
            pred_eids: vec![0u32; top_k],
            pred_probs: vec![0.0f32; top_k],
            pred_scratch: Vec::with_capacity(hs),
            prefill_last_preds: vec![Vec::new(); cfg.num_hidden_layers],
            recording_prefill_preds: false,
            ple_state,
            verify_ws: None,
            verify_snap_bufs: Vec::new(),
            verify_ple_snaps: Vec::new(),
            verify_ple_snaps_valid: false,
            off_h_streams,
            off_hc_norm,
            off_hc_down_inj,
            off_hc_down_act,
            off_hc_inj,
            off_hc_up,
            off_mixed,
            off_sublayer,
            off_qkv_gate,
            off_beta_alpha,
            off_conv,
            off_k,
            off_v,
            off_attn_out,
            off_shexp_act,
            off_shexp_up,
            off_moe_acc,
            off_exp_gate,
            off_exp_up,
            off_exp_act,
            off_exp_down,
            off_exp_w,
            off_rot,
            off_shexp_in_rot,
            off_exp_in_rot,
            io_router_f32,
            io_shdot_f32,
            io_exp_w_f32,
            io_hidden_f32,
            io_logits_f32,
            cal_dump,
            profile,
            prof_tokens: 0,
            prof_gpu_us: 0,
            prof_miss_us: 0,
            prof_ple_us: 0,
            vk_prof_totals: std::collections::BTreeMap::new(),
            vk_prof_pre_toks: 0,
            vk_prof_dec_toks: 0,
            vk_prof_pre_groups: [0; 4],
            vk_prof_pre_m2_groups: [0; 4],
            vk_prof_pre_assigns: [0; 4],
            vk_prof_pre_m2_assigns: [0; 4],
            vk_prof_dec_assigns: [0; 4],
            total_routed_assignments: 0,
            total_unique_expert_reads: 0,
            h_streams_host: vec![0.0f32; hc_hs],
            emb_tmp: vec![0.0f32; hs],
            ple_emb: vec![0.0f32; cfg.ple_embed_dim()],
            ple_key: vec![0.0f32; hc_hs],
            ple_key_n: vec![0.0f32; hc_hs],
            ple_query_n: vec![0.0f32; hc_hs],
            ple_val: vec![0.0f32; hs],
            ple_gv: vec![0.0f32; hc_hs],
            ple_gv_n: vec![0.0f32; hc_hs],
            act_q: vec![0i8; hc_hs],
            act_sc: vec![0.0f32; hc_hs / 32],
            act_sum: vec![0i32; hc_hs / 32],
            logits: vec![0.0f32; cfg.vocab_size],
            logits_valid: false,
            logits_hash_enabled,
            logits_hash: LOGITS_HASH_INIT,
            logits_hash_steps: 0,
            verify_hashes_after: [0u64; 4],
            verify_hashes_len: 0,
            model,
        })
    }

    pub fn reset(&mut self) {
        self.expert_cache.cancel_all_prefetches();
        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        self.recording_prefill_preds = false;
        self.pos = 0;
        self.verify_ple_snaps_valid = false;
        self.logits_valid = false;
        self.logits_hash = LOGITS_HASH_INIT;
        self.logits_hash_steps = 0;
        self.verify_hashes_len = 0;
        unsafe { ptr::write_bytes(self.state_buf.mapped, 0, self.model.state_total_f32 * 4) };
        if let Some(ple) = &mut self.ple_state {
            ple.prev_tokens = [self.model.cfg.ple_eos_token_id; 2];
            ple.conv_hist.fill(0.0);
            ple.ring_pos = 0;
        }
    }

    /// Opt-in debug calibration capture into `dir` (equivalent to `AEGON_CAL_DUMP=<dir>`).
    pub fn enable_cal_dump(&mut self, dir: &Path) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let writer = CalDumpWriter::create(
            dir,
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.num_experts_per_tok,
            cfg.num_experts,
        )?;
        // Drop any cached verify workspace so it reallocates with full `io_hidden_f32` if used.
        if let Some(ws) = self.verify_ws.take() {
            ws.free(&self.model.vk);
        }
        self.cal_dump = Some(Box::new(writer));
        Ok(())
    }

    /// Flush calibration dump streams and return the captured token count (or 0 if disabled).
    pub fn flush_cal_dump(&mut self) -> Result<u64, String> {
        if let Some(cal) = &mut self.cal_dump {
            cal.flush()?;
            let counts = cal.tokens_per_layer();
            let first = counts.first().copied().unwrap_or(0);
            for (l, &c) in counts.iter().enumerate() {
                if c != first {
                    return Err(format!(
                        "AEGON_CAL_DUMP: layer {l} captured {c} tokens != layer 0 ({first})"
                    ));
                }
            }
            Ok(first)
        } else {
            Ok(0)
        }
    }

    /// Returns detailed `ExpertCache` statistics (hits, misses, evictions, promotions, prefetch metrics).
    #[inline]
    pub fn cache_stats(&self) -> CacheStats {
        self.expert_cache.stats()
    }

    /// Returns `(cache_hits, cache_misses, total_routed_assignments, total_unique_expert_reads)`.
    #[inline]
    pub fn expert_cache_stats(&self) -> (u64, u64, u64, u64) {
        let st = self.expert_cache.stats();
        (
            st.hits,
            st.misses,
            self.total_routed_assignments,
            self.total_unique_expert_reads,
        )
    }

    /// Returns whether batched speculative verification of `batch_len` tokens (`1..=4`) can roll back
    /// cleanly with zero layer replay.
    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        batch_len >= 1
            && batch_len <= 4
            && self.pos + batch_len <= self.max_ctx
            && self.model.cfg.ple_layers.len() <= 1
    }

    fn record_hc_mix(
        &self,
        vk: &VkContext,
        slab: &VkBuf,
        norm_f32: u32,
        down: MatSlice,
        up: MatSlice,
        has_inject: bool,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let lr = cfg.hc_lowrank as u32;
        let eps = cfg.rms_norm_eps;

        vk.dispatch(
            &vk.p_rmsnorm,
            &[&self.act_buf, slab, &self.act_buf],
            &RmsNormPush { group_size: hs, x_off: self.off_h_streams, w_off: norm_f32, y_off: self.off_hc_norm, eps },
            hc, 1, 1,
        )?;
        vk.barrier();
        let down_x = if down.had_log2 > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_hc_norm, self.off_rot, down.cols, down.had_log2)?;
            vk.barrier();
            self.off_rot
        } else {
            self.off_hc_norm
        };
        vk.dispatch_mat_gemv(
            slab,
            &down,
            None,
            &self.act_buf,
            &self.act_buf,
            down_x / 4,
            self.off_hc_down_inj,
            1.0,
            0,
        )?;
        vk.barrier();
        let cnt0 = if has_inject { lr + hc } else { lr };
        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 0, hs, hc, lr,
                a_off: self.off_hc_down_inj, b_off: self.off_hc_down_act,
                c_off: self.off_hc_inj, d_off: 0, alpha: 1.0,
            },
            (cnt0 + 63) / 64, 1, 1,
        )?;
        vk.barrier();
        let up_x = if up.had_log2 > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_hc_down_act, self.off_rot, up.cols, up.had_log2)?;
            vk.barrier();
            self.off_rot
        } else {
            self.off_hc_down_act
        };
        vk.dispatch_mat_gemv(
            slab,
            &up,
            None,
            &self.act_buf,
            &self.act_buf,
            up_x / 4,
            self.off_hc_up,
            1.0,
            0,
        )?;
        vk.barrier();
        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 1, hs, hc, lr,
                a_off: self.off_hc_up, b_off: self.off_hc_norm,
                c_off: self.off_mixed, d_off: 0, alpha: 1.0,
            },
            (hs + 63) / 64, 1, 1,
        )?;
        vk.barrier();
        Ok(())
    }

    fn record_layer_trunk(&self, l: usize, pos: usize) -> Result<(), String> {
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let layer = &m.layers[l];
        let slab = &m.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let qkv_dim = cfg.ssm_qkv_dim() as u32;
        let qk_dim = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u32;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u32;
        let eps = cfg.rms_norm_eps;

        // 1. HC Attn mix
        self.record_hc_mix(vk, slab, layer.hc_attn_norm_f32, layer.hc_attn_down, layer.hc_attn_up, true)?;

        // 2. DeltaNet or Full GQA
        match &layer.spec {
            VkQwen4Spec::DeltaNet {
                qkv_gate, beta_alpha_vec4, ssm_out,
                ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                state_conv_f32, state_s_f32,
            } => {
                let in_x = if qkv_gate.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_rot, hs, qkv_gate.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_mixed
                };
                vk.dispatch_mat_gemv(
                    slab,
                    qkv_gate,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_qkv_gate,
                    1.0,
                    0,
                )?;
                vk.dispatch(
                    &vk.p_f32_gemv,
                    &[slab, &self.act_buf, &self.act_buf],
                    &F32GemvPush {
                        rows: 2 * n_vh, cols: hs,
                        w_vec4_off: *beta_alpha_vec4,
                        x_vec4_off: self.off_mixed / 4, y_f32_off: self.off_beta_alpha,
                    },
                    2 * n_vh, 1, 1,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_conv_silu,
                    &[&self.act_buf, slab, &self.state_buf, &self.act_buf],
                    &ConvSiluPush {
                        qkv_dim,
                        in_off: self.off_qkv_gate,
                        w_off: *ssm_conv1d_f32,
                        hist_off: *state_conv_f32,
                        out_off: self.off_conv,
                        batch: 1,
                    },
                    (qkv_dim + 63) / 64, 1, 1,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_deltanet,
                    &[&self.act_buf, slab, &self.state_buf, &self.act_buf],
                    &DeltaNetPush {
                        n_kh: cfg.ssm_num_k_heads as u32,
                        n_vh,
                        d_k: cfg.ssm_state_size as u32,
                        d_v: cfg.ssm_v_head_dim() as u32,
                        q_off: self.off_conv,
                        k_off: self.off_conv + qk_dim,
                        v_off: self.off_conv + 2 * qk_dim,
                        z_off: self.off_qkv_gate + qkv_dim,
                        alpha_off: self.off_beta_alpha + n_vh,
                        beta_off: self.off_beta_alpha,
                        ssm_a_off: *ssm_a_f32,
                        dt_bias_off: *ssm_dt_bias_f32,
                        ssm_norm_off: *ssm_norm_f32,
                        state_s_off: *state_s_f32,
                        y_off: self.off_attn_out,
                        use_sigmoid_gate: 1,
                        eps,
                        batch: 1,
                        qkv_stride: 0,
                        z_stride: 0,
                        ab_stride: 0,
                    },
                    n_vh, 1, 1,
                )?;
                vk.barrier();

                let out_x = if ssm_out.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, ssm_out.cols, ssm_out.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_attn_out
                };
                vk.dispatch_mat_gemv(
                    slab,
                    ssm_out,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    out_x / 4,
                    self.off_sublayer,
                    1.0,
                    0,
                )?;
                vk.barrier();
            }
            VkQwen4Spec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc } => {
                let kvb = &self.kv_bufs[*kv_buf_idx];
                let in_x = if q.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_rot, hs, q.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_mixed
                };
                vk.dispatch_mat_gemv(
                    slab,
                    q,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_qkv_gate,
                    1.0,
                    0,
                )?;
                vk.dispatch_mat_gemv(
                    slab,
                    k,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_k,
                    1.0,
                    0,
                )?;
                vk.dispatch_mat_gemv(
                    slab,
                    v,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_v,
                    1.0,
                    0,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_qknorm_rope_q8,
                    &[&self.act_buf, slab, &self.act_buf, kvb],
                    &QkNormRopeQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        rope_angles: (cfg.rotary_dim / 2) as u32,
                        rope_pair_stride: (cfg.rotary_dim / 2) as u32,
                        rope_denom: cfg.rotary_dim as u32,
                        q_in_off: self.off_qkv_gate,
                        k_in_off: self.off_k,
                        v_in_off: self.off_v,
                        q_out_off: self.off_conv,
                        gate_out_off: self.off_conv + q_dim,
                        q_norm_off: *q_norm_f32,
                        k_norm_off: *k_norm_f32,
                        kv_k_q8_off: *kv_k_q8,
                        kv_k_sc_off: *kv_k_sc,
                        kv_v_q8_off: *kv_v_q8,
                        kv_v_sc_off: *kv_v_sc,
                        kv_slot: pos as u32,
                        kv_stride: kv_dim,
                        pos: pos as u32,
                        rope_theta: cfg.rope_theta,
                        eps,
                        norm_v: 0,
                    },
                    (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1, 1,
                )?;
                vk.barrier();

                vk.dispatch_attn_q8(
                    &self.act_buf,
                    kvb,
                    &self.act_buf,
                    &self.act_buf,
                    &AttnQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        kv_stride: kv_dim,
                        kv_cap: self.max_ctx as u32,
                        is_sliding: 0,
                        start_pos: 0,
                        seq_len: (pos + 1) as u32,
                        q_off: self.off_conv,
                        k_q8_off: *kv_k_q8,
                        k_sc_off: *kv_k_sc,
                        v_q8_off: *kv_v_q8,
                        v_sc_off: *kv_v_sc,
                        gate_off: self.off_conv + q_dim,
                        out_off: self.off_attn_out,
                        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                    },
                    1,
                    None,
                )?;
                vk.barrier();

                let o_x = if o.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, o.cols, o.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_attn_out
                };
                vk.dispatch_mat_gemv(
                    slab,
                    o,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    o_x / 4,
                    self.off_sublayer,
                    1.0,
                    0,
                )?;
                vk.barrier();
            }
        }

        // 3. Inject attn output into 4 HC streams
        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 2, hs, hc, lr: 0,
                a_off: self.off_h_streams, b_off: self.off_sublayer,
                c_off: self.off_hc_inj, d_off: 0, alpha: 1.0,
            },
            (hc_hs + 63) / 64, 1, 1,
        )?;
        vk.barrier();

        // 4. HC FFN mix
        self.record_hc_mix(vk, slab, layer.hc_ffn_norm_f32, layer.hc_ffn_down, layer.hc_ffn_up, true)?;

        // 5. Router (exact F32 -> io_buf) + Shared Expert gate scalar (exact F32 -> io_buf),
        //    overlapped with ONE-TIME FWHT rotation of off_mixed for shared & routed experts!
        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &self.act_buf, &self.io_buf],
            &F32GemvPush {
                rows: cfg.num_experts as u32, cols: hs,
                w_vec4_off: layer.router_vec4,
                x_vec4_off: self.off_mixed / 4, y_f32_off: self.io_router_f32,
            },
            cfg.num_experts as u32, 1, 1,
        )?;
        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &self.act_buf, &self.io_buf],
            &F32GemvPush {
                rows: 1, cols: hs,
                w_vec4_off: layer.shexp_gate_inp_vec4,
                x_vec4_off: self.off_mixed / 4, y_f32_off: self.io_shdot_f32,
            },
            1, 1, 1,
        )?;
        let shexp_in_had = layer.shexp_gate.had_log2;
        let exps_had = m.expert_names[l].exps_had;
        if shexp_in_had > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_shexp_in_rot, hs, shexp_in_had)?;
        }
        if exps_had > 0 && exps_had != shexp_in_had {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_exp_in_rot, hs, exps_had)?;
        }
        if self.cal_dump.is_some() || (self.lookahead && l + 1 < cfg.num_hidden_layers) {
            vk.barrier_transfer();
            vk.cmd_copy(
                &self.act_buf,
                self.off_mixed as usize * 4,
                &self.io_buf,
                self.io_hidden_f32 as usize * 4,
                hs as usize * 4,
            );
        }
        Ok(())
    }

    /// Predict layer `l + 1`'s top-k experts + softmax probabilities from `self.pred_hidden`
    /// (snapshotted before GPU submit) and submit confidence-gated async `PrefetchPool` jobs
    /// while GPU runs layer `l`'s final batch.
    fn submit_next_layer_lookahead(&mut self, model: &Qwen4MoeVulkanModel, l: usize) {
        if !self.lookahead || l + 1 >= model.cfg.num_hidden_layers {
            return;
        }
        let next_l = l + 1;
        let n_pred = predict_router_topk_with_probs(
            &self.pred_hidden,
            None,
            model.cfg.rms_norm_eps,
            &model.routers_f32[next_l],
            model.cfg.num_experts,
            &mut self.pred_eids,
            &mut self.pred_probs,
            None,
            &mut self.pred_scratch,
        );
        self.expert_cache.submit_lookahead_prefetches(
            &model.weights,
            next_l,
            &model.expert_names[next_l],
            &self.pred_eids[..n_pred],
            &self.pred_probs[..n_pred],
        );
    }

    /// Record Shared Expert MLP (if `run_shared`) + subset of routed experts selected by `mask`
    /// (`bit k == 1` runs expert `k`). Uses fused `*_gemv_glu` for `.aegon` experts
    /// (`Q2_G64` / `Q2_G32` / `Q3_G32` / `Q4_G32`) and separate gate+up+SwiGLU for GGUF experts.
    fn record_experts_subset(
        &self,
        l: usize,
        run_shared: bool,
        mask: u16,
        selected: &[(usize, f32)],
        exp_locs: &[(usize, usize)],
    ) -> Result<(), String> {
        let model = &self.model;
        let cfg = &model.cfg;
        let vk = &model.vk;
        let layer = &model.layers[l];
        let slab = &model.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let top_k = cfg.num_experts_per_tok;
        let moe_inter = cfg.moe_intermediate_size as u32;
        let en = &model.expert_names[l];
        let gguf_gate_words = (en.gate_bytes / 4) as u32;
        let gguf_up_words = (en.up_bytes / 4) as u32;
        let p_gate = if en.gate_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_up = if en.up_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_down = if en.down_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };

        let shexp_in_had = layer.shexp_gate.had_log2;
        let shexp_in_off = if shexp_in_had > 0 { self.off_shexp_in_rot } else { self.off_mixed };
        let exp_in_off = if en.exps_had == 0 {
            self.off_mixed
        } else if en.exps_had == shexp_in_had {
            self.off_shexp_in_rot
        } else {
            self.off_exp_in_rot
        };

        // Wave 1: Shared Expert fused gate+up+SiLU + selected routed experts (fused .aegon GLU or GGUF gate+up)
        if run_shared {
            vk.dispatch_mat_gemv_glu(
                slab,
                &layer.shexp_gate,
                &layer.shexp_up,
                &self.act_buf,
                &self.act_buf,
                shexp_in_off / 4,
                self.off_shexp_act,
                self.off_shexp_up,
                0,
            )?;
        }
        if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) == 0 {
                    continue;
                }
                let lay = &model.expert_layouts[dt.fmt_id() as usize];
                for k in 0..top_k {
                    if (mask & (1u16 << k)) == 0 || en.dtype_of(selected[k].0) != dt {
                        continue;
                    }
                    let (slab_idx, byte_off) = exp_locs[k];
                    let eslab = &self.expert_cache.slabs[slab_idx];
                    let base_w = (byte_off / 4) as u32;
                    let k_off = (k as u32) * moe_inter;
                    match dt {
                        ExpertDType::Q2G64 => {
                            vk.dispatch(
                                &vk.p_q2g64_moe_gemm_glu,
                                &[eslab, &self.act_buf, &self.act_buf, &self.act_buf],
                                &Q2g32GemmGluPush {
                                    rows: moe_inter,
                                    cols: hs,
                                    g_qs_word_off: base_w,
                                    g_sc_word_off: base_w + lay.gate_sc_words,
                                    u_qs_word_off: base_w + lay.gate_words,
                                    u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                    x_vec4_off: exp_in_off / 4,
                                    y_f32_off: self.off_exp_act + k_off,
                                    batch: 1,
                                    y_row_stride: moe_inter,
                                    idx_off: 0xFFFF_FFFF,
                                },
                                ((moe_inter + 3) / 4).min(65535),
                                1,
                                1,
                            )?;
                        }
                        ExpertDType::Q2G32 => {
                            let push = Q2g32GemvGluPush {
                                rows: moe_inter,
                                cols: hs,
                                g_qs_word_off: base_w,
                                g_sc_word_off: base_w + lay.gate_sc_words,
                                u_qs_word_off: base_w + lay.gate_words,
                                u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                x_vec4_off: exp_in_off / 4,
                                y_f32_off: self.off_exp_act + k_off,
                                mode: 0,
                            };
                            vk.cmd_q2g32_gemv_glu(eslab, &self.act_buf, &self.act_buf, &push)?;
                        }
                        ExpertDType::Q3G32 => {
                            vk.dispatch(
                                &vk.p_q3g32_moe_gemm_glu,
                                &[eslab, &self.act_buf, &self.act_buf, &self.act_buf],
                                &Q3g32GemmGluPush {
                                    rows: moe_inter,
                                    cols: hs,
                                    g_qs_word_off: base_w,
                                    g_hi1_word_off: base_w + lay.gate_hi1_words,
                                    g_sc_word_off: base_w + lay.gate_sc_words,
                                    u_qs_word_off: base_w + lay.gate_words,
                                    u_hi1_word_off: base_w + lay.gate_words + lay.gate_hi1_words,
                                    u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                    x_vec4_off: exp_in_off / 4,
                                    y_f32_off: self.off_exp_act + k_off,
                                    batch: 1,
                                    y_row_stride: moe_inter,
                                    idx_off: 0xFFFF_FFFF,
                                },
                                ((moe_inter + 3) / 4).min(65535),
                                1,
                                1,
                            )?;
                        }
                        ExpertDType::Q4G32 => {
                            let push = Q4GemvGluPush {
                                rows: moe_inter,
                                cols: hs,
                                g_qs_word_off: base_w,
                                g_sc_word_off: base_w + lay.gate_sc_words,
                                u_qs_word_off: base_w + lay.gate_words,
                                u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                x_vec4_off: exp_in_off / 4,
                                y_f32_off: self.off_exp_act + k_off,
                                mode: 0,
                            };
                            vk.dispatch_q4_gemv_glu(eslab, &self.act_buf, &self.act_buf, &push)?;
                        }
                    }
                }
            }
        } else {
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                let (slab_idx, byte_off) = exp_locs[k];
                let eslab = &self.expert_cache.slabs[slab_idx];
                let base_w = (byte_off / 4) as u32;
                let k_off = (k as u32) * moe_inter;
                vk.dispatch(
                    p_gate,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: moe_inter, cols: hs,
                        w_word_off: base_w, x_f32_off: self.off_mixed, y_f32_off: self.off_exp_gate + k_off, alpha: 1.0,
                    },
                    (moe_inter + 3) / 4, 1, 1,
                )?;
                vk.dispatch(
                    p_up,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: moe_inter, cols: hs,
                        w_word_off: base_w + gguf_gate_words, x_f32_off: self.off_mixed, y_f32_off: self.off_exp_up + k_off, alpha: 1.0,
                    },
                    (moe_inter + 3) / 4, 1, 1,
                )?;
            }
        }
        vk.barrier();
        if vk.is_profiling() {
            vk.prof_mark(if l < 22 { "dec_w1_lo" } else { "dec_w1_hi" });
        }

        // Wave 2a: SwiGLU needed ONLY for non-.aegon GGUF Q2_K/Q4_K experts (already fused for all .aegon formats!)
        if !en.is_aegon() && mask != 0 {
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                let k_off = (k as u32) * moe_inter;
                vk.dispatch(
                    &vk.p_act_mul,
                    &[&self.act_buf, &self.act_buf, &self.act_buf],
                    &ActMulPush { count: moe_inter, a_off: self.off_exp_gate + k_off, b_off: self.off_exp_up + k_off, d_off: self.off_exp_act + k_off, mode: 0, alpha: 1.0, b_stride: 0 },
                    (moe_inter + 63) / 64, 1, 1,
                )?;
            }
            vk.barrier();
        }

        // Wave 2b: In-place FWHT rotation for down-projection inputs (concurrently across shared + active experts!)
        let rot_shexp_down = run_shared && layer.shexp_down.had_log2 > 0;
        let rot_exps_down = en.is_aegon() && en.exps_had > 0 && mask != 0;
        if rot_shexp_down || rot_exps_down {
            if rot_shexp_down {
                vk.cmd_fwht(
                    &self.act_buf,
                    &self.act_buf,
                    self.off_shexp_act,
                    self.off_shexp_act,
                    layer.shexp_down.cols,
                    layer.shexp_down.had_log2,
                )?;
            }
            if rot_exps_down {
                for k in 0..top_k {
                    if (mask & (1u16 << k)) == 0 {
                        continue;
                    }
                    let k_off = self.off_exp_act + (k as u32) * moe_inter;
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, k_off, k_off, moe_inter, en.exps_had)?;
                }
            }
            vk.barrier();
            if vk.is_profiling() {
                vk.prof_mark("dec_w2b_fwht");
            }
        }

        // Wave 3: Shared Expert down + selected routed experts down concurrently!
        if run_shared {
            vk.dispatch_mat_gemv(
                slab,
                &layer.shexp_down,
                None,
                &self.act_buf,
                &self.act_buf,
                self.off_shexp_act / 4,
                self.off_moe_acc,
                1.0,
                0,
            )?;
        }
        if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) == 0 {
                    continue;
                }
                let lay = &model.expert_layouts[dt.fmt_id() as usize];
                for k in 0..top_k {
                    if (mask & (1u16 << k)) == 0 || en.dtype_of(selected[k].0) != dt {
                        continue;
                    }
                    let (slab_idx, byte_off) = exp_locs[k];
                    let eslab = &self.expert_cache.slabs[slab_idx];
                    let base_w = (byte_off / 4) as u32;
                    let d_base = base_w + lay.gate_words + lay.up_words;
                    let x_vec4_off = (self.off_exp_act + (k as u32) * moe_inter) / 4;
                    let y_f32_off = self.off_exp_down + (k as u32) * hs;
                    match dt {
                        ExpertDType::Q2G64 => {
                            vk.dispatch(
                                &vk.p_q2g64_moe_gemv,
                                &[eslab, &self.act_buf, &self.act_buf],
                                &Q2g32GemvPush {
                                    rows: hs,
                                    cols: moe_inter,
                                    qs_word_off: d_base,
                                    sc_word_off: d_base + lay.down_sc_words,
                                    x_vec4_off,
                                    y_f32_off,
                                    alpha: 1.0,
                                    add_to_y: 0,
                                },
                                ((hs + 15) / 16).min(65535),
                                1,
                                1,
                            )?;
                        }
                        ExpertDType::Q2G32 => {
                            let push = Q2g32GemvPush {
                                rows: hs,
                                cols: moe_inter,
                                qs_word_off: d_base,
                                sc_word_off: d_base + lay.down_sc_words,
                                x_vec4_off,
                                y_f32_off,
                                alpha: 1.0,
                                add_to_y: 0,
                            };
                            vk.cmd_q2g32_gemv(eslab, &self.act_buf, &self.act_buf, &push)?;
                        }
                        ExpertDType::Q3G32 => {
                            vk.dispatch(
                                &vk.p_q3g32_moe_gemv,
                                &[eslab, &self.act_buf, &self.act_buf],
                                &Q3g32GemvPush {
                                    rows: hs,
                                    cols: moe_inter,
                                    qs_word_off: d_base,
                                    hi1_word_off: d_base + lay.down_hi1_words,
                                    sc_word_off: d_base + lay.down_sc_words,
                                    x_vec4_off,
                                    y_f32_off,
                                    alpha: 1.0,
                                    add_to_y: 0,
                                },
                                ((hs + 15) / 16).min(65535),
                                1,
                                1,
                            )?;
                        }
                        ExpertDType::Q4G32 => {
                            let push = Q4GemvPush {
                                rows: hs,
                                cols: moe_inter,
                                qs_word_off: d_base,
                                sc_word_off: d_base + lay.down_sc_words,
                                x_vec4_off,
                                y_f32_off,
                                alpha: 1.0,
                                add_to_y: 0,
                            };
                            vk.dispatch_q4_gemv(eslab, &self.act_buf, &self.act_buf, &push)?;
                        }
                    }
                }
            }
        } else {
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                let (slab_idx, byte_off) = exp_locs[k];
                let eslab = &self.expert_cache.slabs[slab_idx];
                let base_w = (byte_off / 4) as u32;
                vk.dispatch(
                    p_down,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: hs, cols: moe_inter,
                        w_word_off: base_w + gguf_gate_words + gguf_up_words,
                        x_f32_off: self.off_exp_act + (k as u32) * moe_inter,
                        y_f32_off: self.off_exp_down + (k as u32) * hs,
                        alpha: 1.0,
                    },
                    (hs + 3) / 4, 1, 1,
                )?;
            }
        }
        Ok(())
    }

    fn run_ple_layer(&mut self, token_id: u32, ple_w: &PleLayerWeights) -> Result<(), String> {
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        let h_per = cfg.ple_heads_per_ngram;
        let h_dim = cfg.ple_head_dim;

        let ple_st = self.ple_state.as_mut().ok_or("missing PLE state")?;
        let t0 = token_id as u64;
        let t1 = ple_st.prev_tokens[1] as u64;
        let t2 = ple_st.prev_tokens[0] as u64;
        if token_id == cfg.ple_eos_token_id {
            ple_st.prev_tokens = [cfg.ple_eos_token_id; 2];
        } else {
            ple_st.prev_tokens[0] = ple_st.prev_tokens[1];
            ple_st.prev_tokens[1] = token_id;
        }
        let m0 = cfg.ple_layer_multipliers[0];
        let m1 = cfg.ple_layer_multipliers[1];
        let m2 = cfg.ple_layer_multipliers[2];
        let mix_bi = (t0.wrapping_mul(m0)) ^ (t1.wrapping_mul(m1));
        let mix_tri = mix_bi ^ (t2.wrapping_mul(m2));
        let mut rows = [0usize; 32];
        for h in 0..h_per {
            rows[h] = ((mix_bi % cfg.ple_head_vocab_sizes[h]) + cfg.ple_head_offsets[h]) as usize;
        }
        for h in 0..h_per {
            let gh = h_per + h;
            rows[gh] = ((mix_tri % cfg.ple_head_vocab_sizes[gh]) + cfg.ple_head_offsets[gh]) as usize;
        }
        match model.weights.matrix("per_layer_token_embd.weight") {
            Ok(TensorView::Gguf { ggml_type, bytes, rows: n_rows, cols }) => {
                if let Ok(stride) = ggml_type.row_bytes(cols) {
                    for gh in 0..(2 * h_per) {
                        let r = rows[gh].min(n_rows - 1);
                        madvise_willneed(unsafe { bytes.as_ptr().add(r * stride) }, stride);
                    }
                }
            }
            Ok(TensorView::AegonQ4RowPacked { bytes, rows: n_rows, cols }) => {
                let stride = aegon_core::quant::q4_row_stride_bytes(cols);
                for gh in 0..(2 * h_per) {
                    let r = rows[gh].min(n_rows - 1);
                    madvise_willneed(unsafe { bytes.as_ptr().add(r * stride) }, stride);
                }
            }
            _ => {}
        }
        for gh in 0..(2 * h_per) {
            model.weights.lookup_row_f32(
                "per_layer_token_embd.weight",
                rows[gh],
                &mut self.ple_emb[gh * h_dim..(gh + 1) * h_dim],
            )?;
        }
        let emb_dim = self.ple_emb.len();
        quantize_act_q8_g32(&self.ple_emb, &mut self.act_q[..emb_dim], &mut self.act_sc[..emb_dim / 32], &mut self.act_sum[..emb_dim / 32]);
        let kp_v = model.weights.matrix(&ple_w.key_proj)?;
        gemv_view_pool(&self.pool, kp_v, &self.ple_emb, &self.act_q[..emb_dim], &self.act_sc[..emb_dim / 32], &self.act_sum[..emb_dim / 32], &mut self.ple_key);
        let vp_v = model.weights.matrix(&ple_w.value_proj)?;
        gemv_view_pool(&self.pool, vp_v, &self.ple_emb, &self.act_q[..emb_dim], &self.act_sc[..emb_dim / 32], &self.act_sum[..emb_dim / 32], &mut self.ple_val);
        group_rmsnorm(&self.ple_key, &ple_w.norm_key, hs, eps, &mut self.ple_key_n);
        group_rmsnorm(&self.h_streams_host, &ple_w.norm_query, hs, eps, &mut self.ple_query_n);
        let inv_sqrt_hs = 1.0 / (hs as f32).sqrt();
        for s in 0..hc {
            let off = s * hs;
            let mut dot = 0.0f32;
            for d in 0..hs { dot += self.ple_key_n[off + d] * self.ple_query_n[off + d]; }
            let g_raw = dot * inv_sqrt_hs;
            let g_sign = if g_raw > 0.0 { 1.0 } else if g_raw < 0.0 { -1.0 } else { 0.0 };
            let sig = sigmoid(g_raw.abs().max(1e-6).sqrt() * g_sign);
            for d in 0..hs { self.ple_gv[off + d] = sig * self.ple_val[d]; }
        }
        group_rmsnorm(&self.ple_gv, &ple_w.norm_conv, hs, eps, &mut self.ple_gv_n);
        let ple_st = self.ple_state.as_mut().unwrap();
        let k_sz = cfg.ple_conv_kernel;
        let dil = ple_st.dilation;
        let st_len = ple_st.state_len;
        let r0 = ple_st.ring_pos;
        let r1 = (r0 + dil) % st_len;
        let r2 = (r0 + 2 * dil) % st_len;
        let h0 = &ple_st.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs];
        let h1 = &ple_st.conv_hist[r1 * hc_hs..(r1 + 1) * hc_hs];
        let h2 = &ple_st.conv_hist[r2 * hc_hs..(r2 + 1) * hc_hs];
        for c in 0..hc_hs {
            let w = &ple_w.conv1d[c * k_sz..(c + 1) * k_sz];
            let conv = w[0] * h0[c] + w[1] * h1[c] + w[2] * h2[c] + w[3] * self.ple_gv_n[c];
            self.h_streams_host[c] += self.ple_gv[c] + silu(conv);
        }
        ple_st.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs].copy_from_slice(&self.ple_gv_n);
        ple_st.ring_pos = (r0 + 1) % st_len;
        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let _ = self.expert_cache.maybe_check_t2_pressure(self.pinned_bytes());
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let top_k = cfg.num_experts_per_tok;
        let moe_inter = cfg.moe_intermediate_size as u32;

        // 1. Token embedding -> repeat across 4 HC streams -> io_buf[0..hc_hs]
        model.weights.lookup_row_f32("token_embd.weight", token_id as usize, &mut self.emb_tmp)?;
        for s in 0..hc {
            self.h_streams_host[s * hs..(s + 1) * hs].copy_from_slice(&self.emb_tmp);
        }
        unsafe {
            ptr::copy_nonoverlapping(self.h_streams_host.as_ptr() as *const u8, self.io_buf.mapped, hc_hs * 4);
        }

        let mut selected = [(0usize, 0.0f32); 16];
        let mut exp_locs = [(0usize, 0usize); 16];
        let mut stg_copies: Vec<StagingCopy> = Vec::with_capacity(top_k);
        let mut pf_stg_copies: Vec<StagingCopy> = Vec::with_capacity(top_k);
        let mut pending_slots: Vec<PendingSlotInfo> = Vec::with_capacity(top_k);
        let mut trunk_already_run = false;

        let overlap_enabled = std::env::var("AEGON_VK_MOE_OVERLAP")
            .map(|v| v != "0")
            .unwrap_or(true);
        let all_mask = ((1u32 << top_k) - 1) as u16;
        let _ = moe_inter;

        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    let t_ple = std::time::Instant::now();
                    unsafe {
                        ptr::copy_nonoverlapping(self.io_buf.mapped as *const f32, self.h_streams_host.as_mut_ptr(), hc_hs);
                    }
                    self.run_ple_layer(token_id, ple_w)?;
                    unsafe {
                        ptr::copy_nonoverlapping(self.h_streams_host.as_ptr() as *const u8, self.io_buf.mapped, hc_hs * 4);
                    }
                    if self.profile { self.prof_ple_us += t_ple.elapsed().as_micros() as u64; }
                }
                let t_gpu = std::time::Instant::now();
                let do_vk_prof = vk.is_profiling();
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                vk.cmd_copy(&self.io_buf, 0, &self.act_buf, self.off_h_streams as usize * 4, hc_hs * 4);
                vk.barrier_transfer();
                self.record_layer_trunk(l, pos)?;
                if do_vk_prof { vk.prof_mark("dec_trunk_solo"); }
                vk.submit_and_wait()?;
                if do_vk_prof {
                    if let Some((_, phases)) = vk.prof_collect_ms() {
                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                    }
                }
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            }

            // Read back 256 router logits + 1 shared-expert gate scalar from io_buf
            let (sh_scale, top_slice) = {
                let r_slice = unsafe {
                    std::slice::from_raw_parts(
                        (self.io_buf.mapped as *const f32).add(self.io_router_f32 as usize),
                        cfg.num_experts,
                    )
                };
                let sh_dot = unsafe {
                    *(self.io_buf.mapped as *const f32).add(self.io_shdot_f32 as usize)
                };
                let max_r = r_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut probs = [0.0f32; 256];
                let mut sum_r = 0.0f32;
                for (i, &v) in r_slice.iter().enumerate() {
                    let e = (v - max_r).exp();
                    probs[i] = e;
                    sum_r += e;
                }
                let inv_r = 1.0 / sum_r;
                for k in 0..top_k {
                    selected[k] = (0, f32::NEG_INFINITY);
                }
                for (eid, &p_raw) in probs[..cfg.num_experts].iter().enumerate() {
                    let p = p_raw * inv_r;
                    if p > selected[top_k - 1].1 {
                        let mut ins = top_k - 1;
                        while ins > 0 && p > selected[ins - 1].1 {
                            selected[ins] = selected[ins - 1];
                            ins -= 1;
                        }
                        selected[ins] = (eid, p);
                    }
                }
                if self.recording_prefill_preds {
                    let slot_vec = &mut self.prefill_last_preds[l];
                    slot_vec.clear();
                    for &(eid, raw_p) in &selected[..top_k] {
                        slot_vec.push((eid as u32, raw_p));
                    }
                }
                let top_sum: f32 = selected[..top_k].iter().map(|&(_, w)| w).sum();
                let inv_t = if top_sum > 0.0 { 1.0 / top_sum } else { 1.0 };
                for pair in &mut selected[..top_k] {
                    pair.1 *= inv_t;
                }
                (sigmoid(sh_dot), &selected[..top_k])
            };

            // Snapshot layer l's HC-mixed hidden state BEFORE submitting any GPU batch that writes io_buf!
            if let Some(cal) = &mut self.cal_dump {
                let x_slice = unsafe {
                    std::slice::from_raw_parts(
                        (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize),
                        hs,
                    )
                };
                cal.record_token(l, x_slice, top_slice, 1.0)?;
            }
            if self.lookahead && l + 1 < cfg.num_hidden_layers {
                unsafe {
                    let src = (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize);
                    ptr::copy_nonoverlapping(src, self.pred_hidden.as_mut_ptr(), hs);
                }
            }

            // Copy top_k router weights into io_buf for 1-dispatch GPU MoE reduction
            unsafe {
                let w_dst = (self.io_buf.mapped as *mut f32).add(self.io_exp_w_f32 as usize);
                for k in 0..top_k {
                    *w_dst.add(k) = top_slice[k].1;
                }
            }

            // Phase 1 (< 2 us): partition hits / prefetch-pending / misses via ExpertCache::plan_single
            let en = &model.expert_names[l];
            if vk.is_profiling() && en.is_aegon() {
                for &(eid, _) in top_slice {
                    self.vk_prof_dec_assigns[en.dtype_of(eid).fmt_id() as usize] += 1;
                }
            }
            self.total_routed_assignments += top_k as u64;
            self.total_unique_expert_reads += top_k as u64;
            let (hit_mask, miss_jobs, n_misses) = self.expert_cache.plan_resolve(
                &model.weights,
                l,
                en,
                top_slice,
                &mut exp_locs[..top_k],
                &mut stg_copies,
                &mut pending_slots,
            )?;
            let miss_mask = all_mask & !hit_mask;
            pf_stg_copies.clear();

            if (n_misses > 0 || !pending_slots.is_empty()) && overlap_enabled {
                // ASYNC OVERLAP: launch GPU Batch A (Shared Expert + all HIT experts) WHILE CPU
                // reads missed experts + waits on any in-flight PrefetchPending slots in parallel!
                let t_gpu = std::time::Instant::now();
                let do_vk_prof = vk.is_profiling();
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                vk.cmd_copy(&self.io_buf, self.io_exp_w_f32 as usize * 4, &self.act_buf, self.off_exp_w as usize * 4, top_k * 4);
                vk.barrier_transfer();
                if do_vk_prof { vk.prof_mark("dec_upload"); }
                self.record_experts_subset(l, true, hit_mask, top_slice, &exp_locs[..top_k])?;
                if do_vk_prof { vk.prof_mark(if l < 22 { "dec_w3_lo" } else { "dec_w3_hi" }); }
                vk.submit_async()?;

                let t_miss = std::time::Instant::now();
                if n_misses > 0 {
                    self.expert_cache
                        .execute_miss_jobs(&self.pool, &miss_jobs[..n_misses])?;
                }
                for info in pending_slots.drain(..) {
                    self.expert_cache.finish_pending_slot(
                        &model.weights,
                        l,
                        en,
                        info,
                        &mut pf_stg_copies,
                    )?;
                }
                if self.profile { self.prof_miss_us += t_miss.elapsed().as_micros() as u64; }

                vk.wait_fence()?;
                if do_vk_prof {
                    if let Some((_, phases)) = vk.prof_collect_ms() {
                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                    }
                }

                // GPU Batch B: readback evicted dGPU slots -> upload staging (dGPU only) + run remaining experts + reduce + inject + next trunk!
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                if !stg_copies.is_empty() || !pf_stg_copies.is_empty() {
                    self.expert_cache
                        .record_dgpu_demote_copies(&stg_copies, &pf_stg_copies);
                    for c in &stg_copies {
                        vk.cmd_copy(&self.expert_cache.staging, c.src_off, &self.expert_cache.slabs[c.dst_slab], c.dst_off, c.len);
                    }
                    for c in &pf_stg_copies {
                        vk.cmd_copy(&self.expert_cache.prefetch_staging, c.src_off, &self.expert_cache.slabs[c.dst_slab], c.dst_off, c.len);
                    }
                    vk.barrier_transfer();
                    if do_vk_prof { vk.prof_mark("dec_upload"); }
                }
                self.record_experts_subset(l, false, miss_mask, top_slice, &exp_locs[..top_k])?;
                vk.barrier();
                if do_vk_prof { vk.prof_mark(if l < 22 { "dec_w3_lo" } else { "dec_w3_hi" }); }

                // Wave 4: ONE fused shared-expert scale + top_k MoE reduction + 4-stream HC injection!
                vk.dispatch(
                    &vk.p_hc_ops,
                    &[&self.act_buf],
                    &HcOpsPush {
                        mode: 5, hs: hs as u32, hc: hc as u32, lr: top_k as u32,
                        a_off: self.off_moe_acc, b_off: self.off_exp_down, c_off: self.off_exp_w, d_off: self.off_h_streams, alpha: sh_scale,
                    },
                    (hs as u32 + 63) / 64, 1, 1,
                )?;
                vk.barrier();
                if do_vk_prof { vk.prof_mark("dec_reduce"); }

                let can_fuse_next = (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
                if can_fuse_next {
                    self.record_layer_trunk(l + 1, pos)?;
                    trunk_already_run = true;
                } else if l + 1 < cfg.num_hidden_layers {
                    vk.barrier_transfer();
                    vk.cmd_copy(&self.act_buf, self.off_h_streams as usize * 4, &self.io_buf, 0, hc_hs * 4);
                    trunk_already_run = false;
                } else if compute_logits {
                    self.record_hc_mix(vk, &model.lm_slab, model.output_hc_norm_f32, model.output_hc_down, model.output_hc_up, false)?;
                    let lm_had = model.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
                    let lm_x = if lm_had > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_rot, hs as u32, lm_had)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_mixed
                    };
                    for chunk in &model.lm_chunks {
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &self.act_buf,
                            &self.io_buf,
                            lm_x / 4,
                            self.io_logits_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                    trunk_already_run = false;
                }
                if do_vk_prof { vk.prof_mark(if can_fuse_next { "dec_trunk_fused" } else { "dec_lm_or_copy" }); }
                vk.submit_async()?;
                // Overlap L+1 router prediction & async UFS prefetch submission with GPU Batch B + L+1 trunk!
                self.expert_cache.retire_stale_prefetches(l);
                self.submit_next_layer_lookahead(&model, l);
                vk.wait_fence()?;
                if do_vk_prof {
                    if let Some((_, phases)) = vk.prof_collect_ms() {
                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                    }
                }
                self.expert_cache.finish_dgpu_demotes();
                self.expert_cache.release_pf_staging();
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            } else {
                // Zero-miss fast path (or overlap disabled): ONE single GPU submission!
                if n_misses > 0 || !pending_slots.is_empty() {
                    let t_miss = std::time::Instant::now();
                    if n_misses > 0 {
                        self.expert_cache
                            .execute_miss_jobs(&self.pool, &miss_jobs[..n_misses])?;
                    }
                    for info in pending_slots.drain(..) {
                        self.expert_cache.finish_pending_slot(
                            &model.weights,
                            l,
                            en,
                            info,
                            &mut pf_stg_copies,
                        )?;
                    }
                    if self.profile { self.prof_miss_us += t_miss.elapsed().as_micros() as u64; }
                }

                let t_gpu = std::time::Instant::now();
                let do_vk_prof = vk.is_profiling();
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                vk.cmd_copy(&self.io_buf, self.io_exp_w_f32 as usize * 4, &self.act_buf, self.off_exp_w as usize * 4, top_k * 4);
                if !stg_copies.is_empty() || !pf_stg_copies.is_empty() {
                    self.expert_cache
                        .record_dgpu_demote_copies(&stg_copies, &pf_stg_copies);
                    for c in &stg_copies {
                        vk.cmd_copy(&self.expert_cache.staging, c.src_off, &self.expert_cache.slabs[c.dst_slab], c.dst_off, c.len);
                    }
                    for c in &pf_stg_copies {
                        vk.cmd_copy(&self.expert_cache.prefetch_staging, c.src_off, &self.expert_cache.slabs[c.dst_slab], c.dst_off, c.len);
                    }
                }
                vk.barrier_transfer();
                if do_vk_prof { vk.prof_mark("dec_upload"); }

                self.record_experts_subset(l, true, all_mask, top_slice, &exp_locs[..top_k])?;
                vk.barrier();
                if do_vk_prof { vk.prof_mark(if l < 22 { "dec_w3_lo" } else { "dec_w3_hi" }); }

                vk.dispatch(
                    &vk.p_hc_ops,
                    &[&self.act_buf],
                    &HcOpsPush {
                        mode: 5, hs: hs as u32, hc: hc as u32, lr: top_k as u32,
                        a_off: self.off_moe_acc, b_off: self.off_exp_down, c_off: self.off_exp_w, d_off: self.off_h_streams, alpha: sh_scale,
                    },
                    (hs as u32 + 63) / 64, 1, 1,
                )?;
                vk.barrier();
                if do_vk_prof { vk.prof_mark("dec_reduce"); }

                let can_fuse_next = (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
                if can_fuse_next {
                    self.record_layer_trunk(l + 1, pos)?;
                    trunk_already_run = true;
                } else if l + 1 < cfg.num_hidden_layers {
                    vk.barrier_transfer();
                    vk.cmd_copy(&self.act_buf, self.off_h_streams as usize * 4, &self.io_buf, 0, hc_hs * 4);
                    trunk_already_run = false;
                } else if compute_logits {
                    self.record_hc_mix(vk, &model.lm_slab, model.output_hc_norm_f32, model.output_hc_down, model.output_hc_up, false)?;
                    let lm_had = model.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
                    let lm_x = if lm_had > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_rot, hs as u32, lm_had)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_mixed
                    };
                    for chunk in &model.lm_chunks {
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &self.act_buf,
                            &self.io_buf,
                            lm_x / 4,
                            self.io_logits_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                    trunk_already_run = false;
                }
                if do_vk_prof { vk.prof_mark(if can_fuse_next { "dec_trunk_fused" } else { "dec_lm_or_copy" }); }
                vk.submit_async()?;
                self.expert_cache.retire_stale_prefetches(l);
                self.submit_next_layer_lookahead(&model, l);
                vk.wait_fence()?;
                if do_vk_prof {
                    if let Some((_, phases)) = vk.prof_collect_ms() {
                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                    }
                }
                self.expert_cache.finish_dgpu_demotes();
                self.expert_cache.release_pf_staging();
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            }
        }

        self.pos += 1;
        if vk.is_profiling() {
            self.vk_prof_dec_toks += 1;
        }
        if self.profile {
            self.prof_tokens += 1;
        }
        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
            }
            self.logits_valid = true;
            if self.logits_hash_enabled {
                self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
                self.logits_hash_steps += 1;
            }
        } else {
            self.logits_valid = false;
        }
        Ok(())
    }

    /// Whether to use INT8 DP4A Q8-quantized activations in batched Qwen4 MoE prefill (`B >= 8`).
    /// Off by default because Qwen4-35B-A3B has 40 layers of 256-expert top-8 routing where Q8
    /// activation noise flips marginal router choices; opt-in via `AEGON_VK_MOE_DP4A=1`.
    /// Speculative verify (`B <= 4`) ALWAYS uses exact FP32 multi-token GEMM for lossless `--temp 0`.
    #[inline]
    fn use_moe_dp4a(vk: &VkContext, b_u: u32) -> bool {
        b_u >= 8
            && vk.p_q4_gemm_dp4a.is_some()
            && std::env::var("AEGON_VK_MOE_DP4A")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
    }

    #[inline]
    fn use_q4_dp4a(vk: &VkContext, b_u: u32) -> bool {
        Self::use_moe_dp4a(vk, b_u) && !(b_u >= 8 && vk.p_q4_gemm_f16.is_some())
    }

    #[inline]
    fn mat_uses_dp4a(vk: &VkContext, m: &MatSlice, b_u: u32) -> bool {
        match m.kind {
            MatKind::Q4G32 => Self::use_q4_dp4a(vk, b_u),
            // Keep DP4A for prefill (b_u >= 8) so Q3/Q2-trunk prefill speed is preserved;
            // speculative verify (b_u < 8) always uses exact FP32 activations.
            _ => b_u >= 8 && m.needs_dp4a_quant(vk, b_u),
        }
    }

    fn prepare_trunk_batch_input(
        vk: &VkContext,
        ws: &BatchWorkspace,
        x_f32_off: u32,
        cols: u32,
        b_u: u32,
        mats: &[&MatSlice],
    ) -> Result<u32, String> {
        let had_log2 = mats.first().map(|m| m.had_log2).unwrap_or(0);
        let any_dp4a = mats.iter().any(|m| Self::mat_uses_dp4a(vk, m, b_u));
        let any_f32 = mats.iter().any(|m| !Self::mat_uses_dp4a(vk, m, b_u));
        let total_elems = b_u * cols;
        if had_log2 == 0 {
            if any_dp4a {
                vk.cmd_quant_act(
                    &ws.act_buf,
                    &ws.q_buf,
                    &ws.m_buf,
                    x_f32_off,
                    ws.q_trunk_u4 * 4,
                    ws.m_trunk_v2,
                    total_elems,
                    0,
                )?;
                vk.barrier();
            }
            Ok(x_f32_off)
        } else if any_dp4a && !any_f32 {
            vk.cmd_quant_act(
                &ws.act_buf,
                &ws.q_buf,
                &ws.m_buf,
                x_f32_off,
                ws.q_trunk_u4 * 4,
                ws.m_trunk_v2,
                total_elems,
                had_log2,
            )?;
            vk.barrier();
            Ok(x_f32_off)
        } else {
            vk.cmd_fwht(&ws.act_buf, &ws.act_buf, x_f32_off, ws.off_rot, total_elems, had_log2)?;
            vk.barrier();
            if any_dp4a {
                vk.cmd_quant_act(
                    &ws.act_buf,
                    &ws.q_buf,
                    &ws.m_buf,
                    ws.off_rot,
                    ws.q_trunk_u4 * 4,
                    ws.m_trunk_v2,
                    total_elems,
                    0,
                )?;
                vk.barrier();
            }
            Ok(ws.off_rot)
        }
    }

    fn dispatch_mat_gemm_batch(
        vk: &VkContext,
        ws: &BatchWorkspace,
        slab: &VkBuf,
        mat: MatSlice,
        x_f32_off: u32,
        out_buf: &VkBuf,
        y_f32_off: u32,
        b_u: u32,
        y_row_stride: u32,
    ) -> Result<(), String> {
        if mat.rows == 0 || b_u == 0 {
            return Ok(());
        }
        if mat.kind != MatKind::Q4G32 {
            if b_u >= 8 {
                return vk.dispatch_mat_gemm(
                    slab,
                    &mat,
                    None,
                    &ws.act_buf,
                    &ws.q_buf,
                    &ws.m_buf,
                    out_buf,
                    x_f32_off,
                    y_f32_off,
                    b_u,
                    y_row_stride,
                );
            }
            return match mat.kind {
                MatKind::Q3G32 => vk.dispatch(
                    &vk.p_q3g32_moe_gemm,
                    &[slab, &ws.act_buf, out_buf],
                    &Q3g32GemmPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        hi1_word_off: mat.hi1_word_off,
                        sc_word_off: mat.sc_word_off,
                        x_vec4_off: x_f32_off / 4,
                        y_f32_off,
                        batch: b_u,
                        y_row_stride,
                    },
                    ((mat.rows + 15) / 16).min(65535),
                    (b_u + 3) / 4,
                    1,
                ),
                MatKind::Q2G32 => vk.dispatch(
                    &vk.p_q2g32_gemm,
                    &[slab, &ws.act_buf, out_buf],
                    &Q2g32GemmPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        x_vec4_off: x_f32_off / 4,
                        y_f32_off,
                        batch: b_u,
                        y_row_stride,
                    },
                    ((mat.rows + 15) / 16).min(65535),
                    (b_u + 3) / 4,
                    1,
                ),
                MatKind::Q2G64 => vk.dispatch(
                    &vk.p_q2g64_moe_gemm,
                    &[slab, &ws.act_buf, out_buf],
                    &Q2g32GemmPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        x_vec4_off: x_f32_off / 4,
                        y_f32_off,
                        batch: b_u,
                        y_row_stride,
                    },
                    ((mat.rows + 15) / 16).min(65535),
                    (b_u + 3) / 4,
                    1,
                ),
                MatKind::Q4G32 => unreachable!(),
            };
        }
        if Self::use_q4_dp4a(vk, b_u) {
            if b_u >= 8 {
                if let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled {
                    return vk.dispatch(
                        p_tiled,
                        &[slab, &ws.q_buf, &ws.m_buf, out_buf],
                        &Q4GemmDp4aPush {
                            rows: mat.rows,
                            cols: mat.cols,
                            qs_word_off: mat.qs_word_off,
                            sc_word_off: mat.sc_word_off,
                            q_uvec4_off: ws.q_trunk_u4,
                            meta_vec2_off: ws.m_trunk_v2,
                            y_f32_off,
                            batch: b_u,
                            y_row_stride,
                        },
                        ((mat.rows + 31) / 32).min(65535),
                        (b_u + 31) / 32,
                        1,
                    );
                }
            }
            if let Some(p_dp4a) = &vk.p_q4_gemm_dp4a {
                return vk.dispatch(
                    p_dp4a,
                    &[slab, &ws.q_buf, &ws.m_buf, out_buf],
                    &Q4GemmDp4aPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        q_uvec4_off: ws.q_trunk_u4,
                        meta_vec2_off: ws.m_trunk_v2,
                        y_f32_off,
                        batch: b_u,
                        y_row_stride,
                    },
                    ((mat.rows + 3) / 4).min(65535),
                    (b_u + 3) / 4,
                    1,
                );
            }
        }
        if mat.cols == 256 {
            let x_stride_v4 = mat.cols / 4;
            for t in 0..b_u {
                vk.dispatch_q4_gemv(
                    slab,
                    &ws.act_buf,
                    out_buf,
                    &Q4GemvPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        x_vec4_off: x_f32_off / 4 + t * x_stride_v4,
                        y_f32_off: y_f32_off + t * y_row_stride,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                )?;
            }
            return Ok(());
        }
        vk.dispatch(
            &vk.p_q4_gemm_exact,
            &[slab, &ws.act_buf, out_buf],
            &Q4GemmPush {
                rows: mat.rows,
                cols: mat.cols,
                qs_word_off: mat.qs_word_off,
                sc_word_off: mat.sc_word_off,
                x_vec4_off: x_f32_off / 4,
                y_f32_off,
                batch: b_u,
                y_row_stride,
            },
            ((mat.rows + 3) / 4).min(65535),
            (b_u + 3) / 4,
            1,
        )
    }

    fn record_hc_mix_batch(
        &self,
        ws: &BatchWorkspace,
        b_u: u32,
        slab: &VkBuf,
        norm_f32: u32,
        down: MatSlice,
        up: MatSlice,
        has_inject: bool,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let vk = &self.model.vk;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let lr = cfg.hc_lowrank as u32;
        let eps = cfg.rms_norm_eps;

        vk.dispatch(
            &vk.p_rmsnorm_batch,
            &[&ws.act_buf, slab, &ws.act_buf],
            &RmsNormBatchPush {
                group_size: hs,
                tok_stride: hc_hs,
                x_off: ws.off_h_streams,
                w_off: norm_f32,
                y_off: ws.off_hc_norm,
                eps,
            },
            hc,
            b_u,
            1,
        )?;
        vk.barrier();

        let down_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_hc_norm, down.cols, b_u, &[&down])?;
        Self::dispatch_mat_gemm_batch(
            vk,
            ws,
            slab,
            down,
            down_x,
            &ws.act_buf,
            ws.off_hc_down_inj,
            b_u,
            down.rows,
        )?;
        vk.barrier();

        let in_stride = if has_inject { lr + hc } else { lr };
        vk.dispatch(
            &vk.p_hc_ops_batch,
            &[&ws.act_buf, &ws.meta_buf],
            &HcOpsBatchPush {
                mode: 0,
                hs,
                hc,
                lr,
                a_off: ws.off_hc_down_inj,
                b_off: ws.off_hc_down_act,
                c_off: ws.off_hc_inj,
                d_off: 0,
                aux: in_stride,
                meta_sh_off: 0,
                meta_idx_off: 0,
                meta_w_off: 0,
            },
            (in_stride + 63) / 64,
            b_u,
            1,
        )?;
        vk.barrier();

        let up_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_hc_down_act, up.cols, b_u, &[&up])?;
        Self::dispatch_mat_gemm_batch(
            vk,
            ws,
            slab,
            up,
            up_x,
            &ws.act_buf,
            ws.off_hc_up,
            b_u,
            up.rows,
        )?;
        vk.barrier();

        vk.dispatch(
            &vk.p_hc_ops_batch,
            &[&ws.act_buf, &ws.meta_buf],
            &HcOpsBatchPush {
                mode: 1,
                hs,
                hc,
                lr,
                a_off: ws.off_hc_up,
                b_off: ws.off_hc_norm,
                c_off: ws.off_mixed,
                d_off: 0,
                aux: 0,
                meta_sh_off: 0,
                meta_idx_off: 0,
                meta_w_off: 0,
            },
            (hs + 63) / 64,
            b_u,
            1,
        )?;
        vk.barrier();
        Ok(())
    }

    fn record_single_hc_mix_on(
        &self,
        ws: &BatchWorkspace,
        src_h_f32_off: u32,
        slab: &VkBuf,
        norm_f32: u32,
        down: MatSlice,
        up: MatSlice,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let vk = &self.model.vk;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let lr = cfg.hc_lowrank as u32;
        let eps = cfg.rms_norm_eps;

        vk.dispatch(
            &vk.p_rmsnorm,
            &[&ws.act_buf, slab, &ws.act_buf],
            &RmsNormPush {
                group_size: hs,
                x_off: src_h_f32_off,
                w_off: norm_f32,
                y_off: ws.off_hc_norm,
                eps,
            },
            hc,
            1,
            1,
        )?;
        vk.barrier();
        let down_x = if down.had_log2 > 0 {
            vk.cmd_fwht(&ws.act_buf, &ws.act_buf, ws.off_hc_norm, ws.off_rot, down.cols, down.had_log2)?;
            vk.barrier();
            ws.off_rot
        } else {
            ws.off_hc_norm
        };
        vk.dispatch_mat_gemv(
            slab,
            &down,
            None,
            &ws.act_buf,
            &ws.act_buf,
            down_x / 4,
            ws.off_hc_down_inj,
            1.0,
            0,
        )?;
        vk.barrier();
        vk.dispatch(
            &vk.p_hc_ops,
            &[&ws.act_buf],
            &HcOpsPush {
                mode: 0,
                hs,
                hc,
                lr,
                a_off: ws.off_hc_down_inj,
                b_off: ws.off_hc_down_act,
                c_off: ws.off_hc_inj,
                d_off: 0,
                alpha: 1.0,
            },
            (lr + 63) / 64,
            1,
            1,
        )?;
        vk.barrier();
        let up_x = if up.had_log2 > 0 {
            vk.cmd_fwht(&ws.act_buf, &ws.act_buf, ws.off_hc_down_act, ws.off_rot, up.cols, up.had_log2)?;
            vk.barrier();
            ws.off_rot
        } else {
            ws.off_hc_down_act
        };
        vk.dispatch_mat_gemv(
            slab,
            &up,
            None,
            &ws.act_buf,
            &ws.act_buf,
            up_x / 4,
            ws.off_hc_up,
            1.0,
            0,
        )?;
        vk.barrier();
        vk.dispatch(
            &vk.p_hc_ops,
            &[&ws.act_buf],
            &HcOpsPush {
                mode: 1,
                hs,
                hc,
                lr,
                a_off: ws.off_hc_up,
                b_off: ws.off_hc_norm,
                c_off: ws.off_mixed,
                d_off: 0,
                alpha: 1.0,
            },
            (hs + 63) / 64,
            1,
            1,
        )?;
        vk.barrier();
        Ok(())
    }

    fn record_layer_trunk_batch(
        &self,
        ws: &BatchWorkspace,
        l: usize,
        pos0: usize,
        b_u: u32,
        snap_bufs: Option<&[VkBuf]>,
    ) -> Result<(), String> {
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let layer = &m.layers[l];
        let slab = &m.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let qkv_dim = cfg.ssm_qkv_dim() as u32;
        let inner = cfg.ssm_inner_size as u32;
        let qk_dim = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u32;
        let eps = cfg.rms_norm_eps;

        // 1. Batched HC Attn mix -> ws.off_mixed [B, hs] + ws.off_hc_inj [B, hc]
        self.record_hc_mix_batch(
            ws,
            b_u,
            slab,
            layer.hc_attn_norm_f32,
            layer.hc_attn_down,
            layer.hc_attn_up,
            true,
        )?;

        // 2. DeltaNet or Full GQA
        match &layer.spec {
            VkQwen4Spec::DeltaNet {
                qkv_gate,
                beta_alpha_vec4,
                ssm_out,
                ssm_conv1d_f32,
                ssm_a_f32,
                ssm_dt_bias_f32,
                ssm_norm_f32,
                state_conv_f32,
                state_s_f32,
            } => {
                let in_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_mixed, hs, b_u, &[qkv_gate])?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *qkv_gate,
                    in_x,
                    &ws.act_buf,
                    ws.off_qkv_gate,
                    b_u,
                    qkv_gate.rows,
                )?;
                vk.dispatch(
                    &vk.p_f32_gemv,
                    &[slab, &ws.act_buf, &ws.act_buf],
                    &F32GemvPush {
                        rows: 2 * n_vh,
                        cols: hs,
                        w_vec4_off: *beta_alpha_vec4,
                        x_vec4_off: ws.off_mixed / 4,
                        y_f32_off: ws.off_beta_alpha,
                    },
                    2 * n_vh,
                    b_u,
                    1,
                )?;
                vk.barrier();

                if let Some(sbufs) = snap_bufs {
                    // Speculative verify path: step token-by-token and snapshot DeltaNet state after t = 0..b-2
                    let c_bytes = (cfg.ssm_conv_kernel - 1) * (qkv_dim as usize) * 4;
                    let s_bytes =
                        cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
                    let in_stride = qkv_dim + inner;
                    for t in 0..b_u {
                        vk.dispatch(
                            &vk.p_conv_silu,
                            &[&ws.act_buf, slab, &self.state_buf, &ws.act_buf],
                            &ConvSiluPush {
                                qkv_dim,
                                in_off: ws.off_qkv_gate + t * in_stride,
                                w_off: *ssm_conv1d_f32,
                                hist_off: *state_conv_f32,
                                out_off: ws.off_conv + t * qkv_dim,
                                batch: 1,
                            },
                            (qkv_dim + 63) / 64,
                            1,
                            1,
                        )?;
                        vk.barrier();
                        vk.dispatch(
                            &vk.p_deltanet,
                            &[&ws.act_buf, slab, &self.state_buf, &ws.act_buf],
                            &DeltaNetPush {
                                n_kh: cfg.ssm_num_k_heads as u32,
                                n_vh,
                                d_k: cfg.ssm_state_size as u32,
                                d_v: cfg.ssm_v_head_dim() as u32,
                                q_off: ws.off_conv + t * qkv_dim,
                                k_off: ws.off_conv + t * qkv_dim + qk_dim,
                                v_off: ws.off_conv + t * qkv_dim + 2 * qk_dim,
                                z_off: ws.off_qkv_gate + t * in_stride + qkv_dim,
                                alpha_off: ws.off_beta_alpha + t * 2 * n_vh + n_vh,
                                beta_off: ws.off_beta_alpha + t * 2 * n_vh,
                                ssm_a_off: *ssm_a_f32,
                                dt_bias_off: *ssm_dt_bias_f32,
                                ssm_norm_off: *ssm_norm_f32,
                                state_s_off: *state_s_f32,
                                y_off: ws.off_attn_out + t * inner,
                                use_sigmoid_gate: 1,
                                eps,
                                batch: 1,
                                qkv_stride: 0,
                                z_stride: 0,
                                ab_stride: 0,
                            },
                            n_vh,
                            1,
                            1,
                        )?;
                        if t + 1 < b_u {
                            vk.barrier_transfer();
                            let sb = &sbufs[t as usize];
                            vk.cmd_copy(
                                &self.state_buf,
                                *state_conv_f32 as usize * 4,
                                sb,
                                *state_conv_f32 as usize * 4,
                                c_bytes,
                            );
                            vk.cmd_copy(
                                &self.state_buf,
                                *state_s_f32 as usize * 4,
                                sb,
                                *state_s_f32 as usize * 4,
                                s_bytes,
                            );
                            vk.barrier_transfer();
                        } else {
                            vk.barrier();
                        }
                    }
                } else {
                    // Batched prefill path: ONE strided Conv1D+SiLU+Z-extract + ONE L1/L2-resident DeltaNet!
                    vk.dispatch(
                        &vk.p_qwen4_conv_silu,
                        &[&ws.act_buf, slab, &self.state_buf, &ws.act_buf],
                        &Qwen4ConvSiluPush {
                            qkv_dim,
                            z_dim: inner,
                            in_stride: qkv_dim + inner,
                            in_off: ws.off_qkv_gate,
                            w_off: *ssm_conv1d_f32,
                            hist_off: *state_conv_f32,
                            out_off: ws.off_conv,
                            z_out_off: ws.off_z,
                            batch: b_u,
                        },
                        (qkv_dim + inner + 63) / 64,
                        1,
                        1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_deltanet,
                        &[&ws.act_buf, slab, &self.state_buf, &ws.act_buf],
                        &DeltaNetPush {
                            n_kh: cfg.ssm_num_k_heads as u32,
                            n_vh,
                            d_k: cfg.ssm_state_size as u32,
                            d_v: cfg.ssm_v_head_dim() as u32,
                            q_off: ws.off_conv,
                            k_off: ws.off_conv + qk_dim,
                            v_off: ws.off_conv + 2 * qk_dim,
                            z_off: ws.off_z,
                            alpha_off: ws.off_beta_alpha + n_vh,
                            beta_off: ws.off_beta_alpha,
                            ssm_a_off: *ssm_a_f32,
                            dt_bias_off: *ssm_dt_bias_f32,
                            ssm_norm_off: *ssm_norm_f32,
                            state_s_off: *state_s_f32,
                            y_off: ws.off_attn_out,
                            use_sigmoid_gate: 1,
                            eps,
                            batch: b_u,
                            qkv_stride: qkv_dim,
                            z_stride: inner,
                            ab_stride: 2 * n_vh,
                        },
                        n_vh,
                        1,
                        1,
                    )?;
                    vk.barrier();
                }

                let out_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_attn_out, ssm_out.cols, b_u, &[ssm_out])?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *ssm_out,
                    out_x,
                    &ws.act_buf,
                    ws.off_sublayer,
                    b_u,
                    ssm_out.rows,
                )?;
                vk.barrier();
            }
            VkQwen4Spec::FullAttn {
                q,
                k,
                v,
                o,
                q_norm_f32,
                k_norm_f32,
                kv_buf_idx,
                kv_k_q8,
                kv_k_sc,
                kv_v_q8,
                kv_v_sc,
            } => {
                let kvb = &self.kv_bufs[*kv_buf_idx];
                let qkv_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_mixed, hs, b_u, &[q, k, v])?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *q,
                    qkv_x,
                    &ws.act_buf,
                    ws.off_qkv_gate,
                    b_u,
                    q.rows,
                )?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *k,
                    qkv_x,
                    &ws.act_buf,
                    ws.off_k,
                    b_u,
                    k.rows,
                )?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *v,
                    qkv_x,
                    &ws.act_buf,
                    ws.off_v,
                    b_u,
                    v.rows,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_qknorm_rope_q8,
                    &[&ws.act_buf, slab, &ws.act_buf, kvb],
                    &QkNormRopeQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        rope_angles: (cfg.rotary_dim / 2) as u32,
                        rope_pair_stride: (cfg.rotary_dim / 2) as u32,
                        rope_denom: cfg.rotary_dim as u32,
                        q_in_off: ws.off_qkv_gate,
                        k_in_off: ws.off_k,
                        v_in_off: ws.off_v,
                        q_out_off: ws.off_conv,
                        gate_out_off: ws.off_z,
                        q_norm_off: *q_norm_f32,
                        k_norm_off: *k_norm_f32,
                        kv_k_q8_off: *kv_k_q8,
                        kv_k_sc_off: *kv_k_sc,
                        kv_v_q8_off: *kv_v_q8,
                        kv_v_sc_off: *kv_v_sc,
                        kv_slot: pos0 as u32,
                        kv_stride: kv_dim,
                        pos: pos0 as u32,
                        rope_theta: cfg.rope_theta,
                        eps,
                        norm_v: 0,
                    },
                    (cfg.num_attention_heads + cfg.num_key_value_heads) as u32,
                    b_u,
                    1,
                )?;
                vk.barrier();

                vk.dispatch_attn_q8(
                    &ws.act_buf,
                    kvb,
                    &ws.act_buf,
                    &ws.act_buf,
                    &AttnQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        kv_stride: kv_dim,
                        kv_cap: self.max_ctx as u32,
                        is_sliding: 0,
                        start_pos: 0,
                        seq_len: (pos0 + 1) as u32,
                        q_off: ws.off_conv,
                        k_q8_off: *kv_k_q8,
                        k_sc_off: *kv_k_sc,
                        v_q8_off: *kv_v_q8,
                        v_sc_off: *kv_v_sc,
                        gate_off: ws.off_z,
                        out_off: ws.off_attn_out,
                        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                    },
                    b_u,
                    // Same split as plain decode, also for prefill: batched and
                    // token-by-token prompts must give identical results.
                    None,
                )?;
                vk.barrier();

                let o_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_attn_out, o.cols, b_u, &[o])?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *o,
                    o_x,
                    &ws.act_buf,
                    ws.off_sublayer,
                    b_u,
                    o.rows,
                )?;
                vk.barrier();
            }
        }

        // 3. Inject attn output into 4 HC streams
        vk.dispatch(
            &vk.p_hc_ops_batch,
            &[&ws.act_buf, &ws.meta_buf],
            &HcOpsBatchPush {
                mode: 2,
                hs,
                hc,
                lr: 0,
                a_off: ws.off_h_streams,
                b_off: ws.off_sublayer,
                c_off: ws.off_hc_inj,
                d_off: 0,
                aux: 0,
                meta_sh_off: 0,
                meta_idx_off: 0,
                meta_w_off: 0,
            },
            (hc_hs + 63) / 64,
            b_u,
            1,
        )?;
        vk.barrier();

        // 4. Batched HC FFN mix -> ws.off_mixed [B, hs] + ws.off_hc_inj [B, hc]
        self.record_hc_mix_batch(
            ws,
            b_u,
            slab,
            layer.hc_ffn_norm_f32,
            layer.hc_ffn_down,
            layer.hc_ffn_up,
            true,
        )?;

        // 5. Batched Router (exact F32 -> ws.io_buf) + Shared Expert gate scalar (exact F32 -> ws.io_buf)
        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &ws.act_buf, &ws.io_buf],
            &F32GemvPush {
                rows: cfg.num_experts as u32,
                cols: hs,
                w_vec4_off: layer.router_vec4,
                x_vec4_off: ws.off_mixed / 4,
                y_f32_off: ws.io_router_f32,
            },
            cfg.num_experts as u32,
            b_u,
            1,
        )?;
        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &ws.act_buf, &ws.io_buf],
            &F32GemvPush {
                rows: 1,
                cols: hs,
                w_vec4_off: layer.shexp_gate_inp_vec4,
                x_vec4_off: ws.off_mixed / 4,
                y_f32_off: ws.io_shdot_f32,
            },
            1,
            b_u,
            1,
        )?;
        if self.cal_dump.is_some() {
            vk.barrier_transfer();
            vk.cmd_copy(
                &ws.act_buf,
                ws.off_mixed as usize * 4,
                &ws.io_buf,
                ws.io_hidden_f32 as usize * 4,
                (b_u as usize) * (hs as usize) * 4,
            );
        } else if self.lookahead && l + 1 < cfg.num_hidden_layers {
            vk.barrier_transfer();
            // Copy representative token's HC-mixed hidden state (token 0 for verify B<=4, last token for prefill)
            let rep_tok = if b_u <= 4 { 0 } else { b_u - 1 };
            vk.cmd_copy(
                &ws.act_buf,
                (ws.off_mixed + rep_tok * hs) as usize * 4,
                &ws.io_buf,
                ws.io_hidden_f32 as usize * 4,
                hs as usize * 4,
            );
        }
        Ok(())
    }

    #[inline]
    fn dtype_uses_dp4a(vk: &VkContext, b_u: u32, dt: ExpertDType) -> bool {
        if !Self::use_moe_dp4a(vk, b_u) {
            return false;
        }
        match dt {
            ExpertDType::Q2G64 => {
                vk.p_q2g64_gemm_dp4a.is_some() || vk.p_q2g64_gemm_dp4a_tiled.is_some()
            }
            ExpertDType::Q2G32 => {
                vk.p_q2g32_gemm_dp4a.is_some() && vk.p_q2g32_gemm_dp4a_glu.is_some()
            }
            ExpertDType::Q3G32 => {
                vk.p_q3g32_gemm_dp4a.is_some() || vk.p_q3g32_gemm_dp4a_tiled.is_some()
            }
            ExpertDType::Q4G32 => {
                vk.p_q4_gemm_dp4a.is_some() || vk.p_q4_gemm_dp4a_tiled.is_some()
            }
        }
    }

    fn dispatch_q4_expert_dp4a(
        vk: &VkContext,
        eslab: &VkBuf,
        ws: &BatchWorkspace,
        push: &Q4GemmDp4aPush,
    ) -> Result<(), String> {
        if push.batch >= 8 {
            if let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled {
                return vk.dispatch(
                    p_tiled,
                    &[eslab, &ws.q_buf, &ws.m_buf, &ws.act_buf],
                    push,
                    ((push.rows + 31) / 32).min(65535),
                    (push.batch + 31) / 32,
                    1,
                );
            }
        }
        if let Some(p_dp4a) = &vk.p_q4_gemm_dp4a {
            vk.dispatch(
                p_dp4a,
                &[eslab, &ws.q_buf, &ws.m_buf, &ws.act_buf],
                push,
                ((push.rows + 3) / 4).min(65535),
                (push.batch + 3) / 4,
                1,
            )
        } else if let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled {
            vk.dispatch(
                p_tiled,
                &[eslab, &ws.q_buf, &ws.m_buf, &ws.act_buf],
                push,
                ((push.rows + 31) / 32).min(65535),
                (push.batch + 31) / 32,
                1,
            )
        } else {
            Err("Q4_G32 expert DP4A pipeline unavailable".into())
        }
    }

    /// Record Shared Expert (if `run_shared`) + a contiguous wave of grouped routed experts (`groups`).
    /// All groups in `groups` occupy contiguous assignment rows `[wave_a_start .. wave_a_end)` in
    /// `ws.off_exp_act` / `ws.off_exp_down`, enabling 1-dispatch Q8 quantization & zero-race parallelism.
    fn record_moe_groups_wave(
        &self,
        ws: &BatchWorkspace,
        l: usize,
        b_u: u32,
        run_shared: bool,
        do_quant_and_gather: bool,
        n_total_assigns: u32,
        groups: &[VkExpertGroup],
        assign_tok: &[u32],
    ) -> Result<(), String> {
        let model = &self.model;
        let cfg = &model.cfg;
        let vk = &model.vk;
        let layer = &model.layers[l];
        let slab = &model.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let sh_inter = cfg.shared_expert_intermediate_size as u32;
        let moe_inter = cfg.moe_intermediate_size as u32;
        let en = &model.expert_names[l];
        let gguf_gate_words = (en.gate_bytes / 4) as u32;
        let gguf_up_words = (en.up_bytes / 4) as u32;
        let p_gate = if en.gate_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_up = if en.up_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_down = if en.down_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };

        let mut dt_dp4a = [false; 4];
        let mut layer_any_dp4a = false;
        if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) != 0 {
                    let ok = Self::dtype_uses_dp4a(vk, b_u, dt);
                    dt_dp4a[dt.fmt_id() as usize] = ok;
                    layer_any_dp4a |= ok;
                }
            }
        }
        let exps_had = if en.is_aegon() { en.exps_had } else { 0 };
        let exp_in_off = if exps_had > 0 { ws.off_exp_in_rot } else { ws.off_mixed };

        // Step 0 (once per layer): rotate routed expert input (if exps_had > 0), quantize & gather Q8
        // for routed experts (if any format in this layer uses DP4A), and launch Shared Expert gate+up!
        if do_quant_and_gather {
            if exps_had > 0 {
                vk.cmd_fwht(
                    &ws.act_buf,
                    &ws.act_buf,
                    ws.off_mixed,
                    ws.off_exp_in_rot,
                    b_u * hs,
                    exps_had,
                )?;
                vk.barrier();
            }
            if layer_any_dp4a && n_total_assigns > 0 {
                let tot_grp = b_u * (hs / 32);
                vk.dispatch(
                    &vk.p_quant_act,
                    &[&ws.act_buf, &ws.q_buf, &ws.m_buf],
                    &QuantActPush {
                        total_groups: tot_grp,
                        x_vec4_off: exp_in_off / 4,
                        q_word_off: ws.q_trunk_u4 * 4,
                        meta_vec2_off: ws.m_trunk_v2,
                    },
                    (tot_grp + 7) / 8,
                    1,
                    1,
                )?;
                vk.barrier();
                vk.dispatch(
                    &vk.p_moe_gather_q8,
                    &[&ws.q_buf, &ws.m_buf, &ws.meta_buf, &ws.q_buf, &ws.m_buf],
                    &MoeGatherQ8Push {
                        cols: hs,
                        n_assigns: n_total_assigns,
                        src_q_off: ws.q_trunk_u4,
                        src_m_off: ws.m_trunk_v2,
                        idx_off: ws.meta_assign_tok_u32,
                        dst_q_off: ws.q_exp_in_u4,
                        dst_m_off: ws.m_exp_in_v2,
                    },
                    1,
                    n_total_assigns,
                    1,
                )?;
                vk.barrier();
            }
        }
        if run_shared {
            let sh_x = Self::prepare_trunk_batch_input(
                vk,
                ws,
                ws.off_mixed,
                hs,
                b_u,
                &[&layer.shexp_gate, &layer.shexp_up],
            )?;
            Self::dispatch_mat_gemm_batch(
                vk,
                ws,
                slab,
                layer.shexp_gate,
                sh_x,
                &ws.act_buf,
                ws.off_sh_gate,
                b_u,
                layer.shexp_gate.rows,
            )?;
            Self::dispatch_mat_gemm_batch(
                vk,
                ws,
                slab,
                layer.shexp_up,
                sh_x,
                &ws.act_buf,
                ws.off_sh_up,
                b_u,
                layer.shexp_up.rows,
            )?;
            vk.barrier();
            if vk.is_profiling() {
                vk.prof_mark("pre_w0_rot_sh");
            }
        } else if do_quant_and_gather && vk.is_profiling() {
            vk.prof_mark("pre_w0_rot_sh");
        }

        // Compute contiguous assignment span [wave_a_start .. wave_a_end) and wave dtype flags
        let (wave_a_start, wave_a_end, wave_needs_act_mul, wave_needs_down_q8) = if groups.is_empty() {
            (0u32, 0u32, false, false)
        } else {
            let mut a_min = u32::MAX;
            let mut a_max = 0u32;
            let mut need_mul = false;
            let mut need_q8 = false;
            for g in groups {
                a_min = a_min.min(g.a_start);
                a_max = a_max.max(g.a_start + g.m);
                if en.is_aegon() && g.m >= 2 && dt_dp4a[g.dtype.fmt_id() as usize] {
                    need_q8 = true;
                    if g.dtype != ExpertDType::Q2G32 {
                        need_mul = true;
                    }
                }
            }
            (a_min, a_max, need_mul, need_q8)
        };

        // Wave 1: Shared Expert SwiGLU + Routed Expert Gate+Up (+ fused SiLU where available)
        if run_shared {
            vk.dispatch(
                &vk.p_act_mul,
                &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                &ActMulPush {
                    count: b_u * sh_inter,
                    a_off: ws.off_sh_gate,
                    b_off: ws.off_sh_up,
                    d_off: ws.off_sh_act,
                    mode: 0,
                    alpha: 1.0,
                    b_stride: 0,
                },
                (b_u * sh_inter + 63) / 64,
                1,
                1,
            )?;
        }

        if en.is_aegon() {
            // Group dispatches by ExpertDType so consecutive dispatches share the same VkPipeline.
            // On homogeneous layers (single bit in dtype_mask) this visits all groups in original order.
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) == 0 {
                    continue;
                }
                let lay = &model.expert_layouts[dt.fmt_id() as usize];
                let use_dp4a = dt_dp4a[dt.fmt_id() as usize];
                for g in groups {
                    if g.dtype != dt {
                        continue;
                    }
                    let eslab = &self.expert_cache.slabs[g.slab_idx];
                    let base_w = (g.byte_off / 4) as u32;
                    match dt {
                        ExpertDType::Q2G64 => {
                            if g.m >= 2 && use_dp4a {
                                vk.cmd_q2g64_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q2GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w,
                                        sc_word_off: base_w + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_gate + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                                vk.cmd_q2g64_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q2GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w + lay.gate_words,
                                        sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_up + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                            } else {
                                vk.dispatch(
                                    &vk.p_q2g64_moe_gemm_glu,
                                    &[eslab, &ws.act_buf, &ws.act_buf, &ws.meta_buf],
                                    &Q2g32GemmGluPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        g_qs_word_off: base_w,
                                        g_sc_word_off: base_w + lay.gate_sc_words,
                                        u_qs_word_off: base_w + lay.gate_words,
                                        u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        x_vec4_off: exp_in_off / 4,
                                        y_f32_off: ws.off_exp_act + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                        idx_off: ws.meta_assign_tok_u32 + g.a_start,
                                    },
                                    ((moe_inter + 3) / 4).min(65535),
                                    g.m,
                                    1,
                                )?;
                            }
                        }
                        ExpertDType::Q2G32 => {
                            if g.m >= 2 && use_dp4a {
                                vk.cmd_q2g32_gemm_dp4a_glu(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q2g32GemmDp4aGluPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        g_qs_word_off: base_w,
                                        g_sc_word_off: base_w + lay.gate_sc_words,
                                        u_qs_word_off: base_w + lay.gate_words,
                                        u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_act + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                            } else if g.m >= 2 {
                                vk.dispatch(
                                    &vk.p_q2g32_gemm_glu,
                                    &[eslab, &ws.act_buf, &ws.act_buf, &ws.meta_buf],
                                    &Q2g32GemmGluPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        g_qs_word_off: base_w,
                                        g_sc_word_off: base_w + lay.gate_sc_words,
                                        u_qs_word_off: base_w + lay.gate_words,
                                        u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        x_vec4_off: exp_in_off / 4,
                                        y_f32_off: ws.off_exp_act + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                        idx_off: ws.meta_assign_tok_u32 + g.a_start,
                                    },
                                    ((moe_inter + 1) / 2).min(65535),
                                    (g.m + 3) / 4,
                                    1,
                                )?;
                            } else {
                                for a in g.a_start..g.a_start + g.m {
                                    let tok = assign_tok[a as usize];
                                    vk.cmd_q2g32_gemv_glu(
                                        eslab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q2g32GemvGluPush {
                                            rows: moe_inter,
                                            cols: hs,
                                            g_qs_word_off: base_w,
                                            g_sc_word_off: base_w + lay.gate_sc_words,
                                            u_qs_word_off: base_w + lay.gate_words,
                                            u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                            x_vec4_off: (exp_in_off + tok * hs) / 4,
                                            y_f32_off: ws.off_exp_act + a * moe_inter,
                                            mode: 0,
                                        },
                                    )?;
                                }
                            }
                        }
                        ExpertDType::Q3G32 => {
                            if g.m >= 2 && use_dp4a {
                                vk.cmd_q3g32_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q3g32GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w,
                                        hi1_word_off: base_w + lay.gate_hi1_words,
                                        sc_word_off: base_w + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_gate + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                                vk.cmd_q3g32_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q3g32GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w + lay.gate_words,
                                        hi1_word_off: base_w + lay.gate_words + lay.gate_hi1_words,
                                        sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_up + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                            } else {
                                vk.dispatch(
                                    &vk.p_q3g32_moe_gemm_glu,
                                    &[eslab, &ws.act_buf, &ws.act_buf, &ws.meta_buf],
                                    &Q3g32GemmGluPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        g_qs_word_off: base_w,
                                        g_hi1_word_off: base_w + lay.gate_hi1_words,
                                        g_sc_word_off: base_w + lay.gate_sc_words,
                                        u_qs_word_off: base_w + lay.gate_words,
                                        u_hi1_word_off: base_w + lay.gate_words + lay.gate_hi1_words,
                                        u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        x_vec4_off: exp_in_off / 4,
                                        y_f32_off: ws.off_exp_act + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                        idx_off: ws.meta_assign_tok_u32 + g.a_start,
                                    },
                                    ((moe_inter + 3) / 4).min(65535),
                                    g.m,
                                    1,
                                )?;
                            }
                        }
                        ExpertDType::Q4G32 => {
                            if g.m >= 2 && use_dp4a {
                                Self::dispatch_q4_expert_dp4a(
                                    vk,
                                    eslab,
                                    ws,
                                    &Q4GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w,
                                        sc_word_off: base_w + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_gate + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                                Self::dispatch_q4_expert_dp4a(
                                    vk,
                                    eslab,
                                    ws,
                                    &Q4GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w + lay.gate_words,
                                        sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_up + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                            } else {
                                for a in g.a_start..g.a_start + g.m {
                                    let tok = assign_tok[a as usize];
                                    vk.dispatch_q4_gemv_glu(
                                        eslab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q4GemvGluPush {
                                            rows: moe_inter,
                                            cols: hs,
                                            g_qs_word_off: base_w,
                                            g_sc_word_off: base_w + lay.gate_sc_words,
                                            u_qs_word_off: base_w + lay.gate_words,
                                            u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                            x_vec4_off: (exp_in_off + tok * hs) / 4,
                                            y_f32_off: ws.off_exp_act + a * moe_inter,
                                            mode: 0,
                                        },
                                    )?;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for g in groups {
                let eslab = &self.expert_cache.slabs[g.slab_idx];
                let base_w = (g.byte_off / 4) as u32;
                for a in g.a_start..g.a_start + g.m {
                    let tok = assign_tok[a as usize];
                    vk.dispatch(
                        p_gate,
                        &[eslab, &ws.act_buf, &ws.act_buf],
                        &Q2kGemvPush {
                            rows: moe_inter,
                            cols: hs,
                            w_word_off: base_w,
                            x_f32_off: ws.off_mixed + tok * hs,
                            y_f32_off: ws.off_exp_gate + a * moe_inter,
                            alpha: 1.0,
                        },
                        (moe_inter + 3) / 4,
                        1,
                        1,
                    )?;
                    vk.dispatch(
                        p_up,
                        &[eslab, &ws.act_buf, &ws.act_buf],
                        &Q2kGemvPush {
                            rows: moe_inter,
                            cols: hs,
                            w_word_off: base_w + gguf_gate_words,
                            x_f32_off: ws.off_mixed + tok * hs,
                            y_f32_off: ws.off_exp_up + a * moe_inter,
                            alpha: 1.0,
                        },
                        (moe_inter + 3) / 4,
                        1,
                        1,
                    )?;
                }
            }
        }
        if run_shared || !groups.is_empty() {
            vk.barrier();
            if vk.is_profiling() {
                vk.prof_mark(if l < 22 { "pre_w1_lo" } else { "pre_w1_hi" });
            }
        }

        // Wave 1.5: Prepare Shared Expert down input + Routed Expert act (SwiGLU / FWHT / Q8 quant)
        let sh_down_x = if run_shared {
            Self::prepare_trunk_batch_input(
                vk,
                ws,
                ws.off_sh_act,
                sh_inter,
                b_u,
                &[&layer.shexp_down],
            )?
        } else {
            ws.off_sh_act
        };
        let mut need_mid_barrier = false;
        if en.is_aegon() {
            if wave_needs_act_mul {
                let mut run_start = 0u32;
                let mut run_end = 0u32;
                for g in groups {
                    let needs = g.m >= 2
                        && dt_dp4a[g.dtype.fmt_id() as usize]
                        && g.dtype != ExpertDType::Q2G32;
                    if needs {
                        if run_end > run_start && g.a_start == run_end {
                            run_end = g.a_start + g.m;
                        } else {
                            if run_end > run_start {
                                let cnt = (run_end - run_start) * moe_inter;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                                    &ActMulPush {
                                        count: cnt,
                                        a_off: ws.off_exp_gate + run_start * moe_inter,
                                        b_off: ws.off_exp_up + run_start * moe_inter,
                                        d_off: ws.off_exp_act + run_start * moe_inter,
                                        mode: 0,
                                        alpha: 1.0,
                                        b_stride: 0,
                                    },
                                    (cnt + 63) / 64,
                                    1,
                                    1,
                                )?;
                            }
                            run_start = g.a_start;
                            run_end = g.a_start + g.m;
                        }
                    }
                }
                if run_end > run_start {
                    let cnt = (run_end - run_start) * moe_inter;
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                        &ActMulPush {
                            count: cnt,
                            a_off: ws.off_exp_gate + run_start * moe_inter,
                            b_off: ws.off_exp_up + run_start * moe_inter,
                            d_off: ws.off_exp_act + run_start * moe_inter,
                            mode: 0,
                            alpha: 1.0,
                            b_stride: 0,
                        },
                        (cnt + 63) / 64,
                        1,
                        1,
                    )?;
                }
                vk.barrier();
            }
            if exps_had > 0 && wave_a_end > wave_a_start {
                let n_wave_a = wave_a_end - wave_a_start;
                let a_off = ws.off_exp_act + wave_a_start * moe_inter;
                vk.cmd_fwht(&ws.act_buf, &ws.act_buf, a_off, a_off, n_wave_a * moe_inter, exps_had)?;
                vk.barrier();
            }
            if wave_needs_down_q8 && wave_a_end > wave_a_start {
                let n_wave_a = wave_a_end - wave_a_start;
                let tot_grp = n_wave_a * (moe_inter / 32);
                vk.dispatch(
                    &vk.p_quant_act,
                    &[&ws.act_buf, &ws.q_buf, &ws.m_buf],
                    &QuantActPush {
                        total_groups: tot_grp,
                        x_vec4_off: (ws.off_exp_act + wave_a_start * moe_inter) / 4,
                        q_word_off: ws.q_exp_act_u4 * 4,
                        meta_vec2_off: ws.m_exp_act_v2,
                    },
                    (tot_grp + 7) / 8,
                    1,
                    1,
                )?;
                need_mid_barrier = true;
            }
        } else if wave_a_end > wave_a_start {
            let cnt = (wave_a_end - wave_a_start) * moe_inter;
            vk.dispatch(
                &vk.p_act_mul,
                &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                &ActMulPush {
                    count: cnt,
                    a_off: ws.off_exp_gate + wave_a_start * moe_inter,
                    b_off: ws.off_exp_up + wave_a_start * moe_inter,
                    d_off: ws.off_exp_act + wave_a_start * moe_inter,
                    mode: 0,
                    alpha: 1.0,
                    b_stride: 0,
                },
                (cnt + 63) / 64,
                1,
                1,
            )?;
            need_mid_barrier = true;
        }
        if need_mid_barrier {
            vk.barrier();
        }
        if vk.is_profiling() {
            vk.prof_mark("pre_w15_fwht");
        }

        // Wave 2: Shared Expert Down + Routed Expert Down
        if run_shared {
            Self::dispatch_mat_gemm_batch(
                vk,
                ws,
                slab,
                layer.shexp_down,
                sh_down_x,
                &ws.act_buf,
                ws.off_moe_acc,
                b_u,
                layer.shexp_down.rows,
            )?;
        }
        if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) == 0 {
                    continue;
                }
                let lay = &model.expert_layouts[dt.fmt_id() as usize];
                let use_dp4a = dt_dp4a[dt.fmt_id() as usize];
                for g in groups {
                    if g.dtype != dt {
                        continue;
                    }
                    let eslab = &self.expert_cache.slabs[g.slab_idx];
                    let base_w = (g.byte_off / 4) as u32;
                    let d_base = base_w + lay.gate_words + lay.up_words;
                    match dt {
                        ExpertDType::Q2G64 => {
                            if g.m >= 2 && use_dp4a {
                                let rel_a = g.a_start - wave_a_start;
                                vk.cmd_q2g64_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                    &Q2GemmDp4aPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        q_uvec4_off: ws.q_exp_act_u4 + rel_a * (moe_inter / 16),
                                        meta_vec2_off: ws.m_exp_act_v2 + rel_a * (moe_inter / 32),
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                )?;
                            } else if g.m >= 2 {
                                vk.dispatch(
                                    &vk.p_q2g64_moe_gemm,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q2g32GemmPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                    ((hs + 15) / 16).min(65535),
                                    (g.m + 3) / 4,
                                    1,
                                )?;
                            } else {
                                let a = g.a_start;
                                vk.dispatch(
                                    &vk.p_q2g64_moe_gemv,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q2g32GemvPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + a * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + a * hs,
                                        alpha: 1.0,
                                        add_to_y: 0,
                                    },
                                    ((hs + 15) / 16).min(65535),
                                    1,
                                    1,
                                )?;
                            }
                        }
                        ExpertDType::Q2G32 => {
                            if g.m >= 2 && use_dp4a {
                                let rel_a = g.a_start - wave_a_start;
                                vk.cmd_q2g32_gemm_dp4a(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                    &Q2g32GemmDp4aPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        q_uvec4_off: ws.q_exp_act_u4 + rel_a * (moe_inter / 16),
                                        meta_vec2_off: ws.m_exp_act_v2 + rel_a * (moe_inter / 32),
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                )?;
                            } else if g.m >= 2 {
                                vk.dispatch(
                                    &vk.p_q2g32_gemm,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q2g32GemmPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                    ((hs + 15) / 16).min(65535),
                                    (g.m + 3) / 4,
                                    1,
                                )?;
                            } else {
                                for a in g.a_start..g.a_start + g.m {
                                    vk.cmd_q2g32_gemv(
                                        eslab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q2g32GemvPush {
                                            rows: hs,
                                            cols: moe_inter,
                                            qs_word_off: d_base,
                                            sc_word_off: d_base + lay.down_sc_words,
                                            x_vec4_off: (ws.off_exp_act + a * moe_inter) / 4,
                                            y_f32_off: ws.off_exp_down + a * hs,
                                            alpha: 1.0,
                                            add_to_y: 0,
                                        },
                                    )?;
                                }
                            }
                        }
                        ExpertDType::Q3G32 => {
                            if g.m >= 2 && use_dp4a {
                                let rel_a = g.a_start - wave_a_start;
                                vk.cmd_q3g32_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                    &Q3g32GemmDp4aPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        hi1_word_off: d_base + lay.down_hi1_words,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        q_uvec4_off: ws.q_exp_act_u4 + rel_a * (moe_inter / 16),
                                        meta_vec2_off: ws.m_exp_act_v2 + rel_a * (moe_inter / 32),
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                )?;
                            } else if g.m >= 2 {
                                vk.dispatch(
                                    &vk.p_q3g32_moe_gemm,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q3g32GemmPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        hi1_word_off: d_base + lay.down_hi1_words,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                    ((hs + 15) / 16).min(65535),
                                    (g.m + 3) / 4,
                                    1,
                                )?;
                            } else {
                                let a = g.a_start;
                                vk.dispatch(
                                    &vk.p_q3g32_moe_gemv,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q3g32GemvPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        hi1_word_off: d_base + lay.down_hi1_words,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + a * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + a * hs,
                                        alpha: 1.0,
                                        add_to_y: 0,
                                    },
                                    ((hs + 15) / 16).min(65535),
                                    1,
                                    1,
                                )?;
                            }
                        }
                        ExpertDType::Q4G32 => {
                            if g.m >= 2 && use_dp4a {
                                let rel_a = g.a_start - wave_a_start;
                                Self::dispatch_q4_expert_dp4a(
                                    vk,
                                    eslab,
                                    ws,
                                    &Q4GemmDp4aPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        q_uvec4_off: ws.q_exp_act_u4 + rel_a * (moe_inter / 16),
                                        meta_vec2_off: ws.m_exp_act_v2 + rel_a * (moe_inter / 32),
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                )?;
                            } else {
                                for a in g.a_start..g.a_start + g.m {
                                    vk.dispatch_q4_gemv(
                                        eslab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q4GemvPush {
                                            rows: hs,
                                            cols: moe_inter,
                                            qs_word_off: d_base,
                                            sc_word_off: d_base + lay.down_sc_words,
                                            x_vec4_off: (ws.off_exp_act + a * moe_inter) / 4,
                                            y_f32_off: ws.off_exp_down + a * hs,
                                            alpha: 1.0,
                                            add_to_y: 0,
                                        },
                                    )?;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for g in groups {
                let eslab = &self.expert_cache.slabs[g.slab_idx];
                let base_w = (g.byte_off / 4) as u32;
                let d_base = base_w + gguf_gate_words + gguf_up_words;
                for a in g.a_start..g.a_start + g.m {
                    vk.dispatch(
                        p_down,
                        &[eslab, &ws.act_buf, &ws.act_buf],
                        &Q2kGemvPush {
                            rows: hs,
                            cols: moe_inter,
                            w_word_off: d_base,
                            x_f32_off: ws.off_exp_act + a * moe_inter,
                            y_f32_off: ws.off_exp_down + a * hs,
                            alpha: 1.0,
                        },
                        (hs + 3) / 4,
                        1,
                        1,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn record_moe_epilogue_and_next(
        &self,
        ws: &BatchWorkspace,
        l: usize,
        pos0: usize,
        b_u: u32,
        logits_mode: LogitsMode,
        snap_bufs: Option<&[VkBuf]>,
    ) -> Result<bool, String> {
        let model = &self.model;
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let top_k = cfg.num_experts_per_tok as u32;

        // Deterministic MoE reduction + Shared Expert scale + 4-stream HC injection
        vk.dispatch(
            &vk.p_hc_ops_batch,
            &[&ws.act_buf, &ws.meta_buf],
            &HcOpsBatchPush {
                mode: 5,
                hs,
                hc,
                lr: top_k,
                a_off: ws.off_moe_acc,
                b_off: ws.off_exp_down,
                c_off: ws.off_hc_inj,
                d_off: ws.off_h_streams,
                aux: 0,
                meta_sh_off: ws.meta_sh_u32,
                meta_idx_off: ws.meta_tok_idx_u32,
                meta_w_off: ws.meta_tok_w_u32,
            },
            (hs + 63) / 64,
            b_u,
            1,
        )?;
        vk.barrier();

        let can_fuse_next =
            (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
        if can_fuse_next {
            self.record_layer_trunk_batch(ws, l + 1, pos0, b_u, snap_bufs)?;
            Ok(true)
        } else if l + 1 < cfg.num_hidden_layers {
            vk.barrier_transfer();
            vk.cmd_copy(
                &ws.act_buf,
                ws.off_h_streams as usize * 4,
                &ws.io_buf,
                ws.io_h_streams_f32 as usize * 4,
                (b_u as usize) * (hc_hs as usize) * 4,
            );
            Ok(false)
        } else {
            match logits_mode {
                LogitsMode::None => {}
                LogitsMode::LastOnly => {
                    let last_h = ws.off_h_streams + (b_u - 1) * hc_hs;
                    self.record_single_hc_mix_on(
                        ws,
                        last_h,
                        &model.lm_slab,
                        model.output_hc_norm_f32,
                        model.output_hc_down,
                        model.output_hc_up,
                    )?;
                    let lm_had = model.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
                    let lm_x = if lm_had > 0 {
                        vk.cmd_fwht(&ws.act_buf, &ws.act_buf, ws.off_mixed, ws.off_rot, hs, lm_had)?;
                        vk.barrier();
                        ws.off_rot
                    } else {
                        ws.off_mixed
                    };
                    for chunk in &model.lm_chunks {
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &ws.act_buf,
                            &self.io_buf,
                            lm_x / 4,
                            self.io_logits_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                }
                LogitsMode::All => {
                    self.record_hc_mix_batch(
                        ws,
                        b_u,
                        &model.lm_slab,
                        model.output_hc_norm_f32,
                        model.output_hc_down,
                        model.output_hc_up,
                        false,
                    )?;
                    let lm_mats: Vec<&MatSlice> = model.lm_chunks.iter().map(|c| &c.mat).collect();
                    let lm_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_mixed, hs, b_u, &lm_mats)?;
                    for chunk in &model.lm_chunks {
                        Self::dispatch_mat_gemm_batch(
                            vk,
                            ws,
                            &chunk.slab,
                            chunk.mat,
                            lm_x,
                            &ws.io_buf,
                            ws.io_logits_f32 + chunk.row_start,
                            b_u,
                            cfg.vocab_size as u32,
                        )?;
                    }
                }
            }
            Ok(false)
        }
    }

    fn run_batch_chunk(
        &mut self,
        ws: &BatchWorkspace,
        tokens: &[u32],
        logits_mode: LogitsMode,
        snapshot_deltanet: bool,
        mut logits_out: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        debug_assert!(b >= 2 && b <= ws.bmax);
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }

        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let top_k = cfg.num_experts_per_tok;
        let n_exp = cfg.num_experts;
        let b_u = b as u32;
        let n_assigns = b * top_k;

        // 1. Embeddings for all b tokens -> ws.io_buf[io_h_streams_f32 ..]
        for (t, &tok) in tokens.iter().enumerate() {
            model
                .weights
                .lookup_row_f32("token_embd.weight", tok as usize, &mut self.emb_tmp)?;
            for s in 0..hc {
                self.h_streams_host[s * hs..(s + 1) * hs].copy_from_slice(&self.emb_tmp);
            }
            unsafe {
                let dst = (ws.io_buf.mapped as *mut f32)
                    .add(ws.io_h_streams_f32 as usize + t * hc_hs);
                ptr::copy_nonoverlapping(self.h_streams_host.as_ptr(), dst, hc_hs);
            }
        }

        let overlap_enabled = std::env::var("AEGON_VK_MOE_OVERLAP")
            .map(|v| v != "0")
            .unwrap_or(true);

        let mut buckets: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); n_exp];
        let mut unique_eids: Vec<usize> = Vec::with_capacity(n_exp);
        let mut sh_scales = vec![0.0f32; b];
        let mut assign_tok = vec![0u32; n_assigns];
        let mut tok_assign_idx = vec![0u32; n_assigns];
        let mut tok_assign_w = vec![0.0f32; n_assigns];
        let mut miss_jobs_cur: Vec<MissJob> = Vec::with_capacity(self.expert_cache.miss_chunk_cap);
        let mut miss_jobs_next: Vec<MissJob> = Vec::with_capacity(self.expert_cache.miss_chunk_cap);
        let mut stg_copies_cur: Vec<StagingCopy> =
            Vec::with_capacity(self.expert_cache.miss_chunk_cap);
        let mut stg_copies_next: Vec<StagingCopy> =
            Vec::with_capacity(self.expert_cache.miss_chunk_cap);
        let mut trunk_already_run = false;

        if snapshot_deltanet {
            self.verify_ple_snaps.clear();
            self.verify_ple_snaps_valid = false;
        }

        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    let t_ple = std::time::Instant::now();
                    for (t, &tok) in tokens.iter().enumerate() {
                        unsafe {
                            let src = (ws.io_buf.mapped as *const f32)
                                .add(ws.io_h_streams_f32 as usize + t * hc_hs);
                            ptr::copy_nonoverlapping(src, self.h_streams_host.as_mut_ptr(), hc_hs);
                        }
                        self.run_ple_layer(tok, ple_w)?;
                        if snapshot_deltanet && t + 1 < b {
                            if let Some(st) = &self.ple_state {
                                self.verify_ple_snaps.push(st.clone());
                            }
                        }
                        unsafe {
                            let dst = (ws.io_buf.mapped as *mut f32)
                                .add(ws.io_h_streams_f32 as usize + t * hc_hs);
                            ptr::copy_nonoverlapping(self.h_streams_host.as_ptr(), dst, hc_hs);
                        }
                    }
                    if snapshot_deltanet && self.ple_state.is_some() {
                        self.verify_ple_snaps_valid = true;
                    }
                    if self.profile {
                        self.prof_ple_us += t_ple.elapsed().as_micros() as u64;
                    }
                }
                let t_gpu = std::time::Instant::now();
                let do_vk_prof = vk.is_profiling();
                let snap_slice = if snapshot_deltanet && !self.verify_snap_bufs.is_empty() {
                    Some(self.verify_snap_bufs.as_slice())
                } else {
                    None
                };
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                vk.cmd_copy(
                    &ws.io_buf,
                    ws.io_h_streams_f32 as usize * 4,
                    &ws.act_buf,
                    ws.off_h_streams as usize * 4,
                    b * hc_hs * 4,
                );
                vk.barrier_transfer();
                self.record_layer_trunk_batch(ws, l, pos0, b_u, snap_slice)?;
                if do_vk_prof { vk.prof_mark("pre_trunk_solo"); }
                vk.submit_and_wait()?;
                if do_vk_prof {
                    if let Some((_, phases)) = vk.prof_collect_ms() {
                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                    }
                }
                if self.profile {
                    self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64;
                }
            }

            // Read back router logits [B, num_experts] + shared expert gate scalars [B]
            for bk in &mut buckets {
                bk.clear();
            }
            unique_eids.clear();
            let mut selected = [(0usize, 0.0f32); 16];
            let mut probs = vec![0.0f32; n_exp];
            for t in 0..b {
                let r_slice = unsafe {
                    std::slice::from_raw_parts(
                        (ws.io_buf.mapped as *const f32)
                            .add(ws.io_router_f32 as usize + t * n_exp),
                        n_exp,
                    )
                };
                let sh_dot = unsafe {
                    *(ws.io_buf.mapped as *const f32).add(ws.io_shdot_f32 as usize + t)
                };
                sh_scales[t] = sigmoid(sh_dot);

                let max_r = r_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_r = 0.0f32;
                for (i, &v) in r_slice.iter().enumerate() {
                    let e = (v - max_r).exp();
                    probs[i] = e;
                    sum_r += e;
                }
                let inv_r = 1.0 / sum_r;
                for k in 0..top_k {
                    selected[k] = (0, f32::NEG_INFINITY);
                }
                for (eid, &p_raw) in probs.iter().enumerate() {
                    let p = p_raw * inv_r;
                    if p > selected[top_k - 1].1 {
                        let mut ins = top_k - 1;
                        while ins > 0 && p > selected[ins - 1].1 {
                            selected[ins] = selected[ins - 1];
                            ins -= 1;
                        }
                        selected[ins] = (eid, p);
                    }
                }
                if logits_mode == LogitsMode::LastOnly && t + 1 == b {
                    let slot_vec = &mut self.prefill_last_preds[l];
                    slot_vec.clear();
                    for &(eid, raw_p) in &selected[..top_k] {
                        slot_vec.push((eid as u32, raw_p));
                    }
                }
                let top_sum: f32 = selected[..top_k].iter().map(|&(_, w)| w).sum();
                let inv_t = if top_sum > 0.0 { 1.0 / top_sum } else { 1.0 };
                for k in 0..top_k {
                    let (eid, w_raw) = selected[k];
                    buckets[eid].push((t as u32, k as u32, w_raw * inv_t));
                }
                if let Some(cal) = &mut self.cal_dump {
                    let x_slice = unsafe {
                        std::slice::from_raw_parts(
                            (ws.io_buf.mapped as *const f32)
                                .add(ws.io_hidden_f32 as usize + t * hs),
                            hs,
                        )
                    };
                    cal.record_token(l, x_slice, &selected[..top_k], inv_t)?;
                }
            }
            for eid in 0..n_exp {
                if !buckets[eid].is_empty() {
                    unique_eids.push(eid);
                }
            }

            if self.lookahead && l + 1 < cfg.num_hidden_layers {
                let rep_off = if self.cal_dump.is_some() {
                    let rep_tok = if b <= 4 { 0 } else { b - 1 };
                    rep_tok * hs
                } else {
                    0
                };
                unsafe {
                    let src = (ws.io_buf.mapped as *const f32)
                        .add(ws.io_hidden_f32 as usize + rep_off);
                    ptr::copy_nonoverlapping(src, self.pred_hidden.as_mut_ptr(), hs);
                }
            }

            self.total_routed_assignments += n_assigns as u64;
            self.total_unique_expert_reads += unique_eids.len() as u64;

            // Start-of-layer LES prefetch hygiene before grouped waves for layer `l`.
            {
                let picked_u32: Vec<u32> = unique_eids.iter().map(|&e| e as u32).collect();
                self.expert_cache.prepare_layer_prefetches(l, &picked_u32);
            }

            let en = &model.expert_names[l];
            if vk.is_profiling() && en.is_aegon() {
                for &eid in &unique_eids {
                    let m = buckets[eid].len() as u64;
                    let idx = en.dtype_of(eid).fmt_id() as usize;
                    self.vk_prof_pre_groups[idx] += 1;
                    self.vk_prof_pre_assigns[idx] += m;
                    if m >= 2 {
                        self.vk_prof_pre_m2_groups[idx] += 1;
                        self.vk_prof_pre_m2_assigns[idx] += m;
                    }
                }
            }
            let max_wave = self.expert_cache.max_resolve_wave();
            let miss_chunk_cap = self.expert_cache.miss_chunk_cap;
            let n_waves = (unique_eids.len() + max_wave - 1) / max_wave;
            let mut global_a_cursor = 0u32;
            let mut wave_assignments: Vec<ExpertAssignment> = Vec::with_capacity(n_assigns);
            let mut pf_stg_copies: Vec<StagingCopy> = Vec::with_capacity(top_k);
            let mut pending_slot_infos: Vec<PendingSlotInfo> = Vec::with_capacity(top_k);
            let mut grouped_plan = std::mem::take(&mut self.grouped_plan);

            let wave_res = (|| -> Result<(), String> {
                for wave_idx in 0..n_waves {
                    let w_start = wave_idx * max_wave;
                    let w_end = (w_start + max_wave).min(unique_eids.len());
                    let wave_eids = &unique_eids[w_start..w_end];
                    let is_first_wave = wave_idx == 0;
                    let is_last_wave = wave_idx + 1 == n_waves;

                    wave_assignments.clear();
                    for &eid in wave_eids {
                        for &(tok, _, w) in &buckets[eid] {
                            wave_assignments.push(ExpertAssignment {
                                token: tok,
                                expert: eid as u32,
                                weight: w,
                            });
                        }
                    }

                    // Resolve this wave via aegon_core::moe_cache::ExpertCache::plan_grouped
                    self.expert_cache.plan_grouped_wave(
                        l,
                        &wave_assignments,
                        &mut grouped_plan,
                    )?;

                    // Partition groups into: hits (including instant-ready UMA prefetches),
                    // pending (still in-flight or needing dGPU staging copy), and misses.
                    let is_uma = vk.is_uma;
                    let mut hit_groups: Vec<VkExpertGroup> =
                        Vec::with_capacity(grouped_plan.hit_groups.len() + grouped_plan.pending_groups.len());
                    let mut post_hit_groups: Vec<VkExpertGroup> =
                        Vec::with_capacity(grouped_plan.pending_groups.len() + grouped_plan.miss_groups.len());
                    pending_slot_infos.clear();
                    pf_stg_copies.clear();

                    for &gi in &grouped_plan.hit_groups {
                        let grp = &grouped_plan.groups[gi];
                        let eid = grp.expert as usize;
                        let (slab_idx, byte_off) = self.expert_cache.slot_locs[grp.slot];
                        let a_start = global_a_cursor;
                        for &(tok, k_slot, w) in &buckets[eid] {
                            let a = global_a_cursor as usize;
                            assign_tok[a] = tok;
                            let tk = (tok as usize) * top_k + (k_slot as usize);
                            tok_assign_idx[tk] = a as u32;
                            tok_assign_w[tk] = w;
                            global_a_cursor += 1;
                        }
                        hit_groups.push(VkExpertGroup {
                            a_start,
                            m: global_a_cursor - a_start,
                            slab_idx,
                            byte_off,
                            dtype: if en.is_aegon() {
                                en.dtype_of(eid)
                            } else {
                                ExpertDType::Q2G32
                            },
                        });
                    }

                    // Pending prefetches: promote already-ready UMA prefetches straight to hits;
                    // others wait in parallel with Submit A and run right after!
                    let mut remaining_pending_gis: Vec<usize> =
                        Vec::with_capacity(grouped_plan.pending_groups.len());
                    for &gi in &grouped_plan.pending_groups {
                        let grp = &grouped_plan.groups[gi];
                        debug_assert_eq!(grp.status, GroupStatus::PrefetchPending);
                        let instant_uma_ready = is_uma
                            && self
                                .expert_cache
                                .prefetch_pool
                                .as_ref()
                                .map(|p| p.try_ready(grp.slot) == PrefetchStatus::Ready)
                                .unwrap_or(false);
                        if instant_uma_ready {
                            if let Some(pos) = self
                                .expert_cache
                                .active_pf_slots
                                .iter()
                                .position(|&(s, _, _)| s == grp.slot)
                            {
                                self.expert_cache.active_pf_slots.swap_remove(pos);
                            }
                            self.expert_cache.cache.prefetch_complete(grp.slot);
                            let eid = grp.expert as usize;
                            let (slab_idx, byte_off) = self.expert_cache.slot_locs[grp.slot];
                            let a_start = global_a_cursor;
                            for &(tok, k_slot, w) in &buckets[eid] {
                                let a = global_a_cursor as usize;
                                assign_tok[a] = tok;
                                let tk = (tok as usize) * top_k + (k_slot as usize);
                                tok_assign_idx[tk] = a as u32;
                                tok_assign_w[tk] = w;
                                global_a_cursor += 1;
                            }
                            hit_groups.push(VkExpertGroup {
                                a_start,
                                m: global_a_cursor - a_start,
                                slab_idx,
                                byte_off,
                                dtype: if en.is_aegon() {
                                    en.dtype_of(eid)
                                } else {
                                    ExpertDType::Q2G32
                                },
                            });
                        } else {
                            remaining_pending_gis.push(gi);
                        }
                    }

                    for &gi in &remaining_pending_gis {
                        let grp = &grouped_plan.groups[gi];
                        let eid = grp.expert as usize;
                        let (slab_idx, byte_off) = self.expert_cache.slot_locs[grp.slot];
                        let a_start = global_a_cursor;
                        for &(tok, k_slot, w) in &buckets[eid] {
                            let a = global_a_cursor as usize;
                            assign_tok[a] = tok;
                            let tk = (tok as usize) * top_k + (k_slot as usize);
                            tok_assign_idx[tk] = a as u32;
                            tok_assign_w[tk] = w;
                            global_a_cursor += 1;
                        }
                        pending_slot_infos.push(PendingSlotInfo {
                            slot: grp.slot,
                            eid,
                            slab_idx,
                            byte_off,
                        });
                        post_hit_groups.push(VkExpertGroup {
                            a_start,
                            m: global_a_cursor - a_start,
                            slab_idx,
                            byte_off,
                            dtype: if en.is_aegon() {
                                en.dtype_of(eid)
                            } else {
                                ExpertDType::Q2G32
                            },
                        });
                    }
                    let n_pending = post_hit_groups.len();

                    for &gi in &grouped_plan.miss_groups {
                        let grp = &grouped_plan.groups[gi];
                        let eid = grp.expert as usize;
                        let (slab_idx, byte_off) = self.expert_cache.slot_locs[grp.slot];
                        let a_start = global_a_cursor;
                        for &(tok, k_slot, w) in &buckets[eid] {
                            let a = global_a_cursor as usize;
                            assign_tok[a] = tok;
                            let tk = (tok as usize) * top_k + (k_slot as usize);
                            tok_assign_idx[tk] = a as u32;
                            tok_assign_w[tk] = w;
                            global_a_cursor += 1;
                        }
                        post_hit_groups.push(VkExpertGroup {
                            a_start,
                            m: global_a_cursor - a_start,
                            slab_idx,
                            byte_off,
                            dtype: if en.is_aegon() {
                                en.dtype_of(eid)
                            } else {
                                ExpertDType::Q2G32
                            },
                        });
                    }

                    // Upload metadata (sh_scales, assign_tok, tok_assign_idx, tok_assign_w) to ws.io_buf
                    unsafe {
                        let base = (ws.io_buf.mapped as *mut u32).add(ws.io_meta_u32 as usize);
                        for t in 0..b {
                            *base.add(ws.meta_sh_u32 as usize + t) = sh_scales[t].to_bits();
                        }
                        ptr::copy_nonoverlapping(
                            assign_tok.as_ptr(),
                            base.add(ws.meta_assign_tok_u32 as usize),
                            n_assigns,
                        );
                        ptr::copy_nonoverlapping(
                            tok_assign_idx.as_ptr(),
                            base.add(ws.meta_tok_idx_u32 as usize),
                            n_assigns,
                        );
                        for i in 0..n_assigns {
                            *base.add(ws.meta_tok_w_u32 as usize + i) = tok_assign_w[i].to_bits();
                        }
                    }

                    let mut miss_ranges: Vec<std::ops::Range<usize>> = Vec::new();
                    let mut ms = 0usize;
                    while ms < grouped_plan.miss_groups.len() {
                        let me = (ms + miss_chunk_cap).min(grouped_plan.miss_groups.len());
                        miss_ranges.push(ms..me);
                        ms = me;
                    }

                    if miss_ranges.is_empty() && n_pending == 0 {
                        // 100% cache hit wave: ONE GPU submission!
                        let t_gpu = std::time::Instant::now();
                        let do_vk_prof = vk.is_profiling();
                        vk.begin_batch()?;
                        if do_vk_prof { vk.prof_begin(); }
                        vk.cmd_copy(
                            &ws.io_buf,
                            ws.io_meta_u32 as usize * 4,
                            &ws.meta_buf,
                            0,
                            ws.meta_total_bytes,
                        );
                        vk.barrier_transfer();
                        if do_vk_prof { vk.prof_mark("pre_upload"); }
                        self.record_moe_groups_wave(
                            ws,
                            l,
                            b_u,
                            is_first_wave,
                            true,
                            global_a_cursor,
                            &hit_groups,
                            &assign_tok,
                        )?;
                        if do_vk_prof {
                            vk.prof_mark(if l < 22 { "pre_w2_lo" } else { "pre_w2_hi" });
                        }
                        if is_last_wave {
                            vk.barrier();
                            let snap_slice = if snapshot_deltanet && !self.verify_snap_bufs.is_empty() {
                                Some(self.verify_snap_bufs.as_slice())
                            } else {
                                None
                            };
                            trunk_already_run = self.record_moe_epilogue_and_next(
                                ws,
                                l,
                                pos0,
                                b_u,
                                logits_mode,
                                snap_slice,
                            )?;
                            if do_vk_prof { vk.prof_mark("pre_epilogue"); }
                        }
                        vk.submit_async()?;
                        if is_last_wave {
                            self.expert_cache.retire_stale_prefetches(l);
                            self.submit_next_layer_lookahead(&model, l);
                        }
                        vk.wait_fence()?;
                        if do_vk_prof {
                            if let Some((_, phases)) = vk.prof_collect_ms() {
                                for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                            }
                        }
                        self.expert_cache.release_pf_staging();
                        if self.profile {
                            self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64;
                        }
                    } else if overlap_enabled {
                        // Double-buffered GPU + UFS pipeline!
                        // Submit A (async): copy meta + quant/gather + Shared Expert (if wave 0) + ALL HIT experts
                        // WHILE CPU completes any PrefetchPending slots AND reads miss_chunk[0] into bank 0!
                        let t_gpu = std::time::Instant::now();
                        let do_vk_prof = vk.is_profiling();
                        miss_jobs_cur.clear();
                        stg_copies_cur.clear();
                        if !miss_ranges.is_empty() {
                            self.expert_cache.prepare_grouped_miss_chunk(
                                &model.weights,
                                l,
                                en,
                                &grouped_plan,
                                &grouped_plan.miss_groups[miss_ranges[0].clone()],
                                0,
                                &mut miss_jobs_cur,
                                &mut stg_copies_cur,
                            )?;
                        }

                        vk.begin_batch()?;
                        if do_vk_prof { vk.prof_begin(); }
                        vk.cmd_copy(
                            &ws.io_buf,
                            ws.io_meta_u32 as usize * 4,
                            &ws.meta_buf,
                            0,
                            ws.meta_total_bytes,
                        );
                        vk.barrier_transfer();
                        if do_vk_prof { vk.prof_mark("pre_upload"); }
                        self.record_moe_groups_wave(
                            ws,
                            l,
                            b_u,
                            is_first_wave,
                            true,
                            global_a_cursor,
                            &hit_groups,
                            &assign_tok,
                        )?;
                        if do_vk_prof {
                            vk.prof_mark(if l < 22 { "pre_w2_lo" } else { "pre_w2_hi" });
                        }
                        vk.submit_async()?;

                        let t_miss = std::time::Instant::now();
                        if !miss_jobs_cur.is_empty() {
                            self.expert_cache
                                .execute_miss_jobs(&self.pool, &miss_jobs_cur)?;
                        }
                        for info in pending_slot_infos.drain(..) {
                            self.expert_cache.finish_pending_slot(
                                &model.weights,
                                l,
                                en,
                                info,
                                &mut pf_stg_copies,
                            )?;
                        }
                        if self.profile {
                            self.prof_miss_us += t_miss.elapsed().as_micros() as u64;
                        }
                        vk.wait_fence()?;
                        if do_vk_prof {
                            if let Some((_, phases)) = vk.prof_collect_ms() {
                                for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                            }
                        }

                        let n_post_chunks = miss_ranges.len().max(1);
                        for ci in 0..n_post_chunks {
                            let is_last_chunk = ci + 1 == n_post_chunks;
                            let is_final_sub = is_last_wave && is_last_chunk;
                            let post_slice = if ci == 0 {
                                let m_end = miss_ranges.first().map(|r| r.end).unwrap_or(0);
                                &post_hit_groups[0..n_pending + m_end]
                            } else {
                                let r = &miss_ranges[ci];
                                &post_hit_groups[n_pending + r.start..n_pending + r.end]
                            };

                            if !is_last_chunk {
                                let next_bank = (ci + 1) & 1;
                                self.expert_cache.prepare_grouped_miss_chunk(
                                    &model.weights,
                                    l,
                                    en,
                                    &grouped_plan,
                                    &grouped_plan.miss_groups[miss_ranges[ci + 1].clone()],
                                    next_bank,
                                    &mut miss_jobs_next,
                                    &mut stg_copies_next,
                                )?;
                            }

                            vk.begin_batch()?;
                            if do_vk_prof { vk.prof_begin(); }
                            let has_pf = ci == 0 && !pf_stg_copies.is_empty();
                            if !stg_copies_cur.is_empty() || has_pf {
                                self.expert_cache.record_dgpu_demote_copies(
                                    &stg_copies_cur,
                                    if has_pf { &pf_stg_copies } else { &[] },
                                );
                                for c in &stg_copies_cur {
                                    vk.cmd_copy(
                                        &self.expert_cache.staging,
                                        c.src_off,
                                        &self.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                if has_pf {
                                    for c in &pf_stg_copies {
                                        vk.cmd_copy(
                                            &self.expert_cache.prefetch_staging,
                                            c.src_off,
                                            &self.expert_cache.slabs[c.dst_slab],
                                            c.dst_off,
                                            c.len,
                                        );
                                    }
                                }
                                vk.barrier_transfer();
                                if do_vk_prof { vk.prof_mark("pre_upload"); }
                            }
                            self.record_moe_groups_wave(
                                ws,
                                l,
                                b_u,
                                false,
                                false,
                                global_a_cursor,
                                post_slice,
                                &assign_tok,
                            )?;
                            if do_vk_prof {
                                vk.prof_mark(if l < 22 { "pre_w2_lo" } else { "pre_w2_hi" });
                            }
                            if is_final_sub {
                                vk.barrier();
                                let snap_slice = if snapshot_deltanet && !self.verify_snap_bufs.is_empty() {
                                    Some(self.verify_snap_bufs.as_slice())
                                } else {
                                    None
                                };
                                trunk_already_run = self.record_moe_epilogue_and_next(
                                    ws,
                                    l,
                                    pos0,
                                    b_u,
                                    logits_mode,
                                    snap_slice,
                                )?;
                                if do_vk_prof { vk.prof_mark("pre_epilogue"); }
                            }

                            if !is_last_chunk {
                                vk.submit_async()?;
                                let t_miss = std::time::Instant::now();
                                self.expert_cache
                                    .execute_miss_jobs(&self.pool, &miss_jobs_next)?;
                                if self.profile {
                                    self.prof_miss_us += t_miss.elapsed().as_micros() as u64;
                                }
                                vk.wait_fence()?;
                                if do_vk_prof {
                                    if let Some((_, phases)) = vk.prof_collect_ms() {
                                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                                    }
                                }
                                self.expert_cache.finish_dgpu_demotes();
                                if ci == 0 {
                                    self.expert_cache.release_pf_staging();
                                }
                                std::mem::swap(&mut miss_jobs_cur, &mut miss_jobs_next);
                                std::mem::swap(&mut stg_copies_cur, &mut stg_copies_next);
                            } else {
                                vk.submit_async()?;
                                if is_last_wave {
                                    self.expert_cache.retire_stale_prefetches(l);
                                    self.submit_next_layer_lookahead(&model, l);
                                }
                                vk.wait_fence()?;
                                if do_vk_prof {
                                    if let Some((_, phases)) = vk.prof_collect_ms() {
                                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                                    }
                                }
                                self.expert_cache.finish_dgpu_demotes();
                                self.expert_cache.release_pf_staging();
                            }
                        }
                        if self.profile {
                            self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64;
                        }
                    } else {
                        // Overlap disabled: synchronous chunk-by-chunk execution
                        let t_gpu = std::time::Instant::now();
                        vk.begin_batch()?;
                        vk.cmd_copy(
                            &ws.io_buf,
                            ws.io_meta_u32 as usize * 4,
                            &ws.meta_buf,
                            0,
                            ws.meta_total_bytes,
                        );
                        vk.barrier_transfer();
                        self.record_moe_groups_wave(
                            ws,
                            l,
                            b_u,
                            is_first_wave,
                            true,
                            global_a_cursor,
                            &hit_groups,
                            &assign_tok,
                        )?;
                        vk.submit_and_wait()?;

                        for info in pending_slot_infos.drain(..) {
                            self.expert_cache.finish_pending_slot(
                                &model.weights,
                                l,
                                en,
                                info,
                                &mut pf_stg_copies,
                            )?;
                        }
                        let n_post_chunks = miss_ranges.len().max(1);
                        for ci in 0..n_post_chunks {
                            let is_final_sub = is_last_wave && (ci + 1 == n_post_chunks);
                            let post_slice = if ci == 0 {
                                let m_end = miss_ranges.first().map(|r| r.end).unwrap_or(0);
                                &post_hit_groups[0..n_pending + m_end]
                            } else {
                                let r = &miss_ranges[ci];
                                &post_hit_groups[n_pending + r.start..n_pending + r.end]
                            };
                            miss_jobs_cur.clear();
                            stg_copies_cur.clear();
                            if ci < miss_ranges.len() {
                                self.expert_cache.prepare_grouped_miss_chunk(
                                    &model.weights,
                                    l,
                                    en,
                                    &grouped_plan,
                                    &grouped_plan.miss_groups[miss_ranges[ci].clone()],
                                    0,
                                    &mut miss_jobs_cur,
                                    &mut stg_copies_cur,
                                )?;
                                let t_miss = std::time::Instant::now();
                                self.expert_cache
                                    .execute_miss_jobs(&self.pool, &miss_jobs_cur)?;
                                if self.profile {
                                    self.prof_miss_us += t_miss.elapsed().as_micros() as u64;
                                }
                            }
                            vk.begin_batch()?;
                            let has_pf = ci == 0 && !pf_stg_copies.is_empty();
                            if !stg_copies_cur.is_empty() || has_pf {
                                self.expert_cache.record_dgpu_demote_copies(
                                    &stg_copies_cur,
                                    if has_pf { &pf_stg_copies } else { &[] },
                                );
                                for c in &stg_copies_cur {
                                    vk.cmd_copy(
                                        &self.expert_cache.staging,
                                        c.src_off,
                                        &self.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                if has_pf {
                                    for c in &pf_stg_copies {
                                        vk.cmd_copy(
                                            &self.expert_cache.prefetch_staging,
                                            c.src_off,
                                            &self.expert_cache.slabs[c.dst_slab],
                                            c.dst_off,
                                            c.len,
                                        );
                                    }
                                }
                                vk.barrier_transfer();
                            }
                            self.record_moe_groups_wave(
                                ws,
                                l,
                                b_u,
                                false,
                                false,
                                global_a_cursor,
                                post_slice,
                                &assign_tok,
                            )?;
                            if is_final_sub {
                                vk.barrier();
                                let snap_slice = if snapshot_deltanet && !self.verify_snap_bufs.is_empty() {
                                    Some(self.verify_snap_bufs.as_slice())
                                } else {
                                    None
                                };
                                trunk_already_run = self.record_moe_epilogue_and_next(
                                    ws,
                                    l,
                                    pos0,
                                    b_u,
                                    logits_mode,
                                    snap_slice,
                                )?;
                            }
                            vk.submit_async()?;
                            if is_final_sub {
                                self.expert_cache.retire_stale_prefetches(l);
                                self.submit_next_layer_lookahead(&model, l);
                            }
                            vk.wait_fence()?;
                            self.expert_cache.finish_dgpu_demotes();
                            if ci == 0 || is_final_sub {
                                self.expert_cache.release_pf_staging();
                            }
                        }
                        if self.profile {
                            self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64;
                        }
                    }
                }
                Ok(())
            })();
            self.grouped_plan = grouped_plan;
            self.expert_cache.retire_layer_predictions(l);
            wave_res?;
        }

        self.pos += b;
        if vk.is_profiling() {
            self.vk_prof_pre_toks += b as u64;
        }
        if self.profile {
            self.prof_tokens += b as u64;
        }
        match logits_mode {
            LogitsMode::None => {
                self.logits_valid = false;
            }
            LogitsMode::LastOnly => {
                unsafe {
                    let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                    ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                }
                self.logits_valid = true;
                if self.logits_hash_enabled {
                    self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
                    self.logits_hash_steps += 1;
                }
            }
            LogitsMode::All => {
                self.logits_valid = false;
                if let Some(out) = logits_out.as_deref_mut() {
                    out.resize_with(b, || vec![0.0f32; cfg.vocab_size]);
                    let mut running = self.logits_hash;
                    for t in 0..b {
                        out[t].resize(cfg.vocab_size, 0.0);
                        unsafe {
                            let src = (ws.io_buf.mapped as *const f32)
                                .add(ws.io_logits_f32 as usize + t * cfg.vocab_size);
                            ptr::copy_nonoverlapping(src, out[t].as_mut_ptr(), cfg.vocab_size);
                        }
                        if self.logits_hash_enabled && t < 4 {
                            running = logits_hash_fold(running, &out[t]);
                            self.verify_hashes_after[t] = running;
                        }
                    }
                    if self.logits_hash_enabled {
                        self.verify_hashes_len = b.min(4);
                    }
                }
            }
        }
        Ok(())
    }

    /// Total pinned Vulkan buffer bytes currently held by this session + its model.
    #[inline]
    pub fn pinned_bytes(&self) -> u64 {
        let kv: u64 = self.kv_bufs.iter().map(|b| b.size as u64).sum();
        let snaps: u64 = self.verify_snap_bufs.iter().map(|b| b.size as u64).sum();
        let ws_bytes: u64 = self.verify_ws.as_ref().map_or(0, |w| {
            (w.act_buf.size as u64)
                .saturating_add(w.q_buf.size as u64)
                .saturating_add(w.m_buf.size as u64)
                .saturating_add(w.meta_buf.size as u64)
                .saturating_add(w.io_buf.size as u64)
        });
        self.model
            .pinned_trunk_bytes()
            .saturating_add(self.state_buf.size as u64)
            .saturating_add(kv)
            .saturating_add(self.act_buf.size as u64)
            .saturating_add(self.io_buf.size as u64)
            .saturating_add(self.expert_cache.total_bytes())
            .saturating_add(snaps)
            .saturating_add(ws_bytes)
    }

    /// Between-turn headroom re-check (shrinks reclaimable T2 chunks under pressure; never frees
    /// T1 slabs per token; logs a warning if live `MemAvailable` remains below
    /// [`TURN_HEADROOM_MIN_BYTES`] or pinned exceeds cap).
    fn recheck_turn_headroom(&self) {
        let pinned = self.pinned_bytes();
        let _ = self.expert_cache.check_t2_pressure_now(pinned);
        if let HeadroomStatus::Low {
            mem_available,
            pinned_bytes,
            margin_bytes,
            deficit_bytes,
            ..
        } = recheck_pinned_headroom(pinned, TURN_HEADROOM_MIN_BYTES)
        {
            const GIB_F: f64 = (1024 * 1024 * 1024) as f64;
            eprintln!(
                "[aegon:vk-moe] WARNING: low between-turn memory headroom (MemAvailable={:.2} GiB < {:.2} GiB margin, pinned={:.2} GiB, deficit={:.2} GiB)",
                mem_available as f64 / GIB_F,
                margin_bytes as f64 / GIB_F,
                pinned_bytes as f64 / GIB_F,
                deficit_bytes as f64 / GIB_F,
            );
        }
    }

    /// Batched expert-grouped Vulkan MoE prefill (`B = 32` default; override via
    /// `AEGON_VK_MOE_PREFILL_B` in `1..=64`). Computes logits only for the final token.
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.recheck_turn_headroom();
        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        let batch_cap = std::env::var("AEGON_VK_MOE_PREFILL_B")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(1, 64))
            .unwrap_or(32);

        if batch_cap == 1 || tokens.len() == 1 {
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = i + 1 == tokens.len();
                self.recording_prefill_preds = is_last;
                let r = self.forward_token(tok, is_last);
                self.recording_prefill_preds = false;
                r?;
            }
            let model = Arc::clone(&self.model);
            self.expert_cache.submit_warmup_prefetches(
                &model.weights,
                &model.expert_names,
                &self.prefill_last_preds,
            );
            return Ok(());
        }

        let model = Arc::clone(&self.model);
        let bmax = tokens.len().min(batch_cap);
        let ws = BatchWorkspace::new(&model, bmax, false, self.cal_dump.is_some())?;
        let res = (|| -> Result<(), String> {
            let mut offset = 0usize;
            while offset < tokens.len() {
                let b = (tokens.len() - offset).min(bmax);
                let is_final = offset + b == tokens.len();
                if b == 1 {
                    self.recording_prefill_preds = is_final;
                    let r = self.forward_token(tokens[offset], is_final);
                    self.recording_prefill_preds = false;
                    r?;
                } else {
                    self.run_batch_chunk(
                        &ws,
                        &tokens[offset..offset + b],
                        if is_final {
                            LogitsMode::LastOnly
                        } else {
                            LogitsMode::None
                        },
                        false,
                        None,
                    )?;
                }
                offset += b;
            }
            Ok(())
        })();
        ws.free(&model.vk);
        if res.is_ok() {
            self.expert_cache.submit_warmup_prefetches(
                &model.weights,
                &model.expert_names,
                &self.prefill_last_preds,
            );
        }
        res
    }

    /// Batched multi-token speculative verification (`tokens.len() in 1..=4`):
    /// Shares expert reads across all draft tokens via the grouped MoE runner, returns ALL
    /// `tokens.len()` logit vectors, and snapshots DeltaNet + Conv1D + PLE state after `t = 0..b-2`
    /// so `commit_verify(batch_len, keep_tokens)` rolls back with ZERO layer replay!
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        logits_out: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > 4 {
            return Err("forward_verify_batch expects 1..=4 tokens".into());
        }
        if self.pos + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        if b == 1 {
            self.forward_token(tokens[0], true)?;
            logits_out.resize_with(1, || vec![0.0f32; self.model.cfg.vocab_size]);
            logits_out[0].resize(self.model.cfg.vocab_size, 0.0);
            logits_out[0].copy_from_slice(&self.logits);
            self.verify_ple_snaps_valid = false;
            return Ok(());
        }

        const VMAX: usize = 4;
        let model = Arc::clone(&self.model);
        if self.verify_ws.is_none() {
            self.verify_ws = Some(BatchWorkspace::new(&model, VMAX, true, self.cal_dump.is_some())?);
        }
        if self.verify_snap_bufs.is_empty() && model.state_total_f32 > 0 {
            let state_bytes = (model.state_total_f32 * 4).max(256);
            // 3 separate VkBufs (<= 63 MiB each, strictly under mobile 128 MiB storage limit!)
            for _ in 0..(VMAX - 1) {
                self.verify_snap_bufs
                    .push(model.vk.alloc_buffer(state_bytes, true)?);
            }
        }

        // Temporarily take `verify_ws` out so `run_batch_chunk` can borrow `&mut self` cleanly.
        let ws = self.verify_ws.take().unwrap();
        let res = self.run_batch_chunk(&ws, tokens, LogitsMode::All, true, Some(logits_out));
        self.verify_ws = Some(ws);
        res
    }

    /// Commit `keep_tokens` (`1..=batch_len`) from the just-completed `forward_verify_batch`.
    /// - When `keep_tokens == batch_len` (all drafts accepted): zero-cost no-op.
    /// - When `keep_tokens < batch_len`: restores DeltaNet + Conv1D + PLE state from snapshot
    ///   `keep_tokens - 1` and rolls `self.pos` back (FullAttn KV slots `0..pos0+keep_tokens` are exact).
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        if keep_tokens == 0 || keep_tokens > batch_len {
            return Err(format!(
                "commit_verify invalid keep_tokens={keep_tokens} for batch_len={batch_len}"
            ));
        }
        if self.logits_hash_enabled && self.verify_hashes_len == batch_len && keep_tokens <= 4 {
            self.logits_hash = self.verify_hashes_after[keep_tokens - 1];
            self.logits_hash_steps += keep_tokens as u64;
            self.verify_hashes_len = 0;
        }
        if keep_tokens == batch_len {
            return Ok(());
        }
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;

        let snap_idx = keep_tokens - 1;
        if snap_idx < self.verify_snap_bufs.len() && self.model.state_total_f32 > 0 {
            let state_bytes = self.model.state_total_f32 * 4;
            unsafe {
                ptr::copy_nonoverlapping(
                    self.verify_snap_bufs[snap_idx].mapped,
                    self.state_buf.mapped,
                    state_bytes,
                );
            }
        }
        if self.verify_ple_snaps_valid && snap_idx < self.verify_ple_snaps.len() {
            self.ple_state = Some(self.verify_ple_snaps[snap_idx].clone());
        }
        Ok(())
    }
}

const QWEN4_MOE_HANDOFF_ARCH: &str = "qwen4_moe";

#[inline]
fn encode_u32_pair_as_f32s(pair: [u32; 2]) -> [f32; 4] {
    [
        ((pair[0] >> 16) & 0xFFFF) as f32,
        (pair[0] & 0xFFFF) as f32,
        ((pair[1] >> 16) & 0xFFFF) as f32,
        (pair[1] & 0xFFFF) as f32,
    ]
}

fn decode_u32_pair_from_f32s(vals: &[f32]) -> Result<[u32; 2], String> {
    if vals.len() != 4 {
        return Err(format!(
            "handoff PLE prev_tokens len mismatch: expected 4 u16-in-f32 lanes, got {}",
            vals.len()
        ));
    }
    let mut halves = [0u32; 4];
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() || v < 0.0 || v > 65535.0 || v.fract() != 0.0 {
            return Err(format!(
                "handoff PLE prev_tokens lane {i} invalid u16 encoding: {v}"
            ));
        }
        halves[i] = v as u32;
    }
    Ok([
        (halves[0] << 16) | halves[1],
        (halves[2] << 16) | halves[3],
    ])
}

struct VkBufGuard<'a> {
    vk: &'a VkContext,
    buf: Option<VkBuf>,
}

impl<'a> VkBufGuard<'a> {
    fn new(vk: &'a VkContext, buf: VkBuf) -> Self {
        Self { vk, buf: Some(buf) }
    }

    fn get(&self) -> &VkBuf {
        self.buf.as_ref().unwrap()
    }
}

impl Drop for VkBufGuard<'_> {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            if b.buffer != 0 {
                self.vk.free_buffer(b);
            }
        }
    }
}

impl Qwen4MoeVulkanSession {
    fn export_state_inner(&mut self, out: &mut HandoffState, as_q8: bool) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let vk = &self.model.vk;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd % 64 != 0 {
            return Err(format!(
                "Qwen4 MoE Vulkan KV handoff requires head_dim % 64 == 0, got {hd}"
            ));
        }
        let kv_dim = n_kv * hd;
        let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let pos = self.pos;
        let dst_cap = if as_q8 { pos } else { self.max_ctx };
        let has_ple = self.ple_state.is_some();
        let ple_hc_hs = cfg.hc_hidden_size();
        let ple_conv_len = self
            .ple_state
            .as_ref()
            .map(|p| p.state_len * ple_hc_hs)
            .unwrap_or(0);
        let total_slots = cfg.num_hidden_layers + usize::from(has_ple);

        out.arch.clear();
        out.arch.push_str(QWEN4_MOE_HANDOFF_ARCH);
        out.pos = pos;

        if out.layers.len() != total_slots {
            out.layers.clear();
            out.layers.reserve(total_slots);
            for l in 0..cfg.num_hidden_layers {
                if cfg.is_recurrent(l) {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; conv_len],
                        s: vec![0.0; s_len],
                    }));
                } else if as_q8 {
                    out.layers
                        .push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, dst_cap, false)));
                } else {
                    out.layers
                        .push(LayerState::Kv(KvLayerF16::new(n_kv, hd, dst_cap, false)));
                }
            }
            if has_ple {
                out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                    conv: vec![0.0; ple_conv_len],
                    s: vec![0.0; 4],
                }));
            }
        } else {
            for (l, slot) in out.layers[..cfg.num_hidden_layers].iter_mut().enumerate() {
                if cfg.is_recurrent(l) {
                    match slot {
                        LayerState::Recurrent(r) => {
                            r.conv.resize(conv_len, 0.0);
                            r.s.resize(s_len, 0.0);
                        }
                        _ => {
                            *slot = LayerState::Recurrent(RecurrentLayerState {
                                conv: vec![0.0; conv_len],
                                s: vec![0.0; s_len],
                            });
                        }
                    }
                } else if as_q8 {
                    match slot {
                        LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, dst_cap, false),
                        _ => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, dst_cap, false)),
                    }
                } else {
                    match slot {
                        LayerState::Kv(kv) => kv.reshape(n_kv, hd, dst_cap, false),
                        _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, dst_cap, false)),
                    }
                }
            }
            if has_ple {
                let slot = &mut out.layers[cfg.num_hidden_layers];
                match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(ple_conv_len, 0.0);
                        r.s.resize(4, 0.0);
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; ple_conv_len],
                            s: vec![0.0; 4],
                        });
                    }
                }
            }
        }

        // Copy live 0..pos Q8_G32 KV sub-ranges from DEVICE_LOCAL kv_bufs into a single temporary
        // host-visible staging buffer in one GPU batch.
        let align16 = |x: usize| (x + 15) & !15;
        let live_q8_words = pos * (kv_dim / 4);
        let live_sc_words = pos * (kv_dim / 64);
        let live_q8_bytes = live_q8_words * 4;
        let live_sc_bytes = live_sc_words * 4;
        let off_kq = 0usize;
        let off_ks = align16(live_q8_bytes);
        let off_vq = align16(off_ks + live_sc_bytes);
        let off_vs = align16(off_vq + live_q8_bytes);
        let layer_stg_bytes = align16(off_vs + live_sc_bytes);

        let stg_guard = if pos > 0 && self.model.num_full_attn > 0 {
            let total_stg_bytes = (self.model.num_full_attn * layer_stg_bytes).max(256);
            let stg = VkBufGuard::new(vk, vk.alloc_buffer(total_stg_bytes, true)?);
            vk.begin_batch()?;
            for layer in &self.model.layers {
                if let VkQwen4Spec::FullAttn {
                    kv_buf_idx,
                    kv_k_q8,
                    kv_k_sc,
                    kv_v_q8,
                    kv_v_sc,
                    ..
                } = &layer.spec
                {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    let base = *kv_buf_idx * layer_stg_bytes;
                    vk.cmd_copy(kvb, (*kv_k_q8 as usize) * 4, stg.get(), base + off_kq, live_q8_bytes);
                    vk.cmd_copy(kvb, (*kv_k_sc as usize) * 4, stg.get(), base + off_ks, live_sc_bytes);
                    vk.cmd_copy(kvb, (*kv_v_q8 as usize) * 4, stg.get(), base + off_vq, live_q8_bytes);
                    vk.cmd_copy(kvb, (*kv_v_sc as usize) * 4, stg.get(), base + off_vs, live_sc_bytes);
                }
            }
            vk.submit_and_wait()?;
            Some(stg)
        } else {
            None
        };

        enum ExportJob<'a> {
            KvHalf {
                q8: &'a [u32],
                sc: &'a [u32],
                dst: &'a mut [u16],
            },
            KvQ8Half {
                q8: &'a [u32],
                sc: &'a [u32],
                dst_q: &'a mut [u8],
                dst_sc: &'a mut [u16],
            },
            DeltaNet {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let st_f32 = if self.model.state_total_f32 > 0 {
            unsafe {
                std::slice::from_raw_parts(
                    self.state_buf.mapped as *const f32,
                    self.model.state_total_f32,
                )
            }
        } else {
            &[]
        };

        let mut jobs: Vec<ExportJob<'_>> =
            Vec::with_capacity(cfg.num_hidden_layers + self.model.num_full_attn);

        for (layer, out_slot) in self
            .model
            .layers
            .iter()
            .zip(out.layers[..cfg.num_hidden_layers].iter_mut())
        {
            match (&layer.spec, out_slot) {
                (VkQwen4Spec::FullAttn { kv_buf_idx, .. }, LayerState::Kv(kv)) => {
                    if let Some(ref stg) = stg_guard {
                        let base_ptr =
                            unsafe { stg.get().mapped.add(*kv_buf_idx * layer_stg_bytes) };
                        let kq = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_kq) as *const u32,
                                live_q8_words,
                            )
                        };
                        let ks = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_ks) as *const u32,
                                live_sc_words,
                            )
                        };
                        let vq = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_vq) as *const u32,
                                live_q8_words,
                            )
                        };
                        let vs = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_vs) as *const u32,
                                live_sc_words,
                            )
                        };
                        jobs.push(ExportJob::KvHalf {
                            q8: kq,
                            sc: ks,
                            dst: &mut kv.k,
                        });
                        jobs.push(ExportJob::KvHalf {
                            q8: vq,
                            sc: vs,
                            dst: &mut kv.v,
                        });
                    }
                }
                (VkQwen4Spec::FullAttn { kv_buf_idx, .. }, LayerState::KvQ8(kv)) => {
                    if let Some(ref stg) = stg_guard {
                        let base_ptr =
                            unsafe { stg.get().mapped.add(*kv_buf_idx * layer_stg_bytes) };
                        let kq = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_kq) as *const u32,
                                live_q8_words,
                            )
                        };
                        let ks = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_ks) as *const u32,
                                live_sc_words,
                            )
                        };
                        let vq = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_vq) as *const u32,
                                live_q8_words,
                            )
                        };
                        let vs = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_vs) as *const u32,
                                live_sc_words,
                            )
                        };
                        jobs.push(ExportJob::KvQ8Half {
                            q8: kq,
                            sc: ks,
                            dst_q: &mut kv.k,
                            dst_sc: &mut kv.k_sc,
                        });
                        jobs.push(ExportJob::KvQ8Half {
                            q8: vq,
                            sc: vs,
                            dst_q: &mut kv.v,
                            dst_sc: &mut kv.v_sc,
                        });
                    }
                }
                (
                    VkQwen4Spec::DeltaNet {
                        state_conv_f32,
                        state_s_f32,
                        ..
                    },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    let s0 = *state_s_f32 as usize;
                    jobs.push(ExportJob::DeltaNet {
                        conv_src: &st_f32[c0..c0 + conv_len],
                        s_src: &st_f32[s0..s0 + s_len],
                        conv_dst: &mut r.conv,
                        s_dst: &mut r.s,
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ExportJob<'_>| match job {
            ExportJob::KvHalf { q8, sc, dst } => {
                q8g32_to_f16_head_major(q8, sc, n_kv, hd, pos, false, dst_cap, false, 0..pos, dst);
            }
            ExportJob::KvQ8Half { q8, sc, dst_q, dst_sc } => {
                q8g32_slot_to_head_major(q8, sc, n_kv, hd, pos, false, dst_cap, false, 0..pos, dst_q, dst_sc);
            }
            ExportJob::DeltaNet {
                conv_src,
                s_src,
                conv_dst,
                s_dst,
            } => {
                conv_dst.copy_from_slice(conv_src);
                s_dst.copy_from_slice(s_src);
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if n_threads <= 1 {
            for job in jobs {
                run_job(job);
            }
        } else {
            let queue = Mutex::new(jobs);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        while let Some(job) = queue.lock().unwrap().pop() {
                            run_job(job);
                        }
                    });
                }
            });
        }
        drop(stg_guard);

        if let Some(ple) = &self.ple_state {
            let LayerState::Recurrent(r) = &mut out.layers[cfg.num_hidden_layers] else {
                unreachable!();
            };
            let st_len = ple.state_len;
            for i in 0..st_len {
                let src_row = (ple.ring_pos + i) % st_len;
                r.conv[i * ple_hc_hs..(i + 1) * ple_hc_hs]
                    .copy_from_slice(&ple.conv_hist[src_row * ple_hc_hs..(src_row + 1) * ple_hc_hs]);
            }
            r.s.copy_from_slice(&encode_u32_pair_as_f32s(ple.prev_tokens));
        }

        out.logits.clear();
        if self.logits_valid {
            out.logits.extend_from_slice(&self.logits);
        }
        Ok(())
    }
}

impl KvStateHandoff for Qwen4MoeVulkanSession {
    fn handoff_arch(&self) -> &'static str {
        QWEN4_MOE_HANDOFF_ARCH
    }

    fn accepts_q8_state(&self) -> bool {
        true
    }

    /// Export Qwen4 MoE Vulkan state into canonical [`HandoffState`]:
    /// - FullAttn layers (`kv_bufs[i]`, `DEVICE_LOCAL` Q8_G32 slot-major): copies live `0..pos`
    ///   sub-ranges into a temporary host-visible staging buffer in one GPU batch, then dequantizes
    ///   in parallel to canonical FP16 head-major `[n_kv][self.max_ctx][head_dim]`.
    /// - DeltaNet layers (`state_buf`, host-visible f32): direct bit-exact `memcpy` of
    ///   `conv_hist` (oldest-row-first) and `s_state` (`[n_v_heads][d_k][d_v]`).
    /// - PLE/Engram state (when `!cfg.ple_layers.is_empty()`): trailing state slot
    ///   `layers[num_hidden_layers]` holds linearized `conv_hist` (rotated so `ring_pos = 0`)
    ///   and exact u16-pair encoded `prev_tokens: [u32; 2]`.
    /// - Logits: copied when `logits_valid`, cleared otherwise.
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        self.export_state_inner(out, false)
    }

    /// Direct `Q8_G32` head-major export (no dequantization; tightly sized to `pos` slots).
    fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
        self.export_state_inner(out, true)?;
        Ok(true)
    }

    /// Import canonical [`HandoffState`] into Qwen4 MoE Vulkan session.
    /// Validates all shapes before mutating any GPU or host state; on error the session is untouched.
    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let vk = &self.model.vk;
        if st.arch != QWEN4_MOE_HANDOFF_ARCH {
            return Err(format!(
                "handoff arch mismatch: expected {:?}, got {:?}",
                QWEN4_MOE_HANDOFF_ARCH, st.arch
            ));
        }
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd % 64 != 0 {
            return Err(format!(
                "Qwen4 MoE Vulkan KV handoff requires head_dim % 64 == 0, got {hd}"
            ));
        }
        if st.pos > self.max_ctx {
            return Err(format!(
                "handoff pos {} exceeds Vulkan session max_ctx {}",
                st.pos, self.max_ctx
            ));
        }
        let has_ple = self.ple_state.is_some();
        let expected_slots = cfg.num_hidden_layers + usize::from(has_ple);
        if st.layers.len() != expected_slots {
            return Err(format!(
                "handoff layer slot count mismatch: expected {expected_slots}, got {}",
                st.layers.len()
            ));
        }
        if !st.logits.is_empty() && st.logits.len() != cfg.vocab_size {
            return Err(format!(
                "handoff logits len mismatch: expected 0 or {}, got {}",
                cfg.vocab_size,
                st.logits.len()
            ));
        }

        let kv_dim = n_kv * hd;
        let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let pos = st.pos;

        let mut seen_fmt: Option<KvFormat> = None;
        for (l, (layer, ls)) in self
            .model
            .layers
            .iter()
            .zip(st.layers[..cfg.num_hidden_layers].iter())
            .enumerate()
        {
            match (&layer.spec, ls) {
                (VkQwen4Spec::FullAttn { .. }, LayerState::Kv(kv)) => {
                    if let Some(prev) = seen_fmt {
                        if prev != KvFormat::F16 {
                            return Err(format!(
                                "handoff layer {l}: mixed KV formats ({prev:?} vs F16)"
                            ));
                        }
                    } else {
                        seen_fmt = Some(KvFormat::F16);
                    }
                    if kv.n_kv != n_kv || kv.head_dim != hd {
                        return Err(format!(
                            "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                            kv.n_kv, kv.head_dim, n_kv, hd
                        ));
                    }
                    if kv.sliding {
                        return Err(format!(
                            "handoff layer {l}: Qwen4 MoE full-attention layer must be linear (sliding == false)"
                        ));
                    }
                    if pos > kv.cap {
                        return Err(format!(
                            "handoff layer {l}: pos {pos} exceeds kv.cap {}",
                            kv.cap
                        ));
                    }
                    let expected = kv.n_kv * kv.cap * kv.head_dim;
                    if kv.k.len() != expected || kv.v.len() != expected {
                        return Err(format!(
                            "handoff layer {l}: kv buffer len mismatch (k={}, v={}, expected={expected})",
                            kv.k.len(),
                            kv.v.len()
                        ));
                    }
                }
                (VkQwen4Spec::FullAttn { .. }, LayerState::KvQ8(kv)) => {
                    if let Some(prev) = seen_fmt {
                        if prev != KvFormat::Q8G32 {
                            return Err(format!(
                                "handoff layer {l}: mixed KV formats ({prev:?} vs Q8G32)"
                            ));
                        }
                    } else {
                        seen_fmt = Some(KvFormat::Q8G32);
                    }
                    if kv.n_kv != n_kv || kv.head_dim != hd {
                        return Err(format!(
                            "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                            kv.n_kv, kv.head_dim, n_kv, hd
                        ));
                    }
                    if kv.sliding {
                        return Err(format!(
                            "handoff layer {l}: Qwen4 MoE full-attention layer must be linear (sliding == false)"
                        ));
                    }
                    if pos > kv.cap {
                        return Err(format!(
                            "handoff layer {l}: pos {pos} exceeds kv.cap {}",
                            kv.cap
                        ));
                    }
                    let expected = kv.n_kv * kv.cap * kv.head_dim;
                    let expected_sc = expected / 32;
                    if kv.k.len() != expected
                        || kv.v.len() != expected
                        || kv.k_sc.len() != expected_sc
                        || kv.v_sc.len() != expected_sc
                    {
                        return Err(format!(
                            "handoff layer {l}: q8 kv buffer len mismatch (k={}, v={}, k_sc={}, v_sc={}, expected=({expected},{expected_sc}))",
                            kv.k.len(),
                            kv.v.len(),
                            kv.k_sc.len(),
                            kv.v_sc.len()
                        ));
                    }
                }
                (VkQwen4Spec::DeltaNet { .. }, LayerState::Recurrent(r)) => {
                    if r.conv.len() != conv_len || r.s.len() != s_len {
                        return Err(format!(
                            "handoff layer {l}: DeltaNet len mismatch (conv={}, s={}, expected conv={}, s={})",
                            r.conv.len(),
                            r.s.len(),
                            conv_len,
                            s_len
                        ));
                    }
                }
                (VkQwen4Spec::FullAttn { .. }, _) => {
                    return Err(format!(
                        "handoff layer {l}: expected LayerState::Kv or LayerState::KvQ8 for full attention"
                    ));
                }
                (VkQwen4Spec::DeltaNet { .. }, _) => {
                    return Err(format!(
                        "handoff layer {l}: expected LayerState::Recurrent for DeltaNet"
                    ));
                }
            }
        }

        let decoded_ple = if let Some(ple) = &self.ple_state {
            let LayerState::Recurrent(r) = &st.layers[cfg.num_hidden_layers] else {
                return Err("handoff PLE slot: expected LayerState::Recurrent".into());
            };
            let expected_conv = ple.state_len * cfg.hc_hidden_size();
            if r.conv.len() != expected_conv {
                return Err(format!(
                    "handoff PLE conv_hist len mismatch: got {}, expected {expected_conv}",
                    r.conv.len()
                ));
            }
            let prev_tokens = decode_u32_pair_from_f32s(&r.s)?;
            Some((prev_tokens, &r.conv[..]))
        } else {
            None
        };

        self.expert_cache.cancel_all_prefetches();

        let align16 = |x: usize| (x + 15) & !15;
        let live_q8_words = pos * (kv_dim / 4);
        let live_sc_words = pos * (kv_dim / 64);
        let live_q8_bytes = live_q8_words * 4;
        let live_sc_bytes = live_sc_words * 4;
        let off_kq = 0usize;
        let off_ks = align16(live_q8_bytes);
        let off_vq = align16(off_ks + live_sc_bytes);
        let off_vs = align16(off_vq + live_q8_bytes);
        let layer_stg_bytes = align16(off_vs + live_sc_bytes);

        let stg_guard = if pos > 0 && self.model.num_full_attn > 0 {
            let total_stg_bytes = (self.model.num_full_attn * layer_stg_bytes).max(256);
            let stg = VkBufGuard::new(vk, vk.alloc_buffer(total_stg_bytes, true)?);
            unsafe { ptr::write_bytes(stg.get().mapped, 0, total_stg_bytes) };
            Some(stg)
        } else {
            None
        };

        enum ImportJob<'a> {
            KvHalf {
                src: &'a [u16],
                src_cap: usize,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
            },
            KvQ8Half {
                src_q: &'a [u8],
                src_sc: &'a [u16],
                src_cap: usize,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
            },
            DeltaNet {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let st_base = self.state_buf.mapped as *mut f32;
        let mut jobs: Vec<ImportJob<'_>> =
            Vec::with_capacity(cfg.num_hidden_layers + self.model.num_full_attn);

        for (layer, ls) in self
            .model
            .layers
            .iter()
            .zip(st.layers[..cfg.num_hidden_layers].iter())
        {
            match (&layer.spec, ls) {
                (VkQwen4Spec::FullAttn { kv_buf_idx, .. }, LayerState::Kv(kv)) => {
                    if let Some(ref stg) = stg_guard {
                        let base_ptr =
                            unsafe { stg.get().mapped.add(*kv_buf_idx * layer_stg_bytes) };
                        let kq = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_kq) as *mut u32,
                                live_q8_words,
                            )
                        };
                        let ks = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_ks) as *mut u32,
                                live_sc_words,
                            )
                        };
                        let vq = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_vq) as *mut u32,
                                live_q8_words,
                            )
                        };
                        let vs = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_vs) as *mut u32,
                                live_sc_words,
                            )
                        };
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.k,
                            src_cap: kv.cap,
                            q8: kq,
                            sc: ks,
                        });
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.v,
                            src_cap: kv.cap,
                            q8: vq,
                            sc: vs,
                        });
                    }
                }
                (VkQwen4Spec::FullAttn { kv_buf_idx, .. }, LayerState::KvQ8(kv)) => {
                    if let Some(ref stg) = stg_guard {
                        let base_ptr =
                            unsafe { stg.get().mapped.add(*kv_buf_idx * layer_stg_bytes) };
                        let kq = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_kq) as *mut u32,
                                live_q8_words,
                            )
                        };
                        let ks = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_ks) as *mut u32,
                                live_sc_words,
                            )
                        };
                        let vq = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_vq) as *mut u32,
                                live_q8_words,
                            )
                        };
                        let vs = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_vs) as *mut u32,
                                live_sc_words,
                            )
                        };
                        jobs.push(ImportJob::KvQ8Half {
                            src_q: &kv.k,
                            src_sc: &kv.k_sc,
                            src_cap: kv.cap,
                            q8: kq,
                            sc: ks,
                        });
                        jobs.push(ImportJob::KvQ8Half {
                            src_q: &kv.v,
                            src_sc: &kv.v_sc,
                            src_cap: kv.cap,
                            q8: vq,
                            sc: vs,
                        });
                    }
                }
                (
                    VkQwen4Spec::DeltaNet {
                        state_conv_f32,
                        state_s_f32,
                        ..
                    },
                    LayerState::Recurrent(r),
                ) => {
                    let conv_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            st_base.add(*state_conv_f32 as usize),
                            conv_len,
                        )
                    };
                    let s_dst = unsafe {
                        std::slice::from_raw_parts_mut(st_base.add(*state_s_f32 as usize), s_len)
                    };
                    jobs.push(ImportJob::DeltaNet {
                        conv_src: &r.conv,
                        s_src: &r.s,
                        conv_dst,
                        s_dst,
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ImportJob<'_>| match job {
            ImportJob::KvHalf {
                src,
                src_cap,
                q8,
                sc,
            } => {
                f16_head_major_to_q8g32(src, n_kv, hd, src_cap, false, pos, false, 0..pos, q8, sc);
            }
            ImportJob::KvQ8Half {
                src_q,
                src_sc,
                src_cap,
                q8,
                sc,
            } => {
                q8g32_head_to_slot_major(src_q, src_sc, n_kv, hd, src_cap, false, pos, false, 0..pos, q8, sc);
            }
            ImportJob::DeltaNet {
                conv_src,
                s_src,
                conv_dst,
                s_dst,
            } => {
                conv_dst.copy_from_slice(conv_src);
                s_dst.copy_from_slice(s_src);
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if n_threads <= 1 {
            for job in jobs {
                run_job(job);
            }
        } else {
            let queue = Mutex::new(jobs);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        while let Some(job) = queue.lock().unwrap().pop() {
                            run_job(job);
                        }
                    });
                }
            });
        }

        if let Some(ref stg) = stg_guard {
            vk.begin_batch()?;
            for layer in &self.model.layers {
                if let VkQwen4Spec::FullAttn {
                    kv_buf_idx,
                    kv_k_q8,
                    kv_k_sc,
                    kv_v_q8,
                    kv_v_sc,
                    ..
                } = &layer.spec
                {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    let base = *kv_buf_idx * layer_stg_bytes;
                    vk.cmd_copy(stg.get(), base + off_kq, kvb, (*kv_k_q8 as usize) * 4, live_q8_bytes);
                    vk.cmd_copy(stg.get(), base + off_ks, kvb, (*kv_k_sc as usize) * 4, live_sc_bytes);
                    vk.cmd_copy(stg.get(), base + off_vq, kvb, (*kv_v_q8 as usize) * 4, live_q8_bytes);
                    vk.cmd_copy(stg.get(), base + off_vs, kvb, (*kv_v_sc as usize) * 4, live_sc_bytes);
                }
            }
            vk.submit_and_wait()?;
        }
        drop(stg_guard);

        if let (Some(ple), Some((prev_tokens, conv_lin))) = (&mut self.ple_state, decoded_ple) {
            ple.prev_tokens = prev_tokens;
            ple.ring_pos = 0;
            ple.conv_hist.copy_from_slice(conv_lin);
        }

        self.pos = pos;
        self.verify_ple_snaps_valid = false;
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        Ok(())
    }
}

impl Drop for Qwen4MoeVulkanSession {
    fn drop(&mut self) {
        // Snapshot live stats before teardown cancellation so Drop doesn't distort counters.
        let st = self.expert_cache.stats();
        let les = self.expert_cache.les_stats;
        let t1_prot = self.expert_cache.cache.pred_protected_count();
        let t2_prot = self
            .expert_cache
            .ram_tier
            .as_ref()
            .map(|t| t.pred_protected_count())
            .unwrap_or(0);
        // Stop/drain all async prefetch workers BEFORE freeing any buffers or dropping model mmap!
        self.expert_cache.cancel_all_prefetches();
        if self.profile && self.prof_tokens > 0 {
            let n = self.prof_tokens as f64;
            eprintln!(
                "[Qwen4-VK Profile] tokens={} slots={} ({} MiB) | avg/tok: gpu={:.1}ms miss_io={:.1}ms ple={:.1}ms | cache hit={:.1}% ({}/{}) evict={} promo={} | lookahead={} pf_issued={} pf_hits={} pf_wasted={} pf_hit_rate={:.1}%",
                self.prof_tokens,
                self.expert_cache.slot_locs.len(),
                self.expert_cache.slabs.iter().map(|s| s.size).sum::<usize>() / (1024 * 1024),
                (self.prof_gpu_us as f64 / 1000.0) / n,
                (self.prof_miss_us as f64 / 1000.0) / n,
                (self.prof_ple_us as f64 / 1000.0) / n,
                100.0 * st.hit_rate(),
                st.hits,
                st.hits + st.misses,
                st.evictions,
                st.promotions,
                if self.lookahead { "on" } else { "off" },
                st.prefetch_issued,
                st.prefetch_hits,
                st.prefetch_wasted,
                100.0 * st.prefetch_hit_rate(),
            );
            if let Some((path_label, dio)) = self.expert_cache.direct_io_stats() {
                eprintln!(
                    "[aegon-dio vk] path={} direct_reads={} bounce_reads={} buffered_reads={} bytes={} ({:.1} MiB)",
                    path_label,
                    dio.direct_reads,
                    dio.bounce_reads,
                    dio.buffered_reads,
                    dio.bytes_read,
                    dio.bytes_read as f64 / (1024.0 * 1024.0),
                );
            } else {
                eprintln!("[aegon-dio vk] path=legacy_mmap direct_reads=0 bounce_reads=0 buffered_reads=0 bytes=0");
            }
            if let Some(t2) = self.expert_cache.ram_tier_stats() {
                eprintln!(
                    "[aegon-t2 vk] hits={} misses={} ({:.1}%) demotions={} evictions={} resident={:.1} MiB (peak={:.1} MiB) chunks={} freed_pressure={} freed_trim={}",
                    t2.hits,
                    t2.misses,
                    t2.hit_rate() * 100.0,
                    t2.demotions,
                    t2.evictions,
                    t2.bytes_resident as f64 / (1024.0 * 1024.0),
                    t2.peak_bytes_resident as f64 / (1024.0 * 1024.0),
                    t2.chunks_resident,
                    t2.chunks_freed_pressure,
                    t2.chunks_freed_trim,
                );
            } else {
                eprintln!("[aegon-t2 vk] disabled");
            }
            let gate_cfg = self.expert_cache.gate.cfg;
            eprintln!(
                "[aegon-les vk] gate={} min_p={:.3} max={} | pf/tok: sub={:.2} used={:.2} waste={:.2} cancel={:.2} gated={:.2} res_prot={:.2} (tot sub={} used={} waste={} cancel={} [stale={} dem={}]) | prot_slots: t1={}(peak={}) t2={}(peak={}) | pf_wait={:.3}ms/tok ({}x) | demand_reads={:.2}/tok (tot={}) | warmup_sub={}",
                gate_cfg.enabled as u8,
                gate_cfg.min_expected_prob,
                if gate_cfg.max_per_layer == usize::MAX {
                    "unlim".to_string()
                } else {
                    gate_cfg.max_per_layer.to_string()
                },
                les.submitted as f64 / n,
                st.prefetch_hits as f64 / n,
                st.prefetch_wasted as f64 / n,
                st.prefetch_cancelled as f64 / n,
                les.gated_out as f64 / n,
                les.resident_protected as f64 / n,
                les.submitted,
                st.prefetch_hits,
                st.prefetch_wasted,
                st.prefetch_cancelled,
                les.cancelled_stale,
                les.cancelled_for_demand,
                t1_prot,
                les.peak_t1_protected,
                t2_prot,
                les.peak_t2_protected,
                (les.wait_ns as f64 / 1e6) / n,
                les.wait_events,
                les.demand_flash_reads as f64 / n,
                les.demand_flash_reads,
                les.warmup_submitted,
            );
        }
        if self.logits_hash_enabled && self.logits_hash_steps > 0 {
            eprintln!(
                "[aegon-logits-hash] steps={} hash={:016x}",
                self.logits_hash_steps, self.logits_hash
            );
        }
        if !self.vk_prof_totals.is_empty() {
            eprint!(
                "[Qwen4-VK GPU-TS] pre_toks={} dec_toks={} |",
                self.vk_prof_pre_toks, self.vk_prof_dec_toks
            );
            for (k, v) in &self.vk_prof_totals {
                eprint!(" {k}={v:.1}ms");
            }
            eprintln!();
            eprintln!(
                "[Qwen4-VK Dtype] pre_grp={:?} pre_m2_grp={:?} pre_asgn={:?} pre_m2_asgn={:?} dec_asgn={:?}",
                self.vk_prof_pre_groups,
                self.vk_prof_pre_m2_groups,
                self.vk_prof_pre_assigns,
                self.vk_prof_pre_m2_assigns,
                self.vk_prof_dec_assigns
            );
        }
        let vk = &self.model.vk;
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
        let b1 = std::mem::replace(&mut self.state_buf, z());
        let b2 = std::mem::replace(&mut self.act_buf, z());
        let b3 = std::mem::replace(&mut self.io_buf, z());
        if b1.buffer != 0 { vk.free_buffer(b1); }
        if b2.buffer != 0 { vk.free_buffer(b2); }
        if b3.buffer != 0 { vk.free_buffer(b3); }
        for kb in self.kv_bufs.drain(..) {
            if kb.buffer != 0 { vk.free_buffer(kb); }
        }
        if let Some(ws) = self.verify_ws.take() {
            ws.free(vk);
        }
        for sb in self.verify_snap_bufs.drain(..) {
            if sb.buffer != 0 { vk.free_buffer(sb); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::mtp::NgramDrafter;
    use aegon_core::sampler::Sampler;
    use std::path::Path;
    use std::time::Instant;

    fn argmax(logits: &[f32]) -> usize {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    }

    #[test]
    fn qwen4_moe_vk_batched_prefill_and_verify_e2e() {
        let default_path = "/tmp/Qwen4-35B-A3B.aegon";
        let model_path = match std::env::var("AEGON_QWEN4_MODEL") {
            Ok(p) if !p.trim().is_empty() => p,
            _ if Path::new(default_path).exists() => default_path.to_string(),
            _ => {
                eprintln!(
                    "skipping qwen4_moe_vk_batched_prefill_and_verify_e2e: AEGON_QWEN4_MODEL unset and {default_path} not found"
                );
                return;
            }
        };
        if !Path::new(&model_path).exists() {
            eprintln!("skipping qwen4_moe_vk_batched_prefill_and_verify_e2e: {model_path} not found");
            return;
        }

        let weights = WeightSource::open(Path::new(&model_path)).expect("open Qwen4 model");
        let model = Arc::new(Qwen4MoeVulkanModel::load(weights, 1024).expect("load Qwen4 VK model"));
        eprintln!(
            "Loaded Qwen4 MoE VK model: {} on {} (layers={}, experts={}, top_k={}, ple_layers={:?})",
            model_path,
            model.vk.device_name,
            model.cfg.num_hidden_layers,
            model.cfg.num_experts,
            model.cfg.num_experts_per_tok,
            model.cfg.ple_layers,
        );

        // ~100-token grounded prompt with repeated identifiers so NgramDrafter gets real matches
        let prompt = concat!(
            "<|im_start|>user\n",
            "Telemetry Entry 1: Mission ORION-9472 launched from Pad 39A with fuel pressure 412.5 psi.\n",
            "Telemetry Entry 2: Mission ORION-9472 reached orbital insertion at T+512 seconds.\n",
            "Telemetry Entry 3: Mission ORION-9472 confirmed beacon ORION-9472 on primary channel Alpha-7.\n",
            "Repeat the exact mission code, pad number, fuel pressure, and primary channel verbatim.<|im_end|>\n",
            "<|im_start|>assistant\n<think>\n</think>\n"
        );
        let prompt_ids = model.tokenizer.encode(prompt, true);
        eprintln!("Prompt tokens: {}", prompt_ids.len());
        assert!(
            prompt_ids.len() >= 64,
            "expected ~100 prompt tokens, got {}",
            prompt_ids.len()
        );

        let n_gen = 32usize;
        let n_layers = model.cfg.num_hidden_layers as f64;

        // 1. Baseline: fresh session with per-token forward_token prefill + 32 greedy tokens
        let (ref_logits, ref_tokens, ref_prefill_s, ref_decode_s) = {
            let mut s_ref = Qwen4MoeVulkanSession::new(Arc::clone(&model), 1024, 4)
                .expect("create baseline session");
            let t0 = Instant::now();
            for (i, &tok) in prompt_ids.iter().enumerate() {
                s_ref
                    .forward_token(tok, i + 1 == prompt_ids.len())
                    .expect("baseline forward_token");
            }
            let prefill_s = t0.elapsed().as_secs_f64();
            let logits_snap = s_ref.logits.clone();
            let first_tok = argmax(&logits_snap) as u32;

            let mut out_toks = Vec::with_capacity(n_gen);
            out_toks.push(first_tok);
            let mut cur = first_tok;
            let td0 = Instant::now();
            for _ in 1..n_gen {
                s_ref.forward_token(cur, true).expect("baseline decode");
                cur = argmax(&s_ref.logits) as u32;
                out_toks.push(cur);
            }
            let decode_s = td0.elapsed().as_secs_f64();
            let (h, m, ra, ur) = s_ref.expert_cache_stats();
            eprintln!(
                "[Baseline per-token] prefill={:.2} tok/s ({:.2}s) | decode={:.2} tok/s ({:.2}s) | cache hit={:.1}% ({}/{}) | reads/layer={:.1}",
                prompt_ids.len() as f64 / prefill_s,
                prefill_s,
                (n_gen - 1) as f64 / decode_s,
                decode_s,
                100.0 * h as f64 / (h + m).max(1) as f64,
                h,
                h + m,
                ur as f64 / (n_layers * (prompt_ids.len() + n_gen - 1) as f64),
            );
            let _ = ra;
            (logits_snap, out_toks, prefill_s, decode_s)
        };

        // 2. Batched prefill_tokens on a fresh session + 32 greedy decode tokens
        let (batched_prefill_s, prefill_routed, prefill_unique, _bat_toks) = {
            let mut s_bat = Qwen4MoeVulkanSession::new(Arc::clone(&model), 1024, 4)
                .expect("create batched session");
            let t0 = Instant::now();
            s_bat.prefill_tokens(&prompt_ids).expect("batched prefill_tokens");
            let prefill_s = t0.elapsed().as_secs_f64();
            let (h, m, ra, ur) = s_bat.expert_cache_stats();

            let mut max_diff = 0.0f32;
            for (&a, &b) in ref_logits.iter().zip(s_bat.logits.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
            let ref_arg = argmax(&ref_logits);
            let bat_arg = argmax(&s_bat.logits);
            eprintln!(
                "[Batched prefill] prefill={:.2} tok/s ({:.2}s, {:.2}x vs baseline) | final logits max_abs_diff={:.5} | argmax ref={} bat={} | expert reads: {} -> {} ({:.1}% saved, {:.1} -> {:.1} reads/layer/tok) | cache hit={:.1}%",
                prompt_ids.len() as f64 / prefill_s,
                prefill_s,
                ref_prefill_s / prefill_s,
                max_diff,
                ref_arg,
                bat_arg,
                ra,
                ur,
                100.0 * (1.0 - ur as f64 / ra.max(1) as f64),
                ra as f64 / (n_layers * prompt_ids.len() as f64),
                ur as f64 / (n_layers * prompt_ids.len() as f64),
                100.0 * h as f64 / (h + m).max(1) as f64,
            );
            assert_eq!(
                bat_arg, ref_arg,
                "prefill_tokens argmax mismatch (bat={bat_arg} vs ref={ref_arg}, max_abs_diff={max_diff})"
            );

            let mut out_toks = Vec::with_capacity(n_gen);
            let mut cur = bat_arg as u32;
            out_toks.push(cur);
            for _ in 1..n_gen {
                s_bat.forward_token(cur, true).expect("batched continuation decode");
                cur = argmax(&s_bat.logits) as u32;
                out_toks.push(cur);
            }
            assert_eq!(
                out_toks, ref_tokens,
                "32-token greedy continuation after prefill_tokens diverged from per-token baseline"
            );
            (prefill_s, ra, ur, out_toks)
        };

        // 3. Speculative verify path on a fresh session: NgramDrafter + forced-wrong drafts for rollback!
        {
            let mut s_ver = Qwen4MoeVulkanSession::new(Arc::clone(&model), 1024, 4)
                .expect("create verify session");
            assert!(s_ver.can_speculative_verify(4));
            for (i, &tok) in prompt_ids.iter().enumerate() {
                s_ver.forward_token(tok, i + 1 == prompt_ids.len()).expect("verify session ref prefill");
            }
            let (_, _, ra0, ur0) = s_ver.expert_cache_stats();

            let mut drafter = NgramDrafter::new(3);
            drafter.extend_tokens(&prompt_ids);
            let mut sampler = Sampler::new(0.0, 1, 1.0, 0);

            let first_tok = argmax(&s_ver.logits) as u32;
            let mut out_toks = vec![first_tok];
            drafter.push_token(first_tok);
            let mut cur = first_tok;
            let mut verify_logits: Vec<Vec<f32>> = Vec::new();
            let mut draft_buf: Vec<u32> = Vec::new();
            let mut step_idx = 0usize;
            let mut rollbacks = 0usize;
            let mut full_accepts = 0usize;
            let mut total_drafted = 0usize;
            let mut total_accepted = 0usize;

            let tv0 = Instant::now();
            while out_toks.len() < n_gen {
                let rem = n_gen - out_toks.len();
                let max_d = rem.min(3);
                draft_buf.clear();

                // Inject deliberate wrong drafts on early steps to guarantee all rollback paths (keep=1, 2, 3) run!
                if step_idx == 0 && max_d >= 3 {
                    // Force immediate rejection at draft 0 -> keep = 1
                    draft_buf.extend_from_slice(&[1, 2, 3]);
                } else if step_idx == 1 && max_d >= 3 && out_toks.len() + 1 < ref_tokens.len() {
                    // Force accept draft 0, reject draft 1 -> keep = 2
                    let true_next = ref_tokens[out_toks.len()];
                    draft_buf.extend_from_slice(&[true_next, (true_next + 7) % 1000 + 10, 42]);
                } else if step_idx == 2 && max_d >= 3 && out_toks.len() + 2 < ref_tokens.len() {
                    // Force accept drafts 0 & 1, reject draft 2 -> keep = 3
                    let t0 = ref_tokens[out_toks.len()];
                    let t1 = ref_tokens[out_toks.len() + 1];
                    draft_buf.extend_from_slice(&[t0, t1, (t1 + 11) % 1000 + 10]);
                } else {
                    drafter.draft(&mut draft_buf);
                    draft_buf.truncate(max_d);
                }
                step_idx += 1;

                if draft_buf.is_empty() {
                    s_ver.forward_token(cur, true).expect("verify fallback forward_token");
                    let next = argmax(&s_ver.logits) as u32;
                    out_toks.push(next);
                    drafter.push_token(next);
                    cur = next;
                } else {
                    let mut batch = Vec::with_capacity(1 + draft_buf.len());
                    batch.push(cur);
                    batch.extend_from_slice(&draft_buf);
                    s_ver
                        .forward_verify_batch(&batch, &mut verify_logits)
                        .expect("forward_verify_batch");
                    let refs: Vec<&[f32]> = verify_logits[..batch.len()]
                        .iter()
                        .map(|v| v.as_slice())
                        .collect();
                    let outcome = aegon_core::mtp::verify_draft_with_sampler(
                        &draft_buf,
                        &refs,
                        &mut sampler,
                    );
                    s_ver
                        .commit_verify(batch.len(), outcome.keep_tokens)
                        .expect("commit_verify");

                    total_drafted += draft_buf.len();
                    total_accepted += outcome.accepted_drafts;
                    if outcome.keep_tokens < batch.len() {
                        rollbacks += 1;
                    } else {
                        full_accepts += 1;
                    }

                    for &em in &outcome.emitted {
                        if out_toks.len() < n_gen {
                            out_toks.push(em);
                            drafter.push_token(em);
                        }
                    }
                    cur = *outcome.emitted.last().unwrap();
                }
            }
            let verify_s = tv0.elapsed().as_secs_f64();
            let (_, _, ra1, ur1) = s_ver.expert_cache_stats();
            let v_ra = ra1 - ra0;
            let v_ur = ur1 - ur0;
            eprintln!(
                "[Verify B=2..4] decode={:.2} tok/s ({:.2}s, {:.2}x vs baseline) | drafted={} accepted={} rollbacks={} full_accepts={} | expert reads: {} -> {} ({:.1}% saved)",
                (n_gen - 1) as f64 / verify_s,
                verify_s,
                ref_decode_s / verify_s,
                total_drafted,
                total_accepted,
                rollbacks,
                full_accepts,
                v_ra,
                v_ur,
                100.0 * (1.0 - v_ur as f64 / v_ra.max(1) as f64),
            );
            assert!(rollbacks >= 3, "expected forced-wrong rollbacks to trigger, got {rollbacks}");
            assert_eq!(
                out_toks, ref_tokens,
                "32-token greedy decode via forward_verify_batch+commit_verify diverged from plain greedy decode!"
            );
        }
        // 4. L+1 Lookahead ON vs OFF exact-output equivalence (--temp 0) + prefetch hit/waste metrics
        {
            let (off_logits, off_tokens, off_stats) = {
                let mut s_off = Qwen4MoeVulkanSession::new_with_lookahead(
                    Arc::clone(&model),
                    1024,
                    4,
                    false,
                )
                .expect("create lookahead=off session");
                s_off.prefill_tokens(&prompt_ids).expect("lookahead=off prefill");
                let lsnap = s_off.logits.clone();
                let mut cur = argmax(&lsnap) as u32;
                let mut toks = vec![cur];
                for _ in 1..n_gen {
                    s_off.forward_token(cur, true).expect("lookahead=off decode");
                    cur = argmax(&s_off.logits) as u32;
                    toks.push(cur);
                }
                (lsnap, toks, s_off.cache_stats())
            };
            let (on_logits, on_tokens, on_stats) = {
                let mut s_on = Qwen4MoeVulkanSession::new_with_lookahead(
                    Arc::clone(&model),
                    1024,
                    4,
                    true,
                )
                .expect("create lookahead=on session");
                s_on.prefill_tokens(&prompt_ids).expect("lookahead=on prefill");
                let lsnap = s_on.logits.clone();
                let mut cur = argmax(&lsnap) as u32;
                let mut toks = vec![cur];
                for _ in 1..n_gen {
                    s_on.forward_token(cur, true).expect("lookahead=on decode");
                    cur = argmax(&s_on.logits) as u32;
                    toks.push(cur);
                }
                (lsnap, toks, s_on.cache_stats())
            };
            let mut la_diff = 0.0f32;
            for (&a, &b) in off_logits.iter().zip(on_logits.iter()) {
                la_diff = la_diff.max((a - b).abs());
            }
            eprintln!(
                "[Lookahead ON vs OFF] logits max_abs_diff={la_diff:.6} | OFF: hit={:.1}% pf_issued={} | ON: hit={:.1}% pf_issued={} pf_hits={} pf_wasted={} pf_hit_rate={:.1}%",
                100.0 * off_stats.hit_rate(),
                off_stats.prefetch_issued,
                100.0 * on_stats.hit_rate(),
                on_stats.prefetch_issued,
                on_stats.prefetch_hits,
                on_stats.prefetch_wasted,
                100.0 * on_stats.prefetch_hit_rate(),
            );
            assert_eq!(off_stats.prefetch_issued, 0, "lookahead=off must not issue prefetches");
            assert!(on_stats.prefetch_issued > 0, "lookahead=on should issue L+1 prefetches");
            assert_eq!(
                on_tokens, off_tokens,
                "lookahead=on 32-token greedy output diverged from lookahead=off!"
            );
            assert_eq!(
                on_tokens, ref_tokens,
                "lookahead=on 32-token greedy output diverged from baseline!"
            );
            assert!(la_diff == 0.0, "expected bit-exact logits for lookahead on vs off, got {la_diff}");
        }
        let _ = (batched_prefill_s, prefill_routed, prefill_unique);
    }

    #[test]
    fn synthetic_qwen4_moe_vk_mixed_experts_cpu_and_batch_parity() {
        use aegon_core::format::{AegonWriter, ArchId, DType, encode_expert_map_entry};
        use aegon_core::quant::{
            fwht_inplace, q4_row_stride_bytes, quantize_matrix_q2_g32, quantize_matrix_q2_g64,
            quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
        };
        use aegon_cpu::qwen4_moe::{Qwen4MoeCpuModel, Qwen4MoeCpuSession};

        let gen_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = 2.0 * (((s >> 33) as f32) / ((1u64 << 31) as f32)) - 1.0;
                    u * scale
                })
                .collect()
        };
        let pack_expert_record = |dt: ExpertDType,
                                  wg: &[f32],
                                  wu: &[f32],
                                  wd: &[f32],
                                  hs: usize,
                                  inter: usize|
         -> Vec<u8> {
            let mut out = Vec::with_capacity(dt.record_bytes(hs, inter));
            match dt {
                ExpertDType::Q2G64 => {
                    out.extend_from_slice(&quantize_matrix_q2_g64(wg, inter, hs));
                    out.extend_from_slice(&quantize_matrix_q2_g64(wu, inter, hs));
                    out.extend_from_slice(&quantize_matrix_q2_g64(wd, hs, inter));
                }
                ExpertDType::Q2G32 => {
                    out.extend_from_slice(&quantize_matrix_q2_g32(wg, inter, hs));
                    out.extend_from_slice(&quantize_matrix_q2_g32(wu, inter, hs));
                    out.extend_from_slice(&quantize_matrix_q2_g32(wd, hs, inter));
                }
                ExpertDType::Q3G32 => {
                    out.extend_from_slice(&quantize_matrix_q3_g32(wg, inter, hs));
                    out.extend_from_slice(&quantize_matrix_q3_g32(wu, inter, hs));
                    out.extend_from_slice(&quantize_matrix_q3_g32(wd, hs, inter));
                }
                ExpertDType::Q4G32 => {
                    out.extend_from_slice(&quantize_matrix_q4_g32(wg, inter, hs));
                    out.extend_from_slice(&quantize_matrix_q4_g32(wu, inter, hs));
                    out.extend_from_slice(&quantize_matrix_q4_g32(wd, hs, inter));
                }
            }
            out
        };

        let hs = 64usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 32usize;
        let inter = 64usize;
        let n_layers = 2usize;
        let n_experts = 6usize;
        let topk = 4usize;
        let vocab = 16usize;

        let cfg = Qwen4MoeConfig {
            vocab_size: vocab,
            hidden_size: hs,
            num_hidden_layers: n_layers,
            hc_count: hc,
            hc_lowrank: hc_lr,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![false, false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: n_experts,
            num_experts_per_tok: topk,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 32,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let cfg_bytes = cfg.to_json_bytes();
        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let tok_bytes = tok.to_bytes();

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.35), r, c)
        };
        let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 1.0);
            let rs = q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                quantize_row_packed_q4_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        };

        let layer_hads = [6u32, 0u32];
        let mut layer_exp_w: Vec<Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>> = Vec::new();
        for l in 0..n_layers {
            let had = layer_hads[l];
            let mut exps = Vec::new();
            for e in 0..n_experts {
                let base_seed = 1000 + (l as u64) * 100 + (e as u64) * 3;
                let mut wg = gen_vec(inter * hs, base_seed, 0.6);
                let mut wu = gen_vec(inter * hs, base_seed + 1, 0.6);
                let mut wd = gen_vec(hs * inter, base_seed + 2, 0.6);
                if had > 0 {
                    for r in 0..inter {
                        fwht_inplace(&mut wg[r * hs..(r + 1) * hs], had);
                        fwht_inplace(&mut wu[r * hs..(r + 1) * hs], had);
                    }
                    for r in 0..hs {
                        fwht_inplace(&mut wd[r * inter..(r + 1) * inter], had);
                    }
                }
                exps.push((wg, wu, wd));
            }
            layer_exp_w.push(exps);
        }

        let write_model = |path: &Path, expert_mode: u8| {
            let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg_bytes, &tok_bytes).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
            wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(vocab, hs, 2)).unwrap();
            wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
            wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

            for l in 0..n_layers {
                let p = format!("blk.{l}");
                let s0 = 10 + (l as u64) * 20;
                wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s0)).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s0 + 1)).unwrap();
                wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[(2 * 64 * 2) as u64, hs as u64], &q4_mat(2 * 64 * 2, hs, s0 + 2)).unwrap();
                wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[64, hs as u64], &q4_mat(64, hs, s0 + 3)).unwrap();
                wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[64, hs as u64], &q4_mat(64, hs, s0 + 4)).unwrap();
                wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, 128], &q4_mat(hs, 128, s0 + 5)).unwrap();
                wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
                wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();

                wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s0 + 6)).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s0 + 7)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s0 + 8, 0.35))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s0 + 9, 0.2))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s0 + 10)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s0 + 11)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, s0 + 12)).unwrap();

                let had = layer_hads[l];
                let exps = &layer_exp_w[l];
                match expert_mode {
                    0 => {
                        // Homogeneous Q3_G32 (no map)
                        let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                        let mut blob = Vec::new();
                        for (wg, wu, wd) in exps {
                            blob.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, wg, wu, wd, hs, inter));
                        }
                        wr.add_tensor_with_flags(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[n_experts as u64, stride as u64], had, &blob).unwrap();
                    }
                    1 => {
                        // Permuted Q3_G32 with exps_map -> bit-identical to homogeneous
                        let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                        let perm = [4usize, 1, 5, 0, 3, 2];
                        let mut blob = Vec::new();
                        let mut map_u16 = [0u16; 6];
                        for (local_idx, &eid) in perm.iter().enumerate() {
                            let (wg, wu, wd) = &exps[eid];
                            blob.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, wg, wu, wd, hs, inter));
                            map_u16[eid] = encode_expert_map_entry(ExpertDType::Q3G32, local_idx).unwrap();
                        }
                        let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                        wr.add_tensor_with_flags(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[n_experts as u64, stride as u64], had, &blob).unwrap();
                        wr.add_tensor(&format!("{p}.exps_map"), DType::U16, &[n_experts as u64], &map_bytes).unwrap();
                    }
                    _ => {
                        // Layer 0: all 4 formats mixed; Layer 1: Q2_G64 + Q3_G32 mixed
                        let dtypes: [ExpertDType; 6] = if l == 0 {
                            [
                                ExpertDType::Q2G64,
                                ExpertDType::Q2G32,
                                ExpertDType::Q3G32,
                                ExpertDType::Q4G32,
                                ExpertDType::Q2G64,
                                ExpertDType::Q3G32,
                            ]
                        } else {
                            [
                                ExpertDType::Q3G32,
                                ExpertDType::Q2G64,
                                ExpertDType::Q3G32,
                                ExpertDType::Q2G64,
                                ExpertDType::Q3G32,
                                ExpertDType::Q2G64,
                            ]
                        };
                        let mut buckets: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                        let mut counts = [0usize; 4];
                        let mut map_u16 = [0u16; 6];
                        for (eid, &dt) in dtypes.iter().enumerate() {
                            let fi = dt.fmt_id() as usize;
                            let local_idx = counts[fi];
                            counts[fi] += 1;
                            let (wg, wu, wd) = &exps[eid];
                            buckets[fi].extend_from_slice(&pack_expert_record(dt, wg, wu, wd, hs, inter));
                            map_u16[eid] = encode_expert_map_entry(dt, local_idx).unwrap();
                        }
                        for &dt in &ExpertDType::ALL {
                            let fi = dt.fmt_id() as usize;
                            if counts[fi] > 0 {
                                let stride = dt.record_bytes(hs, inter);
                                wr.add_tensor_with_flags(
                                    &dt.tensor_name(l),
                                    dt.dtype(),
                                    &[counts[fi] as u64, stride as u64],
                                    had,
                                    &buckets[fi],
                                )
                                .unwrap();
                            }
                        }
                        let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                        wr.add_tensor(&format!("{p}.exps_map"), DType::U16, &[n_experts as u64], &map_bytes).unwrap();
                    }
                }
            }
            wr.finish().unwrap();
        };

        let pid = std::process::id();
        let p_hom = std::env::temp_dir().join(format!("aegon_vk_q4m_hom_{pid}.aegon"));
        let p_map = std::env::temp_dir().join(format!("aegon_vk_q4m_map_{pid}.aegon"));
        let p_mix = std::env::temp_dir().join(format!("aegon_vk_q4m_mix_{pid}.aegon"));
        write_model(&p_hom, 0);
        write_model(&p_map, 1);
        write_model(&p_mix, 2);

        let prompt: [u32; 10] = [2, 5, 7, 3, 11, 4, 9, 6, 13, 8];
        let verify_toks: [u32; 4] = [10, 12, 3, 14];

        let (cpu_l1, cpu_l10, cpu_l14) = {
            let ws = WeightSource::open(&p_mix).unwrap();
            let model = Arc::new(Qwen4MoeCpuModel::load(ws).unwrap());
            let mut sess = Qwen4MoeCpuSession::new(model, 64, 2);
            let mut l1 = Vec::new();
            for (i, &t) in prompt.iter().enumerate() {
                sess.forward_token(t, i == 0 || i + 1 == prompt.len()).unwrap();
                if i == 0 { l1 = sess.logits.clone(); }
            }
            let l10 = sess.logits.clone();
            for (i, &t) in verify_toks.iter().enumerate() {
                sess.forward_token(t, i + 1 == verify_toks.len()).unwrap();
            }
            (l1, l10, sess.logits.clone())
        };

        // 2. Vulkan on mixed model: token-by-token (lookahead ON & OFF), batched prefill, and verify batch
        let vk_mix_model = Arc::new(
            Qwen4MoeVulkanModel::load(WeightSource::open(&p_mix).unwrap(), 64).unwrap(),
        );
        let (vk_tok_l1, vk_tok_l10, vk_tok_l14) = {
            let mut sess = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&vk_mix_model), 64, 2, true).unwrap();
            let mut l1 = Vec::new();
            for (i, &t) in prompt.iter().enumerate() {
                sess.forward_token(t, i == 0 || i + 1 == prompt.len()).unwrap();
                if i == 0 { l1 = sess.logits.clone(); }
            }
            let l10 = sess.logits.clone();
            for (i, &t) in verify_toks.iter().enumerate() {
                sess.forward_token(t, i + 1 == verify_toks.len()).unwrap();
            }
            (l1, l10, sess.logits.clone())
        };
        let vk_tok_nola_l10 = {
            let mut sess = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&vk_mix_model), 64, 2, false).unwrap();
            for (i, &t) in prompt.iter().enumerate() {
                sess.forward_token(t, i + 1 == prompt.len()).unwrap();
            }
            sess.logits.clone()
        };
        let (vk_bat_l10, vk_ver_l14) = {
            let mut sess = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&vk_mix_model), 64, 2, true).unwrap();
            sess.prefill_tokens(&prompt).unwrap();
            let l10 = sess.logits.clone();
            let mut ver_logits = Vec::new();
            sess.forward_verify_batch(&verify_toks, &mut ver_logits).unwrap();
            sess.commit_verify(verify_toks.len(), verify_toks.len()).unwrap();
            (l10, ver_logits[verify_toks.len() - 1].clone())
        };

        // 3. Homogeneous Q3_G32 vs permuted exps_map Q3_G32 on Vulkan (decode + batched prefill)
        let run_vk_both = |p: &Path| -> (Vec<f32>, Vec<f32>) {
            let m = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(p).unwrap(), 64).unwrap());
            let mut s1 = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&m), 64, 2, true).unwrap();
            for (i, &t) in prompt.iter().enumerate() {
                s1.forward_token(t, i + 1 == prompt.len()).unwrap();
            }
            let mut s2 = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&m), 64, 2, true).unwrap();
            s2.prefill_tokens(&prompt).unwrap();
            (s1.logits.clone(), s2.logits.clone())
        };
        let (hom_tok, hom_bat) = run_vk_both(&p_hom);
        let (map_tok, map_bat) = run_vk_both(&p_map);

        for p in [p_hom, p_map, p_mix] {
            let _ = std::fs::remove_file(&p);
        }

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };

        let d_tok1_cpu = max_diff(&vk_tok_l1, &cpu_l1);
        let d_tok_cpu = max_diff(&vk_tok_l10, &cpu_l10);
        let d_bat_tok = max_diff(&vk_bat_l10, &vk_tok_l10);
        let d_bat_cpu = max_diff(&vk_bat_l10, &cpu_l10);
        let d_ver_tok = max_diff(&vk_ver_l14, &vk_tok_l14);
        let d_ver_cpu = max_diff(&vk_ver_l14, &cpu_l14);
        let d_la = max_diff(&vk_tok_l10, &vk_tok_nola_l10);
        let l1_scale = cpu_l1.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let l10_scale = cpu_l10.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let l14_scale = cpu_l14.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        eprintln!(
            "[Synthetic Mixed Qwen4-VK Parity] has_dp4a={} | l1_scale={l1_scale:.3} tok1_vs_cpu={d_tok1_cpu:.6} | l10_scale={l10_scale:.3} tok_vs_cpu={d_tok_cpu:.6} bat_vs_tok={d_bat_tok:.6} bat_vs_cpu={d_bat_cpu:.6} | l14_scale={l14_scale:.3} ver_vs_tok={d_ver_tok:.6} ver_vs_cpu={d_ver_cpu:.6} la_diff={d_la:.6}",
            vk_mix_model.vk.has_dp4a,
        );

        assert!(vk_tok_l10.iter().all(|v| v.is_finite()));
        assert!(vk_bat_l10.iter().all(|v| v.is_finite()));
        assert!(vk_ver_l14.iter().all(|v| v.is_finite()));
        let logit_scale = vk_tok_l10.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(logit_scale > 0.1, "expected non-trivial logit magnitude, got {logit_scale}");
        let tol = (0.05 * logit_scale).max(5e-2);
        assert!(d_tok_cpu < tol, "mixed Vulkan decode vs CPU mismatch: max_diff={d_tok_cpu} tol={tol}");
        assert!(d_bat_tok < tol, "mixed Vulkan batched prefill vs decode mismatch: max_diff={d_bat_tok} tol={tol}");
        assert!(d_bat_cpu < tol, "mixed Vulkan batched prefill vs CPU mismatch: max_diff={d_bat_cpu} tol={tol}");
        assert!(d_ver_tok < tol, "mixed Vulkan verify batch vs decode mismatch: max_diff={d_ver_tok} tol={tol}");
        assert!(d_ver_cpu < tol, "mixed Vulkan verify batch vs CPU mismatch: max_diff={d_ver_cpu} tol={tol}");
        assert_eq!(argmax(&vk_tok_l10), argmax(&cpu_l10), "decode argmax mismatch vs CPU");
        assert_eq!(argmax(&vk_bat_l10), argmax(&vk_tok_l10), "batched prefill argmax mismatch vs decode");
        assert_eq!(argmax(&vk_ver_l14), argmax(&vk_tok_l14), "verify batch argmax mismatch vs decode");
        assert_eq!(vk_tok_l10, vk_tok_nola_l10, "lookahead ON vs OFF must be bit-identical on mixed model");
        assert_eq!(hom_tok, map_tok, "permuted Q3_G32 map decode must match homogeneous bit-for-bit");
        assert_eq!(hom_bat, map_bat, "permuted Q3_G32 map batched prefill must match homogeneous bit-for-bit");
    }

    #[test]
    fn synthetic_qwen4_moe_vk_rotated_lm_head_decode_parity() {
        use aegon_core::format::{AegonWriter, ArchId, DType};
        use aegon_core::quant::{
            fwht_inplace, q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
        };

        let gen_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = 2.0 * (((s >> 33) as f32) / ((1u64 << 31) as f32)) - 1.0;
                    u * scale
                })
                .collect()
        };

        let hs = 64usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 32usize;
        let inter = 64usize;
        let n_experts = 4usize;
        let topk = 2usize;
        let vocab = 16usize;

        let cfg = Qwen4MoeConfig {
            vocab_size: vocab,
            hidden_size: hs,
            num_hidden_layers: 1,
            hc_count: hc,
            hc_lowrank: hc_lr,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: n_experts,
            num_experts_per_tok: topk,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 32,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.35), r, c)
        };
        let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 1.0);
            let rs = q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                quantize_row_packed_q4_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        };

        let mut lm_w = gen_vec(vocab * hs, 2, 0.5);
        for r in 0..vocab {
            fwht_inplace(&mut lm_w[r * hs..(r + 1) * hs], 6);
        }
        let lm_q4 = quantize_matrix_q4_g32(&lm_w, vocab, hs);

        let path = std::env::temp_dir().join(format!("aegon_vk_q4m_rotlm_{}.aegon", std::process::id()));
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
            wr.add_tensor_with_flags("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], 6, &lm_q4).unwrap();
            wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
            wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

            wr.add_tensor("blk.0.hc_attn_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("blk.0.hc_attn_down_inject.weight", DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, 10)).unwrap();
            wr.add_tensor("blk.0.hc_attn_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 11)).unwrap();
            wr.add_tensor("blk.0.attn_q.weight", DType::Q4G32, &[256, hs as u64], &q4_mat(256, hs, 12)).unwrap();
            wr.add_tensor("blk.0.attn_k.weight", DType::Q4G32, &[64, hs as u64], &q4_mat(64, hs, 13)).unwrap();
            wr.add_tensor("blk.0.attn_v.weight", DType::Q4G32, &[64, hs as u64], &q4_mat(64, hs, 14)).unwrap();
            wr.add_tensor("blk.0.attn_output.weight", DType::Q4G32, &[hs as u64, 128], &q4_mat(hs, 128, 15)).unwrap();
            wr.add_tensor("blk.0.attn_q_norm.weight", DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
            wr.add_tensor("blk.0.attn_k_norm.weight", DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
            wr.add_tensor("blk.0.hc_ffn_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("blk.0.hc_ffn_down_inject.weight", DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, 16)).unwrap();
            wr.add_tensor("blk.0.hc_ffn_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 17)).unwrap();
            wr.add_tensor("blk.0.ffn_gate_inp.weight", DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, 18, 0.35))).unwrap();
            wr.add_tensor("blk.0.ffn_gate_inp_shexp.weight", DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, 19, 0.2))).unwrap();
            wr.add_tensor("blk.0.ffn_gate_shexp.weight", DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, 20)).unwrap();
            wr.add_tensor("blk.0.ffn_up_shexp.weight", DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, 21)).unwrap();
            wr.add_tensor("blk.0.ffn_down_shexp.weight", DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, 22)).unwrap();

            let stride = ExpertDType::Q4G32.record_bytes(hs, inter);
            let mut blob = Vec::new();
            for e in 0..n_experts {
                let s = 100 + (e as u64) * 3;
                blob.extend_from_slice(&q4_mat(inter, hs, s));
                blob.extend_from_slice(&q4_mat(inter, hs, s + 1));
                blob.extend_from_slice(&q4_mat(hs, inter, s + 2));
            }
            wr.add_tensor(&ExpertDType::Q4G32.tensor_name(0), DType::Q4G32, &[n_experts as u64, stride as u64], &blob).unwrap();
            wr.finish().unwrap();
        }

        let model = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&path).unwrap(), 32).unwrap());
        let _ = std::fs::remove_file(&path);
        assert_eq!(model.lm_chunks[0].mat.had_log2, 6);

        let prompt = [2u32, 5, 7, 3];
        // Cold-cache forward_token hits the async-overlap branch on first misses; subsequent warm steps hit the zero-miss branch.
        let mut s_tok = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 32, 2, false).unwrap();
        let mut tok_logits = Vec::new();
        for &t in &prompt {
            s_tok.forward_token(t, true).unwrap();
            tok_logits.push(s_tok.logits.clone());
        }
        // Reset and run again with warm expert cache so every token takes the zero-miss branch!
        s_tok.reset();
        let mut warm_logits = Vec::new();
        for &t in &prompt {
            s_tok.forward_token(t, true).unwrap();
            warm_logits.push(s_tok.logits.clone());
        }

        // Batched prefill (LogitsMode::LastOnly) + verify batch (LogitsMode::All)
        let mut s_bat = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 32, 2, false).unwrap();
        s_bat.prefill_tokens(&prompt).unwrap();
        let bat_last = s_bat.logits.clone();

        let mut s_ver = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 32, 2, false).unwrap();
        let mut ver_logits = Vec::new();
        s_ver.forward_verify_batch(&prompt, &mut ver_logits).unwrap();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let d_cold_warm = max_diff(&tok_logits[0], &warm_logits[0]);
        let d_last_bat = max_diff(&tok_logits[prompt.len() - 1], &bat_last);
        let d_last_ver = max_diff(&tok_logits[prompt.len() - 1], &ver_logits[prompt.len() - 1]);
        let d_first_ver = max_diff(&tok_logits[0], &ver_logits[0]);
        assert!(d_cold_warm < 1e-5, "cold vs warm rotated lm_head mismatch: {d_cold_warm}");
        assert!(d_first_ver < 1e-4, "tok0 vs verify rotated lm_head mismatch: {d_first_ver}");
        assert!(d_last_bat < 1e-4, "decode vs prefill rotated lm_head mismatch: {d_last_bat}");
        assert!(d_last_ver < 1e-4, "decode vs verify rotated lm_head mismatch: {d_last_ver}");
        assert_eq!(argmax(&tok_logits[0]), argmax(&ver_logits[0]));
        assert_eq!(argmax(&tok_logits[prompt.len() - 1]), argmax(&bat_last));
    }

    #[test]
    fn synthetic_qwen4_moe_vk_q3_q2_trunk_verify_batch_parity() {
        use aegon_core::format::{AegonWriter, ArchId, DType};
        use aegon_core::quant::{
            fwht_inplace, q4_row_stride_bytes, quantize_matrix_q2_g32, quantize_matrix_q2_g64,
            quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
        };

        let gen_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = 2.0 * (((s >> 33) as f32) / ((1u64 << 31) as f32)) - 1.0;
                    u * scale
                })
                .collect()
        };

        let hs = 64usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 64usize;
        let inter = 64usize;
        let n_layers = 2usize;
        let n_experts = 4usize;
        let topk = 2usize;
        let vocab = 16usize;

        let cfg = Qwen4MoeConfig {
            vocab_size: vocab,
            hidden_size: hs,
            num_hidden_layers: n_layers,
            hc_count: hc,
            hc_lowrank: hc_lr,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![false, false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: n_experts,
            num_experts_per_tok: topk,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 32,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let q_mat = |dt: DType, r: usize, c: usize, seed: u64, had: u32| -> Vec<u8> {
            let mut vals = gen_vec(r * c, seed, 0.45);
            if had > 0 {
                for row in 0..r {
                    fwht_inplace(&mut vals[row * c..(row + 1) * c], had);
                }
            }
            match dt {
                DType::Q4G32 => quantize_matrix_q4_g32(&vals, r, c),
                DType::Q3G32 => quantize_matrix_q3_g32(&vals, r, c),
                DType::Q2G32 => quantize_matrix_q2_g32(&vals, r, c),
                DType::Q2G64 => quantize_matrix_q2_g64(&vals, r, c),
                _ => unreachable!(),
            }
        };
        let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 1.0);
            let rs = q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                quantize_row_packed_q4_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        };

        let path = std::env::temp_dir().join(format!("aegon_vk_q4m_q32trunk_{}.aegon", std::process::id()));
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
            wr.add_tensor("output.weight", DType::Q3G32, &[vocab as u64, hs as u64], &q_mat(DType::Q3G32, vocab, hs, 2, 0)).unwrap();
            wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("output_hc_down.weight", DType::Q2G32, &[hc_lr as u64, hc_hs as u64], &q_mat(DType::Q2G32, hc_lr, hc_hs, 3, 0)).unwrap();
            wr.add_tensor("output_hc_up.weight", DType::Q2G64, &[hc_hs as u64, hc_lr as u64], &q_mat(DType::Q2G64, hc_hs, hc_lr, 4, 0)).unwrap();

            for l in 0..n_layers {
                let p = format!("blk.{l}");
                let s0 = 10 + (l as u64) * 20;
                // Mix Q3G32, Q2G32, Q2G64 across trunk projections, including FWHT had_log2=6 on layer 0.
                let had = if l == 0 { 6u32 } else { 0u32 };
                wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.hc_attn_down_inject.weight"), DType::Q3G32, &[(hc_lr + hc) as u64, hc_hs as u64], had, &q_mat(DType::Q3G32, hc_lr + hc, hc_hs, s0, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.hc_attn_up.weight"), DType::Q2G32, &[hc_hs as u64, hc_lr as u64], had, &q_mat(DType::Q2G32, hc_hs, hc_lr, s0 + 1, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.attn_q.weight"), DType::Q3G32, &[256, hs as u64], had, &q_mat(DType::Q3G32, 256, hs, s0 + 2, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.attn_k.weight"), DType::Q2G32, &[64, hs as u64], had, &q_mat(DType::Q2G32, 64, hs, s0 + 3, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.attn_v.weight"), DType::Q2G64, &[64, hs as u64], had, &q_mat(DType::Q2G64, 64, hs, s0 + 4, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.attn_output.weight"), DType::Q2G64, &[hs as u64, 128], had, &q_mat(DType::Q2G64, hs, 128, s0 + 5, had)).unwrap();
                wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();
                wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[64], &f32_bytes(&vec![1.0; 64])).unwrap();

                wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q2G64, &[(hc_lr + hc) as u64, hc_hs as u64], &q_mat(DType::Q2G64, hc_lr + hc, hc_hs, s0 + 6, 0)).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q3G32, &[hc_hs as u64, hc_lr as u64], &q_mat(DType::Q3G32, hc_hs, hc_lr, s0 + 7, 0)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s0 + 8, 0.35))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s0 + 9, 0.2))).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.ffn_gate_shexp.weight"), DType::Q3G32, &[inter as u64, hs as u64], had, &q_mat(DType::Q3G32, inter, hs, s0 + 10, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.ffn_up_shexp.weight"), DType::Q2G32, &[inter as u64, hs as u64], had, &q_mat(DType::Q2G32, inter, hs, s0 + 11, had)).unwrap();
                wr.add_tensor_with_flags(&format!("{p}.ffn_down_shexp.weight"), DType::Q2G64, &[hs as u64, inter as u64], had, &q_mat(DType::Q2G64, hs, inter, s0 + 12, had)).unwrap();

                let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                let mut blob = Vec::new();
                for e in 0..n_experts {
                    let s = 200 + (l as u64) * 50 + (e as u64) * 3;
                    blob.extend_from_slice(&q_mat(DType::Q3G32, inter, hs, s, 0));
                    blob.extend_from_slice(&q_mat(DType::Q3G32, inter, hs, s + 1, 0));
                    blob.extend_from_slice(&q_mat(DType::Q3G32, hs, inter, s + 2, 0));
                }
                wr.add_tensor(&ExpertDType::Q3G32.tensor_name(l), DType::Q3G32, &[n_experts as u64, stride as u64], &blob).unwrap();
            }
            wr.finish().unwrap();
        }

        let model = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&path).unwrap(), 64).unwrap());
        let _ = std::fs::remove_file(&path);

        let prompt = [2u32, 5, 7, 3, 11, 4, 9, 6, 13, 8];
        let verify_toks = [10u32, 12, 3, 14];

        // Sequential single-token decode (FP32 GEMV) over prompt + verify tokens
        let mut s_tok = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
        for (i, &t) in prompt.iter().enumerate() {
            s_tok.forward_token(t, i + 1 == prompt.len()).unwrap();
        }
        let tok_prefill_last = s_tok.logits.clone();
        let mut tok_ver_logits = Vec::new();
        for &t in &verify_toks {
            s_tok.forward_token(t, true).unwrap();
            tok_ver_logits.push(s_tok.logits.clone());
        }

        // Speculative verify batch (B=4 < 8) from identical prompt state — must match FP32 decode tightly!
        let mut s_ver = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
        for (i, &t) in prompt.iter().enumerate() {
            s_ver.forward_token(t, i + 1 == prompt.len()).unwrap();
        }
        let mut bat_ver_logits = Vec::new();
        s_ver.forward_verify_batch(&verify_toks, &mut bat_ver_logits).unwrap();
        s_ver.commit_verify(verify_toks.len(), verify_toks.len()).unwrap();

        // Batched prefill (B=10 >= 8) exercises the preserved DP4A prefill path for non-Q4 trunk mats.
        let mut s_pre = Qwen4MoeVulkanSession::new_with_lookahead(Arc::clone(&model), 64, 2, false).unwrap();
        s_pre.prefill_tokens(&prompt).unwrap();
        let bat_prefill_last = s_pre.logits.clone();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let d_pre = max_diff(&bat_prefill_last, &tok_prefill_last);
        let d_ver: f32 = bat_ver_logits
            .iter()
            .zip(tok_ver_logits.iter())
            .map(|(a, b)| max_diff(a, b))
            .fold(0.0f32, f32::max);
        let logit_scale = tok_prefill_last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let pre_tol = (0.10 * logit_scale).max(0.10);
        eprintln!(
            "[Synthetic Q3/Q2 Trunk Parity] has_dp4a={} prefill_diff={d_pre:.7} (tol={pre_tol:.4}) verify_max_diff={d_ver:.7}",
            model.vk.has_dp4a
        );
        assert!(bat_prefill_last.iter().all(|v| v.is_finite()));
        assert!(d_pre < pre_tol, "Q3/Q2 trunk batched prefill vs decode exceeded tolerance: {d_pre} >= {pre_tol}");
        assert!(d_ver < 1e-4, "Q3/Q2 trunk verify batch vs decode drifted (Q8 DP4A leak?): {d_ver}");
        for i in 0..verify_toks.len() {
            assert_eq!(
                argmax(&bat_ver_logits[i]),
                argmax(&tok_ver_logits[i]),
                "verify token {i} argmax mismatch"
            );
        }
    }

    #[test]
    fn qwen4_moe_vk_load_validates_expert_and_topk_bounds() {
        use aegon_core::format::{AegonWriter, ArchId};

        let base_cfg = Qwen4MoeConfig {
            vocab_size: 16,
            hidden_size: 64,
            num_hidden_layers: 1,
            hc_count: 2,
            hc_lowrank: 32,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 64,
            shared_expert_intermediate_size: 64,
            ple_layers: vec![],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 32,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let tok = AegonTokenizer {
            vocab: (0..16).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..16).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let tok_bytes = tok.to_bytes();

        let bad_cases = [
            (0usize, 1usize, "num_experts=0"),
            (257, 4, "num_experts=257"),
            (8, 0, "num_experts_per_tok=0"),
            (32, 17, "num_experts_per_tok=17"),
            (4, 5, "num_experts_per_tok=5"),
        ];
        for (i, &(ne, tk, needle)) in bad_cases.iter().enumerate() {
            let mut cfg = base_cfg.clone();
            cfg.num_experts = ne;
            cfg.num_experts_per_tok = tk;
            let p = std::env::temp_dir().join(format!(
                "aegon_vk_q4m_badcfg_{}_{}.aegon",
                std::process::id(),
                i
            ));
            let wr = AegonWriter::create(&p, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok_bytes).unwrap();
            wr.finish().unwrap();
            let err = Qwen4MoeVulkanModel::load(WeightSource::open(&p).unwrap(), 32)
                .err()
                .expect("expected load error for out-of-bounds expert/top_k config");
            let _ = std::fs::remove_file(&p);
            assert!(err.contains(needle), "case ({ne}, {tk}): expected '{needle}' in err '{err}'");
        }
    }
}
