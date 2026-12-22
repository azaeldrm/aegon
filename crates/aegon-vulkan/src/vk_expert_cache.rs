//! Reusable bounded Vulkan MoE expert cache (`T1` pinned slabs + `T2` reclaimable RAM tier +
//! `O_DIRECT` + `L+1` async lookahead prefetch), shared by `qwen4_moe_vk` and `qwen35_vk`.
//!
//! Supports both uniform single-pool caches (`ExpertCachePolicy::Single`, exact legacy Qwen4
//! behavior) and two-size-class pools (`ExpertCachePolicy::TwoPool`, e.g. mixed `Q2_G64`/`Q3_G32`
//! `.aegon` packs) without wasting pinned GPU slots.

use std::ptr;
use std::sync::Arc;

use aegon_core::format::{ExpertDType, align_up};
use aegon_core::gguf::GgmlType;
use aegon_core::moe_cache::{
    CacheError, CacheStats, EvictedSlot, ExpertAssignment, ExpertCache, ExpertCacheConfig,
    ExpertCachePolicy, ExpertKey, GroupedPlan, MIN_EXPERT_CACHE_SLOTS, PinnedBudgetInput,
    PinnedBudgetPlan, SlotDecision, TwoPoolClassInfo, TwoPoolExpertCache, plan_pinned_budget_with,
    plan_slabs_pinned_for_mem, plan_two_pool_budget, read_q3_pool_pct_env,
};
use aegon_core::moe_prefetch::{
    DirectExpertFile, DirectIoStatsSnapshot, DirectReadReq, PrefetchGate, PrefetchJob,
    PrefetchLesStats, PrefetchOutcome, PrefetchPool, PrefetchSrc, PrefetchStatus,
    open_direct_expert_file_for_weights, plan_prefill_warmup, swap_or_demote_ram_tier,
    try_promote_from_ram_tier,
};
use aegon_core::moe_ram_tier::{MoeRamTier, RamTierStats};
use aegon_core::quant::{
    q2_g32_scales_offset, q2_g64_scales_offset, q3_g32_hi1_offset, q3_g32_scales_offset,
    q4_g32_scales_offset,
};
use aegon_core::weights::{AegonExpertLocation, TensorView, WeightSource};
use aegon_cpu::pool::CpuPool;

use crate::vk::{VkBuf, VkContext};

pub(crate) const VK_EXPERT_SLAB_BYTES: usize = 112 * 1024 * 1024; // Strictly <= 112 MiB per SSBO for Adreno 750 / Mali!
pub(crate) const VK_PREFETCH_STG_SLOTS: usize = 16; // Host-visible dGPU staging ring for L+1 async lookahead

#[inline]
pub(crate) fn lookahead_env_enabled() -> bool {
    std::env::var("AEGON_MOE_LOOKAHEAD")
        .map(|v| {
            let t = v.trim();
            t != "0" && !t.eq_ignore_ascii_case("false")
        })
        .unwrap_or(true)
}

#[cfg(unix)]
#[inline]
pub(crate) fn madvise_willneed(ptr: *const u8, len: usize) {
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
pub(crate) fn madvise_willneed(_ptr: *const u8, _len: usize) {}

#[inline]
fn validate_slot_payload_fits(payload_bytes: usize, slot_stride: usize, ctx: &str) -> Result<(), String> {
    debug_assert!(
        payload_bytes <= slot_stride,
        "{ctx}: payload_bytes ({payload_bytes}) > slot_stride ({slot_stride})"
    );
    if payload_bytes > slot_stride {
        return Err(format!(
            "{ctx}: expert payload ({payload_bytes} B) exceeds slot stride ({slot_stride} B)"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct ExpertFormatLayout {
    pub gate_words: u32,
    pub up_words: u32,
    pub gate_hi1_words: u32,
    pub gate_sc_words: u32,
    pub down_hi1_words: u32,
    pub down_sc_words: u32,
}

impl ExpertFormatLayout {
    pub(crate) fn for_dtype(dt: ExpertDType, hs: usize, inter: usize) -> Self {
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

pub(crate) struct ExpertNames {
    /// `false` for dense (non-MoE) layers (e.g. layer 0 in MiniCPM5-15B).
    pub has_experts: bool,
    pub is_aegon: bool,
    pub exps_had: u32,
    /// Per-expert dtype for `.aegon` layers (`len == num_experts`); empty for dense or GGUF layers.
    pub expert_dtypes: Vec<ExpertDType>,
    /// Bitmask of `1u8 << dt.fmt_id()` present in this `.aegon` layer (`0` for dense or GGUF).
    pub dtype_mask: u8,
    // GGUF fallback metadata (unused when `is_aegon == true` or `!has_experts`):
    pub gate: String,
    pub up: String,
    pub down: String,
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
}

impl ExpertNames {
    pub(crate) fn dense_placeholder() -> Self {
        Self {
            has_experts: false,
            is_aegon: false,
            exps_had: 0,
            expert_dtypes: Vec::new(),
            dtype_mask: 0,
            gate: String::new(),
            up: String::new(),
            down: String::new(),
            gate_ty: GgmlType::Q2K,
            up_ty: GgmlType::Q2K,
            down_ty: GgmlType::Q2K,
            gate_bytes: 0,
            up_bytes: 0,
            down_bytes: 0,
        }
    }

    pub(crate) fn aegon(
        exps_had: u32,
        expert_dtypes: Vec<ExpertDType>,
        dtype_mask: u8,
        gate: String,
        up: String,
        down: String,
    ) -> Self {
        Self {
            has_experts: true,
            is_aegon: true,
            exps_had,
            expert_dtypes,
            dtype_mask,
            gate,
            up,
            down,
            gate_ty: GgmlType::Q2K,
            up_ty: GgmlType::Q2K,
            down_ty: GgmlType::Q2K,
            gate_bytes: 0,
            up_bytes: 0,
            down_bytes: 0,
        }
    }

    #[inline]
    pub(crate) fn is_aegon(&self) -> bool {
        self.has_experts && self.is_aegon
    }

    #[inline]
    pub(crate) fn dtype_of(&self, eid: usize) -> ExpertDType {
        self.expert_dtypes[eid]
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ExpertSrc {
    pub g_src: usize,
    pub u_src: usize,
    pub d_src: usize,
    pub g_len: usize,
    pub u_len: usize,
    pub d_len: usize,
    pub total_len: usize,
    pub is_contiguous: bool,
}

impl ExpertSrc {
    pub(crate) const ZERO: Self = Self {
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
pub(crate) struct MissJob {
    pub dst: usize,
    pub slot_stride: usize,
    pub src: ExpertSrc,
    pub file_offset: u64,
    pub payload_len: usize,
    pub padded_len: usize,
    pub aligned_4k: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct StagingCopy {
    pub src_off: usize,
    pub dst_slab: usize,
    pub dst_off: usize,
    pub len: usize,
    pub slot: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct PendingSlotInfo {
    pub slot: usize,
    pub eid: usize,
    pub slab_idx: usize,
    pub byte_off: usize,
}

pub(crate) struct TwoPoolAnalysis {
    pub info: TwoPoolClassInfo,
    pub key_classes: Vec<u8>,
}

/// Inspect all MoE layers' expert records and determine whether two-size-class pools should
/// activate: returns `Some` iff all MoE layers are `.aegon` experts and there are **exactly two**
/// distinct 4 KiB-aligned slot strides across the model (e.g. `Q2_G64` + `Q3_G32`).
/// Uniform files (1 stride), GGUF files, and 3+-stride files return `None` (exact single-pool).
pub(crate) fn analyze_vk_expert_size_classes(
    expert_names: &[ExpertNames],
    hs: usize,
    moe_inter: usize,
    num_experts: usize,
) -> Option<TwoPoolAnalysis> {
    let num_layers = expert_names.len();
    if num_layers == 0 || num_experts == 0 {
        return None;
    }
    let dtype_strides = [
        align_up(ExpertDType::Q2G64.record_bytes(hs, moe_inter) as u64, 4096) as usize,
        align_up(ExpertDType::Q2G32.record_bytes(hs, moe_inter) as u64, 4096) as usize,
        align_up(ExpertDType::Q3G32.record_bytes(hs, moe_inter) as u64, 4096) as usize,
        align_up(ExpertDType::Q4G32.record_bytes(hs, moe_inter) as u64, 4096) as usize,
    ];

    let mut distinct: Vec<usize> = Vec::with_capacity(4);
    let mut saw_any_moe = false;
    for en in expert_names {
        if !en.has_experts {
            continue;
        }
        saw_any_moe = true;
        if !en.is_aegon || en.expert_dtypes.len() != num_experts {
            return None;
        }
        for &dt in &en.expert_dtypes {
            let s = dtype_strides[dt.fmt_id() as usize];
            if !distinct.contains(&s) {
                distinct.push(s);
            }
        }
    }
    if !saw_any_moe || distinct.len() != 2 {
        return None;
    }
    distinct.sort_unstable();
    let s0 = distinct[0];
    let s1 = distinct[1];

    let mut key_classes = vec![0u8; num_layers * num_experts];
    let mut total_experts = [0usize; 2];
    let mut max_layer_experts = [0usize; 2];
    for (l, en) in expert_names.iter().enumerate() {
        if !en.has_experts {
            continue;
        }
        let mut layer_cnt = [0usize; 2];
        for (e, &dt) in en.expert_dtypes.iter().enumerate() {
            let s = dtype_strides[dt.fmt_id() as usize];
            let c = usize::from(s == s1);
            key_classes[l * num_experts + e] = c as u8;
            layer_cnt[c] += 1;
        }
        total_experts[0] += layer_cnt[0];
        total_experts[1] += layer_cnt[1];
        max_layer_experts[0] = max_layer_experts[0].max(layer_cnt[0]);
        max_layer_experts[1] = max_layer_experts[1].max(layer_cnt[1]);
    }
    if total_experts[0] == 0 || total_experts[1] == 0 {
        return None;
    }
    Some(TwoPoolAnalysis {
        info: TwoPoolClassInfo {
            slot_strides: [s0, s1],
            total_experts,
            max_layer_experts,
        },
        key_classes,
    })
}

pub(crate) struct VkCacheLayoutPlan {
    pub slot_stride: usize,
    pub miss_chunk_cap: usize,
    pub staging_bytes: usize,
    pub pf_stg_bytes: usize,
    pub budget: PinnedBudgetPlan,
}

pub(crate) struct VkExpertCache {
    pub(crate) vk: Arc<VkContext>,
    pub(crate) slabs: Vec<VkBuf>,
    pub(crate) slot_locs: Vec<(usize, usize)>, // slot -> (slab_idx, byte_off)
    pub(crate) slot_strides: Vec<usize>,       // slot -> exact aligned class stride (s0 or s1)
    pub(crate) staging: VkBuf,                 // Ping-pong host-visible staging for demand misses on dGPU (256B on UMA)
    pub(crate) miss_chunk_cap: usize,
    pub(crate) slot_stride: usize,             // Max aligned slot stride (staging / T2 stride)
    pub(crate) cache: ExpertCachePolicy,
    pub(crate) two_pool_strides: Option<[usize; 2]>,
    // L+1 async lookahead + optional single-thread big-core O_DIRECT I/O worker + reclaimable T2 RAM tier
    pub(crate) lookahead: bool,
    pub(crate) direct_file: Option<DirectExpertFile>,
    pub(crate) ram_tier: Option<Arc<MoeRamTier>>,
    dtype_record_bytes: [usize; 4],
    layer_expert_dtypes: Vec<Vec<ExpertDType>>,
    layer_gguf_payload_bytes: Vec<usize>,
    pub(crate) prefetch_pool: Option<PrefetchPool>,
    pub(crate) prefetch_staging: VkBuf, // Host-visible dGPU prefetch staging ring (256B on UMA or lookahead off)
    slot_to_pf_stg: Vec<u16>,
    slot_pf_from_t2: Vec<bool>,
    slot_uma_t2_filled: Vec<bool>,
    pf_stg_busy: [bool; VK_PREFETCH_STG_SLOTS],
    pf_stg_to_release: Vec<usize>,
    pub(crate) active_pf_slots: Vec<(usize, usize, u32)>, // (slot, target_layer, eid)
    pub(crate) gate: PrefetchGate,
    pub(crate) les_stats: PrefetchLesStats,
    last_la_submit: Option<(usize, std::time::Instant)>,
    // dGPU-only readback staging for demoting evicted VRAM slots into T2 (256B on UMA or T2 off)
    demote_staging: VkBuf,
    demote_cap: usize,
    slot_pending_demote: Vec<Option<(ExpertKey, u8)>>,
    in_flight_demotes: Vec<(ExpertKey, u8, usize)>, // (old_key, old_freq, demote_stg_off)
}

impl VkExpertCache {
    pub(crate) fn compute_layout_and_plan(
        is_uma: bool,
        max_expert_bytes: usize,
        lookahead: bool,
        trunk_pinned_bytes: u64,
        kv_pinned_bytes: u64,
        t2_min_bytes: u64,
        sys_mem_at_load: Option<(u64, u64)>,
    ) -> Result<VkCacheLayoutPlan, String> {
        let slot_stride = align_up(max_expert_bytes as u64, 4096) as usize;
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

    /// Variant of [`Self::compute_layout_and_plan`] supporting custom `min_slots` (for tiny
    /// synthetic models with `< 64` total experts) and honoring `ScopedVkUmaOverride` on desktop.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_layout_and_plan_custom(
        hw_is_uma: bool,
        enforce_uma_ceiling: bool,
        max_expert_bytes: usize,
        lookahead: bool,
        trunk_pinned_bytes: u64,
        kv_pinned_bytes: u64,
        t2_min_bytes: u64,
        min_slots: usize,
        sys_mem_at_load: Option<(u64, u64)>,
    ) -> Result<VkCacheLayoutPlan, String> {
        let slot_stride = align_up(max_expert_bytes as u64, 4096) as usize;
        let miss_chunk_cap = if hw_is_uma {
            16usize
        } else {
            ((56 * 1024 * 1024) / slot_stride.max(1)).clamp(8, 16)
        };
        let staging_bytes = if hw_is_uma {
            256
        } else {
            2 * miss_chunk_cap * slot_stride
        };
        let pf_stg_bytes = if lookahead && !hw_is_uma {
            VK_PREFETCH_STG_SLOTS * slot_stride
        } else {
            256
        };
        let fixed_trunk = trunk_pinned_bytes
            .saturating_add(staging_bytes as u64)
            .saturating_add(pf_stg_bytes as u64);
        let read_u64_env = |k: &str| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .filter(|&v| v > 0)
        };
        let read_mb_env = |k: &str| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
        };
        let clamp_explicit = cfg!(target_os = "android") || enforce_uma_ceiling;
        let budget = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes: slot_stride,
            max_slab_bytes: VK_EXPERT_SLAB_BYTES,
            trunk_pinned_bytes: fixed_trunk,
            kv_pinned_bytes,
            t2_min_bytes,
            min_slots: min_slots.max(1),
            pinned_ceiling_env_mb: if enforce_uma_ceiling {
                read_u64_env("AEGON_PINNED_CEILING_MB")
            } else {
                None
            },
            moe_cache_env_mb: read_mb_env("AEGON_MOE_CACHE_MB"),
            legacy_cache_env_mb: read_mb_env("AEGON_EXPERT_CACHE_MB"),
            sys_mem: if enforce_uma_ceiling {
                sys_mem_at_load
            } else {
                None
            },
            clamp_explicit_to_ceiling: clamp_explicit,
        })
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
    pub(crate) fn new_with_plan(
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

        let num_moe_layers = expert_names.iter().filter(|en| en.has_experts).count();
        let total_model_experts = num_moe_layers.saturating_mul(num_experts);
        let effective_uma = vk.is_uma
            || aegon_core::mem_guard::vk_shares_system_ram_override() == Some(true);

        // Determine total approved slab byte budget (honoring mem_guard clamping on UMA).
        let mut effective_budget_bytes = (budget.slab_budget_bytes as u64).max(slot_stride as u64);
        let mut shrunk_by_mem_guard = false;
        if effective_uma {
            let floor_slots = (top_k * 2)
                .max(MIN_EXPERT_CACHE_SLOTS)
                .min(total_model_experts.max(1));
            let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride as u64);
            let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
            let desired = (plan.total_planned_bytes() as u64)
                .max(budget.slab_budget_bytes as u64)
                .max(slot_stride as u64);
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
                effective_budget_bytes = clamped.budget_bytes;
            }
        }

        // Check whether two-size-class pools should activate (mixed .aegon packs with 2 strides).
        let two_pool_analysis = analyze_vk_expert_size_classes(expert_names, hs, moe_inter, num_experts);

        let mut slabs: Vec<VkBuf> = Vec::new();
        let mut slot_locs: Vec<(usize, usize)> = Vec::new();
        let mut slot_strides: Vec<usize> = Vec::new();
        let mut two_pool_strides: Option<[usize; 2]> = None;
        let mut two_pool_t2_info: Option<([usize; 2], [usize; 2])> = None;

        let cache = if let Some(tp) = two_pool_analysis
            && let Ok(tp_plan) = plan_two_pool_budget(
                tp.info,
                effective_budget_bytes.min(usize::MAX as u64) as usize,
                VK_EXPERT_SLAB_BYTES,
                top_k,
                4,
                read_q3_pool_pct_env(),
            )
        {
            // Two-pool slab allocation: interleave Pool 0 (small stride s0) and Pool 1 (large
            // stride s1) so an OOM mid-allocation preserves the target split instead of starving Pool 1.
            let strides = tp_plan.slot_strides;
            let per_slab = tp_plan.slots_per_slab;
            let mut rem = tp_plan.target_slots;
            let mut pool_locs: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
            let mut alloc_bytes = [0usize; 2];
            let target_b = [tp_plan.pool_bytes[0].max(1), tp_plan.pool_bytes[1].max(1)];
            let mut failed = [false; 2];

            while (rem[0] > 0 && !failed[0]) || (rem[1] > 0 && !failed[1]) {
                let c = if rem[0] == 0 || failed[0] {
                    1
                } else if rem[1] == 0 || failed[1] {
                    0
                } else if (alloc_bytes[0] as u128) * (target_b[1] as u128)
                    <= (alloc_bytes[1] as u128) * (target_b[0] as u128)
                {
                    0
                } else {
                    1
                };
                let mut take = rem[c].min(per_slab[c]);
                let mut ok = false;
                while take >= 1 {
                    let bytes = take * strides[c];
                    if let Ok(buf) = vk.alloc_buffer(bytes, vk.is_uma) {
                        let slab_idx = slabs.len();
                        for i in 0..take {
                            pool_locs[c].push((slab_idx, i * strides[c]));
                        }
                        slabs.push(buf);
                        rem[c] -= take;
                        alloc_bytes[c] += bytes;
                        ok = true;
                        break;
                    }
                    if take <= 4 {
                        break;
                    }
                    take /= 2;
                }
                if !ok {
                    failed[c] = true;
                }
            }

            // Verify both pools met at least their hard decode floor; otherwise clean up & fail.
            let hard_floor = [
                top_k
                    .max(1)
                    .min(tp.info.max_layer_experts[0].max(1))
                    .min(tp.info.total_experts[0]),
                top_k
                    .max(1)
                    .min(tp.info.max_layer_experts[1].max(1))
                    .min(tp.info.total_experts[1]),
            ];
            if pool_locs[0].len() < hard_floor[0] || pool_locs[1].len() < hard_floor[1] {
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(format!(
                    "Vulkan two-pool expert cache OOM: allocated [{}, {}] slots below decode floor [{}, {}]",
                    pool_locs[0].len(),
                    pool_locs[1].len(),
                    hard_floor[0],
                    hard_floor[1]
                ));
            }

            let cap0 = pool_locs[0].len();
            let cap1 = pool_locs[1].len();
            slot_locs.reserve(cap0 + cap1);
            slot_strides.reserve(cap0 + cap1);
            for loc in pool_locs[0].drain(..) {
                slot_locs.push(loc);
                slot_strides.push(strides[0]);
            }
            for loc in pool_locs[1].drain(..) {
                slot_locs.push(loc);
                slot_strides.push(strides[1]);
            }
            two_pool_strides = Some(strides);
            two_pool_t2_info = Some((
                strides,
                [
                    tp.info.total_experts[0].saturating_sub(cap0),
                    tp.info.total_experts[1].saturating_sub(cap1),
                ],
            ));
            if vk.is_profiling() || std::env::var("AEGON_PROFILE").map(|v| v == "1").unwrap_or(false)
            {
                let total_mib = (alloc_bytes[0] + alloc_bytes[1]) as f64 / (1024.0 * 1024.0);
                eprintln!(
                    "[aegon:vk-cache] two-pool: cap0={} ({} KiB) + cap1={} ({} KiB) = {} slots ({:.1} MiB, large={:.1}%)",
                    cap0,
                    strides[0] / 1024,
                    cap1,
                    strides[1] / 1024,
                    cap0 + cap1,
                    total_mib,
                    tp_plan.large_pct,
                );
            }
            ExpertCachePolicy::TwoPool(TwoPoolExpertCache::new(
                num_layers,
                num_experts,
                top_k,
                [cap0, cap1],
                tp.key_classes,
                64 * top_k.max(1),
            ))
        } else {
            // Exact legacy single-pool slab allocation path (uniform files & GGUF unchanged).
            let mut slab_slot_counts: Vec<usize> = Vec::new();
            if shrunk_by_mem_guard {
                let total_slots = (effective_budget_bytes as usize / slot_stride).max(1);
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

            for slots_this_slab in slab_slot_counts {
                let slab_bytes = slots_this_slab * slot_stride;
                let Ok(buf) = vk.alloc_buffer(slab_bytes, vk.is_uma) else {
                    break;
                };
                let slab_idx = slabs.len();
                for i in 0..slots_this_slab {
                    slot_locs.push((slab_idx, i * slot_stride));
                    slot_strides.push(slot_stride);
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
                    slot_strides.push(slot_stride);
                }
                slabs.push(buf);
            }
            let min_usable = if plan.total_planned_slots() >= 16 {
                16
            } else {
                top_k.max(1)
            };
            if slot_locs.len() < min_usable {
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                slot_locs.clear();
                slot_strides.clear();
                let fb_slots = plan.fallback_slots.max(top_k.max(1));
                let fb_bytes = fb_slots * slot_stride;
                let buf = vk.alloc_buffer(fb_bytes, vk.is_uma)?;
                for i in 0..fb_slots {
                    slot_locs.push((0, i * slot_stride));
                    slot_strides.push(slot_stride);
                }
                slabs.push(buf);
            }
            let cap = slot_locs.len();
            ExpertCachePolicy::Single(ExpertCache::new(ExpertCacheConfig::new(
                num_layers,
                num_experts,
                top_k,
                cap,
            )))
        };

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
        let ram_tier = if let Some((t2_strides, not_in_t1)) = two_pool_t2_info {
            MoeRamTier::from_env_two_class(
                num_layers,
                num_experts,
                t2_strides,
                not_in_t1,
                direct_file.is_some(),
            )
        } else {
            let experts_not_in_t1 = total_model_experts.saturating_sub(cap);
            MoeRamTier::from_env(
                num_layers,
                num_experts,
                slot_stride,
                experts_not_in_t1,
                direct_file.is_some(),
            )
        };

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
            slot_strides,
            staging,
            miss_chunk_cap,
            slot_stride,
            cache,
            two_pool_strides,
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
    pub(crate) fn payload_len_for_key(&self, key: ExpertKey) -> usize {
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
    pub(crate) fn ram_tier_stats(&self) -> Option<RamTierStats> {
        self.ram_tier.as_ref().map(|t| t.stats())
    }

    #[inline]
    pub(crate) fn check_t2_pressure_now(&self, pinned_bytes: u64) -> usize {
        self.ram_tier
            .as_ref()
            .map(|t| t.check_pressure_now(pinned_bytes))
            .unwrap_or(0)
    }

    #[inline]
    pub(crate) fn maybe_check_t2_pressure(&self, pinned_bytes: u64) -> usize {
        self.ram_tier
            .as_ref()
            .map(|t| t.maybe_check_pressure(pinned_bytes))
            .unwrap_or(0)
    }

    /// On dGPU with T2 enabled, issue `cmd_copy(slab -> demote_staging)` for any evicted VRAM
    /// slots about to be overwritten by `stg_copies`/`pf_stg_copies`, followed by a transfer
    /// barrier so readback completes before the overwrite. No-op on UMA or when T2 is disabled.
    pub(crate) fn record_dgpu_demote_copies(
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
                let slot_cap = self.slot_strides[c.slot];
                let old_len = self.payload_len_for_key(old_key).min(slot_cap);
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
    pub(crate) fn finish_dgpu_demotes(&mut self) {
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
            let stride = self.slot_strides[slot];
            let new_len = self.payload_len_for_key(new_key);
            if new_len > stride {
                continue;
            }
            let (dst_slab, dst_off) = self.slot_locs[slot];
            let slot_buf = unsafe {
                std::slice::from_raw_parts_mut(self.slabs[dst_slab].mapped.add(dst_off), stride)
            };
            let hit = if let Some(ev) = find_ev(slot) {
                let old_len = self.payload_len_for_key(ev.key).min(stride);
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
            let stride = self.slot_strides[slot];
            let new_len = self.payload_len_for_key(new_key);
            if new_len > stride {
                continue;
            }
            let (dst_slab, dst_off) = self.slot_locs[slot];
            let slot_buf = unsafe {
                std::slice::from_raw_parts_mut(self.slabs[dst_slab].mapped.add(dst_off), stride)
            };
            let hit = if let Some(ev) = find_ev(slot) {
                let old_len = self.payload_len_for_key(ev.key).min(stride);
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
    pub(crate) fn direct_io_stats(&self) -> Option<(&'static str, DirectIoStatsSnapshot)> {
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
    pub(crate) fn total_bytes(&self) -> u64 {
        let slabs: u64 = self.slabs.iter().map(|s| s.size as u64).sum();
        slabs
            .saturating_add(self.staging.size as u64)
            .saturating_add(self.prefetch_staging.size as u64)
            .saturating_add(self.demote_staging.size as u64)
    }

    #[inline]
    pub(crate) fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    #[inline]
    pub(crate) fn max_resolve_wave(&self) -> usize {
        let cap = self.cache.capacity().max(1);
        (cap / 2).max(16).min(cap).min(512)
    }

    /// Partition `unique_eids` of `layer` into waves guaranteed to fit inside `self.cache`
    /// (respecting per-class pool capacities in `TwoPool` mode as well as tiny caches).
    pub(crate) fn partition_waves(&self, layer: usize, unique_eids: &[usize]) -> Vec<Vec<usize>> {
        if unique_eids.is_empty() {
            return Vec::new();
        }
        if let Some([c0, c1]) = self.cache.class_capacities() {
            let lim0 = if c0 <= 16 { c0.max(1) } else { (c0 * 3 / 4).max(1) };
            let lim1 = if c1 <= 16 { c1.max(1) } else { (c1 * 3 / 4).max(1) };
            let max_total = self.max_resolve_wave().max(lim0.min(lim1));
            let mut waves: Vec<Vec<usize>> = Vec::new();
            let mut cur: Vec<usize> = Vec::new();
            let mut n = [0usize; 2];
            for &eid in unique_eids {
                let cls = self.cache.class_of(layer, eid as u32);
                let lim = if cls == 0 { lim0 } else { lim1 };
                if !cur.is_empty() && (n[cls] + 1 > lim || cur.len() >= max_total) {
                    waves.push(std::mem::take(&mut cur));
                    n = [0, 0];
                }
                cur.push(eid);
                n[cls] += 1;
            }
            if !cur.is_empty() {
                waves.push(cur);
            }
            waves
        } else {
            let max_w = self.max_resolve_wave().max(1);
            unique_eids.chunks(max_w).map(|c| c.to_vec()).collect()
        }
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
    pub(crate) fn release_pf_staging(&mut self) {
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
    pub(crate) fn cancel_all_prefetches(&mut self) {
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

    /// LES Rule 1 (start-of-layer prefetch hygiene, **100% non-blocking**).
    pub(crate) fn prepare_layer_prefetches(&mut self, layer: usize, picked_eids: &[u32]) {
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
                        i += 1;
                        continue;
                    }
                }
            } else {
                if from_t2 {
                    i += 1;
                    continue;
                }
                let pool = self.prefetch_pool.as_ref().unwrap();
                match pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        if is_uma {
                            self.cache.prefetch_complete(slot);
                            self.active_pf_slots.swap_remove(i);
                            continue;
                        }
                        i += 1;
                        continue;
                    }
                    PrefetchStatus::InFlight => {
                        if pool.cancel_slot(slot) {
                            self.cache.prefetch_cancel_queued(slot);
                            self.release_pf_slot_staging(slot);
                            self.les_stats.cancelled_for_demand += 1;
                            self.active_pf_slots.swap_remove(i);
                            continue;
                        }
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
    pub(crate) fn retire_layer_predictions(&mut self, layer: usize) {
        let _ = self.cache.retire_predicted_for_layer(layer);
        if let Some(ref t2) = self.ram_tier {
            let _ = t2.retire_predicted_for_layer(layer);
        }
    }

    /// Non-blocking harvest of finished or queued-stale prefetches from layers `<= cur_layer`.
    pub(crate) fn retire_stale_prefetches(&mut self, cur_layer: usize) {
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
                    PrefetchStatus::InFlight => {}
                }
            }
            i += 1;
        }
    }

    /// Submit a single non-resident flash prefetch for `(target_layer, eid_u32)`.
    fn submit_one_flash_prefetch(
        &mut self,
        weights: &WeightSource,
        target_layer: usize,
        en: &ExpertNames,
        eid_u32: u32,
    ) -> bool {
        if !en.has_experts {
            return false;
        }
        let is_uma = self.vk.is_uma;
        let eid = eid_u32 as usize;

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
        let slot_cap = self.slot_strides[slot];
        let (dst, dst_cap) = if is_uma {
            (unsafe { self.slabs[slab_idx].mapped.add(byte_off) }, slot_cap)
        } else {
            (
                unsafe { self.prefetch_staging.mapped.add(stg_idx * self.slot_stride) },
                self.slot_stride,
            )
        };

        // Demote any displaced T1 victim to T2 before overwriting (UMA directly; dGPU deferred).
        if let Some(ref t2) = self.ram_tier {
            if is_uma {
                if let Some(ev) = ev_opt {
                    let old_len = self.payload_len_for_key(ev.key).min(slot_cap);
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
            if validate_slot_payload_fits(loc.payload_len, slot_cap, "vk_prefetch_direct").is_err()
                || validate_slot_payload_fits(loc.padded_len, dst_cap, "vk_prefetch_direct_pad")
                    .is_err()
            {
                self.cache.prefetch_cancel_queued(slot);
                return false;
            }
            (
                PrefetchSrc::DirectRead {
                    file: df.clone(),
                    offset: loc.file_offset,
                    payload_len: loc.payload_len,
                    padded_len: loc.padded_len,
                },
                dst_cap,
            )
        } else {
            let Ok(exp_src) = Self::expert_src(weights, target_layer, en, eid) else {
                self.cache.prefetch_cancel_queued(slot);
                return false;
            };
            if validate_slot_payload_fits(exp_src.total_len, slot_cap, "vk_prefetch_mmap").is_err()
            {
                self.cache.prefetch_cancel_queued(slot);
                return false;
            }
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
    pub(crate) fn submit_lookahead_prefetches(
        &mut self,
        weights: &WeightSource,
        target_layer: usize,
        en: &ExpertNames,
        predicted_eids: &[u32],
        predicted_probs: &[f32],
    ) {
        if !self.lookahead || self.prefetch_pool.is_none() || !en.has_experts {
            return;
        }
        let (ema_read_us, io_depth_base) = {
            let pool = self.prefetch_pool.as_ref().unwrap();
            (pool.ema_read_us(), pool.pending_io_depth())
        };
        let window_us = self.gate.layer_window_us();
        let mut submitted_here = 0usize;

        for (&eid_u32, &prob) in predicted_eids.iter().zip(predicted_probs.iter()) {
            if self.cache.peek(target_layer, eid_u32).is_some() {
                let _ = self.cache.protect_predicted(target_layer, eid_u32);
                self.les_stats.resident_protected += 1;
                continue;
            }
            if let Some(ref t2) = self.ram_tier
                && t2.contains_and_protect(ExpertKey::new(target_layer, eid_u32))
            {
                self.les_stats.resident_protected += 1;
                continue;
            }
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

    /// LES Rule 4 (prediction-guided warm-up at the end of prefill).
    pub(crate) fn submit_warmup_prefetches(
        &mut self,
        weights: &WeightSource,
        expert_names: &[ExpertNames],
        per_layer_preds: &[Vec<(u32, f32)>],
    ) {
        if !self.lookahead || self.prefetch_pool.is_none() || per_layer_preds.is_empty() {
            return;
        }
        self.cache.retire_all_predicted();
        if let Some(ref t2) = self.ram_tier {
            t2.retire_all_predicted();
        }
        self.retire_stale_prefetches(usize::MAX);
        self.last_la_submit = None;

        let per_layer_prot_cap = self.gate.cfg.warmup_max_per_layer.max(2);
        for (layer, preds) in per_layer_preds.iter().enumerate() {
            if !expert_names.get(layer).is_some_and(|e| e.has_experts) {
                continue;
            }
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
                !expert_names.get(l).is_some_and(|en| en.has_experts)
                    || cache_ref.peek(l, e).is_some()
                    || t2_ref.is_some_and(|t2| t2.contains(ExpertKey::new(l, e)))
            },
        );

        for cand in candidates {
            if let Some(en) = expert_names.get(cand.layer)
                && en.has_experts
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

    /// Complete a demanded `PrefetchPending(slot)` according to the ownership handoff protocol.
    pub(crate) fn finish_pending_slot(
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
        let slot_cap = self.slot_strides[info.slot];
        validate_slot_payload_fits(copy_len, slot_cap, "vk_finish_pending_slot")?;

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
            let (dst, dst_cap) = if is_uma {
                (
                    unsafe { self.slabs[info.slab_idx].mapped.add(info.byte_off) },
                    slot_cap,
                )
            } else if let Some(s) = stg_slot {
                pf_stg_copies.push(StagingCopy {
                    src_off: s * self.slot_stride,
                    dst_slab: info.slab_idx,
                    dst_off: info.byte_off,
                    len: copy_len,
                    slot: info.slot,
                });
                self.pf_stg_to_release.push(s);
                (
                    unsafe { self.prefetch_staging.mapped.add(s * self.slot_stride) },
                    self.slot_stride,
                )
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
                    validate_slot_payload_fits(
                        loc.padded_len,
                        dst_cap,
                        "vk_finish_pending_direct_pad",
                    )?;
                    unsafe {
                        pool.read_demand(DirectReadReq {
                            file: df.clone(),
                            offset: loc.file_offset,
                            payload_len: loc.payload_len,
                            padded_len: loc.padded_len,
                            dst,
                            dst_cap,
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

    /// Phase 1 (< 2 us, zero blocking I/O): resolve `top_k <= 64` experts through
    /// `ExpertCachePolicy::plan_single`. Returns `hit_mask: u64` and fills `out_jobs`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_resolve(
        &mut self,
        weights: &WeightSource,
        layer: usize,
        en: &ExpertNames,
        selected_eids: &[u32],
        out_locs: &mut [(usize, usize)],
        out_copies: &mut Vec<StagingCopy>,
        out_pending: &mut Vec<PendingSlotInfo>,
        out_jobs: &mut Vec<MissJob>,
    ) -> Result<u64, String> {
        let top_k = selected_eids.len();
        if top_k > 64 {
            return Err(format!("VkExpertCache::plan_resolve top_k={top_k} > 64"));
        }
        self.prepare_layer_prefetches(layer, selected_eids);
        let mut decisions = [SlotDecision::Hit(0); 64];
        if let Err(CacheError::InsufficientCapacity { .. }) =
            self.cache
                .plan_single(layer, selected_eids, &mut decisions[..top_k])
        {
            self.cancel_all_prefetches();
            self.cache
                .plan_single(layer, selected_eids, &mut decisions[..top_k])
                .map_err(|e| format!("ExpertCache::plan_single failed: {e:?}"))?;
        }
        self.retire_layer_predictions(layer);

        let is_uma = self.vk.is_uma;
        let mut uma_filled_from_t2 = [false; 64];
        if self.ram_tier.is_some() {
            if is_uma {
                let mut miss_list: Vec<(usize, usize, u32)> = Vec::with_capacity(top_k);
                for k in 0..top_k {
                    if let SlotDecision::Miss(slot) = decisions[k] {
                        miss_list.push((k, slot, selected_eids[k]));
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
        out_jobs.clear();
        let mut hit_mask = 0u64;
        let mut stg_slot = 0usize;

        for k in 0..top_k {
            let eid = selected_eids[k] as usize;
            match decisions[k] {
                SlotDecision::Hit(slot) => {
                    out_locs[k] = self.slot_locs[slot];
                    hit_mask |= 1u64 << k;
                }
                SlotDecision::PrefetchPending(slot) => {
                    let (slab_idx, byte_off) = self.slot_locs[slot];
                    out_locs[k] = (slab_idx, byte_off);
                    let instant_uma_ready = is_uma
                        && self
                            .prefetch_pool
                            .as_ref()
                            .map(|p| p.try_ready(slot) == PrefetchStatus::Ready)
                            .unwrap_or(false);
                    if instant_uma_ready {
                        if let Some(pos) =
                            self.active_pf_slots.iter().position(|&(s, _, _)| s == slot)
                        {
                            self.active_pf_slots.swap_remove(pos);
                        }
                        self.cache.prefetch_complete(slot);
                        hit_mask |= 1u64 << k;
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
                    let slot_cap = self.slot_strides[slot];
                    out_locs[k] = (dst_slab, dst_off);
                    if is_uma && uma_filled_from_t2[k] {
                        hit_mask |= 1u64 << k;
                        continue;
                    }
                    let exp_len = Self::expert_payload_len(weights, layer, en, eid)?;
                    validate_slot_payload_fits(exp_len, slot_cap, "vk_plan_resolve")?;
                    let (write_ptr, dst_cap) = if is_uma {
                        (
                            unsafe { self.slabs[dst_slab].mapped.add(dst_off) },
                            slot_cap,
                        )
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
                        (
                            unsafe { self.staging.mapped.add(soff) },
                            self.slot_stride,
                        )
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
                            continue;
                        }
                    }
                    let job = if self.direct_file.is_some()
                        && en.is_aegon()
                        && let Ok(loc) = Self::expert_aegon_loc(weights, layer, eid)
                        && loc.aligned_4k
                    {
                        validate_slot_payload_fits(loc.padded_len, dst_cap, "vk_plan_resolve_pad")?;
                        MissJob {
                            dst: write_ptr as usize,
                            slot_stride: dst_cap,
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
                            slot_stride: dst_cap,
                            src: exp_src,
                            file_offset: 0,
                            payload_len: exp_src.total_len,
                            padded_len: exp_src.total_len,
                            aligned_4k: false,
                        }
                    };
                    out_jobs.push(job);
                }
            }
        }
        Ok(hit_mask)
    }

    /// Resolve a wave of grouped batch assignments through `ExpertCachePolicy::plan_grouped`.
    pub(crate) fn plan_grouped_wave(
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
                    self.resolve_uma_misses_against_t2(layer, &miss_list, evictions, &mut filled);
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_grouped_miss_chunk(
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
            let slot_cap = self.slot_strides[grp.slot];
            if self.vk.is_uma && self.slot_uma_t2_filled[grp.slot] {
                self.slot_uma_t2_filled[grp.slot] = false;
                continue;
            }
            let exp_len = Self::expert_payload_len(weights, layer, en, eid)?;
            validate_slot_payload_fits(exp_len, slot_cap, "vk_prepare_grouped_miss")?;
            let (dst, dst_cap) = if self.vk.is_uma {
                (
                    unsafe { self.slabs[dst_slab].mapped.add(dst_off) as usize },
                    slot_cap,
                )
            } else {
                let soff = (bank_slot_base + slot_i) * self.slot_stride;
                out_copies.push(StagingCopy {
                    src_off: soff,
                    dst_slab,
                    dst_off,
                    len: exp_len,
                    slot: grp.slot,
                });
                (
                    unsafe { self.staging.mapped.add(soff) as usize },
                    self.slot_stride,
                )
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
                validate_slot_payload_fits(loc.padded_len, dst_cap, "vk_prepare_grouped_miss_pad")?;
                MissJob {
                    dst,
                    slot_stride: dst_cap,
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
                    slot_stride: dst_cap,
                    src: exp_src,
                    file_offset: 0,
                    payload_len: exp_src.total_len,
                    padded_len: exp_src.total_len,
                    aligned_4k: false,
                }
            };
            out_jobs.push(job);
        }
        Ok(())
    }

    /// Execute demand miss jobs via the dedicated `O_DIRECT` thread (for 4 KiB-aligned `.aegon`)
    /// or multi-threaded `CpuPool` mmap copy (legacy / GGUF).
    pub(crate) fn execute_miss_jobs(&mut self, pool: &CpuPool, jobs: &[MissJob]) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        self.les_stats.demand_flash_reads += jobs.len() as u64;
        if let (Some(df), Some(dio_pool)) = (&self.direct_file, &self.prefetch_pool)
            && jobs.iter().all(|j| j.aligned_4k)
        {
            let mut reqs = Vec::with_capacity(jobs.len());
            for j in jobs {
                validate_slot_payload_fits(j.padded_len, j.slot_stride, "vk_direct_miss_batch")?;
                reqs.push(DirectReadReq {
                    file: df.clone(),
                    offset: j.file_offset,
                    payload_len: j.payload_len,
                    padded_len: j.padded_len,
                    dst: j.dst as *mut u8,
                    dst_cap: j.slot_stride,
                });
            }
            return unsafe { dio_pool.read_demand_batch(reqs) }
                .map_err(|e| format!("direct demand miss batch failed: {e}"));
        }
        for j in jobs {
            validate_slot_payload_fits(j.src.total_len, j.slot_stride, "vk_mmap_miss_batch")?;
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
