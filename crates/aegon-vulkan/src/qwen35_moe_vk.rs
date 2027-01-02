use std::ptr;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::Qwen35Config;
use aegon_core::fitq::FitqExpertHeader;
use aegon_core::format::{DATA_ALIGN, ExpertDType, align_up};
use aegon_core::moe_cache::{
    ExpertAssignment, GroupStatus, GroupedPlan, MIN_EXPERT_CACHE_SLOTS, PinnedBudgetInput,
    effective_mem_at_load, pinned_ceiling_bytes, plan_pinned_budget_with,
    read_system_memory_effective,
};
use aegon_core::moe_prefetch::PrefetchStatus;
use aegon_core::weights::WeightSource;
use aegon_cpu::pool::CpuPool;

use crate::ops::{ActMulPush, HcOpsPush, MoeReducePush, SlabBuilder};
use crate::vk::{FitqFwhtPush, FitqGemmPush, VkBuf, VkContext, VkPipelineObj};
use crate::vk_expert_cache::{
    ExpertFormatLayout, ExpertNames, MissJob, PendingSlotInfo, StagingCopy, VK_EXPERT_SLAB_BYTES,
    VK_PREFETCH_STG_SLOTS, VkExpertCache, lookahead_env_enabled,
};

const SPV_MOE_SLOT_Q2G64_GLU: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_slot_q2g64_glu.spv"));
const SPV_MOE_SLOT_Q2G64_DOWN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_slot_q2g64_down.spv"));
const SPV_MOE_SLOT_Q2G32_GLU: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_slot_q2g32_glu.spv"));
const SPV_MOE_SLOT_Q2G32_DOWN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_slot_q2g32_down.spv"));
const SPV_MOE_SLOT_Q3_GLU: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_slot_q3_glu.spv"));
const SPV_MOE_SLOT_Q3_DOWN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_slot_q3_down.spv"));
const SPV_MOE_SLOT_Q4_GLU: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_slot_q4_glu.spv"));
const SPV_MOE_SLOT_Q4_DOWN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_slot_q4_down.spv"));

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MoeSlotGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_rel: u32,
    pub g_hi1_rel: u32,
    pub g_sc_rel: u32,
    pub u_qs_rel: u32,
    pub u_hi1_rel: u32,
    pub u_sc_rel: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub route_ids_off: u32,
    pub counts_off: u32,
    pub slots_off: u32,
    pub lut_off: u32,
    pub batch: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MoeSlotDownPush {
    pub rows: u32,
    pub cols: u32,
    pub d_qs_rel: u32,
    pub d_hi1_rel: u32,
    pub d_sc_rel: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub route_ids_off: u32,
    pub route_w_off: u32,
    pub counts_off: u32,
    pub slots_off: u32,
    pub lut_off: u32,
    pub batch: u32,
    pub top_k: u32,
}

const _: () = {
    assert!(
        std::mem::size_of::<MoeSlotGluPush>() == 64 && std::mem::size_of::<MoeSlotGluPush>() <= 128,
        "MoeSlotGluPush must match vk_moe_slot_*_glu.comp (64 bytes)"
    );
    assert!(
        std::mem::size_of::<MoeSlotDownPush>() == 56 && std::mem::size_of::<MoeSlotDownPush>() <= 128,
        "MoeSlotDownPush must match vk_moe_slot_*_down.comp (56 bytes)"
    );
};

pub(crate) struct MoeSlotPipelines {
    pub glu: [[VkPipelineObj; 4]; 4],
    pub down: [[VkPipelineObj; 4]; 4],
}

impl MoeSlotPipelines {
    pub(crate) fn new(vk: &VkContext) -> Result<Self, String> {
        let glu_spvs = [
            SPV_MOE_SLOT_Q2G64_GLU,
            SPV_MOE_SLOT_Q2G32_GLU,
            SPV_MOE_SLOT_Q3_GLU,
            SPV_MOE_SLOT_Q4_GLU,
        ];
        let down_spvs = [
            SPV_MOE_SLOT_Q2G64_DOWN,
            SPV_MOE_SLOT_Q2G32_DOWN,
            SPV_MOE_SLOT_Q3_DOWN,
            SPV_MOE_SLOT_Q4_DOWN,
        ];
        let glu_push = std::mem::size_of::<MoeSlotGluPush>() as u32;
        let down_push = std::mem::size_of::<MoeSlotDownPush>() as u32;

        let mut created: Vec<VkPipelineObj> = Vec::with_capacity(32);
        let build_arr = |spvs: [&[u8]; 4],
                         n_bind: u32,
                         push: u32,
                         created: &mut Vec<VkPipelineObj>|
         -> Result<[[VkPipelineObj; 4]; 4], String> {
            let mut rows: Vec<[VkPipelineObj; 4]> = Vec::with_capacity(4);
            for spv in &spvs {
                let mut row: Vec<VkPipelineObj> = Vec::with_capacity(4);
                for mode in 0u32..4u32 {
                    let p = vk.create_compute_pipeline_spec(spv, n_bind, push, &[mode])?;
                    created.push(p);
                    row.push(p);
                }
                rows.push(row.try_into().ok().unwrap());
            }
            Ok(rows.try_into().ok().unwrap())
        };

        let glu = match build_arr(glu_spvs, 5, glu_push, &mut created) {
            Ok(g) => g,
            Err(e) => {
                for p in created {
                    vk.destroy_compute_pipeline(p);
                }
                return Err(e);
            }
        };
        let down = match build_arr(down_spvs, 6, down_push, &mut created) {
            Ok(d) => d,
            Err(e) => {
                for p in created {
                    vk.destroy_compute_pipeline(p);
                }
                return Err(e);
            }
        };
        Ok(Self { glu, down })
    }

    pub(crate) fn destroy(self, vk: &VkContext) {
        for row in self.glu {
            for p in row {
                if p.pipeline != 0 {
                    vk.destroy_compute_pipeline(p);
                }
            }
        }
        for row in self.down {
            for p in row {
                if p.pipeline != 0 {
                    vk.destroy_compute_pipeline(p);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35MoeMode {
    LegacyResident,
    AegonResident,
    AegonBounded,
}

#[derive(Debug, Clone)]
pub struct Qwen35VkMoeBudgetPlan {
    pub mode: Qwen35MoeMode,
    pub trunk_and_scratch_bytes: u64,
    pub kv_and_state_bytes: u64,
    pub all_resident_expert_bytes: u64,
    pub planned_expert_bytes: u64,
    pub total_planned_bytes: u64,
    pub ceiling_bytes: Option<u64>,
    pub max_slot_stride: usize,
    pub min_cache_slots: usize,
    pub refusal: Option<String>,
}

pub(crate) fn weights_has_aegon_moe(weights: &WeightSource, cfg: &Qwen35Config) -> bool {
    if cfg.moe.is_none() {
        return false;
    }
    (0..cfg.num_hidden_layers)
        .find(|&l| cfg.is_moe_layer(l))
        .is_some_and(|l| weights.has_aegon_experts(l))
}

pub(crate) fn weights_has_fitq_moe(weights: &WeightSource, cfg: &Qwen35Config) -> bool {
    if cfg.moe.is_none() {
        return false;
    }
    (0..cfg.num_hidden_layers)
        .find(|&l| cfg.is_moe_layer(l))
        .is_some_and(|l| weights.has_fitq_experts(l))
}

fn validate_fitq_rot(
    l: usize,
    eid: usize,
    label: &str,
    rot: u32,
    vec_len: usize,
) -> Result<(), String> {
    if rot == 1 {
        return Ok(());
    }
    if !rot.is_power_of_two() || !(2..=2048).contains(&rot) {
        return Err(format!(
            "blk.{l} FITQ expert {eid} unsupported {label}={rot} (expected 1 or power of 2 in 2..=2048)"
        ));
    }
    if !vec_len.is_multiple_of(rot as usize) {
        return Err(format!(
            "blk.{l} FITQ expert {eid} {label}={rot} does not divide vector len {vec_len}"
        ));
    }
    Ok(())
}

pub(crate) fn validate_fitq_expert_header(
    l: usize,
    eid: usize,
    hdr: &FitqExpertHeader,
    hs: usize,
    exp_inter: usize,
) -> Result<(), String> {
    if !hs.is_multiple_of(16) || !exp_inter.is_multiple_of(16) {
        return Err(format!(
            "blk.{l} FITQ experts require hs/exp_inter multiples of 16 (got hs={hs} exp_inter={exp_inter})"
        ));
    }
    if hdr.hs as usize != hs || hdr.inter as usize != exp_inter {
        return Err(format!(
            "blk.{l} FITQ expert {eid} header dims {}x{} != config {hs}x{exp_inter}",
            hdr.hs, hdr.inter
        ));
    }
    if hdr.gu_code_id > 15 || hdr.dn_code_id > 15 {
        return Err(format!(
            "blk.{l} FITQ expert {eid} unsupported code_id (gu={}, dn={})",
            hdr.gu_code_id, hdr.dn_code_id
        ));
    }
    validate_fitq_rot(l, eid, "gu_rot_in", hdr.gu_rot_in, hs)?;
    validate_fitq_rot(l, eid, "gu_rot_out", hdr.gu_rot_out, exp_inter)?;
    validate_fitq_rot(l, eid, "dn_rot_in", hdr.dn_rot_in, exp_inter)?;
    validate_fitq_rot(l, eid, "dn_rot_out", hdr.dn_rot_out, hs)?;
    Ok(())
}

pub(crate) fn estimate_fitq_moe_resident_bytes(
    weights: &WeightSource,
    cfg: &Qwen35Config,
) -> Result<(u64, usize, usize), String> {
    let moe = cfg.moe.as_ref().ok_or("missing moe config")?;
    let mut total = 0u64;
    let mut max_exp = weights
        .max_expert_bytes()
        .max(weights.max_expert_padded_bytes());
    let mut num_moe_layers = 0usize;

    for l in 0..cfg.num_hidden_layers {
        if !cfg.is_moe_layer(l) {
            continue;
        }
        if !weights.has_fitq_experts(l) {
            return Err(format!("blk.{l} expected FITQ experts in FITQ MoE model"));
        }
        num_moe_layers += 1;
        let cnt = weights.fitq_expert_count(l)?;
        if cnt != moe.num_experts {
            return Err(format!(
                "blk.{l} FITQ expert count {cnt} != moe.num_experts {}",
                moe.num_experts
            ));
        }
        for eid in 0..cnt {
            let loc = weights.fitq_expert_location(l, eid)?;
            max_exp = max_exp.max(loc.payload_len);
            total = total.saturating_add(align_up(loc.payload_len as u64, DATA_ALIGN));
        }
    }
    Ok((total, max_exp, num_moe_layers * moe.num_experts))
}

pub fn plan_qwen35_vk_moe_budget_with(
    is_aegon_moe: bool,
    is_uma: bool,
    trunk_and_scratch_bytes: u64,
    kv_and_state_bytes: u64,
    all_resident_expert_bytes: u64,
    max_expert_bytes: usize,
    total_model_experts: usize,
    top_k: usize,
    lookahead: bool,
    sys_mem: Option<(u64, u64)>,
    explicit_cache_mb: Option<usize>,
    mem_margin_bytes: u64,
    pinned_ceiling_env_mb: Option<u64>,
) -> Qwen35VkMoeBudgetPlan {
    let static_bytes = trunk_and_scratch_bytes.saturating_add(kv_and_state_bytes);
    if !is_aegon_moe {
        return Qwen35VkMoeBudgetPlan {
            mode: Qwen35MoeMode::LegacyResident,
            trunk_and_scratch_bytes,
            kv_and_state_bytes,
            all_resident_expert_bytes,
            planned_expert_bytes: all_resident_expert_bytes,
            total_planned_bytes: static_bytes.saturating_add(all_resident_expert_bytes),
            ceiling_bytes: None,
            max_slot_stride: 0,
            min_cache_slots: 0,
            refusal: None,
        };
    }

    let max_slot_stride = align_up(max_expert_bytes.max(4096) as u64, 4096) as usize;
    let min_cache_slots = MIN_EXPERT_CACHE_SLOTS
        .min(total_model_experts.max(1))
        .max(top_k.max(1));

    let ceiling_bytes = if let Some(mb) = pinned_ceiling_env_mb {
        Some(mb.saturating_mul(1024 * 1024))
    } else {
        sys_mem.map(|(tot, avail)| pinned_ceiling_bytes(tot, avail, 0))
    };
    let mem_guard_budget = sys_mem.map(|(_, avail)| avail.saturating_sub(mem_margin_bytes));
    let effective_uma_limit = match (ceiling_bytes, mem_guard_budget) {
        (Some(c), Some(m)) => Some(c.min(m)),
        (Some(c), None) => Some(c),
        (None, Some(m)) => Some(m),
        (None, None) => None,
    };

    let mode = if explicit_cache_mb.is_some() {
        Qwen35MoeMode::AegonBounded
    } else if !is_uma
        || effective_uma_limit
            .is_none_or(|lim| static_bytes.saturating_add(all_resident_expert_bytes) <= lim)
    {
        Qwen35MoeMode::AegonResident
    } else {
        Qwen35MoeMode::AegonBounded
    };

    if mode == Qwen35MoeMode::AegonResident {
        return Qwen35VkMoeBudgetPlan {
            mode,
            trunk_and_scratch_bytes,
            kv_and_state_bytes,
            all_resident_expert_bytes,
            planned_expert_bytes: all_resident_expert_bytes,
            total_planned_bytes: static_bytes.saturating_add(all_resident_expert_bytes),
            ceiling_bytes,
            max_slot_stride,
            min_cache_slots,
            refusal: None,
        };
    }

    let miss_chunk_cap = if is_uma {
        16usize
    } else {
        ((56 * 1024 * 1024) / max_slot_stride.max(1)).clamp(8, 16)
    };
    let staging_bytes = if is_uma {
        256u64
    } else {
        (2 * miss_chunk_cap * max_slot_stride) as u64
    };
    let pf_stg_bytes = if lookahead && !is_uma {
        (VK_PREFETCH_STG_SLOTS * max_slot_stride) as u64
    } else {
        256u64
    };
    let stg_overhead = staging_bytes.saturating_add(pf_stg_bytes);
    let min_slab_bytes = (min_cache_slots as u64).saturating_mul(max_slot_stride as u64);

    let budget_res = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes: max_slot_stride,
        max_slab_bytes: VK_EXPERT_SLAB_BYTES,
        trunk_pinned_bytes: trunk_and_scratch_bytes.saturating_add(stg_overhead),
        kv_pinned_bytes: kv_and_state_bytes,
        t2_min_bytes: 0,
        min_slots: min_cache_slots,
        pinned_ceiling_env_mb: if is_uma { pinned_ceiling_env_mb } else { None },
        moe_cache_env_mb: explicit_cache_mb,
        legacy_cache_env_mb: None,
        sys_mem: if is_uma { sys_mem } else { None },
        clamp_explicit_to_ceiling: is_uma || cfg!(target_os = "android"),
    });

    match budget_res {
        Ok(plan) => {
            let mut cache_bytes = plan.slab_budget_bytes as u64;
            let mut refusal = None;
            if is_uma {
                let explicit_b = explicit_cache_mb.map(|mb| (mb as u64).saturating_mul(1024 * 1024));
                let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
                    cache_bytes,
                    explicit_b.map(|req| req.min(cache_bytes)),
                    static_bytes.saturating_add(stg_overhead),
                    min_slab_bytes,
                    sys_mem.map(|(_, a)| a),
                    mem_margin_bytes,
                );
                cache_bytes = clamped.budget_bytes;
                if let Some(mg_lim) = mem_guard_budget
                    && static_bytes
                        .saturating_add(stg_overhead)
                        .saturating_add(cache_bytes)
                        > mg_lim
                    {
                        refusal = Some(format!(
                            "insufficient memory for minimum MoE expert cache ({} slots = {:.2} GiB); try --backend hexagon",
                            min_cache_slots,
                            min_slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        ));
                    }
            }
            let planned_expert_bytes = cache_bytes.saturating_add(stg_overhead);
            Qwen35VkMoeBudgetPlan {
                mode,
                trunk_and_scratch_bytes,
                kv_and_state_bytes,
                all_resident_expert_bytes,
                planned_expert_bytes,
                total_planned_bytes: static_bytes.saturating_add(planned_expert_bytes),
                ceiling_bytes: Some(plan.ceiling_bytes),
                max_slot_stride,
                min_cache_slots,
                refusal,
            }
        }
        Err(e) => {
            let planned_expert_bytes = min_slab_bytes.saturating_add(stg_overhead);
            Qwen35VkMoeBudgetPlan {
                mode,
                trunk_and_scratch_bytes,
                kv_and_state_bytes,
                all_resident_expert_bytes,
                planned_expert_bytes,
                total_planned_bytes: static_bytes.saturating_add(planned_expert_bytes),
                ceiling_bytes,
                max_slot_stride,
                min_cache_slots,
                refusal: Some(format!("{e}; try --backend hexagon")),
            }
        }
    }
}

pub(crate) fn estimate_aegon_moe_resident_bytes(
    weights: &WeightSource,
    cfg: &Qwen35Config,
) -> Result<(u64, usize, usize, bool), String> {
    let moe = cfg.moe.as_ref().ok_or("missing moe config")?;
    let hs = cfg.hidden_size;
    let exp_inter = moe.expert_intermediate;
    let mut total = 0u64;
    let mut max_exp = weights
        .max_expert_bytes()
        .max(weights.max_expert_padded_bytes());
    let mut num_moe_layers = 0usize;
    let mut any_had = false;
    let mut lut_words = 0usize;

    for l in 0..cfg.num_hidden_layers {
        if !cfg.is_moe_layer(l) {
            continue;
        }
        num_moe_layers += 1;
        if weights.layer_expert_had_log2(l) > 0 {
            any_had = true;
        }
        let dts = weights.layer_expert_dtypes(l)?;
        if dts.len() != moe.num_experts {
            return Err(format!(
                "blk.{l} .aegon expert_dtypes len {} != moe.num_experts {}",
                dts.len(),
                moe.num_experts
            ));
        }
        let mut counts = [0usize; 4];
        for &dt in &dts {
            counts[dt.fmt_id() as usize] += 1;
        }
        for &dt in &ExpertDType::ALL {
            let cnt = counts[dt.fmt_id() as usize];
            if cnt == 0 {
                continue;
            }
            let rec = dt.record_bytes(hs, exp_inter);
            max_exp = max_exp.max(rec);
            let stride = align_up(rec as u64, DATA_ALIGN) as usize;
            total = total.saturating_add((cnt as u64).saturating_mul(stride as u64));
            let n_slabs = (cnt * stride).div_ceil(VK_EXPERT_SLAB_BYTES);
            lut_words += n_slabs * moe.num_experts + cnt * 2;
        }
    }
    total = total.saturating_add(align_up((lut_words * 4) as u64, 256));
    Ok((total, max_exp, num_moe_layers * moe.num_experts, any_had))
}

pub(crate) fn plan_qwen35_vk_moe_budget_live(
    weights: &WeightSource,
    cfg: &Qwen35Config,
    is_uma: bool,
    trunk_and_scratch_bytes: u64,
    kv_and_state_bytes: u64,
) -> Result<Qwen35VkMoeBudgetPlan, String> {
    let Some(moe) = &cfg.moe else {
        return Ok(plan_qwen35_vk_moe_budget_with(
            false,
            is_uma,
            trunk_and_scratch_bytes,
            kv_and_state_bytes,
            0,
            0,
            0,
            0,
            false,
            None,
            None,
            0,
            None,
        ));
    };
    let is_fitq = weights_has_fitq_moe(weights, cfg);
    let is_aegon = weights_has_aegon_moe(weights, cfg);
    if !is_fitq && !is_aegon {
        return Ok(plan_qwen35_vk_moe_budget_with(
            false,
            is_uma,
            trunk_and_scratch_bytes,
            kv_and_state_bytes,
            0,
            0,
            0,
            moe.top_k,
            false,
            None,
            None,
            0,
            None,
        ));
    }
    let (all_resident_bytes, max_exp, total_experts) = if is_fitq {
        estimate_fitq_moe_resident_bytes(weights, cfg)?
    } else {
        let (bytes, mx, tot, _) = estimate_aegon_moe_resident_bytes(weights, cfg)?;
        (bytes, mx, tot)
    };
    let explicit_mb = aegon_core::mem_guard::explicit_moe_cache_bytes()
        .map(|b| ((b / (1024 * 1024)) as usize).max(1));
    let pinned_ceil_mb = std::env::var("AEGON_PINNED_CEILING_MB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0);
    let sys_mem = read_system_memory_effective();
    let margin = aegon_core::mem_guard::mem_margin_bytes();
    Ok(plan_qwen35_vk_moe_budget_with(
        true,
        is_uma,
        trunk_and_scratch_bytes,
        kv_and_state_bytes,
        all_resident_bytes,
        max_exp,
        total_experts,
        moe.top_k,
        lookahead_env_enabled(),
        sys_mem,
        explicit_mb,
        margin,
        pinned_ceil_mb,
    ))
}

pub(crate) struct VkAegonResidentBucket {
    pub moe_slab_idx: usize,
    pub dtype: ExpertDType,
    pub count: u32,
    pub decode_lut_off: u32,
    pub prefill_pairs_off: u32,
}

pub(crate) struct VkAegonResidentLayer {
    pub had_log2: u32,
    pub buckets: Vec<VkAegonResidentBucket>,
}

pub(crate) fn upload_aegon_resident_layer(
    vk: &VkContext,
    weights: &WeightSource,
    l: usize,
    hs: usize,
    exp_inter: usize,
    num_experts: usize,
    max_slab_bytes: usize,
    moe_slabs: &mut Vec<VkBuf>,
    lut_words: &mut Vec<u32>,
    exp_stage: &mut Vec<u8>,
) -> Result<(VkAegonResidentLayer, u32), String> {
    let had_log2 = weights.layer_expert_had_log2(l);
    validate_aegon_layer_had(l, had_log2, hs, exp_inter)?;
    let expert_dtypes = weights.layer_expert_dtypes(l)?;
    if expert_dtypes.len() != num_experts {
        return Err(format!(
            "blk.{l} .aegon expert_dtypes len {} != num_experts {num_experts}",
            expert_dtypes.len()
        ));
    }
    let mut by_dt: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (eid, &dt) in expert_dtypes.iter().enumerate() {
        validate_aegon_dtype_dims(l, dt, hs, exp_inter)?;
        by_dt[dt.fmt_id() as usize].push(eid);
    }

    let mut buckets = Vec::new();
    for &dt in &ExpertDType::ALL {
        let eids = &by_dt[dt.fmt_id() as usize];
        if eids.is_empty() {
            continue;
        }
        let rec_bytes = dt.record_bytes(hs, exp_inter);
        let stride_bytes = align_up(rec_bytes as u64, DATA_ALIGN) as usize;
        let max_per_slab = max_slab_bytes / stride_bytes;
        if max_per_slab == 0 {
            return Err(format!(
                "blk.{l} single {} expert ({stride_bytes} B) exceeds max slab ({max_slab_bytes} B)",
                dt.name()
            ));
        }
        let n_slabs = eids.len().div_ceil(max_per_slab);
        let per_slab = eids.len().div_ceil(n_slabs);

        let mut start = 0usize;
        while start < eids.len() {
            let end = (start + per_slab).min(eids.len());
            let chunk = &eids[start..end];
            let raw_bytes = chunk.len() * stride_bytes;
            let upload_bytes = align_up(raw_bytes as u64, 256).max(256) as usize;
            exp_stage.resize(upload_bytes, 0);
            if upload_bytes > raw_bytes {
                exp_stage[raw_bytes..upload_bytes].fill(0);
            }

            let decode_lut_off = lut_words.len() as u32;
            lut_words.resize(lut_words.len() + num_experts, u32::MAX);
            let prefill_pairs_off = lut_words.len() as u32;
            lut_words.reserve(chunk.len() * 2);

            for (local_i, &eid) in chunk.iter().enumerate() {
                let blob = weights.expert_bytes(l, eid)?;
                if blob.len() != rec_bytes {
                    return Err(format!(
                        "blk.{l} expert {eid} ({}) len {} != expected {rec_bytes}",
                        dt.name(),
                        blob.len()
                    ));
                }
                let byte_off = local_i * stride_bytes;
                exp_stage[byte_off..byte_off + rec_bytes].copy_from_slice(blob);
                let word_off = (byte_off / 4) as u32;
                lut_words[decode_lut_off as usize + eid] = word_off;
                lut_words.push(eid as u32);
                lut_words.push(word_off);
            }

            let buf = vk.upload_device_buffer(&exp_stage[..upload_bytes])?;
            let moe_slab_idx = moe_slabs.len();
            moe_slabs.push(buf);
            buckets.push(VkAegonResidentBucket {
                moe_slab_idx,
                dtype: dt,
                count: chunk.len() as u32,
                decode_lut_off,
                prefill_pairs_off,
            });
            start = end;
        }
    }

    Ok((VkAegonResidentLayer { had_log2, buckets }, had_log2))
}

pub(crate) fn validate_aegon_layer_had(
    l: usize,
    had_log2: u32,
    hs: usize,
    exp_inter: usize,
) -> Result<(), String> {
    if had_log2 == 0 {
        return Ok(());
    }
    if had_log2 != 6 && had_log2 != 7 {
        return Err(format!(
            "blk.{l} unsupported .aegon expert had_log2={had_log2} (expected 0, 6, or 7)"
        ));
    }
    let blk = 1usize << had_log2;
    if !hs.is_multiple_of(blk) || !exp_inter.is_multiple_of(blk) {
        return Err(format!(
            "blk.{l} .aegon expert had_log2={had_log2} incompatible with hs={hs} exp_inter={exp_inter}"
        ));
    }
    Ok(())
}

pub(crate) fn validate_aegon_dtype_dims(
    l: usize,
    dt: ExpertDType,
    hs: usize,
    exp_inter: usize,
) -> Result<(), String> {
    if dt == ExpertDType::Q2G64 && (!hs.is_multiple_of(64) || !exp_inter.is_multiple_of(64)) {
        return Err(format!(
            "blk.{l} Q2_G64 experts require hs/exp_inter multiples of 64 (got hs={hs} exp_inter={exp_inter})"
        ));
    }
    if dt == ExpertDType::Q4G32 && !dt.gate_bytes(hs, exp_inter).is_multiple_of(16) {
        return Err(format!(
            "blk.{l} Q4_G32 expert gate_bytes ({}) must be 16-byte aligned",
            dt.gate_bytes(hs, exp_inter)
        ));
    }
    Ok(())
}

pub(crate) struct VkFitqResidentEntry {
    pub moe_slab_idx: usize,
    pub byte_off: usize,
    pub header: FitqExpertHeader,
}

pub(crate) struct VkFitqResidentLayer {
    pub shared_gu_in: bool,
    pub experts: Vec<VkFitqResidentEntry>,
}

pub(crate) fn upload_fitq_resident_layer(
    vk: &VkContext,
    weights: &WeightSource,
    l: usize,
    hs: usize,
    exp_inter: usize,
    num_experts: usize,
    max_slab_bytes: usize,
    moe_slabs: &mut Vec<VkBuf>,
    exp_stage: &mut Vec<u8>,
) -> Result<VkFitqResidentLayer, String> {
    let exp_cnt = weights.fitq_expert_count(l)?;
    if exp_cnt != num_experts {
        return Err(format!(
            "blk.{l} FITQ expert count {exp_cnt} != num_experts {num_experts}"
        ));
    }
    let mut experts = Vec::with_capacity(exp_cnt);
    let mut cur_slab_bytes = 0usize;
    let mut pending: Vec<(usize, FitqExpertHeader, usize, usize)> = Vec::new();
    let flush = |pending: &mut Vec<(usize, FitqExpertHeader, usize, usize)>,
                 cur_slab_bytes: &mut usize,
                 moe_slabs: &mut Vec<VkBuf>,
                 experts: &mut Vec<VkFitqResidentEntry>,
                 exp_stage: &mut Vec<u8>|
     -> Result<(), String> {
        if pending.is_empty() {
            return Ok(());
        }
        let upload_bytes = align_up(*cur_slab_bytes as u64, 256).max(256) as usize;
        exp_stage.resize(upload_bytes, 0);
        if upload_bytes > *cur_slab_bytes {
            exp_stage[*cur_slab_bytes..upload_bytes].fill(0);
        }
        for &(eid, _, byte_off, len) in pending.iter() {
            let blob = weights.fitq_expert_bytes(l, eid)?;
            if blob.len() != len {
                return Err(format!(
                    "blk.{l} FITQ expert {eid} len {} != expected {len}",
                    blob.len()
                ));
            }
            exp_stage[byte_off..byte_off + len].copy_from_slice(blob);
        }
        let buf = vk.upload_device_buffer(&exp_stage[..upload_bytes])?;
        let moe_slab_idx = moe_slabs.len();
        moe_slabs.push(buf);
        for (eid, header, byte_off, _) in pending.drain(..) {
            debug_assert_eq!(experts.len(), eid);
            experts.push(VkFitqResidentEntry {
                moe_slab_idx,
                byte_off,
                header,
            });
        }
        *cur_slab_bytes = 0;
        Ok(())
    };

    for eid in 0..exp_cnt {
        let hdr = weights.fitq_expert_header(l, eid)?;
        validate_fitq_expert_header(l, eid, &hdr, hs, exp_inter)?;
        let loc = weights.fitq_expert_location(l, eid)?;
        let stride = align_up(loc.payload_len as u64, DATA_ALIGN) as usize;
        if stride > max_slab_bytes {
            return Err(format!(
                "blk.{l} single FITQ expert {eid} ({stride} B) exceeds max slab ({max_slab_bytes} B)"
            ));
        }
        if !pending.is_empty() && cur_slab_bytes + stride > max_slab_bytes {
            flush(
                &mut pending,
                &mut cur_slab_bytes,
                moe_slabs,
                &mut experts,
                exp_stage,
            )?;
        }
        let byte_off = cur_slab_bytes;
        cur_slab_bytes += stride;
        pending.push((eid, hdr, byte_off, loc.payload_len));
    }
    flush(
        &mut pending,
        &mut cur_slab_bytes,
        moe_slabs,
        &mut experts,
        exp_stage,
    )?;

    Ok(VkFitqResidentLayer {
        shared_gu_in: weights.fitq_layer_shared_gu_in(l),
        experts,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_fitq_decode_entries(
    vk: &VkContext,
    slabs: &[VkBuf],
    act_buf: &VkBuf,
    entries: &[(u32, usize, usize, FitqExpertHeader)],
    shared_gu_in: bool,
    hs_u: u32,
    exp_inter_u: u32,
    top_k_u: u32,
    b_u: u32,
    off_norm: u32,
    off_rot: u32,
    off_fitq_in_rot: u32,
    off_fitq_gu: u32,
    off_moe_mid: u32,
    off_moe_out: u32,
    fitq_chunk_cap: usize,
) -> Result<(), String> {
    if entries.is_empty() {
        return Ok(());
    }
    let chunk_cap = fitq_chunk_cap.max(1);
    let can_share_rot = shared_gu_in
        && entries[0].3.gu_rot_in > 1
        && entries.iter().all(|e| e.3.gu_rot_in == entries[0].3.gu_rot_in);
    if can_share_rot {
        let (_, slab_idx0, byte_off0, hdr0) = entries[0];
        let base_w0 = (byte_off0 / 4) as u32;
        let nb = (b_u * (hs_u / hdr0.gu_rot_in)).min(65535);
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[act_buf, act_buf, &slabs[slab_idx0], act_buf],
            &FitqFwhtPush {
                total_blocks: b_u * (hs_u / hdr0.gu_rot_in),
                block_size: hdr0.gu_rot_in,
                vec_len: hs_u,
                x_f32_off: off_norm,
                y_f32_off: off_rot,
                signs_word_off: base_w0 + hdr0.gu_in_signs_off_w,
                idx_off: 0xFFFF_FFFF,
                mode: 1,
                batch: b_u,
            },
            nb,
            1,
            1,
        )?;
        vk.barrier();
    }

    for chunk in entries.chunks(chunk_cap) {
        if !can_share_rot {
            let mut any_in_rot = false;
            for (ci, &(slot_idx, slab_idx, byte_off, hdr)) in chunk.iter().enumerate() {
                if hdr.gu_rot_in > 1 {
                    any_in_rot = true;
                    let tok = slot_idx / top_k_u;
                    let base_w = (byte_off / 4) as u32;
                    let nb = hs_u / hdr.gu_rot_in;
                    vk.dispatch(
                        &vk.p_fitq_fwht,
                        &[act_buf, act_buf, &slabs[slab_idx], act_buf],
                        &FitqFwhtPush {
                            total_blocks: nb,
                            block_size: hdr.gu_rot_in,
                            vec_len: hs_u,
                            x_f32_off: off_norm + tok * hs_u,
                            y_f32_off: off_fitq_in_rot + (ci as u32) * hs_u,
                            signs_word_off: base_w + hdr.gu_in_signs_off_w,
                            idx_off: 0xFFFF_FFFF,
                            mode: 1,
                            batch: 1,
                        },
                        nb.min(65535),
                        1,
                        1,
                    )?;
                }
            }
            if any_in_rot {
                vk.barrier();
            }
        }

        let gu_rows = 2 * exp_inter_u;
        let gu_gx = gu_rows.div_ceil(16);
        for (ci, &(slot_idx, slab_idx, byte_off, hdr)) in chunk.iter().enumerate() {
            let tok = slot_idx / top_k_u;
            let base_w = (byte_off / 4) as u32;
            let x_gu_off = if hdr.gu_rot_in == 1 {
                off_norm + tok * hs_u
            } else if can_share_rot {
                off_rot + tok * hs_u
            } else {
                off_fitq_in_rot + (ci as u32) * hs_u
            };
            vk.dispatch(
                &vk.p_fitq_gemm,
                &[&slabs[slab_idx], act_buf, act_buf],
                &FitqGemmPush {
                    rows: gu_rows,
                    cols: hs_u,
                    streams_word_off: base_w + hdr.gu_streams_off_w,
                    srow_word_off: base_w + hdr.gu_srow_off_w,
                    code_id: hdr.gu_code_id,
                    unit_bits: hdr.gu_unit_bits,
                    x_f32_off: x_gu_off,
                    y_f32_off: off_fitq_gu + (ci as u32) * gu_rows,
                    batch: 1,
                    y_row_stride: gu_rows,
                    x_row_stride: hs_u,
                },
                gu_gx,
                1,
                1,
            )?;
        }
        vk.barrier();

        let mut any_gu_out_rot = false;
        for (ci, &(_, slab_idx, byte_off, hdr)) in chunk.iter().enumerate() {
            if hdr.gu_rot_out > 1 {
                any_gu_out_rot = true;
                let base_w = (byte_off / 4) as u32;
                let gu_off = off_fitq_gu + (ci as u32) * gu_rows;
                let nb = gu_rows / hdr.gu_rot_out;
                vk.dispatch(
                    &vk.p_fitq_fwht,
                    &[act_buf, act_buf, &slabs[slab_idx], act_buf],
                    &FitqFwhtPush {
                        total_blocks: nb,
                        block_size: hdr.gu_rot_out,
                        vec_len: gu_rows,
                        x_f32_off: gu_off,
                        y_f32_off: gu_off,
                        signs_word_off: base_w + hdr.gu_out_signs_off_w,
                        idx_off: 0xFFFF_FFFF,
                        mode: 2,
                        batch: 1,
                    },
                    nb.min(65535),
                    1,
                    1,
                )?;
            }
        }
        if any_gu_out_rot {
            vk.barrier();
        }

        let act_gx = exp_inter_u.div_ceil(64);
        for (ci, &(slot_idx, _, _, _)) in chunk.iter().enumerate() {
            let gu_off = off_fitq_gu + (ci as u32) * gu_rows;
            vk.dispatch(
                &vk.p_act_mul,
                &[act_buf, act_buf, act_buf],
                &ActMulPush {
                    count: exp_inter_u,
                    a_off: gu_off,
                    b_off: gu_off + exp_inter_u,
                    d_off: off_moe_mid + slot_idx * exp_inter_u,
                    mode: 0,
                    alpha: 1.0,
                    b_stride: 0,
                },
                act_gx,
                1,
                1,
            )?;
        }
        vk.barrier();

        let mut any_dn_in_rot = false;
        for &(slot_idx, slab_idx, byte_off, hdr) in chunk {
            if hdr.dn_rot_in > 1 {
                any_dn_in_rot = true;
                let base_w = (byte_off / 4) as u32;
                let act_off = off_moe_mid + slot_idx * exp_inter_u;
                let nb = exp_inter_u / hdr.dn_rot_in;
                vk.dispatch(
                    &vk.p_fitq_fwht,
                    &[act_buf, act_buf, &slabs[slab_idx], act_buf],
                    &FitqFwhtPush {
                        total_blocks: nb,
                        block_size: hdr.dn_rot_in,
                        vec_len: exp_inter_u,
                        x_f32_off: act_off,
                        y_f32_off: act_off,
                        signs_word_off: base_w + hdr.dn_in_signs_off_w,
                        idx_off: 0xFFFF_FFFF,
                        mode: 1,
                        batch: 1,
                    },
                    nb.min(65535),
                    1,
                    1,
                )?;
            }
        }
        if any_dn_in_rot {
            vk.barrier();
        }

        let dn_gx = hs_u.div_ceil(16);
        let mut any_dn_out_rot = false;
        for &(slot_idx, slab_idx, byte_off, hdr) in chunk {
            let base_w = (byte_off / 4) as u32;
            vk.dispatch(
                &vk.p_fitq_gemm,
                &[&slabs[slab_idx], act_buf, act_buf],
                &FitqGemmPush {
                    rows: hs_u,
                    cols: exp_inter_u,
                    streams_word_off: base_w + hdr.dn_streams_off_w,
                    srow_word_off: base_w + hdr.dn_srow_off_w,
                    code_id: hdr.dn_code_id,
                    unit_bits: hdr.dn_unit_bits,
                    x_f32_off: off_moe_mid + slot_idx * exp_inter_u,
                    y_f32_off: off_moe_out + slot_idx * hs_u,
                    batch: 1,
                    y_row_stride: hs_u,
                    x_row_stride: exp_inter_u,
                },
                dn_gx,
                1,
                1,
            )?;
            if hdr.dn_rot_out > 1 {
                any_dn_out_rot = true;
            }
        }
        if any_dn_out_rot {
            vk.barrier();
            for &(slot_idx, slab_idx, byte_off, hdr) in chunk {
                if hdr.dn_rot_out > 1 {
                    let base_w = (byte_off / 4) as u32;
                    let down_off = off_moe_out + slot_idx * hs_u;
                    let nb = hs_u / hdr.dn_rot_out;
                    vk.dispatch(
                        &vk.p_fitq_fwht,
                        &[act_buf, act_buf, &slabs[slab_idx], act_buf],
                        &FitqFwhtPush {
                            total_blocks: nb,
                            block_size: hdr.dn_rot_out,
                            vec_len: hs_u,
                            x_f32_off: down_off,
                            y_f32_off: down_off,
                            signs_word_off: base_w + hdr.dn_out_signs_off_w,
                            idx_off: 0xFFFF_FFFF,
                            mode: 2,
                            batch: 1,
                        },
                        nb.min(65535),
                        1,
                        1,
                    )?;
                }
            }
        }
        vk.barrier();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_fitq_prefill_groups(
    vk: &VkContext,
    slabs: &[VkBuf],
    act_buf: &VkBuf,
    groups: &[(usize, usize, FitqExpertHeader, Vec<u32>)],
    hs_u: u32,
    exp_inter_u: u32,
    top_k_u: u32,
    off_norm: u32,
    off_fitq_in_rot: u32,
    off_fitq_gu: u32,
    off_moe_mid: u32,
    off_moe_out: u32,
    fitq_chunk_cap: usize,
) -> Result<(), String> {
    if groups.is_empty() {
        return Ok(());
    }
    let chunk_cap = fitq_chunk_cap.max(1);
    let gu_rows = 2 * exp_inter_u;
    let gu_gx = gu_rows.div_ceil(16);
    let act_gx = exp_inter_u.div_ceil(64);
    let dn_gx = hs_u.div_ceil(16);
    let hs_bytes = hs_u as usize * 4;

    for &(slab_idx, byte_off, hdr, ref slots) in groups {
        let eslab = &slabs[slab_idx];
        let base_w = (byte_off / 4) as u32;
        for chunk in slots.chunks(chunk_cap) {
            let cm = chunk.len() as u32;
            vk.barrier_transfer();
            for (r, &slot_idx) in chunk.iter().enumerate() {
                let tok = slot_idx / top_k_u;
                vk.cmd_copy(
                    act_buf,
                    (off_norm + tok * hs_u) as usize * 4,
                    act_buf,
                    (off_fitq_in_rot + (r as u32) * hs_u) as usize * 4,
                    hs_bytes,
                );
            }
            vk.barrier_transfer();

            if hdr.gu_rot_in > 1 {
                let nb = cm * (hs_u / hdr.gu_rot_in);
                vk.dispatch(
                    &vk.p_fitq_fwht,
                    &[act_buf, act_buf, eslab, act_buf],
                    &FitqFwhtPush {
                        total_blocks: nb,
                        block_size: hdr.gu_rot_in,
                        vec_len: hs_u,
                        x_f32_off: off_fitq_in_rot,
                        y_f32_off: off_fitq_in_rot,
                        signs_word_off: base_w + hdr.gu_in_signs_off_w,
                        idx_off: 0xFFFF_FFFF,
                        mode: 1,
                        batch: cm,
                    },
                    nb.min(65535),
                    1,
                    1,
                )?;
                vk.barrier();
            }

            vk.dispatch(
                &vk.p_fitq_gemm,
                &[eslab, act_buf, act_buf],
                &FitqGemmPush {
                    rows: gu_rows,
                    cols: hs_u,
                    streams_word_off: base_w + hdr.gu_streams_off_w,
                    srow_word_off: base_w + hdr.gu_srow_off_w,
                    code_id: hdr.gu_code_id,
                    unit_bits: hdr.gu_unit_bits,
                    x_f32_off: off_fitq_in_rot,
                    y_f32_off: off_fitq_gu,
                    batch: cm,
                    y_row_stride: gu_rows,
                    x_row_stride: hs_u,
                },
                gu_gx,
                cm,
                1,
            )?;
            vk.barrier();

            if hdr.gu_rot_out > 1 {
                let nb = cm * (gu_rows / hdr.gu_rot_out);
                vk.dispatch(
                    &vk.p_fitq_fwht,
                    &[act_buf, act_buf, eslab, act_buf],
                    &FitqFwhtPush {
                        total_blocks: nb,
                        block_size: hdr.gu_rot_out,
                        vec_len: gu_rows,
                        x_f32_off: off_fitq_gu,
                        y_f32_off: off_fitq_gu,
                        signs_word_off: base_w + hdr.gu_out_signs_off_w,
                        idx_off: 0xFFFF_FFFF,
                        mode: 2,
                        batch: cm,
                    },
                    nb.min(65535),
                    1,
                    1,
                )?;
                vk.barrier();
            }

            for r in 0..cm {
                let gu_off = off_fitq_gu + r * gu_rows;
                vk.dispatch(
                    &vk.p_act_mul,
                    &[act_buf, act_buf, act_buf],
                    &ActMulPush {
                        count: exp_inter_u,
                        a_off: gu_off,
                        b_off: gu_off + exp_inter_u,
                        d_off: off_moe_mid + r * exp_inter_u,
                        mode: 0,
                        alpha: 1.0,
                        b_stride: 0,
                    },
                    act_gx,
                    1,
                    1,
                )?;
            }
            vk.barrier();

            if hdr.dn_rot_in > 1 {
                let nb = cm * (exp_inter_u / hdr.dn_rot_in);
                vk.dispatch(
                    &vk.p_fitq_fwht,
                    &[act_buf, act_buf, eslab, act_buf],
                    &FitqFwhtPush {
                        total_blocks: nb,
                        block_size: hdr.dn_rot_in,
                        vec_len: exp_inter_u,
                        x_f32_off: off_moe_mid,
                        y_f32_off: off_moe_mid,
                        signs_word_off: base_w + hdr.dn_in_signs_off_w,
                        idx_off: 0xFFFF_FFFF,
                        mode: 1,
                        batch: cm,
                    },
                    nb.min(65535),
                    1,
                    1,
                )?;
                vk.barrier();
            }

            vk.dispatch(
                &vk.p_fitq_gemm,
                &[eslab, act_buf, act_buf],
                &FitqGemmPush {
                    rows: hs_u,
                    cols: exp_inter_u,
                    streams_word_off: base_w + hdr.dn_streams_off_w,
                    srow_word_off: base_w + hdr.dn_srow_off_w,
                    code_id: hdr.dn_code_id,
                    unit_bits: hdr.dn_unit_bits,
                    x_f32_off: off_moe_mid,
                    y_f32_off: off_fitq_in_rot,
                    batch: cm,
                    y_row_stride: hs_u,
                    x_row_stride: exp_inter_u,
                },
                dn_gx,
                cm,
                1,
            )?;

            if hdr.dn_rot_out > 1 {
                vk.barrier();
                let nb = cm * (hs_u / hdr.dn_rot_out);
                vk.dispatch(
                    &vk.p_fitq_fwht,
                    &[act_buf, act_buf, eslab, act_buf],
                    &FitqFwhtPush {
                        total_blocks: nb,
                        block_size: hdr.dn_rot_out,
                        vec_len: hs_u,
                        x_f32_off: off_fitq_in_rot,
                        y_f32_off: off_fitq_in_rot,
                        signs_word_off: base_w + hdr.dn_out_signs_off_w,
                        idx_off: 0xFFFF_FFFF,
                        mode: 2,
                        batch: cm,
                    },
                    nb.min(65535),
                    1,
                    1,
                )?;
            }

            vk.barrier_transfer();
            for (r, &slot_idx) in chunk.iter().enumerate() {
                vk.cmd_copy(
                    act_buf,
                    (off_fitq_in_rot + (r as u32) * hs_u) as usize * 4,
                    act_buf,
                    (off_moe_out + slot_idx * hs_u) as usize * 4,
                    hs_bytes,
                );
            }
        }
    }
    vk.barrier_transfer();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_fitq_weighted_reduce(
    vk: &VkContext,
    act_buf: &VkBuf,
    moe_meta: &VkBuf,
    hs_u: u32,
    top_k_u: u32,
    b_u: u32,
    moe_w_f32: u32,
    off_fitq_w: u32,
    off_moe_out: u32,
    has_shared: bool,
    off_o: u32,
) -> Result<(), String> {
    vk.barrier_transfer();
    vk.cmd_copy(
        moe_meta,
        moe_w_f32 as usize * 4,
        act_buf,
        off_fitq_w as usize * 4,
        (b_u * top_k_u) as usize * 4,
    );
    if !has_shared {
        vk.cmd_fill_zero(act_buf, off_o as usize * 4, (b_u * hs_u) as usize * 4);
    }
    vk.barrier_transfer();
    let alpha = if has_shared { 1.0 } else { 0.0 };
    let gx = hs_u.div_ceil(64);
    for tok in 0..b_u {
        vk.dispatch(
            &vk.p_hc_ops,
            &[act_buf],
            &HcOpsPush {
                mode: 4,
                hs: hs_u,
                hc: 0,
                lr: top_k_u,
                a_off: off_o + tok * hs_u,
                b_off: off_moe_out + tok * top_k_u * hs_u,
                c_off: off_fitq_w + tok * top_k_u,
                d_off: 0,
                alpha,
            },
            gx,
            1,
            1,
        )?;
    }
    vk.barrier();
    Ok(())
}

pub(crate) fn dispatch_aegon_resident_decode(
    vk: &VkContext,
    pipes: &MoeSlotPipelines,
    layouts: &[ExpertFormatLayout; 4],
    moe_slabs: &[VkBuf],
    moe_lut_buf: &VkBuf,
    act_buf: &VkBuf,
    moe_meta: &VkBuf,
    res_layer: &VkAegonResidentLayer,
    hs_u: u32,
    exp_inter_u: u32,
    top_k_u: u32,
    b_u: u32,
    off_norm: u32,
    off_rot: u32,
    off_moe_mid: u32,
    off_moe_mid_rot: u32,
    off_moe_out: u32,
    moe_ids_u32: u32,
    moe_w_f32: u32,
    has_shared: bool,
    off_o: u32,
    prof: bool,
) -> Result<(), String> {
    let routed_in = if res_layer.had_log2 > 0 {
        vk.cmd_fwht(act_buf, act_buf, off_norm, off_rot, b_u * hs_u, res_layer.had_log2)?;
        vk.barrier();
        off_rot
    } else {
        off_norm
    };
    let glu_gx = exp_inter_u.div_ceil(4);
    for bkt in &res_layer.buckets {
        let fi = bkt.dtype.fmt_id() as usize;
        let lay = &layouts[fi];
        vk.dispatch(
            &pipes.glu[fi][0],
            &[&moe_slabs[bkt.moe_slab_idx], act_buf, act_buf, moe_meta, moe_lut_buf],
            &MoeSlotGluPush {
                rows: exp_inter_u,
                cols: hs_u,
                g_qs_rel: 0,
                g_hi1_rel: lay.gate_hi1_words,
                g_sc_rel: lay.gate_sc_words,
                u_qs_rel: lay.gate_words,
                u_hi1_rel: lay.gate_words + lay.gate_hi1_words,
                u_sc_rel: lay.gate_words + lay.gate_sc_words,
                x_vec4_off: routed_in / 4,
                y_f32_off: off_moe_mid,
                route_ids_off: moe_ids_u32,
                counts_off: 0,
                slots_off: 0,
                lut_off: bkt.decode_lut_off,
                batch: b_u,
                top_k: top_k_u,
            },
            glu_gx,
            top_k_u,
            b_u,
        )?;
    }
    vk.barrier();
    if prof {
        vk.prof_mark("moe_glu");
    }

    let routed_mid = if res_layer.had_log2 > 0 {
        vk.cmd_fwht(
            act_buf,
            act_buf,
            off_moe_mid,
            off_moe_mid_rot,
            b_u * top_k_u * exp_inter_u,
            res_layer.had_log2,
        )?;
        vk.barrier();
        off_moe_mid_rot
    } else {
        off_moe_mid
    };
    let down_gx = hs_u.div_ceil(4);
    for bkt in &res_layer.buckets {
        let fi = bkt.dtype.fmt_id() as usize;
        let lay = &layouts[fi];
        let d_base = lay.gate_words + lay.up_words;
        vk.dispatch(
            &pipes.down[fi][0],
            &[
                &moe_slabs[bkt.moe_slab_idx],
                act_buf,
                act_buf,
                moe_meta,
                moe_meta,
                moe_lut_buf,
            ],
            &MoeSlotDownPush {
                rows: hs_u,
                cols: exp_inter_u,
                d_qs_rel: d_base,
                d_hi1_rel: d_base + lay.down_hi1_words,
                d_sc_rel: d_base + lay.down_sc_words,
                x_vec4_off: routed_mid / 4,
                y_f32_off: off_moe_out,
                route_ids_off: moe_ids_u32,
                route_w_off: moe_w_f32,
                counts_off: 0,
                slots_off: 0,
                lut_off: bkt.decode_lut_off,
                batch: b_u,
                top_k: top_k_u,
            },
            down_gx,
            top_k_u,
            b_u,
        )?;
    }
    vk.barrier();
    if prof {
        vk.prof_mark("moe_down");
    }

    vk.dispatch(
        &vk.p_moe_reduce,
        &[act_buf, act_buf],
        &MoeReducePush {
            hs: hs_u,
            top_k: top_k_u,
            moe_out_off: off_moe_out,
            shared_off: if has_shared { off_o } else { u32::MAX },
            dst_off: off_o,
            batch: b_u,
        },
        hs_u.div_ceil(64),
        b_u,
        1,
    )?;
    vk.barrier();
    if prof {
        vk.prof_mark("moe_red");
    }
    Ok(())
}

pub(crate) fn dispatch_aegon_resident_prefill(
    vk: &VkContext,
    pipes: &MoeSlotPipelines,
    layouts: &[ExpertFormatLayout; 4],
    moe_slabs: &[VkBuf],
    moe_lut_buf: &VkBuf,
    batch_act: &VkBuf,
    moe_meta: &VkBuf,
    res_layer: &VkAegonResidentLayer,
    hs_u: u32,
    exp_inter_u: u32,
    top_k_u: u32,
    b_u: u32,
    b_norm: u32,
    b_rot: u32,
    b_moe_mid: u32,
    b_moe_mid_rot: u32,
    b_moe_out: u32,
    bm_ids_u32: u32,
    bm_w_f32: u32,
    bm_counts_u32: u32,
    bm_slots_u32: u32,
    has_shared: bool,
    b_o: u32,
) -> Result<(), String> {
    let routed_in = if res_layer.had_log2 > 0 {
        vk.cmd_fwht(batch_act, batch_act, b_norm, b_rot, b_u * hs_u, res_layer.had_log2)?;
        vk.barrier();
        b_rot
    } else {
        b_norm
    };
    let glu_gx = exp_inter_u.div_ceil(4);
    let gz = b_u.div_ceil(8);
    for bkt in &res_layer.buckets {
        let fi = bkt.dtype.fmt_id() as usize;
        let lay = &layouts[fi];
        vk.dispatch(
            &pipes.glu[fi][1],
            &[&moe_slabs[bkt.moe_slab_idx], batch_act, batch_act, moe_meta, moe_lut_buf],
            &MoeSlotGluPush {
                rows: exp_inter_u,
                cols: hs_u,
                g_qs_rel: 0,
                g_hi1_rel: lay.gate_hi1_words,
                g_sc_rel: lay.gate_sc_words,
                u_qs_rel: lay.gate_words,
                u_hi1_rel: lay.gate_words + lay.gate_hi1_words,
                u_sc_rel: lay.gate_words + lay.gate_sc_words,
                x_vec4_off: routed_in / 4,
                y_f32_off: b_moe_mid,
                route_ids_off: bm_ids_u32,
                counts_off: bm_counts_u32,
                slots_off: bm_slots_u32,
                lut_off: bkt.prefill_pairs_off,
                batch: b_u,
                top_k: top_k_u,
            },
            glu_gx,
            bkt.count,
            gz,
        )?;
    }
    vk.barrier();

    let routed_mid = if res_layer.had_log2 > 0 {
        vk.cmd_fwht(
            batch_act,
            batch_act,
            b_moe_mid,
            b_moe_mid_rot,
            b_u * top_k_u * exp_inter_u,
            res_layer.had_log2,
        )?;
        vk.barrier();
        b_moe_mid_rot
    } else {
        b_moe_mid
    };
    let down_gx = hs_u.div_ceil(4);
    for bkt in &res_layer.buckets {
        let fi = bkt.dtype.fmt_id() as usize;
        let lay = &layouts[fi];
        let d_base = lay.gate_words + lay.up_words;
        vk.dispatch(
            &pipes.down[fi][1],
            &[
                &moe_slabs[bkt.moe_slab_idx],
                batch_act,
                batch_act,
                moe_meta,
                moe_meta,
                moe_lut_buf,
            ],
            &MoeSlotDownPush {
                rows: hs_u,
                cols: exp_inter_u,
                d_qs_rel: d_base,
                d_hi1_rel: d_base + lay.down_hi1_words,
                d_sc_rel: d_base + lay.down_sc_words,
                x_vec4_off: routed_mid / 4,
                y_f32_off: b_moe_out,
                route_ids_off: bm_ids_u32,
                route_w_off: bm_w_f32,
                counts_off: bm_counts_u32,
                slots_off: bm_slots_u32,
                lut_off: bkt.prefill_pairs_off,
                batch: b_u,
                top_k: top_k_u,
            },
            down_gx,
            bkt.count,
            gz,
        )?;
    }
    vk.barrier();

    vk.dispatch(
        &vk.p_moe_reduce,
        &[batch_act, batch_act],
        &MoeReducePush {
            hs: hs_u,
            top_k: top_k_u,
            moe_out_off: b_moe_out,
            shared_off: if has_shared { b_o } else { u32::MAX },
            dst_off: b_o,
            batch: b_u,
        },
        hs_u.div_ceil(64),
        b_u,
        1,
    )?;
    vk.barrier();
    Ok(())
}

pub(crate) struct Qwen35BoundedModelData {
    pub expert_names: Vec<ExpertNames>,
    pub routers_f32: Vec<Vec<f32>>,
    pub biases_f32: Vec<Vec<f32>>,
    pub post_attn_norms_f32: Vec<Vec<f32>>,
    pub max_expert_bytes: usize,
    pub min_cache_slots: usize,
    pub mem_at_load: Option<(u64, u64)>,
}

pub(crate) struct Qwen35BoundedSessionState {
    pub expert_cache: VkExpertCache,
    pub pool: CpuPool,
    pub grouped_plan: GroupedPlan,
    pub lookahead: bool,
    pub overlap_decode: bool,
    pub profile: bool,
    pub decode_io: VkBuf,
    pub decode_dev_entries: VkBuf,
    pub io_ids_u32: u32,
    pub io_pred_h_f32: u32,
    pub io_entries_u32: u32,
    pub route_ids_host: Vec<u32>,
    pub pred_hidden: Vec<f32>,
    pub pred_norm_scratch: Vec<f32>,
    pub pred_eids: Vec<u32>,
    pub pred_probs: Vec<f32>,
    pub exp_locs: Vec<(usize, usize)>,
    pub stg_copies: Vec<StagingCopy>,
    pub pf_stg_copies: Vec<StagingCopy>,
    pub pending_slots: Vec<PendingSlotInfo>,
    pub miss_jobs: Vec<MissJob>,
    pub entries_host: Vec<u32>,
    pub prof_tokens: u64,
    pub prof_layers: u64,
    pub prof_rec_ns: u64,
    pub prof_wait_ns: u64,
    pub prof_read_ids_ns: u64,
    pub prof_plan_ns: u64,
    pub prof_miss_io_ns: u64,
    pub prof_lookahead_ns: u64,
}

impl Qwen35BoundedSessionState {
    pub(crate) fn new(
        vk: Arc<VkContext>,
        weights: &WeightSource,
        cfg: &Qwen35Config,
        bdata: &Qwen35BoundedModelData,
        trunk_pinned_bytes: u64,
        kv_pinned_bytes: u64,
        vmax: usize,
    ) -> Result<Self, String> {
        let moe = cfg.moe.as_ref().ok_or("bounded session requires moe config")?;
        let hs = cfg.hidden_size;
        let top_k = moe.top_k;
        let lookahead = lookahead_env_enabled();
        let eff_mem = effective_mem_at_load(
            bdata.mem_at_load,
            read_system_memory_effective(),
            trunk_pinned_bytes,
        );
        let effective_uma = vk.is_uma
            || aegon_core::mem_guard::vk_shares_system_ram_override() == Some(true);
        let layout = VkExpertCache::compute_layout_and_plan_custom(
            vk.is_uma,
            effective_uma,
            bdata.max_expert_bytes,
            lookahead,
            trunk_pinned_bytes,
            kv_pinned_bytes,
            0,
            bdata.min_cache_slots,
            eff_mem,
        )?;
        let expert_cache = VkExpertCache::new_with_plan(
            Arc::clone(&vk),
            weights,
            &bdata.expert_names,
            hs,
            moe.expert_intermediate,
            cfg.num_hidden_layers,
            moe.num_experts,
            top_k,
            lookahead,
            layout,
        )?;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let io_ids_u32 = 0u32;
        let io_pred_h_f32 = align16((vmax * top_k) as u32);
        let io_entries_u32 = align16(io_pred_h_f32 + hs as u32);
        let entries_cap = vmax * top_k * 2;
        let io_total_words = align16(io_entries_u32 + entries_cap as u32).max(64);
        let decode_io = vk.alloc_buffer(io_total_words as usize * 4, true)?;
        let dev_entries_bytes = if vk.is_uma {
            256
        } else {
            (entries_cap * 4).max(256)
        };
        let decode_dev_entries = match vk.alloc_buffer(dev_entries_bytes, false) {
            Ok(b) => b,
            Err(e) => {
                vk.free_buffer(decode_io);
                return Err(e);
            }
        };

        let overlap_decode = std::env::var("AEGON_VK_MOE_OVERLAP")
            .map(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let profile = vk.is_profiling()
            || std::env::var("AEGON_PROFILE")
                .map(|v| v.trim() == "1")
                .unwrap_or(false);
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8);

        Ok(Self {
            expert_cache,
            pool: CpuPool::new(n_threads),
            grouped_plan: GroupedPlan::with_capacity(moe.num_experts, 64 * top_k),
            lookahead,
            overlap_decode,
            profile,
            decode_io,
            decode_dev_entries,
            io_ids_u32,
            io_pred_h_f32,
            io_entries_u32,
            route_ids_host: vec![0u32; vmax * top_k],
            pred_hidden: vec![0.0f32; hs],
            pred_norm_scratch: vec![0.0f32; hs],
            pred_eids: vec![0u32; top_k.max(1)],
            pred_probs: vec![0.0f32; top_k.max(1)],
            exp_locs: vec![(0usize, 0usize); top_k.max(1)],
            stg_copies: Vec::with_capacity(top_k),
            pf_stg_copies: Vec::with_capacity(top_k),
            pending_slots: Vec::with_capacity(top_k),
            miss_jobs: Vec::with_capacity(top_k),
            entries_host: Vec::with_capacity(entries_cap),
            prof_tokens: 0,
            prof_layers: 0,
            prof_rec_ns: 0,
            prof_wait_ns: 0,
            prof_read_ids_ns: 0,
            prof_plan_ns: 0,
            prof_miss_io_ns: 0,
            prof_lookahead_ns: 0,
        })
    }

    pub(crate) fn destroy_buffers(&mut self, vk: &VkContext) {
        self.expert_cache.stop_prewarmer();
        self.expert_cache.cancel_all_prefetches();
        if self.profile && self.prof_tokens > 0 {
            let st = self.expert_cache.stats();
            let toks = self.prof_tokens as f64;
            let layers = (self.prof_layers as f64).max(1.0);
            let rec_ms = self.prof_rec_ns as f64 / 1e6 / toks;
            let wait_ms = self.prof_wait_ns as f64 / 1e6 / toks;
            let read_ms = self.prof_read_ids_ns as f64 / 1e6 / toks;
            let plan_ms = self.prof_plan_ns as f64 / 1e6 / toks;
            let io_ms = self.prof_miss_io_ns as f64 / 1e6 / toks;
            let la_ms = self.prof_lookahead_ns as f64 / 1e6 / toks;
            eprint!(
                "[Qwen35-VK-MoE Profile] toks={} layers={} | per-tok(per-layer): rec={:.3}ms({:.3}) wait={:.3}ms({:.3}) read_ids={:.3}ms({:.4}) plan={:.3}ms({:.3}) miss_io={:.3}ms({:.3}) la={:.3}ms({:.3}) | T1 hit={:.1}% ({}/{}) slots={} ({} MiB)",
                self.prof_tokens,
                self.prof_layers,
                rec_ms,
                self.prof_rec_ns as f64 / 1e6 / layers,
                wait_ms,
                self.prof_wait_ns as f64 / 1e6 / layers,
                read_ms,
                self.prof_read_ids_ns as f64 / 1e6 / layers,
                plan_ms,
                self.prof_plan_ns as f64 / 1e6 / layers,
                io_ms,
                self.prof_miss_io_ns as f64 / 1e6 / layers,
                la_ms,
                self.prof_lookahead_ns as f64 / 1e6 / layers,
                st.hit_rate() * 100.0,
                st.hits,
                st.hits + st.misses,
                self.expert_cache.slot_locs.len(),
                self.expert_cache.slabs.iter().map(|s| s.size).sum::<usize>() / (1024 * 1024),
            );
            if let Some(cs) = self.expert_cache.cache.multi_class_stats()
                && let Some(cc) = self.expert_cache.cache.multi_class_capacities()
            {
                if cs.len() == 2 && cc.len() == 2 && self.expert_cache.two_pool_strides.is_some() {
                    let st_str = self
                        .expert_cache
                        .two_pool_strides
                        .map(|[s0, s1]| format!(" ({}K/{}K)", s0 / 1024, s1 / 1024))
                        .unwrap_or_default();
                    eprint!(
                        " | two-pool{st_str}: c0={:.1}%({}sl) c1={:.1}%({}sl)",
                        cs[0].hit_rate() * 100.0,
                        cc[0],
                        cs[1].hit_rate() * 100.0,
                        cc[1],
                    );
                } else {
                    eprint!(" | multi-pool({}):", cc.len());
                    for (c, (st_c, &cap_c)) in cs.iter().zip(cc.iter()).enumerate() {
                        let stride_k = self
                            .expert_cache
                            .multi_pool_strides
                            .as_ref()
                            .and_then(|v| v.get(c))
                            .map(|&s| format!("@{}K", s / 1024))
                            .unwrap_or_default();
                        eprint!(" c{c}={:.1}%({cap_c}sl{stride_k})", st_c.hit_rate() * 100.0);
                    }
                }
            }
            if let Some(t2) = self.expert_cache.ram_tier_stats() {
                eprint!(
                    " | T2 hit={:.1}% ({}/{}) res={}MiB",
                    t2.hit_rate() * 100.0,
                    t2.hits,
                    t2.hits + t2.misses,
                    t2.bytes_resident / (1024 * 1024),
                );
            }
            if let Some((label, dio)) = self.expert_cache.direct_io_stats() {
                let total_reads = dio.direct_reads + dio.bounce_reads + dio.buffered_reads;
                eprint!(
                    " | IO({label}): {} reads {:.1} MiB",
                    total_reads,
                    dio.bytes_read as f64 / (1024.0 * 1024.0),
                );
            }
            eprintln!();
        }
        let z = || VkBuf {
            buffer: 0,
            memory: 0,
            size: 0,
            mapped: ptr::null_mut(),
        };
        let b1 = std::mem::replace(&mut self.decode_io, z());
        let b2 = std::mem::replace(&mut self.decode_dev_entries, z());
        if b1.buffer != 0 {
            vk.free_buffer(b1);
        }
        if b2.buffer != 0 {
            vk.free_buffer(b2);
        }
    }

    pub(crate) fn submit_next_layer_lookahead(
        &mut self,
        weights: &WeightSource,
        bdata: &Qwen35BoundedModelData,
        cur_layer: usize,
        eps: f32,
        num_experts: usize,
        top_k: usize,
    ) {
        if !self.lookahead {
            return;
        }
        let target_layer = cur_layer + 1;
        if target_layer >= bdata.expert_names.len() || !bdata.expert_names[target_layer].has_experts
        {
            return;
        }
        let t0 = if self.profile { Some(Instant::now()) } else { None };
        let router = &bdata.routers_f32[target_layer];
        if router.is_empty() {
            return;
        }
        let norm_w = &bdata.post_attn_norms_f32[target_layer];
        let bias = &bdata.biases_f32[target_layer];
        let k = predict_sigmoid_bias_topk(
            &self.pred_hidden,
            if norm_w.is_empty() { None } else { Some(norm_w) },
            eps,
            router,
            if bias.is_empty() { None } else { Some(bias) },
            num_experts,
            &mut self.pred_eids[..top_k],
            &mut self.pred_probs[..top_k],
            &mut self.pred_norm_scratch,
        );
        if k > 0 {
            self.expert_cache.submit_lookahead_prefetches(
                weights,
                target_layer,
                &bdata.expert_names[target_layer],
                &self.pred_eids[..k],
                &self.pred_probs[..k],
            );
        }
        if let Some(t) = t0 {
            self.prof_lookahead_ns += t.elapsed().as_nanos() as u64;
        }
    }
}

#[inline]
fn dot_f32_8(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 8;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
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

fn predict_sigmoid_bias_topk(
    hidden: &[f32],
    norm_weight: Option<&[f32]>,
    eps: f32,
    router_weight: &[f32],
    bias: Option<&[f32]>,
    num_experts: usize,
    out_eids: &mut [u32],
    out_probs: &mut [f32],
    scratch: &mut Vec<f32>,
) -> usize {
    let hs = hidden.len();
    let k = out_eids.len().min(out_probs.len()).min(num_experts);
    if k == 0 || hs == 0 || router_weight.len() < num_experts * hs {
        return 0;
    }
    let x: &[f32] = if let Some(nw) = norm_weight {
        scratch.resize(hs, 0.0);
        let sq = dot_f32_8(hidden, hidden);
        let inv_rms = 1.0 / (sq / (hs as f32) + eps).sqrt();
        for i in 0..hs {
            scratch[i] = hidden[i] * inv_rms * nw[i];
        }
        scratch.as_slice()
    } else {
        hidden
    };

    let mut top = [(u32::MAX, f32::NEG_INFINITY, 0.0f32); 64];
    for e in 0..num_experts {
        let logit = dot_f32_8(x, &router_weight[e * hs..(e + 1) * hs]);
        let s = 1.0 / (1.0 + (-logit).exp());
        let c = if let Some(b) = bias { s + b[e] } else { s };
        let last = top[k - 1];
        if c > last.1 || (c == last.1 && (e as u32) < last.0) {
            let mut pos = k - 1;
            while pos > 0 {
                let prev = top[pos - 1];
                if c > prev.1 || (c == prev.1 && (e as u32) < prev.0) {
                    top[pos] = prev;
                    pos -= 1;
                } else {
                    break;
                }
            }
            top[pos] = (e as u32, c, s);
        }
    }
    let sum_s: f32 = top[..k].iter().map(|t| t.2).sum();
    let inv = if sum_s > 0.0 { 1.0 / sum_s } else { 0.0 };
    for i in 0..k {
        out_eids[i] = top[i].0;
        out_probs[i] = top[i].2 * inv;
    }
    k
}

pub(crate) fn pack_decode_buckets(
    raw: &[(u32, usize, usize, ExpertDType)],
    entries_host: &mut Vec<u32>,
) -> Vec<(usize, ExpertDType, u32, u32)> {
    entries_host.clear();
    if raw.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_unstable_by_key(|&i| (raw[i].3.fmt_id(), raw[i].1, raw[i].0));

    let mut buckets = Vec::new();
    let mut i = 0usize;
    while i < order.len() {
        let first = raw[order[i]];
        let slab = first.1;
        let dt = first.3;
        let off = entries_host.len() as u32;
        let mut cnt = 0u32;
        while i < order.len() {
            let cur = raw[order[i]];
            if cur.1 != slab || cur.3 != dt {
                break;
            }
            entries_host.push(cur.0);
            entries_host.push((cur.2 / 4) as u32);
            cnt += 1;
            i += 1;
        }
        buckets.push((slab, dt, off, cnt));
    }
    buckets
}

pub(crate) fn record_bounded_decode_buckets(
    vk: &VkContext,
    pipes: &MoeSlotPipelines,
    layouts: &[ExpertFormatLayout; 4],
    slabs: &[VkBuf],
    act_buf: &VkBuf,
    moe_meta: &VkBuf,
    entries_buf: &VkBuf,
    entries_base_u32: u32,
    buckets: &[(usize, ExpertDType, u32, u32)],
    had_log2: u32,
    hs_u: u32,
    exp_inter_u: u32,
    top_k_u: u32,
    b_u: u32,
    routed_in: u32,
    off_moe_mid: u32,
    off_moe_mid_rot: u32,
    off_moe_out: u32,
    moe_w_f32: u32,
) -> Result<(), String> {
    if buckets.is_empty() {
        return Ok(());
    }
    let glu_gx = exp_inter_u.div_ceil(4);
    for &(slab_idx, dt, rel_off, cnt) in buckets {
        let fi = dt.fmt_id() as usize;
        let lay = &layouts[fi];
        vk.dispatch(
            &pipes.glu[fi][2],
            &[&slabs[slab_idx], act_buf, act_buf, entries_buf, entries_buf],
            &MoeSlotGluPush {
                rows: exp_inter_u,
                cols: hs_u,
                g_qs_rel: 0,
                g_hi1_rel: lay.gate_hi1_words,
                g_sc_rel: lay.gate_sc_words,
                u_qs_rel: lay.gate_words,
                u_hi1_rel: lay.gate_words + lay.gate_hi1_words,
                u_sc_rel: lay.gate_words + lay.gate_sc_words,
                x_vec4_off: routed_in / 4,
                y_f32_off: off_moe_mid,
                route_ids_off: entries_base_u32 + rel_off,
                counts_off: 0,
                slots_off: 0,
                lut_off: 0,
                batch: b_u,
                top_k: top_k_u,
            },
            glu_gx,
            cnt,
            1,
        )?;
    }
    vk.barrier();

    let routed_mid = if had_log2 > 0 {
        vk.cmd_fwht(
            act_buf,
            act_buf,
            off_moe_mid,
            off_moe_mid_rot,
            b_u * top_k_u * exp_inter_u,
            had_log2,
        )?;
        vk.barrier();
        off_moe_mid_rot
    } else {
        off_moe_mid
    };

    let down_gx = hs_u.div_ceil(4);
    for &(slab_idx, dt, rel_off, cnt) in buckets {
        let fi = dt.fmt_id() as usize;
        let lay = &layouts[fi];
        let d_base = lay.gate_words + lay.up_words;
        vk.dispatch(
            &pipes.down[fi][2],
            &[
                &slabs[slab_idx],
                act_buf,
                act_buf,
                entries_buf,
                moe_meta,
                entries_buf,
            ],
            &MoeSlotDownPush {
                rows: hs_u,
                cols: exp_inter_u,
                d_qs_rel: d_base,
                d_hi1_rel: d_base + lay.down_hi1_words,
                d_sc_rel: d_base + lay.down_sc_words,
                x_vec4_off: routed_mid / 4,
                y_f32_off: off_moe_out,
                route_ids_off: entries_base_u32 + rel_off,
                route_w_off: moe_w_f32,
                counts_off: 0,
                slots_off: 0,
                lut_off: 0,
                batch: b_u,
                top_k: top_k_u,
            },
            down_gx,
            cnt,
            1,
        )?;
    }
    Ok(())
}

pub(crate) struct BoundedPrefillGroup {
    pub slab_idx: usize,
    pub dtype: ExpertDType,
    pub byte_off: usize,
    pub sbase: u32,
    pub cnt: u32,
}

pub(crate) fn record_bounded_prefill_groups(
    vk: &VkContext,
    pipes: &MoeSlotPipelines,
    layouts: &[ExpertFormatLayout; 4],
    slabs: &[VkBuf],
    batch_act: &VkBuf,
    moe_meta: &VkBuf,
    meta_words_buf: &VkBuf,
    groups: &[BoundedPrefillGroup],
    desc_host: &mut Vec<u32>,
    desc_base_u32: u32,
    had_log2: u32,
    hs_u: u32,
    exp_inter_u: u32,
    top_k_u: u32,
    b_u: u32,
    routed_in: u32,
    b_moe_mid: u32,
    b_moe_mid_rot: u32,
    b_moe_out: u32,
    bm_w_f32: u32,
    copy_desc_from_io: Option<(&VkBuf, usize)>,
) -> Result<(), String> {
    if groups.is_empty() {
        return Ok(());
    }
    desc_host.clear();
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_unstable_by_key(|&i| (groups[i].dtype.fmt_id(), groups[i].slab_idx, groups[i].sbase));

    let mut buckets: Vec<(usize, ExpertDType, u32, u32, u32)> = Vec::new();
    let mut i = 0usize;
    while i < order.len() {
        let first = &groups[order[i]];
        let slab = first.slab_idx;
        let dt = first.dtype;
        let rel_off = desc_host.len() as u32;
        let mut n_grps = 0u32;
        let mut max_m = 0u32;
        while i < order.len() {
            let g = &groups[order[i]];
            if g.slab_idx != slab || g.dtype != dt {
                break;
            }
            desc_host.push(g.cnt);
            desc_host.push(g.sbase);
            desc_host.push((g.byte_off / 4) as u32);
            max_m = max_m.max(g.cnt);
            n_grps += 1;
            i += 1;
        }
        buckets.push((slab, dt, rel_off, n_grps, max_m));
    }

    if let Some((io_buf, io_byte_off)) = copy_desc_from_io {
        let byte_len = desc_host.len() * 4;
        unsafe {
            ptr::copy_nonoverlapping(
                desc_host.as_ptr() as *const u8,
                io_buf.mapped.add(io_byte_off),
                byte_len,
            );
        }
        if meta_words_buf.buffer != io_buf.buffer {
            vk.cmd_copy(
                io_buf,
                io_byte_off,
                meta_words_buf,
                desc_base_u32 as usize * 4,
                byte_len,
            );
            vk.barrier_transfer();
        }
    }

    let glu_gx = exp_inter_u.div_ceil(4);
    for &(slab_idx, dt, rel_off, n_grps, max_m) in &buckets {
        let fi = dt.fmt_id() as usize;
        let lay = &layouts[fi];
        let gz = max_m.div_ceil(8);
        vk.dispatch(
            &pipes.glu[fi][3],
            &[
                &slabs[slab_idx],
                batch_act,
                batch_act,
                meta_words_buf,
                meta_words_buf,
            ],
            &MoeSlotGluPush {
                rows: exp_inter_u,
                cols: hs_u,
                g_qs_rel: 0,
                g_hi1_rel: lay.gate_hi1_words,
                g_sc_rel: lay.gate_sc_words,
                u_qs_rel: lay.gate_words,
                u_hi1_rel: lay.gate_words + lay.gate_hi1_words,
                u_sc_rel: lay.gate_words + lay.gate_sc_words,
                x_vec4_off: routed_in / 4,
                y_f32_off: b_moe_mid,
                route_ids_off: 0,
                counts_off: desc_base_u32 + rel_off,
                slots_off: 0,
                lut_off: 0,
                batch: b_u,
                top_k: top_k_u,
            },
            glu_gx,
            n_grps,
            gz,
        )?;
    }
    vk.barrier();

    let routed_mid = if had_log2 > 0 {
        vk.cmd_fwht(
            batch_act,
            batch_act,
            b_moe_mid,
            b_moe_mid_rot,
            b_u * top_k_u * exp_inter_u,
            had_log2,
        )?;
        vk.barrier();
        b_moe_mid_rot
    } else {
        b_moe_mid
    };

    let down_gx = hs_u.div_ceil(4);
    for &(slab_idx, dt, rel_off, n_grps, max_m) in &buckets {
        let fi = dt.fmt_id() as usize;
        let lay = &layouts[fi];
        let d_base = lay.gate_words + lay.up_words;
        let gz = max_m.div_ceil(8);
        vk.dispatch(
            &pipes.down[fi][3],
            &[
                &slabs[slab_idx],
                batch_act,
                batch_act,
                meta_words_buf,
                moe_meta,
                meta_words_buf,
            ],
            &MoeSlotDownPush {
                rows: hs_u,
                cols: exp_inter_u,
                d_qs_rel: d_base,
                d_hi1_rel: d_base + lay.down_hi1_words,
                d_sc_rel: d_base + lay.down_sc_words,
                x_vec4_off: routed_mid / 4,
                y_f32_off: b_moe_out,
                route_ids_off: 0,
                route_w_off: bm_w_f32,
                counts_off: desc_base_u32 + rel_off,
                slots_off: 0,
                lut_off: 0,
                batch: b_u,
                top_k: top_k_u,
            },
            down_gx,
            n_grps,
            gz,
        )?;
    }
    Ok(())
}

pub(crate) fn resolve_bounded_wave_and_run<F>(
    vk: &VkContext,
    weights: &WeightSource,
    layer: usize,
    en: &ExpertNames,
    wave_eids: &[usize],
    bstate: &mut Qwen35BoundedSessionState,
    record_prof: bool,
    mut on_ready_chunk: F,
) -> Result<(), String>
where
    F: FnMut(
        &VkContext,
        &VkExpertCache,
        &VkBuf,
        &VkBuf,
        &[(usize, usize, usize, ExpertDType)],
        bool,
    ) -> Result<(), String>,
{
    let mut wave_assignments: Vec<ExpertAssignment> = Vec::with_capacity(wave_eids.len());
    for &eid in wave_eids {
        wave_assignments.push(ExpertAssignment {
            token: 0,
            expert: eid as u32,
            weight: 1.0,
        });
    }
    let mut grouped_plan = std::mem::take(&mut bstate.grouped_plan);
    let prof_on = record_prof && bstate.profile;
    let res = (|| -> Result<(), String> {
        let t_plan = if prof_on { Some(Instant::now()) } else { None };
        bstate
            .expert_cache
            .plan_grouped_wave(layer, &wave_assignments, &mut grouped_plan)?;
        if let Some(t) = t_plan {
            bstate.prof_plan_ns += t.elapsed().as_nanos() as u64;
        }

        let is_uma = vk.is_uma;
        let miss_chunk_cap = bstate.expert_cache.miss_chunk_cap;
        let mut hit_ready: Vec<(usize, usize, usize, ExpertDType)> =
            Vec::with_capacity(grouped_plan.groups.len());
        let mut pending_ready: Vec<(usize, usize, usize, ExpertDType)> = Vec::new();
        let mut pending_infos: Vec<PendingSlotInfo> = Vec::new();
        let mut pf_stg_copies: Vec<StagingCopy> = Vec::new();

        let entry_dt = |eid: usize| -> ExpertDType {
            if en.is_fitq() {
                ExpertDType::Q4G32
            } else {
                en.dtype_of(eid)
            }
        };

        for &gi in &grouped_plan.hit_groups {
            let grp = &grouped_plan.groups[gi];
            let eid = grp.expert as usize;
            let (slab_idx, byte_off) = bstate.expert_cache.slot_locs[grp.slot];
            hit_ready.push((slab_idx, byte_off, eid, entry_dt(eid)));
        }

        for &gi in &grouped_plan.pending_groups {
            let grp = &grouped_plan.groups[gi];
            debug_assert_eq!(grp.status, GroupStatus::PrefetchPending);
            let eid = grp.expert as usize;
            let (slab_idx, byte_off) = bstate.expert_cache.slot_locs[grp.slot];
            let instant_uma_ready = is_uma
                && bstate
                    .expert_cache
                    .prefetch_pool
                    .as_ref()
                    .map(|p| p.try_ready(grp.slot) == PrefetchStatus::Ready)
                    .unwrap_or(false);
            if instant_uma_ready {
                if let Some(pos) = bstate
                    .expert_cache
                    .active_pf_slots
                    .iter()
                    .position(|&(s, _, _)| s == grp.slot)
                {
                    bstate.expert_cache.active_pf_slots.swap_remove(pos);
                }
                bstate.expert_cache.cache.prefetch_complete(grp.slot);
                hit_ready.push((slab_idx, byte_off, eid, entry_dt(eid)));
            } else {
                pending_infos.push(PendingSlotInfo {
                    slot: grp.slot,
                    eid,
                    slab_idx,
                    byte_off,
                });
                pending_ready.push((slab_idx, byte_off, eid, entry_dt(eid)));
            }
        }

        if !pending_infos.is_empty() {
            let t_io = if prof_on { Some(Instant::now()) } else { None };
            for info in pending_infos.drain(..) {
                bstate.expert_cache.finish_pending_slot(
                    weights,
                    layer,
                    en,
                    info,
                    &mut pf_stg_copies,
                )?;
            }
            if let Some(t) = t_io {
                bstate.prof_miss_io_ns += t.elapsed().as_nanos() as u64;
            }
        }

        if is_uma {
            let mut miss_jobs = Vec::with_capacity(grouped_plan.miss_groups.len());
            let mut stg_copies = Vec::new();
            let t_io = if prof_on { Some(Instant::now()) } else { None };
            bstate.expert_cache.prepare_grouped_miss_chunk(
                weights,
                layer,
                en,
                &grouped_plan,
                &grouped_plan.miss_groups,
                0,
                &mut miss_jobs,
                &mut stg_copies,
            )?;
            if !miss_jobs.is_empty() {
                bstate.expert_cache.execute_miss_jobs(&bstate.pool, &miss_jobs)?;
            }
            if let Some(t) = t_io {
                bstate.prof_miss_io_ns += t.elapsed().as_nanos() as u64;
            }
            hit_ready.extend(pending_ready);
            for &gi in &grouped_plan.miss_groups {
                let grp = &grouped_plan.groups[gi];
                let eid = grp.expert as usize;
                let (slab_idx, byte_off) = bstate.expert_cache.slot_locs[grp.slot];
                hit_ready.push((slab_idx, byte_off, eid, entry_dt(eid)));
            }
            on_ready_chunk(
                vk,
                &bstate.expert_cache,
                &bstate.decode_io,
                &bstate.decode_dev_entries,
                &hit_ready,
                true,
            )?;
            return Ok(());
        }

        let n_miss = grouped_plan.miss_groups.len();
        if n_miss == 0 {
            if !pf_stg_copies.is_empty() {
                bstate.expert_cache.record_dgpu_demote_copies(&[], &pf_stg_copies);
                for c in &pf_stg_copies {
                    vk.cmd_copy(
                        &bstate.expert_cache.prefetch_staging,
                        c.src_off,
                        &bstate.expert_cache.slabs[c.dst_slab],
                        c.dst_off,
                        c.len,
                    );
                }
                vk.barrier_transfer();
            }
            hit_ready.extend(pending_ready);
            on_ready_chunk(
                vk,
                &bstate.expert_cache,
                &bstate.decode_io,
                &bstate.decode_dev_entries,
                &hit_ready,
                true,
            )?;
            return Ok(());
        }

        let mut miss_jobs = Vec::with_capacity(miss_chunk_cap);
        let mut stg_copies = Vec::with_capacity(miss_chunk_cap);
        let mut ms = 0usize;
        let mut first_chunk = true;
        while ms < n_miss {
            let me = (ms + miss_chunk_cap).min(n_miss);
            let is_last_chunk = me == n_miss;
            let chunk_gis = &grouped_plan.miss_groups[ms..me];

            let t_io = if prof_on { Some(Instant::now()) } else { None };
            bstate.expert_cache.prepare_grouped_miss_chunk(
                weights,
                layer,
                en,
                &grouped_plan,
                chunk_gis,
                0,
                &mut miss_jobs,
                &mut stg_copies,
            )?;
            if !miss_jobs.is_empty() {
                bstate.expert_cache.execute_miss_jobs(&bstate.pool, &miss_jobs)?;
            }
            if let Some(t) = t_io {
                bstate.prof_miss_io_ns += t.elapsed().as_nanos() as u64;
            }

            let pf_slice: &[StagingCopy] = if first_chunk { &pf_stg_copies } else { &[] };
            if !stg_copies.is_empty() || !pf_slice.is_empty() {
                bstate
                    .expert_cache
                    .record_dgpu_demote_copies(&stg_copies, pf_slice);
                for c in &stg_copies {
                    vk.cmd_copy(
                        &bstate.expert_cache.staging,
                        c.src_off,
                        &bstate.expert_cache.slabs[c.dst_slab],
                        c.dst_off,
                        c.len,
                    );
                }
                for c in pf_slice {
                    vk.cmd_copy(
                        &bstate.expert_cache.prefetch_staging,
                        c.src_off,
                        &bstate.expert_cache.slabs[c.dst_slab],
                        c.dst_off,
                        c.len,
                    );
                }
                vk.barrier_transfer();
            }

            let mut chunk_ready: Vec<(usize, usize, usize, ExpertDType)> =
                Vec::with_capacity(chunk_gis.len() + if first_chunk { hit_ready.len() + pending_ready.len() } else { 0 });
            if first_chunk {
                chunk_ready.append(&mut hit_ready);
                chunk_ready.append(&mut pending_ready);
                first_chunk = false;
            }
            for &gi in chunk_gis {
                let grp = &grouped_plan.groups[gi];
                let eid = grp.expert as usize;
                let (slab_idx, byte_off) = bstate.expert_cache.slot_locs[grp.slot];
                chunk_ready.push((slab_idx, byte_off, eid, entry_dt(eid)));
            }

            on_ready_chunk(
                vk,
                &bstate.expert_cache,
                &bstate.decode_io,
                &bstate.decode_dev_entries,
                &chunk_ready,
                is_last_chunk,
            )?;
            if !is_last_chunk {
                let t_w = if prof_on { Some(Instant::now()) } else { None };
                vk.submit_and_wait()?;
                if let Some(t) = t_w {
                    bstate.prof_wait_ns += t.elapsed().as_nanos() as u64;
                }
                bstate.expert_cache.finish_dgpu_demotes();
                bstate.expert_cache.release_pf_staging();
                vk.begin_batch()?;
            }
            ms = me;
        }
        Ok(())
    })();
    bstate.grouped_plan = grouped_plan;
    res
}

pub(crate) fn upload_lut_words(vk: &VkContext, words: &[u32]) -> Result<VkBuf, String> {
    let mut sb = SlabBuilder::new();
    let f32_view: &[f32] = unsafe {
        std::slice::from_raw_parts(words.as_ptr() as *const f32, words.len())
    };
    let _ = sb.push_f32_slice(f32_view);
    sb.upload(vk)
}
