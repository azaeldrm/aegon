use std::sync::Arc;

use aegon_core::config::{MoeFfnConfig, Qwen35Config};
use aegon_core::format::{DType, ExpertDType, align_up};
use aegon_core::mem_guard;
use aegon_core::moe_cache::{
    TwoPoolBudgetPlan, TwoPoolClassInfo, pinned_ceiling_bytes, plan_two_pool_budget,
    read_q3_pool_pct_env, read_system_memory,
};
use aegon_core::moe_prefetch::open_direct_expert_file_for_weights;
use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};
use aegon_core::weights::WeightSource;

use crate::fastrpc::FastRpc;
#[cfg(test)]
use crate::qwen35_dsp::HEXAGON_MAX_MAPPED_RPCMEM_BYTES;
use crate::qwen35_dsp::{
    compute_q35_moe_max_prefill_batch, max_verify_batch_for_config, q35_moe_batch_fits_l2,
};
use crate::qwen4_moe_dsp::{
    EXPERT_CACHE_SLAB_BYTES, EXP_FMT_Q3_STRIPE, EXP_FMT_Q4_STRIPE, ExpertNames,
    ExpertSlotStorage, FastRpcSlabMapper, HexagonCacheEngine, HexagonExpertCache, MoeExpertStore,
    PREFETCH_POOL_WORKERS, Q4_EXP_MODE_FITQ, Q4_PREFILL_MAX_B, Q4P_FLAG_EXP_DN_Q4_STRIPE,
    Q4P_FLAG_EXP_Q3_STRIPE, Q4P_FLAG_EXP_Q4_STRIPE, Qwen4LayerDesc, Qwen4MoeStepDesc,
    Qwen4PrefillDesc, Qwen4RpcSlab, StepExpertItem, TwoPoolMeta, allocate_slabs_with_va_reserve,
    allocate_two_pool_slabs_with_va_reserve, build_moe_step_desc, build_prefill_moe_desc,
    expert_dtype_label, plan_expert_cache_slabs_for_va,
};
use crate::validate_had_log2;

const LEGACY_3D_RUNTIME_VA_HEADROOM: u64 = 16 * 1024 * 1024;

#[inline]
pub(crate) fn qwen35_speculative_wanted() -> bool {
    std::env::var("AEGON_SPECULATIVE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

pub(crate) fn compute_qwen35_dsp_dynamic_va_reserve_with(
    cfg: &Qwen35Config,
    speculative_enabled: bool,
    env_override_mb: Option<usize>,
) -> usize {
    if let Some(mb) = env_override_mb {
        return align_up((mb as u64).saturating_mul(1024 * 1024), 4096) as usize;
    }
    let single_logits = align_up((cfg.vocab_size.saturating_mul(4)) as u64, 4096);
    let prefill_args = align_up(
        (Q4_PREFILL_MAX_B
            .saturating_mul(cfg.hidden_size.saturating_mul(2) + 128)
            .saturating_mul(4)) as u64,
        4096,
    );
    let non_spec = align_up(
        single_logits.max(prefill_args).saturating_mul(4),
        4 * 1024 * 1024,
    )
    .max(16 * 1024 * 1024);
    if !speculative_enabled {
        return non_spec as usize;
    }
    let max_verify_b = max_verify_batch_for_config(cfg);
    let verify_logits = align_up(
        (max_verify_b
            .saturating_mul(cfg.vocab_size)
            .saturating_mul(4)) as u64,
        4096,
    );
    let verify_args = align_up(
        (max_verify_b
            .saturating_mul(cfg.hidden_size.saturating_mul(2) + 128)
            .saturating_mul(4)) as u64,
        4096,
    );
    let spec_extra = align_up(
        verify_logits.saturating_add(verify_args).saturating_mul(4),
        4 * 1024 * 1024,
    )
    .max(48 * 1024 * 1024);
    non_spec.saturating_add(spec_extra) as usize
}

pub(crate) fn inspect_qwen35_moe_layer_experts(
    weights: &WeightSource,
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    layer: usize,
) -> Result<ExpertNames, String> {
    let p = format!("blk.{layer}");
    let gate_name = format!("{p}.ffn_gate_exps.weight");
    let up_name = format!("{p}.ffn_up_exps.weight");
    let down_name = format!("{p}.ffn_down_exps.weight");
    let hs = cfg.hidden_size;
    let exp_inter = moe.expert_intermediate;

    if weights.has_fitq_experts(layer) {
        let count = weights.fitq_expert_count(layer)?;
        if count == 0 {
            return Err(format!("layer {layer} has empty FITQ expert table"));
        }
        if count != moe.num_experts {
            return Err(format!(
                "layer {layer} FITQ expert count {count} != config num_experts {}",
                moe.num_experts
            ));
        }
        if hs == 0 || hs > 2048 || !hs.is_multiple_of(16) {
            return Err(format!(
                "Hexagon FITQ MoE experts require hidden_size in 16..=2048 (multiple of 16), got {hs}"
            ));
        }
        if exp_inter == 0 || exp_inter > 2048 || !exp_inter.is_multiple_of(16) {
            return Err(format!(
                "Hexagon FITQ MoE experts require expert_intermediate in 16..=2048 (multiple of 16), got {exp_inter}"
            ));
        }
        let mut payload_bytes = Vec::with_capacity(count);
        for eid in 0..count {
            let loc = weights.fitq_expert_location(layer, eid)?;
            payload_bytes.push(loc.payload_len);
        }
        let shared_gu_in = weights.fitq_layer_shared_gu_in(layer);
        return Ok(ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: false,
            is_aegon_3d: false,
            is_fitq: true,
            fitq_shared_gu_in: shared_gu_in,
            fitq_payload_bytes: Some(payload_bytes),
            aegon_homo_dtype: None,
            aegon_mixed_dtypes: None,
            exp_fmt: Q4_EXP_MODE_FITQ,
            down_fmt: Q4_EXP_MODE_FITQ,
            hs,
            inter: exp_inter,
            exps_had_log2: 0,
            gate: gate_name,
            up: up_name,
            down: down_name,
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
            gate_bytes: 0,
            up_bytes: 0,
            down_bytes: 0,
        });
    }

    if weights.has_aegon_experts(layer) {
        let dtypes = weights.layer_expert_dtypes(layer)?;
        if dtypes.is_empty() {
            return Err(format!("layer {layer} has empty .aegon expert table"));
        }
        if dtypes.len() != moe.num_experts {
            return Err(format!(
                "layer {layer} expert count {} != config num_experts {}",
                dtypes.len(),
                moe.num_experts
            ));
        }
        if !hs.is_multiple_of(512) {
            return Err(format!(
                "Hexagon .aegon MoE experts require hidden_size % 512 == 0, got {hs}"
            ));
        }
        if exp_inter == 0 || exp_inter > 1024 || !exp_inter.is_multiple_of(512) {
            return Err(format!(
                "Hexagon .aegon MoE experts require expert_intermediate in 512..=1024 (multiple of 512), got {exp_inter}"
            ));
        }
        for (eid, &dt) in dtypes.iter().enumerate() {
            if dt == ExpertDType::Q4G32 {
                return Err(format!(
                    "Hexagon GqaDense+MoE .aegon experts do not support Q4_G32 routed expert ({layer}, {eid})"
                ));
            }
        }
        let raw_had = weights.layer_expert_had_log2(layer);
        let first_dt = dtypes[0];
        let homogeneous = dtypes.iter().all(|&dt| dt == first_dt);
        let exp_key = if homogeneous {
            first_dt.tensor_name(layer)
        } else {
            format!("{p}.exps_map")
        };
        let exps_had_log2 = validate_had_log2(&exp_key, raw_had, hs)?;
        validate_had_log2(&exp_key, exps_had_log2, exp_inter)?;

        if homogeneous {
            let g_bytes = first_dt.gate_bytes(hs, exp_inter);
            let d_bytes = first_dt.down_bytes(hs, exp_inter);
            let fmt = match first_dt {
                ExpertDType::Q2G32 => 2,
                ExpertDType::Q2G64 => 3,
                ExpertDType::Q3G32 => 4,
                ExpertDType::Q4G32 => unreachable!(),
            };
            Ok(ExpertNames {
                is_aegon_q2g32: first_dt == ExpertDType::Q2G32,
                is_aegon_q2g64: first_dt == ExpertDType::Q2G64,
                is_aegon_3d: false,
                is_fitq: false,
                fitq_shared_gu_in: false,
                fitq_payload_bytes: None,
                aegon_homo_dtype: Some(first_dt),
                aegon_mixed_dtypes: None,
                exp_fmt: fmt,
                down_fmt: fmt,
                hs,
                inter: exp_inter,
                exps_had_log2,
                gate: gate_name,
                up: up_name,
                down: down_name,
                gate_is_q4k: false,
                up_is_q4k: false,
                down_is_q4k: false,
                gate_bytes: g_bytes,
                up_bytes: g_bytes,
                down_bytes: d_bytes,
            })
        } else {
            Ok(ExpertNames {
                is_aegon_q2g32: false,
                is_aegon_q2g64: false,
                is_aegon_3d: false,
                is_fitq: false,
                fitq_shared_gu_in: false,
                fitq_payload_bytes: None,
                aegon_homo_dtype: None,
                aegon_mixed_dtypes: Some(dtypes),
                exp_fmt: 5,
                down_fmt: 5,
                hs,
                inter: exp_inter,
                exps_had_log2,
                gate: gate_name,
                up: up_name,
                down: down_name,
                gate_is_q4k: false,
                up_is_q4k: false,
                down_is_q4k: false,
                gate_bytes: 0,
                up_bytes: 0,
                down_bytes: 0,
            })
        }
    } else {
        let gt = weights.aegon_expert_tensor(&gate_name)?;
        let ut = weights.aegon_expert_tensor(&up_name)?;
        let dt_exp = weights.aegon_expert_tensor(&down_name)?;

        let inspect_exp = |name: &str,
                           t: &aegon_core::weights::AegonExpertTensor<'_>,
                           rows: usize,
                           cols: usize|
         -> Result<(u32, usize), String> {
            if t.num_experts != moe.num_experts || t.rows != rows || t.cols != cols {
                return Err(format!(
                    "Hexagon MoE expert '{name}' shape [{}, {}, {}] != [{}, {}, {}]",
                    t.num_experts, t.rows, t.cols, moe.num_experts, rows, cols
                ));
            }
            if t.had_log2 != 0 {
                return Err(format!(
                    "Hexagon Q3/Q4 MoE expert '{name}' does not support Hadamard rotation (had_log2={})",
                    t.had_log2
                ));
            }
            match t.dtype {
                DType::Q4G32 => Ok((EXP_FMT_Q4_STRIPE, q4_g32_total_bytes(rows, cols))),
                DType::Q3G32 => {
                    if !cols.is_multiple_of(512) {
                        return Err(format!(
                            "Hexagon Q3_G32 MoE expert '{name}' requires cols % 512 == 0, got {cols}"
                        ));
                    }
                    Ok((EXP_FMT_Q3_STRIPE, q3_g32_total_bytes(rows, cols)))
                }
                other => Err(format!(
                    "Hexagon GqaDense+MoE supports Q3_G32 and Q4_G32 experts, got {other:?} in '{name}'"
                )),
            }
        };
        let (g_fmt, gate_bytes) = inspect_exp(&gate_name, &gt, exp_inter, hs)?;
        let (u_fmt, up_bytes) = inspect_exp(&up_name, &ut, exp_inter, hs)?;
        let (d_fmt, down_bytes) = inspect_exp(&down_name, &dt_exp, hs, exp_inter)?;
        if g_fmt != u_fmt {
            return Err(format!(
                "Hexagon MoE layer {layer}: gate ({g_fmt}) and up ({u_fmt}) expert dtypes must match"
            ));
        }
        Ok(ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: false,
            is_aegon_3d: true,
            is_fitq: false,
            fitq_shared_gu_in: false,
            fitq_payload_bytes: None,
            aegon_homo_dtype: None,
            aegon_mixed_dtypes: None,
            exp_fmt: g_fmt,
            down_fmt: d_fmt,
            hs,
            inter: exp_inter,
            exps_had_log2: 0,
            gate: gate_name,
            up: up_name,
            down: down_name,
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
            gate_bytes,
            up_bytes,
            down_bytes,
        })
    }
}

pub(crate) fn analyze_qwen35_expert_size_classes(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    expert_names: &[ExpertNames],
) -> Option<(TwoPoolClassInfo, [ExpertDType; 2], Vec<u8>)> {
    let first_moe = moe.first_moe_layer.min(cfg.num_hidden_layers);
    let n_moe = cfg.num_hidden_layers.saturating_sub(first_moe);
    if expert_names.len() != n_moe || n_moe == 0 || moe.num_experts == 0 {
        return None;
    }
    if !expert_names.iter().all(|en| en.is_aegon()) {
        return None;
    }
    let hs = cfg.hidden_size;
    let inter = moe.expert_intermediate;
    let mut distinct: Vec<(usize, ExpertDType)> = Vec::new();
    for en in expert_names {
        for eid in 0..moe.num_experts {
            let dt = en.expert_dtype(eid as u32)?;
            let stride = HexagonExpertCache::slot_stride_for(dt.record_bytes(hs, inter));
            if !distinct.iter().any(|&(s, _)| s == stride) {
                distinct.push((stride, dt));
                if distinct.len() > 2 {
                    return None;
                }
            }
        }
    }
    if distinct.len() != 2 {
        return None;
    }
    distinct.sort_by_key(|&(s, _)| s);
    let strides = [distinct[0].0, distinct[1].0];
    let dtypes = [distinct[0].1, distinct[1].1];

    let mut key_classes = vec![0u8; cfg.num_hidden_layers * moe.num_experts];
    let mut total_experts = [0usize; 2];
    let mut max_layer_experts = [0usize; 2];
    for (rel, en) in expert_names.iter().enumerate() {
        let l = first_moe + rel;
        let mut lc = [0usize; 2];
        for eid in 0..moe.num_experts {
            let dt = en.expert_dtype(eid as u32)?;
            let stride = HexagonExpertCache::slot_stride_for(dt.record_bytes(hs, inter));
            let c = usize::from(stride == strides[1]);
            key_classes[l * moe.num_experts + eid] = c as u8;
            lc[c] += 1;
            total_experts[c] += 1;
        }
        max_layer_experts[0] = max_layer_experts[0].max(lc[0]);
        max_layer_experts[1] = max_layer_experts[1].max(lc[1]);
    }
    if total_experts[0] == 0 || total_experts[1] == 0 {
        return None;
    }
    Some((
        TwoPoolClassInfo {
            slot_strides: strides,
            total_experts,
            max_layer_experts,
        },
        dtypes,
        key_classes,
    ))
}

pub(crate) fn compute_q35_moe_max_prefill_batch_two_pool(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    pool_caps: [usize; 2],
    max_layer_experts: [usize; 2],
    requested_b: usize,
) -> usize {
    let cap_b = requested_b.clamp(1, Q4_PREFILL_MAX_B);
    for b in (1..=cap_b).rev() {
        let need0 = (b * moe.top_k).min(max_layer_experts[0]);
        let need1 = (b * moe.top_k).min(max_layer_experts[1]);
        if need0 + 16 <= pool_caps[0]
            && need1 + 16 <= pool_caps[1]
            && q35_moe_batch_fits_l2(cfg, moe, b)
        {
            return b;
        }
    }
    1
}

pub(crate) fn compute_q35_moe_max_prefill_batch_for_cache(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    cache: &HexagonExpertCache,
    requested_b: usize,
) -> usize {
    if let Some((_, caps, _, max_layer)) = cache.two_pool_info() {
        compute_q35_moe_max_prefill_batch_two_pool(cfg, moe, caps, max_layer, requested_b)
    } else {
        compute_q35_moe_max_prefill_batch(cfg, moe, cache.slot_count(), requested_b)
    }
}

pub(crate) fn build_qwen35_moe_step_desc(
    en: &ExpertNames,
    hs: usize,
    inter: usize,
    total_top_k: usize,
    items: &[StepExpertItem],
) -> Qwen4MoeStepDesc {
    if en.is_aegon() || en.is_fitq {
        build_moe_step_desc(en, hs, 1, inter, total_top_k, items)
    } else {
        let mut s = Qwen4MoeStepDesc {
            top_k: items.len() as u32,
            hs: hs as u32,
            hc: 1,
            inter: inter as u32,
            gate_bytes: en.gate_bytes as u32,
            up_bytes: en.up_bytes as u32,
            gate_is_q4k: en.exp_fmt,
            up_is_q4k: en.exp_fmt,
            down_is_q4k: en.down_fmt,
            has_next_layer: 0,
            return_h_streams: 0,
            exps_had_log2: 0,
            total_top_k: total_top_k as u32,
            exp_dsp_va: [0; 16],
            top_w: [0.0; 16],
            exp_slot: [0; 16],
            next_layer: Qwen4LayerDesc::default(),
        };
        for (i, item) in items.iter().enumerate() {
            s.exp_dsp_va[i] = item.dsp_va;
            s.top_w[i] = item.weight;
            s.exp_slot[i] = item.slot_k;
        }
        s
    }
}

pub(crate) fn build_qwen35_prefill_moe_desc(
    en: &ExpertNames,
    batch: usize,
    hs: usize,
    inter: usize,
    top_k: usize,
    n_groups: usize,
    extra_flags: u32,
) -> Qwen4PrefillDesc {
    if en.is_aegon() || en.is_fitq {
        build_prefill_moe_desc(en, batch, hs, 1, inter, top_k, n_groups, extra_flags)
    } else {
        let fmt_flags = (if en.exp_fmt == EXP_FMT_Q3_STRIPE {
            Q4P_FLAG_EXP_Q3_STRIPE
        } else {
            Q4P_FLAG_EXP_Q4_STRIPE
        }) | if en.down_fmt != en.exp_fmt && en.down_fmt == EXP_FMT_Q4_STRIPE {
            Q4P_FLAG_EXP_DN_Q4_STRIPE
        } else {
            0
        };
        Qwen4PrefillDesc {
            op_code: 1,
            batch: batch as u32,
            flags: fmt_flags | extra_flags,
            hs: hs as u32,
            hc: 1,
            inter: inter as u32,
            gate_bytes: en.gate_bytes as u32,
            up_bytes: en.up_bytes as u32,
            n_groups: n_groups as u32,
            snap_dsp_va: 0,
            snap_step_stride: 0,
            snap_conv_off: 0,
            snap_s_off: 0,
            exps_had_log2: 0,
            top_k: top_k as u32,
            layer: Qwen4LayerDesc::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Qwen35MoeCacheGeometry {
    TwoPool {
        info: TwoPoolClassInfo,
        dtypes: [ExpertDType; 2],
        key_classes: Vec<u8>,
        plan: TwoPoolBudgetPlan,
        hard_floor: [usize; 2],
        large_pct_override: Option<f64>,
    },
    SinglePool {
        slot_stride: usize,
        target_slots: usize,
        slots_per_slab: usize,
        fallback_slots: usize,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct Qwen35MoeCachePlan {
    pub(crate) all_aegon: bool,
    pub(crate) va_reserve_bytes: usize,
    pub(crate) cache_budget_bytes: usize,
    pub(crate) explicit_clamped: Option<(u64, u64)>,
    pub(crate) geometry: Qwen35MoeCacheGeometry,
    pub(crate) planned_cache_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Qwen35BudgetEnv {
    pub(crate) mem_avail: Option<u64>,
    pub(crate) mem_total: Option<u64>,
    pub(crate) margin_bytes: u64,
    pub(crate) explicit_cache_bytes: Option<u64>,
    pub(crate) pinned_ceiling_env_mb: Option<u64>,
    pub(crate) large_pct_override: Option<f64>,
    pub(crate) speculative_wanted: bool,
    pub(crate) va_reserve_override_mb: Option<usize>,
    pub(crate) clamp_explicit_to_ceiling: bool,
}

impl Qwen35BudgetEnv {
    pub(crate) fn from_live(mem_avail_override: Option<u64>) -> Self {
        let mem_avail = mem_avail_override.or_else(mem_guard::read_mem_available_bytes);
        let mem_total = read_system_memory()
            .map(|(t, _)| match mem_avail {
                Some(a) => t.max(a),
                None => t,
            })
            .or(mem_avail);
        let pinned_ceiling_env_mb = std::env::var("AEGON_PINNED_CEILING_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let va_reserve_override_mb = std::env::var("AEGON_DSP_VA_RESERVE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        Self {
            mem_avail,
            mem_total,
            margin_bytes: mem_guard::mem_margin_bytes(),
            explicit_cache_bytes: mem_guard::explicit_moe_cache_bytes(),
            pinned_ceiling_env_mb,
            large_pct_override: read_q3_pool_pct_env(),
            speculative_wanted: qwen35_speculative_wanted(),
            va_reserve_override_mb,
            clamp_explicit_to_ceiling: cfg!(target_os = "android"),
        }
    }
}

#[cfg(test)]
pub(crate) fn plan_qwen35_moe_cache_with(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    expert_names: &[ExpertNames],
    max_expert_bytes: usize,
    static_mapped_bytes: u64,
    unalloc_static_for_mem_guard: u64,
    env: Qwen35BudgetEnv,
) -> Qwen35MoeCachePlan {
    plan_qwen35_moe_cache_with_window(
        cfg,
        moe,
        expert_names,
        max_expert_bytes,
        static_mapped_bytes,
        unalloc_static_for_mem_guard,
        env,
        HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_qwen35_moe_cache_with_window(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    expert_names: &[ExpertNames],
    max_expert_bytes: usize,
    static_mapped_bytes: u64,
    unalloc_static_for_mem_guard: u64,
    env: Qwen35BudgetEnv,
    va_window_bytes: u64,
) -> Qwen35MoeCachePlan {
    let first_moe = moe.first_moe_layer.min(cfg.num_hidden_layers);
    let n_moe_layers = cfg.num_hidden_layers.saturating_sub(first_moe);
    let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);
    let all_aegon = !expert_names.is_empty()
        && expert_names.iter().all(|en| en.is_aegon() || en.is_fitq);
    let max_verify_b = max_verify_batch_for_config(cfg);

    if !all_aegon {
        let slot_stride = align_up((max_expert_bytes + 128) as u64, 4096);
        let floor_slots = (moe.top_k * 2).max(32).min(total_model_experts.max(1));
        let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride);
        let max_model_bytes = (total_model_experts as u64).saturating_mul(slot_stride);
        let free_va = va_window_bytes
            .saturating_sub(static_mapped_bytes.saturating_add(LEGACY_3D_RUNTIME_VA_HEADROOM));
        let desired = env
            .explicit_cache_bytes
            .unwrap_or(free_va)
            .max(slot_stride)
            .min(free_va)
            .min(max_model_bytes);
        let clamped = mem_guard::clamp_moe_cache_budget(
            desired,
            env.explicit_cache_bytes,
            unalloc_static_for_mem_guard,
            floor_bytes,
            env.mem_avail,
            env.margin_bytes,
        );
        let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
            clamped.budget_bytes as usize,
            slot_stride as usize,
            total_model_experts,
        );
        let target_slots = full_slabs
            .saturating_mul(per_slab)
            .saturating_add(rem_slots)
            .max(1);
        let planned_cache_bytes = (target_slots as u64).saturating_mul(slot_stride);
        return Qwen35MoeCachePlan {
            all_aegon: false,
            va_reserve_bytes: LEGACY_3D_RUNTIME_VA_HEADROOM as usize,
            cache_budget_bytes: clamped.budget_bytes as usize,
            explicit_clamped: clamped.explicit_clamped,
            geometry: Qwen35MoeCacheGeometry::SinglePool {
                slot_stride: slot_stride as usize,
                target_slots,
                slots_per_slab: per_slab.max(1),
                fallback_slots: floor_slots.min(target_slots).max(1),
            },
            planned_cache_bytes,
        };
    }

    let va_reserve_bytes = compute_qwen35_dsp_dynamic_va_reserve_with(
        cfg,
        env.speculative_wanted,
        env.va_reserve_override_mb,
    );
    let free_va = va_window_bytes
        .saturating_sub(static_mapped_bytes.saturating_add(va_reserve_bytes as u64));

    let pinned_ceiling = if let Some(mb) = env.pinned_ceiling_env_mb {
        mb.saturating_mul(1024 * 1024)
    } else if let Some(avail) = env.mem_avail {
        let total = env.mem_total.unwrap_or(avail).max(avail);
        pinned_ceiling_bytes(total, avail, 0)
    } else {
        u64::MAX
    };
    let pinned_cap_remaining = pinned_ceiling.saturating_sub(static_mapped_bytes);

    if let Some((info, dtypes, key_classes)) =
        analyze_qwen35_expert_size_classes(cfg, moe, expert_names)
    {
        let s0 = info.slot_strides[0] as u64;
        let s1 = info.slot_strides[1] as u64;
        let hard_floor = [
            moe.top_k
                .max(1)
                .min(info.max_layer_experts[0].max(1))
                .min(info.total_experts[0]),
            moe.top_k
                .max(1)
                .min(info.max_layer_experts[1].max(1))
                .min(info.total_experts[1]),
        ];
        let floor_bytes = (hard_floor[0] as u64)
            .saturating_mul(s0)
            .saturating_add((hard_floor[1] as u64).saturating_mul(s1));
        let max_model_bytes = (info.total_experts[0] as u64)
            .saturating_mul(s0)
            .saturating_add((info.total_experts[1] as u64).saturating_mul(s1));

        let enforce_ceiling = env.clamp_explicit_to_ceiling
            || env.pinned_ceiling_env_mb.is_some()
            || env.explicit_cache_bytes.is_none();

        let va_and_model_cap = free_va.min(max_model_bytes);
        let floor_capped = floor_bytes.min(va_and_model_cap);
        let desired = if let Some(req) = env.explicit_cache_bytes {
            let mut d = req.max(floor_capped).min(va_and_model_cap);
            if enforce_ceiling {
                d = d.min(pinned_cap_remaining.max(floor_capped));
            }
            d
        } else {
            va_and_model_cap
                .min(pinned_cap_remaining)
                .max(floor_capped)
        };

        let clamped = mem_guard::clamp_moe_cache_budget(
            desired,
            env.explicit_cache_bytes,
            unalloc_static_for_mem_guard,
            floor_bytes,
            env.mem_avail,
            env.margin_bytes,
        );
        let explicit_clamped = clamped.explicit_clamped.or_else(|| {
            env.explicit_cache_bytes
                .filter(|&req| req > clamped.budget_bytes)
                .map(|req| (req, clamped.budget_bytes))
        });

        let budget_usize = clamped.budget_bytes as usize;
        let tp_plan = plan_two_pool_budget(
            info,
            budget_usize,
            EXPERT_CACHE_SLAB_BYTES,
            moe.top_k,
            max_verify_b,
            env.large_pct_override,
        )
        .unwrap_or_else(|_| {
            let pb = [
                hard_floor[0].saturating_mul(info.slot_strides[0]),
                hard_floor[1].saturating_mul(info.slot_strides[1]),
            ];
            let tot = pb[0].saturating_add(pb[1]);
            TwoPoolBudgetPlan {
                total_budget_bytes: tot,
                slot_strides: info.slot_strides,
                target_slots: hard_floor,
                floor_slots: hard_floor,
                pool_bytes: pb,
                slots_per_slab: [
                    (EXPERT_CACHE_SLAB_BYTES / info.slot_strides[0]).max(1),
                    (EXPERT_CACHE_SLAB_BYTES / info.slot_strides[1]).max(1),
                ],
                large_pct: if tot > 0 {
                    100.0 * (pb[1] as f64) / (tot as f64)
                } else {
                    0.0
                },
            }
        });

        let planned_cache_bytes =
            (tp_plan.pool_bytes[0].saturating_add(tp_plan.pool_bytes[1])) as u64;
        return Qwen35MoeCachePlan {
            all_aegon: true,
            va_reserve_bytes,
            cache_budget_bytes: tp_plan.total_budget_bytes,
            explicit_clamped,
            geometry: Qwen35MoeCacheGeometry::TwoPool {
                info,
                dtypes,
                key_classes,
                plan: tp_plan,
                hard_floor,
                large_pct_override: env.large_pct_override,
            },
            planned_cache_bytes,
        };
    }

    let slot_stride = HexagonExpertCache::slot_stride_for(max_expert_bytes) as u64;
    let floor_slots = (moe.top_k * 2).max(32).min(total_model_experts.max(1));
    let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride);
    let max_model_bytes = (total_model_experts as u64).saturating_mul(slot_stride);
    let enforce_ceiling = env.clamp_explicit_to_ceiling
        || env.pinned_ceiling_env_mb.is_some()
        || env.explicit_cache_bytes.is_none();
    let va_and_model_cap = free_va.min(max_model_bytes);
    let floor_capped = floor_bytes.min(va_and_model_cap).max(slot_stride);
    let desired = if let Some(req) = env.explicit_cache_bytes {
        let mut d = req.max(floor_capped).min(va_and_model_cap);
        if enforce_ceiling {
            d = d.min(pinned_cap_remaining.max(floor_capped));
        }
        d
    } else {
        va_and_model_cap
            .min(pinned_cap_remaining)
            .max(floor_capped)
    };
    let clamped = mem_guard::clamp_moe_cache_budget(
        desired,
        env.explicit_cache_bytes,
        unalloc_static_for_mem_guard,
        floor_bytes,
        env.mem_avail,
        env.margin_bytes,
    );
    let explicit_clamped = clamped.explicit_clamped.or_else(|| {
        env.explicit_cache_bytes
            .filter(|&req| req > clamped.budget_bytes)
            .map(|req| (req, clamped.budget_bytes))
    });
    let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
        clamped.budget_bytes as usize,
        slot_stride as usize,
        total_model_experts,
    );
    let target_slots = full_slabs
        .saturating_mul(per_slab)
        .saturating_add(rem_slots)
        .max(1);
    let planned_cache_bytes = (target_slots as u64).saturating_mul(slot_stride);

    Qwen35MoeCachePlan {
        all_aegon: true,
        va_reserve_bytes,
        cache_budget_bytes: clamped.budget_bytes as usize,
        explicit_clamped,
        geometry: Qwen35MoeCacheGeometry::SinglePool {
            slot_stride: slot_stride as usize,
            target_slots,
            slots_per_slab: per_slab.max(1),
            fallback_slots: floor_slots.min(target_slots).max(1),
        },
        planned_cache_bytes,
    }
}

pub(crate) fn build_qwen35_aegon_expert_cache(
    rpc: Arc<FastRpc>,
    dsp_handle: u64,
    weights: &WeightSource,
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    expert_names: &[ExpertNames],
    plan: &Qwen35MoeCachePlan,
) -> Result<HexagonExpertCache, String> {
    let direct_file = open_direct_expert_file_for_weights(weights)?;
    let first_moe = moe.first_moe_layer.min(cfg.num_hidden_layers);
    let n_moe_layers = cfg.num_hidden_layers.saturating_sub(first_moe);
    let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);

    let mut layer_payload_bytes = vec![0usize; cfg.num_hidden_layers];
    for (rel, en) in expert_names.iter().enumerate() {
        layer_payload_bytes[first_moe + rel] = en.max_payload_bytes();
    }
    let max_payload = layer_payload_bytes.iter().copied().max().unwrap_or(0);

    match &plan.geometry {
        Qwen35MoeCacheGeometry::TwoPool {
            info,
            dtypes,
            key_classes,
            plan: tp_plan,
            hard_floor,
            large_pct_override,
        } => {
            let mut mapper = FastRpcSlabMapper {
                rpc: &rpc,
                dsp_handle,
            };
            let mapped = allocate_two_pool_slabs_with_va_reserve(
                &mut mapper,
                *tp_plan,
                *hard_floor,
                plan.va_reserve_bytes,
            )?;
            let [mapped0, mapped1] = mapped;
            let mut pool_slabs: [Vec<(Qwen4RpcSlab, usize)>; 2] = [Vec::new(), Vec::new()];
            let mut pool_storage: [Vec<ExpertSlotStorage>; 2] = [Vec::new(), Vec::new()];
            let mut pool_bytes = [0usize; 2];
            for (c, slabs_c) in [mapped0, mapped1].into_iter().enumerate() {
                let s_stride = info.slot_strides[c];
                for (slab, n_slots) in slabs_c {
                    let slab_idx = pool_slabs[c].len();
                    for i in 0..n_slots {
                        let off = i * s_stride;
                        pool_storage[c].push(ExpertSlotStorage {
                            slab_idx,
                            offset: off,
                            stride: s_stride,
                            ptr: unsafe { slab.ptr.add(off) },
                            dsp_va: (slab.dsp_va + off as u64) as u32,
                        });
                    }
                    pool_bytes[c] = pool_bytes[c].saturating_add(slab.size);
                    pool_slabs[c].push((slab, n_slots));
                }
            }
            let caps = [pool_storage[0].len(), pool_storage[1].len()];
            let total_bytes = pool_bytes[0].saturating_add(pool_bytes[1]);
            let mut storage = Vec::with_capacity(caps[0] + caps[1]);
            storage.extend_from_slice(&pool_storage[0]);
            storage.extend_from_slice(&pool_storage[1]);

            let cap = storage.len();
            let experts_not_in_t1 = [
                info.total_experts[0].saturating_sub(caps[0]),
                info.total_experts[1].saturating_sub(caps[1]),
            ];
            let t2_strides = [
                dtypes[0]
                    .record_bytes(cfg.hidden_size, moe.expert_intermediate)
                    .next_multiple_of(4096)
                    .min(info.slot_strides[0]),
                dtypes[1]
                    .record_bytes(cfg.hidden_size, moe.expert_intermediate)
                    .next_multiple_of(4096)
                    .min(info.slot_strides[1]),
            ];
            let (direct_file, ram_tier, _) = HexagonExpertCache::select_io_and_ram_tier_two_class(
                weights,
                cfg.num_hidden_layers,
                moe.num_experts,
                expert_names,
                cap,
                total_bytes,
                t2_strides,
                experts_not_in_t1,
                direct_file,
            );
            let mut engine = HexagonCacheEngine::new_two_pool(
                cfg.num_hidden_layers,
                moe.num_experts,
                moe.top_k,
                caps,
                key_classes.clone(),
                info.slot_strides[1],
                PREFETCH_POOL_WORKERS,
                direct_file,
                ram_tier,
                layer_payload_bytes,
            );
            engine.set_mixed_expert_payloads_offset(
                cfg.hidden_size,
                moe.expert_intermediate,
                first_moe,
                cfg.num_hidden_layers,
                expert_names,
            );
            let actual_large_pct = if total_bytes > 0 {
                100.0 * (pool_bytes[1] as f64) / (total_bytes as f64)
            } else {
                0.0
            };
            eprintln!(
                "[qwen35-moe] expert_cache two-pool: {}={} slots ({:.1} MiB @ {} KiB) + {}={} slots ({:.1} MiB @ {} KiB) = {} slots ({:.1} MiB, {}_pct={:.1}%)",
                expert_dtype_label(dtypes[0]),
                caps[0],
                pool_bytes[0] as f64 / (1024.0 * 1024.0),
                info.slot_strides[0] / 1024,
                expert_dtype_label(dtypes[1]),
                caps[1],
                pool_bytes[1] as f64 / (1024.0 * 1024.0),
                info.slot_strides[1] / 1024,
                cap,
                total_bytes as f64 / (1024.0 * 1024.0),
                expert_dtype_label(dtypes[1]),
                actual_large_pct,
            );
            let eff_floors = [
                tp_plan.floor_slots[0].min(caps[0]),
                tp_plan.floor_slots[1].min(caps[1]),
            ];
            Ok(HexagonExpertCache::from_parts(
                rpc,
                Vec::new(),
                storage,
                Some(TwoPoolMeta {
                    info: *info,
                    dtypes: *dtypes,
                    floor_slots: eff_floors,
                    pool_slabs,
                    pool_storage,
                    pool_bytes,
                    top_k: moe.top_k,
                    large_pct_override: *large_pct_override,
                }),
                engine,
                total_bytes,
            ))
        }
        Qwen35MoeCacheGeometry::SinglePool {
            slot_stride,
            target_slots,
            slots_per_slab,
            fallback_slots,
        } => {
            let mut mapper = FastRpcSlabMapper {
                rpc: &rpc,
                dsp_handle,
            };
            let mapped_slabs = allocate_slabs_with_va_reserve(
                &mut mapper,
                *target_slots,
                *slots_per_slab,
                *slot_stride,
                *fallback_slots,
                plan.va_reserve_bytes,
            )?;
            let mut slabs = Vec::with_capacity(mapped_slabs.len());
            let mut storage = Vec::with_capacity(mapped_slabs.iter().map(|(_, n)| *n).sum());
            let mut total_bytes = 0usize;
            for (slab, n_slots) in mapped_slabs {
                let slab_idx = slabs.len();
                for i in 0..n_slots {
                    let off = i * *slot_stride;
                    storage.push(ExpertSlotStorage {
                        slab_idx,
                        offset: off,
                        stride: *slot_stride,
                        ptr: unsafe { slab.ptr.add(off) },
                        dsp_va: (slab.dsp_va + off as u64) as u32,
                    });
                }
                total_bytes = total_bytes.saturating_add(slab.size);
                slabs.push(slab);
            }
            let cap = storage.len();
            let experts_not_in_t1 = total_model_experts.saturating_sub(cap);
            let t2_slot_stride = max_payload
                .max(*slot_stride)
                .next_multiple_of(4096)
                .min(*slot_stride);
            let (direct_file, ram_tier, _) = HexagonExpertCache::select_io_and_ram_tier_single(
                weights,
                cfg.num_hidden_layers,
                moe.num_experts,
                expert_names,
                cap,
                total_bytes,
                t2_slot_stride,
                experts_not_in_t1,
                direct_file,
            );
            let mut engine = HexagonCacheEngine::new_with_tiers(
                cfg.num_hidden_layers,
                moe.num_experts,
                moe.top_k,
                cap,
                *slot_stride,
                PREFETCH_POOL_WORKERS,
                direct_file,
                ram_tier,
                layer_payload_bytes,
            );
            engine.set_mixed_expert_payloads_offset(
                cfg.hidden_size,
                moe.expert_intermediate,
                first_moe,
                cfg.num_hidden_layers,
                expert_names,
            );
            if expert_names.iter().any(|en| en.is_fitq) {
                let mut full_names = Vec::with_capacity(cfg.num_hidden_layers);
                for _ in 0..first_moe {
                    full_names.push(ExpertNames {
                        is_aegon_q2g32: false,
                        is_aegon_q2g64: false,
                        is_aegon_3d: false,
                        is_fitq: false,
                        fitq_shared_gu_in: false,
                        fitq_payload_bytes: None,
                        aegon_homo_dtype: None,
                        aegon_mixed_dtypes: None,
                        exp_fmt: 0,
                        down_fmt: 0,
                        hs: cfg.hidden_size,
                        inter: moe.expert_intermediate,
                        exps_had_log2: 0,
                        gate: String::new(),
                        up: String::new(),
                        down: String::new(),
                        gate_is_q4k: false,
                        up_is_q4k: false,
                        down_is_q4k: false,
                        gate_bytes: 0,
                        up_bytes: 0,
                        down_bytes: 0,
                    });
                }
                for en in expert_names {
                    full_names.push(ExpertNames {
                        is_aegon_q2g32: false,
                        is_aegon_q2g64: false,
                        is_aegon_3d: false,
                        is_fitq: en.is_fitq,
                        fitq_shared_gu_in: en.fitq_shared_gu_in,
                        fitq_payload_bytes: en.fitq_payload_bytes.clone(),
                        aegon_homo_dtype: None,
                        aegon_mixed_dtypes: None,
                        exp_fmt: en.exp_fmt,
                        down_fmt: en.down_fmt,
                        hs: en.hs,
                        inter: en.inter,
                        exps_had_log2: 0,
                        gate: String::new(),
                        up: String::new(),
                        down: String::new(),
                        gate_is_q4k: false,
                        up_is_q4k: false,
                        down_is_q4k: false,
                        gate_bytes: 0,
                        up_bytes: 0,
                        down_bytes: 0,
                    });
                }
                engine.set_fitq_expert_payloads(&full_names);
            }
            Ok(HexagonExpertCache::from_parts(
                rpc,
                slabs,
                storage,
                None,
                engine,
                total_bytes,
            ))
        }
    }
}

#[derive(Clone, Debug)]
pub struct Qwen35HexagonBudgetReport {
    pub static_mapped_bytes: u64,
    pub va_reserve_bytes: usize,
    pub cache_bytes: u64,
    pub total_planned_bytes: u64,
    pub all_aegon: bool,
    pub two_pool: Option<([ExpertDType; 2], [usize; 2], [usize; 2], [usize; 2])>,
    pub single_pool_slots: usize,
    pub single_pool_stride: usize,
}

pub(crate) fn budget_report_from_plan(
    static_mapped_bytes: u64,
    plan: Option<&Qwen35MoeCachePlan>,
) -> Qwen35HexagonBudgetReport {
    if let Some(plan) = plan {
        let (two_pool, single_pool_slots, single_pool_stride) = match &plan.geometry {
            Qwen35MoeCacheGeometry::TwoPool {
                info,
                dtypes,
                plan: tp,
                ..
            } => (
                Some((*dtypes, tp.target_slots, tp.pool_bytes, info.slot_strides)),
                0,
                0,
            ),
            Qwen35MoeCacheGeometry::SinglePool {
                slot_stride,
                target_slots,
                ..
            } => (None, *target_slots, *slot_stride),
        };
        Qwen35HexagonBudgetReport {
            static_mapped_bytes,
            va_reserve_bytes: plan.va_reserve_bytes,
            cache_bytes: plan.planned_cache_bytes,
            total_planned_bytes: static_mapped_bytes.saturating_add(plan.planned_cache_bytes),
            all_aegon: plan.all_aegon,
            two_pool,
            single_pool_slots,
            single_pool_stride,
        }
    } else {
        Qwen35HexagonBudgetReport {
            static_mapped_bytes,
            va_reserve_bytes: 0,
            cache_bytes: 0,
            total_planned_bytes: static_mapped_bytes,
            all_aegon: false,
            two_pool: None,
            single_pool_slots: 0,
            single_pool_stride: 0,
        }
    }
}

pub fn planned_qwen35_hexagon_budget_report(
    weights: &WeightSource,
    max_ctx: usize,
) -> Result<Qwen35HexagonBudgetReport, String> {
    crate::qwen35_dsp::planned_qwen35_hexagon_budget_report(weights, max_ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_moe_dsp::{DspSlabMapper, Qwen4RouteOut};

    fn minicpm5_test_cfg() -> Qwen35Config {
        Qwen35Config {
            vocab_size: 130_560,
            hidden_size: 2048,
            intermediate_size: 8192,
            num_hidden_layers: 28,
            full_attention_interval: 1,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            rotary_dim: 128,
            mrope_sections: [0, 0, 0],
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: false,
            eos_token_ids: vec![2],
            qk_norm: false,
            gated_attention: true,
            attention_scale: 1.0 / 128.0f32.sqrt(),
            conv_mix: None,
            moe: Some(MoeFfnConfig {
                num_experts: 160,
                top_k: 16,
                expert_intermediate: 512,
                shared_intermediate: 512,
                first_moe_layer: 1,
                routed_scaling: 3.66,
                norm_eps: 1e-20,
            }),
        }
    }

    fn synthetic_mixed_minicpm5_expert_names(q3_per_layer: usize) -> Vec<ExpertNames> {
        let mut out = Vec::with_capacity(27);
        for _rel in 0..27 {
            let mut dts = Vec::with_capacity(160);
            for e in 0..160 {
                dts.push(if e < q3_per_layer {
                    ExpertDType::Q3G32
                } else {
                    ExpertDType::Q2G64
                });
            }
            out.push(ExpertNames {
                is_aegon_q2g32: false,
                is_aegon_q2g64: false,
                is_aegon_3d: false,
                is_fitq: false,
                fitq_shared_gu_in: false,
                fitq_payload_bytes: None,
                aegon_homo_dtype: None,
                aegon_mixed_dtypes: Some(dts),
                exp_fmt: 5,
                down_fmt: 5,
                hs: 2048,
                inter: 512,
                exps_had_log2: 6,
                gate: String::new(),
                up: String::new(),
                down: String::new(),
                gate_is_q4k: false,
                up_is_q4k: false,
                down_is_q4k: false,
                gate_bytes: 0,
                up_bytes: 0,
                down_bytes: 0,
            });
        }
        out
    }

    struct FakeDspVaWindow {
        cap_bytes: usize,
        used_bytes: usize,
    }

    impl DspSlabMapper for FakeDspVaWindow {
        type Handle = usize;
        fn map_region(&mut self, bytes: usize, _sync: bool) -> Result<usize, String> {
            if self.used_bytes.saturating_add(bytes) > self.cap_bytes {
                return Err(format!(
                    "32-bit CDSP VA exhausted ({} + {} > {})",
                    self.used_bytes, bytes, self.cap_bytes
                ));
            }
            self.used_bytes += bytes;
            Ok(bytes)
        }
        fn unmap_region(&mut self, bytes: usize) {
            self.used_bytes = self.used_bytes.saturating_sub(bytes);
        }
    }

    #[test]
    fn analyze_size_classes_offsets_layer0_dense_and_counts_only_moe_layers() {
        let cfg = minicpm5_test_cfg();
        let moe = cfg.moe.as_ref().unwrap();
        let names = synthetic_mixed_minicpm5_expert_names(40);

        let (info, dtypes, key_classes) =
            analyze_qwen35_expert_size_classes(&cfg, moe, &names).expect("must detect two-pool");
        assert_eq!(dtypes, [ExpertDType::Q2G64, ExpertDType::Q3G32]);
        assert_eq!(info.slot_strides, [888_832, 1_380_352]);
        assert_eq!(info.total_experts, [27 * 120, 27 * 40]);
        assert_eq!(info.max_layer_experts, [120, 40]);
        assert_eq!(key_classes.len(), 28 * 160);
        assert!(key_classes[0..160].iter().all(|&c| c == 0));
        assert!(key_classes[160..200].iter().all(|&c| c == 1));
        assert!(key_classes[200..320].iter().all(|&c| c == 0));
    }

    #[test]
    fn plan_qwen35_moe_cache_with_window_respects_legacy_1536_mib_cap() {
        let cfg = minicpm5_test_cfg();
        let moe = cfg.moe.as_ref().unwrap();
        let names = synthetic_mixed_minicpm5_expert_names(40);
        let max_exp = ExpertDType::Q3G32.record_bytes(2048, 512);
        let static_mapped: u64 = 755 * 1024 * 1024;
        let legacy_win = crate::qwen35_dsp::HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES;
        assert_eq!(legacy_win, 1536 * 1024 * 1024);
        let env = Qwen35BudgetEnv {
            mem_avail: Some(12 * 1024 * 1024 * 1024),
            mem_total: Some(12 * 1024 * 1024 * 1024),
            margin_bytes: mem_guard::DEFAULT_MEM_MARGIN_BYTES,
            explicit_cache_bytes: None,
            pinned_ceiling_env_mb: None,
            large_pct_override: None,
            speculative_wanted: true,
            va_reserve_override_mb: None,
            clamp_explicit_to_ceiling: true,
        };
        let plan = plan_qwen35_moe_cache_with_window(
            &cfg,
            moe,
            &names,
            max_exp,
            static_mapped,
            static_mapped,
            env,
            legacy_win,
        );
        let total = static_mapped + plan.planned_cache_bytes + (plan.va_reserve_bytes as u64);
        assert!(
            total <= legacy_win,
            "total={total} exceeds legacy window={legacy_win}"
        );
        let v75_plan = plan_qwen35_moe_cache_with(
            &cfg,
            moe,
            &names,
            max_exp,
            static_mapped,
            static_mapped,
            env,
        );
        assert!(plan.planned_cache_bytes < v75_plan.planned_cache_bytes);
    }

    #[test]
    fn minicpm5_budget_shrinks_with_free_mem_and_matches_va_reserved_allocation() {
        let cfg = minicpm5_test_cfg();
        let moe = cfg.moe.as_ref().unwrap();
        let names = synthetic_mixed_minicpm5_expert_names(40);
        let max_exp = ExpertDType::Q3G32.record_bytes(2048, 512);
        let static_mapped: u64 = 755 * 1024 * 1024;
        let gib = 1024u64 * 1024 * 1024;
        let mem_total_12gb = 12 * gib;

        let mut prev_planned = 0u64;
        for &free_tenths in &[33u64, 39, 45, 55, 70] {
            let avail = (free_tenths * gib) / 10;
            let env = Qwen35BudgetEnv {
                mem_avail: Some(avail),
                mem_total: Some(mem_total_12gb),
                margin_bytes: mem_guard::DEFAULT_MEM_MARGIN_BYTES,
                explicit_cache_bytes: None,
                pinned_ceiling_env_mb: None,
                large_pct_override: None,
                speculative_wanted: true,
                va_reserve_override_mb: None,
                clamp_explicit_to_ceiling: true,
            };
            let plan = plan_qwen35_moe_cache_with(
                &cfg,
                moe,
                &names,
                max_exp,
                static_mapped,
                static_mapped,
                env,
            );
            assert_eq!(plan.va_reserve_bytes, 64 * 1024 * 1024);
            let total_planned = static_mapped + plan.planned_cache_bytes;
            assert!(
                total_planned + (plan.va_reserve_bytes as u64) <= HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
                "free={free_tenths}/10 GiB: planned + reserve exceeds 32-bit DSP VA window"
            );
            assert!(
                total_planned >= prev_planned,
                "planned bytes must be monotonic with free memory"
            );
            prev_planned = total_planned;

            if let Qwen35MoeCacheGeometry::TwoPool {
                plan: tp,
                hard_floor,
                ..
            } = &plan.geometry
            {
                let mut va = FakeDspVaWindow {
                    cap_bytes: (HEXAGON_MAX_MAPPED_RPCMEM_BYTES - static_mapped) as usize,
                    used_bytes: 0,
                };
                let mapped = allocate_two_pool_slabs_with_va_reserve(
                    &mut va,
                    *tp,
                    *hard_floor,
                    plan.va_reserve_bytes,
                )
                .expect("two-pool allocation must succeed with VA reserve");
                let actual_bytes: usize = mapped[0]
                    .iter()
                    .chain(mapped[1].iter())
                    .map(|&(b, _)| b)
                    .sum();
                assert_eq!(
                    actual_bytes as u64, plan.planned_cache_bytes,
                    "free={free_tenths}/10 GiB: actual pinned cache bytes must match planned exactly"
                );
                let verify_guard = va
                    .map_region(plan.va_reserve_bytes, false)
                    .expect("64 MiB verify VA reserve must remain free after cache mapping");
                va.unmap_region(verify_guard);
            } else {
                panic!("expected two-pool geometry for mixed pack");
            }
        }
    }

    #[test]
    fn two_pool_max_prefill_batch_clamps_both_classes() {
        let cfg = minicpm5_test_cfg();
        let moe = cfg.moe.as_ref().unwrap();
        assert_eq!(
            compute_q35_moe_max_prefill_batch_two_pool(&cfg, moe, [600, 80], [120, 40], 32),
            32
        );
        assert_eq!(
            compute_q35_moe_max_prefill_batch_two_pool(&cfg, moe, [600, 80], [160, 160], 32),
            4
        );
        let names = synthetic_mixed_minicpm5_expert_names(8);
        let items: Vec<StepExpertItem> = (0..16)
            .map(|k| StepExpertItem {
                dsp_va: 0x1000_0000 + (k as u32) * 0x20_0000,
                weight: 0.2,
                slot_k: k as u8,
                dtype: Some(if k % 2 == 0 {
                    ExpertDType::Q2G64
                } else {
                    ExpertDType::Q3G32
                }),
            })
            .collect();
        let step = build_qwen35_moe_step_desc(&names[0], 2048, 512, 16, &items);
        assert_eq!(step.top_k, 16);
        assert_eq!(step.total_top_k, 16);
        assert_eq!(step.gate_is_q4k, 5);
        assert_eq!(step.exps_had_log2, 6);
        for k in 0..16u32 {
            let dt = (step.up_is_q4k >> (2 * k)) & 3;
            assert_eq!(dt, if k % 2 == 0 { 0 } else { 2 });
        }
        let _ = Qwen4RouteOut::default();
    }

    #[cfg(unix)]
    #[test]
    fn minicpm5_fitq_inspect_descs_and_cache_payload_offset() {
        use aegon_core::fitq::{
            FitqMatrixPackInput, fitq_code_by_name, pack_fitq_expert_record_from_parts,
        };
        use aegon_core::format::{
            AegonWriter, ArchId, DType, TENSOR_FLAG_EXPERT_ALIGN_4K, encode_fitq_layer_dir,
        };

        let make_sign_words = |len: usize, seed: &mut u64| -> Vec<u32> {
            (0..len.div_ceil(32))
                .map(|_| {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (*seed >> 32) as u32
                })
                .collect()
        };
        let make_rec = |hs: usize,
                        inter: usize,
                        gu_code: &str,
                        dn_code: &str,
                        shared_signs: Option<&[u32]>,
                        seed: &mut u64|
         -> Vec<u8> {
            let gen_part = |rows: usize, cols: usize, cname: &str, in_s: Option<&[u32]>, seed: &mut u64| {
                let spec = fitq_code_by_name(cname).unwrap();
                let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
                let mut raw = Vec::with_capacity(nw * 4);
                for _ in 0..nw {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    raw.extend_from_slice(&((*seed >> 32) as u32).to_le_bytes());
                }
                let sr: Vec<f32> = (0..rows)
                    .map(|i| 0.005 + (i % 7) as f32 * 0.0007)
                    .collect();
                let own_in = if in_s.is_none() {
                    Some(make_sign_words(cols, seed))
                } else {
                    None
                };
                let os = make_sign_words(rows, seed);
                (spec.id, raw, sr, os, in_s.map(|s| s.to_vec()).or(own_in))
            };
            let (gu_id, gu_raw, gu_sr, gu_os, gu_is) =
                gen_part(2 * inter, hs, gu_code, shared_signs, seed);
            let (dn_id, dn_raw, dn_sr, dn_os, dn_is) =
                gen_part(hs, inter, dn_code, None, seed);
            pack_fitq_expert_record_from_parts(
                hs,
                inter,
                &FitqMatrixPackInput {
                    code_id: gu_id,
                    rot_in: 128,
                    rot_out: 128,
                    unit: 0.0625,
                    streams_or_u8: &gu_raw,
                    s_row: &gu_sr,
                    out_signs_words: Some(&gu_os),
                    in_signs_words: gu_is.as_deref(),
                },
                &FitqMatrixPackInput {
                    code_id: dn_id,
                    rot_in: 128,
                    rot_out: 128,
                    unit: 0.0625,
                    streams_or_u8: &dn_raw,
                    s_row: &dn_sr,
                    out_signs_words: Some(&dn_os),
                    in_signs_words: dn_is.as_deref(),
                },
            )
            .unwrap()
            .0
        };

        let hs = 512usize;
        let inter = 512usize;
        let n_exp = 16usize;
        let codes = ["fq1p5", "fq2", "fq2p5", "fq3", "fq3p5", "fq4"];
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_minicpm5_fitq_inspect_{}.aegon",
            std::process::id()
        ));
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let shared_signs = make_sign_words(hs, &mut seed);
        let mut wr = AegonWriter::create(&tmp_path, ArchId::GqaDense, b"{}", b"").unwrap();
        wr.add_tensor("blk.0.attn_norm.weight", DType::F32, &[4], &[0u8; 16])
            .unwrap();

        let mut expected_lens = vec![Vec::new(); 3];
        for l in 1..3 {
            let mut blobs = Vec::with_capacity(n_exp);
            let mut dir_entries = Vec::with_capacity(n_exp);
            let dir_raw = aegon_core::format::FITQ_LAYER_DIR_HEADER_BYTES
                + n_exp * aegon_core::format::FITQ_LAYER_DIR_ENTRY_BYTES;
            let mut cur_off = align_up(dir_raw as u64, 4096);
            for e in 0..n_exp {
                let gu_c = codes[(e + l) % codes.len()];
                let dn_c = codes[(e * 2 + l) % codes.len()];
                let s = if l == 1 {
                    Some(shared_signs.as_slice())
                } else {
                    None
                };
                let rec = make_rec(hs, inter, gu_c, dn_c, s, &mut seed);
                let plen = rec.len();
                let padded = align_up(plen as u64, 4096) as usize;
                expected_lens[l].push(plen);
                dir_entries.push((cur_off, plen as u32, padded as u32));
                cur_off += padded as u64;
                blobs.push((rec, padded));
            }
            let dir_buf = encode_fitq_layer_dir(&dir_entries);
            let mut tdata = Vec::with_capacity(cur_off as usize);
            tdata.extend_from_slice(&dir_buf);
            for (rec, padded) in blobs {
                let plen = rec.len();
                tdata.extend_from_slice(&rec);
                tdata.resize(tdata.len() + (padded - plen), 0);
            }
            wr.add_tensor_with_flags(
                &format!("blk.{l}.exps_fitq"),
                DType::Fitq,
                &[tdata.len() as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &tdata,
            )
            .unwrap();
        }
        wr.finish().unwrap();

        let ws = WeightSource::open(&tmp_path).unwrap();
        let mut cfg = minicpm5_test_cfg();
        cfg.hidden_size = hs;
        cfg.num_hidden_layers = 3;
        cfg.moe = Some(MoeFfnConfig {
            num_experts: n_exp,
            top_k: 12,
            expert_intermediate: inter,
            shared_intermediate: 512,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        });
        let moe = cfg.moe.as_ref().unwrap();
        let en1 = inspect_qwen35_moe_layer_experts(&ws, &cfg, moe, 1).unwrap();
        let en2 = inspect_qwen35_moe_layer_experts(&ws, &cfg, moe, 2).unwrap();
        assert!(en1.is_fitq && en1.fitq_shared_gu_in);
        assert!(en2.is_fitq && !en2.fitq_shared_gu_in);
        assert_eq!(en1.exp_fmt, Q4_EXP_MODE_FITQ);
        assert_eq!(en1.fitq_payload_bytes.as_deref(), Some(expected_lens[1].as_slice()));
        assert_eq!(en2.fitq_payload_bytes.as_deref(), Some(expected_lens[2].as_slice()));
        assert!(analyze_qwen35_expert_size_classes(&cfg, moe, &[en1, en2]).is_none());

        let en1 = inspect_qwen35_moe_layer_experts(&ws, &cfg, moe, 1).unwrap();
        let en2 = inspect_qwen35_moe_layer_experts(&ws, &cfg, moe, 2).unwrap();
        for &tk in &[12usize, 16usize] {
            let items: Vec<StepExpertItem> = (0..tk)
                .map(|k| StepExpertItem {
                    dsp_va: 0x2000_0000 + (k as u32) * 0x10_0000,
                    weight: 0.1,
                    slot_k: k as u8,
                    dtype: None,
                })
                .collect();
            let sd = build_qwen35_moe_step_desc(&en1, hs, inter, tk, &items);
            assert_eq!(sd.gate_is_q4k, Q4_EXP_MODE_FITQ);
            assert_eq!(sd.top_k, tk as u32);
            assert_eq!(sd.total_top_k, tk as u32);
            assert_eq!(sd.exps_had_log2, 0);
            let pd1 = build_qwen35_prefill_moe_desc(&en1, 4, hs, inter, tk, 3, 1);
            assert_ne!(pd1.flags & crate::qwen4_moe_dsp::Q4P_FLAG_FITQ, 0);
            assert_ne!(pd1.flags & crate::qwen4_moe_dsp::Q4P_FLAG_FITQ_SHARED_GU, 0);
            assert_eq!(pd1.top_k, tk as u32);
            let pd2 = build_qwen35_prefill_moe_desc(&en2, 4, hs, inter, tk, 3, 1);
            assert_ne!(pd2.flags & crate::qwen4_moe_dsp::Q4P_FLAG_FITQ, 0);
            assert_eq!(pd2.flags & crate::qwen4_moe_dsp::Q4P_FLAG_FITQ_SHARED_GU, 0);
        }

        let max_exp = en1.max_payload_bytes().max(en2.max_payload_bytes());
        let env = Qwen35BudgetEnv {
            mem_avail: Some(8 * 1024 * 1024 * 1024),
            mem_total: Some(12 * 1024 * 1024 * 1024),
            margin_bytes: mem_guard::DEFAULT_MEM_MARGIN_BYTES,
            explicit_cache_bytes: None,
            pinned_ceiling_env_mb: None,
            large_pct_override: None,
            speculative_wanted: true,
            va_reserve_override_mb: None,
            clamp_explicit_to_ceiling: true,
        };
        let plan = plan_qwen35_moe_cache_with_window(
            &cfg,
            moe,
            &[en1, en2],
            max_exp,
            64 * 1024 * 1024,
            64 * 1024 * 1024,
            env,
            HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
        );
        assert!(plan.all_aegon);
        assert!(matches!(plan.geometry, Qwen35MoeCacheGeometry::SinglePool { .. }));
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn minicpm5_15b_fitq_tiers_budget_across_v75_v68_and_phone_ram() {
        let cfg = minicpm5_test_cfg();
        let moe = cfg.moe.as_ref().unwrap();
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let tiers: [(&str, usize, u64); 3] = [
            ("S_4.3GB", 830 * 1024, 755 * mib),
            ("M_5.3GB", 1070 * 1024, 755 * mib),
            ("L_6.9GB", 1450 * 1024, 755 * mib),
        ];
        let v75_moe_win = crate::qwen35_dsp::hexagon_window_bytes_for_arch(true, Some(0x75));
        let v68_win = crate::qwen35_dsp::hexagon_window_bytes_for_arch(true, Some(0x68));
        assert_eq!(v75_moe_win, HEXAGON_MAX_MAPPED_RPCMEM_BYTES);
        assert_eq!(crate::qwen35_dsp::HEXAGON_DENSE_MAPPED_RPCMEM_BYTES, 3084 * mib);
        assert_eq!(v68_win, 1536 * mib);

        let lm_head_bytes = 150 * mib;
        let ram_profiles: [(u64, u64); 4] = [
            (6 * gib, 3 * gib),
            (8 * gib, 4 * gib),
            (12 * gib, 7 * gib),
            (16 * gib, 10 * gib),
        ];
        for (tier_name, rec_bytes, static_with_lm) in tiers {
            let names: Vec<ExpertNames> = (0..27)
                .map(|_| ExpertNames {
                    is_aegon_q2g32: false,
                    is_aegon_q2g64: false,
                    is_aegon_3d: false,
                    is_fitq: true,
                    fitq_shared_gu_in: true,
                    fitq_payload_bytes: Some(vec![rec_bytes; 160]),
                    aegon_homo_dtype: None,
                    aegon_mixed_dtypes: None,
                    exp_fmt: Q4_EXP_MODE_FITQ,
                    down_fmt: Q4_EXP_MODE_FITQ,
                    hs: 2048,
                    inter: 512,
                    exps_had_log2: 0,
                    gate: String::new(),
                    up: String::new(),
                    down: String::new(),
                    gate_is_q4k: false,
                    up_is_q4k: false,
                    down_is_q4k: false,
                    gate_bytes: 0,
                    up_bytes: 0,
                    down_bytes: 0,
                })
                .collect();
            let (_, stride, min_cache, _) =
                crate::qwen35_dsp::qwen35_moe_min_cache_bytes(&cfg, moe, rec_bytes);
            assert_eq!(stride, HexagonExpertCache::slot_stride_for(rec_bytes) as u64);
            let va_reserve = 64 * mib;
            for &(mem_total, mem_avail) in &ram_profiles {
                let env = Qwen35BudgetEnv {
                    mem_avail: Some(mem_avail),
                    mem_total: Some(mem_total),
                    margin_bytes: mem_guard::DEFAULT_MEM_MARGIN_BYTES,
                    explicit_cache_bytes: None,
                    pinned_ceiling_env_mb: None,
                    large_pct_override: None,
                    speculative_wanted: true,
                    va_reserve_override_mb: None,
                    clamp_explicit_to_ceiling: true,
                };
                let p75 = plan_qwen35_moe_cache_with_window(
                    &cfg,
                    moe,
                    &names,
                    rec_bytes,
                    static_with_lm,
                    static_with_lm,
                    env,
                    v75_moe_win,
                );
                assert!(
                    static_with_lm + p75.planned_cache_bytes + p75.va_reserve_bytes as u64
                        <= v75_moe_win,
                    "{tier_name} v75 {}GB overflow",
                    mem_total / gib
                );
                assert!(matches!(p75.geometry, Qwen35MoeCacheGeometry::SinglePool { .. }));
                let slots_75 = match p75.geometry {
                    Qwen35MoeCacheGeometry::SinglePool { target_slots, .. } => target_slots,
                    _ => unreachable!(),
                };
                assert!(slots_75 >= 32, "{tier_name} v75 {}GB slots={slots_75}", mem_total / gib);

                let use_dsp_lm_68 = crate::qwen35_dsp::qwen35_moe_should_use_dsp_lm_head(
                    static_with_lm - lm_head_bytes,
                    lm_head_bytes,
                    min_cache,
                    va_reserve,
                    v68_win,
                );
                let static_68 = if use_dsp_lm_68 {
                    static_with_lm
                } else {
                    static_with_lm - lm_head_bytes
                };
                let p68 = plan_qwen35_moe_cache_with_window(
                    &cfg,
                    moe,
                    &names,
                    rec_bytes,
                    static_68,
                    static_68,
                    env,
                    v68_win,
                );
                assert!(
                    static_68 + p68.planned_cache_bytes + p68.va_reserve_bytes as u64 <= v68_win,
                    "{tier_name} v68 {}GB overflow",
                    mem_total / gib
                );
                let slots_68 = match p68.geometry {
                    Qwen35MoeCacheGeometry::SinglePool { target_slots, .. } => target_slots,
                    _ => unreachable!(),
                };
                assert!(slots_68 >= 32, "{tier_name} v68 {}GB slots={slots_68}", mem_total / gib);
                assert!(slots_68 <= slots_75);
            }
        }
    }

    #[test]
    fn minicpm5_two_pool_page_cache_t2_byte_exact_and_mincore_fallback() {
        let _backend = aegon_core::moe_ram_tier::ScopedRamTierBackendOverride::new(
            aegon_core::moe_ram_tier::RamTierBackend::PageCache,
        );
        use aegon_core::format::{AegonWriter, ArchId, DType, TENSOR_FLAG_EXPERT_ALIGN_4K};
        use aegon_core::moe_cache::{ExpertKey, SlotDecision};
        use aegon_core::moe_ram_tier::{
            MincoreProbeStatus, MoeRamTier, PageCacheSpec, RamTierConfig,
            ScopedMincoreProbeOverride,
        };
        use crate::qwen4_moe_dsp::{MissJob, MissSrc, run_miss_jobs_dio};
        use std::alloc::{Layout, alloc, dealloc};

        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_minicpm5_pc_t2_{}.aegon",
            std::process::id()
        ));
        let hs = 512usize;
        let inter = 512usize;
        let num_layers = 3usize;
        let first_moe = 1usize;
        let n_experts = 8usize;
        let q2_rec = ExpertDType::Q2G64.record_bytes(hs, inter);
        let q3_rec = ExpertDType::Q3G32.record_bytes(hs, inter);
        let q2_s4k = q2_rec.next_multiple_of(4096);
        let q3_s4k = q3_rec.next_multiple_of(4096);

        let mut expected_blobs: Vec<Vec<u8>> = vec![Vec::new(); num_layers * n_experts];
        let mut wr = AegonWriter::create(&tmp_path, ArchId::GqaDense, b"{}", b"").unwrap();
        wr.add_tensor("blk.0.attn_norm.weight", DType::F32, &[4], &[0u8; 16])
            .unwrap();
        for l in first_moe..num_layers {
            let mut q2_blob = vec![0u8; 4 * q2_s4k];
            let mut q3_blob = vec![0u8; 4 * q3_s4k];
            let mut map_bytes = Vec::with_capacity(n_experts * 2);
            let mut q2_i = 0usize;
            let mut q3_i = 0usize;
            for e in 0..n_experts {
                let is_q3 = e % 2 == 1;
                if is_q3 {
                    let b0 = q3_i * q3_s4k;
                    let mut pat = vec![0u8; q3_rec];
                    for (k, b) in pat.iter_mut().enumerate() {
                        *b = (((l + 1) * 41 + (e + 1) * 73) ^ (k * 19)) as u8;
                    }
                    q3_blob[b0..b0 + q3_rec].copy_from_slice(&pat);
                    expected_blobs[l * n_experts + e] = pat;
                    let code: u16 = ((ExpertDType::Q3G32.fmt_id() as u16) << 14) | (q3_i as u16);
                    map_bytes.extend_from_slice(&code.to_le_bytes());
                    q3_i += 1;
                } else {
                    let b0 = q2_i * q2_s4k;
                    let mut pat = vec![0u8; q2_rec];
                    for (k, b) in pat.iter_mut().enumerate() {
                        *b = (((l + 1) * 29 + (e + 1) * 61) ^ (k * 13)) as u8;
                    }
                    q2_blob[b0..b0 + q2_rec].copy_from_slice(&pat);
                    expected_blobs[l * n_experts + e] = pat;
                    let code: u16 = ((ExpertDType::Q2G64.fmt_id() as u16) << 14) | (q2_i as u16);
                    map_bytes.extend_from_slice(&code.to_le_bytes());
                    q2_i += 1;
                }
            }
            wr.add_tensor_with_flags(
                &format!("blk.{l}.{}", ExpertDType::Q2G64.tensor_suffix()),
                ExpertDType::Q2G64.dtype(),
                &[4, q2_s4k as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &q2_blob,
            )
            .unwrap();
            wr.add_tensor_with_flags(
                &format!("blk.{l}.{}", ExpertDType::Q3G32.tensor_suffix()),
                ExpertDType::Q3G32.dtype(),
                &[4, q3_s4k as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &q3_blob,
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.exps_map"),
                DType::U16,
                &[n_experts as u64],
                &map_bytes,
            )
            .unwrap();
        }
        wr.finish().unwrap();
        std::fs::File::open(&tmp_path).unwrap().sync_all().unwrap();

        let ws = WeightSource::open(&tmp_path).unwrap();
        let dtypes_per_layer: Vec<ExpertDType> = (0..n_experts)
            .map(|e| if e % 2 == 1 { ExpertDType::Q3G32 } else { ExpertDType::Q2G64 })
            .collect();
        let make_en = || ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: false,
            is_aegon_3d: false,
            is_fitq: false,
            fitq_shared_gu_in: false,
            fitq_payload_bytes: None,
            aegon_homo_dtype: None,
            aegon_mixed_dtypes: Some(dtypes_per_layer.clone()),
            exp_fmt: 5,
            down_fmt: 5,
            hs,
            inter,
            exps_had_log2: 0,
            gate: String::new(),
            up: String::new(),
            down: String::new(),
            gate_bytes: 0,
            up_bytes: 0,
            down_bytes: 0,
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
        };
        let expert_names = vec![make_en(), make_en()];
        let t2_strides = [q2_s4k, q3_s4k];

        let df_raw = open_direct_expert_file_for_weights(&ws).unwrap();
        if let Some(ref d) = df_raw {
            let file_len = std::fs::metadata(&tmp_path).unwrap().len() as usize;
            d.advise_dontneed(0, file_len);
        }
        let (sel_df, sel_t2, status_ok) = HexagonExpertCache::select_io_and_ram_tier_two_class(
            &ws,
            num_layers,
            n_experts,
            &expert_names,
            2,
            q2_s4k + q3_s4k,
            t2_strides,
            [7, 7],
            df_raw,
        );
        assert_eq!(status_ok, MincoreProbeStatus::Ok);
        let df = sel_df.expect("buffered DirectExpertFile active");
        assert!(df.is_using_buffered());
        let selected_t2 = sel_t2.expect("PageCache T2 active for MiniCPM5");
        assert!(selected_t2.is_page_cache());
        drop(selected_t2);

        {
            let _deny = ScopedMincoreProbeOverride::new(false);
            let df_fb = open_direct_expert_file_for_weights(&ws).unwrap();
            let had_direct = df_fb.as_ref().is_some_and(|d| d.has_direct());
            let (fb_df, fb_t2, status_fb) = HexagonExpertCache::select_io_and_ram_tier_two_class(
                &ws,
                num_layers,
                n_experts,
                &expert_names,
                2,
                q2_s4k + q3_s4k,
                t2_strides,
                [7, 7],
                df_fb,
            );
            assert_eq!(status_fb, MincoreProbeStatus::Unsupported);
            if had_direct {
                assert!(fb_df.as_ref().is_some_and(|d| d.has_direct()));
                assert!(fb_t2.as_ref().is_some_and(|t| !t.is_page_cache()));
            }
        }

        let spec = PageCacheSpec::from_weights(&ws, num_layers, n_experts).unwrap();
        let mut t2_cfg = RamTierConfig::new(num_layers, n_experts, q3_s4k, (12 * q3_s4k) as u64);
        t2_cfg.reserve_bytes = 0;
        t2_cfg.register_global = false;
        let t2 = MoeRamTier::new_page_cache(t2_cfg, spec).unwrap();

        let s0 = HexagonExpertCache::slot_stride_for(q2_rec);
        let s1 = HexagonExpertCache::slot_stride_for(q3_rec);
        let lay0 = Layout::from_size_align(s0, 4096).unwrap();
        let lay1 = Layout::from_size_align(s1, 4096).unwrap();
        // SAFETY: non-zero 4096-aligned layouts, freed before test returns.
        let p0 = unsafe { alloc(lay0) };
        // SAFETY: non-zero 4096-aligned layouts, freed before test returns.
        let p1 = unsafe { alloc(lay1) };
        let storage = vec![
            ExpertSlotStorage {
                slab_idx: 0,
                offset: 0,
                stride: s0,
                ptr: p0,
                dsp_va: 0x4000_0000,
            },
            ExpertSlotStorage {
                slab_idx: 1,
                offset: 0,
                stride: s1,
                ptr: p1,
                dsp_va: 0x4100_0000,
            },
        ];
        let mut key_classes = vec![0u8; num_layers * n_experts];
        for l in first_moe..num_layers {
            for e in 0..n_experts {
                key_classes[l * n_experts + e] = u8::from(e % 2 == 1);
            }
        }
        let mut eng = HexagonCacheEngine::new_two_pool(
            num_layers,
            n_experts,
            2,
            [1, 1],
            key_classes,
            s1,
            1,
            Some(df.clone()),
            Some(Arc::clone(&t2)),
            vec![0, q3_rec, q3_rec],
        );
        eng.set_mixed_expert_payloads_offset(hs, inter, first_moe, num_layers, &expert_names);

        let load_pair = |eng: &mut HexagonCacheEngine, layer: usize, pair: [u32; 2]| {
            let mut decs = [SlotDecision::Hit(0); 2];
            eng.plan_single_with_retry(&storage, layer, &pair, &mut decs).unwrap();
            let mut filled = [false; 2];
            let misses: Vec<_> = decs
                .iter()
                .enumerate()
                .filter_map(|(i, d)| match *d {
                    SlotDecision::Miss(slot) => Some((i, slot, pair[i])),
                    _ => None,
                })
                .collect();
            if !misses.is_empty() {
                let evs = eng.cache.last_evictions();
                eng.resolve_misses_against_t2(&storage, layer, q3_rec, &misses, evs, &mut filled);
            }
            let mut jobs = Vec::new();
            for (i, d) in decs.iter().enumerate() {
                if let SlotDecision::Miss(slot) = *d
                    && !filled[i]
                {
                    let (_, loc, _) = ws.expert_io_location(layer, pair[i] as usize).unwrap();
                    jobs.push(MissJob {
                        dst_addr: storage[slot].ptr as usize,
                        slot_stride: storage[slot].stride,
                        src: MissSrc::AegonDirect {
                            file: df.clone(),
                            offset: loc.file_offset,
                            payload_len: loc.payload_len,
                            padded_len: loc.padded_len,
                        },
                    });
                }
            }
            run_miss_jobs_dio(&jobs, &expert_names[layer - first_moe], s1, eng.direct_pool())
                .unwrap();
            for (i, d) in decs.iter().enumerate() {
                let slot = d.slot();
                let exp = &expected_blobs[layer * n_experts + pair[i] as usize];
                // SAFETY: `storage[slot].ptr` is valid for `storage[slot].stride` bytes.
                let got = unsafe { std::slice::from_raw_parts(storage[slot].ptr, storage[slot].stride) };
                assert_eq!(&got[..exp.len()], exp.as_slice());
                assert!(got[exp.len()..exp.len() + 128].iter().all(|&b| b == 0));
            }
        };

        load_pair(&mut eng, 1, [0, 1]);
        assert_eq!(df.stats().buffered_reads, 2);

        load_pair(&mut eng, 1, [2, 3]);
        assert_eq!(df.stats().buffered_reads, 4);
        assert!(t2.contains(ExpertKey::new(1, 0)));
        assert!(t2.contains(ExpertKey::new(1, 1)));

        load_pair(&mut eng, 1, [0, 1]);
        assert_eq!(df.stats().buffered_reads, 4);
        assert_eq!(t2.stats().hits, 2);
        assert!(t2.contains(ExpertKey::new(1, 2)));
        assert!(t2.contains(ExpertKey::new(1, 3)));

        let freed = t2.trim_all();
        assert_eq!(freed, (q2_s4k + q3_s4k) as u64);
        assert!(!t2.is_page_in_core(ExpertKey::new(1, 2)));
        assert!(!t2.is_page_in_core(ExpertKey::new(1, 3)));

        eng.drain_prefetches();
        drop(eng);
        drop(t2);
        // SAFETY: `p0` and `p1` were allocated with `lay0` and `lay1`.
        unsafe {
            dealloc(p0, lay0);
            dealloc(p1, lay1);
        }
        drop(ws);
        let _ = std::fs::remove_file(&tmp_path);
    }
}
