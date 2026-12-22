//! GqaDense-MoE (MiniCPM5-15B) `.aegon` 2D expert support for Hexagon v75:
//! - Layer expert inspection for homogeneous (`Q2_G64`/`Q2_G32`/`Q3_G32`) and mixed (`exps_map`)
//!   4 KiB-aligned `.aegon` packs with per-layer Hadamard rotation (`had_log2 = 6`), while keeping
//!   old 3D `ffn_{gate,up,down}_exps.weight` packs unchanged.
//! - Two-size-class expert cache pools (`TwoPoolExpertCache`), 4 KiB `O_DIRECT` bounce reads,
//!   reclaimable `MoeRamTier` (T2), and L+1 prefetch via `HexagonExpertCache`.
//! - Single-source-of-truth cache + 32-bit CDSP VA reserve (`737e722`) planner shared between
//!   `planned_qwen35_hexagon_bytes` and `Qwen35HexagonSession` so planned pinned bytes match
//!   what load + session really pins.

use std::sync::Arc;

use aegon_core::config::{MoeFfnConfig, Qwen35Config};
use aegon_core::format::{DType, ExpertDType, align_up};
use aegon_core::mem_guard;
use aegon_core::moe_cache::{
    TwoPoolBudgetPlan, TwoPoolClassInfo, pinned_ceiling_bytes, plan_two_pool_budget,
    read_q3_pool_pct_env, read_system_memory,
};
use aegon_core::moe_prefetch::open_direct_expert_file_for_weights;
use aegon_core::moe_ram_tier::MoeRamTier;
use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};
use aegon_core::weights::WeightSource;

use crate::fastrpc::FastRpc;
use crate::qwen35_dsp::{
    HEXAGON_MAX_MAPPED_RPCMEM_BYTES, compute_q35_moe_max_prefill_batch,
    max_verify_batch_for_config, q35_moe_batch_fits_l2,
};
use crate::qwen4_moe_dsp::{
    EXPERT_CACHE_SLAB_BYTES, EXP_FMT_Q3_STRIPE, EXP_FMT_Q4_STRIPE, ExpertNames,
    ExpertSlotStorage, FastRpcSlabMapper, HexagonCacheEngine, HexagonExpertCache, MoeExpertStore,
    PREFETCH_POOL_WORKERS, Q4_PREFILL_MAX_B, Q4P_FLAG_EXP_DN_Q4_STRIPE, Q4P_FLAG_EXP_Q3_STRIPE,
    Q4P_FLAG_EXP_Q4_STRIPE, Qwen4LayerDesc, Qwen4MoeStepDesc, Qwen4PrefillDesc, Qwen4RpcSlab,
    StepExpertItem, TwoPoolMeta, allocate_slabs_with_va_reserve,
    allocate_two_pool_slabs_with_va_reserve, build_moe_step_desc, build_prefill_moe_desc,
    expert_dtype_label, plan_expert_cache_slabs_for_va,
};
use crate::validate_had_log2;

const LEGACY_3D_RUNTIME_VA_HEADROOM: u64 = 16 * 1024 * 1024;

/// Whether speculative decoding VA headroom should be reserved for `Qwen35` MoE sessions.
/// Defaults to `true` unless `AEGON_SPECULATIVE=0` / `false`, matching Qwen4 MoE.
#[inline]
pub(crate) fn qwen35_speculative_wanted() -> bool {
    std::env::var("AEGON_SPECULATIVE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Pure 32-bit CDSP dynamic VA headroom reserve (`737e722`) for `Qwen35` MoE sessions so
/// dynamic FastRPC `RemoteArg` mappings (Method 3 single-token logits, Method 16 batched
/// prefill, and Method 10 speculative verify `logits_batch` + `verify_norm`) never exhaust
/// 32-bit CDSP VA.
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

/// Inspect one GqaDense-MoE layer's routed experts, supporting both:
/// 1. New `.aegon` 2D expert records (`blk.L.exps_q2g64` / `exps_q2g32` / `exps_q3g32`, optional
///    `blk.L.exps_map`, optional `had_log2` rotation).
/// 2. Legacy 3D tensors (`blk.L.ffn_{gate,up,down}_exps.weight`, unrotated `Q3_G32`/`Q4_G32`).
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
        if hs % 512 != 0 {
            return Err(format!(
                "Hexagon .aegon MoE experts require hidden_size % 512 == 0, got {hs}"
            ));
        }
        if exp_inter == 0 || exp_inter > 1024 || exp_inter % 512 != 0 {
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
                    if cols % 512 != 0 {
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

/// Inspect GqaDense-MoE `expert_names` (indexed by `layer - moe.first_moe_layer`) and return
/// two-pool metadata if, and ONLY if, all MoE layers use `.aegon` 2D experts and there are
/// **exactly two** distinct aligned slot strides across the model.
///
/// `key_classes` is indexed by global `layer * moe.num_experts + eid` over `0..cfg.num_hidden_layers`
/// (with unused `0` entries for dense layers `0..moe.first_moe_layer`), matching `ExpertKey`.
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

/// Two-pool counterpart to [`compute_q35_moe_max_prefill_batch`]: clamps batch `B` so **both**
/// size-class pools satisfy `min(B * top_k, max_layer_experts[c]) + 16 <= pool_caps[c]` and L2 fits.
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

/// Build `Qwen4MoeStepDesc` for single-token decode (Methods 9/14/15/27), supporting both
/// `.aegon` 2D layers (homogeneous or mixed Q2_G64/Q2_G32/Q3_G32 with Hadamard rotation) and
/// legacy 3D striped Q3_G32/Q4_G32 layers.
pub(crate) fn build_qwen35_moe_step_desc(
    en: &ExpertNames,
    hs: usize,
    inter: usize,
    total_top_k: usize,
    items: &[StepExpertItem],
) -> Qwen4MoeStepDesc {
    if en.is_aegon() {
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

/// Build `Qwen4PrefillDesc` (op_code = 1) for Method 16 batched prefill / speculative verify,
/// supporting both `.aegon` 2D layers and legacy 3D striped layers.
pub(crate) fn build_qwen35_prefill_moe_desc(
    en: &ExpertNames,
    batch: usize,
    hs: usize,
    inter: usize,
    top_k: usize,
    n_groups: usize,
    extra_flags: u32,
) -> Qwen4PrefillDesc {
    if en.is_aegon() {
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

/// Complete, pure cache plan shared by `planned_qwen35_hexagon_bytes` and
/// `Qwen35MoeSessionState::new`.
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

/// Pure single-source-of-truth planner for `Qwen35` MoE expert cache budgets.
///
/// - For `.aegon` 2D packs: enforces the 32-bit CDSP VA window minus dynamic VA reserve
///   (`737e722`), the Qwen4 pinned-memory ceiling (`min(device_cap, MemAvailable - 2.5 GiB)`
///   minus `static_mapped_bytes`), `mem_guard::clamp_moe_cache_budget`, and two-size-class
///   pool partitioning when the pack has exactly two distinct expert slot strides.
/// - For legacy 3D packs: preserves the exact pre-existing single-pool formula unchanged.
pub(crate) fn plan_qwen35_moe_cache_with(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    expert_names: &[ExpertNames],
    max_expert_bytes: usize,
    static_mapped_bytes: u64,
    unalloc_static_for_mem_guard: u64,
    env: Qwen35BudgetEnv,
) -> Qwen35MoeCachePlan {
    let first_moe = moe.first_moe_layer.min(cfg.num_hidden_layers);
    let n_moe_layers = cfg.num_hidden_layers.saturating_sub(first_moe);
    let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);
    let all_aegon = !expert_names.is_empty() && expert_names.iter().all(|en| en.is_aegon());
    let max_verify_b = max_verify_batch_for_config(cfg);

    if !all_aegon {
        // Legacy 3D pack path: preserve pre-existing calculation verbatim.
        let slot_stride = align_up((max_expert_bytes + 128) as u64, 4096);
        let floor_slots = (moe.top_k * 2).max(32).min(total_model_experts.max(1));
        let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride);
        let max_model_bytes = (total_model_experts as u64).saturating_mul(slot_stride);
        let free_va = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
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
    let free_va = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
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
                .filter(|&req| req > clamped.budget_bytes && clamped.budget_bytes < req)
                .map(|req| (req, clamped.budget_bytes))
        });

        let budget_usize = (clamped.budget_bytes as usize).min(usize::MAX);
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

    // Uniform `.aegon` 2D pack (1 size class, e.g. all Q2_G64 or all Q3_G32):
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

/// Allocate and map `HexagonExpertCache` for an `.aegon` 2D GqaDense-MoE model with:
/// - two-size pools (when mixed Q2_G64/Q3_G32) or single-pool (when uniform)
/// - 32-bit CDSP VA reserve guard (`737e722`)
/// - 4 KiB `O_DIRECT` bounce reads (`DirectExpertFile`)
/// - reclaimable T2 RAM tier (`MoeRamTier`)
/// - layer-offset-aware mixed expert payload sizing (`first_moe_layer > 0` safe).
#[allow(clippy::too_many_arguments)]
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
            let ram_tier = MoeRamTier::from_env_two_class(
                cfg.num_hidden_layers,
                moe.num_experts,
                t2_strides,
                experts_not_in_t1,
                direct_file.is_some(),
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
            let ram_tier = MoeRamTier::from_env(
                cfg.num_hidden_layers,
                moe.num_experts,
                t2_slot_stride,
                experts_not_in_t1,
                direct_file.is_some(),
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

/// Structured breakdown returned by [`planned_qwen35_hexagon_budget_report`] for verification
/// tables and pinned-memory regression tests.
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

/// Build a [`Qwen35HexagonBudgetReport`] from `static_mapped` and an optional MoE cache plan.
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

/// Metadata-only pinned-memory and expert-pool breakdown for `Qwen35` (including MiniCPM5-15B).
/// Shares the exact layout and cache planner with [`crate::planned_qwen35_hexagon_bytes`].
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
        let names = synthetic_mixed_minicpm5_expert_names(40); // 40 Q3 + 120 Q2 per MoE layer

        let (info, dtypes, key_classes) =
            analyze_qwen35_expert_size_classes(&cfg, moe, &names).expect("must detect two-pool");
        assert_eq!(dtypes, [ExpertDType::Q2G64, ExpertDType::Q3G32]);
        assert_eq!(info.slot_strides, [888_832, 1_380_352]);
        assert_eq!(info.total_experts, [27 * 120, 27 * 40]);
        assert_eq!(info.max_layer_experts, [120, 40]);
        assert_eq!(key_classes.len(), 28 * 160);
        // Layer 0 is dense -> untouched 0s; Layer 1 starts at offset 160.
        assert!(key_classes[0..160].iter().all(|&c| c == 0));
        assert!(key_classes[160..200].iter().all(|&c| c == 1)); // eids 0..40 are Q3
        assert!(key_classes[200..320].iter().all(|&c| c == 0)); // eids 40..160 are Q2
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

            // Simulate actual slab allocation against the exact 32-bit DSP VA window!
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
                // Confirm the 64 MiB dynamic verify VA reserve is STILL free after allocation!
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
        // Pool 0 has 600 slots, Pool 1 has only 80 slots (max_layer = [120, 40]):
        // B=32 needs min(512, 120)+16=136 in pool 0 (fits) and min(512, 40)+16=56 in pool 1 (fits)!
        assert_eq!(
            compute_q35_moe_max_prefill_batch_two_pool(&cfg, moe, [600, 80], [120, 40], 32),
            32
        );
        // If pool 1 has a layer with 160 Q3 experts and only 80 slots:
        // B=4 needs 64 + 16 = 80 <= 80 -> caps cleanly at B=4!
        assert_eq!(
            compute_q35_moe_max_prefill_batch_two_pool(&cfg, moe, [600, 80], [160, 160], 32),
            4
        );
        // Verify single-token step descriptor packs all 16 mixed dtypes into up_is_q4k.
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
}
