//! Persistent 4-HVX + 8 MB VTCM Hexagon v75 Qwen3.5 (2B / 4B) backend.
//!
//! Executes the 3:1 hybrid Gated DeltaNet + Full GQA architecture natively on Hexagon v75:
//! - Contiguous `rpcmem` weight slabs (6 layers / ~240–330 MB each) statically mapped via `remote_mem_map`.
//! - Persistent statically-mapped `rpcmem` state buffer holding DeltaNet Conv1D histories, `[128x128]`
//!   per-head recurrent matrices, and Full-Attention KV caches.
//! - Statically-mapped `lm_head` slab for 25 GB/s HVX logit projection.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use aegon_core::config::{DenseLayerKind, MoeFfnConfig, Qwen35Config};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink};
use aegon_core::format::{DATA_ALIGN, DType, align_up};
use aegon_core::handoff::{
    HandoffPhaseTimings, HandoffState, KvFormat, KvLayerF16, KvLayerQ8, KvStateHandoff, LayerState,
    RecurrentLayerState, VhfLayerRef, VhfLayerSpec, VhfTransferView, kv_q8_scale_offset,
};
use aegon_core::quant::{
    q3_g32_hi1_offset, q3_g32_scales_offset, q4_g32_scales_offset, quantize_act_q8_g32,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillRow, PrefillSpan, RopePos, flatten_spans, mrope_axis, spans_len};
use aegon_core::weights::WeightSource;
use aegon_cpu::kernels::gemv_view_pool;
use crate::{grow_zeroed, rmsnorm_exact as rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{DspResourceLease, FastRpc, RemoteArg, RemoteBuf};
use crate::qwen35_moe_aegon::{
    Qwen35BudgetEnv, Qwen35HexagonBudgetReport, budget_report_from_plan,
    build_qwen35_aegon_expert_cache, build_qwen35_moe_step_desc, build_qwen35_prefill_moe_desc,
    compute_q35_moe_max_prefill_batch_for_cache, inspect_qwen35_moe_layer_experts,
    plan_qwen35_moe_cache_with,
};
use crate::qwen4_moe_dsp::{
    ExpertNames, HexagonExpertCache, MAX_BATCH_LOOKAHEAD_EXPERTS, MoeExpertStore,
    Q4_LAYER_FLAG_KV_FP16, Q4_LAYER_FLAG_KV_Q8, Q4_LAYER_FLAG_NO_QK_NORM,
    Q4_LAYER_FLAG_NO_SHEXP_GATE, Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS, Q4_LAYER_FLAG_SHORTCONV,
    Q4_LAYER_FLAG_STD_RESIDUAL, Q4_LAYER_FLAG_UNGATED_ATTN, Q4_PREFILL_MAX_B,
    Q4_PREFILL_MISS_CHUNK, Qwen4ExpGroup, Qwen4LayerDesc, Qwen4MoeStepDesc, Qwen4PrefillDesc,
    Qwen4RouteOut, StepExpertItem, expert_dtype_label, open_step_link_raw, run_miss_jobs_dio,
    run_miss_jobs_in_scope_dio, run_miss_jobs_opt_dio, run_miss_jobs_opt_in_scope_dio,
    sync_miss_ptrs_fastrpc_per_slot,
};
use crate::step_link::{METHOD_STEP_LINK_SERVE, StepLink, StepLinkMem, cache_write_back};
use crate::{
    MAT_DTYPE_Q3_G32, MAT_DTYPE_Q4_G32, MOE_MIN_EXPERT_CACHE_BYTES, alloc_dsp_mat,
    binary_search_max_ctx, compute_dsp_dynamic_va_reserve_generic, copy_dsp_mat_striped,
    copy_q8g32_planes_to_hex_buf, copy_q8g32_u16sc_to_hex_buf, dequantize_hex_q8_buf_to_f16,
    dsp_va_reserve_env_override_mb, export_hex_q8_buf_to_planes, hex_kv_format_from_env,
    hex_kv_snapshot_slot_bytes, hex_kv_tensor_bytes, hex_speculative_enabled, hvx_stripe_enabled,
    mat_dtype_at, mat_is_striped, max_ctx_ceiling, merge_group_had, pack_had_log2, pack_mat_dtype,
    pack_mat_striped, quantize_f16_to_hex_q8_buf, should_stripe_mat,
};

const MAX_SLAB_LAYERS: usize = 16;
const LAYERS_PER_SLAB: usize = 6; // 24 -> 4 slabs (~240 MB), 32 -> 6 slabs (~330 MB), 42 -> 7 slabs
pub const MAX_VERIFY_BATCH_DELTANET: usize = 4; // 3 snapshot slots (exact 634fa44 budget for Qwen3.5)
pub const MAX_VERIFY_BATCH_NO_DELTANET: usize = 8; // 7 snapshot slots (DSpark K <= 7 for non-DeltaNet)
const MAX_VERIFY_BATCH: usize = MAX_VERIFY_BATCH_NO_DELTANET;
const AEGON_AUX_TAP_MAX_LAYERS: usize = 8;

/// Maximum speculative verify batch size for `cfg`:
/// - Any DeltaNet layer => `4` (3 snapshot slots, matching commit `634fa44` so Qwen3.5 2B/4B/9B
///   do not lose tens/hundreds of MiB of DSP VA & RAM to unused DeltaNet snapshot slots).
/// - No DeltaNet layers (GqaDense, MiniCPM5, LFM3, LFM2.5) => `8` (7 snapshot slots, DSpark `K <= 7`).
#[inline]
pub fn max_verify_batch_for_config(cfg: &Qwen35Config) -> usize {
    let has_deltanet = (0..cfg.num_hidden_layers)
        .any(|l| cfg.layer_kind(l) == DenseLayerKind::DeltaNet);
    if has_deltanet {
        MAX_VERIFY_BATCH_DELTANET
    } else {
        MAX_VERIFY_BATCH_NO_DELTANET
    }
}

/// Compute `(max_verify_batch, snap_step_stride, snap_total_bytes)` for `cfg`, `kv_capacity`, and `fmt`.
pub fn qwen35_snap_budget_bytes_with_format(
    cfg: &Qwen35Config,
    kv_capacity: usize,
    fmt: KvFormat,
) -> (usize, usize, u64) {
    let state_layout = Qwen35HexStateLayout::from_config_with_format(cfg, kv_capacity, fmt);
    let mut snap_cursor = 0u64;
    for off in &state_layout.layers {
        match *off {
            Qwen35HexLayerOff::FullAttn { .. } => {}
            Qwen35HexLayerOff::SlidingAttn { .. } => {
                let slot_kv_bytes =
                    hex_kv_snapshot_slot_bytes(fmt, cfg.num_key_value_heads, cfg.head_dim) as u64;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += slot_kv_bytes;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += slot_kv_bytes;
            }
            Qwen35HexLayerOff::DeltaNet { .. } => {
                let conv_bytes = (state_layout.conv_len * 4) as u64;
                let s_bytes = (state_layout.s_len * 4) as u64;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += conv_bytes;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += s_bytes;
            }
            Qwen35HexLayerOff::ShortConv { conv_len, .. } => {
                let conv_bytes = (conv_len * 4) as u64;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += conv_bytes;
            }
        }
    }
    let max_b = max_verify_batch_for_config(cfg);
    let snap_step_stride = align_up(snap_cursor, DATA_ALIGN) as usize;
    let snap_total_bytes = if snap_step_stride > 0 {
        align_up(((max_b - 1) * snap_step_stride) as u64, 4096)
    } else {
        0
    };
    (max_b, snap_step_stride, snap_total_bytes)
}

/// Compute `(max_verify_batch, snap_step_stride, snap_total_bytes)` for `cfg` and `kv_capacity`
/// in legacy `F16` (`Vhf`) format.
pub fn qwen35_snap_budget_bytes(cfg: &Qwen35Config, kv_capacity: usize) -> (usize, usize, u64) {
    qwen35_snap_budget_bytes_with_format(cfg, kv_capacity, KvFormat::F16)
}

/// Exact static CDSP mapped-VA footprint (`static_mapped_bytes`) accounted by `Qwen35HexagonModel::load`.
pub fn qwen35_static_mapped_bytes(
    total_slab_bytes: u64,
    lm_head_size: usize,
    meta_size: usize,
    state_total_bytes: usize,
    snap_total_bytes: u64,
    has_moe: bool,
) -> u64 {
    total_slab_bytes
        .saturating_add(lm_head_size as u64)
        .saturating_add(meta_size as u64)
        .saturating_add(state_total_bytes as u64)
        .saturating_add(snap_total_bytes)
        .saturating_add(if has_moe {
            align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096)
        } else {
            0
        })
}

/// Conservative usable 32-bit CDSP SMMU VA window for statically mapped rpcmem (~2.3 GiB).
///
/// MoE backends size their expert cache from this value. Raising it would mostly pin more RAM, so
/// dense models use the measured [`HEXAGON_DENSE_MAPPED_RPCMEM_BYTES`] instead.
pub const HEXAGON_MAX_MAPPED_RPCMEM_BYTES: u64 = 2355 * 1024 * 1024;

/// VA window for dense models, including the dynamic FastRPC reserve. Measured on an S24 Ultra:
/// 3017 MiB statically mapped (Qwen3.5-4B Q4, 32K Q8 KV, DSP `lm_head`) plus live speculative
/// verify buffers (64 MiB reserve) worked.
pub const HEXAGON_DENSE_MAPPED_RPCMEM_BYTES: u64 = 3084 * 1024 * 1024;

pub(crate) fn hexagon_window_bytes(has_moe: bool) -> u64 {
    if has_moe {
        HEXAGON_MAX_MAPPED_RPCMEM_BYTES
    } else {
        HEXAGON_DENSE_MAPPED_RPCMEM_BYTES
    }
}

pub const QWEN35_LAYER_DELTANET: u32 = 0;
pub const QWEN35_LAYER_FULL_ATTN: u32 = 1;
pub const QWEN35_LAYER_SLIDING_ATTN: u32 = 2;
pub const QWEN35_LAYER_SHORTCONV: u32 = 3;

pub const QWEN35_SLAB_FLAG_QK_NORM: u32 = 1 << 0;
pub const QWEN35_SLAB_FLAG_GATED_ATTN: u32 = 1 << 1;
pub const QWEN35_SLAB_FLAG_SANDWICH_NORM: u32 = 1 << 2;
pub const QWEN35_SLAB_FLAG_HEAD_GATE: u32 = 1 << 3;
pub const QWEN35_SLAB_FLAG_DUAL_ROPE: u32 = 1 << 4;
pub const QWEN35_SLAB_FLAG_KV_Q8: u32 = 1 << 5;

/// The DSP norm/residual/quant kernels only have a 256-element (8-group) tail for plain,
/// unrotated Q4_G32 activations. Multi-format (Q3/Q2/striped Q4) and FWHT paths process
/// 512-element blocks, so any activation width with `cols % 512 == 256` would silently drop
/// its last 256 elements there (review C3-02). Reject those weight/format combinations.
pub fn validate_qwen35_hexagon_norm_quant_tails(
    cfg: &Qwen35Config,
    weights: &WeightSource,
) -> Result<(), String> {
    let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
    let dense_layers = cfg
        .moe
        .as_ref()
        .map(|m| m.first_moe_layer.min(cfg.num_hidden_layers))
        .unwrap_or(cfg.num_hidden_layers);
    let dense_inter = if dense_layers > 0 { cfg.intermediate_size } else { 0 };
    let dims = [
        ("hidden_size", cfg.hidden_size),
        ("intermediate_size", dense_inter),
        ("q_dim", q_dim),
    ];
    let odd: Vec<String> = dims
        .iter()
        .filter(|(_, v)| *v != 0 && v % 512 == 256)
        .map(|(n, v)| format!("{n}={v}"))
        .collect();
    if odd.is_empty() {
        return Ok(());
    }
    if cfg.moe.is_some() {
        return Err(format!(
            "Hexagon GqaDense+MoE requires activation widths that are multiples of 512 (striped expert quant), got {}",
            odd.join(", ")
        ));
    }
    if let WeightSource::Aegon(f) = weights {
        for e in &f.tensors {
            if e.ndim < 2 {
                continue;
            }
            let plain = matches!(e.dtype, DType::Q4G32 | DType::F32 | DType::F16 | DType::BF16 | DType::U16);
            if !plain || e.had_log2() != 0 {
                return Err(format!(
                    "Hexagon multi-format/FWHT norm-quant kernels require multiples of 512, got {} with tensor '{}' ({:?}, had_log2={})",
                    odd.join(", "),
                    e.name,
                    e.dtype,
                    e.had_log2()
                ));
            }
        }
    }
    Ok(())
}

/// Validate that `cfg` fits the Hexagon v75 Qwen3.5 / GqaDense / LFM (dense or MoE) DSP kernel limits.
pub fn validate_qwen35_hexagon_config(cfg: &Qwen35Config) -> Result<(), String> {
    if cfg.num_hidden_layers == 0 {
        return Err("Hexagon Qwen3.5/GqaDense requires num_hidden_layers > 0".into());
    }
    if cfg.full_attention_interval == 0 && cfg.conv_mix.is_none() {
        return Err("Hexagon Qwen3.5/GqaDense requires full_attention_interval > 0".into());
    }
    if cfg.hidden_size == 0 || cfg.hidden_size > 4096 || cfg.hidden_size % 256 != 0 {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires hidden_size in 256..=4096 (multiple of 256), got {}",
            cfg.hidden_size
        ));
    }
    let dense_layers = cfg
        .moe
        .as_ref()
        .map(|m| m.first_moe_layer.min(cfg.num_hidden_layers))
        .unwrap_or(cfg.num_hidden_layers);
    if dense_layers > 0
        && (cfg.intermediate_size == 0
            || cfg.intermediate_size > 16384
            || cfg.intermediate_size % 256 != 0)
    {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires intermediate_size in 256..=16384 (multiple of 256), got {}",
            cfg.intermediate_size
        ));
    }
    if cfg.head_dim == 0 || cfg.head_dim > 512 || cfg.head_dim % 64 != 0 {
        return Err(format!(
            "Hexagon Vhf KV requires head_dim in 64..=512 (multiple of 64), got {}",
            cfg.head_dim
        ));
    }
    if cfg.rotary_dim > cfg.head_dim || cfg.rotary_dim > 128 || cfg.rotary_dim % 2 != 0 {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires even rotary_dim <= min(head_dim, 128), got rotary_dim={} head_dim={}",
            cfg.rotary_dim, cfg.head_dim
        ));
    }
    if cfg.num_key_value_heads == 0
        || cfg.num_attention_heads < cfg.num_key_value_heads
        || cfg.num_attention_heads % cfg.num_key_value_heads != 0
    {
        return Err(format!(
            "Hexagon GQA requires num_attention_heads ({}) divisible by num_key_value_heads ({}) > 0",
            cfg.num_attention_heads, cfg.num_key_value_heads
        ));
    }
    let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
    let kv_dim = cfg.num_key_value_heads.saturating_mul(cfg.head_dim);
    if q_dim == 0 || q_dim > 8192 || q_dim % 256 != 0 {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires q_dim=n_heads*head_dim in 256..=8192 (multiple of 256), got {q_dim}"
        ));
    }
    if kv_dim == 0 || kv_dim > 4096 {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires kv_dim=n_kv*head_dim in 1..=4096, got {kv_dim}"
        ));
    }
    let has_deltanet = (0..cfg.num_hidden_layers).any(|l| cfg.layer_kind(l) == DenseLayerKind::DeltaNet);
    if has_deltanet
        && (cfg.ssm_num_v_heads == 0 || cfg.ssm_num_k_heads == 0 || cfg.ssm_conv_kernel < 1)
    {
        return Err(format!(
            "Hexagon DeltaNet layers require ssm_num_v_heads>0, ssm_num_k_heads>0, ssm_conv_kernel>=1 (got v={} k={} conv={})",
            cfg.ssm_num_v_heads, cfg.ssm_num_k_heads, cfg.ssm_conv_kernel
        ));
    }
    if let Some(cm) = &cfg.conv_mix {
        if cm.layer_kinds.len() != cfg.num_hidden_layers {
            return Err(format!(
                "Hexagon conv_mix.layer_kinds len ({}) != num_hidden_layers ({})",
                cm.layer_kinds.len(),
                cfg.num_hidden_layers
            ));
        }
        let has_sc = cm.layer_kinds.contains(&DenseLayerKind::ShortConv);
        if has_sc && (cm.conv_kernel < 2 || cm.conv_kernel > 8) {
            return Err(format!(
                "Hexagon ShortConv requires conv_kernel in 2..=8, got {}",
                cm.conv_kernel
            ));
        }
        let has_sw = cm.layer_kinds.contains(&DenseLayerKind::SlidingAttn);
        if has_sw {
            if cm.sliding_window == 0 {
                return Err("Hexagon SlidingAttn requires sliding_window > 0".into());
            }
            if cfg.head_dim > 128 {
                return Err(format!(
                    "Hexagon SlidingAttn dual-RoPE requires head_dim <= 128, got {}",
                    cfg.head_dim
                ));
            }
        }
        if cm.head_gate && cfg.num_attention_heads > 64 {
            return Err(format!(
                "Hexagon head_gate requires num_attention_heads <= 64, got {}",
                cfg.num_attention_heads
            ));
        }
    }
    if let Some(moe) = &cfg.moe {
        if moe.first_moe_layer > cfg.num_hidden_layers {
            return Err(format!(
                "Hexagon MoE first_moe_layer ({}) exceeds num_hidden_layers ({})",
                moe.first_moe_layer, cfg.num_hidden_layers
            ));
        }
        if moe.first_moe_layer < cfg.num_hidden_layers {
            if cfg.hidden_size > 2048 {
                return Err(format!(
                    "Hexagon Q3/Q4 MoE requires hidden_size <= 2048, got {}",
                    cfg.hidden_size
                ));
            }
            if q_dim > 4096 {
                return Err(format!(
                    "Hexagon MoE trunk scratch requires q_dim=n_heads*head_dim <= 4096, got {q_dim}"
                ));
            }
            if kv_dim > 2048 {
                return Err(format!(
                    "Hexagon MoE trunk scratch requires kv_dim=n_kv*head_dim <= 2048, got {kv_dim}"
                ));
            }
            if moe.num_experts == 0 || moe.num_experts > 512 {
                return Err(format!(
                    "Hexagon MoE requires num_experts in 1..=512, got {}",
                    moe.num_experts
                ));
            }
            if moe.top_k == 0 || moe.top_k > 16 || moe.top_k > moe.num_experts {
                return Err(format!(
                    "Hexagon MoE requires top_k in 1..=min(16, num_experts={}), got {}",
                    moe.num_experts, moe.top_k
                ));
            }
            if moe.expert_intermediate < 256
                || moe.expert_intermediate > 2048
                || moe.expert_intermediate % 256 != 0
            {
                return Err(format!(
                    "Hexagon MoE requires expert_intermediate in 256..=2048 (multiple of 256), got {}",
                    moe.expert_intermediate
                ));
            }
            if moe.shared_intermediate != 0
                && (moe.shared_intermediate > 2048 || moe.shared_intermediate % 256 != 0)
            {
                return Err(format!(
                    "Hexagon MoE trunk scratch requires shared_intermediate == 0 or multiple of 256 <= 2048, got {}",
                    moe.shared_intermediate
                ));
            }
            for l in moe.first_moe_layer..cfg.num_hidden_layers {
                match cfg.layer_kind(l) {
                    DenseLayerKind::FullAttn | DenseLayerKind::ShortConv => {}
                    other => {
                        return Err(format!(
                            "Hexagon GqaDense+MoE supports FullAttn or ShortConv on MoE layer {l}, got {other:?}"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Fail early before allocating gigabytes of rpcmem when mandatory mapped DSP memory
/// (weight slabs + KV/DeltaNet state + verify snapshots + dynamic VA reserve) exceeds the 32-bit
/// CDSP VA window.
pub fn check_qwen35_hexagon_memory_budget_with_reserve(
    total_slab_bytes: u64,
    state_total_bytes: u64,
    snap_bytes: u64,
    va_reserve_bytes: u64,
    window_bytes: u64,
) -> Result<(), String> {
    let required = total_slab_bytes
        .saturating_add(state_total_bytes)
        .saturating_add(snap_bytes)
        .saturating_add(va_reserve_bytes);
    if required > window_bytes {
        let gib = 1024.0 * 1024.0 * 1024.0;
        return Err(format!(
            "model requires {:.2} GiB of Hexagon mapped rpcmem ({:.2} GiB weight slabs + {:.2} GiB state + {:.2} GiB VA reserve), \
             exceeding the ~{:.2} GiB 32-bit CDSP address window; use the Vulkan or CPU backend for this model",
            required as f64 / gib,
            total_slab_bytes as f64 / gib,
            state_total_bytes.saturating_add(snap_bytes) as f64 / gib,
            va_reserve_bytes as f64 / gib,
            window_bytes as f64 / gib,
        ));
    }
    Ok(())
}

/// Convenience wrapper for [`check_qwen35_hexagon_memory_budget_with_reserve`] using the default
/// 64 MiB speculative dynamic VA reserve and the conservative (MoE) window.
pub fn check_qwen35_hexagon_memory_budget(
    total_slab_bytes: u64,
    state_total_bytes: u64,
    snap_bytes: u64,
) -> Result<(), String> {
    check_qwen35_hexagon_memory_budget_with_reserve(
        total_slab_bytes,
        state_total_bytes,
        snap_bytes,
        64 * 1024 * 1024,
        HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
    )
}

/// Byte offsets of one decoder layer's persistent state inside Hexagon's `state_ptr` rpcmem buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35HexLayerOff {
    /// Zero-shuffle HVX `Vhf` FP16 head-major `[n_kv][kv_capacity][head_dim]` K and V caches.
    /// Within each 64-element (128B) HVX vector, linear elements `0..32` occupy even halfword lanes
    /// (`2*j`) and elements `32..64` occupy odd halfword lanes (`2*j + 1`), matching
    /// `hvx_store_f32_as_vhf` and `Q6_Wqf32_vmpy_VhfVhf` in `dsp/aegon_dsp/skel_*.inc`.
    FullAttn { k_off: usize, v_off: usize },
    /// Sliding-window zero-shuffle HVX `Vhf` FP16 head-major ring `[n_kv][cap][head_dim]`
    /// (`cap == sliding_window`, token `p` stored at ring slot `p % cap`).
    SlidingAttn { k_off: usize, v_off: usize, cap: usize },
    /// Gated DeltaNet f32 state: `conv` (`[(ssm_conv_kernel - 1)][qkv_dim]`, oldest row first) and
    /// `s` (`[ssm_num_v_heads][d_k][d_v]`, row-major) — identical to canonical layout.
    DeltaNet { conv_off: usize, s_off: usize },
    /// Causal gated ShortConv f32 state: `conv` (`[(conv_kernel - 1)][hidden_size]`, oldest row
    /// first; canonical `RecurrentLayerState.s` is empty).
    ShortConv { conv_off: usize, conv_len: usize },
}

/// Exact byte layout of Hexagon's persistent Qwen3.5 / LFM rpcmem state buffer (`state_ptr`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35HexStateLayout {
    pub vocab_size: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub kv_capacity: usize,
    pub format: KvFormat,
    pub conv_len: usize,
    pub s_len: usize,
    pub layers: Vec<Qwen35HexLayerOff>,
    pub total_bytes: usize,
}

impl Qwen35HexStateLayout {
    pub fn from_config_with_format(
        cfg: &Qwen35Config,
        kv_capacity: usize,
        format: KvFormat,
    ) -> Self {
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim;
        let s_len = cfg.ssm_num_v_heads * d_k * d_v;
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);

        let mut st_cursor = 0u64;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn => {
                    let bytes = hex_kv_tensor_bytes(format, false, n_kv, kv_capacity, hd) as u64;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let k_off = st_cursor as usize;
                    st_cursor += bytes;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let v_off = st_cursor as usize;
                    st_cursor += bytes;
                    layers.push(Qwen35HexLayerOff::FullAttn { k_off, v_off });
                }
                DenseLayerKind::SlidingAttn => {
                    let bytes = hex_kv_tensor_bytes(format, false, n_kv, sw, hd) as u64;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let k_off = st_cursor as usize;
                    st_cursor += bytes;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let v_off = st_cursor as usize;
                    st_cursor += bytes;
                    layers.push(Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap: sw });
                }
                DenseLayerKind::DeltaNet => {
                    let conv_bytes = (conv_len * 4) as u64;
                    let s_bytes = (s_len * 4) as u64;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let conv_off = st_cursor as usize;
                    st_cursor += conv_bytes;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let s_off = st_cursor as usize;
                    st_cursor += s_bytes;
                    layers.push(Qwen35HexLayerOff::DeltaNet { conv_off, s_off });
                }
                DenseLayerKind::ShortConv => {
                    let conv_bytes = (sc_conv_len * 4) as u64;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let conv_off = st_cursor as usize;
                    st_cursor += conv_bytes;
                    layers.push(Qwen35HexLayerOff::ShortConv {
                        conv_off,
                        conv_len: sc_conv_len,
                    });
                }
            }
        }
        let total_bytes = align_up(st_cursor, 4096) as usize;
        Self {
            vocab_size: cfg.vocab_size,
            n_kv,
            head_dim: hd,
            kv_capacity,
            format,
            conv_len,
            s_len,
            layers,
            total_bytes,
        }
    }

    pub fn from_config(cfg: &Qwen35Config, kv_capacity: usize) -> Self {
        Self::from_config_with_format(cfg, kv_capacity, KvFormat::F16)
    }

    #[inline]
    pub fn kv_tensor_bytes(&self) -> usize {
        hex_kv_tensor_bytes(self.format, false, self.n_kv, self.kv_capacity, self.head_dim)
    }

    #[inline]
    pub fn kv_tensor_bytes_for_cap(&self, cap: usize) -> usize {
        hex_kv_tensor_bytes(self.format, false, self.n_kv, cap, self.head_dim)
    }
}

/// Pack one linear FP16 head row (`hd` u16 elements, `hd % 64 == 0`) into Hexagon HVX zero-shuffle
/// `Vhf` little-endian bytes (`hd * 2` bytes).
///
/// Mirrors `hvx_store_f32_as_vhf` (`Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qf_odd, qf_even))`):
/// within each 64-element (128B) HVX vector, linear elements `0..32` map to even halfword lanes
/// (`2*j`) and linear elements `32..64` map to odd halfword lanes (`2*j + 1`).
#[inline]
pub fn vhf_pack_f16_row_to_le_bytes(src_linear: &[u16], dst_vhf_bytes: &mut [u8]) {
    debug_assert!(src_linear.len() % 64 == 0);
    debug_assert_eq!(dst_vhf_bytes.len(), src_linear.len() * 2);
    for (lin64, dst128) in src_linear.chunks_exact(64).zip(dst_vhf_bytes.chunks_exact_mut(128)) {
        for j in 0..32 {
            let e = lin64[j].to_le_bytes();
            let o = lin64[32 + j].to_le_bytes();
            dst128[j * 4] = e[0];
            dst128[j * 4 + 1] = e[1];
            dst128[j * 4 + 2] = o[0];
            dst128[j * 4 + 3] = o[1];
        }
    }
}

/// Unpack one Hexagon HVX zero-shuffle `Vhf` little-endian byte row (`hd * 2` bytes, `hd % 64 == 0`)
/// into canonical linear FP16 order (`hd` u16 elements). Inverse of [`vhf_pack_f16_row_to_le_bytes`].
#[inline]
pub fn vhf_unpack_le_bytes_to_f16_row(src_vhf_bytes: &[u8], dst_linear: &mut [u16]) {
    debug_assert!(dst_linear.len() % 64 == 0);
    debug_assert_eq!(src_vhf_bytes.len(), dst_linear.len() * 2);
    for (src128, lin64) in src_vhf_bytes.chunks_exact(128).zip(dst_linear.chunks_exact_mut(64)) {
        for j in 0..32 {
            lin64[j] = u16::from_le_bytes([src128[j * 4], src128[j * 4 + 1]]);
            lin64[32 + j] = u16::from_le_bytes([src128[j * 4 + 2], src128[j * 4 + 3]]);
        }
    }
}

#[inline]
fn copy_f32_to_le_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    #[cfg(target_endian = "little")]
    {
        let src_bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, dst.len()) };
        dst.copy_from_slice(src_bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (x, d4) in src.iter().zip(dst.chunks_exact_mut(4)) {
            d4.copy_from_slice(&x.to_le_bytes());
        }
    }
}

#[inline]
fn copy_le_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len() * 4);
    #[cfg(target_endian = "little")]
    {
        let dst_bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, src.len()) };
        dst_bytes.copy_from_slice(src);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (s4, x) in src.chunks_exact(4).zip(dst.iter_mut()) {
            *x = f32::from_le_bytes([s4[0], s4[1], s4[2], s4[3]]);
        }
    }
}

/// Pure host-testable import of canonical [`HandoffState`] into a Hexagon `state_ptr` byte buffer.
/// Validates all shapes/bounds before writing any byte; on error `state_bytes` is untouched.
pub fn import_qwen35_state_into_bytes(
    layout: &Qwen35HexStateLayout,
    state_bytes: &mut [u8],
    session_max_ctx: usize,
    st: &HandoffState,
) -> Result<(), String> {
    if st.arch != "qwen35" {
        return Err(format!("handoff arch mismatch: expected \"qwen35\", got {:?}", st.arch));
    }
    if layout.head_dim % 64 != 0 {
        return Err(format!("Hexagon Vhf KV requires head_dim % 64 == 0, got {}", layout.head_dim));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    let eff_cap = session_max_ctx.min(layout.kv_capacity);
    if st.pos > eff_cap {
        return Err(format!(
            "handoff pos {} exceeds Hexagon effective max_ctx {} (session={}, model_cap={})",
            st.pos, eff_cap, session_max_ctx, layout.kv_capacity
        ));
    }
    if (st.pos as i64) + st.rope_delta < 0 {
        return Err(format!(
            "handoff pos {} + rope_delta {} is negative",
            st.pos, st.rope_delta
        ));
    }
    if st.layers.len() != layout.layers.len() {
        return Err(format!(
            "handoff layer count mismatch: expected {}, got {}",
            layout.layers.len(),
            st.layers.len()
        ));
    }
    if !st.logits.is_empty() && st.logits.len() != layout.vocab_size {
        return Err(format!(
            "handoff logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            st.logits.len()
        ));
    }

    for (l, (off, ls)) in layout.layers.iter().zip(st.layers.iter()).enumerate() {
        match (off, ls) {
            (Qwen35HexLayerOff::FullAttn { .. }, LayerState::Kv(kv)) => {
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    return Err(format!(
                        "handoff layer {l}: Qwen3.5 full-attention layer must be linear (sliding == false)"
                    ));
                }
                if st.pos > kv.cap {
                    return Err(format!("handoff layer {l}: pos {} exceeds kv.cap {}", st.pos, kv.cap));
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
            (Qwen35HexLayerOff::FullAttn { .. }, LayerState::KvQ8(kv)) => {
                if layout.format != KvFormat::Q8G32 {
                    return Err(format!(
                        "handoff layer {l}: LayerState::KvQ8 rejected because target KV format is {:?}",
                        layout.format
                    ));
                }
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: q8 kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    return Err(format!(
                        "handoff layer {l}: Qwen3.5 full-attention layer must be linear (sliding == false)"
                    ));
                }
                if st.pos > kv.cap {
                    return Err(format!("handoff layer {l}: pos {} exceeds kv.cap {}", st.pos, kv.cap));
                }
                let expected = kv.n_kv * kv.cap * kv.head_dim;
                let sc_expected = expected / 32;
                if kv.k.len() != expected
                    || kv.v.len() != expected
                    || kv.k_sc.len() != sc_expected
                    || kv.v_sc.len() != sc_expected
                {
                    return Err(format!(
                        "handoff layer {l}: q8 kv buffer len mismatch (k={}, v={}, k_sc={}, v_sc={}, expected=({expected},{sc_expected}))",
                        kv.k.len(),
                        kv.v.len(),
                        kv.k_sc.len(),
                        kv.v_sc.len()
                    ));
                }
            }
            (Qwen35HexLayerOff::SlidingAttn { cap: exp_cap, .. }, LayerState::Kv(kv)) => {
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: sliding kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    if st.pos > kv.cap && kv.cap < *exp_cap {
                        return Err(format!(
                            "handoff layer {l}: sliding src cap {} < dst cap {exp_cap} at pos {}",
                            kv.cap, st.pos
                        ));
                    }
                } else if st.pos > kv.cap {
                    return Err(format!(
                        "handoff layer {l}: sliding linear src cap {} < pos {}",
                        kv.cap, st.pos
                    ));
                }
                let expected = kv.n_kv * kv.cap * kv.head_dim;
                if kv.k.len() != expected || kv.v.len() != expected {
                    return Err(format!(
                        "handoff layer {l}: sliding kv buffer len mismatch (k={}, v={}, expected={expected})",
                        kv.k.len(),
                        kv.v.len()
                    ));
                }
            }
            (Qwen35HexLayerOff::SlidingAttn { cap: exp_cap, .. }, LayerState::KvQ8(kv)) => {
                if layout.format != KvFormat::Q8G32 {
                    return Err(format!(
                        "handoff layer {l}: LayerState::KvQ8 rejected because target KV format is {:?}",
                        layout.format
                    ));
                }
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: sliding q8 kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    if st.pos > kv.cap && kv.cap < *exp_cap {
                        return Err(format!(
                            "handoff layer {l}: sliding q8 src cap {} < dst cap {exp_cap} at pos {}",
                            kv.cap, st.pos
                        ));
                    }
                } else if st.pos > kv.cap {
                    return Err(format!(
                        "handoff layer {l}: sliding q8 linear src cap {} < pos {}",
                        kv.cap, st.pos
                    ));
                }
                let expected = kv.n_kv * kv.cap * kv.head_dim;
                let sc_expected = expected / 32;
                if kv.k.len() != expected
                    || kv.v.len() != expected
                    || kv.k_sc.len() != sc_expected
                    || kv.v_sc.len() != sc_expected
                {
                    return Err(format!(
                        "handoff layer {l}: sliding q8 kv buffer len mismatch (k={}, v={}, k_sc={}, v_sc={}, expected=({expected},{sc_expected}))",
                        kv.k.len(),
                        kv.v.len(),
                        kv.k_sc.len(),
                        kv.v_sc.len()
                    ));
                }
            }
            (Qwen35HexLayerOff::DeltaNet { .. }, LayerState::Recurrent(r)) => {
                if r.conv.len() != layout.conv_len || r.s.len() != layout.s_len {
                    return Err(format!(
                        "handoff layer {l}: DeltaNet len mismatch (conv={}, s={}, expected conv={}, s={})",
                        r.conv.len(),
                        r.s.len(),
                        layout.conv_len,
                        layout.s_len
                    ));
                }
            }
            (Qwen35HexLayerOff::ShortConv { conv_len, .. }, LayerState::Recurrent(r)) => {
                if r.conv.len() != *conv_len || !r.s.is_empty() {
                    return Err(format!(
                        "handoff layer {l}: ShortConv len mismatch (conv={}, s={}, expected conv={conv_len}, s=0)",
                        r.conv.len(),
                        r.s.len()
                    ));
                }
            }
            (Qwen35HexLayerOff::FullAttn { .. } | Qwen35HexLayerOff::SlidingAttn { .. }, _) => {
                return Err(format!("handoff layer {l}: expected KV LayerState for attention"));
            }
            (Qwen35HexLayerOff::DeltaNet { .. } | Qwen35HexLayerOff::ShortConv { .. }, _) => {
                return Err(format!("handoff layer {l}: expected LayerState::Recurrent for recurrent layer"));
            }
        }
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let dst_cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let pos = st.pos;

    enum Job<'a> {
        KvF16 {
            src: &'a [u16],
            src_cap: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            dst_bytes: &'a mut [u8],
        },
        KvQ8FromF16 {
            src: &'a [u16],
            src_cap: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            dst_bytes: &'a mut [u8],
        },
        KvQ8FromQ8 {
            src_q: &'a [u8],
            src_sc: &'a [u16],
            src_cap: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            dst_bytes: &'a mut [u8],
        },
        DeltaNet { conv_src: &'a [f32], s_src: &'a [f32], conv_dst: &'a mut [u8], s_dst: &'a mut [u8] },
        ShortConv { conv_src: &'a [f32], conv_dst: &'a mut [u8] },
    }

    let mut rest = &mut state_bytes[..layout.total_bytes];
    let mut cursor = 0usize;
    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);

    for (off, ls) in layout.layers.iter().zip(st.layers.iter()) {
        match (off, ls) {
            (Qwen35HexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    match layout.format {
                        KvFormat::F16 => {
                            jobs.push(Job::KvF16 { src: &kv.k, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: k_dst });
                            jobs.push(Job::KvF16 { src: &kv.v, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: v_dst });
                        }
                        KvFormat::Q8G32 => {
                            jobs.push(Job::KvQ8FromF16 { src: &kv.k, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: k_dst });
                            jobs.push(Job::KvQ8FromF16 { src: &kv.v, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: v_dst });
                        }
                    }
                }
            }
            (Qwen35HexLayerOff::FullAttn { k_off, v_off }, LayerState::KvQ8(kv)) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    jobs.push(Job::KvQ8FromQ8 { src_q: &kv.k, src_sc: &kv.k_sc, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: k_dst });
                    jobs.push(Job::KvQ8FromQ8 { src_q: &kv.v, src_sc: &kv.v_sc, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: v_dst });
                }
            }
            (Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap }, LayerState::Kv(kv)) => {
                let sw_bytes = layout.kv_tensor_bytes_for_cap(*cap);
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(sw_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + sw_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(sw_bytes);
                rest = tail;
                cursor = *v_off + sw_bytes;
                if pos > 0 {
                    match layout.format {
                        KvFormat::F16 => {
                            jobs.push(Job::KvF16 { src: &kv.k, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: k_dst });
                            jobs.push(Job::KvF16 { src: &kv.v, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: v_dst });
                        }
                        KvFormat::Q8G32 => {
                            jobs.push(Job::KvQ8FromF16 { src: &kv.k, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: k_dst });
                            jobs.push(Job::KvQ8FromF16 { src: &kv.v, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: v_dst });
                        }
                    }
                }
            }
            (Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap }, LayerState::KvQ8(kv)) => {
                let sw_bytes = layout.kv_tensor_bytes_for_cap(*cap);
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(sw_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + sw_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(sw_bytes);
                rest = tail;
                cursor = *v_off + sw_bytes;
                if pos > 0 {
                    jobs.push(Job::KvQ8FromQ8 { src_q: &kv.k, src_sc: &kv.k_sc, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: k_dst });
                    jobs.push(Job::KvQ8FromQ8 { src_q: &kv.v, src_sc: &kv.v_sc, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: v_dst });
                }
            }
            (Qwen35HexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                let (_, after_pad1) = rest.split_at_mut(*conv_off - cursor);
                let (conv_dst, after_conv) = after_pad1.split_at_mut(conv_bytes);
                let (_, after_pad2) = after_conv.split_at_mut(*s_off - (*conv_off + conv_bytes));
                let (s_dst, tail) = after_pad2.split_at_mut(s_bytes);
                rest = tail;
                cursor = *s_off + s_bytes;
                jobs.push(Job::DeltaNet {
                    conv_src: &r.conv,
                    s_src: &r.s,
                    conv_dst,
                    s_dst,
                });
            }
            (Qwen35HexLayerOff::ShortConv { conv_off, conv_len }, LayerState::Recurrent(r)) => {
                let sc_bytes = *conv_len * 4;
                let (_, after_pad) = rest.split_at_mut(*conv_off - cursor);
                let (conv_dst, tail) = after_pad.split_at_mut(sc_bytes);
                rest = tail;
                cursor = *conv_off + sc_bytes;
                jobs.push(Job::ShortConv {
                    conv_src: &r.conv,
                    conv_dst,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvF16 { src, src_cap, src_sliding, dst_cap: layer_dst_cap, dst_sliding, dst_bytes } => {
            let row_bytes = hd * 2;
            let same_order = (src_cap == layer_dst_cap && src_sliding == dst_sliding)
                || (!dst_sliding && !src_sliding);
            if same_order {
                let live_slots = if dst_sliding { pos.min(layer_dst_cap) } else { pos };
                for h in 0..n_kv {
                    let src_head = h * src_cap * hd;
                    let dst_head = h * layer_dst_cap * row_bytes;
                    for p in 0..live_slots {
                        let s_off = src_head + p * hd;
                        let d_off = dst_head + p * row_bytes;
                        vhf_pack_f16_row_to_le_bytes(
                            &src[s_off..s_off + hd],
                            &mut dst_bytes[d_off..d_off + row_bytes],
                        );
                    }
                }
            } else {
                let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
                let start = if dst_sliding { src_start.max(pos.saturating_sub(layer_dst_cap)) } else { src_start };
                for h in 0..n_kv {
                    let src_head = h * src_cap * hd;
                    let dst_head = h * layer_dst_cap * row_bytes;
                    for p in start..pos {
                        let ss = if src_sliding { p % src_cap } else { p };
                        let ds = if dst_sliding { p % layer_dst_cap } else { p };
                        let s_off = src_head + ss * hd;
                        let d_off = dst_head + ds * row_bytes;
                        vhf_pack_f16_row_to_le_bytes(
                            &src[s_off..s_off + hd],
                            &mut dst_bytes[d_off..d_off + row_bytes],
                        );
                    }
                }
            }
        }
        Job::KvQ8FromF16 { src, src_cap, src_sliding, dst_cap: layer_dst_cap, dst_sliding, dst_bytes } => {
            quantize_f16_to_hex_q8_buf(
                src, n_kv, hd, src_cap, src_sliding, layer_dst_cap, dst_sliding, pos, dst_bytes,
            );
        }
        Job::KvQ8FromQ8 { src_q, src_sc, src_cap, src_sliding, dst_cap: layer_dst_cap, dst_sliding, dst_bytes } => {
            copy_q8g32_u16sc_to_hex_buf(
                src_q, src_sc, n_kv, hd, src_cap, src_sliding, layer_dst_cap, dst_sliding, pos, dst_bytes,
            );
        }
        Job::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
            copy_f32_to_le_bytes(conv_src, conv_dst);
            copy_f32_to_le_bytes(s_src, s_dst);
        }
        Job::ShortConv { conv_src, conv_dst } => {
            copy_f32_to_le_bytes(conv_src, conv_dst);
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

    Ok(())
}

/// Pure host-testable export from a Hexagon `state_ptr` byte buffer into canonical [`HandoffState`].
pub fn export_qwen35_state_from_bytes(
    layout: &Qwen35HexStateLayout,
    state_bytes: &[u8],
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    if layout.head_dim % 64 != 0 {
        return Err(format!("Hexagon Vhf KV requires head_dim % 64 == 0, got {}", layout.head_dim));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    if pos > layout.kv_capacity {
        return Err(format!("pos {} exceeds Hexagon kv_capacity {}", pos, layout.kv_capacity));
    }
    if !logits.is_empty() && logits.len() != layout.vocab_size {
        return Err(format!(
            "logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            logits.len()
        ));
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;

    out.arch.clear();
    out.arch.push_str("qwen35");
    out.pos = pos;
    out.rope_delta = 0;

    if out.layers.len() != layout.layers.len() {
        out.layers.clear();
        out.layers.reserve(layout.layers.len());
        for off in &layout.layers {
            match *off {
                Qwen35HexLayerOff::FullAttn { .. } => {
                    out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, false)));
                }
                Qwen35HexLayerOff::SlidingAttn { cap: sw_cap, .. } => {
                    out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, sw_cap, true)));
                }
                Qwen35HexLayerOff::DeltaNet { .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; layout.conv_len],
                        s: vec![0.0; layout.s_len],
                    }));
                }
                Qwen35HexLayerOff::ShortConv { conv_len, .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; conv_len],
                        s: Vec::new(),
                    }));
                }
            }
        }
    } else {
        for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
            match *off {
                Qwen35HexLayerOff::FullAttn { .. } => match slot {
                    LayerState::Kv(kv) => kv.reshape(n_kv, hd, cap, false),
                    _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, false)),
                },
                Qwen35HexLayerOff::SlidingAttn { cap: sw_cap, .. } => match slot {
                    LayerState::Kv(kv) => kv.reshape(n_kv, hd, sw_cap, true),
                    _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, sw_cap, true)),
                },
                Qwen35HexLayerOff::DeltaNet { .. } => match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(layout.conv_len, 0.0);
                        r.s.resize(layout.s_len, 0.0);
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; layout.conv_len],
                            s: vec![0.0; layout.s_len],
                        });
                    }
                },
                Qwen35HexLayerOff::ShortConv { conv_len, .. } => match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(conv_len, 0.0);
                        r.s.clear();
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; conv_len],
                            s: Vec::new(),
                        });
                    }
                },
            }
        }
    }

    enum Job<'a> {
        KvHalf { src_bytes: &'a [u8], layer_cap: usize, live_slots: usize, dst: &'a mut [u16] },
        DeltaNet { conv_src: &'a [u8], s_src: &'a [u8], conv_dst: &'a mut [f32], s_dst: &'a mut [f32] },
        ShortConv { conv_src: &'a [u8], conv_dst: &'a mut [f32] },
    }

    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);
    for (off, out_slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
        match (off, out_slot) {
            (Qwen35HexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                if pos > 0 {
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*k_off..*k_off + kv_bytes],
                        layer_cap: cap,
                        live_slots: pos,
                        dst: &mut kv.k,
                    });
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*v_off..*v_off + kv_bytes],
                        layer_cap: cap,
                        live_slots: pos,
                        dst: &mut kv.v,
                    });
                }
            }
            (Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap: sw_cap }, LayerState::Kv(kv)) => {
                let live = pos.min(*sw_cap);
                let sw_bytes = layout.kv_tensor_bytes_for_cap(*sw_cap);
                if live > 0 {
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*k_off..*k_off + sw_bytes],
                        layer_cap: *sw_cap,
                        live_slots: live,
                        dst: &mut kv.k,
                    });
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*v_off..*v_off + sw_bytes],
                        layer_cap: *sw_cap,
                        live_slots: live,
                        dst: &mut kv.v,
                    });
                }
            }
            (Qwen35HexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                jobs.push(Job::DeltaNet {
                    conv_src: &state_bytes[*conv_off..*conv_off + conv_bytes],
                    s_src: &state_bytes[*s_off..*s_off + s_bytes],
                    conv_dst: &mut r.conv,
                    s_dst: &mut r.s,
                });
            }
            (Qwen35HexLayerOff::ShortConv { conv_off, conv_len }, LayerState::Recurrent(r)) => {
                let sc_bytes = *conv_len * 4;
                jobs.push(Job::ShortConv {
                    conv_src: &state_bytes[*conv_off..*conv_off + sc_bytes],
                    conv_dst: &mut r.conv,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvHalf { src_bytes, layer_cap, live_slots, dst } => match layout.format {
            KvFormat::F16 => {
                let row_bytes = hd * 2;
                for h in 0..n_kv {
                    let src_head = h * layer_cap * row_bytes;
                    let dst_head = h * layer_cap * hd;
                    for p in 0..live_slots {
                        let s_off = src_head + p * row_bytes;
                        let d_off = dst_head + p * hd;
                        vhf_unpack_le_bytes_to_f16_row(
                            &src_bytes[s_off..s_off + row_bytes],
                            &mut dst[d_off..d_off + hd],
                        );
                    }
                }
            }
            KvFormat::Q8G32 => {
                dequantize_hex_q8_buf_to_f16(src_bytes, n_kv, hd, layer_cap, false, live_slots, dst);
            }
        },
        Job::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
            copy_le_bytes_to_f32(s_src, s_dst);
        }
        Job::ShortConv { conv_src, conv_dst } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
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

    if logits.is_empty() {
        out.logits.clear();
    } else {
        out.logits.resize(logits.len(), 0.0);
        out.logits.copy_from_slice(logits);
    }
    Ok(())
}

/// Pure host-testable export from a `Q8_G32` Qwen3.5 Hexagon `state_ptr` buffer into
/// [`HandoffState`] with [`LayerState::KvQ8`] layers (zero dequantization).
pub fn export_qwen35_state_q8_from_bytes(
    layout: &Qwen35HexStateLayout,
    state_bytes: &[u8],
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    if layout.format != KvFormat::Q8G32 {
        return Err(format!(
            "qwen35 hexagon q8 export: layout format is {:?}, expected Q8G32",
            layout.format
        ));
    }
    if layout.head_dim % 64 != 0 {
        return Err(format!("Hexagon Q8 KV requires head_dim % 64 == 0, got {}", layout.head_dim));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    if pos > layout.kv_capacity {
        return Err(format!("pos {pos} exceeds Hexagon kv_capacity {}", layout.kv_capacity));
    }
    if !logits.is_empty() && logits.len() != layout.vocab_size {
        return Err(format!(
            "logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            logits.len()
        ));
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;

    out.arch.clear();
    out.arch.push_str("qwen35");
    out.pos = pos;
    out.rope_delta = 0;

    if out.layers.len() != layout.layers.len() {
        out.layers.clear();
        out.layers.reserve(layout.layers.len());
        for off in &layout.layers {
            match *off {
                Qwen35HexLayerOff::FullAttn { .. } => {
                    out.layers.push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, cap, false)));
                }
                Qwen35HexLayerOff::SlidingAttn { cap: sw_cap, .. } => {
                    out.layers.push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, sw_cap, true)));
                }
                Qwen35HexLayerOff::DeltaNet { .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; layout.conv_len],
                        s: vec![0.0; layout.s_len],
                    }));
                }
                Qwen35HexLayerOff::ShortConv { conv_len, .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; conv_len],
                        s: Vec::new(),
                    }));
                }
            }
        }
    } else {
        for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
            match *off {
                Qwen35HexLayerOff::FullAttn { .. } => match slot {
                    LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, cap, false),
                    _ => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, cap, false)),
                },
                Qwen35HexLayerOff::SlidingAttn { cap: sw_cap, .. } => match slot {
                    LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, sw_cap, true),
                    _ => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, sw_cap, true)),
                },
                Qwen35HexLayerOff::DeltaNet { .. } => match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(layout.conv_len, 0.0);
                        r.s.resize(layout.s_len, 0.0);
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; layout.conv_len],
                            s: vec![0.0; layout.s_len],
                        });
                    }
                },
                Qwen35HexLayerOff::ShortConv { conv_len, .. } => match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(conv_len, 0.0);
                        r.s.clear();
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; conv_len],
                            s: Vec::new(),
                        });
                    }
                },
            }
        }
    }

    enum Job<'a> {
        KvQ8 {
            src_bytes: &'a [u8],
            layer_cap: usize,
            sliding: bool,
            dst_q: &'a mut [u8],
            dst_sc: &'a mut [u16],
        },
        DeltaNet { conv_src: &'a [u8], s_src: &'a [u8], conv_dst: &'a mut [f32], s_dst: &'a mut [f32] },
        ShortConv { conv_src: &'a [u8], conv_dst: &'a mut [f32] },
    }

    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);
    for (off, out_slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
        match (off, out_slot) {
            (Qwen35HexLayerOff::FullAttn { k_off, v_off }, LayerState::KvQ8(kv)) => {
                if pos > 0 {
                    jobs.push(Job::KvQ8 {
                        src_bytes: &state_bytes[*k_off..*k_off + kv_bytes],
                        layer_cap: cap,
                        sliding: false,
                        dst_q: &mut kv.k,
                        dst_sc: &mut kv.k_sc,
                    });
                    jobs.push(Job::KvQ8 {
                        src_bytes: &state_bytes[*v_off..*v_off + kv_bytes],
                        layer_cap: cap,
                        sliding: false,
                        dst_q: &mut kv.v,
                        dst_sc: &mut kv.v_sc,
                    });
                }
            }
            (Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap: sw_cap }, LayerState::KvQ8(kv)) => {
                let sw_bytes = layout.kv_tensor_bytes_for_cap(*sw_cap);
                if pos > 0 {
                    jobs.push(Job::KvQ8 {
                        src_bytes: &state_bytes[*k_off..*k_off + sw_bytes],
                        layer_cap: *sw_cap,
                        sliding: true,
                        dst_q: &mut kv.k,
                        dst_sc: &mut kv.k_sc,
                    });
                    jobs.push(Job::KvQ8 {
                        src_bytes: &state_bytes[*v_off..*v_off + sw_bytes],
                        layer_cap: *sw_cap,
                        sliding: true,
                        dst_q: &mut kv.v,
                        dst_sc: &mut kv.v_sc,
                    });
                }
            }
            (Qwen35HexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                jobs.push(Job::DeltaNet {
                    conv_src: &state_bytes[*conv_off..*conv_off + conv_bytes],
                    s_src: &state_bytes[*s_off..*s_off + s_bytes],
                    conv_dst: &mut r.conv,
                    s_dst: &mut r.s,
                });
            }
            (Qwen35HexLayerOff::ShortConv { conv_off, conv_len }, LayerState::Recurrent(r)) => {
                let sc_bytes = *conv_len * 4;
                jobs.push(Job::ShortConv {
                    conv_src: &state_bytes[*conv_off..*conv_off + sc_bytes],
                    conv_dst: &mut r.conv,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvQ8 { src_bytes, layer_cap, sliding, dst_q, dst_sc } => {
            export_hex_q8_buf_to_planes(src_bytes, n_kv, hd, layer_cap, sliding, pos, dst_q, dst_sc);
        }
        Job::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
            copy_le_bytes_to_f32(s_src, s_dst);
        }
        Job::ShortConv { conv_src, conv_dst } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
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

    if logits.is_empty() {
        out.logits.clear();
    } else {
        out.logits.resize(logits.len(), 0.0);
        out.logits.copy_from_slice(logits);
    }
    Ok(())
}

/// Pure host-testable zero-conversion import of a pre-packed [`VhfTransferView`] into a Qwen3.5
/// Hexagon `state_ptr` byte buffer (`state_bytes`). Validates all shapes/bounds before writing
/// any byte; on error `state_bytes` is untouched.
///
/// Full-attention KV layers are copied with one contiguous `memcpy` per head (or per tensor when
/// contiguous), and DeltaNet `conv`/`s` tensors are copied directly as raw little-endian bytes.
pub fn import_qwen35_vhf_into_bytes(
    layout: &Qwen35HexStateLayout,
    state_bytes: &mut [u8],
    session_max_ctx: usize,
    view: &VhfTransferView<'_>,
) -> Result<(), String> {
    if view.arch != "qwen35" {
        return Err(format!("qwen35 hexagon vhf import: arch mismatch {:?} != \"qwen35\"", view.arch));
    }
    if layout.head_dim % 64 != 0 {
        return Err(format!("Hexagon Vhf KV requires head_dim % 64 == 0, got {}", layout.head_dim));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    let eff_cap = session_max_ctx.min(layout.kv_capacity);
    if view.pos > eff_cap {
        return Err(format!(
            "qwen35 hexagon vhf import: pos {} exceeds Hexagon effective max_ctx {} (session={}, model_cap={})",
            view.pos, eff_cap, session_max_ctx, layout.kv_capacity
        ));
    }
    if (view.pos as i64) + view.rope_delta < 0 {
        return Err(format!(
            "qwen35 hexagon vhf import: pos {} + rope_delta {} is negative",
            view.pos, view.rope_delta
        ));
    }
    if view.layers.len() != layout.layers.len() {
        return Err(format!(
            "qwen35 hexagon vhf import: layers len {} != expected {}",
            view.layers.len(),
            layout.layers.len()
        ));
    }
    if !view.logits.is_empty() && view.logits.len() != layout.vocab_size {
        return Err(format!(
            "qwen35 hexagon vhf import: logits len {} != vocab_size {}",
            view.logits.len(),
            layout.vocab_size
        ));
    }

    let pos = view.pos;
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    for (l, (off, ls)) in layout.layers.iter().zip(view.layers.iter()).enumerate() {
        match (off, ls) {
            (
                Qwen35HexLayerOff::FullAttn { .. },
                VhfLayerRef::Kv {
                    n_kv,
                    head_dim,
                    cap,
                    head_stride_slots,
                    live_slots,
                    sliding,
                    k,
                    v,
                },
            ) => {
                if layout.format != KvFormat::F16 {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} format mismatch (got VhfLayerRef::Kv F16, target expects {:?})",
                        layout.format
                    ));
                }
                if *n_kv != layout.n_kv || *head_dim != layout.head_dim {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} kv shape mismatch ({n_kv},{head_dim}) != ({},{})",
                        layout.n_kv, layout.head_dim
                    ));
                }
                if *sliding {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} full-attention must be linear (sliding == false)"
                    ));
                }
                if pos > *cap || *live_slots < pos || *head_stride_slots < pos {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} pos={pos} exceeds cap={cap}/live={live_slots}/stride={head_stride_slots}"
                    ));
                }
                let min_bytes = (*n_kv) * (*head_stride_slots) * (*head_dim) * 2;
                if k.len() < min_bytes || v.len() < min_bytes {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} kv bytes ({},{}) < expected {min_bytes}",
                        k.len(),
                        v.len()
                    ));
                }
            }
            (
                Qwen35HexLayerOff::FullAttn { .. },
                VhfLayerRef::KvQ8 {
                    n_kv,
                    head_dim,
                    cap,
                    head_stride_slots,
                    live_slots,
                    sliding,
                    k,
                    v,
                    k_sc,
                    v_sc,
                },
            ) => {
                if layout.format != KvFormat::Q8G32 {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} format mismatch (got VhfLayerRef::KvQ8, target expects {:?})",
                        layout.format
                    ));
                }
                if *n_kv != layout.n_kv || *head_dim != layout.head_dim {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} q8 kv shape mismatch ({n_kv},{head_dim}) != ({},{})",
                        layout.n_kv, layout.head_dim
                    ));
                }
                if *sliding {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} full-attention must be linear (sliding == false)"
                    ));
                }
                if pos > *cap || *live_slots < pos || *head_stride_slots < pos {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} pos={pos} exceeds cap={cap}/live={live_slots}/stride={head_stride_slots}"
                    ));
                }
                let min_q = (*n_kv) * (*head_stride_slots) * (*head_dim);
                let min_sc = (*n_kv) * (*head_stride_slots) * (*head_dim / 32) * 2;
                if k.len() < min_q || v.len() < min_q || k_sc.len() < min_sc || v_sc.len() < min_sc {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} q8 bytes (k={},v={},k_sc={},v_sc={}) < expected (q={min_q}, sc={min_sc})",
                        k.len(),
                        v.len(),
                        k_sc.len(),
                        v_sc.len()
                    ));
                }
            }
            (
                Qwen35HexLayerOff::SlidingAttn { cap: exp_cap, .. },
                VhfLayerRef::Kv {
                    n_kv,
                    head_dim,
                    cap,
                    head_stride_slots,
                    live_slots,
                    sliding,
                    k,
                    v,
                },
            ) => {
                if layout.format != KvFormat::F16 {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} format mismatch (got VhfLayerRef::Kv F16, target expects {:?})",
                        layout.format
                    ));
                }
                if *n_kv != layout.n_kv || *head_dim != layout.head_dim {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} sliding kv shape mismatch ({n_kv},{head_dim}) != ({},{})",
                        layout.n_kv, layout.head_dim
                    ));
                }
                if *sliding {
                    if pos > *cap && *cap < *exp_cap {
                        return Err(format!(
                            "qwen35 hexagon vhf import: layer {l} sliding src cap {cap} < dst cap {exp_cap} at pos {pos}"
                        ));
                    }
                } else if pos > *cap {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} sliding linear src cap {cap} < pos {pos}"
                    ));
                }
                let need = if *sliding { pos.min(*cap) } else { pos };
                if *live_slots < need || *head_stride_slots < need {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} sliding live={live_slots}/stride={head_stride_slots} < {need}"
                    ));
                }
                let min_bytes = (*n_kv) * (*head_stride_slots) * (*head_dim) * 2;
                if k.len() < min_bytes || v.len() < min_bytes {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} sliding kv bytes ({},{}) < expected {min_bytes}",
                        k.len(),
                        v.len()
                    ));
                }
            }
            (
                Qwen35HexLayerOff::SlidingAttn { cap: exp_cap, .. },
                VhfLayerRef::KvQ8 {
                    n_kv,
                    head_dim,
                    cap,
                    head_stride_slots,
                    live_slots,
                    sliding,
                    k,
                    v,
                    k_sc,
                    v_sc,
                },
            ) => {
                if layout.format != KvFormat::Q8G32 {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} format mismatch (got VhfLayerRef::KvQ8, target expects {:?})",
                        layout.format
                    ));
                }
                if *n_kv != layout.n_kv || *head_dim != layout.head_dim {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} sliding q8 kv shape mismatch ({n_kv},{head_dim}) != ({},{})",
                        layout.n_kv, layout.head_dim
                    ));
                }
                if *sliding {
                    if pos > *cap && *cap < *exp_cap {
                        return Err(format!(
                            "qwen35 hexagon vhf import: layer {l} sliding q8 src cap {cap} < dst cap {exp_cap} at pos {pos}"
                        ));
                    }
                } else if pos > *cap {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} sliding q8 linear src cap {cap} < pos {pos}"
                    ));
                }
                let need = if *sliding { pos.min(*cap) } else { pos };
                if *live_slots < need || *head_stride_slots < need {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} sliding q8 live={live_slots}/stride={head_stride_slots} < {need}"
                    ));
                }
                let min_q = (*n_kv) * (*head_stride_slots) * (*head_dim);
                let min_sc = (*n_kv) * (*head_stride_slots) * (*head_dim / 32) * 2;
                if k.len() < min_q || v.len() < min_q || k_sc.len() < min_sc || v_sc.len() < min_sc {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} sliding q8 bytes (k={},v={},k_sc={},v_sc={}) < expected (q={min_q}, sc={min_sc})",
                        k.len(),
                        v.len(),
                        k_sc.len(),
                        v_sc.len()
                    ));
                }
            }
            (
                Qwen35HexLayerOff::DeltaNet { .. },
                VhfLayerRef::Recurrent { conv_bytes: cb, s_bytes: sb },
            ) => {
                if cb.len() != conv_bytes || sb.len() != s_bytes {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} DeltaNet bytes (conv={}, s={}) != ({conv_bytes}, {s_bytes})",
                        cb.len(),
                        sb.len()
                    ));
                }
            }
            (
                Qwen35HexLayerOff::ShortConv { conv_len, .. },
                VhfLayerRef::Recurrent { conv_bytes: cb, s_bytes: sb },
            ) => {
                let sc_bytes = *conv_len * 4;
                if cb.len() != sc_bytes || !sb.is_empty() {
                    return Err(format!(
                        "qwen35 hexagon vhf import: layer {l} ShortConv bytes (conv={}, s={}) != ({sc_bytes}, 0)",
                        cb.len(),
                        sb.len()
                    ));
                }
            }
            (Qwen35HexLayerOff::FullAttn { .. } | Qwen35HexLayerOff::SlidingAttn { .. }, _) => {
                return Err(format!(
                    "qwen35 hexagon vhf import: layer {l} expected KV view matching {:?}",
                    layout.format
                ));
            }
            (Qwen35HexLayerOff::DeltaNet { .. } | Qwen35HexLayerOff::ShortConv { .. }, _) => {
                return Err(format!("qwen35 hexagon vhf import: layer {l} expected VhfLayerRef::Recurrent"));
            }
        }
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let dst_cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let row_bytes = hd * 2;

    enum Job<'a> {
        KvF16 {
            src: &'a [u8],
            src_cap: usize,
            src_stride: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            dst: &'a mut [u8],
        },
        KvQ8 {
            src_q: &'a [u8],
            src_sc: &'a [u8],
            src_cap: usize,
            src_stride: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            dst: &'a mut [u8],
        },
        DeltaNet { conv_src: &'a [u8], s_src: &'a [u8], conv_dst: &'a mut [u8], s_dst: &'a mut [u8] },
        ShortConv { conv_src: &'a [u8], conv_dst: &'a mut [u8] },
    }

    let mut rest = &mut state_bytes[..layout.total_bytes];
    let mut cursor = 0usize;
    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);

    for (off, ls) in layout.layers.iter().zip(view.layers.iter()) {
        match (off, ls) {
            (
                Qwen35HexLayerOff::FullAttn { k_off, v_off },
                VhfLayerRef::Kv { cap, head_stride_slots, sliding, k, v, .. },
            ) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    jobs.push(Job::KvF16 { src: k, src_cap: *cap, src_stride: *head_stride_slots, src_sliding: *sliding, dst_cap, dst_sliding: false, dst: k_dst });
                    jobs.push(Job::KvF16 { src: v, src_cap: *cap, src_stride: *head_stride_slots, src_sliding: *sliding, dst_cap, dst_sliding: false, dst: v_dst });
                }
            }
            (
                Qwen35HexLayerOff::FullAttn { k_off, v_off },
                VhfLayerRef::KvQ8 { cap, head_stride_slots, sliding, k, v, k_sc, v_sc, .. },
            ) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    jobs.push(Job::KvQ8 { src_q: k, src_sc: k_sc, src_cap: *cap, src_stride: *head_stride_slots, src_sliding: *sliding, dst_cap, dst_sliding: false, dst: k_dst });
                    jobs.push(Job::KvQ8 { src_q: v, src_sc: v_sc, src_cap: *cap, src_stride: *head_stride_slots, src_sliding: *sliding, dst_cap, dst_sliding: false, dst: v_dst });
                }
            }
            (
                Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap: sw_cap },
                VhfLayerRef::Kv { cap, head_stride_slots, sliding, k, v, .. },
            ) => {
                let sw_bytes = layout.kv_tensor_bytes_for_cap(*sw_cap);
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(sw_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + sw_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(sw_bytes);
                rest = tail;
                cursor = *v_off + sw_bytes;
                if pos > 0 {
                    jobs.push(Job::KvF16 { src: k, src_cap: *cap, src_stride: *head_stride_slots, src_sliding: *sliding, dst_cap: *sw_cap, dst_sliding: true, dst: k_dst });
                    jobs.push(Job::KvF16 { src: v, src_cap: *cap, src_stride: *head_stride_slots, src_sliding: *sliding, dst_cap: *sw_cap, dst_sliding: true, dst: v_dst });
                }
            }
            (
                Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap: sw_cap },
                VhfLayerRef::KvQ8 { cap, head_stride_slots, sliding, k, v, k_sc, v_sc, .. },
            ) => {
                let sw_bytes = layout.kv_tensor_bytes_for_cap(*sw_cap);
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(sw_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + sw_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(sw_bytes);
                rest = tail;
                cursor = *v_off + sw_bytes;
                if pos > 0 {
                    jobs.push(Job::KvQ8 { src_q: k, src_sc: k_sc, src_cap: *cap, src_stride: *head_stride_slots, src_sliding: *sliding, dst_cap: *sw_cap, dst_sliding: true, dst: k_dst });
                    jobs.push(Job::KvQ8 { src_q: v, src_sc: v_sc, src_cap: *cap, src_stride: *head_stride_slots, src_sliding: *sliding, dst_cap: *sw_cap, dst_sliding: true, dst: v_dst });
                }
            }
            (
                Qwen35HexLayerOff::DeltaNet { conv_off, s_off },
                VhfLayerRef::Recurrent { conv_bytes: cb, s_bytes: sb },
            ) => {
                let (_, after_pad1) = rest.split_at_mut(*conv_off - cursor);
                let (conv_dst, after_conv) = after_pad1.split_at_mut(conv_bytes);
                let (_, after_pad2) = after_conv.split_at_mut(*s_off - (*conv_off + conv_bytes));
                let (s_dst, tail) = after_pad2.split_at_mut(s_bytes);
                rest = tail;
                cursor = *s_off + s_bytes;
                jobs.push(Job::DeltaNet { conv_src: cb, s_src: sb, conv_dst, s_dst });
            }
            (
                Qwen35HexLayerOff::ShortConv { conv_off, conv_len },
                VhfLayerRef::Recurrent { conv_bytes: cb, .. },
            ) => {
                let sc_bytes = *conv_len * 4;
                let (_, after_pad) = rest.split_at_mut(*conv_off - cursor);
                let (conv_dst, tail) = after_pad.split_at_mut(sc_bytes);
                rest = tail;
                cursor = *conv_off + sc_bytes;
                jobs.push(Job::ShortConv { conv_src: cb, conv_dst });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvF16 { src, src_cap, src_stride, src_sliding, dst_cap: layer_dst_cap, dst_sliding, dst } => {
            let same_order = (src_cap == layer_dst_cap && src_sliding == dst_sliding)
                || (!dst_sliding && !src_sliding);
            if same_order {
                let live_slots = if dst_sliding { pos.min(layer_dst_cap) } else { pos };
                if n_kv == 1 || (live_slots == layer_dst_cap && src_stride == layer_dst_cap) {
                    let bytes = n_kv * live_slots * row_bytes;
                    dst[..bytes].copy_from_slice(&src[..bytes]);
                } else {
                    let copy_bytes = live_slots * row_bytes;
                    for h in 0..n_kv {
                        let so = h * src_stride * row_bytes;
                        let d_o = h * layer_dst_cap * row_bytes;
                        dst[d_o..d_o + copy_bytes].copy_from_slice(&src[so..so + copy_bytes]);
                    }
                }
            } else {
                let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
                let start = if dst_sliding { src_start.max(pos.saturating_sub(layer_dst_cap)) } else { src_start };
                let mut p = start;
                while p < pos {
                    let ss = if src_sliding { p % src_cap } else { p };
                    let ds = if dst_sliding { p % layer_dst_cap } else { p };
                    let max_s = if src_sliding { src_cap - ss } else { pos - p };
                    let max_d = if dst_sliding { layer_dst_cap - ds } else { pos - p };
                    let run = (pos - p).min(max_s).min(max_d);
                    let run_bytes = run * row_bytes;
                    for h in 0..n_kv {
                        let so = (h * src_stride + ss) * row_bytes;
                        let d_o = (h * layer_dst_cap + ds) * row_bytes;
                        dst[d_o..d_o + run_bytes].copy_from_slice(&src[so..so + run_bytes]);
                    }
                    p += run;
                }
            }
        }
        Job::KvQ8 { src_q, src_sc, src_cap, src_stride, src_sliding, dst_cap: layer_dst_cap, dst_sliding, dst } => {
            copy_q8g32_planes_to_hex_buf(
                src_q, src_sc, n_kv, hd, src_cap, src_stride, src_sliding, layer_dst_cap, dst_sliding, pos, dst,
            );
        }
        Job::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
            conv_dst.copy_from_slice(conv_src);
            s_dst.copy_from_slice(s_src);
        }
        Job::ShortConv { conv_src, conv_dst } => {
            conv_dst.copy_from_slice(conv_src);
        }
    };

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(4)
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

    Ok(())
}

/// Build zero-copy borrowed [`VhfLayerRef`] views directly over Qwen3.5 Hexagon `state_ptr` bytes.
pub fn build_qwen35_hexagon_vhf_layers<'a>(
    layout: &Qwen35HexStateLayout,
    state_bytes: &'a [u8],
    pos: usize,
) -> Result<Vec<VhfLayerRef<'a>>, String> {
    if layout.head_dim % 64 != 0 {
        return Err(format!("Hexagon Vhf KV requires head_dim % 64 == 0, got {}", layout.head_dim));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    if pos > layout.kv_capacity {
        return Err(format!("pos {pos} exceeds Hexagon kv_capacity {}", layout.kv_capacity));
    }
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let mut layers = Vec::with_capacity(layout.layers.len());
    for off in &layout.layers {
        match *off {
            Qwen35HexLayerOff::FullAttn { k_off, v_off } => match layout.format {
                KvFormat::F16 => {
                    layers.push(VhfLayerRef::Kv {
                        n_kv: layout.n_kv,
                        head_dim: layout.head_dim,
                        cap: layout.kv_capacity,
                        head_stride_slots: layout.kv_capacity,
                        live_slots: pos,
                        sliding: false,
                        k: &state_bytes[k_off..k_off + kv_bytes],
                        v: &state_bytes[v_off..v_off + kv_bytes],
                    });
                }
                KvFormat::Q8G32 => {
                    let q_bytes = layout.n_kv * layout.kv_capacity * layout.head_dim;
                    let sc_off = kv_q8_scale_offset(layout.n_kv, layout.kv_capacity, layout.head_dim);
                    let sc_bytes = layout.n_kv * layout.kv_capacity * (layout.head_dim / 32) * 2;
                    layers.push(VhfLayerRef::KvQ8 {
                        n_kv: layout.n_kv,
                        head_dim: layout.head_dim,
                        cap: layout.kv_capacity,
                        head_stride_slots: layout.kv_capacity,
                        live_slots: pos,
                        sliding: false,
                        k: &state_bytes[k_off..k_off + q_bytes],
                        v: &state_bytes[v_off..v_off + q_bytes],
                        k_sc: &state_bytes[k_off + sc_off..k_off + sc_off + sc_bytes],
                        v_sc: &state_bytes[v_off + sc_off..v_off + sc_off + sc_bytes],
                    });
                }
            },
            Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap } => match layout.format {
                KvFormat::F16 => {
                    let sw_bytes = layout.kv_tensor_bytes_for_cap(cap);
                    layers.push(VhfLayerRef::Kv {
                        n_kv: layout.n_kv,
                        head_dim: layout.head_dim,
                        cap,
                        head_stride_slots: cap,
                        live_slots: pos.min(cap),
                        sliding: true,
                        k: &state_bytes[k_off..k_off + sw_bytes],
                        v: &state_bytes[v_off..v_off + sw_bytes],
                    });
                }
                KvFormat::Q8G32 => {
                    let q_bytes = layout.n_kv * cap * layout.head_dim;
                    let sc_off = kv_q8_scale_offset(layout.n_kv, cap, layout.head_dim);
                    let sc_bytes = layout.n_kv * cap * (layout.head_dim / 32) * 2;
                    layers.push(VhfLayerRef::KvQ8 {
                        n_kv: layout.n_kv,
                        head_dim: layout.head_dim,
                        cap,
                        head_stride_slots: cap,
                        live_slots: pos.min(cap),
                        sliding: true,
                        k: &state_bytes[k_off..k_off + q_bytes],
                        v: &state_bytes[v_off..v_off + q_bytes],
                        k_sc: &state_bytes[k_off + sc_off..k_off + sc_off + sc_bytes],
                        v_sc: &state_bytes[v_off + sc_off..v_off + sc_off + sc_bytes],
                    });
                }
            },
            Qwen35HexLayerOff::DeltaNet { conv_off, s_off } => {
                layers.push(VhfLayerRef::Recurrent {
                    conv_bytes: &state_bytes[conv_off..conv_off + conv_bytes],
                    s_bytes: &state_bytes[s_off..s_off + s_bytes],
                });
            }
            Qwen35HexLayerOff::ShortConv { conv_off, conv_len } => {
                let sc_bytes = conv_len * 4;
                layers.push(VhfLayerRef::Recurrent {
                    conv_bytes: &state_bytes[conv_off..conv_off + sc_bytes],
                    s_bytes: &[],
                });
            }
        }
    }
    Ok(layers)
}

#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct AegonAuxTapCfg {
    pub tap_buf_dsp_va: u32,
    pub row_stride_f32: u32,
    pub hs: u32,
    pub num_taps: u32,
    pub tap_layers: [u32; AEGON_AUX_TAP_MAX_LAYERS],
}
const _: () = assert!(std::mem::size_of::<AegonAuxTapCfg>() == 48);

/// Tracks which session (`session_id >= 1`, or `0` when DSP `g_aux_tap` is disabled) owns the
/// global DSP `g_aux_tap` register on a shared [`Qwen35HexagonModel`] handle.
///
/// In the normal single-session case (with or without taps), `ensure_active` executes a single
/// `AtomicU64::load(Acquire)` and performs zero mutex or FastRPC calls.
#[doc(hidden)]
pub struct AuxTapOwnerTracker {
    next_id: AtomicU64,
    owner: AtomicU64,
    lock: Mutex<()>,
}

impl AuxTapOwnerTracker {
    pub fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            owner: AtomicU64::new(0),
            lock: Mutex::new(()),
        }
    }

    pub fn alloc_session_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn current_owner(&self) -> u64 {
        self.owner.load(Ordering::Acquire)
    }

    /// Ensure DSP `g_aux_tap` reflects `session_id`'s desired config (`Some(cfg)` or `None` for
    /// disabled) before running a DSP forward/verify/prefill step.
    pub fn ensure_active<F>(
        &self,
        session_id: u64,
        desired: Option<&AegonAuxTapCfg>,
        mut send: F,
    ) -> Result<(), String>
    where
        F: FnMut(&AegonAuxTapCfg) -> Result<(), String>,
    {
        let want_owner = if desired.is_some() { session_id } else { 0 };
        if self.owner.load(Ordering::Acquire) == want_owner {
            return Ok(());
        }
        let _guard = self.lock.lock().unwrap();
        if self.owner.load(Ordering::Acquire) == want_owner {
            return Ok(());
        }
        let zero = AegonAuxTapCfg::default();
        let cfg = desired.unwrap_or(&zero);
        send(cfg)?;
        self.owner.store(want_owner, Ordering::Release);
        Ok(())
    }

    /// Disable DSP `g_aux_tap` only if `session_id` currently owns it (called before freeing a
    /// session's tap rpcmem on `set_aux_hidden_layers` or `Drop`). Leaves another session's active
    /// tap completely untouched.
    pub fn release_if_owner<F>(&self, session_id: u64, mut send: F) -> Result<(), String>
    where
        F: FnMut(&AegonAuxTapCfg) -> Result<(), String>,
    {
        if self.owner.load(Ordering::Acquire) != session_id {
            return Ok(());
        }
        let _guard = self.lock.lock().unwrap();
        if self.owner.load(Ordering::Acquire) != session_id {
            return Ok(());
        }
        let zero = AegonAuxTapCfg::default();
        send(&zero)?;
        self.owner.store(0, Ordering::Release);
        Ok(())
    }

    /// Install a newly configured tap for `session_id` and mark it as current owner.
    pub fn install<F>(
        &self,
        session_id: u64,
        cfg: &AegonAuxTapCfg,
        mut send: F,
    ) -> Result<(), String>
    where
        F: FnMut(&AegonAuxTapCfg) -> Result<(), String>,
    {
        let _guard = self.lock.lock().unwrap();
        send(cfg)?;
        self.owner.store(session_id, Ordering::Release);
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen35LayerDesc {
    layer_idx: u32,
    is_full_attn: u32,
    attn_norm_off: u32,
    post_attn_norm_off: u32,
    // DeltaNet / ShortConv offsets
    qkv_qs_off: u32,
    qkv_sc_off: u32,
    gate_dn_qs_off: u32,
    gate_dn_sc_off: u32,
    ssm_out_qs_off: u32,
    ssm_out_sc_off: u32,
    ssm_alpha_f32_off: u32,
    ssm_beta_f32_off: u32,
    ssm_conv1d_off: u32,
    ssm_a_off: u32,
    ssm_dt_bias_off: u32,
    ssm_norm_off: u32,
    state_conv_off: u32,
    state_s_off: u32,
    snap_conv_off: u32,
    snap_s_off: u32,
    // Full / Sliding Attention offsets
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    // SwiGLU MLP offsets
    ffn_gate_qs_off: u32,
    ffn_gate_sc_off: u32,
    ffn_up_qs_off: u32,
    ffn_up_sc_off: u32,
    ffn_down_qs_off: u32,
    ffn_down_sc_off: u32,
    q3_mask: u32,
    qkv_hi_off: u32,
    gate_dn_hi_off: u32,
    ssm_out_hi_off: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    ffn_gate_hi_off: u32,
    ffn_up_hi_off: u32,
    ffn_down_hi_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    post_op_norm_off: u32,
    post_ffn_norm_off: u32,
    head_gate_f32_off: u32,
}
const _: () = assert!(std::mem::size_of::<Qwen35LayerDesc>() == 216);

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen35SlabDesc {
    num_layers: u32,
    pos: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    ssm_num_k_heads: u32,
    ssm_num_v_heads: u32,
    ssm_state_size: u32,
    ssm_inner_size: u32,
    kv_capacity: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    state_dsp_va: u32,
    snap_dsp_va: u32,
    snap_step_stride: u32,
    attention_scale: f32,
    flags: u32,
    conv_kernel: u32,
    sliding_window: u32,
    layers: [Qwen35LayerDesc; MAX_SLAB_LAYERS],
}
const _: () = assert!(std::mem::size_of::<Qwen35SlabDesc>() == 88 + MAX_SLAB_LAYERS * 216);

const MAX_RESTORE_ENTRIES: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Qwen35RestoreEntry {
    pub dst_off: u32,
    pub src_off: u32,
    pub n_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen35RestoreDesc {
    state_dsp_va: u32,
    snap_slot_dsp_va: u32,
    num_entries: u32,
    _pad: u32,
    entries: [Qwen35RestoreEntry; MAX_RESTORE_ENTRIES],
}
const _: () = {
    assert!(
        std::mem::size_of::<Qwen35RestoreEntry>() == 12,
        "Qwen35RestoreEntry must match DSP memcpy_entry_t (12 bytes)"
    );
    assert!(
        std::mem::size_of::<Qwen35RestoreDesc>() == 16 + MAX_RESTORE_ENTRIES * 12,
        "Qwen35RestoreDesc must match DSP qwen35_restore_desc_t"
    );
};

struct Qwen35RpcSlab {
    ptr: *mut u8,
    size: usize,
    dsp_va: u64,
    desc_template: Qwen35SlabDesc,
}

unsafe impl Send for Qwen35RpcSlab {}
unsafe impl Sync for Qwen35RpcSlab {}

struct MoeTrunkSlab {
    ptr: *mut u8,
    size: usize,
    dsp_va: u64,
}

unsafe impl Send for MoeTrunkSlab {}
unsafe impl Sync for MoeTrunkSlab {}

/// Compact 8-bit sigmoid+bias router for L+1 lookahead prefetch on GqaDense+MoE models.
/// Predictions only influence early expert prefetching, never the DSP-computed routing.
pub(crate) struct BiasRouterI8 {
    weights: Vec<i8>,
    scales: Vec<f32>,
    bias: Vec<f32>,
    hidden_size: usize,
    num_experts: usize,
}

impl BiasRouterI8 {
    pub(crate) fn new(router_w: &[f32], bias: Option<&[f32]>, num_experts: usize) -> Self {
        let hidden_size = router_w.len() / num_experts.max(1);
        let mut weights = Vec::with_capacity(num_experts * hidden_size);
        let mut scales = Vec::with_capacity(num_experts);
        for row in router_w.chunks_exact(hidden_size.max(1)).take(num_experts) {
            let scale = row.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30) / 127.0;
            weights.extend(row.iter().map(|v| (v / scale).round() as i8));
            scales.push(scale);
        }
        let bias = bias
            .filter(|b| b.len() >= num_experts)
            .map(|b| b[..num_experts].to_vec())
            .unwrap_or_default();
        Self {
            weights,
            scales,
            bias,
            hidden_size,
            num_experts,
        }
    }

    pub(crate) fn predict_batch(
        &self,
        hidden_b: &[f32],
        batch: usize,
        top_k: usize,
        max_candidates: usize,
        out_eids: &mut Vec<u32>,
        scratch: &mut Vec<i16>,
    ) {
        out_eids.clear();
        let n_exp = self.num_experts;
        let hs = self.hidden_size;
        if batch == 0 || top_k == 0 || max_candidates == 0 || n_exp == 0 || hs == 0 {
            return;
        }
        let k = top_k.min(n_exp).min(16);
        scratch.resize(hs, 0);
        let mut vote_cnt = vec![0u16; n_exp];
        let mut vote_sum = vec![0.0f32; n_exp];
        let mut top: [(u32, f32); 16] = [(0, f32::NEG_INFINITY); 16];

        for t in 0..batch {
            let h = &hidden_b[t * hs..(t + 1) * hs];
            let max_abs = h.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
            let x_scale = max_abs / 127.0;
            let inv_x = 127.0 / max_abs;
            for (dst, &v) in scratch.iter_mut().zip(h.iter()) {
                *dst = (v * inv_x).round() as i16;
            }

            top[..k].fill((u32::MAX, f32::NEG_INFINITY));
            for e in 0..n_exp {
                let row = &self.weights[e * hs..(e + 1) * hs];
                let mut acc = 0i32;
                for (&w, &x) in row.iter().zip(scratch.iter()) {
                    acc += (w as i32) * (x as i32);
                }
                let logit = (acc as f32) * self.scales[e] * x_scale;
                let mut score = 1.0f32 / (1.0f32 + (-logit).exp());
                if !self.bias.is_empty() {
                    score += self.bias[e];
                }
                let last = top[k - 1];
                if score > last.1 || (score == last.1 && (e as u32) < last.0) {
                    let mut pos = k - 1;
                    while pos > 0 {
                        let prev = top[pos - 1];
                        if score > prev.1 || (score == prev.1 && (e as u32) < prev.0) {
                            top[pos] = prev;
                            pos -= 1;
                        } else {
                            break;
                        }
                    }
                    top[pos] = (e as u32, score);
                }
            }
            for &(eid, sc) in &top[..k] {
                let idx = eid as usize;
                if idx < n_exp {
                    vote_cnt[idx] = vote_cnt[idx].saturating_add(1);
                    vote_sum[idx] += sc;
                }
            }
        }

        let mut ranked: Vec<(u32, u16, f32)> = (0..n_exp)
            .filter_map(|e| (vote_cnt[e] > 0).then_some((e as u32, vote_cnt[e], vote_sum[e])))
            .collect();
        ranked.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        for &(eid, _, _) in ranked.iter().take(max_candidates) {
            out_eids.push(eid);
        }
    }
}

struct Qwen35MoeModelData {
    moe_cfg: MoeFfnConfig,
    trunk_slabs: Vec<MoeTrunkSlab>,
    /// Indexed by `layer - moe_cfg.first_moe_layer`.
    layer_descs: Vec<Qwen4LayerDesc>,
    /// Indexed by `layer - moe_cfg.first_moe_layer`.
    expert_names: Vec<ExpertNames>,
    max_expert_bytes: usize,
    /// Indexed by `layer - moe_cfg.first_moe_layer`.
    lookahead_routers: Vec<BiasRouterI8>,
}

#[inline]
fn q35_moe_align128(x: usize) -> usize {
    (x + 127) & !127
}

/// Checks whether a batched Method 16 pass of `batch` tokens fits inside the DSP's
/// `g_prefill_l2` scratch buffer (`Q4P_OFF_SCRATCH = 1700 KB`), including canonical
/// `[batch][top_k][hs]` f32 MoE reduction (`5888 KB` total so `use_canonical == 1`).
pub(crate) fn q35_moe_batch_fits_l2(cfg: &Qwen35Config, moe: &MoeFfnConfig, batch: usize) -> bool {
    const L2_BYTES: usize = 4096 * 1024;
    const CANONICAL_L2_BYTES: usize = 5888 * 1024;
    const OFF_SCRATCH: usize = 1700 * 1024;
    if batch == 0 || batch > Q4_PREFILL_MAX_B {
        return false;
    }
    let hs = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let q_bytes = q35_moe_align128(batch * q_dim * 4);
    let kv_bytes = q35_moe_align128(batch * kv_dim * 4);
    let hs_bytes = q35_moe_align128(batch * hs * 4);

    if cfg.gated_attention {
        let q_gate_bytes = q35_moe_align128(batch * q_dim * 2 * 4);
        let rope_end = OFF_SCRATCH + q_gate_bytes + 2 * kv_bytes + 2 * q_bytes;
        let out_end = OFF_SCRATCH + q_bytes + hs_bytes;
        if rope_end > L2_BYTES || out_end > L2_BYTES {
            return false;
        }
    } else {
        let attn_end = OFF_SCRATCH + 2 * q_bytes + 2 * kv_bytes;
        if attn_end > L2_BYTES || OFF_SCRATCH + hs_bytes > L2_BYTES {
            return false;
        }
    }

    if cfg.conv_mix.as_ref().is_some_and(|m| m.layer_kinds.contains(&DenseLayerKind::ShortConv)) {
        let sc_end = OFF_SCRATCH + q35_moe_align128(batch * 3 * hs * 4) + hs_bytes;
        if sc_end > L2_BYTES {
            return false;
        }
    }

    let r_end = OFF_SCRATCH
        + q35_moe_align128(batch * moe.num_experts * 4)
        + 2 * q35_moe_align128(batch * moe.shared_intermediate * 4);
    let exp_out_end = OFF_SCRATCH + q35_moe_align128(batch * moe.top_k * hs * 4);
    r_end <= L2_BYTES && exp_out_end <= CANONICAL_L2_BYTES
}

pub(crate) fn compute_q35_moe_max_prefill_batch(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    cache_slots: usize,
    requested_b: usize,
) -> usize {
    let cap_b = requested_b.clamp(1, Q4_PREFILL_MAX_B);
    for b in (1..=cap_b).rev() {
        let max_uniq = (b * moe.top_k).min(moe.num_experts);
        if max_uniq + 16 <= cache_slots && q35_moe_batch_fits_l2(cfg, moe, b) {
            return b;
        }
    }
    1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlidingRestoreLayer {
    pub kv_k_off: u32,
    pub kv_v_off: u32,
    pub snap_k_off: u32,
    pub snap_v_off: u32,
    pub cap: usize,
}

/// Build DSP Method 18 restore entries for all sliding-window layers overwritten at `abs_pos`.
///
/// In `KvFormat::F16`: emits 2 entries per `(layer, head)` (K row, V row, `head_dim * 2` bytes).
/// In `KvFormat::Q8G32`: emits 4 entries per `(layer, head)` (K q row + K scale row, V q row +
/// V scale row), matching the Q8 snapshot layout in `COMMON.md`.
pub fn build_sliding_restore_entries(
    layers: &[SlidingRestoreLayer],
    fmt: KvFormat,
    n_kv: usize,
    hd: usize,
    abs_pos: usize,
    out: &mut Vec<Qwen35RestoreEntry>,
) {
    out.clear();
    for sl in layers {
        if abs_pos < sl.cap {
            continue;
        }
        let ring_slot = abs_pos % sl.cap;
        match fmt {
            KvFormat::F16 => {
                let row_bytes = (hd * 2) as u32;
                for head in 0..n_kv {
                    let kv_off_bytes = ((head * sl.cap + ring_slot) * hd * 2) as u32;
                    let sn_off_bytes = (head * hd * 2) as u32;
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_k_off + kv_off_bytes,
                        src_off: sl.snap_k_off + sn_off_bytes,
                        n_bytes: row_bytes,
                    });
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_v_off + kv_off_bytes,
                        src_off: sl.snap_v_off + sn_off_bytes,
                        n_bytes: row_bytes,
                    });
                }
            }
            KvFormat::Q8G32 => {
                let q_row_bytes = hd as u32;
                let sc_row_bytes = ((hd / 32) * 2) as u32;
                let kv_sc_base = kv_q8_scale_offset(n_kv, sl.cap, hd) as u32;
                let sn_sc_base = kv_q8_scale_offset(n_kv, 1, hd) as u32;
                for head in 0..n_kv {
                    let kv_q_off = ((head * sl.cap + ring_slot) * hd) as u32;
                    let sn_q_off = (head * hd) as u32;
                    let kv_sc_off = kv_sc_base + ((head * sl.cap + ring_slot) * (hd / 32) * 2) as u32;
                    let sn_sc_off = sn_sc_base + (head * (hd / 32) * 2) as u32;
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_k_off + kv_q_off,
                        src_off: sl.snap_k_off + sn_q_off,
                        n_bytes: q_row_bytes,
                    });
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_k_off + kv_sc_off,
                        src_off: sl.snap_k_off + sn_sc_off,
                        n_bytes: sc_row_bytes,
                    });
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_v_off + kv_q_off,
                        src_off: sl.snap_v_off + sn_q_off,
                        n_bytes: q_row_bytes,
                    });
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_v_off + kv_sc_off,
                        src_off: sl.snap_v_off + sn_sc_off,
                        n_bytes: sc_row_bytes,
                    });
                }
            }
        }
    }
}

pub struct Qwen35HexagonModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    pub dsp_threads: u32,
    pub power_vote_mask: u32,
    dsp_lease: DspResourceLease,
    slabs: Vec<Qwen35RpcSlab>,
    moe: Option<Qwen35MoeModelData>,
    lm_head_name: String,
    lm_head_ptr: *mut u8,
    lm_head_size: usize,
    lm_head_dsp_va: u64,
    lm_head_sc_off: u32,
    lm_head_hi_off: u32,
    lm_head_is_q3: bool,
    pub(crate) lm_head_striped: bool,
    meta_ptr: *mut u8,
    meta_size: usize,
    meta_dsp_va: u64,
    meta_final_norm_off: u32,
    kv_format: KvFormat,
    state_layout: Qwen35HexStateLayout,
    state_total_bytes: usize,
    max_verify_batch: usize,
    snap_step_stride: usize,
    layer_snap_offs: Vec<(u32, u32)>,
    restore_entries: Vec<Qwen35RestoreEntry>,
    sliding_restore_layers: Vec<SlidingRestoreLayer>,
    static_mapped_bytes: u64,
    model_pinned_bytes: u64,
    mem_avail_at_load: Option<u64>,
    aux_tap_tracker: AuxTapOwnerTracker,
    final_norm: Vec<f32>,
    inv_freq: Vec<f32>,
    sliding_inv_freq: Option<Vec<f32>>,
}

unsafe impl Send for Qwen35HexagonModel {}
unsafe impl Sync for Qwen35HexagonModel {}

struct Qwen35WeightBreakdown {
    total_slab_bytes: u64,
    lm_head_size: usize,
    meta_size: usize,
    has_moe: bool,
    total_model_experts: usize,
    slot_stride: u64,
    min_cache_bytes: u64,
    max_model_bytes: u64,
    moe_expert_names: Vec<ExpertNames>,
    moe_max_expert_bytes: usize,
}

fn qwen35_static_weight_breakdown(
    weights: &WeightSource,
    cfg: &Qwen35Config,
) -> Result<Qwen35WeightBreakdown, String> {
    let lm_head_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };

    let qkv_dim = cfg.ssm_qkv_dim();
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let q_rows = cfg.attn_q_rows();
    let hs = cfg.hidden_size;
    let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
    let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);

    let dense_layer_end = cfg
        .moe
        .as_ref()
        .map(|m| m.first_moe_layer.min(cfg.num_hidden_layers))
        .unwrap_or(cfg.num_hidden_layers);
    let has_moe = cfg
        .moe
        .as_ref()
        .is_some_and(|m| m.first_moe_layer < cfg.num_hidden_layers);

    let mut total_slab_bytes = 0u64;
    let mut num_dense_slabs = 0usize;
    let alloc_f32 = |cur: &mut u64, name: &str| -> Result<(), String> {
        let len = weights.f32_vec_bytes(name)? as u64;
        *cur = align_up(*cur, DATA_ALIGN);
        *cur += len;
        Ok(())
    };

    let mut start = 0usize;
    while start < dense_layer_end {
        let end = (start + LAYERS_PER_SLAB).min(dense_layer_end);
        let mut cursor = 0u64;
        for l in start..end {
            let p = format!("blk.{l}");
            let kind = cfg.layer_kind(l);
            alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?;
            alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?;
            if sandwich_norm {
                alloc_f32(&mut cursor, &format!("{p}.post_op_norm.weight"))?;
                alloc_f32(&mut cursor, &format!("{p}.post_ffn_norm.weight"))?;
            }
            match kind {
                DenseLayerKind::DeltaNet => {
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_qkv.weight"), qkv_dim, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_gate.weight"), cfg.ssm_inner_size, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ssm_out.weight"), hs, cfg.ssm_inner_size)?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_alpha.weight"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_beta.weight"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
                }
                DenseLayerKind::ShortConv => {
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.shortconv.in_proj.weight"), 3 * hs, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.shortconv.out_proj.weight"), hs, hs)?;
                    alloc_f32(&mut cursor, &format!("{p}.shortconv.conv.weight"))?;
                }
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    if cfg.qk_norm {
                        alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                        alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                    }
                    if head_gate_enabled {
                        alloc_f32(&mut cursor, &format!("{p}.attn_head_gate.weight"))?;
                    }
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_q.weight"), q_rows, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_k.weight"), kv_dim, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_v.weight"), kv_dim, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_output.weight"), hs, q_dim)?;
                }
            }
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_gate.weight"), cfg.intermediate_size, hs)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_up.weight"), cfg.intermediate_size, hs)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_down.weight"), hs, cfg.intermediate_size)?;
        }
        total_slab_bytes = total_slab_bytes.saturating_add(align_up(cursor, 4096));
        num_dense_slabs += 1;
        start = end;
    }

    let mut moe_max_expert_bytes = 0usize;
    let mut moe_expert_names = Vec::new();
    if has_moe {
        let moe = cfg.moe.as_ref().unwrap();
        let sh_inter = moe.shared_intermediate;
        let mut mstart = dense_layer_end;
        while mstart < cfg.num_hidden_layers {
            let mend = (mstart + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let mut cursor = 0u64;
            for l in mstart..mend {
                let p = format!("blk.{l}");
                let is_sc = cfg.layer_kind(l) == DenseLayerKind::ShortConv;
                alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?;
                alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?;
                if is_sc {
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.shortconv.in_proj.weight"), 3 * hs, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.shortconv.out_proj.weight"), hs, hs)?;
                    alloc_f32(&mut cursor, &format!("{p}.shortconv.conv.weight"))?;
                } else {
                    if cfg.qk_norm {
                        alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                        alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                    }
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_q.weight"), q_rows, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_k.weight"), kv_dim, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_v.weight"), kv_dim, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_output.weight"), hs, q_dim)?;
                }
                alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp.weight"))?;
                let bias_name = format!("{p}.exp_probs_b.bias");
                if weights.has_tensor(&bias_name) {
                    alloc_f32(&mut cursor, &bias_name)?;
                }
                if sh_inter > 0 {
                    let shg_name = format!("{p}.ffn_gate_inp_shexp.weight");
                    if weights.has_tensor(&shg_name) {
                        alloc_f32(&mut cursor, &shg_name)?;
                    }
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_gate_shexp.weight"), sh_inter, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_up_shexp.weight"), sh_inter, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_down_shexp.weight"), hs, sh_inter)?;
                }
                let en = inspect_qwen35_moe_layer_experts(weights, &cfg, moe, l)?;
                moe_max_expert_bytes = moe_max_expert_bytes.max(en.max_payload_bytes());
                moe_expert_names.push(en);
            }
            total_slab_bytes = total_slab_bytes.saturating_add(align_up(cursor, 4096));
            mstart = mend;
        }
        if moe_expert_names.iter().all(|en| en.is_aegon()) {
            moe_max_expert_bytes = moe_max_expert_bytes
                .max(weights.max_expert_bytes())
                .max(weights.max_expert_padded_bytes());
        }
    }

    let lm_head_size = if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
        && weights.hadamard_log2(lm_head_name) == 0
        && !weights.is_q2_g32(lm_head_name)
        && !weights.is_q2_g64(lm_head_name)
    {
        let lm_is_q3 = hs >= 512 && hs % 512 == 0 && weights.is_q3_g32(lm_head_name);
        let sz_res = if lm_is_q3 {
            weights.q3_soa_size_bytes(lm_head_name)
        } else {
            weights.q4_soa_size_bytes(lm_head_name)
        };
        sz_res.map(|sz| align_up(sz as u64, 4096) as usize).unwrap_or(0)
    } else {
        0
    };

    let meta_size = if !has_moe && num_dense_slabs > 0 {
        let descs_bytes = num_dense_slabs * std::mem::size_of::<Qwen35SlabDesc>();
        let fn_off = align_up(descs_bytes as u64, 128) as usize;
        let fn_bytes = hs * std::mem::size_of::<f32>();
        align_up((fn_off + fn_bytes) as u64, 4096) as usize
    } else {
        0
    };

    let (total_model_experts, slot_stride, min_cache_bytes, max_model_bytes) = if has_moe {
        let moe = cfg.moe.as_ref().unwrap();
        let n_moe_layers = cfg.num_hidden_layers.saturating_sub(moe.first_moe_layer);
        let total_exps = n_moe_layers.saturating_mul(moe.num_experts);
        let stride = align_up((moe_max_expert_bytes + 128) as u64, 4096);
        let floor_slots = (moe.top_k * 2).max(32).min(total_exps.max(1));
        let floor_b = (floor_slots as u64).saturating_mul(stride);
        let max_b = (total_exps as u64).saturating_mul(stride);
        let min_b = MOE_MIN_EXPERT_CACHE_BYTES.max(floor_b).min(max_b);
        (total_exps, stride, min_b, max_b)
    } else {
        (0, 0, 0, 0)
    };

    Ok(Qwen35WeightBreakdown {
        total_slab_bytes,
        lm_head_size,
        meta_size,
        has_moe,
        total_model_experts,
        slot_stride,
        min_cache_bytes,
        max_model_bytes,
        moe_expert_names,
        moe_max_expert_bytes,
    })
}

/// Largest Qwen3.5 / GqaDense / LFM / MiniCPM5 context (multiple of 256) whose mapped DSP memory
/// fits inside its VA window (`hexagon_window_bytes`) together with weights, verify snapshots,
/// `StepLinkMem`, minimum MoE expert cache (for MoE models), `drafter_reserve_bytes`, and the
/// commit `737e722` dynamic VA reserve. Metadata-only (zero weight reads or allocations).
pub fn max_hexagon_ctx(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
) -> Result<usize, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    validate_qwen35_hexagon_config(&cfg)?;
    validate_qwen35_hexagon_norm_quant_tails(&cfg, weights)?;
    let wb = qwen35_static_weight_breakdown(weights, &cfg)?;
    let max_b = max_verify_batch_for_config(&cfg);
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        max_b,
        Q4_PREFILL_MAX_B,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let step_link_bytes = if wb.has_moe {
        align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096)
    } else {
        0
    };
    let include_lm = wb.has_moe;
    let fixed_bytes = wb
        .total_slab_bytes
        .saturating_add(if include_lm { wb.lm_head_size as u64 } else { 0 })
        .saturating_add(wb.meta_size as u64)
        .saturating_add(step_link_bytes)
        .saturating_add(wb.min_cache_bytes)
        .saturating_add(va_reserve)
        .saturating_add(drafter_reserve_bytes);
    let ceiling = max_ctx_ceiling(weights, fmt);
    Ok(binary_search_max_ctx(ceiling, |ctx| {
        let st = Qwen35HexStateLayout::from_config_with_format(&cfg, ctx, fmt);
        let (_, _, snap_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, ctx, fmt);
        fixed_bytes
            .saturating_add(st.total_bytes as u64)
            .saturating_add(snap_bytes)
            <= hexagon_window_bytes(wb.has_moe)
    }))
}

/// Largest Qwen3.5 / GqaDense / LFM / MiniCPM5 context (multiple of 256,
/// `<= max_hexagon_ctx(weights, fmt, 0)`) for which optional DSP `lm_head` mapping is still
/// attempted by [`Qwen35HexagonModel::load`] and counted by
/// [`planned_qwen35_hexagon_bytes_with_format`]. Metadata-only.
pub fn dsp_lm_head_max_ctx(weights: &WeightSource, fmt: KvFormat) -> Result<usize, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    validate_qwen35_hexagon_config(&cfg)?;
    validate_qwen35_hexagon_norm_quant_tails(&cfg, weights)?;
    let wb = qwen35_static_weight_breakdown(weights, &cfg)?;
    let max_fit = max_hexagon_ctx(weights, fmt, 0)?;
    if max_fit == 0 || wb.lm_head_size == 0 {
        return Ok(0);
    }
    if wb.has_moe {
        return Ok(max_fit);
    }
    let max_b = max_verify_batch_for_config(&cfg);
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        max_b,
        Q4_PREFILL_MAX_B,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let legacy_st = Qwen35HexStateLayout::from_config_with_format(
        &cfg,
        crate::HEXAGON_LEGACY_DEFAULT_CTX,
        KvFormat::F16,
    );
    let (_, _, legacy_snap) = qwen35_snap_budget_bytes_with_format(
        &cfg,
        crate::HEXAGON_LEGACY_DEFAULT_CTX,
        KvFormat::F16,
    );
    let legacy_state_kv = (legacy_st.total_bytes as u64).saturating_add(legacy_snap);
    Ok(binary_search_max_ctx(max_fit, |ctx| {
        let st = Qwen35HexStateLayout::from_config_with_format(&cfg, ctx, fmt);
        let (_, _, snap_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, ctx, fmt);
        let state_kv = (st.total_bytes as u64).saturating_add(snap_bytes);
        let mandatory = qwen35_static_mapped_bytes(
            wb.total_slab_bytes,
            0,
            wb.meta_size,
            st.total_bytes,
            snap_bytes,
            false,
        );
        crate::should_try_dsp_lm_head(
            mandatory,
            wb.lm_head_size as u64,
            va_reserve,
            state_kv,
            legacy_state_kv,
        )
    }))
}

/// Metadata-only estimate of `(cache_slots, total_model_experts, slot_stride)` for a
/// Qwen3.5/GqaDense MoE model at `(max_ctx, fmt)` inside the 32-bit CDSP VA window.
/// Returns `Ok(None)` for dense models.
pub fn estimate_qwen35_moe_expert_slots(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<Option<(usize, usize, usize)>, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    validate_qwen35_hexagon_config(&cfg)?;
    validate_qwen35_hexagon_norm_quant_tails(&cfg, weights)?;
    let wb = qwen35_static_weight_breakdown(weights, &cfg)?;
    if !wb.has_moe {
        return Ok(None);
    }
    let st = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, fmt);
    let (_, _, snap_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, max_ctx, fmt);
    let static_mapped = qwen35_static_mapped_bytes(
        wb.total_slab_bytes,
        wb.lm_head_size,
        wb.meta_size,
        st.total_bytes,
        snap_bytes,
        true,
    );
    const RUNTIME_VA_HEADROOM: u64 = 16 * 1024 * 1024;
    let free_va = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
        .saturating_sub(static_mapped.saturating_add(RUNTIME_VA_HEADROOM));
    let budget = free_va.min(wb.max_model_bytes);
    let (full_slabs, per_slab, rem_slots) = crate::qwen4_moe_dsp::plan_expert_cache_slabs_for_va(
        budget as usize,
        wb.slot_stride as usize,
        wb.total_model_experts,
    );
    let slots = full_slabs.saturating_mul(per_slab).saturating_add(rem_slots);
    Ok(Some((slots, wb.total_model_experts, wb.slot_stride as usize)))
}

/// Metadata-only pinned-memory and expert-pool breakdown for `Qwen35` (including MiniCPM5-15B)
/// for an explicit [`KvFormat`].
pub fn planned_qwen35_hexagon_budget_report_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<Qwen35HexagonBudgetReport, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    validate_qwen35_hexagon_config(&cfg)?;
    validate_qwen35_hexagon_norm_quant_tails(&cfg, weights)?;
    let wb = qwen35_static_weight_breakdown(weights, &cfg)?;

    let state_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, fmt);
    let (max_b, _, snap_total_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, max_ctx, fmt);
    let state_total_bytes = state_layout.total_bytes;

    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        max_b,
        Q4_PREFILL_MAX_B,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let lm_head_effective = if wb.has_moe {
        wb.lm_head_size
    } else {
        let base = qwen35_static_mapped_bytes(
            wb.total_slab_bytes,
            0,
            wb.meta_size,
            state_total_bytes,
            snap_total_bytes,
            false,
        );
        let legacy_st = Qwen35HexStateLayout::from_config_with_format(
            &cfg,
            crate::HEXAGON_LEGACY_DEFAULT_CTX,
            KvFormat::F16,
        );
        let (_, _, legacy_snap) = qwen35_snap_budget_bytes_with_format(
            &cfg,
            crate::HEXAGON_LEGACY_DEFAULT_CTX,
            KvFormat::F16,
        );
        let state_kv = (state_total_bytes as u64).saturating_add(snap_total_bytes);
        let legacy_state_kv = (legacy_st.total_bytes as u64).saturating_add(legacy_snap);
        if crate::should_try_dsp_lm_head(
            base,
            wb.lm_head_size as u64,
            va_reserve,
            state_kv,
            legacy_state_kv,
        ) {
            wb.lm_head_size
        } else {
            0
        }
    };

    let static_mapped = qwen35_static_mapped_bytes(
        wb.total_slab_bytes,
        lm_head_effective,
        wb.meta_size,
        state_total_bytes,
        snap_total_bytes,
        wb.has_moe,
    );

    if wb.has_moe {
        let moe = cfg.moe.as_ref().unwrap();
        let env = Qwen35BudgetEnv::from_live(None);
        let plan = plan_qwen35_moe_cache_with(
            &cfg,
            moe,
            &wb.moe_expert_names,
            wb.moe_max_expert_bytes,
            static_mapped,
            static_mapped,
            env,
        );
        Ok(budget_report_from_plan(static_mapped, Some(&plan)))
    } else {
        Ok(budget_report_from_plan(static_mapped, None))
    }
}

/// Metadata-only pinned-memory and expert-pool breakdown for `Qwen35` (including MiniCPM5-15B).
pub fn planned_qwen35_hexagon_budget_report(
    weights: &WeightSource,
    max_ctx: usize,
) -> Result<Qwen35HexagonBudgetReport, String> {
    let fmt = hex_kv_format_from_env()?;
    planned_qwen35_hexagon_budget_report_with_format(weights, max_ctx, fmt)
}

/// Metadata-only upper estimate of Hexagon pinned `rpcmem` bytes required by a
/// [`Qwen35HexagonModel`] plus its active [`Qwen35HexagonSession`] for an explicit [`KvFormat`].
pub fn planned_qwen35_hexagon_bytes_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<u64, String> {
    planned_qwen35_hexagon_budget_report_with_format(weights, max_ctx, fmt)
        .map(|r| r.total_planned_bytes)
}

/// Metadata-only upper estimate of Hexagon pinned `rpcmem` bytes required by a
/// [`Qwen35HexagonModel`] (Qwen3.5, GqaDense, LFM, Granite, or GqaDense-MoE such as MiniCPM5-15B)
/// plus its active [`Qwen35HexagonSession`] (dense/MoE trunk slabs, optional `lm_head`, metadata,
/// KV/recurrent state, verify snapshots, `StepLinkMem`, and MoE expert cache).
/// Performs zero FastRPC or `rpcmem` allocations.
pub fn planned_qwen35_hexagon_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    let fmt = hex_kv_format_from_env()?;
    planned_qwen35_hexagon_bytes_with_format(weights, max_ctx, fmt)
}

impl Qwen35HexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let kv_format = hex_kv_format_from_env()?;
        let mem_avail_at_load = aegon_core::mem_guard::read_mem_available_bytes();
        let cfg = weights.load_qwen35_runtime_config()?;
        validate_qwen35_hexagon_config(&cfg)?;
        validate_qwen35_hexagon_norm_quant_tails(&cfg, &weights)?;
        if max_ctx == 0 {
            return Err("qwen35 hexagon: max_ctx must be > 0".into());
        }
        let max_fit = max_hexagon_ctx(&weights, kv_format, 0)?;
        if max_ctx > max_fit {
            let mode = match kv_format {
                KvFormat::Q8G32 => "q8",
                KvFormat::F16 => "fp",
            };
            return Err(format!(
                "qwen35 hexagon: requested max_ctx {max_ctx} exceeds 32-bit DSP VA / {mode} kernel limit (largest that fits: {max_fit})"
            ));
        }
        let planned = planned_qwen35_hexagon_bytes_with_format(&weights, max_ctx, kv_format)?;
        aegon_core::mem_guard::check_pinned_memory(planned, Some("try --backend cpu"))?;
        let tokenizer = weights.load_tokenizer()?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };

        // Compute persistent state buffer layout (DeltaNet conv_hist + s_mat, Full/Sliding Attn K/V)
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let q_rows = cfg.attn_q_rows();

        let state_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, kv_format);
        let mut snap_cursor = 0u64;
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_snap_offs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut restore_entries = Vec::new();
        let mut sliding_restore_layers = Vec::new();
        for off in &state_layout.layers {
            match *off {
                Qwen35HexLayerOff::FullAttn { k_off, v_off } => {
                    layer_state_offs.push((k_off as u32, v_off as u32));
                    layer_snap_offs.push((0u32, 0u32));
                }
                Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap } => {
                    layer_state_offs.push((k_off as u32, v_off as u32));
                    let slot_kv_bytes =
                        hex_kv_snapshot_slot_bytes(kv_format, cfg.num_key_value_heads, cfg.head_dim) as u64;
                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_k_off = snap_cursor as u32;
                    snap_cursor += slot_kv_bytes;
                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_v_off = snap_cursor as u32;
                    snap_cursor += slot_kv_bytes;
                    layer_snap_offs.push((snap_k_off, snap_v_off));
                    sliding_restore_layers.push(SlidingRestoreLayer {
                        kv_k_off: k_off as u32,
                        kv_v_off: v_off as u32,
                        snap_k_off,
                        snap_v_off,
                        cap,
                    });
                }
                Qwen35HexLayerOff::DeltaNet { conv_off, s_off } => {
                    let conv_bytes = (state_layout.conv_len * 4) as u64;
                    let s_bytes = (state_layout.s_len * 4) as u64;
                    layer_state_offs.push((conv_off as u32, s_off as u32));

                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_conv_off = snap_cursor as u32;
                    snap_cursor += conv_bytes;
                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_s_off = snap_cursor as u32;
                    snap_cursor += s_bytes;
                    layer_snap_offs.push((snap_conv_off, snap_s_off));

                    restore_entries.push(Qwen35RestoreEntry {
                        dst_off: conv_off as u32,
                        src_off: snap_conv_off,
                        n_bytes: conv_bytes as u32,
                    });
                    restore_entries.push(Qwen35RestoreEntry {
                        dst_off: s_off as u32,
                        src_off: snap_s_off,
                        n_bytes: s_bytes as u32,
                    });
                }
                Qwen35HexLayerOff::ShortConv { conv_off, conv_len } => {
                    let conv_bytes = (conv_len * 4) as u64;
                    layer_state_offs.push((conv_off as u32, 0u32));

                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_conv_off = snap_cursor as u32;
                    snap_cursor += conv_bytes;
                    layer_snap_offs.push((snap_conv_off, 0u32));

                    restore_entries.push(Qwen35RestoreEntry {
                        dst_off: conv_off as u32,
                        src_off: snap_conv_off,
                        n_bytes: conv_bytes as u32,
                    });
                }
            }
        }
        let state_total_bytes = state_layout.total_bytes;
        let max_verify_batch = max_verify_batch_for_config(&cfg);
        let snap_step_stride = align_up(snap_cursor, DATA_ALIGN) as usize;
        let snap_total_bytes = if snap_step_stride > 0 {
            align_up(((max_verify_batch - 1) * snap_step_stride) as u64, 4096)
        } else {
            0
        };
        let _ = (d_k, d_v);

        let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
        let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let conv_kernel = cfg.conv_mix.as_ref().map_or(0, |m| m.conv_kernel);
        let sliding_window = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let has_sliding = (0..cfg.num_hidden_layers).any(|l| cfg.layer_kind(l) == DenseLayerKind::SlidingAttn);
        let sliding_inv_freq: Option<Vec<f32>> = if has_sliding {
            let sl = (0..cfg.num_hidden_layers)
                .find(|&l| cfg.layer_kind(l) == DenseLayerKind::SlidingAttn)
                .unwrap();
            let (s_rot, s_theta) = cfg.rope_for_layer(sl);
            let half_s = s_rot / 2;
            Some(
                (0..half_s)
                    .map(|k| 1.0 / s_theta.powf((2 * k) as f32 / s_rot as f32))
                    .collect(),
            )
        } else {
            None
        };

        // Phase 1: lay out all dense & MoE trunk slab descriptors and check total mapped rpcmem
        // budget BEFORE opening FastRPC or allocating any rpcmem buffers.
        let dense_layer_end = cfg
            .moe
            .as_ref()
            .map(|m| m.first_moe_layer.min(cfg.num_hidden_layers))
            .unwrap_or(cfg.num_hidden_layers);
        let has_moe = cfg
            .moe
            .as_ref()
            .is_some_and(|m| m.first_moe_layer < cfg.num_hidden_layers);

        struct SlabPlan {
            start: usize,
            end: usize,
            slab_size: usize,
            descs: [Qwen35LayerDesc; MAX_SLAB_LAYERS],
        }
        let mut slab_plans = Vec::new();
        let mut total_slab_bytes = 0u64;
        let mut start = 0usize;
        while start < dense_layer_end {
            let end = (start + LAYERS_PER_SLAB).min(dense_layer_end);
            let mut cursor = 0u64;
            let mut descs = [Qwen35LayerDesc::default(); MAX_SLAB_LAYERS];

            let alloc_f32 = |cur: &mut u64, name: &str| -> Result<u32, String> {
                let v = weights.read_f32_vec(name)?;
                let len = (v.len() * 4) as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("blk.{l}");
                let kind = cfg.layer_kind(l);
                let kind_u32 = match kind {
                    DenseLayerKind::DeltaNet => QWEN35_LAYER_DELTANET,
                    DenseLayerKind::FullAttn => QWEN35_LAYER_FULL_ATTN,
                    DenseLayerKind::SlidingAttn => QWEN35_LAYER_SLIDING_ATTN,
                    DenseLayerKind::ShortConv => QWEN35_LAYER_SHORTCONV,
                };
                let mut d = Qwen35LayerDesc {
                    layer_idx: l as u32,
                    is_full_attn: kind_u32,
                    attn_norm_off: alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?,
                    post_attn_norm_off: alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?,
                    ..Default::default()
                };
                if sandwich_norm {
                    d.post_op_norm_off = alloc_f32(&mut cursor, &format!("{p}.post_op_norm.weight"))?;
                    d.post_ffn_norm_off = alloc_f32(&mut cursor, &format!("{p}.post_ffn_norm.weight"))?;
                }

                match kind {
                    DenseLayerKind::DeltaNet => {
                        let (conv_off, s_off) = layer_state_offs[l];
                        let (snap_conv_off, snap_s_off) = layer_snap_offs[l];
                        d.state_conv_off = conv_off;
                        d.state_s_off = s_off;
                        d.snap_conv_off = snap_conv_off;
                        d.snap_s_off = snap_s_off;
                        let qkv_name = format!("{p}.attn_qkv.weight");
                        let (o, h, s, dt, qkv_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &qkv_name, qkv_dim, cfg.hidden_size)?;
                        d.qkv_qs_off = o; d.qkv_hi_off = h; d.qkv_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 0; }
                        pack_mat_dtype(&mut d.mat_dtypes, 0, dt);

                        let gdn_name = format!("{p}.attn_gate.weight");
                        let (o, h, s, dt, gdn_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &gdn_name, cfg.ssm_inner_size, cfg.hidden_size)?;
                        d.gate_dn_qs_off = o; d.gate_dn_hi_off = h; d.gate_dn_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 1; }
                        pack_mat_dtype(&mut d.mat_dtypes, 1, dt);
                        let in_had = merge_group_had(&format!("{p}.dn_in"), &qkv_name, qkv_had, &gdn_name, gdn_had)?;
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let (o, h, s, dt, out_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ssm_out.weight"),
                            cfg.hidden_size,
                            cfg.ssm_inner_size,
                        )?;
                        d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 3; }
                        pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                        d.ssm_alpha_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_alpha.weight"))?;
                        d.ssm_beta_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_beta.weight"))?;
                        d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                        d.ssm_a_off = alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                        d.ssm_dt_bias_off = alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                        d.ssm_norm_off = alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
                    }
                    DenseLayerKind::ShortConv => {
                        let (conv_off, _) = layer_state_offs[l];
                        let (snap_conv_off, _) = layer_snap_offs[l];
                        d.state_conv_off = conv_off;
                        d.snap_conv_off = snap_conv_off;
                        let in_name = format!("{p}.shortconv.in_proj.weight");
                        let (o, h, s, dt, in_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &in_name,
                            3 * cfg.hidden_size,
                            cfg.hidden_size,
                        )?;
                        d.qkv_qs_off = o; d.qkv_hi_off = h; d.qkv_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 0; }
                        pack_mat_dtype(&mut d.mat_dtypes, 0, dt);
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let (o, h, s, dt, out_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.shortconv.out_proj.weight"),
                            cfg.hidden_size,
                            cfg.hidden_size,
                        )?;
                        d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 3; }
                        pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                        d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.shortconv.conv.weight"))?;
                    }
                    DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                        let (k_off, v_off) = layer_state_offs[l];
                        let (snap_k_off, snap_v_off) = layer_snap_offs[l];
                        d.kv_k_off = k_off;
                        d.kv_v_off = v_off;
                        d.snap_conv_off = snap_k_off;
                        d.snap_s_off = snap_v_off;
                        if cfg.qk_norm {
                            d.q_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                            d.k_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                        }
                        if head_gate_enabled {
                            d.head_gate_f32_off =
                                alloc_f32(&mut cursor, &format!("{p}.attn_head_gate.weight"))?;
                        }

                        let q_name = format!("{p}.attn_q.weight");
                        let (o, h, s, dt, q_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &q_name, q_rows, cfg.hidden_size)?;
                        d.q_qs_off = o; d.q_hi_off = h; d.q_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 0; }
                        pack_mat_dtype(&mut d.mat_dtypes, 0, dt);

                        let k_name = format!("{p}.attn_k.weight");
                        let (o, h, s, dt, k_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &k_name, kv_dim, cfg.hidden_size)?;
                        d.k_qs_off = o; d.k_hi_off = h; d.k_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 1; }
                        pack_mat_dtype(&mut d.mat_dtypes, 1, dt);
                        let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, q_had, &k_name, k_had)?;

                        let v_name = format!("{p}.attn_v.weight");
                        let (o, h, s, dt, v_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &v_name, kv_dim, cfg.hidden_size)?;
                        d.v_qs_off = o; d.v_hi_off = h; d.v_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 2; }
                        pack_mat_dtype(&mut d.mat_dtypes, 2, dt);
                        let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, in_had, &v_name, v_had)?;
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let (o, h, s, dt, out_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.attn_output.weight"),
                            cfg.hidden_size,
                            q_dim,
                        )?;
                        d.o_qs_off = o; d.o_hi_off = h; d.o_sc_off = s;
                        if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 3; }
                        pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);
                    }
                }

                let fg_name = format!("{p}.ffn_gate.weight");
                let (o, h, s, dt, fg_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &fg_name, cfg.intermediate_size, cfg.hidden_size)?;
                d.ffn_gate_qs_off = o; d.ffn_gate_hi_off = h; d.ffn_gate_sc_off = s;
                if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 4; }
                pack_mat_dtype(&mut d.mat_dtypes, 4, dt);

                let fu_name = format!("{p}.ffn_up.weight");
                let (o, h, s, dt, fu_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &fu_name, cfg.intermediate_size, cfg.hidden_size)?;
                d.ffn_up_qs_off = o; d.ffn_up_hi_off = h; d.ffn_up_sc_off = s;
                if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 5; }
                pack_mat_dtype(&mut d.mat_dtypes, 5, dt);
                let gu_had = merge_group_had(&format!("{p}.ffn_gu"), &fg_name, fg_had, &fu_name, fu_had)?;
                pack_had_log2(&mut d.had_log2_pack, 2, gu_had);

                let (o, h, s, dt, fd_had) = alloc_dsp_mat(
                    &weights,
                    &mut cursor,
                    &format!("{p}.ffn_down.weight"),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                )?;
                d.ffn_down_qs_off = o; d.ffn_down_hi_off = h; d.ffn_down_sc_off = s;
                if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 6; }
                pack_mat_dtype(&mut d.mat_dtypes, 6, dt);
                pack_had_log2(&mut d.had_log2_pack, 3, fd_had);

                descs[li] = d;
            }

            let slab_size = align_up(cursor, 4096) as usize;
            total_slab_bytes = total_slab_bytes.saturating_add(slab_size as u64);
            slab_plans.push(SlabPlan { start, end, slab_size, descs });
            start = end;
        }

        // Phase 1b: lay out MoE trunk slabs (layers `first_moe_layer..num_hidden_layers`)
        // and inspect per-layer 3D expert formats (Q3_G32 and/or Q4_G32 mixed in one model).
        struct MoeTrunkSlabPlan {
            start: usize,
            end: usize,
            slab_size: usize,
            descs: Vec<Qwen4LayerDesc>,
        }
        let mut moe_slab_plans: Vec<MoeTrunkSlabPlan> = Vec::new();
        let mut moe_expert_names: Vec<ExpertNames> = Vec::new();
        let mut moe_max_expert_bytes = 0usize;
        let mut moe_lookahead_routers: Vec<BiasRouterI8> = Vec::new();
        let mut moe_min_cache_bytes = 0u64;

        if has_moe {
            let moe = cfg.moe.as_ref().unwrap();
            let hs = cfg.hidden_size;
            let sh_inter = moe.shared_intermediate;
            let mut mstart = dense_layer_end;
            while mstart < cfg.num_hidden_layers {
                let mend = (mstart + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
                let mut cursor = 0u64;
                let mut mdescs = Vec::with_capacity(mend - mstart);

                let alloc_f32_len = |cur: &mut u64, n_f32: usize| -> u32 {
                    let len = (n_f32 * 4) as u64;
                    *cur = align_up(*cur, DATA_ALIGN);
                    let off = *cur as u32;
                    *cur += len;
                    off
                };
                let alloc_f32 = |cur: &mut u64, name: &str| -> Result<u32, String> {
                    let v = weights.read_f32_vec(name)?;
                    Ok(alloc_f32_len(cur, v.len()))
                };

                for l in mstart..mend {
                    let p = format!("blk.{l}");
                    let is_sc = cfg.layer_kind(l) == DenseLayerKind::ShortConv;
                    let (st0, st1) = layer_state_offs[l];
                    let has_shexp_gate = sh_inter > 0
                        && weights
                            .read_f32_vec(&format!("{p}.ffn_gate_inp_shexp.weight"))
                            .is_ok();
                    let kv_flag = match kv_format {
                        KvFormat::Q8G32 => Q4_LAYER_FLAG_KV_Q8,
                        KvFormat::F16 => Q4_LAYER_FLAG_KV_FP16,
                    };
                    let layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL
                        | kv_flag
                        | Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS
                        | if !cfg.qk_norm { Q4_LAYER_FLAG_NO_QK_NORM } else { 0 }
                        | if !cfg.gated_attention { Q4_LAYER_FLAG_UNGATED_ATTN } else { 0 }
                        | if !has_shexp_gate { Q4_LAYER_FLAG_NO_SHEXP_GATE } else { 0 }
                        | if is_sc { Q4_LAYER_FLAG_SHORTCONV } else { 0 };

                    let mut d = Qwen4LayerDesc {
                        is_full_attn: if is_sc { 0 } else { 1 },
                        pos: 0,
                        hidden_size: hs as u32,
                        hc_count: 1,
                        hc_lowrank: 0,
                        num_heads: cfg.num_attention_heads as u32,
                        num_kv_heads: cfg.num_key_value_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        rotary_dim: cfg.rotary_dim as u32,
                        ssm_num_k_heads: 0,
                        ssm_num_v_heads: 0,
                        ssm_state_size: if is_sc { conv_kernel as u32 } else { 0 },
                        ssm_inner_size: 0,
                        num_experts: moe.num_experts as u32,
                        top_k: moe.top_k as u32,
                        shexp_inter: sh_inter as u32,
                        kv_capacity: max_ctx as u32,
                        rms_norm_eps: cfg.rms_norm_eps,
                        state_conv_off: if is_sc { st0 } else { 0 },
                        kv_k_off: if is_sc { 0 } else { st0 },
                        kv_v_off: if is_sc { 0 } else { st1 },
                        layer_flags,
                        attention_scale: cfg.attention_scale,
                        routed_scaling: moe.routed_scaling,
                        router_norm_eps: moe.norm_eps,
                        layer_idx: l as u32,
                        ..Default::default()
                    };

                    // Always allocate attn_norm first so every subsequent optional offset is > 0.
                    d.hc_attn_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?;
                    d.hc_ffn_norm_off = alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?;
                    if is_sc {
                        let in_name = format!("{p}.shortconv.in_proj.weight");
                        let (o, h, s, dt, in_had) = alloc_dsp_mat(&weights, &mut cursor, &in_name, 3 * hs, hs)?;
                        d.qkv_gate_qs_off = o; d.qkv_gate_hi_off = h; d.qkv_gate_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 0, dt);
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let (o, h, s, dt, out_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.shortconv.out_proj.weight"),
                            hs,
                            hs,
                        )?;
                        d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                        d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.shortconv.conv.weight"))?;
                    } else {
                        if cfg.qk_norm {
                            d.q_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                            d.k_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                        }

                        let q_name = format!("{p}.attn_q.weight");
                        let (o, h, s, dt, q_had) = alloc_dsp_mat(&weights, &mut cursor, &q_name, q_rows, hs)?;
                        d.q_qs_off = o; d.q_hi_off = h; d.q_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 0, dt);

                        let k_name = format!("{p}.attn_k.weight");
                        let (o, h, s, dt, k_had) = alloc_dsp_mat(&weights, &mut cursor, &k_name, kv_dim, hs)?;
                        d.k_qs_off = o; d.k_hi_off = h; d.k_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 1, dt);
                        let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, q_had, &k_name, k_had)?;

                        let v_name = format!("{p}.attn_v.weight");
                        let (o, h, s, dt, v_had) = alloc_dsp_mat(&weights, &mut cursor, &v_name, kv_dim, hs)?;
                        d.v_qs_off = o; d.v_hi_off = h; d.v_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 2, dt);
                        let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, in_had, &v_name, v_had)?;
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let (o, h, s, dt, out_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.attn_output.weight"),
                            hs,
                            q_dim,
                        )?;
                        d.o_qs_off = o; d.o_hi_off = h; d.o_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);
                    }

                    let router_w = weights.read_f32_vec(&format!("{p}.ffn_gate_inp.weight"))?;
                    if router_w.len() != moe.num_experts * hs {
                        return Err(format!(
                            "layer {l} router len {} != num_experts*hs ({})",
                            router_w.len(),
                            moe.num_experts * hs
                        ));
                    }
                    d.router_f32_off = alloc_f32_len(&mut cursor, router_w.len());

                    let bias_opt = weights.read_f32_vec(&format!("{p}.exp_probs_b.bias")).ok();
                    if let Some(ref b) = bias_opt {
                        if b.len() != moe.num_experts {
                            return Err(format!(
                                "layer {l} router bias len {} != num_experts ({})",
                                b.len(),
                                moe.num_experts
                            ));
                        }
                        d.router_bias_f32_off = alloc_f32_len(&mut cursor, b.len());
                    }
                    moe_lookahead_routers.push(BiasRouterI8::new(
                        &router_w,
                        bias_opt.as_deref(),
                        moe.num_experts,
                    ));

                    if sh_inter > 0 {
                        if has_shexp_gate {
                            d.shexp_gate_inp_off =
                                alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp_shexp.weight"))?;
                        }
                        let sg_name = format!("{p}.ffn_gate_shexp.weight");
                        let (o, h, s, dt, sg_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &sg_name, sh_inter, hs)?;
                        d.shexp_gate_qs_off = o; d.shexp_gate_hi_off = h; d.shexp_gate_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 4, dt);

                        let su_name = format!("{p}.ffn_up_shexp.weight");
                        let (o, h, s, dt, su_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &su_name, sh_inter, hs)?;
                        d.shexp_up_qs_off = o; d.shexp_up_hi_off = h; d.shexp_up_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 5, dt);
                        let sgu_had =
                            merge_group_had(&format!("{p}.shexp_gu"), &sg_name, sg_had, &su_name, su_had)?;
                        pack_had_log2(&mut d.had_log2_pack, 2, sgu_had);

                        let (o, h, s, dt, sd_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ffn_down_shexp.weight"),
                            hs,
                            sh_inter,
                        )?;
                        d.shexp_down_qs_off = o; d.shexp_down_hi_off = h; d.shexp_down_sc_off = s;
                        pack_mat_dtype(&mut d.mat_dtypes, 6, dt);
                        pack_had_log2(&mut d.had_log2_pack, 3, sd_had);
                    }

                    // Inspect routed experts (new 4 KiB-aligned .aegon 2D or legacy 3D Q3_G32/Q4_G32).
                    let en = inspect_qwen35_moe_layer_experts(&weights, &cfg, moe, l)?;
                    moe_max_expert_bytes = moe_max_expert_bytes.max(en.max_payload_bytes());
                    moe_expert_names.push(en);

                    mdescs.push(d);
                }

                let slab_size = align_up(cursor, 4096) as usize;
                total_slab_bytes = total_slab_bytes.saturating_add(slab_size as u64);
                moe_slab_plans.push(MoeTrunkSlabPlan {
                    start: mstart,
                    end: mend,
                    slab_size,
                    descs: mdescs,
                });
                mstart = mend;
            }
            if moe_expert_names.iter().all(|en| en.is_aegon()) {
                moe_max_expert_bytes = moe_max_expert_bytes
                    .max(weights.max_expert_bytes())
                    .max(weights.max_expert_padded_bytes());
            }
            let min_slots = (moe.top_k * 2).max(32) as u64;
            let slot_stride = align_up((moe_max_expert_bytes + 128) as u64, 4096);
            moe_min_cache_bytes = min_slots.saturating_mul(slot_stride);
        }

        let va_reserve = compute_dsp_dynamic_va_reserve_generic(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.hidden_size,
            max_verify_batch,
            Q4_PREFILL_MAX_B,
            hex_speculative_enabled(),
            dsp_va_reserve_env_override_mb(),
        );
        check_qwen35_hexagon_memory_budget_with_reserve(
            total_slab_bytes.saturating_add(moe_min_cache_bytes),
            state_total_bytes as u64,
            snap_total_bytes,
            va_reserve,
            hexagon_window_bytes(has_moe),
        )?;

        // Phase 2: open FastRPC, init persistent HVX pool + VTCM, then allocate & populate slabs.
        let rpc = Arc::new(FastRpc::load(Some(dsp_dir))?);
        rpc.enable_unsigned_pd()?;
        let uri = "file:///libaegon_dsp_skel.so?aegon_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        let dsp_handle = rpc.open(uri)?;

        // Init persistent 4-HVX pool + 8 MB VTCM + Turbo power vote (+ UDMA self-probe, ON by default; AEGON_HVX_UDMA=0 opts out)
        let init_out = match rpc.dsp_init_with_udma(dsp_handle, 4, 8 * 1024 * 1024) {
            Ok(out) => out,
            Err(e) => {
                rpc.close(dsp_handle);
                return Err(e);
            }
        };
        let stripe_on = hvx_stripe_enabled(init_out[1]);
        let has_3d_moe = moe_expert_names.iter().any(|en| en.is_aegon_3d);
        if has_3d_moe && !stripe_on {
            rpc.close(dsp_handle);
            return Err(
                "Hexagon Q3/Q4 MoE requires VTCM striped HVX kernels (VTCM >= 6.5 MB and AEGON_HVX_NO_STRIPE unset)"
                    .into(),
            );
        }
        let dsp_lease = DspResourceLease::new(4, 8 * 1024 * 1024, stripe_on, true);
        dsp_lease.yield_resources(&rpc, dsp_handle);
        let mut stripe_rearrange_dur = std::time::Duration::ZERO;
        let mut stripe_mat_count = 0usize;
        let slab_flags = (if cfg.qk_norm { QWEN35_SLAB_FLAG_QK_NORM } else { 0 })
            | (if cfg.gated_attention { QWEN35_SLAB_FLAG_GATED_ATTN } else { 0 })
            | (if sandwich_norm { QWEN35_SLAB_FLAG_SANDWICH_NORM } else { 0 })
            | (if head_gate_enabled { QWEN35_SLAB_FLAG_HEAD_GATE } else { 0 })
            | (if sliding_inv_freq.is_some() { QWEN35_SLAB_FLAG_DUAL_ROPE } else { 0 })
            | (if kv_format == KvFormat::Q8G32 { QWEN35_SLAB_FLAG_KV_Q8 } else { 0 });

        let copy_shortconv_w_transposed = |buf: &mut [u8], name: &str, off: u32, hs: usize, k: usize| -> Result<(), String> {
            let v = weights.read_f32_vec(name)?;
            if v.len() != hs * k {
                return Err(format!("{name}: len {} != hs({hs}) * kernel({k})", v.len()));
            }
            let dst = &mut buf[off as usize..off as usize + v.len() * 4];
            for j in 0..k {
                for d in 0..hs {
                    let out_idx = j * hs + d;
                    dst[out_idx * 4..out_idx * 4 + 4].copy_from_slice(&v[d * k + j].to_le_bytes());
                }
            }
            Ok(())
        };

        let mut slabs = Vec::with_capacity(slab_plans.len());
        for mut plan in slab_plans {
            let start = plan.start;
            let end = plan.end;
            let slab_size = plan.slab_size;
            for li in 0..(end - start) {
                let d = &mut plan.descs[li];
                let dtypes = d.mat_dtypes;
                if d.is_full_attn == QWEN35_LAYER_DELTANET {
                    pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 0), qkv_dim, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 1, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 1), cfg.ssm_inner_size, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 3), cfg.hidden_size, cfg.ssm_inner_size));
                } else if d.is_full_attn == QWEN35_LAYER_SHORTCONV {
                    pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 0), 3 * cfg.hidden_size, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 3), cfg.hidden_size, cfg.hidden_size));
                } else {
                    pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 0), q_rows, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 1, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 1), kv_dim, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 2, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 2), kv_dim, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 3), cfg.hidden_size, q_dim));
                }
                pack_mat_striped(&mut d.mat_dtypes, 4, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 4), cfg.intermediate_size, cfg.hidden_size));
                pack_mat_striped(&mut d.mat_dtypes, 5, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 5), cfg.intermediate_size, cfg.hidden_size));
                pack_mat_striped(&mut d.mat_dtypes, 6, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 6), cfg.hidden_size, cfg.intermediate_size));
            }
            let descs = plan.descs;

            let ptr = rpc.alloc_rpcmem(slab_size)?;
            let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, slab_size) };

            let copy_f32 = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };

            for (li, l) in (start..end).enumerate() {
                let p = format!("blk.{l}");
                let d = &descs[li];
                let md = d.mat_dtypes;
                let mut copy_slot = |buf: &mut [u8], name: &str, off: u32, slot: u32, rows: usize, cols: usize| -> Result<(), String> {
                    let st = mat_is_striped(md, slot);
                    let dt = mat_dtype_at(md, slot);
                    let dur = copy_dsp_mat_striped(&weights, buf, name, off, dt, rows, cols, st)?;
                    if st {
                        stripe_rearrange_dur += dur;
                        stripe_mat_count += 1;
                    }
                    Ok(())
                };
                copy_f32(slab_slice, &format!("{p}.attn_norm.weight"), d.attn_norm_off)?;
                copy_f32(slab_slice, &format!("{p}.post_attention_norm.weight"), d.post_attn_norm_off)?;
                if sandwich_norm {
                    copy_f32(slab_slice, &format!("{p}.post_op_norm.weight"), d.post_op_norm_off)?;
                    copy_f32(slab_slice, &format!("{p}.post_ffn_norm.weight"), d.post_ffn_norm_off)?;
                }
                if d.is_full_attn == QWEN35_LAYER_DELTANET {
                    copy_slot(slab_slice, &format!("{p}.attn_qkv.weight"), d.qkv_qs_off, 0, qkv_dim, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.attn_gate.weight"), d.gate_dn_qs_off, 1, cfg.ssm_inner_size, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.ssm_out.weight"), d.ssm_out_qs_off, 3, cfg.hidden_size, cfg.ssm_inner_size)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_alpha.weight"), d.ssm_alpha_f32_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_beta.weight"), d.ssm_beta_f32_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_conv1d.weight"), d.ssm_conv1d_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_a"), d.ssm_a_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_dt.bias"), d.ssm_dt_bias_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_norm.weight"), d.ssm_norm_off)?;
                } else if d.is_full_attn == QWEN35_LAYER_SHORTCONV {
                    copy_slot(slab_slice, &format!("{p}.shortconv.in_proj.weight"), d.qkv_qs_off, 0, 3 * cfg.hidden_size, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.shortconv.out_proj.weight"), d.ssm_out_qs_off, 3, cfg.hidden_size, cfg.hidden_size)?;
                    copy_shortconv_w_transposed(slab_slice, &format!("{p}.shortconv.conv.weight"), d.ssm_conv1d_off, cfg.hidden_size, conv_kernel)?;
                } else {
                    if cfg.qk_norm {
                        copy_f32(slab_slice, &format!("{p}.attn_q_norm.weight"), d.q_norm_off)?;
                        copy_f32(slab_slice, &format!("{p}.attn_k_norm.weight"), d.k_norm_off)?;
                    }
                    if head_gate_enabled {
                        copy_f32(slab_slice, &format!("{p}.attn_head_gate.weight"), d.head_gate_f32_off)?;
                    }
                    copy_slot(slab_slice, &format!("{p}.attn_q.weight"), d.q_qs_off, 0, q_rows, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.attn_k.weight"), d.k_qs_off, 1, kv_dim, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.attn_v.weight"), d.v_qs_off, 2, kv_dim, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.attn_output.weight"), d.o_qs_off, 3, cfg.hidden_size, q_dim)?;
                }
                copy_slot(slab_slice, &format!("{p}.ffn_gate.weight"), d.ffn_gate_qs_off, 4, cfg.intermediate_size, cfg.hidden_size)?;
                copy_slot(slab_slice, &format!("{p}.ffn_up.weight"), d.ffn_up_qs_off, 5, cfg.intermediate_size, cfg.hidden_size)?;
                copy_slot(slab_slice, &format!("{p}.ffn_down.weight"), d.ffn_down_qs_off, 6, cfg.hidden_size, cfg.intermediate_size)?;
            }

            let mut dsp_va = 0u64;
            if let Ok(fd) = rpc.to_fd(ptr) {
                let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: slab_size } }];
                let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                if let Ok(rva) = rpc.map_static(fd, ptr as u64, slab_size) {
                    if rva != 0 && rva <= u32::MAX as u64 {
                        dsp_va = rva;
                    } else if rva != 0 {
                        rpc.unmap_static(rva, slab_size);
                    }
                }
            }

            let desc_template = Qwen35SlabDesc {
                num_layers: (end - start) as u32,
                pos: 0,
                hidden_size: cfg.hidden_size as u32,
                intermediate_size: cfg.intermediate_size as u32,
                num_heads: cfg.num_attention_heads as u32,
                num_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                rotary_dim: cfg.rotary_dim as u32,
                ssm_num_k_heads: cfg.ssm_num_k_heads as u32,
                ssm_num_v_heads: cfg.ssm_num_v_heads as u32,
                ssm_state_size: cfg.ssm_state_size as u32,
                ssm_inner_size: cfg.ssm_inner_size as u32,
                kv_capacity: max_ctx as u32,
                rms_norm_eps: cfg.rms_norm_eps,
                slab_dsp_va: dsp_va as u32,
                state_dsp_va: 0,
                snap_dsp_va: 0,
                snap_step_stride: 0,
                attention_scale: cfg.attention_scale,
                flags: slab_flags,
                conv_kernel: conv_kernel as u32,
                sliding_window: sliding_window as u32,
                layers: descs,
            };
            slabs.push(Qwen35RpcSlab {
                ptr,
                size: slab_size,
                dsp_va,
                desc_template,
            });
        }

        // Phase 2b: allocate, populate, stripe, and statically map MoE trunk slabs.
        let moe = if has_moe {
            let moe_cfg = cfg.moe.clone().unwrap();
            let hs = cfg.hidden_size;
            let sh_inter = moe_cfg.shared_intermediate;
            let mut trunk_slabs = Vec::with_capacity(moe_slab_plans.len());
            let mut layer_descs = Vec::with_capacity(cfg.num_hidden_layers - dense_layer_end);

            let copy_f32 = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };

            for mut plan in moe_slab_plans {
                let ptr = rpc.alloc_rpcmem(plan.slab_size)?;
                let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, plan.slab_size) };
                slab_slice.fill(0);

                for (li, l) in (plan.start..plan.end).enumerate() {
                    let p = format!("blk.{l}");
                    let d = &mut plan.descs[li];
                    let is_sc = (d.layer_flags & Q4_LAYER_FLAG_SHORTCONV) != 0;
                    let dtypes = d.mat_dtypes;
                    if is_sc {
                        pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 0), 3 * hs, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 3), hs, hs));
                    } else {
                        pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 0), q_rows, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 1, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 1), kv_dim, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 2, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 2), kv_dim, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 3), hs, q_dim));
                    }
                    if sh_inter > 0 {
                        pack_mat_striped(&mut d.mat_dtypes, 4, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 4), sh_inter, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 5, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 5), sh_inter, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 6, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 6), hs, sh_inter));
                    }

                    let md = d.mat_dtypes;
                    let mut copy_slot = |buf: &mut [u8], name: &str, off: u32, slot: u32, rows: usize, cols: usize| -> Result<(), String> {
                        let st = mat_is_striped(md, slot);
                        let dt = mat_dtype_at(md, slot);
                        let dur = copy_dsp_mat_striped(&weights, buf, name, off, dt, rows, cols, st)?;
                        if st {
                            stripe_rearrange_dur += dur;
                            stripe_mat_count += 1;
                        }
                        Ok(())
                    };

                    copy_f32(slab_slice, &format!("{p}.attn_norm.weight"), d.hc_attn_norm_off)?;
                    copy_f32(slab_slice, &format!("{p}.post_attention_norm.weight"), d.hc_ffn_norm_off)?;
                    if is_sc {
                        copy_slot(slab_slice, &format!("{p}.shortconv.in_proj.weight"), d.qkv_gate_qs_off, 0, 3 * hs, hs)?;
                        copy_slot(slab_slice, &format!("{p}.shortconv.out_proj.weight"), d.ssm_out_qs_off, 3, hs, hs)?;
                        copy_shortconv_w_transposed(slab_slice, &format!("{p}.shortconv.conv.weight"), d.ssm_conv1d_off, hs, conv_kernel)?;
                    } else {
                        if cfg.qk_norm {
                            copy_f32(slab_slice, &format!("{p}.attn_q_norm.weight"), d.q_norm_off)?;
                            copy_f32(slab_slice, &format!("{p}.attn_k_norm.weight"), d.k_norm_off)?;
                        }
                        copy_slot(slab_slice, &format!("{p}.attn_q.weight"), d.q_qs_off, 0, q_rows, hs)?;
                        copy_slot(slab_slice, &format!("{p}.attn_k.weight"), d.k_qs_off, 1, kv_dim, hs)?;
                        copy_slot(slab_slice, &format!("{p}.attn_v.weight"), d.v_qs_off, 2, kv_dim, hs)?;
                        copy_slot(slab_slice, &format!("{p}.attn_output.weight"), d.o_qs_off, 3, hs, q_dim)?;
                    }
                    copy_f32(slab_slice, &format!("{p}.ffn_gate_inp.weight"), d.router_f32_off)?;
                    if d.router_bias_f32_off != 0 {
                        copy_f32(slab_slice, &format!("{p}.exp_probs_b.bias"), d.router_bias_f32_off)?;
                    }
                    if sh_inter > 0 {
                        if d.shexp_gate_inp_off != 0 {
                            copy_f32(slab_slice, &format!("{p}.ffn_gate_inp_shexp.weight"), d.shexp_gate_inp_off)?;
                        }
                        copy_slot(slab_slice, &format!("{p}.ffn_gate_shexp.weight"), d.shexp_gate_qs_off, 4, sh_inter, hs)?;
                        copy_slot(slab_slice, &format!("{p}.ffn_up_shexp.weight"), d.shexp_up_qs_off, 5, sh_inter, hs)?;
                        copy_slot(slab_slice, &format!("{p}.ffn_down_shexp.weight"), d.shexp_down_qs_off, 6, hs, sh_inter)?;
                    }
                }

                let fd = rpc.to_fd(ptr).inspect_err(|_| rpc.free_rpcmem(ptr))?;
                let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: plan.slab_size } }];
                let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                let dsp_va = match rpc.map_static(fd, ptr as u64, plan.slab_size) {
                    Ok(rva) if rva != 0 && rva.saturating_add(plan.slab_size as u64) <= u32::MAX as u64 => rva,
                    Ok(rva) => {
                        if rva != 0 {
                            rpc.unmap_static(rva, plan.slab_size);
                        }
                        rpc.free_rpcmem(ptr);
                        return Err("failed to map MoE trunk slab into 32-bit Hexagon DSP VA".into());
                    }
                    Err(e) => {
                        rpc.free_rpcmem(ptr);
                        return Err(e);
                    }
                };
                for mut d in plan.descs {
                    d.slab_dsp_va = dsp_va as u32;
                    layer_descs.push(d);
                }
                trunk_slabs.push(MoeTrunkSlab {
                    ptr,
                    size: plan.slab_size,
                    dsp_va,
                });
            }

            Some(Qwen35MoeModelData {
                moe_cfg,
                trunk_slabs,
                layer_descs,
                expert_names: moe_expert_names,
                max_expert_bytes: moe_max_expert_bytes,
                lookahead_routers: moe_lookahead_routers,
            })
        } else {
            None
        };

        // Statically map lm_head on Hexagon (~285 MB for 2B, ~357 MB for 4B) for 25 GB/s logit projection
        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let mut lm_head_striped = false;
        let lm_head_is_q3 =
            cfg.hidden_size >= 512 && cfg.hidden_size % 512 == 0 && weights.is_q3_g32(&lm_head_name);
        let lm_head_dt = if lm_head_is_q3 { MAT_DTYPE_Q3_G32 } else { MAT_DTYPE_Q4_G32 };
        let want_lm_head_stripe = stripe_on && should_stripe_mat(lm_head_dt, cfg.vocab_size, cfg.hidden_size);
        let (lm_head_hi_off, lm_head_sc_off) = if lm_head_is_q3 {
            (
                q3_g32_hi1_offset(cfg.vocab_size, cfg.hidden_size) as u32,
                q3_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32,
            )
        } else {
            (0u32, q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32)
        };
        if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
            && weights.hadamard_log2(&lm_head_name) == 0
            && !weights.is_q2_g32(&lm_head_name)
            && !weights.is_q2_g64(&lm_head_name)
        {
            let sz_res = if lm_head_is_q3 {
                weights.q3_soa_size_bytes(&lm_head_name)
            } else {
                weights.q4_soa_size_bytes(&lm_head_name)
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                let try_dsp_lm = if has_moe {
                    true
                } else {
                    let meta_size_est = if !slabs.is_empty() {
                        let descs_bytes = slabs.len() * std::mem::size_of::<Qwen35SlabDesc>();
                        let fn_off = align_up(descs_bytes as u64, 128) as usize;
                        let fn_bytes = cfg.hidden_size * std::mem::size_of::<f32>();
                        align_up((fn_off + fn_bytes) as u64, 4096) as usize
                    } else {
                        0
                    };
                    let mandatory = qwen35_static_mapped_bytes(
                        total_slab_bytes,
                        0,
                        meta_size_est,
                        state_total_bytes,
                        snap_total_bytes,
                        false,
                    );
                    let legacy_st = Qwen35HexStateLayout::from_config_with_format(
                        &cfg,
                        crate::HEXAGON_LEGACY_DEFAULT_CTX,
                        KvFormat::F16,
                    );
                    let (_, _, legacy_snap) = qwen35_snap_budget_bytes_with_format(
                        &cfg,
                        crate::HEXAGON_LEGACY_DEFAULT_CTX,
                        KvFormat::F16,
                    );
                    let state_kv = (state_total_bytes as u64).saturating_add(snap_total_bytes);
                    let legacy_state_kv =
                        (legacy_st.total_bytes as u64).saturating_add(legacy_snap);
                    crate::should_try_dsp_lm_head(
                        mandatory,
                        alloc_sz as u64,
                        va_reserve,
                        state_kv,
                        legacy_state_kv,
                    )
                };
                if try_dsp_lm {
                if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                    let ok = if lm_head_is_q3 {
                        weights.write_matrix_as_q3_soa(&lm_head_name, slice).is_ok()
                    } else {
                        weights.write_matrix_as_q4_soa(&lm_head_name, slice).is_ok()
                    };
                    if ok {
                        if want_lm_head_stripe {
                            let t0 = std::time::Instant::now();
                            if lm_head_is_q3 {
                                crate::q3_stripe_rearrange_in_place(slice, cfg.vocab_size, cfg.hidden_size);
                            } else {
                                crate::q4_stripe_rearrange_in_place(slice, cfg.vocab_size, cfg.hidden_size);
                            }
                            stripe_rearrange_dur += t0.elapsed();
                            stripe_mat_count += 1;
                        }
                        if let Ok(fd) = rpc.to_fd(ptr) {
                            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz } }];
                            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                            if let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz) {
                                if rva != 0 && rva <= u32::MAX as u64 {
                                    lm_head_ptr = ptr;
                                    lm_head_size = alloc_sz;
                                    lm_head_dsp_va = rva;
                                    lm_head_striped = want_lm_head_stripe;
                                } else {
                                    if rva != 0 {
                                        rpc.unmap_static(rva, alloc_sz);
                                    }
                                    rpc.free_rpcmem(ptr);
                                }
                            } else {
                                rpc.free_rpcmem(ptr);
                            }
                        } else {
                            rpc.free_rpcmem(ptr);
                        }
                    } else {
                        rpc.free_rpcmem(ptr);
                    }
                }
                }
            }
        }
        if crate::dense_profile_enabled() {
            eprintln!(
                "[qwen35-hex] stripe_on={stripe_on} striped_mats={stripe_mat_count} lm_head_striped={lm_head_striped} rearrange_ms={:.2}",
                stripe_rearrange_dur.as_secs_f64() * 1e3
            );
        }

        let final_norm = weights.read_f32_vec("output_norm.weight")?;
        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();

        // Static read-only metadata rpcmem for Method 29 (one-call step):
        // [Qwen35SlabDesc; num_slabs] | final_norm[hs]
        // Synced ONCE at model load via Method 6 (n_in=1, n_out=0), read-only forever.
        let mut meta_ptr: *mut u8 = std::ptr::null_mut();
        let mut meta_size: usize = 0;
        let mut meta_dsp_va: u64 = 0;
        let mut meta_final_norm_off: u32 = 0;
        if !has_moe && !slabs.is_empty() && slabs.iter().all(|s| s.dsp_va != 0) {
            let descs_bytes = slabs.len() * std::mem::size_of::<Qwen35SlabDesc>();
            let fn_off = align_up(descs_bytes as u64, 128) as usize;
            let fn_bytes = final_norm.len() * std::mem::size_of::<f32>();
            let alloc_sz = align_up((fn_off + fn_bytes) as u64, 4096) as usize;
            if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                unsafe {
                    std::ptr::write_bytes(ptr, 0, alloc_sz);
                    let dst_slabs = ptr as *mut Qwen35SlabDesc;
                    for (i, s) in slabs.iter().enumerate() {
                        std::ptr::write(dst_slabs.add(i), s.desc_template);
                    }
                    std::ptr::copy_nonoverlapping(
                        final_norm.as_ptr() as *const u8,
                        ptr.add(fn_off),
                        fn_bytes,
                    );
                }
                let mut mapped_va = 0u64;
                if let Ok(fd) = rpc.to_fd(ptr) {
                    let mut sync_args = [RemoteArg {
                        buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz },
                    }];
                    if rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args).is_ok() {
                        if let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz) {
                            if rva != 0 && rva.saturating_add(alloc_sz as u64) <= u32::MAX as u64 {
                                mapped_va = rva;
                            } else if rva != 0 {
                                rpc.unmap_static(rva, alloc_sz);
                            }
                        }
                    }
                }
                if mapped_va != 0 {
                    meta_ptr = ptr;
                    meta_size = alloc_sz;
                    meta_dsp_va = mapped_va;
                    meta_final_norm_off = fn_off as u32;
                } else {
                    rpc.free_rpcmem(ptr);
                }
            }
        }

        let static_mapped_bytes = qwen35_static_mapped_bytes(
            total_slab_bytes,
            lm_head_size,
            meta_size,
            state_total_bytes,
            snap_total_bytes,
            has_moe,
        );
        let model_pinned_bytes = total_slab_bytes
            .saturating_add(lm_head_size as u64)
            .saturating_add(meta_size as u64);

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            rpc,
            dsp_handle,
            vtcm_bytes: init_out[1],
            dsp_threads: init_out[2] as u32,
            power_vote_mask: init_out[3] as u32,
            dsp_lease,
            slabs,
            moe,
            lm_head_name,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            lm_head_hi_off,
            lm_head_is_q3,
            lm_head_striped,
            meta_ptr,
            meta_size,
            meta_dsp_va,
            meta_final_norm_off,
            kv_format,
            state_layout,
            state_total_bytes,
            max_verify_batch,
            snap_step_stride,
            layer_snap_offs,
            restore_entries,
            sliding_restore_layers,
            static_mapped_bytes,
            model_pinned_bytes,
            mem_avail_at_load,
            aux_tap_tracker: AuxTapOwnerTracker::new(),
            final_norm,
            inv_freq,
            sliding_inv_freq,
        })
    }

    /// KV cache format selected at model load (`AEGON_HEX_KV`).
    #[inline]
    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    /// Whether the statically mapped DSP `lm_head` uses the word-striped layout.
    #[inline]
    pub fn lm_head_striped(&self) -> bool {
        self.lm_head_striped
    }

    pub fn ensure_dsp_active(&self) -> Result<(), String> {
        self.dsp_lease.ensure_active(&self.rpc, self.dsp_handle)
    }

    pub fn yield_dsp(&self) {
        self.dsp_lease.yield_resources(&self.rpc, self.dsp_handle);
    }

    fn invoke_dsp_mat(
        &self,
        dsp_va: u64,
        is_q3: bool,
        striped: bool,
        hi_off: u32,
        sc_off: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<u64, String> {
        let mut dummy_mat = 0u32;
        let mut stats = [0u64; 4];
        let stripe_flag = if striped { crate::AEGON_GEMV_FLAG_STRIPE } else { 0u32 };
        if is_q3 {
            let params = [
                rows as u32,
                cols as u32,
                hi_off,
                sc_off,
                batch as u32,
                1u32,
                dsp_va as u32,
                u32::MAX,
                0u32,
                stripe_flag,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 19, 3, 2, &mut args)?;
            Ok(stats[1])
        } else if batch == 1 {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                1u32,
                dsp_va as u32,
                u32::MAX,
                0u32,
                stripe_flag,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 3, 3, 2, &mut args)?;
            Ok(stats[1])
        } else {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                batch as u32,
                dsp_va as u32,
                0u32,
                0u32,
                stripe_flag,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 10, 3, 2, &mut args)?;
            Ok(stats[1])
        }
    }

    fn invoke_dsp_mat_top2(
        &self,
        dsp_va: u64,
        striped: bool,
        sc_off: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &[f32],
        out_top2: &mut [crate::DspTop2],
    ) -> Result<u64, String> {
        debug_assert!(batch >= 1 && batch <= MAX_VERIFY_BATCH && out_top2.len() >= batch);
        let mut dummy_mat = 0u32;
        let mut stats = [0u64; 4];
        let flags = crate::AEGON_GEMV_FLAG_TOP2
            | if striped { crate::AEGON_GEMV_FLAG_STRIPE } else { 0u32 };
        if batch == 1 {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                1u32,
                dsp_va as u32,
                u32::MAX,
                0u32,
                flags,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: out_top2.as_mut_ptr().cast(), n_len: std::mem::size_of::<crate::DspTop2>() } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 3, 3, 2, &mut args)?;
            Ok(stats[1])
        } else {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                batch as u32,
                dsp_va as u32,
                0u32,
                0u32,
                flags,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: out_top2.as_mut_ptr().cast(), n_len: batch * std::mem::size_of::<crate::DspTop2>() } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 10, 3, 2, &mut args)?;
            Ok(stats[1])
        }
    }

    /// Returns `(lm_head_dsp_va, lm_head_sc_off)` when the target's tied Q4_G32 `lm_head` is
    /// statically mapped in 32-bit Hexagon DSP VA (reused zero-copy by the NPU MTP drafter).
    #[inline]
    pub(crate) fn lm_head_dsp_info(&self) -> Option<(u32, u32)> {
        if self.cfg.tie_word_embeddings
            && !self.lm_head_is_q3
            && self.lm_head_dsp_va != 0
            && self.lm_head_dsp_va <= u32::MAX as u64
        {
            Some((self.lm_head_dsp_va as u32, self.lm_head_sc_off))
        } else {
            None
        }
    }

    /// Returns `(lm_head_dsp_va, lm_head_sc_off, lm_head_striped)` for any Q4_G32 `lm_head`
    /// statically mapped in 32-bit Hexagon DSP VA (works for both tied and untied targets).
    #[inline]
    pub(crate) fn lm_head_dsp_info_any(&self) -> Option<(u32, u32, bool)> {
        if !self.lm_head_is_q3
            && self.lm_head_dsp_va != 0
            && self.lm_head_dsp_va <= u32::MAX as u64
        {
            Some((
                self.lm_head_dsp_va as u32,
                self.lm_head_sc_off,
                self.lm_head_striped,
            ))
        } else {
            None
        }
    }
}

impl Drop for Qwen35HexagonModel {
    fn drop(&mut self) {
        if self.meta_dsp_va != 0 {
            self.rpc.unmap_static(self.meta_dsp_va, self.meta_size);
        }
        if !self.meta_ptr.is_null() {
            self.rpc.free_rpcmem(self.meta_ptr);
        }
        if self.lm_head_dsp_va != 0 {
            self.rpc.unmap_static(self.lm_head_dsp_va, self.lm_head_size);
        }
        if !self.lm_head_ptr.is_null() {
            self.rpc.free_rpcmem(self.lm_head_ptr);
        }
        for slab in &self.slabs {
            if slab.dsp_va != 0 {
                self.rpc.unmap_static(slab.dsp_va, slab.size);
            }
            self.rpc.free_rpcmem(slab.ptr);
        }
        if let Some(ref moe) = self.moe {
            for slab in &moe.trunk_slabs {
                if slab.dsp_va != 0 {
                    self.rpc.unmap_static(slab.dsp_va, slab.size);
                }
                self.rpc.free_rpcmem(slab.ptr);
            }
        }
        self.rpc.close(self.dsp_handle);
    }
}

/// Fill one token's 128-float Hexagon RoPE table (`aux[0..half]` = cos, `aux[64..64+half]` = sin)
/// using Qwen3.5 interleaved M-RoPE axes.
#[inline]
pub fn fill_qwen35_mrope_aux(
    inv_freq: &[f32],
    sections: [usize; 3],
    rope: RopePos,
    aux_128: &mut [f32],
) {
    for (i, &inv_f) in inv_freq.iter().enumerate() {
        let ang = rope[mrope_axis(i, sections)] as f32 * inv_f;
        aux_128[i] = ang.cos();
        aux_128[64 + i] = ang.sin();
    }
}

fn fill_qwen35_sliding_rope_aux(inv_freq: &[f32], rope: RopePos, aux_128: &mut [f32]) {
    let p = rope[0] as f32;
    for (i, &inv_f) in inv_freq.iter().enumerate() {
        let ang = p * inv_f;
        aux_128[i] = ang.cos();
        aux_128[64 + i] = ang.sin();
    }
}

/// Fill `[full: b * 128 | optional sliding: b * 128]` into `aux_buf`, returning total floats written.
fn fill_qwen35_aux_batch(
    model: &Qwen35HexagonModel,
    ropes: &[RopePos],
    aux_buf: &mut [f32],
) -> usize {
    let b = ropes.len();
    let sections = model.cfg.mrope_sections;
    for (t, &rp) in ropes.iter().enumerate() {
        fill_qwen35_mrope_aux(&model.inv_freq, sections, rp, &mut aux_buf[t * 128..(t + 1) * 128]);
    }
    if let Some(ref s_inv) = model.sliding_inv_freq {
        let base = b * 128;
        for (t, &rp) in ropes.iter().enumerate() {
            fill_qwen35_sliding_rope_aux(
                s_inv,
                rp,
                &mut aux_buf[base + t * 128..base + (t + 1) * 128],
            );
        }
        b * 256
    } else {
        b * 128
    }
}

struct Qwen35MoeSessionState {
    expert_cache: HexagonExpertCache,
    cache_budget_bytes: usize,
    va_reserve_bytes: usize,
    step_link: Option<StepLink>,
    step_link_mem: Option<(*mut u8, u64)>,
    lookahead_enabled: bool,
    prefetch_top: usize,
    lookahead_hidden: Vec<f32>,
    lookahead_mixed_b: Vec<f32>,
    lookahead_eids: Vec<u32>,
    lookahead_scratch: Vec<i16>,
    requested_prefill_b: usize,
    max_prefill_batch: usize,
}

unsafe impl Send for Qwen35MoeSessionState {}

impl Qwen35MoeSessionState {
    fn new(model: &Qwen35HexagonModel, moe_data: &Qwen35MoeModelData) -> Result<Self, String> {
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let n_moe_layers = cfg.num_hidden_layers.saturating_sub(moe.first_moe_layer);
        let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);

        // Map StepLinkMem BEFORE expert cache slabs (737e722) so all session-lifetime static
        // buffers are placed in 32-bit CDSP VA before the cache takes slabs.
        let (step_link, step_link_mem) = match open_step_link_raw(&model.rpc, model.dsp_handle) {
            Ok((link, mem)) => (Some(link), Some(mem)),
            Err(_) => (None, None),
        };

        let all_aegon = !moe_data.expert_names.is_empty()
            && moe_data.expert_names.iter().all(|en| en.is_aegon());
        let already_pinned = model
            .model_pinned_bytes
            .saturating_add(model.state_total_bytes as u64)
            .saturating_add(if step_link_mem.is_some() {
                align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096)
            } else {
                0
            });
        let live_avail = aegon_core::mem_guard::read_mem_available_bytes();
        let eff_mem_avail = match (model.mem_avail_at_load, live_avail) {
            (Some(at_load), Some(live)) => Some(at_load.min(live.saturating_add(already_pinned))),
            (Some(at_load), None) => Some(at_load),
            (None, Some(live)) => Some(live.saturating_add(already_pinned)),
            (None, None) => None,
        };
        let env = Qwen35BudgetEnv::from_live(eff_mem_avail);
        let plan = plan_qwen35_moe_cache_with(
            cfg,
            moe,
            &moe_data.expert_names,
            moe_data.max_expert_bytes,
            model.static_mapped_bytes,
            model.static_mapped_bytes,
            env,
        );
        if let Some((req, actual)) = plan.explicit_clamped {
            aegon_core::mem_guard::warn_clamped_moe_cache(req, actual);
        }
        let cache_budget_bytes = plan.cache_budget_bytes;
        let va_reserve_bytes = plan.va_reserve_bytes;

        let expert_cache_res = if all_aegon {
            build_qwen35_aegon_expert_cache(
                Arc::clone(&model.rpc),
                model.dsp_handle,
                &model.weights,
                cfg,
                moe,
                &moe_data.expert_names,
                &plan,
            )
        } else {
            HexagonExpertCache::new_with_max_va(
                Arc::clone(&model.rpc),
                model.dsp_handle,
                cfg.num_hidden_layers,
                moe.num_experts,
                moe.top_k,
                moe_data.max_expert_bytes,
                Some(cache_budget_bytes),
                total_model_experts,
            )
        };
        let expert_cache = match expert_cache_res {
            Ok(c) => c,
            Err(e) => {
                drop(step_link);
                if let Some((ptr, va)) = step_link_mem {
                    let sz = std::mem::size_of::<StepLinkMem>();
                    if va != 0 {
                        model.rpc.unmap_static(va, sz);
                    }
                    model.rpc.free_rpcmem(ptr);
                }
                return Err(e);
            }
        };
        if crate::dense_profile_enabled() && expert_cache.two_pool_info().is_none() {
            let slots = expert_cache.slot_count();
            let pct = if total_model_experts > 0 {
                100.0 * (slots as f64) / (total_model_experts as f64)
            } else {
                0.0
            };
            eprintln!(
                "[qwen35-moe] expert_cache: {slots}/{total_model_experts} slots ({pct:.1}%, {:.1} MiB / {:.1} MiB budget)",
                (slots * expert_cache.slot_stride()) as f64 / (1024.0 * 1024.0),
                cache_budget_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        let lookahead_enabled = std::env::var("AEGON_MOE_LOOKAHEAD")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let prefetch_top: usize = std::env::var("AEGON_MOE_PREFETCH_TOP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(moe.top_k)
            .clamp(1, moe.top_k);
        let requested_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Q4_PREFILL_MAX_B)
            .clamp(1, Q4_PREFILL_MAX_B);
        let max_prefill_batch =
            compute_q35_moe_max_prefill_batch_for_cache(cfg, moe, &expert_cache, requested_b);
        Ok(Self {
            expert_cache,
            cache_budget_bytes,
            va_reserve_bytes,
            step_link,
            step_link_mem,
            lookahead_enabled,
            prefetch_top,
            lookahead_hidden: vec![0.0f32; cfg.hidden_size],
            lookahead_mixed_b: Vec::new(),
            lookahead_eids: Vec::with_capacity(MAX_BATCH_LOOKAHEAD_EXPERTS.max(moe.top_k)),
            lookahead_scratch: vec![0i16; cfg.hidden_size],
            requested_prefill_b: requested_b,
            max_prefill_batch,
        })
    }

    fn reopen_step_link(&mut self, model: &Qwen35HexagonModel) {
        if self.step_link.is_some() {
            return;
        }
        let Some((ptr, dsp_va)) = self.step_link_mem else {
            return;
        };
        if dsp_va == 0
            || dsp_va > u32::MAX as u64
            || (ptr as usize) % std::mem::align_of::<StepLinkMem>() != 0
        {
            return;
        }
        unsafe { std::ptr::write_bytes(ptr, 0, std::mem::size_of::<StepLinkMem>()) };
        let (rpc_c, handle) = (Arc::clone(&model.rpc), model.dsp_handle);
        let serve = Box::new(move |params: [u32; 3]| {
            let mut args = [RemoteArg {
                buf: RemoteBuf {
                    pv: params.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(&params),
                },
            }];
            rpc_c.invoke_untimed(handle, METHOD_STEP_LINK_SERVE, 1, 0, &mut args)
        });
        if let Ok(mut link) = unsafe { StepLink::new(ptr.cast(), dsp_va as u32, serve) } {
            let _ = link.pause();
            self.step_link = Some(link);
        }
    }

    fn pause_step_link(&mut self) -> Result<(), String> {
        if let Some(link) = self.step_link.as_mut() {
            link.pause()?;
        }
        Ok(())
    }

    /// Release enough statically mapped expert-cache VA so `drafter_va_bytes` fits inside
    /// `HEXAGON_MAX_MAPPED_RPCMEM_BYTES` while preserving the 16 MiB runtime VA headroom
    /// (for `aux_tap` + transient RPC buffers) and the minimum required expert slot count.
    fn reserve_va_for_drafter(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        drafter_va_bytes: usize,
    ) -> Result<usize, String> {
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let n_moe_layers = cfg.num_hidden_layers.saturating_sub(moe.first_moe_layer);
        let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);
        let max_cache_and_drafter = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
            .saturating_sub(model.static_mapped_bytes.saturating_add(self.va_reserve_bytes as u64))
            as usize;
        let current_free = max_cache_and_drafter.saturating_sub(self.expert_cache.total_bytes());
        let release_needed = drafter_va_bytes.saturating_sub(current_free);
        if release_needed == 0 {
            return Ok(0);
        }

        let min_slots = (moe.top_k * 2).max(32);
        let had_step_link = self.step_link.take().is_some();
        let res = self.expert_cache.release_va(
            model.dsp_handle,
            release_needed,
            min_slots,
            total_model_experts,
        );
        self.max_prefill_batch = compute_q35_moe_max_prefill_batch_for_cache(
            cfg,
            moe,
            &self.expert_cache,
            self.requested_prefill_b,
        );
        if had_step_link {
            self.reopen_step_link(model);
        }
        res
    }

    /// Restore expert-cache VA up to the full `HEXAGON_MAX_MAPPED_RPCMEM_BYTES - static - va_reserve`
    /// budget (e.g. after a drafter fails to load or is detached).
    fn restore_drafter_va(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
    ) -> usize {
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let n_moe_layers = cfg.num_hidden_layers.saturating_sub(moe.first_moe_layer);
        let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);
        let target_max_va = (HEXAGON_MAX_MAPPED_RPCMEM_BYTES
            .saturating_sub(model.static_mapped_bytes.saturating_add(self.va_reserve_bytes as u64))
            as usize)
            .min(self.cache_budget_bytes);
        let had_step_link = self.step_link.take().is_some();
        let added =
            self.expert_cache
                .restore_va(model.dsp_handle, target_max_va, total_model_experts);
        self.max_prefill_batch = compute_q35_moe_max_prefill_batch_for_cache(
            cfg,
            moe,
            &self.expert_cache,
            self.requested_prefill_b,
        );
        if had_step_link {
            self.reopen_step_link(model);
        }
        added
    }

    fn shutdown(&mut self, rpc: &FastRpc, profile: bool) {
        let st = self.expert_cache.stats();
        let tp_stats = self.expert_cache.two_pool_stats();
        let dio_stats = self.expert_cache.direct_io_stats();
        let t2_stats = self.expert_cache.ram_tier_stats();
        self.expert_cache.drain_prefetches();
        // Stop DSP step_link worker before unmapping the mailbox rpcmem.
        self.step_link.take();
        if let Some((ptr, va)) = self.step_link_mem.take() {
            let sz = std::mem::size_of::<StepLinkMem>();
            if va != 0 {
                rpc.unmap_static(va, sz);
            }
            rpc.free_rpcmem(ptr);
        }
        if profile && (st.hits + st.misses) > 0 {
            if let Some((dts, caps, pbytes, cs)) = tp_stats {
                eprintln!(
                    "[qwen35-moe Profile] two-pool: {}={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={}) | {}={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={})",
                    expert_dtype_label(dts[0]),
                    cs[0].hit_rate() * 100.0,
                    cs[0].hits,
                    cs[0].hits + cs[0].misses,
                    caps[0],
                    pbytes[0] as f64 / (1024.0 * 1024.0),
                    cs[0].evictions,
                    expert_dtype_label(dts[1]),
                    cs[1].hit_rate() * 100.0,
                    cs[1].hits,
                    cs[1].hits + cs[1].misses,
                    caps[1],
                    pbytes[1] as f64 / (1024.0 * 1024.0),
                    cs[1].evictions,
                );
            }
            if let Some((path_label, dio)) = dio_stats {
                eprintln!(
                    "[aegon-dio qwen35-dsp] path={} direct_reads={} bounce_reads={} buffered_reads={} bytes={} ({:.1} MiB)",
                    path_label,
                    dio.direct_reads,
                    dio.bounce_reads,
                    dio.buffered_reads,
                    dio.bytes_read,
                    dio.bytes_read as f64 / (1024.0 * 1024.0),
                );
            }
            if let Some(t2) = t2_stats {
                eprintln!(
                    "[aegon-t2 qwen35-dsp] hits={} misses={} ({:.1}%) demotions={} evictions={} resident={:.1} MiB (peak={:.1} MiB)",
                    t2.hits,
                    t2.misses,
                    t2.hit_rate() * 100.0,
                    t2.demotions,
                    t2.evictions,
                    t2.bytes_resident as f64 / (1024.0 * 1024.0),
                    t2.peak_bytes_resident as f64 / (1024.0 * 1024.0),
                );
            }
        }
    }

    fn invoke_layer_start(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        rel_layer: usize,
        pos: usize,
        state_dsp_va: u64,
        aux_buf: &[f32],
        h: &[f32],
        want_lookahead: bool,
        route_out: &mut Qwen4RouteOut,
    ) -> Result<(), String> {
        self.pause_step_link()?;
        let mut desc = moe_data.layer_descs[rel_layer];
        desc.pos = pos as u32;
        desc.state_dsp_va = state_dsp_va as u32;
        let mut stats = [0u64; 4];
        if want_lookahead {
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&desc as *const Qwen4LayerDesc) as *mut c_void,
                        n_len: std::mem::size_of::<Qwen4LayerDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: aux_buf.as_ptr() as *mut c_void,
                        n_len: 128 * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: h.as_ptr() as *mut c_void,
                        n_len: h.len() * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (route_out as *mut Qwen4RouteOut).cast(),
                        n_len: std::mem::size_of::<Qwen4RouteOut>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.lookahead_hidden.as_mut_ptr().cast(),
                        n_len: h.len() * 4,
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 8, 3, 3, &mut args)
        } else {
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&desc as *const Qwen4LayerDesc) as *mut c_void,
                        n_len: std::mem::size_of::<Qwen4LayerDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: aux_buf.as_ptr() as *mut c_void,
                        n_len: 128 * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: h.as_ptr() as *mut c_void,
                        n_len: h.len() * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (route_out as *mut Qwen4RouteOut).cast(),
                        n_len: std::mem::size_of::<Qwen4RouteOut>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 8, 3, 2, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_moe_step(
        &mut self,
        model: &Qwen35HexagonModel,
        method: u32,
        step: &Qwen4MoeStepDesc,
        aux_buf: &[f32],
        h_out: &mut [f32],
        miss_ptrs: &[usize],
        miss_vas: &[u32],
        miss_sync_lens: &[usize],
        miss_slot_strides: &[usize],
        next_route: &mut Qwen4RouteOut,
        stats: &mut [u64; 4],
    ) -> Result<(), String> {
        debug_assert_eq!(miss_ptrs.len(), miss_sync_lens.len());
        debug_assert_eq!(miss_vas.len(), miss_sync_lens.len());
        debug_assert_eq!(miss_slot_strides.len(), miss_sync_lens.len());
        let hs = model.cfg.hidden_size;
        if let Some(link) = self.step_link.as_mut() {
            for (&p, &sync_len) in miss_ptrs.iter().zip(miss_sync_lens) {
                cache_write_back(p as *const u8, sync_len);
            }
            let aux_arr: &[f32; 128] = aux_buf[..128]
                .try_into()
                .map_err(|_| "aux_buf shorter than 128 floats")?;
            link.post_with_sync_lens(
                method,
                step.as_bytes(),
                aux_arr,
                miss_vas,
                miss_sync_lens,
                miss_slot_strides,
            )?;
            let h_dst = match step.return_h_streams {
                1 => &mut h_out[..hs],
                2 => &mut self.lookahead_hidden[..hs],
                _ => &mut [][..],
            };
            link.wait(stats, Some(next_route.as_bytes_mut()), h_dst)?;
            return Ok(());
        }

        // FastRPC fallback: enforce n_in + n_out <= 16 (n_out = 3, base n_in = 2 => <= 11 inline syncs).
        let (inline_ptrs, inline_lens): (&[usize], &[usize]) = if miss_ptrs.len() > 11 {
            sync_miss_ptrs_fastrpc_per_slot(
                &model.rpc,
                model.dsp_handle,
                miss_ptrs,
                miss_sync_lens,
            )?;
            (&[], &[])
        } else {
            (miss_ptrs, miss_sync_lens)
        };

        let mut dummy_h = [0.0f32; 1];
        let mut args: Vec<RemoteArg> = Vec::with_capacity(5 + inline_ptrs.len());
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (step as *const Qwen4MoeStepDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4MoeStepDesc>(),
            },
        });
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: aux_buf.as_ptr() as *mut c_void,
                n_len: 128 * 4,
            },
        });
        for (&mp, &sync_len) in inline_ptrs.iter().zip(inline_lens) {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: mp as *mut c_void,
                    n_len: sync_len,
                },
            });
        }
        let n_in = args.len() as u32;
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (next_route as *mut Qwen4RouteOut).cast(),
                n_len: std::mem::size_of::<Qwen4RouteOut>(),
            },
        });
        if step.return_h_streams == 1 {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: h_out.as_mut_ptr().cast(),
                    n_len: hs * 4,
                },
            });
        } else if step.return_h_streams == 2 {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: self.lookahead_hidden.as_mut_ptr().cast(),
                    n_len: hs * 4,
                },
            });
        } else {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: dummy_h.as_mut_ptr().cast(),
                    n_len: 4,
                },
            });
        }
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: stats.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(stats),
            },
        });
        model.rpc.invoke(model.dsp_handle, method, n_in, 3, &mut args)
    }

    fn run_single(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        pos: usize,
        state_dsp_va: u64,
        aux_buf: &[f32],
        h: &mut [f32],
    ) -> Result<(), String> {
        let res = self.run_single_inner(model, moe_data, pos, state_dsp_va, aux_buf, h);
        let pause_res = self.pause_step_link();
        res?;
        pause_res
    }

    fn run_single_inner(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        pos: usize,
        state_dsp_va: u64,
        aux_buf: &[f32],
        h: &mut [f32],
    ) -> Result<(), String> {
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let hs = cfg.hidden_size;
        let top_k = moe.top_k;
        let first_moe = moe.first_moe_layer;
        let n_moe = cfg.num_hidden_layers - first_moe;

        let mut route = Qwen4RouteOut::default();
        let mut next_route = Qwen4RouteOut::default();
        let mut stats = [0u64; 4];

        let mut trunk_already_run = false;
        let mut have_lookahead_hidden = false;
        for rel in 0..n_moe {
            let l = first_moe + rel;
            if !trunk_already_run {
                let want_la = self.lookahead_enabled && (rel + 1 < n_moe);
                self.invoke_layer_start(
                    model,
                    moe_data,
                    rel,
                    pos,
                    state_dsp_va,
                    aux_buf,
                    h,
                    want_la,
                    &mut route,
                )?;
                have_lookahead_hidden = want_la;
            }

            let en = &moe_data.expert_names[rel];
            let slot_stride = self.expert_cache.slot_stride();

            let plan = self.expert_cache.plan_decode_layer(
                &model.weights,
                l,
                en,
                &route.top_idx[..top_k],
                &route.top_w[..top_k],
            )?;

            if self.lookahead_enabled && have_lookahead_hidden && rel + 1 < n_moe {
                moe_data.lookahead_routers[rel + 1].predict_batch(
                    &self.lookahead_hidden,
                    1,
                    top_k,
                    top_k.min(self.prefetch_top),
                    &mut self.lookahead_eids,
                    &mut self.lookahead_scratch,
                );
                let _ = self.expert_cache.hint_next_layer_experts(
                    &model.weights,
                    l + 1,
                    &moe_data.expert_names[rel + 1],
                    &self.lookahead_eids,
                );
            }

            let can_fuse_next = rel + 1 < n_moe;
            let want_next_lookahead = can_fuse_next && self.lookahead_enabled && (rel + 2 < n_moe);
            let make_base_step = |items: &[StepExpertItem], with_next: bool| {
                let mut s = build_qwen35_moe_step_desc(
                    en,
                    hs,
                    moe.expert_intermediate,
                    top_k,
                    items,
                );
                if with_next {
                    if can_fuse_next {
                        s.has_next_layer = 1;
                        s.next_layer = moe_data.layer_descs[rel + 1];
                        s.next_layer.pos = pos as u32;
                        s.next_layer.state_dsp_va = state_dsp_va as u32;
                        if want_next_lookahead {
                            s.return_h_streams = 2;
                        }
                    } else {
                        s.return_h_streams = 1;
                    }
                }
                s
            };

            if plan.miss_exec.is_empty() {
                let hit_items = plan.hit_items();
                let step = make_base_step(&hit_items, true);
                self.invoke_moe_step(
                    model, 9, &step, aux_buf, h, &[], &[], &[], &[], &mut next_route, &mut stats,
                )?;
            } else if plan.miss_jobs.is_empty() {
                let all_exec = plan.all_items();
                let step = make_base_step(&all_exec, true);
                self.invoke_moe_step(
                    model,
                    9,
                    &step,
                    aux_buf,
                    h,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &plan.miss_slot_strides,
                    &mut next_route,
                    &mut stats,
                )?;
            } else if plan.hits.len() < 4 || plan.miss_jobs.len() < 2 {
                run_miss_jobs_dio(
                    &plan.miss_jobs,
                    en,
                    slot_stride,
                    self.expert_cache.direct_pool(),
                )?;
                let all_exec = plan.all_items();
                let step = make_base_step(&all_exec, true);
                self.invoke_moe_step(
                    model,
                    9,
                    &step,
                    aux_buf,
                    h,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &plan.miss_slot_strides,
                    &mut next_route,
                    &mut stats,
                )?;
            } else {
                let hit_items = plan.hit_items();
                let hit_step = make_base_step(&hit_items, false);
                let dio_pool = self.expert_cache.direct_pool();
                if let Some(link) = self.step_link.as_mut() {
                    let aux_arr: &[f32; 128] = aux_buf[..128]
                        .try_into()
                        .map_err(|_| "aux_buf shorter than 128 floats")?;
                    link.post(14, hit_step.as_bytes(), aux_arr, &[], 0)?;
                    std::thread::scope(|s| {
                        run_miss_jobs_in_scope_dio(s, &plan.miss_jobs, en, slot_stride, dio_pool)
                    })?;
                    let mut hit_stats = [0u64; 4];
                    link.wait(&mut hit_stats, None, &mut [])?;
                } else {
                    let rpc_res: Result<(), String> = std::thread::scope(|s| {
                        let rpc_handle = s.spawn(|| {
                            let mut hit_stats = [0u64; 4];
                            let mut hit_args = [
                                RemoteArg {
                                    buf: RemoteBuf {
                                        pv: (&hit_step as *const Qwen4MoeStepDesc) as *mut c_void,
                                        n_len: std::mem::size_of::<Qwen4MoeStepDesc>(),
                                    },
                                },
                                RemoteArg {
                                    buf: RemoteBuf {
                                        pv: hit_stats.as_mut_ptr().cast(),
                                        n_len: std::mem::size_of_val(&hit_stats),
                                    },
                                },
                            ];
                            model.rpc.invoke(model.dsp_handle, 14, 1, 1, &mut hit_args)
                        });
                        let io_res = run_miss_jobs_in_scope_dio(
                            s,
                            &plan.miss_jobs,
                            en,
                            slot_stride,
                            dio_pool,
                        );
                        let rpc_r = rpc_handle
                            .join()
                            .map_err(|_| "Method 14 worker thread panicked".to_string())?;
                        io_res?;
                        rpc_r
                    });
                    rpc_res?;
                }

                let miss_items = plan.miss_items();
                let miss_step = make_base_step(&miss_items, true);
                self.invoke_moe_step(
                    model,
                    15,
                    &miss_step,
                    aux_buf,
                    h,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &plan.miss_slot_strides,
                    &mut next_route,
                    &mut stats,
                )?;
            }

            if can_fuse_next {
                route = next_route;
                trunk_already_run = true;
                have_lookahead_hidden = want_next_lookahead;
            } else {
                trunk_already_run = false;
                have_lookahead_hidden = false;
            }
        }
        Ok(())
    }

    fn invoke_prefill_moe_chunk(
        model: &Qwen35HexagonModel,
        desc: &Qwen4PrefillDesc,
        groups: &[Qwen4ExpGroup],
        miss_ptrs: &[usize],
        miss_sync_lens: &[usize],
        h_out: Option<&mut [f32]>,
        next_routes: Option<&mut [Qwen4RouteOut]>,
        next_la_out: Option<&mut [f32]>,
    ) -> Result<(), String> {
        debug_assert_eq!(miss_ptrs.len(), miss_sync_lens.len());
        let mut dummy_grp = Qwen4ExpGroup::default();
        let mut dummy_h = [0.0f32; 1];
        let mut stats = [0u64; 4];

        let mut args: Vec<RemoteArg> = Vec::with_capacity(5 + miss_ptrs.len());
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (desc as *const Qwen4PrefillDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
            },
        });
        if groups.is_empty() {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut dummy_grp as *mut Qwen4ExpGroup).cast(),
                    n_len: std::mem::size_of::<Qwen4ExpGroup>(),
                },
            });
        } else {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: groups.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(groups),
                },
            });
        }
        for (&mp, &sync_len) in miss_ptrs.iter().zip(miss_sync_lens) {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: mp as *mut c_void,
                    n_len: sync_len,
                },
            });
        }
        let n_in = args.len() as u32;

        if let Some(ro) = next_routes {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: ro.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(ro),
                },
            });
        } else if let Some(ho) = h_out {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: ho.as_mut_ptr().cast(),
                    n_len: ho.len() * 4,
                },
            });
        } else {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: dummy_h.as_mut_ptr().cast(),
                    n_len: 4,
                },
            });
        }
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: stats.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&stats),
            },
        });
        let mut n_out = 2u32;
        if let Some(la) = next_la_out {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: la.as_mut_ptr().cast(),
                    n_len: la.len() * 4,
                },
            });
            n_out = 3u32;
        }
        model.rpc.invoke(model.dsp_handle, 16, n_in, n_out, &mut args)
    }

    fn run_batch(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        pos0: usize,
        batch: usize,
        state_dsp_va: u64,
        snap_dsp_va: u64,
        snap_step_stride: usize,
        aux_batch: &[f32],
        h_buf: &mut [f32],
        need_final_h: bool,
    ) -> Result<(), String> {
        self.pause_step_link()?;
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let hs = cfg.hidden_size;
        let top_k = moe.top_k;
        let first_moe = moe.first_moe_layer;
        let n_moe = cfg.num_hidden_layers - first_moe;

        let mut routes = vec![Qwen4RouteOut::default(); batch];
        let mut trunk_stats = [0u64; 4];
        let mut trunk_already_run = false;
        let mut have_la_mixed = false;

        for rel in 0..n_moe {
            let l = first_moe + rel;
            if !trunk_already_run {
                let mut ldesc = moe_data.layer_descs[rel];
                ldesc.pos = pos0 as u32;
                ldesc.state_dsp_va = state_dsp_va as u32;

                let want_la = self.lookahead_enabled && (rel + 1 < n_moe);
                if want_la && self.lookahead_mixed_b.len() < batch * hs {
                    self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
                }
                let (snap_conv_off, snap_s_off) = model.layer_snap_offs[l];
                let trunk_flags = 1u32 | if want_la { 2u32 } else { 0u32 };
                let trunk_desc = Qwen4PrefillDesc {
                    op_code: 0,
                    batch: batch as u32,
                    flags: trunk_flags,
                    hs: hs as u32,
                    hc: 1,
                    inter: moe.expert_intermediate as u32,
                    gate_bytes: 0,
                    up_bytes: 0,
                    n_groups: 0,
                    snap_dsp_va: snap_dsp_va as u32,
                    snap_step_stride: snap_step_stride as u32,
                    snap_conv_off,
                    snap_s_off,
                    exps_had_log2: 0,
                    top_k: top_k as u32,
                    layer: ldesc,
                };
                if want_la {
                    let mut args = [
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: (&trunk_desc as *const Qwen4PrefillDesc) as *mut c_void,
                                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: aux_batch.as_ptr() as *mut c_void,
                                n_len: batch * 128 * 4,
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: h_buf.as_ptr() as *mut c_void,
                                n_len: batch * hs * 4,
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: routes.as_mut_ptr().cast(),
                                n_len: batch * std::mem::size_of::<Qwen4RouteOut>(),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: trunk_stats.as_mut_ptr().cast(),
                                n_len: std::mem::size_of_val(&trunk_stats),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: self.lookahead_mixed_b.as_mut_ptr().cast(),
                                n_len: batch * hs * 4,
                            },
                        },
                    ];
                    model.rpc.invoke(model.dsp_handle, 16, 3, 3, &mut args)?;
                } else {
                    let mut args = [
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: (&trunk_desc as *const Qwen4PrefillDesc) as *mut c_void,
                                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: aux_batch.as_ptr() as *mut c_void,
                                n_len: batch * 128 * 4,
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: h_buf.as_ptr() as *mut c_void,
                                n_len: batch * hs * 4,
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: routes.as_mut_ptr().cast(),
                                n_len: batch * std::mem::size_of::<Qwen4RouteOut>(),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: trunk_stats.as_mut_ptr().cast(),
                                n_len: std::mem::size_of_val(&trunk_stats),
                            },
                        },
                    ];
                    model.rpc.invoke(model.dsp_handle, 16, 3, 2, &mut args)?;
                }
                have_la_mixed = want_la;
            }

            let en = &moe_data.expert_names[rel];
            let slot_stride = self.expert_cache.slot_stride();
            let plan = self.expert_cache.plan_grouped_batch(
                &model.weights,
                l,
                en,
                &routes[..batch],
                top_k,
            )?;

            if self.lookahead_enabled && have_la_mixed && rel + 1 < n_moe {
                let max_cand = MAX_BATCH_LOOKAHEAD_EXPERTS
                    .min(batch * top_k)
                    .min(moe.num_experts);
                moe_data.lookahead_routers[rel + 1].predict_batch(
                    &self.lookahead_mixed_b[..batch * hs],
                    batch,
                    top_k,
                    max_cand,
                    &mut self.lookahead_eids,
                    &mut self.lookahead_scratch,
                );
                let _ = self.expert_cache.hint_next_layer_experts(
                    &model.weights,
                    l + 1,
                    &moe_data.expert_names[rel + 1],
                    &self.lookahead_eids,
                );
            }

            let can_fuse_next = rel + 1 < n_moe;
            let want_next_la = can_fuse_next && self.lookahead_enabled && (rel + 2 < n_moe);
            if want_next_la && self.lookahead_mixed_b.len() < batch * hs {
                self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
            }

            let make_moe_desc = |n_groups: usize, extra_flags: u32, fuse_next: bool| {
                let mut desc = build_qwen35_prefill_moe_desc(
                    en,
                    batch,
                    hs,
                    moe.expert_intermediate,
                    top_k,
                    n_groups,
                    extra_flags,
                );
                if fuse_next {
                    desc.flags |= 16u32 | if want_next_la { 32u32 } else { 0u32 };
                    let mut nldesc = moe_data.layer_descs[rel + 1];
                    nldesc.pos = pos0 as u32;
                    nldesc.state_dsp_va = state_dsp_va as u32;
                    let (ns_conv, ns_s) = model.layer_snap_offs[l + 1];
                    desc.snap_dsp_va = snap_dsp_va as u32;
                    desc.snap_step_stride = snap_step_stride as u32;
                    desc.snap_conv_off = ns_conv;
                    desc.snap_s_off = ns_s;
                    desc.layer = nldesc;
                }
                desc
            };

            let n_miss_uniq = plan.miss_groups.len();
            let mut miss_ranges: Vec<std::ops::Range<usize>> = Vec::new();
            let mut ms = 0usize;
            while ms < n_miss_uniq {
                let me = (ms + Q4_PREFILL_MISS_CHUNK).min(n_miss_uniq);
                miss_ranges.push(ms..me);
                ms = me;
            }
            let dio_pool = self.expert_cache.direct_pool();

            if miss_ranges.is_empty() {
                let flags = 1u32 | 2u32 | if !can_fuse_next && need_final_h { 4u32 } else { 0u32 };
                let desc = make_moe_desc(plan.hit_groups.len(), flags, can_fuse_next);
                let h_out_opt = (!can_fuse_next && need_final_h).then_some(&mut h_buf[..batch * hs]);
                let next_ro_opt = can_fuse_next.then_some(&mut routes[..batch]);
                let next_la_opt =
                    want_next_la.then_some(&mut self.lookahead_mixed_b[..batch * hs]);
                Self::invoke_prefill_moe_chunk(
                    model,
                    &desc,
                    &plan.hit_groups,
                    &[],
                    &[],
                    h_out_opt,
                    next_ro_opt,
                    next_la_opt,
                )?;
            } else {
                let first_miss_range = miss_ranges[0].clone();
                let did_prequant = if !plan.hit_groups.is_empty() {
                    let hit_desc = make_moe_desc(plan.hit_groups.len(), 1u32, false);
                    let rpc_res: Result<(), String> = std::thread::scope(|s| {
                        let rpc_handle = s.spawn(|| {
                            Self::invoke_prefill_moe_chunk(
                                model,
                                &hit_desc,
                                &plan.hit_groups,
                                &[],
                                &[],
                                None,
                                None,
                                None,
                            )
                        });
                        let io_res = run_miss_jobs_opt_in_scope_dio(
                            s,
                            &plan.miss_jobs[first_miss_range],
                            en,
                            slot_stride,
                            dio_pool,
                        );
                        let rpc_r = rpc_handle
                            .join()
                            .map_err(|_| "Method 16 hit thread panicked".to_string())?;
                        io_res?;
                        rpc_r
                    });
                    rpc_res?;
                    true
                } else {
                    run_miss_jobs_opt_dio(
                        &plan.miss_jobs[first_miss_range],
                        en,
                        slot_stride,
                        dio_pool,
                    )?;
                    false
                };

                for ci in 0..miss_ranges.len() {
                    let r_cur = miss_ranges[ci].clone();
                    let is_last = ci + 1 == miss_ranges.len();
                    let fuse_this = is_last && can_fuse_next;
                    let flags = (if ci == 0 && !did_prequant { 1u32 } else { 0u32 })
                        | if is_last {
                            2u32 | if !fuse_this && need_final_h { 4u32 } else { 0u32 }
                        } else {
                            0u32
                        };
                    let desc = make_moe_desc(r_cur.len(), flags, fuse_this);

                    if !is_last {
                        let r_next = miss_ranges[ci + 1].clone();
                        let rpc_res: Result<(), String> = std::thread::scope(|s| {
                            let rpc_handle = s.spawn(|| {
                                Self::invoke_prefill_moe_chunk(
                                    model,
                                    &desc,
                                    &plan.miss_groups[r_cur.clone()],
                                    &plan.miss_ptrs[r_cur.clone()],
                                    &plan.miss_sync_lens[r_cur.clone()],
                                    None,
                                    None,
                                    None,
                                )
                            });
                            let io_res = run_miss_jobs_opt_in_scope_dio(
                                s,
                                &plan.miss_jobs[r_next],
                                en,
                                slot_stride,
                                dio_pool,
                            );
                            let rpc_r = rpc_handle
                                .join()
                                .map_err(|_| "Method 16 miss thread panicked".to_string())?;
                            io_res?;
                            rpc_r
                        });
                        rpc_res?;
                    } else {
                        let h_out_opt =
                            (!fuse_this && need_final_h).then_some(&mut h_buf[..batch * hs]);
                        let next_ro_opt = fuse_this.then_some(&mut routes[..batch]);
                        let next_la_opt = (fuse_this && want_next_la)
                            .then_some(&mut self.lookahead_mixed_b[..batch * hs]);
                        Self::invoke_prefill_moe_chunk(
                            model,
                            &desc,
                            &plan.miss_groups[r_cur.clone()],
                            &plan.miss_ptrs[r_cur.clone()],
                            &plan.miss_sync_lens[r_cur],
                            h_out_opt,
                            next_ro_opt,
                            next_la_opt,
                        )?;
                    }
                }
            }

            if can_fuse_next {
                trunk_already_run = true;
                have_la_mixed = want_next_la;
            } else {
                trunk_already_run = false;
                have_la_mixed = false;
            }
        }
        Ok(())
    }
}

pub struct Qwen35HexagonSession {
    pub model: Arc<Qwen35HexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pub rope_delta: i64,
    state_ptr: *mut u8,
    state_size: usize,
    state_dsp_va: u64,
    snap_ptr: *mut u8,
    snap_size: usize,
    snap_dsp_va: u64,
    moe: Option<Qwen35MoeSessionState>,
    verify_pending_batch: usize,
    cpu_pool: CpuPool,
    h: Vec<f32>,
    h_out: Vec<f32>,
    norm_buf: Vec<f32>,
    aux_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    verify_h_in: Vec<f32>,
    verify_h_out: Vec<f32>,
    verify_norm: Vec<f32>,
    verify_aux: Vec<f32>,
    logits_batch: Vec<f32>,
    logits_valid: bool,
    prefill_hidden_window: usize,
    prefill_hidden_first_pos: usize,
    prefill_hidden_buf: Vec<f32>,
    last_handoff_phases: HandoffPhaseTimings,
    hex_argmax: bool,
    hex_onecall: bool,
    verify_top2: [crate::DspTop2; MAX_VERIFY_BATCH],
    session_id: u64,
    aux_hidden_layers: Vec<usize>,
    aux_tap_cfg: AegonAuxTapCfg,
    aux_tap_ptr: *mut u8,
    aux_tap_size: usize,
    aux_tap_dsp_va: u64,
    aux_tap_rows: usize,
    aux_tap_host_synced: Cell<bool>,
    profile: bool,
    logits_hash: u64,
    prof_steps: u64,
    pub logits: Vec<f32>,
}

struct Qwen35VerifyProf {
    pos0: usize,
    b: usize,
    emb_ms: f64,
    dsp_wall_ms: f64,
    dsp_ticks: u64,
    dsp_cycles: u64,
    sub_ticks: [u64; 3],
    lm_ms: f64,
    lm_dsp_ms: f64,
}

impl Qwen35VerifyProf {
    fn emit(&self, extra_lm_ms: f64, argmax_ms: f64) {
        let dsp_kern_ms = crate::ticks_to_ms(self.dsp_ticks);
        let dsp_mhz = if self.dsp_ticks > 0 {
            (self.dsp_cycles as f64 / (self.dsp_ticks as f64 / 19_200_000.0)) / 1e6
        } else {
            0.0
        };
        eprintln!(
            "[qwen35 B={} pos={}] emb={:.1} dsp={:.1}({:.0}MHz) [dn={:.1} attn={:.1} mlp={:.1}] rpc={:.1} lm={:.1}(dsp={:.1}) argmax={:.2}",
            self.b,
            self.pos0,
            self.emb_ms,
            dsp_kern_ms,
            dsp_mhz,
            crate::ticks_to_ms(self.sub_ticks[0]),
            crate::ticks_to_ms(self.sub_ticks[1]),
            crate::ticks_to_ms(self.sub_ticks[2]),
            self.dsp_wall_ms - dsp_kern_ms,
            self.lm_ms + extra_lm_ms,
            self.lm_dsp_ms,
            argmax_ms,
        );
    }
}

impl Qwen35HexagonSession {
    pub fn new(model: Arc<Qwen35HexagonModel>, max_ctx: usize, cpu_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let state_size = model.state_total_bytes;
        let state_ptr = model.rpc.alloc_rpcmem(state_size)?;
        unsafe { std::ptr::write_bytes(state_ptr, 0, state_size) };

        let mut state_dsp_va = 0u64;
        if let Ok(fd) = model.rpc.to_fd(state_ptr) {
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: state_ptr.cast(), n_len: state_size } }];
            let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
            if let Ok(rva) = model.rpc.map_static(fd, state_ptr as u64, state_size) {
                if rva != 0 && rva <= u32::MAX as u64 {
                    state_dsp_va = rva;
                } else if rva != 0 {
                    model.rpc.unmap_static(rva, state_size);
                }
            }
        }

        let n_thr = if cpu_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            cpu_threads
        };
        let hs = cfg.hidden_size;

        let moe = if let Some(ref moe_data) = model.moe {
            match Qwen35MoeSessionState::new(&model, moe_data) {
                Ok(m) => Some(m),
                Err(e) => {
                    if state_dsp_va != 0 {
                        model.rpc.unmap_static(state_dsp_va, state_size);
                    }
                    model.rpc.free_rpcmem(state_ptr);
                    return Err(e);
                }
            }
        } else {
            None
        };

        let aux_floats = if model.sliding_inv_freq.is_some() { 256 } else { 128 };
        let session_id = model.aux_tap_tracker.alloc_session_id();
        let max_verify_b = model.max_verify_batch;
        let effective_ctx = max_ctx.min(model.state_layout.kv_capacity);
        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            rope_delta: 0,
            state_ptr,
            state_size,
            state_dsp_va,
            snap_ptr: std::ptr::null_mut(),
            snap_size: 0,
            snap_dsp_va: 0,
            moe,
            verify_pending_batch: 0,
            cpu_pool: CpuPool::new(n_thr),
            h: vec![0.0f32; hs],
            h_out: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            aux_buf: vec![0.0f32; aux_floats],
            act_q: vec![0i8; hs],
            act_sc: vec![0.0f32; hs / 32],
            act_sum: vec![0i32; hs / 32],
            verify_h_in: Vec::new(),
            verify_h_out: Vec::new(),
            verify_norm: vec![0.0f32; max_verify_b * hs],
            verify_aux: Vec::new(),
            logits_batch: Vec::new(),
            logits_valid: false,
            prefill_hidden_window: 0,
            prefill_hidden_first_pos: 0,
            prefill_hidden_buf: Vec::new(),
            last_handoff_phases: HandoffPhaseTimings::default(),
            hex_argmax: crate::hex_argmax_enabled(),
            hex_onecall: crate::hex_onecall_enabled(),
            verify_top2: [crate::DspTop2::default(); MAX_VERIFY_BATCH],
            session_id,
            aux_hidden_layers: Vec::new(),
            aux_tap_cfg: AegonAuxTapCfg::default(),
            aux_tap_ptr: std::ptr::null_mut(),
            aux_tap_size: 0,
            aux_tap_dsp_va: 0,
            aux_tap_rows: 0,
            aux_tap_host_synced: Cell::new(false),
            profile: crate::dense_profile_enabled(),
            logits_hash: crate::DENSE_LOGITS_HASH_INIT,
            prof_steps: 0,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    /// Total statically-mapped `rpcmem` bytes currently held by this session + its model.
    #[inline]
    pub fn pinned_bytes(&self) -> u64 {
        let moe_bytes = self.moe.as_ref().map_or(0u64, |m| {
            let sl = if m.step_link_mem.is_some() {
                align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096)
            } else {
                0
            };
            (m.expert_cache.total_bytes() as u64).saturating_add(sl)
        });
        self.model
            .model_pinned_bytes
            .saturating_add(self.state_size as u64)
            .saturating_add(self.snap_size as u64)
            .saturating_add(self.aux_tap_size as u64)
            .saturating_add(moe_bytes)
    }

    pub fn reset(&mut self) {
        if let Some(ref mut moe) = self.moe {
            let _ = moe.pause_step_link();
            moe.expert_cache.drain_prefetches();
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.verify_pending_batch = 0;
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);
        self.logits_valid = false;
        self.logits.fill(0.0);
        self.verify_norm.fill(0.0);
        self.prefill_hidden_first_pos = 0;
        self.prefill_hidden_buf.clear();
        // Drain any dirty Hexagon L2 lines of `state_ptr` before CPU zeroes it; otherwise
        // the subsequent Method 6 (in=1) cache clean-invalidate can flush stale DSP L2
        // DeltaNet state on top of the CPU-written zeros (exposed when DSP top-2 skips
        // the 1-4 MB logits output write that previously evicted L2).
        let mut drain_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut drain_args);
        unsafe { std::ptr::write_bytes(self.state_ptr, 0, self.state_size) };
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
    }

    /// Final hidden state AFTER the target's final RMSNorm, length `hidden_size`, for row `row`
    /// of the last `forward_verify_batch` / `forward_verify_batch_greedy`, or row `0` after
    /// `forward_token` or the end of `prefill_tokens`.
    #[inline]
    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        &self.verify_norm[row * hs..(row + 1) * hs]
    }

    /// Configure how many trailing post-final-norm hidden states `prefill_tokens` retains
    /// (`0` = disabled, default, zero cost).
    #[inline]
    pub fn set_prefill_hidden_window(&mut self, n: usize) {
        self.prefill_hidden_window = n;
        if n == 0 {
            self.prefill_hidden_buf.clear();
            self.prefill_hidden_first_pos = 0;
        }
    }

    /// Post-final-norm hidden states for up to the last `n` tokens of the last `prefill_tokens`
    /// call: returns `(first_pos, flat_slice)` where `flat_slice.len() == count * hidden_size`.
    #[inline]
    pub fn prefill_hidden(&self) -> (usize, &[f32]) {
        (self.prefill_hidden_first_pos, &self.prefill_hidden_buf)
    }

    /// True: Hexagon target sessions support tapping intermediate layer residuals for DSpark
    /// across both dense (Methods 7/12/29) and MoE (Methods 9/15/16/`step_link`) layers.
    #[inline]
    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    /// Configured tapped layer indices (empty when disabled).
    #[inline]
    pub fn aux_hidden_layers(&self) -> &[usize] {
        &self.aux_hidden_layers
    }

    fn send_aux_tap_cfg(&self, cfg: &AegonAuxTapCfg) -> Result<(), String> {
        let mut pdesc = Qwen4PrefillDesc::default();
        pdesc.op_code = 2;
        pdesc.flags = 6;
        let mut dummy_out = 0u32;
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&pdesc as *const Qwen4PrefillDesc) as *mut c_void,
                    n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (cfg as *const AegonAuxTapCfg) as *mut c_void,
                    n_len: std::mem::size_of::<AegonAuxTapCfg>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut dummy_out as *mut u32).cast(),
                    n_len: 4,
                },
            },
        ];
        self.model.rpc.invoke(self.model.dsp_handle, 16, 2, 1, &mut args)
    }

    fn free_aux_tap_buf(&mut self) {
        if self.aux_tap_dsp_va != 0 {
            self.model.rpc.unmap_static(self.aux_tap_dsp_va, self.aux_tap_size);
            self.aux_tap_dsp_va = 0;
        }
        if !self.aux_tap_ptr.is_null() {
            self.model.rpc.free_rpcmem(self.aux_tap_ptr);
            self.aux_tap_ptr = std::ptr::null_mut();
        }
        self.aux_tap_size = 0;
    }

    #[inline]
    fn ensure_aux_tap_active(&self) -> Result<(), String> {
        let desired = if self.aux_hidden_layers.is_empty() {
            None
        } else {
            Some(&self.aux_tap_cfg)
        };
        self.model
            .aux_tap_tracker
            .ensure_active(self.session_id, desired, |cfg| self.send_aux_tap_cfg(cfg))
    }

    /// Configure target layer indices whose post-FFN-residual hidden states are tapped into a
    /// statically mapped DSP rpcmem buffer (`[B, num_taps, hs]` F32). Passing `&[]` disables
    /// capture on the DSP (only if this session owns it) and frees the buffer with zero runtime overhead.
    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let n_layers = self.model.cfg.num_hidden_layers;
        if layers.len() > AEGON_AUX_TAP_MAX_LAYERS {
            return Err(format!(
                "set_aux_hidden_layers: {} layers exceeds Hexagon max {AEGON_AUX_TAP_MAX_LAYERS}",
                layers.len()
            ));
        }
        let mut seen = Vec::with_capacity(layers.len());
        for &l in layers {
            if l >= n_layers {
                return Err(format!(
                    "set_aux_hidden_layers: layer {l} >= num_hidden_layers {n_layers}"
                ));
            }
            if seen.contains(&l) {
                return Err(format!("set_aux_hidden_layers: duplicate layer {l}"));
            }
            seen.push(l);
        }

        // Disable first on DSP ONLY if this session currently owns g_aux_tap, before freeing rpcmem.
        self.model
            .aux_tap_tracker
            .release_if_owner(self.session_id, |cfg| self.send_aux_tap_cfg(cfg))?;
        self.free_aux_tap_buf();
        self.aux_hidden_layers.clear();
        self.aux_tap_cfg = AegonAuxTapCfg::default();
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);

        if seen.is_empty() {
            return Ok(());
        }

        let hs = self.model.cfg.hidden_size;
        let aux_dim = seen.len() * hs;
        let max_b = Q4_PREFILL_MAX_B.max(self.model.max_verify_batch);
        let tap_bytes = align_up((max_b * aux_dim * 4) as u64, 4096) as usize;
        let ptr = self.model.rpc.alloc_rpcmem(tap_bytes)?;
        unsafe { std::ptr::write_bytes(ptr, 0, tap_bytes) };
        let fd = match self.model.rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                self.model.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: tap_bytes } }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
        let rva = match self.model.rpc.map_static(fd, ptr as u64, tap_bytes) {
            Ok(rva) if rva != 0 && rva.saturating_add(tap_bytes as u64) <= u32::MAX as u64 => rva,
            Ok(rva) => {
                if rva != 0 {
                    self.model.rpc.unmap_static(rva, tap_bytes);
                }
                self.model.rpc.free_rpcmem(ptr);
                return Err("failed to map Hexagon aux-hidden tap buffer into 32-bit DSP VA".into());
            }
            Err(e) => {
                self.model.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };

        let mut dsp_cfg = AegonAuxTapCfg {
            tap_buf_dsp_va: rva as u32,
            row_stride_f32: aux_dim as u32,
            hs: hs as u32,
            num_taps: seen.len() as u32,
            tap_layers: [0u32; AEGON_AUX_TAP_MAX_LAYERS],
        };
        for (i, &l) in seen.iter().enumerate() {
            dsp_cfg.tap_layers[i] = l as u32;
        }
        if let Err(e) = self
            .model
            .aux_tap_tracker
            .install(self.session_id, &dsp_cfg, |cfg| self.send_aux_tap_cfg(cfg))
        {
            self.model.rpc.unmap_static(rva, tap_bytes);
            self.model.rpc.free_rpcmem(ptr);
            return Err(e);
        }

        self.aux_hidden_layers = seen;
        self.aux_tap_cfg = dsp_cfg;
        self.aux_tap_ptr = ptr;
        self.aux_tap_size = tap_bytes;
        self.aux_tap_dsp_va = rva;
        Ok(())
    }

    fn sync_aux_tap_to_host(&self, rows: usize) -> Result<(), String> {
        if rows == 0 || self.aux_tap_ptr.is_null() || self.aux_hidden_layers.is_empty() {
            return Ok(());
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        let bytes = (rows * aux_dim * 4).min(self.aux_tap_size);
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.aux_tap_ptr.cast(), n_len: bytes },
        }];
        self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)
    }

    /// Concatenated post-layer residual stream `[num_tap_layers * hidden_size]` for `row` of the
    /// last `forward_token` (`row == 0`) or `forward_verify_batch` (`row < B`).
    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        if self.aux_hidden_layers.is_empty()
            || self.aux_tap_ptr.is_null()
            || row >= self.aux_tap_rows
        {
            return &[];
        }
        if !self.aux_tap_host_synced.get() {
            if self.sync_aux_tap_to_host(self.aux_tap_rows).is_ok() {
                self.aux_tap_host_synced.set(true);
            }
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        let all = unsafe {
            std::slice::from_raw_parts(self.aux_tap_ptr as *const f32, self.aux_tap_rows * aux_dim)
        };
        &all[row * aux_dim..(row + 1) * aux_dim]
    }

    /// Zero-readback DSP device view of the verify/decode aux-hidden rows (`1..=8`) for an
    /// on-DSP DSpark drafter (`DSparkHexagonDrafter`).
    pub fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        if self.aux_hidden_layers.is_empty() || self.aux_tap_dsp_va == 0 || self.aux_tap_rows == 0
        {
            return None;
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        Some(AuxHiddenDeviceView {
            handle: self.aux_tap_dsp_va,
            byte_offset: 0,
            row_stride_bytes: aux_dim * 4,
            rows: self.aux_tap_rows,
            dtype: AuxHiddenDtype::F32,
        })
    }

    /// Reserve `drafter_va_bytes` inside the 32-bit CDSP VA window (`HEXAGON_MAX_MAPPED_RPCMEM_BYTES`)
    /// while preserving the 16 MiB runtime VA headroom (for `aux_tap` + transient RPC buffers).
    /// On MoE sessions, releases expert-cache slabs from the tail (re-allocating a smaller
    /// remainder slab when over-freed) and recomputes `max_prefill_batch`. On dense sessions,
    /// validates that `static_mapped_bytes + drafter_va_bytes + 16 MiB` fits.
    pub fn reserve_va_for_drafter(&mut self, drafter_va_bytes: usize) -> Result<(), String> {
        const RUNTIME_VA_HEADROOM: u64 = 16 * 1024 * 1024;
        if let (Some(moe_sess), Some(moe_data)) = (self.moe.as_mut(), self.model.moe.as_ref()) {
            moe_sess
                .reserve_va_for_drafter(&self.model, moe_data, drafter_va_bytes)
                .map(|_| ())
        } else {
            let needed = self
                .model
                .static_mapped_bytes
                .saturating_add(drafter_va_bytes as u64)
                .saturating_add(RUNTIME_VA_HEADROOM);
            if needed > HEXAGON_DENSE_MAPPED_RPCMEM_BYTES {
                return Err(format!(
                    "insufficient Hexagon CDSP VA for drafter: target static {:.1} MiB + drafter {:.1} MiB + 16 MiB headroom = {:.1} MiB > {:.1} MiB limit",
                    self.model.static_mapped_bytes as f64 / 1048576.0,
                    drafter_va_bytes as f64 / 1048576.0,
                    needed as f64 / 1048576.0,
                    HEXAGON_DENSE_MAPPED_RPCMEM_BYTES as f64 / 1048576.0,
                ));
            }
            Ok(())
        }
    }

    /// Restore any expert-cache VA previously released for a drafter (e.g. if drafter load
    /// failed or after detaching the draft model).
    pub fn restore_drafter_va(&mut self) {
        if let (Some(moe_sess), Some(moe_data)) = (self.moe.as_mut(), self.model.moe.as_ref()) {
            moe_sess.restore_drafter_va(&self.model, moe_data);
        }
    }

    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        batch_len >= 1
            && batch_len <= self.model.max_verify_batch
            && self.pos + batch_len <= self.max_ctx
            && self.state_dsp_va != 0
            && self.model.restore_entries.len() <= MAX_RESTORE_ENTRIES
            && self
                .moe
                .as_ref()
                .map(|m| batch_len <= m.max_prefill_batch)
                .unwrap_or(true)
    }

    #[inline]
    fn can_dsp_lm_top2(&self) -> bool {
        self.hex_argmax && !self.model.lm_head_is_q3 && self.model.lm_head_dsp_va != 0
    }

    #[inline]
    fn can_dsp_onecall(&self) -> bool {
        self.moe.is_none()
            && self.hex_onecall
            && self.can_dsp_lm_top2()
            && self.state_dsp_va != 0
            && self.model.meta_dsp_va != 0
    }

    /// Single-FastRPC whole-model greedy step (`B=1..=8`) via Method 29 (`op_run_dense_step`).
    /// Writes post-final-RMSNorm hidden states into `self.verify_norm[0..b * hs]` (for MTP
    /// `verify_hidden`) and greedy token IDs into `out_tokens`.
    fn run_onecall_step(&mut self, tokens: &[u32], out_tokens: &mut [u32], is_verify: bool) -> Result<(), String> {
        let b = tokens.len();
        let max_b = self.model.max_verify_batch;
        if b < 1 || b > max_b {
            return Err(format!("Qwen35 run_onecall_step expects 1..={max_b} tokens"));
        }
        debug_assert!(out_tokens.len() >= b);
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let rope0 = self.next_rope_pos()?;
        let hs = self.model.cfg.hidden_size;
        let aux_per_tok = if self.model.sliding_inv_freq.is_some() { 256 } else { 128 };
        if b >= 2 {
            self.ensure_verify_bufs(false)?;
        } else {
            grow_zeroed(&mut self.verify_h_in, max_b * hs);
            grow_zeroed(&mut self.verify_aux, max_b * aux_per_tok);
        }
        self.ensure_aux_tap_active()?;

        let prof = self.profile;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let vocab = cfg.vocab_size;

        let t_emb0 = prof.then(std::time::Instant::now);
        let mut ropes = [[0u32; 3]; MAX_VERIFY_BATCH];
        for t in 0..b {
            model.weights.lookup_row_f32(
                "token_embd.weight",
                tokens[t] as usize,
                &mut self.verify_h_in[t * hs..(t + 1) * hs],
            )?;
            let r_cur = rope0 + t as u32;
            ropes[t] = [r_cur; 3];
        }
        let aux_len = fill_qwen35_aux_batch(&model, &ropes[..b], &mut self.verify_aux);
        let emb_ms = crate::elapsed_ms(t_emb0);

        let desc = crate::DenseStepDesc {
            arch: crate::DENSE_ARCH_QWEN35,
            batch: b as u32,
            pos0: pos0 as u32,
            num_slabs: model.slabs.len() as u32,
            hidden_size: hs as u32,
            vocab_size: vocab as u32,
            num_layers: cfg.num_hidden_layers as u32,
            ple_dim: 0,
            rms_norm_eps: cfg.rms_norm_eps,
            mp_scale: 0.0,
            inv_sqrt2: 0.0,
            slab_descs_dsp_va: model.meta_dsp_va as u32,
            kv_state_dsp_va: self.state_dsp_va as u32,
            snap_dsp_va: if b >= 2 { self.snap_dsp_va as u32 } else { 0 },
            snap_step_stride: if b >= 2 { model.snap_step_stride as u32 } else { 0 },
            final_norm_dsp_va: (model.meta_dsp_va + model.meta_final_norm_off as u64) as u32,
            ple_norm_dsp_va: 0,
            ple_mp_dsp_va: 0,
            ple_mp_is_q3: 0,
            ple_mp_hi_off: 0,
            ple_mp_sc_off: 0,
            lm_head_dsp_va: model.lm_head_dsp_va as u32,
            lm_head_sc_off: model.lm_head_sc_off,
            flags: if model.lm_head_striped { crate::DENSE_STEP_FLAG_LM_HEAD_STRIPED } else { 0 },
        };
        let mut stats = [0u64; 16];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const crate::DenseStepDesc as *mut crate::DenseStepDesc).cast(),
                    n_len: std::mem::size_of::<crate::DenseStepDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_aux.as_ptr() as *mut c_void,
                    n_len: aux_len * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_h_in.as_ptr() as *mut c_void,
                    n_len: b * hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_norm.as_mut_ptr().cast(),
                    n_len: b * hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_top2.as_mut_ptr().cast(),
                    n_len: b * std::mem::size_of::<crate::DspTop2>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&stats),
                },
            },
        ];
        let t_call0 = prof.then(std::time::Instant::now);
        model.rpc.invoke(model.dsp_handle, 29, 3, 3, &mut args)?;
        let call_wall_ms = crate::elapsed_ms(t_call0);

        for t in 0..b {
            out_tokens[t] = self.verify_top2[t].best_id;
        }
        self.pos += b;
        self.verify_pending_batch = if is_verify { b } else { 0 };
        if !self.aux_hidden_layers.is_empty() {
            self.aux_tap_rows = b;
            self.aux_tap_host_synced.set(false);
        }
        self.logits_valid = false;

        if prof {
            for t in 0..b {
                self.logits_hash =
                    crate::hash_top2_entry(self.logits_hash, out_tokens[t], self.verify_top2[t]);
            }
            self.prof_steps += 1;
            let total_dsp_ms = crate::ticks_to_ms(stats[1]);
            let lm_dsp_ms = crate::ticks_to_ms(stats[3]);
            let slabs_dsp_ms = crate::ticks_to_ms(stats[11]);
            let dsp_mhz = if stats[1] > 0 {
                (stats[0] as f64 / (stats[1] as f64 / 19_200_000.0)) / 1e6
            } else {
                0.0
            };
            eprintln!(
                "[qwen35 B={b} pos={pos0}] emb={emb_ms:.1} dsp={slabs_dsp_ms:.1}({dsp_mhz:.0}MHz) [dn={:.1} attn={:.1} mlp={:.1}] rpc={:.1} lm={lm_dsp_ms:.1}(dsp={lm_dsp_ms:.1}) argmax=0.00",
                crate::ticks_to_ms(stats[4]),
                crate::ticks_to_ms(stats[5]),
                crate::ticks_to_ms(stats[6]),
                call_wall_ms - total_dsp_ms,
            );
        }
        Ok(())
    }

    fn ensure_verify_bufs(&mut self, need_logits_batch: bool) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        let vocab = self.model.cfg.vocab_size;
        let max_b = self.model.max_verify_batch;
        let aux_per_tok = if self.model.sliding_inv_freq.is_some() { 256 } else { 128 };
        // `run_onecall_step` sizes only the buffers it uses, so check each one.
        grow_zeroed(&mut self.verify_h_in, max_b * hs);
        grow_zeroed(&mut self.verify_h_out, max_b * hs);
        grow_zeroed(&mut self.verify_norm, max_b * hs);
        grow_zeroed(&mut self.verify_aux, max_b * aux_per_tok);
        if need_logits_batch && self.logits_batch.len() < max_b * vocab {
            self.logits_batch.resize(max_b * vocab, 0.0f32);
        }
        if self.snap_ptr.is_null() && self.model.snap_step_stride > 0 {
            let snap_size = align_up(
                ((max_b - 1) * self.model.snap_step_stride) as u64,
                4096,
            ) as usize;
            let ptr = self.model.rpc.alloc_rpcmem(snap_size)?;
            let fd = match self.model.rpc.to_fd(ptr) {
                Ok(fd) => fd,
                Err(e) => {
                    self.model.rpc.free_rpcmem(ptr);
                    return Err(e);
                }
            };
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: snap_size } }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
            match self.model.rpc.map_static(fd, ptr as u64, snap_size) {
                Ok(rva) if rva != 0 && rva.saturating_add(snap_size as u64) <= u32::MAX as u64 => {
                    self.snap_ptr = ptr;
                    self.snap_size = snap_size;
                    self.snap_dsp_va = rva;
                }
                Ok(rva) => {
                    if rva != 0 {
                        self.model.rpc.unmap_static(rva, snap_size);
                    }
                    self.model.rpc.free_rpcmem(ptr);
                    return Err("failed to map Qwen3.5 DeltaNet snapshot buffer into 32-bit DSP VA".into());
                }
                Err(e) => {
                    self.model.rpc.free_rpcmem(ptr);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn next_rope_pos(&self) -> Result<u32, String> {
        let p = self.pos as i64 + self.rope_delta;
        if p < 0 {
            return Err(format!("invalid negative rotary position {p}"));
        }
        Ok(p as u32)
    }

    /// Shared internal verify batch execution. When `want_full_logits` is false and DSP top-2 is enabled,
    /// populates `self.verify_top2[0..b]` without allocating or reading back `B * vocab` scores.
    fn forward_verify_batch_raw(&mut self, tokens: &[u32], want_full_logits: bool) -> Result<Option<Qwen35VerifyProf>, String> {
        let b = tokens.len();
        let max_b = self.model.max_verify_batch;
        if b < 1 || b > max_b {
            return Err(format!("Qwen35 forward_verify_batch expects 1..={max_b} tokens"));
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let rope0 = self.next_rope_pos()?;
        let use_top2 = !want_full_logits && self.can_dsp_lm_top2();
        if let Some(ref mut moe) = self.moe {
            moe.pause_step_link()?;
        }
        self.ensure_verify_bufs(!use_top2)?;
        self.ensure_aux_tap_active()?;

        let prof = self.profile;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;

        let t_emb0 = prof.then(std::time::Instant::now);
        let mut ropes = [[0u32; 3]; MAX_VERIFY_BATCH];
        for t in 0..b {
            model.weights.lookup_row_f32(
                "token_embd.weight",
                tokens[t] as usize,
                &mut self.verify_h_in[t * hs..(t + 1) * hs],
            )?;
            let r_cur = rope0 + t as u32;
            ropes[t] = [r_cur; 3];
        }
        let aux_len = fill_qwen35_aux_batch(&model, &ropes[..b], &mut self.verify_aux);
        let emb_ms = crate::elapsed_ms(t_emb0);

        let t_dsp0 = prof.then(std::time::Instant::now);
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 3];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 8];
        for slab in &model.slabs {
            let mut sd = slab.desc_template;
            sd.pos = pos0 as u32;
            sd.state_dsp_va = self.state_dsp_va as u32;
            if b >= 2 && self.snap_dsp_va != 0 {
                sd.snap_dsp_va = self.snap_dsp_va as u32;
                sd.snap_step_stride = model.snap_step_stride as u32;
            }

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (st_arg_ptr, st_arg_len) = if sd.state_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.state_ptr.cast(), self.state_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&sd as *const Qwen35SlabDesc as *mut Qwen35SlabDesc).cast(),
                        n_len: std::mem::size_of::<Qwen35SlabDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_aux.as_ptr() as *mut c_void,
                        n_len: aux_len * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_h_in.as_ptr() as *mut c_void,
                        n_len: b * hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_h_out.as_mut_ptr().cast(),
                        n_len: b * hs * 4,
                    },
                },
                RemoteArg { buf: RemoteBuf { pv: st_arg_ptr, n_len: st_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 12, 4, 3, &mut args)?;
            if prof {
                dsp_cycles += stats[0];
                dsp_ticks += stats[1];
                sub_ticks[0] += stats[4];
                sub_ticks[1] += stats[5];
                sub_ticks[2] += stats[6];
            }
            self.verify_h_in[..b * hs].copy_from_slice(&self.verify_h_out[..b * hs]);
        }
        if let (Some(moe_data), Some(moe_sess)) = (model.moe.as_ref(), self.moe.as_mut()) {
            let (sva, sstride) = if b >= 2 && self.snap_dsp_va != 0 {
                (self.snap_dsp_va, model.snap_step_stride)
            } else {
                (0u64, 0usize)
            };
            moe_sess.run_batch(
                &model,
                moe_data,
                pos0,
                b,
                self.state_dsp_va,
                sva,
                sstride,
                &self.verify_aux[..b * 128],
                &mut self.verify_h_in[..b * hs],
                true,
            )?;
        }
        let dsp_wall_ms = crate::elapsed_ms(t_dsp0);

        let t_lm0 = prof.then(std::time::Instant::now);
        let mut lm_dsp_ticks = 0u64;
        for t in 0..b {
            rmsnorm(
                &self.verify_h_in[t * hs..(t + 1) * hs],
                &model.final_norm,
                cfg.rms_norm_eps,
                &mut self.verify_norm[t * hs..(t + 1) * hs],
            );
        }

        if use_top2 {
            lm_dsp_ticks = model.invoke_dsp_mat_top2(
                model.lm_head_dsp_va,
                model.lm_head_striped,
                model.lm_head_sc_off,
                vocab,
                hs,
                b,
                &self.verify_norm,
                &mut self.verify_top2[..b],
            )?;
        } else if model.lm_head_dsp_va != 0 {
            lm_dsp_ticks = model.invoke_dsp_mat(
                model.lm_head_dsp_va,
                model.lm_head_is_q3,
                model.lm_head_striped,
                model.lm_head_hi_off,
                model.lm_head_sc_off,
                vocab,
                hs,
                b,
                &self.verify_norm,
                &mut self.logits_batch,
            )?;
        } else {
            let lm_view = model.weights.matrix(&model.lm_head_name)?;
            for t in 0..b {
                let nt = &self.verify_norm[t * hs..(t + 1) * hs];
                quantize_act_q8_g32(nt, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                gemv_view_pool(
                    &self.cpu_pool,
                    lm_view,
                    nt,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits_batch[t * vocab..(t + 1) * vocab],
                );
            }
        }
        let lm_ms = crate::elapsed_ms(t_lm0);

        self.pos += b;
        self.verify_pending_batch = b;
        if !self.aux_hidden_layers.is_empty() {
            self.aux_tap_rows = b;
            self.aux_tap_host_synced.set(false);
        }
        self.logits_valid = false;
        Ok(prof.then(|| Qwen35VerifyProf {
            pos0,
            b,
            emb_ms,
            dsp_wall_ms,
            dsp_ticks,
            dsp_cycles,
            sub_ticks,
            lm_ms,
            lm_dsp_ms: crate::ticks_to_ms(lm_dsp_ticks),
        }))
    }

    /// Batched speculative verification for Qwen3.5 (`1..=4` tokens) on Hexagon v75 4-HVX + 8 MB VTCM!
    /// Captures per-step DeltaNet snapshots (`t = 0..B-2`) inside Method 12 while L2-hot so `commit_verify`
    /// restores state in `< 0.8 ms` on 4 HVX threads (Method 18) with ZERO layer replay!
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let vp = self.forward_verify_batch_raw(tokens, true)?;
        let b = tokens.len();
        let vocab = self.model.cfg.vocab_size;

        let t_post0 = vp.as_ref().map(|_| std::time::Instant::now());
        if out_logits.len() < b {
            out_logits.resize_with(b, || vec![0.0f32; vocab]);
        }
        for t in 0..b {
            if out_logits[t].len() != vocab {
                out_logits[t].resize(vocab, 0.0f32);
            }
            out_logits[t].copy_from_slice(&self.logits_batch[t * vocab..(t + 1) * vocab]);
        }
        if let Some(vp) = vp {
            let post_ms = crate::elapsed_ms(t_post0);
            for t in 0..b {
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &out_logits[t]);
            }
            self.prof_steps += 1;
            vp.emit(post_ms, 0.0);
        }
        Ok(())
    }

    /// Additive greedy-verify batch API: executes the exact same DSP verify pass as
    /// `forward_verify_batch`, returning DSP top-2 argmax IDs without copying 4 MB of scores
    /// when `AEGON_HEX_ARGMAX != 0`.
    pub fn forward_verify_batch_greedy(
        &mut self,
        tokens: &[u32],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let b = tokens.len();
        let max_b = self.model.max_verify_batch;
        if b < 1 || b > max_b {
            return Err(format!("Qwen35 forward_verify_batch expects 1..={max_b} tokens"));
        }
        if self.can_dsp_onecall() {
            out_tokens.resize(b, 0);
            return self.run_onecall_step(tokens, out_tokens, true);
        }
        let use_top2 = self.can_dsp_lm_top2();
        let vp = self.forward_verify_batch_raw(tokens, !use_top2)?;
        let vocab = self.model.cfg.vocab_size;
        let t_am0 = vp.as_ref().map(|_| std::time::Instant::now());
        out_tokens.clear();
        out_tokens.reserve(b);
        if use_top2 {
            for t in 0..b {
                out_tokens.push(self.verify_top2[t].best_id);
            }
            if let Some(vp) = vp {
                let am_ms = crate::elapsed_ms(t_am0);
                for t in 0..b {
                    self.logits_hash =
                        crate::hash_top2_entry(self.logits_hash, out_tokens[t], self.verify_top2[t]);
                }
                self.prof_steps += 1;
                vp.emit(0.0, am_ms);
            }
        } else {
            for t in 0..b {
                let row = &self.logits_batch[t * vocab..(t + 1) * vocab];
                out_tokens.push(crate::gemma4_dsp::argmax_raw(row));
            }
            if let Some(vp) = vp {
                let am_ms = crate::elapsed_ms(t_am0);
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &self.logits_batch[..b * vocab]);
                self.prof_steps += 1;
                vp.emit(0.0, am_ms);
            }
        }
        Ok(())
    }

    pub fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.forward_verify_batch_greedy(tokens, out_tokens)
    }

    /// Commit `keep_tokens` (`1..=batch_len`) from the just-completed `forward_verify_batch`.
    /// - When `keep_tokens == batch_len`: 0 ms NO-OP!
    /// - When `keep_tokens < batch_len`: invokes DSP Method 18 (4-HVX parallel restore of snapshot
    ///   `keep_tokens - 1` into `state_dsp_va` in `< 0.8 ms`, zero host cache flush!).
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        if keep_tokens < 1 || keep_tokens > batch_len {
            return Err(format!(
                "commit_verify invalid keep_tokens={keep_tokens} for batch_len={batch_len}"
            ));
        }
        if self.verify_pending_batch != batch_len {
            return Err(format!(
                "commit_verify called without matching pending verify batch (pending={}, got={batch_len})",
                self.verify_pending_batch
            ));
        }
        self.verify_pending_batch = 0;
        let pos0 = self.pos - batch_len;
        // Text verification advances KV slots and rotary positions 1:1, so `rope_delta` stays valid after rollback.
        self.pos = pos0 + keep_tokens;
        if keep_tokens == batch_len {
            return Ok(());
        }
        let need_rec_restore = !self.model.restore_entries.is_empty();
        let need_sliding_restore = self
            .model
            .sliding_restore_layers
            .iter()
            .any(|sl| pos0 + batch_len > sl.cap);
        if !need_rec_restore && !need_sliding_restore {
            return Ok(());
        }
        if self.state_dsp_va == 0 || self.snap_dsp_va == 0 {
            return Err("Qwen3.5 verify rollback requires statically mapped DSP VA".into());
        }

        let invoke_restore = |slot_idx: usize, entries: &[Qwen35RestoreEntry]| -> Result<(), String> {
            let slot_off = slot_idx * self.model.snap_step_stride;
            for chunk in entries.chunks(MAX_RESTORE_ENTRIES) {
                let mut desc = Qwen35RestoreDesc {
                    state_dsp_va: self.state_dsp_va as u32,
                    snap_slot_dsp_va: (self.snap_dsp_va as u32) + slot_off as u32,
                    num_entries: chunk.len() as u32,
                    _pad: 0,
                    entries: [Qwen35RestoreEntry::default(); MAX_RESTORE_ENTRIES],
                };
                desc.entries[..chunk.len()].copy_from_slice(chunk);
                let mut stats = [0u64; 2];
                let mut args = [
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&desc as *const Qwen35RestoreDesc as *mut Qwen35RestoreDesc).cast(),
                            n_len: std::mem::size_of::<Qwen35RestoreDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&stats),
                        },
                    },
                ];
                self.model.rpc.invoke(self.model.dsp_handle, 18, 1, 1, &mut args)?;
            }
            Ok(())
        };

        if need_rec_restore {
            invoke_restore(keep_tokens - 1, &self.model.restore_entries)?;
        }

        if need_sliding_restore {
            let n_kv = self.model.cfg.num_key_value_heads;
            let hd = self.model.cfg.head_dim;
            let per_head = if self.model.kv_format == KvFormat::Q8G32 { 4 } else { 2 };
            let mut sw_entries =
                Vec::with_capacity(self.model.sliding_restore_layers.len() * n_kv * per_head);
            for t in keep_tokens..batch_len {
                let abs_pos = pos0 + t;
                build_sliding_restore_entries(
                    &self.model.sliding_restore_layers,
                    self.model.kv_format,
                    n_kv,
                    hd,
                    abs_pos,
                    &mut sw_entries,
                );
                if !sw_entries.is_empty() {
                    invoke_restore(t - 1, &sw_entries)?;
                }
            }
        }
        Ok(())
    }

    /// Batched 4-HVX INT8 `vrmpybusv` prefill supporting mixed token and image spans (interleaved M-RoPE).
    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.prefill_spans_with_aux(spans, None)
    }

    /// Prefill tokens while streaming tapped aux-hidden chunks (`<= 32` tokens per chunk) to `aux_sink`.
    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], aux_sink)
    }

    /// Prefill spans while streaming tapped aux-hidden chunks (`<= 32` tokens per chunk) to `aux_sink`.
    /// When `sink.prefers_device_buffer()` is true and aux layers are configured, delivers a zero-readback
    /// `AuxHiddenChunk::DeviceBuffer` pointing directly at `self.aux_tap_dsp_va`; otherwise syncs the
    /// chunk to host and delivers `AuxHiddenChunk::HostF32`. Calls `sink.rollback(start_pos)` on error.
    pub fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        mut aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let hs = self.model.cfg.hidden_size;
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(hs)?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            self.prefill_hidden_first_pos = self.pos;
            self.prefill_hidden_buf.clear();
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let initial_pos = self.pos;
        let stream_aux = aux_sink.is_some()
            && !self.aux_hidden_layers.is_empty()
            && self.aux_tap_dsp_va != 0;
        let aux_dim = self.aux_hidden_layers.len() * hs;

        let rope0 = self.next_rope_pos()?;
        let (rows, next_rope) = flatten_spans(spans, rope0, true);
        let keep_count = self.prefill_hidden_window.min(rows.len());
        let keep_start = rows.len() - keep_count;
        if keep_count > 0 {
            self.prefill_hidden_first_pos = self.pos + keep_start;
            self.prefill_hidden_buf.resize(keep_count * hs, 0.0f32);
        } else {
            self.prefill_hidden_first_pos = 0;
            self.prefill_hidden_buf.clear();
        }
        if rows.len() <= 1 {
            if let Err(e) = self.forward_row(rows[0].row, rows[0].rope, true) {
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(initial_pos);
                }
                return Err(e);
            }
            if stream_aux {
                if let Some(sink) = aux_sink.as_mut() {
                    let res = if sink.prefers_device_buffer() {
                        sink.on_aux_chunk(
                            initial_pos,
                            1,
                            AuxHiddenChunk::DeviceBuffer {
                                handle: self.aux_tap_dsp_va,
                                byte_offset: 0,
                                dtype: AuxHiddenDtype::F32,
                            },
                        )
                    } else {
                        self.sync_aux_tap_to_host(1).and_then(|()| {
                            self.aux_tap_host_synced.set(true);
                            let sl = unsafe {
                                std::slice::from_raw_parts(self.aux_tap_ptr as *const f32, aux_dim)
                            };
                            sink.on_aux_chunk(initial_pos, 1, AuxHiddenChunk::HostF32(sl))
                        })
                    };
                    if let Err(e) = res {
                        sink.rollback(initial_pos);
                        return Err(e);
                    }
                }
            }
            if keep_count > 0 {
                self.prefill_hidden_buf.copy_from_slice(&self.verify_norm[..hs]);
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            return Ok(());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let mut prefill_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32usize)
            .clamp(1, 32);
        if let Some(ref moe_sess) = self.moe {
            prefill_b = prefill_b.min(moe_sess.max_prefill_batch).max(1);
        }

        let aux_per_tok = if model.sliding_inv_freq.is_some() { 256 } else { 128 };
        let mut h_in_b = vec![0.0f32; prefill_b * hs];
        let mut h_out_b = vec![0.0f32; prefill_b * hs];
        let mut aux_b = vec![0.0f32; prefill_b * aux_per_tok];
        let mut chunk_ropes = vec![[0u32; 3]; prefill_b];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 8];

        let mut offset = 0usize;
        let pinned_now = self.pinned_bytes();
        if let Some(ref mut moe) = self.moe {
            let _ = moe.expert_cache.check_t2_pressure_now(pinned_now);
            if let Err(e) = moe.pause_step_link() {
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(initial_pos);
                }
                return Err(e);
            }
        }
        while offset < rows.len() {
            if let Err(e) = self.ensure_aux_tap_active() {
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(initial_pos);
                }
                return Err(e);
            }
            let b = (rows.len() - offset).min(prefill_b);
            let pos0 = self.pos;
            if pos0 + b > self.max_ctx {
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(initial_pos);
                }
                return Err("context length exceeded".into());
            }
            let is_final = offset + b == rows.len();

            for t in 0..b {
                let dst = &mut h_in_b[t * hs..(t + 1) * hs];
                match rows[offset + t].row {
                    PrefillRow::Token(tok) => {
                        if let Err(e) = model.weights.lookup_row_f32("token_embd.weight", tok as usize, dst) {
                            if let Some(sink) = aux_sink.as_mut() {
                                sink.rollback(initial_pos);
                            }
                            return Err(e);
                        }
                    }
                    PrefillRow::Embed(embed) => {
                        dst.copy_from_slice(embed);
                    }
                }
                chunk_ropes[t] = rows[offset + t].rope;
            }
            let aux_len = fill_qwen35_aux_batch(&model, &chunk_ropes[..b], &mut aux_b);

            for slab in &model.slabs {
                let mut sd = slab.desc_template;
                sd.pos = pos0 as u32;
                sd.state_dsp_va = self.state_dsp_va as u32;

                let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                    ((&mut dummy_in as *mut u32).cast(), 4usize)
                } else {
                    (slab.ptr.cast(), slab.size)
                };
                let (st_arg_ptr, st_arg_len) = if sd.state_dsp_va != 0 {
                    ((&mut dummy_out as *mut u32).cast(), 4usize)
                } else {
                    (self.state_ptr.cast(), self.state_size)
                };

                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&sd as *const Qwen35SlabDesc as *mut Qwen35SlabDesc).cast(),
                            n_len: std::mem::size_of::<Qwen35SlabDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: aux_b.as_ptr() as *mut c_void,
                            n_len: aux_len * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_in_b.as_ptr() as *mut c_void,
                            n_len: b * hs * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_out_b.as_mut_ptr().cast(),
                            n_len: b * hs * 4,
                        },
                    },
                    RemoteArg { buf: RemoteBuf { pv: st_arg_ptr, n_len: st_arg_len } },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&stats),
                        },
                    },
                ];
                if let Err(e) = model.rpc.invoke(model.dsp_handle, 12, 4, 3, &mut args) {
                    if let Some(sink) = aux_sink.as_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
                h_in_b[..b * hs].copy_from_slice(&h_out_b[..b * hs]);
            }
            if let (Some(moe_data), Some(moe_sess)) = (model.moe.as_ref(), self.moe.as_mut()) {
                let need_h_out = is_final || (keep_count > 0 && offset + b > keep_start);
                if let Err(e) = moe_sess.run_batch(
                    &model,
                    moe_data,
                    pos0,
                    b,
                    self.state_dsp_va,
                    0,
                    0,
                    &aux_b[..b * 128],
                    &mut h_in_b[..b * hs],
                    need_h_out,
                ) {
                    if let Some(sink) = aux_sink.as_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
            }

            if stream_aux {
                self.aux_tap_rows = b;
                self.aux_tap_host_synced.set(false);
                if let Some(sink) = aux_sink.as_mut() {
                    let res = if sink.prefers_device_buffer() {
                        sink.on_aux_chunk(
                            pos0,
                            b,
                            AuxHiddenChunk::DeviceBuffer {
                                handle: self.aux_tap_dsp_va,
                                byte_offset: 0,
                                dtype: AuxHiddenDtype::F32,
                            },
                        )
                    } else {
                        self.sync_aux_tap_to_host(b).and_then(|()| {
                            self.aux_tap_host_synced.set(true);
                            let sl = unsafe {
                                std::slice::from_raw_parts(
                                    self.aux_tap_ptr as *const f32,
                                    b * aux_dim,
                                )
                            };
                            sink.on_aux_chunk(pos0, b, AuxHiddenChunk::HostF32(sl))
                        })
                    };
                    if let Err(e) = res {
                        sink.rollback(initial_pos);
                        return Err(e);
                    }
                }
            }

            if keep_count > 0 && offset + b > keep_start {
                let t0 = keep_start.saturating_sub(offset);
                for t in t0..b {
                    let dst_slot = (offset + t) - keep_start;
                    rmsnorm(
                        &h_in_b[t * hs..(t + 1) * hs],
                        &model.final_norm,
                        cfg.rms_norm_eps,
                        &mut self.prefill_hidden_buf[dst_slot * hs..(dst_slot + 1) * hs],
                    );
                }
            }

            self.pos += b;
            self.verify_pending_batch = 0;
            offset += b;

            if is_final {
                self.h.copy_from_slice(&h_in_b[(b - 1) * hs..b * hs]);
                if keep_count > 0 {
                    let last_off = (keep_count - 1) * hs;
                    self.norm_buf.copy_from_slice(&self.prefill_hidden_buf[last_off..last_off + hs]);
                } else {
                    rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
                }
                self.verify_norm[..hs].copy_from_slice(&self.norm_buf);
                if model.lm_head_dsp_va != 0 {
                    model.invoke_dsp_mat(
                        model.lm_head_dsp_va,
                        model.lm_head_is_q3,
                        model.lm_head_striped,
                        model.lm_head_hi_off,
                        model.lm_head_sc_off,
                        cfg.vocab_size,
                        hs,
                        1,
                        &self.norm_buf,
                        &mut self.logits,
                    )?;
                } else {
                    quantize_act_q8_g32(&self.norm_buf, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                    let lm_view = model.weights.matrix(&model.lm_head_name)?;
                    gemv_view_pool(
                        &self.cpu_pool,
                        lm_view,
                        &self.norm_buf,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.logits,
                    );
                }
                self.logits_valid = true;
            } else {
                self.logits_valid = false;
            }
        }
        self.rope_delta = next_rope as i64 - self.pos as i64;
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

    pub fn yield_dsp(&mut self) {
        if let Some(ref mut moe) = self.moe {
            let _ = moe.pause_step_link();
        }
        self.model.yield_dsp();
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let rp = self.next_rope_pos()?;
        self.forward_row(PrefillRow::Token(token_id), [rp; 3], compute_logits)
    }

    /// Greedy plain-decode fast path: computes top-2 on the DSP for `lm_head` (skipping the 1 MB
    /// logits transfer and CPU scan) when `AEGON_HEX_ARGMAX != 0`.
    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        self.model.ensure_dsp_active()?;
        if self.can_dsp_onecall() {
            let mut out = [0u32; 1];
            self.run_onecall_step(&[token_id], &mut out, false)?;
            return Ok(out[0]);
        }
        let rp = self.next_rope_pos()?;
        if !self.can_dsp_lm_top2() {
            self.forward_row(PrefillRow::Token(token_id), [rp; 3], true)?;
            return Ok(crate::gemma4_dsp::argmax_raw(&self.logits));
        }
        self.forward_row_impl(PrefillRow::Token(token_id), [rp; 3], true, true)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool) -> Result<(), String> {
        let _ = self.forward_row_impl(row, rope, compute_logits, false)?;
        Ok(())
    }

    fn forward_row_impl(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool, top2_only: bool) -> Result<u32, String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let pinned_now = self.pinned_bytes();
        if let Some(ref moe_sess) = self.moe {
            let _ = moe_sess.expert_cache.maybe_check_t2_pressure(pinned_now);
        }
        self.ensure_aux_tap_active()?;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;

        let prof = self.profile && compute_logits;
        let t_emb0 = prof.then(std::time::Instant::now);
        match row {
            PrefillRow::Token(token_id) => {
                model
                    .weights
                    .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.h)?;
            }
            PrefillRow::Embed(embed) => {
                self.h.copy_from_slice(embed);
            }
        }

        let aux_len = fill_qwen35_aux_batch(&model, &[rope], &mut self.aux_buf);
        let emb_ms = crate::elapsed_ms(t_emb0);

        let t_dsp0 = prof.then(std::time::Instant::now);
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 3];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 8];

        for slab in &model.slabs {
            let mut sd = slab.desc_template;
            sd.pos = pos as u32;
            sd.state_dsp_va = self.state_dsp_va as u32;

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (st_arg_ptr, st_arg_len) = if sd.state_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.state_ptr.cast(), self.state_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&sd as *const Qwen35SlabDesc as *mut Qwen35SlabDesc).cast(),
                        n_len: std::mem::size_of::<Qwen35SlabDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: aux_len * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h.as_ptr() as *mut c_void,
                        n_len: hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_out.as_mut_ptr().cast(),
                        n_len: hs * 4,
                    },
                },
                RemoteArg { buf: RemoteBuf { pv: st_arg_ptr, n_len: st_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 7, 4, 3, &mut args)?;
            if prof {
                dsp_cycles += stats[0];
                dsp_ticks += stats[1];
                sub_ticks[0] += stats[4];
                sub_ticks[1] += stats[5];
                sub_ticks[2] += stats[6];
            }
            self.h.copy_from_slice(&self.h_out);
        }
        if let (Some(moe_data), Some(moe_sess)) = (model.moe.as_ref(), self.moe.as_mut()) {
            moe_sess.run_single(
                &model,
                moe_data,
                pos,
                self.state_dsp_va,
                &self.aux_buf,
                &mut self.h,
            )?;
        }
        let dsp_wall_ms = crate::elapsed_ms(t_dsp0);

        let t_lm0 = prof.then(std::time::Instant::now);
        let mut lm_dsp_ticks = 0u64;
        let mut argmax_id = 0u32;
        let mut top2_res = crate::DspTop2::default();
        let use_top2 = top2_only && self.can_dsp_lm_top2();
        rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
        self.verify_norm[..hs].copy_from_slice(&self.norm_buf);
        if compute_logits {
            if use_top2 {
                let mut t2 = [crate::DspTop2::default(); 1];
                lm_dsp_ticks = model.invoke_dsp_mat_top2(
                    model.lm_head_dsp_va,
                    model.lm_head_striped,
                    model.lm_head_sc_off,
                    cfg.vocab_size,
                    hs,
                    1,
                    &self.norm_buf,
                    &mut t2,
                )?;
                top2_res = t2[0];
                argmax_id = top2_res.best_id;
            } else if model.lm_head_dsp_va != 0 {
                lm_dsp_ticks = model.invoke_dsp_mat(
                    model.lm_head_dsp_va,
                    model.lm_head_is_q3,
                    model.lm_head_striped,
                    model.lm_head_hi_off,
                    model.lm_head_sc_off,
                    cfg.vocab_size,
                    hs,
                    1,
                    &self.norm_buf,
                    &mut self.logits,
                )?;
            } else {
                quantize_act_q8_g32(&self.norm_buf, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                let lm_view = model.weights.matrix(&model.lm_head_name)?;
                gemv_view_pool(
                    &self.cpu_pool,
                    lm_view,
                    &self.norm_buf,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits,
                );
            }
        }
        let lm_ms = crate::elapsed_ms(t_lm0);
        if prof {
            if use_top2 {
                self.logits_hash = crate::hash_top2_entry(self.logits_hash, argmax_id, top2_res);
            } else {
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &self.logits);
            }
            self.prof_steps += 1;
            let dsp_kern_ms = crate::ticks_to_ms(dsp_ticks);
            let dsp_mhz = if dsp_ticks > 0 {
                (dsp_cycles as f64 / (dsp_ticks as f64 / 19_200_000.0)) / 1e6
            } else {
                0.0
            };
            eprintln!(
                "[qwen35 B=1 pos={pos}] emb={emb_ms:.1} dsp={dsp_kern_ms:.1}({dsp_mhz:.0}MHz) [dn={:.1} attn={:.1} mlp={:.1}] rpc={:.1} lm={lm_ms:.1}(dsp={:.1}) argmax=0.00",
                crate::ticks_to_ms(sub_ticks[0]),
                crate::ticks_to_ms(sub_ticks[1]),
                crate::ticks_to_ms(sub_ticks[2]),
                dsp_wall_ms - dsp_kern_ms,
                crate::ticks_to_ms(lm_dsp_ticks),
            );
        }

        self.pos += 1;
        self.verify_pending_batch = 0;
        if !self.aux_hidden_layers.is_empty() {
            self.aux_tap_rows = 1;
            self.aux_tap_host_synced.set(false);
        }
        self.logits_valid = compute_logits && !use_top2;
        Ok(argmax_id)
    }
}

impl KvStateHandoff for Qwen35HexagonSession {
    fn handoff_arch(&self) -> &'static str {
        "qwen35"
    }

    /// Export Hexagon `state_ptr` into canonical [`HandoffState`]:
    /// - Invokes FastRPC Method 6 with `(n_in = 0, n_out = 1)` on `state_ptr` so FastRPC flushes
    ///   DSP L1/L2 caches and invalidates CPU D-cache before CPU reads DSP-written rpcmem
    ///   (exact reverse of the `(n_in = 1, n_out = 0)` host->DSP sync in `reset()` / `import_state`).
    /// - Unpacks HVX zero-shuffle `Vhf` KV caches back to canonical linear FP16 head-major and
    ///   copies DeltaNet `conv`/`s` f32 tensors directly.
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let mut phases = HandoffPhaseTimings::default();
        let t_sync = std::time::Instant::now();
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        phases.sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;

        let t_cp = std::time::Instant::now();
        let state_slice = unsafe { std::slice::from_raw_parts(self.state_ptr, self.state_size) };
        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        let res = export_qwen35_state_from_bytes(&self.model.state_layout, state_slice, self.pos, logits, out);
        if res.is_ok() {
            out.rope_delta = self.rope_delta;
        }
        phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;
        self.last_handoff_phases = phases;
        res
    }

    /// Import canonical [`HandoffState`] into Hexagon `state_ptr`:
    /// - Packs canonical linear FP16 head-major KV into Hexagon HVX zero-shuffle `Vhf` head-major
    ///   (remapping capacities when Vulkan `cap` != Hexagon `kv_capacity`) and copies DeltaNet
    ///   `conv`/`s` f32 tensors directly.
    /// - Flushes CPU->DSP cache via Method 6 `(n_in = 1, n_out = 0)` (same path as `reset()`).
    /// - Invalidates any pending speculative verify snapshot (`verify_pending_batch = 0`) so
    ///   Method 18 DeltaNet restore can never restore pre-import state.
    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let mut phases = HandoffPhaseTimings::default();
        if self.pos > 0 {
            let t_drain = std::time::Instant::now();
            let mut drain_args = [RemoteArg {
                buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
            }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut drain_args);
            phases.sync_ms += t_drain.elapsed().as_secs_f64() * 1e3;
        }
        let t_cp = std::time::Instant::now();
        let state_slice = unsafe { std::slice::from_raw_parts_mut(self.state_ptr, self.state_size) };
        import_qwen35_state_into_bytes(&self.model.state_layout, state_slice, self.max_ctx, st)?;
        phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;

        let t_sync = std::time::Instant::now();
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        if let Err(e) = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args) {
            self.reset();
            return Err(format!("Hexagon state cache sync failed during import_state: {e}"));
        }
        phases.sync_ms += t_sync.elapsed().as_secs_f64() * 1e3;

        self.pos = st.pos;
        self.rope_delta = st.rope_delta;
        self.verify_pending_batch = 0;
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        self.last_handoff_phases = phases;
        Ok(())
    }

    fn accepts_q8_state(&self) -> bool {
        self.model.kv_format == KvFormat::Q8G32
    }

    fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
        if self.model.kv_format != KvFormat::Q8G32 {
            return Ok(false);
        }
        let mut phases = HandoffPhaseTimings::default();
        let t_sync = std::time::Instant::now();
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        phases.sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;

        let t_cp = std::time::Instant::now();
        let state_slice = unsafe { std::slice::from_raw_parts(self.state_ptr, self.state_size) };
        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        export_qwen35_state_q8_from_bytes(
            &self.model.state_layout,
            state_slice,
            self.pos,
            logits,
            out,
        )?;
        out.rope_delta = self.rope_delta;
        phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;
        self.last_handoff_phases = phases;
        Ok(true)
    }

    fn supports_vhf_handoff(&self) -> bool {
        true
    }

    fn vhf_layer_specs(&self) -> Option<Vec<Option<VhfLayerSpec>>> {
        let layout = &self.model.state_layout;
        Some(
            layout
                .layers
                .iter()
                .map(|off| match *off {
                    Qwen35HexLayerOff::FullAttn { .. } => Some(VhfLayerSpec {
                        n_kv: layout.n_kv,
                        head_dim: layout.head_dim,
                        cap: self.max_ctx.min(layout.kv_capacity),
                        sliding: false,
                        format: layout.format,
                    }),
                    Qwen35HexLayerOff::SlidingAttn { cap, .. } => Some(VhfLayerSpec {
                        n_kv: layout.n_kv,
                        head_dim: layout.head_dim,
                        cap,
                        sliding: true,
                        format: layout.format,
                    }),
                    Qwen35HexLayerOff::DeltaNet { .. } | Qwen35HexLayerOff::ShortConv { .. } => None,
                })
                .collect(),
        )
    }

    fn export_vhf_with(
        &mut self,
        _dst_specs: Option<&[Option<VhfLayerSpec>]>,
        consumer: &mut dyn FnMut(&VhfTransferView<'_>) -> Result<Option<HandoffPhaseTimings>, String>,
    ) -> Result<Option<(HandoffPhaseTimings, u64)>, String> {
        let t_sync = std::time::Instant::now();
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        let sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;

        let state_slice = unsafe { std::slice::from_raw_parts(self.state_ptr, self.state_size) };
        let layers = build_qwen35_hexagon_vhf_layers(&self.model.state_layout, state_slice, self.pos)?;
        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        let view = VhfTransferView {
            arch: "qwen35",
            pos: self.pos,
            rope_delta: self.rope_delta,
            layers: &layers,
            logits,
        };
        let bytes = view.live_payload_bytes();
        let Some(mut imp_phases) = consumer(&view)? else {
            return Ok(None);
        };
        imp_phases.sync_ms += sync_ms;
        imp_phases.used_gpu = true;
        self.last_handoff_phases = imp_phases;
        Ok(Some((imp_phases, bytes)))
    }

    fn import_vhf(
        &mut self,
        view: &VhfTransferView<'_>,
    ) -> Result<Option<HandoffPhaseTimings>, String> {
        let mut phases = HandoffPhaseTimings { used_gpu: true, ..Default::default() };
        if self.pos > 0 {
            let t_drain = std::time::Instant::now();
            let mut drain_args = [RemoteArg {
                buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
            }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut drain_args);
            phases.sync_ms += t_drain.elapsed().as_secs_f64() * 1e3;
        }
        let t_cp = std::time::Instant::now();
        let state_slice = unsafe { std::slice::from_raw_parts_mut(self.state_ptr, self.state_size) };
        import_qwen35_vhf_into_bytes(&self.model.state_layout, state_slice, self.max_ctx, view)?;
        phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;

        let t_sync = std::time::Instant::now();
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        if let Err(e) = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args) {
            self.reset();
            return Err(format!("Hexagon state cache sync failed during import_vhf: {e}"));
        }
        phases.sync_ms += t_sync.elapsed().as_secs_f64() * 1e3;

        self.pos = view.pos;
        self.rope_delta = view.rope_delta;
        self.verify_pending_batch = 0;
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);
        if view.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(view.logits);
            self.logits_valid = true;
        }
        self.last_handoff_phases = phases;
        Ok(Some(phases))
    }

    fn last_handoff_phases(&self) -> HandoffPhaseTimings {
        self.last_handoff_phases
    }
}

impl Drop for Qwen35HexagonSession {
    fn drop(&mut self) {
        if self.profile && self.prof_steps > 0 {
            eprintln!("[dense-prof] logits hash {:016x}", self.logits_hash);
        }
        if let Some(ref mut moe) = self.moe {
            moe.shutdown(&self.model.rpc, self.profile);
        }
        self.moe.take();
        if !self.aux_hidden_layers.is_empty() {
            let _ = self
                .model
                .aux_tap_tracker
                .release_if_owner(self.session_id, |cfg| self.send_aux_tap_cfg(cfg));
        }
        self.free_aux_tap_buf();
        if self.snap_dsp_va != 0 {
            self.model.rpc.unmap_static(self.snap_dsp_va, self.snap_size);
        }
        if !self.snap_ptr.is_null() {
            self.model.rpc.free_rpcmem(self.snap_ptr);
        }
        if self.state_dsp_va != 0 {
            self.model.rpc.unmap_static(self.state_dsp_va, self.state_size);
        }
        self.model.rpc.free_rpcmem(self.state_ptr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bias_router_i8_respects_sigmoid_bias_and_batch_voting() {
        let hs = 4usize;
        let num_experts = 8usize;
        let mut router = vec![0.0f32; num_experts * hs];
        for e in 0..4 {
            router[e * hs + e] = 1.5;
        }
        // Expert 7 has zero weights (sigmoid(0)=0.5) but large positive bias (+0.6 -> score 1.1),
        // so bias MUST lift expert 7 into #1 ahead of any unweighted expert!
        let mut bias = vec![0.0f32; num_experts];
        bias[7] = 0.6;
        let r8 = BiasRouterI8::new(&router, Some(&bias), num_experts);

        let h1 = [1.0f32, 0.2, 0.0, 0.0];
        let mut out = Vec::new();
        let mut scratch = Vec::new();
        r8.predict_batch(&h1, 1, 2, 2, &mut out, &mut scratch);
        assert_eq!(out, vec![7, 0]);

        // Batch voting across 3 tokens: expert 7 wins all 3, expert 1 wins 2, expert 2 wins 1
        let h3 = [
            0.0f32, 1.0, 0.0, 0.0, // top-2: 7, 1
            0.0f32, 1.0, 0.0, 0.0, // top-2: 7, 1
            0.0f32, 0.0, 1.0, 0.0, // top-2: 7, 2
        ];
        r8.predict_batch(&h3, 3, 2, 3, &mut out, &mut scratch);
        assert_eq!(out, vec![7, 1, 2]);
    }

    #[test]
    fn q35_moe_l2_and_cache_batch_sizing_minicpm5_and_lfm25() {
        let minicpm = Qwen35Config {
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
        };
        let m = minicpm.moe.as_ref().unwrap();
        assert!(q35_moe_batch_fits_l2(&minicpm, m, 32));
        // With ~950 cache slots (~1.62 GiB VA), full B=32 prefill fits comfortably (160 + 16 <= 950).
        assert_eq!(compute_q35_moe_max_prefill_batch(&minicpm, m, 950, 32), 32);
        // Tight cache (80 slots): B=4 needs <= 64 + 16 = 80 slots -> caps cleanly at B=4!
        assert_eq!(compute_q35_moe_max_prefill_batch(&minicpm, m, 80, 32), 4);

        let lfm = Qwen35Config {
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            gated_attention: false,
            moe: Some(MoeFfnConfig {
                num_experts: 32,
                top_k: 4,
                expert_intermediate: 1792,
                shared_intermediate: 0,
                first_moe_layer: 0,
                routed_scaling: 1.0,
                norm_eps: 1e-20,
            }),
            ..minicpm
        };
        let lm = lfm.moe.as_ref().unwrap();
        assert!(q35_moe_batch_fits_l2(&lfm, lm, 32));
        assert_eq!(compute_q35_moe_max_prefill_batch(&lfm, lm, 64, 32), 32);
    }

    #[test]
    fn qwen35_deltanet_snap_and_static_budget_matches_634fa44() {
        use aegon_core::config::ConvMixConfig;

        let make_qwen35 = |hs: usize, inter: usize, layers: usize, n_h: usize, n_kv: usize, n_vh: usize| {
            Qwen35Config {
                vocab_size: 248_320,
                hidden_size: hs,
                intermediate_size: inter,
                num_hidden_layers: layers,
                full_attention_interval: 4,
                num_attention_heads: n_h,
                num_key_value_heads: n_kv,
                head_dim: 256,
                rotary_dim: 64,
                mrope_sections: [11, 11, 10],
                rope_theta: 10_000_000.0,
                rms_norm_eps: 1e-6,
                ssm_conv_kernel: 4,
                ssm_state_size: 128,
                ssm_num_k_heads: 16,
                ssm_num_v_heads: n_vh,
                ssm_inner_size: n_vh * 128,
                tie_word_embeddings: true,
                eos_token_ids: vec![248_044],
                qk_norm: true,
                gated_attention: true,
                attention_scale: 1.0 / 256.0f32.sqrt(),
                conv_mix: None,
                moe: None,
            }
        };

        let cases = [
            ("Qwen3.5-2B", make_qwen35(2048, 6144, 24, 8, 2, 16), 1_000_000_000u64, 260_000_000usize, 8192usize),
            ("Qwen3.5-4B", make_qwen35(2560, 9216, 32, 16, 4, 32), 1_800_000_000u64, 320_000_000usize, 12288usize),
            ("Qwen3.5-9B", make_qwen35(4096, 12288, 32, 16, 4, 32), 2_000_000_000u64, 512_000_000usize, 16384usize),
        ];

        let kv_cap = 4096usize;
        for (name, cfg, total_slab_bytes, lm_head_size, meta_size) in &cases {
            let (max_b, stride, snap_bytes) = qwen35_snap_budget_bytes(cfg, kv_cap);
            assert_eq!(max_b, MAX_VERIFY_BATCH_DELTANET, "{name} must keep B<=4 (3 snapshot slots)");

            // Exact commit 634fa44 formula: 128B-aligned conv_hist + s_mat per DeltaNet layer, 3 slots rounded to 4096B.
            let state_layout = Qwen35HexStateLayout::from_config(cfg, kv_cap);
            let mut cursor_634 = 0u64;
            for off in &state_layout.layers {
                if let Qwen35HexLayerOff::DeltaNet { .. } = *off {
                    cursor_634 = align_up(cursor_634, DATA_ALIGN);
                    cursor_634 += (state_layout.conv_len * 4) as u64;
                    cursor_634 = align_up(cursor_634, DATA_ALIGN);
                    cursor_634 += (state_layout.s_len * 4) as u64;
                }
            }
            let stride_634 = align_up(cursor_634, DATA_ALIGN) as usize;
            let snap_634 = align_up((3 * stride_634) as u64, 4096);
            let static_634 = total_slab_bytes
                + (*lm_head_size as u64)
                + (*meta_size as u64)
                + (state_layout.total_bytes as u64)
                + snap_634;

            assert_eq!(stride, stride_634, "{name} snap_step_stride diverged from 634fa44");
            assert_eq!(snap_bytes, snap_634, "{name} snap_total_bytes diverged from 634fa44");

            let static_now = qwen35_static_mapped_bytes(
                *total_slab_bytes,
                *lm_head_size,
                *meta_size,
                state_layout.total_bytes,
                snap_bytes,
                false,
            );
            assert_eq!(static_now, static_634, "{name} static_mapped_bytes diverged from 634fa44");

            let mb_per_slot = stride as f64 / (1024.0 * 1024.0);
            let saved_mb = (align_up((7 * stride) as u64, 4096) - snap_bytes) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[snap-budget] {name}: max_b={max_b} slots=3 stride={stride} B ({mb_per_slot:.2} MiB/slot) \
                 snap={:.2} MiB (saved {:.2} MiB vs 7 slots)",
                snap_bytes as f64 / (1024.0 * 1024.0),
                saved_mb
            );
        }

        // Non-DeltaNet models (LFM3 ShortConv+SlidingAttn, MiniCPM5 FullAttn) keep max_verify_batch = 8 (7 slots).
        let lfm3 = Qwen35Config {
            vocab_size: 65536,
            hidden_size: 2048,
            intermediate_size: 7168,
            num_hidden_layers: 20,
            full_attention_interval: 4,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            mrope_sections: [0, 0, 0],
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: true,
            eos_token_ids: vec![7],
            qk_norm: true,
            gated_attention: false,
            attention_scale: 1.0 / 8.0,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: (0..20)
                    .map(|l| match l % 4 {
                        0 | 1 => DenseLayerKind::ShortConv,
                        2 => DenseLayerKind::SlidingAttn,
                        _ => DenseLayerKind::FullAttn,
                    })
                    .collect(),
                conv_kernel: 7,
                sliding_window: 256,
                sliding_rope_theta: 10_000.0,
                sandwich_norm: true,
                head_gate: true,
            }),
            moe: None,
        };
        let (lfm3_b, lfm3_stride, lfm3_snap) = qwen35_snap_budget_bytes(&lfm3, kv_cap);
        assert_eq!(lfm3_b, MAX_VERIFY_BATCH_NO_DELTANET);
        assert!(lfm3_stride > 0 && lfm3_snap == align_up((7 * lfm3_stride) as u64, 4096));
    }

    #[test]
    fn aux_tap_owner_tracker_multi_session_and_zero_overhead() {
        let tracker = AuxTapOwnerTracker::new();
        let mut dsp_cfg = AegonAuxTapCfg::default();
        let mut rpc_calls = 0usize;

        let make_cfg = |va: u32, layers: &[u32]| -> AegonAuxTapCfg {
            let mut c = AegonAuxTapCfg::default();
            c.tap_buf_dsp_va = va;
            c.hs = 256;
            c.num_taps = layers.len() as u32;
            c.row_stride_f32 = c.num_taps * c.hs;
            for (i, &l) in layers.iter().enumerate() {
                c.tap_layers[i] = l;
            }
            c
        };

        // 1. Single untapped session: zero RPCs across 10 steps.
        let s_plain = tracker.alloc_session_id();
        for _ in 0..10 {
            tracker
                .ensure_active(s_plain, None, |c| {
                    rpc_calls += 1;
                    dsp_cfg = *c;
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(rpc_calls, 0);
        assert_eq!(tracker.current_owner(), 0);
        assert_eq!(dsp_cfg.num_taps, 0);

        // 2. Single tapped session: 1 install RPC, 0 extra RPCs across 10 steps.
        let s_a = tracker.alloc_session_id();
        let cfg_a = make_cfg(0x1000_0000, &[0, 2, 3]);
        tracker
            .install(s_a, &cfg_a, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 1);
        assert_eq!(tracker.current_owner(), s_a);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x1000_0000);
        for _ in 0..10 {
            tracker
                .ensure_active(s_a, Some(&cfg_a), |c| {
                    rpc_calls += 1;
                    dsp_cfg = *c;
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(rpc_calls, 1, "single tapped session must incur 0 extra RPCs per step");

        // 3. Untapped session runs after tapped A -> disables global tap so it never writes into A's buffer!
        tracker
            .ensure_active(s_plain, None, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 2);
        assert_eq!(tracker.current_owner(), 0);
        assert_eq!(dsp_cfg.num_taps, 0);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0);

        // Second step on untapped session -> 0 extra RPCs.
        tracker
            .ensure_active(s_plain, None, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 2);

        // Session A runs again -> re-installs its tap config once.
        tracker
            .ensure_active(s_a, Some(&cfg_a), |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 3);
        assert_eq!(tracker.current_owner(), s_a);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x1000_0000);

        // 4. Session B (tapped) installs its own tap; dropping session A must NOT touch B!
        let s_b = tracker.alloc_session_id();
        let cfg_b = make_cfg(0x2000_0000, &[1, 3, 5]);
        tracker
            .install(s_b, &cfg_b, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 4);
        assert_eq!(tracker.current_owner(), s_b);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x2000_0000);

        // Drop A (not current owner) -> 0 RPCs, B's tap stays live.
        tracker
            .release_if_owner(s_a, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 4, "dropping non-owner session A must not clear B's tap");
        assert_eq!(tracker.current_owner(), s_b);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x2000_0000);

        // B's next step incurs 0 RPCs because B still owns the DSP tap.
        tracker
            .ensure_active(s_b, Some(&cfg_b), |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 4);

        // 5. Session C installs (taking ownership), then drops (owner -> must send zero-cfg before freeing VA).
        let s_c = tracker.alloc_session_id();
        let cfg_c = make_cfg(0x3000_0000, &[0, 1]);
        tracker
            .install(s_c, &cfg_c, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 5);
        assert_eq!(tracker.current_owner(), s_c);

        tracker
            .release_if_owner(s_c, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 6, "dropping owner session C must clear global tap before freeing its VA");
        assert_eq!(tracker.current_owner(), 0);
        assert_eq!(dsp_cfg.num_taps, 0);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0);

        // B runs next -> re-installs its own tap cleanly (never sees stale rows!).
        tracker
            .ensure_active(s_b, Some(&cfg_b), |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 7);
        assert_eq!(tracker.current_owner(), s_b);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x2000_0000);
        assert_eq!(dsp_cfg.tap_layers[..3], [1, 3, 5]);
    }
}
