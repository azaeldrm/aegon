//! Bare-metal 100%-Hexagon-v75 Qwen4-35B-A3B MoE (+ 20B Engram) backend.
//!
//! Zero CPU matrix math in the 40-layer forward pass:
//! - Dense trunk (~1.08 GB in 5 statically-mapped `rpcmem` slabs) + `lm_head` (~286 MB) + persistent
//!   DeltaNet/GQA state (~152 MB) execute on Hexagon v75 4-HVX + 8 MB VTCM.
//! - Top-8 `Q2_K` routed experts execute directly on Hexagon v75 4-HVX (lossless pure-HVX `Q2_K` kernel,
//!   2 experts per HVX thread!) backed by a bounded static `rpcmem` LRU cache (~1.5 GB = ~1,500 hot
//!   experts) fed from zero-copy `mmap` on cache misses with per-slot FastRPC cache coherence.
//! - Fused `Method 9` completes Layer `l`'s 8 experts AND Layer `l+1`'s dense trunk in ONE RPC call,
//!   keeping `h_streams`, `mixed_in`, and `shexp_out` hot in Hexagon L2 cache across layers 1..39!

use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::format::{DATA_ALIGN, ExpertDType, align_up};
use aegon_core::handoff::{
    HandoffState, KvFormat, KvLayerF16, KvLayerQ8, KvStateHandoff, LayerState,
    RecurrentLayerState, f32_to_f16_fast,
};
use aegon_core::moe_cache::{
    CacheError, CacheStats, EvictedSlot, ExpertAssignment, ExpertCache, ExpertCacheConfig,
    ExpertCachePolicy, ExpertKey, GroupStatus, GroupedPlan, HeadroomStatus, PinnedBudgetPlan,
    SlotDecision, TURN_HEADROOM_MIN_BYTES, TwoPoolBudgetPlan, TwoPoolClassInfo,
    TwoPoolExpertCache, cache_budget_bytes_with, check_mandatory_pinned_for_mem,
    effective_mem_at_load, plan_slabs, plan_slabs_pinned_for_mem, plan_two_pool_budget,
    read_q3_pool_pct_env, read_system_memory, recheck_pinned_headroom,
};
use aegon_core::moe_prof;
use aegon_core::moe_prefetch::{
    DirectExpertFile, DirectIoStatsSnapshot, DirectReadReq, LOGITS_HASH_INIT, PrefetchGate,
    PrefetchJob, PrefetchLesStats, PrefetchOutcome, PrefetchPool, PrefetchSrc, PrefetchStatus,
    RouterI8, logits_hash_env_enabled, logits_hash_fold, open_direct_expert_file_for_weights,
    plan_prefill_warmup, swap_or_demote_ram_tier, try_promote_from_ram_tier,
};
use aegon_core::moe_ram_tier::{MoeRamTier, RamTierStats};
use aegon_core::quant::{f16_to_f32, q4_g32_scales_offset, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};
use aegon_cpu::kernels::{gemv_view_pool, rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{DspResourceLease, FastRpc, RemoteArg, RemoteBuf};
use crate::step_link::{METHOD_STEP_LINK_SERVE, ROUTE_BYTES, STEP_BYTES, StepLink, StepLinkMem, cache_write_back};
use crate::{
    HEXAGON_MAX_MAPPED_RPCMEM_BYTES, MAT_DTYPE_Q4_G32, MOE_MIN_EXPERT_CACHE_BYTES, alloc_dsp_mat,
    binary_search_max_ctx, copy_dsp_mat, copy_q8g32_u16sc_to_hex_buf,
    dequantize_hex_q8_buf_to_f16, export_hex_q8_buf_to_planes, hex_kv_format_from_env,
    hex_kv_tensor_bytes, hex_speculative_enabled, mat_dtype_at, max_ctx_ceiling, merge_group_had,
    pack_had_log2, pack_mat_dtype, quantize_f16_to_hex_q8_buf, validate_had_log2,
};

const LAYERS_PER_SLAB: usize = 8; // 40 layers -> 5 slabs (~216 MB each)
pub(crate) const EXPERT_CACHE_SLAB_BYTES: usize = 256 * 1024 * 1024;
pub(crate) const PREFETCH_POOL_WORKERS: usize = 2;
pub(crate) const Q4_PREFILL_MAX_B: usize = 32;
const Q4_PREFILL_L2_BYTES: usize = 4096 * 1024;
const Q4_PREFILL_CANONICAL_L2_BYTES: usize = 5888 * 1024;
const Q4P_OFF_SCRATCH: usize = 1700 * 1024;
pub(crate) const Q4_PREFILL_MISS_CHUNK: usize = 11; // keeps FastRPC n_in + n_out <= 16 even with n_out = 3
pub(crate) const MAX_VERIFY_BATCH: usize = 4;
const MAX_RESTORE_ENTRIES: usize = 64; // matches DSP Method 18 qwen35_restore_desc_t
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

// Single-token routed-expert mode tags in `Qwen4MoeStepDesc::gate_is_q4k`
// (matching `q4_dispatch_single_token_experts` in `dsp/aegon_dsp/aegon_dsp_skel.c`).
const Q4_EXP_MODE_AEGON_Q2G32: u32 = 2;
const Q4_EXP_MODE_AEGON_Q2G64: u32 = 3;
const Q4_EXP_MODE_AEGON_Q3G32: u32 = 4;
const Q4_EXP_MODE_AEGON_MIXED: u32 = 5;

// Method 16 op_code=1 expert-dtype flag bits in `Qwen4PrefillDesc::flags`
// (matching `qwen4_moe_async.inc`; bits 6..8 are reserved for Q4P_FLAG_EXP_*_STRIPE).
const Q4P_FLAG_IS_G64: u32 = 8;
const Q4P_FLAG_IS_Q3G32: u32 = 1 << 9;
const Q4P_FLAG_MIXED_DTYPE: u32 = 1 << 10;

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

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Qwen4LayerDesc {
    pub(crate) is_full_attn: u32,
    pub(crate) pos: u32,
    pub(crate) hidden_size: u32,
    pub(crate) hc_count: u32,
    pub(crate) hc_lowrank: u32,
    pub(crate) num_heads: u32,
    pub(crate) num_kv_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) rotary_dim: u32,
    pub(crate) ssm_num_k_heads: u32,
    pub(crate) ssm_num_v_heads: u32,
    pub(crate) ssm_state_size: u32,
    pub(crate) ssm_inner_size: u32,
    pub(crate) num_experts: u32,
    pub(crate) top_k: u32,
    pub(crate) shexp_inter: u32,
    pub(crate) kv_capacity: u32,
    pub(crate) rms_norm_eps: f32,
    pub(crate) slab_dsp_va: u32,
    pub(crate) state_dsp_va: u32,
    // HC Attn (or standard attn_norm_off when Q4_LAYER_FLAG_STD_RESIDUAL)
    pub(crate) hc_attn_norm_off: u32,
    pub(crate) hc_attn_down_qs_off: u32,
    pub(crate) hc_attn_down_sc_off: u32,
    pub(crate) hc_attn_up_qs_off: u32,
    pub(crate) hc_attn_up_sc_off: u32,
    // DeltaNet (is_full_attn == 0)
    pub(crate) qkv_gate_qs_off: u32,
    pub(crate) qkv_gate_sc_off: u32,
    pub(crate) beta_alpha_f32_off: u32,
    pub(crate) ssm_out_qs_off: u32,
    pub(crate) ssm_out_sc_off: u32,
    pub(crate) ssm_conv1d_off: u32,
    pub(crate) ssm_a_off: u32,
    pub(crate) ssm_dt_bias_off: u32,
    pub(crate) ssm_norm_off: u32,
    pub(crate) state_conv_off: u32,
    pub(crate) state_s_off: u32,
    // Full Attn (is_full_attn == 1)
    pub(crate) q_qs_off: u32,
    pub(crate) q_sc_off: u32,
    pub(crate) k_qs_off: u32,
    pub(crate) k_sc_off: u32,
    pub(crate) v_qs_off: u32,
    pub(crate) v_sc_off: u32,
    pub(crate) o_qs_off: u32,
    pub(crate) o_sc_off: u32,
    pub(crate) q_norm_off: u32,
    pub(crate) k_norm_off: u32,
    pub(crate) kv_k_off: u32,
    pub(crate) kv_v_off: u32,
    // HC FFN (or standard post_attn_norm_off when Q4_LAYER_FLAG_STD_RESIDUAL)
    pub(crate) hc_ffn_norm_off: u32,
    pub(crate) hc_ffn_down_qs_off: u32,
    pub(crate) hc_ffn_down_sc_off: u32,
    pub(crate) hc_ffn_up_qs_off: u32,
    pub(crate) hc_ffn_up_sc_off: u32,
    // Router (exact F32) + Shared Expert
    pub(crate) router_f32_off: u32,
    pub(crate) shexp_gate_inp_off: u32,
    pub(crate) shexp_gate_qs_off: u32,
    pub(crate) shexp_gate_sc_off: u32,
    pub(crate) shexp_up_qs_off: u32,
    pub(crate) shexp_up_sc_off: u32,
    pub(crate) shexp_down_qs_off: u32,
    pub(crate) shexp_down_sc_off: u32,
    pub(crate) mat_dtypes: u32,
    pub(crate) had_log2_pack: u32,
    pub(crate) qkv_gate_hi_off: u32,
    pub(crate) ssm_out_hi_off: u32,
    pub(crate) q_hi_off: u32,
    pub(crate) k_hi_off: u32,
    pub(crate) v_hi_off: u32,
    pub(crate) o_hi_off: u32,
    pub(crate) shexp_gate_hi_off: u32,
    pub(crate) shexp_up_hi_off: u32,
    pub(crate) shexp_down_hi_off: u32,
    // Generic MoE extensions (0 for Qwen4-35B)
    pub(crate) layer_flags: u32,
    pub(crate) attention_scale: f32,
    pub(crate) router_bias_f32_off: u32,
    pub(crate) routed_scaling: f32,
    pub(crate) router_norm_eps: f32,
    pub(crate) layer_idx: u32,
}
const _: () = assert!(std::mem::size_of::<Qwen4LayerDesc>() == 312);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Qwen4RouteOut {
    pub(crate) top_idx: [u32; 16],
    pub(crate) top_w: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Qwen4MoeStepDesc {
    pub(crate) top_k: u32,
    pub(crate) hs: u32,
    pub(crate) hc: u32,
    pub(crate) inter: u32,
    pub(crate) gate_bytes: u32,
    pub(crate) up_bytes: u32,
    pub(crate) gate_is_q4k: u32,
    pub(crate) up_is_q4k: u32,
    pub(crate) down_is_q4k: u32,
    pub(crate) has_next_layer: u32,
    pub(crate) return_h_streams: u32,
    pub(crate) exps_had_log2: u32,
    pub(crate) total_top_k: u32,
    pub(crate) exp_dsp_va: [u32; 16],
    pub(crate) top_w: [f32; 16],
    pub(crate) exp_slot: [u8; 16],
    pub(crate) next_layer: Qwen4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<Qwen4MoeStepDesc>() == STEP_BYTES);
const _: () = assert!(std::mem::size_of::<Qwen4RouteOut>() == ROUTE_BYTES);

impl Qwen4MoeStepDesc {
    pub(crate) fn as_bytes(&self) -> &[u8; STEP_BYTES] {
        // SAFETY: same size (checked above), `repr(C)`, no padding.
        unsafe { &*(self as *const Self).cast() }
    }
}

impl Qwen4RouteOut {
    pub(crate) fn as_bytes_mut(&mut self) -> &mut [u8; ROUTE_BYTES] {
        // SAFETY: as above; every bit pattern is a valid u32 or f32.
        unsafe { &mut *(self as *mut Self).cast() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Qwen4PrefillDesc {
    pub(crate) op_code: u32,
    pub(crate) batch: u32,
    pub(crate) flags: u32,
    pub(crate) hs: u32,
    pub(crate) hc: u32,
    pub(crate) inter: u32,
    pub(crate) gate_bytes: u32,
    pub(crate) up_bytes: u32,
    pub(crate) n_groups: u32,
    pub(crate) snap_dsp_va: u32,
    pub(crate) snap_step_stride: u32,
    pub(crate) snap_conv_off: u32,
    pub(crate) snap_s_off: u32,
    pub(crate) exps_had_log2: u32,
    pub(crate) top_k: u32,
    pub(crate) layer: Qwen4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<Qwen4PrefillDesc>() == 372);

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Qwen4ExpGroup {
    pub(crate) exp_dsp_va: u32,
    pub(crate) n_toks: u32,
    pub(crate) tok_idx: [u8; Q4_PREFILL_MAX_B],
    pub(crate) tok_k: [u8; Q4_PREFILL_MAX_B],
    pub(crate) tok_w: [f32; Q4_PREFILL_MAX_B],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Qwen4DbgEntry {
    hash: u64,
    first_bits: u32,
    count: u32,
}

const Q4_DBG_MAX_LAYERS: usize = 64;
const Q4_DBG_MAX_TOKS: usize = 4;
const Q4_DBG_NUM_STAGES: usize = 8;
const Q4_DBG_STAGE_NAMES: [&str; 7] = [
    "hc_attn_mixed",
    "sublayer_out",
    "post_attn_h",
    "hc_ffn_mixed",
    "router_out",
    "shexp_out",
    "post_moe_h",
];

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Qwen4RestoreEntry {
    dst_off: u32,
    src_off: u32,
    n_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen4RestoreDesc {
    state_dsp_va: u32,
    snap_slot_dsp_va: u32,
    num_entries: u32,
    _pad: u32,
    entries: [Qwen4RestoreEntry; MAX_RESTORE_ENTRIES],
}

const _: () = assert!(std::mem::size_of::<Qwen4ExpGroup>() == 200);
const _: () = assert!(std::mem::size_of::<Qwen4DbgEntry>() == 16);
const _: () = assert!(std::mem::size_of::<Qwen4RestoreEntry>() == 12);
const _: () = assert!(std::mem::size_of::<Qwen4RestoreDesc>() == 16 + MAX_RESTORE_ENTRIES * 12);

#[inline]
fn q4p_align128(x: usize) -> usize {
    (x + 127) & !127
}

/// Canonical [`HandoffState::arch`] tag for Qwen4-35B-A3B MoE (+ Engram PLE).
pub const QWEN4_MOE_HANDOFF_ARCH: &str = "qwen4_moe";

/// Per-layer byte offsets inside Hexagon's persistent `state_ptr` rpcmem buffer.
///
/// Native Hexagon layouts for Qwen4 MoE (`dsp/aegon_dsp/aegon_dsp_skel.c` & `qwen4_moe_async.inc`):
/// - `DeltaNet`: `conv_hist` is `[(ssm_conv_kernel - 1) * qkv_dim]` f32 oldest-row-first;
///   `s_state` is `[ssm_num_v_heads * d_k * d_v]` f32 row-major `[h][d_k][d_v]`.
/// - `FullAttn`: `K` and `V` are **FP32 slot-major** `[kv_capacity][n_kv][head_dim]`
///   (`kv_is_fp16 == 0u`, non-sliding linear slots `0..pos`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4MoeHexLayerOff {
    FullAttn { k_off: usize, v_off: usize },
    DeltaNet { conv_off: usize, s_off: usize },
}

/// Exact byte layout of Hexagon's persistent Qwen4 MoE rpcmem state buffer (`state_ptr`)
/// plus optional host-side PLE/Engram state dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4MoeHexStateLayout {
    pub vocab_size: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub kv_capacity: usize,
    /// `KvFormat::F16` = legacy FP32 slot-major KV; `KvFormat::Q8G32` = head-major `Q8_G32` KV.
    pub format: KvFormat,
    pub conv_len: usize,
    pub s_len: usize,
    pub has_ple: bool,
    pub ple_hc_hs: usize,
    pub ple_state_len: usize,
    pub ple_dilation: usize,
    pub layers: Vec<Qwen4MoeHexLayerOff>,
    pub total_bytes: usize,
}

impl Qwen4MoeHexStateLayout {
    pub fn from_config_with_format(
        cfg: &Qwen4MoeConfig,
        kv_capacity: usize,
        format: KvFormat,
    ) -> Self {
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let conv_len = (cfg.ssm_conv_kernel - 1) * qkv_dim;
        let s_len = cfg.ssm_num_v_heads * d_k * d_v;

        let mut st_cursor = 0u64;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_recurrent(l) {
                let conv_bytes = (conv_len * 4) as u64;
                let s_bytes = (s_len * 4) as u64;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let conv_off = st_cursor as usize;
                st_cursor += conv_bytes;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let s_off = st_cursor as usize;
                st_cursor += s_bytes;
                layers.push(Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off });
            } else {
                let bytes = hex_kv_tensor_bytes(format, true, n_kv, kv_capacity, hd) as u64;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let k_off = st_cursor as usize;
                st_cursor += bytes;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let v_off = st_cursor as usize;
                st_cursor += bytes;
                layers.push(Qwen4MoeHexLayerOff::FullAttn { k_off, v_off });
            }
        }
        let has_ple = !cfg.ple_layers.is_empty();
        let ple_dilation = if has_ple { cfg.ple_ngram_size } else { 0 };
        let ple_state_len = if has_ple {
            (cfg.ple_conv_kernel - 1) * ple_dilation
        } else {
            0
        };
        Self {
            vocab_size: cfg.vocab_size,
            n_kv,
            head_dim: hd,
            kv_capacity,
            format,
            conv_len,
            s_len,
            has_ple,
            ple_hc_hs: cfg.hc_hidden_size(),
            ple_state_len,
            ple_dilation,
            layers,
            total_bytes: align_up(st_cursor, 4096) as usize,
        }
    }

    pub fn from_config(cfg: &Qwen4MoeConfig, kv_capacity: usize) -> Self {
        Self::from_config_with_format(cfg, kv_capacity, KvFormat::F16)
    }

    /// Bytes for one K or V tensor (FP32 slot-major in legacy `fp` mode, head-major `Q8_G32` in `q8` mode).
    #[inline]
    pub fn kv_tensor_bytes(&self) -> usize {
        hex_kv_tensor_bytes(self.format, true, self.n_kv, self.kv_capacity, self.head_dim)
    }

    /// Expected `HandoffState::layers.len()` (`num_hidden_layers`, plus 1 trailing PLE slot when `has_ple`).
    #[inline]
    pub fn expected_handoff_slots(&self) -> usize {
        self.layers.len() + usize::from(self.has_ple)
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
        let dst_bytes =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, src.len()) };
        dst_bytes.copy_from_slice(src);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (s4, x) in src.chunks_exact(4).zip(dst.iter_mut()) {
            *x = f32::from_le_bytes([s4[0], s4[1], s4[2], s4[3]]);
        }
    }
}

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

/// Pure host-testable import of canonical [`HandoffState`] into a Hexagon Qwen4 MoE `state_ptr`
/// byte buffer plus optional host-side PLE/Engram state.
///
/// Validates all shapes, bounds, and PLE encoding before writing any byte; on error both
/// `state_bytes` and `ple_state` are left untouched.
pub fn import_qwen4_moe_state_into_bytes(
    layout: &Qwen4MoeHexStateLayout,
    state_bytes: &mut [u8],
    ple_state: &mut Option<Qwen4MoePleState>,
    session_max_ctx: usize,
    st: &HandoffState,
) -> Result<(), String> {
    if st.arch != QWEN4_MOE_HANDOFF_ARCH {
        return Err(format!(
            "handoff arch mismatch: expected {:?}, got {:?}",
            QWEN4_MOE_HANDOFF_ARCH, st.arch
        ));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon Qwen4 MoE state buffer too small: {} < {}",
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
    let expected_slots = layout.expected_handoff_slots();
    if st.layers.len() != expected_slots {
        return Err(format!(
            "handoff layer slot count mismatch: expected {expected_slots} ({} decoder + {} PLE), got {}",
            layout.layers.len(),
            usize::from(layout.has_ple),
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
            (Qwen4MoeHexLayerOff::FullAttn { .. }, LayerState::Kv(kv)) => {
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    return Err(format!(
                        "handoff layer {l}: Qwen4 MoE full-attention layer must be linear (sliding == false)"
                    ));
                }
                if st.pos > kv.cap {
                    return Err(format!(
                        "handoff layer {l}: pos {} exceeds kv.cap {}",
                        st.pos, kv.cap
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
            (Qwen4MoeHexLayerOff::FullAttn { .. }, LayerState::KvQ8(kv)) => {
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
                        "handoff layer {l}: Qwen4 MoE full-attention layer must be linear (sliding == false)"
                    ));
                }
                if st.pos > kv.cap {
                    return Err(format!(
                        "handoff layer {l}: pos {} exceeds kv.cap {}",
                        st.pos, kv.cap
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
                        "handoff layer {l}: q8 kv buffer len mismatch (k={}, v={}, k_sc={}, v_sc={}, expected=({expected},{sc_expected}))",
                        kv.k.len(),
                        kv.v.len(),
                        kv.k_sc.len(),
                        kv.v_sc.len()
                    ));
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { .. }, LayerState::Recurrent(r)) => {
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
            (Qwen4MoeHexLayerOff::FullAttn { .. }, _) => {
                return Err(format!(
                    "handoff layer {l}: expected KV LayerState for full attention"
                ));
            }
            (Qwen4MoeHexLayerOff::DeltaNet { .. }, _) => {
                return Err(format!(
                    "handoff layer {l}: expected LayerState::Recurrent for DeltaNet"
                ));
            }
        }
    }

    let decoded_ple = if layout.has_ple {
        let ple_slot = &st.layers[layout.layers.len()];
        let LayerState::Recurrent(r) = ple_slot else {
            return Err("handoff PLE slot: expected LayerState::Recurrent".into());
        };
        let expected_conv = layout.ple_state_len * layout.ple_hc_hs;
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

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let kv_dim = n_kv * hd;
    let dst_cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let pos = st.pos;

    enum Job<'a> {
        KvF32FromF16 {
            src: &'a [u16],
            src_cap: usize,
            dst_bytes: &'a mut [u8],
        },
        KvQ8FromF16 {
            src: &'a [u16],
            src_cap: usize,
            dst_bytes: &'a mut [u8],
        },
        KvQ8FromQ8 {
            src_q: &'a [u8],
            src_sc: &'a [u16],
            src_cap: usize,
            dst_bytes: &'a mut [u8],
        },
        DeltaNet {
            conv_src: &'a [f32],
            s_src: &'a [f32],
            conv_dst: &'a mut [u8],
            s_dst: &'a mut [u8],
        },
    }

    let mut rest = &mut state_bytes[..layout.total_bytes];
    let mut cursor = 0usize;
    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);

    for (off, ls) in layout.layers.iter().zip(st.layers.iter()) {
        match (off, ls) {
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    match layout.format {
                        KvFormat::F16 => {
                            jobs.push(Job::KvF32FromF16 {
                                src: &kv.k,
                                src_cap: kv.cap,
                                dst_bytes: k_dst,
                            });
                            jobs.push(Job::KvF32FromF16 {
                                src: &kv.v,
                                src_cap: kv.cap,
                                dst_bytes: v_dst,
                            });
                        }
                        KvFormat::Q8G32 => {
                            jobs.push(Job::KvQ8FromF16 {
                                src: &kv.k,
                                src_cap: kv.cap,
                                dst_bytes: k_dst,
                            });
                            jobs.push(Job::KvQ8FromF16 {
                                src: &kv.v,
                                src_cap: kv.cap,
                                dst_bytes: v_dst,
                            });
                        }
                    }
                }
            }
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::KvQ8(kv)) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    jobs.push(Job::KvQ8FromQ8 {
                        src_q: &kv.k,
                        src_sc: &kv.k_sc,
                        src_cap: kv.cap,
                        dst_bytes: k_dst,
                    });
                    jobs.push(Job::KvQ8FromQ8 {
                        src_q: &kv.v,
                        src_sc: &kv.v_sc,
                        src_cap: kv.cap,
                        dst_bytes: v_dst,
                    });
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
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
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvF32FromF16 {
            src,
            src_cap,
            dst_bytes,
        } => {
            // Canonical FP16 head-major [n_kv][src_cap][hd] -> Hexagon FP32 slot-major [kv_cap][n_kv][hd]
            for p in 0..pos {
                let slot_base = p * kv_dim;
                for h in 0..n_kv {
                    let s_off = (h * src_cap + p) * hd;
                    let d_off = (slot_base + h * hd) * 4;
                    let src_row = &src[s_off..s_off + hd];
                    let dst_row = &mut dst_bytes[d_off..d_off + hd * 4];
                    for (u, d4) in src_row.iter().zip(dst_row.chunks_exact_mut(4)) {
                        d4.copy_from_slice(&f16_to_f32(*u).to_le_bytes());
                    }
                }
            }
        }
        Job::KvQ8FromF16 {
            src,
            src_cap,
            dst_bytes,
        } => {
            quantize_f16_to_hex_q8_buf(src, n_kv, hd, src_cap, false, dst_cap, false, pos, dst_bytes);
        }
        Job::KvQ8FromQ8 {
            src_q,
            src_sc,
            src_cap,
            dst_bytes,
        } => {
            copy_q8g32_u16sc_to_hex_buf(
                src_q, src_sc, n_kv, hd, src_cap, false, dst_cap, false, pos, dst_bytes,
            );
        }
        Job::DeltaNet {
            conv_src,
            s_src,
            conv_dst,
            s_dst,
        } => {
            copy_f32_to_le_bytes(conv_src, conv_dst);
            copy_f32_to_le_bytes(s_src, s_dst);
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

    if let Some((prev_tokens, conv_lin)) = decoded_ple {
        match ple_state {
            Some(ple) => {
                ple.prev_tokens = prev_tokens;
                ple.ring_pos = 0;
                ple.state_len = layout.ple_state_len;
                ple.dilation = layout.ple_dilation;
                if ple.conv_hist.len() != conv_lin.len() {
                    ple.conv_hist.resize(conv_lin.len(), 0.0);
                }
                ple.conv_hist.copy_from_slice(conv_lin);
            }
            None => {
                *ple_state = Some(Qwen4MoePleState {
                    prev_tokens,
                    conv_hist: conv_lin.to_vec(),
                    ring_pos: 0,
                    state_len: layout.ple_state_len,
                    dilation: layout.ple_dilation,
                });
            }
        }
    }

    Ok(())
}

/// Pure host-testable export from a Hexagon Qwen4 MoE `state_ptr` byte buffer plus optional
/// host-side PLE/Engram state into canonical [`HandoffState`].
pub fn export_qwen4_moe_state_from_bytes(
    layout: &Qwen4MoeHexStateLayout,
    state_bytes: &[u8],
    ple_state: Option<&Qwen4MoePleState>,
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon Qwen4 MoE state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    if pos > layout.kv_capacity {
        return Err(format!(
            "pos {} exceeds Hexagon kv_capacity {}",
            pos, layout.kv_capacity
        ));
    }
    if !logits.is_empty() && logits.len() != layout.vocab_size {
        return Err(format!(
            "logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            logits.len()
        ));
    }
    let expected_ple_conv = layout.ple_state_len * layout.ple_hc_hs;
    if layout.has_ple {
        let Some(ple) = ple_state else {
            return Err("missing PLE state for Qwen4 MoE config with ple_layers".into());
        };
        if ple.state_len != layout.ple_state_len || ple.conv_hist.len() != expected_ple_conv {
            return Err(format!(
                "PLE state shape mismatch: got state_len={} conv_len={}, expected state_len={} conv_len={}",
                ple.state_len,
                ple.conv_hist.len(),
                layout.ple_state_len,
                expected_ple_conv
            ));
        }
        if ple.state_len > 0 && ple.ring_pos >= ple.state_len {
            return Err(format!(
                "PLE ring_pos {} out of bounds for state_len {}",
                ple.ring_pos, ple.state_len
            ));
        }
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let kv_dim = n_kv * hd;
    let cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let total_slots = layout.expected_handoff_slots();

    out.arch.clear();
    out.arch.push_str(QWEN4_MOE_HANDOFF_ARCH);
    out.pos = pos;

    if out.layers.len() != total_slots {
        out.layers.clear();
        out.layers.reserve(total_slots);
        for off in &layout.layers {
            match off {
                Qwen4MoeHexLayerOff::FullAttn { .. } => {
                    out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, false)));
                }
                Qwen4MoeHexLayerOff::DeltaNet { .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; layout.conv_len],
                        s: vec![0.0; layout.s_len],
                    }));
                }
            }
        }
        if layout.has_ple {
            out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                conv: vec![0.0; expected_ple_conv],
                s: vec![0.0; 4],
            }));
        }
    } else {
        for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
            match off {
                Qwen4MoeHexLayerOff::FullAttn { .. } => match slot {
                    LayerState::Kv(kv) => kv.reshape(n_kv, hd, cap, false),
                    _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, false)),
                },
                Qwen4MoeHexLayerOff::DeltaNet { .. } => match slot {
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
            }
        }
        if layout.has_ple {
            let slot = &mut out.layers[layout.layers.len()];
            match slot {
                LayerState::Recurrent(r) => {
                    r.conv.resize(expected_ple_conv, 0.0);
                    r.s.resize(4, 0.0);
                }
                _ => {
                    *slot = LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; expected_ple_conv],
                        s: vec![0.0; 4],
                    });
                }
            }
        }
    }

    enum Job<'a> {
        KvHalf {
            src_bytes: &'a [u8],
            dst: &'a mut [u16],
        },
        DeltaNet {
            conv_src: &'a [u8],
            s_src: &'a [u8],
            conv_dst: &'a mut [f32],
            s_dst: &'a mut [f32],
        },
    }

    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);
    for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
        match (off, slot) {
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                if pos > 0 {
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*k_off..*k_off + kv_bytes],
                        dst: &mut kv.k,
                    });
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*v_off..*v_off + kv_bytes],
                        dst: &mut kv.v,
                    });
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                jobs.push(Job::DeltaNet {
                    conv_src: &state_bytes[*conv_off..*conv_off + conv_bytes],
                    s_src: &state_bytes[*s_off..*s_off + s_bytes],
                    conv_dst: &mut r.conv,
                    s_dst: &mut r.s,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvHalf { src_bytes, dst } => match layout.format {
            KvFormat::F16 => {
                // Hexagon FP32 slot-major [kv_cap][n_kv][hd] -> Canonical FP16 head-major [n_kv][cap][hd]
                for p in 0..pos {
                    let slot_base = p * kv_dim;
                    for h in 0..n_kv {
                        let s_off = (slot_base + h * hd) * 4;
                        let d_off = (h * cap + p) * hd;
                        let src_row = &src_bytes[s_off..s_off + hd * 4];
                        let dst_row = &mut dst[d_off..d_off + hd];
                        for (s4, u) in src_row.chunks_exact(4).zip(dst_row.iter_mut()) {
                            let f = f32::from_le_bytes([s4[0], s4[1], s4[2], s4[3]]);
                            *u = f32_to_f16_fast(f);
                        }
                    }
                }
            }
            KvFormat::Q8G32 => {
                dequantize_hex_q8_buf_to_f16(src_bytes, n_kv, hd, cap, false, pos, dst);
            }
        },
        Job::DeltaNet {
            conv_src,
            s_src,
            conv_dst,
            s_dst,
        } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
            copy_le_bytes_to_f32(s_src, s_dst);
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

    if layout.has_ple {
        let ple = ple_state.unwrap();
        let LayerState::Recurrent(r) = &mut out.layers[layout.layers.len()] else {
            unreachable!();
        };
        let hc_hs = layout.ple_hc_hs;
        let st_len = ple.state_len;
        for i in 0..st_len {
            let src_row = (ple.ring_pos + i) % st_len;
            r.conv[i * hc_hs..(i + 1) * hc_hs]
                .copy_from_slice(&ple.conv_hist[src_row * hc_hs..(src_row + 1) * hc_hs]);
        }
        r.s.copy_from_slice(&encode_u32_pair_as_f32s(ple.prev_tokens));
    }

    out.logits.clear();
    out.logits.extend_from_slice(logits);
    Ok(())
}

/// Pure host-testable export from a `Q8_G32` Hexagon Qwen4 MoE `state_ptr` buffer plus optional
/// host-side PLE/Engram state into [`HandoffState`] with [`LayerState::KvQ8`] layers (zero dequant).
pub fn export_qwen4_moe_state_q8_from_bytes(
    layout: &Qwen4MoeHexStateLayout,
    state_bytes: &[u8],
    ple_state: Option<&Qwen4MoePleState>,
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    if layout.format != KvFormat::Q8G32 {
        return Err(format!(
            "qwen4 moe hexagon q8 export: layout format is {:?}, expected Q8G32",
            layout.format
        ));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon Qwen4 MoE state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    if pos > layout.kv_capacity {
        return Err(format!(
            "pos {} exceeds Hexagon kv_capacity {}",
            pos, layout.kv_capacity
        ));
    }
    if !logits.is_empty() && logits.len() != layout.vocab_size {
        return Err(format!(
            "logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            logits.len()
        ));
    }
    let expected_ple_conv = layout.ple_state_len * layout.ple_hc_hs;
    if layout.has_ple {
        let Some(ple) = ple_state else {
            return Err("missing PLE state for Qwen4 MoE config with ple_layers".into());
        };
        if ple.state_len != layout.ple_state_len || ple.conv_hist.len() != expected_ple_conv {
            return Err(format!(
                "PLE state shape mismatch: got state_len={} conv_len={}, expected state_len={} conv_len={}",
                ple.state_len,
                ple.conv_hist.len(),
                layout.ple_state_len,
                expected_ple_conv
            ));
        }
        if ple.state_len > 0 && ple.ring_pos >= ple.state_len {
            return Err(format!(
                "PLE ring_pos {} out of bounds for state_len {}",
                ple.ring_pos, ple.state_len
            ));
        }
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let total_slots = layout.expected_handoff_slots();

    out.arch.clear();
    out.arch.push_str(QWEN4_MOE_HANDOFF_ARCH);
    out.pos = pos;

    if out.layers.len() != total_slots {
        out.layers.clear();
        out.layers.reserve(total_slots);
        for off in &layout.layers {
            match off {
                Qwen4MoeHexLayerOff::FullAttn { .. } => {
                    out.layers.push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, cap, false)));
                }
                Qwen4MoeHexLayerOff::DeltaNet { .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; layout.conv_len],
                        s: vec![0.0; layout.s_len],
                    }));
                }
            }
        }
        if layout.has_ple {
            out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                conv: vec![0.0; expected_ple_conv],
                s: vec![0.0; 4],
            }));
        }
    } else {
        for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
            match off {
                Qwen4MoeHexLayerOff::FullAttn { .. } => match slot {
                    LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, cap, false),
                    _ => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, cap, false)),
                },
                Qwen4MoeHexLayerOff::DeltaNet { .. } => match slot {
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
            }
        }
        if layout.has_ple {
            let slot = &mut out.layers[layout.layers.len()];
            match slot {
                LayerState::Recurrent(r) => {
                    r.conv.resize(expected_ple_conv, 0.0);
                    r.s.resize(4, 0.0);
                }
                _ => {
                    *slot = LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; expected_ple_conv],
                        s: vec![0.0; 4],
                    });
                }
            }
        }
    }

    enum Job<'a> {
        KvQ8 {
            src_bytes: &'a [u8],
            dst_q: &'a mut [u8],
            dst_sc: &'a mut [u16],
        },
        DeltaNet {
            conv_src: &'a [u8],
            s_src: &'a [u8],
            conv_dst: &'a mut [f32],
            s_dst: &'a mut [f32],
        },
    }

    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);
    for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
        match (off, slot) {
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::KvQ8(kv)) => {
                if pos > 0 {
                    jobs.push(Job::KvQ8 {
                        src_bytes: &state_bytes[*k_off..*k_off + kv_bytes],
                        dst_q: &mut kv.k,
                        dst_sc: &mut kv.k_sc,
                    });
                    jobs.push(Job::KvQ8 {
                        src_bytes: &state_bytes[*v_off..*v_off + kv_bytes],
                        dst_q: &mut kv.v,
                        dst_sc: &mut kv.v_sc,
                    });
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                jobs.push(Job::DeltaNet {
                    conv_src: &state_bytes[*conv_off..*conv_off + conv_bytes],
                    s_src: &state_bytes[*s_off..*s_off + s_bytes],
                    conv_dst: &mut r.conv,
                    s_dst: &mut r.s,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvQ8 { src_bytes, dst_q, dst_sc } => {
            export_hex_q8_buf_to_planes(src_bytes, n_kv, hd, cap, false, pos, dst_q, dst_sc);
        }
        Job::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
            copy_le_bytes_to_f32(s_src, s_dst);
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

    if layout.has_ple {
        let ple = ple_state.unwrap();
        let LayerState::Recurrent(r) = &mut out.layers[layout.layers.len()] else {
            unreachable!();
        };
        let hc_hs = layout.ple_hc_hs;
        let st_len = ple.state_len;
        for i in 0..st_len {
            let src_row = (ple.ring_pos + i) % st_len;
            r.conv[i * hc_hs..(i + 1) * hc_hs]
                .copy_from_slice(&ple.conv_hist[src_row * hc_hs..(src_row + 1) * hc_hs]);
        }
        r.s.copy_from_slice(&encode_u32_pair_as_f32s(ple.prev_tokens));
    }

    out.logits.clear();
    out.logits.extend_from_slice(logits);
    Ok(())
}

struct StateSnapLayout {
    layer_state_offs: Vec<(u32, u32)>,
    layer_snap_offs: Vec<(u32, u32)>,
    restore_entries: Vec<Qwen4RestoreEntry>,
    state_total_bytes: usize,
    snap_step_stride: usize,
}

/// Computes persistent DSP state layout (DeltaNet `conv_hist`/`s_state` + Full-Attn KV)
/// and per-step DeltaNet snapshot layout (128B aligned) for Method 18 rollback.
fn build_state_and_snap_layout(
    cfg: &Qwen4MoeConfig,
    max_ctx: usize,
    fmt: KvFormat,
) -> StateSnapLayout {
    let qkv_dim = cfg.ssm_qkv_dim();
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;

    let mut st_cursor = 0u64;
    let mut snap_cursor = 0u64;
    let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
    let mut layer_snap_offs = Vec::with_capacity(cfg.num_hidden_layers);
    let mut restore_entries = Vec::new();

    for l in 0..cfg.num_hidden_layers {
        if cfg.is_recurrent(l) {
            let conv_bytes = ((cfg.ssm_conv_kernel - 1) * qkv_dim * 4) as u64;
            let s_bytes = (cfg.ssm_num_v_heads * d_k * d_v * 4) as u64;
            st_cursor = align_up(st_cursor, DATA_ALIGN);
            let conv_off = st_cursor as u32;
            st_cursor += conv_bytes;
            st_cursor = align_up(st_cursor, DATA_ALIGN);
            let s_off = st_cursor as u32;
            st_cursor += s_bytes;
            layer_state_offs.push((conv_off, s_off));

            snap_cursor = align_up(snap_cursor, DATA_ALIGN);
            let snap_conv_off = snap_cursor as u32;
            snap_cursor += conv_bytes;
            snap_cursor = align_up(snap_cursor, DATA_ALIGN);
            let snap_s_off = snap_cursor as u32;
            snap_cursor += s_bytes;
            layer_snap_offs.push((snap_conv_off, snap_s_off));

            restore_entries.push(Qwen4RestoreEntry {
                dst_off: conv_off,
                src_off: snap_conv_off,
                n_bytes: conv_bytes as u32,
            });
            restore_entries.push(Qwen4RestoreEntry {
                dst_off: s_off,
                src_off: snap_s_off,
                n_bytes: s_bytes as u32,
            });
        } else {
            let bytes = hex_kv_tensor_bytes(fmt, true, n_kv, max_ctx, hd) as u64;
            st_cursor = align_up(st_cursor, DATA_ALIGN);
            let k_off = st_cursor as u32;
            st_cursor += bytes;
            st_cursor = align_up(st_cursor, DATA_ALIGN);
            let v_off = st_cursor as u32;
            st_cursor += bytes;
            layer_state_offs.push((k_off, v_off));
            layer_snap_offs.push((0u32, 0u32));
        }
    }

    StateSnapLayout {
        layer_state_offs,
        layer_snap_offs,
        restore_entries,
        state_total_bytes: align_up(st_cursor, 4096) as usize,
        snap_step_stride: align_up(snap_cursor, DATA_ALIGN) as usize,
    }
}

/// Checks whether every phase of DSP Method 16 (`q4p_hc_mix_batch`, DeltaNet, Full GQA,
/// Router + Shared Expert, and MoE group FFN) fits inside `g_prefill_l2` (4096 KB) at `batch`.
fn q4p_batch_fits_l2(cfg: &Qwen4MoeConfig, batch: usize) -> bool {
    if batch == 0 || batch > Q4_PREFILL_MAX_B {
        return false;
    }
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    // Phase 1 & 4: HC mix
    let hc_end = Q4P_OFF_SCRATCH
        + q4p_align128(batch * hc_hs * 4)
        + q4p_align128(batch * (lr + hc) * 4)
        + q4p_align128(batch * lr * 4)
        + q4p_align128(batch * hc_hs * 4);
    if hc_end > Q4_PREFILL_L2_BYTES {
        return false;
    }

    // Phase 2a: DeltaNet (phase-overlaid)
    let has_recurrent = (0..cfg.num_hidden_layers).any(|l| cfg.is_recurrent(l));
    if has_recurrent {
        let qkv_gate_bytes = q4p_align128(batch * (qkv_dim + inner) * 4);
        let qkv_bytes = q4p_align128(batch * qkv_dim * 4);
        let inner_bytes = q4p_align128(batch * inner * 4);
        let hs_bytes = q4p_align128(batch * hs * 4);
        let z_off = Q4P_OFF_SCRATCH + qkv_gate_bytes.max(qkv_bytes + inner_bytes);
        let sub_off = if hs_bytes <= qkv_bytes {
            Q4P_OFF_SCRATCH
        } else {
            Q4P_OFF_SCRATCH + qkv_bytes + inner_bytes
        };
        if z_off + inner_bytes > Q4_PREFILL_L2_BYTES || sub_off + hs_bytes > Q4_PREFILL_L2_BYTES {
            return false;
        }
    }

    // Phase 2b: Full GQA (phase-overlaid)
    let has_full = (0..cfg.num_hidden_layers).any(|l| !cfg.is_recurrent(l));
    if has_full {
        let q_gate_bytes = q4p_align128(batch * q_dim * 2 * 4);
        let kv_bytes = q4p_align128(batch * kv_dim * 4);
        let q_bytes = q4p_align128(batch * q_dim * 4);
        let hs_bytes = q4p_align128(batch * hs * 4);
        let rope_end = Q4P_OFF_SCRATCH + q_gate_bytes + 2 * kv_bytes + 2 * q_bytes;
        let out_end = Q4P_OFF_SCRATCH + q_bytes + hs_bytes;
        if rope_end > Q4_PREFILL_L2_BYTES || out_end > Q4_PREFILL_L2_BYTES {
            return false;
        }
    }

    // Phase 5 & 6: Router + Shared Expert
    let r_end = Q4P_OFF_SCRATCH
        + q4p_align128(batch * cfg.num_experts * 4)
        + 2 * q4p_align128(batch * cfg.shared_expert_intermediate_size * 4);
    if r_end > Q4_PREFILL_L2_BYTES {
        return false;
    }

    // Op 1: MoE gate_b + up_b + canonical [batch][top_k][hs] f32 reduction buffer
    let moe_end = Q4P_OFF_SCRATCH + 2 * q4p_align128(batch * cfg.moe_intermediate_size * 4);
    let exp_out_end = Q4P_OFF_SCRATCH + q4p_align128(batch * cfg.num_experts_per_tok * hs * 4);
    moe_end <= Q4_PREFILL_L2_BYTES && exp_out_end <= Q4_PREFILL_CANONICAL_L2_BYTES
}

/// Computes the largest safe Method 16 batch size `<= requested_b` that satisfies both
/// the DSP 4 MB `g_prefill_l2` scratch budget and expert cache slot pinning headroom.
fn compute_max_prefill_batch(cfg: &Qwen4MoeConfig, cache_slots: usize, requested_b: usize) -> usize {
    let cap_b = requested_b.clamp(1, Q4_PREFILL_MAX_B);
    for b in (1..=cap_b).rev() {
        let max_uniq = (b * cfg.num_experts_per_tok).min(cfg.num_experts);
        if max_uniq + 16 <= cache_slots && q4p_batch_fits_l2(cfg, b) {
            return b;
        }
    }
    0
}

/// Two-pool variant of [`compute_max_prefill_batch`]: guarantees that for BOTH size classes,
/// the worst-case unique experts a single layer can demand in batch `b` (`min(b * top_k, max_layer_experts[c])`)
/// fits inside `class_caps[c]` with 16 slots of headroom so `plan_grouped` can never overflow either pool.
fn compute_max_prefill_batch_two_pool(
    cfg: &Qwen4MoeConfig,
    class_caps: [usize; 2],
    max_layer_experts: [usize; 2],
    requested_b: usize,
) -> usize {
    let cap_b = requested_b.clamp(1, Q4_PREFILL_MAX_B);
    for b in (1..=cap_b).rev() {
        let need0 = (b * cfg.num_experts_per_tok).min(max_layer_experts[0]);
        let need1 = (b * cfg.num_experts_per_tok).min(max_layer_experts[1]);
        if need0 + 16 <= class_caps[0]
            && need1 + 16 <= class_caps[1]
            && q4p_batch_fits_l2(cfg, b)
        {
            return b;
        }
    }
    0
}

fn supports_method16_batch(cfg: &Qwen4MoeConfig, all_aegon_experts: bool) -> bool {
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let lr = cfg.hc_lowrank;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let inner = cfg.ssm_inner_size;
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let qkv_dim = cfg.ssm_qkv_dim();
    let top_k = cfg.num_experts_per_tok;
    let has_recurrent = (0..cfg.num_hidden_layers).any(|l| cfg.is_recurrent(l));

    all_aegon_experts
        && cfg.ple_layers.len() <= 1
        && (!has_recurrent || cfg.ssm_conv_kernel == 4)
        && hs <= 2048
        && hc <= 4
        && (hs & 511) == 0
        && (lr & 255) == 0
        && (inner & 255) == 0
        && (q_dim & 255) == 0
        && (cfg.shared_expert_intermediate_size & 255) == 0
        && cfg.moe_intermediate_size <= 1024
        && (cfg.moe_intermediate_size & 511) == 0
        && (qkv_dim & 31) == 0
        && d_k == 128
        && d_v == 128
        && cfg.ssm_num_v_heads <= 64
        && cfg.num_experts <= 512
        && top_k <= 16
}

/// Resolves canonical router rank `k` in `0..top_k` for `(tok, expert)` so batched
/// grouped execution writes into the same rank slot as single-token decode (even with duplicate experts).
#[inline]
fn resolve_tok_rank_k(
    routes: &[Qwen4RouteOut],
    tok: usize,
    expert: u32,
    top_k: usize,
    used_mask: &mut [u16; Q4_PREFILL_MAX_B],
) -> u8 {
    let r = &routes[tok];
    let mask = used_mask[tok];
    for k in 0..top_k {
        if ((mask >> k) & 1) == 0 && r.top_idx[k] == expert {
            used_mask[tok] |= 1u16 << k;
            return k as u8;
        }
    }
    0
}

/// Groups all `routes.len() * top_k` routed `(token, weight)` pairs by unique `expert_id`.
/// Deterministic insertion order (first-seen expert order); pure Rust for host unit testing.
#[cfg(test)]
fn group_routed_experts(
    routes: &[Qwen4RouteOut],
    top_k: usize,
    num_experts: usize,
) -> (Vec<u32>, Vec<Qwen4ExpGroup>) {
    let table_len = num_experts.max(512);
    let mut eid_to_grp = vec![u16::MAX; table_len];
    let mut unique_eids: Vec<u32> = Vec::with_capacity(routes.len() * top_k);
    let mut groups: Vec<Qwen4ExpGroup> = Vec::with_capacity(routes.len() * top_k);

    for (t, r) in routes.iter().enumerate() {
        for k in 0..top_k {
            let eid = r.top_idx[k] as usize;
            if eid >= eid_to_grp.len() {
                continue;
            }
            let g_idx = if eid_to_grp[eid] == u16::MAX {
                let idx = groups.len();
                eid_to_grp[eid] = idx as u16;
                unique_eids.push(eid as u32);
                groups.push(Qwen4ExpGroup::default());
                idx
            } else {
                eid_to_grp[eid] as usize
            };
            let grp = &mut groups[g_idx];
            let pos = grp.n_toks as usize;
            if pos < Q4_PREFILL_MAX_B {
                grp.tok_idx[pos] = t as u8;
                grp.tok_k[pos] = k as u8;
                grp.tok_w[pos] = r.top_w[k];
                grp.n_toks += 1;
            }
        }
    }

    (unique_eids, groups)
}

impl Default for Qwen4ExpGroup {
    fn default() -> Self {
        Self {
            exp_dsp_va: 0,
            n_toks: 0,
            tok_idx: [0; Q4_PREFILL_MAX_B],
            tok_k: [0; Q4_PREFILL_MAX_B],
            tok_w: [0.0; Q4_PREFILL_MAX_B],
        }
    }
}

pub(crate) enum MissSrc<'a> {
    Aegon(&'a [u8]),
    AegonDirect {
        file: DirectExpertFile,
        offset: u64,
        payload_len: usize,
        padded_len: usize,
    },
    Gguf {
        gate: &'a [u8],
        up: &'a [u8],
        down: &'a [u8],
    },
}

pub(crate) struct MissJob<'a> {
    pub(crate) dst_addr: usize,
    pub(crate) slot_stride: usize,
    pub(crate) src: MissSrc<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StepExpertItem {
    pub(crate) dsp_va: u32,
    pub(crate) weight: f32,
    pub(crate) slot_k: u8,
    pub(crate) dtype: Option<ExpertDType>,
}

pub(crate) struct LayerExpertPlan<'a> {
    pub(crate) hits: Vec<(u32, f32, u8)>,
    pub(crate) miss_exec: Vec<(u32, f32, u8)>,
    hit_dtypes: Vec<Option<ExpertDType>>,
    miss_dtypes: Vec<Option<ExpertDType>>,
    pub(crate) miss_ptrs: Vec<usize>,
    /// DSP addresses of `miss_ptrs`.
    pub(crate) miss_vas: Vec<u32>,
    /// Per-miss cache-coherence sync length (`(payload_bytes + 128).min(slot_stride)`), 1-to-1 with `miss_ptrs`.
    pub(crate) miss_sync_lens: Vec<usize>,
    /// Per-miss destination slot stride (bytes), 1-to-1 with `miss_ptrs`.
    pub(crate) miss_slot_strides: Vec<usize>,
    pub(crate) miss_jobs: Vec<MissJob<'a>>,
}

impl LayerExpertPlan<'_> {
    pub(crate) fn hit_items(&self) -> Vec<StepExpertItem> {
        self.hits
            .iter()
            .zip(self.hit_dtypes.iter())
            .map(|(&(dsp_va, weight, slot_k), &dtype)| StepExpertItem {
                dsp_va,
                weight,
                slot_k,
                dtype,
            })
            .collect()
    }

    pub(crate) fn miss_items(&self) -> Vec<StepExpertItem> {
        self.miss_exec
            .iter()
            .zip(self.miss_dtypes.iter())
            .map(|(&(dsp_va, weight, slot_k), &dtype)| StepExpertItem {
                dsp_va,
                weight,
                slot_k,
                dtype,
            })
            .collect()
    }

    pub(crate) fn all_items(&self) -> Vec<StepExpertItem> {
        let mut out = Vec::with_capacity(self.hits.len() + self.miss_exec.len());
        out.extend(self.hit_items());
        out.extend(self.miss_items());
        out
    }
}

pub(crate) struct PrefillExpertPlan<'a> {
    pub(crate) hit_groups: Vec<Qwen4ExpGroup>,
    pub(crate) miss_groups: Vec<Qwen4ExpGroup>,
    pub(crate) miss_ptrs: Vec<usize>,
    /// Per-miss FastRPC sync length (`(payload_bytes + 128).min(slot_stride)`), 1-to-1 with `miss_ptrs`.
    pub(crate) miss_sync_lens: Vec<usize>,
    /// 1-to-1 with `miss_groups`: `Some(job)` for demand misses requiring copy, `None` for
    /// background-prefetched slots already in RAM that only need FastRPC cache sync.
    pub(crate) miss_jobs: Vec<Option<MissJob<'a>>>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ExpertStripeSpec {
    pub(crate) exp_fmt: u32,
    pub(crate) down_fmt: u32,
    pub(crate) hs: usize,
    pub(crate) inter: usize,
    pub(crate) gate_bytes: usize,
    pub(crate) up_bytes: usize,
    pub(crate) down_bytes: usize,
}

#[inline]
pub(crate) fn stripe_expert_slot_in_place(dst: &mut [u8], spec: ExpertStripeSpec) {
    if spec.exp_fmt != EXP_FMT_Q4_STRIPE && spec.exp_fmt != EXP_FMT_Q3_STRIPE {
        return;
    }
    let g_off = 0usize;
    let u_off = spec.gate_bytes;
    let d_off = u_off + spec.up_bytes;
    if spec.exp_fmt == EXP_FMT_Q3_STRIPE {
        crate::q3_stripe_rearrange_in_place(&mut dst[g_off..g_off + spec.gate_bytes], spec.inter, spec.hs);
        crate::q3_stripe_rearrange_in_place(&mut dst[u_off..u_off + spec.up_bytes], spec.inter, spec.hs);
    } else {
        crate::q4_stripe_rearrange_in_place(&mut dst[g_off..g_off + spec.gate_bytes], spec.inter, spec.hs);
        crate::q4_stripe_rearrange_in_place(&mut dst[u_off..u_off + spec.up_bytes], spec.inter, spec.hs);
    }
    let dn_fmt = if spec.down_fmt >= EXP_FMT_Q4_STRIPE { spec.down_fmt } else { spec.exp_fmt };
    if dn_fmt == EXP_FMT_Q3_STRIPE {
        crate::q3_stripe_rearrange_in_place(&mut dst[d_off..d_off + spec.down_bytes], spec.hs, spec.inter);
    } else if dn_fmt == EXP_FMT_Q4_STRIPE {
        crate::q4_stripe_rearrange_in_place(&mut dst[d_off..d_off + spec.down_bytes], spec.hs, spec.inter);
    }
}

/// Guard every load site against writing an oversized expert into a smaller size-class slot.
#[inline]
fn validate_slot_payload_fits(
    payload_bytes: usize,
    slot_stride: usize,
    ctx: &str,
) -> Result<(), String> {
    debug_assert!(
        payload_bytes <= slot_stride,
        "{ctx}: expert payload ({payload_bytes} B) exceeds destination slot stride ({slot_stride} B)"
    );
    if payload_bytes > slot_stride {
        return Err(format!(
            "{ctx}: expert payload ({payload_bytes} B) exceeds destination slot stride ({slot_stride} B)"
        ));
    }
    Ok(())
}

/// Flush newly filled miss slots through FastRPC Method 6 in chunks of <= 16 buffers
/// (respecting the FastRPC `n_in + n_out <= 16` limit when `top_k == 16` overflows Method 9/15).
#[allow(dead_code)]
pub(crate) fn sync_miss_ptrs_fastrpc(
    rpc: &FastRpc,
    dsp_handle: u64,
    miss_ptrs: &[usize],
    sync_len: usize,
) -> Result<(), String> {
    for chunk in miss_ptrs.chunks(16) {
        let mut args: Vec<RemoteArg> = chunk
            .iter()
            .map(|&p| RemoteArg {
                buf: RemoteBuf {
                    pv: p as *mut c_void,
                    n_len: sync_len,
                },
            })
            .collect();
        rpc.invoke(dsp_handle, 6, args.len() as u32, 0, &mut args)?;
    }
    Ok(())
}

/// Per-slot variant of [`sync_miss_ptrs_fastrpc`] so Method 6 never passes an oversized
/// `n_len` for a small-pool slot when mixed with a large-pool miss in the same layer.
pub(crate) fn sync_miss_ptrs_fastrpc_per_slot(
    rpc: &FastRpc,
    dsp_handle: u64,
    miss_ptrs: &[usize],
    miss_sync_lens: &[usize],
) -> Result<(), String> {
    debug_assert_eq!(miss_ptrs.len(), miss_sync_lens.len());
    if miss_ptrs.len() != miss_sync_lens.len() {
        return Err(format!(
            "sync_miss_ptrs_fastrpc_per_slot length mismatch: {} ptrs vs {} lens",
            miss_ptrs.len(),
            miss_sync_lens.len()
        ));
    }
    let mut off = 0usize;
    while off < miss_ptrs.len() {
        let end = (off + 16).min(miss_ptrs.len());
        let mut args: Vec<RemoteArg> = miss_ptrs[off..end]
            .iter()
            .zip(&miss_sync_lens[off..end])
            .map(|(&p, &len)| RemoteArg {
                buf: RemoteBuf {
                    pv: p as *mut c_void,
                    n_len: len,
                },
            })
            .collect();
        rpc.invoke(dsp_handle, 6, args.len() as u32, 0, &mut args)?;
        off = end;
    }
    Ok(())
}

/// Names of the DSP's `Q4T_*` trunk step timers, in order.
const Q4_TRUNK_STEPS: [&str; 16] = [
    "hc_norm", "hc_down", "hc_up", "hc_mix", "qkv", "beta", "conv", "deltanet", "ssm_out", "attn_qkv", "attn",
    "attn_out", "inject", "router", "topk", "shexp",
];

/// Hexagon's 19.2 MHz `utimer` ticks to nanoseconds.
pub(crate) fn utimer_ns(ticks: u64) -> u64 {
    ticks * 10_000 / 192
}

#[inline]
fn pack_step_expert_dtypes(items: &[StepExpertItem]) -> u32 {
    debug_assert!(items.len() <= 16);
    let mut packed = 0u32;
    for (i, item) in items.iter().enumerate() {
        let dt = item
            .dtype
            .expect("mixed .aegon step item must carry ExpertDType");
        debug_assert!(dt != ExpertDType::Q4G32);
        packed |= (dt.fmt_id() as u32) << (2 * i);
    }
    packed
}

#[inline]
fn zero_hvx_tail_addr(dst_addr: usize, payload_bytes: usize, slot_stride: usize) {
    let tail_end = (payload_bytes + 128).min(slot_stride);
    if payload_bytes < tail_end {
        unsafe {
            let dst = std::slice::from_raw_parts_mut(dst_addr as *mut u8, slot_stride);
            dst[payload_bytes..tail_end].fill(0);
        }
    }
}

fn run_direct_miss_jobs(
    pool: &PrefetchPool,
    jobs: &[MissJob<'_>],
    stripe: ExpertStripeSpec,
    default_slot_stride: usize,
) -> Result<(), String> {
    let mut reqs = Vec::with_capacity(jobs.len());
    for job in jobs {
        if let MissSrc::AegonDirect {
            file,
            offset,
            payload_len,
            padded_len,
        } = &job.src
        {
            let stride = if job.slot_stride > 0 {
                job.slot_stride
            } else {
                default_slot_stride
            };
            validate_slot_payload_fits(*payload_len, stride, "direct demand miss")?;
            reqs.push(DirectReadReq {
                file: file.clone(),
                offset: *offset,
                payload_len: *payload_len,
                padded_len: *padded_len,
                dst: job.dst_addr as *mut u8,
                dst_cap: stride,
            });
        }
    }
    if !reqs.is_empty() {
        unsafe { pool.read_demand_batch(reqs) }
            .map_err(|e| format!("Hexagon direct demand miss read failed: {e}"))?;
        for job in jobs {
            if let MissSrc::AegonDirect { payload_len, .. } = &job.src {
                let stride = if job.slot_stride > 0 {
                    job.slot_stride
                } else {
                    default_slot_stride
                };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, stride)
                };
                stripe_expert_slot_in_place(dst, stripe);
                zero_hvx_tail_addr(job.dst_addr, *payload_len, stride);
            }
        }
    }
    Ok(())
}

fn run_direct_miss_jobs_opt(
    pool: &PrefetchPool,
    jobs: &[Option<MissJob<'_>>],
    stripe: ExpertStripeSpec,
    default_slot_stride: usize,
) -> Result<(), String> {
    let mut reqs = Vec::with_capacity(jobs.len());
    for job in jobs.iter().flatten() {
        if let MissSrc::AegonDirect {
            file,
            offset,
            payload_len,
            padded_len,
        } = &job.src
        {
            let stride = if job.slot_stride > 0 {
                job.slot_stride
            } else {
                default_slot_stride
            };
            validate_slot_payload_fits(*payload_len, stride, "direct batch miss")?;
            reqs.push(DirectReadReq {
                file: file.clone(),
                offset: *offset,
                payload_len: *payload_len,
                padded_len: *padded_len,
                dst: job.dst_addr as *mut u8,
                dst_cap: stride,
            });
        }
    }
    if !reqs.is_empty() {
        unsafe { pool.read_demand_batch(reqs) }
            .map_err(|e| format!("Hexagon direct batch miss read failed: {e}"))?;
        for job in jobs.iter().flatten() {
            if let MissSrc::AegonDirect { payload_len, .. } = &job.src {
                let stride = if job.slot_stride > 0 {
                    job.slot_stride
                } else {
                    default_slot_stride
                };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, stride)
                };
                stripe_expert_slot_in_place(dst, stripe);
                zero_hvx_tail_addr(job.dst_addr, *payload_len, stride);
            }
        }
    }
    Ok(())
}

#[inline]
fn pack_group_n_toks(n_toks: u32, dtype: ExpertDType) -> u32 {
    debug_assert!(n_toks <= Q4_PREFILL_MAX_B as u32);
    debug_assert!(dtype != ExpertDType::Q4G32);
    (n_toks & 0x3FFF_FFFF) | ((dtype.fmt_id() as u32) << 30)
}

#[inline]
fn encode_group_n_toks(en: &ExpertNames, eid: u32, n_toks: u32) -> u32 {
    if en.is_aegon_mixed() {
        let dt = en
            .expert_dtype(eid)
            .expect("mixed .aegon layer expert must have ExpertDType");
        pack_group_n_toks(n_toks, dt)
    } else {
        n_toks
    }
}

pub(crate) fn build_moe_step_desc(
    en: &ExpertNames,
    hs: usize,
    hc: usize,
    inter: usize,
    total_top_k: usize,
    items: &[StepExpertItem],
) -> Qwen4MoeStepDesc {
    debug_assert!(items.len() <= 16);
    let (gate_bytes, up_bytes, gate_is_q4k, up_is_q4k, down_is_q4k) = if en.is_aegon_mixed() {
        (
            0u32,
            0u32,
            Q4_EXP_MODE_AEGON_MIXED,
            pack_step_expert_dtypes(items),
            0u32,
        )
    } else if let Some(dt) = en.aegon_homogeneous_dtype() {
        let mode_tag = match dt {
            ExpertDType::Q2G32 => Q4_EXP_MODE_AEGON_Q2G32,
            ExpertDType::Q2G64 => Q4_EXP_MODE_AEGON_Q2G64,
            ExpertDType::Q3G32 => Q4_EXP_MODE_AEGON_Q3G32,
            ExpertDType::Q4G32 => unreachable!("Q4_G32 rejected at model load"),
        };
        (en.gate_bytes as u32, en.up_bytes as u32, mode_tag, 0u32, 0u32)
    } else {
        (
            en.gate_bytes as u32,
            en.up_bytes as u32,
            en.gate_is_q4k as u32,
            en.up_is_q4k as u32,
            en.down_is_q4k as u32,
        )
    };
    let mut s = Qwen4MoeStepDesc {
        top_k: items.len() as u32,
        hs: hs as u32,
        hc: hc as u32,
        inter: inter as u32,
        gate_bytes,
        up_bytes,
        gate_is_q4k,
        up_is_q4k,
        down_is_q4k,
        has_next_layer: 0,
        return_h_streams: 0,
        exps_had_log2: en.exps_had_log2,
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

pub(crate) fn build_prefill_moe_desc(
    en: &ExpertNames,
    batch: usize,
    hs: usize,
    hc: usize,
    inter: usize,
    top_k: usize,
    n_groups: usize,
    base_flags: u32,
) -> Qwen4PrefillDesc {
    let (dtype_flag, gate_bytes, up_bytes) = if en.is_aegon_mixed() {
        (Q4P_FLAG_MIXED_DTYPE, 0u32, 0u32)
    } else if let Some(dt) = en.aegon_homogeneous_dtype() {
        let flag = match dt {
            ExpertDType::Q2G32 => 0u32,
            ExpertDType::Q2G64 => Q4P_FLAG_IS_G64,
            ExpertDType::Q3G32 => Q4P_FLAG_IS_Q3G32,
            ExpertDType::Q4G32 => unreachable!("Q4_G32 rejected at model load"),
        };
        (flag, en.gate_bytes as u32, en.up_bytes as u32)
    } else {
        (0u32, en.gate_bytes as u32, en.up_bytes as u32)
    };
    Qwen4PrefillDesc {
        op_code: 1,
        batch: batch as u32,
        flags: base_flags | dtype_flag,
        hs: hs as u32,
        hc: hc as u32,
        inter: inter as u32,
        gate_bytes,
        up_bytes,
        n_groups: n_groups as u32,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        snap_conv_off: 0,
        snap_s_off: 0,
        exps_had_log2: en.exps_had_log2,
        top_k: top_k as u32,
        layer: Qwen4LayerDesc::default(),
    }
}

#[inline]
fn run_miss_chunk(
    slice: &[MissJob<'_>],
    en: &ExpertNames,
    default_slot_stride: usize,
) -> Result<(), String> {
    let g_len = en.gate_bytes;
    let u_len = en.up_bytes;
    let d_len = en.down_bytes;
    let u_off = g_len;
    let d_off = u_off + u_len;
    let stripe = en.stripe_spec();

    // Bit i: was the i-th expert already in the file cache before we asked for it?
    let mut ram = 0u32;
    if moe_prof::on() {
        for (i, job) in slice.iter().enumerate() {
            if let MissSrc::Aegon(blob) = &job.src {
                ram |= (moe_prof::in_ram(blob.as_ptr(), blob.len()) as u32) << i;
            }
        }
    }
    for job in slice {
        match job.src {
            MissSrc::Aegon(blob) => madvise_willneed(blob.as_ptr(), blob.len()),
            MissSrc::AegonDirect { .. } => {}
            MissSrc::Gguf { gate, up, down } => {
                let gl = if g_len > 0 { gate.len().min(g_len) } else { gate.len() };
                let ul = if u_len > 0 { up.len().min(u_len) } else { up.len() };
                let dl = if d_len > 0 { down.len().min(d_len) } else { down.len() };
                madvise_willneed(gate.as_ptr(), gl);
                madvise_willneed(up.as_ptr(), ul);
                madvise_willneed(down.as_ptr(), dl);
            }
        }
    }
    for job in slice {
        let stride = if job.slot_stride > 0 {
            job.slot_stride
        } else {
            default_slot_stride
        };
        let dst = unsafe { std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, stride) };
        match job.src {
            MissSrc::Aegon(blob) => {
                let tot = blob.len();
                validate_slot_payload_fits(tot, stride, "mmap demand miss")?;
                let tail_end = (tot + 128).min(stride);
                let t = moe_prof::start();
                dst[0..tot].copy_from_slice(blob);
                stripe_expert_slot_in_place(dst, stripe);
                dst[tot..tail_end].fill(0);
                if let Some(t) = t {
                    if ram & 1 == 1 { &moe_prof::DEMAND_RAM } else { &moe_prof::DEMAND_FLASH }.add(t);
                    ram >>= 1;
                }
            }
            MissSrc::AegonDirect { .. } => {}
            MissSrc::Gguf { gate, up, down } => {
                let gl = if g_len > 0 { gate.len().min(g_len) } else { gate.len() };
                let ul = if u_len > 0 { up.len().min(u_len) } else { up.len() };
                let dl = if d_len > 0 { down.len().min(d_len) } else { down.len() };
                let eg = if g_len > 0 { g_len } else { gl };
                let eu = if u_len > 0 { u_len } else { ul };
                let ed = if d_len > 0 { d_len } else { dl };
                let u_o = if g_len > 0 { u_off } else { eg };
                let d_o = if g_len > 0 { d_off } else { eg + eu };
                let tot = d_o + ed;
                validate_slot_payload_fits(tot, stride, "gguf demand miss")?;
                let tail_end = (tot + 128).min(stride);
                dst[0..gl].copy_from_slice(&gate[..gl]);
                if gl < eg { dst[gl..eg].fill(0); }
                dst[u_o..u_o + ul].copy_from_slice(&up[..ul]);
                if ul < eu { dst[u_o + ul..u_o + eu].fill(0); }
                dst[d_o..d_o + dl].copy_from_slice(&down[..dl]);
                if dl < ed { dst[d_o + dl..d_o + ed].fill(0); }
                stripe_expert_slot_in_place(dst, stripe);
                dst[tot..tail_end].fill(0);
            }
        }
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn run_miss_jobs(jobs: &[MissJob<'_>], en: &ExpertNames, slot_stride: usize) {
    run_miss_jobs_dio(jobs, en, slot_stride, None)
        .expect("run_miss_jobs failed");
}

pub(crate) fn run_miss_jobs_dio(
    jobs: &[MissJob<'_>],
    en: &ExpertNames,
    slot_stride: usize,
    dio_pool: Option<&PrefetchPool>,
) -> Result<(), String> {
    let n_misses = jobs.len();
    if n_misses == 0 {
        return Ok(());
    }
    let direct_cnt = jobs
        .iter()
        .filter(|j| matches!(j.src, MissSrc::AegonDirect { .. }))
        .count();
    let non_direct_cnt = n_misses - direct_cnt;
    if direct_cnt > 0 {
        let Some(pool) = dio_pool else {
            return Err("AegonDirect miss job requires an active DirectIO PrefetchPool".into());
        };
        run_direct_miss_jobs(pool, jobs, en.stripe_spec(), slot_stride)?;
        if non_direct_cnt == 0 {
            return Ok(());
        }
    }
    if non_direct_cnt >= 2 {
        let n_thr = non_direct_cnt.min(4);
        let chunk = (n_misses + n_thr - 1) / n_thr;
        std::thread::scope(|s| -> Result<(), String> {
            let mut chunks = jobs.chunks(chunk);
            let first = chunks.next().unwrap();
            let handles: Vec<_> = chunks
                .map(|slice| s.spawn(move || run_miss_chunk(slice, en, slot_stride)))
                .collect();
            let mut res = run_miss_chunk(first, en, slot_stride);
            for h in handles {
                let r = h
                    .join()
                    .map_err(|_| "miss loader worker thread panicked".to_string())?;
                if res.is_ok() {
                    res = r;
                }
            }
            res
        })?;
    } else {
        run_miss_chunk(jobs, en, slot_stride)?;
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn run_miss_jobs_in_scope<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [MissJob<'a>],
    en: &'a ExpertNames,
    slot_stride: usize,
) {
    run_miss_jobs_in_scope_dio(s, jobs, en, slot_stride, None)
        .expect("run_miss_jobs_in_scope failed");
}

pub(crate) fn run_miss_jobs_in_scope_dio<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [MissJob<'a>],
    en: &'a ExpertNames,
    slot_stride: usize,
    dio_pool: Option<&PrefetchPool>,
) -> Result<(), String> {
    let n_misses = jobs.len();
    if n_misses == 0 {
        return Ok(());
    }
    let direct_cnt = jobs
        .iter()
        .filter(|j| matches!(j.src, MissSrc::AegonDirect { .. }))
        .count();
    let non_direct_cnt = n_misses - direct_cnt;
    if direct_cnt > 0 {
        let Some(pool) = dio_pool else {
            return Err("AegonDirect miss job requires an active DirectIO PrefetchPool".into());
        };
        run_direct_miss_jobs(pool, jobs, en.stripe_spec(), slot_stride)?;
        if non_direct_cnt == 0 {
            return Ok(());
        }
    }
    if non_direct_cnt >= 2 {
        let n_thr = non_direct_cnt.min(4);
        let chunk = (n_misses + n_thr - 1) / n_thr;
        let mut chunks = jobs.chunks(chunk);
        let first = chunks.next().unwrap();
        let handles: Vec<_> = chunks
            .map(|slice| s.spawn(move || run_miss_chunk(slice, en, slot_stride)))
            .collect();
        let mut res = run_miss_chunk(first, en, slot_stride);
        for h in handles {
            let r = h
                .join()
                .map_err(|_| "miss loader worker thread panicked".to_string())?;
            if res.is_ok() {
                res = r;
            }
        }
        res?;
    } else {
        run_miss_chunk(jobs, en, slot_stride)?;
    }
    Ok(())
}

fn run_miss_chunk_opt(
    slice: &[Option<MissJob<'_>>],
    en: &ExpertNames,
    default_slot_stride: usize,
) -> Result<(), String> {
    let g_len = en.gate_bytes;
    let u_len = en.up_bytes;
    let d_len = en.down_bytes;
    let u_off = g_len;
    let d_off = u_off + u_len;
    let stripe = en.stripe_spec();

    for job in slice.iter().flatten() {
        match job.src {
            MissSrc::Aegon(blob) => madvise_willneed(blob.as_ptr(), blob.len()),
            MissSrc::AegonDirect { .. } => {}
            MissSrc::Gguf { gate, up, down } => {
                let gl = if g_len > 0 { gate.len().min(g_len) } else { gate.len() };
                let ul = if u_len > 0 { up.len().min(u_len) } else { up.len() };
                let dl = if d_len > 0 { down.len().min(d_len) } else { down.len() };
                madvise_willneed(gate.as_ptr(), gl);
                madvise_willneed(up.as_ptr(), ul);
                madvise_willneed(down.as_ptr(), dl);
            }
        }
    }
    for job in slice.iter().flatten() {
        let stride = if job.slot_stride > 0 {
            job.slot_stride
        } else {
            default_slot_stride
        };
        let dst = unsafe { std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, stride) };
        match job.src {
            MissSrc::Aegon(blob) => {
                let tot = blob.len();
                validate_slot_payload_fits(tot, stride, "mmap batch miss")?;
                let tail_end = (tot + 128).min(stride);
                dst[0..tot].copy_from_slice(blob);
                stripe_expert_slot_in_place(dst, stripe);
                dst[tot..tail_end].fill(0);
            }
            MissSrc::AegonDirect { .. } => {}
            MissSrc::Gguf { gate, up, down } => {
                let gl = if g_len > 0 { gate.len().min(g_len) } else { gate.len() };
                let ul = if u_len > 0 { up.len().min(u_len) } else { up.len() };
                let dl = if d_len > 0 { down.len().min(d_len) } else { down.len() };
                let eg = if g_len > 0 { g_len } else { gl };
                let eu = if u_len > 0 { u_len } else { ul };
                let ed = if d_len > 0 { d_len } else { dl };
                let u_o = if g_len > 0 { u_off } else { eg };
                let d_o = if g_len > 0 { d_off } else { eg + eu };
                let tot = d_o + ed;
                validate_slot_payload_fits(tot, stride, "gguf batch miss")?;
                let tail_end = (tot + 128).min(stride);
                dst[0..gl].copy_from_slice(&gate[..gl]);
                if gl < eg { dst[gl..eg].fill(0); }
                dst[u_o..u_o + ul].copy_from_slice(&up[..ul]);
                if ul < eu { dst[u_o + ul..u_o + eu].fill(0); }
                dst[d_o..d_o + dl].copy_from_slice(&down[..dl]);
                if dl < ed { dst[d_o + dl..d_o + ed].fill(0); }
                stripe_expert_slot_in_place(dst, stripe);
                dst[tot..tail_end].fill(0);
            }
        }
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn run_miss_jobs_opt(jobs: &[Option<MissJob<'_>>], en: &ExpertNames, slot_stride: usize) {
    run_miss_jobs_opt_dio(jobs, en, slot_stride, None)
        .expect("run_miss_jobs_opt failed");
}

pub(crate) fn run_miss_jobs_opt_dio(
    jobs: &[Option<MissJob<'_>>],
    en: &ExpertNames,
    slot_stride: usize,
    dio_pool: Option<&PrefetchPool>,
) -> Result<(), String> {
    let active = jobs.iter().filter(|j| j.is_some()).count();
    if active == 0 {
        return Ok(());
    }
    let direct_cnt = jobs
        .iter()
        .flatten()
        .filter(|j| matches!(j.src, MissSrc::AegonDirect { .. }))
        .count();
    let non_direct_cnt = active - direct_cnt;
    if direct_cnt > 0 {
        let Some(pool) = dio_pool else {
            return Err("AegonDirect batch miss job requires an active DirectIO PrefetchPool".into());
        };
        run_direct_miss_jobs_opt(pool, jobs, en.stripe_spec(), slot_stride)?;
        if non_direct_cnt == 0 {
            return Ok(());
        }
    }
    if non_direct_cnt >= 2 {
        let n_thr = non_direct_cnt.min(4);
        let chunk = (jobs.len() + n_thr - 1) / n_thr;
        std::thread::scope(|s| -> Result<(), String> {
            let mut chunks = jobs.chunks(chunk);
            let first = chunks.next().unwrap();
            let handles: Vec<_> = chunks
                .map(|slice| s.spawn(move || run_miss_chunk_opt(slice, en, slot_stride)))
                .collect();
            let mut res = run_miss_chunk_opt(first, en, slot_stride);
            for h in handles {
                let r = h
                    .join()
                    .map_err(|_| "batch miss loader worker thread panicked".to_string())?;
                if res.is_ok() {
                    res = r;
                }
            }
            res
        })?;
    } else {
        run_miss_chunk_opt(jobs, en, slot_stride)?;
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn run_miss_jobs_opt_in_scope<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [Option<MissJob<'a>>],
    en: &'a ExpertNames,
    slot_stride: usize,
) {
    run_miss_jobs_opt_in_scope_dio(s, jobs, en, slot_stride, None)
        .expect("run_miss_jobs_opt_in_scope failed");
}

pub(crate) fn run_miss_jobs_opt_in_scope_dio<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [Option<MissJob<'a>>],
    en: &'a ExpertNames,
    slot_stride: usize,
    dio_pool: Option<&PrefetchPool>,
) -> Result<(), String> {
    let active = jobs.iter().filter(|j| j.is_some()).count();
    if active == 0 {
        return Ok(());
    }
    let direct_cnt = jobs
        .iter()
        .flatten()
        .filter(|j| matches!(j.src, MissSrc::AegonDirect { .. }))
        .count();
    let non_direct_cnt = active - direct_cnt;
    if direct_cnt > 0 {
        let Some(pool) = dio_pool else {
            return Err("AegonDirect batch miss job requires an active DirectIO PrefetchPool".into());
        };
        run_direct_miss_jobs_opt(pool, jobs, en.stripe_spec(), slot_stride)?;
        if non_direct_cnt == 0 {
            return Ok(());
        }
    }
    if non_direct_cnt >= 2 {
        let n_thr = non_direct_cnt.min(4);
        let chunk = (jobs.len() + n_thr - 1) / n_thr;
        let mut chunks = jobs.chunks(chunk);
        let first = chunks.next().unwrap();
        let handles: Vec<_> = chunks
            .map(|slice| s.spawn(move || run_miss_chunk_opt(slice, en, slot_stride)))
            .collect();
        let mut res = run_miss_chunk_opt(first, en, slot_stride);
        for h in handles {
            let r = h
                .join()
                .map_err(|_| "batch miss loader worker thread panicked".to_string())?;
            if res.is_ok() {
                res = r;
            }
        }
        res?;
    } else {
        run_miss_chunk_opt(jobs, en, slot_stride)?;
    }
    Ok(())
}

/// Predict up to `max_candidates` unique `L+1` expert IDs for a batch of `B` residual hidden
/// states (`mixed_in_b: [B * hs]`), prioritizing experts shared across multiple tokens in the batch.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn predict_batch_lookahead_experts(
    mixed_in_b: &[f32],
    batch: usize,
    hs: usize,
    router: &RouterI8,
    num_experts: usize,
    top_k: usize,
    max_candidates: usize,
    out_candidates: &mut Vec<u32>,
    scratch: &mut Vec<i16>,
) {
    out_candidates.clear();
    if batch == 0 || hs == 0 || num_experts == 0 || top_k == 0 || max_candidates == 0 {
        return;
    }
    let k = top_k.min(16).min(num_experts);
    let mut tok_top = [0u32; 16];
    let mut tok_scores = [0.0f32; 16];

    if batch == 1 {
        let n = router.predict(
            &mixed_in_b[..hs],
            &mut tok_top[..k],
            Some(&mut tok_scores[..k]),
            scratch,
        );
        out_candidates.extend_from_slice(&tok_top[..n.min(max_candidates)]);
        return;
    }

    let mut votes: Vec<(u32, f32)> = vec![(0u32, f32::NEG_INFINITY); num_experts];
    let mut seen: Vec<u32> = Vec::with_capacity(batch * k);
    for t in 0..batch {
        let n = router.predict(
            &mixed_in_b[t * hs..(t + 1) * hs],
            &mut tok_top[..k],
            Some(&mut tok_scores[..k]),
            scratch,
        );
        for i in 0..n {
            let eid = tok_top[i];
            let sc = tok_scores[i];
            let entry = &mut votes[eid as usize];
            if entry.0 == 0 {
                seen.push(eid);
            }
            entry.0 += 1;
            if sc > entry.1 {
                entry.1 = sc;
            }
        }
    }
    seen.sort_unstable_by(|&a, &b| {
        let va = votes[a as usize];
        let vb = votes[b as usize];
        vb.0.cmp(&va.0)
            .then_with(|| vb.1.total_cmp(&va.1))
            .then_with(|| a.cmp(&b))
    });
    let take = seen.len().min(max_candidates);
    out_candidates.extend_from_slice(&seen[..take]);
}

/// Predict up to `max_candidates` unique `(eid, softmax_prob)` `L+1` experts for a batch of `B`
/// residual hidden states using full-vocabulary softmax probabilities from [`RouterI8::predict_with_probs`].
#[allow(clippy::too_many_arguments)]
fn predict_batch_lookahead_with_probs(
    mixed_in_b: &[f32],
    batch: usize,
    hs: usize,
    router: &RouterI8,
    num_experts: usize,
    top_k: usize,
    max_candidates: usize,
    out_candidates: &mut Vec<(u32, f32)>,
    scratch: &mut Vec<i16>,
) {
    out_candidates.clear();
    if batch == 0 || hs == 0 || num_experts == 0 || top_k == 0 || max_candidates == 0 {
        return;
    }
    let k = top_k.min(16).min(num_experts);
    let mut tok_top = [0u32; 16];
    let mut tok_probs = [0.0f32; 16];

    if batch == 1 {
        let n = router.predict_with_probs(
            &mixed_in_b[..hs],
            &mut tok_top[..k],
            &mut tok_probs[..k],
            scratch,
        );
        let take = n.min(max_candidates);
        for i in 0..take {
            out_candidates.push((tok_top[i], tok_probs[i]));
        }
        return;
    }

    let mut votes: Vec<(u32, f32)> = vec![(0u32, 0.0f32); num_experts];
    let mut seen: Vec<u32> = Vec::with_capacity(batch * k);
    for t in 0..batch {
        let n = router.predict_with_probs(
            &mixed_in_b[t * hs..(t + 1) * hs],
            &mut tok_top[..k],
            &mut tok_probs[..k],
            scratch,
        );
        for i in 0..n {
            let eid = tok_top[i];
            let p = tok_probs[i];
            let entry = &mut votes[eid as usize];
            if entry.0 == 0 {
                seen.push(eid);
            }
            entry.0 += 1;
            if p > entry.1 {
                entry.1 = p;
            }
        }
    }
    seen.sort_unstable_by(|&a, &b| {
        let va = votes[a as usize];
        let vb = votes[b as usize];
        vb.0.cmp(&va.0)
            .then_with(|| vb.1.total_cmp(&va.1))
            .then_with(|| a.cmp(&b))
    });
    let take = seen.len().min(max_candidates);
    for &eid in &seen[..take] {
        out_candidates.push((eid, votes[eid as usize].1));
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ExpertSlotStorage {
    #[allow(dead_code)]
    pub(crate) slab_idx: usize,
    #[allow(dead_code)]
    pub(crate) offset: usize,
    /// Aligned byte capacity of this slot (equals the class stride in two-pool mode).
    pub(crate) stride: usize,
    pub(crate) ptr: *mut u8,
    pub(crate) dsp_va: u32,
}

unsafe impl Send for ExpertSlotStorage {}
unsafe impl Sync for ExpertSlotStorage {}

/// Pure-Rust Hexagon MoE cache engine combining `aegon_core::moe_cache::ExpertCachePolicy`
/// (single-pool or two-size-class TinyLFU-SLRU) + `aegon_core::moe_prefetch::PrefetchPool` +
/// per-slot Hexagon FastRPC cache-coherence tracking (`needs_dsp_sync`). Decoupled from `FastRpc`
/// for full host testing.
pub(crate) struct HexagonCacheEngine {
    pub(crate) cache: ExpertCachePolicy,
    direct_file: Option<DirectExpertFile>,
    ram_tier: Option<Arc<MoeRamTier>>,
    dtype_record_bytes: [usize; 4],
    layer_expert_dtypes: Vec<Option<Vec<ExpertDType>>>,
    layer_payload_bytes: Vec<usize>,
    pub(crate) prefetch_pool: PrefetchPool,
    /// Nominal slot stride (exact stride in single-pool mode; max class stride in two-pool mode).
    /// All per-slot operations use `storage[slot].stride` so small-class slots are never overrun.
    pub(crate) slot_stride: usize,
    /// `true` whenever ARM64 (or background `PrefetchPool`) wrote new bytes into `slot`
    /// that have not yet been passed in `miss_ptrs` to FastRPC for CDSP L2 invalidation.
    pub(crate) needs_dsp_sync: Vec<bool>,
    /// Active `(slot, payload_bytes, target_layer, eid, stripe)` currently in `SlotState::Prefetching`.
    inflight_slots: Vec<(usize, usize, usize, u32, ExpertStripeSpec)>,
    gate: PrefetchGate,
    les_stats: PrefetchLesStats,
    last_la_submit: Option<(usize, std::time::Instant)>,
    pub(crate) grouped_plan: GroupedPlan,
    pub(crate) assignments_buf: Vec<ExpertAssignment>,
}

impl HexagonCacheEngine {
    pub(crate) fn new(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacity: usize,
        slot_stride: usize,
        prefetch_workers: usize,
    ) -> Self {
        Self::new_with_tiers(
            num_layers,
            num_experts,
            top_k,
            capacity,
            slot_stride,
            prefetch_workers,
            None,
            None,
            vec![slot_stride; num_layers],
        )
    }

    #[cfg(test)]
    fn new_with_direct(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacity: usize,
        slot_stride: usize,
        prefetch_workers: usize,
        direct_file: Option<DirectExpertFile>,
    ) -> Self {
        Self::new_with_tiers(
            num_layers,
            num_experts,
            top_k,
            capacity,
            slot_stride,
            prefetch_workers,
            direct_file,
            None,
            vec![slot_stride; num_layers],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_tiers(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacity: usize,
        slot_stride: usize,
        prefetch_workers: usize,
        direct_file: Option<DirectExpertFile>,
        ram_tier: Option<Arc<MoeRamTier>>,
        layer_payload_bytes: Vec<usize>,
    ) -> Self {
        let cfg = ExpertCacheConfig::new(num_layers, num_experts, top_k, capacity);
        let prefetch_pool = if direct_file.is_some() {
            // Single dedicated big-core I/O thread for aligned O_DIRECT reads (demand + prefetch).
            PrefetchPool::new_direct(capacity)
        } else {
            PrefetchPool::new(capacity, prefetch_workers)
        };
        Self {
            cache: ExpertCachePolicy::Single(ExpertCache::new(cfg)),
            direct_file,
            ram_tier,
            dtype_record_bytes: [0; 4],
            layer_expert_dtypes: vec![None; num_layers],
            layer_payload_bytes,
            prefetch_pool,
            slot_stride,
            needs_dsp_sync: vec![false; capacity],
            inflight_slots: Vec::with_capacity(64),
            gate: PrefetchGate::from_env(),
            les_stats: PrefetchLesStats::default(),
            last_la_submit: None,
            grouped_plan: GroupedPlan::with_capacity(num_experts, Q4_PREFILL_MAX_B * top_k),
            assignments_buf: Vec::with_capacity(Q4_PREFILL_MAX_B * top_k),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_two_pool(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacities: [usize; 2],
        key_classes: Vec<u8>,
        max_slot_stride: usize,
        prefetch_workers: usize,
        direct_file: Option<DirectExpertFile>,
        ram_tier: Option<Arc<MoeRamTier>>,
        layer_payload_bytes: Vec<usize>,
    ) -> Self {
        let total_cap = capacities[0].saturating_add(capacities[1]);
        let prefetch_pool = if direct_file.is_some() {
            PrefetchPool::new_direct(total_cap)
        } else {
            PrefetchPool::new(total_cap, prefetch_workers)
        };
        let tp = TwoPoolExpertCache::new(
            num_layers,
            num_experts,
            top_k,
            capacities,
            key_classes,
            Q4_PREFILL_MAX_B * top_k,
        );
        Self {
            cache: ExpertCachePolicy::TwoPool(tp),
            direct_file,
            ram_tier,
            dtype_record_bytes: [0; 4],
            layer_expert_dtypes: vec![None; num_layers],
            layer_payload_bytes,
            prefetch_pool,
            slot_stride: max_slot_stride,
            needs_dsp_sync: vec![false; total_cap],
            inflight_slots: Vec::with_capacity(64),
            gate: PrefetchGate::from_env(),
            les_stats: PrefetchLesStats::default(),
            last_la_submit: None,
            grouped_plan: GroupedPlan::with_capacity(num_experts, Q4_PREFILL_MAX_B * top_k),
            assignments_buf: Vec::with_capacity(Q4_PREFILL_MAX_B * top_k),
        }
    }

    #[inline]
    fn payload_len_for_key(&self, key: ExpertKey) -> usize {
        let l = key.layer as usize;
        if let Some(Some(dts)) = self.layer_expert_dtypes.get(l)
            && let Some(&dt) = dts.get(key.expert as usize)
        {
            return self.dtype_record_bytes[dt.fmt_id() as usize];
        }
        self.layer_payload_bytes
            .get(l)
            .copied()
            .unwrap_or(self.slot_stride)
    }

    #[inline]
    pub(crate) fn set_mixed_expert_payloads(
        &mut self,
        hs: usize,
        inter: usize,
        expert_names: &[ExpertNames],
    ) {
        self.set_mixed_expert_payloads_offset(hs, inter, 0, expert_names.len(), expert_names);
    }

    /// Variant of [`Self::set_mixed_expert_payloads`] for models whose MoE layers start at
    /// `first_moe_layer > 0` (e.g. MiniCPM5-15B with dense layer 0 and MoE layers `1..28`).
    #[inline]
    pub(crate) fn set_mixed_expert_payloads_offset(
        &mut self,
        hs: usize,
        inter: usize,
        first_moe_layer: usize,
        num_layers: usize,
        expert_names: &[ExpertNames],
    ) {
        self.dtype_record_bytes = [
            ExpertDType::Q2G64.record_bytes(hs, inter),
            ExpertDType::Q2G32.record_bytes(hs, inter),
            ExpertDType::Q3G32.record_bytes(hs, inter),
            ExpertDType::Q4G32.record_bytes(hs, inter),
        ];
        self.layer_expert_dtypes = vec![None; num_layers];
        for (rel, en) in expert_names.iter().enumerate() {
            let l = first_moe_layer + rel;
            if l < num_layers {
                self.layer_expert_dtypes[l] = en.aegon_mixed_dtypes.clone();
            }
        }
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

    /// Resolve a T1 miss batch against T2 (two-pass: T2-present keys first via atomic
    /// swap/take_into so demoting T2-miss victims can never self-evict a sibling T2 hit!).
    /// Marks `filled[i] = true` for every `(i, slot, new_key)` satisfied from T2 (already copied
    /// into `storage[slot].ptr` with 128-byte HVX tail zeroed).
    fn resolve_misses_against_t2(
        &self,
        storage: &[ExpertSlotStorage],
        layer: usize,
        default_payload_bytes: usize,
        misses: &[(usize, usize, u32)], // (caller_idx, slot, eid)
        evictions: &[EvictedSlot],
        filled: &mut [bool],
    ) {
        let Some(ref t2) = self.ram_tier else {
            return;
        };
        let find_ev = |slot: usize| evictions.iter().copied().find(|ev| ev.slot == slot);
        let len_for_new = |key: ExpertKey| -> usize {
            if let Some(Some(dts)) = self.layer_expert_dtypes.get(key.layer as usize)
                && let Some(&dt) = dts.get(key.expert as usize)
            {
                return self.dtype_record_bytes[dt.fmt_id() as usize];
            }
            default_payload_bytes
        };

        // Pass A: satisfy all keys currently in T2 first (zero T2 evictions / frees T2 slots).
        for &(ci, slot, eid) in misses {
            let new_key = ExpertKey::new(layer, eid);
            if !t2.contains(new_key) {
                continue;
            }
            let new_len = len_for_new(new_key);
            let slot_stride = storage[slot].stride;
            debug_assert!(new_len <= slot_stride, "T2 promote new_len {new_len} > slot stride {slot_stride}");
            if new_len > slot_stride {
                continue;
            }
            let slot_buf = unsafe { std::slice::from_raw_parts_mut(storage[slot].ptr, slot_stride) };
            let hit = if let Some(ev) = find_ev(slot) {
                let old_len = self.payload_len_for_key(ev.key);
                debug_assert!(old_len <= slot_stride, "T2 demote old_len {old_len} > slot stride {slot_stride}");
                if old_len > slot_stride {
                    try_promote_from_ram_tier(
                        Some(t2.as_ref()),
                        new_key,
                        &mut slot_buf[..new_len],
                        false,
                    )
                } else {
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
                }
            } else {
                try_promote_from_ram_tier(
                    Some(t2.as_ref()),
                    new_key,
                    &mut slot_buf[..new_len],
                    false,
                )
            };
            if hit {
                self.zero_hvx_tail(storage, slot, new_len);
                filled[ci] = true;
            }
        }

        // Pass B: remaining misses (demote any displaced T1 victim to T2; record T2 miss).
        for &(ci, slot, eid) in misses {
            if filled[ci] {
                continue;
            }
            let new_key = ExpertKey::new(layer, eid);
            let new_len = len_for_new(new_key);
            let slot_stride = storage[slot].stride;
            debug_assert!(new_len <= slot_stride, "T2 promote new_len {new_len} > slot stride {slot_stride}");
            if new_len > slot_stride {
                continue;
            }
            let slot_buf = unsafe { std::slice::from_raw_parts_mut(storage[slot].ptr, slot_stride) };
            let hit = if let Some(ev) = find_ev(slot) {
                let old_len = self.payload_len_for_key(ev.key);
                debug_assert!(old_len <= slot_stride, "T2 demote old_len {old_len} > slot stride {slot_stride}");
                if old_len > slot_stride {
                    try_promote_from_ram_tier(
                        Some(t2.as_ref()),
                        new_key,
                        &mut slot_buf[..new_len],
                        false,
                    )
                } else {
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
                }
            } else {
                try_promote_from_ram_tier(
                    Some(t2.as_ref()),
                    new_key,
                    &mut slot_buf[..new_len],
                    false,
                )
            };
            if hit {
                self.zero_hvx_tail(storage, slot, new_len);
                filled[ci] = true;
            }
        }
    }

    #[inline]
    pub(crate) fn direct_pool(&self) -> Option<&PrefetchPool> {
        self.direct_file.as_ref().map(|_| &self.prefetch_pool)
    }

    #[inline]
    fn direct_io_stats(&self) -> Option<(&'static str, DirectIoStatsSnapshot)> {
        self.direct_file
            .as_ref()
            .map(|df| (df.active_path_label(), df.stats()))
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    #[inline]
    pub(crate) fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    #[inline]
    fn zero_hvx_tail(&self, storage: &[ExpertSlotStorage], slot: usize, payload_bytes: usize) {
        let stride = storage[slot].stride;
        debug_assert!(
            payload_bytes <= stride,
            "zero_hvx_tail: payload_bytes {payload_bytes} > slot stride {stride}"
        );
        let dst = unsafe { std::slice::from_raw_parts_mut(storage[slot].ptr, stride) };
        let tail_end = (payload_bytes + 128).min(stride);
        if payload_bytes < tail_end {
            dst[payload_bytes..tail_end].fill(0);
        }
    }

    #[inline]
    fn finish_prefetched_slot(
        &self,
        storage: &[ExpertSlotStorage],
        slot: usize,
        payload_bytes: usize,
        stripe: ExpertStripeSpec,
    ) {
        let stride = storage[slot].stride;
        let dst = unsafe { std::slice::from_raw_parts_mut(storage[slot].ptr, stride) };
        stripe_expert_slot_in_place(dst, stripe);
        self.zero_hvx_tail(storage, slot, payload_bytes);
    }

    /// Non-blocking harvest of completed/failed background prefetches so finished slots
    /// immediately become `Ready` (preserving `prefetched_unused` for hit/waste stats and
    /// preserving `needs_dsp_sync[slot] = true` until first DSP execution!).
    pub(crate) fn reap_completed_prefetches(&mut self, storage: &[ExpertSlotStorage]) {
        let mut i = 0;
        while i < self.inflight_slots.len() {
            let (slot, payload_bytes, _, _, stripe) = self.inflight_slots[i];
            match self.prefetch_pool.try_ready(slot) {
                PrefetchStatus::InFlight => {
                    i += 1;
                }
                PrefetchStatus::Ready => {
                    self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                    self.cache.prefetch_complete(slot);
                    self.inflight_slots.swap_remove(i);
                }
                PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                    self.cache.prefetch_cancel(slot);
                    self.needs_dsp_sync[slot] = false;
                    self.inflight_slots.swap_remove(i);
                }
                PrefetchStatus::Idle => {
                    self.inflight_slots.swap_remove(i);
                }
            }
        }
    }

    /// LES Rule 1 (start-of-layer prefetch hygiene, **100% non-blocking**):
    /// - Updates the measured layer compute window EMA if we submitted prefetches for `layer`.
    /// - Cancels **queued** stale prefetches (`target_layer < layer`, or `target_layer == layer`
    ///   with `eid` not in `picked_eids`) so they do not clog the single UFS queue.
    /// - For experts `layer` **did** pick whose prefetch is still **queued** (not started), cancels
    ///   it immediately so `plan_single`/`plan_grouped` serves it as a prioritized demand read!
    /// - Reaps already-`Ready` slots into `SlotState::Ready` (0 wait) while preserving
    ///   `needs_dsp_sync[slot] = true` and future-layer (`target_layer > layer`) protections.
    /// - Never blocks on any `Running` prefetch!
    fn prepare_layer_prefetches(
        &mut self,
        storage: &[ExpertSlotStorage],
        layer: usize,
        picked_eids: &[u32],
    ) {
        if let Some((tgt, t0)) = self.last_la_submit
            && tgt == layer
        {
            self.gate.record_window_us(t0.elapsed().as_secs_f64() * 1e6);
            self.last_la_submit = None;
        }
        let mut i = 0usize;
        while i < self.inflight_slots.len() {
            let (slot, payload_bytes, target_layer, eid, stripe) = self.inflight_slots[i];
            if target_layer > layer {
                match self.prefetch_pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                        self.cache.prefetch_complete(slot);
                        self.inflight_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                        self.cache.prefetch_cancel(slot);
                        self.needs_dsp_sync[slot] = false;
                        self.inflight_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::Idle => {
                        self.inflight_slots.swap_remove(i);
                        continue;
                    }
                    PrefetchStatus::InFlight => {
                        i += 1;
                        continue;
                    }
                }
            }

            let is_picked = target_layer == layer && picked_eids.contains(&eid);
            if !is_picked {
                // Stale prediction: cancel if queued, reap if ready, NEVER block if Running!
                if self.prefetch_pool.cancel_slot(slot) {
                    self.cache.prefetch_cancel_queued(slot);
                    self.needs_dsp_sync[slot] = false;
                    self.les_stats.cancelled_stale += 1;
                    self.inflight_slots.swap_remove(i);
                    continue;
                }
                match self.prefetch_pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                        self.cache.prefetch_complete(slot);
                        self.inflight_slots.swap_remove(i);
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) => {
                        self.cache.prefetch_cancel(slot);
                        self.needs_dsp_sync[slot] = false;
                        self.inflight_slots.swap_remove(i);
                    }
                    PrefetchStatus::Idle => {
                        self.inflight_slots.swap_remove(i);
                    }
                    PrefetchStatus::InFlight => {
                        i += 1;
                    }
                }
            } else {
                // Needed by `layer`!
                match self.prefetch_pool.try_ready(slot) {
                    PrefetchStatus::Ready => {
                        self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                        self.cache.prefetch_complete(slot);
                        self.inflight_slots.swap_remove(i);
                    }
                    PrefetchStatus::InFlight => {
                        if self.prefetch_pool.cancel_slot(slot) {
                            // Still queued: cancel and let demand jump ahead!
                            self.cache.prefetch_cancel_queued(slot);
                            self.needs_dsp_sync[slot] = false;
                            self.les_stats.cancelled_for_demand += 1;
                            self.inflight_slots.swap_remove(i);
                        } else {
                            // Actively running right now: wait ONLY for this slot in await_pending_slot.
                            i += 1;
                        }
                    }
                    PrefetchStatus::Cancelled | PrefetchStatus::Failed(_) | PrefetchStatus::Idle => {
                        self.cache.prefetch_cancel_queued(slot);
                        self.needs_dsp_sync[slot] = false;
                        self.inflight_slots.swap_remove(i);
                    }
                }
            }
        }
    }

    /// Release remaining T1 and T2 prediction protections for `layer`.
    #[inline]
    fn retire_layer_predictions(&mut self, layer: usize) {
        let _ = self.cache.retire_predicted_for_layer(layer);
        if let Some(ref t2) = self.ram_tier {
            let _ = t2.retire_predicted_for_layer(layer);
        }
    }

    /// Wait/cancel all remaining in-flight prefetches cleanly per the `PrefetchPool` protocol.
    pub(crate) fn cancel_all_inflight(&mut self) {
        while let Some((slot, _, _, _, _)) = self.inflight_slots.pop() {
            let was_queued = self.prefetch_pool.cancel_slot(slot);
            if !was_queued {
                let _ = self.prefetch_pool.cancel_and_wait(slot);
                self.cache.prefetch_cancel(slot);
            } else {
                self.cache.prefetch_cancel_queued(slot);
                self.les_stats.cancelled_stale += 1;
            }
            self.needs_dsp_sync[slot] = false;
        }
        self.cache.retire_all_predicted();
        if let Some(ref t2) = self.ram_tier {
            t2.retire_all_predicted();
        }
        self.last_la_submit = None;
    }

    /// Wait ONLY for a demanded `PrefetchPending(slot)` and complete the handoff back to caller.
    /// Returns `true` if `slot` now holds valid weights (zero copy needed), or `false` if the
    /// prefetch failed/cancelled and the caller must populate `slot` synchronously.
    pub(crate) fn await_pending_slot_with_stripe(
        &mut self,
        storage: &[ExpertSlotStorage],
        slot: usize,
        payload_bytes: usize,
        stripe: ExpertStripeSpec,
    ) -> bool {
        let outcome = match self.prefetch_pool.try_ready(slot) {
            PrefetchStatus::Ready => PrefetchOutcome::Ready,
            PrefetchStatus::InFlight => {
                let t0 = std::time::Instant::now();
                let out = self.prefetch_pool.wait_slot(slot);
                let ns = t0.elapsed().as_nanos() as u64;
                self.les_stats.wait_ns += ns;
                self.les_stats.wait_events += 1;
                if moe_prof::on() {
                    moe_prof::WAIT_PREFETCH.add_ns(ns);
                }
                out
            }
            _ => self.prefetch_pool.wait_slot(slot),
        };
        let eff_stripe = if let Some(pos) = self.inflight_slots.iter().position(|&(s, _, _, _, _)| s == slot) {
            let (_, _, _, _, s_meta) = self.inflight_slots.swap_remove(pos);
            if s_meta.exp_fmt != 0 { s_meta } else { stripe }
        } else {
            stripe
        };
        match outcome {
            PrefetchOutcome::Ready => {
                self.finish_prefetched_slot(storage, slot, payload_bytes, eff_stripe);
                self.cache.prefetch_complete(slot);
                true
            }
            PrefetchOutcome::Cancelled | PrefetchOutcome::Failed(_) | PrefetchOutcome::Idle => {
                self.cache.prefetch_complete(slot);
                false
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn await_pending_slot(
        &mut self,
        storage: &[ExpertSlotStorage],
        slot: usize,
        payload_bytes: usize,
    ) -> bool {
        self.await_pending_slot_with_stripe(storage, slot, payload_bytes, ExpertStripeSpec::default())
    }

    /// Submit one non-resident flash prefetch into a reserved T1 slot.
    fn submit_one_flash_prefetch<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        target_layer: usize,
        eid: u32,
        stripe: ExpertStripeSpec,
        mut build_src: F,
    ) -> bool
    where
        F: FnMut(u32) -> Option<(PrefetchSrc, usize)>,
    {
        let Some((slot, ev_opt)) = self.cache.prefetch_reserve_with_eviction(target_layer, eid)
        else {
            return false;
        };
        let slot_stride = storage[slot].stride;
        if let Some(ref t2) = self.ram_tier
            && let Some(ev) = ev_opt
        {
            let old_len = self.payload_len_for_key(ev.key);
            debug_assert!(old_len <= slot_stride, "prefetch demote old_len {old_len} > slot stride {slot_stride}");
            if old_len <= slot_stride {
                let slot_buf = unsafe { std::slice::from_raw_parts(storage[slot].ptr, old_len) };
                let _ = t2.demote(ev.key, slot_buf, ev.freq);
            }
        }
        let Some((src, payload_bytes)) = build_src(eid) else {
            self.cache.prefetch_cancel_queued(slot);
            return false;
        };
        if validate_slot_payload_fits(payload_bytes, slot_stride, "flash prefetch").is_err() {
            self.cache.prefetch_cancel_queued(slot);
            return false;
        }
        let job = PrefetchJob {
            slot,
            src,
            dst: storage[slot].ptr,
            len: slot_stride,
        };
        // Safety: `cache.prefetch_reserve` exclusively pins `slot` in `SlotState::Prefetching`
        // so no demand reader or writer aliases `storage[slot].ptr` until `wait_slot`/`cancel_and_wait`.
        match unsafe { self.prefetch_pool.submit(job) } {
            Ok(()) => {
                self.needs_dsp_sync[slot] = true;
                self.inflight_slots
                    .push((slot, payload_bytes, target_layer, eid, stripe));
                true
            }
            Err(_) => {
                self.cache.prefetch_cancel_queued(slot);
                self.needs_dsp_sync[slot] = false;
                false
            }
        }
    }

    /// Reserve and submit confidence-gated async background prefetches for `(next_layer, predicted)`
    /// (LES Rules 2 & 3). Experts already in T1 or T2 are protected at zero flash I/O cost.
    fn submit_prefetches_gated<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        next_layer: usize,
        predicted: &[(u32, f32)],
        stripe: ExpertStripeSpec,
        use_gate: bool,
        mut build_src: F,
    ) -> usize
    where
        F: FnMut(u32) -> Option<(PrefetchSrc, usize)>,
    {
        self.reap_completed_prefetches(storage);
        let ema_read_us = self.prefetch_pool.ema_read_us();
        let io_depth_base = self.prefetch_pool.pending_io_depth();
        let window_us = self.gate.layer_window_us();
        let mut issued = 0usize;

        for &(eid, prob) in predicted {
            // 1. Already in T1: protect from eviction at 0 I/O cost.
            if self.cache.peek(next_layer, eid).is_some() {
                let _ = self.cache.protect_predicted(next_layer, eid);
                self.les_stats.resident_protected += 1;
                continue;
            }
            // 2. Already in T2: protect in T2 at 0 flash I/O / 0 T1 eviction cost.
            if let Some(ref t2) = self.ram_tier
                && t2.contains_and_protect(ExpertKey::new(next_layer, eid))
            {
                self.les_stats.resident_protected += 1;
                continue;
            }
            // 3. Needs flash read: apply confidence × timing gate when `use_gate == true`.
            if use_gate
                && !self.gate.should_prefetch_flash(
                    prob,
                    ema_read_us,
                    io_depth_base + issued,
                    window_us,
                    issued,
                )
            {
                self.les_stats.gated_out += 1;
                continue;
            }
            if self.submit_one_flash_prefetch(
                storage,
                next_layer,
                eid,
                stripe,
                &mut build_src,
            ) {
                issued += 1;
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
        self.last_la_submit = Some((next_layer, std::time::Instant::now()));
        issued
    }

    /// Reserve and submit ungated async background prefetches with striping metadata for
    /// `(next_layer, predicted_eids)` (used by GqaDense+MoE and unit tests).
    pub(crate) fn submit_prefetches_with_stripe<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        next_layer: usize,
        predicted_eids: &[u32],
        payload_bytes: usize,
        stripe: ExpertStripeSpec,
        mut build_src: F,
    ) -> usize
    where
        F: FnMut(u32) -> Option<PrefetchSrc>,
    {
        let pairs: Vec<(u32, f32)> = predicted_eids.iter().map(|&e| (e, 1.0)).collect();
        self.submit_prefetches_gated(storage, next_layer, &pairs, stripe, false, |eid| {
            build_src(eid).map(|s| (s, payload_bytes))
        })
    }

    /// LES Rule 4 (prediction-guided warm-up at the end of prefill):
    /// Protects top already-resident T1/T2 experts and queues top non-resident experts in layer
    /// order `0, 1, 2, ...` within the gate so decode token 1 does not start cold.
    fn submit_warmup_prefetches<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        per_layer_preds: &[Vec<(u32, f32)>],
        mut build_layer_src: F,
    ) -> usize
    where
        F: FnMut(usize, u32) -> Option<(PrefetchSrc, usize, ExpertStripeSpec)>,
    {
        if per_layer_preds.is_empty() {
            return 0;
        }
        self.cache.retire_all_predicted();
        if let Some(ref t2) = self.ram_tier {
            t2.retire_all_predicted();
        }
        // Cancel any leftover queued prefetches from prefill (non-blocking).
        let mut i = 0usize;
        while i < self.inflight_slots.len() {
            let (slot, payload_bytes, _, _, stripe) = self.inflight_slots[i];
            if self.prefetch_pool.cancel_slot(slot) {
                self.cache.prefetch_cancel_queued(slot);
                self.needs_dsp_sync[slot] = false;
                self.les_stats.cancelled_stale += 1;
                self.inflight_slots.swap_remove(i);
            } else if self.prefetch_pool.try_ready(slot) == PrefetchStatus::Ready {
                self.finish_prefetched_slot(storage, slot, payload_bytes, stripe);
                self.cache.prefetch_complete(slot);
                self.inflight_slots.swap_remove(i);
            } else {
                i += 1;
            }
        }
        self.last_la_submit = None;

        // Protect top already-resident T1/T2 experts across layers.
        let per_layer_prot_cap = self.gate.cfg.warmup_max_per_layer.max(2);
        for (layer, preds) in per_layer_preds.iter().enumerate() {
            let mut protected_in_layer = 0usize;
            for &(eid, _) in preds {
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

        let ema_read_us = self.prefetch_pool.ema_read_us();
        let io_depth = self.prefetch_pool.pending_io_depth();
        let cache_ref = &self.cache;
        let t2_ref = self.ram_tier.as_deref();
        let candidates = plan_prefill_warmup(
            per_layer_preds,
            &self.gate,
            ema_read_us,
            io_depth,
            self.gate.cfg.warmup_max_total,
            |l, e| {
                cache_ref.peek(l, e).is_some()
                    || t2_ref.is_some_and(|t2| t2.contains(ExpertKey::new(l, e)))
            },
        );

        let mut submitted = 0usize;
        for cand in candidates {
            let Some((src, payload_bytes, stripe)) = build_layer_src(cand.layer, cand.expert) else {
                continue;
            };
            let mut src_opt = Some((src, payload_bytes));
            if self.submit_one_flash_prefetch(
                storage,
                cand.layer,
                cand.expert,
                stripe,
                |_| src_opt.take(),
            ) {
                submitted += 1;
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
        submitted
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn submit_prefetches<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        next_layer: usize,
        predicted_eids: &[u32],
        payload_bytes: usize,
        build_src: F,
    ) -> usize
    where
        F: FnMut(u32) -> Option<PrefetchSrc>,
    {
        self.submit_prefetches_with_stripe(
            storage,
            next_layer,
            predicted_eids,
            payload_bytes,
            ExpertStripeSpec::default(),
            build_src,
        )
    }

    pub(crate) fn plan_decode_layer<'a>(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        top_idx: &[u32],
        top_w: &[f32],
    ) -> Result<LayerExpertPlan<'a>, String> {
        let k_len = top_idx.len();
        let mut decisions = [SlotDecision::Hit(0); 16];
        self.plan_single_with_retry(storage, layer, top_idx, &mut decisions[..k_len])?;

        let mut filled_from_t2 = [false; 16];
        if self.ram_tier.is_some() {
            let mut miss_list: Vec<(usize, usize, u32)> = Vec::with_capacity(k_len);
            for k in 0..k_len {
                if let SlotDecision::Miss(slot) = decisions[k] {
                    miss_list.push((k, slot, top_idx[k]));
                }
            }
            if !miss_list.is_empty() {
                let evictions = self.cache.last_evictions();
                self.resolve_misses_against_t2(
                    storage,
                    layer,
                    en.max_payload_bytes(),
                    &miss_list,
                    evictions,
                    &mut filled_from_t2[..k_len],
                );
            }
        }

        let stripe = en.stripe_spec();
        let mut hits = Vec::with_capacity(k_len);
        let mut miss_exec = Vec::with_capacity(k_len);
        let mut hit_dtypes = Vec::with_capacity(k_len);
        let mut miss_dtypes = Vec::with_capacity(k_len);
        let mut miss_ptrs = Vec::with_capacity(k_len);
        let mut miss_vas = Vec::with_capacity(k_len);
        let mut miss_sync_lens = Vec::with_capacity(k_len);
        let mut miss_slot_strides = Vec::with_capacity(k_len);
        let mut miss_jobs = Vec::with_capacity(k_len);
        let mut synced_slots: Vec<usize> = Vec::with_capacity(k_len);

        for k in 0..k_len {
            let eid = top_idx[k];
            let w = top_w[k];
            let slot_k = k as u8;
            let dtype = en.expert_dtype(eid);
            match decisions[k] {
                SlotDecision::Hit(slot) => {
                    let st = &storage[slot];
                    if self.needs_dsp_sync[slot] {
                        let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                        validate_slot_payload_fits(payload_bytes, st.stride, "decode hit sync")?;
                        let sync_len = (payload_bytes + 128).min(st.stride);
                        self.needs_dsp_sync[slot] = false;
                        miss_exec.push((st.dsp_va, w, slot_k));
                        miss_dtypes.push(dtype);
                        if !synced_slots.contains(&slot) {
                            synced_slots.push(slot);
                            miss_ptrs.push(st.ptr as usize);
                            miss_vas.push(st.dsp_va);
                            miss_sync_lens.push(sync_len);
                            miss_slot_strides.push(st.stride);
                        }
                    } else if synced_slots.contains(&slot) {
                        miss_exec.push((st.dsp_va, w, slot_k));
                        miss_dtypes.push(dtype);
                    } else {
                        hits.push((st.dsp_va, w, slot_k));
                        hit_dtypes.push(dtype);
                    }
                }
                SlotDecision::PrefetchPending(slot) => {
                    let st = &storage[slot];
                    if synced_slots.contains(&slot) {
                        miss_exec.push((st.dsp_va, w, slot_k));
                        miss_dtypes.push(dtype);
                        continue;
                    }
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                    validate_slot_payload_fits(payload_bytes, st.stride, "decode prefetch pending")?;
                    let sync_len = (payload_bytes + 128).min(st.stride);
                    let ready =
                        self.await_pending_slot_with_stripe(storage, slot, payload_bytes, stripe);
                    self.needs_dsp_sync[slot] = false;
                    synced_slots.push(slot);
                    miss_exec.push((st.dsp_va, w, slot_k));
                    miss_dtypes.push(dtype);
                    miss_ptrs.push(st.ptr as usize);
                    miss_vas.push(st.dsp_va);
                    miss_sync_lens.push(sync_len);
                    miss_slot_strides.push(st.stride);
                    if !ready {
                        let dst = unsafe { std::slice::from_raw_parts_mut(st.ptr, payload_bytes) };
                        if try_promote_from_ram_tier(
                            self.ram_tier.as_deref(),
                            ExpertKey::new(layer, eid),
                            dst,
                            false,
                        ) {
                            self.zero_hvx_tail(storage, slot, payload_bytes);
                        } else {
                            let src = build_miss_src(
                                weights,
                                layer,
                                en,
                                eid,
                                self.direct_file.as_ref(),
                            )?;
                            miss_jobs.push(MissJob {
                                dst_addr: st.ptr as usize,
                                slot_stride: st.stride,
                                src,
                            });
                            self.les_stats.demand_flash_reads += 1;
                        }
                    }
                }
                SlotDecision::Miss(slot) => {
                    let st = &storage[slot];
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                    validate_slot_payload_fits(payload_bytes, st.stride, "decode miss")?;
                    let sync_len = (payload_bytes + 128).min(st.stride);
                    self.needs_dsp_sync[slot] = false;
                    synced_slots.push(slot);
                    miss_exec.push((st.dsp_va, w, slot_k));
                    miss_dtypes.push(dtype);
                    miss_ptrs.push(st.ptr as usize);
                    miss_vas.push(st.dsp_va);
                    miss_sync_lens.push(sync_len);
                    miss_slot_strides.push(st.stride);
                    if !filled_from_t2[k] {
                        let src = build_miss_src(
                            weights,
                            layer,
                            en,
                            eid,
                            self.direct_file.as_ref(),
                        )?;
                        miss_jobs.push(MissJob {
                            dst_addr: st.ptr as usize,
                            slot_stride: st.stride,
                            src,
                        });
                        self.les_stats.demand_flash_reads += 1;
                    }
                }
                SlotDecision::DuplicateMiss(slot) => {
                    let st = &storage[slot];
                    miss_exec.push((st.dsp_va, w, slot_k));
                    miss_dtypes.push(dtype);
                }
            }
        }

        Ok(LayerExpertPlan {
            hits,
            miss_exec,
            hit_dtypes,
            miss_dtypes,
            miss_ptrs,
            miss_vas,
            miss_sync_lens,
            miss_slot_strides,
            miss_jobs,
        })
    }

    pub(crate) fn plan_grouped_batch<'a>(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.assignments_buf.clear();
        for (t, r) in routes.iter().enumerate() {
            for k in 0..top_k {
                self.assignments_buf.push(ExpertAssignment {
                    token: t as u32,
                    expert: r.top_idx[k],
                    weight: r.top_w[k],
                });
            }
        }

        self.plan_grouped_with_retry(storage, layer)?;

        let stripe = en.stripe_spec();
        let n_groups = self.grouped_plan.groups.len();
        let mut filled_from_t2 = vec![false; n_groups];
        if self.ram_tier.is_some() {
            let mut miss_list: Vec<(usize, usize, u32)> =
                Vec::with_capacity(self.grouped_plan.miss_groups.len());
            for &gi in &self.grouped_plan.miss_groups {
                let eg = self.grouped_plan.groups[gi];
                miss_list.push((gi, eg.slot, eg.expert));
            }
            if !miss_list.is_empty() {
                let evictions = self.cache.last_evictions();
                self.resolve_misses_against_t2(
                    storage,
                    layer,
                    en.max_payload_bytes(),
                    &miss_list,
                    evictions,
                    &mut filled_from_t2,
                );
            }
        }
        let mut hit_groups = Vec::with_capacity(n_groups);
        let mut miss_groups = Vec::with_capacity(n_groups);
        let mut miss_ptrs = Vec::with_capacity(n_groups);
        let mut miss_sync_lens = Vec::with_capacity(n_groups);
        let mut miss_jobs = Vec::with_capacity(n_groups);

        let mut used_rank_mask = [0u16; Q4_PREFILL_MAX_B];

        // Snapshot group descriptors out of `grouped_plan` so we can mutably complete pending slots
        for gi in 0..n_groups {
            let eg = self.grouped_plan.groups[gi];
            let slot = eg.slot;
            let st = storage[slot];
            let mut grp = Qwen4ExpGroup {
                exp_dsp_va: st.dsp_va,
                n_toks: 0,
                tok_idx: [0; Q4_PREFILL_MAX_B],
                tok_k: [0; Q4_PREFILL_MAX_B],
                tok_w: [0.0; Q4_PREFILL_MAX_B],
            };
            let toks = self.grouped_plan.group_tokens(&eg);
            let ws = self.grouped_plan.group_weights(&eg);
            let n = toks.len().min(Q4_PREFILL_MAX_B);
            for i in 0..n {
                let tok = toks[i] as usize;
                grp.tok_idx[i] = tok as u8;
                grp.tok_k[i] =
                    resolve_tok_rank_k(routes, tok, eg.expert, top_k, &mut used_rank_mask);
                grp.tok_w[i] = ws[i];
            }
            grp.n_toks = encode_group_n_toks(en, eg.expert, n as u32);

            match eg.status {
                GroupStatus::Hit => {
                    if self.needs_dsp_sync[slot] {
                        let payload_bytes = expert_payload_bytes(weights, layer, en, eg.expert)?;
                        validate_slot_payload_fits(payload_bytes, st.stride, "grouped hit sync")?;
                        let sync_len = (payload_bytes + 128).min(st.stride);
                        self.needs_dsp_sync[slot] = false;
                        miss_groups.push(grp);
                        miss_ptrs.push(st.ptr as usize);
                        miss_sync_lens.push(sync_len);
                        miss_jobs.push(None);
                    } else {
                        hit_groups.push(grp);
                    }
                }
                GroupStatus::PrefetchPending => {
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eg.expert)?;
                    validate_slot_payload_fits(payload_bytes, st.stride, "grouped prefetch pending")?;
                    let sync_len = (payload_bytes + 128).min(st.stride);
                    let ready =
                        self.await_pending_slot_with_stripe(storage, slot, payload_bytes, stripe);
                    self.needs_dsp_sync[slot] = false;
                    miss_groups.push(grp);
                    miss_ptrs.push(st.ptr as usize);
                    miss_sync_lens.push(sync_len);
                    if ready {
                        miss_jobs.push(None);
                    } else {
                        let dst = unsafe { std::slice::from_raw_parts_mut(st.ptr, payload_bytes) };
                        if try_promote_from_ram_tier(
                            self.ram_tier.as_deref(),
                            ExpertKey::new(layer, eg.expert),
                            dst,
                            false,
                        ) {
                            self.zero_hvx_tail(storage, slot, payload_bytes);
                            miss_jobs.push(None);
                        } else {
                            let src = build_miss_src(
                                weights,
                                layer,
                                en,
                                eg.expert,
                                self.direct_file.as_ref(),
                            )?;
                            miss_jobs.push(Some(MissJob {
                                dst_addr: st.ptr as usize,
                                slot_stride: st.stride,
                                src,
                            }));
                            self.les_stats.demand_flash_reads += 1;
                        }
                    }
                }
                GroupStatus::Miss => {
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eg.expert)?;
                    validate_slot_payload_fits(payload_bytes, st.stride, "grouped miss")?;
                    let sync_len = (payload_bytes + 128).min(st.stride);
                    self.needs_dsp_sync[slot] = false;
                    miss_groups.push(grp);
                    miss_ptrs.push(st.ptr as usize);
                    miss_sync_lens.push(sync_len);
                    if filled_from_t2[gi] {
                        miss_jobs.push(None);
                    } else {
                        let src = build_miss_src(
                            weights,
                            layer,
                            en,
                            eg.expert,
                            self.direct_file.as_ref(),
                        )?;
                        miss_jobs.push(Some(MissJob {
                            dst_addr: st.ptr as usize,
                            slot_stride: st.stride,
                            src,
                        }));
                        self.les_stats.demand_flash_reads += 1;
                    }
                }
            }
        }

        Ok(PrefillExpertPlan {
            hit_groups,
            miss_groups,
            miss_ptrs,
            miss_sync_lens,
            miss_jobs,
        })
    }

    pub(crate) fn hint_next_layer_experts(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted_eids: &[u32],
    ) -> usize {
        let df = self.direct_file.clone();
        let pairs: Vec<(u32, f32)> = predicted_eids.iter().map(|&e| (e, 1.0)).collect();
        self.submit_prefetches_gated(
            storage,
            next_layer,
            &pairs,
            next_en.stripe_spec(),
            false,
            |eid| build_prefetch_src(weights, next_layer, next_en, eid, df.as_ref()),
        )
    }

    pub(crate) fn plan_single_with_retry(
        &mut self,
        storage: &[ExpertSlotStorage],
        layer: usize,
        experts: &[u32],
        out: &mut [SlotDecision],
    ) -> Result<(), String> {
        self.prepare_layer_prefetches(storage, layer, experts);
        let res = match self.cache.plan_single(layer, experts, out) {
            Ok(_) => Ok(()),
            Err(CacheError::InsufficientCapacity {
                inflight_prefetches,
                ..
            }) if inflight_prefetches > 0 => {
                self.cancel_all_inflight();
                self.cache
                    .plan_single(layer, experts, out)
                    .map(|_| ())
                    .map_err(|e| format!("ExpertCache::plan_single failed: {e}"))
            }
            Err(e) => Err(format!("ExpertCache::plan_single failed: {e}")),
        };
        if res.is_ok() {
            self.retire_layer_predictions(layer);
        }
        res
    }

    pub(crate) fn plan_grouped_with_retry(
        &mut self,
        storage: &[ExpertSlotStorage],
        layer: usize,
    ) -> Result<(), String> {
        let picked_eids: Vec<u32> = self.assignments_buf.iter().map(|a| a.expert).collect();
        self.prepare_layer_prefetches(storage, layer, &picked_eids);
        let res = self
            .cache
            .plan_grouped(layer, &self.assignments_buf, &mut self.grouped_plan);
        let out = match res {
            Ok(()) => Ok(()),
            Err(CacheError::InsufficientCapacity {
                inflight_prefetches,
                ..
            }) if inflight_prefetches > 0 => {
                self.cancel_all_inflight();
                self.cache
                    .plan_grouped(layer, &self.assignments_buf, &mut self.grouped_plan)
                    .map_err(|e| format!("ExpertCache::plan_grouped failed: {e}"))
            }
            Err(e) => Err(format!("ExpertCache::plan_grouped failed: {e}")),
        };
        if out.is_ok() {
            self.retire_layer_predictions(layer);
        }
        out
    }

    fn drain_prefetches(&mut self) {
        self.cancel_all_inflight();
        self.prefetch_pool.drain_all();
    }

    /// Rebuild slot policy & prefetch pool after shrinking (`kept_slots < old_cap`) and/or
    /// appending fresh empty slots (`kept_slots..new_cap`). Preserves surviving resident
    /// experts in `0..kept_slots` and marks all dropped slots absent.
    pub(crate) fn resize_slots(&mut self, kept_slots: usize, new_cap: usize) {
        debug_assert!(self.inflight_slots.is_empty());
        if kept_slots < self.cache.capacity() {
            self.cache.resize_capacity(kept_slots);
            self.needs_dsp_sync.truncate(kept_slots);
        }
        if new_cap != self.cache.capacity() {
            self.cache.resize_capacity(new_cap);
            self.needs_dsp_sync.resize(new_cap, false);
        }
        self.last_la_submit = None;
        self.prefetch_pool = if self.direct_file.is_some() {
            PrefetchPool::new_direct(new_cap)
        } else {
            PrefetchPool::new(new_cap, PREFETCH_POOL_WORKERS)
        };
    }

    /// Two-pool counterpart to [`Self::resize_slots`]: shrinks each pool to `kept_caps[c]`
    /// (preserving surviving residents in `0..kept_caps[c]`), then grows to `new_caps[c]`
    /// while preserving per-slot `needs_dsp_sync` flags across pool-0 offset shifts.
    pub(crate) fn resize_two_pool_slots(
        &mut self,
        old_caps: [usize; 2],
        kept_caps: [usize; 2],
        new_caps: [usize; 2],
    ) {
        debug_assert!(self.inflight_slots.is_empty());
        debug_assert_eq!(self.needs_dsp_sync.len(), old_caps[0] + old_caps[1]);
        let mut new_sync = Vec::with_capacity(new_caps[0] + new_caps[1]);
        new_sync.extend_from_slice(&self.needs_dsp_sync[..kept_caps[0]]);
        new_sync.resize(new_caps[0], false);
        new_sync.extend_from_slice(&self.needs_dsp_sync[old_caps[0]..old_caps[0] + kept_caps[1]]);
        new_sync.resize(new_caps[0] + new_caps[1], false);
        self.needs_dsp_sync = new_sync;

        if kept_caps != old_caps {
            self.cache.resize_two_pool_capacities(kept_caps);
        }
        if new_caps != kept_caps {
            self.cache.resize_two_pool_capacities(new_caps);
        }
        let total_cap = new_caps[0] + new_caps[1];
        self.last_la_submit = None;
        self.prefetch_pool = if self.direct_file.is_some() {
            PrefetchPool::new_direct(total_cap)
        } else {
            PrefetchPool::new(total_cap, PREFETCH_POOL_WORKERS)
        };
    }
}

pub(crate) struct Qwen4RpcSlab {
    pub(crate) ptr: *mut u8,
    pub(crate) size: usize,
    pub(crate) dsp_va: u64,
}

unsafe impl Send for Qwen4RpcSlab {}
unsafe impl Sync for Qwen4RpcSlab {}

/// Narrow local cache interface used by `Qwen4MoeHexagonSession`, backed by
/// `aegon_core::moe_cache::ExpertCache` (TinyLFU-SLRU) + `aegon_core::moe_prefetch::PrefetchPool`.
pub(crate) trait MoeExpertStore {
    fn slot_stride(&self) -> usize;
    fn slot_count(&self) -> usize;
    fn total_bytes(&self) -> usize;
    fn stats(&self) -> CacheStats;
    fn direct_pool(&self) -> Option<&PrefetchPool>;
    fn direct_io_stats(&self) -> Option<(&'static str, DirectIoStatsSnapshot)>;
    fn ram_tier_stats(&self) -> Option<RamTierStats>;
    fn les_stats(&self) -> (PrefetchLesStats, usize, usize, aegon_core::moe_prefetch::PrefetchGateConfig);
    fn check_t2_pressure_now(&self, pinned_bytes: u64) -> usize;
    fn maybe_check_t2_pressure(&self, pinned_bytes: u64) -> usize;
    fn plan_decode_layer<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        top_idx: &[u32],
        top_w: &[f32],
    ) -> Result<LayerExpertPlan<'a>, String>;
    fn plan_grouped_batch<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Result<PrefillExpertPlan<'a>, String>;
    fn hint_next_layer_experts(
        &mut self,
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted_eids: &[u32],
    ) -> usize;
    fn hint_next_layer_experts_gated(
        &mut self,
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted: &[(u32, f32)],
    ) -> usize;
    fn submit_warmup_prefetches(
        &mut self,
        weights: &WeightSource,
        expert_names: &[ExpertNames],
        per_layer_preds: &[Vec<(u32, f32)>],
    ) -> usize;
    fn drain_prefetches(&mut self);
}

fn expert_payload_bytes(
    weights: &WeightSource,
    layer: usize,
    en: &ExpertNames,
    eid: u32,
) -> Result<usize, String> {
    if en.is_aegon() {
        let (_, _, len, _) = weights.expert_location(layer, eid as usize)?;
        Ok(len)
    } else {
        Ok(en.max_payload_bytes())
    }
}

fn build_miss_src<'a>(
    weights: &'a WeightSource,
    layer: usize,
    en: &ExpertNames,
    eid: u32,
    direct_file: Option<&DirectExpertFile>,
) -> Result<MissSrc<'a>, String> {
    if en.is_aegon() {
        if let Some(df) = direct_file {
            let (_, loc, _) = weights.expert_io_location(layer, eid as usize)?;
            if loc.aligned_4k {
                return Ok(MissSrc::AegonDirect {
                    file: df.clone(),
                    offset: loc.file_offset,
                    payload_len: loc.payload_len,
                    padded_len: loc.padded_len,
                });
            }
        }
        return Ok(MissSrc::Aegon(weights.expert_bytes(layer, eid as usize)?));
    }
    if en.is_aegon_3d {
        let get_aegon = |name: &str| -> Result<&'a [u8], String> {
            match weights.expert_matrix(name, eid as usize)? {
                TensorView::AegonQ4Soa { bytes, .. }
                | TensorView::AegonQ3Soa { bytes, .. }
                | TensorView::AegonQ2G32Soa { bytes, .. }
                | TensorView::AegonQ2G64Soa { bytes, .. } => Ok(bytes),
                _ => Err(format!("expected .aegon quantized 3D tensor for {name}")),
            }
        };
        Ok(MissSrc::Gguf {
            gate: get_aegon(&en.gate)?,
            up: get_aegon(&en.up)?,
            down: get_aegon(&en.down)?,
        })
    } else {
        let get_gguf = |name: &str, want: usize| -> Result<&'a [u8], String> {
            match weights.expert_matrix(name, eid as usize)? {
                TensorView::Gguf { bytes, .. } => bytes
                    .get(..want)
                    .ok_or_else(|| {
                        format!(
                            "GGUF expert tensor {name}[{eid}] truncated: {} < {want}",
                            bytes.len()
                        )
                    }),
                _ => Err(format!("expected GGUF tensor for {name}")),
            }
        };
        Ok(MissSrc::Gguf {
            gate: get_gguf(&en.gate, en.gate_bytes)?,
            up: get_gguf(&en.up, en.up_bytes)?,
            down: get_gguf(&en.down, en.down_bytes)?,
        })
    }
}

fn build_prefetch_src(
    weights: &WeightSource,
    layer: usize,
    en: &ExpertNames,
    eid: u32,
    direct_file: Option<&DirectExpertFile>,
) -> Option<(PrefetchSrc, usize)> {
    if en.is_aegon() {
        if let Some(df) = direct_file {
            let (_, loc, _) = weights.expert_io_location(layer, eid as usize).ok()?;
            if loc.aligned_4k {
                return Some((
                    PrefetchSrc::DirectRead {
                        file: df.clone(),
                        offset: loc.file_offset,
                        payload_len: loc.payload_len,
                        padded_len: loc.padded_len,
                    },
                    loc.payload_len,
                ));
            }
        }
        let (_dt, _file_off, len, _had) = weights.expert_location(layer, eid as usize).ok()?;
        let blob = weights.expert_bytes(layer, eid as usize).ok()?;
        if blob.len() < len {
            return None;
        }
        Some((
            PrefetchSrc::Mmap {
                ptr: blob.as_ptr() as usize,
                len,
            },
            len,
        ))
    } else if en.is_aegon_3d {
        let get_aegon = |name: &str| -> Option<&[u8]> {
            match weights.expert_matrix(name, eid as usize).ok()? {
                TensorView::AegonQ4Soa { bytes, .. }
                | TensorView::AegonQ3Soa { bytes, .. }
                | TensorView::AegonQ2G32Soa { bytes, .. }
                | TensorView::AegonQ2G64Soa { bytes, .. } => Some(bytes),
                _ => None,
            }
        };
        let gate = get_aegon(&en.gate)?;
        let up = get_aegon(&en.up)?;
        let down = get_aegon(&en.down)?;
        if gate.len() != en.gate_bytes || up.len() != en.up_bytes || down.len() != en.down_bytes {
            return None;
        }
        Some((
            PrefetchSrc::MmapSegments {
                segments: [
                    (gate.as_ptr() as usize, en.gate_bytes),
                    (up.as_ptr() as usize, en.up_bytes),
                    (down.as_ptr() as usize, en.down_bytes),
                ],
                count: 3,
            },
            en.gate_bytes + en.up_bytes + en.down_bytes,
        ))
    } else {
        let get_gguf = |name: &str| -> Option<&[u8]> {
            match weights.expert_matrix(name, eid as usize).ok()? {
                TensorView::Gguf { bytes, .. } => Some(bytes),
                _ => None,
            }
        };
        let g = get_gguf(&en.gate)?;
        let u = get_gguf(&en.up)?;
        let d = get_gguf(&en.down)?;
        if g.len() < en.gate_bytes || u.len() < en.up_bytes || d.len() < en.down_bytes {
            return None;
        }
        Some((
            PrefetchSrc::MmapSegments {
                segments: [
                    (g.as_ptr() as usize, en.gate_bytes),
                    (u.as_ptr() as usize, en.up_bytes),
                    (d.as_ptr() as usize, en.down_bytes),
                ],
                count: 3,
            },
            en.gate_bytes + en.up_bytes + en.down_bytes,
        ))
    }
}

pub(crate) fn expert_dtype_label(dt: ExpertDType) -> &'static str {
    match dt {
        ExpertDType::Q2G64 => "Q2_G64",
        ExpertDType::Q2G32 => "Q2_G32",
        ExpertDType::Q3G32 => "Q3_G32",
        ExpertDType::Q4G32 => "Q4_G32",
    }
}

/// Inspect `expert_names` across all layers and return two-pool metadata if, and ONLY if,
/// the file's experts have exactly two distinct aligned slot strides.
/// Uniform files (1 stride) and 3+-stride/GGUF files return `None` and stay on single-pool.
fn analyze_expert_size_classes(
    cfg: &Qwen4MoeConfig,
    expert_names: &[ExpertNames],
) -> Option<(TwoPoolClassInfo, [ExpertDType; 2], Vec<u8>)> {
    if expert_names.len() != cfg.num_hidden_layers || expert_names.is_empty() || cfg.num_experts == 0 {
        return None;
    }
    if !expert_names.iter().all(|en| en.is_aegon()) {
        return None;
    }
    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let mut distinct: Vec<(usize, ExpertDType)> = Vec::new();
    for en in expert_names {
        for eid in 0..cfg.num_experts {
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

    let mut key_classes = vec![0u8; cfg.num_hidden_layers * cfg.num_experts];
    let mut total_experts = [0usize; 2];
    let mut max_layer_experts = [0usize; 2];
    for (l, en) in expert_names.iter().enumerate() {
        let mut lc = [0usize; 2];
        for eid in 0..cfg.num_experts {
            let dt = en.expert_dtype(eid as u32)?;
            let stride = HexagonExpertCache::slot_stride_for(dt.record_bytes(hs, inter));
            let c = usize::from(stride == strides[1]);
            key_classes[l * cfg.num_experts + eid] = c as u8;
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

pub(crate) struct TwoPoolMeta {
    pub(crate) info: TwoPoolClassInfo,
    pub(crate) dtypes: [ExpertDType; 2],
    pub(crate) floor_slots: [usize; 2],
    pub(crate) pool_slabs: [Vec<(Qwen4RpcSlab, usize)>; 2],
    pub(crate) pool_storage: [Vec<ExpertSlotStorage>; 2],
    pub(crate) pool_bytes: [usize; 2],
    pub(crate) top_k: usize,
    pub(crate) large_pct_override: Option<f64>,
}

/// Bounded statically-mapped `rpcmem` expert cache holding raw `Q2_K`/`Q2_G32`/`Q3_G32`/`Q4_G32`
/// experts (`gate + up + down`) directly addressable by Hexagon v75 4-HVX, backed by
/// `aegon_core::moe_cache::ExpertCachePolicy` (TinyLFU-SLRU, single-pool or two-size-class) +
/// `PrefetchPool`.
pub(crate) struct HexagonExpertCache {
    rpc: Arc<FastRpc>,
    slabs: Vec<Qwen4RpcSlab>,
    storage: Vec<ExpertSlotStorage>,
    two_pool: Option<TwoPoolMeta>,
    engine: HexagonCacheEngine,
    total_bytes: usize,
}

unsafe impl Send for HexagonExpertCache {}

/// Compute the exact `(full_slabs, slots_per_full_slab, rem_slots)` slab layout for a bounded
/// CDSP VA budget `max_va_bytes`, filling the trailing remainder slab instead of wasting up to
/// `EXPERT_CACHE_SLAB_BYTES - 1` of free VA, and capping total slots at `total_model_experts`.
pub fn plan_expert_cache_slabs_for_va(
    max_va_bytes: usize,
    slot_stride: usize,
    total_model_experts: usize,
) -> (usize, usize, usize) {
    if slot_stride == 0 || max_va_bytes < slot_stride || total_model_experts == 0 {
        return (0, 0, 0);
    }
    let max_slots_by_va = max_va_bytes / slot_stride;
    let target_slots = max_slots_by_va.min(total_model_experts);
    let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / slot_stride).max(1);
    let full_slabs = target_slots / slots_per_slab;
    let rem_slots = target_slots % slots_per_slab;
    (full_slabs, slots_per_slab, rem_slots)
}

/// Compute the 32-bit CDSP VA headroom (bytes) to keep free after `HexagonExpertCache`
/// maps its slabs, so dynamic FastRPC `RemoteArg` mappings (Method 3 single-token `logits`,
/// Method 16 batched prefill buffers, and Method 10 speculative verify `verify_logits_batch`
/// + `verify_mixed_b`) never exhaust 32-bit CDSP VA.
fn compute_dsp_dynamic_va_reserve_with(
    cfg: &Qwen4MoeConfig,
    speculative_enabled: bool,
    env_override_mb: Option<usize>,
) -> usize {
    if let Some(mb) = env_override_mb {
        return align_up((mb as u64).saturating_mul(1024 * 1024), 4096) as usize;
    }
    let single_logits = align_up((cfg.vocab_size.saturating_mul(4)) as u64, 4096);
    let prefill_args = align_up(
        (Q4_PREFILL_MAX_B
            .saturating_mul(cfg.hc_hidden_size() + cfg.hidden_size + 128)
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
    let verify_logits = align_up(
        (MAX_VERIFY_BATCH
            .saturating_mul(cfg.vocab_size)
            .saturating_mul(4)) as u64,
        4096,
    );
    let verify_args = align_up(
        (MAX_VERIFY_BATCH
            .saturating_mul(cfg.hc_hidden_size() + cfg.hidden_size + 128)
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

fn compute_dsp_dynamic_va_reserve(cfg: &Qwen4MoeConfig, speculative_enabled: bool) -> usize {
    let env_override_mb = std::env::var("AEGON_DSP_VA_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    compute_dsp_dynamic_va_reserve_with(cfg, speculative_enabled, env_override_mb)
}

/// Abstract 32-bit CDSP VA region mapper used by [`allocate_slabs_with_va_reserve`] so both
/// real FastRPC rpcmem slabs and host-side VA exhaustion regression tests run identical logic.
pub(crate) trait DspSlabMapper {
    type Handle;
    fn map_region(&mut self, bytes: usize, sync_for_cache: bool) -> Result<Self::Handle, String>;
    fn unmap_region(&mut self, handle: Self::Handle);
}

pub(crate) struct FastRpcSlabMapper<'a> {
    pub(crate) rpc: &'a FastRpc,
    pub(crate) dsp_handle: u64,
}

impl DspSlabMapper for FastRpcSlabMapper<'_> {
    type Handle = Qwen4RpcSlab;

    fn map_region(&mut self, bytes: usize, sync_for_cache: bool) -> Result<Qwen4RpcSlab, String> {
        if bytes == 0 {
            return Err("cannot map zero-sized Hexagon DSP region".into());
        }
        let ptr = self.rpc.alloc_rpcmem(bytes)?;
        if sync_for_cache {
            unsafe { std::ptr::write_bytes(ptr, 0, bytes) };
        }
        let fd = match self.rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                self.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        if sync_for_cache {
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf {
                    pv: ptr.cast(),
                    n_len: bytes,
                },
            }];
            let _ = self.rpc.invoke(self.dsp_handle, 6, 1, 0, &mut sync_args);
        }
        let rva = match self.rpc.map_static(fd, ptr as u64, bytes) {
            Ok(rva) if rva != 0 && rva.saturating_add(bytes as u64) <= u32::MAX as u64 => rva,
            Ok(rva) => {
                if rva != 0 {
                    self.rpc.unmap_static(rva, bytes);
                }
                self.rpc.free_rpcmem(ptr);
                return Err(format!(
                    "failed to statically map {bytes}-byte Hexagon region in 32-bit VA"
                ));
            }
            Err(e) => {
                self.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        Ok(Qwen4RpcSlab {
            ptr,
            size: bytes,
            dsp_va: rva,
        })
    }

    fn unmap_region(&mut self, slab: Qwen4RpcSlab) {
        if slab.dsp_va != 0 {
            self.rpc.unmap_static(slab.dsp_va, slab.size);
        }
        self.rpc.free_rpcmem(slab.ptr);
    }
}

/// Allocate expert cache slabs up to `target_slots` while holding a temporary contiguous
/// `va_reserve_bytes` guard in 32-bit CDSP VA, then release the guard so dynamic FastRPC
/// invocations (Method 3/10/16) always have >= `va_reserve_bytes` of contiguous 32-bit VA free.
///
/// When a full slab fails to map against the VA ceiling, steps down slab size (down to 16 slots)
/// while still holding the guard so we reclaim usable cache VA without starving dynamic RPCs.
pub(crate) fn allocate_slabs_with_va_reserve<M: DspSlabMapper>(
    mapper: &mut M,
    target_slots: usize,
    slots_per_slab: usize,
    slot_stride: usize,
    fallback_slots: usize,
    va_reserve_bytes: usize,
) -> Result<Vec<(M::Handle, usize)>, String> {
    const MIN_STEP_SLOTS: usize = 8;
    const MIN_CACHE_SLOTS: usize = 16;

    // 1. Reserve a contiguous VA guard BEFORE taking any expert cache slab.
    let mut guard = if va_reserve_bytes > 0 {
        Some(mapper.map_region(va_reserve_bytes, false).map_err(|e| {
            format!(
                "failed to reserve {:.1} MiB 32-bit Hexagon DSP VA headroom before expert cache: {e}",
                va_reserve_bytes as f64 / (1024.0 * 1024.0)
            )
        })?)
    } else {
        None
    };

    // 2. Greedily map full slabs, then step down slab size if we hit the VA ceiling with the
    //    guard held, so a smaller trunk cannot eat the dynamic VA reserve and we don't waste an
    //    entire 256 MiB slab when e.g. 192 MiB fits above the reserve.
    let mut allocated: Vec<(M::Handle, usize)> = Vec::new();
    let mut total_slots = 0usize;
    let mut rem_slots = target_slots;
    let mut step_slots = slots_per_slab.max(1);

    while rem_slots > 0 {
        let take = rem_slots.min(step_slots);
        let slab_bytes = take.saturating_mul(slot_stride);
        match mapper.map_region(slab_bytes, true) {
            Ok(handle) => {
                allocated.push((handle, take));
                total_slots = total_slots.saturating_add(take);
                rem_slots -= take;
            }
            Err(_) => {
                if take <= MIN_STEP_SLOTS {
                    break;
                }
                step_slots = (take / 2).max(MIN_STEP_SLOTS);
            }
        }
    }

    // 3. Graceful fallback slab if device RAM or 32-bit DSP VA is tight (still holding the guard).
    if total_slots < MIN_CACHE_SLOTS {
        for (h, _) in allocated.drain(..) {
            mapper.unmap_region(h);
        }
        let fb_slots = fallback_slots.max(1);
        let fb_bytes = fb_slots.saturating_mul(slot_stride);
        match mapper.map_region(fb_bytes, true) {
            Ok(handle) => {
                allocated.push((handle, fb_slots));
            }
            Err(e) => {
                if let Some(g) = guard.take() {
                    mapper.unmap_region(g);
                }
                return Err(format!(
                    "failed to statically map fallback Hexagon expert cache ({fb_slots} slots, {fb_bytes} bytes): {e}"
                ));
            }
        }
    }

    // 4. Release the temporary VA guard so the full contiguous reserve is free for runtime RPCs.
    if let Some(g) = guard.take() {
        mapper.unmap_region(g);
    }

    Ok(allocated)
}

/// Interleaved two-pool slab allocator holding the same temporary contiguous `va_reserve_bytes`
/// 32-bit CDSP VA guard as [`allocate_slabs_with_va_reserve`].
///
/// Allocates slabs proportionally between class 0 (small) and class 1 (large) according to
/// `plan.pool_bytes`, stepping down slab size (down to 8 slots) when approaching the VA ceiling
/// so both pools stay near the target split even when 32-bit VA is tighter than the RAM budget,
/// and falling back to guaranteed per-class floors while still holding the VA guard.
pub(crate) fn allocate_two_pool_slabs_with_va_reserve<M: DspSlabMapper>(
    mapper: &mut M,
    plan: TwoPoolBudgetPlan,
    hard_floor: [usize; 2],
    va_reserve_bytes: usize,
) -> Result<[Vec<(M::Handle, usize)>; 2], String> {
    const MIN_STEP_SLOTS: usize = 8;

    let mut guard = if va_reserve_bytes > 0 {
        Some(mapper.map_region(va_reserve_bytes, false).map_err(|e| {
            format!(
                "failed to reserve {:.1} MiB 32-bit Hexagon DSP VA headroom before two-pool expert cache: {e}",
                va_reserve_bytes as f64 / (1024.0 * 1024.0)
            )
        })?)
    } else {
        None
    };

    let mut allocated: [Vec<(M::Handle, usize)>; 2] = [Vec::new(), Vec::new()];
    let mut alloc_slots = [0usize; 2];
    let mut alloc_bytes = [0usize; 2];
    let mut rem_slots = plan.target_slots;
    let mut step_slots = [plan.slots_per_slab[0].max(1), plan.slots_per_slab[1].max(1)];
    let mut exhausted = [false; 2];
    let target_bytes = [plan.pool_bytes[0].max(1), plan.pool_bytes[1].max(1)];

    loop {
        let can0 = rem_slots[0] > 0 && !exhausted[0];
        let can1 = rem_slots[1] > 0 && !exhausted[1];
        if !can0 && !can1 {
            break;
        }
        let c = if can0 && can1 {
            // Prioritize whichever pool is below its floor first, then whichever is further
            // behind its target byte share.
            if alloc_slots[0] < plan.floor_slots[0] && alloc_slots[1] >= plan.floor_slots[1] {
                0
            } else if alloc_slots[1] < plan.floor_slots[1] && alloc_slots[0] >= plan.floor_slots[0] {
                1
            } else {
                let r0 = (alloc_bytes[0] as f64) / (target_bytes[0] as f64);
                let r1 = (alloc_bytes[1] as f64) / (target_bytes[1] as f64);
                usize::from(r1 < r0)
            }
        } else if can0 {
            0
        } else {
            1
        };

        let take = rem_slots[c].min(step_slots[c]);
        let slab_bytes = take.saturating_mul(plan.slot_strides[c]);
        match mapper.map_region(slab_bytes, true) {
            Ok(handle) => {
                allocated[c].push((handle, take));
                alloc_slots[c] = alloc_slots[c].saturating_add(take);
                alloc_bytes[c] = alloc_bytes[c].saturating_add(slab_bytes);
                rem_slots[c] -= take;
            }
            Err(_) => {
                if take <= MIN_STEP_SLOTS {
                    exhausted[c] = true;
                } else {
                    step_slots[c] = (take / 2).max(MIN_STEP_SLOTS);
                }
            }
        }
    }

    // Tight VA fallback: if either pool fell below its floor (e.g. a stepped-down slab in one
    // pool consumed VA needed by the other pool's floor), release and map guaranteed floor slabs
    // for BOTH pools (trying preferred verify floors first, then hard decode floors) while still
    // holding the VA guard.
    if alloc_slots[0] < plan.floor_slots[0] || alloc_slots[1] < plan.floor_slots[1] {
        for c in 0..2 {
            for (h, _) in allocated[c].drain(..) {
                mapper.unmap_region(h);
            }
        }
        let mut fallback_ok = false;
        for &floors in &[plan.floor_slots, hard_floor] {
            let b0 = floors[0].saturating_mul(plan.slot_strides[0]);
            let b1 = floors[1].saturating_mul(plan.slot_strides[1]);
            if let Ok(h0) = mapper.map_region(b0, true) {
                if let Ok(h1) = mapper.map_region(b1, true) {
                    allocated[0].push((h0, floors[0]));
                    allocated[1].push((h1, floors[1]));
                    fallback_ok = true;
                    break;
                }
                mapper.unmap_region(h0);
            }
        }
        if !fallback_ok {
            if let Some(g) = guard.take() {
                mapper.unmap_region(g);
            }
            return Err(format!(
                "failed to statically map fallback two-pool Hexagon expert cache (floors {}x{} + {}x{})",
                hard_floor[0], plan.slot_strides[0], hard_floor[1], plan.slot_strides[1]
            ));
        }
    }

    if let Some(g) = guard.take() {
        mapper.unmap_region(g);
    }
    Ok(allocated)
}

impl HexagonExpertCache {
    #[inline]
    pub(crate) fn slot_stride_for(max_expert_bytes: usize) -> usize {
        align_up((max_expert_bytes + 128) as u64, 4096) as usize
    }

    pub(crate) fn from_parts(
        rpc: Arc<FastRpc>,
        slabs: Vec<Qwen4RpcSlab>,
        storage: Vec<ExpertSlotStorage>,
        two_pool: Option<TwoPoolMeta>,
        engine: HexagonCacheEngine,
        total_bytes: usize,
    ) -> Self {
        Self {
            rpc,
            slabs,
            storage,
            two_pool,
            engine,
            total_bytes,
        }
    }

    pub(crate) fn new_with_max_va(
        rpc: Arc<FastRpc>,
        dsp_handle: u64,
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        max_expert_bytes: usize,
        max_va_bytes: Option<usize>,
        total_model_experts: usize,
    ) -> Result<Self, String> {
        let slot_stride = Self::slot_stride_for(max_expert_bytes);
        let slab_plan = plan_slabs(slot_stride, EXPERT_CACHE_SLAB_BYTES);

        let mut slab_slot_counts: Vec<usize> = Vec::new();
        if let Some(budget) = max_va_bytes {
            let (full_slabs, per_slab, rem_slots) =
                plan_expert_cache_slabs_for_va(budget, slot_stride, total_model_experts);
            for _ in 0..full_slabs {
                slab_slot_counts.push(per_slab);
            }
            if rem_slots > 0 {
                slab_slot_counts.push(rem_slots);
            }
        } else {
            let floor_slots = (top_k * 2).max(64).min(total_model_experts.max(1));
            let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride as u64);
            let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
            let desired = explicit
                .unwrap_or(slab_plan.budget_bytes as u64)
                .max(slot_stride as u64);
            let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
                desired,
                explicit,
                0,
                floor_bytes,
                aegon_core::mem_guard::read_mem_available_bytes(),
                aegon_core::mem_guard::mem_margin_bytes(),
            );
            if let Some((req, actual)) = clamped.explicit_clamped {
                aegon_core::mem_guard::warn_clamped_moe_cache(req, actual);
            }
            if clamped.budget_bytes < desired {
                let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
                    clamped.budget_bytes as usize,
                    slot_stride,
                    total_model_experts,
                );
                for _ in 0..full_slabs {
                    slab_slot_counts.push(per_slab);
                }
                if rem_slots > 0 {
                    slab_slot_counts.push(rem_slots);
                }
            } else {
                for _ in 0..slab_plan.max_slabs {
                    slab_slot_counts.push(slab_plan.slots_per_slab);
                }
            }
        }

        let mut slabs = Vec::new();
        let mut storage = Vec::new();
        let mut total_bytes = 0usize;

        for slots_this_slab in slab_slot_counts {
            let slab_bytes = slots_this_slab * slot_stride;
            let Ok(slab) = Self::alloc_and_map_slab(&rpc, dsp_handle, slots_this_slab, slot_stride)
            else {
                break;
            };
            let slab_idx = slabs.len();
            for i in 0..slots_this_slab {
                let off = i * slot_stride;
                storage.push(ExpertSlotStorage {
                    slab_idx,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab.ptr.add(off) },
                    dsp_va: (slab.dsp_va + off as u64) as u32,
                });
            }
            total_bytes += slab_bytes;
            slabs.push(slab);
        }

        if storage.len() < 16 {
            for s in slabs.drain(..) {
                if s.dsp_va != 0 {
                    rpc.unmap_static(s.dsp_va, s.size);
                }
                rpc.free_rpcmem(s.ptr);
            }
            storage.clear();
            total_bytes = 0;

            let fb_slots = slab_plan.fallback_slots;
            let slab = Self::alloc_and_map_slab(&rpc, dsp_handle, fb_slots, slot_stride)
                .map_err(|_| "failed to statically map fallback Hexagon expert cache".to_string())?;
            for i in 0..fb_slots {
                let off = i * slot_stride;
                storage.push(ExpertSlotStorage {
                    slab_idx: 0,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab.ptr.add(off) },
                    dsp_va: (slab.dsp_va + off as u64) as u32,
                });
            }
            total_bytes += slab.size;
            slabs.push(slab);
        }

        let cap = storage.len();
        let engine = HexagonCacheEngine::new(
            num_layers,
            num_experts,
            top_k,
            cap,
            slot_stride,
            PREFETCH_POOL_WORKERS,
        );
        Ok(Self {
            rpc,
            slabs,
            storage,
            two_pool: None,
            engine,
            total_bytes,
        })
    }

    fn plan_budget(
        max_expert_bytes: usize,
        trunk_pinned_bytes: u64,
        kv_pinned_bytes: u64,
        t2_min_bytes: u64,
        sys_mem_at_load: Option<(u64, u64)>,
    ) -> Result<(usize, PinnedBudgetPlan), String> {
        let slot_stride = Self::slot_stride_for(max_expert_bytes);
        let budget = plan_slabs_pinned_for_mem(
            slot_stride,
            EXPERT_CACHE_SLAB_BYTES,
            trunk_pinned_bytes,
            kv_pinned_bytes,
            t2_min_bytes,
            sys_mem_at_load,
        )
        .map_err(|e| e.to_string())?;
        Ok((slot_stride, budget))
    }

    fn new_with_plan(
        rpc: Arc<FastRpc>,
        dsp_handle: u64,
        weights: &WeightSource,
        cfg: &Qwen4MoeConfig,
        expert_names: &[ExpertNames],
        slot_stride: usize,
        budget: PinnedBudgetPlan,
        va_reserve_bytes: usize,
    ) -> Result<Self, String> {
        let direct_file = open_direct_expert_file_for_weights(weights)?;
        let slab_plan = budget.slab_plan;
        let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);

        // `slab_plan` already enforces the 4.25 GiB / MemAvailable-2.5 GiB pinned ceiling;
        // only allow `mem_guard` to shrink further (e.g. higher AEGON_MEM_MARGIN_MB), never expand.
        let floor_slots = (cfg.num_experts_per_tok * 2)
            .max(64)
            .min(total_model_experts.max(1));
        let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride as u64);
        let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
        let desired = (slab_plan.total_planned_bytes() as u64).max(slot_stride as u64);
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

        let effective_budget_bytes = clamped.budget_bytes.min(desired) as usize;

        if let Some((info, dtypes, key_classes)) = analyze_expert_size_classes(cfg, expert_names) {
            let large_pct_override = read_q3_pool_pct_env();
            let tp_plan = plan_two_pool_budget(
                info,
                effective_budget_bytes,
                EXPERT_CACHE_SLAB_BYTES,
                cfg.num_experts_per_tok,
                MAX_VERIFY_BATCH,
                large_pct_override,
            )?;
            let hard_floor = [
                cfg.num_experts_per_tok
                    .max(1)
                    .min(info.max_layer_experts[0].max(1))
                    .min(info.total_experts[0]),
                cfg.num_experts_per_tok
                    .max(1)
                    .min(info.max_layer_experts[1].max(1))
                    .min(info.total_experts[1]),
            ];
            let mut mapper = FastRpcSlabMapper {
                rpc: &rpc,
                dsp_handle,
            };
            let mapped = allocate_two_pool_slabs_with_va_reserve(
                &mut mapper,
                tp_plan,
                hard_floor,
                va_reserve_bytes,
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
            let layer_payload_bytes: Vec<usize> = expert_names
                .iter()
                .map(|en| en.max_payload_bytes())
                .collect();
            let t2_strides = [
                dtypes[0]
                    .record_bytes(cfg.hidden_size, cfg.moe_intermediate_size)
                    .next_multiple_of(4096)
                    .min(info.slot_strides[0]),
                dtypes[1]
                    .record_bytes(cfg.hidden_size, cfg.moe_intermediate_size)
                    .next_multiple_of(4096)
                    .min(info.slot_strides[1]),
            ];
            let ram_tier = MoeRamTier::from_env_two_class(
                cfg.num_hidden_layers,
                cfg.num_experts,
                t2_strides,
                experts_not_in_t1,
                direct_file.is_some(),
            );
            let mut engine = HexagonCacheEngine::new_two_pool(
                cfg.num_hidden_layers,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                caps,
                key_classes,
                info.slot_strides[1],
                PREFETCH_POOL_WORKERS,
                direct_file,
                ram_tier,
                layer_payload_bytes,
            );
            engine.set_mixed_expert_payloads(cfg.hidden_size, cfg.moe_intermediate_size, expert_names);
            let actual_large_pct = if total_bytes > 0 {
                100.0 * (pool_bytes[1] as f64) / (total_bytes as f64)
            } else {
                0.0
            };
            eprintln!(
                "[Qwen4-HVX] expert_cache two-pool: {}={} slots ({:.1} MiB @ {} KiB) + {}={} slots ({:.1} MiB @ {} KiB) = {} slots ({:.1} MiB, {}_pct={:.1}%)",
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
            return Ok(Self {
                rpc,
                slabs: Vec::new(),
                storage,
                two_pool: Some(TwoPoolMeta {
                    info,
                    dtypes,
                    floor_slots: eff_floors,
                    pool_slabs,
                    pool_storage,
                    pool_bytes,
                    top_k: cfg.num_experts_per_tok,
                    large_pct_override,
                }),
                engine,
                total_bytes,
            });
        }

        let (target_slots, slots_per_slab) = if clamped.budget_bytes < desired {
            let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
                clamped.budget_bytes as usize,
                slot_stride,
                total_model_experts,
            );
            (
                full_slabs
                    .saturating_mul(per_slab)
                    .saturating_add(rem_slots)
                    .min(total_model_experts),
                per_slab,
            )
        } else {
            (
                slab_plan
                    .max_slabs
                    .saturating_mul(slab_plan.slots_per_slab)
                    .saturating_add(slab_plan.remainder_slots)
                    .min(total_model_experts),
                slab_plan.slots_per_slab,
            )
        };

        let mut mapper = FastRpcSlabMapper {
            rpc: &rpc,
            dsp_handle,
        };
        let mapped_slabs = allocate_slabs_with_va_reserve(
            &mut mapper,
            target_slots,
            slots_per_slab,
            slot_stride,
            slab_plan.fallback_slots,
            va_reserve_bytes,
        )?;

        let mut slabs = Vec::with_capacity(mapped_slabs.len());
        let mut storage = Vec::with_capacity(
            mapped_slabs.iter().map(|(_, n)| *n).sum(),
        );
        let mut total_bytes = 0usize;
        for (slab, n_slots) in mapped_slabs {
            let slab_idx = slabs.len();
            for i in 0..n_slots {
                let off = i * slot_stride;
                storage.push(ExpertSlotStorage {
                    slab_idx,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab.ptr.add(off) },
                    dsp_va: (slab.dsp_va + off as u64) as u32,
                });
            }
            total_bytes = total_bytes.saturating_add(slab.size);
            slabs.push(slab);
        }

        let cap = storage.len();
        let experts_not_in_t1 = total_model_experts.saturating_sub(cap);
        let layer_payload_bytes: Vec<usize> = expert_names
            .iter()
            .map(|en| en.max_payload_bytes())
            .collect();
        let t2_slot_stride = layer_payload_bytes
            .iter()
            .copied()
            .max()
            .unwrap_or(slot_stride)
            .next_multiple_of(4096)
            .min(slot_stride);
        let ram_tier = MoeRamTier::from_env(
            cfg.num_hidden_layers,
            cfg.num_experts,
            t2_slot_stride,
            experts_not_in_t1,
            direct_file.is_some(),
        );
        let mut engine = HexagonCacheEngine::new_with_tiers(
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cap,
            slot_stride,
            PREFETCH_POOL_WORKERS,
            direct_file,
            ram_tier,
            layer_payload_bytes,
        );
        engine.set_mixed_expert_payloads(cfg.hidden_size, cfg.moe_intermediate_size, expert_names);
        Ok(Self {
            rpc,
            slabs,
            storage,
            two_pool: None,
            engine,
            total_bytes,
        })
    }

    fn alloc_and_map_slab(
        rpc: &FastRpc,
        dsp_handle: u64,
        slots: usize,
        slot_stride: usize,
    ) -> Result<Qwen4RpcSlab, String> {
        let slab_bytes = slots.saturating_mul(slot_stride);
        if slab_bytes == 0 {
            return Err("cannot allocate zero-sized expert cache slab".into());
        }
        let ptr = rpc.alloc_rpcmem(slab_bytes)?;
        unsafe { std::ptr::write_bytes(ptr, 0, slab_bytes) };
        let fd = match rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: ptr.cast(),
                n_len: slab_bytes,
            },
        }];
        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
        let rva = match rpc.map_static(fd, ptr as u64, slab_bytes) {
            Ok(rva) if rva != 0 && rva.saturating_add(slab_bytes as u64) <= u32::MAX as u64 => rva,
            Ok(rva) => {
                if rva != 0 {
                    rpc.unmap_static(rva, slab_bytes);
                }
                rpc.free_rpcmem(ptr);
                return Err(format!(
                    "failed to statically map {slab_bytes}-byte Hexagon expert cache slab in 32-bit VA"
                ));
            }
            Err(e) => {
                rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        Ok(Qwen4RpcSlab {
            ptr,
            size: slab_bytes,
            dsp_va: rva,
        })
    }

    pub(crate) fn two_pool_info(&self) -> Option<([ExpertDType; 2], [usize; 2], [usize; 2], [usize; 2])> {
        let meta = self.two_pool.as_ref()?;
        Some((
            meta.dtypes,
            [meta.pool_storage[0].len(), meta.pool_storage[1].len()],
            meta.pool_bytes,
            meta.info.max_layer_experts,
        ))
    }

    pub(crate) fn two_pool_stats(&self) -> Option<([ExpertDType; 2], [usize; 2], [usize; 2], [CacheStats; 2])> {
        let meta = self.two_pool.as_ref()?;
        let cs = self.engine.cache.class_stats()?;
        Some((
            meta.dtypes,
            [meta.pool_storage[0].len(), meta.pool_storage[1].len()],
            meta.pool_bytes,
            cs,
        ))
    }

    /// Release at least `release_bytes` of statically mapped CDSP VA from the tail of the
    /// expert cache so a drafter can map into the 32-bit CDSP window.
    ///
    /// Drains all in-flight prefetches first, drops whole slabs, re-allocates a smaller
    /// remainder slab when dropping whole slabs over-frees by at least one slot, preserves all
    /// surviving hot experts in kept slabs, and marks dropped-slab experts absent.
    /// Returns an error without modifying the cache if keeping `min_slots` (or per-class floors
    /// in two-pool mode) is impossible.
    pub(crate) fn release_va(
        &mut self,
        dsp_handle: u64,
        release_bytes: usize,
        min_slots: usize,
        total_model_experts: usize,
    ) -> Result<usize, String> {
        if release_bytes == 0 {
            return Ok(0);
        }
        if self.two_pool.is_some() {
            return self.release_va_two_pool(dsp_handle, release_bytes, min_slots);
        }
        let slot_stride = self.engine.slot_stride;
        let cur_slots = self.storage.len();
        let release_slots = release_bytes.div_ceil(slot_stride);
        if cur_slots.saturating_sub(release_slots) < min_slots {
            return Err(format!(
                "cannot release {:.2} MiB ({} slots) from Hexagon expert cache: have {} slots ({:.2} MiB), need >= {} slots ({:.2} MiB)",
                release_bytes as f64 / 1048576.0,
                release_slots,
                cur_slots,
                self.total_bytes as f64 / 1048576.0,
                min_slots,
                (min_slots * slot_stride) as f64 / 1048576.0,
            ));
        }

        // Stop all background prefetch workers before unmapping any slab.
        self.engine.drain_prefetches();

        let mut freed_bytes = 0usize;
        while freed_bytes < release_bytes {
            let Some(slab) = self.slabs.pop() else {
                break;
            };
            let slab_slots = slab.size / slot_stride;
            self.rpc.unmap_static(slab.dsp_va, slab.size);
            self.rpc.free_rpcmem(slab.ptr);
            self.total_bytes = self.total_bytes.saturating_sub(slab.size);
            let new_len = self.storage.len().saturating_sub(slab_slots);
            self.storage.truncate(new_len);
            freed_bytes = freed_bytes.saturating_add(slab.size);
        }

        let kept_slots = self.storage.len();

        // If dropping whole slabs freed more than needed, re-allocate a smaller remainder slab
        // so we waste < 1 slot instead of up to a whole EXPERT_CACHE_SLAB_BYTES slab.
        let over_freed = freed_bytes.saturating_sub(release_bytes);
        let mut rem_slots = (over_freed / slot_stride)
            .min(total_model_experts.saturating_sub(kept_slots));
        let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / slot_stride).max(1);
        while rem_slots > 0 {
            let take = rem_slots.min(slots_per_slab);
            match Self::alloc_and_map_slab(&self.rpc, dsp_handle, take, slot_stride) {
                Ok(slab) => {
                    let slab_idx = self.slabs.len();
                    for i in 0..take {
                        let off = i * slot_stride;
                        self.storage.push(ExpertSlotStorage {
                            slab_idx,
                            offset: off,
                            stride: slot_stride,
                            ptr: unsafe { slab.ptr.add(off) },
                            dsp_va: (slab.dsp_va + off as u64) as u32,
                        });
                    }
                    self.total_bytes = self.total_bytes.saturating_add(slab.size);
                    freed_bytes = freed_bytes.saturating_sub(slab.size);
                    self.slabs.push(slab);
                    rem_slots -= take;
                }
                Err(_) => break,
            }
        }

        self.engine.resize_slots(kept_slots, self.storage.len());
        if self.storage.len() < min_slots {
            return Err(format!(
                "Hexagon expert cache fell below minimum {min_slots} slots after remainder allocation (have {})",
                self.storage.len()
            ));
        }
        Ok(freed_bytes)
    }

    fn release_va_two_pool(
        &mut self,
        dsp_handle: u64,
        release_bytes: usize,
        min_slots: usize,
    ) -> Result<usize, String> {
        let meta = self.two_pool.as_mut().unwrap();
        let strides = meta.info.slot_strides;
        let floors = meta.floor_slots;
        let old_caps = [meta.pool_storage[0].len(), meta.pool_storage[1].len()];
        let surplus_slots = [
            old_caps[0].saturating_sub(floors[0]),
            old_caps[1].saturating_sub(floors[1]),
        ];
        let surplus_bytes = [
            surplus_slots[0].saturating_mul(strides[0]),
            surplus_slots[1].saturating_mul(strides[1]),
        ];
        let max_releasable = surplus_bytes[0].saturating_add(surplus_bytes[1]);
        if release_bytes > max_releasable {
            return Err(format!(
                "cannot release {:.2} MiB from two-pool Hexagon expert cache: max releasable above per-class floors ({}+{}) is {:.2} MiB",
                release_bytes as f64 / 1048576.0,
                floors[0],
                floors[1],
                max_releasable as f64 / 1048576.0,
            ));
        }

        // Partition the byte reduction across both pools proportionally to their surplus above floor.
        let mut target_drop_bytes = [0usize; 2];
        if max_releasable > 0 {
            let d1 = ((release_bytes as f64) * (surplus_bytes[1] as f64) / (max_releasable as f64))
                .round() as usize;
            target_drop_bytes[1] = d1.min(surplus_bytes[1]);
            target_drop_bytes[0] = release_bytes.saturating_sub(target_drop_bytes[1]).min(surplus_bytes[0]);
            if target_drop_bytes[0] + target_drop_bytes[1] < release_bytes {
                let rem = release_bytes - (target_drop_bytes[0] + target_drop_bytes[1]);
                target_drop_bytes[1] = (target_drop_bytes[1] + rem).min(surplus_bytes[1]);
            }
        }
        let target_drop_slots = [
            target_drop_bytes[0].div_ceil(strides[0]).min(surplus_slots[0]),
            target_drop_bytes[1].div_ceil(strides[1]).min(surplus_slots[1]),
        ];
        let target_keep_slots = [
            old_caps[0].saturating_sub(target_drop_slots[0]),
            old_caps[1].saturating_sub(target_drop_slots[1]),
        ];
        if target_keep_slots[0] + target_keep_slots[1] < min_slots {
            return Err(format!(
                "cannot release {:.2} MiB from two-pool Hexagon expert cache: would leave {} slots < min_slots {}",
                release_bytes as f64 / 1048576.0,
                target_keep_slots[0] + target_keep_slots[1],
                min_slots,
            ));
        }

        self.engine.drain_prefetches();
        let meta = self.two_pool.as_mut().unwrap();
        let mut kept_caps = old_caps;
        let mut freed_bytes = 0usize;

        for c in 0..2 {
            let stride = strides[c];
            let target_keep = target_keep_slots[c];
            while meta.pool_storage[c].len() > target_keep {
                let Some((slab, n_slots)) = meta.pool_slabs[c].pop() else {
                    break;
                };
                self.rpc.unmap_static(slab.dsp_va, slab.size);
                self.rpc.free_rpcmem(slab.ptr);
                meta.pool_bytes[c] = meta.pool_bytes[c].saturating_sub(slab.size);
                self.total_bytes = self.total_bytes.saturating_sub(slab.size);
                let new_len = meta.pool_storage[c].len().saturating_sub(n_slots);
                meta.pool_storage[c].truncate(new_len);
                freed_bytes = freed_bytes.saturating_add(slab.size);
            }
            kept_caps[c] = meta.pool_storage[c].len();

            // Re-allocate a smaller remainder slab if popping a whole slab over-freed below target_keep.
            let mut rem_slots = target_keep.saturating_sub(kept_caps[c]);
            let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / stride).max(1);
            while rem_slots > 0 {
                let take = rem_slots.min(slots_per_slab);
                match Self::alloc_and_map_slab(&self.rpc, dsp_handle, take, stride) {
                    Ok(slab) => {
                        let slab_idx = meta.pool_slabs[c].len();
                        for i in 0..take {
                            let off = i * stride;
                            meta.pool_storage[c].push(ExpertSlotStorage {
                                slab_idx,
                                offset: off,
                                stride,
                                ptr: unsafe { slab.ptr.add(off) },
                                dsp_va: (slab.dsp_va + off as u64) as u32,
                            });
                        }
                        meta.pool_bytes[c] = meta.pool_bytes[c].saturating_add(slab.size);
                        self.total_bytes = self.total_bytes.saturating_add(slab.size);
                        freed_bytes = freed_bytes.saturating_sub(slab.size);
                        meta.pool_slabs[c].push((slab, take));
                        rem_slots -= take;
                    }
                    Err(_) => break,
                }
            }
        }

        let new_caps = [meta.pool_storage[0].len(), meta.pool_storage[1].len()];
        self.storage.clear();
        self.storage.extend_from_slice(&meta.pool_storage[0]);
        self.storage.extend_from_slice(&meta.pool_storage[1]);
        self.engine.resize_two_pool_slots(old_caps, kept_caps, new_caps);

        if new_caps[0] < floors[0] || new_caps[1] < floors[1] || self.storage.len() < min_slots {
            return Err(format!(
                "two-pool Hexagon expert cache fell below floor after remainder allocation (have {}+{}, floors {}+{})",
                new_caps[0], new_caps[1], floors[0], floors[1]
            ));
        }
        Ok(freed_bytes)
    }

    /// Re-grow expert cache slabs up to `target_max_va_bytes` (capped at `total_model_experts`)
    /// when a drafter fails to load or is detached. Preserves all currently cached experts.
    pub(crate) fn restore_va(
        &mut self,
        dsp_handle: u64,
        target_max_va_bytes: usize,
        total_model_experts: usize,
    ) -> usize {
        if self.two_pool.is_some() {
            return self.restore_va_two_pool(dsp_handle, target_max_va_bytes);
        }
        let slot_stride = self.engine.slot_stride;
        if slot_stride == 0 {
            return 0;
        }
        let target_slots = (target_max_va_bytes / slot_stride).min(total_model_experts);
        if self.storage.len() >= target_slots {
            return 0;
        }

        self.engine.drain_prefetches();
        let kept_slots = self.storage.len();
        let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / slot_stride).max(1);
        let mut need_slots = target_slots - kept_slots;
        let mut added_bytes = 0usize;

        while need_slots > 0 {
            let take = need_slots.min(slots_per_slab);
            match Self::alloc_and_map_slab(&self.rpc, dsp_handle, take, slot_stride) {
                Ok(slab) => {
                    let slab_idx = self.slabs.len();
                    for i in 0..take {
                        let off = i * slot_stride;
                        self.storage.push(ExpertSlotStorage {
                            slab_idx,
                            offset: off,
                            stride: slot_stride,
                            ptr: unsafe { slab.ptr.add(off) },
                            dsp_va: (slab.dsp_va + off as u64) as u32,
                        });
                    }
                    self.total_bytes = self.total_bytes.saturating_add(slab.size);
                    added_bytes = added_bytes.saturating_add(slab.size);
                    self.slabs.push(slab);
                    need_slots -= take;
                }
                Err(_) => break,
            }
        }

        if self.storage.len() != kept_slots {
            self.engine.resize_slots(kept_slots, self.storage.len());
        }
        added_bytes
    }

    fn restore_va_two_pool(&mut self, dsp_handle: u64, target_max_va_bytes: usize) -> usize {
        let (info, top_k, pct_override, old_caps) = {
            let meta = self.two_pool.as_ref().unwrap();
            (
                meta.info,
                meta.top_k,
                meta.large_pct_override,
                [meta.pool_storage[0].len(), meta.pool_storage[1].len()],
            )
        };
        let Ok(plan) = plan_two_pool_budget(
            info,
            target_max_va_bytes,
            EXPERT_CACHE_SLAB_BYTES,
            top_k,
            MAX_VERIFY_BATCH,
            pct_override,
        ) else {
            return 0;
        };
        let target_caps = [
            plan.target_slots[0].max(old_caps[0]),
            plan.target_slots[1].max(old_caps[1]),
        ];
        if target_caps == old_caps {
            return 0;
        }

        self.engine.drain_prefetches();
        let meta = self.two_pool.as_mut().unwrap();
        let mut added_bytes = 0usize;
        for c in 0..2 {
            let stride = info.slot_strides[c];
            let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / stride).max(1);
            let mut need = target_caps[c].saturating_sub(meta.pool_storage[c].len());
            while need > 0 {
                let take = need.min(slots_per_slab);
                match Self::alloc_and_map_slab(&self.rpc, dsp_handle, take, stride) {
                    Ok(slab) => {
                        let slab_idx = meta.pool_slabs[c].len();
                        for i in 0..take {
                            let off = i * stride;
                            meta.pool_storage[c].push(ExpertSlotStorage {
                                slab_idx,
                                offset: off,
                                stride,
                                ptr: unsafe { slab.ptr.add(off) },
                                dsp_va: (slab.dsp_va + off as u64) as u32,
                            });
                        }
                        meta.pool_bytes[c] = meta.pool_bytes[c].saturating_add(slab.size);
                        self.total_bytes = self.total_bytes.saturating_add(slab.size);
                        added_bytes = added_bytes.saturating_add(slab.size);
                        meta.pool_slabs[c].push((slab, take));
                        need -= take;
                    }
                    Err(_) => break,
                }
            }
        }

        let new_caps = [meta.pool_storage[0].len(), meta.pool_storage[1].len()];
        if new_caps != old_caps {
            self.storage.clear();
            self.storage.extend_from_slice(&meta.pool_storage[0]);
            self.storage.extend_from_slice(&meta.pool_storage[1]);
            self.engine.resize_two_pool_slots(old_caps, old_caps, new_caps);
        }
        added_bytes
    }
}

impl MoeExpertStore for HexagonExpertCache {
    #[inline]
    fn slot_stride(&self) -> usize {
        self.engine.slot_stride
    }

    #[inline]
    fn slot_count(&self) -> usize {
        self.engine.capacity()
    }

    #[inline]
    fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    fn stats(&self) -> CacheStats {
        self.engine.stats()
    }

    #[inline]
    fn direct_pool(&self) -> Option<&PrefetchPool> {
        self.engine.direct_pool()
    }

    #[inline]
    fn direct_io_stats(&self) -> Option<(&'static str, DirectIoStatsSnapshot)> {
        self.engine.direct_io_stats()
    }

    #[inline]
    fn ram_tier_stats(&self) -> Option<RamTierStats> {
        self.engine.ram_tier_stats()
    }

    #[inline]
    fn les_stats(&self) -> (PrefetchLesStats, usize, usize, aegon_core::moe_prefetch::PrefetchGateConfig) {
        let t1_prot = self.engine.cache.pred_protected_count();
        let t2_prot = self
            .engine
            .ram_tier
            .as_ref()
            .map(|t| t.pred_protected_count())
            .unwrap_or(0);
        (self.engine.les_stats, t1_prot, t2_prot, self.engine.gate.cfg)
    }

    #[inline]
    fn check_t2_pressure_now(&self, pinned_bytes: u64) -> usize {
        self.engine.check_t2_pressure_now(pinned_bytes)
    }

    #[inline]
    fn maybe_check_t2_pressure(&self, pinned_bytes: u64) -> usize {
        self.engine.maybe_check_t2_pressure(pinned_bytes)
    }

    fn plan_decode_layer<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        top_idx: &[u32],
        top_w: &[f32],
    ) -> Result<LayerExpertPlan<'a>, String> {
        self.engine
            .plan_decode_layer(&self.storage, weights, layer, en, top_idx, top_w)
    }

    fn plan_grouped_batch<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.engine
            .plan_grouped_batch(&self.storage, weights, layer, en, routes, top_k)
    }

    fn hint_next_layer_experts(
        &mut self,
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted_eids: &[u32],
    ) -> usize {
        self.engine.hint_next_layer_experts(
            &self.storage,
            weights,
            next_layer,
            next_en,
            predicted_eids,
        )
    }

    fn hint_next_layer_experts_gated(
        &mut self,
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted: &[(u32, f32)],
    ) -> usize {
        let df = self.engine.direct_file.clone();
        self.engine.submit_prefetches_gated(
            &self.storage,
            next_layer,
            predicted,
            next_en.stripe_spec(),
            true,
            |eid| build_prefetch_src(weights, next_layer, next_en, eid, df.as_ref()),
        )
    }

    fn submit_warmup_prefetches(
        &mut self,
        weights: &WeightSource,
        expert_names: &[ExpertNames],
        per_layer_preds: &[Vec<(u32, f32)>],
    ) -> usize {
        let df = self.engine.direct_file.clone();
        self.engine
            .submit_warmup_prefetches(&self.storage, per_layer_preds, |layer, eid| {
                let en = expert_names.get(layer)?;
                let (src, payload_bytes) =
                    build_prefetch_src(weights, layer, en, eid, df.as_ref())?;
                Some((src, payload_bytes, en.stripe_spec()))
            })
    }

    fn drain_prefetches(&mut self) {
        self.engine.drain_prefetches();
    }
}

impl Drop for HexagonExpertCache {
    fn drop(&mut self) {
        // Protocol step 5: drain all background PrefetchPool workers BEFORE unmapping/freeing slabs!
        self.engine.drain_prefetches();
        for s in &self.slabs {
            if s.dsp_va != 0 {
                self.rpc.unmap_static(s.dsp_va, s.size);
            }
            self.rpc.free_rpcmem(s.ptr);
        }
        if let Some(meta) = self.two_pool.take() {
            for slabs_c in meta.pool_slabs {
                for (s, _) in slabs_c {
                    if s.dsp_va != 0 {
                        self.rpc.unmap_static(s.dsp_va, s.size);
                    }
                    self.rpc.free_rpcmem(s.ptr);
                }
            }
        }
    }
}

struct PleLayerWeights {
    key_proj: String,
    value_proj: String,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

pub(crate) struct ExpertNames {
    pub(crate) is_aegon_q2g32: bool,
    pub(crate) is_aegon_q2g64: bool,
    pub(crate) is_aegon_3d: bool,
    pub(crate) aegon_homo_dtype: Option<ExpertDType>,
    pub(crate) aegon_mixed_dtypes: Option<Vec<ExpertDType>>,
    pub(crate) exp_fmt: u32,
    pub(crate) down_fmt: u32,
    pub(crate) hs: usize,
    pub(crate) inter: usize,
    pub(crate) exps_had_log2: u32,
    pub(crate) gate: String,
    pub(crate) up: String,
    pub(crate) down: String,
    pub(crate) gate_is_q4k: bool,
    pub(crate) up_is_q4k: bool,
    pub(crate) down_is_q4k: bool,
    pub(crate) gate_bytes: usize,
    pub(crate) up_bytes: usize,
    pub(crate) down_bytes: usize,
}

impl ExpertNames {
    #[inline]
    pub(crate) fn is_aegon(&self) -> bool {
        self.aegon_homo_dtype.is_some()
            || self.aegon_mixed_dtypes.is_some()
            || self.is_aegon_q2g32
            || self.is_aegon_q2g64
    }

    #[inline]
    pub(crate) fn is_aegon_mixed(&self) -> bool {
        self.aegon_mixed_dtypes.is_some()
    }

    #[inline]
    pub(crate) fn aegon_homogeneous_dtype(&self) -> Option<ExpertDType> {
        if let Some(dt) = self.aegon_homo_dtype {
            Some(dt)
        } else if self.aegon_mixed_dtypes.is_some() {
            None
        } else if self.is_aegon_q2g64 {
            Some(ExpertDType::Q2G64)
        } else if self.is_aegon_q2g32 {
            Some(ExpertDType::Q2G32)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn expert_dtype(&self, eid: u32) -> Option<ExpertDType> {
        if let Some(dt) = self.aegon_homo_dtype {
            Some(dt)
        } else if let Some(ref dts) = self.aegon_mixed_dtypes {
            dts.get(eid as usize).copied()
        } else if self.is_aegon_q2g64 {
            Some(ExpertDType::Q2G64)
        } else if self.is_aegon_q2g32 {
            Some(ExpertDType::Q2G32)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn max_payload_bytes(&self) -> usize {
        if let Some(ref dts) = self.aegon_mixed_dtypes {
            dts.iter()
                .map(|dt| dt.record_bytes(self.hs, self.inter))
                .max()
                .unwrap_or(0)
        } else {
            self.gate_bytes + self.up_bytes + self.down_bytes
        }
    }

    #[inline]
    pub(crate) fn stripe_spec(&self) -> ExpertStripeSpec {
        ExpertStripeSpec {
            exp_fmt: self.exp_fmt,
            down_fmt: self.down_fmt,
            hs: self.hs,
            inter: self.inter,
            gate_bytes: self.gate_bytes,
            up_bytes: self.up_bytes,
            down_bytes: self.down_bytes,
        }
    }
}

fn inspect_layer_experts(
    weights: &WeightSource,
    cfg: &Qwen4MoeConfig,
    layer: usize,
) -> Result<ExpertNames, String> {
    let p = format!("blk.{layer}");
    let g_name = format!("{p}.ffn_gate_exps.weight");
    let u_name = format!("{p}.ffn_up_exps.weight");
    let d_name = format!("{p}.ffn_down_exps.weight");
    if weights.has_aegon_experts(layer) {
        let dtypes = weights.layer_expert_dtypes(layer)?;
        if dtypes.is_empty() {
            return Err(format!("layer {layer} has empty .aegon expert table"));
        }
        if dtypes.len() != cfg.num_experts {
            return Err(format!(
                "layer {layer} expert count {} != config num_experts {}",
                dtypes.len(),
                cfg.num_experts
            ));
        }
        for (eid, &dt) in dtypes.iter().enumerate() {
            if dt == ExpertDType::Q4G32 {
                return Err(format!(
                    "Hexagon Qwen4 MoE does not support Q4_G32 routed expert ({layer}, {eid})"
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
        let exps_had_log2 = validate_had_log2(&exp_key, raw_had, cfg.hidden_size)?;
        validate_had_log2(&exp_key, exps_had_log2, cfg.moe_intermediate_size)?;

        if homogeneous {
            let g_bytes = first_dt.gate_bytes(cfg.hidden_size, cfg.moe_intermediate_size);
            let d_bytes = first_dt.down_bytes(cfg.hidden_size, cfg.moe_intermediate_size);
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
                hs: cfg.hidden_size,
                inter: cfg.moe_intermediate_size,
                exps_had_log2,
                gate: g_name,
                up: u_name,
                down: d_name,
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
                hs: cfg.hidden_size,
                inter: cfg.moe_intermediate_size,
                exps_had_log2,
                gate: g_name,
                up: u_name,
                down: d_name,
                gate_is_q4k: false,
                up_is_q4k: false,
                down_is_q4k: false,
                gate_bytes: 0,
                up_bytes: 0,
                down_bytes: 0,
            })
        }
    } else {
        let inspect_exp = |name: &str| -> Result<(bool, usize), String> {
            match weights.expert_matrix(name, 0)? {
                TensorView::Gguf {
                    ggml_type: aegon_core::gguf::GgmlType::Q2K,
                    bytes,
                    ..
                } => Ok((false, bytes.len())),
                TensorView::Gguf {
                    ggml_type: aegon_core::gguf::GgmlType::Q4K,
                    bytes,
                    ..
                } => Ok((true, bytes.len())),
                TensorView::Gguf { ggml_type, .. } => Err(format!(
                    "Hexagon Qwen4 MoE unsupported expert quant {ggml_type:?} in {name}"
                )),
                _ => Err(format!("expected GGUF tensor for {name}")),
            }
        };
        let (gate_is_q4k, gate_bytes) = inspect_exp(&g_name)?;
        let (up_is_q4k, up_bytes) = inspect_exp(&u_name)?;
        let (down_is_q4k, down_bytes) = inspect_exp(&d_name)?;
        Ok(ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: false,
            is_aegon_3d: false,
            aegon_homo_dtype: None,
            aegon_mixed_dtypes: None,
            exp_fmt: 0,
            down_fmt: 0,
            hs: cfg.hidden_size,
            inter: cfg.moe_intermediate_size,
            exps_had_log2: 0,
            gate: g_name,
            up: u_name,
            down: d_name,
            gate_is_q4k,
            up_is_q4k,
            down_is_q4k,
            gate_bytes,
            up_bytes,
            down_bytes,
        })
    }
}

pub struct Qwen4MoeHexagonModel {
    pub weights: WeightSource,
    pub cfg: Qwen4MoeConfig,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    dsp_lease: DspResourceLease,
    slabs: Vec<Qwen4RpcSlab>,
    layer_descs: Vec<Qwen4LayerDesc>,
    expert_names: Vec<ExpertNames>,
    max_expert_bytes: usize,
    ple_weights: Vec<Option<PleLayerWeights>>,
    output_hc_norm: Vec<f32>,
    output_hc_down: String,
    output_hc_up: String,
    lm_head_name: String,
    lm_head_ptr: *mut u8,
    lm_head_size: usize,
    lm_head_dsp_va: u64,
    lm_head_sc_off: u32,
    kv_format: KvFormat,
    pub state_layout: Qwen4MoeHexStateLayout,
    state_total_bytes: usize,
    layer_snap_offs: Vec<(u32, u32)>,
    snap_step_stride: usize,
    restore_entries: Vec<Qwen4RestoreEntry>,
    can_batch_method16: bool,
    inv_freq: Vec<f32>,
    mem_at_load: Option<(u64, u64)>,
}

unsafe impl Send for Qwen4MoeHexagonModel {}
unsafe impl Sync for Qwen4MoeHexagonModel {}

/// Metadata-only upper estimate of Hexagon pinned `rpcmem` bytes required by a
/// Validate that `cfg` fits the fixed `g_l2_scratch` and `g_q4_*` buffers in the
/// Hexagon v75 Qwen4 MoE trunk (`run_qwen4_trunk_inplace`) and expert kernels.
pub fn validate_qwen4_moe_hexagon_config(cfg: &Qwen4MoeConfig) -> Result<(), String> {
    if cfg.num_hidden_layers == 0 {
        return Err("Hexagon Qwen4 MoE requires num_hidden_layers > 0".into());
    }
    if cfg.hidden_size == 0 || cfg.hidden_size > 2048 || cfg.hidden_size % 512 != 0 {
        return Err(format!(
            "Hexagon Qwen4 MoE requires hidden_size in 512..=2048 (multiple of 512), got {}",
            cfg.hidden_size
        ));
    }
    if cfg.hc_count == 0 || cfg.hc_count > 4 {
        return Err(format!(
            "Hexagon Qwen4 MoE requires hc_count in 1..=4, got {}",
            cfg.hc_count
        ));
    }
    if cfg.hc_hidden_size() > 8192 {
        return Err(format!(
            "Hexagon Qwen4 MoE requires hc_count*hidden_size <= 8192, got {}",
            cfg.hc_hidden_size()
        ));
    }
    if cfg.hc_lowrank == 0
        || cfg.hc_lowrank.saturating_add(cfg.hc_count) > 1024
        || cfg.hc_lowrank % 256 != 0
    {
        return Err(format!(
            "Hexagon Qwen4 MoE requires hc_lowrank > 0 (multiple of 256) with hc_lowrank+hc_count <= 1024, got hc_lowrank={} hc_count={}",
            cfg.hc_lowrank, cfg.hc_count
        ));
    }
    if cfg.num_experts == 0 || cfg.num_experts > 1024 {
        return Err(format!(
            "Hexagon Qwen4 MoE requires num_experts in 1..=1024, got {}",
            cfg.num_experts
        ));
    }
    if cfg.num_experts_per_tok == 0
        || cfg.num_experts_per_tok > 16
        || cfg.num_experts_per_tok > cfg.num_experts
    {
        return Err(format!(
            "Hexagon Qwen4 MoE requires num_experts_per_tok in 1..=min(16, num_experts={}), got {}",
            cfg.num_experts, cfg.num_experts_per_tok
        ));
    }
    if cfg.moe_intermediate_size == 0
        || cfg.moe_intermediate_size > 2048
        || cfg.moe_intermediate_size % 256 != 0
    {
        return Err(format!(
            "Hexagon Qwen4 MoE requires moe_intermediate_size in 256..=2048 (multiple of 256), got {}",
            cfg.moe_intermediate_size
        ));
    }
    if cfg.shared_expert_intermediate_size > 2048
        || cfg.shared_expert_intermediate_size % 256 != 0
    {
        return Err(format!(
            "Hexagon Qwen4 MoE trunk scratch requires shared_expert_intermediate_size <= 2048 (multiple of 256), got {}",
            cfg.shared_expert_intermediate_size
        ));
    }

    let has_full = (0..cfg.num_hidden_layers).any(|l| !cfg.is_recurrent(l));
    if has_full {
        if cfg.num_key_value_heads == 0
            || cfg.num_attention_heads < cfg.num_key_value_heads
            || cfg.num_attention_heads % cfg.num_key_value_heads != 0
        {
            return Err(format!(
                "Hexagon Qwen4 MoE requires num_attention_heads ({}) divisible by num_key_value_heads ({}) > 0",
                cfg.num_attention_heads, cfg.num_key_value_heads
            ));
        }
        if cfg.head_dim == 0 || cfg.head_dim > 512 || cfg.head_dim % 64 != 0 {
            return Err(format!(
                "Hexagon Qwen4 MoE requires head_dim in 64..=512 (multiple of 64), got {}",
                cfg.head_dim
            ));
        }
        if cfg.rotary_dim > cfg.head_dim || cfg.rotary_dim > 128 || cfg.rotary_dim % 2 != 0 {
            return Err(format!(
                "Hexagon Qwen4 MoE requires even rotary_dim <= min(head_dim, 128), got rotary_dim={} head_dim={}",
                cfg.rotary_dim, cfg.head_dim
            ));
        }
        let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
        let kv_dim = cfg.num_key_value_heads.saturating_mul(cfg.head_dim);
        if q_dim == 0 || q_dim > 4096 || q_dim % 512 != 0 {
            return Err(format!(
                "Hexagon Qwen4 MoE trunk scratch requires q_dim=n_heads*head_dim in 512..=4096 (multiple of 512), got {q_dim}"
            ));
        }
        if kv_dim == 0 || kv_dim > 2048 {
            return Err(format!(
                "Hexagon Qwen4 MoE trunk scratch requires kv_dim=n_kv*head_dim in 1..=2048, got {kv_dim}"
            ));
        }
    }

    let has_rec = (0..cfg.num_hidden_layers).any(|l| cfg.is_recurrent(l));
    if has_rec {
        if cfg.ssm_conv_kernel < 1 {
            return Err(format!(
                "Hexagon Qwen4 MoE DeltaNet requires ssm_conv_kernel >= 1, got {}",
                cfg.ssm_conv_kernel
            ));
        }
        if cfg.ssm_num_k_heads == 0
            || cfg.ssm_num_v_heads == 0
            || cfg.ssm_num_v_heads > 32
            || cfg.ssm_state_size == 0
        {
            return Err(format!(
                "Hexagon Qwen4 MoE DeltaNet requires ssm_num_k_heads>0, ssm_num_v_heads in 1..=32, ssm_state_size>0 (got k={} v={} d_k={})",
                cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_state_size
            ));
        }
        let inner = cfg.ssm_inner_size;
        if inner == 0
            || inner > 4096
            || inner % 256 != 0
            || inner % cfg.ssm_num_v_heads != 0
        {
            return Err(format!(
                "Hexagon Qwen4 MoE DeltaNet trunk scratch requires ssm_inner_size in 256..=4096 (multiple of 256 and ssm_num_v_heads={}), got {inner}",
                cfg.ssm_num_v_heads
            ));
        }
        let qk_dim = cfg.ssm_num_k_heads.saturating_mul(cfg.ssm_state_size);
        let qkv_dim = qk_dim.saturating_mul(2).saturating_add(inner);
        if qkv_dim > 8192 || qkv_dim.saturating_add(inner) > 12288 {
            return Err(format!(
                "Hexagon Qwen4 MoE DeltaNet trunk scratch requires qkv_dim <= 8192 and qkv_dim+ssm_inner_size <= 12288 (got qkv_dim={qkv_dim}, inner={inner})"
            ));
        }
    }

    Ok(())
}

struct Qwen4MoeWeightBreakdown {
    trunk_plus_lm_bytes: u64,
    lm_head_bytes: u64,
    max_expert_bytes: usize,
    total_model_experts: usize,
    slot_stride: u64,
    floor_bytes: u64,
    min_cache_bytes: u64,
    max_model_bytes: u64,
}

fn qwen4_moe_static_weight_breakdown(
    weights: &WeightSource,
    cfg: &Qwen4MoeConfig,
) -> Result<Qwen4MoeWeightBreakdown, String> {
    let hs = cfg.hidden_size;
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let sh_inter = cfg.shared_expert_intermediate_size;
    let lm_head_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };

    let alloc_f32 = |cur: &mut u64, name: &str| -> Result<(), String> {
        let len = weights.f32_vec_bytes(name)? as u64;
        *cur = align_up(*cur, DATA_ALIGN);
        *cur += len;
        Ok(())
    };
    let alloc_q4_hc = |cur: &mut u64, name: &str| -> Result<(), String> {
        let len = weights.q4_soa_size_bytes(name)? as u64;
        *cur = align_up(*cur, DATA_ALIGN);
        *cur += len;
        Ok(())
    };

    let mut trunk_plus_lm_bytes = 0u64;
    let mut max_expert_bytes = 0usize;
    let mut start = 0usize;
    while start < cfg.num_hidden_layers {
        let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
        let mut cursor = 0u64;
        for l in start..end {
            let p = format!("blk.{l}");
            let is_full = !cfg.is_recurrent(l);
            alloc_f32(&mut cursor, &format!("{p}.hc_attn_norm.weight"))?;
            alloc_q4_hc(&mut cursor, &format!("{p}.hc_attn_down_inject.weight"))?;
            alloc_q4_hc(&mut cursor, &format!("{p}.hc_attn_up.weight"))?;
            if !is_full {
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_qkv_gate.weight"), qkv_dim + inner, hs)?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_beta_alpha.weight"))?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ssm_out.weight"), hs, inner)?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
            } else {
                alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_q.weight"), q_dim * 2, hs)?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_k.weight"), kv_dim, hs)?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_v.weight"), kv_dim, hs)?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_output.weight"), hs, q_dim)?;
            }
            alloc_f32(&mut cursor, &format!("{p}.hc_ffn_norm.weight"))?;
            alloc_q4_hc(&mut cursor, &format!("{p}.hc_ffn_down_inject.weight"))?;
            alloc_q4_hc(&mut cursor, &format!("{p}.hc_ffn_up.weight"))?;
            alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp.weight"))?;
            alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp_shexp.weight"))?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_gate_shexp.weight"), sh_inter, hs)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_up_shexp.weight"), sh_inter, hs)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_down_shexp.weight"), hs, sh_inter)?;

            if weights.has_aegon_experts(l) {
                let dtypes = weights.layer_expert_dtypes(l)?;
                for dt in dtypes {
                    max_expert_bytes = max_expert_bytes.max(dt.record_bytes(hs, cfg.moe_intermediate_size));
                }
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
        trunk_plus_lm_bytes = trunk_plus_lm_bytes.saturating_add(align_up(cursor, 4096));
        start = end;
    }
    max_expert_bytes = max_expert_bytes
        .max(weights.max_expert_bytes())
        .max(weights.max_expert_padded_bytes());

    let lm_head_dsp_ok = weights.hadamard_log2(lm_head_name) == 0
        && !weights.is_q2_g32(lm_head_name)
        && !weights.is_q2_g64(lm_head_name);
    let lm_head_bytes = if lm_head_dsp_ok {
        weights
            .q4_soa_size_bytes(lm_head_name)
            .map(|sz| align_up(sz as u64, 4096))
            .unwrap_or(0)
    } else {
        0
    };
    trunk_plus_lm_bytes = trunk_plus_lm_bytes.saturating_add(lm_head_bytes);

    let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
    let (slot_stride, floor_bytes, min_cache_bytes, max_model_bytes) = if max_expert_bytes > 0 {
        let stride = align_up((max_expert_bytes + 128) as u64, 4096);
        let floor_slots = (cfg.num_experts_per_tok * 2)
            .max(64)
            .min(total_model_experts.max(1));
        let floor_b = (floor_slots as u64).saturating_mul(stride);
        let max_b = (total_model_experts as u64).saturating_mul(stride);
        let min_b = MOE_MIN_EXPERT_CACHE_BYTES.max(floor_b).min(max_b);
        (stride, floor_b, min_b, max_b)
    } else {
        (0, 0, 0, 0)
    };

    Ok(Qwen4MoeWeightBreakdown {
        trunk_plus_lm_bytes,
        lm_head_bytes,
        max_expert_bytes,
        total_model_experts,
        slot_stride,
        floor_bytes,
        min_cache_bytes,
        max_model_bytes,
    })
}

/// Largest Qwen4 MoE context (multiple of 256) whose mapped DSP memory fits inside
/// [`HEXAGON_MAX_MAPPED_RPCMEM_BYTES`] together with weights, DeltaNet verify snapshots,
/// `StepLinkMem`, minimum expert cache ([`MOE_MIN_EXPERT_CACHE_BYTES`]), `drafter_reserve_bytes`,
/// and the commit `737e722` dynamic VA reserve. Metadata-only (zero weight reads or allocations).
pub fn max_hexagon_ctx(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
) -> Result<usize, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    let spec_on = hex_speculative_enabled();
    let va_reserve = compute_dsp_dynamic_va_reserve(&cfg, spec_on) as u64;
    let step_link_bytes = align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096);
    let fixed_bytes = wb
        .trunk_plus_lm_bytes
        .saturating_add(step_link_bytes)
        .saturating_add(wb.min_cache_bytes)
        .saturating_add(va_reserve)
        .saturating_add(drafter_reserve_bytes);
    let ceiling = max_ctx_ceiling(weights, fmt);
    Ok(binary_search_max_ctx(ceiling, |ctx| {
        let state_snap = build_state_and_snap_layout(&cfg, ctx, fmt);
        let snap_bytes = if spec_on && state_snap.snap_step_stride > 0 {
            align_up((3 * state_snap.snap_step_stride) as u64, 4096)
        } else {
            0
        };
        fixed_bytes
            .saturating_add(state_snap.state_total_bytes as u64)
            .saturating_add(snap_bytes)
            <= HEXAGON_MAX_MAPPED_RPCMEM_BYTES
    }))
}

/// Largest Qwen4 MoE context (multiple of 256, `<= max_hexagon_ctx(weights, fmt, 0)`) for which
/// DSP `lm_head` mapping is attempted. Qwen4 MoE always maps eligible DSP `lm_head` across all
/// fitting contexts, so this equals [`max_hexagon_ctx`] when `lm_head` is DSP-eligible.
pub fn dsp_lm_head_max_ctx(weights: &WeightSource, fmt: KvFormat) -> Result<usize, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    if wb.lm_head_bytes == 0 {
        return Ok(0);
    }
    max_hexagon_ctx(weights, fmt, 0)
}

/// Metadata-only estimate of `(cache_slots, total_model_experts, slot_stride)` for Qwen4 MoE at
/// `(max_ctx, fmt)` inside [`HEXAGON_MAX_MAPPED_RPCMEM_BYTES`], subtracting only the KV cost of
/// `max_ctx` plus the commit `737e722` dynamic VA reserve.
pub fn estimate_qwen4_moe_expert_slots(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<(usize, usize, usize), String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    if wb.slot_stride == 0 {
        return Ok((0, wb.total_model_experts, 0));
    }
    let spec_on = hex_speculative_enabled();
    let state_snap = build_state_and_snap_layout(&cfg, max_ctx, fmt);
    let snap_bytes = if spec_on && state_snap.snap_step_stride > 0 {
        align_up((3 * state_snap.snap_step_stride) as u64, 4096)
    } else {
        0
    };
    let step_link_bytes = align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096);
    let va_reserve = compute_dsp_dynamic_va_reserve(&cfg, spec_on) as u64;
    let used = wb
        .trunk_plus_lm_bytes
        .saturating_add(state_snap.state_total_bytes as u64)
        .saturating_add(snap_bytes)
        .saturating_add(step_link_bytes)
        .saturating_add(va_reserve);
    let free_va = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
        .saturating_sub(used)
        .min(wb.max_model_bytes);
    let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
        free_va as usize,
        wb.slot_stride as usize,
        wb.total_model_experts,
    );
    let slots = full_slabs.saturating_mul(per_slab).saturating_add(rem_slots);
    Ok((slots, wb.total_model_experts, wb.slot_stride as usize))
}

/// Metadata-only upper estimate of Hexagon pinned `rpcmem` bytes required by a
/// [`Qwen4MoeHexagonModel`] plus its active [`Qwen4MoeHexagonSession`] for an explicit [`KvFormat`].
pub fn planned_qwen4_moe_hexagon_bytes_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<u64, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    let spec_on = hex_speculative_enabled();
    let state_snap = build_state_and_snap_layout(&cfg, max_ctx, fmt);
    let mut static_total = wb
        .trunk_plus_lm_bytes
        .saturating_add(state_snap.state_total_bytes as u64);
    if spec_on && state_snap.snap_step_stride > 0 {
        static_total = static_total
            .saturating_add(align_up((3 * state_snap.snap_step_stride) as u64, 4096));
    }
    static_total = static_total.saturating_add(align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096));
    let va_reserve = compute_dsp_dynamic_va_reserve(&cfg, spec_on) as u64;

    // Expert cache planned size: bounded by 32-bit CDSP VA window (minus dynamic VA reserve),
    // explicit env budget, and available system RAM (avail - margin - static), floored at minimum slots.
    let cache_bytes = if wb.max_expert_bytes > 0 {
        let va_rem = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
            .saturating_sub(static_total.saturating_add(va_reserve));
        let mem_avail = aegon_core::mem_guard::read_mem_available_bytes();
        let margin = aegon_core::mem_guard::mem_margin_bytes();
        let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
        let desired = if let Some(req) = explicit {
            req.max(wb.slot_stride).min(va_rem).min(wb.max_model_bytes)
        } else {
            let sys_mem = mem_avail.map(|avail| {
                let total = read_system_memory()
                    .map(|(t, _)| t.max(avail))
                    .unwrap_or(avail);
                (total, avail)
            });
            let auto = cache_budget_bytes_with(wb.slot_stride as usize, None, None, sys_mem) as u64;
            auto.max(wb.slot_stride).min(va_rem).min(wb.max_model_bytes)
        };
        let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
            desired,
            explicit,
            static_total,
            wb.floor_bytes,
            mem_avail,
            margin,
        );
        let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
            clamped.budget_bytes as usize,
            wb.slot_stride as usize,
            wb.total_model_experts,
        );
        let planned_slots = full_slabs
            .saturating_mul(per_slab)
            .saturating_add(rem_slots)
            .max(1);
        (planned_slots as u64).saturating_mul(wb.slot_stride)
    } else {
        0
    };

    Ok(static_total.saturating_add(cache_bytes))
}

/// [`Qwen4MoeHexagonModel`] plus its active [`Qwen4MoeHexagonSession`] (40-layer trunk slabs,
/// optional `lm_head`, KV/DeltaNet state, verify snapshots, `StepLinkMem`, and expert cache).
/// Performs zero FastRPC or `rpcmem` allocations.
pub fn planned_qwen4_moe_hexagon_bytes(
    weights: &WeightSource,
    max_ctx: usize,
) -> Result<u64, String> {
    let fmt = hex_kv_format_from_env()?;
    planned_qwen4_moe_hexagon_bytes_with_format(weights, max_ctx, fmt)
}

impl Qwen4MoeHexagonModel {
    /// Total statically-mapped `rpcmem` bytes owned by the model (dense trunk slabs + `lm_head`).
    #[inline]
    pub fn pinned_trunk_bytes(&self) -> u64 {
        let slabs: u64 = self.slabs.iter().map(|s| s.size as u64).sum();
        slabs.saturating_add(self.lm_head_size as u64)
    }

    /// KV cache format selected at model load (`AEGON_HEX_KV`).
    #[inline]
    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let kv_format = hex_kv_format_from_env()?;
        let mem_at_load = read_system_memory();
        let cfg = weights.load_qwen4_moe_config()?;
        validate_qwen4_moe_hexagon_config(&cfg)?;
        if max_ctx == 0 {
            return Err("qwen4 moe hexagon: max_ctx must be > 0".into());
        }
        let max_fit = max_hexagon_ctx(&weights, kv_format, 0)?;
        if max_ctx > max_fit {
            let mode = match kv_format {
                KvFormat::Q8G32 => "q8",
                KvFormat::F16 => "fp",
            };
            return Err(format!(
                "qwen4 moe hexagon: requested max_ctx {max_ctx} exceeds 32-bit DSP VA / {mode} kernel limit (largest that fits: {max_fit})"
            ));
        }
        let planned = planned_qwen4_moe_hexagon_bytes_with_format(&weights, max_ctx, kv_format)?;
        aegon_core::mem_guard::check_pinned_memory(planned, Some("try --backend cpu"))?;
        let tokenizer = weights.load_tokenizer()?;
        let output_hc_norm = weights.read_f32_vec("output_hc_norm.weight")?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };
        let mut max_expert_bytes = weights.max_expert_bytes();

        // 1. Persistent state buffer layout (DeltaNet conv_hist + s_mat, Full Attn KV)
        //    + per-step DeltaNet snapshot layout for Method 18 rollback in speculative verify
        let state_snap_layout = build_state_and_snap_layout(&cfg, max_ctx, kv_format);
        let state_layout = Qwen4MoeHexStateLayout::from_config_with_format(&cfg, max_ctx, kv_format);
        debug_assert_eq!(state_layout.total_bytes, state_snap_layout.state_total_bytes);
        let layer_state_offs = state_snap_layout.layer_state_offs;
        let layer_snap_offs = state_snap_layout.layer_snap_offs;
        let restore_entries = state_snap_layout.restore_entries;
        let state_total_bytes = state_snap_layout.state_total_bytes;
        let snap_step_stride = state_snap_layout.snap_step_stride;

        // Fail cleanly BEFORE opening FastRPC or allocating rpcmem if state/KV alone exceeds ceiling.
        check_mandatory_pinned_for_mem(0, state_total_bytes as u64, 0, mem_at_load)
            .map_err(|e| e.to_string())?;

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
        let dsp_lease = DspResourceLease::new(4, 8 * 1024 * 1024, false, true);
        dsp_lease.yield_resources(&rpc, dsp_handle);

        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let d_k = cfg.ssm_state_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;

        // 2. Pack 40-layer dense trunk into 5 statically-mapped rpcmem slabs (~216 MB each)
        let mut slabs: Vec<Qwen4RpcSlab> = Vec::new();
        let mut trunk_pinned_so_far = 0u64;
        let mut layer_descs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_names = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_weights = Vec::with_capacity(cfg.num_hidden_layers);

        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let mut cursor = 0u64;
            let mut slab_descs = Vec::with_capacity(end - start);

            let alloc_f32 = |cur: &mut u64, name: &str| -> Result<u32, String> {
                let v = weights.read_f32_vec(name)?;
                let len = (v.len() * 4) as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };
            let alloc_q4_hc = |cur: &mut u64, name: &str| -> Result<u32, String> {
                if weights.hadamard_log2(name) != 0 {
                    return Err(format!("HC adapter tensor '{name}' must not be Hadamard-rotated on Hexagon"));
                }
                let len = weights.q4_soa_size_bytes(name)? as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };

            for l in start..end {
                let p = format!("blk.{l}");
                let is_full = !cfg.is_recurrent(l);
                let mut d = Qwen4LayerDesc {
                    is_full_attn: is_full as u32,
                    pos: 0,
                    hidden_size: hs as u32,
                    hc_count: cfg.hc_count as u32,
                    hc_lowrank: lr as u32,
                    num_heads: cfg.num_attention_heads as u32,
                    num_kv_heads: cfg.num_key_value_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    rotary_dim: cfg.rotary_dim as u32,
                    ssm_num_k_heads: cfg.ssm_num_k_heads as u32,
                    ssm_num_v_heads: cfg.ssm_num_v_heads as u32,
                    ssm_state_size: d_k as u32,
                    ssm_inner_size: inner as u32,
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.num_experts_per_tok as u32,
                    shexp_inter: sh_inter as u32,
                    kv_capacity: max_ctx as u32,
                    rms_norm_eps: cfg.rms_norm_eps,
                    ..Default::default()
                };

                d.hc_attn_norm_off = alloc_f32(&mut cursor, &format!("{p}.hc_attn_norm.weight"))?;
                d.hc_attn_down_qs_off = alloc_q4_hc(&mut cursor, &format!("{p}.hc_attn_down_inject.weight"))?;
                d.hc_attn_down_sc_off = d.hc_attn_down_qs_off + q4_g32_scales_offset(lr + cfg.hc_count, hc_hs) as u32;
                d.hc_attn_up_qs_off = alloc_q4_hc(&mut cursor, &format!("{p}.hc_attn_up.weight"))?;
                d.hc_attn_up_sc_off = d.hc_attn_up_qs_off + q4_g32_scales_offset(hc_hs, lr) as u32;

                if !is_full {
                    let (conv_off, s_off) = layer_state_offs[l];
                    d.state_conv_off = conv_off;
                    d.state_s_off = s_off;
                    let (o, h, s, dt, in_had) = alloc_dsp_mat(
                        &weights,
                        &mut cursor,
                        &format!("{p}.attn_qkv_gate.weight"),
                        qkv_dim + inner,
                        hs,
                    )?;
                    d.qkv_gate_qs_off = o; d.qkv_gate_hi_off = h; d.qkv_gate_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 0, dt);
                    pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                    d.beta_alpha_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_beta_alpha.weight"))?;

                    let (o, h, s, dt, out_had) = alloc_dsp_mat(
                        &weights,
                        &mut cursor,
                        &format!("{p}.ssm_out.weight"),
                        hs,
                        inner,
                    )?;
                    d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                    pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                    d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                    d.ssm_a_off = alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                    d.ssm_dt_bias_off = alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                    d.ssm_norm_off = alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
                } else {
                    let (k_off, v_off) = layer_state_offs[l];
                    d.kv_k_off = k_off;
                    d.kv_v_off = v_off;
                    if kv_format == KvFormat::Q8G32 {
                        d.layer_flags |= Q4_LAYER_FLAG_KV_Q8;
                    }
                    d.q_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                    d.k_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;

                    let q_name = format!("{p}.attn_q.weight");
                    let (o, h, s, dt, q_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &q_name, q_dim * 2, hs)?;
                    d.q_qs_off = o; d.q_hi_off = h; d.q_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 0, dt);

                    let k_name = format!("{p}.attn_k.weight");
                    let (o, h, s, dt, k_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &k_name, kv_dim, hs)?;
                    d.k_qs_off = o; d.k_hi_off = h; d.k_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 1, dt);
                    let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, q_had, &k_name, k_had)?;

                    let v_name = format!("{p}.attn_v.weight");
                    let (o, h, s, dt, v_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &v_name, kv_dim, hs)?;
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

                d.hc_ffn_norm_off = alloc_f32(&mut cursor, &format!("{p}.hc_ffn_norm.weight"))?;
                d.hc_ffn_down_qs_off = alloc_q4_hc(&mut cursor, &format!("{p}.hc_ffn_down_inject.weight"))?;
                d.hc_ffn_down_sc_off = d.hc_ffn_down_qs_off + q4_g32_scales_offset(lr + cfg.hc_count, hc_hs) as u32;
                d.hc_ffn_up_qs_off = alloc_q4_hc(&mut cursor, &format!("{p}.hc_ffn_up.weight"))?;
                d.hc_ffn_up_sc_off = d.hc_ffn_up_qs_off + q4_g32_scales_offset(hc_hs, lr) as u32;

                d.router_f32_off = alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp.weight"))?;
                d.shexp_gate_inp_off = alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp_shexp.weight"))?;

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
                let sh_in_had = merge_group_had(&format!("{p}.shexp_gu"), &sg_name, sg_had, &su_name, su_had)?;
                pack_had_log2(&mut d.had_log2_pack, 2, sh_in_had);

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

                slab_descs.push(d);
                let en = inspect_layer_experts(&weights, &cfg, l)?;
                max_expert_bytes = max_expert_bytes
                    .max(en.max_payload_bytes())
                    .max(weights.max_expert_padded_bytes());
                expert_names.push(en);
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

            let slab_size = align_up(cursor, 4096) as usize;
            let next_trunk = trunk_pinned_so_far.saturating_add(slab_size as u64);
            if let Err(e) = check_mandatory_pinned_for_mem(
                next_trunk,
                state_total_bytes as u64,
                0,
                mem_at_load,
            ) {
                for s in slabs.drain(..) {
                    if s.dsp_va != 0 {
                        rpc.unmap_static(s.dsp_va, s.size);
                    }
                    rpc.free_rpcmem(s.ptr);
                }
                let mut dummy = [0u64; 1];
                let mut args = [RemoteArg {
                    buf: RemoteBuf { pv: dummy.as_mut_ptr().cast(), n_len: 8 },
                }];
                let _ = rpc.invoke(dsp_handle, 5, 0, 1, &mut args);
                rpc.close(dsp_handle);
                return Err(e.to_string());
            }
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
                let d = &slab_descs[li];
                let md = d.mat_dtypes;
                copy_f32(slab_slice, &format!("{p}.hc_attn_norm.weight"), d.hc_attn_norm_off)?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.hc_attn_down_inject.weight"), d.hc_attn_down_qs_off, MAT_DTYPE_Q4_G32)?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.hc_attn_up.weight"), d.hc_attn_up_qs_off, MAT_DTYPE_Q4_G32)?;
                if d.is_full_attn == 0 {
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_qkv_gate.weight"), d.qkv_gate_qs_off, mat_dtype_at(md, 0))?;
                    copy_f32(slab_slice, &format!("{p}.ssm_beta_alpha.weight"), d.beta_alpha_f32_off)?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.ssm_out.weight"), d.ssm_out_qs_off, mat_dtype_at(md, 3))?;
                    copy_f32(slab_slice, &format!("{p}.ssm_conv1d.weight"), d.ssm_conv1d_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_a"), d.ssm_a_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_dt.bias"), d.ssm_dt_bias_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_norm.weight"), d.ssm_norm_off)?;
                } else {
                    copy_f32(slab_slice, &format!("{p}.attn_q_norm.weight"), d.q_norm_off)?;
                    copy_f32(slab_slice, &format!("{p}.attn_k_norm.weight"), d.k_norm_off)?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_q.weight"), d.q_qs_off, mat_dtype_at(md, 0))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_k.weight"), d.k_qs_off, mat_dtype_at(md, 1))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_v.weight"), d.v_qs_off, mat_dtype_at(md, 2))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_output.weight"), d.o_qs_off, mat_dtype_at(md, 3))?;
                }
                copy_f32(slab_slice, &format!("{p}.hc_ffn_norm.weight"), d.hc_ffn_norm_off)?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.hc_ffn_down_inject.weight"), d.hc_ffn_down_qs_off, MAT_DTYPE_Q4_G32)?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.hc_ffn_up.weight"), d.hc_ffn_up_qs_off, MAT_DTYPE_Q4_G32)?;
                copy_f32(slab_slice, &format!("{p}.ffn_gate_inp.weight"), d.router_f32_off)?;
                copy_f32(slab_slice, &format!("{p}.ffn_gate_inp_shexp.weight"), d.shexp_gate_inp_off)?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_gate_shexp.weight"), d.shexp_gate_qs_off, mat_dtype_at(md, 4))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_up_shexp.weight"), d.shexp_up_qs_off, mat_dtype_at(md, 5))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_down_shexp.weight"), d.shexp_down_qs_off, mat_dtype_at(md, 6))?;
            }

            let fd = rpc.to_fd(ptr)?;
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: slab_size } }];
            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
            let dsp_va = rpc.map_static(fd, ptr as u64, slab_size)?;
            if dsp_va == 0 || dsp_va > u32::MAX as u64 {
                if dsp_va != 0 {
                    rpc.unmap_static(dsp_va, slab_size);
                }
                rpc.free_rpcmem(ptr);
                return Err(format!("map_static failed for Qwen4 slab {start}..{end}"));
            }

            for d in &mut slab_descs {
                d.slab_dsp_va = dsp_va as u32;
                layer_descs.push(*d);
            }
            trunk_pinned_so_far = trunk_pinned_so_far.saturating_add(slab_size as u64);
            slabs.push(Qwen4RpcSlab { ptr, size: slab_size, dsp_va });
            start = end;
        }

        // 3. Statically map lm_head (~286 MB Q4_G32) on Hexagon for ~11 ms logit projection
        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let mut lm_head_sc_off = 0u32;
        let lm_head_dsp_ok = weights.hadamard_log2(&lm_head_name) == 0
            && !weights.is_q2_g32(&lm_head_name)
            && !weights.is_q2_g64(&lm_head_name);
        if lm_head_dsp_ok && let Ok(sz) = weights.q4_soa_size_bytes(&lm_head_name) {
            let alloc_sz = align_up(sz as u64, 4096) as usize;
            let lm_fits_ceiling = check_mandatory_pinned_for_mem(
                trunk_pinned_so_far.saturating_add(alloc_sz as u64),
                state_total_bytes as u64,
                0,
                mem_at_load,
            )
            .is_ok();
            if lm_fits_ceiling && let Ok(p) = rpc.alloc_rpcmem(alloc_sz) {
                let dst = unsafe { std::slice::from_raw_parts_mut(p, alloc_sz) };
                if weights.write_matrix_as_q4_soa(&lm_head_name, dst).is_ok() {
                    if let Ok(fd) = rpc.to_fd(p) {
                        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: p.cast(), n_len: alloc_sz } }];
                        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                        if let Ok(rva) = rpc.map_static(fd, p as u64, alloc_sz) {
                            if rva != 0 && rva <= u32::MAX as u64 {
                                lm_head_ptr = p;
                                lm_head_size = alloc_sz;
                                lm_head_dsp_va = rva;
                                lm_head_sc_off = q4_g32_scales_offset(cfg.vocab_size, hs) as u32;
                            } else if rva != 0 {
                                rpc.unmap_static(rva, alloc_sz);
                                rpc.free_rpcmem(p);
                            } else {
                                rpc.free_rpcmem(p);
                            }
                        } else {
                            rpc.free_rpcmem(p);
                        }
                    } else {
                        rpc.free_rpcmem(p);
                    }
                } else {
                    rpc.free_rpcmem(p);
                }
            }
        }

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();
        let all_aegon_experts = expert_names.iter().all(|e| e.is_aegon());
        let can_batch_method16 = supports_method16_batch(&cfg, all_aegon_experts);

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            rpc,
            dsp_handle,
            vtcm_bytes: init_out[1],
            dsp_lease,
            slabs,
            layer_descs,
            expert_names,
            max_expert_bytes,
            ple_weights,
            output_hc_norm,
            output_hc_down: "output_hc_down.weight".to_string(),
            output_hc_up: "output_hc_up.weight".to_string(),
            lm_head_name,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            kv_format,
            state_layout,
            state_total_bytes,
            layer_snap_offs,
            snap_step_stride,
            restore_entries,
            can_batch_method16,
            inv_freq,
            mem_at_load,
        })
    }

    #[inline]
    pub fn ensure_dsp_active(&self) -> Result<(), String> {
        self.dsp_lease.ensure_active(&self.rpc, self.dsp_handle)
    }

    #[inline]
    pub fn yield_dsp(&self) {
        self.dsp_lease.yield_resources(&self.rpc, self.dsp_handle);
    }

    /// Zero-copy view of layer `layer`'s RAM-resident F32 router gate matrix
    /// (`[num_experts, hidden_size]`), already stored 128B-aligned in `self.slabs`.
    #[inline]
    fn layer_router_f32(&self, layer: usize) -> &[f32] {
        let slab_idx = layer / LAYERS_PER_SLAB;
        let off = self.layer_descs[layer].router_f32_off as usize;
        let len = self.cfg.num_experts * self.cfg.hidden_size;
        unsafe {
            let ptr = self.slabs[slab_idx].ptr.add(off) as *const f32;
            std::slice::from_raw_parts(ptr, len)
        }
    }
}

impl Drop for Qwen4MoeHexagonModel {
    fn drop(&mut self) {
        for s in &self.slabs {
            if s.dsp_va != 0 {
                self.rpc.unmap_static(s.dsp_va, s.size);
            }
            self.rpc.free_rpcmem(s.ptr);
        }
        if !self.lm_head_ptr.is_null() {
            if self.lm_head_dsp_va != 0 {
                self.rpc.unmap_static(self.lm_head_dsp_va, self.lm_head_size);
            }
            self.rpc.free_rpcmem(self.lm_head_ptr);
        }
        let mut dummy = [0u64; 1];
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: dummy.as_mut_ptr().cast(), n_len: 8 },
        }];
        let _ = self.rpc.invoke(self.dsp_handle, 5, 0, 1, &mut args);
        self.rpc.close(self.dsp_handle);
    }
}

/// Host-side per-session PLE / 20B Engram state (identical semantics on Vulkan and Hexagon).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4MoePleState {
    pub prev_tokens: [u32; 2],
    pub conv_hist: Vec<f32>,
    pub ring_pos: usize,
    pub state_len: usize,
    pub dilation: usize,
}

/// Rows of the n-gram embedding table for `token_id`: the bigram heads, then the trigram heads.
/// `prev` holds the two tokens before it, oldest first.
fn ngram_rows(cfg: &Qwen4MoeConfig, token_id: u32, prev: [u32; 2]) -> impl Iterator<Item = usize> + '_ {
    let m = &cfg.ple_layer_multipliers;
    let bi = (token_id as u64).wrapping_mul(m[0]) ^ (prev[1] as u64).wrapping_mul(m[1]);
    let tri = bi ^ (prev[0] as u64).wrapping_mul(m[2]);
    let per = cfg.ple_heads_per_ngram;
    (0..2 * per).map(move |h| {
        let mix = if h < per { bi } else { tri };
        (mix % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]) as usize
    })
}

fn next_prev_tokens(cfg: &Qwen4MoeConfig, token_id: u32, prev: [u32; 2]) -> [u32; 2] {
    if token_id == cfg.ple_eos_token_id { [cfg.ple_eos_token_id; 2] } else { [prev[1], token_id] }
}

type PleState = Qwen4MoePleState;

/// The part of the n-gram step that depends only on the tokens, not on the hidden state.
struct NgramPrep {
    key_n: Vec<f32>,
    val: Vec<f32>,
}

impl NgramPrep {
    fn new(
        model: &Qwen4MoeHexagonModel,
        pool: &CpuPool,
        ple_w: &PleLayerWeights,
        token_id: u32,
        prev: [u32; 2],
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let (hs, hc_hs) = (cfg.hidden_size, cfg.hc_hidden_size());
        let mut emb = vec![0.0f32; cfg.ple_embed_dim()];
        for (row, e) in ngram_rows(cfg, token_id, prev).zip(emb.chunks_exact_mut(cfg.ple_head_dim)) {
            model.weights.lookup_row_f32("per_layer_token_embd.weight", row, e)?;
        }
        let n = emb.len();
        let (mut q, mut sc, mut sum) = (vec![0i8; n], vec![0.0f32; n / 32], vec![0i32; n / 32]);
        quantize_act_q8_g32(&emb, &mut q, &mut sc, &mut sum);
        let (mut key, mut key_n, mut val) = (vec![0.0f32; hc_hs], vec![0.0f32; hc_hs], vec![0.0f32; hs]);
        gemv_view_pool(pool, model.weights.matrix(&ple_w.key_proj)?, &emb, &q, &sc, &sum, &mut key);
        gemv_view_pool(pool, model.weights.matrix(&ple_w.value_proj)?, &emb, &q, &sc, &sum, &mut val);
        group_rmsnorm(&key, &ple_w.norm_key, hs, cfg.rms_norm_eps, &mut key_n);
        Ok(Self { key_n, val })
    }
}

/// A running `start_ngram_prep`; dropping it waits for the thread, which uses the CPU pool.
struct NgramAhead(Option<std::thread::JoinHandle<Result<Vec<NgramPrep>, String>>>);

impl NgramAhead {
    /// The results, once; `None` if there were none to compute or they were already taken.
    fn take(&mut self) -> Option<Result<Vec<NgramPrep>, String>> {
        let t = self.0.take()?;
        Some(t.join().unwrap_or_else(|_| Err("n-gram thread panicked".into())))
    }
}

impl Drop for NgramAhead {
    fn drop(&mut self) {
        let _ = self.take();
    }
}

impl Qwen4MoePleState {
    pub fn new(eos_token_id: u32, state_len: usize, dilation: usize, hc_hs: usize) -> Self {
        Self {
            prev_tokens: [eos_token_id; 2],
            conv_hist: vec![0.0f32; state_len * hc_hs],
            ring_pos: 0,
            state_len,
            dilation,
        }
    }

    pub fn reset(&mut self, eos_token_id: u32) {
        self.prev_tokens = [eos_token_id; 2];
        self.conv_hist.fill(0.0);
        self.ring_pos = 0;
    }

    fn copy_from(&mut self, src: &PleState) {
        self.prev_tokens = src.prev_tokens;
        self.ring_pos = src.ring_pos;
        self.state_len = src.state_len;
        self.dilation = src.dilation;
        if self.conv_hist.len() != src.conv_hist.len() {
            self.conv_hist.resize(src.conv_hist.len(), 0.0);
        }
        self.conv_hist.copy_from_slice(&src.conv_hist);
    }
}

/// Per-step PLE/Engram state snapshot bank (`MAX_VERIFY_BATCH - 1 = 3` slots) for
/// lossless rollback in `commit_verify(batch_len, keep_tokens)`.
struct PleVerifySnapshots {
    slots: Vec<PleState>,
}

impl PleVerifySnapshots {
    fn new() -> Self {
        Self { slots: Vec::new() }
    }

    fn ensure_for(&mut self, template: &PleState) {
        let need = MAX_VERIFY_BATCH - 1;
        if self.slots.len() < need {
            self.slots.resize_with(need, || template.clone());
        }
    }

    /// Capture live `ple` right after verify step `step_idx` (`0..batch-2`).
    fn capture_step(&mut self, step_idx: usize, ple: &PleState) {
        debug_assert!(step_idx < MAX_VERIFY_BATCH - 1);
        self.ensure_for(ple);
        self.slots[step_idx].copy_from(ple);
    }

    /// Restore live `ple` to the exact state after `keep_tokens` (`1..batch_len`).
    fn restore_kept(&self, keep_tokens: usize, ple: &mut PleState) -> Result<(), String> {
        let idx = keep_tokens
            .checked_sub(1)
            .ok_or_else(|| "invalid keep_tokens=0 for PLE restore".to_string())?;
        let snap = self
            .slots
            .get(idx)
            .ok_or_else(|| format!("missing PLE snapshot slot {idx}"))?;
        ple.copy_from(snap);
        Ok(())
    }
}

fn try_alloc_snap_rpcmem(
    rpc: &FastRpc,
    dsp_handle: u64,
    snap_step_stride: usize,
) -> Result<(*mut u8, usize, u64), String> {
    let snap_size = align_up(((MAX_VERIFY_BATCH - 1) * snap_step_stride) as u64, 4096) as usize;
    let ptr = rpc.alloc_rpcmem(snap_size)?;
    unsafe { std::ptr::write_bytes(ptr, 0, snap_size) };
    let fd = match rpc.to_fd(ptr) {
        Ok(fd) => fd,
        Err(e) => {
            rpc.free_rpcmem(ptr);
            return Err(e);
        }
    };
    let mut sync_args = [RemoteArg {
        buf: RemoteBuf {
            pv: ptr.cast(),
            n_len: snap_size,
        },
    }];
    let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
    match rpc.map_static(fd, ptr as u64, snap_size) {
        Ok(rva) if rva != 0 && rva.saturating_add(snap_size as u64) <= u32::MAX as u64 => {
            Ok((ptr, snap_size, rva))
        }
        Ok(rva) => {
            if rva != 0 {
                rpc.unmap_static(rva, snap_size);
            }
            rpc.free_rpcmem(ptr);
            Err("failed to map Qwen4 DeltaNet snapshot buffer into 32-bit DSP VA".into())
        }
        Err(e) => {
            rpc.free_rpcmem(ptr);
            Err(e)
        }
    }
}

pub struct Qwen4MoeHexagonSession {
    pub model: Arc<Qwen4MoeHexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pool: Arc<CpuPool>,
    state_ptr: *mut u8,
    state_size: usize,
    state_dsp_va: u64,
    snap_ptr: *mut u8,
    snap_size: usize,
    snap_dsp_va: u64,
    expert_cache: HexagonExpertCache,
    /// Runs decode steps without a FastRPC call each; `None` falls back to one call per step.
    step_link: Option<StepLink>,
    step_link_mem: Option<(*mut u8, u64)>,
    lookahead_enabled: bool,
    /// 8-bit router per layer; empty when lookahead is off.
    lookahead_routers: Vec<RouterI8>,
    /// How many of the predicted experts to load early while decoding (`AEGON_MOE_PREFETCH_TOP`).
    prefetch_top: usize,
    profile: bool,
    prof_tokens: u64,
    /// Running FNV-1a hash of every decoded token's logits, to compare two builds bit for bit.
    logits_hash_enabled: bool,
    logits_hash: u64,
    logits_hash_steps: u64,
    verify_hashes_after: [u64; 4],
    verify_hashes_len: usize,
    lookahead_hidden: Vec<f32>,
    lookahead_mixed_b: Vec<f32>,
    lookahead_eids: Vec<(u32, f32)>,
    lookahead_scratch: Vec<i16>,
    prefill_last_preds: Vec<Vec<(u32, f32)>>,
    recording_prefill_preds: bool,
    ple_state: Option<PleState>,
    verify_ple_snaps: PleVerifySnapshots,
    verify_h_streams_b: Vec<f32>,
    verify_aux_b: Vec<f32>,
    verify_mixed_b: Vec<f32>,
    verify_logits_batch: Vec<f32>,
    last_verify_batch: usize,
    h_streams: Vec<f32>,
    // Tiny Layer-1 PLE + final output_hc scratch
    hc_norm_buf: Vec<f32>,
    hc_down_act: Vec<f32>,
    hc_up_buf: Vec<f32>,
    mixed_in: Vec<f32>,
    ple_query_n: Vec<f32>,
    ple_gv: Vec<f32>,
    ple_gv_n: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    aux_buf: [f32; 128],
    pub logits: Vec<f32>,
    logits_valid: bool,
}

unsafe impl Send for Qwen4MoeHexagonSession {}

/// Map a mailbox and start the step link (`AEGON_STEP_LINK=0` turns it off).
pub(crate) fn open_step_link_raw(rpc: &Arc<FastRpc>, dsp_handle: u64) -> Result<(StepLink, (*mut u8, u64)), String> {
    if std::env::var("AEGON_STEP_LINK").is_ok_and(|v| v == "0") {
        return Err("AEGON_STEP_LINK=0".into());
    }
    let size = size_of::<StepLinkMem>();
    let ptr = rpc.alloc_rpcmem(size)?;
    // SAFETY: freshly allocated, `size` bytes.
    unsafe { std::ptr::write_bytes(ptr, 0, size) };
    let mapped = rpc.to_fd(ptr).and_then(|fd| rpc.map_static(fd, ptr as u64, size));
    let dsp_va = match mapped {
        Ok(va) => va,
        Err(e) => {
            rpc.free_rpcmem(ptr);
            return Err(e);
        }
    };
    let (rpc_c, handle) = (Arc::clone(rpc), dsp_handle);
    let serve = Box::new(move |params: [u32; 3]| {
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: size_of_val(&params) },
        }];
        rpc_c.invoke_untimed(handle, METHOD_STEP_LINK_SERVE, 1, 0, &mut args)
    });
    let link = if dsp_va == 0 || dsp_va > u32::MAX as u64 || ptr as usize % align_of::<StepLinkMem>() != 0 {
        Err("mailbox address unusable".to_string())
    } else {
        // SAFETY: zeroed, aligned, mapped, and freed only after the link is dropped.
        unsafe { StepLink::new(ptr.cast(), dsp_va as u32, serve) }
    };
    match link {
        Ok(mut link) => {
            if let Err(e) = link.pause() {
                drop(link);
                if dsp_va != 0 {
                    rpc.unmap_static(dsp_va, size);
                }
                rpc.free_rpcmem(ptr);
                return Err(e);
            }
            Ok((link, (ptr, dsp_va)))
        }
        Err(e) => {
            if dsp_va != 0 {
                rpc.unmap_static(dsp_va, size);
            }
            rpc.free_rpcmem(ptr);
            Err(e)
        }
    }
}

fn open_step_link(model: &Qwen4MoeHexagonModel) -> Result<(StepLink, (*mut u8, u64)), String> {
    open_step_link_raw(&model.rpc, model.dsp_handle)
}

impl Qwen4MoeHexagonSession {
    pub fn new(model: Arc<Qwen4MoeHexagonModel>, max_ctx: usize, num_threads: usize) -> Result<Self, String> {
        Self::new_with_speculative(model, max_ctx, num_threads, true)
    }

    pub fn new_with_speculative(
        model: Arc<Qwen4MoeHexagonModel>,
        max_ctx: usize,
        num_threads: usize,
        speculative_wanted: bool,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let state_size = model.state_total_bytes;

        let snap_size_est = if speculative_wanted
            && model.can_batch_method16
            && model.snap_step_stride > 0
        {
            align_up(((MAX_VERIFY_BATCH - 1) * model.snap_step_stride) as u64, 4096)
        } else {
            0
        };
        let model_trunk_pinned = model.pinned_trunk_bytes();
        let trunk_pinned = model_trunk_pinned.saturating_add(size_of::<StepLinkMem>() as u64);
        let eff_mem = effective_mem_at_load(
            model.mem_at_load,
            read_system_memory(),
            model_trunk_pinned,
        );

        // Plan and validate the hard pinned ceiling BEFORE allocating session rpcmem.
        // If optional speculative snapshot buffer would push past the ceiling, drop snap_ptr
        // first before refusing the session outright.
        let (allow_snap, slot_stride, budget) = if snap_size_est > 0 {
            match HexagonExpertCache::plan_budget(
                model.max_expert_bytes,
                trunk_pinned,
                (state_size as u64).saturating_add(snap_size_est),
                0,
                eff_mem,
            ) {
                Ok((stride, plan)) => (true, stride, plan),
                Err(_) => {
                    let (stride, plan) = HexagonExpertCache::plan_budget(
                        model.max_expert_bytes,
                        trunk_pinned,
                        state_size as u64,
                        0,
                        eff_mem,
                    )?;
                    (false, stride, plan)
                }
            }
        } else {
            let (stride, plan) = HexagonExpertCache::plan_budget(
                model.max_expert_bytes,
                trunk_pinned,
                state_size as u64,
                0,
                eff_mem,
            )?;
            (false, stride, plan)
        };

        let state_ptr = model.rpc.alloc_rpcmem(state_size)?;
        unsafe { std::ptr::write_bytes(state_ptr, 0, state_size) };

        let fd = match model.rpc.to_fd(state_ptr) {
            Ok(fd) => fd,
            Err(e) => {
                model.rpc.free_rpcmem(state_ptr);
                return Err(e);
            }
        };
        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: state_ptr.cast(), n_len: state_size } }];
        let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
        let state_dsp_va = match model.rpc.map_static(fd, state_ptr as u64, state_size) {
            Ok(va) => va,
            Err(e) => {
                model.rpc.free_rpcmem(state_ptr);
                return Err(e);
            }
        };
        if state_dsp_va == 0 || state_dsp_va > u32::MAX as u64 {
            if state_dsp_va != 0 {
                model.rpc.unmap_static(state_dsp_va, state_size);
            }
            model.rpc.free_rpcmem(state_ptr);
            return Err("map_static failed for Qwen4 state buffer".into());
        }

        // Reserve DeltaNet speculative snapshot buffer BEFORE expert cache slabs so the expert
        // cache cannot starve it out of the 32-bit DSP VA window when AEGON_SPECULATIVE != 0.
        let (snap_ptr, snap_size, snap_dsp_va) = if allow_snap {
            match try_alloc_snap_rpcmem(&model.rpc, model.dsp_handle, model.snap_step_stride) {
                Ok(t) => t,
                Err(_) => (std::ptr::null_mut(), 0, 0),
            }
        } else {
            (std::ptr::null_mut(), 0, 0)
        };

        let profile = profile_enabled();

        // Map the StepLink mailbox BEFORE expert cache slabs so it is permanently placed in
        // 32-bit DSP VA before the cache takes slabs (`open_step_link` pauses Method 27 before
        // returning, so it does not overlap with expert cache Method 6 syncs).
        let (step_link, step_link_mem) = match open_step_link(&model) {
            Ok((link, mem)) => (Some(link), Some(mem)),
            Err(e) => {
                if profile {
                    eprintln!("[Qwen4-HVX] one call per step: {e}");
                }
                (None, None)
            }
        };

        // Reserve 32-bit CDSP VA headroom BEFORE expert cache slabs so dynamic FastRPC mappings
        // (Method 3 single-token logits, Method 16 prefill, and Method 10 speculative verify
        // `verify_logits_batch` + `verify_mixed_b`) cannot fail with 0x00000002 when a smaller
        // trunk lets the cache fit an extra slab.
        let spec_va_needed = speculative_wanted
            && model.can_batch_method16
            && (model.restore_entries.is_empty() || snap_dsp_va != 0);
        let va_reserve_bytes = compute_dsp_dynamic_va_reserve(cfg, spec_va_needed);

        let expert_cache = match HexagonExpertCache::new_with_plan(
            Arc::clone(&model.rpc),
            model.dsp_handle,
            &model.weights,
            cfg,
            &model.expert_names,
            slot_stride,
            budget,
            va_reserve_bytes,
        ) {
            Ok(c) => c,
            Err(e) => {
                drop(step_link);
                if let Some((ptr, dsp_va)) = step_link_mem {
                    model.rpc.unmap_static(dsp_va, size_of::<StepLinkMem>());
                    model.rpc.free_rpcmem(ptr);
                }
                if !snap_ptr.is_null() {
                    if snap_dsp_va != 0 {
                        model.rpc.unmap_static(snap_dsp_va, snap_size);
                    }
                    model.rpc.free_rpcmem(snap_ptr);
                }
                model.rpc.unmap_static(state_dsp_va, state_size);
                model.rpc.free_rpcmem(state_ptr);
                return Err(e);
            }
        };

        let ple_state = if !cfg.ple_layers.is_empty() {
            let dilation = cfg.ple_ngram_size;
            let state_len = (cfg.ple_conv_kernel - 1) * dilation;
            Some(PleState::new(cfg.ple_eos_token_id, state_len, dilation, hc_hs))
        } else {
            None
        };

        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(4)
        } else {
            num_threads
        };

        let lookahead_enabled = moe_lookahead_enabled();
        let lookahead_routers = if lookahead_enabled {
            (0..model.cfg.num_hidden_layers)
                .map(|l| RouterI8::new(model.layer_router_f32(l), model.cfg.num_experts))
                .collect()
        } else {
            Vec::new()
        };
        let logits_hash_enabled = logits_hash_env_enabled();
        let effective_ctx = max_ctx.min(model.state_layout.kv_capacity);

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            pool: Arc::new(CpuPool::new(n_thr)),
            state_ptr,
            state_size,
            state_dsp_va,
            snap_ptr,
            snap_size,
            snap_dsp_va,
            expert_cache,
            step_link,
            step_link_mem,
            lookahead_enabled,
            lookahead_routers,
            prefetch_top: std::env::var("AEGON_MOE_PREFETCH_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            profile,
            prof_tokens: 0,
            logits_hash_enabled,
            logits_hash: LOGITS_HASH_INIT,
            logits_hash_steps: 0,
            verify_hashes_after: [0u64; 4],
            verify_hashes_len: 0,
            lookahead_hidden: vec![0.0f32; hs],
            lookahead_mixed_b: Vec::new(),
            lookahead_eids: Vec::with_capacity(MAX_BATCH_LOOKAHEAD_EXPERTS),
            lookahead_scratch: Vec::new(),
            prefill_last_preds: vec![Vec::new(); model.cfg.num_hidden_layers],
            recording_prefill_preds: false,
            ple_state,
            verify_ple_snaps: PleVerifySnapshots::new(),
            verify_h_streams_b: Vec::new(),
            verify_aux_b: Vec::new(),
            verify_mixed_b: Vec::new(),
            verify_logits_batch: Vec::new(),
            last_verify_batch: 0,
            h_streams: vec![0.0f32; hc_hs],
            hc_norm_buf: vec![0.0f32; hc_hs],
            hc_down_act: vec![0.0f32; cfg.hc_lowrank],
            hc_up_buf: vec![0.0f32; hc_hs],
            mixed_in: vec![0.0f32; hs],
            ple_query_n: vec![0.0f32; hc_hs],
            ple_gv: vec![0.0f32; hc_hs],
            ple_gv_n: vec![0.0f32; hc_hs],
            act_q: vec![0i8; hc_hs],
            act_sc: vec![0.0f32; hc_hs / 32],
            act_sum: vec![0i32; hc_hs / 32],
            aux_buf: [0.0f32; 128],
            logits: vec![0.0f32; cfg.vocab_size],
            logits_valid: false,
            model,
        })
    }

    fn pause_step_link(&mut self) -> Result<(), String> {
        if let Some(link) = self.step_link.as_mut() {
            link.pause()?;
        }
        Ok(())
    }

    /// Write the DSP's dirty L2 lines of `state_ptr` back to memory. Call it before the CPU overwrites the
    /// state: otherwise a later write-back can land old recurrent state on top of the new contents.
    fn drain_dsp_state(&mut self) {
        let _ = self.pause_step_link();
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut args);
    }

    pub fn reset(&mut self) {
        self.expert_cache.drain_prefetches();
        let _ = self.pause_step_link();
        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        self.recording_prefill_preds = false;
        self.pos = 0;
        self.last_verify_batch = 0;
        self.logits_hash = LOGITS_HASH_INIT;
        self.logits_hash_steps = 0;
        self.verify_hashes_len = 0;
        self.logits_valid = false;
        self.drain_dsp_state();
        unsafe { std::ptr::write_bytes(self.state_ptr, 0, self.state_size) };
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
        if let Some(ple) = &mut self.ple_state {
            ple.reset(self.model.cfg.ple_eos_token_id);
        }
    }

    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        if batch_len < 1 || batch_len > MAX_VERIFY_BATCH || self.pos + batch_len > self.max_ctx {
            return false;
        }
        if batch_len == 1 {
            return self.state_dsp_va != 0;
        }
        let cfg = &self.model.cfg;
        let cache_ok = if let Some((_, caps, _, max_layer)) = self.expert_cache.two_pool_info() {
            let need0 = (batch_len * cfg.num_experts_per_tok).min(max_layer[0]);
            let need1 = (batch_len * cfg.num_experts_per_tok).min(max_layer[1]);
            caps[0] >= need0 + 16 && caps[1] >= need1 + 16
        } else {
            let max_uniq = (batch_len * cfg.num_experts_per_tok).min(cfg.num_experts);
            self.expert_cache.slot_count() >= max_uniq + 16
        };
        self.state_dsp_va != 0
            && self.model.can_batch_method16
            && cache_ok
            && q4p_batch_fits_l2(cfg, batch_len)
            && (self.model.restore_entries.is_empty() || self.snap_dsp_va != 0)
    }

    fn ensure_verify_bufs(&mut self) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let vocab = cfg.vocab_size;
        if self.verify_h_streams_b.len() < MAX_VERIFY_BATCH * hc_hs {
            self.verify_h_streams_b.resize(MAX_VERIFY_BATCH * hc_hs, 0.0f32);
            self.verify_aux_b.resize(MAX_VERIFY_BATCH * 128, 0.0f32);
            self.verify_mixed_b.resize(MAX_VERIFY_BATCH * hs, 0.0f32);
            self.verify_logits_batch.resize(MAX_VERIFY_BATCH * vocab, 0.0f32);
        }
        if let Some(ple) = &self.ple_state {
            self.verify_ple_snaps.ensure_for(ple);
        }
        if self.snap_ptr.is_null() && self.model.snap_step_stride > 0 {
            self.pause_step_link()?;
            let (ptr, size, rva) = try_alloc_snap_rpcmem(
                &self.model.rpc,
                self.model.dsp_handle,
                self.model.snap_step_stride,
            )?;
            self.snap_ptr = ptr;
            self.snap_size = size;
            self.snap_dsp_va = rva;
        }
        Ok(())
    }

    fn run_ple_layer(&mut self, token_id: u32, ple_w: &PleLayerWeights, prep: &NgramPrep) -> Result<(), String> {
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;

        let t_prof = moe_prof::start();
        let ple_st = self.ple_state.as_mut().ok_or("missing PLE state")?;
        ple_st.prev_tokens = next_prev_tokens(cfg, token_id, ple_st.prev_tokens);
        group_rmsnorm(&self.h_streams, &ple_w.norm_query, hs, eps, &mut self.ple_query_n);

        let inv_sqrt_hs = 1.0 / (hs as f32).sqrt();
        for s in 0..hc {
            let off = s * hs;
            let mut dot = 0.0f32;
            for d in 0..hs {
                dot += prep.key_n[off + d] * self.ple_query_n[off + d];
            }
            let g_raw = dot * inv_sqrt_hs;
            let g_sign = if g_raw > 0.0 { 1.0 } else if g_raw < 0.0 { -1.0 } else { 0.0 };
            let g = g_raw.abs().max(1e-6).sqrt() * g_sign;
            let sig = sigmoid(g);
            for d in 0..hs {
                self.ple_gv[off + d] = sig * prep.val[d];
            }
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
            self.h_streams[c] += self.ple_gv[c] + silu(conv);
        }

        ple_st.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs].copy_from_slice(&self.ple_gv_n);
        ple_st.ring_pos = (r0 + 1) % st_len;
        if let Some(t) = t_prof {
            moe_prof::NGRAM_ROWS.add(t);
        }
        Ok(())
    }

    /// Compute the token-only part of the n-gram step for `tokens` on another thread while layer 0 runs.
    /// Until the result is taken or dropped, nothing else may use `self.pool`.
    fn start_ngram_prep(&self, tokens: &[u32]) -> NgramAhead {
        let first = self.model.ple_weights.iter().position(|w| w.is_some());
        let (Some(layer), Some(st)) = (first, &self.ple_state) else { return NgramAhead(None) };
        let (model, pool, tokens, mut prev) = (self.model.clone(), self.pool.clone(), tokens.to_vec(), st.prev_tokens);
        NgramAhead(Some(std::thread::spawn(move || {
            let cfg = &model.cfg;
            let ple_w = model.ple_weights[layer].as_ref().ok_or("missing PLE weights")?;
            // The rows are scattered over gigabytes. Ask for all of them before waiting for the first.
            let mut p = prev;
            for &tok in &tokens {
                for row in ngram_rows(cfg, tok, p) {
                    model.weights.hint_row("per_layer_token_embd.weight", row);
                }
                p = next_prev_tokens(cfg, tok, p);
            }
            let mut out = Vec::with_capacity(tokens.len());
            for &tok in &tokens {
                out.push(NgramPrep::new(&model, &pool, ple_w, tok, prev)?);
                prev = next_prev_tokens(cfg, tok, prev);
            }
            Ok(out)
        })))
    }

    /// The results of `start_ngram_prep`, or the same work done now for any further n-gram layer.
    fn ngram_prep(&self, ahead: &mut NgramAhead, tokens: &[u32], ple_w: &PleLayerWeights) -> Result<Vec<NgramPrep>, String> {
        let t = moe_prof::start();
        let res = ahead.take().unwrap_or_else(|| {
            let mut prev = self.ple_state.as_ref().ok_or("missing PLE state")?.prev_tokens;
            tokens
                .iter()
                .map(|&tok| {
                    let prep = NgramPrep::new(&self.model, &self.pool, ple_w, tok, prev);
                    prev = next_prev_tokens(&self.model.cfg, tok, prev);
                    prep
                })
                .collect()
        });
        if let Some(t) = t {
            moe_prof::NGRAM_ROWS.add(t);
        }
        res
    }

    fn invoke_layer_start(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        layer: usize,
        pos: usize,
        want_lookahead_hidden: bool,
        route_out: &mut Qwen4RouteOut,
    ) -> Result<(), String> {
        // C3-07a: never overlap Method 8 with a serving Method 27 on the same handle. A no-op when
        // already paused (e.g. by the previous token's Method 3); Method 27 re-arms lazily on the
        // next MoE step. S24 Ultra A/B: decode change within run-to-run noise (-2%, n=4/arm).
        self.pause_step_link()?;
        let mut desc = model.layer_descs[layer];
        desc.pos = pos as u32;
        desc.state_dsp_va = self.state_dsp_va as u32;
        let mut stats = [0u64; 4];
        if want_lookahead_hidden {
            let hs = model.cfg.hidden_size;
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&desc as *const Qwen4LayerDesc) as *mut c_void,
                        n_len: std::mem::size_of::<Qwen4LayerDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&self.aux_buf),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_streams.as_ptr() as *mut c_void,
                        n_len: self.h_streams.len() * 4,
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
                        n_len: hs * 4,
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 8, 3, 3, &mut args)?;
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
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&self.aux_buf),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_streams.as_ptr() as *mut c_void,
                        n_len: self.h_streams.len() * 4,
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
            model.rpc.invoke(model.dsp_handle, 8, 3, 2, &mut args)?;
        }
        if moe_prof::on() {
            moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[1]));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_moe_step(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        method: u32,
        step: &Qwen4MoeStepDesc,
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
        let hc_hs = model.cfg.hc_hidden_size();
        if let Some(link) = self.step_link.as_mut() {
            let t = moe_prof::start();
            for (&p, &sync_len) in miss_ptrs.iter().zip(miss_sync_lens) {
                cache_write_back(p as *const u8, sync_len);
            }
            link.post_with_sync_lens(
                method,
                step.as_bytes(),
                &self.aux_buf,
                miss_vas,
                miss_sync_lens,
                miss_slot_strides,
            )?;
            let h_out: &mut [f32] = match step.return_h_streams {
                1 => &mut self.h_streams[..hc_hs],
                2 => &mut self.lookahead_hidden[..hs],
                _ => &mut [],
            };
            link.wait(stats, Some(next_route.as_bytes_mut()), h_out)?;
            if let Some(t) = t {
                moe_prof::RPC.add(t);
                moe_prof::DSP_EXPERTS.add_ns(utimer_ns(stats[2]));
                moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[3]));
            }
            return Ok(());
        }
        // Respect FastRPC n_in + n_out <= 16 limit (2 fixed in + 3 fixed out = 5 -> max 11 inline misses).
        let (inline_miss_ptrs, inline_miss_lens): (&[usize], &[usize]) = if miss_ptrs.len() > 11 {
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
        let mut args: Vec<RemoteArg> = Vec::with_capacity(5 + inline_miss_ptrs.len());
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (step as *const Qwen4MoeStepDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4MoeStepDesc>(),
            },
        });
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: self.aux_buf.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(&self.aux_buf),
            },
        });
        for (&mp, &sync_len) in inline_miss_ptrs.iter().zip(inline_miss_lens) {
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
                    pv: self.h_streams.as_mut_ptr().cast(),
                    n_len: hc_hs * 4,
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

        model.rpc.invoke(model.dsp_handle, method, n_in, 3, &mut args)?;
        if moe_prof::on() {
            moe_prof::DSP_EXPERTS.add_ns(utimer_ns(stats[2]));
            moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[3]));
        }
        Ok(())
    }

    fn collapse_output_hc_single(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        h_streams: &[f32],
        out_mixed: &mut [f32],
    ) -> Result<(), String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;

        let inv_hc = 1.0 / (hc as f32);
        group_rmsnorm(
            h_streams,
            &model.output_hc_norm,
            hs,
            cfg.rms_norm_eps,
            &mut self.hc_norm_buf,
        );
        quantize_act_q8_g32(
            &self.hc_norm_buf,
            &mut self.act_q[..hc_hs],
            &mut self.act_sc[..hc_hs / 32],
            &mut self.act_sum[..hc_hs / 32],
        );
        let down_v = model.weights.matrix(&model.output_hc_down)?;
        gemv_view_pool(
            &self.pool,
            down_v,
            &self.hc_norm_buf,
            &self.act_q[..hc_hs],
            &self.act_sc[..hc_hs / 32],
            &self.act_sum[..hc_hs / 32],
            &mut self.hc_down_act,
        );
        for v in &mut self.hc_down_act {
            *v = silu(*v * inv_hc);
        }
        quantize_act_q8_g32(
            &self.hc_down_act,
            &mut self.act_q[..lr],
            &mut self.act_sc[..lr / 32],
            &mut self.act_sum[..lr / 32],
        );
        let up_v = model.weights.matrix(&model.output_hc_up)?;
        gemv_view_pool(
            &self.pool,
            up_v,
            &self.hc_down_act,
            &self.act_q[..lr],
            &self.act_sc[..lr / 32],
            &self.act_sum[..lr / 32],
            &mut self.hc_up_buf,
        );
        out_mixed.fill(0.0);
        for s in 0..hc {
            let off = s * hs;
            for d in 0..hs {
                out_mixed[d] += sigmoid(self.hc_up_buf[off + d]) * self.hc_norm_buf[off + d];
            }
        }
        for d in 0..hs {
            out_mixed[d] *= inv_hc;
        }
        Ok(())
    }

    fn compute_final_logits(&mut self, model: &Qwen4MoeHexagonModel) -> Result<(), String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;

        // 3. Final output_hc collapse (~0.1 ms)
        let h_tmp = std::mem::take(&mut self.h_streams);
        let mut m_tmp = std::mem::take(&mut self.mixed_in);
        let collapse_res = self.collapse_output_hc_single(model, &h_tmp, &mut m_tmp);
        self.h_streams = h_tmp;
        self.mixed_in = m_tmp;
        collapse_res?;

        // 4. Static lm_head on Hexagon v75 (~11 ms at 25 GB/s!)
        if model.lm_head_dsp_va != 0 {
            // C3-07a: pause Method 27 before Method 3 (see invoke_layer_start).
            self.pause_step_link()?;
            let gemv_params = [
                cfg.vocab_size as u32,
                hs as u32,
                model.lm_head_sc_off,
                0u32,
                model.lm_head_dsp_va as u32,
            ];
            let mut dummy = [0u32; 1];
            let mut lm_stats = [0u64; 4];
            let mut lm_args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: dummy.as_mut_ptr().cast(),
                        n_len: 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.mixed_in.as_ptr() as *mut c_void,
                        n_len: hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: gemv_params.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&gemv_params),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.logits.as_mut_ptr().cast(),
                        n_len: cfg.vocab_size * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: lm_stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&lm_stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 3, 3, 2, &mut lm_args)?;
            if moe_prof::on() {
                moe_prof::DSP_HEAD.add_ns(utimer_ns(lm_stats[1]));
            }
        } else {
            quantize_act_q8_g32(
                &self.mixed_in,
                &mut self.act_q[..hs],
                &mut self.act_sc[..hs / 32],
                &mut self.act_sum[..hs / 32],
            );
            let lm_v = model.weights.matrix(&model.lm_head_name)?;
            gemv_view_pool(
                &self.pool,
                lm_v,
                &self.mixed_in,
                &self.act_q[..hs],
                &self.act_sc[..hs / 32],
                &self.act_sum[..hs / 32],
                &mut self.logits,
            );
        }
        self.logits_valid = true;
        Ok(())
    }

    /// Batched `output_hc` collapse + Method 10 4-HVX `lm_head` GEMM for `batch` (`2..=4`) tokens:
    /// streams the 286 MB `lm_head` ONCE from LPDDR5X for all draft tokens!
    fn compute_final_logits_batch(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        batch: usize,
    ) -> Result<(), String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let vocab = cfg.vocab_size;

        let h_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut m_b = std::mem::take(&mut self.verify_mixed_b);
        let mut collapse_res = Ok(());
        for t in 0..batch {
            let res = self.collapse_output_hc_single(
                model,
                &h_b[t * hc_hs..(t + 1) * hc_hs],
                &mut m_b[t * hs..(t + 1) * hs],
            );
            if res.is_err() {
                collapse_res = res;
                break;
            }
        }
        self.verify_h_streams_b = h_b;
        self.verify_mixed_b = m_b;
        collapse_res?;

        if model.lm_head_dsp_va != 0 && (hs & 255) == 0 {
            let params = [
                vocab as u32,
                hs as u32,
                model.lm_head_sc_off,
                batch as u32,
                model.lm_head_dsp_va as u32,
                0u32,
            ];
            let mut dummy = [0u32; 1];
            let mut lm_stats = [0u64; 4];
            let mut lm_args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: dummy.as_mut_ptr().cast(),
                        n_len: 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_mixed_b.as_ptr() as *mut c_void,
                        n_len: batch * hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: params.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&params),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_logits_batch.as_mut_ptr().cast(),
                        n_len: batch * vocab * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: lm_stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&lm_stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 10, 3, 2, &mut lm_args)?;
        } else {
            let lm_v = model.weights.matrix(&model.lm_head_name)?;
            for t in 0..batch {
                let mt = &self.verify_mixed_b[t * hs..(t + 1) * hs];
                quantize_act_q8_g32(
                    mt,
                    &mut self.act_q[..hs],
                    &mut self.act_sc[..hs / 32],
                    &mut self.act_sum[..hs / 32],
                );
                gemv_view_pool(
                    &self.pool,
                    lm_v,
                    mt,
                    &self.act_q[..hs],
                    &self.act_sc[..hs / 32],
                    &self.act_sum[..hs / 32],
                    &mut self.verify_logits_batch[t * vocab..(t + 1) * vocab],
                );
            }
        }
        Ok(())
    }

    pub fn yield_dsp(&mut self) {
        let _ = self.pause_step_link();
        self.model.yield_dsp();
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        if compute_logits && moe_prof::on() && std::env::var("AEGON_MOE_REPLAY").is_ok_and(|v| v == "1") {
            return self.forward_token_twice(token_id);
        }
        self.forward_token_once(token_id, compute_logits)
    }

    /// Measurement only (`AEGON_MOE_REPLAY=1`): run the token, rewind, and run it again with every
    /// expert it needs already in memory. The second run's time is what a token costs without loads.
    fn forward_token_twice(&mut self, token_id: u32) -> Result<(), String> {
        let model = Arc::clone(&self.model);
        moe_prof::set_phase(moe_prof::UNTIMED);
        let (pos, h, ple) = (self.pos, self.h_streams.clone(), self.ple_state.clone());
        let state = self.save_deltanet_state_for_debug(&model)?;
        moe_prof::set_phase(moe_prof::NORMAL);
        self.forward_token_once(token_id, true)?;
        moe_prof::set_phase(moe_prof::UNTIMED);
        let logits = self.logits.clone();
        self.expert_cache.drain_prefetches();
        self.pos = pos;
        self.h_streams.copy_from_slice(&h);
        self.ple_state = ple;
        self.restore_deltanet_state_for_debug(&model, &state)?;
        let lookahead = std::mem::replace(&mut self.lookahead_enabled, false);
        moe_prof::set_phase(moe_prof::WARM);
        let res = self.forward_token_once(token_id, true);
        moe_prof::set_phase(moe_prof::NORMAL);
        self.lookahead_enabled = lookahead;
        res?;
        let diff = logits.iter().zip(&self.logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if diff != 0 {
            eprintln!("[moe-prof] replay at {pos} changed {diff} logits");
        }
        Ok(())
    }

    fn forward_token_once(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let _ = self.expert_cache.maybe_check_t2_pressure(self.pinned_bytes());
        let t_step = moe_prof::start();
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let top_k = cfg.num_experts_per_tok;
        let stats_before = self.expert_cache.stats();

        let mut ngram = self.start_ngram_prep(&[token_id]);

        // 1. Token embedding -> repeat across 4 HC streams
        model
            .weights
            .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.mixed_in)?;
        for s in 0..hc {
            self.h_streams[s * hs..(s + 1) * hs].copy_from_slice(&self.mixed_in);
        }

        // Precompute RoPE cos/sin
        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[i] = ang.cos();
            self.aux_buf[64 + i] = ang.sin();
        }

        // 2. 40 Layers — 100% Hexagon v75 4-HVX with Async DSP + UFS Miss Pipelining + L+1 Lookahead!
        let mut route = Qwen4RouteOut::default();
        let mut next_route = Qwen4RouteOut::default();
        let mut stats = [0u64; 4];

        let mut trunk_already_run = false;
        let mut have_lookahead_hidden = false;
        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    let prep = self.ngram_prep(&mut ngram, &[token_id], ple_w)?;
                    self.run_ple_layer(token_id, ple_w, &prep[0])?;
                }
                let want_la = self.lookahead_enabled && (l + 1 < cfg.num_hidden_layers);
                self.invoke_layer_start(&model, l, pos, want_la, &mut route)?;
                have_lookahead_hidden = want_la;
            }

            let en = &model.expert_names[l];
            let slot_stride = self.expert_cache.slot_stride();

            // Partition Layer l's experts into cached hits vs PrefetchPending vs demand misses
            // (pins Layer l's slots to current_epoch so L+1 prefetch below never clobbers them!)
            let plan = self.expert_cache.plan_decode_layer(
                &model.weights,
                l,
                en,
                &route.top_idx[..top_k],
                &route.top_w[..top_k],
            )?;

            // Capture last prefill token's layer-0 router choices for post-prefill decode warm-up.
            if self.recording_prefill_preds && l == 0 {
                let slot_vec = &mut self.prefill_last_preds[0];
                slot_vec.clear();
                for k in 0..top_k {
                    // top_w is normalized over top-k (~0.6 of full softmax mass on Qwen4-35B).
                    slot_vec.push((route.top_idx[k], route.top_w[k] * 0.6));
                }
            }

            // L+1 Lookahead: predict Layer l+1's top-K + softmax probabilities from Layer l's
            // residual hidden state (`g_q4_mixed_in`) using Layer l+1's RAM-resident 8-bit router,
            // and submit confidence-gated PrefetchPool jobs to overlap with Layer l's MoE + Layer l+1's trunk!
            if self.lookahead_enabled && have_lookahead_hidden && l + 1 < cfg.num_hidden_layers {
                let t = moe_prof::start();
                predict_batch_lookahead_with_probs(
                    &self.lookahead_hidden,
                    1,
                    hs,
                    &self.lookahead_routers[l + 1],
                    cfg.num_experts,
                    top_k,
                    top_k.min(self.prefetch_top),
                    &mut self.lookahead_eids,
                    &mut self.lookahead_scratch,
                );
                if self.recording_prefill_preds {
                    self.prefill_last_preds[l + 1].clear();
                    self.prefill_last_preds[l + 1].extend_from_slice(&self.lookahead_eids);
                }
                let _ = self.expert_cache.hint_next_layer_experts_gated(
                    &model.weights,
                    l + 1,
                    &model.expert_names[l + 1],
                    &self.lookahead_eids,
                );
                if let Some(t) = t {
                    moe_prof::PREDICT.add(t);
                }
            }

            let can_fuse_next =
                (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
            let want_next_lookahead =
                can_fuse_next && self.lookahead_enabled && (l + 2 < cfg.num_hidden_layers);
            let make_base_step = |items: &[StepExpertItem], with_next: bool| {
                let mut s = build_moe_step_desc(
                    en,
                    hs,
                    hc,
                    cfg.moe_intermediate_size,
                    top_k,
                    items,
                );
                if with_next {
                    if can_fuse_next {
                        s.has_next_layer = 1;
                        s.next_layer = model.layer_descs[l + 1];
                        s.next_layer.pos = pos as u32;
                        s.next_layer.state_dsp_va = self.state_dsp_va as u32;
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
                // Fast path (100% DSP-coherent cache hit): 1-RPC Method 9!
                let hit_items = plan.hit_items();
                let step = make_base_step(&hit_items, true);
                self.invoke_moe_step(
                    &model,
                    9,
                    &step,
                    &[],
                    &[],
                    &[],
                    &[],
                    &mut next_route,
                    &mut stats,
                )?;
            } else if plan.miss_jobs.is_empty() {
                // All non-hit experts were already prefetched into RAM: zero UFS copy, 1-RPC Method 9
                // with FastRPC cache coherence sync via `plan.miss_ptrs`!
                let all_exec = plan.all_items();
                let step = make_base_step(&all_exec, true);
                self.invoke_moe_step(
                    &model,
                    9,
                    &step,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &plan.miss_slot_strides,
                    &mut next_route,
                    &mut stats,
                )?;
            } else if plan.hits.len() < 4 || plan.miss_jobs.len() < 2 {
                // Balanced 1-RPC Method 9: avoids second RPC + 4-HVX imbalance on 1-miss or cold layers!
                let t = moe_prof::start();
                run_miss_jobs_dio(
                    &plan.miss_jobs,
                    en,
                    slot_stride,
                    self.expert_cache.direct_pool(),
                )?;
                if let Some(t) = t {
                    moe_prof::DEMAND_SYNC.add(t);
                }
                let all_exec = plan.all_items();
                let step = make_base_step(&all_exec, true);
                self.invoke_moe_step(
                    &model,
                    9,
                    &step,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &plan.miss_slot_strides,
                    &mut next_route,
                    &mut stats,
                )?;
            } else {
                // Partial hit: TRUE concurrent Hexagon v75 (Method 14 hits) + ARM64 UFS (misses)!
                let hit_items = plan.hit_items();
                let hit_step = make_base_step(&hit_items, false);
                let t = moe_prof::start();
                let dio_pool = self.expert_cache.direct_pool();
                if let Some(link) = self.step_link.as_mut() {
                    link.post(14, hit_step.as_bytes(), &self.aux_buf, &[], 0)?;
                    std::thread::scope(|s| {
                        run_miss_jobs_in_scope_dio(s, &plan.miss_jobs, en, slot_stride, dio_pool)
                    })?;
                    let mut hit_stats = [0u64; 4];
                    link.wait(&mut hit_stats, None, &mut [])?;
                    if moe_prof::on() {
                        moe_prof::DSP_EXPERTS.add_ns(utimer_ns(hit_stats[1]));
                    }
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
                            let t = moe_prof::start();
                            let res = model.rpc.invoke(model.dsp_handle, 14, 1, 1, &mut hit_args);
                            if let Some(t) = t {
                                moe_prof::RPC_OVERLAP.add(t);
                                moe_prof::DSP_EXPERTS.add_ns(utimer_ns(hit_stats[1]));
                            }
                            res
                        });
                        let miss_res = run_miss_jobs_in_scope_dio(
                            s,
                            &plan.miss_jobs,
                            en,
                            slot_stride,
                            dio_pool,
                        );
                        let rpc_join = rpc_handle
                            .join()
                            .map_err(|_| "Method 14 worker thread panicked".to_string())?;
                        rpc_join?;
                        miss_res
                    });
                    rpc_res?;
                }
                if let Some(t) = t {
                    moe_prof::DEMAND_OVERLAP.add(t);
                }

                // Complete ONLY missed/prefetched-sync experts + HC inject + fused next_layer via Method 15!
                let miss_items = plan.miss_items();
                let miss_step = make_base_step(&miss_items, true);
                self.invoke_moe_step(
                    &model,
                    15,
                    &miss_step,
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

        self.pos += 1;
        if self.profile {
            self.prof_tokens += 1;
        }
        if debug_moe_enabled() && compute_logits {
            let sa = self.expert_cache.stats();
            let dh = sa.hits - stats_before.hits;
            let dm = sa.misses - stats_before.misses;
            let tot = (dh + dm).max(1);
            eprintln!(
                "[aegon-qwen4-moe] decode pos={} hits={} misses={} hit_rate={:.1}% pf_hit={} pf_waste={} slots={}",
                pos,
                dh,
                dm,
                100.0 * (dh as f64) / (tot as f64),
                sa.prefetch_hits - stats_before.prefetch_hits,
                sa.prefetch_wasted - stats_before.prefetch_wasted,
                self.expert_cache.slot_count()
            );
        }
        if !compute_logits {
            self.logits_valid = false;
            return Ok(());
        }

        let t = moe_prof::start();
        let res = self.compute_final_logits(&model);
        if res.is_ok() && (self.profile || self.logits_hash_enabled) {
            self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
            self.logits_hash_steps += 1;
        }
        if let (Some(t), Some(t_step)) = (t, t_step) {
            moe_prof::LOGITS.add(t);
            moe_prof::STEP.add(t_step);
        }
        res
    }

    fn invoke_prefill_moe_chunk(
        model: &Qwen4MoeHexagonModel,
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

    /// Shared 40-layer Method 16 batched chunk runner used by both `prefill_tokens` (B <= 32)
    /// and `forward_verify_batch` (B = 2..=4, with per-step DeltaNet & PLE snapshot capture).
    /// Fuses Layer `l`'s final MoE chunk with Layer `l+1`'s batched dense trunk (flags bit 4)
    /// whenever Layer `l+1` has no host PLE, cutting FastRPC round-trips by 38/step on 40L models.
    fn run_method16_chunk(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        chunk_toks: &[u32],
        pos0: usize,
        capture_snaps: bool,
        need_final_h: bool,
        h_streams_b: &mut [f32],
        aux_batch: &mut [f32],
        routes: &mut [Qwen4RouteOut],
    ) -> Result<(), String> {
        if let Some(link) = self.step_link.as_mut() {
            link.pause()?;
        }
        let cfg = &model.cfg;
        let batch = chunk_toks.len();
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let top_k = cfg.num_experts_per_tok;
        let mut dummy_in = [0.0f32; 1];
        let mut trunk_stats = [0u64; 4];

        let mut ngram = self.start_ngram_prep(chunk_toks);

        // 1. Embeddings + RoPE tables for all `batch` tokens
        for (t, &tok) in chunk_toks.iter().enumerate() {
            model
                .weights
                .lookup_row_f32("token_embd.weight", tok as usize, &mut self.mixed_in)?;
            let base = t * hc_hs;
            for s in 0..hc {
                h_streams_b[base + s * hs..base + (s + 1) * hs].copy_from_slice(&self.mixed_in);
            }
            let pos_f = (pos0 + t) as f32;
            let ab = &mut aux_batch[t * 128..(t + 1) * 128];
            for (i, &inv_f) in model.inv_freq.iter().enumerate() {
                let ang = pos_f * inv_f;
                ab[i] = ang.cos();
                ab[64 + i] = ang.sin();
            }
        }

        // 2. 40 Layers: Fused Batched Dense Trunk + Double-Buffered Expert-Grouped Q2_G32/Q2_G64 MoE!
        let mut trunk_already_run = false;
        let mut have_la_mixed = false;
        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                let has_ple = model.ple_weights[l].is_some();
                if let Some(ple_w) = &model.ple_weights[l] {
                    let prep = self.ngram_prep(&mut ngram, chunk_toks, ple_w)?;
                    for (t, &tok) in chunk_toks.iter().enumerate() {
                        let base = t * hc_hs;
                        self.h_streams
                            .copy_from_slice(&h_streams_b[base..base + hc_hs]);
                        self.run_ple_layer(tok, ple_w, &prep[t])?;
                        h_streams_b[base..base + hc_hs].copy_from_slice(&self.h_streams);
                        if capture_snaps && t + 1 < batch {
                            if let Some(ple) = &self.ple_state {
                                self.verify_ple_snaps.capture_step(t, ple);
                            }
                        }
                    }
                }

                let load_h_in = (l == 0) || has_ple;
                let mut ldesc = model.layer_descs[l];
                ldesc.pos = pos0 as u32;
                ldesc.state_dsp_va = self.state_dsp_va as u32;

                let use_dn_snap =
                    capture_snaps && batch >= 2 && cfg.is_recurrent(l) && self.snap_dsp_va != 0;
                let (snap_conv_off, snap_s_off) = if use_dn_snap {
                    model.layer_snap_offs[l]
                } else {
                    (0u32, 0u32)
                };

                let want_la = self.lookahead_enabled && (l + 1 < cfg.num_hidden_layers);
                if want_la && self.lookahead_mixed_b.len() < batch * hs {
                    self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
                }
                let trunk_flags =
                    (if load_h_in { 1u32 } else { 0u32 }) | if want_la { 2u32 } else { 0u32 };

                let trunk_desc = Qwen4PrefillDesc {
                    op_code: 0,
                    batch: batch as u32,
                    flags: trunk_flags,
                    hs: hs as u32,
                    hc: hc as u32,
                    inter: cfg.moe_intermediate_size as u32,
                    gate_bytes: 0,
                    up_bytes: 0,
                    n_groups: 0,
                    snap_dsp_va: if use_dn_snap {
                        self.snap_dsp_va as u32
                    } else {
                        0
                    },
                    snap_step_stride: if use_dn_snap {
                        model.snap_step_stride as u32
                    } else {
                        0
                    },
                    snap_conv_off,
                    snap_s_off,
                    exps_had_log2: 0,
                    top_k: top_k as u32,
                    layer: ldesc,
                };
                if want_la {
                    let mut trunk_args = [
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
                        if load_h_in {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: h_streams_b.as_ptr() as *mut c_void,
                                    n_len: batch * hc_hs * 4,
                                },
                            }
                        } else {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: dummy_in.as_mut_ptr().cast(),
                                    n_len: 4,
                                },
                            }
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
                    model.rpc.invoke(model.dsp_handle, 16, 3, 3, &mut trunk_args)?;
                } else {
                    let mut trunk_args = [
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
                        if load_h_in {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: h_streams_b.as_ptr() as *mut c_void,
                                    n_len: batch * hc_hs * 4,
                                },
                            }
                        } else {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: dummy_in.as_mut_ptr().cast(),
                                    n_len: 4,
                                },
                            }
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
                    model.rpc.invoke(model.dsp_handle, 16, 3, 2, &mut trunk_args)?;
                }
                have_la_mixed = want_la;
            }

            // Group all batch * top_k routed pairs by unique expert_id and plan hits/pending/misses
            // (pins Layer l's slots to current_epoch before submitting L+1 lookahead prefetches!)
            let en = &model.expert_names[l];
            let slot_stride = self.expert_cache.slot_stride();
            let plan = self.expert_cache.plan_grouped_batch(
                &model.weights,
                l,
                en,
                &routes[..batch],
                top_k,
            )?;

            // Capture last prefill token's layer-0 router choices for post-prefill warm-up.
            if need_final_h && !capture_snaps && l == 0 && batch > 0 {
                let r_last = &routes[batch - 1];
                let slot_vec = &mut self.prefill_last_preds[0];
                slot_vec.clear();
                for k in 0..top_k {
                    slot_vec.push((r_last.top_idx[k], r_last.top_w[k] * 0.6));
                }
            }

            // L+1 Lookahead: submit confidence-gated predicted experts for Layer l+1 to overlap
            // with Layer l's Method 16 MoE chunks + Layer l+1's fused dense trunk!
            if have_la_mixed && l + 1 < cfg.num_hidden_layers {
                if need_final_h && !capture_snaps && batch > 0 {
                    let last_h = &self.lookahead_mixed_b[(batch - 1) * hs..batch * hs];
                    predict_batch_lookahead_with_probs(
                        last_h,
                        1,
                        hs,
                        &self.lookahead_routers[l + 1],
                        cfg.num_experts,
                        top_k,
                        top_k,
                        &mut self.prefill_last_preds[l + 1],
                        &mut self.lookahead_scratch,
                    );
                }
                let max_cand = (batch * top_k).min(MAX_BATCH_LOOKAHEAD_EXPERTS);
                predict_batch_lookahead_with_probs(
                    &self.lookahead_mixed_b[..batch * hs],
                    batch,
                    hs,
                    &self.lookahead_routers[l + 1],
                    cfg.num_experts,
                    top_k,
                    max_cand,
                    &mut self.lookahead_eids,
                    &mut self.lookahead_scratch,
                );
                let _ = self.expert_cache.hint_next_layer_experts_gated(
                    &model.weights,
                    l + 1,
                    &model.expert_names[l + 1],
                    &self.lookahead_eids,
                );
            }

            let can_fuse_next =
                (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
            let want_next_la =
                can_fuse_next && self.lookahead_enabled && (l + 2 < cfg.num_hidden_layers);
            if want_next_la && self.lookahead_mixed_b.len() < batch * hs {
                self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
            }
            let next_needs_h = (l + 1 < cfg.num_hidden_layers
                && model.ple_weights[l + 1].is_some())
                || (l + 1 == cfg.num_hidden_layers && need_final_h);

            let make_moe_desc = |n_groups: usize, flags: u32, fuse_next: bool| {
                let mut desc = build_prefill_moe_desc(
                    en,
                    batch,
                    hs,
                    hc,
                    cfg.moe_intermediate_size,
                    top_k,
                    n_groups,
                    flags,
                );
                if fuse_next {
                    let nl = l + 1;
                    desc.flags |= 16u32 | if want_next_la { 32u32 } else { 0u32 };
                    let mut nldesc = model.layer_descs[nl];
                    nldesc.pos = pos0 as u32;
                    nldesc.state_dsp_va = self.state_dsp_va as u32;
                    desc.layer = nldesc;
                    let use_dn_snap = capture_snaps
                        && batch >= 2
                        && cfg.is_recurrent(nl)
                        && self.snap_dsp_va != 0;
                    if use_dn_snap {
                        let (sc, ss) = model.layer_snap_offs[nl];
                        desc.snap_dsp_va = self.snap_dsp_va as u32;
                        desc.snap_step_stride = model.snap_step_stride as u32;
                        desc.snap_conv_off = sc;
                        desc.snap_s_off = ss;
                    }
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

            if miss_ranges.is_empty() {
                // 100% cache hit: single Method 16 (op=1) RPC (+ optional fused Layer l+1 trunk)!
                let flags = 1u32 | 2u32 | if !can_fuse_next && next_needs_h { 4u32 } else { 0u32 };
                let desc = make_moe_desc(plan.hit_groups.len(), flags, can_fuse_next);
                let h_out_opt = if !can_fuse_next && next_needs_h {
                    Some(&mut h_streams_b[..batch * hc_hs])
                } else {
                    None
                };
                let next_ro_opt = if can_fuse_next {
                    Some(&mut routes[..batch])
                } else {
                    None
                };
                let next_la_opt = if want_next_la {
                    Some(&mut self.lookahead_mixed_b[..batch * hs])
                } else {
                    None
                };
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
                // Double-buffered pipeline: overlap Hexagon DSP chunk execution with ARM64 UFS loads!
                let dio_pool = self.expert_cache.direct_pool();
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
                        let miss_res = run_miss_jobs_opt_in_scope_dio(
                            s,
                            &plan.miss_jobs[first_miss_range],
                            en,
                            slot_stride,
                            dio_pool,
                        );
                        let rpc_join = rpc_handle
                            .join()
                            .map_err(|_| "Method 16 hit thread panicked".to_string())?;
                        rpc_join?;
                        miss_res
                    });
                    rpc_res?;
                    true
                } else {
                    run_miss_jobs_opt_dio(&plan.miss_jobs[first_miss_range], en, slot_stride, dio_pool)?;
                    false
                };

                for ci in 0..miss_ranges.len() {
                    let r_cur = miss_ranges[ci].clone();
                    let is_last = ci + 1 == miss_ranges.len();
                    let fuse_this = is_last && can_fuse_next;
                    let flags = (if ci == 0 && !did_prequant { 1u32 } else { 0u32 })
                        | if is_last {
                            2u32 | if !fuse_this && next_needs_h { 4u32 } else { 0u32 }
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
                            let miss_res = run_miss_jobs_opt_in_scope_dio(
                                s,
                                &plan.miss_jobs[r_next],
                                en,
                                slot_stride,
                                dio_pool,
                            );
                            let rpc_join = rpc_handle
                                .join()
                                .map_err(|_| "Method 16 miss thread panicked".to_string())?;
                            rpc_join?;
                            miss_res
                        });
                        rpc_res?;
                    } else {
                        let h_out_opt = if !fuse_this && next_needs_h {
                            Some(&mut h_streams_b[..batch * hc_hs])
                        } else {
                            None
                        };
                        let next_ro_opt = if fuse_this {
                            Some(&mut routes[..batch])
                        } else {
                            None
                        };
                        let next_la_opt = if fuse_this && want_next_la {
                            Some(&mut self.lookahead_mixed_b[..batch * hs])
                        } else {
                            None
                        };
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

    fn dbg_probe_ctrl(
        model: &Qwen4MoeHexagonModel,
        flags: u32,
        tok_idx: u32,
        layer_or_n: u32,
        clear_log: bool,
        dsp_va: u32,
        n_bytes: u32,
        in_data: Option<&[u8]>,
        out_data: Option<&mut [u8]>,
    ) -> Result<(), String> {
        let desc = Qwen4PrefillDesc {
            op_code: 2,
            batch: tok_idx,
            flags,
            hs: layer_or_n,
            hc: u32::from(clear_log),
            gate_bytes: dsp_va,
            up_bytes: n_bytes,
            ..Default::default()
        };
        let mut dummy_out = [0u8; 4];
        let mut args: Vec<RemoteArg> = Vec::with_capacity(3);
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (&desc as *const Qwen4PrefillDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
            },
        });
        if let Some(inp) = in_data {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: inp.as_ptr() as *mut c_void,
                    n_len: inp.len(),
                },
            });
        }
        let n_in = args.len() as u32;
        if let Some(out) = out_data {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: out.as_mut_ptr().cast(),
                    n_len: out.len(),
                },
            });
        } else {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: dummy_out.as_mut_ptr().cast(),
                    n_len: dummy_out.len(),
                },
            });
        }
        model.rpc.invoke(model.dsp_handle, 16, n_in, 1, &mut args)
    }

    /// Print and reset the DSP's own time per trunk step (`AEGON_PROFILE=1`), in ms per 40 layers.
    fn report_trunk_steps(&self, label: &str) {
        let mut ticks = [0u64; Q4_TRUNK_STEPS.len() + 1];
        // SAFETY: plain integers, viewed as bytes for the call.
        let bytes = unsafe { std::slice::from_raw_parts_mut(ticks.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(&ticks)) };
        if Self::dbg_probe_ctrl(&self.model, 5, 0, 0, false, 0, 0, None, Some(bytes)).is_err() {
            return;
        }
        let layers = ticks[Q4_TRUNK_STEPS.len()];
        if layers == 0 {
            return;
        }
        let tokens = layers as f64 / self.model.cfg.num_hidden_layers as f64;
        let steps: Vec<String> = Q4_TRUNK_STEPS
            .iter()
            .zip(&ticks)
            .map(|(name, &t)| format!("{name} {:.2}", utimer_ns(t) as f64 / 1e6 / tokens))
            .collect();
        eprintln!("[moe-prof {label} trunk] tokens={tokens:.0} ms: {}", steps.join(" | "));
    }

    fn save_deltanet_state_for_debug(&self, model: &Qwen4MoeHexagonModel) -> Result<Vec<u8>, String> {
        let total: usize = model.restore_entries.iter().map(|e| e.n_bytes as usize).sum();
        let mut buf = vec![0u8; total];
        let mut off = 0usize;
        const CHUNK: usize = 256 * 1024;
        for e in &model.restore_entries {
            let n = e.n_bytes as usize;
            let mut rem = n;
            let mut cur = 0usize;
            while rem > 0 {
                let take = rem.min(CHUNK);
                let va = (self.state_dsp_va as u32) + e.dst_off + (cur as u32);
                Self::dbg_probe_ctrl(
                    model,
                    3,
                    0,
                    0,
                    false,
                    va,
                    take as u32,
                    None,
                    Some(&mut buf[off + cur..off + cur + take]),
                )?;
                cur += take;
                rem -= take;
            }
            off += n;
        }
        Ok(buf)
    }

    fn restore_deltanet_state_for_debug(
        &self,
        model: &Qwen4MoeHexagonModel,
        buf: &[u8],
    ) -> Result<(), String> {
        let mut off = 0usize;
        const CHUNK: usize = 256 * 1024;
        for e in &model.restore_entries {
            let n = e.n_bytes as usize;
            let mut rem = n;
            let mut cur = 0usize;
            while rem > 0 {
                let take = rem.min(CHUNK);
                let va = (self.state_dsp_va as u32) + e.dst_off + (cur as u32);
                Self::dbg_probe_ctrl(
                    model,
                    4,
                    0,
                    0,
                    false,
                    va,
                    take as u32,
                    Some(&buf[off + cur..off + cur + take]),
                    None,
                )?;
                cur += take;
                rem -= take;
            }
            off += n;
        }
        Ok(())
    }

    fn read_dbg_log(&self, model: &Qwen4MoeHexagonModel) -> Result<Vec<Qwen4DbgEntry>, String> {
        let n_layers = model.cfg.num_hidden_layers.min(Q4_DBG_MAX_LAYERS);
        let n_entries = n_layers * Q4_DBG_MAX_TOKS * Q4_DBG_NUM_STAGES;
        let mut entries = vec![Qwen4DbgEntry::default(); n_entries];
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                entries.as_mut_ptr() as *mut u8,
                n_entries * std::mem::size_of::<Qwen4DbgEntry>(),
            )
        };
        Self::dbg_probe_ctrl(
            model,
            2,
            0,
            n_layers as u32,
            false,
            0,
            0,
            None,
            Some(out_bytes),
        )?;
        Ok(entries)
    }

    /// Phone-side diagnostic triggered ONLY when `AEGON_HEXAGON_VERIFY_DEBUG=1`.
    /// Runs shadow single-token decode against the exact same pre-state, restores state, runs the
    /// batched verify pass, and reports the first layer + stage (or final logits) with any bit diff.
    fn forward_verify_batch_debug(
        &mut self,
        model: &Arc<Qwen4MoeHexagonModel>,
        tokens: &[u32],
        logits_out: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        let pos0 = self.pos;
        let vocab = model.cfg.vocab_size;
        let saved_h = self.h_streams.clone();
        let saved_ple = self.ple_state.clone();
        let saved_dn = self.save_deltanet_state_for_debug(model)?;

        let mut single_logits: Vec<Vec<f32>> = Vec::with_capacity(b);
        Self::dbg_probe_ctrl(model, 1, 0, 0, true, 0, 0, None, None)?;
        for (t, &tok) in tokens.iter().enumerate() {
            Self::dbg_probe_ctrl(model, 1, t as u32, 0, false, 0, 0, None, None)?;
            self.forward_token(tok, true)?;
            single_logits.push(self.logits.clone());
        }
        let single_log = self.read_dbg_log(model)?;
        Self::dbg_probe_ctrl(model, 0, 0, 0, false, 0, 0, None, None)?;

        // Restore exact pre-step state so the batched run starts identically
        self.pos = pos0;
        self.h_streams.copy_from_slice(&saved_h);
        self.ple_state = saved_ple;
        self.restore_deltanet_state_for_debug(model, &saved_dn)?;

        let mut h_streams_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut aux_b = std::mem::take(&mut self.verify_aux_b);
        let mut routes = [Qwen4RouteOut::default(); MAX_VERIFY_BATCH];

        Self::dbg_probe_ctrl(model, 1, 0, 0, true, 0, 0, None, None)?;
        let run_res = self.run_method16_chunk(
            model,
            tokens,
            pos0,
            true,
            true,
            &mut h_streams_b,
            &mut aux_b,
            &mut routes,
        );
        let batch_log = self.read_dbg_log(model);
        let _ = Self::dbg_probe_ctrl(model, 0, 0, 0, false, 0, 0, None, None);

        self.verify_h_streams_b = h_streams_b;
        self.verify_aux_b = aux_b;
        run_res?;
        let batch_log = batch_log?;

        self.compute_final_logits_batch(model, b)?;
        if logits_out.len() < b {
            logits_out.resize_with(b, || vec![0.0f32; vocab]);
        }
        let mut running_h = self.logits_hash;
        for t in 0..b {
            if logits_out[t].len() != vocab {
                logits_out[t].resize(vocab, 0.0f32);
            }
            logits_out[t].copy_from_slice(&self.verify_logits_batch[t * vocab..(t + 1) * vocab]);
            if self.logits_hash_enabled && t < 4 {
                running_h = logits_hash_fold(running_h, &logits_out[t]);
                self.verify_hashes_after[t] = running_h;
            }
        }
        if self.logits_hash_enabled {
            self.verify_hashes_len = b.min(4);
        }

        let n_layers = model.cfg.num_hidden_layers.min(Q4_DBG_MAX_LAYERS);
        let mut first_diff: Option<(usize, usize, usize, Qwen4DbgEntry, Qwen4DbgEntry)> = None;
        'outer: for l in 0..n_layers {
            for s in 0..Q4_DBG_STAGE_NAMES.len() {
                for t in 0..b.min(Q4_DBG_MAX_TOKS) {
                    let idx = (l * Q4_DBG_MAX_TOKS + t) * Q4_DBG_NUM_STAGES + s;
                    if single_log[idx] != batch_log[idx] {
                        first_diff = Some((l, t, s, single_log[idx], batch_log[idx]));
                        break 'outer;
                    }
                }
            }
        }
        let mut logit_diffs = 0usize;
        let mut first_logit_diff: Option<(usize, usize, f32, f32)> = None;
        for t in 0..b {
            for v in 0..vocab {
                if single_logits[t][v].to_bits() != logits_out[t][v].to_bits() {
                    logit_diffs += 1;
                    if first_logit_diff.is_none() {
                        first_logit_diff = Some((t, v, single_logits[t][v], logits_out[t][v]));
                    }
                }
            }
        }
        if let Some((l, t, s, se, be)) = first_diff {
            eprintln!(
                "[aegon-qwen4-verify-debug] pos={} B={} FIRST_MISMATCH layer={} tok={} stage={} single=(hash={:#018x},first={:#010x},n={}) batch=(hash={:#018x},first={:#010x},n={}) logit_diffs={}",
                pos0,
                b,
                l,
                t,
                Q4_DBG_STAGE_NAMES[s],
                se.hash,
                se.first_bits,
                se.count,
                be.hash,
                be.first_bits,
                be.count,
                logit_diffs
            );
        } else if let Some((t, v, sf, bf)) = first_logit_diff {
            eprintln!(
                "[aegon-qwen4-verify-debug] pos={} B={} ALL_40_LAYERS_EXACT but LM_HEAD_MISMATCH tok={} vocab={} single={} ({:#010x}) batch={} ({:#010x}) total_logit_diffs={}",
                pos0,
                b,
                t,
                v,
                sf,
                sf.to_bits(),
                bf,
                bf.to_bits(),
                logit_diffs
            );
        } else {
            eprintln!(
                "[aegon-qwen4-verify-debug] pos={} B={} EXACT (0 bit diffs across all {} layers x 7 stages + {}x{} logits)",
                pos0, b, n_layers, b, vocab
            );
        }

        self.pos = pos0 + b;
        self.last_verify_batch = b;
        if self.profile {
            self.prof_tokens += b as u64;
        }
        Ok(())
    }

    /// Batched speculative verification for Qwen4 MoE (`1..=4` tokens) on Hexagon v75 4-HVX!
    /// Reuses Method 16 expert-grouped Q2_G32 execution so draft tokens share one expert read,
    /// captures per-step DeltaNet (`conv_hist` + `s_state`) and PLE/Engram snapshots (`t = 0..B-2`),
    /// and computes all-token logits via batched Method 10 `lm_head`.
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        logits_out: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let b = tokens.len();
        if b < 1 || b > MAX_VERIFY_BATCH {
            return Err("Qwen4MoE forward_verify_batch expects 1..=4 tokens".into());
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let vocab = self.model.cfg.vocab_size;

        if b == 1 {
            self.forward_token(tokens[0], true)?;
            if logits_out.is_empty() {
                logits_out.push(vec![0.0f32; vocab]);
            }
            if logits_out[0].len() != vocab {
                logits_out[0].resize(vocab, 0.0f32);
            }
            logits_out[0].copy_from_slice(&self.logits);
            self.last_verify_batch = 1;
            return Ok(());
        }

        self.ensure_verify_bufs()?;
        if !self.can_speculative_verify(b) {
            return Err("Qwen4MoE speculative verify unsupported for current model/cache config".into());
        }

        let model = Arc::clone(&self.model);
        if verify_debug_enabled() {
            return self.forward_verify_batch_debug(&model, tokens, logits_out);
        }
        let stats_before = self.expert_cache.stats();
        let mut h_streams_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut aux_b = std::mem::take(&mut self.verify_aux_b);
        let mut routes = [Qwen4RouteOut::default(); MAX_VERIFY_BATCH];

        let run_res = self.run_method16_chunk(
            &model,
            tokens,
            pos0,
            true,
            true,
            &mut h_streams_b,
            &mut aux_b,
            &mut routes,
        );
        self.verify_h_streams_b = h_streams_b;
        self.verify_aux_b = aux_b;
        run_res?;

        self.compute_final_logits_batch(&model, b)?;

        if logits_out.len() < b {
            logits_out.resize_with(b, || vec![0.0f32; vocab]);
        }
        let mut running_h = self.logits_hash;
        for t in 0..b {
            if logits_out[t].len() != vocab {
                logits_out[t].resize(vocab, 0.0f32);
            }
            logits_out[t].copy_from_slice(&self.verify_logits_batch[t * vocab..(t + 1) * vocab]);
            if self.logits_hash_enabled && t < 4 {
                running_h = logits_hash_fold(running_h, &logits_out[t]);
                self.verify_hashes_after[t] = running_h;
            }
        }
        if self.logits_hash_enabled {
            self.verify_hashes_len = b.min(4);
        }

        self.pos += b;
        self.last_verify_batch = b;
        if self.profile {
            self.prof_tokens += b as u64;
        }

        if debug_moe_enabled() {
            let sa = self.expert_cache.stats();
            let dh = sa.hits - stats_before.hits;
            let dm = sa.misses - stats_before.misses;
            let tot = (dh + dm).max(1);
            eprintln!(
                "[aegon-qwen4-moe] verify B={} pos={} uniq_hits={} uniq_misses={} hit_rate={:.1}% pf_hit={} pf_waste={} slots={}",
                b,
                pos0,
                dh,
                dm,
                100.0 * (dh as f64) / (tot as f64),
                sa.prefetch_hits - stats_before.prefetch_hits,
                sa.prefetch_wasted - stats_before.prefetch_wasted,
                self.expert_cache.slot_count()
            );
        }
        Ok(())
    }

    /// Commit `keep_tokens` (`1..=batch_len`) from the just-completed `forward_verify_batch`.
    /// - Rolls back `self.pos` (which also rolls back Full-Attention KV cache).
    /// - Restores `self.h_streams` and `self.logits` to token `keep_tokens - 1`.
    /// - When `keep_tokens == batch_len`: 0 ms NO-OP for DeltaNet and PLE state!
    /// - When `keep_tokens < batch_len`: restores PLE/Engram state from `verify_ple_snaps[keep_tokens - 1]`
    ///   and restores all DeltaNet `conv_hist` + `s_state` buffers on 4 HVX threads via DSP Method 18!
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        if keep_tokens < 1 || keep_tokens > batch_len || self.pos < batch_len {
            return Err(format!(
                "invalid commit_verify(batch_len={batch_len}, keep_tokens={keep_tokens}, pos={})",
                self.pos
            ));
        }
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;

        let hc_hs = self.model.cfg.hc_hidden_size();
        let vocab = self.model.cfg.vocab_size;
        if self.last_verify_batch >= 2 && batch_len >= 2 {
            let k_idx = keep_tokens - 1;
            if self.verify_h_streams_b.len() >= (k_idx + 1) * hc_hs {
                self.h_streams
                    .copy_from_slice(&self.verify_h_streams_b[k_idx * hc_hs..(k_idx + 1) * hc_hs]);
            }
            if self.verify_logits_batch.len() >= (k_idx + 1) * vocab {
                self.logits
                    .copy_from_slice(&self.verify_logits_batch[k_idx * vocab..(k_idx + 1) * vocab]);
                self.logits_valid = true;
            }
        }
        if self.logits_hash_enabled && self.verify_hashes_len == batch_len && keep_tokens <= 4 {
            self.logits_hash = self.verify_hashes_after[keep_tokens - 1];
            self.logits_hash_steps += keep_tokens as u64;
            self.verify_hashes_len = 0;
        }
        self.last_verify_batch = 0;

        if keep_tokens == batch_len {
            return Ok(());
        }

        // 1. Roll back host-side PLE / Engram n-gram & dilated Conv1D ring state
        if let Some(ple) = &mut self.ple_state {
            self.verify_ple_snaps.restore_kept(keep_tokens, ple)?;
        }

        // 2. Roll back DSP-side DeltaNet conv_hist + s_state via Method 18 (chunked <= 64 entries)
        if !self.model.restore_entries.is_empty() {
            if self.state_dsp_va == 0 || self.snap_dsp_va == 0 {
                return Err("Qwen4MoE DeltaNet restore requires statically mapped DSP VA".into());
            }
            let slot_off = (keep_tokens - 1) * self.model.snap_step_stride;
            let snap_slot_va = (self.snap_dsp_va as u32) + slot_off as u32;
            let mut stats = [0u64; 2];
            for chunk in self.model.restore_entries.chunks(MAX_RESTORE_ENTRIES) {
                let mut desc = Qwen4RestoreDesc {
                    state_dsp_va: self.state_dsp_va as u32,
                    snap_slot_dsp_va: snap_slot_va,
                    num_entries: chunk.len() as u32,
                    _pad: 0,
                    entries: [Qwen4RestoreEntry::default(); MAX_RESTORE_ENTRIES],
                };
                for (i, &e) in chunk.iter().enumerate() {
                    desc.entries[i] = e;
                }
                let mut args = [
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&desc as *const Qwen4RestoreDesc as *mut Qwen4RestoreDesc).cast(),
                            n_len: std::mem::size_of::<Qwen4RestoreDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&stats),
                        },
                    },
                ];
                self.model
                    .rpc
                    .invoke(self.model.dsp_handle, 18, 1, 1, &mut args)?;
            }
        }
        Ok(())
    }

    /// Total statically-mapped `rpcmem` bytes currently held by this session + its model.
    #[inline]
    pub fn pinned_bytes(&self) -> u64 {
        let step_link_bytes = if self.step_link_mem.is_some() {
            size_of::<StepLinkMem>() as u64
        } else {
            0
        };
        self.model
            .pinned_trunk_bytes()
            .saturating_add(self.state_size as u64)
            .saturating_add(self.snap_size as u64)
            .saturating_add(self.expert_cache.total_bytes() as u64)
            .saturating_add(step_link_bytes)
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
                "[aegon:hvx-moe] WARNING: low between-turn memory headroom (MemAvailable={:.2} GiB < {:.2} GiB margin, pinned={:.2} GiB, deficit={:.2} GiB)",
                mem_available as f64 / GIB_F,
                margin_bytes as f64 / GIB_F,
                pinned_bytes as f64 / GIB_F,
                deficit_bytes as f64 / GIB_F,
            );
        }
    }

    /// High-throughput batched expert-grouped MoE prefill (Method 16, up to B=32 tokens/pass;
    /// configurable via `AEGON_HEXAGON_PREFILL_B`, automatically clamped to L2 & cache headroom)
    /// for `.aegon` Q2_G32 models with double-buffered DSP + UFS miss pipelining!
    /// Falls back cleanly to `forward_token` (which still uses Method 14+15 async overlap)
    /// for GGUF models, short prompts (< 4 tokens), or unsupported configs.
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        if tokens.is_empty() {
            return Ok(());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.recheck_turn_headroom();

        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hc_hs = cfg.hc_hidden_size();

        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        let requested_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Q4_PREFILL_MAX_B)
            .clamp(1, Q4_PREFILL_MAX_B);
        let prefill_b = if let Some((_, caps, _, max_layer)) = self.expert_cache.two_pool_info() {
            compute_max_prefill_batch_two_pool(cfg, caps, max_layer, requested_b)
        } else {
            compute_max_prefill_batch(cfg, self.expert_cache.slot_count(), requested_b)
        };
        let can_batch = model.can_batch_method16 && tokens.len() >= 4 && prefill_b >= 4;

        if !can_batch {
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = i + 1 == tokens.len();
                self.recording_prefill_preds = is_last;
                let r = self.forward_token(tok, is_last);
                self.recording_prefill_preds = false;
                r?;
            }
            if self.lookahead_enabled {
                let _ = self.expert_cache.submit_warmup_prefetches(
                    &model.weights,
                    &model.expert_names,
                    &self.prefill_last_preds,
                );
            }
            return Ok(());
        }

        let stats_before = self.expert_cache.stats();
        let mut h_streams_b = vec![0.0f32; prefill_b * hc_hs];
        let mut aux_batch = vec![0.0f32; prefill_b * 128];
        let mut routes = vec![Qwen4RouteOut::default(); prefill_b];

        let mut offset = 0usize;
        while offset < tokens.len() {
            let rem = tokens.len() - offset;
            if rem < 4 {
                for i in offset..tokens.len() {
                    let is_last = i + 1 == tokens.len();
                    self.recording_prefill_preds = is_last;
                    let r = self.forward_token(tokens[i], is_last);
                    self.recording_prefill_preds = false;
                    r?;
                }
                break;
            }

            let batch = rem.min(prefill_b);
            let chunk_toks = &tokens[offset..offset + batch];
            let is_last_chunk = offset + batch == tokens.len();
            let pos0 = self.pos;

            self.run_method16_chunk(
                &model,
                chunk_toks,
                pos0,
                false,
                is_last_chunk,
                &mut h_streams_b,
                &mut aux_batch,
                &mut routes,
            )?;

            self.pos += batch;
            offset += batch;
            if self.profile {
                self.prof_tokens += batch as u64;
            }

            if is_last_chunk {
                let last_base = (batch - 1) * hc_hs;
                self.h_streams
                    .copy_from_slice(&h_streams_b[last_base..last_base + hc_hs]);
                self.compute_final_logits(&model)?;
                if self.logits_hash_enabled {
                    self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
                    self.logits_hash_steps += 1;
                }
            }
        }

        if debug_moe_enabled() {
            let sa = self.expert_cache.stats();
            let dh = sa.hits - stats_before.hits;
            let dm = sa.misses - stats_before.misses;
            let tot = (dh + dm).max(1);
            eprintln!(
                "[aegon-qwen4-moe] prefill tokens={} B={} batched=true uniq_hits={} uniq_misses={} hit_rate={:.1}% pf_hit={} pf_waste={} slots={}",
                tokens.len(),
                prefill_b,
                dh,
                dm,
                100.0 * (dh as f64) / (tot as f64),
                sa.prefetch_hits - stats_before.prefetch_hits,
                sa.prefetch_wasted - stats_before.prefetch_wasted,
                self.expert_cache.slot_count()
            );
        }
        moe_prof::report("prefill"); // Start decode with clean counters.
        if self.profile {
            self.report_trunk_steps("prefill");
        }
        // Prediction-guided warm-up for decode token 1 (lossless: only affects what is cached).
        if self.lookahead_enabled {
            let _ = self.expert_cache.submit_warmup_prefetches(
                &model.weights,
                &model.expert_names,
                &self.prefill_last_preds,
            );
        }
        Ok(())
    }
}

impl KvStateHandoff for Qwen4MoeHexagonSession {
    fn handoff_arch(&self) -> &'static str {
        QWEN4_MOE_HANDOFF_ARCH
    }

    fn accepts_q8_state(&self) -> bool {
        self.model.kv_format == KvFormat::Q8G32
    }

    fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
        if self.model.kv_format != KvFormat::Q8G32 {
            return Ok(false);
        }
        self.pause_step_link()?;
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: self.state_ptr.cast(),
                n_len: self.state_size,
            },
        }];
        self.model
            .rpc
            .invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        let state_slice = unsafe { std::slice::from_raw_parts(self.state_ptr, self.state_size) };
        let logits = if self.logits_valid {
            &self.logits[..]
        } else {
            &[]
        };
        export_qwen4_moe_state_q8_from_bytes(
            &self.model.state_layout,
            state_slice,
            self.ple_state.as_ref(),
            self.pos,
            logits,
            out,
        )?;
        Ok(true)
    }

    /// Export Hexagon `state_ptr` + host-side PLE state into canonical [`HandoffState`]:
    /// - Invokes FastRPC Method 6 `(n_in = 0, n_out = 1)` to flush DSP caches and invalidate CPU D-cache.
    /// - Converts FP32 slot-major KV (`kv_is_fp16 == 0u`) -> canonical FP16 head-major and copies
    ///   DeltaNet `conv`/`s` f32 + linearized PLE state + logits.
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        self.pause_step_link()?;
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: self.state_ptr.cast(),
                n_len: self.state_size,
            },
        }];
        self.model
            .rpc
            .invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        let state_slice = unsafe { std::slice::from_raw_parts(self.state_ptr, self.state_size) };
        let logits = if self.logits_valid {
            &self.logits[..]
        } else {
            &[]
        };
        export_qwen4_moe_state_from_bytes(
            &self.model.state_layout,
            state_slice,
            self.ple_state.as_ref(),
            self.pos,
            logits,
            out,
        )
    }

    /// Import canonical [`HandoffState`] into Hexagon `state_ptr` + host-side PLE state:
    /// - Converts canonical FP16 head-major KV -> Hexagon FP32 slot-major (`kv_is_fp16 == 0u`),
    ///   copies DeltaNet `conv`/`s` f32, restores linearized PLE state (`ring_pos = 0`).
    /// - Flushes CPU->DSP cache via Method 6 `(n_in = 1, n_out = 0)` (same path as `reset()`).
    /// - Invalidates any pending speculative verify state (`last_verify_batch = 0`).
    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        self.pause_step_link()?;
        if self.pos > 0 {
            self.drain_dsp_state();
        }
        let state_slice =
            unsafe { std::slice::from_raw_parts_mut(self.state_ptr, self.state_size) };
        import_qwen4_moe_state_into_bytes(
            &self.model.state_layout,
            state_slice,
            &mut self.ple_state,
            self.max_ctx,
            st,
        )?;

        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: self.state_ptr.cast(),
                n_len: self.state_size,
            },
        }];
        if let Err(e) = self
            .model
            .rpc
            .invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args)
        {
            self.reset();
            return Err(format!(
                "Hexagon Qwen4 MoE state cache sync failed during import_state: {e}"
            ));
        }

        self.pos = st.pos;
        self.last_verify_batch = 0;
        self.verify_hashes_len = 0;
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

impl Drop for Qwen4MoeHexagonSession {
    fn drop(&mut self) {
        // The DSP must leave the mailbox before any memory it uses goes away.
        self.step_link = None;
        if let Some((ptr, dsp_va)) = self.step_link_mem.take() {
            self.model.rpc.unmap_static(dsp_va, size_of::<StepLinkMem>());
            self.model.rpc.free_rpcmem(ptr);
        }
        // Snapshot live stats before teardown drain so Drop doesn't distort counters.
        let st = self.expert_cache.stats();
        let tp_stats = self.expert_cache.two_pool_stats();
        let (les, t1_prot, t2_prot, gate_cfg) = self.expert_cache.les_stats();
        self.expert_cache.drain_prefetches();
        if self.profile && self.prof_tokens > 0 {
            moe_prof::report("decode");
            self.report_trunk_steps("decode");
            eprintln!("[moe-prof] logits hash {:016x}", self.logits_hash);
            let tot = st.hits + st.misses;
            let cache_mib = self.expert_cache.total_bytes() / (1024 * 1024);
            eprintln!(
                "[Qwen4-HVX Profile] tokens={} slots={} ({} MiB) lookahead={} | cache hit={:.1}% ({}/{}) evict={} promo={} | prefetch issued={} hit={} ({:.1}%) waste={}",
                self.prof_tokens,
                self.expert_cache.slot_count(),
                cache_mib,
                self.lookahead_enabled as u8,
                st.hit_rate() * 100.0,
                st.hits,
                tot,
                st.evictions,
                st.promotions,
                st.prefetch_issued,
                st.prefetch_hits,
                st.prefetch_hit_rate() * 100.0,
                st.prefetch_wasted,
            );
            if let Some((dts, caps, pbytes, cs)) = tp_stats {
                eprintln!(
                    "[Qwen4-HVX Profile] two-pool: {}={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={}) | {}={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={})",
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
            if let Some((path_label, dio)) = self.expert_cache.direct_io_stats() {
                eprintln!(
                    "[aegon-dio dsp] path={} direct_reads={} bounce_reads={} buffered_reads={} bytes={} ({:.1} MiB)",
                    path_label,
                    dio.direct_reads,
                    dio.bounce_reads,
                    dio.buffered_reads,
                    dio.bytes_read,
                    dio.bytes_read as f64 / (1024.0 * 1024.0),
                );
            } else {
                eprintln!(
                    "[aegon-dio dsp] path=legacy_mmap direct_reads=0 bounce_reads=0 buffered_reads=0 bytes=0"
                );
            }
            if let Some(t2) = self.expert_cache.ram_tier_stats() {
                eprintln!(
                    "[aegon-t2 dsp] hits={} misses={} ({:.1}%) demotions={} evictions={} resident={:.1} MiB (peak={:.1} MiB) chunks={} freed_pressure={} freed_trim={}",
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
                eprintln!("[aegon-t2 dsp] disabled");
            }
            let n = self.prof_tokens as f64;
            eprintln!(
                "[aegon-les dsp] gate={} min_p={:.3} max={} | pf/tok: sub={:.2} used={:.2} waste={:.2} cancel={:.2} gated={:.2} res_prot={:.2} (tot sub={} used={} waste={} cancel={} [stale={} dem={}]) | prot_slots: t1={}(peak={}) t2={}(peak={}) | pf_wait={:.3}ms/tok ({}x) | demand_reads={:.2}/tok (tot={}) | warmup_sub={}",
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
        if !self.snap_ptr.is_null() {
            if self.snap_dsp_va != 0 {
                self.model.rpc.unmap_static(self.snap_dsp_va, self.snap_size);
            }
            self.model.rpc.free_rpcmem(self.snap_ptr);
        }
        if !self.state_ptr.is_null() {
            if self.state_dsp_va != 0 {
                self.model.rpc.unmap_static(self.state_dsp_va, self.state_size);
            }
            self.model.rpc.free_rpcmem(self.state_ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_qwen4_35b_cfg() -> Qwen4MoeConfig {
        let num_hidden_layers = 40;
        let recurrent_layers = (0..num_hidden_layers).map(|i| (i + 1) % 4 != 0).collect();
        Qwen4MoeConfig {
            vocab_size: 248_320,
            hidden_size: 2048,
            num_hidden_layers,
            hc_count: 4,
            hc_lowrank: 256,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers,
            indexer_n_heads: 4,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_num_k_heads: 16,
            ssm_num_v_heads: 32,
            ssm_inner_size: 4096,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_head_dim: 128,
            ple_conv_kernel: 4,
            ple_eos_token_id: 248_044,
            ple_layer_multipliers: vec![1, 2, 3],
            ple_head_offsets: vec![0; 16],
            ple_head_vocab_sizes: vec![1024; 16],
            tie_word_embeddings: false,
            eos_token_ids: vec![248_046],
        }
    }

    #[test]
    fn state_and_snap_layout_is_aligned_and_disjoint() {
        let cfg = sample_qwen4_35b_cfg();
        let layout = build_state_and_snap_layout(&cfg, 2048, KvFormat::F16);

        // 30 recurrent layers -> 60 restore entries (fits in 1 Method 18 RPC <= 64)
        assert_eq!(layout.restore_entries.len(), 60);
        assert!(layout.restore_entries.len() <= MAX_RESTORE_ENTRIES);
        assert_eq!(layout.state_total_bytes % 4096, 0);
        assert_eq!(layout.snap_step_stride % (DATA_ALIGN as usize), 0);

        let mut dst_ranges: Vec<(u64, u64)> = Vec::new();
        let mut src_ranges: Vec<(u64, u64)> = Vec::new();
        for e in &layout.restore_entries {
            assert_eq!(e.dst_off as u64 % DATA_ALIGN, 0);
            assert_eq!(e.src_off as u64 % DATA_ALIGN, 0);
            assert!(e.n_bytes > 0);
            let d0 = e.dst_off as u64;
            let d1 = d0 + e.n_bytes as u64;
            let s0 = e.src_off as u64;
            let s1 = s0 + e.n_bytes as u64;
            assert!(d1 <= layout.state_total_bytes as u64);
            assert!(s1 <= layout.snap_step_stride as u64);
            dst_ranges.push((d0, d1));
            src_ranges.push((s0, s1));
        }
        dst_ranges.sort_unstable();
        src_ranges.sort_unstable();
        for w in dst_ranges.windows(2) {
            assert!(w[0].1 <= w[1].0, "overlapping dst ranges: {:?} vs {:?}", w[0], w[1]);
        }
        for w in src_ranges.windows(2) {
            assert!(w[0].1 <= w[1].0, "overlapping src ranges: {:?} vs {:?}", w[0], w[1]);
        }

        // Full attention layers have (0, 0) snap offsets
        for l in 0..cfg.num_hidden_layers {
            if !cfg.is_recurrent(l) {
                assert_eq!(layout.layer_snap_offs[l], (0, 0));
            }
        }
    }

    #[test]
    fn method16_l2_and_cache_batch_sizing_supports_b32() {
        let cfg = sample_qwen4_35b_cfg();
        assert!(supports_method16_batch(&cfg, true));
        assert!(!supports_method16_batch(&cfg, false));

        // B=32 fits inside 4096 KB g_prefill_l2 with phase overlay
        assert!(q4p_batch_fits_l2(&cfg, 32));
        assert!(!q4p_batch_fits_l2(&cfg, 33));
        assert!(!q4p_batch_fits_l2(&cfg, 0));

        // 2 GB cache (~2168 slots) allows full B=32; user override to 16 is respected
        assert_eq!(compute_max_prefill_batch(&cfg, 2168, 32), 32);
        assert_eq!(compute_max_prefill_batch(&cfg, 2168, 16), 16);

        // Tight cache slots clamp B so unique experts + 16 never exceed cache capacity
        assert_eq!(compute_max_prefill_batch(&cfg, 200, 32), 23);
        assert_eq!(compute_max_prefill_batch(&cfg, 64, 32), 6);
        assert_eq!(compute_max_prefill_batch(&cfg, 16, 32), 0);

        // Oversized attention dimension cleanly clamps below B=32 (18 * 132 KB = 2376 KB <= 2396 KB, 19 exceeds)
        let mut big = cfg.clone();
        big.num_attention_heads = 32; // q_dim = 8192 -> full-attn scratch exceeds 2396 KB at B=32
        assert!(!q4p_batch_fits_l2(&big, 32));
        assert!(!q4p_batch_fits_l2(&big, 19));
        assert!(q4p_batch_fits_l2(&big, 18));
        assert_eq!(compute_max_prefill_batch(&big, 2168, 32), 18);
    }

    #[test]
    fn ple_verify_snapshots_restore_exact_step_state() {
        let eos = 248_044u32;
        let hc_hs = 16usize;
        let state_len = 9usize; // (4 - 1) * 3
        let dilation = 3usize;
        let mut live = PleState::new(eos, state_len, dilation, hc_hs);
        let mut snaps = PleVerifySnapshots::new();

        // Simulate 4 speculative verify tokens including an EOS token in the middle
        let tokens = [101u32, 202u32, eos, 404u32];
        let mut expected_after: Vec<PleState> = Vec::new();
        for (t, &tok) in tokens.iter().enumerate() {
            if tok == eos {
                live.prev_tokens = [eos; 2];
            } else {
                live.prev_tokens[0] = live.prev_tokens[1];
                live.prev_tokens[1] = tok;
            }
            let r0 = live.ring_pos;
            for c in 0..hc_hs {
                live.conv_hist[r0 * hc_hs + c] = (t as f32 + 1.0) * 10.0 + c as f32;
            }
            live.ring_pos = (r0 + 1) % live.state_len;
            expected_after.push(live.clone());
            if t + 1 < tokens.len() {
                snaps.capture_step(t, &live);
            }
        }

        // keep_tokens == 4 -> live already equals expected_after[3]
        assert_eq!(live, expected_after[3]);

        // Test restoring to keep_tokens = 3, 2, 1
        for keep in [3usize, 2, 1] {
            let mut restored = live.clone();
            snaps.restore_kept(keep, &mut restored).unwrap();
            assert_eq!(restored, expected_after[keep - 1]);
        }

        // Invalid keep_tokens = 0 or out-of-range returns Err
        let mut tmp = live.clone();
        assert!(snaps.restore_kept(0, &mut tmp).is_err());
        assert!(snaps.restore_kept(4, &mut tmp).is_err());
    }

    #[test]
    fn group_routed_experts_merges_shared_experts_across_batch() {
        // B=4 draft verify batch with top_k=2 sharing experts 7 and 42
        let mut routes = [Qwen4RouteOut::default(); 4];
        routes[0].top_idx[0] = 7;  routes[0].top_w[0] = 0.6;
        routes[0].top_idx[1] = 42; routes[0].top_w[1] = 0.4;
        routes[1].top_idx[0] = 7;  routes[1].top_w[0] = 0.7;
        routes[1].top_idx[1] = 99; routes[1].top_w[1] = 0.3;
        routes[2].top_idx[0] = 42; routes[2].top_w[0] = 0.8;
        routes[2].top_idx[1] = 7;  routes[2].top_w[1] = 0.2;
        routes[3].top_idx[0] = 99; routes[3].top_w[0] = 0.5;
        routes[3].top_idx[1] = 12; routes[3].top_w[1] = 0.5;

        let (eids, groups) = group_routed_experts(&routes, 2, 256);
        assert_eq!(eids, vec![7, 42, 99, 12]);
        assert_eq!(groups.len(), 4);

        // Expert 7 shared by tokens 0, 1, 2 (at canonical ranks 0, 0, 1!)
        assert_eq!(groups[0].n_toks, 3);
        assert_eq!(&groups[0].tok_idx[..3], &[0, 1, 2]);
        assert_eq!(&groups[0].tok_k[..3], &[0, 0, 1]);
        assert_eq!(&groups[0].tok_w[..3], &[0.6, 0.7, 0.2]);

        // Expert 42 shared by tokens 0, 2 (at canonical ranks 1, 0!)
        assert_eq!(groups[1].n_toks, 2);
        assert_eq!(&groups[1].tok_idx[..2], &[0, 2]);
        assert_eq!(&groups[1].tok_k[..2], &[1, 0]);

        // Full B=32 batch all routing to expert 5 fits all 32 tokens
        let mut routes32 = vec![Qwen4RouteOut::default(); 32];
        for (t, r) in routes32.iter_mut().enumerate() {
            r.top_idx[0] = 5;
            r.top_w[0] = (t as f32 + 1.0) * 0.01;
        }
        let (eids32, groups32) = group_routed_experts(&routes32, 1, 256);
        assert_eq!(eids32, vec![5]);
        assert_eq!(groups32[0].n_toks, 32);
        assert_eq!(groups32[0].tok_idx[31], 31);
    }

    #[test]
    fn hexagon_cache_engine_prefetch_handoff_and_dsp_sync() {
        let slot_stride = 4096usize;
        let payload_bytes = 512usize;
        let n_slots = 6usize;

        // Allocate fake slab memory and map slots -> (slab_idx, offset, ptr, dsp_va)
        let mut slab0 = vec![0xAAu8; 3 * slot_stride];
        let mut slab1 = vec![0xAAu8; 3 * slot_stride];
        let mut storage = Vec::with_capacity(n_slots);
        for i in 0..3 {
            let off = i * slot_stride;
            storage.push(ExpertSlotStorage {
                slab_idx: 0,
                offset: off,
                stride: slot_stride,
                ptr: unsafe { slab0.as_mut_ptr().add(off) },
                dsp_va: 0x1000_0000 + off as u32,
            });
        }
        for i in 0..3 {
            let off = i * slot_stride;
            storage.push(ExpertSlotStorage {
                slab_idx: 1,
                offset: off,
                stride: slot_stride,
                ptr: unsafe { slab1.as_mut_ptr().add(off) },
                dsp_va: 0x2000_0000 + off as u32,
            });
        }
        assert_eq!(storage[0].slab_idx, 0);
        assert_eq!(storage[3].slab_idx, 1);
        assert_eq!(storage[4].offset, slot_stride);

        // Source expert weight blobs (distinct byte patterns per expert)
        let src_blobs: Vec<Vec<u8>> = (0..16u8)
            .map(|e| vec![e.wrapping_mul(17).wrapping_add(3); payload_bytes])
            .collect();

        let mut engine = HexagonCacheEngine::new(4, 16, 2, n_slots, slot_stride, 2);

        // 1. Submit L+1 lookahead prefetches for layer 1 experts [3, 7, 11]
        let issued = engine.submit_prefetches(&storage, 1, &[3, 7, 11], payload_bytes, |eid| {
            let b = &src_blobs[eid as usize];
            Some(PrefetchSrc::Mmap {
                ptr: b.as_ptr() as usize,
                len: b.len(),
            })
        });
        assert_eq!(issued, 3);
        assert_eq!(engine.stats().prefetch_issued, 3);
        // Simulate layer L compute overlapping with the background prefetch worker so the
        // submitted prefetches actually land before layer L+1 plans (otherwise LES Rule 1
        // intentionally cancels still-queued prefetches to serve them as demand reads).
        let pf_slots: Vec<usize> = engine.inflight_slots.iter().map(|&(s, _, _, _, _)| s).collect();
        for s in pf_slots {
            assert_eq!(engine.prefetch_pool.wait_slot(s), PrefetchOutcome::Ready);
        }

        // 2. Plan layer 1 demanding [3, 7]: both must either be Hit (with needs_dsp_sync) or PrefetchPending
        let mut decisions = [SlotDecision::Hit(0); 2];
        engine
            .plan_single_with_retry(&storage, 1, &[3, 7], &mut decisions)
            .unwrap();
        let mut slots_used = Vec::new();
        for (i, &dec) in decisions.iter().enumerate() {
            let eid = [3u32, 7u32][i];
            match dec {
                SlotDecision::Hit(slot) => {
                    assert!(
                        engine.needs_dsp_sync[slot],
                        "reaped prefetched slot {slot} MUST require FastRPC DSP sync on first use"
                    );
                    engine.needs_dsp_sync[slot] = false;
                    slots_used.push((slot, eid));
                }
                SlotDecision::PrefetchPending(slot) => {
                    assert!(engine.await_pending_slot(&storage, slot, payload_bytes));
                    assert!(engine.needs_dsp_sync[slot]);
                    engine.needs_dsp_sync[slot] = false;
                    slots_used.push((slot, eid));
                }
                other => panic!("expected Hit or PrefetchPending for prefetched eid={eid}, got {other:?}"),
            }
        }
        // Verify exact payload bytes AND zeroed 128-byte HVX tail in destination slots!
        for &(slot, eid) in &slots_used {
            let dst = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
            assert_eq!(&dst[..payload_bytes], src_blobs[eid as usize].as_slice());
            assert!(
                dst[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0),
                "128-byte HVX tail must be zeroed after prefetch"
            );
        }
        assert_eq!(engine.stats().prefetch_hits, 2);

        // 3. Second use of [3, 7]: MUST be coherent Hits with needs_dsp_sync == false!
        engine
            .plan_single_with_retry(&storage, 1, &[3, 7], &mut decisions)
            .unwrap();
        for &dec in &decisions {
            match dec {
                SlotDecision::Hit(slot) => assert!(!engine.needs_dsp_sync[slot]),
                other => panic!("expected coherent Hit on second access, got {other:?}"),
            }
        }

        // 4. Plan grouped batch over layer 1 including unused prefetched expert 11 + demand miss 12
        engine.assignments_buf.clear();
        engine.assignments_buf.push(ExpertAssignment { token: 0, expert: 11, weight: 0.6 });
        engine.assignments_buf.push(ExpertAssignment { token: 1, expert: 11, weight: 0.4 });
        engine.assignments_buf.push(ExpertAssignment { token: 0, expert: 12, weight: 0.5 });
        engine.plan_grouped_with_retry(&storage, 1).unwrap();
        assert_eq!(engine.grouped_plan.groups.len(), 2);
        let g11 = engine
            .grouped_plan
            .groups
            .iter()
            .find(|g| g.expert == 11)
            .copied()
            .unwrap();
        assert_eq!(engine.grouped_plan.group_tokens(&g11), &[0, 1]);
        match g11.status {
            GroupStatus::Hit => assert!(engine.needs_dsp_sync[g11.slot]),
            GroupStatus::PrefetchPending => {
                assert!(engine.await_pending_slot(&storage, g11.slot, payload_bytes));
            }
            GroupStatus::Miss => panic!("expert 11 was prefetched and should not miss"),
        }
        assert_eq!(engine.stats().prefetch_hits, 3);

        engine.drain_prefetches();
    }

    #[test]
    fn hexagon_cache_engine_cancels_inflight_on_tight_capacity() {
        let slot_stride = 4096usize;
        let payload_bytes = 256usize;
        let n_slots = 4usize;
        let mut slab = vec![0u8; n_slots * slot_stride];
        let storage: Vec<ExpertSlotStorage> = (0..n_slots)
            .map(|i| ExpertSlotStorage {
                slab_idx: 0,
                offset: i * slot_stride,
                stride: slot_stride,
                ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
                dsp_va: 0x3000_0000 + (i * slot_stride) as u32,
            })
            .collect();
        let src = vec![0x55u8; payload_bytes];
        let mut engine = HexagonCacheEngine::new(4, 16, 4, n_slots, slot_stride, 1);

        // Prefetch 2 experts for layer 1
        let _ = engine.submit_prefetches(&storage, 1, &[10, 11], payload_bytes, |_| {
            Some(PrefetchSrc::Mmap {
                ptr: src.as_ptr() as usize,
                len: src.len(),
            })
        });

        // Now demand 4 completely different experts for layer 0 (needs all 4 slots!)
        // Must cancel any still-inflight prefetches cleanly and succeed!
        let mut decisions = [SlotDecision::Hit(0); 4];
        engine
            .plan_single_with_retry(&storage, 0, &[0, 1, 2, 3], &mut decisions)
            .unwrap();
        for &d in &decisions {
            assert!(matches!(d, SlotDecision::Miss(_)));
        }
        engine.drain_prefetches();
    }

    #[test]
    fn predict_batch_lookahead_prioritizes_shared_experts() {
        // 8 experts, hidden_size = 4; router is orthogonal basis + scaled variants
        let hs = 4usize;
        let num_experts = 8usize;
        let mut router = vec![0.0f32; num_experts * hs];
        // Expert 0 aligns with dim 0, Expert 1 with dim 1, Expert 2 with dim 2, Expert 3 with dim 3
        router[0 * hs + 0] = 2.0;
        router[1 * hs + 1] = 2.0;
        router[2 * hs + 2] = 2.0;
        router[3 * hs + 3] = 2.0;
        // Expert 4 aligns weakly with dim 0+1
        router[4 * hs + 0] = 0.2;
        router[4 * hs + 1] = 0.2;

        // Single token (B=1) favoring dim 2 then dim 0
        let h1 = [0.5f32, 0.0, 1.0, 0.0];
        let mut out = Vec::new();
        let mut scratch = Vec::new();
        predict_batch_lookahead_experts(&h1, 1, hs, &RouterI8::new(&router, num_experts), num_experts, 2, 2, &mut out, &mut scratch);
        assert_eq!(out, vec![2, 0]);

        // Batch B=3: all 3 tokens pick expert 1; 2 tokens pick expert 0; 1 token picks expert 3
        let h3 = [
            0.8f32, 1.0, 0.0, 0.0, // top-2: 1, 0
            0.7f32, 1.0, 0.0, 0.0, // top-2: 1, 0
            0.0f32, 1.0, 0.0, 0.9, // top-2: 1, 3
        ];
        predict_batch_lookahead_experts(&h3, 3, hs, &RouterI8::new(&router, num_experts), num_experts, 2, 3, &mut out, &mut scratch);
        assert_eq!(out, vec![1, 0, 3]);
    }

    #[test]
    fn resolve_tok_rank_k_handles_ties_and_duplicate_experts_under_any_group_order() {
        let mut routes = [Qwen4RouteOut::default(); 4];
        routes[0].top_idx[..4].copy_from_slice(&[5, 2, 9, 5]);
        routes[0].top_w[..4].copy_from_slice(&[0.4, 0.3, 0.2, 0.1]);
        routes[1].top_idx[..4].copy_from_slice(&[2, 5, 11, 9]);
        routes[1].top_w[..4].copy_from_slice(&[0.35, 0.25, 0.25, 0.15]);

        let mut used = [0u16; Q4_PREFILL_MAX_B];
        assert_eq!(resolve_tok_rank_k(&routes, 0, 9, 4, &mut used), 2);
        assert_eq!(resolve_tok_rank_k(&routes, 1, 9, 4, &mut used), 3);
        assert_eq!(resolve_tok_rank_k(&routes, 0, 5, 4, &mut used), 0);
        assert_eq!(resolve_tok_rank_k(&routes, 0, 5, 4, &mut used), 3);
        assert_eq!(resolve_tok_rank_k(&routes, 1, 5, 4, &mut used), 1);
        assert_eq!(resolve_tok_rank_k(&routes, 1, 11, 4, &mut used), 2);
        assert_eq!(resolve_tok_rank_k(&routes, 0, 2, 4, &mut used), 1);
        assert_eq!(resolve_tok_rank_k(&routes, 1, 2, 4, &mut used), 0);
        assert_eq!(used[0], 0b1111);
        assert_eq!(used[1], 0b1111);
    }

    #[test]
    fn hvx_host_qwen4_moe_batch_exact_and_scalar_ref() {
        let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest.join("../../dsp/aegon_dsp");
        let src = dsp_dir.join("hvx_host_verify.c");
        let bin = std::env::temp_dir().join(format!(
            "aegon_hvx_host_verify_moe_{}",
            std::process::id()
        ));
        let st = std::process::Command::new("cc")
            .args(["-O0", "-Wall", "-Wextra", "-Wno-psabi", "-Werror", "-I"])
            .arg(&dsp_dir)
            .arg(&src)
            .args(["-lm", "-o"])
            .arg(&bin)
            .status()
            .expect("compile hvx_host_verify.c");
        assert!(st.success(), "cc hvx_host_verify.c failed");

        let out = std::process::Command::new(&bin)
            .arg("--self-test-moe")
            .output()
            .expect("run hvx_host_verify --self-test-moe");
        let _ = std::fs::remove_file(&bin);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "MOE self-test failed:\nstdout: {stdout}\nstderr: {stderr}"
        );
        assert!(
            stdout.contains("MOE_SELF_TEST PASS"),
            "missing MOE_SELF_TEST PASS in stdout: {stdout}"
        );
    }

    // Exact mirrors of the C DSP helpers in `dsp/aegon_dsp/q3_experts_hvx.inc` so host tests
    // verify every byte size, offset, and bit field against the committed DSP math.
    fn dsp_aegon_q2g64_mat_layout(rows: u32, cols: u32) -> (u32, u32) {
        let sc_off = ((rows * (cols >> 2)) + 127) & !127;
        let total = ((sc_off + rows * ((cols >> 6) << 1)) + 127) & !127;
        (sc_off, total)
    }

    fn dsp_aegon_q2g32_mat_layout(rows: u32, cols: u32) -> (u32, u32) {
        let sc_off = ((rows * (cols >> 2)) + 127) & !127;
        let total = ((sc_off + rows * ((cols >> 5) << 1)) + 127) & !127;
        (sc_off, total)
    }

    fn dsp_aegon_q3g32_mat_layout(rows: u32, cols: u32) -> (u32, u32, u32) {
        let hi1_off = ((rows * (cols >> 2)) + 127) & !127;
        let sc_off = ((hi1_off + rows * (cols >> 3)) + 127) & !127;
        let total = ((sc_off + rows * ((cols >> 5) << 1)) + 127) & !127;
        (hi1_off, sc_off, total)
    }

    fn dsp_aegon_exp_dtype_at(packed: u32, k: u32) -> u32 {
        (packed >> (k << 1)) & 3
    }

    fn dsp_aegon_grp_ntoks(raw: u32) -> u32 {
        raw & 0x3FFF_FFFF
    }

    fn dsp_aegon_grp_dtype(raw: u32) -> u32 {
        (raw >> 30) & 3
    }

    fn dsp_layer_desc_ok(l: &Qwen4LayerDesc) -> bool {
        let hs = l.hidden_size;
        let hc = l.hc_count;
        let lr = l.hc_lowrank;
        let std_res = (l.layer_flags & Q4_LAYER_FLAG_STD_RESIDUAL) != 0;
        let is_shortconv = (l.layer_flags & Q4_LAYER_FLAG_SHORTCONV) != 0;
        if hs == 0 || hs > 2048 || (hs & 255) != 0 {
            return false;
        }
        if hc == 0 || hc > 4 || (hc as u64) * (hs as u64) > 8192 {
            return false;
        }
        if !std_res && (lr == 0 || lr.saturating_add(hc) > 1024 || (lr & 255) != 0) {
            return false;
        }
        if l.num_experts == 0 || l.num_experts > 1024 {
            return false;
        }
        if l.top_k == 0 || l.top_k > 16 || l.top_k > l.num_experts {
            return false;
        }
        if l.shexp_inter > 2048 || (l.shexp_inter & 255) != 0 {
            return false;
        }
        if is_shortconv {
            if l.ssm_state_size < 2 || l.ssm_state_size > 8 {
                return false;
            }
        } else if l.is_full_attn == 0 {
            let n_kh = l.ssm_num_k_heads;
            let n_vh = l.ssm_num_v_heads;
            let d_k = l.ssm_state_size;
            let inner = l.ssm_inner_size;
            if n_kh == 0 || n_vh == 0 || n_vh > 32 || d_k == 0 {
                return false;
            }
            if inner == 0 || inner > 4096 || (inner & 255) != 0 || (inner % n_vh) != 0 {
                return false;
            }
            let qk_dim = (n_kh as u64) * (d_k as u64);
            let qkv_dim = 2 * qk_dim + (inner as u64);
            if qkv_dim > 8192 || qkv_dim + (inner as u64) > 12288 {
                return false;
            }
        } else {
            let n_heads = l.num_heads;
            let n_kv = l.num_kv_heads;
            let hd = l.head_dim;
            let rot = l.rotary_dim;
            if n_kv == 0 || n_heads < n_kv || (n_heads % n_kv) != 0 {
                return false;
            }
            if hd == 0 || hd > 512 || (hd & 63) != 0 {
                return false;
            }
            if rot > hd || rot > 128 || (rot & 1) != 0 {
                return false;
            }
            let q_dim = (n_heads as u64) * (hd as u64);
            let kv_dim = (n_kv as u64) * (hd as u64);
            if q_dim == 0 || q_dim > 4096 || (q_dim & 255) != 0 {
                return false;
            }
            if kv_dim == 0 || kv_dim > 2048 {
                return false;
            }
        }
        true
    }

    fn dsp_step_desc_ok(d: &Qwen4MoeStepDesc) -> bool {
        if d.top_k > 16 || d.total_top_k > 16 || d.hs > 2048 || d.hc > 4 || d.inter > 2048 {
            return false;
        }
        if d.gate_is_q4k > 7 {
            return false;
        }
        for k in 0..d.top_k as usize {
            if d.exp_slot[k] >= 16 {
                return false;
            }
        }
        if d.has_next_layer != 0 && !dsp_layer_desc_ok(&d.next_layer) {
            return false;
        }
        if d.top_k > 0 {
            if d.gate_is_q4k <= 1 {
                if d.hs == 0 || (d.hs & 255) != 0 {
                    return false;
                }
                if d.inter == 0 || d.inter > 512 || (d.inter & 255) != 0 {
                    return false;
                }
            } else if d.gate_is_q4k <= 5 {
                if d.hs == 0 || (d.hs & 511) != 0 {
                    return false;
                }
                if d.inter == 0 || d.inter > 1024 || (d.inter & 511) != 0 {
                    return false;
                }
                if d.gate_is_q4k == 5 {
                    for k in 0..d.top_k {
                        if dsp_aegon_exp_dtype_at(d.up_is_q4k, k) > 2 {
                            return false;
                        }
                    }
                }
            } else {
                if d.down_is_q4k > 7 {
                    return false;
                }
                let in_align_mask = if d.gate_is_q4k == 7 { 511 } else { 255 };
                if d.hs == 0 || (d.hs & in_align_mask) != 0 {
                    return false;
                }
                let dn_fmt = if d.down_is_q4k >= 4 {
                    d.down_is_q4k
                } else {
                    d.gate_is_q4k
                };
                let dn_align_mask = if dn_fmt == 5 || dn_fmt == 7 { 511 } else { 255 };
                if d.inter == 0 || (d.inter & dn_align_mask) != 0 {
                    return false;
                }
            }
        }
        true
    }

    fn write_test_aegon_experts_file(
        path: &std::path::Path,
        cfg: &Qwen4MoeConfig,
        layer_specs: &[(usize, u32, Vec<ExpertDType>)],
    ) {
        use aegon_core::format::{AegonWriter, ArchId, DType, encode_expert_map_entry};

        let hs = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let cfg_json = cfg.to_json_bytes();

        let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg_json, b"").unwrap();
        for &(layer, had_log2, ref dtypes) in layer_specs {
            let first = dtypes[0];
            let homogeneous = dtypes.iter().all(|&dt| dt == first);
            if homogeneous {
                let stride = first.record_bytes(hs, inter);
                let mut blob = Vec::with_capacity(dtypes.len() * stride);
                for eid in 0..dtypes.len() {
                    let tag = ((layer as u8).wrapping_mul(31))
                        .wrapping_add((eid as u8).wrapping_mul(13))
                        .wrapping_add(first.fmt_id() + 1);
                    for i in 0..stride {
                        blob.push(tag.wrapping_add((i % 251) as u8));
                    }
                }
                wr.add_tensor_with_flags(
                    &first.tensor_name(layer),
                    first.dtype(),
                    &[dtypes.len() as u64, stride as u64],
                    had_log2,
                    &blob,
                )
                .unwrap();
            } else {
                let mut buckets: [Vec<u8>; 4] = Default::default();
                let mut counts = [0usize; 4];
                let mut map_bytes = Vec::with_capacity(dtypes.len() * 2);
                for (eid, &dt) in dtypes.iter().enumerate() {
                    let local_idx = counts[dt as usize];
                    counts[dt as usize] += 1;
                    let stride = dt.record_bytes(hs, inter);
                    let tag = ((layer as u8).wrapping_mul(31))
                        .wrapping_add((eid as u8).wrapping_mul(13))
                        .wrapping_add(dt.fmt_id() + 1);
                    for i in 0..stride {
                        buckets[dt as usize].push(tag.wrapping_add((i % 251) as u8));
                    }
                    let entry = encode_expert_map_entry(dt, local_idx).unwrap();
                    map_bytes.extend_from_slice(&entry.to_le_bytes());
                }
                for dt in ExpertDType::ALL {
                    let n = counts[dt as usize];
                    if n > 0 {
                        let stride = dt.record_bytes(hs, inter);
                        wr.add_tensor_with_flags(
                            &dt.tensor_name(layer),
                            dt.dtype(),
                            &[n as u64, stride as u64],
                            had_log2,
                            &buckets[dt as usize],
                        )
                        .unwrap();
                    }
                }
                wr.add_tensor_with_flags(
                    &format!("blk.{layer}.exps_map"),
                    DType::U16,
                    &[dtypes.len() as u64],
                    0,
                    &map_bytes,
                )
                .unwrap();
            }
        }
        wr.finish().unwrap();
    }

    fn prefill_desc_bytes(d: &Qwen4PrefillDesc) -> &[u8; 372] {
        // SAFETY: `Qwen4PrefillDesc` is `#[repr(C)]`, 372 bytes with no padding.
        unsafe { &*(d as *const Qwen4PrefillDesc).cast() }
    }

    fn exp_group_bytes(g: &Qwen4ExpGroup) -> &[u8; 200] {
        // SAFETY: `Qwen4ExpGroup` is `#[repr(C)]`, 200 bytes with no padding.
        unsafe { &*(g as *const Qwen4ExpGroup).cast() }
    }

    #[test]
    fn legacy_homogeneous_q2_descriptors_are_byte_identical() {
        let mut cfg = sample_qwen4_35b_cfg();
        cfg.num_hidden_layers = 2;
        cfg.num_experts = 8;
        cfg.num_experts_per_tok = 4;
        let hs = cfg.hidden_size; // 2048
        let hc = cfg.hc_count; // 4
        let inter = cfg.moe_intermediate_size; // 512

        let path = std::env::temp_dir().join(format!(
            "aegon_hex_legacy_q2_{}.aegon",
            std::process::id()
        ));
        write_test_aegon_experts_file(
            &path,
            &cfg,
            &[
                (0, 6, vec![ExpertDType::Q2G32; cfg.num_experts]),
                (1, 6, vec![ExpertDType::Q2G64; cfg.num_experts]),
            ],
        );
        let weights = WeightSource::open(&path).unwrap();
        let en_g32 = inspect_layer_experts(&weights, &cfg, 0).unwrap();
        let en_g64 = inspect_layer_experts(&weights, &cfg, 1).unwrap();
        assert!(en_g32.is_aegon() && en_g64.is_aegon());
        assert_eq!(weights.max_expert_bytes(), ExpertDType::Q2G32.record_bytes(hs, inter));

        // Legacy Q2_G32 single-token descriptor (Method 9 / 14 / 15) must be byte-identical.
        let items_g32 = [
            StepExpertItem { dsp_va: 0x1000_0000, weight: 0.40, slot_k: 0, dtype: Some(ExpertDType::Q2G32) },
            StepExpertItem { dsp_va: 0x1010_0000, weight: 0.30, slot_k: 1, dtype: Some(ExpertDType::Q2G32) },
            StepExpertItem { dsp_va: 0x1020_0000, weight: 0.20, slot_k: 2, dtype: Some(ExpertDType::Q2G32) },
            StepExpertItem { dsp_va: 0x1030_0000, weight: 0.10, slot_k: 3, dtype: Some(ExpertDType::Q2G32) },
        ];
        let step_g32 = build_moe_step_desc(&en_g32, hs, hc, inter, 4, &items_g32);
        let mut expected_step_g32 = Qwen4MoeStepDesc {
            top_k: 4,
            hs: hs as u32,
            hc: hc as u32,
            inter: inter as u32,
            gate_bytes: aegon_core::quant::q2_g32_total_bytes(inter, hs) as u32,
            up_bytes: aegon_core::quant::q2_g32_total_bytes(inter, hs) as u32,
            gate_is_q4k: 2,
            up_is_q4k: 0,
            down_is_q4k: 0,
            has_next_layer: 0,
            return_h_streams: 0,
            exps_had_log2: 6,
            total_top_k: 4,
            exp_dsp_va: [0; 16],
            top_w: [0.0; 16],
            exp_slot: [0; 16],
            next_layer: Qwen4LayerDesc::default(),
        };
        for (i, it) in items_g32.iter().enumerate() {
            expected_step_g32.exp_dsp_va[i] = it.dsp_va;
            expected_step_g32.top_w[i] = it.weight;
            expected_step_g32.exp_slot[i] = it.slot_k;
        }
        assert_eq!(step_g32.as_bytes(), expected_step_g32.as_bytes());

        // Legacy Q2_G64 single-token descriptor must be byte-identical.
        let items_g64 = [
            StepExpertItem { dsp_va: 0x2000_0000, weight: 0.65, slot_k: 0, dtype: Some(ExpertDType::Q2G64) },
            StepExpertItem { dsp_va: 0x2010_0000, weight: 0.35, slot_k: 2, dtype: Some(ExpertDType::Q2G64) },
        ];
        let step_g64 = build_moe_step_desc(&en_g64, hs, hc, inter, 4, &items_g64);
        let mut expected_step_g64 = Qwen4MoeStepDesc {
            top_k: 2,
            hs: hs as u32,
            hc: hc as u32,
            inter: inter as u32,
            gate_bytes: aegon_core::quant::q2_g64_total_bytes(inter, hs) as u32,
            up_bytes: aegon_core::quant::q2_g64_total_bytes(inter, hs) as u32,
            gate_is_q4k: 3,
            up_is_q4k: 0,
            down_is_q4k: 0,
            has_next_layer: 0,
            return_h_streams: 0,
            exps_had_log2: 6,
            total_top_k: 4,
            exp_dsp_va: [0; 16],
            top_w: [0.0; 16],
            exp_slot: [0; 16],
            next_layer: Qwen4LayerDesc::default(),
        };
        for (i, it) in items_g64.iter().enumerate() {
            expected_step_g64.exp_dsp_va[i] = it.dsp_va;
            expected_step_g64.top_w[i] = it.weight;
            expected_step_g64.exp_slot[i] = it.slot_k;
        }
        assert_eq!(step_g64.as_bytes(), expected_step_g64.as_bytes());

        // Legacy Method 16 Qwen4PrefillDesc must be byte-identical for Q2_G32 and Q2_G64.
        let p_g32 = build_prefill_moe_desc(&en_g32, 4, hs, hc, inter, 4, 5, 1 | 2);
        let expected_p_g32 = Qwen4PrefillDesc {
            op_code: 1,
            batch: 4,
            flags: 1 | 2,
            hs: hs as u32,
            hc: hc as u32,
            inter: inter as u32,
            gate_bytes: aegon_core::quant::q2_g32_total_bytes(inter, hs) as u32,
            up_bytes: aegon_core::quant::q2_g32_total_bytes(inter, hs) as u32,
            n_groups: 5,
            snap_dsp_va: 0,
            snap_step_stride: 0,
            snap_conv_off: 0,
            snap_s_off: 0,
            exps_had_log2: 6,
            top_k: 4,
            layer: Qwen4LayerDesc::default(),
        };
        assert_eq!(prefill_desc_bytes(&p_g32), prefill_desc_bytes(&expected_p_g32));

        let p_g64 = build_prefill_moe_desc(&en_g64, 4, hs, hc, inter, 4, 5, 1 | 2);
        let expected_p_g64 = Qwen4PrefillDesc {
            flags: 1 | 2 | 8,
            gate_bytes: aegon_core::quant::q2_g64_total_bytes(inter, hs) as u32,
            up_bytes: aegon_core::quant::q2_g64_total_bytes(inter, hs) as u32,
            ..expected_p_g32
        };
        assert_eq!(prefill_desc_bytes(&p_g64), prefill_desc_bytes(&expected_p_g64));

        // Legacy Method 16 Qwen4ExpGroup must have bits [31:30] == 0 (byte-identical).
        let slot_stride = align_up((weights.max_expert_bytes() + 128) as u64, 4096) as usize;
        let mut slab = vec![0u8; 8 * slot_stride];
        let storage: Vec<ExpertSlotStorage> = (0..8)
            .map(|i| ExpertSlotStorage {
                slab_idx: 0,
                offset: i * slot_stride,
                stride: slot_stride,
                ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
                dsp_va: 0x4000_0000 + (i * slot_stride) as u32,
            })
            .collect();
        let mut engine = HexagonCacheEngine::new(2, 8, 2, 8, slot_stride, 1);
        let mut routes = [Qwen4RouteOut::default(); 2];
        routes[0].top_idx[..2].copy_from_slice(&[1, 3]);
        routes[0].top_w[..2].copy_from_slice(&[0.7, 0.3]);
        routes[1].top_idx[..2].copy_from_slice(&[3, 5]);
        routes[1].top_w[..2].copy_from_slice(&[0.6, 0.4]);

        let plan_g32 = engine
            .plan_grouped_batch(&storage, &weights, 0, &en_g32, &routes, 2)
            .unwrap();
        assert_eq!(plan_g32.miss_groups.len(), 3);
        let mut expected_grp = Qwen4ExpGroup {
            exp_dsp_va: plan_g32.miss_groups[1].exp_dsp_va,
            n_toks: 2, // bits 31:30 == 0
            tok_idx: [0; Q4_PREFILL_MAX_B],
            tok_k: [0; Q4_PREFILL_MAX_B],
            tok_w: [0.0; Q4_PREFILL_MAX_B],
        };
        expected_grp.tok_idx[..2].copy_from_slice(&[0, 1]);
        expected_grp.tok_k[..2].copy_from_slice(&[1, 0]);
        expected_grp.tok_w[..2].copy_from_slice(&[0.3, 0.6]);
        assert_eq!(exp_group_bytes(&plan_g32.miss_groups[1]), exp_group_bytes(&expected_grp));
        let expected_sync_g32 = (ExpertDType::Q2G32.record_bytes(hs, inter) + 128).min(slot_stride);
        assert_eq!(plan_g32.miss_sync_lens, vec![expected_sync_g32; 3]);

        engine.drain_prefetches();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn homogeneous_q3g32_and_mixed_layer_descriptors_match_dsp_abi() {
        let mut cfg = sample_qwen4_35b_cfg();
        cfg.num_hidden_layers = 4;
        cfg.num_experts = 8;
        cfg.num_experts_per_tok = 8;
        let hs = cfg.hidden_size; // 2048
        let hc = cfg.hc_count; // 4
        let inter = cfg.moe_intermediate_size; // 512

        // Cross-check Rust ExpertDType math against exact C DSP `q3_experts_hvx.inc` formulas.
        let (_, g_q2g64) = dsp_aegon_q2g64_mat_layout(inter as u32, hs as u32);
        let (_, d_q2g64) = dsp_aegon_q2g64_mat_layout(hs as u32, inter as u32);
        let (_, g_q2g32) = dsp_aegon_q2g32_mat_layout(inter as u32, hs as u32);
        let (_, d_q2g32) = dsp_aegon_q2g32_mat_layout(hs as u32, inter as u32);
        let (hi_g_q3, sc_g_q3, g_q3g32) = dsp_aegon_q3g32_mat_layout(inter as u32, hs as u32);
        let (hi_d_q3, sc_d_q3, d_q3g32) = dsp_aegon_q3g32_mat_layout(hs as u32, inter as u32);
        assert_eq!(ExpertDType::Q2G64.gate_bytes(hs, inter), g_q2g64 as usize);
        assert_eq!(ExpertDType::Q2G64.down_bytes(hs, inter), d_q2g64 as usize);
        assert_eq!(ExpertDType::Q2G64.record_bytes(hs, inter), (2 * g_q2g64 + d_q2g64) as usize);
        assert_eq!(ExpertDType::Q2G32.gate_bytes(hs, inter), g_q2g32 as usize);
        assert_eq!(ExpertDType::Q2G32.down_bytes(hs, inter), d_q2g32 as usize);
        assert_eq!(ExpertDType::Q2G32.record_bytes(hs, inter), (2 * g_q2g32 + d_q2g32) as usize);
        assert_eq!(ExpertDType::Q3G32.gate_bytes(hs, inter), g_q3g32 as usize);
        assert_eq!(ExpertDType::Q3G32.down_bytes(hs, inter), d_q3g32 as usize);
        assert_eq!(ExpertDType::Q3G32.record_bytes(hs, inter), (2 * g_q3g32 + d_q3g32) as usize);
        assert_eq!(aegon_core::quant::q3_g32_hi1_offset(inter, hs), hi_g_q3 as usize);
        assert_eq!(aegon_core::quant::q3_g32_scales_offset(inter, hs), sc_g_q3 as usize);
        assert_eq!(aegon_core::quant::q3_g32_hi1_offset(hs, inter), hi_d_q3 as usize);
        assert_eq!(aegon_core::quant::q3_g32_scales_offset(hs, inter), sc_d_q3 as usize);

        let mixed_dtypes = vec![
            ExpertDType::Q2G64,
            ExpertDType::Q3G32,
            ExpertDType::Q2G32,
            ExpertDType::Q3G32,
            ExpertDType::Q2G64,
            ExpertDType::Q2G32,
            ExpertDType::Q3G32,
            ExpertDType::Q2G64,
        ];
        let path = std::env::temp_dir().join(format!(
            "aegon_hex_q3_mixed_abi_{}.aegon",
            std::process::id()
        ));
        write_test_aegon_experts_file(
            &path,
            &cfg,
            &[
                (0, 6, vec![ExpertDType::Q2G64; 8]),
                (1, 6, vec![ExpertDType::Q2G32; 8]),
                (2, 6, vec![ExpertDType::Q3G32; 8]),
                (3, 6, mixed_dtypes.clone()),
            ],
        );
        let weights = WeightSource::open(&path).unwrap();
        assert_eq!(weights.max_expert_bytes(), (2 * g_q3g32 + d_q3g32) as usize);
        let slot_stride = align_up((weights.max_expert_bytes() + 128) as u64, 4096) as usize;
        assert_eq!(slot_stride, 1_380_352);

        let en0 = inspect_layer_experts(&weights, &cfg, 0).unwrap();
        let en1 = inspect_layer_experts(&weights, &cfg, 1).unwrap();
        let en2 = inspect_layer_experts(&weights, &cfg, 2).unwrap();
        let en3 = inspect_layer_experts(&weights, &cfg, 3).unwrap();
        assert!(supports_method16_batch(&cfg, [en0.is_aegon(), en1.is_aegon(), en2.is_aegon(), en3.is_aegon()].into_iter().all(|x| x)));

        // Verify per-expert `expert_location` lengths match DSP math for every layer & expert.
        for eid in 0..8 {
            let (dt, _off, len, had) = weights.expert_location(3, eid).unwrap();
            assert_eq!(dt, mixed_dtypes[eid]);
            assert_eq!(had, 6);
            assert_eq!(len, dt.record_bytes(hs, inter));
        }

        // Homogeneous Q3_G32 (layer 2): gate_is_q4k == 4, Method 16 flag Q4P_FLAG_IS_Q3G32 (1<<9).
        let q3_items: Vec<StepExpertItem> = (0..4)
            .map(|k| StepExpertItem {
                dsp_va: 0x3000_0000 + (k as u32) * slot_stride as u32,
                weight: 0.25,
                slot_k: k as u8,
                dtype: en2.expert_dtype(k as u32),
            })
            .collect();
        let step_q3 = build_moe_step_desc(&en2, hs, hc, inter, 8, &q3_items);
        assert!(dsp_step_desc_ok(&step_q3));
        assert_eq!(step_q3.gate_is_q4k, 4);
        assert_eq!(step_q3.up_is_q4k, 0);
        assert_eq!(step_q3.down_is_q4k, 0);
        assert_eq!(step_q3.gate_bytes, g_q3g32);
        assert_eq!(step_q3.up_bytes, g_q3g32);
        assert_eq!(step_q3.exps_had_log2, 6);

        let pref_q3 = build_prefill_moe_desc(&en2, 8, hs, hc, inter, 8, 6, 1 | 2);
        assert_eq!(pref_q3.flags, 1 | 2 | Q4P_FLAG_IS_Q3G32);
        assert_eq!(
            pref_q3.flags & (Q4P_FLAG_IS_G64 | Q4P_FLAG_IS_Q3G32 | Q4P_FLAG_MIXED_DTYPE),
            Q4P_FLAG_IS_Q3G32
        );
        assert_eq!(pref_q3.gate_bytes, g_q3g32);
        assert_eq!(pref_q3.up_bytes, g_q3g32);
        assert_eq!(encode_group_n_toks(&en2, 0, 5), 5);
        assert_eq!(dsp_aegon_grp_dtype(encode_group_n_toks(&en2, 0, 5)), 0);

        // Mixed layer (layer 3): Method 9 full (8 items), Method 14/15 split, and 16-item full bit-width.
        let mixed_items_8: Vec<StepExpertItem> = (0..8)
            .map(|k| StepExpertItem {
                dsp_va: 0x5000_0000 + (k as u32) * slot_stride as u32,
                weight: 0.125,
                slot_k: k as u8,
                dtype: en3.expert_dtype(k as u32),
            })
            .collect();
        let step_mix_m9 = build_moe_step_desc(&en3, hs, hc, inter, 8, &mixed_items_8);
        assert!(dsp_step_desc_ok(&step_mix_m9));
        assert_eq!(step_mix_m9.gate_is_q4k, 5);
        assert_eq!(step_mix_m9.gate_bytes, 0);
        assert_eq!(step_mix_m9.up_bytes, 0);
        assert_eq!(step_mix_m9.down_is_q4k, 0);
        assert_eq!(step_mix_m9.exps_had_log2, 6);
        for k in 0..8u32 {
            assert_eq!(
                dsp_aegon_exp_dtype_at(step_mix_m9.up_is_q4k, k),
                mixed_dtypes[k as usize].fmt_id() as u32
            );
        }

        // Method 14 (hits at ranks 0, 2, 3, 5, 7) + Method 15 (misses at ranks 1, 4, 6)
        let m14_items = [
            mixed_items_8[0],
            mixed_items_8[2],
            mixed_items_8[3],
            mixed_items_8[5],
            mixed_items_8[7],
        ];
        let m15_items = [mixed_items_8[1], mixed_items_8[4], mixed_items_8[6]];
        let step_m14 = build_moe_step_desc(&en3, hs, hc, inter, 8, &m14_items);
        let step_m15 = build_moe_step_desc(&en3, hs, hc, inter, 8, &m15_items);
        assert!(dsp_step_desc_ok(&step_m14) && dsp_step_desc_ok(&step_m15));
        assert_eq!(step_m14.gate_is_q4k, 5);
        assert_eq!(step_m15.gate_is_q4k, 5);
        for (i, it) in m14_items.iter().enumerate() {
            assert_eq!(
                dsp_aegon_exp_dtype_at(step_m14.up_is_q4k, i as u32),
                it.dtype.unwrap().fmt_id() as u32
            );
            assert_eq!(step_m14.exp_slot[i], it.slot_k);
        }
        for (i, it) in m15_items.iter().enumerate() {
            assert_eq!(
                dsp_aegon_exp_dtype_at(step_m15.up_is_q4k, i as u32),
                it.dtype.unwrap().fmt_id() as u32
            );
            assert_eq!(step_m15.exp_slot[i], it.slot_k);
        }

        // Verify all 16 2-bit slots of `up_is_q4k` (including bits 31:30 for item 15).
        let items_16: Vec<StepExpertItem> = (0..16)
            .map(|i| StepExpertItem {
                dsp_va: 0x6000_0000 + (i as u32) * 4096,
                weight: 0.0625,
                slot_k: i as u8,
                dtype: Some(mixed_dtypes[i % mixed_dtypes.len()]),
            })
            .collect();
        let step_mix_16 = build_moe_step_desc(&en3, hs, hc, inter, 16, &items_16);
        assert!(dsp_step_desc_ok(&step_mix_16));
        for i in 0..16u32 {
            assert_eq!(
                dsp_aegon_exp_dtype_at(step_mix_16.up_is_q4k, i),
                items_16[i as usize].dtype.unwrap().fmt_id() as u32
            );
        }

        // Method 16 mixed descriptor: flag Q4P_FLAG_MIXED_DTYPE (1<<10), Q2G64/Q3G32 clear, n_toks[31:30] per group.
        let pref_mix = build_prefill_moe_desc(&en3, 8, hs, hc, inter, 8, 8, 1 | 2);
        assert_eq!(pref_mix.flags, 1 | 2 | Q4P_FLAG_MIXED_DTYPE);
        assert_eq!(
            pref_mix.flags & (Q4P_FLAG_IS_G64 | Q4P_FLAG_IS_Q3G32 | Q4P_FLAG_MIXED_DTYPE),
            Q4P_FLAG_MIXED_DTYPE
        );
        assert_eq!(pref_mix.gate_bytes, 0);
        assert_eq!(pref_mix.up_bytes, 0);
        for eid in 0..8u32 {
            let n = (eid % 4) + 1;
            let raw = encode_group_n_toks(&en3, eid, n);
            assert_eq!(dsp_aegon_grp_ntoks(raw), n);
            assert_eq!(dsp_aegon_grp_dtype(raw), mixed_dtypes[eid as usize].fmt_id() as u32);
        }

        let _ = std::fs::remove_file(&path);

        // Q4_G32 routed experts must be rejected explicitly on Hexagon (DSP rejects fmt_id 3).
        let q4_path = std::env::temp_dir().join(format!(
            "aegon_hex_q4_reject_{}.aegon",
            std::process::id()
        ));
        let mut small_cfg = cfg.clone();
        small_cfg.num_hidden_layers = 1;
        small_cfg.hidden_size = 512;
        small_cfg.moe_intermediate_size = 512;
        small_cfg.num_experts = 4;
        write_test_aegon_experts_file(
            &q4_path,
            &small_cfg,
            &[(
                0,
                0,
                vec![
                    ExpertDType::Q2G64,
                    ExpertDType::Q3G32,
                    ExpertDType::Q4G32,
                    ExpertDType::Q2G32,
                ],
            )],
        );
        let q4_weights = WeightSource::open(&q4_path).unwrap();
        let err = inspect_layer_experts(&q4_weights, &small_cfg, 0)
            .err()
            .expect("Q4_G32 routed expert must be rejected on Hexagon");
        assert!(err.contains("Q4_G32"), "unexpected error: {err}");
        let _ = std::fs::remove_file(&q4_path);
    }

    #[test]
    fn mixed_layer_cache_reads_prefetch_and_step_link_sync_bytes() {
        let mut cfg = sample_qwen4_35b_cfg();
        cfg.num_hidden_layers = 2;
        cfg.hidden_size = 512;
        cfg.moe_intermediate_size = 512;
        cfg.num_experts = 8;
        cfg.num_experts_per_tok = 4;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let inter = cfg.moe_intermediate_size;

        let len_q2g64 = ExpertDType::Q2G64.record_bytes(hs, inter);
        let len_q2g32 = ExpertDType::Q2G32.record_bytes(hs, inter);
        let len_q3g32 = ExpertDType::Q3G32.record_bytes(hs, inter);
        assert!(len_q2g64 < len_q2g32 && len_q2g32 < len_q3g32);

        // Layer 0 & Layer 1 mixed:
        //   eids 0, 1 -> Q2G64; eids 2, 3 -> Q2G32; eids 4, 5, 6, 7 -> Q3G32
        let dtypes = vec![
            ExpertDType::Q2G64,
            ExpertDType::Q2G64,
            ExpertDType::Q2G32,
            ExpertDType::Q2G32,
            ExpertDType::Q3G32,
            ExpertDType::Q3G32,
            ExpertDType::Q3G32,
            ExpertDType::Q3G32,
        ];
        let path = std::env::temp_dir().join(format!(
            "aegon_hex_mixed_cache_link_{}.aegon",
            std::process::id()
        ));
        write_test_aegon_experts_file(
            &path,
            &cfg,
            &[(0, 6, dtypes.clone()), (1, 6, dtypes.clone())],
        );
        let weights = WeightSource::open(&path).unwrap();
        let en0 = inspect_layer_experts(&weights, &cfg, 0).unwrap();
        let en1 = inspect_layer_experts(&weights, &cfg, 1).unwrap();
        assert_eq!(weights.max_expert_bytes(), len_q3g32);

        let slot_stride = align_up((weights.max_expert_bytes() + 128) as u64, 4096) as usize;
        let n_slots = 12usize;
        let mut slab = vec![0xCCu8; n_slots * slot_stride];
        let storage: Vec<ExpertSlotStorage> = (0..n_slots)
            .map(|i| ExpertSlotStorage {
                slab_idx: 0,
                offset: i * slot_stride,
                stride: slot_stride,
                ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
                dsp_va: 0x7000_0000 + (i * slot_stride) as u32,
            })
            .collect();
        let mut engine = HexagonCacheEngine::new(2, 8, 4, n_slots, slot_stride, 2);

        // Start a real StepLink with a recording fake DSP to verify exact `sync_bytes` and descriptors.
        let mut mem: Box<StepLinkMem> = unsafe { Box::new(std::mem::zeroed()) };
        let mem_ptr: *mut StepLinkMem = &mut *mem;
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mut link = unsafe {
            StepLink::new(
                mem_ptr,
                0x8000_0000,
                crate::step_link::fake_dsp_recorder(mem_ptr as usize, Arc::clone(&recorded)),
            )
        }
        .unwrap();
        let aux = [0.0f32; 128];
        let mut stats = [0u64; 4];
        let mut route_out = Qwen4RouteOut::default();

        // Step 1: ONLY Q2_G64 misses (eids 0, 1) -> step_link sync_bytes == len_q2g64 + 128.
        let plan1 = engine
            .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 1], &[0.6, 0.4])
            .unwrap();
        assert_eq!(plan1.miss_sync_lens, vec![len_q2g64 + 128, len_q2g64 + 128]);
        run_miss_jobs(&plan1.miss_jobs, &en0, slot_stride);
        for (i, &eid) in [0u32, 1u32].iter().enumerate() {
            let dst = unsafe { std::slice::from_raw_parts(plan1.miss_ptrs[i] as *const u8, slot_stride) };
            let src = weights.expert_bytes(0, eid as usize).unwrap();
            assert_eq!(src.len(), len_q2g64);
            assert_eq!(&dst[..len_q2g64], src);
            assert!(dst[len_q2g64..len_q2g64 + 128].iter().all(|&b| b == 0));
        }
        let miss1 = plan1.miss_items();
        let step1 = build_moe_step_desc(&en0, hs, hc, inter, 2, &miss1);
        link.post_with_sync_lens(
            9,
            step1.as_bytes(),
            &aux,
            &plan1.miss_vas,
            &plan1.miss_sync_lens,
            &plan1.miss_slot_strides,
        )
        .unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 2: hit Q2_G64 (eid 0) + miss Q2_G32 (eid 2) -> sync_bytes == len_q2g32 + 128.
        let plan2 = engine
            .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 2], &[0.5, 0.5])
            .unwrap();
        assert_eq!(plan2.hits.len(), 1);
        assert_eq!(plan2.miss_sync_lens, vec![len_q2g32 + 128]);
        run_miss_jobs(&plan2.miss_jobs, &en0, slot_stride);
        let all2 = plan2.all_items();
        let step2 = build_moe_step_desc(&en0, hs, hc, inter, 2, &all2);
        link.post_with_sync_lens(
            9,
            step2.as_bytes(),
            &aux,
            &plan2.miss_vas,
            &plan2.miss_sync_lens,
            &plan2.miss_slot_strides,
        )
        .unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 3: miss Q2_G32 (eid 3) + miss Q3_G32 (eid 4) -> per-slot sync_len_128 differs!
        let plan3 = engine
            .plan_decode_layer(&storage, &weights, 0, &en0, &[3, 4], &[0.3, 0.7])
            .unwrap();
        assert_eq!(plan3.miss_sync_lens, vec![len_q2g32 + 128, len_q3g32 + 128]);
        run_miss_jobs(&plan3.miss_jobs, &en0, slot_stride);
        // Verify Q3_G32 payload was NOT truncated or zeroed at len_q2g64 / len_q2g32!
        let dst_q3 = unsafe { std::slice::from_raw_parts(plan3.miss_ptrs[1] as *const u8, slot_stride) };
        let src_q3 = weights.expert_bytes(0, 4).unwrap();
        assert_eq!(src_q3.len(), len_q3g32);
        assert_eq!(&dst_q3[..len_q3g32], src_q3);
        assert!(dst_q3[len_q3g32..len_q3g32 + 128].iter().all(|&b| b == 0));
        let miss3 = plan3.miss_items();
        let step3 = build_moe_step_desc(&en0, hs, hc, inter, 2, &miss3);
        link.post_with_sync_lens(
            9,
            step3.as_bytes(),
            &aux,
            &plan3.miss_vas,
            &plan3.miss_sync_lens,
            &plan3.miss_slot_strides,
        )
        .unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 4: 100% cache hit (eids 0, 4) -> n_sync == 0, sync_bytes == 0, all sync_len_128 == 0!
        let plan4 = engine
            .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 4], &[0.4, 0.6])
            .unwrap();
        assert!(plan4.miss_exec.is_empty() && plan4.miss_vas.is_empty());
        let hit4 = plan4.hit_items();
        let step4 = build_moe_step_desc(&en0, hs, hc, inter, 2, &hit4);
        link.post_with_sync_lens(9, step4.as_bytes(), &aux, &[], &[], &[])
            .unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 5: Async lookahead prefetch of mixed layer 1 [eid 0 (Q2_G64), eid 5 (Q3_G32)]!
        let issued = engine.hint_next_layer_experts(&storage, &weights, 1, &en1, &[0, 5]);
        assert_eq!(issued, 2);
        // Allow background prefetch workers to start/complete before demand planning (LES Rule 1
        // cancels still-queued prefetches so demand reads jump ahead).
        while engine.prefetch_pool.queued_count() > 0 {
            std::thread::yield_now();
        }
        let plan5 = engine
            .plan_decode_layer(&storage, &weights, 1, &en1, &[0, 5], &[0.2, 0.8])
            .unwrap();
        assert!(plan5.miss_jobs.is_empty(), "both prefetched experts should need zero demand copy");
        assert_eq!(plan5.miss_sync_lens, vec![len_q2g64 + 128, len_q3g32 + 128]);
        let dst_pf_q2 = unsafe { std::slice::from_raw_parts(plan5.miss_ptrs[0] as *const u8, slot_stride) };
        let dst_pf_q3 = unsafe { std::slice::from_raw_parts(plan5.miss_ptrs[1] as *const u8, slot_stride) };
        assert_eq!(&dst_pf_q2[..len_q2g64], weights.expert_bytes(1, 0).unwrap());
        assert!(dst_pf_q2[len_q2g64..len_q2g64 + 128].iter().all(|&b| b == 0));
        assert_eq!(&dst_pf_q3[..len_q3g32], weights.expert_bytes(1, 5).unwrap());
        assert!(dst_pf_q3[len_q3g32..len_q3g32 + 128].iter().all(|&b| b == 0));
        let miss5 = plan5.miss_items();
        let step5 = build_moe_step_desc(&en1, hs, hc, inter, 2, &miss5);
        link.post_with_sync_lens(
            9,
            step5.as_bytes(),
            &aux,
            &plan5.miss_vas,
            &plan5.miss_sync_lens,
            &plan5.miss_slot_strides,
        )
        .unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 6 (long-then-short staleness check): after Step 5 (2 slots: Q2_G64 + Q3_G32),
        // post a 1-slot short Q2_G64 sync and verify entry [1..16] are all cleared to 0!
        link.post_with_sync_lens(
            9,
            step1.as_bytes(),
            &aux,
            &[plan5.miss_vas[0]],
            &[len_q2g64 + 128],
            &[align_up((len_q2g64 + 128) as u64, 4096) as usize],
        )
        .unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 7 (legacy wrapper `post()` zeroes all 16 sync_len_128 entries for fallback).
        link.post(9, step1.as_bytes(), &aux, &[plan5.miss_vas[0]], len_q2g64 + 128)
            .unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Hard error on u16 overflow (> 65535 * 128 B) without modifying mailbox.
        let overflow_len = (u16::MAX as usize + 1) * 128;
        assert!(
            link.post_with_sync_lens(
                9,
                step1.as_bytes(),
                &aux,
                &[plan5.miss_vas[0]],
                &[overflow_len],
                &[overflow_len + 4096],
            )
            .is_err()
        );

        drop(link);
        let u_q2g64 = (len_q2g64 + 128).div_ceil(128) as u16;
        let u_q2g32 = (len_q2g32 + 128).div_ceil(128) as u16;
        let u_q3g32 = (len_q3g32 + 128).div_ceil(128) as u16;
        let log = recorded.lock().unwrap();
        assert_eq!(log.len(), 7);
        assert_eq!((log[0].method, log[0].n_sync, log[0].sync_bytes), (9, 2, (len_q2g64 + 128) as u32));
        assert_eq!(log[0].sync_va, plan1.miss_vas);
        assert_eq!(log[0].sync_len_128[..2], [u_q2g64, u_q2g64]);
        assert!(log[0].sync_len_128[2..].iter().all(|&v| v == 0));
        assert_eq!(&log[0].step, step1.as_bytes());
        assert_eq!((log[1].method, log[1].n_sync, log[1].sync_bytes), (9, 1, (len_q2g32 + 128) as u32));
        assert_eq!(log[1].sync_va, plan2.miss_vas);
        assert_eq!(log[1].sync_len_128[0], u_q2g32);
        assert!(log[1].sync_len_128[1..].iter().all(|&v| v == 0));
        assert_eq!(&log[1].step, step2.as_bytes());
        assert_eq!((log[2].method, log[2].n_sync, log[2].sync_bytes), (9, 2, (len_q3g32 + 128) as u32));
        assert_eq!(log[2].sync_va, plan3.miss_vas);
        assert_eq!(log[2].sync_len_128[..2], [u_q2g32, u_q3g32]);
        assert!(log[2].sync_len_128[2..].iter().all(|&v| v == 0));
        assert_eq!(&log[2].step, step3.as_bytes());
        assert_eq!((log[3].method, log[3].n_sync, log[3].sync_bytes), (9, 0, 0));
        assert!(log[3].sync_va.is_empty());
        assert!(log[3].sync_len_128.iter().all(|&v| v == 0));
        assert_eq!(&log[3].step, step4.as_bytes());
        assert_eq!((log[4].method, log[4].n_sync, log[4].sync_bytes), (9, 2, (len_q3g32 + 128) as u32));
        assert_eq!(log[4].sync_va, plan5.miss_vas);
        assert_eq!(log[4].sync_len_128[..2], [u_q2g64, u_q3g32]);
        assert!(log[4].sync_len_128[2..].iter().all(|&v| v == 0));
        assert_eq!(&log[4].step, step5.as_bytes());
        // Step 6: long-then-short staleness verified (slot 0 = Q2_G64, slot 1..16 = 0!)
        assert_eq!((log[5].method, log[5].n_sync, log[5].sync_bytes), (9, 1, (len_q2g64 + 128) as u32));
        assert_eq!(log[5].sync_len_128[0], u_q2g64);
        assert!(log[5].sync_len_128[1..].iter().all(|&v| v == 0));
        // Step 7: legacy `post()` cleared all 16 sync_len_128 entries to 0
        assert_eq!((log[6].method, log[6].n_sync, log[6].sync_bytes), (9, 1, (len_q2g64 + 128) as u32));
        assert!(log[6].sync_len_128.iter().all(|&v| v == 0));

        // Verify Method 16 grouped batch on mixed layer 0 packs per-group dtype bits and sync_lens!
        let mut routes = [Qwen4RouteOut::default(); 2];
        // eid 0 (Q2G64, hit), eid 4 (Q3G32, hit), eid 6 (Q3G32, miss), eid 7 (Q3G32, miss)
        routes[0].top_idx[..2].copy_from_slice(&[0, 6]);
        routes[0].top_w[..2].copy_from_slice(&[0.6, 0.4]);
        routes[1].top_idx[..2].copy_from_slice(&[4, 6]);
        routes[1].top_w[..2].copy_from_slice(&[0.5, 0.5]);
        let gplan = engine
            .plan_grouped_batch(&storage, &weights, 0, &en0, &routes, 2)
            .unwrap();
        assert_eq!(gplan.hit_groups.len(), 2);
        assert_eq!(gplan.miss_groups.len(), 1);
        assert_eq!(gplan.miss_sync_lens, vec![len_q3g32 + 128]);
        assert_eq!(dsp_aegon_grp_ntoks(gplan.miss_groups[0].n_toks), 2);
        assert_eq!(
            dsp_aegon_grp_dtype(gplan.miss_groups[0].n_toks),
            ExpertDType::Q3G32.fmt_id() as u32
        );
        let hit_dts: Vec<(u32, u32)> = gplan
            .hit_groups
            .iter()
            .map(|g| (dsp_aegon_grp_ntoks(g.n_toks), dsp_aegon_grp_dtype(g.n_toks)))
            .collect();
        assert!(hit_dts.contains(&(1, ExpertDType::Q2G64.fmt_id() as u32)));
        assert!(hit_dts.contains(&(1, ExpertDType::Q3G32.fmt_id() as u32)));

        engine.drain_prefetches();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn hexagon_cache_engine_topk16_single_batch_and_mixed_q3_q4_stripe() {
        use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};

        // MiniCPM5-15B-A2.5B shape: 28 layers, 160 experts, top_k = 16, hs = 2048, inter = 512.
        // Use scaled-down valid striped dimensions (hs = 512, inter = 256) so test runs in < 50 ms
        // while exercising exact Q3 & Q4 stripe rearrangement on prefetch completion + full 160/16 planning.
        let hs = 512usize;
        let inter = 256usize;
        let q4_g = q4_g32_total_bytes(inter, hs);
        let q4_d = q4_g32_total_bytes(hs, inter);
        let q4_tot = q4_g + q4_g + q4_d;
        let q3_g = q3_g32_total_bytes(inter, hs);
        let q3_d = q4_g32_total_bytes(hs, inter); // inter=256 (not %512) -> Q4 down, Q3 gate/up!
        let q3_tot = q3_g + q3_g + q3_d;
        let slot_stride = align_up((q4_tot.max(q3_tot) + 128) as u64, 4096) as usize;

        let n_slots = 192usize; // > 160 unique experts so B=32 capped at 160 fits with headroom!
        let mut slab = vec![0u8; n_slots * slot_stride];
        let storage: Vec<ExpertSlotStorage> = (0..n_slots)
            .map(|i| ExpertSlotStorage {
                slab_idx: 0,
                offset: i * slot_stride,
                stride: slot_stride,
                ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
                dsp_va: 0x4000_0000 + (i * slot_stride) as u32,
            })
            .collect();

        let mut engine = HexagonCacheEngine::new(28, 160, 16, n_slots, slot_stride, 2);

        // 1. All-16 miss on layer 1 (Q4_G32), then verify all-16 coherent hit on repeat!
        let top16: [u32; 16] = [0, 3, 7, 12, 19, 25, 31, 44, 58, 63, 77, 89, 102, 118, 134, 159];
        let mut dec = [SlotDecision::Hit(0); 16];
        engine.plan_single_with_retry(&storage, 1, &top16, &mut dec).unwrap();
        let mut seen_slots = std::collections::HashSet::new();
        for &d in &dec {
            match d {
                SlotDecision::Miss(slot) => assert!(seen_slots.insert(slot), "distinct miss slots"),
                other => panic!("expected Miss on cold cache, got {other:?}"),
            }
        }
        assert_eq!(seen_slots.len(), 16);

        engine.plan_single_with_retry(&storage, 1, &top16, &mut dec).unwrap();
        for &d in &dec {
            match d {
                SlotDecision::Hit(slot) => assert!(!engine.needs_dsp_sync[slot]),
                other => panic!("expected coherent Hit on warm repeat, got {other:?}"),
            }
        }

        // 2. Prefetch mixed Q3/Q4 stripe layer (layer 2) and verify in-place striping on completion!
        let mut raw_q3_exp = vec![0u8; q3_tot];
        for (i, b) in raw_q3_exp.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        let mut expected_striped = raw_q3_exp.clone();
        let spec_l2 = ExpertStripeSpec {
            exp_fmt: EXP_FMT_Q3_STRIPE,
            down_fmt: EXP_FMT_Q4_STRIPE,
            hs,
            inter,
            gate_bytes: q3_g,
            up_bytes: q3_g,
            down_bytes: q3_d,
        };
        stripe_expert_slot_in_place(&mut expected_striped, spec_l2);
        assert_ne!(expected_striped, raw_q3_exp, "stripe rearrange must transform bytes");

        let pf_eids = [5u32, 17, 29, 41, 53, 65, 77, 89];
        let issued = engine.submit_prefetches_with_stripe(
            &storage,
            2,
            &pf_eids,
            q3_tot,
            spec_l2,
            |_| {
                Some(PrefetchSrc::Mmap {
                    ptr: raw_q3_exp.as_ptr() as usize,
                    len: raw_q3_exp.len(),
                })
            },
        );
        assert_eq!(issued, 8);
        // Allow background prefetch workers to start/complete before demand planning (LES Rule 1
        // cancels still-queued prefetches so demand reads jump ahead).
        while engine.prefetch_pool.queued_count() > 0 {
            std::thread::yield_now();
        }

        // Demand 16 experts on layer 2: 8 prefetched + 8 cold misses
        let l2_req: [u32; 16] = [5, 17, 29, 41, 53, 65, 77, 89, 1, 2, 3, 4, 6, 8, 9, 10];
        engine.plan_single_with_retry(&storage, 2, &l2_req, &mut dec).unwrap();
        for (i, &d) in dec.iter().enumerate() {
            if i < 8 {
                let slot = match d {
                    SlotDecision::Hit(s) => s,
                    SlotDecision::PrefetchPending(s) => {
                        assert!(engine.await_pending_slot_with_stripe(&storage, s, q3_tot, spec_l2));
                        s
                    }
                    other => panic!("expected Hit or PrefetchPending for prefetched eid, got {other:?}"),
                };
                assert!(engine.needs_dsp_sync[slot], "first use after prefetch must require DSP sync");
                let dst = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
                assert_eq!(&dst[..q3_tot], expected_striped.as_slice(), "prefetched expert must be striped");
                assert!(dst[q3_tot..q3_tot + 128].iter().all(|&b| b == 0), "128B tail must be zeroed");
                engine.needs_dsp_sync[slot] = false;
            } else {
                assert!(matches!(d, SlotDecision::Miss(_)));
            }
        }

        // 3. Grouped verify B=4 (4 x 16 = 64 distinct experts)
        engine.assignments_buf.clear();
        for t in 0..4u32 {
            for k in 0..16u32 {
                engine.assignments_buf.push(ExpertAssignment {
                    token: t,
                    expert: t * 16 + k,
                    weight: 3.66 / 16.0,
                });
            }
        }
        engine.plan_grouped_with_retry(&storage, 3).unwrap();
        assert_eq!(engine.grouped_plan.groups.len(), 64);

        // 4. Grouped prefill B=32 (32 x 16 = 512 assignments, capped at all 160 unique experts!)
        engine.assignments_buf.clear();
        for t in 0..32u32 {
            for k in 0..16u32 {
                engine.assignments_buf.push(ExpertAssignment {
                    token: t,
                    expert: (t * 11 + k * 7) % 160,
                    weight: 3.66 / 16.0,
                });
            }
        }
        engine.plan_grouped_with_retry(&storage, 4).unwrap();
        assert!(engine.grouped_plan.groups.len() <= 160);
        assert!(engine.grouped_plan.groups.len() >= 120);
        // FastRPC 16-buffer invariant: 2 fixed inputs + Q4_PREFILL_MISS_CHUNK + 3 outputs <= 16
        assert!(2 + Q4_PREFILL_MISS_CHUNK + 3 <= 16);

        engine.drain_prefetches();
    }

    #[test]
    fn hexagon_cache_engine_direct_io_and_bounce_fallback_byte_identical() {
        use aegon_core::moe_prefetch::DirectIoMode;
        use std::alloc::{Layout, alloc, dealloc};
        use std::io::Write;

        let payload_bytes = 6000usize;
        let padded_len = 8192usize; // 2 * 4096
        let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
        assert_eq!(slot_stride % 4096, 0);
        assert!(slot_stride >= padded_len);
        assert!(slot_stride >= payload_bytes + 128);

        let n_slots = 4usize;
        let n_experts = 4usize;

        // Place temp file under target/ (real fs, not tmpfs) so O_DIRECT works.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp_dio_tests");
        let _ = std::fs::create_dir_all(&dir);
        let tmp_path = dir.join(format!("hex_dio_{}.bin", std::process::id()));

        let mut file_bytes = vec![0u8; n_experts * padded_len];
        for e in 0..n_experts {
            let base = e * padded_len;
            for i in 0..payload_bytes {
                file_bytes[base + i] =
                    (((e + 3).wrapping_mul(97) ^ i.wrapping_mul(19) ^ (i >> 5)) & 0xFF) as u8;
            }
        }
        {
            let mut f = std::fs::File::create(&tmp_path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.sync_all().unwrap();
        }

        // Allocate 4096-aligned fake rpcmem slab
        let slab_layout = Layout::from_size_align(n_slots * slot_stride, 4096).unwrap();
        let slab_ptr = unsafe { alloc(slab_layout) };
        assert!(!slab_ptr.is_null());
        unsafe { std::ptr::write_bytes(slab_ptr, 0xAA, n_slots * slot_stride) };

        let storage: Vec<ExpertSlotStorage> = (0..n_slots)
            .map(|i| {
                let off = i * slot_stride;
                ExpertSlotStorage {
                    slab_idx: 0,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab_ptr.add(off) },
                    dsp_va: 0x3000_0000 + off as u32,
                }
            })
            .collect();

        let en = ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: true,
            is_aegon_3d: false,
            aegon_homo_dtype: Some(ExpertDType::Q2G64),
            aegon_mixed_dtypes: None,
            exp_fmt: 3,
            down_fmt: 3,
            hs: 0,
            inter: 0,
            exps_had_log2: 0,
            gate: String::new(),
            up: String::new(),
            down: String::new(),
            gate_bytes: 2000,
            up_bytes: 2000,
            down_bytes: 2000,
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
        };

        // (a) Direct-to-slot path
        let df_direct = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
        let mut eng_direct = HexagonCacheEngine::new_with_direct(
            2,
            n_experts,
            2,
            n_slots,
            slot_stride,
            2,
            Some(df_direct.clone()),
        );
        assert!(eng_direct.direct_pool().unwrap().is_direct());
        assert_eq!(eng_direct.direct_pool().unwrap().num_workers(), 1);

        // Prefetch expert 1 via DirectRead
        let issued = eng_direct.submit_prefetches(&storage, 0, &[1], payload_bytes, |eid| {
            Some(PrefetchSrc::DirectRead {
                file: df_direct.clone(),
                offset: (eid as usize * padded_len) as u64,
                payload_len: payload_bytes,
                padded_len,
            })
        });
        assert_eq!(issued, 1);
        // Allow the background I/O thread to start/complete the prefetch (simulating overlap
        // during layer L compute; LES Rule 1 cancels still-queued prefetches for demand reads).
        while eng_direct.prefetch_pool.queued_count() > 0 {
            std::thread::yield_now();
        }

        let mut decisions = [SlotDecision::Hit(0); 2];
        eng_direct
            .plan_single_with_retry(&storage, 0, &[1, 2], &mut decisions)
            .unwrap();
        let slot1 = match decisions[0] {
            SlotDecision::Hit(s) => s,
            SlotDecision::PrefetchPending(s) => {
                assert!(eng_direct.await_pending_slot(&storage, s, payload_bytes));
                s
            }
            other => panic!("expected Hit/PrefetchPending for expert 1, got {other:?}"),
        };
        let slot2 = match decisions[1] {
            SlotDecision::Miss(s) => s,
            other => panic!("expected Miss for expert 2, got {other:?}"),
        };

        // Execute demand miss for expert 2 via the single big-core direct I/O thread
        let miss_jobs = [MissJob {
            dst_addr: storage[slot2].ptr as usize,
            slot_stride,
            src: MissSrc::AegonDirect {
                file: df_direct.clone(),
                offset: (2 * padded_len) as u64,
                payload_len: payload_bytes,
                padded_len,
            },
        }];
        run_miss_jobs_dio(&miss_jobs, &en, slot_stride, eng_direct.direct_pool()).unwrap();

        let got1 = unsafe { std::slice::from_raw_parts(storage[slot1].ptr, slot_stride) };
        let got2 = unsafe { std::slice::from_raw_parts(storage[slot2].ptr, slot_stride) };
        assert_eq!(&got1[..payload_bytes], &file_bytes[padded_len..padded_len + payload_bytes]);
        assert!(got1[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));
        assert_eq!(&got2[..payload_bytes], &file_bytes[2 * padded_len..2 * padded_len + payload_bytes]);
        assert!(got2[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));
        assert_eq!(df_direct.stats().direct_reads, 2);
        assert_eq!(df_direct.stats().bounce_reads, 0);

        // (b) Forced bounce fallback (simulate EFAULT = 14 as if rpcmem refused get_user_pages)
        unsafe { std::ptr::write_bytes(slab_ptr, 0xBB, n_slots * slot_stride) };
        let df_bounce = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
        df_bounce.set_simulate_direct_errno(14);
        let mut eng_bounce = HexagonCacheEngine::new_with_direct(
            2,
            n_experts,
            2,
            n_slots,
            slot_stride,
            2,
            Some(df_bounce.clone()),
        );
        let miss_b = [MissJob {
            dst_addr: storage[0].ptr as usize,
            slot_stride,
            src: MissSrc::AegonDirect {
                file: df_bounce.clone(),
                offset: (2 * padded_len) as u64,
                payload_len: payload_bytes,
                padded_len,
            },
        }];
        run_miss_jobs_dio(&miss_b, &en, slot_stride, eng_bounce.direct_pool()).unwrap();
        assert!(df_bounce.is_using_bounce());
        assert_eq!(df_bounce.stats().bounce_reads, 1);
        let got_b = unsafe { std::slice::from_raw_parts(storage[0].ptr, slot_stride) };
        assert_eq!(&got_b[..payload_bytes], &file_bytes[2 * padded_len..2 * padded_len + payload_bytes]);
        assert!(got_b[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));

        eng_direct.drain_prefetches();
        eng_bounce.drain_prefetches();
        drop(eng_direct);
        drop(eng_bounce);
        unsafe { dealloc(slab_ptr, slab_layout) };
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn hexagon_cache_engine_t2_demote_promote_and_trim_byte_identical() {
        use aegon_core::moe_prefetch::DirectIoMode;
        use aegon_core::moe_ram_tier::RamTierConfig;
        use std::alloc::{Layout, alloc, dealloc};
        use std::io::Write;

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp_hvx_dio_tests");
        let _ = std::fs::create_dir_all(&dir);
        let tmp_path = dir.join(format!("hvx_t2_test_{}.bin", std::process::id()));

        let padded_len = 8192usize;
        let payload_bytes = 6000usize;
        let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
        let n_experts = 6usize;
        let n_slots = 2usize; // tiny T1 so every miss forces an eviction into T2!

        let mut file_bytes = vec![0u8; n_experts * padded_len];
        for e in 0..n_experts {
            for i in 0..payload_bytes {
                file_bytes[e * padded_len + i] =
                    (((e + 5).wrapping_mul(89) ^ i.wrapping_mul(17) ^ (i >> 4)) & 0xFF) as u8;
            }
        }
        {
            let mut f = std::fs::File::create(&tmp_path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.flush().unwrap();
        }

        let slab_layout = Layout::from_size_align(n_slots * slot_stride, 4096).unwrap();
        let slab_ptr = unsafe { alloc(slab_layout) };
        assert!(!slab_ptr.is_null());
        unsafe { std::ptr::write_bytes(slab_ptr, 0xCC, n_slots * slot_stride) };
        let storage: Vec<ExpertSlotStorage> = (0..n_slots)
            .map(|i| {
                let off = i * slot_stride;
                ExpertSlotStorage {
                    slab_idx: 0,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab_ptr.add(off) },
                    dsp_va: 0x3100_0000 + off as u32,
                }
            })
            .collect();

        let en = ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: true,
            is_aegon_3d: false,
            aegon_homo_dtype: Some(ExpertDType::Q2G64),
            aegon_mixed_dtypes: None,
            exp_fmt: 3,
            down_fmt: 3,
            hs: 0,
            inter: 0,
            exps_had_log2: 0,
            gate: String::new(),
            up: String::new(),
            down: String::new(),
            gate_bytes: 2000,
            up_bytes: 2000,
            down_bytes: 2000,
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
        };

        let df = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
        let mut t2_cfg = RamTierConfig::new(2, n_experts, padded_len, (8 * padded_len) as u64);
        t2_cfg.chunk_bytes = 4 * padded_len;
        t2_cfg.reserve_bytes = 0;
        t2_cfg.register_global = false;
        let t2 = MoeRamTier::new(t2_cfg);

        let mut eng = HexagonCacheEngine::new_with_tiers(
            2,
            n_experts,
            2,
            n_slots,
            slot_stride,
            1,
            Some(df.clone()),
            Some(Arc::clone(&t2)),
            vec![payload_bytes; 2],
        );

        let load_pair = |eng: &mut HexagonCacheEngine, pair: [u32; 2]| {
            let mut decs = [SlotDecision::Hit(0); 2];
            eng.plan_single_with_retry(&storage, 0, &pair, &mut decs).unwrap();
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
                eng.resolve_misses_against_t2(&storage, 0, payload_bytes, &misses, evs, &mut filled);
            }
            let mut jobs = Vec::new();
            for (i, d) in decs.iter().enumerate() {
                if let SlotDecision::Miss(slot) = *d
                    && !filled[i]
                {
                    jobs.push(MissJob {
                        dst_addr: storage[slot].ptr as usize,
                        slot_stride,
                        src: MissSrc::AegonDirect {
                            file: df.clone(),
                            offset: (pair[i] as usize * padded_len) as u64,
                            payload_len: payload_bytes,
                            padded_len,
                        },
                    });
                }
            }
            run_miss_jobs_dio(&jobs, &en, slot_stride, eng.direct_pool()).unwrap();
            for (i, d) in decs.iter().enumerate() {
                let slot = d.slot();
                let got = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
                let eid = pair[i] as usize;
                assert_eq!(&got[..payload_bytes], &file_bytes[eid * padded_len..eid * padded_len + payload_bytes]);
                assert!(got[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));
            }
            // No duplicates between T1 and T2!
            for s in 0..n_slots {
                if let Some(k) = eng.cache.slot_key(s) {
                    assert!(!t2.contains(k), "duplicate key {k:?} in T1 and T2");
                }
            }
        };

        // Step 1: cold load [0, 1] from flash (2 direct reads)
        load_pair(&mut eng, [0, 1]);
        assert_eq!(df.stats().direct_reads, 2);
        assert_eq!(t2.stats().demotions, 0);

        // Step 2: load [2, 3] -> evicts [0, 1] into T2, reads [2, 3] from flash (total 4 direct reads)
        load_pair(&mut eng, [2, 3]);
        assert_eq!(df.stats().direct_reads, 4);
        assert!(t2.contains(ExpertKey::new(0, 0)));
        assert!(t2.contains(ExpertKey::new(0, 1)));

        // Step 3: reload [0, 1] -> MUST hit T2 (0 additional direct reads!) and demote [2, 3] to T2!
        load_pair(&mut eng, [0, 1]);
        assert_eq!(df.stats().direct_reads, 4, "T2 hit must skip flash completely");
        assert_eq!(t2.stats().hits, 2);
        assert!(t2.contains(ExpertKey::new(0, 2)));
        assert!(t2.contains(ExpertKey::new(0, 3)));
        assert!(!t2.contains(ExpertKey::new(0, 0)));
        assert!(!t2.contains(ExpertKey::new(0, 1)));

        // Trim frees all T2 chunks
        assert!(t2.trim_all() > 0);
        assert_eq!(t2.chunks_resident(), 0);

        eng.drain_prefetches();
        drop(eng);
        unsafe { dealloc(slab_ptr, slab_layout) };
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn hexagon_cache_engine_les_hygiene_protect_gate_and_warmup() {
        use aegon_core::moe_prefetch::{DirectIoMode, PrefetchGate, PrefetchGateConfig};
        use aegon_core::moe_ram_tier::RamTierConfig;
        use std::alloc::{Layout, alloc, dealloc};
        use std::io::Write;

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp_hvx_dio_tests");
        let _ = std::fs::create_dir_all(&dir);
        let tmp_path = dir.join(format!("hvx_les_test_{}.bin", std::process::id()));

        let padded_len = 8192usize;
        let payload_bytes = 6000usize;
        let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
        let n_layers = 4usize;
        let n_experts = 16usize;
        let n_slots = 12usize;

        let mut file_bytes = vec![0u8; n_layers * n_experts * padded_len];
        for l in 0..n_layers {
            for e in 0..n_experts {
                let base = (l * n_experts + e) * padded_len;
                for i in 0..payload_bytes {
                    file_bytes[base + i] =
                        (((l + 1) * 31 + (e + 3) * 71) ^ (i * 13)) as u8;
                }
            }
        }
        {
            let mut f = std::fs::File::create(&tmp_path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.flush().unwrap();
        }

        let slab_layout = Layout::from_size_align(n_slots * slot_stride, 4096).unwrap();
        let slab_ptr = unsafe { alloc(slab_layout) };
        assert!(!slab_ptr.is_null());
        unsafe { std::ptr::write_bytes(slab_ptr, 0xCC, n_slots * slot_stride) };
        let storage: Vec<ExpertSlotStorage> = (0..n_slots)
            .map(|i| {
                let off = i * slot_stride;
                ExpertSlotStorage {
                    slab_idx: 0,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab_ptr.add(off) },
                    dsp_va: 0x3200_0000 + off as u32,
                }
            })
            .collect();

        let df = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
        let mut t2_cfg = RamTierConfig::new(n_layers, n_experts, padded_len, (16 * padded_len) as u64);
        t2_cfg.chunk_bytes = 8 * padded_len;
        t2_cfg.reserve_bytes = 0;
        t2_cfg.register_global = false;
        let t2 = MoeRamTier::new(t2_cfg);

        let mut eng = HexagonCacheEngine::new_with_tiers(
            n_layers,
            n_experts,
            2,
            n_slots,
            slot_stride,
            1,
            Some(df.clone()),
            Some(Arc::clone(&t2)),
            vec![payload_bytes; n_layers],
        );
        eng.gate = PrefetchGate::new(PrefetchGateConfig {
            enabled: true,
            min_expected_prob: 0.10,
            max_per_layer: 2,
            warmup_max_total: 4,
            warmup_max_per_layer: 2,
        });
        eng.gate.record_window_us(5000.0);

        // Seed expert (1, 5) into T2 (not T1) so we verify T2 hits are protected with 0 flash I/O.
        let base_1_5 = (n_experts + 5) * padded_len;
        assert!(t2.demote(
            ExpertKey::new(1, 5),
            &file_bytes[base_1_5..base_1_5 + payload_bytes],
            4,
        ));

        // Submit gated prefetches for layer 1:
        // - eid 5 (p=0.35): in T2 -> protected in T2, 0 flash reads!
        // - eid 1 (p=0.30): flash submitted (#1)
        // - eid 2 (p=0.20): flash submitted (#2, hits max_per_layer=2)
        // - eid 3 (p=0.15): gated out by max_per_layer=2
        // - eid 4 (p=0.02): gated out by min_expected_prob=0.10
        let issued = eng.submit_prefetches_gated(
            &storage,
            1,
            &[(5, 0.35), (1, 0.30), (2, 0.20), (3, 0.15), (4, 0.02)],
            ExpertStripeSpec::default(),
            true,
            |eid| {
                Some((
                    PrefetchSrc::DirectRead {
                        file: df.clone(),
                        offset: ((n_experts + eid as usize) * padded_len) as u64,
                        payload_len: payload_bytes,
                        padded_len,
                    },
                    payload_bytes,
                ))
            },
        );
        assert_eq!(issued, 2);
        assert_eq!(eng.les_stats.resident_protected, 1);
        assert!(t2.is_pred_protected(ExpertKey::new(1, 5)));
        assert_eq!(eng.les_stats.gated_out, 2);

        // Wait for the 2 flash prefetches to finish (not drain_all, which cancels queued jobs),
        // then reap them into Ready and verify both are resident and protected.
        let pf_slots: Vec<usize> = eng.inflight_slots.iter().map(|&(s, _, _, _, _)| s).collect();
        for s in pf_slots {
            assert_eq!(eng.prefetch_pool.wait_slot(s), PrefetchOutcome::Ready);
        }
        eng.reap_completed_prefetches(&storage);
        assert!(eng.cache.peek(1, 1).is_some());
        assert!(eng.cache.peek(1, 2).is_some());

        // Plan layer 1 picking [1, 7] -> consumes (1, 1) and retires layer 1's remaining protections!
        let mut decs = [SlotDecision::Hit(0); 2];
        eng.plan_single_with_retry(&storage, 1, &[1, 7], &mut decs)
            .unwrap();
        assert!(matches!(decs[0], SlotDecision::Hit(_)));
        assert!(!t2.is_pred_protected(ExpertKey::new(1, 5)));
        assert_eq!(eng.cache.pred_protected_count(), 0);

        // Run post-prefill warm-up across layers 0..3.
        let warmup_preds = vec![
            vec![(0, 0.40), (1, 0.25), (2, 0.01)], // layer 0: 0 & 1 pass (2)
            vec![(1, 0.50), (3, 0.30), (4, 0.20)], // layer 1: 1 already in T1 (protected), 3 & 4 pass (2 -> total 4)
            vec![(9, 0.45)],                        // layer 2: capped by warmup_max_total=4
        ];
        let warm_sub = eng.submit_warmup_prefetches(&storage, &warmup_preds, |l, eid| {
            Some((
                PrefetchSrc::DirectRead {
                    file: df.clone(),
                    offset: ((l * n_experts + eid as usize) * padded_len) as u64,
                    payload_len: payload_bytes,
                    padded_len,
                },
                payload_bytes,
                ExpertStripeSpec::default(),
            ))
        });
        assert_eq!(warm_sub, 4);
        assert_eq!(eng.les_stats.warmup_submitted, 4);
        assert!(eng.cache.pred_protected_count() > 0);

        eng.drain_prefetches();
        drop(eng);
        unsafe { dealloc(slab_ptr, slab_layout) };
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn dsp_va_reserve_prevents_smaller_trunk_method10_exhaustion_and_minimizes_nonspec_loss() {
        /// Contiguous-free-list simulator of Qualcomm's 32-bit CDSP SMMU VA window.
        /// Mirrors real `remote_mem_map` / `remote_mem_unmap`: allocations require a single
        /// contiguous free VA range; unmapping coalesces adjacent free spans.
        struct FakeDspVaWindow {
            free: Vec<(u64, u64)>, // sorted, non-overlapping [start, end)
            live_regions: usize,
        }

        impl FakeDspVaWindow {
            fn new(total_bytes: u64) -> Self {
                Self {
                    free: vec![(0x1000_0000, 0x1000_0000 + total_bytes)],
                    live_regions: 0,
                }
            }

            fn alloc_contiguous(&mut self, bytes: u64) -> Result<(u64, u64), String> {
                let len = align_up(bytes, 4096);
                for i in 0..self.free.len() {
                    let (s, e) = self.free[i];
                    if e - s >= len {
                        let addr = s;
                        if e - s == len {
                            self.free.remove(i);
                        } else {
                            self.free[i].0 = s + len;
                        }
                        self.live_regions += 1;
                        return Ok((addr, len));
                    }
                }
                Err(format!(
                    "simulated CDSP VA exhausted (want {len} B, max contiguous free {} B)",
                    self.max_contiguous_free()
                ))
            }

            fn free_region(&mut self, span: (u64, u64)) {
                let (s, len) = span;
                let e = s + len;
                self.live_regions -= 1;
                self.free.push((s, e));
                self.free.sort_unstable_by_key(|r| r.0);
                let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.free.len());
                for r in self.free.drain(..) {
                    if let Some(last) = merged.last_mut()
                        && last.1 == r.0
                    {
                        last.1 = r.1;
                        continue;
                    }
                    merged.push(r);
                }
                self.free = merged;
            }

            fn max_contiguous_free(&self) -> u64 {
                self.free.iter().map(|&(s, e)| e - s).max().unwrap_or(0)
            }

            fn total_free(&self) -> u64 {
                self.free.iter().map(|&(s, e)| e - s).sum()
            }
        }

        impl DspSlabMapper for FakeDspVaWindow {
            type Handle = (u64, u64);

            fn map_region(
                &mut self,
                bytes: usize,
                _sync_for_cache: bool,
            ) -> Result<Self::Handle, String> {
                self.alloc_contiguous(bytes as u64)
            }

            fn unmap_region(&mut self, handle: Self::Handle) {
                self.free_region(handle);
            }
        }

        const MIB: u64 = 1024 * 1024;
        let cfg = sample_qwen4_35b_cfg();
        let slot_stride = align_up((ExpertDType::Q3G32.record_bytes(cfg.hidden_size, cfg.moe_intermediate_size) + 128) as u64, 4096) as usize;
        assert_eq!(slot_stride, 1_380_352);
        let slots_per_slab = EXPERT_CACHE_SLAB_BYTES / slot_stride; // 194 slots (~255.3 MiB)
        let slab_bytes = (slots_per_slab * slot_stride) as u64;
        let target_slots = 11 * slots_per_slab; // pinned RAM budget allows ~2.8 GiB (> VA window)
        let fallback_slots = 32usize;

        let spec_reserve = compute_dsp_dynamic_va_reserve_with(&cfg, true, None);
        let nonspec_reserve = compute_dsp_dynamic_va_reserve_with(&cfg, false, None);
        assert_eq!(spec_reserve, 64 * MIB as usize);
        assert_eq!(nonspec_reserve, 16 * MIB as usize);
        assert!(nonspec_reserve < spec_reserve);
        assert_eq!(
            compute_dsp_dynamic_va_reserve_with(&cfg, true, Some(96)),
            96 * MIB as usize
        );

        // Method 10 dynamic buffers: verify_logits_batch (4 * 248320 * 4 = 3.79 MiB) + verify_mixed_b (32 KiB)
        let method10_logits_bytes = (MAX_VERIFY_BATCH * cfg.vocab_size * 4) as u64;
        let method10_mixed_bytes = (MAX_VERIFY_BATCH * cfg.hidden_size * 4) as u64;
        let step_link_bytes = align_up(size_of::<StepLinkMem>() as u64, 4096);
        let state_bytes = 100 * MIB;
        let snap_bytes = 180 * MIB;

        // Realistic S24 Ultra 32-bit CDSP SMMU VA window tuned to the exact failure edge:
        // - Baseline trunk (1286 MiB) + state + snap + step_link leaves ~2150 MiB -> fits 8 slabs (~2042 MiB), >100 MiB left.
        // - Stage 1/3 smaller trunk (1136 MiB, 150 MiB smaller) + state + snap + step_link leaves 9*slab + 2 MiB
        //   -> greedy (0 reserve) fits a 9th 255.3 MiB slab, leaving ONLY 2 MiB (< 3.79 MiB Method 10 logits)!
        let smaller_trunk_bytes = 1136 * MIB;
        let baseline_trunk_bytes = 1286 * MIB;
        let va_window = smaller_trunk_bytes + state_bytes + snap_bytes + step_link_bytes + 9 * slab_bytes + 2 * MIB;

        // 1. Reproduce the S24 Ultra bug when va_reserve == 0 on the smaller Stage 1/3 trunk:
        {
            let mut va = FakeDspVaWindow::new(va_window);
            let _trunk = va.alloc_contiguous(smaller_trunk_bytes).unwrap();
            let _state = va.alloc_contiguous(state_bytes).unwrap();
            let _snap = va.alloc_contiguous(snap_bytes).unwrap();
            let _link = va.alloc_contiguous(step_link_bytes).unwrap();
            let slabs = allocate_slabs_with_va_reserve(
                &mut va,
                target_slots,
                slots_per_slab,
                slot_stride,
                fallback_slots,
                0,
            )
            .unwrap();
            let slots: usize = slabs.iter().map(|&(_, n)| n).sum();
            assert_eq!(slots, 9 * slots_per_slab, "greedy 0-reserve eats the 9th slab");
            assert!(
                va.max_contiguous_free() < method10_logits_bytes,
                "expected < Method 10 logits free without reserve, got {}",
                va.max_contiguous_free()
            );
            assert!(
                va.alloc_contiguous(method10_logits_bytes).is_err(),
                "Method 10 verify_logits_batch must fail without VA reserve"
            );
        }

        // 2. With our fix (spec_reserve = 64 MiB), the smaller Stage 1/3 trunk leaves >= 64 MiB
        //    contiguous VA free AND reclaims partial slab VA via step-down!
        let spec_slots_smaller_trunk = {
            let mut va = FakeDspVaWindow::new(va_window);
            let _trunk = va.alloc_contiguous(smaller_trunk_bytes).unwrap();
            let _state = va.alloc_contiguous(state_bytes).unwrap();
            let _snap = va.alloc_contiguous(snap_bytes).unwrap();
            let _link = va.alloc_contiguous(step_link_bytes).unwrap();
            let slabs = allocate_slabs_with_va_reserve(
                &mut va,
                target_slots,
                slots_per_slab,
                slot_stride,
                fallback_slots,
                spec_reserve,
            )
            .unwrap();
            let slots: usize = slabs.iter().map(|&(_, n)| n).sum();
            assert!(
                va.max_contiguous_free() >= spec_reserve as u64,
                "must leave >= {} B contiguous VA free, got {} B",
                spec_reserve,
                va.max_contiguous_free()
            );
            // Step-down should reclaim most of the 9th slab (> 8.5 slabs instead of dropping to 8.0)!
            assert!(
                slots > 8 * slots_per_slab + slots_per_slab / 2,
                "step-down should reclaim > half a slab above reserve; got {slots} vs 8 slabs = {}",
                8 * slots_per_slab
            );
            // Simulated Method 10 dynamic mapping (verify_logits_batch + verify_mixed_b) succeeds!
            let m10_logits = va.alloc_contiguous(method10_logits_bytes).unwrap();
            let m10_mixed = va.alloc_contiguous(method10_mixed_bytes).unwrap();
            va.free_region(m10_mixed);
            va.free_region(m10_logits);
            slots
        };

        // 3. Baseline larger trunk ALSO leaves >= 64 MiB free cleanly!
        {
            let mut va = FakeDspVaWindow::new(va_window);
            let _trunk = va.alloc_contiguous(baseline_trunk_bytes).unwrap();
            let _state = va.alloc_contiguous(state_bytes).unwrap();
            let _snap = va.alloc_contiguous(snap_bytes).unwrap();
            let _link = va.alloc_contiguous(step_link_bytes).unwrap();
            let slabs = allocate_slabs_with_va_reserve(
                &mut va,
                target_slots,
                slots_per_slab,
                slot_stride,
                fallback_slots,
                spec_reserve,
            )
            .unwrap();
            assert!(!slabs.is_empty());
            assert!(va.max_contiguous_free() >= spec_reserve as u64);
        }

        // 4. Decode WITHOUT speculation (AEGON_SPECULATIVE=0, no snap_ptr): uses only 16 MiB
        //    non-spec reserve, losing at most ~12 slots (vs 64 MiB spec reserve) while keeping
        //    >= 16 MiB contiguous VA free for Method 3 single-token logits + Method 16 prefill!
        {
            // Compare with the EXACT same pre-cache remaining VA to verify non-spec loses less cache
            // purely from the smaller reserve (16 MiB vs 64 MiB), AND also without snap_ptr.
            let mut va_same = FakeDspVaWindow::new(va_window);
            let _trunk = va_same.alloc_contiguous(smaller_trunk_bytes).unwrap();
            let _state = va_same.alloc_contiguous(state_bytes).unwrap();
            let _snap = va_same.alloc_contiguous(snap_bytes).unwrap();
            let _link = va_same.alloc_contiguous(step_link_bytes).unwrap();
            let slabs_nonspec = allocate_slabs_with_va_reserve(
                &mut va_same,
                target_slots,
                slots_per_slab,
                slot_stride,
                fallback_slots,
                nonspec_reserve,
            )
            .unwrap();
            let nonspec_slots: usize = slabs_nonspec.iter().map(|&(_, n)| n).sum();
            assert!(
                nonspec_slots > spec_slots_smaller_trunk,
                "non-speculative mode ({nonspec_slots} slots) must retain more cache than speculative ({spec_slots_smaller_trunk} slots)"
            );
            assert!(
                va_same.max_contiguous_free() >= nonspec_reserve as u64,
                "non-spec must still keep >= 16 MiB free, got {}",
                va_same.max_contiguous_free()
            );
            // Total cache loss vs greedy 9-slab upper bound is bounded by reserve + MIN_STEP_SLOTS.
            let max_allowed_loss_slots = (nonspec_reserve / slot_stride) + 16;
            assert!(
                9 * slots_per_slab - nonspec_slots <= max_allowed_loss_slots,
                "non-spec lost too many slots: {} > {max_allowed_loss_slots}",
                9 * slots_per_slab - nonspec_slots
            );
        }

        // 5. Tight VA fallback still preserves the full reserve!
        {
            let tight_window = (fallback_slots * slot_stride) as u64 + spec_reserve as u64 + 4 * MIB;
            let mut va = FakeDspVaWindow::new(tight_window);
            let slabs = allocate_slabs_with_va_reserve(
                &mut va,
                target_slots,
                slots_per_slab,
                slot_stride,
                fallback_slots,
                spec_reserve,
            )
            .unwrap();
            let slots: usize = slabs.iter().map(|&(_, n)| n).sum();
            assert!(slots >= fallback_slots);
            assert!(va.total_free() >= spec_reserve as u64);
            assert!(va.max_contiguous_free() >= spec_reserve as u64);
        }

        // 6. Two-pool VA reserve (Q2_G64 + Q3_G32): preserves >= 64 MiB spec / >= 16 MiB non-spec
        //    contiguous VA, steps down cleanly, delivers significantly more total slots than the
        //    single 1.32 MiB pool in the exact same VA window, and keeps both pools >= floor!
        let s_q2 = HexagonExpertCache::slot_stride_for(
            ExpertDType::Q2G64.record_bytes(cfg.hidden_size, cfg.moe_intermediate_size),
        );
        let s_q3 = slot_stride;
        let tp_info = TwoPoolClassInfo {
            slot_strides: [s_q2, s_q3],
            total_experts: [8192, 2048],
            max_layer_experts: [256, 256],
        };
        let tp_budget = (target_slots * s_q3) as usize;
        let tp_plan = plan_two_pool_budget(
            tp_info,
            tp_budget,
            EXPERT_CACHE_SLAB_BYTES,
            cfg.num_experts_per_tok,
            MAX_VERIFY_BATCH,
            None,
        )
        .unwrap();
        let tp_spec_total_slots = {
            let mut va = FakeDspVaWindow::new(va_window);
            let _trunk = va.alloc_contiguous(smaller_trunk_bytes).unwrap();
            let _state = va.alloc_contiguous(state_bytes).unwrap();
            let _snap = va.alloc_contiguous(snap_bytes).unwrap();
            let _link = va.alloc_contiguous(step_link_bytes).unwrap();
            let [s0, s1] = allocate_two_pool_slabs_with_va_reserve(
                &mut va,
                tp_plan,
                [8, 8],
                spec_reserve,
            )
            .unwrap();
            let n0: usize = s0.iter().map(|&(_, n)| n).sum();
            let n1: usize = s1.iter().map(|&(_, n)| n).sum();
            assert!(n0 >= tp_plan.floor_slots[0] && n1 >= tp_plan.floor_slots[1]);
            assert!(
                n0 + n1 > spec_slots_smaller_trunk + 400,
                "two-pool ({n0}+{n1}={}) should fit >> single-pool ({spec_slots_smaller_trunk}) in the same VA window",
                n0 + n1
            );
            assert!(
                va.max_contiguous_free() >= spec_reserve as u64,
                "two-pool must leave >= 64 MiB contiguous VA free, got {}",
                va.max_contiguous_free()
            );
            // Method 10 dynamic buffers map cleanly above two-pool slabs!
            let m10_logits = va.alloc_contiguous(method10_logits_bytes).unwrap();
            let m10_mixed = va.alloc_contiguous(method10_mixed_bytes).unwrap();
            va.free_region(m10_mixed);
            va.free_region(m10_logits);
            n0 + n1
        };
        // Non-speculative 16 MiB reserve keeps more two-pool slots than 64 MiB spec reserve.
        {
            let mut va = FakeDspVaWindow::new(va_window);
            let _trunk = va.alloc_contiguous(smaller_trunk_bytes).unwrap();
            let _state = va.alloc_contiguous(state_bytes).unwrap();
            let _snap = va.alloc_contiguous(snap_bytes).unwrap();
            let _link = va.alloc_contiguous(step_link_bytes).unwrap();
            let [s0, s1] = allocate_two_pool_slabs_with_va_reserve(
                &mut va,
                tp_plan,
                [8, 8],
                nonspec_reserve,
            )
            .unwrap();
            let tot: usize = s0.iter().map(|&(_, n)| n).sum::<usize>()
                + s1.iter().map(|&(_, n)| n).sum::<usize>();
            assert!(tot > tp_spec_total_slots);
            assert!(va.max_contiguous_free() >= nonspec_reserve as u64);
        }
        // Tight VA fallback keeps BOTH pools >= hard floor while preserving >= 64 MiB reserve!
        {
            let tight_tp_window =
                (tp_plan.floor_slots[0] * s_q2 + tp_plan.floor_slots[1] * s_q3) as u64
                    + spec_reserve as u64
                    + 8 * MIB;
            let mut va = FakeDspVaWindow::new(tight_tp_window);
            let [s0, s1] = allocate_two_pool_slabs_with_va_reserve(
                &mut va,
                tp_plan,
                [8, 8],
                spec_reserve,
            )
            .unwrap();
            let n0: usize = s0.iter().map(|&(_, n)| n).sum();
            let n1: usize = s1.iter().map(|&(_, n)| n).sum();
            assert!(n0 >= tp_plan.floor_slots[0]);
            assert!(n1 >= tp_plan.floor_slots[1]);
            assert!(va.max_contiguous_free() >= spec_reserve as u64);
        }
    }

    #[test]
    fn qwen4_moe_config_and_layer_desc_validate_trunk_l2_scratch() {
        // Real Qwen4-35B-A3B config must pass.
        let base = sample_qwen4_35b_cfg();
        validate_qwen4_moe_hexagon_config(&base).unwrap();

        // Oversized q_dim (> 4096 overflows attn_out / conv_out).
        let mut bad_q = base.clone();
        bad_q.num_attention_heads = 32; // 32 * 256 = 8192 > 4096
        assert!(validate_qwen4_moe_hexagon_config(&bad_q).is_err());

        // Oversized kv_dim (> 2048 overflows k_buf / v_buf).
        let mut bad_kv = base.clone();
        bad_kv.num_key_value_heads = 16; // 16 * 256 = 4096 > 2048
        assert!(validate_qwen4_moe_hexagon_config(&bad_kv).is_err());

        // Oversized shared_expert_intermediate_size (> 2048 overflows shexp_gate / shexp_up).
        let mut bad_sh = base.clone();
        bad_sh.shared_expert_intermediate_size = 4096;
        assert!(validate_qwen4_moe_hexagon_config(&bad_sh).is_err());

        // Oversized router num_experts (> 1024 overflows router_logits).
        let mut bad_exp = base.clone();
        bad_exp.num_experts = 2048;
        assert!(validate_qwen4_moe_hexagon_config(&bad_exp).is_err());

        // Oversized DeltaNet beta_alpha (> 32 v-heads overflows beta_alpha[64]).
        let mut bad_vh = base.clone();
        bad_vh.ssm_num_v_heads = 64;
        assert!(validate_qwen4_moe_hexagon_config(&bad_vh).is_err());

        // Oversized DeltaNet qkv_dim + inner (> 12288 overflows qkv_gate_buf).
        let mut bad_qkv = base.clone();
        bad_qkv.ssm_num_k_heads = 32; // qk_dim=4096, qkv_dim=12288, +inner=16384
        assert!(validate_qwen4_moe_hexagon_config(&bad_qkv).is_err());

        // C3-02: hidden_size / q_dim with % 512 == 256 must be rejected.
        let mut bad_hs_256 = base.clone();
        bad_hs_256.hidden_size = 768;
        assert!(validate_qwen4_moe_hexagon_config(&bad_hs_256).is_err());

        // DSP-side qwen4_layer_desc_ok mirror matches real Qwen4-35B DeltaNet & FullAttn layers.
        let dn_desc = Qwen4LayerDesc {
            is_full_attn: 0,
            hidden_size: 2048,
            hc_count: 4,
            hc_lowrank: 256,
            ssm_num_k_heads: 16,
            ssm_num_v_heads: 32,
            ssm_state_size: 128,
            ssm_inner_size: 4096,
            num_experts: 256,
            top_k: 8,
            shexp_inter: 512,
            ..Qwen4LayerDesc::default()
        };
        assert!(dsp_layer_desc_ok(&dn_desc));

        let mut dn_bad_shexp = dn_desc;
        dn_bad_shexp.shexp_inter = 4096;
        assert!(!dsp_layer_desc_ok(&dn_bad_shexp));

        let fa_desc = Qwen4LayerDesc {
            is_full_attn: 1,
            hidden_size: 2048,
            hc_count: 4,
            hc_lowrank: 256,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            num_experts: 256,
            top_k: 8,
            shexp_inter: 512,
            ..Qwen4LayerDesc::default()
        };
        assert!(dsp_layer_desc_ok(&fa_desc));

        let mut fa_bad_q = fa_desc;
        fa_bad_q.num_heads = 32; // q_dim = 8192 > 4096
        assert!(!dsp_layer_desc_ok(&fa_bad_q));

        let mut fa_bad_kv = fa_desc;
        fa_bad_kv.num_kv_heads = 16; // kv_dim = 4096 > 2048
        assert!(!dsp_layer_desc_ok(&fa_bad_kv));
    }

    #[test]
    fn dsp_step_desc_ok_enforces_exact_per_mode_limits_and_accepts_shipped_packs() {
        let base_step = |mode: u32, hs: u32, inter: u32, down_mode: u32| Qwen4MoeStepDesc {
            top_k: 8,
            hs,
            hc: 4,
            inter,
            gate_is_q4k: mode,
            up_is_q4k: 0,
            down_is_q4k: down_mode,
            total_top_k: 8,
            ..Qwen4MoeStepDesc::default()
        };

        // Real shipped Qwen4-35B mixed Q2_G64/Q3_G32 (mode 5, hs=2048, inter=512).
        let mut q4_mixed = base_step(5, 2048, 512, 0);
        // Pack alternating Q2_G64 (0) and Q3_G32 (2) across 8 items.
        let mut packed = 0u32;
        for k in 0..8u32 {
            let dt = if k % 2 == 0 { 0u32 } else { 2u32 };
            packed |= dt << (k * 2);
        }
        q4_mixed.up_is_q4k = packed;
        assert!(dsp_step_desc_ok(&q4_mixed));
        // Real homogeneous Qwen4-35B modes 0, 1, 2, 3, 4 (hs=2048, inter=512).
        for mode in 0..=4u32 {
            assert!(dsp_step_desc_ok(&base_step(mode, 2048, 512, 0)), "mode {mode} failed");
        }
        // MiniCPM5-15B striped Q4/Q3 (hs=2048, inter=512, hc=1).
        assert!(dsp_step_desc_ok(&base_step(6, 2048, 512, 6)));
        assert!(dsp_step_desc_ok(&base_step(7, 2048, 512, 7)));
        // LFM2.5-8B striped Q4 (inter=1792) and mixed Q3-in / Q4-down (inter=1792).
        assert!(dsp_step_desc_ok(&base_step(6, 2048, 1792, 6)));
        assert!(dsp_step_desc_ok(&base_step(7, 2048, 1792, 6)));

        // Reject unknown gate_is_q4k > 7.
        assert!(!dsp_step_desc_ok(&base_step(8, 2048, 512, 0)));
        assert!(!dsp_step_desc_ok(&base_step(99, 2048, 512, 0)));

        // Modes 0/1: inter_buf[512] -> reject inter > 512 or non-256 aligned.
        assert!(!dsp_step_desc_ok(&base_step(0, 2048, 768, 0)));
        assert!(!dsp_step_desc_ok(&base_step(1, 2048, 1024, 0)));
        assert!(!dsp_step_desc_ok(&base_step(0, 128, 256, 0)));
        assert!(!dsp_step_desc_ok(&base_step(1, 2048, 128, 0)));

        // Modes 2/3/4/5: in_q0..3[256] holds 1024 elems, requires 512 alignment.
        for mode in 2..=5u32 {
            assert!(dsp_step_desc_ok(&base_step(mode, 2048, 1024, 0)));
            assert!(!dsp_step_desc_ok(&base_step(mode, 2048, 1536, 0)));
            assert!(!dsp_step_desc_ok(&base_step(mode, 2048, 768, 0)));
            assert!(!dsp_step_desc_ok(&base_step(mode, 768, 512, 0)));
        }
        // Mode 5: reject packed dtype 3 (Q4_G32).
        let mut bad_mix = q4_mixed;
        bad_mix.up_is_q4k |= 3u32 << (3 * 2);
        assert!(!dsp_step_desc_ok(&bad_mix));

        // Mode 6/7 striped: reject bad alignments / invalid down_is_q4k / Q3-down with inter=1792.
        assert!(!dsp_step_desc_ok(&base_step(6, 128, 512, 6)));
        assert!(!dsp_step_desc_ok(&base_step(6, 2048, 128, 6)));
        assert!(!dsp_step_desc_ok(&base_step(6, 2048, 2304, 6)));
        assert!(!dsp_step_desc_ok(&base_step(6, 2048, 512, 8)));
        assert!(!dsp_step_desc_ok(&base_step(7, 768, 512, 7)));
        assert!(!dsp_step_desc_ok(&base_step(7, 2048, 1792, 7)));
        assert!(!dsp_step_desc_ok(&base_step(7, 2048, 1792, 0)));

        // has_next_layer must validate next_layer descriptor too.
        let mut with_bad_next = q4_mixed;
        with_bad_next.has_next_layer = 1;
        with_bad_next.next_layer = Qwen4LayerDesc::default(); // hs=0 -> invalid
        assert!(!dsp_step_desc_ok(&with_bad_next));
    }

    #[test]
    fn mixed_aegon_direct_and_aegon_miss_jobs_load_and_stripe_all_slots_and_warmup_stripes() {
        use aegon_core::moe_prefetch::DirectIoMode;
        use aegon_core::quant::{q3_g32_total_bytes, q4_g32_total_bytes};
        use std::alloc::{Layout, alloc, dealloc};
        use std::io::Write;

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp_hvx_dio_tests");
        let _ = std::fs::create_dir_all(&dir);
        let tmp_path = dir.join(format!("hvx_mixed_dio_stripe_{}.bin", std::process::id()));

        // Striped Q3-in / Q4-down expert (hs=512, inter=512) so striping visibly rearranges bytes.
        let hs = 512usize;
        let inter = 512usize;
        let gate_bytes = q3_g32_total_bytes(inter, hs);
        let up_bytes = q3_g32_total_bytes(inter, hs);
        let down_bytes = q4_g32_total_bytes(hs, inter);
        let payload_bytes = gate_bytes + up_bytes + down_bytes;
        let padded_len = align_up(payload_bytes as u64, 4096) as usize;
        let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
        let n_experts = 4usize;

        let mut file_bytes = vec![0u8; n_experts * padded_len];
        for e in 0..n_experts {
            for i in 0..payload_bytes {
                file_bytes[e * padded_len + i] =
                    (((e + 3).wrapping_mul(67) ^ i.wrapping_mul(29) ^ (i >> 5)) & 0xFF) as u8;
            }
        }
        {
            let mut f = std::fs::File::create(&tmp_path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.flush().unwrap();
        }

        let en = ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: false,
            is_aegon_3d: false,
            aegon_homo_dtype: None,
            aegon_mixed_dtypes: None,
            exp_fmt: EXP_FMT_Q3_STRIPE,
            down_fmt: EXP_FMT_Q4_STRIPE,
            hs,
            inter,
            exps_had_log2: 0,
            gate: String::new(),
            up: String::new(),
            down: String::new(),
            gate_bytes,
            up_bytes,
            down_bytes,
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
        };
        let stripe_spec = en.stripe_spec();
        assert_eq!(stripe_spec.exp_fmt, EXP_FMT_Q3_STRIPE);
        assert_eq!(stripe_spec.down_fmt, EXP_FMT_Q4_STRIPE);

        let expected_slot = |eid: usize| -> Vec<u8> {
            let mut buf = vec![0u8; payload_bytes];
            buf.copy_from_slice(&file_bytes[eid * padded_len..eid * padded_len + payload_bytes]);
            stripe_expert_slot_in_place(&mut buf, stripe_spec);
            buf
        };
        let exp0 = expected_slot(0);
        let exp1 = expected_slot(1);
        let exp2 = expected_slot(2);
        // Sanity check that striping actually transforms the payload.
        assert_ne!(&exp0[..], &file_bytes[..payload_bytes]);

        let slab_layout = Layout::from_size_align(n_experts * slot_stride, 4096).unwrap();
        let slab_ptr = unsafe { alloc(slab_layout) };
        assert!(!slab_ptr.is_null());
        let storage: Vec<ExpertSlotStorage> = (0..n_experts)
            .map(|i| {
                let off = i * slot_stride;
                ExpertSlotStorage {
                    slab_idx: 0,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab_ptr.add(off) },
                    dsp_va: 0x3800_0000 + off as u32,
                }
            })
            .collect();

        let df = DirectExpertFile::open(&tmp_path, DirectIoMode::Force).unwrap();
        let mut eng = HexagonCacheEngine::new_with_direct(
            1,
            n_experts,
            2,
            n_experts,
            slot_stride,
            2,
            Some(df.clone()),
        );
        let blob1 = &file_bytes[padded_len..padded_len + payload_bytes];

        let make_mixed = || {
            vec![
                MissJob {
                    dst_addr: storage[0].ptr as usize,
                    slot_stride,
                    src: MissSrc::AegonDirect {
                        file: df.clone(),
                        offset: 0,
                        payload_len: payload_bytes,
                        padded_len,
                    },
                },
                MissJob {
                    dst_addr: storage[1].ptr as usize,
                    slot_stride,
                    src: MissSrc::Aegon(blob1),
                },
                MissJob {
                    dst_addr: storage[2].ptr as usize,
                    slot_stride,
                    src: MissSrc::AegonDirect {
                        file: df.clone(),
                        offset: (2 * padded_len) as u64,
                        payload_len: payload_bytes,
                        padded_len,
                    },
                },
            ]
        };

        let verify_slots = |label: &str| {
            for (slot, expected) in [(0usize, &exp0), (1, &exp1), (2, &exp2)] {
                let got = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
                assert_eq!(&got[..payload_bytes], &expected[..], "{label}: slot {slot} payload mismatch");
                let tail_end = (payload_bytes + 128).min(slot_stride);
                assert!(
                    got[payload_bytes..tail_end].iter().all(|&b| b == 0),
                    "{label}: slot {slot} tail not zeroed"
                );
            }
        };

        // 1. run_miss_jobs_dio with mixed AegonDirect + Aegon
        unsafe { std::ptr::write_bytes(slab_ptr, 0xEE, n_experts * slot_stride) };
        let jobs = make_mixed();
        run_miss_jobs_dio(&jobs, &en, slot_stride, eng.direct_pool()).unwrap();
        verify_slots("run_miss_jobs_dio");

        // 2. run_miss_jobs_in_scope_dio with mixed AegonDirect + Aegon
        unsafe { std::ptr::write_bytes(slab_ptr, 0xDD, n_experts * slot_stride) };
        let jobs = make_mixed();
        std::thread::scope(|s| {
            run_miss_jobs_in_scope_dio(s, &jobs, &en, slot_stride, eng.direct_pool()).unwrap();
        });
        verify_slots("run_miss_jobs_in_scope_dio");

        // 3. run_miss_jobs_opt_dio with mixed AegonDirect + Aegon + None
        unsafe { std::ptr::write_bytes(slab_ptr, 0xCC, n_experts * slot_stride) };
        let mut jobs = make_mixed();
        let opt_jobs = vec![Some(jobs.remove(0)), None, Some(jobs.remove(0)), Some(jobs.remove(0))];
        run_miss_jobs_opt_dio(&opt_jobs, &en, slot_stride, eng.direct_pool()).unwrap();
        verify_slots("run_miss_jobs_opt_dio");

        // 4. run_miss_jobs_opt_in_scope_dio with mixed AegonDirect + Aegon + None
        unsafe { std::ptr::write_bytes(slab_ptr, 0xBB, n_experts * slot_stride) };
        let mut jobs = make_mixed();
        let opt_jobs = vec![Some(jobs.remove(0)), None, Some(jobs.remove(0)), Some(jobs.remove(0))];
        std::thread::scope(|s| {
            run_miss_jobs_opt_in_scope_dio(s, &opt_jobs, &en, slot_stride, eng.direct_pool())
                .unwrap();
        });
        verify_slots("run_miss_jobs_opt_in_scope_dio");

        // 5. Missing DirectIO pool with AegonDirect must error rather than silently skip.
        let jobs = make_mixed();
        assert!(run_miss_jobs_dio(&jobs, &en, slot_stride, None).is_err());

        // 6. submit_warmup_prefetches must apply the per-layer ExpertStripeSpec.
        unsafe { std::ptr::write_bytes(slab_ptr, 0xAA, n_experts * slot_stride) };
        let warmup_preds = vec![vec![(0u32, 0.90f32)]];
        let warm_sub = eng.submit_warmup_prefetches(&storage, &warmup_preds, |_l, eid| {
            Some((
                PrefetchSrc::DirectRead {
                    file: df.clone(),
                    offset: (eid as usize * padded_len) as u64,
                    payload_len: payload_bytes,
                    padded_len,
                },
                payload_bytes,
                en.stripe_spec(),
            ))
        });
        assert_eq!(warm_sub, 1);
        let warm_slot = eng.inflight_slots[0].0;
        assert_eq!(eng.prefetch_pool.wait_slot(warm_slot), PrefetchOutcome::Ready);
        eng.reap_completed_prefetches(&storage);
        let got_warm = unsafe { std::slice::from_raw_parts(storage[warm_slot].ptr, slot_stride) };
        assert_eq!(&got_warm[..payload_bytes], &exp0[..], "warmup slot must be striped");

        eng.drain_prefetches();
        drop(eng);
        unsafe { dealloc(slab_ptr, slab_layout) };
        let _ = std::fs::remove_file(&tmp_path);
    }

    struct TrackingStepLinkCounters {
        serve_calls: Arc<std::sync::atomic::AtomicUsize>,
        stop_count: Arc<std::sync::atomic::AtomicUsize>,
        in_flight: Arc<std::sync::atomic::AtomicBool>,
    }

    fn make_tracking_step_link_session(
        tag: &str,
    ) -> (
        crate::fastrpc::test_va_rpc::TestVaGuard,
        Qwen4MoeHexagonSession,
        TrackingStepLinkCounters,
        std::path::PathBuf,
    ) {
        use crate::fastrpc::test_va_rpc::TestVaGuard;
        use aegon_core::format::{AegonWriter, ArchId, DType};
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

        let va = TestVaGuard::new(64 * 1024 * 1024);
        let mut cfg = sample_qwen4_35b_cfg();
        cfg.num_hidden_layers = 4;
        cfg.recurrent_layers = vec![true, true, true, false];
        cfg.vocab_size = 64;
        cfg.hidden_size = 512;
        cfg.hc_count = 4;
        cfg.hc_lowrank = 64;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 64;
        cfg.rotary_dim = 64;
        cfg.ssm_num_k_heads = 2;
        cfg.ssm_num_v_heads = 4;
        cfg.ssm_state_size = 32;
        cfg.ssm_inner_size = 128;
        cfg.num_experts = 8;
        cfg.num_experts_per_tok = 4;
        cfg.moe_intermediate_size = 256;
        cfg.shared_expert_intermediate_size = 256;
        cfg.ple_layers = vec![1];
        cfg.ple_head_dim = 32;
        cfg.ple_head_offsets = vec![0; 16];
        cfg.ple_head_vocab_sizes = vec![64; 16];

        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;

        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_q4_steplink_{tag}_{}.aegon",
            std::process::id()
        ));
        {
            let cfg_json = cfg.to_json_bytes();
            let mut wr = AegonWriter::create(&tmp_path, ArchId::QwenMoE, &cfg_json, b"").unwrap();
            let down_bytes = vec![0u8; lr * hc_hs * 4];
            let up_bytes = vec![0u8; hc_hs * lr * 4];
            wr.add_tensor(
                "output_hc_down.weight",
                DType::F32,
                &[lr as u64, hc_hs as u64],
                &down_bytes,
            )
            .unwrap();
            wr.add_tensor(
                "output_hc_up.weight",
                DType::F32,
                &[hc_hs as u64, lr as u64],
                &up_bytes,
            )
            .unwrap();
            wr.finish().unwrap();
        }
        let weights = WeightSource::open(&tmp_path).unwrap();
        let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
        let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
        let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();

        let kv_cap = 32usize;
        let state_layout = Qwen4MoeHexStateLayout::from_config(&cfg, kv_cap);
        let state_total_bytes = state_layout.total_bytes;

        let model = Arc::new(Qwen4MoeHexagonModel {
            weights,
            cfg: cfg.clone(),
            tokenizer,
            rpc: Arc::clone(&va.rpc),
            dsp_handle: 1,
            vtcm_bytes: 0,
            dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, true),
            slabs: Vec::new(),
            layer_descs: vec![Qwen4LayerDesc::default(); cfg.num_hidden_layers],
            expert_names: Vec::new(),
            max_expert_bytes: 0,
            ple_weights: (0..cfg.num_hidden_layers).map(|_| None).collect(),
            output_hc_norm: vec![1.0f32; hc_hs],
            output_hc_down: "output_hc_down.weight".to_string(),
            output_hc_up: "output_hc_up.weight".to_string(),
            lm_head_name: "output.weight".to_string(),
            lm_head_ptr: std::ptr::null_mut(),
            lm_head_size: 0,
            lm_head_dsp_va: 0x2000_0000, // non-zero so compute_final_logits hits Method 3 path
            lm_head_sc_off: 0,
            kv_format: KvFormat::F16,
            state_layout,
            state_total_bytes,
            layer_snap_offs: Vec::new(),
            snap_step_stride: 0,
            restore_entries: Vec::new(),
            can_batch_method16: false,
            inv_freq: vec![1.0f32; cfg.rotary_dim / 2],
            mem_at_load: None,
        });

        let state_ptr = va.rpc.alloc_rpcmem(state_total_bytes).unwrap();
        unsafe { std::ptr::write_bytes(state_ptr, 0, state_total_bytes) };
        let state_fd = va.rpc.to_fd(state_ptr).unwrap();
        let state_dsp_va = va
            .rpc
            .map_static(state_fd, state_ptr as u64, state_total_bytes)
            .unwrap();

        let mem_size = size_of::<StepLinkMem>();
        let mem_ptr = va.rpc.alloc_rpcmem(mem_size).unwrap();
        unsafe { std::ptr::write_bytes(mem_ptr, 0, mem_size) };
        let mem_fd = va.rpc.to_fd(mem_ptr).unwrap();
        let mem_dsp_va = va.rpc.map_static(mem_fd, mem_ptr as u64, mem_size).unwrap();

        let serve_calls = Arc::new(AtomicUsize::new(0));
        let stop_count = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicBool::new(false));
        let sc_c = Arc::clone(&serve_calls);
        let st_c = Arc::clone(&stop_count);
        let if_c = Arc::clone(&in_flight);
        let mem_addr = mem_ptr as usize;
        let serve: crate::step_link::ServeFn = Box::new(move |[_va, mut last, _idle]| {
            sc_c.fetch_add(1, Ordering::SeqCst);
            if_c.store(true, Ordering::SeqCst);
            let m = mem_addr as *mut u8;
            loop {
                // SAFETY: mailbox is mapped for the lifetime of `StepLink`, which drops before
                // `step_link_mem` is freed in `Qwen4MoeHexagonSession::drop`.
                unsafe {
                    let cmd_seq = &*(m as *const AtomicU32);
                    let seq = cmd_seq.load(Ordering::Acquire);
                    if seq == last {
                        std::thread::yield_now();
                        continue;
                    }
                    let method = *(m as *const u32).add(1);
                    let done_seq = &*(m.add(1152) as *const AtomicU32);
                    let rc_ptr = m.add(1156) as *mut i32;
                    let stop = method == u32::MAX;
                    if stop {
                        *rc_ptr = 0;
                        st_c.fetch_add(1, Ordering::SeqCst);
                    } else {
                        *rc_ptr = if method == 9 || method == 14 || method == 15 {
                            0
                        } else {
                            -99
                        };
                    }
                    last = seq;
                    done_seq.store(seq, Ordering::Release);
                    if stop {
                        break;
                    }
                }
            }
            if_c.store(false, Ordering::SeqCst);
            Ok(())
        });

        let mut link = unsafe { StepLink::new(mem_ptr.cast(), mem_dsp_va as u32, serve) }.unwrap();
        link.pause().unwrap();

        let expert_cache = HexagonExpertCache {
            rpc: Arc::clone(&va.rpc),
            slabs: Vec::new(),
            storage: Vec::new(),
            two_pool: None,
            engine: HexagonCacheEngine::new(cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok, 0, 4096, 1),
            total_bytes: 0,
        };
        let dilation = cfg.ple_ngram_size;
        let state_len = (cfg.ple_conv_kernel - 1) * dilation;
        let ple_state = Some(PleState::new(cfg.ple_eos_token_id, state_len, dilation, hc_hs));

        let session = Qwen4MoeHexagonSession {
            max_ctx: kv_cap,
            pos: 0,
            pool: Arc::new(CpuPool::new(1)),
            state_ptr,
            state_size: state_total_bytes,
            state_dsp_va,
            snap_ptr: std::ptr::null_mut(),
            snap_size: 0,
            snap_dsp_va: 0,
            expert_cache,
            step_link: Some(link),
            step_link_mem: Some((mem_ptr, mem_dsp_va)),
            lookahead_enabled: false,
            lookahead_routers: Vec::new(),
            prefetch_top: usize::MAX,
            profile: false,
            prof_tokens: 0,
            logits_hash_enabled: false,
            logits_hash: LOGITS_HASH_INIT,
            logits_hash_steps: 0,
            verify_hashes_after: [0u64; 4],
            verify_hashes_len: 0,
            lookahead_hidden: vec![0.0f32; hs],
            lookahead_mixed_b: Vec::new(),
            lookahead_eids: Vec::new(),
            lookahead_scratch: Vec::new(),
            prefill_last_preds: vec![Vec::new(); cfg.num_hidden_layers],
            recording_prefill_preds: false,
            ple_state,
            verify_ple_snaps: PleVerifySnapshots::new(),
            verify_h_streams_b: Vec::new(),
            verify_aux_b: Vec::new(),
            verify_mixed_b: Vec::new(),
            verify_logits_batch: Vec::new(),
            last_verify_batch: 0,
            h_streams: vec![0.0f32; hc_hs],
            hc_norm_buf: vec![0.0f32; hc_hs],
            hc_down_act: vec![0.0f32; lr],
            hc_up_buf: vec![0.0f32; hc_hs],
            mixed_in: vec![0.0f32; hs],
            ple_query_n: vec![0.0f32; hc_hs],
            ple_gv: vec![0.0f32; hc_hs],
            ple_gv_n: vec![0.0f32; hc_hs],
            act_q: vec![0i8; hc_hs],
            act_sc: vec![0.0f32; hc_hs / 32],
            act_sum: vec![0i32; hc_hs / 32],
            aux_buf: [0.0f32; 128],
            logits: vec![0.0f32; cfg.vocab_size],
            logits_valid: false,
            model,
        };

        (
            va,
            session,
            TrackingStepLinkCounters {
                serve_calls,
                stop_count,
                in_flight,
            },
            tmp_path,
        )
    }

    fn arm_session_step_link(sess: &mut Qwen4MoeHexagonSession) {
        let link = sess.step_link.as_mut().expect("step_link must be present");
        link.post(9, &[0u8; STEP_BYTES], &[0.0f32; 128], &[], 0)
            .unwrap();
        let mut stats = [0u64; 4];
        link.wait(&mut stats, None, &mut []).unwrap();
        assert!(link.is_serving());
    }

    #[test]
    fn step_link_paused_before_method6_on_reset_export_and_import() {
        use std::sync::atomic::Ordering;

        let (_va, mut sess, ctr, tmp_path) = make_tracking_step_link_session("m6");
        // Init did 1 self-check serve call and 1 pause STOP.
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 1);
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 1);
        assert!(!ctr.in_flight.load(Ordering::SeqCst));

        // 1. reset() unconditionally pauses active StepLink before Method 6 and zeros state.
        arm_session_step_link(&mut sess);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 2);
        assert!(ctr.in_flight.load(Ordering::SeqCst));
        sess.pos = 5;
        unsafe { *sess.state_ptr = 0x7F };
        sess.reset();
        assert!(!ctr.in_flight.load(Ordering::SeqCst));
        assert!(!sess.step_link.as_ref().unwrap().is_serving());
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 2);
        assert_eq!(sess.pos, 0);
        assert_eq!(unsafe { *sess.state_ptr }, 0);

        // Populate patterned state + PLE + logits so export -> import roundtrip verifies exact preservation.
        sess.pos = 6;
        let state_slice = unsafe { std::slice::from_raw_parts_mut(sess.state_ptr, sess.state_size) };
        for (i, chunk) in state_slice.chunks_exact_mut(4).enumerate() {
            let v = ((i % 97) as f32 - 48.0) * 0.125;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        if let Some(ple) = sess.ple_state.as_mut() {
            ple.prev_tokens = [42, 99];
            for (i, v) in ple.conv_hist.iter_mut().enumerate() {
                *v = ((i % 31) as f32) * 0.25;
            }
            ple.ring_pos = 2;
        }
        for (i, l) in sess.logits.iter_mut().enumerate() {
            *l = (i as f32) * 0.5 - 8.0;
        }
        sess.logits_valid = true;

        // 2. export_state() unconditionally pauses active StepLink before Method 6 (0, 1).
        arm_session_step_link(&mut sess);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 3);
        assert!(ctr.in_flight.load(Ordering::SeqCst));
        let mut exported = HandoffState::default();
        sess.export_state(&mut exported).unwrap();
        assert!(!ctr.in_flight.load(Ordering::SeqCst));
        assert!(!sess.step_link.as_ref().unwrap().is_serving());
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);

        // Calling export_state() again while already paused must be a no-op on StepLink (no extra STOP).
        let mut exported_again = HandoffState::default();
        sess.export_state(&mut exported_again).unwrap();
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);
        assert_eq!(exported.pos, exported_again.pos);

        // 3. import_state() with pos == 0 unconditionally pauses active StepLink before Method 6 (1, 0).
        sess.reset(); // resets state & pos to 0 (already paused -> no extra STOP)
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 3);
        arm_session_step_link(&mut sess);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 4);
        assert!(ctr.in_flight.load(Ordering::SeqCst));
        sess.import_state(&exported).unwrap();
        assert!(!ctr.in_flight.load(Ordering::SeqCst));
        assert!(!sess.step_link.as_ref().unwrap().is_serving());
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 4);
        assert_eq!(sess.pos, exported.pos);

        // 4. import_state() with pos > 0 (hits drain_dsp_state + Method 6) also pauses active StepLink once.
        arm_session_step_link(&mut sess);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 5);
        assert!(ctr.in_flight.load(Ordering::SeqCst));
        sess.import_state(&exported).unwrap();
        assert!(!ctr.in_flight.load(Ordering::SeqCst));
        assert!(!sess.step_link.as_ref().unwrap().is_serving());
        assert_eq!(ctr.stop_count.load(Ordering::SeqCst), 5);

        // Re-exporting after import must yield bit-identical state and logits.
        let mut reexported = HandoffState::default();
        sess.export_state(&mut reexported).unwrap();
        assert_eq!(reexported.pos, exported.pos);
        assert_eq!(reexported.layers.len(), exported.layers.len());
        assert_eq!(reexported.logits.len(), exported.logits.len());
        for (a, b) in exported.logits.iter().zip(reexported.logits.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (l, (a, b)) in exported.layers.iter().zip(reexported.layers.iter()).enumerate() {
            match (a, b) {
                (aegon_core::handoff::LayerState::Kv(akv), aegon_core::handoff::LayerState::Kv(bkv)) => {
                    assert_eq!(akv.k, bkv.k, "KV K mismatch at layer {l}");
                    assert_eq!(akv.v, bkv.v, "KV V mismatch at layer {l}");
                }
                (
                    aegon_core::handoff::LayerState::Recurrent(ar),
                    aegon_core::handoff::LayerState::Recurrent(br),
                ) => {
                    assert_eq!(ar.conv.len(), br.conv.len());
                    assert_eq!(ar.s.len(), br.s.len());
                    for (x, y) in ar.conv.iter().zip(br.conv.iter()) {
                        assert_eq!(x.to_bits(), y.to_bits(), "conv mismatch at slot {l}");
                    }
                    for (x, y) in ar.s.iter().zip(br.s.iter()) {
                        assert_eq!(x.to_bits(), y.to_bits(), "s mismatch at slot {l}");
                    }
                }
                _ => panic!("layer variant mismatch at slot {l}"),
            }
        }

        // Verify lazy resume still works after import_state pause.
        arm_session_step_link(&mut sess);
        assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), 6);
        assert!(ctr.in_flight.load(Ordering::SeqCst));

        drop(sess);
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn step_link_paused_before_method3_and_method8() {
        use std::sync::atomic::Ordering;

        // Method 8 & Method 3 pause StepLink and
        // subsequent post() lazily re-arms it; pausing an already-paused link is a no-op.
        {
            let (_va, mut sess, ctr, tmp_path) =
                make_tracking_step_link_session("pause");
            let model = Arc::clone(&sess.model);
            let mut route = Qwen4RouteOut::default();

            // Arm StepLink (Layer 0 MoE), then Layer 1 PLE Method 8 must pause it.
            arm_session_step_link(&mut sess);
            let calls_after_l0 = ctr.serve_calls.load(Ordering::SeqCst);
            let stops_before = ctr.stop_count.load(Ordering::SeqCst);
            assert!(ctr.in_flight.load(Ordering::SeqCst));

            sess.invoke_layer_start(&model, 1, 0, false, &mut route)
                .unwrap();
            assert!(!ctr.in_flight.load(Ordering::SeqCst));
            assert!(!sess.step_link.as_ref().unwrap().is_serving());
            assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 1);

            // Second Method 8 while already paused is a no-op (no extra STOP).
            sess.invoke_layer_start(&model, 0, 1, false, &mut route)
                .unwrap();
            assert!(!ctr.in_flight.load(Ordering::SeqCst));
            assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 1);

            // Lazy re-arm on next MoE step starts a fresh Method 27 call.
            arm_session_step_link(&mut sess);
            assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), calls_after_l0 + 1);
            assert!(ctr.in_flight.load(Ordering::SeqCst));

            // Method 3 (compute_final_logits) must pause StepLink.
            sess.compute_final_logits(&model).unwrap();
            assert!(!ctr.in_flight.load(Ordering::SeqCst));
            assert!(!sess.step_link.as_ref().unwrap().is_serving());
            assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 2);

            // Next token's Layer 0 Method 8 is a no-op (already paused by Method 3).
            sess.invoke_layer_start(&model, 0, 2, false, &mut route)
                .unwrap();
            assert_eq!(ctr.stop_count.load(Ordering::SeqCst), stops_before + 2);

            // Re-arming for the next token's MoE layer succeeds cleanly.
            arm_session_step_link(&mut sess);
            assert_eq!(ctr.serve_calls.load(Ordering::SeqCst), calls_after_l0 + 2);
            assert!(ctr.in_flight.load(Ordering::SeqCst));

            drop(sess);
            let _ = std::fs::remove_file(&tmp_path);
        }
    }

    #[test]
    fn twopool_hexagon_expert_cache_end_to_end_shrink_regrow_and_uniform_unchanged() {
        use crate::fastrpc::test_va_rpc::TestVaGuard;
        use aegon_core::moe_cache::{PinnedBudgetInput, plan_pinned_budget_with};

        let mut cfg = sample_qwen4_35b_cfg();
        cfg.num_hidden_layers = 4;
        cfg.hidden_size = 512;
        cfg.moe_intermediate_size = 512;
        cfg.num_experts = 16;
        cfg.num_experts_per_tok = 4;
        let hs = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let len_q2 = ExpertDType::Q2G64.record_bytes(hs, inter);
        let len_q3 = ExpertDType::Q3G32.record_bytes(hs, inter);
        let s_q2 = HexagonExpertCache::slot_stride_for(len_q2);
        let s_q3 = HexagonExpertCache::slot_stride_for(len_q3);
        assert!(s_q2 < s_q3);

        // 1. Mixed file (12 Q2_G64 + 4 Q3_G32 per layer across 4 layers => 48 Q2, 16 Q3).
        let mixed_layer: Vec<ExpertDType> = (0..16)
            .map(|e| if e < 12 { ExpertDType::Q2G64 } else { ExpertDType::Q3G32 })
            .collect();
        let mixed_path = std::env::temp_dir().join(format!(
            "aegon_hex_twopool_e2e_{}.aegon",
            std::process::id()
        ));
        write_test_aegon_experts_file(
            &mixed_path,
            &cfg,
            &(0..4).map(|l| (l, 6u32, mixed_layer.clone())).collect::<Vec<_>>(),
        );
        let ws = WeightSource::open(&mixed_path).unwrap();
        let ens: Vec<ExpertNames> = (0..4)
            .map(|l| inspect_layer_experts(&ws, &cfg, l).unwrap())
            .collect();

        // Budget = 24 Q2 slots + 12 Q3 slots (~9.6 MiB total) so both pools have surplus above floor.
        let budget_bytes = 24 * s_q2 + 12 * s_q3;
        let pplan = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes: s_q3,
            max_slab_bytes: EXPERT_CACHE_SLAB_BYTES,
            trunk_pinned_bytes: 0,
            kv_pinned_bytes: 0,
            t2_min_bytes: 0,
            min_slots: 8,
            pinned_ceiling_env_mb: Some(((budget_bytes + 1024 * 1024 - 1) / (1024 * 1024)) as u64),
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: None,
            clamp_explicit_to_ceiling: true,
        })
        .unwrap();
        let va_guard = TestVaGuard::new(64 * 1024 * 1024);
        let mut cache = HexagonExpertCache::new_with_plan(
            Arc::clone(&va_guard.rpc),
            1,
            &ws,
            &cfg,
            &ens,
            s_q3,
            pplan,
            4 * 1024 * 1024,
        )
        .expect("two-pool HexagonExpertCache::new_with_plan");

        let (dts, caps, pbytes, _) = cache.two_pool_info().expect("mixed file must activate two-pool");
        assert_eq!(dts, [ExpertDType::Q2G64, ExpertDType::Q3G32]);
        assert!(caps[0] >= 4 && caps[1] >= 4);
        assert_eq!(pbytes[0], caps[0] * s_q2);
        assert_eq!(pbytes[1], caps[1] * s_q3);
        assert_eq!(cache.total_bytes(), pbytes[0] + pbytes[1]);
        assert!(cache.total_bytes() <= pplan.slab_plan.total_planned_bytes());

        // Warm experts in BOTH pools and verify class-isolated strides + byte-exact loads.
        let plan_warm = cache
            .plan_decode_layer(&ws, 0, &ens[0], &[0, 1, 12, 13], &[0.25; 4])
            .unwrap();
        assert_eq!(plan_warm.miss_jobs.len(), 4);
        assert_eq!(plan_warm.miss_slot_strides, vec![s_q2, s_q2, s_q3, s_q3]);
        assert_eq!(plan_warm.miss_sync_lens, vec![len_q2 + 128, len_q2 + 128, len_q3 + 128, len_q3 + 128]);
        run_miss_jobs_dio(&plan_warm.miss_jobs, &ens[0], s_q3, cache.direct_pool()).unwrap();
        for (i, &eid) in [0usize, 1, 12, 13].iter().enumerate() {
            let expected = ws.expert_bytes(0, eid).unwrap();
            let got = unsafe {
                std::slice::from_raw_parts(plan_warm.miss_ptrs[i] as *const u8, plan_warm.miss_slot_strides[i])
            };
            assert_eq!(&got[..expected.len()], expected);
            assert!(got[expected.len()..expected.len() + 128].iter().all(|&b| b == 0));
        }

        // Verify hits in both pools & per-class stats.
        let plan_hit = cache
            .plan_decode_layer(&ws, 0, &ens[0], &[0, 1, 12, 13], &[0.25; 4])
            .unwrap();
        assert_eq!(plan_hit.hits.len(), 4);
        let (_, _, _, cs) = cache.two_pool_stats().unwrap();
        assert_eq!((cs[0].hits, cs[0].misses), (2, 2));
        assert_eq!((cs[1].hits, cs[1].misses), (2, 2));

        // Shrink VA cleanly while keeping both pools usable above floors!
        let before_bytes = cache.total_bytes();
        let release_req = 2 * s_q2 + 2 * s_q3;
        if before_bytes > 8 * s_q2 + 8 * s_q3 + release_req {
            let freed = cache.release_va(1, release_req, 8, 64).expect("two-pool release_va");
            assert!(freed >= release_req);
            let (_, caps_shrunk, _, _) = cache.two_pool_info().unwrap();
            assert!(caps_shrunk[0] >= 4 && caps_shrunk[1] >= 4);
            assert!(cache.total_bytes() < before_bytes);

            // Both pools still serve decode cleanly after shrink!
            let plan_after = cache
                .plan_decode_layer(&ws, 0, &ens[0], &[0, 2, 12, 14], &[0.25; 4])
                .unwrap();
            run_miss_jobs_dio(&plan_after.miss_jobs, &ens[0], s_q3, cache.direct_pool()).unwrap();

            // Regrow VA back to full budget!
            let added = cache.restore_va(1, before_bytes, 64);
            assert!(added > 0);
            let (_, caps_regrown, _, _) = cache.two_pool_info().unwrap();
            assert!(caps_regrown[0] >= caps_shrunk[0] && caps_regrown[1] >= caps_shrunk[1]);
        }

        // Refusing to breach per-class floors leaves cache untouched!
        let snap_total = cache.total_bytes();
        assert!(cache.release_va(1, snap_total, 8, 64).is_err());
        assert_eq!(cache.total_bytes(), snap_total);
        drop(cache);
        let _ = std::fs::remove_file(&mixed_path);

        // 2. Uniform Q2_G64 file MUST stay on single-pool (`two_pool_info().is_none()`).
        let unif_path = std::env::temp_dir().join(format!(
            "aegon_hex_unif_e2e_{}.aegon",
            std::process::id()
        ));
        write_test_aegon_experts_file(
            &unif_path,
            &cfg,
            &(0..4)
                .map(|l| (l, 6u32, vec![ExpertDType::Q2G64; 16]))
                .collect::<Vec<_>>(),
        );
        let ws_u = WeightSource::open(&unif_path).unwrap();
        let ens_u: Vec<ExpertNames> = (0..4)
            .map(|l| inspect_layer_experts(&ws_u, &cfg, l).unwrap())
            .collect();
        let pplan_u = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes: s_q2,
            max_slab_bytes: EXPERT_CACHE_SLAB_BYTES,
            trunk_pinned_bytes: 0,
            kv_pinned_bytes: 0,
            t2_min_bytes: 0,
            min_slots: 8,
            pinned_ceiling_env_mb: Some(8),
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: None,
            clamp_explicit_to_ceiling: true,
        })
        .unwrap();
        let cache_u = HexagonExpertCache::new_with_plan(
            Arc::clone(&va_guard.rpc),
            1,
            &ws_u,
            &cfg,
            &ens_u,
            s_q2,
            pplan_u,
            4 * 1024 * 1024,
        )
        .expect("uniform single-pool cache");
        assert!(cache_u.two_pool_info().is_none(), "uniform Q2_G64 must stay single-pool");
        assert_eq!(cache_u.slot_stride(), s_q2);
        drop(cache_u);
        let _ = std::fs::remove_file(&unif_path);
    }

    #[test]
    fn twopool_oversized_load_into_small_slot_is_rejected_without_overrun() {
        let small_stride = 8192usize;
        let big_payload = vec![0x5Au8; 12288];
        // Allocate small slot + 64-byte canary immediately after to prove zero memory corruption!
        let mut backing = vec![0xA5u8; small_stride + 64];
        let dst_addr = backing.as_mut_ptr() as usize;
        let en = ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: false,
            is_aegon_3d: false,
            aegon_homo_dtype: None,
            aegon_mixed_dtypes: Some(vec![ExpertDType::Q2G64, ExpertDType::Q3G32]),
            exp_fmt: 5,
            down_fmt: 5,
            hs: 512,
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
        };
        let jobs = [MissJob {
            dst_addr,
            slot_stride: small_stride,
            src: MissSrc::Aegon(&big_payload),
        }];
        // In debug builds `debug_assert!` fires; in release builds the hard `Err(...)` fires.
        // Either way, it MUST reject the write and leave the canary untouched!
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_miss_jobs_dio(&jobs, &en, small_stride, None)
        }));
        match res {
            Ok(Ok(())) => panic!("oversized payload into small slot must fail"),
            Ok(Err(msg)) => assert!(msg.contains("exceeds destination slot stride"), "unexpected: {msg}"),
            Err(_) => {
                // Expected in debug builds where debug_assert! trips before returning Err.
                assert!(cfg!(debug_assertions), "release builds must return Err, not panic");
            }
        }
        assert!(
            backing[small_stride..].iter().all(|&b| b == 0xA5),
            "canary after small slot was corrupted!"
        );
    }

    #[test]
    fn twopool_mixed_host_simulation_eviction_parity() {
        use aegon_core::moe_ram_tier::RamTierConfig;

        // Mixed Q2_G64 + Q3_G32 archive: 4 layers x 16 experts (10 Q2_G64 + 6 Q3_G32 per layer).
        // Compare a tight two-pool cache (cap0 = 8, cap1 = 6 -> forces heavy evictions in BOTH
        // classes, plus T2 RAM tier + async prefetch) against an unlimited cache holding all 64
        // experts: every expert's cached weight bytes & FFN output must match BIT-FOR-BIT!
        let mut cfg = sample_qwen4_35b_cfg();
        cfg.num_hidden_layers = 4;
        cfg.hidden_size = 512;
        cfg.moe_intermediate_size = 512;
        cfg.num_experts = 16;
        cfg.num_experts_per_tok = 4;
        let hs = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let len_q2 = ExpertDType::Q2G64.record_bytes(hs, inter);
        let len_q3 = ExpertDType::Q3G32.record_bytes(hs, inter);
        let s_q2 = HexagonExpertCache::slot_stride_for(len_q2);
        let s_q3 = HexagonExpertCache::slot_stride_for(len_q3);

        let dtypes_per_layer: Vec<Vec<ExpertDType>> = (0..4)
            .map(|l| {
                (0..16)
                    .map(|e| {
                        if (e + l * 3) % 16 < 10 {
                            ExpertDType::Q2G64
                        } else {
                            ExpertDType::Q3G32
                        }
                    })
                    .collect()
            })
            .collect();
        let path = std::env::temp_dir().join(format!(
            "aegon_hex_twopool_parity_{}.aegon",
            std::process::id()
        ));
        write_test_aegon_experts_file(
            &path,
            &cfg,
            &dtypes_per_layer
                .iter()
                .enumerate()
                .map(|(l, dts)| (l, 6u32, dts.clone()))
                .collect::<Vec<_>>(),
        );
        let ws = WeightSource::open(&path).unwrap();
        let ens: Vec<ExpertNames> = (0..4)
            .map(|l| inspect_layer_experts(&ws, &cfg, l).unwrap())
            .collect();
        let (info, dts, key_classes) =
            analyze_expert_size_classes(&cfg, &ens).expect("two distinct strides");
        assert_eq!(dts, [ExpertDType::Q2G64, ExpertDType::Q3G32]);
        assert_eq!(info.slot_strides, [s_q2, s_q3]);

        // Reference unlimited single-pool cache (holds all 64 experts -> 0 evictions).
        let ref_cap = 64usize;
        let mut ref_slab = vec![0u8; ref_cap * s_q3];
        let ref_storage: Vec<ExpertSlotStorage> = (0..ref_cap)
            .map(|i| ExpertSlotStorage {
                slab_idx: 0,
                offset: i * s_q3,
                stride: s_q3,
                ptr: unsafe { ref_slab.as_mut_ptr().add(i * s_q3) },
                dsp_va: 0x4000_0000 + (i * s_q3) as u32,
            })
            .collect();
        let mut ref_eng = HexagonCacheEngine::new(4, 16, 4, ref_cap, s_q3, 1);

        // Tight two-pool cache: cap0 = 8 (Q2_G64 @ s_q2), cap1 = 6 (Q3_G32 @ s_q3) + T2 RAM tier!
        let cap0 = 8usize;
        let cap1 = 6usize;
        let mut slab0 = vec![0xEEu8; cap0 * s_q2];
        let mut slab1 = vec![0xDDu8; cap1 * s_q3];
        let mut tp_storage = Vec::with_capacity(cap0 + cap1);
        for i in 0..cap0 {
            let off = i * s_q2;
            tp_storage.push(ExpertSlotStorage {
                slab_idx: 0,
                offset: off,
                stride: s_q2,
                ptr: unsafe { slab0.as_mut_ptr().add(off) },
                dsp_va: 0x5000_0000 + off as u32,
            });
        }
        for i in 0..cap1 {
            let off = i * s_q3;
            tp_storage.push(ExpertSlotStorage {
                slab_idx: 1,
                offset: off,
                stride: s_q3,
                ptr: unsafe { slab1.as_mut_ptr().add(off) },
                dsp_va: 0x6000_0000 + off as u32,
            });
        }
        let mut t2_cfg = RamTierConfig::new(4, 16, s_q3, (12 * s_q3) as u64);
        t2_cfg.chunk_bytes = 6 * s_q3;
        t2_cfg.reserve_bytes = 0;
        t2_cfg.register_global = false;
        let t2 = MoeRamTier::new(t2_cfg);
        let mut tp_eng = HexagonCacheEngine::new_two_pool(
            4,
            16,
            4,
            [cap0, cap1],
            key_classes,
            s_q3,
            2,
            None,
            Some(Arc::clone(&t2)),
            vec![len_q3; 4],
        );
        tp_eng.set_mixed_expert_payloads(hs, inter, &ens);

        // Helper: deterministic weighted accumulation over expert payload bytes (mirrors DSP MoE
        // logit contribution directly from the cached slot VA -> host ptr).
        let eval_plan_logits = |storage: &[ExpertSlotStorage],
                                plan: &LayerExpertPlan<'_>,
                                layer_idx: usize,
                                tok_idx: usize|
         -> [f32; 16] {
            let mut out = [0.0f32; 16];
            for item in plan.all_items() {
                let st = storage
                    .iter()
                    .find(|s| s.dsp_va == item.dsp_va)
                    .expect("dsp_va must map to a valid cache slot");
                let dt = item.dtype.expect("mixed dtype");
                let plen = dt.record_bytes(hs, inter);
                assert!(plen <= st.stride);
                let bytes = unsafe { std::slice::from_raw_parts(st.ptr, st.stride) };
                // Check 128-byte HVX zeroed tail on EVERY active expert!
                assert!(
                    bytes[plen..(plen + 128).min(st.stride)]
                        .iter()
                        .all(|&b| b == 0),
                    "HVX tail not zeroed at tok={tok_idx} layer={layer_idx} va={:#x}",
                    item.dsp_va
                );
                // Sample deterministic strided bytes across gate, up, and down matrices.
                let mut acc = 0.0f32;
                let mut p = 0usize;
                while p < plen {
                    acc += (bytes[p] as i8 as f32) * 1e-4;
                    p += 257;
                }
                let idx = (item.slot_k as usize + layer_idx * 4) % out.len();
                out[idx] += item.weight * acc;
            }
            out
        };

        // Replay 24 decode tokens x 4 layers with deterministic mixed Q2/Q3 routing + L+1 prefetch.
        let mut rng = 0xD00D_F00D_2026_1221u64;
        let mut next = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        for tok in 0..24usize {
            for l in 0..4usize {
                let mut top_idx = [0u32; 4];
                let top_w = [0.40f32, 0.30, 0.20, 0.10];
                for k in 0..4 {
                    loop {
                        let cand = (next() as usize % 16) as u32;
                        if !top_idx[..k].contains(&cand) {
                            top_idx[k] = cand;
                            break;
                        }
                    }
                }
                let ref_plan = ref_eng
                    .plan_decode_layer(&ref_storage, &ws, l, &ens[l], &top_idx, &top_w)
                    .unwrap();
                run_miss_jobs(&ref_plan.miss_jobs, &ens[l], s_q3);

                let tp_plan = tp_eng
                    .plan_decode_layer(&tp_storage, &ws, l, &ens[l], &top_idx, &top_w)
                    .unwrap();
                run_miss_jobs(&tp_plan.miss_jobs, &ens[l], s_q3);

                // Exercise L+1 prefetch into two-pool cache!
                if l + 1 < 4 {
                    let _ = tp_eng.hint_next_layer_experts(
                        &tp_storage,
                        &ws,
                        l + 1,
                        &ens[l + 1],
                        &[top_idx[0], top_idx[1]],
                    );
                }

                let ref_out = eval_plan_logits(&ref_storage, &ref_plan, l, tok);
                let tp_out = eval_plan_logits(&tp_storage, &tp_plan, l, tok);
                for i in 0..ref_out.len() {
                    assert_eq!(
                        ref_out[i].to_bits(),
                        tp_out[i].to_bits(),
                        "logit mismatch at tok={tok} layer={l} idx={i}: ref={} tp={}",
                        ref_out[i],
                        tp_out[i]
                    );
                }
            }
        }

        // Verify evictions genuinely occurred in BOTH size classes AND T2 hits occurred!
        let cs = tp_eng.cache.class_stats().expect("two-pool class stats");
        assert!(cs[0].evictions > 0, "expected class-0 (Q2_G64) evictions, got 0");
        assert!(cs[1].evictions > 0, "expected class-1 (Q3_G32) evictions, got 0");
        assert_eq!(ref_eng.stats().evictions, 0);
        assert!(t2.stats().demotions > 0);

        // Also verify grouped prefill batch B=2 parity under evicting two-pool cache!
        let mut routes = [Qwen4RouteOut::default(); 2];
        routes[0].top_idx[..4].copy_from_slice(&[0, 1, 10, 11]);
        routes[0].top_w[..4].copy_from_slice(&[0.4, 0.3, 0.2, 0.1]);
        routes[1].top_idx[..4].copy_from_slice(&[1, 2, 11, 12]);
        routes[1].top_w[..4].copy_from_slice(&[0.35, 0.25, 0.25, 0.15]);
        let ref_gp = ref_eng
            .plan_grouped_batch(&ref_storage, &ws, 0, &ens[0], &routes, 4)
            .unwrap();
        run_miss_jobs_opt(&ref_gp.miss_jobs, &ens[0], s_q3);
        let tp_gp = tp_eng
            .plan_grouped_batch(&tp_storage, &ws, 0, &ens[0], &routes, 4)
            .unwrap();
        run_miss_jobs_opt(&tp_gp.miss_jobs, &ens[0], s_q3);
        assert_eq!(
            ref_gp.hit_groups.len() + ref_gp.miss_groups.len(),
            tp_gp.hit_groups.len() + tp_gp.miss_groups.len()
        );
        for grp in tp_gp.hit_groups.iter().chain(tp_gp.miss_groups.iter()) {
            let st = tp_storage
                .iter()
                .find(|s| s.dsp_va == grp.exp_dsp_va)
                .expect("group dsp_va valid");
            let fmt = dsp_aegon_grp_dtype(grp.n_toks);
            if fmt == ExpertDType::Q2G64.fmt_id() as u32 {
                assert_eq!(st.stride, s_q2);
            } else {
                assert_eq!(st.stride, s_q3);
            }
        }

        ref_eng.drain_prefetches();
        tp_eng.drain_prefetches();
        let _ = std::fs::remove_file(&path);
    }
}
