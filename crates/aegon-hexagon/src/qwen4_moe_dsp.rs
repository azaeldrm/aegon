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
    HandoffState, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState, f32_to_f16_fast,
};
use aegon_core::moe_cache::{
    CacheError, CacheStats, ExpertAssignment, ExpertCache, ExpertCacheConfig, GroupStatus,
    GroupedPlan, SlotDecision, plan_slabs,
};
use aegon_core::moe_prof;
use aegon_core::moe_prefetch::{
    PrefetchJob, PrefetchOutcome, PrefetchPool, PrefetchSrc, PrefetchStatus,
    RouterI8,
};
use aegon_core::quant::{f16_to_f32, q4_g32_scales_offset, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};
use aegon_cpu::kernels::{gemv_view_pool, rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{FastRpc, RemoteArg, RemoteBuf};
use crate::step_link::{METHOD_STEP_LINK_SERVE, ROUTE_BYTES, STEP_BYTES, StepLink, StepLinkMem, cache_write_back};
use crate::{
    MAT_DTYPE_Q4_G32, alloc_dsp_mat, copy_dsp_mat, mat_dtype_at, merge_group_had, pack_had_log2,
    pack_mat_dtype, validate_had_log2,
};

const LAYERS_PER_SLAB: usize = 8; // 40 layers -> 5 slabs (~216 MB each)
const EXPERT_CACHE_SLAB_BYTES: usize = 256 * 1024 * 1024;
const PREFETCH_POOL_WORKERS: usize = 2;
const Q4_PREFILL_MAX_B: usize = 32;
const Q4_PREFILL_L2_BYTES: usize = 4096 * 1024;
const Q4P_OFF_SCRATCH: usize = 1700 * 1024;
const Q4_PREFILL_MISS_CHUNK: usize = 12; // keeps FastRPC n_in <= 14 (n_in + n_out <= 16)
const MAX_VERIFY_BATCH: usize = 4;
const MAX_RESTORE_ENTRIES: usize = 64; // matches DSP Method 18 qwen35_restore_desc_t
const MAX_BATCH_LOOKAHEAD_EXPERTS: usize = 24;

// Single-token routed-expert mode tags in `Qwen4MoeStepDesc::gate_is_q4k`
// (matching `q4_dispatch_single_token_experts` in `dsp/aegon_dsp/aegon_dsp_skel.c`).
const Q4_EXP_MODE_AEGON_Q2G32: u32 = 2;
const Q4_EXP_MODE_AEGON_Q2G64: u32 = 3;
const Q4_EXP_MODE_AEGON_Q3G32: u32 = 4;
const Q4_EXP_MODE_AEGON_MIXED: u32 = 5;

// Method 16 op_code=1 expert-dtype flag bits in `Qwen4PrefillDesc::flags`
// (matching `qwen4_moe_async.inc`).
const Q4P_FLAG_IS_G64: u32 = 8;
const Q4P_FLAG_IS_Q3G32: u32 = 64;
const Q4P_FLAG_MIXED_DTYPE: u32 = 128;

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
struct Qwen4LayerDesc {
    is_full_attn: u32,
    pos: u32,
    hidden_size: u32,
    hc_count: u32,
    hc_lowrank: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    ssm_num_k_heads: u32,
    ssm_num_v_heads: u32,
    ssm_state_size: u32,
    ssm_inner_size: u32,
    num_experts: u32,
    top_k: u32,
    shexp_inter: u32,
    kv_capacity: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    state_dsp_va: u32,
    // HC Attn
    hc_attn_norm_off: u32,
    hc_attn_down_qs_off: u32,
    hc_attn_down_sc_off: u32,
    hc_attn_up_qs_off: u32,
    hc_attn_up_sc_off: u32,
    // DeltaNet (is_full_attn == 0)
    qkv_gate_qs_off: u32,
    qkv_gate_sc_off: u32,
    beta_alpha_f32_off: u32,
    ssm_out_qs_off: u32,
    ssm_out_sc_off: u32,
    ssm_conv1d_off: u32,
    ssm_a_off: u32,
    ssm_dt_bias_off: u32,
    ssm_norm_off: u32,
    state_conv_off: u32,
    state_s_off: u32,
    // Full Attn (is_full_attn == 1)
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
    // HC FFN
    hc_ffn_norm_off: u32,
    hc_ffn_down_qs_off: u32,
    hc_ffn_down_sc_off: u32,
    hc_ffn_up_qs_off: u32,
    hc_ffn_up_sc_off: u32,
    // Router (exact F32) + Shared Expert
    router_f32_off: u32,
    shexp_gate_inp_off: u32,
    shexp_gate_qs_off: u32,
    shexp_gate_sc_off: u32,
    shexp_up_qs_off: u32,
    shexp_up_sc_off: u32,
    shexp_down_qs_off: u32,
    shexp_down_sc_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    qkv_gate_hi_off: u32,
    ssm_out_hi_off: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    shexp_gate_hi_off: u32,
    shexp_up_hi_off: u32,
    shexp_down_hi_off: u32,
}
const _: () = assert!(std::mem::size_of::<Qwen4LayerDesc>() == 288);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4RouteOut {
    top_idx: [u32; 16],
    top_w: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4MoeStepDesc {
    top_k: u32,
    hs: u32,
    hc: u32,
    inter: u32,
    gate_bytes: u32,
    up_bytes: u32,
    gate_is_q4k: u32,
    up_is_q4k: u32,
    down_is_q4k: u32,
    has_next_layer: u32,
    return_h_streams: u32,
    exps_had_log2: u32,
    total_top_k: u32,
    exp_dsp_va: [u32; 16],
    top_w: [f32; 16],
    exp_slot: [u8; 16],
    next_layer: Qwen4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<Qwen4MoeStepDesc>() == STEP_BYTES);
const _: () = assert!(std::mem::size_of::<Qwen4RouteOut>() == ROUTE_BYTES);

impl Qwen4MoeStepDesc {
    fn as_bytes(&self) -> &[u8; STEP_BYTES] {
        // SAFETY: same size (checked above), `repr(C)`, no padding.
        unsafe { &*(self as *const Self).cast() }
    }
}

impl Qwen4RouteOut {
    fn as_bytes_mut(&mut self) -> &mut [u8; ROUTE_BYTES] {
        // SAFETY: as above; every bit pattern is a valid u32 or f32.
        unsafe { &mut *(self as *mut Self).cast() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4PrefillDesc {
    op_code: u32,
    batch: u32,
    flags: u32,
    hs: u32,
    hc: u32,
    inter: u32,
    gate_bytes: u32,
    up_bytes: u32,
    n_groups: u32,
    snap_dsp_va: u32,
    snap_step_stride: u32,
    snap_conv_off: u32,
    snap_s_off: u32,
    exps_had_log2: u32,
    top_k: u32,
    layer: Qwen4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<Qwen4PrefillDesc>() == 348);

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen4ExpGroup {
    exp_dsp_va: u32,
    n_toks: u32,
    tok_idx: [u8; Q4_PREFILL_MAX_B],
    tok_k: [u8; Q4_PREFILL_MAX_B],
    tok_w: [f32; Q4_PREFILL_MAX_B],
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
    pub fn from_config(cfg: &Qwen4MoeConfig, kv_capacity: usize) -> Self {
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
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
                let bytes = (kv_capacity * kv_dim * 4) as u64;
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
            n_kv: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            kv_capacity,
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

    /// Bytes for one K or V tensor (FP32 slot-major `[kv_capacity][n_kv][head_dim]`).
    #[inline]
    pub fn kv_tensor_bytes(&self) -> usize {
        self.kv_capacity * self.n_kv * self.head_dim * 4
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
                    "handoff layer {l}: expected LayerState::Kv for full attention"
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
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let pos = st.pos;

    enum Job<'a> {
        KvHalf {
            src: &'a [u16],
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
                    jobs.push(Job::KvHalf {
                        src: &kv.k,
                        src_cap: kv.cap,
                        dst_bytes: k_dst,
                    });
                    jobs.push(Job::KvHalf {
                        src: &kv.v,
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
        Job::KvHalf {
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
        Job::KvHalf { src_bytes, dst } => {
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

struct StateSnapLayout {
    layer_state_offs: Vec<(u32, u32)>,
    layer_snap_offs: Vec<(u32, u32)>,
    restore_entries: Vec<Qwen4RestoreEntry>,
    state_total_bytes: usize,
    snap_step_stride: usize,
}

/// Computes persistent DSP state layout (DeltaNet `conv_hist`/`s_state` + Full-Attn KV)
/// and per-step DeltaNet snapshot layout (128B aligned) for Method 18 rollback.
fn build_state_and_snap_layout(cfg: &Qwen4MoeConfig, max_ctx: usize) -> StateSnapLayout {
    let qkv_dim = cfg.ssm_qkv_dim();
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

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
            let bytes = (max_ctx * kv_dim * 4) as u64;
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

    // Op 1: MoE gate_b + up_b
    let moe_end = Q4P_OFF_SCRATCH + 2 * q4p_align128(batch * cfg.moe_intermediate_size * 4);
    moe_end <= Q4_PREFILL_L2_BYTES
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

enum MissSrc<'a> {
    Aegon(&'a [u8]),
    Gguf {
        gate: &'a [u8],
        up: &'a [u8],
        down: &'a [u8],
    },
}

struct MissJob<'a> {
    dst_addr: usize,
    src: MissSrc<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct StepExpertItem {
    dsp_va: u32,
    weight: f32,
    slot_k: u8,
    dtype: Option<ExpertDType>,
}

struct LayerExpertPlan<'a> {
    hits: Vec<StepExpertItem>,
    miss_exec: Vec<StepExpertItem>,
    miss_ptrs: Vec<usize>,
    /// DSP addresses of `miss_ptrs`.
    miss_vas: Vec<u32>,
    /// Per-miss cache-coherence sync length (`(payload_bytes + 128).min(slot_stride)`), 1-to-1 with `miss_ptrs`.
    miss_sync_lens: Vec<usize>,
    miss_jobs: Vec<MissJob<'a>>,
}

struct PrefillExpertPlan<'a> {
    hit_groups: Vec<Qwen4ExpGroup>,
    miss_groups: Vec<Qwen4ExpGroup>,
    miss_ptrs: Vec<usize>,
    /// Per-miss FastRPC sync length (`(payload_bytes + 128).min(slot_stride)`), 1-to-1 with `miss_ptrs`.
    miss_sync_lens: Vec<usize>,
    /// 1-to-1 with `miss_groups`: `Some(job)` for demand misses requiring copy, `None` for
    /// background-prefetched slots already in RAM that only need FastRPC cache sync.
    miss_jobs: Vec<Option<MissJob<'a>>>,
}

/// Names of the DSP's `Q4T_*` trunk step timers, in order.
const Q4_TRUNK_STEPS: [&str; 16] = [
    "hc_norm", "hc_down", "hc_up", "hc_mix", "qkv", "beta", "conv", "deltanet", "ssm_out", "attn_qkv", "attn",
    "attn_out", "inject", "router", "topk", "shexp",
];

/// Hexagon's 19.2 MHz `utimer` ticks to nanoseconds.
fn utimer_ns(ticks: u64) -> u64 {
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
fn pack_group_n_toks(n_toks: u32, dtype: ExpertDType) -> u32 {
    debug_assert!(n_toks <= Q4_PREFILL_MAX_B as u32);
    debug_assert!(dtype != ExpertDType::Q4G32);
    (n_toks & 0x3FFF_FFFF) | ((dtype.fmt_id() as u32) << 30)
}

#[inline]
fn encode_group_n_toks(en: &ExpertNames, eid: u32, n_toks: u32) -> u32 {
    match &en.mode {
        LayerExpertMode::AegonMixed { .. } => {
            let dt = en
                .expert_dtype(eid)
                .expect("mixed .aegon layer expert must have ExpertDType");
            pack_group_n_toks(n_toks, dt)
        }
        LayerExpertMode::AegonHomogeneous { .. } | LayerExpertMode::Gguf { .. } => n_toks,
    }
}

fn build_moe_step_desc(
    en: &ExpertNames,
    hs: usize,
    hc: usize,
    inter: usize,
    total_top_k: usize,
    items: &[StepExpertItem],
) -> Qwen4MoeStepDesc {
    debug_assert!(items.len() <= 16);
    let (gate_bytes, up_bytes, gate_is_q4k, up_is_q4k, down_is_q4k) = match &en.mode {
        LayerExpertMode::Gguf {
            gate_is_q4k,
            up_is_q4k,
            down_is_q4k,
            gate_bytes,
            up_bytes,
            ..
        } => (
            *gate_bytes as u32,
            *up_bytes as u32,
            *gate_is_q4k as u32,
            *up_is_q4k as u32,
            *down_is_q4k as u32,
        ),
        LayerExpertMode::AegonHomogeneous {
            dtype,
            gate_bytes,
            up_bytes,
            ..
        } => {
            let mode_tag = match dtype {
                ExpertDType::Q2G32 => Q4_EXP_MODE_AEGON_Q2G32,
                ExpertDType::Q2G64 => Q4_EXP_MODE_AEGON_Q2G64,
                ExpertDType::Q3G32 => Q4_EXP_MODE_AEGON_Q3G32,
                ExpertDType::Q4G32 => unreachable!("Q4_G32 rejected at model load"),
            };
            (*gate_bytes as u32, *up_bytes as u32, mode_tag, 0u32, 0u32)
        }
        LayerExpertMode::AegonMixed { .. } => (
            0u32,
            0u32,
            Q4_EXP_MODE_AEGON_MIXED,
            pack_step_expert_dtypes(items),
            0u32,
        ),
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

fn build_prefill_moe_desc(
    en: &ExpertNames,
    batch: usize,
    hs: usize,
    hc: usize,
    inter: usize,
    top_k: usize,
    n_groups: usize,
    base_flags: u32,
) -> Qwen4PrefillDesc {
    let (dtype_flag, gate_bytes, up_bytes) = match &en.mode {
        LayerExpertMode::AegonHomogeneous {
            dtype,
            gate_bytes,
            up_bytes,
            ..
        } => {
            let flag = match dtype {
                ExpertDType::Q2G32 => 0u32,
                ExpertDType::Q2G64 => Q4P_FLAG_IS_G64,
                ExpertDType::Q3G32 => Q4P_FLAG_IS_Q3G32,
                ExpertDType::Q4G32 => unreachable!("Q4_G32 rejected at model load"),
            };
            (flag, *gate_bytes as u32, *up_bytes as u32)
        }
        LayerExpertMode::AegonMixed { .. } => (Q4P_FLAG_MIXED_DTYPE, 0u32, 0u32),
        LayerExpertMode::Gguf {
            gate_bytes,
            up_bytes,
            ..
        } => (0u32, *gate_bytes as u32, *up_bytes as u32),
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
fn run_miss_chunk(slice: &[MissJob<'_>], slot_stride: usize) {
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
            MissSrc::Gguf { gate, up, down } => {
                madvise_willneed(gate.as_ptr(), gate.len());
                madvise_willneed(up.as_ptr(), up.len());
                madvise_willneed(down.as_ptr(), down.len());
            }
        }
    }
    for job in slice {
        let dst = unsafe { std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, slot_stride) };
        match job.src {
            MissSrc::Aegon(blob) => {
                let tot = blob.len();
                let tail_end = (tot + 128).min(slot_stride);
                let t = moe_prof::start();
                dst[0..tot].copy_from_slice(blob);
                dst[tot..tail_end].fill(0);
                if let Some(t) = t {
                    if ram & 1 == 1 { &moe_prof::DEMAND_RAM } else { &moe_prof::DEMAND_FLASH }.add(t);
                    ram >>= 1;
                }
            }
            MissSrc::Gguf { gate, up, down } => {
                let g_len = gate.len();
                let u_len = up.len();
                let d_len = down.len();
                let u_off = g_len;
                let d_off = u_off + u_len;
                let tot = d_off + d_len;
                let tail_end = (tot + 128).min(slot_stride);
                dst[0..g_len].copy_from_slice(gate);
                dst[u_off..u_off + u_len].copy_from_slice(up);
                dst[d_off..d_off + d_len].copy_from_slice(down);
                dst[tot..tail_end].fill(0);
            }
        }
    }
}

fn run_miss_jobs(jobs: &[MissJob<'_>], slot_stride: usize) {
    let n_misses = jobs.len();
    if n_misses == 0 {
        return;
    }
    if n_misses >= 2 {
        let n_thr = n_misses.min(4);
        let chunk = (n_misses + n_thr - 1) / n_thr;
        std::thread::scope(|s| {
            let mut chunks = jobs.chunks(chunk);
            let first = chunks.next().unwrap();
            for slice in chunks {
                s.spawn(move || run_miss_chunk(slice, slot_stride));
            }
            run_miss_chunk(first, slot_stride);
        });
    } else {
        run_miss_chunk(jobs, slot_stride);
    }
}

fn run_miss_jobs_in_scope<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [MissJob<'a>],
    slot_stride: usize,
) {
    let n_misses = jobs.len();
    if n_misses == 0 {
        return;
    }
    if n_misses >= 2 {
        let n_thr = n_misses.min(4);
        let chunk = (n_misses + n_thr - 1) / n_thr;
        let mut chunks = jobs.chunks(chunk);
        let first = chunks.next().unwrap();
        for slice in chunks {
            s.spawn(move || run_miss_chunk(slice, slot_stride));
        }
        run_miss_chunk(first, slot_stride);
    } else {
        run_miss_chunk(jobs, slot_stride);
    }
}

fn run_miss_chunk_opt(slice: &[Option<MissJob<'_>>], slot_stride: usize) {
    for job in slice.iter().flatten() {
        match job.src {
            MissSrc::Aegon(blob) => madvise_willneed(blob.as_ptr(), blob.len()),
            MissSrc::Gguf { gate, up, down } => {
                madvise_willneed(gate.as_ptr(), gate.len());
                madvise_willneed(up.as_ptr(), up.len());
                madvise_willneed(down.as_ptr(), down.len());
            }
        }
    }
    for job in slice.iter().flatten() {
        let dst = unsafe { std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, slot_stride) };
        match job.src {
            MissSrc::Aegon(blob) => {
                let tot = blob.len();
                let tail_end = (tot + 128).min(slot_stride);
                dst[0..tot].copy_from_slice(blob);
                dst[tot..tail_end].fill(0);
            }
            MissSrc::Gguf { gate, up, down } => {
                let g_len = gate.len();
                let u_len = up.len();
                let d_len = down.len();
                let u_off = g_len;
                let d_off = u_off + u_len;
                let tot = d_off + d_len;
                let tail_end = (tot + 128).min(slot_stride);
                dst[0..g_len].copy_from_slice(gate);
                dst[u_off..u_off + u_len].copy_from_slice(up);
                dst[d_off..d_off + d_len].copy_from_slice(down);
                dst[tot..tail_end].fill(0);
            }
        }
    }
}

fn run_miss_jobs_opt(jobs: &[Option<MissJob<'_>>], slot_stride: usize) {
    let active = jobs.iter().filter(|j| j.is_some()).count();
    if active == 0 {
        return;
    }
    if active >= 2 {
        let n_thr = active.min(4);
        let chunk = (jobs.len() + n_thr - 1) / n_thr;
        std::thread::scope(|s| {
            let mut chunks = jobs.chunks(chunk);
            let first = chunks.next().unwrap();
            for slice in chunks {
                s.spawn(move || run_miss_chunk_opt(slice, slot_stride));
            }
            run_miss_chunk_opt(first, slot_stride);
        });
    } else {
        run_miss_chunk_opt(jobs, slot_stride);
    }
}

fn run_miss_jobs_opt_in_scope<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [Option<MissJob<'a>>],
    slot_stride: usize,
) {
    let active = jobs.iter().filter(|j| j.is_some()).count();
    if active == 0 {
        return;
    }
    if active >= 2 {
        let n_thr = active.min(4);
        let chunk = (jobs.len() + n_thr - 1) / n_thr;
        let mut chunks = jobs.chunks(chunk);
        let first = chunks.next().unwrap();
        for slice in chunks {
            s.spawn(move || run_miss_chunk_opt(slice, slot_stride));
        }
        run_miss_chunk_opt(first, slot_stride);
    } else {
        run_miss_chunk_opt(jobs, slot_stride);
    }
}

/// Predict up to `max_candidates` unique `L+1` expert IDs for a batch of `B` residual hidden
/// states (`mixed_in_b: [B * hs]`), prioritizing experts shared across multiple tokens in the batch.
fn predict_batch_lookahead_experts(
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

#[derive(Clone, Copy)]
struct ExpertSlotStorage {
    #[allow(dead_code)]
    slab_idx: usize,
    #[allow(dead_code)]
    offset: usize,
    ptr: *mut u8,
    dsp_va: u32,
}

unsafe impl Send for ExpertSlotStorage {}
unsafe impl Sync for ExpertSlotStorage {}

/// Pure-Rust Hexagon MoE cache engine combining `aegon_core::moe_cache::ExpertCache`
/// (TinyLFU-SLRU) + `aegon_core::moe_prefetch::PrefetchPool` + per-slot Hexagon FastRPC
/// cache-coherence tracking (`needs_dsp_sync`). Decoupled from `FastRpc` for full host testing.
struct HexagonCacheEngine {
    cache: ExpertCache,
    prefetch_pool: PrefetchPool,
    slot_stride: usize,
    /// `true` whenever ARM64 (or background `PrefetchPool`) wrote new bytes into `slot`
    /// that have not yet been passed in `miss_ptrs` to FastRPC for CDSP L2 invalidation.
    needs_dsp_sync: Vec<bool>,
    /// Active `(slot, payload_bytes)` pairs currently in `SlotState::Prefetching`.
    inflight_slots: Vec<(usize, usize)>,
    grouped_plan: GroupedPlan,
    assignments_buf: Vec<ExpertAssignment>,
}

impl HexagonCacheEngine {
    fn new(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        capacity: usize,
        slot_stride: usize,
        prefetch_workers: usize,
    ) -> Self {
        let cfg = ExpertCacheConfig::new(num_layers, num_experts, top_k, capacity);
        Self {
            cache: ExpertCache::new(cfg),
            prefetch_pool: PrefetchPool::new(capacity, prefetch_workers),
            slot_stride,
            needs_dsp_sync: vec![false; capacity],
            inflight_slots: Vec::with_capacity(64),
            grouped_plan: GroupedPlan::with_capacity(num_experts, Q4_PREFILL_MAX_B * top_k),
            assignments_buf: Vec::with_capacity(Q4_PREFILL_MAX_B * top_k),
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    #[inline]
    fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    #[inline]
    fn zero_hvx_tail(&self, storage: &[ExpertSlotStorage], slot: usize, payload_bytes: usize) {
        let tail_end = (payload_bytes + 128).min(self.slot_stride);
        if payload_bytes < tail_end {
            unsafe {
                let dst = std::slice::from_raw_parts_mut(storage[slot].ptr, self.slot_stride);
                dst[payload_bytes..tail_end].fill(0);
            }
        }
    }

    /// Non-blocking harvest of completed/failed background prefetches so finished slots
    /// immediately become `Ready` (preserving `prefetched_unused` for hit/waste stats and
    /// preserving `needs_dsp_sync[slot] = true` until first DSP execution!).
    fn reap_completed_prefetches(&mut self, storage: &[ExpertSlotStorage]) {
        let mut i = 0;
        while i < self.inflight_slots.len() {
            let (slot, payload_bytes) = self.inflight_slots[i];
            match self.prefetch_pool.try_ready(slot) {
                PrefetchStatus::InFlight => {
                    i += 1;
                }
                PrefetchStatus::Ready => {
                    self.zero_hvx_tail(storage, slot, payload_bytes);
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

    /// Wait/cancel all remaining in-flight prefetches cleanly per the `PrefetchPool` protocol.
    fn cancel_all_inflight(&mut self) {
        while let Some((slot, _)) = self.inflight_slots.pop() {
            let _ = self.prefetch_pool.cancel_and_wait(slot);
            self.cache.prefetch_cancel(slot);
            self.needs_dsp_sync[slot] = false;
        }
    }

    /// Wait for a demanded `PrefetchPending(slot)` and complete the handoff back to caller.
    /// Returns `true` if `slot` now holds valid weights (zero copy needed), or `false` if the
    /// prefetch failed/cancelled and the caller must populate `slot` synchronously.
    fn await_pending_slot(
        &mut self,
        storage: &[ExpertSlotStorage],
        slot: usize,
        payload_bytes: usize,
    ) -> bool {
        let t = moe_prof::start();
        let outcome = self.prefetch_pool.wait_slot(slot);
        if let Some(t) = t {
            moe_prof::WAIT_PREFETCH.add(t);
        }
        if let Some(pos) = self.inflight_slots.iter().position(|&(s, _)| s == slot) {
            self.inflight_slots.swap_remove(pos);
        }
        match outcome {
            PrefetchOutcome::Ready => {
                self.zero_hvx_tail(storage, slot, payload_bytes);
                self.cache.prefetch_complete(slot);
                true
            }
            PrefetchOutcome::Cancelled | PrefetchOutcome::Failed(_) | PrefetchOutcome::Idle => {
                self.cache.prefetch_complete(slot);
                false
            }
        }
    }

    /// Reserve and submit async background prefetches for `(next_layer, predicted_eids)`.
    /// Never evicts `Protected` slots or slots pinned to `current_epoch`.
    fn submit_prefetches<F>(
        &mut self,
        storage: &[ExpertSlotStorage],
        next_layer: usize,
        predicted_eids: &[u32],
        mut build_src: F,
    ) -> usize
    where
        F: FnMut(u32) -> Option<(PrefetchSrc, usize)>,
    {
        self.reap_completed_prefetches(storage);
        let mut issued = 0usize;
        for &eid in predicted_eids {
            let Some(slot) = self.cache.prefetch_reserve(next_layer, eid) else {
                continue;
            };
            let Some((src, payload_bytes)) = build_src(eid) else {
                self.cache.prefetch_cancel(slot);
                continue;
            };
            let job = PrefetchJob {
                slot,
                src,
                dst: storage[slot].ptr,
                len: self.slot_stride,
            };
            // Safety: `cache.prefetch_reserve` exclusively pins `slot` in `SlotState::Prefetching`
            // so no demand reader or writer aliases `storage[slot].ptr` until `wait_slot`/`cancel_and_wait`.
            match unsafe { self.prefetch_pool.submit(job) } {
                Ok(()) => {
                    self.needs_dsp_sync[slot] = true;
                    self.inflight_slots.push((slot, payload_bytes));
                    issued += 1;
                }
                Err(_) => {
                    self.cache.prefetch_cancel(slot);
                    self.needs_dsp_sync[slot] = false;
                }
            }
        }
        issued
    }

    fn plan_decode_layer<'a>(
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

        let slot_stride = self.slot_stride;
        let mut hits = Vec::with_capacity(k_len);
        let mut miss_exec = Vec::with_capacity(k_len);
        let mut miss_ptrs = Vec::with_capacity(k_len);
        let mut miss_vas = Vec::with_capacity(k_len);
        let mut miss_sync_lens = Vec::with_capacity(k_len);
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
                    let item = StepExpertItem {
                        dsp_va: st.dsp_va,
                        weight: w,
                        slot_k,
                        dtype,
                    };
                    if self.needs_dsp_sync[slot] {
                        // Prefetched earlier and promoted to Ready: zero copy, just FastRPC sync!
                        let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                        let sync_len = (payload_bytes + 128).min(slot_stride);
                        self.needs_dsp_sync[slot] = false;
                        miss_exec.push(item);
                        if !synced_slots.contains(&slot) {
                            synced_slots.push(slot);
                            miss_ptrs.push(st.ptr as usize);
                            miss_vas.push(st.dsp_va);
                            miss_sync_lens.push(sync_len);
                        }
                    } else if synced_slots.contains(&slot) {
                        // Duplicate of a slot being synced in this same RPC
                        miss_exec.push(item);
                    } else {
                        hits.push(item);
                    }
                }
                SlotDecision::PrefetchPending(slot) => {
                    let st = &storage[slot];
                    let item = StepExpertItem {
                        dsp_va: st.dsp_va,
                        weight: w,
                        slot_k,
                        dtype,
                    };
                    if synced_slots.contains(&slot) {
                        miss_exec.push(item);
                        continue;
                    }
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                    let sync_len = (payload_bytes + 128).min(slot_stride);
                    let ready = self.await_pending_slot(storage, slot, payload_bytes);
                    self.needs_dsp_sync[slot] = false;
                    synced_slots.push(slot);
                    miss_exec.push(item);
                    miss_ptrs.push(st.ptr as usize);
                    miss_vas.push(st.dsp_va);
                    miss_sync_lens.push(sync_len);
                    if !ready {
                        let src = build_miss_src(weights, layer, en, eid)?;
                        miss_jobs.push(MissJob {
                            dst_addr: st.ptr as usize,
                            src,
                        });
                    }
                }
                SlotDecision::Miss(slot) => {
                    let st = &storage[slot];
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eid)?;
                    let sync_len = (payload_bytes + 128).min(slot_stride);
                    self.needs_dsp_sync[slot] = false;
                    synced_slots.push(slot);
                    let src = build_miss_src(weights, layer, en, eid)?;
                    miss_exec.push(StepExpertItem {
                        dsp_va: st.dsp_va,
                        weight: w,
                        slot_k,
                        dtype,
                    });
                    miss_ptrs.push(st.ptr as usize);
                    miss_vas.push(st.dsp_va);
                    miss_sync_lens.push(sync_len);
                    miss_jobs.push(MissJob {
                        dst_addr: st.ptr as usize,
                        src,
                    });
                }
                SlotDecision::DuplicateMiss(slot) => {
                    let st = &storage[slot];
                    miss_exec.push(StepExpertItem {
                        dsp_va: st.dsp_va,
                        weight: w,
                        slot_k,
                        dtype,
                    });
                }
            }
        }

        Ok(LayerExpertPlan {
            hits,
            miss_exec,
            miss_ptrs,
            miss_vas,
            miss_sync_lens,
            miss_jobs,
        })
    }

    fn plan_grouped_batch<'a>(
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

        let slot_stride = self.slot_stride;
        let n_groups = self.grouped_plan.groups.len();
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
                        let sync_len = (payload_bytes + 128).min(slot_stride);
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
                    let sync_len = (payload_bytes + 128).min(slot_stride);
                    let ready = self.await_pending_slot(storage, slot, payload_bytes);
                    self.needs_dsp_sync[slot] = false;
                    miss_groups.push(grp);
                    miss_ptrs.push(st.ptr as usize);
                    miss_sync_lens.push(sync_len);
                    if ready {
                        miss_jobs.push(None);
                    } else {
                        let blob = weights.expert_bytes(layer, eg.expert as usize)?;
                        miss_jobs.push(Some(MissJob {
                            dst_addr: st.ptr as usize,
                            src: MissSrc::Aegon(blob),
                        }));
                    }
                }
                GroupStatus::Miss => {
                    let payload_bytes = expert_payload_bytes(weights, layer, en, eg.expert)?;
                    let sync_len = (payload_bytes + 128).min(slot_stride);
                    self.needs_dsp_sync[slot] = false;
                    let blob = weights.expert_bytes(layer, eg.expert as usize)?;
                    miss_groups.push(grp);
                    miss_ptrs.push(st.ptr as usize);
                    miss_sync_lens.push(sync_len);
                    miss_jobs.push(Some(MissJob {
                        dst_addr: st.ptr as usize,
                        src: MissSrc::Aegon(blob),
                    }));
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

    fn hint_next_layer_experts(
        &mut self,
        storage: &[ExpertSlotStorage],
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted_eids: &[u32],
    ) -> usize {
        self.submit_prefetches(storage, next_layer, predicted_eids, |eid| {
            build_prefetch_src(weights, next_layer, next_en, eid)
        })
    }

    fn plan_single_with_retry(
        &mut self,
        storage: &[ExpertSlotStorage],
        layer: usize,
        experts: &[u32],
        out: &mut [SlotDecision],
    ) -> Result<(), String> {
        self.reap_completed_prefetches(storage);
        match self.cache.plan_single(layer, experts, out) {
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
        }
    }

    fn plan_grouped_with_retry(
        &mut self,
        storage: &[ExpertSlotStorage],
        layer: usize,
    ) -> Result<(), String> {
        self.reap_completed_prefetches(storage);
        let res = self
            .cache
            .plan_grouped(layer, &self.assignments_buf, &mut self.grouped_plan);
        match res {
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
        }
    }

    fn drain_prefetches(&mut self) {
        self.cancel_all_inflight();
        self.prefetch_pool.drain_all();
    }
}

struct Qwen4RpcSlab {
    ptr: *mut u8,
    size: usize,
    dsp_va: u64,
}

unsafe impl Send for Qwen4RpcSlab {}
unsafe impl Sync for Qwen4RpcSlab {}

/// Narrow local cache interface used by `Qwen4MoeHexagonSession`, backed by
/// `aegon_core::moe_cache::ExpertCache` (TinyLFU-SLRU) + `aegon_core::moe_prefetch::PrefetchPool`.
trait MoeExpertStore {
    fn slot_stride(&self) -> usize;
    fn slot_count(&self) -> usize;
    fn total_bytes(&self) -> usize;
    fn stats(&self) -> CacheStats;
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
) -> Result<MissSrc<'a>, String> {
    match &en.mode {
        LayerExpertMode::AegonHomogeneous { .. } | LayerExpertMode::AegonMixed { .. } => {
            Ok(MissSrc::Aegon(weights.expert_bytes(layer, eid as usize)?))
        }
        LayerExpertMode::Gguf {
            gate,
            up,
            down,
            gate_bytes,
            up_bytes,
            down_bytes,
            ..
        } => {
            let get_gguf = |name: &str, want: usize| -> Result<&'a [u8], String> {
                match weights.expert_matrix(name, eid as usize)? {
                    TensorView::Gguf { bytes, .. } => bytes
                        .get(..want)
                        .ok_or_else(|| format!("GGUF expert tensor {name}[{eid}] truncated: {} < {want}", bytes.len())),
                    _ => Err(format!("expected GGUF tensor for {name}")),
                }
            };
            Ok(MissSrc::Gguf {
                gate: get_gguf(gate, *gate_bytes)?,
                up: get_gguf(up, *up_bytes)?,
                down: get_gguf(down, *down_bytes)?,
            })
        }
    }
}

fn build_prefetch_src(
    weights: &WeightSource,
    layer: usize,
    en: &ExpertNames,
    eid: u32,
) -> Option<(PrefetchSrc, usize)> {
    match &en.mode {
        LayerExpertMode::AegonHomogeneous { .. } | LayerExpertMode::AegonMixed { .. } => {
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
        }
        LayerExpertMode::Gguf {
            gate,
            up,
            down,
            gate_bytes,
            up_bytes,
            down_bytes,
            ..
        } => {
            let get_gguf = |name: &str| -> Option<&[u8]> {
                match weights.expert_matrix(name, eid as usize).ok()? {
                    TensorView::Gguf { bytes, .. } => Some(bytes),
                    _ => None,
                }
            };
            let g = get_gguf(gate)?;
            let u = get_gguf(up)?;
            let d = get_gguf(down)?;
            if g.len() < *gate_bytes || u.len() < *up_bytes || d.len() < *down_bytes {
                return None;
            }
            Some((
                PrefetchSrc::MmapSegments {
                    segments: [
                        (g.as_ptr() as usize, *gate_bytes),
                        (u.as_ptr() as usize, *up_bytes),
                        (d.as_ptr() as usize, *down_bytes),
                    ],
                    count: 3,
                },
                *gate_bytes + *up_bytes + *down_bytes,
            ))
        }
    }
}

/// Bounded statically-mapped `rpcmem` expert cache holding raw `Q2_K`/`Q2_G32` experts
/// (`gate + up + down`) directly addressable by Hexagon v75 4-HVX, backed by
/// `aegon_core::moe_cache::ExpertCache` (TinyLFU-SLRU) + `PrefetchPool`.
struct HexagonExpertCache {
    rpc: Arc<FastRpc>,
    slabs: Vec<Qwen4RpcSlab>,
    storage: Vec<ExpertSlotStorage>,
    engine: HexagonCacheEngine,
    total_bytes: usize,
}

unsafe impl Send for HexagonExpertCache {}

impl HexagonExpertCache {
    fn new(
        rpc: Arc<FastRpc>,
        dsp_handle: u64,
        cfg: &Qwen4MoeConfig,
        max_expert_bytes: usize,
    ) -> Result<Self, String> {
        let slot_stride = align_up((max_expert_bytes + 128) as u64, 4096) as usize;
        let slab_plan = plan_slabs(slot_stride, EXPERT_CACHE_SLAB_BYTES);

        let mut slabs = Vec::new();
        let mut storage = Vec::new();
        let mut total_bytes = 0usize;

        for _ in 0..slab_plan.max_slabs {
            let slab_bytes = slab_plan.slab_bytes;
            let Ok(ptr) = rpc.alloc_rpcmem(slab_bytes) else {
                break;
            };
            unsafe { std::ptr::write_bytes(ptr, 0, slab_bytes) };
            let Ok(fd) = rpc.to_fd(ptr) else {
                rpc.free_rpcmem(ptr);
                break;
            };
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf {
                    pv: ptr.cast(),
                    n_len: slab_bytes,
                },
            }];
            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
            let Ok(rva) = rpc.map_static(fd, ptr as u64, slab_bytes) else {
                rpc.free_rpcmem(ptr);
                break;
            };
            if rva == 0 || rva + (slab_bytes as u64) > u32::MAX as u64 {
                if rva != 0 {
                    rpc.unmap_static(rva, slab_bytes);
                }
                rpc.free_rpcmem(ptr);
                break;
            }
            let slab_idx = slabs.len();
            for i in 0..slab_plan.slots_per_slab {
                let off = i * slot_stride;
                storage.push(ExpertSlotStorage {
                    slab_idx,
                    offset: off,
                    ptr: unsafe { ptr.add(off) },
                    dsp_va: (rva + off as u64) as u32,
                });
            }
            total_bytes += slab_bytes;
            slabs.push(Qwen4RpcSlab {
                ptr,
                size: slab_bytes,
                dsp_va: rva,
            });
        }

        // Graceful fallback slab if device RAM or 32-bit DSP VA is tight
        if storage.len() < 16 {
            let fb_slots = slab_plan.fallback_slots.max(64);
            let fb_bytes = fb_slots * slot_stride;
            let ptr = rpc.alloc_rpcmem(fb_bytes)?;
            unsafe { std::ptr::write_bytes(ptr, 0, fb_bytes) };
            let fd = rpc.to_fd(ptr)?;
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf {
                    pv: ptr.cast(),
                    n_len: fb_bytes,
                },
            }];
            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
            let rva = rpc.map_static(fd, ptr as u64, fb_bytes)?;
            if rva == 0 || rva + (fb_bytes as u64) > u32::MAX as u64 {
                if rva != 0 {
                    rpc.unmap_static(rva, fb_bytes);
                }
                rpc.free_rpcmem(ptr);
                return Err("failed to statically map fallback Hexagon Q2_K expert cache".into());
            }
            let slab_idx = slabs.len();
            for i in 0..fb_slots {
                let off = i * slot_stride;
                storage.push(ExpertSlotStorage {
                    slab_idx,
                    offset: off,
                    ptr: unsafe { ptr.add(off) },
                    dsp_va: (rva + off as u64) as u32,
                });
            }
            total_bytes += fb_bytes;
            slabs.push(Qwen4RpcSlab {
                ptr,
                size: fb_bytes,
                dsp_va: rva,
            });
        }

        let cap = storage.len();
        let engine = HexagonCacheEngine::new(
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cap,
            slot_stride,
            PREFETCH_POOL_WORKERS,
        );
        Ok(Self {
            rpc,
            slabs,
            storage,
            engine,
            total_bytes,
        })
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

enum LayerExpertMode {
    Gguf {
        gate: String,
        up: String,
        down: String,
        gate_is_q4k: bool,
        up_is_q4k: bool,
        down_is_q4k: bool,
        gate_bytes: usize,
        up_bytes: usize,
        down_bytes: usize,
    },
    AegonHomogeneous {
        dtype: ExpertDType,
        gate_bytes: usize,
        up_bytes: usize,
        down_bytes: usize,
    },
    AegonMixed {
        dtypes: Vec<ExpertDType>,
        hs: usize,
        inter: usize,
    },
}

struct ExpertNames {
    mode: LayerExpertMode,
    exps_had_log2: u32,
}

impl ExpertNames {
    #[inline]
    fn is_aegon(&self) -> bool {
        !matches!(self.mode, LayerExpertMode::Gguf { .. })
    }

    #[inline]
    fn expert_dtype(&self, eid: u32) -> Option<ExpertDType> {
        match &self.mode {
            LayerExpertMode::AegonHomogeneous { dtype, .. } => Some(*dtype),
            LayerExpertMode::AegonMixed { dtypes, .. } => dtypes.get(eid as usize).copied(),
            LayerExpertMode::Gguf { .. } => None,
        }
    }

    #[inline]
    fn max_payload_bytes(&self) -> usize {
        match &self.mode {
            LayerExpertMode::Gguf {
                gate_bytes,
                up_bytes,
                down_bytes,
                ..
            }
            | LayerExpertMode::AegonHomogeneous {
                gate_bytes,
                up_bytes,
                down_bytes,
                ..
            } => gate_bytes + up_bytes + down_bytes,
            LayerExpertMode::AegonMixed { dtypes, hs, inter } => dtypes
                .iter()
                .map(|dt| dt.record_bytes(*hs, *inter))
                .max()
                .unwrap_or(0),
        }
    }
}

fn inspect_layer_experts(
    weights: &WeightSource,
    cfg: &Qwen4MoeConfig,
    layer: usize,
) -> Result<ExpertNames, String> {
    let p = format!("blk.{layer}");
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

        let mode = if homogeneous {
            let g_bytes = first_dt.gate_bytes(cfg.hidden_size, cfg.moe_intermediate_size);
            let d_bytes = first_dt.down_bytes(cfg.hidden_size, cfg.moe_intermediate_size);
            LayerExpertMode::AegonHomogeneous {
                dtype: first_dt,
                gate_bytes: g_bytes,
                up_bytes: g_bytes,
                down_bytes: d_bytes,
            }
        } else {
            LayerExpertMode::AegonMixed {
                dtypes,
                hs: cfg.hidden_size,
                inter: cfg.moe_intermediate_size,
            }
        };
        Ok(ExpertNames {
            mode,
            exps_had_log2,
        })
    } else {
        let g_name = format!("{p}.ffn_gate_exps.weight");
        let u_name = format!("{p}.ffn_up_exps.weight");
        let d_name = format!("{p}.ffn_down_exps.weight");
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
            mode: LayerExpertMode::Gguf {
                gate: g_name,
                up: u_name,
                down: d_name,
                gate_is_q4k,
                up_is_q4k,
                down_is_q4k,
                gate_bytes,
                up_bytes,
                down_bytes,
            },
            exps_had_log2: 0,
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
    pub state_layout: Qwen4MoeHexStateLayout,
    state_total_bytes: usize,
    layer_snap_offs: Vec<(u32, u32)>,
    snap_step_stride: usize,
    restore_entries: Vec<Qwen4RestoreEntry>,
    can_batch_method16: bool,
    inv_freq: Vec<f32>,
}

unsafe impl Send for Qwen4MoeHexagonModel {}
unsafe impl Sync for Qwen4MoeHexagonModel {}

impl Qwen4MoeHexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_qwen4_moe_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let output_hc_norm = weights.read_f32_vec("output_hc_norm.weight")?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };
        let mut max_expert_bytes = weights.max_expert_bytes();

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

        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let d_k = cfg.ssm_state_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;

        // 1. Persistent state buffer layout (DeltaNet conv_hist + s_mat, Full Attn KV)
        //    + per-step DeltaNet snapshot layout for Method 18 rollback in speculative verify
        let state_snap_layout = build_state_and_snap_layout(&cfg, max_ctx);
        let state_layout = Qwen4MoeHexStateLayout::from_config(&cfg, max_ctx);
        debug_assert_eq!(state_layout.total_bytes, state_snap_layout.state_total_bytes);
        let layer_state_offs = state_snap_layout.layer_state_offs;
        let layer_snap_offs = state_snap_layout.layer_snap_offs;
        let restore_entries = state_snap_layout.restore_entries;
        let state_total_bytes = state_snap_layout.state_total_bytes;
        let snap_step_stride = state_snap_layout.snap_step_stride;

        // 2. Pack 40-layer dense trunk into 5 statically-mapped rpcmem slabs (~216 MB each)
        let mut slabs = Vec::new();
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
                max_expert_bytes = max_expert_bytes.max(en.max_payload_bytes());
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
        if lm_head_dsp_ok {
            if let Ok(sz) = weights.q4_soa_size_bytes(&lm_head_name) {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                if let Ok(p) = rpc.alloc_rpcmem(alloc_sz) {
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
            state_layout,
            state_total_bytes,
            layer_snap_offs,
            snap_step_stride,
            restore_entries,
            can_batch_method16,
            inv_freq,
        })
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
    logits_hash: u64,
    lookahead_hidden: Vec<f32>,
    lookahead_mixed_b: Vec<f32>,
    lookahead_eids: Vec<u32>,
    lookahead_scratch: Vec<i16>,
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
fn open_step_link(model: &Qwen4MoeHexagonModel) -> Result<(StepLink, (*mut u8, u64)), String> {
    if std::env::var("AEGON_STEP_LINK").is_ok_and(|v| v == "0") {
        return Err("AEGON_STEP_LINK=0".into());
    }
    let size = size_of::<StepLinkMem>();
    let ptr = model.rpc.alloc_rpcmem(size)?;
    // SAFETY: freshly allocated, `size` bytes.
    unsafe { std::ptr::write_bytes(ptr, 0, size) };
    let mapped = model.rpc.to_fd(ptr).and_then(|fd| model.rpc.map_static(fd, ptr as u64, size));
    let dsp_va = match mapped {
        Ok(va) => va,
        Err(e) => {
            model.rpc.free_rpcmem(ptr);
            return Err(e);
        }
    };
    let (rpc, handle) = (Arc::clone(&model.rpc), model.dsp_handle);
    let serve = Box::new(move |params: [u32; 3]| {
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: size_of_val(&params) },
        }];
        rpc.invoke_untimed(handle, METHOD_STEP_LINK_SERVE, 1, 0, &mut args)
    });
    let link = if dsp_va == 0 || dsp_va > u32::MAX as u64 || ptr as usize % align_of::<StepLinkMem>() != 0 {
        Err("mailbox address unusable".to_string())
    } else {
        // SAFETY: zeroed, aligned, mapped, and freed only after the link is dropped.
        unsafe { StepLink::new(ptr.cast(), dsp_va as u32, serve) }
    };
    match link {
        Ok(link) => Ok((link, (ptr, dsp_va))),
        Err(e) => {
            if dsp_va != 0 {
                model.rpc.unmap_static(dsp_va, size);
            }
            model.rpc.free_rpcmem(ptr);
            Err(e)
        }
    }
}

impl Qwen4MoeHexagonSession {
    pub fn new(model: Arc<Qwen4MoeHexagonModel>, max_ctx: usize, num_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let state_size = model.state_total_bytes;
        let state_ptr = model.rpc.alloc_rpcmem(state_size)?;
        unsafe { std::ptr::write_bytes(state_ptr, 0, state_size) };

        let fd = model.rpc.to_fd(state_ptr)?;
        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: state_ptr.cast(), n_len: state_size } }];
        let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
        let state_dsp_va = model.rpc.map_static(fd, state_ptr as u64, state_size)?;
        if state_dsp_va == 0 || state_dsp_va > u32::MAX as u64 {
            if state_dsp_va != 0 {
                model.rpc.unmap_static(state_dsp_va, state_size);
            }
            model.rpc.free_rpcmem(state_ptr);
            return Err("map_static failed for Qwen4 state buffer".into());
        }

        // Reserve DeltaNet speculative snapshot buffer BEFORE expert cache slabs so the expert
        // cache cannot starve it out of the 32-bit DSP VA window when AEGON_SPECULATIVE != 0.
        let speculative_wanted = std::env::var("AEGON_SPECULATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let (snap_ptr, snap_size, snap_dsp_va) = if speculative_wanted
            && model.can_batch_method16
            && model.snap_step_stride > 0
        {
            match try_alloc_snap_rpcmem(&model.rpc, model.dsp_handle, model.snap_step_stride) {
                Ok(t) => t,
                Err(_) => (std::ptr::null_mut(), 0, 0),
            }
        } else {
            (std::ptr::null_mut(), 0, 0)
        };

        let expert_cache = match HexagonExpertCache::new(
            Arc::clone(&model.rpc),
            model.dsp_handle,
            cfg,
            model.max_expert_bytes,
        ) {
            Ok(c) => c,
            Err(e) => {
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
        let profile = profile_enabled();
        let effective_ctx = max_ctx.min(model.state_layout.kv_capacity);
        let (step_link, step_link_mem) = match open_step_link(&model) {
            Ok((link, mem)) => (Some(link), Some(mem)),
            Err(e) => {
                if profile {
                    eprintln!("[Qwen4-HVX] one call per step: {e}");
                }
                (None, None)
            }
        };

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
            logits_hash: 0xcbf2_9ce4_8422_2325,
            lookahead_hidden: vec![0.0f32; hs],
            lookahead_mixed_b: Vec::new(),
            lookahead_eids: Vec::with_capacity(MAX_BATCH_LOOKAHEAD_EXPERTS),
            lookahead_scratch: Vec::new(),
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

    /// Write the DSP's dirty L2 lines of `state_ptr` back to memory. Call it before the CPU overwrites the
    /// state: otherwise a later write-back can land old recurrent state on top of the new contents.
    fn drain_dsp_state(&mut self) {
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut args);
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.last_verify_batch = 0;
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
        let max_uniq = (batch_len * cfg.num_experts_per_tok).min(cfg.num_experts);
        self.state_dsp_va != 0
            && self.model.can_batch_method16
            && self.expert_cache.slot_count() >= max_uniq + 16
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

    fn invoke_moe_step(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        method: u32,
        step: &Qwen4MoeStepDesc,
        miss_ptrs: &[usize],
        miss_vas: &[u32],
        miss_sync_lens: &[usize],
        next_route: &mut Qwen4RouteOut,
        stats: &mut [u64; 4],
    ) -> Result<(), String> {
        debug_assert_eq!(miss_ptrs.len(), miss_sync_lens.len());
        debug_assert_eq!(miss_vas.len(), miss_sync_lens.len());
        let hs = model.cfg.hidden_size;
        let hc_hs = model.cfg.hc_hidden_size();
        if let Some(link) = self.step_link.as_mut() {
            let t = moe_prof::start();
            for (&p, &sync_len) in miss_ptrs.iter().zip(miss_sync_lens) {
                cache_write_back(p as *const u8, sync_len);
            }
            let sync_bytes = miss_sync_lens.iter().copied().max().unwrap_or(0);
            link.post(method, step.as_bytes(), &self.aux_buf, miss_vas, sync_bytes)?;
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
        let mut dummy_h = [0.0f32; 1];
        let mut args: Vec<RemoteArg> = Vec::with_capacity(5 + miss_ptrs.len());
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
        for (&mp, &sync_len) in miss_ptrs.iter().zip(miss_sync_lens) {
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

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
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

            // L+1 Lookahead: predict Layer l+1's top-K from Layer l's residual hidden state
            // (`g_q4_mixed_in`) using Layer l+1's RAM-resident F32 router, and submit background
            // PrefetchPool jobs to overlap with Layer l's MoE + Layer l+1's fused dense trunk!
            if self.lookahead_enabled && have_lookahead_hidden && l + 1 < cfg.num_hidden_layers {
                let t = moe_prof::start();
                predict_batch_lookahead_experts(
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
                let _ = self.expert_cache.hint_next_layer_experts(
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
                let step = make_base_step(&plan.hits, true);
                self.invoke_moe_step(&model, 9, &step, &[], &[], &[], &mut next_route, &mut stats)?;
            } else if plan.miss_jobs.is_empty() {
                // All non-hit experts were already prefetched into RAM: zero UFS copy, 1-RPC Method 9
                // with FastRPC cache coherence sync via `plan.miss_ptrs`!
                let mut all_exec = Vec::with_capacity(plan.hits.len() + plan.miss_exec.len());
                all_exec.extend_from_slice(&plan.hits);
                all_exec.extend_from_slice(&plan.miss_exec);
                let step = make_base_step(&all_exec, true);
                self.invoke_moe_step(
                    &model,
                    9,
                    &step,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &mut next_route,
                    &mut stats,
                )?;
            } else if plan.hits.len() < 4 || plan.miss_jobs.len() < 2 {
                // Balanced 1-RPC Method 9: avoids second RPC + 4-HVX imbalance on 1-miss or cold layers!
                let t = moe_prof::start();
                run_miss_jobs(&plan.miss_jobs, slot_stride);
                if let Some(t) = t {
                    moe_prof::DEMAND_SYNC.add(t);
                }
                let mut all_exec = Vec::with_capacity(plan.hits.len() + plan.miss_exec.len());
                all_exec.extend_from_slice(&plan.hits);
                all_exec.extend_from_slice(&plan.miss_exec);
                let step = make_base_step(&all_exec, true);
                self.invoke_moe_step(
                    &model,
                    9,
                    &step,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &mut next_route,
                    &mut stats,
                )?;
            } else {
                // Partial hit: TRUE concurrent Hexagon v75 (Method 14 hits) + ARM64 UFS (misses)!
                let hit_step = make_base_step(&plan.hits, false);
                let t = moe_prof::start();
                if let Some(link) = self.step_link.as_mut() {
                    link.post(14, hit_step.as_bytes(), &self.aux_buf, &[], 0)?;
                    std::thread::scope(|s| run_miss_jobs_in_scope(s, &plan.miss_jobs, slot_stride));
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
                        run_miss_jobs_in_scope(s, &plan.miss_jobs, slot_stride);
                        rpc_handle
                            .join()
                            .map_err(|_| "Method 14 worker thread panicked".to_string())?
                    });
                    rpc_res?;
                }
                if let Some(t) = t {
                    moe_prof::DEMAND_OVERLAP.add(t);
                }

                // Complete ONLY missed/prefetched-sync experts + HC inject + fused next_layer via Method 15!
                let miss_step = make_base_step(&plan.miss_exec, true);
                self.invoke_moe_step(
                    &model,
                    15,
                    &miss_step,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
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
        if self.profile {
            for v in &self.logits {
                self.logits_hash = (self.logits_hash ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
            }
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

            // L+1 Lookahead: submit consensus predicted experts for Layer l+1 to overlap with
            // Layer l's Method 16 MoE chunks + Layer l+1's fused dense trunk!
            if have_la_mixed && l + 1 < cfg.num_hidden_layers {
                let max_cand = (batch * top_k).min(MAX_BATCH_LOOKAHEAD_EXPERTS);
                predict_batch_lookahead_experts(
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
                let _ = self.expert_cache.hint_next_layer_experts(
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
                        run_miss_jobs_opt_in_scope(
                            s,
                            &plan.miss_jobs[first_miss_range],
                            slot_stride,
                        );
                        rpc_handle
                            .join()
                            .map_err(|_| "Method 16 hit thread panicked".to_string())?
                    });
                    rpc_res?;
                    true
                } else {
                    run_miss_jobs_opt(&plan.miss_jobs[first_miss_range], slot_stride);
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
                            run_miss_jobs_opt_in_scope(
                                s,
                                &plan.miss_jobs[r_next],
                                slot_stride,
                            );
                            rpc_handle
                                .join()
                                .map_err(|_| "Method 16 miss thread panicked".to_string())?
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
        for t in 0..b {
            if logits_out[t].len() != vocab {
                logits_out[t].resize(vocab, 0.0f32);
            }
            logits_out[t].copy_from_slice(&self.verify_logits_batch[t * vocab..(t + 1) * vocab]);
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
        for t in 0..b {
            if logits_out[t].len() != vocab {
                logits_out[t].resize(vocab, 0.0f32);
            }
            logits_out[t].copy_from_slice(&self.verify_logits_batch[t * vocab..(t + 1) * vocab]);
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

    /// High-throughput batched expert-grouped MoE prefill (Method 16, up to B=32 tokens/pass;
    /// configurable via `AEGON_HEXAGON_PREFILL_B`, automatically clamped to L2 & cache headroom)
    /// for `.aegon` Q2_G32 models with double-buffered DSP + UFS miss pipelining!
    /// Falls back cleanly to `forward_token` (which still uses Method 14+15 async overlap)
    /// for GGUF models, short prompts (< 4 tokens), or unsupported configs.
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err("context length exceeded".into());
        }

        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hc_hs = cfg.hc_hidden_size();

        let requested_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Q4_PREFILL_MAX_B)
            .clamp(1, Q4_PREFILL_MAX_B);
        let prefill_b = compute_max_prefill_batch(cfg, self.expert_cache.slot_count(), requested_b);
        let can_batch = model.can_batch_method16 && tokens.len() >= 4 && prefill_b >= 4;

        if !can_batch {
            for (i, &tok) in tokens.iter().enumerate() {
                self.forward_token(tok, i + 1 == tokens.len())?;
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
                    self.forward_token(tokens[i], i + 1 == tokens.len())?;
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
        Ok(())
    }
}

impl KvStateHandoff for Qwen4MoeHexagonSession {
    fn handoff_arch(&self) -> &'static str {
        QWEN4_MOE_HANDOFF_ARCH
    }

    /// Export Hexagon `state_ptr` + host-side PLE state into canonical [`HandoffState`]:
    /// - Invokes FastRPC Method 6 `(n_in = 0, n_out = 1)` to flush DSP caches and invalidate CPU D-cache.
    /// - Converts FP32 slot-major KV (`kv_is_fp16 == 0u`) -> canonical FP16 head-major and copies
    ///   DeltaNet `conv`/`s` f32 + linearized PLE state + logits.
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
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
        self.expert_cache.drain_prefetches();
        if self.profile && self.prof_tokens > 0 {
            moe_prof::report("decode");
            self.report_trunk_steps("decode");
            eprintln!("[moe-prof] logits hash {:016x}", self.logits_hash);
            let st = self.expert_cache.stats();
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
        let layout = build_state_and_snap_layout(&cfg, 2048);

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
                ptr: unsafe { slab0.as_mut_ptr().add(off) },
                dsp_va: 0x1000_0000 + off as u32,
            });
        }
        for i in 0..3 {
            let off = i * slot_stride;
            storage.push(ExpertSlotStorage {
                slab_idx: 1,
                offset: off,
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
        let issued = engine.submit_prefetches(&storage, 1, &[3, 7, 11], |eid| {
            let b = &src_blobs[eid as usize];
            Some((
                PrefetchSrc::Mmap {
                    ptr: b.as_ptr() as usize,
                    len: b.len(),
                },
                b.len(),
            ))
        });
        assert_eq!(issued, 3);
        assert_eq!(engine.stats().prefetch_issued, 3);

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
                ptr: unsafe { slab.as_mut_ptr().add(i * slot_stride) },
                dsp_va: 0x3000_0000 + (i * slot_stride) as u32,
            })
            .collect();
        let src = vec![0x55u8; payload_bytes];
        let mut engine = HexagonCacheEngine::new(4, 16, 4, n_slots, slot_stride, 1);

        // Prefetch 2 experts for layer 1
        let _ = engine.submit_prefetches(&storage, 1, &[10, 11], |_| {
            Some((
                PrefetchSrc::Mmap {
                    ptr: src.as_ptr() as usize,
                    len: src.len(),
                },
                src.len(),
            ))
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

    fn dsp_step_desc_ok(d: &Qwen4MoeStepDesc) -> bool {
        if d.top_k > 16 || d.total_top_k > 16 || d.hs > 2048 || d.hc > 4 {
            return false;
        }
        for k in 0..d.top_k as usize {
            if d.exp_slot[k] >= 16 {
                return false;
            }
        }
        if (d.gate_is_q4k == 4 || d.gate_is_q4k == 5) && d.top_k > 0 {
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

    fn prefill_desc_bytes(d: &Qwen4PrefillDesc) -> &[u8; 348] {
        // SAFETY: `Qwen4PrefillDesc` is `#[repr(C)]`, 348 bytes with no padding.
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

        // Homogeneous Q3_G32 (layer 2): gate_is_q4k == 4, Method 16 flag bit 6 (64).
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
        assert_eq!(pref_q3.flags, 1 | 2 | 64);
        assert_eq!(pref_q3.flags & (8 | 64 | 128), 64);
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

        // Method 16 mixed descriptor: flag bit 7 (128), bits 3/6 clear, n_toks[31:30] per group.
        let pref_mix = build_prefill_moe_desc(&en3, 8, hs, hc, inter, 8, 8, 1 | 2);
        assert_eq!(pref_mix.flags, 1 | 2 | 128);
        assert_eq!(pref_mix.flags & (8 | 64 | 128), 128);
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
        run_miss_jobs(&plan1.miss_jobs, slot_stride);
        for (i, &eid) in [0u32, 1u32].iter().enumerate() {
            let dst = unsafe { std::slice::from_raw_parts(plan1.miss_ptrs[i] as *const u8, slot_stride) };
            let src = weights.expert_bytes(0, eid as usize).unwrap();
            assert_eq!(src.len(), len_q2g64);
            assert_eq!(&dst[..len_q2g64], src);
            assert!(dst[len_q2g64..len_q2g64 + 128].iter().all(|&b| b == 0));
        }
        let step1 = build_moe_step_desc(&en0, hs, hc, inter, 2, &plan1.miss_exec);
        let sync1 = plan1.miss_sync_lens.iter().copied().max().unwrap_or(0);
        link.post(9, step1.as_bytes(), &aux, &plan1.miss_vas, sync1).unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 2: hit Q2_G64 (eid 0) + miss Q2_G32 (eid 2) -> sync_bytes == len_q2g32 + 128.
        let plan2 = engine
            .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 2], &[0.5, 0.5])
            .unwrap();
        assert_eq!(plan2.hits.len(), 1);
        assert_eq!(plan2.miss_sync_lens, vec![len_q2g32 + 128]);
        run_miss_jobs(&plan2.miss_jobs, slot_stride);
        let mut all2 = plan2.hits.clone();
        all2.extend_from_slice(&plan2.miss_exec);
        let step2 = build_moe_step_desc(&en0, hs, hc, inter, 2, &all2);
        let sync2 = plan2.miss_sync_lens.iter().copied().max().unwrap_or(0);
        link.post(9, step2.as_bytes(), &aux, &plan2.miss_vas, sync2).unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 3: miss Q2_G32 (eid 3) + miss Q3_G32 (eid 4) -> sync_bytes == len_q3g32 + 128.
        let plan3 = engine
            .plan_decode_layer(&storage, &weights, 0, &en0, &[3, 4], &[0.3, 0.7])
            .unwrap();
        assert_eq!(plan3.miss_sync_lens, vec![len_q2g32 + 128, len_q3g32 + 128]);
        run_miss_jobs(&plan3.miss_jobs, slot_stride);
        // Verify Q3_G32 payload was NOT truncated or zeroed at len_q2g64 / len_q2g32!
        let dst_q3 = unsafe { std::slice::from_raw_parts(plan3.miss_ptrs[1] as *const u8, slot_stride) };
        let src_q3 = weights.expert_bytes(0, 4).unwrap();
        assert_eq!(src_q3.len(), len_q3g32);
        assert_eq!(&dst_q3[..len_q3g32], src_q3);
        assert!(dst_q3[len_q3g32..len_q3g32 + 128].iter().all(|&b| b == 0));
        let step3 = build_moe_step_desc(&en0, hs, hc, inter, 2, &plan3.miss_exec);
        let sync3 = plan3.miss_sync_lens.iter().copied().max().unwrap_or(0);
        link.post(9, step3.as_bytes(), &aux, &plan3.miss_vas, sync3).unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 4: 100% cache hit (eids 0, 4) -> n_sync == 0, sync_bytes == 0.
        let plan4 = engine
            .plan_decode_layer(&storage, &weights, 0, &en0, &[0, 4], &[0.4, 0.6])
            .unwrap();
        assert!(plan4.miss_exec.is_empty() && plan4.miss_vas.is_empty());
        let step4 = build_moe_step_desc(&en0, hs, hc, inter, 2, &plan4.hits);
        link.post(9, step4.as_bytes(), &aux, &[], 0).unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        // Step 5: Async lookahead prefetch of mixed layer 1 [eid 0 (Q2_G64), eid 5 (Q3_G32)]!
        let issued = engine.hint_next_layer_experts(&storage, &weights, 1, &en1, &[0, 5]);
        assert_eq!(issued, 2);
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
        let step5 = build_moe_step_desc(&en1, hs, hc, inter, 2, &plan5.miss_exec);
        let sync5 = plan5.miss_sync_lens.iter().copied().max().unwrap_or(0);
        link.post(9, step5.as_bytes(), &aux, &plan5.miss_vas, sync5).unwrap();
        link.wait(&mut stats, Some(route_out.as_bytes_mut()), &mut []).unwrap();

        drop(link);
        let log = recorded.lock().unwrap();
        assert_eq!(log.len(), 5);
        assert_eq!((log[0].method, log[0].n_sync, log[0].sync_bytes), (9, 2, (len_q2g64 + 128) as u32));
        assert_eq!(log[0].sync_va, plan1.miss_vas);
        assert_eq!(&log[0].step, step1.as_bytes());
        assert_eq!((log[1].method, log[1].n_sync, log[1].sync_bytes), (9, 1, (len_q2g32 + 128) as u32));
        assert_eq!(log[1].sync_va, plan2.miss_vas);
        assert_eq!(&log[1].step, step2.as_bytes());
        assert_eq!((log[2].method, log[2].n_sync, log[2].sync_bytes), (9, 2, (len_q3g32 + 128) as u32));
        assert_eq!(log[2].sync_va, plan3.miss_vas);
        assert_eq!(&log[2].step, step3.as_bytes());
        assert_eq!((log[3].method, log[3].n_sync, log[3].sync_bytes), (9, 0, 0));
        assert!(log[3].sync_va.is_empty());
        assert_eq!(&log[3].step, step4.as_bytes());
        assert_eq!((log[4].method, log[4].n_sync, log[4].sync_bytes), (9, 2, (len_q3g32 + 128) as u32));
        assert_eq!(log[4].sync_va, plan5.miss_vas);
        assert_eq!(&log[4].step, step5.as_bytes());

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
}
