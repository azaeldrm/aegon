//! Persistent 4-HVX + 8 MB VTCM Hexagon v75 Gemma 4 E4B backend.
//!
//! Architecture:
//! - Active 42-layer trunk (~2.17 GB) is partitioned into 6 contiguous `rpcmem` slabs (7 layers / ~360 MB each),
//!   guaranteeing we stay safely inside Hexagon's 32-bit VA space AND matching the exact slab pattern for 35B MoE.
//! - Persistent `rpcmem` KV cache (~52 MB for 24 producer layers up to `max_ctx=2048`).
//! - Runs 7 complete Gemma 4 layers per FastRPC invocation (`6 * 62 us = 0.37 ms` total RPC overhead per token).
//! - Token embeddings (`embed`, `ple`) remain zero-copy mmap'd (6 KB/token random lookup); tied `lm_head` runs on
//!   persistent ARM64 `dotprod` CPU pool (or DSP).

use std::ffi::c_void;
use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::handoff::{
    HandoffPhaseTimings, HandoffState, KvFormat, KvLayerF16, KvLayerQ8, KvStateHandoff, LayerState,
    VhfLayerRef, VhfLayerSpec, VhfTransferView, kv_q8_scale_offset,
};
use aegon_core::quant::{
    f16_to_f32, q3_g32_hi1_offset, q3_g32_scales_offset, q4_g32_scales_offset, quantize_act_q8_g32,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillInput, PrefillRow, PrefillSpan, flatten_spans, spans_len};
use aegon_core::weights::WeightSource;
use aegon_cpu::kernels::gemv_view_pool;
use crate::{grow_zeroed, rmsnorm_exact as rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{DspResourceLease, FastRpc, RemoteArg, RemoteBuf};
use crate::{
    HEXAGON_DENSE_MAPPED_RPCMEM_BYTES, MAT_DTYPE_Q3_G32, MAT_DTYPE_Q4_G32, alloc_dsp_mat,
    binary_search_max_ctx, compute_dsp_dynamic_va_reserve_generic, copy_dsp_mat_striped,
    copy_q8g32_planes_to_hex_buf, copy_q8g32_u16sc_to_hex_buf, dequantize_hex_q8_buf_to_f16,
    dequantize_q8g32_row_to_f32, dsp_va_reserve_env_override_mb, export_hex_q8_buf_to_planes,
    hex_kv_format_from_env, hex_kv_format_to_dsp_u32, hex_kv_tensor_bytes, hex_speculative_enabled,
    hvx_stripe_enabled, mat_dtype_at, mat_is_striped, max_ctx_ceiling, merge_group_had,
    pack_had_log2, pack_mat_dtype, pack_mat_striped, quantize_f16_to_hex_q8_buf, should_stripe_mat,
};

const MAX_SLAB_LAYERS: usize = 16;
const LAYERS_PER_SLAB: usize = 7; // 42 / 7 = 6 slabs (~360 MB each)

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LayerDesc {
    layer_idx: u32,
    is_sliding: u32,
    is_kv_shared: u32,
    kv_cache_idx: u32,
    head_dim: u32,
    q_dim: u32,
    kv_dim: u32,
    kv_capacity: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    layer_scalar: f32,
    in_norm_off: u32,
    post_attn_norm_off: u32,
    pre_ffn_norm_off: u32,
    post_ffn_norm_off: u32,
    post_ple_norm_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    gate_qs_off: u32,
    gate_sc_off: u32,
    up_qs_off: u32,
    up_sc_off: u32,
    down_qs_off: u32,
    down_sc_off: u32,
    ple_gate_qs_off: u32,
    ple_gate_sc_off: u32,
    ple_proj_qs_off: u32,
    ple_proj_sc_off: u32,
    q3_mask: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    gate_hi_off: u32,
    up_hi_off: u32,
    down_hi_off: u32,
    ple_gate_hi_off: u32,
    ple_proj_hi_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
}
const _: () = assert!(std::mem::size_of::<LayerDesc>() == 192);

#[repr(C)]
#[derive(Clone, Copy)]
struct SlabDesc {
    num_layers: u32,
    pos: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ple_dim: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    kv_dsp_va: u32,
    sliding_window: u32,
    kv_format: u32,
    layers: [LayerDesc; MAX_SLAB_LAYERS],
}
const _: () = assert!(std::mem::size_of::<SlabDesc>() == 48 + MAX_SLAB_LAYERS * 192);

struct RpcSlab {
    ptr: *mut u8,
    size: usize,
    dsp_va: u64,
    start_layer: usize,
    end_layer: usize,
    desc_template: SlabDesc,
}

unsafe impl Send for RpcSlab {}
unsafe impl Sync for RpcSlab {}

pub struct Gemma4HexagonModel {
    pub weights: WeightSource,
    pub cfg: Gemma4Config,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    pub dsp_threads: u32,
    pub power_vote_mask: u32,
    pub hmx_on: bool,
    dsp_lease: DspResourceLease,
    slabs: Vec<RpcSlab>,
    lm_head_ptr: *mut u8,
    lm_head_size: usize,
    lm_head_dsp_va: u64,
    lm_head_sc_off: u32,
    lm_head_hi_off: u32,
    lm_head_is_q3: bool,
    pub(crate) lm_head_striped: bool,
    ple_mp_ptr: *mut u8,
    ple_mp_size: usize,
    ple_mp_dsp_va: u64,
    ple_mp_sc_off: u32,
    ple_mp_hi_off: u32,
    ple_mp_is_q3: bool,
    ple_mp_striped: bool,
    meta_ptr: *mut u8,
    meta_size: usize,
    meta_dsp_va: u64,
    meta_final_norm_off: u32,
    meta_ple_norm_off: u32,
    kv_layout: Vec<HexagonKvLayerDesc>,
    kv_total_bytes: usize,
    kv_format: KvFormat,
    max_ctx: usize,
    final_norm: Vec<f32>,
    ple_proj_norm: Vec<f32>,
    inv_freq_sliding: Vec<f32>,
    inv_freq_full: Vec<f32>,
    ple_random: bool,
}

/// Per-producer-layer KV cache byte layout inside Hexagon `rpcmem` (`kv_ptr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HexagonKvLayerDesc {
    pub k_off: usize,
    pub v_off: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub cap: usize,
    pub sliding: bool,
    pub format: KvFormat,
}

impl HexagonKvLayerDesc {
    /// Byte length of the K (or V) tensor for this layer.
    #[inline]
    pub fn tensor_bytes(&self) -> usize {
        hex_kv_tensor_bytes(self.format, false, self.n_kv, self.cap, self.head_dim)
    }

    /// Byte offset of FP16 scales within one K (or V) tensor when `format == KvFormat::Q8G32`.
    #[inline]
    pub fn scale_offset(&self) -> usize {
        kv_q8_scale_offset(self.n_kv, self.cap, self.head_dim)
    }
}

/// Compute the exact Hexagon `rpcmem` KV cache layout for Gemma 4 producer layers
/// (`0..cfg.first_kv_shared_layer()`) using `fmt`.
pub fn compute_gemma4_hexagon_kv_layout_with_format(
    cfg: &Gemma4Config,
    max_ctx: usize,
    fmt: KvFormat,
) -> (Vec<HexagonKvLayerDesc>, usize) {
    let first_shared = cfg.first_kv_shared_layer();
    let n_kv = cfg.num_key_value_heads;
    let mut layout = Vec::with_capacity(first_shared);
    let mut kv_cursor = 0u64;
    for l in 0..first_shared {
        let sliding = cfg.layer_types[l] == LayerType::Sliding;
        let cap = if sliding {
            (cfg.sliding_window + 32).min(max_ctx)
        } else {
            max_ctx
        };
        let head_dim = cfg.layer_head_dim(l);
        let bytes = hex_kv_tensor_bytes(fmt, false, n_kv, cap, head_dim) as u64;
        kv_cursor = align_up(kv_cursor, DATA_ALIGN);
        let k_off = kv_cursor as usize;
        kv_cursor += bytes;
        kv_cursor = align_up(kv_cursor, DATA_ALIGN);
        let v_off = kv_cursor as usize;
        kv_cursor += bytes;
        layout.push(HexagonKvLayerDesc {
            k_off,
            v_off,
            n_kv,
            head_dim,
            cap,
            sliding,
            format: fmt,
        });
    }
    let kv_total_bytes = align_up(kv_cursor, 4096) as usize;
    (layout, kv_total_bytes)
}

/// Compute the exact Hexagon `rpcmem` KV cache layout for Gemma 4 producer layers
/// (`0..cfg.first_kv_shared_layer()`) in legacy `F16` (`Vhf`) format.
pub fn compute_gemma4_hexagon_kv_layout(
    cfg: &Gemma4Config,
    max_ctx: usize,
) -> (Vec<HexagonKvLayerDesc>, usize) {
    compute_gemma4_hexagon_kv_layout_with_format(cfg, max_ctx, KvFormat::F16)
}

/// Pack linear IEEE-754 FP16 elements (`src.len() % 64 == 0`) into Hexagon HVX zero-shuffle
/// `Vhf` bytes (`hvx_store_f32_as_vhf` in `dsp/aegon_dsp/aegon_dsp_skel.c`).
///
/// Within each 64-element (128-byte) HVX vector:
/// - `src[k]` (`0..32`) -> even halfword `2*k` (`.lo` of `Q6_Wqf32_vmpy_VhfVhf`)
/// - `src[32 + k]` (`0..32`) -> odd halfword `2*k + 1` (`.hi` of `Q6_Wqf32_vmpy_VhfVhf`)
#[inline]
pub fn pack_linear_f16_to_hvx_vhf(src: &[u16], dst_bytes: &mut [u8]) {
    debug_assert_eq!(src.len() % 64, 0);
    debug_assert_eq!(dst_bytes.len(), src.len() * 2);
    for (s64, d128) in src.chunks_exact(64).zip(dst_bytes.chunks_exact_mut(128)) {
        let lo = &s64[..32];
        let hi = &s64[32..64];
        for (k, out4) in d128.chunks_exact_mut(4).enumerate() {
            let w = (lo[k] as u32) | ((hi[k] as u32) << 16);
            out4.copy_from_slice(&w.to_le_bytes());
        }
    }
}

/// Unpack Hexagon HVX zero-shuffle `Vhf` bytes (`dst.len() % 64 == 0`) back to linear FP16 `u16`s.
/// Exact inverse of [`pack_linear_f16_to_hvx_vhf`].
#[inline]
pub fn unpack_hvx_vhf_to_linear_f16(src_bytes: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 64, 0);
    debug_assert_eq!(src_bytes.len(), dst.len() * 2);
    for (s128, d64) in src_bytes.chunks_exact(128).zip(dst.chunks_exact_mut(64)) {
        let (lo, hi) = d64.split_at_mut(32);
        for (k, in4) in s128.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([in4[0], in4[1], in4[2], in4[3]]);
            lo[k] = w as u16;
            hi[k] = (w >> 16) as u16;
        }
    }
}

fn import_one_head_to_hex_slice(
    src_kv: &[u16],
    src_cap: usize,
    src_sliding: bool,
    desc: &HexagonKvLayerDesc,
    head: usize,
    pos: usize,
    dst: &mut [u8],
) {
    if pos == 0 {
        return;
    }
    let hd = desc.head_dim;
    let same_layout = src_cap == desc.cap && src_sliding == desc.sliding;
    if same_layout {
        let live_slots = if desc.sliding { pos.min(desc.cap) } else { pos };
        let elems = live_slots * hd;
        let so = head * src_cap * hd;
        pack_linear_f16_to_hvx_vhf(&src_kv[so..so + elems], &mut dst[..elems * 2]);
        return;
    }
    if !desc.sliding && !src_sliding {
        let elems = pos * hd;
        let so = head * src_cap * hd;
        pack_linear_f16_to_hvx_vhf(&src_kv[so..so + elems], &mut dst[..elems * 2]);
        return;
    }
    let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
    let start = if desc.sliding {
        src_start.max(pos.saturating_sub(desc.cap))
    } else {
        src_start
    };
    for p in start..pos {
        let ss = if src_sliding { p % src_cap } else { p };
        let ds = if desc.sliding { p % desc.cap } else { p };
        let so = (head * src_cap + ss) * hd;
        let db = ds * hd * 2;
        pack_linear_f16_to_hvx_vhf(&src_kv[so..so + hd], &mut dst[db..db + hd * 2]);
    }
}

fn import_one_layer_to_hex_slices(
    src: &KvLayerF16,
    desc: &HexagonKvLayerDesc,
    pos: usize,
    k_dst: &mut [u8],
    v_dst: &mut [u8],
) {
    let head_bytes = desc.cap * desc.head_dim * 2;
    for (h, (kh, vh)) in k_dst
        .chunks_exact_mut(head_bytes)
        .zip(v_dst.chunks_exact_mut(head_bytes))
        .enumerate()
    {
        import_one_head_to_hex_slice(&src.k, src.cap, src.sliding, desc, h, pos, kh);
        import_one_head_to_hex_slice(&src.v, src.cap, src.sliding, desc, h, pos, vh);
    }
}

/// Pure byte-buffer import of a Gemma 4 [`HandoffState`] into Hexagon `rpcmem` KV bytes.
/// Validates all invariants before modifying `kv_buf` (leaves `kv_buf` untouched on error).
pub fn import_gemma4_kv_to_hexagon_buf(
    st: &HandoffState,
    layout: &[HexagonKvLayerDesc],
    max_ctx: usize,
    sliding_window: usize,
    vocab_size: usize,
    kv_buf: &mut [u8],
) -> Result<(), String> {
    if st.arch != "gemma4" {
        return Err(format!("gemma4 hexagon import: arch mismatch {:?} != \"gemma4\"", st.arch));
    }
    if st.pos > max_ctx {
        return Err(format!("gemma4 hexagon import: pos {} exceeds max_ctx {}", st.pos, max_ctx));
    }
    if !st.logits.is_empty() && st.logits.len() != vocab_size {
        return Err(format!(
            "gemma4 hexagon import: logits len {} != vocab_size {}",
            st.logits.len(),
            vocab_size
        ));
    }
    if st.layers.len() != layout.len() {
        return Err(format!(
            "gemma4 hexagon import: layers len {} != producer count {}",
            st.layers.len(),
            layout.len()
        ));
    }

    for (l, (ls, desc)) in st.layers.iter().zip(layout.iter()).enumerate() {
        if desc.head_dim == 0 || desc.head_dim % 64 != 0 {
            return Err(format!(
                "gemma4 hexagon import: layer {l} head_dim {} must be a positive multiple of 64",
                desc.head_dim
            ));
        }
        let (src_n_kv, src_hd, src_cap, src_sliding) = match (desc.format, ls) {
            (KvFormat::F16, LayerState::Kv(src)) | (KvFormat::Q8G32, LayerState::Kv(src)) => {
                let src_expected = src.n_kv * src.cap * src.head_dim;
                if src.k.len() != src_expected || src.v.len() != src_expected {
                    return Err(format!(
                        "gemma4 hexagon import: layer {l} k/v len ({},{}) != expected {}",
                        src.k.len(),
                        src.v.len(),
                        src_expected
                    ));
                }
                (src.n_kv, src.head_dim, src.cap, src.sliding)
            }
            (KvFormat::Q8G32, LayerState::KvQ8(src)) => {
                let src_expected = src.n_kv * src.cap * src.head_dim;
                let sc_expected = src_expected / 32;
                if src.k.len() != src_expected
                    || src.v.len() != src_expected
                    || src.k_sc.len() != sc_expected
                    || src.v_sc.len() != sc_expected
                {
                    return Err(format!(
                        "gemma4 hexagon import: layer {l} q8 k/v/sc len ({},{},{},{}) != expected ({src_expected},{sc_expected})",
                        src.k.len(),
                        src.v.len(),
                        src.k_sc.len(),
                        src.v_sc.len(),
                    ));
                }
                (src.n_kv, src.head_dim, src.cap, src.sliding)
            }
            (KvFormat::F16, LayerState::KvQ8(_)) => {
                return Err(format!(
                    "gemma4 hexagon import: layer {l} is LayerState::KvQ8 but target KV format is F16"
                ));
            }
            (_, _) => {
                return Err(format!(
                    "gemma4 hexagon import: layer {l} is not a compatible KV LayerState"
                ));
            }
        };
        if src_n_kv != desc.n_kv || src_hd != desc.head_dim {
            return Err(format!(
                "gemma4 hexagon import: layer {l} shape mismatch src=({src_n_kv},{src_hd}) dst=({},{})",
                desc.n_kv, desc.head_dim
            ));
        }
        let layer_bytes = desc.tensor_bytes();
        if desc.k_off.checked_add(layer_bytes).map_or(true, |end| end > kv_buf.len())
            || desc.v_off.checked_add(layer_bytes).map_or(true, |end| end > kv_buf.len())
        {
            return Err(format!(
                "gemma4 hexagon import: layer {l} offsets ({}, {}) + {} exceed kv_buf len {}",
                desc.k_off,
                desc.v_off,
                layer_bytes,
                kv_buf.len()
            ));
        }
        if !desc.sliding {
            if st.pos > desc.cap {
                return Err(format!(
                    "gemma4 hexagon import: full layer {l} pos {} > dst cap {}",
                    st.pos, desc.cap
                ));
            }
            if st.pos > src_cap {
                return Err(format!(
                    "gemma4 hexagon import: full layer {l} pos {} > src cap {src_cap}",
                    st.pos
                ));
            }
        } else if src_sliding {
            if st.pos > src_cap && src_cap < sliding_window {
                return Err(format!(
                    "gemma4 hexagon import: sliding layer {l} src cap {src_cap} < sliding_window {sliding_window} at pos {}",
                    st.pos
                ));
            }
        } else if st.pos > src_cap {
            return Err(format!(
                "gemma4 hexagon import: sliding layer {l} linear src cap {src_cap} < pos {}",
                st.pos
            ));
        }
    }

    let pos = st.pos;
    if pos == 0 || layout.is_empty() {
        return Ok(());
    }

    // Check monotonic non-overlapping layout (true for `compute_gemma4_hexagon_kv_layout`) so we
    // can split `kv_buf` into disjoint mutable slices and parallelize safely with `thread::scope`.
    let monotonic = {
        let mut cur = 0usize;
        let mut ok = true;
        for d in layout {
            let b = d.tensor_bytes();
            if d.k_off < cur || d.v_off < d.k_off + b {
                ok = false;
                break;
            }
            cur = d.v_off + b;
        }
        ok
    };

    if monotonic {
        enum Task<'a> {
            F16Contiguous {
                src: &'a [u16],
                dst: &'a mut [u8],
            },
            F16Remap {
                src: &'a [u16],
                src_cap: usize,
                src_sliding: bool,
                desc: HexagonKvLayerDesc,
                head: usize,
                dst: &'a mut [u8],
            },
            Q8FromF16 {
                src: &'a [u16],
                src_cap: usize,
                src_sliding: bool,
                desc: HexagonKvLayerDesc,
                dst: &'a mut [u8],
            },
            Q8FromQ8 {
                src_q: &'a [u8],
                src_sc: &'a [u16],
                src_cap: usize,
                src_sliding: bool,
                desc: HexagonKvLayerDesc,
                dst: &'a mut [u8],
            },
        }
        const SLOT_CHUNK: usize = 512;
        let mut small = Vec::with_capacity(layout.len() * 4);
        let mut big = Vec::new();
        let mut rem = kv_buf;
        let mut cur = 0usize;
        for (ls, &desc) in st.layers.iter().zip(layout.iter()) {
            let b = desc.tensor_bytes();
            let (_, r0) = rem.split_at_mut(desc.k_off - cur);
            let (k_dst, r1) = r0.split_at_mut(b);
            let (_, r2) = r1.split_at_mut(desc.v_off - (desc.k_off + b));
            let (v_dst, r3) = r2.split_at_mut(b);
            rem = r3;
            cur = desc.v_off + b;

            let target = if desc.sliding { &mut small } else { &mut big };
            match (desc.format, ls) {
                (KvFormat::F16, LayerState::Kv(src)) => {
                    let hd = desc.head_dim;
                    let head_bytes = desc.cap * hd * 2;
                    let direct_contiguous = (src.cap == desc.cap && src.sliding == desc.sliding)
                        || (!desc.sliding && !src.sliding);
                    let live_slots = if desc.sliding { pos.min(desc.cap) } else { pos };

                    for (src_all, dst_all) in [(src.k.as_slice(), k_dst), (src.v.as_slice(), v_dst)] {
                        for (h, dst_h) in dst_all.chunks_exact_mut(head_bytes).enumerate() {
                            if direct_contiguous {
                                let so = h * src.cap * hd;
                                let mut d_rem = &mut dst_h[..live_slots * hd * 2];
                                let mut s0 = 0usize;
                                while s0 < live_slots {
                                    let chunk = (live_slots - s0).min(SLOT_CHUNK);
                                    let elems = chunk * hd;
                                    let (d_c, d_rest) = d_rem.split_at_mut(elems * 2);
                                    d_rem = d_rest;
                                    target.push(Task::F16Contiguous {
                                        src: &src_all[so + s0 * hd..so + (s0 + chunk) * hd],
                                        dst: d_c,
                                    });
                                    s0 += chunk;
                                }
                            } else {
                                target.push(Task::F16Remap {
                                    src: src_all,
                                    src_cap: src.cap,
                                    src_sliding: src.sliding,
                                    desc,
                                    head: h,
                                    dst: dst_h,
                                });
                            }
                        }
                    }
                }
                (KvFormat::Q8G32, LayerState::Kv(src)) => {
                    target.push(Task::Q8FromF16 {
                        src: &src.k,
                        src_cap: src.cap,
                        src_sliding: src.sliding,
                        desc,
                        dst: k_dst,
                    });
                    target.push(Task::Q8FromF16 {
                        src: &src.v,
                        src_cap: src.cap,
                        src_sliding: src.sliding,
                        desc,
                        dst: v_dst,
                    });
                }
                (KvFormat::Q8G32, LayerState::KvQ8(src)) => {
                    target.push(Task::Q8FromQ8 {
                        src_q: &src.k,
                        src_sc: &src.k_sc,
                        src_cap: src.cap,
                        src_sliding: src.sliding,
                        desc,
                        dst: k_dst,
                    });
                    target.push(Task::Q8FromQ8 {
                        src_q: &src.v,
                        src_sc: &src.v_sc,
                        src_cap: src.cap,
                        src_sliding: src.sliding,
                        desc,
                        dst: v_dst,
                    });
                }
                _ => unreachable!(),
            }
        }
        small.append(&mut big);

        let run_task = |t: Task<'_>| match t {
            Task::F16Contiguous { src, dst } => pack_linear_f16_to_hvx_vhf(src, dst),
            Task::F16Remap { src, src_cap, src_sliding, desc, head, dst } => {
                import_one_head_to_hex_slice(src, src_cap, src_sliding, &desc, head, pos, dst);
            }
            Task::Q8FromF16 { src, src_cap, src_sliding, desc, dst } => {
                quantize_f16_to_hex_q8_buf(
                    src,
                    desc.n_kv,
                    desc.head_dim,
                    src_cap,
                    src_sliding,
                    desc.cap,
                    desc.sliding,
                    pos,
                    dst,
                );
            }
            Task::Q8FromQ8 { src_q, src_sc, src_cap, src_sliding, desc, dst } => {
                copy_q8g32_u16sc_to_hex_buf(
                    src_q,
                    src_sc,
                    desc.n_kv,
                    desc.head_dim,
                    src_cap,
                    src_sliding,
                    desc.cap,
                    desc.sliding,
                    pos,
                    dst,
                );
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(small.len().max(1));
        if n_threads <= 1 {
            for t in small {
                run_task(t);
            }
        } else {
            let mut buckets: Vec<Vec<Task<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
            let mut loads = vec![0usize; n_threads];
            for t in small.into_iter().rev() {
                let w = match &t {
                    Task::F16Contiguous { src, .. } => src.len(),
                    Task::F16Remap { desc, .. } => pos.min(desc.cap) * desc.head_dim,
                    Task::Q8FromF16 { desc, .. } | Task::Q8FromQ8 { desc, .. } => {
                        desc.n_kv * pos.min(desc.cap) * desc.head_dim
                    }
                };
                let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
                loads[bi] += w;
                buckets[bi].push(t);
            }
            std::thread::scope(|s| {
                for bucket in buckets {
                    s.spawn(move || {
                        for t in bucket {
                            run_task(t);
                        }
                    });
                }
            });
        }
    } else {
        for (ls, desc) in st.layers.iter().zip(layout.iter()) {
            let b = desc.tensor_bytes();
            let (k_dst, v_dst) = if desc.k_off < desc.v_off {
                let (head, tail) = kv_buf.split_at_mut(desc.v_off);
                (&mut head[desc.k_off..desc.k_off + b], &mut tail[..b])
            } else {
                let (head, tail) = kv_buf.split_at_mut(desc.k_off);
                (&mut tail[..b], &mut head[desc.v_off..desc.v_off + b])
            };
            match (desc.format, ls) {
                (KvFormat::F16, LayerState::Kv(src)) => {
                    import_one_layer_to_hex_slices(src, desc, pos, k_dst, v_dst);
                }
                (KvFormat::Q8G32, LayerState::Kv(src)) => {
                    quantize_f16_to_hex_q8_buf(
                        &src.k, desc.n_kv, desc.head_dim, src.cap, src.sliding, desc.cap, desc.sliding, pos, k_dst,
                    );
                    quantize_f16_to_hex_q8_buf(
                        &src.v, desc.n_kv, desc.head_dim, src.cap, src.sliding, desc.cap, desc.sliding, pos, v_dst,
                    );
                }
                (KvFormat::Q8G32, LayerState::KvQ8(src)) => {
                    copy_q8g32_u16sc_to_hex_buf(
                        &src.k, &src.k_sc, desc.n_kv, desc.head_dim, src.cap, src.sliding, desc.cap, desc.sliding, pos, k_dst,
                    );
                    copy_q8g32_u16sc_to_hex_buf(
                        &src.v, &src.v_sc, desc.n_kv, desc.head_dim, src.cap, src.sliding, desc.cap, desc.sliding, pos, v_dst,
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    Ok(())
}

/// Pure host-testable zero-conversion import of a pre-packed [`VhfTransferView`] into Gemma 4
/// Hexagon `rpcmem` KV bytes (`kv_buf`).
///
/// Validates all shapes, caps, and bounds before touching `kv_buf` (leaves `kv_buf` untouched
/// on error). When the GPU export shader has already remapped SWA rings to Hexagon's slot order
/// (`src_cap == desc.cap && src_sliding == desc.sliding`, or linear full attention), each live
/// contiguous head/tensor region is transferred with a single `memcpy`.
pub fn import_gemma4_vhf_to_hexagon_buf(
    view: &VhfTransferView<'_>,
    layout: &[HexagonKvLayerDesc],
    max_ctx: usize,
    sliding_window: usize,
    vocab_size: usize,
    kv_buf: &mut [u8],
) -> Result<(), String> {
    if view.arch != "gemma4" {
        return Err(format!("gemma4 hexagon vhf import: arch mismatch {:?} != \"gemma4\"", view.arch));
    }
    if view.pos > max_ctx {
        return Err(format!("gemma4 hexagon vhf import: pos {} exceeds max_ctx {}", view.pos, max_ctx));
    }
    if !view.logits.is_empty() && view.logits.len() != vocab_size {
        return Err(format!(
            "gemma4 hexagon vhf import: logits len {} != vocab_size {}",
            view.logits.len(),
            vocab_size
        ));
    }
    if view.layers.len() != layout.len() {
        return Err(format!(
            "gemma4 hexagon vhf import: layers len {} != producer count {}",
            view.layers.len(),
            layout.len()
        ));
    }

    let pos = view.pos;
    for (l, (ls, desc)) in view.layers.iter().zip(layout.iter()).enumerate() {
        if desc.head_dim == 0 || desc.head_dim % 64 != 0 {
            return Err(format!(
                "gemma4 hexagon vhf import: layer {l} head_dim {} must be a positive multiple of 64",
                desc.head_dim
            ));
        }
        let (n_kv, head_dim, src_cap, head_stride_slots, live_slots, src_sliding) =
            match (desc.format, ls) {
                (
                    KvFormat::F16,
                    &VhfLayerRef::Kv {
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
                    let min_bytes = n_kv * head_stride_slots * head_dim * 2;
                    if k.len() < min_bytes || v.len() < min_bytes {
                        return Err(format!(
                            "gemma4 hexagon vhf import: layer {l} k/v bytes ({},{}) < expected {min_bytes}",
                            k.len(),
                            v.len()
                        ));
                    }
                    (n_kv, head_dim, cap, head_stride_slots, live_slots, sliding)
                }
                (
                    KvFormat::Q8G32,
                    &VhfLayerRef::KvQ8 {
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
                    let min_q = n_kv * head_stride_slots * head_dim;
                    let min_sc = n_kv * head_stride_slots * (head_dim / 32) * 2;
                    if k.len() < min_q || v.len() < min_q || k_sc.len() < min_sc || v_sc.len() < min_sc {
                        return Err(format!(
                            "gemma4 hexagon vhf import: layer {l} q8 bytes (k={},v={},k_sc={},v_sc={}) < expected (q={min_q}, sc={min_sc})",
                            k.len(),
                            v.len(),
                            k_sc.len(),
                            v_sc.len(),
                        ));
                    }
                    (n_kv, head_dim, cap, head_stride_slots, live_slots, sliding)
                }
                (KvFormat::Q8G32, VhfLayerRef::Kv { .. }) => {
                    return Err(format!(
                        "gemma4 hexagon vhf import: layer {l} format mismatch (got VhfLayerRef::Kv F16, target expects Q8G32)"
                    ));
                }
                (KvFormat::F16, VhfLayerRef::KvQ8 { .. }) => {
                    return Err(format!(
                        "gemma4 hexagon vhf import: layer {l} format mismatch (got VhfLayerRef::KvQ8, target expects F16)"
                    ));
                }
                (_, _) => {
                    return Err(format!(
                        "gemma4 hexagon vhf import: layer {l} is not a KV view matching {:?}",
                        desc.format
                    ));
                }
            };
        if n_kv != desc.n_kv || head_dim != desc.head_dim {
            return Err(format!(
                "gemma4 hexagon vhf import: layer {l} shape mismatch src=({n_kv},{head_dim}) dst=({},{})",
                desc.n_kv, desc.head_dim
            ));
        }
        let need_src_slots = if src_sliding { pos.min(src_cap) } else { pos };
        if live_slots < need_src_slots || head_stride_slots < live_slots {
            return Err(format!(
                "gemma4 hexagon vhf import: layer {l} live_slots={live_slots} stride={head_stride_slots} < need={need_src_slots}"
            ));
        }
        let layer_bytes = desc.tensor_bytes();
        if desc.k_off.checked_add(layer_bytes).map_or(true, |end| end > kv_buf.len())
            || desc.v_off.checked_add(layer_bytes).map_or(true, |end| end > kv_buf.len())
        {
            return Err(format!(
                "gemma4 hexagon vhf import: layer {l} offsets ({}, {}) + {} exceed kv_buf len {}",
                desc.k_off,
                desc.v_off,
                layer_bytes,
                kv_buf.len()
            ));
        }
        if !desc.sliding {
            if pos > desc.cap {
                return Err(format!("gemma4 hexagon vhf import: full layer {l} pos {pos} > dst cap {}", desc.cap));
            }
            if pos > src_cap {
                return Err(format!("gemma4 hexagon vhf import: full layer {l} pos {pos} > src cap {src_cap}"));
            }
        } else if src_sliding {
            if pos > src_cap && src_cap < sliding_window {
                return Err(format!(
                    "gemma4 hexagon vhf import: sliding layer {l} src cap {src_cap} < sliding_window {sliding_window} at pos {pos}"
                ));
            }
        } else if pos > src_cap {
            return Err(format!(
                "gemma4 hexagon vhf import: sliding layer {l} linear src cap {src_cap} < pos {pos}"
            ));
        }
    }

    if pos == 0 || layout.is_empty() {
        return Ok(());
    }

    let copy_one_tensor_f16 = |src: &[u8],
                               src_cap: usize,
                               src_stride: usize,
                               src_sliding: bool,
                               desc: &HexagonKvLayerDesc,
                               dst: &mut [u8]| {
        let row_bytes = desc.head_dim * 2;
        let same_slot_order = (src_cap == desc.cap && src_sliding == desc.sliding)
            || (!desc.sliding && !src_sliding);
        let live_slots = if desc.sliding { pos.min(desc.cap) } else { pos };
        if same_slot_order {
            if desc.n_kv == 1 || (live_slots == desc.cap && src_stride == desc.cap) {
                let bytes = desc.n_kv * live_slots * row_bytes;
                dst[..bytes].copy_from_slice(&src[..bytes]);
            } else {
                let copy_bytes = live_slots * row_bytes;
                for h in 0..desc.n_kv {
                    let so = h * src_stride * row_bytes;
                    let d_o = h * desc.cap * row_bytes;
                    dst[d_o..d_o + copy_bytes].copy_from_slice(&src[so..so + copy_bytes]);
                }
            }
        } else {
            let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
            let start = if desc.sliding { src_start.max(pos.saturating_sub(desc.cap)) } else { src_start };
            for h in 0..desc.n_kv {
                let s_head = h * src_stride * row_bytes;
                let d_head = h * desc.cap * row_bytes;
                for p in start..pos {
                    let ss = if src_sliding { p % src_cap } else { p };
                    let ds = if desc.sliding { p % desc.cap } else { p };
                    let so = s_head + ss * row_bytes;
                    let d_o = d_head + ds * row_bytes;
                    dst[d_o..d_o + row_bytes].copy_from_slice(&src[so..so + row_bytes]);
                }
            }
        }
    };

    let monotonic = {
        let mut cur = 0usize;
        let mut ok = true;
        for d in layout {
            let b = d.tensor_bytes();
            if d.k_off < cur || d.v_off < d.k_off + b {
                ok = false;
                break;
            }
            cur = d.v_off + b;
        }
        ok
    };

    if monotonic {
        enum CopyJob<'a> {
            F16 {
                src: &'a [u8],
                src_cap: usize,
                src_stride: usize,
                src_sliding: bool,
                desc: HexagonKvLayerDesc,
                dst: &'a mut [u8],
            },
            Q8 {
                src_q: &'a [u8],
                src_sc: &'a [u8],
                src_cap: usize,
                src_stride: usize,
                src_sliding: bool,
                desc: HexagonKvLayerDesc,
                dst: &'a mut [u8],
            },
        }
        let mut jobs = Vec::with_capacity(layout.len() * 2);
        let mut rem = kv_buf;
        let mut cur = 0usize;
        for (ls, &desc) in view.layers.iter().zip(layout.iter()) {
            let b = desc.tensor_bytes();
            let (_, r0) = rem.split_at_mut(desc.k_off - cur);
            let (k_dst, r1) = r0.split_at_mut(b);
            let (_, r2) = r1.split_at_mut(desc.v_off - (desc.k_off + b));
            let (v_dst, r3) = r2.split_at_mut(b);
            rem = r3;
            cur = desc.v_off + b;
            match ls {
                &VhfLayerRef::Kv { cap, head_stride_slots, sliding, k, v, .. } => {
                    jobs.push(CopyJob::F16 { src: k, src_cap: cap, src_stride: head_stride_slots, src_sliding: sliding, desc, dst: k_dst });
                    jobs.push(CopyJob::F16 { src: v, src_cap: cap, src_stride: head_stride_slots, src_sliding: sliding, desc, dst: v_dst });
                }
                &VhfLayerRef::KvQ8 { cap, head_stride_slots, sliding, k, v, k_sc, v_sc, .. } => {
                    jobs.push(CopyJob::Q8 { src_q: k, src_sc: k_sc, src_cap: cap, src_stride: head_stride_slots, src_sliding: sliding, desc, dst: k_dst });
                    jobs.push(CopyJob::Q8 { src_q: v, src_sc: v_sc, src_cap: cap, src_stride: head_stride_slots, src_sliding: sliding, desc, dst: v_dst });
                }
                _ => unreachable!(),
            }
        }

        let total_live_bytes: usize = layout
            .iter()
            .map(|d| {
                let live = if d.sliding { pos.min(d.cap) } else { pos };
                2 * hex_kv_tensor_bytes(d.format, false, d.n_kv, live, d.head_dim)
            })
            .sum();
        let n_threads = if total_live_bytes >= 2 * 1024 * 1024 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(4)
                .min(jobs.len().max(1))
        } else {
            1
        };

        let run_job = |j: CopyJob<'_>| match j {
            CopyJob::F16 { src, src_cap, src_stride, src_sliding, desc, dst } => {
                copy_one_tensor_f16(src, src_cap, src_stride, src_sliding, &desc, dst);
            }
            CopyJob::Q8 { src_q, src_sc, src_cap, src_stride, src_sliding, desc, dst } => {
                copy_q8g32_planes_to_hex_buf(
                    src_q,
                    src_sc,
                    desc.n_kv,
                    desc.head_dim,
                    src_cap,
                    src_stride,
                    src_sliding,
                    desc.cap,
                    desc.sliding,
                    pos,
                    dst,
                );
            }
        };

        if n_threads <= 1 {
            for j in jobs {
                run_job(j);
            }
        } else {
            let mut buckets: Vec<Vec<CopyJob<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
            let mut loads = vec![0usize; n_threads];
            for j in jobs {
                let d = match &j {
                    CopyJob::F16 { desc, .. } | CopyJob::Q8 { desc, .. } => desc,
                };
                let w = d.n_kv * (if d.sliding { pos.min(d.cap) } else { pos }) * d.head_dim;
                let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
                loads[bi] += w;
                buckets[bi].push(j);
            }
            std::thread::scope(|s| {
                for bucket in buckets {
                    s.spawn(move || {
                        for j in bucket {
                            run_job(j);
                        }
                    });
                }
            });
        }
    } else {
        for (ls, desc) in view.layers.iter().zip(layout.iter()) {
            let b = desc.tensor_bytes();
            match ls {
                &VhfLayerRef::Kv { cap, head_stride_slots, sliding, k, v, .. } => {
                    copy_one_tensor_f16(k, cap, head_stride_slots, sliding, desc, &mut kv_buf[desc.k_off..desc.k_off + b]);
                    copy_one_tensor_f16(v, cap, head_stride_slots, sliding, desc, &mut kv_buf[desc.v_off..desc.v_off + b]);
                }
                &VhfLayerRef::KvQ8 { cap, head_stride_slots, sliding, k, v, k_sc, v_sc, .. } => {
                    copy_q8g32_planes_to_hex_buf(
                        k, k_sc, desc.n_kv, desc.head_dim, cap, head_stride_slots, sliding, desc.cap, desc.sliding, pos, &mut kv_buf[desc.k_off..desc.k_off + b],
                    );
                    copy_q8g32_planes_to_hex_buf(
                        v, v_sc, desc.n_kv, desc.head_dim, cap, head_stride_slots, sliding, desc.cap, desc.sliding, pos, &mut kv_buf[desc.v_off..desc.v_off + b],
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    Ok(())
}

/// Build zero-copy borrowed [`VhfLayerRef`] views directly over Hexagon `rpcmem` KV bytes.
pub fn build_gemma4_hexagon_vhf_layers<'a>(
    kv_buf: &'a [u8],
    layout: &[HexagonKvLayerDesc],
    pos: usize,
) -> Result<Vec<VhfLayerRef<'a>>, String> {
    let mut layers = Vec::with_capacity(layout.len());
    for (l, d) in layout.iter().enumerate() {
        if d.head_dim == 0 || d.head_dim % 64 != 0 {
            return Err(format!(
                "gemma4 hexagon vhf export: layer {l} head_dim {} must be a positive multiple of 64",
                d.head_dim
            ));
        }
        if !d.sliding && pos > d.cap {
            return Err(format!("gemma4 hexagon vhf export: full layer {l} pos {pos} > cap {}", d.cap));
        }
        let b = d.tensor_bytes();
        if d.k_off.checked_add(b).map_or(true, |e| e > kv_buf.len())
            || d.v_off.checked_add(b).map_or(true, |e| e > kv_buf.len())
        {
            return Err(format!(
                "gemma4 hexagon vhf export: layer {l} offsets ({},{}) + {b} exceed kv_buf len {}",
                d.k_off,
                d.v_off,
                kv_buf.len()
            ));
        }
        let live_slots = if d.sliding { pos.min(d.cap) } else { pos };
        match d.format {
            KvFormat::F16 => {
                layers.push(VhfLayerRef::Kv {
                    n_kv: d.n_kv,
                    head_dim: d.head_dim,
                    cap: d.cap,
                    head_stride_slots: d.cap,
                    live_slots,
                    sliding: d.sliding,
                    k: &kv_buf[d.k_off..d.k_off + b],
                    v: &kv_buf[d.v_off..d.v_off + b],
                });
            }
            KvFormat::Q8G32 => {
                let q_bytes = d.n_kv * d.cap * d.head_dim;
                let sc_off = d.scale_offset();
                let sc_bytes = d.n_kv * d.cap * (d.head_dim / 32) * 2;
                layers.push(VhfLayerRef::KvQ8 {
                    n_kv: d.n_kv,
                    head_dim: d.head_dim,
                    cap: d.cap,
                    head_stride_slots: d.cap,
                    live_slots,
                    sliding: d.sliding,
                    k: &kv_buf[d.k_off..d.k_off + q_bytes],
                    v: &kv_buf[d.v_off..d.v_off + q_bytes],
                    k_sc: &kv_buf[d.k_off + sc_off..d.k_off + sc_off + sc_bytes],
                    v_sc: &kv_buf[d.v_off + sc_off..d.v_off + sc_off + sc_bytes],
                });
            }
        }
    }
    Ok(layers)
}

/// Pure byte-buffer export of Gemma 4 Hexagon `rpcmem` KV bytes into canonical [`HandoffState`].
pub fn export_gemma4_kv_from_hexagon_buf(
    kv_buf: &[u8],
    layout: &[HexagonKvLayerDesc],
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    for (l, desc) in layout.iter().enumerate() {
        if desc.head_dim == 0 || desc.head_dim % 64 != 0 {
            return Err(format!(
                "gemma4 hexagon export: layer {l} head_dim {} must be a positive multiple of 64",
                desc.head_dim
            ));
        }
        if !desc.sliding && pos > desc.cap {
            return Err(format!(
                "gemma4 hexagon export: full layer {l} pos {} > cap {}",
                pos, desc.cap
            ));
        }
        let b = desc.tensor_bytes();
        if desc.k_off.checked_add(b).map_or(true, |end| end > kv_buf.len())
            || desc.v_off.checked_add(b).map_or(true, |end| end > kv_buf.len())
        {
            return Err(format!(
                "gemma4 hexagon export: layer {l} offsets ({}, {}) + {} exceed kv_buf len {}",
                desc.k_off,
                desc.v_off,
                b,
                kv_buf.len()
            ));
        }
    }

    out.arch.clear();
    out.arch.push_str("gemma4");
    out.pos = pos;
    out.rope_delta = 0;
    out.logits.resize(logits.len(), 0.0);
    out.logits.copy_from_slice(logits);

    out.layers.truncate(layout.len());
    for (l, desc) in layout.iter().enumerate() {
        if l < out.layers.len() {
            match &mut out.layers[l] {
                LayerState::Kv(kv) => kv.reshape(desc.n_kv, desc.head_dim, desc.cap, desc.sliding),
                slot => *slot = LayerState::Kv(KvLayerF16::new(desc.n_kv, desc.head_dim, desc.cap, desc.sliding)),
            }
        } else {
            out.layers.push(LayerState::Kv(KvLayerF16::new(
                desc.n_kv,
                desc.head_dim,
                desc.cap,
                desc.sliding,
            )));
        }
    }

    if pos == 0 || layout.is_empty() {
        return Ok(());
    }

    enum Task<'a> {
        F16 {
            src: &'a [u8],
            dst: &'a mut [u16],
        },
        Q8Dequant {
            src: &'a [u8],
            desc: HexagonKvLayerDesc,
            dst: &'a mut [u16],
        },
    }
    const SLOT_CHUNK: usize = 512;
    let mut small = Vec::with_capacity(layout.len() * 4);
    let mut big = Vec::new();
    for (ls, &desc) in out.layers.iter_mut().zip(layout.iter()) {
        let LayerState::Kv(kv) = ls else { unreachable!() };
        let b = desc.tensor_bytes();
        let k_src = &kv_buf[desc.k_off..desc.k_off + b];
        let v_src = &kv_buf[desc.v_off..desc.v_off + b];
        let target = if desc.sliding { &mut small } else { &mut big };
        match desc.format {
            KvFormat::F16 => {
                let hd = desc.head_dim;
                let head_elems = desc.cap * hd;
                let live_slots = if desc.sliding { pos.min(desc.cap) } else { pos };
                for (src_all, dst_all) in [(k_src, kv.k.as_mut_slice()), (v_src, kv.v.as_mut_slice())] {
                    for (h, dst_h) in dst_all.chunks_exact_mut(head_elems).enumerate() {
                        let s_base = h * head_elems * 2;
                        let mut d_rem = &mut dst_h[..live_slots * hd];
                        let mut s0 = 0usize;
                        while s0 < live_slots {
                            let chunk = (live_slots - s0).min(SLOT_CHUNK);
                            let elems = chunk * hd;
                            let (d_c, d_rest) = d_rem.split_at_mut(elems);
                            d_rem = d_rest;
                            target.push(Task::F16 {
                                src: &src_all[s_base + s0 * hd * 2..s_base + (s0 + chunk) * hd * 2],
                                dst: d_c,
                            });
                            s0 += chunk;
                        }
                    }
                }
            }
            KvFormat::Q8G32 => {
                target.push(Task::Q8Dequant { src: k_src, desc, dst: kv.k.as_mut_slice() });
                target.push(Task::Q8Dequant { src: v_src, desc, dst: kv.v.as_mut_slice() });
            }
        }
    }
    small.append(&mut big);

    let run_task = |t: Task<'_>| match t {
        Task::F16 { src, dst } => unpack_hvx_vhf_to_linear_f16(src, dst),
        Task::Q8Dequant { src, desc, dst } => {
            dequantize_hex_q8_buf_to_f16(src, desc.n_kv, desc.head_dim, desc.cap, desc.sliding, pos, dst);
        }
    };

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(small.len().max(1));
    if n_threads <= 1 {
        for t in small {
            run_task(t);
        }
    } else {
        let mut buckets: Vec<Vec<Task<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
        let mut loads = vec![0usize; n_threads];
        for t in small.into_iter().rev() {
            let w = match &t {
                Task::F16 { dst, .. } => dst.len(),
                Task::Q8Dequant { desc, .. } => desc.n_kv * pos.min(desc.cap) * desc.head_dim,
            };
            let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
            loads[bi] += w;
            buckets[bi].push(t);
        }
        std::thread::scope(|s| {
            for bucket in buckets {
                s.spawn(move || {
                    for t in bucket {
                        run_task(t);
                    }
                });
            }
        });
    }

    Ok(())
}

/// Pure byte-buffer export of Gemma 4 Hexagon `Q8_G32` KV bytes into [`HandoffState`] with
/// [`LayerState::KvQ8`] layers (zero dequantization).
pub fn export_gemma4_kv_q8_from_hexagon_buf(
    kv_buf: &[u8],
    layout: &[HexagonKvLayerDesc],
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    for (l, desc) in layout.iter().enumerate() {
        if desc.format != KvFormat::Q8G32 {
            return Err(format!(
                "gemma4 hexagon q8 export: layer {l} format is {:?}, expected Q8G32",
                desc.format
            ));
        }
        if desc.head_dim == 0 || desc.head_dim % 64 != 0 {
            return Err(format!(
                "gemma4 hexagon q8 export: layer {l} head_dim {} must be a positive multiple of 64",
                desc.head_dim
            ));
        }
        if !desc.sliding && pos > desc.cap {
            return Err(format!(
                "gemma4 hexagon q8 export: full layer {l} pos {pos} > cap {}",
                desc.cap
            ));
        }
        let b = desc.tensor_bytes();
        if desc.k_off.checked_add(b).map_or(true, |end| end > kv_buf.len())
            || desc.v_off.checked_add(b).map_or(true, |end| end > kv_buf.len())
        {
            return Err(format!(
                "gemma4 hexagon q8 export: layer {l} offsets ({}, {}) + {b} exceed kv_buf len {}",
                desc.k_off,
                desc.v_off,
                kv_buf.len()
            ));
        }
    }

    out.arch.clear();
    out.arch.push_str("gemma4");
    out.pos = pos;
    out.rope_delta = 0;
    out.logits.resize(logits.len(), 0.0);
    out.logits.copy_from_slice(logits);

    out.layers.truncate(layout.len());
    for (l, desc) in layout.iter().enumerate() {
        if l < out.layers.len() {
            match &mut out.layers[l] {
                LayerState::KvQ8(kv) => kv.reshape(desc.n_kv, desc.head_dim, desc.cap, desc.sliding),
                slot => {
                    *slot = LayerState::KvQ8(KvLayerQ8::new(
                        desc.n_kv,
                        desc.head_dim,
                        desc.cap,
                        desc.sliding,
                    ))
                }
            }
        } else {
            out.layers.push(LayerState::KvQ8(KvLayerQ8::new(
                desc.n_kv,
                desc.head_dim,
                desc.cap,
                desc.sliding,
            )));
        }
    }

    if pos == 0 || layout.is_empty() {
        return Ok(());
    }

    struct Task<'a> {
        src: &'a [u8],
        desc: HexagonKvLayerDesc,
        dst_q: &'a mut [u8],
        dst_sc: &'a mut [u16],
    }
    let mut jobs = Vec::with_capacity(layout.len() * 2);
    for (ls, &desc) in out.layers.iter_mut().zip(layout.iter()) {
        let LayerState::KvQ8(kv) = ls else { unreachable!() };
        let b = desc.tensor_bytes();
        jobs.push(Task {
            src: &kv_buf[desc.k_off..desc.k_off + b],
            desc,
            dst_q: kv.k.as_mut_slice(),
            dst_sc: kv.k_sc.as_mut_slice(),
        });
        jobs.push(Task {
            src: &kv_buf[desc.v_off..desc.v_off + b],
            desc,
            dst_q: kv.v.as_mut_slice(),
            dst_sc: kv.v_sc.as_mut_slice(),
        });
    }

    let run = |t: Task<'_>| {
        export_hex_q8_buf_to_planes(
            t.src,
            t.desc.n_kv,
            t.desc.head_dim,
            t.desc.cap,
            t.desc.sliding,
            pos,
            t.dst_q,
            t.dst_sc,
        );
    };
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(4)
        .min(jobs.len().max(1));
    if n_threads <= 1 {
        for t in jobs {
            run(t);
        }
    } else {
        let mut buckets: Vec<Vec<Task<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
        let mut loads = vec![0usize; n_threads];
        for t in jobs {
            let w = t.desc.n_kv * pos.min(t.desc.cap) * t.desc.head_dim;
            let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
            loads[bi] += w;
            buckets[bi].push(t);
        }
        std::thread::scope(|s| {
            for bucket in buckets {
                s.spawn(move || {
                    for t in bucket {
                        run(t);
                    }
                });
            }
        });
    }

    Ok(())
}

pub use aegon_core::mtp::MtpKvSlots;

/// Returns `(last_sliding_idx, last_full_idx)` in `layout` (the non-shared KV producer layers).
pub fn gemma4_mtp_kv_layer_indices(
    layout: &[HexagonKvLayerDesc],
) -> Result<(usize, usize), String> {
    let last_sliding = layout
        .iter()
        .enumerate()
        .rev()
        .find(|(_, d)| d.sliding)
        .map(|(i, _)| i)
        .ok_or_else(|| "gemma4 read_mtp_kv: no non-shared sliding KV layer".to_string())?;
    let last_full = layout
        .iter()
        .enumerate()
        .rev()
        .find(|(_, d)| !d.sliding)
        .map(|(i, _)| i)
        .ok_or_else(|| "gemma4 read_mtp_kv: no non-shared full KV layer".to_string())?;
    Ok((last_sliding, last_full))
}

fn validate_mtp_kv_range(
    sw_desc: &HexagonKvLayerDesc,
    fl_desc: &HexagonKvLayerDesc,
    sliding_window: usize,
    pos: usize,
    from: usize,
    to: usize,
) -> Result<(), String> {
    if from > to {
        return Err(format!("gemma4 read_mtp_kv: invalid range from={from} > to={to}"));
    }
    if to > pos {
        return Err(format!(
            "gemma4 read_mtp_kv: requested end {to} exceeds current session pos {pos}"
        ));
    }
    if from == to {
        return Ok(());
    }
    let eff_sw = if sliding_window > 0 {
        sliding_window.min(sw_desc.cap)
    } else {
        sw_desc.cap
    };
    let earliest_live = pos.saturating_sub(eff_sw);
    if from < earliest_live {
        return Err(format!(
            "gemma4 read_mtp_kv: position {from} already evicted from sliding window (pos={pos}, sliding_window={eff_sw}, earliest_live={earliest_live})"
        ));
    }
    if to > fl_desc.cap {
        return Err(format!(
            "gemma4 read_mtp_kv: end {to} exceeds full-layer KV capacity {}",
            fl_desc.cap
        ));
    }
    Ok(())
}

/// Packed per-(slot, head) byte width produced by DSP Method 25 (`op_read_gemma4_mtp_kv`).
#[inline]
fn gemma4_mtp_kv_raw_row_bytes(fmt: KvFormat, head_dim: usize) -> usize {
    match fmt {
        KvFormat::Q8G32 => head_dim + (head_dim / 32) * 2,
        KvFormat::F16 => head_dim * 2,
    }
}

/// Unpack raw Method 25 bytes `[sw_k, sw_v, fl_k, fl_v]` (each `[slot_idx][head]`) into `f32`
/// `[slot, kv_heads, head_dim]` in `out`.
///
/// - `KvFormat::F16`: each row is `hd * 2` bytes in HVX `Vhf` lane layout.
/// - `KvFormat::Q8G32`: each row is `hd` bytes of `i8` quants immediately followed by
///   `(hd / 32) * 2` bytes (`hd / 16`) of LE FP16 scales (`row_bytes = hd + hd / 16`).
pub fn unpack_gemma4_mtp_kv_raw(
    raw: &[u8],
    sw_desc: &HexagonKvLayerDesc,
    fl_desc: &HexagonKvLayerDesc,
    n_slots: usize,
    out: &mut MtpKvSlots,
) -> Result<(), String> {
    if sw_desc.format != fl_desc.format {
        return Err(format!(
            "gemma4 read_mtp_kv: sliding format {:?} != full format {:?}",
            sw_desc.format, fl_desc.format
        ));
    }
    let fmt = sw_desc.format;
    let sw_elems = n_slots * sw_desc.n_kv * sw_desc.head_dim;
    let fl_elems = n_slots * fl_desc.n_kv * fl_desc.head_dim;
    let sw_bytes = n_slots * sw_desc.n_kv * gemma4_mtp_kv_raw_row_bytes(fmt, sw_desc.head_dim);
    let fl_bytes = n_slots * fl_desc.n_kv * gemma4_mtp_kv_raw_row_bytes(fmt, fl_desc.head_dim);
    let need_bytes = 2 * (sw_bytes + fl_bytes);
    if raw.len() < need_bytes {
        return Err(format!(
            "gemma4 read_mtp_kv: raw buffer too small ({} < {need_bytes})",
            raw.len()
        ));
    }
    out.sliding_k.resize(sw_elems, 0.0f32);
    out.sliding_v.resize(sw_elems, 0.0f32);
    out.full_k.resize(fl_elems, 0.0f32);
    out.full_v.resize(fl_elems, 0.0f32);

    let mut off = 0usize;
    match fmt {
        KvFormat::F16 => {
            let mut tmp_f16 = vec![0u16; sw_desc.head_dim.max(fl_desc.head_dim)];
            for (dst, n_kv, hd) in [
                (out.sliding_k.as_mut_slice(), sw_desc.n_kv, sw_desc.head_dim),
                (out.sliding_v.as_mut_slice(), sw_desc.n_kv, sw_desc.head_dim),
                (out.full_k.as_mut_slice(), fl_desc.n_kv, fl_desc.head_dim),
                (out.full_v.as_mut_slice(), fl_desc.n_kv, fl_desc.head_dim),
            ] {
                let row_bytes = hd * 2;
                let row_f16 = &mut tmp_f16[..hd];
                for s in 0..n_slots {
                    for h in 0..n_kv {
                        unpack_hvx_vhf_to_linear_f16(&raw[off..off + row_bytes], row_f16);
                        off += row_bytes;
                        let base = (s * n_kv + h) * hd;
                        for d in 0..hd {
                            dst[base + d] = f16_to_f32(row_f16[d]);
                        }
                    }
                }
            }
        }
        KvFormat::Q8G32 => {
            for (dst, n_kv, hd) in [
                (out.sliding_k.as_mut_slice(), sw_desc.n_kv, sw_desc.head_dim),
                (out.sliding_v.as_mut_slice(), sw_desc.n_kv, sw_desc.head_dim),
                (out.full_k.as_mut_slice(), fl_desc.n_kv, fl_desc.head_dim),
                (out.full_v.as_mut_slice(), fl_desc.n_kv, fl_desc.head_dim),
            ] {
                let sc_row_bytes = (hd / 32) * 2;
                for s in 0..n_slots {
                    for h in 0..n_kv {
                        let q_row = &raw[off..off + hd];
                        off += hd;
                        let sc_row = &raw[off..off + sc_row_bytes];
                        off += sc_row_bytes;
                        let base = (s * n_kv + h) * hd;
                        crate::dequantize_q8g32_row_to_f32(
                            q_row,
                            sc_row,
                            &mut dst[base..base + hd],
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Pure byte-buffer extraction of Gemma 4 MTP KV slots for positions `[from, to)` directly from
/// a Hexagon `kv_buf` (head-major HVX `Vhf` FP16 or `Q8_G32`). Used by host tests and bulk/fallback reads.
pub fn read_gemma4_mtp_kv_from_buf(
    kv_buf: &[u8],
    layout: &[HexagonKvLayerDesc],
    sliding_window: usize,
    pos: usize,
    from: usize,
    to: usize,
    out: &mut MtpKvSlots,
) -> Result<(), String> {
    let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(layout)?;
    let sw_desc = &layout[sw_idx];
    let fl_desc = &layout[fl_idx];
    validate_mtp_kv_range(sw_desc, fl_desc, sliding_window, pos, from, to)?;
    let n_slots = to - from;
    if n_slots == 0 {
        out.sliding_k.clear();
        out.sliding_v.clear();
        out.full_k.clear();
        out.full_v.clear();
        return Ok(());
    }
    for desc in [sw_desc, fl_desc] {
        let b = desc.tensor_bytes();
        if desc.k_off.checked_add(b).map_or(true, |e| e > kv_buf.len())
            || desc.v_off.checked_add(b).map_or(true, |e| e > kv_buf.len())
        {
            return Err("gemma4 read_mtp_kv: kv_buf smaller than layer layout".into());
        }
    }

    let sw_elems = n_slots * sw_desc.n_kv * sw_desc.head_dim;
    let fl_elems = n_slots * fl_desc.n_kv * fl_desc.head_dim;
    out.sliding_k.resize(sw_elems, 0.0f32);
    out.sliding_v.resize(sw_elems, 0.0f32);
    out.full_k.resize(fl_elems, 0.0f32);
    out.full_v.resize(fl_elems, 0.0f32);

    let mut tmp_f16 = vec![0u16; sw_desc.head_dim.max(fl_desc.head_dim)];
    let mut extract_layer = |desc: &HexagonKvLayerDesc, is_v: bool, dst: &mut [f32]| {
        let base_off = if is_v { desc.v_off } else { desc.k_off };
        let hd = desc.head_dim;
        match desc.format {
            KvFormat::F16 => {
                let row_bytes = hd * 2;
                let head_bytes = desc.cap * row_bytes;
                let row_f16 = &mut tmp_f16[..hd];
                for s in 0..n_slots {
                    let p = from + s;
                    let phys = if desc.sliding { p % desc.cap } else { p };
                    for h in 0..desc.n_kv {
                        let src_off = base_off + h * head_bytes + phys * row_bytes;
                        unpack_hvx_vhf_to_linear_f16(&kv_buf[src_off..src_off + row_bytes], row_f16);
                        let dst_base = (s * desc.n_kv + h) * hd;
                        for d in 0..hd {
                            dst[dst_base + d] = f16_to_f32(row_f16[d]);
                        }
                    }
                }
            }
            KvFormat::Q8G32 => {
                let sc_base = base_off + desc.scale_offset();
                let sc_row_bytes = (hd / 32) * 2;
                for s in 0..n_slots {
                    let p = from + s;
                    let phys = if desc.sliding { p % desc.cap } else { p };
                    for h in 0..desc.n_kv {
                        let q_off = base_off + (h * desc.cap + phys) * hd;
                        let sc_off = sc_base + (h * desc.cap + phys) * sc_row_bytes;
                        let dst_base = (s * desc.n_kv + h) * hd;
                        dequantize_q8g32_row_to_f32(
                            &kv_buf[q_off..q_off + hd],
                            &kv_buf[sc_off..sc_off + sc_row_bytes],
                            &mut dst[dst_base..dst_base + hd],
                        );
                    }
                }
            }
        }
    };
    extract_layer(sw_desc, false, &mut out.sliding_k);
    extract_layer(sw_desc, true, &mut out.sliding_v);
    extract_layer(fl_desc, false, &mut out.full_k);
    extract_layer(fl_desc, true, &mut out.full_v);
    Ok(())
}

unsafe impl Send for Gemma4HexagonModel {}
unsafe impl Sync for Gemma4HexagonModel {}

/// Metadata-only breakdown of Gemma 4 static mapped DSP weights:
/// `(slabs_bytes, optional_lm_head_bytes, ple_mp_plus_meta_bytes)`.
fn gemma4_static_weight_breakdown(
    weights: &WeightSource,
    cfg: &Gemma4Config,
) -> Result<(u64, u64, u64), String> {
    let first_shared = cfg.first_kv_shared_layer();
    let mut slabs_bytes = 0u64;
    let mut num_slabs = 0usize;
    let mut start = 0usize;
    while start < cfg.num_hidden_layers {
        let mut end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
        if start < first_shared && end > first_shared {
            end = first_shared;
        }
        let mut cursor = 0u64;
        let alloc_norm = |cur: &mut u64, name: &str| -> Result<(), String> {
            let len = weights.f32_vec_bytes(name)? as u64;
            *cur = align_up(*cur, DATA_ALIGN);
            *cur += len;
            Ok(())
        };
        for l in start..end {
            let p = format!("l{l}");
            let shared = cfg.is_kv_shared(l);
            let hd = cfg.layer_head_dim(l);
            let q_dim = cfg.num_attention_heads * hd;
            let kv_dim = cfg.num_key_value_heads * hd;
            let layer_inter = cfg.layer_intermediate_size(l);

            alloc_norm(&mut cursor, &format!("{p}.in_norm"))?;
            alloc_norm(&mut cursor, &format!("{p}.post_attn_norm"))?;
            alloc_norm(&mut cursor, &format!("{p}.pre_ffn_norm"))?;
            alloc_norm(&mut cursor, &format!("{p}.post_ffn_norm"))?;
            if cfg.hidden_size_per_layer_input > 0 {
                alloc_norm(&mut cursor, &format!("{p}.post_ple_norm"))?;
            }
            alloc_norm(&mut cursor, &format!("{p}.q_norm"))?;
            if !shared {
                alloc_norm(&mut cursor, &format!("{p}.k_norm"))?;
            }

            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.q"), q_dim, cfg.hidden_size)?;
            if !shared {
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.k"), kv_dim, cfg.hidden_size)?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.v"), kv_dim, cfg.hidden_size)?;
            }
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.o"), cfg.hidden_size, q_dim)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.gate"), layer_inter, cfg.hidden_size)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.up"), layer_inter, cfg.hidden_size)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.down"), cfg.hidden_size, layer_inter)?;
            if cfg.hidden_size_per_layer_input > 0 {
                alloc_dsp_mat(
                    weights,
                    &mut cursor,
                    &format!("{p}.ple_gate"),
                    cfg.hidden_size_per_layer_input,
                    cfg.hidden_size,
                )?;
                alloc_dsp_mat(
                    weights,
                    &mut cursor,
                    &format!("{p}.ple_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size_per_layer_input,
                )?;
            }
        }
        slabs_bytes = slabs_bytes.saturating_add(align_up(cursor, 4096));
        num_slabs += 1;
        start = end;
    }

    let mut lm_head_bytes = 0u64;
    if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
        && weights.hadamard_log2("embed") == 0
        && !weights.is_q2_g32("embed")
        && !weights.is_q2_g64("embed")
    {
        let lm_is_q3 =
            cfg.hidden_size >= 512 && cfg.hidden_size % 512 == 0 && weights.is_q3_g32("embed");
        let sz_res = if lm_is_q3 {
            weights.q3_soa_size_bytes("embed")
        } else {
            weights.q4_soa_size_bytes("embed")
        };
        if let Ok(sz) = sz_res {
            lm_head_bytes = align_up(sz as u64, 4096);
        }
    }

    let mut aux_static_bytes = 0u64;
    let ple_total_rows = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
    if ple_total_rows > 0
        && weights.hadamard_log2("ple_model_proj") == 0
        && !weights.is_q2_g32("ple_model_proj")
        && !weights.is_q2_g64("ple_model_proj")
    {
        let ple_is_q3 = cfg.hidden_size >= 512
            && cfg.hidden_size % 512 == 0
            && weights.is_q3_g32("ple_model_proj");
        let sz_res = if ple_is_q3 {
            weights.q3_soa_size_bytes("ple_model_proj")
        } else {
            weights.q4_soa_size_bytes("ple_model_proj")
        };
        if let Ok(sz) = sz_res {
            aux_static_bytes = aux_static_bytes.saturating_add(align_up(sz as u64, 4096));
        }
    }

    let descs_bytes = num_slabs * std::mem::size_of::<SlabDesc>();
    let fn_off = align_up(descs_bytes as u64, 128);
    let fn_bytes = (cfg.hidden_size * std::mem::size_of::<f32>()) as u64;
    let pn_off = align_up(fn_off + fn_bytes, 128);
    let pn_bytes = (cfg.hidden_size_per_layer_input * std::mem::size_of::<f32>()) as u64;
    aux_static_bytes = aux_static_bytes.saturating_add(align_up(pn_off + pn_bytes, 4096));

    Ok((slabs_bytes, lm_head_bytes, aux_static_bytes))
}

/// Fail early when Gemma 4's mandatory mapped DSP memory (weight slabs + KV cache + dynamic VA
/// reserve) exceeds the 32-bit CDSP VA window.
pub fn check_gemma4_hexagon_memory_budget_with_reserve(
    weight_slab_bytes: u64,
    kv_total_bytes: u64,
    va_reserve_bytes: u64,
) -> Result<(), String> {
    let required = weight_slab_bytes
        .saturating_add(kv_total_bytes)
        .saturating_add(va_reserve_bytes);
    if required > HEXAGON_DENSE_MAPPED_RPCMEM_BYTES {
        let gib = 1024.0 * 1024.0 * 1024.0;
        return Err(format!(
            "Gemma 4 requires {:.2} GiB of Hexagon mapped rpcmem ({:.2} GiB weights + {:.2} GiB KV + {:.2} GiB VA reserve), \
             exceeding the ~{:.2} GiB 32-bit CDSP address window; reduce max_ctx or use the Vulkan or CPU backend",
            required as f64 / gib,
            weight_slab_bytes as f64 / gib,
            kv_total_bytes as f64 / gib,
            va_reserve_bytes as f64 / gib,
            HEXAGON_DENSE_MAPPED_RPCMEM_BYTES as f64 / gib,
        ));
    }
    Ok(())
}

/// Convenience wrapper for [`check_gemma4_hexagon_memory_budget_with_reserve`] using the default
/// 64 MiB speculative dynamic VA reserve.
pub fn check_gemma4_hexagon_memory_budget(
    weight_slab_bytes: u64,
    kv_total_bytes: u64,
) -> Result<(), String> {
    check_gemma4_hexagon_memory_budget_with_reserve(
        weight_slab_bytes,
        kv_total_bytes,
        64 * 1024 * 1024,
    )
}

/// Largest Gemma 4 context (multiple of 256) whose mapped DSP memory fits inside
/// [`HEXAGON_DENSE_MAPPED_RPCMEM_BYTES`] together with weights, metadata, `drafter_reserve_bytes`,
/// and the commit `737e722` dynamic VA reserve. Optional DSP `lm_head` is excluded (falls back
/// to CPU `lm_head` when it does not fit). Metadata-only (zero weight reads or allocations).
pub fn max_hexagon_ctx(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
) -> Result<usize, String> {
    let cfg = weights.load_gemma4_config()?;
    let (slabs_bytes, _lm_head_bytes, aux_static_bytes) =
        gemma4_static_weight_breakdown(weights, &cfg)?;
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        4,
        32,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let fixed_bytes = slabs_bytes
        .saturating_add(aux_static_bytes)
        .saturating_add(va_reserve)
        .saturating_add(drafter_reserve_bytes);
    let ceiling = max_ctx_ceiling(weights, fmt);
    Ok(binary_search_max_ctx(ceiling, |ctx| {
        let (_, kv_bytes) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, ctx, fmt);
        fixed_bytes.saturating_add(kv_bytes as u64) <= HEXAGON_DENSE_MAPPED_RPCMEM_BYTES
    }))
}

/// Largest Gemma 4 context (multiple of 256, `<= max_hexagon_ctx(weights, fmt, 0)`) for which
/// optional DSP `lm_head` mapping is still attempted by [`Gemma4HexagonModel::load`] and counted
/// by [`planned_gemma4_hexagon_bytes_with_format`]. Metadata-only.
pub fn dsp_lm_head_max_ctx(weights: &WeightSource, fmt: KvFormat) -> Result<usize, String> {
    let cfg = weights.load_gemma4_config()?;
    let (slabs_bytes, lm_head_bytes, aux_static_bytes) =
        gemma4_static_weight_breakdown(weights, &cfg)?;
    let max_fit = max_hexagon_ctx(weights, fmt, 0)?;
    if max_fit == 0 || lm_head_bytes == 0 {
        return Ok(0);
    }
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        4,
        32,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let (_, legacy_2k_fp_kv) = compute_gemma4_hexagon_kv_layout_with_format(
        &cfg,
        crate::HEXAGON_LEGACY_DEFAULT_CTX,
        KvFormat::F16,
    );
    Ok(binary_search_max_ctx(max_fit, |ctx| {
        let (_, kv_bytes) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, ctx, fmt);
        let mandatory = slabs_bytes
            .saturating_add(aux_static_bytes)
            .saturating_add(kv_bytes as u64);
        crate::should_try_dsp_lm_head(
            mandatory,
            lm_head_bytes,
            va_reserve,
            kv_bytes as u64,
            legacy_2k_fp_kv as u64,
        )
    }))
}

/// Metadata-only upper estimate of Hexagon pinned `rpcmem` bytes required by a
/// [`Gemma4HexagonModel`] plus its active [`Gemma4HexagonSession`] for an explicit [`KvFormat`].
pub fn planned_gemma4_hexagon_bytes_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<u64, String> {
    let cfg = weights.load_gemma4_config()?;
    let (_, kv_total_bytes) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, fmt);
    let (_, legacy_2k_fp_kv) = compute_gemma4_hexagon_kv_layout_with_format(
        &cfg,
        crate::HEXAGON_LEGACY_DEFAULT_CTX,
        KvFormat::F16,
    );
    let (slabs_bytes, lm_head_bytes, aux_static_bytes) =
        gemma4_static_weight_breakdown(weights, &cfg)?;
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        4,
        32,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let mandatory = slabs_bytes
        .saturating_add(aux_static_bytes)
        .saturating_add(kv_total_bytes as u64);
    let use_dsp_lm = crate::should_try_dsp_lm_head(
        mandatory,
        lm_head_bytes,
        va_reserve,
        kv_total_bytes as u64,
        legacy_2k_fp_kv as u64,
    );
    Ok(mandatory.saturating_add(if use_dsp_lm { lm_head_bytes } else { 0 }))
}

/// Metadata-only upper estimate of Hexagon pinned `rpcmem` bytes required by a
/// [`Gemma4HexagonModel`] plus its active [`Gemma4HexagonSession`] (layer weight slabs,
/// optional `lm_head` and `ple_model_proj` slabs, metadata slab, and KV cache).
/// Performs zero FastRPC or `rpcmem` allocations.
pub fn planned_gemma4_hexagon_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    let fmt = hex_kv_format_from_env()?;
    planned_gemma4_hexagon_bytes_with_format(weights, max_ctx, fmt)
}

impl Gemma4HexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let kv_format = hex_kv_format_from_env()?;
        let cfg = weights.load_gemma4_config()?;
        if max_ctx == 0 {
            return Err("gemma4 hexagon: max_ctx must be > 0".into());
        }
        let max_fit = max_hexagon_ctx(&weights, kv_format, 0)?;
        if max_ctx > max_fit {
            let mode = match kv_format {
                KvFormat::Q8G32 => "q8",
                KvFormat::F16 => "fp",
            };
            return Err(format!(
                "gemma4 hexagon: requested max_ctx {max_ctx} exceeds 32-bit DSP VA / {mode} kernel limit (largest that fits: {max_fit})"
            ));
        }
        let (slabs_est, _, aux_est) = gemma4_static_weight_breakdown(&weights, &cfg)?;
        let (_, kv_total_bytes_est) =
            compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, kv_format);
        let va_reserve = compute_dsp_dynamic_va_reserve_generic(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.hidden_size,
            4,
            32,
            hex_speculative_enabled(),
            dsp_va_reserve_env_override_mb(),
        );
        check_gemma4_hexagon_memory_budget_with_reserve(
            slabs_est.saturating_add(aux_est),
            kv_total_bytes_est as u64,
            va_reserve,
        )?;
        let planned = planned_gemma4_hexagon_bytes_with_format(&weights, max_ctx, kv_format)?;
        aegon_core::mem_guard::check_pinned_memory(planned, Some("try --backend cpu"))?;
        let tokenizer = weights.load_tokenizer()?;

        let rpc = Arc::new(FastRpc::load(Some(dsp_dir))?);
        rpc.enable_unsigned_pd()?;
        let uri = "file:///libaegon_dsp_skel.so?aegon_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        let dsp_handle = rpc.open(uri)?;

        // Initialize 4-HVX persistent pool + 8 MB VTCM + Turbo power vote (+ UDMA self-probe, ON by default; AEGON_HVX_UDMA=0 opts out)
        let init_out = match rpc.dsp_init_with_udma(dsp_handle, 4, 8 * 1024 * 1024) {
            Ok(out) => out,
            Err(e) => {
                rpc.close(dsp_handle);
                return Err(e);
            }
        };
        let stripe_on = hvx_stripe_enabled(init_out[1]);
        let hmx_on = ((init_out[5] >> 40) & 1) != 0;
        let dsp_lease = DspResourceLease::new(4, 8 * 1024 * 1024, stripe_on, true);
        // Release VTCM, HVX workers, HMX context, and turbo power immediately after probing
        // so other NPU runtimes (e.g. QNN) can run while slabs pack or while the model is idle.
        dsp_lease.yield_resources(&rpc, dsp_handle);
        let mut stripe_rearrange_dur = std::time::Duration::ZERO;
        let mut stripe_mat_count = 0usize;

        // Compute KV cache byte layout for all non-shared producer layers (0..first_kv_shared_layer)
        let first_shared = cfg.first_kv_shared_layer();
        let (kv_layout, kv_total_bytes) =
            compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, kv_format);
        let kv_fmt_u32 = hex_kv_format_to_dsp_u32(kv_format, false);
        let kv_offsets: Vec<(u32, u32, u32)> = kv_layout
            .iter()
            .map(|d| (d.k_off as u32, d.v_off as u32, d.cap as u32))
            .collect();

        // Pack layers into contiguous rpcmem slabs of LAYERS_PER_SLAB layers each
        let mut slabs = Vec::new();
        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let mut end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            if start < first_shared && end > first_shared {
                end = first_shared;
            }
            // Pass 1: measure slab size
            let mut cursor = 0u64;
            let mut descs = [LayerDesc::default(); MAX_SLAB_LAYERS];

            let alloc_norm = |cur: &mut u64, name: &str| -> Result<(u32, usize), String> {
                let v = weights.read_f32_vec(name)?;
                let len = v.len() * 4;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len as u64;
                Ok((off, len))
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("l{l}");
                let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
                let shared = cfg.is_kv_shared(l);
                let kv_idx = cfg.kv_cache_layer(l);
                let hd = cfg.layer_head_dim(l);
                let q_dim = cfg.num_attention_heads * hd;
                let kv_dim = cfg.num_key_value_heads * hd;
                let (kv_k_off, kv_v_off, kv_cap) = kv_offsets[kv_idx];
                let scalar = weights.read_f32_vec(&format!("{p}.scalar"))?[0];

                let (in_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.in_norm"))?;
                let (post_attn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.post_attn_norm"))?;
                let (pre_ffn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.pre_ffn_norm"))?;
                let (post_ffn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.post_ffn_norm"))?;
                let (post_ple_norm_off, _) = if cfg.hidden_size_per_layer_input > 0 {
                    alloc_norm(&mut cursor, &format!("{p}.post_ple_norm"))?
                } else {
                    (0, 0)
                };
                let (q_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.q_norm"))?;
                let (k_norm_off, _) = if !shared {
                    alloc_norm(&mut cursor, &format!("{p}.k_norm"))?
                } else {
                    (0, 0)
                };

                let mut q3_mask = 0u32;
                let mut mat_dtypes = 0u32;
                let mut had_log2_pack = 0u32;

                let q_name = format!("{p}.q");
                let (q_qs_off, q_hi_off, q_sc_off, q_dt, q_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &q_name, q_dim, cfg.hidden_size)?;
                if q_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 0; }
                pack_mat_dtype(&mut mat_dtypes, 0, q_dt);
                pack_mat_striped(&mut mat_dtypes, 0, stripe_on && should_stripe_mat(q_dt, q_dim, cfg.hidden_size));
                let mut qkv_had = q_had;

                let (k_qs_off, k_hi_off, k_sc_off, v_qs_off, v_hi_off, v_sc_off) = if !shared {
                    let k_name = format!("{p}.k");
                    let (ko, kh, ks, k_dt, k_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &k_name, kv_dim, cfg.hidden_size)?;
                    if k_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 1; }
                    pack_mat_dtype(&mut mat_dtypes, 1, k_dt);
                    pack_mat_striped(&mut mat_dtypes, 1, stripe_on && should_stripe_mat(k_dt, kv_dim, cfg.hidden_size));
                    qkv_had = merge_group_had(&format!("{p}.qkv"), &q_name, qkv_had, &k_name, k_had)?;

                    let v_name = format!("{p}.v");
                    let (vo, vh, vs, v_dt, v_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &v_name, kv_dim, cfg.hidden_size)?;
                    if v_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 2; }
                    pack_mat_dtype(&mut mat_dtypes, 2, v_dt);
                    pack_mat_striped(&mut mat_dtypes, 2, stripe_on && should_stripe_mat(v_dt, kv_dim, cfg.hidden_size));
                    qkv_had = merge_group_had(&format!("{p}.qkv"), &q_name, qkv_had, &v_name, v_had)?;
                    (ko, kh, ks, vo, vh, vs)
                } else {
                    (0, 0, 0, 0, 0, 0)
                };
                pack_had_log2(&mut had_log2_pack, 0, qkv_had);

                let (o_qs_off, o_hi_off, o_sc_off, o_dt, o_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &format!("{p}.o"), cfg.hidden_size, q_dim)?;
                if o_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 3; }
                pack_mat_dtype(&mut mat_dtypes, 3, o_dt);
                pack_mat_striped(&mut mat_dtypes, 3, stripe_on && should_stripe_mat(o_dt, cfg.hidden_size, q_dim));
                pack_had_log2(&mut had_log2_pack, 1, o_had);

                let layer_inter = cfg.layer_intermediate_size(l);
                let gate_name = format!("{p}.gate");
                let (gate_qs_off, gate_hi_off, gate_sc_off, gate_dt, gate_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &gate_name, layer_inter, cfg.hidden_size)?;
                if gate_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 4; }
                pack_mat_dtype(&mut mat_dtypes, 4, gate_dt);
                pack_mat_striped(&mut mat_dtypes, 4, stripe_on && should_stripe_mat(gate_dt, layer_inter, cfg.hidden_size));

                let up_name = format!("{p}.up");
                let (up_qs_off, up_hi_off, up_sc_off, up_dt, up_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &up_name, layer_inter, cfg.hidden_size)?;
                if up_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 5; }
                pack_mat_dtype(&mut mat_dtypes, 5, up_dt);
                pack_mat_striped(&mut mat_dtypes, 5, stripe_on && should_stripe_mat(up_dt, layer_inter, cfg.hidden_size));
                let gu_had = merge_group_had(&format!("{p}.gu"), &gate_name, gate_had, &up_name, up_had)?;
                pack_had_log2(&mut had_log2_pack, 2, gu_had);

                let (down_qs_off, down_hi_off, down_sc_off, down_dt, down_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &format!("{p}.down"), cfg.hidden_size, layer_inter)?;
                if down_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 6; }
                pack_mat_dtype(&mut mat_dtypes, 6, down_dt);
                pack_mat_striped(&mut mat_dtypes, 6, stripe_on && should_stripe_mat(down_dt, cfg.hidden_size, layer_inter));
                pack_had_log2(&mut had_log2_pack, 3, down_had);

                let (ple_gate_qs_off, ple_gate_hi_off, ple_gate_sc_off, ple_proj_qs_off, ple_proj_hi_off, ple_proj_sc_off) =
                    if cfg.hidden_size_per_layer_input > 0 {
                        let (pgo, pgh, pgs, pg_dt, pg_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ple_gate"),
                            cfg.hidden_size_per_layer_input,
                            cfg.hidden_size,
                        )?;
                        if pg_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 7; }
                        pack_mat_dtype(&mut mat_dtypes, 7, pg_dt);
                        pack_mat_striped(&mut mat_dtypes, 7, stripe_on && should_stripe_mat(pg_dt, cfg.hidden_size_per_layer_input, cfg.hidden_size));
                        pack_had_log2(&mut had_log2_pack, 4, pg_had);

                        let (ppo, pph, pps, pp_dt, pp_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ple_proj"),
                            cfg.hidden_size,
                            cfg.hidden_size_per_layer_input,
                        )?;
                        if pp_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 8; }
                        pack_mat_dtype(&mut mat_dtypes, 8, pp_dt);
                        pack_mat_striped(&mut mat_dtypes, 8, stripe_on && should_stripe_mat(pp_dt, cfg.hidden_size, cfg.hidden_size_per_layer_input));
                        pack_had_log2(&mut had_log2_pack, 5, pp_had);
                        (pgo, pgh, pgs, ppo, pph, pps)
                    } else {
                        (0, 0, 0, 0, 0, 0)
                    };

                descs[li] = LayerDesc {
                    layer_idx: l as u32,
                    is_sliding: is_sliding as u32,
                    is_kv_shared: shared as u32,
                    kv_cache_idx: kv_idx as u32,
                    head_dim: hd as u32,
                    q_dim: q_dim as u32,
                    kv_dim: kv_dim as u32,
                    kv_capacity: kv_cap,
                    kv_k_off,
                    kv_v_off,
                    layer_scalar: scalar,
                    in_norm_off,
                    post_attn_norm_off,
                    pre_ffn_norm_off,
                    post_ffn_norm_off,
                    post_ple_norm_off,
                    q_norm_off,
                    k_norm_off,
                    q_qs_off,
                    q_sc_off,
                    k_qs_off,
                    k_sc_off,
                    v_qs_off,
                    v_sc_off,
                    o_qs_off,
                    o_sc_off,
                    gate_qs_off,
                    gate_sc_off,
                    up_qs_off,
                    up_sc_off,
                    down_qs_off,
                    down_sc_off,
                    ple_gate_qs_off,
                    ple_gate_sc_off,
                    ple_proj_qs_off,
                    ple_proj_sc_off,
                    q3_mask,
                    q_hi_off,
                    k_hi_off,
                    v_hi_off,
                    o_hi_off,
                    gate_hi_off,
                    up_hi_off,
                    down_hi_off,
                    ple_gate_hi_off,
                    ple_proj_hi_off,
                    mat_dtypes,
                    had_log2_pack,
                };
            }

            let slab_size = align_up(cursor, 4096) as usize;
            let ptr = rpc.alloc_rpcmem(slab_size)?;

            // Pass 2: copy / repack tensors into rpcmem slab
            let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, slab_size) };
            let copy_norm = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("l{l}");
                let d = &descs[li];
                let md = d.mat_dtypes;
                let layer_inter = cfg.layer_intermediate_size(l);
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
                copy_norm(slab_slice, &format!("{p}.in_norm"), d.in_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.post_attn_norm"), d.post_attn_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.pre_ffn_norm"), d.pre_ffn_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.post_ffn_norm"), d.post_ffn_norm_off)?;
                if cfg.hidden_size_per_layer_input > 0 {
                    copy_norm(slab_slice, &format!("{p}.post_ple_norm"), d.post_ple_norm_off)?;
                    copy_slot(slab_slice, &format!("{p}.ple_gate"), d.ple_gate_qs_off, 7, cfg.hidden_size_per_layer_input, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.ple_proj"), d.ple_proj_qs_off, 8, cfg.hidden_size, cfg.hidden_size_per_layer_input)?;
                }
                copy_norm(slab_slice, &format!("{p}.q_norm"), d.q_norm_off)?;
                copy_slot(slab_slice, &format!("{p}.q"), d.q_qs_off, 0, d.q_dim as usize, cfg.hidden_size)?;
                if d.is_kv_shared == 0 {
                    copy_norm(slab_slice, &format!("{p}.k_norm"), d.k_norm_off)?;
                    copy_slot(slab_slice, &format!("{p}.k"), d.k_qs_off, 1, d.kv_dim as usize, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.v"), d.v_qs_off, 2, d.kv_dim as usize, cfg.hidden_size)?;
                }
                copy_slot(slab_slice, &format!("{p}.o"), d.o_qs_off, 3, cfg.hidden_size, d.q_dim as usize)?;
                copy_slot(slab_slice, &format!("{p}.gate"), d.gate_qs_off, 4, layer_inter, cfg.hidden_size)?;
                copy_slot(slab_slice, &format!("{p}.up"), d.up_qs_off, 5, layer_inter, cfg.hidden_size)?;
                copy_slot(slab_slice, &format!("{p}.down"), d.down_qs_off, 6, cfg.hidden_size, layer_inter)?;
            }

            // Flush CPU writes once into DDR and statically map slab into DSP VA space (0 per-token cache flush!)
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

            let desc_template = SlabDesc {
                num_layers: (end - start) as u32,
                pos: 0,
                hidden_size: cfg.hidden_size as u32,
                intermediate_size: cfg.layer_intermediate_size(start) as u32,
                num_heads: cfg.num_attention_heads as u32,
                num_kv_heads: cfg.num_key_value_heads as u32,
                ple_dim: cfg.hidden_size_per_layer_input as u32,
                rms_norm_eps: cfg.rms_norm_eps,
                slab_dsp_va: dsp_va as u32,
                kv_dsp_va: 0,
                sliding_window: cfg.sliding_window as u32,
                kv_format: kv_fmt_u32,
                layers: descs,
            };
            slabs.push(RpcSlab {
                ptr,
                size: slab_size,
                dsp_va,
                start_layer: start,
                end_layer: end,
                desc_template,
            });
            start = end;
        }

        // Optionally offload tied `lm_head` (`embed`) into a static Hexagon slab (~377 MB for Gemma 4 E4B)
        // for 25 GB/s HVX logit projection instead of CPU! Falls back gracefully to CPU if DSP VA space is full.
        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let mut lm_head_striped = false;
        let lm_head_is_q3 =
            cfg.hidden_size >= 512 && cfg.hidden_size % 512 == 0 && weights.is_q3_g32("embed");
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
            && weights.hadamard_log2("embed") == 0
            && !weights.is_q2_g32("embed")
            && !weights.is_q2_g64("embed")
        {
            let sz_res = if lm_head_is_q3 {
                weights.q3_soa_size_bytes("embed")
            } else {
                weights.q4_soa_size_bytes("embed")
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                let (_, legacy_2k_fp_kv) = compute_gemma4_hexagon_kv_layout_with_format(
                    &cfg,
                    crate::HEXAGON_LEGACY_DEFAULT_CTX,
                    KvFormat::F16,
                );
                let mandatory = slabs_est
                    .saturating_add(aux_est)
                    .saturating_add(kv_total_bytes as u64);
                let try_dsp_lm = crate::should_try_dsp_lm_head(
                    mandatory,
                    alloc_sz as u64,
                    va_reserve,
                    kv_total_bytes as u64,
                    legacy_2k_fp_kv as u64,
                );
                if try_dsp_lm {
                if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                    let ok = if lm_head_is_q3 {
                        weights.write_matrix_as_q3_soa("embed", slice).is_ok()
                    } else {
                        weights.write_matrix_as_q4_soa("embed", slice).is_ok()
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
                                } else if rva != 0 {
                                    rpc.unmap_static(rva, alloc_sz);
                                    rpc.free_rpcmem(ptr);
                                } else {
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

        // Optionally offload `ple_model_proj` (~7-15 MB) into a static Hexagon slab for 32-token batched prefill!
        let mut ple_mp_ptr = std::ptr::null_mut();
        let mut ple_mp_size = 0usize;
        let mut ple_mp_dsp_va = 0u64;
        let mut ple_mp_striped = false;
        let ple_total_rows = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        let ple_mp_is_q3 = ple_total_rows > 0
            && cfg.hidden_size >= 512
            && cfg.hidden_size % 512 == 0
            && weights.is_q3_g32("ple_model_proj");
        let ple_mp_dt = if ple_mp_is_q3 { MAT_DTYPE_Q3_G32 } else { MAT_DTYPE_Q4_G32 };
        let want_ple_mp_stripe =
            ple_total_rows > 0 && stripe_on && should_stripe_mat(ple_mp_dt, ple_total_rows, cfg.hidden_size);
        let (ple_mp_hi_off, ple_mp_sc_off) = if ple_total_rows > 0 {
            if ple_mp_is_q3 {
                (
                    q3_g32_hi1_offset(ple_total_rows, cfg.hidden_size) as u32,
                    q3_g32_scales_offset(ple_total_rows, cfg.hidden_size) as u32,
                )
            } else {
                (0u32, q4_g32_scales_offset(ple_total_rows, cfg.hidden_size) as u32)
            }
        } else {
            (0u32, 0u32)
        };
        if ple_total_rows > 0
            && weights.hadamard_log2("ple_model_proj") == 0
            && !weights.is_q2_g32("ple_model_proj")
            && !weights.is_q2_g64("ple_model_proj")
        {
            let sz_res = if ple_mp_is_q3 {
                weights.q3_soa_size_bytes("ple_model_proj")
            } else {
                weights.q4_soa_size_bytes("ple_model_proj")
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                    let ok = if ple_mp_is_q3 {
                        weights.write_matrix_as_q3_soa("ple_model_proj", slice).is_ok()
                    } else {
                        weights.write_matrix_as_q4_soa("ple_model_proj", slice).is_ok()
                    };
                    if ok {
                        if want_ple_mp_stripe {
                            let t0 = std::time::Instant::now();
                            if ple_mp_is_q3 {
                                crate::q3_stripe_rearrange_in_place(slice, ple_total_rows, cfg.hidden_size);
                            } else {
                                crate::q4_stripe_rearrange_in_place(slice, ple_total_rows, cfg.hidden_size);
                            }
                            stripe_rearrange_dur += t0.elapsed();
                            stripe_mat_count += 1;
                        }
                        if let Ok(fd) = rpc.to_fd(ptr) {
                            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz } }];
                            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                            if let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz) {
                                if rva != 0 && rva <= u32::MAX as u64 {
                                    ple_mp_ptr = ptr;
                                    ple_mp_size = alloc_sz;
                                    ple_mp_dsp_va = rva;
                                    ple_mp_striped = want_ple_mp_stripe;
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
        if crate::dense_profile_enabled() {
            eprintln!(
                "[gemma4-hex] stripe_on={stripe_on} striped_mats={stripe_mat_count} lm_head_striped={lm_head_striped} ple_mp_striped={ple_mp_striped} rearrange_ms={:.2}",
                stripe_rearrange_dur.as_secs_f64() * 1e3
            );
        }

        let final_norm = weights.read_f32_vec("final_norm")?;
        let ple_proj_norm = if cfg.hidden_size_per_layer_input > 0 {
            weights.read_f32_vec("ple_proj_norm")?
        } else {
            Vec::new()
        };

        let half_s = cfg.head_dim / 2;
        let inv_freq_sliding: Vec<f32> = (0..half_s)
            .map(|k| 1.0 / cfg.rope_theta_sliding.powf((2 * k) as f32 / cfg.head_dim as f32))
            .collect();
        let half_f = cfg.global_head_dim / 2;
        let rope_angles = ((cfg.partial_rotary_factor_full * cfg.global_head_dim as f32) / 2.0) as usize;
        let inv_freq_full: Vec<f32> = (0..half_f)
            .map(|k| {
                if k < rope_angles {
                    1.0 / cfg.rope_theta_full.powf((2 * k) as f32 / cfg.global_head_dim as f32)
                } else {
                    0.0
                }
            })
            .collect();

        let ple_random = cfg.hidden_size_per_layer_input > 0 && crate::ple_random_enabled();
        if ple_random {
            let _ = weights.advise_tensor_random("ple");
        }

        // Static read-only metadata rpcmem for Method 29 (one-call step):
        // [SlabDesc; num_slabs] | final_norm[hs] | ple_proj_norm[ple_dim]
        // Synced ONCE at model load via Method 6 (n_in=1, n_out=0), read-only forever.
        let mut meta_ptr: *mut u8 = std::ptr::null_mut();
        let mut meta_size: usize = 0;
        let mut meta_dsp_va: u64 = 0;
        let mut meta_final_norm_off: u32 = 0;
        let mut meta_ple_norm_off: u32 = 0;
        if !slabs.is_empty() && slabs.iter().all(|s| s.dsp_va != 0) {
            let descs_bytes = slabs.len() * std::mem::size_of::<SlabDesc>();
            let fn_off = align_up(descs_bytes as u64, 128) as usize;
            let fn_bytes = final_norm.len() * std::mem::size_of::<f32>();
            let pn_off = align_up((fn_off + fn_bytes) as u64, 128) as usize;
            let pn_bytes = ple_proj_norm.len() * std::mem::size_of::<f32>();
            let alloc_sz = align_up((pn_off + pn_bytes) as u64, 4096) as usize;
            if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                unsafe {
                    std::ptr::write_bytes(ptr, 0, alloc_sz);
                    let dst_slabs = ptr as *mut SlabDesc;
                    for (i, s) in slabs.iter().enumerate() {
                        std::ptr::write(dst_slabs.add(i), s.desc_template);
                    }
                    std::ptr::copy_nonoverlapping(
                        final_norm.as_ptr() as *const u8,
                        ptr.add(fn_off),
                        fn_bytes,
                    );
                    if pn_bytes > 0 {
                        std::ptr::copy_nonoverlapping(
                            ple_proj_norm.as_ptr() as *const u8,
                            ptr.add(pn_off),
                            pn_bytes,
                        );
                    }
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
                    meta_ple_norm_off = if pn_bytes > 0 { pn_off as u32 } else { 0 };
                } else {
                    rpc.free_rpcmem(ptr);
                }
            }
        }

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            rpc,
            dsp_handle,
            vtcm_bytes: init_out[1],
            dsp_threads: init_out[2] as u32,
            power_vote_mask: init_out[3] as u32,
            hmx_on,
            dsp_lease,
            slabs,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            lm_head_hi_off,
            lm_head_is_q3,
            lm_head_striped,
            ple_mp_ptr,
            ple_mp_size,
            ple_mp_dsp_va,
            ple_mp_sc_off,
            ple_mp_hi_off,
            ple_mp_is_q3,
            ple_mp_striped,
            meta_ptr,
            meta_size,
            meta_dsp_va,
            meta_final_norm_off,
            meta_ple_norm_off,
            kv_layout,
            kv_total_bytes,
            kv_format,
            max_ctx,
            final_norm,
            ple_proj_norm,
            inv_freq_sliding,
            inv_freq_full,
            ple_random,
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

    fn invoke_dsp_mat_ex(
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
        allow_hmx: bool,
    ) -> Result<(u64, u64, u64), String> {
        let mut dummy_mat = 0u32;
        let mut stats = [0u64; 4];
        let stripe_flag = if striped { crate::AEGON_GEMV_FLAG_STRIPE } else { 0u32 };
        if is_q3 {
            // Method 19 supports up to 32 tokens per call; chunk larger prefill batches cleanly.
            let mut total_ticks = 0u64;
            let mut t0 = 0usize;
            while t0 < batch {
                let tb = (batch - t0).min(32);
                let params = [
                    rows as u32,
                    cols as u32,
                    hi_off,
                    sc_off,
                    tb as u32,
                    1u32,
                    dsp_va as u32,
                    u32::MAX,
                    0u32,
                    stripe_flag,
                ];
                let x_sub = &x[t0 * cols..(t0 + tb) * cols];
                let y_sub = &mut y[t0 * rows..(t0 + tb) * rows];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                    RemoteArg { buf: RemoteBuf { pv: x_sub.as_ptr() as *mut c_void, n_len: tb * cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                    RemoteArg { buf: RemoteBuf { pv: y_sub.as_mut_ptr().cast(), n_len: tb * rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                self.rpc.invoke(self.dsp_handle, 19, 3, 2, &mut args)?;
                total_ticks += stats[1];
                t0 += tb;
            }
            Ok((total_ticks, 0, 0))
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
            Ok((stats[1], 0, 0))
        } else {
            let try_hmx = allow_hmx && self.hmx_on && batch >= 16;
            let flags = stripe_flag | if try_hmx { crate::AEGON_GEMV_FLAG_HMX } else { 0u32 };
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
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 10, 3, 2, &mut args)?;
            let (hmx_ran, hmx_fb) = if try_hmx {
                if (stats[3] & 1) != 0 { (1, 0) } else { (0, 1) }
            } else {
                (0, 0)
            };
            Ok((stats[1], hmx_ran, hmx_fb))
        }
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
        let (ticks, _, _) = self.invoke_dsp_mat_ex(
            dsp_va, is_q3, striped, hi_off, sc_off, rows, cols, batch, x, y, false,
        )?;
        Ok(ticks)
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
        debug_assert!(batch >= 1 && batch <= 4 && out_top2.len() >= batch);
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
    pub(crate) fn lm_head_dsp_info(&self) -> Option<(u32, u32)> {
        if !self.lm_head_is_q3
            && self.lm_head_dsp_va != 0
            && self.lm_head_dsp_va <= u32::MAX as u64
        {
            Some((self.lm_head_dsp_va as u32, self.lm_head_sc_off))
        } else {
            None
        }
    }

    pub(crate) fn kv_layout(&self) -> &[HexagonKvLayerDesc] {
        &self.kv_layout
    }

    /// Acquire VTCM, HVX workers, HMX context, and turbo power lazily if currently yielded.
    #[inline]
    pub fn ensure_dsp_active(&self) -> Result<(), String> {
        self.dsp_lease.ensure_active(&self.rpc, self.dsp_handle)
    }

    /// Release NPU fast resources while keeping all mapped `rpcmem` weights and KV cache in DDR.
    #[inline]
    pub fn yield_dsp(&self) {
        self.dsp_lease.yield_resources(&self.rpc, self.dsp_handle);
    }
}

impl Drop for Gemma4HexagonModel {
    fn drop(&mut self) {
        if self.meta_dsp_va != 0 {
            self.rpc.unmap_static(self.meta_dsp_va, self.meta_size);
        }
        if !self.meta_ptr.is_null() {
            self.rpc.free_rpcmem(self.meta_ptr);
        }
        if self.ple_mp_dsp_va != 0 {
            self.rpc.unmap_static(self.ple_mp_dsp_va, self.ple_mp_size);
        }
        if !self.ple_mp_ptr.is_null() {
            self.rpc.free_rpcmem(self.ple_mp_ptr);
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
        self.rpc.close(self.dsp_handle);
    }
}

pub struct Gemma4HexagonSession {
    pub model: Arc<Gemma4HexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    kv_ptr: *mut u8,
    kv_size: usize,
    kv_dsp_va: u64,
    cpu_pool: CpuPool,
    h: Vec<f32>,
    h_out: Vec<f32>,
    norm_buf: Vec<f32>,
    ple_tok: Vec<f32>,
    ple_all: Vec<f32>,
    ple_tmp_norm: Vec<f32>,
    aux_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    verify_h_in: Vec<f32>,
    verify_h_out: Vec<f32>,
    verify_norm: Vec<f32>,
    verify_ple_tok: Vec<f32>,
    verify_ple_all: Vec<f32>,
    verify_aux: Vec<f32>,
    onecall_aux: Vec<f32>,
    logits_batch: Vec<f32>,
    mtp_kv_raw: Vec<u8>,
    last_handoff_phases: HandoffPhaseTimings,
    hex_argmax: bool,
    hex_onecall: bool,
    verify_top2: [crate::DspTop2; 4],
    profile: bool,
    logits_hash: u64,
    prof_steps: u64,
    prof_minflt: u64,
    prof_majflt: u64,
    pub logits: Vec<f32>,
    logits_valid: bool,
}

struct Gemma4VerifyProf {
    pos0: usize,
    b: usize,
    ple_ms: f64,
    ple_dsp_ms: f64,
    minflt: u64,
    majflt: u64,
    dsp_wall_ms: f64,
    dsp_ticks: u64,
    dsp_cycles: u64,
    sub_ticks: [u64; 7],
    lm_ms: f64,
    lm_dsp_ms: f64,
}

impl Gemma4VerifyProf {
    fn emit(&self, extra_lm_ms: f64, argmax_ms: f64) {
        let dsp_kern_ms = crate::ticks_to_ms(self.dsp_ticks);
        let dsp_mhz = if self.dsp_ticks > 0 {
            (self.dsp_cycles as f64 / (self.dsp_ticks as f64 / 19_200_000.0)) / 1e6
        } else {
            0.0
        };
        eprintln!(
            "[prof B={} pos={}] ple={:.1}(dsp={:.1} flt={}/{}) dsp={:.1}({:.0}MHz) [qkv={:.1} attn={:.1} o={:.1} gu={:.1} geglu={:.1} dn={:.1} ple_d={:.1}] rpc={:.1} lm={:.1}(dsp={:.1}) argmax={:.2}",
            self.b,
            self.pos0,
            self.ple_ms,
            self.ple_dsp_ms,
            self.minflt,
            self.majflt,
            dsp_kern_ms,
            dsp_mhz,
            crate::ticks_to_ms(self.sub_ticks[0]),
            crate::ticks_to_ms(self.sub_ticks[1]),
            crate::ticks_to_ms(self.sub_ticks[2]),
            crate::ticks_to_ms(self.sub_ticks[3]),
            crate::ticks_to_ms(self.sub_ticks[4]),
            crate::ticks_to_ms(self.sub_ticks[5]),
            crate::ticks_to_ms(self.sub_ticks[6]),
            self.dsp_wall_ms - dsp_kern_ms,
            self.lm_ms + extra_lm_ms,
            self.lm_dsp_ms,
            argmax_ms,
        );
    }
}

/// Where a prompt's prefill time goes (`AEGON_PROFILE=1`), summed over all chunks.
#[derive(Default)]
struct Gemma4PrefillProf {
    chunks: usize,
    embed: std::time::Duration,
    ple: std::time::Duration,
    rope: std::time::Duration,
    slabs: std::time::Duration,
    last: std::time::Duration,
    dsp_ticks: u64,
    sub_ticks: [u64; 7],
    attn_sub_ticks: [u64; 4], // expand, hmx, softmax, rest
    hmx_matmuls: u64,
    hmx_fallbacks: u64,
}

impl Gemma4PrefillProf {
    fn emit(&self, tokens: usize) {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        let dsp = crate::ticks_to_ms(self.dsp_ticks);
        let [qkv, attn, o, gu, geglu, down, ple] = self.sub_ticks.map(crate::ticks_to_ms);
        let [a_exp, a_hmx, a_sm, a_rest] = self.attn_sub_ticks.map(crate::ticks_to_ms);
        let attn_detail = if self.attn_sub_ticks.iter().any(|&v| v > 0) {
            format!(" (exp={a_exp:.1} hmx={a_hmx:.1} sm={a_sm:.1} rest={a_rest:.1})")
        } else {
            String::new()
        };
        eprintln!(
            "[prefill n={tokens} chunks={}] embed={:.1} ple_proj={:.1} rope={:.1} slabs={:.1} (dsp={dsp:.1} rpc={:.1}) last_token={:.1} ms | dsp: qkv={qkv:.1} attn={attn:.1}{attn_detail} o={o:.1} gate_up={gu:.1} geglu={geglu:.1} down={down:.1} ple={ple:.1} | hmx: ran={} fallback={}",
            self.chunks,
            ms(self.embed),
            ms(self.ple),
            ms(self.rope),
            ms(self.slabs),
            ms(self.slabs) - dsp,
            ms(self.last),
            self.hmx_matmuls,
            self.hmx_fallbacks,
        );
    }
}

impl Gemma4HexagonSession {
    pub fn new(model: Arc<Gemma4HexagonModel>, max_ctx: usize, cpu_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let kv_size = model.kv_total_bytes;
        let kv_ptr = model.rpc.alloc_rpcmem(kv_size)?;
        unsafe { std::ptr::write_bytes(kv_ptr, 0, kv_size) };

        let mut kv_dsp_va = 0u64;
        if let Ok(fd) = model.rpc.to_fd(kv_ptr) {
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: kv_ptr.cast(), n_len: kv_size } }];
            let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
            if let Ok(rva) = model.rpc.map_static(fd, kv_ptr as u64, kv_size) {
                if rva != 0 && rva <= u32::MAX as u64 {
                    kv_dsp_va = rva;
                } else if rva != 0 {
                    model.rpc.unmap_static(rva, kv_size);
                }
            }
        }

        let n_thr = if cpu_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            cpu_threads
        };
        let hs = cfg.hidden_size;
        let ple_total = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;

        Ok(Self {
            max_ctx: max_ctx.min(model.max_ctx),
            pos: 0,
            kv_ptr,
            kv_size,
            kv_dsp_va,
            cpu_pool: CpuPool::new(n_thr),
            h: vec![0.0f32; hs],
            h_out: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            ple_tok: vec![0.0f32; ple_total],
            ple_all: vec![0.0f32; ple_total],
            ple_tmp_norm: vec![0.0f32; cfg.hidden_size_per_layer_input],
            aux_buf: vec![0.0f32; 768 + MAX_SLAB_LAYERS * cfg.hidden_size_per_layer_input],
            act_q: vec![0i8; hs],
            act_sc: vec![0.0f32; hs / 32],
            act_sum: vec![0i32; hs / 32],
            verify_h_in: Vec::new(),
            verify_h_out: Vec::new(),
            verify_norm: vec![0.0f32; 4 * hs],
            verify_ple_tok: Vec::new(),
            verify_ple_all: Vec::new(),
            verify_aux: Vec::new(),
            onecall_aux: Vec::new(),
            logits_batch: Vec::new(),
            mtp_kv_raw: Vec::new(),
            last_handoff_phases: HandoffPhaseTimings::default(),
            hex_argmax: crate::hex_argmax_enabled(),
            hex_onecall: crate::hex_onecall_enabled(),
            verify_top2: [crate::DspTop2::default(); 4],
            profile: crate::dense_profile_enabled(),
            logits_hash: crate::DENSE_LOGITS_HASH_INIT,
            prof_steps: 0,
            prof_minflt: 0,
            prof_majflt: 0,
            logits: vec![0.0f32; cfg.vocab_size],
            logits_valid: false,
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.verify_norm.fill(0.0);
        self.logits_valid = false;
    }

    #[inline]
    pub fn kv_dsp_va(&self) -> Option<u32> {
        if self.kv_dsp_va != 0 && self.kv_dsp_va <= u32::MAX as u64 {
            Some(self.kv_dsp_va as u32)
        } else {
            None
        }
    }

    /// Final hidden state AFTER the target's final RMSNorm, length `hidden_size`, for row `row`
    /// of the last `forward_verify_batch` / `forward_verify_batch_greedy`, or row `0` after
    /// `forward_token(..., true)` or the end of `prefill_tokens`.
    #[inline]
    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        &self.verify_norm[row * hs..(row + 1) * hs]
    }

    /// Read K and V of the last non-shared sliding layer and the last non-shared full layer for
    /// positions `[from, to)`, laid out as `f32` `[slot, kv_heads, head_dim]` (matching
    /// `Gemma4CpuSession`). Returns an error for positions already evicted from the sliding window.
    pub fn read_mtp_kv(
        &mut self,
        from: usize,
        to: usize,
        out: &mut MtpKvSlots,
    ) -> Result<(), String> {
        let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(&self.model.kv_layout)?;
        let sw_desc = self.model.kv_layout[sw_idx];
        let fl_desc = self.model.kv_layout[fl_idx];
        let sliding_window = self.model.cfg.sliding_window;
        validate_mtp_kv_range(&sw_desc, &fl_desc, sliding_window, self.pos, from, to)?;

        let n_slots = to - from;
        if n_slots == 0 {
            out.sliding_k.clear();
            out.sliding_v.clear();
            out.full_k.clear();
            out.full_v.clear();
            return Ok(());
        }

        // Fast path: DSP Method 25 copies only the requested slots directly from L2-hot
        // kv_dsp_va (both F16 Vhf and Q8_G32, avoiding a full KV cache flush every draft round).
        if self.kv_dsp_va != 0 && n_slots <= 256 {
            self.model.ensure_dsp_active()?;
            let fmt = self.model.kv_format;
            let sw_bytes =
                n_slots * sw_desc.n_kv * gemma4_mtp_kv_raw_row_bytes(fmt, sw_desc.head_dim);
            let fl_bytes =
                n_slots * fl_desc.n_kv * gemma4_mtp_kv_raw_row_bytes(fmt, fl_desc.head_dim);
            let need_bytes = 2 * (sw_bytes + fl_bytes);
            if self.mtp_kv_raw.len() < need_bytes {
                self.mtp_kv_raw.resize(need_bytes, 0u8);
            }
            let params = [
                self.kv_dsp_va as u32,
                sw_desc.k_off as u32,
                sw_desc.v_off as u32,
                sw_desc.n_kv as u32,
                sw_desc.head_dim as u32,
                sw_desc.cap as u32,
                fl_desc.k_off as u32,
                fl_desc.v_off as u32,
                fl_desc.n_kv as u32,
                fl_desc.head_dim as u32,
                fl_desc.cap as u32,
                from as u32,
                to as u32,
                (from % sw_desc.cap) as u32,
                crate::hex_kv_format_to_dsp_u32(fmt, false),
            ];
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: params.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&params),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.mtp_kv_raw.as_mut_ptr().cast(),
                        n_len: need_bytes,
                    },
                },
            ];
            self.model.rpc.invoke(self.model.dsp_handle, 25, 1, 1, &mut args)?;
            return unpack_gemma4_mtp_kv_raw(
                &self.mtp_kv_raw[..need_bytes],
                &sw_desc,
                &fl_desc,
                n_slots,
                out,
            );
        }

        // Bulk or non-static-VA fallback: flush kv_ptr if statically mapped and unpack directly.
        if self.kv_dsp_va != 0 {
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        }
        let kv_slice = unsafe { std::slice::from_raw_parts(self.kv_ptr, self.kv_size) };
        read_gemma4_mtp_kv_from_buf(
            kv_slice,
            &self.model.kv_layout,
            sliding_window,
            self.pos,
            from,
            to,
            out,
        )
    }

    /// Returns whether speculative verification of `batch_len` (1..=4) tokens can roll back cleanly in O(1)
    /// without overwriting live sliding-window KV slots.
    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        if batch_len < 1 || batch_len > 4 || self.pos + batch_len > self.max_ctx {
            return false;
        }
        let sw = self.model.cfg.sliding_window;
        if sw == 0 {
            return true;
        }
        let cap = (sw + 32).min(self.max_ctx);
        self.pos + batch_len <= cap || cap >= sw + batch_len
    }

    /// Hint the OS (`MADV_WILLNEED`) to begin fetching PLE rows for drafted tokens early.
    #[inline]
    pub fn hint_ple_tokens(&self, tokens: &[u32]) {
        if self.model.ple_random && !tokens.is_empty() {
            self.model.weights.hint_rows("ple", tokens);
        }
    }

    #[inline]
    fn can_dsp_lm_top2(&self) -> bool {
        self.hex_argmax && !self.model.lm_head_is_q3 && self.model.lm_head_dsp_va != 0
    }

    #[inline]
    fn can_dsp_onecall(&self) -> bool {
        let m = &self.model;
        let ple_dim = m.cfg.hidden_size_per_layer_input;
        self.hex_onecall
            && self.can_dsp_lm_top2()
            && self.kv_dsp_va != 0
            && m.meta_dsp_va != 0
            && (ple_dim == 0
                || (m.ple_mp_dsp_va != 0
                    && m.meta_ple_norm_off != 0
                    && ple_dim <= 512
                    && 4 * m.cfg.num_hidden_layers * ple_dim <= 65536))
    }

    /// Single-FastRPC whole-model greedy step (`B=1..=4`) via Method 29 (`op_run_dense_step`).
    /// Writes post-final-RMSNorm hidden states into `self.verify_norm[0..b * hs]` (for MTP
    /// `verify_hidden` and rare Gemma softcap fallback) and greedy token IDs into `out_tokens`.
    fn run_onecall_step(&mut self, tokens: &[u32], out_tokens: &mut [u32]) -> Result<(), String> {
        let b = tokens.len();
        debug_assert!(b >= 1 && b <= 4 && out_tokens.len() >= b);
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let prof = self.profile;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;

        if self.verify_h_in.len() < 4 * hs {
            self.verify_h_in.resize(4 * hs, 0.0f32);
        }
        let aux_f32_len = b * 768 + b * ple_total;
        if self.onecall_aux.len() < 4 * (768 + ple_total) {
            self.onecall_aux.resize(4 * (768 + ple_total), 0.0f32);
        }

        let t_ple0 = prof.then(std::time::Instant::now);
        let flt0 = if prof { crate::process_page_faults() } else { (0, 0) };
        if ple_dim > 0 && model.ple_random && b > 1 {
            model.weights.hint_rows("ple", tokens);
        }

        let embed_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt();
        let off_cos_s = 0usize;
        let off_sin_s = b * 128;
        let off_cos_f = b * 256;
        let off_sin_f = b * 512;
        let off_ple_tok = b * 768;

        for t in 0..b {
            let tok = tokens[t] as usize;
            let ht = &mut self.verify_h_in[t * hs..(t + 1) * hs];
            model.weights.lookup_row_f32("embed", tok, ht)?;
            for v in ht.iter_mut() {
                *v *= embed_scale;
            }
            if ple_dim > 0 {
                let pt = &mut self.onecall_aux[off_ple_tok + t * ple_total..off_ple_tok + (t + 1) * ple_total];
                model.weights.lookup_row_f32("ple", tok, pt)?;
                for v in pt.iter_mut() {
                    *v *= tok_scale;
                }
            }
            let pos_f = (pos0 + t) as f32;
            for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.onecall_aux[off_cos_s + t * 128 + i] = ang.cos();
                self.onecall_aux[off_sin_s + t * 128 + i] = ang.sin();
            }
            for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.onecall_aux[off_cos_f + t * 256 + i] = ang.cos();
                self.onecall_aux[off_sin_f + t * 256 + i] = ang.sin();
            }
        }
        let cpu_ple_ms = crate::elapsed_ms(t_ple0);
        let (dmin, dmaj) = if prof {
            let flt1 = crate::process_page_faults();
            let dmin = flt1.0.saturating_sub(flt0.0);
            let dmaj = flt1.1.saturating_sub(flt0.1);
            self.prof_minflt += dmin;
            self.prof_majflt += dmaj;
            (dmin, dmaj)
        } else {
            (0, 0)
        };

        let desc = crate::DenseStepDesc {
            arch: crate::DENSE_ARCH_GEMMA4,
            batch: b as u32,
            pos0: pos0 as u32,
            num_slabs: model.slabs.len() as u32,
            hidden_size: hs as u32,
            vocab_size: vocab as u32,
            num_layers: cfg.num_hidden_layers as u32,
            ple_dim: ple_dim as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            mp_scale: (hs as f32).powf(-0.5),
            inv_sqrt2: std::f32::consts::FRAC_1_SQRT_2,
            slab_descs_dsp_va: model.meta_dsp_va as u32,
            kv_state_dsp_va: self.kv_dsp_va as u32,
            snap_dsp_va: 0,
            snap_step_stride: 0,
            final_norm_dsp_va: (model.meta_dsp_va + model.meta_final_norm_off as u64) as u32,
            ple_norm_dsp_va: if ple_dim > 0 {
                (model.meta_dsp_va + model.meta_ple_norm_off as u64) as u32
            } else {
                0
            },
            ple_mp_dsp_va: model.ple_mp_dsp_va as u32,
            ple_mp_is_q3: u32::from(model.ple_mp_is_q3),
            ple_mp_hi_off: model.ple_mp_hi_off,
            ple_mp_sc_off: model.ple_mp_sc_off,
            lm_head_dsp_va: model.lm_head_dsp_va as u32,
            lm_head_sc_off: model.lm_head_sc_off,
            flags: (if model.lm_head_striped { crate::DENSE_STEP_FLAG_LM_HEAD_STRIPED } else { 0 })
                | (if model.ple_mp_striped { crate::DENSE_STEP_FLAG_PLE_MP_STRIPED } else { 0 }),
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
                    pv: self.onecall_aux.as_ptr() as *mut c_void,
                    n_len: aux_f32_len * 4,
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

        let t_am0 = prof.then(std::time::Instant::now);
        let cap = cfg.final_logit_softcapping;
        for t in 0..b {
            out_tokens[t] = match crate::resolve_top2_softcap(self.verify_top2[t], cap) {
                Some(id) => id,
                None => {
                    model.invoke_dsp_mat(
                        model.lm_head_dsp_va,
                        model.lm_head_is_q3,
                        model.lm_head_striped,
                        model.lm_head_hi_off,
                        model.lm_head_sc_off,
                        vocab,
                        hs,
                        1,
                        &self.verify_norm[t * hs..(t + 1) * hs],
                        &mut self.logits,
                    )?;
                    argmax_softcap_exact(&self.logits, cap)
                }
            };
        }
        let am_ms = crate::elapsed_ms(t_am0);

        self.pos += b;
        self.logits_valid = false;
        if prof {
            for t in 0..b {
                self.logits_hash =
                    crate::hash_top2_entry(self.logits_hash, out_tokens[t], self.verify_top2[t]);
            }
            self.prof_steps += 1;
            let total_dsp_ms = crate::ticks_to_ms(stats[1]);
            let ple_dsp_ms = crate::ticks_to_ms(stats[2]);
            let lm_dsp_ms = crate::ticks_to_ms(stats[3]);
            let slabs_dsp_ms = crate::ticks_to_ms(stats[11]);
            let dsp_mhz = if stats[1] > 0 {
                (stats[0] as f64 / (stats[1] as f64 / 19_200_000.0)) / 1e6
            } else {
                0.0
            };
            eprintln!(
                "[prof B={b} pos={pos0}] ple={:.1}(dsp={ple_dsp_ms:.1} flt={dmin}/{dmaj}) dsp={slabs_dsp_ms:.1}({dsp_mhz:.0}MHz) [qkv={:.1} attn={:.1} o={:.1} gu={:.1} geglu={:.1} dn={:.1} ple_d={:.1}] rpc={:.1} lm={lm_dsp_ms:.1}(dsp={lm_dsp_ms:.1}) argmax={am_ms:.2}",
                cpu_ple_ms + ple_dsp_ms,
                crate::ticks_to_ms(stats[4]),
                crate::ticks_to_ms(stats[5]),
                crate::ticks_to_ms(stats[6]),
                crate::ticks_to_ms(stats[7]),
                crate::ticks_to_ms(stats[8]),
                crate::ticks_to_ms(stats[9]),
                crate::ticks_to_ms(stats[10]),
                call_wall_ms - total_dsp_ms,
            );
        }
        Ok(())
    }

    /// Batched speculative verification for Gemma 4 (`1..=4` tokens) on Hexagon v75 4-HVX + 8 MB VTCM!
    /// Shared internal verify batch execution. When `want_full_logits` is false and DSP top-2 is enabled,
    /// populates `self.verify_top2[0..b]` without allocating or reading back `B * vocab` scores.
    fn forward_verify_batch_raw(&mut self, tokens: &[u32], want_full_logits: bool) -> Result<Option<Gemma4VerifyProf>, String> {
        let b = tokens.len();
        if b < 1 || b > 4 {
            return Err("Gemma4 forward_verify_batch expects 1..=4 tokens".into());
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }

        let prof = self.profile;
        let use_top2 = !want_full_logits && self.can_dsp_lm_top2();
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;

        // Lazily allocate reusable verify buffers once (0 extra RAM when AEGON_SPECULATIVE=0, 0 per-step allocs!)
        // `run_onecall_step` sizes only the buffers it uses, so check each one.
        grow_zeroed(&mut self.verify_h_in, 4 * hs);
        grow_zeroed(&mut self.verify_h_out, 4 * hs);
        grow_zeroed(&mut self.verify_norm, 4 * hs);
        grow_zeroed(&mut self.verify_aux, 4 * (768 + MAX_SLAB_LAYERS * ple_dim));
        grow_zeroed(&mut self.verify_ple_tok, 4 * ple_total);
        grow_zeroed(&mut self.verify_ple_all, 4 * ple_total);
        if !use_top2 && self.logits_batch.len() < 4 * vocab {
            self.logits_batch.resize(4 * vocab, 0.0f32);
        }

        let t_ple0 = prof.then(std::time::Instant::now);
        let flt0 = if prof { crate::process_page_faults() } else { (0, 0) };
        let mut ple_dsp_ticks = 0u64;
        let embed_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt();
        let mp_scale = (hs as f32).powf(-0.5);
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        // Issue concurrent MADV_WILLNEED for all batch PLE rows before the first lookup.
        if ple_dim > 0 && model.ple_random && b > 1 {
            model.weights.hint_rows("ple", tokens);
        }

        // 1. Token embeddings + PLE token lookups for all `b` tokens
        for t in 0..b {
            let tok = tokens[t] as usize;
            let ht = &mut self.verify_h_in[t * hs..(t + 1) * hs];
            model.weights.lookup_row_f32("embed", tok, ht)?;
            for v in ht.iter_mut() {
                *v *= embed_scale;
            }
            if ple_dim > 0 {
                let pt = &mut self.verify_ple_tok[t * ple_total..(t + 1) * ple_total];
                model.weights.lookup_row_f32("ple", tok, pt)?;
                for v in pt.iter_mut() {
                    *v *= tok_scale;
                }
            }
        }

        // 2. Batched `ple_model_proj` across all `b` tokens (1 DSP Method 10 call when mapped!)
        if ple_dim > 0 {
            if model.ple_mp_dsp_va != 0 {
                ple_dsp_ticks = model.invoke_dsp_mat(
                    model.ple_mp_dsp_va,
                    model.ple_mp_is_q3,
                    model.ple_mp_striped,
                    model.ple_mp_hi_off,
                    model.ple_mp_sc_off,
                    ple_total,
                    hs,
                    b,
                    &self.verify_h_in,
                    &mut self.verify_ple_all,
                )?;
            } else {
                let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                for t in 0..b {
                    let ht = &self.verify_h_in[t * hs..(t + 1) * hs];
                    quantize_act_q8_g32(ht, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                    gemv_view_pool(
                        &self.cpu_pool,
                        ple_mp_view,
                        ht,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.verify_ple_all[t * ple_total..(t + 1) * ple_total],
                    );
                }
            }
            for t in 0..b {
                let base = t * ple_total;
                for l in 0..cfg.num_hidden_layers {
                    let sl = &mut self.verify_ple_all[base + l * ple_dim..base + (l + 1) * ple_dim];
                    for v in sl.iter_mut() {
                        *v *= mp_scale;
                    }
                    rmsnorm(sl, &model.ple_proj_norm, cfg.rms_norm_eps, &mut self.ple_tmp_norm);
                    let tok_s = &self.verify_ple_tok[base + l * ple_dim..base + (l + 1) * ple_dim];
                    for i in 0..ple_dim {
                        sl[i] = (self.ple_tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                    }
                }
            }
        }
        let ple_ms = crate::elapsed_ms(t_ple0);
        let (dmin, dmaj) = if prof {
            let flt1 = crate::process_page_faults();
            let dmin = flt1.0.saturating_sub(flt0.0);
            let dmaj = flt1.1.saturating_sub(flt0.1);
            self.prof_minflt += dmin;
            self.prof_majflt += dmaj;
            (dmin, dmaj)
        } else {
            (0, 0)
        };

        // 3. Pack RoPE cos/sin for all `b` tokens: [cos_s(b*128), sin_s(b*128), cos_f(b*256), sin_f(b*256)]
        let off_cos_s = 0usize;
        let off_sin_s = b * 128;
        let off_cos_f = b * 256;
        let off_sin_f = b * 512;
        let off_ple_slab = b * 768;
        for t in 0..b {
            let pos_f = (pos0 + t) as f32;
            for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.verify_aux[off_cos_s + t * 128 + i] = ang.cos();
                self.verify_aux[off_sin_s + t * 128 + i] = ang.sin();
            }
            for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.verify_aux[off_cos_f + t * 256 + i] = ang.cos();
                self.verify_aux[off_sin_f + t * 256 + i] = ang.sin();
            }
        }

        // 4. Execute ALL slabs (producer + KV-shared!) via Method 13 so EVERY token 0..b has exact final hidden state!
        let t_dsp0 = prof.then(std::time::Instant::now);
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 7];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 11];
        for slab in &model.slabs {
            let mut sd = slab.desc_template;
            sd.pos = pos0 as u32;
            sd.kv_dsp_va = self.kv_dsp_va as u32;
            let n_l = slab.end_layer - slab.start_layer;
            sd.num_layers = n_l as u32;

            let mut aux_f32_len = off_ple_slab;
            if ple_dim > 0 {
                for li in 0..n_l {
                    let l = slab.start_layer + li;
                    for t in 0..b {
                        let src = &self.verify_ple_all[t * ple_total + l * ple_dim..t * ple_total + (l + 1) * ple_dim];
                        let dst_off = off_ple_slab + (li * b + t) * ple_dim;
                        self.verify_aux[dst_off..dst_off + ple_dim].copy_from_slice(src);
                    }
                }
                aux_f32_len += n_l * b * ple_dim;
            }

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.kv_ptr.cast(), self.kv_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_aux.as_ptr() as *mut c_void, n_len: aux_f32_len * 4 } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_h_in.as_ptr() as *mut c_void, n_len: b * hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_h_out.as_mut_ptr().cast(), n_len: b * hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            model.rpc.invoke(model.dsp_handle, 13, 4, 3, &mut args)?;
            if prof {
                dsp_cycles += stats[0];
                dsp_ticks += stats[1];
                for k in 0..7 {
                    sub_ticks[k] += stats[4 + k];
                }
            }
            self.verify_h_in[..b * hs].copy_from_slice(&self.verify_h_out[..b * hs]);
        }
        let dsp_wall_ms = crate::elapsed_ms(t_dsp0);

        // 5. Final RMSNorm on all `b` tokens + ONE batched `lm_head` Method 10 call + logit softcapping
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
            let embed_view = model.weights.matrix("embed")?;
            for t in 0..b {
                let nt = &self.verify_norm[t * hs..(t + 1) * hs];
                quantize_act_q8_g32(nt, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                gemv_view_pool(
                    &self.cpu_pool,
                    embed_view,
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
        self.logits_valid = false;
        Ok(prof.then(|| Gemma4VerifyProf {
            pos0,
            b,
            ple_ms,
            ple_dsp_ms: crate::ticks_to_ms(ple_dsp_ticks),
            minflt: dmin,
            majflt: dmaj,
            dsp_wall_ms,
            dsp_ticks,
            dsp_cycles,
            sub_ticks,
            lm_ms,
            lm_dsp_ms: crate::ticks_to_ms(lm_dsp_ticks),
        }))
    }

    /// Evaluates ALL slabs (including KV-shared layers) via Method 13 + batched `ple_model_proj` & `lm_head`
    /// via Method 10, reading every weight row from LPDDR5X EXACTLY ONCE across all `B` tokens.
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let vp = self.forward_verify_batch_raw(tokens, true)?;
        let b = tokens.len();
        let vocab = self.model.cfg.vocab_size;
        let cap = self.model.cfg.final_logit_softcapping;

        let t_post0 = vp.as_ref().map(|_| std::time::Instant::now());
        if out_logits.len() < b {
            out_logits.resize_with(b, || vec![0.0f32; vocab]);
        }
        for t in 0..b {
            if out_logits[t].len() != vocab {
                out_logits[t].resize(vocab, 0.0f32);
            }
            out_logits[t].copy_from_slice(&self.logits_batch[t * vocab..(t + 1) * vocab]);
            if cap > 0.0 {
                let inv_cap = 1.0 / cap;
                for v in &mut out_logits[t] {
                    *v = softcap_logit(*v, cap, inv_cap);
                }
            }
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
    /// `forward_verify_batch`, returning DSP top-2 certificates (no 4 MB logits copy)
    /// with exact full-score fallback whenever Gemma softcap requires it.
    pub fn forward_verify_batch_greedy(
        &mut self,
        tokens: &[u32],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let b = tokens.len();
        if b < 1 || b > 4 {
            return Err("Gemma4 forward_verify_batch expects 1..=4 tokens".into());
        }
        if self.can_dsp_onecall() {
            out_tokens.resize(b, 0);
            return self.run_onecall_step(tokens, out_tokens);
        }
        let use_top2 = self.can_dsp_lm_top2();
        let vp = self.forward_verify_batch_raw(tokens, !use_top2)?;
        let hs = self.model.cfg.hidden_size;
        let vocab = self.model.cfg.vocab_size;
        let cap = self.model.cfg.final_logit_softcapping;
        let t_am0 = vp.as_ref().map(|_| std::time::Instant::now());
        out_tokens.clear();
        out_tokens.reserve(b);
        if use_top2 {
            for t in 0..b {
                let id = match crate::resolve_top2_softcap(self.verify_top2[t], cap) {
                    Some(id) => id,
                    None => {
                        let model = Arc::clone(&self.model);
                        model.invoke_dsp_mat(
                            model.lm_head_dsp_va,
                            model.lm_head_is_q3,
                            model.lm_head_striped,
                            model.lm_head_hi_off,
                            model.lm_head_sc_off,
                            vocab,
                            hs,
                            1,
                            &self.verify_norm[t * hs..(t + 1) * hs],
                            &mut self.logits,
                        )?;
                        argmax_softcap_exact(&self.logits, cap)
                    }
                };
                out_tokens.push(id);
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
                out_tokens.push(argmax_softcap_exact(row, cap));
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

    /// O(1) zero-copy rollback for Gemma 4 Hexagon speculative verification!
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        self.pos = self.pos - batch_len + keep_tokens;
        self.logits_valid = false;
        Ok(())
    }

    /// Batched 4-HVX + 8 MB VTCM prefill (`B = 32` rows per slab pass via DSP Method 13)
    /// supporting mixed token and image spans.
    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let hs = self.model.cfg.hidden_size;
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(hs)?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let (rows, _) = flatten_spans(spans, self.pos as u32, false);
        if rows.len() <= 1 {
            for (i, inp) in rows.iter().enumerate() {
                self.forward_row(inp.row, i + 1 == rows.len())?;
            }
            return Ok(());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;
        let first_shared = cfg.first_kv_shared_layer();
        let default_prefill_b = if model.hmx_on { 128usize } else { 32usize };
        let prefill_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_prefill_b)
            .clamp(1, 128);

        let mut h_in_b = vec![0.0f32; prefill_b * hs];
        let mut h_out_b = vec![0.0f32; prefill_b * hs];
        let mut ple_tok_b = vec![0.0f32; if ple_dim > 0 { prefill_b * ple_total } else { 0 }];
        let mut ple_all_b = vec![0.0f32; if ple_dim > 0 { prefill_b * ple_total } else { 0 }];
        let mut aux_b = vec![0.0f32; prefill_b * (768 + MAX_SLAB_LAYERS * ple_dim)];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 17];

        let embed_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt();
        let mp_scale = (hs as f32).powf(-0.5);
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        struct EmbedPleJob<'a> {
            weights: &'a WeightSource,
            rows: &'a [PrefillInput<'a>],
            h_in_ptr: *mut f32,
            ple_tok_ptr: *mut f32,
            hs: usize,
            ple_dim: usize,
            ple_total: usize,
            embed_scale: f32,
            tok_scale: f32,
            err: std::sync::Mutex<Option<String>>,
        }
        fn embed_ple_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
            let ctx = unsafe { &*(ctx_ptr as *const EmbedPleJob<'_>) };
            let b = ctx.rows.len();
            let chunk = b.div_ceil(n_thr);
            let t0 = tid * chunk;
            let t1 = (t0 + chunk).min(b);
            for t in t0..t1 {
                let ht = unsafe {
                    std::slice::from_raw_parts_mut(ctx.h_in_ptr.add(t * ctx.hs), ctx.hs)
                };
                let ple_tid = match ctx.rows[t].row {
                    PrefillRow::Token(tok) => {
                        if let Err(e) = ctx.weights.lookup_row_f32("embed", tok as usize, ht) {
                            let mut g = ctx.err.lock().unwrap();
                            if g.is_none() { *g = Some(e); }
                            return;
                        }
                        for v in ht.iter_mut() {
                            *v *= ctx.embed_scale;
                        }
                        tok as usize
                    }
                    PrefillRow::Embed(embed) => {
                        ht.copy_from_slice(embed);
                        0
                    }
                };
                if ctx.ple_dim > 0 {
                    let pt = unsafe {
                        std::slice::from_raw_parts_mut(
                            ctx.ple_tok_ptr.add(t * ctx.ple_total),
                            ctx.ple_total,
                        )
                    };
                    if let Err(e) = ctx.weights.lookup_row_f32("ple", ple_tid, pt) {
                        let mut g = ctx.err.lock().unwrap();
                        if g.is_none() { *g = Some(e); }
                        return;
                    }
                    for v in pt.iter_mut() {
                        *v *= ctx.tok_scale;
                    }
                }
            }
        }

        struct PleCombineJob<'a> {
            ple_all_ptr: *mut f32,
            ple_tok_ptr: *const f32,
            ple_proj_norm: &'a [f32],
            b: usize,
            num_layers: usize,
            ple_dim: usize,
            ple_total: usize,
            mp_scale: f32,
            eps: f32,
            inv_sqrt2: f32,
        }
        fn ple_combine_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
            let ctx = unsafe { &*(ctx_ptr as *const PleCombineJob<'_>) };
            let chunk = ctx.b.div_ceil(n_thr);
            let t0 = tid * chunk;
            let t1 = (t0 + chunk).min(ctx.b);
            if t0 >= t1 {
                return;
            }
            let mut tmp_norm = vec![0.0f32; ctx.ple_dim];
            for t in t0..t1 {
                let base = t * ctx.ple_total;
                for l in 0..ctx.num_layers {
                    let off = base + l * ctx.ple_dim;
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut(ctx.ple_all_ptr.add(off), ctx.ple_dim)
                    };
                    for v in sl.iter_mut() {
                        *v *= ctx.mp_scale;
                    }
                    rmsnorm(sl, ctx.ple_proj_norm, ctx.eps, &mut tmp_norm);
                    let tok_s = unsafe {
                        std::slice::from_raw_parts(ctx.ple_tok_ptr.add(off), ctx.ple_dim)
                    };
                    for i in 0..ctx.ple_dim {
                        sl[i] = (tmp_norm[i] + tok_s[i]) * ctx.inv_sqrt2;
                    }
                }
            }
        }

        let mut prof = crate::dense_profile_enabled().then(Gemma4PrefillProf::default);
        let mut offset = 0usize;
        while offset < rows.len() {
            let t_chunk = std::time::Instant::now();
            let b = (rows.len() - offset).min(prefill_b);
            let pos0 = self.pos;
            if pos0 + b > self.max_ctx {
                return Err("context length exceeded".into());
            }
            let is_final = offset + b == rows.len();

            // 1. Parallel lookup of embeddings (+ PLE token rows, using id 0 for images) on cpu_pool
            {
                let job = EmbedPleJob {
                    weights: &model.weights,
                    rows: &rows[offset..offset + b],
                    h_in_ptr: h_in_b.as_mut_ptr(),
                    ple_tok_ptr: ple_tok_b.as_mut_ptr(),
                    hs,
                    ple_dim,
                    ple_total,
                    embed_scale,
                    tok_scale,
                    err: std::sync::Mutex::new(None),
                };
                self.cpu_pool.dispatch(&job, embed_ple_worker);
                if let Some(e) = job.err.into_inner().unwrap() {
                    return Err(e);
                }
            }

            let t_ple = std::time::Instant::now();

            // 2. Batched `ple_model_proj` across all `b` tokens (1 DSP Method 10 call when mapped!)
            if ple_dim > 0 {
                if model.ple_mp_dsp_va != 0 {
                    let (_, hmx_ran, hmx_fb) = model.invoke_dsp_mat_ex(
                        model.ple_mp_dsp_va,
                        model.ple_mp_is_q3,
                        model.ple_mp_striped,
                        model.ple_mp_hi_off,
                        model.ple_mp_sc_off,
                        ple_total,
                        hs,
                        b,
                        &h_in_b,
                        &mut ple_all_b,
                        model.hmx_on,
                    )?;
                    if let Some(p) = prof.as_mut() {
                        p.hmx_matmuls += hmx_ran;
                        p.hmx_fallbacks += hmx_fb;
                    }
                } else {
                    let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                    for t in 0..b {
                        let ht = &h_in_b[t * hs..(t + 1) * hs];
                        quantize_act_q8_g32(ht, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                        gemv_view_pool(
                            &self.cpu_pool,
                            ple_mp_view,
                            ht,
                            &self.act_q,
                            &self.act_sc,
                            &self.act_sum,
                            &mut ple_all_b[t * ple_total..(t + 1) * ple_total],
                        );
                    }
                }
                let combine_job = PleCombineJob {
                    ple_all_ptr: ple_all_b.as_mut_ptr(),
                    ple_tok_ptr: ple_tok_b.as_ptr(),
                    ple_proj_norm: &model.ple_proj_norm,
                    b,
                    num_layers: cfg.num_hidden_layers,
                    ple_dim,
                    ple_total,
                    mp_scale,
                    eps: cfg.rms_norm_eps,
                    inv_sqrt2,
                };
                self.cpu_pool.dispatch(&combine_job, ple_combine_worker);
            }

            let t_rope = std::time::Instant::now();

            // 3. Pack RoPE cos/sin for all `b` tokens: [cos_s(b*128), sin_s(b*128), cos_f(b*256), sin_f(b*256)]
            let off_cos_s = 0usize;
            let off_sin_s = b * 128;
            let off_cos_f = b * 256;
            let off_sin_f = b * 512;
            let off_ple_slab = b * 768;
            for t in 0..b {
                let pos_f = (pos0 + t) as f32;
                for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    aux_b[off_cos_s + t * 128 + i] = ang.cos();
                    aux_b[off_sin_s + t * 128 + i] = ang.sin();
                }
                for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    aux_b[off_cos_f + t * 256 + i] = ang.cos();
                    aux_b[off_sin_f + t * 256 + i] = ang.sin();
                }
            }

            let t_slabs = std::time::Instant::now();

            // 4. Execute all KV-producer slabs (0..first_shared) in batched Method 13!
            for slab in &model.slabs {
                if slab.start_layer >= first_shared {
                    break;
                }
                let mut sd = slab.desc_template;
                sd.pos = pos0 as u32;
                sd.kv_dsp_va = self.kv_dsp_va as u32;
                let active_end = slab.end_layer.min(first_shared);
                let n_l = active_end - slab.start_layer;
                sd.num_layers = n_l as u32;

                let mut aux_f32_len = off_ple_slab;
                if ple_dim > 0 {
                    // Layout [li][t][ple_dim] so each layer's PLE is contiguous across all `b` tokens!
                    for li in 0..n_l {
                        let l = slab.start_layer + li;
                        for t in 0..b {
                            let src = &ple_all_b[t * ple_total + l * ple_dim..t * ple_total + (l + 1) * ple_dim];
                            let dst_off = off_ple_slab + (li * b + t) * ple_dim;
                            aux_b[dst_off..dst_off + ple_dim].copy_from_slice(src);
                        }
                    }
                    aux_f32_len += n_l * b * ple_dim;
                }

                let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                    ((&mut dummy_in as *mut u32).cast(), 4usize)
                } else {
                    (slab.ptr.cast(), slab.size)
                };
                let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                    ((&mut dummy_out as *mut u32).cast(), 4usize)
                } else {
                    (self.kv_ptr.cast(), self.kv_size)
                };

                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                    RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                    RemoteArg { buf: RemoteBuf { pv: aux_b.as_ptr() as *mut c_void, n_len: aux_f32_len * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_in_b.as_ptr() as *mut c_void, n_len: b * hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_out_b.as_mut_ptr().cast(), n_len: b * hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                model.rpc.invoke(model.dsp_handle, 13, 4, 3, &mut args)?;
                if let Some(p) = prof.as_mut() {
                    p.dsp_ticks += stats[1];
                    for (sum, v) in p.sub_ticks.iter_mut().zip(&stats[4..11]) {
                        *sum += v;
                    }
                    p.hmx_matmuls += stats[11];
                    p.hmx_fallbacks += stats[12];
                    for (sum, v) in p.attn_sub_ticks.iter_mut().zip(&stats[13..17]) {
                        *sum += v;
                    }
                }
                h_in_b[..b * hs].copy_from_slice(&h_out_b[..b * hs]);
            }

            if let Some(p) = prof.as_mut() {
                p.chunks += 1;
                p.embed += t_ple - t_chunk;
                p.ple += t_rope - t_ple;
                p.rope += t_slabs - t_rope;
                p.slabs += t_slabs.elapsed();
            }
            let t_final = std::time::Instant::now();

            // 5. On the final chunk, run KV-shared layers ONLY for the final token (b - 1), then lm_head!
            if is_final {
                let last_t = b - 1;
                let last_pos = pos0 + last_t;
                self.h.copy_from_slice(&h_in_b[last_t * hs..b * hs]);

                // Single-token RoPE for last_pos into self.aux_buf[0..768]
                let pos_f = last_pos as f32;
                for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    self.aux_buf[i] = ang.cos();
                    self.aux_buf[128 + i] = ang.sin();
                }
                for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    self.aux_buf[256 + i] = ang.cos();
                    self.aux_buf[512 + i] = ang.sin();
                }

                for slab in &model.slabs {
                    if slab.start_layer < first_shared {
                        continue;
                    }
                    let mut sd = slab.desc_template;
                    sd.pos = last_pos as u32;
                    sd.kv_dsp_va = self.kv_dsp_va as u32;
                    let n_l = slab.end_layer - slab.start_layer;
                    sd.num_layers = n_l as u32;

                    if ple_dim > 0 {
                        let base = last_t * ple_total;
                        let src = &ple_all_b[base + slab.start_layer * ple_dim..base + (slab.start_layer + n_l) * ple_dim];
                        self.aux_buf[768..768 + n_l * ple_dim].copy_from_slice(src);
                    }

                    let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                        ((&mut dummy_in as *mut u32).cast(), 4usize)
                    } else {
                        (slab.ptr.cast(), slab.size)
                    };
                    let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                        ((&mut dummy_out as *mut u32).cast(), 4usize)
                    } else {
                        (self.kv_ptr.cast(), self.kv_size)
                    };

                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                        RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                        RemoteArg { buf: RemoteBuf { pv: self.aux_buf.as_ptr() as *mut c_void, n_len: self.aux_buf.len() * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: self.h.as_ptr() as *mut c_void, n_len: hs * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: self.h_out.as_mut_ptr().cast(), n_len: hs * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    model.rpc.invoke(model.dsp_handle, 4, 4, 3, &mut args)?;
                    self.h.copy_from_slice(&self.h_out);
                }

                // Final RMSNorm + tied LM head + logit softcapping
                rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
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
                    let embed_view = model.weights.matrix("embed")?;
                    gemv_view_pool(
                        &self.cpu_pool,
                        embed_view,
                        &self.norm_buf,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.logits,
                    );
                }
                if cfg.final_logit_softcapping > 0.0 {
                    let cap = cfg.final_logit_softcapping;
                    let inv_cap = 1.0 / cap;
                    for v in &mut self.logits {
                        let x = *v * inv_cap;
                        let t = if x >= 4.97 {
                            1.0
                        } else if x <= -4.97 {
                            -1.0
                        } else {
                            let x2 = x * x;
                            x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
                                / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
                        };
                        *v = cap * t;
                    }
                }
                self.logits_valid = true;
            } else {
                self.logits_valid = false;
            }

            if let Some(p) = prof.as_mut() {
                p.last += t_final.elapsed();
            }
            self.pos += b;
            offset += b;
        }
        if let Some(p) = prof {
            p.emit(rows.len());
        }
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

    pub fn yield_dsp(&mut self) {
        self.model.yield_dsp();
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        self.forward_row(PrefillRow::Token(token_id), compute_logits)
    }

    /// Greedy plain-decode fast path: computes top-2 on the DSP for `lm_head` (skipping the 1 MB
    /// logits transfer and CPU softcap/scan), falling back to full scores if the Gemma softcap
    /// certificate is inconclusive or if `AEGON_HEX_ARGMAX=0`.
    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        self.model.ensure_dsp_active()?;
        if self.can_dsp_onecall() {
            let mut out = [0u32; 1];
            self.run_onecall_step(&[token_id], &mut out)?;
            return Ok(out[0]);
        }
        if !self.can_dsp_lm_top2() {
            self.forward_row(PrefillRow::Token(token_id), true)?;
            return Ok(argmax_raw(&self.logits));
        }
        self.forward_row_impl(PrefillRow::Token(token_id), true, true)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, compute_logits: bool) -> Result<(), String> {
        let _ = self.forward_row_impl(row, compute_logits, false)?;
        Ok(())
    }

    fn forward_row_impl(&mut self, row: PrefillRow<'_>, compute_logits: bool, top2_only: bool) -> Result<u32, String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;

        let prof = self.profile && compute_logits;
        let t_tok0 = prof.then(std::time::Instant::now);
        let flt0 = if prof { crate::process_page_faults() } else { (0, 0) };
        let mut ple_dsp_ticks = 0u64;
        // 1. Token embedding lookup (zero-copy mmap) or ready image row
        let ple_tid = match row {
            PrefillRow::Token(token_id) => {
                model.weights.lookup_row_f32("embed", token_id as usize, &mut self.h)?;
                let embed_scale = (hs as f32).sqrt();
                for v in &mut self.h {
                    *v *= embed_scale;
                }
                token_id as usize
            }
            PrefillRow::Embed(embed) => {
                self.h.copy_from_slice(embed);
                0
            }
        };

        // 2. Per-Layer Embeddings (PLE: mmap lookup using id 0 for images + ple_model_proj of `self.h`)
        let ple_dim = cfg.hidden_size_per_layer_input;
        if ple_dim > 0 {
            let ple_total = cfg.num_hidden_layers * ple_dim;
            model.weights.lookup_row_f32("ple", ple_tid, &mut self.ple_tok)?;
            let tok_scale = (ple_dim as f32).sqrt();
            for v in &mut self.ple_tok {
                *v *= tok_scale;
            }

            if model.ple_mp_dsp_va != 0 {
                ple_dsp_ticks = model.invoke_dsp_mat(
                    model.ple_mp_dsp_va,
                    model.ple_mp_is_q3,
                    model.ple_mp_striped,
                    model.ple_mp_hi_off,
                    model.ple_mp_sc_off,
                    ple_total,
                    hs,
                    1,
                    &self.h,
                    &mut self.ple_all,
                )?;
            } else {
                quantize_act_q8_g32(&self.h, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                gemv_view_pool(
                    &self.cpu_pool,
                    ple_mp_view,
                    &self.h,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.ple_all,
                );
            }
            let mp_scale = (hs as f32).powf(-0.5);
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            for l in 0..cfg.num_hidden_layers {
                let sl = &mut self.ple_all[l * ple_dim..(l + 1) * ple_dim];
                for v in sl.iter_mut() {
                    *v *= mp_scale;
                }
                rmsnorm(sl, &model.ple_proj_norm, cfg.rms_norm_eps, &mut self.ple_tmp_norm);
                let tok_s = &self.ple_tok[l * ple_dim..(l + 1) * ple_dim];
                for i in 0..ple_dim {
                    sl[i] = (self.ple_tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                }
            }
        }
        let ple_ms = crate::elapsed_ms(t_tok0);
        let (dmin, dmaj) = if prof {
            let flt1 = crate::process_page_faults();
            let dmin = flt1.0.saturating_sub(flt0.0);
            let dmaj = flt1.1.saturating_sub(flt0.1);
            self.prof_minflt += dmin;
            self.prof_majflt += dmaj;
            (dmin, dmaj)
        } else {
            (0, 0)
        };

        // 3. RoPE cos/sin into aux_buf[0..768]
        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[i] = ang.cos();
            self.aux_buf[128 + i] = ang.sin();
        }
        for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[256 + i] = ang.cos();
            self.aux_buf[512 + i] = ang.sin();
        }

        // 4. Execute layer slabs on Hexagon v75 (4 HVX threads + 8 MB VTCM!)
        let t_dsp0 = prof.then(std::time::Instant::now);
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 7];
        let max_layer = if compute_logits {
            cfg.num_hidden_layers
        } else {
            cfg.first_kv_shared_layer()
        };

        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 11];
        for slab in &model.slabs {
            if slab.start_layer >= max_layer {
                break;
            }
            let mut sd = slab.desc_template;
            sd.pos = pos as u32;
            sd.kv_dsp_va = self.kv_dsp_va as u32;
            let active_end = slab.end_layer.min(max_layer);
            sd.num_layers = (active_end - slab.start_layer) as u32;

            if ple_dim > 0 {
                let n_l = sd.num_layers as usize;
                let src = &self.ple_all[slab.start_layer * ple_dim..(slab.start_layer + n_l) * ple_dim];
                self.aux_buf[768..768 + n_l * ple_dim].copy_from_slice(src);
            }

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.kv_ptr.cast(), self.kv_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(),
                        n_len: std::mem::size_of::<SlabDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: self.aux_buf.len() * 4,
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
                RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 4, 4, 3, &mut args)?;
            if prof {
                dsp_cycles += stats[0];
                dsp_ticks += stats[1];
                for k in 0..7 {
                    sub_ticks[k] += stats[4 + k];
                }
            }
            self.h.copy_from_slice(&self.h_out);
        }
        let dsp_wall_ms = crate::elapsed_ms(t_dsp0);

        // 5. Final RMSNorm + tied LM head (Hexagon HVX slab when mapped, else ARM64 sdot pool) + logit softcapping
        let t_lm0 = prof.then(std::time::Instant::now);
        let mut lm_dsp_ticks = 0u64;
        let mut argmax_id = 0u32;
        let mut argmax_ms = 0.0f64;
        let mut top2_res = crate::DspTop2::default();
        if compute_logits {
            rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            self.verify_norm[..hs].copy_from_slice(&self.norm_buf);
            if top2_only && self.can_dsp_lm_top2() {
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
                let t_am0 = prof.then(std::time::Instant::now);
                let cap = cfg.final_logit_softcapping;
                argmax_id = match crate::resolve_top2_softcap(top2_res, cap) {
                    Some(id) => id,
                    None => {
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
                        argmax_softcap_exact(&self.logits, cap)
                    }
                };
                argmax_ms = crate::elapsed_ms(t_am0);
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
                let embed_view = model.weights.matrix("embed")?;
                gemv_view_pool(
                    &self.cpu_pool,
                    embed_view,
                    &self.norm_buf,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits,
                );
            }
            if !(top2_only && self.can_dsp_lm_top2()) && cfg.final_logit_softcapping > 0.0 {
                let cap = cfg.final_logit_softcapping;
                let inv_cap = 1.0 / cap;
                for v in &mut self.logits {
                    let x = *v * inv_cap;
                    let t = if x >= 4.97 {
                        1.0
                    } else if x <= -4.97 {
                        -1.0
                    } else {
                        let x2 = x * x;
                        x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
                            / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
                    };
                    *v = cap * t;
                }
            }
        }
        let lm_ms = crate::elapsed_ms(t_lm0);
        if prof {
            if top2_only && self.can_dsp_lm_top2() {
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
                "[prof B=1 pos={pos}] ple={ple_ms:.1}(dsp={:.1} flt={dmin}/{dmaj}) dsp={dsp_kern_ms:.1}({dsp_mhz:.0}MHz) [qkv={:.1} attn={:.1} o={:.1} gu={:.1} geglu={:.1} dn={:.1} ple_d={:.1}] rpc={:.1} lm={lm_ms:.1}(dsp={:.1}) argmax={argmax_ms:.2}",
                crate::ticks_to_ms(ple_dsp_ticks),
                crate::ticks_to_ms(sub_ticks[0]), crate::ticks_to_ms(sub_ticks[1]), crate::ticks_to_ms(sub_ticks[2]),
                crate::ticks_to_ms(sub_ticks[3]), crate::ticks_to_ms(sub_ticks[4]), crate::ticks_to_ms(sub_ticks[5]), crate::ticks_to_ms(sub_ticks[6]),
                dsp_wall_ms - dsp_kern_ms,
                crate::ticks_to_ms(lm_dsp_ticks),
            );
        }

        self.pos += 1;
        self.logits_valid = compute_logits && !(top2_only && self.can_dsp_lm_top2());
        Ok(argmax_id)
    }
}

impl KvStateHandoff for Gemma4HexagonSession {
    fn handoff_arch(&self) -> &'static str {
        "gemma4"
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let mut phases = HandoffPhaseTimings::default();
        if self.pos > 0 {
            let t_sync = std::time::Instant::now();
            // Flush DSP L2 writes to DDR and invalidate ARM CPU cache (outbuf on method 6 no-op).
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
            phases.sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
        }
        let t_cp = std::time::Instant::now();
        let kv_slice = unsafe { std::slice::from_raw_parts(self.kv_ptr, self.kv_size) };
        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        let res = export_gemma4_kv_from_hexagon_buf(
            kv_slice,
            &self.model.kv_layout,
            self.pos,
            logits,
            out,
        );
        phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;
        self.last_handoff_phases = phases;
        res
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let mut phases = HandoffPhaseTimings::default();
        if self.pos > 0 {
            let t_drain = std::time::Instant::now();
            let mut drain_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut drain_args);
            phases.sync_ms += t_drain.elapsed().as_secs_f64() * 1e3;
        }
        let t_cp = std::time::Instant::now();
        let kv_slice = unsafe { std::slice::from_raw_parts_mut(self.kv_ptr, self.kv_size) };
        import_gemma4_kv_to_hexagon_buf(
            st,
            &self.model.kv_layout,
            self.max_ctx,
            self.model.cfg.sliding_window,
            self.model.cfg.vocab_size,
            kv_slice,
        )?;
        phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;
        if st.pos > 0 {
            let t_sync = std::time::Instant::now();
            // Flush ARM CPU writes to DDR and invalidate DSP L2 cache (inbuf on method 6 no-op).
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            if let Err(e) = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args) {
                self.reset();
                return Err(format!("gemma4 hexagon cache sync failed during import_state: {e}"));
            }
            phases.sync_ms += t_sync.elapsed().as_secs_f64() * 1e3;
        }
        self.pos = st.pos;
        if !st.logits.is_empty() {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        } else {
            self.logits.fill(0.0);
            self.logits_valid = false;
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
        if self.pos > 0 {
            let t_sync = std::time::Instant::now();
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
            phases.sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
        }
        let t_cp = std::time::Instant::now();
        let kv_slice = unsafe { std::slice::from_raw_parts(self.kv_ptr, self.kv_size) };
        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        export_gemma4_kv_q8_from_hexagon_buf(
            kv_slice,
            &self.model.kv_layout,
            self.pos,
            logits,
            out,
        )?;
        phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;
        self.last_handoff_phases = phases;
        Ok(true)
    }

    fn supports_vhf_handoff(&self) -> bool {
        true
    }

    fn vhf_layer_specs(&self) -> Option<Vec<Option<VhfLayerSpec>>> {
        Some(
            self.model
                .kv_layout
                .iter()
                .map(|d| {
                    Some(VhfLayerSpec {
                        n_kv: d.n_kv,
                        head_dim: d.head_dim,
                        cap: d.cap,
                        sliding: d.sliding,
                        format: d.format,
                    })
                })
                .collect(),
        )
    }

    fn export_vhf_with(
        &mut self,
        _dst_specs: Option<&[Option<VhfLayerSpec>]>,
        consumer: &mut dyn FnMut(&VhfTransferView<'_>) -> Result<Option<HandoffPhaseTimings>, String>,
    ) -> Result<Option<(HandoffPhaseTimings, u64)>, String> {
        let mut sync_ms = 0.0;
        if self.pos > 0 {
            let t_sync = std::time::Instant::now();
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
            sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
        }
        let kv_slice = unsafe { std::slice::from_raw_parts(self.kv_ptr, self.kv_size) };
        let layers = build_gemma4_hexagon_vhf_layers(kv_slice, &self.model.kv_layout, self.pos)?;
        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        let view = VhfTransferView {
            arch: "gemma4",
            pos: self.pos,
            rope_delta: 0,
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
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut drain_args);
            phases.sync_ms += t_drain.elapsed().as_secs_f64() * 1e3;
        }
        let t_cp = std::time::Instant::now();
        let kv_slice = unsafe { std::slice::from_raw_parts_mut(self.kv_ptr, self.kv_size) };
        import_gemma4_vhf_to_hexagon_buf(
            view,
            &self.model.kv_layout,
            self.max_ctx,
            self.model.cfg.sliding_window,
            self.model.cfg.vocab_size,
            kv_slice,
        )?;
        phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;
        if view.pos > 0 {
            let t_sync = std::time::Instant::now();
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            if let Err(e) = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args) {
                self.reset();
                return Err(format!("gemma4 hexagon cache sync failed during import_vhf: {e}"));
            }
            phases.sync_ms += t_sync.elapsed().as_secs_f64() * 1e3;
        }
        self.pos = view.pos;
        if !view.logits.is_empty() {
            self.logits.copy_from_slice(view.logits);
            self.logits_valid = true;
        } else {
            self.logits.fill(0.0);
            self.logits_valid = false;
        }
        self.last_handoff_phases = phases;
        Ok(Some(phases))
    }

    fn last_handoff_phases(&self) -> HandoffPhaseTimings {
        self.last_handoff_phases
    }
}

impl Drop for Gemma4HexagonSession {
    fn drop(&mut self) {
        if self.profile && self.prof_steps > 0 {
            eprintln!("[dense-prof] logits hash {:016x}", self.logits_hash);
            eprintln!("[dense-prof] faults min={} maj={}", self.prof_minflt, self.prof_majflt);
        }
        if self.kv_dsp_va != 0 {
            self.model.rpc.unmap_static(self.kv_dsp_va, self.kv_size);
        }
        self.model.rpc.free_rpcmem(self.kv_ptr);
    }
}

/// Exact Padé [7/6] logit softcapping used by Gemma 4 decode and verify paths.
#[inline]
pub(crate) fn softcap_logit(v: f32, cap: f32, inv_cap: f32) -> f32 {
    let x = v * inv_cap;
    let th = if x >= 4.97 {
        1.0
    } else if x <= -4.97 {
        -1.0
    } else {
        let x2 = x * x;
        x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
            / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
    };
    cap * th
}

/// First-wins raw argmax (`v > best_val`, matching standard greedy decoding).
#[inline]
pub(crate) fn argmax_raw(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Provably exact greedy argmax under `softcap_logit(v, cap, 1/cap)` in O(1) softcap calls
/// on the fast path, with an exact zero-copy fallback whenever saturation ties, near-ties
/// within the IEEE-754 Padé [7/6] rounding non-monotonicity envelope, or non-finite values occur.
///
/// Proof of exactness:
/// Exhaustive sweep over all IEEE-754 `f32` values in `[-5.0, 5.0]` shows the Padé [7/6]
/// rational approximation `th(x)` has:
/// - `th(x) == -1.0` for `x <= -4.97`, `th(x) == 1.0` for `x >= 4.97`, `th(x) <= 1.0` everywhere;
/// - maximum downward rounding drop `max_{x1 < x2} (th(x1) - th(x2)) = 5.36441803e-7 < 1e-6`.
/// Including final `cap * th` rounding (`<= 2 * f32::EPSILON * cap`), for any finite `v1 <= v2`:
///   `softcap(v1) <= softcap(v2) + 2e-6 * cap`.
/// Let `best_i` be the first index achieving `best_raw = max(logits)`, and `second_strict` be
/// `max { v in logits : v < best_raw }`. If all values are finite and either `second_strict == -inf`
/// (all entries equal) or `softcap(second_strict) + 1e-5 * cap < softcap(best_raw)`, then every
/// index with `v < best_raw` has `softcap(v) < softcap(best_raw)` strictly, and every index with
/// `v == best_raw` occurs at `k >= best_i` with `softcap(v) == softcap(best_raw)` so first-wins
/// preserves `best_i`. Otherwise we run the exact zero-copy softcap scan.
pub(crate) fn argmax_softcap_exact(logits: &[f32], cap: f32) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if cap <= 0.0 {
        return argmax_raw(logits);
    }
    let inv_cap = 1.0 / cap;
    let mut best_i = 0usize;
    let mut best_raw = f32::NEG_INFINITY;
    let mut second_strict = f32::NEG_INFINITY;
    let mut has_non_finite = false;

    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            has_non_finite = true;
            continue;
        }
        if v > best_raw {
            second_strict = best_raw;
            best_raw = v;
            best_i = i;
        } else if v < best_raw && v > second_strict {
            second_strict = v;
        }
    }

    if !has_non_finite && best_raw > f32::NEG_INFINITY {
        if second_strict == f32::NEG_INFINITY {
            return best_i as u32;
        }
        let sc_best = softcap_logit(best_raw, cap, inv_cap);
        let sc_second = softcap_logit(second_strict, cap, inv_cap);
        if sc_second + 1e-5 * cap < sc_best {
            return best_i as u32;
        }
    }

    // Exact zero-copy fallback (saturation tie, near-tie near Padé rounding drop, or NaN/Inf).
    let mut exact_i = 0usize;
    let mut exact_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        let sv = softcap_logit(v, cap, inv_cap);
        if sv > exact_v {
            exact_v = sv;
            exact_i = i;
        }
    }
    exact_i as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_argmax_softcap(logits: &[f32], cap: f32) -> u32 {
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            let sv = if cap > 0.0 {
                softcap_logit(v, cap, inv_cap)
            } else {
                v
            };
            if sv > best_v {
                best_v = sv;
                best_i = i;
            }
        }
        best_i as u32
    }

    #[test]
    fn argmax_softcap_exact_matches_naive_on_all_edge_cases() {
        let cap = 30.0f32;
        let inv_cap = 1.0 / cap;

        // 1. Normal separated logits (fast path: 2 softcap evals)
        let normal = vec![-10.0, 2.5, 14.2, 14.1, -0.5, 8.0];
        assert_eq!(argmax_softcap_exact(&normal, cap), naive_argmax_softcap(&normal, cap));
        assert_eq!(argmax_softcap_exact(&normal, 0.0), naive_argmax_softcap(&normal, 0.0));

        // 2. Positive saturation tie: earlier smaller raw value (>= 4.97 * cap) MUST win!
        let sat_tie = vec![10.0, 150.0, 200.0, 500.0];
        assert_eq!(argmax_softcap_exact(&sat_tie, cap), 1);
        assert_eq!(argmax_softcap_exact(&sat_tie, cap), naive_argmax_softcap(&sat_tie, cap));

        // 3. Negative saturation: all elements <= -4.97 * cap (index 0 must win)
        let neg_sat = vec![-200.0, -160.0, -150.0];
        assert_eq!(argmax_softcap_exact(&neg_sat, cap), 0);
        assert_eq!(argmax_softcap_exact(&neg_sat, cap), naive_argmax_softcap(&neg_sat, cap));

        // 4. Exact raw tie below saturation: first-wins
        let raw_tie = vec![-1.0, 12.0, 5.0, 12.0];
        assert_eq!(argmax_softcap_exact(&raw_tie, cap), 1);
        assert_eq!(argmax_softcap_exact(&raw_tie, cap), naive_argmax_softcap(&raw_tie, cap));

        // 5. All equal finite values
        let all_eq = vec![3.25; 16];
        assert_eq!(argmax_softcap_exact(&all_eq, cap), 0);
        assert_eq!(argmax_softcap_exact(&all_eq, cap), naive_argmax_softcap(&all_eq, cap));

        // 6. IEEE-754 Padé [7/6] non-monotonicity inversion point:
        //    x1 = -4.48534966 < x2 = -4.48533583, yet softcap(v1) > softcap(v2)!
        let v1 = -4.48534966f32 * cap;
        let v2 = -4.48533583f32 * cap;
        assert!(v1 < v2);
        assert!(softcap_logit(v1, cap, inv_cap) > softcap_logit(v2, cap, inv_cap));
        let pade_inv = vec![-200.0, v2, v1];
        assert_eq!(
            argmax_softcap_exact(&pade_inv, cap),
            naive_argmax_softcap(&pade_inv, cap),
            "must trigger exact fallback on Padé f32 rounding inversion"
        );
        assert_eq!(argmax_softcap_exact(&pade_inv, cap), 2);

        // 7. NaN and +/-Infinity handling
        let with_nan = vec![f32::NAN, -5.0, 3.0, f32::NAN];
        assert_eq!(argmax_softcap_exact(&with_nan, cap), naive_argmax_softcap(&with_nan, cap));
        let with_inf = vec![150.0, f32::INFINITY, 300.0];
        assert_eq!(argmax_softcap_exact(&with_inf, cap), naive_argmax_softcap(&with_inf, cap));
        let all_nan = vec![f32::NAN, f32::NAN];
        assert_eq!(argmax_softcap_exact(&all_nan, cap), naive_argmax_softcap(&all_nan, cap));

        // 8. Empty slice
        assert_eq!(argmax_softcap_exact(&[], cap), 0);
    }

    #[test]
    fn gemma4_session_exports_empty_logits_unless_logits_valid() {
        use crate::fastrpc::test_va_rpc::TestVaGuard;
        use aegon_core::config::LayerType;
        use aegon_core::format::{AegonWriter, ArchId};

        let va = TestVaGuard::new(64 * 1024 * 1024);
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_gemma4_logits_valid_{}.aegon",
            std::process::id()
        ));
        let cfg = Gemma4Config {
            vocab_size: 32,
            hidden_size: 256,
            intermediate_size: 512,
            use_double_wide_mlp: false,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            global_head_dim: 64,
            sliding_window: 16,
            num_kv_shared_layers: 0,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 0,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 1.0,
            tie_word_embeddings: true,
            bos_token_id: 2,
            eos_token_ids: vec![1],
            layer_types: vec![LayerType::Sliding, LayerType::Full],
        };
        {
            let wr = AegonWriter::create(&tmp_path, ArchId::Gemma4Text, b"{}", b"").unwrap();
            wr.finish().unwrap();
        }
        let weights = WeightSource::open(&tmp_path).unwrap();
        let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
        let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
        let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();
        let (kv_layout, kv_total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, 32);
        let model = Arc::new(Gemma4HexagonModel {
            weights,
            cfg: cfg.clone(),
            tokenizer,
            rpc: Arc::clone(&va.rpc),
            dsp_handle: 1,
            vtcm_bytes: 0,
            dsp_threads: 4,
            power_vote_mask: 0,
            hmx_on: false,
            dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, true),
            slabs: Vec::new(),
            lm_head_ptr: std::ptr::null_mut(),
            lm_head_size: 0,
            lm_head_dsp_va: 0,
            lm_head_sc_off: 0,
            lm_head_hi_off: 0,
            lm_head_is_q3: false,
            lm_head_striped: false,
            ple_mp_ptr: std::ptr::null_mut(),
            ple_mp_size: 0,
            ple_mp_dsp_va: 0,
            ple_mp_sc_off: 0,
            ple_mp_hi_off: 0,
            ple_mp_is_q3: false,
            ple_mp_striped: false,
            meta_ptr: std::ptr::null_mut(),
            meta_size: 0,
            meta_dsp_va: 0,
            meta_final_norm_off: 0,
            meta_ple_norm_off: 0,
            kv_layout,
            kv_total_bytes,
            kv_format: KvFormat::F16,
            max_ctx: 32,
            final_norm: vec![1.0; cfg.hidden_size],
            ple_proj_norm: Vec::new(),
            inv_freq_sliding: vec![1.0; cfg.head_dim / 2],
            inv_freq_full: vec![1.0; cfg.global_head_dim / 2],
            ple_random: false,
        });

        let mut sess = Gemma4HexagonSession::new(model, 32, 1).unwrap();
        // 1. Fresh session has logits_valid == false even if self.logits has non-zero data.
        sess.logits.fill(7.5);
        let mut exported = HandoffState::default();
        sess.export_state(&mut exported).unwrap();
        assert!(exported.logits.is_empty(), "fresh session must export empty logits");
        let mut vhf_len = usize::MAX;
        sess.export_vhf_with(None, &mut |view| {
            vhf_len = view.logits.len();
            Ok(Some(HandoffPhaseTimings::default()))
        })
        .unwrap();
        assert_eq!(vhf_len, 0, "fresh session VHF export must have empty logits");

        // 2. Importing a state with logits marks logits_valid == true; export returns them.
        let mut st_with_logits = HandoffState::default();
        sess.export_state(&mut st_with_logits).unwrap();
        st_with_logits.logits = (0..cfg.vocab_size).map(|i| i as f32 * 0.25).collect();
        sess.import_state(&st_with_logits).unwrap();
        let mut exported2 = HandoffState::default();
        sess.export_state(&mut exported2).unwrap();
        assert_eq!(exported2.logits, st_with_logits.logits);
        sess.export_vhf_with(None, &mut |view| {
            assert_eq!(view.logits, st_with_logits.logits.as_slice());
            Ok(Some(HandoffPhaseTimings::default()))
        })
        .unwrap();

        // 3. reset() invalidates logits even though self.logits still holds old values.
        sess.reset();
        let mut exported3 = HandoffState::default();
        sess.export_state(&mut exported3).unwrap();
        assert!(exported3.logits.is_empty(), "reset() must clear logits_valid");

        // 4. Re-import valid logits, then commit_verify() must invalidate them.
        sess.import_state(&st_with_logits).unwrap();
        sess.pos = 4;
        sess.commit_verify(2, 1).unwrap();
        let mut exported4 = HandoffState::default();
        sess.export_state(&mut exported4).unwrap();
        assert!(exported4.logits.is_empty(), "commit_verify() must clear logits_valid");

        // 5. Importing a state with empty logits keeps logits_valid == false.
        sess.import_state(&st_with_logits).unwrap();
        let mut st_no_logits = st_with_logits.clone();
        st_no_logits.logits.clear();
        sess.import_state(&st_no_logits).unwrap();
        let mut exported5 = HandoffState::default();
        sess.export_state(&mut exported5).unwrap();
        assert!(exported5.logits.is_empty(), "empty-logit import must clear logits_valid");

        drop(sess);
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn gemma4_session_q8_handoff_trait_methods() {
        use crate::fastrpc::test_va_rpc::TestVaGuard;
        use aegon_core::format::{AegonWriter, ArchId};
        use aegon_core::handoff::{LayerState, VhfLayerRef, f32_to_f16_fast};

        let va = TestVaGuard::new(64 * 1024 * 1024);
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_gemma4_q8_session_{}.aegon",
            std::process::id()
        ));
        let cfg = Gemma4Config {
            vocab_size: 32,
            hidden_size: 256,
            intermediate_size: 512,
            use_double_wide_mlp: false,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            global_head_dim: 64,
            sliding_window: 16,
            num_kv_shared_layers: 0,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 0,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 1.0,
            tie_word_embeddings: true,
            bos_token_id: 2,
            eos_token_ids: vec![1],
            layer_types: vec![LayerType::Sliding, LayerType::Full],
        };
        {
            let wr = AegonWriter::create(&tmp_path, ArchId::Gemma4Text, b"{}", b"").unwrap();
            wr.finish().unwrap();
        }
        let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
        let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
        let make_model = |fmt: KvFormat| {
            let weights = WeightSource::open(&tmp_path).unwrap();
            let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();
            let (kv_layout, kv_total_bytes) =
                compute_gemma4_hexagon_kv_layout_with_format(&cfg, 32, fmt);
            Arc::new(Gemma4HexagonModel {
                weights,
                cfg: cfg.clone(),
                tokenizer,
                rpc: Arc::clone(&va.rpc),
                dsp_handle: 1,
                vtcm_bytes: 0,
                dsp_threads: 4,
                power_vote_mask: 0,
                hmx_on: false,
                dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, true),
                slabs: Vec::new(),
                lm_head_ptr: std::ptr::null_mut(),
                lm_head_size: 0,
                lm_head_dsp_va: 0,
                lm_head_sc_off: 0,
                lm_head_hi_off: 0,
                lm_head_is_q3: false,
                lm_head_striped: false,
                ple_mp_ptr: std::ptr::null_mut(),
                ple_mp_size: 0,
                ple_mp_dsp_va: 0,
                ple_mp_sc_off: 0,
                ple_mp_hi_off: 0,
                ple_mp_is_q3: false,
                ple_mp_striped: false,
                meta_ptr: std::ptr::null_mut(),
                meta_size: 0,
                meta_dsp_va: 0,
                meta_final_norm_off: 0,
                meta_ple_norm_off: 0,
                kv_layout,
                kv_total_bytes,
                kv_format: fmt,
                max_ctx: 32,
                final_norm: vec![1.0; cfg.hidden_size],
                ple_proj_norm: Vec::new(),
                inv_freq_sliding: vec![1.0; cfg.head_dim / 2],
                inv_freq_full: vec![1.0; cfg.global_head_dim / 2],
                ple_random: false,
            })
        };

        let mut fp_sess = Gemma4HexagonSession::new(make_model(KvFormat::F16), 32, 1).unwrap();
        assert!(!fp_sess.accepts_q8_state());
        assert!(
            fp_sess
                .vhf_layer_specs()
                .unwrap()
                .iter()
                .all(|s| s.as_ref().unwrap().format == KvFormat::F16)
        );

        let mut q8_sess = Gemma4HexagonSession::new(make_model(KvFormat::Q8G32), 32, 1).unwrap();
        assert!(q8_sess.accepts_q8_state());
        assert!(
            q8_sess
                .vhf_layer_specs()
                .unwrap()
                .iter()
                .all(|s| s.as_ref().unwrap().format == KvFormat::Q8G32)
        );

        // Build an FP16 HandoffState with non-trivial data and import into the Q8 session.
        let mut st_fp = HandoffState::default();
        fp_sess.export_state(&mut st_fp).unwrap();
        st_fp.pos = 5;
        st_fp.logits = (0..cfg.vocab_size).map(|i| i as f32 * 0.5).collect();
        for layer in &mut st_fp.layers {
            if let LayerState::Kv(kv) = layer {
                for (i, w) in kv.k.iter_mut().enumerate() {
                    *w = f32_to_f16_fast(((i % 37) as f32 - 18.0) * 0.125);
                }
                for (i, w) in kv.v.iter_mut().enumerate() {
                    *w = f32_to_f16_fast(((i % 29) as f32 - 14.0) * 0.125);
                }
            }
        }
        q8_sess.import_state(&st_fp).unwrap();
        assert_eq!(q8_sess.pos, 5);

        let mut st_q8 = HandoffState::default();
        q8_sess.export_state_q8(&mut st_q8).unwrap();
        assert_eq!(st_q8.pos, 5);
        assert_eq!(st_q8.logits, st_fp.logits);
        assert!(st_q8.layers.iter().all(|l| matches!(l, LayerState::KvQ8 { .. })));

        // Re-import Q8 state into Q8 session and verify VHF export exposes KvQ8 refs.
        q8_sess.reset();
        q8_sess.import_state(&st_q8).unwrap();
        q8_sess
            .export_vhf_with(None, &mut |view| {
                assert_eq!(view.pos, 5);
                assert_eq!(view.layers.len(), 2);
                for l in view.layers {
                    assert!(matches!(l, VhfLayerRef::KvQ8 { .. }));
                }
                Ok(Some(HandoffPhaseTimings::default()))
            })
            .unwrap();

        drop(q8_sess);
        drop(fp_sess);
        let _ = std::fs::remove_file(&tmp_path);
    }
}
