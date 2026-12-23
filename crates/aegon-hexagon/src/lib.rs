//! Zero-SDK Qualcomm Hexagon v75 CDSP backend (`dlopen("libcdsprpc.so")`).
//! Full persistent 4-HVX + 8 MB VTCM Gemma 4, Qwen3.5, and Qwen4 MoE DSP kernels.

pub mod dspark_dsp;
pub mod fastrpc;
pub mod gemma4_dsp;
pub mod mtp_gemma4_dsp;
pub mod mtp_qwen35_dsp;
pub mod qwen35_dsp;
pub mod qwen35_moe_aegon;
pub mod qwen4_moe_dsp;
pub mod step_link;

#[cfg(test)]
mod qwen35_moe_det_tests;

pub use dspark_dsp::{DSparkHexagonConfig, DSparkHexagonDrafter};
pub use fastrpc::rpcmem_alloc_count;
pub use gemma4_dsp::MtpKvSlots;

pub use gemma4_dsp::{Gemma4HexagonModel, Gemma4HexagonSession, planned_gemma4_hexagon_bytes};
pub use mtp_gemma4_dsp::Gemma4MtpDspDrafter;
pub use mtp_qwen35_dsp::{Qwen35MtpDspConfig, Qwen35MtpDspDrafter};
pub use qwen35_dsp::{HEXAGON_DENSE_MAPPED_RPCMEM_BYTES, HEXAGON_MAX_MAPPED_RPCMEM_BYTES, planned_qwen35_hexagon_bytes};
pub use qwen4_moe_dsp::planned_qwen4_moe_hexagon_bytes;

use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::handoff::{
    KvFormat, f32_to_f16_fast, kv_q8_scale_offset, kv_q8_tensor_bytes,
};
use aegon_core::quant::{
    f16_to_f32, q2_g32_scales_offset, q2_g64_scales_offset, q3_g32_hi1_offset,
    q3_g32_scales_offset, q4_g32_scales_offset,
};
use aegon_core::weights::WeightSource;

/// DSP KV format discriminants shared with `dsp/aegon_dsp/`.
pub const KV_FMT_F32: u32 = 0;
pub const KV_FMT_F16: u32 = 1;
pub const KV_FMT_Q8: u32 = 2;

/// Hard maximum context length in legacy `fp` (`F16` / `F32`) mode: per-thread DSP score scratch
/// holds 16,384 floats.
pub const HEXAGON_MAX_CTX_FP: usize = 16_384;
/// Hard maximum context length in `q8` (`Q8_G32`) mode.
pub const HEXAGON_MAX_CTX_Q8: usize = 65_536;
/// Context sizing granularity returned by `max_hexagon_ctx`.
pub const HEXAGON_CTX_GRANULARITY: usize = 256;

/// Minimum MoE expert cache VA reservation (256 MiB = one `EXPERT_CACHE_SLAB_BYTES` slab, floored
/// at per-model `floor_slots * slot_stride` and capped at total model experts) so long contexts
/// cannot starve the routed-expert cache into per-token flash thrashing.
pub const MOE_MIN_EXPERT_CACHE_BYTES: u64 = 256 * 1024 * 1024;

/// Parse `AEGON_HEX_KV`: `"q8"` (default when unset/empty) or `"fp"` (legacy F16 / Qwen4 F32).
/// Any other value is an error.
pub fn parse_hex_kv_format_str(val: Option<&str>) -> Result<KvFormat, String> {
    match val.map(str::trim) {
        None | Some("") => Ok(KvFormat::Q8G32),
        Some(s) if s.eq_ignore_ascii_case("q8") => Ok(KvFormat::Q8G32),
        Some(s) if s.eq_ignore_ascii_case("fp") => Ok(KvFormat::F16),
        Some(other) => Err(format!(
            "invalid AEGON_HEX_KV={other:?} (expected \"q8\" or \"fp\")"
        )),
    }
}

/// Read `AEGON_HEX_KV` once per model load.
pub fn hex_kv_format_from_env() -> Result<KvFormat, String> {
    match std::env::var("AEGON_HEX_KV") {
        Ok(v) => parse_hex_kv_format_str(Some(&v)),
        Err(std::env::VarError::NotPresent) => Ok(KvFormat::Q8G32),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err("invalid AEGON_HEX_KV: non-UTF-8 value (expected \"q8\" or \"fp\")".into())
        }
    }
}

/// Map [`KvFormat`] to the DSP descriptor integer (`KV_FMT_F32` / `KV_FMT_F16` / `KV_FMT_Q8`).
#[inline]
pub const fn hex_kv_format_to_dsp_u32(fmt: KvFormat, legacy_f32: bool) -> u32 {
    match fmt {
        KvFormat::Q8G32 => KV_FMT_Q8,
        KvFormat::F16 if legacy_f32 => KV_FMT_F32,
        KvFormat::F16 => KV_FMT_F16,
    }
}

/// Hard maximum context allowed by DSP kernels for `fmt`.
#[inline]
pub const fn hex_kv_max_ctx_cap(fmt: KvFormat) -> usize {
    match fmt {
        KvFormat::Q8G32 => HEXAGON_MAX_CTX_Q8,
        KvFormat::F16 => HEXAGON_MAX_CTX_FP,
    }
}

/// Byte size of one K or V tensor in Hexagon `rpcmem` for `(fmt, legacy_f32, n_kv, cap, head_dim)`.
///
/// Single source of truth for state layouts, `planned_*_hexagon_bytes`, snapshot sizes, and
/// import/export buffer bounds.
#[inline]
pub fn hex_kv_tensor_bytes(
    fmt: KvFormat,
    legacy_f32: bool,
    n_kv: usize,
    cap: usize,
    head_dim: usize,
) -> usize {
    match fmt {
        KvFormat::Q8G32 => kv_q8_tensor_bytes(n_kv, cap, head_dim),
        KvFormat::F16 if legacy_f32 => n_kv * cap * head_dim * 4,
        KvFormat::F16 => n_kv * cap * head_dim * 2,
    }
}

/// Byte size of one K or V sliding-window verify snapshot entry (single token across `n_kv` heads).
///
/// For `Q8G32`: `i8 [n_kv][head_dim]` at offset 0, followed at `align128(n_kv * head_dim)` by
/// `u16 [n_kv][head_dim / 32]`. For `F16`: `n_kv * head_dim * 2` bytes (`Vhf`).
#[inline]
pub fn hex_kv_snapshot_slot_bytes(fmt: KvFormat, n_kv: usize, head_dim: usize) -> usize {
    match fmt {
        KvFormat::Q8G32 => kv_q8_tensor_bytes(n_kv, 1, head_dim),
        KvFormat::F16 => n_kv * head_dim * 2,
    }
}

/// Quantize one linear FP16 row (`src.len() == head_dim`, multiple of 32) into `Q8_G32`
/// (`dst_q`: `head_dim` `i8` bytes, `dst_sc_le`: `(head_dim / 32) * 2` little-endian FP16 `amax`).
#[inline]
pub fn quantize_f16_row_to_q8g32(src: &[u16], dst_q: &mut [u8], dst_sc_le: &mut [u8]) {
    let hd = src.len();
    debug_assert_eq!(hd % 32, 0);
    debug_assert_eq!(dst_q.len(), hd);
    debug_assert_eq!(dst_sc_le.len(), (hd / 32) * 2);
    let mut tmp = [0.0f32; 32];
    for g in 0..hd / 32 {
        let mut amax = 0.0f32;
        for i in 0..32 {
            let v = f16_to_f32(src[g * 32 + i]);
            tmp[i] = v;
            amax = amax.max(v.abs());
        }
        let sc = if amax > 0.0 { f32_to_f16_fast(amax) } else { 0u16 };
        dst_sc_le[g * 2..g * 2 + 2].copy_from_slice(&sc.to_le_bytes());
        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        let q_out = &mut dst_q[g * 32..(g + 1) * 32];
        for i in 0..32 {
            let q = ((tmp[i] * inv).clamp(-1.0, 1.0) * 127.0).round() as i8;
            q_out[i] = q as u8;
        }
    }
}

/// Dequantize one `Q8_G32` row (`src_q`: `head_dim` bytes, `src_sc_le`: `(head_dim / 32) * 2`
/// LE FP16 bytes) into linear `f32` (`dst.len() == head_dim`).
#[inline]
pub fn dequantize_q8g32_row_to_f32(src_q: &[u8], src_sc_le: &[u8], dst: &mut [f32]) {
    let hd = dst.len();
    debug_assert_eq!(hd % 32, 0);
    debug_assert_eq!(src_q.len(), hd);
    debug_assert_eq!(src_sc_le.len(), (hd / 32) * 2);
    for g in 0..hd / 32 {
        let sc_bits = u16::from_le_bytes([src_sc_le[g * 2], src_sc_le[g * 2 + 1]]);
        let amax = f16_to_f32(sc_bits);
        let s = amax * (1.0 / 127.0);
        let q_in = &src_q[g * 32..(g + 1) * 32];
        let out = &mut dst[g * 32..(g + 1) * 32];
        for i in 0..32 {
            let q = (q_in[i] as i8).max(-127) as f32;
            out[i] = q * s;
        }
    }
}

/// Dequantize one `Q8_G32` row into linear FP16 `u16` (`dst.len() == head_dim`).
#[inline]
pub fn dequantize_q8g32_row_to_f16(src_q: &[u8], src_sc_le: &[u8], dst: &mut [u16]) {
    let hd = dst.len();
    debug_assert_eq!(hd % 32, 0);
    debug_assert_eq!(src_q.len(), hd);
    debug_assert_eq!(src_sc_le.len(), (hd / 32) * 2);
    for g in 0..hd / 32 {
        let sc_bits = u16::from_le_bytes([src_sc_le[g * 2], src_sc_le[g * 2 + 1]]);
        let amax = f16_to_f32(sc_bits);
        let s = amax * (1.0 / 127.0);
        let q_in = &src_q[g * 32..(g + 1) * 32];
        let out = &mut dst[g * 32..(g + 1) * 32];
        for i in 0..32 {
            let q = (q_in[i] as i8).max(-127) as f32;
            out[i] = f32_to_f16_fast(q * s);
        }
    }
}

/// Copy `u16` scale slice into little-endian bytes (`dst.len() == src.len() * 2`).
#[cfg(not(target_endian = "little"))]
#[inline]
pub(crate) fn copy_u16_to_le_bytes(src: &[u16], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), src.len() * 2);
    for (x, d2) in src.iter().zip(dst.chunks_exact_mut(2)) {
        d2.copy_from_slice(&x.to_le_bytes());
    }
}

/// Copy little-endian bytes into `u16` scale slice (`src.len() == dst.len() * 2`).
#[inline]
pub(crate) fn copy_le_bytes_to_u16(src: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len() * 2);
    #[cfg(target_endian = "little")]
    {
        let dst_bytes =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, src.len()) };
        dst_bytes.copy_from_slice(src);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (s2, x) in src.chunks_exact(2).zip(dst.iter_mut()) {
            *x = u16::from_le_bytes([s2[0], s2[1]]);
        }
    }
}

/// Copy one head-major `Q8_G32` K or V tensor (both `q` and little-endian `sc` planes) into a
/// contiguous Hexagon `rpcmem` tensor region (`q` at offset 0, `sc` at [`kv_q8_scale_offset`]).
///
/// Uses one `copy_from_slice` per head per contiguous slot run (or one per tensor when contiguous),
/// remapping ring/capacity differences cleanly without any dequant/re-quant conversion.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_q8g32_planes_to_hex_buf(
    src_q: &[u8],
    src_sc_le: &[u8],
    n_kv: usize,
    hd: usize,
    src_cap: usize,
    src_stride: usize,
    src_sliding: bool,
    dst_cap: usize,
    dst_sliding: bool,
    pos: usize,
    dst_tensor: &mut [u8],
) {
    if pos == 0 {
        return;
    }
    let sc_off = kv_q8_scale_offset(n_kv, dst_cap, hd);
    let sc_row_bytes = (hd / 32) * 2;
    let (dst_q, dst_sc) = dst_tensor.split_at_mut(sc_off);

    let same_slot_order =
        (src_cap == dst_cap && src_sliding == dst_sliding) || (!dst_sliding && !src_sliding);
    if same_slot_order {
        let live_slots = if dst_sliding { pos.min(dst_cap) } else { pos };
        if n_kv == 1 || (live_slots == dst_cap && src_stride == dst_cap) {
            let qb = n_kv * live_slots * hd;
            let sb = n_kv * live_slots * sc_row_bytes;
            dst_q[..qb].copy_from_slice(&src_q[..qb]);
            dst_sc[..sb].copy_from_slice(&src_sc_le[..sb]);
        } else {
            let qb = live_slots * hd;
            let sb = live_slots * sc_row_bytes;
            for h in 0..n_kv {
                let sq = h * src_stride * hd;
                let dq = h * dst_cap * hd;
                dst_q[dq..dq + qb].copy_from_slice(&src_q[sq..sq + qb]);
                let ss = h * src_stride * sc_row_bytes;
                let ds = h * dst_cap * sc_row_bytes;
                dst_sc[ds..ds + sb].copy_from_slice(&src_sc_le[ss..ss + sb]);
            }
        }
        return;
    }

    let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
    let start = if dst_sliding {
        src_start.max(pos.saturating_sub(dst_cap))
    } else {
        src_start
    };
    let mut p = start;
    while p < pos {
        let ss = if src_sliding { p % src_cap } else { p };
        let ds = if dst_sliding { p % dst_cap } else { p };
        let max_s = if src_sliding { src_cap - ss } else { pos - p };
        let max_d = if dst_sliding { dst_cap - ds } else { pos - p };
        let run = (pos - p).min(max_s).min(max_d);
        let qb = run * hd;
        let sb = run * sc_row_bytes;
        for h in 0..n_kv {
            let sq = (h * src_stride + ss) * hd;
            let dq = (h * dst_cap + ds) * hd;
            dst_q[dq..dq + qb].copy_from_slice(&src_q[sq..sq + qb]);
            let s_sc = (h * src_stride + ss) * sc_row_bytes;
            let d_sc = (h * dst_cap + ds) * sc_row_bytes;
            dst_sc[d_sc..d_sc + sb].copy_from_slice(&src_sc_le[s_sc..s_sc + sb]);
        }
        p += run;
    }
}

/// Same as [`copy_q8g32_planes_to_hex_buf`] when `src_sc` is a `&[u16]` slice (e.g. `KvLayerQ8`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_q8g32_u16sc_to_hex_buf(
    src_q: &[u8],
    src_sc: &[u16],
    n_kv: usize,
    hd: usize,
    src_cap: usize,
    src_sliding: bool,
    dst_cap: usize,
    dst_sliding: bool,
    pos: usize,
    dst_tensor: &mut [u8],
) {
    if pos == 0 {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        let sc_le = unsafe {
            std::slice::from_raw_parts(src_sc.as_ptr() as *const u8, src_sc.len() * 2)
        };
        copy_q8g32_planes_to_hex_buf(
            src_q,
            sc_le,
            n_kv,
            hd,
            src_cap,
            src_cap,
            src_sliding,
            dst_cap,
            dst_sliding,
            pos,
            dst_tensor,
        );
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut sc_le = vec![0u8; src_sc.len() * 2];
        copy_u16_to_le_bytes(src_sc, &mut sc_le);
        copy_q8g32_planes_to_hex_buf(
            src_q,
            &sc_le,
            n_kv,
            hd,
            src_cap,
            src_cap,
            src_sliding,
            dst_cap,
            dst_sliding,
            pos,
            dst_tensor,
        );
    }
}

/// Quantize a canonical head-major FP16 K or V tensor into a Hexagon `Q8_G32` `rpcmem` tensor
/// region (`q` at offset 0, `sc` at [`kv_q8_scale_offset`]), remapping cap/ring when needed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_f16_to_hex_q8_buf(
    src_f16: &[u16],
    n_kv: usize,
    hd: usize,
    src_cap: usize,
    src_sliding: bool,
    dst_cap: usize,
    dst_sliding: bool,
    pos: usize,
    dst_tensor: &mut [u8],
) {
    if pos == 0 {
        return;
    }
    let sc_off = kv_q8_scale_offset(n_kv, dst_cap, hd);
    let sc_row_bytes = (hd / 32) * 2;
    let (dst_q, dst_sc) = dst_tensor.split_at_mut(sc_off);

    let same_slot_order =
        (src_cap == dst_cap && src_sliding == dst_sliding) || (!dst_sliding && !src_sliding);
    if same_slot_order {
        let live_slots = if dst_sliding { pos.min(dst_cap) } else { pos };
        for h in 0..n_kv {
            for s in 0..live_slots {
                let so = (h * src_cap + s) * hd;
                let dq = (h * dst_cap + s) * hd;
                let ds = (h * dst_cap + s) * sc_row_bytes;
                quantize_f16_row_to_q8g32(
                    &src_f16[so..so + hd],
                    &mut dst_q[dq..dq + hd],
                    &mut dst_sc[ds..ds + sc_row_bytes],
                );
            }
        }
        return;
    }

    let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
    let start = if dst_sliding {
        src_start.max(pos.saturating_sub(dst_cap))
    } else {
        src_start
    };
    for h in 0..n_kv {
        for p in start..pos {
            let ss = if src_sliding { p % src_cap } else { p };
            let ds_slot = if dst_sliding { p % dst_cap } else { p };
            let so = (h * src_cap + ss) * hd;
            let dq = (h * dst_cap + ds_slot) * hd;
            let ds = (h * dst_cap + ds_slot) * sc_row_bytes;
            quantize_f16_row_to_q8g32(
                &src_f16[so..so + hd],
                &mut dst_q[dq..dq + hd],
                &mut dst_sc[ds..ds + sc_row_bytes],
            );
        }
    }
}

/// Dequantize a Hexagon `Q8_G32` `rpcmem` tensor region into canonical head-major FP16 `dst_f16`
/// (same `cap` and `sliding` as the Hexagon tensor).
pub(crate) fn dequantize_hex_q8_buf_to_f16(
    src_tensor: &[u8],
    n_kv: usize,
    hd: usize,
    cap: usize,
    sliding: bool,
    pos: usize,
    dst_f16: &mut [u16],
) {
    let live_slots = if sliding { pos.min(cap) } else { pos };
    if live_slots == 0 {
        return;
    }
    let sc_off = kv_q8_scale_offset(n_kv, cap, hd);
    let sc_row_bytes = (hd / 32) * 2;
    let src_q = &src_tensor[..sc_off];
    let src_sc = &src_tensor[sc_off..];
    for h in 0..n_kv {
        for s in 0..live_slots {
            let qo = (h * cap + s) * hd;
            let so = (h * cap + s) * sc_row_bytes;
            dequantize_q8g32_row_to_f16(
                &src_q[qo..qo + hd],
                &src_sc[so..so + sc_row_bytes],
                &mut dst_f16[qo..qo + hd],
            );
        }
    }
}

/// Copy live slots from a Hexagon `Q8_G32` `rpcmem` tensor region into `dst_q` / `dst_sc`
/// (`KvLayerQ8` with matching `cap` and `sliding`).
pub(crate) fn export_hex_q8_buf_to_planes(
    src_tensor: &[u8],
    n_kv: usize,
    hd: usize,
    cap: usize,
    sliding: bool,
    pos: usize,
    dst_q: &mut [u8],
    dst_sc: &mut [u16],
) {
    let live_slots = if sliding { pos.min(cap) } else { pos };
    if live_slots == 0 {
        return;
    }
    let sc_off = kv_q8_scale_offset(n_kv, cap, hd);
    let sc_elems = hd / 32;
    let sc_row_bytes = sc_elems * 2;
    let src_q = &src_tensor[..sc_off];
    let src_sc = &src_tensor[sc_off..];
    if n_kv == 1 || live_slots == cap {
        let qb = n_kv * live_slots * hd;
        let se = n_kv * live_slots * sc_elems;
        dst_q[..qb].copy_from_slice(&src_q[..qb]);
        copy_le_bytes_to_u16(&src_sc[..se * 2], &mut dst_sc[..se]);
    } else {
        let qb = live_slots * hd;
        let se = live_slots * sc_elems;
        for h in 0..n_kv {
            let qo = h * cap * hd;
            dst_q[qo..qo + qb].copy_from_slice(&src_q[qo..qo + qb]);
            let so_e = h * cap * sc_elems;
            let so_b = h * cap * sc_row_bytes;
            copy_le_bytes_to_u16(&src_sc[so_b..so_b + se * 2], &mut dst_sc[so_e..so_e + se]);
        }
    }
}

/// Whether speculative decoding VA headroom should be reserved (`AEGON_SPECULATIVE != "0"`).
#[inline]
pub(crate) fn hex_speculative_enabled() -> bool {
    std::env::var("AEGON_SPECULATIVE")
        .ok()
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Dynamic 32-bit CDSP VA headroom (commit `737e722` formula) to keep free for FastRPC
/// `RemoteArg` mappings (single-token logits, batched prefill buffers, and speculative verify
/// logits/hidden buffers).
pub(crate) fn compute_dsp_dynamic_va_reserve_generic(
    vocab_size: usize,
    hidden_size: usize,
    hc_hidden_size: usize,
    max_verify_batch: usize,
    prefill_max_b: usize,
    speculative_enabled: bool,
    env_override_mb: Option<usize>,
) -> u64 {
    if let Some(mb) = env_override_mb {
        return align_up((mb as u64).saturating_mul(1024 * 1024), 4096);
    }
    let single_logits = align_up((vocab_size.saturating_mul(4)) as u64, 4096);
    let prefill_args = align_up(
        (prefill_max_b
            .saturating_mul(hc_hidden_size.saturating_add(hidden_size).saturating_add(128))
            .saturating_mul(4)) as u64,
        4096,
    );
    let non_spec = align_up(
        single_logits.max(prefill_args).saturating_mul(4),
        4 * 1024 * 1024,
    )
    .max(16 * 1024 * 1024);
    if !speculative_enabled {
        return non_spec;
    }
    let verify_logits = align_up(
        (max_verify_batch
            .saturating_mul(vocab_size)
            .saturating_mul(4)) as u64,
        4096,
    );
    let verify_args = align_up(
        (max_verify_batch
            .saturating_mul(hc_hidden_size.saturating_add(hidden_size).saturating_add(128))
            .saturating_mul(4)) as u64,
        4096,
    );
    let spec_extra = align_up(
        verify_logits.saturating_add(verify_args).saturating_mul(4),
        4 * 1024 * 1024,
    )
    .max(48 * 1024 * 1024);
    non_spec.saturating_add(spec_extra)
}

#[inline]
pub(crate) fn dsp_va_reserve_env_override_mb() -> Option<usize> {
    std::env::var("AEGON_DSP_VA_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
}

/// Best-effort metadata-only lookup of a model's declared maximum position / context length.
pub(crate) fn model_max_position(weights: &WeightSource) -> Option<usize> {
    match weights {
        WeightSource::Aegon(f) => {
            let root = aegon_core::json::parse_json(f.config_bytes()).ok()?;
            let tc = root.get("text_config").unwrap_or(&root);
            for k in ["max_position_embeddings", "max_seq_len", "context_length"] {
                if let Some(n) = tc.get(k).and_then(|v| v.as_usize()) {
                    if n > 0 {
                        return Some(n);
                    }
                }
            }
            None
        }
        WeightSource::Gguf(g) => {
            for (k, v) in &g.metadata {
                if k.ends_with(".context_length") {
                    if let Some(n) = v.as_usize() {
                        if n > 0 {
                            return Some(n);
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Legacy default context length used as the proven-working footprint baseline for optional
/// DSP `lm_head` mapping on dense models (e.g. Gemma 4 E4B and Qwen3.5-4B already ran DSP
/// `lm_head` at 2048 tokens in legacy FP mode even though their total VA exceeded the
/// conservative [`HEXAGON_MAX_MAPPED_RPCMEM_BYTES`] cap).
pub const HEXAGON_LEGACY_DEFAULT_CTX: usize = 2048;

/// Decides whether a dense Hexagon backend should attempt to map the optional DSP `lm_head`
/// slab (falling back to CPU `lm_head` if FastRPC mapping fails).
///
/// Returns `true` when `lm_head_bytes > 0` and EITHER:
/// 1. `mandatory_bytes + lm_head_bytes + va_reserve_bytes <= HEXAGON_DENSE_MAPPED_RPCMEM_BYTES`, OR
/// 2. `state_kv_bytes <= legacy_2k_fp_state_kv_bytes` (state/KV footprint is no larger than the
///    old 2K legacy-FP default that already ran DSP `lm_head` on device).
#[inline]
pub fn should_try_dsp_lm_head(
    mandatory_bytes: u64,
    lm_head_bytes: u64,
    va_reserve_bytes: u64,
    state_kv_bytes: u64,
    legacy_2k_fp_state_kv_bytes: u64,
) -> bool {
    if lm_head_bytes == 0 {
        return false;
    }
    let fits_budget = mandatory_bytes
        .saturating_add(lm_head_bytes)
        .saturating_add(va_reserve_bytes)
        <= HEXAGON_DENSE_MAPPED_RPCMEM_BYTES;
    fits_budget || state_kv_bytes <= legacy_2k_fp_state_kv_bytes
}

/// Upper bound on `max_hexagon_ctx` (multiple of 256):
/// `min(model_max_position if known, 65536)` and `<= 16384` in `fp` mode.
#[inline]
pub(crate) fn max_ctx_ceiling(weights: &WeightSource, fmt: KvFormat) -> usize {
    let fmt_cap = hex_kv_max_ctx_cap(fmt);
    let model_cap = model_max_position(weights).unwrap_or(HEXAGON_MAX_CTX_Q8);
    fmt_cap.min(model_cap) & !(HEXAGON_CTX_GRANULARITY - 1)
}

/// Largest multiple of `256` in `0..=ceiling` for which `fits(ctx)` is true (0 if even 256 does not fit).
pub(crate) fn binary_search_max_ctx(ceiling: usize, mut fits: impl FnMut(usize) -> bool) -> usize {
    let hi_units = ceiling / HEXAGON_CTX_GRANULARITY;
    if hi_units == 0 || !fits(HEXAGON_CTX_GRANULARITY) {
        return 0;
    }
    if fits(hi_units * HEXAGON_CTX_GRANULARITY) {
        return hi_units * HEXAGON_CTX_GRANULARITY;
    }
    let mut lo = 1usize;
    let mut hi = hi_units;
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if fits(mid * HEXAGON_CTX_GRANULARITY) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo * HEXAGON_CTX_GRANULARITY
}

pub(crate) const MAT_DTYPE_Q4_G32: u32 = 0;
pub(crate) const MAT_DTYPE_Q3_G32: u32 = 1;
pub(crate) const MAT_DTYPE_Q2_G32: u32 = 2;
pub(crate) const MAT_DTYPE_Q2_G64: u32 = 3;

pub(crate) const DENSE_LOGITS_HASH_INIT: u64 = 0xcbf2_9ce4_8422_2325;
const DENSE_LOGITS_HASH_PRIME: u64 = 0x100_0000_01b3;

pub(crate) const AEGON_GEMV_FLAG_TOP2: u32 = 1;
pub(crate) const AEGON_GEMV_FLAG_STRIPE: u32 = 2;
pub(crate) const AEGON_GEMV_FLAG_HMX: u32 = 4;
pub(crate) const DENSE_ARCH_GEMMA4: u32 = 0;
pub(crate) const DENSE_ARCH_QWEN35: u32 = 1;
pub(crate) const DENSE_STEP_FLAG_LM_HEAD_STRIPED: u32 = 1;
pub(crate) const DENSE_STEP_FLAG_PLE_MP_STRIPED: u32 = 2;
pub(crate) const VTCM_STRIPE_END_BYTES: u64 = 3840 * 1024 + 32 * 16512;
pub(crate) const MAT_STRIPE_BIT_BASE: u32 = 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DspTop2 {
    pub best_id: u32,
    pub best_bits: u32,
    pub second_id: u32,
    pub second_bits: u32,
    pub flags: u32,
    pub reserved: u32,
}

const _: () = assert!(std::mem::size_of::<DspTop2>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DenseStepDesc {
    pub arch: u32,
    pub batch: u32,
    pub pos0: u32,
    pub num_slabs: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_layers: u32,
    pub ple_dim: u32,
    pub rms_norm_eps: f32,
    pub mp_scale: f32,
    pub inv_sqrt2: f32,
    pub slab_descs_dsp_va: u32,
    pub kv_state_dsp_va: u32,
    pub snap_dsp_va: u32,
    pub snap_step_stride: u32,
    pub final_norm_dsp_va: u32,
    pub ple_norm_dsp_va: u32,
    pub ple_mp_dsp_va: u32,
    pub ple_mp_is_q3: u32,
    pub ple_mp_hi_off: u32,
    pub ple_mp_sc_off: u32,
    pub lm_head_dsp_va: u32,
    pub lm_head_sc_off: u32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<DenseStepDesc>() == 96);

#[inline]
pub(crate) fn hex_argmax_enabled() -> bool {
    std::env::var("AEGON_HEX_ARGMAX")
        .ok()
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[inline]
pub(crate) fn hex_onecall_enabled() -> bool {
    std::env::var("AEGON_HEX_ONECALL")
        .ok()
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[inline]
pub(crate) fn hvx_stripe_enabled(vtcm_bytes: u64) -> bool {
    if vtcm_bytes < VTCM_STRIPE_END_BYTES {
        return false;
    }
    std::env::var("AEGON_HVX_NO_STRIPE")
        .ok()
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false") || v.is_empty())
        .unwrap_or(true)
}

/// Returns whether a weight matrix of `(dtype, rows, cols)` should be rearranged into the
/// word-striped HVX layout in its rpcmem copy.
#[inline]
pub(crate) fn should_stripe_mat(dtype: u32, rows: usize, cols: usize) -> bool {
    if rows < 1536 || cols % 512 != 0 {
        return false;
    }
    match dtype {
        MAT_DTYPE_Q4_G32 => {
            matches!(cols, 1536 | 2048 | 2560) || (cols >= 4096 && cols % 1024 == 0)
        }
        MAT_DTYPE_Q3_G32 => matches!(cols, 1536 | 2048 | 2560),
        _ => false,
    }
}

/// Sequential IEEE-754 `f32` RMSNorm (`1.0 / sqrt(ss / n + eps)`) matching the DSP skeleton's
/// `dsp_rmsnorm_exact` bit-for-bit across ARM64 and Hexagon v75.
/// `aegon_cpu::kernels::rmsnorm` uses `powf(-0.5)`, which the DSP cannot reproduce: the two differ in the
/// last bit for about a quarter of inputs, enough to flip a near-tied token now and then.
#[inline]
pub(crate) fn rmsnorm_exact(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] * inv) * weight[i];
    }
}

#[inline]
pub(crate) fn ple_random_enabled() -> bool {
    std::env::var("AEGON_PLE_RANDOM")
        .ok()
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Process minor and major page fault counts from `getrusage(RUSAGE_SELF)`.
/// Only invoked when `AEGON_PROFILE=1`.
#[cfg(all(unix, target_pointer_width = "64"))]
#[inline]
pub(crate) fn process_page_faults() -> (u64, u64) {
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut i64) -> i32;
    }
    let mut ru = [0i64; 18];
    if unsafe { getrusage(0, ru.as_mut_ptr()) } == 0 {
        (ru[8].max(0) as u64, ru[9].max(0) as u64)
    } else {
        (0, 0)
    }
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
#[inline]
pub(crate) fn process_page_faults() -> (u64, u64) {
    (0, 0)
}

/// Certify a DSP top-2 summary under Gemma 4's exact Padé [7/6] logit softcapping.
/// Returns `Some(best_id)` when provably identical to `argmax_softcap_exact` on the full scores,
/// or `None` when the caller must fall back to scanning full scores (non-finite values, saturation
/// tie, or near-tie inside the Padé rounding envelope).
#[inline]
pub fn resolve_top2_softcap(top2: DspTop2, cap: f32) -> Option<u32> {
    if cap <= 0.0 {
        return Some(top2.best_id);
    }
    if (top2.flags & 1) != 0 || top2.best_bits == 0xff80_0000 {
        return None;
    }
    if top2.second_bits == 0xff80_0000 {
        return Some(top2.best_id);
    }
    let inv_cap = 1.0 / cap;
    let best_raw = f32::from_bits(top2.best_bits);
    let second_raw = f32::from_bits(top2.second_bits);
    let sc_best = crate::gemma4_dsp::softcap_logit(best_raw, cap, inv_cap);
    let sc_second = crate::gemma4_dsp::softcap_logit(second_raw, cap, inv_cap);
    if sc_second + 1e-5 * cap < sc_best {
        Some(top2.best_id)
    } else {
        None
    }
}

#[inline]
pub(crate) fn dense_profile_enabled() -> bool {
    std::env::var("AEGON_PROFILE")
        .ok()
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.is_empty())
        .unwrap_or(false)
}

#[inline]
pub(crate) fn hash_logits_slice(mut h: u64, logits: &[f32]) -> u64 {
    for &v in logits {
        h = (h ^ v.to_bits() as u64).wrapping_mul(DENSE_LOGITS_HASH_PRIME);
    }
    h
}

#[inline]
pub(crate) fn hash_top2_entry(mut h: u64, argmax_id: u32, top2: DspTop2) -> u64 {
    for w in [
        argmax_id,
        top2.best_id,
        top2.best_bits,
        top2.second_id,
        top2.second_bits,
        top2.flags,
    ] {
        h = (h ^ w as u64).wrapping_mul(DENSE_LOGITS_HASH_PRIME);
    }
    h
}

/// Grow `v` to at least `len` zero-filled entries; never shrinks.
#[inline]
pub(crate) fn grow_zeroed(v: &mut Vec<f32>, len: usize) {
    if v.len() < len {
        v.resize(len, 0.0);
    }
}

#[inline]
pub(crate) fn ticks_to_ms(ticks: u64) -> f64 {
    (ticks as f64 / 19_200_000.0) * 1e3
}

#[inline]
pub(crate) fn elapsed_ms(t: Option<std::time::Instant>) -> f64 {
    t.map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1e3)
}

#[inline]
pub(crate) fn pack_mat_dtype(mask: &mut u32, slot: u32, dtype: u32) {
    debug_assert!(dtype <= 3 && slot < 10);
    *mask = (*mask & !(3u32 << (slot * 2))) | ((dtype & 3u32) << (slot * 2));
}

#[inline]
pub(crate) fn mat_dtype_at(mask: u32, slot: u32) -> u32 {
    (mask >> (slot * 2)) & 3u32
}

#[inline]
pub(crate) fn pack_mat_striped(mask: &mut u32, slot: u32, striped: bool) {
    debug_assert!(slot < 9);
    let bit = 1u32 << (MAT_STRIPE_BIT_BASE + slot);
    if striped {
        *mask |= bit;
    } else {
        *mask &= !bit;
    }
}

#[inline]
pub(crate) fn mat_is_striped(mask: u32, slot: u32) -> bool {
    ((mask >> (MAT_STRIPE_BIT_BASE + slot)) & 1u32) != 0
}

#[inline]
pub(crate) fn pack_had_log2(pack: &mut u32, group: u32, had_log2: u32) {
    debug_assert!(had_log2 <= 0xf && group < 8);
    *pack = (*pack & !(0xfu32 << (group * 4))) | ((had_log2 & 0xfu32) << (group * 4));
}

#[inline]
pub(crate) fn validate_had_log2(name: &str, had_log2: u32, cols: usize) -> Result<u32, String> {
    match had_log2 {
        0 => Ok(0),
        6 | 7 => {
            // Fused DSP FWHT/multi-format norm-quant kernels operate in 16-group (512-element)
            // blocks without an 8-group tail, so cols must be a non-zero multiple of 512.
            if cols < 512 || cols % 512 != 0 {
                return Err(format!(
                    "Hexagon FWHT requires cols >= 512 and cols % 512 == 0 for tensor '{name}' (got cols={cols}, hadamard_log2={had_log2})"
                ));
            }
            Ok(had_log2)
        }
        other => Err(format!(
            "unsupported hadamard_log2={other} on Hexagon for tensor '{name}' (expected 0, 6, or 7)"
        )),
    }
}

#[inline]
pub(crate) fn merge_group_had(
    group_label: &str,
    first_name: &str,
    first_had: u32,
    other_name: &str,
    other_had: u32,
) -> Result<u32, String> {
    if first_had != other_had {
        return Err(format!(
            "mismatched hadamard_log2 in shared-input group '{group_label}': '{first_name}' has {first_had}, '{other_name}' has {other_had}"
        ));
    }
    Ok(first_had)
}

#[inline]
pub(crate) fn select_dsp_mat_dtype(weights: &WeightSource, name: &str, cols: usize) -> u32 {
    if cols >= 512 && cols % 512 == 0 {
        if weights.is_q2_g64(name) {
            return MAT_DTYPE_Q2_G64;
        }
        if weights.is_q2_g32(name) {
            return MAT_DTYPE_Q2_G32;
        }
        if weights.is_q3_g32(name) {
            return MAT_DTYPE_Q3_G32;
        }
    }
    MAT_DTYPE_Q4_G32
}

/// Measure & reserve a quantized weight matrix inside a contiguous rpcmem slab.
/// Returns `(qs_off, hi_off, sc_off, dtype, had_log2)`.
pub(crate) fn alloc_dsp_mat(
    weights: &WeightSource,
    cursor: &mut u64,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<(u32, u32, u32, u32, u32), String> {
    let had_log2 = validate_had_log2(name, weights.hadamard_log2(name), cols)?;
    let dtype = select_dsp_mat_dtype(weights, name, cols);
    let len = match dtype {
        MAT_DTYPE_Q2_G64 => weights.q2_g64_soa_size_bytes(name)?,
        MAT_DTYPE_Q2_G32 => weights.q2_g32_soa_size_bytes(name)?,
        MAT_DTYPE_Q3_G32 => weights.q3_soa_size_bytes(name)?,
        _ => weights.q4_soa_size_bytes(name)?,
    };
    *cursor = align_up(*cursor, DATA_ALIGN);
    let off = *cursor as u32;
    *cursor += len as u64;
    let (hi, sc) = match dtype {
        MAT_DTYPE_Q2_G64 => (0u32, off + q2_g64_scales_offset(rows, cols) as u32),
        MAT_DTYPE_Q2_G32 => (0u32, off + q2_g32_scales_offset(rows, cols) as u32),
        MAT_DTYPE_Q3_G32 => (
            off + q3_g32_hi1_offset(rows, cols) as u32,
            off + q3_g32_scales_offset(rows, cols) as u32,
        ),
        _ => (0u32, off + q4_g32_scales_offset(rows, cols) as u32),
    };
    Ok((off, hi, sc, dtype, had_log2))
}

/// Rearrange a Q4_G32 SoA weight matrix in-place inside its rpcmem copy into the 4-way
/// word-striped layout expected by the striped HVX Q4 kernels (scales remain untouched).
pub fn q4_stripe_rearrange_in_place(mat: &mut [u8], rows: usize, cols: usize) {
    debug_assert!(cols >= 256 && cols % 256 == 0);
    let q_stride = cols / 2;
    let n_hvx = cols / 256;
    let n_blk32 = n_hvx / 4;
    let mut tmp = [0u32; 128];

    for r in 0..rows {
        let row_base = r * q_stride;
        let mut off = 0usize;
        for _ in 0..n_blk32 {
            let blk = &mut mat[row_base + off..row_base + off + 512];
            for g in 0..32 {
                for w in 0..4 {
                    let bi = (g * 4 + w) * 4;
                    tmp[w * 32 + g] =
                        u32::from_le_bytes([blk[bi], blk[bi + 1], blk[bi + 2], blk[bi + 3]]);
                }
            }
            for i in 0..128 {
                blk[i * 4..i * 4 + 4].copy_from_slice(&tmp[i].to_le_bytes());
            }
            off += 512;
        }
        if (n_hvx & 2) != 0 {
            let blk = &mut mat[row_base + off..row_base + off + 256];
            for g in 0..16 {
                for w in 0..4 {
                    let bi = (g * 4 + w) * 4;
                    tmp[w * 16 + g] =
                        u32::from_le_bytes([blk[bi], blk[bi + 1], blk[bi + 2], blk[bi + 3]]);
                }
            }
            for i in 0..64 {
                blk[i * 4..i * 4 + 4].copy_from_slice(&tmp[i].to_le_bytes());
            }
        }
    }
}

/// Rearrange a Q3_G32 SoA weight matrix (`lo2` and `hi1` planes) in-place inside its rpcmem copy
/// into the 2-way word-striped layout expected by the striped HVX Q3 kernels (scales unchanged).
pub fn q3_stripe_rearrange_in_place(mat: &mut [u8], rows: usize, cols: usize) {
    debug_assert!(cols >= 512 && cols % 512 == 0);
    let lo_stride = cols / 4;
    let hi_stride = cols / 8;
    let hi1_off = q3_g32_hi1_offset(rows, cols);
    let n_g16 = cols / 512;
    let n_blk32 = n_g16 / 2;
    let mut tmp_lo = [0u32; 64];
    let mut tmp_hi = [0u16; 64];

    for r in 0..rows {
        let lo_base = r * lo_stride;
        let hi_base = hi1_off + r * hi_stride;
        for b in 0..n_blk32 {
            let bl = &mut mat[lo_base + b * 256..lo_base + (b + 1) * 256];
            for g in 0..32 {
                for w in 0..2 {
                    let li = (g * 2 + w) * 4;
                    tmp_lo[w * 32 + g] =
                        u32::from_le_bytes([bl[li], bl[li + 1], bl[li + 2], bl[li + 3]]);
                }
            }
            for i in 0..64 {
                bl[i * 4..i * 4 + 4].copy_from_slice(&tmp_lo[i].to_le_bytes());
            }
            let bh = &mut mat[hi_base + b * 128..hi_base + (b + 1) * 128];
            for g in 0..32 {
                for w in 0..2 {
                    let hi = (g * 2 + w) * 2;
                    tmp_hi[w * 32 + g] = u16::from_le_bytes([bh[hi], bh[hi + 1]]);
                }
            }
            for i in 0..64 {
                bh[i * 2..i * 2 + 2].copy_from_slice(&tmp_hi[i].to_le_bytes());
            }
        }
        if (n_g16 & 1) != 0 {
            let bl = &mut mat[lo_base + n_blk32 * 256..lo_base + n_blk32 * 256 + 128];
            for g in 0..16 {
                for w in 0..2 {
                    let li = (g * 2 + w) * 4;
                    tmp_lo[w * 16 + g] =
                        u32::from_le_bytes([bl[li], bl[li + 1], bl[li + 2], bl[li + 3]]);
                }
            }
            for i in 0..32 {
                bl[i * 4..i * 4 + 4].copy_from_slice(&tmp_lo[i].to_le_bytes());
            }
            let bh = &mut mat[hi_base + n_blk32 * 128..hi_base + n_blk32 * 128 + 64];
            for g in 0..16 {
                for w in 0..2 {
                    let hi = (g * 2 + w) * 2;
                    tmp_hi[w * 16 + g] = u16::from_le_bytes([bh[hi], bh[hi + 1]]);
                }
            }
            for i in 0..32 {
                bh[i * 2..i * 2 + 2].copy_from_slice(&tmp_hi[i].to_le_bytes());
            }
        }
    }
}

/// Copy / repack a quantized weight matrix into its reserved rpcmem slab slot.
pub(crate) fn copy_dsp_mat(
    weights: &WeightSource,
    buf: &mut [u8],
    name: &str,
    off: u32,
    dtype: u32,
) -> Result<(), String> {
    match dtype {
        MAT_DTYPE_Q2_G64 => {
            let sz = weights.q2_g64_soa_size_bytes(name)?;
            weights.write_matrix_as_q2_g64_soa(name, &mut buf[off as usize..off as usize + sz])?;
        }
        MAT_DTYPE_Q2_G32 => {
            let sz = weights.q2_g32_soa_size_bytes(name)?;
            weights.write_matrix_as_q2_g32_soa(name, &mut buf[off as usize..off as usize + sz])?;
        }
        MAT_DTYPE_Q3_G32 => {
            let sz = weights.q3_soa_size_bytes(name)?;
            weights.write_matrix_as_q3_soa(name, &mut buf[off as usize..off as usize + sz])?;
        }
        _ => {
            let sz = weights.q4_soa_size_bytes(name)?;
            weights.write_matrix_as_q4_soa(name, &mut buf[off as usize..off as usize + sz])?;
        }
    }
    Ok(())
}

/// Copy a quantized weight matrix into its rpcmem slot and optionally rearrange it in-place
/// (never mutating the underlying model file mmap). Returns the elapsed rearrangement time.
pub(crate) fn copy_dsp_mat_striped(
    weights: &WeightSource,
    buf: &mut [u8],
    name: &str,
    off: u32,
    dtype: u32,
    rows: usize,
    cols: usize,
    striped: bool,
) -> Result<std::time::Duration, String> {
    let sz = match dtype {
        MAT_DTYPE_Q2_G64 => {
            let sz = weights.q2_g64_soa_size_bytes(name)?;
            weights.write_matrix_as_q2_g64_soa(name, &mut buf[off as usize..off as usize + sz])?;
            sz
        }
        MAT_DTYPE_Q2_G32 => {
            let sz = weights.q2_g32_soa_size_bytes(name)?;
            weights.write_matrix_as_q2_g32_soa(name, &mut buf[off as usize..off as usize + sz])?;
            sz
        }
        MAT_DTYPE_Q3_G32 => {
            let sz = weights.q3_soa_size_bytes(name)?;
            weights.write_matrix_as_q3_soa(name, &mut buf[off as usize..off as usize + sz])?;
            sz
        }
        _ => {
            let sz = weights.q4_soa_size_bytes(name)?;
            weights.write_matrix_as_q4_soa(name, &mut buf[off as usize..off as usize + sz])?;
            sz
        }
    };
    if !striped {
        return Ok(std::time::Duration::ZERO);
    }
    let t0 = std::time::Instant::now();
    let dst = &mut buf[off as usize..off as usize + sz];
    match dtype {
        MAT_DTYPE_Q4_G32 => q4_stripe_rearrange_in_place(dst, rows, cols),
        MAT_DTYPE_Q3_G32 => q3_stripe_rearrange_in_place(dst, rows, cols),
        _ => {}
    }
    Ok(t0.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::quant::{
        f16_to_f32, f32_to_f16, fwht_inplace, hadamard_rotate_rows, q2_g32_scales_offset,
        q2_g64_scales_offset, quantize_act_q8_g32, quantize_matrix_q2_g32, quantize_matrix_q2_g64,
    };
    use aegon_cpu::kernels::{dot_q2_g32_row, dot_q2_g64_row};
    use std::io::Write;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;

    fn build_hvx_host_verify() -> &'static PathBuf {
        static BIN: OnceLock<PathBuf> = OnceLock::new();
        BIN.get_or_init(|| {
            let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let dsp_dir = manifest_dir
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("dsp/aegon_dsp");
            let src = dsp_dir.join("hvx_host_verify.c");
            let out = std::env::temp_dir().join(format!(
                "aegon_hvx_host_verify_{}",
                std::process::id()
            ));
            let status = Command::new("cc")
                .args(["-O0", "-Wall", "-Wextra", "-Wno-psabi", "-Werror"])
                .arg(format!("-I{}", dsp_dir.display()))
                .arg(&src)
                .arg("-o")
                .arg(&out)
                .arg("-lm")
                .status()
                .expect("failed to invoke host C compiler `cc`");
            assert!(status.success(), "compiling hvx_host_verify.c failed");
            out
        })
    }

    /// Runs the real Q3_G32 kernels (GEMV and B=1..32 GEMM) against the previous kernels and the
    /// scalar reference, with output canaries and strict 0-bit batched vs single-row checks.
    #[test]
    fn hvx_host_q3_g32_kernels_match_reference() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-q3")
            .output()
            .expect("run hvx_host_verify --self-test-q3");
        assert!(
            out.status.success(),
            "Q3 self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("Q3_SELF_TEST PASS"));
    }

    /// Runs the real Q4_G32 kernels (single-row GEMV and batched B=1..8 GEMM across all dense
    /// model shapes, odd row tails, rem_hvx=0..7, DDR + poisoned-tail VTCM, and fused batched
    /// GLU packing) verifying strict 0-bit identity against the single-row kernel.
    #[test]
    fn hvx_host_q4_g32_kernels_match_single_row_bit_exact() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-q4")
            .output()
            .expect("run hvx_host_verify --self-test-q4");
        assert!(
            out.status.success(),
            "Q4 self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("Q4_SELF_TEST PASS"));
    }

    /// Runs the fast Q2_G32 & Q2_G64 MoE expert kernels (`q2_experts_hvx.inc`) against the legacy
    /// reference kernels across random and extreme inputs, all specialized shapes + odd row tails,
    /// Hadamard modes 0/6/7, PROT_NONE end-of-mapping blob guards, output/scratch canaries, and
    /// independent scalar CPU reference (<= 0.0006), verifying strict 0-bit identity.
    #[test]
    fn hvx_host_q2_experts_fast_match_legacy_bit_exact() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-q2-experts")
            .output()
            .expect("run hvx_host_verify --self-test-q2-experts");
        assert!(
            out.status.success(),
            "Q2 experts self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("Q2_EXPERTS_SELF_TEST PASS"));
    }

    /// Runs the Q3_G32 routed-expert HVX leaves & mixed Q2_G64+Q2_G32+Q3_G32 layer dispatch
    /// (`q3_experts_hvx.inc`) verifying strict 0-bit parity across M9 == M14+15 == M16,
    /// scalar CPU reference, PROT_NONE blob-end guards, and output/scratch canaries.
    #[test]
    fn hvx_host_q3_experts_and_mixed_dispatch_match_reference() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-q3-experts")
            .output()
            .expect("run hvx_host_verify --self-test-q3-experts");
        assert!(
            out.status.success(),
            "Q3 experts self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("Q3_EXPERTS_SELF_TEST PASS"));
    }

    /// Runs the fast Q4_G32 short-row kernels (`q4_short_hvx.inc`) against the legacy kernels
    /// across cols={256, 512, 1024, 2048} (+ non-target 1536, 2560), odd/boundary row counts and
    /// row sub-ranges [r0..r1), l2fetch + poisoned-tail VTCM paths, PROT_NONE blob-end guards,
    /// output canaries, random & extreme inputs, and CPU reference (<= 0.0006), verifying strict
    /// 0-bit identity.
    #[test]
    fn hvx_host_q4_short_fast_match_legacy_bit_exact() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-q4-short")
            .output()
            .expect("run hvx_host_verify --self-test-q4-short");
        assert!(
            out.status.success(),
            "Q4 short self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("Q4_SHORT_SELF_TEST PASS"));
    }

    /// Runs the Q8_G32 HVX kernels (`q8_g32_hvx.inc`) across all 8 column widths (256..=6144),
    /// odd/even row counts and sub-ranges, extreme -128/127 int8 values, PROT_NONE guard pages,
    /// output canaries, and all 14 drafter shapes with 4-thread slicing, verifying 0-bit identity.
    #[test]
    fn hvx_host_q8_g32_kernels_match_reference() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-q8")
            .output()
            .expect("run hvx_host_verify --self-test-q8");
        assert!(
            out.status.success(),
            "Q8_G32 self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("Q8_G32_SELF_TEST PASS"));
    }

    fn run_hvx_fwht(x: &[f32], had_log2: u32) -> Vec<f32> {
        let bin = build_hvx_host_verify();
        let mut child = Command::new(bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn hvx_host_verify");
        {
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(&1u32.to_le_bytes()).unwrap();
            stdin.write_all(&(x.len() as u32).to_le_bytes()).unwrap();
            stdin.write_all(&had_log2.to_le_bytes()).unwrap();
            for &v in x {
                stdin.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let output = child.wait_with_output().expect("wait hvx_host_verify");
        assert!(
            output.status.success(),
            "hvx_host_verify failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout.len(), x.len() * 4);
        output
            .stdout
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn run_hvx_q2_gemv(
        op: u32,
        mat: &[u8],
        rows: usize,
        cols: usize,
        had_log2: u32,
        sc_off: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let bin = build_hvx_host_verify();
        let mut child = Command::new(bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn hvx_host_verify");
        {
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(&op.to_le_bytes()).unwrap();
            stdin.write_all(&(rows as u32).to_le_bytes()).unwrap();
            stdin.write_all(&(cols as u32).to_le_bytes()).unwrap();
            stdin.write_all(&had_log2.to_le_bytes()).unwrap();
            stdin.write_all(&(sc_off as u32).to_le_bytes()).unwrap();
            stdin.write_all(&(mat.len() as u32).to_le_bytes()).unwrap();
            stdin.write_all(mat).unwrap();
            for &v in x {
                stdin.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let output = child.wait_with_output().expect("wait hvx_host_verify");
        assert!(
            output.status.success(),
            "hvx_host_verify failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout.len(), rows * 4);
        output
            .stdout
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn synth_vec(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let s = ((i + seed) as f32 * 0.173 + 0.41).sin();
                let c = ((i + seed) as f32 * 0.067 - 0.23).cos();
                s * 0.85 + c * 0.35
            })
            .collect()
    }

    fn synth_mat(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let h = i
                    .wrapping_add(seed)
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223);
                (((h >> 16) & 0xff) as f32 / 128.0 - 1.0) * 0.12
            })
            .collect()
    }

    #[test]
    fn test_hvx_fwht_matches_aegon_core() {
        for &(cols, had_log2) in &[
            (64usize, 6u32),
            (128, 6),
            (256, 6),
            (2048, 6),
            (2560, 6),
            (10240, 6),
            (128, 7),
            (256, 7),
            (2048, 7),
            (2560, 7),
            (10240, 7),
        ] {
            let x = synth_vec(cols, cols + had_log2 as usize);
            let mut y_ref = x.clone();
            fwht_inplace(&mut y_ref, had_log2);
            let y_hvx = run_hvx_fwht(&x, had_log2);

            let max_diff = y_hvx
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "HVX FWHT mismatch for cols={cols} had_log2={had_log2}: max_diff={max_diff:.2e}"
            );

            // Involution property: H(H(x)) == x
            let y_inv = run_hvx_fwht(&y_hvx, had_log2);
            let inv_diff = y_inv
                .iter()
                .zip(x.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                inv_diff < 1e-6,
                "HVX FWHT involution failed for cols={cols} had_log2={had_log2}: max_diff={inv_diff:.2e}"
            );
        }
    }

    #[test]
    fn test_hvx_q2_g32_matches_aegon_cpu_all_alignments() {
        for &(rows, cols, had_log2) in &[
            (1usize, 512usize, 0u32),
            (7, 512, 6),
            (17, 1024, 7),
            (13, 1536, 6),
            (9, 2048, 7),   // aligned cols % 2048 == 0 fast path
            (15, 2560, 6),  // rem == 1 mod32 + safe tail
            (11, 4096, 7),  // aligned
            (5, 9216, 6),   // rem == 2 mod32 + safe tail
        ] {
            let w = synth_mat(rows, cols, rows * 31 + cols);
            let mat = quantize_matrix_q2_g32(&w, rows, cols);
            let sc_off = q2_g32_scales_offset(rows, cols);
            let x = synth_vec(cols, rows + cols + had_log2 as usize);

            let y_hvx = run_hvx_q2_gemv(2, &mat, rows, cols, had_log2, sc_off, &x);

            let mut x_rot = x.clone();
            if had_log2 != 0 {
                fwht_inplace(&mut x_rot, had_log2);
            }
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; cols / 32];
            let mut xsum = vec![0i32; cols / 32];
            quantize_act_q8_g32(&x_rot, &mut xq, &mut xsc, &mut xsum);

            let q_stride = cols / 4;
            let s_stride = (cols / 32) * 2;
            let xsc_f16: Vec<f32> = xsc.iter().map(|&s| f16_to_f32(f32_to_f16(s * 0.5)) * 2.0).collect();
            let mut max_diff_f32 = 0.0f32;
            let mut max_diff_f16 = 0.0f32;
            for r in 0..rows {
                let y_ref_f32 = dot_q2_g32_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &xq,
                    &xsc,
                    &xsum,
                );
                let y_ref_f16 = dot_q2_g32_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &xq,
                    &xsc_f16,
                    &xsum,
                );
                max_diff_f32 = max_diff_f32.max((y_hvx[r] - y_ref_f32).abs());
                max_diff_f16 = max_diff_f16.max((y_hvx[r] - y_ref_f16).abs());
            }
            assert!(
                max_diff_f16 < 2e-5,
                "HVX Q2_G32 exact f16-xsc mismatch [{rows}x{cols}] had={had_log2}: max_diff_f16={max_diff_f16:.2e}"
            );
            let tol_f32 = 1.5e-3f32 * ((cols as f32 / 2560.0).sqrt()).max(1.0);
            assert!(
                max_diff_f32 < tol_f32,
                "HVX Q2_G32 f32-xsc mismatch [{rows}x{cols}] had={had_log2}: max_diff_f32={max_diff_f32:.6} >= {tol_f32:.6}"
            );
        }
    }

    #[test]
    fn test_hvx_q2_g64_matches_aegon_cpu_all_alignments() {
        for &(rows, cols, had_log2) in &[
            (1usize, 512usize, 0u32),
            (19, 512, 6),    // rem == 1, small sc_row_bytes (tests safe_raw + mod16!)
            (17, 1024, 7),   // rem == 2
            (17, 1536, 6),   // rem == 3
            (13, 2048, 7),   // n_sb == 1 (odd n_sb branch), rem == 0
            (15, 2560, 6),   // n_sb == 1, rem == 1 (Gemma4 E4B / Qwen3.5-4B)
            (9, 4096, 7),    // cols % 4096 == 0 aligned fast path!
            (11, 6144, 6),   // n_sb == 3 (paired + odd), rem == 0
            (5, 8192, 7),    // cols % 4096 == 0 aligned fast path!
            (7, 9216, 6),    // n_sb == 4, rem == 2 (Qwen3.5-4B down)
            (7, 10240, 7),   // n_sb == 5, rem == 0 (Gemma4 E4B down)
        ] {
            let w = synth_mat(rows, cols, rows * 17 + cols);
            let mat = quantize_matrix_q2_g64(&w, rows, cols);
            let sc_off = q2_g64_scales_offset(rows, cols);
            let x = synth_vec(cols, rows * 3 + cols + had_log2 as usize);

            let y_hvx = run_hvx_q2_gemv(3, &mat, rows, cols, had_log2, sc_off, &x);

            let mut x_rot = x.clone();
            if had_log2 != 0 {
                fwht_inplace(&mut x_rot, had_log2);
            }
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; cols / 32];
            let mut xsum = vec![0i32; cols / 32];
            quantize_act_q8_g32(&x_rot, &mut xq, &mut xsc, &mut xsum);

            let q_stride = cols / 4;
            let s_stride = (cols / 64) * 2;
            let xsc_f16: Vec<f32> = xsc.iter().map(|&s| f16_to_f32(f32_to_f16(s * 0.5)) * 2.0).collect();
            let mut max_diff_f32 = 0.0f32;
            let mut max_diff_f16 = 0.0f32;
            for r in 0..rows {
                let y_ref_f32 = dot_q2_g64_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &xq,
                    &xsc,
                    &xsum,
                );
                let y_ref_f16 = dot_q2_g64_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &xq,
                    &xsc_f16,
                    &xsum,
                );
                max_diff_f32 = max_diff_f32.max((y_hvx[r] - y_ref_f32).abs());
                max_diff_f16 = max_diff_f16.max((y_hvx[r] - y_ref_f16).abs());
            }
            assert!(
                max_diff_f16 < 2e-5,
                "HVX Q2_G64 exact f16-xsc mismatch [{rows}x{cols}] had={had_log2}: max_diff_f16={max_diff_f16:.2e}"
            );
            let tol_f32 = 1.5e-3f32 * ((cols as f32 / 2560.0).sqrt()).max(1.0);
            assert!(
                max_diff_f32 < tol_f32,
                "HVX Q2_G64 f32-xsc mismatch [{rows}x{cols}] had={had_log2}: max_diff_f32={max_diff_f32:.6} >= {tol_f32:.6}"
            );
        }
    }

    #[test]
    fn test_hvx_hadamard_rotated_q2_beats_unrotated_on_outliers() {
        let rows = 8usize;
        let cols = 1024usize;
        let had_log2 = 7u32;
        let mut w = synth_mat(rows, cols, 777);
        // Inject heavy channel outliers across blocks typical of LLM MLP/attention layers
        for r in 0..rows {
            for blk in (0..cols).step_by(128) {
                w[r * cols + blk + 13] *= 20.0;
                w[r * cols + blk + 79] *= -18.0;
            }
        }
        let x = synth_vec(cols, 999);
        let y_f32: Vec<f32> = (0..rows)
            .map(|r| {
                w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect();

        // Unrotated Q2_G64
        let mat_raw = quantize_matrix_q2_g64(&w, rows, cols);
        let y_raw = run_hvx_q2_gemv(
            3,
            &mat_raw,
            rows,
            cols,
            0,
            q2_g64_scales_offset(rows, cols),
            &x,
        );
        let mse_raw: f32 = y_raw
            .iter()
            .zip(y_f32.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / rows as f32;

        // Hadamard-rotated Q2_G64 (weights rotated at pack time, activations rotated by HVX FWHT!)
        let mut w_rot = w.clone();
        hadamard_rotate_rows(&mut w_rot, rows, cols, had_log2);
        let mat_rot = quantize_matrix_q2_g64(&w_rot, rows, cols);
        let y_rot = run_hvx_q2_gemv(
            3,
            &mat_rot,
            rows,
            cols,
            had_log2,
            q2_g64_scales_offset(rows, cols),
            &x,
        );
        let mse_rot: f32 = y_rot
            .iter()
            .zip(y_f32.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / rows as f32;

        assert!(
            mse_rot < mse_raw * 0.5,
            "expected Hadamard-rotated HVX Q2_G64 to slash outlier MSE: rot={mse_rot:.6} vs raw={mse_raw:.6}"
        );
    }

    #[test]
    fn test_hvx_glu_fwht_quant_q2_matches_cpu() {
        let bin = build_hvx_host_verify();
        for &(is_g64, glu_mode, had_log2, rows, cols) in &[
            (false, 1u32, 6u32, 7usize, 1536usize),
            (false, 2u32, 7u32, 9usize, 2560usize),
            (true, 1u32, 6u32, 7usize, 1536usize),
            (true, 2u32, 7u32, 9usize, 2560usize),
        ] {
            let w = synth_mat(rows, cols, rows * 13 + cols);
            let (mat, sc_off) = if is_g64 {
                (quantize_matrix_q2_g64(&w, rows, cols), q2_g64_scales_offset(rows, cols))
            } else {
                (quantize_matrix_q2_g32(&w, rows, cols), q2_g32_scales_offset(rows, cols))
            };
            let g = synth_vec(cols, 11);
            let u = synth_vec(cols, 29);

            let mut child = Command::new(bin)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn hvx_host_verify");
            {
                let mut stdin = child.stdin.take().unwrap();
                stdin.write_all(&4u32.to_le_bytes()).unwrap();
                stdin.write_all(&(rows as u32).to_le_bytes()).unwrap();
                stdin.write_all(&(cols as u32).to_le_bytes()).unwrap();
                stdin.write_all(&(is_g64 as u32).to_le_bytes()).unwrap();
                stdin.write_all(&glu_mode.to_le_bytes()).unwrap();
                stdin.write_all(&had_log2.to_le_bytes()).unwrap();
                stdin.write_all(&(sc_off as u32).to_le_bytes()).unwrap();
                stdin.write_all(&(mat.len() as u32).to_le_bytes()).unwrap();
                stdin.write_all(&mat).unwrap();
                for &v in &g { stdin.write_all(&v.to_le_bytes()).unwrap(); }
                for &v in &u { stdin.write_all(&v.to_le_bytes()).unwrap(); }
            }
            let output = child.wait_with_output().expect("wait hvx_host_verify");
            assert!(output.status.success());
            let y_hvx: Vec<f32> = output
                .stdout
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let mut act: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| {
                    let a = if glu_mode == 1 {
                        gv / (1.0 + (-gv).exp())
                    } else {
                        0.5 * gv * (1.0 + (0.7978845608 * (gv + 0.044715 * gv * gv * gv)).tanh())
                    };
                    a * uv
                })
                .collect();
            fwht_inplace(&mut act, had_log2);
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; cols / 32];
            let mut xsum = vec![0i32; cols / 32];
            quantize_act_q8_g32(&act, &mut xq, &mut xsc, &mut xsum);
            let xsc_f16: Vec<f32> = xsc.iter().map(|&s| f16_to_f32(f32_to_f16(s * 0.5)) * 2.0).collect();

            let q_stride = cols / 4;
            let s_stride = if is_g64 { (cols / 64) * 2 } else { (cols / 32) * 2 };
            let mut max_diff_f16 = 0.0f32;
            for r in 0..rows {
                let y_ref = if is_g64 {
                    dot_q2_g64_row(
                        &mat[r * q_stride..(r + 1) * q_stride],
                        &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                        &xq,
                        &xsc_f16,
                        &xsum,
                    )
                } else {
                    dot_q2_g32_row(
                        &mat[r * q_stride..(r + 1) * q_stride],
                        &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                        &xq,
                        &xsc_f16,
                        &xsum,
                    )
                };
                max_diff_f16 = max_diff_f16.max((y_hvx[r] - y_ref).abs());
            }
            assert!(
                max_diff_f16 < 2e-5,
                "HVX GLU+FWHT+Q2 mismatch is_g64={is_g64} glu={glu_mode} had={had_log2}: max_diff_f16={max_diff_f16:.2e}"
            );
        }
    }

    #[test]
    fn test_hvx_q2_fused_glu_bench_cases_accuracy() {
        let bin = build_hvx_host_verify();
        let cases: &[(&str, bool, bool, usize, usize, u32, u32)] = &[
            ("Q2_G32_GeGLU_h6",  false, false, 2048, 1024, 6, 6),
            ("Q2_G32_SwiGLU_h7", false, true,  2048, 1024, 7, 7),
            ("Q2_G64_GeGLU_h6",  true,  false, 2048, 1024, 6, 6),
            ("Q2_G64_SwiGLU_h7", true,  true,  2048, 1024, 7, 7),
        ];
        for &(label, is_g64, is_silu, inter, hs, gu_had, dn_had) in cases {
            let mk_w = |r: usize, c: usize, seed: usize| -> Vec<f32> {
                (0..r * c)
                    .map(|i| {
                        let v = ((i.wrapping_add(seed).wrapping_mul(1664525).wrapping_add(1013904223) >> 16) & 0xff) as f32 / 128.0 - 1.0;
                        v * 0.1
                    })
                    .collect()
            };
            let wg_f = mk_w(inter, hs, 17);
            let wu_f = mk_w(inter, hs, 53);
            let wd_f = mk_w(hs, inter, 97);
            let (mg, mu, md, g_sc, u_sc, d_sc) = if is_g64 {
                (
                    quantize_matrix_q2_g64(&wg_f, inter, hs),
                    quantize_matrix_q2_g64(&wu_f, inter, hs),
                    quantize_matrix_q2_g64(&wd_f, hs, inter),
                    q2_g64_scales_offset(inter, hs),
                    q2_g64_scales_offset(inter, hs),
                    q2_g64_scales_offset(hs, inter),
                )
            } else {
                (
                    quantize_matrix_q2_g32(&wg_f, inter, hs),
                    quantize_matrix_q2_g32(&wu_f, inter, hs),
                    quantize_matrix_q2_g32(&wd_f, hs, inter),
                    q2_g32_scales_offset(inter, hs),
                    q2_g32_scales_offset(inter, hs),
                    q2_g32_scales_offset(hs, inter),
                )
            };
            let x_in: Vec<f32> = (0..hs).map(|i| ((i as f32 * 0.13).sin()) * 0.7).collect();

            // Run actual HVX emulator (op == 5)
            let mut child = Command::new(bin)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn hvx_host_verify");
            {
                let mut stdin = child.stdin.take().unwrap();
                for &w in &[
                    5u32,
                    inter as u32,
                    hs as u32,
                    is_g64 as u32,
                    is_silu as u32,
                    gu_had,
                    dn_had,
                    g_sc as u32,
                    u_sc as u32,
                    d_sc as u32,
                    mg.len() as u32,
                    mu.len() as u32,
                    md.len() as u32,
                ] {
                    stdin.write_all(&w.to_le_bytes()).unwrap();
                }
                stdin.write_all(&mg).unwrap();
                stdin.write_all(&mu).unwrap();
                stdin.write_all(&md).unwrap();
                for &v in &x_in {
                    stdin.write_all(&v.to_le_bytes()).unwrap();
                }
            }
            let output = child.wait_with_output().expect("wait hvx_host_verify");
            assert!(output.status.success());
            let y_hvx: Vec<f32> = output
                .stdout
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let dsp_gelu_approx = |x: f32| -> f32 {
                // Exact scalar mirror of aegon_dsp_skel.c hvx_gelu_tanh -> hvx_sigmoid_fast -> hvx_expf_fast + hvx_rcpf_fast
                let rcpf = |d: f32| -> f32 {
                    let mut y = f32::from_bits(0x7EF311C3u32.wrapping_sub(d.to_bits()));
                    for _ in 0..3 {
                        y = y * (-d * y + 2.0f32);
                    }
                    y
                };
                let expf_fast = |v: f32| -> f32 {
                    let xc = v.clamp(-88.0f32, 88.0f32);
                    let k = xc * 1.4426950408889634f32;
                    let rnd = if k.is_sign_negative() { -0.5f32 } else { 0.5f32 };
                    let ki = (k + rnd) as i32;
                    let kf = ki as f32;
                    let mut r = kf * -0.693145751953125f32 + xc;
                    r = kf * -1.428606765330187e-6f32 + r;
                    let mut p = 0.0013888889f32;
                    p = p * r + 0.0083333338f32;
                    p = p * r + 0.041666668f32;
                    p = p * r + 0.16666667f32;
                    p = p * r + 0.5f32;
                    p = p * r + 1.0f32;
                    p = p * r + 1.0f32;
                    let scale = f32::from_bits(((ki + 127) as u32) << 23);
                    p * scale
                };
                let sigmoid = |v: f32| -> f32 {
                    let xc = v.clamp(-18.0f32, 18.0f32);
                    rcpf(1.0f32 + expf_fast(-xc))
                };
                let xc = x.clamp(-10.0f32, 10.0f32);
                let inner = xc * xc * xc * 0.044715f32 + xc;
                let two_u = inner * 1.5957691216057308f32;
                x * sigmoid(two_u)
            };
            let dsp_silu_approx = |x: f32| -> f32 {
                let rcpf = |d: f32| -> f32 {
                    let mut y = f32::from_bits(0x7EF311C3u32.wrapping_sub(d.to_bits()));
                    for _ in 0..3 {
                        y = y * (-d * y + 2.0f32);
                    }
                    y
                };
                let expf_fast = |v: f32| -> f32 {
                    let xc = v.clamp(-88.0f32, 88.0f32);
                    let k = xc * 1.4426950408889634f32;
                    let rnd = if k.is_sign_negative() { -0.5f32 } else { 0.5f32 };
                    let ki = (k + rnd) as i32;
                    let kf = ki as f32;
                    let mut r = kf * -0.693145751953125f32 + xc;
                    r = kf * -1.428606765330187e-6f32 + r;
                    let mut p = 0.0013888889f32;
                    p = p * r + 0.0083333338f32;
                    p = p * r + 0.041666668f32;
                    p = p * r + 0.16666667f32;
                    p = p * r + 0.5f32;
                    p = p * r + 1.0f32;
                    p = p * r + 1.0f32;
                    let scale = f32::from_bits(((ki + 127) as u32) << 23);
                    p * scale
                };
                let xc = x.clamp(-18.0f32, 18.0f32);
                x * rcpf(1.0f32 + expf_fast(-xc))
            };

            let run_ref = |use_f16_xsc: bool, use_dsp_act: bool| -> Vec<f32> {
                let mut x_rot = x_in.clone();
                if gu_had != 0 {
                    fwht_inplace(&mut x_rot, gu_had);
                }
                let mut xq = vec![0i8; hs];
                let mut xsc = vec![0.0f32; hs / 32];
                let mut xsum = vec![0i32; hs / 32];
                quantize_act_q8_g32(&x_rot, &mut xq, &mut xsc, &mut xsum);
                if use_f16_xsc {
                    for s in &mut xsc {
                        *s = f16_to_f32(f32_to_f16(*s * 0.5)) * 2.0;
                    }
                }
                let q_str = hs / 4;
                let s_str = if is_g64 { (hs / 64) * 2 } else { (hs / 32) * 2 };
                let mut g_ref = vec![0.0f32; inter];
                let mut u_ref = vec![0.0f32; inter];
                for r in 0..inter {
                    if is_g64 {
                        g_ref[r] = dot_q2_g64_row(&mg[r * q_str..(r + 1) * q_str], &mg[g_sc + r * s_str..g_sc + (r + 1) * s_str], &xq, &xsc, &xsum);
                        u_ref[r] = dot_q2_g64_row(&mu[r * q_str..(r + 1) * q_str], &mu[u_sc + r * s_str..u_sc + (r + 1) * s_str], &xq, &xsc, &xsum);
                    } else {
                        g_ref[r] = dot_q2_g32_row(&mg[r * q_str..(r + 1) * q_str], &mg[g_sc + r * s_str..g_sc + (r + 1) * s_str], &xq, &xsc, &xsum);
                        u_ref[r] = dot_q2_g32_row(&mu[r * q_str..(r + 1) * q_str], &mu[u_sc + r * s_str..u_sc + (r + 1) * s_str], &xq, &xsc, &xsum);
                    }
                }
                let mut act = vec![0.0f32; inter];
                for i in 0..inter {
                    let g = g_ref[i];
                    let a = if is_silu {
                        if use_dsp_act { dsp_silu_approx(g) } else { g / (1.0 + (-g).exp()) }
                    } else if use_dsp_act {
                        dsp_gelu_approx(g)
                    } else {
                        0.5 * g * (1.0 + (0.7978845608 * (g + 0.044715 * g * g * g)).tanh())
                    };
                    act[i] = a * u_ref[i];
                }
                if dn_had != 0 {
                    fwht_inplace(&mut act, dn_had);
                }
                let mut aq = vec![0i8; inter];
                let mut asc = vec![0.0f32; inter / 32];
                let mut asum = vec![0i32; inter / 32];
                quantize_act_q8_g32(&act, &mut aq, &mut asc, &mut asum);
                if use_f16_xsc {
                    for s in &mut asc {
                        *s = f16_to_f32(f32_to_f16(*s * 0.5)) * 2.0;
                    }
                }
                let dq_str = inter / 4;
                let ds_str = if is_g64 { (inter / 64) * 2 } else { (inter / 32) * 2 };
                let mut y_ref = vec![0.0f32; hs];
                for r in 0..hs {
                    if is_g64 {
                        y_ref[r] = dot_q2_g64_row(&md[r * dq_str..(r + 1) * dq_str], &md[d_sc + r * ds_str..d_sc + (r + 1) * ds_str], &aq, &asc, &asum);
                    } else {
                        y_ref[r] = dot_q2_g32_row(&md[r * dq_str..(r + 1) * dq_str], &md[d_sc + r * ds_str..d_sc + (r + 1) * ds_str], &aq, &asc, &asum);
                    }
                }
                y_ref
            };

            let y_ref_f32_exact = run_ref(false, false);
            let y_ref_f16_dsp = run_ref(true, true);
            let d_f32_exact = y_hvx
                .iter()
                .zip(&y_ref_f32_exact)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let d_f16_dsp = y_hvx
                .iter()
                .zip(&y_ref_f16_dsp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            // Tight check against matched f16 x_sc + DSP hvx_gelu_tanh/hvx_silu_fast oracle
            // (at most a single +/-1 int8 rounding-boundary flip from HVX vs scalar f32 order):
            assert!(
                d_f16_dsp < 2e-3,
                "HVX 2-stage Q2 GLU kernel mismatch vs matched f16+dsp-act oracle on {label}: {d_f16_dsp:.6}"
            );
            // Matches hvx_gemv_bench Method 24 tolerance vs f32-xsc + exact tanh/exp CPU oracle:
            assert!(
                d_f32_exact < 1.5e-2,
                "HVX 2-stage Q2 GLU mismatch vs f32+exact CPU oracle on {label}: {d_f32_exact:.6}"
            );
        }
    }

    #[test]
    fn test_descriptor_packing_and_validation() {
        let mut md = 0u32;
        pack_mat_dtype(&mut md, 0, MAT_DTYPE_Q4_G32);
        pack_mat_dtype(&mut md, 1, MAT_DTYPE_Q3_G32);
        pack_mat_dtype(&mut md, 2, MAT_DTYPE_Q2_G32);
        pack_mat_dtype(&mut md, 3, MAT_DTYPE_Q2_G64);
        assert_eq!(mat_dtype_at(md, 0), MAT_DTYPE_Q4_G32);
        assert_eq!(mat_dtype_at(md, 1), MAT_DTYPE_Q3_G32);
        assert_eq!(mat_dtype_at(md, 2), MAT_DTYPE_Q2_G32);
        assert_eq!(mat_dtype_at(md, 3), MAT_DTYPE_Q2_G64);

        pack_mat_striped(&mut md, 0, true);
        pack_mat_striped(&mut md, 4, true);
        pack_mat_striped(&mut md, 8, true);
        assert!(mat_is_striped(md, 0));
        assert!(!mat_is_striped(md, 1));
        assert!(mat_is_striped(md, 4));
        assert!(mat_is_striped(md, 8));
        assert_eq!(mat_dtype_at(md, 0), MAT_DTYPE_Q4_G32);
        assert_eq!(mat_dtype_at(md, 3), MAT_DTYPE_Q2_G64);
        pack_mat_striped(&mut md, 4, false);
        assert!(!mat_is_striped(md, 4));

        // Striping eligibility matrix
        assert!(should_stripe_mat(MAT_DTYPE_Q4_G32, 2048, 1536));
        assert!(should_stripe_mat(MAT_DTYPE_Q4_G32, 6144, 2048));
        assert!(should_stripe_mat(MAT_DTYPE_Q4_G32, 10240, 2560));
        assert!(should_stripe_mat(MAT_DTYPE_Q4_G32, 1536, 6144));
        assert!(should_stripe_mat(MAT_DTYPE_Q4_G32, 2048, 4096));
        assert!(should_stripe_mat(MAT_DTYPE_Q4_G32, 2560, 9216));
        assert!(should_stripe_mat(MAT_DTYPE_Q4_G32, 2560, 10240));
        assert!(!should_stripe_mat(MAT_DTYPE_Q4_G32, 1024, 2048)); // rows < 1536
        assert!(!should_stripe_mat(MAT_DTYPE_Q4_G32, 256, 2560));  // PLE gate
        assert!(!should_stripe_mat(MAT_DTYPE_Q4_G32, 2560, 256));  // PLE proj
        assert!(should_stripe_mat(MAT_DTYPE_Q3_G32, 2048, 1536));
        assert!(should_stripe_mat(MAT_DTYPE_Q3_G32, 6144, 2048));
        assert!(should_stripe_mat(MAT_DTYPE_Q3_G32, 10240, 2560));
        assert!(!should_stripe_mat(MAT_DTYPE_Q3_G32, 2560, 4096)); // Q3 cols >= 4096 stays plain
        assert!(!should_stripe_mat(MAT_DTYPE_Q3_G32, 2560, 10240));
        assert!(!should_stripe_mat(MAT_DTYPE_Q2_G32, 6144, 2048));
        assert!(!should_stripe_mat(MAT_DTYPE_Q2_G64, 6144, 2048));

        // VTCM guard below VTCM_STRIPE_END_BYTES disables striping regardless of env
        assert!(!hvx_stripe_enabled(VTCM_STRIPE_END_BYTES - 1));
        assert!(!hvx_stripe_enabled(4 * 1024 * 1024));

        let mut hp = 0u32;
        pack_had_log2(&mut hp, 0, 6);
        pack_had_log2(&mut hp, 3, 7);
        assert_eq!(hp & 0xf, 6);
        assert_eq!((hp >> 12) & 0xf, 7);

        assert_eq!(validate_had_log2("ok0", 0, 256).unwrap(), 0);
        assert_eq!(validate_had_log2("ok6", 6, 2560).unwrap(), 6);
        assert_eq!(validate_had_log2("ok7", 7, 2560).unwrap(), 7);
        assert!(validate_had_log2("bad_val", 5, 2560).is_err());
        assert!(validate_had_log2("bad_cols", 7, 64).is_err());
        // cols % 512 == 256 would truncate the final 256 elements in DSP 16-group FWHT loops
        assert!(validate_had_log2("bad_cols_256", 6, 256).is_err());
        assert!(validate_had_log2("bad_cols_768", 7, 768).is_err());
        assert!(validate_had_log2("bad_cols_1792", 6, 1792).is_err());
        assert!(!should_stripe_mat(MAT_DTYPE_Q4_G32, 2048, 768));
        assert!(!should_stripe_mat(MAT_DTYPE_Q3_G32, 2048, 1792));
        assert_eq!(merge_group_had("g", "a", 6, "b", 6).unwrap(), 6);
        assert!(merge_group_had("g", "a", 6, "b", 7).is_err());
    }

    #[test]
    fn hvx_host_q4_stripe_kernels_match_legacy_bit_exact() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-q4-stripe")
            .output()
            .expect("run hvx_host_verify --self-test-q4-stripe");
        assert!(
            out.status.success(),
            "Q4 stripe self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("PASS: q4_stripe_hvx self-test"));
    }

    #[test]
    fn hvx_host_q3_stripe_kernels_match_legacy_bit_exact() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-q3-stripe")
            .output()
            .expect("run hvx_host_verify --self-test-q3-stripe");
        assert!(
            out.status.success(),
            "Q3 stripe self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("PASS: q3_stripe_hvx self-test"));
    }

    #[test]
    fn hvx_host_mtp_target_q4_legacy_and_striped_match_bit_exact() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-mtp-target")
            .output()
            .expect("run hvx_host_verify --self-test-mtp-target");
        assert!(
            out.status.success(),
            "MTP target Q4 self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("MTP_TARGET_Q4_SELF_TEST PASS"));
    }

    #[test]
    fn hvx_host_hmx_f16_pack_unpack_bit_exact() {
        let out = Command::new(build_hvx_host_verify())
            .arg("--self-test-hmx-f16")
            .output()
            .expect("run hvx_host_verify --self-test-hmx-f16");
        assert!(
            out.status.success(),
            "HMX FP16 pack/unpack self-test failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("PASS: hmx_f16 self-test"));
    }

    #[test]
    fn hvx_host_hmx_sim_driver_and_gemma4_prefill() {
        let dsp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dsp/aegon_dsp");
        let src = dsp_dir.join("hmx_host_sim_verify.c");
        let bin = std::env::temp_dir().join(format!(
            "aegon_hmx_host_sim_verify_{}",
            std::process::id()
        ));
        let status = Command::new("cc")
            .args([
                "-O0",
                "-pthread",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-Werror",
                "-I",
            ])
            .arg(&dsp_dir)
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .status()
            .expect("compile hmx_host_sim_verify.c");
        assert!(status.success(), "compiling hmx_host_sim_verify.c failed");

        let out = Command::new(&bin)
            .output()
            .expect("run hmx_host_sim_verify");
        let _ = std::fs::remove_file(&bin);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!("{stdout}");
        assert!(
            out.status.success(),
            "hmx_host_sim_verify failed:\n{stdout}\n{stderr}"
        );
        assert!(stdout.contains("PASS: hmx_host_sim_verify"));
    }

    fn stripe_q4_matrix_rows(src: &[u8], sc_off: usize, rows: usize, cols: usize) -> Vec<u8> {
        let mut dst = src.to_vec();
        let q_stride = cols / 2;
        let n_hvx = cols / 256;
        let n_blk32 = n_hvx / 4;
        for r in 0..rows {
            let s_row = &src[r * q_stride..(r + 1) * q_stride];
            let d_row = &mut dst[r * q_stride..(r + 1) * q_stride];
            let mut off = 0usize;
            for _ in 0..n_blk32 {
                let mut s_u32 = [0u32; 128];
                for i in 0..128 {
                    s_u32[i] = u32::from_le_bytes([
                        s_row[off + i * 4],
                        s_row[off + i * 4 + 1],
                        s_row[off + i * 4 + 2],
                        s_row[off + i * 4 + 3],
                    ]);
                }
                for g in 0..32 {
                    for w in 0..4 {
                        let di = w * 32 + g;
                        d_row[off + di * 4..off + di * 4 + 4]
                            .copy_from_slice(&s_u32[g * 4 + w].to_le_bytes());
                    }
                }
                off += 512;
            }
            if (n_hvx & 2) != 0 {
                let mut s_u32 = [0u32; 64];
                for i in 0..64 {
                    s_u32[i] = u32::from_le_bytes([
                        s_row[off + i * 4],
                        s_row[off + i * 4 + 1],
                        s_row[off + i * 4 + 2],
                        s_row[off + i * 4 + 3],
                    ]);
                }
                for g in 0..16 {
                    for w in 0..4 {
                        let di = w * 16 + g;
                        d_row[off + di * 4..off + di * 4 + 4]
                            .copy_from_slice(&s_u32[g * 4 + w].to_le_bytes());
                    }
                }
            }
        }
        // Scales untouched
        debug_assert_eq!(&src[sc_off..], &dst[sc_off..]);
        dst
    }

    fn dequant_q4_row_cpu(mat: &[u8], sc_off: usize, row: usize, cols: usize, scale_mult: f32) -> Vec<f32> {
        let n_g = cols / 32;
        let q_stride = cols / 2;
        let q_row = &mat[row * q_stride..(row + 1) * q_stride];
        let s_row = &mat[sc_off + row * n_g * 2..sc_off + (row + 1) * n_g * 2];
        let mut out = vec![0.0f32; cols];
        for g in 0..n_g {
            let sc = aegon_core::quant::f16_to_f32(u16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]));
            let q = &q_row[g * 16..(g + 1) * 16];
            for j in 0..16 {
                let q0 = (q[j] & 0x0f) as i32 - 8;
                let q1 = (q[j] >> 4) as i32 - 8;
                out[g * 32 + j] = (q0 as f32 * sc) * scale_mult;
                out[g * 32 + j + 16] = (q1 as f32 * sc) * scale_mult;
            }
        }
        out
    }

    #[test]
    fn hvx_host_gemma4_npu_drafter_matches_cpu_over_200_tokens_all_scenarios() {
        use std::collections::HashMap;
        use std::sync::Arc;
        use aegon_core::config::LayerType;
        use aegon_core::handoff::f32_to_f16_fast;
        use aegon_core::mtp::{MtpDrafter, MtpQuantFormat};
        use aegon_core::mtp_weights::{
            SafetensorDtype, SafetensorsFile, encode_safetensors, q8_g32_total_bytes,
        };
        use aegon_core::quant::{q4_g32_scales_offset, quantize_matrix_q4_g32};
        use aegon_cpu::mtp_gemma4::{FastGemma4MtpDrafter, Gemma4EmbedSource, Gemma4MtpConfig};
        use crate::gemma4_dsp::pack_linear_f16_to_hvx_vhf;
        use crate::mtp_gemma4_dsp::{
            Gemma4MtpSlabLayout, compute_gemma4_mtp_inv_freq, fill_gemma4_mtp_rope_cs,
            pack_gemma4_mtp_head_q8_into, pack_gemma4_mtp_trunk_into,
        };

        let bh = 512usize;
        let h = 256usize;
        let inter = 512usize;
        let nh = 4usize;
        let n_kv = 2usize;
        let hd_s = 64usize;
        let hd_f = 128usize;
        let vocab = 512usize;
        let num_centroids = 16usize;
        let per_c = vocab / num_centroids;
        let top_k = 4usize;
        let sliding_window = 16usize;
        let sw_cap = 20usize; // sliding_window + 4 => room for rollback + wrap!
        let fl_cap = 96usize;

        let cfg = Gemma4MtpConfig {
            backbone_hidden_size: bh,
            hidden_size: h,
            intermediate_size: inter,
            vocab_size: vocab,
            num_hidden_layers: 4,
            num_attention_heads: nh,
            num_key_value_heads: n_kv,
            head_dim: hd_s,
            global_head_dim: hd_f,
            sliding_window,
            rms_norm_eps: 1e-6,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 0.25,
            layer_types: vec![
                LayerType::Sliding,
                LayerType::Sliding,
                LayerType::Sliding,
                LayerType::Full,
            ],
            use_ordered_embeddings: true,
            num_centroids,
            centroid_intermediate_top_k: top_k,
        };

        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        let mut next_f = |scale: f32| -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u = ((rng >> 11) as f32) / ((1u64 << 53) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let mut gen_f32_bytes = |n: usize, scale: f32, bias: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&(next_f(scale) + bias).to_le_bytes());
            }
            out
        };

        // Synthetic Gemma 4 safetensors with non-trivial token_ordering permutation
        let mut owned_tensors: Vec<(String, SafetensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
        owned_tensors.push(("pre_projection.weight".into(), SafetensorDtype::F32, vec![h, 2 * bh], gen_f32_bytes(h * 2 * bh, 0.08, 0.0)));
        owned_tensors.push(("post_projection.weight".into(), SafetensorDtype::F32, vec![bh, h], gen_f32_bytes(bh * h, 0.08, 0.0)));
        owned_tensors.push(("model.norm.weight".into(), SafetensorDtype::F32, vec![h], gen_f32_bytes(h, 0.1, 1.0)));
        owned_tensors.push(("model.embed_tokens.weight".into(), SafetensorDtype::F32, vec![vocab, h], gen_f32_bytes(vocab * h, 0.22, 0.0)));
        owned_tensors.push(("masked_embedding.centroids.weight".into(), SafetensorDtype::F32, vec![num_centroids, h], gen_f32_bytes(num_centroids * h, 0.18, 0.0)));
        let ord: Vec<u32> = (0..vocab as u32).map(|i| (i * 37 + 11) % vocab as u32).collect();
        let ord_bytes: Vec<u8> = ord.iter().flat_map(|v| (*v as i64).to_le_bytes()).collect();
        owned_tensors.push(("masked_embedding.token_ordering".into(), SafetensorDtype::I64, vec![vocab], ord_bytes));

        for l in 0..4usize {
            let p = format!("model.layers.{l}");
            let hd = cfg.layer_head_dim(l);
            let q_dim = nh * hd;
            let lsc = if l == 3 { 0.85f32 } else { 1.0f32 };
            owned_tensors.push((format!("{p}.layer_scalar"), SafetensorDtype::F32, vec![1], lsc.to_le_bytes().to_vec()));
            owned_tensors.push((format!("{p}.input_layernorm.weight"), SafetensorDtype::F32, vec![h], gen_f32_bytes(h, 0.1, 1.0)));
            owned_tensors.push((format!("{p}.self_attn.q_proj.weight"), SafetensorDtype::F32, vec![q_dim, h], gen_f32_bytes(q_dim * h, 0.08, 0.0)));
            owned_tensors.push((format!("{p}.self_attn.q_norm.weight"), SafetensorDtype::F32, vec![hd], gen_f32_bytes(hd, 0.1, 1.0)));
            owned_tensors.push((format!("{p}.self_attn.o_proj.weight"), SafetensorDtype::F32, vec![h, q_dim], gen_f32_bytes(h * q_dim, 0.08, 0.0)));
            owned_tensors.push((format!("{p}.post_attention_layernorm.weight"), SafetensorDtype::F32, vec![h], gen_f32_bytes(h, 0.1, 1.0)));
            owned_tensors.push((format!("{p}.pre_feedforward_layernorm.weight"), SafetensorDtype::F32, vec![h], gen_f32_bytes(h, 0.1, 1.0)));
            owned_tensors.push((format!("{p}.mlp.gate_proj.weight"), SafetensorDtype::F32, vec![inter, h], gen_f32_bytes(inter * h, 0.08, 0.0)));
            owned_tensors.push((format!("{p}.mlp.up_proj.weight"), SafetensorDtype::F32, vec![inter, h], gen_f32_bytes(inter * h, 0.08, 0.0)));
            owned_tensors.push((format!("{p}.mlp.down_proj.weight"), SafetensorDtype::F32, vec![h, inter], gen_f32_bytes(h * inter, 0.08, 0.0)));
            owned_tensors.push((format!("{p}.post_feedforward_layernorm.weight"), SafetensorDtype::F32, vec![h], gen_f32_bytes(h, 0.1, 1.0)));
        }

        let refs: Vec<(&str, SafetensorDtype, &[usize], &[u8])> = owned_tensors
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        let st = Arc::new(SafetensorsFile::from_bytes(encode_safetensors(&refs)).unwrap());

        // Target Q4_G32 lm_head (both legacy and striped layouts!)
        let mut lm_f32 = vec![0.0f32; vocab * bh];
        for v in &mut lm_f32 {
            *v = next_f(0.12);
        }
        let lm_legacy = quantize_matrix_q4_g32(&lm_f32, vocab, bh);
        let lm_sc_off = q4_g32_scales_offset(vocab, bh);
        let lm_striped = stripe_q4_matrix_rows(&lm_legacy, lm_sc_off, vocab, bh);
        let embed_scale = (bh as f32).sqrt();

        // CPU embed table matches exact Q4-dequantized target rows * sqrt(bh)
        let mut embed_map = HashMap::with_capacity(vocab);
        for tok in 0..vocab {
            embed_map.insert(tok as u32, dequant_q4_row_cpu(&lm_legacy, lm_sc_off, tok, bh, embed_scale));
        }

        // Pack NPU trunk slab + cluster-ordered Q8 head once (shared across 2 independent sessions!)
        let layout = Gemma4MtpSlabLayout::compute(&cfg).unwrap();
        let mut slab = vec![0u8; layout.total_bytes];
        let (layer_scalars, token_ordering) =
            pack_gemma4_mtp_trunk_into(&st, &cfg, &layout, 2, &mut slab).unwrap();
        let mut head = vec![0u8; q8_g32_total_bytes(vocab, h)];
        let head_sc_off =
            pack_gemma4_mtp_head_q8_into(&st, vocab, h, &token_ordering, 2, &mut head).unwrap();
        let (inv_s, inv_f) = compute_gemma4_mtp_inv_freq(&cfg);

        // Build 2 independent CPU drafters + 2 independent Vhf target KV caches (Session A & Session B)
        let mk_cpu = || {
            FastGemma4MtpDrafter::from_parts(
                cfg.clone(),
                Arc::clone(&st),
                Gemma4EmbedSource::Table {
                    hidden_size: bh,
                    entries: embed_map.clone(),
                    fallback: vec![0.0f32; bh],
                },
                MtpQuantFormat::Q8G32,
                fl_cap,
                1,
            )
            .unwrap()
        };
        let mut cpu_a = mk_cpu();
        let mut cpu_b = mk_cpu();

        let sw_plane = n_kv * sw_cap * hd_s * 2;
        let fl_plane = n_kv * fl_cap * hd_f * 2;
        let sw_k_off = 0usize;
        let sw_v_off = sw_plane;
        let fl_k_off = sw_plane * 2;
        let fl_v_off = sw_plane * 2 + fl_plane;
        let kv_total = fl_v_off + fl_plane;
        let mut kv_a = vec![0u8; kv_total];
        let mut kv_b = vec![0u8; kv_total];

        let push_kv = |cpu: &mut FastGemma4MtpDrafter, kv_buf: &mut [u8], pos0: usize, n: usize, salt: u64| {
            let mut sk = vec![0.0f32; n * n_kv * hd_s];
            let mut sv = vec![0.0f32; n * n_kv * hd_s];
            let mut fk = vec![0.0f32; n * n_kv * hd_f];
            let mut fv = vec![0.0f32; n * n_kv * hd_f];
            for t in 0..n {
                let p = pos0 + t;
                let s_slot = p % sw_cap;
                for kh in 0..n_kv {
                    let mut sk_f16 = vec![0u16; hd_s];
                    let mut sv_f16 = vec![0u16; hd_s];
                    for d in 0..hd_s {
                        let a = ((p * 17 + kh * 31 + d * 7 + salt as usize) as f32 * 0.13).sin() * 0.6;
                        let b = ((p * 23 + kh * 19 + d * 11 + salt as usize) as f32 * 0.17).cos() * 0.6;
                        let ah = f32_to_f16_fast(a);
                        let bh_v = f32_to_f16_fast(b);
                        sk_f16[d] = ah;
                        sv_f16[d] = bh_v;
                        sk[(t * n_kv + kh) * hd_s + d] = aegon_core::quant::f16_to_f32(ah);
                        sv[(t * n_kv + kh) * hd_s + d] = aegon_core::quant::f16_to_f32(bh_v);
                    }
                    let k_off = sw_k_off + (kh * sw_cap + s_slot) * hd_s * 2;
                    let v_off = sw_v_off + (kh * sw_cap + s_slot) * hd_s * 2;
                    pack_linear_f16_to_hvx_vhf(&sk_f16, &mut kv_buf[k_off..k_off + hd_s * 2]);
                    pack_linear_f16_to_hvx_vhf(&sv_f16, &mut kv_buf[v_off..v_off + hd_s * 2]);

                    let mut fk_f16 = vec![0u16; hd_f];
                    let mut fv_f16 = vec![0u16; hd_f];
                    for d in 0..hd_f {
                        let a = ((p * 13 + kh * 29 + d * 5 + salt as usize) as f32 * 0.11).sin() * 0.55;
                        let b = ((p * 19 + kh * 37 + d * 3 + salt as usize) as f32 * 0.19).cos() * 0.55;
                        let ah = f32_to_f16_fast(a);
                        let bh_v = f32_to_f16_fast(b);
                        fk_f16[d] = ah;
                        fv_f16[d] = bh_v;
                        fk[(t * n_kv + kh) * hd_f + d] = aegon_core::quant::f16_to_f32(ah);
                        fv[(t * n_kv + kh) * hd_f + d] = aegon_core::quant::f16_to_f32(bh_v);
                    }
                    let fk_b = fl_k_off + (kh * fl_cap + p) * hd_f * 2;
                    let fv_b = fl_v_off + (kh * fl_cap + p) * hd_f * 2;
                    pack_linear_f16_to_hvx_vhf(&fk_f16, &mut kv_buf[fk_b..fk_b + hd_f * 2]);
                    pack_linear_f16_to_hvx_vhf(&fv_f16, &mut kv_buf[fv_b..fv_b + hd_f * 2]);
                }
            }
            cpu.push_kv_range(pos0, pos0 + n, &sk, &sv, &fk, &fv).unwrap();
        };

        // Poison rolled-back slots [kv_len .. kv_len + 3) with f16 NaN (0x7E00) so reading them explodes!
        let poison_rollback = |kv_buf: &mut [u8], kv_len: usize| {
            let nan_s = vec![0x7E00u16; hd_s];
            let nan_f = vec![0x7E00u16; hd_f];
            for off in 0..3usize {
                let p = kv_len + off;
                if p >= fl_cap {
                    continue;
                }
                let s_slot = p % sw_cap;
                for kh in 0..n_kv {
                    let k_off = sw_k_off + (kh * sw_cap + s_slot) * hd_s * 2;
                    let v_off = sw_v_off + (kh * sw_cap + s_slot) * hd_s * 2;
                    pack_linear_f16_to_hvx_vhf(&nan_s, &mut kv_buf[k_off..k_off + hd_s * 2]);
                    pack_linear_f16_to_hvx_vhf(&nan_s, &mut kv_buf[v_off..v_off + hd_s * 2]);
                    let fk_b = fl_k_off + (kh * fl_cap + p) * hd_f * 2;
                    let fv_b = fl_v_off + (kh * fl_cap + p) * hd_f * 2;
                    pack_linear_f16_to_hvx_vhf(&nan_f, &mut kv_buf[fk_b..fk_b + hd_f * 2]);
                    pack_linear_f16_to_hvx_vhf(&nan_f, &mut kv_buf[fv_b..fv_b + hd_f * 2]);
                }
            }
        };

        let bin = build_hvx_host_verify();
        let run_npu_emu = |kv_buf: &[u8], kv_len: usize, tok: u32, hidden: &[f32], k_max: usize, lm_layout: u32| -> (Vec<u32>, Vec<f32>) {
            let lm_buf = if lm_layout == 1 { &lm_striped } else { &lm_legacy };
            let mut rope = vec![0.0f32; hd_s + hd_f];
            fill_gemma4_mtp_rope_cs(kv_len, &inv_s, &inv_f, &mut rope);

            let mut hdr_u32: Vec<u32> = Vec::new();
            hdr_u32.extend_from_slice(&[
                lm_layout,
                1u32,
                bh as u32,
                h as u32,
                inter as u32,
                4u32,
                nh as u32,
                n_kv as u32,
                hd_s as u32,
                hd_f as u32,
                sliding_window as u32,
                vocab as u32,
                num_centroids as u32,
                top_k as u32,
                per_c as u32,
                k_max as u32,
                tok,
                kv_len as u32,
                sw_cap as u32,
                fl_cap as u32,
                sw_k_off as u32,
                sw_v_off as u32,
                fl_k_off as u32,
                fl_v_off as u32,
                cfg.rms_norm_eps.to_bits(),
                embed_scale.to_bits(),
                slab.len() as u32,
                head.len() as u32,
                head_sc_off as u32,
                layout.token_ordering_off,
                lm_buf.len() as u32,
                lm_sc_off as u32,
                kv_buf.len() as u32,
                layout.pre_qs_off,
                layout.pre_sc_off,
                layout.post_qs_off,
                layout.post_sc_off,
                layout.final_norm_off,
                layout.centroids_qs_off,
                layout.centroids_sc_off,
            ]);
            for l in 0..8usize {
                if l < layout.layers.len() {
                    let lo = &layout.layers[l];
                    hdr_u32.extend_from_slice(&[
                        u32::from(lo.is_sliding),
                        lo.head_dim as u32,
                        layer_scalars[l].to_bits(),
                        lo.in_ln_off,
                        lo.q_qs_off,
                        lo.q_sc_off,
                        lo.q_norm_off,
                        lo.o_qs_off,
                        lo.o_sc_off,
                        lo.post_attn_ln_off,
                        lo.pre_ffn_ln_off,
                        lo.gate_qs_off,
                        lo.gate_sc_off,
                        lo.up_qs_off,
                        lo.up_sc_off,
                        lo.down_qs_off,
                        lo.down_sc_off,
                        lo.post_ffn_ln_off,
                    ]);
                } else {
                    hdr_u32.extend_from_slice(&[0u32; 18]);
                }
            }

            let mut child = Command::new(bin)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn hvx_host_verify op7");
            {
                let mut stdin = child.stdin.take().unwrap();
                stdin.write_all(&7u32.to_le_bytes()).unwrap();
                for w in &hdr_u32 {
                    stdin.write_all(&w.to_le_bytes()).unwrap();
                }
                stdin.write_all(&slab).unwrap();
                stdin.write_all(&head).unwrap();
                stdin.write_all(lm_buf).unwrap();
                stdin.write_all(kv_buf).unwrap();
                for f in hidden {
                    stdin.write_all(&f.to_le_bytes()).unwrap();
                }
                for f in &rope {
                    stdin.write_all(&f.to_le_bytes()).unwrap();
                }
            }
            let out = child.wait_with_output().expect("wait op7");
            assert!(out.status.success(), "op7 failed: {}", String::from_utf8_lossy(&out.stderr));
            let b = &out.stdout;
            let prod = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
            let mut toks = Vec::with_capacity(prod);
            let mut probs = Vec::with_capacity(prod);
            for i in 0..prod {
                let o = 4 + i * 4;
                toks.push(u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]));
            }
            for i in 0..prod {
                let o = 4 + prod * 4 + i * 4;
                probs.push(f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]));
            }
            (toks, probs)
        };

        // Drive 75 rounds x K=3 = 225 drafted tokens across:
        // short ctx, window wrap (pos up to 52 > sw_cap=20), poisoned rollback, reset, 2 sessions, legacy & striped!
        let mut total_toks = 0usize;
        let mut matched_toks = 0usize;
        let mut step0_matched = 0usize;
        let mut mismatch_prob_max = 0.0f32;
        let mut pos_a = 0usize;
        let mut pos_b = 0usize;

        for round in 0..75usize {
            // Reset Session A at round 45 and re-grow from 0
            if round == 45 {
                cpu_a.reset();
                kv_a.fill(0);
                pos_a = 0;
            }
            // Interleave Session A (grows through short -> window wrap -> rollback) and Session B (separate context)
            let use_b = (round % 3) == 2;
            let (cpu, kv_buf, pos, salt) = if use_b {
                if pos_b < 24 {
                    let add = 1 + (round % 2);
                    push_kv(&mut cpu_b, &mut kv_b, pos_b, add, 777);
                    pos_b += add;
                }
                (&mut cpu_b, &mut kv_b, pos_b, 777u64)
            } else {
                if pos_a < 54 {
                    let add = if pos_a == 0 { 1 } else { 1 + (round % 3) };
                    let add = add.min(54 - pos_a);
                    push_kv(&mut cpu_a, &mut kv_a, pos_a, add, 101);
                    pos_a += add;
                }
                (&mut cpu_a, &mut kv_a, pos_a, 101u64)
            };
            // Always poison rolled-back slots [pos .. pos+3) to prove zero OOB / rollback reads!
            poison_rollback(kv_buf, pos);

            let hidden: Vec<f32> = (0..bh)
                .map(|d| ((round * 29 + d * 7 + salt as usize) as f32 * 0.09).sin() * 0.9)
                .collect();
            let last_tok = ((round * 19 + 5) % vocab) as u32;

            let (mut cpu_toks, mut cpu_probs) = (Vec::new(), Vec::new());
            cpu.draft(last_tok, &hidden, 3, &mut cpu_toks, &mut cpu_probs).unwrap();
            let (npu_toks, npu_probs) = run_npu_emu(kv_buf, pos, last_tok, &hidden, 3, 0);

            // Verify legacy == striped bit-for-bit on every 5th round!
            if round % 5 == 0 {
                let (str_toks, str_probs) = run_npu_emu(kv_buf, pos, last_tok, &hidden, 3, 1);
                assert_eq!(npu_toks, str_toks, "Gemma4 striped vs legacy token mismatch at round {round}");
                for (a, b) in npu_probs.iter().zip(&str_probs) {
                    assert_eq!(a.to_bits(), b.to_bits(), "Gemma4 striped vs legacy prob mismatch at round {round}");
                }
            }

            assert_eq!(npu_toks.len(), 3);
            if npu_toks[0] == cpu_toks[0] {
                step0_matched += 1;
            } else {
                mismatch_prob_max = mismatch_prob_max.max((npu_probs[0] - cpu_probs[0]).abs());
            }
            for i in 0..3 {
                assert!(npu_probs[i].is_finite() && npu_probs[i] > 0.0 && npu_probs[i] <= 1.0);
                total_toks += 1;
                if npu_toks[i] == cpu_toks[i] {
                    matched_toks += 1;
                }
            }
        }

        let rate = 100.0 * matched_toks as f64 / total_toks as f64;
        eprintln!(
            "GEMMA4 NPU-EMU vs CPU PARITY: {matched_toks}/{total_toks} ({rate:.2}%), step0={step0_matched}/75, max_prob_diff_on_step0_tie={mismatch_prob_max:.5}"
        );
        assert!(total_toks >= 200);
        assert!(
            rate >= 90.0 && mismatch_prob_max < 0.01,
            "Gemma4 NPU-emu vs CPU mismatch: {matched_toks}/{total_toks} ({rate:.2}%), prob_diff={mismatch_prob_max}"
        );
    }

    #[test]
    fn hvx_host_qwen35_q8_npu_drafter_matches_cpu_over_200_tokens_all_scenarios() {
        use std::collections::HashMap;
        use aegon_core::mtp::{MtpDrafter, MtpQuantFormat};
        use aegon_core::mtp_weights::{SafetensorDtype, SafetensorsFile, encode_safetensors};
        use aegon_core::quant::{q4_g32_scales_offset, quantize_matrix_q4_g32};
        use aegon_cpu::mtp_gemma4::QuantMatrix;
        use aegon_cpu::mtp_qwen35::{FastQwen35MtpDrafter, Qwen35HeadSource, Qwen35MtpConfig};
        use crate::mtp_qwen35_dsp::{MtpSlabLayout, fill_mtp_rope_cs, pack_mtp_weight_slab_into};

        let hs = 256usize;
        let inter = 512usize;
        let nh = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let rot = 32usize;
        let q_dim = nh * hd;
        let kv_dim = n_kv * hd;
        let vocab = 512usize;
        // FastQwen35MtpDrafter::Standalone evaluates full head_mat.rows; match shortlist_n = vocab here,
        // and separately verify shortlist_n < vocab + extra_ids legacy==striped equivalence below.
        let shortlist_n = vocab;
        let kv_cap = 96usize;
        let extra_ids: Vec<u32> = Vec::new();

        let cfg = Qwen35MtpConfig {
            hidden_size: hs,
            intermediate_size: inter,
            vocab_size: vocab,
            num_attention_heads: nh,
            num_key_value_heads: n_kv,
            head_dim: hd,
            rotary_dim: rot,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
        };

        let mut rng = 0xCAFE_BABE_1357_2469u64;
        let mut next_f = |scale: f32| -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u = ((rng >> 11) as f32) / ((1u64 << 53) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let mut gen_f32_bytes = |n: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&next_f(scale).to_le_bytes());
            }
            out
        };

        let owned_tensors: Vec<(&str, SafetensorDtype, Vec<usize>, Vec<u8>)> = vec![
            ("mtp.pre_fc_norm_embedding.weight", SafetensorDtype::F32, vec![hs], gen_f32_bytes(hs, 0.1)),
            ("mtp.pre_fc_norm_hidden.weight", SafetensorDtype::F32, vec![hs], gen_f32_bytes(hs, 0.1)),
            ("mtp.layers.0.input_layernorm.weight", SafetensorDtype::F32, vec![hs], gen_f32_bytes(hs, 0.1)),
            ("mtp.layers.0.self_attn.q_norm.weight", SafetensorDtype::F32, vec![hd], gen_f32_bytes(hd, 0.1)),
            ("mtp.layers.0.self_attn.k_norm.weight", SafetensorDtype::F32, vec![hd], gen_f32_bytes(hd, 0.1)),
            ("mtp.layers.0.post_attention_layernorm.weight", SafetensorDtype::F32, vec![hs], gen_f32_bytes(hs, 0.1)),
            ("mtp.norm.weight", SafetensorDtype::F32, vec![hs], gen_f32_bytes(hs, 0.1)),
            ("mtp.fc.weight", SafetensorDtype::F32, vec![hs, 2 * hs], gen_f32_bytes(hs * 2 * hs, 0.08)),
            ("mtp.layers.0.self_attn.q_proj.weight", SafetensorDtype::F32, vec![q_dim * 2, hs], gen_f32_bytes(q_dim * 2 * hs, 0.08)),
            ("mtp.layers.0.self_attn.k_proj.weight", SafetensorDtype::F32, vec![kv_dim, hs], gen_f32_bytes(kv_dim * hs, 0.08)),
            ("mtp.layers.0.self_attn.v_proj.weight", SafetensorDtype::F32, vec![kv_dim, hs], gen_f32_bytes(kv_dim * hs, 0.08)),
            ("mtp.layers.0.self_attn.o_proj.weight", SafetensorDtype::F32, vec![hs, q_dim], gen_f32_bytes(hs * q_dim, 0.08)),
            ("mtp.layers.0.mlp.gate_proj.weight", SafetensorDtype::F32, vec![inter, hs], gen_f32_bytes(inter * hs, 0.08)),
            ("mtp.layers.0.mlp.up_proj.weight", SafetensorDtype::F32, vec![inter, hs], gen_f32_bytes(inter * hs, 0.08)),
            ("mtp.layers.0.mlp.down_proj.weight", SafetensorDtype::F32, vec![hs, inter], gen_f32_bytes(hs * inter, 0.08)),
        ];
        let refs: Vec<(&str, SafetensorDtype, &[usize], &[u8])> = owned_tensors
            .iter()
            .map(|(n, dt, sh, b)| (*n, *dt, sh.as_slice(), b.as_slice()))
            .collect();
        let st = SafetensorsFile::from_bytes(encode_safetensors(&refs)).unwrap();

        // Target Q4_G32 lm_head (legacy + striped)
        let mut lm_f32 = vec![0.0f32; vocab * hs];
        for v in &mut lm_f32 {
            *v = next_f(0.18);
        }
        let lm_legacy = quantize_matrix_q4_g32(&lm_f32, vocab, hs);
        let lm_sc_off = q4_g32_scales_offset(vocab, hs);
        let lm_striped = stripe_q4_matrix_rows(&lm_legacy, lm_sc_off, vocab, hs);

        let lm_bytes_f32: Vec<u8> = lm_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
        let lm_st = SafetensorsFile::from_bytes(encode_safetensors(&[(
            "lm_head.weight",
            SafetensorDtype::F32,
            &[vocab, hs],
            &lm_bytes_f32,
        )]))
        .unwrap();

        let mut embed_map = HashMap::with_capacity(vocab);
        for tok in 0..vocab {
            embed_map.insert(tok as u32, dequant_q4_row_cpu(&lm_legacy, lm_sc_off, tok, hs, 1.0));
        }

        let mk_cpu = || {
            let head_mat = QuantMatrix::from_safetensors(
                &lm_st,
                "lm_head.weight",
                vocab,
                hs,
                MtpQuantFormat::Q4G32,
                1,
            )
            .unwrap();
            let mut d = FastQwen35MtpDrafter::from_parts(
                cfg.clone(),
                &st,
                Qwen35HeadSource::Standalone {
                    hidden_size: hs,
                    entries: embed_map.clone(),
                    fallback: vec![0.0f32; hs],
                    head_mat,
                },
                MtpQuantFormat::Q8G32,
                shortlist_n,
                kv_cap,
                1,
            )
            .unwrap();
            for &t in &extra_ids {
                d.record_history_token(t);
            }
            d
        };
        let mut cpu_a = mk_cpu();
        let mut cpu_b = mk_cpu();

        // Pack REAL NPU Q8_G32 weight slab
        let layout = MtpSlabLayout::compute(&cfg, MtpQuantFormat::Q8G32).unwrap();
        let mut slab = vec![0u8; layout.total_bytes];
        pack_mtp_weight_slab_into(&st, &cfg, MtpQuantFormat::Q8G32, &layout, 2, &mut slab).unwrap();

        let kv_v_off = n_kv * kv_cap * hd * 2;
        let kv_bytes = kv_v_off * 2;
        let mut kv_a = vec![0u8; kv_bytes];
        let mut kv_b = vec![0u8; kv_bytes];
        let half_rot = rot / 2;
        let inv_freq: Vec<f32> = (0..half_rot)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / rot as f32))
            .collect();

        let bin = build_hvx_host_verify();
        let run_q35_npu = |kv_buf: &mut Vec<u8>,
                           kv_len0: usize,
                           ctoks: &[u32],
                           chiddens: &[f32],
                           last_tok: u32,
                           last_hidden: &[f32],
                           k_max: usize,
                           cur_extra_ids: &[u32],
                           lm_layout: u32|
         -> (Vec<u32>, Vec<f32>, usize) {
            let lm_buf = if lm_layout == 1 { &lm_striped } else { &lm_legacy };
            let n_commit = ctoks.len();
            let need_cs = n_commit + k_max;
            let mut rope_cs = vec![0.0f32; need_cs * 128];
            for i in 0..need_cs {
                fill_mtp_rope_cs(&inv_freq, kv_len0 + i, &mut rope_cs[i * 128..(i + 1) * 128]);
            }
            let hdr: [u32; 44] = [
                lm_layout,
                hs as u32,
                inter as u32,
                nh as u32,
                n_kv as u32,
                hd as u32,
                rot as u32,
                vocab as u32,
                shortlist_n as u32,
                kv_cap as u32,
                kv_len0 as u32,
                n_commit as u32,
                k_max as u32,
                cur_extra_ids.len() as u32,
                last_tok,
                cfg.rms_norm_eps.to_bits(),
                slab.len() as u32,
                lm_buf.len() as u32,
                lm_sc_off as u32,
                kv_buf.len() as u32,
                kv_v_off as u32,
                layout.pre_fc_norm_e_off,
                layout.pre_fc_norm_h_off,
                layout.input_ln_off,
                layout.q_norm_off,
                layout.k_norm_off,
                layout.post_attn_ln_off,
                layout.final_norm_off,
                layout.fc_qs_off,
                layout.fc_sc_off,
                layout.q_qs_off,
                layout.q_sc_off,
                layout.k_qs_off,
                layout.k_sc_off,
                layout.v_qs_off,
                layout.v_sc_off,
                layout.o_qs_off,
                layout.o_sc_off,
                layout.gate_qs_off,
                layout.gate_sc_off,
                layout.up_qs_off,
                layout.up_sc_off,
                layout.down_qs_off,
                layout.down_sc_off,
            ];

            let mut child = Command::new(bin)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn hvx_host_verify op8");
            {
                let mut stdin = child.stdin.take().unwrap();
                stdin.write_all(&8u32.to_le_bytes()).unwrap();
                for w in &hdr {
                    stdin.write_all(&w.to_le_bytes()).unwrap();
                }
                stdin.write_all(&slab).unwrap();
                stdin.write_all(lm_buf).unwrap();
                stdin.write_all(kv_buf).unwrap();
                for t in ctoks {
                    stdin.write_all(&t.to_le_bytes()).unwrap();
                }
                for f in chiddens {
                    stdin.write_all(&f.to_le_bytes()).unwrap();
                }
                if k_max > 0 {
                    for f in last_hidden {
                        stdin.write_all(&f.to_le_bytes()).unwrap();
                    }
                }
                for f in &rope_cs {
                    stdin.write_all(&f.to_le_bytes()).unwrap();
                }
                for e in cur_extra_ids {
                    stdin.write_all(&e.to_le_bytes()).unwrap();
                }
            }
            let out = child.wait_with_output().expect("wait op8");
            assert!(out.status.success(), "op8 failed: {}", String::from_utf8_lossy(&out.stderr));
            let b = &out.stdout;
            let prod = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
            let ckv = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
            let mut toks = Vec::with_capacity(prod);
            let mut probs = Vec::with_capacity(prod);
            let mut off = 8usize;
            for _ in 0..prod {
                toks.push(u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]));
                off += 4;
            }
            for _ in 0..prod {
                probs.push(f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]));
                off += 4;
            }
            kv_buf.copy_from_slice(&b[off..off + kv_bytes]);
            (toks, probs, ckv)
        };

        let mut total_toks = 0usize;
        let mut matched_toks = 0usize;
        let mut step0_matched = 0usize;
        let mut mismatch_prob_max = 0.0f32;
        let mut kv_len_a = 0usize;
        let mut kv_len_b = 0usize;

        // 70 rounds x K=3 = 210 drafted tokens across commits, rollback, reset, 2 sessions, legacy & striped
        for round in 0..70usize {
            if round == 40 {
                cpu_a.reset();
                for &t in &extra_ids {
                    cpu_a.record_history_token(t);
                }
                kv_a.fill(0);
                kv_len_a = 0;
            }
            let use_b = (round % 3) == 2;
            let (cpu, kv_buf, kv_len, salt) = if use_b {
                (&mut cpu_b, &mut kv_b, &mut kv_len_b, 999usize)
            } else {
                (&mut cpu_a, &mut kv_a, &mut kv_len_a, 111usize)
            };

            let mut ctoks = Vec::new();
            let mut chid = Vec::new();
            if *kv_len + 6 < kv_cap {
                let nc = if *kv_len == 0 { 3 } else { 1 };
                for c in 0..nc {
                    ctoks.push(((round * 13 + c * 7 + salt) % vocab) as u32);
                    for d in 0..hs {
                        chid.push(((round * 17 + c * 23 + d * 5 + salt) as f32 * 0.11).sin() * 0.8);
                    }
                }
                cpu.commit(&ctoks, &chid).unwrap();
            }

            let last_tok = ((round * 31 + 3 + salt) % vocab) as u32;
            let last_h: Vec<f32> = (0..hs)
                .map(|d| ((round * 23 + d * 13 + salt) as f32 * 0.07).cos() * 0.85)
                .collect();

            let (mut cpu_toks, mut cpu_probs) = (Vec::new(), Vec::new());
            cpu.draft(last_tok, &last_h, 3, &mut cpu_toks, &mut cpu_probs).unwrap();
            let cur_extra = cpu.extra_ids().to_vec();
            // Rollback both CPU and NPU KV back to committed slot (ignoring speculative draft slots 1..2!)
            let kv_before = *kv_len;
            let mut kv_snap_for_stripe = kv_buf.clone();
            let (npu_toks, npu_probs, committed_kv) =
                run_q35_npu(kv_buf, kv_before, &ctoks, &chid, last_tok, &last_h, 3, &cur_extra, 0);
            assert_eq!(committed_kv, kv_before + ctoks.len() + 1);

            if round % 5 == 0 {
                let (str_toks, str_probs, str_ckv) = run_q35_npu(
                    &mut kv_snap_for_stripe,
                    kv_before,
                    &ctoks,
                    &chid,
                    last_tok,
                    &last_h,
                    3,
                    &cur_extra,
                    1,
                );
                assert_eq!(str_ckv, committed_kv);
                assert_eq!(npu_toks, str_toks, "Qwen3.5 Q8 striped vs legacy token mismatch at round {round}");
                for (a, b) in npu_probs.iter().zip(&str_probs) {
                    assert_eq!(a.to_bits(), b.to_bits(), "Qwen3.5 Q8 striped vs legacy prob mismatch at round {round}");
                }
            }

            // Simulate verify rollback: keep only `committed_kv - 1` (discard draft slots & poison them with NaN!)
            let keep = kv_before + ctoks.len();
            cpu.rollback(keep);
            *kv_len = keep;
            for off in 0..3usize {
                let p = keep + off;
                if p < kv_cap {
                    for kh in 0..n_kv {
                        let o = (kh * kv_cap + p) * hd * 2;
                        kv_buf[o..o + hd * 2].fill(0x7E);
                        kv_buf[kv_v_off + o..kv_v_off + o + hd * 2].fill(0x7E);
                    }
                }
            }

            assert_eq!(npu_toks.len(), 3);
            if npu_toks[0] == cpu_toks[0] {
                step0_matched += 1;
            } else {
                mismatch_prob_max = mismatch_prob_max.max((npu_probs[0] - cpu_probs[0]).abs());
            }
            for i in 0..3 {
                assert!(npu_probs[i].is_finite() && npu_probs[i] > 0.0 && npu_probs[i] <= 1.0);
                total_toks += 1;
                if npu_toks[i] == cpu_toks[i] {
                    matched_toks += 1;
                }
            }
        }

        let rate = 100.0 * matched_toks as f64 / total_toks as f64;
        eprintln!(
            "QWEN35-Q8 NPU-EMU vs CPU PARITY: {matched_toks}/{total_toks} ({rate:.2}%), step0={step0_matched}/70, max_prob_diff_on_step0_tie={mismatch_prob_max:.5}"
        );
        assert!(total_toks >= 200);
        assert!(
            rate >= 95.0 && mismatch_prob_max < 0.01,
            "Qwen3.5 Q8 NPU-emu vs CPU mismatch: {matched_toks}/{total_toks} ({rate:.2}%), prob_diff={mismatch_prob_max}"
        );
    }
}
