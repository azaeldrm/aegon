//! Zero-SDK Qualcomm Hexagon v75 CDSP backend (`dlopen("libcdsprpc.so")`).
//! Full persistent 4-HVX + 8 MB VTCM Gemma 4, Qwen3.5, and Qwen4 MoE DSP kernels.

pub mod fastrpc;
pub mod gemma4_dsp;
pub mod mtp_qwen35_dsp;
pub mod qwen35_dsp;
pub mod qwen4_moe_dsp;
pub mod step_link;

pub use gemma4_dsp::MtpKvSlots;

pub use gemma4_dsp::{Gemma4HexagonModel, Gemma4HexagonSession};
pub use mtp_qwen35_dsp::{Qwen35MtpDspConfig, Qwen35MtpDspDrafter};

use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{
    q2_g32_scales_offset, q2_g64_scales_offset, q3_g32_hi1_offset, q3_g32_scales_offset,
    q4_g32_scales_offset,
};
use aegon_core::weights::WeightSource;

pub(crate) const MAT_DTYPE_Q4_G32: u32 = 0;
pub(crate) const MAT_DTYPE_Q3_G32: u32 = 1;
pub(crate) const MAT_DTYPE_Q2_G32: u32 = 2;
pub(crate) const MAT_DTYPE_Q2_G64: u32 = 3;

pub(crate) const DENSE_LOGITS_HASH_INIT: u64 = 0xcbf2_9ce4_8422_2325;
const DENSE_LOGITS_HASH_PRIME: u64 = 0x100_0000_01b3;

pub(crate) const AEGON_GEMV_FLAG_TOP2: u32 = 1;
pub(crate) const AEGON_GEMV_FLAG_STRIPE: u32 = 2;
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
    if rows < 1536 {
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
            let block = 1usize << had_log2;
            if cols < block || cols % block != 0 {
                return Err(format!(
                    "Hexagon FWHT requires cols % {block} == 0 for tensor '{name}' (got cols={cols}, hadamard_log2={had_log2})"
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
}
