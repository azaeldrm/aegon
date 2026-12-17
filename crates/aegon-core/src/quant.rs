//! Quantization primitives: BF16/F16 conversion and `Q4_G32` / `Q8_G32` SoA formats.
//!
//! `Q4_G32` SoA layout for a `[rows, cols]` matrix (cols must be a multiple of 32):
//! - `qs`: `[rows, cols / 2]` bytes (aligned to 128 bytes).
//!   Within each 32-element group (16 bytes `b[0..16]`):
//!     - `b[j] & 0x0F` = `u4` (`q + 8`, range `0..=15`) for element `j` (`0..16`)
//!     - `b[j] >> 4`   = `u4` (`q + 8`, range `0..=15`) for element `j + 16` (`16..32`)
//! - `scales`: starts at `align_up(rows * cols / 2, 128)`, `[rows, cols / 32]` IEEE-754 `f16` (u16 LE).
//!
//! Why this exact layout?
//! - On Hexagon v75 HVX (128B): 1 aligned 128B load fetches 8 groups (256 weights); `vand(0x0F)` and `vlsrh(4)`
//!   feed directly into `V6_vrmpybusv_acc_128B` with zero shuffles.
//! - On ARM64 NEON/sdot: 1 aligned 16B load fetches 1 group (32 weights); low/high nibbles feed directly into `sdot`.
//! - On Vulkan GPU: coalesced `uvec4` loads map directly to `OpSDotKHR`.

use crate::format::{DATA_ALIGN, align_up};

/// Convert IEEE-754 BF16 bits to f32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert IEEE-754 binary16 (f16) bits to f32.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            let f_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xffu32 << 23) | (mant << 13))
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

/// Convert f32 to IEEE-754 binary16 (f16) bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (14 - e);
        return sign | (m as u16);
    }
    // Round to nearest
    let round = mant + 0x1000;
    if round >= 0x80_0000 {
        let e2 = e + 1;
        if e2 >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e2 as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((round >> 13) as u16)
}

#[inline]
pub fn q4_g32_scales_offset(rows: usize, cols: usize) -> usize {
    align_up((rows * (cols / 2)) as u64, DATA_ALIGN) as usize
}

#[inline]
pub fn q4_g32_total_bytes(rows: usize, cols: usize) -> usize {
    q4_g32_scales_offset(rows, cols) + rows * (cols / 32) * 2
}

/// Quantize a single row of `cols` f32 values into Q4_G32 (`qs_row`: `cols/2` bytes, `scales_row`: `cols/32` f16).
pub fn quantize_row_q4_g32(src: &[f32], qs_row: &mut [u8], scales_row: &mut [u16]) {
    let cols = src.len();
    debug_assert_eq!(cols % 32, 0);
    debug_assert_eq!(qs_row.len(), cols / 2);
    debug_assert_eq!(scales_row.len(), cols / 32);

    let n_groups = cols / 32;
    for g in 0..n_groups {
        let blk = &src[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        // Symmetric range [-8, +7] mapped to unsigned [0, 15] via q + 8
        let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales_row[g] = f32_to_f16(scale);

        let q_out = &mut qs_row[g * 16..(g + 1) * 16];
        for j in 0..16 {
            let q0 = (blk[j] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
            let q1 = (blk[j + 16] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
            q_out[j] = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
        }
    }
}

/// Quantize a single row of `cols` f32 values into Q4_G32 with MSE-optimal scale clipping
/// (grid search over scale multipliers `0.65..=1.05` in 0.05 steps, consistent with stored f16 scale).
pub fn quantize_row_q4_g32_mse(src: &[f32], qs_row: &mut [u8], scales_row: &mut [u16]) {
    let cols = src.len();
    debug_assert_eq!(cols % 32, 0);
    debug_assert_eq!(qs_row.len(), cols / 2);
    debug_assert_eq!(scales_row.len(), cols / 32);

    let n_groups = cols / 32;
    for g in 0..n_groups {
        let blk = &src[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let q_out = &mut qs_row[g * 16..(g + 1) * 16];
        if amax == 0.0 {
            scales_row[g] = 0;
            q_out.fill(0x88);
            continue;
        }
        let base_s = amax / 7.0;
        let mut best_h = f32_to_f16(base_s);
        let mut best_s = f16_to_f32(best_h);
        let mut best_err = f32::INFINITY;
        for k in 13..=21 {
            let cand = (k as f32 * 0.05) * base_s;
            let h = f32_to_f16(cand);
            let s = f16_to_f32(h);
            if s <= 0.0 {
                continue;
            }
            let inv_s = 1.0 / s;
            let mut err = 0.0f32;
            for &x in blk {
                let q = (x * inv_s).round().clamp(-8.0, 7.0);
                let d = x - q * s;
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_h = h;
                best_s = s;
            }
        }
        scales_row[g] = best_h;
        let inv_scale = if best_s > 0.0 { 1.0 / best_s } else { 0.0 };
        for j in 0..16 {
            let q0 = (blk[j] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
            let q1 = (blk[j + 16] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
            q_out[j] = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
        }
    }
}

/// Quantize a full `[rows, cols]` f32 matrix into Q4_G32 SoA byte buffer.
pub fn quantize_matrix_q4_g32(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(cols % 32, 0);
    let scales_off = q4_g32_scales_offset(rows, cols);
    let total = q4_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let n_groups = cols / 32;
    let mut sc_tmp = vec![0u16; n_groups];

    for r in 0..rows {
        let row_f32 = &src[r * cols..(r + 1) * cols];
        let qs_row = &mut out[r * (cols / 2)..(r + 1) * (cols / 2)];
        quantize_row_q4_g32(row_f32, qs_row, &mut sc_tmp);
        let sc_dst = &mut out[scales_off + r * n_groups * 2..scales_off + (r + 1) * n_groups * 2];
        for (g, &h) in sc_tmp.iter().enumerate() {
            let b = h.to_le_bytes();
            sc_dst[g * 2] = b[0];
            sc_dst[g * 2 + 1] = b[1];
        }
    }
    out
}

/// Dequantize a single Q4_G32 row (from row-packed format: `qs_row` + `scales_row` bytes) into `dst`.
pub fn dequantize_row_q4_g32(qs_row: &[u8], scales_bytes: &[u8], dst: &mut [f32]) {
    let cols = dst.len();
    let n_groups = cols / 32;
    for g in 0..n_groups {
        let h = u16::from_le_bytes([scales_bytes[g * 2], scales_bytes[g * 2 + 1]]);
        let scale = f16_to_f32(h);
        let q = &qs_row[g * 16..(g + 1) * 16];
        let base = g * 32;
        for j in 0..16 {
            let byte = q[j];
            let q0 = ((byte & 0x0f) as i32) - 8;
            let q1 = ((byte >> 4) as i32) - 8;
            dst[base + j] = q0 as f32 * scale;
            dst[base + j + 16] = q1 as f32 * scale;
        }
    }
}

/// Quantize a single row of `cols` f32 values into Q8_G32 (`qs_row`: `cols` i8, `scales_row`: `cols/32` f16).
/// Also returns `sums` (sum of quantized i8 per group, useful for Q4_G32 zero-point correction).
pub fn quantize_act_q8_g32(src: &[f32], qs_out: &mut [i8], scales_out: &mut [f32], sums_out: &mut [i32]) {
    let cols = src.len();
    debug_assert_eq!(cols % 32, 0);
    let n_groups = cols / 32;
    for g in 0..n_groups {
        let blk = &src[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales_out[g] = scale;

        let q_dst = &mut qs_out[g * 32..(g + 1) * 32];
        let mut s = 0i32;
        for j in 0..32 {
            let q = (blk[j] * inv_scale).round().clamp(-127.0, 127.0) as i8;
            q_dst[j] = q;
            s += q as i32;
        }
        sums_out[g] = s;
    }
}

/// Layout of row-interleaved Q4_G32 for giant lookup tables (embed_tokens, embed_tokens_per_layer)
/// where each row is read independently by token_id (no cross-row stride seek!).
/// Row `r` = `[qs: cols/2 bytes][scales: cols/32 * 2 bytes]` (exact contiguous row!).
#[inline]
pub fn q4_row_stride_bytes(cols: usize) -> usize {
    cols / 2 + (cols / 32) * 2
}

pub fn quantize_row_packed_q4_g32(src: &[f32], out_row: &mut [u8]) {
    let cols = src.len();
    let n_groups = cols / 32;
    let (qs_part, sc_part) = out_row.split_at_mut(cols / 2);
    let mut sc_tmp = vec![0u16; n_groups];
    quantize_row_q4_g32(src, qs_part, &mut sc_tmp);
    for (g, &h) in sc_tmp.iter().enumerate() {
        let b = h.to_le_bytes();
        sc_part[g * 2] = b[0];
        sc_part[g * 2 + 1] = b[1];
    }
}

pub fn dequantize_row_packed_q4_g32(row_bytes: &[u8], dst: &mut [f32]) {
    let cols = dst.len();
    let (qs_part, sc_part) = row_bytes.split_at(cols / 2);
    dequantize_row_q4_g32(qs_part, sc_part, dst);
}

/// `Q2_G32` symmetric 2.5 bpw SoA layout (44.4% smaller than `Q4_G32` for dense trunk / `lm_head`):
/// - `qs`: `[rows, cols / 4]` bytes (128B aligned). Each 32-element group uses 8 bytes `b[0..8]`:
///     - bits `[1:0]` = element `j` (`0..8`)
///     - bits `[3:2]` = element `j + 8` (`8..16`)
///     - bits `[5:4]` = element `j + 16` (`16..24`)
///     - bits `[7:6]` = element `j + 24` (`24..32`)
///   Value `u2 ∈ {0, 1, 2, 3}` decodes symmetrically as `(2 * u2 - 3) * (scale * 0.5) = (u2 - 1.5) * scale`.
/// - `scales`: starts at `align_up(rows * cols / 4, 128)`, `[rows, cols / 32]` f16 LE.
#[inline]
pub fn q2_g32_scales_offset(rows: usize, cols: usize) -> usize {
    align_up((rows * (cols / 4)) as u64, DATA_ALIGN) as usize
}

#[inline]
pub fn q2_g32_total_bytes(rows: usize, cols: usize) -> usize {
    let sc_off = q2_g32_scales_offset(rows, cols);
    align_up((sc_off + rows * (cols / 32) * 2) as u64, DATA_ALIGN) as usize
}

pub fn quantize_row_q2_g32(row: &[f32], qs_dst: &mut [u8], sc_dst: &mut [u16]) {
    let n_groups = row.len() / 32;
    for g in 0..n_groups {
        let blk = &row[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        // Symmetric levels: {-1.5, -0.5, +0.5, +1.5} * scale => scale = amax / 1.5
        let scale = if amax > 0.0 { amax / 1.5 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        sc_dst[g] = f32_to_f16(scale);
        let qd = &mut qs_dst[g * 8..(g + 1) * 8];
        for j in 0..8 {
            let q0 = ((blk[j] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q1 = ((blk[j + 8] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q2 = ((blk[j + 16] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q3 = ((blk[j + 24] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            qd[j] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
        }
    }
}

pub fn dequantize_row_q2_g32(qs: &[u8], sc_bytes: &[u8], dst: &mut [f32]) {
    let n_groups = dst.len() / 32;
    for g in 0..n_groups {
        let sc = f16_to_f32(u16::from_le_bytes([sc_bytes[g * 2], sc_bytes[g * 2 + 1]]));
        let qb = &qs[g * 8..(g + 1) * 8];
        let out = &mut dst[g * 32..(g + 1) * 32];
        for j in 0..8 {
            let b = qb[j];
            out[j] = ((b & 3) as f32 - 1.5) * sc;
            out[j + 8] = (((b >> 2) & 3) as f32 - 1.5) * sc;
            out[j + 16] = (((b >> 4) & 3) as f32 - 1.5) * sc;
            out[j + 24] = (((b >> 6) & 3) as f32 - 1.5) * sc;
        }
    }
}

/// `Q3_G32` symmetric 8-level 3.500 bpw 3-plane SoA layout (`cols % 32 == 0`, `n_groups = cols / 32`):
/// - Quantized level `u3 ∈ {0..=7}` decodes as `(u3 as f32 - 3.5) * w_scale`.
/// - Plane 1 (`lo2_plane`, offset `0`, size `rows * (cols / 4)` bytes):
///     `lo2[r*(cols/4) + g*8 + j] = (u3[j]&3) | ((u3[j+8]&3)<<2) | ((u3[j+16]&3)<<4) | ((u3[j+24]&3)<<6)`
/// - Plane 2 (`hi1_plane`, offset `q3_g32_hi1_offset(rows, cols)`, size `rows * (cols / 8)` bytes):
///     Nibble-paired for 1-cycle HVX `Q6_Wb_vshuffoe_VbVb` and 1-load coalesced Vulkan `uint`:
///     For `k ∈ 0..4`:
///       `lo_nib = (msb(2k)<<0) | (msb(2k+8)<<1) | (msb(2k+16)<<2) | (msb(2k+24)<<3)`
///       `hi_nib = (msb(2k+1)<<0) | (msb(2k+9)<<1) | (msb(2k+17)<<2) | (msb(2k+25)<<3)`
///       `hi1[r*(cols/8) + g*4 + k] = lo_nib | (hi_nib << 4)`
/// - Plane 3 (`scales`, offset `q3_g32_scales_offset(rows, cols)`, size `rows * n_groups * 2` bytes, f16 LE).
/// - Total size: `align_up(sc_off + rows * n_groups * 2, 128)`.
#[inline]
pub fn q3_g32_hi1_offset(rows: usize, cols: usize) -> usize {
    align_up((rows * (cols / 4)) as u64, DATA_ALIGN) as usize
}

#[inline]
pub fn q3_g32_scales_offset(rows: usize, cols: usize) -> usize {
    let hi1_off = q3_g32_hi1_offset(rows, cols);
    align_up((hi1_off + rows * (cols / 8)) as u64, DATA_ALIGN) as usize
}

#[inline]
pub fn q3_g32_total_bytes(rows: usize, cols: usize) -> usize {
    let sc_off = q3_g32_scales_offset(rows, cols);
    align_up((sc_off + rows * (cols / 32) * 2) as u64, DATA_ALIGN) as usize
}

/// Quantize a single row of `cols` f32 values into `Q3_G32` using MSE-optimal scale clipping
/// (`k ∈ 11..=21` over `0.05 * k * (amax / 3.5)`), storing the rounded f16 scale and quantizing
/// indices with `f16_to_f32(sc_out[g])` for 100% consistency.
pub fn quantize_row_q3_g32(src: &[f32], lo2_out: &mut [u8], hi1_out: &mut [u8], sc_out: &mut [u16]) {
    let cols = src.len();
    debug_assert_eq!(cols % 32, 0);
    debug_assert_eq!(lo2_out.len(), cols / 4);
    debug_assert_eq!(hi1_out.len(), cols / 8);
    debug_assert_eq!(sc_out.len(), cols / 32);

    let n_groups = cols / 32;
    for g in 0..n_groups {
        let blk = &src[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let lo2 = &mut lo2_out[g * 8..(g + 1) * 8];
        let hi1 = &mut hi1_out[g * 4..(g + 1) * 4];
        if amax == 0.0 {
            sc_out[g] = 0;
            lo2.fill(0);
            hi1.fill(0);
            continue;
        }

        let base_s = amax / 3.5;
        let mut best_h = f32_to_f16(base_s);
        let mut best_s = f16_to_f32(best_h);
        let mut best_err = f32::INFINITY;
        for k in 11..=21 {
            let cand = (k as f32 * 0.05) * base_s;
            let h = f32_to_f16(cand);
            let s = f16_to_f32(h);
            if s <= 0.0 {
                continue;
            }
            let inv_s = 1.0 / s;
            let mut err = 0.0f32;
            for &x in blk {
                let u = (x * inv_s + 3.5).round().clamp(0.0, 7.0);
                let recon = (u - 3.5) * s;
                let d = x - recon;
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_h = h;
                best_s = s;
            }
        }

        sc_out[g] = best_h;
        if best_s <= 0.0 {
            lo2.fill(0);
            hi1.fill(0);
            continue;
        }

        let inv_s = 1.0 / best_s;
        let mut u3 = [0u8; 32];
        for i in 0..32 {
            u3[i] = (blk[i] * inv_s + 3.5).round().clamp(0.0, 7.0) as u8;
        }

        for j in 0..8 {
            lo2[j] = (u3[j] & 3)
                | ((u3[j + 8] & 3) << 2)
                | ((u3[j + 16] & 3) << 4)
                | ((u3[j + 24] & 3) << 6);
        }

        for k in 0..4 {
            let e = 2 * k;
            let o = 2 * k + 1;
            let lo_nib = ((u3[e] >> 2) & 1)
                | (((u3[e + 8] >> 2) & 1) << 1)
                | (((u3[e + 16] >> 2) & 1) << 2)
                | (((u3[e + 24] >> 2) & 1) << 3);
            let hi_nib = ((u3[o] >> 2) & 1)
                | (((u3[o + 8] >> 2) & 1) << 1)
                | (((u3[o + 16] >> 2) & 1) << 2)
                | (((u3[o + 24] >> 2) & 1) << 3);
            hi1[k] = lo_nib | (hi_nib << 4);
        }
    }
}

/// Quantize a full `[rows, cols]` f32 matrix into the 3-plane 128B-aligned `Q3_G32` SoA byte buffer.
pub fn quantize_matrix_q3_g32(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(cols % 32, 0);
    let hi1_off = q3_g32_hi1_offset(rows, cols);
    let sc_off = q3_g32_scales_offset(rows, cols);
    let total = q3_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let n_groups = cols / 32;
    let lo2_stride = cols / 4;
    let hi1_stride = cols / 8;
    let sc_stride = n_groups * 2;
    let mut sc_tmp = vec![0u16; n_groups];

    let (lo2_part, rest1) = out.split_at_mut(hi1_off);
    let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);

    for r in 0..rows {
        let row_f32 = &src[r * cols..(r + 1) * cols];
        let lo2_row = &mut lo2_part[r * lo2_stride..(r + 1) * lo2_stride];
        let hi1_row = &mut hi1_part[r * hi1_stride..(r + 1) * hi1_stride];
        quantize_row_q3_g32(row_f32, lo2_row, hi1_row, &mut sc_tmp);
        let sc_dst = &mut rest2[r * sc_stride..(r + 1) * sc_stride];
        for (g, &h) in sc_tmp.iter().enumerate() {
            let b = h.to_le_bytes();
            sc_dst[g * 2] = b[0];
            sc_dst[g * 2 + 1] = b[1];
        }
    }
    out
}

/// Dequantize a single `Q3_G32` row (`sc_f16`: `&[u16]` IEEE-754 f16 bits) into `out`.
pub fn dequantize_row_q3_g32(lo2: &[u8], hi1: &[u8], sc_f16: &[u16], out: &mut [f32]) {
    let cols = out.len();
    debug_assert_eq!(cols % 32, 0);
    let n_groups = cols / 32;
    for g in 0..n_groups {
        let sc = f16_to_f32(sc_f16[g]);
        let lo2_g = &lo2[g * 8..(g + 1) * 8];
        let hi1_g = &hi1[g * 4..(g + 1) * 4];
        let dst = &mut out[g * 32..(g + 1) * 32];
        for k in 0..4 {
            let hb = hi1_g[k];
            let lo_nib = hb & 0x0f;
            let hi_nib = hb >> 4;

            let e = 2 * k;
            let lb_e = lo2_g[e];
            dst[e] = (((lb_e & 3) | ((lo_nib & 1) << 2)) as f32 - 3.5) * sc;
            dst[e + 8] = ((((lb_e >> 2) & 3) | (((lo_nib >> 1) & 1) << 2)) as f32 - 3.5) * sc;
            dst[e + 16] = ((((lb_e >> 4) & 3) | (((lo_nib >> 2) & 1) << 2)) as f32 - 3.5) * sc;
            dst[e + 24] = ((((lb_e >> 6) & 3) | (((lo_nib >> 3) & 1) << 2)) as f32 - 3.5) * sc;

            let o = 2 * k + 1;
            let lb_o = lo2_g[o];
            dst[o] = (((lb_o & 3) | ((hi_nib & 1) << 2)) as f32 - 3.5) * sc;
            dst[o + 8] = ((((lb_o >> 2) & 3) | (((hi_nib >> 1) & 1) << 2)) as f32 - 3.5) * sc;
            dst[o + 16] = ((((lb_o >> 4) & 3) | (((hi_nib >> 2) & 1) << 2)) as f32 - 3.5) * sc;
            dst[o + 24] = ((((lb_o >> 6) & 3) | (((hi_nib >> 3) & 1) << 2)) as f32 - 3.5) * sc;
        }
    }
}

/// Dequantize a single `Q3_G32` row where scales are stored as little-endian `f16` bytes (`2 * n_groups`).
pub fn dequantize_row_q3_g32_bytes(lo2: &[u8], hi1: &[u8], sc_bytes: &[u8], out: &mut [f32]) {
    let cols = out.len();
    debug_assert_eq!(cols % 32, 0);
    let n_groups = cols / 32;
    for g in 0..n_groups {
        let sc = f16_to_f32(u16::from_le_bytes([sc_bytes[g * 2], sc_bytes[g * 2 + 1]]));
        let lo2_g = &lo2[g * 8..(g + 1) * 8];
        let hi1_g = &hi1[g * 4..(g + 1) * 4];
        let dst = &mut out[g * 32..(g + 1) * 32];
        for k in 0..4 {
            let hb = hi1_g[k];
            let lo_nib = hb & 0x0f;
            let hi_nib = hb >> 4;

            let e = 2 * k;
            let lb_e = lo2_g[e];
            dst[e] = (((lb_e & 3) | ((lo_nib & 1) << 2)) as f32 - 3.5) * sc;
            dst[e + 8] = ((((lb_e >> 2) & 3) | (((lo_nib >> 1) & 1) << 2)) as f32 - 3.5) * sc;
            dst[e + 16] = ((((lb_e >> 4) & 3) | (((lo_nib >> 2) & 1) << 2)) as f32 - 3.5) * sc;
            dst[e + 24] = ((((lb_e >> 6) & 3) | (((lo_nib >> 3) & 1) << 2)) as f32 - 3.5) * sc;

            let o = 2 * k + 1;
            let lb_o = lo2_g[o];
            dst[o] = (((lb_o & 3) | ((hi_nib & 1) << 2)) as f32 - 3.5) * sc;
            dst[o + 8] = ((((lb_o >> 2) & 3) | (((hi_nib >> 1) & 1) << 2)) as f32 - 3.5) * sc;
            dst[o + 16] = ((((lb_o >> 4) & 3) | (((hi_nib >> 2) & 1) << 2)) as f32 - 3.5) * sc;
            dst[o + 24] = ((((lb_o >> 6) & 3) | (((hi_nib >> 3) & 1) << 2)) as f32 - 3.5) * sc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 3.140625, 1e-4, 65504.0, -0.00012207031] {
            let h = f32_to_f16(v);
            let r = f16_to_f32(h);
            assert!((v - r).abs() <= v.abs() * 1e-3 + 1e-6, "v={v} r={r}");
        }
    }

    #[test]
    fn q4_g32_dot_accuracy() {
        let n = 256;
        let w: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.17).sin()) * 0.5).collect();
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.31).cos()) * 1.2).collect();
        let exact: f32 = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();

        let mat = quantize_matrix_q4_g32(&w, 1, n);
        let mut xq = vec![0i8; n];
        let mut xsc = vec![0.0f32; n / 32];
        let mut xsum = vec![0i32; n / 32];
        quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);

        let sc_off = q4_g32_scales_offset(1, n);
        let mut acc = 0.0f32;
        for g in 0..(n / 32) {
            let wsc = f16_to_f32(u16::from_le_bytes([mat[sc_off + g * 2], mat[sc_off + g * 2 + 1]]));
            let mut dot_u4_i8 = 0i32;
            for j in 0..16 {
                let b = mat[g * 16 + j];
                let u0 = (b & 0x0f) as i32;
                let u1 = (b >> 4) as i32;
                dot_u4_i8 += u0 * (xq[g * 32 + j] as i32) + u1 * (xq[g * 32 + j + 16] as i32);
            }
            let dot_q = dot_u4_i8 - 8 * xsum[g];
            acc += (dot_q as f32) * wsc * xsc[g];
        }
        // Verify exact match against dequantized Q4 weights * quantized Q8 activations
        let mut w_deq = vec![0.0f32; n];
        dequantize_row_q4_g32(&mat[..n / 2], &mat[sc_off..sc_off + (n / 32) * 2], &mut w_deq);
        let mut ref_deq = 0.0f32;
        for g in 0..(n / 32) {
            for j in 0..32 {
                ref_deq += w_deq[g * 32 + j] * (xq[g * 32 + j] as f32 * xsc[g]);
            }
        }
        assert!((acc - ref_deq).abs() < 1e-4, "acc={acc} ref_deq={ref_deq}");
        assert!((acc - exact).abs() < 0.6, "acc={acc} exact={exact}");
    }

    #[test]
    fn q2_g32_dot_accuracy() {
        let n = 512;
        let w: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.13).sin()) * 0.4).collect();
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.29).cos()) * 1.1).collect();
        let mut qs = vec![0u8; n / 4];
        let mut sc = vec![0u16; n / 32];
        quantize_row_q2_g32(&w, &mut qs, &mut sc);
        let sc_bytes: Vec<u8> = sc.iter().flat_map(|h| h.to_le_bytes()).collect();

        let mut xq = vec![0i8; n];
        let mut xsc = vec![0.0f32; n / 32];
        let mut xsum = vec![0i32; n / 32];
        quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);

        let mut acc = 0.0f32;
        for g in 0..(n / 32) {
            let wsc = f16_to_f32(sc[g]);
            let mut dot_u2 = 0i32;
            for j in 0..8 {
                let b = qs[g * 8 + j];
                dot_u2 += ((b & 3) as i32) * (xq[g * 32 + j] as i32)
                    + (((b >> 2) & 3) as i32) * (xq[g * 32 + j + 8] as i32)
                    + (((b >> 4) & 3) as i32) * (xq[g * 32 + j + 16] as i32)
                    + (((b >> 6) & 3) as i32) * (xq[g * 32 + j + 24] as i32);
            }
            acc += (dot_u2 as f32 - 1.5 * xsum[g] as f32) * wsc * xsc[g];
        }

        let mut w_deq = vec![0.0f32; n];
        dequantize_row_q2_g32(&qs, &sc_bytes, &mut w_deq);
        let mut ref_deq = 0.0f32;
        for g in 0..(n / 32) {
            for j in 0..32 {
                ref_deq += w_deq[g * 32 + j] * (xq[g * 32 + j] as f32 * xsc[g]);
            }
        }
        assert!((acc - ref_deq).abs() < 1e-4, "acc={acc} ref_deq={ref_deq}");
    }

    fn gen_gaussian(n: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        let mut next_u01 = || -> f32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            // (0, 1]
            (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
        };
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let u1 = next_u01();
            let u2 = next_u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f32::consts::PI * u2;
            out.push(r * th.cos());
            if out.len() < n {
                out.push(r * th.sin());
            }
        }
        out
    }

    #[test]
    fn q3_g32_pack_dequant_and_dot_accuracy() {
        // 1. Exact bit-level verification of lo2 + nibble-paired hi1 for all 32 positions and all 8 levels
        let mut exact_levels = [0.0f32; 32];
        let mut expected_u3 = [0u8; 32];
        for i in 0..32 {
            let u = ((i * 3 + 1) & 7) as u8;
            expected_u3[i] = u;
            exact_levels[i] = (u as f32) - 3.5;
        }
        let mut lo2 = [0u8; 8];
        let mut hi1 = [0u8; 4];
        let mut sc = [0u16; 1];
        quantize_row_q3_g32(&exact_levels, &mut lo2, &mut hi1, &mut sc);
        assert_eq!(f16_to_f32(sc[0]), 1.0);
        // Independently verify every packed bit in lo2 and hi1 against the spec
        for j in 0..8 {
            let exp_lo2 = (expected_u3[j] & 3)
                | ((expected_u3[j + 8] & 3) << 2)
                | ((expected_u3[j + 16] & 3) << 4)
                | ((expected_u3[j + 24] & 3) << 6);
            assert_eq!(lo2[j], exp_lo2, "lo2 mismatch at j={j}");
        }
        for k in 0..4 {
            let msb = |idx: usize| (expected_u3[idx] >> 2) & 1;
            let lo_nib = (msb(2 * k) << 0)
                | (msb(2 * k + 8) << 1)
                | (msb(2 * k + 16) << 2)
                | (msb(2 * k + 24) << 3);
            let hi_nib = (msb(2 * k + 1) << 0)
                | (msb(2 * k + 9) << 1)
                | (msb(2 * k + 17) << 2)
                | (msb(2 * k + 25) << 3);
            assert_eq!(hi1[k], lo_nib | (hi_nib << 4), "hi1 mismatch at k={k}");
        }
        let mut deq32 = [0.0f32; 32];
        dequantize_row_q3_g32(&lo2, &hi1, &sc, &mut deq32);
        for i in 0..32 {
            assert!((deq32[i] - exact_levels[i]).abs() < 1e-6, "deq mismatch at {i}");
        }

        // 2. Multi-row matrix packing, 128B alignment, dot accuracy, and SQNR > 14.0 dB for cols=1536 and cols=2560
        for &cols in &[1536usize, 2560usize] {
            let rows = 4usize;
            let w = gen_gaussian(rows * cols, 0x9e37_79b9_7f4a_7c15 ^ (cols as u64));
            let x = gen_gaussian(cols, 0xbf58_476d_1ce4_e5b9 ^ (cols as u64));

            let mat = quantize_matrix_q3_g32(&w, rows, cols);
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            assert_eq!(mat.len(), total);
            assert_eq!(hi1_off % 128, 0);
            assert_eq!(sc_off % 128, 0);
            assert_eq!(total % 128, 0);

            let n_groups = cols / 32;
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; n_groups];
            let mut xsum = vec![0i32; n_groups];
            quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);

            let mut sig_pow = 0.0f64;
            let mut err_pow = 0.0f64;
            for r in 0..rows {
                let lo2_r = &mat[r * (cols / 4)..(r + 1) * (cols / 4)];
                let hi1_r = &mat[hi1_off + r * (cols / 8)..hi1_off + (r + 1) * (cols / 8)];
                let sc_bytes = &mat[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2];
                let sc_u16: Vec<u16> = sc_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();

                // Dequantize & measure SQNR
                let mut w_deq = vec![0.0f32; cols];
                dequantize_row_q3_g32(lo2_r, hi1_r, &sc_u16, &mut w_deq);
                let mut w_deq_b = vec![0.0f32; cols];
                dequantize_row_q3_g32_bytes(lo2_r, hi1_r, sc_bytes, &mut w_deq_b);
                assert_eq!(w_deq, w_deq_b);

                let w_row = &w[r * cols..(r + 1) * cols];
                for i in 0..cols {
                    let s = w_row[i] as f64;
                    let e = (w_row[i] - w_deq[i]) as f64;
                    sig_pow += s * s;
                    err_pow += e * e;
                }

                // Exact integer dot product formula: (dot_u3 - 3.5 * xsum) * wsc * xsc
                let mut acc = 0.0f32;
                for g in 0..n_groups {
                    let wsc = f16_to_f32(sc_u16[g]);
                    let mut dot_u3 = 0i32;
                    for k in 0..4 {
                        let hb = hi1_r[g * 4 + k];
                        let lo_nib = hb & 0x0f;
                        let hi_nib = hb >> 4;
                        let e = 2 * k;
                        let lb_e = lo2_r[g * 8 + e];
                        dot_u3 += (((lb_e & 3) | ((lo_nib & 1) << 2)) as i32) * (xq[g * 32 + e] as i32)
                            + ((((lb_e >> 2) & 3) | (((lo_nib >> 1) & 1) << 2)) as i32) * (xq[g * 32 + e + 8] as i32)
                            + ((((lb_e >> 4) & 3) | (((lo_nib >> 2) & 1) << 2)) as i32) * (xq[g * 32 + e + 16] as i32)
                            + ((((lb_e >> 6) & 3) | (((lo_nib >> 3) & 1) << 2)) as i32) * (xq[g * 32 + e + 24] as i32);
                        let o = 2 * k + 1;
                        let lb_o = lo2_r[g * 8 + o];
                        dot_u3 += (((lb_o & 3) | ((hi_nib & 1) << 2)) as i32) * (xq[g * 32 + o] as i32)
                            + ((((lb_o >> 2) & 3) | (((hi_nib >> 1) & 1) << 2)) as i32) * (xq[g * 32 + o + 8] as i32)
                            + ((((lb_o >> 4) & 3) | (((hi_nib >> 2) & 1) << 2)) as i32) * (xq[g * 32 + o + 16] as i32)
                            + ((((lb_o >> 6) & 3) | (((hi_nib >> 3) & 1) << 2)) as i32) * (xq[g * 32 + o + 24] as i32);
                    }
                    acc += (dot_u3 as f32 - 3.5 * xsum[g] as f32) * wsc * xsc[g];
                }

                let mut ref_deq = 0.0f32;
                for g in 0..n_groups {
                    for j in 0..32 {
                        ref_deq += w_deq[g * 32 + j] * (xq[g * 32 + j] as f32 * xsc[g]);
                    }
                }
                assert!(
                    (acc - ref_deq).abs() < 1e-3,
                    "cols={cols} row={r}: acc={acc} ref_deq={ref_deq}"
                );
            }

            let sqnr_db = 10.0 * (sig_pow / err_pow).log10();
            assert!(
                sqnr_db > 14.0,
                "cols={cols}: expected Q3_G32 SQNR > 14.0 dB on Gaussian weights, got {sqnr_db:.2} dB"
            );
        }
    }

    #[test]
    fn q4_g32_mse_improves_sqnr() {
        let cols = 2560;
        let w = gen_gaussian(cols, 0x1234_5678_9abc_def0);
        let n_groups = cols / 32;
        let mut qs_base = vec![0u8; cols / 2];
        let mut sc_base = vec![0u16; n_groups];
        quantize_row_q4_g32(&w, &mut qs_base, &mut sc_base);
        let sc_base_b: Vec<u8> = sc_base.iter().flat_map(|h| h.to_le_bytes()).collect();
        let mut deq_base = vec![0.0f32; cols];
        dequantize_row_q4_g32(&qs_base, &sc_base_b, &mut deq_base);

        let mut qs_mse = vec![0u8; cols / 2];
        let mut sc_mse = vec![0u16; n_groups];
        quantize_row_q4_g32_mse(&w, &mut qs_mse, &mut sc_mse);
        let sc_mse_b: Vec<u8> = sc_mse.iter().flat_map(|h| h.to_le_bytes()).collect();
        let mut deq_mse = vec![0.0f32; cols];
        dequantize_row_q4_g32(&qs_mse, &sc_mse_b, &mut deq_mse);

        let err_base: f64 = w.iter().zip(&deq_base).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let err_mse: f64 = w.iter().zip(&deq_mse).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        assert!(err_mse < err_base, "MSE Q4_G32 should have lower error: {err_mse} vs {err_base}");
    }
}
