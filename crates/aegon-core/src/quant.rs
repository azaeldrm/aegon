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
///
/// The search also tries `max / 8`: weights trained for 4 bits (QAT) already sit on a `max / 7` or `max / 8`
/// grid (the largest weight is code +7 or -8), so those two scales store them without loss.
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
        for cand in (13..=21).map(|k| (k as f32 * 0.05) * base_s).chain([amax / 8.0]) {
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
    quantize_row_packed_q4_g32_with(src, out_row, quantize_row_q4_g32);
}

/// Like [`quantize_row_packed_q4_g32`], with the clipping search of [`quantize_row_q4_g32_mse`].
pub fn quantize_row_packed_q4_g32_mse(src: &[f32], out_row: &mut [u8]) {
    quantize_row_packed_q4_g32_with(src, out_row, quantize_row_q4_g32_mse);
}

fn quantize_row_packed_q4_g32_with(
    src: &[f32],
    out_row: &mut [u8],
    quantize: fn(&[f32], &mut [u8], &mut [u16]),
) {
    let cols = src.len();
    let n_groups = cols / 32;
    let (qs_part, sc_part) = out_row.split_at_mut(cols / 2);
    let mut sc_tmp = vec![0u16; n_groups];
    quantize(src, qs_part, &mut sc_tmp);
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

/// Canonical in-place normalized block-diagonal Sylvester Fast Walsh-Hadamard Transform (`H_B`, `B = 1 << log2_block`).
///
/// Orthogonal and symmetric (`H_B · H_B = I`): `dot(W · H, x · H) == dot(W, x)`.
/// Requires `x.len() % (1 << log2_block) == 0`. `log2_block == 0` is a no-op.
pub fn fwht_inplace(x: &mut [f32], log2_block: u32) {
    if log2_block == 0 {
        return;
    }
    let block = 1usize << log2_block;
    assert_eq!(
        x.len() % block,
        0,
        "fwht_inplace: len {} not divisible by block {}",
        x.len(),
        block
    );
    let scale = 1.0f32 / (block as f32).sqrt();
    for blk in x.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            let step = h << 1;
            let mut i = 0usize;
            while i < block {
                for j in i..i + h {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in blk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Apply normalized block-diagonal FWHT (`B = 1 << log2_block`) along the input (cols) dimension
/// of every row in row-major `w[rows, cols]`.
pub fn hadamard_rotate_rows(w: &mut [f32], rows: usize, cols: usize, log2_block: u32) {
    assert_eq!(w.len(), rows * cols);
    if log2_block == 0 {
        return;
    }
    let block = 1usize << log2_block;
    assert_eq!(
        cols % block,
        0,
        "hadamard_rotate_rows: cols {} not divisible by block {}",
        cols,
        block
    );
    for r in 0..rows {
        fwht_inplace(&mut w[r * cols..(r + 1) * cols], log2_block);
    }
}

/// Find the f16 scale minimizing symmetric 2-bit (`{-1.5, -0.5, +0.5, +1.5} * s`) group MSE.
#[inline]
pub(crate) fn find_q2_mse_scale(blk: &[f32]) -> (u16, f32) {
    let mut amax = 0.0f32;
    let mut sum_sq = 0.0f32;
    for &v in blk {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
        sum_sq += v * v;
    }
    if amax == 0.0 {
        return (0, 0.0);
    }

    let base_s = amax / 1.5;
    let rms = (sum_sq / (blk.len() as f32)).sqrt();
    let mut best_h = f32_to_f16(base_s);
    let mut best_s = f16_to_f32(best_h);
    let mut best_err = f32::INFINITY;

    #[inline]
    fn eval_cand(
        blk: &[f32],
        cand: f32,
        best_err: &mut f32,
        best_h: &mut u16,
        best_s: &mut f32,
    ) {
        let h = f32_to_f16(cand);
        let s = f16_to_f32(h);
        if s <= 0.0 {
            return;
        }
        let inv_s = 1.0 / s;
        let mut err = 0.0f32;
        for &x in blk {
            let u = (x * inv_s + 1.5).round().clamp(0.0, 3.0);
            let d = x - (u - 1.5) * s;
            err += d * d;
        }
        if err < *best_err {
            *best_err = err;
            *best_h = h;
            *best_s = s;
        }
    }

    // Grid search over amax-based scale multipliers (0.20..=1.05 in 0.05 steps)
    for k in 4..=21 {
        eval_cand(blk, (k as f32 * 0.05) * base_s, &mut best_err, &mut best_h, &mut best_s);
    }
    // RMS-anchored candidates (critical for heavy-tailed groups with outliers)
    for &m in &[0.55f32, 0.70, 0.85, 0.95, 1.00, 1.05, 1.15, 1.30] {
        eval_cand(blk, m * rms, &mut best_err, &mut best_h, &mut best_s);
    }

    // Up to 2 closed-form Lloyd-Max refinement steps: s* = sum(x * q) / sum(q^2)
    for _ in 0..2 {
        if best_s <= 0.0 {
            break;
        }
        let inv_s = 1.0 / best_s;
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for &x in blk {
            let q = (x * inv_s + 1.5).round().clamp(0.0, 3.0) - 1.5;
            num += x * q;
            den += q * q;
        }
        if den <= 0.0 || num <= 0.0 {
            break;
        }
        let prev_err = best_err;
        eval_cand(blk, num / den, &mut best_err, &mut best_h, &mut best_s);
        if best_err >= prev_err {
            break;
        }
    }

    (best_h, best_s)
}

/// Quantize a single row of `cols` f32 values into `Q2_G32` using MSE-optimal scale clipping
/// (same byte layout as [`quantize_row_q2_g32`]).
pub fn quantize_row_q2_g32_mse(row: &[f32], qs_dst: &mut [u8], sc_dst: &mut [u16]) {
    let cols = row.len();
    debug_assert_eq!(cols % 32, 0);
    debug_assert_eq!(qs_dst.len(), cols / 4);
    debug_assert_eq!(sc_dst.len(), cols / 32);

    let n_groups = cols / 32;
    for g in 0..n_groups {
        let blk = &row[g * 32..(g + 1) * 32];
        let qd = &mut qs_dst[g * 8..(g + 1) * 8];
        let (best_h, best_s) = find_q2_mse_scale(blk);
        sc_dst[g] = best_h;
        if best_s <= 0.0 {
            qd.fill(0);
            continue;
        }
        let inv = 1.0 / best_s;
        for j in 0..8 {
            let q0 = ((blk[j] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q1 = ((blk[j + 8] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q2 = ((blk[j + 16] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q3 = ((blk[j + 24] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            qd[j] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
        }
    }
}

/// Quantize a full `[rows, cols]` f32 matrix into MSE-clipped `Q2_G32` SoA byte buffer.
pub fn quantize_matrix_q2_g32(w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(cols % 32, 0);
    let sc_off = q2_g32_scales_offset(rows, cols);
    let total = q2_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let n_groups = cols / 32;
    let q_stride = cols / 4;
    let s_stride = n_groups * 2;
    let mut sc_tmp = vec![0u16; n_groups];

    let (qs_all, sc_rest) = out.split_at_mut(sc_off);
    for r in 0..rows {
        let row_f32 = &w[r * cols..(r + 1) * cols];
        quantize_row_q2_g32_mse(
            row_f32,
            &mut qs_all[r * q_stride..(r + 1) * q_stride],
            &mut sc_tmp,
        );
        let sc_dst = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
        for (g, &h) in sc_tmp.iter().enumerate() {
            let b = h.to_le_bytes();
            sc_dst[g * 2] = b[0];
            sc_dst[g * 2 + 1] = b[1];
        }
    }
    out
}

/// `Q2_G64` symmetric 2.25 bpw SoA layout (`cols % 64 == 0`):
/// - `qs`: `[rows, cols / 4]` bytes from offset 0. Per 64-element group, 16 bytes `b[0..16]`:
///     - bits `[1:0]` = element `j` (`0..16`)
///     - bits `[3:2]` = element `j + 16` (`16..32`)
///     - bits `[5:4]` = element `j + 32` (`32..48`)
///     - bits `[7:6]` = element `j + 48` (`48..64`)
///   Value `u2 ∈ {0, 1, 2, 3}` decodes symmetrically as `(u2 - 1.5) * scale`.
/// - `scales`: starts at `align_up(rows * cols / 4, 128)`, `[rows, cols / 64]` f16 LE.
/// - Total size aligned up to 128 bytes.
#[inline]
pub fn q2_g64_scales_offset(rows: usize, cols: usize) -> usize {
    align_up((rows * (cols / 4)) as u64, DATA_ALIGN) as usize
}

#[inline]
pub fn q2_g64_total_bytes(rows: usize, cols: usize) -> usize {
    let sc_off = q2_g64_scales_offset(rows, cols);
    align_up((sc_off + rows * (cols / 64) * 2) as u64, DATA_ALIGN) as usize
}

/// Quantize a single row of `cols` f32 values into MSE-clipped `Q2_G64` (`cols % 64 == 0`).
pub fn quantize_row_q2_g64(row: &[f32], qs_dst: &mut [u8], sc_dst: &mut [u16]) {
    let cols = row.len();
    debug_assert_eq!(cols % 64, 0);
    debug_assert_eq!(qs_dst.len(), cols / 4);
    debug_assert_eq!(sc_dst.len(), cols / 64);

    let n_groups = cols / 64;
    for g in 0..n_groups {
        let blk = &row[g * 64..(g + 1) * 64];
        let qd = &mut qs_dst[g * 16..(g + 1) * 16];
        let (best_h, best_s) = find_q2_mse_scale(blk);
        sc_dst[g] = best_h;
        if best_s <= 0.0 {
            qd.fill(0);
            continue;
        }
        let inv = 1.0 / best_s;
        for j in 0..16 {
            let q0 = ((blk[j] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q1 = ((blk[j + 16] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q2 = ((blk[j + 32] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            let q3 = ((blk[j + 48] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
            qd[j] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
        }
    }
}

/// Dequantize a single `Q2_G64` row (`qs`: `cols/4` bytes, `sc_bytes`: `(cols/64)*2` LE f16 bytes) into `dst`.
pub fn dequantize_row_q2_g64(qs: &[u8], sc_bytes: &[u8], dst: &mut [f32]) {
    let cols = dst.len();
    debug_assert_eq!(cols % 64, 0);
    let n_groups = cols / 64;
    for g in 0..n_groups {
        let sc = f16_to_f32(u16::from_le_bytes([sc_bytes[g * 2], sc_bytes[g * 2 + 1]]));
        let qb = &qs[g * 16..(g + 1) * 16];
        let out = &mut dst[g * 64..(g + 1) * 64];
        for j in 0..16 {
            let b = qb[j];
            out[j] = ((b & 3) as f32 - 1.5) * sc;
            out[j + 16] = (((b >> 2) & 3) as f32 - 1.5) * sc;
            out[j + 32] = (((b >> 4) & 3) as f32 - 1.5) * sc;
            out[j + 48] = (((b >> 6) & 3) as f32 - 1.5) * sc;
        }
    }
}

/// Quantize a full `[rows, cols]` f32 matrix into MSE-clipped `Q2_G64` SoA byte buffer.
pub fn quantize_matrix_q2_g64(w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(cols % 64, 0);
    let sc_off = q2_g64_scales_offset(rows, cols);
    let total = q2_g64_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let n_groups = cols / 64;
    let q_stride = cols / 4;
    let s_stride = n_groups * 2;
    let mut sc_tmp = vec![0u16; n_groups];

    let (qs_all, sc_rest) = out.split_at_mut(sc_off);
    for r in 0..rows {
        let row_f32 = &w[r * cols..(r + 1) * cols];
        quantize_row_q2_g64(
            row_f32,
            &mut qs_all[r * q_stride..(r + 1) * q_stride],
            &mut sc_tmp,
        );
        let sc_dst = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
        for (g, &h) in sc_tmp.iter().enumerate() {
            let b = h.to_le_bytes();
            sc_dst[g * 2] = b[0];
            sc_dst[g * 2 + 1] = b[1];
        }
    }
    out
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

/// Find the f16 scale minimizing symmetric 3-bit (`{-3.5, -2.5, ..., +3.5} * s`) group MSE.
#[inline]
pub(crate) fn find_q3_mse_scale(blk: &[f32]) -> (u16, f32) {
    let mut amax = 0.0f32;
    for &v in blk {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        return (0, 0.0);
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
    (best_h, best_s)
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
        let lo2 = &mut lo2_out[g * 8..(g + 1) * 8];
        let hi1 = &mut hi1_out[g * 4..(g + 1) * 4];
        let (best_h, best_s) = find_q3_mse_scale(blk);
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

    /// Weights trained for 4 bits sit on a grid whose extreme is code +7 or -8; clipping must find it.
    #[test]
    fn q4_g32_mse_stores_qat_weights_without_loss() {
        for (lo, hi) in [(-7i32, 7i32), (-8, 7), (-8, 5)] {
            let step = 0.0123f32;
            let src: Vec<f32> = (0..32).map(|i| (lo + i * 5 % (hi - lo + 1)) as f32 * step).collect();
            let (mut qs, mut sc, mut out) = ([0u8; 16], [0u16; 1], [0.0f32; 32]);
            quantize_row_q4_g32_mse(&src, &mut qs, &mut sc);
            dequantize_row_q4_g32(&qs, &sc[0].to_le_bytes(), &mut out);
            for (a, b) in src.iter().zip(&out) {
                assert!((a - b).abs() < 1e-3 * step * 8.0, "{lo}..{hi}: {a} vs {b}");
            }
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

    #[test]
    fn fwht_orthogonality_and_dot_invariance() {
        let dims = [1536usize, 2048, 2560, 6144, 9216, 10240, 12288];
        for &log2_b in &[6u32, 7u32] {
            for &n in &dims {
                let x = gen_gaussian(n, 0x517c_c1b7_2722_0a95 ^ (n as u64) ^ ((log2_b as u64) << 32));
                let w = gen_gaussian(n, 0x94d0_49bb_1331_11eb ^ (n as u64) ^ ((log2_b as u64) << 32));

                let norm_x: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                let mut hx = x.clone();
                fwht_inplace(&mut hx, log2_b);
                let norm_hx: f64 = hx.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                let norm_rel = (norm_hx - norm_x).abs() / norm_x;
                assert!(
                    norm_rel < 2e-6,
                    "B={} n={n}: ||Hx|| norm drift rel={norm_rel:e}",
                    1usize << log2_b
                );

                // H·H = I
                let mut hhx = hx.clone();
                fwht_inplace(&mut hhx, log2_b);
                let mut err_sq = 0.0f64;
                for i in 0..n {
                    let d = (hhx[i] - x[i]) as f64;
                    err_sq += d * d;
                }
                let inv_rel = err_sq.sqrt() / norm_x;
                assert!(
                    inv_rel < 2e-6,
                    "B={} n={n}: H·H != I rel={inv_rel:e}",
                    1usize << log2_b
                );

                // dot(W·H, x·H) == dot(W, x)
                let mut hw = w.clone();
                hadamard_rotate_rows(&mut hw, 1, n, log2_b);
                let dot_orig: f64 = w.iter().zip(&x).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let dot_rot: f64 = hw.iter().zip(&hx).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let norm_w: f64 = w.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                let dot_rel = (dot_rot - dot_orig).abs() / (norm_w * norm_x).max(1e-12);
                assert!(
                    dot_rel < 1e-5,
                    "B={} n={n}: dot mismatch orig={dot_orig} rot={dot_rot} rel={dot_rel:e}",
                    1usize << log2_b
                );
            }
        }
    }

    #[test]
    fn q2_g64_bit_layout_and_dot_accuracy() {
        // Exact bit-level test for all 64 positions
        let mut exact = [0.0f32; 64];
        let mut exp_u2 = [0u8; 64];
        for i in 0..64 {
            let u = ((i * 3 + 1) & 3) as u8;
            exp_u2[i] = u;
            exact[i] = (u as f32) - 1.5;
        }
        let mut qs = [0u8; 16];
        let mut sc = [0u16; 1];
        quantize_row_q2_g64(&exact, &mut qs, &mut sc);
        assert_eq!(f16_to_f32(sc[0]), 1.0);
        for j in 0..16 {
            let exp_b = exp_u2[j]
                | (exp_u2[j + 16] << 2)
                | (exp_u2[j + 32] << 4)
                | (exp_u2[j + 48] << 6);
            assert_eq!(qs[j], exp_b, "q2_g64 byte mismatch at j={j}");
        }
        let sc_b = sc[0].to_le_bytes();
        let mut deq = [0.0f32; 64];
        dequantize_row_q2_g64(&qs, &sc_b, &mut deq);
        for i in 0..64 {
            assert!((deq[i] - exact[i]).abs() < 1e-6);
        }

        // Matrix packing + Q8_G32 activation dot equivalence
        let rows = 8;
        let cols = 512;
        let w = gen_gaussian(rows * cols, 0x243f_6a88_85a3_08d3);
        let x = gen_gaussian(cols, 0x1319_8a2e_0370_7344);
        let mat = quantize_matrix_q2_g64(&w, rows, cols);
        let sc_off = q2_g64_scales_offset(rows, cols);
        assert_eq!(mat.len(), q2_g64_total_bytes(rows, cols));
        assert_eq!(sc_off % 128, 0);
        assert_eq!(mat.len() % 128, 0);

        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; cols / 32];
        let mut xsum = vec![0i32; cols / 32];
        quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);

        let mut w_deq = vec![0.0f32; cols];
        for r in 0..rows {
            let qr = &mat[r * (cols / 4)..(r + 1) * (cols / 4)];
            let sr = &mat[sc_off + r * (cols / 64) * 2..sc_off + (r + 1) * (cols / 64) * 2];
            dequantize_row_q2_g64(qr, sr, &mut w_deq);

            let mut acc = 0.0f32;
            for g in 0..(cols / 64) {
                let wsc = f16_to_f32(u16::from_le_bytes([sr[g * 2], sr[g * 2 + 1]]));
                let qb = &qr[g * 16..(g + 1) * 16];
                let x0 = &xq[g * 64..g * 64 + 16];
                let x1 = &xq[g * 64 + 16..g * 64 + 32];
                let x2 = &xq[g * 64 + 32..g * 64 + 48];
                let x3 = &xq[g * 64 + 48..g * 64 + 64];
                let mut d_lo = 0i32;
                let mut d_hi = 0i32;
                for j in 0..16 {
                    let b = qb[j];
                    d_lo += ((b & 3) as i32) * (x0[j] as i32)
                        + (((b >> 2) & 3) as i32) * (x1[j] as i32);
                    d_hi += (((b >> 4) & 3) as i32) * (x2[j] as i32)
                        + (((b >> 6) & 3) as i32) * (x3[j] as i32);
                }
                acc += ((d_lo as f32 - 1.5 * xsum[2 * g] as f32) * xsc[2 * g]
                    + (d_hi as f32 - 1.5 * xsum[2 * g + 1] as f32) * xsc[2 * g + 1])
                    * wsc;
            }
            let mut ref_deq = 0.0f32;
            for g in 0..(cols / 32) {
                for j in 0..32 {
                    ref_deq += w_deq[g * 32 + j] * (xq[g * 32 + j] as f32 * xsc[g]);
                }
            }
            assert!((acc - ref_deq).abs() < 1e-3, "row {r}: acc={acc} ref={ref_deq}");
        }
    }

    fn sqnr_db(sig: &[f32], recon: &[f32]) -> f64 {
        let mut sp = 0.0f64;
        let mut ep = 0.0f64;
        for (&a, &b) in sig.iter().zip(recon.iter()) {
            sp += (a as f64) * (a as f64);
            let d = (a - b) as f64;
            ep += d * d;
        }
        10.0 * (sp / ep.max(1e-30)).log10()
    }

    fn eval_scheme_sqnr(
        w_orig: &[f32],
        rows: usize,
        cols: usize,
        xs: &[Vec<f32>],
        scheme: &str,
        log2_b: u32,
    ) -> (f64, f64) {
        let mut w_work = w_orig.to_vec();
        if log2_b > 0 {
            hadamard_rotate_rows(&mut w_work, rows, cols, log2_b);
        }
        let mut w_deq = vec![0.0f32; rows * cols];
        match scheme {
            "q2_g32_minmax" => {
                let mut qs = vec![0u8; cols / 4];
                let mut sc = vec![0u16; cols / 32];
                for r in 0..rows {
                    quantize_row_q2_g32(&w_work[r * cols..(r + 1) * cols], &mut qs, &mut sc);
                    let sc_b: Vec<u8> = sc.iter().flat_map(|h| h.to_le_bytes()).collect();
                    dequantize_row_q2_g32(&qs, &sc_b, &mut w_deq[r * cols..(r + 1) * cols]);
                }
            }
            "q2_g32_mse" => {
                let mut qs = vec![0u8; cols / 4];
                let mut sc = vec![0u16; cols / 32];
                for r in 0..rows {
                    quantize_row_q2_g32_mse(&w_work[r * cols..(r + 1) * cols], &mut qs, &mut sc);
                    let sc_b: Vec<u8> = sc.iter().flat_map(|h| h.to_le_bytes()).collect();
                    dequantize_row_q2_g32(&qs, &sc_b, &mut w_deq[r * cols..(r + 1) * cols]);
                }
            }
            "q2_g64_mse" => {
                let mut qs = vec![0u8; cols / 4];
                let mut sc = vec![0u16; cols / 64];
                for r in 0..rows {
                    quantize_row_q2_g64(&w_work[r * cols..(r + 1) * cols], &mut qs, &mut sc);
                    let sc_b: Vec<u8> = sc.iter().flat_map(|h| h.to_le_bytes()).collect();
                    dequantize_row_q2_g64(&qs, &sc_b, &mut w_deq[r * cols..(r + 1) * cols]);
                }
            }
            "q3_g32_mse" => {
                let mut lo2 = vec![0u8; cols / 4];
                let mut hi1 = vec![0u8; cols / 8];
                let mut sc = vec![0u16; cols / 32];
                for r in 0..rows {
                    quantize_row_q3_g32(&w_work[r * cols..(r + 1) * cols], &mut lo2, &mut hi1, &mut sc);
                    dequantize_row_q3_g32(&lo2, &hi1, &sc, &mut w_deq[r * cols..(r + 1) * cols]);
                }
            }
            _ => unreachable!(),
        }
        // Weight SQNR in rotated domain equals weight SQNR in original domain because H is orthogonal
        let w_sqnr = sqnr_db(&w_work, &w_deq);

        // Output GEMV SQNR (y = W·x with Q8_G32 activations, as CPU path does)
        let mut y_ref = Vec::with_capacity(xs.len() * rows);
        let mut y_hat = Vec::with_capacity(xs.len() * rows);
        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; cols / 32];
        let mut xsum = vec![0i32; cols / 32];
        for x in xs {
            for r in 0..rows {
                let mut acc = 0.0f64;
                let wr = &w_orig[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    acc += (wr[c] as f64) * (x[c] as f64);
                }
                y_ref.push(acc as f32);
            }
            let mut x_in = x.clone();
            if log2_b > 0 {
                fwht_inplace(&mut x_in, log2_b);
            }
            quantize_act_q8_g32(&x_in, &mut xq, &mut xsc, &mut xsum);
            let mut x_deq = vec![0.0f32; cols];
            for g in 0..(cols / 32) {
                for j in 0..32 {
                    x_deq[g * 32 + j] = (xq[g * 32 + j] as f32) * xsc[g];
                }
            }
            for r in 0..rows {
                let mut acc = 0.0f64;
                let wr = &w_deq[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    acc += (wr[c] as f64) * (x_deq[c] as f64);
                }
                y_hat.push(acc as f32);
            }
        }
        let y_sqnr = sqnr_db(&y_ref, &y_hat);
        (w_sqnr, y_sqnr)
    }

    /// Generate heavy-tailed matrix (Student-t-like mixture + outlier columns) and heavy-tailed activations.
    fn gen_heavy_tailed_test_data(rows: usize, cols: usize, n_acts: usize) -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut w = gen_gaussian(rows * cols, 0xfeed_face_cafe_babe);
        let g2 = gen_gaussian(rows * cols, 0x1111_2222_3333_4444);
        // Student-t-like heavy tails (divide by chi-like denominator) + 2% outlier columns (8x)
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let denom = (g2[idx] * g2[idx] + 0.25).sqrt();
                w[idx] = (w[idx] / denom).clamp(-12.0, 12.0) * 0.05;
                if c % 50 == 3 {
                    w[idx] *= 8.0;
                }
            }
        }
        let mut xs = Vec::with_capacity(n_acts);
        for a in 0..n_acts {
            let mut x = gen_gaussian(cols, 0xdead_beef_0000_0000 ^ (a as u64 * 0x9e37));
            // Inject classic LLM outlier activation channels (15x-25x spikes on ~1.5% channels)
            for c in 0..cols {
                if c % 64 == 7 {
                    x[c] = (if (c + a) % 2 == 0 { 1.0 } else { -1.0 }) * 20.0 + x[c];
                } else if c % 50 == 3 {
                    x[c] *= 10.0;
                }
            }
            xs.push(x);
        }
        (w, xs)
    }

    #[test]
    fn hadamard_mse_q2_sqnr_synthetic_table() {
        let rows = 128;
        let cols = 2560;
        let (w, xs) = gen_heavy_tailed_test_data(rows, cols, 8);

        let (w_mm, y_mm) = eval_scheme_sqnr(&w, rows, cols, &xs, "q2_g32_minmax", 0);
        let (w_mse, y_mse) = eval_scheme_sqnr(&w, rows, cols, &xs, "q2_g32_mse", 0);
        let (w_r64_g32, y_r64_g32) = eval_scheme_sqnr(&w, rows, cols, &xs, "q2_g32_mse", 6);
        let (w_r128_g32, y_r128_g32) = eval_scheme_sqnr(&w, rows, cols, &xs, "q2_g32_mse", 7);
        let (w_r64_g64, y_r64_g64) = eval_scheme_sqnr(&w, rows, cols, &xs, "q2_g64_mse", 6);
        let (w_r128_g64, y_r128_g64) = eval_scheme_sqnr(&w, rows, cols, &xs, "q2_g64_mse", 7);
        let (w_r64_q3, y_r64_q3) = eval_scheme_sqnr(&w, rows, cols, &xs, "q3_g32_mse", 6);
        let (w_r128_q3, y_r128_q3) = eval_scheme_sqnr(&w, rows, cols, &xs, "q3_g32_mse", 7);

        eprintln!("\n=== Synthetic Heavy-Tailed SQNR Table ({rows}x{cols}) ===");
        eprintln!("  unrot min-max Q2_G32:  W={w_mm:6.2} dB   GEMV={y_mm:6.2} dB");
        eprintln!("  unrot MSE     Q2_G32:  W={w_mse:6.2} dB   GEMV={y_mse:6.2} dB");
        eprintln!("  rot64 MSE     Q2_G32:  W={w_r64_g32:6.2} dB   GEMV={y_r64_g32:6.2} dB");
        eprintln!("  rot128 MSE    Q2_G32:  W={w_r128_g32:6.2} dB   GEMV={y_r128_g32:6.2} dB");
        eprintln!("  rot64 MSE     Q2_G64:  W={w_r64_g64:6.2} dB   GEMV={y_r64_g64:6.2} dB");
        eprintln!("  rot128 MSE    Q2_G64:  W={w_r128_g64:6.2} dB   GEMV={y_r128_g64:6.2} dB");
        eprintln!("  rot64 MSE     Q3_G32:  W={w_r64_q3:6.2} dB   GEMV={y_r64_q3:6.2} dB");
        eprintln!("  rot128 MSE    Q3_G32:  W={w_r128_q3:6.2} dB   GEMV={y_r128_q3:6.2} dB");

        // Assert rotated MSE Q2 decisively beats unrotated min-max Q2 on both weights and GEMV
        assert!(
            w_r64_g32 > w_mm + 2.0,
            "rot64 MSE Q2_G32 ({w_r64_g32:.2}) should beat unrot minmax ({w_mm:.2}) by >2 dB"
        );
        assert!(
            w_r64_g64 > w_mm + 1.5,
            "rot64 MSE Q2_G64 ({w_r64_g64:.2}) should beat unrot minmax ({w_mm:.2}) by >1.5 dB"
        );
        assert!(
            y_r64_g64 > y_mm + 2.0,
            "rot64 MSE Q2_G64 GEMV ({y_r64_g64:.2}) should beat unrot minmax ({y_mm:.2}) by >2 dB"
        );
        assert!(
            w_r128_g64 > w_mm + 1.5 && y_r128_g64 > y_mm + 2.0,
            "rot128 MSE Q2_G64 should beat unrot minmax by >1.5 dB W / >2 dB GEMV"
        );
    }

    #[test]
    #[ignore]
    fn real_weights_hadamard_sqnr_report() {
        use crate::gguf::GgufFile;
        use crate::gguf_quant::dequantize_gguf_row;
        use crate::json::{JsonValue, parse_json};
        use std::fs::File;
        use std::io::{Read, Seek, SeekFrom};
        use std::path::Path;

        let report_tensor = |label: &str, w: &[f32], rows: usize, cols: usize| {
            let mut xs = Vec::with_capacity(6);
            for a in 0..6 {
                let mut x = gen_gaussian(cols, 0xabcd_0001 ^ (a as u64 * 0x7f4a_7c15));
                for c in 0..cols {
                    if c % 64 == 7 {
                        x[c] += if (c + a) % 2 == 0 { 18.0 } else { -18.0 };
                    }
                }
                xs.push(x);
            }
            let (w_mm, y_mm) = eval_scheme_sqnr(w, rows, cols, &xs, "q2_g32_minmax", 0);
            let (w_mse, y_mse) = eval_scheme_sqnr(w, rows, cols, &xs, "q2_g32_mse", 0);
            let (w_r64_g32, y_r64_g32) = eval_scheme_sqnr(w, rows, cols, &xs, "q2_g32_mse", 6);
            let (w_r128_g32, y_r128_g32) = eval_scheme_sqnr(w, rows, cols, &xs, "q2_g32_mse", 7);
            let (w_r64_g64, y_r64_g64) = eval_scheme_sqnr(w, rows, cols, &xs, "q2_g64_mse", 6);
            let (w_r128_g64, y_r128_g64) = eval_scheme_sqnr(w, rows, cols, &xs, "q2_g64_mse", 7);
            let (w_u_q3, y_u_q3) = eval_scheme_sqnr(w, rows, cols, &xs, "q3_g32_mse", 0);
            let (w_r64_q3, y_r64_q3) = eval_scheme_sqnr(w, rows, cols, &xs, "q3_g32_mse", 6);
            let (w_r128_q3, y_r128_q3) = eval_scheme_sqnr(w, rows, cols, &xs, "q3_g32_mse", 7);
            eprintln!("\n--- {label} (sampled {rows}x{cols}) ---");
            eprintln!("  unrot minmax Q2_G32:  W={w_mm:6.2} dB   GEMV={y_mm:6.2} dB");
            eprintln!("  unrot MSE    Q2_G32:  W={w_mse:6.2} dB   GEMV={y_mse:6.2} dB");
            eprintln!("  rot64 MSE    Q2_G32:  W={w_r64_g32:6.2} dB   GEMV={y_r64_g32:6.2} dB");
            eprintln!("  rot128 MSE   Q2_G32:  W={w_r128_g32:6.2} dB   GEMV={y_r128_g32:6.2} dB");
            eprintln!("  rot64 MSE    Q2_G64:  W={w_r64_g64:6.2} dB   GEMV={y_r64_g64:6.2} dB");
            eprintln!("  rot128 MSE   Q2_G64:  W={w_r128_g64:6.2} dB   GEMV={y_r128_g64:6.2} dB");
            eprintln!("  unrot MSE    Q3_G32:  W={w_u_q3:6.2} dB   GEMV={y_u_q3:6.2} dB");
            eprintln!("  rot64 MSE    Q3_G32:  W={w_r64_q3:6.2} dB   GEMV={y_r64_q3:6.2} dB");
            eprintln!("  rot128 MSE   Q3_G32:  W={w_r128_q3:6.2} dB   GEMV={y_r128_q3:6.2} dB");
        };

        // 1. Gemma-4 E4B BF16 safetensors
        let st_path = Path::new("/srv/code/aegon/.local/models/gemma-4-E4B-it/model.safetensors");
        if st_path.exists() {
            let mut f = File::open(st_path).unwrap();
            let mut lb = [0u8; 8];
            f.read_exact(&mut lb).unwrap();
            let hlen = u64::from_le_bytes(lb) as usize;
            let mut hbytes = vec![0u8; hlen];
            f.read_exact(&mut hbytes).unwrap();
            let base = 8 + hlen as u64;
            let root = parse_json(&hbytes).unwrap();
            let obj = root.as_obj().unwrap();
            let tensors = [
                "model.language_model.layers.0.mlp.down_proj.weight",
                "model.language_model.layers.10.mlp.gate_proj.weight",
                "model.language_model.layers.10.mlp.down_proj.weight",
                "model.language_model.layers.10.self_attn.q_proj.weight",
                "model.language_model.layers.10.self_attn.o_proj.weight",
                "model.language_model.layers.20.mlp.down_proj.weight",
            ];
            for name in tensors {
                if let Some(info) = obj.get(name) {
                    let shape: Vec<usize> = info
                        .get("shape")
                        .and_then(JsonValue::as_arr)
                        .unwrap()
                        .iter()
                        .filter_map(JsonValue::as_u64)
                        .map(|v| v as usize)
                        .collect();
                    let offs = info.get("data_offsets").and_then(JsonValue::as_arr).unwrap();
                    let s = offs[0].as_u64().unwrap();
                    let total_rows = shape[0];
                    let cols = shape[1];
                    let rows = total_rows.min(128);
                    let mut raw = vec![0u8; rows * cols * 2];
                    f.seek(SeekFrom::Start(base + s)).unwrap();
                    f.read_exact(&mut raw).unwrap();
                    let mut w = vec![0.0f32; rows * cols];
                    for (i, ch) in raw.chunks_exact(2).enumerate() {
                        w[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                    }
                    report_tensor(&format!("Gemma4-E4B BF16 {name}"), &w, rows, cols);
                }
            }
        }

        // 2. Qwen3.5-4B GGUF
        let gguf_path = Path::new("/srv/code/aegon/.local/models/unsloth/Qwen3.5-4B-Q4_K_M.gguf");
        if gguf_path.exists() {
            let g = GgufFile::open(gguf_path).unwrap();
            let tensors = [
                "blk.0.ffn_down.weight",
                "blk.10.ffn_gate.weight",
                "blk.10.ffn_down.weight",
                "blk.11.attn_q.weight",
                "blk.11.attn_output.weight",
                "blk.10.ssm_out.weight",
            ];
            for name in tensors {
                if let Ok((info, bytes)) = g.tensor(name) {
                    let cols = info.dims[0] as usize;
                    let total_rows = info.dims[1] as usize;
                    let rows = total_rows.min(128);
                    let row_in = info.ggml_type.row_bytes(cols).unwrap();
                    let mut w = vec![0.0f32; rows * cols];
                    for r in 0..rows {
                        dequantize_gguf_row(
                            info.ggml_type,
                            &bytes[r * row_in..(r + 1) * row_in],
                            &mut w[r * cols..(r + 1) * cols],
                        )
                        .unwrap();
                    }
                    report_tensor(&format!("Qwen3.5-4B GGUF {name}"), &w, rows, cols);
                }
            }
        }
    }
}
