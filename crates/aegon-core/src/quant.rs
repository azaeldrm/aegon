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
}
