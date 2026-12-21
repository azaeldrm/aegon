//! Clean-room GGUF block dequantization & dot-product kernels.
//! Supports F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K, IQ4_NL.

use crate::gguf::GgmlType;
use crate::quant::{bf16_to_f32, f16_to_f32};

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn f16_bits_to_f32_hw(bits: u16) -> f32 {
    let out: f32;
    unsafe {
        core::arch::asm!(
            "fmov {h:h}, {b:w}",
            "fcvt {o:s}, {h:h}",
            b = in(reg) bits as u32,
            h = lateout(vreg) _,
            o = lateout(vreg) out,
            options(pure, nomem, nostack)
        );
    }
    out
}

#[inline]
fn rd_f16(b: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([b[off], b[off + 1]]);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe { f16_bits_to_f32_hw(bits) };
        }
    }
    f16_to_f32(bits)
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize a single GGUF row of `cols` elements into `dst[0..cols]`.
pub fn dequantize_gguf_row(ty: GgmlType, row_bytes: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let cols = dst.len();
    match ty {
        GgmlType::F32 => {
            for (i, ch) in row_bytes.chunks_exact(4).take(cols).enumerate() {
                dst[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        GgmlType::F16 => {
            for (i, ch) in row_bytes.chunks_exact(2).take(cols).enumerate() {
                dst[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        GgmlType::BF16 => {
            for (i, ch) in row_bytes.chunks_exact(2).take(cols).enumerate() {
                dst[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        GgmlType::Q4_0 => {
            for (b, blk) in row_bytes.chunks_exact(18).enumerate() {
                let d = rd_f16(blk, 0);
                let base = b * 32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    dst[base + j] = ((byte & 0x0f) as i32 - 8) as f32 * d;
                    dst[base + j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (b, blk) in row_bytes.chunks_exact(20).enumerate() {
                let d = rd_f16(blk, 0);
                let m = rd_f16(blk, 2);
                let base = b * 32;
                for j in 0..16 {
                    let byte = blk[4 + j];
                    dst[base + j] = (byte & 0x0f) as f32 * d + m;
                    dst[base + j + 16] = (byte >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::IQ4NL => {
            for (b, blk) in row_bytes.chunks_exact(18).enumerate() {
                let d = rd_f16(blk, 0);
                let base = b * 32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    dst[base + j] = KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32 * d;
                    dst[base + j + 16] = KVALUES_IQ4NL[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (b, blk) in row_bytes.chunks_exact(34).enumerate() {
                let d = rd_f16(blk, 0);
                let base = b * 32;
                for j in 0..32 {
                    dst[base + j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4K => {
            for (b, blk) in row_bytes.chunks_exact(144).enumerate() {
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut out_off = b * 256;
                let mut is = 0usize;
                for c in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[c * 32..(c + 1) * 32];
                    for l in 0..32 {
                        dst[out_off + l] = d1 * (q[l] & 0x0f) as f32 - min1;
                    }
                    for l in 0..32 {
                        dst[out_off + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                    out_off += 64;
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            for (b, blk) in row_bytes.chunks_exact(176).enumerate() {
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut out_off = b * 256;
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for c in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[c * 32..(c + 1) * 32];
                    for l in 0..32 {
                        let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[out_off + l] = d1 * ((q[l] & 0x0f) + hi1) as f32 - min1;
                        dst[out_off + 32 + l] = d2 * ((q[l] >> 4) + hi2) as f32 - min2;
                    }
                    out_off += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            for (b, blk) in row_bytes.chunks_exact(210).enumerate() {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = rd_f16(blk, 208);
                let base = b * 256;
                for n in 0..2 {
                    let ql_c = &ql[n * 64..(n + 1) * 64];
                    let qh_c = &qh[n * 32..(n + 1) * 32];
                    let sc_c = &sc[n * 8..(n + 1) * 8];
                    let out_c = &mut dst[base + n * 128..base + (n + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_c[l] & 0x0f) | (((qh_c[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_c[l + 32] & 0x0f) | (((qh_c[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_c[l] >> 4) | (((qh_c[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_c[l + 32] >> 4) | (((qh_c[l] >> 6) & 3) << 4)) as i32 - 32;
                        out_c[l] = d * (sc_c[is] as i8) as f32 * q1 as f32;
                        out_c[l + 32] = d * (sc_c[is + 2] as i8) as f32 * q2 as f32;
                        out_c[l + 64] = d * (sc_c[is + 4] as i8) as f32 * q3 as f32;
                        out_c[l + 96] = d * (sc_c[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::Q2K => {
            for (b, blk) in row_bytes.chunks_exact(84).enumerate() {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = rd_f16(blk, 80);
                let dmin = rd_f16(blk, 82);
                let mut out_off = b * 256;
                let mut is = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let sc = scales[is];
                        let dl = d * (sc & 0x0f) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            dst[out_off + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                        }
                        let sc2 = scales[is];
                        let dl2 = d * (sc2 & 0x0f) as f32;
                        let ml2 = dmin * (sc2 >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            dst[out_off + 16 + l] = dl2 * ((q[l + 16] >> shift) & 3) as f32 - ml2;
                        }
                        out_off += 32;
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            for (b, blk) in row_bytes.chunks_exact(110).enumerate() {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = rd_f16(blk, 108);
                // Unpack 16 6-bit signed scales from 12 bytes
                let mut sc_i8 = [0i8; 16];
                let a0 = u32::from_le_bytes(sc_raw[0..4].try_into().unwrap());
                let a1 = u32::from_le_bytes(sc_raw[4..8].try_into().unwrap());
                let a2 = u32::from_le_bytes(sc_raw[8..12].try_into().unwrap());
                let tmp0 = (a0 & 0x0f0f_0f0f) | ((a2 & 0x0303_0303) << 4);
                let tmp1 = (a1 & 0x0f0f_0f0f) | (((a2 >> 2) & 0x0303_0303) << 4);
                let tmp2 = ((a0 >> 4) & 0x0f0f_0f0f) | (((a2 >> 4) & 0x0303_0303) << 4);
                let tmp3 = ((a1 >> 4) & 0x0f0f_0f0f) | (((a2 >> 6) & 0x0303_0303) << 4);
                for i in 0..4 {
                    sc_i8[i] = ((tmp0 >> (i * 8)) as u8 & 0x3f) as i8 - 32;
                    sc_i8[4 + i] = ((tmp1 >> (i * 8)) as u8 & 0x3f) as i8 - 32;
                    sc_i8[8 + i] = ((tmp2 >> (i * 8)) as u8 & 0x3f) as i8 - 32;
                    sc_i8[12 + i] = ((tmp3 >> (i * 8)) as u8 & 0x3f) as i8 - 32;
                }
                let mut out_off = b * 256;
                let mut is = 0usize;
                let mut m: u8 = 1;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let dl1 = d_all * sc_i8[is] as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = (((q[l] >> shift) & 3) as i32) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            dst[out_off + l] = dl1 * qv as f32;
                        }
                        let dl2 = d_all * sc_i8[is] as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = (((q[l + 16] >> shift) & 3) as i32) - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                            dst[out_off + 16 + l] = dl2 * qv as f32;
                        }
                        out_off += 32;
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
        }
        other => return Err(format!("dequantize_gguf_row unsupported type {other:?}")),
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q4k_aarch64_dotprod(row_bytes: &[u8], xq: &[i8], xsc: &[f32], xsum: &[i32]) -> f32 {
    use core::arch::aarch64::*;
    let mask_0f = vdupq_n_u8(0x0f);
    let z32 = vdupq_n_s32(0);
    let mut acc = 0.0f32;

    for (b, blk) in row_bytes.chunks_exact(144).enumerate() {
        let d = rd_f16(blk, 0);
        let dmin = rd_f16(blk, 2);
        let scales = &blk[4..16];
        let qs_ptr = blk.as_ptr().wrapping_add(16);
        let g_base = b * 8;
        let mut is = 0usize;
        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let g0 = g_base + is;
            let g1 = g0 + 1;
            let q_ptr = qs_ptr.wrapping_add(c * 32);
            let x0_ptr = xq.as_ptr().wrapping_add(g0 * 32);
            let x1_ptr = xq.as_ptr().wrapping_add(g1 * 32);

            let q0 = unsafe { vld1q_u8(q_ptr) };
            let q1 = unsafe { vld1q_u8(q_ptr.wrapping_add(16)) };
            let lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask_0f));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask_0f));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1));

            let xv0_0 = unsafe { vld1q_s8(x0_ptr) };
            let xv0_1 = unsafe { vld1q_s8(x0_ptr.wrapping_add(16)) };
            let xv1_0 = unsafe { vld1q_s8(x1_ptr) };
            let xv1_1 = unsafe { vld1q_s8(x1_ptr.wrapping_add(16)) };

            let d0 = vdotq_s32(vdotq_s32(z32, lo0, xv0_0), lo1, xv0_1);
            let d1 = vdotq_s32(vdotq_s32(z32, hi0, xv1_0), hi1, xv1_1);
            let dot0 = vaddvq_s32(d0);
            let dot1 = vaddvq_s32(d1);

            acc += (d * sc1 as f32 * dot0 as f32 - dmin * m1 as f32 * xsum[g0] as f32) * xsc[g0];
            acc += (d * sc2 as f32 * dot1 as f32 - dmin * m2 as f32 * xsum[g1] as f32) * xsc[g1];
            is += 2;
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q8_0_aarch64_dotprod(row_bytes: &[u8], xq: &[i8], xsc: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let z32 = vdupq_n_s32(0);
    let mut acc = 0.0f32;
    for (g, blk) in row_bytes.chunks_exact(34).enumerate() {
        let d = rd_f16(blk, 0);
        let q_ptr = blk.as_ptr().wrapping_add(2) as *const i8;
        let x_ptr = xq.as_ptr().wrapping_add(g * 32);
        let q0 = unsafe { vld1q_s8(q_ptr) };
        let q1 = unsafe { vld1q_s8(q_ptr.wrapping_add(16)) };
        let x0 = unsafe { vld1q_s8(x_ptr) };
        let x1 = unsafe { vld1q_s8(x_ptr.wrapping_add(16)) };
        let dot = vaddvq_s32(vdotq_s32(vdotq_s32(z32, q0, x0), q1, x1));
        acc += (dot as f32) * (d * xsc[g]);
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q2k_aarch64_dotprod(row_bytes: &[u8], xq: &[i8], xsc: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let mask_03 = vdupq_n_u8(0x03);
    let z32 = vdupq_n_s32(0);
    let mut acc = 0.0f32;

    for (b, blk) in row_bytes.chunks_exact(84).enumerate() {
        let scales = &blk[0..16];
        let qs_ptr = blk.as_ptr().wrapping_add(16);
        let d = rd_f16(blk, 80);
        let dmin = rd_f16(blk, 82);
        let g_base = b * 8;
        let mut is = 0usize;

        for n in 0..2 {
            let q_ptr = qs_ptr.wrapping_add(n * 32);
            let mut q_lo = unsafe { vld1q_u8(q_ptr) };
            let mut q_hi = unsafe { vld1q_u8(q_ptr.wrapping_add(16)) };
            for j in 0..4 {
                let g = g_base + n * 4 + j;
                let x_ptr = xq.as_ptr().wrapping_add(g * 32);
                let x0 = unsafe { vld1q_s8(x_ptr) };
                let x1 = unsafe { vld1q_s8(x_ptr.wrapping_add(16)) };

                let w0 = vreinterpretq_s8_u8(vandq_u8(q_lo, mask_03));
                let w1 = vreinterpretq_s8_u8(vandq_u8(q_hi, mask_03));
                let dot0 = vaddvq_s32(vdotq_s32(z32, w0, x0));
                let dot1 = vaddvq_s32(vdotq_s32(z32, w1, x1));
                let sum0 = vaddlvq_s8(x0) as i32;
                let sum1 = vaddlvq_s8(x1) as i32;

                let s0 = scales[is];
                let s1 = scales[is + 1];
                is += 2;

                let term0 = d * (s0 & 0x0f) as f32 * dot0 as f32 - dmin * (s0 >> 4) as f32 * sum0 as f32;
                let term1 = d * (s1 & 0x0f) as f32 * dot1 as f32 - dmin * (s1 >> 4) as f32 * sum1 as f32;
                acc += (term0 + term1) * xsc[g];

                q_lo = vshrq_n_u8::<2>(q_lo);
                q_hi = vshrq_n_u8::<2>(q_hi);
            }
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q6k_aarch64_dotprod(row_bytes: &[u8], xq: &[i8], xsc: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let mask_0f = vdupq_n_u8(0x0f);
    let mask_03 = vdupq_n_u8(0x03);
    let v32 = vdupq_n_s8(32);
    let z32 = vdupq_n_s32(0);
    let mut acc = 0.0f32;

    for (b, blk) in row_bytes.chunks_exact(210).enumerate() {
        let ql = blk.as_ptr();
        let qh = blk.as_ptr().wrapping_add(128);
        let sc = &blk[192..208];
        let d = rd_f16(blk, 208);
        let g_base = b * 8;
        for n in 0..2 {
            let ql_c = ql.wrapping_add(n * 64);
            let qh_c = qh.wrapping_add(n * 32);
            let sc_c = &sc[n * 8..(n + 1) * 8];
            let x_c = xq.as_ptr().wrapping_add((g_base + n * 4) * 32);
            let xsc_c = &xsc[g_base + n * 4..g_base + (n + 1) * 4];
            let mut sums = [0i32; 8];
            for is in 0..2 {
                let off = is * 16;
                let ql0 = unsafe { vld1q_u8(ql_c.wrapping_add(off)) };
                let ql1 = unsafe { vld1q_u8(ql_c.wrapping_add(32 + off)) };
                let qhv = unsafe { vld1q_u8(qh_c.wrapping_add(off)) };

                let q1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_0f), vshlq_n_u8::<4>(vandq_u8(qhv, mask_03)))),
                    v32,
                );
                let q2 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_0f), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qhv), mask_03)))),
                    v32,
                );
                let q3 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qhv), mask_03)))),
                    v32,
                );
                let q4 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qhv)))),
                    v32,
                );

                let x1 = unsafe { vld1q_s8(x_c.wrapping_add(off)) };
                let x2 = unsafe { vld1q_s8(x_c.wrapping_add(32 + off)) };
                let x3 = unsafe { vld1q_s8(x_c.wrapping_add(64 + off)) };
                let x4 = unsafe { vld1q_s8(x_c.wrapping_add(96 + off)) };

                sums[is]     = vaddvq_s32(vdotq_s32(z32, q1, x1));
                sums[is + 2] = vaddvq_s32(vdotq_s32(z32, q2, x2));
                sums[is + 4] = vaddvq_s32(vdotq_s32(z32, q3, x3));
                sums[is + 6] = vaddvq_s32(vdotq_s32(z32, q4, x4));
            }
            let s0 = (sums[0] as f32 * (sc_c[0] as i8) as f32 + sums[1] as f32 * (sc_c[1] as i8) as f32) * xsc_c[0];
            let s1 = (sums[2] as f32 * (sc_c[2] as i8) as f32 + sums[3] as f32 * (sc_c[3] as i8) as f32) * xsc_c[1];
            let s2 = (sums[4] as f32 * (sc_c[4] as i8) as f32 + sums[5] as f32 * (sc_c[5] as i8) as f32) * xsc_c[2];
            let s3 = (sums[6] as f32 * (sc_c[6] as i8) as f32 + sums[7] as f32 * (sc_c[7] as i8) as f32) * xsc_c[3];
            acc += d * (s0 + s1 + s2 + s3);
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
unsafe fn dot_q4k_4rows_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let mask_0f = vdupq_n_u8(0x0f);
    let z32 = vdupq_n_s32(0);
    let mut acc = [0.0f32; 4];
    let n_blks = r0.len() / 144;
    let rows = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];

    for b in 0..n_blks {
        let blk_off = b * 144;
        let g_base = b * 8;
        let mut ds = [0.0f32; 4];
        let mut dmins = [0.0f32; 4];
        for k in 0..4 {
            let bp = unsafe { core::slice::from_raw_parts(rows[k].wrapping_add(blk_off), 16) };
            ds[k] = unsafe { f16_bits_to_f32_hw(u16::from_le_bytes([bp[0], bp[1]])) };
            dmins[k] = unsafe { f16_bits_to_f32_hw(u16::from_le_bytes([bp[2], bp[3]])) };
        }
        let mut is = 0usize;
        for c in 0..4 {
            let g0 = g_base + is;
            let g1 = g0 + 1;
            let x0_ptr = xq.as_ptr().wrapping_add(g0 * 32);
            let x1_ptr = xq.as_ptr().wrapping_add(g1 * 32);
            let xv0_0 = unsafe { vld1q_s8(x0_ptr) };
            let xv0_1 = unsafe { vld1q_s8(x0_ptr.wrapping_add(16)) };
            let xv1_0 = unsafe { vld1q_s8(x1_ptr) };
            let xv1_1 = unsafe { vld1q_s8(x1_ptr.wrapping_add(16)) };
            let xs0 = xsc[g0];
            let xs1 = xsc[g1];
            let xm0 = xsum[g0] as f32;
            let xm1 = xsum[g1] as f32;

            for k in 0..4 {
                let bp = rows[k].wrapping_add(blk_off);
                let scales = unsafe { core::slice::from_raw_parts(bp.wrapping_add(4), 12) };
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let q_ptr = bp.wrapping_add(16 + c * 32);
                let q0 = unsafe { vld1q_u8(q_ptr) };
                let q1 = unsafe { vld1q_u8(q_ptr.wrapping_add(16)) };
                let lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask_0f));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask_0f));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1));
                let dot0 = vaddvq_s32(vdotq_s32(vdotq_s32(z32, lo0, xv0_0), lo1, xv0_1));
                let dot1 = vaddvq_s32(vdotq_s32(vdotq_s32(z32, hi0, xv1_0), hi1, xv1_1));
                acc[k] += (ds[k] * sc1 as f32 * dot0 as f32 - dmins[k] * m1 as f32 * xm0) * xs0;
                acc[k] += (ds[k] * sc2 as f32 * dot1 as f32 - dmins[k] * m2 as f32 * xm1) * xs1;
            }
            is += 2;
        }
    }
    acc
}

/// 4-row batched Q4_K dot product (reuses xq/xsc/xsum in NEON registers across 4 rows!).
#[inline]
pub fn dot_gguf_q4k_4rows(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_f32: &[f32],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod")
            && std::arch::is_aarch64_feature_detected!("fp16")
        {
            return unsafe { dot_q4k_4rows_aarch64(r0, r1, r2, r3, xq, xsc, xsum) };
        }
    }
    [
        dot_gguf_row(GgmlType::Q4K, r0, x_f32, xq, xsc, xsum),
        dot_gguf_row(GgmlType::Q4K, r1, x_f32, xq, xsc, xsum),
        dot_gguf_row(GgmlType::Q4K, r2, x_f32, xq, xsc, xsum),
        dot_gguf_row(GgmlType::Q4K, r3, x_f32, xq, xsc, xsum),
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_bf16_aarch64_neon(row_bytes: &[u8], x_f32: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let n = x_f32.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let rp = row_bytes.as_ptr() as *const u16;
    let xp = x_f32.as_ptr();
    while i + 8 <= n {
        let bf = unsafe { vld1q_u16(rp.add(i)) };
        let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(bf)));
        let hi = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(bf)));
        let x0 = unsafe { vld1q_f32(xp.add(i)) };
        let x1 = unsafe { vld1q_f32(xp.add(i + 4)) };
        acc0 = vfmaq_f32(acc0, lo, x0);
        acc1 = vfmaq_f32(acc1, hi, x1);
        i += 8;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        let bits = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
        sum += bf16_to_f32(bits) * x_f32[i];
        i += 1;
    }
    sum
}

/// Fast direct dot product of one GGUF row against f32 activation `x` (and pre-quantized Q8_G32 `xq/xsc/xsum`).
/// Uses integer dot products for Q4_0, Q8_0, Q4_K, Q6_K directly without allocating or materializing floats!
#[inline]
pub fn dot_gguf_row(
    ty: GgmlType,
    row_bytes: &[u8],
    x_f32: &[f32],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    match ty {
        GgmlType::Q4_0 => {
            let mut acc = 0.0f32;
            for (g, blk) in row_bytes.chunks_exact(18).enumerate() {
                let d = rd_f16(blk, 0);
                let q = &blk[2..18];
                let x0 = &xq[g * 32..g * 32 + 16];
                let x1 = &xq[g * 32 + 16..g * 32 + 32];
                let mut dot = 0i32;
                for j in 0..16 {
                    let byte = q[j];
                    dot += ((byte & 0x0f) as i32) * (x0[j] as i32)
                        + ((byte >> 4) as i32) * (x1[j] as i32);
                }
                acc += ((dot - (xsum[g] << 3)) as f32) * (d * xsc[g]);
            }
            acc
        }
        GgmlType::Q8_0 => {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    return unsafe { dot_q8_0_aarch64_dotprod(row_bytes, xq, xsc) };
                }
            }
            let mut acc = 0.0f32;
            for (g, blk) in row_bytes.chunks_exact(34).enumerate() {
                let d = rd_f16(blk, 0);
                let q = &blk[2..34];
                let xv = &xq[g * 32..(g + 1) * 32];
                let mut dot = 0i32;
                for j in 0..32 {
                    dot += ((q[j] as i8) as i32) * (xv[j] as i32);
                }
                acc += (dot as f32) * (d * xsc[g]);
            }
            acc
        }
        GgmlType::Q2K => {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    return unsafe { dot_q2k_aarch64_dotprod(row_bytes, xq, xsc) };
                }
            }
            let mut acc = 0.0f32;
            for (b, blk) in row_bytes.chunks_exact(84).enumerate() {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = rd_f16(blk, 80);
                let dmin = rd_f16(blk, 82);
                let g_base = b * 8;
                let mut is = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for j in 0..4 {
                        let g = g_base + n * 4 + j;
                        let xv0 = &xq[g * 32..g * 32 + 16];
                        let xv1 = &xq[g * 32 + 16..g * 32 + 32];
                        let mut dot0 = 0i32;
                        let mut sum0 = 0i32;
                        let mut dot1 = 0i32;
                        let mut sum1 = 0i32;
                        for l in 0..16 {
                            let x0 = xv0[l] as i32;
                            let x1 = xv1[l] as i32;
                            dot0 += (((q[l] >> shift) & 3) as i32) * x0;
                            sum0 += x0;
                            dot1 += (((q[l + 16] >> shift) & 3) as i32) * x1;
                            sum1 += x1;
                        }
                        let s0 = scales[is];
                        let s1 = scales[is + 1];
                        is += 2;
                        let t0 = d * (s0 & 0x0f) as f32 * dot0 as f32 - dmin * (s0 >> 4) as f32 * sum0 as f32;
                        let t1 = d * (s1 & 0x0f) as f32 * dot1 as f32 - dmin * (s1 >> 4) as f32 * sum1 as f32;
                        acc += (t0 + t1) * xsc[g];
                        shift += 2;
                    }
                }
            }
            acc
        }
        GgmlType::Q4K => {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    return unsafe { dot_q4k_aarch64_dotprod(row_bytes, xq, xsc, xsum) };
                }
            }
            let mut acc = 0.0f32;
            for (b, blk) in row_bytes.chunks_exact(144).enumerate() {
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let g_base = b * 8;
                let mut is = 0usize;
                for c in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let g0 = g_base + is;
                    let g1 = g0 + 1;
                    let q = &qs[c * 32..(c + 1) * 32];
                    let xv0 = &xq[g0 * 32..(g0 + 1) * 32];
                    let xv1 = &xq[g1 * 32..(g1 + 1) * 32];
                    let mut dot0 = 0i32;
                    let mut dot1 = 0i32;
                    for l in 0..32 {
                        let byte = q[l];
                        dot0 += ((byte & 0x0f) as i32) * (xv0[l] as i32);
                        dot1 += ((byte >> 4) as i32) * (xv1[l] as i32);
                    }
                    acc += (d * sc1 as f32 * dot0 as f32 - dmin * m1 as f32 * xsum[g0] as f32) * xsc[g0];
                    acc += (d * sc2 as f32 * dot1 as f32 - dmin * m2 as f32 * xsum[g1] as f32) * xsc[g1];
                    is += 2;
                }
            }
            acc
        }
        GgmlType::Q5K => {
            let mut acc = 0.0f32;
            for (b, blk) in row_bytes.chunks_exact(176).enumerate() {
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let g_base = b * 8;
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for c in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let g0 = g_base + is;
                    let g1 = g0 + 1;
                    let q = &qs[c * 32..(c + 1) * 32];
                    let xv0 = &xq[g0 * 32..(g0 + 1) * 32];
                    let xv1 = &xq[g1 * 32..(g1 + 1) * 32];
                    let mut dot0 = 0i32;
                    let mut dot1 = 0i32;
                    for l in 0..32 {
                        let hi1 = if (qh[l] & u1) != 0 { 16i32 } else { 0i32 };
                        let hi2 = if (qh[l] & u2) != 0 { 16i32 } else { 0i32 };
                        dot0 += ((q[l] & 0x0f) as i32 + hi1) * (xv0[l] as i32);
                        dot1 += ((q[l] >> 4) as i32 + hi2) * (xv1[l] as i32);
                    }
                    acc += (d * sc1 as f32 * dot0 as f32 - dmin * m1 as f32 * xsum[g0] as f32) * xsc[g0];
                    acc += (d * sc2 as f32 * dot1 as f32 - dmin * m2 as f32 * xsum[g1] as f32) * xsc[g1];
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            acc
        }
        GgmlType::Q6K => {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    return unsafe { dot_q6k_aarch64_dotprod(row_bytes, xq, xsc) };
                }
            }
            let mut acc = 0.0f32;
            for (b, blk) in row_bytes.chunks_exact(210).enumerate() {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = rd_f16(blk, 208);
                let g_base = b * 8;
                for n in 0..2 {
                    let ql_c = &ql[n * 64..(n + 1) * 64];
                    let qh_c = &qh[n * 32..(n + 1) * 32];
                    let sc_c = &sc[n * 8..(n + 1) * 8];
                    let x_c = &xq[(g_base + n * 4) * 32..(g_base + (n + 1) * 4) * 32];
                    let xsc_c = &xsc[g_base + n * 4..g_base + (n + 1) * 4];
                    // 4 groups of 32 elements, each split into two 16-element sub-scales (is=0,1)
                    let mut sums = [0i32; 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_c[l] & 0x0f) | (((qh_c[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_c[l + 32] & 0x0f) | (((qh_c[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_c[l] >> 4) | (((qh_c[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_c[l + 32] >> 4) | (((qh_c[l] >> 6) & 3) << 4)) as i32 - 32;
                        sums[is] += q1 * (x_c[l] as i32);
                        sums[is + 2] += q2 * (x_c[l + 32] as i32);
                        sums[is + 4] += q3 * (x_c[l + 64] as i32);
                        sums[is + 6] += q4 * (x_c[l + 96] as i32);
                    }
                    let s0 = (sums[0] as f32 * (sc_c[0] as i8) as f32 + sums[1] as f32 * (sc_c[1] as i8) as f32) * xsc_c[0];
                    let s1 = (sums[2] as f32 * (sc_c[2] as i8) as f32 + sums[3] as f32 * (sc_c[3] as i8) as f32) * xsc_c[1];
                    let s2 = (sums[4] as f32 * (sc_c[4] as i8) as f32 + sums[5] as f32 * (sc_c[5] as i8) as f32) * xsc_c[2];
                    let s3 = (sums[6] as f32 * (sc_c[6] as i8) as f32 + sums[7] as f32 * (sc_c[7] as i8) as f32) * xsc_c[3];
                    acc += d * (s0 + s1 + s2 + s3);
                }
            }
            acc
        }
        GgmlType::F16 => {
            let mut acc = 0.0f32;
            for (i, ch) in row_bytes.chunks_exact(2).enumerate() {
                acc += f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])) * x_f32[i];
            }
            acc
        }
        GgmlType::BF16 => {
            #[cfg(target_arch = "aarch64")]
            {
                return unsafe { dot_bf16_aarch64_neon(row_bytes, x_f32) };
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let n = x_f32.len();
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut a4 = 0.0f32;
                let mut a5 = 0.0f32;
                let mut a6 = 0.0f32;
                let mut a7 = 0.0f32;
                let mut i = 0usize;
                while i + 8 <= n {
                    let b = &row_bytes[i * 2..(i + 8) * 2];
                    let x = &x_f32[i..i + 8];
                    a0 += bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) * x[0];
                    a1 += bf16_to_f32(u16::from_le_bytes([b[2], b[3]])) * x[1];
                    a2 += bf16_to_f32(u16::from_le_bytes([b[4], b[5]])) * x[2];
                    a3 += bf16_to_f32(u16::from_le_bytes([b[6], b[7]])) * x[3];
                    a4 += bf16_to_f32(u16::from_le_bytes([b[8], b[9]])) * x[4];
                    a5 += bf16_to_f32(u16::from_le_bytes([b[10], b[11]])) * x[5];
                    a6 += bf16_to_f32(u16::from_le_bytes([b[12], b[13]])) * x[6];
                    a7 += bf16_to_f32(u16::from_le_bytes([b[14], b[15]])) * x[7];
                    i += 8;
                }
                let mut acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
                while i < n {
                    acc += bf16_to_f32(u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]))
                        * x_f32[i];
                    i += 1;
                }
                acc
            }
        }
        GgmlType::F32 => {
            let mut acc = 0.0f32;
            for (i, ch) in row_bytes.chunks_exact(4).enumerate() {
                acc += f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * x_f32[i];
            }
            acc
        }
        _ => {
            let mut tmp = vec![0.0f32; x_f32.len()];
            let _ = dequantize_gguf_row(ty, row_bytes, &mut tmp);
            tmp.iter().zip(x_f32.iter()).map(|(a, b)| a * b).sum()
        }
    }
}
