use aegon_core::gguf::GgmlType;
use aegon_core::gguf_quant::dot_gguf_row;
use aegon_core::quant::{
    f16_to_f32, q2_g32_scales_offset, q2_g64_scales_offset, q3_g32_hi1_offset,
    q3_g32_scales_offset, q4_g32_scales_offset, q4_row_stride_bytes, q8_row_stride_bytes,
};
use aegon_core::weights::TensorView;
use crate::pool::CpuPool;

#[inline]
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = (ss / (n as f32) + eps).powf(-0.5);
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline]
pub fn rmsnorm_noscale(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = (ss / (n as f32) + eps).powf(-0.5);
    for i in 0..n {
        out[i] = x[i] * inv;
    }
}

#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const K: f32 = 0.797_884_6;
    let inner = K * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
pub fn apply_rope_head(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = vec.len() / 2;
    for i in 0..half {
        let x0 = vec[i];
        let x1 = vec[i + half];
        let c = cos[i];
        let s = sin[i];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

#[inline]
pub fn dot_q4_g32_row(
    qs_row: &[u8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        static HAS_SDOT_FP16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ok = *HAS_SDOT_FP16.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("dotprod")
                && std::arch::is_aarch64_feature_detected!("fp16")
        });
        if ok {
            return unsafe { dot_q4_g32_row_aarch64_sdot(qs_row, scales_bytes, xq, xsc, xsum) };
        }
    }
    dot_q4_g32_row_scalar(qs_row, scales_bytes, xq, xsc, xsum)
}

#[inline]
fn dot_q4_g32_row_scalar(
    qs_row: &[u8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    let n_groups = xsc.len();
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let wsc = f16_to_f32(u16::from_le_bytes([
            scales_bytes[g * 2],
            scales_bytes[g * 2 + 1],
        ]));
        let q = &qs_row[g * 16..(g + 1) * 16];
        let x0 = &xq[g * 32..g * 32 + 16];
        let x1 = &xq[g * 32 + 16..g * 32 + 32];
        let mut dot = 0i32;
        for j in 0..16 {
            let b = q[j];
            let u0 = (b & 0x0f) as i32;
            let u1 = (b >> 4) as i32;
            dot += u0 * (x0[j] as i32) + u1 * (x1[j] as i32);
        }
        acc += ((dot - 8 * xsum[g]) as f32) * (wsc * xsc[g]);
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
unsafe fn dot_q4_g32_row_aarch64_sdot(
    qs_row: &[u8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    use std::arch::aarch64::*;
    let n_groups = xsc.len();
    let mask_0f = vdupq_n_u8(0x0f);
    let zero_s32 = vdupq_n_s32(0);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let q_ptr = qs_row.as_ptr();
    let x_ptr = xq.as_ptr();
    let s_ptr = scales_bytes.as_ptr() as *const u16;
    let xsc_ptr = xsc.as_ptr();
    let xsum_ptr = xsum.as_ptr();

    let mut g = 0usize;
    unsafe {
        while g + 2 <= n_groups {
            let h0 = *s_ptr.add(g);
            let h1 = *s_ptr.add(g + 1);
            let wsc0: f32;
            let wsc1: f32;
            std::arch::asm!("fmov h0, {h:w}; fcvt {f:s}, h0", h = in(reg) h0 as u32, f = out(vreg) wsc0, out("v0") _, options(pure, nomem, nostack));
            std::arch::asm!("fmov h0, {h:w}; fcvt {f:s}, h0", h = in(reg) h1 as u32, f = out(vreg) wsc1, out("v0") _, options(pure, nomem, nostack));

            let p0 = vld1q_u8(q_ptr.add(g * 16));
            let p1 = vld1q_u8(q_ptr.add((g + 1) * 16));

            let lo0 = vreinterpretq_s8_u8(vandq_u8(p0, mask_0f));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(p1, mask_0f));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));

            let xv00 = vld1q_s8(x_ptr.add(g * 32));
            let xv01 = vld1q_s8(x_ptr.add(g * 32 + 16));
            let xv10 = vld1q_s8(x_ptr.add((g + 1) * 32));
            let xv11 = vld1q_s8(x_ptr.add((g + 1) * 32 + 16));

            let d0 = vdotq_s32(vdotq_s32(zero_s32, lo0, xv00), hi0, xv01);
            let d1 = vdotq_s32(vdotq_s32(zero_s32, lo1, xv10), hi1, xv11);

            let dot0 = vaddvq_s32(d0) - (*xsum_ptr.add(g) << 3);
            let dot1 = vaddvq_s32(d1) - (*xsum_ptr.add(g + 1) << 3);
            acc0 += (dot0 as f32) * (wsc0 * *xsc_ptr.add(g));
            acc1 += (dot1 as f32) * (wsc1 * *xsc_ptr.add(g + 1));
            g += 2;
        }
        while g < n_groups {
            let wsc = f16_to_f32(*s_ptr.add(g));
            let p = vld1q_u8(q_ptr.add(g * 16));
            let lo = vreinterpretq_s8_u8(vandq_u8(p, mask_0f));
            let hi = vreinterpretq_s8_u8(vshrq_n_u8(p, 4));
            let d = vdotq_s32(vdotq_s32(zero_s32, lo, vld1q_s8(x_ptr.add(g * 32))), hi, vld1q_s8(x_ptr.add(g * 32 + 16)));
            let dot = vaddvq_s32(d) - (*xsum_ptr.add(g) << 3);
            acc0 += (dot as f32) * (wsc * *xsc_ptr.add(g));
            g += 1;
        }
    }
    acc0 + acc1
}

struct GemvSoaCtx {
    qs_ptr: *const u8,
    sc_ptr: *const u8,
    xq_ptr: *const i8,
    xsc_ptr: *const f32,
    xsum_ptr: *const i32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    q_stride: usize,
    s_stride: usize,
}

fn gemv_soa_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const GemvSoaCtx) };
    let chunk = c.rows.div_ceil(n_thr);
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr, n_groups) };
    for r in r0..r1 {
        let qs_row = unsafe { std::slice::from_raw_parts(c.qs_ptr.add(r * c.q_stride), c.q_stride) };
        let sc_row = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        let val = dot_q4_g32_row(qs_row, sc_row, xq, xsc, xsum);
        unsafe { *c.out_ptr.add(r) = val };
    }
}

pub fn q4_g32_gemv_pool(
    pool: &CpuPool,
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
) {
    let scales_off = q4_g32_scales_offset(rows, cols);
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    let ctx = GemvSoaCtx {
        qs_ptr: mat_bytes.as_ptr(),
        sc_ptr: unsafe { mat_bytes.as_ptr().add(scales_off) },
        xq_ptr: xq.as_ptr(),
        xsc_ptr: xsc.as_ptr(),
        xsum_ptr: xsum.as_ptr(),
        out_ptr: out.as_mut_ptr(),
        rows,
        cols,
        q_stride,
        s_stride,
    };
    if pool.num_threads() <= 1 || rows < 64 {
        gemv_soa_worker(0, 1, (&ctx as *const GemvSoaCtx) as usize);
    } else {
        pool.dispatch(&ctx, gemv_soa_worker);
    }
}

struct GemvRowPackedCtx {
    mat_ptr: *const u8,
    xq_ptr: *const i8,
    xsc_ptr: *const f32,
    xsum_ptr: *const i32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    row_stride: usize,
}

fn gemv_rowpacked_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const GemvRowPackedCtx) };
    let chunk = c.rows.div_ceil(n_thr);
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    let n_groups = c.cols / 32;
    let q_len = c.cols / 2;
    let s_len = n_groups * 2;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr, n_groups) };
    for r in r0..r1 {
        let base = unsafe { c.mat_ptr.add(r * c.row_stride) };
        let qs_row = unsafe { std::slice::from_raw_parts(base, q_len) };
        let sc_row = unsafe { std::slice::from_raw_parts(base.add(q_len), s_len) };
        let val = dot_q4_g32_row(qs_row, sc_row, xq, xsc, xsum);
        unsafe { *c.out_ptr.add(r) = val };
    }
}

pub fn q4_rowpacked_gemv_pool(
    pool: &CpuPool,
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
) {
    let ctx = GemvRowPackedCtx {
        mat_ptr: mat_bytes.as_ptr(),
        xq_ptr: xq.as_ptr(),
        xsc_ptr: xsc.as_ptr(),
        xsum_ptr: xsum.as_ptr(),
        out_ptr: out.as_mut_ptr(),
        rows,
        cols,
        row_stride: q4_row_stride_bytes(cols),
    };
    if pool.num_threads() <= 1 || rows < 256 {
        gemv_rowpacked_worker(0, 1, (&ctx as *const GemvRowPackedCtx) as usize);
    } else {
        pool.dispatch(&ctx, gemv_rowpacked_worker);
    }
}

struct GemvGgufCtx {
    ty: GgmlType,
    mat_ptr: *const u8,
    x_f32_ptr: *const f32,
    xq_ptr: *const i8,
    xsc_ptr: *const f32,
    xsum_ptr: *const i32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    row_stride: usize,
}

fn gemv_gguf_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const GemvGgufCtx) };
    let chunk = c.rows.div_ceil(n_thr);
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    let n_groups = c.cols / 32;
    let x_f32 = unsafe { std::slice::from_raw_parts(c.x_f32_ptr, c.cols) };
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr, n_groups) };
    for r in r0..r1 {
        let row = unsafe { std::slice::from_raw_parts(c.mat_ptr.add(r * c.row_stride), c.row_stride) };
        let val = dot_gguf_row(c.ty, row, x_f32, xq, xsc, xsum);
        unsafe { *c.out_ptr.add(r) = val };
    }
}

#[inline]
pub fn dot_q3_g32_row(
    lo2_row: &[u8],
    hi1_row: &[u8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    let n_groups = xsc.len();
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let wsc = f16_to_f32(u16::from_le_bytes([
            scales_bytes[g * 2],
            scales_bytes[g * 2 + 1],
        ]));
        let lo2 = &lo2_row[g * 8..(g + 1) * 8];
        let hi1 = &hi1_row[g * 4..(g + 1) * 4];
        let xg = &xq[g * 32..(g + 1) * 32];
        let mut dot_u3 = 0i32;
        for k in 0..4 {
            let hb = hi1[k];
            let lo_nib = hb & 0x0f;
            let hi_nib = hb >> 4;

            let e = 2 * k;
            let lb_e = lo2[e];
            let u0 = ((lb_e & 3) | ((lo_nib & 1) << 2)) as i32;
            let u1 = (((lb_e >> 2) & 3) | (((lo_nib >> 1) & 1) << 2)) as i32;
            let u2 = (((lb_e >> 4) & 3) | (((lo_nib >> 2) & 1) << 2)) as i32;
            let u3 = (((lb_e >> 6) & 3) | (((lo_nib >> 3) & 1) << 2)) as i32;
            dot_u3 += u0 * (xg[e] as i32)
                + u1 * (xg[e + 8] as i32)
                + u2 * (xg[e + 16] as i32)
                + u3 * (xg[e + 24] as i32);

            let o = 2 * k + 1;
            let lb_o = lo2[o];
            let v0 = ((lb_o & 3) | ((hi_nib & 1) << 2)) as i32;
            let v1 = (((lb_o >> 2) & 3) | (((hi_nib >> 1) & 1) << 2)) as i32;
            let v2 = (((lb_o >> 4) & 3) | (((hi_nib >> 2) & 1) << 2)) as i32;
            let v3 = (((lb_o >> 6) & 3) | (((hi_nib >> 3) & 1) << 2)) as i32;
            dot_u3 += v0 * (xg[o] as i32)
                + v1 * (xg[o + 8] as i32)
                + v2 * (xg[o + 16] as i32)
                + v3 * (xg[o + 24] as i32);
        }
        acc += (dot_u3 as f32 - 3.5 * xsum[g] as f32) * (wsc * xsc[g]);
    }
    acc
}

struct GemvQ3SoaCtx {
    lo2_ptr: *const u8,
    hi1_ptr: *const u8,
    sc_ptr: *const u8,
    xq_ptr: *const i8,
    xsc_ptr: *const f32,
    xsum_ptr: *const i32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    lo2_stride: usize,
    hi1_stride: usize,
    s_stride: usize,
}

fn gemv_q3_soa_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const GemvQ3SoaCtx) };
    let chunk = c.rows.div_ceil(n_thr);
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr, n_groups) };
    for r in r0..r1 {
        let lo2_row = unsafe { std::slice::from_raw_parts(c.lo2_ptr.add(r * c.lo2_stride), c.lo2_stride) };
        let hi1_row = unsafe { std::slice::from_raw_parts(c.hi1_ptr.add(r * c.hi1_stride), c.hi1_stride) };
        let sc_row = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        let val = dot_q3_g32_row(lo2_row, hi1_row, sc_row, xq, xsc, xsum);
        unsafe { *c.out_ptr.add(r) = val };
    }
}

pub fn q3_g32_gemv_pool(
    pool: &CpuPool,
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
) {
    let hi1_off = q3_g32_hi1_offset(rows, cols);
    let scales_off = q3_g32_scales_offset(rows, cols);
    let ctx = GemvQ3SoaCtx {
        lo2_ptr: mat_bytes.as_ptr(),
        hi1_ptr: unsafe { mat_bytes.as_ptr().add(hi1_off) },
        sc_ptr: unsafe { mat_bytes.as_ptr().add(scales_off) },
        xq_ptr: xq.as_ptr(),
        xsc_ptr: xsc.as_ptr(),
        xsum_ptr: xsum.as_ptr(),
        out_ptr: out.as_mut_ptr(),
        rows,
        cols,
        lo2_stride: cols / 4,
        hi1_stride: cols / 8,
        s_stride: (cols / 32) * 2,
    };
    if pool.num_threads() <= 1 || rows < 64 {
        gemv_q3_soa_worker(0, 1, (&ctx as *const GemvQ3SoaCtx) as usize);
    } else {
        pool.dispatch(&ctx, gemv_q3_soa_worker);
    }
}

#[inline]
pub fn f32_gemv(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += wr[c] * x[c];
        }
        out[r] = acc;
    }
}

#[inline]
pub fn dot_q2_g32_row(
    qs_row: &[u8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    let n_groups = xsc.len();
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let wsc = f16_to_f32(u16::from_le_bytes([
            scales_bytes[g * 2],
            scales_bytes[g * 2 + 1],
        ]));
        let qb = &qs_row[g * 8..(g + 1) * 8];
        let xg = &xq[g * 32..(g + 1) * 32];
        let mut dot_u2 = 0i32;
        for j in 0..8 {
            let b = qb[j];
            dot_u2 += ((b & 3) as i32) * (xg[j] as i32)
                + (((b >> 2) & 3) as i32) * (xg[j + 8] as i32)
                + (((b >> 4) & 3) as i32) * (xg[j + 16] as i32)
                + (((b >> 6) & 3) as i32) * (xg[j + 24] as i32);
        }
        acc += (dot_u2 as f32 - 1.5 * xsum[g] as f32) * (wsc * xsc[g]);
    }
    acc
}

#[inline]
pub fn dot_q2_g64_row(
    qs_row: &[u8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    let n_w_groups = xsc.len() / 2;
    let mut acc = 0.0f32;
    for g in 0..n_w_groups {
        let wsc = f16_to_f32(u16::from_le_bytes([
            scales_bytes[g * 2],
            scales_bytes[g * 2 + 1],
        ]));
        let qb = &qs_row[g * 16..(g + 1) * 16];
        let x0 = &xq[g * 64..g * 64 + 16];
        let x1 = &xq[g * 64 + 16..g * 64 + 32];
        let x2 = &xq[g * 64 + 32..g * 64 + 48];
        let x3 = &xq[g * 64 + 48..g * 64 + 64];
        let mut dot_lo = 0i32;
        let mut dot_hi = 0i32;
        for j in 0..16 {
            let b = qb[j];
            dot_lo += ((b & 3) as i32) * (x0[j] as i32)
                + (((b >> 2) & 3) as i32) * (x1[j] as i32);
            dot_hi += (((b >> 4) & 3) as i32) * (x2[j] as i32)
                + (((b >> 6) & 3) as i32) * (x3[j] as i32);
        }
        let g0 = 2 * g;
        let g1 = g0 + 1;
        acc += ((dot_lo as f32 - 1.5 * xsum[g0] as f32) * xsc[g0]
            + (dot_hi as f32 - 1.5 * xsum[g1] as f32) * xsc[g1])
            * wsc;
    }
    acc
}

fn gemv_q2_g32_soa_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const GemvSoaCtx) };
    let chunk = c.rows.div_ceil(n_thr);
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr, n_groups) };
    for r in r0..r1 {
        let qs_row = unsafe { std::slice::from_raw_parts(c.qs_ptr.add(r * c.q_stride), c.q_stride) };
        let sc_row = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        let val = dot_q2_g32_row(qs_row, sc_row, xq, xsc, xsum);
        unsafe { *c.out_ptr.add(r) = val };
    }
}

pub fn q2_g32_gemv_pool(
    pool: &CpuPool,
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
) {
    let scales_off = q2_g32_scales_offset(rows, cols);
    let ctx = GemvSoaCtx {
        qs_ptr: mat_bytes.as_ptr(),
        sc_ptr: unsafe { mat_bytes.as_ptr().add(scales_off) },
        xq_ptr: xq.as_ptr(),
        xsc_ptr: xsc.as_ptr(),
        xsum_ptr: xsum.as_ptr(),
        out_ptr: out.as_mut_ptr(),
        rows,
        cols,
        q_stride: cols / 4,
        s_stride: (cols / 32) * 2,
    };
    if pool.num_threads() <= 1 || rows < 64 {
        gemv_q2_g32_soa_worker(0, 1, (&ctx as *const GemvSoaCtx) as usize);
    } else {
        pool.dispatch(&ctx, gemv_q2_g32_soa_worker);
    }
}

fn gemv_q2_g64_soa_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const GemvSoaCtx) };
    let chunk = c.rows.div_ceil(n_thr);
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr, n_groups) };
    for r in r0..r1 {
        let qs_row = unsafe { std::slice::from_raw_parts(c.qs_ptr.add(r * c.q_stride), c.q_stride) };
        let sc_row = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        let val = dot_q2_g64_row(qs_row, sc_row, xq, xsc, xsum);
        unsafe { *c.out_ptr.add(r) = val };
    }
}

pub fn q2_g64_gemv_pool(
    pool: &CpuPool,
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
) {
    let scales_off = q2_g64_scales_offset(rows, cols);
    let ctx = GemvSoaCtx {
        qs_ptr: mat_bytes.as_ptr(),
        sc_ptr: unsafe { mat_bytes.as_ptr().add(scales_off) },
        xq_ptr: xq.as_ptr(),
        xsc_ptr: xsc.as_ptr(),
        xsum_ptr: xsum.as_ptr(),
        out_ptr: out.as_mut_ptr(),
        rows,
        cols,
        q_stride: cols / 4,
        s_stride: (cols / 64) * 2,
    };
    if pool.num_threads() <= 1 || rows < 64 {
        gemv_q2_g64_soa_worker(0, 1, (&ctx as *const GemvSoaCtx) as usize);
    } else {
        pool.dispatch(&ctx, gemv_q2_g64_soa_worker);
    }
}

#[inline]
pub fn dot_view_row(
    view: TensorView<'_>,
    r: usize,
    x_f32: &[f32],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    match view {
        TensorView::AegonQ4Soa { bytes, rows, cols } => {
            let sc_off = q4_g32_scales_offset(rows, cols);
            let q_stride = cols / 2;
            let s_stride = (cols / 32) * 2;
            dot_q4_g32_row(
                &bytes[r * q_stride..(r + 1) * q_stride],
                &bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                xq,
                xsc,
                xsum,
            )
        }
        TensorView::AegonQ4RowPacked { bytes, cols, .. } => {
            let stride = q4_row_stride_bytes(cols);
            let q_bytes = cols / 2;
            let s_bytes = (cols / 32) * 2;
            let row = &bytes[r * stride..(r + 1) * stride];
            dot_q4_g32_row(&row[..q_bytes], &row[q_bytes..q_bytes + s_bytes], xq, xsc, xsum)
        }
        TensorView::AegonQ8RowPacked { bytes, cols, .. } => {
            let stride = q8_row_stride_bytes(cols);
            let s_bytes = (cols / 32) * 2;
            let row = &bytes[r * stride..(r + 1) * stride];
            // SAFETY: `i8` and `u8` share size 1, alignment 1, and all bit patterns are valid.
            let wq = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const i8, cols) };
            crate::mtp_gemma4::dot_q8_g32_row(wq, &row[cols..cols + s_bytes], xq, xsc)
        }
        TensorView::AegonQ3Soa { bytes, rows, cols } => {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let s_stride = (cols / 32) * 2;
            dot_q3_g32_row(
                &bytes[r * lo2_stride..(r + 1) * lo2_stride],
                &bytes[hi1_off + r * hi1_stride..hi1_off + (r + 1) * hi1_stride],
                &bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                xq,
                xsc,
                xsum,
            )
        }
        TensorView::AegonQ2G32Soa { bytes, rows, cols } => {
            let sc_off = q2_g32_scales_offset(rows, cols);
            let q_stride = cols / 4;
            let s_stride = (cols / 32) * 2;
            dot_q2_g32_row(
                &bytes[r * q_stride..(r + 1) * q_stride],
                &bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                xq,
                xsc,
                xsum,
            )
        }
        TensorView::AegonQ2G64Soa { bytes, rows, cols } => {
            let sc_off = q2_g64_scales_offset(rows, cols);
            let q_stride = cols / 4;
            let s_stride = (cols / 64) * 2;
            dot_q2_g64_row(
                &bytes[r * q_stride..(r + 1) * q_stride],
                &bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                xq,
                xsc,
                xsum,
            )
        }
        TensorView::AegonFitq { .. } => {
            panic!("FITQ matrix tensor does not support single-row dot_view_row")
        }
        TensorView::Gguf { ggml_type, bytes, cols, .. } => {
            let row_stride = ggml_type.row_bytes(cols).expect("valid gguf row stride");
            dot_gguf_row(ggml_type, &bytes[r * row_stride..(r + 1) * row_stride], x_f32, xq, xsc, xsum)
        }
    }
}

pub fn gemv_view_pool(
    pool: &CpuPool,
    view: TensorView<'_>,
    x_f32: &[f32],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
) {
    match view {
        TensorView::AegonQ4Soa { bytes, rows, cols } => {
            assert!(out.len() >= rows, "gemv_view_pool out len {} < rows {rows}", out.len());
            assert!(xq.len() >= cols && xsc.len() >= cols / 32 && xsum.len() >= cols / 32);
            q4_g32_gemv_pool(pool, bytes, rows, cols, xq, xsc, xsum, out);
        }
        TensorView::AegonQ4RowPacked { bytes, rows, cols } => {
            assert!(out.len() >= rows, "gemv_view_pool out len {} < rows {rows}", out.len());
            assert!(xq.len() >= cols && xsc.len() >= cols / 32 && xsum.len() >= cols / 32);
            q4_rowpacked_gemv_pool(pool, bytes, rows, cols, xq, xsc, xsum, out);
        }
        TensorView::AegonQ8RowPacked { bytes, rows, cols } => {
            assert!(out.len() >= rows, "gemv_view_pool out len {} < rows {rows}", out.len());
            assert!(xq.len() >= cols && xsc.len() >= cols / 32 && xsum.len() >= cols / 32);
            let stride = q8_row_stride_bytes(cols);
            let s_bytes = (cols / 32) * 2;
            for r in 0..rows {
                let row = &bytes[r * stride..(r + 1) * stride];
                // SAFETY: `i8` and `u8` share size 1, alignment 1, and all bit patterns are valid.
                let wq = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const i8, cols) };
                out[r] = crate::mtp_gemma4::dot_q8_g32_row(wq, &row[cols..cols + s_bytes], xq, xsc);
            }
        }
        TensorView::AegonQ3Soa { bytes, rows, cols } => {
            assert!(out.len() >= rows, "gemv_view_pool out len {} < rows {rows}", out.len());
            assert!(xq.len() >= cols && xsc.len() >= cols / 32 && xsum.len() >= cols / 32);
            q3_g32_gemv_pool(pool, bytes, rows, cols, xq, xsc, xsum, out);
        }
        TensorView::AegonQ2G32Soa { bytes, rows, cols } => {
            assert!(out.len() >= rows, "gemv_view_pool out len {} < rows {rows}", out.len());
            assert!(xq.len() >= cols && xsc.len() >= cols / 32 && xsum.len() >= cols / 32);
            q2_g32_gemv_pool(pool, bytes, rows, cols, xq, xsc, xsum, out);
        }
        TensorView::AegonQ2G64Soa { bytes, rows, cols } => {
            assert!(out.len() >= rows, "gemv_view_pool out len {} < rows {rows}", out.len());
            assert!(xq.len() >= cols && xsc.len() >= cols / 32 && xsum.len() >= cols / 32);
            q2_g64_gemv_pool(pool, bytes, rows, cols, xq, xsc, xsum, out);
        }
        TensorView::AegonFitq { bytes, rows, cols } => {
            assert!(out.len() >= rows, "gemv_view_pool out len {} < rows {rows}", out.len());
            assert!(x_f32.len() >= cols, "gemv_view_pool x_f32 len {} < cols {cols}", x_f32.len());
            aegon_core::fitq::matvec_fitq_matrix_f32(bytes, &x_f32[..cols], &mut out[..rows])
                .expect("FITQ dense matvec");
        }
        TensorView::Gguf { ggml_type, bytes, rows, cols } => {
            let row_stride = ggml_type.row_bytes(cols).expect("valid gguf row stride");
            assert!(out.len() >= rows, "gemv_view_pool out len {} < rows {rows}", out.len());
            assert!(bytes.len() >= rows * row_stride, "gemv_view_pool gguf bytes too short");
            assert!(
                x_f32.len() >= cols
                    && xq.len() >= cols
                    && xsc.len() >= cols / 32
                    && xsum.len() >= cols / 32,
                "gemv_view_pool gguf activation slice too short for cols={cols}"
            );
            let ctx = GemvGgufCtx {
                ty: ggml_type,
                mat_ptr: bytes.as_ptr(),
                x_f32_ptr: x_f32.as_ptr(),
                xq_ptr: xq.as_ptr(),
                xsc_ptr: xsc.as_ptr(),
                xsum_ptr: xsum.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                rows,
                cols,
                row_stride,
            };
            if pool.num_threads() <= 1 || rows < 64 {
                gemv_gguf_worker(0, 1, (&ctx as *const GemvGgufCtx) as usize);
            } else {
                pool.dispatch(&ctx, gemv_gguf_worker);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum GemmKind {
    Q4Soa,
    Q4RowPacked,
    Q8RowPacked,
    Q3Soa,
    Q2G32Soa,
    Q2G64Soa,
    Gguf(GgmlType),
}

struct GemmBatchCtx {
    kind: GemmKind,
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    s0: usize,
    s1: usize,
    s2: usize,
    x_f32_ptr: *const f32,
    xq_ptr: *const i8,
    xsc_ptr: *const f32,
    xsum_ptr: *const i32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    batch: usize,
}

fn gemm_batch_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const GemmBatchCtx) };
    let chunk = c.rows.div_ceil(n_thr);
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    let n_groups = c.cols / 32;
    let b = c.batch;
    for r in r0..r1 {
        match c.kind {
            GemmKind::Q4Soa => {
                let qs_row = unsafe { std::slice::from_raw_parts(c.p0.add(r * c.s0), c.s0) };
                let sc_row = unsafe { std::slice::from_raw_parts(c.p1.add(r * c.s1), c.s1) };
                for t in 0..b {
                    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr.add(t * c.cols), c.cols) };
                    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr.add(t * n_groups), n_groups) };
                    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr.add(t * n_groups), n_groups) };
                    let val = dot_q4_g32_row(qs_row, sc_row, xq, xsc, xsum);
                    unsafe { *c.out_ptr.add(t * c.rows + r) = val };
                }
            }
            GemmKind::Q4RowPacked => {
                let base = unsafe { c.p0.add(r * c.s0) };
                let qs_row = unsafe { std::slice::from_raw_parts(base, c.s1) };
                let sc_row = unsafe { std::slice::from_raw_parts(base.add(c.s1), c.s2) };
                for t in 0..b {
                    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr.add(t * c.cols), c.cols) };
                    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr.add(t * n_groups), n_groups) };
                    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr.add(t * n_groups), n_groups) };
                    let val = dot_q4_g32_row(qs_row, sc_row, xq, xsc, xsum);
                    unsafe { *c.out_ptr.add(t * c.rows + r) = val };
                }
            }
            GemmKind::Q8RowPacked => {
                let base = unsafe { c.p0.add(r * c.s0) };
                let wq_row = unsafe { std::slice::from_raw_parts(base as *const i8, c.s1) };
                let sc_row = unsafe { std::slice::from_raw_parts(base.add(c.s1), c.s2) };
                for t in 0..b {
                    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr.add(t * c.cols), c.cols) };
                    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr.add(t * n_groups), n_groups) };
                    let val = crate::mtp_gemma4::dot_q8_g32_row(wq_row, sc_row, xq, xsc);
                    unsafe { *c.out_ptr.add(t * c.rows + r) = val };
                }
            }
            GemmKind::Q3Soa => {
                let lo2_row = unsafe { std::slice::from_raw_parts(c.p0.add(r * c.s0), c.s0) };
                let hi1_row = unsafe { std::slice::from_raw_parts(c.p1.add(r * c.s1), c.s1) };
                let sc_row = unsafe { std::slice::from_raw_parts(c.p2.add(r * c.s2), c.s2) };
                for t in 0..b {
                    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr.add(t * c.cols), c.cols) };
                    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr.add(t * n_groups), n_groups) };
                    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr.add(t * n_groups), n_groups) };
                    let val = dot_q3_g32_row(lo2_row, hi1_row, sc_row, xq, xsc, xsum);
                    unsafe { *c.out_ptr.add(t * c.rows + r) = val };
                }
            }
            GemmKind::Q2G32Soa => {
                let qs_row = unsafe { std::slice::from_raw_parts(c.p0.add(r * c.s0), c.s0) };
                let sc_row = unsafe { std::slice::from_raw_parts(c.p1.add(r * c.s1), c.s1) };
                for t in 0..b {
                    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr.add(t * c.cols), c.cols) };
                    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr.add(t * n_groups), n_groups) };
                    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr.add(t * n_groups), n_groups) };
                    let val = dot_q2_g32_row(qs_row, sc_row, xq, xsc, xsum);
                    unsafe { *c.out_ptr.add(t * c.rows + r) = val };
                }
            }
            GemmKind::Q2G64Soa => {
                let qs_row = unsafe { std::slice::from_raw_parts(c.p0.add(r * c.s0), c.s0) };
                let sc_row = unsafe { std::slice::from_raw_parts(c.p1.add(r * c.s1), c.s1) };
                for t in 0..b {
                    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr.add(t * c.cols), c.cols) };
                    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr.add(t * n_groups), n_groups) };
                    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr.add(t * n_groups), n_groups) };
                    let val = dot_q2_g64_row(qs_row, sc_row, xq, xsc, xsum);
                    unsafe { *c.out_ptr.add(t * c.rows + r) = val };
                }
            }
            GemmKind::Gguf(ty) => {
                let row = unsafe { std::slice::from_raw_parts(c.p0.add(r * c.s0), c.s0) };
                for t in 0..b {
                    let x_f32 = unsafe { std::slice::from_raw_parts(c.x_f32_ptr.add(t * c.cols), c.cols) };
                    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr.add(t * c.cols), c.cols) };
                    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr.add(t * n_groups), n_groups) };
                    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr.add(t * n_groups), n_groups) };
                    let val = dot_gguf_row(ty, row, x_f32, xq, xsc, xsum);
                    unsafe { *c.out_ptr.add(t * c.rows + r) = val };
                }
            }
        }
    }
}

struct GemmFitqCtx<'a> {
    hdr: &'a aegon_core::fitq::FitqMatrixHeader,
    bytes_ptr: *const u8,
    bytes_len: usize,
    x_f32_ptr: *const f32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    batch: usize,
    failed: std::sync::atomic::AtomicBool,
}

fn gemm_fitq_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    // SAFETY: `ctx_ptr` points to a live `GemmFitqCtx` for the duration of dispatch.
    let c = unsafe { &*(ctx_ptr as *const GemmFitqCtx<'_>) };
    // SAFETY: `bytes_ptr`/`bytes_len` reference an immutable slice live across dispatch.
    let bytes = unsafe { std::slice::from_raw_parts(c.bytes_ptr, c.bytes_len) };
    let mut t = tid;
    while t < c.batch {
        // SAFETY: `x_f32_ptr` is immutable and spans `batch * cols` elements.
        let x = unsafe { std::slice::from_raw_parts(c.x_f32_ptr.add(t * c.cols), c.cols) };
        // SAFETY: each worker processes disjoint `t` indices, so output slices do not alias.
        let out = unsafe { std::slice::from_raw_parts_mut(c.out_ptr.add(t * c.rows), c.rows) };
        if aegon_core::fitq::matvec_fitq_matrix_with_header_f32(c.hdr, bytes, x, out).is_err() {
            out.fill(0.0);
            c.failed.store(true, std::sync::atomic::Ordering::Release);
        }
        t += n_thr;
    }
}

pub fn gemm_view_pool(
    pool: &CpuPool,
    view: TensorView<'_>,
    batch: usize,
    x_f32: &[f32],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
) {
    if batch == 0 {
        return;
    }
    if batch == 1 {
        gemv_view_pool(pool, view, x_f32, xq, xsc, xsum, out);
        return;
    }
    if let TensorView::AegonFitq { bytes, rows, cols } = view {
        assert!(
            out.len() >= batch * rows,
            "gemm_view_pool out len {} < batch({batch}) * rows({rows})",
            out.len()
        );
        assert!(
            x_f32.len() >= batch * cols,
            "gemm_view_pool x_f32 len {} < batch({batch}) * cols({cols})",
            x_f32.len()
        );
        let hdr = aegon_core::fitq::FitqMatrixHeader::from_bytes(bytes)
            .expect("FITQ dense matrix header");
        hdr.validate_against_dims(rows, cols)
            .expect("FITQ dense matrix dims");
        if pool.num_threads() <= 1 {
            for t in 0..batch {
                aegon_core::fitq::matvec_fitq_matrix_with_header_f32(
                    &hdr,
                    bytes,
                    &x_f32[t * cols..(t + 1) * cols],
                    &mut out[t * rows..(t + 1) * rows],
                )
                .expect("FITQ dense matvec");
            }
        } else {
            let ctx = GemmFitqCtx {
                hdr: &hdr,
                bytes_ptr: bytes.as_ptr(),
                bytes_len: bytes.len(),
                x_f32_ptr: x_f32.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                rows,
                cols,
                batch,
                failed: std::sync::atomic::AtomicBool::new(false),
            };
            pool.dispatch(&ctx, gemm_fitq_worker);
            assert!(
                !ctx.failed.load(std::sync::atomic::Ordering::Acquire),
                "FITQ dense matvec failed during pooled GEMM"
            );
        }
        return;
    }
    let (kind, p0, p1, p2, s0, s1, s2, rows, cols) = match view {
        TensorView::AegonQ4Soa { bytes, rows, cols } => {
            let sc_off = q4_g32_scales_offset(rows, cols);
            (
                GemmKind::Q4Soa,
                bytes.as_ptr(),
                unsafe { bytes.as_ptr().add(sc_off) },
                std::ptr::null(),
                cols / 2,
                (cols / 32) * 2,
                0,
                rows,
                cols,
            )
        }
        TensorView::AegonQ4RowPacked { bytes, rows, cols } => (
            GemmKind::Q4RowPacked,
            bytes.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            q4_row_stride_bytes(cols),
            cols / 2,
            (cols / 32) * 2,
            rows,
            cols,
        ),
        TensorView::AegonQ8RowPacked { bytes, rows, cols } => (
            GemmKind::Q8RowPacked,
            bytes.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            q8_row_stride_bytes(cols),
            cols,
            (cols / 32) * 2,
            rows,
            cols,
        ),
        TensorView::AegonQ3Soa { bytes, rows, cols } => {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            (
                GemmKind::Q3Soa,
                bytes.as_ptr(),
                unsafe { bytes.as_ptr().add(hi1_off) },
                unsafe { bytes.as_ptr().add(sc_off) },
                cols / 4,
                cols / 8,
                (cols / 32) * 2,
                rows,
                cols,
            )
        }
        TensorView::AegonQ2G32Soa { bytes, rows, cols } => {
            let sc_off = q2_g32_scales_offset(rows, cols);
            (
                GemmKind::Q2G32Soa,
                bytes.as_ptr(),
                unsafe { bytes.as_ptr().add(sc_off) },
                std::ptr::null(),
                cols / 4,
                (cols / 32) * 2,
                0,
                rows,
                cols,
            )
        }
        TensorView::AegonQ2G64Soa { bytes, rows, cols } => {
            let sc_off = q2_g64_scales_offset(rows, cols);
            (
                GemmKind::Q2G64Soa,
                bytes.as_ptr(),
                unsafe { bytes.as_ptr().add(sc_off) },
                std::ptr::null(),
                cols / 4,
                (cols / 64) * 2,
                0,
                rows,
                cols,
            )
        }
        TensorView::AegonFitq { .. } => unreachable!("handled above"),
        TensorView::Gguf { ggml_type, bytes, rows, cols } => {
            let row_stride = ggml_type.row_bytes(cols).expect("valid gguf row stride");
            assert!(bytes.len() >= rows * row_stride, "gemm_view_pool gguf bytes too short");
            (
                GemmKind::Gguf(ggml_type),
                bytes.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                row_stride,
                0,
                0,
                rows,
                cols,
            )
        }
    };

    let n_groups = cols / 32;
    assert!(
        out.len() >= batch * rows,
        "gemm_view_pool out len {} < batch({batch}) * rows({rows})",
        out.len()
    );
    assert!(
        xq.len() >= batch * cols
            && xsc.len() >= batch * n_groups
            && xsum.len() >= batch * n_groups,
        "gemm_view_pool quantized activation slice too short for batch={batch}, cols={cols}"
    );
    if matches!(kind, GemmKind::Gguf(_)) {
        assert!(
            x_f32.len() >= batch * cols,
            "gemm_view_pool x_f32 len {} < batch({batch}) * cols({cols})",
            x_f32.len()
        );
    }

    let ctx = GemmBatchCtx {
        kind,
        p0,
        p1,
        p2,
        s0,
        s1,
        s2,
        x_f32_ptr: x_f32.as_ptr(),
        xq_ptr: xq.as_ptr(),
        xsc_ptr: xsc.as_ptr(),
        xsum_ptr: xsum.as_ptr(),
        out_ptr: out.as_mut_ptr(),
        rows,
        cols,
        batch,
    };
    if pool.num_threads() <= 1 || rows < 64 {
        gemm_batch_worker(0, 1, (&ctx as *const GemmBatchCtx) as usize);
    } else {
        pool.dispatch(&ctx, gemm_batch_worker);
    }
}

pub fn q4_g32_gemv_mt(
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
    num_threads: usize,
) {
    let scales_off = q4_g32_scales_offset(rows, cols);
    let qs_all = &mat_bytes[..rows * (cols / 2)];
    let n_groups = cols / 32;
    let sc_all = &mat_bytes[scales_off..scales_off + rows * n_groups * 2];
    let q_stride = cols / 2;
    let s_stride = n_groups * 2;

    if num_threads <= 1 || rows < 64 {
        for r in 0..rows {
            out[r] = dot_q4_g32_row(
                &qs_all[r * q_stride..(r + 1) * q_stride],
                &sc_all[r * s_stride..(r + 1) * s_stride],
                xq,
                xsc,
                xsum,
            );
        }
        return;
    }

    let n_thr = num_threads.min(rows);
    let chunk = rows.div_ceil(n_thr);
    std::thread::scope(|s| {
        for (t, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let r0 = t * chunk;
            let len = out_chunk.len();
            s.spawn(move || {
                for i in 0..len {
                    let r = r0 + i;
                    out_chunk[i] = dot_q4_g32_row(
                        &qs_all[r * q_stride..(r + 1) * q_stride],
                        &sc_all[r * s_stride..(r + 1) * s_stride],
                        xq,
                        xsc,
                        xsum,
                    );
                }
            });
        }
    });
}

pub fn q4_rowpacked_gemv_mt(
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
    num_threads: usize,
) {
    let row_stride = q4_row_stride_bytes(cols);
    let q_len = cols / 2;

    if num_threads <= 1 || rows < 256 {
        for r in 0..rows {
            let row = &mat_bytes[r * row_stride..(r + 1) * row_stride];
            out[r] = dot_q4_g32_row(&row[..q_len], &row[q_len..], xq, xsc, xsum);
        }
        return;
    }

    let n_thr = num_threads.min(rows);
    let chunk = rows.div_ceil(n_thr);
    std::thread::scope(|s| {
        for (t, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let r0 = t * chunk;
            let len = out_chunk.len();
            s.spawn(move || {
                for i in 0..len {
                    let r = r0 + i;
                    let row = &mat_bytes[r * row_stride..(r + 1) * row_stride];
                    out_chunk[i] = dot_q4_g32_row(&row[..q_len], &row[q_len..], xq, xsc, xsum);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::quant::{dequantize_row_q3_g32_bytes, quantize_act_q8_g32, quantize_matrix_q3_g32};

    #[test]
    fn q3_g32_gemv_pool_matches_dequant_ref() {
        let rows = 128;
        let cols = 512;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i as f32 * 0.113).sin()) + 0.5 * ((i as f32 * 0.271).cos())) * 0.35)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 * 0.193).cos()) * 1.15)
            .collect();

        let mat = quantize_matrix_q3_g32(&w, rows, cols);
        let hi1_off = q3_g32_hi1_offset(rows, cols);
        let sc_off = q3_g32_scales_offset(rows, cols);
        let n_groups = cols / 32;
        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; n_groups];
        let mut xsum = vec![0i32; n_groups];
        quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);

        let pool = CpuPool::new(4);
        let mut out_pool = vec![0.0f32; rows];
        let view = TensorView::AegonQ3Soa {
            bytes: &mat,
            rows,
            cols,
        };
        gemv_view_pool(&pool, view, &x, &xq, &xsc, &xsum, &mut out_pool);

        let mut w_deq = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_q3_g32_bytes(
                &mat[r * (cols / 4)..(r + 1) * (cols / 4)],
                &mat[hi1_off + r * (cols / 8)..hi1_off + (r + 1) * (cols / 8)],
                &mat[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2],
                &mut w_deq,
            );
            let mut ref_val = 0.0f32;
            for g in 0..n_groups {
                for j in 0..32 {
                    ref_val += w_deq[g * 32 + j] * (xq[g * 32 + j] as f32 * xsc[g]);
                }
            }
            assert!(
                (out_pool[r] - ref_val).abs() < 1e-3,
                "row {r}: got {} expected {ref_val}",
                out_pool[r]
            );
        }
    }

    #[test]
    fn q2_g32_and_q2_g64_gemv_pool_match_dequant_ref() {
        use aegon_core::quant::{
            dequantize_row_q2_g32, dequantize_row_q2_g64, quantize_matrix_q2_g32,
            quantize_matrix_q2_g64,
        };
        let rows = 128;
        let cols = 512;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i as f32 * 0.137).sin()) + 0.4 * ((i as f32 * 0.293).cos())) * 0.4)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 * 0.211).cos()) * 1.1)
            .collect();

        let n_groups = cols / 32;
        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; n_groups];
        let mut xsum = vec![0i32; n_groups];
        quantize_act_q8_g32(&x, &mut xq, &mut xsc, &mut xsum);
        let pool = CpuPool::new(4);

        let mat32 = quantize_matrix_q2_g32(&w, rows, cols);
        let sc32_off = q2_g32_scales_offset(rows, cols);
        let mut out32 = vec![0.0f32; rows];
        gemv_view_pool(
            &pool,
            TensorView::AegonQ2G32Soa { bytes: &mat32, rows, cols },
            &x,
            &xq,
            &xsc,
            &xsum,
            &mut out32,
        );
        let mut w_deq = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_q2_g32(
                &mat32[r * (cols / 4)..(r + 1) * (cols / 4)],
                &mat32[sc32_off + r * (cols / 32) * 2..sc32_off + (r + 1) * (cols / 32) * 2],
                &mut w_deq,
            );
            let mut ref_val = 0.0f32;
            for g in 0..n_groups {
                for j in 0..32 {
                    ref_val += w_deq[g * 32 + j] * (xq[g * 32 + j] as f32 * xsc[g]);
                }
            }
            assert!((out32[r] - ref_val).abs() < 1e-3, "q2_g32 row {r}: {} vs {ref_val}", out32[r]);
        }

        let mat64 = quantize_matrix_q2_g64(&w, rows, cols);
        let sc64_off = q2_g64_scales_offset(rows, cols);
        let mut out64 = vec![0.0f32; rows];
        gemv_view_pool(
            &pool,
            TensorView::AegonQ2G64Soa { bytes: &mat64, rows, cols },
            &x,
            &xq,
            &xsc,
            &xsum,
            &mut out64,
        );
        for r in 0..rows {
            dequantize_row_q2_g64(
                &mat64[r * (cols / 4)..(r + 1) * (cols / 4)],
                &mat64[sc64_off + r * (cols / 64) * 2..sc64_off + (r + 1) * (cols / 64) * 2],
                &mut w_deq,
            );
            let mut ref_val = 0.0f32;
            for g in 0..n_groups {
                for j in 0..32 {
                    ref_val += w_deq[g * 32 + j] * (xq[g * 32 + j] as f32 * xsc[g]);
                }
            }
            assert!((out64[r] - ref_val).abs() < 1e-3, "q2_g64 row {r}: {} vs {ref_val}", out64[r]);
        }
    }

    #[test]
    fn rotated_gemv_matches_unrotated_f32_ref() {
        use aegon_core::quant::{
            fwht_inplace, hadamard_rotate_rows, quantize_matrix_q2_g64, quantize_matrix_q3_g32,
        };
        let rows = 64;
        let cols = 1024;
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f = || -> f32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let mut w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut v = next_f() * 0.25;
                if c % 64 == 5 {
                    v *= 6.0;
                }
                w[r * cols + c] = v;
            }
        }
        let mut x = vec![0.0f32; cols];
        for c in 0..cols {
            let mut v = next_f() * 0.8;
            if c % 64 == 5 {
                v *= 10.0;
            }
            x[c] = v;
        }

        let mut y_ref = vec![0.0f32; rows];
        f32_gemv(&w, rows, cols, &x, &mut y_ref);
        let sig_pow: f64 = y_ref.iter().map(|&v| (v as f64) * (v as f64)).sum();

        let pool = CpuPool::new(4);
        for &log2_b in &[6u32, 7u32] {
            let mut w_rot = w.clone();
            hadamard_rotate_rows(&mut w_rot, rows, cols, log2_b);
            let mut x_rot = x.clone();
            fwht_inplace(&mut x_rot, log2_b);

            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; cols / 32];
            let mut xsum = vec![0i32; cols / 32];
            quantize_act_q8_g32(&x_rot, &mut xq, &mut xsc, &mut xsum);

            let m_q3 = quantize_matrix_q3_g32(&w_rot, rows, cols);
            let mut y_q3 = vec![0.0f32; rows];
            gemv_view_pool(
                &pool,
                TensorView::AegonQ3Soa { bytes: &m_q3, rows, cols },
                &x_rot,
                &xq,
                &xsc,
                &xsum,
                &mut y_q3,
            );
            let err_q3: f64 = y_ref.iter().zip(&y_q3).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let sqnr_q3 = 10.0 * (sig_pow / err_q3.max(1e-30)).log10();
            assert!(sqnr_q3 > 14.0, "log2_b={log2_b}: rotated Q3 GEMV SQNR={sqnr_q3:.2} dB");

            let m_q2 = quantize_matrix_q2_g64(&w_rot, rows, cols);
            let mut y_q2 = vec![0.0f32; rows];
            gemv_view_pool(
                &pool,
                TensorView::AegonQ2G64Soa { bytes: &m_q2, rows, cols },
                &x_rot,
                &xq,
                &xsc,
                &xsum,
                &mut y_q2,
            );
            let err_q2: f64 = y_ref.iter().zip(&y_q2).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let sqnr_q2 = 10.0 * (sig_pow / err_q2.max(1e-30)).log10();
            assert!(sqnr_q2 > 8.5, "log2_b={log2_b}: rotated Q2_G64 GEMV SQNR={sqnr_q2:.2} dB");
        }
    }
}
