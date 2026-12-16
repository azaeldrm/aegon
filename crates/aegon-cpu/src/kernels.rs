//! CPU compute kernels (f32 RMSNorm, GeLU, RoPE, Q4_G32 GEMV with ARM64 NEON/dotprod fast path).

use aegon_core::gguf::GgmlType;
use aegon_core::gguf_quant::dot_gguf_row;
use aegon_core::quant::{f16_to_f32, q4_g32_scales_offset, q4_row_stride_bytes};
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
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const K: f32 = 0.797_884_56; // sqrt(2 / pi)
    let inner = K * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Apply standard half-split RoPE to a single head vector `[0..head_dim]`.
/// `cos` and `sin` have length `head_dim / 2`.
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

/// Inner dot product for one Q4_G32 row (`qs_row`: `cols/2` bytes, `scales_row`: `cols/32` f16 LE bytes)
/// against quantized activation (`xq`: `cols` i8, `xsc`: `cols/32` f32, `xsum`: `cols/32` i32).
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
            // Hardware ARM64 f16 -> f32 conversion (fcvt s, h)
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
    let chunk = (c.rows + n_thr - 1) / n_thr;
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

/// Multi-threaded Q4_G32 SoA GEMV using a persistent `CpuPool` (zero thread spawn overhead).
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
    let chunk = (c.rows + n_thr - 1) / n_thr;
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
    let chunk = (c.rows + n_thr - 1) / n_thr;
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

/// Unified multi-threaded GEMV over either `.aegon` (`Q4_G32`) or native `.gguf` (`Q4_K`/`Q6_K`/`Q4_0`/`Q8_0`/`BF16`/`F32`).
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
            q4_g32_gemv_pool(pool, bytes, rows, cols, xq, xsc, xsum, out);
        }
        TensorView::AegonQ4RowPacked { bytes, rows, cols } => {
            q4_rowpacked_gemv_pool(pool, bytes, rows, cols, xq, xsc, xsum, out);
        }
        TensorView::Gguf { ggml_type, bytes, rows, cols } => {
            let row_stride = ggml_type.row_bytes(cols).expect("valid gguf row stride");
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

/// Multi-threaded Q4_G32 SoA GEMV: `out[0..rows] = mat[rows, cols] @ x[0..cols]`.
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
    let chunk = (rows + n_thr - 1) / n_thr;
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

/// Multi-threaded row-packed Q4_G32 GEMV (used for tied `embed` / `lm_head`).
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
    let chunk = (rows + n_thr - 1) / n_thr;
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
