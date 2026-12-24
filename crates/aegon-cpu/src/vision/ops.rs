//! Shared CPU primitives for vision encoders: F16/F32 weight storage, blocked GEMM,
//! norms, GELU variants, 2D RoPE helpers, and multi-threaded bidirectional attention.

use aegon_core::quant::f16_to_f32;
use aegon_core::vision_model::VisionWeights;

use crate::kernels::{apply_rope_head, gelu_pytorch_tanh};
use crate::pool::CpuPool;

/// Dense weight matrix stored in row-major `[rows, cols]` (`[out_features, in_features]`) order.
pub enum WeightData {
    F16(Vec<u16>),
    F32(Vec<f32>),
}

pub struct WeightMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: WeightData,
}

impl WeightMatrix {
    /// Load a 2D weight tensor from `VisionWeights`, verifying `[cols, rows]` GGUF dimensions.
    pub fn load(
        weights: &VisionWeights,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Self, String> {
        let dims = weights.dims(name)?;
        if dims.len() != 2 || dims[0] != expected_cols || dims[1] != expected_rows {
            return Err(format!(
                "vision tensor '{name}' has dims {dims:?}, expected [{expected_cols}, {expected_rows}]"
            ));
        }
        Self::load_raw(weights, name, expected_rows, expected_cols)
    }

    /// Load a 4D Conv2D weight `[kw, kh, in_ch, out_ch]` (GGUF order) as `[out_ch, in_ch * kh * kw]`.
    pub fn load_conv2d(
        weights: &VisionWeights,
        name: &str,
        out_ch: usize,
        in_ch: usize,
        kh: usize,
        kw: usize,
    ) -> Result<Self, String> {
        let dims = weights.dims(name)?;
        if dims != [kw, kh, in_ch, out_ch] {
            return Err(format!(
                "vision tensor '{name}' has dims {dims:?}, expected [{kw}, {kh}, {in_ch}, {out_ch}]"
            ));
        }
        Self::load_raw(weights, name, out_ch, in_ch * kh * kw)
    }

    fn load_raw(
        weights: &VisionWeights,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Self, String> {
        let (raw, is_f16) = weights.raw(name)?;
        let expected_elems = expected_rows * expected_cols;
        let data = if is_f16 {
            if raw.len() != expected_elems * 2 {
                return Err(format!("vision tensor '{name}' byte length mismatch"));
            }
            let vals: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            WeightData::F16(vals)
        } else {
            if raw.len() != expected_elems * 4 {
                return Err(format!("vision tensor '{name}' byte length mismatch"));
            }
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            WeightData::F32(vals)
        };
        Ok(Self {
            rows: expected_rows,
            cols: expected_cols,
            data,
        })
    }

    pub fn from_f32(rows: usize, cols: usize, vals: Vec<f32>) -> Self {
        debug_assert_eq!(vals.len(), rows * cols);
        Self {
            rows,
            cols,
            data: WeightData::F32(vals),
        }
    }
}

/// High-accuracy `erf(x)` for exact GELU (`nn.GELU()` with `approximate='none'`).
/// Uses Abramowitz & Stegun 7.1.26 (max error < 1.5e-7, accurate to ~1 ULP in f32).
#[inline]
pub fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Exact erf-based GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    let e = erf_approx((x as f64) * std::f64::consts::FRAC_1_SQRT_2);
    (0.5 * (x as f64) * (1.0 + e)) as f32
}

/// Apply `gelu_pytorch_tanh` in place.
pub fn gelu_tanh_inplace(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        *v = gelu_pytorch_tanh(*v);
    }
}

/// Apply exact `gelu_erf` in place.
pub fn gelu_erf_inplace(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        *v = gelu_erf(*v);
    }
}

/// RMSNorm across each row of `[n_rows, dim]`. If `weight` is `None`, applies unscaled RMSNorm.
pub fn rmsnorm_rows(
    x: &[f32],
    weight: Option<&[f32]>,
    n_rows: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), n_rows * dim);
    debug_assert_eq!(out.len(), n_rows * dim);
    let inv_dim = 1.0 / (dim as f64);
    for r in 0..n_rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f64;
        for &v in src {
            let vf = v as f64;
            ss += vf * vf;
        }
        let inv = ((ss * inv_dim + eps as f64).powf(-0.5)) as f32;
        if let Some(w) = weight {
            for i in 0..dim {
                dst[i] = src[i] * inv * w[i];
            }
        } else {
            for i in 0..dim {
                dst[i] = src[i] * inv;
            }
        }
    }
}

/// Standard LayerNorm with weight and bias across each row of `[n_rows, dim]`.
pub fn layernorm_rows(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    n_rows: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), n_rows * dim);
    debug_assert_eq!(out.len(), n_rows * dim);
    let inv_dim = 1.0 / (dim as f64);
    for r in 0..n_rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut sum = 0.0f64;
        for &v in src {
            sum += v as f64;
        }
        let mean = sum * inv_dim;
        let mut var = 0.0f64;
        for &v in src {
            let d = v as f64 - mean;
            var += d * d;
        }
        let inv = (1.0 / (var * inv_dim + eps as f64).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for i in 0..dim {
            dst[i] = (src[i] - mean_f32) * inv * weight[i] + bias[i];
        }
    }
}

/// Elementwise `dst[i] += src[i]`.
pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// Clamp `src` into `dst` when `[lo, hi]` restricts finite f32 values.
/// Returns a slice to use as input (either `src` directly if unbounded, or `dst`).
pub fn clamp_input<'a>(src: &'a [f32], lo: f32, hi: f32, dst: &'a mut [f32]) -> &'a [f32] {
    if lo == f32::MIN && hi == f32::MAX {
        return src;
    }
    debug_assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s.clamp(lo, hi);
    }
    dst
}

/// Gemma 4 2D axial RoPE: first half of head_dim rotates by x, second half by y,
/// using half-split pairs inside each half.
pub fn apply_gemma4_rope_2d(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    cos_x: &[f32],
    sin_x: &[f32],
    cos_y: &[f32],
    sin_y: &[f32],
) {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let row_stride = num_heads * head_dim;
    debug_assert_eq!(x.len(), seq_len * row_stride);
    debug_assert_eq!(cos_x.len(), seq_len * quarter);
    debug_assert_eq!(cos_y.len(), seq_len * quarter);

    for t in 0..seq_len {
        let cx = &cos_x[t * quarter..(t + 1) * quarter];
        let sx = &sin_x[t * quarter..(t + 1) * quarter];
        let cy = &cos_y[t * quarter..(t + 1) * quarter];
        let sy = &sin_y[t * quarter..(t + 1) * quarter];
        let row = &mut x[t * row_stride..(t + 1) * row_stride];
        for h in 0..num_heads {
            let head = &mut row[h * head_dim..(h + 1) * head_dim];
            apply_rope_head(&mut head[..half], cx, sx);
            apply_rope_head(&mut head[half..], cy, sy);
        }
    }
}

/// Qwen 3.5 vision RoPE: full half-split `(i, i + head_dim/2)` across `head_dim`,
/// where `cos`/`sin` pack `[y_freqs (head_dim/4), x_freqs (head_dim/4)]` per token.
pub fn apply_qwen_rope_2d(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    let row_stride = num_heads * head_dim;
    debug_assert_eq!(x.len(), seq_len * row_stride);
    debug_assert_eq!(cos.len(), seq_len * half);

    for t in 0..seq_len {
        let c = &cos[t * half..(t + 1) * half];
        let s = &sin[t * half..(t + 1) * half];
        let row = &mut x[t * row_stride..(t + 1) * row_stride];
        for h in 0..num_heads {
            let head = &mut row[h * head_dim..(h + 1) * head_dim];
            apply_rope_head(head, c, s);
        }
    }
}

// --- Blocked multi-threaded GEMM: C[M, N] = A[M, K] * B[N, K]^T (+ bias, + out_clamp) ---

const KC: usize = 256;
const NR: usize = 16;

/// Unpack a `[nr_valid, kc]` tile from row-major `B[N, K]` into `bp[kc, NR]` (zero-padded columns).
#[inline]
fn pack_b_panel(b: &WeightMatrix, n0: usize, nr_valid: usize, k0: usize, kc: usize, bp: &mut [f32]) {
    let k_total = b.cols;
    match &b.data {
        WeightData::F16(vals) => {
            for k in 0..kc {
                let dst = &mut bp[k * NR..(k + 1) * NR];
                for j in 0..nr_valid {
                    dst[j] = f16_to_f32(vals[(n0 + j) * k_total + k0 + k]);
                }
                for j in nr_valid..NR {
                    dst[j] = 0.0;
                }
            }
        }
        WeightData::F32(vals) => {
            for k in 0..kc {
                let dst = &mut bp[k * NR..(k + 1) * NR];
                for j in 0..nr_valid {
                    dst[j] = vals[(n0 + j) * k_total + k0 + k];
                }
                for j in nr_valid..NR {
                    dst[j] = 0.0;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_strip_avx2(
    a_ptr: *const f32,
    bp_ptr: *const f32,
    c_ptr: *mut f32,
    m: usize,
    k_total: usize,
    n_total: usize,
    k0: usize,
    kc: usize,
    n0: usize,
    nr_valid: usize,
) {
    use std::arch::x86_64::*;

    const _: () = assert!(
        NR == 16,
        "gemm_strip_avx2 accumulates two 8-lane AVX2 vectors so NR must equal 16"
    );

    let mut r = 0usize;
    unsafe {
        if nr_valid == NR {
            while r + 4 <= m {
                let a0 = a_ptr.add(r * k_total + k0);
                let a1 = a_ptr.add((r + 1) * k_total + k0);
                let a2 = a_ptr.add((r + 2) * k_total + k0);
                let a3 = a_ptr.add((r + 3) * k_total + k0);

                let c0_p = c_ptr.add(r * n_total + n0);
                let c1_p = c_ptr.add((r + 1) * n_total + n0);
                let c2_p = c_ptr.add((r + 2) * n_total + n0);
                let c3_p = c_ptr.add((r + 3) * n_total + n0);

                let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31) =
                    if k0 == 0 {
                        (
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                        )
                    } else {
                        (
                            _mm256_loadu_ps(c0_p),
                            _mm256_loadu_ps(c0_p.add(8)),
                            _mm256_loadu_ps(c1_p),
                            _mm256_loadu_ps(c1_p.add(8)),
                            _mm256_loadu_ps(c2_p),
                            _mm256_loadu_ps(c2_p.add(8)),
                            _mm256_loadu_ps(c3_p),
                            _mm256_loadu_ps(c3_p.add(8)),
                        )
                    };

                for k in 0..kc {
                    let b0 = _mm256_loadu_ps(bp_ptr.add(k * NR));
                    let b1 = _mm256_loadu_ps(bp_ptr.add(k * NR + 8));

                    let av0 = _mm256_broadcast_ss(&*a0.add(k));
                    c00 = _mm256_fmadd_ps(av0, b0, c00);
                    c01 = _mm256_fmadd_ps(av0, b1, c01);

                    let av1 = _mm256_broadcast_ss(&*a1.add(k));
                    c10 = _mm256_fmadd_ps(av1, b0, c10);
                    c11 = _mm256_fmadd_ps(av1, b1, c11);

                    let av2 = _mm256_broadcast_ss(&*a2.add(k));
                    c20 = _mm256_fmadd_ps(av2, b0, c20);
                    c21 = _mm256_fmadd_ps(av2, b1, c21);

                    let av3 = _mm256_broadcast_ss(&*a3.add(k));
                    c30 = _mm256_fmadd_ps(av3, b0, c30);
                    c31 = _mm256_fmadd_ps(av3, b1, c31);
                }

                _mm256_storeu_ps(c0_p, c00);
                _mm256_storeu_ps(c0_p.add(8), c01);
                _mm256_storeu_ps(c1_p, c10);
                _mm256_storeu_ps(c1_p.add(8), c11);
                _mm256_storeu_ps(c2_p, c20);
                _mm256_storeu_ps(c2_p.add(8), c21);
                _mm256_storeu_ps(c3_p, c30);
                _mm256_storeu_ps(c3_p.add(8), c31);
                r += 4;
            }
            while r < m {
                let a0 = a_ptr.add(r * k_total + k0);
                let c0_p = c_ptr.add(r * n_total + n0);
                let (mut c00, mut c01) = if k0 == 0 {
                    (_mm256_setzero_ps(), _mm256_setzero_ps())
                } else {
                    (_mm256_loadu_ps(c0_p), _mm256_loadu_ps(c0_p.add(8)))
                };
                for k in 0..kc {
                    let b0 = _mm256_loadu_ps(bp_ptr.add(k * NR));
                    let b1 = _mm256_loadu_ps(bp_ptr.add(k * NR + 8));
                    let av0 = _mm256_broadcast_ss(&*a0.add(k));
                    c00 = _mm256_fmadd_ps(av0, b0, c00);
                    c01 = _mm256_fmadd_ps(av0, b1, c01);
                }
                _mm256_storeu_ps(c0_p, c00);
                _mm256_storeu_ps(c0_p.add(8), c01);
                r += 1;
            }
        } else {
            let mut tmp = [0.0f32; NR];
            for row in 0..m {
                let a0 = a_ptr.add(row * k_total + k0);
                let c0_p = c_ptr.add(row * n_total + n0);
                let (mut c00, mut c01) = if k0 == 0 {
                    (_mm256_setzero_ps(), _mm256_setzero_ps())
                } else {
                    for j in 0..nr_valid {
                        tmp[j] = *c0_p.add(j);
                    }
                    (
                        _mm256_loadu_ps(tmp.as_ptr()),
                        _mm256_loadu_ps(tmp.as_ptr().add(8)),
                    )
                };
                for k in 0..kc {
                    let b0 = _mm256_loadu_ps(bp_ptr.add(k * NR));
                    let b1 = _mm256_loadu_ps(bp_ptr.add(k * NR + 8));
                    let av0 = _mm256_broadcast_ss(&*a0.add(k));
                    c00 = _mm256_fmadd_ps(av0, b0, c00);
                    c01 = _mm256_fmadd_ps(av0, b1, c01);
                }
                _mm256_storeu_ps(tmp.as_mut_ptr(), c00);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), c01);
                for j in 0..nr_valid {
                    *c0_p.add(j) = tmp[j];
                }
            }
        }
    }
}

/// `acc + a * b`, fused where the target always has it (aarch64), so the loops below vectorize well.
#[inline(always)]
fn fmadd(a: f32, b: f32, acc: f32) -> f32 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, acc) } else { acc + a * b }
}

/// Portable tile kernel: `R` rows by `NR` columns in fixed-size arrays, which the compiler turns
/// into SIMD code (NEON on phones).
#[inline(always)]
fn gemm_tile_portable<const R: usize>(a_rows: [&[f32]; R], bp: &[f32], acc: &mut [[f32; NR]; R]) {
    for (k, b_row) in bp.chunks_exact(NR).enumerate().take(a_rows[0].len()) {
        let b_row: &[f32; NR] = b_row.try_into().unwrap();
        for r in 0..R {
            let av = a_rows[r][k];
            for j in 0..NR {
                acc[r][j] = fmadd(av, b_row[j], acc[r][j]);
            }
        }
    }
}

fn gemm_strip_portable(
    a: &[f32],
    bp: &[f32],
    c_ptr: *mut f32,
    m: usize,
    k_total: usize,
    n_total: usize,
    k0: usize,
    kc: usize,
    n0: usize,
    nr_valid: usize,
) {
    fn rows<const R: usize>(
        a: &[f32],
        bp: &[f32],
        c_ptr: *mut f32,
        row0: usize,
        (k_total, n_total): (usize, usize),
        (k0, kc): (usize, usize),
        (n0, nr_valid): (usize, usize),
    ) {
        let a_rows: [&[f32]; R] = std::array::from_fn(|r| {
            let s = (row0 + r) * k_total + k0;
            &a[s..s + kc]
        });
        let mut acc = [[0.0f32; NR]; R];
        // Threads own disjoint column strips, so only this strip's columns may be touched.
        let c_row = |r: usize| unsafe {
            std::slice::from_raw_parts_mut(c_ptr.add((row0 + r) * n_total + n0), nr_valid)
        };
        if k0 > 0 {
            for r in 0..R {
                acc[r][..nr_valid].copy_from_slice(c_row(r));
            }
        }
        gemm_tile_portable(a_rows, bp, &mut acc);
        for r in 0..R {
            c_row(r).copy_from_slice(&acc[r][..nr_valid]);
        }
    }

    let (dims, k, n) = ((k_total, n_total), (k0, kc), (n0, nr_valid));
    let mut row = 0;
    while row + 4 <= m {
        rows::<4>(a, bp, c_ptr, row, dims, k, n);
        row += 4;
    }
    while row < m {
        rows::<1>(a, bp, c_ptr, row, dims, k, n);
        row += 1;
    }
}

struct GemmCtx<'a> {
    a: &'a [f32],
    b: &'a WeightMatrix,
    bias: Option<&'a [f32]>,
    out_clamp: Option<(f32, f32)>,
    c_ptr: *mut f32,
    m: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    use_avx2: bool,
}

fn gemm_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const GemmCtx<'_>) };
    let n = ctx.b.rows;
    let k_total = ctx.b.cols;
    let n_strips = (n + NR - 1) / NR;
    let strips_per_thr = (n_strips + n_thr - 1) / n_thr;
    let s0 = tid * strips_per_thr;
    let s1 = (s0 + strips_per_thr).min(n_strips);
    if s0 >= s1 {
        return;
    }

    let mut bp = vec![0.0f32; KC * NR];
    for s in s0..s1 {
        let n0 = s * NR;
        let nr_valid = (n - n0).min(NR);
        let mut k0 = 0usize;
        while k0 < k_total {
            let kc = (k_total - k0).min(KC);
            pack_b_panel(ctx.b, n0, nr_valid, k0, kc, &mut bp);
            #[cfg(target_arch = "x86_64")]
            if ctx.use_avx2 {
                unsafe {
                    gemm_strip_avx2(
                        ctx.a.as_ptr(),
                        bp.as_ptr(),
                        ctx.c_ptr,
                        ctx.m,
                        k_total,
                        n,
                        k0,
                        kc,
                        n0,
                        nr_valid,
                    );
                }
                k0 += kc;
                continue;
            }
            gemm_strip_portable(
                ctx.a,
                &bp,
                ctx.c_ptr,
                ctx.m,
                k_total,
                n,
                k0,
                kc,
                n0,
                nr_valid,
            );
            k0 += kc;
        }

        // Apply optional bias and output clamp on this thread's column strip.
        if let Some(bias) = ctx.bias {
            let b_slice = &bias[n0..n0 + nr_valid];
            for row in 0..ctx.m {
                let c_row =
                    unsafe { std::slice::from_raw_parts_mut(ctx.c_ptr.add(row * n + n0), nr_valid) };
                for j in 0..nr_valid {
                    c_row[j] += b_slice[j];
                }
            }
        }
        if let Some((lo, hi)) = ctx.out_clamp {
            for row in 0..ctx.m {
                let c_row =
                    unsafe { std::slice::from_raw_parts_mut(ctx.c_ptr.add(row * n + n0), nr_valid) };
                for v in c_row.iter_mut() {
                    *v = v.clamp(lo, hi);
                }
            }
        }
    }
}

/// Computes `out[M, N] = a[M, K] * b[N, K]^T` (+ optional `bias` + optional `out_clamp`).
pub fn linear_nt(
    pool: &CpuPool,
    a: &[f32],
    m: usize,
    b: &WeightMatrix,
    bias: Option<&[f32]>,
    out_clamp: Option<(f32, f32)>,
    out: &mut [f32],
) {
    let n = b.rows;
    let k = b.cols;
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(out.len(), m * n);
    if let Some(bi) = bias {
        debug_assert_eq!(bi.len(), n);
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = {
        static HAS_AVX2_FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS_AVX2_FMA.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    };
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let ctx = GemmCtx {
        a,
        b,
        bias,
        out_clamp,
        c_ptr: out.as_mut_ptr(),
        m,
        use_avx2,
    };
    let work = m.saturating_mul(n).saturating_mul(k);
    if pool.num_threads() <= 1 || n < NR * 2 || work < 32_768 {
        gemm_worker(0, 1, (&ctx as *const GemmCtx<'_>) as usize);
    } else {
        pool.dispatch(&ctx, gemm_worker);
    }
}

// --- Multi-threaded bidirectional attention (split over threads by query rows) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8)),
                _mm256_loadu_ps(b.add(i + 8)),
                acc1,
            );
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            i += 8;
        }
        let hi = _mm256_extractf128_ps(acc0, 1);
        let lo = _mm256_castps256_ps128(acc0);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let shuf2 = _mm_movehl_ps(shuf, s2);
        let mut sum = _mm_cvtss_f32(_mm_add_ss(s2, shuf2));
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: *mut f32, src: *const f32, w: f32, len: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let wv = _mm256_set1_ps(w);
        let mut i = 0usize;
        while i + 8 <= len {
            let d = _mm256_loadu_ps(dst.add(i));
            let s = _mm256_loadu_ps(src.add(i));
            _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(wv, s, d));
            i += 8;
        }
        while i < len {
            *dst.add(i) += w * *src.add(i);
            i += 1;
        }
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        return unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), a.len()) };
    }
    let _ = use_avx2;
    let mut lanes = [0.0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for j in 0..16 {
            lanes[j] = fmadd(x[j], y[j], lanes[j]);
        }
    }
    ra.iter().zip(rb).fold(lanes.iter().sum(), |s, (&x, &y)| fmadd(x, y, s))
}

#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], w: f32, use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe { axpy_f32_avx2(dst.as_mut_ptr(), src.as_ptr(), w, dst.len()) };
        return;
    }
    let _ = use_avx2;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = fmadd(w, s, *d);
    }
}

struct AttnCtx<'a> {
    q: &'a [f32],
    kh: &'a [f32], // [num_heads, seq_len, head_dim]
    vh: &'a [f32], // [num_heads, seq_len, head_dim]
    out_ptr: *mut f32,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    use_avx2: bool,
}

fn attn_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const AttnCtx<'_>) };
    let seq_len = ctx.seq_len;
    let chunk = (seq_len + n_thr - 1) / n_thr;
    let q0 = tid * chunk;
    let q1 = (q0 + chunk).min(seq_len);
    if q0 >= q1 {
        return;
    }

    let nh = ctx.num_heads;
    let hd = ctx.head_dim;
    let hidden = nh * hd;
    let head_stride = seq_len * hd;
    let mut scores = vec![0.0f32; seq_len];

    for qi in q0..q1 {
        let q_row = &ctx.q[qi * hidden..(qi + 1) * hidden];
        let out_row =
            unsafe { std::slice::from_raw_parts_mut(ctx.out_ptr.add(qi * hidden), hidden) };
        for h in 0..nh {
            let qv = &q_row[h * hd..(h + 1) * hd];
            let k_head = &ctx.kh[h * head_stride..(h + 1) * head_stride];
            let v_head = &ctx.vh[h * head_stride..(h + 1) * head_stride];

            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq_len {
                let s = dot_f32(qv, &k_head[ki * hd..(ki + 1) * hd], ctx.use_avx2) * ctx.scale;
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for s in scores.iter_mut() {
                let e = (*s - max_s).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;

            let ov = &mut out_row[h * hd..(h + 1) * hd];
            ov.fill(0.0);
            for ki in 0..seq_len {
                let p = scores[ki] * inv_sum;
                axpy_f32(ov, &v_head[ki * hd..(ki + 1) * hd], p, ctx.use_avx2);
            }
        }
    }
}

/// Full bidirectional multi-head self-attention, split over `CpuPool` threads by query rows.
/// Inputs and output are `[seq_len, num_heads * head_dim]`.
pub fn bidirectional_attention(
    pool: &CpuPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
) {
    let hidden = num_heads * head_dim;
    debug_assert_eq!(q.len(), seq_len * hidden);
    debug_assert_eq!(k.len(), seq_len * hidden);
    debug_assert_eq!(v.len(), seq_len * hidden);
    debug_assert_eq!(out.len(), seq_len * hidden);

    // Pack K and V into head-major `[num_heads, seq_len, head_dim]` for contiguous per-head access.
    let mut kh = vec![0.0f32; seq_len * hidden];
    let mut vh = vec![0.0f32; seq_len * hidden];
    let head_stride = seq_len * head_dim;
    for t in 0..seq_len {
        let k_row = &k[t * hidden..(t + 1) * hidden];
        let v_row = &v[t * hidden..(t + 1) * hidden];
        for h in 0..num_heads {
            let dst_off = h * head_stride + t * head_dim;
            let src_off = h * head_dim;
            kh[dst_off..dst_off + head_dim].copy_from_slice(&k_row[src_off..src_off + head_dim]);
            vh[dst_off..dst_off + head_dim].copy_from_slice(&v_row[src_off..src_off + head_dim]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = {
        static HAS_AVX2_FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS_AVX2_FMA.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    };
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let ctx = AttnCtx {
        q,
        kh: &kh,
        vh: &vh,
        out_ptr: out.as_mut_ptr(),
        seq_len,
        num_heads,
        head_dim,
        scale,
        use_avx2,
    };

    if pool.num_threads() <= 1 || seq_len < 16 {
        attn_worker(0, 1, (&ctx as *const AttnCtx<'_>) as usize);
    } else {
        pool.dispatch(&ctx, attn_worker);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_and_gelu_erf_match_hand_values() {
        let cases = [
            (0.0f64, 0.0f64),
            (0.5, 0.5204998778),
            (1.0, 0.8427007929),
            (-1.0, -0.8427007929),
            (2.0, 0.9953222650),
        ];
        for (x, expected) in cases {
            let got = erf_approx(x);
            assert!((got - expected).abs() < 2e-7, "erf({x}): got {got} expected {expected}");
        }
        // gelu_erf(0) = 0, gelu_erf(1) = 0.5 * (1 + erf(1/sqrt(2))) = 0.84134475
        assert!((gelu_erf(0.0)).abs() < 1e-7);
        assert!((gelu_erf(1.0) - 0.84134475).abs() < 1e-6);
        assert!((gelu_erf(-1.0) - (-0.15865525)).abs() < 1e-6);
    }

    #[test]
    fn rmsnorm_and_layernorm_hand_checked() {
        // x = [3, 4], mean_sq = 12.5, rms = sqrt(12.5) = 3.5355339
        let x = [3.0f32, 4.0];
        let w = [2.0f32, 0.5];
        let mut out = [0.0f32; 2];
        rmsnorm_rows(&x, Some(&w), 1, 2, 0.0, &mut out);
        let inv = (12.5f32).powf(-0.5);
        assert!((out[0] - 3.0 * inv * 2.0).abs() < 1e-6);
        assert!((out[1] - 4.0 * inv * 0.5).abs() < 1e-6);

        rmsnorm_rows(&x, None, 1, 2, 0.0, &mut out);
        assert!((out[0] - 3.0 * inv).abs() < 1e-6);
        assert!((out[1] - 4.0 * inv).abs() < 1e-6);

        // LayerNorm on [1, 3]: mean = 2, var = 1, normalized = [-1, 1]
        let lx = [1.0f32, 3.0];
        let lw = [2.0f32, 3.0];
        let lb = [0.5f32, -0.5];
        layernorm_rows(&lx, &lw, &lb, 1, 2, 0.0, &mut out);
        assert!((out[0] - (-1.5)).abs() < 1e-6);
        assert!((out[1] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn linear_nt_matches_naive_with_bias_and_clamp() {
        let pool = CpuPool::new(4);
        let (m, k, n) = (9, 270, 37); // non-multiples of 4, KC, NR
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32 * 0.13).sin()) * 0.7).collect();
        let b_vals: Vec<f32> = (0..n * k).map(|i| ((i as f32 * 0.29).cos()) * 0.5).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 10.0) * 0.1).collect();
        let mat = WeightMatrix::from_f32(n, k, b_vals.clone());

        let mut got = vec![0.0f32; m * n];
        linear_nt(&pool, &a, m, &mat, Some(&bias), Some((-1.5, 1.2)), &mut got);

        for r in 0..m {
            for c in 0..n {
                let mut acc = bias[c];
                for j in 0..k {
                    acc += a[r * k + j] * b_vals[c * k + j];
                }
                let expected = acc.clamp(-1.5, 1.2);
                assert!(
                    (got[r * n + c] - expected).abs() < 1e-4,
                    "({r},{c}): got {} expected {expected}",
                    got[r * n + c]
                );
            }
        }
    }

    /// Phones use the portable kernels; check them here even when this machine has AVX2.
    #[test]
    fn portable_kernels_match_naive() {
        let (m, k, n) = (9, 270, 37);
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32 * 0.13).sin()) * 0.7).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i as f32 * 0.29).cos()) * 0.5).collect();
        let mat = WeightMatrix::from_f32(n, k, b.clone());
        let mut got = vec![0.0f32; m * n];
        let ctx = GemmCtx { a: &a, b: &mat, bias: None, out_clamp: None, c_ptr: got.as_mut_ptr(), m, use_avx2: false };
        for tid in 0..2 {
            gemm_worker(tid, 2, &ctx as *const GemmCtx<'_> as usize);
        }
        for r in 0..m {
            for c in 0..n {
                let (x, y) = (&a[r * k..(r + 1) * k], &b[c * k..(c + 1) * k]);
                let want: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
                assert!((got[r * n + c] - want).abs() < 1e-4, "gemm ({r},{c})");
                assert!((dot_f32(x, y, false) - want).abs() < 1e-4, "dot ({r},{c})");
            }
        }
        let mut d = vec![1.0f32; 21];
        axpy_f32(&mut d, &a[..21], 0.5, false);
        assert!(d.iter().zip(&a).all(|(d, s)| (d - (1.0 + 0.5 * s)).abs() < 1e-6));
    }

    #[test]
    fn gemma4_and_qwen_rope_2d_hand_checked() {
        // head_dim = 8 => half = 4, quarter = 2
        // Rotate by pi/2 on x (cos=0, sin=1) and 0 on y (cos=1, sin=0)
        let mut xg = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        apply_gemma4_rope_2d(&mut xg, 1, 1, 8, &[0.0, 0.0], &[1.0, 1.0], &[1.0, 1.0], &[0.0, 0.0]);
        // First half [1,2,3,4]: pairs (0,2)->(-3,1), (1,3)->(-4,2). Second half unchanged.
        let exp_g = [-3.0, -4.0, 1.0, 2.0, 5.0, 6.0, 7.0, 8.0];
        for (a, b) in xg.iter().zip(exp_g.iter()) {
            assert!((a - b).abs() < 1e-6, "gemma4 rope: {xg:?} vs {exp_g:?}");
        }

        // Qwen: pairs (0,4),(1,5) use y (0 deg -> identity), pairs (2,6),(3,7) use x (90 deg -> (-v2, v1))
        let mut xq = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        apply_qwen_rope_2d(&mut xq, 1, 1, 8, &[1.0, 1.0, 0.0, 0.0], &[0.0, 0.0, 1.0, 1.0]);
        let exp_q = [1.0, 2.0, -7.0, -8.0, 5.0, 6.0, 3.0, 4.0];
        for (a, b) in xq.iter().zip(exp_q.iter()) {
            assert!((a - b).abs() < 1e-6, "qwen rope: {xq:?} vs {exp_q:?}");
        }
    }

    #[test]
    fn bidirectional_attention_hand_checked() {
        let pool = CpuPool::new(2);
        // 2 tokens, 1 head, head_dim = 2, scale = 1.0
        // Q = [[1, 0], [0, 1]], K = [[1, 0], [0, 1]], V = [[2, 4], [6, 8]]
        // Scores for q0: [1, 0] -> softmax: [e/(e+1), 1/(e+1)]
        let q = [1.0, 0.0, 0.0, 1.0];
        let k = [1.0, 0.0, 0.0, 1.0];
        let v = [2.0, 4.0, 6.0, 8.0];
        let mut out = [0.0f32; 4];
        bidirectional_attention(&pool, &q, &k, &v, 2, 1, 2, 1.0, &mut out);
        let e = 1.0f32.exp();
        let p0 = e / (e + 1.0);
        let p1 = 1.0 / (e + 1.0);
        assert!((out[0] - (p0 * 2.0 + p1 * 6.0)).abs() < 1e-6);
        assert!((out[1] - (p0 * 4.0 + p1 * 8.0)).abs() < 1e-6);
        assert!((out[2] - (p1 * 2.0 + p0 * 6.0)).abs() < 1e-6);
        assert!((out[3] - (p1 * 4.0 + p0 * 8.0)).abs() < 1e-6);
    }
}
