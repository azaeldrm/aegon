//! DSpark parallel block speculative drafter CPU runner (F32 reference + fast Q8/Q4 quantized).
//!
//! Runs the 5-layer bidirectional Qwen3-style DSpark draft model conditioned on target
//! intermediate-layer aux-hidden states (`AuxHiddenSink`), sharing the target's token embedding
//! and LM head. Supports `MiniCPM5-2B-DSpark`, `MiniCPM5-15B-A2.5B-DSpark`, and
//! `LFM2.5-8B-A1B-DSpark` (including non-neox RoPE head reordering handled by [`DSparkLoader`]).

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink, DSparkConfig, DSparkLoader, DSparkTensor};
use aegon_core::handoff::f32_to_f16_fast;
use aegon_core::json::parse_json;
use aegon_core::mtp::MtpDrafterCost;
use aegon_core::mtp_weights::{SafetensorsFile, decode_raw_f32_row, q8_g32_scales_offset};
use aegon_core::quant::{bf16_to_f32, f16_to_f32, q4_g32_scales_offset, quantize_act_q8_g32};
use aegon_core::weights::{TensorView, WeightSource};

use crate::kernels::{dot_q4_g32_row, gemm_view_pool, rmsnorm};
use crate::mtp_gemma4::{axpy_f32_f16_u16, dot_f32_f16_u16, dot_q8_g32_row};
use crate::pool::CpuPool;

/// Weight quantization format for [`DSparkCpuDrafter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSparkQuantFormat {
    /// Full F32 reference weights and F32 context KV cache.
    F32,
    /// Symmetric 8-bit group-32 weights and F16 context KV cache.
    Q8G32,
    /// Symmetric 4-bit group-32 weights (fast max-abs) and F16 context KV cache.
    Q4G32,
    /// Symmetric 4-bit group-32 weights (MSE-optimal scale) and F16 context KV cache.
    Q4G32Mse,
}

impl DSparkQuantFormat {
    /// Default runtime quantization format (`Q4G32Mse` / `Q4G32` or overridden via `AEGON_DSPARK_QUANT`).
    pub fn from_env_or(default: Self) -> Self {
        match std::env::var("AEGON_DSPARK_QUANT")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("f32") => Self::F32,
            Some("q8") | Some("q8g32") => Self::Q8G32,
            Some("q4") | Some("q4g32") => Self::Q4G32,
            Some("q4mse") | Some("q4_mse") | Some("q4g32mse") => Self::Q4G32Mse,
            _ => default,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8G32 => "q8",
            Self::Q4G32 => "q4",
            Self::Q4G32Mse => "q4mse",
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n4 = n & !3;
    let mut i = 0usize;
    while i < n4 {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline]
fn dot_bf16_bytes_f32(bf16_raw: &[u8], x: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let n = x.len();
    let n4 = n & !3;
    let mut i = 0usize;
    while i < n4 {
        let b0 = bf16_to_f32(u16::from_le_bytes([bf16_raw[i * 2], bf16_raw[i * 2 + 1]]));
        let b1 = bf16_to_f32(u16::from_le_bytes([bf16_raw[i * 2 + 2], bf16_raw[i * 2 + 3]]));
        let b2 = bf16_to_f32(u16::from_le_bytes([bf16_raw[i * 2 + 4], bf16_raw[i * 2 + 5]]));
        let b3 = bf16_to_f32(u16::from_le_bytes([bf16_raw[i * 2 + 6], bf16_raw[i * 2 + 7]]));
        acc0 += b0 * x[i];
        acc1 += b1 * x[i + 1];
        acc2 += b2 * x[i + 2];
        acc3 += b3 * x[i + 3];
        i += 4;
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    while i < n {
        let b = bf16_to_f32(u16::from_le_bytes([bf16_raw[i * 2], bf16_raw[i * 2 + 1]]));
        acc += b * x[i];
        i += 1;
    }
    acc
}

#[inline]
fn dot_f32_bytes_f32(f32_raw: &[u8], x: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let n = x.len();
    let n4 = n & !3;
    let mut i = 0usize;
    while i < n4 {
        let b = &f32_raw[i * 4..(i + 4) * 4];
        let w0 = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let w1 = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let w2 = f32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let w3 = f32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        acc0 += w0 * x[i];
        acc1 += w1 * x[i + 1];
        acc2 += w2 * x[i + 2];
        acc3 += w3 * x[i + 3];
        i += 4;
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    while i < n {
        let b = &f32_raw[i * 4..(i + 1) * 4];
        let w = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        acc += w * x[i];
        i += 1;
    }
    acc
}

#[inline]
fn apply_half_split_rope(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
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

enum DSparkMatrix {
    F32 { rows: usize, cols: usize, data: Vec<f32> },
    Q8G32 { rows: usize, cols: usize, bytes: Vec<u8> },
    Q4G32 { rows: usize, cols: usize, bytes: Vec<u8> },
}

impl DSparkMatrix {
    fn load(
        loader: &DSparkLoader,
        tensor: DSparkTensor,
        fmt: DSparkQuantFormat,
        num_threads: usize,
    ) -> Result<Self, String> {
        let shape = tensor.expected_shape(loader.cfg());
        if shape.len() != 2 {
            return Err(format!(
                "DSparkMatrix::load: '{}' is not 2D ({:?})",
                tensor.name(),
                shape
            ));
        }
        let (rows, cols) = (shape[0], shape[1]);
        match fmt {
            DSparkQuantFormat::F32 => Ok(Self::F32 {
                rows,
                cols,
                data: loader.read_matrix_f32(tensor)?,
            }),
            DSparkQuantFormat::Q8G32 => {
                let (bytes, r, c) = loader.quantize_matrix_q8_g32(tensor, num_threads)?;
                Ok(Self::Q8G32 {
                    rows: r,
                    cols: c,
                    bytes,
                })
            }
            DSparkQuantFormat::Q4G32 => {
                let (bytes, r, c) = loader.quantize_matrix_q4_g32(tensor, false, num_threads)?;
                Ok(Self::Q4G32 {
                    rows: r,
                    cols: c,
                    bytes,
                })
            }
            DSparkQuantFormat::Q4G32Mse => {
                let (bytes, r, c) = loader.quantize_matrix_q4_g32(tensor, true, num_threads)?;
                Ok(Self::Q4G32 {
                    rows: r,
                    cols: c,
                    bytes,
                })
            }
        }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * 4,
            Self::Q8G32 { bytes, .. } | Self::Q4G32 { bytes, .. } => bytes.len(),
        }
    }

    fn decode_row_f32(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        match self {
            Self::F32 { rows, cols, data } => {
                if row >= *rows || dst.len() != *cols {
                    return Err(format!(
                        "DSparkMatrix::decode_row_f32 out of bounds: row {row}/{rows}, dst {}/{cols}",
                        dst.len()
                    ));
                }
                dst.copy_from_slice(&data[row * cols..(row + 1) * cols]);
                Ok(())
            }
            Self::Q8G32 { rows, cols, bytes } => {
                if row >= *rows || dst.len() != *cols {
                    return Err(format!(
                        "DSparkMatrix::decode_row_f32 out of bounds: row {row}/{rows}, dst {}/{cols}",
                        dst.len()
                    ));
                }
                let n_groups = *cols / 32;
                let sc_off = q8_g32_scales_offset(*rows, *cols);
                let s_stride = n_groups * 2;
                let qs = &bytes[row * *cols..(row + 1) * *cols];
                let sc = &bytes[sc_off + row * s_stride..sc_off + (row + 1) * s_stride];
                for g in 0..n_groups {
                    let s = f16_to_f32(u16::from_le_bytes([sc[g * 2], sc[g * 2 + 1]]));
                    for j in 0..32 {
                        dst[g * 32 + j] = (qs[g * 32 + j] as i8 as f32) * s;
                    }
                }
                Ok(())
            }
            Self::Q4G32 { rows, cols, bytes } => {
                if row >= *rows || dst.len() != *cols {
                    return Err(format!(
                        "DSparkMatrix::decode_row_f32 out of bounds: row {row}/{rows}, dst {}/{cols}",
                        dst.len()
                    ));
                }
                let n_groups = *cols / 32;
                let q_stride = *cols / 2;
                let sc_off = q4_g32_scales_offset(*rows, *cols);
                let s_stride = n_groups * 2;
                let qs = &bytes[row * q_stride..(row + 1) * q_stride];
                let sc = &bytes[sc_off + row * s_stride..sc_off + (row + 1) * s_stride];
                for g in 0..n_groups {
                    let s = f16_to_f32(u16::from_le_bytes([sc[g * 2], sc[g * 2 + 1]]));
                    let qg = &qs[g * 16..(g + 1) * 16];
                    for j in 0..16 {
                        let byte = qg[j];
                        let lo = (byte & 0x0f) as i32 - 8;
                        let hi = ((byte >> 4) & 0x0f) as i32 - 8;
                        dst[g * 32 + j] = (lo as f32) * s;
                        dst[g * 32 + 16 + j] = (hi as f32) * s;
                    }
                }
                Ok(())
            }
        }
    }
}

struct F32GemmCtx {
    w_ptr: *const f32,
    x_ptr: *const f32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    batch: usize,
}

fn f32_gemm_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const F32GemmCtx) };
    let chunk = (c.rows + n_thr - 1) / n_thr;
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    for r in r0..r1 {
        let wr = unsafe { std::slice::from_raw_parts(c.w_ptr.add(r * c.cols), c.cols) };
        for t in 0..c.batch {
            let xt = unsafe { std::slice::from_raw_parts(c.x_ptr.add(t * c.cols), c.cols) };
            let acc = dot_f32(wr, xt);
            unsafe { *c.out_ptr.add(t * c.rows + r) = acc };
        }
    }
}

struct Q8GemmCtx {
    wq_ptr: *const i8,
    sc_ptr: *const u8,
    xq_ptr: *const i8,
    xsc_ptr: *const f32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    s_stride: usize,
    n_groups: usize,
    batch: usize,
}

fn q8_gemm_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const Q8GemmCtx) };
    let chunk = (c.rows + n_thr - 1) / n_thr;
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    for r in r0..r1 {
        let wq = unsafe { std::slice::from_raw_parts(c.wq_ptr.add(r * c.cols), c.cols) };
        let sc = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        for t in 0..c.batch {
            let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr.add(t * c.cols), c.cols) };
            let xsc =
                unsafe { std::slice::from_raw_parts(c.xsc_ptr.add(t * c.n_groups), c.n_groups) };
            let acc = dot_q8_g32_row(wq, sc, xq, xsc);
            unsafe { *c.out_ptr.add(t * c.rows + r) = acc };
        }
    }
}

fn mat_gemm_pool(
    pool: &CpuPool,
    mat: &DSparkMatrix,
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
    match mat {
        DSparkMatrix::F32 { rows, cols, data } => {
            let ctx = F32GemmCtx {
                w_ptr: data.as_ptr(),
                x_ptr: x_f32.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                rows: *rows,
                cols: *cols,
                batch,
            };
            if pool.num_threads() > 1 && *rows >= 64 {
                pool.dispatch(&ctx, f32_gemm_worker);
            } else {
                f32_gemm_worker(0, 1, (&ctx as *const F32GemmCtx) as usize);
            }
        }
        DSparkMatrix::Q8G32 { rows, cols, bytes } => {
            let sc_off = q8_g32_scales_offset(*rows, *cols);
            let n_groups = *cols / 32;
            let ctx = Q8GemmCtx {
                wq_ptr: bytes.as_ptr() as *const i8,
                sc_ptr: unsafe { bytes.as_ptr().add(sc_off) },
                xq_ptr: xq.as_ptr(),
                xsc_ptr: xsc.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                rows: *rows,
                cols: *cols,
                s_stride: n_groups * 2,
                n_groups,
                batch,
            };
            if pool.num_threads() > 1 && *rows >= 64 {
                pool.dispatch(&ctx, q8_gemm_worker);
            } else {
                q8_gemm_worker(0, 1, (&ctx as *const Q8GemmCtx) as usize);
            }
        }
        DSparkMatrix::Q4G32 { rows, cols, bytes } => {
            let view = TensorView::AegonQ4Soa {
                bytes,
                rows: *rows,
                cols: *cols,
            };
            gemm_view_pool(pool, view, batch, x_f32, xq, xsc, xsum, out);
        }
    }
}

struct MarkovArgmaxCtx {
    kind: u8, // 0=F32, 1=Q8, 2=Q4
    p0: *const u8,
    p1: *const u8,
    base_ptr: *const f32,
    ef_ptr: *const f32,
    eq_ptr: *const i8,
    esc_ptr: *const f32,
    esum_ptr: *const i32,
    rows: usize,
    cols: usize,
    q_stride: usize,
    s_stride: usize,
    n_groups: usize,
    best_per_thr: *const AtomicU64,
}

#[inline]
fn pack_best(val: f32, idx: u32) -> u64 {
    ((val.to_bits() as u64) << 32) | (idx as u64)
}

#[inline]
fn unpack_best(bits: u64) -> (f32, u32) {
    (f32::from_bits((bits >> 32) as u32), bits as u32)
}

fn markov_argmax_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const MarkovArgmaxCtx) };
    let chunk = (c.rows + n_thr - 1) / n_thr;
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    if r0 < r1 {
        let base = unsafe { std::slice::from_raw_parts(c.base_ptr, c.rows) };
        match c.kind {
            0 => {
                let ef = unsafe { std::slice::from_raw_parts(c.ef_ptr, c.cols) };
                let wf = c.p0 as *const f32;
                for r in r0..r1 {
                    let wr = unsafe { std::slice::from_raw_parts(wf.add(r * c.cols), c.cols) };
                    let score = base[r] + dot_f32(wr, ef);
                    if score > best_v {
                        best_v = score;
                        best_i = r as u32;
                    }
                }
            }
            1 => {
                let eq = unsafe { std::slice::from_raw_parts(c.eq_ptr, c.cols) };
                let esc = unsafe { std::slice::from_raw_parts(c.esc_ptr, c.n_groups) };
                let wq_all = c.p0 as *const i8;
                for r in r0..r1 {
                    let wq = unsafe { std::slice::from_raw_parts(wq_all.add(r * c.cols), c.cols) };
                    let sc = unsafe {
                        std::slice::from_raw_parts(c.p1.add(r * c.s_stride), c.s_stride)
                    };
                    let score = base[r] + dot_q8_g32_row(wq, sc, eq, esc);
                    if score > best_v {
                        best_v = score;
                        best_i = r as u32;
                    }
                }
            }
            _ => {
                let eq = unsafe { std::slice::from_raw_parts(c.eq_ptr, c.cols) };
                let esc = unsafe { std::slice::from_raw_parts(c.esc_ptr, c.n_groups) };
                let esum = unsafe { std::slice::from_raw_parts(c.esum_ptr, c.n_groups) };
                for r in r0..r1 {
                    let qs = unsafe {
                        std::slice::from_raw_parts(c.p0.add(r * c.q_stride), c.q_stride)
                    };
                    let sc = unsafe {
                        std::slice::from_raw_parts(c.p1.add(r * c.s_stride), c.s_stride)
                    };
                    let score = base[r] + dot_q4_g32_row(qs, sc, eq, esc, esum);
                    if score > best_v {
                        best_v = score;
                        best_i = r as u32;
                    }
                }
            }
        }
    }
    unsafe {
        (*c.best_per_thr.add(tid)).store(pack_best(best_v, best_i), Ordering::Relaxed);
    }
}

fn markov_w2_argmax_pool(
    pool: &CpuPool,
    mat: &DSparkMatrix,
    base_row: &[f32],
    e_f32: &[f32],
    eq: &[i8],
    esc: &[f32],
    esum: &[i32],
) -> u32 {
    let n_thr = pool.num_threads().max(1);
    let mut best_slots = Vec::with_capacity(n_thr);
    for _ in 0..n_thr {
        best_slots.push(AtomicU64::new(pack_best(f32::NEG_INFINITY, 0)));
    }
    let (kind, p0, p1, rows, cols, q_stride, s_stride, n_groups) = match mat {
        DSparkMatrix::F32 { rows, cols, data } => {
            (0u8, data.as_ptr() as *const u8, std::ptr::null(), *rows, *cols, 0, 0, 0)
        }
        DSparkMatrix::Q8G32 { rows, cols, bytes } => {
            let sc_off = q8_g32_scales_offset(*rows, *cols);
            let ng = *cols / 32;
            (1u8, bytes.as_ptr(), unsafe { bytes.as_ptr().add(sc_off) }, *rows, *cols, 0, ng * 2, ng)
        }
        DSparkMatrix::Q4G32 { rows, cols, bytes } => {
            let sc_off = q4_g32_scales_offset(*rows, *cols);
            let ng = *cols / 32;
            (2u8, bytes.as_ptr(), unsafe { bytes.as_ptr().add(sc_off) }, *rows, *cols, *cols / 2, ng * 2, ng)
        }
    };
    let ctx = MarkovArgmaxCtx {
        kind,
        p0,
        p1,
        base_ptr: base_row.as_ptr(),
        ef_ptr: e_f32.as_ptr(),
        eq_ptr: eq.as_ptr(),
        esc_ptr: esc.as_ptr(),
        esum_ptr: esum.as_ptr(),
        rows,
        cols,
        q_stride,
        s_stride,
        n_groups,
        best_per_thr: best_slots.as_ptr(),
    };
    if n_thr > 1 && rows >= 256 {
        pool.dispatch(&ctx, markov_argmax_worker);
    } else {
        markov_argmax_worker(0, 1, (&ctx as *const MarkovArgmaxCtx) as usize);
    }
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    let check_n = if n_thr > 1 && rows >= 256 { n_thr } else { 1 };
    for slot in &best_slots[..check_n] {
        let (v, i) = unpack_best(slot.load(Ordering::Relaxed));
        if v > best_v || (v == best_v && i < best_i) {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Target model embedding and LM-head provider shared with [`DSparkCpuDrafter`].
pub enum DSparkTargetHead {
    /// Packed `.aegon` or `.gguf` target archive.
    WeightSource {
        ws: WeightSource,
        lm_head_name: String,
    },
    /// Official HuggingFace safetensors directory (for BF16 reference verification against `gen_dspark.py`).
    HfSafetensors {
        embed_file: SafetensorsFile,
        embed_name: String,
        lm_head_file: Option<SafetensorsFile>,
        lm_head_name: String,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Synthetic in-memory F32 tables for unit tests.
    InMemoryF32 {
        vocab_size: usize,
        hidden_size: usize,
        embed: Vec<f32>,
        lm_head: Vec<f32>,
    },
}

impl DSparkTargetHead {
    pub fn from_weight_source(ws: WeightSource) -> Self {
        let lm_head_name = if ws.has_tensor("output.weight") {
            "output.weight".to_string()
        } else {
            "token_embd.weight".to_string()
        };
        Self::WeightSource { ws, lm_head_name }
    }

    /// Open a HuggingFace target directory (single `model.safetensors` or sharded
    /// `model.safetensors.index.json`) for exact BF16 embedding and LM-head evaluation.
    pub fn from_hf_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg_bytes = std::fs::read(dir.join("config.json"))
            .map_err(|e| format!("read target config.json: {e}"))?;
        let root = parse_json(&cfg_bytes)?;
        let vocab_size = root
            .get("vocab_size")
            .and_then(|v| v.as_usize())
            .ok_or("target config.json missing vocab_size")?;
        let hidden_size = root
            .get("hidden_size")
            .and_then(|v| v.as_usize())
            .ok_or("target config.json missing hidden_size")?;

        let resolve_shard = |tensor_name: &str| -> Result<Option<String>, String> {
            let idx_path = dir.join("model.safetensors.index.json");
            if idx_path.is_file() {
                let ib = std::fs::read(&idx_path)
                    .map_err(|e| format!("read safetensors index: {e}"))?;
                let ir = parse_json(&ib)?;
                let wm = ir
                    .get("weight_map")
                    .ok_or("safetensors index missing weight_map")?;
                Ok(wm.get(tensor_name).and_then(|v| v.as_str()).map(|s| s.to_string()))
            } else {
                Ok(Some("model.safetensors".to_string()))
            }
        };

        let embed_candidates = ["model.embed_tokens.weight", "model.embed_tokens"];
        let mut embed_pick = None;
        for cand in embed_candidates {
            if let Some(shard) = resolve_shard(cand)? {
                let st = SafetensorsFile::open(dir.join(&shard))?;
                if st.tensor_info(cand).is_some() {
                    embed_pick = Some((st, cand.to_string(), shard));
                    break;
                }
            }
        }
        let (embed_file, embed_name, embed_shard) = embed_pick
            .ok_or_else(|| format!("target HF dir '{}' missing model.embed_tokens.weight", dir.display()))?;

        let (lm_head_file, lm_head_name) = if let Some(shard) = resolve_shard("lm_head.weight")? {
            if shard == embed_shard {
                if embed_file.tensor_info("lm_head.weight").is_some() {
                    (None, "lm_head.weight".to_string())
                } else {
                    (None, embed_name.clone())
                }
            } else {
                let st = SafetensorsFile::open(dir.join(&shard))?;
                if st.tensor_info("lm_head.weight").is_some() {
                    (Some(st), "lm_head.weight".to_string())
                } else {
                    (None, embed_name.clone())
                }
            }
        } else {
            (None, embed_name.clone())
        };

        Ok(Self::HfSafetensors {
            embed_file,
            embed_name,
            lm_head_file,
            lm_head_name,
            vocab_size,
            hidden_size,
        })
    }

    fn validate_dims(&self, vocab_size: usize, hidden_size: usize) -> Result<(), String> {
        match self {
            Self::WeightSource { ws, lm_head_name } => {
                let view = ws.matrix(lm_head_name)?;
                let (rows, cols) = match view {
                    TensorView::AegonQ4Soa { rows, cols, .. }
                    | TensorView::AegonQ4RowPacked { rows, cols, .. }
                    | TensorView::AegonQ3Soa { rows, cols, .. }
                    | TensorView::AegonQ2G32Soa { rows, cols, .. }
                    | TensorView::AegonQ2G64Soa { rows, cols, .. }
                    | TensorView::Gguf { rows, cols, .. } => (rows, cols),
                };
                if rows != vocab_size || cols != hidden_size {
                    return Err(format!(
                        "DSpark target lm_head '{lm_head_name}' shape ({rows}, {cols}) != drafter ({vocab_size}, {hidden_size})"
                    ));
                }
                Ok(())
            }
            Self::HfSafetensors {
                embed_file,
                lm_head_file,
                lm_head_name,
                vocab_size: tv,
                hidden_size: th,
                ..
            } => {
                if *tv != vocab_size || *th != hidden_size {
                    return Err(format!(
                        "DSpark HF target dims ({tv}, {th}) != drafter ({vocab_size}, {hidden_size})"
                    ));
                }
                let st = lm_head_file.as_ref().unwrap_or(embed_file);
                let _ = st.tensor_bytes_checked(lm_head_name, &[vocab_size, hidden_size])?;
                Ok(())
            }
            Self::InMemoryF32 {
                vocab_size: tv,
                hidden_size: th,
                embed,
                lm_head,
            } => {
                if *tv != vocab_size || *th != hidden_size {
                    return Err(format!(
                        "DSpark InMemoryF32 target dims ({tv}, {th}) != drafter ({vocab_size}, {hidden_size})"
                    ));
                }
                let expected = vocab_size
                    .checked_mul(hidden_size)
                    .ok_or_else(|| "DSpark target lm_head size overflow".to_string())?;
                if embed.len() != expected || lm_head.len() != expected {
                    return Err(format!(
                        "DSpark InMemoryF32 table len mismatch: embed={}, lm_head={}, expected={expected}",
                        embed.len(),
                        lm_head.len()
                    ));
                }
                Ok(())
            }
        }
    }

    fn lookup_embed(&self, token_id: u32, dst: &mut [f32]) -> Result<(), String> {
        match self {
            Self::WeightSource { ws, .. } => {
                ws.lookup_row_f32("token_embd.weight", token_id as usize, dst)
            }
            Self::HfSafetensors {
                embed_file,
                embed_name,
                vocab_size,
                hidden_size,
                ..
            } => {
                let r = token_id as usize;
                if r >= *vocab_size || dst.len() != *hidden_size {
                    return Err(format!(
                        "HF embed lookup out of range: tok {r}/{vocab_size}, dst {}/{hidden_size}",
                        dst.len()
                    ));
                }
                let (info, raw) = embed_file.tensor_bytes_checked(embed_name, &[*vocab_size, *hidden_size])?;
                let stride = *hidden_size * info.dtype.elem_bytes();
                decode_raw_f32_row(info.dtype, &raw[r * stride..(r + 1) * stride], dst)
            }
            Self::InMemoryF32 {
                vocab_size,
                hidden_size,
                embed,
                ..
            } => {
                let r = token_id as usize;
                if r >= *vocab_size || dst.len() != *hidden_size {
                    return Err(format!(
                        "InMemory embed lookup out of range: tok {r}/{vocab_size}"
                    ));
                }
                dst.copy_from_slice(&embed[r * hidden_size..(r + 1) * hidden_size]);
                Ok(())
            }
        }
    }

    fn lm_head_gemm(
        &self,
        pool: &CpuPool,
        batch: usize,
        h_f32: &[f32],
        hq: &[i8],
        hsc: &[f32],
        hsum: &[i32],
        out: &mut [f32],
    ) -> Result<(), String> {
        match self {
            Self::WeightSource { ws, lm_head_name } => {
                let view = ws.matrix(lm_head_name)?;
                gemm_view_pool(pool, view, batch, h_f32, hq, hsc, hsum, out);
                Ok(())
            }
            Self::HfSafetensors {
                embed_file,
                lm_head_file,
                lm_head_name,
                vocab_size,
                hidden_size,
                ..
            } => {
                let st = lm_head_file.as_ref().unwrap_or(embed_file);
                let (info, raw) = st.tensor_bytes_checked(lm_head_name, &[*vocab_size, *hidden_size])?;
                match info.dtype {
                    aegon_core::mtp_weights::SafetensorDtype::BF16 => {
                        struct Bf16HeadCtx {
                            raw_ptr: *const u8,
                            x_ptr: *const f32,
                            out_ptr: *mut f32,
                            rows: usize,
                            cols: usize,
                            batch: usize,
                        }
                        fn worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
                            let c = unsafe { &*(ctx_ptr as *const Bf16HeadCtx) };
                            let chunk = (c.rows + n_thr - 1) / n_thr;
                            let r0 = tid * chunk;
                            let r1 = (r0 + chunk).min(c.rows);
                            let stride = c.cols * 2;
                            for r in r0..r1 {
                                let row_b = unsafe {
                                    std::slice::from_raw_parts(c.raw_ptr.add(r * stride), stride)
                                };
                                for t in 0..c.batch {
                                    let xt = unsafe {
                                        std::slice::from_raw_parts(c.x_ptr.add(t * c.cols), c.cols)
                                    };
                                    let acc = dot_bf16_bytes_f32(row_b, xt);
                                    unsafe { *c.out_ptr.add(t * c.rows + r) = acc };
                                }
                            }
                        }
                        let ctx = Bf16HeadCtx {
                            raw_ptr: raw.as_ptr(),
                            x_ptr: h_f32.as_ptr(),
                            out_ptr: out.as_mut_ptr(),
                            rows: *vocab_size,
                            cols: *hidden_size,
                            batch,
                        };
                        if pool.num_threads() > 1 {
                            pool.dispatch(&ctx, worker);
                        } else {
                            worker(0, 1, (&ctx as *const Bf16HeadCtx) as usize);
                        }
                        Ok(())
                    }
                    aegon_core::mtp_weights::SafetensorDtype::F32 => {
                        if cfg!(target_endian = "little")
                            && raw.as_ptr().align_offset(std::mem::align_of::<f32>()) == 0
                        {
                            let ctx = F32GemmCtx {
                                w_ptr: raw.as_ptr() as *const f32,
                                x_ptr: h_f32.as_ptr(),
                                out_ptr: out.as_mut_ptr(),
                                rows: *vocab_size,
                                cols: *hidden_size,
                                batch,
                            };
                            if pool.num_threads() > 1 {
                                pool.dispatch(&ctx, f32_gemm_worker);
                            } else {
                                f32_gemm_worker(0, 1, (&ctx as *const F32GemmCtx) as usize);
                            }
                        } else {
                            struct F32BytesHeadCtx {
                                raw_ptr: *const u8,
                                x_ptr: *const f32,
                                out_ptr: *mut f32,
                                rows: usize,
                                cols: usize,
                                batch: usize,
                            }
                            fn worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
                                let c = unsafe { &*(ctx_ptr as *const F32BytesHeadCtx) };
                                let chunk = (c.rows + n_thr - 1) / n_thr;
                                let r0 = tid * chunk;
                                let r1 = (r0 + chunk).min(c.rows);
                                let stride = c.cols * 4;
                                for r in r0..r1 {
                                    let row_b = unsafe {
                                        std::slice::from_raw_parts(
                                            c.raw_ptr.add(r * stride),
                                            stride,
                                        )
                                    };
                                    for t in 0..c.batch {
                                        let xt = unsafe {
                                            std::slice::from_raw_parts(
                                                c.x_ptr.add(t * c.cols),
                                                c.cols,
                                            )
                                        };
                                        let acc = dot_f32_bytes_f32(row_b, xt);
                                        unsafe { *c.out_ptr.add(t * c.rows + r) = acc };
                                    }
                                }
                            }
                            let ctx = F32BytesHeadCtx {
                                raw_ptr: raw.as_ptr(),
                                x_ptr: h_f32.as_ptr(),
                                out_ptr: out.as_mut_ptr(),
                                rows: *vocab_size,
                                cols: *hidden_size,
                                batch,
                            };
                            if pool.num_threads() > 1 {
                                pool.dispatch(&ctx, worker);
                            } else {
                                worker(0, 1, (&ctx as *const F32BytesHeadCtx) as usize);
                            }
                        }
                        Ok(())
                    }
                    other => Err(format!("HF lm_head unsupported dtype {other:?}")),
                }
            }
            Self::InMemoryF32 {
                vocab_size,
                hidden_size,
                lm_head,
                ..
            } => {
                let ctx = F32GemmCtx {
                    w_ptr: lm_head.as_ptr(),
                    x_ptr: h_f32.as_ptr(),
                    out_ptr: out.as_mut_ptr(),
                    rows: *vocab_size,
                    cols: *hidden_size,
                    batch,
                };
                if pool.num_threads() > 1 && *vocab_size >= 64 {
                    pool.dispatch(&ctx, f32_gemm_worker);
                } else {
                    f32_gemm_worker(0, 1, (&ctx as *const F32GemmCtx) as usize);
                }
                Ok(())
            }
        }
    }
}

struct DSparkLayerWeights {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    q_proj: DSparkMatrix,
    k_proj: DSparkMatrix,
    v_proj: DSparkMatrix,
    o_proj: DSparkMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate_proj: DSparkMatrix,
    up_proj: DSparkMatrix,
    down_proj: DSparkMatrix,
}

enum CtxKvStorage {
    F32 { k: Vec<Vec<f32>>, v: Vec<Vec<f32>> },
    F16 { k: Vec<Vec<u16>>, v: Vec<Vec<u16>> },
}

/// Detailed output from [`DSparkCpuDrafter::draft_detailed`] (for reference verification).
pub struct DSparkDraftDetailed {
    pub tokens: Vec<u32>,
    pub conf_logits: Vec<f32>,
    pub conf_probs: Vec<f32>,
    /// Flat `[k_keep * vocab_size]` base logits (before Markov residual).
    pub base_logits: Vec<f32>,
}

/// Fast CPU runner for DSpark parallel block speculative draft models.
pub struct DSparkCpuDrafter {
    pub cfg: DSparkConfig,
    pub fmt: DSparkQuantFormat,
    pub cost: MtpDrafterCost,
    pub max_ctx: usize,
    ctx_len: usize,
    context_window: Option<usize>,
    pool: CpuPool,
    target_head: DSparkTargetHead,

    // Weights
    fc: DSparkMatrix,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<DSparkLayerWeights>,
    markov_w1: DSparkMatrix,
    markov_w2: DSparkMatrix,
    conf_w: Vec<f32>, // [hidden_size + markov_rank]
    conf_bias: f32,
    inv_freq: Vec<f32>,   // [head_dim / 2]
    mask_embed: Vec<f32>, // [hidden_size] cached target embed for mask_token_id

    // Context KV cache (populated from target aux hidden states)
    ctx_kv: CtxKvStorage,

    // Reusable scratch buffers
    h_buf: Vec<f32>,
    n_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out: Vec<f32>,
    o_buf: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    base_logits: Vec<f32>,
    e_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    // Context ingest scratch (up to INGEST_CHUNK tokens)
    ingest_ctx: Vec<f32>,
    ingest_k: Vec<f32>,
    ingest_v: Vec<f32>,
    ingest_cos: Vec<f32>,
    ingest_sin: Vec<f32>,
    // Quantized activation scratch
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
}

const DSPARK_INGEST_CHUNK: usize = 64;

impl DSparkCpuDrafter {
    /// Recommended runtime quantization format (validated in `w3-core-report.md`).
    pub const RECOMMENDED_QUANT: DSparkQuantFormat = DSparkQuantFormat::Q4G32;

    /// Load a DSpark drafter from an HF folder (`config.json` + `model.safetensors`).
    pub fn load(
        draft_dir: impl AsRef<Path>,
        target_head: DSparkTargetHead,
        fmt: DSparkQuantFormat,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let loader = DSparkLoader::open(draft_dir)?;
        Self::from_loader(&loader, target_head, fmt, max_ctx, num_threads)
    }

    /// Construct from an already-opened [`DSparkLoader`] (supports both disk and synthetic tests).
    pub fn from_loader(
        loader: &DSparkLoader,
        target_head: DSparkTargetHead,
        fmt: DSparkQuantFormat,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let cfg = loader.cfg().clone();
        target_head.validate_dims(cfg.vocab_size, cfg.hidden_size)?;
        let cost = loader.cost();
        let n_thr = num_threads.max(1);
        let pool = CpuPool::new(n_thr);

        let fc = DSparkMatrix::load(loader, DSparkTensor::Fc, fmt, n_thr)?;
        let hidden_norm = loader.read_vector_f32(DSparkTensor::HiddenNorm)?;
        let norm = loader.read_vector_f32(DSparkTensor::Norm)?;
        let markov_w1 = DSparkMatrix::load(loader, DSparkTensor::MarkovW1, fmt, n_thr)?;
        let markov_w2 = DSparkMatrix::load(loader, DSparkTensor::MarkovW2, fmt, n_thr)?;
        let conf_w = loader.read_vector_f32(DSparkTensor::ConfWeight)?;
        let conf_bias_v = loader.read_vector_f32(DSparkTensor::ConfBias)?;
        let conf_bias = conf_bias_v[0];

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            layers.push(DSparkLayerWeights {
                input_layernorm: loader.read_vector_f32(DSparkTensor::LayerInputNorm(l))?,
                post_attention_layernorm: loader
                    .read_vector_f32(DSparkTensor::LayerPostAttnNorm(l))?,
                q_proj: DSparkMatrix::load(loader, DSparkTensor::LayerQProj(l), fmt, n_thr)?,
                k_proj: DSparkMatrix::load(loader, DSparkTensor::LayerKProj(l), fmt, n_thr)?,
                v_proj: DSparkMatrix::load(loader, DSparkTensor::LayerVProj(l), fmt, n_thr)?,
                o_proj: DSparkMatrix::load(loader, DSparkTensor::LayerOProj(l), fmt, n_thr)?,
                q_norm: loader.read_vector_f32(DSparkTensor::LayerQNorm(l))?,
                k_norm: loader.read_vector_f32(DSparkTensor::LayerKNorm(l))?,
                gate_proj: DSparkMatrix::load(loader, DSparkTensor::LayerGateProj(l), fmt, n_thr)?,
                up_proj: DSparkMatrix::load(loader, DSparkTensor::LayerUpProj(l), fmt, n_thr)?,
                down_proj: DSparkMatrix::load(loader, DSparkTensor::LayerDownProj(l), fmt, n_thr)?,
            });
        }

        let hd = cfg.head_dim;
        let half = hd / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32))
            .collect();

        let hs = cfg.hidden_size;
        let mut mask_embed = vec![0.0f32; hs];
        target_head.lookup_embed(cfg.mask_token_id, &mut mask_embed)?;

        let n_layers = cfg.num_hidden_layers;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;
        let inter = cfg.intermediate_size;
        let g = cfg.block_size;

        let ctx_kv = match fmt {
            DSparkQuantFormat::F32 => CtxKvStorage::F32 {
                k: vec![vec![0.0f32; max_ctx * kv_dim]; n_layers],
                v: vec![vec![0.0f32; max_ctx * kv_dim]; n_layers],
            },
            DSparkQuantFormat::Q8G32 | DSparkQuantFormat::Q4G32 | DSparkQuantFormat::Q4G32Mse => {
                CtxKvStorage::F16 {
                    k: vec![vec![0u16; max_ctx * kv_dim]; n_layers],
                    v: vec![vec![0u16; max_ctx * kv_dim]; n_layers],
                }
            }
        };

        let markov_rank = cfg.markov_rank;
        let max_act_dim = (DSPARK_INGEST_CHUNK * cfg.aux_dim())
            .max(g * hs.max(q_dim).max(inter))
            .max(markov_rank);

        Ok(Self {
            cfg,
            fmt,
            cost,
            max_ctx,
            ctx_len: 0,
            context_window: None,
            pool,
            target_head,
            fc,
            hidden_norm,
            norm,
            layers,
            markov_w1,
            markov_w2,
            conf_w,
            conf_bias,
            inv_freq,
            mask_embed,
            ctx_kv,
            h_buf: vec![0.0f32; g * hs],
            n_buf: vec![0.0f32; g * hs],
            q_buf: vec![0.0f32; g * q_dim],
            k_buf: vec![0.0f32; g * kv_dim],
            v_buf: vec![0.0f32; g * kv_dim],
            attn_out: vec![0.0f32; g * q_dim],
            o_buf: vec![0.0f32; g * hs],
            mlp_gate: vec![0.0f32; g * inter],
            mlp_up: vec![0.0f32; g * inter],
            mlp_down: vec![0.0f32; g * hs],
            base_logits: Vec::new(),
            e_buf: vec![0.0f32; markov_rank],
            scores_buf: vec![0.0f32; max_ctx + g],
            cos_buf: vec![0.0f32; g * half],
            sin_buf: vec![0.0f32; g * half],
            ingest_ctx: vec![0.0f32; DSPARK_INGEST_CHUNK * hs],
            ingest_k: vec![0.0f32; DSPARK_INGEST_CHUNK * kv_dim],
            ingest_v: vec![0.0f32; DSPARK_INGEST_CHUNK * kv_dim],
            ingest_cos: vec![0.0f32; DSPARK_INGEST_CHUNK * half],
            ingest_sin: vec![0.0f32; DSPARK_INGEST_CHUNK * half],
            act_q: vec![0i8; max_act_dim],
            act_sc: vec![0.0f32; max_act_dim / 32 + 64],
            act_sum: vec![0i32; max_act_dim / 32 + 64],
        })
    }

    /// Total in-memory weight bytes (excluding target embedding/LM-head and KV cache).
    pub fn weight_bytes(&self) -> usize {
        let mut total = self.fc.byte_len()
            + self.markov_w1.byte_len()
            + self.markov_w2.byte_len()
            + (self.hidden_norm.len() + self.norm.len() + self.conf_w.len() + 1) * 4;
        for l in &self.layers {
            total += l.q_proj.byte_len()
                + l.k_proj.byte_len()
                + l.v_proj.byte_len()
                + l.o_proj.byte_len()
                + l.gate_proj.byte_len()
                + l.up_proj.byte_len()
                + l.down_proj.byte_len()
                + (l.input_layernorm.len()
                    + l.post_attention_layernorm.len()
                    + l.q_norm.len()
                    + l.k_norm.len())
                    * 4;
        }
        total
    }

    /// Number of target context positions currently stored in this drafter's KV cache.
    #[inline]
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    /// Optionally restrict attention during drafting to only the last `window` context positions
    /// (`None` = attend over all `0..ctx_len`). Absolute RoPE positions are preserved.
    pub fn set_context_window(&mut self, window: Option<usize>) {
        self.context_window = window;
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn rollback(&mut self, new_pos: usize) {
        self.ctx_len = new_pos.min(self.ctx_len);
    }

    fn quantize_batch(&mut self, x: &[f32], batch: usize, cols: usize) {
        if self.fmt == DSparkQuantFormat::F32 {
            return;
        }
        let n_groups = cols / 32;
        for t in 0..batch {
            quantize_act_q8_g32(
                &x[t * cols..(t + 1) * cols],
                &mut self.act_q[t * cols..(t + 1) * cols],
                &mut self.act_sc[t * n_groups..(t + 1) * n_groups],
                &mut self.act_sum[t * n_groups..(t + 1) * n_groups],
            );
        }
    }

    /// Ingest `count` committed target aux-hidden rows (`[count, aux_dim]`) starting at `start_pos`
    /// into every draft layer's context KV cache (`ctx = RMSNorm(fc * aux)` -> `k_proj/k_norm/rope`,
    /// `v_proj`). Never passes context through the 5 draft transformer layers.
    pub fn ingest_aux_context(
        &mut self,
        start_pos: usize,
        count: usize,
        aux_f32: &[f32],
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let aux_dim = self.cfg.aux_dim();
        if aux_f32.len() != count * aux_dim {
            return Err(format!(
                "DSpark ingest_aux_context: len {} != count({count}) * aux_dim({aux_dim})",
                aux_f32.len()
            ));
        }
        if start_pos != self.ctx_len {
            return Err(format!(
                "DSpark ingest_aux_context: start_pos {start_pos} != ctx_len {}",
                self.ctx_len
            ));
        }
        if start_pos + count > self.max_ctx {
            return Err(format!(
                "DSpark ingest_aux_context: end {} > max_ctx {}",
                start_pos + count,
                self.max_ctx
            ));
        }

        let hs = self.cfg.hidden_size;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let kv_dim = n_kv * hd;
        let half = hd / 2;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.cfg.num_hidden_layers;

        let mut offset = 0usize;
        while offset < count {
            let chunk = (count - offset).min(DSPARK_INGEST_CHUNK);
            let pos0 = start_pos + offset;
            let aux_sl = &aux_f32[offset * aux_dim..(offset + chunk) * aux_dim];

            // 1. proj = aux @ fc.T, then ctx = RMSNorm(proj, hidden_norm)
            self.quantize_batch(aux_sl, chunk, aux_dim);
            let aux_ng = aux_dim / 32;
            mat_gemm_pool(
                &self.pool,
                &self.fc,
                chunk,
                aux_sl,
                &self.act_q[..chunk * aux_dim],
                &self.act_sc[..chunk * aux_ng],
                &self.act_sum[..chunk * aux_ng],
                &mut self.ingest_ctx[..chunk * hs],
            );
            for t in 0..chunk {
                let mut tmp = [0.0f32; 4096];
                let slice = &mut self.ingest_ctx[t * hs..(t + 1) * hs];
                if hs <= tmp.len() {
                    rmsnorm(slice, &self.hidden_norm, eps, &mut tmp[..hs]);
                    slice.copy_from_slice(&tmp[..hs]);
                } else {
                    let mut vtmp = vec![0.0f32; hs];
                    rmsnorm(slice, &self.hidden_norm, eps, &mut vtmp);
                    slice.copy_from_slice(&vtmp);
                }
            }

            // Precompute RoPE cos/sin for positions pos0..pos0+chunk
            for t in 0..chunk {
                let p = (pos0 + t) as f32;
                for i in 0..half {
                    let ang = p * self.inv_freq[i];
                    self.ingest_cos[t * half + i] = ang.cos();
                    self.ingest_sin[t * half + i] = ang.sin();
                }
            }

            // 2. Quantize ctx once, then project K/V for each draft layer
            if self.fmt != DSparkQuantFormat::F32 {
                let hs_ng = hs / 32;
                for t in 0..chunk {
                    quantize_act_q8_g32(
                        &self.ingest_ctx[t * hs..(t + 1) * hs],
                        &mut self.act_q[t * hs..(t + 1) * hs],
                        &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                        &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                    );
                }
            }
            let hs_ng = hs / 32;

            for l in 0..n_layers {
                mat_gemm_pool(
                    &self.pool,
                    &self.layers[l].k_proj,
                    chunk,
                    &self.ingest_ctx[..chunk * hs],
                    &self.act_q[..chunk * hs],
                    &self.act_sc[..chunk * hs_ng],
                    &self.act_sum[..chunk * hs_ng],
                    &mut self.ingest_k[..chunk * kv_dim],
                );
                mat_gemm_pool(
                    &self.pool,
                    &self.layers[l].v_proj,
                    chunk,
                    &self.ingest_ctx[..chunk * hs],
                    &self.act_q[..chunk * hs],
                    &self.act_sc[..chunk * hs_ng],
                    &self.act_sum[..chunk * hs_ng],
                    &mut self.ingest_v[..chunk * kv_dim],
                );

                // Per-head k_norm + RoPE, then store into ctx_kv[l]
                let mut k_tmp = [0.0f32; 256];
                for t in 0..chunk {
                    let cos_t = &self.ingest_cos[t * half..(t + 1) * half];
                    let sin_t = &self.ingest_sin[t * half..(t + 1) * half];
                    for h in 0..n_kv {
                        let base = t * kv_dim + h * hd;
                        let ks = &mut self.ingest_k[base..base + hd];
                        rmsnorm(ks, &self.layers[l].k_norm, eps, &mut k_tmp[..hd]);
                        apply_half_split_rope(&mut k_tmp[..hd], cos_t, sin_t);
                        ks.copy_from_slice(&k_tmp[..hd]);
                    }
                }

                let dst_off = pos0 * kv_dim;
                let n_elem = chunk * kv_dim;
                match &mut self.ctx_kv {
                    CtxKvStorage::F32 { k, v } => {
                        k[l][dst_off..dst_off + n_elem]
                            .copy_from_slice(&self.ingest_k[..n_elem]);
                        v[l][dst_off..dst_off + n_elem]
                            .copy_from_slice(&self.ingest_v[..n_elem]);
                    }
                    CtxKvStorage::F16 { k, v } => {
                        let dk = &mut k[l][dst_off..dst_off + n_elem];
                        let dv = &mut v[l][dst_off..dst_off + n_elem];
                        for i in 0..n_elem {
                            dk[i] = f32_to_f16_fast(self.ingest_k[i]);
                            dv[i] = f32_to_f16_fast(self.ingest_v[i]);
                        }
                    }
                }
            }

            offset += chunk;
        }
        self.ctx_len = start_pos + count;
        Ok(())
    }

    /// Run one parallel DSpark block pass and emit up to `k_max.min(block_size)` candidate tokens
    /// plus per-token acceptance probabilities (`sigmoid(conf_logit)`) in `[0, 1]`.
    pub fn draft(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.draft_impl(anchor_token, k_max, out_tokens, out_confidence, None, false)
    }

    /// Run one full DSpark block pass returning tokens, raw confidence logits, confidence
    /// probabilities, and base logits (`[k_keep * vocab_size]`) for reference verification.
    pub fn draft_detailed(
        &mut self,
        anchor_token: u32,
        k_max: usize,
    ) -> Result<DSparkDraftDetailed, String> {
        let mut tokens = Vec::new();
        let mut conf_probs = Vec::new();
        let mut conf_logits = Vec::new();
        self.draft_impl(
            anchor_token,
            k_max,
            &mut tokens,
            &mut conf_probs,
            Some(&mut conf_logits),
            true,
        )?;
        let k_keep = tokens.len();
        let vocab = self.cfg.vocab_size;
        let base_logits = self.base_logits[..k_keep * vocab].to_vec();
        Ok(DSparkDraftDetailed {
            tokens,
            conf_logits,
            conf_probs,
            base_logits,
        })
    }

    fn draft_impl(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
        mut out_conf_logits: Option<&mut Vec<f32>>,
        _keep_base: bool,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        if let Some(cl) = out_conf_logits.as_deref_mut() {
            cl.clear();
        }
        let g = self.cfg.block_size;
        let k_keep = k_max.min(g);
        if k_keep == 0 {
            return Ok(());
        }

        let p_ctx = self.ctx_len;
        let hs = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = n_kv * hd;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size;
        let half = hd / 2;
        let eps = self.cfg.rms_norm_eps;
        let gqa_group = nh / n_kv;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        // 1. Embed [anchor, mask * (g - 1)] using the target's embedding table
        self.target_head
            .lookup_embed(anchor_token, &mut self.h_buf[..hs])?;
        for t in 1..g {
            self.h_buf[t * hs..(t + 1) * hs].copy_from_slice(&self.mask_embed);
        }

        // Precompute RoPE cos/sin for positions P .. P + g
        for t in 0..g {
            let pos_f = (p_ctx + t) as f32;
            for i in 0..half {
                let ang = pos_f * self.inv_freq[i];
                self.cos_buf[t * half + i] = ang.cos();
                self.sin_buf[t * half + i] = ang.sin();
            }
        }

        let ctx_start = match self.context_window {
            Some(w) => p_ctx.saturating_sub(w),
            None => 0,
        };
        let n_ctx = p_ctx - ctx_start;
        let total_k = n_ctx + g;
        if self.scores_buf.len() < total_k {
            self.scores_buf.resize(total_k, 0.0);
        }

        let hs_ng = hs / 32;
        let q_ng = q_dim / 32;
        let inter_ng = inter / 32;
        let mut head_tmp = [0.0f32; 256];

        // 2. Five bidirectional Qwen3-style draft layers (block K/V discarded after each layer)
        for l in 0..self.cfg.num_hidden_layers {
            for t in 0..g {
                rmsnorm(
                    &self.h_buf[t * hs..(t + 1) * hs],
                    &self.layers[l].input_layernorm,
                    eps,
                    &mut self.n_buf[t * hs..(t + 1) * hs],
                );
            }
            if self.fmt != DSparkQuantFormat::F32 {
                for t in 0..g {
                    quantize_act_q8_g32(
                        &self.n_buf[t * hs..(t + 1) * hs],
                        &mut self.act_q[t * hs..(t + 1) * hs],
                        &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                        &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                    );
                }
            }
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].q_proj,
                g,
                &self.n_buf[..g * hs],
                &self.act_q[..g * hs],
                &self.act_sc[..g * hs_ng],
                &self.act_sum[..g * hs_ng],
                &mut self.q_buf[..g * q_dim],
            );
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].k_proj,
                g,
                &self.n_buf[..g * hs],
                &self.act_q[..g * hs],
                &self.act_sc[..g * hs_ng],
                &self.act_sum[..g * hs_ng],
                &mut self.k_buf[..g * kv_dim],
            );
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].v_proj,
                g,
                &self.n_buf[..g * hs],
                &self.act_q[..g * hs],
                &self.act_sc[..g * hs_ng],
                &self.act_sum[..g * hs_ng],
                &mut self.v_buf[..g * kv_dim],
            );

            // Q/K RMSNorm + half-split RoPE at P..P+g
            for t in 0..g {
                let cos_t = &self.cos_buf[t * half..(t + 1) * half];
                let sin_t = &self.sin_buf[t * half..(t + 1) * half];
                for qh in 0..nh {
                    let base = t * q_dim + qh * hd;
                    let qs = &mut self.q_buf[base..base + hd];
                    rmsnorm(qs, &self.layers[l].q_norm, eps, &mut head_tmp[..hd]);
                    apply_half_split_rope(&mut head_tmp[..hd], cos_t, sin_t);
                    qs.copy_from_slice(&head_tmp[..hd]);
                }
                for kvh in 0..n_kv {
                    let base = t * kv_dim + kvh * hd;
                    let ks = &mut self.k_buf[base..base + hd];
                    rmsnorm(ks, &self.layers[l].k_norm, eps, &mut head_tmp[..hd]);
                    apply_half_split_rope(&mut head_tmp[..hd], cos_t, sin_t);
                    ks.copy_from_slice(&head_tmp[..hd]);
                }
            }

            // Bidirectional attention over [ctx_start..P, block 0..g] (NO causal mask)
            self.attn_out[..g * q_dim].fill(0.0);
            for t in 0..g {
                for qh in 0..nh {
                    let kvh = qh / gqa_group;
                    let q_vec = &self.q_buf[t * q_dim + qh * hd..t * q_dim + (qh + 1) * hd];
                    let scores = &mut self.scores_buf[..total_k];
                    let mut max_s = f32::NEG_INFINITY;

                    match &self.ctx_kv {
                        CtxKvStorage::F32 { k, .. } => {
                            let ck = &k[l];
                            for j in 0..n_ctx {
                                let kb = (ctx_start + j) * kv_dim + kvh * hd;
                                let s = dot_f32(q_vec, &ck[kb..kb + hd]) * attn_scale;
                                scores[j] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                        }
                        CtxKvStorage::F16 { k, .. } => {
                            let ck = &k[l];
                            for j in 0..n_ctx {
                                let kb = (ctx_start + j) * kv_dim + kvh * hd;
                                let s = dot_f32_f16_u16(q_vec, &ck[kb..kb + hd]) * attn_scale;
                                scores[j] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                        }
                    }
                    for j in 0..g {
                        let kb = j * kv_dim + kvh * hd;
                        let s = dot_f32(q_vec, &self.k_buf[kb..kb + hd]) * attn_scale;
                        scores[n_ctx + j] = s;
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
                    let out_h = &mut self.attn_out[t * q_dim + qh * hd..t * q_dim + (qh + 1) * hd];
                    match &self.ctx_kv {
                        CtxKvStorage::F32 { v, .. } => {
                            let cv = &v[l];
                            for j in 0..n_ctx {
                                let w = scores[j] * inv_sum;
                                let vb = (ctx_start + j) * kv_dim + kvh * hd;
                                for d in 0..hd {
                                    out_h[d] += w * cv[vb + d];
                                }
                            }
                        }
                        CtxKvStorage::F16 { v, .. } => {
                            let cv = &v[l];
                            for j in 0..n_ctx {
                                let w = scores[j] * inv_sum;
                                let vb = (ctx_start + j) * kv_dim + kvh * hd;
                                axpy_f32_f16_u16(w, &cv[vb..vb + hd], out_h);
                            }
                        }
                    }
                    for j in 0..g {
                        let w = scores[n_ctx + j] * inv_sum;
                        let vb = j * kv_dim + kvh * hd;
                        for d in 0..hd {
                            out_h[d] += w * self.v_buf[vb + d];
                        }
                    }
                }
            }

            // O projection + residual
            if self.fmt != DSparkQuantFormat::F32 {
                for t in 0..g {
                    quantize_act_q8_g32(
                        &self.attn_out[t * q_dim..(t + 1) * q_dim],
                        &mut self.act_q[t * q_dim..(t + 1) * q_dim],
                        &mut self.act_sc[t * q_ng..(t + 1) * q_ng],
                        &mut self.act_sum[t * q_ng..(t + 1) * q_ng],
                    );
                }
            }
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].o_proj,
                g,
                &self.attn_out[..g * q_dim],
                &self.act_q[..g * q_dim],
                &self.act_sc[..g * q_ng],
                &self.act_sum[..g * q_ng],
                &mut self.o_buf[..g * hs],
            );
            for i in 0..g * hs {
                self.h_buf[i] += self.o_buf[i];
            }

            // Post-attention norm + SwiGLU MLP + residual
            for t in 0..g {
                rmsnorm(
                    &self.h_buf[t * hs..(t + 1) * hs],
                    &self.layers[l].post_attention_layernorm,
                    eps,
                    &mut self.n_buf[t * hs..(t + 1) * hs],
                );
            }
            if self.fmt != DSparkQuantFormat::F32 {
                for t in 0..g {
                    quantize_act_q8_g32(
                        &self.n_buf[t * hs..(t + 1) * hs],
                        &mut self.act_q[t * hs..(t + 1) * hs],
                        &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                        &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                    );
                }
            }
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].gate_proj,
                g,
                &self.n_buf[..g * hs],
                &self.act_q[..g * hs],
                &self.act_sc[..g * hs_ng],
                &self.act_sum[..g * hs_ng],
                &mut self.mlp_gate[..g * inter],
            );
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].up_proj,
                g,
                &self.n_buf[..g * hs],
                &self.act_q[..g * hs],
                &self.act_sc[..g * hs_ng],
                &self.act_sum[..g * hs_ng],
                &mut self.mlp_up[..g * inter],
            );
            for i in 0..g * inter {
                self.mlp_gate[i] = silu(self.mlp_gate[i]) * self.mlp_up[i];
            }
            if self.fmt != DSparkQuantFormat::F32 {
                for t in 0..g {
                    quantize_act_q8_g32(
                        &self.mlp_gate[t * inter..(t + 1) * inter],
                        &mut self.act_q[t * inter..(t + 1) * inter],
                        &mut self.act_sc[t * inter_ng..(t + 1) * inter_ng],
                        &mut self.act_sum[t * inter_ng..(t + 1) * inter_ng],
                    );
                }
            }
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].down_proj,
                g,
                &self.mlp_gate[..g * inter],
                &self.act_q[..g * inter],
                &self.act_sc[..g * inter_ng],
                &self.act_sum[..g * inter_ng],
                &mut self.mlp_down[..g * hs],
            );
            for i in 0..g * hs {
                self.h_buf[i] += self.mlp_down[i];
            }
        }

        // 3. Final RMSNorm (only rows 0..k_keep needed for LM head + Markov head)
        for t in 0..k_keep {
            rmsnorm(
                &self.h_buf[t * hs..(t + 1) * hs],
                &self.norm,
                eps,
                &mut self.n_buf[t * hs..(t + 1) * hs],
            );
        }

        // 4. Base logits via target LM head (batched GEMM across k_keep rows)
        if self.base_logits.len() < k_keep * vocab {
            self.base_logits.resize(k_keep * vocab, 0.0);
        }
        // Target LM head may be Q4/Q3/BF16/F32; quantize activations when using WeightSource.
        if matches!(self.target_head, DSparkTargetHead::WeightSource { .. }) && hs % 32 == 0 {
            for t in 0..k_keep {
                quantize_act_q8_g32(
                    &self.n_buf[t * hs..(t + 1) * hs],
                    &mut self.act_q[t * hs..(t + 1) * hs],
                    &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                    &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                );
            }
        }
        self.target_head.lm_head_gemm(
            &self.pool,
            k_keep,
            &self.n_buf[..k_keep * hs],
            &self.act_q[..k_keep * hs],
            &self.act_sc[..k_keep * hs_ng],
            &self.act_sum[..k_keep * hs_ng],
            &mut self.base_logits[..k_keep * vocab],
        )?;

        // 5. Sequential Markov head + Confidence head for s = 0..k_keep
        let rank = self.cfg.markov_rank;
        let rank_ng = rank / 32;
        let mut prev = anchor_token;
        for s in 0..k_keep {
            self.markov_w1.decode_row_f32(prev as usize, &mut self.e_buf)?;
            let h_s = &self.n_buf[s * hs..(s + 1) * hs];
            let conf_logit = dot_f32(h_s, &self.conf_w[..hs])
                + dot_f32(&self.e_buf, &self.conf_w[hs..hs + rank])
                + self.conf_bias;
            if let Some(cl) = out_conf_logits.as_deref_mut() {
                cl.push(conf_logit);
            }
            out_confidence.push(sigmoid(conf_logit));

            if self.fmt != DSparkQuantFormat::F32 {
                quantize_act_q8_g32(
                    &self.e_buf,
                    &mut self.act_q[..rank],
                    &mut self.act_sc[..rank_ng],
                    &mut self.act_sum[..rank_ng],
                );
            }
            let next = markov_w2_argmax_pool(
                &self.pool,
                &self.markov_w2,
                &self.base_logits[s * vocab..(s + 1) * vocab],
                &self.e_buf,
                &self.act_q[..rank],
                &self.act_sc[..rank_ng],
                &self.act_sum[..rank_ng],
            );
            out_tokens.push(next);
            prev = next;
        }
        Ok(())
    }
}

impl AuxHiddenSink for DSparkCpuDrafter {
    fn prefers_device_buffer(&self) -> bool {
        false
    }

    fn on_aux_chunk(
        &mut self,
        start_pos: usize,
        count: usize,
        chunk: AuxHiddenChunk<'_>,
    ) -> Result<(), String> {
        match chunk {
            AuxHiddenChunk::HostF32(sl) => self.ingest_aux_context(start_pos, count, sl),
            AuxHiddenChunk::DeviceBuffer { .. } => {
                Err("DSparkCpuDrafter requires AuxHiddenChunk::HostF32".into())
            }
        }
    }

    fn rollback(&mut self, pos: usize) {
        DSparkCpuDrafter::rollback(self, pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        for &(name, shape, data) in tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let hbytes = header.as_bytes();
        let mut buf = Vec::with_capacity(8 + hbytes.len() + payload.len());
        buf.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(hbytes);
        buf.extend_from_slice(&payload);
        buf
    }

    fn make_tiny_dspark(neox: bool) -> (DSparkLoader, Vec<f32>, Vec<f32>) {
        let cfg = DSparkConfig {
            architecture: if neox {
                "Qwen3DSparkModel".into()
            } else {
                "Lfm2DSparkDraftModel".into()
            },
            vocab_size: 32,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_is_neox_style: neox,
            block_size: 5,
            mask_token_id: 31,
            target_layer_ids: vec![0, 1],
            num_target_layers: Some(2),
            markov_rank: 32,
            eos_token_ids: vec![0],
        };
        let mut seed = 0xD59A_1234u64;
        let mut nf = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.4
        };
        let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| nf()).collect() };
        let hs = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let rank = cfg.markov_rank;

        let fc = mk(hs * cfg.aux_dim());
        let hidden_norm: Vec<f32> = (0..hs).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect();
        let norm: Vec<f32> = (0..hs).map(|i| 0.9 + (i % 4) as f32 * 0.05).collect();
        let mw1 = mk(vocab * rank);
        let mw2 = mk(vocab * rank);
        let cw = mk(hs + rank);
        let cb = vec![0.15f32];

        let mut layer_vecs: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for l in 0..cfg.num_hidden_layers {
            layer_vecs.push((format!("layers.{l}.input_layernorm.weight"), vec![hs], vec![1.0; hs]));
            layer_vecs.push((format!("layers.{l}.post_attention_layernorm.weight"), vec![hs], vec![1.0; hs]));
            layer_vecs.push((format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, hs], mk(q_dim * hs)));
            layer_vecs.push((format!("layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, hs], mk(kv_dim * hs)));
            layer_vecs.push((format!("layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, hs], mk(kv_dim * hs)));
            layer_vecs.push((format!("layers.{l}.self_attn.o_proj.weight"), vec![hs, q_dim], mk(hs * q_dim)));
            layer_vecs.push((format!("layers.{l}.self_attn.q_norm.weight"), vec![cfg.head_dim], (0..cfg.head_dim).map(|i| 0.8 + i as f32 * 0.05).collect()));
            layer_vecs.push((format!("layers.{l}.self_attn.k_norm.weight"), vec![cfg.head_dim], (0..cfg.head_dim).map(|i| 0.7 + i as f32 * 0.07).collect()));
            layer_vecs.push((format!("layers.{l}.mlp.gate_proj.weight"), vec![inter, hs], mk(inter * hs)));
            layer_vecs.push((format!("layers.{l}.mlp.up_proj.weight"), vec![inter, hs], mk(inter * hs)));
            layer_vecs.push((format!("layers.{l}.mlp.down_proj.weight"), vec![hs, inter], mk(hs * inter)));
        }

        let s_fc = [hs, cfg.aux_dim()];
        let s_hs = [hs];
        let s_mw = [vocab, rank];
        let s_cw = [1, hs + rank];
        let s_cb = [1];
        let mut refs: Vec<(&str, &[usize], &[f32])> = vec![
            ("fc.weight", &s_fc, &fc),
            ("hidden_norm.weight", &s_hs, &hidden_norm),
            ("norm.weight", &s_hs, &norm),
            ("markov_head.markov_w1.weight", &s_mw, &mw1),
            ("markov_head.markov_w2.weight", &s_mw, &mw2),
            ("confidence_head.proj.weight", &s_cw, &cw),
            ("confidence_head.proj.bias", &s_cb, &cb),
        ];
        for (n, s, v) in &layer_vecs {
            refs.push((n.as_str(), s.as_slice(), v.as_slice()));
        }
        let raw = build_synthetic_safetensors(&refs);
        let st = SafetensorsFile::from_bytes(raw).unwrap();
        let loader = DSparkLoader::from_parts(cfg, st).unwrap();
        let embed = mk(vocab * hs);
        let lm_head = mk(vocab * hs);
        (loader, embed, lm_head)
    }

    #[test]
    fn dspark_rollback_reset_chunked_ingest_and_quant_consistency() {
        for neox in [true, false] {
            let (loader, embed, lm_head) = make_tiny_dspark(neox);
            let cfg = loader.cfg().clone();
            let aux_dim = cfg.aux_dim();
            let aux_all: Vec<f32> = (0..12 * aux_dim)
                .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.03)
                .collect();

            let mk_drafter = |fmt: DSparkQuantFormat| {
                DSparkCpuDrafter::from_loader(
                    &loader,
                    DSparkTargetHead::InMemoryF32 {
                        vocab_size: cfg.vocab_size,
                        hidden_size: cfg.hidden_size,
                        embed: embed.clone(),
                        lm_head: lm_head.clone(),
                    },
                    fmt,
                    64,
                    2,
                )
                .unwrap()
            };

            // 1. Chunked ingest (3 + 4 + 5) == single-shot ingest (12) bit-for-bit
            let mut d_one = mk_drafter(DSparkQuantFormat::F32);
            d_one.ingest_aux_context(0, 12, &aux_all).unwrap();
            let r_one = d_one.draft_detailed(3, cfg.block_size).unwrap();

            let mut d_chk = mk_drafter(DSparkQuantFormat::F32);
            d_chk.ingest_aux_context(0, 3, &aux_all[..3 * aux_dim]).unwrap();
            d_chk
                .ingest_aux_context(3, 4, &aux_all[3 * aux_dim..7 * aux_dim])
                .unwrap();
            d_chk
                .ingest_aux_context(7, 5, &aux_all[7 * aux_dim..12 * aux_dim])
                .unwrap();
            let r_chk = d_chk.draft_detailed(3, cfg.block_size).unwrap();
            assert_eq!(r_one.tokens, r_chk.tokens);
            assert_eq!(
                r_one.base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                r_chk.base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // 2. Rollback from 12 -> 7 and re-ingest 7..12 gives identical drafts & logits
            d_chk.rollback(7);
            assert_eq!(d_chk.ctx_len(), 7);
            d_chk
                .ingest_aux_context(7, 5, &aux_all[7 * aux_dim..12 * aux_dim])
                .unwrap();
            let r_rb = d_chk.draft_detailed(3, cfg.block_size).unwrap();
            assert_eq!(r_one.tokens, r_rb.tokens);
            assert_eq!(
                r_one.base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                r_rb.base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // 3. Reset -> re-ingest 0..12 gives identical drafts & logits
            d_chk.reset();
            assert_eq!(d_chk.ctx_len(), 0);
            d_chk.ingest_aux_context(0, 12, &aux_all).unwrap();
            let r_rst = d_chk.draft_detailed(3, cfg.block_size).unwrap();
            assert_eq!(r_one.tokens, r_rst.tokens);
            assert_eq!(
                r_one.base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                r_rst.base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // 4. Q8 and Q4 base logits match F32 with high cosine
            for fmt in [DSparkQuantFormat::Q8G32, DSparkQuantFormat::Q4G32] {
                let mut dq = mk_drafter(fmt);
                dq.ingest_aux_context(0, 12, &aux_all).unwrap();
                let rq = dq.draft_detailed(3, cfg.block_size).unwrap();
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in r_one.base_logits.iter().zip(rq.base_logits.iter()) {
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                }
                let cos = dot / (na * nb).sqrt();
                let min_cos = if fmt == DSparkQuantFormat::Q8G32 { 0.999 } else { 0.96 };
                assert!(cos > min_cos, "neox={neox} fmt={fmt:?} cos={cos:.6}");
            }
        }
    }

    #[test]
    fn hf_f32_lm_head_handles_unaligned_safetensors_bytes() {
        let vocab = 12usize;
        let hs = 16usize;
        let batch = 3usize;
        let weights: Vec<f32> = (0..vocab * hs)
            .map(|i| ((i as f32) * 0.37 - 1.2).sin())
            .collect();
        let x: Vec<f32> = (0..batch * hs)
            .map(|i| ((i as f32) * 0.23 + 0.4).cos())
            .collect();

        // Craft a safetensors buffer whose JSON header length is not a multiple of 4 so the
        // F32 tensor data begins on an unaligned address (addr % 4 != 0).
        let raw_w: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut header_json = format!(
            r#"{{"lm_head.weight":{{"dtype":"F32","shape":[{vocab},{hs}],"data_offsets":[0,{}]}}}}"#,
            raw_w.len()
        );
        // Ensure (8 + header_json.len()) % 4 != 0 by padding spaces inside JSON if needed.
        while (8 + header_json.len()) % 4 == 0 {
            header_json.push(' ');
        }
        let mut buf = Vec::with_capacity(8 + header_json.len() + raw_w.len());
        buf.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_json.as_bytes());
        buf.extend_from_slice(&raw_w);

        let st = SafetensorsFile::from_bytes(buf).unwrap();
        let (_, raw_slice) = st.tensor_bytes_checked("lm_head.weight", &[vocab, hs]).unwrap();
        assert_ne!(
            raw_slice.as_ptr().align_offset(std::mem::align_of::<f32>()),
            0,
            "test fixture must be unaligned mod 4"
        );

        let head = DSparkTargetHead::HfSafetensors {
            embed_file: st,
            embed_name: "lm_head.weight".into(),
            lm_head_file: None,
            lm_head_name: "lm_head.weight".into(),
            vocab_size: vocab,
            hidden_size: hs,
        };

        let mut expected = vec![0.0f32; batch * vocab];
        for t in 0..batch {
            for r in 0..vocab {
                let mut acc = 0.0f32;
                for c in 0..hs {
                    acc += weights[r * hs + c] * x[t * hs + c];
                }
                expected[t * vocab + r] = acc;
            }
        }

        for n_thr in [1usize, 2] {
            let pool = CpuPool::new(n_thr);
            let mut out = vec![0.0f32; batch * vocab];
            head.lm_head_gemm(&pool, batch, &x, &[], &[], &[], &mut out)
                .unwrap();
            for (got, want) in out.iter().zip(expected.iter()) {
                assert!(
                    (got - want).abs() < 1e-5,
                    "unaligned HF F32 mismatch (n_thr={n_thr}): got {got} != want {want}"
                );
            }
        }
    }

    #[test]
    fn dspark_from_loader_rejects_mismatched_target_lm_head_shape() {
        let (loader, embed, lm_head) = make_tiny_dspark(true);
        let cfg = loader.cfg().clone();

        // 1. InMemoryF32 with wrong vocab_size or wrong hidden_size
        let res_bad_vocab = DSparkCpuDrafter::from_loader(
            &loader,
            DSparkTargetHead::InMemoryF32 {
                vocab_size: cfg.vocab_size + 4,
                hidden_size: cfg.hidden_size,
                embed: vec![0.0; (cfg.vocab_size + 4) * cfg.hidden_size],
                lm_head: vec![0.0; (cfg.vocab_size + 4) * cfg.hidden_size],
            },
            DSparkQuantFormat::F32,
            32,
            1,
        );
        assert!(res_bad_vocab.is_err());

        let res_bad_hs = DSparkCpuDrafter::from_loader(
            &loader,
            DSparkTargetHead::InMemoryF32 {
                vocab_size: cfg.vocab_size,
                hidden_size: cfg.hidden_size + 8,
                embed: vec![0.0; cfg.vocab_size * (cfg.hidden_size + 8)],
                lm_head: vec![0.0; cfg.vocab_size * (cfg.hidden_size + 8)],
            },
            DSparkQuantFormat::F32,
            32,
            1,
        );
        assert!(res_bad_hs.is_err());

        // 2. WeightSource (.aegon) with padded vocab_size > drafter vocab_size
        let bad_vocab = cfg.vocab_size + 8;
        let p = std::env::temp_dir().join(format!(
            "aegon_test_dspark_bad_head_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = aegon_core::format::AegonWriter::create(
                &p,
                aegon_core::format::ArchId::GqaDense,
                b"{}",
                b"",
            )
            .unwrap();
            let raw = vec![0u8; bad_vocab * cfg.hidden_size * 4];
            wr.add_tensor(
                "token_embd.weight",
                aegon_core::format::DType::F32,
                &[bad_vocab as u64, cfg.hidden_size as u64],
                &raw,
            )
            .unwrap();
            wr.finish().unwrap();
        }
        let ws = WeightSource::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        let res_ws = DSparkCpuDrafter::from_loader(
            &loader,
            DSparkTargetHead::from_weight_source(ws),
            DSparkQuantFormat::F32,
            32,
            1,
        );
        assert!(res_ws.is_err());

        // 3. HfSafetensors with mismatched shape
        let raw_bad_st = build_synthetic_safetensors(&[(
            "model.embed_tokens.weight",
            &[cfg.vocab_size + 2, cfg.hidden_size],
            &vec![0.0f32; (cfg.vocab_size + 2) * cfg.hidden_size],
        )]);
        let st = SafetensorsFile::from_bytes(raw_bad_st).unwrap();
        let res_hf = DSparkCpuDrafter::from_loader(
            &loader,
            DSparkTargetHead::HfSafetensors {
                embed_file: st,
                embed_name: "model.embed_tokens.weight".into(),
                lm_head_file: None,
                lm_head_name: "model.embed_tokens.weight".into(),
                vocab_size: cfg.vocab_size + 2,
                hidden_size: cfg.hidden_size,
            },
            DSparkQuantFormat::F32,
            32,
            1,
        );
        assert!(res_hf.is_err());

        // Sanity: valid shape succeeds
        let _ok = DSparkCpuDrafter::from_loader(
            &loader,
            DSparkTargetHead::InMemoryF32 {
                vocab_size: cfg.vocab_size,
                hidden_size: cfg.hidden_size,
                embed,
                lm_head,
            },
            DSparkQuantFormat::F32,
            32,
            1,
        )
        .unwrap();
    }
}
