//! Standalone synthetic Vulkan verify kernel benchmark & correctness tool (`vk_verify_bench`).
//!
//! Needs no model files:
//!   1. Runs a **Full-Model Context Stress Suite** on every variant (`dp4a/lane`, `dp4a/b8`, `cur`)
//!      covering everything `Qwen35VulkanSession` does that isolated single-matrix bursts do not:
//!        - aliased input/output buffer (`x_buf == y_buf`) with non-zero `x_vec4_off` & `y_f32_off`,
//!        - non-trivial `y_row_stride > rows` and pre-poisoned guard slots (checked untouched!),
//!        - stale `verify_q8_buf`/`verify_meta_buf` primed by wider/larger `B=16, cols=6144` runs
//!          before interleaved/descending `B = 16, 15, ..., 1`,
//!        - multi-dispatch single command buffer: Q/K/V sharing cached `ensure_verify_quant` without
//!          barriers + chained `GLU -> vk.barrier() -> down` re-quantizing mid-command-buffer,
//!        - both GLU modes (`0 = SiLU`, `1 = GeLU_tanh`), `alpha != 1.0` + fused PLE epilogue,
//!          non-multiple-of-64 `cols` (48 and 65 groups), odd `rows`, and adversarial activations
//!          (exact zeros, `-0.0`, and wide dynamic-range outliers across tokens).
//!   2. Benchmarks LFM3-1.7B Q4_G32 shapes (2048x2048, 512x2048, 6144x2048, GLU 2x6144x2048,
//!      2048x6144, row-chunked lm_head 128000x2048) at B=1..=16 with GPU timestamps and bit-exact
//!      checks vs B=1, plus `VK_KHR_pipeline_executable_properties` and Adreno kgsl telemetry.
//!
//! Flags:
//!   --all-models   Include legacy Qwen3.5 / Gemma 4 Q3_G32 & Q4_G32 shapes
//!   --max-b <N>    Maximum batch size to benchmark (1..=16, default 16)
//!   --iters <N>    Timing iterations per (variant, B) (default 3, or 1 with --quick)
//!   --rest-ms <N>  Cool-down sleep between bursts in ms (default 2500 on kgsl, 0 otherwise)
//!   --quick        Fast smoke run (iters=1, rest=0)
//!   --stats-only   Print pipeline executable statistics and exit

use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{
    dequantize_row_q3_g32_bytes, dequantize_row_q4_g32, f32_to_f16, q3_g32_hi1_offset,
    q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
};
use aegon_vulkan::vk::{
    MatKind, MatSlice, Q4VerifyB16Variant, VerifyCandidatePipelines, VerifyKernel, VkBuf, VkContext,
};
use std::io::Write;
use std::time::{Duration, Instant};

const MAX_B_LIMIT: usize = 16;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (u - 0.5) * 2.0 * scale
    }
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        let mut i = 0;
        while i + 8 <= dst.len() {
            let v = self.next_u64().to_le_bytes();
            dst[i..i + 8].copy_from_slice(&v);
            i += 8;
        }
        while i < dst.len() {
            dst[i] = (self.next_u64() & 0xFF) as u8;
            i += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct ShapeSpec {
    name: &'static str,
    kind: MatKind,
    rows: u32,
    cols: u32,
    glu: bool,
    glu_mode: u32, // 0 = SiLU, 1 = GeLU_tanh
    weight: f64,   // LFM3-1.7B layer occurrences (or relative weight for legacy suite)
    is_lfm3: bool,
}

const LFM3_SHAPES: &[ShapeSpec] = &[
    // LFM3-1.7B Q4_G32 shapes (24 layers: 11 attn + 13 shortconv + 24 FFN + lm_head)
    ShapeSpec { name: "LFM3_2048x2048", kind: MatKind::Q4G32, rows: 2048, cols: 2048, glu: false, glu_mode: 0, weight: 35.0, is_lfm3: true },
    ShapeSpec { name: "LFM3_512x2048",  kind: MatKind::Q4G32, rows: 512,  cols: 2048, glu: false, glu_mode: 0, weight: 22.0, is_lfm3: true },
    ShapeSpec { name: "LFM3_6144x2048", kind: MatKind::Q4G32, rows: 6144, cols: 2048, glu: false, glu_mode: 0, weight: 13.0, is_lfm3: true },
    ShapeSpec { name: "LFM3_glu_6144x2048", kind: MatKind::Q4G32, rows: 6144, cols: 2048, glu: true, glu_mode: 0, weight: 24.0, is_lfm3: true },
    ShapeSpec { name: "LFM3_2048x6144", kind: MatKind::Q4G32, rows: 2048, cols: 6144, glu: false, glu_mode: 0, weight: 24.0, is_lfm3: true },
    ShapeSpec { name: "LFM3_lm_head",   kind: MatKind::Q4G32, rows: 128000, cols: 2048, glu: false, glu_mode: 0, weight: 1.0, is_lfm3: true },
];

const LEGACY_SHAPES: &[ShapeSpec] = &[
    ShapeSpec { name: "Q3_Q2B_ffn_gu", kind: MatKind::Q3G32, rows: 6144, cols: 2048, glu: true,  glu_mode: 0, weight: 24.0, is_lfm3: false },
    ShapeSpec { name: "Q3_Q2B_ffn_dn", kind: MatKind::Q3G32, rows: 2048, cols: 6144, glu: false, glu_mode: 0, weight: 24.0, is_lfm3: false },
    ShapeSpec { name: "Q4_E2B_ffn_gu", kind: MatKind::Q4G32, rows: 6144, cols: 1536, glu: true,  glu_mode: 1, weight: 12.0, is_lfm3: false },
    ShapeSpec { name: "Q4_E4B_ffn_gu", kind: MatKind::Q4G32, rows: 10240, cols: 2560, glu: true, glu_mode: 1, weight: 12.0, is_lfm3: false },
    ShapeSpec { name: "Q4_E4B_ffn_dn", kind: MatKind::Q4G32, rows: 2560, cols: 10240, glu: false, glu_mode: 0, weight: 12.0, is_lfm3: false },
];

fn read_kgsl_clk() -> String {
    let max_clk = std::fs::read_to_string("/sys/class/kgsl/kgsl-3d0/max_gpuclk")
        .ok()
        .map(|s| s.trim().to_string());
    let cur_clk = std::fs::read_to_string("/sys/class/kgsl/kgsl-3d0/gpuclk")
        .ok()
        .map(|s| s.trim().to_string());
    match (max_clk, cur_clk) {
        (Some(m), Some(c)) => format!("max_gpuclk={m} gpuclk={c}"),
        (Some(m), None) => format!("max_gpuclk={m}"),
        _ => "max_gpuclk=N/A".into(),
    }
}

fn fill_synthetic_mat(rng: &mut Rng, kind: MatKind, rows: usize, cols: usize, slab: &mut Vec<u8>) -> MatSlice {
    let aligned = align_up(slab.len() as u64, DATA_ALIGN) as usize;
    slab.resize(aligned, 0);
    let start = slab.len();
    let n_groups = cols / 32;
    match kind {
        MatKind::Q3G32 => {
            let sz = q3_g32_total_bytes(rows, cols);
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            slab.resize(start + sz, 0);
            let lo2_len = rows * (cols / 4);
            let hi1_len = rows * (cols / 8);
            rng.fill_bytes(&mut slab[start..start + lo2_len]);
            rng.fill_bytes(&mut slab[start + hi1_off..start + hi1_off + hi1_len]);
            for i in 0..(rows * n_groups) {
                let sc = 0.008 + rng.f32(0.025).abs();
                let h = f32_to_f16(sc).to_le_bytes();
                slab[start + sc_off + i * 2] = h[0];
                slab[start + sc_off + i * 2 + 1] = h[1];
            }
            MatSlice {
                kind: MatKind::Q3G32,
                qs_word_off: (start / 4) as u32,
                hi1_word_off: ((start + hi1_off) / 4) as u32,
                sc_word_off: ((start + sc_off) / 4) as u32,
                rows: rows as u32,
                cols: cols as u32,
                had_log2: 0,
            }
        }
        MatKind::Q4G32 => {
            let sz = q4_g32_total_bytes(rows, cols);
            let sc_off = q4_g32_scales_offset(rows, cols);
            slab.resize(start + sz, 0);
            let qs_len = rows * (cols / 2);
            rng.fill_bytes(&mut slab[start..start + qs_len]);
            for i in 0..(rows * n_groups) {
                let sc = 0.004 + rng.f32(0.015).abs();
                let h = f32_to_f16(sc).to_le_bytes();
                slab[start + sc_off + i * 2] = h[0];
                slab[start + sc_off + i * 2 + 1] = h[1];
            }
            MatSlice {
                kind: MatKind::Q4G32,
                qs_word_off: (start / 4) as u32,
                hi1_word_off: 0,
                sc_word_off: ((start + sc_off) / 4) as u32,
                rows: rows as u32,
                cols: cols as u32,
                had_log2: 0,
            }
        }
        _ => unreachable!(),
    }
}

struct ChunkMat {
    row_start: u32,
    slab: VkBuf,
    m1: MatSlice,
    m2: Option<MatSlice>,
    host_slab: Option<Vec<u8>>,
}

fn build_chunked_shape(
    vk: &VkContext,
    rng: &mut Rng,
    shape: &ShapeSpec,
) -> Result<Vec<ChunkMat>, String> {
    let rows = shape.rows as usize;
    let cols = shape.cols as usize;
    let max_slab_bytes = (112usize * 1024 * 1024).min(vk.max_storage_buffer_range as usize);
    let bytes_per_row = match shape.kind {
        MatKind::Q4G32 => cols / 2 + (cols / 32) * 2,
        MatKind::Q3G32 => cols / 4 + cols / 8 + (cols / 32) * 2,
        _ => unreachable!(),
    } * if shape.glu { 2 } else { 1 };
    let max_rows_per_chunk = ((max_slab_bytes - 4096) / bytes_per_row.max(1)).max(32) & !31usize;

    let mut chunks = Vec::new();
    let mut r0 = 0usize;
    while r0 < rows {
        let rc = (rows - r0).min(max_rows_per_chunk);
        let mut slab_bytes = Vec::new();
        let m1 = fill_synthetic_mat(rng, shape.kind, rc, cols, &mut slab_bytes);
        let m2 = if shape.glu {
            Some(fill_synthetic_mat(rng, shape.kind, rc, cols, &mut slab_bytes))
        } else {
            None
        };
        let slab_aligned = align_up(slab_bytes.len() as u64, 256) as usize;
        slab_bytes.resize(slab_aligned, 0);
        let slab = vk.upload_device_buffer(&slab_bytes)?;
        let keep_host = r0 == 0;
        chunks.push(ChunkMat {
            row_start: r0 as u32,
            slab,
            m1,
            m2,
            host_slab: if keep_host { Some(slab_bytes) } else { None },
        });
        r0 += rc;
    }
    Ok(chunks)
}

fn cpu_dequant_row(slab: &[u8], mat: &MatSlice, r: usize, dst: &mut [f32]) {
    let cols = mat.cols as usize;
    let n_groups = cols / 32;
    let qs_base = (mat.qs_word_off as usize) * 4;
    let sc_base = (mat.sc_word_off as usize) * 4;
    let sc_slice = &slab[sc_base + r * n_groups * 2..sc_base + (r + 1) * n_groups * 2];
    match mat.kind {
        MatKind::Q3G32 => {
            let hi1_base = (mat.hi1_word_off as usize) * 4;
            let lo2 = &slab[qs_base + r * (cols / 4)..qs_base + (r + 1) * (cols / 4)];
            let hi1 = &slab[hi1_base + r * (cols / 8)..hi1_base + (r + 1) * (cols / 8)];
            dequantize_row_q3_g32_bytes(lo2, hi1, sc_slice, dst);
        }
        MatKind::Q4G32 => {
            let qs = &slab[qs_base + r * (cols / 2)..qs_base + (r + 1) * (cols / 2)];
            dequantize_row_q4_g32(qs, sc_slice, dst);
        }
        _ => unreachable!(),
    }
}

fn apply_glu_f32(g: f32, u: f32, mode: u32) -> f32 {
    if mode == 0 {
        (g / (1.0 + (-g.clamp(-20.0, 20.0)).exp())) * u
    } else {
        let c = 0.7978845608f32 * (g + 0.044715f32 * g * g * g);
        (0.5 * g * (1.0 + c.clamp(-10.0, 10.0).tanh())) * u
    }
}

fn cpu_ref_rows(
    slab: &[u8],
    m1: &MatSlice,
    m2: Option<&MatSlice>,
    x: &[f32],
    batch: usize,
    check_rows: usize,
    glu_mode: u32,
) -> Vec<f32> {
    let cols = m1.cols as usize;
    let mut out = vec![0.0f32; batch * check_rows];
    let mut w1 = vec![0.0f32; cols];
    let mut w2 = if m2.is_some() { vec![0.0f32; cols] } else { Vec::new() };
    for r in 0..check_rows {
        cpu_dequant_row(slab, m1, r, &mut w1);
        if let Some(up) = m2 {
            cpu_dequant_row(slab, up, r, &mut w2);
            for t in 0..batch {
                let xt = &x[t * cols..(t + 1) * cols];
                let mut sg = 0.0f64;
                let mut su = 0.0f64;
                for c in 0..cols {
                    sg += (w1[c] as f64) * (xt[c] as f64);
                    su += (w2[c] as f64) * (xt[c] as f64);
                }
                out[t * check_rows + r] = apply_glu_f32(sg as f32, su as f32, glu_mode);
            }
        } else {
            for t in 0..batch {
                let xt = &x[t * cols..(t + 1) * cols];
                let mut s = 0.0f64;
                for c in 0..cols {
                    s += (w1[c] as f64) * (xt[c] as f64);
                }
                out[t * check_rows + r] = s as f32;
            }
        }
    }
    out
}

fn read_f32(buf: &VkBuf, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(buf.mapped as *const f32, n) }.to_vec()
}

fn rel_err_strided(reference: &[f32], got: &[f32], batch: usize, check_rows: usize, row_stride: usize) -> f32 {
    let peak = reference.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
    let mut worst = 0.0f32;
    for t in 0..batch {
        for r in 0..check_rows {
            let a = reference[t * check_rows + r];
            let b = got[t * row_stride + r];
            let d = if b.is_finite() { (a - b).abs() } else { f32::INFINITY };
            if d > worst {
                worst = d;
            }
        }
    }
    worst / peak
}

fn diff_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[derive(Clone, Copy)]
struct BenchVariant {
    label: &'static str,
    cand_idx: usize,
    b16: Q4VerifyB16Variant,
}

fn run_chunked(
    vk: &VkContext,
    cand: &VerifyCandidatePipelines,
    b16: Q4VerifyB16Variant,
    chunks: &[ChunkMat],
    x_buf: &VkBuf,
    y_buf: &VkBuf,
    x_vec4_off: u32,
    y_f32_off: u32,
    batch: u32,
    y_stride: u32,
    glu_mode: u32,
) -> Result<(), String> {
    for ch in chunks {
        if let Some(up) = ch.m2.as_ref() {
            vk.dispatch_verify_glu_with_b16(
                cand.kind,
                b16,
                &cand.q4_glu,
                &cand.q3_glu,
                &ch.slab,
                &ch.m1,
                up,
                x_buf,
                y_buf,
                x_vec4_off,
                y_f32_off + ch.row_start,
                batch,
                y_stride,
                glu_mode,
            )?;
        } else {
            vk.dispatch_verify_mat_with_b16(
                cand.kind,
                b16,
                &cand.q4_gemm,
                &cand.q3_gemm,
                &ch.slab,
                &ch.m1,
                None,
                x_buf,
                y_buf,
                x_vec4_off,
                y_f32_off + ch.row_start,
                batch,
                y_stride,
                1.0,
                0,
                0,
            )?;
        }
    }
    Ok(())
}

/// Time `iters` dispatches of `(variant, batch)` using GPU timestamps (fallback to wall clock if unavailable).
fn time_variant_ms(
    vk: &VkContext,
    cand: &VerifyCandidatePipelines,
    b16: Q4VerifyB16Variant,
    chunks: &[ChunkMat],
    x_buf: &VkBuf,
    y_buf: &VkBuf,
    batch: u32,
    y_stride: u32,
    glu_mode: u32,
    iters: usize,
) -> Result<f64, String> {
    vk.begin_batch()?;
    run_chunked(vk, cand, b16, chunks, x_buf, y_buf, 0, 0, batch, y_stride, glu_mode)?;
    vk.submit_and_wait()?;

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        vk.begin_batch()?;
        vk.prof_begin();
        run_chunked(vk, cand, b16, chunks, x_buf, y_buf, 0, 0, batch, y_stride, glu_mode)?;
        vk.prof_mark("k");
        vk.submit_and_wait()?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ms = vk
            .prof_collect_ms()
            .and_then(|(_, v)| v.first().map(|(_, t)| *t))
            .unwrap_or(wall_ms);
        samples.push(ms);
    }
    Ok(median(samples))
}

fn fill_adversarial_activations(rng: &mut Rng, dst: &mut [f32], batch: usize, cols: usize) {
    for t in 0..batch {
        // Vary magnitude dramatically across tokens so every token has a distinct Q8 scale.
        let tok_scale = match t % 5 {
            0 => 0.05f32,
            1 => 1.5f32,
            2 => 18.0f32,
            3 => 0.35f32,
            _ => 6.0f32,
        };
        for c in 0..cols {
            let idx = t * cols + c;
            let v = match (t * 17 + c) % 37 {
                0 => 0.0f32,
                1 => -0.0f32,
                2 => rng.f32(tok_scale * 4.0),
                _ => rng.f32(tok_scale),
            };
            dst[idx] = v;
        }
    }
}

/// Closes the synthetic-vs-full-model verification gap without needing any model file.
///
/// Exercises every pattern `Qwen35VulkanSession` uses inside a single command buffer:
///   1. Single aliased `act_buf` (`x_buf == y_buf`) with non-zero `x_vec4_off` & `y_f32_off`.
///   2. Non-trivial `y_row_stride > rows` with pre-poisoned `NaN` / sentinel guard regions
///      (every untouched guard element is verified bit-identical after dispatch!).
///   3. Stale `verify_q8_buf`/`verify_meta_buf` primed by a wider/larger `B=16, cols=6144`
///      dispatch before testing descending/interleaved `B = 16, 15, ..., 1`.
///   4. Multi-dispatch single command buffer:
///        - Q, K, V back-to-back sharing cached `ensure_verify_quant` (no intervening barrier),
///        - Chained `GLU (mode=0 SiLU & mode=1 GeLU) -> vk.barrier() -> down` re-quantizing
///          mid-command-buffer from a new offset and width,
///        - Odd rows (`37`, `67`), non-multiple-of-64 `cols` (`2080` = 65 groups, `1536` = 48),
///          `alpha != 1.0` + fused PLE epilogue (`ple_off != 0`), and adversarial activations.
///
/// Returns total bit mismatches + guard corruptions across all checked variants (must be 0).
fn run_full_model_context_checks(
    vk: &VkContext,
    cands: &[VerifyCandidatePipelines],
    variants: &[BenchVariant],
    max_b: usize,
) -> usize {
    println!("\n=== Full-Model Context Exactness Checks (aliased act_buf, offsets, strides, poison, chained barriers, B=1..={max_b}) ===");
    let _ = std::io::stdout().flush();

    let mut rng = Rng(0xC0DE_5AFE_1234_9876);
    let mut slab_bytes = Vec::new();

    // Shapes matching LFM3-1.7B + odd/non-64-group edge cases
    let m_q = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 2048, 2048, &mut slab_bytes);
    let m_k = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 512, 2048, &mut slab_bytes);
    let m_v = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 512, 2048, &mut slab_bytes);
    let m_g = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 6144, 2048, &mut slab_bytes);
    let m_u = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 6144, 2048, &mut slab_bytes);
    let m_dn = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 2048, 6144, &mut slab_bytes);
    // Odd rows + non-multiple-of-64 groups (65 groups = 2080 cols, 48 groups = 1536 cols) + GeLU GLU + PLE
    let m_odd_g = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 67, 2080, &mut slab_bytes);
    let m_odd_u = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 67, 2080, &mut slab_bytes);
    let m_ple = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 37, 1536, &mut slab_bytes);
    // Wide primer matrix to dirty `verify_q8_buf` / `verify_meta_buf` with B=max_b, cols=6144
    let m_prime = fill_synthetic_mat(&mut rng, MatKind::Q4G32, 32, 6144, &mut slab_bytes);

    let slab_aligned = align_up(slab_bytes.len() as u64, 256) as usize;
    slab_bytes.resize(slab_aligned, 0);
    let slab = vk.upload_device_buffer(&slab_bytes).expect("upload context slab");

    // Layout inside ONE single aliased `act_buf` (non-zero offsets + padded strides + guard bands!)
    let align16 = |x: usize| (x + 15) & !15;
    let guard = 64usize; // poisoned guard floats between every region
    let mut cur = guard; // start with a leading guard band so EVERY offset is non-zero!
    let off_prime_x = cur; cur = align16(cur + max_b * 6144 + guard);
    let off_prime_y = cur; cur = align16(cur + max_b * 32 + guard);
    let off_x2048 = cur;   cur = align16(cur + max_b * 2048 + guard);
    let q_stride = 2048 + 37; // non-trivial y_row_stride != rows!
    let k_stride = 512 + 29;
    let v_stride = 512 + 19;
    let off_q = cur;       cur = align16(cur + max_b * q_stride + guard);
    let off_k = cur;       cur = align16(cur + max_b * k_stride + guard);
    let off_v = cur;       cur = align16(cur + max_b * v_stride + guard);
    let off_mid = cur;     cur = align16(cur + max_b * 6144 + guard); // packed for chained ffn_down input
    let dn_stride = 2048 + 43;
    let off_dn = cur;      cur = align16(cur + max_b * dn_stride + guard);
    let off_x2080 = cur;   cur = align16(cur + max_b * 2080 + guard);
    let odd_stride = 67 + 23;
    let off_odd = cur;     cur = align16(cur + max_b * odd_stride + guard);
    let off_x1536 = cur;   cur = align16(cur + max_b * 1536 + guard);
    let ple_stride = 37 + 15;
    let off_ple_in = cur;  cur = align16(cur + max_b * ple_stride + guard);
    let off_ple_out = cur; cur = align16(cur + max_b * ple_stride + guard);
    let total_f32 = cur;

    // Build initial poisoned host template (NaN/sentinel everywhere except input regions)
    let poison_f32 = f32::from_bits(0x7FC0_A55A);
    let mut init_act = vec![poison_f32; total_f32];
    fill_adversarial_activations(&mut rng, &mut init_act[off_prime_x..off_prime_x + max_b * 6144], max_b, 6144);
    fill_adversarial_activations(&mut rng, &mut init_act[off_x2048..off_x2048 + max_b * 2048], max_b, 2048);
    fill_adversarial_activations(&mut rng, &mut init_act[off_x2080..off_x2080 + max_b * 2080], max_b, 2080);
    fill_adversarial_activations(&mut rng, &mut init_act[off_x1536..off_x1536 + max_b * 1536], max_b, 1536);
    for t in 0..max_b {
        for r in 0..37 {
            init_act[off_ple_in + t * ple_stride + r] = rng.f32(1.5);
        }
    }

    let act_buf = vk.alloc_buffer(total_f32 * 4, vk.is_uma).expect("alloc aliased act_buf");
    let stage_buf = if vk.is_uma {
        None
    } else {
        Some(vk.alloc_buffer(total_f32 * 4, true).expect("alloc context stage_buf"))
    };

    let upload_init = |vk: &VkContext| {
        if let Some(st) = stage_buf.as_ref() {
            unsafe {
                std::ptr::copy_nonoverlapping(init_act.as_ptr(), st.mapped as *mut f32, total_f32);
            }
            vk.begin_batch().unwrap();
            vk.cmd_copy(st, 0, &act_buf, 0, total_f32 * 4);
            vk.submit_and_wait().unwrap();
        } else {
            unsafe {
                std::ptr::copy_nonoverlapping(init_act.as_ptr(), act_buf.mapped as *mut f32, total_f32);
            }
        }
    };
    let read_act = |vk: &VkContext| -> Vec<f32> {
        if let Some(st) = stage_buf.as_ref() {
            vk.begin_batch().unwrap();
            vk.cmd_copy(&act_buf, 0, st, 0, total_f32 * 4);
            vk.submit_and_wait().unwrap();
            read_f32(st, total_f32)
        } else {
            read_f32(&act_buf, total_f32)
        }
    };

    // Helper: record the full multi-dispatch graph in ONE command buffer for batch `b` (or token `t_only` at B=1).
    let run_graph = |vk: &VkContext,
                     cand: &VerifyCandidatePipelines,
                     b16: Q4VerifyB16Variant,
                     b: usize,
                     t_single: Option<usize>|
     -> Result<(), String> {
        let t0 = t_single.unwrap_or(0);
        let b_u = if t_single.is_some() { 1u32 } else { b as u32 };
        let q4_g = &cand.q4_gemm;
        let q3_g = &cand.q3_gemm;
        let q4_u = &cand.q4_glu;
        let q3_u = &cand.q3_glu;

        vk.begin_batch()?;
        // Step 0: Prime verify_q8_buf/verify_meta_buf with full max_b x 6144 so stale data sits past B!
        if t_single.is_none() {
            vk.dispatch_verify_mat_with_b16(
                cand.kind, b16, q4_g, q3_g, &slab, &m_prime, None, &act_buf, &act_buf,
                (off_prime_x / 4) as u32, off_prime_y as u32, max_b as u32, 32, 1.0, 0, 0,
            )?;
            vk.barrier();
        }
        // Step 1: Q, K, V back-to-back sharing ONE ensure_verify_quant call (no barrier between them!),
        //         reading from aliased act_buf[off_x2048] and writing to strided non-zero offsets!
        let x2048_v4 = ((off_x2048 + t0 * 2048) / 4) as u32;
        vk.dispatch_verify_mat_with_b16(
            cand.kind, b16, q4_g, q3_g, &slab, &m_q, None, &act_buf, &act_buf,
            x2048_v4, (off_q + t0 * q_stride) as u32, b_u, q_stride as u32, 1.0, 0, 0,
        )?;
        vk.dispatch_verify_mat_with_b16(
            cand.kind, b16, q4_g, q3_g, &slab, &m_k, None, &act_buf, &act_buf,
            x2048_v4, (off_k + t0 * k_stride) as u32, b_u, k_stride as u32, 1.0, 0, 0,
        )?;
        vk.dispatch_verify_mat_with_b16(
            cand.kind, b16, q4_g, q3_g, &slab, &m_v, None, &act_buf, &act_buf,
            x2048_v4, (off_v + t0 * v_stride) as u32, b_u, v_stride as u32, 1.0, 0, 0,
        )?;
        // Step 2: FFN GLU (SiLU, mode=0) reusing the SAME quantized x2048 -> barrier -> FFN down (6144 cols)
        //         consuming GLU output directly inside the same command buffer!
        vk.dispatch_verify_glu_with_b16(
            cand.kind, b16, q4_u, q3_u, &slab, &m_g, &m_u, &act_buf, &act_buf,
            x2048_v4, (off_mid + t0 * 6144) as u32, b_u, 6144, 0,
        )?;
        vk.barrier();
        vk.dispatch_verify_mat_with_b16(
            cand.kind, b16, q4_g, q3_g, &slab, &m_dn, None, &act_buf, &act_buf,
            ((off_mid + t0 * 6144) / 4) as u32, (off_dn + t0 * dn_stride) as u32, b_u, dn_stride as u32, 1.0, 0, 0,
        )?;
        vk.barrier();
        // Step 3: Odd rows (67) + 65 groups (2080 cols) + GeLU GLU (mode=1) + strided non-zero offset
        vk.dispatch_verify_glu_with_b16(
            cand.kind, b16, q4_u, q3_u, &slab, &m_odd_g, &m_odd_u, &act_buf, &act_buf,
            ((off_x2080 + t0 * 2080) / 4) as u32, (off_odd + t0 * odd_stride) as u32, b_u, odd_stride as u32, 1,
        )?;
        // Step 4: Odd rows (37) + 48 groups (<64, 1536 cols) + alpha=0.03125 + fused PLE epilogue (ple_off != 0)
        vk.dispatch_verify_mat_with_b16(
            cand.kind, b16, q4_g, q3_g, &slab, &m_ple, None, &act_buf, &act_buf,
            ((off_x1536 + t0 * 1536) / 4) as u32, (off_ple_out + t0 * ple_stride) as u32, b_u, ple_stride as u32,
            0.03125, (off_ple_in + t0 * ple_stride) as u32, ple_stride as u32,
        )?;
        vk.submit_and_wait()
    };

    // Build exact B=1 reference image per candidate (`dp4a` and `cur`) by running t=0..max_b one token at a time.
    let mut b1_refs: Vec<Vec<f32>> = Vec::with_capacity(cands.len());
    for cand in cands {
        upload_init(vk);
        for t in 0..max_b {
            run_graph(vk, cand, Q4VerifyB16Variant::B8, 1, Some(t)).expect("context B=1 ref");
        }
        b1_refs.push(read_act(vk));
    }

    // Regions to compare (offset, rows, stride, name)
    let regions: &[(usize, usize, usize, &str)] = &[
        (off_q, 2048, q_stride, "q(2048x2048,strided)"),
        (off_k, 512, k_stride, "k(512x2048,shared_quant)"),
        (off_v, 512, v_stride, "v(512x2048,shared_quant)"),
        (off_mid, 6144, 6144, "glu_silu(6144x2048)"),
        (off_dn, 2048, dn_stride, "chained_down(2048x6144)"),
        (off_odd, 67, odd_stride, "glu_gelu_odd(67x2080)"),
        (off_ple_out, 37, ple_stride, "ple_alpha(37x1536)"),
    ];

    // Descending/interleaved B order (large first!) to catch stale-scratch or padding leakage.
    let mut b_order: Vec<usize> = Vec::with_capacity(max_b);
    let (mut lo, mut hi) = (1usize, max_b);
    while lo <= hi {
        b_order.push(hi);
        if hi > lo {
            b_order.push(lo);
        }
        lo += 1;
        hi = hi.saturating_sub(1);
    }

    let mut total_errors = 0usize;
    for var in variants {
        let cand = &cands[var.cand_idx];
        let ref_act = &b1_refs[var.cand_idx];
        let mut var_bit_errs = 0usize;
        let mut var_guard_errs = 0usize;
        let mut first_fail: Option<String> = None;

        for &b in &b_order {
            upload_init(vk);
            run_graph(vk, cand, var.b16, b, None).expect("context graph dispatch");
            let got = read_act(vk);

            // Track which indices are legitimately written at this `b`
            let mut valid_mask = vec![false; total_f32];
            for i in off_prime_y..off_prime_y + max_b * 32 {
                valid_mask[i] = true;
            }
            for &(off, rows, stride, rname) in regions {
                for t in 0..b {
                    let base = off + t * stride;
                    for r in 0..rows {
                        let idx = base + r;
                        valid_mask[idx] = true;
                        if got[idx].to_bits() != ref_act[idx].to_bits() {
                            var_bit_errs += 1;
                            if first_fail.is_none() {
                                first_fail = Some(format!(
                                    "{} B={b} {rname} t={t} r={r}: got 0x{:08x} ({}) vs ref 0x{:08x} ({})",
                                    var.label,
                                    got[idx].to_bits(),
                                    got[idx],
                                    ref_act[idx].to_bits(),
                                    ref_act[idx]
                                ));
                            }
                        }
                    }
                }
            }
            // Verify EVERY guard / padding / out-of-batch element still matches `init_act` bit-for-bit!
            for idx in 0..total_f32 {
                if !valid_mask[idx] && got[idx].to_bits() != init_act[idx].to_bits() {
                    var_guard_errs += 1;
                    if first_fail.is_none() {
                        first_fail = Some(format!(
                            "{} B={b} GUARD CORRUPTION at f32[{idx}]: got 0x{:08x} vs init 0x{:08x}",
                            var.label,
                            got[idx].to_bits(),
                            init_act[idx].to_bits()
                        ));
                    }
                }
            }
        }

        if var_bit_errs == 0 && var_guard_errs == 0 {
            println!(
                "  {:<10} | PASS (0 bit diffs, 0 guard corruptions across B=1..={max_b}, 7 chained ops)",
                var.label
            );
        } else {
            println!(
                "  {:<10} | FAIL (bit_diffs={var_bit_errs}, guard_corruptions={var_guard_errs}) -> {}",
                var.label,
                first_fail.unwrap_or_default()
            );
            total_errors += var_bit_errs + var_guard_errs;
        }
        let _ = std::io::stdout().flush();
    }

    vk.free_buffer(slab);
    vk.free_buffer(act_buf);
    if let Some(st) = stage_buf {
        vk.free_buffer(st);
    }
    total_errors
}

fn print_pipeline_stats(vk: &VkContext, cands: &[VerifyCandidatePipelines]) {
    println!("\n=== VK_KHR_pipeline_executable_properties ===");
    if !vk.has_pipe_exec_props {
        println!("Driver does not offer VK_KHR_pipeline_executable_properties.");
        return;
    }
    for c in cands {
        println!("  [{}]", c.kind.name());
        for (label, arr) in [("Q4_plain", &c.q4_gemm), ("Q4_glu  ", &c.q4_glu)] {
            for (b_idx, b_label) in [(1usize, "B=1"), (4, "B=4")] {
                if let Ok(reps) = vk.pipeline_stats(&arr[b_idx]) {
                    for rep in &reps {
                        let kv: Vec<String> = rep.stats.iter().map(|s| format!("{}={}", s.name, s.value)).collect();
                        println!("    {label} {b_label} (sg={}): {}", rep.subgroup_size, kv.join(", "));
                    }
                }
            }
        }
    }
    if vk.has_dp4a {
        for &v in Q4VerifyB16Variant::ALL {
            println!("  [dp4a/{}]", v.name());
            let batches: &[u32] = match v {
                Q4VerifyB16Variant::B8 => &[8],
                Q4VerifyB16Variant::Lane => &[8, 12, 16],
            };
            for &(glu, label) in &[(false, "Q4_plain"), (true, "Q4_glu  ")] {
                for &b in batches {
                    if let Ok(reps) = vk.q4_b16_pipeline_stats(v, glu, b) {
                        for rep in &reps {
                            let kv: Vec<String> = rep.stats.iter().map(|s| format!("{}={}", s.name, s.value)).collect();
                            println!("    {label} B={b:<2} (sg={}): {}", rep.subgroup_size, kv.join(", "));
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let stats_only = args.iter().any(|a| a == "--stats-only");
    let quick = args.iter().any(|a| a == "--quick");
    let all_models = args.iter().any(|a| a == "--all-models");
    let has_kgsl = std::path::Path::new("/sys/class/kgsl/kgsl-3d0/max_gpuclk").exists();
    let default_rest_ms: u64 = if has_kgsl && !quick { 2500 } else { 0 };
    let rest_ms: u64 = args
        .windows(2)
        .find(|w| w[0] == "--rest-ms")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default_rest_ms);
    let iters: usize = args
        .windows(2)
        .find(|w| w[0] == "--iters")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if quick { 1 } else { 3 });
    let max_b: usize = args
        .windows(2)
        .find(|w| w[0] == "--max-b")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(MAX_B_LIMIT)
        .clamp(1, MAX_B_LIMIT);

    let t_start = Instant::now();
    let vk = VkContext::new_for_bench().expect("VkContext::new_for_bench");
    println!(
        "vk_verify_bench | device=\"{}\" uma={} f16={} dp4a={} pipe_stats={} timestamps={} max_b={} rest_ms={} iters={} | {}",
        vk.device_name,
        vk.is_uma,
        vk.has_f16,
        vk.has_dp4a,
        vk.has_pipe_exec_props,
        vk.is_profiling(),
        max_b,
        rest_ms,
        iters,
        read_kgsl_clk()
    );

    let mut cands: Vec<VerifyCandidatePipelines> = Vec::new();
    for &k in VerifyKernel::ALL {
        match vk.build_verify_candidate(k, true) {
            Ok(c) => cands.push(c),
            Err(e) => println!("  skipping candidate {}: {e}", k.name()),
        }
    }
    print_pipeline_stats(&vk, &cands);
    if stats_only {
        for c in cands {
            vk.destroy_verify_candidate(c);
        }
        return;
    }

    let cur_idx = cands
        .iter()
        .position(|c| c.kind == VerifyKernel::Cur)
        .expect("cur candidate must be present");
    let dp4a_idx = cands.iter().position(|c| c.kind == VerifyKernel::Dp4a);

    let mut variants: Vec<BenchVariant> = Vec::new();
    if let Some(di) = dp4a_idx {
        variants.push(BenchVariant { label: "dp4a/lane", cand_idx: di, b16: Q4VerifyB16Variant::Lane });
        variants.push(BenchVariant { label: "dp4a/b8",   cand_idx: di, b16: Q4VerifyB16Variant::B8 });
    }
    variants.push(BenchVariant { label: "cur", cand_idx: cur_idx, b16: Q4VerifyB16Variant::B8 });

    let ctx_errors = run_full_model_context_checks(&vk, &cands, &variants, max_b);

    let mut shapes: Vec<ShapeSpec> = LFM3_SHAPES.to_vec();
    if all_models {
        shapes.extend_from_slice(LEGACY_SHAPES);
    }

    let n_vars = variants.len();
    let mut lfm3_sum_ms = vec![[0.0f64; MAX_B_LIMIT]; n_vars];
    let mut total_bad_bits = vec![0usize; n_vars];
    let mut worst_cpu_err = vec![0.0f32; n_vars];
    let mut rng = Rng(0xA360_7F4A_7C15_9E37);

    println!("\n=== Interleaved Burst Benchmarks (B=1..={max_b}, GPU timestamps, ms) ===");
    for (s_idx, shape) in shapes.iter().enumerate() {
        if rest_ms > 0 && s_idx > 0 {
            std::thread::sleep(Duration::from_millis(rest_ms));
        }

        let rows = shape.rows as usize;
        let cols = shape.cols as usize;
        let chunks = build_chunked_shape(&vk, &mut rng, shape).expect("build_chunked_shape");

        let x_data: Vec<f32> = (0..(max_b * cols)).map(|_| rng.f32(1.5)).collect();
        let x_bytes = unsafe {
            std::slice::from_raw_parts(x_data.as_ptr() as *const u8, x_data.len() * 4)
        };
        let x_buf = vk.upload_device_buffer(x_bytes).expect("upload x");
        let y_bytes = max_b * rows * 4;
        let y_buf = vk.alloc_buffer(y_bytes, vk.is_uma).expect("alloc y");
        let y_stage = if vk.is_uma {
            None
        } else {
            Some(vk.alloc_buffer(y_bytes, true).expect("alloc y_stage"))
        };
        let read_y = |n_elems: usize| -> Vec<f32> {
            if let Some(st) = y_stage.as_ref() {
                vk.begin_batch().unwrap();
                vk.cmd_copy(&y_buf, 0, st, 0, n_elems * 4);
                vk.submit_and_wait().unwrap();
                read_f32(st, n_elems)
            } else {
                read_f32(&y_buf, n_elems)
            }
        };

        let check_rows = rows.min(256);
        let cpu_check_b = max_b.min(2);
        let y_cpu = cpu_ref_rows(
            chunks[0].host_slab.as_deref().unwrap(),
            &chunks[0].m1,
            chunks[0].m2.as_ref(),
            &x_data,
            cpu_check_b,
            check_rows,
            shape.glu_mode,
        );

        let clk_pre = read_kgsl_clk();
        println!(
            "\n-- Burst {:02}: {} ({}x{}, {}, chunks={}) | pre: {} --",
            s_idx + 1,
            shape.name,
            shape.rows,
            shape.cols,
            if shape.glu { if shape.glu_mode == 0 { "SiLU-GLU" } else { "GeLU-GLU" } } else { "plain" },
            chunks.len(),
            clk_pre
        );

        let mut b1_refs: Vec<Vec<f32>> = Vec::with_capacity(cands.len());
        for cand in &cands {
            let mut ref_buf = vec![0.0f32; max_b * rows];
            for t in 0..max_b {
                vk.begin_batch().unwrap();
                run_chunked(
                    &vk,
                    cand,
                    Q4VerifyB16Variant::B8,
                    &chunks,
                    &x_buf,
                    &y_buf,
                    (t * cols / 4) as u32,
                    0,
                    1,
                    rows as u32,
                    shape.glu_mode,
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let got = read_y(rows);
                ref_buf[t * rows..(t + 1) * rows].copy_from_slice(&got);
            }
            b1_refs.push(ref_buf);
        }

        let mut var_bits = vec![0usize; n_vars];
        let mut var_err = vec![0.0f32; n_vars];
        for (vi, var) in variants.iter().enumerate() {
            if shape.kind != MatKind::Q4G32 && var.b16 != Q4VerifyB16Variant::B8 {
                continue;
            }
            let cand = &cands[var.cand_idx];
            let b1_ref = &b1_refs[var.cand_idx];
            var_err[vi] = rel_err_strided(&y_cpu, b1_ref, cpu_check_b, check_rows, rows);
            let mut bad = 0usize;
            // Check descending B so stale y_buf/verify_q8_buf contents from larger B are present.
            for b in (1..=max_b).rev() {
                vk.begin_batch().unwrap();
                run_chunked(
                    &vk,
                    cand,
                    var.b16,
                    &chunks,
                    &x_buf,
                    &y_buf,
                    0,
                    0,
                    b as u32,
                    rows as u32,
                    shape.glu_mode,
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let got = read_y(b * rows);
                bad += diff_bits(&b1_ref[..b * rows], &got);
            }
            var_bits[vi] = bad;
            total_bad_bits[vi] += bad;
            if var_err[vi] > worst_cpu_err[vi] {
                worst_cpu_err[vi] = var_err[vi];
            }
        }

        let mut var_ms = vec![[0.0f64; MAX_B_LIMIT]; n_vars];
        for b in 1..=max_b {
            for (vi, var) in variants.iter().enumerate() {
                if shape.kind != MatKind::Q4G32 && var.b16 != Q4VerifyB16Variant::B8 {
                    continue;
                }
                let cand = &cands[var.cand_idx];
                var_ms[vi][b - 1] = time_variant_ms(
                    &vk,
                    cand,
                    var.b16,
                    &chunks,
                    &x_buf,
                    &y_buf,
                    b as u32,
                    rows as u32,
                    shape.glu_mode,
                    iters,
                )
                .unwrap();
            }
        }

        if shape.is_lfm3 {
            for vi in 0..n_vars {
                for b in 0..max_b {
                    lfm3_sum_ms[vi][b] += var_ms[vi][b] * shape.weight;
                }
            }
        }

        for chunk_start in (0..max_b).step_by(8) {
            let chunk_end = (chunk_start + 8).min(max_b);
            print!("  {:<10}", "variant");
            for b in (chunk_start + 1)..=chunk_end {
                print!(" | {:>6}", format!("B={b}"));
            }
            if chunk_start == 0 {
                print!(" | {:>6} | {:>8}", "bits", "cpu_rel");
            }
            println!();
            for (vi, var) in variants.iter().enumerate() {
                if shape.kind != MatKind::Q4G32 && var.b16 != Q4VerifyB16Variant::B8 {
                    continue;
                }
                print!("  {:<10}", var.label);
                for b in chunk_start..chunk_end {
                    print!(" | {:6.3}", var_ms[vi][b]);
                }
                if chunk_start == 0 {
                    let bit_str = if var_bits[vi] == 0 {
                        "0b".to_string()
                    } else {
                        format!("F:{}", var_bits[vi])
                    };
                    print!(" | {:>6} | {:.2e}", bit_str, var_err[vi]);
                }
                println!();
            }
        }
        println!("  post: {}", read_kgsl_clk());
        let _ = std::io::stdout().flush();

        for ch in chunks {
            vk.free_buffer(ch.slab);
        }
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
        if let Some(st) = y_stage {
            vk.free_buffer(st);
        }
    }

    println!("\n=== LFM3-1.7B Weighted Matrix-Sum Estimate (ms across 24 layers + lm_head, B=1..={max_b}) ===");
    for chunk_start in (0..max_b).step_by(8) {
        let chunk_end = (chunk_start + 8).min(max_b);
        print!("  {:<10}", "variant");
        for b in (chunk_start + 1)..=chunk_end {
            print!(" | {:>7}", format!("B={b}"));
        }
        if chunk_start == 0 {
            print!(" | {:>6}", "bits");
        }
        println!();
        for (vi, var) in variants.iter().enumerate() {
            print!("  {:<10}", var.label);
            for b in chunk_start..chunk_end {
                print!(" | {:7.2}", lfm3_sum_ms[vi][b]);
            }
            if chunk_start == 0 {
                print!(" | {:>6}", total_bad_bits[vi]);
            }
            println!();
        }
    }

    println!("\nTotal elapsed: {:.1}s", t_start.elapsed().as_secs_f64());

    let any_fail = ctx_errors != 0 || total_bad_bits.iter().any(|&b| b != 0);
    for c in cands {
        vk.destroy_verify_candidate(c);
    }
    assert!(
        !any_fail,
        "BIT-EXACTNESS / CONTEXT FAILURE detected in vk_verify_bench (ctx_errors={ctx_errors}, burst_bad_bits={total_bad_bits:?})!"
    );
}
