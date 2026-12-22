//! Standalone synthetic Vulkan verify kernel benchmark & correctness tool (`vk_verify_bench`).
//!
//! Needs no model files: builds synthetic Q4_G32 (and Q3_G32) matrices matching LFM3-1.7B
//! (2048x2048, 512x2048, GLU 2x6144x2048, 2048x6144, lm_head 128000x2048) and Qwen3.5 / Gemma 4
//! shapes, measures GPU timestamps for B=1..=16 across every verify variant (`cur`, `dp4a/b8`,
//! `dp4a/tiled`, `dp4a/reg`), checks every output element bit-for-bit against B=1 on random data,
//! prints `VK_KHR_pipeline_executable_properties` statistics when offered, and interleaves bursts
//! with cool-down rests + `/sys/class/kgsl/kgsl-3d0/max_gpuclk` telemetry for Adreno thermal control.
//!
//! Flags:
//!   --lfm3         Run only the LFM3-1.7B Q4_G32 shapes (default when no --all-models is passed? No:
//!                  default runs LFM3-1.7B shapes; pass --all-models for the legacy Q3/Q4 suite too)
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
    // Attn Q/O (22) + ShortConv out_proj (13) = 35
    ShapeSpec { name: "LFM3_2048x2048", kind: MatKind::Q4G32, rows: 2048, cols: 2048, glu: false, glu_mode: 0, weight: 35.0, is_lfm3: true },
    // Attn K/V (22)
    ShapeSpec { name: "LFM3_512x2048",  kind: MatKind::Q4G32, rows: 512,  cols: 2048, glu: false, glu_mode: 0, weight: 22.0, is_lfm3: true },
    // ShortConv in_proj (13) — plain 6144x2048
    ShapeSpec { name: "LFM3_6144x2048", kind: MatKind::Q4G32, rows: 6144, cols: 2048, glu: false, glu_mode: 0, weight: 13.0, is_lfm3: true },
    // FFN gate+up GLU (24) — 2 x 6144x2048
    ShapeSpec { name: "LFM3_glu_6144x2048", kind: MatKind::Q4G32, rows: 6144, cols: 2048, glu: true, glu_mode: 0, weight: 24.0, is_lfm3: true },
    // FFN down (24) — 2048x6144
    ShapeSpec { name: "LFM3_2048x6144", kind: MatKind::Q4G32, rows: 2048, cols: 6144, glu: false, glu_mode: 0, weight: 24.0, is_lfm3: true },
    // lm_head (1) — 128000x2048 (row-chunked <= 112 MiB for Adreno SSBO limit)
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
    host_slab: Option<Vec<u8>>, // kept only for small CPU-ref spot check on chunk 0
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
    // 1 warmup dispatch so lazy pipelines / caches are hot before timing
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
                Q4VerifyB16Variant::Lane | Q4VerifyB16Variant::Tiled | Q4VerifyB16Variant::Reg => &[8, 12, 16],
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
        variants.push(BenchVariant { label: "dp4a/lane",  cand_idx: di, b16: Q4VerifyB16Variant::Lane });
        variants.push(BenchVariant { label: "dp4a/tiled", cand_idx: di, b16: Q4VerifyB16Variant::Tiled });
        variants.push(BenchVariant { label: "dp4a/reg",   cand_idx: di, b16: Q4VerifyB16Variant::Reg });
        variants.push(BenchVariant { label: "dp4a/b8",    cand_idx: di, b16: Q4VerifyB16Variant::B8 });
    }
    variants.push(BenchVariant { label: "cur", cand_idx: cur_idx, b16: Q4VerifyB16Variant::B8 });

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

        // 1. Compute B=1 reference per underlying candidate (`cur` and `dp4a`), then check EVERY
        //    variant at EVERY B = 1..=max_b bit-for-bit against B=1!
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
            for b in 1..=max_b {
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

        // 2. Interleaved GPU timing burst across all B = 1..=max_b and all variants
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

        // Print compact table in rows of 8 batch sizes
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

    let any_fail = total_bad_bits.iter().any(|&b| b != 0);
    for c in cands {
        vk.destroy_verify_candidate(c);
    }
    assert!(!any_fail, "BIT-EXACTNESS FAILURE detected in vk_verify_bench!");
}
