//! Standalone synthetic Vulkan verify kernel benchmark & correctness tool (`vk_verify_bench`).
//!
//! Needs no model files: builds synthetic Q3_G32 and Q4_G32 matrices matching the real shapes
//! of Qwen3.5-2B, Qwen3.5-4B, Gemma 4 E2B, and Gemma 4 E4B (plain and GLU), measures GPU
//! timestamps for B=1..8 across all candidate kernels, checks bit-exactness vs each candidate's
//! own B=1, checks numeric error vs an independent CPU f32 reference, prints
//! `VK_KHR_pipeline_executable_properties` statistics when offered, and interleaves bursts with
//! cool-down rests + `/sys/class/kgsl/kgsl-3d0/max_gpuclk` telemetry for Adreno thermal control.

use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{
    dequantize_row_q3_g32_bytes, dequantize_row_q4_g32, f32_to_f16, q3_g32_hi1_offset,
    q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
};
use aegon_vulkan::vk::{MatKind, MatSlice, VerifyCandidatePipelines, VerifyKernel, VkBuf, VkContext};
use std::time::{Duration, Instant};

const MAX_B: usize = 8;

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
    weight: f64,   // relative weight for summary estimate
}

const SHAPES: &[ShapeSpec] = &[
    // Q3_G32: Qwen3.5-2B/4B + Gemma 4 E2B/E4B real shapes
    ShapeSpec { name: "Q3_Q2B_ffn_gu", kind: MatKind::Q3G32, rows: 6144, cols: 2048, glu: true, glu_mode: 0, weight: 24.0 },
    ShapeSpec { name: "Q3_Q2B_ffn_dn", kind: MatKind::Q3G32, rows: 2048, cols: 6144, glu: false, glu_mode: 0, weight: 24.0 },
    ShapeSpec { name: "Q3_Q2B_dn_qkv", kind: MatKind::Q3G32, rows: 6144, cols: 2048, glu: false, glu_mode: 0, weight: 18.0 },
    ShapeSpec { name: "Q3_Q4B_ffn_gu", kind: MatKind::Q3G32, rows: 9216, cols: 2560, glu: true, glu_mode: 0, weight: 12.0 },
    ShapeSpec { name: "Q3_E2B_ffn_gu", kind: MatKind::Q3G32, rows: 6144, cols: 1536, glu: true, glu_mode: 1, weight: 12.0 },
    ShapeSpec { name: "Q3_E4B_ffn_gu", kind: MatKind::Q3G32, rows: 10240, cols: 2560, glu: true, glu_mode: 1, weight: 12.0 },
    ShapeSpec { name: "Q3_E4B_ffn_dn", kind: MatKind::Q3G32, rows: 2560, cols: 10240, glu: false, glu_mode: 0, weight: 12.0 },
    // Q4_G32: Qwen3.5-2B/4B + Gemma 4 E2B/E4B real shapes
    ShapeSpec { name: "Q4_Q2B_ffn_gu", kind: MatKind::Q4G32, rows: 6144, cols: 2048, glu: true, glu_mode: 0, weight: 24.0 },
    ShapeSpec { name: "Q4_Q2B_ffn_dn", kind: MatKind::Q4G32, rows: 2048, cols: 6144, glu: false, glu_mode: 0, weight: 24.0 },
    ShapeSpec { name: "Q4_E2B_ffn_gu", kind: MatKind::Q4G32, rows: 6144, cols: 1536, glu: true, glu_mode: 1, weight: 12.0 },
    ShapeSpec { name: "Q4_E4B_ffn_gu", kind: MatKind::Q4G32, rows: 10240, cols: 2560, glu: true, glu_mode: 1, weight: 12.0 },
    ShapeSpec { name: "Q4_E4B_ffn_dn", kind: MatKind::Q4G32, rows: 2560, cols: 10240, glu: false, glu_mode: 0, weight: 12.0 },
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

fn cpu_ref(
    slab: &[u8],
    m1: &MatSlice,
    m2: Option<&MatSlice>,
    x: &[f32],
    batch: usize,
    glu_mode: u32,
) -> Vec<f32> {
    let rows = m1.rows as usize;
    let cols = m1.cols as usize;
    let mut out = vec![0.0f32; batch * rows];
    let mut w1 = vec![0.0f32; cols];
    let mut w2 = if m2.is_some() { vec![0.0f32; cols] } else { Vec::new() };
    for r in 0..rows {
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
                out[t * rows + r] = apply_glu_f32(sg as f32, su as f32, glu_mode);
            }
        } else {
            for t in 0..batch {
                let xt = &x[t * cols..(t + 1) * cols];
                let mut s = 0.0f64;
                for c in 0..cols {
                    s += (w1[c] as f64) * (xt[c] as f64);
                }
                out[t * rows + r] = s as f32;
            }
        }
    }
    out
}

fn read_f32(buf: &VkBuf, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(buf.mapped as *const f32, n) }.to_vec()
}

fn rel_err(reference: &[f32], got: &[f32]) -> f32 {
    let peak = reference.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
    let mut worst = 0.0f32;
    for (a, b) in reference.iter().zip(got) {
        let d = if b.is_finite() { (a - b).abs() } else { f32::INFINITY };
        if d > worst {
            worst = d;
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

fn run_one(
    vk: &VkContext,
    cand: &VerifyCandidatePipelines,
    slab: &VkBuf,
    m1: &MatSlice,
    m2: Option<&MatSlice>,
    x_buf: &VkBuf,
    y_buf: &VkBuf,
    x_vec4_off: u32,
    y_f32_off: u32,
    batch: u32,
    y_stride: u32,
    glu_mode: u32,
) -> Result<(), String> {
    if let Some(up) = m2 {
        vk.dispatch_verify_glu_with(
            cand.kind,
            &cand.q4_glu,
            &cand.q3_glu,
            slab,
            m1,
            up,
            x_buf,
            y_buf,
            x_vec4_off,
            y_f32_off,
            batch,
            y_stride,
            glu_mode,
        )
    } else {
        vk.dispatch_verify_mat_with(
            cand.kind,
            &cand.q4_gemm,
            &cand.q3_gemm,
            slab,
            m1,
            None,
            x_buf,
            y_buf,
            x_vec4_off,
            y_f32_off,
            batch,
            y_stride,
            1.0,
            0,
            0,
        )
    }
}

/// Time `iters` dispatches of `(cand, batch)` using GPU timestamps (fallback to wall clock if unavailable).
fn time_candidate_ms(
    vk: &VkContext,
    cand: &VerifyCandidatePipelines,
    slab: &VkBuf,
    m1: &MatSlice,
    m2: Option<&MatSlice>,
    x_buf: &VkBuf,
    y_buf: &VkBuf,
    batch: u32,
    y_stride: u32,
    glu_mode: u32,
    iters: usize,
) -> Result<f64, String> {
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        vk.begin_batch()?;
        vk.prof_begin();
        run_one(vk, cand, slab, m1, m2, x_buf, y_buf, 0, 0, batch, y_stride, glu_mode)?;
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
        for (label, arr) in [
            ("Q3_plain", &c.q3_gemm),
            ("Q3_glu  ", &c.q3_glu),
            ("Q4_plain", &c.q4_gemm),
            ("Q4_glu  ", &c.q4_glu),
        ] {
            for (b_idx, b_label) in [(1usize, "B=1"), (2, "B=2"), (3, "B=3"), (4, "B=4"), (0, "B=5..8")] {
                match vk.pipeline_stats(&arr[b_idx]) {
                    Ok(reps) if !reps.is_empty() => {
                        for rep in &reps {
                            let kv: Vec<String> = rep
                                .stats
                                .iter()
                                .map(|s| format!("{}={}", s.name, s.value))
                                .collect();
                            println!("    {label} {b_label} (sg={}): {}", rep.subgroup_size, kv.join(", "));
                        }
                    }
                    Ok(_) => println!("    {label} {b_label}: (no executables reported)"),
                    Err(e) => println!("    {label} {b_label}: err={e}"),
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let stats_only = args.iter().any(|a| a == "--stats-only");
    let quick = args.iter().any(|a| a == "--quick");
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

    let t_start = Instant::now();
    let vk = VkContext::new_for_bench().expect("VkContext::new_for_bench");
    println!(
        "vk_verify_bench | device=\"{}\" uma={} f16={} dp4a={} pipe_stats={} timestamps={} rest_ms={} iters={} | {}",
        vk.device_name,
        vk.is_uma,
        vk.has_f16,
        vk.has_dp4a,
        vk.has_pipe_exec_props,
        vk.is_profiling(),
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

    let n_cands = cands.len();
    let cur_idx = cands
        .iter()
        .position(|c| c.kind == VerifyKernel::Cur)
        .expect("cur candidate must be present");

    // Accumulators for weighted summary per quant family (Q3 and Q4)
    // Index 0 = Q3, 1 = Q4
    let mut sum_ms = vec![[[0.0f64; MAX_B]; 2]; n_cands];
    let mut sum_rel_cur = vec![[[0.0f64; MAX_B]; 2]; n_cands];
    let mut sum_w = [0.0f64; 2];
    let mut total_bad_bits = vec![0usize; n_cands];
    let mut worst_cpu_err = vec![0.0f32; n_cands];

    let mut rng = Rng(0xA360_7F4A_7C15_9E37);
    let cpu_check_b = if quick { 2 } else { MAX_B };

    println!("\n=== Interleaved Burst Benchmarks (B=1..{MAX_B}, GPU timestamps, ms) ===");
    for (s_idx, shape) in SHAPES.iter().enumerate() {
        if quick && s_idx != 0 && s_idx != 1 && s_idx != 7 && s_idx != 8 {
            continue;
        }
        if rest_ms > 0 && s_idx > 0 {
            std::thread::sleep(Duration::from_millis(rest_ms));
        }

        let rows = shape.rows as usize;
        let cols = shape.cols as usize;
        let mut slab_bytes = Vec::new();
        let m1 = fill_synthetic_mat(&mut rng, shape.kind, rows, cols, &mut slab_bytes);
        let m2 = if shape.glu {
            Some(fill_synthetic_mat(&mut rng, shape.kind, rows, cols, &mut slab_bytes))
        } else {
            None
        };
        let slab_aligned = align_up(slab_bytes.len() as u64, 256) as usize;
        slab_bytes.resize(slab_aligned, 0);
        let slab_buf = vk.upload_device_buffer(&slab_bytes).expect("upload slab");

        let x_data: Vec<f32> = (0..(MAX_B * cols)).map(|_| rng.f32(1.5)).collect();
        let x_buf = vk.alloc_buffer(MAX_B * cols * 4, true).expect("alloc x");
        unsafe { std::ptr::copy_nonoverlapping(x_data.as_ptr(), x_buf.mapped as *mut f32, x_data.len()) };
        let y_buf = vk.alloc_buffer(MAX_B * rows * 4, true).expect("alloc y");

        let y_cpu = cpu_ref(&slab_bytes, &m1, m2.as_ref(), &x_data, cpu_check_b, shape.glu_mode);

        let clk_pre = read_kgsl_clk();
        println!(
            "\n-- Burst {:02}: {} ({}x{}, {}) | pre: {} --",
            s_idx + 1,
            shape.name,
            shape.rows,
            shape.cols,
            if shape.glu { if shape.glu_mode == 0 { "SiLU-GLU" } else { "GeLU-GLU" } } else { "plain" },
            clk_pre
        );

        // 1. Correctness pass: for each candidate, compute B=1 for each token t=0..MAX_B,
        //    then check B=2..MAX_B bit-exact vs that candidate's B=1 AND numeric error vs CPU ref.
        let mut cand_bits = vec![0usize; n_cands];
        let mut cand_err = vec![0.0f32; n_cands];
        for (ci, cand) in cands.iter().enumerate() {
            let mut b1_ref = vec![0.0f32; MAX_B * rows];
            for t in 0..MAX_B {
                vk.begin_batch().unwrap();
                run_one(
                    &vk,
                    cand,
                    &slab_buf,
                    &m1,
                    m2.as_ref(),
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
                let got = read_f32(&y_buf, rows);
                b1_ref[t * rows..(t + 1) * rows].copy_from_slice(&got);
            }
            cand_err[ci] = rel_err(&y_cpu, &b1_ref[..cpu_check_b * rows]);
            let mut bad = 0usize;
            for b in 2..=MAX_B {
                vk.begin_batch().unwrap();
                run_one(
                    &vk,
                    cand,
                    &slab_buf,
                    &m1,
                    m2.as_ref(),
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
                let got = read_f32(&y_buf, b * rows);
                bad += diff_bits(&b1_ref[..b * rows], &got);
            }
            cand_bits[ci] = bad;
            total_bad_bits[ci] += bad;
            if cand_err[ci] > worst_cpu_err[ci] {
                worst_cpu_err[ci] = cand_err[ci];
            }
        }

        // 2. Interleaved GPU timing burst:
        //    Measure `cur` before AND after the other candidates in the same burst so we can
        //    average `cur` across the burst and normalize every candidate against same-burst `cur`.
        let mut cur_pre = [0.0f64; MAX_B];
        let mut cur_post = [0.0f64; MAX_B];
        let mut cand_ms = vec![[0.0f64; MAX_B]; n_cands];

        for b in 1..=MAX_B {
            cur_pre[b - 1] = time_candidate_ms(
                &vk, &cands[cur_idx], &slab_buf, &m1, m2.as_ref(), &x_buf, &y_buf, b as u32, rows as u32, shape.glu_mode, iters,
            )
            .unwrap();
        }
        // Interleave candidates per batch size B=1..MAX_B
        for b in 1..=MAX_B {
            for (ci, cand) in cands.iter().enumerate() {
                if ci == cur_idx {
                    continue;
                }
                cand_ms[ci][b - 1] = time_candidate_ms(
                    &vk, cand, &slab_buf, &m1, m2.as_ref(), &x_buf, &y_buf, b as u32, rows as u32, shape.glu_mode, iters,
                )
                .unwrap();
            }
        }
        for b in 1..=MAX_B {
            cur_post[b - 1] = time_candidate_ms(
                &vk, &cands[cur_idx], &slab_buf, &m1, m2.as_ref(), &x_buf, &y_buf, b as u32, rows as u32, shape.glu_mode, iters,
            )
            .unwrap();
            cand_ms[cur_idx][b - 1] = 0.5 * (cur_pre[b - 1] + cur_post[b - 1]);
        }

        let clk_post = read_kgsl_clk();
        let fam = if shape.kind == MatKind::Q3G32 { 0 } else { 1 };
        sum_w[fam] += shape.weight;

        let cur_b = cand_ms[cur_idx];
        for (ci, _) in cands.iter().enumerate() {
            let m = cand_ms[ci];
            for b in 0..MAX_B {
                sum_ms[ci][fam][b] += m[b] * shape.weight;
                sum_rel_cur[ci][fam][b] += (m[b] / cur_b[b].max(1e-9)) * shape.weight;
            }
        }

        println!(
            "  {:<8} | {:>14} | {:>17} | {:>17} | {:>17} | {:>6} | {:>9}",
            "cand", "B=1 (rel_cur)", "B=2 (rel/xB1)", "B=3 (rel/xB1)", "B=4 (rel/xB1)", "bits", "cpu_rel"
        );
        for (ci, cand) in cands.iter().enumerate() {
            let m = cand_ms[ci];
            let r = |idx: usize| m[idx] / cur_b[idx].max(1e-9);
            let x = |idx: usize| m[idx] / m[0].max(1e-9);
            let bit_str = if cand_bits[ci] == 0 {
                "0b".to_string()
            } else {
                format!("FAIL:{}", cand_bits[ci])
            };
            println!(
                "  {:<8} | {:5.2}ms ({:4.2}x) | {:5.2}ms ({:4.2}/{:4.2}) | {:5.2}ms ({:4.2}/{:4.2}) | {:5.2}ms ({:4.2}/{:4.2}) | {:>6} | {:.2e}",
                cand.kind.name(),
                m[0], r(0),
                m[1], r(1), x(1),
                m[2], r(2), x(2),
                m[3], r(3), x(3),
                bit_str,
                cand_err[ci]
            );
        }
        println!(
            "  {:<8} | {:>17} | {:>17} | {:>17} | {:>17}",
            "cand", "B=5 (rel/xB1)", "B=6 (rel/xB1)", "B=7 (rel/xB1)", "B=8 (rel/xB1)"
        );
        for (ci, cand) in cands.iter().enumerate() {
            let m = cand_ms[ci];
            let r = |idx: usize| m[idx] / cur_b[idx].max(1e-9);
            let x = |idx: usize| m[idx] / m[0].max(1e-9);
            println!(
                "  {:<8} | {:5.2}ms ({:4.2}/{:4.2}) | {:5.2}ms ({:4.2}/{:4.2}) | {:5.2}ms ({:4.2}/{:4.2}) | {:5.2}ms ({:4.2}/{:4.2})",
                cand.kind.name(),
                m[4], r(4), x(4),
                m[5], r(5), x(5),
                m[6], r(6), x(6),
                m[7], r(7), x(7),
            );
        }
        println!(
            "  cur drift pre->post B1..B8: {:.2}->{:.2}, {:.2}->{:.2}, {:.2}->{:.2}, {:.2}->{:.2}, {:.2}->{:.2}, {:.2}->{:.2}, {:.2}->{:.2}, {:.2}->{:.2} ms | post: {}",
            cur_pre[0], cur_post[0], cur_pre[1], cur_post[1], cur_pre[2], cur_post[2], cur_pre[3], cur_post[3],
            cur_pre[4], cur_post[4], cur_pre[5], cur_post[5], cur_pre[6], cur_post[6], cur_pre[7], cur_post[7],
            clk_post
        );

        vk.free_buffer(slab_buf);
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
    }

    println!("\n=== Weighted Summary Relative to `cur` (same-burst normalized, B=1..{MAX_B}) ===");
    for (fam, fam_name) in [(0usize, "Q3_G32"), (1usize, "Q4_G32")] {
        if sum_w[fam] <= 0.0 {
            continue;
        }
        println!("\n[{fam_name}] (rel_cur = candidate/cur in same burst; xB1 = candidate B/B1; xC1 = candidate B / cur B1)");
        println!(
            "  {:<8} | {:>10} | {:>17} | {:>17} | {:>17} | {:>6} | {:>9}",
            "cand", "B=1/cur1", "B=2 (rCur/xB1/xC1)", "B=3 (rCur/xB1/xC1)", "B=4 (rCur/xB1/xC1)", "bits", "max_err"
        );
        let cur_b1_tot = sum_ms[cur_idx][fam][0].max(1e-9);
        for (ci, cand) in cands.iter().enumerate() {
            let m = sum_ms[ci][fam];
            let r = |b: usize| sum_rel_cur[ci][fam][b] / sum_w[fam];
            let xb = |b: usize| m[b] / m[0].max(1e-9);
            let xc1 = |b: usize| m[b] / cur_b1_tot;
            println!(
                "  {:<8} | {:>9.2}x | {:4.2}x / {:4.2} / {:4.2} | {:4.2}x / {:4.2} / {:4.2} | {:4.2}x / {:4.2} / {:4.2} | {:>6} | {:.2e}",
                cand.kind.name(),
                r(0),
                r(1), xb(1), xc1(1),
                r(2), xb(2), xc1(2),
                r(3), xb(3), xc1(3),
                total_bad_bits[ci],
                worst_cpu_err[ci],
            );
        }
        println!(
            "  {:<8} | {:>17} | {:>17} | {:>17} | {:>17}",
            "cand", "B=5 (rCur/xB1/xC1)", "B=6 (rCur/xB1/xC1)", "B=7 (rCur/xB1/xC1)", "B=8 (rCur/xB1/xC1)"
        );
        for (ci, cand) in cands.iter().enumerate() {
            let m = sum_ms[ci][fam];
            let r = |b: usize| sum_rel_cur[ci][fam][b] / sum_w[fam];
            let xb = |b: usize| m[b] / m[0].max(1e-9);
            let xc1 = |b: usize| m[b] / cur_b1_tot;
            println!(
                "  {:<8} | {:4.2}x / {:4.2} / {:4.2} | {:4.2}x / {:4.2} / {:4.2} | {:4.2}x / {:4.2} / {:4.2} | {:4.2}x / {:4.2} / {:4.2}",
                cand.kind.name(),
                r(4), xb(4), xc1(4),
                r(5), xb(5), xc1(5),
                r(6), xb(6), xc1(6),
                r(7), xb(7), xc1(7),
            );
        }
    }

    println!("\nTotal elapsed: {:.1}s", t_start.elapsed().as_secs_f64());

    let any_fail = total_bad_bits.iter().any(|&b| b != 0);
    for c in cands {
        vk.destroy_verify_candidate(c);
    }
    assert!(!any_fail, "BIT-EXACTNESS FAILURE detected in vk_verify_bench!");
}
