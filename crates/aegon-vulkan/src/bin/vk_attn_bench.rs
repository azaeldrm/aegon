//! Standalone synthetic Vulkan Q8_G32 attention benchmark (`vk_attn_bench`).
//!
//! Runs with no model files: times old vs new attention using GPU timestamps (median of warm
//! iterations) across Gemma 4 E2B/E4B and Qwen3.5-2B/4B (plus Qwen4-35B) shapes, sweeps
//! split-min, max-split, and heads-per-workgroup, prints pipeline stats if offered, and prints
//! a one-line max error vs old.

use aegon_core::quant::f32_to_f16;
use aegon_vulkan::ops::AttnQ8Push;
use aegon_vulkan::vk::{AttnQ8Config, VkBuf, VkContext};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

#[derive(Clone, Copy)]
struct AttnShape {
    name: &'static str,
    n_heads: u32,
    n_kv: u32,
    hd: u32,
    gate: bool,
    scale_inv_sqrt: bool,
}

const SHAPES: &[AttnShape] = &[
    AttnShape { name: "E2B_256", n_heads: 8,  n_kv: 1, hd: 256, gate: false, scale_inv_sqrt: false },
    AttnShape { name: "E2B_512", n_heads: 8,  n_kv: 1, hd: 512, gate: false, scale_inv_sqrt: false },
    AttnShape { name: "E4B_256", n_heads: 8,  n_kv: 2, hd: 256, gate: false, scale_inv_sqrt: false },
    AttnShape { name: "E4B_512", n_heads: 8,  n_kv: 2, hd: 512, gate: false, scale_inv_sqrt: false },
    AttnShape { name: "Q35_2B",  n_heads: 8,  n_kv: 2, hd: 256, gate: true,  scale_inv_sqrt: true  },
    AttnShape { name: "Q35_4B",  n_heads: 16, n_kv: 4, hd: 256, gate: true,  scale_inv_sqrt: true  },
    AttnShape { name: "Q4_35B",  n_heads: 16, n_kv: 2, hd: 256, gate: true,  scale_inv_sqrt: true  },
];

const SEQS: &[u32] = &[16, 32, 64, 128, 256, 607, 1446, 4096];
const BATCHES: &[u32] = &[1, 4, 32];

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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn pack_q8_row(src: &[f32], dst_q8: &mut [u32], dst_sc: &mut [u32]) {
    let n = src.len();
    let n_grp = n / 32;
    let mut scales = vec![0.0f32; n_grp];
    for g in 0..n_grp {
        let mut amax = 0.0f32;
        for i in 0..32 {
            amax = amax.max(src[g * 32 + i].abs());
        }
        scales[g] = amax;
    }
    for sw in 0..(n_grp / 2) {
        let h0 = f32_to_f16(scales[sw * 2]);
        let h1 = f32_to_f16(scales[sw * 2 + 1]);
        dst_sc[sw] = (h0 as u32) | ((h1 as u32) << 16);
    }
    for w in 0..(n / 4) {
        let amax = scales[w / 8];
        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        let mut word = 0u32;
        for b in 0..4 {
            let v = (src[w * 4 + b] * inv).clamp(-1.0, 1.0);
            let q = (v * 127.0).round().clamp(-127.0, 127.0) as i8;
            word |= ((q as u8) as u32) << (b * 8);
        }
        dst_q8[w] = word;
    }
}

struct SynthBuffers {
    kv_buf: VkBuf,
    q_buf: VkBuf,
    gate_buf: VkBuf,
    out_old: VkBuf,
    out_new: VkBuf,
    rb_old: VkBuf,
    rb_new: VkBuf,
    k_q8_off: u32,
    k_sc_off: u32,
    v_q8_off: u32,
    v_sc_off: u32,
    kv_cap: u32,
}

fn build_synth(vk: &VkContext, rng: &mut Rng, shape: AttnShape, kv_cap: u32, max_batch: u32) -> SynthBuffers {
    let kv_dim = (shape.n_kv * shape.hd) as usize;
    let q_tok = (shape.n_heads * shape.hd) as usize;
    let cap = kv_cap as usize;
    let q8_stride = kv_dim / 4;
    let sc_stride = kv_dim / 64;
    let q8_words = cap * q8_stride;
    let sc_words = cap * sc_stride;
    let k_q8_off = 0u32;
    let k_sc_off = q8_words as u32;
    let v_q8_off = k_sc_off + sc_words as u32;
    let v_sc_off = v_q8_off + q8_words as u32;
    let mut kv_u32 = vec![0u32; v_sc_off as usize + sc_words];
    let mut k_row = vec![0.0f32; kv_dim];
    let mut v_row = vec![0.0f32; kv_dim];
    for slot in 0..cap {
        for x in &mut k_row {
            *x = rng.f32(0.5);
        }
        for x in &mut v_row {
            *x = rng.f32(1.0);
        }
        let (k_part, v_part) = kv_u32.split_at_mut(v_q8_off as usize);
        let (kq_all, ks_all) = k_part.split_at_mut(k_sc_off as usize);
        let (vq_all, vs_all) = v_part.split_at_mut(q8_words);
        pack_q8_row(
            &k_row,
            &mut kq_all[slot * q8_stride..(slot + 1) * q8_stride],
            &mut ks_all[slot * sc_stride..(slot + 1) * sc_stride],
        );
        pack_q8_row(
            &v_row,
            &mut vq_all[slot * q8_stride..(slot + 1) * q8_stride],
            &mut vs_all[slot * sc_stride..(slot + 1) * sc_stride],
        );
    }
    let kv_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(kv_u32.as_ptr() as *const u8, kv_u32.len() * 4)
    };
    let kv_buf = vk.upload_device_buffer(kv_bytes).expect("upload kv_buf");

    let n_q = (max_batch as usize) * q_tok;
    let q_host: Vec<f32> = (0..n_q).map(|_| rng.f32(0.8)).collect();
    let g_host: Vec<f32> = (0..n_q).map(|_| rng.f32(2.5)).collect();
    let q_bytes: &[u8] = unsafe { std::slice::from_raw_parts(q_host.as_ptr() as *const u8, n_q * 4) };
    let g_bytes: &[u8] = unsafe { std::slice::from_raw_parts(g_host.as_ptr() as *const u8, n_q * 4) };
    let q_buf = vk.upload_device_buffer(q_bytes).expect("upload q_buf");
    let gate_buf = vk.upload_device_buffer(g_bytes).expect("upload gate_buf");
    let out_old = vk.alloc_buffer(n_q * 4, false).expect("out_old");
    let out_new = vk.alloc_buffer(n_q * 4, false).expect("out_new");
    let rb_old = vk.alloc_buffer(n_q * 4, true).expect("rb_old");
    let rb_new = vk.alloc_buffer(n_q * 4, true).expect("rb_new");

    SynthBuffers {
        kv_buf,
        q_buf,
        gate_buf,
        out_old,
        out_new,
        rb_old,
        rb_new,
        k_q8_off,
        k_sc_off,
        v_q8_off,
        v_sc_off,
        kv_cap,
    }
}

fn free_synth(vk: &VkContext, b: SynthBuffers) {
    vk.free_buffer(b.kv_buf);
    vk.free_buffer(b.q_buf);
    vk.free_buffer(b.gate_buf);
    vk.free_buffer(b.out_old);
    vk.free_buffer(b.out_new);
    vk.free_buffer(b.rb_old);
    vk.free_buffer(b.rb_new);
}

fn make_push(shape: AttnShape, b: &SynthBuffers, seq: u32) -> AttnQ8Push {
    AttnQ8Push {
        n_heads: shape.n_heads,
        n_kv: shape.n_kv,
        hd: shape.hd,
        kv_stride: shape.n_kv * shape.hd,
        kv_cap: b.kv_cap,
        is_sliding: 0,
        start_pos: 0,
        seq_len: seq,
        q_off: 0,
        k_q8_off: b.k_q8_off,
        k_sc_off: b.k_sc_off,
        v_q8_off: b.v_q8_off,
        v_sc_off: b.v_sc_off,
        gate_off: if shape.gate { 0 } else { u32::MAX },
        out_off: 0,
        scale: if shape.scale_inv_sqrt {
            1.0 / (shape.hd as f32).sqrt()
        } else {
            1.0
        },
    }
}

fn time_us(
    vk: &VkContext,
    b: &SynthBuffers,
    out_buf: &VkBuf,
    pc: &AttnQ8Push,
    batch: u32,
    cfg: AttnQ8Config,
    warmup: usize,
    iters: usize,
) -> f64 {
    for _ in 0..warmup {
        vk.begin_batch().unwrap();
        vk.dispatch_attn_q8_with(&b.q_buf, &b.kv_buf, &b.gate_buf, out_buf, pc, batch, cfg)
            .unwrap();
        vk.submit_and_wait().unwrap();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        vk.begin_batch().unwrap();
        vk.prof_begin();
        vk.dispatch_attn_q8_with(&b.q_buf, &b.kv_buf, &b.gate_buf, out_buf, pc, batch, cfg)
            .unwrap();
        vk.prof_mark("attn");
        vk.submit_and_wait().unwrap();
        let wall_us = t0.elapsed().as_secs_f64() * 1e6;
        let us = vk
            .prof_collect_ms()
            .and_then(|(_, v)| v.first().map(|(_, ms)| *ms * 1e3))
            .unwrap_or(wall_us);
        samples.push(us);
    }
    median(samples)
}

fn diff_outputs(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        let r = x.abs();
        if r > max_ref {
            max_ref = r;
        }
    }
    let max_rel = max_abs / max_ref.max(1e-12);
    (max_abs, max_rel)
}

fn print_pipeline_stats(vk: &VkContext) {
    println!("\n=== Pipeline Executable Statistics ===");
    if !vk.has_pipe_exec_props {
        println!("Driver does not offer VK_KHR_pipeline_executable_properties.");
        return;
    }
    let show = |label: &str, pipe: &aegon_vulkan::vk::VkPipelineObj| match vk.pipeline_stats(pipe) {
        Ok(reps) if !reps.is_empty() => {
            for r in reps {
                let kv: Vec<String> = r.stats.iter().map(|s| format!("{}={}", s.name, s.value)).collect();
                println!("  {label:<18} (sg={}): {}", r.subgroup_size, kv.join(", "));
            }
        }
        Ok(_) => println!("  {label:<18}: (no executables)"),
        Err(e) => println!("  {label:<18}: err={e}"),
    };
    show("attn_q8_old", &vk.p_attn_q8_old);
    show("attn_q8_combine", &vk.p_attn_q8_combine);
    // p_attn_q8_new rows are [1, 2, 4] heads; cols are [64, 128, 256, 512] hd
    show("new_gh4_hd64", &vk.p_attn_q8_new[2][aegon_vulkan::vk::attn_q8_spec_hd(64).unwrap()]);
    show("new_gh4_hd128", &vk.p_attn_q8_new[2][aegon_vulkan::vk::attn_q8_spec_hd(128).unwrap()]);
    show("new_gh4_hd256", &vk.p_attn_q8_new[2][aegon_vulkan::vk::attn_q8_spec_hd(256).unwrap()]);
    show("new_gh4_hd512", &vk.p_attn_q8_new[2][aegon_vulkan::vk::attn_q8_spec_hd(512).unwrap()]);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let warmup: usize = args
        .windows(2)
        .find(|w| w[0] == "--warmup")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if quick { 2 } else { 5 });
    let iters: usize = args
        .windows(2)
        .find(|w| w[0] == "--iters")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if quick { 7 } else { 21 });
    let skip_sweep = quick || args.iter().any(|a| a == "--no-sweep");

    let vk = VkContext::new_for_bench().expect("VkContext::new_for_bench");
    println!(
        "vk_attn_bench | device=\"{}\" uma={} timestamps={} pipe_stats={} quick={} warmup={} iters={} | {}",
        vk.device_name,
        vk.is_uma,
        vk.is_profiling(),
        vk.has_pipe_exec_props,
        quick,
        warmup,
        iters,
        read_kgsl_clk()
    );
    print_pipeline_stats(&vk);

    let cfg_old = AttnQ8Config {
        use_old: true,
        split_min: vk.attn_cfg.split_min,
        max_split: vk.attn_cfg.max_split,
        heads_per_wg: vk.attn_cfg.heads_per_wg,
    };
    let cfg_new_default = AttnQ8Config {
        use_old: false,
        split_min: vk.attn_cfg.split_min,
        max_split: vk.attn_cfg.max_split,
        heads_per_wg: vk.attn_cfg.heads_per_wg,
    };

    let shapes: &[AttnShape] = if quick {
        &[SHAPES[0], SHAPES[1], SHAPES[5]] // E2B_256, E2B_512, Q35_4B
    } else {
        SHAPES
    };
    let seqs: &[u32] = if quick {
        &[32, 128, 607, 1446]
    } else {
        SEQS
    };
    let batches: &[u32] = if quick {
        &[1, 4]
    } else {
        BATCHES
    };

    let mut rng = Rng::new(0xA360_4771_9001_55AA);
    let max_seq = *seqs.last().unwrap();
    let max_batch = *batches.last().unwrap();
    let kv_cap = max_seq + max_batch;

    // Warm GPU clocks out of idle P-state before timing the first shape
    {
        let warm = build_synth(&vk, &mut rng, SHAPES[1], kv_cap, 4);
        let pc = make_push(SHAPES[1], &warm, max_seq);
        for _ in 0..(if quick { 3 } else { 10 }) {
            vk.begin_batch().unwrap();
            vk.dispatch_attn_q8_with(&warm.q_buf, &warm.kv_buf, &warm.gate_buf, &warm.out_new, &pc, 4, cfg_new_default).unwrap();
            vk.submit_and_wait().unwrap();
        }
        free_synth(&vk, warm);
    }

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut worst_desc = String::new();

    println!(
        "\n=== Old vs New GPU Timestamps (median us, split_min={}, max_split={}, hpw={}, B=32 cap max_split=1) ===",
        cfg_new_default.split_min, cfg_new_default.max_split, cfg_new_default.heads_per_wg
    );
    println!(
        "{:<8} {:>5} {:>5} {:>3} | {:>9} {:>9} {:>8}",
        "shape", "G/hd", "n", "B", "old_us", "new_us", "speedup"
    );

    for &shape in shapes {
        let synth = build_synth(&vk, &mut rng, shape, kv_cap, max_batch);
        let q_tok = (shape.n_heads * shape.hd) as usize;
        let g = shape.n_heads / shape.n_kv;
        let tag = format!("{g}/{}", shape.hd);

        for &batch in batches {
            let mut cfg_new = cfg_new_default;
            if batch == 32 {
                cfg_new.max_split = 1; // prefill policy
            }
            for &seq in seqs {
                let pc = make_push(shape, &synth, seq);
                let old_us = time_us(&vk, &synth, &synth.out_old, &pc, batch, cfg_old, warmup, iters);
                let new_us = time_us(&vk, &synth, &synth.out_new, &pc, batch, cfg_new, warmup, iters);
                let n_elems = (batch as usize) * q_tok;
                vk.begin_batch().unwrap();
                vk.cmd_copy(&synth.out_old, 0, &synth.rb_old, 0, n_elems * 4);
                vk.cmd_copy(&synth.out_new, 0, &synth.rb_new, 0, n_elems * 4);
                vk.submit_and_wait().unwrap();
                let a = unsafe { std::slice::from_raw_parts(synth.rb_old.mapped as *const f32, n_elems) };
                let b = unsafe { std::slice::from_raw_parts(synth.rb_new.mapped as *const f32, n_elems) };
                let (e_abs, e_rel) = diff_outputs(a, b);
                if e_rel > worst_rel {
                    worst_rel = e_rel;
                    worst_abs = e_abs;
                    worst_desc = format!("{} n={} B={}", shape.name, seq, batch);
                }
                println!(
                    "{:<8} {:>5} {:>5} {:>3} | {:>9.2} {:>9.2} {:>7.2}x",
                    shape.name,
                    tag,
                    seq,
                    batch,
                    old_us,
                    new_us,
                    old_us / new_us.max(1e-6)
                );
            }
        }
        free_synth(&vk, synth);
    }

    if !skip_sweep {
        println!("\n=== Sweep 1: split_min (max_split=16, hpw=4, median us) ===");
        println!(
            "{:<8} {:>5} {:>3} | {:>9} {:>9} {:>9}",
            "shape", "n", "B", "smin=64", "smin=128", "smin=256"
        );
        for &shape in &[SHAPES[0], SHAPES[1], SHAPES[5]] {
            let synth = build_synth(&vk, &mut rng, shape, 1024, 4);
            for &batch in &[1u32, 4] {
                for &seq in &[64u32, 128, 192, 256, 607] {
                    let pc = make_push(shape, &synth, seq);
                    let mut vals = [0.0f64; 3];
                    for (i, &smin) in [64u32, 128, 256].iter().enumerate() {
                        let cfg = AttnQ8Config {
                            use_old: false,
                            split_min: smin,
                            max_split: 16,
                            heads_per_wg: 4,
                        };
                        vals[i] = time_us(&vk, &synth, &synth.out_new, &pc, batch, cfg, warmup, iters);
                    }
                    println!(
                        "{:<8} {:>5} {:>3} | {:>9.2} {:>9.2} {:>9.2}",
                        shape.name, seq, batch, vals[0], vals[1], vals[2]
                    );
                }
            }
            free_synth(&vk, synth);
        }

        println!("\n=== Sweep 2: max_split (split_min=64, hpw=4, median us) ===");
        println!(
            "{:<8} {:>5} {:>3} | {:>8} {:>8} {:>8} {:>8} {:>8}",
            "shape", "n", "B", "Smax=1", "Smax=4", "Smax=8", "Smax=16", "Smax=32"
        );
        for &shape in &[SHAPES[0], SHAPES[1], SHAPES[3], SHAPES[5]] {
            let synth = build_synth(&vk, &mut rng, shape, kv_cap, 4);
            for &batch in &[1u32, 4] {
                for &seq in &[256u32, 607, 1446, 4096] {
                    let pc = make_push(shape, &synth, seq);
                    let mut vals = [0.0f64; 5];
                    for (i, &smax) in [1u32, 4, 8, 16, 32].iter().enumerate() {
                        let cfg = AttnQ8Config {
                            use_old: false,
                            split_min: 64,
                            max_split: smax,
                            heads_per_wg: 4,
                        };
                        vals[i] = time_us(&vk, &synth, &synth.out_new, &pc, batch, cfg, warmup, iters);
                    }
                    println!(
                        "{:<8} {:>5} {:>3} | {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2}",
                        shape.name, seq, batch, vals[0], vals[1], vals[2], vals[3], vals[4]
                    );
                }
            }
            free_synth(&vk, synth);
        }
    }

    println!(
        "\nMAX_ERR_VS_OLD: max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} (worst={worst_desc})"
    );
}
