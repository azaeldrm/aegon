//! Standalone GPU Qwen3.5 MTP drafter benchmark (`vk_mtp_qwen35_bench`).
//!
//! Requires zero model files: synthesizes exact Qwen3.5-2B (`H=2048, inter=6144, 8/2 heads`)
//! and Qwen3.5-4B (`H=2560, inter=9216, 16/4 heads`) drafter shapes, realistic multi-chunk
//! Q4_G32 target `lm_head` slabs (`vocab=248320`), and own Q8_G32 KV cache, then reports
//! latency for `k = 1, 3, 5, 8` (plus batched `commit(3) + draft(k)` and 256-token prompt fill,
//! with per-stage GPU timestamps when `AEGON_VK_PROFILE=1`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::mtp::{MtpDrafter, MtpQuantFormat};
use aegon_core::mtp_weights::{SafetensorDtype, SafetensorsFile, encode_safetensors};
use aegon_core::quant::{f32_to_f16, q4_g32_scales_offset, q4_g32_total_bytes};
use aegon_cpu::mtp_qwen35::Qwen35MtpConfig;
use aegon_vulkan::mtp_qwen35_vk::{
    Qwen35MtpGpuConfig, Qwen35MtpVulkanDrafter, Qwen35TargetHeadGpu,
};
use aegon_vulkan::ops::SlabBuilder;
use aegon_vulkan::vk::{MatKind, MatSlice, MixedLmHeadChunk, VkContext};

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

fn fill_bf16_pattern(n: usize, rng: &mut Rng, scale: f32) -> Vec<u8> {
    let pat_len = 4096usize.min(n);
    let mut pat = Vec::with_capacity(pat_len * 2);
    for _ in 0..pat_len {
        let bits = rng.f32(scale).to_bits();
        let b16 = (bits >> 16) as u16;
        pat.extend_from_slice(&b16.to_le_bytes());
    }
    let total_bytes = n * 2;
    let mut out = vec![0u8; total_bytes];
    let mut pos = 0usize;
    while pos < total_bytes {
        let take = pat.len().min(total_bytes - pos);
        out[pos..pos + take].copy_from_slice(&pat[..take]);
        pos += take;
    }
    out
}

fn fill_f32_bytes(n: usize, rng: &mut Rng, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        out.extend_from_slice(&rng.f32(scale).to_le_bytes());
    }
    out
}

fn make_qwen35_cfg(is_4b: bool) -> Qwen35MtpConfig {
    if is_4b {
        Qwen35MtpConfig {
            vocab_size: 248_320,
            hidden_size: 2560,
            intermediate_size: 9216,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        }
    } else {
        Qwen35MtpConfig {
            vocab_size: 248_320,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        }
    }
}

fn build_synth_safetensors(cfg: &Qwen35MtpConfig) -> SafetensorsFile {
    let mut rng = Rng::new(0xA360_3535 ^ cfg.hidden_size as u64);
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim;
    let q_dim = cfg.num_attention_heads * hd;
    let kv_dim = cfg.num_key_value_heads * hd;

    let mut owned: Vec<(String, SafetensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    owned.push(("mtp.pre_fc_norm_embedding.weight".into(), SafetensorDtype::F32, vec![h], fill_f32_bytes(h, &mut rng, 0.05)));
    owned.push(("mtp.pre_fc_norm_hidden.weight".into(), SafetensorDtype::F32, vec![h], fill_f32_bytes(h, &mut rng, 0.05)));
    owned.push(("mtp.fc.weight".into(), SafetensorDtype::BF16, vec![h, 2 * h], fill_bf16_pattern(h * 2 * h, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.input_layernorm.weight".into(), SafetensorDtype::F32, vec![h], fill_f32_bytes(h, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.self_attn.q_proj.weight".into(), SafetensorDtype::BF16, vec![q_dim * 2, h], fill_bf16_pattern(q_dim * 2 * h, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.self_attn.k_proj.weight".into(), SafetensorDtype::BF16, vec![kv_dim, h], fill_bf16_pattern(kv_dim * h, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.self_attn.v_proj.weight".into(), SafetensorDtype::BF16, vec![kv_dim, h], fill_bf16_pattern(kv_dim * h, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.self_attn.o_proj.weight".into(), SafetensorDtype::BF16, vec![h, q_dim], fill_bf16_pattern(h * q_dim, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.self_attn.q_norm.weight".into(), SafetensorDtype::F32, vec![hd], fill_f32_bytes(hd, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.self_attn.k_norm.weight".into(), SafetensorDtype::F32, vec![hd], fill_f32_bytes(hd, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.post_attention_layernorm.weight".into(), SafetensorDtype::F32, vec![h], fill_f32_bytes(h, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.mlp.gate_proj.weight".into(), SafetensorDtype::BF16, vec![inter, h], fill_bf16_pattern(inter * h, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.mlp.up_proj.weight".into(), SafetensorDtype::BF16, vec![inter, h], fill_bf16_pattern(inter * h, &mut rng, 0.05)));
    owned.push(("mtp.layers.0.mlp.down_proj.weight".into(), SafetensorDtype::BF16, vec![h, inter], fill_bf16_pattern(h * inter, &mut rng, 0.05)));
    owned.push(("mtp.norm.weight".into(), SafetensorDtype::F32, vec![h], fill_f32_bytes(h, &mut rng, 0.05)));

    let refs: Vec<(&str, SafetensorDtype, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
        .collect();
    SafetensorsFile::from_bytes(encode_safetensors(&refs)).unwrap()
}

fn build_synth_lm_chunks(vk: &VkContext, vocab: usize, h: usize) -> Vec<MixedLmHeadChunk> {
    const MAX_CHUNK_BYTES: usize = 112 * 1024 * 1024;
    let bytes_per_row = (h / 2) + (h / 32) * 2;
    let max_rows = ((MAX_CHUNK_BYTES / bytes_per_row.max(1)) & !15usize).max(16);
    let mut chunks = Vec::new();
    let mut row_start = 0usize;
    let sc_h = f32_to_f16(0.02).to_le_bytes();
    while row_start < vocab {
        let rows = max_rows.min(vocab - row_start);
        let sc_off = q4_g32_scales_offset(rows, h);
        let total = q4_g32_total_bytes(rows, h);
        let mut data = vec![0x88u8; total];
        for b in data[sc_off..].chunks_exact_mut(2) {
            b[0] = sc_h[0];
            b[1] = sc_h[1];
        }
        let mut sb = SlabBuilder::new();
        sb.data = data;
        let slab = sb.upload(vk).unwrap();
        chunks.push(MixedLmHeadChunk {
            slab,
            mat: MatSlice {
                qs_word_off: 0,
                hi1_word_off: 0,
                sc_word_off: (sc_off / 4) as u32,
                rows: rows as u32,
                cols: h as u32,
                kind: MatKind::Q4G32,
                had_log2: 0,
            },
            row_start: row_start as u32,
        });
        row_start += rows;
    }
    chunks
}

fn bench_variant(
    vk: &Arc<VkContext>,
    label: &str,
    is_4b: bool,
    quant_fmt: MtpQuantFormat,
    shortlist_n: usize,
    n_extra_hist: usize,
    kv_lens: &[usize],
    iters: usize,
) {
    let cfg = make_qwen35_cfg(is_4b);
    let h = cfg.hidden_size;
    let max_ctx = kv_lens.iter().copied().max().unwrap_or(1500).max(1500) + 64;
    let st = build_synth_safetensors(&cfg);
    let chunks = build_synth_lm_chunks(vk, cfg.vocab_size, h);

    let t_load = Instant::now();
    let mut drafter = Qwen35MtpVulkanDrafter::from_parts(
        Arc::clone(vk),
        cfg.clone(),
        &st,
        Qwen35TargetHeadGpu::OwnedChunks(chunks),
        Qwen35MtpGpuConfig {
            quant_fmt,
            shortlist_n,
            use_extra_shortlist: n_extra_hist > 0,
        },
        max_ctx,
        4,
    )
    .unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    for i in 0..n_extra_hist {
        drafter.record_history_token((shortlist_n + i * 37) as u32);
    }

    let hidden: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
    let (mut ids, mut probs) = (Vec::new(), Vec::new());

    println!(
        "\n=== {label} (quant={quant_fmt:?}, shortlist={shortlist_n}, extra={n_extra_hist}, load={load_ms:.1} ms, weight={:.2} MiB, kv={:.2} MiB, total={:.2} MiB, est={:.1} MB/tok) [{}] ===",
        drafter.weight_vram_bytes() as f64 / (1024.0 * 1024.0),
        drafter.kv_vram_bytes() as f64 / (1024.0 * 1024.0),
        drafter.total_vram_bytes() as f64 / (1024.0 * 1024.0),
        drafter.estimated_bytes_per_token() as f64 / 1e6,
        read_kgsl_clk(),
    );

    // Measure 256-token batched prompt fill once.
    {
        let p_toks: Vec<u32> = (0..257).map(|i| (i * 19 + 3) as u32).collect();
        let p_hids: Vec<f32> = (0..257 * h).map(|i| ((i as f32) * 0.03).sin() * 0.3).collect();
        // Warmup
        drafter.prefill_prompt(&p_toks, &p_hids, 256).unwrap();
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            drafter.prefill_prompt(&p_toks, &p_hids, 256).unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("  prompt_fill(256): wall med={:.3} ms", median(samples));
    }

    // Re-register extra IDs after prefill_prompt reset.
    let register_extra = |d: &mut Qwen35MtpVulkanDrafter| {
        for i in 0..n_extra_hist {
            d.record_history_token((shortlist_n + i * 37) as u32);
        }
    };

    let prof = vk.is_profiling();
    let commit3_toks = [11u32, 22, 33];
    let mut commit3_hids = Vec::with_capacity(3 * h);
    for _ in 0..3 {
        commit3_hids.extend_from_slice(&hidden);
    }

    for &kv_len in kv_lens {
        // Fill KV to kv_len once.
        let p_toks: Vec<u32> = (0..kv_len + 1).map(|i| (i * 13 + 1) as u32 % 16384).collect();
        let p_hids: Vec<f32> = (0..(kv_len + 1) * h).map(|i| ((i as f32) * 0.05).cos() * 0.25).collect();
        drafter.prefill_prompt(&p_toks, &p_hids, kv_len).unwrap();
        register_extra(&mut drafter);

        println!("-- kv_len={kv_len} --");
        for &k in &[1usize, 3, 5, 8] {
            for _ in 0..3 {
                drafter.rollback(kv_len);
                drafter.draft(42, &hidden, k, &mut ids, &mut probs).unwrap();
            }

            let mut wall_samples = Vec::with_capacity(iters);
            let mut gpu_samples = Vec::with_capacity(iters);
            let mut stage_sums: BTreeMap<&'static str, f64> = BTreeMap::new();

            for _ in 0..iters {
                drafter.rollback(kv_len);
                let t0 = Instant::now();
                drafter.draft(42, &hidden, k, &mut ids, &mut probs).unwrap();
                wall_samples.push(t0.elapsed().as_secs_f64() * 1e3);
                if prof {
                    if let Some((tot_ms, stages)) = drafter.last_profile() {
                        gpu_samples.push(*tot_ms);
                        for &(name, ms) in stages {
                            *stage_sums.entry(name).or_insert(0.0) += ms;
                        }
                    }
                }
            }

            let med_wall = median(wall_samples.clone());
            let mean_wall = wall_samples.iter().sum::<f64>() / wall_samples.len() as f64;
            if prof && !gpu_samples.is_empty() {
                let med_gpu = median(gpu_samples);
                println!(
                    "  k={k}: wall med={med_wall:.3} ms ({:.3} ms/tok) mean={mean_wall:.3} ms | gpu med={med_gpu:.3} ms ({:.3} ms/tok)",
                    med_wall / k as f64,
                    med_gpu / k as f64
                );
                let mut parts: Vec<String> = Vec::new();
                for (name, sum_ms) in &stage_sums {
                    let avg = *sum_ms / iters as f64;
                    parts.push(format!("{name}={avg:.3}ms"));
                }
                println!("       stages (mean over {iters} runs): {}", parts.join("  "));
            } else {
                println!(
                    "  k={k}: wall med={med_wall:.3} ms ({:.3} ms/tok) mean={mean_wall:.3} ms ({:.3} ms/tok)",
                    med_wall / k as f64,
                    mean_wall / k as f64
                );
            }
        }

        // Also report batched commit(3) + draft(k=3) in ONE submit at kv_len=512.
        if kv_len == 512 {
            let mut wall_c = Vec::with_capacity(iters);
            let mut gpu_c = Vec::with_capacity(iters);
            for _ in 0..iters {
                drafter.rollback(kv_len);
                let t0 = Instant::now();
                drafter.commit(&commit3_toks, &commit3_hids).unwrap();
                drafter.draft(42, &hidden, 3, &mut ids, &mut probs).unwrap();
                wall_c.push(t0.elapsed().as_secs_f64() * 1e3);
                if prof {
                    if let Some((tot_ms, _)) = drafter.last_profile() {
                        gpu_c.push(*tot_ms);
                    }
                }
            }
            if prof && !gpu_c.is_empty() {
                println!(
                    "  commit(3)+draft(3) [1 submit]: wall med={:.3} ms | gpu med={:.3} ms",
                    median(wall_c),
                    median(gpu_c)
                );
            } else {
                println!("  commit(3)+draft(3) [1 submit]: wall med={:.3} ms", median(wall_c));
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_sel = "both".to_string();
    let mut quant_sel = "both".to_string();
    let mut shortlist_sel = "both".to_string();
    let mut extra_n = 128usize;
    let mut iters = 20usize;
    let mut kv_lens = vec![64usize, 512, 1500];

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_sel = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            "--quant" if i + 1 < args.len() => {
                quant_sel = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            "--shortlist" if i + 1 < args.len() => {
                shortlist_sel = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            "--extra" if i + 1 < args.len() => {
                extra_n = args[i + 1].parse().unwrap_or(128);
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(20);
                i += 2;
            }
            "--kv-len" if i + 1 < args.len() => {
                kv_lens = args[i + 1]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let vk = Arc::new(VkContext::new().expect("Vulkan init failed"));
    println!(
        "vk_mtp_qwen35_bench: device='{}' is_uma={} profiling={} {}",
        vk.device_name,
        vk.is_uma,
        vk.is_profiling(),
        read_kgsl_clk()
    );

    let models: Vec<(&str, bool)> = match model_sel.as_str() {
        "2b" => vec![("Qwen3.5-2B", false)],
        "4b" => vec![("Qwen3.5-4B", true)],
        _ => vec![("Qwen3.5-2B", false), ("Qwen3.5-4B", true)],
    };
    let quants: Vec<MtpQuantFormat> = match quant_sel.as_str() {
        "q4" => vec![MtpQuantFormat::Q4G32],
        "q8" => vec![MtpQuantFormat::Q8G32],
        _ => vec![MtpQuantFormat::Q4G32, MtpQuantFormat::Q8G32],
    };
    let shortlists: Vec<usize> = match shortlist_sel.as_str() {
        "32k" | "32768" => vec![32_768],
        "64k" | "65536" => vec![65_536],
        _ => vec![32_768, 65_536],
    };

    for (label, is_4b) in models {
        for &q in &quants {
            for &sl in &shortlists {
                bench_variant(&vk, label, is_4b, q, sl, extra_n, &kv_lens, iters);
            }
        }
    }
}
