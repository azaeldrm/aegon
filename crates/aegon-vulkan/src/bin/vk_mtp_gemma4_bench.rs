//! Standalone GPU Gemma 4 MTP drafter benchmark (`vk_mtp_gemma4_bench`).
//!
//! Requires zero model files: synthesizes exact Gemma 4 E2B (`bh=1536`) and E4B (`bh=2560`)
//! drafter shapes (`vocab=262144, centroids=2048, top_k=32, h=256, inter=2048, 4 layers`),
//! realistic multi-chunk Q4_G32 target embedding slabs, and Q8_G32 target KV buffers, then
//! reports latency for `k = 1, 3, 5, 8` (plus per-stage GPU timestamps when `AEGON_VK_PROFILE=1`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::LayerType;
use aegon_core::mtp_weights::{SafetensorDtype, SafetensorsFile, encode_safetensors};
use aegon_core::quant::{f32_to_f16, q4_g32_scales_offset, q4_g32_total_bytes};
use aegon_cpu::mtp_gemma4::Gemma4MtpConfig;
use aegon_vulkan::gemma4_vk::{Gemma4MtpKvLayerLayout, Gemma4MtpKvLayout};
use aegon_vulkan::mtp_gemma4_vk::{Gemma4MtpVulkanDrafter, MtpHeadFormat, TargetEmbedGpu};
use aegon_vulkan::ops::SlabBuilder;
use aegon_vulkan::vk::{MatKind, MatSlice, MixedLmHeadChunk, VkBuf, VkContext};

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
    // Fill 4096-elem pattern and tile quickly so 64M elements build in ~20 ms on phone CPU.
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

fn fill_f32_bytes(n: usize, rng: &mut Rng, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        out.extend_from_slice(&(rng.f32(scale) + bias).to_le_bytes());
    }
    out
}

fn make_gemma4_cfg(backbone_hidden_size: usize) -> Gemma4MtpConfig {
    Gemma4MtpConfig {
        backbone_hidden_size,
        hidden_size: 256,
        intermediate_size: 2048,
        vocab_size: 262_144,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 1,
        head_dim: 256,
        global_head_dim: 512,
        sliding_window: 512,
        rms_norm_eps: 1e-6,
        rope_theta_sliding: 10_000.0,
        rope_theta_full: 1_000_000.0,
        partial_rotary_factor_full: 0.25,
        layer_types: vec![
            LayerType::Sliding,
            LayerType::Sliding,
            LayerType::Sliding,
            LayerType::Full,
        ],
        use_ordered_embeddings: true,
        num_centroids: 2048,
        centroid_intermediate_top_k: 32,
    }
}

fn build_synth_safetensors(cfg: &Gemma4MtpConfig) -> SafetensorsFile {
    let mut rng = Rng::new(0xA360_1234 ^ cfg.backbone_hidden_size as u64);
    let h = cfg.hidden_size;
    let bh = cfg.backbone_hidden_size;
    let inter = cfg.intermediate_size;
    let vocab = cfg.vocab_size;

    let mut owned: Vec<(String, SafetensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    owned.push((
        "pre_projection.weight".into(),
        SafetensorDtype::BF16,
        vec![h, 2 * bh],
        fill_bf16_pattern(h * 2 * bh, &mut rng, 0.08),
    ));
    owned.push((
        "post_projection.weight".into(),
        SafetensorDtype::BF16,
        vec![bh, h],
        fill_bf16_pattern(bh * h, &mut rng, 0.08),
    ));
    owned.push((
        "model.norm.weight".into(),
        SafetensorDtype::F32,
        vec![h],
        fill_f32_bytes(h, &mut rng, 0.05, 1.0),
    ));
    owned.push((
        "model.embed_tokens.weight".into(),
        SafetensorDtype::BF16,
        vec![vocab, h],
        fill_bf16_pattern(vocab * h, &mut rng, 0.2),
    ));

    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        let hd = cfg.layer_head_dim(l);
        let q_dim = cfg.num_attention_heads * hd;
        owned.push((
            format!("{p}.input_layernorm.weight"),
            SafetensorDtype::F32,
            vec![h],
            fill_f32_bytes(h, &mut rng, 0.05, 1.0),
        ));
        owned.push((
            format!("{p}.self_attn.q_proj.weight"),
            SafetensorDtype::BF16,
            vec![q_dim, h],
            fill_bf16_pattern(q_dim * h, &mut rng, 0.08),
        ));
        owned.push((
            format!("{p}.self_attn.q_norm.weight"),
            SafetensorDtype::F32,
            vec![hd],
            fill_f32_bytes(hd, &mut rng, 0.05, 1.0),
        ));
        owned.push((
            format!("{p}.self_attn.o_proj.weight"),
            SafetensorDtype::BF16,
            vec![h, q_dim],
            fill_bf16_pattern(h * q_dim, &mut rng, 0.08),
        ));
        owned.push((
            format!("{p}.post_attention_layernorm.weight"),
            SafetensorDtype::F32,
            vec![h],
            fill_f32_bytes(h, &mut rng, 0.05, 1.0),
        ));
        owned.push((
            format!("{p}.pre_feedforward_layernorm.weight"),
            SafetensorDtype::F32,
            vec![h],
            fill_f32_bytes(h, &mut rng, 0.05, 1.0),
        ));
        owned.push((
            format!("{p}.mlp.gate_proj.weight"),
            SafetensorDtype::BF16,
            vec![inter, h],
            fill_bf16_pattern(inter * h, &mut rng, 0.08),
        ));
        owned.push((
            format!("{p}.mlp.up_proj.weight"),
            SafetensorDtype::BF16,
            vec![inter, h],
            fill_bf16_pattern(inter * h, &mut rng, 0.08),
        ));
        owned.push((
            format!("{p}.mlp.down_proj.weight"),
            SafetensorDtype::BF16,
            vec![h, inter],
            fill_bf16_pattern(h * inter, &mut rng, 0.08),
        ));
        owned.push((
            format!("{p}.post_feedforward_layernorm.weight"),
            SafetensorDtype::F32,
            vec![h],
            fill_f32_bytes(h, &mut rng, 0.05, 1.0),
        ));
        owned.push((
            format!("{p}.layer_scalar"),
            SafetensorDtype::F32,
            vec![1],
            1.0f32.to_le_bytes().to_vec(),
        ));
    }

    owned.push((
        "masked_embedding.centroids.weight".into(),
        SafetensorDtype::BF16,
        vec![cfg.num_centroids, h],
        fill_bf16_pattern(cfg.num_centroids * h, &mut rng, 0.2),
    ));
    let mut ord = Vec::with_capacity(vocab * 4);
    for i in 0..vocab as u32 {
        ord.extend_from_slice(&i.to_le_bytes());
    }
    owned.push((
        "masked_embedding.token_ordering".into(),
        SafetensorDtype::I32,
        vec![vocab],
        ord,
    ));

    let refs: Vec<(&str, SafetensorDtype, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
        .collect();
    SafetensorsFile::from_bytes(encode_safetensors(&refs)).unwrap()
}

fn build_synth_target_embed_chunks(vk: &VkContext, vocab: usize, bh: usize) -> Vec<MixedLmHeadChunk> {
    const MAX_CHUNK_BYTES: usize = 112 * 1024 * 1024;
    let bytes_per_row = (bh / 2) + (bh / 32) * 2;
    let max_rows = ((MAX_CHUNK_BYTES / bytes_per_row.max(1)) & !15usize).max(16);
    let mut chunks = Vec::new();
    let mut row_start = 0usize;
    let sc_h = f32_to_f16(0.02).to_le_bytes();
    while row_start < vocab {
        let rows = max_rows.min(vocab - row_start);
        let sc_off = q4_g32_scales_offset(rows, bh);
        let total = q4_g32_total_bytes(rows, bh);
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
                cols: bh as u32,
                kind: MatKind::Q4G32,
                had_log2: 0,
            },
            row_start: row_start as u32,
        });
        row_start += rows;
    }
    chunks
}

fn build_synth_kv(vk: &VkContext, cfg: &Gemma4MtpConfig, max_ctx: usize) -> (VkBuf, Gemma4MtpKvLayout) {
    let n_kv = cfg.num_key_value_heads;
    let sl_cap = (cfg.sliding_window + 128).min(max_ctx);
    let fl_cap = max_ctx;
    let sl_stride = n_kv * cfg.head_dim;
    let fl_stride = n_kv * cfg.global_head_dim;

    let sl_q8_w = sl_cap * (sl_stride / 4);
    let sl_sc_w = sl_cap * (sl_stride / 64);
    let fl_q8_w = fl_cap * (fl_stride / 4);
    let fl_sc_w = fl_cap * (fl_stride / 64);

    let sl_k_q8 = 0u32;
    let sl_k_sc = sl_k_q8 + sl_q8_w as u32;
    let sl_v_q8 = sl_k_sc + sl_sc_w as u32;
    let sl_v_sc = sl_v_q8 + sl_q8_w as u32;
    let fl_k_q8 = sl_v_sc + sl_sc_w as u32;
    let fl_k_sc = fl_k_q8 + fl_q8_w as u32;
    let fl_v_q8 = fl_k_sc + fl_sc_w as u32;
    let fl_v_sc = fl_v_q8 + fl_q8_w as u32;
    let total_w = (fl_v_sc + fl_sc_w as u32) as usize;

    let mut words = vec![0x1122_3344u32; total_w];
    let amax_pair = {
        let h = f32_to_f16(0.25) as u32;
        h | (h << 16)
    };
    for &(off, len) in &[
        (sl_k_sc as usize, sl_sc_w),
        (sl_v_sc as usize, sl_sc_w),
        (fl_k_sc as usize, fl_sc_w),
        (fl_v_sc as usize, fl_sc_w),
    ] {
        for w in &mut words[off..off + len] {
            *w = amax_pair;
        }
    }
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in &words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let kv_buf = vk.upload_device_buffer(&bytes).unwrap();
    let layout = Gemma4MtpKvLayout {
        sliding: Gemma4MtpKvLayerLayout {
            k_q8_off: sl_k_q8,
            k_sc_off: sl_k_sc,
            v_q8_off: sl_v_q8,
            v_sc_off: sl_v_sc,
            kv_cap: sl_cap as u32,
            head_dim: cfg.head_dim as u32,
            n_kv_heads: n_kv as u32,
        },
        full: Gemma4MtpKvLayerLayout {
            k_q8_off: fl_k_q8,
            k_sc_off: fl_k_sc,
            v_q8_off: fl_v_q8,
            v_sc_off: fl_v_sc,
            kv_cap: fl_cap as u32,
            head_dim: cfg.global_head_dim as u32,
            n_kv_heads: n_kv as u32,
        },
        sliding_window: cfg.sliding_window as u32,
    };
    (kv_buf, layout)
}

fn bench_variant(
    vk: &Arc<VkContext>,
    label: &str,
    bh: usize,
    head_fmt: MtpHeadFormat,
    kv_lens: &[usize],
    iters: usize,
) {
    let cfg = make_gemma4_cfg(bh);
    let max_ctx = kv_lens.iter().copied().max().unwrap_or(1500).max(1500) + 64;
    let st = build_synth_safetensors(&cfg);
    let chunks = build_synth_target_embed_chunks(vk, cfg.vocab_size, bh);
    let (kv_buf, kv_layout) = build_synth_kv(vk, &cfg, max_ctx);

    let t_load = Instant::now();
    let mut drafter = Gemma4MtpVulkanDrafter::from_parts(
        Arc::clone(vk),
        cfg.clone(),
        &st,
        TargetEmbedGpu::OwnedChunks(chunks),
        kv_layout,
        head_fmt,
        4,
    )
    .unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let hidden: Vec<f32> = (0..bh).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
    let (mut ids, mut probs) = (Vec::new(), Vec::new());

    println!(
        "\n=== {label} (bh={bh}, head={head_fmt:?}, load={load_ms:.1} ms, weight={:.2} MiB, head={:.2} MiB, total={:.2} MiB) [{}] ===",
        drafter.weight_vram_bytes() as f64 / (1024.0 * 1024.0),
        drafter.head_vram_bytes() as f64 / (1024.0 * 1024.0),
        drafter.total_vram_bytes() as f64 / (1024.0 * 1024.0),
        read_kgsl_clk(),
    );

    let prof = vk.is_profiling();
    for &kv_len in kv_lens {
        println!("-- kv_len={kv_len} --");
        for &k in &[1usize, 3, 5, 8] {
            // Warmup
            for _ in 0..3 {
                drafter
                    .draft_with_kv(42, &hidden, k, &kv_buf, kv_len, &mut ids, &mut probs)
                    .unwrap();
            }

            let mut wall_samples = Vec::with_capacity(iters);
            let mut gpu_samples = Vec::with_capacity(iters);
            let mut stage_sums: BTreeMap<&'static str, f64> = BTreeMap::new();

            for _ in 0..iters {
                let t0 = Instant::now();
                drafter
                    .draft_with_kv(42, &hidden, k, &kv_buf, kv_len, &mut ids, &mut probs)
                    .unwrap();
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
    }

    vk.free_buffer(kv_buf);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_sel = "both".to_string();
    let mut head_sel = std::env::var("AEGON_MTP_HEAD").unwrap_or_else(|_| "q8".to_string());
    let mut iters = 25usize;
    let mut kv_lens = vec![64usize, 512, 1500];

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_sel = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            "--head" if i + 1 < args.len() => {
                head_sel = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(25);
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
        "vk_mtp_gemma4_bench: device='{}' is_uma={} profiling={} {}",
        vk.device_name,
        vk.is_uma,
        vk.is_profiling(),
        read_kgsl_clk()
    );

    let heads: Vec<MtpHeadFormat> = match head_sel.as_str() {
        "bf16" | "bf16_split" => vec![MtpHeadFormat::Bf16Split],
        "both" => vec![MtpHeadFormat::Q8G32, MtpHeadFormat::Bf16Split],
        _ => vec![MtpHeadFormat::Q8G32],
    };

    let models: Vec<(&str, usize)> = match model_sel.as_str() {
        "e2b" => vec![("Gemma4-E2B", 1536)],
        "e4b" => vec![("Gemma4-E4B", 2560)],
        _ => vec![("Gemma4-E2B", 1536), ("Gemma4-E4B", 2560)],
    };

    for (label, bh) in models {
        for &hf in &heads {
            bench_variant(&vk, label, bh, hf, &kv_lens, iters);
        }
    }
}
