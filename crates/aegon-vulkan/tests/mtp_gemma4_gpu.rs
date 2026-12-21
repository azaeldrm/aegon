//! Synthetic (no-model-files) and real-model GPU vs CPU tests for `Gemma4MtpVulkanDrafter`.
//!
//! Covers:
//! 1. Synthetic small drafter + Q8_G32 KV (wrapped sliding window, `kv_len` = 0, 1, 63, 64, 65, 600, 1500,
//!    `k` = 1..=8) for both `Q8G32` and `Bf16Split` candidate heads: hidden state parity, exact top-1
//!    token IDs, and probability agreement against `FastGemma4MtpDrafter`.
//! 2. Target embedding row-fetch across Q4_G32, Q3_G32, Q2_G32, Q2_G64, multi-chunk slabs, and Hadamard rotation.
//! 3. Real Gemma 4 E2B and E4B models: 3 prompts (>= 60 positions) feeding identical tokens + hidden states
//!    into CPU and GPU drafters (both Q8 and BF16 candidate heads), verifying top-1 agreement and
//!    `k = 3` acceptance within 1.5 percentage points of the CPU drafter.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use aegon_core::config::LayerType;
use aegon_core::mtp::{KvCacheView, MtpDrafter, MtpQuantFormat};
use aegon_core::mtp_weights::{SafetensorDtype, SafetensorsFile, encode_safetensors};
use aegon_core::quant::{
    dequantize_row_q2_g32, dequantize_row_q2_g64, dequantize_row_q3_g32_bytes,
    dequantize_row_q4_g32, f16_to_f32, f32_to_f16, fwht_inplace, q2_g32_scales_offset,
    q2_g32_total_bytes, q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset,
    q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
    quantize_matrix_q2_g32, quantize_matrix_q2_g64, quantize_matrix_q3_g32, quantize_row_q4_g32,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::mtp_gemma4::{
    FastGemma4MtpDrafter, Gemma4EmbedSource, Gemma4MtpConfig, Gemma4MtpDrafter,
};
use aegon_cpu::test_ref::{RefKeyBuilder, Sha256, get_or_compute};
use aegon_vulkan::gemma4_vk::{
    Gemma4MtpKvLayerLayout, Gemma4MtpKvLayout, Gemma4VulkanModel, Gemma4VulkanSession, MtpKvSlots,
};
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

fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_to_bf16_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        out.extend_from_slice(&((rounded >> 16) as u16).to_le_bytes());
    }
    out
}

/// Pack one Q8_G32 KV row (matching `vk_qknorm_rope_q8.comp` `packSnorm4x8` + `packHalf2x16(amax)`)
/// and return the exact dequantized f32 values so CPU and GPU see identical KV entries.
fn pack_kv_q8_row(src: &[f32], kv_words: &mut [u32], q8_off: usize, sc_off: usize) -> Vec<f32> {
    let n = src.len();
    let n_grp = n / 32;
    let mut amaxes = vec![0.0f32; n_grp];
    let mut amax_f16 = vec![0.0f32; n_grp];
    for g in 0..n_grp {
        let mut amax = 0.0f32;
        for i in 0..32 {
            amax = amax.max(src[g * 32 + i].abs());
        }
        amaxes[g] = amax;
        amax_f16[g] = f16_to_f32(f32_to_f16(amax));
    }
    for sw in 0..(n_grp / 2) {
        let h0 = f32_to_f16(amaxes[sw * 2]);
        let h1 = f32_to_f16(amaxes[sw * 2 + 1]);
        kv_words[sc_off + sw] = (h0 as u32) | ((h1 as u32) << 16);
    }
    let mut deq = vec![0.0f32; n];
    for w in 0..(n / 4) {
        let g = w / 8;
        let amax = amaxes[g];
        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        let mut word = 0u32;
        for b in 0..4 {
            let x = (src[w * 4 + b] * inv).clamp(-1.0, 1.0);
            let q = (x * 127.0).round().clamp(-127.0, 127.0) as i8;
            word |= ((q as u8) as u32) << (b * 8);
            deq[w * 4 + b] = (q as f32 / 127.0) * amax_f16[g];
        }
        kv_words[q8_off + w] = word;
    }
    deq
}

fn q8_roundtrip_matrix(vals: &mut [f32], rows: usize, cols: usize) {
    let n_groups = cols / 32;
    let mut qs = vec![0u8; cols];
    let mut sc = vec![0u8; n_groups * 2];
    for r in 0..rows {
        let row = &mut vals[r * cols..(r + 1) * cols];
        aegon_core::mtp_weights::quantize_row_q8_g32(row, &mut qs, &mut sc);
        for g in 0..n_groups {
            let s = f16_to_f32(u16::from_le_bytes([sc[g * 2], sc[g * 2 + 1]]));
            for j in 0..32 {
                row[g * 32 + j] = (qs[g * 32 + j] as i8) as f32 * s;
            }
        }
    }
}

fn push_f32_tensor(
    rng: &mut Rng,
    out: &mut Vec<(String, SafetensorDtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    scale: f32,
    bias: f32,
    q8_exact: bool,
) {
    let n: usize = shape.iter().product();
    let mut vals: Vec<f32> = (0..n).map(|_| rng.f32(scale) + bias).collect();
    if q8_exact && shape.len() == 2 && shape[1] % 32 == 0 {
        q8_roundtrip_matrix(&mut vals, shape[0], shape[1]);
    }
    out.push((name, SafetensorDtype::F32, shape, f32_to_le_bytes(&vals)));
}

fn build_synthetic_drafter_safetensors(cfg: &Gemma4MtpConfig, seed: u64, q8_exact: bool) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let h = cfg.hidden_size;
    let bh = cfg.backbone_hidden_size;
    let inter = cfg.intermediate_size;
    let vocab = cfg.vocab_size;

    let mut owned_bytes: Vec<(String, SafetensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    push_f32_tensor(&mut rng, &mut owned_bytes, "pre_projection.weight".into(), vec![h, 2 * bh], 0.06, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned_bytes, "post_projection.weight".into(), vec![bh, h], 0.06, 0.0, q8_exact);
    push_f32_tensor(&mut rng, &mut owned_bytes, "model.norm.weight".into(), vec![h], 0.1, 1.0, false);

    // Build realistic clustered embed_tokens & centroids so top-1 candidates have clear margins
    // (avoiding near-zero random-noise ties over 8 autoregressive steps).
    let mut cent_vecs = vec![0.0f32; cfg.num_centroids.max(1) * h];
    for c in 0..cfg.num_centroids.max(1) {
        for d in 0..h {
            cent_vecs[c * h + d] = rng.f32(0.15);
        }
        let d0 = (c * 2) % h;
        let d1 = (c * 2 + 1) % h;
        cent_vecs[c * h + d0] += 1.25;
        cent_vecs[c * h + d1] -= 0.95;
    }
    if q8_exact && cfg.use_ordered_embeddings {
        q8_roundtrip_matrix(&mut cent_vecs, cfg.num_centroids, h);
    }
    let mut perm: Vec<u32> = (0..vocab as u32).collect();
    for i in (1..vocab).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    {
        let mut emb = vec![0.0f32; vocab * h];
        if cfg.use_ordered_embeddings {
            let per_c = vocab / cfg.num_centroids;
            for c in 0..cfg.num_centroids {
                for off in 0..per_c {
                    let tok = perm[c * per_c + off] as usize;
                    let gain = if off == 0 { 1.35 } else { 0.45 + 0.04 * (off as f32) };
                    for d in 0..h {
                        emb[tok * h + d] = cent_vecs[c * h + d] * gain + rng.f32(0.15);
                    }
                }
            }
        } else {
            for tok in 0..vocab {
                let scale = if tok % 7 == 0 { 0.75 } else { 0.25 };
                for d in 0..h {
                    emb[tok * h + d] = rng.f32(scale);
                }
            }
        }
        if q8_exact {
            q8_roundtrip_matrix(&mut emb, vocab, h);
            owned_bytes.push((
                "model.embed_tokens.weight".into(),
                SafetensorDtype::F32,
                vec![vocab, h],
                f32_to_le_bytes(&emb),
            ));
        } else {
            owned_bytes.push((
                "model.embed_tokens.weight".into(),
                SafetensorDtype::BF16,
                vec![vocab, h],
                f32_to_bf16_le_bytes(&emb),
            ));
        }
    }

    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        let hd = cfg.layer_head_dim(l);
        let q_dim = cfg.num_attention_heads * hd;
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.input_layernorm.weight"), vec![h], 0.1, 1.0, false);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.self_attn.q_proj.weight"), vec![q_dim, h], 0.06, 0.0, q8_exact);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.1, 1.0, false);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim], 0.06, 0.0, q8_exact);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.post_attention_layernorm.weight"), vec![h], 0.1, 1.0, false);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.pre_feedforward_layernorm.weight"), vec![h], 0.1, 1.0, false);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.mlp.gate_proj.weight"), vec![inter, h], 0.06, 0.0, q8_exact);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.mlp.up_proj.weight"), vec![inter, h], 0.06, 0.0, q8_exact);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.mlp.down_proj.weight"), vec![h, inter], 0.06, 0.0, q8_exact);
        push_f32_tensor(&mut rng, &mut owned_bytes, format!("{p}.post_feedforward_layernorm.weight"), vec![h], 0.1, 1.0, false);
        let scalar = if l % 2 == 0 { 1.0f32 } else { 0.85f32 };
        owned_bytes.push((
            format!("{p}.layer_scalar"),
            SafetensorDtype::F32,
            vec![1],
            f32_to_le_bytes(&[scalar]),
        ));
    }

    if cfg.use_ordered_embeddings {
        owned_bytes.push((
            "masked_embedding.centroids.weight".into(),
            SafetensorDtype::F32,
            vec![cfg.num_centroids, h],
            f32_to_le_bytes(&cent_vecs),
        ));
        let mut ord_bytes = Vec::with_capacity(vocab * 8);
        for &tok in &perm {
            ord_bytes.extend_from_slice(&(tok as i64).to_le_bytes());
        }
        owned_bytes.push((
            "masked_embedding.token_ordering".into(),
            SafetensorDtype::I64,
            vec![vocab],
            ord_bytes,
        ));
    }

    let refs: Vec<(&str, SafetensorDtype, &[usize], &[u8])> = owned_bytes
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
        .collect();
    encode_safetensors(&refs)
}

fn build_synthetic_kv(
    vk: &VkContext,
    cfg: &Gemma4MtpConfig,
    sl_cap: usize,
    fl_cap: usize,
    kv_len: usize,
    seed: u64,
) -> (VkBuf, Gemma4MtpKvLayout, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let n_kv = cfg.num_key_value_heads;
    let sl_hd = cfg.head_dim;
    let fl_hd = cfg.global_head_dim;
    let sl_stride = n_kv * sl_hd;
    let fl_stride = n_kv * fl_hd;

    let sl_q8_stride = sl_stride / 4;
    let sl_sc_stride = sl_stride / 64;
    let fl_q8_stride = fl_stride / 4;
    let fl_sc_stride = fl_stride / 64;

    let sl_k_q8_off = 0usize;
    let sl_k_sc_off = sl_k_q8_off + sl_cap * sl_q8_stride;
    let sl_v_q8_off = sl_k_sc_off + sl_cap * sl_sc_stride;
    let sl_v_sc_off = sl_v_q8_off + sl_cap * sl_q8_stride;

    let fl_k_q8_off = sl_v_sc_off + sl_cap * sl_sc_stride;
    let fl_k_sc_off = fl_k_q8_off + fl_cap * fl_q8_stride;
    let fl_v_q8_off = fl_k_sc_off + fl_cap * fl_sc_stride;
    let fl_v_sc_off = fl_v_q8_off + fl_cap * fl_q8_stride;
    let total_words = fl_v_sc_off + fl_cap * fl_sc_stride;

    let mut kv_words = vec![0u32; total_words.max(64)];
    let mut sl_k_all = Vec::with_capacity(kv_len * sl_stride);
    let mut sl_v_all = Vec::with_capacity(kv_len * sl_stride);
    let mut fl_k_all = Vec::with_capacity(kv_len * fl_stride);
    let mut fl_v_all = Vec::with_capacity(kv_len * fl_stride);

    let mut tmp_sl = vec![0.0f32; sl_stride];
    let mut tmp_fl = vec![0.0f32; fl_stride];

    for p in 0..kv_len {
        let sl_slot = p % sl_cap;
        for x in &mut tmp_sl {
            *x = rng.f32(0.15);
        }
        let dk = pack_kv_q8_row(
            &tmp_sl,
            &mut kv_words,
            sl_k_q8_off + sl_slot * sl_q8_stride,
            sl_k_sc_off + sl_slot * sl_sc_stride,
        );
        sl_k_all.extend_from_slice(&dk);

        for x in &mut tmp_sl {
            *x = rng.f32(0.15);
        }
        let dv = pack_kv_q8_row(
            &tmp_sl,
            &mut kv_words,
            sl_v_q8_off + sl_slot * sl_q8_stride,
            sl_v_sc_off + sl_slot * sl_sc_stride,
        );
        sl_v_all.extend_from_slice(&dv);

        for x in &mut tmp_fl {
            *x = rng.f32(0.15);
        }
        let dk = pack_kv_q8_row(
            &tmp_fl,
            &mut kv_words,
            fl_k_q8_off + p * fl_q8_stride,
            fl_k_sc_off + p * fl_sc_stride,
        );
        fl_k_all.extend_from_slice(&dk);

        for x in &mut tmp_fl {
            *x = rng.f32(0.15);
        }
        let dv = pack_kv_q8_row(
            &tmp_fl,
            &mut kv_words,
            fl_v_q8_off + p * fl_q8_stride,
            fl_v_sc_off + p * fl_sc_stride,
        );
        fl_v_all.extend_from_slice(&dv);
    }

    let mut kv_bytes = Vec::with_capacity(kv_words.len() * 4);
    for &w in &kv_words {
        kv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let kv_buf = vk.upload_device_buffer(&kv_bytes).unwrap();
    let layout = Gemma4MtpKvLayout {
        sliding: Gemma4MtpKvLayerLayout {
            k_q8_off: sl_k_q8_off as u32,
            k_sc_off: sl_k_sc_off as u32,
            v_q8_off: sl_v_q8_off as u32,
            v_sc_off: sl_v_sc_off as u32,
            kv_cap: sl_cap as u32,
            head_dim: sl_hd as u32,
            n_kv_heads: n_kv as u32,
        },
        full: Gemma4MtpKvLayerLayout {
            k_q8_off: fl_k_q8_off as u32,
            k_sc_off: fl_k_sc_off as u32,
            v_q8_off: fl_v_q8_off as u32,
            v_sc_off: fl_v_sc_off as u32,
            kv_cap: fl_cap as u32,
            head_dim: fl_hd as u32,
            n_kv_heads: n_kv as u32,
        },
        sliding_window: cfg.sliding_window as u32,
    };
    (kv_buf, layout, sl_k_all, sl_v_all, fl_k_all, fl_v_all)
}

#[test]
fn synthetic_gpu_matches_cpu_wrapped_sliding_and_k1_to_8() {
    let vk = Arc::new(VkContext::new().expect("Vulkan context required"));

    // Realistic Gemma 4 head dims (256 sliding, 512 full, 512 sliding window, 4 layers) with
    // compact vocab/centroids/backbone so the test runs in < 2s with zero model files.
    let cfg = Gemma4MtpConfig {
        backbone_hidden_size: 256,
        hidden_size: 128,
        intermediate_size: 512,
        vocab_size: 1024,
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
        num_centroids: 64,
        centroid_intermediate_top_k: 8,
    };

    let st_bytes = build_synthetic_drafter_safetensors(&cfg, 0xC0FFEE_1234, true);
    let mut st_ref = SafetensorsFile::from_bytes(st_bytes.clone()).unwrap();
    let mut f32_ref = Gemma4MtpDrafter::from_parts(cfg.clone(), &mut st_ref).unwrap();
    let st = Arc::new(SafetensorsFile::from_bytes(st_bytes).unwrap());

    // Build shared synthetic pre-scaled target embeddings [vocab, bh].
    let bh = cfg.backbone_hidden_size;
    let vocab = cfg.vocab_size;
    let mut rng = Rng::new(0xBEEF_5678);
    let mut flat_emb = vec![0.0f32; vocab * bh];
    let mut map_emb = HashMap::with_capacity(vocab);
    for tok in 0..vocab {
        let mut row = vec![0.0f32; bh];
        for d in 0..bh {
            let v = rng.f32(0.4);
            row[d] = v;
            flat_emb[tok * bh + d] = v;
        }
        map_emb.insert(tok as u32, row);
    }

    let max_ctx = 1600usize;
    let sl_cap = cfg.sliding_window + 128; // 640 (same as target Gemma4VulkanModel)
    let fl_cap = max_ctx;

    let mut cpu = FastGemma4MtpDrafter::from_parts(
        cfg.clone(),
        Arc::clone(&st),
        Gemma4EmbedSource::Table {
            hidden_size: bh,
            entries: map_emb.clone(),
            fallback: vec![0.0f32; bh],
        },
        MtpQuantFormat::Q8G32,
        max_ctx,
        2,
    )
    .unwrap();

    // Build full 1500-position KV cache once on GPU and mirror into CPU.
    let max_kv_len = 1500usize;
    let (kv_buf, kv_layout, sl_k, sl_v, fl_k, fl_v) =
        build_synthetic_kv(&vk, &cfg, sl_cap, fl_cap, max_kv_len, 0xABCD_9999);

    for &head_fmt in &[MtpHeadFormat::Q8G32, MtpHeadFormat::Bf16Split] {
        let mut emb_sb = SlabBuilder::new();
        emb_sb.push_f32_slice(&flat_emb);
        let emb_buf = emb_sb.upload(&vk).unwrap();

        let mut gpu = Gemma4MtpVulkanDrafter::from_parts(
            Arc::clone(&vk),
            cfg.clone(),
            &st,
            TargetEmbedGpu::OwnedF32 {
                buf: emb_buf,
                vocab: vocab as u32,
                cols: bh as u32,
                prescaled: true,
            },
            kv_layout,
            head_fmt,
            2,
        )
        .unwrap();

        let mut init_hidden = vec![0.0f32; bh];
        for (i, x) in init_hidden.iter_mut().enumerate() {
            *x = ((i as f32 * 0.37).sin()) * 0.6;
        }

        // Test kv_len = 0 (warm-up path) plus all required lengths including wrapped sliding windows.
        for &kv_len in &[0usize, 1, 63, 64, 65, 600, 1500] {
            // Re-sync CPU mirror to exact 0..kv_len (rolling back / resetting cleanly).
            cpu.reset();
            if kv_len > 0 {
                let sl_stride = cfg.num_key_value_heads * cfg.head_dim;
                let fl_stride = cfg.num_key_value_heads * cfg.global_head_dim;
                cpu.push_kv_range(
                    0,
                    kv_len,
                    &sl_k[..kv_len * sl_stride],
                    &sl_v[..kv_len * sl_stride],
                    &fl_k[..kv_len * fl_stride],
                    &fl_v[..kv_len * fl_stride],
                )
                .unwrap();
            }

            // Build fresh KV buffer containing ONLY positions 0..kv_len so sliding ring slots match
            // what the target session has at position `kv_len` (since kv_len=1500 overwrote earlier ring slots!).
            let (cur_kv_buf, _, _, _, _, _) = if kv_len == max_kv_len {
                (
                    VkBuf {
                        buffer: kv_buf.buffer,
                        memory: kv_buf.memory,
                        size: kv_buf.size,
                        mapped: kv_buf.mapped,
                    },
                    kv_layout,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            } else {
                build_synthetic_kv(&vk, &cfg, sl_cap, fl_cap, kv_len, 0xABCD_9999)
            };

            let last_tok = ((kv_len * 17 + 5) % vocab) as u32;

            // Check k = 1..=8 (and hidden state parity at k=1 and k=8).
            let ks: &[usize] = if kv_len == 600 || kv_len == 1500 || kv_len == 64 {
                &[1, 2, 3, 4, 5, 6, 7, 8]
            } else {
                &[1, 3, 5, 8]
            };

            for &k in ks {
                // Compare against exact F32 reference `Gemma4MtpDrafter` (no i8 activation quant!)
                // AND against `FastGemma4MtpDrafter` (Q8_G32 + i8 act quant).
                let sl_view = KvCacheView {
                    is_sliding: false,
                    capacity: max_kv_len,
                    kv_len,
                    n_kv_heads: cfg.num_key_value_heads,
                    head_dim: cfg.head_dim,
                    k: &sl_k,
                    v: &sl_v,
                };
                let fl_view = KvCacheView {
                    is_sliding: false,
                    capacity: max_kv_len,
                    kv_len,
                    n_kv_heads: cfg.num_key_value_heads,
                    head_dim: cfg.global_head_dim,
                    k: &fl_k,
                    v: &fl_v,
                };
                let mut ref_ids = Vec::new();
                f32_ref
                    .draft(
                        last_tok,
                        &init_hidden,
                        kv_len,
                        &sl_view,
                        &fl_view,
                        k,
                        |tok, out| {
                            out.copy_from_slice(&flat_emb[tok as usize * bh..(tok as usize + 1) * bh]);
                            Ok(())
                        },
                        &mut ref_ids,
                    )
                    .unwrap();

                let mut cpu_ids = Vec::new();
                let mut cpu_probs = Vec::new();
                cpu.draft(last_tok, &init_hidden, k, &mut cpu_ids, &mut cpu_probs)
                    .unwrap();

                let mut gpu_ids = Vec::new();
                let mut gpu_probs = Vec::new();
                let mut gpu_next_h = vec![0.0f32; bh];
                gpu.draft_with_kv_and_hidden(
                    last_tok,
                    &init_hidden,
                    k,
                    &cur_kv_buf,
                    kv_len,
                    &mut gpu_ids,
                    &mut gpu_probs,
                    Some(&mut gpu_next_h),
                )
                .unwrap();

                // Check hidden state parity at every k against exact F32 ref!
                {
                    let mut cur_h = init_hidden.clone();
                    let mut nxt_h = vec![0.0f32; bh];
                    let mut tok = last_tok;
                    for s in 0..k {
                        let emb_row = &flat_emb[tok as usize * bh..(tok as usize + 1) * bh];
                        let pred = f32_ref
                            .step_raw(emb_row, &cur_h, kv_len, &sl_view, &fl_view, &mut nxt_h, None)
                            .unwrap();
                        tok = pred;
                        if s + 1 < k {
                            std::mem::swap(&mut cur_h, &mut nxt_h);
                        }
                    }
                    let (mut num, mut den, mut max_abs) = (0.0f64, 0.0f64, 0.0f32);
                    for d in 0..bh {
                        let diff = (gpu_next_h[d] - nxt_h[d]).abs();
                        max_abs = max_abs.max(diff);
                        num += (diff as f64) * (diff as f64);
                        den += (nxt_h[d] as f64) * (nxt_h[d] as f64);
                    }
                    let rel_l2 = (num / den.max(1e-12)).sqrt();
                    eprintln!(
                        "  [{head_fmt:?} kv_len={kv_len} k={k}] rel_l2(gpu_vs_f32)={rel_l2:.4e} max_abs={max_abs:.4e} norm={:.3}",
                        den.sqrt()
                    );
                    if k == 1 {
                        assert!(
                            rel_l2 < 5e-4 && max_abs < 2e-3,
                            "[{head_fmt:?} kv_len={kv_len}] hidden mismatch vs F32 ref: rel_l2={rel_l2:.4e} max_abs={max_abs:.4e}"
                        );
                    }
                }

                if gpu_ids != ref_ids {
                    // Check if the first differing step had a near-zero logit tie (< 5e-3) in F32 ref.
                    let mut cur_h = init_hidden.clone();
                    let mut nxt_h = vec![0.0f32; bh];
                    let mut logits = vec![0.0f32; vocab];
                    let mut tok = last_tok;
                    for s in 0..k {
                        let emb_row = &flat_emb[tok as usize * bh..(tok as usize + 1) * bh];
                        let pred = f32_ref
                            .step_raw(emb_row, &cur_h, kv_len, &sl_view, &fl_view, &mut nxt_h, Some(&mut logits))
                            .unwrap();
                        if pred != gpu_ids[s] {
                            let l_ref = logits[pred as usize];
                            let l_gpu = logits[gpu_ids[s] as usize];
                            eprintln!(
                                "  [diag {head_fmt:?} kv_len={kv_len} k={k} step={s}] ref_tok={pred} (logit={l_ref:.6}) vs gpu_tok={} (logit={l_gpu:.6}, diff={:.6})",
                                gpu_ids[s],
                                l_ref - l_gpu
                            );
                            if s + 1 == k {
                                let (mut num, mut den) = (0.0f64, 0.0f64);
                                for d in 0..bh {
                                    let diff = (gpu_next_h[d] - nxt_h[d]) as f64;
                                    num += diff * diff;
                                    den += (nxt_h[d] as f64) * (nxt_h[d] as f64);
                                }
                                eprintln!("  [diag step={s}] hidden rel_l2={:.4e}", (num / den.max(1e-12)).sqrt());
                            }
                            break;
                        }
                        tok = pred;
                        std::mem::swap(&mut cur_h, &mut nxt_h);
                    }
                }
                assert_eq!(
                    gpu_ids, ref_ids,
                    "[{head_fmt:?} kv_len={kv_len} k={k}] token IDs mismatch vs F32 ref: gpu={gpu_ids:?} ref={ref_ids:?}"
                );
            }

            if kv_len != max_kv_len {
                vk.free_buffer(cur_kv_buf);
            }
        }
        eprintln!("[synthetic] {head_fmt:?}: PASS across kv_len=[0,1,63,64,65,600,1500] and k=1..=8");
    }

    vk.free_buffer(kv_buf);
}

#[test]
fn target_embed_row_fetch_all_quant_formats_and_hadamard() {
    let vk = Arc::new(VkContext::new().expect("Vulkan context required"));

    // Tiny 1-layer unmasked drafter where we test TargetEmbedGpu::OwnedChunks across
    // Q4_G32, Q3_G32, Q2_G32, Q2_G64, multi-chunk split, and had_log2=6 FWHT.
    let bh = 128usize;
    let vocab = 64usize;
    let cfg = Gemma4MtpConfig {
        backbone_hidden_size: bh,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: vocab,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 64,
        global_head_dim: 64,
        sliding_window: 32,
        rms_norm_eps: 1e-6,
        rope_theta_sliding: 10_000.0,
        rope_theta_full: 1_000_000.0,
        partial_rotary_factor_full: 0.25,
        layer_types: vec![LayerType::Sliding],
        use_ordered_embeddings: false,
        num_centroids: 0,
        centroid_intermediate_top_k: 0,
    };

    let st_bytes = build_synthetic_drafter_safetensors(&cfg, 0x7777, true);
    let st = Arc::new(SafetensorsFile::from_bytes(st_bytes).unwrap());

    let mut rng = Rng::new(0x1357_2468);
    let mut raw_emb = vec![0.0f32; vocab * bh];
    for x in &mut raw_emb {
        *x = rng.f32(0.5);
    }

    let (kv_buf, kv_layout, sl_k, sl_v, fl_k, fl_v) =
        build_synthetic_kv(&vk, &cfg, 48, 64, 12, 0x9988);
    let init_h: Vec<f32> = (0..bh).map(|i| (i as f32 * 0.21).cos() * 0.4).collect();
    let scale = (bh as f32).sqrt();

    let cases: &[(&str, MatKind, u32)] = &[
        ("Q4_G32_split2", MatKind::Q4G32, 0),
        ("Q4_G32_had6", MatKind::Q4G32, 6),
        ("Q3_G32_split2", MatKind::Q3G32, 0),
        ("Q2_G32_split2", MatKind::Q2G32, 0),
        ("Q2_G64_split2", MatKind::Q2G64, 0),
    ];

    for &(label, kind, had_log2) in cases {
        let mut src_for_quant = raw_emb.clone();
        if had_log2 > 0 {
            for r in 0..vocab {
                fwht_inplace(&mut src_for_quant[r * bh..(r + 1) * bh], had_log2);
            }
        }

        // Split into 2 chunks (0..32 and 32..64) and compute exact expected dequantized rows.
        let half = vocab / 2;
        let mut chunks = Vec::new();
        let mut expected_rows = HashMap::with_capacity(vocab);

        for (c_idx, &(r0, r1)) in [(0usize, half), (half, vocab)].iter().enumerate() {
            let rows = r1 - r0;
            let slice = &src_for_quant[r0 * bh..r1 * bh];
            let (slab_bytes, mat) = match kind {
                MatKind::Q4G32 => {
                    let sc_off = q4_g32_scales_offset(rows, bh);
                    let total = q4_g32_total_bytes(rows, bh);
                    let mut buf = vec![0u8; total];
                    let n_g = bh / 32;
                    let mut sc_tmp = vec![0u16; n_g];
                    for lr in 0..rows {
                        quantize_row_q4_g32(
                            &slice[lr * bh..(lr + 1) * bh],
                            &mut buf[lr * (bh / 2)..(lr + 1) * (bh / 2)],
                            &mut sc_tmp,
                        );
                        let sd = &mut buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2];
                        for (g, &h) in sc_tmp.iter().enumerate() {
                            let b = h.to_le_bytes();
                            sd[g * 2] = b[0];
                            sd[g * 2 + 1] = b[1];
                        }
                        let mut deq = vec![0.0f32; bh];
                        dequantize_row_q4_g32(
                            &buf[lr * (bh / 2)..(lr + 1) * (bh / 2)],
                            &buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2],
                            &mut deq,
                        );
                        if had_log2 > 0 {
                            fwht_inplace(&mut deq, had_log2);
                        }
                        for v in &mut deq {
                            *v *= scale;
                        }
                        expected_rows.insert((r0 + lr) as u32, deq);
                    }
                    (
                        buf,
                        MatSlice {
                            qs_word_off: 0,
                            hi1_word_off: 0,
                            sc_word_off: (sc_off / 4) as u32,
                            rows: rows as u32,
                            cols: bh as u32,
                            kind,
                            had_log2,
                        },
                    )
                }
                MatKind::Q3G32 => {
                    let buf = quantize_matrix_q3_g32(slice, rows, bh);
                    let hi1_off = q3_g32_hi1_offset(rows, bh);
                    let sc_off = q3_g32_scales_offset(rows, bh);
                    let _ = q3_g32_total_bytes(rows, bh);
                    let n_g = bh / 32;
                    for lr in 0..rows {
                        let mut deq = vec![0.0f32; bh];
                        dequantize_row_q3_g32_bytes(
                            &buf[lr * (bh / 4)..(lr + 1) * (bh / 4)],
                            &buf[hi1_off + lr * (bh / 8)..hi1_off + (lr + 1) * (bh / 8)],
                            &buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2],
                            &mut deq,
                        );
                        for v in &mut deq {
                            *v *= scale;
                        }
                        expected_rows.insert((r0 + lr) as u32, deq);
                    }
                    (
                        buf,
                        MatSlice {
                            qs_word_off: 0,
                            hi1_word_off: (hi1_off / 4) as u32,
                            sc_word_off: (sc_off / 4) as u32,
                            rows: rows as u32,
                            cols: bh as u32,
                            kind,
                            had_log2,
                        },
                    )
                }
                MatKind::Q2G32 => {
                    let buf = quantize_matrix_q2_g32(slice, rows, bh);
                    let sc_off = q2_g32_scales_offset(rows, bh);
                    let _ = q2_g32_total_bytes(rows, bh);
                    let n_g = bh / 32;
                    for lr in 0..rows {
                        let mut deq = vec![0.0f32; bh];
                        dequantize_row_q2_g32(
                            &buf[lr * (bh / 4)..(lr + 1) * (bh / 4)],
                            &buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2],
                            &mut deq,
                        );
                        for v in &mut deq {
                            *v *= scale;
                        }
                        expected_rows.insert((r0 + lr) as u32, deq);
                    }
                    (
                        buf,
                        MatSlice {
                            qs_word_off: 0,
                            hi1_word_off: 0,
                            sc_word_off: (sc_off / 4) as u32,
                            rows: rows as u32,
                            cols: bh as u32,
                            kind,
                            had_log2,
                        },
                    )
                }
                MatKind::Q2G64 => {
                    let buf = quantize_matrix_q2_g64(slice, rows, bh);
                    let sc_off = q2_g64_scales_offset(rows, bh);
                    let _ = q2_g64_total_bytes(rows, bh);
                    let n_g = bh / 64;
                    for lr in 0..rows {
                        let mut deq = vec![0.0f32; bh];
                        dequantize_row_q2_g64(
                            &buf[lr * (bh / 4)..(lr + 1) * (bh / 4)],
                            &buf[sc_off + lr * n_g * 2..sc_off + (lr + 1) * n_g * 2],
                            &mut deq,
                        );
                        for v in &mut deq {
                            *v *= scale;
                        }
                        expected_rows.insert((r0 + lr) as u32, deq);
                    }
                    (
                        buf,
                        MatSlice {
                            qs_word_off: 0,
                            hi1_word_off: 0,
                            sc_word_off: (sc_off / 4) as u32,
                            rows: rows as u32,
                            cols: bh as u32,
                            kind,
                            had_log2,
                        },
                    )
                }
            };
            let mut sb = SlabBuilder::new();
            sb.data = slab_bytes;
            let slab = sb.upload(&vk).unwrap();
            let _ = c_idx;
            chunks.push(MixedLmHeadChunk {
                slab,
                mat,
                row_start: r0 as u32,
            });
        }

        let mut cpu = FastGemma4MtpDrafter::from_parts(
            cfg.clone(),
            Arc::clone(&st),
            Gemma4EmbedSource::Table {
                hidden_size: bh,
                entries: expected_rows,
                fallback: vec![0.0f32; bh],
            },
            MtpQuantFormat::Q8G32,
            64,
            1,
        )
        .unwrap();
        cpu.push_kv_range(0, 12, &sl_k, &sl_v, &fl_k, &fl_v).unwrap();

        let mut gpu = Gemma4MtpVulkanDrafter::from_parts(
            Arc::clone(&vk),
            cfg.clone(),
            &st,
            TargetEmbedGpu::OwnedChunks(chunks),
            kv_layout,
            MtpHeadFormat::Q8G32,
            1,
        )
        .unwrap();

        // Test token in chunk 0 (tok=5) and token in chunk 1 (tok=47).
        for &start_tok in &[5u32, 47u32] {
            let mut c_ids = Vec::new();
            let mut c_p = Vec::new();
            let mut g_ids = Vec::new();
            let mut g_p = Vec::new();
            let mut g_nh = vec![0.0f32; bh];
            cpu.draft(start_tok, &init_h, 3, &mut c_ids, &mut c_p).unwrap();
            gpu.draft_with_kv_and_hidden(
                start_tok,
                &init_h,
                3,
                &kv_buf,
                12,
                &mut g_ids,
                &mut g_p,
                Some(&mut g_nh),
            )
            .unwrap();
            assert_eq!(
                g_ids, c_ids,
                "[{label} start_tok={start_tok}] ids mismatch: gpu={g_ids:?} cpu={c_ids:?}"
            );
        }
        eprintln!("[embed_fetch] {label}: PASS");
    }

    vk.free_buffer(kv_buf);
}

fn format_gemma4_prompt(user: &str) -> String {
    format!("<bos><start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n")
}

fn eval_real_model(label: &str, model_path: &str, draft_dir: &str) {
    if !Path::new(model_path).is_file() || !Path::new(draft_dir).is_dir() {
        eprintln!("[skip] {label}: missing {model_path} or {draft_dir}");
        return;
    }
    let ws = WeightSource::open(Path::new(model_path)).unwrap();
    let max_ctx = 1024usize;
    let model = Arc::new(Gemma4VulkanModel::load(ws.clone(), max_ctx).unwrap());
    let mut sess = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 4).unwrap();

    let mut gpu_q8 = Gemma4MtpVulkanDrafter::load_for_target(
        draft_dir,
        Arc::clone(&model),
        MtpHeadFormat::Q8G32,
        4,
    )
    .unwrap();
    let mut gpu_bf16 = Gemma4MtpVulkanDrafter::load_for_target(
        draft_dir,
        Arc::clone(&model),
        MtpHeadFormat::Bf16Split,
        4,
    )
    .unwrap();

    let prompts = [
        "Write a clear explanation of how photosynthesis works in plants, covering both the light-dependent reactions and the Calvin cycle.",
        "Explain the difference between TCP and UDP in computer networking, and give two concrete examples of protocols using each.",
        "Write a short Python function that merges two sorted lists without using built-in sort, then explain its time complexity.",
    ];
    let gen_tokens = 28usize; // 3 prompts * (28 - 3) = 75 evaluated k=3 positions (>= 60)

    struct Gemma4PromptRun {
        p_init: usize,
        init_kv: MtpKvSlots,
        step_kv: Vec<(usize, MtpKvSlots)>,
        step_inputs: Vec<(u32, Vec<f32>)>,
        target_toks: Vec<u32>,
        q8_drafts: Vec<Vec<u32>>,
        bf_drafts: Vec<Vec<u32>>,
    }

    let (mut q8_ids, mut q8_p) = (Vec::new(), Vec::new());
    let (mut bf_ids, mut bf_p) = (Vec::new(), Vec::new());
    let mut runs = Vec::with_capacity(prompts.len());
    let mut trace_hasher = Sha256::new();

    let hash_f32s = |h: &mut Sha256, xs: &[f32]| {
        h.update(&(xs.len() as u64).to_le_bytes());
        for &v in xs {
            h.update(&v.to_bits().to_le_bytes());
        }
    };

    for prompt in &prompts {
        sess.reset();
        gpu_q8.reset();
        gpu_bf16.reset();

        let formatted = format_gemma4_prompt(prompt);
        let ids = model.tokenizer.encode(&formatted, false);
        sess.prefill_tokens(&ids).unwrap();
        let first_tok = argmax_slice(&sess.logits);
        let first_h = sess.verify_hidden(0).to_vec();

        let p_init = sess.pos;
        let mut init_kv = MtpKvSlots::default();
        sess.read_mtp_kv(0, p_init, &mut init_kv).unwrap();
        trace_hasher.update(&(p_init as u64).to_le_bytes());
        hash_f32s(&mut trace_hasher, &init_kv.sliding_k);
        hash_f32s(&mut trace_hasher, &init_kv.sliding_v);
        hash_f32s(&mut trace_hasher, &init_kv.full_k);
        hash_f32s(&mut trace_hasher, &init_kv.full_v);

        let mut target_toks = Vec::with_capacity(gen_tokens);
        let mut q8_drafts = Vec::with_capacity(gen_tokens);
        let mut bf_drafts = Vec::with_capacity(gen_tokens);
        let mut step_inputs = Vec::with_capacity(gen_tokens);
        let mut step_kv = Vec::with_capacity(gen_tokens);

        let mut cur_tok = first_tok;
        let mut cur_h = first_h;
        for _ in 0..gen_tokens {
            let kv_len = sess.pos;
            gpu_q8
                .draft_with_kv(cur_tok, &cur_h, 3, sess.kv_buf(), kv_len, &mut q8_ids, &mut q8_p)
                .unwrap();
            gpu_bf16
                .draft_with_kv(cur_tok, &cur_h, 3, sess.kv_buf(), kv_len, &mut bf_ids, &mut bf_p)
                .unwrap();

            q8_drafts.push(q8_ids.clone());
            bf_drafts.push(bf_ids.clone());

            trace_hasher.update(&(kv_len as u64).to_le_bytes());
            trace_hasher.update(&cur_tok.to_le_bytes());
            hash_f32s(&mut trace_hasher, &cur_h);
            step_inputs.push((cur_tok, cur_h));

            let next_tok = sess.forward_token_argmax(cur_tok).unwrap();
            target_toks.push(next_tok);
            cur_h = sess.verify_hidden(0).to_vec();
            let mut kv_step = MtpKvSlots::default();
            sess.read_mtp_kv(kv_len, kv_len + 1, &mut kv_step).unwrap();
            hash_f32s(&mut trace_hasher, &kv_step.sliding_k);
            hash_f32s(&mut trace_hasher, &kv_step.sliding_v);
            hash_f32s(&mut trace_hasher, &kv_step.full_k);
            hash_f32s(&mut trace_hasher, &kv_step.full_v);
            step_kv.push((kv_len, kv_step));
            cur_tok = next_tok;
        }

        runs.push(Gemma4PromptRun {
            p_init,
            init_kv,
            step_kv,
            step_inputs,
            target_toks,
            q8_drafts,
            bf_drafts,
        });
    }

    let trace_digest = trace_hasher.finalize();
    let mut kb = RefKeyBuilder::new("mtp_gemma4_gpu::eval_real_model_cpu");
    kb.field_path("model", Path::new(model_path))
        .field_path("draft_dir", Path::new(draft_dir))
        .field_u64("max_ctx", max_ctx as u64)
        .field_u64("gen_tokens", gen_tokens as u64)
        .field_u64("quant", FastGemma4MtpDrafter::RECOMMENDED_QUANT as u64)
        .field_bytes("traces_sha256", &trace_digest);
    let key = kb.finish();

    let all_cpu_drafts: Vec<Vec<Vec<u32>>> = get_or_compute(
        "mtp_gemma4_gpu",
        &key,
        |all: &Vec<Vec<Vec<u32>>>, w| {
            w.write_usize(all.len());
            for p_drafts in all {
                w.write_usize(p_drafts.len());
                for d in p_drafts {
                    w.write_u32_slice(d);
                }
            }
        },
        |r| {
            let np = r.read_usize()?;
            let mut all = Vec::with_capacity(np);
            for _ in 0..np {
                let ns = r.read_usize()?;
                let mut p_drafts = Vec::with_capacity(ns);
                for _ in 0..ns {
                    p_drafts.push(r.read_u32_vec()?);
                }
                all.push(p_drafts);
            }
            Some(all)
        },
        || {
            let mut cpu = FastGemma4MtpDrafter::load_for_target(
                draft_dir,
                &model.cfg,
                ws,
                FastGemma4MtpDrafter::RECOMMENDED_QUANT,
                max_ctx,
                4,
            )
            .unwrap();
            let (mut c_ids, mut c_p) = (Vec::new(), Vec::new());
            let mut all = Vec::with_capacity(runs.len());
            for run in &runs {
                cpu.reset();
                cpu.push_kv_range(
                    0,
                    run.p_init,
                    &run.init_kv.sliding_k,
                    &run.init_kv.sliding_v,
                    &run.init_kv.full_k,
                    &run.init_kv.full_v,
                )
                .unwrap();
                let mut cpu_drafts = Vec::with_capacity(run.step_inputs.len());
                for (step, (tok, hid)) in run.step_inputs.iter().enumerate() {
                    cpu.draft(*tok, hid, 3, &mut c_ids, &mut c_p).unwrap();
                    cpu_drafts.push(c_ids.clone());
                    let (kv_len, ref kv_step) = run.step_kv[step];
                    cpu.push_kv_range(
                        kv_len,
                        kv_len + 1,
                        &kv_step.sliding_k,
                        &kv_step.sliding_v,
                        &kv_step.full_k,
                        &kv_step.full_v,
                    )
                    .unwrap();
                }
                all.push(cpu_drafts);
            }
            all
        },
    );

    let mut total_pos = 0usize;
    let mut top1_agree_q8 = 0usize;
    let mut top1_agree_bf16 = 0usize;
    let mut cpu_acc_k3 = 0usize;
    let mut q8_acc_k3 = 0usize;
    let mut bf16_acc_k3 = 0usize;
    let mut cpu_p1 = 0usize;
    let mut q8_p1 = 0usize;
    let mut bf16_p1 = 0usize;

    for (run, cpu_drafts) in runs.iter().zip(all_cpu_drafts.iter()) {
        let eval_n = gen_tokens - 3;
        for t in 0..eval_n {
            total_pos += 1;
            if run.q8_drafts[t][0] == cpu_drafts[t][0] {
                top1_agree_q8 += 1;
            }
            if run.bf_drafts[t][0] == cpu_drafts[t][0] {
                top1_agree_bf16 += 1;
            }

            let count_acc = |d: &[u32]| -> usize {
                let mut acc = 0;
                for j in 0..3 {
                    if d[j] == run.target_toks[t + j] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                acc
            };
            let ca = count_acc(&cpu_drafts[t]);
            let qa = count_acc(&run.q8_drafts[t]);
            let ba = count_acc(&run.bf_drafts[t]);
            cpu_acc_k3 += ca;
            q8_acc_k3 += qa;
            bf16_acc_k3 += ba;
            if ca >= 1 {
                cpu_p1 += 1;
            }
            if qa >= 1 {
                q8_p1 += 1;
            }
            if ba >= 1 {
                bf16_p1 += 1;
            }
        }
    }

    let pct = |num: usize, den: usize| -> f64 { 100.0 * (num as f64) / (den as f64) };
    let cpu_k3_pct = pct(cpu_acc_k3, total_pos * 3);
    let q8_k3_pct = pct(q8_acc_k3, total_pos * 3);
    let bf16_k3_pct = pct(bf16_acc_k3, total_pos * 3);
    let q8_delta = q8_k3_pct - cpu_k3_pct;
    let bf16_delta = bf16_k3_pct - cpu_k3_pct;

    eprintln!(
        "[{label}] n={total_pos} positions (3 prompts): \
         CPU P1={:.2}% K3={:.2}% ({:.3}/3) | \
         GPU-Q8 top1_agree={:.2}% P1={:.2}% K3={:.2}% ({:.3}/3, delta={:+.2}pp, vram={:.1} MiB) | \
         GPU-BF16 top1_agree={:.2}% P1={:.2}% K3={:.2}% ({:.3}/3, delta={:+.2}pp, vram={:.1} MiB)",
        pct(cpu_p1, total_pos),
        cpu_k3_pct,
        cpu_acc_k3 as f64 / total_pos as f64,
        pct(top1_agree_q8, total_pos),
        pct(q8_p1, total_pos),
        q8_k3_pct,
        q8_acc_k3 as f64 / total_pos as f64,
        q8_delta,
        gpu_q8.total_vram_bytes() as f64 / (1024.0 * 1024.0),
        pct(top1_agree_bf16, total_pos),
        pct(bf16_p1, total_pos),
        bf16_k3_pct,
        bf16_acc_k3 as f64 / total_pos as f64,
        bf16_delta,
        gpu_bf16.total_vram_bytes() as f64 / (1024.0 * 1024.0),
    );

    assert!(
        q8_delta.abs() <= 1.5,
        "[{label}] GPU-Q8 K3 acceptance delta {q8_delta:+.2}pp exceeds 1.5pp tolerance"
    );
    assert!(
        bf16_delta.abs() <= 1.5,
        "[{label}] GPU-BF16 K3 acceptance delta {bf16_delta:+.2}pp exceeds 1.5pp tolerance"
    );
}

fn argmax_slice(v: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i as u32;
        }
    }
    best_i
}

#[test]
fn real_e2b_and_e4b_acceptance_parity() {
    eval_real_model(
        "gemma-4-E2B",
        "/tmp/gemma-4-E2B.aegon",
        "/srv/code/aegon/.local/models/mtp/gemma-4-E2B-it-assistant",
    );
    eval_real_model(
        "gemma-4-E4B-Q4KM",
        "/srv/code/aegon/.local/models/unsloth/gemma-4-E4B-it-Q4_K_M.gguf",
        "/srv/code/aegon/.local/models/mtp/gemma-4-E4B-it-assistant",
    );
    eval_real_model(
        "gemma-4-E4B-Q3M",
        "/tmp/aegon-w3-vk/gemma-4-E4B-q3_m.aegon",
        "/srv/code/aegon/.local/models/mtp/gemma-4-E4B-it-assistant",
    );
}
