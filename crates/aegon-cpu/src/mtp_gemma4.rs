//! Native Gemma 4 Assistant (MTP) reference CPU drafter in f32.
//!
//! Architecture (`Gemma4AssistantForCausalLM`, 4 layers, hidden=256):
//! - Has NO KV cache of its own: cross-attends to the target model's last non-shared
//!   sliding-attention KV cache (layers 0..2) and last non-shared full-attention KV cache (layer 3).
//! - Input = `concat(scaled_target_embed(last_token), last_hidden)` -> `pre_projection` ->
//!   4 Q-only Gemma 4 decoder layers (constant `position_id` across the draft round) ->
//!   `model.norm` -> `post_projection` (next backbone hidden state) and centroid-masked
//!   `lm_head` (top-32 of 2048 clusters, 4096 candidate tokens) for logits / argmax.
//! - Target hidden state is taken AFTER the target model's final RMSNorm.
//! - Keeps plain structs with zero target-session types so GPU/DSP ports can match it directly.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::handoff::f32_to_f16_fast;
use aegon_core::json::parse_json;
use aegon_core::mtp::{KvCacheView, MtpDrafter, MtpDrafterCost, MtpQuantFormat};
use aegon_core::mtp_weights::{
    SafetensorDtype, SafetensorsFile, q8_g32_scales_offset,
};
use aegon_core::quant::{
    bf16_to_f32, f16_to_f32, quantize_act_q8_g32,
};
#[cfg(any(target_arch = "x86_64", test))]
use aegon_core::quant::q4_g32_scales_offset;
use aegon_core::weights::WeightSource;

use crate::kernels::{apply_rope_head, f32_gemv, gelu_pytorch_tanh, q4_g32_gemv_pool, rmsnorm};
use crate::pool::CpuPool;

#[derive(Debug, Clone)]
pub struct Gemma4MtpConfig {
    pub backbone_hidden_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub rope_theta_sliding: f32,
    pub rope_theta_full: f32,
    pub partial_rotary_factor_full: f32,
    pub layer_types: Vec<LayerType>,
    pub use_ordered_embeddings: bool,
    pub num_centroids: usize,
    pub centroid_intermediate_top_k: usize,
}

impl Gemma4MtpConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_u = |obj: &aegon_core::json::JsonValue, k: &str, def: usize| -> usize {
            obj.get(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let get_f = |obj: &aegon_core::json::JsonValue, k: &str, def: f32| -> f32 {
            obj.get(k)
                .and_then(|v| v.as_f64())
                .map(|x| x as f32)
                .unwrap_or(def)
        };

        let hidden_size = get_u(tc, "hidden_size", 256);
        let backbone_hidden_size = get_u(&root, "backbone_hidden_size", hidden_size);
        let num_hidden_layers = get_u(tc, "num_hidden_layers", 4);

        let layer_types = if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("full_attention") => LayerType::Full,
                    _ => LayerType::Sliding,
                })
                .collect()
        } else {
            let mut v = vec![LayerType::Sliding; num_hidden_layers];
            if let Some(last) = v.last_mut() {
                *last = LayerType::Full;
            }
            v
        };

        let rope = tc.get("rope_parameters");
        let rope_theta_sliding = rope
            .and_then(|r| r.get("sliding_attention"))
            .and_then(|s| s.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(10_000.0);
        let rope_theta_full = rope
            .and_then(|r| r.get("full_attention"))
            .and_then(|s| s.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(1_000_000.0);
        let partial_rotary_factor_full = rope
            .and_then(|r| r.get("full_attention"))
            .and_then(|s| s.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(0.25);

        let use_ordered_embeddings = root
            .get("use_ordered_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        Ok(Self {
            backbone_hidden_size,
            hidden_size,
            intermediate_size: get_u(tc, "intermediate_size", 2048),
            vocab_size: get_u(tc, "vocab_size", 262_144),
            num_hidden_layers,
            num_attention_heads: get_u(tc, "num_attention_heads", 4),
            num_key_value_heads: get_u(tc, "num_key_value_heads", 1),
            head_dim: get_u(tc, "head_dim", 256),
            global_head_dim: get_u(tc, "global_head_dim", 512),
            sliding_window: get_u(tc, "sliding_window", 512),
            rms_norm_eps: get_f(tc, "rms_norm_eps", 1e-6),
            rope_theta_sliding,
            rope_theta_full,
            partial_rotary_factor_full,
            layer_types,
            use_ordered_embeddings,
            num_centroids: get_u(&root, "num_centroids", 2048),
            centroid_intermediate_top_k: get_u(&root, "centroid_intermediate_top_k", 32),
        })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        Self::from_json_bytes(&bytes)
    }

    #[inline]
    pub fn layer_head_dim(&self, layer: usize) -> usize {
        match self.layer_types[layer] {
            LayerType::Sliding => self.head_dim,
            LayerType::Full => self.global_head_dim,
        }
    }
}

struct Gemma4MtpLayer {
    is_sliding: bool,
    head_dim: usize,
    input_layernorm: Vec<f32>,
    q_proj: Vec<f32>, // [num_heads * head_dim, hidden_size]
    q_norm: Vec<f32>, // [head_dim]
    o_proj: Vec<f32>, // [hidden_size, num_heads * head_dim]
    post_attention_layernorm: Vec<f32>,
    pre_feedforward_layernorm: Vec<f32>,
    gate_proj: Vec<f32>, // [intermediate_size, hidden_size]
    up_proj: Vec<f32>,   // [intermediate_size, hidden_size]
    down_proj: Vec<f32>, // [hidden_size, intermediate_size]
    post_feedforward_layernorm: Vec<f32>,
    layer_scalar: f32,
}

struct Gemma4MaskedEmbedder {
    num_centroids: usize,
    top_k: usize,
    vocab_size_per_centroid: usize,
    centroids: Vec<f32>,     // [num_centroids, hidden_size]
    token_ordering: Vec<u32>, // [vocab_size]
}

/// Reference f32 CPU implementation of `Gemma4AssistantForCausalLM`.
pub struct Gemma4MtpDrafter {
    pub cfg: Gemma4MtpConfig,
    pub disk_bytes: u64,
    pub tensor_bytes: u64,
    pre_projection: Vec<f32>,  // [hidden_size, 2 * backbone_hidden_size]
    post_projection: Vec<f32>, // [backbone_hidden_size, hidden_size]
    layers: Vec<Gemma4MtpLayer>,
    norm: Vec<f32>,         // [hidden_size]
    embed_tokens: Vec<f32>, // [vocab_size, hidden_size], tied lm_head
    masked_embedder: Option<Gemma4MaskedEmbedder>,
    inv_freq_sliding: Vec<f32>,
    inv_freq_full: Vec<f32>,

    // Reusable scratch buffers
    concat_buf: Vec<f32>,
    h: Vec<f32>,
    norm_buf: Vec<f32>,
    q_buf: Vec<f32>,
    attn_out: Vec<f32>,
    o_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
    head_tmp: Vec<f32>,
    scores_buf: Vec<f32>,
    cos_s: Vec<f32>,
    sin_s: Vec<f32>,
    cos_f: Vec<f32>,
    sin_f: Vec<f32>,
    centroid_scores: Vec<f32>,
    centroid_rank: Vec<(usize, f32)>,
    cand_logits: Vec<(u32, f32)>,
    embed_scratch: Vec<f32>,
    cur_hidden: Vec<f32>,
    next_hidden: Vec<f32>,
}

impl Gemma4MtpDrafter {
    /// Load `config.json` and `model.safetensors` from `dir`.
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = Gemma4MtpConfig::from_file(dir.join("config.json"))?;
        let mut st = SafetensorsFile::open(dir.join("model.safetensors"))?;
        Self::from_parts(cfg, &mut st)
    }

    /// Construct from a parsed config and opened safetensors reader.
    pub fn from_parts(cfg: Gemma4MtpConfig, st: &mut SafetensorsFile) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let bh = cfg.backbone_hidden_size;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;

        let pre_projection = st.read_f32_checked("pre_projection.weight", &[h, 2 * bh])?;
        let post_projection = st.read_f32_checked("post_projection.weight", &[bh, h])?;
        let norm = st.read_f32_checked("model.norm.weight", &[h])?;
        let embed_tokens = st.read_f32_checked("model.embed_tokens.weight", &[vocab, h])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let hd = cfg.layer_head_dim(l);
            let q_dim = cfg.num_attention_heads * hd;

            let scalar_v = st.read_f32(&format!("{p}.layer_scalar"))?;
            if scalar_v.len() != 1 {
                return Err(format!("{p}.layer_scalar len {} != 1", scalar_v.len()));
            }
            layers.push(Gemma4MtpLayer {
                is_sliding,
                head_dim: hd,
                input_layernorm: st.read_f32_checked(&format!("{p}.input_layernorm.weight"), &[h])?,
                q_proj: st.read_f32_checked(&format!("{p}.self_attn.q_proj.weight"), &[q_dim, h])?,
                q_norm: st.read_f32_checked(&format!("{p}.self_attn.q_norm.weight"), &[hd])?,
                o_proj: st.read_f32_checked(&format!("{p}.self_attn.o_proj.weight"), &[h, q_dim])?,
                post_attention_layernorm: st
                    .read_f32_checked(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
                pre_feedforward_layernorm: st
                    .read_f32_checked(&format!("{p}.pre_feedforward_layernorm.weight"), &[h])?,
                gate_proj: st
                    .read_f32_checked(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?,
                up_proj: st.read_f32_checked(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?,
                down_proj: st
                    .read_f32_checked(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?,
                post_feedforward_layernorm: st
                    .read_f32_checked(&format!("{p}.post_feedforward_layernorm.weight"), &[h])?,
                layer_scalar: scalar_v[0],
            });
        }

        let masked_embedder = if cfg.use_ordered_embeddings {
            if vocab % cfg.num_centroids != 0 {
                return Err(format!(
                    "vocab_size ({vocab}) not divisible by num_centroids ({})",
                    cfg.num_centroids
                ));
            }
            let centroids = st.read_f32_checked(
                "masked_embedding.centroids.weight",
                &[cfg.num_centroids, h],
            )?;
            let token_ordering = st.read_u32_indices("masked_embedding.token_ordering")?;
            if token_ordering.len() != vocab {
                return Err(format!(
                    "masked_embedding.token_ordering len {} != vocab_size {vocab}",
                    token_ordering.len()
                ));
            }
            if let Some(&bad) = token_ordering.iter().find(|&&id| (id as usize) >= vocab) {
                return Err(format!(
                    "masked_embedding.token_ordering contains out-of-range token id {bad} >= vocab_size {vocab}"
                ));
            }
            Some(Gemma4MaskedEmbedder {
                num_centroids: cfg.num_centroids,
                top_k: cfg.centroid_intermediate_top_k,
                vocab_size_per_centroid: vocab / cfg.num_centroids,
                centroids,
                token_ordering,
            })
        } else {
            None
        };

        // Sliding RoPE inv_freq: standard 1 / theta^(2k / head_dim)
        let half_s = cfg.head_dim / 2;
        let inv_freq_sliding: Vec<f32> = (0..half_s)
            .map(|k| 1.0 / cfg.rope_theta_sliding.powf((2 * k) as f32 / cfg.head_dim as f32))
            .collect();

        // Full RoPE inv_freq: proportional RoPE (first `rope_angles` rotate with denominator `global_head_dim`, rest 0.0 -> NoPE)
        let half_f = cfg.global_head_dim / 2;
        let rope_angles =
            ((cfg.partial_rotary_factor_full * cfg.global_head_dim as f32) / 2.0) as usize;
        let inv_freq_full: Vec<f32> = (0..half_f)
            .map(|k| {
                if k < rope_angles {
                    1.0 / cfg
                        .rope_theta_full
                        .powf((2 * k) as f32 / cfg.global_head_dim as f32)
                } else {
                    0.0
                }
            })
            .collect();

        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q_dim = cfg.num_attention_heads * max_hd;
        let cand_cap = masked_embedder
            .as_ref()
            .map(|m| m.top_k * m.vocab_size_per_centroid)
            .unwrap_or(0);
        let cent_cap = masked_embedder
            .as_ref()
            .map(|m| m.num_centroids)
            .unwrap_or(0);

        Ok(Self {
            disk_bytes: st.file_size(),
            tensor_bytes: st.total_tensor_bytes(),
            cfg,
            pre_projection,
            post_projection,
            layers,
            norm,
            embed_tokens,
            masked_embedder,
            inv_freq_sliding,
            inv_freq_full,
            concat_buf: vec![0.0f32; 2 * bh],
            h: vec![0.0f32; h],
            norm_buf: vec![0.0f32; h],
            q_buf: vec![0.0f32; max_q_dim],
            attn_out: vec![0.0f32; max_q_dim],
            o_buf: vec![0.0f32; h],
            gate_buf: vec![0.0f32; inter],
            up_buf: vec![0.0f32; inter],
            down_buf: vec![0.0f32; h],
            head_tmp: vec![0.0f32; max_hd],
            scores_buf: Vec::new(),
            cos_s: vec![0.0f32; half_s],
            sin_s: vec![0.0f32; half_s],
            cos_f: vec![0.0f32; half_f],
            sin_f: vec![0.0f32; half_f],
            centroid_scores: vec![0.0f32; cent_cap],
            centroid_rank: Vec::with_capacity(cent_cap),
            cand_logits: Vec::with_capacity(cand_cap),
            embed_scratch: vec![0.0f32; bh],
            cur_hidden: vec![0.0f32; bh],
            next_hidden: vec![0.0f32; bh],
        })
    }

    /// Static memory and per-token linear multiply-add cost (excluding KV-length-dependent attention).
    pub fn cost_metrics(&self) -> MtpDrafterCost {
        let h = self.cfg.hidden_size as u64;
        let bh = self.cfg.backbone_hidden_size as u64;
        let inter = self.cfg.intermediate_size as u64;
        let nh = self.cfg.num_attention_heads as u64;

        let mut f32_elems: usize = self.pre_projection.len()
            + self.post_projection.len()
            + self.norm.len()
            + self.embed_tokens.len();
        let mut macs: u64 = 0;

        // pre_projection + post_projection
        macs += h * (2 * bh);
        macs += bh * h;

        for layer in &self.layers {
            let q_dim = nh * (layer.head_dim as u64);
            f32_elems += layer.input_layernorm.len()
                + layer.q_proj.len()
                + layer.q_norm.len()
                + layer.o_proj.len()
                + layer.post_attention_layernorm.len()
                + layer.pre_feedforward_layernorm.len()
                + layer.gate_proj.len()
                + layer.up_proj.len()
                + layer.down_proj.len()
                + layer.post_feedforward_layernorm.len()
                + 1;
            // q_proj + o_proj + gate_proj + up_proj + down_proj
            macs += q_dim * h + h * q_dim + 3 * inter * h;
        }

        let mut u32_elems: usize = 0;
        if let Some(me) = &self.masked_embedder {
            f32_elems += me.centroids.len();
            u32_elems += me.token_ordering.len();
            // centroids GEMV + top_k * vocab_per_centroid dot products
            macs += (me.num_centroids as u64) * h
                + ((me.top_k * me.vocab_size_per_centroid) as u64) * h;
        } else {
            macs += (self.cfg.vocab_size as u64) * h;
        }

        MtpDrafterCost {
            disk_bytes: self.disk_bytes,
            tensor_bytes: self.tensor_bytes,
            f32_weight_bytes: (f32_elems * 4 + u32_elems * 4) as u64,
            linear_macs_per_token: macs,
        }
    }

    /// Attention multiply-adds for one drafted token given target KV lengths (sliding clamped to `sliding_window`).
    pub fn attention_macs(&self, kv_len_sliding: usize, kv_len_full: usize) -> u64 {
        let nh = self.cfg.num_attention_heads as u64;
        let eff_s = kv_len_sliding.min(self.cfg.sliding_window) as u64;
        let eff_f = kv_len_full as u64;
        let mut macs = 0u64;
        for layer in &self.layers {
            let kv_t = if layer.is_sliding { eff_s } else { eff_f };
            // Q*K^T + attn_weights*V = 2 * nh * kv_t * head_dim
            macs += 2 * nh * kv_t * (layer.head_dim as u64);
        }
        macs
    }

    /// Run one Gemma 4 Assistant step on a pre-scaled target embedding `[backbone_hidden_size]`
    /// and backbone hidden state `[backbone_hidden_size]`.
    ///
    /// Writes `post_projection(draft_hidden)` into `out_next_hidden`.
    /// If `out_logits` is `Some`, fills full `[vocab_size]` logits (using centroid-masked
    /// scatter with `mask_value = min(selected) - 1.0`, matching HuggingFace `Gemma4AssistantMaskedEmbedder`).
    /// Returns the greedy `argmax` token ID.
    pub fn step_raw(
        &mut self,
        scaled_token_embed: &[f32],
        prev_hidden: &[f32],
        position_id: usize,
        sliding_kv: &KvCacheView<'_>,
        full_kv: &KvCacheView<'_>,
        out_next_hidden: &mut [f32],
        mut out_logits: Option<&mut [f32]>,
    ) -> Result<u32, String> {
        let bh = self.cfg.backbone_hidden_size;
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.rms_norm_eps;
        let n_heads = self.cfg.num_attention_heads;

        if scaled_token_embed.len() != bh || prev_hidden.len() != bh || out_next_hidden.len() != bh {
            return Err(format!(
                "Gemma4MtpDrafter::step_raw: expected backbone_hidden_size={bh}, got embed={} hidden={} out={}",
                scaled_token_embed.len(),
                prev_hidden.len(),
                out_next_hidden.len()
            ));
        }
        if sliding_kv.n_kv_heads != self.cfg.num_key_value_heads
            || sliding_kv.head_dim != self.cfg.head_dim
        {
            return Err(format!(
                "sliding_kv mismatch: got ({} heads, hd={}), expected ({}, {})",
                sliding_kv.n_kv_heads,
                sliding_kv.head_dim,
                self.cfg.num_key_value_heads,
                self.cfg.head_dim
            ));
        }
        if full_kv.n_kv_heads != self.cfg.num_key_value_heads
            || full_kv.head_dim != self.cfg.global_head_dim
        {
            return Err(format!(
                "full_kv mismatch: got ({} heads, hd={}), expected ({}, {})",
                full_kv.n_kv_heads,
                full_kv.head_dim,
                self.cfg.num_key_value_heads,
                self.cfg.global_head_dim
            ));
        }

        // 1. concat([scaled_token_embed, prev_hidden]) -> pre_projection -> h[256]
        self.concat_buf[..bh].copy_from_slice(scaled_token_embed);
        self.concat_buf[bh..2 * bh].copy_from_slice(prev_hidden);
        f32_gemv(&self.pre_projection, h, 2 * bh, &self.concat_buf, &mut self.h);

        // 2. Precompute RoPE cos/sin for constant position_id
        let pos_f = position_id as f32;
        for (i, &inv_f) in self.inv_freq_sliding.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_s[i] = ang.cos();
            self.sin_s[i] = ang.sin();
        }
        for (i, &inv_f) in self.inv_freq_full.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_f[i] = ang.cos();
            self.sin_f[i] = ang.sin();
        }

        let max_kv_len = sliding_kv.kv_len.max(full_kv.kv_len);
        if self.scores_buf.len() < max_kv_len {
            self.scores_buf.resize(max_kv_len, 0.0);
        }

        // 3. Four Q-only KV-shared decoder layers
        for layer in &self.layers {
            let hd = layer.head_dim;
            let q_dim = n_heads * hd;
            let kv = if layer.is_sliding { sliding_kv } else { full_kv };
            let n_kv = kv.n_kv_heads;
            let gqa_group = n_heads / n_kv;
            let kv_stride = n_kv * hd;

            // --- Attention ---
            rmsnorm(&self.h, &layer.input_layernorm, eps, &mut self.norm_buf);
            f32_gemv(&layer.q_proj, q_dim, h, &self.norm_buf, &mut self.q_buf[..q_dim]);

            let (cos, sin) = if layer.is_sliding {
                (&self.cos_s[..hd / 2], &self.sin_s[..hd / 2])
            } else {
                (&self.cos_f[..hd / 2], &self.sin_f[..hd / 2])
            };
            for head in 0..n_heads {
                let sl = &mut self.q_buf[head * hd..(head + 1) * hd];
                rmsnorm(sl, &layer.q_norm, eps, &mut self.head_tmp[..hd]);
                apply_rope_head(&mut self.head_tmp[..hd], cos, sin);
                sl.copy_from_slice(&self.head_tmp[..hd]);
            }

            let eff_win = if kv.is_sliding {
                self.cfg.sliding_window.min(kv.capacity)
            } else {
                self.cfg.sliding_window
            };
            let start_pos = if layer.is_sliding && kv.kv_len > eff_win {
                kv.kv_len - eff_win
            } else {
                0
            };
            let seq_len = kv.kv_len - start_pos;

            for head in 0..n_heads {
                let kvh = head / gqa_group;
                let qh = &self.q_buf[head * hd..(head + 1) * hd];
                let out_h = &mut self.attn_out[head * hd..(head + 1) * hd];
                out_h.fill(0.0);
                if seq_len == 0 {
                    continue;
                }
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let abs_p = start_pos + t;
                    let slot = if kv.is_sliding {
                        abs_p % kv.capacity
                    } else {
                        abs_p
                    };
                    let kh = &kv.k[slot * kv_stride + kvh * hd..slot * kv_stride + (kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kh[d];
                    }
                    // Gemma 4 attention scaling = 1.0
                    self.scores_buf[t] = dot;
                    if dot > max_s {
                        max_s = dot;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    let e = (self.scores_buf[t] - max_s).exp();
                    self.scores_buf[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;
                for t in 0..seq_len {
                    let w = self.scores_buf[t] * inv_sum;
                    let abs_p = start_pos + t;
                    let slot = if kv.is_sliding {
                        abs_p % kv.capacity
                    } else {
                        abs_p
                    };
                    let vh = &kv.v[slot * kv_stride + kvh * hd..slot * kv_stride + (kvh + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += w * vh[d];
                    }
                }
            }

            f32_gemv(&layer.o_proj, h, q_dim, &self.attn_out[..q_dim], &mut self.o_buf);
            rmsnorm(
                &self.o_buf,
                &layer.post_attention_layernorm,
                eps,
                &mut self.norm_buf,
            );
            for i in 0..h {
                self.h[i] += self.norm_buf[i];
            }

            // --- GeGLU MLP ---
            rmsnorm(
                &self.h,
                &layer.pre_feedforward_layernorm,
                eps,
                &mut self.norm_buf,
            );
            f32_gemv(&layer.gate_proj, inter, h, &self.norm_buf, &mut self.gate_buf);
            f32_gemv(&layer.up_proj, inter, h, &self.norm_buf, &mut self.up_buf);
            for i in 0..inter {
                self.gate_buf[i] = gelu_pytorch_tanh(self.gate_buf[i]) * self.up_buf[i];
            }
            f32_gemv(&layer.down_proj, h, inter, &self.gate_buf, &mut self.down_buf);
            rmsnorm(
                &self.down_buf,
                &layer.post_feedforward_layernorm,
                eps,
                &mut self.norm_buf,
            );
            for i in 0..h {
                self.h[i] += self.norm_buf[i];
            }

            // --- Layer scalar ---
            if layer.layer_scalar != 1.0 {
                let s = layer.layer_scalar;
                for v in &mut self.h {
                    *v *= s;
                }
            }
        }

        // 4. Final RMSNorm -> draft_hidden (in self.norm_buf) -> post_projection -> out_next_hidden
        rmsnorm(&self.h, &self.norm, eps, &mut self.norm_buf);
        f32_gemv(&self.post_projection, bh, h, &self.norm_buf, out_next_hidden);

        // 5. Logits / argmax via centroid-masked embedder (or full tied lm_head)
        let best_tok = if let Some(me) = &self.masked_embedder {
            f32_gemv(
                &me.centroids,
                me.num_centroids,
                h,
                &self.norm_buf,
                &mut self.centroid_scores,
            );
            self.centroid_rank.clear();
            for (idx, &score) in self.centroid_scores.iter().enumerate() {
                self.centroid_rank.push((idx, score));
            }
            let k_cent = me.top_k.min(me.num_centroids);
            if k_cent < self.centroid_rank.len() {
                self.centroid_rank.select_nth_unstable_by(k_cent, |a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
                });
                self.centroid_rank.truncate(k_cent);
            }

            self.cand_logits.clear();
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            let mut min_val = f32::INFINITY;
            let per_c = me.vocab_size_per_centroid;

            for &(c_idx, _) in &self.centroid_rank {
                let cluster = &me.token_ordering[c_idx * per_c..(c_idx + 1) * per_c];
                for &tok in cluster {
                    let row = &self.embed_tokens[(tok as usize) * h..(tok as usize + 1) * h];
                    let mut dot = 0.0f32;
                    for d in 0..h {
                        dot += self.norm_buf[d] * row[d];
                    }
                    if dot > best_val || (dot == best_val && tok < best_id) {
                        best_val = dot;
                        best_id = tok;
                    }
                    if dot < min_val {
                        min_val = dot;
                    }
                    if out_logits.is_some() {
                        self.cand_logits.push((tok, dot));
                    }
                }
            }

            if let Some(logits_buf) = out_logits.as_deref_mut() {
                if logits_buf.len() != self.cfg.vocab_size {
                    return Err(format!(
                        "out_logits len {} != vocab_size {}",
                        logits_buf.len(),
                        self.cfg.vocab_size
                    ));
                }
                let mask_val = min_val - 1.0;
                logits_buf.fill(mask_val);
                for &(tok, val) in &self.cand_logits {
                    logits_buf[tok as usize] = val;
                }
            }
            best_id
        } else {
            let vocab = self.cfg.vocab_size;
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            if let Some(logits_buf) = out_logits.as_deref_mut() {
                if logits_buf.len() != vocab {
                    return Err(format!(
                        "out_logits len {} != vocab_size {vocab}",
                        logits_buf.len()
                    ));
                }
                for tok in 0..vocab {
                    let row = &self.embed_tokens[tok * h..(tok + 1) * h];
                    let mut dot = 0.0f32;
                    for d in 0..h {
                        dot += self.norm_buf[d] * row[d];
                    }
                    logits_buf[tok] = dot;
                    if dot > best_val {
                        best_val = dot;
                        best_id = tok as u32;
                    }
                }
            } else {
                for tok in 0..vocab {
                    let row = &self.embed_tokens[tok * h..(tok + 1) * h];
                    let mut dot = 0.0f32;
                    for d in 0..h {
                        dot += self.norm_buf[d] * row[d];
                    }
                    if dot > best_val {
                        best_val = dot;
                        best_id = tok as u32;
                    }
                }
            }
            best_id
        };

        Ok(best_tok)
    }

    /// Draft `k` greedy tokens starting from `(last_token, last_hidden)` at constant `position_id`,
    /// cross-attending to the target's `(sliding_kv, full_kv)`.
    ///
    /// `embed_scaled` fills `out[0..backbone_hidden_size]` with the target's `embed(tok) * sqrt(backbone_hidden_size)`.
    pub fn draft<F>(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        position_id: usize,
        sliding_kv: &KvCacheView<'_>,
        full_kv: &KvCacheView<'_>,
        k: usize,
        mut embed_scaled: F,
        out: &mut Vec<u32>,
    ) -> Result<(), String>
    where
        F: FnMut(u32, &mut [f32]) -> Result<(), String>,
    {
        out.clear();
        if k == 0 {
            return Ok(());
        }
        let bh = self.cfg.backbone_hidden_size;
        if last_hidden.len() != bh {
            return Err(format!(
                "Gemma4MtpDrafter::draft: last_hidden len {} != backbone_hidden_size {bh}",
                last_hidden.len()
            ));
        }

        // Split borrow cleanly by using local scratch buffers on the stack/Vecs
        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let mut cur_h = std::mem::take(&mut self.cur_hidden);
        let mut nxt_h = std::mem::take(&mut self.next_hidden);
        cur_h.copy_from_slice(last_hidden);

        let mut tok = last_token;
        let res = (|| -> Result<(), String> {
            for _ in 0..k {
                embed_scaled(tok, &mut embed_buf)?;
                tok = self.step_raw(
                    &embed_buf,
                    &cur_h,
                    position_id,
                    sliding_kv,
                    full_kv,
                    &mut nxt_h,
                    None,
                )?;
                out.push(tok);
                std::mem::swap(&mut cur_h, &mut nxt_h);
            }
            Ok(())
        })();

        self.embed_scratch = embed_buf;
        self.cur_hidden = cur_h;
        self.next_hidden = nxt_h;
        res
    }
}

// ============================================================================
// Shared SIMD Kernels (Q8_G32, Q4_G32 AVX2/NEON, Sparse BF16 Dot)
// ============================================================================

/// Quantized linear matrix (`Q4_G32` or `Q8_G32` SoA) shared by fast Gemma4 and Qwen3.5 drafters.
pub struct QuantMatrix {
    pub fmt: MtpQuantFormat,
    pub rows: usize,
    pub cols: usize,
    pub bytes: Vec<u8>,
}

impl QuantMatrix {
    pub fn from_safetensors(
        st: &SafetensorsFile,
        name: &str,
        rows: usize,
        cols: usize,
        fmt: MtpQuantFormat,
        num_threads: usize,
    ) -> Result<Self, String> {
        let bytes = match fmt {
            MtpQuantFormat::Q8G32 => st.quantize_tensor_q8_g32(name, rows, cols, num_threads)?,
            MtpQuantFormat::Q4G32 => {
                st.quantize_tensor_q4_g32(name, rows, cols, false, num_threads)?
            }
            MtpQuantFormat::Q4G32Mse => {
                st.quantize_tensor_q4_g32(name, rows, cols, true, num_threads)?
            }
        };
        Ok(Self {
            fmt,
            rows,
            cols,
            bytes,
        })
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

#[inline]
pub(crate) fn dot_q8_g32_row(
    wq_row: &[i8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        static HAS_SDOT_FP16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ok = *HAS_SDOT_FP16.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("dotprod")
                && std::arch::is_aarch64_feature_detected!("fp16")
        });
        if ok {
            return unsafe { dot_q8_g32_row_aarch64_sdot(wq_row, scales_bytes, xq, xsc) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ok = *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"));
        if ok {
            return unsafe { dot_q8_g32_row_x86_avx2(wq_row, scales_bytes, xq, xsc) };
        }
    }
    dot_q8_g32_row_scalar(wq_row, scales_bytes, xq, xsc)
}

#[inline]
fn dot_q8_g32_row_scalar(wq_row: &[i8], scales_bytes: &[u8], xq: &[i8], xsc: &[f32]) -> f32 {
    let n_groups = xsc.len();
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let wsc = f16_to_f32(u16::from_le_bytes([
            scales_bytes[g * 2],
            scales_bytes[g * 2 + 1],
        ]));
        let w = &wq_row[g * 32..(g + 1) * 32];
        let x = &xq[g * 32..(g + 1) * 32];
        let mut dot = 0i32;
        for j in 0..32 {
            dot += (w[j] as i32) * (x[j] as i32);
        }
        acc += (dot as f32) * (wsc * xsc[g]);
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
unsafe fn dot_q8_g32_row_aarch64_sdot(
    wq_row: &[i8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
) -> f32 {
    use std::arch::aarch64::*;
    let n_groups = xsc.len();
    let zero_s32 = vdupq_n_s32(0);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let w_ptr = wq_row.as_ptr();
    let x_ptr = xq.as_ptr();
    let s_ptr = scales_bytes.as_ptr() as *const u16;
    let xsc_ptr = xsc.as_ptr();

    let mut g = 0usize;
    unsafe {
        while g + 2 <= n_groups {
            let h0 = *s_ptr.add(g);
            let h1 = *s_ptr.add(g + 1);
            let wsc0: f32;
            let wsc1: f32;
            std::arch::asm!("fmov h0, {h:w}; fcvt {f:s}, h0", h = in(reg) h0 as u32, f = out(vreg) wsc0, out("v0") _, options(pure, nomem, nostack));
            std::arch::asm!("fmov h0, {h:w}; fcvt {f:s}, h0", h = in(reg) h1 as u32, f = out(vreg) wsc1, out("v0") _, options(pure, nomem, nostack));

            let w00 = vld1q_s8(w_ptr.add(g * 32));
            let w01 = vld1q_s8(w_ptr.add(g * 32 + 16));
            let x00 = vld1q_s8(x_ptr.add(g * 32));
            let x01 = vld1q_s8(x_ptr.add(g * 32 + 16));
            let d0 = vdotq_s32(vdotq_s32(zero_s32, w00, x00), w01, x01);

            let w10 = vld1q_s8(w_ptr.add((g + 1) * 32));
            let w11 = vld1q_s8(w_ptr.add((g + 1) * 32 + 16));
            let x10 = vld1q_s8(x_ptr.add((g + 1) * 32));
            let x11 = vld1q_s8(x_ptr.add((g + 1) * 32 + 16));
            let d1 = vdotq_s32(vdotq_s32(zero_s32, w10, x10), w11, x11);

            acc0 += (vaddvq_s32(d0) as f32) * (wsc0 * *xsc_ptr.add(g));
            acc1 += (vaddvq_s32(d1) as f32) * (wsc1 * *xsc_ptr.add(g + 1));
            g += 2;
        }
        while g < n_groups {
            let wsc = f16_to_f32(*s_ptr.add(g));
            let w0 = vld1q_s8(w_ptr.add(g * 32));
            let w1 = vld1q_s8(w_ptr.add(g * 32 + 16));
            let x0 = vld1q_s8(x_ptr.add(g * 32));
            let x1 = vld1q_s8(x_ptr.add(g * 32 + 16));
            let d = vdotq_s32(vdotq_s32(zero_s32, w0, x0), w1, x1);
            acc0 += (vaddvq_s32(d) as f32) * (wsc * *xsc_ptr.add(g));
            g += 1;
        }
    }
    acc0 + acc1
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
unsafe fn q8_gemv_chunk_aarch64_sdot(c: &Q8GemvCtx, r0: usize, r1: usize) {
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    for r in r0..r1 {
        let wq = unsafe { std::slice::from_raw_parts(c.wq_ptr.add(r * c.cols), c.cols) };
        let sc = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        let v = unsafe { dot_q8_g32_row_aarch64_sdot(wq, sc, xq, xsc) };
        unsafe { *c.out_ptr.add(r) = v };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_g32_row_x86_avx2_f16c(
    wq_row: &[i8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let n_groups = xsc.len();
    let ones16 = _mm256_set1_epi16(1);
    let w_ptr = wq_row.as_ptr();
    let x_ptr = xq.as_ptr();
    let s_ptr = scales_bytes.as_ptr() as *const u16;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut g = 0usize;
    unsafe {
        while g + 4 <= n_groups {
            // Convert 4 f16 scales at once via hardware F16C!
            let h4 = _mm_loadl_epi64(s_ptr.add(g) as *const __m128i);
            let f4 = _mm_cvtph_ps(h4);
            let mut wsc = [0.0f32; 4];
            _mm_storeu_ps(wsc.as_mut_ptr(), f4);
            for k in 0..4 {
                let gk = g + k;
                let wv = _mm256_loadu_si256(w_ptr.add(gk * 32) as *const __m256i);
                let xv = _mm256_loadu_si256(x_ptr.add(gk * 32) as *const __m256i);
                let aw = _mm256_sign_epi8(wv, wv);
                let sx = _mm256_sign_epi8(xv, wv);
                let p16 = _mm256_maddubs_epi16(aw, sx);
                let p32 = _mm256_madd_epi16(p16, ones16);
                let lo = _mm256_castsi256_si128(p32);
                let hi = _mm256_extracti128_si256::<1>(p32);
                let s4 = _mm_add_epi32(lo, hi);
                let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
                let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
                let dot = _mm_cvtsi128_si32(s1);
                let term = (dot as f32) * (wsc[k] * *xsc.get_unchecked(gk));
                if k & 1 == 0 {
                    acc0 += term;
                } else {
                    acc1 += term;
                }
            }
            g += 4;
        }
        while g < n_groups {
            let wsc = f16_to_f32(*s_ptr.add(g));
            let wv = _mm256_loadu_si256(w_ptr.add(g * 32) as *const __m256i);
            let xv = _mm256_loadu_si256(x_ptr.add(g * 32) as *const __m256i);
            let aw = _mm256_sign_epi8(wv, wv);
            let sx = _mm256_sign_epi8(xv, wv);
            let p16 = _mm256_maddubs_epi16(aw, sx);
            let p32 = _mm256_madd_epi16(p16, ones16);
            let lo = _mm256_castsi256_si128(p32);
            let hi = _mm256_extracti128_si256::<1>(p32);
            let s4 = _mm_add_epi32(lo, hi);
            let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
            let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
            let dot = _mm_cvtsi128_si32(s1);
            acc0 += (dot as f32) * (wsc * *xsc.get_unchecked(g));
            g += 1;
        }
    }
    acc0 + acc1
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_gemv_chunk_avx2_f16c(c: &Q8GemvCtx, r0: usize, r1: usize) {
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    for r in r0..r1 {
        let wq = unsafe { std::slice::from_raw_parts(c.wq_ptr.add(r * c.cols), c.cols) };
        let sc = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        let v = unsafe { dot_q8_g32_row_x86_avx2_f16c(wq, sc, xq, xsc) };
        unsafe { *c.out_ptr.add(r) = v };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q8_g32_row_x86_avx2(
    wq_row: &[i8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let n_groups = xsc.len();
    let ones16 = _mm256_set1_epi16(1);
    let w_ptr = wq_row.as_ptr();
    let x_ptr = xq.as_ptr();
    let mut acc = 0.0f32;
    unsafe {
        for g in 0..n_groups {
            let wsc = f16_to_f32(u16::from_le_bytes([
                *scales_bytes.get_unchecked(g * 2),
                *scales_bytes.get_unchecked(g * 2 + 1),
            ]));
            let wv = _mm256_loadu_si256(w_ptr.add(g * 32) as *const __m256i);
            let xv = _mm256_loadu_si256(x_ptr.add(g * 32) as *const __m256i);
            let aw = _mm256_sign_epi8(wv, wv);
            let sx = _mm256_sign_epi8(xv, wv);
            let p16 = _mm256_maddubs_epi16(aw, sx);
            let p32 = _mm256_madd_epi16(p16, ones16);
            let lo = _mm256_castsi256_si128(p32);
            let hi = _mm256_extracti128_si256::<1>(p32);
            let s4 = _mm_add_epi32(lo, hi);
            let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
            let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
            let dot = _mm_cvtsi128_si32(s1);
            acc += (dot as f32) * (wsc * *xsc.get_unchecked(g));
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_gemv_chunk_avx2_f16c(c: &Q4Avx2GemvCtx, r0: usize, r1: usize) {
    use std::arch::x86_64::*;
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr, n_groups) };
    let mask_0f = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let x_ptr = xq.as_ptr();

    for r in r0..r1 {
        let q_ptr = unsafe { c.qs_ptr.add(r * c.q_stride) };
        let s_ptr = unsafe { c.sc_ptr.add(r * c.s_stride) as *const u16 };
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut g = 0usize;
        unsafe {
            while g + 4 <= n_groups {
                let h4 = _mm_loadl_epi64(s_ptr.add(g) as *const __m128i);
                let f4 = _mm_cvtph_ps(h4);
                let mut wsc = [0.0f32; 4];
                _mm_storeu_ps(wsc.as_mut_ptr(), f4);
                for k in 0..4 {
                    let gk = g + k;
                    let p = _mm_loadu_si128(q_ptr.add(gk * 16) as *const __m128i);
                    let lo = _mm_and_si128(p, mask_0f);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(p), mask_0f);
                    let u4 = _mm256_set_m128i(hi, lo);
                    let xv = _mm256_loadu_si256(x_ptr.add(gk * 32) as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(u4, xv);
                    let p32 = _mm256_madd_epi16(p16, ones16);
                    let s_lo = _mm256_castsi256_si128(p32);
                    let s_hi = _mm256_extracti128_si256::<1>(p32);
                    let s4 = _mm_add_epi32(s_lo, s_hi);
                    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
                    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
                    let dot = _mm_cvtsi128_si32(s1) - (*xsum.get_unchecked(gk) << 3);
                    let term = (dot as f32) * (wsc[k] * *xsc.get_unchecked(gk));
                    if k & 1 == 0 {
                        acc0 += term;
                    } else {
                        acc1 += term;
                    }
                }
                g += 4;
            }
            while g < n_groups {
                let wsc = f16_to_f32(*s_ptr.add(g));
                let p = _mm_loadu_si128(q_ptr.add(g * 16) as *const __m128i);
                let lo = _mm_and_si128(p, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(p), mask_0f);
                let u4 = _mm256_set_m128i(hi, lo);
                let xv = _mm256_loadu_si256(x_ptr.add(g * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(u4, xv);
                let p32 = _mm256_madd_epi16(p16, ones16);
                let s_lo = _mm256_castsi256_si128(p32);
                let s_hi = _mm256_extracti128_si256::<1>(p32);
                let s4 = _mm_add_epi32(s_lo, s_hi);
                let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
                let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
                let dot = _mm_cvtsi128_si32(s1) - (*xsum.get_unchecked(g) << 3);
                acc0 += (dot as f32) * (wsc * *xsc.get_unchecked(g));
                g += 1;
            }
            *c.out_ptr.add(r) = acc0 + acc1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_g32_row_x86_avx2(
    qs_row: &[u8],
    scales_bytes: &[u8],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
) -> f32 {
    use std::arch::x86_64::*;
    let n_groups = xsc.len();
    let mask_0f = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let q_ptr = qs_row.as_ptr();
    let x_ptr = xq.as_ptr();
    let mut acc = 0.0f32;
    unsafe {
        for g in 0..n_groups {
            let wsc = f16_to_f32(u16::from_le_bytes([
                *scales_bytes.get_unchecked(g * 2),
                *scales_bytes.get_unchecked(g * 2 + 1),
            ]));
            let p = _mm_loadu_si128(q_ptr.add(g * 16) as *const __m128i);
            let lo = _mm_and_si128(p, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(p), mask_0f);
            let u4 = _mm256_set_m128i(hi, lo);
            let xv = _mm256_loadu_si256(x_ptr.add(g * 32) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(u4, xv);
            let p32 = _mm256_madd_epi16(p16, ones16);
            let s_lo = _mm256_castsi256_si128(p32);
            let s_hi = _mm256_extracti128_si256::<1>(p32);
            let s4 = _mm_add_epi32(s_lo, s_hi);
            let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
            let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
            let dot = _mm_cvtsi128_si32(s1) - (*xsum.get_unchecked(g) << 3);
            acc += (dot as f32) * (wsc * *xsc.get_unchecked(g));
        }
    }
    acc
}

struct Q8GemvCtx {
    wq_ptr: *const i8,
    sc_ptr: *const u8,
    xq_ptr: *const i8,
    xsc_ptr: *const f32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
    s_stride: usize,
}

fn q8_gemv_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const Q8GemvCtx) };
    let chunk = (c.rows + n_thr - 1) / n_thr;
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        static HAS_SDOT_FP16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *HAS_SDOT_FP16.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("dotprod")
                && std::arch::is_aarch64_feature_detected!("fp16")
        }) {
            unsafe { q8_gemv_chunk_aarch64_sdot(c, r0, r1) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        static HAS_AVX2_F16C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *HAS_AVX2_F16C.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        }) {
            unsafe { q8_gemv_chunk_avx2_f16c(c, r0, r1) };
            return;
        }
    }
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    for r in r0..r1 {
        let wq = unsafe { std::slice::from_raw_parts(c.wq_ptr.add(r * c.cols), c.cols) };
        let sc = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        let v = dot_q8_g32_row(wq, sc, xq, xsc);
        unsafe { *c.out_ptr.add(r) = v };
    }
}

#[cfg(target_arch = "x86_64")]
struct Q4Avx2GemvCtx {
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

#[cfg(target_arch = "x86_64")]
fn q4_avx2_gemv_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const Q4Avx2GemvCtx) };
    let chunk = (c.rows + n_thr - 1) / n_thr;
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    static HAS_F16C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *HAS_F16C.get_or_init(|| {
        std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("f16c")
    }) {
        unsafe { q4_gemv_chunk_avx2_f16c(c, r0, r1) };
        return;
    }
    let n_groups = c.cols / 32;
    let xq = unsafe { std::slice::from_raw_parts(c.xq_ptr, c.cols) };
    let xsc = unsafe { std::slice::from_raw_parts(c.xsc_ptr, n_groups) };
    let xsum = unsafe { std::slice::from_raw_parts(c.xsum_ptr, n_groups) };
    for r in r0..r1 {
        let qs = unsafe { std::slice::from_raw_parts(c.qs_ptr.add(r * c.q_stride), c.q_stride) };
        let sc = unsafe { std::slice::from_raw_parts(c.sc_ptr.add(r * c.s_stride), c.s_stride) };
        let v = unsafe { dot_q4_g32_row_x86_avx2(qs, sc, xq, xsc, xsum) };
        unsafe { *c.out_ptr.add(r) = v };
    }
}

/// Minimum matrix multiply-adds to justify waking `CpuPool` condvar worker threads.
/// Smaller matrices (e.g. Gemma 4's `256 x 256` or `256 x 1024`) execute faster inline on thread 0.
const MIN_PARALLEL_MACS: usize = 524_288;

/// Multi-threaded quantized GEMV (`Q4_G32` / `Q8_G32`) using NEON `sdot` on `aarch64`,
/// AVX2+F16C on `x86_64`, and scalar fallback elsewhere.
pub(crate) fn quant_gemv_pool(
    pool: &CpuPool,
    mat: &QuantMatrix,
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    out: &mut [f32],
) {
    let use_pool = pool.num_threads() > 1 && mat.rows >= 64 && mat.rows * mat.cols >= MIN_PARALLEL_MACS;
    match mat.fmt {
        MtpQuantFormat::Q8G32 => {
            let sc_off = q8_g32_scales_offset(mat.rows, mat.cols);
            let ctx = Q8GemvCtx {
                wq_ptr: mat.bytes.as_ptr() as *const i8,
                sc_ptr: unsafe { mat.bytes.as_ptr().add(sc_off) },
                xq_ptr: xq.as_ptr(),
                xsc_ptr: xsc.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                rows: mat.rows,
                cols: mat.cols,
                s_stride: (mat.cols / 32) * 2,
            };
            if !use_pool {
                q8_gemv_worker(0, 1, (&ctx as *const Q8GemvCtx) as usize);
            } else {
                pool.dispatch(&ctx, q8_gemv_worker);
            }
        }
        MtpQuantFormat::Q4G32 | MtpQuantFormat::Q4G32Mse => {
            #[cfg(target_arch = "x86_64")]
            {
                static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2")) {
                    let sc_off = q4_g32_scales_offset(mat.rows, mat.cols);
                    let ctx = Q4Avx2GemvCtx {
                        qs_ptr: mat.bytes.as_ptr(),
                        sc_ptr: unsafe { mat.bytes.as_ptr().add(sc_off) },
                        xq_ptr: xq.as_ptr(),
                        xsc_ptr: xsc.as_ptr(),
                        xsum_ptr: xsum.as_ptr(),
                        out_ptr: out.as_mut_ptr(),
                        rows: mat.rows,
                        cols: mat.cols,
                        q_stride: mat.cols / 2,
                        s_stride: (mat.cols / 32) * 2,
                    };
                    if !use_pool {
                        q4_avx2_gemv_worker(0, 1, (&ctx as *const Q4Avx2GemvCtx) as usize);
                    } else {
                        pool.dispatch(&ctx, q4_avx2_gemv_worker);
                    }
                    return;
                }
            }
            if !use_pool {
                let sc_off = aegon_core::quant::q4_g32_scales_offset(mat.rows, mat.cols);
                let q_stride = mat.cols / 2;
                let s_stride = (mat.cols / 32) * 2;
                for r in 0..mat.rows {
                    out[r] = crate::kernels::dot_q4_g32_row(
                        &mat.bytes[r * q_stride..(r + 1) * q_stride],
                        &mat.bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                        xq,
                        xsc,
                        xsum,
                    );
                }
            } else {
                q4_g32_gemv_pool(pool, &mat.bytes, mat.rows, mat.cols, xq, xsc, xsum, out);
            }
        }
    }
}

/// Fast SIMD dot product between `f32` query slice and `f16` (`u16`) key slice (for `f16` KV attention).
#[inline]
pub(crate) fn dot_f32_f16_u16(q: &[f32], k_f16: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { dot_f32_f16_u16_neon(q, k_f16) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        {
            static HAS_AVX2_F16C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *HAS_AVX2_F16C.get_or_init(|| {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                    && std::arch::is_x86_feature_detected!("f16c")
            }) {
                return unsafe { dot_f32_f16_u16_avx2(q, k_f16) };
            }
        }
        let mut acc = 0.0f32;
        for d in 0..q.len() {
            acc += q[d] * f16_to_f32(k_f16[d]);
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_f16_u16_neon(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    let n = q.len();
    let q_ptr = q.as_ptr();
    let k_ptr = k_f16.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let h8 = vld1q_u16(k_ptr.add(i));
            let f0: float32x4_t;
            let f1: float32x4_t;
            std::arch::asm!(
                "fcvtl {o0:v}.4s, {inp:v}.4h",
                "fcvtl2 {o1:v}.4s, {inp:v}.8h",
                inp = in(vreg) h8,
                o0 = out(vreg) f0,
                o1 = lateout(vreg) f1,
                options(pure, nomem, nostack),
            );
            acc0 = vfmaq_f32(acc0, vld1q_f32(q_ptr.add(i)), f0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(q_ptr.add(i + 4)), f1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *q_ptr.add(i) * f16_to_f32(*k_ptr.add(i));
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_u16_avx2(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let q_ptr = q.as_ptr();
    let k_ptr = k_f16.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    unsafe {
        while i + 16 <= n {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i) as *const __m128i));
            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i + 8) as *const __m128i));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptr.add(i)), k0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptr.add(i + 8)), k1, acc1);
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k_ptr.add(i) as *const __m128i));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptr.add(i)), k0, acc0);
            i += 8;
        }
        let lo = _mm256_castps256_ps128(acc0);
        let hi = _mm256_extractf128_ps::<1>(acc0);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
        let mut sum = _mm_cvtss_f32(s1);
        while i < n {
            sum += *q_ptr.add(i) * f16_to_f32(*k_ptr.add(i));
            i += 1;
        }
        sum
    }
}

/// Fast SIMD `out[d] += w * f16_to_f32(v_f16[d])` (for `f16` KV attention).
#[inline]
pub(crate) fn axpy_f32_f16_u16(w: f32, v_f16: &[u16], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { axpy_f32_f16_u16_neon(w, v_f16, out) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        {
            static HAS_AVX2_F16C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *HAS_AVX2_F16C.get_or_init(|| {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                    && std::arch::is_x86_feature_detected!("f16c")
            }) {
                unsafe { axpy_f32_f16_u16_avx2(w, v_f16, out) };
                return;
            }
        }
        for d in 0..out.len() {
            out[d] += w * f16_to_f32(v_f16[d]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_f32_f16_u16_neon(w: f32, v_f16: &[u16], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = out.len();
    let v_ptr = v_f16.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let wv = vdupq_n_f32(w);
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let h8 = vld1q_u16(v_ptr.add(i));
            let f0: float32x4_t;
            let f1: float32x4_t;
            std::arch::asm!(
                "fcvtl {o0:v}.4s, {inp:v}.4h",
                "fcvtl2 {o1:v}.4s, {inp:v}.8h",
                inp = in(vreg) h8,
                o0 = out(vreg) f0,
                o1 = lateout(vreg) f1,
                options(pure, nomem, nostack),
            );
            let o0 = vld1q_f32(o_ptr.add(i));
            let o1 = vld1q_f32(o_ptr.add(i + 4));
            vst1q_f32(o_ptr.add(i), vfmaq_f32(o0, wv, f0));
            vst1q_f32(o_ptr.add(i + 4), vfmaq_f32(o1, wv, f1));
            i += 8;
        }
        while i < n {
            *o_ptr.add(i) += w * f16_to_f32(*v_ptr.add(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f32_f16_u16_avx2(w: f32, v_f16: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let v_ptr = v_f16.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let wv = _mm256_set1_ps(w);
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let vf = _mm256_cvtph_ps(_mm_loadu_si128(v_ptr.add(i) as *const __m128i));
            let ov = _mm256_loadu_ps(o_ptr.add(i));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_fmadd_ps(wv, vf, ov));
            i += 8;
        }
        while i < n {
            *o_ptr.add(i) += w * f16_to_f32(*v_ptr.add(i));
            i += 1;
        }
    }
}

/// SIMD dot product between a raw BF16 row (`2 * x.len()` LE bytes, e.g. from mmap'd safetensors)
/// and an `f32` vector `x`.
#[cfg(test)]
pub(crate) fn dot_bf16_bytes_f32(bf16_raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_bf16_bytes_f32_neon(bf16_raw, x) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        static HAS_AVX2_FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ok = *HAS_AVX2_FMA.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        });
        if ok {
            return unsafe { dot_bf16_bytes_f32_avx2(bf16_raw, x) };
        }
    }
    #[allow(unreachable_code)]
    dot_bf16_bytes_f32_scalar(bf16_raw, x)
}

#[inline]
fn dot_bf16_bytes_f32_scalar(bf16_raw: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (i, ch) in bf16_raw.chunks_exact(2).enumerate() {
        acc += bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])) * x[i];
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_bf16_bytes_f32_neon(bf16_raw: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    let b_ptr = bf16_raw.as_ptr() as *const u16;
    let x_ptr = x.as_ptr();
    let mut i = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        while i + 8 <= n {
            let b8 = vld1q_u16(b_ptr.add(i));
            let f0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(b8))));
            let f1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_high_u16(b8))));
            let x0 = vld1q_f32(x_ptr.add(i));
            let x1 = vld1q_f32(x_ptr.add(i + 4));
            acc0 = vfmaq_f32(acc0, f0, x0);
            acc1 = vfmaq_f32(acc1, f1, x1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += bf16_to_f32(*b_ptr.add(i)) * *x_ptr.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_bytes_f32_avx2(bf16_raw: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let b_ptr = bf16_raw.as_ptr();
    let x_ptr = x.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let b8 = _mm_loadu_si128(b_ptr.add(i * 2) as *const __m128i);
            let u32_8 = _mm256_cvtepu16_epi32(b8);
            let f8 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(u32_8));
            let x8 = _mm256_loadu_ps(x_ptr.add(i));
            acc = _mm256_fmadd_ps(f8, x8, acc);
            i += 8;
        }
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps::<1>(acc);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehl_ps(s4, s4);
        let s2 = _mm_add_ps(s4, shuf);
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
        let mut sum = _mm_cvtss_f32(s1);
        while i < n {
            let lo_b = *b_ptr.add(i * 2);
            let hi_b = *b_ptr.add(i * 2 + 1);
            sum += bf16_to_f32(u16::from_le_bytes([lo_b, hi_b])) * *x_ptr.add(i);
            i += 1;
        }
        sum
    }
}

/// SIMD dot product between a raw F32 row (`4 * x.len()` LE bytes) and `x`.
#[inline]
fn dot_f32_bytes_f32(f32_raw: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (i, ch) in f32_raw.chunks_exact(4).enumerate() {
        acc += f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * x[i];
    }
    acc
}

/// SIMD dot product between a raw F16 row (`2 * x.len()` LE bytes) and `x`.
#[inline]
fn dot_f16_bytes_f32(f16_raw: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (i, ch) in f16_raw.chunks_exact(2).enumerate() {
        acc += f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])) * x[i];
    }
    acc
}

// ============================================================================
// Fast Quantized Gemma 4 Assistant Drafter (Low-RAM, Mmap Sparse Embed, f16 KV Mirror)
// ============================================================================

/// Extra slack slots in the sliding-window ring buffer so rolling back up to `SLIDING_ROLLBACK_SLACK`
/// tokens past a `sliding_window` (512) wrap boundary never clobbers still-valid earlier tokens.
const SLIDING_ROLLBACK_SLACK: usize = 64;

struct FastGemma4Layer {
    is_sliding: bool,
    head_dim: usize,
    input_layernorm: Vec<f32>,
    q_proj: QuantMatrix,
    q_norm: Vec<f32>,
    o_proj: QuantMatrix,
    post_attention_layernorm: Vec<f32>,
    pre_feedforward_layernorm: Vec<f32>,
    gate_proj: QuantMatrix,
    up_proj: QuantMatrix,
    down_proj: QuantMatrix,
    post_feedforward_layernorm: Vec<f32>,
    layer_scalar: f32,
}

struct FastMaskedEmbedder {
    num_centroids: usize,
    top_k: usize,
    vocab_size_per_centroid: usize,
    centroids: QuantMatrix,
    token_ordering: Vec<u32>,
}

/// Compact `f16` mirror of a single target KV cache layer.
struct KvMirrorF16 {
    is_sliding: bool,
    window: usize,
    ring_cap: usize, // window + SLIDING_ROLLBACK_SLACK for sliding, max_ctx for full
    n_kv_heads: usize,
    head_dim: usize,
    /// Layout: `[slot, n_kv_heads, head_dim]` in IEEE-754 f16 (`u16`).
    k: Vec<u16>,
    v: Vec<u16>,
}

impl KvMirrorF16 {
    fn new(is_sliding: bool, window: usize, max_ctx: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        let ring_cap = if is_sliding {
            (window + SLIDING_ROLLBACK_SLACK).min(max_ctx + SLIDING_ROLLBACK_SLACK)
        } else {
            max_ctx
        };
        let len = ring_cap * n_kv_heads * head_dim;
        Self {
            is_sliding,
            window,
            ring_cap,
            n_kv_heads,
            head_dim,
            k: vec![0u16; len],
            v: vec![0u16; len],
        }
    }

    #[inline]
    fn slot(&self, abs_pos: usize) -> usize {
        if self.is_sliding {
            abs_pos % self.ring_cap
        } else {
            abs_pos
        }
    }

    fn write_f32_slot(&mut self, abs_pos: usize, k_f32: &[f32], v_f32: &[f32]) -> Result<(), String> {
        if !self.is_sliding && abs_pos >= self.ring_cap {
            return Err(format!(
                "KvMirrorF16 full cache overflow: pos {abs_pos} >= max_ctx {}",
                self.ring_cap
            ));
        }
        let stride = self.n_kv_heads * self.head_dim;
        let off = self.slot(abs_pos) * stride;
        for i in 0..stride {
            self.k[off + i] = f32_to_f16_fast(k_f32[i]);
            self.v[off + i] = f32_to_f16_fast(v_f32[i]);
        }
        Ok(())
    }

    fn byte_len(&self) -> usize {
        (self.k.len() + self.v.len()) * 2
    }
}

/// Source for the target model's scaled backbone token embeddings (`embed(tok) * sqrt(backbone_H)`).
pub enum Gemma4EmbedSource {
    /// Zero-copy target `.gguf` or `.aegon` `WeightSource` (`embed` tensor).
    TargetWeights(WeightSource),
    /// Standalone in-memory table of pre-scaled embeddings (for target-free phone benchmarks / tests).
    Table {
        hidden_size: usize,
        entries: HashMap<u32, Vec<f32>>,
        fallback: Vec<f32>,
    },
}

impl Gemma4EmbedSource {
    fn lookup_scaled(&self, token_id: u32, hidden_size: usize, out: &mut [f32]) -> Result<(), String> {
        match self {
            Self::TargetWeights(ws) => {
                ws.lookup_row_f32("embed", token_id as usize, out)?;
                let scale = (hidden_size as f32).sqrt();
                for v in out.iter_mut() {
                    *v *= scale;
                }
                Ok(())
            }
            Self::Table {
                entries, fallback, ..
            } => {
                if let Some(v) = entries.get(&token_id) {
                    out.copy_from_slice(v);
                } else {
                    out.copy_from_slice(fallback);
                }
                Ok(())
            }
        }
    }
}

struct SparseHeadCtx {
    embed_ptr: *const u8,
    embed_dtype: SafetensorDtype,
    row_bytes: usize,
    hidden_size: usize,
    h_ptr: *const f32,
    cands_ptr: *const u32,
    n_cands: usize,
    out_ptr: *mut f32,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sparse_head_bf16_chunk_avx2(c: &SparseHeadCtx, i0: usize, i1: usize) {
    use std::arch::x86_64::*;
    let n = c.hidden_size;
    let x_ptr = c.h_ptr;
    for i in i0..i1 {
        let tok = unsafe { *c.cands_ptr.add(i) } as usize;
        let b_ptr = unsafe { c.embed_ptr.add(tok * c.row_bytes) };
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut d = 0usize;
        unsafe {
            while d + 16 <= n {
                let b0 = _mm_loadu_si128(b_ptr.add(d * 2) as *const __m128i);
                let b1 = _mm_loadu_si128(b_ptr.add((d + 8) * 2) as *const __m128i);
                let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
                let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b1)));
                acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x_ptr.add(d)), acc0);
                acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x_ptr.add(d + 8)), acc1);
                d += 16;
            }
            acc0 = _mm256_add_ps(acc0, acc1);
            while d + 8 <= n {
                let b0 = _mm_loadu_si128(b_ptr.add(d * 2) as *const __m128i);
                let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
                acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x_ptr.add(d)), acc0);
                d += 8;
            }
            let lo = _mm256_castps256_ps128(acc0);
            let hi = _mm256_extractf128_ps::<1>(acc0);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
            let mut sum = _mm_cvtss_f32(s1);
            while d < n {
                let lo_b = *b_ptr.add(d * 2);
                let hi_b = *b_ptr.add(d * 2 + 1);
                sum += bf16_to_f32(u16::from_le_bytes([lo_b, hi_b])) * *x_ptr.add(d);
                d += 1;
            }
            *c.out_ptr.add(i) = sum;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sparse_head_bf16_chunk_neon(c: &SparseHeadCtx, i0: usize, i1: usize) {
    let h = unsafe { std::slice::from_raw_parts(c.h_ptr, c.hidden_size) };
    for i in i0..i1 {
        let tok = unsafe { *c.cands_ptr.add(i) } as usize;
        let row = unsafe { std::slice::from_raw_parts(c.embed_ptr.add(tok * c.row_bytes), c.row_bytes) };
        let dot = unsafe { dot_bf16_bytes_f32_neon(row, h) };
        unsafe { *c.out_ptr.add(i) = dot };
    }
}

fn sparse_head_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const SparseHeadCtx) };
    let chunk = (c.n_cands + n_thr - 1) / n_thr;
    let i0 = tid * chunk;
    let i1 = (i0 + chunk).min(c.n_cands);
    if i0 >= i1 {
        return;
    }
    if c.embed_dtype == SafetensorDtype::BF16 {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { sparse_head_bf16_chunk_neon(c, i0, i1) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            static HAS_AVX2_FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *HAS_AVX2_FMA.get_or_init(|| {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }) {
                unsafe { sparse_head_bf16_chunk_avx2(c, i0, i1) };
                return;
            }
        }
    }
    let h = unsafe { std::slice::from_raw_parts(c.h_ptr, c.hidden_size) };
    for i in i0..i1 {
        let tok = unsafe { *c.cands_ptr.add(i) } as usize;
        let row = unsafe { std::slice::from_raw_parts(c.embed_ptr.add(tok * c.row_bytes), c.row_bytes) };
        let dot = match c.embed_dtype {
            SafetensorDtype::BF16 => dot_bf16_bytes_f32_scalar(row, h),
            SafetensorDtype::F32 => dot_f32_bytes_f32(row, h),
            SafetensorDtype::F16 => dot_f16_bytes_f32(row, h),
            _ => 0.0,
        };
        unsafe { *c.out_ptr.add(i) = dot };
    }
}

/// Fast quantized CPU implementation of Gemma 4 Assistant (`Gemma4AssistantForCausalLM`).
///
/// - Quantizes linear layers (`Q4_G32` or `Q8_G32`) row-by-row on load without allocating full `f32` matrices.
/// - Keeps the 134 MB `model.embed_tokens.weight` zero-copy mmap'd from `model.safetensors` and reads only
///   the 4096 selected candidate rows per drafted token using NEON/AVX2 SIMD.
/// - Maintains a compact `f16` mirror of the target's last non-shared sliding & full KV layers, updated
///   incrementally with `[pos_from, pos_to)` and supporting wrap-safe `rollback(pos)`.
/// - Zero heap allocation per drafted token.
pub struct FastGemma4MtpDrafter {
    pub cfg: Gemma4MtpConfig,
    pub quant_fmt: MtpQuantFormat,
    /// Optional confidence threshold in `(0, 1]` to stop drafting early before `k_max` (`0.0` = disabled).
    pub confidence_threshold: f32,
    /// Current valid KV mirror length (`positions 0..kv_len`).
    kv_len: usize,

    pool: CpuPool,
    embed_src: Gemma4EmbedSource,
    /// Zero-copy mmap'd safetensors backing `model.embed_tokens.weight` (sparse head reads).
    st: Arc<SafetensorsFile>,
    embed_dtype: SafetensorDtype,
    embed_row_bytes: usize,
    embed_offset: usize,

    pre_projection: QuantMatrix,
    post_projection: QuantMatrix,
    layers: Vec<FastGemma4Layer>,
    norm: Vec<f32>,
    masked_embedder: Option<FastMaskedEmbedder>,
    inv_freq_sliding: Vec<f32>,
    inv_freq_full: Vec<f32>,

    sl_kv: KvMirrorF16,
    fl_kv: KvMirrorF16,

    // Preallocated zero-allocation scratch buffers
    concat_buf: Vec<f32>,
    h: Vec<f32>,
    norm_buf: Vec<f32>,
    q_buf: Vec<f32>,
    attn_out: Vec<f32>,
    o_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
    head_tmp: Vec<f32>,
    scores_buf: Vec<f32>,
    cos_s: Vec<f32>,
    sin_s: Vec<f32>,
    cos_f: Vec<f32>,
    sin_f: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    centroid_scores: Vec<f32>,
    centroid_rank: Vec<(usize, f32)>,
    cand_ids: Vec<u32>,
    cand_scores: Vec<f32>,
    embed_scratch: Vec<f32>,
    cur_hidden: Vec<f32>,
    next_hidden: Vec<f32>,
}

impl FastGemma4MtpDrafter {
    /// Recommended quantization format for Gemma 4 Assistant (`Q8_G32`: ~12 MiB, <0.7 ms/tok,
    /// within 1.2 pp of f32 reference on both E2B and E4B).
    pub const RECOMMENDED_QUANT: MtpQuantFormat = MtpQuantFormat::Q8G32;

    /// Validate `cfg` against the target model's `Gemma4Config`.
    pub fn validate_against_target(
        cfg: &Gemma4MtpConfig,
        target: &Gemma4Config,
    ) -> Result<(), String> {
        if cfg.backbone_hidden_size != target.hidden_size {
            return Err(format!(
                "Gemma4 MTP mismatch: drafter backbone_hidden_size ({}) != target hidden_size ({})",
                cfg.backbone_hidden_size, target.hidden_size
            ));
        }
        if cfg.vocab_size != target.vocab_size {
            return Err(format!(
                "Gemma4 MTP mismatch: drafter vocab_size ({}) != target vocab_size ({})",
                cfg.vocab_size, target.vocab_size
            ));
        }
        if cfg.num_key_value_heads != target.num_key_value_heads {
            return Err(format!(
                "Gemma4 MTP mismatch: drafter num_key_value_heads ({}) != target num_key_value_heads ({})",
                cfg.num_key_value_heads, target.num_key_value_heads
            ));
        }
        if cfg.head_dim != target.head_dim {
            return Err(format!(
                "Gemma4 MTP mismatch: drafter head_dim ({}) != target head_dim ({})",
                cfg.head_dim, target.head_dim
            ));
        }
        if cfg.global_head_dim != target.global_head_dim {
            return Err(format!(
                "Gemma4 MTP mismatch: drafter global_head_dim ({}) != target global_head_dim ({})",
                cfg.global_head_dim, target.global_head_dim
            ));
        }
        Ok(())
    }

    /// Load and validate a fast quantized Gemma 4 Assistant drafter for a specific target model.
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        target_cfg: &Gemma4Config,
        target_weights: WeightSource,
        fmt: MtpQuantFormat,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = Gemma4MtpConfig::from_file(dir.join("config.json"))?;
        Self::validate_against_target(&cfg, target_cfg)?;
        let st = Arc::new(SafetensorsFile::open(dir.join("model.safetensors"))?);
        Self::from_parts(
            cfg,
            st,
            Gemma4EmbedSource::TargetWeights(target_weights),
            fmt,
            max_ctx,
            num_threads,
        )
    }

    /// Load a fast quantized Gemma 4 Assistant drafter with a custom/standalone embedding source
    /// (e.g., for target-free phone benchmarks or synthetic tests).
    pub fn load_standalone(
        dir: impl AsRef<Path>,
        embed_src: Gemma4EmbedSource,
        fmt: MtpQuantFormat,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = Gemma4MtpConfig::from_file(dir.join("config.json"))?;
        let st = Arc::new(SafetensorsFile::open(dir.join("model.safetensors"))?);
        Self::from_parts(cfg, st, embed_src, fmt, max_ctx, num_threads)
    }

    /// Construct from parsed config + mmap'd/in-memory `SafetensorsFile`.
    pub fn from_parts(
        cfg: Gemma4MtpConfig,
        st: Arc<SafetensorsFile>,
        embed_src: Gemma4EmbedSource,
        fmt: MtpQuantFormat,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let bh = cfg.backbone_hidden_size;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let n_thr = num_threads.max(1);

        let pre_projection =
            QuantMatrix::from_safetensors(&st, "pre_projection.weight", h, 2 * bh, fmt, n_thr)?;
        let post_projection =
            QuantMatrix::from_safetensors(&st, "post_projection.weight", bh, h, fmt, n_thr)?;
        let norm = st.read_f32_checked_ref("model.norm.weight", &[h])?;

        // Validate and locate mmap'd model.embed_tokens.weight (never copied to heap!)
        let (emb_info, emb_raw) =
            st.tensor_bytes_checked("model.embed_tokens.weight", &[vocab, h])?;
        let embed_dtype = emb_info.dtype;
        let embed_row_bytes = h * embed_dtype.elem_bytes();
        // Record pointer offset relative to st's raw slice by verifying via tensor_bytes on use;
        // store byte offset inside raw tensor slice = 0 (we fetch pointer via tensor_bytes on step,
        // or store start offset relative to the base tensor slice).
        let _ = emb_raw.len();
        let embed_offset = 0usize;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let hd = cfg.layer_head_dim(l);
            let q_dim = cfg.num_attention_heads * hd;

            let scalar_v = st.read_f32_checked_ref(&format!("{p}.layer_scalar"), &[1])?;
            layers.push(FastGemma4Layer {
                is_sliding,
                head_dim: hd,
                input_layernorm: st
                    .read_f32_checked_ref(&format!("{p}.input_layernorm.weight"), &[h])?,
                q_proj: QuantMatrix::from_safetensors(
                    &st,
                    &format!("{p}.self_attn.q_proj.weight"),
                    q_dim,
                    h,
                    fmt,
                    n_thr,
                )?,
                q_norm: st.read_f32_checked_ref(&format!("{p}.self_attn.q_norm.weight"), &[hd])?,
                o_proj: QuantMatrix::from_safetensors(
                    &st,
                    &format!("{p}.self_attn.o_proj.weight"),
                    h,
                    q_dim,
                    fmt,
                    n_thr,
                )?,
                post_attention_layernorm: st.read_f32_checked_ref(
                    &format!("{p}.post_attention_layernorm.weight"),
                    &[h],
                )?,
                pre_feedforward_layernorm: st.read_f32_checked_ref(
                    &format!("{p}.pre_feedforward_layernorm.weight"),
                    &[h],
                )?,
                gate_proj: QuantMatrix::from_safetensors(
                    &st,
                    &format!("{p}.mlp.gate_proj.weight"),
                    inter,
                    h,
                    fmt,
                    n_thr,
                )?,
                up_proj: QuantMatrix::from_safetensors(
                    &st,
                    &format!("{p}.mlp.up_proj.weight"),
                    inter,
                    h,
                    fmt,
                    n_thr,
                )?,
                down_proj: QuantMatrix::from_safetensors(
                    &st,
                    &format!("{p}.mlp.down_proj.weight"),
                    h,
                    inter,
                    fmt,
                    n_thr,
                )?,
                post_feedforward_layernorm: st.read_f32_checked_ref(
                    &format!("{p}.post_feedforward_layernorm.weight"),
                    &[h],
                )?,
                layer_scalar: scalar_v[0],
            });
        }

        let masked_embedder = if cfg.use_ordered_embeddings {
            if vocab % cfg.num_centroids != 0 {
                return Err(format!(
                    "vocab_size ({vocab}) not divisible by num_centroids ({})",
                    cfg.num_centroids
                ));
            }
            let centroids = QuantMatrix::from_safetensors(
                &st,
                "masked_embedding.centroids.weight",
                cfg.num_centroids,
                h,
                fmt,
                n_thr,
            )?;
            let token_ordering = st.read_u32_indices_ref("masked_embedding.token_ordering")?;
            if token_ordering.len() != vocab {
                return Err(format!(
                    "masked_embedding.token_ordering len {} != vocab_size {vocab}",
                    token_ordering.len()
                ));
            }
            if let Some(&bad) = token_ordering.iter().find(|&&id| (id as usize) >= vocab) {
                return Err(format!(
                    "masked_embedding.token_ordering contains out-of-range token id {bad} >= vocab_size {vocab}"
                ));
            }
            Some(FastMaskedEmbedder {
                num_centroids: cfg.num_centroids,
                top_k: cfg.centroid_intermediate_top_k,
                vocab_size_per_centroid: vocab / cfg.num_centroids,
                centroids,
                token_ordering,
            })
        } else {
            None
        };

        let half_s = cfg.head_dim / 2;
        let inv_freq_sliding: Vec<f32> = (0..half_s)
            .map(|k| 1.0 / cfg.rope_theta_sliding.powf((2 * k) as f32 / cfg.head_dim as f32))
            .collect();

        let half_f = cfg.global_head_dim / 2;
        let rope_angles =
            ((cfg.partial_rotary_factor_full * cfg.global_head_dim as f32) / 2.0) as usize;
        let inv_freq_full: Vec<f32> = (0..half_f)
            .map(|k| {
                if k < rope_angles {
                    1.0 / cfg
                        .rope_theta_full
                        .powf((2 * k) as f32 / cfg.global_head_dim as f32)
                } else {
                    0.0
                }
            })
            .collect();

        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q_dim = cfg.num_attention_heads * max_hd;
        let max_act = (2 * bh).max(h).max(inter).max(max_q_dim);
        let cand_cap = masked_embedder
            .as_ref()
            .map(|m| m.top_k * m.vocab_size_per_centroid)
            .unwrap_or(vocab);
        let cent_cap = masked_embedder
            .as_ref()
            .map(|m| m.num_centroids)
            .unwrap_or(0);

        let sl_kv = KvMirrorF16::new(
            true,
            cfg.sliding_window,
            max_ctx,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let fl_kv = KvMirrorF16::new(
            false,
            max_ctx,
            max_ctx,
            cfg.num_key_value_heads,
            cfg.global_head_dim,
        );

        Ok(Self {
            cfg,
            quant_fmt: fmt,
            confidence_threshold: 0.0,
            kv_len: 0,
            pool: CpuPool::new(n_thr),
            embed_src,
            st,
            embed_dtype,
            embed_row_bytes,
            embed_offset,
            pre_projection,
            post_projection,
            layers,
            norm,
            masked_embedder,
            inv_freq_sliding,
            inv_freq_full,
            sl_kv,
            fl_kv,
            concat_buf: vec![0.0f32; 2 * bh],
            h: vec![0.0f32; h],
            norm_buf: vec![0.0f32; h],
            q_buf: vec![0.0f32; max_q_dim],
            attn_out: vec![0.0f32; max_q_dim],
            o_buf: vec![0.0f32; h],
            gate_buf: vec![0.0f32; inter],
            up_buf: vec![0.0f32; inter],
            down_buf: vec![0.0f32; h],
            head_tmp: vec![0.0f32; max_hd],
            scores_buf: vec![0.0f32; max_ctx.max(1)],
            cos_s: vec![0.0f32; half_s],
            sin_s: vec![0.0f32; half_s],
            cos_f: vec![0.0f32; half_f],
            sin_f: vec![0.0f32; half_f],
            act_q: vec![0i8; max_act],
            act_sc: vec![0.0f32; max_act / 32],
            act_sum: vec![0i32; max_act / 32],
            centroid_scores: vec![0.0f32; cent_cap],
            centroid_rank: Vec::with_capacity(cent_cap),
            cand_ids: vec![0u32; cand_cap],
            cand_scores: vec![0.0f32; cand_cap],
            embed_scratch: vec![0.0f32; bh],
            cur_hidden: vec![0.0f32; bh],
            next_hidden: vec![0.0f32; bh],
        })
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Compare live sliding + full KV mirror contents against another drafter (used to verify
    /// state parity after mixed rounds vs a fresh drafter fed the same real history).
    pub fn state_equals(&self, other: &Self) -> bool {
        if self.kv_len != other.kv_len {
            return false;
        }
        let sl_start = self.kv_len.saturating_sub(self.cfg.sliding_window);
        let sl_stride = self.cfg.num_key_value_heads * self.cfg.head_dim;
        for p in sl_start..self.kv_len {
            let s1 = p % self.sl_kv.ring_cap;
            let s2 = p % other.sl_kv.ring_cap;
            if self.sl_kv.k[s1 * sl_stride..(s1 + 1) * sl_stride]
                != other.sl_kv.k[s2 * sl_stride..(s2 + 1) * sl_stride]
                || self.sl_kv.v[s1 * sl_stride..(s1 + 1) * sl_stride]
                    != other.sl_kv.v[s2 * sl_stride..(s2 + 1) * sl_stride]
            {
                return false;
            }
        }
        let fl_stride = self.cfg.num_key_value_heads * self.cfg.global_head_dim;
        let fl_len = self.kv_len * fl_stride;
        self.fl_kv.k[..fl_len] == other.fl_kv.k[..fl_len]
            && self.fl_kv.v[..fl_len] == other.fl_kv.v[..fl_len]
    }

    /// Heap bytes occupied by quantized weights + norms + token_ordering (excludes zero-copy mmap'd embedding table).
    pub fn quantized_weight_bytes(&self) -> usize {
        let mut total = self.pre_projection.byte_len()
            + self.post_projection.byte_len()
            + self.norm.len() * 4;
        for l in &self.layers {
            total += l.q_proj.byte_len()
                + l.o_proj.byte_len()
                + l.gate_proj.byte_len()
                + l.up_proj.byte_len()
                + l.down_proj.byte_len()
                + (l.input_layernorm.len()
                    + l.q_norm.len()
                    + l.post_attention_layernorm.len()
                    + l.pre_feedforward_layernorm.len()
                    + l.post_feedforward_layernorm.len())
                    * 4;
        }
        if let Some(me) = &self.masked_embedder {
            total += me.centroids.byte_len() + me.token_ordering.len() * 4;
        }
        total
    }

    /// Heap bytes occupied by the compact `f16` KV mirrors.
    pub fn kv_mirror_bytes(&self) -> usize {
        self.sl_kv.byte_len() + self.fl_kv.byte_len()
    }

    /// Incrementally copy target KV slots `[pos_from, pos_to)` from target `KvCacheView`s into
    /// the drafter's compact `f16` KV mirrors and update `kv_len = pos_to`.
    pub fn sync_kv_from_views(
        &mut self,
        pos_from: usize,
        pos_to: usize,
        sl_view: &KvCacheView<'_>,
        fl_view: &KvCacheView<'_>,
    ) -> Result<(), String> {
        if pos_from > pos_to {
            return Err(format!("sync_kv_from_views: pos_from ({pos_from}) > pos_to ({pos_to})"));
        }
        if pos_to > sl_view.kv_len || pos_to > fl_view.kv_len {
            return Err(format!(
                "sync_kv_from_views: pos_to ({pos_to}) exceeds view kv_len (sl={}, fl={})",
                sl_view.kv_len, fl_view.kv_len
            ));
        }
        let sl_stride = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let fl_stride = self.cfg.num_key_value_heads * self.cfg.global_head_dim;
        for p in pos_from..pos_to {
            let sl_slot = if sl_view.is_sliding {
                p % sl_view.capacity
            } else {
                p
            };
            let fl_slot = if fl_view.is_sliding {
                p % fl_view.capacity
            } else {
                p
            };
            self.sl_kv.write_f32_slot(
                p,
                &sl_view.k[sl_slot * sl_stride..(sl_slot + 1) * sl_stride],
                &sl_view.v[sl_slot * sl_stride..(sl_slot + 1) * sl_stride],
            )?;
            self.fl_kv.write_f32_slot(
                p,
                &fl_view.k[fl_slot * fl_stride..(fl_slot + 1) * fl_stride],
                &fl_view.v[fl_slot * fl_stride..(fl_slot + 1) * fl_stride],
            )?;
        }
        self.kv_len = pos_to;
        Ok(())
    }

    /// Incrementally push flat contiguous `[n * n_kv * head_dim]` target KV slices for positions
    /// `[pos_from, pos_to)` directly into the compact `f16` mirrors.
    pub fn push_kv_range(
        &mut self,
        pos_from: usize,
        pos_to: usize,
        sl_k: &[f32],
        sl_v: &[f32],
        fl_k: &[f32],
        fl_v: &[f32],
    ) -> Result<(), String> {
        let count = pos_to
            .checked_sub(pos_from)
            .ok_or("push_kv_range: pos_from > pos_to")?;
        let sl_stride = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let fl_stride = self.cfg.num_key_value_heads * self.cfg.global_head_dim;
        if sl_k.len() < count * sl_stride
            || sl_v.len() < count * sl_stride
            || fl_k.len() < count * fl_stride
            || fl_v.len() < count * fl_stride
        {
            return Err("push_kv_range: slice too short for [pos_from, pos_to)".into());
        }
        for i in 0..count {
            let p = pos_from + i;
            self.sl_kv.write_f32_slot(
                p,
                &sl_k[i * sl_stride..(i + 1) * sl_stride],
                &sl_v[i * sl_stride..(i + 1) * sl_stride],
            )?;
            self.fl_kv.write_f32_slot(
                p,
                &fl_k[i * fl_stride..(i + 1) * fl_stride],
                &fl_v[i * fl_stride..(i + 1) * fl_stride],
            )?;
        }
        self.kv_len = pos_to;
        Ok(())
    }

    /// Run one quantized forward step using internal `f16` KV mirrors at `position_id`.
    /// Returns `(argmax_token, top1_softmax_prob, top1_minus_top2_margin)`. Zero allocations.
    pub fn step_internal(
        &mut self,
        scaled_token_embed: &[f32],
        prev_hidden: &[f32],
        position_id: usize,
        out_next_hidden: &mut [f32],
    ) -> Result<(u32, f32, f32), String> {
        let bh = self.cfg.backbone_hidden_size;
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.rms_norm_eps;
        let n_heads = self.cfg.num_attention_heads;
        let kv_len = self.kv_len;

        // 1. concat([embed, prev_hidden]) -> quantize -> pre_projection -> h
        self.concat_buf[..bh].copy_from_slice(scaled_token_embed);
        self.concat_buf[bh..2 * bh].copy_from_slice(prev_hidden);
        quantize_act_q8_g32(
            &self.concat_buf[..2 * bh],
            &mut self.act_q[..2 * bh],
            &mut self.act_sc[..2 * bh / 32],
            &mut self.act_sum[..2 * bh / 32],
        );
        quant_gemv_pool(
            &self.pool,
            &self.pre_projection,
            &self.act_q[..2 * bh],
            &self.act_sc[..2 * bh / 32],
            &self.act_sum[..2 * bh / 32],
            &mut self.h,
        );

        // 2. Precompute RoPE cos/sin for constant position_id
        let pos_f = position_id as f32;
        for (i, &inv_f) in self.inv_freq_sliding.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_s[i] = ang.cos();
            self.sin_s[i] = ang.sin();
        }
        for (i, &inv_f) in self.inv_freq_full.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_f[i] = ang.cos();
            self.sin_f[i] = ang.sin();
        }

        // 3. Four Q-only KV-shared decoder layers
        for layer in &self.layers {
            let hd = layer.head_dim;
            let q_dim = n_heads * hd;
            let kv = if layer.is_sliding {
                &self.sl_kv
            } else {
                &self.fl_kv
            };
            let n_kv = kv.n_kv_heads;
            let gqa_group = n_heads / n_kv;
            let kv_stride = n_kv * hd;

            rmsnorm(&self.h, &layer.input_layernorm, eps, &mut self.norm_buf);
            quantize_act_q8_g32(
                &self.norm_buf[..h],
                &mut self.act_q[..h],
                &mut self.act_sc[..h / 32],
                &mut self.act_sum[..h / 32],
            );
            quant_gemv_pool(
                &self.pool,
                &layer.q_proj,
                &self.act_q[..h],
                &self.act_sc[..h / 32],
                &self.act_sum[..h / 32],
                &mut self.q_buf[..q_dim],
            );

            let (cos, sin) = if layer.is_sliding {
                (&self.cos_s[..hd / 2], &self.sin_s[..hd / 2])
            } else {
                (&self.cos_f[..hd / 2], &self.sin_f[..hd / 2])
            };
            for head in 0..n_heads {
                let sl = &mut self.q_buf[head * hd..(head + 1) * hd];
                rmsnorm(sl, &layer.q_norm, eps, &mut self.head_tmp[..hd]);
                apply_rope_head(&mut self.head_tmp[..hd], cos, sin);
                sl.copy_from_slice(&self.head_tmp[..hd]);
            }

            let start_pos = if layer.is_sliding && kv_len > kv.window {
                kv_len - kv.window
            } else {
                0
            };
            let seq_len = kv_len - start_pos;

            for head in 0..n_heads {
                let kvh = head / gqa_group;
                let qh = &self.q_buf[head * hd..(head + 1) * hd];
                let out_h = &mut self.attn_out[head * hd..(head + 1) * hd];
                out_h.fill(0.0);
                if seq_len == 0 {
                    continue;
                }
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let abs_p = start_pos + t;
                    let slot = kv.slot(abs_p);
                    let k_base = slot * kv_stride + kvh * hd;
                    let dot = dot_f32_f16_u16(qh, &kv.k[k_base..k_base + hd]);
                    self.scores_buf[t] = dot;
                    if dot > max_s {
                        max_s = dot;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    let e = (self.scores_buf[t] - max_s).exp();
                    self.scores_buf[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;
                for t in 0..seq_len {
                    let w = self.scores_buf[t] * inv_sum;
                    let abs_p = start_pos + t;
                    let slot = kv.slot(abs_p);
                    let v_base = slot * kv_stride + kvh * hd;
                    axpy_f32_f16_u16(w, &kv.v[v_base..v_base + hd], out_h);
                }
            }

            quantize_act_q8_g32(
                &self.attn_out[..q_dim],
                &mut self.act_q[..q_dim],
                &mut self.act_sc[..q_dim / 32],
                &mut self.act_sum[..q_dim / 32],
            );
            quant_gemv_pool(
                &self.pool,
                &layer.o_proj,
                &self.act_q[..q_dim],
                &self.act_sc[..q_dim / 32],
                &self.act_sum[..q_dim / 32],
                &mut self.o_buf,
            );
            rmsnorm(
                &self.o_buf,
                &layer.post_attention_layernorm,
                eps,
                &mut self.norm_buf,
            );
            for i in 0..h {
                self.h[i] += self.norm_buf[i];
            }

            // --- GeGLU MLP ---
            rmsnorm(
                &self.h,
                &layer.pre_feedforward_layernorm,
                eps,
                &mut self.norm_buf,
            );
            quantize_act_q8_g32(
                &self.norm_buf[..h],
                &mut self.act_q[..h],
                &mut self.act_sc[..h / 32],
                &mut self.act_sum[..h / 32],
            );
            quant_gemv_pool(
                &self.pool,
                &layer.gate_proj,
                &self.act_q[..h],
                &self.act_sc[..h / 32],
                &self.act_sum[..h / 32],
                &mut self.gate_buf,
            );
            quant_gemv_pool(
                &self.pool,
                &layer.up_proj,
                &self.act_q[..h],
                &self.act_sc[..h / 32],
                &self.act_sum[..h / 32],
                &mut self.up_buf,
            );
            for i in 0..inter {
                self.gate_buf[i] = gelu_pytorch_tanh(self.gate_buf[i]) * self.up_buf[i];
            }
            quantize_act_q8_g32(
                &self.gate_buf[..inter],
                &mut self.act_q[..inter],
                &mut self.act_sc[..inter / 32],
                &mut self.act_sum[..inter / 32],
            );
            quant_gemv_pool(
                &self.pool,
                &layer.down_proj,
                &self.act_q[..inter],
                &self.act_sc[..inter / 32],
                &self.act_sum[..inter / 32],
                &mut self.down_buf,
            );
            rmsnorm(
                &self.down_buf,
                &layer.post_feedforward_layernorm,
                eps,
                &mut self.norm_buf,
            );
            for i in 0..h {
                self.h[i] += self.norm_buf[i];
            }

            if layer.layer_scalar != 1.0 {
                let s = layer.layer_scalar;
                for v in &mut self.h {
                    *v *= s;
                }
            }
        }

        // 4. Final RMSNorm -> post_projection + sparse centroid-masked head (mmap'd BF16 rows)
        rmsnorm(&self.h, &self.norm, eps, &mut self.norm_buf);
        quantize_act_q8_g32(
            &self.norm_buf[..h],
            &mut self.act_q[..h],
            &mut self.act_sc[..h / 32],
            &mut self.act_sum[..h / 32],
        );
        quant_gemv_pool(
            &self.pool,
            &self.post_projection,
            &self.act_q[..h],
            &self.act_sc[..h / 32],
            &self.act_sum[..h / 32],
            out_next_hidden,
        );

        let (_, embed_raw) = self.st.tensor_bytes("model.embed_tokens.weight")?;
        let embed_base = unsafe { embed_raw.as_ptr().add(self.embed_offset) };

        let n_cands = if let Some(me) = &self.masked_embedder {
            quant_gemv_pool(
                &self.pool,
                &me.centroids,
                &self.act_q[..h],
                &self.act_sc[..h / 32],
                &self.act_sum[..h / 32],
                &mut self.centroid_scores,
            );
            self.centroid_rank.clear();
            for (idx, &score) in self.centroid_scores.iter().enumerate() {
                self.centroid_rank.push((idx, score));
            }
            let k_cent = me.top_k.min(me.num_centroids);
            if k_cent < self.centroid_rank.len() {
                self.centroid_rank.select_nth_unstable_by(k_cent, |a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
                });
                self.centroid_rank.truncate(k_cent);
            }
            let per_c = me.vocab_size_per_centroid;
            let mut n = 0usize;
            for &(c_idx, _) in &self.centroid_rank {
                let cluster = &me.token_ordering[c_idx * per_c..(c_idx + 1) * per_c];
                self.cand_ids[n..n + per_c].copy_from_slice(cluster);
                n += per_c;
            }
            n
        } else {
            let vocab = self.cfg.vocab_size;
            for i in 0..vocab {
                self.cand_ids[i] = i as u32;
            }
            vocab
        };

        let ctx = SparseHeadCtx {
            embed_ptr: embed_base,
            embed_dtype: self.embed_dtype,
            row_bytes: self.embed_row_bytes,
            hidden_size: h,
            h_ptr: self.norm_buf.as_ptr(),
            cands_ptr: self.cand_ids.as_ptr(),
            n_cands,
            out_ptr: self.cand_scores.as_mut_ptr(),
        };
        if self.pool.num_threads() <= 1 || n_cands < 256 {
            sparse_head_worker(0, 1, (&ctx as *const SparseHeadCtx) as usize);
        } else {
            self.pool.dispatch(&ctx, sparse_head_worker);
        }

        // Find top-1, top-2, and softmax probability over the active candidates (zero alloc)
        let mut best_tok = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        let mut second_v = f32::NEG_INFINITY;
        for i in 0..n_cands {
            let v = self.cand_scores[i];
            let tok = self.cand_ids[i];
            if v > best_v || (v == best_v && tok < best_tok) {
                second_v = best_v;
                best_v = v;
                best_tok = tok;
            } else if v > second_v {
                second_v = v;
            }
        }
        let mut sum_exp = 0.0f32;
        for i in 0..n_cands {
            let d = self.cand_scores[i] - best_v;
            if d > -20.0 {
                sum_exp += d.exp();
            }
        }
        let top1_prob = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        let margin = if second_v.is_finite() {
            best_v - second_v
        } else {
            f32::INFINITY
        };
        Ok((best_tok, top1_prob, margin))
    }

    /// Draft up to `k_max` tokens while also returning per-token `(top1_prob, margin)` for ablations.
    pub fn draft_with_stats(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_probs: &mut Vec<f32>,
        out_margins: &mut Vec<f32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_probs.clear();
        out_margins.clear();
        if k_max == 0 {
            return Ok(());
        }
        let bh = self.cfg.backbone_hidden_size;
        if last_hidden.len() != bh {
            return Err(format!(
                "FastGemma4MtpDrafter::draft: last_hidden len {} != backbone_hidden_size {bh}",
                last_hidden.len()
            ));
        }

        let pos_id = self.kv_len;
        let thresh = self.confidence_threshold;
        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let mut cur_h = std::mem::take(&mut self.cur_hidden);
        let mut nxt_h = std::mem::take(&mut self.next_hidden);
        cur_h.copy_from_slice(last_hidden);

        let mut tok = last_token;
        let res = (|| -> Result<(), String> {
            for _ in 0..k_max {
                self.embed_src.lookup_scaled(tok, bh, &mut embed_buf)?;
                let (pred, prob, margin) =
                    self.step_internal(&embed_buf, &cur_h, pos_id, &mut nxt_h)?;
                out_tokens.push(pred);
                out_probs.push(prob);
                out_margins.push(margin);
                if thresh > 0.0 && prob < thresh {
                    break;
                }
                tok = pred;
                std::mem::swap(&mut cur_h, &mut nxt_h);
            }
            Ok(())
        })();

        self.embed_scratch = embed_buf;
        self.cur_hidden = cur_h;
        self.next_hidden = nxt_h;
        res
    }
}

impl MtpDrafter for FastGemma4MtpDrafter {
    fn draft(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        // Zero allocation: avoid touching a third Vec by reusing inline loop
        out_tokens.clear();
        out_confidence.clear();
        if k_max == 0 {
            return Ok(());
        }
        let bh = self.cfg.backbone_hidden_size;
        if last_hidden.len() != bh {
            return Err(format!(
                "FastGemma4MtpDrafter::draft: last_hidden len {} != backbone_hidden_size {bh}",
                last_hidden.len()
            ));
        }

        let pos_id = self.kv_len;
        let thresh = self.confidence_threshold;
        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let mut cur_h = std::mem::take(&mut self.cur_hidden);
        let mut nxt_h = std::mem::take(&mut self.next_hidden);
        cur_h.copy_from_slice(last_hidden);

        let mut tok = last_token;
        let res = (|| -> Result<(), String> {
            for _ in 0..k_max {
                self.embed_src.lookup_scaled(tok, bh, &mut embed_buf)?;
                let (pred, prob, _margin) =
                    self.step_internal(&embed_buf, &cur_h, pos_id, &mut nxt_h)?;
                out_tokens.push(pred);
                out_confidence.push(prob);
                if thresh > 0.0 && prob < thresh {
                    break;
                }
                tok = pred;
                std::mem::swap(&mut cur_h, &mut nxt_h);
            }
            Ok(())
        })();

        self.embed_scratch = embed_buf;
        self.cur_hidden = cur_h;
        self.next_hidden = nxt_h;
        res
    }

    fn commit(&mut self, accepted_tokens: &[u32], real_hiddens: &[f32]) -> Result<(), String> {
        let expected = accepted_tokens.len() * self.cfg.backbone_hidden_size;
        if real_hiddens.len() != expected {
            return Err(format!(
                "FastGemma4MtpDrafter::commit: real_hiddens len {} != {} * {}",
                real_hiddens.len(),
                accepted_tokens.len(),
                self.cfg.backbone_hidden_size
            ));
        }
        // Gemma 4 Assistant has no KV cache of its own; target KV slots are synced incrementally
        // via `sync_kv_from_views` / `push_kv_range`.
        Ok(())
    }

    fn reset(&mut self) {
        self.kv_len = 0;
    }

    fn rollback(&mut self, pos: usize) {
        assert!(
            pos <= self.kv_len,
            "FastGemma4MtpDrafter::rollback({pos}) > kv_len ({})",
            self.kv_len
        );
        self.kv_len = pos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::mtp_weights::{SafetensorDtype, encode_safetensors};
    use aegon_core::quant::quantize_row_q4_g32;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            b.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        b
    }

    fn i64_bytes(vals: &[i64]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn f16_kv_helpers_match_scalar() {
        for n in [7usize, 8, 16, 33, 128, 256, 512] {
            let q: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
            // Finite half floats with both signs and a spread of exponents.
            let k: Vec<u16> = (0..n)
                .map(|i| ((i as u16 % 2) << 15) | ((8 + (i as u16 % 12)) << 10) | (i as u16 * 73 % 1024))
                .collect();
            let want: f64 = q.iter().zip(&k).map(|(a, &b)| *a as f64 * f16_to_f32(b) as f64).sum();
            let mag: f64 = q.iter().zip(&k).map(|(a, &b)| (*a as f64 * f16_to_f32(b) as f64).abs()).sum();
            let got = dot_f32_f16_u16(&q, &k) as f64;
            assert!((got - want).abs() <= 1e-5 * mag.max(1e-6), "n={n}: {got} vs {want}");

            let mut out = q.clone();
            axpy_f32_f16_u16(0.37, &k, &mut out);
            for d in 0..n {
                let want = q[d] + 0.37 * f16_to_f32(k[d]);
                assert!((out[d] - want).abs() <= 1e-5 * want.abs().max(1.0), "n={n} d={d}");
            }
        }
    }

    #[test]
    fn simd_q8_q4_bf16_match_scalar() {
        let cols = 256usize;
        let w_f32: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).sin() * 1.4).collect();
        let x_f32: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.23).cos() * 0.9).collect();

        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; cols / 32];
        let mut xsum = vec![0i32; cols / 32];
        quantize_act_q8_g32(&x_f32, &mut xq, &mut xsc, &mut xsum);

        // Q8_G32
        let mut wq8 = vec![0u8; cols];
        let mut sc8 = vec![0u8; (cols / 32) * 2];
        aegon_core::mtp_weights::quantize_row_q8_g32(&w_f32, &mut wq8, &mut sc8);
        let wq8_i8: Vec<i8> = wq8.iter().map(|&b| b as i8).collect();
        let simd_q8 = dot_q8_g32_row(&wq8_i8, &sc8, &xq, &xsc);
        let ref_q8 = dot_q8_g32_row_scalar(&wq8_i8, &sc8, &xq, &xsc);
        assert!(
            (simd_q8 - ref_q8).abs() < 1e-4,
            "q8 simd={simd_q8} scalar={ref_q8}"
        );

        // Q4_G32 via QuantMatrix + quant_gemv_pool
        let mut qs4 = vec![0u8; cols / 2];
        let mut sc4_u16 = vec![0u16; cols / 32];
        quantize_row_q4_g32(&w_f32, &mut qs4, &mut sc4_u16);
        let mut sc4_bytes = Vec::with_capacity((cols / 32) * 2);
        for h in sc4_u16 {
            sc4_bytes.extend_from_slice(&h.to_le_bytes());
        }
        let sc_off = q4_g32_scales_offset(1, cols);
        let mut mat_bytes = vec![0u8; sc_off + sc4_bytes.len()];
        mat_bytes[..qs4.len()].copy_from_slice(&qs4);
        mat_bytes[sc_off..sc_off + sc4_bytes.len()].copy_from_slice(&sc4_bytes);
        let mat = QuantMatrix {
            fmt: MtpQuantFormat::Q4G32,
            rows: 1,
            cols,
            bytes: mat_bytes,
        };
        let pool = CpuPool::new(1);
        let mut out_q4 = [0.0f32; 1];
        quant_gemv_pool(&pool, &mat, &xq, &xsc, &xsum, &mut out_q4);
        let ref_q4 = crate::kernels::dot_q4_g32_row(&qs4, &sc4_bytes, &xq, &xsc, &xsum);
        assert!(
            (out_q4[0] - ref_q4).abs() < 1e-4,
            "q4 simd={} ref={ref_q4}",
            out_q4[0]
        );

        // BF16 sparse dot
        let raw_bf16 = bf16_bytes(&w_f32);
        let simd_bf16 = dot_bf16_bytes_f32(&raw_bf16, &x_f32);
        let ref_bf16 = dot_bf16_bytes_f32_scalar(&raw_bf16, &x_f32);
        assert!(
            (simd_bf16 - ref_bf16).abs() < 1e-4,
            "bf16 simd={simd_bf16} scalar={ref_bf16}"
        );
    }

    #[test]
    fn fast_gemma4_config_validation_rejects_mismatches() {
        let drafter_cfg = Gemma4MtpConfig {
            backbone_hidden_size: 1536,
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
        };
        let mut target = Gemma4Config::from_json_bytes(
            br#"{"hidden_size":1536,"vocab_size":262144,"num_key_value_heads":1,"head_dim":256,"global_head_dim":512}"#,
        )
        .unwrap();
        assert!(FastGemma4MtpDrafter::validate_against_target(&drafter_cfg, &target).is_ok());

        target.hidden_size = 2560;
        let err = FastGemma4MtpDrafter::validate_against_target(&drafter_cfg, &target).unwrap_err();
        assert!(err.contains("backbone_hidden_size"), "unexpected err: {err}");

        target.hidden_size = 1536;
        target.num_key_value_heads = 2;
        let err2 = FastGemma4MtpDrafter::validate_against_target(&drafter_cfg, &target).unwrap_err();
        assert!(err2.contains("num_key_value_heads"), "unexpected err: {err2}");
    }

    #[test]
    fn fast_gemma4_sliding_window_wrap_past_512_and_rollback_matches_reference() {
        // Synthetic drafter with cols divisible by 32 and real sliding_window = 512!
        let bh = 32usize;
        let h = 32usize;
        let inter = 32usize;
        let vocab = 64usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let hd_s = 32usize;
        let hd_f = 64usize;
        let win = 512usize;

        let cfg = Gemma4MtpConfig {
            backbone_hidden_size: bh,
            hidden_size: h,
            intermediate_size: inter,
            vocab_size: vocab,
            num_hidden_layers: 2,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd_s,
            global_head_dim: hd_f,
            sliding_window: win,
            rms_norm_eps: 1e-6,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 0.25,
            layer_types: vec![LayerType::Sliding, LayerType::Full],
            use_ordered_embeddings: true,
            num_centroids: 8,
            centroid_intermediate_top_k: 4,
        };

        let fill = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 + seed) * 0.17).sin() * 0.25).collect()
        };
        let ones = |n: usize| vec![1.0f32; n];

        let pre = bf16_bytes(&fill(h * 2 * bh, 1.0));
        let post = bf16_bytes(&fill(bh * h, 2.0));
        let norm = bf16_bytes(&ones(h));
        let emb = bf16_bytes(&fill(vocab * h, 3.0));
        let cent = bf16_bytes(&fill(8 * h, 4.0));
        let ordering = i64_bytes(&(0..vocab as i64).rev().collect::<Vec<_>>());

        let l0_in = bf16_bytes(&ones(h));
        let l0_q = bf16_bytes(&fill(n_heads * hd_s * h, 5.0));
        let l0_qn = bf16_bytes(&ones(hd_s));
        let l0_o = bf16_bytes(&fill(h * n_heads * hd_s, 6.0));
        let l0_pan = bf16_bytes(&ones(h));
        let l0_pfn = bf16_bytes(&ones(h));
        let l0_gate = bf16_bytes(&fill(inter * h, 7.0));
        let l0_up = bf16_bytes(&fill(inter * h, 8.0));
        let l0_down = bf16_bytes(&fill(h * inter, 9.0));
        let l0_postfn = bf16_bytes(&ones(h));
        let l0_sc = bf16_bytes(&[0.5]);

        let l1_in = bf16_bytes(&ones(h));
        let l1_q = bf16_bytes(&fill(n_heads * hd_f * h, 10.0));
        let l1_qn = bf16_bytes(&ones(hd_f));
        let l1_o = bf16_bytes(&fill(h * n_heads * hd_f, 11.0));
        let l1_pan = bf16_bytes(&ones(h));
        let l1_pfn = bf16_bytes(&ones(h));
        let l1_gate = bf16_bytes(&fill(inter * h, 12.0));
        let l1_up = bf16_bytes(&fill(inter * h, 13.0));
        let l1_down = bf16_bytes(&fill(h * inter, 14.0));
        let l1_postfn = bf16_bytes(&ones(h));
        let l1_sc = bf16_bytes(&[0.75]);

        let blob = encode_safetensors(&[
            ("pre_projection.weight", SafetensorDtype::BF16, &[h, 2 * bh], &pre),
            ("post_projection.weight", SafetensorDtype::BF16, &[bh, h], &post),
            ("model.norm.weight", SafetensorDtype::BF16, &[h], &norm),
            ("model.embed_tokens.weight", SafetensorDtype::BF16, &[vocab, h], &emb),
            ("masked_embedding.centroids.weight", SafetensorDtype::BF16, &[8, h], &cent),
            ("masked_embedding.token_ordering", SafetensorDtype::I64, &[vocab], &ordering),
            ("model.layers.0.input_layernorm.weight", SafetensorDtype::BF16, &[h], &l0_in),
            ("model.layers.0.self_attn.q_proj.weight", SafetensorDtype::BF16, &[n_heads * hd_s, h], &l0_q),
            ("model.layers.0.self_attn.q_norm.weight", SafetensorDtype::BF16, &[hd_s], &l0_qn),
            ("model.layers.0.self_attn.o_proj.weight", SafetensorDtype::BF16, &[h, n_heads * hd_s], &l0_o),
            ("model.layers.0.post_attention_layernorm.weight", SafetensorDtype::BF16, &[h], &l0_pan),
            ("model.layers.0.pre_feedforward_layernorm.weight", SafetensorDtype::BF16, &[h], &l0_pfn),
            ("model.layers.0.mlp.gate_proj.weight", SafetensorDtype::BF16, &[inter, h], &l0_gate),
            ("model.layers.0.mlp.up_proj.weight", SafetensorDtype::BF16, &[inter, h], &l0_up),
            ("model.layers.0.mlp.down_proj.weight", SafetensorDtype::BF16, &[h, inter], &l0_down),
            ("model.layers.0.post_feedforward_layernorm.weight", SafetensorDtype::BF16, &[h], &l0_postfn),
            ("model.layers.0.layer_scalar", SafetensorDtype::BF16, &[1], &l0_sc),
            ("model.layers.1.input_layernorm.weight", SafetensorDtype::BF16, &[h], &l1_in),
            ("model.layers.1.self_attn.q_proj.weight", SafetensorDtype::BF16, &[n_heads * hd_f, h], &l1_q),
            ("model.layers.1.self_attn.q_norm.weight", SafetensorDtype::BF16, &[hd_f], &l1_qn),
            ("model.layers.1.self_attn.o_proj.weight", SafetensorDtype::BF16, &[h, n_heads * hd_f], &l1_o),
            ("model.layers.1.post_attention_layernorm.weight", SafetensorDtype::BF16, &[h], &l1_pan),
            ("model.layers.1.pre_feedforward_layernorm.weight", SafetensorDtype::BF16, &[h], &l1_pfn),
            ("model.layers.1.mlp.gate_proj.weight", SafetensorDtype::BF16, &[inter, h], &l1_gate),
            ("model.layers.1.mlp.up_proj.weight", SafetensorDtype::BF16, &[inter, h], &l1_up),
            ("model.layers.1.mlp.down_proj.weight", SafetensorDtype::BF16, &[h, inter], &l1_down),
            ("model.layers.1.post_feedforward_layernorm.weight", SafetensorDtype::BF16, &[h], &l1_postfn),
            ("model.layers.1.layer_scalar", SafetensorDtype::BF16, &[1], &l1_sc),
        ]);

        let mut st_ref = SafetensorsFile::from_bytes(blob.clone()).unwrap();
        let mut ref_d = Gemma4MtpDrafter::from_parts(cfg.clone(), &mut st_ref).unwrap();

        let mut emb_entries = HashMap::new();
        for tok in 0..vocab as u32 {
            emb_entries.insert(tok, fill(bh, 40.0 + tok as f32));
        }
        let embed_src = Gemma4EmbedSource::Table {
            hidden_size: bh,
            entries: emb_entries.clone(),
            fallback: vec![0.0f32; bh],
        };
        let st_fast = Arc::new(SafetensorsFile::from_bytes(blob).unwrap());
        let mut fast_d =
            FastGemma4MtpDrafter::from_parts(cfg, st_fast, embed_src, MtpQuantFormat::Q8G32, 640, 2)
                .unwrap();

        // Push 550 tokens incrementally (wraps past 512 sliding window!), then push 10 speculative
        // tokens (550..560) and roll back to 550!
        let total = 560usize;
        let sl_k_all = fill(total * hd_s, 100.0);
        let sl_v_all = fill(total * hd_s, 200.0);
        let fl_k_all = fill(total * hd_f, 300.0);
        let fl_v_all = fill(total * hd_f, 400.0);

        // Incremental chunks: [0..500), [500..550), [550..560), then rollback(550)
        fast_d
            .push_kv_range(0, 500, &sl_k_all[..500 * hd_s], &sl_v_all[..500 * hd_s], &fl_k_all[..500 * hd_f], &fl_v_all[..500 * hd_f])
            .unwrap();
        fast_d
            .push_kv_range(
                500,
                550,
                &sl_k_all[500 * hd_s..550 * hd_s],
                &sl_v_all[500 * hd_s..550 * hd_s],
                &fl_k_all[500 * hd_f..550 * hd_f],
                &fl_v_all[500 * hd_f..550 * hd_f],
            )
            .unwrap();

        let h0 = fill(bh, 77.0);
        let mut fast_before_spec = Vec::new();
        let mut conf_before = Vec::new();
        fast_d.draft(7, &h0, 3, &mut fast_before_spec, &mut conf_before).unwrap();

        // Write speculative slots 550..560 (wraps past 512+slack check) and roll back to 550
        fast_d
            .push_kv_range(
                550,
                560,
                &sl_k_all[550 * hd_s..560 * hd_s],
                &sl_v_all[550 * hd_s..560 * hd_s],
                &fl_k_all[550 * hd_f..560 * hd_f],
                &fl_v_all[550 * hd_f..560 * hd_f],
            )
            .unwrap();
        assert_eq!(fast_d.kv_len(), 560);
        fast_d.rollback(550);
        assert_eq!(fast_d.kv_len(), 550);

        let mut fast_after_rb = Vec::new();
        let mut conf_after = Vec::new();
        fast_d.draft(7, &h0, 3, &mut fast_after_rb, &mut conf_after).unwrap();
        assert_eq!(fast_before_spec, fast_after_rb, "rollback across >512 wrap must be exact");
        assert_eq!(conf_before, conf_after);

        // Compare against f32 reference at kv_len = 550 (sliding window = 512 -> positions 38..550)
        let sl_ref_view = KvCacheView {
            is_sliding: false,
            capacity: total,
            kv_len: 550,
            n_kv_heads: n_kv,
            head_dim: hd_s,
            k: &sl_k_all,
            v: &sl_v_all,
        };
        let fl_ref_view = KvCacheView {
            is_sliding: false,
            capacity: total,
            kv_len: 550,
            n_kv_heads: n_kv,
            head_dim: hd_f,
            k: &fl_k_all,
            v: &fl_v_all,
        };
        let mut ref_nxt = vec![0.0f32; bh];
        let mut fast_nxt = vec![0.0f32; bh];
        let emb7 = &emb_entries[&7];
        let tok_ref = ref_d
            .step_raw(emb7, &h0, 550, &sl_ref_view, &fl_ref_view, &mut ref_nxt, None)
            .unwrap();
        let (tok_fast, prob_fast, _) = fast_d.step_internal(emb7, &h0, 550, &mut fast_nxt).unwrap();
        let max_h_diff = ref_nxt
            .iter()
            .zip(fast_nxt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_h_diff < 5e-2,
            "wrapped hidden diff vs f32 reference too large: {max_h_diff}"
        );
        assert_eq!(tok_fast, tok_ref, "Q8 fast wrapped argmax must match f32 reference");
        assert!(prob_fast > 0.0 && prob_fast <= 1.0);
    }

    #[test]
    fn synthetic_gemma4_assistant_smoke_and_determinism() {
        let cfg = Gemma4MtpConfig {
            backbone_hidden_size: 8,
            hidden_size: 4,
            intermediate_size: 8,
            vocab_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            global_head_dim: 8,
            sliding_window: 4,
            rms_norm_eps: 1e-6,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 0.25,
            layer_types: vec![LayerType::Sliding, LayerType::Full],
            use_ordered_embeddings: true,
            num_centroids: 4,
            centroid_intermediate_top_k: 2,
        };

        let fill = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 + seed) * 0.17).sin() * 0.25).collect()
        };
        let ones = |n: usize| vec![1.0f32; n];

        let pre = f32_bytes(&fill(4 * 16, 1.0));
        let post = f32_bytes(&fill(8 * 4, 2.0));
        let norm = f32_bytes(&ones(4));
        let emb = f32_bytes(&fill(16 * 4, 3.0));
        let cent = f32_bytes(&fill(4 * 4, 4.0));
        let ordering = i64_bytes(&(0..16i64).rev().collect::<Vec<_>>());

        let l0_in = f32_bytes(&ones(4));
        let l0_q = f32_bytes(&fill(8 * 4, 5.0));
        let l0_qn = f32_bytes(&ones(4));
        let l0_o = f32_bytes(&fill(4 * 8, 6.0));
        let l0_pan = f32_bytes(&ones(4));
        let l0_pfn = f32_bytes(&ones(4));
        let l0_gate = f32_bytes(&fill(8 * 4, 7.0));
        let l0_up = f32_bytes(&fill(8 * 4, 8.0));
        let l0_down = f32_bytes(&fill(4 * 8, 9.0));
        let l0_postfn = f32_bytes(&ones(4));
        let l0_sc = f32_bytes(&[0.5]);

        let l1_in = f32_bytes(&ones(4));
        let l1_q = f32_bytes(&fill(16 * 4, 10.0));
        let l1_qn = f32_bytes(&ones(8));
        let l1_o = f32_bytes(&fill(4 * 16, 11.0));
        let l1_pan = f32_bytes(&ones(4));
        let l1_pfn = f32_bytes(&ones(4));
        let l1_gate = f32_bytes(&fill(8 * 4, 12.0));
        let l1_up = f32_bytes(&fill(8 * 4, 13.0));
        let l1_down = f32_bytes(&fill(4 * 8, 14.0));
        let l1_postfn = f32_bytes(&ones(4));
        let l1_sc = f32_bytes(&[0.75]);

        let blob = encode_safetensors(&[
            ("pre_projection.weight", SafetensorDtype::F32, &[4, 16], &pre),
            ("post_projection.weight", SafetensorDtype::F32, &[8, 4], &post),
            ("model.norm.weight", SafetensorDtype::F32, &[4], &norm),
            ("model.embed_tokens.weight", SafetensorDtype::F32, &[16, 4], &emb),
            ("masked_embedding.centroids.weight", SafetensorDtype::F32, &[4, 4], &cent),
            ("masked_embedding.token_ordering", SafetensorDtype::I64, &[16], &ordering),
            ("model.layers.0.input_layernorm.weight", SafetensorDtype::F32, &[4], &l0_in),
            ("model.layers.0.self_attn.q_proj.weight", SafetensorDtype::F32, &[8, 4], &l0_q),
            ("model.layers.0.self_attn.q_norm.weight", SafetensorDtype::F32, &[4], &l0_qn),
            ("model.layers.0.self_attn.o_proj.weight", SafetensorDtype::F32, &[4, 8], &l0_o),
            ("model.layers.0.post_attention_layernorm.weight", SafetensorDtype::F32, &[4], &l0_pan),
            ("model.layers.0.pre_feedforward_layernorm.weight", SafetensorDtype::F32, &[4], &l0_pfn),
            ("model.layers.0.mlp.gate_proj.weight", SafetensorDtype::F32, &[8, 4], &l0_gate),
            ("model.layers.0.mlp.up_proj.weight", SafetensorDtype::F32, &[8, 4], &l0_up),
            ("model.layers.0.mlp.down_proj.weight", SafetensorDtype::F32, &[4, 8], &l0_down),
            ("model.layers.0.post_feedforward_layernorm.weight", SafetensorDtype::F32, &[4], &l0_postfn),
            ("model.layers.0.layer_scalar", SafetensorDtype::F32, &[1], &l0_sc),
            ("model.layers.1.input_layernorm.weight", SafetensorDtype::F32, &[4], &l1_in),
            ("model.layers.1.self_attn.q_proj.weight", SafetensorDtype::F32, &[16, 4], &l1_q),
            ("model.layers.1.self_attn.q_norm.weight", SafetensorDtype::F32, &[8], &l1_qn),
            ("model.layers.1.self_attn.o_proj.weight", SafetensorDtype::F32, &[4, 16], &l1_o),
            ("model.layers.1.post_attention_layernorm.weight", SafetensorDtype::F32, &[4], &l1_pan),
            ("model.layers.1.pre_feedforward_layernorm.weight", SafetensorDtype::F32, &[4], &l1_pfn),
            ("model.layers.1.mlp.gate_proj.weight", SafetensorDtype::F32, &[8, 4], &l1_gate),
            ("model.layers.1.mlp.up_proj.weight", SafetensorDtype::F32, &[8, 4], &l1_up),
            ("model.layers.1.mlp.down_proj.weight", SafetensorDtype::F32, &[4, 8], &l1_down),
            ("model.layers.1.post_feedforward_layernorm.weight", SafetensorDtype::F32, &[4], &l1_postfn),
            ("model.layers.1.layer_scalar", SafetensorDtype::F32, &[1], &l1_sc),
        ]);

        let mut st = SafetensorsFile::from_bytes(blob).unwrap();
        let mut drafter = Gemma4MtpDrafter::from_parts(cfg, &mut st).unwrap();

        let sl_k = fill(3 * 4, 20.0);
        let sl_v = fill(3 * 4, 21.0);
        let fl_k = fill(3 * 8, 22.0);
        let fl_v = fill(3 * 8, 23.0);
        let sl_kv = KvCacheView {
            is_sliding: true,
            capacity: 4,
            kv_len: 3,
            n_kv_heads: 1,
            head_dim: 4,
            k: &sl_k,
            v: &sl_v,
        };
        let fl_kv = KvCacheView {
            is_sliding: false,
            capacity: 8,
            kv_len: 3,
            n_kv_heads: 1,
            head_dim: 8,
            k: &fl_k,
            v: &fl_v,
        };
        let h0 = fill(8, 30.0);
        let mut d1 = Vec::new();
        let mut d2 = Vec::new();
        let embed_fn = |tok: u32, out: &mut [f32]| -> Result<(), String> {
            for (i, v) in out.iter_mut().enumerate() {
                *v = ((tok as f32 + i as f32) * 0.31).cos();
            }
            Ok(())
        };
        drafter.draft(5, &h0, 3, &sl_kv, &fl_kv, 3, embed_fn, &mut d1).unwrap();
        drafter.draft(5, &h0, 3, &sl_kv, &fl_kv, 3, embed_fn, &mut d2).unwrap();
        assert_eq!(d1.len(), 3);
        assert_eq!(d1, d2);
        assert!(d1.iter().all(|&t| (t as usize) < 16));

        // Verify sparse argmax matches full-logits argmax
        let mut emb0 = vec![0.0f32; 8];
        embed_fn(5, &mut emb0).unwrap();
        let mut nxt = vec![0.0f32; 8];
        let mut logits = vec![0.0f32; 16];
        let tok_full = drafter
            .step_raw(&emb0, &h0, 3, &sl_kv, &fl_kv, &mut nxt, Some(&mut logits))
            .unwrap();
        assert_eq!(tok_full, d1[0]);
        let argmax_full = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        assert_eq!(tok_full, argmax_full);
    }

    #[test]
    fn reject_out_of_range_token_ordering_in_both_gemma4_mtp_drafters() {
        let h = 32usize;
        let bh = 32usize;
        let inter = 32usize;
        let vocab = 16usize;
        let cfg = Gemma4MtpConfig {
            vocab_size: vocab,
            hidden_size: h,
            backbone_hidden_size: bh,
            intermediate_size: inter,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 32,
            global_head_dim: 32,
            sliding_window: 64,
            rms_norm_eps: 1e-6,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 0.25,
            layer_types: vec![LayerType::Sliding],
            use_ordered_embeddings: true,
            num_centroids: 4,
            centroid_intermediate_top_k: 2,
        };
        let zeros = |n: usize| bf16_bytes(&vec![0.0f32; n]);
        let ones = |n: usize| bf16_bytes(&vec![1.0f32; n]);
        let mut ordering: Vec<i64> = (0..vocab as i64).collect();
        ordering[7] = vocab as i64; // out-of-range (>= vocab)
        let ordering_bytes = i64_bytes(&ordering);

        let blob = encode_safetensors(&[
            ("pre_projection.weight", SafetensorDtype::BF16, &[h, 2 * bh], &zeros(h * 2 * bh)),
            ("post_projection.weight", SafetensorDtype::BF16, &[bh, h], &zeros(bh * h)),
            ("model.norm.weight", SafetensorDtype::BF16, &[h], &ones(h)),
            ("model.embed_tokens.weight", SafetensorDtype::BF16, &[vocab, h], &zeros(vocab * h)),
            ("masked_embedding.centroids.weight", SafetensorDtype::BF16, &[4, h], &zeros(4 * h)),
            ("masked_embedding.token_ordering", SafetensorDtype::I64, &[vocab], &ordering_bytes),
            ("model.layers.0.input_layernorm.weight", SafetensorDtype::BF16, &[h], &ones(h)),
            ("model.layers.0.self_attn.q_proj.weight", SafetensorDtype::BF16, &[32, h], &zeros(32 * h)),
            ("model.layers.0.self_attn.q_norm.weight", SafetensorDtype::BF16, &[32], &ones(32)),
            ("model.layers.0.self_attn.o_proj.weight", SafetensorDtype::BF16, &[h, 32], &zeros(h * 32)),
            ("model.layers.0.post_attention_layernorm.weight", SafetensorDtype::BF16, &[h], &ones(h)),
            ("model.layers.0.pre_feedforward_layernorm.weight", SafetensorDtype::BF16, &[h], &ones(h)),
            ("model.layers.0.mlp.gate_proj.weight", SafetensorDtype::BF16, &[inter, h], &zeros(inter * h)),
            ("model.layers.0.mlp.up_proj.weight", SafetensorDtype::BF16, &[inter, h], &zeros(inter * h)),
            ("model.layers.0.mlp.down_proj.weight", SafetensorDtype::BF16, &[h, inter], &zeros(h * inter)),
            ("model.layers.0.post_feedforward_layernorm.weight", SafetensorDtype::BF16, &[h], &ones(h)),
            ("model.layers.0.layer_scalar", SafetensorDtype::BF16, &[1], &ones(1)),
        ]);

        let mut st_ref = SafetensorsFile::from_bytes(blob.clone()).unwrap();
        let err_ref = Gemma4MtpDrafter::from_parts(cfg.clone(), &mut st_ref)
            .err()
            .expect("Gemma4MtpDrafter must reject out-of-range token_ordering");
        assert!(err_ref.contains("out-of-range"), "unexpected error: {err_ref}");

        let st_fast = Arc::new(SafetensorsFile::from_bytes(blob).unwrap());
        let embed_src = Gemma4EmbedSource::Table {
            hidden_size: bh,
            entries: HashMap::new(),
            fallback: vec![0.0f32; bh],
        };
        let err_fast = FastGemma4MtpDrafter::from_parts(
            cfg,
            st_fast,
            embed_src,
            MtpQuantFormat::Q8G32,
            64,
            1,
        )
        .err()
        .expect("FastGemma4MtpDrafter must reject out-of-range token_ordering");
        assert!(err_fast.contains("out-of-range"), "unexpected error: {err_fast}");
    }
}
