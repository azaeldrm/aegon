//! Qwen3.5 (2B / 4B) exact CPU inference engine (3:1 Gated DeltaNet + Full GQA).
//! Serves as both the bit-exact verification oracle for Hexagon/Vulkan and a fast ARM64 `dotprod` backend.

use std::sync::Arc;

use aegon_core::config::Qwen35Config;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, KvStateHandoff, LayerState as HandoffLayerState, RecurrentLayerState,
    f32_to_f16_fast,
};
use aegon_core::quant::{f16_to_f32, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;

use crate::kernels::{gemv_view_pool, rmsnorm};
use crate::pool::CpuPool;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Apply standard half-split RoPE to the first `rotary_dim` dimensions of `vec` (rest are NoPE).
#[inline]
fn apply_partial_rope(vec: &mut [f32], rotary_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = rotary_dim / 2;
    for i in 0..half {
        let x0 = vec[i];
        let x1 = vec[i + half];
        let c = cos[i];
        let s = sin[i];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

enum LayerSpec {
    DeltaNet {
        attn_qkv: String,
        attn_gate: String,
        ssm_alpha: String,
        ssm_beta: String,
        ssm_out: String,
        ssm_conv1d: Vec<f32>, // [qkv_dim * kernel]
        ssm_a: Vec<f32>,      // [n_v_heads], already negative (-exp(A_log)) in GGUF
        ssm_dt_bias: Vec<f32>, // [n_v_heads]
        ssm_norm: Vec<f32>,   // [v_head_dim]
    },
    FullAttn {
        attn_q: String, // outputs [n_heads * head_dim * 2] = per-head [q, gate]
        attn_k: String,
        attn_v: String,
        attn_o: String,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

struct Qwen35Layer {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    spec: LayerSpec,
    ffn_gate: String,
    ffn_up: String,
    ffn_down: String,
}

pub struct Qwen35CpuModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    final_norm: Vec<f32>,
    lm_head_name: String,
    layers: Vec<Qwen35Layer>,
    inv_freq: Vec<f32>,
}

impl Qwen35CpuModel {
    pub fn load(weights: WeightSource) -> Result<Self, String> {
        let cfg = weights.load_qwen35_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let final_norm = weights.read_f32_vec("output_norm.weight")?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let attn_norm = weights.read_f32_vec(&format!("{p}.attn_norm.weight"))?;
            let post_attn_norm = weights.read_f32_vec(&format!("{p}.post_attention_norm.weight"))?;
            let spec = if cfg.is_full_attention(l) {
                LayerSpec::FullAttn {
                    attn_q: format!("{p}.attn_q.weight"),
                    attn_k: format!("{p}.attn_k.weight"),
                    attn_v: format!("{p}.attn_v.weight"),
                    attn_o: format!("{p}.attn_output.weight"),
                    q_norm: weights.read_f32_vec(&format!("{p}.attn_q_norm.weight"))?,
                    k_norm: weights.read_f32_vec(&format!("{p}.attn_k_norm.weight"))?,
                }
            } else {
                LayerSpec::DeltaNet {
                    attn_qkv: format!("{p}.attn_qkv.weight"),
                    attn_gate: format!("{p}.attn_gate.weight"),
                    ssm_alpha: format!("{p}.ssm_alpha.weight"),
                    ssm_beta: format!("{p}.ssm_beta.weight"),
                    ssm_out: format!("{p}.ssm_out.weight"),
                    ssm_conv1d: weights.read_f32_vec(&format!("{p}.ssm_conv1d.weight"))?,
                    ssm_a: weights.read_f32_vec(&format!("{p}.ssm_a"))?,
                    ssm_dt_bias: weights.read_f32_vec(&format!("{p}.ssm_dt.bias"))?,
                    ssm_norm: weights.read_f32_vec(&format!("{p}.ssm_norm.weight"))?,
                }
            };
            layers.push(Qwen35Layer {
                attn_norm,
                post_attn_norm,
                spec,
                ffn_gate: format!("{p}.ffn_gate.weight"),
                ffn_up: format!("{p}.ffn_up.weight"),
                ffn_down: format!("{p}.ffn_down.weight"),
            });
        }

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            final_norm,
            lm_head_name,
            layers,
            inv_freq,
        })
    }
}

struct DeltaNetState {
    conv_hist: Vec<f32>, // [(kernel - 1) * qkv_dim], oldest first
    s_mat: Vec<f32>,     // [n_v_heads * d_k * d_v]
}

struct FullKvCache {
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

enum LayerState {
    DeltaNet(DeltaNetState),
    FullAttn(FullKvCache),
}

pub struct Qwen35CpuSession {
    pub model: Arc<Qwen35CpuModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pool: CpuPool,
    states: Vec<LayerState>,
    h: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv_buf: Vec<f32>,
    conv_out: Vec<f32>,
    z_buf: Vec<f32>,
    alpha_buf: Vec<f32>,
    beta_buf: Vec<f32>,
    ssm_y: Vec<f32>,
    q_gate_buf: Vec<f32>,
    q_buf: Vec<f32>,
    gate_attn_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out: Vec<f32>,
    o_buf: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    scores: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    logits_valid: bool,
    pub logits: Vec<f32>,
}

impl Qwen35CpuSession {
    pub fn new(model: Arc<Qwen35CpuModel>, max_ctx: usize, num_threads: usize) -> Self {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let mut states = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(l) {
                states.push(LayerState::FullAttn(FullKvCache {
                    kv_dim,
                    k: vec![0.0f32; max_ctx * kv_dim],
                    v: vec![0.0f32; max_ctx * kv_dim],
                }));
            } else {
                states.push(LayerState::DeltaNet(DeltaNetState {
                    conv_hist: vec![0.0f32; (cfg.ssm_conv_kernel - 1) * qkv_dim],
                    s_mat: vec![0.0f32; cfg.ssm_num_v_heads * d_k * d_v],
                }));
            }
        }

        let max_act = hs.max(inter).max(q_dim).max(cfg.ssm_inner_size);
        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            num_threads
        };

        Self {
            max_ctx,
            pos: 0,
            pool: CpuPool::new(n_thr),
            states,
            h: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            qkv_buf: vec![0.0f32; qkv_dim],
            conv_out: vec![0.0f32; qkv_dim],
            z_buf: vec![0.0f32; cfg.ssm_inner_size],
            alpha_buf: vec![0.0f32; cfg.ssm_num_v_heads],
            beta_buf: vec![0.0f32; cfg.ssm_num_v_heads],
            ssm_y: vec![0.0f32; cfg.ssm_inner_size],
            q_gate_buf: vec![0.0f32; q_dim * 2],
            q_buf: vec![0.0f32; q_dim],
            gate_attn_buf: vec![0.0f32; q_dim],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_out: vec![0.0f32; q_dim],
            o_buf: vec![0.0f32; hs],
            mlp_gate: vec![0.0f32; inter],
            mlp_up: vec![0.0f32; inter],
            mlp_down: vec![0.0f32; hs],
            scores: vec![0.0f32; max_ctx],
            act_q: vec![0i8; max_act],
            act_sc: vec![0.0f32; max_act / 32],
            act_sum: vec![0i32; max_act / 32],
            cos_buf: vec![0.0f32; cfg.rotary_dim / 2],
            sin_buf: vec![0.0f32; cfg.rotary_dim / 2],
            logits_valid: false,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.logits_valid = false;
        self.logits.fill(0.0);
        for st in &mut self.states {
            if let LayerState::DeltaNet(dn) = st {
                dn.conv_hist.fill(0.0);
                dn.s_mat.fill(0.0);
            }
        }
    }

    fn quantize_act(&mut self, x: &[f32]) {
        let n = x.len();
        quantize_act_q8_g32(
            x,
            &mut self.act_q[..n],
            &mut self.act_sc[..n / 32],
            &mut self.act_sum[..n / 32],
        );
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;

        // 1. Token embedding lookup (no sqrt(hs) scaling in Qwen3.5!)
        model
            .weights
            .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.h)?;

        // Precompute RoPE cos/sin for Full Attention layers
        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_buf[i] = ang.cos();
            self.sin_buf[i] = ang.sin();
        }

        // 2. Hybrid Transformer Layers (3:1 Gated DeltaNet + Full GQA)
        for l in 0..cfg.num_hidden_layers {
            let layer = &model.layers[l];
            rmsnorm(&self.h, &layer.attn_norm, eps, &mut self.norm_buf);
            self.quantize_act(&self.norm_buf.clone());

            match (&layer.spec, &mut self.states[l]) {
                (
                    LayerSpec::DeltaNet {
                        attn_qkv,
                        attn_gate,
                        ssm_alpha,
                        ssm_beta,
                        ssm_out,
                        ssm_conv1d,
                        ssm_a,
                        ssm_dt_bias,
                        ssm_norm,
                    },
                    LayerState::DeltaNet(dn),
                ) => {
                    let qkv_dim = cfg.ssm_qkv_dim();
                    let inner = cfg.ssm_inner_size;
                    let k_sz = cfg.ssm_conv_kernel;
                    let n_kh = cfg.ssm_num_k_heads;
                    let n_vh = cfg.ssm_num_v_heads;
                    let d_k = cfg.ssm_state_size;
                    let d_v = cfg.ssm_v_head_dim();

                    let qkv_v = model.weights.matrix(attn_qkv)?;
                    gemv_view_pool(
                        &self.pool, qkv_v, &self.norm_buf,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.qkv_buf,
                    );
                    let gate_v = model.weights.matrix(attn_gate)?;
                    gemv_view_pool(
                        &self.pool, gate_v, &self.norm_buf,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.z_buf,
                    );
                    let alpha_v = model.weights.matrix(ssm_alpha)?;
                    gemv_view_pool(
                        &self.pool, alpha_v, &self.norm_buf,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.alpha_buf,
                    );
                    let beta_v = model.weights.matrix(ssm_beta)?;
                    gemv_view_pool(
                        &self.pool, beta_v, &self.norm_buf,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.beta_buf,
                    );

                    // Causal depthwise Conv1D (kernel=4) + SiLU
                    let hist_len = k_sz - 1; // 3
                    for c in 0..qkv_dim {
                        let w = &ssm_conv1d[c * k_sz..(c + 1) * k_sz];
                        let mut sum = w[k_sz - 1] * self.qkv_buf[c];
                        for t in 0..hist_len {
                            sum += w[t] * dn.conv_hist[t * qkv_dim + c];
                        }
                        self.conv_out[c] = silu(sum);
                    }
                    // Shift conv history: [0] <- [1] <- [2] <- qkv_buf
                    for t in 0..hist_len - 1 {
                        let (dst_part, src_part) = dn.conv_hist.split_at_mut((t + 1) * qkv_dim);
                        dst_part[t * qkv_dim..(t + 1) * qkv_dim]
                            .copy_from_slice(&src_part[..qkv_dim]);
                    }
                    dn.conv_hist[(hist_len - 1) * qkv_dim..hist_len * qkv_dim]
                        .copy_from_slice(&self.qkv_buf);

                    // Split Q, K, V
                    let qk_dim = n_kh * d_k;
                    let q_all = &self.conv_out[0..qk_dim];
                    let k_all = &self.conv_out[qk_dim..2 * qk_dim];
                    let v_all = &self.conv_out[2 * qk_dim..2 * qk_dim + inner];

                    let q_scale = 1.0 / (d_k as f32).sqrt();
                    let mut qn = vec![0.0f32; d_k];
                    let mut kn = vec![0.0f32; d_k];
                    let mut ret = vec![0.0f32; d_v];
                    let mut out_h = vec![0.0f32; d_v];
                    let mut norm_h = vec![0.0f32; d_v];

                    for h in 0..n_vh {
                        let kh = h % n_kh;
                        let q_src = &q_all[kh * d_k..(kh + 1) * d_k];
                        let k_src = &k_all[kh * d_k..(kh + 1) * d_k];
                        let v_src = &v_all[h * d_v..(h + 1) * d_v];

                        // L2-normalize q and k (with q_scale = 1/sqrt(d_k))
                        let q_sq: f32 = q_src.iter().map(|&x| x * x).sum();
                        let q_inv = q_scale / (q_sq + 1e-6).sqrt();
                        for i in 0..d_k {
                            qn[i] = q_src[i] * q_inv;
                        }
                        let k_sq: f32 = k_src.iter().map(|&x| x * x).sum();
                        let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
                        for i in 0..d_k {
                            kn[i] = k_src[i] * k_inv;
                        }

                        // Decay g = ssm_a[h] * softplus(alpha[h] + dt_bias[h])  (ssm_a < 0)
                        let g = ssm_a[h] * softplus(self.alpha_buf[h] + ssm_dt_bias[h]);
                        let decay = g.exp();
                        let beta = sigmoid(self.beta_buf[h]);

                        let s_mat = &mut dn.s_mat[h * d_k * d_v..(h + 1) * d_k * d_v];

                        // 1. Decay S and retrieve r = S^T k
                        ret.fill(0.0);
                        for i in 0..d_k {
                            let row = &mut s_mat[i * d_v..(i + 1) * d_v];
                            let ki = kn[i];
                            for j in 0..d_v {
                                let sv = row[j] * decay;
                                row[j] = sv;
                                ret[j] += sv * ki;
                            }
                        }

                        // 2. Delta update u = beta * (v - r); S += k * u^T; o = S^T q
                        out_h.fill(0.0);
                        for j in 0..d_v {
                            ret[j] = beta * (v_src[j] - ret[j]);
                        }
                        for i in 0..d_k {
                            let row = &mut s_mat[i * d_v..(i + 1) * d_v];
                            let ki = kn[i];
                            let qi = qn[i];
                            for j in 0..d_v {
                                let sv = row[j] + ki * ret[j];
                                row[j] = sv;
                                out_h[j] += sv * qi;
                            }
                        }

                        // 3. Gated RMSNorm: rmsnorm(o, ssm_norm) * silu(z_h)
                        rmsnorm(&out_h, ssm_norm, eps, &mut norm_h);
                        let z_h = &self.z_buf[h * d_v..(h + 1) * d_v];
                        let y_dst = &mut self.ssm_y[h * d_v..(h + 1) * d_v];
                        for j in 0..d_v {
                            y_dst[j] = norm_h[j] * silu(z_h[j]);
                        }
                    }

                    // Output projection ssm_out + residual
                    self.quantize_act(&self.ssm_y.clone());
                    let out_v = model.weights.matrix(ssm_out)?;
                    gemv_view_pool(
                        &self.pool, out_v, &self.ssm_y,
                        &self.act_q[..inner], &self.act_sc[..inner / 32], &self.act_sum[..inner / 32],
                        &mut self.o_buf,
                    );
                    for i in 0..hs {
                        self.h[i] += self.o_buf[i];
                    }
                }
                (
                    LayerSpec::FullAttn {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_o,
                        q_norm,
                        k_norm,
                    },
                    LayerState::FullAttn(kv),
                ) => {
                    let hd = cfg.head_dim;
                    let n_heads = cfg.num_attention_heads;
                    let n_kv = cfg.num_key_value_heads;
                    let q_dim = n_heads * hd;

                    let q_v = model.weights.matrix(attn_q)?;
                    gemv_view_pool(
                        &self.pool, q_v, &self.norm_buf,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.q_gate_buf,
                    );
                    let k_v = model.weights.matrix(attn_k)?;
                    gemv_view_pool(
                        &self.pool, k_v, &self.norm_buf,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.k_buf,
                    );
                    let v_v = model.weights.matrix(attn_v)?;
                    gemv_view_pool(
                        &self.pool, v_v, &self.norm_buf,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.v_buf,
                    );

                    // Split per-head [q(hd), gate(hd)], apply q_norm + partial RoPE
                    let mut tmp = vec![0.0f32; hd];
                    for head in 0..n_heads {
                        let base = head * hd * 2;
                        let q_src = &self.q_gate_buf[base..base + hd];
                        let g_src = &self.q_gate_buf[base + hd..base + 2 * hd];
                        self.gate_attn_buf[head * hd..(head + 1) * hd].copy_from_slice(g_src);
                        rmsnorm(q_src, q_norm, eps, &mut tmp);
                        apply_partial_rope(&mut tmp, cfg.rotary_dim, &self.cos_buf, &self.sin_buf);
                        self.q_buf[head * hd..(head + 1) * hd].copy_from_slice(&tmp);
                    }

                    // K norm + partial RoPE + write KV cache
                    for head in 0..n_kv {
                        let kh = &mut self.k_buf[head * hd..(head + 1) * hd];
                        rmsnorm(kh, k_norm, eps, &mut tmp);
                        apply_partial_rope(&mut tmp, cfg.rotary_dim, &self.cos_buf, &self.sin_buf);
                        kh.copy_from_slice(&tmp);
                    }
                    let kv_off = pos * kv.kv_dim;
                    kv.k[kv_off..kv_off + kv.kv_dim].copy_from_slice(&self.k_buf);
                    kv.v[kv_off..kv_off + kv.kv_dim].copy_from_slice(&self.v_buf);

                    // Standard GQA with 1 / sqrt(head_dim) scaling
                    let scale = 1.0 / (hd as f32).sqrt();
                    let seq_len = pos + 1;
                    let gqa = n_heads / n_kv;
                    for head in 0..n_heads {
                        let kvh = head / gqa;
                        let qh = &self.q_buf[head * hd..(head + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        for t in 0..seq_len {
                            let kh = &kv.k[t * kv.kv_dim + kvh * hd..t * kv.kv_dim + (kvh + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qh[d] * kh[d];
                            }
                            let s = dot * scale;
                            self.scores[t] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for t in 0..seq_len {
                            let e = (self.scores[t] - max_s).exp();
                            self.scores[t] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let oh = &mut self.attn_out[head * hd..(head + 1) * hd];
                        oh.fill(0.0);
                        for t in 0..seq_len {
                            let w = self.scores[t] * inv_sum;
                            let vh = &kv.v[t * kv.kv_dim + kvh * hd..t * kv.kv_dim + (kvh + 1) * hd];
                            for d in 0..hd {
                                oh[d] += w * vh[d];
                            }
                        }
                        // Qwen3.5 sigmoid output gate!
                        let gh = &self.gate_attn_buf[head * hd..(head + 1) * hd];
                        for d in 0..hd {
                            oh[d] *= sigmoid(gh[d]);
                        }
                    }

                    // O projection + residual
                    self.quantize_act(&self.attn_out.clone());
                    let o_v = model.weights.matrix(attn_o)?;
                    gemv_view_pool(
                        &self.pool, o_v, &self.attn_out,
                        &self.act_q[..q_dim], &self.act_sc[..q_dim / 32], &self.act_sum[..q_dim / 32],
                        &mut self.o_buf,
                    );
                    for i in 0..hs {
                        self.h[i] += self.o_buf[i];
                    }
                }
                _ => unreachable!(),
            }

            // 3. SwiGLU MLP + residual
            rmsnorm(&self.h, &layer.post_attn_norm, eps, &mut self.norm_buf);
            self.quantize_act(&self.norm_buf.clone());
            let gate_v = model.weights.matrix(&layer.ffn_gate)?;
            gemv_view_pool(
                &self.pool, gate_v, &self.norm_buf,
                &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                &mut self.mlp_gate,
            );
            let up_v = model.weights.matrix(&layer.ffn_up)?;
            gemv_view_pool(
                &self.pool, up_v, &self.norm_buf,
                &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                &mut self.mlp_up,
            );
            let inter = cfg.intermediate_size;
            for i in 0..inter {
                self.mlp_gate[i] = silu(self.mlp_gate[i]) * self.mlp_up[i];
            }
            self.quantize_act(&self.mlp_gate.clone());
            let down_v = model.weights.matrix(&layer.ffn_down)?;
            gemv_view_pool(
                &self.pool, down_v, &self.mlp_gate,
                &self.act_q[..inter], &self.act_sc[..inter / 32], &self.act_sum[..inter / 32],
                &mut self.mlp_down,
            );
            for i in 0..hs {
                self.h[i] += self.mlp_down[i];
            }
        }

        // 4. Final RMSNorm + LM Head
        if compute_logits {
            rmsnorm(&self.h, &model.final_norm, eps, &mut self.norm_buf);
            self.quantize_act(&self.norm_buf.clone());
            let lm_v = model.weights.matrix(&model.lm_head_name)?;
            gemv_view_pool(
                &self.pool, lm_v, &self.norm_buf,
                &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                &mut self.logits,
            );
        }

        self.pos += 1;
        self.logits_valid = compute_logits;
        Ok(())
    }
}

impl KvStateHandoff for Qwen35CpuSession {
    fn handoff_arch(&self) -> &'static str {
        "qwen35"
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let kv_dim = n_kv * hd;
        let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let pos = self.pos;

        out.arch.clear();
        out.arch.push_str("qwen35");
        out.pos = pos;
        out.layers.clear();
        out.layers.reserve(cfg.num_hidden_layers);

        for st in &self.states {
            match st {
                LayerState::FullAttn(kv) => {
                    let mut layer = KvLayerF16::new(n_kv, hd, self.max_ctx, false);
                    for p in 0..pos {
                        let sbase = p * kv_dim;
                        for h in 0..n_kv {
                            let dbase = layer.offset(h, p);
                            let ks = &kv.k[sbase + h * hd..sbase + (h + 1) * hd];
                            let vs = &kv.v[sbase + h * hd..sbase + (h + 1) * hd];
                            for d in 0..hd {
                                layer.k[dbase + d] = f32_to_f16_fast(ks[d]);
                                layer.v[dbase + d] = f32_to_f16_fast(vs[d]);
                            }
                        }
                    }
                    out.layers.push(HandoffLayerState::Kv(layer));
                }
                LayerState::DeltaNet(dn) => {
                    debug_assert_eq!(dn.conv_hist.len(), conv_len);
                    debug_assert_eq!(dn.s_mat.len(), s_len);
                    out.layers.push(HandoffLayerState::Recurrent(RecurrentLayerState {
                        conv: dn.conv_hist.clone(),
                        s: dn.s_mat.clone(),
                    }));
                }
            }
        }

        if self.logits_valid {
            out.logits.resize(self.logits.len(), 0.0);
            out.logits.copy_from_slice(&self.logits);
        } else {
            out.logits.clear();
        }
        Ok(())
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        if st.arch != "qwen35" {
            return Err(format!("handoff arch mismatch: expected \"qwen35\", got {:?}", st.arch));
        }
        if st.pos > self.max_ctx {
            return Err(format!("handoff pos {} exceeds CPU session max_ctx {}", st.pos, self.max_ctx));
        }
        if st.layers.len() != cfg.num_hidden_layers {
            return Err(format!(
                "handoff layer count mismatch: expected {}, got {}",
                cfg.num_hidden_layers,
                st.layers.len()
            ));
        }
        if !st.logits.is_empty() && st.logits.len() != cfg.vocab_size {
            return Err(format!(
                "handoff logits len mismatch: expected 0 or {}, got {}",
                cfg.vocab_size,
                st.logits.len()
            ));
        }
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let kv_dim = n_kv * hd;
        let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();

        for (l, ls) in st.layers.iter().enumerate() {
            if cfg.is_full_attention(l) {
                let HandoffLayerState::Kv(kv) = ls else {
                    return Err(format!("handoff layer {l}: expected LayerState::Kv"));
                };
                if kv.n_kv != n_kv || kv.head_dim != hd || kv.sliding || st.pos > kv.cap {
                    return Err(format!(
                        "handoff layer {l}: incompatible KV metadata (n_kv={} hd={} cap={} sliding={})",
                        kv.n_kv, kv.head_dim, kv.cap, kv.sliding
                    ));
                }
                let expected = kv.n_kv * kv.cap * kv.head_dim;
                if kv.k.len() != expected || kv.v.len() != expected {
                    return Err(format!("handoff layer {l}: kv buffer len mismatch"));
                }
            } else {
                let HandoffLayerState::Recurrent(r) = ls else {
                    return Err(format!("handoff layer {l}: expected LayerState::Recurrent"));
                };
                if r.conv.len() != conv_len || r.s.len() != s_len {
                    return Err(format!("handoff layer {l}: DeltaNet len mismatch"));
                }
            }
        }

        for (dst_slot, src_slot) in self.states.iter_mut().zip(st.layers.iter()) {
            match (dst_slot, src_slot) {
                (LayerState::FullAttn(dst), HandoffLayerState::Kv(src)) => {
                    for p in 0..st.pos {
                        let dbase = p * kv_dim;
                        for h in 0..n_kv {
                            let sbase = src.offset(h, p);
                            let kd = &mut dst.k[dbase + h * hd..dbase + (h + 1) * hd];
                            let vd = &mut dst.v[dbase + h * hd..dbase + (h + 1) * hd];
                            for d in 0..hd {
                                kd[d] = f16_to_f32(src.k[sbase + d]);
                                vd[d] = f16_to_f32(src.v[sbase + d]);
                            }
                        }
                    }
                }
                (LayerState::DeltaNet(dst), HandoffLayerState::Recurrent(src)) => {
                    dst.conv_hist.copy_from_slice(&src.conv);
                    dst.s_mat.copy_from_slice(&src.s);
                }
                _ => unreachable!(),
            }
        }

        self.pos = st.pos;
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        Ok(())
    }
}
