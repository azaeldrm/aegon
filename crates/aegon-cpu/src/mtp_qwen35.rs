//! Native Qwen3.5 MTP reference CPU drafter in f32.
//!
//! Architecture (`Qwen3_5MultiTokenPredictor`, 1 full-attention decoder layer with its OWN KV cache):
//! - Input: `e_norm = rmsnorm(embed(tok), pre_fc_norm_embedding)`,
//!   `h_norm = rmsnorm(hidden, pre_fc_norm_hidden)`,
//!   `x = fc(concat(e_norm, h_norm))` (`[H]`).
//! - Runs 1 Qwen3.5 full-attention decoder layer (interleaved `[q, gate]` projection,
//!   Q/K RMSNorm, partial half-split RoPE, causal GQA over MTP's own KV cache,
//!   sigmoid output gate, SwiGLU MLP).
//! - Applies `mtp.norm` -> output hidden state (used for BOTH target tied `lm_head` AND
//!   fed back as `hidden` to the next draft step).
//! - HuggingFace `Qwen3_5RMSNorm` stores zero-centered weights (`1.0 + weight`); this loader
//!   adds `1.0` to all 7 norm vectors on load so runtime uses standard `rmsnorm`.
//! - Target hidden state is taken AFTER the target model's final `output_norm`.
//! - Supports `rollback(new_kv_len)` to discard speculative KV slots after partial/full rejection.

use std::collections::HashMap;
use std::path::Path;

use aegon_core::config::Qwen35Config;
use aegon_core::gguf_quant::dot_gguf_row;
use aegon_core::handoff::f32_to_f16_fast;
use aegon_core::json::parse_json;
use aegon_core::mtp::{MtpDrafter, MtpDrafterCost, MtpQuantFormat};
use aegon_core::mtp_weights::SafetensorsFile;
use aegon_core::quant::{q4_row_stride_bytes, quantize_act_q8_g32};
use aegon_core::weights::{TensorView, WeightSource};

use crate::kernels::{dot_q4_g32_row, gemv_view_pool, rmsnorm};
use crate::mtp_gemma4::{QuantMatrix, axpy_f32_f16_u16, dot_f32_f16_u16, quant_gemv_pool};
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

struct F32GemvCtx {
    w_ptr: *const f32,
    x_ptr: *const f32,
    out_ptr: *mut f32,
    rows: usize,
    cols: usize,
}

fn f32_gemv_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
    let c = unsafe { &*(ctx_ptr as *const F32GemvCtx) };
    let chunk = (c.rows + n_thr - 1) / n_thr;
    let r0 = tid * chunk;
    let r1 = (r0 + chunk).min(c.rows);
    if r0 >= r1 {
        return;
    }
    let x = unsafe { std::slice::from_raw_parts(c.x_ptr, c.cols) };
    for r in r0..r1 {
        let wr = unsafe { std::slice::from_raw_parts(c.w_ptr.add(r * c.cols), c.cols) };
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let n4 = c.cols & !3;
        let mut col = 0usize;
        while col < n4 {
            acc0 += wr[col] * x[col];
            acc1 += wr[col + 1] * x[col + 1];
            acc2 += wr[col + 2] * x[col + 2];
            acc3 += wr[col + 3] * x[col + 3];
            col += 4;
        }
        let mut acc = (acc0 + acc1) + (acc2 + acc3);
        while col < c.cols {
            acc += wr[col] * x[col];
            col += 1;
        }
        unsafe { *c.out_ptr.add(r) = acc };
    }
}

#[inline]
fn f32_gemv_pool(
    pool: Option<&CpuPool>,
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let ctx = F32GemvCtx {
        w_ptr: w.as_ptr(),
        x_ptr: x.as_ptr(),
        out_ptr: out.as_mut_ptr(),
        rows,
        cols,
    };
    match pool {
        Some(p) if p.num_threads() > 1 && rows >= 64 => {
            p.dispatch(&ctx, f32_gemv_worker);
        }
        _ => {
            f32_gemv_worker(0, 1, (&ctx as *const F32GemvCtx) as usize);
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen35MtpConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl Qwen35MtpConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_u = |k: &str, def: usize| -> usize {
            tc.get(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            tc.get(k)
                .and_then(|v| v.as_f64())
                .map(|x| x as f32)
                .unwrap_or(def)
        };

        let head_dim = get_u("head_dim", 256);
        let rope = tc.get("rope_parameters");
        let rope_theta = rope
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or_else(|| get_f("rope_theta", 10_000_000.0));
        let partial_rotary_factor = rope
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(0.25);
        let rotary_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;

        Ok(Self {
            vocab_size: get_u("vocab_size", 248_320),
            hidden_size: get_u("hidden_size", 2048),
            intermediate_size: get_u("intermediate_size", 6144),
            num_attention_heads: get_u("num_attention_heads", 8),
            num_key_value_heads: get_u("num_key_value_heads", 2),
            head_dim,
            rotary_dim,
            rope_theta,
            rms_norm_eps: get_f("rms_norm_eps", 1e-6),
        })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        Self::from_json_bytes(&bytes)
    }
}

fn read_zero_centered_norm(
    st: &mut SafetensorsFile,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let mut w = st.read_f32_checked(name, &[expected_len])?;
    for v in &mut w {
        *v += 1.0;
    }
    Ok(w)
}

/// Reference f32 CPU implementation of Qwen3.5's single-layer MTP drafter with its own KV cache.
pub struct Qwen35MtpDrafter {
    pub cfg: Qwen35MtpConfig,
    pub disk_bytes: u64,
    pub tensor_bytes: u64,
    pub max_ctx: usize,
    kv_len: usize,
    pool: Option<CpuPool>,

    // Weights (all 7 norm vectors already shifted by +1.0 for zero-centered Qwen3_5RMSNorm)
    pre_fc_norm_embedding: Vec<f32>, // [H]
    pre_fc_norm_hidden: Vec<f32>,    // [H]
    fc: Vec<f32>,                    // [H, 2*H]
    input_layernorm: Vec<f32>,       // [H]
    q_proj: Vec<f32>,                // [n_heads * head_dim * 2, H]
    k_proj: Vec<f32>,                // [n_kv_heads * head_dim, H]
    v_proj: Vec<f32>,                // [n_kv_heads * head_dim, H]
    o_proj: Vec<f32>,                // [H, n_heads * head_dim]
    q_norm: Vec<f32>,                // [head_dim]
    k_norm: Vec<f32>,                // [head_dim]
    post_attention_layernorm: Vec<f32>,
    gate_proj: Vec<f32>,             // [inter, H]
    up_proj: Vec<f32>,               // [inter, H]
    down_proj: Vec<f32>,             // [H, inter]
    norm: Vec<f32>,                  // [H]
    inv_freq: Vec<f32>,              // [rotary_dim / 2]

    // MTP's own KV cache: [max_ctx, n_kv_heads * head_dim]
    kv_k: Vec<f32>,
    kv_v: Vec<f32>,

    // Reusable scratch buffers
    concat_buf: Vec<f32>,
    x_buf: Vec<f32>,
    norm_buf: Vec<f32>,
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
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    head_tmp: Vec<f32>,
    embed_scratch: Vec<f32>,
    cur_hidden: Vec<f32>,
    next_hidden: Vec<f32>,
}

impl Qwen35MtpDrafter {
    /// Load `config.json` and `mtp.safetensors` from `dir`.
    pub fn load_dir(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = Qwen35MtpConfig::from_file(dir.join("config.json"))?;
        let mut st = SafetensorsFile::open(dir.join("mtp.safetensors"))?;
        Self::from_parts(cfg, &mut st, max_ctx, num_threads)
    }

    /// Construct from a parsed config and opened safetensors reader.
    pub fn from_parts(
        cfg: Qwen35MtpConfig,
        st: &mut SafetensorsFile,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;

        let pre_fc_norm_embedding =
            read_zero_centered_norm(st, "mtp.pre_fc_norm_embedding.weight", h)?;
        let pre_fc_norm_hidden = read_zero_centered_norm(st, "mtp.pre_fc_norm_hidden.weight", h)?;
        let fc = st.read_f32_checked("mtp.fc.weight", &[h, 2 * h])?;

        let input_layernorm =
            read_zero_centered_norm(st, "mtp.layers.0.input_layernorm.weight", h)?;
        let q_proj = st.read_f32_checked("mtp.layers.0.self_attn.q_proj.weight", &[q_dim * 2, h])?;
        let k_proj = st.read_f32_checked("mtp.layers.0.self_attn.k_proj.weight", &[kv_dim, h])?;
        let v_proj = st.read_f32_checked("mtp.layers.0.self_attn.v_proj.weight", &[kv_dim, h])?;
        let o_proj = st.read_f32_checked("mtp.layers.0.self_attn.o_proj.weight", &[h, q_dim])?;
        let q_norm = read_zero_centered_norm(st, "mtp.layers.0.self_attn.q_norm.weight", hd)?;
        let k_norm = read_zero_centered_norm(st, "mtp.layers.0.self_attn.k_norm.weight", hd)?;
        let post_attention_layernorm =
            read_zero_centered_norm(st, "mtp.layers.0.post_attention_layernorm.weight", h)?;
        let gate_proj = st.read_f32_checked("mtp.layers.0.mlp.gate_proj.weight", &[inter, h])?;
        let up_proj = st.read_f32_checked("mtp.layers.0.mlp.up_proj.weight", &[inter, h])?;
        let down_proj = st.read_f32_checked("mtp.layers.0.mlp.down_proj.weight", &[h, inter])?;
        let norm = read_zero_centered_norm(st, "mtp.norm.weight", h)?;

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();

        let pool = if num_threads > 1 {
            Some(CpuPool::new(num_threads))
        } else {
            None
        };

        Ok(Self {
            disk_bytes: st.file_size(),
            tensor_bytes: st.total_tensor_bytes(),
            cfg,
            max_ctx,
            kv_len: 0,
            pool,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc,
            input_layernorm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            post_attention_layernorm,
            gate_proj,
            up_proj,
            down_proj,
            norm,
            inv_freq,
            kv_k: vec![0.0f32; max_ctx * kv_dim],
            kv_v: vec![0.0f32; max_ctx * kv_dim],
            concat_buf: vec![0.0f32; 2 * h],
            x_buf: vec![0.0f32; h],
            norm_buf: vec![0.0f32; h],
            q_gate_buf: vec![0.0f32; q_dim * 2],
            q_buf: vec![0.0f32; q_dim],
            gate_attn_buf: vec![0.0f32; q_dim],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_out: vec![0.0f32; q_dim],
            o_buf: vec![0.0f32; h],
            mlp_gate: vec![0.0f32; inter],
            mlp_up: vec![0.0f32; inter],
            mlp_down: vec![0.0f32; h],
            scores: vec![0.0f32; max_ctx],
            cos_buf: vec![0.0f32; half_r],
            sin_buf: vec![0.0f32; half_r],
            head_tmp: vec![0.0f32; hd],
            embed_scratch: vec![0.0f32; h],
            cur_hidden: vec![0.0f32; h],
            next_hidden: vec![0.0f32; h],
        })
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub fn reset(&mut self) {
        self.kv_len = 0;
    }

    /// Roll back the MTP layer's own KV cache to `new_kv_len` (must be `<= self.kv_len`).
    ///
    /// During a K-token draft round starting at committed length `C`:
    /// - Step 1 writes slot `C` using the ground-truth `(last_hidden, last_token)` -> permanently valid (`C + 1`).
    /// - Steps `2..=K` write speculative slots `C + 1 .. C + K` using drafted tokens & MTP hidden states.
    /// After target verification, call `rollback(C + 1)` to discard all speculative slots, then
    /// advance the MTP KV cache with the real target hidden states for any accepted draft tokens.
    pub fn rollback(&mut self, new_kv_len: usize) {
        assert!(
            new_kv_len <= self.kv_len,
            "Qwen35MtpDrafter::rollback({new_kv_len}) > current kv_len ({})",
            self.kv_len
        );
        self.kv_len = new_kv_len;
    }

    /// Static memory and per-token linear multiply-add cost.
    /// If `include_lm_head` is true, adds the target's tied `lm_head` GEMV (`vocab_size * hidden_size`).
    pub fn cost_metrics(&self, include_lm_head: bool) -> MtpDrafterCost {
        let h = self.cfg.hidden_size as u64;
        let inter = self.cfg.intermediate_size as u64;
        let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as u64;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as u64;

        let f32_elems = self.pre_fc_norm_embedding.len()
            + self.pre_fc_norm_hidden.len()
            + self.fc.len()
            + self.input_layernorm.len()
            + self.q_proj.len()
            + self.k_proj.len()
            + self.v_proj.len()
            + self.o_proj.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.post_attention_layernorm.len()
            + self.gate_proj.len()
            + self.up_proj.len()
            + self.down_proj.len()
            + self.norm.len();

        // fc + q_proj(2*q_dim) + k_proj + v_proj + o_proj + gate/up/down MLP
        let mut macs = h * (2 * h)
            + (2 * q_dim) * h
            + kv_dim * h
            + kv_dim * h
            + h * q_dim
            + 3 * inter * h;
        if include_lm_head {
            macs += (self.cfg.vocab_size as u64) * h;
        }

        MtpDrafterCost {
            disk_bytes: self.disk_bytes,
            tensor_bytes: self.tensor_bytes,
            f32_weight_bytes: (f32_elems * 4) as u64,
            linear_macs_per_token: macs,
        }
    }

    /// Attention multiply-adds for one drafted token at MTP KV length `kv_len` (inclusive of current token).
    pub fn attention_macs(&self, kv_len: usize) -> u64 {
        2 * (self.cfg.num_attention_heads as u64) * (kv_len as u64) * (self.cfg.head_dim as u64)
    }

    /// Run one MTP forward step on `(token_embed, prev_hidden)`, appending K/V to the MTP KV cache
    /// at slot `self.kv_len` with RoPE position `rope_pos`, advancing `self.kv_len += 1`, and writing
    /// the post-`mtp.norm` hidden state into `out_hidden`.
    pub fn step_embed(
        &mut self,
        token_embed: &[f32],
        prev_hidden: &[f32],
        rope_pos: usize,
        out_hidden: &mut [f32],
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let hd = self.cfg.head_dim;
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let eps = self.cfg.rms_norm_eps;

        if self.kv_len >= self.max_ctx {
            return Err(format!(
                "Qwen35MtpDrafter KV cache full (max_ctx={})",
                self.max_ctx
            ));
        }
        if token_embed.len() != h || prev_hidden.len() != h || out_hidden.len() != h {
            return Err(format!(
                "Qwen35MtpDrafter::step_embed: expected hidden_size={h}, got embed={} hidden={} out={}",
                token_embed.len(),
                prev_hidden.len(),
                out_hidden.len()
            ));
        }

        let pool = self.pool.as_ref();

        // 1. Pre-FC RMSNorms + concat([enorm(embed), hnorm(hidden)]) -> fc
        rmsnorm(
            token_embed,
            &self.pre_fc_norm_embedding,
            eps,
            &mut self.concat_buf[..h],
        );
        rmsnorm(
            prev_hidden,
            &self.pre_fc_norm_hidden,
            eps,
            &mut self.concat_buf[h..2 * h],
        );
        f32_gemv_pool(pool, &self.fc, h, 2 * h, &self.concat_buf, &mut self.x_buf);

        // 2. Precompute partial RoPE cos/sin at rope_pos
        let pos_f = rope_pos as f32;
        for (i, &inv_f) in self.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_buf[i] = ang.cos();
            self.sin_buf[i] = ang.sin();
        }

        // 3. Full-attention sublayer with output sigmoid gate
        rmsnorm(&self.x_buf, &self.input_layernorm, eps, &mut self.norm_buf);
        f32_gemv_pool(
            pool,
            &self.q_proj,
            q_dim * 2,
            h,
            &self.norm_buf,
            &mut self.q_gate_buf,
        );
        f32_gemv_pool(pool, &self.k_proj, kv_dim, h, &self.norm_buf, &mut self.k_buf);
        f32_gemv_pool(pool, &self.v_proj, kv_dim, h, &self.norm_buf, &mut self.v_buf);

        for head in 0..n_heads {
            let base = head * hd * 2;
            let q_src = &self.q_gate_buf[base..base + hd];
            let g_src = &self.q_gate_buf[base + hd..base + 2 * hd];
            self.gate_attn_buf[head * hd..(head + 1) * hd].copy_from_slice(g_src);
            rmsnorm(q_src, &self.q_norm, eps, &mut self.head_tmp);
            apply_partial_rope(
                &mut self.head_tmp,
                self.cfg.rotary_dim,
                &self.cos_buf,
                &self.sin_buf,
            );
            self.q_buf[head * hd..(head + 1) * hd].copy_from_slice(&self.head_tmp);
        }

        for head in 0..n_kv {
            let kh = &mut self.k_buf[head * hd..(head + 1) * hd];
            rmsnorm(kh, &self.k_norm, eps, &mut self.head_tmp);
            apply_partial_rope(
                &mut self.head_tmp,
                self.cfg.rotary_dim,
                &self.cos_buf,
                &self.sin_buf,
            );
            kh.copy_from_slice(&self.head_tmp);
        }

        // Append K, V at slot self.kv_len
        let slot = self.kv_len;
        let kv_off = slot * kv_dim;
        self.kv_k[kv_off..kv_off + kv_dim].copy_from_slice(&self.k_buf);
        self.kv_v[kv_off..kv_off + kv_dim].copy_from_slice(&self.v_buf);
        self.kv_len += 1;

        let seq_len = self.kv_len;
        let scale = 1.0 / (hd as f32).sqrt();
        let gqa = n_heads / n_kv;
        for head in 0..n_heads {
            let kvh = head / gqa;
            let qh = &self.q_buf[head * hd..(head + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let kh = &self.kv_k[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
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
                let vh = &self.kv_v[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                for d in 0..hd {
                    oh[d] += w * vh[d];
                }
            }
            let gh = &self.gate_attn_buf[head * hd..(head + 1) * hd];
            for d in 0..hd {
                oh[d] *= sigmoid(gh[d]);
            }
        }

        f32_gemv_pool(pool, &self.o_proj, h, q_dim, &self.attn_out, &mut self.o_buf);
        for i in 0..h {
            self.x_buf[i] += self.o_buf[i];
        }

        // 4. SwiGLU MLP + residual
        rmsnorm(
            &self.x_buf,
            &self.post_attention_layernorm,
            eps,
            &mut self.norm_buf,
        );
        f32_gemv_pool(
            pool,
            &self.gate_proj,
            inter,
            h,
            &self.norm_buf,
            &mut self.mlp_gate,
        );
        f32_gemv_pool(
            pool,
            &self.up_proj,
            inter,
            h,
            &self.norm_buf,
            &mut self.mlp_up,
        );
        for i in 0..inter {
            self.mlp_gate[i] = silu(self.mlp_gate[i]) * self.mlp_up[i];
        }
        f32_gemv_pool(
            pool,
            &self.down_proj,
            h,
            inter,
            &self.mlp_gate,
            &mut self.mlp_down,
        );
        for i in 0..h {
            self.x_buf[i] += self.mlp_down[i];
        }

        // 5. Final MTP RMSNorm -> out_hidden
        rmsnorm(&self.x_buf, &self.norm, eps, out_hidden);
        Ok(())
    }

    /// Prefill one committed pair `(target_hidden_at_pos, next_token_at_pos_plus_1)` into MTP's KV cache
    /// without computing logits. Uses `rope_pos = self.kv_len + 1` (shifted by +1 from target hidden pos).
    pub fn prefill_step<FE>(
        &mut self,
        next_token: u32,
        prev_hidden: &[f32],
        mut embed_fn: FE,
    ) -> Result<(), String>
    where
        FE: FnMut(u32, &mut [f32]) -> Result<(), String>,
    {
        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let mut out_h = std::mem::take(&mut self.next_hidden);
        let rope_pos = self.kv_len + 1;
        let res = (|| -> Result<(), String> {
            embed_fn(next_token, &mut embed_buf)?;
            self.step_embed(&embed_buf, prev_hidden, rope_pos, &mut out_h)
        })();
        self.embed_scratch = embed_buf;
        self.next_hidden = out_h;
        res
    }

    /// Draft `k` greedy tokens starting from `(last_token, last_hidden)` using `rope_pos = self.kv_len + 1 + step`.
    ///
    /// Appends `k` entries to the MTP KV cache:
    /// - Slot `old_kv_len` (step 0) is computed from the real `(last_hidden, last_token)`.
    /// - Slots `old_kv_len + 1 .. old_kv_len + k` (steps `1..k`) are speculative.
    /// Call `rollback(old_kv_len + 1)` after verification to discard the speculative slots.
    pub fn draft<FE, FL>(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k: usize,
        embed_fn: FE,
        lm_head_argmax: FL,
        out: &mut Vec<u32>,
    ) -> Result<(), String>
    where
        FE: FnMut(u32, &mut [f32]) -> Result<(), String>,
        FL: FnMut(&[f32]) -> Result<u32, String>,
    {
        let start_rope_pos = self.kv_len + 1;
        self.draft_at_pos(last_token, last_hidden, start_rope_pos, k, embed_fn, lm_head_argmax, out)
    }

    /// Same as [`Self::draft`] with an explicit starting RoPE position.
    pub fn draft_at_pos<FE, FL>(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        start_rope_pos: usize,
        k: usize,
        mut embed_fn: FE,
        mut lm_head_argmax: FL,
        out: &mut Vec<u32>,
    ) -> Result<(), String>
    where
        FE: FnMut(u32, &mut [f32]) -> Result<(), String>,
        FL: FnMut(&[f32]) -> Result<u32, String>,
    {
        out.clear();
        if k == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        if last_hidden.len() != h {
            return Err(format!(
                "Qwen35MtpDrafter::draft: last_hidden len {} != hidden_size {h}",
                last_hidden.len()
            ));
        }

        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let mut cur_h = std::mem::take(&mut self.cur_hidden);
        let mut nxt_h = std::mem::take(&mut self.next_hidden);
        cur_h.copy_from_slice(last_hidden);

        let mut tok = last_token;
        let res = (|| -> Result<(), String> {
            for step in 0..k {
                embed_fn(tok, &mut embed_buf)?;
                self.step_embed(&embed_buf, &cur_h, start_rope_pos + step, &mut nxt_h)?;
                tok = lm_head_argmax(&nxt_h)?;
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
// Fast Quantized Qwen3.5 MTP Drafter (Q4/Q8 weights, f16 KV, Shortlist Head)
// ============================================================================

fn read_zero_centered_norm_ref(
    st: &SafetensorsFile,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let mut w = st.read_f32_checked_ref(name, &[expected_len])?;
    for v in &mut w {
        *v += 1.0;
    }
    Ok(w)
}

/// Source for Qwen3.5 target embeddings and tied/untied LM head.
pub enum Qwen35HeadSource {
    /// Zero-copy target `.gguf` or `.aegon` `WeightSource`.
    TargetWeights {
        weights: WeightSource,
        lm_head_name: String,
    },
    /// Standalone target-free benchmark head: pre-extracted trace embeddings + owned quantized
    /// `Q4_G32` head of shape `[head_rows, hidden_size]` so phone benchmarks run without a target model.
    Standalone {
        hidden_size: usize,
        entries: HashMap<u32, Vec<f32>>,
        fallback: Vec<f32>,
        head_mat: QuantMatrix,
    },
}

impl Qwen35HeadSource {
    fn lookup_embed(&self, token_id: u32, out: &mut [f32]) -> Result<(), String> {
        match self {
            Self::TargetWeights { weights, .. } => {
                weights.lookup_row_f32("token_embd.weight", token_id as usize, out)
            }
            Self::Standalone {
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

    fn prefix_logits_len(&self, eff_shortlist: usize) -> Result<usize, String> {
        match self {
            Self::TargetWeights {
                weights,
                lm_head_name,
            } => match weights.matrix(lm_head_name)? {
                TensorView::AegonQ4Soa { rows, .. }
                | TensorView::AegonQ3Soa { rows, .. }
                | TensorView::AegonQ2G32Soa { rows, .. }
                | TensorView::AegonQ2G64Soa { rows, .. } => Ok(rows.max(eff_shortlist)),
                _ => Ok(eff_shortlist),
            },
            Self::Standalone { .. } => Ok(eff_shortlist),
        }
    }

    fn eval_head_shortlist(
        &self,
        pool: &CpuPool,
        shortlist_n: usize,
        extra_ids: &[u32],
        hidden: &[f32],
        xq: &[i8],
        xsc: &[f32],
        xsum: &[i32],
        prefix_logits: &mut [f32],
        extra_logits: &mut [f32],
    ) -> Result<(u32, f32, f32), String> {
        match self {
            Self::TargetWeights {
                weights,
                lm_head_name,
            } => {
                let view = weights.matrix(lm_head_name)?;
                match view {
                    TensorView::Gguf {
                        ggml_type,
                        bytes,
                        rows,
                        cols,
                    } => {
                        let n_eff = shortlist_n.min(rows);
                        let row_stride = ggml_type.row_bytes(cols)?;
                        let prefix_view = TensorView::Gguf {
                            ggml_type,
                            bytes: &bytes[..n_eff * row_stride],
                            rows: n_eff,
                            cols,
                        };
                        gemv_view_pool(
                            pool,
                            prefix_view,
                            hidden,
                            xq,
                            xsc,
                            xsum,
                            &mut prefix_logits[..n_eff],
                        );
                        let mut n_ext = 0usize;
                        for &tok in extra_ids {
                            let r = tok as usize;
                            if r >= n_eff && r < rows {
                                let row = &bytes[r * row_stride..(r + 1) * row_stride];
                                extra_logits[n_ext] = dot_gguf_row(ggml_type, row, hidden, xq, xsc, xsum);
                                n_ext += 1;
                            }
                        }
                        Ok(reduce_shortlist_stats(
                            &prefix_logits[..n_eff],
                            extra_ids,
                            n_eff,
                            rows,
                            &extra_logits[..n_ext],
                        ))
                    }
                    TensorView::AegonQ4RowPacked { bytes, rows, cols } => {
                        let n_eff = shortlist_n.min(rows);
                        let row_stride = q4_row_stride_bytes(cols);
                        let q_len = cols / 2;
                        let prefix_view = TensorView::AegonQ4RowPacked {
                            bytes: &bytes[..n_eff * row_stride],
                            rows: n_eff,
                            cols,
                        };
                        gemv_view_pool(
                            pool,
                            prefix_view,
                            hidden,
                            xq,
                            xsc,
                            xsum,
                            &mut prefix_logits[..n_eff],
                        );
                        let mut n_ext = 0usize;
                        for &tok in extra_ids {
                            let r = tok as usize;
                            if r >= n_eff && r < rows {
                                let row = &bytes[r * row_stride..(r + 1) * row_stride];
                                extra_logits[n_ext] =
                                    dot_q4_g32_row(&row[..q_len], &row[q_len..], xq, xsc, xsum);
                                n_ext += 1;
                            }
                        }
                        Ok(reduce_shortlist_stats(
                            &prefix_logits[..n_eff],
                            extra_ids,
                            n_eff,
                            rows,
                            &extra_logits[..n_ext],
                        ))
                    }
                    other => {
                        // Fallback for non-row-packed layouts: evaluate full vocab
                        let rows = match other {
                            TensorView::AegonQ4Soa { rows, .. }
                            | TensorView::AegonQ3Soa { rows, .. }
                            | TensorView::AegonQ2G32Soa { rows, .. }
                            | TensorView::AegonQ2G64Soa { rows, .. } => rows,
                            _ => unreachable!(),
                        };
                        if prefix_logits.len() < rows {
                            return Err("prefix_logits buffer too small for full SoA fallback".into());
                        }
                        gemv_view_pool(pool, other, hidden, xq, xsc, xsum, &mut prefix_logits[..rows]);
                        Ok(reduce_shortlist_stats(
                            &prefix_logits[..rows],
                            &[],
                            rows,
                            rows,
                            &[],
                        ))
                    }
                }
            }
            Self::Standalone { head_mat, .. } => {
                let n_eff = head_mat.rows.min(prefix_logits.len());
                quant_gemv_pool(pool, head_mat, xq, xsc, xsum, &mut prefix_logits[..n_eff]);
                Ok(reduce_shortlist_stats(
                    &prefix_logits[..n_eff],
                    &[],
                    n_eff,
                    n_eff,
                    &[],
                ))
            }
        }
    }
}

#[inline]
fn reduce_shortlist_stats(
    prefix_logits: &[f32],
    extra_ids: &[u32],
    n_eff: usize,
    vocab_rows: usize,
    extra_logits: &[f32],
) -> (u32, f32, f32) {
    let mut best_tok = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_v = f32::NEG_INFINITY;

    for (i, &v) in prefix_logits.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best_tok = i as u32;
        } else if v > second_v {
            second_v = v;
        }
    }
    let mut ei = 0usize;
    for &tok in extra_ids {
        let r = tok as usize;
        if r >= n_eff && r < vocab_rows {
            let v = extra_logits[ei];
            ei += 1;
            if v > best_v {
                second_v = best_v;
                best_v = v;
                best_tok = tok;
            } else if v > second_v {
                second_v = v;
            }
        }
    }

    let mut sum_exp = 0.0f32;
    for &v in prefix_logits {
        let d = v - best_v;
        if d > -20.0 {
            sum_exp += d.exp();
        }
    }
    for &v in extra_logits {
        let d = v - best_v;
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
    (best_tok, top1_prob, margin)
}

/// Fast quantized CPU implementation of Qwen3.5's single-layer MTP drafter.
///
/// - Quantizes all 8 linear matrices (`Q4_G32` or `Q8_G32`) row-by-row on load without keeping `f32` copies.
/// - Stores its own KV cache in compact `f16` with `rollback(pos)` and batched `prefill_prompt`.
/// - Evaluates the tied target `lm_head` over a fast frequency-ordered prefix `0..shortlist_n` union
///   every token ID seen in the prompt and generated text so far.
/// - Zero heap allocation per drafted token.
pub struct FastQwen35MtpDrafter {
    pub cfg: Qwen35MtpConfig,
    pub quant_fmt: MtpQuantFormat,
    /// Number of base vocabulary rows `[0..shortlist_n)` scored in the head (e.g. `32_768` or full `vocab_size`).
    pub shortlist_n: usize,
    /// Optional confidence threshold in `(0, 1]` to stop drafting early (`0.0` = disabled).
    pub confidence_threshold: f32,
    pub max_ctx: usize,
    kv_len: usize,
    /// RoPE position counter corresponding to the next KV slot (`rope_pos = rope_offset + kv_len`).
    rope_offset: usize,

    pool: CpuPool,
    head_src: Qwen35HeadSource,

    // Norms (pre-shifted +1.0 for zero-centered Qwen3_5RMSNorm)
    pre_fc_norm_embedding: Vec<f32>,
    pre_fc_norm_hidden: Vec<f32>,
    input_layernorm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    norm: Vec<f32>,

    // Quantized linear layers
    fc: QuantMatrix,
    q_proj: QuantMatrix,
    k_proj: QuantMatrix,
    v_proj: QuantMatrix,
    o_proj: QuantMatrix,
    gate_proj: QuantMatrix,
    up_proj: QuantMatrix,
    down_proj: QuantMatrix,
    inv_freq: Vec<f32>,

    // Compact f16 own KV cache: [max_ctx, kv_dim]
    kv_k: Vec<u16>,
    kv_v: Vec<u16>,

    // Dynamic shortlist tracking for tokens >= shortlist_n in prompt + generated history
    extra_ids: Vec<u32>,
    extra_logits: Vec<f32>,
    prefix_logits: Vec<f32>,

    // Preallocated zero-allocation scratch buffers
    concat_buf: Vec<f32>,
    x_buf: Vec<f32>,
    norm_buf: Vec<f32>,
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
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    head_tmp: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    embed_scratch: Vec<f32>,
    cur_hidden: Vec<f32>,
    next_hidden: Vec<f32>,
}

const MAX_EXTRA_SHORTLIST: usize = 2048;

impl FastQwen35MtpDrafter {
    /// Recommended accuracy-preserving quantization format for Qwen3.5 MTP (`Q8_G32` stays within
    /// <1.8 pp overall of f32 reference across K=1..3 on both 2B and 4B).
    pub const RECOMMENDED_QUANT: MtpQuantFormat = MtpQuantFormat::Q8G32;

    /// Recommended base head shortlist size (`65_536` + prompt/generated history IDs).
    /// Callers targeting strict <=3 ms/tok on lower-bandwidth CPUs may use `32_768`.
    pub const RECOMMENDED_SHORTLIST_N: usize = 65_536;

    /// Recommended prompt KV prefill window (last 256 prompt tokens).
    pub const RECOMMENDED_PROMPT_WINDOW: usize = 256;

    /// Validate `cfg` against the target model's `Qwen35Config`.
    pub fn validate_against_target(
        cfg: &Qwen35MtpConfig,
        target: &Qwen35Config,
    ) -> Result<(), String> {
        if cfg.hidden_size != target.hidden_size {
            return Err(format!(
                "Qwen3.5 MTP mismatch: drafter hidden_size ({}) != target hidden_size ({})",
                cfg.hidden_size, target.hidden_size
            ));
        }
        if cfg.vocab_size != target.vocab_size {
            return Err(format!(
                "Qwen3.5 MTP mismatch: drafter vocab_size ({}) != target vocab_size ({})",
                cfg.vocab_size, target.vocab_size
            ));
        }
        if cfg.num_attention_heads != target.num_attention_heads {
            return Err(format!(
                "Qwen3.5 MTP mismatch: drafter num_attention_heads ({}) != target num_attention_heads ({})",
                cfg.num_attention_heads, target.num_attention_heads
            ));
        }
        if cfg.num_key_value_heads != target.num_key_value_heads {
            return Err(format!(
                "Qwen3.5 MTP mismatch: drafter num_key_value_heads ({}) != target num_key_value_heads ({})",
                cfg.num_key_value_heads, target.num_key_value_heads
            ));
        }
        if cfg.head_dim != target.head_dim {
            return Err(format!(
                "Qwen3.5 MTP mismatch: drafter head_dim ({}) != target head_dim ({})",
                cfg.head_dim, target.head_dim
            ));
        }
        Ok(())
    }

    /// Load and validate a fast quantized Qwen3.5 MTP drafter for a specific target model.
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        target_cfg: &Qwen35Config,
        target_weights: WeightSource,
        fmt: MtpQuantFormat,
        shortlist_n: usize,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = Qwen35MtpConfig::from_file(dir.join("config.json"))?;
        Self::validate_against_target(&cfg, target_cfg)?;
        let st = SafetensorsFile::open(dir.join("mtp.safetensors"))?;
        let lm_head_name = if target_cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };
        let head_src = Qwen35HeadSource::TargetWeights {
            weights: target_weights,
            lm_head_name,
        };
        Self::from_parts(cfg, &st, head_src, fmt, shortlist_n, max_ctx, num_threads)
    }

    /// Load a fast quantized Qwen3.5 MTP drafter with a standalone head source (for phone benchmarks / tests).
    pub fn load_standalone(
        dir: impl AsRef<Path>,
        head_src: Qwen35HeadSource,
        fmt: MtpQuantFormat,
        shortlist_n: usize,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = Qwen35MtpConfig::from_file(dir.join("config.json"))?;
        let st = SafetensorsFile::open(dir.join("mtp.safetensors"))?;
        Self::from_parts(cfg, &st, head_src, fmt, shortlist_n, max_ctx, num_threads)
    }

    /// Construct from parsed config + mmap'd/in-memory `SafetensorsFile`.
    pub fn from_parts(
        cfg: Qwen35MtpConfig,
        st: &SafetensorsFile,
        head_src: Qwen35HeadSource,
        fmt: MtpQuantFormat,
        shortlist_n: usize,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;
        let n_thr = num_threads.max(1);
        let eff_shortlist = shortlist_n.min(cfg.vocab_size).max(1);
        let prefix_logits_len = head_src.prefix_logits_len(eff_shortlist)?;

        let pre_fc_norm_embedding =
            read_zero_centered_norm_ref(st, "mtp.pre_fc_norm_embedding.weight", h)?;
        let pre_fc_norm_hidden =
            read_zero_centered_norm_ref(st, "mtp.pre_fc_norm_hidden.weight", h)?;
        let input_layernorm =
            read_zero_centered_norm_ref(st, "mtp.layers.0.input_layernorm.weight", h)?;
        let q_norm = read_zero_centered_norm_ref(st, "mtp.layers.0.self_attn.q_norm.weight", hd)?;
        let k_norm = read_zero_centered_norm_ref(st, "mtp.layers.0.self_attn.k_norm.weight", hd)?;
        let post_attention_layernorm =
            read_zero_centered_norm_ref(st, "mtp.layers.0.post_attention_layernorm.weight", h)?;
        let norm = read_zero_centered_norm_ref(st, "mtp.norm.weight", h)?;

        let fc = QuantMatrix::from_safetensors(st, "mtp.fc.weight", h, 2 * h, fmt, n_thr)?;
        let q_proj = QuantMatrix::from_safetensors(
            st,
            "mtp.layers.0.self_attn.q_proj.weight",
            q_dim * 2,
            h,
            fmt,
            n_thr,
        )?;
        let k_proj = QuantMatrix::from_safetensors(
            st,
            "mtp.layers.0.self_attn.k_proj.weight",
            kv_dim,
            h,
            fmt,
            n_thr,
        )?;
        let v_proj = QuantMatrix::from_safetensors(
            st,
            "mtp.layers.0.self_attn.v_proj.weight",
            kv_dim,
            h,
            fmt,
            n_thr,
        )?;
        let o_proj = QuantMatrix::from_safetensors(
            st,
            "mtp.layers.0.self_attn.o_proj.weight",
            h,
            q_dim,
            fmt,
            n_thr,
        )?;
        let gate_proj = QuantMatrix::from_safetensors(
            st,
            "mtp.layers.0.mlp.gate_proj.weight",
            inter,
            h,
            fmt,
            n_thr,
        )?;
        let up_proj = QuantMatrix::from_safetensors(
            st,
            "mtp.layers.0.mlp.up_proj.weight",
            inter,
            h,
            fmt,
            n_thr,
        )?;
        let down_proj = QuantMatrix::from_safetensors(
            st,
            "mtp.layers.0.mlp.down_proj.weight",
            h,
            inter,
            fmt,
            n_thr,
        )?;

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();

        let max_act = (2 * h).max(inter).max(q_dim);

        Ok(Self {
            cfg,
            quant_fmt: fmt,
            shortlist_n: eff_shortlist,
            confidence_threshold: 0.0,
            max_ctx,
            kv_len: 0,
            rope_offset: 1,
            pool: CpuPool::new(n_thr),
            head_src,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            input_layernorm,
            q_norm,
            k_norm,
            post_attention_layernorm,
            norm,
            fc,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            inv_freq,
            kv_k: vec![0u16; max_ctx * kv_dim],
            kv_v: vec![0u16; max_ctx * kv_dim],
            extra_ids: Vec::with_capacity(MAX_EXTRA_SHORTLIST),
            extra_logits: vec![0.0f32; MAX_EXTRA_SHORTLIST],
            prefix_logits: vec![0.0f32; prefix_logits_len],
            concat_buf: vec![0.0f32; 2 * h],
            x_buf: vec![0.0f32; h],
            norm_buf: vec![0.0f32; h],
            q_gate_buf: vec![0.0f32; q_dim * 2],
            q_buf: vec![0.0f32; q_dim],
            gate_attn_buf: vec![0.0f32; q_dim],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_out: vec![0.0f32; q_dim],
            o_buf: vec![0.0f32; h],
            mlp_gate: vec![0.0f32; inter],
            mlp_up: vec![0.0f32; inter],
            mlp_down: vec![0.0f32; h],
            scores: vec![0.0f32; max_ctx],
            cos_buf: vec![0.0f32; half_r],
            sin_buf: vec![0.0f32; half_r],
            head_tmp: vec![0.0f32; hd],
            act_q: vec![0i8; max_act],
            act_sc: vec![0.0f32; max_act / 32],
            act_sum: vec![0i32; max_act / 32],
            embed_scratch: vec![0.0f32; h],
            cur_hidden: vec![0.0f32; h],
            next_hidden: vec![0.0f32; h],
        })
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    #[inline]
    pub fn rope_offset(&self) -> usize {
        self.rope_offset
    }

    /// Active K cache slice (`[0..kv_len * kv_dim]`, f16 bits). Used by state checks.
    #[inline]
    pub fn kv_k_f16(&self) -> &[u16] {
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        &self.kv_k[..self.kv_len * kv_dim]
    }

    /// Active V cache slice (`[0..kv_len * kv_dim]`, f16 bits). Used by state checks.
    #[inline]
    pub fn kv_v_f16(&self) -> &[u16] {
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        &self.kv_v[..self.kv_len * kv_dim]
    }

    /// Active dynamic extra shortlist token IDs. Used by state checks.
    #[inline]
    pub fn extra_ids(&self) -> &[u32] {
        &self.extra_ids
    }

    /// Compare live MTP KV cache state, RoPE offset, and active shortlist history against another
    /// drafter (used to verify state parity after mixed rounds vs a fresh drafter).
    pub fn state_equals(&self, other: &Self) -> bool {
        if self.kv_len != other.kv_len || self.rope_offset != other.rope_offset {
            return false;
        }
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let active = self.kv_len * kv_dim;
        if self.kv_k[..active] != other.kv_k[..active]
            || self.kv_v[..active] != other.kv_v[..active]
        {
            return false;
        }
        let mut a = self.extra_ids.clone();
        let mut b = other.extra_ids.clone();
        a.sort_unstable();
        b.sort_unstable();
        a == b
    }

    /// Fill MTP KV from a trailing window `[first_pos, first_pos + window_tokens.len())` of a
    /// prefill call (matching `prefill_hidden()`'s `(first_pos, slice)` output).
    ///
    /// When `reset_history` is true (Turn 1), clears `extra_ids` first; otherwise preserves
    /// previously recorded shortlist tokens. Always records `all_prompt_tokens` into `extra_ids`.
    pub fn prefill_prompt_window(
        &mut self,
        all_prompt_tokens: &[u32],
        first_pos: usize,
        window_tokens: &[u32],
        window_hiddens: &[f32],
        reset_history: bool,
    ) -> Result<(), String> {
        let l = window_tokens.len();
        let h = self.cfg.hidden_size;
        if window_hiddens.len() != l * h {
            return Err(format!(
                "prefill_prompt_window: window_hiddens len {} != {} * {h}",
                window_hiddens.len(),
                l
            ));
        }
        self.kv_len = 0;
        if reset_history {
            self.extra_ids.clear();
        }
        for &tok in all_prompt_tokens {
            self.record_history_token(tok);
        }
        if l <= 1 {
            self.rope_offset = (first_pos + l).max(1);
            return Ok(());
        }
        self.rope_offset = first_pos + 1;
        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let res = (|| -> Result<(), String> {
            for i in 0..(l - 1) {
                let tok = window_tokens[i + 1];
                let prev_h = &window_hiddens[i * h..(i + 1) * h];
                self.head_src.lookup_embed(tok, &mut embed_buf)?;
                let rope_pos = self.rope_offset + self.kv_len;
                self.append_kv(&embed_buf, prev_h, rope_pos)?;
            }
            Ok(())
        })();
        self.embed_scratch = embed_buf;
        res
    }

    /// Heap bytes occupied by quantized drafter linear weights + norms.
    pub fn quantized_weight_bytes(&self) -> usize {
        self.fc.byte_len()
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + self.gate_proj.byte_len()
            + self.up_proj.byte_len()
            + self.down_proj.byte_len()
            + (self.pre_fc_norm_embedding.len()
                + self.pre_fc_norm_hidden.len()
                + self.input_layernorm.len()
                + self.q_norm.len()
                + self.k_norm.len()
                + self.post_attention_layernorm.len()
                + self.norm.len())
                * 4
    }

    /// Heap bytes occupied by the compact `f16` MTP KV cache.
    pub fn kv_bytes(&self) -> usize {
        (self.kv_k.len() + self.kv_v.len()) * 2
    }

    /// Change the active head prefix size (`shortlist_n <= vocab_size`) and resize `prefix_logits` if needed.
    pub fn set_shortlist_n(&mut self, n: usize) {
        let eff = n.min(self.cfg.vocab_size).max(1);
        self.shortlist_n = eff;
        if self.prefix_logits.len() < eff {
            self.prefix_logits.resize(eff, 0.0);
        }
        self.extra_ids.clear();
    }

    #[inline]
    pub fn record_history_token(&mut self, tok: u32) {
        if (tok as usize) >= self.shortlist_n
            && self.extra_ids.len() < MAX_EXTRA_SHORTLIST
            && !self.extra_ids.contains(&tok)
        {
            self.extra_ids.push(tok);
        }
    }

    /// Batched prompt fill from target prompt tokens `prompt_tokens[0..L]` and their post-`output_norm`
    /// target hidden states `prompt_hiddens[0..L * H]` (flat contiguous slice).
    ///
    /// Fills the MTP KV cache with the last `max_window` pairs `(h_i, t_{i+1})` for `i in start..L-1`,
    /// where `start = (L - 1).saturating_sub(max_window)` (pass `usize::MAX` for full prompt, `0` for no prompt KV).
    /// Always records all `prompt_tokens` into the dynamic head shortlist history.
    pub fn prefill_prompt(
        &mut self,
        prompt_tokens: &[u32],
        prompt_hiddens: &[f32],
        max_window: usize,
    ) -> Result<(), String> {
        let l = prompt_tokens.len();
        let h = self.cfg.hidden_size;
        if prompt_hiddens.len() != l * h {
            return Err(format!(
                "prefill_prompt: prompt_hiddens len {} != {} * {h}",
                prompt_hiddens.len(),
                l
            ));
        }
        self.reset();
        for &tok in prompt_tokens {
            self.record_history_token(tok);
        }
        if l <= 1 || max_window == 0 {
            self.rope_offset = l.max(1);
            return Ok(());
        }
        let n_pairs = l - 1;
        let start = n_pairs.saturating_sub(max_window);
        self.rope_offset = start + 1;

        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let res = (|| -> Result<(), String> {
            for p in start..n_pairs {
                let tok = prompt_tokens[p + 1];
                let prev_h = &prompt_hiddens[p * h..(p + 1) * h];
                self.head_src.lookup_embed(tok, &mut embed_buf)?;
                let rope_pos = self.rope_offset + self.kv_len;
                self.append_kv(&embed_buf, prev_h, rope_pos)?;
            }
            Ok(())
        })();
        self.embed_scratch = embed_buf;
        res
    }

    /// Adds one (token, hidden) pair to the KV cache. The drafter has a single layer, so
    /// its keys and values need neither attention nor the MLP. Leaves the quantized layer
    /// input in `act_*` and the RoPE tables ready for `step_embed_internal`.
    fn append_kv(
        &mut self,
        token_embed: &[f32],
        prev_hidden: &[f32],
        rope_pos: usize,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;
        let kv_dim = n_kv * hd;
        let eps = self.cfg.rms_norm_eps;

        if self.kv_len >= self.max_ctx {
            return Err(format!(
                "FastQwen35MtpDrafter KV cache full (max_ctx={})",
                self.max_ctx
            ));
        }

        // 1. Pre-FC RMSNorms + concat([enorm(e), hnorm(h)]) -> quantize -> fc
        rmsnorm(
            token_embed,
            &self.pre_fc_norm_embedding,
            eps,
            &mut self.concat_buf[..h],
        );
        rmsnorm(
            prev_hidden,
            &self.pre_fc_norm_hidden,
            eps,
            &mut self.concat_buf[h..2 * h],
        );
        quantize_act_q8_g32(
            &self.concat_buf[..2 * h],
            &mut self.act_q[..2 * h],
            &mut self.act_sc[..2 * h / 32],
            &mut self.act_sum[..2 * h / 32],
        );
        quant_gemv_pool(
            &self.pool,
            &self.fc,
            &self.act_q[..2 * h],
            &self.act_sc[..2 * h / 32],
            &self.act_sum[..2 * h / 32],
            &mut self.x_buf,
        );

        // 2. Precompute partial RoPE cos/sin
        let pos_f = rope_pos as f32;
        for (i, &inv_f) in self.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_buf[i] = ang.cos();
            self.sin_buf[i] = ang.sin();
        }

        // 3. Full-attention sublayer with sigmoid output gate
        rmsnorm(&self.x_buf, &self.input_layernorm, eps, &mut self.norm_buf);
        quantize_act_q8_g32(
            &self.norm_buf[..h],
            &mut self.act_q[..h],
            &mut self.act_sc[..h / 32],
            &mut self.act_sum[..h / 32],
        );
        quant_gemv_pool(
            &self.pool,
            &self.k_proj,
            &self.act_q[..h],
            &self.act_sc[..h / 32],
            &self.act_sum[..h / 32],
            &mut self.k_buf,
        );
        quant_gemv_pool(
            &self.pool,
            &self.v_proj,
            &self.act_q[..h],
            &self.act_sc[..h / 32],
            &self.act_sum[..h / 32],
            &mut self.v_buf,
        );

        for head in 0..n_kv {
            let kh = &mut self.k_buf[head * hd..(head + 1) * hd];
            rmsnorm(kh, &self.k_norm, eps, &mut self.head_tmp);
            apply_partial_rope(
                &mut self.head_tmp,
                self.cfg.rotary_dim,
                &self.cos_buf,
                &self.sin_buf,
            );
            kh.copy_from_slice(&self.head_tmp);
        }

        // Append K, V in compact f16 at slot self.kv_len
        let slot = self.kv_len;
        let kv_off = slot * kv_dim;
        for i in 0..kv_dim {
            self.kv_k[kv_off + i] = f32_to_f16_fast(self.k_buf[i]);
            self.kv_v[kv_off + i] = f32_to_f16_fast(self.v_buf[i]);
        }
        self.kv_len += 1;
        Ok(())
    }

    fn step_embed_internal(
        &mut self,
        token_embed: &[f32],
        prev_hidden: &[f32],
        rope_pos: usize,
        out_hidden: &mut [f32],
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let hd = self.cfg.head_dim;
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let eps = self.cfg.rms_norm_eps;

        self.append_kv(token_embed, prev_hidden, rope_pos)?;

        quant_gemv_pool(
            &self.pool,
            &self.q_proj,
            &self.act_q[..h],
            &self.act_sc[..h / 32],
            &self.act_sum[..h / 32],
            &mut self.q_gate_buf,
        );

        for head in 0..n_heads {
            let base = head * hd * 2;
            let q_src = &self.q_gate_buf[base..base + hd];
            let g_src = &self.q_gate_buf[base + hd..base + 2 * hd];
            self.gate_attn_buf[head * hd..(head + 1) * hd].copy_from_slice(g_src);
            rmsnorm(q_src, &self.q_norm, eps, &mut self.head_tmp);
            apply_partial_rope(
                &mut self.head_tmp,
                self.cfg.rotary_dim,
                &self.cos_buf,
                &self.sin_buf,
            );
            self.q_buf[head * hd..(head + 1) * hd].copy_from_slice(&self.head_tmp);
        }

        let seq_len = self.kv_len;
        let scale = 1.0 / (hd as f32).sqrt();
        let gqa = n_heads / n_kv;
        for head in 0..n_heads {
            let kvh = head / gqa;
            let qh = &self.q_buf[head * hd..(head + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let k_base = t * kv_dim + kvh * hd;
                let dot = dot_f32_f16_u16(qh, &self.kv_k[k_base..k_base + hd]);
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
                let v_base = t * kv_dim + kvh * hd;
                axpy_f32_f16_u16(w, &self.kv_v[v_base..v_base + hd], oh);
            }
            let gh = &self.gate_attn_buf[head * hd..(head + 1) * hd];
            for d in 0..hd {
                oh[d] *= sigmoid(gh[d]);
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
            &self.o_proj,
            &self.act_q[..q_dim],
            &self.act_sc[..q_dim / 32],
            &self.act_sum[..q_dim / 32],
            &mut self.o_buf,
        );
        for i in 0..h {
            self.x_buf[i] += self.o_buf[i];
        }

        // 4. SwiGLU MLP + residual
        rmsnorm(
            &self.x_buf,
            &self.post_attention_layernorm,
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
            &self.gate_proj,
            &self.act_q[..h],
            &self.act_sc[..h / 32],
            &self.act_sum[..h / 32],
            &mut self.mlp_gate,
        );
        quant_gemv_pool(
            &self.pool,
            &self.up_proj,
            &self.act_q[..h],
            &self.act_sc[..h / 32],
            &self.act_sum[..h / 32],
            &mut self.mlp_up,
        );
        for i in 0..inter {
            self.mlp_gate[i] = silu(self.mlp_gate[i]) * self.mlp_up[i];
        }
        quantize_act_q8_g32(
            &self.mlp_gate[..inter],
            &mut self.act_q[..inter],
            &mut self.act_sc[..inter / 32],
            &mut self.act_sum[..inter / 32],
        );
        quant_gemv_pool(
            &self.pool,
            &self.down_proj,
            &self.act_q[..inter],
            &self.act_sc[..inter / 32],
            &self.act_sum[..inter / 32],
            &mut self.mlp_down,
        );
        for i in 0..h {
            self.x_buf[i] += self.mlp_down[i];
        }

        // 5. Final MTP RMSNorm -> out_hidden
        rmsnorm(&self.x_buf, &self.norm, eps, out_hidden);
        Ok(())
    }

    /// Draft up to `k_max` tokens while also returning per-token `(top1_prob, margin)` for ablations.
    ///
    /// Step 0 commits slot `old_kv_len` (ground-truth `(last_hidden, last_token)`). Speculative slots
    /// from steps `1..k_max` are rolled back automatically at the end so `kv_len == old_kv_len + 1`.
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
        let h = self.cfg.hidden_size;
        if last_hidden.len() != h {
            return Err(format!(
                "FastQwen35MtpDrafter::draft: last_hidden len {} != hidden_size {h}",
                last_hidden.len()
            ));
        }

        self.record_history_token(last_token);
        let committed_after_step0 = self.kv_len + 1;
        let thresh = self.confidence_threshold;

        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let mut cur_h = std::mem::take(&mut self.cur_hidden);
        let mut nxt_h = std::mem::take(&mut self.next_hidden);
        cur_h.copy_from_slice(last_hidden);

        let mut tok = last_token;
        let res = (|| -> Result<(), String> {
            for _step in 0..k_max {
                self.head_src.lookup_embed(tok, &mut embed_buf)?;
                let rope_pos = self.rope_offset + self.kv_len;
                self.step_embed_internal(&embed_buf, &cur_h, rope_pos, &mut nxt_h)?;

                quantize_act_q8_g32(
                    &nxt_h[..h],
                    &mut self.act_q[..h],
                    &mut self.act_sc[..h / 32],
                    &mut self.act_sum[..h / 32],
                );
                let (pred, prob, margin) = self.head_src.eval_head_shortlist(
                    &self.pool,
                    self.shortlist_n,
                    &self.extra_ids,
                    &nxt_h[..h],
                    &self.act_q[..h],
                    &self.act_sc[..h / 32],
                    &self.act_sum[..h / 32],
                    &mut self.prefix_logits,
                    &mut self.extra_logits,
                )?;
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

        // Always discard speculative slots from steps >= 1, keeping the ground-truth slot from step 0.
        if self.kv_len > committed_after_step0 {
            self.kv_len = committed_after_step0;
        }
        self.embed_scratch = embed_buf;
        self.cur_hidden = cur_h;
        self.next_hidden = nxt_h;
        res
    }
}

impl MtpDrafter for FastQwen35MtpDrafter {
    fn draft(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        if k_max == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        if last_hidden.len() != h {
            return Err(format!(
                "FastQwen35MtpDrafter::draft: last_hidden len {} != hidden_size {h}",
                last_hidden.len()
            ));
        }

        self.record_history_token(last_token);
        let committed_after_step0 = self.kv_len + 1;
        let thresh = self.confidence_threshold;

        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let mut cur_h = std::mem::take(&mut self.cur_hidden);
        let mut nxt_h = std::mem::take(&mut self.next_hidden);
        cur_h.copy_from_slice(last_hidden);

        let mut tok = last_token;
        let res = (|| -> Result<(), String> {
            for _step in 0..k_max {
                self.head_src.lookup_embed(tok, &mut embed_buf)?;
                let rope_pos = self.rope_offset + self.kv_len;
                self.step_embed_internal(&embed_buf, &cur_h, rope_pos, &mut nxt_h)?;

                quantize_act_q8_g32(
                    &nxt_h[..h],
                    &mut self.act_q[..h],
                    &mut self.act_sc[..h / 32],
                    &mut self.act_sum[..h / 32],
                );
                let (pred, prob, _margin) = self.head_src.eval_head_shortlist(
                    &self.pool,
                    self.shortlist_n,
                    &self.extra_ids,
                    &nxt_h[..h],
                    &self.act_q[..h],
                    &self.act_sc[..h / 32],
                    &self.act_sum[..h / 32],
                    &mut self.prefix_logits,
                    &mut self.extra_logits,
                )?;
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

        if self.kv_len > committed_after_step0 {
            self.kv_len = committed_after_step0;
        }
        self.embed_scratch = embed_buf;
        self.cur_hidden = cur_h;
        self.next_hidden = nxt_h;
        res
    }

    /// Commit `a` newly accepted draft tokens `[d_0, ..., d_{a-1}]` paired with the target's real
    /// post-`output_norm` hidden states `[h_0, ..., h_{a-1}]` produced when verifying `[last_token, d_0, ...]`.
    /// (Note: `(last_hidden, last_token)` was already committed at step 0 of `draft()`, while the
    /// final bonus/correction token and its producing hidden state will be committed by step 0 of
    /// the next `draft()` call.)
    fn commit(&mut self, accepted_tokens: &[u32], real_hiddens: &[f32]) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        if real_hiddens.len() != accepted_tokens.len() * h {
            return Err(format!(
                "FastQwen35MtpDrafter::commit: real_hiddens len {} != {} * {h}",
                real_hiddens.len(),
                accepted_tokens.len()
            ));
        }
        let mut embed_buf = std::mem::take(&mut self.embed_scratch);
        let res = (|| -> Result<(), String> {
            for (i, &tok) in accepted_tokens.iter().enumerate() {
                self.record_history_token(tok);
                let prev_h = &real_hiddens[i * h..(i + 1) * h];
                self.head_src.lookup_embed(tok, &mut embed_buf)?;
                let rope_pos = self.rope_offset + self.kv_len;
                self.append_kv(&embed_buf, prev_h, rope_pos)?;
            }
            Ok(())
        })();
        self.embed_scratch = embed_buf;
        res
    }

    fn reset(&mut self) {
        self.kv_len = 0;
        self.rope_offset = 1;
        self.extra_ids.clear();
    }

    fn rollback(&mut self, pos: usize) {
        assert!(
            pos <= self.kv_len,
            "FastQwen35MtpDrafter::rollback({pos}) > kv_len ({})",
            self.kv_len
        );
        self.kv_len = pos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::mtp_weights::{SafetensorDtype, encode_safetensors};
    use aegon_core::quant::quantize_matrix_q4_g32;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn fast_qwen35_config_validation_and_batched_prefill_commit_rollback() {
        let drafter_cfg = Qwen35MtpConfig {
            vocab_size: 248_320,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        };
        let mut target = Qwen35Config::from_json_bytes(
            br#"{"vocab_size":248320,"hidden_size":2048,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":256}"#,
        )
        .unwrap();
        assert!(FastQwen35MtpDrafter::validate_against_target(&drafter_cfg, &target).is_ok());

        target.hidden_size = 2560;
        let err = FastQwen35MtpDrafter::validate_against_target(&drafter_cfg, &target).unwrap_err();
        assert!(err.contains("hidden_size"), "unexpected err: {err}");

        // Synthetic end-to-end test of prefill_prompt + draft + commit + rollback
        let h = 32usize;
        let inter = 64usize;
        let vocab = 32usize;
        let cfg = Qwen35MtpConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: inter,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 16,
            rotary_dim: 8,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        };
        let fill = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 + seed) * 0.19).sin() * 0.25).collect()
        };
        let zeros = |n: usize| vec![0.0f32; n];
        let q_dim = 32usize;
        let kv_dim = 16usize;

        let pre_e = f32_bytes(&zeros(h));
        let pre_h = f32_bytes(&zeros(h));
        let fc = f32_bytes(&fill(h * 2 * h, 1.0));
        let in_n = f32_bytes(&zeros(h));
        let q = f32_bytes(&fill(q_dim * 2 * h, 2.0));
        let k = f32_bytes(&fill(kv_dim * h, 3.0));
        let v = f32_bytes(&fill(kv_dim * h, 4.0));
        let o = f32_bytes(&fill(h * q_dim, 5.0));
        let qn = f32_bytes(&zeros(16));
        let kn = f32_bytes(&zeros(16));
        let pan = f32_bytes(&zeros(h));
        let gate = f32_bytes(&fill(inter * h, 6.0));
        let up = f32_bytes(&fill(inter * h, 7.0));
        let down = f32_bytes(&fill(h * inter, 8.0));
        let norm = f32_bytes(&zeros(h));

        let blob = encode_safetensors(&[
            ("mtp.pre_fc_norm_embedding.weight", SafetensorDtype::F32, &[h], &pre_e),
            ("mtp.pre_fc_norm_hidden.weight", SafetensorDtype::F32, &[h], &pre_h),
            ("mtp.fc.weight", SafetensorDtype::F32, &[h, 2 * h], &fc),
            ("mtp.layers.0.input_layernorm.weight", SafetensorDtype::F32, &[h], &in_n),
            ("mtp.layers.0.self_attn.q_proj.weight", SafetensorDtype::F32, &[q_dim * 2, h], &q),
            ("mtp.layers.0.self_attn.k_proj.weight", SafetensorDtype::F32, &[kv_dim, h], &k),
            ("mtp.layers.0.self_attn.v_proj.weight", SafetensorDtype::F32, &[kv_dim, h], &v),
            ("mtp.layers.0.self_attn.o_proj.weight", SafetensorDtype::F32, &[h, q_dim], &o),
            ("mtp.layers.0.self_attn.q_norm.weight", SafetensorDtype::F32, &[16], &qn),
            ("mtp.layers.0.self_attn.k_norm.weight", SafetensorDtype::F32, &[16], &kn),
            ("mtp.layers.0.post_attention_layernorm.weight", SafetensorDtype::F32, &[h], &pan),
            ("mtp.layers.0.mlp.gate_proj.weight", SafetensorDtype::F32, &[inter, h], &gate),
            ("mtp.layers.0.mlp.up_proj.weight", SafetensorDtype::F32, &[inter, h], &up),
            ("mtp.layers.0.mlp.down_proj.weight", SafetensorDtype::F32, &[h, inter], &down),
            ("mtp.norm.weight", SafetensorDtype::F32, &[h], &norm),
        ]);
        let st = SafetensorsFile::from_bytes(blob).unwrap();

        let head_f32 = fill(vocab * h, 20.0);
        let head_bytes = quantize_matrix_q4_g32(&head_f32, vocab, h);
        let mut entries = HashMap::new();
        for tok in 0..vocab as u32 {
            entries.insert(tok, head_f32[(tok as usize) * h..(tok as usize + 1) * h].to_vec());
        }
        let head_src = Qwen35HeadSource::Standalone {
            hidden_size: h,
            entries,
            fallback: vec![0.0f32; h],
            head_mat: QuantMatrix {
                fmt: MtpQuantFormat::Q4G32,
                rows: vocab,
                cols: h,
                bytes: head_bytes,
            },
        };
        let mut fast = FastQwen35MtpDrafter::from_parts(
            cfg,
            &st,
            head_src,
            MtpQuantFormat::Q4G32,
            vocab,
            64,
            2,
        )
        .unwrap();

        let prompt_toks = [1u32, 2, 3, 4];
        let prompt_h = fill(4 * h, 30.0);
        fast.prefill_prompt(&prompt_toks, &prompt_h, usize::MAX).unwrap();
        assert_eq!(fast.kv_len(), 3);

        // Filling the KV cache without attention and MLP leaves the same bits as a full step.
        let filled = (fast.kv_k[..3 * 16].to_vec(), fast.kv_v[..3 * 16].to_vec());
        fast.rollback(0);
        let (mut embed, mut out) = (vec![0.0f32; h], vec![0.0f32; h]);
        for i in 0..3 {
            fast.head_src.lookup_embed(prompt_toks[i + 1], &mut embed).unwrap();
            let pos = fast.rope_offset + fast.kv_len;
            fast.step_embed_internal(&embed, &prompt_h[i * h..(i + 1) * h], pos, &mut out).unwrap();
        }
        assert_eq!(filled, (fast.kv_k[..3 * 16].to_vec(), fast.kv_v[..3 * 16].to_vec()));
        assert!(filled.0.iter().any(|&x| x != 0));

        let mut d1 = Vec::new();
        let mut c1 = Vec::new();
        fast.draft(5, &prompt_h[3 * h..4 * h], 3, &mut d1, &mut c1).unwrap();
        // Draft keeps step-0 ground-truth slot, rolling back speculative steps 1..2 -> kv_len == 4
        assert_eq!(fast.kv_len(), 4);
        assert_eq!(d1.len(), 3);
        assert!(c1.iter().all(|&p| p > 0.0 && p <= 1.0));

        // Roll back to 3 and re-draft -> must be identical
        fast.rollback(3);
        let mut d2 = Vec::new();
        let mut c2 = Vec::new();
        fast.draft(5, &prompt_h[3 * h..4 * h], 3, &mut d2, &mut c2).unwrap();
        assert_eq!(d1, d2);
        assert_eq!(c1, c2);

        // Commit 2 accepted tokens -> kv_len advances from 4 to 6
        let acc_h = fill(2 * h, 50.0);
        fast.commit(&d1[..2], &acc_h).unwrap();
        assert_eq!(fast.kv_len(), 6);
    }

    #[test]
    fn synthetic_qwen35_mtp_draft_and_kv_rollback() {
        let cfg = Qwen35MtpConfig {
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 16,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            rotary_dim: 4,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        };
        let fill = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 + seed) * 0.19).sin() * 0.25).collect()
        };
        let zeros = |n: usize| vec![0.0f32; n];

        let pre_e = f32_bytes(&zeros(8));
        let pre_h = f32_bytes(&zeros(8));
        let fc = f32_bytes(&fill(8 * 16, 1.0));
        let in_n = f32_bytes(&zeros(8));
        let q = f32_bytes(&fill(16 * 8, 2.0));
        let k = f32_bytes(&fill(4 * 8, 3.0));
        let v = f32_bytes(&fill(4 * 8, 4.0));
        let o = f32_bytes(&fill(8 * 8, 5.0));
        let qn = f32_bytes(&zeros(4));
        let kn = f32_bytes(&zeros(4));
        let pan = f32_bytes(&zeros(8));
        let gate = f32_bytes(&fill(16 * 8, 6.0));
        let up = f32_bytes(&fill(16 * 8, 7.0));
        let down = f32_bytes(&fill(8 * 16, 8.0));
        let norm = f32_bytes(&zeros(8));

        let blob = encode_safetensors(&[
            ("mtp.pre_fc_norm_embedding.weight", SafetensorDtype::F32, &[8], &pre_e),
            ("mtp.pre_fc_norm_hidden.weight", SafetensorDtype::F32, &[8], &pre_h),
            ("mtp.fc.weight", SafetensorDtype::F32, &[8, 16], &fc),
            ("mtp.layers.0.input_layernorm.weight", SafetensorDtype::F32, &[8], &in_n),
            ("mtp.layers.0.self_attn.q_proj.weight", SafetensorDtype::F32, &[16, 8], &q),
            ("mtp.layers.0.self_attn.k_proj.weight", SafetensorDtype::F32, &[4, 8], &k),
            ("mtp.layers.0.self_attn.v_proj.weight", SafetensorDtype::F32, &[4, 8], &v),
            ("mtp.layers.0.self_attn.o_proj.weight", SafetensorDtype::F32, &[8, 8], &o),
            ("mtp.layers.0.self_attn.q_norm.weight", SafetensorDtype::F32, &[4], &qn),
            ("mtp.layers.0.self_attn.k_norm.weight", SafetensorDtype::F32, &[4], &kn),
            ("mtp.layers.0.post_attention_layernorm.weight", SafetensorDtype::F32, &[8], &pan),
            ("mtp.layers.0.mlp.gate_proj.weight", SafetensorDtype::F32, &[16, 8], &gate),
            ("mtp.layers.0.mlp.up_proj.weight", SafetensorDtype::F32, &[16, 8], &up),
            ("mtp.layers.0.mlp.down_proj.weight", SafetensorDtype::F32, &[8, 16], &down),
            ("mtp.norm.weight", SafetensorDtype::F32, &[8], &norm),
        ]);

        let mut st = SafetensorsFile::from_bytes(blob).unwrap();
        let mut drafter = Qwen35MtpDrafter::from_parts(cfg, &mut st, 32, 1).unwrap();

        let embed_table = fill(16 * 8, 20.0);
        let embed_fn = |tok: u32, out: &mut [f32]| -> Result<(), String> {
            let off = (tok as usize) * 8;
            out.copy_from_slice(&embed_table[off..off + 8]);
            Ok(())
        };
        let lm_argmax = |hid: &[f32]| -> Result<u32, String> {
            let mut best_t = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for t in 0..16 {
                let row = &embed_table[t * 8..(t + 1) * 8];
                let dot: f32 = hid.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
                if dot > best_v {
                    best_v = dot;
                    best_t = t as u32;
                }
            }
            Ok(best_t)
        };

        // Prefill 2 committed tokens
        let h0 = fill(8, 30.0);
        let h1 = fill(8, 31.0);
        let h2 = fill(8, 32.0);
        drafter.prefill_step(1, &h0, embed_fn).unwrap();
        drafter.prefill_step(2, &h1, embed_fn).unwrap();
        assert_eq!(drafter.kv_len(), 2);

        // Draft 3 tokens -> kv_len becomes 5
        let mut d1 = Vec::new();
        drafter.draft(3, &h2, 3, embed_fn, lm_argmax, &mut d1).unwrap();
        assert_eq!(drafter.kv_len(), 5);
        assert_eq!(d1.len(), 3);

        // Roll back to kv_len=2 and re-draft -> must be bit-identical!
        drafter.rollback(2);
        assert_eq!(drafter.kv_len(), 2);
        let mut d2 = Vec::new();
        drafter.draft(3, &h2, 3, embed_fn, lm_argmax, &mut d2).unwrap();
        assert_eq!(d1, d2);
    }

    #[test]
    fn fast_qwen35_mtp_untied_soa_target_shortlist_smaller_than_vocab() {
        use aegon_core::format::{AegonWriter, ArchId, DType};
        use aegon_core::quant::{q4_row_stride_bytes, quantize_row_packed_q4_g32};

        let h = 32usize;
        let inter = 32usize;
        let q_dim = 32usize;
        let kv_dim = 16usize;
        let vocab = 16usize;
        let cfg = Qwen35MtpConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: inter,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 16,
            rotary_dim: 16,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        };
        let fill = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 + seed) * 0.19).sin() * 0.25).collect()
        };
        let zeros = |n: usize| vec![0.0f32; n];

        let pre_e = f32_bytes(&zeros(h));
        let pre_h = f32_bytes(&zeros(h));
        let fc = f32_bytes(&fill(h * 2 * h, 1.0));
        let in_n = f32_bytes(&zeros(h));
        let q = f32_bytes(&fill(q_dim * 2 * h, 2.0));
        let k = f32_bytes(&fill(kv_dim * h, 3.0));
        let v = f32_bytes(&fill(kv_dim * h, 4.0));
        let o = f32_bytes(&fill(h * q_dim, 5.0));
        let qn = f32_bytes(&zeros(16));
        let kn = f32_bytes(&zeros(16));
        let pan = f32_bytes(&zeros(h));
        let gate = f32_bytes(&fill(inter * h, 6.0));
        let up = f32_bytes(&fill(inter * h, 7.0));
        let down = f32_bytes(&fill(h * inter, 8.0));
        let norm = f32_bytes(&zeros(h));

        let blob = encode_safetensors(&[
            ("mtp.pre_fc_norm_embedding.weight", SafetensorDtype::F32, &[h], &pre_e),
            ("mtp.pre_fc_norm_hidden.weight", SafetensorDtype::F32, &[h], &pre_h),
            ("mtp.fc.weight", SafetensorDtype::F32, &[h, 2 * h], &fc),
            ("mtp.layers.0.input_layernorm.weight", SafetensorDtype::F32, &[h], &in_n),
            ("mtp.layers.0.self_attn.q_proj.weight", SafetensorDtype::F32, &[q_dim * 2, h], &q),
            ("mtp.layers.0.self_attn.k_proj.weight", SafetensorDtype::F32, &[kv_dim, h], &k),
            ("mtp.layers.0.self_attn.v_proj.weight", SafetensorDtype::F32, &[kv_dim, h], &v),
            ("mtp.layers.0.self_attn.o_proj.weight", SafetensorDtype::F32, &[h, q_dim], &o),
            ("mtp.layers.0.self_attn.q_norm.weight", SafetensorDtype::F32, &[16], &qn),
            ("mtp.layers.0.self_attn.k_norm.weight", SafetensorDtype::F32, &[16], &kn),
            ("mtp.layers.0.post_attention_layernorm.weight", SafetensorDtype::F32, &[h], &pan),
            ("mtp.layers.0.mlp.gate_proj.weight", SafetensorDtype::F32, &[inter, h], &gate),
            ("mtp.layers.0.mlp.up_proj.weight", SafetensorDtype::F32, &[inter, h], &up),
            ("mtp.layers.0.mlp.down_proj.weight", SafetensorDtype::F32, &[h, inter], &down),
            ("mtp.norm.weight", SafetensorDtype::F32, &[h], &norm),
        ]);
        let st = SafetensorsFile::from_bytes(blob).unwrap();

        // Build an untied .aegon target archive where output.weight is Q4_G32 SoA.
        let embed_f32 = fill(vocab * h, 10.0);
        let head_f32 = fill(vocab * h, 20.0);
        let rs = q4_row_stride_bytes(h);
        let mut embed_rp = vec![0u8; vocab * rs];
        for r in 0..vocab {
            quantize_row_packed_q4_g32(&embed_f32[r * h..(r + 1) * h], &mut embed_rp[r * rs..(r + 1) * rs]);
        }
        let head_soa = quantize_matrix_q4_g32(&head_f32, vocab, h);

        let tmp = std::env::temp_dir().join(format!(
            "aegon_test_mtp_qwen35_soa_head_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&tmp, ArchId::QwenDense, b"{}", b"").unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, h as u64], &embed_rp)
                .unwrap();
            wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, h as u64], &head_soa)
                .unwrap();
            wr.finish().unwrap();
        }
        let ws_short = WeightSource::open(&tmp).unwrap();
        let ws_full = WeightSource::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let mut d_short = FastQwen35MtpDrafter::from_parts(
            cfg.clone(),
            &st,
            Qwen35HeadSource::TargetWeights {
                weights: ws_short,
                lm_head_name: "output.weight".into(),
            },
            MtpQuantFormat::Q4G32,
            4, // shortlist_n < vocab_size: previously failed with "prefix_logits buffer too small"
            64,
            1,
        )
        .unwrap();
        let mut d_full = FastQwen35MtpDrafter::from_parts(
            cfg,
            &st,
            Qwen35HeadSource::TargetWeights {
                weights: ws_full,
                lm_head_name: "output.weight".into(),
            },
            MtpQuantFormat::Q4G32,
            vocab,
            64,
            1,
        )
        .unwrap();

        let h0 = fill(h, 30.0);
        let (mut tok_s, mut conf_s) = (Vec::new(), Vec::new());
        let (mut tok_f, mut conf_f) = (Vec::new(), Vec::new());
        d_short.draft(3, &h0, 3, &mut tok_s, &mut conf_s).unwrap();
        d_full.draft(3, &h0, 3, &mut tok_f, &mut conf_f).unwrap();
        assert_eq!(tok_s, tok_f);
        assert_eq!(conf_s, conf_f);
    }
}
