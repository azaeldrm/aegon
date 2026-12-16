//! 100%-GPU Vulkan Compute Gemma 4 (E4B / E2B) inference engine.
//! Executes all 42 layers (SWA + Full Attention, KV-sharing, PLE, GeGLU, layer_scalar) +
//! `final_norm` + `lm_head` in ONE Vulkan command buffer submission per token.

use std::ptr;
use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;

use crate::ops::{
    ActMulPush, AttnQ8Push, LmHeadChunk, Q4GemmDp4aPush, Q4GemmPush, Q4GemvPush, Q4MatLoc,
    QkNormRopeQ8Push, QuantActPush, RmsNormPush, SlabBuilder, build_lm_head_chunks,
};
use crate::vk::{VkBuf, VkContext};

const LAYERS_PER_SLAB: usize = 2; // Keep every slab < 110 MiB (strictly below Adreno/Mali 128 MiB maxStorageBufferRange)
const PREFILL_BATCH: usize = 64;  // 64-token batched prefill via 32x32 shared-memory tiled DP4A GEMM

struct VkGemma4Layer {
    slab_idx: usize,
    is_sliding: bool,
    shared: bool,
    kv_k_q8: u32,
    kv_k_sc: u32,
    kv_v_q8: u32,
    kv_v_sc: u32,
    kv_cap: u32,
    scalar: f32,
    in_norm_f32: u32,
    post_attn_norm_f32: u32,
    pre_ffn_norm_f32: u32,
    post_ffn_norm_f32: u32,
    post_ple_norm_f32: u32,
    q_norm_f32: u32,
    k_norm_f32: u32,
    q: Q4MatLoc,
    k: Option<Q4MatLoc>,
    v: Option<Q4MatLoc>,
    o: Q4MatLoc,
    gate: Q4MatLoc,
    up: Q4MatLoc,
    down: Q4MatLoc,
    ple_gate: Option<Q4MatLoc>,
    ple_proj: Option<Q4MatLoc>,
}

pub struct Gemma4VulkanModel {
    pub weights: WeightSource,
    pub cfg: Gemma4Config,
    pub tokenizer: AegonTokenizer,
    pub vk: Arc<VkContext>,
    slabs: Vec<VkBuf>,
    layers: Vec<VkGemma4Layer>,
    final_norm_slab: VkBuf,
    final_norm_f32: u32,
    ple_proj_norm_f32: u32,
    ple_model_proj: Option<Q4MatLoc>,
    lm_chunks: Vec<LmHeadChunk>,
    kv_total_u32: usize,
    max_ctx: usize,
}

unsafe impl Send for Gemma4VulkanModel {}
unsafe impl Sync for Gemma4VulkanModel {}

impl Gemma4VulkanModel {
    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_gemma4_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let vk = Arc::new(VkContext::new()?);

        // Compute Q8_G32 KV cache offsets for producer layers (< first_kv_shared_layer)
        // 3.76x smaller than FP32: 123.7 MiB -> 32.9 MiB at 2K ctx (unlocks 8K+ ctx in one < 112 MiB buffer!)
        let first_shared = cfg.first_kv_shared_layer();
        let mut kv_u32 = 0usize;
        let mut prod_kv_offs = vec![(0u32, 0u32, 0u32, 0u32, 0u32); first_shared];
        for l in 0..first_shared {
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let hd = cfg.layer_head_dim(l);
            let kv_dim = cfg.num_key_value_heads * hd;
            let cap = if is_sliding { cfg.sliding_window.min(max_ctx) } else { max_ctx };
            let q8_w = cap * (kv_dim / 4);
            let sc_w = cap * (kv_dim / 64);
            let k_q8 = kv_u32 as u32; kv_u32 += q8_w;
            let k_sc = kv_u32 as u32; kv_u32 += sc_w;
            let v_q8 = kv_u32 as u32; kv_u32 += q8_w;
            let v_sc = kv_u32 as u32; kv_u32 += sc_w;
            prod_kv_offs[l] = (k_q8, k_sc, v_q8, v_sc, cap as u32);
        }

        let mut slabs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let slab_idx = slabs.len();
            let mut sb = SlabBuilder::new();
            for l in start..end {
                let p = format!("l{l}");
                let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
                let shared = cfg.is_kv_shared(l);
                let prod = cfg.kv_cache_layer(l);
                let (kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc, kv_cap) = prod_kv_offs[prod];

                let scalar = weights.read_f32_vec(&format!("{p}.scalar"))?[0];
                let in_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.in_norm"))?;
                let post_attn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.post_attn_norm"))?;
                let pre_ffn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.pre_ffn_norm"))?;
                let post_ffn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.post_ffn_norm"))?;
                let post_ple_norm_f32 = if cfg.hidden_size_per_layer_input > 0 {
                    sb.push_f32_vec(&weights, &format!("{p}.post_ple_norm"))?
                } else {
                    0
                };
                let q_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.q_norm"))?;
                let k_norm_f32 = if !shared {
                    sb.push_f32_vec(&weights, &format!("{p}.k_norm"))?
                } else {
                    0
                };

                let q = sb.push_q4_matrix(&weights, &format!("{p}.q"))?;
                let k = if !shared { Some(sb.push_q4_matrix(&weights, &format!("{p}.k"))?) } else { None };
                let v = if !shared { Some(sb.push_q4_matrix(&weights, &format!("{p}.v"))?) } else { None };
                let o = sb.push_q4_matrix(&weights, &format!("{p}.o"))?;
                let gate = sb.push_q4_matrix(&weights, &format!("{p}.gate"))?;
                let up = sb.push_q4_matrix(&weights, &format!("{p}.up"))?;
                let down = sb.push_q4_matrix(&weights, &format!("{p}.down"))?;
                let (ple_gate, ple_proj) = if cfg.hidden_size_per_layer_input > 0 {
                    (
                        Some(sb.push_q4_matrix(&weights, &format!("{p}.ple_gate"))?),
                        Some(sb.push_q4_matrix(&weights, &format!("{p}.ple_proj"))?),
                    )
                } else {
                    (None, None)
                };

                layers.push(VkGemma4Layer {
                    slab_idx,
                    is_sliding,
                    shared,
                    kv_k_q8,
                    kv_k_sc,
                    kv_v_q8,
                    kv_v_sc,
                    kv_cap,
                    scalar,
                    in_norm_f32,
                    post_attn_norm_f32,
                    pre_ffn_norm_f32,
                    post_ffn_norm_f32,
                    post_ple_norm_f32,
                    q_norm_f32,
                    k_norm_f32,
                    q,
                    k,
                    v,
                    o,
                    gate,
                    up,
                    down,
                    ple_gate,
                    ple_proj,
                });
            }
            slabs.push(sb.upload(&vk)?);
            start = end;
        }

        let mut norm_sb = SlabBuilder::new();
        let final_norm_f32 = norm_sb.push_f32_vec(&weights, "final_norm")?;
        let (ple_proj_norm_f32, ple_model_proj) = if cfg.hidden_size_per_layer_input > 0 {
            (
                norm_sb.push_f32_vec(&weights, "ple_proj_norm")?,
                Some(norm_sb.push_q4_matrix(&weights, "ple_model_proj")?),
            )
        } else {
            (0, None)
        };
        let final_norm_slab = norm_sb.upload(&vk)?;
        let lm_chunks = build_lm_head_chunks(&vk, &weights, "embed")?;

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            vk,
            slabs,
            layers,
            final_norm_slab,
            final_norm_f32,
            ple_proj_norm_f32,
            ple_model_proj,
            lm_chunks,
            kv_total_u32: kv_u32,
            max_ctx,
        })
    }
}

impl Drop for Gemma4VulkanModel {
    fn drop(&mut self) {
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        for c in self.lm_chunks.drain(..) {
            self.vk.free_buffer(c.slab);
        }
        let fn_slab = std::mem::replace(
            &mut self.final_norm_slab,
            VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
        );
        if fn_slab.buffer != 0 {
            self.vk.free_buffer(fn_slab);
        }
    }
}

pub struct Gemma4VulkanSession {
    pub model: Arc<Gemma4VulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    kv_buf: VkBuf,
    act_buf: VkBuf,
    io_buf: VkBuf, // [h_in(hs), ple_tok(layers*ple_dim), logits(vocab)]
    off_h: u32,
    off_norm: u32,
    off_q_in: u32,
    off_q: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_o: u32,
    off_o_norm: u32,
    off_mlp_gate: u32,
    off_mlp_up: u32,
    off_mlp_act: u32,
    off_ple_all: u32,
    off_ple_tmp: u32,
    off_ple_gate: u32,
    io_ple_f32: u32,
    io_logits_f32: u32,
    h_tmp: Vec<f32>,
    ple_tok: Vec<f32>,
    verify_act_buf: Option<VkBuf>,
    verify_io_buf: Option<VkBuf>,
    verify_q_buf: Option<VkBuf>,
    verify_m_buf: Option<VkBuf>,
    verify_h_tmp: Vec<f32>,
    verify_ple_tmp: Vec<f32>,
    pub logits: Vec<f32>,
}

unsafe impl Send for Gemma4VulkanSession {}

impl Gemma4VulkanSession {
    pub fn new(model: Arc<Gemma4VulkanModel>, max_ctx: usize, _num_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let inter = cfg.max_intermediate_size();
        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q = cfg.num_attention_heads * max_hd;
        let max_kv = cfg.num_key_value_heads * max_hd;
        let ple_total = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let kv_buf = model.vk.alloc_buffer(model.kv_total_u32 * 4, false)?;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h = cur; cur = align16(cur + hs as u32);
        let off_norm = cur; cur = align16(cur + hs as u32);
        let off_q_in = cur; cur = align16(cur + max_q as u32);
        let off_q = cur; cur = align16(cur + max_q as u32);
        let off_k = cur; cur = align16(cur + max_kv as u32);
        let off_v = cur; cur = align16(cur + max_kv as u32);
        let off_attn_out = cur; cur = align16(cur + max_q as u32);
        let off_o = cur; cur = align16(cur + hs as u32);
        let off_o_norm = cur; cur = align16(cur + hs as u32);
        let off_mlp_gate = cur; cur = align16(cur + inter as u32);
        let off_mlp_up = cur; cur = align16(cur + inter as u32);
        let off_mlp_act = cur; cur = align16(cur + inter as u32);
        let off_ple_all = cur; cur = align16(cur + ple_total.max(16) as u32);
        let off_ple_tmp = cur; cur = align16(cur + ple_total.max(16) as u32);
        let off_ple_gate = cur; cur = align16(cur + cfg.hidden_size_per_layer_input.max(16) as u32);

        let act_buf = model.vk.alloc_buffer(cur as usize * 4, false)?;

        let io_ple_f32 = align16(hs as u32);
        let io_logits_f32 = align16(io_ple_f32 + ple_total.max(16) as u32);
        let io_buf = model.vk.alloc_buffer((io_logits_f32 as usize + cfg.vocab_size) * 4, true)?;

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            kv_buf,
            act_buf,
            io_buf,
            off_h,
            off_norm,
            off_q_in,
            off_q,
            off_k,
            off_v,
            off_attn_out,
            off_o,
            off_o_norm,
            off_mlp_gate,
            off_mlp_up,
            off_mlp_act,
            off_ple_all,
            off_ple_tmp,
            off_ple_gate,
            io_ple_f32,
            io_logits_f32,
            h_tmp: vec![0.0f32; hs],
            ple_tok: vec![0.0f32; ple_total],
            verify_act_buf: None,
            verify_io_buf: None,
            verify_q_buf: None,
            verify_m_buf: None,
            verify_h_tmp: Vec::new(),
            verify_ple_tmp: Vec::new(),
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size;
        let hs_u = hs as u32;
        let eps = cfg.rms_norm_eps;
        let ple_dim = cfg.hidden_size_per_layer_input;

        // 1. Token embedding * sqrt(hs) + PLE preparation
        m.weights.lookup_row_f32("embed", token_id as usize, &mut self.h_tmp)?;
        let emb_scale = (hs as f32).sqrt();
        for v in &mut self.h_tmp {
            *v *= emb_scale;
        }
        unsafe {
            ptr::copy_nonoverlapping(self.h_tmp.as_ptr() as *const u8, self.io_buf.mapped, hs * 4);
        }

        let max_layers = if compute_logits {
            cfg.num_hidden_layers
        } else {
            cfg.first_kv_shared_layer()
        };

        if ple_dim > 0 {
            m.weights.lookup_row_f32("ple", token_id as usize, &mut self.ple_tok)?;
            let tok_scale = (ple_dim as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
            let active_ple = max_layers * ple_dim;
            for v in &mut self.ple_tok[..active_ple] {
                *v *= tok_scale;
            }
            unsafe {
                let dst = self.io_buf.mapped.add(self.io_ple_f32 as usize * 4);
                ptr::copy_nonoverlapping(self.ple_tok.as_ptr() as *const u8, dst, active_ple * 4);
            }
        }

        // 2. Record entire Gemma 4 forward pass (including GPU PLE projection!) into ONE Vulkan command buffer!
        vk.begin_batch()?;
        vk.cmd_copy(&self.io_buf, 0, &self.act_buf, self.off_h as usize * 4, hs * 4);
        if ple_dim > 0 {
            let active_ple = max_layers * ple_dim;
            vk.cmd_copy(
                &self.io_buf,
                self.io_ple_f32 as usize * 4,
                &self.act_buf,
                self.off_ple_all as usize * 4,
                active_ple * 4,
            );
        }
        vk.barrier_transfer();

        if let Some(mp) = &m.ple_model_proj {
            let active_ple = (max_layers * ple_dim) as u32;
            let mp_scale = (hs as f32).powf(-0.5);
            vk.dispatch(
                &vk.p_q4_gemv,
                &[&m.final_norm_slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: active_ple, cols: mp.cols,
                    qs_word_off: mp.qs_word_off, sc_word_off: mp.sc_word_off,
                    x_vec4_off: self.off_h / 4, y_f32_off: self.off_ple_tmp,
                    alpha: mp_scale, add_to_y: 0,
                },
                (active_ple + 3) / 4, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &m.final_norm_slab, &self.act_buf],
                &RmsNormPush {
                    group_size: ple_dim as u32,
                    x_off: self.off_ple_tmp,
                    w_off: m.ple_proj_norm_f32 | 0x8000_0000,
                    y_off: self.off_ple_tmp,
                    eps,
                },
                max_layers as u32, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_act_mul,
                &[&self.act_buf, &self.act_buf, &self.act_buf],
                &ActMulPush {
                    count: active_ple,
                    a_off: self.off_ple_all,
                    b_off: self.off_ple_tmp,
                    d_off: self.off_ple_all,
                    mode: 2,
                    alpha: std::f32::consts::FRAC_1_SQRT_2,
                },
                (active_ple + 63) / 64, 1, 1,
            )?;
            vk.barrier();
        }

        for l in 0..max_layers {
            let layer = &m.layers[l];
            let slab = &m.slabs[layer.slab_idx];
            let hd = cfg.layer_head_dim(l) as u32;
            let n_heads = cfg.num_attention_heads as u32;
            let n_kv = cfg.num_key_value_heads as u32;
            let kv_stride = n_kv * hd;

            // Pre-attention RMSNorm
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, slab, &self.act_buf],
                &RmsNormPush { group_size: hs_u, x_off: self.off_h, w_off: layer.in_norm_f32, y_off: self.off_norm, eps },
                1, 1, 1,
            )?;
            vk.barrier();

            // Q (and K, V if not KV-shared)
            vk.dispatch(
                &vk.p_q4_gemv,
                &[slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: layer.q.rows, cols: layer.q.cols,
                    qs_word_off: layer.q.qs_word_off, sc_word_off: layer.q.sc_word_off,
                    x_vec4_off: self.off_norm / 4, y_f32_off: self.off_q_in,
                    alpha: 1.0, add_to_y: 0,
                },
                (layer.q.rows + 3) / 4, 1, 1,
            )?;
            if !layer.shared {
                let km = layer.k.as_ref().unwrap();
                let vm = layer.v.as_ref().unwrap();
                vk.dispatch(
                    &vk.p_q4_gemv,
                    &[slab, &self.act_buf, &self.act_buf],
                    &Q4GemvPush {
                        rows: km.rows, cols: km.cols,
                        qs_word_off: km.qs_word_off, sc_word_off: km.sc_word_off,
                        x_vec4_off: self.off_norm / 4, y_f32_off: self.off_k,
                        alpha: 1.0, add_to_y: 0,
                    },
                    (km.rows + 3) / 4, 1, 1,
                )?;
                vk.dispatch(
                    &vk.p_q4_gemv,
                    &[slab, &self.act_buf, &self.act_buf],
                    &Q4GemvPush {
                        rows: vm.rows, cols: vm.cols,
                        qs_word_off: vm.qs_word_off, sc_word_off: vm.sc_word_off,
                        x_vec4_off: self.off_norm / 4, y_f32_off: self.off_v,
                        alpha: 1.0, add_to_y: 0,
                    },
                    (vm.rows + 3) / 4, 1, 1,
                )?;
            }
            vk.barrier();

            // Q/K norm + RoPE + V unit-norm + KV write
            let (rope_angles, rope_theta) = if layer.is_sliding {
                (hd / 2, cfg.rope_theta_sliding)
            } else {
                (((hd as f32) * cfg.partial_rotary_factor_full * 0.5).round() as u32, cfg.rope_theta_full)
            };
            let kv_slot = if layer.is_sliding { (pos as u32) % layer.kv_cap } else { pos as u32 };
            let wg_cnt = if layer.shared { n_heads } else { n_heads + n_kv };
            vk.dispatch(
                &vk.p_qknorm_rope_q8,
                &[&self.act_buf, slab, &self.act_buf, &self.kv_buf],
                &QkNormRopeQ8Push {
                    n_heads,
                    n_kv,
                    hd,
                    rope_angles,
                    rope_pair_stride: hd / 2,
                    rope_denom: hd,
                    q_in_off: self.off_q_in,
                    k_in_off: self.off_k,
                    v_in_off: self.off_v,
                    q_out_off: self.off_q,
                    gate_out_off: u32::MAX,
                    q_norm_off: layer.q_norm_f32,
                    k_norm_off: layer.k_norm_f32,
                    kv_k_q8_off: layer.kv_k_q8,
                    kv_k_sc_off: layer.kv_k_sc,
                    kv_v_q8_off: layer.kv_v_q8,
                    kv_v_sc_off: layer.kv_v_sc,
                    kv_slot,
                    kv_stride,
                    pos: pos as u32,
                    rope_theta,
                    eps,
                    norm_v: 1,
                },
                wg_cnt, 1, 1,
            )?;
            vk.barrier();

            // GQA Attention (Q8_G32 KV cache, Gemma 4 scale = 1.0!)
            let start_pos = if layer.is_sliding && (pos as u32 + 1) > layer.kv_cap {
                (pos as u32 + 1) - layer.kv_cap
            } else {
                0
            };
            let seq_len = (pos as u32 + 1) - start_pos;
            vk.dispatch(
                &vk.p_attn_q8,
                &[&self.act_buf, &self.kv_buf, &self.act_buf, &self.act_buf],
                &AttnQ8Push {
                    n_heads,
                    n_kv,
                    hd,
                    kv_stride,
                    kv_cap: layer.kv_cap,
                    is_sliding: layer.is_sliding as u32,
                    start_pos,
                    seq_len,
                    q_off: self.off_q,
                    k_q8_off: layer.kv_k_q8,
                    k_sc_off: layer.kv_k_sc,
                    v_q8_off: layer.kv_v_q8,
                    v_sc_off: layer.kv_v_sc,
                    gate_off: u32::MAX,
                    out_off: self.off_attn_out,
                    scale: 1.0,
                },
                n_heads, 1, 1,
            )?;
            vk.barrier();

            // O proj -> post_attn_norm -> residual add
            vk.dispatch(
                &vk.p_q4_gemv,
                &[slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: layer.o.rows, cols: layer.o.cols,
                    qs_word_off: layer.o.qs_word_off, sc_word_off: layer.o.sc_word_off,
                    x_vec4_off: self.off_attn_out / 4, y_f32_off: self.off_o,
                    alpha: 1.0, add_to_y: 0,
                },
                (layer.o.rows + 3) / 4, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, slab, &self.act_buf],
                &RmsNormPush { group_size: hs_u, x_off: self.off_o, w_off: layer.post_attn_norm_f32, y_off: self.off_o_norm, eps },
                1, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_act_mul,
                &[&self.act_buf, &self.act_buf, &self.act_buf],
                &ActMulPush { count: hs_u, a_off: self.off_h, b_off: self.off_o_norm, d_off: self.off_h, mode: 2, alpha: 1.0 },
                (hs_u + 63) / 64, 1, 1,
            )?;
            vk.barrier();

            // GeGLU MLP -> post_ffn_norm -> residual add
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, slab, &self.act_buf],
                &RmsNormPush { group_size: hs_u, x_off: self.off_h, w_off: layer.pre_ffn_norm_f32, y_off: self.off_norm, eps },
                1, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_q4_gemv,
                &[slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: layer.gate.rows, cols: layer.gate.cols,
                    qs_word_off: layer.gate.qs_word_off, sc_word_off: layer.gate.sc_word_off,
                    x_vec4_off: self.off_norm / 4, y_f32_off: self.off_mlp_gate,
                    alpha: 1.0, add_to_y: 0,
                },
                (layer.gate.rows + 3) / 4, 1, 1,
            )?;
            vk.dispatch(
                &vk.p_q4_gemv,
                &[slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: layer.up.rows, cols: layer.up.cols,
                    qs_word_off: layer.up.qs_word_off, sc_word_off: layer.up.sc_word_off,
                    x_vec4_off: self.off_norm / 4, y_f32_off: self.off_mlp_up,
                    alpha: 1.0, add_to_y: 0,
                },
                (layer.up.rows + 3) / 4, 1, 1,
            )?;
            vk.barrier();
            let inter_u = layer.gate.rows;
            vk.dispatch(
                &vk.p_act_mul,
                &[&self.act_buf, &self.act_buf, &self.act_buf],
                &ActMulPush { count: inter_u, a_off: self.off_mlp_gate, b_off: self.off_mlp_up, d_off: self.off_mlp_act, mode: 1, alpha: 1.0 },
                (inter_u + 63) / 64, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_q4_gemv,
                &[slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: layer.down.rows, cols: layer.down.cols,
                    qs_word_off: layer.down.qs_word_off, sc_word_off: layer.down.sc_word_off,
                    x_vec4_off: self.off_mlp_act / 4, y_f32_off: self.off_o,
                    alpha: 1.0, add_to_y: 0,
                },
                (layer.down.rows + 3) / 4, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, slab, &self.act_buf],
                &RmsNormPush { group_size: hs_u, x_off: self.off_o, w_off: layer.post_ffn_norm_f32, y_off: self.off_o_norm, eps },
                1, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_act_mul,
                &[&self.act_buf, &self.act_buf, &self.act_buf],
                &ActMulPush { count: hs_u, a_off: self.off_h, b_off: self.off_o_norm, d_off: self.off_h, mode: 2, alpha: 1.0 },
                (hs_u + 63) / 64, 1, 1,
            )?;
            vk.barrier();

            // Per-Layer Embedding (PLE) residual
            if let (Some(pg), Some(pp)) = (&layer.ple_gate, &layer.ple_proj) {
                let p_off = self.off_ple_all + (l * ple_dim) as u32;
                vk.dispatch(
                    &vk.p_q4_gemv,
                    &[slab, &self.act_buf, &self.act_buf],
                    &Q4GemvPush {
                        rows: pg.rows, cols: pg.cols,
                        qs_word_off: pg.qs_word_off, sc_word_off: pg.sc_word_off,
                        x_vec4_off: self.off_h / 4, y_f32_off: self.off_ple_gate,
                        alpha: 1.0, add_to_y: 0,
                    },
                    (pg.rows + 3) / 4, 1, 1,
                )?;
                vk.barrier();
                vk.dispatch(
                    &vk.p_act_mul,
                    &[&self.act_buf, &self.act_buf, &self.act_buf],
                    &ActMulPush { count: ple_dim as u32, a_off: self.off_ple_gate, b_off: p_off, d_off: self.off_ple_gate, mode: 1, alpha: 1.0 },
                    (ple_dim as u32 + 63) / 64, 1, 1,
                )?;
                vk.barrier();
                vk.dispatch(
                    &vk.p_q4_gemv,
                    &[slab, &self.act_buf, &self.act_buf],
                    &Q4GemvPush {
                        rows: pp.rows, cols: pp.cols,
                        qs_word_off: pp.qs_word_off, sc_word_off: pp.sc_word_off,
                        x_vec4_off: self.off_ple_gate / 4, y_f32_off: self.off_o,
                        alpha: 1.0, add_to_y: 0,
                    },
                    (pp.rows + 3) / 4, 1, 1,
                )?;
                vk.barrier();
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, slab, &self.act_buf],
                    &RmsNormPush { group_size: hs_u, x_off: self.off_o, w_off: layer.post_ple_norm_f32, y_off: self.off_o_norm, eps },
                    1, 1, 1,
                )?;
                vk.barrier();
                vk.dispatch(
                    &vk.p_act_mul,
                    &[&self.act_buf, &self.act_buf, &self.act_buf],
                    &ActMulPush { count: hs_u, a_off: self.off_h, b_off: self.off_o_norm, d_off: self.off_h, mode: 2, alpha: 1.0 },
                    (hs_u + 63) / 64, 1, 1,
                )?;
                vk.barrier();
            }

            // Layer scalar multiply
            if (layer.scalar - 1.0).abs() > 1e-6 {
                vk.dispatch(
                    &vk.p_act_mul,
                    &[&self.act_buf, &self.act_buf, &self.act_buf],
                    &ActMulPush { count: hs_u, a_off: self.off_h, b_off: self.off_h, d_off: self.off_h, mode: 3, alpha: layer.scalar },
                    (hs_u + 63) / 64, 1, 1,
                )?;
                vk.barrier();
            }
        }

        if compute_logits {
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &m.final_norm_slab, &self.act_buf],
                &RmsNormPush { group_size: hs_u, x_off: self.off_h, w_off: m.final_norm_f32, y_off: self.off_norm, eps },
                1, 1, 1,
            )?;
            vk.barrier();
            for chunk in &m.lm_chunks {
                vk.dispatch(
                    &vk.p_q4_gemv,
                    &[&chunk.slab, &self.act_buf, &self.io_buf],
                    &Q4GemvPush {
                        rows: chunk.mat.rows, cols: chunk.mat.cols,
                        qs_word_off: chunk.mat.qs_word_off, sc_word_off: chunk.mat.sc_word_off,
                        x_vec4_off: self.off_norm / 4, y_f32_off: self.io_logits_f32 + chunk.row_start,
                        alpha: 1.0, add_to_y: 0,
                    },
                    ((chunk.mat.rows + 3) / 4).min(65535), 1, 1,
                )?;
            }
        }

        vk.submit_and_wait()?;
        self.pos += 1;

        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
            }
            if cfg.final_logit_softcapping > 0.0 {
                let cap = cfg.final_logit_softcapping;
                let inv = 1.0 / cap;
                for v in &mut self.logits {
                    *v = (*v * inv).tanh() * cap;
                }
            }
        }
        Ok(())
    }

    /// High-throughput 32-token batched Vulkan prefill for Gemma 4 using branchless 4x4 `vk_q4_gemm`.
    /// Runs ONLY the KV-producer layers (`0..first_kv_shared_layer`) across all prefix tokens in chunks
    /// of up to 32 tokens, then runs the final prompt token through all 42 layers + `lm_head`.
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() <= 2 {
            for (i, &tok) in tokens.iter().enumerate() {
                self.forward_token(tok, i + 1 == tokens.len())?;
            }
            return Ok(());
        }

        let prefix = &tokens[..tokens.len() - 1];
        let last_tok = tokens[tokens.len() - 1];
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size;
        let hs_u = hs as u32;
        let inter = cfg.max_intermediate_size();
        let eps = cfg.rms_norm_eps;
        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q = cfg.num_attention_heads * max_hd;
        let max_kv = cfg.num_key_value_heads * max_hd;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let first_shared = cfg.first_kv_shared_layer();
        let prod_ple = first_shared * ple_dim;
        let bmax = prefix.len().min(PREFILL_BATCH);

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let b_h = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_norm = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_q_in = cur; cur = align16(cur + (bmax * max_q) as u32);
        let b_q = cur; cur = align16(cur + (bmax * max_q) as u32);
        let b_k = cur; cur = align16(cur + (bmax * max_kv) as u32);
        let b_v = cur; cur = align16(cur + (bmax * max_kv) as u32);
        let b_attn = cur; cur = align16(cur + (bmax * max_q) as u32);
        let b_o = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_o_norm = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_gate = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_up = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_act = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_ple_all = cur; cur = align16(cur + (bmax * prod_ple).max(16) as u32);
        let b_ple_tmp = cur; cur = align16(cur + (bmax * prod_ple).max(16) as u32);
        let b_ple_gate = cur; cur = align16(cur + (bmax * ple_dim).max(16) as u32);

        let batch_act = vk.alloc_buffer(cur as usize * 4, false)?;
        let in_ple_f32 = align16((bmax * hs) as u32);
        let batch_in = vk.alloc_buffer((in_ple_f32 as usize + (bmax * prod_ple).max(16)) * 4, true)?;
        let max_q_cols = hs.max(inter).max(max_q).max(ple_dim).max(32);
        let batch_q = vk.alloc_buffer(bmax * max_q_cols, false)?;
        let batch_m = vk.alloc_buffer(bmax * (max_q_cols / 32) * 8, false)?;
        let mut h_batch = vec![0.0f32; bmax * hs];
        let mut ple_batch = vec![0.0f32; bmax * prod_ple];
        let emb_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;

        let quant_if_dp4a = |x_f32_off: u32, cols: u32, b_u: u32| -> Result<(), String> {
            if vk.p_q4_gemm_dp4a.is_some() {
                let tot_grp = b_u * (cols / 32);
                vk.dispatch(
                    &vk.p_quant_act,
                    &[&batch_act, &batch_q, &batch_m],
                    &QuantActPush { total_groups: tot_grp, x_vec4_off: x_f32_off / 4, q_word_off: 0, meta_vec2_off: 0 },
                    (tot_grp + 7) / 8, 1, 1,
                )?;
                vk.barrier();
            }
            Ok(())
        };
        let dispatch_gemm = |slab: &VkBuf, rows: u32, mat: Q4MatLoc, x_f32_off: u32, y_f32_off: u32, y_row_stride: u32, b_u: u32, gy: u32| -> Result<(), String> {
            if b_u >= 8 {
                if let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled {
                    return vk.dispatch(
                        p_tiled,
                        &[slab, &batch_q, &batch_m, &batch_act],
                        &Q4GemmDp4aPush {
                            rows, cols: mat.cols,
                            qs_word_off: mat.qs_word_off, sc_word_off: mat.sc_word_off,
                            q_uvec4_off: 0, meta_vec2_off: 0,
                            y_f32_off, batch: b_u, y_row_stride,
                        },
                        ((rows + 31) / 32).min(65535), (b_u + 31) / 32, 1,
                    );
                }
            }
            if let Some(p_dp4a) = &vk.p_q4_gemm_dp4a {
                vk.dispatch(
                    p_dp4a,
                    &[slab, &batch_q, &batch_m, &batch_act],
                    &Q4GemmDp4aPush {
                        rows, cols: mat.cols,
                        qs_word_off: mat.qs_word_off, sc_word_off: mat.sc_word_off,
                        q_uvec4_off: 0, meta_vec2_off: 0,
                        y_f32_off, batch: b_u, y_row_stride,
                    },
                    ((rows + 3) / 4).min(65535), gy, 1,
                )
            } else {
                vk.dispatch(
                    &vk.p_q4_gemm,
                    &[slab, &batch_act, &batch_act],
                    &Q4GemmPush {
                        rows, cols: mat.cols,
                        qs_word_off: mat.qs_word_off, sc_word_off: mat.sc_word_off,
                        x_vec4_off: x_f32_off / 4, y_f32_off,
                        batch: b_u, y_row_stride,
                    },
                    ((rows + 3) / 4).min(65535), gy, 1,
                )
            }
        };

        let mut offset = 0usize;
        let res = (|| -> Result<(), String> {
            while offset < prefix.len() {
                let b = (prefix.len() - offset).min(bmax);
                let b_u = b as u32;
                let gy = (b_u + 3) / 4;
                let pos0 = self.pos;
                if pos0 + b >= self.max_ctx {
                    return Err("context length exceeded".into());
                }

                for t in 0..b {
                    let tid = prefix[offset + t] as usize;
                    let hs_sl = &mut h_batch[t * hs..(t + 1) * hs];
                    m.weights.lookup_row_f32("embed", tid, hs_sl)?;
                    for v in hs_sl.iter_mut() {
                        *v *= emb_scale;
                    }
                    if ple_dim > 0 {
                        m.weights.lookup_row_f32("ple", tid, &mut self.ple_tok)?;
                        let dst = &mut ple_batch[t * prod_ple..(t + 1) * prod_ple];
                        for i in 0..prod_ple {
                            dst[i] = self.ple_tok[i] * tok_scale;
                        }
                    }
                }
                unsafe {
                    ptr::copy_nonoverlapping(h_batch.as_ptr() as *const u8, batch_in.mapped, b * hs * 4);
                    if ple_dim > 0 {
                        let dst = batch_in.mapped.add(in_ple_f32 as usize * 4);
                        ptr::copy_nonoverlapping(ple_batch.as_ptr() as *const u8, dst, b * prod_ple * 4);
                    }
                }

                vk.begin_batch()?;
                vk.cmd_copy(&batch_in, 0, &batch_act, b_h as usize * 4, b * hs * 4);
                if ple_dim > 0 {
                    vk.cmd_copy(
                        &batch_in,
                        in_ple_f32 as usize * 4,
                        &batch_act,
                        b_ple_all as usize * 4,
                        b * prod_ple * 4,
                    );
                }
                vk.barrier_transfer();

                // Batched GPU PLE projection across all B tokens (first_shared producer layers only!)
                if let Some(mp) = &m.ple_model_proj {
                    let prod_ple_u = prod_ple as u32;
                    let tot_ple = b_u * prod_ple_u;
                    let mp_scale = (hs as f32).powf(-0.5);
                    quant_if_dp4a(b_h, mp.cols, b_u)?;
                    dispatch_gemm(&m.final_norm_slab, prod_ple_u, *mp, b_h, b_ple_tmp, prod_ple_u, b_u, gy)?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: tot_ple, a_off: b_ple_tmp, b_off: b_ple_tmp, d_off: b_ple_tmp, mode: 3, alpha: mp_scale },
                        (tot_ple + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.final_norm_slab, &batch_act],
                        &RmsNormPush {
                            group_size: ple_dim as u32,
                            x_off: b_ple_tmp,
                            w_off: m.ple_proj_norm_f32 | 0x8000_0000,
                            y_off: b_ple_tmp,
                            eps,
                        },
                        b_u * (first_shared as u32), 1, 1,
                    )?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush {
                            count: tot_ple,
                            a_off: b_ple_all,
                            b_off: b_ple_tmp,
                            d_off: b_ple_all,
                            mode: 2,
                            alpha: std::f32::consts::FRAC_1_SQRT_2,
                        },
                        (tot_ple + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                }

                for l in 0..first_shared {
                    let layer = &m.layers[l];
                    let slab = &m.slabs[layer.slab_idx];
                    let hd = cfg.layer_head_dim(l) as u32;
                    let n_heads = cfg.num_attention_heads as u32;
                    let n_kv = cfg.num_key_value_heads as u32;
                    let q_dim = n_heads * hd;
                    let kv_stride = n_kv * hd;
                    let tot_h = b_u * hs_u;
                    let inter_u = layer.gate.rows;
                    let tot_inter = b_u * inter_u;

                    // Pre-attention broadcast RMSNorm
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: b_h,
                            w_off: layer.in_norm_f32 | 0x8000_0000,
                            y_off: b_norm,
                            eps,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                    quant_if_dp4a(b_norm, hs_u, b_u)?;

                    // Batched 4x4 Q, K, V GEMMs (hardware DP4A when supported)
                    let km = layer.k.as_ref().unwrap();
                    let vm = layer.v.as_ref().unwrap();
                    dispatch_gemm(slab, layer.q.rows, layer.q, b_norm, b_q_in, q_dim, b_u, gy)?;
                    dispatch_gemm(slab, km.rows, *km, b_norm, b_k, kv_stride, b_u, gy)?;
                    dispatch_gemm(slab, vm.rows, *vm, b_norm, b_v, kv_stride, b_u, gy)?;
                    vk.barrier();

                    // Q/K norm + RoPE + V unit-norm -> Q8_G32 KV cache + GQA Attention
                    let (rope_angles, rope_theta) = if layer.is_sliding {
                        (hd / 2, cfg.rope_theta_sliding)
                    } else {
                        (((hd as f32) * cfg.partial_rotary_factor_full * 0.5).round() as u32, cfg.rope_theta_full)
                    };
                    let can_parallel_kv = !layer.is_sliding || (pos0 as u32 + b_u) <= layer.kv_cap;
                    if can_parallel_kv {
                        for t in 0..b_u {
                            let p_cur = pos0 as u32 + t;
                            let kv_slot = if layer.is_sliding { p_cur % layer.kv_cap } else { p_cur };
                            vk.dispatch(
                                &vk.p_qknorm_rope_q8,
                                &[&batch_act, slab, &batch_act, &self.kv_buf],
                                &QkNormRopeQ8Push {
                                    n_heads, n_kv, hd, rope_angles,
                                    rope_pair_stride: hd / 2, rope_denom: hd,
                                    q_in_off: b_q_in + t * q_dim,
                                    k_in_off: b_k + t * kv_stride,
                                    v_in_off: b_v + t * kv_stride,
                                    q_out_off: b_q + t * q_dim,
                                    gate_out_off: u32::MAX,
                                    q_norm_off: layer.q_norm_f32,
                                    k_norm_off: layer.k_norm_f32,
                                    kv_k_q8_off: layer.kv_k_q8,
                                    kv_k_sc_off: layer.kv_k_sc,
                                    kv_v_q8_off: layer.kv_v_q8,
                                    kv_v_sc_off: layer.kv_v_sc,
                                    kv_slot, kv_stride, pos: p_cur, rope_theta, eps, norm_v: 1,
                                },
                                n_heads + n_kv, 1, 1,
                            )?;
                        }
                        vk.barrier();
                        for t in 0..b_u {
                            let p_cur = pos0 as u32 + t;
                            let start_pos = if layer.is_sliding && (p_cur + 1) > layer.kv_cap {
                                (p_cur + 1) - layer.kv_cap
                            } else {
                                0
                            };
                            let seq_len = (p_cur + 1) - start_pos;
                            vk.dispatch(
                                &vk.p_attn_q8,
                                &[&batch_act, &self.kv_buf, &batch_act, &batch_act],
                                &AttnQ8Push {
                                    n_heads, n_kv, hd, kv_stride, kv_cap: layer.kv_cap,
                                    is_sliding: layer.is_sliding as u32, start_pos, seq_len,
                                    q_off: b_q + t * q_dim,
                                    k_q8_off: layer.kv_k_q8, k_sc_off: layer.kv_k_sc,
                                    v_q8_off: layer.kv_v_q8, v_sc_off: layer.kv_v_sc,
                                    gate_off: u32::MAX,
                                    out_off: b_attn + t * q_dim,
                                    scale: 1.0,
                                },
                                n_heads, 1, 1,
                            )?;
                        }
                        vk.barrier();
                    } else {
                        for t in 0..b_u {
                            let p_cur = pos0 as u32 + t;
                            let kv_slot = p_cur % layer.kv_cap;
                            vk.dispatch(
                                &vk.p_qknorm_rope_q8,
                                &[&batch_act, slab, &batch_act, &self.kv_buf],
                                &QkNormRopeQ8Push {
                                    n_heads, n_kv, hd, rope_angles,
                                    rope_pair_stride: hd / 2, rope_denom: hd,
                                    q_in_off: b_q_in + t * q_dim,
                                    k_in_off: b_k + t * kv_stride,
                                    v_in_off: b_v + t * kv_stride,
                                    q_out_off: b_q + t * q_dim,
                                    gate_out_off: u32::MAX,
                                    q_norm_off: layer.q_norm_f32,
                                    k_norm_off: layer.k_norm_f32,
                                    kv_k_q8_off: layer.kv_k_q8,
                                    kv_k_sc_off: layer.kv_k_sc,
                                    kv_v_q8_off: layer.kv_v_q8,
                                    kv_v_sc_off: layer.kv_v_sc,
                                    kv_slot, kv_stride, pos: p_cur, rope_theta, eps, norm_v: 1,
                                },
                                n_heads + n_kv, 1, 1,
                            )?;
                            vk.barrier();
                            let start_pos = if (p_cur + 1) > layer.kv_cap { (p_cur + 1) - layer.kv_cap } else { 0 };
                            let seq_len = (p_cur + 1) - start_pos;
                            vk.dispatch(
                                &vk.p_attn_q8,
                                &[&batch_act, &self.kv_buf, &batch_act, &batch_act],
                                &AttnQ8Push {
                                    n_heads, n_kv, hd, kv_stride, kv_cap: layer.kv_cap,
                                    is_sliding: 1, start_pos, seq_len,
                                    q_off: b_q + t * q_dim,
                                    k_q8_off: layer.kv_k_q8, k_sc_off: layer.kv_k_sc,
                                    v_q8_off: layer.kv_v_q8, v_sc_off: layer.kv_v_sc,
                                    gate_off: u32::MAX,
                                    out_off: b_attn + t * q_dim,
                                    scale: 1.0,
                                },
                                n_heads, 1, 1,
                            )?;
                            vk.barrier();
                        }
                    }

                    // Batched O proj -> post_attn_norm -> residual add
                    quant_if_dp4a(b_attn, layer.o.cols, b_u)?;
                    dispatch_gemm(slab, layer.o.rows, layer.o, b_attn, b_o, hs_u, b_u, gy)?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u, x_off: b_o,
                            w_off: layer.post_attn_norm_f32 | 0x8000_0000,
                            y_off: b_o_norm, eps,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: tot_h, a_off: b_h, b_off: b_o_norm, d_off: b_h, mode: 2, alpha: 1.0 },
                        (tot_h + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();

                    // Batched GeGLU MLP -> post_ffn_norm -> residual add
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u, x_off: b_h,
                            w_off: layer.pre_ffn_norm_f32 | 0x8000_0000,
                            y_off: b_norm, eps,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                    quant_if_dp4a(b_norm, hs_u, b_u)?;
                    dispatch_gemm(slab, layer.gate.rows, layer.gate, b_norm, b_gate, inter_u, b_u, gy)?;
                    dispatch_gemm(slab, layer.up.rows, layer.up, b_norm, b_up, inter_u, b_u, gy)?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: tot_inter, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 1, alpha: 1.0 },
                        (tot_inter + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                    quant_if_dp4a(b_act, inter_u, b_u)?;
                    dispatch_gemm(slab, layer.down.rows, layer.down, b_act, b_o, hs_u, b_u, gy)?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u, x_off: b_o,
                            w_off: layer.post_ffn_norm_f32 | 0x8000_0000,
                            y_off: b_o_norm, eps,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: tot_h, a_off: b_h, b_off: b_o_norm, d_off: b_h, mode: 2, alpha: 1.0 },
                        (tot_h + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();

                    // Batched PLE residual
                    if let (Some(pg), Some(pp)) = (&layer.ple_gate, &layer.ple_proj) {
                        let ple_u = ple_dim as u32;
                        let prod_ple_u = prod_ple as u32;
                        quant_if_dp4a(b_h, pg.cols, b_u)?;
                        dispatch_gemm(slab, pg.rows, *pg, b_h, b_ple_gate, ple_u, b_u, gy)?;
                        vk.barrier();
                        for t in 0..b_u {
                            vk.dispatch(
                                &vk.p_act_mul,
                                &[&batch_act, &batch_act, &batch_act],
                                &ActMulPush {
                                    count: ple_u,
                                    a_off: b_ple_gate + t * ple_u,
                                    b_off: b_ple_all + t * prod_ple_u + (l * ple_dim) as u32,
                                    d_off: b_ple_gate + t * ple_u,
                                    mode: 1, alpha: 1.0,
                                },
                                (ple_u + 63) / 64, 1, 1,
                            )?;
                        }
                        vk.barrier();
                        quant_if_dp4a(b_ple_gate, pp.cols, b_u)?;
                        dispatch_gemm(slab, pp.rows, *pp, b_ple_gate, b_o, hs_u, b_u, gy)?;
                        vk.barrier();
                        vk.dispatch(
                            &vk.p_rmsnorm,
                            &[&batch_act, slab, &batch_act],
                            &RmsNormPush {
                                group_size: hs_u, x_off: b_o,
                                w_off: layer.post_ple_norm_f32 | 0x8000_0000,
                                y_off: b_o_norm, eps,
                            },
                            b_u, 1, 1,
                        )?;
                        vk.barrier();
                        vk.dispatch(
                            &vk.p_act_mul,
                            &[&batch_act, &batch_act, &batch_act],
                            &ActMulPush { count: tot_h, a_off: b_h, b_off: b_o_norm, d_off: b_h, mode: 2, alpha: 1.0 },
                            (tot_h + 63) / 64, 1, 1,
                        )?;
                        vk.barrier();
                    }

                    // Layer scalar multiply
                    if (layer.scalar - 1.0).abs() > 1e-6 {
                        vk.dispatch(
                            &vk.p_act_mul,
                            &[&batch_act, &batch_act, &batch_act],
                            &ActMulPush { count: tot_h, a_off: b_h, b_off: b_h, d_off: b_h, mode: 3, alpha: layer.scalar },
                            (tot_h + 63) / 64, 1, 1,
                        )?;
                        vk.barrier();
                    }
                }

                vk.submit_and_wait()?;
                self.pos += b;
                offset += b;
            }
            Ok(())
        })();

        vk.free_buffer(batch_act);
        vk.free_buffer(batch_in);
        vk.free_buffer(batch_q);
        vk.free_buffer(batch_m);
        res?;

        // Run the final prompt token through all 42 layers + final_norm + lm_head
        self.forward_token(last_tok, true)
    }

    /// Returns whether speculative verification of `batch_len` tokens can roll back cleanly in O(1)
    /// without overwriting live sliding-window KV slots.
    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        let sw = self.model.cfg.sliding_window;
        self.pos + batch_len <= self.max_ctx && (sw == 0 || self.pos + batch_len <= sw)
    }

    /// Batched speculative verification for Gemma 4 (`2 <= tokens.len() <= 4`) in ONE Vulkan submission!
    /// Evaluates all 42 layers + GPU PLE + `final_norm` + row-chunked `lm_head` via FP32 4x4 `vk_q4_gemm`
    /// and returns exact logits for every token in the batch. Zero DeltaNet state means O(1) rollback!
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b < 2 || b > 4 {
            return Err("Gemma4 forward_verify_batch expects 2..=4 tokens".into());
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let m = Arc::clone(&self.model);
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size;
        let hs_u = hs as u32;
        let inter = cfg.max_intermediate_size();
        let eps = cfg.rms_norm_eps;
        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q = cfg.num_attention_heads * max_hd;
        let max_kv = cfg.num_key_value_heads * max_hd;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let total_ple = cfg.num_hidden_layers * ple_dim;
        let bmax = 4usize;
        let b_u = b as u32;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let b_h = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_norm = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_q_in = cur; cur = align16(cur + (bmax * max_q) as u32);
        let b_q = cur; cur = align16(cur + (bmax * max_q) as u32);
        let b_k = cur; cur = align16(cur + (bmax * max_kv) as u32);
        let b_v = cur; cur = align16(cur + (bmax * max_kv) as u32);
        let b_attn = cur; cur = align16(cur + (bmax * max_q) as u32);
        let b_o = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_o_norm = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_gate = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_up = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_act = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_ple_all = cur; cur = align16(cur + (bmax * total_ple).max(16) as u32);
        let b_ple_tmp = cur; cur = align16(cur + (bmax * total_ple).max(16) as u32);
        let b_ple_gate = cur; cur = align16(cur + (bmax * ple_dim).max(16) as u32);

        let in_ple_f32 = align16((bmax * hs) as u32);
        let logits_io_f32 = align16(in_ple_f32 + (bmax * total_ple).max(16) as u32);

        if self.verify_act_buf.is_none() {
            self.verify_act_buf = Some(vk.alloc_buffer(cur as usize * 4, false)?);
            let io_words = logits_io_f32 as usize + bmax * cfg.vocab_size;
            self.verify_io_buf = Some(vk.alloc_buffer(io_words * 4, true)?);
            let max_q_cols = hs.max(inter).max(max_q).max(ple_dim).max(32);
            self.verify_q_buf = Some(vk.alloc_buffer(bmax * max_q_cols, false)?);
            self.verify_m_buf = Some(vk.alloc_buffer(bmax * (max_q_cols / 32) * 8, false)?);
            self.verify_h_tmp = vec![0.0f32; bmax * hs];
            self.verify_ple_tmp = vec![0.0f32; bmax * total_ple];
        }
        let batch_act = self.verify_act_buf.as_ref().unwrap();
        let batch_io = self.verify_io_buf.as_ref().unwrap();
        let batch_q = self.verify_q_buf.as_ref().unwrap();
        let batch_m = self.verify_m_buf.as_ref().unwrap();

        let quant_if_dp4a = |x_f32_off: u32, cols: u32| -> Result<(), String> {
            if vk.p_q4_gemm_dp4a.is_some() {
                let tot_grp = b_u * (cols / 32);
                vk.dispatch(
                    &vk.p_quant_act,
                    &[batch_act, batch_q, batch_m],
                    &QuantActPush { total_groups: tot_grp, x_vec4_off: x_f32_off / 4, q_word_off: 0, meta_vec2_off: 0 },
                    (tot_grp + 7) / 8, 1, 1,
                )?;
                vk.barrier();
            }
            Ok(())
        };
        let dispatch_gemm = |slab: &VkBuf, rows: u32, mat: Q4MatLoc, x_f32_off: u32, out_buf: &VkBuf, y_f32_off: u32, y_row_stride: u32| -> Result<(), String> {
            if let Some(p_dp4a) = &vk.p_q4_gemm_dp4a {
                vk.dispatch(
                    p_dp4a,
                    &[slab, batch_q, batch_m, out_buf],
                    &Q4GemmDp4aPush {
                        rows, cols: mat.cols,
                        qs_word_off: mat.qs_word_off, sc_word_off: mat.sc_word_off,
                        q_uvec4_off: 0, meta_vec2_off: 0,
                        y_f32_off, batch: b_u, y_row_stride,
                    },
                    ((rows + 3) / 4).min(65535), 1, 1,
                )
            } else {
                vk.dispatch(
                    &vk.p_q4_gemm,
                    &[slab, batch_act, out_buf],
                    &Q4GemmPush {
                        rows, cols: mat.cols,
                        qs_word_off: mat.qs_word_off, sc_word_off: mat.sc_word_off,
                        x_vec4_off: x_f32_off / 4, y_f32_off,
                        batch: b_u, y_row_stride,
                    },
                    ((rows + 3) / 4).min(65535), 1, 1,
                )
            }
        };

        let emb_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
        for t in 0..b {
            let tid = tokens[t] as usize;
            let hs_sl = &mut self.verify_h_tmp[t * hs..(t + 1) * hs];
            m.weights.lookup_row_f32("embed", tid, hs_sl)?;
            for v in hs_sl.iter_mut() { *v *= emb_scale; }
            if ple_dim > 0 {
                let ps = &mut self.verify_ple_tmp[t * total_ple..(t + 1) * total_ple];
                m.weights.lookup_row_f32("ple", tid, ps)?;
                for v in ps.iter_mut() { *v *= tok_scale; }
            }
        }
        unsafe {
            ptr::copy_nonoverlapping(self.verify_h_tmp.as_ptr() as *const u8, batch_io.mapped, b * hs * 4);
            if ple_dim > 0 {
                let dst = batch_io.mapped.add(in_ple_f32 as usize * 4);
                ptr::copy_nonoverlapping(self.verify_ple_tmp.as_ptr() as *const u8, dst, b * total_ple * 4);
            }
        }

        vk.begin_batch()?;
        vk.cmd_copy(batch_io, 0, batch_act, b_h as usize * 4, b * hs * 4);
        if ple_dim > 0 {
            vk.cmd_copy(batch_io, in_ple_f32 as usize * 4, batch_act, b_ple_all as usize * 4, b * total_ple * 4);
        }
        vk.barrier_transfer();

        if let Some(mp) = &m.ple_model_proj {
            let total_ple_u = total_ple as u32;
            let tot_ple = b_u * total_ple_u;
            let mp_scale = (hs as f32).powf(-0.5);
            quant_if_dp4a(b_h, mp.cols)?;
            dispatch_gemm(&m.final_norm_slab, total_ple_u, *mp, b_h, batch_act, b_ple_tmp, total_ple_u)?;
            vk.barrier();
            vk.dispatch(
                &vk.p_act_mul, &[batch_act, batch_act, batch_act],
                &ActMulPush { count: tot_ple, a_off: b_ple_tmp, b_off: b_ple_tmp, d_off: b_ple_tmp, mode: 3, alpha: mp_scale },
                (tot_ple + 63) / 64, 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_rmsnorm, &[batch_act, &m.final_norm_slab, batch_act],
                &RmsNormPush { group_size: ple_dim as u32, x_off: b_ple_tmp, w_off: m.ple_proj_norm_f32 | 0x8000_0000, y_off: b_ple_tmp, eps },
                b_u * (cfg.num_hidden_layers as u32), 1, 1,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_act_mul, &[batch_act, batch_act, batch_act],
                &ActMulPush { count: tot_ple, a_off: b_ple_all, b_off: b_ple_tmp, d_off: b_ple_all, mode: 2, alpha: std::f32::consts::FRAC_1_SQRT_2 },
                (tot_ple + 63) / 64, 1, 1,
            )?;
            vk.barrier();
        }

        let tot_h = b_u * hs_u;
        for l in 0..cfg.num_hidden_layers {
            let layer = &m.layers[l];
            let slab = &m.slabs[layer.slab_idx];
            let hd = cfg.layer_head_dim(l) as u32;
            let inter_u = layer.gate.rows;
            let tot_inter = b_u * inter_u;
            let n_heads = cfg.num_attention_heads as u32;
            let n_kv = cfg.num_key_value_heads as u32;
            let q_dim = n_heads * hd;
            let kv_stride = n_kv * hd;

            vk.dispatch(&vk.p_rmsnorm, &[batch_act, slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_h, w_off: layer.in_norm_f32 | 0x8000_0000, y_off: b_norm, eps }, b_u, 1, 1)?;
            vk.barrier();
            quant_if_dp4a(b_norm, hs_u)?;

            dispatch_gemm(slab, layer.q.rows, layer.q, b_norm, batch_act, b_q_in, q_dim)?;
            if !layer.shared {
                let km = layer.k.as_ref().unwrap();
                let vm = layer.v.as_ref().unwrap();
                dispatch_gemm(slab, km.rows, *km, b_norm, batch_act, b_k, kv_stride)?;
                dispatch_gemm(slab, vm.rows, *vm, b_norm, batch_act, b_v, kv_stride)?;
            }
            vk.barrier();

            let (rope_angles, rope_theta) = if layer.is_sliding {
                (hd / 2, cfg.rope_theta_sliding)
            } else {
                (((hd as f32) * cfg.partial_rotary_factor_full * 0.5).round() as u32, cfg.rope_theta_full)
            };
            let wg_cnt = if layer.shared { n_heads } else { n_heads + n_kv };
            for t in 0..b_u {
                let p_cur = pos0 as u32 + t;
                let kv_slot = if layer.is_sliding { p_cur % layer.kv_cap } else { p_cur };
                vk.dispatch(
                    &vk.p_qknorm_rope_q8, &[batch_act, slab, batch_act, &self.kv_buf],
                    &QkNormRopeQ8Push {
                        n_heads, n_kv, hd, rope_angles, rope_pair_stride: hd / 2, rope_denom: hd,
                        q_in_off: b_q_in + t * q_dim, k_in_off: b_k + t * kv_stride, v_in_off: b_v + t * kv_stride,
                        q_out_off: b_q + t * q_dim, gate_out_off: u32::MAX,
                        q_norm_off: layer.q_norm_f32, k_norm_off: layer.k_norm_f32,
                        kv_k_q8_off: layer.kv_k_q8, kv_k_sc_off: layer.kv_k_sc,
                        kv_v_q8_off: layer.kv_v_q8, kv_v_sc_off: layer.kv_v_sc,
                        kv_slot, kv_stride, pos: p_cur, rope_theta, eps, norm_v: 1,
                    },
                    wg_cnt, 1, 1,
                )?;
            }
            vk.barrier();
            for t in 0..b_u {
                let p_cur = pos0 as u32 + t;
                let start_pos = if layer.is_sliding && (p_cur + 1) > layer.kv_cap { (p_cur + 1) - layer.kv_cap } else { 0 };
                let seq_len = (p_cur + 1) - start_pos;
                vk.dispatch(
                    &vk.p_attn_q8, &[batch_act, &self.kv_buf, batch_act, batch_act],
                    &AttnQ8Push {
                        n_heads, n_kv, hd, kv_stride, kv_cap: layer.kv_cap,
                        is_sliding: layer.is_sliding as u32, start_pos, seq_len,
                        q_off: b_q + t * q_dim, k_q8_off: layer.kv_k_q8, k_sc_off: layer.kv_k_sc,
                        v_q8_off: layer.kv_v_q8, v_sc_off: layer.kv_v_sc,
                        gate_off: u32::MAX, out_off: b_attn + t * q_dim, scale: 1.0,
                    },
                    n_heads, 1, 1,
                )?;
            }
            vk.barrier();

            quant_if_dp4a(b_attn, layer.o.cols)?;
            dispatch_gemm(slab, layer.o.rows, layer.o, b_attn, batch_act, b_o, hs_u)?;
            vk.barrier();
            vk.dispatch(&vk.p_rmsnorm, &[batch_act, slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_o, w_off: layer.post_attn_norm_f32 | 0x8000_0000, y_off: b_o_norm, eps }, b_u, 1, 1)?;
            vk.barrier();
            vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: tot_h, a_off: b_h, b_off: b_o_norm, d_off: b_h, mode: 2, alpha: 1.0 }, (tot_h + 63) / 64, 1, 1)?;
            vk.barrier();

            vk.dispatch(&vk.p_rmsnorm, &[batch_act, slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_h, w_off: layer.pre_ffn_norm_f32 | 0x8000_0000, y_off: b_norm, eps }, b_u, 1, 1)?;
            vk.barrier();
            quant_if_dp4a(b_norm, hs_u)?;
            dispatch_gemm(slab, layer.gate.rows, layer.gate, b_norm, batch_act, b_gate, inter_u)?;
            dispatch_gemm(slab, layer.up.rows, layer.up, b_norm, batch_act, b_up, inter_u)?;
            vk.barrier();
            vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: tot_inter, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 1, alpha: 1.0 }, (tot_inter + 63) / 64, 1, 1)?;
            vk.barrier();
            quant_if_dp4a(b_act, inter_u)?;
            dispatch_gemm(slab, layer.down.rows, layer.down, b_act, batch_act, b_o, hs_u)?;
            vk.barrier();
            vk.dispatch(&vk.p_rmsnorm, &[batch_act, slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_o, w_off: layer.post_ffn_norm_f32 | 0x8000_0000, y_off: b_o_norm, eps }, b_u, 1, 1)?;
            vk.barrier();
            vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: tot_h, a_off: b_h, b_off: b_o_norm, d_off: b_h, mode: 2, alpha: 1.0 }, (tot_h + 63) / 64, 1, 1)?;
            vk.barrier();

            if let (Some(pg), Some(pp)) = (&layer.ple_gate, &layer.ple_proj) {
                let ple_u = ple_dim as u32;
                let total_ple_u = total_ple as u32;
                quant_if_dp4a(b_h, pg.cols)?;
                dispatch_gemm(slab, pg.rows, *pg, b_h, batch_act, b_ple_gate, ple_u)?;
                vk.barrier();
                for t in 0..b_u {
                    vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: ple_u, a_off: b_ple_gate + t * ple_u, b_off: b_ple_all + t * total_ple_u + (l * ple_dim) as u32, d_off: b_ple_gate + t * ple_u, mode: 1, alpha: 1.0 }, (ple_u + 63) / 64, 1, 1)?;
                }
                vk.barrier();
                quant_if_dp4a(b_ple_gate, pp.cols)?;
                dispatch_gemm(slab, pp.rows, *pp, b_ple_gate, batch_act, b_o, hs_u)?;
                vk.barrier();
                vk.dispatch(&vk.p_rmsnorm, &[batch_act, slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_o, w_off: layer.post_ple_norm_f32 | 0x8000_0000, y_off: b_o_norm, eps }, b_u, 1, 1)?;
                vk.barrier();
                vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: tot_h, a_off: b_h, b_off: b_o_norm, d_off: b_h, mode: 2, alpha: 1.0 }, (tot_h + 63) / 64, 1, 1)?;
                vk.barrier();
            }
            if (layer.scalar - 1.0).abs() > 1e-6 {
                vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: tot_h, a_off: b_h, b_off: b_h, d_off: b_h, mode: 3, alpha: layer.scalar }, (tot_h + 63) / 64, 1, 1)?;
                vk.barrier();
            }
        }

        // Final norm + row-chunked batched lm_head across all b verified tokens
        vk.dispatch(&vk.p_rmsnorm, &[batch_act, &m.final_norm_slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_h, w_off: m.final_norm_f32 | 0x8000_0000, y_off: b_norm, eps }, b_u, 1, 1)?;
        vk.barrier();
        quant_if_dp4a(b_norm, hs_u)?;
        for chunk in &m.lm_chunks {
            dispatch_gemm(&chunk.slab, chunk.mat.rows, chunk.mat, b_norm, batch_io, logits_io_f32 + chunk.row_start, cfg.vocab_size as u32)?;
        }

        vk.submit_and_wait()?;
        self.pos += b;
        out_logits.resize_with(b, || vec![0.0f32; cfg.vocab_size]);
        for t in 0..b {
            out_logits[t].resize(cfg.vocab_size, 0.0);
            unsafe {
                let src = (batch_io.mapped as *const f32).add(logits_io_f32 as usize + t * cfg.vocab_size);
                ptr::copy_nonoverlapping(src, out_logits[t].as_mut_ptr(), cfg.vocab_size);
            }
            if cfg.final_logit_softcapping > 0.0 {
                let cap = cfg.final_logit_softcapping;
                let inv = 1.0 / cap;
                for v in &mut out_logits[t] {
                    *v = (*v * inv).tanh() * cap;
                }
            }
        }
        Ok(())
    }

    /// O(1) zero-copy rollback for Gemma 4 speculative verification!
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;
        Ok(())
    }
}

impl Drop for Gemma4VulkanSession {
    fn drop(&mut self) {
        let vk = &self.model.vk;
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
        let b1 = std::mem::replace(&mut self.kv_buf, z());
        let b2 = std::mem::replace(&mut self.act_buf, z());
        let b3 = std::mem::replace(&mut self.io_buf, z());
        if b1.buffer != 0 { vk.free_buffer(b1); }
        if b2.buffer != 0 { vk.free_buffer(b2); }
        if b3.buffer != 0 { vk.free_buffer(b3); }
        if let Some(b) = self.verify_act_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_io_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_q_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_m_buf.take() { vk.free_buffer(b); }
    }
}
