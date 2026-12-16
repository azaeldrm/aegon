//! 100%-GPU Vulkan Compute Gemma 4 (E4B / E2B) inference engine.
//! Executes all 42 layers (SWA + Full Attention, KV-sharing, PLE, GeGLU, layer_scalar) +
//! `final_norm` + `lm_head` in ONE Vulkan command buffer submission per token.

use std::ptr;
use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::quant::quantize_act_q8_g32;
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;
use aegon_cpu::kernels::{gemv_view_pool, rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::ops::{
    ActMulPush, AttnPush, LmHeadChunk, Q4GemvPush, Q4MatLoc, QkNormRopePush, RmsNormPush,
    SlabBuilder, build_lm_head_chunks,
};
use crate::vk::{VkBuf, VkContext};

const LAYERS_PER_SLAB: usize = 2; // Keep every slab < 110 MiB (strictly below Adreno/Mali 128 MiB maxStorageBufferRange)

struct VkGemma4Layer {
    slab_idx: usize,
    is_sliding: bool,
    shared: bool,
    kv_k_f32: u32,
    kv_v_f32: u32,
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
    lm_chunks: Vec<LmHeadChunk>,
    ple_proj_norm: Vec<f32>,
    kv_total_f32: usize,
    max_ctx: usize,
}

unsafe impl Send for Gemma4VulkanModel {}
unsafe impl Sync for Gemma4VulkanModel {}

impl Gemma4VulkanModel {
    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_gemma4_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let vk = Arc::new(VkContext::new()?);

        let ple_proj_norm = if cfg.hidden_size_per_layer_input > 0 {
            weights.read_f32_vec("ple_proj_norm")?
        } else {
            Vec::new()
        };

        // Compute KV cache offsets for producer layers (< first_kv_shared_layer)
        let first_shared = cfg.first_kv_shared_layer();
        let mut kv_f32 = 0usize;
        let mut prod_kv_offs = vec![(0u32, 0u32, 0u32); first_shared];
        for l in 0..first_shared {
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let hd = cfg.layer_head_dim(l);
            let kv_dim = cfg.num_key_value_heads * hd;
            let cap = if is_sliding { cfg.sliding_window.min(max_ctx) } else { max_ctx };
            let k_off = kv_f32 as u32;
            kv_f32 += cap * kv_dim;
            let v_off = kv_f32 as u32;
            kv_f32 += cap * kv_dim;
            prod_kv_offs[l] = (k_off, v_off, cap as u32);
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
                let (kv_k_f32, kv_v_f32, kv_cap) = prod_kv_offs[prod];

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
                    kv_k_f32,
                    kv_v_f32,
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
            lm_chunks,
            ple_proj_norm,
            kv_total_f32: kv_f32,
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
    pool: CpuPool,
    kv_buf: VkBuf,
    act_buf: VkBuf,
    io_buf: VkBuf, // [h_in(hs), ple_all(layers*ple_dim), logits(vocab)]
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
    off_ple_gate: u32,
    io_ple_f32: u32,
    io_logits_f32: u32,
    h_tmp: Vec<f32>,
    ple_tok: Vec<f32>,
    ple_all: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    pub logits: Vec<f32>,
}

unsafe impl Send for Gemma4VulkanSession {}

impl Gemma4VulkanSession {
    pub fn new(model: Arc<Gemma4VulkanModel>, max_ctx: usize, num_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q = cfg.num_attention_heads * max_hd;
        let max_kv = cfg.num_key_value_heads * max_hd;
        let ple_total = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let kv_buf = model.vk.alloc_buffer(model.kv_total_f32 * 4, false)?;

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
        let off_ple_gate = cur; cur = align16(cur + cfg.hidden_size_per_layer_input.max(16) as u32);

        let act_buf = model.vk.alloc_buffer(cur as usize * 4, false)?;

        let io_ple_f32 = align16(hs as u32);
        let io_logits_f32 = align16(io_ple_f32 + ple_total.max(16) as u32);
        let io_buf = model.vk.alloc_buffer((io_logits_f32 as usize + cfg.vocab_size) * 4, true)?;

        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(4)
        } else {
            num_threads
        };

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            pool: CpuPool::new(n_thr),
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
            off_ple_gate,
            io_ple_f32,
            io_logits_f32,
            h_tmp: vec![0.0f32; hs],
            ple_tok: vec![0.0f32; ple_total],
            ple_all: vec![0.0f32; ple_total],
            act_q: vec![0i8; hs],
            act_sc: vec![0.0f32; hs / 32],
            act_sum: vec![0i32; hs / 32],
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
        let inter_u = cfg.intermediate_size as u32;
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

        if ple_dim > 0 {
            m.weights.lookup_row_f32("ple", token_id as usize, &mut self.ple_tok)?;
            let tok_scale = (ple_dim as f32).sqrt();
            for v in &mut self.ple_tok {
                *v *= tok_scale;
            }
            quantize_act_q8_g32(&self.h_tmp, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
            let ple_mp = m.weights.matrix("ple_model_proj")?;
            gemv_view_pool(
                &self.pool, ple_mp, &self.h_tmp,
                &self.act_q, &self.act_sc, &self.act_sum,
                &mut self.ple_all,
            );
            let mp_scale = (hs as f32).powf(-0.5);
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let mut tmp_norm = vec![0.0f32; ple_dim];
            for l in 0..cfg.num_hidden_layers {
                let sl = &mut self.ple_all[l * ple_dim..(l + 1) * ple_dim];
                for v in sl.iter_mut() {
                    *v *= mp_scale;
                }
                rmsnorm(sl, &m.ple_proj_norm, eps, &mut tmp_norm);
                let ts = &self.ple_tok[l * ple_dim..(l + 1) * ple_dim];
                for i in 0..ple_dim {
                    sl[i] = (tmp_norm[i] + ts[i]) * inv_sqrt2;
                }
            }
            unsafe {
                let dst = self.io_buf.mapped.add(self.io_ple_f32 as usize * 4);
                ptr::copy_nonoverlapping(self.ple_all.as_ptr() as *const u8, dst, self.ple_all.len() * 4);
            }
        }

        // 2. Record entire Gemma 4 forward pass into ONE single Vulkan command buffer!
        vk.begin_batch()?;
        vk.cmd_copy(&self.io_buf, 0, &self.act_buf, self.off_h as usize * 4, hs * 4);
        if ple_dim > 0 {
            vk.cmd_copy(
                &self.io_buf,
                self.io_ple_f32 as usize * 4,
                &self.act_buf,
                self.off_ple_all as usize * 4,
                self.ple_all.len() * 4,
            );
        }
        vk.barrier();

        let max_layers = if compute_logits {
            cfg.num_hidden_layers
        } else {
            cfg.first_kv_shared_layer()
        };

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
                &vk.p_qknorm_rope,
                &[&self.act_buf, slab, &self.act_buf, &self.kv_buf],
                &QkNormRopePush {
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
                    kv_k_off: layer.kv_k_f32,
                    kv_v_off: layer.kv_v_f32,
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

            // GQA Attention (Gemma 4 scale = 1.0!)
            let start_pos = if layer.is_sliding && (pos as u32 + 1) > layer.kv_cap {
                (pos as u32 + 1) - layer.kv_cap
            } else {
                0
            };
            let seq_len = (pos as u32 + 1) - start_pos;
            vk.dispatch(
                &vk.p_attn,
                &[&self.act_buf, &self.kv_buf, &self.kv_buf, &self.act_buf, &self.act_buf],
                &AttnPush {
                    n_heads,
                    n_kv,
                    hd,
                    kv_stride,
                    kv_cap: layer.kv_cap,
                    is_sliding: layer.is_sliding as u32,
                    start_pos,
                    seq_len,
                    q_off: self.off_q,
                    k_off: layer.kv_k_f32,
                    v_off: layer.kv_v_f32,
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
    }
}
