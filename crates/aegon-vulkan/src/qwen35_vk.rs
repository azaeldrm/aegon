//! 100%-GPU Vulkan Compute Qwen3.5 (2B / 4B) inference engine.
//! Executes all 24/32 hybrid layers (3:1 Gated DeltaNet + Full GQA) + `final_norm` + `lm_head`
//! in ONE single Vulkan command buffer submission per token (zero per-op CPU-GPU sync stalls!).

use std::ptr;
use std::sync::Arc;

use aegon_core::config::Qwen35Config;
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;

use crate::ops::{
    ActMulPush, AttnPush, ConvSiluPush, DeltaNetPush, F32GemvPush, LmHeadChunk, Q4GemmPush,
    Q4GemvPush, Q4MatLoc, QkNormRopePush, RmsNormPush, SlabBuilder, build_lm_head_chunks,
};
use crate::vk::{VkBuf, VkContext};

const PREFILL_BATCH: usize = 16;

enum VkLayerSpec {
    DeltaNet {
        qkv: Q4MatLoc,
        gate: Q4MatLoc,
        ssm_out: Q4MatLoc,
        ssm_alpha_vec4: u32,
        ssm_beta_vec4: u32,
        ssm_conv1d_f32: u32,
        ssm_a_f32: u32,
        ssm_dt_bias_f32: u32,
        ssm_norm_f32: u32,
        state_conv_f32: u32,
        state_s_f32: u32,
    },
    FullAttn {
        q: Q4MatLoc,
        k: Q4MatLoc,
        v: Q4MatLoc,
        o: Q4MatLoc,
        q_norm_f32: u32,
        k_norm_f32: u32,
        kv_buf_idx: usize,
        kv_k_f32: u32,
        kv_v_f32: u32,
    },
}

struct VkQwen35Layer {
    slab_idx: usize,
    attn_norm_f32: u32,
    post_attn_norm_f32: u32,
    spec: VkLayerSpec,
    ffn_gate: Q4MatLoc,
    ffn_up: Q4MatLoc,
    ffn_down: Q4MatLoc,
}

pub struct Qwen35VulkanModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    pub vk: Arc<VkContext>,
    slabs: Vec<VkBuf>,
    layers: Vec<VkQwen35Layer>,
    final_norm_slab: VkBuf,
    final_norm_f32: u32,
    lm_chunks: Vec<LmHeadChunk>,
    state_total_f32: usize, // DeltaNet state only (kept <= 60 MiB)
    num_kv_bufs: usize,     // One <= 16 MiB KV buffer per FullAttn layer
    kv_buf_f32: usize,      // 2 * max_ctx * kv_dim per FullAttn layer
    max_ctx: usize,
}

unsafe impl Send for Qwen35VulkanModel {}
unsafe impl Sync for Qwen35VulkanModel {}

impl Qwen35VulkanModel {
    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_qwen35_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let vk = Arc::new(VkContext::new()?);

        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        // Compute persistent GPU state buffer layout:
        // - DeltaNet layers share `state_buf` (<= 55 MiB even on 4B)
        // - Each FullAttn layer gets its own <= 16 MiB KV buffer so EVERY SSBO stays < 128 MiB!
        let mut st_f32 = 0usize;
        let mut num_kv_bufs = 0usize;
        let kv_buf_f32 = 2 * max_ctx * kv_dim;
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(l) {
                let idx = num_kv_bufs;
                num_kv_bufs += 1;
                layer_state_offs.push((idx, 0u32, (max_ctx * kv_dim) as u32));
            } else {
                let conv_off = st_f32 as u32;
                st_f32 += (cfg.ssm_conv_kernel - 1) * qkv_dim;
                let s_off = st_f32 as u32;
                st_f32 += cfg.ssm_num_v_heads * d_k * d_v;
                layer_state_offs.push((0, conv_off, s_off));
            }
        }

        // Pack layers into DEVICE_LOCAL Vulkan slabs strictly <= 100 MiB (< 128 MiB Adreno/Mali SSBO limit)
        let layers_per_slab = if cfg.hidden_size >= 2560 { 1 } else { 2 };
        let mut slabs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + layers_per_slab).min(cfg.num_hidden_layers);
            let slab_idx = slabs.len();
            let mut sb = SlabBuilder::new();
            for l in start..end {
                let p = format!("blk.{l}");
                let attn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.attn_norm.weight"))?;
                let post_attn_norm_f32 =
                    sb.push_f32_vec(&weights, &format!("{p}.post_attention_norm.weight"))?;
                let spec = if cfg.is_full_attention(l) {
                    let (kv_buf_idx, kv_k_f32, kv_v_f32) = layer_state_offs[l];
                    VkLayerSpec::FullAttn {
                        q: sb.push_q4_matrix(&weights, &format!("{p}.attn_q.weight"))?,
                        k: sb.push_q4_matrix(&weights, &format!("{p}.attn_k.weight"))?,
                        v: sb.push_q4_matrix(&weights, &format!("{p}.attn_v.weight"))?,
                        o: sb.push_q4_matrix(&weights, &format!("{p}.attn_output.weight"))?,
                        q_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_q_norm.weight"))?,
                        k_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_k_norm.weight"))?,
                        kv_buf_idx,
                        kv_k_f32,
                        kv_v_f32,
                    }
                } else {
                    let (_, state_conv_f32, state_s_f32) = layer_state_offs[l];
                    let alpha_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_alpha.weight"))?;
                    let beta_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_beta.weight"))?;
                    VkLayerSpec::DeltaNet {
                        qkv: sb.push_q4_matrix(&weights, &format!("{p}.attn_qkv.weight"))?,
                        gate: sb.push_q4_matrix(&weights, &format!("{p}.attn_gate.weight"))?,
                        ssm_out: sb.push_q4_matrix(&weights, &format!("{p}.ssm_out.weight"))?,
                        ssm_alpha_vec4: alpha_f32 / 4,
                        ssm_beta_vec4: beta_f32 / 4,
                        ssm_conv1d_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_conv1d.weight"))?,
                        ssm_a_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_a"))?,
                        ssm_dt_bias_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_dt.bias"))?,
                        ssm_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_norm.weight"))?,
                        state_conv_f32,
                        state_s_f32,
                    }
                };
                let ffn_gate = sb.push_q4_matrix(&weights, &format!("{p}.ffn_gate.weight"))?;
                let ffn_up = sb.push_q4_matrix(&weights, &format!("{p}.ffn_up.weight"))?;
                let ffn_down = sb.push_q4_matrix(&weights, &format!("{p}.ffn_down.weight"))?;
                layers.push(VkQwen35Layer {
                    slab_idx,
                    attn_norm_f32,
                    post_attn_norm_f32,
                    spec,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                });
            }
            slabs.push(sb.upload(&vk)?);
            start = end;
        }

        // Pack final_norm + row-chunked lm_head (each chunk <= 112 MiB < 128 MiB Adreno/Mali SSBO limit)
        let mut norm_sb = SlabBuilder::new();
        let final_norm_f32 = norm_sb.push_f32_vec(&weights, "output_norm.weight")?;
        let final_norm_slab = norm_sb.upload(&vk)?;
        let lm_name = if cfg.tie_word_embeddings {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let lm_chunks = build_lm_head_chunks(&vk, &weights, lm_name)?;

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
            state_total_f32: st_f32.max(64),
            num_kv_bufs,
            kv_buf_f32,
            max_ctx,
        })
    }
}

impl Drop for Qwen35VulkanModel {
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

pub struct Qwen35VulkanSession {
    pub model: Arc<Qwen35VulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    state_buf: VkBuf,
    kv_bufs: Vec<VkBuf>,
    act_buf: VkBuf,
    io_buf: VkBuf, // host-visible: [h_in(hs), logits(vocab)]
    // f32 offsets inside act_buf (all 16-float aligned for vec4 access!)
    off_h: u32,
    off_norm: u32,
    off_qkv: u32,
    off_conv: u32,
    off_z: u32,
    off_alpha: u32,
    off_beta: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_o: u32,
    off_mlp_gate: u32,
    off_mlp_up: u32,
    off_mlp_act: u32,
    // Lazily allocated speculative verify buffers (bmax = 4) for zero-alloc, zero-replay rollback
    verify_act_buf: Option<VkBuf>,
    verify_io_buf: Option<VkBuf>,
    verify_snap_buf: Option<VkBuf>,
    verify_snap_stride: usize,
    verify_h_tmp: Vec<f32>,
    h_tmp: Vec<f32>,
    pub logits: Vec<f32>,
}

unsafe impl Send for Qwen35VulkanSession {}

impl Qwen35VulkanSession {
    pub fn new(model: Arc<Qwen35VulkanModel>, max_ctx: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qkv_dim = cfg.ssm_qkv_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let state_bytes = model.state_total_f32 * 4;
        let state_buf = model.vk.alloc_buffer(state_bytes, true)?;
        unsafe { ptr::write_bytes(state_buf.mapped, 0, state_bytes) };
        let kv_bytes = model.kv_buf_f32 * 4;
        let mut kv_bufs = Vec::with_capacity(model.num_kv_bufs);
        for _ in 0..model.num_kv_bufs {
            let kb = model.vk.alloc_buffer(kv_bytes.max(256), true)?;
            unsafe { ptr::write_bytes(kb.mapped, 0, kv_bytes) };
            kv_bufs.push(kb);
        }

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h = cur; cur = align16(cur + hs as u32);
        let off_norm = cur; cur = align16(cur + hs as u32);
        let off_qkv = cur; cur = align16(cur + qkv_dim.max(q_dim * 2) as u32);
        let off_conv = cur; cur = align16(cur + qkv_dim.max(q_dim) as u32);
        let off_z = cur; cur = align16(cur + cfg.ssm_inner_size.max(q_dim) as u32);
        let off_alpha = cur; cur = align16(cur + cfg.ssm_num_v_heads as u32);
        let off_beta = cur; cur = align16(cur + cfg.ssm_num_v_heads as u32);
        let off_k = cur; cur = align16(cur + kv_dim as u32);
        let off_v = cur; cur = align16(cur + kv_dim as u32);
        let off_attn_out = cur; cur = align16(cur + q_dim.max(cfg.ssm_inner_size) as u32);
        let off_o = cur; cur = align16(cur + hs as u32);
        let off_mlp_gate = cur; cur = align16(cur + inter as u32);
        let off_mlp_up = cur; cur = align16(cur + inter as u32);
        let off_mlp_act = cur; cur = align16(cur + inter as u32);

        let act_buf = model.vk.alloc_buffer(cur as usize * 4, false)?;
        let io_f32 = align16(hs as u32) as usize + cfg.vocab_size;
        let io_buf = model.vk.alloc_buffer(io_f32 * 4, true)?;

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            state_buf,
            kv_bufs,
            act_buf,
            io_buf,
            off_h,
            off_norm,
            off_qkv,
            off_conv,
            off_z,
            off_alpha,
            off_beta,
            off_k,
            off_v,
            off_attn_out,
            off_o,
            off_mlp_gate,
            off_mlp_up,
            off_mlp_act,
            verify_act_buf: None,
            verify_io_buf: None,
            verify_snap_buf: None,
            verify_snap_stride: 0,
            verify_h_tmp: Vec::new(),
            h_tmp: vec![0.0f32; hs],
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        unsafe { ptr::write_bytes(self.state_buf.mapped, 0, self.model.state_total_f32 * 4) };
        let kv_bytes = self.model.kv_buf_f32 * 4;
        for kb in &self.kv_bufs {
            unsafe { ptr::write_bytes(kb.mapped, 0, kv_bytes) };
        }
    }

    /// Batched multi-token speculative verification (`tokens.len() = M in 2..=4`):
    /// Evaluates `[t_0, d_0, ..., d_{M-2}]` in ONE `vk_q4_gemm` 4-token register tile, returning ALL `M`
    /// logit vectors! Captures per-step DeltaNet snapshots (`t = 0..M-2`) inside the same command buffer
    /// so `commit_verify(keep)` restores state in < 1 ms with ZERO layer replay even on full rejection!
    pub fn forward_verify_batch(&mut self, tokens: &[u32], out_logits: &mut Vec<Vec<f32>>) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > 4 {
            return Err("forward_verify_batch expects 1..=4 tokens".into());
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
        let inter = cfg.intermediate_size;
        let inter_u = inter as u32;
        let qkv_dim = cfg.ssm_qkv_dim();
        let qkv_u = qkv_dim as u32;
        let inner = cfg.ssm_inner_size;
        let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let q_u = q_dim as u32;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_u = kv_dim as u32;
        let eps = cfg.rms_norm_eps;
        let b_u = b as u32;

        const VMAX: usize = 4;
        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let b_h = cur; cur = align16(cur + (VMAX * hs) as u32);
        let b_norm = cur; cur = align16(cur + (VMAX * hs) as u32);
        let b_qkv = cur; cur = align16(cur + (VMAX * qkv_dim.max(q_dim * 2)) as u32);
        let b_conv = cur; cur = align16(cur + (VMAX * qkv_dim.max(q_dim)) as u32);
        let b_z = cur; cur = align16(cur + (VMAX * inner.max(q_dim)) as u32);
        let b_alpha = cur; cur = align16(cur + (VMAX * cfg.ssm_num_v_heads) as u32);
        let b_beta = cur; cur = align16(cur + (VMAX * cfg.ssm_num_v_heads) as u32);
        let b_k = cur; cur = align16(cur + (VMAX * kv_dim) as u32);
        let b_v = cur; cur = align16(cur + (VMAX * kv_dim) as u32);
        let b_attn = cur; cur = align16(cur + (VMAX * q_dim.max(inner)) as u32);
        let b_o = cur; cur = align16(cur + (VMAX * hs) as u32);
        let b_gate = cur; cur = align16(cur + (VMAX * inter) as u32);
        let b_up = cur; cur = align16(cur + (VMAX * inter) as u32);
        let b_act = cur; cur = align16(cur + (VMAX * inter) as u32);

        let logits_io_f32 = align16((VMAX * hs) as u32);
        let c_bytes = (cfg.ssm_conv_kernel - 1) * qkv_dim * 4;
        let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let dn_layers = m.layers.iter().filter(|l| matches!(l.spec, VkLayerSpec::DeltaNet { .. })).count();
        let snap_stride = dn_layers * (c_bytes + s_bytes);

        if self.verify_act_buf.is_none() {
            self.verify_act_buf = Some(vk.alloc_buffer(cur as usize * 4, false)?);
            self.verify_io_buf = Some(vk.alloc_buffer((logits_io_f32 as usize + VMAX * cfg.vocab_size) * 4, true)?);
            if snap_stride > 0 {
                // 3 snapshot slots (after t = 0, 1, 2) for instant zero-replay rollback
                self.verify_snap_buf = Some(vk.alloc_buffer(snap_stride * (VMAX - 1), true)?);
                self.verify_snap_stride = snap_stride;
            }
            self.verify_h_tmp.resize(VMAX * hs, 0.0);
        }

        let batch_act = self.verify_act_buf.as_ref().unwrap();
        let batch_io = self.verify_io_buf.as_ref().unwrap();
        let snap_buf = self.verify_snap_buf.as_ref();

        for t in 0..b {
            m.weights.lookup_row_f32(
                "token_embd.weight",
                tokens[t] as usize,
                &mut self.verify_h_tmp[t * hs..(t + 1) * hs],
            )?;
        }
        unsafe {
            ptr::copy_nonoverlapping(self.verify_h_tmp.as_ptr() as *const u8, batch_io.mapped, b * hs * 4);
        }

        vk.begin_batch()?;
        vk.cmd_copy(batch_io, 0, batch_act, b_h as usize * 4, b * hs * 4);
        vk.barrier_transfer();

        let mut dn_idx = 0usize;
        for layer in &m.layers {
            let slab = &m.slabs[layer.slab_idx];
            for t in 0..b_u {
                vk.dispatch(
                    &vk.p_rmsnorm, &[batch_act, slab, batch_act],
                    &RmsNormPush { group_size: hs_u, x_off: b_h + t * hs_u, w_off: layer.attn_norm_f32, y_off: b_norm + t * hs_u, eps },
                    1, 1, 1,
                )?;
            }
            vk.barrier();

            match &layer.spec {
                VkLayerSpec::DeltaNet {
                    qkv, gate, ssm_out,
                    ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                    state_conv_f32, state_s_f32,
                } => {
                    vk.dispatch(
                        &vk.p_q4_gemm, &[slab, batch_act, batch_act],
                        &Q4GemmPush { rows: qkv.rows, cols: qkv.cols, qs_word_off: qkv.qs_word_off, sc_word_off: qkv.sc_word_off, x_vec4_off: b_norm / 4, y_f32_off: b_qkv, batch: b_u, y_row_stride: qkv.rows },
                        qkv.rows, 1, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_q4_gemm, &[slab, batch_act, batch_act],
                        &Q4GemmPush { rows: gate.rows, cols: gate.cols, qs_word_off: gate.qs_word_off, sc_word_off: gate.sc_word_off, x_vec4_off: b_norm / 4, y_f32_off: b_z, batch: b_u, y_row_stride: gate.rows },
                        gate.rows, 1, 1,
                    )?;
                    for t in 0..b_u {
                        vk.dispatch(&vk.p_f32_gemv, &[slab, batch_act, batch_act], &F32GemvPush { rows: n_vh, cols: hs_u, w_vec4_off: *ssm_alpha_vec4, x_vec4_off: (b_norm + t * hs_u) / 4, y_f32_off: b_alpha + t * n_vh }, n_vh, 1, 1)?;
                        vk.dispatch(&vk.p_f32_gemv, &[slab, batch_act, batch_act], &F32GemvPush { rows: n_vh, cols: hs_u, w_vec4_off: *ssm_beta_vec4, x_vec4_off: (b_norm + t * hs_u) / 4, y_f32_off: b_beta + t * n_vh }, n_vh, 1, 1)?;
                    }
                    vk.barrier();

                    let layer_snap_off = dn_idx * (c_bytes + s_bytes);
                    for t in 0..b_u {
                        vk.dispatch(&vk.p_conv_silu, &[batch_act, slab, &self.state_buf, batch_act], &ConvSiluPush { qkv_dim: qkv_u, in_off: b_qkv + t * qkv_u, w_off: *ssm_conv1d_f32, hist_off: *state_conv_f32, out_off: b_conv + t * qkv_u }, (qkv_u + 63) / 64, 1, 1)?;
                        vk.barrier();
                        vk.dispatch(&vk.p_deltanet, &[batch_act, slab, &self.state_buf, batch_act], &DeltaNetPush { n_kh: cfg.ssm_num_k_heads as u32, n_vh, d_k: cfg.ssm_state_size as u32, d_v: cfg.ssm_v_head_dim() as u32, q_off: b_conv + t * qkv_u, k_off: b_conv + t * qkv_u + qk_u, v_off: b_conv + t * qkv_u + 2 * qk_u, z_off: b_z + t * (inner as u32), alpha_off: b_alpha + t * n_vh, beta_off: b_beta + t * n_vh, ssm_a_off: *ssm_a_f32, dt_bias_off: *ssm_dt_bias_f32, ssm_norm_off: *ssm_norm_f32, state_s_off: *state_s_f32, y_off: b_attn + t * (inner as u32), use_sigmoid_gate: 0, eps }, n_vh, 1, 1)?;
                        // Snapshot post-step DeltaNet state for t = 0..b-2 so any partial rejection needs ZERO replay!
                        if (t as usize) + 1 < b {
                            if let Some(sb) = snap_buf {
                                vk.barrier_transfer();
                                let slot_base = (t as usize) * self.verify_snap_stride + layer_snap_off;
                                vk.cmd_copy(&self.state_buf, *state_conv_f32 as usize * 4, sb, slot_base, c_bytes);
                                vk.cmd_copy(&self.state_buf, *state_s_f32 as usize * 4, sb, slot_base + c_bytes, s_bytes);
                                vk.barrier_transfer();
                            } else {
                                vk.barrier();
                            }
                        } else {
                            vk.barrier();
                        }
                    }
                    dn_idx += 1;

                    vk.dispatch(
                        &vk.p_q4_gemm, &[slab, batch_act, batch_act],
                        &Q4GemmPush { rows: ssm_out.rows, cols: ssm_out.cols, qs_word_off: ssm_out.qs_word_off, sc_word_off: ssm_out.sc_word_off, x_vec4_off: b_attn / 4, y_f32_off: b_o, batch: b_u, y_row_stride: ssm_out.rows },
                        ssm_out.rows, 1, 1,
                    )?;
                    vk.barrier();
                }
                VkLayerSpec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_f32, kv_v_f32 } => {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    vk.dispatch(&vk.p_q4_gemm, &[slab, batch_act, batch_act], &Q4GemmPush { rows: q.rows, cols: q.cols, qs_word_off: q.qs_word_off, sc_word_off: q.sc_word_off, x_vec4_off: b_norm / 4, y_f32_off: b_qkv, batch: b_u, y_row_stride: q.rows }, q.rows, 1, 1)?;
                    vk.dispatch(&vk.p_q4_gemm, &[slab, batch_act, batch_act], &Q4GemmPush { rows: k.rows, cols: k.cols, qs_word_off: k.qs_word_off, sc_word_off: k.sc_word_off, x_vec4_off: b_norm / 4, y_f32_off: b_k, batch: b_u, y_row_stride: k.rows }, k.rows, 1, 1)?;
                    vk.dispatch(&vk.p_q4_gemm, &[slab, batch_act, batch_act], &Q4GemmPush { rows: v.rows, cols: v.cols, qs_word_off: v.qs_word_off, sc_word_off: v.sc_word_off, x_vec4_off: b_norm / 4, y_f32_off: b_v, batch: b_u, y_row_stride: v.rows }, v.rows, 1, 1)?;
                    vk.barrier();
                    for t in 0..b_u {
                        let p_cur = pos0 as u32 + t;
                        vk.dispatch(&vk.p_qknorm_rope, &[batch_act, slab, batch_act, kvb], &QkNormRopePush { n_heads: cfg.num_attention_heads as u32, n_kv: cfg.num_key_value_heads as u32, hd: cfg.head_dim as u32, rope_angles: (cfg.rotary_dim / 2) as u32, rope_pair_stride: (cfg.rotary_dim / 2) as u32, rope_denom: cfg.rotary_dim as u32, q_in_off: b_qkv + t * q.rows, k_in_off: b_k + t * kv_u, v_in_off: b_v + t * kv_u, q_out_off: b_conv + t * q_u, gate_out_off: b_z + t * q_u, q_norm_off: *q_norm_f32, k_norm_off: *k_norm_f32, kv_k_off: *kv_k_f32, kv_v_off: *kv_v_f32, kv_slot: p_cur, kv_stride: kv_u, pos: p_cur, rope_theta: cfg.rope_theta, eps, norm_v: 0 }, (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1, 1)?;
                    }
                    vk.barrier();
                    for t in 0..b_u {
                        let p_cur = pos0 as u32 + t;
                        vk.dispatch(&vk.p_attn, &[batch_act, kvb, kvb, batch_act, batch_act], &AttnPush { n_heads: cfg.num_attention_heads as u32, n_kv: cfg.num_key_value_heads as u32, hd: cfg.head_dim as u32, kv_stride: kv_u, kv_cap: self.max_ctx as u32, is_sliding: 0, start_pos: 0, seq_len: p_cur + 1, q_off: b_conv + t * q_u, k_off: *kv_k_f32, v_off: *kv_v_f32, gate_off: b_z + t * q_u, out_off: b_attn + t * q_u, scale: 1.0 / (cfg.head_dim as f32).sqrt() }, cfg.num_attention_heads as u32, 1, 1)?;
                    }
                    vk.barrier();
                    vk.dispatch(&vk.p_q4_gemm, &[slab, batch_act, batch_act], &Q4GemmPush { rows: o.rows, cols: o.cols, qs_word_off: o.qs_word_off, sc_word_off: o.sc_word_off, x_vec4_off: b_attn / 4, y_f32_off: b_o, batch: b_u, y_row_stride: o.rows }, o.rows, 1, 1)?;
                    vk.barrier();
                }
            }

            vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: b_u * hs_u, a_off: b_h, b_off: b_o, d_off: b_h, mode: 2, alpha: 1.0 }, (b_u * hs_u + 63) / 64, 1, 1)?;
            vk.barrier();
            for t in 0..b_u {
                vk.dispatch(&vk.p_rmsnorm, &[batch_act, slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_h + t * hs_u, w_off: layer.post_attn_norm_f32, y_off: b_norm + t * hs_u, eps }, 1, 1, 1)?;
            }
            vk.barrier();
            vk.dispatch(&vk.p_q4_gemm, &[slab, batch_act, batch_act], &Q4GemmPush { rows: layer.ffn_gate.rows, cols: layer.ffn_gate.cols, qs_word_off: layer.ffn_gate.qs_word_off, sc_word_off: layer.ffn_gate.sc_word_off, x_vec4_off: b_norm / 4, y_f32_off: b_gate, batch: b_u, y_row_stride: layer.ffn_gate.rows }, layer.ffn_gate.rows, 1, 1)?;
            vk.dispatch(&vk.p_q4_gemm, &[slab, batch_act, batch_act], &Q4GemmPush { rows: layer.ffn_up.rows, cols: layer.ffn_up.cols, qs_word_off: layer.ffn_up.qs_word_off, sc_word_off: layer.ffn_up.sc_word_off, x_vec4_off: b_norm / 4, y_f32_off: b_up, batch: b_u, y_row_stride: layer.ffn_up.rows }, layer.ffn_up.rows, 1, 1)?;
            vk.barrier();
            vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: b_u * inter_u, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0 }, (b_u * inter_u + 63) / 64, 1, 1)?;
            vk.barrier();
            vk.dispatch(&vk.p_q4_gemm, &[slab, batch_act, batch_act], &Q4GemmPush { rows: layer.ffn_down.rows, cols: layer.ffn_down.cols, qs_word_off: layer.ffn_down.qs_word_off, sc_word_off: layer.ffn_down.sc_word_off, x_vec4_off: b_act / 4, y_f32_off: b_o, batch: b_u, y_row_stride: layer.ffn_down.rows }, layer.ffn_down.rows, 1, 1)?;
            vk.barrier();
            vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: b_u * hs_u, a_off: b_h, b_off: b_o, d_off: b_h, mode: 2, alpha: 1.0 }, (b_u * hs_u + 63) / 64, 1, 1)?;
            vk.barrier();
        }

        // Final norm + batched lm_head GEMM for ALL b verified tokens across row chunks (each <= 112 MiB)
        for t in 0..b_u {
            vk.dispatch(&vk.p_rmsnorm, &[batch_act, &m.final_norm_slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_h + t * hs_u, w_off: m.final_norm_f32, y_off: b_norm + t * hs_u, eps }, 1, 1, 1)?;
        }
        vk.barrier();
        for chunk in &m.lm_chunks {
            vk.dispatch(
                &vk.p_q4_gemm,
                &[&chunk.slab, batch_act, batch_io],
                &Q4GemmPush {
                    rows: chunk.mat.rows, cols: chunk.mat.cols,
                    qs_word_off: chunk.mat.qs_word_off, sc_word_off: chunk.mat.sc_word_off,
                    x_vec4_off: b_norm / 4, y_f32_off: logits_io_f32 + chunk.row_start,
                    batch: b_u, y_row_stride: cfg.vocab_size as u32,
                },
                chunk.mat.rows.min(65535), 1, 1,
            )?;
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
        }
        Ok(())
    }

    /// Commit `keep_tokens` (`1..=batch_len`) from the just-completed `forward_verify_batch`.
    /// - When `keep_tokens == batch_len` (all drafts accepted): ZERO-cost no-op!
    /// - When `keep_tokens < batch_len`: restores snapshot slot `keep_tokens - 1` directly into
    ///   `state_buf` in < 1 ms with ZERO layer replay! FullAttn KV slots `0..pos0+keep_tokens` are already exact.
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        if keep_tokens == batch_len {
            return Ok(());
        }
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;
        if let Some(sb) = self.verify_snap_buf.as_ref() {
            let cfg = &self.model.cfg;
            let qkv_dim = cfg.ssm_qkv_dim();
            let c_bytes = (cfg.ssm_conv_kernel - 1) * qkv_dim * 4;
            let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
            let slot_base = (keep_tokens - 1) * self.verify_snap_stride;
            let mut off = 0usize;
            for l in &self.model.layers {
                if let VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. } = &l.spec {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            sb.mapped.add(slot_base + off),
                            self.state_buf.mapped.add(*state_conv_f32 as usize * 4),
                            c_bytes,
                        );
                        off += c_bytes;
                        ptr::copy_nonoverlapping(
                            sb.mapped.add(slot_base + off),
                            self.state_buf.mapped.add(*state_s_f32 as usize * 4),
                            s_bytes,
                        );
                        off += s_bytes;
                    }
                }
            }
        }
        Ok(())
    }

    /// Batched multi-token GPU prefill using `vk_q4_gemm.comp` (`PREFILL_BATCH = 16` tokens/chunk).
    /// Reads each Q4_G32 weight matrix only once per 4-token register tile instead of once per token!
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.len() <= 2 {
            for (i, &tok) in tokens.iter().enumerate() {
                self.forward_token(tok, i + 1 == tokens.len())?;
            }
            return Ok(());
        }
        let m = Arc::clone(&self.model);
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size;
        let hs_u = hs as u32;
        let inter = cfg.intermediate_size;
        let inter_u = inter as u32;
        let qkv_dim = cfg.ssm_qkv_dim();
        let qkv_u = qkv_dim as u32;
        let inner = cfg.ssm_inner_size;
        let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let q_u = q_dim as u32;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_u = kv_dim as u32;
        let eps = cfg.rms_norm_eps;

        // Allocate temporary batched activation buffer for up to PREFILL_BATCH tokens
        let bmax = tokens.len().min(PREFILL_BATCH);
        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let b_h = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_norm = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_qkv = cur; cur = align16(cur + (bmax * qkv_dim.max(q_dim * 2)) as u32);
        let b_conv = cur; cur = align16(cur + (bmax * qkv_dim.max(q_dim)) as u32);
        let b_z = cur; cur = align16(cur + (bmax * inner.max(q_dim)) as u32);
        let b_alpha = cur; cur = align16(cur + (bmax * cfg.ssm_num_v_heads) as u32);
        let b_beta = cur; cur = align16(cur + (bmax * cfg.ssm_num_v_heads) as u32);
        let b_k = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let b_v = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let b_attn = cur; cur = align16(cur + (bmax * q_dim.max(inner)) as u32);
        let b_o = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_gate = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_up = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_act = cur; cur = align16(cur + (bmax * inter) as u32);

        let batch_act = vk.alloc_buffer(cur as usize * 4, false)?;
        let batch_in = vk.alloc_buffer(bmax * hs * 4, true)?;
        let mut h_batch = vec![0.0f32; bmax * hs];

        let mut offset = 0usize;
        let res = (|| -> Result<(), String> {
            while offset < tokens.len() {
                let b = (tokens.len() - offset).min(bmax);
                let b_u = b as u32;
                let gy = (b_u + 3) / 4;
                let is_final_chunk = offset + b == tokens.len();
                let pos0 = self.pos;
                if pos0 + b > self.max_ctx {
                    return Err("context length exceeded".into());
                }

                for t in 0..b {
                    m.weights.lookup_row_f32(
                        "token_embd.weight",
                        tokens[offset + t] as usize,
                        &mut h_batch[t * hs..(t + 1) * hs],
                    )?;
                }
                unsafe {
                    ptr::copy_nonoverlapping(h_batch.as_ptr() as *const u8, batch_in.mapped, b * hs * 4);
                }

                vk.begin_batch()?;
                vk.cmd_copy(&batch_in, 0, &batch_act, b_h as usize * 4, b * hs * 4);
                vk.barrier();

                for layer in &m.layers {
                    let slab = &m.slabs[layer.slab_idx];

                    // Batched RMSNorm across B tokens
                    for t in 0..b_u {
                        vk.dispatch(
                            &vk.p_rmsnorm,
                            &[&batch_act, slab, &batch_act],
                            &RmsNormPush {
                                group_size: hs_u,
                                x_off: b_h + t * hs_u,
                                w_off: layer.attn_norm_f32,
                                y_off: b_norm + t * hs_u,
                                eps,
                            },
                            1, 1, 1,
                        )?;
                    }
                    vk.barrier();

                    match &layer.spec {
                        VkLayerSpec::DeltaNet {
                            qkv, gate, ssm_out,
                            ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                            state_conv_f32, state_s_f32,
                        } => {
                            // Batched Q4 GEMM for qkv and gate (4x weight reuse across prompt tokens!)
                            vk.dispatch(
                                &vk.p_q4_gemm,
                                &[slab, &batch_act, &batch_act],
                                &Q4GemmPush {
                                    rows: qkv.rows, cols: qkv.cols,
                                    qs_word_off: qkv.qs_word_off, sc_word_off: qkv.sc_word_off,
                                    x_vec4_off: b_norm / 4, y_f32_off: b_qkv,
                                    batch: b_u, y_row_stride: qkv.rows,
                                },
                                qkv.rows, gy, 1,
                            )?;
                            vk.dispatch(
                                &vk.p_q4_gemm,
                                &[slab, &batch_act, &batch_act],
                                &Q4GemmPush {
                                    rows: gate.rows, cols: gate.cols,
                                    qs_word_off: gate.qs_word_off, sc_word_off: gate.sc_word_off,
                                    x_vec4_off: b_norm / 4, y_f32_off: b_z,
                                    batch: b_u, y_row_stride: gate.rows,
                                },
                                gate.rows, gy, 1,
                            )?;
                            for t in 0..b_u {
                                vk.dispatch(
                                    &vk.p_f32_gemv,
                                    &[slab, &batch_act, &batch_act],
                                    &F32GemvPush {
                                        rows: n_vh, cols: hs_u,
                                        w_vec4_off: *ssm_alpha_vec4,
                                        x_vec4_off: (b_norm + t * hs_u) / 4,
                                        y_f32_off: b_alpha + t * n_vh,
                                    },
                                    n_vh, 1, 1,
                                )?;
                                vk.dispatch(
                                    &vk.p_f32_gemv,
                                    &[slab, &batch_act, &batch_act],
                                    &F32GemvPush {
                                        rows: n_vh, cols: hs_u,
                                        w_vec4_off: *ssm_beta_vec4,
                                        x_vec4_off: (b_norm + t * hs_u) / 4,
                                        y_f32_off: b_beta + t * n_vh,
                                    },
                                    n_vh, 1, 1,
                                )?;
                            }
                            vk.barrier();

                            // Sequential causal Conv1D + DeltaNet recurrence across the B tokens
                            for t in 0..b_u {
                                vk.dispatch(
                                    &vk.p_conv_silu,
                                    &[&batch_act, slab, &self.state_buf, &batch_act],
                                    &ConvSiluPush {
                                        qkv_dim: qkv_u,
                                        in_off: b_qkv + t * qkv_u,
                                        w_off: *ssm_conv1d_f32,
                                        hist_off: *state_conv_f32,
                                        out_off: b_conv + t * qkv_u,
                                    },
                                    (qkv_u + 63) / 64, 1, 1,
                                )?;
                                vk.barrier();
                                vk.dispatch(
                                    &vk.p_deltanet,
                                    &[&batch_act, slab, &self.state_buf, &batch_act],
                                    &DeltaNetPush {
                                        n_kh: cfg.ssm_num_k_heads as u32,
                                        n_vh,
                                        d_k: cfg.ssm_state_size as u32,
                                        d_v: cfg.ssm_v_head_dim() as u32,
                                        q_off: b_conv + t * qkv_u,
                                        k_off: b_conv + t * qkv_u + qk_u,
                                        v_off: b_conv + t * qkv_u + 2 * qk_u,
                                        z_off: b_z + t * (inner as u32),
                                        alpha_off: b_alpha + t * n_vh,
                                        beta_off: b_beta + t * n_vh,
                                        ssm_a_off: *ssm_a_f32,
                                        dt_bias_off: *ssm_dt_bias_f32,
                                        ssm_norm_off: *ssm_norm_f32,
                                        state_s_off: *state_s_f32,
                                        y_off: b_attn + t * (inner as u32),
                                        use_sigmoid_gate: 0,
                                        eps,
                                    },
                                    n_vh, 1, 1,
                                )?;
                                vk.barrier();
                            }

                            // Batched ssm_out GEMM
                            vk.dispatch(
                                &vk.p_q4_gemm,
                                &[slab, &batch_act, &batch_act],
                                &Q4GemmPush {
                                    rows: ssm_out.rows, cols: ssm_out.cols,
                                    qs_word_off: ssm_out.qs_word_off, sc_word_off: ssm_out.sc_word_off,
                                    x_vec4_off: b_attn / 4, y_f32_off: b_o,
                                    batch: b_u, y_row_stride: ssm_out.rows,
                                },
                                ssm_out.rows, gy, 1,
                            )?;
                            vk.barrier();
                        }
                        VkLayerSpec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_f32, kv_v_f32 } => {
                            let kvb = &self.kv_bufs[*kv_buf_idx];
                            vk.dispatch(
                                &vk.p_q4_gemm,
                                &[slab, &batch_act, &batch_act],
                                &Q4GemmPush {
                                    rows: q.rows, cols: q.cols,
                                    qs_word_off: q.qs_word_off, sc_word_off: q.sc_word_off,
                                    x_vec4_off: b_norm / 4, y_f32_off: b_qkv,
                                    batch: b_u, y_row_stride: q.rows,
                                },
                                q.rows, gy, 1,
                            )?;
                            vk.dispatch(
                                &vk.p_q4_gemm,
                                &[slab, &batch_act, &batch_act],
                                &Q4GemmPush {
                                    rows: k.rows, cols: k.cols,
                                    qs_word_off: k.qs_word_off, sc_word_off: k.sc_word_off,
                                    x_vec4_off: b_norm / 4, y_f32_off: b_k,
                                    batch: b_u, y_row_stride: k.rows,
                                },
                                k.rows, gy, 1,
                            )?;
                            vk.dispatch(
                                &vk.p_q4_gemm,
                                &[slab, &batch_act, &batch_act],
                                &Q4GemmPush {
                                    rows: v.rows, cols: v.cols,
                                    qs_word_off: v.qs_word_off, sc_word_off: v.sc_word_off,
                                    x_vec4_off: b_norm / 4, y_f32_off: b_v,
                                    batch: b_u, y_row_stride: v.rows,
                                },
                                v.rows, gy, 1,
                            )?;
                            vk.barrier();

                            for t in 0..b_u {
                                let p_cur = pos0 as u32 + t;
                                vk.dispatch(
                                    &vk.p_qknorm_rope,
                                    &[&batch_act, slab, &batch_act, kvb],
                                    &QkNormRopePush {
                                        n_heads: cfg.num_attention_heads as u32,
                                        n_kv: cfg.num_key_value_heads as u32,
                                        hd: cfg.head_dim as u32,
                                        rope_angles: (cfg.rotary_dim / 2) as u32,
                                        rope_pair_stride: (cfg.rotary_dim / 2) as u32,
                                        rope_denom: cfg.rotary_dim as u32,
                                        q_in_off: b_qkv + t * q.rows,
                                        k_in_off: b_k + t * kv_u,
                                        v_in_off: b_v + t * kv_u,
                                        q_out_off: b_conv + t * q_u,
                                        gate_out_off: b_z + t * q_u,
                                        q_norm_off: *q_norm_f32,
                                        k_norm_off: *k_norm_f32,
                                        kv_k_off: *kv_k_f32,
                                        kv_v_off: *kv_v_f32,
                                        kv_slot: p_cur,
                                        kv_stride: kv_u,
                                        pos: p_cur,
                                        rope_theta: cfg.rope_theta,
                                        eps,
                                        norm_v: 0,
                                    },
                                    (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1, 1,
                                )?;
                            }
                            vk.barrier();

                            for t in 0..b_u {
                                let p_cur = pos0 as u32 + t;
                                vk.dispatch(
                                    &vk.p_attn,
                                    &[&batch_act, kvb, kvb, &batch_act, &batch_act],
                                    &AttnPush {
                                        n_heads: cfg.num_attention_heads as u32,
                                        n_kv: cfg.num_key_value_heads as u32,
                                        hd: cfg.head_dim as u32,
                                        kv_stride: kv_u,
                                        kv_cap: self.max_ctx as u32,
                                        is_sliding: 0,
                                        start_pos: 0,
                                        seq_len: p_cur + 1,
                                        q_off: b_conv + t * q_u,
                                        k_off: *kv_k_f32,
                                        v_off: *kv_v_f32,
                                        gate_off: b_z + t * q_u,
                                        out_off: b_attn + t * q_u,
                                        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                                    },
                                    cfg.num_attention_heads as u32, 1, 1,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_q4_gemm,
                                &[slab, &batch_act, &batch_act],
                                &Q4GemmPush {
                                    rows: o.rows, cols: o.cols,
                                    qs_word_off: o.qs_word_off, sc_word_off: o.sc_word_off,
                                    x_vec4_off: b_attn / 4, y_f32_off: b_o,
                                    batch: b_u, y_row_stride: o.rows,
                                },
                                o.rows, gy, 1,
                            )?;
                            vk.barrier();
                        }
                    }

                    // Batched residual add h += o across all B * hs elements!
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: b_u * hs_u, a_off: b_h, b_off: b_o, d_off: b_h, mode: 2, alpha: 1.0 },
                        (b_u * hs_u + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();

                    // Batched post-attention RMSNorm + SwiGLU MLP GEMM
                    for t in 0..b_u {
                        vk.dispatch(
                            &vk.p_rmsnorm,
                            &[&batch_act, slab, &batch_act],
                            &RmsNormPush {
                                group_size: hs_u,
                                x_off: b_h + t * hs_u,
                                w_off: layer.post_attn_norm_f32,
                                y_off: b_norm + t * hs_u,
                                eps,
                            },
                            1, 1, 1,
                        )?;
                    }
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_q4_gemm,
                        &[slab, &batch_act, &batch_act],
                        &Q4GemmPush {
                            rows: layer.ffn_gate.rows, cols: layer.ffn_gate.cols,
                            qs_word_off: layer.ffn_gate.qs_word_off, sc_word_off: layer.ffn_gate.sc_word_off,
                            x_vec4_off: b_norm / 4, y_f32_off: b_gate,
                            batch: b_u, y_row_stride: layer.ffn_gate.rows,
                        },
                        layer.ffn_gate.rows, gy, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_q4_gemm,
                        &[slab, &batch_act, &batch_act],
                        &Q4GemmPush {
                            rows: layer.ffn_up.rows, cols: layer.ffn_up.cols,
                            qs_word_off: layer.ffn_up.qs_word_off, sc_word_off: layer.ffn_up.sc_word_off,
                            x_vec4_off: b_norm / 4, y_f32_off: b_up,
                            batch: b_u, y_row_stride: layer.ffn_up.rows,
                        },
                        layer.ffn_up.rows, gy, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: b_u * inter_u, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0 },
                        (b_u * inter_u + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_q4_gemm,
                        &[slab, &batch_act, &batch_act],
                        &Q4GemmPush {
                            rows: layer.ffn_down.rows, cols: layer.ffn_down.cols,
                            qs_word_off: layer.ffn_down.qs_word_off, sc_word_off: layer.ffn_down.sc_word_off,
                            x_vec4_off: b_act / 4, y_f32_off: b_o,
                            batch: b_u, y_row_stride: layer.ffn_down.rows,
                        },
                        layer.ffn_down.rows, gy, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: b_u * hs_u, a_off: b_h, b_off: b_o, d_off: b_h, mode: 2, alpha: 1.0 },
                        (b_u * hs_u + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                }

                let logits_io_f32 = ((hs_u + 15) & !15) as u32;
                if is_final_chunk {
                    let last_h_off = b_h + (b_u - 1) * hs_u;
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.final_norm_slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: last_h_off,
                            w_off: m.final_norm_f32,
                            y_off: b_norm,
                            eps,
                        },
                        1, 1, 1,
                    )?;
                    vk.barrier();
                    for chunk in &m.lm_chunks {
                        vk.dispatch(
                            &vk.p_q4_gemv,
                            &[&chunk.slab, &batch_act, &self.io_buf],
                            &Q4GemvPush {
                                rows: chunk.mat.rows, cols: chunk.mat.cols,
                                qs_word_off: chunk.mat.qs_word_off, sc_word_off: chunk.mat.sc_word_off,
                                x_vec4_off: b_norm / 4, y_f32_off: logits_io_f32 + chunk.row_start,
                                alpha: 1.0, add_to_y: 0,
                            },
                            ((chunk.mat.rows + 3) / 4).min(65535), 1, 1,
                        )?;
                    }
                }

                vk.submit_and_wait()?;
                self.pos += b;
                offset += b;

                if is_final_chunk {
                    unsafe {
                        let src = (self.io_buf.mapped as *const f32).add(logits_io_f32 as usize);
                        ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                    }
                }
            }
            Ok(())
        })();

        vk.free_buffer(batch_act);
        vk.free_buffer(batch_in);
        res
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size as u32;
        let inter = cfg.intermediate_size as u32;
        let qkv_dim = cfg.ssm_qkv_dim() as u32;
        let inner = cfg.ssm_inner_size as u32;
        let qk_dim = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u32;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u32;
        let eps = cfg.rms_norm_eps;

        // 1. Embedding lookup -> write into host-visible io_buf[0..hs]
        m.weights
            .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.h_tmp)?;
        unsafe {
            ptr::copy_nonoverlapping(
                self.h_tmp.as_ptr() as *const u8,
                self.io_buf.mapped,
                hs as usize * 4,
            );
        }

        // 2. Record ENTIRE forward pass into ONE single Vulkan command buffer!
        vk.begin_batch()?;
        vk.cmd_copy(&self.io_buf, 0, &self.act_buf, self.off_h as usize * 4, hs as usize * 4);
        vk.barrier();

        for layer in &m.layers {
            let slab = &m.slabs[layer.slab_idx];

            // Pre-attention RMSNorm
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, slab, &self.act_buf],
                &RmsNormPush {
                    group_size: hs,
                    x_off: self.off_h,
                    w_off: layer.attn_norm_f32,
                    y_off: self.off_norm,
                    eps,
                },
                1, 1, 1,
            )?;
            vk.barrier();

            match &layer.spec {
                VkLayerSpec::DeltaNet {
                    qkv, gate, ssm_out,
                    ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                    state_conv_f32, state_s_f32,
                } => {
                    vk.dispatch(
                        &vk.p_q4_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &Q4GemvPush {
                            rows: qkv.rows, cols: qkv.cols,
                            qs_word_off: qkv.qs_word_off, sc_word_off: qkv.sc_word_off,
                            x_vec4_off: self.off_norm / 4, y_f32_off: self.off_qkv,
                            alpha: 1.0, add_to_y: 0,
                        },
                        (qkv.rows + 3) / 4, 1, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_q4_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &Q4GemvPush {
                            rows: gate.rows, cols: gate.cols,
                            qs_word_off: gate.qs_word_off, sc_word_off: gate.sc_word_off,
                            x_vec4_off: self.off_norm / 4, y_f32_off: self.off_z,
                            alpha: 1.0, add_to_y: 0,
                        },
                        (gate.rows + 3) / 4, 1, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: n_vh, cols: hs,
                            w_vec4_off: *ssm_alpha_vec4,
                            x_vec4_off: self.off_norm / 4, y_f32_off: self.off_alpha,
                        },
                        n_vh, 1, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: n_vh, cols: hs,
                            w_vec4_off: *ssm_beta_vec4,
                            x_vec4_off: self.off_norm / 4, y_f32_off: self.off_beta,
                        },
                        n_vh, 1, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_conv_silu,
                        &[&self.act_buf, slab, &self.state_buf, &self.act_buf],
                        &ConvSiluPush {
                            qkv_dim,
                            in_off: self.off_qkv,
                            w_off: *ssm_conv1d_f32,
                            hist_off: *state_conv_f32,
                            out_off: self.off_conv,
                        },
                        (qkv_dim + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_deltanet,
                        &[&self.act_buf, slab, &self.state_buf, &self.act_buf],
                        &DeltaNetPush {
                            n_kh: cfg.ssm_num_k_heads as u32,
                            n_vh,
                            d_k: cfg.ssm_state_size as u32,
                            d_v: cfg.ssm_v_head_dim() as u32,
                            q_off: self.off_conv,
                            k_off: self.off_conv + qk_dim,
                            v_off: self.off_conv + 2 * qk_dim,
                            z_off: self.off_z,
                            alpha_off: self.off_alpha,
                            beta_off: self.off_beta,
                            ssm_a_off: *ssm_a_f32,
                            dt_bias_off: *ssm_dt_bias_f32,
                            ssm_norm_off: *ssm_norm_f32,
                            state_s_off: *state_s_f32,
                            y_off: self.off_attn_out,
                            use_sigmoid_gate: 0,
                            eps,
                        },
                        n_vh, 1, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_q4_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &Q4GemvPush {
                            rows: ssm_out.rows, cols: ssm_out.cols,
                            qs_word_off: ssm_out.qs_word_off, sc_word_off: ssm_out.sc_word_off,
                            x_vec4_off: self.off_attn_out / 4, y_f32_off: self.off_o,
                            alpha: 1.0, add_to_y: 0,
                        },
                        (ssm_out.rows + 3) / 4, 1, 1,
                    )?;
                    vk.barrier();
                }
                VkLayerSpec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_f32, kv_v_f32 } => {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    vk.dispatch(
                        &vk.p_q4_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &Q4GemvPush {
                            rows: q.rows, cols: q.cols,
                            qs_word_off: q.qs_word_off, sc_word_off: q.sc_word_off,
                            x_vec4_off: self.off_norm / 4, y_f32_off: self.off_qkv,
                            alpha: 1.0, add_to_y: 0,
                        },
                        (q.rows + 3) / 4, 1, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_q4_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &Q4GemvPush {
                            rows: k.rows, cols: k.cols,
                            qs_word_off: k.qs_word_off, sc_word_off: k.sc_word_off,
                            x_vec4_off: self.off_norm / 4, y_f32_off: self.off_k,
                            alpha: 1.0, add_to_y: 0,
                        },
                        (k.rows + 3) / 4, 1, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_q4_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &Q4GemvPush {
                            rows: v.rows, cols: v.cols,
                            qs_word_off: v.qs_word_off, sc_word_off: v.sc_word_off,
                            x_vec4_off: self.off_norm / 4, y_f32_off: self.off_v,
                            alpha: 1.0, add_to_y: 0,
                        },
                        (v.rows + 3) / 4, 1, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_qknorm_rope,
                        &[&self.act_buf, slab, &self.act_buf, kvb],
                        &QkNormRopePush {
                            n_heads: cfg.num_attention_heads as u32,
                            n_kv: cfg.num_key_value_heads as u32,
                            hd: cfg.head_dim as u32,
                            rope_angles: (cfg.rotary_dim / 2) as u32,
                            rope_pair_stride: (cfg.rotary_dim / 2) as u32,
                            rope_denom: cfg.rotary_dim as u32,
                            q_in_off: self.off_qkv,
                            k_in_off: self.off_k,
                            v_in_off: self.off_v,
                            q_out_off: self.off_conv,
                            gate_out_off: self.off_z,
                            q_norm_off: *q_norm_f32,
                            k_norm_off: *k_norm_f32,
                            kv_k_off: *kv_k_f32,
                            kv_v_off: *kv_v_f32,
                            kv_slot: pos as u32,
                            kv_stride: kv_dim,
                            pos: pos as u32,
                            rope_theta: cfg.rope_theta,
                            eps,
                            norm_v: 0,
                        },
                        (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_attn,
                        &[&self.act_buf, kvb, kvb, &self.act_buf, &self.act_buf],
                        &AttnPush {
                            n_heads: cfg.num_attention_heads as u32,
                            n_kv: cfg.num_key_value_heads as u32,
                            hd: cfg.head_dim as u32,
                            kv_stride: kv_dim,
                            kv_cap: self.max_ctx as u32,
                            is_sliding: 0,
                            start_pos: 0,
                            seq_len: (pos + 1) as u32,
                            q_off: self.off_conv,
                            k_off: *kv_k_f32,
                            v_off: *kv_v_f32,
                            gate_off: self.off_z,
                            out_off: self.off_attn_out,
                            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                        },
                        cfg.num_attention_heads as u32, 1, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_q4_gemv,
                        &[slab, &self.act_buf, &self.act_buf],
                        &Q4GemvPush {
                            rows: o.rows, cols: o.cols,
                            qs_word_off: o.qs_word_off, sc_word_off: o.sc_word_off,
                            x_vec4_off: self.off_attn_out / 4, y_f32_off: self.off_o,
                            alpha: 1.0, add_to_y: 0,
                        },
                        (o.rows + 3) / 4, 1, 1,
                    )?;
                    vk.barrier();
                }
            }

            // Residual add: h += o
            vk.dispatch(
                &vk.p_act_mul,
                &[&self.act_buf, &self.act_buf, &self.act_buf],
                &ActMulPush {
                    count: hs, a_off: self.off_h, b_off: self.off_o, d_off: self.off_h,
                    mode: 2, alpha: 1.0,
                },
                (hs + 63) / 64, 1, 1,
            )?;
            vk.barrier();

            // Post-attention RMSNorm + SwiGLU MLP
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, slab, &self.act_buf],
                &RmsNormPush {
                    group_size: hs,
                    x_off: self.off_h,
                    w_off: layer.post_attn_norm_f32,
                    y_off: self.off_norm,
                    eps,
                },
                1, 1, 1,
            )?;
            vk.barrier();

            vk.dispatch(
                &vk.p_q4_gemv,
                &[slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: layer.ffn_gate.rows, cols: layer.ffn_gate.cols,
                    qs_word_off: layer.ffn_gate.qs_word_off, sc_word_off: layer.ffn_gate.sc_word_off,
                    x_vec4_off: self.off_norm / 4, y_f32_off: self.off_mlp_gate,
                    alpha: 1.0, add_to_y: 0,
                },
                (layer.ffn_gate.rows + 3) / 4, 1, 1,
            )?;
            vk.dispatch(
                &vk.p_q4_gemv,
                &[slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: layer.ffn_up.rows, cols: layer.ffn_up.cols,
                    qs_word_off: layer.ffn_up.qs_word_off, sc_word_off: layer.ffn_up.sc_word_off,
                    x_vec4_off: self.off_norm / 4, y_f32_off: self.off_mlp_up,
                    alpha: 1.0, add_to_y: 0,
                },
                (layer.ffn_up.rows + 3) / 4, 1, 1,
            )?;
            vk.barrier();

            vk.dispatch(
                &vk.p_act_mul,
                &[&self.act_buf, &self.act_buf, &self.act_buf],
                &ActMulPush {
                    count: inter,
                    a_off: self.off_mlp_gate, b_off: self.off_mlp_up, d_off: self.off_mlp_act,
                    mode: 0, alpha: 1.0,
                },
                (inter + 63) / 64, 1, 1,
            )?;
            vk.barrier();

            vk.dispatch(
                &vk.p_q4_gemv,
                &[slab, &self.act_buf, &self.act_buf],
                &Q4GemvPush {
                    rows: layer.ffn_down.rows, cols: layer.ffn_down.cols,
                    qs_word_off: layer.ffn_down.qs_word_off, sc_word_off: layer.ffn_down.sc_word_off,
                    x_vec4_off: self.off_mlp_act / 4, y_f32_off: self.off_o,
                    alpha: 1.0, add_to_y: 0,
                },
                (layer.ffn_down.rows + 3) / 4, 1, 1,
            )?;
            vk.barrier();

            vk.dispatch(
                &vk.p_act_mul,
                &[&self.act_buf, &self.act_buf, &self.act_buf],
                &ActMulPush {
                    count: hs, a_off: self.off_h, b_off: self.off_o, d_off: self.off_h,
                    mode: 2, alpha: 1.0,
                },
                (hs + 63) / 64, 1, 1,
            )?;
            vk.barrier();
        }

        let logits_io_f32 = ((hs + 15) & !15) as u32;
        if compute_logits {
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &m.final_norm_slab, &self.act_buf],
                &RmsNormPush {
                    group_size: hs,
                    x_off: self.off_h,
                    w_off: m.final_norm_f32,
                    y_off: self.off_norm,
                    eps,
                },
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
                        x_vec4_off: self.off_norm / 4, y_f32_off: logits_io_f32 + chunk.row_start,
                        alpha: 1.0, add_to_y: 0,
                    },
                    ((chunk.mat.rows + 3) / 4).min(65535), 1, 1,
                )?;
            }
        }
        let _ = (inner, q_dim);

        vk.submit_and_wait()?;
        self.pos += 1;

        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(logits_io_f32 as usize);
                ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
            }
        }
        Ok(())
    }
}

impl Drop for Qwen35VulkanSession {
    fn drop(&mut self) {
        let vk = &self.model.vk;
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
        let b1 = std::mem::replace(&mut self.state_buf, z());
        let b2 = std::mem::replace(&mut self.act_buf, z());
        let b3 = std::mem::replace(&mut self.io_buf, z());
        if b1.buffer != 0 { vk.free_buffer(b1); }
        for kb in self.kv_bufs.drain(..) { vk.free_buffer(kb); }
        if b2.buffer != 0 { vk.free_buffer(b2); }
        if b3.buffer != 0 { vk.free_buffer(b3); }
        if let Some(b) = self.verify_act_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_io_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_snap_buf.take() { vk.free_buffer(b); }
    }
}
