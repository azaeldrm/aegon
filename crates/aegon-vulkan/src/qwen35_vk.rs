//! 100%-GPU Vulkan Compute Qwen3.5 (2B / 4B) inference engine.
//! Executes all 24/32 hybrid layers (3:1 Gated DeltaNet + Full GQA) + `final_norm` + `lm_head`
//! in ONE single Vulkan command buffer submission per token (zero per-op CPU-GPU sync stalls!).

use std::ptr;
use std::sync::{Arc, Mutex};

use aegon_core::config::Qwen35Config;
use aegon_core::handoff::{
    HandoffPhaseTimings, HandoffState, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState,
    VhfLayerRef, VhfLayerSpec, VhfTransferView, f16_head_major_to_q8g32, q8g32_to_f16_head_major,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillRow, PrefillSpan, RopePos, flatten_spans, spans_len};
use aegon_core::weights::WeightSource;

use crate::ops::{
    ActMulPush, AttnQ8Push, ConvSiluPush, DeltaNetPush, F32GemvPush, QkNormRopeQ8Push,
    RmsNormFusePush, RmsNormPush, SlabBuilder,
};
use crate::vk::{
    KvExportVhfPush, KvImportVhfPush, MatSlice, MixedLmHeadChunk, VkBuf, VkContext, VkHostBuf, PendingHostBuf, join_host_staging, spawn_host_staging,
    build_lm_head_chunks_auto, push_matrix_auto,
};

const PREFILL_BATCH: usize = 128;

enum VkLayerSpec {
    DeltaNet {
        qkv: MatSlice,
        gate: MatSlice,
        ssm_out: MatSlice,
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
        q: MatSlice,
        k: MatSlice,
        v: MatSlice,
        o: MatSlice,
        q_norm_f32: u32,
        k_norm_f32: u32,
        kv_buf_idx: usize,
        kv_k_q8: u32,
        kv_k_sc: u32,
        kv_v_q8: u32,
        kv_v_sc: u32,
    },
}

struct VkQwen35Layer {
    slab_idx: usize,
    attn_norm_f32: u32,
    post_attn_norm_f32: u32,
    spec: VkLayerSpec,
    ffn_gate: MatSlice,
    ffn_up: MatSlice,
    ffn_down: MatSlice,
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
    lm_chunks: Vec<MixedLmHeadChunk>,
    state_total_f32: usize, // DeltaNet state only (kept <= 60 MiB)
    num_kv_bufs: usize,     // One Q8_G32 KV buffer per FullAttn layer (3.76x smaller -> 32K-64K+ ctx!)
    kv_buf_u32: usize,      // Total uint32 words per FullAttn layer (K_q8 + K_sc + V_q8 + V_sc)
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
        // - Each FullAttn layer gets its own Q8_G32 KV buffer (3.76x smaller than FP32 -> 32K-64K+ ctx < 128 MiB!)
        let mut st_f32 = 0usize;
        let mut num_kv_bufs = 0usize;
        let kv_q8_words = max_ctx * (kv_dim / 4);
        let kv_sc_words = max_ctx * (kv_dim / 64);
        let kv_buf_u32 = 2 * (kv_q8_words + kv_sc_words);
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(l) {
                let idx = num_kv_bufs;
                num_kv_bufs += 1;
                layer_state_offs.push((idx, 0u32, 0u32));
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
                    let (kv_buf_idx, _, _) = layer_state_offs[l];
                    let kv_k_q8 = 0u32;
                    let kv_k_sc = kv_q8_words as u32;
                    let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
                    let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
                    let q = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_q.weight"))?;
                    let k = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_k.weight"))?;
                    let v = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_v.weight"))?;
                    if k.had_log2 != q.had_log2 || v.had_log2 != q.had_log2 {
                        return Err(format!("mismatched had_log2 among {p}.attn_q/k/v.weight"));
                    }
                    let o = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_output.weight"))?;
                    VkLayerSpec::FullAttn {
                        q,
                        k,
                        v,
                        o,
                        q_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_q_norm.weight"))?,
                        k_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_k_norm.weight"))?,
                        kv_buf_idx,
                        kv_k_q8,
                        kv_k_sc,
                        kv_v_q8,
                        kv_v_sc,
                    }
                } else {
                    let (_, state_conv_f32, state_s_f32) = layer_state_offs[l];
                    let alpha_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_alpha.weight"))?;
                    let beta_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_beta.weight"))?;
                    let qkv = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_qkv.weight"))?;
                    let gate = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_gate.weight"))?;
                    if gate.had_log2 != qkv.had_log2 {
                        return Err(format!("mismatched had_log2 between {p}.attn_qkv.weight and {p}.attn_gate.weight"));
                    }
                    let ssm_out = push_matrix_auto(&mut sb, &weights, &format!("{p}.ssm_out.weight"))?;
                    VkLayerSpec::DeltaNet {
                        qkv,
                        gate,
                        ssm_out,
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
                let ffn_gate = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_gate.weight"))?;
                let ffn_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_up.weight"))?;
                if ffn_up.had_log2 != ffn_gate.had_log2 {
                    return Err(format!("mismatched had_log2 between {p}.ffn_gate.weight and {p}.ffn_up.weight"));
                }
                let ffn_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_down.weight"))?;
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
        let lm_chunks = build_lm_head_chunks_auto(&vk, &weights, lm_name)?;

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
            kv_buf_u32,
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
    pub rope_delta: i64,
    state_buf: VkBuf,
    kv_bufs: Vec<VkBuf>,
    act_buf: VkBuf,
    io_buf: VkBuf, // host-visible: [h_in(hs), rope_meta(16), logits(vocab)]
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
    off_mlp_act: u32,
    off_mlp_up: u32,
    off_rot: u32,
    off_rope: u32,
    io_rope_f32: u32,
    io_logits_f32: u32,
    // Lazily allocated speculative verify buffers (bmax = 4) for zero-alloc, zero-replay rollback
    verify_act_buf: Option<VkBuf>,
    verify_io_buf: Option<VkBuf>,
    verify_q_buf: Option<VkBuf>,
    verify_m_buf: Option<VkBuf>,
    verify_snap_buf: Option<VkBuf>,
    verify_snap_stride: usize,
    verify_pending_batch: usize,
    verify_h_tmp: Vec<f32>,
    h_tmp: Vec<f32>,
    handoff_staging: Option<VkHostBuf>,
    pending_staging: Option<PendingHostBuf>,
    last_handoff_phases: HandoffPhaseTimings,
    logits_valid: bool,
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
        let kv_bytes = model.kv_buf_u32 * 4;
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
        let off_mlp_act = cur; cur = align16(cur + inter as u32);
        let off_mlp_up = cur; cur = align16(cur + inter as u32);
        let max_rot = hs.max(inter).max(q_dim).max(cfg.ssm_inner_size).max(16);
        let off_rot = cur; cur = align16(cur + max_rot as u32);
        let off_rope = cur; cur = align16(cur + 16);

        let act_buf = model.vk.alloc_buffer(cur as usize * 4, false)?;
        let io_rope_f32 = align16(hs as u32);
        let io_logits_f32 = align16(io_rope_f32 + 16);
        let io_f32 = io_logits_f32 as usize + cfg.vocab_size;
        let io_buf = model.vk.alloc_buffer(io_f32 * 4, true)?;

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            rope_delta: 0,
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
            off_mlp_act,
            off_mlp_up,
            off_rot,
            off_rope,
            io_rope_f32,
            io_logits_f32,
            verify_act_buf: None,
            verify_io_buf: None,
            verify_q_buf: None,
            verify_m_buf: None,
            verify_snap_buf: None,
            verify_snap_stride: 0,
            verify_pending_batch: 0,
            verify_h_tmp: Vec::new(),
            h_tmp: vec![0.0f32; hs],
            handoff_staging: None,
            pending_staging: None,
            last_handoff_phases: HandoffPhaseTimings::default(),
            logits_valid: false,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.rope_delta = 0;
        self.verify_pending_batch = 0;
        self.logits_valid = false;
        self.logits.fill(0.0);
        unsafe { ptr::write_bytes(self.state_buf.mapped, 0, self.model.state_total_f32 * 4) };
        let kv_bytes = self.model.kv_buf_u32 * 4;
        for kb in &self.kv_bufs {
            unsafe { ptr::write_bytes(kb.mapped, 0, kv_bytes) };
        }
    }

    #[inline]
    fn next_rope_pos(&self) -> Result<u32, String> {
        let p = self.pos as i64 + self.rope_delta;
        if p < 0 {
            return Err(format!("invalid negative rotary position {p}"));
        }
        Ok(p as u32)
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
        let rope0 = self.next_rope_pos()?;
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
        let max_q_cols = hs.max(inter).max(inner).max(q_dim).max(32);
        let b_rot = cur; cur = align16(cur + (VMAX * max_q_cols) as u32);

        let logits_io_f32 = align16((VMAX * hs) as u32);
        let c_bytes = (cfg.ssm_conv_kernel - 1) * qkv_dim * 4;
        let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let dn_layers = m.layers.iter().filter(|l| matches!(l.spec, VkLayerSpec::DeltaNet { .. })).count();
        let snap_stride = dn_layers * (c_bytes + s_bytes);

        if self.verify_act_buf.is_none() {
            self.verify_act_buf = Some(vk.alloc_buffer(cur as usize * 4, false)?);
            self.verify_io_buf = Some(vk.alloc_buffer((logits_io_f32 as usize + VMAX * cfg.vocab_size) * 4, true)?);
            self.verify_q_buf = Some(vk.alloc_buffer(VMAX * max_q_cols, false)?);
            self.verify_m_buf = Some(vk.alloc_buffer(VMAX * (max_q_cols / 32) * 8, false)?);
            if snap_stride > 0 {
                // 3 snapshot slots (after t = 0, 1, 2) for instant zero-replay rollback
                self.verify_snap_buf = Some(vk.alloc_buffer(snap_stride * (VMAX - 1), true)?);
                self.verify_snap_stride = snap_stride;
            }
            self.verify_h_tmp.resize(VMAX * hs, 0.0);
        }

        let batch_act = self.verify_act_buf.as_ref().unwrap();
        let batch_io = self.verify_io_buf.as_ref().unwrap();
        let batch_q = self.verify_q_buf.as_ref().unwrap();
        let batch_m = self.verify_m_buf.as_ref().unwrap();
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
            vk.dispatch(
                &vk.p_rmsnorm, &[batch_act, slab, batch_act],
                &RmsNormPush { group_size: hs_u, x_off: b_h, w_off: layer.attn_norm_f32 | 0x8000_0000, y_off: b_norm, eps },
                b_u, 1, 1,
            )?;
            vk.barrier();
            match &layer.spec {
                VkLayerSpec::DeltaNet {
                    qkv, gate, ssm_out,
                    ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                    state_conv_f32, state_s_f32,
                } => {
                    let in_x = vk.prepare_batch_input(batch_act, batch_q, batch_m, b_norm, b_rot, hs_u, b_u, qkv.had_log2, &[qkv, gate])?;
                    vk.dispatch_mat_gemm(slab, qkv, None, batch_act, batch_q, batch_m, batch_act, in_x, b_qkv, b_u, qkv.rows)?;
                    vk.dispatch_mat_gemm(slab, gate, None, batch_act, batch_q, batch_m, batch_act, in_x, b_z, b_u, gate.rows)?;
                    for t in 0..b_u {
                        vk.dispatch(&vk.p_f32_gemv, &[slab, batch_act, batch_act], &F32GemvPush { rows: n_vh, cols: hs_u, w_vec4_off: *ssm_alpha_vec4, x_vec4_off: (b_norm + t * hs_u) / 4, y_f32_off: b_alpha + t * n_vh }, n_vh, 1, 1)?;
                        vk.dispatch(&vk.p_f32_gemv, &[slab, batch_act, batch_act], &F32GemvPush { rows: n_vh, cols: hs_u, w_vec4_off: *ssm_beta_vec4, x_vec4_off: (b_norm + t * hs_u) / 4, y_f32_off: b_beta + t * n_vh }, n_vh, 1, 1)?;
                    }
                    vk.barrier();

                    let layer_snap_off = dn_idx * (c_bytes + s_bytes);
                    for t in 0..b_u {
                        vk.dispatch(&vk.p_conv_silu, &[batch_act, slab, &self.state_buf, batch_act], &ConvSiluPush { qkv_dim: qkv_u, in_off: b_qkv + t * qkv_u, w_off: *ssm_conv1d_f32, hist_off: *state_conv_f32, out_off: b_conv + t * qkv_u, batch: 1 }, (qkv_u + 63) / 64, 1, 1)?;
                        vk.barrier();
                        vk.dispatch(&vk.p_deltanet, &[batch_act, slab, &self.state_buf, batch_act], &DeltaNetPush { n_kh: cfg.ssm_num_k_heads as u32, n_vh, d_k: cfg.ssm_state_size as u32, d_v: cfg.ssm_v_head_dim() as u32, q_off: b_conv + t * qkv_u, k_off: b_conv + t * qkv_u + qk_u, v_off: b_conv + t * qkv_u + 2 * qk_u, z_off: b_z + t * (inner as u32), alpha_off: b_alpha + t * n_vh, beta_off: b_beta + t * n_vh, ssm_a_off: *ssm_a_f32, dt_bias_off: *ssm_dt_bias_f32, ssm_norm_off: *ssm_norm_f32, state_s_off: *state_s_f32, y_off: b_attn + t * (inner as u32), use_sigmoid_gate: 0, eps, batch: 1, qkv_stride: 0, z_stride: 0, ab_stride: 0 }, n_vh, 1, 1)?;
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

                    let out_x = vk.prepare_batch_input(batch_act, batch_q, batch_m, b_attn, b_rot, ssm_out.cols, b_u, ssm_out.had_log2, &[ssm_out])?;
                    vk.dispatch_mat_gemm(slab, ssm_out, None, batch_act, batch_q, batch_m, batch_act, out_x, b_o, b_u, ssm_out.rows)?;
                    vk.barrier();
                }
                VkLayerSpec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc } => {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    let in_x = vk.prepare_batch_input(batch_act, batch_q, batch_m, b_norm, b_rot, hs_u, b_u, q.had_log2, &[q, k, v])?;
                    vk.dispatch_mat_gemm(slab, q, None, batch_act, batch_q, batch_m, batch_act, in_x, b_qkv, b_u, q.rows)?;
                    vk.dispatch_mat_gemm(slab, k, None, batch_act, batch_q, batch_m, batch_act, in_x, b_k, b_u, k.rows)?;
                    vk.dispatch_mat_gemm(slab, v, None, batch_act, batch_q, batch_m, batch_act, in_x, b_v, b_u, v.rows)?;
                    vk.barrier();
                    for t in 0..b_u {
                        let p_cur = pos0 as u32 + t;
                        let r_cur = rope0 + t;
                        vk.dispatch(&vk.p_qknorm_rope_q8, &[batch_act, slab, batch_act, kvb], &QkNormRopeQ8Push { n_heads: cfg.num_attention_heads as u32, n_kv: cfg.num_key_value_heads as u32, hd: cfg.head_dim as u32, rope_angles: (cfg.rotary_dim / 2) as u32, rope_pair_stride: (cfg.rotary_dim / 2) as u32, rope_denom: cfg.rotary_dim as u32, q_in_off: b_qkv + t * q.rows, k_in_off: b_k + t * kv_u, v_in_off: b_v + t * kv_u, q_out_off: b_conv + t * q_u, gate_out_off: b_z + t * q_u, q_norm_off: *q_norm_f32, k_norm_off: *k_norm_f32, kv_k_q8_off: *kv_k_q8, kv_k_sc_off: *kv_k_sc, kv_v_q8_off: *kv_v_q8, kv_v_sc_off: *kv_v_sc, kv_slot: p_cur, kv_stride: kv_u, pos: r_cur, rope_theta: cfg.rope_theta, eps, norm_v: 0 }, (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1, 1)?;
                    }
                    vk.barrier();
                    for t in 0..b_u {
                        let p_cur = pos0 as u32 + t;
                        vk.dispatch(&vk.p_attn_q8, &[batch_act, kvb, batch_act, batch_act], &AttnQ8Push { n_heads: cfg.num_attention_heads as u32, n_kv: cfg.num_key_value_heads as u32, hd: cfg.head_dim as u32, kv_stride: kv_u, kv_cap: self.max_ctx as u32, is_sliding: 0, start_pos: 0, seq_len: p_cur + 1, q_off: b_conv + t * q_u, k_q8_off: *kv_k_q8, k_sc_off: *kv_k_sc, v_q8_off: *kv_v_q8, v_sc_off: *kv_v_sc, gate_off: b_z + t * q_u, out_off: b_attn + t * q_u, scale: 1.0 / (cfg.head_dim as f32).sqrt() }, cfg.num_attention_heads as u32, 1, 1)?;
                    }
                    vk.barrier();
                    let o_x = vk.prepare_batch_input(batch_act, batch_q, batch_m, b_attn, b_rot, o.cols, b_u, o.had_log2, &[o])?;
                    vk.dispatch_mat_gemm(slab, o, None, batch_act, batch_q, batch_m, batch_act, o_x, b_o, b_u, o.rows)?;
                    vk.barrier();
                }
            }

            vk.dispatch(&vk.p_rmsnorm_fuse, &[batch_act, slab, slab], &RmsNormFusePush { group_size: hs_u, x_off: b_o, h_off: b_h, y_off: b_norm, w1_off: u32::MAX, w2_off: layer.post_attn_norm_f32, eps, x_scale: 1.0, h_scale: 1.0 }, b_u, 1, 1)?;
            vk.barrier();
            let mlp_x = vk.prepare_batch_input(batch_act, batch_q, batch_m, b_norm, b_rot, hs_u, b_u, layer.ffn_gate.had_log2, &[&layer.ffn_gate, &layer.ffn_up])?;
            vk.dispatch_mat_gemm(slab, &layer.ffn_gate, None, batch_act, batch_q, batch_m, batch_act, mlp_x, b_gate, b_u, layer.ffn_gate.rows)?;
            vk.dispatch_mat_gemm(slab, &layer.ffn_up, None, batch_act, batch_q, batch_m, batch_act, mlp_x, b_up, b_u, layer.ffn_up.rows)?;
            vk.barrier();
            vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: b_u * inter_u, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 }, (b_u * inter_u + 63) / 64, 1, 1)?;
            vk.barrier();
            let down_x = vk.prepare_batch_input(batch_act, batch_q, batch_m, b_act, b_rot, inter_u, b_u, layer.ffn_down.had_log2, &[&layer.ffn_down])?;
            vk.dispatch_mat_gemm(slab, &layer.ffn_down, None, batch_act, batch_q, batch_m, batch_act, down_x, b_o, b_u, layer.ffn_down.rows)?;
            vk.barrier();
            vk.dispatch(&vk.p_act_mul, &[batch_act, batch_act, batch_act], &ActMulPush { count: b_u * hs_u, a_off: b_h, b_off: b_o, d_off: b_h, mode: 2, alpha: 1.0, b_stride: 0 }, (b_u * hs_u + 63) / 64, 1, 1)?;
            vk.barrier();
        }

        // Final norm + batched lm_head GEMM for ALL b verified tokens across row chunks (each <= 112 MiB)
        vk.dispatch(&vk.p_rmsnorm, &[batch_act, &m.final_norm_slab, batch_act], &RmsNormPush { group_size: hs_u, x_off: b_h, w_off: m.final_norm_f32 | 0x8000_0000, y_off: b_norm, eps }, b_u, 1, 1)?;
        vk.barrier();
        let lm_mats: Vec<&MatSlice> = m.lm_chunks.iter().map(|c| &c.mat).collect();
        let lm_had = m.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
        let lm_x = vk.prepare_batch_input(batch_act, batch_q, batch_m, b_norm, b_rot, hs_u, b_u, lm_had, &lm_mats)?;
        for chunk in &m.lm_chunks {
            vk.dispatch_mat_gemm(&chunk.slab, &chunk.mat, None, batch_act, batch_q, batch_m, batch_io, lm_x, logits_io_f32 + chunk.row_start, b_u, cfg.vocab_size as u32)?;
        }

        vk.submit_and_wait()?;
        self.pos += b;
        self.verify_pending_batch = b;
        self.logits_valid = false;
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
        if keep_tokens < 1 || keep_tokens > batch_len {
            return Err(format!(
                "commit_verify invalid keep_tokens={keep_tokens} for batch_len={batch_len}"
            ));
        }
        if self.verify_pending_batch != batch_len {
            return Err(format!(
                "commit_verify called without matching pending verify batch (pending={}, got={batch_len})",
                self.verify_pending_batch
            ));
        }
        self.verify_pending_batch = 0;
        if keep_tokens == batch_len {
            return Ok(());
        }
        let pos0 = self.pos - batch_len;
        // Text verification advances KV slots and rotary positions 1:1, so `rope_delta` stays valid after rollback.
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

    /// Batched multi-token GPU prefill supporting mixed token and image spans (interleaved M-RoPE).
    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(hs)?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let rope0 = self.next_rope_pos()?;
        let (rows, next_rope) = flatten_spans(spans, rope0, true);
        if rows.len() <= 2 {
            for (i, inp) in rows.iter().enumerate() {
                self.forward_row(inp.row, inp.rope, i + 1 == rows.len())?;
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            return Ok(());
        }
        let m = Arc::clone(&self.model);
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs_u = hs as u32;
        let inter = cfg.intermediate_size;
        let inter_u = inter as u32;
        let qkv_dim = cfg.ssm_qkv_dim();
        let qkv_u = qkv_dim as u32;
        let inner = cfg.ssm_inner_size;
        let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_u = kv_dim as u32;
        let eps = cfg.rms_norm_eps;

        // Allocate temporary batched activation buffer (cap 4B models to 64 tok/submit so thermally
        // clamped mobile GPUs never trip Android's ~3.5s KGSL watchdog on 32-layer DeltaNet prefill)
        let default_batch = if cfg.hidden_size >= 2560 { 64 } else { PREFILL_BATCH };
        let batch_cap = std::env::var("AEGON_VK_PREFILL_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(16, PREFILL_BATCH))
            .unwrap_or(default_batch);
        let bmax = rows.len().min(batch_cap);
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
        let max_q_cols = hs.max(inter).max(inner).max(q_dim);
        let b_rot = cur; cur = align16(cur + (bmax * max_q_cols) as u32);
        let rope_words = align16((2 + 3 * bmax) as u32);
        let b_rope = cur; cur = align16(cur + rope_words);

        let batch_act = vk.alloc_buffer(cur as usize * 4, false)?;
        let in_rope_f32 = align16((bmax * hs) as u32);
        let batch_in = vk.alloc_buffer((in_rope_f32 + rope_words) as usize * 4, true)?;
        let batch_q = vk.alloc_buffer(bmax * max_q_cols, false)?;
        let batch_m = vk.alloc_buffer(bmax * (max_q_cols / 32) * 8, false)?;
        let mut h_batch = vec![0.0f32; bmax * hs];
        let mut rope_batch = vec![0.0f32; 2 + 3 * bmax];

        let mut offset = 0usize;
        let res = (|| -> Result<(), String> {
            while offset < rows.len() {
                let b = (rows.len() - offset).min(bmax);
                let b_u = b as u32;
                let is_final_chunk = offset + b == rows.len();
                let pos0 = self.pos;
                if pos0 + b > self.max_ctx {
                    return Err("context length exceeded".into());
                }

                for t in 0..b {
                    let dst = &mut h_batch[t * hs..(t + 1) * hs];
                    match rows[offset + t].row {
                        PrefillRow::Token(tid) => {
                            m.weights.lookup_row_f32("token_embd.weight", tid as usize, dst)?;
                        }
                        PrefillRow::Embed(embed) => {
                            dst.copy_from_slice(embed);
                        }
                    }
                }
                let r0 = rows[offset].rope[0];
                let is_uniform_seq = (0..b).all(|t| rows[offset + t].rope == [r0 + t as u32; 3]);
                let rope_pc_pos = if is_uniform_seq {
                    r0
                } else {
                    rope_batch[0] = (3 * cfg.mrope_sections[1]) as f32;
                    rope_batch[1] = (3 * cfg.mrope_sections[2]) as f32;
                    for t in 0..b {
                        let rp = rows[offset + t].rope;
                        rope_batch[2 + t * 3] = rp[0] as f32;
                        rope_batch[2 + t * 3 + 1] = rp[1] as f32;
                        rope_batch[2 + t * 3 + 2] = rp[2] as f32;
                    }
                    b_rope | 0x8000_0000
                };
                let rope_copy_len = 2 + 3 * b;
                unsafe {
                    ptr::copy_nonoverlapping(h_batch.as_ptr() as *const u8, batch_in.mapped, b * hs * 4);
                    if !is_uniform_seq {
                        let dst = batch_in.mapped.add(in_rope_f32 as usize * 4);
                        ptr::copy_nonoverlapping(rope_batch.as_ptr() as *const u8, dst, rope_copy_len * 4);
                    }
                }

                vk.begin_batch()?;
                vk.cmd_copy(&batch_in, 0, &batch_act, b_h as usize * 4, b * hs * 4);
                if !is_uniform_seq {
                    vk.cmd_copy(
                        &batch_in,
                        in_rope_f32 as usize * 4,
                        &batch_act,
                        b_rope as usize * 4,
                        rope_copy_len * 4,
                    );
                }
                vk.barrier_transfer();

                if !m.layers.is_empty() {
                    let l0 = &m.layers[0];
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.slabs[l0.slab_idx], &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: b_h,
                            w_off: l0.attn_norm_f32 | 0x8000_0000,
                            y_off: b_norm,
                            eps,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                }

                for (l_idx, layer) in m.layers.iter().enumerate() {
                    let slab = &m.slabs[layer.slab_idx];

                    // b_norm already holds rmsnorm(b_h, layer.attn_norm)!
                    match &layer.spec {
                        VkLayerSpec::DeltaNet {
                            qkv, gate, ssm_out,
                            ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                            state_conv_f32, state_s_f32,
                        } => {
                            // Fused FWHT + Q8 quant -> 32x32 tiled DP4A GEMM for qkv & gate + unrotated F32 GEMM for alpha & beta!
                            let in_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, qkv.had_log2, &[qkv, gate])?;
                            vk.dispatch_mat_gemm(slab, qkv, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_qkv, b_u, qkv.rows)?;
                            vk.dispatch_mat_gemm(slab, gate, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_z, b_u, gate.rows)?;
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: n_vh, cols: hs_u,
                                    w_vec4_off: *ssm_alpha_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_alpha,
                                },
                                n_vh, b_u, 1,
                            )?;
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: n_vh, cols: hs_u,
                                    w_vec4_off: *ssm_beta_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_beta,
                                },
                                n_vh, b_u, 1,
                            )?;
                            vk.barrier();

                            // ONE batched Conv1D dispatch + ONE L1/L2-resident batched DeltaNet dispatch for ALL b_u tokens!
                            vk.dispatch(
                                &vk.p_conv_silu,
                                &[&batch_act, slab, &self.state_buf, &batch_act],
                                &ConvSiluPush {
                                    qkv_dim: qkv_u,
                                    in_off: b_qkv,
                                    w_off: *ssm_conv1d_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: b_conv,
                                    batch: b_u,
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
                                    q_off: b_conv,
                                    k_off: b_conv + qk_u,
                                    v_off: b_conv + 2 * qk_u,
                                    z_off: b_z,
                                    alpha_off: b_alpha,
                                    beta_off: b_beta,
                                    ssm_a_off: *ssm_a_f32,
                                    dt_bias_off: *ssm_dt_bias_f32,
                                    ssm_norm_off: *ssm_norm_f32,
                                    state_s_off: *state_s_f32,
                                    y_off: b_attn,
                                    use_sigmoid_gate: 0,
                                    eps,
                                    batch: b_u,
                                    qkv_stride: qkv_u,
                                    z_stride: inner as u32,
                                    ab_stride: n_vh,
                                },
                                n_vh, 1, 1,
                            )?;
                            vk.barrier();

                            // Batched ssm_out GEMM
                            let out_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, ssm_out.cols, b_u, ssm_out.had_log2, &[ssm_out])?;
                            vk.dispatch_mat_gemm(slab, ssm_out, None, &batch_act, &batch_q, &batch_m, &batch_act, out_x, b_o, b_u, ssm_out.rows)?;
                            vk.barrier();
                        }
                        VkLayerSpec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc } => {
                            let kvb = &self.kv_bufs[*kv_buf_idx];
                            let in_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, q.had_log2, &[q, k, v])?;
                            vk.dispatch_mat_gemm(slab, q, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_qkv, b_u, q.rows)?;
                            vk.dispatch_mat_gemm(slab, k, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_k, b_u, k.rows)?;
                            vk.dispatch_mat_gemm(slab, v, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_v, b_u, v.rows)?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_qknorm_rope_q8,
                                &[&batch_act, slab, &batch_act, kvb],
                                &QkNormRopeQ8Push {
                                    n_heads: cfg.num_attention_heads as u32,
                                    n_kv: cfg.num_key_value_heads as u32,
                                    hd: cfg.head_dim as u32,
                                    rope_angles: (cfg.rotary_dim / 2) as u32,
                                    rope_pair_stride: (cfg.rotary_dim / 2) as u32,
                                    rope_denom: cfg.rotary_dim as u32,
                                    q_in_off: b_qkv,
                                    k_in_off: b_k,
                                    v_in_off: b_v,
                                    q_out_off: b_conv,
                                    gate_out_off: b_z,
                                    q_norm_off: *q_norm_f32,
                                    k_norm_off: *k_norm_f32,
                                    kv_k_q8_off: *kv_k_q8,
                                    kv_k_sc_off: *kv_k_sc,
                                    kv_v_q8_off: *kv_v_q8,
                                    kv_v_sc_off: *kv_v_sc,
                                    kv_slot: pos0 as u32,
                                    kv_stride: kv_u,
                                    pos: rope_pc_pos,
                                    rope_theta: cfg.rope_theta,
                                    eps,
                                    norm_v: 0,
                                },
                                (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_attn_q8,
                                &[&batch_act, kvb, &batch_act, &batch_act],
                                &AttnQ8Push {
                                    n_heads: cfg.num_attention_heads as u32,
                                    n_kv: cfg.num_key_value_heads as u32,
                                    hd: cfg.head_dim as u32,
                                    kv_stride: kv_u,
                                    kv_cap: self.max_ctx as u32,
                                    is_sliding: 0,
                                    start_pos: 0,
                                    seq_len: pos0 as u32 + 1,
                                    q_off: b_conv,
                                    k_q8_off: *kv_k_q8,
                                    k_sc_off: *kv_k_sc,
                                    v_q8_off: *kv_v_q8,
                                    v_sc_off: *kv_v_sc,
                                    gate_off: b_z,
                                    out_off: b_attn,
                                    scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                                },
                                cfg.num_attention_heads as u32, b_u, 1,
                            )?;
                            vk.barrier();

                            let o_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, o.cols, b_u, o.had_log2, &[o])?;
                            vk.dispatch_mat_gemm(slab, o, None, &batch_act, &batch_q, &batch_m, &batch_act, o_x, b_o, b_u, o.rows)?;
                            vk.barrier();
                        }
                    }

                    // Fused residual add + post-attention RMSNorm (1 barrier instead of 2!)
                    vk.dispatch(
                        &vk.p_rmsnorm_fuse,
                        &[&batch_act, slab, slab],
                        &RmsNormFusePush {
                            group_size: hs_u,
                            x_off: b_o,
                            h_off: b_h,
                            y_off: b_norm,
                            w1_off: u32::MAX,
                            w2_off: layer.post_attn_norm_f32,
                            eps,
                            x_scale: 1.0,
                            h_scale: 1.0,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                    let mlp_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, layer.ffn_gate.had_log2, &[&layer.ffn_gate, &layer.ffn_up])?;

                    vk.dispatch_mat_gemm(slab, &layer.ffn_gate, None, &batch_act, &batch_q, &batch_m, &batch_act, mlp_x, b_gate, b_u, layer.ffn_gate.rows)?;
                    vk.dispatch_mat_gemm(slab, &layer.ffn_up, None, &batch_act, &batch_q, &batch_m, &batch_act, mlp_x, b_up, b_u, layer.ffn_up.rows)?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: b_u * inter_u, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                        (b_u * inter_u + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                    let down_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_act, b_rot, inter_u, b_u, layer.ffn_down.had_log2, &[&layer.ffn_down])?;

                    vk.dispatch_mat_gemm(slab, &layer.ffn_down, None, &batch_act, &batch_q, &batch_m, &batch_act, down_x, b_o, b_u, layer.ffn_down.rows)?;
                    vk.barrier();

                    let (next_w2_slab, next_w2_off) = if l_idx + 1 < m.layers.len() {
                        let nl = &m.layers[l_idx + 1];
                        (&m.slabs[nl.slab_idx], nl.attn_norm_f32)
                    } else {
                        (slab, u32::MAX)
                    };
                    vk.dispatch(
                        &vk.p_rmsnorm_fuse,
                        &[&batch_act, slab, next_w2_slab],
                        &RmsNormFusePush {
                            group_size: hs_u,
                            x_off: b_o,
                            h_off: b_h,
                            y_off: b_norm,
                            w1_off: u32::MAX,
                            w2_off: next_w2_off,
                            eps,
                            x_scale: 1.0,
                            h_scale: 1.0,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                }

                let logits_io_f32 = self.io_logits_f32;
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
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &batch_act,
                            &self.io_buf,
                            b_norm / 4,
                            logits_io_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                }

                vk.submit_and_wait()?;
                self.pos += b;
                self.verify_pending_batch = 0;
                offset += b;

                if is_final_chunk {
                    unsafe {
                        let src = (self.io_buf.mapped as *const f32).add(logits_io_f32 as usize);
                        ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                    }
                    self.logits_valid = true;
                } else {
                    self.logits_valid = false;
                }
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            Ok(())
        })();

        vk.free_buffer(batch_act);
        vk.free_buffer(batch_in);
        vk.free_buffer(batch_q);
        vk.free_buffer(batch_m);
        res
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let rp = self.next_rope_pos()?;
        self.forward_row(PrefillRow::Token(token_id), [rp; 3], compute_logits)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size as u32;
        let qkv_dim = cfg.ssm_qkv_dim() as u32;
        let inner = cfg.ssm_inner_size as u32;
        let qk_dim = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u32;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u32;
        let eps = cfg.rms_norm_eps;

        // 1. Embedding lookup (or ready image row) -> write into host-visible io_buf[0..hs]
        match row {
            PrefillRow::Token(token_id) => {
                m.weights
                    .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.h_tmp)?;
            }
            PrefillRow::Embed(embed) => {
                self.h_tmp.copy_from_slice(embed);
            }
        }
        let is_uniform_rope = rope[0] == rope[1] && rope[0] == rope[2];
        let rope_pc_pos = if is_uniform_rope {
            rope[0]
        } else {
            self.off_rope | 0x8000_0000
        };
        unsafe {
            ptr::copy_nonoverlapping(
                self.h_tmp.as_ptr() as *const u8,
                self.io_buf.mapped,
                hs as usize * 4,
            );
            if !is_uniform_rope {
                let meta: [f32; 5] = [
                    (3 * cfg.mrope_sections[1]) as f32,
                    (3 * cfg.mrope_sections[2]) as f32,
                    rope[0] as f32,
                    rope[1] as f32,
                    rope[2] as f32,
                ];
                let dst = self.io_buf.mapped.add(self.io_rope_f32 as usize * 4);
                ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, dst, meta.len() * 4);
            }
        }

        // 2. Record ENTIRE forward pass into ONE single Vulkan command buffer!
        vk.begin_batch()?;
        vk.cmd_copy(&self.io_buf, 0, &self.act_buf, self.off_h as usize * 4, hs as usize * 4);
        if !is_uniform_rope {
            vk.cmd_copy(
                &self.io_buf,
                self.io_rope_f32 as usize * 4,
                &self.act_buf,
                self.off_rope as usize * 4,
                5 * 4,
            );
        }
        vk.barrier_transfer();

        // Pre-compute layer 0's pre-attention RMSNorm; subsequent layers fuse it into prior layer's FFN epilogue!
        if !m.layers.is_empty() {
            let l0 = &m.layers[0];
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &m.slabs[l0.slab_idx], &self.act_buf],
                &RmsNormPush {
                    group_size: hs,
                    x_off: self.off_h,
                    w_off: l0.attn_norm_f32,
                    y_off: self.off_norm,
                    eps,
                },
                1, 1, 1,
            )?;
            vk.barrier();
        }

        for (l_idx, layer) in m.layers.iter().enumerate() {
            let slab = &m.slabs[layer.slab_idx];

            match &layer.spec {
                VkLayerSpec::DeltaNet {
                    qkv, gate, ssm_out,
                    ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                    state_conv_f32, state_s_f32,
                } => {
                    let in_x = if qkv.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, hs, qkv.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    vk.dispatch_mat_gemv(
                        slab,
                        qkv,
                        None,
                        &self.act_buf,
                        &self.act_buf,
                        in_x / 4,
                        self.off_qkv,
                        1.0,
                        0,
                    )?;
                    vk.dispatch_mat_gemv(
                        slab,
                        gate,
                        None,
                        &self.act_buf,
                        &self.act_buf,
                        in_x / 4,
                        self.off_z,
                        1.0,
                        0,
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
                            batch: 1,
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
                            batch: 1,
                            qkv_stride: 0,
                            z_stride: 0,
                            ab_stride: 0,
                        },
                        n_vh, 1, 1,
                    )?;
                    vk.barrier();

                    let out_x = if ssm_out.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, ssm_out.cols, ssm_out.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_attn_out
                    };
                    vk.dispatch_mat_gemv(
                        slab,
                        ssm_out,
                        None,
                        &self.act_buf,
                        &self.act_buf,
                        out_x / 4,
                        self.off_o,
                        1.0,
                        0,
                    )?;
                    vk.barrier();
                }
                VkLayerSpec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc } => {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    let in_x = if q.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, hs, q.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    vk.dispatch_mat_gemv(
                        slab,
                        q,
                        None,
                        &self.act_buf,
                        &self.act_buf,
                        in_x / 4,
                        self.off_qkv,
                        1.0,
                        0,
                    )?;
                    vk.dispatch_mat_gemv(
                        slab,
                        k,
                        None,
                        &self.act_buf,
                        &self.act_buf,
                        in_x / 4,
                        self.off_k,
                        1.0,
                        0,
                    )?;
                    vk.dispatch_mat_gemv(
                        slab,
                        v,
                        None,
                        &self.act_buf,
                        &self.act_buf,
                        in_x / 4,
                        self.off_v,
                        1.0,
                        0,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_qknorm_rope_q8,
                        &[&self.act_buf, slab, &self.act_buf, kvb],
                        &QkNormRopeQ8Push {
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
                            kv_k_q8_off: *kv_k_q8,
                            kv_k_sc_off: *kv_k_sc,
                            kv_v_q8_off: *kv_v_q8,
                            kv_v_sc_off: *kv_v_sc,
                            kv_slot: pos as u32,
                            kv_stride: kv_dim,
                            pos: rope_pc_pos,
                            rope_theta: cfg.rope_theta,
                            eps,
                            norm_v: 0,
                        },
                        (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_attn_q8,
                        &[&self.act_buf, kvb, &self.act_buf, &self.act_buf],
                        &AttnQ8Push {
                            n_heads: cfg.num_attention_heads as u32,
                            n_kv: cfg.num_key_value_heads as u32,
                            hd: cfg.head_dim as u32,
                            kv_stride: kv_dim,
                            kv_cap: self.max_ctx as u32,
                            is_sliding: 0,
                            start_pos: 0,
                            seq_len: (pos + 1) as u32,
                            q_off: self.off_conv,
                            k_q8_off: *kv_k_q8,
                            k_sc_off: *kv_k_sc,
                            v_q8_off: *kv_v_q8,
                            v_sc_off: *kv_v_sc,
                            gate_off: self.off_z,
                            out_off: self.off_attn_out,
                            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                        },
                        cfg.num_attention_heads as u32, 1, 1,
                    )?;
                    vk.barrier();

                    let o_x = if o.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, o.cols, o.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_attn_out
                    };
                    vk.dispatch_mat_gemv(
                        slab,
                        o,
                        None,
                        &self.act_buf,
                        &self.act_buf,
                        o_x / 4,
                        self.off_o,
                        1.0,
                        0,
                    )?;
                    vk.barrier();
                }
            }

            // Fused residual add (h += o) + post-attention RMSNorm (1 barrier instead of 2!)
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, slab, slab],
                &RmsNormFusePush {
                    group_size: hs,
                    x_off: self.off_o,
                    h_off: self.off_h,
                    y_off: self.off_norm,
                    w1_off: u32::MAX,
                    w2_off: layer.post_attn_norm_f32,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                1, 1, 1,
            )?;
            vk.barrier();

            let mlp_x = if layer.ffn_gate.had_log2 > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, hs, layer.ffn_gate.had_log2)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_norm
            };
            vk.dispatch_mat_gemv_glu(
                slab,
                &layer.ffn_gate,
                &layer.ffn_up,
                &self.act_buf,
                &self.act_buf,
                mlp_x / 4,
                self.off_mlp_act,
                self.off_mlp_up,
                0,
            )?;
            vk.barrier();

            let down_x = if layer.ffn_down.had_log2 > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, layer.ffn_down.cols, layer.ffn_down.had_log2)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_mlp_act
            };
            vk.dispatch_mat_gemv(
                slab,
                &layer.ffn_down,
                None,
                &self.act_buf,
                &self.act_buf,
                down_x / 4,
                self.off_o,
                1.0,
                0,
            )?;
            vk.barrier();

            // Fused residual add (h += o) + next layer's attn_norm (or final_norm on last layer)!
            let (next_w2_slab, next_w2_off) = if l_idx + 1 < m.layers.len() {
                let nl = &m.layers[l_idx + 1];
                (&m.slabs[nl.slab_idx], nl.attn_norm_f32)
            } else if compute_logits {
                (&m.final_norm_slab, m.final_norm_f32)
            } else {
                (slab, u32::MAX)
            };
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, slab, next_w2_slab],
                &RmsNormFusePush {
                    group_size: hs,
                    x_off: self.off_o,
                    h_off: self.off_h,
                    y_off: self.off_norm,
                    w1_off: u32::MAX,
                    w2_off: next_w2_off,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                1, 1, 1,
            )?;
            vk.barrier();
        }

        let logits_io_f32 = self.io_logits_f32;
        if compute_logits {
            if m.layers.is_empty() {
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
            }

            for chunk in &m.lm_chunks {
                vk.dispatch_mat_gemv(
                    &chunk.slab,
                    &chunk.mat,
                    None,
                    &self.act_buf,
                    &self.io_buf,
                    self.off_norm / 4,
                    logits_io_f32 + chunk.row_start,
                    1.0,
                    0,
                )?;
            }
        }
        let _ = (inner, q_dim);

        vk.submit_and_wait()?;
        self.pos += 1;
        self.verify_pending_batch = 0;

        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(logits_io_f32 as usize);
                ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
            }
            self.logits_valid = true;
        } else {
            self.logits_valid = false;
        }
        Ok(())
    }

    fn ensure_handoff_staging(&mut self, bytes: usize) -> Result<(), String> {
        if let Some(b) = join_host_staging(&mut self.pending_staging) {
            if let Some(old) = self.handoff_staging.replace(b) {
                self.model.vk.free_host_buffer(old);
            }
        }
        if self.handoff_staging.as_ref().is_some_and(|b| b.buf.size >= bytes) {
            return Ok(());
        }
        let alloc_bytes = if let Some(old) = self.handoff_staging.take() {
            let grown = bytes.max(old.buf.size.saturating_mul(2));
            self.model.vk.free_host_buffer(old);
            grown
        } else {
            bytes.saturating_add(bytes / 2).max(bytes)
        };
        let buf = self.model.vk.alloc_host_cached_buffer(alloc_bytes)?;
        self.handoff_staging = Some(buf);
        Ok(())
    }
}

const MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on the padding before each staged tensor (`minStorageBufferOffsetAlignment` <= 256).
const STAGING_ALIGN_SLACK: usize = 256;

#[inline]
fn qwen35_align_up(v: usize, align: usize) -> usize {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

#[inline]
fn qwen35_aligned_kv_subrange(
    q8_word_off: u32,
    sc_word_off: u32,
    sc_words: usize,
    align: u64,
    buf_bytes: usize,
) -> (u64, u64, u32, u32) {
    let byte_start = (q8_word_off as u64) * 4;
    let byte_end = ((sc_word_off as u64) + (sc_words as u64)) * 4;
    let base = byte_start & !(align - 1);
    let range = byte_end.min(buf_bytes as u64).saturating_sub(base).max(4);
    let q8_rel = ((byte_start - base) / 4) as u32;
    let sc_rel = (((sc_word_off as u64) * 4 - base) / 4) as u32;
    (base, range, q8_rel, sc_rel)
}

fn validate_qwen35_handoff(
    cfg: &Qwen35Config,
    max_ctx: usize,
    st: &HandoffState,
) -> Result<(), String> {
    if st.arch != "qwen35" {
        return Err(format!("handoff arch mismatch: expected \"qwen35\", got {:?}", st.arch));
    }
    if st.pos > max_ctx {
        return Err(format!("handoff pos {} exceeds session max_ctx {}", st.pos, max_ctx));
    }
    if (st.pos as i64) + st.rope_delta < 0 {
        return Err(format!("handoff pos {} + rope_delta {} is negative", st.pos, st.rope_delta));
    }
    if cfg.head_dim % 64 != 0 {
        return Err(format!("Qwen3.5 KV handoff requires head_dim % 64 == 0, got {}", cfg.head_dim));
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
    let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
    let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
    for (l, ls) in st.layers.iter().enumerate() {
        if cfg.is_full_attention(l) {
            let LayerState::Kv(kv) = ls else {
                return Err(format!("handoff layer {l}: expected LayerState::Kv for full attention"));
            };
            if kv.n_kv != cfg.num_key_value_heads || kv.head_dim != cfg.head_dim {
                return Err(format!(
                    "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                    kv.n_kv, kv.head_dim, cfg.num_key_value_heads, cfg.head_dim
                ));
            }
            if kv.sliding {
                return Err(format!("handoff layer {l}: Qwen3.5 full-attention layer must be linear (sliding == false)"));
            }
            if st.pos > kv.cap {
                return Err(format!("handoff layer {l}: pos {} exceeds kv.cap {}", st.pos, kv.cap));
            }
            let expected = kv.n_kv * kv.cap * kv.head_dim;
            if kv.k.len() != expected || kv.v.len() != expected {
                return Err(format!(
                    "handoff layer {l}: kv buffer len mismatch (k={}, v={}, expected={expected})",
                    kv.k.len(),
                    kv.v.len()
                ));
            }
        } else {
            let LayerState::Recurrent(r) = ls else {
                return Err(format!("handoff layer {l}: expected LayerState::Recurrent for DeltaNet"));
            };
            if r.conv.len() != conv_len || r.s.len() != s_len {
                return Err(format!(
                    "handoff layer {l}: DeltaNet state len mismatch (conv={}, s={}, expected conv={conv_len}, s={s_len})",
                    r.conv.len(),
                    r.s.len()
                ));
            }
        }
    }
    Ok(())
}

impl KvStateHandoff for Qwen35VulkanSession {
    fn handoff_arch(&self) -> &'static str {
        "qwen35"
    }

    /// Export Qwen3.5 Vulkan state to canonical [`HandoffState`]:
    /// - Full-attention layers: Q8_G32 slot-major (`kv_bufs[i]`: `K_q8 | K_sc | V_q8 | V_sc`)
    ///   dequantized to canonical FP16 head-major `[n_kv][self.max_ctx][head_dim]` (linear).
    /// - Gated DeltaNet layers: bit-exact f32 `memcpy` — Vulkan `vk_conv_silu.comp` stores
    ///   `[(conv_kernel - 1)][qkv_dim]` oldest-row-first and `vk_deltanet.comp` stores
    ///   `[n_v_heads][d_k][d_v]` row-major, both identical to canonical layout.
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd % 64 != 0 {
            return Err(format!("Qwen3.5 KV handoff requires head_dim % 64 == 0, got {hd}"));
        }
        let kv_dim = n_kv * hd;
        let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let src_cap = self.model.max_ctx;
        let dst_cap = self.max_ctx;
        let kv_q8_words = src_cap * (kv_dim / 4);
        let kv_sc_words = src_cap * (kv_dim / 64);
        let pos = self.pos;

        out.arch.clear();
        out.arch.push_str("qwen35");
        out.pos = pos;
        out.rope_delta = self.rope_delta;

        if out.layers.len() != cfg.num_hidden_layers {
            out.layers.clear();
            out.layers.reserve(cfg.num_hidden_layers);
            for l in 0..cfg.num_hidden_layers {
                if cfg.is_full_attention(l) {
                    out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, dst_cap, false)));
                } else {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; conv_len],
                        s: vec![0.0; s_len],
                    }));
                }
            }
        } else {
            for (l, slot) in out.layers.iter_mut().enumerate() {
                if cfg.is_full_attention(l) {
                    match slot {
                        LayerState::Kv(kv) => kv.reshape(n_kv, hd, dst_cap, false),
                        _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, dst_cap, false)),
                    }
                } else {
                    match slot {
                        LayerState::Recurrent(r) => {
                            r.conv.resize(conv_len, 0.0);
                            r.s.resize(s_len, 0.0);
                        }
                        _ => {
                            *slot = LayerState::Recurrent(RecurrentLayerState {
                                conv: vec![0.0; conv_len],
                                s: vec![0.0; s_len],
                            });
                        }
                    }
                }
            }
        }

        enum ExportJob<'a> {
            KvHalf { q8: &'a [u32], sc: &'a [u32], dst: &'a mut [u16] },
            DeltaNet {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let t_cp = std::time::Instant::now();
        let st_f32 = unsafe {
            std::slice::from_raw_parts(self.state_buf.mapped as *const f32, self.model.state_total_f32)
        };
        let mut jobs: Vec<ExportJob<'_>> = Vec::with_capacity(cfg.num_hidden_layers + self.model.num_kv_bufs);

        for (layer, out_slot) in self.model.layers.iter().zip(out.layers.iter_mut()) {
            match (&layer.spec, out_slot) {
                (
                    VkLayerSpec::FullAttn { kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc, .. },
                    LayerState::Kv(kv),
                ) => {
                    if pos > 0 {
                        let raw = unsafe {
                            std::slice::from_raw_parts(
                                self.kv_bufs[*kv_buf_idx].mapped as *const u32,
                                self.model.kv_buf_u32,
                            )
                        };
                        let (kq, ks) = (*kv_k_q8 as usize, *kv_k_sc as usize);
                        let (vq, vs) = (*kv_v_q8 as usize, *kv_v_sc as usize);
                        jobs.push(ExportJob::KvHalf {
                            q8: &raw[kq..kq + kv_q8_words],
                            sc: &raw[ks..ks + kv_sc_words],
                            dst: &mut kv.k,
                        });
                        jobs.push(ExportJob::KvHalf {
                            q8: &raw[vq..vq + kv_q8_words],
                            sc: &raw[vs..vs + kv_sc_words],
                            dst: &mut kv.v,
                        });
                    }
                }
                (
                    VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    let s0 = *state_s_f32 as usize;
                    jobs.push(ExportJob::DeltaNet {
                        conv_src: &st_f32[c0..c0 + conv_len],
                        s_src: &st_f32[s0..s0 + s_len],
                        conv_dst: &mut r.conv,
                        s_dst: &mut r.s,
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ExportJob<'_>| match job {
            ExportJob::KvHalf { q8, sc, dst } => {
                q8g32_to_f16_head_major(q8, sc, n_kv, hd, src_cap, false, dst_cap, false, 0..pos, dst);
            }
            ExportJob::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
                conv_dst.copy_from_slice(conv_src);
                s_dst.copy_from_slice(s_src);
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if n_threads <= 1 {
            for job in jobs {
                run_job(job);
            }
        } else {
            let queue = Mutex::new(jobs);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        while let Some(job) = queue.lock().unwrap().pop() {
                            run_job(job);
                        }
                    });
                }
            });
        }

        if self.logits_valid {
            out.logits.resize(self.logits.len(), 0.0);
            out.logits.copy_from_slice(&self.logits);
        } else {
            out.logits.clear();
        }
        self.last_handoff_phases = HandoffPhaseTimings {
            gpu_ms: 0.0,
            memcpy_ms: t_cp.elapsed().as_secs_f64() * 1e3,
            sync_ms: 0.0,
            used_gpu: false,
        };
        Ok(())
    }

    /// Import canonical [`HandoffState`] into this Vulkan session (requantizing FP16 KV to Q8_G32
    /// and copying DeltaNet f32 state in parallel across layers/K/V). On error `self` is unchanged.
    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        validate_qwen35_handoff(cfg, self.max_ctx, st)?;

        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let kv_dim = n_kv * hd;
        let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let dst_cap = self.model.max_ctx;
        let kv_q8_words = dst_cap * (kv_dim / 4);
        let kv_sc_words = dst_cap * (kv_dim / 64);
        let pos = st.pos;

        enum ImportJob<'a> {
            KvHalf {
                src: &'a [u16],
                src_cap: usize,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
            },
            DeltaNet {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let t_cp = std::time::Instant::now();
        let mut st_rest = unsafe {
            std::slice::from_raw_parts_mut(
                self.state_buf.mapped as *mut f32,
                self.model.state_total_f32,
            )
        };
        let mut st_cursor = 0usize;
        let mut kv_iter = self.kv_bufs.iter_mut();
        let mut jobs: Vec<ImportJob<'_>> = Vec::with_capacity(cfg.num_hidden_layers + self.model.num_kv_bufs);

        for (layer, in_slot) in self.model.layers.iter().zip(st.layers.iter()) {
            match (&layer.spec, in_slot) {
                (
                    VkLayerSpec::FullAttn { kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc, .. },
                    LayerState::Kv(kv),
                ) => {
                    let kb = kv_iter.next().expect("kv_bufs length matches FullAttn layer count");
                    debug_assert_eq!(*kv_k_q8 as usize, 0);
                    debug_assert_eq!(*kv_k_sc as usize, kv_q8_words);
                    debug_assert_eq!(*kv_v_q8 as usize, kv_q8_words + kv_sc_words);
                    debug_assert_eq!(*kv_v_sc as usize, 2 * kv_q8_words + kv_sc_words);
                    if pos > 0 {
                        let raw = unsafe {
                            std::slice::from_raw_parts_mut(kb.mapped as *mut u32, self.model.kv_buf_u32)
                        };
                        let (k_q8, r1) = raw.split_at_mut(kv_q8_words);
                        let (k_sc, r2) = r1.split_at_mut(kv_sc_words);
                        let (v_q8, v_sc) = r2.split_at_mut(kv_q8_words);
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.k,
                            src_cap: kv.cap,
                            q8: k_q8,
                            sc: k_sc,
                        });
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.v,
                            src_cap: kv.cap,
                            q8: v_q8,
                            sc: &mut v_sc[..kv_sc_words],
                        });
                    }
                }
                (
                    VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    let s0 = *state_s_f32 as usize;
                    debug_assert!(c0 >= st_cursor && s0 >= c0 + conv_len);
                    let (_, after_pad1) = st_rest.split_at_mut(c0 - st_cursor);
                    let (conv_dst, after_conv) = after_pad1.split_at_mut(conv_len);
                    let (_, after_pad2) = after_conv.split_at_mut(s0 - (c0 + conv_len));
                    let (s_dst, tail) = after_pad2.split_at_mut(s_len);
                    st_rest = tail;
                    st_cursor = s0 + s_len;
                    jobs.push(ImportJob::DeltaNet {
                        conv_src: &r.conv,
                        s_src: &r.s,
                        conv_dst,
                        s_dst,
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ImportJob<'_>| match job {
            ImportJob::KvHalf { src, src_cap, q8, sc } => {
                f16_head_major_to_q8g32(src, n_kv, hd, src_cap, false, dst_cap, false, 0..pos, q8, sc);
            }
            ImportJob::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
                conv_dst.copy_from_slice(conv_src);
                s_dst.copy_from_slice(s_src);
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if n_threads <= 1 {
            for job in jobs {
                run_job(job);
            }
        } else {
            let queue = Mutex::new(jobs);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        while let Some(job) = queue.lock().unwrap().pop() {
                            run_job(job);
                        }
                    });
                }
            });
        }

        self.pos = pos;
        self.rope_delta = st.rope_delta;
        self.verify_pending_batch = 0;
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        self.last_handoff_phases = HandoffPhaseTimings {
            gpu_ms: 0.0,
            memcpy_ms: t_cp.elapsed().as_secs_f64() * 1e3,
            sync_ms: 0.0,
            used_gpu: false,
        };
        Ok(())
    }

    fn supports_vhf_handoff(&self) -> bool {
        self.model.vk.has_kv_vhf_pipelines()
    }

    fn vhf_layer_specs(&self) -> Option<Vec<Option<VhfLayerSpec>>> {
        let cfg = &self.model.cfg;
        Some(
            (0..cfg.num_hidden_layers)
                .map(|l| {
                    if cfg.is_full_attention(l) {
                        Some(VhfLayerSpec {
                            n_kv: cfg.num_key_value_heads,
                            head_dim: cfg.head_dim,
                            cap: self.max_ctx,
                            sliding: false,
                        })
                    } else {
                        None
                    }
                })
                .collect(),
        )
    }

    fn prepare_vhf_export(&mut self, end_pos: usize, dst_specs: Option<&[Option<VhfLayerSpec>]>) {
        // Only the first handoff needs this; later turns reuse or grow the buffer.
        if self.handoff_staging.is_some() || self.pending_staging.is_some() || !self.model.vk.has_kv_vhf_pipelines() {
            return;
        }
        let _ = dst_specs;
        let cfg = &self.model.cfg;
        let kv_layers = self.model.layers.iter().filter(|l| matches!(l.spec, VkLayerSpec::FullAttn { .. })).count();
        let tensor = cfg.num_key_value_heads * end_pos * cfg.head_dim * 2;
        let recurrent = if self.model.vk.is_uma { self.model.state_total_f32 * 4 } else { 0 };
        let bytes = 2 * kv_layers * (tensor + STAGING_ALIGN_SLACK) + recurrent + STAGING_ALIGN_SLACK;
        self.pending_staging = spawn_host_staging(&self.model.vk, bytes);
    }

    fn export_vhf_with(
        &mut self,
        dst_specs: Option<&[Option<VhfLayerSpec>]>,
        consumer: &mut dyn FnMut(&VhfTransferView<'_>) -> Result<Option<HandoffPhaseTimings>, String>,
    ) -> Result<Option<(HandoffPhaseTimings, u64)>, String> {
        let vk = &self.model.vk;
        if !vk.has_kv_vhf_pipelines() {
            return Ok(None);
        }
        let cfg = &self.model.cfg;
        let num_hidden_layers = cfg.num_hidden_layers;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd == 0 || hd % 64 != 0 {
            return Ok(None);
        }
        if let Some(specs) = dst_specs {
            if specs.len() != num_hidden_layers {
                return Ok(None);
            }
        }
        let pos = self.pos;
        let src_cap = self.model.max_ctx;
        let conv_bytes = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim() * 4;
        let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let state_bytes = self.model.state_total_f32 * 4;

        let align_u64 = vk.min_storage_buffer_offset_alignment.max(4);
        let stage_align = (align_u64 as usize).max(128);
        let max_range = vk.max_storage_buffer_range as u64;
        let kv_tensor_bytes = n_kv * pos * hd * 2;
        if (kv_tensor_bytes as u64) > max_range {
            return Ok(None);
        }
        let sc_words = src_cap * (n_kv * hd / 64);

        struct KvExportPlan {
            kv_buf_idx: usize,
            dst_cap: usize,
            k_byte_off: usize,
            v_byte_off: usize,
            kv_k_sub: (u64, u64, u32, u32),
            kv_v_sub: (u64, u64, u32, u32),
        }

        let mut kv_plans = Vec::with_capacity(self.model.num_kv_bufs);
        let mut cursor = 0usize;
        for (l, layer) in self.model.layers.iter().enumerate() {
            if let VkLayerSpec::FullAttn { kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc, .. } = &layer.spec {
                let dst_cap = match dst_specs.and_then(|s| s[l]) {
                    Some(spec) => {
                        if spec.n_kv != n_kv || spec.head_dim != hd || spec.sliding || pos > spec.cap {
                            return Ok(None);
                        }
                        spec.cap
                    }
                    None => self.max_ctx,
                };
                let kb_sz = self.kv_bufs[*kv_buf_idx].size;
                let kv_k_sub = qwen35_aligned_kv_subrange(*kv_k_q8, *kv_k_sc, sc_words, align_u64, kb_sz);
                let kv_v_sub = qwen35_aligned_kv_subrange(*kv_v_q8, *kv_v_sc, sc_words, align_u64, kb_sz);
                if kv_k_sub.1 > max_range || kv_v_sub.1 > max_range {
                    return Ok(None);
                }
                cursor = qwen35_align_up(cursor, stage_align);
                let k_byte_off = cursor;
                cursor += kv_tensor_bytes;
                cursor = qwen35_align_up(cursor, stage_align);
                let v_byte_off = cursor;
                cursor += kv_tensor_bytes;
                kv_plans.push(KvExportPlan {
                    kv_buf_idx: *kv_buf_idx,
                    dst_cap,
                    k_byte_off,
                    v_byte_off,
                    kv_k_sub,
                    kv_v_sub,
                });
            }
        }

        // On mobile UMA (Adreno), `state_buf` is uncached coherent WC memory; copy it on GPU into
        // our HOST_CACHED staging buffer so CPU reads DeltaNet state at full cached DRAM speed.
        // On discrete GPUs, `state_buf` is already HOST_CACHED system RAM, so borrow directly!
        let copy_dn_via_staging = vk.is_uma && state_bytes > 0;
        let dn_stage_off = if copy_dn_via_staging {
            cursor = qwen35_align_up(cursor, stage_align);
            let off = cursor;
            cursor += state_bytes;
            off
        } else {
            0
        };
        let total_staging_bytes = cursor;

        let mut gpu_ms = 0.0;
        let mut sync_ms = 0.0;

        if total_staging_bytes > 0 {
            self.ensure_handoff_staging(total_staging_bytes)?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let vk = &self.model.vk;
            let t_gpu = std::time::Instant::now();
            let mut batch_open = false;
            let mut batch_bytes = 0usize;

            if pos > 0 && kv_tensor_bytes > 0 {
                let bytes_per_pos = 2 * n_kv * hd * 2;
                let max_pos_per_batch = (MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES / bytes_per_pos.max(1)).max(1);
                for pl in &kv_plans {
                    let kb = &self.kv_bufs[pl.kv_buf_idx];
                    let mut done = 0usize;
                    while done < pos {
                        let rem_pos = pos - done;
                        if batch_open && batch_bytes >= MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES {
                            vk.submit_and_wait()?;
                            batch_open = false;
                            batch_bytes = 0;
                        }
                        let chunk = rem_pos.min(max_pos_per_batch).min(
                            ((MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES.saturating_sub(batch_bytes)) / bytes_per_pos.max(1)).max(1),
                        );
                        if !batch_open {
                            vk.begin_batch()?;
                            batch_open = true;
                        }
                        let (k_base, k_rng, k_q8_rel, k_sc_rel) = pl.kv_k_sub;
                        let (v_base, v_rng, v_q8_rel, v_sc_rel) = pl.kv_v_sub;
                        vk.cmd_kv_export_vhf(
                            kb,
                            k_base,
                            k_rng,
                            &staging.buf,
                            pl.k_byte_off as u64,
                            kv_tensor_bytes as u64,
                            &KvExportVhfPush {
                                q8_off: k_q8_rel,
                                sc_off: k_sc_rel,
                                out_off: 0,
                                n_kv: n_kv as u32,
                                hd: hd as u32,
                                src_cap: src_cap as u32,
                                src_sliding: 0,
                                dst_cap: pl.dst_cap as u32,
                                dst_sliding: 0,
                                dst_head_stride: pos as u32,
                                pos_start: done as u32,
                                pos_count: chunk as u32,
                            },
                        )?;
                        vk.cmd_kv_export_vhf(
                            kb,
                            v_base,
                            v_rng,
                            &staging.buf,
                            pl.v_byte_off as u64,
                            kv_tensor_bytes as u64,
                            &KvExportVhfPush {
                                q8_off: v_q8_rel,
                                sc_off: v_sc_rel,
                                out_off: 0,
                                n_kv: n_kv as u32,
                                hd: hd as u32,
                                src_cap: src_cap as u32,
                                src_sliding: 0,
                                dst_cap: pl.dst_cap as u32,
                                dst_sliding: 0,
                                dst_head_stride: pos as u32,
                                pos_start: done as u32,
                                pos_count: chunk as u32,
                            },
                        )?;
                        batch_bytes += chunk * bytes_per_pos;
                        done += chunk;
                    }
                }
            }

            if copy_dn_via_staging {
                if !batch_open {
                    vk.begin_batch()?;
                    batch_open = true;
                }
                vk.cmd_copy(&self.state_buf, 0, &staging.buf, dn_stage_off, state_bytes);
            }

            if batch_open {
                vk.submit_and_wait()?;
            }
            gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

            let t_sync = std::time::Instant::now();
            vk.invalidate_host_buf(staging, 0, total_staging_bytes)?;
            sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
        }

        let staging_bytes: &[u8] = if total_staging_bytes > 0 {
            let staging = self.handoff_staging.as_ref().unwrap();
            unsafe { std::slice::from_raw_parts(staging.buf.mapped, total_staging_bytes) }
        } else {
            &[]
        };
        let dn_bytes_all: &[u8] = if copy_dn_via_staging {
            &staging_bytes[dn_stage_off..dn_stage_off + state_bytes]
        } else {
            unsafe { std::slice::from_raw_parts(self.state_buf.mapped, state_bytes) }
        };

        let mut layers = Vec::with_capacity(num_hidden_layers);
        let mut kv_plan_iter = kv_plans.iter();
        for layer in &self.model.layers {
            match &layer.spec {
                VkLayerSpec::FullAttn { .. } => {
                    let pl = kv_plan_iter.next().unwrap();
                    layers.push(VhfLayerRef::Kv {
                        n_kv,
                        head_dim: hd,
                        cap: pl.dst_cap,
                        head_stride_slots: pos,
                        live_slots: pos,
                        sliding: false,
                        k: &staging_bytes[pl.k_byte_off..pl.k_byte_off + kv_tensor_bytes],
                        v: &staging_bytes[pl.v_byte_off..pl.v_byte_off + kv_tensor_bytes],
                    });
                }
                VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. } => {
                    let c0 = (*state_conv_f32 as usize) * 4;
                    let s0 = (*state_s_f32 as usize) * 4;
                    layers.push(VhfLayerRef::Recurrent {
                        conv_bytes: &dn_bytes_all[c0..c0 + conv_bytes],
                        s_bytes: &dn_bytes_all[s0..s0 + s_bytes],
                    });
                }
            }
        }

        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        let view = VhfTransferView {
            arch: "qwen35",
            pos,
            rope_delta: self.rope_delta,
            layers: &layers,
            logits,
        };
        let payload_bytes = view.live_payload_bytes();
        let Some(mut imp_phases) = consumer(&view)? else {
            return Ok(None);
        };
        imp_phases.gpu_ms += gpu_ms;
        imp_phases.sync_ms += sync_ms;
        imp_phases.used_gpu = true;
        self.last_handoff_phases = imp_phases;
        Ok(Some((imp_phases, payload_bytes)))
    }

    fn import_vhf(
        &mut self,
        view: &VhfTransferView<'_>,
    ) -> Result<Option<HandoffPhaseTimings>, String> {
        let vk = &self.model.vk;
        if !vk.has_kv_vhf_pipelines() {
            return Ok(None);
        }
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd == 0 || hd % 64 != 0 {
            return Ok(None);
        }

        // Validate completely before mutating session state or GPU buffers.
        if view.arch != "qwen35" {
            return Err(format!("qwen35 vulkan vhf import: arch mismatch {:?} != \"qwen35\"", view.arch));
        }
        if view.pos > self.max_ctx {
            return Err(format!("qwen35 vulkan vhf import: pos {} exceeds max_ctx {}", view.pos, self.max_ctx));
        }
        if (view.pos as i64) + view.rope_delta < 0 {
            return Err(format!(
                "qwen35 vulkan vhf import: pos {} + rope_delta {} is negative",
                view.pos, view.rope_delta
            ));
        }
        if view.layers.len() != cfg.num_hidden_layers {
            return Err(format!(
                "qwen35 vulkan vhf import: layers len {} != expected {}",
                view.layers.len(),
                cfg.num_hidden_layers
            ));
        }
        if !view.logits.is_empty() && view.logits.len() != cfg.vocab_size {
            return Err(format!(
                "qwen35 vulkan vhf import: logits len {} != vocab_size {}",
                view.logits.len(),
                cfg.vocab_size
            ));
        }

        let pos = view.pos;
        let dst_cap = self.model.max_ctx;
        let conv_bytes = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim() * 4;
        let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let align_u64 = vk.min_storage_buffer_offset_alignment.max(4);
        let stage_align = (align_u64 as usize).max(128);
        let max_range = vk.max_storage_buffer_range as u64;
        let kv_tensor_bytes = n_kv * pos * hd * 2;
        if (kv_tensor_bytes as u64) > max_range {
            return Ok(None);
        }
        let sc_words = dst_cap * (n_kv * hd / 64);

        struct KvImportPlan<'a> {
            kv_buf_idx: usize,
            src_cap: usize,
            src_stride: usize,
            k_src: &'a [u8],
            v_src: &'a [u8],
            k_byte_off: usize,
            v_byte_off: usize,
            kv_k_sub: (u64, u64, u32, u32),
            kv_v_sub: (u64, u64, u32, u32),
        }
        struct DnImportPlan<'a> {
            conv_off_bytes: usize,
            s_off_bytes: usize,
            conv_src: &'a [u8],
            s_src: &'a [u8],
        }

        let mut kv_plans = Vec::with_capacity(self.model.num_kv_bufs);
        let mut dn_plans = Vec::with_capacity(cfg.num_hidden_layers);
        let mut cursor = 0usize;

        for (l, (layer, ls)) in self.model.layers.iter().zip(view.layers.iter()).enumerate() {
            match (&layer.spec, ls) {
                (
                    VkLayerSpec::FullAttn { kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc, .. },
                    VhfLayerRef::Kv {
                        n_kv: sn,
                        head_dim: shd,
                        cap,
                        head_stride_slots,
                        live_slots,
                        sliding,
                        k,
                        v,
                    },
                ) => {
                    if *sn != n_kv || *shd != hd {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} kv shape ({sn},{shd}) != ({n_kv},{hd})"
                        ));
                    }
                    if *sliding {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} full-attention must be linear"
                        ));
                    }
                    if pos > *cap || *live_slots < pos || *head_stride_slots < pos {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} pos={pos} exceeds cap={cap}/live={live_slots}/stride={head_stride_slots}"
                        ));
                    }
                    let min_bytes = n_kv * (*head_stride_slots) * hd * 2;
                    if k.len() < min_bytes || v.len() < min_bytes {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} kv bytes ({},{}) < {min_bytes}",
                            k.len(),
                            v.len()
                        ));
                    }
                    let kb_sz = self.kv_bufs[*kv_buf_idx].size;
                    let kv_k_sub = qwen35_aligned_kv_subrange(*kv_k_q8, *kv_k_sc, sc_words, align_u64, kb_sz);
                    let kv_v_sub = qwen35_aligned_kv_subrange(*kv_v_q8, *kv_v_sc, sc_words, align_u64, kb_sz);
                    if kv_k_sub.1 > max_range || kv_v_sub.1 > max_range {
                        return Ok(None);
                    }
                    cursor = qwen35_align_up(cursor, stage_align);
                    let k_byte_off = cursor;
                    cursor += kv_tensor_bytes;
                    cursor = qwen35_align_up(cursor, stage_align);
                    let v_byte_off = cursor;
                    cursor += kv_tensor_bytes;
                    kv_plans.push(KvImportPlan {
                        kv_buf_idx: *kv_buf_idx,
                        src_cap: *cap,
                        src_stride: *head_stride_slots,
                        k_src: k,
                        v_src: v,
                        k_byte_off,
                        v_byte_off,
                        kv_k_sub,
                        kv_v_sub,
                    });
                }
                (
                    VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. },
                    VhfLayerRef::Recurrent { conv_bytes: cb, s_bytes: sb },
                ) => {
                    if cb.len() != conv_bytes || sb.len() != s_bytes {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} DeltaNet bytes ({},{}) != ({conv_bytes},{s_bytes})",
                            cb.len(),
                            sb.len()
                        ));
                    }
                    dn_plans.push(DnImportPlan {
                        conv_off_bytes: (*state_conv_f32 as usize) * 4,
                        s_off_bytes: (*state_s_f32 as usize) * 4,
                        conv_src: cb,
                        s_src: sb,
                    });
                }
                (VkLayerSpec::FullAttn { .. }, _) => {
                    return Err(format!("qwen35 vulkan vhf import: layer {l} expected VhfLayerRef::Kv"));
                }
                (VkLayerSpec::DeltaNet { .. }, _) => {
                    return Err(format!("qwen35 vulkan vhf import: layer {l} expected VhfLayerRef::Recurrent"));
                }
            }
        }

        let total_staging_bytes = cursor;
        let mut phases = HandoffPhaseTimings { used_gpu: true, ..Default::default() };

        // 1. Stage live KV Vhf bytes + run GPU Vhf -> Q8_G32 import shader (if GPU fails, DeltaNet/pos/logits untouched).
        if pos > 0 && total_staging_bytes > 0 {
            self.ensure_handoff_staging(total_staging_bytes)?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let dst_all = unsafe { std::slice::from_raw_parts_mut(staging.buf.mapped, total_staging_bytes) };

            let t_cp = std::time::Instant::now();
            let row_b = hd * 2;
            let copy_head_bytes = pos * row_b;
            struct CopyJob<'a> {
                src: &'a [u8],
                src_stride: usize,
                dst: &'a mut [u8],
            }
            let mut copies = Vec::with_capacity(kv_plans.len() * 2);
            let mut rem = dst_all;
            let mut cur = 0usize;
            for pl in &kv_plans {
                let (_, r0) = rem.split_at_mut(pl.k_byte_off - cur);
                let (k_dst, r1) = r0.split_at_mut(kv_tensor_bytes);
                let (_, r2) = r1.split_at_mut(pl.v_byte_off - (pl.k_byte_off + kv_tensor_bytes));
                let (v_dst, r3) = r2.split_at_mut(kv_tensor_bytes);
                rem = r3;
                cur = pl.v_byte_off + kv_tensor_bytes;
                copies.push(CopyJob { src: pl.k_src, src_stride: pl.src_stride, dst: k_dst });
                copies.push(CopyJob { src: pl.v_src, src_stride: pl.src_stride, dst: v_dst });
            }
            let run_copy = |c: CopyJob<'_>| {
                if n_kv == 1 || c.src_stride == pos {
                    c.dst.copy_from_slice(&c.src[..kv_tensor_bytes]);
                } else {
                    for h in 0..n_kv {
                        let so = h * c.src_stride * row_b;
                        let d_o = h * copy_head_bytes;
                        c.dst[d_o..d_o + copy_head_bytes].copy_from_slice(&c.src[so..so + copy_head_bytes]);
                    }
                }
            };
            let n_threads = if total_staging_bytes >= 2 * 1024 * 1024 {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(4)
                    .min(copies.len().max(1))
            } else {
                1
            };
            if n_threads <= 1 {
                for c in copies {
                    run_copy(c);
                }
            } else {
                let queue = Mutex::new(copies);
                std::thread::scope(|s| {
                    for _ in 0..n_threads {
                        s.spawn(|| {
                            while let Some(c) = queue.lock().unwrap().pop() {
                                run_copy(c);
                            }
                        });
                    }
                });
            }
            phases.memcpy_ms += t_cp.elapsed().as_secs_f64() * 1e3;

            let vk = &self.model.vk;
            let t_sync = std::time::Instant::now();
            vk.flush_host_buf(staging, 0, total_staging_bytes)?;
            phases.sync_ms += t_sync.elapsed().as_secs_f64() * 1e3;

            let t_gpu = std::time::Instant::now();
            let bytes_per_pos = 2 * n_kv * hd * 2;
            let max_pos_per_batch = (MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES / bytes_per_pos.max(1)).max(1);
            let mut batch_open = false;
            let mut batch_bytes = 0usize;
            for pl in &kv_plans {
                let kb = &self.kv_bufs[pl.kv_buf_idx];
                let mut done = 0usize;
                while done < pos {
                    let rem_pos = pos - done;
                    if batch_open && batch_bytes >= MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES {
                        vk.submit_and_wait()?;
                        batch_open = false;
                        batch_bytes = 0;
                    }
                    let chunk = rem_pos.min(max_pos_per_batch).min(
                        ((MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES.saturating_sub(batch_bytes)) / bytes_per_pos.max(1)).max(1),
                    );
                    if !batch_open {
                        vk.begin_batch()?;
                        batch_open = true;
                    }
                    let (k_base, k_rng, k_q8_rel, k_sc_rel) = pl.kv_k_sub;
                    let (v_base, v_rng, v_q8_rel, v_sc_rel) = pl.kv_v_sub;
                    vk.cmd_kv_import_vhf(
                        &staging.buf,
                        pl.k_byte_off as u64,
                        kv_tensor_bytes as u64,
                        kb,
                        k_base,
                        k_rng,
                        &KvImportVhfPush {
                            in_off: 0,
                            q8_off: k_q8_rel,
                            sc_off: k_sc_rel,
                            n_kv: n_kv as u32,
                            hd: hd as u32,
                            src_cap: pl.src_cap as u32,
                            src_sliding: 0,
                            src_head_stride: pos as u32,
                            dst_cap: dst_cap as u32,
                            dst_sliding: 0,
                            pos_start: done as u32,
                            pos_count: chunk as u32,
                        },
                    )?;
                    vk.cmd_kv_import_vhf(
                        &staging.buf,
                        pl.v_byte_off as u64,
                        kv_tensor_bytes as u64,
                        kb,
                        v_base,
                        v_rng,
                        &KvImportVhfPush {
                            in_off: 0,
                            q8_off: v_q8_rel,
                            sc_off: v_sc_rel,
                            n_kv: n_kv as u32,
                            hd: hd as u32,
                            src_cap: pl.src_cap as u32,
                            src_sliding: 0,
                            src_head_stride: pos as u32,
                            dst_cap: dst_cap as u32,
                            dst_sliding: 0,
                            pos_start: done as u32,
                            pos_count: chunk as u32,
                        },
                    )?;
                    batch_bytes += chunk * bytes_per_pos;
                    done += chunk;
                }
            }
            if batch_open {
                vk.submit_and_wait()?;
            }
            phases.gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
        }

        // 2. Direct single-pass memcpy of DeltaNet recurrent state into state_buf (fast WC write on UMA, cached RAM on dGPU).
        if !dn_plans.is_empty() {
            let t_dn = std::time::Instant::now();
            let state_bytes = self.model.state_total_f32 * 4;
            let dst_state = unsafe { std::slice::from_raw_parts_mut(self.state_buf.mapped, state_bytes) };
            for p in &dn_plans {
                dst_state[p.conv_off_bytes..p.conv_off_bytes + conv_bytes].copy_from_slice(p.conv_src);
                dst_state[p.s_off_bytes..p.s_off_bytes + s_bytes].copy_from_slice(p.s_src);
            }
            phases.memcpy_ms += t_dn.elapsed().as_secs_f64() * 1e3;
        }

        self.pos = pos;
        self.rope_delta = view.rope_delta;
        self.verify_pending_batch = 0;
        if view.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(view.logits);
            self.logits_valid = true;
        }
        self.last_handoff_phases = phases;
        Ok(Some(phases))
    }

    fn last_handoff_phases(&self) -> HandoffPhaseTimings {
        self.last_handoff_phases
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
        if let Some(b) = self.verify_q_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_m_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_snap_buf.take() { vk.free_buffer(b); }
        if let Some(b) = join_host_staging(&mut self.pending_staging) { vk.free_host_buffer(b); }
        if let Some(b) = self.handoff_staging.take() { vk.free_host_buffer(b); }
    }
}
