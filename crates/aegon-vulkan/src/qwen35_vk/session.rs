use super::*;

pub(super) const VMAX_BASE: usize = 8;
pub(super) const VMAX_DENSE: usize = 16;

#[inline]
pub(super) fn session_vmax(cfg: &Qwen35Config) -> usize {
    if cfg.moe.is_some() {
        return VMAX_BASE;
    }
    let has_deltanet = (0..cfg.num_hidden_layers).any(|l| cfg.layer_kind(l) == DenseLayerKind::DeltaNet);
    if has_deltanet { VMAX_BASE } else { VMAX_DENSE }
}

pub(super) enum Qwen35OutMode<'a> {
    NoLogits,
    FullLogitsSingle,
    FullLogitsBatch(&'a mut Vec<Vec<f32>>),
    Argmax(&'a mut Vec<u32>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateElemKind {
    F32,
    F16,
    I8,
}

#[derive(Clone, Debug)]
pub struct LayerBufferSlice {
    pub layer: usize,
    pub kind: &'static str,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub elem_kind: StateElemKind,
}

pub struct Qwen35VulkanSession {
    pub model: Arc<Qwen35VulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pub rope_delta: i64,
    pub(super) vmax: usize,
    pub(super) state_buf: Option<VkBuf>,
    pub(super) kv_bufs: Vec<VkBuf>,
    pub(super) kv_q8_words: usize,
    pub(super) kv_sc_words: usize,
    pub(super) kv_buf_u32: usize,
    pub(super) kv_k_q8: u32,
    pub(super) kv_k_sc: u32,
    pub(super) kv_v_q8: u32,
    pub(super) kv_v_sc: u32,
    pub(super) act_buf: VkBuf,
    pub(super) io_buf: VkBuf,
    pub(super) logits_dev_buf: VkBuf,
    pub(super) argmax_val_buf: VkBuf,
    pub(super) argmax_idx_buf: VkBuf,
    pub(super) off_h: u32,
    pub(super) off_norm: u32,
    pub(super) off_qkv: u32,
    pub(super) off_conv: u32,
    pub(super) off_z: u32,
    pub(super) off_k: u32,
    pub(super) off_v: u32,
    pub(super) off_attn_out: u32,
    pub(super) off_o: u32,
    pub(super) off_mlp_act: u32,
    pub(super) off_mlp_up: u32,
    pub(super) off_rot: u32,
    pub(super) moe_meta_buf: Option<VkBuf>,
    pub(super) off_router_logits: u32,
    pub(super) off_moe_mid: u32,
    pub(super) off_moe_mid_rot: u32,
    pub(super) off_moe_out: u32,
    pub(super) moe_ids_u32: u32,
    pub(super) moe_w_f32: u32,
    pub(super) off_fitq_w: u32,
    pub(super) off_fitq_in_rot: u32,
    pub(super) off_fitq_gu: u32,
    pub(super) fitq_chunk_cap: usize,
    pub(super) fitq_ids_io: Option<VkBuf>,
    pub(super) off_dn_replay: u32,
    pub(super) dn_replay_qkv_stride: u32,
    pub(super) dn_replay_ab_stride: u32,
    pub(super) dn_replay_layer_stride: u32,
    pub(super) off_sc_replay: u32,
    pub(super) sc_replay_layer_stride: u32,
    pub(super) off_rope: u32,
    pub(super) io_rope_f32: u32,
    pub(super) io_logits_f32: u32,
    pub(super) io_ids_u32: u32,
    pub(super) io_h_batch_f32: u32,
    pub(super) io_hidden_f32: u32,
    pub(super) verify_io_buf: Option<VkBuf>,
    pub(super) verify_snap_buf: Option<VkBuf>,
    pub(super) verify_pending_batch: usize,
    pub(super) verify_h_tmp: Vec<f32>,
    pub(super) verify_hidden_buf: Vec<f32>,
    pub(super) verify_hidden_rows: usize,
    pub(super) prefill_hidden_window: usize,
    pub(super) prefill_hidden_first_pos: usize,
    pub(super) prefill_hidden_buf: Vec<f32>,
    pub(super) aux_layers: Vec<usize>,
    pub(super) aux_layer_slot: Vec<Option<u32>>,
    pub(super) aux_host_readback: bool,
    pub(super) p_aux_tap: Option<VkPipelineObj>,
    pub(super) aux_verify_dev: Option<VkBuf>,
    pub(super) aux_verify_host_buf: Option<VkBuf>,
    pub(super) aux_verify_host: Vec<f32>,
    pub(super) aux_verify_rows: usize,
    pub(super) handoff_staging: Option<VkHostBuf>,
    pub(super) bounded_moe: Option<Qwen35BoundedSessionState>,
    pub(super) prewarm_wait_pending: bool,
    pub(super) logits_valid: bool,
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
        let inner = cfg.ssm_inner_size;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let state_bytes = model.state_total_f32 * 4;
        let kv_q8_words = effective_ctx * (kv_dim / 4);
        let kv_sc_words = effective_ctx * (kv_dim / 64);
        let kv_buf_u32 = 2 * (kv_q8_words + kv_sc_words);
        let kv_k_q8 = 0u32;
        let kv_k_sc = kv_q8_words as u32;
        let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
        let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
        let kv_bytes = kv_buf_u32 * 4;
        if model.num_kv_bufs > 0 && kv_bytes > model.vk.max_storage_buffer_range as usize {
            return Err(format!(
                "KV buffer size {} bytes at max_ctx={effective_ctx} exceeds maxStorageBufferRange {}",
                kv_bytes, model.vk.max_storage_buffer_range
            ));
        }

        let host_vis_state = model.vk.is_uma;
        let state_buf = if state_bytes > 0 {
            Some(model.vk.alloc_buffer(state_bytes, host_vis_state)?)
        } else {
            None
        };
        let mut kv_bufs = Vec::with_capacity(model.num_kv_bufs);
        for _ in 0..model.num_kv_bufs {
            let kb = model.vk.alloc_buffer(kv_bytes.max(256), host_vis_state)?;
            kv_bufs.push(kb);
        }
        if host_vis_state {
            if let Some(sb) = &state_buf {
                unsafe { ptr::write_bytes(sb.mapped, 0, state_bytes) };
            }
            for kb in &kv_bufs {
                unsafe { ptr::write_bytes(kb.mapped, 0, kv_bytes) };
            }
        } else {
            let mut to_zero: Vec<(&VkBuf, usize)> = Vec::with_capacity(1 + kv_bufs.len());
            if let Some(sb) = &state_buf {
                to_zero.push((sb, state_bytes));
            }
            for kb in &kv_bufs {
                if kv_bytes > 0 {
                    to_zero.push((kb, kv_bytes));
                }
            }
            if !to_zero.is_empty() {
                model.vk.fill_zero_sync(&to_zero)?;
            }
        }

        let vmax = session_vmax(cfg);
        let has_shortconv = model.layers.iter().any(|l| matches!(l.spec, VkLayerSpec::ShortConv { .. }));
        let has_head_gate = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h = cur; cur = align16(cur + (vmax * hs) as u32);
        let off_norm = cur; cur = align16(cur + (vmax * hs) as u32);
        let off_qkv = cur; cur = align16(cur + (vmax * qkv_dim.max(cfg.attn_q_rows()).max(if has_shortconv { 3 * hs } else { 0 })) as u32);
        let off_conv = cur; cur = align16(cur + (vmax * qkv_dim.max(q_dim)) as u32);
        let off_z = cur; cur = align16(cur + (vmax * inner.max(if cfg.gated_attention { q_dim } else { 0 }).max(if has_head_gate { cfg.num_attention_heads } else { 0 })) as u32);
        let off_k = cur; cur = align16(cur + (vmax * kv_dim) as u32);
        let off_v = cur; cur = align16(cur + (vmax * kv_dim) as u32);
        let off_attn_out = cur; cur = align16(cur + (vmax * q_dim.max(inner).max(if has_shortconv { hs } else { 0 })) as u32);
        let off_o = cur; cur = align16(cur + (vmax * hs) as u32);
        let moe_shared_inter = cfg.moe.as_ref().map(|m| m.shared_intermediate).unwrap_or(0);
        let mlp_inter = inter.max(moe_shared_inter);
        let off_mlp_act = cur; cur = align16(cur + (vmax * mlp_inter) as u32);
        let off_mlp_up = cur; cur = align16(cur + (vmax * mlp_inter) as u32);
        let max_rot = hs.max(mlp_inter).max(q_dim).max(inner).max(16);
        let off_rot = cur; cur = align16(cur + (vmax * max_rot) as u32);

        let (moe_meta_buf, off_router_logits, off_moe_mid, off_moe_mid_rot, off_moe_out, moe_ids_u32, moe_w_f32, off_fitq_w, off_fitq_in_rot, off_fitq_gu, fitq_chunk_cap) =
            if let Some(moe) = &cfg.moe {
                let r_off = cur;
                cur = align16(cur + (vmax * moe.num_experts) as u32);
                let mid_off = cur;
                cur = align16(cur + (vmax * moe.top_k * moe.expert_intermediate) as u32);
                let mid_rot_off = if model.any_moe_down_had {
                    let o = cur;
                    cur = align16(cur + (vmax * moe.top_k * moe.expert_intermediate) as u32);
                    o
                } else {
                    mid_off
                };
                let out_off = cur;
                cur = align16(cur + (vmax * moe.top_k * hs) as u32);
                let (fw, fir, fgu, fcap) = if model.is_fitq_moe {
                    let cap = moe.top_k.max(16);
                    let w_o = cur;
                    cur = align16(cur + (vmax * moe.top_k) as u32);
                    let ir_o = cur;
                    cur = align16(cur + (cap * hs) as u32);
                    let gu_o = cur;
                    cur = align16(cur + (cap * 2 * moe.expert_intermediate) as u32);
                    (w_o, ir_o, gu_o, cap)
                } else {
                    (0, 0, 0, 0)
                };
                let ids_off = 0u32;
                let w_off = align16((vmax * moe.top_k) as u32);
                let meta_words = align16(w_off + (vmax * moe.top_k) as u32).max(64);
                let buf = model.vk.alloc_buffer(meta_words as usize * 4, false)?;
                (Some(buf), r_off, mid_off, mid_rot_off, out_off, ids_off, w_off, fw, fir, fgu, fcap)
            } else {
                (None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            };

        let dn_layers = model.layers.iter().filter(|l| matches!(l.spec, VkLayerSpec::DeltaNet { .. })).count();
        let dn_replay_qkv_stride = align16((vmax * qkv_dim) as u32);
        let dn_replay_ab_stride = align16((vmax * cfg.ssm_num_v_heads) as u32);
        let dn_replay_layer_stride = dn_replay_qkv_stride + 2 * dn_replay_ab_stride;
        let off_dn_replay = cur;
        cur = align16(cur + (dn_layers as u32) * dn_replay_layer_stride);
        let sc_layers = model.layers.iter().filter(|l| matches!(l.spec, VkLayerSpec::ShortConv { .. })).count();
        let sc_replay_layer_stride = align16((vmax * hs) as u32);
        let off_sc_replay = cur;
        cur = align16(cur + (sc_layers as u32) * sc_replay_layer_stride);
        let off_rope = cur; cur = align16(cur + 16);

        let act_buf = model.vk.alloc_buffer(cur as usize * 4, false)?;
        let io_logits_f32 = align16(hs as u32);
        let io_ids_u32 = align16(io_logits_f32 + cfg.vocab_size as u32);
        let io_h_batch_f32 = align16(io_ids_u32 + vmax.max(16) as u32);
        let io_hidden_f32 = align16(io_h_batch_f32 + (vmax * hs) as u32);
        let io_rope_f32 = align16(io_hidden_f32 + (vmax * hs) as u32);
        let io_total_f32 = align16(io_rope_f32 + 16) as usize;
        let io_buf = model.vk.alloc_buffer(io_total_f32 * 4, true)?;
        let logits_dev_buf = model.vk.alloc_buffer(vmax * cfg.vocab_size * 4, false)?;
        let argmax_val_buf = model.vk.alloc_buffer(vmax * 256 * 4, false)?;
        let argmax_idx_buf = model.vk.alloc_buffer(vmax * 256 * 4, false)?;
        let fitq_ids_io = if model.is_fitq_moe && model.moe_mode == Qwen35MoeMode::AegonResident {
            let top_k = cfg.moe.as_ref().map_or(1, |m| m.top_k);
            Some(model.vk.alloc_buffer((vmax * top_k).max(64) * 4, true)?)
        } else {
            None
        };

        let bounded_moe = if let Some(bdata) = model.bounded_moe.as_ref() {
            let moe_meta_bytes = moe_meta_buf.as_ref().map_or(0, |b| b.size) as u64;
            let trunk_pinned = model.device_bytes() as u64
                + act_buf.size as u64
                + io_buf.size as u64
                + logits_dev_buf.size as u64
                + argmax_val_buf.size as u64
                + argmax_idx_buf.size as u64
                + moe_meta_bytes
                + VK_CONTEXT_SCRATCH_BYTES;
            let kv_pinned = state_bytes as u64
                + (model.num_kv_bufs as u64).saturating_mul(kv_bytes.max(256) as u64);
            match Qwen35BoundedSessionState::new(
                Arc::clone(&model.vk),
                &model.weights,
                cfg,
                bdata,
                trunk_pinned,
                kv_pinned,
                vmax,
            ) {
                Ok(bs) => Some(bs),
                Err(e) => {
                    if let Some(sb) = state_buf {
                        model.vk.free_buffer(sb);
                    }
                    for kb in kv_bufs {
                        model.vk.free_buffer(kb);
                    }
                    if let Some(mm) = moe_meta_buf {
                        model.vk.free_buffer(mm);
                    }
                    model.vk.free_buffer(act_buf);
                    model.vk.free_buffer(io_buf);
                    model.vk.free_buffer(logits_dev_buf);
                    model.vk.free_buffer(argmax_val_buf);
                    model.vk.free_buffer(argmax_idx_buf);
                    if let Some(fi) = fitq_ids_io {
                        model.vk.free_buffer(fi);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            rope_delta: 0,
            vmax,
            state_buf,
            kv_bufs,
            kv_q8_words,
            kv_sc_words,
            kv_buf_u32,
            kv_k_q8,
            kv_k_sc,
            kv_v_q8,
            kv_v_sc,
            act_buf,
            io_buf,
            logits_dev_buf,
            argmax_val_buf,
            argmax_idx_buf,
            off_h,
            off_norm,
            off_qkv,
            off_conv,
            off_z,
            off_k,
            off_v,
            off_attn_out,
            off_o,
            off_mlp_act,
            off_mlp_up,
            off_rot,
            moe_meta_buf,
            off_router_logits,
            off_moe_mid,
            off_moe_mid_rot,
            off_moe_out,
            moe_ids_u32,
            moe_w_f32,
            off_fitq_w,
            off_fitq_in_rot,
            off_fitq_gu,
            fitq_chunk_cap,
            fitq_ids_io,
            off_dn_replay,
            dn_replay_qkv_stride,
            dn_replay_ab_stride,
            dn_replay_layer_stride,
            off_sc_replay,
            sc_replay_layer_stride,
            off_rope,
            io_rope_f32,
            io_logits_f32,
            io_ids_u32,
            io_h_batch_f32,
            io_hidden_f32,
            verify_io_buf: None,
            verify_snap_buf: None,
            verify_pending_batch: 0,
            verify_h_tmp: vec![0.0f32; vmax * hs],
            verify_hidden_buf: vec![0.0f32; vmax * hs],
            verify_hidden_rows: 0,
            prefill_hidden_window: 0,
            prefill_hidden_first_pos: 0,
            prefill_hidden_buf: Vec::new(),
            aux_layers: Vec::new(),
            aux_layer_slot: Vec::new(),
            aux_host_readback: true,
            p_aux_tap: None,
            aux_verify_dev: None,
            aux_verify_host_buf: None,
            aux_verify_host: Vec::new(),
            aux_verify_rows: 0,
            handoff_staging: None,
            prewarm_wait_pending: bounded_moe.is_some()
                && aegon_core::moe_ram_tier::prewarm_wait_from_env(),
            bounded_moe,
            logits_valid: false,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn wait_prewarm_done(&mut self) -> Option<aegon_core::moe_ram_tier::PrewarmStats> {
        self.prewarm_wait_pending = false;
        self.bounded_moe
            .as_mut()
            .map(|bs| bs.expert_cache.wait_prewarm_done())
    }

    #[inline]
    pub fn prewarm_wait_pending(&self) -> bool {
        self.prewarm_wait_pending
    }

    pub fn wait_prewarm_if_pending(&mut self) {
        if self.prewarm_wait_pending {
            let _ = self.wait_prewarm_done();
        }
    }

    pub fn reset(&mut self) {
        if let Some(bs) = &mut self.bounded_moe {
            let _prewarm_guard = bs.expert_cache.enter_foreground();
            bs.expert_cache.cancel_all_prefetches();
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.verify_pending_batch = 0;
        self.verify_hidden_rows = 0;
        self.aux_verify_rows = 0;
        self.prefill_hidden_first_pos = 0;
        self.prefill_hidden_buf.clear();
        self.logits_valid = false;
        self.logits.fill(0.0);
        let state_bytes = self.model.state_total_f32 * 4;
        let kv_bytes = self.kv_buf_u32 * 4;
        if self.model.vk.is_uma {
            if let Some(sb) = &self.state_buf {
                unsafe { ptr::write_bytes(sb.mapped, 0, state_bytes) };
            }
            for kb in &self.kv_bufs {
                unsafe { ptr::write_bytes(kb.mapped, 0, kv_bytes) };
            }
        } else {
            let mut to_zero: Vec<(&VkBuf, usize)> = Vec::with_capacity(1 + self.kv_bufs.len());
            if let Some(sb) = &self.state_buf {
                to_zero.push((sb, state_bytes));
            }
            for kb in &self.kv_bufs {
                if kv_bytes > 0 {
                    to_zero.push((kb, kv_bytes));
                }
            }
            if !to_zero.is_empty() {
                let _ = self.model.vk.fill_zero_sync(&to_zero);
            }
        }
    }

    #[inline]
    pub(super) fn next_rope_pos(&self) -> Result<u32, String> {
        let p = self.pos as i64 + self.rope_delta;
        if p < 0 {
            return Err(format!("invalid negative rotary position {p}"));
        }
        Ok(p as u32)
    }

    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        batch_len >= 1 && batch_len <= self.vmax && self.pos + batch_len <= self.max_ctx
    }

    pub fn forward_verify_batch(&mut self, tokens: &[u32], out_logits: &mut Vec<Vec<f32>>) -> Result<(), String> {
        self.run_forward_batch(tokens, Qwen35OutMode::FullLogitsBatch(out_logits), true)
    }

    pub fn forward_verify_argmax(&mut self, tokens: &[u32], out_ids: &mut Vec<u32>) -> Result<(), String> {
        self.run_forward_batch(tokens, Qwen35OutMode::Argmax(out_ids), true)
    }

    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        let mut ids = Vec::with_capacity(1);
        self.run_forward_batch(&[token_id], Qwen35OutMode::Argmax(&mut ids), false)?;
        Ok(ids[0])
    }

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
        self.pos = pos0 + keep_tokens;
        if let (Some(state_buf), Some(sb)) = (self.state_buf.as_mut(), self.verify_snap_buf.as_mut()) {
            std::mem::swap(state_buf, sb);
            if keep_tokens > 1 {
                let m = &self.model;
                let cfg = &m.cfg;
                let vk = &m.vk;
                let hs_u = cfg.hidden_size as u32;
                let qkv_u = cfg.ssm_qkv_dim() as u32;
                let inner_u = cfg.ssm_inner_size as u32;
                let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
                let n_vh = cfg.ssm_num_v_heads as u32;
                let replay_n = (keep_tokens - 1) as u32;
                vk.begin_batch()?;
                let mut dn_idx = 0u32;
                let mut sc_idx = 0u32;
                for layer in &m.layers {
                    match &layer.spec {
                        VkLayerSpec::DeltaNet {
                            ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                            state_conv_f32, state_s_f32, ..
                        } => {
                            let slab = &m.slabs[layer.attn_slab_idx];
                            let qkv_off = self.off_dn_replay + dn_idx * self.dn_replay_layer_stride;
                            let alpha_off = qkv_off + self.dn_replay_qkv_stride;
                            let beta_off = alpha_off + self.dn_replay_ab_stride;
                            dn_idx += 1;

                            vk.dispatch(
                                &vk.p_conv_silu_verify,
                                &[&self.act_buf, slab, state_buf, &self.act_buf, state_buf],
                                &ConvSiluVerifyPush {
                                    qkv_dim: qkv_u,
                                    in_off: qkv_off + qkv_u,
                                    w_off: *ssm_conv1d_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: self.off_conv,
                                    batch: replay_n,
                                    save_snap: 0,
                                },
                                qkv_u.div_ceil(64), 1, 1,
                            )?;
                            vk.barrier();
                            let mut t_off = 0u32;
                            while t_off < replay_n {
                                let chunk = (replay_n - t_off).min(4);
                                vk.dispatch(
                                    &vk.p_deltanet_verify,
                                    &[&self.act_buf, slab, state_buf, &self.act_buf, state_buf],
                                    &DeltaNetVerifyPush {
                                        n_kh: cfg.ssm_num_k_heads as u32,
                                        n_vh,
                                        d_k: cfg.ssm_state_size as u32,
                                        d_v: cfg.ssm_v_head_dim() as u32,
                                        q_off: self.off_conv + t_off * qkv_u,
                                        k_off: self.off_conv + qk_u + t_off * qkv_u,
                                        v_off: self.off_conv + 2 * qk_u + t_off * qkv_u,
                                        z_off: self.off_z,
                                        alpha_off: alpha_off + (1 + t_off) * n_vh,
                                        beta_off: beta_off + (1 + t_off) * n_vh,
                                        ssm_a_off: *ssm_a_f32,
                                        dt_bias_off: *ssm_dt_bias_f32,
                                        ssm_norm_off: *ssm_norm_f32,
                                        state_s_off: *state_s_f32,
                                        y_off: self.off_attn_out,
                                        use_sigmoid_gate: 0,
                                        eps: cfg.rms_norm_eps,
                                        batch: chunk,
                                        qkv_stride: qkv_u,
                                        z_stride: inner_u,
                                        ab_stride: n_vh,
                                        flags: 2,
                                    },
                                    n_vh, 1, 1,
                                )?;
                                vk.barrier();
                                t_off += chunk;
                            }
                        }
                        VkLayerSpec::ShortConv { conv_w_f32, kernel, state_conv_f32, .. } => {
                            let slab = &m.slabs[layer.attn_slab_idx];
                            let u_off = self.off_sc_replay + sc_idx * self.sc_replay_layer_stride;
                            sc_idx += 1;
                            vk.dispatch(
                                &vk.p_shortconv,
                                &[&self.act_buf, slab, state_buf, &self.act_buf, state_buf],
                                &ShortConvPush {
                                    hs: hs_u,
                                    kernel: *kernel,
                                    in_off: u_off + hs_u,
                                    w_off: *conv_w_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: self.off_attn_out,
                                    u_save_off: u32::MAX,
                                    batch: replay_n,
                                    flags: 2,
                                },
                                hs_u.div_ceil(64), 1, 1,
                            )?;
                        }
                        VkLayerSpec::FullAttn { .. } => {}
                    }
                }
                vk.submit_and_wait()?;
            }
        }
        Ok(())
    }

    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.prefill_spans_with_aux(spans, None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], aux_sink)
    }

    #[inline]
    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    pub fn set_aux_host_readback(&mut self, enable: bool) {
        self.aux_host_readback = enable;
        if !enable {
            if let Some(b) = self.aux_verify_host_buf.take() {
                self.model.vk.free_buffer(b);
            }
            self.aux_verify_host.clear();
        }
    }

    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let vk = &self.model.vk;
        let cfg = &self.model.cfg;
        if layers.is_empty() {
            self.aux_layers.clear();
            self.aux_layer_slot.clear();
            self.aux_verify_rows = 0;
            self.aux_verify_host.clear();
            if let Some(b) = self.aux_verify_dev.take() {
                vk.free_buffer(b);
            }
            if let Some(b) = self.aux_verify_host_buf.take() {
                vk.free_buffer(b);
            }
            if let Some(p) = self.p_aux_tap.take() {
                vk.destroy_compute_pipeline(p);
            }
            return Ok(());
        }
        let mut slots = vec![None; cfg.num_hidden_layers];
        for (slot, &l) in layers.iter().enumerate() {
            if l >= cfg.num_hidden_layers {
                return Err(format!(
                    "aux hidden layer {l} out of range (num_hidden_layers={})",
                    cfg.num_hidden_layers
                ));
            }
            if slots[l].is_some() {
                return Err(format!("duplicate aux hidden layer index {l}"));
            }
            slots[l] = Some(slot as u32);
        }
        let need_bytes = self.vmax * layers.len() * cfg.hidden_size * 4;
        if self.p_aux_tap.is_none() {
            self.p_aux_tap = Some(vk.create_compute_pipeline(
                SPV_AUX_TAP,
                2,
                std::mem::size_of::<AuxTapPush>() as u32,
            )?);
        }
        if self.aux_verify_dev.as_ref().is_none_or(|b| b.size < need_bytes) {
            if let Some(old) = self.aux_verify_dev.take() {
                vk.free_buffer(old);
            }
            self.aux_verify_dev = Some(vk.alloc_buffer(need_bytes, false)?);
        }
        if self.aux_verify_host_buf.as_ref().is_some_and(|b| b.size < need_bytes)
            && let Some(old) = self.aux_verify_host_buf.take()
        {
            vk.free_buffer(old);
        }
        self.aux_layers = layers.to_vec();
        self.aux_layer_slot = slots;
        self.aux_verify_rows = 0;
        Ok(())
    }

    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        let stride = self.aux_layers.len() * self.model.cfg.hidden_size;
        if self.aux_layers.is_empty()
            || row >= self.aux_verify_rows
            || self.aux_verify_host.len() < (row + 1) * stride
        {
            return &[];
        }
        &self.aux_verify_host[row * stride..(row + 1) * stride]
    }

    pub fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        if self.aux_layers.is_empty() || self.aux_verify_rows == 0 {
            return None;
        }
        let dev = self.aux_verify_dev.as_ref()?;
        Some(AuxHiddenDeviceView {
            handle: dev.buffer,
            byte_offset: 0,
            row_stride_bytes: self.aux_layers.len() * self.model.cfg.hidden_size * 4,
            rows: self.aux_verify_rows,
            dtype: AuxHiddenDtype::F32,
        })
    }

    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        assert!(
            row < self.verify_hidden_rows,
            "verify_hidden row {row} out of range (last step had {} rows)",
            self.verify_hidden_rows
        );
        &self.verify_hidden_buf[row * hs..(row + 1) * hs]
    }

    pub fn set_prefill_hidden_window(&mut self, n: usize) {
        self.prefill_hidden_window = n;
        if n == 0 {
            self.prefill_hidden_buf.clear();
            self.prefill_hidden_first_pos = 0;
        }
    }

    pub fn prefill_hidden(&self) -> (usize, &[f32]) {
        (self.prefill_hidden_first_pos, &self.prefill_hidden_buf)
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let rp = self.next_rope_pos()?;
        self.forward_row(PrefillRow::Token(token_id), [rp; 3], compute_logits)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool) -> Result<(), String> {
        let mode = if compute_logits {
            Qwen35OutMode::FullLogitsSingle
        } else {
            Qwen35OutMode::NoLogits
        };
        self.run_forward_rows(&[row], rope, mode, false)
    }
}

impl Drop for Qwen35VulkanSession {
    fn drop(&mut self) {
        let vk = &self.model.vk;
        if let Some(mut bs) = self.bounded_moe.take() {
            bs.destroy_buffers(vk);
        }
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
        if let Some(b1) = self.state_buf.take()
            && b1.buffer != 0 { vk.free_buffer(b1); }
        let b2 = std::mem::replace(&mut self.act_buf, z());
        let b3 = std::mem::replace(&mut self.io_buf, z());
        let b4 = std::mem::replace(&mut self.logits_dev_buf, z());
        let b5 = std::mem::replace(&mut self.argmax_val_buf, z());
        let b6 = std::mem::replace(&mut self.argmax_idx_buf, z());
        for kb in self.kv_bufs.drain(..) { vk.free_buffer(kb); }
        if b2.buffer != 0 { vk.free_buffer(b2); }
        if b3.buffer != 0 { vk.free_buffer(b3); }
        if b4.buffer != 0 { vk.free_buffer(b4); }
        if b5.buffer != 0 { vk.free_buffer(b5); }
        if b6.buffer != 0 { vk.free_buffer(b6); }
        if let Some(b) = self.moe_meta_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.fitq_ids_io.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_io_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_snap_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.aux_verify_dev.take() { vk.free_buffer(b); }
        if let Some(b) = self.aux_verify_host_buf.take() { vk.free_buffer(b); }
        if let Some(p) = self.p_aux_tap.take() { vk.destroy_compute_pipeline(p); }
        if let Some(b) = self.handoff_staging.take() { vk.free_host_buffer(b); }
    }
}
