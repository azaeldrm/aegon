//! Buffers for batched prefill and verify, and small per-step types.

use super::*;

#[derive(Clone)]
pub(super) struct PleState {
    pub(super) prev_tokens: [u32; 2],
    pub(super) conv_hist: Vec<f32>,
    pub(super) ring_pos: usize,
    pub(super) state_len: usize,
    pub(super) dilation: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LogitsMode {
    None,
    LastOnly,
    All,
}

pub(super) struct VkExpertGroup {
    pub(super) a_start: u32,
    pub(super) m: u32,
    pub(super) slab_idx: usize,
    pub(super) byte_off: usize,
    pub(super) dtype: ExpertDType,
}

pub(super) struct BatchWorkspace {
    pub(super) bmax: usize,
    pub(super) act_buf: VkBuf,
    pub(super) q_buf: VkBuf,
    pub(super) m_buf: VkBuf,
    pub(super) meta_buf: VkBuf,
    pub(super) io_buf: VkBuf,
    // f32 offsets in act_buf
    pub(super) off_h_streams: u32,
    pub(super) off_hc_norm: u32,
    pub(super) off_hc_down_inj: u32,
    pub(super) off_hc_down_act: u32,
    pub(super) off_hc_inj: u32,
    pub(super) off_hc_up: u32,
    pub(super) off_mixed: u32,
    pub(super) off_sublayer: u32,
    pub(super) off_qkv_gate: u32,
    pub(super) off_beta_alpha: u32,
    pub(super) off_conv: u32,
    pub(super) off_z: u32,
    pub(super) off_k: u32,
    pub(super) off_v: u32,
    pub(super) off_attn_out: u32,
    pub(super) off_sh_gate: u32,
    pub(super) off_sh_up: u32,
    pub(super) off_sh_act: u32,
    pub(super) off_moe_acc: u32,
    pub(super) off_exp_gate: u32,
    pub(super) off_exp_up: u32,
    pub(super) off_exp_act: u32,
    pub(super) off_exp_down: u32,
    pub(super) off_rot: u32,
    pub(super) off_exp_in_rot: u32,
    // uvec4 / vec2 offsets in q_buf / m_buf
    pub(super) q_trunk_u4: u32,
    pub(super) q_exp_in_u4: u32,
    pub(super) q_exp_act_u4: u32,
    pub(super) m_trunk_v2: u32,
    pub(super) m_exp_in_v2: u32,
    pub(super) m_exp_act_v2: u32,
    // u32 offsets in meta_buf (and io_buf + io_meta_u32)
    pub(super) meta_sh_u32: u32,
    pub(super) meta_assign_tok_u32: u32,
    pub(super) meta_tok_idx_u32: u32,
    pub(super) meta_tok_w_u32: u32,
    pub(super) meta_total_bytes: usize,
    // f32/u32 offsets in io_buf
    pub(super) io_h_streams_f32: u32,
    pub(super) io_router_f32: u32,
    pub(super) io_shdot_f32: u32,
    pub(super) io_hidden_f32: u32,
    pub(super) io_meta_u32: u32,
    pub(super) io_logits_f32: u32,
}

impl BatchWorkspace {
    pub(super) fn new(
        model: &Qwen4MoeVulkanModel,
        bmax: usize,
        has_logits: bool,
        full_hidden_io: bool,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;
        let moe_inter = cfg.moe_intermediate_size;
        let top_k = cfg.num_experts_per_tok;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h_streams = cur; cur = align16(cur + (bmax * hc_hs) as u32);
        let off_hc_norm = cur; cur = align16(cur + (bmax * hc_hs) as u32);
        let off_hc_down_inj = cur; cur = align16(cur + (bmax * (lr + hc)) as u32);
        let off_hc_down_act = cur; cur = align16(cur + (bmax * lr) as u32);
        let off_hc_inj = cur; cur = align16(cur + (bmax * hc).max(16) as u32);
        let off_hc_up = cur; cur = align16(cur + (bmax * hc_hs) as u32);
        let off_mixed = cur; cur = align16(cur + (bmax * hs) as u32);
        let off_sublayer = cur; cur = align16(cur + (bmax * hs) as u32);
        let off_qkv_gate = cur; cur = align16(cur + (bmax * (qkv_dim + inner).max(q_dim * 2)) as u32);
        let off_beta_alpha = cur; cur = align16(cur + (bmax * 2 * cfg.ssm_num_v_heads) as u32);
        let off_conv = cur; cur = align16(cur + (bmax * qkv_dim.max(q_dim)) as u32);
        let off_z = cur; cur = align16(cur + (bmax * inner.max(q_dim)) as u32);
        let off_k = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let off_v = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let off_attn_out = cur; cur = align16(cur + (bmax * q_dim.max(inner)) as u32);
        let off_sh_gate = cur; cur = align16(cur + (bmax * sh_inter) as u32);
        let off_sh_up = cur; cur = align16(cur + (bmax * sh_inter) as u32);
        let off_sh_act = cur; cur = align16(cur + (bmax * sh_inter) as u32);
        let off_moe_acc = cur; cur = align16(cur + (bmax * hs) as u32);
        let off_exp_gate = cur; cur = align16(cur + (bmax * top_k * moe_inter) as u32);
        let off_exp_up = cur; cur = align16(cur + (bmax * top_k * moe_inter) as u32);
        let off_exp_act = cur; cur = align16(cur + (bmax * top_k * moe_inter) as u32);
        let off_exp_down = cur; cur = align16(cur + (bmax * top_k * hs) as u32);
        let max_trunk_cols = hc_hs.max(inner).max(q_dim).max(hs).max(sh_inter).max(32);
        let off_rot = cur; cur = align16(cur + (bmax * max_trunk_cols) as u32);
        let off_exp_in_rot = cur; cur = align16(cur + (bmax * hs) as u32);
        let act_buf = vk.alloc_buffer((cur as usize * 4).max(256), false)?;

        let q_trunk_bytes = align_up((bmax * max_trunk_cols) as u64, 256) as usize;
        let q_exp_in_bytes = align_up((bmax * top_k * hs) as u64, 256) as usize;
        let q_exp_act_bytes = align_up((bmax * top_k * moe_inter) as u64, 256) as usize;
        let q_buf = vk.alloc_buffer((q_trunk_bytes + q_exp_in_bytes + q_exp_act_bytes).max(256), false)?;

        let m_trunk_bytes = align_up((bmax * (max_trunk_cols / 32) * 8) as u64, 256) as usize;
        let m_exp_in_bytes = align_up((bmax * top_k * (hs / 32) * 8) as u64, 256) as usize;
        let m_exp_act_bytes = align_up((bmax * top_k * (moe_inter / 32) * 8) as u64, 256) as usize;
        let m_buf = vk.alloc_buffer((m_trunk_bytes + m_exp_in_bytes + m_exp_act_bytes).max(256), false)?;

        let mut mcur = 0u32;
        let meta_sh_u32 = mcur; mcur = align16(mcur + bmax as u32);
        let meta_assign_tok_u32 = mcur; mcur = align16(mcur + (bmax * top_k) as u32);
        let meta_tok_idx_u32 = mcur; mcur = align16(mcur + (bmax * top_k) as u32);
        let meta_tok_w_u32 = mcur; mcur = align16(mcur + (bmax * top_k) as u32);
        let meta_total_bytes = (mcur as usize * 4).max(256);
        let meta_buf = vk.alloc_buffer(meta_total_bytes, false)?;

        let mut icur = 0u32;
        let io_h_streams_f32 = icur; icur = align16(icur + (bmax * hc_hs) as u32);
        let io_router_f32 = icur; icur = align16(icur + (bmax * cfg.num_experts) as u32);
        let io_shdot_f32 = icur; icur = align16(icur + bmax as u32);
        let hidden_slots = if full_hidden_io { bmax } else { 1 };
        let io_hidden_f32 = icur; icur = align16(icur + (hidden_slots * hs) as u32);
        let io_meta_u32 = icur; icur = align16(icur + (meta_total_bytes / 4) as u32);
        let io_logits_f32 = icur;
        let io_total_f32 = if has_logits {
            icur as usize + bmax * cfg.vocab_size
        } else {
            icur as usize
        };
        let io_buf = vk.alloc_buffer((io_total_f32 * 4).max(256), true)?;

        Ok(Self {
            bmax,
            act_buf,
            q_buf,
            m_buf,
            meta_buf,
            io_buf,
            off_h_streams,
            off_hc_norm,
            off_hc_down_inj,
            off_hc_down_act,
            off_hc_inj,
            off_hc_up,
            off_mixed,
            off_sublayer,
            off_qkv_gate,
            off_beta_alpha,
            off_conv,
            off_z,
            off_k,
            off_v,
            off_attn_out,
            off_sh_gate,
            off_sh_up,
            off_sh_act,
            off_moe_acc,
            off_exp_gate,
            off_exp_up,
            off_exp_act,
            off_exp_down,
            off_rot,
            off_exp_in_rot,
            q_trunk_u4: 0,
            q_exp_in_u4: (q_trunk_bytes / 16) as u32,
            q_exp_act_u4: ((q_trunk_bytes + q_exp_in_bytes) / 16) as u32,
            m_trunk_v2: 0,
            m_exp_in_v2: (m_trunk_bytes / 8) as u32,
            m_exp_act_v2: ((m_trunk_bytes + m_exp_in_bytes) / 8) as u32,
            meta_sh_u32,
            meta_assign_tok_u32,
            meta_tok_idx_u32,
            meta_tok_w_u32,
            meta_total_bytes,
            io_h_streams_f32,
            io_router_f32,
            io_shdot_f32,
            io_hidden_f32,
            io_meta_u32,
            io_logits_f32,
        })
    }

    pub(super) fn free(self, vk: &VkContext) {
        if self.act_buf.buffer != 0 { vk.free_buffer(self.act_buf); }
        if self.q_buf.buffer != 0 { vk.free_buffer(self.q_buf); }
        if self.m_buf.buffer != 0 { vk.free_buffer(self.m_buf); }
        if self.meta_buf.buffer != 0 { vk.free_buffer(self.meta_buf); }
        if self.io_buf.buffer != 0 { vk.free_buffer(self.io_buf); }
    }
}
