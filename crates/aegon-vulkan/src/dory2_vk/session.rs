use std::ptr;
use std::sync::Arc;

use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};

use crate::ops::{
    AttnQ8Push, Dory2Bf16GemmPush, Dory2ElemPush, Dory2GdpPush, Dory2NormCondPush,
    Dory2Q4AdapterUpPush, Q4GemmDp4aPush, QkNormRopeQ8Push, Qwen4ConvSiluPush, RmsNormBatchPush,
};
use crate::vk::{MatKind, VkBuf, VkContext};

use super::model::{
    DORY2_PREFILL_BATCH, Dory2Mat, Dory2VulkanModel, SlabMat, VkDory2Layer, VkLayerMixer,
};

#[derive(Clone, Copy)]
enum VirtualSlot {
    Gdp { conv_off: u32, s_off: u32 },
    Kv(usize),
    Mlp,
}

#[derive(Clone)]
struct KvSnapshotEntry {
    k_q8: Vec<u8>,
    k_sc: Vec<u8>,
    v_q8: Vec<u8>,
    v_sc: Vec<u8>,
}

#[derive(Clone)]
pub struct Dory2VulkanSnapshot {
    pos: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    state_bytes: Vec<u8>,
    kv_entries: Vec<KvSnapshotEntry>,
    logits_valid: bool,
    logits: Vec<f32>,
}

impl Dory2VulkanSnapshot {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn loops(&self) -> usize {
        self.loops
    }

    pub fn kv_mode(&self) -> Dory2KvMode {
        self.kv_mode
    }
}

struct VirtualBuffers {
    slots: Vec<VirtualSlot>,
    state_buf: Option<VkBuf>,
    state_total_f32: usize,
    kv_bufs: Vec<VkBuf>,
    kv_buf_u32: usize,
    kv_k_q8: u32,
    kv_k_sc: u32,
    kv_v_q8: u32,
    kv_v_sc: u32,
}

fn alloc_virtual_buffers(
    vk: &VkContext,
    cfg: &Dory2Config,
    max_ctx: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
) -> Result<VirtualBuffers, String> {
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let conv_len = cfg.conv_state_len();
    let s_len = cfg.gdp_state_len();
    let total = cfg.virtual_layers(loops);

    let mut slots = Vec::with_capacity(total);
    let mut state_total_f32 = 0usize;
    let mut num_kv_bufs = 0usize;

    let mut push_slot = |slots: &mut Vec<VirtualSlot>, layer: usize, k: usize| match cfg.layer_kinds[layer] {
        Dory2LayerKind::Gdp => {
            let conv_off = state_total_f32 as u32;
            state_total_f32 += conv_len;
            let s_off = state_total_f32 as u32;
            state_total_f32 += s_len;
            slots.push(VirtualSlot::Gdp { conv_off, s_off });
        }
        Dory2LayerKind::Attention => {
            if cfg.region(layer) == Dory2Region::Recurrent
                && kv_mode == Dory2KvMode::LastLoop
                && k > 0
            {
                let base = cfg.virtual_index(layer, 0, loops);
                match slots[base] {
                    VirtualSlot::Kv(idx) => slots.push(VirtualSlot::Kv(idx)),
                    _ => unreachable!("base attention slot must be Kv"),
                }
            } else {
                let idx = num_kv_bufs;
                num_kv_bufs += 1;
                slots.push(VirtualSlot::Kv(idx));
            }
        }
        Dory2LayerKind::Mlp => slots.push(VirtualSlot::Mlp),
    };

    for l in 0..cfg.n_input_layers {
        debug_assert_eq!(slots.len(), cfg.virtual_index(l, 0, loops));
        push_slot(&mut slots, l, 0);
    }
    for k in 0..loops {
        for l in cfg.n_input_layers..cfg.n_input_layers + cfg.n_recurrent_layers {
            debug_assert_eq!(slots.len(), cfg.virtual_index(l, k, loops));
            push_slot(&mut slots, l, k);
        }
    }
    for l in cfg.n_input_layers + cfg.n_recurrent_layers..cfg.num_layers() {
        debug_assert_eq!(slots.len(), cfg.virtual_index(l, 0, loops));
        push_slot(&mut slots, l, 0);
    }
    assert_eq!(slots.len(), total);

    let kv_q8_words = max_ctx * (kv_dim / 4);
    let kv_sc_words = max_ctx * (kv_dim / 64);
    let kv_buf_u32 = 2 * (kv_q8_words + kv_sc_words);
    let kv_k_q8 = 0u32;
    let kv_k_sc = kv_q8_words as u32;
    let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
    let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
    let kv_bytes = kv_buf_u32 * 4;
    if num_kv_bufs > 0 && kv_bytes > vk.max_storage_buffer_range as usize {
        return Err(format!(
            "dory2 KV buffer size {kv_bytes} bytes at max_ctx={max_ctx} exceeds maxStorageBufferRange {}",
            vk.max_storage_buffer_range
        ));
    }

    let state_bytes = state_total_f32 * 4;
    if state_bytes > vk.max_storage_buffer_range as usize {
        return Err(format!(
            "dory2 GDP state buffer size {state_bytes} bytes exceeds maxStorageBufferRange {}",
            vk.max_storage_buffer_range
        ));
    }

    let host_vis = vk.is_uma;
    let state_buf = if state_bytes > 0 {
        Some(vk.alloc_buffer(state_bytes, host_vis)?)
    } else {
        None
    };
    let mut kv_bufs = Vec::with_capacity(num_kv_bufs);
    for _ in 0..num_kv_bufs {
        match vk.alloc_buffer(kv_bytes.max(256), host_vis) {
            Ok(kb) => kv_bufs.push(kb),
            Err(e) => {
                if let Some(sb) = state_buf {
                    vk.free_buffer(sb);
                }
                for b in kv_bufs {
                    vk.free_buffer(b);
                }
                return Err(e);
            }
        }
    }

    if host_vis {
        if let Some(sb) = &state_buf {
            // SAFETY: sb.mapped points to state_bytes writable bytes on host-visible UMA memory.
            unsafe { ptr::write_bytes(sb.mapped, 0, state_bytes) };
        }
        for kb in &kv_bufs {
            // SAFETY: kb.mapped points to kv_bytes writable bytes on host-visible UMA memory.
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
            vk.fill_zero_sync(&to_zero)?;
        }
    }

    Ok(VirtualBuffers {
        slots,
        state_buf,
        state_total_f32,
        kv_bufs,
        kv_buf_u32,
        kv_k_q8,
        kv_k_sc,
        kv_v_q8,
        kv_v_sc,
    })
}

fn free_virtual_buffers(vk: &VkContext, vb: VirtualBuffers) {
    if let Some(sb) = vb.state_buf {
        vk.free_buffer(sb);
    }
    for kb in vb.kv_bufs {
        vk.free_buffer(kb);
    }
}

fn dory2_layer_macs(cfg: &Dory2Config, layer: &VkDory2Layer, b: usize, pos0: usize) -> u64 {
    let b64 = b as u64;
    let mat = |m: Dory2Mat| {
        let mult = if matches!(m, Dory2Mat::Quant(ms) if ms.kind == MatKind::Fitq) {
            4u64
        } else {
            1u64
        };
        (m.rows() as u64)
            .saturating_mul(m.cols() as u64)
            .saturating_mul(b64)
            .saturating_mul(mult)
    };
    let cond_macs = layer
        .cond
        .as_ref()
        .map_or(0, |c| mat(c.down.mat).saturating_add(mat(c.up.mat)));
    let mix_macs = match &layer.mixer {
        VkLayerMixer::Gdp { in_mat, out_mat, .. } => mat(in_mat.mat)
            .saturating_add(mat(out_mat.mat))
            .saturating_add(
                b64.saturating_mul(cfg.gdp_writes as u64 + 1)
                    .saturating_mul(cfg.gdp_state_len() as u64)
                    .saturating_mul(2),
            ),
        VkLayerMixer::Attention { q, k, v, o } => {
            let eff_seq = (pos0 + b) as u64;
            mat(q.mat)
                .saturating_add(mat(k.mat))
                .saturating_add(mat(v.mat))
                .saturating_add(mat(o.mat))
                .saturating_add(
                    2u64.saturating_mul(b64)
                        .saturating_mul(cfg.num_attention_heads as u64)
                        .saturating_mul(eff_seq)
                        .saturating_mul(cfg.head_dim as u64),
                )
        }
        VkLayerMixer::Mlp { up, down } => mat(up.mat).saturating_add(mat(down.mat)),
    };
    cond_macs.saturating_add(mix_macs)
}

pub struct Dory2VulkanSession {
    pub model: Arc<Dory2VulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    vbufs: VirtualBuffers,
    act_buf: VkBuf,
    q_buf: VkBuf,
    m_buf: VkBuf,
    io_buf: VkBuf,
    logits_dev_buf: VkBuf,
    argmax_val_buf: VkBuf,
    argmax_idx_buf: VkBuf,
    off_h: u32,
    off_h_in: u32,
    off_state: u32,
    off_li: u32,
    off_x: u32,
    off_y: u32,
    off_ad_down: u32,
    off_mlp: u32,
    off_q: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_gdp_in: u32,
    off_conv: u32,
    off_gdp_out: u32,
    off_gdp_norm: u32,
    off_rot: u32,
    io_embed_f32: u32,
    io_logits_f32: u32,
    io_id_u32: u32,
    embed_tmp: Vec<f32>,
    pub logits_valid: bool,
    pub logits: Vec<f32>,
}

// SAFETY: VkBuf handles are exclusively owned by this session and synchronized through VkContext.
unsafe impl Send for Dory2VulkanSession {}

impl Drop for Dory2VulkanSession {
    fn drop(&mut self) {
        let vk = &self.model.vk;
        if let Some(sb) = self.vbufs.state_buf.take() {
            vk.free_buffer(sb);
        }
        for kb in self.vbufs.kv_bufs.drain(..) {
            vk.free_buffer(kb);
        }
        let empty = || VkBuf {
            buffer: 0,
            memory: 0,
            size: 0,
            mapped: ptr::null_mut(),
        };
        for b in [
            std::mem::replace(&mut self.act_buf, empty()),
            std::mem::replace(&mut self.q_buf, empty()),
            std::mem::replace(&mut self.m_buf, empty()),
            std::mem::replace(&mut self.io_buf, empty()),
            std::mem::replace(&mut self.logits_dev_buf, empty()),
            std::mem::replace(&mut self.argmax_val_buf, empty()),
            std::mem::replace(&mut self.argmax_idx_buf, empty()),
        ] {
            if b.buffer != 0 {
                vk.free_buffer(b);
            }
        }
    }
}

enum HeadOutMode {
    None,
    FullLogits,
    Argmax,
}

impl Dory2VulkanSession {
    pub fn new(model: Arc<Dory2VulkanModel>, max_ctx: usize) -> Result<Self, String> {
        let default_loops = model.cfg.default_loops;
        Self::with_options(model, max_ctx, default_loops, Dory2KvMode::PerLoop)
    }

    pub fn with_options(
        model: Arc<Dory2VulkanModel>,
        max_ctx: usize,
        loops: usize,
        kv_mode: Dory2KvMode,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let effective_ctx = max_ctx.min(model.max_ctx);
        if effective_ctx == 0 {
            return Err("dory2 max_ctx must be > 0".into());
        }
        if loops < 1 || loops > cfg.max_loops {
            return Err(format!(
                "dory2 loops {loops} out of range 1..={}",
                cfg.max_loops
            ));
        }

        let vbufs = alloc_virtual_buffers(&model.vk, cfg, effective_ctx, loops, kv_mode)?;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let vd = cfg.gdp_value_total();
        let conv_ch = cfg.conv_channels();
        let gdp_in_rows = cfg.gdp_in_rows();
        let rank = cfg.adapter_rank.max(1);
        let max_b = DORY2_PREFILL_BATCH;
        let max_cols = hs.max(inter).max(q_dim).max(vd).max(rank);

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h = cur;
        cur = align16(cur + (max_b * hs) as u32);
        let off_h_in = cur;
        cur = align16(cur + (max_b * hs) as u32);
        let off_state = cur;
        cur = align16(cur + (max_b * hs) as u32);
        let off_li = cur;
        cur = align16(cur + (max_b * hs) as u32);
        let off_x = cur;
        cur = align16(cur + (max_b * hs) as u32);
        let off_y = cur;
        cur = align16(cur + (max_b * hs) as u32);
        let off_ad_down = cur;
        cur = align16(cur + (max_b * rank) as u32);

        let scratch_base = cur;
        let off_mlp = scratch_base;
        let mlp_end = align16(off_mlp + (max_b * inter) as u32);

        let off_q = scratch_base;
        let off_k = align16(off_q + (max_b * q_dim) as u32);
        let off_v = align16(off_k + (max_b * kv_dim) as u32);
        let off_attn_out = align16(off_v + (max_b * kv_dim) as u32);
        let attn_end = align16(off_attn_out + (max_b * q_dim) as u32);

        let off_gdp_in = scratch_base;
        let off_conv = align16(off_gdp_in + (max_b * gdp_in_rows) as u32);
        let off_gdp_out = align16(off_conv + (max_b * conv_ch) as u32);
        let off_gdp_norm = align16(off_gdp_out + (max_b * vd) as u32);
        let gdp_end = align16(off_gdp_norm + (max_b * vd) as u32);

        cur = mlp_end.max(attn_end).max(gdp_end);
        let off_rot = cur;
        cur = align16(cur + (max_b * max_cols) as u32);

        let act_buf = match model.vk.alloc_buffer(cur as usize * 4, false) {
            Ok(b) => b,
            Err(e) => {
                free_virtual_buffers(&model.vk, vbufs);
                return Err(e);
            }
        };
        let q_bytes = (max_b * max_cols).max(256);
        let m_bytes = (max_b * (max_cols.div_ceil(32)) * 8).max(256);
        let q_buf = model.vk.alloc_buffer(q_bytes, false)?;
        let m_buf = model.vk.alloc_buffer(m_bytes, false)?;

        let io_embed_f32 = 0u32;
        let io_logits_f32 = align16((max_b * hs) as u32);
        let io_id_u32 = align16(io_logits_f32 + cfg.vocab_size as u32);
        let io_total_f32 = align16(io_id_u32 + 16) as usize;
        let io_buf = model.vk.alloc_buffer(io_total_f32 * 4, true)?;
        let logits_dev_buf = model.vk.alloc_buffer(cfg.vocab_size * 4, false)?;
        let argmax_val_buf = model.vk.alloc_buffer(256 * 4, false)?;
        let argmax_idx_buf = model.vk.alloc_buffer(256 * 4, false)?;

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            loops,
            kv_mode,
            vbufs,
            act_buf,
            q_buf,
            m_buf,
            io_buf,
            logits_dev_buf,
            argmax_val_buf,
            argmax_idx_buf,
            off_h,
            off_h_in,
            off_state,
            off_li,
            off_x,
            off_y,
            off_ad_down,
            off_mlp,
            off_q,
            off_k,
            off_v,
            off_attn_out,
            off_gdp_in,
            off_conv,
            off_gdp_out,
            off_gdp_norm,
            off_rot,
            io_embed_f32,
            io_logits_f32,
            io_id_u32,
            embed_tmp: vec![0.0f32; max_b * hs],
            logits_valid: false,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn loops(&self) -> usize {
        self.loops
    }

    pub fn kv_mode(&self) -> Dory2KvMode {
        self.kv_mode
    }

    pub fn virtual_layer_count(&self) -> usize {
        self.vbufs.slots.len()
    }

    pub fn set_loops(&mut self, loops: usize) -> Result<(), String> {
        let max_loops = self.model.cfg.max_loops;
        if loops < 1 || loops > max_loops {
            return Err(format!("dory2 loops {loops} out of range 1..={max_loops}"));
        }
        if loops == self.loops {
            return Ok(());
        }
        if self.pos > 0 {
            return Err(format!(
                "cannot change dory2 loops from {} to {loops} with non-empty history (pos={}); call reset() first",
                self.loops, self.pos
            ));
        }
        let new_vb =
            alloc_virtual_buffers(&self.model.vk, &self.model.cfg, self.max_ctx, loops, self.kv_mode)?;
        let old_vb = std::mem::replace(&mut self.vbufs, new_vb);
        free_virtual_buffers(&self.model.vk, old_vb);
        self.loops = loops;
        self.logits_valid = false;
        self.logits.fill(0.0);
        Ok(())
    }

    pub fn set_kv_mode(&mut self, kv_mode: Dory2KvMode) -> Result<(), String> {
        if kv_mode == self.kv_mode {
            return Ok(());
        }
        if self.pos > 0 {
            return Err(format!(
                "cannot change dory2 kv_mode with non-empty history (pos={}); call reset() first",
                self.pos
            ));
        }
        let new_vb =
            alloc_virtual_buffers(&self.model.vk, &self.model.cfg, self.max_ctx, self.loops, kv_mode)?;
        let old_vb = std::mem::replace(&mut self.vbufs, new_vb);
        free_virtual_buffers(&self.model.vk, old_vb);
        self.kv_mode = kv_mode;
        self.logits_valid = false;
        self.logits.fill(0.0);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.logits_valid = false;
        self.logits.fill(0.0);
        let state_bytes = self.vbufs.state_total_f32 * 4;
        let kv_bytes = self.vbufs.kv_buf_u32 * 4;
        if self.model.vk.is_uma {
            if let Some(sb) = &self.vbufs.state_buf {
                // SAFETY: sb.mapped points to state_bytes writable bytes on UMA.
                unsafe { ptr::write_bytes(sb.mapped, 0, state_bytes) };
            }
            for kb in &self.vbufs.kv_bufs {
                // SAFETY: kb.mapped points to kv_bytes writable bytes on UMA.
                unsafe { ptr::write_bytes(kb.mapped, 0, kv_bytes) };
            }
        } else {
            let mut to_zero: Vec<(&VkBuf, usize)> = Vec::with_capacity(1 + self.vbufs.kv_bufs.len());
            if let Some(sb) = &self.vbufs.state_buf {
                to_zero.push((sb, state_bytes));
            }
            for kb in &self.vbufs.kv_bufs {
                if kv_bytes > 0 {
                    to_zero.push((kb, kv_bytes));
                }
            }
            if !to_zero.is_empty() {
                let _ = self.model.vk.fill_zero_sync(&to_zero);
            }
        }
    }

    pub fn truncate(&mut self, new_pos: usize) -> Result<(), String> {
        if new_pos > self.pos {
            return Err(format!(
                "cannot truncate dory2 session to {new_pos} beyond current pos {}",
                self.pos
            ));
        }
        if new_pos == self.pos {
            return Ok(());
        }
        Err(format!(
            "cannot truncate dory2 session from {} to {new_pos}: recurrent GDP/conv states cannot be truncated in place; use snapshot()/restore() or reset()",
            self.pos
        ))
    }

    pub fn snapshot(&mut self) -> Result<Dory2VulkanSnapshot, String> {
        let vk = &self.model.vk;
        let pos = self.pos;
        let kv_dim = self.model.cfg.num_key_value_heads * self.model.cfg.head_dim;
        let state_bytes_len = self.vbufs.state_total_f32 * 4;
        let q8_live = pos * kv_dim;
        let sc_live = pos * (kv_dim / 32) * 2;
        let kv_live_each = 2 * (q8_live + sc_live);
        let total_stage = state_bytes_len + self.vbufs.kv_bufs.len() * kv_live_each;

        let mut state_bytes = vec![0u8; state_bytes_len];
        let mut kv_entries = Vec::with_capacity(self.vbufs.kv_bufs.len());

        if vk.is_uma {
            if let Some(sb) = &self.vbufs.state_buf
                && state_bytes_len > 0
            {
                // SAFETY: sb.mapped is host-visible coherent memory of at least state_bytes_len bytes.
                unsafe {
                    ptr::copy_nonoverlapping(sb.mapped, state_bytes.as_mut_ptr(), state_bytes_len);
                }
            }
            for kb in &self.vbufs.kv_bufs {
                let mut entry = KvSnapshotEntry {
                    k_q8: vec![0u8; q8_live],
                    k_sc: vec![0u8; sc_live],
                    v_q8: vec![0u8; q8_live],
                    v_sc: vec![0u8; sc_live],
                };
                if pos > 0 {
                    // SAFETY: kb.mapped holds all 4 Q8 KV regions within kv_buf_u32 * 4 bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            kb.mapped.add(self.vbufs.kv_k_q8 as usize * 4),
                            entry.k_q8.as_mut_ptr(),
                            q8_live,
                        );
                        ptr::copy_nonoverlapping(
                            kb.mapped.add(self.vbufs.kv_k_sc as usize * 4),
                            entry.k_sc.as_mut_ptr(),
                            sc_live,
                        );
                        ptr::copy_nonoverlapping(
                            kb.mapped.add(self.vbufs.kv_v_q8 as usize * 4),
                            entry.v_q8.as_mut_ptr(),
                            q8_live,
                        );
                        ptr::copy_nonoverlapping(
                            kb.mapped.add(self.vbufs.kv_v_sc as usize * 4),
                            entry.v_sc.as_mut_ptr(),
                            sc_live,
                        );
                    }
                }
                kv_entries.push(entry);
            }
        } else if total_stage > 0 {
            let stage = vk.alloc_buffer(total_stage, true)?;
            let res = (|| -> Result<(), String> {
                vk.begin_batch()?;
                let mut off = 0usize;
                if let Some(sb) = &self.vbufs.state_buf
                    && state_bytes_len > 0
                {
                    vk.cmd_copy(sb, 0, &stage, off, state_bytes_len);
                    off += state_bytes_len;
                }
                if pos > 0 {
                    for kb in &self.vbufs.kv_bufs {
                        vk.cmd_copy(
                            kb,
                            self.vbufs.kv_k_q8 as usize * 4,
                            &stage,
                            off,
                            q8_live,
                        );
                        off += q8_live;
                        vk.cmd_copy(
                            kb,
                            self.vbufs.kv_k_sc as usize * 4,
                            &stage,
                            off,
                            sc_live,
                        );
                        off += sc_live;
                        vk.cmd_copy(
                            kb,
                            self.vbufs.kv_v_q8 as usize * 4,
                            &stage,
                            off,
                            q8_live,
                        );
                        off += q8_live;
                        vk.cmd_copy(
                            kb,
                            self.vbufs.kv_v_sc as usize * 4,
                            &stage,
                            off,
                            sc_live,
                        );
                        off += sc_live;
                    }
                }
                vk.submit_and_wait()?;
                let mut roff = 0usize;
                if state_bytes_len > 0 {
                    // SAFETY: stage.mapped is valid coherent host memory after submit_and_wait.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            stage.mapped.add(roff),
                            state_bytes.as_mut_ptr(),
                            state_bytes_len,
                        );
                    }
                    roff += state_bytes_len;
                }
                for _ in 0..self.vbufs.kv_bufs.len() {
                    let mut entry = KvSnapshotEntry {
                        k_q8: vec![0u8; q8_live],
                        k_sc: vec![0u8; sc_live],
                        v_q8: vec![0u8; q8_live],
                        v_sc: vec![0u8; sc_live],
                    };
                    if pos > 0 {
                        // SAFETY: stage.mapped holds copied KV slices of exact total_stage bytes.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                stage.mapped.add(roff),
                                entry.k_q8.as_mut_ptr(),
                                q8_live,
                            );
                            roff += q8_live;
                            ptr::copy_nonoverlapping(
                                stage.mapped.add(roff),
                                entry.k_sc.as_mut_ptr(),
                                sc_live,
                            );
                            roff += sc_live;
                            ptr::copy_nonoverlapping(
                                stage.mapped.add(roff),
                                entry.v_q8.as_mut_ptr(),
                                q8_live,
                            );
                            roff += q8_live;
                            ptr::copy_nonoverlapping(
                                stage.mapped.add(roff),
                                entry.v_sc.as_mut_ptr(),
                                sc_live,
                            );
                            roff += sc_live;
                        }
                    }
                    kv_entries.push(entry);
                }
                Ok(())
            })();
            vk.free_buffer(stage);
            res?;
        } else {
            for _ in 0..self.vbufs.kv_bufs.len() {
                kv_entries.push(KvSnapshotEntry {
                    k_q8: Vec::new(),
                    k_sc: Vec::new(),
                    v_q8: Vec::new(),
                    v_sc: Vec::new(),
                });
            }
        }

        Ok(Dory2VulkanSnapshot {
            pos,
            loops: self.loops,
            kv_mode: self.kv_mode,
            state_bytes,
            kv_entries,
            logits_valid: self.logits_valid,
            logits: self.logits.clone(),
        })
    }

    pub fn restore(&mut self, snap: &Dory2VulkanSnapshot) -> Result<(), String> {
        if snap.pos > self.max_ctx {
            return Err(format!(
                "cannot restore dory2 snapshot pos {} > max_ctx {}",
                snap.pos, self.max_ctx
            ));
        }
        if snap.loops != self.loops {
            return Err(format!(
                "cannot restore dory2 snapshot with loops={} into session with loops={}",
                snap.loops, self.loops
            ));
        }
        if snap.kv_mode != self.kv_mode {
            return Err(format!(
                "cannot restore dory2 snapshot with kv_mode={:?} into session with kv_mode={:?}",
                snap.kv_mode, self.kv_mode
            ));
        }
        let state_bytes_len = self.vbufs.state_total_f32 * 4;
        if snap.state_bytes.len() != state_bytes_len
            || snap.kv_entries.len() != self.vbufs.kv_bufs.len()
            || snap.logits.len() != self.logits.len()
        {
            return Err("dory2 snapshot does not match session model shape".into());
        }
        let kv_dim = self.model.cfg.num_key_value_heads * self.model.cfg.head_dim;
        let q8_live = snap.pos * kv_dim;
        let sc_live = snap.pos * (kv_dim / 32) * 2;
        for entry in &snap.kv_entries {
            if entry.k_q8.len() != q8_live
                || entry.k_sc.len() != sc_live
                || entry.v_q8.len() != q8_live
                || entry.v_sc.len() != sc_live
            {
                return Err("dory2 snapshot KV length mismatch".into());
            }
        }

        let vk = &self.model.vk;
        let kv_live_each = 2 * (q8_live + sc_live);
        let total_stage = state_bytes_len + self.vbufs.kv_bufs.len() * kv_live_each;

        if vk.is_uma {
            if let Some(sb) = &self.vbufs.state_buf
                && state_bytes_len > 0
            {
                // SAFETY: sb.mapped is writable UMA memory of state_bytes_len bytes.
                unsafe {
                    ptr::copy_nonoverlapping(snap.state_bytes.as_ptr(), sb.mapped, state_bytes_len);
                }
            }
            if snap.pos > 0 {
                for (kb, entry) in self.vbufs.kv_bufs.iter().zip(snap.kv_entries.iter()) {
                    // SAFETY: kb.mapped holds all 4 Q8 KV regions within kv_buf_u32 * 4 bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            entry.k_q8.as_ptr(),
                            kb.mapped.add(self.vbufs.kv_k_q8 as usize * 4),
                            q8_live,
                        );
                        ptr::copy_nonoverlapping(
                            entry.k_sc.as_ptr(),
                            kb.mapped.add(self.vbufs.kv_k_sc as usize * 4),
                            sc_live,
                        );
                        ptr::copy_nonoverlapping(
                            entry.v_q8.as_ptr(),
                            kb.mapped.add(self.vbufs.kv_v_q8 as usize * 4),
                            q8_live,
                        );
                        ptr::copy_nonoverlapping(
                            entry.v_sc.as_ptr(),
                            kb.mapped.add(self.vbufs.kv_v_sc as usize * 4),
                            sc_live,
                        );
                    }
                }
            }
        } else if total_stage > 0 {
            let stage = vk.alloc_buffer(total_stage, true)?;
            let res = (|| -> Result<(), String> {
                let mut woff = 0usize;
                if state_bytes_len > 0 {
                    // SAFETY: stage.mapped has total_stage writable bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            snap.state_bytes.as_ptr(),
                            stage.mapped.add(woff),
                            state_bytes_len,
                        );
                    }
                    woff += state_bytes_len;
                }
                if snap.pos > 0 {
                    for entry in &snap.kv_entries {
                        // SAFETY: stage.mapped has total_stage writable bytes.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                entry.k_q8.as_ptr(),
                                stage.mapped.add(woff),
                                q8_live,
                            );
                            woff += q8_live;
                            ptr::copy_nonoverlapping(
                                entry.k_sc.as_ptr(),
                                stage.mapped.add(woff),
                                sc_live,
                            );
                            woff += sc_live;
                            ptr::copy_nonoverlapping(
                                entry.v_q8.as_ptr(),
                                stage.mapped.add(woff),
                                q8_live,
                            );
                            woff += q8_live;
                            ptr::copy_nonoverlapping(
                                entry.v_sc.as_ptr(),
                                stage.mapped.add(woff),
                                sc_live,
                            );
                            woff += sc_live;
                        }
                    }
                }
                vk.begin_batch()?;
                let mut soff = 0usize;
                if let Some(sb) = &self.vbufs.state_buf
                    && state_bytes_len > 0
                {
                    vk.cmd_copy(&stage, soff, sb, 0, state_bytes_len);
                    soff += state_bytes_len;
                }
                if snap.pos > 0 {
                    for kb in &self.vbufs.kv_bufs {
                        vk.cmd_copy(
                            &stage,
                            soff,
                            kb,
                            self.vbufs.kv_k_q8 as usize * 4,
                            q8_live,
                        );
                        soff += q8_live;
                        vk.cmd_copy(
                            &stage,
                            soff,
                            kb,
                            self.vbufs.kv_k_sc as usize * 4,
                            sc_live,
                        );
                        soff += sc_live;
                        vk.cmd_copy(
                            &stage,
                            soff,
                            kb,
                            self.vbufs.kv_v_q8 as usize * 4,
                            q8_live,
                        );
                        soff += q8_live;
                        vk.cmd_copy(
                            &stage,
                            soff,
                            kb,
                            self.vbufs.kv_v_sc as usize * 4,
                            sc_live,
                        );
                        soff += sc_live;
                    }
                }
                vk.submit_and_wait()
            })();
            vk.free_buffer(stage);
            res?;
        }

        self.pos = snap.pos;
        self.logits_valid = snap.logits_valid;
        self.logits.copy_from_slice(&snap.logits);
        Ok(())
    }

    pub fn read_logits(&mut self) -> Result<&[f32], String> {
        if !self.logits_valid {
            let vocab = self.model.cfg.vocab_size;
            let vk = &self.model.vk;
            vk.begin_batch()?;
            vk.cmd_copy(
                &self.logits_dev_buf,
                0,
                &self.io_buf,
                self.io_logits_f32 as usize * 4,
                vocab * 4,
            );
            vk.submit_and_wait()?;
            // SAFETY: io_buf is coherent host-visible memory containing vocab f32 values at io_logits_f32.
            unsafe {
                ptr::copy_nonoverlapping(
                    (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize),
                    self.logits.as_mut_ptr(),
                    vocab,
                );
            }
            self.logits_valid = true;
        }
        Ok(&self.logits)
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let mode = if compute_logits {
            HeadOutMode::FullLogits
        } else {
            HeadOutMode::None
        };
        let _ = self.run_chunk(&[token_id], mode)?;
        Ok(())
    }

    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        self.run_chunk(&[token_id], HeadOutMode::Argmax)
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.validate_batch(tokens)?;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(DORY2_PREFILL_BATCH);
            let is_last = off + take == tokens.len();
            let mode = if is_last {
                HeadOutMode::FullLogits
            } else {
                HeadOutMode::None
            };
            let _ = self.run_chunk(&tokens[off..off + take], mode)?;
            off += take;
        }
        Ok(())
    }

    pub fn prefill_tokens_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_batch(tokens)?;
        let vocab = self.model.cfg.vocab_size;
        let hs = self.model.cfg.hidden_size;
        let hs_u = hs as u32;
        let lm_sub = 8usize;
        let dev_tmp = self.model.vk.alloc_buffer(lm_sub * vocab * 4, false)?;
        let host_tmp = self.model.vk.alloc_buffer(lm_sub * vocab * 4, true)?;

        let mut all_out = vec![0.0f32; tokens.len() * vocab];
        let res = (|| -> Result<(), String> {
            let mut off = 0usize;
            while off < tokens.len() {
                let take = (tokens.len() - off).min(DORY2_PREFILL_BATCH);
                let _ = self.run_chunk(&tokens[off..off + take], HeadOutMode::None)?;
                let m = &self.model;
                let vk = &m.vk;
                let take_u = take as u32;

                vk.begin_batch()?;
                vk.dispatch(
                    &vk.p_dory2_norm_cond,
                    &[&self.act_buf, &m.final_norm_slab, &m.final_norm_slab],
                    &Dory2NormCondPush {
                        mode: 0,
                        hs: hs_u,
                        in0_off: self.off_h,
                        in1_off: 0,
                        out0_off: self.off_x,
                        out1_off: 0,
                        w_off: m.final_norm_f32,
                        gamma_off: u32::MAX,
                        beta_off: 0,
                        mix_off: 0,
                        prev_y_off: u32::MAX,
                        prev_gate_off: u32::MAX,
                        extra: 0,
                        eps: m.cfg.rms_norm_eps,
                    },
                    take_u,
                    1,
                    1,
                )?;
                vk.submit_and_wait()?;

                let mut sub_off = 0usize;
                while sub_off < take {
                    let sub_b = (take - sub_off).min(lm_sub);
                    let sub_u = sub_b as u32;
                    let x_sub = self.off_x + (sub_off * hs) as u32;
                    vk.begin_batch()?;
                    self.record_lm_head_into(x_sub, &dev_tmp, sub_u)?;
                    vk.barrier_transfer();
                    vk.cmd_copy(&dev_tmp, 0, &host_tmp, 0, sub_b * vocab * 4);
                    vk.submit_and_wait()?;
                    // SAFETY: host_tmp is coherent host-visible memory with sub_b * vocab f32s.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            host_tmp.mapped as *const f32,
                            all_out[(off + sub_off) * vocab..].as_mut_ptr(),
                            sub_b * vocab,
                        );
                    }
                    sub_off += sub_b;
                }
                off += take;
            }
            let last_start = (tokens.len() - 1) * vocab;
            self.logits.copy_from_slice(&all_out[last_start..last_start + vocab]);
            self.logits_valid = true;
            Ok(())
        })();

        self.model.vk.free_buffer(dev_tmp);
        self.model.vk.free_buffer(host_tmp);
        res?;
        Ok(all_out)
    }

    fn validate_batch(&self, tokens: &[u32]) -> Result<(), String> {
        if self.pos.saturating_add(tokens.len()) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let vocab = self.model.cfg.vocab_size;
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= vocab {
                return Err(format!("dory2 token[{i}]={tok} out of range 0..{vocab}"));
            }
        }
        Ok(())
    }

    fn record_linear(
        &self,
        sm: SlabMat,
        x_off: u32,
        y_off: u32,
        batch: u32,
        y_row_stride: u32,
    ) -> Result<(), String> {
        let vk = &self.model.vk;
        let slab = &self.model.slabs[sm.slab_idx];
        match sm.mat {
            Dory2Mat::Bf16 {
                word_off,
                rows,
                cols,
            } => vk.dispatch(
                &vk.p_dory2_bf16_gemm,
                &[slab, &self.act_buf, &self.act_buf],
                &Dory2Bf16GemmPush {
                    rows,
                    cols,
                    w_word_off: word_off,
                    x_vec4_off: x_off / 4,
                    y_f32_off: y_off,
                    batch,
                    y_row_stride,
                },
                rows.div_ceil(4).min(65535),
                batch.div_ceil(4),
                1,
            ),
            Dory2Mat::Quant(ms) if ms.kind == MatKind::Fitq => vk.dispatch_fitq_mat(
                slab,
                &ms,
                &self.act_buf,
                &self.act_buf,
                &self.act_buf,
                x_off,
                self.off_rot,
                y_off,
                batch,
                y_row_stride,
            ),
            Dory2Mat::Quant(ms) => {
                if batch == 1 {
                    let x_use = if ms.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, x_off, self.off_rot, ms.cols, ms.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        x_off
                    };
                    vk.dispatch_mat_gemv(
                        slab,
                        &ms,
                        None,
                        &self.act_buf,
                        &self.act_buf,
                        x_use / 4,
                        y_off,
                        1.0,
                        0,
                    )
                } else {
                    let x_use = vk.prepare_batch_input(
                        &self.act_buf,
                        &self.q_buf,
                        &self.m_buf,
                        x_off,
                        self.off_rot,
                        ms.cols,
                        batch,
                        ms.had_log2,
                        &[&ms],
                    )?;
                    if ms.kind == MatKind::Q4G32
                        && ms.rows <= 512
                        && batch >= 8
                        && vk.p_q4_gemm_f16.is_none()
                        && let Some(p_dp4a) = &vk.p_q4_gemm_dp4a
                    {
                        return vk.dispatch(
                            p_dp4a,
                            &[slab, &self.q_buf, &self.m_buf, &self.act_buf],
                            &Q4GemmDp4aPush {
                                rows: ms.rows,
                                cols: ms.cols,
                                qs_word_off: ms.qs_word_off,
                                sc_word_off: ms.sc_word_off,
                                q_uvec4_off: 0,
                                meta_vec2_off: 0,
                                y_f32_off: y_off,
                                batch,
                                y_row_stride,
                            },
                            ms.rows.div_ceil(4).min(65535),
                            batch.div_ceil(4),
                            1,
                        );
                    }
                    vk.dispatch_mat_gemm(
                        slab,
                        &ms,
                        None,
                        &self.act_buf,
                        &self.q_buf,
                        &self.m_buf,
                        &self.act_buf,
                        x_use,
                        y_off,
                        batch,
                        y_row_stride,
                    )
                }
            }
        }
    }

    fn record_qkv(
        &self,
        q: SlabMat,
        k: SlabMat,
        v: SlabMat,
        x_off: u32,
        batch: u32,
    ) -> Result<(), String> {
        let vk = &self.model.vk;
        if let (Dory2Mat::Quant(qm), Dory2Mat::Quant(km), Dory2Mat::Quant(vm)) =
            (q.mat, k.mat, v.mat)
            && qm.kind != MatKind::Fitq
            && km.kind != MatKind::Fitq
            && vm.kind != MatKind::Fitq
            && qm.had_log2 == km.had_log2
            && km.had_log2 == vm.had_log2
        {
            if batch == 1 {
                let x_use = if qm.had_log2 > 0 {
                    vk.cmd_fwht(
                        &self.act_buf,
                        &self.act_buf,
                        x_off,
                        self.off_rot,
                        qm.cols,
                        qm.had_log2,
                    )?;
                    vk.barrier();
                    self.off_rot
                } else {
                    x_off
                };
                vk.dispatch_mat_gemv(
                    &self.model.slabs[q.slab_idx],
                    &qm,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    x_use / 4,
                    self.off_q,
                    1.0,
                    0,
                )?;
                vk.dispatch_mat_gemv(
                    &self.model.slabs[k.slab_idx],
                    &km,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    x_use / 4,
                    self.off_k,
                    1.0,
                    0,
                )?;
                vk.dispatch_mat_gemv(
                    &self.model.slabs[v.slab_idx],
                    &vm,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    x_use / 4,
                    self.off_v,
                    1.0,
                    0,
                )?;
                return Ok(());
            } else {
                let x_use = vk.prepare_batch_input(
                    &self.act_buf,
                    &self.q_buf,
                    &self.m_buf,
                    x_off,
                    self.off_rot,
                    qm.cols,
                    batch,
                    qm.had_log2,
                    &[&qm, &km, &vm],
                )?;
                vk.dispatch_mat_gemm(
                    &self.model.slabs[q.slab_idx],
                    &qm,
                    None,
                    &self.act_buf,
                    &self.q_buf,
                    &self.m_buf,
                    &self.act_buf,
                    x_use,
                    self.off_q,
                    batch,
                    qm.rows,
                )?;
                vk.dispatch_mat_gemm(
                    &self.model.slabs[k.slab_idx],
                    &km,
                    None,
                    &self.act_buf,
                    &self.q_buf,
                    &self.m_buf,
                    &self.act_buf,
                    x_use,
                    self.off_k,
                    batch,
                    km.rows,
                )?;
                vk.dispatch_mat_gemm(
                    &self.model.slabs[v.slab_idx],
                    &vm,
                    None,
                    &self.act_buf,
                    &self.q_buf,
                    &self.m_buf,
                    &self.act_buf,
                    x_use,
                    self.off_v,
                    batch,
                    vm.rows,
                )?;
                return Ok(());
            }
        }
        let mut rot_dirty = false;
        let mut qm_dirty = false;
        for (sm, y_off) in [(q, self.off_q), (k, self.off_k), (v, self.off_v)] {
            let writes_rot = match sm.mat {
                Dory2Mat::Quant(ms) if ms.kind == MatKind::Fitq => ms.fitq.rot_in > 1,
                Dory2Mat::Quant(ms) => ms.had_log2 > 0,
                Dory2Mat::Bf16 { .. } => false,
            };
            let writes_qm = match sm.mat {
                Dory2Mat::Quant(ms) if ms.kind != MatKind::Fitq => {
                    batch > 1 && ms.needs_dp4a_quant(vk, batch)
                }
                _ => false,
            };
            if (rot_dirty && writes_rot) || (qm_dirty && writes_qm) {
                vk.barrier();
                rot_dirty = false;
                qm_dirty = false;
            }
            self.record_linear(sm, x_off, y_off, batch, sm.mat.rows())?;
            if writes_rot {
                rot_dirty = true;
            }
            if writes_qm {
                qm_dirty = true;
            }
        }
        Ok(())
    }

    fn record_lm_head_into(&self, x_off: u32, dst_buf: &VkBuf, batch: u32) -> Result<(), String> {
        let m = &self.model;
        let vk = &m.vk;
        let vocab_u = m.cfg.vocab_size as u32;
        if m.lm_chunks.is_empty() {
            return Ok(());
        }
        let first_had = m.lm_chunks[0].mat.had_log2();
        let all_quant = m
            .lm_chunks
            .iter()
            .all(|c| matches!(c.mat, Dory2Mat::Quant(_)) && c.mat.had_log2() == first_had);

        if all_quant {
            if batch == 1 {
                let x_use = if first_had > 0 {
                    vk.cmd_fwht(
                        &self.act_buf,
                        &self.act_buf,
                        x_off,
                        self.off_rot,
                        m.cfg.hidden_size as u32,
                        first_had,
                    )?;
                    vk.barrier();
                    self.off_rot
                } else {
                    x_off
                };
                for c in &m.lm_chunks {
                    if let Dory2Mat::Quant(ms) = c.mat {
                        vk.dispatch_mat_gemv(
                            &c.slab,
                            &ms,
                            None,
                            &self.act_buf,
                            dst_buf,
                            x_use / 4,
                            c.row_start,
                            1.0,
                            0,
                        )?;
                    }
                }
            } else {
                let first_ms = match m.lm_chunks[0].mat {
                    Dory2Mat::Quant(ms) => ms,
                    Dory2Mat::Bf16 { .. } => unreachable!(),
                };
                let x_use = vk.prepare_batch_input(
                    &self.act_buf,
                    &self.q_buf,
                    &self.m_buf,
                    x_off,
                    self.off_rot,
                    first_ms.cols,
                    batch,
                    first_had,
                    &[&first_ms],
                )?;
                for c in &m.lm_chunks {
                    if let Dory2Mat::Quant(ms) = c.mat {
                        vk.dispatch_mat_gemm(
                            &c.slab,
                            &ms,
                            None,
                            &self.act_buf,
                            &self.q_buf,
                            &self.m_buf,
                            dst_buf,
                            x_use,
                            c.row_start,
                            batch,
                            vocab_u,
                        )?;
                    }
                }
            }
            return Ok(());
        }

        for c in &m.lm_chunks {
            match c.mat {
                Dory2Mat::Bf16 {
                    word_off,
                    rows,
                    cols,
                } => {
                    vk.dispatch(
                        &vk.p_dory2_bf16_gemm,
                        &[&c.slab, &self.act_buf, dst_buf],
                        &Dory2Bf16GemmPush {
                            rows,
                            cols,
                            w_word_off: word_off,
                            x_vec4_off: x_off / 4,
                            y_f32_off: c.row_start,
                            batch,
                            y_row_stride: vocab_u,
                        },
                        rows.div_ceil(4).min(65535),
                        batch.div_ceil(4),
                        1,
                    )?;
                }
                Dory2Mat::Quant(ms) if ms.kind == MatKind::Fitq => {
                    return Err(format!(
                        "FITQ lm_head chunk (rows={}) is not supported on Vulkan",
                        ms.rows
                    ));
                }
                Dory2Mat::Quant(ms) => {
                    let x_use = vk.prepare_batch_input(
                        &self.act_buf,
                        &self.q_buf,
                        &self.m_buf,
                        x_off,
                        self.off_rot,
                        ms.cols,
                        batch,
                        ms.had_log2,
                        &[&ms],
                    )?;
                    vk.dispatch_mat_gemm(
                        &c.slab,
                        &ms,
                        None,
                        &self.act_buf,
                        &self.q_buf,
                        &self.m_buf,
                        dst_buf,
                        x_use,
                        c.row_start,
                        batch,
                        vocab_u,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn record_layer(
        &self,
        layer_idx: usize,
        k_loop: usize,
        cond_row: Option<usize>,
        batch: u32,
        pos0: usize,
        pending_res: Option<(usize, u32)>,
    ) -> Result<(usize, u32), String> {
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let prof = vk.is_profiling();
        let lw = &m.layers[layer_idx];
        let param_slab = &m.slabs[lw.param_slab_idx];
        let hs = cfg.hidden_size;
        let hs_u = hs as u32;
        let rank_u = cfg.adapter_rank as u32;

        let (prev_slab, prev_y_off, prev_gate_off) = match pending_res {
            Some((ps_idx, pg_off)) => (&m.slabs[ps_idx], self.off_y, pg_off),
            None => (param_slab, u32::MAX, u32::MAX),
        };
        let (gamma_off, beta_off) = match (&lw.cond, cond_row) {
            (Some(c), Some(row)) => (c.gamma_f32 + (row * hs) as u32, c.beta_f32 + (row * hs) as u32),
            _ => (u32::MAX, 0),
        };
        vk.dispatch(
            &vk.p_dory2_norm_cond,
            &[&self.act_buf, param_slab, prev_slab],
            &Dory2NormCondPush {
                mode: 0,
                hs: hs_u,
                in0_off: self.off_h,
                in1_off: 0,
                out0_off: self.off_x,
                out1_off: 0,
                w_off: lw.norm_f32,
                gamma_off,
                beta_off,
                mix_off: 0,
                prev_y_off,
                prev_gate_off,
                extra: 0,
                eps: cfg.rms_norm_eps,
            },
            batch,
            1,
            1,
        )?;
        vk.barrier();
        if prof {
            vk.prof_mark("norm_cond");
        }

        if let (Some(cond), Some(row)) = (&lw.cond, cond_row) {
            if batch == 1
                && let Dory2Mat::Quant(dn_ms) = cond.down.mat
                && dn_ms.kind == MatKind::Q4G32
                && dn_ms.had_log2 == 0
            {
                vk.dispatch(
                    &vk.p_dory2_q4_adapter_up,
                    &[
                        &m.slabs[cond.down.slab_idx],
                        param_slab,
                        &self.act_buf,
                        &self.act_buf,
                    ],
                    &Dory2Q4AdapterUpPush {
                        rows: dn_ms.rows,
                        cols: dn_ms.cols,
                        qs_word_off: dn_ms.qs_word_off,
                        sc_word_off: dn_ms.sc_word_off,
                        gate_off: 0,
                        ad_off: self.off_x,
                        x_off: self.off_ad_down,
                        batch,
                        x_row_stride: rank_u,
                        mode: 1,
                    },
                    dn_ms.rows,
                    batch,
                    1,
                )?;
            } else {
                self.record_linear(cond.down, self.off_x, self.off_ad_down, batch, rank_u)?;
            }
            vk.barrier();
            if prof {
                vk.prof_mark("adapter_down");
            }
            let ag_off = cond.adapter_gate_f32 + (row * cfg.adapter_rank) as u32;
            if batch == 1
                && let Dory2Mat::Quant(up_ms) = cond.up.mat
                && up_ms.kind == MatKind::Q4G32
                && up_ms.had_log2 == 0
            {
                vk.dispatch(
                    &vk.p_dory2_q4_adapter_up,
                    &[
                        &m.slabs[cond.up.slab_idx],
                        param_slab,
                        &self.act_buf,
                        &self.act_buf,
                    ],
                    &Dory2Q4AdapterUpPush {
                        rows: up_ms.rows,
                        cols: up_ms.cols,
                        qs_word_off: up_ms.qs_word_off,
                        sc_word_off: up_ms.sc_word_off,
                        gate_off: ag_off,
                        ad_off: self.off_ad_down,
                        x_off: self.off_x,
                        batch,
                        x_row_stride: hs_u,
                        mode: 0,
                    },
                    up_ms.rows.div_ceil(8),
                    batch,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("adapter_up");
                }
            } else {
                vk.dispatch(
                    &vk.p_dory2_elem,
                    &[&self.act_buf, param_slab],
                    &Dory2ElemPush {
                        mode: 1,
                        count: rank_u,
                        a_off: self.off_ad_down,
                        b_off: 0,
                        c_off: 0,
                        d_off: 0,
                        p0_off: ag_off,
                        p1_off: 0,
                        p2_off: 0,
                        scalar: 0.0,
                    },
                    rank_u.div_ceil(256),
                    batch,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("adapter_gate");
                }
                self.record_linear(cond.up, self.off_ad_down, self.off_y, batch, hs_u)?;
                vk.barrier();
                if prof {
                    vk.prof_mark("adapter_up");
                }
                vk.dispatch(
                    &vk.p_dory2_elem,
                    &[&self.act_buf, param_slab],
                    &Dory2ElemPush {
                        mode: 2,
                        count: hs_u,
                        a_off: self.off_x,
                        b_off: self.off_y,
                        c_off: 0,
                        d_off: 0,
                        p0_off: 0,
                        p1_off: 0,
                        p2_off: 0,
                        scalar: 0.0,
                    },
                    hs_u.div_ceil(256),
                    batch,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("adapter_add");
                }
            }
        }

        let v_idx = cfg.virtual_index(layer_idx, k_loop, self.loops);
        match &lw.mixer {
            VkLayerMixer::Mlp { up, down } => {
                let inter_u = cfg.intermediate_size as u32;
                self.record_linear(*up, self.off_x, self.off_mlp, batch, inter_u)?;
                vk.barrier();
                if prof {
                    vk.prof_mark("mlp_up");
                }
                vk.dispatch(
                    &vk.p_dory2_elem,
                    &[&self.act_buf, param_slab],
                    &Dory2ElemPush {
                        mode: 0,
                        count: inter_u,
                        a_off: self.off_mlp,
                        b_off: 0,
                        c_off: 0,
                        d_off: 0,
                        p0_off: 0,
                        p1_off: 0,
                        p2_off: 0,
                        scalar: 0.0,
                    },
                    inter_u.div_ceil(256),
                    batch,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("mlp_relu2");
                }
                self.record_linear(*down, self.off_mlp, self.off_y, batch, hs_u)?;
                vk.barrier();
                if prof {
                    vk.prof_mark("mlp_down");
                }
            }
            VkLayerMixer::Attention { q, k, v, o } => {
                let nh = cfg.num_attention_heads as u32;
                let nk = cfg.num_key_value_heads as u32;
                let hd = cfg.head_dim as u32;
                let kv_dim = nk * hd;
                let kv_buf_idx = match self.vbufs.slots[v_idx] {
                    VirtualSlot::Kv(idx) => idx,
                    _ => return Err(format!("dory2 KV slot mismatch at layer {layer_idx}")),
                };
                let kv_buf = &self.vbufs.kv_bufs[kv_buf_idx];

                self.record_qkv(*q, *k, *v, self.off_x, batch)?;
                vk.barrier();
                if prof {
                    vk.prof_mark("attn_qkv");
                }

                vk.dispatch(
                    &vk.p_qknorm_rope_q8,
                    &[&self.act_buf, param_slab, &self.act_buf, kv_buf],
                    &QkNormRopeQ8Push {
                        n_heads: 0,
                        n_kv: nk,
                        hd,
                        rope_angles: 0,
                        rope_pair_stride: 0,
                        rope_denom: 1,
                        q_in_off: 0,
                        k_in_off: self.off_k,
                        v_in_off: self.off_v,
                        q_out_off: 0,
                        gate_out_off: u32::MAX,
                        q_norm_off: u32::MAX,
                        k_norm_off: u32::MAX,
                        kv_k_q8_off: self.vbufs.kv_k_q8,
                        kv_k_sc_off: self.vbufs.kv_k_sc,
                        kv_v_q8_off: self.vbufs.kv_v_q8,
                        kv_v_sc_off: self.vbufs.kv_v_sc,
                        kv_slot: pos0 as u32,
                        kv_stride: kv_dim,
                        pos: pos0 as u32,
                        rope_theta: 10000.0,
                        eps: cfg.rms_norm_eps,
                        norm_v: 0,
                        mrope_off: u32::MAX,
                    },
                    nk,
                    batch,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("kv_write");
                }

                vk.dispatch_attn_q8(
                    &self.act_buf,
                    kv_buf,
                    &self.act_buf,
                    &self.act_buf,
                    &AttnQ8Push {
                        n_heads: nh,
                        n_kv: nk,
                        hd,
                        kv_stride: kv_dim,
                        kv_cap: self.max_ctx as u32,
                        is_sliding: 0,
                        start_pos: 0,
                        seq_len: (pos0 + 1) as u32,
                        q_off: self.off_q,
                        k_q8_off: self.vbufs.kv_k_q8,
                        k_sc_off: self.vbufs.kv_k_sc,
                        v_q8_off: self.vbufs.kv_v_q8,
                        v_sc_off: self.vbufs.kv_v_sc,
                        gate_off: u32::MAX,
                        out_off: self.off_attn_out,
                        scale: 1.0 / (hd as f32).sqrt(),
                    },
                    batch,
                    None,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("attn");
                }

                self.record_linear(*o, self.off_attn_out, self.off_y, batch, hs_u)?;
                vk.barrier();
                if prof {
                    vk.prof_mark("attn_o");
                }
            }
            VkLayerMixer::Gdp {
                in_mat,
                out_mat,
                conv_w_f32,
                a_log_f32,
                dt_bias_f32,
                norm_w_f32,
            } => {
                let (conv_off, s_off) = match self.vbufs.slots[v_idx] {
                    VirtualSlot::Gdp { conv_off, s_off } => (conv_off, s_off),
                    _ => return Err(format!("dory2 GDP slot mismatch at layer {layer_idx}")),
                };
                let state_buf = self
                    .vbufs
                    .state_buf
                    .as_ref()
                    .ok_or_else(|| "dory2 missing GDP state buffer".to_string())?;
                let conv_ch = cfg.conv_channels() as u32;
                let gdp_in_rows = cfg.gdp_in_rows() as u32;
                let vd = cfg.gdp_value_total() as u32;
                let hk = cfg.gdp_key_heads as u32;
                let hv = cfg.gdp_value_heads as u32;
                let grp_len = vd / hk;

                self.record_linear(*in_mat, self.off_x, self.off_gdp_in, batch, gdp_in_rows)?;
                vk.barrier();
                if prof {
                    vk.prof_mark("gdp_in");
                }

                vk.dispatch(
                    &vk.p_qwen4_conv_silu,
                    &[&self.act_buf, param_slab, state_buf, &self.act_buf],
                    &Qwen4ConvSiluPush {
                        qkv_dim: conv_ch,
                        z_dim: 0,
                        in_stride: gdp_in_rows,
                        in_off: self.off_gdp_in,
                        w_off: *conv_w_f32,
                        hist_off: conv_off,
                        out_off: self.off_conv,
                        z_out_off: 0,
                        batch,
                    },
                    conv_ch.div_ceil(64),
                    1,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("gdp_conv");
                }

                let kq_prenormed = if batch > 1 {
                    let writes_u = cfg.gdp_writes as u32;
                    let v_len = writes_u * vd;
                    vk.dispatch(
                        &vk.p_dory2_norm_cond,
                        &[&self.act_buf, param_slab, param_slab],
                        &Dory2NormCondPush {
                            mode: 3,
                            hs: cfg.gdp_key_dim as u32,
                            in0_off: self.off_conv,
                            in1_off: conv_ch,
                            out0_off: v_len,
                            out1_off: hk,
                            w_off: 0,
                            gamma_off: 0,
                            beta_off: 0,
                            mix_off: 0,
                            prev_y_off: u32::MAX,
                            prev_gate_off: u32::MAX,
                            extra: writes_u,
                            eps: 1e-6,
                        },
                        hk,
                        batch,
                        1,
                    )?;
                    vk.barrier();
                    if prof {
                        vk.prof_mark("gdp_kq_norm");
                    }
                    1u32
                } else {
                    0u32
                };

                let gdp_tiles = (cfg.gdp_value_dim as u32).div_ceil(8);
                vk.dispatch(
                    &vk.p_dory2_gdp,
                    &[&self.act_buf, &self.act_buf, param_slab, state_buf, &self.act_buf],
                    &Dory2GdpPush {
                        n_vh: hv,
                        d_v: cfg.gdp_value_dim as u32,
                        n_kh: hk,
                        d_k: cfg.gdp_key_dim as u32,
                        writes: cfg.gdp_writes as u32,
                        batch,
                        conv_off: self.off_conv,
                        conv_stride: conv_ch,
                        in_off: self.off_gdp_in,
                        in_stride: gdp_in_rows,
                        a_log_off: *a_log_f32,
                        dt_bias_off: *dt_bias_f32,
                        state_s_off: s_off,
                        y_off: self.off_gdp_out,
                        kq_prenormed,
                    },
                    hv * gdp_tiles,
                    1,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("gdp_rec");
                }

                vk.dispatch(
                    &vk.p_rmsnorm_batch,
                    &[&self.act_buf, param_slab, &self.act_buf],
                    &RmsNormBatchPush {
                        group_size: grp_len,
                        tok_stride: vd,
                        x_off: self.off_gdp_out,
                        w_off: *norm_w_f32,
                        y_off: self.off_gdp_norm,
                        eps: cfg.rms_norm_eps,
                    },
                    hk,
                    batch,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("gdp_norm");
                }

                self.record_linear(*out_mat, self.off_gdp_norm, self.off_y, batch, hs_u)?;
                vk.barrier();
                if prof {
                    vk.prof_mark("gdp_out");
                }
            }
        }

        let gate_off = match (&lw.cond, cond_row) {
            (Some(cond), Some(row)) => cond.gate_f32 + (row * hs) as u32,
            _ => u32::MAX,
        };
        Ok((lw.param_slab_idx, gate_off))
    }

    fn flush_residual(&self, pending: (usize, u32), batch: u32) -> Result<(), String> {
        let m = &self.model;
        let vk = &m.vk;
        let hs_u = m.cfg.hidden_size as u32;
        let (ps_idx, gate_off) = pending;
        let param_slab = &m.slabs[ps_idx];
        if gate_off != u32::MAX {
            vk.dispatch(
                &vk.p_dory2_elem,
                &[&self.act_buf, param_slab],
                &Dory2ElemPush {
                    mode: 3,
                    count: hs_u,
                    a_off: self.off_h,
                    b_off: self.off_y,
                    c_off: 0,
                    d_off: 0,
                    p0_off: gate_off,
                    p1_off: 0,
                    p2_off: 0,
                    scalar: 0.0,
                },
                hs_u.div_ceil(256),
                batch,
                1,
            )?;
        } else {
            vk.dispatch(
                &vk.p_dory2_elem,
                &[&self.act_buf, param_slab],
                &Dory2ElemPush {
                    mode: 2,
                    count: hs_u,
                    a_off: self.off_h,
                    b_off: self.off_y,
                    c_off: 0,
                    d_off: 0,
                    p0_off: 0,
                    p1_off: 0,
                    p2_off: 0,
                    scalar: 0.0,
                },
                hs_u.div_ceil(256),
                batch,
                1,
            )?;
        }
        Ok(())
    }

    fn run_chunk(&mut self, tokens: &[u32], out_mode: HeadOutMode) -> Result<u32, String> {
        self.validate_batch(tokens)?;
        let b = tokens.len();
        let b_u = b as u32;
        let pos0 = self.pos;
        let hs = self.model.cfg.hidden_size;
        let hs_u = hs as u32;
        let vocab = self.model.cfg.vocab_size;
        let ni = self.model.cfg.n_input_layers;
        let nr = self.model.cfg.n_recurrent_layers;
        let loops = self.loops;

        for (i, &tok) in tokens.iter().enumerate() {
            self.model.weights.lookup_row_f32(
                "token_embd.weight",
                tok as usize,
                &mut self.embed_tmp[i * hs..(i + 1) * hs],
            )?;
        }
        // SAFETY: io_buf is coherent host-visible memory with at least b * hs f32s at io_embed_f32.
        unsafe {
            ptr::copy_nonoverlapping(
                self.embed_tmp.as_ptr(),
                (self.io_buf.mapped as *mut f32).add(self.io_embed_f32 as usize),
                b * hs,
            );
        }

        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let prof = vk.is_profiling();
        let max_submit_macs = vk.max_submit_macs();
        let mut accum_macs = 0u64;

        vk.begin_batch()?;
        if prof {
            vk.prof_begin();
        }
        vk.cmd_copy(
            &self.io_buf,
            self.io_embed_f32 as usize * 4,
            &self.act_buf,
            self.off_h as usize * 4,
            b * hs * 4,
        );
        vk.barrier_transfer();
        if prof {
            vk.prof_mark("upload");
        }

        let mut pending_res: Option<(usize, u32)> = None;
        for l in 0..ni {
            let l_macs = dory2_layer_macs(cfg, &m.layers[l], b, pos0);
            if accum_macs > 0 && accum_macs.saturating_add(l_macs) > max_submit_macs {
                vk.split_submit()?;
                accum_macs = 0;
            }
            accum_macs = accum_macs.saturating_add(l_macs);
            pending_res = Some(self.record_layer(l, 0, None, b_u, pos0, pending_res)?);
        }

        for k in 0..loops {
            let cond_row = cfg.cond_index(loops, k);
            if k == 0 {
                if pending_res.is_some() {
                    vk.dispatch(
                        &vk.p_dory2_norm_cond,
                        &[&self.act_buf, &m.loop_param_slab, &m.loop_param_slab],
                        &Dory2NormCondPush {
                            mode: 1,
                            hs: hs_u,
                            in0_off: self.off_state,
                            in1_off: self.off_h_in,
                            out0_off: self.off_li,
                            out1_off: self.off_h,
                            w_off: 0,
                            gamma_off: 0,
                            beta_off: 0,
                            mix_off: 0,
                            prev_y_off: self.off_y,
                            prev_gate_off: u32::MAX,
                            extra: 0,
                            eps: cfg.rms_norm_eps,
                        },
                        b_u,
                        1,
                        1,
                    )?;
                    pending_res = None;
                } else {
                    vk.dispatch(
                        &vk.p_dory2_elem,
                        &[&self.act_buf, &m.loop_param_slab],
                        &Dory2ElemPush {
                            mode: 5,
                            count: hs_u,
                            a_off: self.off_h,
                            b_off: self.off_h_in,
                            c_off: self.off_state,
                            d_off: 0,
                            p0_off: 0,
                            p1_off: 0,
                            p2_off: 0,
                            scalar: 0.0,
                        },
                        hs_u.div_ceil(256),
                        b_u,
                        1,
                    )?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_dory2_norm_cond,
                        &[&self.act_buf, &m.loop_param_slab, &m.loop_param_slab],
                        &Dory2NormCondPush {
                            mode: 1,
                            hs: hs_u,
                            in0_off: self.off_state,
                            in1_off: self.off_h_in,
                            out0_off: self.off_li,
                            out1_off: self.off_h,
                            w_off: 0,
                            gamma_off: 0,
                            beta_off: 0,
                            mix_off: 0,
                            prev_y_off: u32::MAX,
                            prev_gate_off: u32::MAX,
                            extra: 0,
                            eps: cfg.rms_norm_eps,
                        },
                        b_u,
                        1,
                        1,
                    )?;
                }
            } else {
                let row_off = (cond_row * hs) as u32;
                vk.dispatch(
                    &vk.p_dory2_norm_cond,
                    &[&self.act_buf, &m.loop_param_slab, &m.loop_param_slab],
                    &Dory2NormCondPush {
                        mode: 2,
                        hs: hs_u,
                        in0_off: self.off_state,
                        in1_off: self.off_h_in,
                        out0_off: self.off_li,
                        out1_off: self.off_h,
                        w_off: m.entry_norm_f32,
                        gamma_off: m.entry_gamma_f32 + row_off,
                        beta_off: m.entry_beta_f32 + row_off,
                        mix_off: m.input_mix_f32 + row_off,
                        prev_y_off: u32::MAX,
                        prev_gate_off: u32::MAX,
                        extra: 0,
                        eps: cfg.rms_norm_eps,
                    },
                    b_u,
                    1,
                    1,
                )?;
            }
            vk.barrier();
            if prof {
                vk.prof_mark("loop_entry");
            }

            for l in ni..ni + nr {
                let l_macs = dory2_layer_macs(cfg, &m.layers[l], b, pos0);
                if accum_macs > 0 && accum_macs.saturating_add(l_macs) > max_submit_macs {
                    vk.split_submit()?;
                    accum_macs = 0;
                }
                accum_macs = accum_macs.saturating_add(l_macs);
                pending_res = Some(self.record_layer(l, k, Some(cond_row), b_u, pos0, pending_res)?);
            }

            let sp_mult = if matches!(m.state_proj.mat, Dory2Mat::Quant(ms) if ms.kind == MatKind::Fitq) {
                4u64
            } else {
                1u64
            };
            let sp_macs = (hs as u64)
                .saturating_mul(hs as u64)
                .saturating_mul(b as u64)
                .saturating_mul(sp_mult);
            if accum_macs > 0 && accum_macs.saturating_add(sp_macs) > max_submit_macs {
                vk.split_submit()?;
                accum_macs = 0;
            }
            accum_macs = accum_macs.saturating_add(sp_macs);
            if let Some(pr) = pending_res.take() {
                self.flush_residual(pr, b_u)?;
            }
            self.record_linear(m.state_proj, self.off_li, self.off_x, b_u, hs_u)?;
            vk.barrier();
            if prof {
                vk.prof_mark("state_proj");
            }

            let row_off = (cond_row * hs) as u32;
            vk.dispatch(
                &vk.p_dory2_elem,
                &[&self.act_buf, &m.loop_param_slab],
                &Dory2ElemPush {
                    mode: 4,
                    count: hs_u,
                    a_off: self.off_state,
                    b_off: self.off_h,
                    c_off: self.off_x,
                    d_off: 0,
                    p0_off: m.state_proj_bias_f32,
                    p1_off: m.base_alpha_f32,
                    p2_off: m.exit_gate_f32 + row_off,
                    scalar: if k == 0 { 1.0 } else { 0.0 },
                },
                hs_u.div_ceil(256),
                b_u,
                1,
            )?;
            vk.barrier();
            if prof {
                vk.prof_mark("loop_exit");
            }
        }

        vk.dispatch(
            &vk.p_dory2_elem,
            &[&self.act_buf, &m.loop_param_slab],
            &Dory2ElemPush {
                mode: 5,
                count: hs_u,
                a_off: self.off_state,
                b_off: self.off_h,
                c_off: u32::MAX,
                d_off: 0,
                p0_off: 0,
                p1_off: 0,
                p2_off: 0,
                scalar: 0.0,
            },
            hs_u.div_ceil(256),
            b_u,
            1,
        )?;
        vk.barrier();
        if prof {
            vk.prof_mark("loop_exit");
        }

        let out_row = loops - 1;
        for l in ni + nr..cfg.num_layers() {
            let l_macs = dory2_layer_macs(cfg, &m.layers[l], b, pos0);
            if accum_macs > 0 && accum_macs.saturating_add(l_macs) > max_submit_macs {
                vk.split_submit()?;
                accum_macs = 0;
            }
            accum_macs = accum_macs.saturating_add(l_macs);
            pending_res = Some(self.record_layer(l, 0, Some(out_row), b_u, pos0, pending_res)?);
        }

        match out_mode {
            HeadOutMode::None => {
                if let Some(pr) = pending_res.take() {
                    self.flush_residual(pr, b_u)?;
                    vk.barrier();
                    if prof {
                        vk.prof_mark("residual");
                    }
                }
                vk.submit_and_wait()?;
                self.pos += b;
                self.logits_valid = false;
                Ok(0)
            }
            HeadOutMode::FullLogits | HeadOutMode::Argmax => {
                let lm_macs = (vocab as u64).saturating_mul(hs as u64);
                if accum_macs > 0 && accum_macs.saturating_add(lm_macs) > max_submit_macs {
                    vk.split_submit()?;
                }
                let last_h_off = self.off_h + ((b - 1) * hs) as u32;
                let (prev_slab, prev_y_off, prev_gate_off) = match pending_res.take() {
                    Some((ps_idx, pg_off)) => (
                        &m.slabs[ps_idx],
                        self.off_y + ((b - 1) * hs) as u32,
                        pg_off,
                    ),
                    None => (&m.final_norm_slab, u32::MAX, u32::MAX),
                };
                vk.dispatch(
                    &vk.p_dory2_norm_cond,
                    &[&self.act_buf, &m.final_norm_slab, prev_slab],
                    &Dory2NormCondPush {
                        mode: 0,
                        hs: hs_u,
                        in0_off: last_h_off,
                        in1_off: 0,
                        out0_off: self.off_x,
                        out1_off: 0,
                        w_off: m.final_norm_f32,
                        gamma_off: u32::MAX,
                        beta_off: 0,
                        mix_off: 0,
                        prev_y_off,
                        prev_gate_off,
                        extra: 0,
                        eps: cfg.rms_norm_eps,
                    },
                    1,
                    1,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("lm_norm");
                }
                self.record_lm_head_into(self.off_x, &self.logits_dev_buf, 1)?;
                if matches!(out_mode, HeadOutMode::Argmax) {
                    vk.barrier();
                    if prof {
                        vk.prof_mark("lm_head");
                    }
                    vk.cmd_argmax(
                        &self.logits_dev_buf,
                        &self.argmax_val_buf,
                        &self.argmax_idx_buf,
                        &self.io_buf,
                        0,
                        vocab as u32,
                        vocab as u32,
                        1,
                        self.io_id_u32,
                        0.0,
                    )?;
                    if prof {
                        vk.prof_mark("argmax");
                    }
                    vk.submit_and_wait()?;
                    // SAFETY: io_buf is coherent host-visible memory with argmax u32 at io_id_u32.
                    let tok = unsafe { *(self.io_buf.mapped as *const u32).add(self.io_id_u32 as usize) };
                    self.pos += b;
                    self.logits_valid = false;
                    Ok(tok)
                } else {
                    vk.barrier_transfer();
                    if prof {
                        vk.prof_mark("lm_head");
                    }
                    vk.cmd_copy(
                        &self.logits_dev_buf,
                        0,
                        &self.io_buf,
                        self.io_logits_f32 as usize * 4,
                        vocab * 4,
                    );
                    if prof {
                        vk.prof_mark("readback");
                    }
                    vk.submit_and_wait()?;
                    // SAFETY: io_buf is coherent host-visible memory with vocab f32s at io_logits_f32.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize),
                            self.logits.as_mut_ptr(),
                            vocab,
                        );
                    }
                    self.pos += b;
                    self.logits_valid = true;
                    Ok(0)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk::MatSlice;

    fn mk_dory2_cfg() -> Dory2Config {
        Dory2Config {
            vocab_size: 320,
            hidden_size: 256,
            intermediate_size: 512,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            gdp_value_heads: 8,
            gdp_value_dim: 32,
            gdp_key_heads: 2,
            gdp_key_dim: 64,
            gdp_writes: 3,
            conv_kernel: 4,
            n_input_layers: 1,
            n_recurrent_layers: 1,
            n_output_layers: 1,
            adapter_rank: 32,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 1024,
            layer_kinds: vec![
                Dory2LayerKind::Gdp,
                Dory2LayerKind::Attention,
                Dory2LayerKind::Mlp,
            ],
            max_loops: 2,
            default_loops: 2,
            eos_token_ids: vec![2],
        }
    }

    fn mk_mat(rows: u32, cols: u32, kind: MatKind) -> SlabMat {
        SlabMat {
            slab_idx: 0,
            mat: Dory2Mat::Quant(MatSlice {
                rows,
                cols,
                kind,
                ..Default::default()
            }),
        }
    }

    #[test]
    fn dory2_layer_macs_weights_fitq_4x() {
        let cfg = mk_dory2_cfg();
        let b = 32usize;
        let pos0 = 8usize;
        let (q4, fq) = (MatKind::Q4G32, MatKind::Fitq);
        let attn_extra = 2u64 * (b as u64) * 4 * ((pos0 + b) as u64) * 64;
        let attn_mat = (256 * 256 + 128 * 256 + 128 * 256 + 256 * 256) as u64 * b as u64;
        let cond_mat = (32 * 256 + 256 * 32) as u64 * b as u64;
        let mk_attn = |k| VkDory2Layer {
            param_slab_idx: 0,
            norm_f32: 0,
            cond: Some(super::super::model::VkLoopCond {
                down: mk_mat(32, 256, k),
                up: mk_mat(256, 32, k),
                gamma_f32: 0,
                beta_f32: 0,
                gate_f32: 0,
                adapter_gate_f32: 0,
            }),
            mixer: VkLayerMixer::Attention {
                q: mk_mat(256, 256, k),
                k: mk_mat(128, 256, k),
                v: mk_mat(128, 256, k),
                o: mk_mat(256, 256, k),
            },
        };
        assert_eq!(dory2_layer_macs(&cfg, &mk_attn(q4), b, pos0), attn_mat + cond_mat + attn_extra);
        assert_eq!(dory2_layer_macs(&cfg, &mk_attn(fq), b, pos0), 4 * (attn_mat + cond_mat) + attn_extra);

        let mlp_mat = (512 * 256 + 256 * 512) as u64 * b as u64;
        let mk_mlp = |k| VkDory2Layer {
            param_slab_idx: 0,
            norm_f32: 0,
            cond: None,
            mixer: VkLayerMixer::Mlp {
                up: mk_mat(512, 256, k),
                down: mk_mat(256, 512, k),
            },
        };
        assert_eq!(dory2_layer_macs(&cfg, &mk_mlp(q4), b, pos0), mlp_mat);
        assert_eq!(dory2_layer_macs(&cfg, &mk_mlp(fq), b, pos0), 4 * mlp_mat);

        let gdp_in_rows = cfg.gdp_in_rows() as u32;
        let vd = cfg.gdp_value_total() as u32;
        let gdp_mat = (gdp_in_rows as u64 * 256 + 256 * vd as u64) * b as u64;
        let gdp_extra = (b as u64) * (cfg.gdp_writes as u64 + 1) * (cfg.gdp_state_len() as u64) * 2;
        let mk_gdp = |k| VkDory2Layer {
            param_slab_idx: 0,
            norm_f32: 0,
            cond: None,
            mixer: VkLayerMixer::Gdp {
                in_mat: mk_mat(gdp_in_rows, 256, k),
                out_mat: mk_mat(256, vd, k),
                conv_w_f32: 0,
                a_log_f32: 0,
                dt_bias_f32: 0,
                norm_w_f32: 0,
            },
        };
        assert_eq!(dory2_layer_macs(&cfg, &mk_gdp(q4), b, pos0), gdp_mat + gdp_extra);
        assert_eq!(dory2_layer_macs(&cfg, &mk_gdp(fq), b, pos0), 4 * gdp_mat + gdp_extra);
    }
}
