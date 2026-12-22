//! 100%-GPU Vulkan Compute Gemma 4 (E4B / E2B) inference engine.
//! Executes all 42 layers (SWA + Full Attention, KV-sharing, PLE, GeGLU, layer_scalar) +
//! `final_norm` + `lm_head` in ONE Vulkan command buffer submission per token.

use std::ptr;
use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::handoff::{
    HandoffPhaseTimings, HandoffState, KvFormat, KvLayerF16, KvLayerQ8, KvStateHandoff,
    LayerState, VhfLayerRef, VhfLayerSpec, VhfTransferView, f16_head_major_to_q8g32,
    kv_q8_scale_offset, kv_q8_tensor_bytes, kv_slot_runs, q8g32_head_to_slot_major,
    q8g32_slot_to_head_major, q8g32_to_f16_head_major,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillRow, PrefillSpan, flatten_spans, spans_len};
use aegon_core::weights::WeightSource;

use crate::ops::{
    ActMulPush, AttnQ8Push, QkNormRopeQ8Push, RmsNormFusePush, RmsNormPush, SlabBuilder,
};
use crate::vk::{
    KvExportQ8Push, KvExportVhfPush, KvImportQ8Push, KvImportVhfPush, MatSlice, MixedLmHeadChunk,
    PendingHostBuf, VK_CONTEXT_SCRATCH_BYTES, VkBuf, VkContext, VkHostBuf,
    build_lm_head_chunks_auto, join_host_staging, packed_f32_bytes_u64, packed_matrix_bytes_u64,
    push_matrix_auto, spawn_host_staging, vk_device_shares_system_ram,
};

const LAYERS_PER_SLAB: usize = 2; // Keep every slab < 110 MiB (strictly below Adreno/Mali 128 MiB maxStorageBufferRange)
const PREFILL_BATCH: usize = 128; // 128-token batched prefill via coalesced low-LDS 32x32 DP4A GEMM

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
    q: MatSlice,
    k: Option<MatSlice>,
    v: Option<MatSlice>,
    o: MatSlice,
    gate: MatSlice,
    up: MatSlice,
    down: MatSlice,
    ple_gate: Option<MatSlice>,
    ple_proj: Option<MatSlice>,
}

/// Deterministic MAC estimate for one Gemma 4 layer at batch `b` and starting KV position `pos0`,
/// used to split long GPU submissions at layer boundaries without wall-clock checks.
fn gemma4_layer_macs(cfg: &Gemma4Config, layer: &VkGemma4Layer, l: usize, b: usize, pos0: usize) -> u64 {
    let b64 = b as u64;
    let mat = |m: &MatSlice| (m.rows as u64).saturating_mul(m.cols as u64).saturating_mul(b64);
    let n_heads = cfg.num_attention_heads as u64;
    let hd = cfg.layer_head_dim(l) as u64;
    let eff_seq = if layer.is_sliding {
        ((pos0 + b) as u64).min(cfg.sliding_window as u64)
    } else {
        (pos0 + b) as u64
    };
    let mut acc = mat(&layer.q)
        .saturating_add(layer.k.as_ref().map_or(0, mat))
        .saturating_add(layer.v.as_ref().map_or(0, mat))
        .saturating_add(mat(&layer.o))
        .saturating_add(2u64.saturating_mul(b64).saturating_mul(n_heads).saturating_mul(eff_seq).saturating_mul(hd))
        .saturating_add(mat(&layer.gate))
        .saturating_add(mat(&layer.up))
        .saturating_add(mat(&layer.down));
    if let Some(pg) = &layer.ple_gate {
        acc = acc.saturating_add(mat(pg));
    }
    if let Some(pp) = &layer.ple_proj {
        acc = acc.saturating_add(mat(pp));
    }
    acc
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
    ple_model_proj: Option<MatSlice>,
    lm_chunks: Vec<MixedLmHeadChunk>,
    kv_total_u32: usize,
    max_ctx: usize,
}

unsafe impl Send for Gemma4VulkanModel {}
unsafe impl Sync for Gemma4VulkanModel {}

/// Metadata-only upper estimate of Vulkan device-local bytes required by a [`Gemma4VulkanModel`]
/// plus its active [`Gemma4VulkanSession`] (resident weight slabs, `lm_head`, Q8 KV cache,
/// activation/IO scratch, and prefill batch workspace). Allocates zero GPU buffers.
pub fn planned_gemma4_vulkan_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    let cfg = weights.load_gemma4_config()?;
    let hs = cfg.hidden_size;
    let ple_dim = cfg.hidden_size_per_layer_input;
    let first_shared = cfg.first_kv_shared_layer();

    let mut total = VK_CONTEXT_SCRATCH_BYTES;
    for l in 0..cfg.num_hidden_layers {
        let p = format!("l{l}");
        let shared = cfg.is_kv_shared(l);
        let hd = cfg.layer_head_dim(l);
        total = total
            .saturating_add(4 * packed_f32_bytes_u64(hs))
            .saturating_add(packed_f32_bytes_u64(hd))
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.q"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.o"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.gate"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.up"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.down"))?);
        if !shared {
            total = total
                .saturating_add(packed_f32_bytes_u64(hd))
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.k"))?)
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.v"))?);
        }
        if ple_dim > 0 {
            total = total
                .saturating_add(packed_f32_bytes_u64(hs))
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ple_gate"))?)
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ple_proj"))?);
        }
    }

    // Final norm slab + optional PLE projection + chunked lm_head ("embed").
    total = total.saturating_add(packed_f32_bytes_u64(hs));
    if ple_dim > 0 {
        total = total
            .saturating_add(packed_f32_bytes_u64(ple_dim))
            .saturating_add(packed_matrix_bytes_u64(weights, "ple_model_proj")?);
    }
    total = total.saturating_add(packed_matrix_bytes_u64(weights, "embed")?);

    // Session Q8_G32 KV cache.
    let mut kv_u32 = 0u64;
    for l in 0..first_shared {
        let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
        let hd = cfg.layer_head_dim(l);
        let kv_dim = cfg.num_key_value_heads * hd;
        let cap = if is_sliding {
            (cfg.sliding_window + PREFILL_BATCH).min(max_ctx)
        } else {
            max_ctx
        };
        let q8_w = (cap as u64).saturating_mul((kv_dim / 4) as u64);
        let sc_w = (cap as u64).saturating_mul((kv_dim / 64) as u64);
        kv_u32 = kv_u32.saturating_add(2 * (q8_w + sc_w));
    }
    total = total.saturating_add(kv_u32.saturating_mul(4));

    // Session decode/verify scratch + logits_dev + io_buf + prefill batch workspace.
    let inter = cfg.max_intermediate_size();
    let max_hd = cfg.head_dim.max(cfg.global_head_dim);
    let max_q = cfg.num_attention_heads * max_hd;
    let max_kv = cfg.num_key_value_heads * max_hd;
    let ple_total = cfg.num_hidden_layers * ple_dim;
    let max_rot = hs.max(inter).max(max_q).max(ple_dim).max(32);
    let decode_act_f32 = (VMAX as u64)
        .saturating_mul((3 * hs + 3 * max_q + 2 * max_kv + 2 * inter + 2 * ple_total + ple_dim + max_rot) as u64);
    let io_and_logits_f32 = ((VMAX + 1) as u64)
        .saturating_mul(cfg.vocab_size as u64)
        .saturating_add((VMAX as u64).saturating_mul((2 * hs + ple_total) as u64));
    let prod_ple = first_shared * ple_dim;
    let prefill_b = PREFILL_BATCH as u64;
    let prefill_f32 = prefill_b.saturating_mul(
        (4 * hs + 3 * max_q + 2 * max_kv + 3 * inter + 3 * prod_ple + ple_dim + max_rot) as u64,
    );
    let prefill_qm_bytes = prefill_b.saturating_mul((max_q_cols_gemma(hs, inter, max_q, ple_dim) * 5 / 4) as u64);
    total = total
        .saturating_add(decode_act_f32.saturating_mul(4))
        .saturating_add(io_and_logits_f32.saturating_mul(4))
        .saturating_add(prefill_f32.saturating_mul(4))
        .saturating_add(prefill_qm_bytes);

    Ok(total)
}

#[inline]
fn max_q_cols_gemma(hs: usize, inter: usize, max_q: usize, ple_dim: usize) -> usize {
    hs.max(inter).max(max_q).max(ple_dim).max(32)
}

impl Gemma4VulkanModel {
    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_gemma4_config()?;
        if vk_device_shares_system_ram() {
            let planned = planned_gemma4_vulkan_bytes(&weights, max_ctx)?;
            aegon_core::mem_guard::check_pinned_memory(planned, Some("try --backend hexagon"))?;
        }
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
            let cap = if is_sliding {
                (cfg.sliding_window + PREFILL_BATCH).min(max_ctx)
            } else {
                max_ctx
            };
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

                let q = push_matrix_auto(&mut sb, &weights, &format!("{p}.q"))?;
                let k = if !shared { Some(push_matrix_auto(&mut sb, &weights, &format!("{p}.k"))?) } else { None };
                let v = if !shared { Some(push_matrix_auto(&mut sb, &weights, &format!("{p}.v"))?) } else { None };
                if let Some(km) = &k {
                    if km.had_log2 != q.had_log2 {
                        return Err(format!("mismatched had_log2 between {p}.q and {p}.k"));
                    }
                }
                if let Some(vm) = &v {
                    if vm.had_log2 != q.had_log2 {
                        return Err(format!("mismatched had_log2 between {p}.q and {p}.v"));
                    }
                }
                let o = push_matrix_auto(&mut sb, &weights, &format!("{p}.o"))?;
                let gate = push_matrix_auto(&mut sb, &weights, &format!("{p}.gate"))?;
                let up = push_matrix_auto(&mut sb, &weights, &format!("{p}.up"))?;
                if up.had_log2 != gate.had_log2 {
                    return Err(format!("mismatched had_log2 between {p}.gate and {p}.up"));
                }
                let down = push_matrix_auto(&mut sb, &weights, &format!("{p}.down"))?;
                let (ple_gate, ple_proj) = if cfg.hidden_size_per_layer_input > 0 {
                    (
                        Some(push_matrix_auto(&mut sb, &weights, &format!("{p}.ple_gate"))?),
                        Some(push_matrix_auto(&mut sb, &weights, &format!("{p}.ple_proj"))?),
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
                Some(push_matrix_auto(&mut norm_sb, &weights, "ple_model_proj")?),
            )
        } else {
            (0, None)
        };
        let final_norm_slab = norm_sb.upload(&vk)?;
        let lm_chunks = build_lm_head_chunks_auto(&vk, &weights, "embed")?;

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

    /// Borrow the target's tied embedding / `lm_head` GPU chunks (`[vocab_size, hidden_size]`).
    pub fn lm_chunks(&self) -> &[MixedLmHeadChunk] {
        &self.lm_chunks
    }

    /// Return the GPU KV buffer offsets and capacities for the last non-shared sliding layer
    /// and last non-shared full layer, used directly by the GPU Gemma 4 MTP drafter.
    pub fn mtp_kv_layout(&self) -> Result<Gemma4MtpKvLayout, String> {
        let cfg = &self.cfg;
        let first_shared = cfg.first_kv_shared_layer();
        let sl_idx = self.layers[..first_shared]
            .iter()
            .rposition(|l| l.is_sliding)
            .ok_or("Gemma4VulkanModel::mtp_kv_layout: no non-shared sliding KV layer")?;
        let fl_idx = self.layers[..first_shared]
            .iter()
            .rposition(|l| !l.is_sliding)
            .ok_or("Gemma4VulkanModel::mtp_kv_layout: no non-shared full KV layer")?;
        let sl = &self.layers[sl_idx];
        let fl = &self.layers[fl_idx];
        Ok(Gemma4MtpKvLayout {
            sliding: Gemma4MtpKvLayerLayout {
                k_q8_off: sl.kv_k_q8,
                k_sc_off: sl.kv_k_sc,
                v_q8_off: sl.kv_v_q8,
                v_sc_off: sl.kv_v_sc,
                kv_cap: sl.kv_cap,
                head_dim: cfg.head_dim as u32,
                n_kv_heads: cfg.num_key_value_heads as u32,
            },
            full: Gemma4MtpKvLayerLayout {
                k_q8_off: fl.kv_k_q8,
                k_sc_off: fl.kv_k_sc,
                v_q8_off: fl.kv_v_q8,
                v_sc_off: fl.kv_v_sc,
                kv_cap: fl.kv_cap,
                head_dim: cfg.global_head_dim as u32,
                n_kv_heads: cfg.num_key_value_heads as u32,
            },
            sliding_window: cfg.sliding_window as u32,
        })
    }
}

/// GPU Q8_G32 KV cache layout for one target Gemma 4 layer bound directly by the GPU MTP drafter.
#[derive(Clone, Copy, Debug)]
pub struct Gemma4MtpKvLayerLayout {
    pub k_q8_off: u32,
    pub k_sc_off: u32,
    pub v_q8_off: u32,
    pub v_sc_off: u32,
    pub kv_cap: u32,
    pub head_dim: u32,
    pub n_kv_heads: u32,
}

/// Paired sliding + full target KV cache layout for the GPU Gemma 4 MTP drafter.
#[derive(Clone, Copy, Debug)]
pub struct Gemma4MtpKvLayout {
    pub sliding: Gemma4MtpKvLayerLayout,
    pub full: Gemma4MtpKvLayerLayout,
    pub sliding_window: u32,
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

const VMAX: usize = 8;

enum Gemma4OutMode<'a> {
    NoLogits,
    FullLogitsSingle,
    FullLogitsBatch(&'a mut Vec<Vec<f32>>),
    Argmax(&'a mut Vec<u32>),
}

pub use aegon_core::mtp::MtpKvSlots;

pub struct Gemma4VulkanSession {
    pub model: Arc<Gemma4VulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    kv_buf: VkBuf,
    act_buf: VkBuf,
    io_buf: VkBuf, // host-visible: [h_batch(VMAX*hs), ple_batch(VMAX*total_ple), ids(16), logits(vocab)]
    logits_dev_buf: VkBuf, // device-local: VMAX * vocab_size f32
    argmax_val_buf: VkBuf, // device-local: VMAX * 256 f32
    argmax_idx_buf: VkBuf, // device-local: VMAX * 256 u32
    off_h: u32,
    off_norm: u32,
    off_q_in: u32,
    off_q: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_o: u32,
    off_mlp_act: u32,
    off_mlp_up: u32,
    off_ple_all: u32,
    off_ple_tmp: u32,
    off_ple_gate: u32,
    off_rot: u32,
    io_ple_f32: u32,
    io_ids_u32: u32,
    io_logits_f32: u32,
    io_hidden_f32: u32,
    verify_io_buf: Option<VkBuf>, // lazily allocated only for full-logits B > 1
    verify_h_tmp: Vec<f32>,
    verify_ple_tmp: Vec<f32>,
    verify_hidden_buf: Vec<f32>,
    verify_hidden_rows: usize,
    mtp_kv_staging: Option<VkHostBuf>,
    handoff_staging: Option<VkHostBuf>,
    pending_staging: Option<PendingHostBuf>,
    last_handoff_phases: HandoffPhaseTimings,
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
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let kv_buf = model.vk.alloc_buffer(model.kv_total_u32 * 4, false)?;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h = cur; cur = align16(cur + (VMAX * hs) as u32);
        let off_norm = cur; cur = align16(cur + (VMAX * hs) as u32);
        let off_q_in = cur; cur = align16(cur + (VMAX * max_q) as u32);
        let off_q = cur; cur = align16(cur + (VMAX * max_q) as u32);
        let off_k = cur; cur = align16(cur + (VMAX * max_kv) as u32);
        let off_v = cur; cur = align16(cur + (VMAX * max_kv) as u32);
        let off_attn_out = cur; cur = align16(cur + (VMAX * max_q) as u32);
        let off_o = cur; cur = align16(cur + (VMAX * hs) as u32);
        let off_mlp_act = cur; cur = align16(cur + (VMAX * inter) as u32);
        let off_mlp_up = cur; cur = align16(cur + (VMAX * inter) as u32);
        let off_ple_all = cur; cur = align16(cur + (VMAX * ple_total).max(16) as u32);
        let off_ple_tmp = cur; cur = align16(cur + (VMAX * ple_total).max(16) as u32);
        let off_ple_gate = cur; cur = align16(cur + (VMAX * ple_dim).max(16) as u32);
        let max_rot = hs.max(inter).max(max_q).max(ple_dim).max(16);
        let off_rot = cur; cur = align16(cur + (VMAX * max_rot) as u32);

        let act_buf = model.vk.alloc_buffer(cur as usize * 4, false)?;

        let io_ple_f32 = align16((VMAX * hs) as u32);
        let io_ids_u32 = align16(io_ple_f32 + (VMAX * ple_total).max(16) as u32);
        let io_logits_f32 = align16(io_ids_u32 + 16);
        let io_hidden_f32 = align16(io_logits_f32 + cfg.vocab_size as u32);
        let io_total_f32 = align16(io_hidden_f32 + (VMAX * hs) as u32) as usize;
        let io_buf = model.vk.alloc_buffer(io_total_f32 * 4, true)?;
        let logits_dev_buf = model.vk.alloc_buffer(VMAX * cfg.vocab_size * 4, false)?;
        let argmax_val_buf = model.vk.alloc_buffer(VMAX * 256 * 4, false)?;
        let argmax_idx_buf = model.vk.alloc_buffer(VMAX * 256 * 4, false)?;

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            kv_buf,
            act_buf,
            io_buf,
            logits_dev_buf,
            argmax_val_buf,
            argmax_idx_buf,
            off_h,
            off_norm,
            off_q_in,
            off_q,
            off_k,
            off_v,
            off_attn_out,
            off_o,
            off_mlp_act,
            off_mlp_up,
            off_ple_all,
            off_ple_tmp,
            off_ple_gate,
            off_rot,
            io_ple_f32,
            io_ids_u32,
            io_logits_f32,
            io_hidden_f32,
            verify_io_buf: None,
            verify_h_tmp: vec![0.0f32; VMAX * hs],
            verify_ple_tmp: vec![0.0f32; VMAX * ple_total],
            verify_hidden_buf: vec![0.0f32; VMAX * hs],
            verify_hidden_rows: 0,
            mtp_kv_staging: None,
            handoff_staging: None,
            pending_staging: None,
            last_handoff_phases: HandoffPhaseTimings::default(),
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.verify_hidden_rows = 0;
    }

    /// Borrow the session's device-local Q8_G32 KV cache buffer directly (used by GPU MTP drafter).
    pub fn kv_buf(&self) -> &VkBuf {
        &self.kv_buf
    }

    /// Read-only variant of `read_mtp_kv` using a temporary staging buffer (used by test helpers).
    pub fn read_mtp_kv_readonly(
        &self,
        from: usize,
        to: usize,
        out: &mut MtpKvSlots,
    ) -> Result<(), String> {
        let mut tmp_staging: Option<VkHostBuf> = None;
        let res = self.read_mtp_kv_with_staging(from, to, out, &mut tmp_staging);
        if let Some(buf) = tmp_staging {
            self.model.vk.free_host_buffer(buf);
        }
        res
    }

    /// Post-final-norm hidden state (`len == hidden_size`) for `row` of the last
    /// `forward_verify_batch` / `forward_verify_argmax`, or `row == 0` after `forward_token` /
    /// `forward_token_argmax` / `prefill_tokens`.
    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        assert!(
            row < self.verify_hidden_rows,
            "verify_hidden row {row} out of range (last step had {} rows)",
            self.verify_hidden_rows
        );
        &self.verify_hidden_buf[row * hs..(row + 1) * hs]
    }

    /// Read K and V of the last non-shared sliding layer and last non-shared full layer for
    /// positions `[from, to)`, dequantized to f32 `[slot, kv_heads, head_dim]` matching
    /// `Gemma4CpuSession`. Returns `Err` if `[from, to)` is invalid or includes positions already
    /// evicted from the sliding window.
    pub fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        let mut staging = self.mtp_kv_staging.take();
        let res = self.read_mtp_kv_with_staging(from, to, out, &mut staging);
        self.mtp_kv_staging = staging;
        res
    }

    fn read_mtp_kv_with_staging(
        &self,
        from: usize,
        to: usize,
        out: &mut MtpKvSlots,
        staging_slot: &mut Option<VkHostBuf>,
    ) -> Result<(), String> {
        if from > to {
            return Err(format!("read_mtp_kv: invalid range [{from}, {to})"));
        }
        if to > self.pos {
            return Err(format!(
                "read_mtp_kv: end position {to} exceeds current session pos {}",
                self.pos
            ));
        }
        if from == to {
            out.sliding_k.clear();
            out.sliding_v.clear();
            out.full_k.clear();
            out.full_v.clear();
            return Ok(());
        }

        let cfg = &self.model.cfg;
        let first_shared = cfg.first_kv_shared_layer();
        let n_kv = cfg.num_key_value_heads;
        let last_sliding = self.model.layers[..first_shared]
            .iter()
            .rposition(|l| l.is_sliding);
        let last_full = self.model.layers[..first_shared]
            .iter()
            .rposition(|l| !l.is_sliding);

        if let Some(sl_idx) = last_sliding {
            let sl = &self.model.layers[sl_idx];
            let sw = cfg.sliding_window;
            let eff_win = sw.min(sl.kv_cap as usize);
            if self.pos > eff_win && from < self.pos - eff_win {
                return Err(format!(
                    "read_mtp_kv: position {from} evicted from sliding window (pos={}, sliding_window={sw}, cap={})",
                    self.pos, sl.kv_cap
                ));
            }
        }

        let n_slots = to - from;
        struct LayerPlan {
            layer_idx: usize,
            hd: usize,
            q8_stride: usize,
            sc_stride: usize,
            s0: usize,
            first_len: usize,
            second_len: usize,
            dst_k_q8: usize,
            dst_k_sc: usize,
            dst_v_q8: usize,
            dst_v_sc: usize,
        }

        let mut total_words = 0usize;
        let mut build_plan = |layer_idx: usize| -> LayerPlan {
            let layer = &self.model.layers[layer_idx];
            let hd = cfg.layer_head_dim(layer_idx);
            let kv_dim = n_kv * hd;
            let q8_stride = kv_dim / 4;
            let sc_stride = kv_dim / 64;
            let cap = layer.kv_cap as usize;
            let s0 = if layer.is_sliding { from % cap } else { from };
            let first_len = if layer.is_sliding { n_slots.min(cap - s0) } else { n_slots };
            let second_len = n_slots - first_len;
            let q8_words = n_slots * q8_stride;
            let sc_words = n_slots * sc_stride;
            let dst_k_q8 = total_words; total_words += q8_words;
            let dst_k_sc = total_words; total_words += sc_words;
            let dst_v_q8 = total_words; total_words += q8_words;
            let dst_v_sc = total_words; total_words += sc_words;
            LayerPlan {
                layer_idx,
                hd,
                q8_stride,
                sc_stride,
                s0,
                first_len,
                second_len,
                dst_k_q8,
                dst_k_sc,
                dst_v_q8,
                dst_v_sc,
            }
        };

        let sl_plan = last_sliding.map(&mut build_plan);
        let fl_plan = last_full.map(&mut build_plan);

        let total_bytes = total_words * 4;
        if total_bytes == 0 {
            out.sliding_k.clear();
            out.sliding_v.clear();
            out.full_k.clear();
            out.full_v.clear();
            return Ok(());
        }

        let need_alloc = match staging_slot {
            Some(b) => b.buf.size < total_bytes,
            None => true,
        };
        if need_alloc {
            if let Some(old) = staging_slot.take() {
                self.model.vk.free_host_buffer(old);
            }
            let alloc_bytes = total_bytes.max(64 * 1024);
            *staging_slot = Some(self.model.vk.alloc_host_cached_buffer(alloc_bytes)?);
        }

        let staging = staging_slot.as_ref().unwrap();
        let vk = &self.model.vk;
        vk.begin_batch()?;
        let copy_plan = |p: &LayerPlan| {
            let layer = &self.model.layers[p.layer_idx];
            for &(src_base_u32, dst_base_w, stride_w) in &[
                (layer.kv_k_q8 as usize, p.dst_k_q8, p.q8_stride),
                (layer.kv_k_sc as usize, p.dst_k_sc, p.sc_stride),
                (layer.kv_v_q8 as usize, p.dst_v_q8, p.q8_stride),
                (layer.kv_v_sc as usize, p.dst_v_sc, p.sc_stride),
            ] {
                let first_w = p.first_len * stride_w;
                vk.cmd_copy(
                    &self.kv_buf,
                    (src_base_u32 + p.s0 * stride_w) * 4,
                    &staging.buf,
                    dst_base_w * 4,
                    first_w * 4,
                );
                if p.second_len > 0 {
                    let second_w = p.second_len * stride_w;
                    vk.cmd_copy(
                        &self.kv_buf,
                        src_base_u32 * 4,
                        &staging.buf,
                        (dst_base_w + first_w) * 4,
                        second_w * 4,
                    );
                }
            }
        };
        if let Some(p) = &sl_plan { copy_plan(p); }
        if let Some(p) = &fl_plan { copy_plan(p); }
        vk.submit_and_wait()?;
        vk.invalidate_host_buf(staging, 0, total_bytes)?;

        let staged = unsafe { std::slice::from_raw_parts(staging.buf.mapped as *const u32, total_words) };

        #[inline]
        fn dequant_slots(
            q8: &[u32],
            sc: &[u32],
            n_slots: usize,
            n_kv: usize,
            hd: usize,
            out: &mut Vec<f32>,
        ) {
            let kv_dim = n_kv * hd;
            let q8_stride = kv_dim / 4;
            let sc_stride = kv_dim / 64;
            let hd_q8 = hd / 4;
            let hd_sc = hd / 64;
            out.resize(n_slots * kv_dim, 0.0);
            for s in 0..n_slots {
                for h in 0..n_kv {
                    let qrow = &q8[s * q8_stride + h * hd_q8..s * q8_stride + (h + 1) * hd_q8];
                    let srow = &sc[s * sc_stride + h * hd_sc..s * sc_stride + (h + 1) * hd_sc];
                    let dst = &mut out[s * kv_dim + h * hd..s * kv_dim + (h + 1) * hd];
                    for (g, d32) in dst.chunks_exact_mut(32).enumerate() {
                        let sw = srow[g >> 1];
                        let amax = aegon_core::quant::f16_to_f32(if (g & 1) == 0 {
                            sw as u16
                        } else {
                            (sw >> 16) as u16
                        });
                        let scale = amax * (1.0 / 127.0);
                        let words = &qrow[g * 8..g * 8 + 8];
                        for (wi, &w) in words.iter().enumerate() {
                            let b0 = ((w as i8).max(-127)) as f32 * scale;
                            let b1 = (((w >> 8) as i8).max(-127)) as f32 * scale;
                            let b2 = (((w >> 16) as i8).max(-127)) as f32 * scale;
                            let b3 = (((w >> 24) as i8).max(-127)) as f32 * scale;
                            let o = wi * 4;
                            d32[o] = b0;
                            d32[o + 1] = b1;
                            d32[o + 2] = b2;
                            d32[o + 3] = b3;
                        }
                    }
                }
            }
        }

        if let Some(p) = &sl_plan {
            let q8_w = n_slots * p.q8_stride;
            let sc_w = n_slots * p.sc_stride;
            dequant_slots(&staged[p.dst_k_q8..p.dst_k_q8 + q8_w], &staged[p.dst_k_sc..p.dst_k_sc + sc_w], n_slots, n_kv, p.hd, &mut out.sliding_k);
            dequant_slots(&staged[p.dst_v_q8..p.dst_v_q8 + q8_w], &staged[p.dst_v_sc..p.dst_v_sc + sc_w], n_slots, n_kv, p.hd, &mut out.sliding_v);
        } else {
            out.sliding_k.clear();
            out.sliding_v.clear();
        }
        if let Some(p) = &fl_plan {
            let q8_w = n_slots * p.q8_stride;
            let sc_w = n_slots * p.sc_stride;
            dequant_slots(&staged[p.dst_k_q8..p.dst_k_q8 + q8_w], &staged[p.dst_k_sc..p.dst_k_sc + sc_w], n_slots, n_kv, p.hd, &mut out.full_k);
            dequant_slots(&staged[p.dst_v_q8..p.dst_v_q8 + q8_w], &staged[p.dst_v_sc..p.dst_v_sc + sc_w], n_slots, n_kv, p.hd, &mut out.full_v);
        } else {
            out.full_k.clear();
            out.full_v.clear();
        }
        Ok(())
    }

    /// Unified bit-exact Gemma 4 forward pass for `tokens.len() in 1..=8`.
    /// Both plain decode (`B=1`) and speculative verify (`B=1..8`) execute the exact same shaders,
    /// fusion schedule, and GPU softcapping/argmax so every verified row is bit-identical to plain decode!
    fn run_forward_batch(&mut self, tokens: &[u32], out_mode: Gemma4OutMode<'_>) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > VMAX {
            return Err("Gemma4 forward batch expects 1..=8 tokens".into());
        }
        let mut rows = [PrefillRow::Token(0); VMAX];
        for (row, &tok) in rows.iter_mut().zip(tokens) {
            *row = PrefillRow::Token(tok);
        }
        self.run_forward_rows(&rows[..b], out_mode)
    }

    /// Forward pass of `run_forward_batch` for tokens or ready image rows.
    fn run_forward_rows(&mut self, rows: &[PrefillRow<'_>], out_mode: Gemma4OutMode<'_>) -> Result<(), String> {
        let b = rows.len();
        debug_assert!((1..=VMAX).contains(&b));
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let m = Arc::clone(&self.model);
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size;
        let hs_u = hs as u32;
        let eps = cfg.rms_norm_eps;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let b_u = b as u32;
        let compute_logits = !matches!(out_mode, Gemma4OutMode::NoLogits);

        let max_layers = if compute_logits {
            cfg.num_hidden_layers
        } else {
            cfg.first_kv_shared_layer()
        };
        let active_ple = max_layers * ple_dim;
        let active_ple_u = active_ple as u32;

        if b > 1 && matches!(out_mode, Gemma4OutMode::FullLogitsBatch(_)) && self.verify_io_buf.is_none() {
            self.verify_io_buf = Some(vk.alloc_buffer(VMAX * cfg.vocab_size * 4, true)?);
        }

        let prof = vk.is_profiling();
        let t_cpu0 = if prof { Some(std::time::Instant::now()) } else { None };
        let emb_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
        for t in 0..b {
            let hs_sl = &mut self.verify_h_tmp[t * hs..(t + 1) * hs];
            // Image rows are used as they are, with id 0 for the per-layer embedding.
            let tid = match rows[t] {
                PrefillRow::Token(tid) => {
                    m.weights.lookup_row_f32("embed", tid as usize, hs_sl)?;
                    for v in hs_sl.iter_mut() {
                        *v *= emb_scale;
                    }
                    tid as usize
                }
                PrefillRow::Embed(embed) => {
                    hs_sl.copy_from_slice(embed);
                    0
                }
            };
            if ple_dim > 0 {
                let ps = &mut self.verify_ple_tmp[t * active_ple..(t + 1) * active_ple];
                // lookup_row_f32 expects full ple_total slice when max_layers < num_hidden_layers
                if max_layers == cfg.num_hidden_layers {
                    m.weights.lookup_row_f32("ple", tid, ps)?;
                } else {
                    let full_len = cfg.num_hidden_layers * ple_dim;
                    let mut tmp = vec![0.0f32; full_len];
                    m.weights.lookup_row_f32("ple", tid, &mut tmp)?;
                    ps.copy_from_slice(&tmp[..active_ple]);
                }
                for v in ps.iter_mut() {
                    *v *= tok_scale;
                }
            }
        }
        unsafe {
            ptr::copy_nonoverlapping(self.verify_h_tmp.as_ptr() as *const u8, self.io_buf.mapped, b * hs * 4);
            if ple_dim > 0 && active_ple > 0 {
                let dst = self.io_buf.mapped.add(self.io_ple_f32 as usize * 4);
                ptr::copy_nonoverlapping(self.verify_ple_tmp.as_ptr() as *const u8, dst, b * active_ple * 4);
            }
        }
        let t_cpu1 = if prof { Some(std::time::Instant::now()) } else { None };

        vk.begin_batch()?;
        if prof { vk.prof_begin(); }
        vk.cmd_copy(&self.io_buf, 0, &self.act_buf, self.off_h as usize * 4, b * hs * 4);
        if ple_dim > 0 && active_ple > 0 {
            vk.cmd_copy(
                &self.io_buf,
                self.io_ple_f32 as usize * 4,
                &self.act_buf,
                self.off_ple_all as usize * 4,
                b * active_ple * 4,
            );
        }
        vk.barrier_transfer();
        if prof { vk.prof_mark("upload"); }

        // Overlap layer 0's pre-attn RMSNorm with ple_model_proj (both read off_h, write disjoint targets)!
        if max_layers > 0 {
            let l0 = &m.layers[0];
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &m.slabs[l0.slab_idx], &self.act_buf],
                &RmsNormPush {
                    group_size: hs_u,
                    x_off: self.off_h,
                    w_off: l0.in_norm_f32 | 0x8000_0000,
                    y_off: self.off_norm,
                    eps,
                },
                b_u, 1, 1,
            )?;
        }
        if let Some(mp) = &m.ple_model_proj {
            let mp_scale = (hs as f32).powf(-0.5);
            let mp_x = if mp.had_log2 > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_h, self.off_rot, b_u * hs_u, mp.had_log2)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_h
            };
            vk.dispatch_mat_verify(
                &m.final_norm_slab,
                mp,
                Some(active_ple_u),
                &self.act_buf,
                &self.act_buf,
                mp_x / 4,
                self.off_ple_tmp,
                b_u,
                active_ple_u,
                mp_scale,
                0,
                0,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, &m.final_norm_slab, &m.final_norm_slab],
                &RmsNormFusePush {
                    group_size: ple_dim as u32,
                    x_off: self.off_ple_tmp,
                    h_off: self.off_ple_all,
                    y_off: 0,
                    w1_off: m.ple_proj_norm_f32,
                    w2_off: u32::MAX,
                    eps,
                    x_scale: std::f32::consts::FRAC_1_SQRT_2,
                    h_scale: 1.0,
                },
                b_u * (max_layers as u32), 1, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("ple_init"); }
        } else if max_layers > 0 {
            vk.barrier();
            if prof { vk.prof_mark("norm"); }
        }

        let sw = cfg.sliding_window as u32;
        let max_submit_macs = vk.max_submit_macs();
        let mut accum_macs = 0u64;
        for l in 0..max_layers {
            let layer = &m.layers[l];
            let l_macs = gemma4_layer_macs(cfg, layer, l, b, pos0);
            if accum_macs > 0 && accum_macs.saturating_add(l_macs) > max_submit_macs {
                vk.split_submit()?;
                accum_macs = 0;
            }
            accum_macs = accum_macs.saturating_add(l_macs);
            let slab = &m.slabs[layer.slab_idx];
            let hd = cfg.layer_head_dim(l) as u32;
            let n_heads = cfg.num_attention_heads as u32;
            let n_kv = cfg.num_key_value_heads as u32;
            let q_dim = n_heads * hd;
            let kv_stride = n_kv * hd;

            // off_norm ALREADY holds rmsnorm(h, layer.in_norm) from pre-loop (l=0) or prior layer's fused epilogue!
            let qkv_x = if layer.q.had_log2 > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, layer.q.had_log2)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_norm
            };
            vk.dispatch_mat_verify(slab, &layer.q, None, &self.act_buf, &self.act_buf, qkv_x / 4, self.off_q_in, b_u, q_dim, 1.0, 0, 0)?;
            if !layer.shared {
                let km = layer.k.as_ref().unwrap();
                let vm = layer.v.as_ref().unwrap();
                vk.dispatch_mat_verify(slab, km, None, &self.act_buf, &self.act_buf, qkv_x / 4, self.off_k, b_u, kv_stride, 1.0, 0, 0)?;
                vk.dispatch_mat_verify(slab, vm, None, &self.act_buf, &self.act_buf, qkv_x / 4, self.off_v, b_u, kv_stride, 1.0, 0, 0)?;
            }
            vk.barrier();
            if prof { vk.prof_mark("qkv"); }

            // Single 2D batched Q/K norm + RoPE + V unit-norm + KV write across all b_u tokens!
            let (rope_angles, rope_theta) = if layer.is_sliding {
                (hd / 2, cfg.rope_theta_sliding)
            } else {
                (((hd as f32) * cfg.partial_rotary_factor_full * 0.5).round() as u32, cfg.rope_theta_full)
            };
            let kv_slot = if layer.is_sliding { (pos0 as u32) % layer.kv_cap } else { pos0 as u32 };
            let norm_v = if layer.is_sliding { (layer.kv_cap << 1) | 1 } else { 1 };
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
                    pos: pos0 as u32,
                    rope_theta,
                    eps,
                    norm_v,
                },
                wg_cnt, b_u, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("rope"); }

            // Single 2D batched GQA Attention (Q8_G32 KV cache, Gemma 4 scale = 1.0!)
            let start_pos = if layer.is_sliding && (pos0 as u32 + 1) > sw {
                (pos0 as u32 + 1) - sw
            } else {
                0
            };
            let seq_len = (pos0 as u32 + 1) - start_pos;
            vk.dispatch_attn_q8(
                &self.act_buf,
                &self.kv_buf,
                &self.act_buf,
                &self.act_buf,
                &AttnQ8Push {
                    n_heads,
                    n_kv,
                    hd,
                    kv_stride,
                    kv_cap: layer.kv_cap,
                    is_sliding: if layer.is_sliding { sw } else { 0 },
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
                b_u,
                None,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("attn"); }

            // O proj -> FUSED(post_attn_norm + residual add + pre_ffn_norm)
            let o_x = if layer.o.had_log2 > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, b_u * layer.o.cols, layer.o.had_log2)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_attn_out
            };
            vk.dispatch_mat_verify(slab, &layer.o, None, &self.act_buf, &self.act_buf, o_x / 4, self.off_o, b_u, hs_u, 1.0, 0, 0)?;
            vk.barrier();
            if prof { vk.prof_mark("o_proj"); }
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, slab, slab],
                &RmsNormFusePush {
                    group_size: hs_u,
                    x_off: self.off_o,
                    h_off: self.off_h,
                    y_off: self.off_norm,
                    w1_off: layer.post_attn_norm_f32,
                    w2_off: layer.pre_ffn_norm_f32,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                b_u, 1, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("norm"); }

            // Fused GeGLU MLP -> down
            let mlp_x = if layer.gate.had_log2 > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, layer.gate.had_log2)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_norm
            };
            vk.dispatch_mat_verify_glu(
                slab,
                &layer.gate,
                &layer.up,
                &self.act_buf,
                &self.act_buf,
                mlp_x / 4,
                self.off_mlp_act,
                self.off_mlp_up,
                b_u,
                layer.gate.rows,
                1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("ffn_gu"); }
            let down_x = if layer.down.had_log2 > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * layer.down.cols, layer.down.had_log2)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_mlp_act
            };
            vk.dispatch_mat_verify(slab, &layer.down, None, &self.act_buf, &self.act_buf, down_x / 4, self.off_o, b_u, hs_u, 1.0, 0, 0)?;
            vk.barrier();
            if prof { vk.prof_mark("ffn_down"); }

            // Determine next pre-norm weights (next layer's in_norm, or final_norm on last layer)
            let (next_w2_slab, next_w2_off) = if l + 1 < max_layers {
                let nl = &m.layers[l + 1];
                (&m.slabs[nl.slab_idx], nl.in_norm_f32)
            } else if compute_logits {
                (&m.final_norm_slab, m.final_norm_f32)
            } else {
                (slab, u32::MAX)
            };

            // Per-Layer Embedding (PLE) residual + layer_scalar + next pre-norm fusion
            if let (Some(pg), Some(pp)) = (&layer.ple_gate, &layer.ple_proj) {
                vk.dispatch(
                    &vk.p_rmsnorm_fuse,
                    &[&self.act_buf, slab, slab],
                    &RmsNormFusePush {
                        group_size: hs_u,
                        x_off: self.off_o,
                        h_off: self.off_h,
                        y_off: 0,
                        w1_off: layer.post_ffn_norm_f32,
                        w2_off: u32::MAX,
                        eps,
                        x_scale: 1.0,
                        h_scale: 1.0,
                    },
                    b_u, 1, 1,
                )?;
                vk.barrier();
                // FUSED(ple_gate GEMM + gelu_tanh * ple_all[t, l]) for all b_u tokens!
                let p_off = self.off_ple_all + (l * ple_dim) as u32;
                let pg_x = if pg.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_h, self.off_rot, b_u * pg.cols, pg.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_h
                };
                vk.dispatch_mat_verify(
                    slab,
                    pg,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    pg_x / 4,
                    self.off_ple_gate,
                    b_u,
                    ple_dim as u32,
                    1.0,
                    p_off,
                    active_ple_u,
                )?;
                vk.barrier();
                let pp_x = if pp.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_ple_gate, self.off_rot, b_u * pp.cols, pp.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_ple_gate
                };
                vk.dispatch_mat_verify(slab, pp, None, &self.act_buf, &self.act_buf, pp_x / 4, self.off_o, b_u, hs_u, 1.0, 0, 0)?;
                vk.barrier();
                // FUSED(post_ple_norm + residual add + layer.scalar + next in_norm/final_norm)
                vk.dispatch(
                    &vk.p_rmsnorm_fuse,
                    &[&self.act_buf, slab, next_w2_slab],
                    &RmsNormFusePush {
                        group_size: hs_u,
                        x_off: self.off_o,
                        h_off: self.off_h,
                        y_off: self.off_norm,
                        w1_off: layer.post_ple_norm_f32,
                        w2_off: next_w2_off,
                        eps,
                        x_scale: 1.0,
                        h_scale: layer.scalar,
                    },
                    b_u, 1, 1,
                )?;
                vk.barrier();
                if prof { vk.prof_mark("ple_layer"); }
            } else {
                vk.dispatch(
                    &vk.p_rmsnorm_fuse,
                    &[&self.act_buf, slab, next_w2_slab],
                    &RmsNormFusePush {
                        group_size: hs_u,
                        x_off: self.off_o,
                        h_off: self.off_h,
                        y_off: self.off_norm,
                        w1_off: layer.post_ffn_norm_f32,
                        w2_off: next_w2_off,
                        eps,
                        x_scale: 1.0,
                        h_scale: layer.scalar,
                    },
                    b_u, 1, 1,
                )?;
                vk.barrier();
                if prof { vk.prof_mark("norm"); }
            }
        }

        if compute_logits {
            let lm_macs = (cfg.vocab_size as u64)
                .saturating_mul(hs as u64)
                .saturating_mul(b as u64);
            if accum_macs > 0 && accum_macs.saturating_add(lm_macs) > max_submit_macs {
                vk.split_submit()?;
            }
            if max_layers == 0 {
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, &m.final_norm_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: hs_u,
                        x_off: self.off_h,
                        w_off: m.final_norm_f32 | 0x8000_0000,
                        y_off: self.off_norm,
                        eps,
                    },
                    b_u, 1, 1,
                )?;
                vk.barrier();
            }
            let lm_had = m.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
            let lm_x = if lm_had > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, lm_had)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_norm
            };
            let vocab_u = cfg.vocab_size as u32;
            let cap = cfg.final_logit_softcapping;
            for chunk in &m.lm_chunks {
                vk.dispatch_mat_verify(
                    &chunk.slab,
                    &chunk.mat,
                    None,
                    &self.act_buf,
                    &self.logits_dev_buf,
                    lm_x / 4,
                    chunk.row_start,
                    b_u,
                    vocab_u,
                    1.0,
                    0,
                    0,
                )?;
            }
            vk.barrier();
            if prof { vk.prof_mark("lm_head"); }
            match &out_mode {
                Gemma4OutMode::Argmax(_) => {
                    vk.cmd_argmax(
                        &self.logits_dev_buf,
                        &self.argmax_val_buf,
                        &self.argmax_idx_buf,
                        &self.io_buf,
                        0,
                        vocab_u,
                        vocab_u,
                        b_u,
                        self.io_ids_u32,
                        cap,
                    )?;
                    if prof { vk.prof_mark("argmax"); }
                }
                Gemma4OutMode::FullLogitsSingle => {
                    if cap > 0.0 {
                        vk.cmd_softcap(&self.logits_dev_buf, &self.io_buf, 0, self.io_logits_f32, vocab_u, cap)?;
                    } else {
                        vk.barrier_transfer();
                        vk.cmd_copy(&self.logits_dev_buf, 0, &self.io_buf, self.io_logits_f32 as usize * 4, cfg.vocab_size * 4);
                    }
                    if prof { vk.prof_mark("softcap"); }
                }
                Gemma4OutMode::FullLogitsBatch(_) => {
                    let (dst_buf, dst_off_f32) = if b == 1 {
                        (&self.io_buf, self.io_logits_f32)
                    } else {
                        (self.verify_io_buf.as_ref().unwrap(), 0u32)
                    };
                    if cap > 0.0 {
                        vk.cmd_softcap(&self.logits_dev_buf, dst_buf, 0, dst_off_f32, b_u * vocab_u, cap)?;
                    } else {
                        vk.barrier_transfer();
                        vk.cmd_copy(&self.logits_dev_buf, 0, dst_buf, dst_off_f32 as usize * 4, b * cfg.vocab_size * 4);
                    }
                    if prof { vk.prof_mark("softcap"); }
                }
                Gemma4OutMode::NoLogits => {}
            }
            // Piggyback post-final-norm hidden states (only b * hs * 4 bytes, <= 40 KB) onto existing readback.
            vk.barrier_transfer();
            vk.cmd_copy(
                &self.act_buf,
                self.off_norm as usize * 4,
                &self.io_buf,
                self.io_hidden_f32 as usize * 4,
                b * hs * 4,
            );
        }
        let t_cpu2 = if prof { Some(std::time::Instant::now()) } else { None };

        vk.submit_and_wait()?;
        let t_cpu3 = if prof { Some(std::time::Instant::now()) } else { None };
        self.pos += b;
        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize);
                ptr::copy_nonoverlapping(src, self.verify_hidden_buf.as_mut_ptr(), b * hs);
            }
            self.verify_hidden_rows = b;
        } else {
            self.verify_hidden_rows = 0;
        }

        match out_mode {
            Gemma4OutMode::NoLogits => {}
            Gemma4OutMode::FullLogitsSingle => {
                unsafe {
                    let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                    ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                }
            }
            Gemma4OutMode::FullLogitsBatch(out_logits) => {
                let (src_ptr, base_f32) = if b == 1 {
                    (self.io_buf.mapped as *const f32, self.io_logits_f32 as usize)
                } else {
                    (self.verify_io_buf.as_ref().unwrap().mapped as *const f32, 0usize)
                };
                out_logits.resize_with(b, || vec![0.0f32; cfg.vocab_size]);
                for t in 0..b {
                    out_logits[t].resize(cfg.vocab_size, 0.0);
                    unsafe {
                        let src = src_ptr.add(base_f32 + t * cfg.vocab_size);
                        ptr::copy_nonoverlapping(src, out_logits[t].as_mut_ptr(), cfg.vocab_size);
                    }
                }
            }
            Gemma4OutMode::Argmax(out_ids) => {
                out_ids.resize(b, 0);
                unsafe {
                    let src = (self.io_buf.mapped as *const u32).add(self.io_ids_u32 as usize);
                    ptr::copy_nonoverlapping(src, out_ids.as_mut_ptr(), b);
                }
            }
        }

        if prof && compute_logits {
            let t_cpu4 = std::time::Instant::now();
            static CNT_P: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            static CNT_V: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let show = if b == 1 {
                CNT_P.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 5
            } else if b == 4 {
                CNT_V.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
            } else {
                false
            };
            if show {
                let emb_ms = (t_cpu1.unwrap() - t_cpu0.unwrap()).as_secs_f64() * 1e3;
                let rec_ms = (t_cpu2.unwrap() - t_cpu1.unwrap()).as_secs_f64() * 1e3;
                let wait_ms = (t_cpu3.unwrap() - t_cpu2.unwrap()).as_secs_f64() * 1e3;
                let read_ms = (t_cpu4 - t_cpu3.unwrap()).as_secs_f64() * 1e3;
                eprint!("[PROF Gemma4 B={b}] CPU emb={emb_ms:.2} rec={rec_ms:.2} wait={wait_ms:.2} read={read_ms:.2}ms");
                if let Some((gtot, phases)) = vk.prof_collect_ms() {
                    eprint!(" | GPU total={gtot:.2}ms:");
                    for (k, v) in phases { eprint!(" {k}={v:.2}"); }
                }
                eprintln!();
            }
        }
        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.forward_row(PrefillRow::Token(token_id), compute_logits)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, compute_logits: bool) -> Result<(), String> {
        let mode = if compute_logits {
            Gemma4OutMode::FullLogitsSingle
        } else {
            Gemma4OutMode::NoLogits
        };
        self.run_forward_rows(&[row], mode)
    }

    /// Single-token greedy decode using the exact same unified forward pass + GPU softcap & argmax.
    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        let mut ids = Vec::with_capacity(1);
        self.run_forward_batch(&[token_id], Gemma4OutMode::Argmax(&mut ids))?;
        Ok(ids[0])
    }

    /// High-throughput batched Vulkan prefill for Gemma 4 supporting mixed token and image spans.
    /// Runs ONLY the KV-producer layers (`0..first_kv_shared_layer`) across all prefix rows in chunks,
    /// then runs the final prompt row through all layers + `lm_head`.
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
        let (rows, _) = flatten_spans(spans, self.pos as u32, false);
        if rows.len() <= 2 {
            for (i, inp) in rows.iter().enumerate() {
                self.forward_row(inp.row, i + 1 == rows.len())?;
            }
            return Ok(());
        }

        let prefix = &rows[..rows.len() - 1];
        let last_row = rows[rows.len() - 1].row;
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs_u = hs as u32;
        let inter = cfg.max_intermediate_size();
        let eps = cfg.rms_norm_eps;
        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q = cfg.num_attention_heads * max_hd;
        let max_kv = cfg.num_key_value_heads * max_hd;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let first_shared = cfg.first_kv_shared_layer();
        let prod_ple = first_shared * ple_dim;
        let batch_cap = std::env::var("AEGON_VK_PREFILL_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(16, PREFILL_BATCH))
            .unwrap_or(PREFILL_BATCH);
        let bmax = prefix.len().min(batch_cap);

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
        let b_gate = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_up = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_act = cur; cur = align16(cur + (bmax * inter) as u32);
        let b_ple_all = cur; cur = align16(cur + (bmax * prod_ple).max(16) as u32);
        let b_ple_tmp = cur; cur = align16(cur + (bmax * prod_ple).max(16) as u32);
        let b_ple_gate = cur; cur = align16(cur + (bmax * ple_dim).max(16) as u32);
        let max_q_cols = hs.max(inter).max(max_q).max(ple_dim).max(32);
        let b_rot = cur; cur = align16(cur + (bmax * max_q_cols) as u32);

        let batch_act = vk.alloc_buffer(cur as usize * 4, false)?;
        let in_ple_f32 = align16((bmax * hs) as u32);
        let batch_in = vk.alloc_buffer((in_ple_f32 as usize + (bmax * prod_ple).max(16)) * 4, true)?;
        let batch_q = vk.alloc_buffer(bmax * max_q_cols, false)?;
        let batch_m = vk.alloc_buffer(bmax * (max_q_cols / 32) * 8, false)?;
        let mut h_batch = vec![0.0f32; bmax * hs];
        let mut ple_batch = vec![0.0f32; bmax * prod_ple];
        let emb_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;

        let mut offset = 0usize;
        let res = (|| -> Result<(), String> {
            while offset < prefix.len() {
                let b = (prefix.len() - offset).min(bmax);
                let b_u = b as u32;
                let pos0 = self.pos;
                if pos0 + b >= self.max_ctx {
                    return Err("context length exceeded".into());
                }

                for t in 0..b {
                    let hs_sl = &mut h_batch[t * hs..(t + 1) * hs];
                    let ple_tid = match prefix[offset + t].row {
                        PrefillRow::Token(tid) => {
                            m.weights.lookup_row_f32("embed", tid as usize, hs_sl)?;
                            for v in hs_sl.iter_mut() {
                                *v *= emb_scale;
                            }
                            tid as usize
                        }
                        PrefillRow::Embed(embed) => {
                            hs_sl.copy_from_slice(embed);
                            0
                        }
                    };
                    if ple_dim > 0 {
                        let full_ple = cfg.num_hidden_layers * ple_dim;
                        m.weights.lookup_row_f32("ple", ple_tid, &mut self.verify_ple_tmp[..full_ple])?;
                        let dst = &mut ple_batch[t * prod_ple..(t + 1) * prod_ple];
                        for i in 0..prod_ple {
                            dst[i] = self.verify_ple_tmp[i] * tok_scale;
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
                    let mp_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_h, b_rot, mp.cols, b_u, mp.had_log2, &[mp])?;
                    vk.dispatch_mat_gemm(&m.final_norm_slab, mp, Some(prod_ple_u), &batch_act, &batch_q, &batch_m, &batch_act, mp_x, b_ple_tmp, b_u, prod_ple_u)?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: tot_ple, a_off: b_ple_tmp, b_off: b_ple_tmp, d_off: b_ple_tmp, mode: 3, alpha: mp_scale, b_stride: 0 },
                        (tot_ple + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_rmsnorm_fuse,
                        &[&batch_act, &m.final_norm_slab, &m.final_norm_slab],
                        &RmsNormFusePush {
                            group_size: ple_dim as u32,
                            x_off: b_ple_tmp,
                            h_off: b_ple_all,
                            y_off: 0,
                            w1_off: m.ple_proj_norm_f32,
                            w2_off: u32::MAX,
                            eps,
                            x_scale: std::f32::consts::FRAC_1_SQRT_2,
                            h_scale: 1.0,
                        },
                        b_u * (first_shared as u32), 1, 1,
                    )?;
                    vk.barrier();
                }

                // Pre-compute layer 0's pre-attention RMSNorm; subsequent layers fuse into prior layer's epilogue!
                if first_shared > 0 {
                    let l0 = &m.layers[0];
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.slabs[l0.slab_idx], &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: b_h,
                            w_off: l0.in_norm_f32 | 0x8000_0000,
                            y_off: b_norm,
                            eps,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                }

                let max_submit_macs = vk.max_submit_macs();
                let mut accum_macs = 0u64;
                for l in 0..first_shared {
                    let layer = &m.layers[l];
                    let l_macs = gemma4_layer_macs(cfg, layer, l, b, pos0);
                    if accum_macs > 0 && accum_macs.saturating_add(l_macs) > max_submit_macs {
                        vk.split_submit()?;
                        accum_macs = 0;
                    }
                    accum_macs = accum_macs.saturating_add(l_macs);
                    let slab = &m.slabs[layer.slab_idx];
                    let hd = cfg.layer_head_dim(l) as u32;
                    let n_heads = cfg.num_attention_heads as u32;
                    let n_kv = cfg.num_key_value_heads as u32;
                    let q_dim = n_heads * hd;
                    let kv_stride = n_kv * hd;
                    let tot_h = b_u * hs_u;
                    let inter_u = layer.gate.rows;
                    let tot_inter = b_u * inter_u;

                    // b_norm already holds rmsnorm(b_h, layer.in_norm)!
                    // Batched Q, K, V GEMMs (fused FWHT + Q8 quant -> hardware DP4A when supported)
                    let km = layer.k.as_ref().unwrap();
                    let vm = layer.v.as_ref().unwrap();
                    let qkv_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, layer.q.had_log2, &[&layer.q, km, vm])?;
                    vk.dispatch_mat_gemm(slab, &layer.q, None, &batch_act, &batch_q, &batch_m, &batch_act, qkv_x, b_q_in, b_u, q_dim)?;
                    vk.dispatch_mat_gemm(slab, km, None, &batch_act, &batch_q, &batch_m, &batch_act, qkv_x, b_k, b_u, kv_stride)?;
                    vk.dispatch_mat_gemm(slab, vm, None, &batch_act, &batch_q, &batch_m, &batch_act, qkv_x, b_v, b_u, kv_stride)?;
                    vk.barrier();

                    // 100% parallel 2D-batched Q/K norm + RoPE + Q8_G32 KV write + Attention at ALL context lengths!
                    // Sliding-window KV ring has cap = sliding_window + PREFILL_BATCH (zero read/write collision!)
                    let (rope_angles, rope_theta) = if layer.is_sliding {
                        (hd / 2, cfg.rope_theta_sliding)
                    } else {
                        (((hd as f32) * cfg.partial_rotary_factor_full * 0.5).round() as u32, cfg.rope_theta_full)
                    };
                    let sw = cfg.sliding_window as u32;
                    let kv_slot0 = if layer.is_sliding { (pos0 as u32) % layer.kv_cap } else { pos0 as u32 };
                    let norm_v_packed = if layer.is_sliding { (layer.kv_cap << 1) | 1 } else { 1 };
                    vk.dispatch(
                        &vk.p_qknorm_rope_q8,
                        &[&batch_act, slab, &batch_act, &self.kv_buf],
                        &QkNormRopeQ8Push {
                            n_heads, n_kv, hd, rope_angles,
                            rope_pair_stride: hd / 2, rope_denom: hd,
                            q_in_off: b_q_in,
                            k_in_off: b_k,
                            v_in_off: b_v,
                            q_out_off: b_q,
                            gate_out_off: u32::MAX,
                            q_norm_off: layer.q_norm_f32,
                            k_norm_off: layer.k_norm_f32,
                            kv_k_q8_off: layer.kv_k_q8,
                            kv_k_sc_off: layer.kv_k_sc,
                            kv_v_q8_off: layer.kv_v_q8,
                            kv_v_sc_off: layer.kv_v_sc,
                            kv_slot: kv_slot0, kv_stride, pos: pos0 as u32, rope_theta, eps, norm_v: norm_v_packed,
                        },
                        n_heads + n_kv, b_u, 1,
                    )?;
                    vk.barrier();
                    vk.dispatch_attn_q8(
                        &batch_act,
                        &self.kv_buf,
                        &batch_act,
                        &batch_act,
                        &AttnQ8Push {
                            n_heads, n_kv, hd, kv_stride, kv_cap: layer.kv_cap,
                            is_sliding: if layer.is_sliding { sw } else { 0 },
                            start_pos: 0, seq_len: pos0 as u32 + 1,
                            q_off: b_q,
                            k_q8_off: layer.kv_k_q8, k_sc_off: layer.kv_k_sc,
                            v_q8_off: layer.kv_v_q8, v_sc_off: layer.kv_v_sc,
                            gate_off: u32::MAX,
                            out_off: b_attn,
                            scale: 1.0,
                        },
                        b_u,
                        Some(1),
                    )?;
                    vk.barrier();

                    // Batched O proj -> FUSED(post_attn_norm + residual add + pre_ffn_norm)
                    let o_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, layer.o.cols, b_u, layer.o.had_log2, &[&layer.o])?;
                    vk.dispatch_mat_gemm(slab, &layer.o, None, &batch_act, &batch_q, &batch_m, &batch_act, o_x, b_o, b_u, hs_u)?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_rmsnorm_fuse,
                        &[&batch_act, slab, slab],
                        &RmsNormFusePush {
                            group_size: hs_u,
                            x_off: b_o,
                            h_off: b_h,
                            y_off: b_norm,
                            w1_off: layer.post_attn_norm_f32,
                            w2_off: layer.pre_ffn_norm_f32,
                            eps,
                            x_scale: 1.0,
                            h_scale: 1.0,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();

                    // Batched GeGLU MLP -> down -> FUSED(post_ffn_norm + residual add)
                    let mlp_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, layer.gate.had_log2, &[&layer.gate, &layer.up])?;
                    vk.dispatch_mat_gemm(slab, &layer.gate, None, &batch_act, &batch_q, &batch_m, &batch_act, mlp_x, b_gate, b_u, inter_u)?;
                    vk.dispatch_mat_gemm(slab, &layer.up, None, &batch_act, &batch_q, &batch_m, &batch_act, mlp_x, b_up, b_u, inter_u)?;
                    vk.barrier();
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&batch_act, &batch_act, &batch_act],
                        &ActMulPush { count: tot_inter, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 1, alpha: 1.0, b_stride: 0 },
                        (tot_inter + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                    let down_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_act, b_rot, inter_u, b_u, layer.down.had_log2, &[&layer.down])?;
                    vk.dispatch_mat_gemm(slab, &layer.down, None, &batch_act, &batch_q, &batch_m, &batch_act, down_x, b_o, b_u, hs_u)?;
                    vk.barrier();

                    let (next_w2_slab, next_w2_off) = if l + 1 < first_shared {
                        let nl = &m.layers[l + 1];
                        (&m.slabs[nl.slab_idx], nl.in_norm_f32)
                    } else {
                        (slab, u32::MAX)
                    };

                    // Batched PLE residual + layer_scalar + next in_norm fusion
                    if let (Some(pg), Some(pp)) = (&layer.ple_gate, &layer.ple_proj) {
                        vk.dispatch(
                            &vk.p_rmsnorm_fuse,
                            &[&batch_act, slab, slab],
                            &RmsNormFusePush {
                                group_size: hs_u,
                                x_off: b_o,
                                h_off: b_h,
                                y_off: 0,
                                w1_off: layer.post_ffn_norm_f32,
                                w2_off: u32::MAX,
                                eps,
                                x_scale: 1.0,
                                h_scale: 1.0,
                            },
                            b_u, 1, 1,
                        )?;
                        vk.barrier();
                        let ple_u = ple_dim as u32;
                        let prod_ple_u = prod_ple as u32;
                        let pg_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_h, b_rot, pg.cols, b_u, pg.had_log2, &[pg])?;
                        vk.dispatch_mat_gemm(slab, pg, None, &batch_act, &batch_q, &batch_m, &batch_act, pg_x, b_ple_gate, b_u, ple_u)?;
                        vk.barrier();
                        // Single 2D strided dispatch across ALL b_u tokens (replaces b_u separate dispatches!)
                        vk.dispatch(
                            &vk.p_act_mul,
                            &[&batch_act, &batch_act, &batch_act],
                            &ActMulPush {
                                count: ple_u,
                                a_off: b_ple_gate,
                                b_off: b_ple_all + (l * ple_dim) as u32,
                                d_off: b_ple_gate,
                                mode: 1,
                                alpha: 1.0,
                                b_stride: prod_ple_u,
                            },
                            (ple_u + 63) / 64, b_u, 1,
                        )?;
                        vk.barrier();
                        let pp_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_ple_gate, b_rot, pp.cols, b_u, pp.had_log2, &[pp])?;
                        vk.dispatch_mat_gemm(slab, pp, None, &batch_act, &batch_q, &batch_m, &batch_act, pp_x, b_o, b_u, hs_u)?;
                        vk.barrier();
                        vk.dispatch(
                            &vk.p_rmsnorm_fuse,
                            &[&batch_act, slab, next_w2_slab],
                            &RmsNormFusePush {
                                group_size: hs_u,
                                x_off: b_o,
                                h_off: b_h,
                                y_off: b_norm,
                                w1_off: layer.post_ple_norm_f32,
                                w2_off: next_w2_off,
                                eps,
                                x_scale: 1.0,
                                h_scale: layer.scalar,
                            },
                            b_u, 1, 1,
                        )?;
                        vk.barrier();
                    } else {
                        vk.dispatch(
                            &vk.p_rmsnorm_fuse,
                            &[&batch_act, slab, next_w2_slab],
                            &RmsNormFusePush {
                                group_size: hs_u,
                                x_off: b_o,
                                h_off: b_h,
                                y_off: b_norm,
                                w1_off: layer.post_ffn_norm_f32,
                                w2_off: next_w2_off,
                                eps,
                                x_scale: 1.0,
                                h_scale: layer.scalar,
                            },
                            b_u, 1, 1,
                        )?;
                        vk.barrier();
                    }
                    let _ = tot_h;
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

        // Run the final prompt row through all layers + final_norm + lm_head
        self.forward_row(last_row, true)
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

    /// Returns whether speculative verification of `batch_len` tokens (`1..=8`) can roll back cleanly
    /// in O(1) without overwriting live sliding-window KV slots.
    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        let sw = self.model.cfg.sliding_window;
        if batch_len < 1 || batch_len > VMAX || self.pos + batch_len > self.max_ctx {
            return false;
        }
        // A batch may wrap around the KV ring as long as it only overwrites positions that have
        // already left the sliding window, so rejected tokens never destroy live entries.
        let cap = (sw + PREFILL_BATCH).min(self.model.max_ctx);
        sw == 0 || self.pos + batch_len <= cap || cap >= sw + batch_len
    }

    /// Batched speculative verification for Gemma 4 (`1 <= tokens.len() <= 8`) in ONE Vulkan submission,
    /// returning full GPU-softcapped FP32 logits bit-identical to `forward_token` (for sampled `temp > 0`).
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.run_forward_batch(tokens, Gemma4OutMode::FullLogitsBatch(out_logits))
    }

    /// Batched greedy speculative verification (`1 <= tokens.len() <= 8`): runs the exact same forward
    /// pass + 2-stage GPU softcap & argmax (first-index-wins), reading back only `B` u32 token IDs!
    pub fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.run_forward_batch(tokens, Gemma4OutMode::Argmax(out_ids))
    }

    /// O(1) zero-copy rollback for Gemma 4 speculative verification!
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;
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
            // Reserve 50% headroom so multi-turn growth does not thrash vkAllocateMemory.
            bytes.saturating_add(bytes / 2).max(bytes)
        };
        let buf = self.model.vk.alloc_host_cached_buffer(alloc_bytes)?;
        self.handoff_staging = Some(buf);
        Ok(())
    }
}

const MAX_HANDOFF_BATCH_VHF_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on the padding before each staged tensor (`minStorageBufferOffsetAlignment` <= 256).
const STAGING_ALIGN_SLACK: usize = 256;

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

#[inline]
fn aligned_kv_subrange(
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

/// Contiguous slot runs (1 or 2 if ring-wrapped) covering `positions` in a cache of capacity `cap`.
fn slot_runs(positions: std::ops::Range<usize>, cap: usize, sliding: bool) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
    kv_slot_runs(positions, cap, sliding)
}

impl Gemma4VulkanSession {
    fn export_state_inner(&mut self, out: &mut HandoffState, as_q8: bool) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let first_shared = cfg.first_kv_shared_layer();
        let n_kv = cfg.num_key_value_heads;
        let pos = self.pos;

        out.arch.clear();
        out.arch.push_str("gemma4");
        out.pos = pos;
        out.rope_delta = 0;
        out.logits.resize(self.logits.len(), 0.0);
        out.logits.copy_from_slice(&self.logits);

        // Reuse existing KvLayerF16 / KvLayerQ8 allocations when shapes match.
        out.layers.truncate(first_shared);
        for l in 0..first_shared {
            let layer = &self.model.layers[l];
            let hd = cfg.layer_head_dim(l);
            let sliding = layer.is_sliding;
            let cap = if as_q8 && !sliding { pos } else { layer.kv_cap as usize };
            if as_q8 {
                if l < out.layers.len() {
                    match &mut out.layers[l] {
                        LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, cap, sliding),
                        slot => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, cap, sliding)),
                    }
                } else {
                    out.layers.push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, cap, sliding)));
                }
            } else if l < out.layers.len() {
                match &mut out.layers[l] {
                    LayerState::Kv(kv) => kv.reshape(n_kv, hd, cap, sliding),
                    slot => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, sliding)),
                }
            } else {
                out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, sliding)));
            }
        }

        let mut phases = HandoffPhaseTimings::default();
        if pos == 0 || first_shared == 0 {
            self.last_handoff_phases = phases;
            return Ok(());
        }

        struct LayerSliceOffs {
            k_q8: usize,
            k_sc: usize,
            v_q8: usize,
            v_sc: usize,
            q8_words: usize,
            sc_words: usize,
            hd: usize,
            cap: usize,
            sliding: bool,
        }

        let mapped_direct = !self.kv_buf.mapped.is_null();
        let mut offs = Vec::with_capacity(first_shared);
        let mut total_words = 0usize;

        for l in 0..first_shared {
            let layer = &self.model.layers[l];
            let hd = cfg.layer_head_dim(l);
            let cap = layer.kv_cap as usize;
            let copy_slots = if layer.is_sliding { pos.min(cap) } else { pos };
            let kv_dim = n_kv * hd;
            let q8_words = copy_slots * (kv_dim / 4);
            let sc_words = copy_slots * (kv_dim / 64);

            if mapped_direct {
                offs.push(LayerSliceOffs {
                    k_q8: layer.kv_k_q8 as usize,
                    k_sc: layer.kv_k_sc as usize,
                    v_q8: layer.kv_v_q8 as usize,
                    v_sc: layer.kv_v_sc as usize,
                    q8_words,
                    sc_words,
                    hd,
                    cap,
                    sliding: layer.is_sliding,
                });
            } else {
                let k_q8 = total_words; total_words += q8_words;
                let k_sc = total_words; total_words += sc_words;
                let v_q8 = total_words; total_words += q8_words;
                let v_sc = total_words; total_words += sc_words;
                offs.push(LayerSliceOffs {
                    k_q8,
                    k_sc,
                    v_q8,
                    v_sc,
                    q8_words,
                    sc_words,
                    hd,
                    cap,
                    sliding: layer.is_sliding,
                });
            }
        }

        let kv_words: &[u32] = if mapped_direct {
            unsafe {
                std::slice::from_raw_parts(
                    self.kv_buf.mapped as *const u32,
                    self.model.kv_total_u32,
                )
            }
        } else {
            self.ensure_handoff_staging(total_words * 4)?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let vk = &self.model.vk;
            let t_gpu = std::time::Instant::now();
            vk.begin_batch()?;
            for (l, o) in offs.iter().enumerate() {
                let layer = &self.model.layers[l];
                if o.q8_words > 0 {
                    vk.cmd_copy(&self.kv_buf, layer.kv_k_q8 as usize * 4, &staging.buf, o.k_q8 * 4, o.q8_words * 4);
                    vk.cmd_copy(&self.kv_buf, layer.kv_k_sc as usize * 4, &staging.buf, o.k_sc * 4, o.sc_words * 4);
                    vk.cmd_copy(&self.kv_buf, layer.kv_v_q8 as usize * 4, &staging.buf, o.v_q8 * 4, o.q8_words * 4);
                    vk.cmd_copy(&self.kv_buf, layer.kv_v_sc as usize * 4, &staging.buf, o.v_sc * 4, o.sc_words * 4);
                }
            }
            vk.submit_and_wait()?;
            phases.gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
            let t_sync = std::time::Instant::now();
            vk.invalidate_host_buf(staging, 0, total_words * 4)?;
            phases.sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
            unsafe { std::slice::from_raw_parts(staging.buf.mapped as *const u32, total_words) }
        };

        let t_conv = std::time::Instant::now();

        enum ExportDst<'a> {
            F16(&'a mut [u16]),
            Q8(&'a mut [u8], &'a mut [u16]),
        }
        struct ExportTask<'a> {
            q8: &'a [u32],
            sc: &'a [u32],
            out: ExportDst<'a>,
            hd: usize,
            src_cap: usize,
            dst_cap: usize,
            sliding: bool,
            positions: std::ops::Range<usize>,
        }

        // Push sliding tasks first, full-attention tasks last so `Vec::pop` schedules largest tasks first.
        let mut small_tasks = Vec::with_capacity(first_shared * 2);
        let mut big_tasks = Vec::new();
        const POS_CHUNK: usize = 256;

        for (ls, o) in out.layers.iter_mut().zip(offs.iter()) {
            let k_q8 = &kv_words[o.k_q8..o.k_q8 + o.q8_words];
            let k_sc = &kv_words[o.k_sc..o.k_sc + o.sc_words];
            let v_q8 = &kv_words[o.v_q8..o.v_q8 + o.q8_words];
            let v_sc = &kv_words[o.v_sc..o.v_sc + o.sc_words];
            match ls {
                LayerState::Kv(kv) => {
                    let live = kv.live_range(pos);
                    if !o.sliding && n_kv == 1 && live.len() > POS_CHUNK {
                        let q8_stride = o.hd / 4;
                        let sc_stride = o.hd / 64;
                        for (q8_all, sc_all, out_all) in [(k_q8, k_sc, kv.k.as_mut_slice()), (v_q8, v_sc, kv.v.as_mut_slice())] {
                            let mut rem = &mut out_all[..pos * o.hd];
                            let mut p0 = 0usize;
                            while p0 < pos {
                                let chunk = (pos - p0).min(POS_CHUNK);
                                let (out_c, rest) = rem.split_at_mut(chunk * o.hd);
                                rem = rest;
                                big_tasks.push(ExportTask {
                                    q8: &q8_all[p0 * q8_stride..(p0 + chunk) * q8_stride],
                                    sc: &sc_all[p0 * sc_stride..(p0 + chunk) * sc_stride],
                                    out: ExportDst::F16(out_c),
                                    hd: o.hd,
                                    src_cap: chunk,
                                    dst_cap: chunk,
                                    sliding: false,
                                    positions: 0..chunk,
                                });
                                p0 += chunk;
                            }
                        }
                    } else {
                        let target = if o.sliding { &mut small_tasks } else { &mut big_tasks };
                        target.push(ExportTask {
                            q8: k_q8,
                            sc: k_sc,
                            out: ExportDst::F16(&mut kv.k),
                            hd: o.hd,
                            src_cap: o.cap,
                            dst_cap: o.cap,
                            sliding: o.sliding,
                            positions: live.clone(),
                        });
                        target.push(ExportTask {
                            q8: v_q8,
                            sc: v_sc,
                            out: ExportDst::F16(&mut kv.v),
                            hd: o.hd,
                            src_cap: o.cap,
                            dst_cap: o.cap,
                            sliding: o.sliding,
                            positions: live,
                        });
                    }
                }
                LayerState::KvQ8(kv) => {
                    let live = if o.sliding { pos.saturating_sub(o.cap)..pos } else { 0..pos };
                    if !o.sliding && n_kv == 1 && live.len() > POS_CHUNK {
                        let q8_stride = o.hd / 4;
                        let sc_stride = o.hd / 64;
                        let sc_elem_stride = o.hd / 32;
                        for (q8_all, sc_all, out_q_all, out_sc_all) in [
                            (k_q8, k_sc, kv.k.as_mut_slice(), kv.k_sc.as_mut_slice()),
                            (v_q8, v_sc, kv.v.as_mut_slice(), kv.v_sc.as_mut_slice()),
                        ] {
                            let mut rem_q = &mut out_q_all[..pos * o.hd];
                            let mut rem_sc = &mut out_sc_all[..pos * sc_elem_stride];
                            let mut p0 = 0usize;
                            while p0 < pos {
                                let chunk = (pos - p0).min(POS_CHUNK);
                                let (out_qc, rest_q) = rem_q.split_at_mut(chunk * o.hd);
                                let (out_sc, rest_sc) = rem_sc.split_at_mut(chunk * sc_elem_stride);
                                rem_q = rest_q;
                                rem_sc = rest_sc;
                                big_tasks.push(ExportTask {
                                    q8: &q8_all[p0 * q8_stride..(p0 + chunk) * q8_stride],
                                    sc: &sc_all[p0 * sc_stride..(p0 + chunk) * sc_stride],
                                    out: ExportDst::Q8(out_qc, out_sc),
                                    hd: o.hd,
                                    src_cap: chunk,
                                    dst_cap: chunk,
                                    sliding: false,
                                    positions: 0..chunk,
                                });
                                p0 += chunk;
                            }
                        }
                    } else {
                        let dst_cap = kv.cap;
                        let target = if o.sliding { &mut small_tasks } else { &mut big_tasks };
                        target.push(ExportTask {
                            q8: k_q8,
                            sc: k_sc,
                            out: ExportDst::Q8(&mut kv.k, &mut kv.k_sc),
                            hd: o.hd,
                            src_cap: o.cap,
                            dst_cap,
                            sliding: o.sliding,
                            positions: live.clone(),
                        });
                        target.push(ExportTask {
                            q8: v_q8,
                            sc: v_sc,
                            out: ExportDst::Q8(&mut kv.v, &mut kv.v_sc),
                            hd: o.hd,
                            src_cap: o.cap,
                            dst_cap,
                            sliding: o.sliding,
                            positions: live,
                        });
                    }
                }
                _ => unreachable!(),
            }
        }
        small_tasks.append(&mut big_tasks);

        let run_task = |t: ExportTask<'_>| match t.out {
            ExportDst::F16(out_f16) => q8g32_to_f16_head_major(
                t.q8, t.sc, n_kv, t.hd, t.src_cap, t.sliding, t.dst_cap, t.sliding, t.positions,
                out_f16,
            ),
            ExportDst::Q8(out_q, out_sc) => q8g32_slot_to_head_major(
                t.q8, t.sc, n_kv, t.hd, t.src_cap, t.sliding, t.dst_cap, t.sliding, t.positions,
                out_q, out_sc,
            ),
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .min(small_tasks.len().max(1));
        if n_threads <= 1 {
            for t in small_tasks {
                run_task(t);
            }
        } else {
            let mut buckets: Vec<Vec<ExportTask<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
            let mut loads = vec![0usize; n_threads];
            for t in small_tasks.into_iter().rev() {
                let w = t.positions.len() * n_kv * t.hd;
                let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
                loads[bi] += w;
                buckets[bi].push(t);
            }
            std::thread::scope(|s| {
                for bucket in buckets {
                    s.spawn(move || {
                        for t in bucket {
                            run_task(t);
                        }
                    });
                }
            });
        }

        phases.memcpy_ms = t_conv.elapsed().as_secs_f64() * 1e3;
        self.last_handoff_phases = phases;
        Ok(())
    }
}

impl KvStateHandoff for Gemma4VulkanSession {
    fn handoff_arch(&self) -> &'static str {
        "gemma4"
    }

    fn accepts_q8_state(&self) -> bool {
        true
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        self.export_state_inner(out, false)
    }

    fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
        self.export_state_inner(out, true)?;
        Ok(true)
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let first_shared = cfg.first_kv_shared_layer();
        let n_kv = cfg.num_key_value_heads;
        let sw = cfg.sliding_window;

        // Validate completely before mutating session state.
        if st.arch != "gemma4" {
            return Err(format!("gemma4 vulkan import: arch mismatch {:?} != \"gemma4\"", st.arch));
        }
        if st.pos > self.max_ctx {
            return Err(format!("gemma4 vulkan import: pos {} exceeds max_ctx {}", st.pos, self.max_ctx));
        }
        if !st.logits.is_empty() && st.logits.len() != cfg.vocab_size {
            return Err(format!(
                "gemma4 vulkan import: logits len {} != vocab_size {}",
                st.logits.len(),
                cfg.vocab_size
            ));
        }
        if st.layers.len() != first_shared {
            return Err(format!(
                "gemma4 vulkan import: layers len {} != first_kv_shared_layer {}",
                st.layers.len(),
                first_shared
            ));
        }

        let mut layer_ranges = Vec::with_capacity(first_shared);
        let mut seen_fmt: Option<KvFormat> = None;
        for (l, ls) in st.layers.iter().enumerate() {
            let (src_fmt, src_n_kv, src_hd, src_cap, src_sliding) = match ls {
                LayerState::Kv(src) => {
                    let expected = n_kv * src.cap * cfg.layer_head_dim(l);
                    if src.k.len() != expected || src.v.len() != expected {
                        return Err(format!(
                            "gemma4 vulkan import: layer {l} k/v len ({},{}) != expected {}",
                            src.k.len(),
                            src.v.len(),
                            expected
                        ));
                    }
                    (KvFormat::F16, src.n_kv, src.head_dim, src.cap, src.sliding)
                }
                LayerState::KvQ8(src) => {
                    let expected = n_kv * src.cap * cfg.layer_head_dim(l);
                    let expected_sc = expected / 32;
                    if src.k.len() != expected
                        || src.v.len() != expected
                        || src.k_sc.len() != expected_sc
                        || src.v_sc.len() != expected_sc
                    {
                        return Err(format!(
                            "gemma4 vulkan import: layer {l} q8 k/v/sc len ({},{},{},{}) != expected ({expected},{expected_sc})",
                            src.k.len(),
                            src.v.len(),
                            src.k_sc.len(),
                            src.v_sc.len(),
                        ));
                    }
                    (KvFormat::Q8G32, src.n_kv, src.head_dim, src.cap, src.sliding)
                }
                _ => {
                    return Err(format!(
                        "gemma4 vulkan import: layer {l} is not LayerState::Kv or LayerState::KvQ8"
                    ));
                }
            };
            if let Some(prev) = seen_fmt {
                if prev != src_fmt {
                    return Err(format!(
                        "gemma4 vulkan import: mixed KV formats at layer {l} ({prev:?} vs {src_fmt:?})"
                    ));
                }
            } else {
                seen_fmt = Some(src_fmt);
            }
            let layer = &self.model.layers[l];
            let hd = cfg.layer_head_dim(l);
            let dst_cap = layer.kv_cap as usize;
            if src_n_kv != n_kv || src_hd != hd {
                return Err(format!(
                    "gemma4 vulkan import: layer {l} shape mismatch src=({src_n_kv},{src_hd}) dst=({n_kv},{hd})"
                ));
            }
            if !layer.is_sliding {
                if st.pos > dst_cap {
                    return Err(format!(
                        "gemma4 vulkan import: full layer {l} pos {} > dst_cap {}",
                        st.pos, dst_cap
                    ));
                }
                if st.pos > src_cap {
                    return Err(format!(
                        "gemma4 vulkan import: full layer {l} pos {} > src.cap {}",
                        st.pos, src_cap
                    ));
                }
            } else if src_sliding {
                if st.pos > src_cap && src_cap < sw {
                    return Err(format!(
                        "gemma4 vulkan import: sliding layer {l} src.cap {} < sliding_window {} at pos {}",
                        src_cap, sw, st.pos
                    ));
                }
            } else if st.pos > src_cap {
                return Err(format!(
                    "gemma4 vulkan import: sliding layer {l} linear src.cap {} < pos {}",
                    src_cap, st.pos
                ));
            }
            let live_start = if src_sliding { st.pos.saturating_sub(src_cap) } else { 0 };
            let start = if layer.is_sliding {
                live_start.max(st.pos.saturating_sub(dst_cap))
            } else {
                live_start
            };
            layer_ranges.push(start..st.pos);
        }

        let mut phases = HandoffPhaseTimings::default();
        let pos = st.pos;
        if pos > 0 && first_shared > 0 {
            struct ImportLayerOffs {
                k_q8: usize,
                k_sc: usize,
                v_q8: usize,
                v_sc: usize,
                q8_words: usize,
                sc_words: usize,
                hd: usize,
                dst_cap: usize,
                dst_sliding: bool,
            }

            let mapped_direct = !self.kv_buf.mapped.is_null();
            let mut offs = Vec::with_capacity(first_shared);
            let mut total_words = 0usize;
            for l in 0..first_shared {
                let layer = &self.model.layers[l];
                let hd = cfg.layer_head_dim(l);
                let dst_cap = layer.kv_cap as usize;
                let copy_slots = if layer.is_sliding { pos.min(dst_cap) } else { pos };
                let kv_dim = n_kv * hd;
                let q8_words = copy_slots * (kv_dim / 4);
                let sc_words = copy_slots * (kv_dim / 64);
                if mapped_direct {
                    offs.push(ImportLayerOffs {
                        k_q8: layer.kv_k_q8 as usize,
                        k_sc: layer.kv_k_sc as usize,
                        v_q8: layer.kv_v_q8 as usize,
                        v_sc: layer.kv_v_sc as usize,
                        q8_words,
                        sc_words,
                        hd,
                        dst_cap,
                        dst_sliding: layer.is_sliding,
                    });
                } else {
                    let k_q8 = total_words; total_words += q8_words;
                    let k_sc = total_words; total_words += sc_words;
                    let v_q8 = total_words; total_words += q8_words;
                    let v_sc = total_words; total_words += sc_words;
                    offs.push(ImportLayerOffs {
                        k_q8,
                        k_sc,
                        v_q8,
                        v_sc,
                        q8_words,
                        sc_words,
                        hd,
                        dst_cap,
                        dst_sliding: layer.is_sliding,
                    });
                }
            }

            if !mapped_direct {
                self.ensure_handoff_staging(total_words * 4)?;
            }

            let dst_words: &mut [u32] = if mapped_direct {
                unsafe {
                    std::slice::from_raw_parts_mut(
                        self.kv_buf.mapped as *mut u32,
                        self.model.kv_total_u32,
                    )
                }
            } else {
                let staging = self.handoff_staging.as_ref().unwrap();
                unsafe { std::slice::from_raw_parts_mut(staging.buf.mapped as *mut u32, total_words) }
            };
            let t_conv = std::time::Instant::now();

            enum ImportSrc<'a> {
                F16(&'a [u16]),
                Q8(&'a [u8], &'a [u16]),
            }
            struct ImportTask<'a> {
                src: ImportSrc<'a>,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
                hd: usize,
                src_cap: usize,
                src_sliding: bool,
                dst_cap: usize,
                dst_sliding: bool,
                positions: std::ops::Range<usize>,
            }

            // Split `dst_words` into disjoint per-layer `(k_q8, k_sc, v_q8, v_sc)` slices safely.
            let mut small_tasks = Vec::with_capacity(first_shared * 2);
            let mut big_tasks = Vec::new();
            const POS_CHUNK: usize = 256;

            let mut rem = dst_words;
            let mut cursor = 0usize;
            for ((ls, o), positions) in st.layers.iter().zip(offs.iter()).zip(layer_ranges.iter()) {
                let (_, r0) = rem.split_at_mut(o.k_q8 - cursor);
                let (k_q8, r1) = r0.split_at_mut(o.q8_words);
                let (_, r2) = r1.split_at_mut(o.k_sc - (o.k_q8 + o.q8_words));
                let (k_sc, r3) = r2.split_at_mut(o.sc_words);
                let (_, r4) = r3.split_at_mut(o.v_q8 - (o.k_sc + o.sc_words));
                let (v_q8, r5) = r4.split_at_mut(o.q8_words);
                let (_, r6) = r5.split_at_mut(o.v_sc - (o.v_q8 + o.q8_words));
                let (v_sc, r7) = r6.split_at_mut(o.sc_words);
                rem = r7;
                cursor = o.v_sc + o.sc_words;

                match ls {
                    LayerState::Kv(src) => {
                        if !o.dst_sliding && !src.sliding && n_kv == 1 && positions.len() > POS_CHUNK {
                            let q8_stride = o.hd / 4;
                            let sc_stride = o.hd / 64;
                            for (src_all, q8_all, sc_all) in [
                                (src.k.as_slice(), k_q8, k_sc),
                                (src.v.as_slice(), v_q8, v_sc),
                            ] {
                                let mut q8_rem = q8_all;
                                let mut sc_rem = sc_all;
                                let mut p0 = 0usize;
                                while p0 < pos {
                                    let chunk = (pos - p0).min(POS_CHUNK);
                                    let (q8_c, q8_rest) = q8_rem.split_at_mut(chunk * q8_stride);
                                    let (sc_c, sc_rest) = sc_rem.split_at_mut(chunk * sc_stride);
                                    q8_rem = q8_rest;
                                    sc_rem = sc_rest;
                                    big_tasks.push(ImportTask {
                                        src: ImportSrc::F16(&src_all[p0 * o.hd..(p0 + chunk) * o.hd]),
                                        q8: q8_c,
                                        sc: sc_c,
                                        hd: o.hd,
                                        src_cap: chunk,
                                        src_sliding: false,
                                        dst_cap: chunk,
                                        dst_sliding: false,
                                        positions: 0..chunk,
                                    });
                                    p0 += chunk;
                                }
                            }
                        } else {
                            let target = if o.dst_sliding { &mut small_tasks } else { &mut big_tasks };
                            target.push(ImportTask {
                                src: ImportSrc::F16(&src.k),
                                q8: k_q8,
                                sc: k_sc,
                                hd: o.hd,
                                src_cap: src.cap,
                                src_sliding: src.sliding,
                                dst_cap: o.dst_cap,
                                dst_sliding: o.dst_sliding,
                                positions: positions.clone(),
                            });
                            target.push(ImportTask {
                                src: ImportSrc::F16(&src.v),
                                q8: v_q8,
                                sc: v_sc,
                                hd: o.hd,
                                src_cap: src.cap,
                                src_sliding: src.sliding,
                                dst_cap: o.dst_cap,
                                dst_sliding: o.dst_sliding,
                                positions: positions.clone(),
                            });
                        }
                    }
                    LayerState::KvQ8(src) => {
                        if !o.dst_sliding && !src.sliding && n_kv == 1 && positions.len() > POS_CHUNK {
                            let q8_stride = o.hd / 4;
                            let sc_stride = o.hd / 64;
                            let sc_elem_stride = o.hd / 32;
                            for (src_q_all, src_sc_all, q8_all, sc_all) in [
                                (src.k.as_slice(), src.k_sc.as_slice(), k_q8, k_sc),
                                (src.v.as_slice(), src.v_sc.as_slice(), v_q8, v_sc),
                            ] {
                                let mut q8_rem = q8_all;
                                let mut sc_rem = sc_all;
                                let mut p0 = 0usize;
                                while p0 < pos {
                                    let chunk = (pos - p0).min(POS_CHUNK);
                                    let (q8_c, q8_rest) = q8_rem.split_at_mut(chunk * q8_stride);
                                    let (sc_c, sc_rest) = sc_rem.split_at_mut(chunk * sc_stride);
                                    q8_rem = q8_rest;
                                    sc_rem = sc_rest;
                                    big_tasks.push(ImportTask {
                                        src: ImportSrc::Q8(
                                            &src_q_all[p0 * o.hd..(p0 + chunk) * o.hd],
                                            &src_sc_all[p0 * sc_elem_stride..(p0 + chunk) * sc_elem_stride],
                                        ),
                                        q8: q8_c,
                                        sc: sc_c,
                                        hd: o.hd,
                                        src_cap: chunk,
                                        src_sliding: false,
                                        dst_cap: chunk,
                                        dst_sliding: false,
                                        positions: 0..chunk,
                                    });
                                    p0 += chunk;
                                }
                            }
                        } else {
                            let target = if o.dst_sliding { &mut small_tasks } else { &mut big_tasks };
                            target.push(ImportTask {
                                src: ImportSrc::Q8(&src.k, &src.k_sc),
                                q8: k_q8,
                                sc: k_sc,
                                hd: o.hd,
                                src_cap: src.cap,
                                src_sliding: src.sliding,
                                dst_cap: o.dst_cap,
                                dst_sliding: o.dst_sliding,
                                positions: positions.clone(),
                            });
                            target.push(ImportTask {
                                src: ImportSrc::Q8(&src.v, &src.v_sc),
                                q8: v_q8,
                                sc: v_sc,
                                hd: o.hd,
                                src_cap: src.cap,
                                src_sliding: src.sliding,
                                dst_cap: o.dst_cap,
                                dst_sliding: o.dst_sliding,
                                positions: positions.clone(),
                            });
                        }
                    }
                    _ => unreachable!(),
                }
            }
            small_tasks.append(&mut big_tasks);

            let run_task = |t: ImportTask<'_>| match t.src {
                ImportSrc::F16(src) => f16_head_major_to_q8g32(
                    src, n_kv, t.hd, t.src_cap, t.src_sliding, t.dst_cap, t.dst_sliding,
                    t.positions, t.q8, t.sc,
                ),
                ImportSrc::Q8(q, sc) => q8g32_head_to_slot_major(
                    q, sc, n_kv, t.hd, t.src_cap, t.src_sliding, t.dst_cap, t.dst_sliding,
                    t.positions, t.q8, t.sc,
                ),
            };

            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(16)
                .min(small_tasks.len().max(1));
            if n_threads <= 1 {
                for t in small_tasks {
                    run_task(t);
                }
            } else {
                let mut buckets: Vec<Vec<ImportTask<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
                let mut loads = vec![0usize; n_threads];
                for t in small_tasks.into_iter().rev() {
                    let w = t.positions.len() * n_kv * t.hd;
                    let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
                    loads[bi] += w;
                    buckets[bi].push(t);
                }
                std::thread::scope(|s| {
                    for bucket in buckets {
                        s.spawn(move || {
                            for t in bucket {
                                run_task(t);
                            }
                        });
                    }
                });
            }

            phases.memcpy_ms = t_conv.elapsed().as_secs_f64() * 1e3;

            if !mapped_direct {
                let staging = self.handoff_staging.as_ref().unwrap();
                let vk = &self.model.vk;
                let t_sync = std::time::Instant::now();
                vk.flush_host_buf(staging, 0, total_words * 4)?;
                phases.sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
                let t_gpu = std::time::Instant::now();
                vk.begin_batch()?;
                for (l, (o, positions)) in offs.iter().zip(layer_ranges.iter()).enumerate() {
                    let layer = &self.model.layers[l];
                    let kv_dim = n_kv * o.hd;
                    let q8_stride = kv_dim / 4;
                    let sc_stride = kv_dim / 64;
                    let (r1, r2) = slot_runs(positions.clone(), o.dst_cap, o.dst_sliding);
                    for run in [Some(r1), r2].into_iter().flatten() {
                        if run.is_empty() {
                            continue;
                        }
                        let q8_off = run.start * q8_stride;
                        let q8_bytes = run.len() * q8_stride * 4;
                        let sc_off = run.start * sc_stride;
                        let sc_bytes = run.len() * sc_stride * 4;
                        vk.cmd_copy(&staging.buf, (o.k_q8 + q8_off) * 4, &self.kv_buf, (layer.kv_k_q8 as usize + q8_off) * 4, q8_bytes);
                        vk.cmd_copy(&staging.buf, (o.k_sc + sc_off) * 4, &self.kv_buf, (layer.kv_k_sc as usize + sc_off) * 4, sc_bytes);
                        vk.cmd_copy(&staging.buf, (o.v_q8 + q8_off) * 4, &self.kv_buf, (layer.kv_v_q8 as usize + q8_off) * 4, q8_bytes);
                        vk.cmd_copy(&staging.buf, (o.v_sc + sc_off) * 4, &self.kv_buf, (layer.kv_v_sc as usize + sc_off) * 4, sc_bytes);
                    }
                }
                vk.submit_and_wait()?;
                phases.gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
            }
        }

        self.pos = pos;
        if !st.logits.is_empty() {
            self.logits.copy_from_slice(&st.logits);
        } else {
            self.logits.fill(0.0);
        }
        self.last_handoff_phases = phases;
        Ok(())
    }

    fn supports_vhf_handoff(&self) -> bool {
        self.model.vk.has_kv_vhf_pipelines() || self.model.vk.has_kv_q8_pipelines()
    }

    fn vhf_layer_specs(&self) -> Option<Vec<Option<VhfLayerSpec>>> {
        let cfg = &self.model.cfg;
        let first_shared = cfg.first_kv_shared_layer();
        let n_kv = cfg.num_key_value_heads;
        Some(
            (0..first_shared)
                .map(|l| {
                    let layer = &self.model.layers[l];
                    Some(VhfLayerSpec {
                        n_kv,
                        head_dim: cfg.layer_head_dim(l),
                        cap: layer.kv_cap as usize,
                        sliding: layer.is_sliding,
                        format: KvFormat::Q8G32,
                    })
                })
                .collect(),
        )
    }

    fn prepare_vhf_export(&mut self, end_pos: usize, dst_specs: Option<&[Option<VhfLayerSpec>]>) {
        // Only the first handoff needs this; later turns reuse or grow the buffer.
        if self.handoff_staging.is_some()
            || self.pending_staging.is_some()
            || !(self.model.vk.has_kv_vhf_pipelines() || self.model.vk.has_kv_q8_pipelines())
        {
            return;
        }
        let n_kv = self.model.cfg.num_key_value_heads;
        let first_shared = self.model.cfg.first_kv_shared_layer();
        let mut bytes = 0usize;
        for l in 0..first_shared {
            let layer = &self.model.layers[l];
            let (cap, sliding, fmt) = match dst_specs.and_then(|s| s.get(l).copied().flatten()) {
                Some(spec) => (spec.cap, spec.sliding, spec.format),
                None => (layer.kv_cap as usize, layer.is_sliding, KvFormat::F16),
            };
            let slots = if sliding { end_pos.min(cap) } else { end_pos };
            let hd = self.model.cfg.layer_head_dim(l);
            let tensor = match fmt {
                KvFormat::F16 => n_kv * slots * hd * 2,
                KvFormat::Q8G32 => kv_q8_tensor_bytes(n_kv, slots, hd),
            };
            bytes += 2 * (tensor + STAGING_ALIGN_SLACK);
        }
        self.pending_staging = spawn_host_staging(&self.model.vk, bytes);
    }

    fn export_vhf_with(
        &mut self,
        dst_specs: Option<&[Option<VhfLayerSpec>]>,
        consumer: &mut dyn FnMut(&VhfTransferView<'_>) -> Result<Option<HandoffPhaseTimings>, String>,
    ) -> Result<Option<(HandoffPhaseTimings, u64)>, String> {
        let vk = &self.model.vk;
        let cfg = &self.model.cfg;
        let first_shared = cfg.first_kv_shared_layer();
        let n_kv = cfg.num_key_value_heads;
        let pos = self.pos;

        let kv_fmt = if let Some(specs) = dst_specs {
            if specs.len() != first_shared {
                return Ok(None);
            }
            let mut fmt: Option<KvFormat> = None;
            for (l, sp) in specs.iter().enumerate() {
                let f = sp.map_or(KvFormat::F16, |s| s.format);
                if let Some(prev) = fmt {
                    if prev != f {
                        return Err(format!(
                            "gemma4 vulkan vhf export: mixed KV formats in dst_specs at layer {l} ({prev:?} vs {f:?})"
                        ));
                    }
                } else {
                    fmt = Some(f);
                }
            }
            fmt.unwrap_or(KvFormat::F16)
        } else {
            KvFormat::F16
        };
        let has_pipes = match kv_fmt {
            KvFormat::F16 => vk.has_kv_vhf_pipelines(),
            KvFormat::Q8G32 => vk.has_kv_q8_pipelines(),
        };
        if !has_pipes {
            return Ok(None);
        }

        struct ExportLayerPlan {
            hd: usize,
            src_cap: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            live_start: usize,
            live_count: usize,
            dst_stride: usize,
            k_byte_off: usize,
            v_byte_off: usize,
            q8_bytes: usize,
            sc_off_bytes: usize,
            sc_bytes: usize,
            tensor_bytes: usize,
            kv_k_sub: (u64, u64, u32, u32),
            kv_v_sub: (u64, u64, u32, u32),
        }

        let align_u64 = vk.min_storage_buffer_offset_alignment.max(4);
        let stage_align = (align_u64 as usize).max(128);
        let max_range = vk.max_storage_buffer_range as u64;

        let mut plans = Vec::with_capacity(first_shared);
        let mut cursor = 0usize;
        for l in 0..first_shared {
            let layer = &self.model.layers[l];
            let hd = cfg.layer_head_dim(l);
            if hd == 0 || hd % 64 != 0 {
                return Ok(None);
            }
            let src_cap = layer.kv_cap as usize;
            let src_sliding = layer.is_sliding;
            let (dst_cap, dst_sliding) = match dst_specs.and_then(|s| s[l]) {
                Some(spec) => {
                    if spec.n_kv != n_kv || spec.head_dim != hd {
                        return Ok(None);
                    }
                    (spec.cap, spec.sliding)
                }
                None => (src_cap, src_sliding),
            };
            if !dst_sliding && pos > dst_cap {
                return Ok(None);
            }
            let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
            let dst_start = if dst_sliding { pos.saturating_sub(dst_cap) } else { 0 };
            let live_start = src_start.max(dst_start);
            let live_count = pos.saturating_sub(live_start);
            let dst_stride = if dst_sliding { pos.min(dst_cap) } else { pos };
            let (q8_bytes, sc_off_bytes, sc_bytes, tensor_bytes) = match kv_fmt {
                KvFormat::F16 => (0, 0, 0, n_kv * dst_stride * hd * 2),
                KvFormat::Q8G32 => (
                    n_kv * dst_stride * hd,
                    kv_q8_scale_offset(n_kv, dst_stride, hd),
                    n_kv * dst_stride * (hd / 16),
                    kv_q8_tensor_bytes(n_kv, dst_stride, hd),
                ),
            };
            if (tensor_bytes as u64) > max_range {
                return Ok(None);
            }
            let sc_words = src_cap * (n_kv * hd / 64);
            let kv_k_sub = aligned_kv_subrange(layer.kv_k_q8, layer.kv_k_sc, sc_words, align_u64, self.kv_buf.size);
            let kv_v_sub = aligned_kv_subrange(layer.kv_v_q8, layer.kv_v_sc, sc_words, align_u64, self.kv_buf.size);
            if kv_k_sub.1 > max_range || kv_v_sub.1 > max_range {
                return Ok(None);
            }

            cursor = align_up_usize(cursor, stage_align);
            let k_byte_off = cursor;
            cursor += tensor_bytes;
            cursor = align_up_usize(cursor, stage_align);
            let v_byte_off = cursor;
            cursor += tensor_bytes;

            plans.push(ExportLayerPlan {
                hd,
                src_cap,
                src_sliding,
                dst_cap,
                dst_sliding,
                live_start,
                live_count,
                dst_stride,
                k_byte_off,
                v_byte_off,
                q8_bytes,
                sc_off_bytes,
                sc_bytes,
                tensor_bytes,
                kv_k_sub,
                kv_v_sub,
            });
        }

        let total_staging_bytes = cursor;
        let mut gpu_ms = 0.0;
        let mut sync_ms = 0.0;

        if pos > 0 && total_staging_bytes > 0 {
            self.ensure_handoff_staging(total_staging_bytes)?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let vk = &self.model.vk;
            let t_gpu = std::time::Instant::now();
            let mut batch_open = false;
            let mut batch_bytes = 0usize;

            for pl in &plans {
                if pl.live_count == 0 {
                    continue;
                }
                let bytes_per_pos = match kv_fmt {
                    KvFormat::F16 => 2 * n_kv * pl.hd * 2,
                    KvFormat::Q8G32 => 2 * n_kv * (pl.hd + pl.hd / 16),
                };
                let max_pos_per_batch = (MAX_HANDOFF_BATCH_VHF_BYTES / bytes_per_pos.max(1)).max(1);
                let mut done = 0usize;
                while done < pl.live_count {
                    let rem_pos = pl.live_count - done;
                    if batch_open && batch_bytes >= MAX_HANDOFF_BATCH_VHF_BYTES {
                        vk.submit_and_wait()?;
                        batch_open = false;
                        batch_bytes = 0;
                    }
                    let chunk = rem_pos.min(max_pos_per_batch).min(
                        ((MAX_HANDOFF_BATCH_VHF_BYTES.saturating_sub(batch_bytes)) / bytes_per_pos.max(1)).max(1),
                    );
                    if !batch_open {
                        vk.begin_batch()?;
                        batch_open = true;
                    }
                    let (k_base, k_rng, k_q8_rel, k_sc_rel) = pl.kv_k_sub;
                    let (v_base, v_rng, v_q8_rel, v_sc_rel) = pl.kv_v_sub;
                    match kv_fmt {
                        KvFormat::F16 => {
                            vk.cmd_kv_export_vhf(
                                &self.kv_buf,
                                k_base,
                                k_rng,
                                &staging.buf,
                                pl.k_byte_off as u64,
                                pl.tensor_bytes as u64,
                                &KvExportVhfPush {
                                    q8_off: k_q8_rel,
                                    sc_off: k_sc_rel,
                                    out_off: 0,
                                    n_kv: n_kv as u32,
                                    hd: pl.hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    dst_cap: pl.dst_cap as u32,
                                    dst_sliding: u32::from(pl.dst_sliding),
                                    dst_head_stride: pl.dst_stride as u32,
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                            vk.cmd_kv_export_vhf(
                                &self.kv_buf,
                                v_base,
                                v_rng,
                                &staging.buf,
                                pl.v_byte_off as u64,
                                pl.tensor_bytes as u64,
                                &KvExportVhfPush {
                                    q8_off: v_q8_rel,
                                    sc_off: v_sc_rel,
                                    out_off: 0,
                                    n_kv: n_kv as u32,
                                    hd: pl.hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    dst_cap: pl.dst_cap as u32,
                                    dst_sliding: u32::from(pl.dst_sliding),
                                    dst_head_stride: pl.dst_stride as u32,
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                        }
                        KvFormat::Q8G32 => {
                            let sc_off_w = (pl.sc_off_bytes / 4) as u32;
                            vk.cmd_kv_export_q8(
                                &self.kv_buf,
                                k_base,
                                k_rng,
                                &staging.buf,
                                pl.k_byte_off as u64,
                                pl.tensor_bytes as u64,
                                &KvExportQ8Push {
                                    q8_off: k_q8_rel,
                                    sc_off: k_sc_rel,
                                    out_q8_off: 0,
                                    out_sc_off: sc_off_w,
                                    n_kv: n_kv as u32,
                                    hd: pl.hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    dst_cap: pl.dst_cap as u32,
                                    dst_sliding: u32::from(pl.dst_sliding),
                                    dst_head_stride: pl.dst_stride as u32,
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                            vk.cmd_kv_export_q8(
                                &self.kv_buf,
                                v_base,
                                v_rng,
                                &staging.buf,
                                pl.v_byte_off as u64,
                                pl.tensor_bytes as u64,
                                &KvExportQ8Push {
                                    q8_off: v_q8_rel,
                                    sc_off: v_sc_rel,
                                    out_q8_off: 0,
                                    out_sc_off: sc_off_w,
                                    n_kv: n_kv as u32,
                                    hd: pl.hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    dst_cap: pl.dst_cap as u32,
                                    dst_sliding: u32::from(pl.dst_sliding),
                                    dst_head_stride: pl.dst_stride as u32,
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                        }
                    }
                    batch_bytes += chunk * bytes_per_pos;
                    done += chunk;
                }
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

        let mut layers = Vec::with_capacity(first_shared);
        for pl in &plans {
            match kv_fmt {
                KvFormat::F16 => layers.push(VhfLayerRef::Kv {
                    n_kv,
                    head_dim: pl.hd,
                    cap: pl.dst_cap,
                    head_stride_slots: pl.dst_stride,
                    live_slots: pl.dst_stride,
                    sliding: pl.dst_sliding,
                    k: &staging_bytes[pl.k_byte_off..pl.k_byte_off + pl.tensor_bytes],
                    v: &staging_bytes[pl.v_byte_off..pl.v_byte_off + pl.tensor_bytes],
                }),
                KvFormat::Q8G32 => layers.push(VhfLayerRef::KvQ8 {
                    n_kv,
                    head_dim: pl.hd,
                    cap: pl.dst_cap,
                    head_stride_slots: pl.dst_stride,
                    live_slots: pl.dst_stride,
                    sliding: pl.dst_sliding,
                    k: &staging_bytes[pl.k_byte_off..pl.k_byte_off + pl.q8_bytes],
                    v: &staging_bytes[pl.v_byte_off..pl.v_byte_off + pl.q8_bytes],
                    k_sc: &staging_bytes[pl.k_byte_off + pl.sc_off_bytes..pl.k_byte_off + pl.sc_off_bytes + pl.sc_bytes],
                    v_sc: &staging_bytes[pl.v_byte_off + pl.sc_off_bytes..pl.v_byte_off + pl.sc_off_bytes + pl.sc_bytes],
                }),
            }
        }
        let view = VhfTransferView {
            arch: "gemma4",
            pos,
            rope_delta: 0,
            layers: &layers,
            logits: &self.logits,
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
        if !(vk.has_kv_vhf_pipelines() || vk.has_kv_q8_pipelines()) {
            return Ok(None);
        }
        let cfg = &self.model.cfg;
        let first_shared = cfg.first_kv_shared_layer();
        let n_kv = cfg.num_key_value_heads;
        let sw = cfg.sliding_window;

        // Validate completely before mutating session state or GPU buffers.
        if view.arch != "gemma4" {
            return Err(format!("gemma4 vulkan vhf import: arch mismatch {:?} != \"gemma4\"", view.arch));
        }
        if view.pos > self.max_ctx {
            return Err(format!("gemma4 vulkan vhf import: pos {} exceeds max_ctx {}", view.pos, self.max_ctx));
        }
        if !view.logits.is_empty() && view.logits.len() != cfg.vocab_size {
            return Err(format!(
                "gemma4 vulkan vhf import: logits len {} != vocab_size {}",
                view.logits.len(),
                cfg.vocab_size
            ));
        }
        if view.layers.len() != first_shared {
            return Err(format!(
                "gemma4 vulkan vhf import: layers len {} != first_kv_shared_layer {}",
                view.layers.len(),
                first_shared
            ));
        }

        let pos = view.pos;
        let align_u64 = vk.min_storage_buffer_offset_alignment.max(4);
        let stage_align = (align_u64 as usize).max(128);
        let max_range = vk.max_storage_buffer_range as u64;

        struct ImportLayerPlan<'a> {
            hd: usize,
            src_cap: usize,
            src_stride: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            live_start: usize,
            live_count: usize,
            staged_stride: usize,
            k_src: &'a [u8],
            v_src: &'a [u8],
            k_sc_src: &'a [u8],
            v_sc_src: &'a [u8],
            k_byte_off: usize,
            v_byte_off: usize,
            q8_bytes: usize,
            sc_off_bytes: usize,
            sc_bytes: usize,
            tensor_bytes: usize,
            kv_k_sub: (u64, u64, u32, u32),
            kv_v_sub: (u64, u64, u32, u32),
        }

        let mut seen_fmt: Option<KvFormat> = None;
        let mut plans = Vec::with_capacity(first_shared);
        let mut cursor = 0usize;
        for (l, ls) in view.layers.iter().enumerate() {
            let (layer_fmt, sn, shd, src_cap, head_stride_slots, live_slots, src_sliding, k, v, k_sc, v_sc) = match *ls {
                VhfLayerRef::Kv {
                    n_kv: sn,
                    head_dim: shd,
                    cap,
                    head_stride_slots,
                    live_slots,
                    sliding,
                    k,
                    v,
                } => (KvFormat::F16, sn, shd, cap, head_stride_slots, live_slots, sliding, k, v, &[][..], &[][..]),
                VhfLayerRef::KvQ8 {
                    n_kv: sn,
                    head_dim: shd,
                    cap,
                    head_stride_slots,
                    live_slots,
                    sliding,
                    k,
                    v,
                    k_sc,
                    v_sc,
                } => (KvFormat::Q8G32, sn, shd, cap, head_stride_slots, live_slots, sliding, k, v, k_sc, v_sc),
                _ => {
                    return Err(format!(
                        "gemma4 vulkan vhf import: layer {l} is not VhfLayerRef::Kv or VhfLayerRef::KvQ8"
                    ));
                }
            };
            if let Some(prev) = seen_fmt {
                if prev != layer_fmt {
                    return Err(format!(
                        "gemma4 vulkan vhf import: mixed KV formats at layer {l} ({prev:?} vs {layer_fmt:?})"
                    ));
                }
            } else {
                seen_fmt = Some(layer_fmt);
            }
            let layer = &self.model.layers[l];
            let hd = cfg.layer_head_dim(l);
            let dst_cap = layer.kv_cap as usize;
            if hd == 0 || hd % 64 != 0 {
                return Ok(None);
            }
            if sn != n_kv || shd != hd {
                return Err(format!(
                    "gemma4 vulkan vhf import: layer {l} shape mismatch src=({sn},{shd}) dst=({n_kv},{hd})"
                ));
            }
            let need_src_slots = if src_sliding { pos.min(src_cap) } else { pos };
            if live_slots < need_src_slots || head_stride_slots < live_slots {
                return Err(format!(
                    "gemma4 vulkan vhf import: layer {l} live_slots={live_slots} stride={head_stride_slots} < need={need_src_slots}"
                ));
            }
            match layer_fmt {
                KvFormat::F16 => {
                    let min_bytes = n_kv * head_stride_slots * hd * 2;
                    if k.len() < min_bytes || v.len() < min_bytes {
                        return Err(format!(
                            "gemma4 vulkan vhf import: layer {l} k/v len ({},{}) < expected {min_bytes}",
                            k.len(),
                            v.len()
                        ));
                    }
                }
                KvFormat::Q8G32 => {
                    let min_q = n_kv * head_stride_slots * hd;
                    let min_sc = n_kv * head_stride_slots * (hd / 16);
                    if k.len() < min_q || v.len() < min_q || k_sc.len() < min_sc || v_sc.len() < min_sc {
                        return Err(format!(
                            "gemma4 vulkan vhf import: layer {l} q8 k/v/sc len ({},{},{},{}) < expected ({min_q},{min_sc})",
                            k.len(),
                            v.len(),
                            k_sc.len(),
                            v_sc.len()
                        ));
                    }
                }
            }
            if !layer.is_sliding {
                if pos > dst_cap {
                    return Err(format!("gemma4 vulkan vhf import: full layer {l} pos {pos} > dst_cap {dst_cap}"));
                }
                if pos > src_cap {
                    return Err(format!("gemma4 vulkan vhf import: full layer {l} pos {pos} > src_cap {src_cap}"));
                }
            } else if src_sliding {
                if pos > src_cap && src_cap < sw {
                    return Err(format!(
                        "gemma4 vulkan vhf import: sliding layer {l} src_cap {src_cap} < sliding_window {sw} at pos {pos}"
                    ));
                }
            } else if pos > src_cap {
                return Err(format!(
                    "gemma4 vulkan vhf import: sliding layer {l} linear src_cap {src_cap} < pos {pos}"
                ));
            }

            let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
            let live_start = if layer.is_sliding {
                src_start.max(pos.saturating_sub(dst_cap))
            } else {
                src_start
            };
            let live_count = pos.saturating_sub(live_start);
            let staged_stride = if src_sliding { pos.min(src_cap) } else { pos };
            let (q8_bytes, sc_off_bytes, sc_bytes, tensor_bytes) = match layer_fmt {
                KvFormat::F16 => (0, 0, 0, n_kv * staged_stride * hd * 2),
                KvFormat::Q8G32 => (
                    n_kv * staged_stride * hd,
                    kv_q8_scale_offset(n_kv, staged_stride, hd),
                    n_kv * staged_stride * (hd / 16),
                    kv_q8_tensor_bytes(n_kv, staged_stride, hd),
                ),
            };
            if (tensor_bytes as u64) > max_range {
                return Ok(None);
            }
            let sc_words = dst_cap * (n_kv * hd / 64);
            let kv_k_sub = aligned_kv_subrange(layer.kv_k_q8, layer.kv_k_sc, sc_words, align_u64, self.kv_buf.size);
            let kv_v_sub = aligned_kv_subrange(layer.kv_v_q8, layer.kv_v_sc, sc_words, align_u64, self.kv_buf.size);
            if kv_k_sub.1 > max_range || kv_v_sub.1 > max_range {
                return Ok(None);
            }

            cursor = align_up_usize(cursor, stage_align);
            let k_byte_off = cursor;
            cursor += tensor_bytes;
            cursor = align_up_usize(cursor, stage_align);
            let v_byte_off = cursor;
            cursor += tensor_bytes;

            plans.push(ImportLayerPlan {
                hd,
                src_cap,
                src_stride: head_stride_slots,
                src_sliding,
                dst_cap,
                dst_sliding: layer.is_sliding,
                live_start,
                live_count,
                staged_stride,
                k_src: k,
                v_src: v,
                k_sc_src: k_sc,
                v_sc_src: v_sc,
                k_byte_off,
                v_byte_off,
                q8_bytes,
                sc_off_bytes,
                sc_bytes,
                tensor_bytes,
                kv_k_sub,
                kv_v_sub,
            });
        }

        let kv_fmt = seen_fmt.unwrap_or(KvFormat::F16);
        let has_pipes = match kv_fmt {
            KvFormat::F16 => vk.has_kv_vhf_pipelines(),
            KvFormat::Q8G32 => vk.has_kv_q8_pipelines(),
        };
        if !has_pipes {
            return Ok(None);
        }

        let total_staging_bytes = cursor;
        let mut phases = HandoffPhaseTimings { used_gpu: true, ..Default::default() };

        if pos > 0 && total_staging_bytes > 0 {
            self.ensure_handoff_staging(total_staging_bytes)?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let dst_all = unsafe { std::slice::from_raw_parts_mut(staging.buf.mapped, total_staging_bytes) };

            let t_cp = std::time::Instant::now();
            struct StageCopy<'a> {
                src: &'a [u8],
                dst: &'a mut [u8],
                row_b: usize,
                src_cap: usize,
                src_stride: usize,
                src_sliding: bool,
                staged_stride: usize,
                live_start: usize,
                live_end: usize,
            }
            let mut copies = Vec::with_capacity(first_shared * if kv_fmt == KvFormat::Q8G32 { 4 } else { 2 });
            let mut rem = dst_all;
            let mut cur = 0usize;
            for pl in &plans {
                let (_, r0) = rem.split_at_mut(pl.k_byte_off - cur);
                let (k_dst, r1) = r0.split_at_mut(pl.tensor_bytes);
                let (_, r2) = r1.split_at_mut(pl.v_byte_off - (pl.k_byte_off + pl.tensor_bytes));
                let (v_dst, r3) = r2.split_at_mut(pl.tensor_bytes);
                rem = r3;
                cur = pl.v_byte_off + pl.tensor_bytes;
                if pl.live_count > 0 {
                    match kv_fmt {
                        KvFormat::F16 => {
                            copies.push(StageCopy {
                                src: pl.k_src,
                                dst: k_dst,
                                row_b: pl.hd * 2,
                                src_cap: pl.src_cap,
                                src_stride: pl.src_stride,
                                src_sliding: pl.src_sliding,
                                staged_stride: pl.staged_stride,
                                live_start: pl.live_start,
                                live_end: pl.live_start + pl.live_count,
                            });
                            copies.push(StageCopy {
                                src: pl.v_src,
                                dst: v_dst,
                                row_b: pl.hd * 2,
                                src_cap: pl.src_cap,
                                src_stride: pl.src_stride,
                                src_sliding: pl.src_sliding,
                                staged_stride: pl.staged_stride,
                                live_start: pl.live_start,
                                live_end: pl.live_start + pl.live_count,
                            });
                        }
                        KvFormat::Q8G32 => {
                            let (kq_dst, k_tail) = k_dst.split_at_mut(pl.sc_off_bytes);
                            let (vq_dst, v_tail) = v_dst.split_at_mut(pl.sc_off_bytes);
                            copies.push(StageCopy {
                                src: pl.k_src,
                                dst: &mut kq_dst[..pl.q8_bytes],
                                row_b: pl.hd,
                                src_cap: pl.src_cap,
                                src_stride: pl.src_stride,
                                src_sliding: pl.src_sliding,
                                staged_stride: pl.staged_stride,
                                live_start: pl.live_start,
                                live_end: pl.live_start + pl.live_count,
                            });
                            copies.push(StageCopy {
                                src: pl.k_sc_src,
                                dst: &mut k_tail[..pl.sc_bytes],
                                row_b: pl.hd / 16,
                                src_cap: pl.src_cap,
                                src_stride: pl.src_stride,
                                src_sliding: pl.src_sliding,
                                staged_stride: pl.staged_stride,
                                live_start: pl.live_start,
                                live_end: pl.live_start + pl.live_count,
                            });
                            copies.push(StageCopy {
                                src: pl.v_src,
                                dst: &mut vq_dst[..pl.q8_bytes],
                                row_b: pl.hd,
                                src_cap: pl.src_cap,
                                src_stride: pl.src_stride,
                                src_sliding: pl.src_sliding,
                                staged_stride: pl.staged_stride,
                                live_start: pl.live_start,
                                live_end: pl.live_start + pl.live_count,
                            });
                            copies.push(StageCopy {
                                src: pl.v_sc_src,
                                dst: &mut v_tail[..pl.sc_bytes],
                                row_b: pl.hd / 16,
                                src_cap: pl.src_cap,
                                src_stride: pl.src_stride,
                                src_sliding: pl.src_sliding,
                                staged_stride: pl.staged_stride,
                                live_start: pl.live_start,
                                live_end: pl.live_start + pl.live_count,
                            });
                        }
                    }
                }
            }

            let run_copy = |c: StageCopy<'_>| {
                let row_b = c.row_b;
                let (r1, r2) = kv_slot_runs(c.live_start..c.live_end, c.src_cap, c.src_sliding);
                let full_contiguous = r1.len() + r2.as_ref().map_or(0, |r| r.len()) == c.staged_stride;
                if full_contiguous && (n_kv == 1 || c.src_stride == c.staged_stride) {
                    let bytes = n_kv * c.staged_stride * row_b;
                    c.dst[..bytes].copy_from_slice(&c.src[..bytes]);
                } else if full_contiguous {
                    let copy_bytes = c.staged_stride * row_b;
                    for h in 0..n_kv {
                        let so = h * c.src_stride * row_b;
                        let d_o = h * c.staged_stride * row_b;
                        c.dst[d_o..d_o + copy_bytes].copy_from_slice(&c.src[so..so + copy_bytes]);
                    }
                } else {
                    for h in 0..n_kv {
                        let s_head = h * c.src_stride * row_b;
                        let d_head = h * c.staged_stride * row_b;
                        for run in [Some(r1.clone()), r2.clone()].into_iter().flatten() {
                            if run.is_empty() {
                                continue;
                            }
                            let so = s_head + run.start * row_b;
                            let d_o = d_head + run.start * row_b;
                            let len = run.len() * row_b;
                            c.dst[d_o..d_o + len].copy_from_slice(&c.src[so..so + len]);
                        }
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
                let mut buckets: Vec<Vec<StageCopy<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
                let mut loads = vec![0usize; n_threads];
                for c in copies {
                    let w = c.dst.len();
                    let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
                    loads[bi] += w;
                    buckets[bi].push(c);
                }
                std::thread::scope(|s| {
                    for bucket in buckets {
                        s.spawn(move || {
                            for c in bucket {
                                run_copy(c);
                            }
                        });
                    }
                });
            }
            phases.memcpy_ms = t_cp.elapsed().as_secs_f64() * 1e3;

            let vk = &self.model.vk;
            let t_sync = std::time::Instant::now();
            vk.flush_host_buf(staging, 0, total_staging_bytes)?;
            phases.sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;

            let t_gpu = std::time::Instant::now();
            let mut batch_open = false;
            let mut batch_bytes = 0usize;
            for pl in &plans {
                if pl.live_count == 0 {
                    continue;
                }
                let bytes_per_pos = match kv_fmt {
                    KvFormat::F16 => 2 * n_kv * pl.hd * 2,
                    KvFormat::Q8G32 => 2 * n_kv * (pl.hd + pl.hd / 16),
                };
                let max_pos_per_batch = (MAX_HANDOFF_BATCH_VHF_BYTES / bytes_per_pos.max(1)).max(1);
                let mut done = 0usize;
                while done < pl.live_count {
                    let rem_pos = pl.live_count - done;
                    if batch_open && batch_bytes >= MAX_HANDOFF_BATCH_VHF_BYTES {
                        vk.submit_and_wait()?;
                        batch_open = false;
                        batch_bytes = 0;
                    }
                    let chunk = rem_pos.min(max_pos_per_batch).min(
                        ((MAX_HANDOFF_BATCH_VHF_BYTES.saturating_sub(batch_bytes)) / bytes_per_pos.max(1)).max(1),
                    );
                    if !batch_open {
                        vk.begin_batch()?;
                        batch_open = true;
                    }
                    let (k_base, k_rng, k_q8_rel, k_sc_rel) = pl.kv_k_sub;
                    let (v_base, v_rng, v_q8_rel, v_sc_rel) = pl.kv_v_sub;
                    match kv_fmt {
                        KvFormat::F16 => {
                            vk.cmd_kv_import_vhf(
                                &staging.buf,
                                pl.k_byte_off as u64,
                                pl.tensor_bytes as u64,
                                &self.kv_buf,
                                k_base,
                                k_rng,
                                &KvImportVhfPush {
                                    in_off: 0,
                                    q8_off: k_q8_rel,
                                    sc_off: k_sc_rel,
                                    n_kv: n_kv as u32,
                                    hd: pl.hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    src_head_stride: pl.staged_stride as u32,
                                    dst_cap: pl.dst_cap as u32,
                                    dst_sliding: u32::from(pl.dst_sliding),
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                            vk.cmd_kv_import_vhf(
                                &staging.buf,
                                pl.v_byte_off as u64,
                                pl.tensor_bytes as u64,
                                &self.kv_buf,
                                v_base,
                                v_rng,
                                &KvImportVhfPush {
                                    in_off: 0,
                                    q8_off: v_q8_rel,
                                    sc_off: v_sc_rel,
                                    n_kv: n_kv as u32,
                                    hd: pl.hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    src_head_stride: pl.staged_stride as u32,
                                    dst_cap: pl.dst_cap as u32,
                                    dst_sliding: u32::from(pl.dst_sliding),
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                        }
                        KvFormat::Q8G32 => {
                            let sc_off_w = (pl.sc_off_bytes / 4) as u32;
                            vk.cmd_kv_import_q8(
                                &staging.buf,
                                pl.k_byte_off as u64,
                                pl.tensor_bytes as u64,
                                &self.kv_buf,
                                k_base,
                                k_rng,
                                &KvImportQ8Push {
                                    in_q8_off: 0,
                                    in_sc_off: sc_off_w,
                                    q8_off: k_q8_rel,
                                    sc_off: k_sc_rel,
                                    n_kv: n_kv as u32,
                                    hd: pl.hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    src_head_stride: pl.staged_stride as u32,
                                    dst_cap: pl.dst_cap as u32,
                                    dst_sliding: u32::from(pl.dst_sliding),
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                            vk.cmd_kv_import_q8(
                                &staging.buf,
                                pl.v_byte_off as u64,
                                pl.tensor_bytes as u64,
                                &self.kv_buf,
                                v_base,
                                v_rng,
                                &KvImportQ8Push {
                                    in_q8_off: 0,
                                    in_sc_off: sc_off_w,
                                    q8_off: v_q8_rel,
                                    sc_off: v_sc_rel,
                                    n_kv: n_kv as u32,
                                    hd: pl.hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    src_head_stride: pl.staged_stride as u32,
                                    dst_cap: pl.dst_cap as u32,
                                    dst_sliding: u32::from(pl.dst_sliding),
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                        }
                    }
                    batch_bytes += chunk * bytes_per_pos;
                    done += chunk;
                }
            }
            if batch_open {
                vk.submit_and_wait()?;
            }
            phases.gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
        }

        self.pos = pos;
        if !view.logits.is_empty() {
            self.logits.copy_from_slice(view.logits);
        } else {
            self.logits.fill(0.0);
        }
        self.last_handoff_phases = phases;
        Ok(Some(phases))
    }

    fn last_handoff_phases(&self) -> HandoffPhaseTimings {
        self.last_handoff_phases
    }
}

impl Drop for Gemma4VulkanSession {
    fn drop(&mut self) {
        let vk = &self.model.vk;
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
        let b1 = std::mem::replace(&mut self.kv_buf, z());
        let b2 = std::mem::replace(&mut self.act_buf, z());
        let b3 = std::mem::replace(&mut self.io_buf, z());
        let b4 = std::mem::replace(&mut self.logits_dev_buf, z());
        let b5 = std::mem::replace(&mut self.argmax_val_buf, z());
        let b6 = std::mem::replace(&mut self.argmax_idx_buf, z());
        if b1.buffer != 0 { vk.free_buffer(b1); }
        if b2.buffer != 0 { vk.free_buffer(b2); }
        if b3.buffer != 0 { vk.free_buffer(b3); }
        if b4.buffer != 0 { vk.free_buffer(b4); }
        if b5.buffer != 0 { vk.free_buffer(b5); }
        if b6.buffer != 0 { vk.free_buffer(b6); }
        if let Some(b) = self.verify_io_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.mtp_kv_staging.take() { vk.free_host_buffer(b); }
        if let Some(b) = join_host_staging(&mut self.pending_staging) { vk.free_host_buffer(b); }
        if let Some(b) = self.handoff_staging.take() { vk.free_host_buffer(b); }
    }
}
