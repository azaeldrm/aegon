use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::dflash::{DFlashConfig, DFlashLoader, DFlashTensor};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::mtp::MtpDrafterCost;
use aegon_core::mtp_weights::{q8_g32_scales_offset, q8_g32_total_bytes};
use aegon_core::quant::{f16_to_f32, q4_g32_scales_offset, q4_g32_total_bytes};
use aegon_core::weights::WeightSource;

use crate::ops::{
    ActMulPush, AttnQ8CombinePush, DFlashAttnPush, DFlashConvPush, DFlashTopkS1Push,
    DFlashTopkS2Push, MtpQ8GemmPush, Q8MatLoc, QkNormRopeQ8Push, RmsNormFusePush, RmsNormPush,
    SlabBuilder,
};
use crate::qwen35_vk::Qwen35VulkanModel;
use crate::qwen4_moe_vk::Qwen4MoeVulkanModel;
use crate::vk::{
    MatKind, MatSlice, MixedLmHeadChunk, VkBuf, VkContext, VkPipelineObj,
    build_lm_head_chunks_auto,
};

const SPV_DFLASH_CONV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_dflash_conv.spv"));
const SPV_DFLASH_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_dflash_attn.spv"));
const SPV_DFLASH_TOPK_S1: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_dflash_topk_s1.spv"));
const SPV_DFLASH_TOPK_S2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_dflash_topk_s2.spv"));
const SPV_MTP_Q8_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_q8_gemm.spv"));

const MAX_AUX_CHUNK: usize = 64;
const TOPK_BLOCKS: u32 = 64;
const VERIFY_Q8_MAX_ELEMS: usize = 512 * 1024;
const RING_KV_SLACK: usize = 256;
const RING_KV_MIN_CTX: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashGpuQuant {
    Q4G32,
    Q4G32Mse,
    Q8G32,
}

impl DFlashGpuQuant {
    pub const RECOMMENDED: Self = Self::Q4G32;

    pub fn from_env_or(default: Self) -> Self {
        let Ok(raw) = std::env::var("AEGON_DFLASH_QUANT") else {
            return default;
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "q4" | "q4_g32" | "q4g32" => Self::Q4G32,
            "q4_mse" | "q4_g32_mse" | "q4mse" => Self::Q4G32Mse,
            "q8" | "q8_g32" | "q8g32" => Self::Q8G32,
            _ => default,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q4G32 => "q4",
            Self::Q4G32Mse => "q4mse",
            Self::Q8G32 => "q8",
        }
    }
}

pub struct DFlashGpuDraftDetailed {
    pub tokens: Vec<u32>,
    pub conf_probs: Vec<f32>,
    pub log_probs: Vec<f32>,
    pub hidden: Vec<f32>,
    pub top_ids: Vec<u32>,
    pub top_logits: Vec<f32>,
    pub top_mass: Vec<f32>,
    pub selector_scores: Vec<f32>,
    pub selector_log_probs: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DFlashGpuTiming {
    pub ctx_ms: f64,
    pub layers_ms: f64,
    pub head_topk_ms: f64,
    pub selector_ms: f64,
    pub total_ms: f64,
}

pub enum DFlashTargetGpu {
    Qwen35(Arc<Qwen35VulkanModel>),
    Qwen4Moe(Arc<Qwen4MoeVulkanModel>),
    Owned {
        vk: Arc<VkContext>,
        weights: WeightSource,
        lm_chunks: Vec<MixedLmHeadChunk>,
    },
}

impl DFlashTargetGpu {
    pub fn from_qwen35(model: Arc<Qwen35VulkanModel>) -> Self {
        Self::Qwen35(model)
    }

    pub fn from_qwen4_moe(model: Arc<Qwen4MoeVulkanModel>) -> Self {
        Self::Qwen4Moe(model)
    }

    pub fn from_weight_source(
        vk: Arc<VkContext>,
        weights: WeightSource,
        tie_word_embeddings: bool,
    ) -> Result<Self, String> {
        let lm_name = if tie_word_embeddings {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let lm_chunks = build_lm_head_chunks_auto(&vk, &weights, lm_name)?;
        Ok(Self::Owned {
            vk,
            weights,
            lm_chunks,
        })
    }

    pub fn from_weight_source_embed_only(vk: Arc<VkContext>, weights: WeightSource) -> Self {
        Self::Owned {
            vk,
            weights,
            lm_chunks: Vec::new(),
        }
    }

    #[inline]
    pub fn vk(&self) -> &Arc<VkContext> {
        match self {
            Self::Qwen35(m) => &m.vk,
            Self::Qwen4Moe(m) => &m.vk,
            Self::Owned { vk, .. } => vk,
        }
    }

    #[inline]
    fn lm_chunks(&self) -> &[MixedLmHeadChunk] {
        match self {
            Self::Qwen35(m) => m.lm_chunks(),
            Self::Qwen4Moe(m) => m.lm_chunks(),
            Self::Owned { lm_chunks, .. } => lm_chunks,
        }
    }

    fn lookup_embed(&self, token_id: u32, dst: &mut [f32]) -> Result<(), String> {
        let weights = match self {
            Self::Qwen35(m) => &m.weights,
            Self::Qwen4Moe(m) => &m.weights,
            Self::Owned { weights, .. } => weights,
        };
        weights.lookup_row_f32("token_embd.weight", token_id as usize, dst)
    }
}

impl Drop for DFlashTargetGpu {
    fn drop(&mut self) {
        if let Self::Owned { vk, lm_chunks, .. } = self {
            for c in lm_chunks.drain(..) {
                vk.free_buffer(c.slab);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum DMat {
    Q4(MatSlice),
    Q8(Q8MatLoc),
}

struct DraftLmChunk {
    slab_idx: usize,
    row_start: u32,
    mat: DMat,
}

struct DFlashConvGpu {
    slab_idx: usize,
    base_kernel_f32: u32,
    kernel_proj: DMat,
}

struct DFlashLayerGpu {
    attn_slab_idx: usize,
    mlp_gu_slab_idx: usize,
    mlp_down_slab_idx: usize,
    input_ln_f32: u32,
    post_attn_ln_f32: u32,
    q_norm_f32: u32,
    k_norm_f32: u32,
    q_proj: DMat,
    k_proj: DMat,
    v_proj: DMat,
    o_proj: DMat,
    gate_proj: DMat,
    up_proj: DMat,
    down_proj: DMat,
    attn_conv: Option<DFlashConvGpu>,
    mlp_conv: Option<DFlashConvGpu>,
}

struct Q8HostTable {
    rows: usize,
    cols: usize,
    sc_off: usize,
    bytes: Vec<u8>,
}

impl Q8HostTable {
    fn from_quantized(bytes: Vec<u8>, rows: usize, cols: usize) -> Self {
        let sc_off = q8_g32_scales_offset(rows, cols);
        Self {
            rows,
            cols,
            sc_off,
            bytes,
        }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    fn decode_row_f32(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row >= self.rows || dst.len() != self.cols {
            return Err(format!(
                "Q8HostTable::decode_row_f32 out of bounds: row {row}/{}, dst {}/{}",
                self.rows,
                dst.len(),
                self.cols
            ));
        }
        let n_groups = self.cols / 32;
        let s_stride = n_groups * 2;
        let qs = &self.bytes[row * self.cols..(row + 1) * self.cols];
        let sc = &self.bytes[self.sc_off + row * s_stride..self.sc_off + (row + 1) * s_stride];
        for g in 0..n_groups {
            let s = f16_to_f32(u16::from_le_bytes([sc[g * 2], sc[g * 2 + 1]]));
            let base = g * 32;
            for j in 0..32 {
                dst[base + j] = (qs[base + j] as i8 as f32) * s;
            }
        }
        Ok(())
    }

    fn dot_row_f32(&self, row: usize, q: &[f32]) -> Result<f32, String> {
        if row >= self.rows || q.len() != self.cols {
            return Err(format!(
                "Q8HostTable::dot_row_f32 out of bounds: row {row}/{}, q {}/{}",
                self.rows,
                q.len(),
                self.cols
            ));
        }
        let n_groups = self.cols / 32;
        let s_stride = n_groups * 2;
        let qs = &self.bytes[row * self.cols..(row + 1) * self.cols];
        let sc = &self.bytes[self.sc_off + row * s_stride..self.sc_off + (row + 1) * s_stride];
        let mut total = 0.0f32;
        for g in 0..n_groups {
            let s = f16_to_f32(u16::from_le_bytes([sc[g * 2], sc[g * 2 + 1]]));
            let base = g * 32;
            let mut g_acc = 0.0f32;
            for j in 0..32 {
                g_acc += (qs[base + j] as i8 as f32) * q[base + j];
            }
            total += g_acc * s;
        }
        Ok(total)
    }
}

struct DFlashSelectorHost {
    hp_slab_idx: usize,
    hidden_proj: DMat,
    pred_table: Q8HostTable,
    succ_table: Q8HostTable,
}

struct DFlashPipelines {
    conv: VkPipelineObj,
    attn: VkPipelineObj,
    topk_s1: VkPipelineObj,
    topk_s2: VkPipelineObj,
    q8_gemm: VkPipelineObj,
}

impl DFlashPipelines {
    fn create(vk: &VkContext) -> Result<Self, String> {
        Ok(Self {
            conv: vk.create_compute_pipeline(
                SPV_DFLASH_CONV,
                2,
                std::mem::size_of::<DFlashConvPush>() as u32,
            )?,
            attn: vk.create_compute_pipeline(
                SPV_DFLASH_ATTN,
                5,
                std::mem::size_of::<DFlashAttnPush>() as u32,
            )?,
            topk_s1: vk.create_compute_pipeline(
                SPV_DFLASH_TOPK_S1,
                3,
                std::mem::size_of::<DFlashTopkS1Push>() as u32,
            )?,
            topk_s2: vk.create_compute_pipeline(
                SPV_DFLASH_TOPK_S2,
                2,
                std::mem::size_of::<DFlashTopkS2Push>() as u32,
            )?,
            q8_gemm: vk.create_compute_pipeline(
                SPV_MTP_Q8_GEMM,
                3,
                std::mem::size_of::<MtpQ8GemmPush>() as u32,
            )?,
        })
    }

    fn destroy(self, vk: &VkContext) {
        vk.destroy_compute_pipeline(self.conv);
        vk.destroy_compute_pipeline(self.attn);
        vk.destroy_compute_pipeline(self.topk_s1);
        vk.destroy_compute_pipeline(self.topk_s2);
        vk.destroy_compute_pipeline(self.q8_gemm);
    }
}

#[derive(Clone, Copy)]
struct PendingDevAux {
    start_pos: usize,
    count: usize,
    handle: u64,
    byte_offset: u64,
    buf_size: usize,
}

pub struct DFlashVulkanDrafter {
    pub cfg: DFlashConfig,
    pub quant: DFlashGpuQuant,
    pub cost: MtpDrafterCost,
    pub max_ctx: usize,
    context_window: Option<usize>,
    target: DFlashTargetGpu,
    pipes: Option<DFlashPipelines>,

    slabs: Vec<VkBuf>,
    fc_slab_idx: usize,
    fc_mat: DMat,
    hidden_norm_f32: u32,
    final_norm_f32: u32,
    layers: Vec<DFlashLayerGpu>,
    draft_lm_head: Option<Vec<DraftLmChunk>>,
    draft_to_target: Option<Vec<u32>>,
    d2t_buf: Option<VkBuf>,
    selector: Option<DFlashSelectorHost>,

    mask_dev_buf: VkBuf,

    ctx_kv_bufs: Vec<VkBuf>,
    ctx_ring_cap: usize,
    kv_cap: usize,
    kv_q8_words: usize,
    kv_sc_words: usize,
    kv_k_q8: u32,
    kv_k_sc: u32,
    kv_v_q8: u32,
    kv_v_sc: u32,
    ctx_len: usize,
    pending_dev_aux: Option<PendingDevAux>,
    aux_gather_buf: Option<VkBuf>,
    aux_gather_cap: usize,
    aux_gather_start_pos: usize,
    aux_gather_count: usize,

    act_buf: VkBuf,
    batch_q: VkBuf,
    batch_m: VkBuf,
    base_logits_buf: VkBuf,
    io_buf: VkBuf,
    aux_upload_buf: Option<VkBuf>,

    off_h: u32,
    off_norm: u32,
    off_conv_d: u32,
    off_conv_x: u32,
    off_q: u32,
    off_q_rot: u32,
    off_k: u32,
    off_v: u32,
    off_attn: u32,
    off_o: u32,
    off_mlp_gate: u32,
    off_mlp_up: u32,
    off_mlp_act: u32,
    off_rot: u32,
    off_ctx_raw: u32,
    off_ctx: u32,
    off_ctx_k: u32,
    off_ctx_v: u32,
    ctx_kv_layer_stride: u32,
    off_topk_s1: u32,

    io_anchor_f32: u32,
    io_top_ids_u32: u32,
    io_top_vals_f32: u32,
    io_top_mass_f32: u32,
    io_sel_hp_f32: u32,

    anchor_emb_tmp: Vec<f32>,
    sel_pred_row: Vec<f32>,
    sel_q_row: Vec<f32>,
    sel_hp_tmp: Vec<f32>,
    top_ids_tmp: Vec<u32>,
    top_vals_tmp: Vec<f32>,
    top_mass_tmp: Vec<f32>,
}

// SAFETY: All Vulkan handles and mapped staging pointers are exclusively owned by this drafter and synchronized per submit.
unsafe impl Send for DFlashVulkanDrafter {}

#[inline]
fn mat_packed_bytes(quant: DFlashGpuQuant, rows: usize, cols: usize) -> usize {
    let raw = match quant {
        DFlashGpuQuant::Q4G32 | DFlashGpuQuant::Q4G32Mse => q4_g32_total_bytes(rows, cols),
        DFlashGpuQuant::Q8G32 => q8_g32_total_bytes(rows, cols),
    };
    align_up(raw as u64, DATA_ALIGN) as usize
}

#[inline]
fn f32_packed_bytes(elems: usize) -> usize {
    align_up((elems * 4) as u64, DATA_ALIGN) as usize
}

fn push_dflash_mat(
    sb: &mut SlabBuilder,
    loader: &DFlashLoader,
    tensor: DFlashTensor,
    quant: DFlashGpuQuant,
    num_threads: usize,
) -> Result<DMat, String> {
    match quant {
        DFlashGpuQuant::Q4G32 | DFlashGpuQuant::Q4G32Mse => {
            let mse = matches!(quant, DFlashGpuQuant::Q4G32Mse);
            let (bytes, rows, cols) = loader.quantize_matrix_q4_g32(tensor, mse, num_threads)?;
            let loc = sb.push_q4_soa_bytes(&bytes, rows, cols);
            Ok(DMat::Q4(MatSlice {
                qs_word_off: loc.qs_word_off,
                hi1_word_off: 0,
                sc_word_off: loc.sc_word_off,
                rows: loc.rows,
                cols: loc.cols,
                kind: MatKind::Q4G32,
                had_log2: 0,
                ..Default::default()
            }))
        }
        DFlashGpuQuant::Q8G32 => {
            let (bytes, rows, cols) = loader.quantize_matrix_q8_g32(tensor, num_threads)?;
            let loc = sb.push_q8_soa_bytes(&bytes, rows, cols);
            Ok(DMat::Q8(loc))
        }
    }
}

fn push_draft_lm_head_chunks(
    vk: &VkContext,
    slabs: &mut Vec<VkBuf>,
    sb: &mut SlabBuilder,
    loader: &DFlashLoader,
    quant: DFlashGpuQuant,
    num_threads: usize,
    max_slab_bytes: usize,
) -> Result<Vec<DraftLmChunk>, String> {
    let align_slack = DATA_ALIGN as usize;
    let mut chunks = Vec::new();
    match quant {
        DFlashGpuQuant::Q4G32 | DFlashGpuQuant::Q4G32Mse => {
            let mse = matches!(quant, DFlashGpuQuant::Q4G32Mse);
            let (bytes, rows, cols) =
                loader.quantize_matrix_q4_g32(DFlashTensor::DraftLmHead, mse, num_threads)?;
            let qs_row = cols / 2;
            let sc_row = (cols / 32) * 2;
            let sc_off = q4_g32_scales_offset(rows, cols);
            let row_bytes = qs_row + sc_row;
            let max_rows = ((max_slab_bytes.saturating_sub(align_slack) / row_bytes.max(1)) & !15)
                .max(16);
            let mut r0 = 0usize;
            while r0 < rows {
                let rc = max_rows.min(rows - r0);
                let need = mat_packed_bytes(quant, rc, cols);
                let projected =
                    align_up((sb.data.len() + need + align_slack) as u64, 256) as usize;
                if !sb.data.is_empty() && projected > max_slab_bytes {
                    let finished = std::mem::take(sb);
                    slabs.push(finished.upload(vk)?);
                }
                let slab_idx = slabs.len();
                let mut sub = Vec::with_capacity(q4_g32_total_bytes(rc, cols));
                sub.extend_from_slice(&bytes[r0 * qs_row..(r0 + rc) * qs_row]);
                let sub_sc_off = q4_g32_scales_offset(rc, cols);
                sub.resize(sub_sc_off, 0);
                sub.extend_from_slice(&bytes[sc_off + r0 * sc_row..sc_off + (r0 + rc) * sc_row]);
                sub.resize(q4_g32_total_bytes(rc, cols), 0);
                let loc = sb.push_q4_soa_bytes(&sub, rc, cols);
                chunks.push(DraftLmChunk {
                    slab_idx,
                    row_start: r0 as u32,
                    mat: DMat::Q4(MatSlice {
                        qs_word_off: loc.qs_word_off,
                        hi1_word_off: 0,
                        sc_word_off: loc.sc_word_off,
                        rows: loc.rows,
                        cols: loc.cols,
                        kind: MatKind::Q4G32,
                        had_log2: 0,
                        ..Default::default()
                    }),
                });
                r0 += rc;
            }
        }
        DFlashGpuQuant::Q8G32 => {
            let (bytes, rows, cols) =
                loader.quantize_matrix_q8_g32(DFlashTensor::DraftLmHead, num_threads)?;
            let qs_row = cols;
            let sc_row = (cols / 32) * 2;
            let sc_off = q8_g32_scales_offset(rows, cols);
            let row_bytes = qs_row + sc_row;
            let max_rows = ((max_slab_bytes.saturating_sub(align_slack) / row_bytes.max(1)) & !15)
                .max(16);
            let mut r0 = 0usize;
            while r0 < rows {
                let rc = max_rows.min(rows - r0);
                let need = mat_packed_bytes(quant, rc, cols);
                let projected =
                    align_up((sb.data.len() + need + align_slack) as u64, 256) as usize;
                if !sb.data.is_empty() && projected > max_slab_bytes {
                    let finished = std::mem::take(sb);
                    slabs.push(finished.upload(vk)?);
                }
                let slab_idx = slabs.len();
                let mut sub = Vec::with_capacity(q8_g32_total_bytes(rc, cols));
                sub.extend_from_slice(&bytes[r0 * qs_row..(r0 + rc) * qs_row]);
                let sub_sc_off = q8_g32_scales_offset(rc, cols);
                sub.resize(sub_sc_off, 0);
                sub.extend_from_slice(&bytes[sc_off + r0 * sc_row..sc_off + (r0 + rc) * sc_row]);
                sub.resize(q8_g32_total_bytes(rc, cols), 0);
                let loc = sb.push_q8_soa_bytes(&sub, rc, cols);
                chunks.push(DraftLmChunk {
                    slab_idx,
                    row_start: r0 as u32,
                    mat: DMat::Q8(loc),
                });
                r0 += rc;
            }
        }
    }
    Ok(chunks)
}

impl DFlashVulkanDrafter {
    pub const RECOMMENDED_QUANT: DFlashGpuQuant = DFlashGpuQuant::Q4G32;

    pub fn load_for_target(
        dir: impl AsRef<Path>,
        target_model: Arc<Qwen35VulkanModel>,
        quant: DFlashGpuQuant,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let loader = DFlashLoader::open(dir)?;
        loader.cfg().validate_against_target(&target_model.cfg)?;
        Self::from_loader(
            &loader,
            DFlashTargetGpu::from_qwen35(target_model),
            quant,
            max_ctx,
            num_threads,
        )
    }

    pub fn load_for_qwen4_moe(
        dir: impl AsRef<Path>,
        target_model: Arc<Qwen4MoeVulkanModel>,
        quant: DFlashGpuQuant,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let loader = DFlashLoader::open(dir)?;
        loader.cfg().validate_against_qwen4_moe(&target_model.cfg)?;
        Self::from_loader(
            &loader,
            DFlashTargetGpu::from_qwen4_moe(target_model),
            quant,
            max_ctx,
            num_threads,
        )
    }

    pub fn load_for_qwen4_weight_source(
        dir: impl AsRef<Path>,
        vk: Arc<VkContext>,
        weights: WeightSource,
        quant: DFlashGpuQuant,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let loader = DFlashLoader::open(dir)?;
        let q4_cfg = weights.load_qwen4_moe_config()?;
        loader.cfg().validate_against_qwen4_moe(&q4_cfg)?;
        let target = if loader.has_draft_lm_head() {
            DFlashTargetGpu::from_weight_source_embed_only(vk, weights)
        } else {
            DFlashTargetGpu::from_weight_source(vk, weights, q4_cfg.tie_word_embeddings)?
        };
        Self::from_loader(&loader, target, quant, max_ctx, num_threads)
    }

    pub fn from_loader(
        loader: &DFlashLoader,
        target: DFlashTargetGpu,
        quant: DFlashGpuQuant,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let cfg = loader.cfg().clone();
        if cfg.head_dim != 64 && cfg.head_dim != 128 && cfg.head_dim != 256 {
            return Err(format!(
                "DFlashVulkanDrafter unsupported head_dim={} (expected 64, 128, or 256)",
                cfg.head_dim
            ));
        }
        if !cfg.hidden_size.is_multiple_of(32)
            || !cfg.intermediate_size.is_multiple_of(32)
            || !cfg.aux_dim().is_multiple_of(32)
        {
            return Err(format!(
                "DFlashVulkanDrafter requires hidden_size({}), intermediate_size({}), aux_dim({}) multiples of 32",
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.aux_dim()
            ));
        }
        if cfg.block_size < 2 || cfg.block_size > 32 {
            return Err(format!(
                "DFlashVulkanDrafter unsupported block_size={} (expected 2..=32)",
                cfg.block_size
            ));
        }
        if let Some(sel) = cfg.selector {
            if sel.rank == 0 || !sel.rank.is_multiple_of(32) {
                return Err(format!(
                    "DFlashVulkanDrafter unsupported selector rank={} (expected positive multiple of 32)",
                    sel.rank
                ));
            }
            if sel.top_k == 0 || sel.top_k > 16 {
                return Err(format!(
                    "DFlashVulkanDrafter unsupported selector top_k={} (expected 1..=16)",
                    sel.top_k
                ));
            }
        }
        if !loader.has_draft_lm_head() && target.lm_chunks().is_empty() {
            return Err("DFlashVulkanDrafter requires either draft lm_head or target lm_chunks".into());
        }

        let vk = Arc::clone(target.vk());
        let pipes = DFlashPipelines::create(&vk)?;
        let max_slab_bytes = (vk.max_storage_buffer_range as usize).min(112 * 1024 * 1024);
        let align_slack = DATA_ALIGN as usize;
        let n_thr = num_threads.max(1);

        let hs = cfg.hidden_size;
        let aux_dim = cfg.aux_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let b = cfg.block_size;
        let n_pred = cfg.max_draft_tokens();
        let conv_rows = cfg.conv_proj_rows();
        let top_k = cfg.selector.map_or(1, |s| s.top_k);
        let sel_rank = cfg.selector.map_or(0, |s| s.rank);

        let mut slabs: Vec<VkBuf> = Vec::new();
        let mut sb = SlabBuilder::new();
        let flush_if_needed =
            |slabs: &mut Vec<VkBuf>, sb: &mut SlabBuilder, needed: usize| -> Result<usize, String> {
                let projected =
                    align_up((sb.data.len() + needed + align_slack) as u64, 256) as usize;
                if !sb.data.is_empty() && projected > max_slab_bytes {
                    let finished = std::mem::take(sb);
                    slabs.push(finished.upload(&vk)?);
                }
                Ok(slabs.len())
            };

        let fc_need = mat_packed_bytes(quant, hs, aux_dim) + 2 * f32_packed_bytes(hs);
        let fc_slab_idx = flush_if_needed(&mut slabs, &mut sb, fc_need)?;
        let fc_mat = push_dflash_mat(&mut sb, loader, DFlashTensor::Fc, quant, n_thr)?;
        let hidden_norm_f32 = sb.push_f32_slice(&loader.read_vector_f32(DFlashTensor::HiddenNorm)?);
        let final_norm_f32 = sb.push_f32_slice(&loader.read_vector_f32(DFlashTensor::Norm)?);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let conv_extra = if cfg.conv.is_some() {
                f32_packed_bytes(4 * hs) + mat_packed_bytes(quant, conv_rows, hs)
            } else {
                0
            };
            let attn_need = f32_packed_bytes(hs)
                + 2 * f32_packed_bytes(cfg.head_dim)
                + mat_packed_bytes(quant, q_dim, hs)
                + 2 * mat_packed_bytes(quant, kv_dim, hs)
                + mat_packed_bytes(quant, hs, q_dim)
                + conv_extra;
            let attn_slab_idx = flush_if_needed(&mut slabs, &mut sb, attn_need)?;
            let input_ln_f32 =
                sb.push_f32_slice(&loader.read_vector_f32(DFlashTensor::LayerInputNorm(l))?);
            let q_norm_f32 =
                sb.push_f32_slice(&loader.read_vector_f32(DFlashTensor::LayerQNorm(l))?);
            let k_norm_f32 =
                sb.push_f32_slice(&loader.read_vector_f32(DFlashTensor::LayerKNorm(l))?);
            let attn_conv = if cfg.conv.is_some() {
                let base_kernel_f32 = sb
                    .push_f32_slice(&loader.read_vector_f32(DFlashTensor::LayerAttnConvBase(l))?);
                let kernel_proj = push_dflash_mat(
                    &mut sb,
                    loader,
                    DFlashTensor::LayerAttnConvProj(l),
                    quant,
                    n_thr,
                )?;
                Some(DFlashConvGpu {
                    slab_idx: attn_slab_idx,
                    base_kernel_f32,
                    kernel_proj,
                })
            } else {
                None
            };
            let q_proj =
                push_dflash_mat(&mut sb, loader, DFlashTensor::LayerQProj(l), quant, n_thr)?;
            let k_proj =
                push_dflash_mat(&mut sb, loader, DFlashTensor::LayerKProj(l), quant, n_thr)?;
            let v_proj =
                push_dflash_mat(&mut sb, loader, DFlashTensor::LayerVProj(l), quant, n_thr)?;
            let o_proj =
                push_dflash_mat(&mut sb, loader, DFlashTensor::LayerOProj(l), quant, n_thr)?;

            let gu_need = f32_packed_bytes(hs) + 2 * mat_packed_bytes(quant, inter, hs) + conv_extra;
            let mlp_gu_slab_idx = flush_if_needed(&mut slabs, &mut sb, gu_need)?;
            let post_attn_ln_f32 =
                sb.push_f32_slice(&loader.read_vector_f32(DFlashTensor::LayerPostAttnNorm(l))?);
            let mlp_conv = if cfg.conv.is_some() {
                let base_kernel_f32 = sb
                    .push_f32_slice(&loader.read_vector_f32(DFlashTensor::LayerMlpConvBase(l))?);
                let kernel_proj = push_dflash_mat(
                    &mut sb,
                    loader,
                    DFlashTensor::LayerMlpConvProj(l),
                    quant,
                    n_thr,
                )?;
                Some(DFlashConvGpu {
                    slab_idx: mlp_gu_slab_idx,
                    base_kernel_f32,
                    kernel_proj,
                })
            } else {
                None
            };
            let gate_proj =
                push_dflash_mat(&mut sb, loader, DFlashTensor::LayerGateProj(l), quant, n_thr)?;
            let up_proj =
                push_dflash_mat(&mut sb, loader, DFlashTensor::LayerUpProj(l), quant, n_thr)?;

            let down_need = mat_packed_bytes(quant, hs, inter);
            let mlp_down_slab_idx = flush_if_needed(&mut slabs, &mut sb, down_need)?;
            let down_proj =
                push_dflash_mat(&mut sb, loader, DFlashTensor::LayerDownProj(l), quant, n_thr)?;

            layers.push(DFlashLayerGpu {
                attn_slab_idx,
                mlp_gu_slab_idx,
                mlp_down_slab_idx,
                input_ln_f32,
                post_attn_ln_f32,
                q_norm_f32,
                k_norm_f32,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                attn_conv,
                mlp_conv,
            });
        }

        let selector = if cfg.selector.is_some() {
            let hp_need = mat_packed_bytes(quant, sel_rank, hs);
            let hp_slab_idx = flush_if_needed(&mut slabs, &mut sb, hp_need)?;
            let hidden_proj =
                push_dflash_mat(&mut sb, loader, DFlashTensor::SelectorHiddenProj, quant, n_thr)?;
            let (pred_bytes, pred_r, pred_c) =
                loader.quantize_matrix_q8_g32(DFlashTensor::SelectorPredCodebook, n_thr)?;
            let (succ_bytes, succ_r, succ_c) =
                loader.quantize_matrix_q8_g32(DFlashTensor::SelectorSuccCodebook, n_thr)?;
            Some(DFlashSelectorHost {
                hp_slab_idx,
                hidden_proj,
                pred_table: Q8HostTable::from_quantized(pred_bytes, pred_r, pred_c),
                succ_table: Q8HostTable::from_quantized(succ_bytes, succ_r, succ_c),
            })
        } else {
            None
        };

        let draft_lm_head = if loader.has_draft_lm_head() {
            Some(push_draft_lm_head_chunks(
                &vk,
                &mut slabs,
                &mut sb,
                loader,
                quant,
                n_thr,
                max_slab_bytes,
            )?)
        } else {
            None
        };

        if !sb.data.is_empty() {
            slabs.push(sb.upload(&vk)?);
        }

        for (i, s) in slabs.iter().enumerate() {
            if s.size > max_slab_bytes {
                return Err(format!(
                    "DFlash weight slab {i} size {} exceeds {} limit",
                    s.size, max_slab_bytes
                ));
            }
        }

        let draft_to_target = loader.draft_to_target().map(|s| s.to_vec());
        let d2t_buf = if draft_lm_head.is_none()
            && let Some(d2t) = draft_to_target.as_ref()
        {
            let mut raw = Vec::with_capacity(d2t.len() * 4);
            for &id in d2t {
                raw.extend_from_slice(&id.to_le_bytes());
            }
            Some(vk.upload_device_buffer(&raw)?)
        } else {
            None
        };

        let mut mask_row = vec![0.0f32; hs];
        target.lookup_embed(cfg.mask_token_id, &mut mask_row)?;
        let mask_rows = n_pred.max(1);
        let mut mask_blob = Vec::with_capacity(mask_rows * hs * 4);
        for _ in 0..mask_rows {
            for &x in &mask_row {
                mask_blob.extend_from_slice(&x.to_le_bytes());
            }
        }
        let mask_dev_buf = vk.upload_device_buffer(&mask_blob)?;

        let ctx_ring_cap = match cfg.sliding_window {
            Some(w) if max_ctx > w + RING_KV_SLACK && max_ctx > RING_KV_MIN_CTX => {
                w + RING_KV_SLACK
            }
            _ => 0,
        };
        let kv_cap = if ctx_ring_cap > 0 {
            ctx_ring_cap + b
        } else {
            max_ctx + b
        };
        let kv_q8_words = kv_cap * (kv_dim / 4);
        let kv_sc_words = kv_cap * (kv_dim / 64);
        let kv_k_q8 = 0u32;
        let kv_k_sc = kv_q8_words as u32;
        let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
        let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
        let kv_bytes = 2 * (kv_q8_words + kv_sc_words) * 4;
        if kv_bytes > vk.max_storage_buffer_range as usize {
            return Err(format!(
                "DFlash KV buffer size {kv_bytes} exceeds maxStorageBufferRange {}",
                vk.max_storage_buffer_range
            ));
        }

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let bmax = MAX_AUX_CHUNK.max(b);
        let mut cur = 0u32;
        let off_h = cur;
        cur = align16(cur + (b * hs) as u32);
        let off_norm = cur;
        cur = align16(cur + (b * hs) as u32);
        let off_conv_d = cur;
        if conv_rows > 0 {
            cur = align16(cur + (b * conv_rows) as u32);
        }
        let off_conv_x = cur;
        if conv_rows > 0 {
            cur = align16(cur + (b * hs) as u32);
        }
        let off_q = cur;
        cur = align16(cur + (b * q_dim) as u32);
        let off_q_rot = cur;
        cur = align16(cur + (b * q_dim) as u32);
        let off_k = cur;
        cur = align16(cur + (b * kv_dim) as u32);
        let off_v = cur;
        cur = align16(cur + (b * kv_dim) as u32);
        let off_attn = cur;
        cur = align16(cur + (b * q_dim) as u32);
        let off_o = cur;
        cur = align16(cur + (b * hs) as u32);
        let off_mlp_gate = cur;
        cur = align16(cur + (b * inter) as u32);
        let off_mlp_up = cur;
        cur = align16(cur + (b * inter) as u32);
        let off_mlp_act = cur;
        cur = align16(cur + (b * inter) as u32);
        let max_rot_cols = hs.max(inter).max(q_dim).max(aux_dim);
        let off_rot = cur;
        cur = align16(cur + (bmax * max_rot_cols) as u32);
        let off_ctx_raw = cur;
        cur = align16(cur + (bmax * hs) as u32);
        let off_ctx = cur;
        cur = align16(cur + (bmax * hs) as u32);
        let ctx_kv_layer_stride = align16((bmax * kv_dim) as u32);
        let off_ctx_k = cur;
        cur = align16(cur + (cfg.num_hidden_layers as u32) * ctx_kv_layer_stride);
        let off_ctx_v = cur;
        cur = align16(cur + (cfg.num_hidden_layers as u32) * ctx_kv_layer_stride);
        let s1_blk_words = 2u32 + 2u32 * (top_k as u32);
        let off_topk_s1 = cur;
        cur = align16(cur + (n_pred as u32) * TOPK_BLOCKS * s1_blk_words);

        let act_buf = vk.alloc_buffer(cur as usize * 4, false)?;
        let max_q_cols = aux_dim.max(hs).max(inter).max(q_dim);
        let batch_q = vk.alloc_buffer(bmax * max_q_cols, false)?;
        let batch_m = vk.alloc_buffer(bmax * (max_q_cols / 32) * 8, false)?;

        let logits_cols = if draft_lm_head.is_some() {
            cfg.draft_vocab_size
        } else {
            cfg.vocab_size
        };
        let base_logits_bytes = n_pred * logits_cols * 4;
        if base_logits_bytes > vk.max_storage_buffer_range as usize {
            return Err(format!(
                "DFlash base_logits size {base_logits_bytes} exceeds maxStorageBufferRange {}",
                vk.max_storage_buffer_range
            ));
        }
        let base_logits_buf = vk.alloc_buffer(base_logits_bytes, false)?;

        let mut io_cur = 0u32;
        let io_anchor_f32 = io_cur;
        io_cur = align16(io_cur + hs as u32);
        let io_top_ids_u32 = io_cur;
        io_cur = align16(io_cur + (n_pred * top_k) as u32);
        let io_top_vals_f32 = io_cur;
        io_cur = align16(io_cur + (n_pred * top_k) as u32);
        let io_top_mass_f32 = io_cur;
        io_cur = align16(io_cur + n_pred as u32);
        let io_sel_hp_f32 = io_cur;
        if sel_rank > 0 {
            io_cur = align16(io_cur + (n_pred * sel_rank) as u32);
        }
        let io_buf = vk.alloc_buffer(io_cur as usize * 4, true)?;

        let cost = loader.cost();
        let aux_row_bytes = aux_dim * 4;
        let aux_gather_cap = (5 * 1024 * 1024 / aux_row_bytes.max(1)).clamp(MAX_AUX_CHUNK, 128);
        let context_window = cfg.sliding_window;

        Ok(Self {
            cfg,
            quant,
            cost,
            max_ctx,
            context_window,
            target,
            pipes: Some(pipes),
            slabs,
            fc_slab_idx,
            fc_mat,
            hidden_norm_f32,
            final_norm_f32,
            layers,
            draft_lm_head,
            draft_to_target,
            d2t_buf,
            selector,
            mask_dev_buf,
            ctx_kv_bufs: Vec::new(),
            ctx_ring_cap,
            kv_cap,
            kv_q8_words,
            kv_sc_words,
            kv_k_q8,
            kv_k_sc,
            kv_v_q8,
            kv_v_sc,
            ctx_len: 0,
            pending_dev_aux: None,
            aux_gather_buf: None,
            aux_gather_cap,
            aux_gather_start_pos: 0,
            aux_gather_count: 0,
            act_buf,
            batch_q,
            batch_m,
            base_logits_buf,
            io_buf,
            aux_upload_buf: None,
            off_h,
            off_norm,
            off_conv_d,
            off_conv_x,
            off_q,
            off_q_rot,
            off_k,
            off_v,
            off_attn,
            off_o,
            off_mlp_gate,
            off_mlp_up,
            off_mlp_act,
            off_rot,
            off_ctx_raw,
            off_ctx,
            off_ctx_k,
            off_ctx_v,
            ctx_kv_layer_stride,
            off_topk_s1,
            io_anchor_f32,
            io_top_ids_u32,
            io_top_vals_f32,
            io_top_mass_f32,
            io_sel_hp_f32,
            anchor_emb_tmp: vec![0.0f32; hs],
            sel_pred_row: vec![0.0f32; sel_rank],
            sel_q_row: vec![0.0f32; sel_rank],
            sel_hp_tmp: vec![0.0f32; n_pred * sel_rank],
            top_ids_tmp: vec![0u32; n_pred * top_k],
            top_vals_tmp: vec![0.0f32; n_pred * top_k],
            top_mass_tmp: vec![0.0f32; n_pred],
        })
    }

    pub fn device_weight_bytes(&self) -> usize {
        self.slabs.iter().map(|s| s.size).sum::<usize>()
            + self.mask_dev_buf.size
            + self.d2t_buf.as_ref().map_or(0, |b| b.size)
    }

    pub fn host_selector_bytes(&self) -> usize {
        self.selector.as_ref().map_or(0, |s| {
            s.pred_table.byte_len() + s.succ_table.byte_len()
        })
    }

    pub fn max_slab_bytes(&self) -> usize {
        self.slabs.iter().map(|s| s.size).max().unwrap_or(0)
    }

    pub fn kv_bytes_for_ctx(&self, ctx: usize) -> usize {
        let cap = match self.cfg.sliding_window {
            Some(w) if ctx > w + RING_KV_SLACK && ctx > RING_KV_MIN_CTX => {
                w + RING_KV_SLACK + self.cfg.block_size
            }
            _ => ctx + self.cfg.block_size,
        };
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let q8_w = cap * (kv_dim / 4);
        let sc_w = cap * (kv_dim / 64);
        self.cfg.num_hidden_layers * 2 * (q8_w + sc_w) * 4
    }

    pub fn kv_allocated_bytes(&self) -> usize {
        self.ctx_kv_bufs.iter().map(|b| b.size).sum()
    }

    #[inline]
    pub fn ctx_ring_cap(&self) -> usize {
        self.ctx_ring_cap
    }

    #[inline]
    pub fn ctx_len(&self) -> usize {
        if let Some(p) = self.pending_dev_aux {
            p.start_pos + p.count
        } else if self.aux_gather_count > 0 {
            self.aux_gather_start_pos + self.aux_gather_count
        } else {
            self.ctx_len
        }
    }

    #[inline]
    pub fn gathered_aux_rows(&self) -> usize {
        self.aux_gather_count
    }

    pub fn set_context_window(&mut self, window: Option<usize>) {
        self.context_window = window;
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.pending_dev_aux = None;
        self.aux_gather_start_pos = 0;
        self.aux_gather_count = 0;
    }

    pub fn rollback(&mut self, pos: usize) {
        if let Some(mut p) = self.pending_dev_aux.take()
            && pos > p.start_pos
        {
            if pos < p.start_pos + p.count {
                p.count = pos - p.start_pos;
            }
            self.pending_dev_aux = Some(p);
            return;
        }
        if self.aux_gather_count > 0 {
            if pos <= self.aux_gather_start_pos {
                self.aux_gather_count = 0;
            } else if pos < self.aux_gather_start_pos + self.aux_gather_count {
                self.aux_gather_count = pos - self.aux_gather_start_pos;
                return;
            } else {
                return;
            }
        }
        if pos < self.ctx_len {
            self.ctx_len = pos;
        }
    }

    #[inline]
    fn map_draft_id(&self, draft_id: u32) -> u32 {
        match &self.draft_to_target {
            Some(map) => map[draft_id as usize],
            None => draft_id,
        }
    }

    fn ensure_ctx_kv_allocated(&mut self) -> Result<(), String> {
        if !self.ctx_kv_bufs.is_empty() {
            return Ok(());
        }
        let vk = self.target.vk();
        let kv_bytes = 2 * (self.kv_q8_words + self.kv_sc_words) * 4;
        for _ in 0..self.cfg.num_hidden_layers {
            self.ctx_kv_bufs.push(vk.alloc_buffer(kv_bytes.max(256), false)?);
        }
        Ok(())
    }

    pub fn defer_device_aux(
        &mut self,
        start_pos: usize,
        count: usize,
        view: AuxHiddenDeviceView,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if self.pending_dev_aux.is_some() {
            self.stash_pending_aux()?;
        }
        let aux_dim = self.cfg.aux_dim();
        if view.dtype != AuxHiddenDtype::F32 {
            return Err(format!(
                "DFlashVulkanDrafter expects F32 aux buffer, got {:?}",
                view.dtype
            ));
        }
        if view.row_stride_bytes != aux_dim * 4 {
            return Err(format!(
                "DFlashVulkanDrafter aux row_stride {} != expected {}",
                view.row_stride_bytes,
                aux_dim * 4
            ));
        }
        if count > view.rows || count > MAX_AUX_CHUNK {
            return Err(format!(
                "DFlashVulkanDrafter defer count {count} exceeds view.rows={} or max={MAX_AUX_CHUNK}",
                view.rows
            ));
        }
        if start_pos + count > self.max_ctx {
            return Err(format!(
                "DFlashVulkanDrafter context overflow: {} + {} > max_ctx={}",
                start_pos, count, self.max_ctx
            ));
        }
        let buf_size = (view.byte_offset as usize)
            .saturating_add(view.rows.saturating_mul(view.row_stride_bytes));
        self.pending_dev_aux = Some(PendingDevAux {
            start_pos,
            count,
            handle: view.handle,
            byte_offset: view.byte_offset,
            buf_size,
        });
        Ok(())
    }

    pub fn stash_pending_aux(&mut self) -> Result<(), String> {
        let Some(p) = self.pending_dev_aux.take() else {
            return Ok(());
        };
        if p.count == 0 {
            return Ok(());
        }
        let contiguous = self.aux_gather_count == 0
            || self.aux_gather_start_pos + self.aux_gather_count == p.start_pos;
        if !contiguous || self.aux_gather_count + p.count > self.aux_gather_cap {
            self.flush_gathered_aux()?;
        }
        let row_bytes = self.cfg.aux_dim() * 4;
        let vk = Arc::clone(self.target.vk());
        if self.aux_gather_buf.is_none() {
            self.aux_gather_buf = Some(vk.alloc_buffer(self.aux_gather_cap * row_bytes, false)?);
        }
        if self.aux_gather_count == 0 {
            self.aux_gather_start_pos = p.start_pos;
        }
        let dst_off = self.aux_gather_count * row_bytes;
        let copy_bytes = p.count * row_bytes;
        let aux_ref = VkBuf {
            buffer: p.handle,
            memory: 0,
            size: p.buf_size,
            mapped: ptr::null_mut(),
        };
        let gather_buf = self.aux_gather_buf.as_ref().unwrap();
        vk.begin_batch()?;
        vk.cmd_copy(&aux_ref, p.byte_offset as usize, gather_buf, dst_off, copy_bytes);
        vk.submit_and_wait()?;
        self.aux_gather_count += p.count;
        Ok(())
    }

    pub fn flush_gathered_aux(&mut self) -> Result<(), String> {
        if self.aux_gather_count == 0 {
            return Ok(());
        }
        let start_pos = self.aux_gather_start_pos;
        let count = self.aux_gather_count;
        self.aux_gather_count = 0;
        let Some(gather_buf) = self.aux_gather_buf.as_ref() else {
            return Ok(());
        };
        let g_handle = gather_buf.buffer;
        let g_size = gather_buf.size;
        if start_pos + count > self.max_ctx {
            return Err(format!(
                "DFlashVulkanDrafter gathered context overflow: {} + {} > max_ctx={}",
                start_pos, count, self.max_ctx
            ));
        }
        self.ensure_ctx_kv_allocated()?;
        let row_bytes = self.cfg.aux_dim() * 4;
        let vk = Arc::clone(self.target.vk());
        let mut off = 0usize;
        while off < count {
            let chunk = (count - off).min(MAX_AUX_CHUNK);
            let chunk_byte_off = (off * row_bytes) as u64;
            vk.begin_batch()?;
            self.record_ingest_device_cmds(start_pos + off, chunk, g_handle, chunk_byte_off, g_size)?;
            vk.submit_and_wait()?;
            off += chunk;
        }
        self.ctx_len = start_pos + count;
        Ok(())
    }

    pub fn flush_pending_aux(&mut self) -> Result<(), String> {
        if self.aux_gather_count > 0 {
            self.flush_gathered_aux()?;
        }
        let Some(p) = self.pending_dev_aux.take() else {
            return Ok(());
        };
        self.ingest_aux_device_with_size(p.start_pos, p.count, p.handle, p.byte_offset, p.buf_size)
    }

    pub fn ingest_aux_device(
        &mut self,
        start_pos: usize,
        count: usize,
        handle: u64,
        byte_offset: u64,
    ) -> Result<(), String> {
        let buf_size = (byte_offset as usize)
            .saturating_add(count.saturating_mul(self.cfg.aux_dim() * 4));
        self.ingest_aux_device_with_size(start_pos, count, handle, byte_offset, buf_size)
    }

    fn ingest_aux_device_with_size(
        &mut self,
        start_pos: usize,
        count: usize,
        handle: u64,
        byte_offset: u64,
        buf_size: usize,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if self.aux_gather_count > 0 || self.pending_dev_aux.is_some() {
            self.flush_pending_aux()?;
        }
        if start_pos + count > self.max_ctx {
            return Err(format!(
                "DFlashVulkanDrafter context overflow: {} + {} > max_ctx={}",
                start_pos, count, self.max_ctx
            ));
        }
        self.ensure_ctx_kv_allocated()?;
        let aux_dim = self.cfg.aux_dim();
        let vk = Arc::clone(self.target.vk());
        let mut off = 0usize;
        while off < count {
            let chunk = (count - off).min(MAX_AUX_CHUNK);
            let chunk_byte_off = byte_offset + (off * aux_dim * 4) as u64;
            vk.begin_batch()?;
            self.record_ingest_device_cmds(start_pos + off, chunk, handle, chunk_byte_off, buf_size)?;
            vk.submit_and_wait()?;
            off += chunk;
        }
        self.ctx_len = start_pos + count;
        Ok(())
    }

    pub fn ingest_aux_host(
        &mut self,
        start_pos: usize,
        count: usize,
        aux_f32: &[f32],
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if self.aux_gather_count > 0 || self.pending_dev_aux.is_some() {
            self.flush_pending_aux()?;
        }
        let aux_dim = self.cfg.aux_dim();
        if aux_f32.len() < count * aux_dim {
            return Err(format!(
                "DFlashVulkanDrafter host aux len {} < {} * {aux_dim}",
                aux_f32.len(),
                count
            ));
        }
        if start_pos + count > self.max_ctx {
            return Err(format!(
                "DFlashVulkanDrafter context overflow: {} + {} > max_ctx={}",
                start_pos, count, self.max_ctx
            ));
        }
        self.ensure_ctx_kv_allocated()?;
        let vk = Arc::clone(self.target.vk());
        let need_bytes = MAX_AUX_CHUNK * aux_dim * 4;
        if self.aux_upload_buf.is_none() {
            self.aux_upload_buf = Some(vk.alloc_buffer(need_bytes, true)?);
        }
        let up_buf = self.aux_upload_buf.as_ref().unwrap();
        let up_handle = up_buf.buffer;
        let up_size = up_buf.size;
        let up_mapped = up_buf.mapped;
        let mut off = 0usize;
        while off < count {
            let chunk = (count - off).min(MAX_AUX_CHUNK);
            let n_bytes = chunk * aux_dim * 4;
            // SAFETY: up_mapped is a valid host-visible staging buffer of at least MAX_AUX_CHUNK * aux_dim * 4 bytes.
            unsafe {
                ptr::copy_nonoverlapping(
                    aux_f32[off * aux_dim..].as_ptr() as *const u8,
                    up_mapped,
                    n_bytes,
                );
            }
            vk.begin_batch()?;
            self.record_ingest_device_cmds(start_pos + off, chunk, up_handle, 0, up_size)?;
            vk.submit_and_wait()?;
            off += chunk;
        }
        self.ctx_len = start_pos + count;
        Ok(())
    }

    #[inline]
    fn can_verify_q4(batch: u32, cols: u32) -> bool {
        batch <= 16 && (batch as usize) * (cols as usize) <= VERIFY_Q8_MAX_ELEMS
    }

    fn dispatch_mat(
        vk: &VkContext,
        pipes: &DFlashPipelines,
        slab: &VkBuf,
        mat: DMat,
        x_buf: &VkBuf,
        batch_q: &VkBuf,
        batch_m: &VkBuf,
        y_buf: &VkBuf,
        x_f32_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
        pre_quantized: bool,
    ) -> Result<(), String> {
        match mat {
            DMat::Q4(ms) => {
                if !pre_quantized && Self::can_verify_q4(batch, ms.cols) {
                    vk.dispatch_mat_verify(
                        slab,
                        &ms,
                        None,
                        x_buf,
                        y_buf,
                        x_f32_off / 4,
                        y_f32_off,
                        batch,
                        y_row_stride,
                        1.0,
                        0,
                        0,
                    )
                } else {
                    debug_assert!(pre_quantized);
                    vk.dispatch_mat_gemm(
                        slab,
                        &ms,
                        None,
                        x_buf,
                        batch_q,
                        batch_m,
                        y_buf,
                        x_f32_off,
                        y_f32_off,
                        batch,
                        y_row_stride,
                    )
                }
            }
            DMat::Q8(loc) => vk.dispatch(
                &pipes.q8_gemm,
                &[slab, x_buf, y_buf],
                &MtpQ8GemmPush {
                    rows: loc.rows,
                    cols: loc.cols,
                    qs_word_off: loc.qs_word_off,
                    sc_word_off: loc.sc_word_off,
                    x_vec4_off: x_f32_off / 4,
                    y_f32_off,
                    batch,
                    y_row_stride,
                },
                loc.rows.div_ceil(2),
                batch.div_ceil(4),
                1,
            ),
        }
    }

    fn prepare_q4_if_needed(
        &self,
        mat: DMat,
        x_buf: &VkBuf,
        x_f32_off: u32,
        batch: u32,
    ) -> Result<bool, String> {
        if let DMat::Q4(ms) = mat
            && !Self::can_verify_q4(batch, ms.cols)
        {
            self.target.vk().prepare_batch_input(
                x_buf,
                &self.batch_q,
                &self.batch_m,
                x_f32_off,
                self.off_rot,
                ms.cols,
                batch,
                0,
                &[&ms],
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    fn record_ingest_device_cmds(
        &self,
        start_pos: usize,
        count: usize,
        handle: u64,
        byte_offset: u64,
        buf_size: usize,
    ) -> Result<(), String> {
        debug_assert!(count > 0 && count <= MAX_AUX_CHUNK);
        debug_assert_eq!(byte_offset % 16, 0);
        let vk = self.target.vk();
        let pipes = self.pipes.as_ref().unwrap();
        let c = &self.cfg;
        let hs_u = c.hidden_size as u32;
        let kv_u = (c.num_key_value_heads * c.head_dim) as u32;
        let b_u = count as u32;
        let src_x_f32_off = (byte_offset / 4) as u32;
        debug_assert!(
            buf_size >= (byte_offset as usize).saturating_add(count * c.aux_dim() * 4),
            "DFlashVulkanDrafter borrowed aux buf_size={buf_size} smaller than required range"
        );

        let aux_ref = VkBuf {
            buffer: handle,
            memory: 0,
            size: buf_size,
            mapped: ptr::null_mut(),
        };

        let fc_slab = &self.slabs[self.fc_slab_idx];
        let fc_pre_q = self.prepare_q4_if_needed(self.fc_mat, &aux_ref, src_x_f32_off, b_u)?;
        Self::dispatch_mat(
            vk,
            pipes,
            fc_slab,
            self.fc_mat,
            &aux_ref,
            &self.batch_q,
            &self.batch_m,
            &self.act_buf,
            src_x_f32_off,
            self.off_ctx_raw,
            b_u,
            hs_u,
            fc_pre_q,
        )?;
        vk.barrier();

        vk.dispatch(
            &vk.p_rmsnorm,
            &[&self.act_buf, fc_slab, &self.act_buf],
            &RmsNormPush {
                group_size: hs_u,
                x_off: self.off_ctx_raw,
                w_off: self.hidden_norm_f32,
                y_off: self.off_ctx,
                eps: c.rms_norm_eps,
                w_broadcast: 1,
            },
            b_u,
            1,
            1,
        )?;
        vk.barrier();

        let kv_pre_q = if let Some(l0) = self.layers.first() {
            self.prepare_q4_if_needed(l0.k_proj, &self.act_buf, self.off_ctx, b_u)?
        } else {
            false
        };
        for (l, layer) in self.layers.iter().enumerate() {
            let attn_slab = &self.slabs[layer.attn_slab_idx];
            let k_off = self.off_ctx_k + (l as u32) * self.ctx_kv_layer_stride;
            let v_off = self.off_ctx_v + (l as u32) * self.ctx_kv_layer_stride;
            Self::dispatch_mat(
                vk,
                pipes,
                attn_slab,
                layer.k_proj,
                &self.act_buf,
                &self.batch_q,
                &self.batch_m,
                &self.act_buf,
                self.off_ctx,
                k_off,
                b_u,
                kv_u,
                kv_pre_q,
            )?;
            Self::dispatch_mat(
                vk,
                pipes,
                attn_slab,
                layer.v_proj,
                &self.act_buf,
                &self.batch_q,
                &self.batch_m,
                &self.act_buf,
                self.off_ctx,
                v_off,
                b_u,
                kv_u,
                kv_pre_q,
            )?;
        }
        vk.barrier();

        let n_kv_u = c.num_key_value_heads as u32;
        let hd_u = c.head_dim as u32;
        let norm_v_ring = (self.ctx_ring_cap as u32) << 1;
        for (l, layer) in self.layers.iter().enumerate() {
            let attn_slab = &self.slabs[layer.attn_slab_idx];
            let kvb = &self.ctx_kv_bufs[l];
            let k_off = self.off_ctx_k + (l as u32) * self.ctx_kv_layer_stride;
            let v_off = self.off_ctx_v + (l as u32) * self.ctx_kv_layer_stride;
            vk.dispatch(
                &vk.p_qknorm_rope_q8,
                &[&self.act_buf, attn_slab, &self.act_buf, kvb],
                &QkNormRopeQ8Push {
                    n_heads: 0,
                    n_kv: n_kv_u,
                    hd: hd_u,
                    rope_angles: hd_u / 2,
                    rope_pair_stride: hd_u / 2,
                    rope_denom: hd_u,
                    q_in_off: 0,
                    k_in_off: k_off,
                    v_in_off: v_off,
                    q_out_off: 0,
                    gate_out_off: u32::MAX,
                    q_norm_off: u32::MAX,
                    k_norm_off: layer.k_norm_f32,
                    kv_k_q8_off: self.kv_k_q8,
                    kv_k_sc_off: self.kv_k_sc,
                    kv_v_q8_off: self.kv_v_q8,
                    kv_v_sc_off: self.kv_v_sc,
                    kv_slot: start_pos as u32,
                    kv_stride: kv_u,
                    pos: start_pos as u32,
                    rope_theta: c.rope_theta,
                    eps: c.rms_norm_eps,
                    norm_v: norm_v_ring,
                    mrope_off: u32::MAX,
                },
                n_kv_u,
                b_u,
                1,
            )?;
        }
        vk.barrier();
        Ok(())
    }

    fn record_block_layers_cmds(
        &self,
        p_ctx: usize,
        run_b: usize,
        head_rows: usize,
        norm_all_rows: bool,
    ) -> Result<(), String> {
        let vk = self.target.vk();
        let pipes = self.pipes.as_ref().unwrap();
        let c = &self.cfg;
        let hs = c.hidden_size;
        let hs_u = hs as u32;
        let q_u = (c.num_attention_heads * c.head_dim) as u32;
        let kv_u = (c.num_key_value_heads * c.head_dim) as u32;
        let inter_u = c.intermediate_size as u32;
        let n_heads_u = c.num_attention_heads as u32;
        let n_kv_u = c.num_key_value_heads as u32;
        let hd_u = c.head_dim as u32;
        let b_u = run_b as u32;
        let eps = c.rms_norm_eps;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let conv_group = c.conv.map_or(0, |cv| cv.group_size as u32);
        let conv_rows_u = c.conv_proj_rows() as u32;
        let has_conv = c.conv.is_some();
        let win_u = self.context_window.unwrap_or(0) as u32;
        let block_causal_u = u32::from(c.block_causal);
        let blk_kv_slot = if self.ctx_ring_cap > 0 {
            self.ctx_ring_cap as u32
        } else {
            p_ctx as u32
        };

        vk.cmd_copy(
            &self.io_buf,
            self.io_anchor_f32 as usize * 4,
            &self.act_buf,
            self.off_h as usize * 4,
            hs * 4,
        );
        if run_b > 1 {
            vk.cmd_copy(
                &self.mask_dev_buf,
                0,
                &self.act_buf,
                (self.off_h as usize + hs) * 4,
                (run_b - 1) * hs * 4,
            );
        }
        vk.barrier_transfer();

        if !has_conv
            && let Some(l0) = self.layers.first()
        {
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &self.slabs[l0.attn_slab_idx], &self.act_buf],
                &RmsNormPush {
                    group_size: hs_u,
                    x_off: self.off_h,
                    w_off: l0.input_ln_f32,
                    y_off: self.off_norm,
                    eps,
                    w_broadcast: 1,
                },
                b_u,
                1,
                1,
            )?;
            vk.barrier();
        }

        let min_k_len: u32 = if c.block_causal {
            if win_u > 0 {
                ((p_ctx + 1) as u32).min(win_u)
            } else {
                (p_ctx + 1) as u32
            }
        } else {
            let q_end = p_ctx + run_b;
            let k_start_max = if win_u > 0 && q_end > win_u as usize {
                (q_end - win_u as usize).min(p_ctx)
            } else {
                0
            };
            (q_end - k_start_max) as u32
        };
        let g_ratio = c.num_attention_heads / c.num_key_value_heads;
        let gh = (g_ratio as u32).min(4);
        let n_hg = (g_ratio as u32).div_ceil(gh);
        let min_blocks = min_k_len.div_ceil(64);
        let attn_scratch = vk.attn_scratch_buf();
        let per_split_floats = run_b * c.num_attention_heads * (c.head_dim + 4);
        let max_s_scratch = ((attn_scratch.size / 4) / per_split_floats.max(1)).min(32) as u32;
        let max_split = vk.attn_cfg.max_split.clamp(1, 32).min(max_s_scratch);
        let n_splits = if min_k_len <= vk.attn_cfg.split_min || max_split <= 1 || min_blocks <= 1 {
            1u32
        } else {
            max_split.min(min_blocks)
        };

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let attn_slab = &self.slabs[layer.attn_slab_idx];
            let mlp_gu_slab = &self.slabs[layer.mlp_gu_slab_idx];
            let mlp_down_slab = &self.slabs[layer.mlp_down_slab_idx];
            let kvb = &self.ctx_kv_bufs[l_idx];

            if has_conv {
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, attn_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: hs_u,
                        x_off: self.off_h,
                        w_off: layer.input_ln_f32,
                        y_off: self.off_norm,
                        eps,
                        w_broadcast: 1,
                    },
                    b_u,
                    1,
                    1,
                )?;
                vk.barrier();
            }

            let attn_in_off = if let Some(conv) = &layer.attn_conv {
                let c_slab = &self.slabs[conv.slab_idx];
                let pre_q =
                    self.prepare_q4_if_needed(conv.kernel_proj, &self.act_buf, self.off_norm, b_u)?;
                Self::dispatch_mat(
                    vk,
                    pipes,
                    c_slab,
                    conv.kernel_proj,
                    &self.act_buf,
                    &self.batch_q,
                    &self.batch_m,
                    &self.act_buf,
                    self.off_norm,
                    self.off_conv_d,
                    b_u,
                    conv_rows_u,
                    pre_q,
                )?;
                vk.barrier();
                vk.dispatch(
                    &pipes.conv,
                    &[c_slab, &self.act_buf],
                    &DFlashConvPush {
                        hs: hs_u,
                        group_size: conv_group,
                        block_rows: b_u,
                        mode: 0,
                        in_off: self.off_norm,
                        d_off: self.off_conv_d,
                        out_off: self.off_conv_x,
                        base_off: conv.base_kernel_f32,
                    },
                    hs_u.div_ceil(64),
                    b_u,
                    1,
                )?;
                vk.barrier();
                self.off_conv_x
            } else {
                self.off_norm
            };

            let qkv_pre_q =
                self.prepare_q4_if_needed(layer.q_proj, &self.act_buf, attn_in_off, b_u)?;
            Self::dispatch_mat(
                vk,
                pipes,
                attn_slab,
                layer.q_proj,
                &self.act_buf,
                &self.batch_q,
                &self.batch_m,
                &self.act_buf,
                attn_in_off,
                self.off_q,
                b_u,
                q_u,
                qkv_pre_q,
            )?;
            Self::dispatch_mat(
                vk,
                pipes,
                attn_slab,
                layer.k_proj,
                &self.act_buf,
                &self.batch_q,
                &self.batch_m,
                &self.act_buf,
                attn_in_off,
                self.off_k,
                b_u,
                kv_u,
                qkv_pre_q,
            )?;
            Self::dispatch_mat(
                vk,
                pipes,
                attn_slab,
                layer.v_proj,
                &self.act_buf,
                &self.batch_q,
                &self.batch_m,
                &self.act_buf,
                attn_in_off,
                self.off_v,
                b_u,
                kv_u,
                qkv_pre_q,
            )?;
            vk.barrier();

            vk.dispatch(
                &vk.p_qknorm_rope_q8,
                &[&self.act_buf, attn_slab, &self.act_buf, kvb],
                &QkNormRopeQ8Push {
                    n_heads: n_heads_u,
                    n_kv: n_kv_u,
                    hd: hd_u,
                    rope_angles: hd_u / 2,
                    rope_pair_stride: hd_u / 2,
                    rope_denom: hd_u,
                    q_in_off: self.off_q,
                    k_in_off: self.off_k,
                    v_in_off: self.off_v,
                    q_out_off: self.off_q_rot,
                    gate_out_off: u32::MAX,
                    q_norm_off: layer.q_norm_f32,
                    k_norm_off: layer.k_norm_f32,
                    kv_k_q8_off: self.kv_k_q8,
                    kv_k_sc_off: self.kv_k_sc,
                    kv_v_q8_off: self.kv_v_q8,
                    kv_v_sc_off: self.kv_v_sc,
                    kv_slot: blk_kv_slot,
                    kv_stride: kv_u,
                    pos: p_ctx as u32,
                    rope_theta: c.rope_theta,
                    eps,
                    norm_v: 0,
                    mrope_off: u32::MAX,
                },
                n_heads_u + n_kv_u,
                b_u,
                1,
            )?;
            vk.barrier();

            vk.dispatch(
                &pipes.attn,
                &[&self.act_buf, kvb, kvb, &self.act_buf, attn_scratch],
                &DFlashAttnPush {
                    n_heads: n_heads_u,
                    n_kv: n_kv_u,
                    hd: hd_u,
                    kv_stride: kv_u,
                    p_ctx: p_ctx as u32,
                    run_b: b_u,
                    window: win_u,
                    block_causal: block_causal_u,
                    ctx_ring_cap: self.ctx_ring_cap as u32,
                    q_off: self.off_q_rot,
                    k_q8_off: self.kv_k_q8,
                    k_sc_off: self.kv_k_sc,
                    v_q8_off: self.kv_v_q8,
                    v_sc_off: self.kv_v_sc,
                    out_off: self.off_attn,
                    scale,
                    n_hg,
                    n_splits,
                    gh,
                },
                n_kv_u * n_hg,
                b_u,
                n_splits,
            )?;
            vk.barrier();
            if n_splits > 1 {
                vk.dispatch(
                    &vk.p_attn_q8_combine,
                    &[attn_scratch, &self.act_buf, &self.act_buf],
                    &AttnQ8CombinePush {
                        n_heads: n_heads_u,
                        hd: hd_u,
                        kv_cap: self.kv_cap as u32,
                        is_sliding: 0,
                        start_pos: 0,
                        seq_len: min_k_len,
                        gate_off: u32::MAX,
                        out_off: self.off_attn,
                        split_min: 0,
                        max_split: n_splits,
                        scratch_s_stride: n_splits,
                    },
                    n_heads_u,
                    b_u,
                    1,
                )?;
                vk.barrier();
            }

            let o_pre_q =
                self.prepare_q4_if_needed(layer.o_proj, &self.act_buf, self.off_attn, b_u)?;
            Self::dispatch_mat(
                vk,
                pipes,
                attn_slab,
                layer.o_proj,
                &self.act_buf,
                &self.batch_q,
                &self.batch_m,
                &self.act_buf,
                self.off_attn,
                self.off_o,
                b_u,
                hs_u,
                o_pre_q,
            )?;
            vk.barrier();

            if let Some(conv) = &layer.attn_conv {
                let c_slab = &self.slabs[conv.slab_idx];
                vk.dispatch(
                    &pipes.conv,
                    &[c_slab, &self.act_buf],
                    &DFlashConvPush {
                        hs: hs_u,
                        group_size: conv_group,
                        block_rows: b_u,
                        mode: 1,
                        in_off: self.off_o,
                        d_off: self.off_conv_d,
                        out_off: self.off_h,
                        base_off: conv.base_kernel_f32,
                    },
                    hs_u.div_ceil(64),
                    b_u,
                    1,
                )?;
                vk.barrier();
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, mlp_gu_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: hs_u,
                        x_off: self.off_h,
                        w_off: layer.post_attn_ln_f32,
                        y_off: self.off_norm,
                        eps,
                        w_broadcast: 1,
                    },
                    b_u,
                    1,
                    1,
                )?;
                vk.barrier();
            } else {
                vk.dispatch(
                    &vk.p_rmsnorm_fuse,
                    &[&self.act_buf, attn_slab, mlp_gu_slab],
                    &RmsNormFusePush {
                        group_size: hs_u,
                        x_off: self.off_o,
                        h_off: self.off_h,
                        y_off: self.off_norm,
                        w1_off: u32::MAX,
                        w2_off: layer.post_attn_ln_f32,
                        eps,
                        x_scale: 1.0,
                        h_scale: 1.0,
                    },
                    b_u,
                    1,
                    1,
                )?;
                vk.barrier();
            }

            let mlp_in_off = if let Some(conv) = &layer.mlp_conv {
                let c_slab = &self.slabs[conv.slab_idx];
                let pre_q =
                    self.prepare_q4_if_needed(conv.kernel_proj, &self.act_buf, self.off_norm, b_u)?;
                Self::dispatch_mat(
                    vk,
                    pipes,
                    c_slab,
                    conv.kernel_proj,
                    &self.act_buf,
                    &self.batch_q,
                    &self.batch_m,
                    &self.act_buf,
                    self.off_norm,
                    self.off_conv_d,
                    b_u,
                    conv_rows_u,
                    pre_q,
                )?;
                vk.barrier();
                vk.dispatch(
                    &pipes.conv,
                    &[c_slab, &self.act_buf],
                    &DFlashConvPush {
                        hs: hs_u,
                        group_size: conv_group,
                        block_rows: b_u,
                        mode: 0,
                        in_off: self.off_norm,
                        d_off: self.off_conv_d,
                        out_off: self.off_conv_x,
                        base_off: conv.base_kernel_f32,
                    },
                    hs_u.div_ceil(64),
                    b_u,
                    1,
                )?;
                vk.barrier();
                self.off_conv_x
            } else {
                self.off_norm
            };

            match (layer.gate_proj, layer.up_proj) {
                (DMat::Q4(gm), DMat::Q4(um)) if Self::can_verify_q4(b_u, gm.cols) => {
                    vk.dispatch_mat_verify_glu(
                        mlp_gu_slab,
                        &gm,
                        &um,
                        &self.act_buf,
                        &self.act_buf,
                        mlp_in_off / 4,
                        self.off_mlp_act,
                        self.off_mlp_up,
                        b_u,
                        inter_u,
                        0,
                    )?;
                    vk.barrier();
                }
                _ => {
                    let gu_pre_q =
                        self.prepare_q4_if_needed(layer.gate_proj, &self.act_buf, mlp_in_off, b_u)?;
                    Self::dispatch_mat(
                        vk,
                        pipes,
                        mlp_gu_slab,
                        layer.gate_proj,
                        &self.act_buf,
                        &self.batch_q,
                        &self.batch_m,
                        &self.act_buf,
                        mlp_in_off,
                        self.off_mlp_gate,
                        b_u,
                        inter_u,
                        gu_pre_q,
                    )?;
                    Self::dispatch_mat(
                        vk,
                        pipes,
                        mlp_gu_slab,
                        layer.up_proj,
                        &self.act_buf,
                        &self.batch_q,
                        &self.batch_m,
                        &self.act_buf,
                        mlp_in_off,
                        self.off_mlp_up,
                        b_u,
                        inter_u,
                        gu_pre_q,
                    )?;
                    vk.barrier();
                    let act_cnt = b_u * inter_u;
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&self.act_buf, &self.act_buf, &self.act_buf],
                        &ActMulPush {
                            count: act_cnt,
                            a_off: self.off_mlp_gate,
                            b_off: self.off_mlp_up,
                            d_off: self.off_mlp_act,
                            mode: 0,
                            alpha: 1.0,
                            b_stride: 0,
                        },
                        act_cnt.div_ceil(64),
                        1,
                        1,
                    )?;
                    vk.barrier();
                }
            }

            let d_pre_q =
                self.prepare_q4_if_needed(layer.down_proj, &self.act_buf, self.off_mlp_act, b_u)?;
            Self::dispatch_mat(
                vk,
                pipes,
                mlp_down_slab,
                layer.down_proj,
                &self.act_buf,
                &self.batch_q,
                &self.batch_m,
                &self.act_buf,
                self.off_mlp_act,
                self.off_o,
                b_u,
                hs_u,
                d_pre_q,
            )?;
            vk.barrier();

            if let Some(conv) = &layer.mlp_conv {
                let c_slab = &self.slabs[conv.slab_idx];
                vk.dispatch(
                    &pipes.conv,
                    &[c_slab, &self.act_buf],
                    &DFlashConvPush {
                        hs: hs_u,
                        group_size: conv_group,
                        block_rows: b_u,
                        mode: 1,
                        in_off: self.off_o,
                        d_off: self.off_conv_d,
                        out_off: self.off_h,
                        base_off: conv.base_kernel_f32,
                    },
                    hs_u.div_ceil(64),
                    b_u,
                    1,
                )?;
                vk.barrier();
            } else {
                let (next_w2_slab, next_w2_off) = if l_idx + 1 < self.layers.len() {
                    let nl = &self.layers[l_idx + 1];
                    (&self.slabs[nl.attn_slab_idx], nl.input_ln_f32)
                } else {
                    (&self.slabs[self.fc_slab_idx], self.final_norm_f32)
                };
                vk.dispatch(
                    &vk.p_rmsnorm_fuse,
                    &[&self.act_buf, attn_slab, next_w2_slab],
                    &RmsNormFusePush {
                        group_size: hs_u,
                        x_off: self.off_o,
                        h_off: self.off_h,
                        y_off: self.off_norm,
                        w1_off: u32::MAX,
                        w2_off: next_w2_off,
                        eps,
                        x_scale: 1.0,
                        h_scale: 1.0,
                    },
                    b_u,
                    1,
                    1,
                )?;
                vk.barrier();
            }
        }

        if has_conv {
            let fc_slab = &self.slabs[self.fc_slab_idx];
            if norm_all_rows {
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, fc_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: hs_u,
                        x_off: self.off_h,
                        w_off: self.final_norm_f32,
                        y_off: self.off_norm,
                        eps,
                        w_broadcast: 1,
                    },
                    b_u,
                    1,
                    1,
                )?;
            } else {
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, fc_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: hs_u,
                        x_off: self.off_h + hs_u,
                        w_off: self.final_norm_f32,
                        y_off: self.off_norm + hs_u,
                        eps,
                        w_broadcast: 1,
                    },
                    head_rows as u32,
                    1,
                    1,
                )?;
            }
            vk.barrier();
        }
        Ok(())
    }

    fn record_head_and_topk_cmds(&self, head_rows: usize) -> Result<(), String> {
        let vk = self.target.vk();
        let pipes = self.pipes.as_ref().unwrap();
        let hs_u = self.cfg.hidden_size as u32;
        let dv_u = self.cfg.draft_vocab_size as u32;
        let full_v_u = self.cfg.vocab_size as u32;
        let h_u = head_rows as u32;
        let top_k_u = self.cfg.selector.map_or(1u32, |s| s.top_k as u32);
        let draft_h_off = self.off_norm + hs_u;

        let (logits_stride, use_d2t) = if let Some(chunks) = &self.draft_lm_head {
            let pre_q = if let Some(c0) = chunks.first() {
                self.prepare_q4_if_needed(c0.mat, &self.act_buf, draft_h_off, h_u)?
            } else {
                false
            };
            for ch in chunks {
                Self::dispatch_mat(
                    vk,
                    pipes,
                    &self.slabs[ch.slab_idx],
                    ch.mat,
                    &self.act_buf,
                    &self.batch_q,
                    &self.batch_m,
                    &self.base_logits_buf,
                    draft_h_off,
                    ch.row_start,
                    h_u,
                    dv_u,
                    pre_q,
                )?;
            }
            (dv_u, 0u32)
        } else {
            let lm_chunks = self.target.lm_chunks();
            let lm_had = lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
            let lm_x = if lm_had > 0 {
                vk.cmd_fwht(
                    &self.act_buf,
                    &self.act_buf,
                    draft_h_off,
                    self.off_rot,
                    h_u * hs_u,
                    lm_had,
                )?;
                vk.barrier();
                self.off_rot
            } else {
                draft_h_off
            };

            let mut t_off = 0u32;
            while t_off < h_u {
                let chunk_b = (h_u - t_off).min(16);
                for chunk in lm_chunks {
                    vk.dispatch_mat_verify(
                        &chunk.slab,
                        &chunk.mat,
                        None,
                        &self.act_buf,
                        &self.base_logits_buf,
                        (lm_x + t_off * hs_u) / 4,
                        t_off * full_v_u + chunk.row_start,
                        chunk_b,
                        full_v_u,
                        1.0,
                        0,
                        0,
                    )?;
                }
                t_off += chunk_b;
            }
            (full_v_u, u32::from(self.d2t_buf.is_some()))
        };

        if let Some(sel) = &self.selector {
            let rank_u = self.cfg.selector.unwrap().rank as u32;
            let pre_q =
                self.prepare_q4_if_needed(sel.hidden_proj, &self.act_buf, draft_h_off, h_u)?;
            Self::dispatch_mat(
                vk,
                pipes,
                &self.slabs[sel.hp_slab_idx],
                sel.hidden_proj,
                &self.act_buf,
                &self.batch_q,
                &self.batch_m,
                &self.io_buf,
                draft_h_off,
                self.io_sel_hp_f32,
                h_u,
                rank_u,
                pre_q,
            )?;
        }
        vk.barrier();

        let d2t_bind = self.d2t_buf.as_ref().unwrap_or(&self.io_buf);
        vk.dispatch(
            &pipes.topk_s1,
            &[&self.base_logits_buf, d2t_bind, &self.act_buf],
            &DFlashTopkS1Push {
                n_vocab: dv_u,
                row_stride: logits_stride,
                top_k: top_k_u,
                n_blocks: TOPK_BLOCKS,
                logits_off: 0,
                s1_off: self.off_topk_s1,
                use_d2t,
            },
            TOPK_BLOCKS,
            h_u,
            1,
        )?;
        vk.barrier();

        vk.dispatch(
            &pipes.topk_s2,
            &[&self.act_buf, &self.io_buf],
            &DFlashTopkS2Push {
                n_blocks: TOPK_BLOCKS,
                top_k: top_k_u,
                s1_off: self.off_topk_s1,
                out_ids_off: self.io_top_ids_u32,
                out_vals_off: self.io_top_vals_f32,
                out_mass_off: self.io_top_mass_f32,
            },
            1,
            h_u,
            1,
        )?;
        Ok(())
    }

    fn finish_selector_walk(
        &mut self,
        anchor_token: u32,
        head_rows: usize,
        k_keep: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
        out_log_probs: &mut Vec<f32>,
        mut detailed: Option<&mut DetailedCapture>,
    ) -> Result<(), String> {
        let top_k = self.cfg.selector.map_or(1, |s| s.top_k);
        let sel_rank = self.cfg.selector.map_or(0, |s| s.rank);
        let n_top = head_rows * top_k;
        self.top_ids_tmp.resize(n_top, 0);
        self.top_vals_tmp.resize(n_top, 0.0);
        self.top_mass_tmp.resize(head_rows, 0.0);

        // SAFETY: io_buf is host-coherent and GPU work completed in submit_and_wait before reading.
        unsafe {
            let ids_src = (self.io_buf.mapped as *const u32).add(self.io_top_ids_u32 as usize);
            ptr::copy_nonoverlapping(ids_src, self.top_ids_tmp.as_mut_ptr(), n_top);
            let vals_src = (self.io_buf.mapped as *const f32).add(self.io_top_vals_f32 as usize);
            ptr::copy_nonoverlapping(vals_src, self.top_vals_tmp.as_mut_ptr(), n_top);
            let mass_src = (self.io_buf.mapped as *const f32).add(self.io_top_mass_f32 as usize);
            ptr::copy_nonoverlapping(mass_src, self.top_mass_tmp.as_mut_ptr(), head_rows);
            if sel_rank > 0 {
                let n_hp = head_rows * sel_rank;
                self.sel_hp_tmp.resize(n_hp, 0.0);
                let hp_src = (self.io_buf.mapped as *const f32).add(self.io_sel_hp_f32 as usize);
                ptr::copy_nonoverlapping(hp_src, self.sel_hp_tmp.as_mut_ptr(), n_hp);
            }
        }

        if let Some(sel) = &self.selector {
            let mut cand_target = Vec::with_capacity(n_top);
            for &id in &self.top_ids_tmp[..n_top] {
                cand_target.push(self.map_draft_id(id));
            }
            if let Some(det) = detailed.as_deref_mut() {
                det.top_ids = cand_target.clone();
                det.top_logits = self.top_vals_tmp[..n_top].to_vec();
                det.top_mass = self.top_mass_tmp[..head_rows].to_vec();
                det.selector_scores.clear();
                det.selector_log_probs.clear();
            }

            let mut step_scores = vec![0.0f32; top_k];
            let mut step_logp = vec![0.0f32; top_k];
            let mut prev = anchor_token;

            for d in 0..k_keep {
                sel.pred_table
                    .decode_row_f32(prev as usize, &mut self.sel_pred_row)?;
                let hp = &self.sel_hp_tmp[d * sel_rank..(d + 1) * sel_rank];
                for r in 0..sel_rank {
                    self.sel_q_row[r] = self.sel_pred_row[r] * hp[r];
                }
                let mut max_s = f32::NEG_INFINITY;
                for c in 0..top_k {
                    let b_draft = self.top_ids_tmp[d * top_k + c] as usize;
                    let dot = sel.succ_table.dot_row_f32(b_draft, &self.sel_q_row)?;
                    let s = self.top_vals_tmp[d * top_k + c] + dot;
                    step_scores[c] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &s in &step_scores {
                    sum_exp += ((s as f64) - (max_s as f64)).exp();
                }
                let lse = (max_s as f64) + sum_exp.ln();
                let mass_d = self.top_mass_tmp[d] as f64;
                let mut best_c = 0usize;
                let mut best_s = step_scores[0];
                for (c, &s) in step_scores.iter().enumerate() {
                    step_logp[c] = ((s as f64) - lse + mass_d) as f32;
                    if c > 0 && s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                }
                if let Some(det) = detailed.as_deref_mut() {
                    det.selector_scores.extend_from_slice(&step_scores);
                    det.selector_log_probs.extend_from_slice(&step_logp);
                }
                let tok = cand_target[d * top_k + best_c];
                let lp = step_logp[best_c];
                out_tokens.push(tok);
                out_log_probs.push(lp);
                out_confidence.push(lp.exp());
                prev = tok;
            }
        } else {
            for d in 0..head_rows {
                let tok = self.map_draft_id(self.top_ids_tmp[d]);
                let val = self.top_vals_tmp[d];
                let mass = self.top_mass_tmp[d];
                if let Some(det) = detailed.as_deref_mut() {
                    det.top_ids.push(tok);
                    det.top_logits.push(val);
                    det.top_mass.push(mass);
                }
                if d < k_keep {
                    out_tokens.push(tok);
                    out_log_probs.push(mass);
                    out_confidence.push(mass.exp());
                }
            }
        }
        Ok(())
    }

    pub fn draft(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        let mut unused_lp = Vec::new();
        self.draft_impl(
            anchor_token,
            k_max,
            out_tokens,
            out_confidence,
            &mut unused_lp,
            None,
        )
    }

    pub fn draft_detailed(
        &mut self,
        anchor_token: u32,
        k_max: usize,
    ) -> Result<DFlashGpuDraftDetailed, String> {
        let mut tokens = Vec::new();
        let mut conf_probs = Vec::new();
        let mut log_probs = Vec::new();
        let mut extra = DetailedCapture::default();
        self.draft_impl(
            anchor_token,
            k_max,
            &mut tokens,
            &mut conf_probs,
            &mut log_probs,
            Some(&mut extra),
        )?;
        Ok(DFlashGpuDraftDetailed {
            tokens,
            conf_probs,
            log_probs,
            hidden: extra.hidden,
            top_ids: extra.top_ids,
            top_logits: extra.top_logits,
            top_mass: extra.top_mass,
            selector_scores: extra.selector_scores,
            selector_log_probs: extra.selector_log_probs,
        })
    }

    pub fn draft_profiled(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<DFlashGpuTiming, String> {
        let t_tot = Instant::now();
        let t_ctx = Instant::now();
        self.flush_pending_aux()?;
        let ctx_ms = t_ctx.elapsed().as_secs_f64() * 1e3;

        let b = self.cfg.block_size;
        let k_keep = k_max.min(self.cfg.max_draft_tokens());
        out_tokens.clear();
        out_confidence.clear();
        if k_keep == 0 {
            return Ok(DFlashGpuTiming {
                ctx_ms,
                total_ms: ctx_ms,
                ..Default::default()
            });
        }
        let run_b = if self.cfg.block_causal { 1 + k_keep } else { b };
        self.ensure_ctx_kv_allocated()?;
        if self.ctx_ring_cap == 0 && self.ctx_len + run_b > self.kv_cap {
            return Err(format!(
                "DFlashVulkanDrafter context full: P={} + run_b={} > kv_cap={}",
                self.ctx_len, run_b, self.kv_cap
            ));
        }

        let hs = self.cfg.hidden_size;
        self.target.lookup_embed(anchor_token, &mut self.anchor_emb_tmp)?;
        // SAFETY: io_buf is mapped and holds at least hs f32 elements at io_anchor_f32.
        unsafe {
            ptr::copy_nonoverlapping(
                self.anchor_emb_tmp.as_ptr() as *const u8,
                self.io_buf.mapped.add(self.io_anchor_f32 as usize * 4),
                hs * 4,
            );
        }
        let vk = Arc::clone(self.target.vk());

        let t1 = Instant::now();
        vk.begin_batch()?;
        self.record_block_layers_cmds(self.ctx_len, run_b, k_keep, false)?;
        vk.submit_and_wait()?;
        let layers_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        vk.begin_batch()?;
        self.record_head_and_topk_cmds(k_keep)?;
        vk.submit_and_wait()?;
        let head_topk_ms = t2.elapsed().as_secs_f64() * 1e3;

        let t3 = Instant::now();
        let mut unused_lp = Vec::new();
        self.finish_selector_walk(
            anchor_token,
            k_keep,
            k_keep,
            out_tokens,
            out_confidence,
            &mut unused_lp,
            None,
        )?;
        let selector_ms = t3.elapsed().as_secs_f64() * 1e3;

        Ok(DFlashGpuTiming {
            ctx_ms,
            layers_ms,
            head_topk_ms,
            selector_ms,
            total_ms: t_tot.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn draft_impl(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
        out_log_probs: &mut Vec<f32>,
        mut detailed: Option<&mut DetailedCapture>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        out_log_probs.clear();

        let b = self.cfg.block_size;
        let k_keep = k_max.min(self.cfg.max_draft_tokens());
        if k_keep == 0 {
            return Ok(());
        }
        let run_b = if self.cfg.block_causal { 1 + k_keep } else { b };
        let head_rows = if detailed.is_some() { run_b - 1 } else { k_keep };
        self.ensure_ctx_kv_allocated()?;

        let p_after_pending = self.ctx_len();
        if self.ctx_ring_cap == 0 && p_after_pending + run_b > self.kv_cap {
            return Err(format!(
                "DFlashVulkanDrafter context full: P={} + run_b={} > kv_cap={}",
                p_after_pending, run_b, self.kv_cap
            ));
        }

        let hs = self.cfg.hidden_size;
        self.target.lookup_embed(anchor_token, &mut self.anchor_emb_tmp)?;
        // SAFETY: io_buf is mapped and holds at least hs f32 elements at io_anchor_f32.
        unsafe {
            ptr::copy_nonoverlapping(
                self.anchor_emb_tmp.as_ptr() as *const u8,
                self.io_buf.mapped.add(self.io_anchor_f32 as usize * 4),
                hs * 4,
            );
        }

        let vk = Arc::clone(self.target.vk());
        if self.aux_gather_count > 0
            && (self.pending_dev_aux.is_some() || self.aux_gather_count > MAX_AUX_CHUNK)
        {
            self.flush_gathered_aux()?;
        }
        let pending = if let Some(p) = self.pending_dev_aux.take() {
            Some((p.start_pos, p.count, p.handle, p.byte_offset, p.buf_size))
        } else if self.aux_gather_count > 0 {
            let count = self.aux_gather_count;
            let start_pos = self.aux_gather_start_pos;
            self.aux_gather_count = 0;
            let gb = self.aux_gather_buf.as_ref().unwrap();
            Some((start_pos, count, gb.buffer, 0u64, gb.size))
        } else {
            None
        };

        let hidden_stage = if detailed.is_some() {
            Some(vk.alloc_buffer(run_b * hs * 4, true)?)
        } else {
            None
        };

        let rec_res = (|| -> Result<(), String> {
            vk.begin_batch()?;
            if let Some((start_pos, count, handle, byte_offset, buf_size)) = pending {
                self.record_ingest_device_cmds(start_pos, count, handle, byte_offset, buf_size)?;
            }
            self.record_block_layers_cmds(p_after_pending, run_b, head_rows, detailed.is_some())?;
            if let Some(hs_buf) = hidden_stage.as_ref() {
                vk.barrier_transfer();
                vk.cmd_copy(
                    &self.act_buf,
                    self.off_norm as usize * 4,
                    hs_buf,
                    0,
                    run_b * hs * 4,
                );
            }
            self.record_head_and_topk_cmds(head_rows)?;
            vk.submit_and_wait()
        })();

        if let Err(e) = rec_res {
            if let Some(hs_buf) = hidden_stage {
                vk.free_buffer(hs_buf);
            }
            return Err(e);
        }

        if let Some((start_pos, count, _, _, _)) = pending {
            self.ctx_len = start_pos + count;
        }

        if let (Some(det), Some(hs_buf)) = (detailed.as_deref_mut(), hidden_stage) {
            let n = run_b * hs;
            det.hidden.resize(n, 0.0);
            // SAFETY: hs_buf is host-coherent and submit_and_wait has completed.
            unsafe {
                ptr::copy_nonoverlapping(hs_buf.mapped as *const f32, det.hidden.as_mut_ptr(), n);
            }
            vk.free_buffer(hs_buf);
        }

        self.finish_selector_walk(
            anchor_token,
            head_rows,
            k_keep,
            out_tokens,
            out_confidence,
            out_log_probs,
            detailed,
        )
    }
}

#[derive(Default)]
struct DetailedCapture {
    hidden: Vec<f32>,
    top_ids: Vec<u32>,
    top_logits: Vec<f32>,
    top_mass: Vec<f32>,
    selector_scores: Vec<f32>,
    selector_log_probs: Vec<f32>,
}

impl AuxHiddenSink for DFlashVulkanDrafter {
    fn prefers_device_buffer(&self) -> bool {
        true
    }

    fn on_aux_chunk(
        &mut self,
        start_pos: usize,
        count: usize,
        chunk: AuxHiddenChunk<'_>,
    ) -> Result<(), String> {
        match chunk {
            AuxHiddenChunk::DeviceBuffer {
                handle,
                byte_offset,
                dtype,
            } => {
                if dtype != AuxHiddenDtype::F32 {
                    return Err(format!(
                        "DFlashVulkanDrafter expects F32 device aux, got {dtype:?}"
                    ));
                }
                self.ingest_aux_device(start_pos, count, handle, byte_offset)
            }
            AuxHiddenChunk::HostF32(slice) => self.ingest_aux_host(start_pos, count, slice),
        }
    }

    fn rollback(&mut self, pos: usize) {
        DFlashVulkanDrafter::rollback(self, pos);
    }
}

impl Drop for DFlashVulkanDrafter {
    fn drop(&mut self) {
        let vk = self.target.vk();
        let z = || VkBuf {
            buffer: 0,
            memory: 0,
            size: 0,
            mapped: ptr::null_mut(),
        };
        if let Some(p) = self.pipes.take() {
            p.destroy(vk);
        }
        for b in self.slabs.drain(..) {
            vk.free_buffer(b);
        }
        for b in self.ctx_kv_bufs.drain(..) {
            vk.free_buffer(b);
        }
        for b in [
            std::mem::replace(&mut self.mask_dev_buf, z()),
            std::mem::replace(&mut self.act_buf, z()),
            std::mem::replace(&mut self.batch_q, z()),
            std::mem::replace(&mut self.batch_m, z()),
            std::mem::replace(&mut self.base_logits_buf, z()),
            std::mem::replace(&mut self.io_buf, z()),
        ] {
            if b.buffer != 0 {
                vk.free_buffer(b);
            }
        }
        if let Some(b) = self.d2t_buf.take() {
            vk.free_buffer(b);
        }
        if let Some(b) = self.aux_upload_buf.take() {
            vk.free_buffer(b);
        }
        if let Some(b) = self.aux_gather_buf.take() {
            vk.free_buffer(b);
        }
    }
}
