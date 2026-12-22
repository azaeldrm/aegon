//! 100%-GPU Vulkan Compute DSpark parallel block speculative drafter (`DSparkVulkanDrafter`).
//!
//! Executes on the target `Qwen35VulkanModel`'s `VkContext`:
//! - Context update (`fc -> hidden_norm -> 5x (k_proj/v_proj + k_norm + RoPE -> Q8_G32 KV)`) runs
//!   directly from the target's on-device aux-hidden buffer with zero host readback, and is fused
//!   into the draft pass's single Vulkan command buffer submission.
//! - 5-layer pre-norm Qwen3-style draft block with bidirectional Q8_G32 attention over `0..P+g`.
//! - Borrows the target model's `lm_chunks` on GPU (zero extra VRAM) and caches the constant mask
//!   embedding on device (only the 1-row `anchor` embedding is copied per draft).
//! - Fused GPU Markov walk + confidence head (`Q8_G32` `markov_w1`/`markov_w2`), reading back only
//!   `k_keep` token IDs and confidences.

use std::path::Path;
use std::ptr;
use std::sync::Arc;

use aegon_core::dspark::{
    AuxHiddenChunk, AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink, DSparkConfig,
    DSparkLoader, DSparkTensor,
};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::mtp::MtpDrafterCost;
use aegon_core::mtp_weights::q8_g32_total_bytes;
use aegon_core::quant::q4_g32_total_bytes;

use crate::ops::{
    ActMulPush, AttnQ8CombinePush, DSparkAttnPush, DSparkMarkovS1Push, DSparkMarkovS2Push,
    MtpQ8GemmPush, Q8MatLoc, QkNormRopeQ8Push, RmsNormFusePush, RmsNormPush, SlabBuilder,
};
use crate::qwen35_vk::Qwen35VulkanModel;
use crate::vk::{MatKind, MatSlice, VkBuf, VkContext, VkPipelineObj};

const SPV_DSPARK_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_dspark_attn.spv"));
const SPV_DSPARK_MARKOV_S1: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_dspark_markov_s1.spv"));
const SPV_DSPARK_MARKOV_S1_DP4A: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_dspark_markov_s1_dp4a.spv"));
const SPV_DSPARK_MARKOV_S2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_dspark_markov_s2.spv"));
const SPV_MTP_Q8_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_q8_gemm.spv"));

const MAX_AUX_CHUNK: usize = 64;
const MARKOV_S1_BLOCKS: u32 = 256;

/// Weight quantization format for `DSparkVulkanDrafter`'s `fc` and 5 transformer layers.
/// `markov_w1` and `markov_w2` are always stored in `Q8_G32` for acceptance fidelity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSparkGpuQuant {
    Q4G32,
    Q4G32Mse,
    Q8G32,
}

impl DSparkGpuQuant {
    pub const RECOMMENDED: Self = Self::Q4G32;

    pub fn from_env_or(default: Self) -> Self {
        let Ok(raw) = std::env::var("AEGON_DSPARK_QUANT") else {
            return default;
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "q4" | "q4_g32" => Self::Q4G32,
            "q4_mse" | "q4_g32_mse" => Self::Q4G32Mse,
            "q8" | "q8_g32" => Self::Q8G32,
            _ => default,
        }
    }
}

/// Detailed GPU draft output (for reference verification against `ref/dspark/ref/`).
pub struct DSparkGpuDraftDetailed {
    pub tokens: Vec<u32>,
    pub conf_logits: Vec<f32>,
    pub conf_probs: Vec<f32>,
    pub base_logits: Vec<f32>,
}

/// Phase timing breakdown (in milliseconds) from `draft_profiled`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DSparkGpuTiming {
    pub ctx_ms: f64,
    pub layers_ms: f64,
    pub head_ms: f64,
    pub markov_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Copy)]
enum DMat {
    Q4(MatSlice),
    Q8(Q8MatLoc),
}

struct DSparkLayerGpu {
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
}

struct DSparkPipelines {
    attn: VkPipelineObj,
    markov_s1: VkPipelineObj,
    markov_s2: VkPipelineObj,
    q8_gemm: VkPipelineObj,
}

impl DSparkPipelines {
    fn create(vk: &VkContext) -> Result<Self, String> {
        let markov_s1 = if vk.has_dp4a {
            vk.create_compute_pipeline(
                SPV_DSPARK_MARKOV_S1_DP4A,
                5,
                std::mem::size_of::<DSparkMarkovS1Push>() as u32,
            )
            .or_else(|_| {
                vk.create_compute_pipeline(
                    SPV_DSPARK_MARKOV_S1,
                    5,
                    std::mem::size_of::<DSparkMarkovS1Push>() as u32,
                )
            })?
        } else {
            vk.create_compute_pipeline(
                SPV_DSPARK_MARKOV_S1,
                5,
                std::mem::size_of::<DSparkMarkovS1Push>() as u32,
            )?
        };
        Ok(Self {
            attn: vk.create_compute_pipeline(
                SPV_DSPARK_ATTN,
                5,
                std::mem::size_of::<DSparkAttnPush>() as u32,
            )?,
            markov_s1,
            markov_s2: vk.create_compute_pipeline(
                SPV_DSPARK_MARKOV_S2,
                2,
                std::mem::size_of::<DSparkMarkovS2Push>() as u32,
            )?,
            q8_gemm: vk.create_compute_pipeline(
                SPV_MTP_Q8_GEMM,
                3,
                std::mem::size_of::<MtpQ8GemmPush>() as u32,
            )?,
        })
    }

    fn destroy(self, vk: &VkContext) {
        vk.destroy_compute_pipeline(self.attn);
        vk.destroy_compute_pipeline(self.markov_s1);
        vk.destroy_compute_pipeline(self.markov_s2);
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

/// GPU Vulkan Compute runner for 5-layer DSpark parallel block speculative drafters.
pub struct DSparkVulkanDrafter {
    pub cfg: DSparkConfig,
    pub quant: DSparkGpuQuant,
    pub cost: MtpDrafterCost,
    pub max_ctx: usize,
    target_model: Arc<Qwen35VulkanModel>,
    pipes: Option<DSparkPipelines>,

    slabs: Vec<VkBuf>,
    fc_slab_idx: usize,
    fc_mat: DMat,
    hidden_norm_f32: u32,
    final_norm_f32: u32,
    layers: Vec<DSparkLayerGpu>,

    markov_w1_slab: VkBuf,
    markov_w1: Q8MatLoc,
    conf_w_f32: u32,
    conf_b_f32: u32,
    markov_w2_slab: VkBuf,
    markov_w2: Q8MatLoc,

    // Pre-uploaded constant mask embeddings [(block_size - 1) * hidden_size]
    mask_dev_buf: VkBuf,

    // Context Q8_G32 KV cache (allocated lazily on first context ingest)
    ctx_kv_bufs: Vec<VkBuf>,
    kv_cap: usize,
    kv_q8_words: usize,
    kv_sc_words: usize,
    kv_k_q8: u32,
    kv_k_sc: u32,
    kv_v_q8: u32,
    kv_v_sc: u32,
    ctx_len: usize,
    pending_dev_aux: Option<PendingDevAux>,
    // Lazily allocated device-local staging buffer for gathering aux rows across
    // consecutive non-draft steps (pause, N-gram, plain refresh) so `fc + 5x k/v`
    // runs in one batched pass on wake-up instead of B=1 per plain step.
    aux_gather_buf: Option<VkBuf>,
    aux_gather_cap: usize,
    aux_gather_start_pos: usize,
    aux_gather_count: usize,

    // Device scratch & tiny host-visible IO buffer
    act_buf: VkBuf,
    batch_q: VkBuf,
    batch_m: VkBuf,
    base_logits_buf: VkBuf,
    io_buf: VkBuf,
    aux_upload_buf: Option<VkBuf>,

    // f32/u32 offsets inside act_buf (16-float aligned)
    off_h: u32,
    off_norm: u32,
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
    off_s1_val: u32,
    off_s1_idx: u32,

    // Offsets inside io_buf (in f32/u32 elements)
    io_anchor_f32: u32,
    io_tok_u32: u32,
    io_conf_logit_f32: u32,
    io_conf_prob_f32: u32,

    anchor_emb_tmp: Vec<f32>,
}

unsafe impl Send for DSparkVulkanDrafter {}

#[inline]
fn mat_packed_bytes(quant: DSparkGpuQuant, rows: usize, cols: usize) -> usize {
    let raw = match quant {
        DSparkGpuQuant::Q4G32 | DSparkGpuQuant::Q4G32Mse => q4_g32_total_bytes(rows, cols),
        DSparkGpuQuant::Q8G32 => q8_g32_total_bytes(rows, cols),
    };
    align_up(raw as u64, DATA_ALIGN) as usize
}

#[inline]
fn f32_packed_bytes(elems: usize) -> usize {
    align_up((elems * 4) as u64, DATA_ALIGN) as usize
}

fn push_dspark_mat(
    sb: &mut SlabBuilder,
    loader: &DSparkLoader,
    tensor: DSparkTensor,
    quant: DSparkGpuQuant,
    num_threads: usize,
) -> Result<DMat, String> {
    match quant {
        DSparkGpuQuant::Q4G32 | DSparkGpuQuant::Q4G32Mse => {
            let mse = matches!(quant, DSparkGpuQuant::Q4G32Mse);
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
            }))
        }
        DSparkGpuQuant::Q8G32 => {
            let (bytes, rows, cols) = loader.quantize_matrix_q8_g32(tensor, num_threads)?;
            let loc = sb.push_q8_soa_bytes(&bytes, rows, cols);
            Ok(DMat::Q8(loc))
        }
    }
}

impl DSparkVulkanDrafter {
    /// Default on-device weight quantization for DSpark transformer layers (`Q4_G32`; Markov head stays `Q8_G32`).
    pub const RECOMMENDED_QUANT: DSparkGpuQuant = DSparkGpuQuant::Q4G32;

    /// Load a DSpark draft model from `dir` on the target `Qwen35VulkanModel`'s `VkContext`.
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        target_model: Arc<Qwen35VulkanModel>,
        quant: DSparkGpuQuant,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let loader = DSparkLoader::open(dir)?;
        let cfg = loader.cfg().clone();
        cfg.validate_against_target(&target_model.cfg)?;
        if cfg.head_dim != 64 && cfg.head_dim != 128 && cfg.head_dim != 256 {
            return Err(format!(
                "DSparkVulkanDrafter unsupported head_dim={} (expected 64, 128, or 256)",
                cfg.head_dim
            ));
        }
        if cfg.markov_rank == 0 || cfg.markov_rank % 32 != 0 || cfg.markov_rank > 512 {
            return Err(format!(
                "DSparkVulkanDrafter unsupported markov_rank={} (expected multiple of 32 in 32..=512)",
                cfg.markov_rank
            ));
        }
        if cfg.block_size == 0 || cfg.block_size > 32 {
            return Err(format!(
                "DSparkVulkanDrafter unsupported block_size={} (expected 1..=32)",
                cfg.block_size
            ));
        }

        let vk = &target_model.vk;
        let pipes = DSparkPipelines::create(vk)?;
        let max_slab_bytes = (vk.max_storage_buffer_range as usize).min(112 * 1024 * 1024);
        let align_slack = DATA_ALIGN as usize;
        let hs = cfg.hidden_size;
        let aux_dim = cfg.aux_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let g = cfg.block_size;

        let mut slabs: Vec<VkBuf> = Vec::new();
        let mut sb = SlabBuilder::new();
        let flush_if_needed = |slabs: &mut Vec<VkBuf>, sb: &mut SlabBuilder, needed: usize| -> Result<usize, String> {
            let projected = align_up((sb.data.len() + needed + align_slack) as u64, 256) as usize;
            if !sb.data.is_empty() && projected > max_slab_bytes {
                let finished = std::mem::replace(sb, SlabBuilder::new());
                slabs.push(finished.upload(vk)?);
            }
            Ok(slabs.len())
        };

        // 1. Pack fc, hidden_norm, final_norm
        let fc_need = mat_packed_bytes(quant, hs, aux_dim) + 2 * f32_packed_bytes(hs);
        let fc_slab_idx = flush_if_needed(&mut slabs, &mut sb, fc_need)?;
        let fc_mat = push_dspark_mat(&mut sb, &loader, DSparkTensor::Fc, quant, num_threads)?;
        let hidden_norm_f32 = sb.push_f32_slice(&loader.read_vector_f32(DSparkTensor::HiddenNorm)?);
        let final_norm_f32 = sb.push_f32_slice(&loader.read_vector_f32(DSparkTensor::Norm)?);

        // 2. Pack all draft transformer layers into <= 112 MiB slabs
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let attn_need = f32_packed_bytes(hs)
                + 2 * f32_packed_bytes(cfg.head_dim)
                + mat_packed_bytes(quant, q_dim, hs)
                + 2 * mat_packed_bytes(quant, kv_dim, hs)
                + mat_packed_bytes(quant, hs, q_dim);
            let attn_slab_idx = flush_if_needed(&mut slabs, &mut sb, attn_need)?;
            let input_ln_f32 =
                sb.push_f32_slice(&loader.read_vector_f32(DSparkTensor::LayerInputNorm(l))?);
            let q_norm_f32 =
                sb.push_f32_slice(&loader.read_vector_f32(DSparkTensor::LayerQNorm(l))?);
            let k_norm_f32 =
                sb.push_f32_slice(&loader.read_vector_f32(DSparkTensor::LayerKNorm(l))?);
            let q_proj =
                push_dspark_mat(&mut sb, &loader, DSparkTensor::LayerQProj(l), quant, num_threads)?;
            let k_proj =
                push_dspark_mat(&mut sb, &loader, DSparkTensor::LayerKProj(l), quant, num_threads)?;
            let v_proj =
                push_dspark_mat(&mut sb, &loader, DSparkTensor::LayerVProj(l), quant, num_threads)?;
            let o_proj =
                push_dspark_mat(&mut sb, &loader, DSparkTensor::LayerOProj(l), quant, num_threads)?;

            let gu_need = f32_packed_bytes(hs) + 2 * mat_packed_bytes(quant, inter, hs);
            let mlp_gu_slab_idx = flush_if_needed(&mut slabs, &mut sb, gu_need)?;
            let post_attn_ln_f32 =
                sb.push_f32_slice(&loader.read_vector_f32(DSparkTensor::LayerPostAttnNorm(l))?);
            let gate_proj = push_dspark_mat(
                &mut sb,
                &loader,
                DSparkTensor::LayerGateProj(l),
                quant,
                num_threads,
            )?;
            let up_proj = push_dspark_mat(
                &mut sb,
                &loader,
                DSparkTensor::LayerUpProj(l),
                quant,
                num_threads,
            )?;

            let down_need = mat_packed_bytes(quant, hs, inter);
            let mlp_down_slab_idx = flush_if_needed(&mut slabs, &mut sb, down_need)?;
            let down_proj = push_dspark_mat(
                &mut sb,
                &loader,
                DSparkTensor::LayerDownProj(l),
                quant,
                num_threads,
            )?;

            layers.push(DSparkLayerGpu {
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
            });
        }
        if !sb.data.is_empty() {
            slabs.push(sb.upload(vk)?);
        }

        // 3. Pack markov_w1 (Q8_G32) + confidence head (F32) into markov_w1_slab, and markov_w2 (Q8_G32) into markov_w2_slab
        let (w1_bytes, w1_r, w1_c) =
            loader.quantize_matrix_q8_g32(DSparkTensor::MarkovW1, num_threads)?;
        let conf_w = loader.read_vector_f32(DSparkTensor::ConfWeight)?;
        let conf_b = loader.read_vector_f32(DSparkTensor::ConfBias)?;
        let mut w1_sb = SlabBuilder::new();
        let markov_w1 = w1_sb.push_q8_soa_bytes(&w1_bytes, w1_r, w1_c);
        let conf_w_f32 = w1_sb.push_f32_slice(&conf_w);
        let conf_b_f32 = w1_sb.push_f32_slice(&conf_b);
        let markov_w1_slab = w1_sb.upload(vk)?;

        let (w2_bytes, w2_r, w2_c) =
            loader.quantize_matrix_q8_g32(DSparkTensor::MarkovW2, num_threads)?;
        let mut w2_sb = SlabBuilder::new();
        let markov_w2 = w2_sb.push_q8_soa_bytes(&w2_bytes, w2_r, w2_c);
        let markov_w2_slab = w2_sb.upload(vk)?;

        for (i, s) in slabs
            .iter()
            .chain([&markov_w1_slab, &markov_w2_slab])
            .enumerate()
        {
            if s.size > max_slab_bytes {
                return Err(format!(
                    "DSpark weight slab {i} size {} exceeds 112 MiB limit",
                    s.size
                ));
            }
        }

        // 4. Pre-upload constant mask embeddings [(g - 1) * hs] once using target's embedding table
        let mut mask_row = vec![0.0f32; hs];
        target_model.weights.lookup_row_f32(
            "token_embd.weight",
            cfg.mask_token_id as usize,
            &mut mask_row,
        )?;
        let mask_rows = (g.saturating_sub(1)).max(1);
        let mut mask_blob = Vec::with_capacity(mask_rows * hs * 4);
        for _ in 0..mask_rows {
            for &x in &mask_row {
                mask_blob.extend_from_slice(&x.to_le_bytes());
            }
        }
        let mask_dev_buf = vk.upload_device_buffer(&mask_blob)?;

        // 5. Compute lazy KV geometry (allocated on first ingest/draft)
        let kv_cap = max_ctx + g;
        let kv_q8_words = kv_cap * (kv_dim / 4);
        let kv_sc_words = kv_cap * (kv_dim / 64);
        let kv_k_q8 = 0u32;
        let kv_k_sc = kv_q8_words as u32;
        let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
        let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
        let kv_bytes = 2 * (kv_q8_words + kv_sc_words) * 4;
        if kv_bytes > vk.max_storage_buffer_range as usize {
            return Err(format!(
                "DSpark KV buffer size {kv_bytes} exceeds maxStorageBufferRange {}",
                vk.max_storage_buffer_range
            ));
        }

        // 6. Allocate compact device scratch & host IO buffers
        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let bmax = MAX_AUX_CHUNK.max(g);
        let mut cur = 0u32;
        let off_h = cur; cur = align16(cur + (g * hs) as u32);
        let off_norm = cur; cur = align16(cur + (g * hs) as u32);
        let off_q = cur; cur = align16(cur + (g * q_dim) as u32);
        let off_q_rot = cur; cur = align16(cur + (g * q_dim) as u32);
        let off_k = cur; cur = align16(cur + (g * kv_dim) as u32);
        let off_v = cur; cur = align16(cur + (g * kv_dim) as u32);
        let off_attn = cur; cur = align16(cur + (g * q_dim) as u32);
        let off_o = cur; cur = align16(cur + (g * hs) as u32);
        let off_mlp_gate = cur; cur = align16(cur + (g * inter) as u32);
        let off_mlp_up = cur; cur = align16(cur + (g * inter) as u32);
        let off_mlp_act = cur; cur = align16(cur + (g * inter) as u32);
        let max_rot_cols = hs.max(inter).max(q_dim);
        let off_rot = cur; cur = align16(cur + (g * max_rot_cols) as u32);
        let off_ctx_raw = cur; cur = align16(cur + (bmax * hs) as u32);
        let off_ctx = cur; cur = align16(cur + (bmax * hs) as u32);
        let ctx_kv_layer_stride = align16((bmax * kv_dim) as u32);
        let off_ctx_k = cur; cur = align16(cur + (cfg.num_hidden_layers as u32) * ctx_kv_layer_stride);
        let off_ctx_v = cur; cur = align16(cur + (cfg.num_hidden_layers as u32) * ctx_kv_layer_stride);
        let off_s1_val = cur; cur = align16(cur + MARKOV_S1_BLOCKS);
        let off_s1_idx = cur; cur = align16(cur + MARKOV_S1_BLOCKS);

        let act_buf = vk.alloc_buffer(cur as usize * 4, false)?;
        let max_q_cols = aux_dim.max(hs).max(inter).max(q_dim);
        let batch_q = vk.alloc_buffer(bmax * max_q_cols, false)?;
        let batch_m = vk.alloc_buffer(bmax * (max_q_cols / 32) * 8, false)?;
        let base_logits_bytes = g * cfg.vocab_size * 4;
        if base_logits_bytes > vk.max_storage_buffer_range as usize {
            return Err(format!(
                "DSpark base_logits size {base_logits_bytes} exceeds maxStorageBufferRange {}",
                vk.max_storage_buffer_range
            ));
        }
        let base_logits_buf = vk.alloc_buffer(base_logits_bytes, false)?;

        let io_anchor_f32 = 0u32;
        let io_tok_u32 = align16(hs as u32);
        let io_conf_logit_f32 = align16(io_tok_u32 + g as u32);
        let io_conf_prob_f32 = align16(io_conf_logit_f32 + g as u32);
        let io_total = align16(io_conf_prob_f32 + g as u32) as usize;
        let io_buf = vk.alloc_buffer(io_total * 4, true)?;

        let cost = loader.cost();
        let aux_row_bytes = aux_dim * 4;
        let aux_gather_cap = (5 * 1024 * 1024 / aux_row_bytes.max(1)).clamp(MAX_AUX_CHUNK, 128);
        Ok(Self {
            cfg,
            quant,
            cost,
            max_ctx,
            target_model,
            pipes: Some(pipes),
            slabs,
            fc_slab_idx,
            fc_mat,
            hidden_norm_f32,
            final_norm_f32,
            layers,
            markov_w1_slab,
            markov_w1,
            conf_w_f32,
            conf_b_f32,
            markov_w2_slab,
            markov_w2,
            mask_dev_buf,
            ctx_kv_bufs: Vec::new(),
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
            off_s1_val,
            off_s1_idx,
            io_anchor_f32,
            io_tok_u32,
            io_conf_logit_f32,
            io_conf_prob_f32,
            anchor_emb_tmp: vec![0.0f32; hs],
        })
    }

    /// Total device bytes held by DSpark weight slabs (including Markov Q8 w1/w2 & mask embedding).
    pub fn device_weight_bytes(&self) -> usize {
        self.slabs.iter().map(|s| s.size).sum::<usize>()
            + self.markov_w1_slab.size
            + self.markov_w2_slab.size
            + self.mask_dev_buf.size
    }

    /// Maximum single weight storage buffer size (strictly `<= 112 MiB`).
    pub fn max_slab_bytes(&self) -> usize {
        self.slabs
            .iter()
            .map(|s| s.size)
            .chain([self.markov_w1_slab.size, self.markov_w2_slab.size])
            .max()
            .unwrap_or(0)
    }

    /// Q8_G32 context KV bytes required for `ctx` positions across all draft layers.
    pub fn kv_bytes_for_ctx(&self, ctx: usize) -> usize {
        let cap = ctx + self.cfg.block_size;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let q8_w = cap * (kv_dim / 4);
        let sc_w = cap * (kv_dim / 64);
        self.cfg.num_hidden_layers * 2 * (q8_w + sc_w) * 4
    }

    /// Device bytes currently allocated for lazy context KV buffers (`0` before first ingest).
    pub fn kv_allocated_bytes(&self) -> usize {
        self.ctx_kv_bufs.iter().map(|b| b.size).sum()
    }

    /// Number of committed context positions currently tracked (including gathered and deferred ranges).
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

    /// Number of aux rows currently staged in the device gather buffer (waiting for batched ingest).
    #[inline]
    pub fn gathered_aux_rows(&self) -> usize {
        self.aux_gather_count
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.pending_dev_aux = None;
        self.aux_gather_start_pos = 0;
        self.aux_gather_count = 0;
    }

    pub fn rollback(&mut self, pos: usize) {
        if let Some(mut p) = self.pending_dev_aux.take() {
            if pos > p.start_pos {
                if pos < p.start_pos + p.count {
                    p.count = pos - p.start_pos;
                }
                self.pending_dev_aux = Some(p);
                return;
            }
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

    fn ensure_ctx_kv_allocated(&mut self) -> Result<(), String> {
        if !self.ctx_kv_bufs.is_empty() {
            return Ok(());
        }
        let vk = &self.target_model.vk;
        let kv_bytes = 2 * (self.kv_q8_words + self.kv_sc_words) * 4;
        for _ in 0..self.cfg.num_hidden_layers {
            self.ctx_kv_bufs.push(vk.alloc_buffer(kv_bytes.max(256), false)?);
        }
        Ok(())
    }

    /// Defer a target device aux-hidden range so it is fused into the next `draft()` submission
    /// (zero extra Vulkan submits!). Caller MUST call `flush_pending_aux()` before overwriting the
    /// target's aux device buffer on a non-draft step (plain/N-gram/Turn-2 prefill).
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
            return Err(format!("DSparkVulkanDrafter expects F32 aux buffer, got {:?}", view.dtype));
        }
        if view.row_stride_bytes != aux_dim * 4 {
            return Err(format!(
                "DSparkVulkanDrafter aux row_stride {} != expected {}",
                view.row_stride_bytes,
                aux_dim * 4
            ));
        }
        if count > view.rows || count > MAX_AUX_CHUNK {
            return Err(format!(
                "DSparkVulkanDrafter defer count {count} exceeds view.rows={} or max={MAX_AUX_CHUNK}",
                view.rows
            ));
        }
        if start_pos + count > self.max_ctx {
            return Err(format!(
                "DSparkVulkanDrafter context overflow: {} + {} > max_ctx={}",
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

    /// Copy any deferred target device aux rows into the drafter's device-local gather buffer
    /// (avoiding B=1 `fc + 5x k/v` passes across consecutive plain or N-gram steps).
    /// When the gather buffer fills up, it flushes in one batched pass.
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
        let vk = Arc::clone(&self.target_model.vk);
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

    /// Ingest all rows currently staged in `aux_gather_buf` into the drafter's KV cache in
    /// batched chunks of up to `MAX_AUX_CHUNK` rows.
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
                "DSparkVulkanDrafter gathered context overflow: {} + {} > max_ctx={}",
                start_pos, count, self.max_ctx
            ));
        }
        self.ensure_ctx_kv_allocated()?;
        let row_bytes = self.cfg.aux_dim() * 4;
        let vk = Arc::clone(&self.target_model.vk);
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

    /// Flush any gathered and deferred target device aux ranges immediately (must be called before
    /// the target overwrites `aux_verify_dev` on Turn-2 prefill or external ingest).
    pub fn flush_pending_aux(&mut self) -> Result<(), String> {
        if self.aux_gather_count > 0 {
            self.flush_gathered_aux()?;
        }
        let Some(p) = self.pending_dev_aux.take() else {
            return Ok(());
        };
        self.ingest_aux_device_with_size(p.start_pos, p.count, p.handle, p.byte_offset, p.buf_size)
    }

    /// Immediately ingest `count` aux-hidden rows from an on-device F32 buffer (zero readback).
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
                "DSparkVulkanDrafter context overflow: {} + {} > max_ctx={}",
                start_pos, count, self.max_ctx
            ));
        }
        self.ensure_ctx_kv_allocated()?;
        let aux_dim = self.cfg.aux_dim();
        let vk = Arc::clone(&self.target_model.vk);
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

    /// Ingest `count` aux-hidden rows from a host `f32` slice (`[count, aux_dim]`, e.g. for tests
    /// against PyTorch `aux.f32` or cross-device fallback).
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
                "DSparkVulkanDrafter host aux len {} < {} * {aux_dim}",
                aux_f32.len(),
                count
            ));
        }
        if start_pos + count > self.max_ctx {
            return Err(format!(
                "DSparkVulkanDrafter context overflow: {} + {} > max_ctx={}",
                start_pos, count, self.max_ctx
            ));
        }
        self.ensure_ctx_kv_allocated()?;
        let vk = Arc::clone(&self.target_model.vk);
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

    fn dispatch_mat(
        vk: &VkContext,
        pipes: &DSparkPipelines,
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
                if batch <= 8 {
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
                (loc.rows + 1) / 2,
                (batch + 3) / 4,
                1,
            ),
        }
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
        let vk = &self.target_model.vk;
        let pipes = self.pipes.as_ref().unwrap();
        let c = &self.cfg;
        let hs_u = c.hidden_size as u32;
        let aux_u = c.aux_dim() as u32;
        let kv_u = (c.num_key_value_heads * c.head_dim) as u32;
        let b_u = count as u32;
        let src_x_f32_off = (byte_offset / 4) as u32;
        debug_assert!(
            buf_size >= (byte_offset as usize).saturating_add(count * c.aux_dim() * 4),
            "DSparkVulkanDrafter borrowed aux buf_size={buf_size} smaller than required range"
        );

        // Borrow target's VkBuffer handle for the duration of this command recording (never freed).
        let aux_ref = VkBuf {
            buffer: handle,
            memory: 0,
            size: buf_size,
            mapped: ptr::null_mut(),
        };

        // 1. fc(aux -> off_ctx_raw)
        let fc_slab = &self.slabs[self.fc_slab_idx];
        let mut pre_q = false;
        if matches!(self.fc_mat, DMat::Q4(_)) && b_u > 8 {
            if let DMat::Q4(ms) = self.fc_mat {
                vk.prepare_batch_input(
                    &aux_ref,
                    &self.batch_q,
                    &self.batch_m,
                    src_x_f32_off,
                    self.off_rot,
                    aux_u,
                    b_u,
                    0,
                    &[&ms],
                )?;
                pre_q = true;
            }
        }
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
            pre_q,
        )?;
        vk.barrier();

        // 2. hidden_norm(off_ctx_raw -> off_ctx)
        vk.dispatch(
            &vk.p_rmsnorm,
            &[&self.act_buf, fc_slab, &self.act_buf],
            &RmsNormPush {
                group_size: hs_u,
                x_off: self.off_ctx_raw,
                w_off: self.hidden_norm_f32 | 0x8000_0000,
                y_off: self.off_ctx,
                eps: c.rms_norm_eps,
            },
            b_u,
            1,
            1,
        )?;
        vk.barrier();

        // 3. All 5 layers' k_proj + v_proj in ONE parallel wave (1 prepare_batch_input + 1 barrier!)
        let mut kv_pre_q = false;
        if b_u > 8 {
            if let Some(DMat::Q4(ms)) = self.layers.first().map(|l| l.k_proj) {
                vk.prepare_batch_input(
                    &self.act_buf,
                    &self.batch_q,
                    &self.batch_m,
                    self.off_ctx,
                    self.off_rot,
                    hs_u,
                    b_u,
                    0,
                    &[&ms],
                )?;
                kv_pre_q = true;
            }
        }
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

        // 4. All 5 layers' k_norm + RoPE + Q8_G32 KV write into ctx_kv_bufs[l] at start_pos in ONE wave!
        let n_kv_u = c.num_key_value_heads as u32;
        let hd_u = c.head_dim as u32;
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
                    norm_v: 0,
                },
                n_kv_u,
                b_u,
                1,
            )?;
        }
        vk.barrier();
        Ok(())
    }

    /// Run one parallel DSpark block pass (fusing any deferred context update into the same single
    /// Vulkan submission) and output up to `k_max.min(block_size)` draft tokens and probabilities.
    pub fn draft(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.draft_impl(anchor_token, k_max, out_tokens, out_confidence, None, None)
    }

    /// Run one full DSpark block pass returning tokens, raw confidence logits, confidence
    /// probabilities, and `base_logits` (`[k_keep * vocab_size]`) for reference verification.
    pub fn draft_detailed(
        &mut self,
        anchor_token: u32,
        k_max: usize,
    ) -> Result<DSparkGpuDraftDetailed, String> {
        let mut tokens = Vec::new();
        let mut conf_probs = Vec::new();
        let mut conf_logits = Vec::new();
        let mut base_logits = Vec::new();
        self.draft_impl(
            anchor_token,
            k_max,
            &mut tokens,
            &mut conf_probs,
            Some(&mut conf_logits),
            Some(&mut base_logits),
        )?;
        Ok(DSparkGpuDraftDetailed {
            tokens,
            conf_logits,
            conf_probs,
            base_logits,
        })
    }

    /// Measure per-phase GPU wall time (context update, 5 draft layers, target lm_head, Markov walk)
    /// by running with GPU timestamps if enabled or synchronized phase checkpoints (for benchmarks).
    pub fn draft_profiled(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<DSparkGpuTiming, String> {
        let t_tot = std::time::Instant::now();
        let t_ctx = std::time::Instant::now();
        self.flush_pending_aux()?;
        let ctx_ms = t_ctx.elapsed().as_secs_f64() * 1e3;

        let g = self.cfg.block_size;
        let k_keep = k_max.min(g);
        out_tokens.clear();
        out_confidence.clear();
        if k_keep == 0 {
            return Ok(DSparkGpuTiming { ctx_ms, total_ms: ctx_ms, ..Default::default() });
        }
        self.ensure_ctx_kv_allocated()?;
        let hs = self.cfg.hidden_size;
        self.target_model.weights.lookup_row_f32(
            "token_embd.weight",
            anchor_token as usize,
            &mut self.anchor_emb_tmp,
        )?;
        unsafe {
            ptr::copy_nonoverlapping(
                self.anchor_emb_tmp.as_ptr() as *const u8,
                self.io_buf.mapped.add(self.io_anchor_f32 as usize * 4),
                hs * 4,
            );
        }
        let vk = Arc::clone(&self.target_model.vk);

        // Phase 1: 5 draft layers
        let t1 = std::time::Instant::now();
        vk.begin_batch()?;
        self.record_block_layers_cmds(self.ctx_len)?;
        vk.submit_and_wait()?;
        let layers_ms = t1.elapsed().as_secs_f64() * 1e3;

        // Phase 2: target lm_head
        let t2 = std::time::Instant::now();
        vk.begin_batch()?;
        self.record_lm_head_cmds(k_keep)?;
        vk.submit_and_wait()?;
        let head_ms = t2.elapsed().as_secs_f64() * 1e3;

        // Phase 3: Markov walk + confidences
        let t3 = std::time::Instant::now();
        vk.begin_batch()?;
        self.record_markov_cmds(anchor_token, k_keep)?;
        vk.submit_and_wait()?;
        let markov_ms = t3.elapsed().as_secs_f64() * 1e3;

        self.read_io_results(k_keep, out_tokens, out_confidence, None);
        Ok(DSparkGpuTiming {
            ctx_ms,
            layers_ms,
            head_ms,
            markov_ms,
            total_ms: t_tot.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn record_block_layers_cmds(&self, p_ctx: usize) -> Result<(), String> {
        let vk = &self.target_model.vk;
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
        let g = c.block_size;
        let g_u = g as u32;
        let eps = c.rms_norm_eps;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let total_kv = (p_ctx + g) as u32;

        // Assemble block input [anchor_emb, mask_emb * (g - 1)] into act_buf[off_h]
        vk.cmd_copy(
            &self.io_buf,
            self.io_anchor_f32 as usize * 4,
            &self.act_buf,
            self.off_h as usize * 4,
            hs * 4,
        );
        if g > 1 {
            vk.cmd_copy(
                &self.mask_dev_buf,
                0,
                &self.act_buf,
                (self.off_h as usize + hs) * 4,
                (g - 1) * hs * 4,
            );
        }
        vk.barrier_transfer();

        // Layer 0 input_layernorm (subsequent layers fuse into prior layer's FFN residual add!)
        if let Some(l0) = self.layers.first() {
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &self.slabs[l0.attn_slab_idx], &self.act_buf],
                &RmsNormPush {
                    group_size: hs_u,
                    x_off: self.off_h,
                    w_off: l0.input_ln_f32 | 0x8000_0000,
                    y_off: self.off_norm,
                    eps,
                },
                g_u,
                1,
                1,
            )?;
            vk.barrier();
        }

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let attn_slab = &self.slabs[layer.attn_slab_idx];
            let mlp_gu_slab = &self.slabs[layer.mlp_gu_slab_idx];
            let mlp_down_slab = &self.slabs[layer.mlp_down_slab_idx];
            let kvb = &self.ctx_kv_bufs[l_idx];

            // 1. Q, K, V projections
            // For Q4 with g <= 16 (covers MiniCPM5 g=7 and LFM2.5 g=9), chunk into <= 8 via
            // dispatch_mat_verify (dp4a_b8 + dp4a[1]) rather than the M=64 prefill GEMM, which
            // wastes tile compute on g=9. Grouping Q/K/V per chunk reuses verify activation quant.
            if matches!(layer.q_proj, DMat::Q4(_)) && g_u <= 16 {
                let mut t_off = 0u32;
                while t_off < g_u {
                    let cb = (g_u - t_off).min(8);
                    let x_v4 = (self.off_norm + t_off * hs_u) / 4;
                    if let (DMat::Q4(qm), DMat::Q4(km), DMat::Q4(vm)) =
                        (layer.q_proj, layer.k_proj, layer.v_proj)
                    {
                        vk.dispatch_mat_verify(
                            attn_slab, &qm, None, &self.act_buf, &self.act_buf,
                            x_v4, self.off_q + t_off * q_u, cb, q_u, 1.0, 0, 0,
                        )?;
                        vk.dispatch_mat_verify(
                            attn_slab, &km, None, &self.act_buf, &self.act_buf,
                            x_v4, self.off_k + t_off * kv_u, cb, kv_u, 1.0, 0, 0,
                        )?;
                        vk.dispatch_mat_verify(
                            attn_slab, &vm, None, &self.act_buf, &self.act_buf,
                            x_v4, self.off_v + t_off * kv_u, cb, kv_u, 1.0, 0, 0,
                        )?;
                    }
                    t_off += cb;
                }
            } else {
                let mut qkv_pre_q = false;
                if g_u > 8 {
                    if let DMat::Q4(ms) = layer.q_proj {
                        vk.prepare_batch_input(
                            &self.act_buf,
                            &self.batch_q,
                            &self.batch_m,
                            self.off_norm,
                            self.off_rot,
                            hs_u,
                            g_u,
                            0,
                            &[&ms],
                        )?;
                        qkv_pre_q = true;
                    }
                }
                Self::dispatch_mat(
                    vk, pipes, attn_slab, layer.q_proj, &self.act_buf, &self.batch_q, &self.batch_m,
                    &self.act_buf, self.off_norm, self.off_q, g_u, q_u, qkv_pre_q,
                )?;
                Self::dispatch_mat(
                    vk, pipes, attn_slab, layer.k_proj, &self.act_buf, &self.batch_q, &self.batch_m,
                    &self.act_buf, self.off_norm, self.off_k, g_u, kv_u, qkv_pre_q,
                )?;
                Self::dispatch_mat(
                    vk, pipes, attn_slab, layer.v_proj, &self.act_buf, &self.batch_q, &self.batch_m,
                    &self.act_buf, self.off_norm, self.off_v, g_u, kv_u, qkv_pre_q,
                )?;
            }
            vk.barrier();

            // 2. Q/K RMSNorm + RoPE (pos = P..P+g-1) + temporary block K/V write at kv_slot = P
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
                    kv_slot: p_ctx as u32,
                    kv_stride: kv_u,
                    pos: p_ctx as u32,
                    rope_theta: c.rope_theta,
                    eps,
                    norm_v: 0,
                },
                n_heads_u + n_kv_u,
                g_u,
                1,
            )?;
            vk.barrier();

            // 3. Bidirectional GQA-shared FlashDecoding attention over 0..P+g (no causal mask)
            let g_ratio = c.num_attention_heads / c.num_key_value_heads;
            let gh = (g_ratio as u32).min(4);
            let n_hg = ((g_ratio as u32) + gh - 1) / gh;
            let n_blocks = (total_kv + 63) / 64;
            let attn_scratch = vk.attn_scratch_buf();
            let per_split_floats = g * c.num_attention_heads * (c.head_dim + 4);
            let max_s_scratch = ((attn_scratch.size / 4) / per_split_floats).min(32) as u32;
            let max_split = vk.attn_cfg.max_split.clamp(1, 32).min(max_s_scratch);
            let n_splits = if total_kv <= vk.attn_cfg.split_min || max_split <= 1 || n_blocks <= 1 {
                1u32
            } else {
                max_split.min(n_blocks)
            };
            vk.dispatch(
                &pipes.attn,
                &[&self.act_buf, kvb, kvb, &self.act_buf, attn_scratch],
                &DSparkAttnPush {
                    n_heads: n_heads_u,
                    n_kv: n_kv_u,
                    hd: hd_u,
                    kv_stride: kv_u,
                    total_kv,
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
                g_u,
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
                        seq_len: total_kv,
                        gate_off: u32::MAX,
                        out_off: self.off_attn,
                        split_min: 0,
                        max_split: n_splits,
                        scratch_s_stride: n_splits,
                    },
                    n_heads_u,
                    g_u,
                    1,
                )?;
                vk.barrier();
            }

            // 4. o_proj
            if let DMat::Q4(om) = layer.o_proj {
                if g_u <= 16 {
                    let mut t_off = 0u32;
                    while t_off < g_u {
                        let cb = (g_u - t_off).min(8);
                        vk.dispatch_mat_verify(
                            attn_slab, &om, None, &self.act_buf, &self.act_buf,
                            (self.off_attn + t_off * q_u) / 4,
                            self.off_o + t_off * hs_u,
                            cb, hs_u, 1.0, 0, 0,
                        )?;
                        t_off += cb;
                    }
                } else {
                    vk.prepare_batch_input(
                        &self.act_buf, &self.batch_q, &self.batch_m,
                        self.off_attn, self.off_rot, q_u, g_u, 0, &[&om],
                    )?;
                    Self::dispatch_mat(
                        vk, pipes, attn_slab, layer.o_proj, &self.act_buf, &self.batch_q, &self.batch_m,
                        &self.act_buf, self.off_attn, self.off_o, g_u, hs_u, true,
                    )?;
                }
            } else {
                Self::dispatch_mat(
                    vk, pipes, attn_slab, layer.o_proj, &self.act_buf, &self.batch_q, &self.batch_m,
                    &self.act_buf, self.off_attn, self.off_o, g_u, hs_u, false,
                )?;
            }
            vk.barrier();

            // 5. Fused residual add (h += o) + post_attention_layernorm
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
                g_u,
                1,
                1,
            )?;
            vk.barrier();

            // 6. SwiGLU FFN: gate + up + SiLU
            match (layer.gate_proj, layer.up_proj) {
                (DMat::Q4(gm), DMat::Q4(um)) if g_u <= 16 => {
                    let mut t_off = 0u32;
                    while t_off < g_u {
                        let cb = (g_u - t_off).min(8);
                        vk.dispatch_mat_verify_glu(
                            mlp_gu_slab,
                            &gm,
                            &um,
                            &self.act_buf,
                            &self.act_buf,
                            (self.off_norm + t_off * hs_u) / 4,
                            self.off_mlp_act + t_off * inter_u,
                            self.off_mlp_up + t_off * inter_u,
                            cb,
                            inter_u,
                            0,
                        )?;
                        t_off += cb;
                    }
                    vk.barrier();
                }
                _ => {
                    let mut gu_pre_q = false;
                    if g_u > 8 {
                        if let DMat::Q4(ms) = layer.gate_proj {
                            vk.prepare_batch_input(
                                &self.act_buf,
                                &self.batch_q,
                                &self.batch_m,
                                self.off_norm,
                                self.off_rot,
                                hs_u,
                                g_u,
                                0,
                                &[&ms],
                            )?;
                            gu_pre_q = true;
                        }
                    }
                    Self::dispatch_mat(
                        vk, pipes, mlp_gu_slab, layer.gate_proj, &self.act_buf, &self.batch_q,
                        &self.batch_m, &self.act_buf, self.off_norm, self.off_mlp_gate, g_u,
                        inter_u, gu_pre_q,
                    )?;
                    Self::dispatch_mat(
                        vk, pipes, mlp_gu_slab, layer.up_proj, &self.act_buf, &self.batch_q,
                        &self.batch_m, &self.act_buf, self.off_norm, self.off_mlp_up, g_u,
                        inter_u, gu_pre_q,
                    )?;
                    vk.barrier();
                    let act_cnt = g_u * inter_u;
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
                        (act_cnt + 63) / 64,
                        1,
                        1,
                    )?;
                    vk.barrier();
                }
            }

            // 7. down_proj
            if let DMat::Q4(dm) = layer.down_proj {
                if g_u <= 16 {
                    let mut t_off = 0u32;
                    while t_off < g_u {
                        let cb = (g_u - t_off).min(8);
                        vk.dispatch_mat_verify(
                            mlp_down_slab, &dm, None, &self.act_buf, &self.act_buf,
                            (self.off_mlp_act + t_off * inter_u) / 4,
                            self.off_o + t_off * hs_u,
                            cb, hs_u, 1.0, 0, 0,
                        )?;
                        t_off += cb;
                    }
                } else {
                    vk.prepare_batch_input(
                        &self.act_buf, &self.batch_q, &self.batch_m,
                        self.off_mlp_act, self.off_rot, inter_u, g_u, 0, &[&dm],
                    )?;
                    Self::dispatch_mat(
                        vk, pipes, mlp_down_slab, layer.down_proj, &self.act_buf, &self.batch_q,
                        &self.batch_m, &self.act_buf, self.off_mlp_act, self.off_o, g_u, hs_u, true,
                    )?;
                }
            } else {
                Self::dispatch_mat(
                    vk, pipes, mlp_down_slab, layer.down_proj, &self.act_buf, &self.batch_q,
                    &self.batch_m, &self.act_buf, self.off_mlp_act, self.off_o, g_u, hs_u, false,
                )?;
            }
            vk.barrier();

            // 8. Fused residual add (h += o) + next layer input_layernorm (or final norm on last layer)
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
                g_u,
                1,
                1,
            )?;
            vk.barrier();
        }
        Ok(())
    }

    fn record_lm_head_cmds(&self, k_keep: usize) -> Result<(), String> {
        let vk = &self.target_model.vk;
        let hs_u = self.cfg.hidden_size as u32;
        let vocab_u = self.cfg.vocab_size as u32;
        let k_u = k_keep as u32;
        let lm_chunks = self.target_model.lm_chunks();
        let lm_had = lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
        let lm_x = if lm_had > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, k_u * hs_u, lm_had)?;
            vk.barrier();
            self.off_rot
        } else {
            self.off_norm
        };

        let mut t_off = 0u32;
        while t_off < k_u {
            let chunk_b = (k_u - t_off).min(8);
            for chunk in lm_chunks {
                vk.dispatch_mat_verify(
                    &chunk.slab,
                    &chunk.mat,
                    None,
                    &self.act_buf,
                    &self.base_logits_buf,
                    (lm_x + t_off * hs_u) / 4,
                    t_off * vocab_u + chunk.row_start,
                    chunk_b,
                    vocab_u,
                    1.0,
                    0,
                    0,
                )?;
            }
            t_off += chunk_b;
        }
        vk.barrier();
        Ok(())
    }

    fn record_markov_cmds(&self, anchor_token: u32, k_keep: usize) -> Result<(), String> {
        let vk = &self.target_model.vk;
        let pipes = self.pipes.as_ref().unwrap();
        let hs_u = self.cfg.hidden_size as u32;
        let vocab_u = self.cfg.vocab_size as u32;
        let rank_u = self.cfg.markov_rank as u32;

        for s in 0..k_keep {
            let s_u = s as u32;
            vk.dispatch(
                &pipes.markov_s1,
                &[
                    &self.base_logits_buf,
                    &self.markov_w1_slab,
                    &self.markov_w2_slab,
                    &self.act_buf,
                    &self.io_buf,
                ],
                &DSparkMarkovS1Push {
                    vocab: vocab_u,
                    hs: hs_u,
                    rank: rank_u,
                    step: s_u,
                    anchor_tok: anchor_token,
                    base_off: s_u * vocab_u,
                    h_f32_off: self.off_norm + s_u * hs_u,
                    w1_qs_word_off: self.markov_w1.qs_word_off,
                    w1_sc_word_off: self.markov_w1.sc_word_off,
                    w2_qs_word_off: self.markov_w2.qs_word_off,
                    w2_sc_word_off: self.markov_w2.sc_word_off,
                    conf_w_f32_off: self.conf_w_f32,
                    conf_b_f32_off: self.conf_b_f32,
                    s1_val_off: self.off_s1_val,
                    s1_idx_off: self.off_s1_idx,
                    tok_off: self.io_tok_u32,
                    conf_logit_off: self.io_conf_logit_f32,
                    conf_prob_off: self.io_conf_prob_f32,
                },
                MARKOV_S1_BLOCKS,
                1,
                1,
            )?;
            vk.barrier();

            vk.dispatch(
                &pipes.markov_s2,
                &[&self.act_buf, &self.io_buf],
                &DSparkMarkovS2Push {
                    n_blocks: MARKOV_S1_BLOCKS,
                    s1_val_off: self.off_s1_val,
                    s1_idx_off: self.off_s1_idx,
                    out_tok_off: self.io_tok_u32 + s_u,
                },
                1,
                1,
                1,
            )?;
            if s + 1 < k_keep {
                vk.barrier();
            }
        }
        Ok(())
    }

    fn read_io_results(
        &self,
        k_keep: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
        mut out_conf_logits: Option<&mut Vec<f32>>,
    ) {
        out_tokens.resize(k_keep, 0);
        out_confidence.resize(k_keep, 0.0);
        unsafe {
            let tok_src = (self.io_buf.mapped as *const u32).add(self.io_tok_u32 as usize);
            ptr::copy_nonoverlapping(tok_src, out_tokens.as_mut_ptr(), k_keep);
            let prob_src = (self.io_buf.mapped as *const f32).add(self.io_conf_prob_f32 as usize);
            ptr::copy_nonoverlapping(prob_src, out_confidence.as_mut_ptr(), k_keep);
            if let Some(cl) = out_conf_logits.as_deref_mut() {
                cl.resize(k_keep, 0.0);
                let l_src = (self.io_buf.mapped as *const f32).add(self.io_conf_logit_f32 as usize);
                ptr::copy_nonoverlapping(l_src, cl.as_mut_ptr(), k_keep);
            }
        }
    }

    fn draft_impl(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
        out_conf_logits: Option<&mut Vec<f32>>,
        mut out_base_logits: Option<&mut Vec<f32>>,
    ) -> Result<(), String> {
        let g = self.cfg.block_size;
        let k_keep = k_max.min(g);
        out_tokens.clear();
        out_confidence.clear();
        if k_keep == 0 {
            return Ok(());
        }
        self.ensure_ctx_kv_allocated()?;

        let p_after_pending = self.ctx_len();
        if p_after_pending + g > self.kv_cap {
            return Err(format!(
                "DSparkVulkanDrafter context full: P={} + g={} > kv_cap={}",
                p_after_pending, g, self.kv_cap
            ));
        }

        let hs = self.cfg.hidden_size;
        self.target_model.weights.lookup_row_f32(
            "token_embd.weight",
            anchor_token as usize,
            &mut self.anchor_emb_tmp,
        )?;
        unsafe {
            ptr::copy_nonoverlapping(
                self.anchor_emb_tmp.as_ptr() as *const u8,
                self.io_buf.mapped.add(self.io_anchor_f32 as usize * 4),
                hs * 4,
            );
        }

        let vk = Arc::clone(&self.target_model.vk);
        // If gathered rows exist alongside a pending target slice (or exceed one chunk), flush the
        // gathered buffer first; otherwise fuse <= MAX_AUX_CHUNK gathered rows directly into draft().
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
        let base_stage = if out_base_logits.is_some() {
            Some(vk.alloc_buffer(k_keep * self.cfg.vocab_size * 4, true)?)
        } else {
            None
        };

        // ONE single Vulkan command buffer submission for pending context update + 5 layers + lm_head + Markov walk!
        let rec_res = (|| -> Result<(), String> {
            vk.begin_batch()?;
            if let Some((start_pos, count, handle, byte_offset, buf_size)) = pending {
                self.record_ingest_device_cmds(start_pos, count, handle, byte_offset, buf_size)?;
            }
            self.record_block_layers_cmds(p_after_pending)?;
            self.record_lm_head_cmds(k_keep)?;
            if let Some(bs) = base_stage.as_ref() {
                vk.barrier_transfer();
                vk.cmd_copy(
                    &self.base_logits_buf,
                    0,
                    bs,
                    0,
                    k_keep * self.cfg.vocab_size * 4,
                );
            }
            self.record_markov_cmds(anchor_token, k_keep)?;
            vk.submit_and_wait()
        })();

        if let Err(e) = rec_res {
            if let Some(bs) = base_stage {
                vk.free_buffer(bs);
            }
            return Err(e);
        }

        if let Some((start_pos, count, _, _, _)) = pending {
            self.ctx_len = start_pos + count;
        }

        self.read_io_results(k_keep, out_tokens, out_confidence, out_conf_logits);
        if let (Some(bl), Some(bs)) = (out_base_logits.as_deref_mut(), base_stage) {
            let n = k_keep * self.cfg.vocab_size;
            bl.resize(n, 0.0);
            unsafe {
                ptr::copy_nonoverlapping(bs.mapped as *const f32, bl.as_mut_ptr(), n);
            }
            vk.free_buffer(bs);
        }
        Ok(())
    }
}

impl AuxHiddenSink for DSparkVulkanDrafter {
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
            AuxHiddenChunk::DeviceBuffer { handle, byte_offset, dtype } => {
                if dtype != AuxHiddenDtype::F32 {
                    return Err(format!("DSparkVulkanDrafter expects F32 device aux, got {dtype:?}"));
                }
                self.ingest_aux_device(start_pos, count, handle, byte_offset)
            }
            AuxHiddenChunk::HostF32(slice) => self.ingest_aux_host(start_pos, count, slice),
        }
    }

    fn rollback(&mut self, pos: usize) {
        DSparkVulkanDrafter::rollback(self, pos);
    }
}

impl Drop for DSparkVulkanDrafter {
    fn drop(&mut self) {
        let vk = &self.target_model.vk;
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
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
            std::mem::replace(&mut self.markov_w1_slab, z()),
            std::mem::replace(&mut self.markov_w2_slab, z()),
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
        if let Some(b) = self.aux_upload_buf.take() {
            vk.free_buffer(b);
        }
        if let Some(b) = self.aux_gather_buf.take() {
            vk.free_buffer(b);
        }
    }
}
