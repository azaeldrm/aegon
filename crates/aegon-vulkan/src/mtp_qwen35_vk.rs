//! GPU Vulkan Compute Qwen3.5 MTP drafter (`Qwen3_5MultiTokenPredictor`).
//!
//! Architecture: one full-attention decoder layer with its own Q8_G32 KV cache on the GPU,
//! taking `fc(concat(rmsnorm(embed(tok)), rmsnorm(hidden)))`, followed by the target's existing
//! `lm_head` matrix on rows `0..shortlist_n` (plus an optional gathered extra set of token IDs
//! seen in the prompt and output).
//!
//! All `k` draft steps — plus any pending committed `(token, hidden)` pairs from the previous
//! verify round — execute inside ONE Vulkan command buffer submission on the target session's
//! `VkContext`, reading back only `k` token IDs and top-1 softmax probabilities.

use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use aegon_core::config::Qwen35Config;
use aegon_core::mtp::{MtpDrafter, MtpQuantFormat};
use aegon_core::mtp_weights::SafetensorsFile;
use aegon_core::quant::f16_to_f32;
use aegon_cpu::mtp_qwen35::{FastQwen35MtpDrafter, Qwen35MtpConfig};

use crate::ops::{
    AttnQ8Push, F32GemvPush, MtpEmbedFetchPush, MtpExtraHeadPush, MtpQ8GemmPush,
    MtpQ8GemvGluPush, MtpQ8GemvPush, MtpShortlistS1Push, MtpShortlistS2Push, Q8MatLoc,
    QkNormRopeQ8Push, RmsNormBatchPush, RmsNormFusePush, RmsNormPush, SlabBuilder,
};
use crate::qwen35_vk::Qwen35VulkanModel;
use crate::vk::{MatKind, MatSlice, MixedLmHeadChunk, VkBuf, VkContext, VkPipelineObj};

const SPV_MTP_EMBED_FETCH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_embed_fetch.spv"));
const SPV_MTP_Q8_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_q8_gemv.spv"));
const SPV_MTP_Q8_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_q8_gemm.spv"));
const SPV_MTP_Q8_GEMV_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_q8_gemv_glu.spv"));
const SPV_MTP_EXTRA_HEAD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_extra_head.spv"));
const SPV_MTP_SHORTLIST_S1: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_shortlist_s1.spv"));
const SPV_MTP_SHORTLIST_S2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_shortlist_s2.spv"));

const MAX_DRAFT_K: usize = 16;
const BATCH_CHUNK_CAP: usize = 64;
const MAX_EXTRA_SHORTLIST: usize = 2048;
const SHORTLIST_REDUCE_BLOCKS: u32 = 64;

/// Runtime configuration for `Qwen35MtpVulkanDrafter` (quantization, shortlist size, extra gathered set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35MtpGpuConfig {
    pub quant_fmt: MtpQuantFormat,
    pub shortlist_n: usize,
    pub use_extra_shortlist: bool,
}

impl Qwen35MtpGpuConfig {
    /// Recommended defaults by expected phone tok/s (at ~50 GB/s DRAM bandwidth):
    /// - 2B (`hidden_size <= 2048`): `Q8_G32 + 64K + extra` (67.9 MiB VRAM, best tok/s & acceptance).
    /// - 4B (`hidden_size > 2048`): `Q4_G32 + 64K + extra` (74.3 MiB VRAM, beats Q8 on expected tok/s
    ///   while saving 57.5 MiB and staying within ~1.0 pp of CPU K=3 acceptance).
    pub const DEFAULT_SHORTLIST_N: usize = 65_536;
    pub const DEFAULT_USE_EXTRA: bool = true;

    pub fn default_config() -> Self {
        Self::default_for_hidden(2048)
    }

    pub fn default_for_hidden(hidden_size: usize) -> Self {
        let quant_fmt = if hidden_size > 2048 {
            MtpQuantFormat::Q4G32
        } else {
            MtpQuantFormat::Q8G32
        };
        Self {
            quant_fmt,
            shortlist_n: Self::DEFAULT_SHORTLIST_N,
            use_extra_shortlist: Self::DEFAULT_USE_EXTRA,
        }
    }

    /// Parse overrides from `AEGON_MTP_QWEN_QUANT` (`q4|q8|q4_mse`),
    /// `AEGON_MTP_SHORTLIST` (positive integer rows), and `AEGON_MTP_EXTRA_HEAD` (`0|1`),
    /// starting from [`Self::default_for_hidden`].
    pub fn from_env_for_hidden(hidden_size: usize) -> Result<Self, String> {
        let mut cfg = Self::default_for_hidden(hidden_size);
        if let Ok(v) = std::env::var("AEGON_MTP_QWEN_QUANT") {
            let s = v.trim().to_ascii_lowercase();
            if !s.is_empty() {
                cfg.quant_fmt = match s.as_str() {
                    "q8" | "q8_g32" => MtpQuantFormat::Q8G32,
                    "q4" | "q4_g32" => MtpQuantFormat::Q4G32,
                    "q4_mse" | "q4_g32_mse" => MtpQuantFormat::Q4G32Mse,
                    other => {
                        return Err(format!(
                            "invalid AEGON_MTP_QWEN_QUANT='{other}' (expected 'q4', 'q8', or 'q4_mse')"
                        ));
                    }
                };
            }
        }
        if let Ok(v) = std::env::var("AEGON_MTP_SHORTLIST") {
            let s = v.trim();
            if !s.is_empty() {
                let n: usize = s.parse().map_err(|_| {
                    format!("invalid AEGON_MTP_SHORTLIST='{s}' (expected positive integer)")
                })?;
                if n == 0 {
                    return Err("AEGON_MTP_SHORTLIST must be > 0".into());
                }
                cfg.shortlist_n = n;
            }
        }
        if let Ok(v) = std::env::var("AEGON_MTP_EXTRA_HEAD") {
            let s = v.trim().to_ascii_lowercase();
            if !s.is_empty() {
                cfg.use_extra_shortlist = match s.as_str() {
                    "1" | "true" | "yes" | "on" => true,
                    "0" | "false" | "no" | "off" => false,
                    other => {
                        return Err(format!(
                            "invalid AEGON_MTP_EXTRA_HEAD='{other}' (expected '0' or '1')"
                        ));
                    }
                };
            }
        }
        Ok(cfg)
    }

    pub fn from_env() -> Result<Self, String> {
        Self::from_env_for_hidden(2048)
    }
}

/// Source for the target model's tied token embedding + `lm_head` matrix on the GPU.
pub enum Qwen35TargetHeadGpu {
    /// Directly borrow the target `Qwen35VulkanModel::lm_chunks()` (0 extra VRAM).
    TargetModel(Arc<Qwen35VulkanModel>),
    /// Standalone quantized chunks (for phone benchmarks & quant-format tests).
    OwnedChunks(Vec<MixedLmHeadChunk>),
    /// Standalone F32 table `[vocab, hidden_size]` (for synthetic GPU vs CPU tests).
    OwnedF32 {
        buf: VkBuf,
        vocab: u32,
        cols: u32,
    },
}

#[derive(Clone, Copy)]
enum MtpMatLoc {
    Q8(Q8MatLoc),
    Q4(MatSlice),
}

struct Qwen35MtpPipelines {
    embed_fetch: VkPipelineObj,
    q8_gemv_narrow: VkPipelineObj,
    q8_gemv_wide: VkPipelineObj,
    q8_gemm: VkPipelineObj,
    q8_gemv_glu_silu: VkPipelineObj,
    extra_head: VkPipelineObj,
    shortlist_s1: VkPipelineObj,
    shortlist_s2: VkPipelineObj,
}

impl Qwen35MtpPipelines {
    fn create(vk: &VkContext) -> Result<Self, String> {
        Ok(Self {
            embed_fetch: vk.create_compute_pipeline(
                SPV_MTP_EMBED_FETCH,
                3,
                std::mem::size_of::<MtpEmbedFetchPush>() as u32,
            )?,
            q8_gemv_narrow: vk.create_compute_pipeline_spec(
                SPV_MTP_Q8_GEMV,
                3,
                std::mem::size_of::<MtpQ8GemvPush>() as u32,
                &[0u32],
            )?,
            q8_gemv_wide: vk.create_compute_pipeline_spec(
                SPV_MTP_Q8_GEMV,
                3,
                std::mem::size_of::<MtpQ8GemvPush>() as u32,
                &[1u32],
            )?,
            q8_gemm: vk.create_compute_pipeline(
                SPV_MTP_Q8_GEMM,
                3,
                std::mem::size_of::<MtpQ8GemmPush>() as u32,
            )?,
            q8_gemv_glu_silu: vk.create_compute_pipeline_spec(
                SPV_MTP_Q8_GEMV_GLU,
                3,
                std::mem::size_of::<MtpQ8GemvGluPush>() as u32,
                &[1u32],
            )?,
            extra_head: vk.create_compute_pipeline(
                SPV_MTP_EXTRA_HEAD,
                4,
                std::mem::size_of::<MtpExtraHeadPush>() as u32,
            )?,
            shortlist_s1: vk.create_compute_pipeline(
                SPV_MTP_SHORTLIST_S1,
                3,
                std::mem::size_of::<MtpShortlistS1Push>() as u32,
            )?,
            shortlist_s2: vk.create_compute_pipeline(
                SPV_MTP_SHORTLIST_S2,
                2,
                std::mem::size_of::<MtpShortlistS2Push>() as u32,
            )?,
        })
    }

    fn destroy(self, vk: &VkContext) {
        vk.destroy_compute_pipeline(self.embed_fetch);
        vk.destroy_compute_pipeline(self.q8_gemv_narrow);
        vk.destroy_compute_pipeline(self.q8_gemv_wide);
        vk.destroy_compute_pipeline(self.q8_gemm);
        vk.destroy_compute_pipeline(self.q8_gemv_glu_silu);
        vk.destroy_compute_pipeline(self.extra_head);
        vk.destroy_compute_pipeline(self.shortlist_s1);
        vk.destroy_compute_pipeline(self.shortlist_s2);
    }
}

#[inline]
fn mat_kind_code(k: MatKind) -> u32 {
    match k {
        MatKind::Q4G32 => 0,
        MatKind::Q3G32 => 1,
        MatKind::Q2G32 => 2,
        MatKind::Q2G64 => 3,
    }
}

fn read_zero_centered_norm_ref(
    st: &SafetensorsFile,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let mut w = st.read_f32_checked_ref(name, &[expected_len])?;
    for v in &mut w {
        *v += 1.0;
    }
    Ok(w)
}

fn push_mtp_matrix(
    sb: &mut SlabBuilder,
    st: &SafetensorsFile,
    name: &str,
    rows: usize,
    cols: usize,
    fmt: MtpQuantFormat,
    n_thr: usize,
) -> Result<MtpMatLoc, String> {
    match fmt {
        MtpQuantFormat::Q8G32 => {
            let bytes = st.quantize_tensor_q8_g32(name, rows, cols, n_thr)?;
            Ok(MtpMatLoc::Q8(sb.push_q8_soa_bytes(&bytes, rows, cols)))
        }
        MtpQuantFormat::Q4G32 | MtpQuantFormat::Q4G32Mse => {
            let mse = fmt == MtpQuantFormat::Q4G32Mse;
            let bytes = st.quantize_tensor_q4_g32(name, rows, cols, mse, n_thr)?;
            let loc = sb.push_q4_soa_bytes(&bytes, rows, cols);
            Ok(MtpMatLoc::Q4(MatSlice::from_q4(loc)))
        }
    }
}

/// GPU Vulkan implementation of Qwen3.5's single-layer MTP drafter with its own Q8_G32 KV cache.
pub struct Qwen35MtpVulkanDrafter {
    pub cfg: Qwen35MtpConfig,
    pub quant_fmt: MtpQuantFormat,
    pub shortlist_n: usize,
    pub use_extra_shortlist: bool,
    pub confidence_threshold: f32,
    pub max_ctx: usize,

    vk: Arc<VkContext>,
    pipes: Option<Qwen35MtpPipelines>,
    draft_dir: Option<PathBuf>,
    head_gpu: Qwen35TargetHeadGpu,

    // Weight slabs (split into attn + mlp so every buffer stays strictly < 80 MiB on Adreno)
    attn_slab: VkBuf,
    mlp_slab: VkBuf,
    weight_bytes: usize,

    // Norms inside attn_slab (pre_fc_norm_embedding and pre_fc_norm_hidden are contiguous!)
    pre_fc_norms_f32: u32,
    input_layernorm_f32: u32,
    q_norm_f32: u32,
    k_norm_f32: u32,
    post_attention_layernorm_f32: u32,
    norm_f32: u32,

    // Linear layers
    fc: MtpMatLoc,
    q_proj: MtpMatLoc,
    k_proj: MtpMatLoc,
    v_proj: MtpMatLoc,
    o_proj: MtpMatLoc,
    gate_proj: MtpMatLoc,
    up_proj: MtpMatLoc,
    down_proj: MtpMatLoc,

    // Own Q8_G32 KV cache on the GPU
    kv_buf: VkBuf,
    kv_k_q8_off: u32,
    kv_k_sc_off: u32,
    kv_v_q8_off: u32,
    kv_v_sc_off: u32,
    gpu_kv_len: usize,
    rope_offset: usize,

    // Deferred commit queue (batched directly into the next draft() command buffer submit)
    pending_tokens: Vec<u32>,
    pending_hiddens: Vec<f32>,

    // Optional gathered extra token IDs >= shortlist_n seen in prompt/output
    extra_ids: Vec<u32>,
    extra_ids_dirty: bool,

    // Device scratch & logits buffers + host-visible I/O staging buffer
    act_buf: VkBuf,
    logits_buf: VkBuf,
    logits_cap: usize,
    io_buf: VkBuf,

    // Element (f32 / u32) offsets inside act_buf
    off_concat_in: u32,
    off_concat_out: u32,
    off_x: u32,
    off_norm: u32,
    off_k: u32,
    off_v: u32,
    off_q_gate: u32,
    off_q: u32,
    off_gate: u32,
    off_attn_out: u32,
    off_o: u32,
    off_mlp: u32,
    off_mlp_tmp: u32,
    off_rot: u32,
    off_commit_toks: u32,
    off_tok_buf: u32,
    off_out_ids: u32,
    off_out_probs: u32,
    off_extra_ids: u32,
    off_part_max: u32,
    off_part_tok: u32,
    off_part_sum: u32,

    // Element (f32 / u32) offsets inside io_buf
    io_commit_h: u32,
    io_commit_toks: u32,
    io_hidden_in: u32,
    io_tok_in: u32,
    io_extra_ids: u32,
    io_out_ids: u32,
    io_out_probs: u32,
    io_hidden_out: u32,

    last_profile: Option<(f64, Vec<(&'static str, f64)>)>,
}

unsafe impl Send for Qwen35MtpVulkanDrafter {}

impl Qwen35MtpVulkanDrafter {
    /// Load and validate a GPU Qwen3.5 MTP drafter attached to a target `Qwen35VulkanModel`.
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        model: Arc<Qwen35VulkanModel>,
        gpu_cfg: Qwen35MtpGpuConfig,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        if !model.cfg.tie_word_embeddings {
            return Err(
                "Qwen35MtpVulkanDrafter requires tied target embeddings (tie_word_embeddings=true)"
                    .into(),
            );
        }
        let cfg = Qwen35MtpConfig::from_file(dir.join("config.json"))?;
        Self::validate_against_target(&cfg, &model.cfg)?;
        let vk = Arc::clone(&model.vk);
        let st = SafetensorsFile::open(dir.join("mtp.safetensors"))?;
        let mut d = Self::from_parts(
            vk,
            cfg,
            &st,
            Qwen35TargetHeadGpu::TargetModel(model),
            gpu_cfg,
            max_ctx,
            num_threads,
        )?;
        d.draft_dir = Some(dir.to_path_buf());
        Ok(d)
    }

    pub fn validate_against_target(
        cfg: &Qwen35MtpConfig,
        target: &Qwen35Config,
    ) -> Result<(), String> {
        FastQwen35MtpDrafter::validate_against_target(cfg, target)
    }

    /// Construct from parsed config, safetensors, GPU target head source, and runtime options.
    pub fn from_parts(
        vk: Arc<VkContext>,
        cfg: Qwen35MtpConfig,
        st: &SafetensorsFile,
        head_gpu: Qwen35TargetHeadGpu,
        gpu_cfg: Qwen35MtpGpuConfig,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let n_thr = num_threads.max(1);
        let eff_shortlist = gpu_cfg.shortlist_n.min(cfg.vocab_size).max(1);

        if h % 32 != 0 || inter % 32 != 0 {
            return Err(format!(
                "Qwen35MtpVulkanDrafter requires hidden({h}) and inter({inter}) multiples of 32"
            ));
        }
        if hd < 64 || hd % 64 != 0 || kv_dim % 64 != 0 {
            return Err(format!(
                "Qwen35MtpVulkanDrafter requires head_dim({hd}) and kv_dim({kv_dim}) multiples of 64"
            ));
        }
        if max_ctx == 0 {
            return Err("Qwen35MtpVulkanDrafter requires max_ctx > 0".into());
        }

        let pipes = Qwen35MtpPipelines::create(&vk)?;

        // 1. Pack norms + attention/fc weights into attn_slab (< 55 MiB even for 4B Q8).
        let mut attn_sb = SlabBuilder::new();
        let pre_e = read_zero_centered_norm_ref(st, "mtp.pre_fc_norm_embedding.weight", h)?;
        let pre_h = read_zero_centered_norm_ref(st, "mtp.pre_fc_norm_hidden.weight", h)?;
        let mut pre_both = Vec::with_capacity(2 * h);
        pre_both.extend_from_slice(&pre_e);
        pre_both.extend_from_slice(&pre_h);
        let pre_fc_norms_f32 = attn_sb.push_f32_slice(&pre_both);

        let in_norm =
            read_zero_centered_norm_ref(st, "mtp.layers.0.input_layernorm.weight", h)?;
        let input_layernorm_f32 = attn_sb.push_f32_slice(&in_norm);
        let q_norm_v =
            read_zero_centered_norm_ref(st, "mtp.layers.0.self_attn.q_norm.weight", hd)?;
        let q_norm_f32 = attn_sb.push_f32_slice(&q_norm_v);
        let k_norm_v =
            read_zero_centered_norm_ref(st, "mtp.layers.0.self_attn.k_norm.weight", hd)?;
        let k_norm_f32 = attn_sb.push_f32_slice(&k_norm_v);
        let post_attn =
            read_zero_centered_norm_ref(st, "mtp.layers.0.post_attention_layernorm.weight", h)?;
        let post_attention_layernorm_f32 = attn_sb.push_f32_slice(&post_attn);
        let final_norm = read_zero_centered_norm_ref(st, "mtp.norm.weight", h)?;
        let norm_f32 = attn_sb.push_f32_slice(&final_norm);

        let fmt = gpu_cfg.quant_fmt;
        let fc = push_mtp_matrix(&mut attn_sb, st, "mtp.fc.weight", h, 2 * h, fmt, n_thr)?;
        let q_proj = push_mtp_matrix(
            &mut attn_sb,
            st,
            "mtp.layers.0.self_attn.q_proj.weight",
            q_dim * 2,
            h,
            fmt,
            n_thr,
        )?;
        let k_proj = push_mtp_matrix(
            &mut attn_sb,
            st,
            "mtp.layers.0.self_attn.k_proj.weight",
            kv_dim,
            h,
            fmt,
            n_thr,
        )?;
        let v_proj = push_mtp_matrix(
            &mut attn_sb,
            st,
            "mtp.layers.0.self_attn.v_proj.weight",
            kv_dim,
            h,
            fmt,
            n_thr,
        )?;
        let o_proj = push_mtp_matrix(
            &mut attn_sb,
            st,
            "mtp.layers.0.self_attn.o_proj.weight",
            h,
            q_dim,
            fmt,
            n_thr,
        )?;
        let attn_bytes = attn_sb.data.len();
        let attn_slab = attn_sb.upload(&vk)?;

        // 2. Pack SwiGLU MLP weights into mlp_slab (< 75 MiB even for 4B Q8).
        let mut mlp_sb = SlabBuilder::new();
        let gate_proj = push_mtp_matrix(
            &mut mlp_sb,
            st,
            "mtp.layers.0.mlp.gate_proj.weight",
            inter,
            h,
            fmt,
            n_thr,
        )?;
        let up_proj = push_mtp_matrix(
            &mut mlp_sb,
            st,
            "mtp.layers.0.mlp.up_proj.weight",
            inter,
            h,
            fmt,
            n_thr,
        )?;
        let down_proj = push_mtp_matrix(
            &mut mlp_sb,
            st,
            "mtp.layers.0.mlp.down_proj.weight",
            h,
            inter,
            fmt,
            n_thr,
        )?;
        let mlp_bytes = mlp_sb.data.len();
        let mlp_slab = mlp_sb.upload(&vk)?;
        let weight_bytes = attn_bytes + mlp_bytes;

        // 3. Allocate MTP's own Q8_G32 KV cache buffer.
        let kv_q8_words = max_ctx * (kv_dim / 4);
        let kv_sc_words = max_ctx * (kv_dim / 64);
        let kv_k_q8_off = 0u32;
        let kv_k_sc_off = kv_q8_words as u32;
        let kv_v_q8_off = kv_k_sc_off + kv_sc_words as u32;
        let kv_v_sc_off = kv_v_q8_off + kv_q8_words as u32;
        let kv_total_bytes = (kv_v_sc_off as usize + kv_sc_words) * 4;
        let kv_buf = vk.alloc_buffer(kv_total_bytes.max(256), vk.is_uma)?;
        if vk.is_uma {
            unsafe { ptr::write_bytes(kv_buf.mapped, 0, kv_total_bytes) };
        } else {
            vk.fill_zero_sync(&[(&kv_buf, kv_total_bytes)])?;
        }

        // 4. Allocate device scratch (sized for BATCH_CHUNK_CAP batched commits + B=1 draft step).
        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_concat_in = cur;
        cur = align16(cur + (BATCH_CHUNK_CAP * 2 * h) as u32);
        let off_concat_out = cur;
        cur = align16(cur + (BATCH_CHUNK_CAP * 2 * h) as u32);
        let off_x = cur;
        cur = align16(cur + (BATCH_CHUNK_CAP * h) as u32);
        let off_norm = cur;
        cur = align16(cur + (BATCH_CHUNK_CAP * h) as u32);
        let off_k = cur;
        cur = align16(cur + (BATCH_CHUNK_CAP * kv_dim) as u32);
        let off_v = cur;
        cur = align16(cur + (BATCH_CHUNK_CAP * kv_dim) as u32);

        let off_q_gate = cur;
        cur = align16(cur + (q_dim * 2) as u32);
        let off_q = cur;
        cur = align16(cur + q_dim as u32);
        let off_gate = cur;
        cur = align16(cur + q_dim as u32);
        let off_attn_out = cur;
        cur = align16(cur + q_dim as u32);
        let off_o = cur;
        cur = align16(cur + h as u32);
        let off_mlp = cur;
        cur = align16(cur + inter as u32);
        let off_mlp_tmp = cur;
        cur = align16(cur + inter as u32);
        let off_rot = cur;
        cur = align16(cur + h as u32);

        let off_commit_toks = cur;
        cur = align16(cur + BATCH_CHUNK_CAP as u32);
        let off_tok_buf = cur;
        cur = align16(cur + (MAX_DRAFT_K + 1).max(16) as u32);
        let off_out_ids = cur;
        cur = align16(cur + MAX_DRAFT_K.max(16) as u32);
        let off_out_probs = cur;
        cur = align16(cur + MAX_DRAFT_K.max(16) as u32);
        let off_extra_ids = cur;
        cur = align16(cur + MAX_EXTRA_SHORTLIST as u32);
        let off_part_max = cur;
        cur = align16(cur + SHORTLIST_REDUCE_BLOCKS);
        let off_part_tok = cur;
        cur = align16(cur + SHORTLIST_REDUCE_BLOCKS);
        let off_part_sum = cur;
        cur = align16(cur + SHORTLIST_REDUCE_BLOCKS);
        let act_buf = vk.alloc_buffer(cur as usize * 4, false)?;

        let logits_cap = eff_shortlist + MAX_EXTRA_SHORTLIST;
        let logits_buf = vk.alloc_buffer((logits_cap * 4).max(256), false)?;

        // 5. Allocate host-visible I/O staging buffer.
        let io_commit_h = 0u32;
        let io_commit_toks = align16(io_commit_h + (BATCH_CHUNK_CAP * h) as u32);
        let io_hidden_in = align16(io_commit_toks + BATCH_CHUNK_CAP as u32);
        let io_tok_in = align16(io_hidden_in + h as u32);
        let io_extra_ids = align16(io_tok_in + 16);
        let io_out_ids = align16(io_extra_ids + MAX_EXTRA_SHORTLIST as u32);
        let io_out_probs = align16(io_out_ids + MAX_DRAFT_K.max(16) as u32);
        let io_hidden_out = align16(io_out_probs + MAX_DRAFT_K.max(16) as u32);
        let io_total = align16(io_hidden_out + h as u32) as usize;
        let io_buf = vk.alloc_buffer(io_total * 4, true)?;

        Ok(Self {
            cfg,
            quant_fmt: fmt,
            shortlist_n: eff_shortlist,
            use_extra_shortlist: gpu_cfg.use_extra_shortlist,
            confidence_threshold: 0.0,
            max_ctx,
            vk,
            pipes: Some(pipes),
            draft_dir: None,
            head_gpu,
            attn_slab,
            mlp_slab,
            weight_bytes,
            pre_fc_norms_f32,
            input_layernorm_f32,
            q_norm_f32,
            k_norm_f32,
            post_attention_layernorm_f32,
            norm_f32,
            fc,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            kv_buf,
            kv_k_q8_off,
            kv_k_sc_off,
            kv_v_q8_off,
            kv_v_sc_off,
            gpu_kv_len: 0,
            rope_offset: 1,
            pending_tokens: Vec::with_capacity(16),
            pending_hiddens: Vec::with_capacity(16 * h),
            extra_ids: Vec::with_capacity(MAX_EXTRA_SHORTLIST),
            extra_ids_dirty: false,
            act_buf,
            logits_buf,
            logits_cap,
            io_buf,
            off_concat_in,
            off_concat_out,
            off_x,
            off_norm,
            off_k,
            off_v,
            off_q_gate,
            off_q,
            off_gate,
            off_attn_out,
            off_o,
            off_mlp,
            off_mlp_tmp,
            off_rot,
            off_commit_toks,
            off_tok_buf,
            off_out_ids,
            off_out_probs,
            off_extra_ids,
            off_part_max,
            off_part_tok,
            off_part_sum,
            io_commit_h,
            io_commit_toks,
            io_hidden_in,
            io_tok_in,
            io_extra_ids,
            io_out_ids,
            io_out_probs,
            io_hidden_out,
            last_profile: None,
        })
    }

    /// Logical committed KV length (includes pending commits not yet flushed to GPU).
    #[inline]
    pub fn kv_len(&self) -> usize {
        self.gpu_kv_len + self.pending_tokens.len()
    }

    /// KV slots already written to GPU `kv_buf`.
    #[inline]
    pub fn gpu_kv_len(&self) -> usize {
        self.gpu_kv_len
    }

    #[inline]
    pub fn rope_offset(&self) -> usize {
        self.rope_offset
    }

    pub fn draft_dir(&self) -> Option<&Path> {
        self.draft_dir.as_deref()
    }

    pub fn extra_ids(&self) -> &[u32] {
        &self.extra_ids
    }

    /// Device memory occupied by the drafter's quantized linear weights and norms.
    pub fn weight_vram_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Device memory occupied by the drafter's own Q8_G32 KV cache.
    pub fn kv_vram_bytes(&self) -> usize {
        self.kv_buf.size
    }

    /// Total device + scratch VRAM allocated by the GPU drafter (excluding target model buffers).
    pub fn total_vram_bytes(&self) -> usize {
        self.attn_slab.size
            + self.mlp_slab.size
            + self.kv_buf.size
            + self.act_buf.size
            + self.logits_buf.size
            + self.io_buf.size
    }

    /// Estimated weight + shortlist head DRAM bytes read per drafted token (excluding tiny KV/scratch).
    pub fn estimated_bytes_per_token(&self) -> usize {
        let h = self.cfg.hidden_size;
        let head_row_bytes = match &self.head_gpu {
            Qwen35TargetHeadGpu::TargetModel(m) => {
                m.lm_chunks().first().map(|c| Self::row_bytes(c.mat.kind, h)).unwrap_or(h * 4)
            }
            Qwen35TargetHeadGpu::OwnedChunks(chunks) => {
                chunks.first().map(|c| Self::row_bytes(c.mat.kind, h)).unwrap_or(h * 4)
            }
            Qwen35TargetHeadGpu::OwnedF32 { .. } => h * 4,
        };
        let n_extra = if self.use_extra_shortlist {
            self.extra_ids.len()
        } else {
            0
        };
        self.weight_bytes + (self.shortlist_n + n_extra) * head_row_bytes
    }

    fn row_bytes(kind: MatKind, cols: usize) -> usize {
        match kind {
            MatKind::Q4G32 => (cols / 2) + (cols / 32) * 2,
            MatKind::Q3G32 => (cols / 4) + (cols / 8) + (cols / 32) * 2,
            MatKind::Q2G32 => (cols / 4) + (cols / 32) * 2,
            MatKind::Q2G64 => (cols / 4) + (cols / 64) * 2,
        }
    }

    /// Last GPU timestamp breakdown collected when `AEGON_VK_PROFILE=1` (total ms, per-stage ms).
    pub fn last_profile(&self) -> Option<&(f64, Vec<(&'static str, f64)>)> {
        self.last_profile.as_ref()
    }

    /// Change the active head prefix size (`shortlist_n <= vocab_size`) and reallocate `logits_buf` if needed.
    pub fn set_shortlist_n(&mut self, n: usize) -> Result<(), String> {
        let eff = n.min(self.cfg.vocab_size).max(1);
        self.shortlist_n = eff;
        self.extra_ids.clear();
        self.extra_ids_dirty = true;
        let need = eff + MAX_EXTRA_SHORTLIST;
        if need > self.logits_cap {
            let new_buf = self.vk.alloc_buffer(need * 4, false)?;
            let old = std::mem::replace(&mut self.logits_buf, new_buf);
            if old.buffer != 0 {
                self.vk.free_buffer(old);
            }
            self.logits_cap = need;
        }
        Ok(())
    }

    pub fn set_use_extra_shortlist(&mut self, enable: bool) {
        self.use_extra_shortlist = enable;
    }

    #[inline]
    pub fn record_history_token(&mut self, tok: u32) {
        if !self.use_extra_shortlist {
            return;
        }
        if (tok as usize) >= self.shortlist_n
            && (tok as usize) < self.cfg.vocab_size
            && self.extra_ids.len() < MAX_EXTRA_SHORTLIST
            && !self.extra_ids.contains(&tok)
        {
            self.extra_ids.push(tok);
            self.extra_ids_dirty = true;
        }
    }

    /// Batched prompt fill from a trailing window `[first_pos, first_pos + window_tokens.len())`
    /// matching `FastQwen35MtpDrafter::prefill_prompt_window`.
    ///
    /// Runs up to 256 prompt pairs in ONE Vulkan command buffer submit (chunked by 64 inside the
    /// command buffer with a transient staging upload when `n_pairs > 64`).
    pub fn prefill_prompt_window(
        &mut self,
        all_prompt_tokens: &[u32],
        first_pos: usize,
        window_tokens: &[u32],
        window_hiddens: &[f32],
        reset_history: bool,
    ) -> Result<(), String> {
        let l = window_tokens.len();
        let h = self.cfg.hidden_size;
        if window_hiddens.len() != l * h {
            return Err(format!(
                "Qwen35MtpVulkanDrafter::prefill_prompt_window: window_hiddens len {} != {} * {h}",
                window_hiddens.len(),
                l
            ));
        }
        self.gpu_kv_len = 0;
        self.pending_tokens.clear();
        self.pending_hiddens.clear();
        if reset_history {
            self.extra_ids.clear();
            self.extra_ids_dirty = true;
        }
        for &tok in all_prompt_tokens {
            self.record_history_token(tok);
        }
        if l <= 1 {
            self.rope_offset = (first_pos + l).max(1);
            return Ok(());
        }
        let n_pairs = l - 1;
        if n_pairs > self.max_ctx {
            return Err(format!(
                "Qwen35MtpVulkanDrafter::prefill_prompt_window: n_pairs ({n_pairs}) > max_ctx ({})",
                self.max_ctx
            ));
        }
        self.rope_offset = first_pos + 1;
        let pair_tokens = &window_tokens[1..l];
        let pair_hiddens = &window_hiddens[..n_pairs * h];
        self.run_append_kv_submit(pair_tokens, pair_hiddens)
    }

    /// Convenience batched prompt fill matching `FastQwen35MtpDrafter::prefill_prompt`.
    pub fn prefill_prompt(
        &mut self,
        prompt_tokens: &[u32],
        prompt_hiddens: &[f32],
        max_window: usize,
    ) -> Result<(), String> {
        let l = prompt_tokens.len();
        let h = self.cfg.hidden_size;
        if prompt_hiddens.len() != l * h {
            return Err(format!(
                "Qwen35MtpVulkanDrafter::prefill_prompt: prompt_hiddens len {} != {} * {h}",
                prompt_hiddens.len(),
                l
            ));
        }
        self.reset();
        for &tok in prompt_tokens {
            self.record_history_token(tok);
        }
        if l <= 1 || max_window == 0 {
            self.rope_offset = l.max(1);
            return Ok(());
        }
        let n_pairs = l - 1;
        let start = n_pairs.saturating_sub(max_window);
        self.rope_offset = start + 1;
        let pair_tokens = &prompt_tokens[start + 1..l];
        let pair_hiddens = &prompt_hiddens[start * h..n_pairs * h];
        self.run_append_kv_submit(pair_tokens, pair_hiddens)
    }

    /// Flush any queued `commit` pairs onto GPU `kv_buf` immediately (used by tests / state checks;
    /// normal decode never needs to call this because `draft()` batches pending commits directly).
    pub fn flush_pending(&mut self) -> Result<(), String> {
        if self.pending_tokens.is_empty() {
            return Ok(());
        }
        let toks = std::mem::take(&mut self.pending_tokens);
        let hids = std::mem::take(&mut self.pending_hiddens);
        let res = self.run_append_kv_submit(&toks, &hids);
        if res.is_err() {
            self.pending_tokens = toks;
            self.pending_hiddens = hids;
        }
        res
    }

    /// Read back active GPU KV cache `[0..gpu_kv_len]` dequantized to f32 (for testing & parity checks).
    pub fn read_kv_f32(&mut self, out_k: &mut Vec<f32>, out_v: &mut Vec<f32>) -> Result<(), String> {
        self.flush_pending()?;
        let n = self.gpu_kv_len;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        out_k.clear();
        out_v.clear();
        if n == 0 {
            return Ok(());
        }
        let q8_stride = kv_dim / 4;
        let sc_stride = kv_dim / 64;
        let k_q8_bytes = n * q8_stride * 4;
        let k_sc_bytes = n * sc_stride * 4;
        let total_bytes = 2 * (k_q8_bytes + k_sc_bytes);
        let mut raw = vec![0u8; total_bytes];

        if self.vk.is_uma {
            unsafe {
                let base = self.kv_buf.mapped as *const u8;
                ptr::copy_nonoverlapping(
                    base.add(self.kv_k_q8_off as usize * 4),
                    raw.as_mut_ptr(),
                    k_q8_bytes,
                );
                ptr::copy_nonoverlapping(
                    base.add(self.kv_k_sc_off as usize * 4),
                    raw.as_mut_ptr().add(k_q8_bytes),
                    k_sc_bytes,
                );
                ptr::copy_nonoverlapping(
                    base.add(self.kv_v_q8_off as usize * 4),
                    raw.as_mut_ptr().add(k_q8_bytes + k_sc_bytes),
                    k_q8_bytes,
                );
                ptr::copy_nonoverlapping(
                    base.add(self.kv_v_sc_off as usize * 4),
                    raw.as_mut_ptr().add(2 * k_q8_bytes + k_sc_bytes),
                    k_sc_bytes,
                );
            }
        } else {
            let staging = self.vk.alloc_buffer(total_bytes.max(256), true)?;
            self.vk.begin_batch()?;
            self.vk
                .cmd_copy(&self.kv_buf, self.kv_k_q8_off as usize * 4, &staging, 0, k_q8_bytes);
            self.vk.cmd_copy(
                &self.kv_buf,
                self.kv_k_sc_off as usize * 4,
                &staging,
                k_q8_bytes,
                k_sc_bytes,
            );
            self.vk.cmd_copy(
                &self.kv_buf,
                self.kv_v_q8_off as usize * 4,
                &staging,
                k_q8_bytes + k_sc_bytes,
                k_q8_bytes,
            );
            self.vk.cmd_copy(
                &self.kv_buf,
                self.kv_v_sc_off as usize * 4,
                &staging,
                2 * k_q8_bytes + k_sc_bytes,
                k_sc_bytes,
            );
            let res = self.vk.submit_and_wait();
            if res.is_ok() {
                unsafe { ptr::copy_nonoverlapping(staging.mapped, raw.as_mut_ptr(), total_bytes) };
            }
            self.vk.free_buffer(staging);
            res?;
        }

        let words: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let k_q8_w = &words[0..n * q8_stride];
        let k_sc_w = &words[n * q8_stride..n * q8_stride + n * sc_stride];
        let v_base = n * (q8_stride + sc_stride);
        let v_q8_w = &words[v_base..v_base + n * q8_stride];
        let v_sc_w = &words[v_base + n * q8_stride..v_base + n * (q8_stride + sc_stride)];

        let decode_q8 = |q8_w: &[u32], sc_w: &[u32], dst: &mut Vec<f32>| {
            dst.resize(n * kv_dim, 0.0);
            let n_grp = kv_dim / 32;
            for slot in 0..n {
                for g in 0..n_grp {
                    let sw = sc_w[slot * sc_stride + (g / 2)];
                    let h16 = if (g & 1) == 0 {
                        (sw & 0xFFFF) as u16
                    } else {
                        (sw >> 16) as u16
                    };
                    let amax = f16_to_f32(h16);
                    for wi in 0..8 {
                        let w = q8_w[slot * q8_stride + g * 8 + wi];
                        for b in 0..4 {
                            let q = ((w >> (b * 8)) & 0xFF) as u8 as i8;
                            let val = (q as f32 / 127.0).clamp(-1.0, 1.0) * amax;
                            dst[slot * kv_dim + g * 32 + wi * 4 + b] = val;
                        }
                    }
                }
            }
        };
        decode_q8(k_q8_w, k_sc_w, out_k);
        decode_q8(v_q8_w, v_sc_w, out_v);
        Ok(())
    }

    /// Compare live GPU KV state (`kv_len`, `rope_offset`, `extra_ids`, and dequantized KV slots)
    /// against another `Qwen35MtpVulkanDrafter`.
    pub fn state_equals(&mut self, other: &mut Self) -> Result<bool, String> {
        self.flush_pending()?;
        other.flush_pending()?;
        if self.gpu_kv_len != other.gpu_kv_len || self.rope_offset != other.rope_offset {
            return Ok(false);
        }
        let mut a_ids = self.extra_ids.clone();
        let mut b_ids = other.extra_ids.clone();
        a_ids.sort_unstable();
        b_ids.sort_unstable();
        if a_ids != b_ids {
            return Ok(false);
        }
        let (mut ak, mut av, mut bk, mut bv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        self.read_kv_f32(&mut ak, &mut av)?;
        other.read_kv_f32(&mut bk, &mut bv)?;
        Ok(ak == bk && av == bv)
    }

    fn dispatch_mat(
        &self,
        slab: &VkBuf,
        mat: MtpMatLoc,
        x_f32_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
    ) -> Result<(), String> {
        let pipes = self.pipes.as_ref().unwrap();
        match mat {
            MtpMatLoc::Q8(m) => {
                if batch == 1 {
                    let push = MtpQ8GemvPush {
                        rows: m.rows,
                        cols: m.cols,
                        qs_word_off: m.qs_word_off,
                        sc_word_off: m.sc_word_off,
                        x_vec4_off: x_f32_off >> 2,
                        y_f32_off,
                    };
                    if m.cols <= 512 {
                        self.vk.dispatch(
                            &pipes.q8_gemv_narrow,
                            &[slab, &self.act_buf, &self.act_buf],
                            &push,
                            (m.rows + 7) / 8,
                            1,
                            1,
                        )
                    } else {
                        self.vk.dispatch(
                            &pipes.q8_gemv_wide,
                            &[slab, &self.act_buf, &self.act_buf],
                            &push,
                            (m.rows + 1) / 2,
                            1,
                            1,
                        )
                    }
                } else {
                    let push = MtpQ8GemmPush {
                        rows: m.rows,
                        cols: m.cols,
                        qs_word_off: m.qs_word_off,
                        sc_word_off: m.sc_word_off,
                        x_vec4_off: x_f32_off >> 2,
                        y_f32_off,
                        batch,
                        y_row_stride,
                    };
                    self.vk.dispatch(
                        &pipes.q8_gemm,
                        &[slab, &self.act_buf, &self.act_buf],
                        &push,
                        (m.rows + 1) / 2,
                        (batch + 3) / 4,
                        1,
                    )
                }
            }
            MtpMatLoc::Q4(m) => self.vk.dispatch_mat_verify(
                slab,
                &m,
                None,
                &self.act_buf,
                &self.act_buf,
                x_f32_off >> 2,
                y_f32_off,
                batch,
                y_row_stride,
                1.0,
                0,
                0,
            ),
        }
    }

    fn dispatch_target_embed(
        &self,
        tok_idx: u32,
        dst_off: u32,
        dst_stride: u32,
        batch: u32,
        known_tok: Option<u32>,
    ) -> Result<(), String> {
        let pipes = self.pipes.as_ref().unwrap();
        let h = self.cfg.hidden_size as u32;
        let gx = (h + 63) / 64;

        let dispatch_chunks = |chunks: &[MixedLmHeadChunk]| -> Result<(), String> {
            let had_log2 = chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
            for c in chunks {
                if let Some(tok) = known_tok {
                    if tok < c.row_start || tok >= c.row_start + c.mat.rows {
                        continue;
                    }
                }
                let push = MtpEmbedFetchPush {
                    tok_idx,
                    row_start: c.row_start,
                    rows: c.mat.rows,
                    cols: c.mat.cols,
                    qs_word_off: c.mat.qs_word_off,
                    hi1_word_off: c.mat.hi1_word_off,
                    sc_word_off: c.mat.sc_word_off,
                    dst_off,
                    kind: mat_kind_code(c.mat.kind),
                    scale: 1.0,
                    dst_stride,
                };
                self.vk.dispatch(
                    &pipes.embed_fetch,
                    &[&c.slab, &self.act_buf, &self.act_buf],
                    &push,
                    gx,
                    batch,
                    1,
                )?;
            }
            if had_log2 > 0 {
                self.vk.barrier();
                let stride = if dst_stride != 0 { dst_stride } else { h };
                if batch == 1 || stride == h {
                    self.vk.cmd_fwht(
                        &self.act_buf,
                        &self.act_buf,
                        dst_off,
                        dst_off,
                        batch * h,
                        had_log2,
                    )?;
                } else {
                    for t in 0..batch {
                        let off = dst_off + t * stride;
                        self.vk
                            .cmd_fwht(&self.act_buf, &self.act_buf, off, off, h, had_log2)?;
                    }
                }
            }
            Ok(())
        };

        match &self.head_gpu {
            Qwen35TargetHeadGpu::TargetModel(m) => dispatch_chunks(m.lm_chunks()),
            Qwen35TargetHeadGpu::OwnedChunks(chunks) => dispatch_chunks(chunks),
            Qwen35TargetHeadGpu::OwnedF32 { buf, vocab, cols } => {
                let push = MtpEmbedFetchPush {
                    tok_idx,
                    row_start: 0,
                    rows: *vocab,
                    cols: *cols,
                    qs_word_off: 0,
                    hi1_word_off: 0,
                    sc_word_off: 0,
                    dst_off,
                    kind: 4,
                    scale: 1.0,
                    dst_stride,
                };
                self.vk.dispatch(
                    &pipes.embed_fetch,
                    &[buf, &self.act_buf, &self.act_buf],
                    &push,
                    (*cols + 63) / 64,
                    batch,
                    1,
                )
            }
        }
    }

    fn dispatch_lm_head_shortlist(
        &self,
        hidden_f32_off: u32,
        n_extra: u32,
    ) -> Result<(), String> {
        let pipes = self.pipes.as_ref().unwrap();
        let h = self.cfg.hidden_size as u32;
        let prefix_n = self.shortlist_n as u32;

        let dispatch_chunks = |chunks: &[MixedLmHeadChunk]| -> Result<(), String> {
            let had_log2 = chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
            let lm_x = if had_log2 > 0 {
                self.vk.cmd_fwht(
                    &self.act_buf,
                    &self.act_buf,
                    hidden_f32_off,
                    self.off_rot,
                    h,
                    had_log2,
                )?;
                self.vk.barrier();
                self.off_rot
            } else {
                hidden_f32_off
            };

            // Contiguous prefix rows [0 .. prefix_n) via single-token FP32-activation GEMV
            // (avoids per-step dp4a activation quant dispatch/barrier and preserves full FP32 logit precision).
            for c in chunks {
                if c.row_start >= prefix_n {
                    continue;
                }
                let take = (prefix_n - c.row_start).min(c.mat.rows);
                self.vk.dispatch_mat_gemv(
                    &c.slab,
                    &c.mat,
                    Some(take),
                    &self.act_buf,
                    &self.logits_buf,
                    lm_x >> 2,
                    c.row_start,
                    1.0,
                    0,
                )?;
            }

            // Optional gathered extra rows (>= prefix_n seen in prompt/output).
            if n_extra > 0 {
                for c in chunks {
                    if c.row_start + c.mat.rows <= prefix_n {
                        continue;
                    }
                    let push = MtpExtraHeadPush {
                        n_extra,
                        row_start: c.row_start,
                        rows: c.mat.rows,
                        cols: c.mat.cols,
                        qs_word_off: c.mat.qs_word_off,
                        hi1_word_off: c.mat.hi1_word_off,
                        sc_word_off: c.mat.sc_word_off,
                        extra_ids_off: self.off_extra_ids,
                        x_vec4_off: lm_x >> 2,
                        out_logits_off: prefix_n,
                        kind: mat_kind_code(c.mat.kind),
                    };
                    self.vk.dispatch(
                        &pipes.extra_head,
                        &[&c.slab, &self.act_buf, &self.act_buf, &self.logits_buf],
                        &push,
                        n_extra,
                        1,
                        1,
                    )?;
                }
            }
            Ok(())
        };

        match &self.head_gpu {
            Qwen35TargetHeadGpu::TargetModel(m) => dispatch_chunks(m.lm_chunks()),
            Qwen35TargetHeadGpu::OwnedChunks(chunks) => dispatch_chunks(chunks),
            Qwen35TargetHeadGpu::OwnedF32 { buf, vocab, cols } => {
                let take = prefix_n.min(*vocab);
                self.vk.dispatch(
                    &self.vk.p_f32_gemv,
                    &[buf, &self.act_buf, &self.logits_buf],
                    &F32GemvPush {
                        rows: take,
                        cols: *cols,
                        w_vec4_off: 0,
                        x_vec4_off: hidden_f32_off >> 2,
                        y_f32_off: 0,
                    },
                    take,
                    1,
                    1,
                )?;
                if n_extra > 0 {
                    let push = MtpExtraHeadPush {
                        n_extra,
                        row_start: 0,
                        rows: *vocab,
                        cols: *cols,
                        qs_word_off: 0,
                        hi1_word_off: 0,
                        sc_word_off: 0,
                        extra_ids_off: self.off_extra_ids,
                        x_vec4_off: hidden_f32_off >> 2,
                        out_logits_off: prefix_n,
                        kind: 4,
                    };
                    self.vk.dispatch(
                        &pipes.extra_head,
                        &[buf, &self.act_buf, &self.act_buf, &self.logits_buf],
                        &push,
                        n_extra,
                        1,
                        1,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Record a batched KV-only append chunk (`1..=BATCH_CHUNK_CAP` pairs) into the currently open
    /// command buffer. Reads tokens from `src_buf[src_toks_byte_off..]` and hiddens from
    /// `src_buf[src_hids_byte_off..]`, writing K & V into `self.kv_buf` at `start_slot..+batch`.
    fn record_append_kv_chunk(
        &self,
        src_buf: &VkBuf,
        src_toks_byte_off: usize,
        src_hids_byte_off: usize,
        batch: usize,
        start_slot: usize,
        start_rope_pos: usize,
    ) -> Result<(), String> {
        debug_assert!(batch >= 1 && batch <= BATCH_CHUNK_CAP);
        let vk = &self.vk;
        let h = self.cfg.hidden_size;
        let h_u = h as u32;
        let b_u = batch as u32;
        let n_kv = self.cfg.num_key_value_heads as u32;
        let hd = self.cfg.head_dim as u32;
        let kv_dim = n_kv * hd;
        let eps = self.cfg.rms_norm_eps;

        vk.cmd_copy(
            src_buf,
            src_toks_byte_off,
            &self.act_buf,
            self.off_commit_toks as usize * 4,
            batch * 4,
        );
        for t in 0..batch {
            vk.cmd_copy(
                src_buf,
                src_hids_byte_off + t * h * 4,
                &self.act_buf,
                (self.off_concat_in as usize + t * 2 * h + h) * 4,
                h * 4,
            );
        }
        vk.barrier_transfer();

        self.dispatch_target_embed(self.off_commit_toks, self.off_concat_in, 2 * h_u, b_u, None)?;
        vk.barrier();

        // Pre-FC RMSNorms on [embed, hidden] for all `batch` pairs in one dispatch.
        vk.dispatch(
            &vk.p_rmsnorm_batch,
            &[&self.act_buf, &self.attn_slab, &self.act_buf],
            &RmsNormBatchPush {
                group_size: h_u,
                tok_stride: 2 * h_u,
                x_off: self.off_concat_in,
                w_off: self.pre_fc_norms_f32,
                y_off: self.off_concat_out,
                eps,
            },
            2,
            b_u,
            1,
        )?;
        vk.barrier();

        self.dispatch_mat(
            &self.attn_slab,
            self.fc,
            self.off_concat_out,
            self.off_x,
            b_u,
            h_u,
        )?;
        vk.barrier();

        vk.dispatch(
            &vk.p_rmsnorm,
            &[&self.act_buf, &self.attn_slab, &self.act_buf],
            &RmsNormPush {
                group_size: h_u,
                x_off: self.off_x,
                w_off: self.input_layernorm_f32 | 0x8000_0000,
                y_off: self.off_norm,
                eps,
            },
            b_u,
            1,
            1,
        )?;
        vk.barrier();

        self.dispatch_mat(
            &self.attn_slab,
            self.k_proj,
            self.off_norm,
            self.off_k,
            b_u,
            kv_dim,
        )?;
        self.dispatch_mat(
            &self.attn_slab,
            self.v_proj,
            self.off_norm,
            self.off_v,
            b_u,
            kv_dim,
        )?;
        vk.barrier();

        // K-norm + partial RoPE + Q8_G32 KV write only (n_heads = 0 skips Q completely).
        vk.dispatch(
            &vk.p_qknorm_rope_q8,
            &[&self.act_buf, &self.attn_slab, &self.act_buf, &self.kv_buf],
            &QkNormRopeQ8Push {
                n_heads: 0,
                n_kv,
                hd,
                rope_angles: (self.cfg.rotary_dim / 2) as u32,
                rope_pair_stride: (self.cfg.rotary_dim / 2) as u32,
                rope_denom: self.cfg.rotary_dim as u32,
                q_in_off: 0,
                k_in_off: self.off_k,
                v_in_off: self.off_v,
                q_out_off: 0,
                gate_out_off: u32::MAX,
                q_norm_off: self.q_norm_f32,
                k_norm_off: self.k_norm_f32,
                kv_k_q8_off: self.kv_k_q8_off,
                kv_k_sc_off: self.kv_k_sc_off,
                kv_v_q8_off: self.kv_v_q8_off,
                kv_v_sc_off: self.kv_v_sc_off,
                kv_slot: start_slot as u32,
                kv_stride: kv_dim,
                pos: start_rope_pos as u32,
                rope_theta: self.cfg.rope_theta,
                eps,
                norm_v: 0,
            },
            n_kv,
            b_u,
            1,
        )?;
        vk.barrier();
        Ok(())
    }

    /// Submit one batched KV-only fill for `tokens.len()` pairs in ONE command buffer submit.
    fn run_append_kv_submit(&mut self, tokens: &[u32], hiddens: &[f32]) -> Result<(), String> {
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        if hiddens.len() != n * h {
            return Err(format!(
                "Qwen35MtpVulkanDrafter::append_kv: hiddens len {} != {} * {h}",
                hiddens.len(),
                n
            ));
        }
        if self.gpu_kv_len + n > self.max_ctx {
            return Err(format!(
                "Qwen35MtpVulkanDrafter KV cache full ({} + {} > max_ctx={})",
                self.gpu_kv_len, n, self.max_ctx
            ));
        }

        let start_slot = self.gpu_kv_len;
        let start_rope_pos = self.rope_offset + start_slot;

        if n <= BATCH_CHUNK_CAP {
            unsafe {
                ptr::copy_nonoverlapping(
                    tokens.as_ptr(),
                    (self.io_buf.mapped as *mut u32).add(self.io_commit_toks as usize),
                    n,
                );
                ptr::copy_nonoverlapping(
                    hiddens.as_ptr(),
                    (self.io_buf.mapped as *mut f32).add(self.io_commit_h as usize),
                    n * h,
                );
            }
            self.vk.begin_batch()?;
            self.record_append_kv_chunk(
                &self.io_buf,
                self.io_commit_toks as usize * 4,
                self.io_commit_h as usize * 4,
                n,
                start_slot,
                start_rope_pos,
            )?;
            self.vk.submit_and_wait()?;
        } else {
            // Allocate one transient host-visible staging buffer so the entire 256-token prompt
            // fill executes in ONE Vulkan command buffer submit (in chunks of BATCH_CHUNK_CAP).
            let toks_bytes = ((n * 4) + 63) & !63;
            let hids_bytes = n * h * 4;
            let staging = self.vk.alloc_buffer(toks_bytes + hids_bytes, true)?;
            unsafe {
                ptr::copy_nonoverlapping(tokens.as_ptr(), staging.mapped as *mut u32, n);
                ptr::copy_nonoverlapping(
                    hiddens.as_ptr(),
                    staging.mapped.add(toks_bytes) as *mut f32,
                    n * h,
                );
            }
            let res = (|| -> Result<(), String> {
                self.vk.begin_batch()?;
                let mut off = 0usize;
                while off < n {
                    let take = BATCH_CHUNK_CAP.min(n - off);
                    self.record_append_kv_chunk(
                        &staging,
                        off * 4,
                        toks_bytes + off * h * 4,
                        take,
                        start_slot + off,
                        start_rope_pos + off,
                    )?;
                    off += take;
                }
                self.vk.submit_and_wait()
            })();
            self.vk.free_buffer(staging);
            res?;
        }

        self.gpu_kv_len += n;
        Ok(())
    }

    /// Run any queued `commit` pairs + `k_max` draft steps in ONE Vulkan command buffer submission,
    /// optionally copying out the final step's post-`mtp.norm` hidden state (for tests).
    pub fn draft_with_hidden(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
        mut out_last_next_hidden: Option<&mut [f32]>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        if k_max == 0 {
            return Ok(());
        }
        if k_max > MAX_DRAFT_K {
            return Err(format!(
                "Qwen35MtpVulkanDrafter::draft: k_max ({k_max}) exceeds MAX_DRAFT_K ({MAX_DRAFT_K})"
            ));
        }
        let h = self.cfg.hidden_size;
        if last_hidden.len() != h {
            return Err(format!(
                "Qwen35MtpVulkanDrafter::draft: last_hidden len {} != hidden_size {h}",
                last_hidden.len()
            ));
        }
        if let Some(ref nh) = out_last_next_hidden {
            if nh.len() != h {
                return Err(format!(
                    "Qwen35MtpVulkanDrafter::draft: out_last_next_hidden len {} != {h}",
                    nh.len()
                ));
            }
        }

        self.record_history_token(last_token);

        // If pending commits exceed BATCH_CHUNK_CAP (e.g. a very long multi-turn prefill), flush
        // the leading excess first so the remaining <= BATCH_CHUNK_CAP batch into this submit.
        if self.pending_tokens.len() > BATCH_CHUNK_CAP {
            let excess = self.pending_tokens.len() - BATCH_CHUNK_CAP;
            let ex_toks: Vec<u32> = self.pending_tokens.drain(..excess).collect();
            let ex_hids: Vec<f32> = self.pending_hiddens.drain(..excess * h).collect();
            self.run_append_kv_submit(&ex_toks, &ex_hids)?;
        }

        let n_pending = self.pending_tokens.len();
        let base_kv_len = self.gpu_kv_len + n_pending;
        if base_kv_len + k_max > self.max_ctx {
            return Err(format!(
                "Qwen35MtpVulkanDrafter KV cache full ({base_kv_len} + {k_max} > max_ctx={})",
                self.max_ctx
            ));
        }

        let n_extra = if self.use_extra_shortlist {
            self.extra_ids.len() as u32
        } else {
            0u32
        };
        let upload_extra = n_extra > 0 && self.extra_ids_dirty;

        // Populate host-visible io_buf BEFORE begin_batch().
        unsafe {
            if n_pending > 0 {
                ptr::copy_nonoverlapping(
                    self.pending_tokens.as_ptr(),
                    (self.io_buf.mapped as *mut u32).add(self.io_commit_toks as usize),
                    n_pending,
                );
                ptr::copy_nonoverlapping(
                    self.pending_hiddens.as_ptr(),
                    (self.io_buf.mapped as *mut f32).add(self.io_commit_h as usize),
                    n_pending * h,
                );
            }
            ptr::copy_nonoverlapping(
                last_hidden.as_ptr(),
                (self.io_buf.mapped as *mut f32).add(self.io_hidden_in as usize),
                h,
            );
            *(self.io_buf.mapped as *mut u32).add(self.io_tok_in as usize) = last_token;
            if upload_extra {
                ptr::copy_nonoverlapping(
                    self.extra_ids.as_ptr(),
                    (self.io_buf.mapped as *mut u32).add(self.io_extra_ids as usize),
                    n_extra as usize,
                );
            }
        }

        let vk = &self.vk;
        let pipes = self.pipes.as_ref().unwrap();
        let prof = vk.is_profiling();
        let h_u = h as u32;
        let inter_u = self.cfg.intermediate_size as u32;
        let n_heads = self.cfg.num_attention_heads as u32;
        let n_kv = self.cfg.num_key_value_heads as u32;
        let hd = self.cfg.head_dim as u32;
        let kv_dim = n_kv * hd;
        let eps = self.cfg.rms_norm_eps;
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let prefix_n = self.shortlist_n as u32;
        let total_head_rows = prefix_n + n_extra;
        let red_blocks = ((total_head_rows + 63) / 64).min(SHORTLIST_REDUCE_BLOCKS).max(1);

        vk.begin_batch()?;
        if prof {
            vk.prof_begin();
        }

        // 0. Upload extra shortlist IDs (only when new IDs >= shortlist_n arrived).
        if upload_extra {
            vk.cmd_copy(
                &self.io_buf,
                self.io_extra_ids as usize * 4,
                &self.act_buf,
                self.off_extra_ids as usize * 4,
                n_extra as usize * 4,
            );
        }

        // 1. Batched pending commits right inside this draft submission (zero separate submit!).
        if n_pending > 0 {
            self.record_append_kv_chunk(
                &self.io_buf,
                self.io_commit_toks as usize * 4,
                self.io_commit_h as usize * 4,
                n_pending,
                self.gpu_kv_len,
                self.rope_offset + self.gpu_kv_len,
            )?;
            if prof {
                vk.prof_mark("mtp_commit");
            }
        }

        // 2. Stage initial hidden state into act_buf[off_concat_in + H] and initial token into off_tok_buf.
        // Placed AFTER pending commits so record_append_kv_chunk never aliases off_concat_in.
        vk.cmd_copy(
            &self.io_buf,
            self.io_hidden_in as usize * 4,
            &self.act_buf,
            (self.off_concat_in as usize + h) * 4,
            h * 4,
        );
        vk.cmd_copy(
            &self.io_buf,
            self.io_tok_in as usize * 4,
            &self.act_buf,
            self.off_tok_buf as usize * 4,
            4,
        );
        vk.barrier_transfer();

        for step in 0..k_max as u32 {
            let cur_slot = base_kv_len as u32 + step;
            let cur_rope_pos = self.rope_offset as u32 + cur_slot;

            // A. Fetch target embedding for tok_buf[step] into act_buf[off_concat_in..+H].
            let known = if step == 0 { Some(last_token) } else { None };
            self.dispatch_target_embed(self.off_tok_buf + step, self.off_concat_in, 0, 1, known)?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_embed");
            }

            // B. Pre-FC RMSNorms on [embed, cur_h] -> off_concat_out -> fc -> off_x -> input_layernorm -> off_norm.
            vk.dispatch(
                &vk.p_rmsnorm_batch,
                &[&self.act_buf, &self.attn_slab, &self.act_buf],
                &RmsNormBatchPush {
                    group_size: h_u,
                    tok_stride: 2 * h_u,
                    x_off: self.off_concat_in,
                    w_off: self.pre_fc_norms_f32,
                    y_off: self.off_concat_out,
                    eps,
                },
                2,
                1,
                1,
            )?;
            vk.barrier();
            self.dispatch_mat(
                &self.attn_slab,
                self.fc,
                self.off_concat_out,
                self.off_x,
                1,
                h_u,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &self.attn_slab, &self.act_buf],
                &RmsNormPush {
                    group_size: h_u,
                    x_off: self.off_x,
                    w_off: self.input_layernorm_f32 | 0x8000_0000,
                    y_off: self.off_norm,
                    eps,
                },
                1,
                1,
                1,
            )?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_fc");
            }

            // C. Q/K/V projections + Q/K RMSNorm + partial RoPE + Q8_G32 KV write.
            self.dispatch_mat(
                &self.attn_slab,
                self.q_proj,
                self.off_norm,
                self.off_q_gate,
                1,
                n_heads * hd * 2,
            )?;
            self.dispatch_mat(
                &self.attn_slab,
                self.k_proj,
                self.off_norm,
                self.off_k,
                1,
                kv_dim,
            )?;
            self.dispatch_mat(
                &self.attn_slab,
                self.v_proj,
                self.off_norm,
                self.off_v,
                1,
                kv_dim,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_qknorm_rope_q8,
                &[&self.act_buf, &self.attn_slab, &self.act_buf, &self.kv_buf],
                &QkNormRopeQ8Push {
                    n_heads,
                    n_kv,
                    hd,
                    rope_angles: (self.cfg.rotary_dim / 2) as u32,
                    rope_pair_stride: (self.cfg.rotary_dim / 2) as u32,
                    rope_denom: self.cfg.rotary_dim as u32,
                    q_in_off: self.off_q_gate,
                    k_in_off: self.off_k,
                    v_in_off: self.off_v,
                    q_out_off: self.off_q,
                    gate_out_off: self.off_gate,
                    q_norm_off: self.q_norm_f32,
                    k_norm_off: self.k_norm_f32,
                    kv_k_q8_off: self.kv_k_q8_off,
                    kv_k_sc_off: self.kv_k_sc_off,
                    kv_v_q8_off: self.kv_v_q8_off,
                    kv_v_sc_off: self.kv_v_sc_off,
                    kv_slot: cur_slot,
                    kv_stride: kv_dim,
                    pos: cur_rope_pos,
                    rope_theta: self.cfg.rope_theta,
                    eps,
                    norm_v: 0,
                },
                n_heads + n_kv,
                1,
                1,
            )?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_qkv");
            }

            // D. Causal GQA with sigmoid output gate over MTP's own Q8_G32 KV cache.
            vk.dispatch_attn_q8(
                &self.act_buf,
                &self.kv_buf,
                &self.act_buf,
                &self.act_buf,
                &AttnQ8Push {
                    n_heads,
                    n_kv,
                    hd,
                    kv_stride: kv_dim,
                    kv_cap: self.max_ctx as u32,
                    is_sliding: 0,
                    start_pos: 0,
                    seq_len: cur_slot + 1,
                    q_off: self.off_q,
                    k_q8_off: self.kv_k_q8_off,
                    k_sc_off: self.kv_k_sc_off,
                    v_q8_off: self.kv_v_q8_off,
                    v_sc_off: self.kv_v_sc_off,
                    gate_off: self.off_gate,
                    out_off: self.off_attn_out,
                    scale: attn_scale,
                },
                1,
                None,
            )?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_attn");
            }

            // E. o_proj + fused (x += o) + post_attention_layernorm -> off_norm.
            self.dispatch_mat(
                &self.attn_slab,
                self.o_proj,
                self.off_attn_out,
                self.off_o,
                1,
                h_u,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, &self.attn_slab, &self.attn_slab],
                &RmsNormFusePush {
                    group_size: h_u,
                    x_off: self.off_o,
                    h_off: self.off_x,
                    y_off: self.off_norm,
                    w1_off: u32::MAX,
                    w2_off: self.post_attention_layernorm_f32,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                1,
                1,
                1,
            )?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_o_proj");
            }

            // F. Fused SwiGLU MLP + down_proj + fused (x += down) + mtp.norm -> off_concat_in + H.
            match (self.gate_proj, self.up_proj) {
                (MtpMatLoc::Q8(g), MtpMatLoc::Q8(u)) => {
                    vk.dispatch(
                        &pipes.q8_gemv_glu_silu,
                        &[&self.mlp_slab, &self.act_buf, &self.act_buf],
                        &MtpQ8GemvGluPush {
                            rows: g.rows,
                            cols: g.cols,
                            g_qs_word_off: g.qs_word_off,
                            g_sc_word_off: g.sc_word_off,
                            u_qs_word_off: u.qs_word_off,
                            u_sc_word_off: u.sc_word_off,
                            x_vec4_off: self.off_norm >> 2,
                            y_f32_off: self.off_mlp,
                        },
                        (g.rows + 7) / 8,
                        1,
                        1,
                    )?;
                }
                (MtpMatLoc::Q4(g), MtpMatLoc::Q4(u)) => {
                    vk.dispatch_mat_verify_glu(
                        &self.mlp_slab,
                        &g,
                        &u,
                        &self.act_buf,
                        &self.act_buf,
                        self.off_norm >> 2,
                        self.off_mlp,
                        self.off_mlp_tmp,
                        1,
                        inter_u,
                        0, // SiLU
                    )?;
                }
                _ => unreachable!("gate_proj and up_proj always share quant format"),
            }
            vk.barrier();
            self.dispatch_mat(
                &self.mlp_slab,
                self.down_proj,
                self.off_mlp,
                self.off_o,
                1,
                h_u,
            )?;
            vk.barrier();
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, &self.attn_slab, &self.attn_slab],
                &RmsNormFusePush {
                    group_size: h_u,
                    x_off: self.off_o,
                    h_off: self.off_x,
                    y_off: self.off_concat_in + h_u,
                    w1_off: u32::MAX,
                    w2_off: self.norm_f32,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                1,
                1,
                1,
            )?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_mlp");
            }

            // G. Target lm_head shortlist [0..prefix_n) + optional gathered extra_ids.
            self.dispatch_lm_head_shortlist(self.off_concat_in + h_u, n_extra)?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_head");
            }

            // H. 2-stage deterministic argmax + online top-1 softmax probability.
            vk.dispatch(
                &pipes.shortlist_s1,
                &[&self.logits_buf, &self.act_buf, &self.act_buf],
                &MtpShortlistS1Push {
                    prefix_n,
                    n_extra,
                    logits_off: 0,
                    extra_ids_off: self.off_extra_ids,
                    part_max_off: self.off_part_max,
                    part_tok_off: self.off_part_tok,
                    part_sum_off: self.off_part_sum,
                    num_blocks: red_blocks,
                },
                red_blocks,
                1,
                1,
            )?;
            vk.barrier();
            vk.dispatch(
                &pipes.shortlist_s2,
                &[&self.act_buf, &self.act_buf],
                &MtpShortlistS2Push {
                    num_blocks: red_blocks,
                    part_max_off: self.off_part_max,
                    part_tok_off: self.off_part_tok,
                    part_sum_off: self.off_part_sum,
                    tok_buf_off: self.off_tok_buf,
                    out_ids_off: self.off_out_ids,
                    out_probs_off: self.off_out_probs,
                    step,
                },
                1,
                1,
                1,
            )?;
            if step + 1 < k_max as u32 {
                vk.barrier();
            }
            if prof {
                vk.prof_mark("mtp_argmax");
            }
        }

        // 3. Read back only k token IDs + k probabilities (and optional final hidden state).
        vk.barrier_transfer();
        vk.cmd_copy(
            &self.act_buf,
            self.off_out_ids as usize * 4,
            &self.io_buf,
            self.io_out_ids as usize * 4,
            k_max * 4,
        );
        vk.cmd_copy(
            &self.act_buf,
            self.off_out_probs as usize * 4,
            &self.io_buf,
            self.io_out_probs as usize * 4,
            k_max * 4,
        );
        if out_last_next_hidden.is_some() {
            vk.cmd_copy(
                &self.act_buf,
                (self.off_concat_in as usize + h) * 4,
                &self.io_buf,
                self.io_hidden_out as usize * 4,
                h * 4,
            );
        }
        vk.submit_and_wait()?;

        if prof {
            self.last_profile = vk.prof_collect_ms();
        }

        // Pending commits + step 0 ground-truth slot are now committed on GPU; speculative
        // slots 1..k_max are discarded automatically (matching FastQwen35MtpDrafter::draft).
        self.pending_tokens.clear();
        self.pending_hiddens.clear();
        self.gpu_kv_len = base_kv_len + 1;
        if upload_extra {
            self.extra_ids_dirty = false;
        }

        let thresh = self.confidence_threshold;
        unsafe {
            let ids_ptr = (self.io_buf.mapped as *const u32).add(self.io_out_ids as usize);
            let probs_ptr = (self.io_buf.mapped as *const f32).add(self.io_out_probs as usize);
            for i in 0..k_max {
                let id = *ids_ptr.add(i);
                let prob = *probs_ptr.add(i);
                out_tokens.push(id);
                out_confidence.push(prob);
                if thresh > 0.0 && prob < thresh {
                    break;
                }
            }
            if let Some(nh) = out_last_next_hidden.as_deref_mut() {
                let h_ptr = (self.io_buf.mapped as *const f32).add(self.io_hidden_out as usize);
                ptr::copy_nonoverlapping(h_ptr, nh.as_mut_ptr(), h);
            }
        }
        Ok(())
    }
}

impl MtpDrafter for Qwen35MtpVulkanDrafter {
    fn draft(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.draft_with_hidden(
            last_token,
            last_hidden,
            k_max,
            out_tokens,
            out_confidence,
            None,
        )
    }

    /// Queue accepted `(token, hidden)` pairs without submitting a command buffer.
    /// They are batched into the next `draft()` submission automatically.
    fn commit(&mut self, accepted_tokens: &[u32], real_hiddens: &[f32]) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        if real_hiddens.len() != accepted_tokens.len() * h {
            return Err(format!(
                "Qwen35MtpVulkanDrafter::commit: real_hiddens len {} != {} * {h}",
                real_hiddens.len(),
                accepted_tokens.len()
            ));
        }
        if accepted_tokens.is_empty() {
            return Ok(());
        }
        if self.kv_len() + accepted_tokens.len() > self.max_ctx {
            return Err(format!(
                "Qwen35MtpVulkanDrafter::commit: KV cache full ({} + {} > max_ctx={})",
                self.kv_len(),
                accepted_tokens.len(),
                self.max_ctx
            ));
        }
        for &tok in accepted_tokens {
            self.record_history_token(tok);
        }
        self.pending_tokens.extend_from_slice(accepted_tokens);
        self.pending_hiddens.extend_from_slice(real_hiddens);
        Ok(())
    }

    fn reset(&mut self) {
        self.gpu_kv_len = 0;
        self.rope_offset = 1;
        self.pending_tokens.clear();
        self.pending_hiddens.clear();
        self.extra_ids.clear();
        self.extra_ids_dirty = true;
    }

    fn rollback(&mut self, pos: usize) {
        let cur = self.kv_len();
        assert!(
            pos <= cur,
            "Qwen35MtpVulkanDrafter::rollback({pos}) > kv_len ({cur})"
        );
        if pos >= self.gpu_kv_len {
            let keep_pending = pos - self.gpu_kv_len;
            self.pending_tokens.truncate(keep_pending);
            self.pending_hiddens
                .truncate(keep_pending * self.cfg.hidden_size);
        } else {
            self.pending_tokens.clear();
            self.pending_hiddens.clear();
            self.gpu_kv_len = pos;
        }
    }
}

impl Drop for Qwen35MtpVulkanDrafter {
    fn drop(&mut self) {
        let zero = || VkBuf {
            buffer: 0,
            memory: 0,
            size: 0,
            mapped: ptr::null_mut(),
        };
        if let Some(pipes) = self.pipes.take() {
            pipes.destroy(&self.vk);
        }
        for b in [
            std::mem::replace(&mut self.attn_slab, zero()),
            std::mem::replace(&mut self.mlp_slab, zero()),
            std::mem::replace(&mut self.kv_buf, zero()),
            std::mem::replace(&mut self.act_buf, zero()),
            std::mem::replace(&mut self.logits_buf, zero()),
            std::mem::replace(&mut self.io_buf, zero()),
        ] {
            if b.buffer != 0 {
                self.vk.free_buffer(b);
            }
        }
        match &mut self.head_gpu {
            Qwen35TargetHeadGpu::TargetModel(_) => {}
            Qwen35TargetHeadGpu::OwnedF32 { buf, .. } => {
                let b = std::mem::replace(buf, zero());
                if b.buffer != 0 {
                    self.vk.free_buffer(b);
                }
            }
            Qwen35TargetHeadGpu::OwnedChunks(chunks) => {
                for c in chunks.drain(..) {
                    if c.slab.buffer != 0 {
                        self.vk.free_buffer(c.slab);
                    }
                }
            }
        }
    }
}
