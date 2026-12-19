//! GPU Vulkan Compute Gemma 4 Assistant (MTP) drafter.
//!
//! Runs all `k` draft steps in a single Vulkan command buffer submission using the target
//! session's `VkContext`, device-local Q8_G32 KV cache (`kv_buf`), and tied target embedding
//! chunks (`lm_chunks`), reading back only `k` token IDs and top-1 softmax probabilities.

use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::mtp::MtpDrafter;
use aegon_core::mtp_weights::{
    SafetensorDtype, SafetensorsFile, decode_raw_f32_row, q8_g32_scales_offset,
};
use aegon_cpu::mtp_gemma4::{FastGemma4MtpDrafter, Gemma4MtpConfig};

use crate::gemma4_vk::{Gemma4MtpKvLayout, Gemma4VulkanModel};
use crate::ops::{
    AttnQ8Push, MtpArgmaxProbPush, MtpCandHeadPush, MtpEmbedFetchPush, MtpQ8GemvGluPush,
    MtpQ8GemvPush, MtpTopkPush, Q8MatLoc, QkNormRopeQ8Push, RmsNormFusePush, RmsNormPush,
    SlabBuilder,
};
use crate::vk::{MatKind, MixedLmHeadChunk, VkBuf, VkContext, VkPipelineObj};

const SPV_MTP_EMBED_FETCH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_embed_fetch.spv"));
const SPV_MTP_Q8_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_q8_gemv.spv"));
const SPV_MTP_Q8_GEMV_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_q8_gemv_glu.spv"));
const SPV_MTP_TOPK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_topk.spv"));
const SPV_MTP_CAND_HEAD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_cand_head.spv"));
const SPV_MTP_CAND_ARGMAX_PROB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_mtp_cand_argmax_prob.spv"));

const MAX_DRAFT_K: usize = 16;

/// Storage format for the drafter's `model.embed_tokens.weight` candidate head on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpHeadFormat {
    /// Symmetric Q8_G32 (~68 MiB in a single storage buffer, half DRAM traffic).
    Q8G32,
    /// Native BF16 split across two 64 MiB storage buffers (zero quantization error, strictly < 128 MiB/buf).
    Bf16Split,
}

impl MtpHeadFormat {
    /// Parse `AEGON_MTP_HEAD` (`q8` or `bf16`), defaulting to `Q8G32`.
    pub fn from_env() -> Result<Self, String> {
        match std::env::var("AEGON_MTP_HEAD") {
            Err(_) => Ok(Self::Q8G32),
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "" | "q8" | "q8_g32" => Ok(Self::Q8G32),
                "bf16" | "bf16_split" => Ok(Self::Bf16Split),
                other => Err(format!(
                    "invalid AEGON_MTP_HEAD='{other}' (expected 'q8' or 'bf16')"
                )),
            },
        }
    }
}

struct VkMtpLayer {
    is_sliding: bool,
    head_dim: u32,
    in_norm_f32: u32,
    q_proj: Q8MatLoc,
    q_norm_f32: u32,
    o_proj: Q8MatLoc,
    post_attn_norm_f32: u32,
    pre_ffn_norm_f32: u32,
    gate_proj: Q8MatLoc,
    up_proj: Q8MatLoc,
    down_proj: Q8MatLoc,
    post_ffn_norm_f32: u32,
    layer_scalar: f32,
}

struct VkMaskedHead {
    num_centroids: u32,
    top_k: u32,
    per_centroid: u32,
    centroids: Q8MatLoc,
}

struct MtpPipelines {
    embed_fetch: VkPipelineObj,
    q8_gemv_narrow: VkPipelineObj,
    q8_gemv_wide: VkPipelineObj,
    q8_gemv_glu: VkPipelineObj,
    topk: VkPipelineObj,
    cand_head_q8: VkPipelineObj,
    cand_head_bf16: VkPipelineObj,
    cand_argmax_prob: VkPipelineObj,
}

impl MtpPipelines {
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
            q8_gemv_glu: vk.create_compute_pipeline(
                SPV_MTP_Q8_GEMV_GLU,
                3,
                std::mem::size_of::<MtpQ8GemvGluPush>() as u32,
            )?,
            topk: vk.create_compute_pipeline(
                SPV_MTP_TOPK,
                2,
                std::mem::size_of::<MtpTopkPush>() as u32,
            )?,
            cand_head_q8: vk.create_compute_pipeline_spec(
                SPV_MTP_CAND_HEAD,
                6,
                std::mem::size_of::<MtpCandHeadPush>() as u32,
                &[0u32],
            )?,
            cand_head_bf16: vk.create_compute_pipeline_spec(
                SPV_MTP_CAND_HEAD,
                6,
                std::mem::size_of::<MtpCandHeadPush>() as u32,
                &[1u32],
            )?,
            cand_argmax_prob: vk.create_compute_pipeline(
                SPV_MTP_CAND_ARGMAX_PROB,
                2,
                std::mem::size_of::<MtpArgmaxProbPush>() as u32,
            )?,
        })
    }

    fn destroy(self, vk: &VkContext) {
        vk.destroy_compute_pipeline(self.embed_fetch);
        vk.destroy_compute_pipeline(self.q8_gemv_narrow);
        vk.destroy_compute_pipeline(self.q8_gemv_wide);
        vk.destroy_compute_pipeline(self.q8_gemv_glu);
        vk.destroy_compute_pipeline(self.topk);
        vk.destroy_compute_pipeline(self.cand_head_q8);
        vk.destroy_compute_pipeline(self.cand_head_bf16);
        vk.destroy_compute_pipeline(self.cand_argmax_prob);
    }
}

/// Source for the target model's token embeddings on the GPU.
pub enum TargetEmbedGpu {
    /// Directly borrow the target `Gemma4VulkanModel::lm_chunks` (0 extra VRAM).
    TargetModel(Arc<Gemma4VulkanModel>),
    /// Standalone F32 embedding table `[vocab, backbone_hidden_size]` (for synthetic tests / bench).
    OwnedF32 {
        buf: VkBuf,
        vocab: u32,
        cols: u32,
        /// Whether the stored rows are already multiplied by `sqrt(backbone_hidden_size)`.
        prescaled: bool,
    },
    /// Standalone quantized chunks (for testing Q4/Q3/Q2 row-fetch without a full target model).
    OwnedChunks(Vec<MixedLmHeadChunk>),
}

/// GPU Vulkan implementation of Gemma 4 Assistant (`Gemma4AssistantForCausalLM`).
pub struct Gemma4MtpVulkanDrafter {
    pub cfg: Gemma4MtpConfig,
    pub head_fmt: MtpHeadFormat,
    /// Optional early-stop confidence threshold in `(0, 1]` (`0.0` = disabled).
    pub confidence_threshold: f32,
    vk: Arc<VkContext>,
    pipes: Option<MtpPipelines>,
    draft_dir: Option<PathBuf>,
    target_embed: TargetEmbedGpu,
    kv_layout: Gemma4MtpKvLayout,
    /// Non-owning handle to the target session's `kv_buf` when used via the `MtpDrafter` trait.
    bound_kv_buf: Option<VkBuf>,
    kv_len: usize,

    weight_slab: VkBuf,
    order_buf: VkBuf,
    head_lo: VkBuf,
    head_hi: Option<VkBuf>,
    head_q8_sc_word_off: u32,
    head_vocab_half: u32,
    weight_bytes: usize,
    head_bytes: usize,

    pre_projection: Q8MatLoc,
    post_projection: Q8MatLoc,
    final_norm_f32: u32,
    layers: Vec<VkMtpLayer>,
    masked: Option<VkMaskedHead>,

    act_buf: VkBuf,
    io_buf: VkBuf,

    // Device scratch offsets (in u32 / f32 elements) inside `act_buf`
    off_concat: u32,
    off_cur_h: u32,
    off_h: u32,
    off_norm: u32,
    off_q_in: u32,
    off_q: u32,
    off_attn_out: u32,
    off_o: u32,
    off_mlp: u32,
    off_cent_scores: u32,
    off_top_cent: u32,
    off_cand_scores: u32,
    off_cand_ids: u32,
    off_tok_buf: u32,
    off_out_ids: u32,
    off_out_probs: u32,

    // Host-visible offsets (in u32 / f32 elements) inside `io_buf`
    io_hidden_in: u32,
    io_tok_in: u32,
    io_out_ids: u32,
    io_out_probs: u32,
    io_hidden_out: u32,

    last_profile: Option<(f64, Vec<(&'static str, f64)>)>,
}

unsafe impl Send for Gemma4MtpVulkanDrafter {}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    // Round-to-nearest-even to BF16 matching PyTorch / safetensors.
    let bits = v.to_bits();
    let exp = bits & 0x7F80_0000;
    if exp == 0x7F80_0000 {
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn mat_kind_code(k: MatKind) -> u32 {
    match k {
        MatKind::Q4G32 => 0,
        MatKind::Q3G32 => 1,
        MatKind::Q2G32 => 2,
        MatKind::Q2G64 => 3,
    }
}

impl Gemma4MtpVulkanDrafter {
    /// Load and validate a GPU Gemma 4 Assistant drafter attached to a target `Gemma4VulkanModel`.
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        model: Arc<Gemma4VulkanModel>,
        head_fmt: MtpHeadFormat,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = Gemma4MtpConfig::from_file(dir.join("config.json"))?;
        Self::validate_against_target(&cfg, &model.cfg)?;
        let kv_layout = model.mtp_kv_layout()?;
        let vk = Arc::clone(&model.vk);
        let st = SafetensorsFile::open(dir.join("model.safetensors"))?;
        let mut d = Self::from_parts(
            vk,
            cfg,
            &st,
            TargetEmbedGpu::TargetModel(model),
            kv_layout,
            head_fmt,
            num_threads,
        )?;
        d.draft_dir = Some(dir.to_path_buf());
        Ok(d)
    }

    pub fn validate_against_target(
        cfg: &Gemma4MtpConfig,
        target: &Gemma4Config,
    ) -> Result<(), String> {
        FastGemma4MtpDrafter::validate_against_target(cfg, target)
    }

    /// Construct from parsed config, safetensors, GPU target embedding source, and target KV layout.
    pub fn from_parts(
        vk: Arc<VkContext>,
        cfg: Gemma4MtpConfig,
        st: &SafetensorsFile,
        target_embed: TargetEmbedGpu,
        kv_layout: Gemma4MtpKvLayout,
        head_fmt: MtpHeadFormat,
        num_threads: usize,
    ) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let bh = cfg.backbone_hidden_size;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let n_thr = num_threads.max(1);

        if h % 32 != 0 || bh % 32 != 0 || inter % 32 != 0 {
            return Err(format!(
                "Gemma4MtpVulkanDrafter requires hidden({h}), backbone({bh}), inter({inter}) multiples of 32"
            ));
        }
        if cfg.use_ordered_embeddings && cfg.centroid_intermediate_top_k > 64 {
            return Err(format!(
                "Gemma4MtpVulkanDrafter supports centroid_intermediate_top_k <= 64, got {}",
                cfg.centroid_intermediate_top_k
            ));
        }

        let pipes = MtpPipelines::create(&vk)?;

        // 1. Pack all linear layers (Q8_G32) and RMSNorm vectors (F32) into one ~12 MiB device slab.
        let mut sb = SlabBuilder::new();
        let pre_q8 = st.quantize_tensor_q8_g32("pre_projection.weight", h, 2 * bh, n_thr)?;
        let pre_projection = sb.push_q8_soa_bytes(&pre_q8, h, 2 * bh);
        drop(pre_q8);

        let post_q8 = st.quantize_tensor_q8_g32("post_projection.weight", bh, h, n_thr)?;
        let post_projection = sb.push_q8_soa_bytes(&post_q8, bh, h);
        drop(post_q8);

        let norm_v = st.read_f32_checked_ref("model.norm.weight", &[h])?;
        let final_norm_f32 = sb.push_f32_slice(&norm_v);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let hd = cfg.layer_head_dim(l);
            let q_dim = cfg.num_attention_heads * hd;

            let scalar = st.read_f32_checked_ref(&format!("{p}.layer_scalar"), &[1])?[0];
            let in_norm = st.read_f32_checked_ref(&format!("{p}.input_layernorm.weight"), &[h])?;
            let q_norm = st.read_f32_checked_ref(&format!("{p}.self_attn.q_norm.weight"), &[hd])?;
            let post_attn =
                st.read_f32_checked_ref(&format!("{p}.post_attention_layernorm.weight"), &[h])?;
            let pre_ffn =
                st.read_f32_checked_ref(&format!("{p}.pre_feedforward_layernorm.weight"), &[h])?;
            let post_ffn =
                st.read_f32_checked_ref(&format!("{p}.post_feedforward_layernorm.weight"), &[h])?;

            let in_norm_f32 = sb.push_f32_slice(&in_norm);
            let q_norm_f32 = sb.push_f32_slice(&q_norm);
            let post_attn_norm_f32 = sb.push_f32_slice(&post_attn);
            let pre_ffn_norm_f32 = sb.push_f32_slice(&pre_ffn);
            let post_ffn_norm_f32 = sb.push_f32_slice(&post_ffn);

            let q_bytes =
                st.quantize_tensor_q8_g32(&format!("{p}.self_attn.q_proj.weight"), q_dim, h, n_thr)?;
            let q_proj = sb.push_q8_soa_bytes(&q_bytes, q_dim, h);
            drop(q_bytes);

            let o_bytes =
                st.quantize_tensor_q8_g32(&format!("{p}.self_attn.o_proj.weight"), h, q_dim, n_thr)?;
            let o_proj = sb.push_q8_soa_bytes(&o_bytes, h, q_dim);
            drop(o_bytes);

            let g_bytes =
                st.quantize_tensor_q8_g32(&format!("{p}.mlp.gate_proj.weight"), inter, h, n_thr)?;
            let gate_proj = sb.push_q8_soa_bytes(&g_bytes, inter, h);
            drop(g_bytes);

            let u_bytes =
                st.quantize_tensor_q8_g32(&format!("{p}.mlp.up_proj.weight"), inter, h, n_thr)?;
            let up_proj = sb.push_q8_soa_bytes(&u_bytes, inter, h);
            drop(u_bytes);

            let d_bytes =
                st.quantize_tensor_q8_g32(&format!("{p}.mlp.down_proj.weight"), h, inter, n_thr)?;
            let down_proj = sb.push_q8_soa_bytes(&d_bytes, h, inter);
            drop(d_bytes);

            layers.push(VkMtpLayer {
                is_sliding,
                head_dim: hd as u32,
                in_norm_f32,
                q_proj,
                q_norm_f32,
                o_proj,
                post_attn_norm_f32,
                pre_ffn_norm_f32,
                gate_proj,
                up_proj,
                down_proj,
                post_ffn_norm_f32,
                layer_scalar: scalar,
            });
        }

        let (masked, order_buf) = if cfg.use_ordered_embeddings {
            if vocab % cfg.num_centroids != 0 {
                pipes.destroy(&vk);
                return Err(format!(
                    "vocab_size ({vocab}) not divisible by num_centroids ({})",
                    cfg.num_centroids
                ));
            }
            let c_bytes = st.quantize_tensor_q8_g32(
                "masked_embedding.centroids.weight",
                cfg.num_centroids,
                h,
                n_thr,
            )?;
            let centroids = sb.push_q8_soa_bytes(&c_bytes, cfg.num_centroids, h);
            drop(c_bytes);

            let ordering = st.read_u32_indices_ref("masked_embedding.token_ordering")?;
            if ordering.len() != vocab {
                pipes.destroy(&vk);
                return Err(format!(
                    "masked_embedding.token_ordering len {} != vocab_size {vocab}",
                    ordering.len()
                ));
            }
            let mut ob = SlabBuilder::new();
            ob.push_u32_slice(&ordering);
            let order_buf = ob.upload(&vk)?;
            (
                Some(VkMaskedHead {
                    num_centroids: cfg.num_centroids as u32,
                    top_k: cfg.centroid_intermediate_top_k as u32,
                    per_centroid: (vocab / cfg.num_centroids) as u32,
                    centroids,
                }),
                order_buf,
            )
        } else {
            let order_buf = vk.alloc_buffer(256, false)?;
            (None, order_buf)
        };

        let weight_bytes = sb.data.len() + order_buf.size;
        let weight_slab = sb.upload(&vk)?;

        // 2. Upload drafter's candidate head (`model.embed_tokens.weight`) in Q8_G32 or 2-part BF16.
        let (head_lo, head_hi, head_q8_sc_word_off, head_vocab_half, head_bytes) = match head_fmt {
            MtpHeadFormat::Q8G32 => {
                let q8 = st.quantize_tensor_q8_g32("model.embed_tokens.weight", vocab, h, n_thr)?;
                let sc_word_off = (q8_g32_scales_offset(vocab, h) / 4) as u32;
                let bytes = q8.len();
                let mut hb = SlabBuilder::new();
                hb.data = q8;
                let buf = hb.upload(&vk)?;
                (buf, None, sc_word_off, vocab as u32, bytes)
            }
            MtpHeadFormat::Bf16Split => {
                let (info, raw) = st.tensor_bytes_checked("model.embed_tokens.weight", &[vocab, h])?;
                let vocab_half = (vocab + 1) / 2;
                let row_bf16_bytes = h * 2;
                let upload_bf16_range = |r0: usize, r1: usize| -> Result<VkBuf, String> {
                    let count = r1.saturating_sub(r0);
                    if count == 0 {
                        return vk.alloc_buffer(256, false);
                    }
                    let byte_len = count * row_bf16_bytes;
                    if info.dtype == SafetensorDtype::BF16 {
                        let start = r0 * row_bf16_bytes;
                        let mut hb = SlabBuilder::new();
                        hb.data.extend_from_slice(&raw[start..start + byte_len]);
                        hb.upload(&vk)
                    } else {
                        let src_row_bytes = h * info.dtype.elem_bytes();
                        let mut bf16_bytes = Vec::with_capacity(byte_len);
                        let mut row_f32 = vec![0.0f32; h];
                        for r in r0..r1 {
                            decode_raw_f32_row(
                                info.dtype,
                                &raw[r * src_row_bytes..(r + 1) * src_row_bytes],
                                &mut row_f32,
                            )?;
                            for &v in &row_f32 {
                                bf16_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                            }
                        }
                        let mut hb = SlabBuilder::new();
                        hb.data = bf16_bytes;
                        hb.upload(&vk)
                    }
                };
                let lo = upload_bf16_range(0, vocab_half)?;
                let hi = upload_bf16_range(vocab_half, vocab)?;
                let bytes = lo.size + hi.size;
                (lo, Some(hi), 0, vocab_half as u32, bytes)
            }
        };

        // 3. Allocate small device-local activation scratch & host-visible I/O buffer.
        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_q = cfg.num_attention_heads * max_hd;
        let cent_cap = masked.as_ref().map(|m| m.num_centroids as usize).unwrap_or(0);
        let topk_cap = masked.as_ref().map(|m| m.top_k as usize).unwrap_or(0);
        let cand_cap = masked
            .as_ref()
            .map(|m| (m.top_k * m.per_centroid) as usize)
            .unwrap_or(vocab);

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_concat = cur;
        let off_cur_h = off_concat + bh as u32;
        cur = align16(cur + (2 * bh) as u32);
        let off_h = cur;
        cur = align16(cur + h as u32);
        let off_norm = cur;
        cur = align16(cur + h as u32);
        let off_q_in = cur;
        cur = align16(cur + max_q as u32);
        let off_q = cur;
        cur = align16(cur + max_q as u32);
        let off_attn_out = cur;
        cur = align16(cur + max_q as u32);
        let off_o = cur;
        cur = align16(cur + h as u32);
        let off_mlp = cur;
        cur = align16(cur + inter as u32);
        let off_cent_scores = cur;
        cur = align16(cur + cent_cap.max(16) as u32);
        let off_top_cent = cur;
        cur = align16(cur + topk_cap.max(16) as u32);
        let off_cand_scores = cur;
        cur = align16(cur + cand_cap.max(16) as u32);
        let off_cand_ids = cur;
        cur = align16(cur + cand_cap.max(16) as u32);
        let off_tok_buf = cur;
        cur = align16(cur + (MAX_DRAFT_K + 1).max(16) as u32);
        let off_out_ids = cur;
        cur = align16(cur + MAX_DRAFT_K.max(16) as u32);
        let off_out_probs = cur;
        cur = align16(cur + MAX_DRAFT_K.max(16) as u32);
        let act_buf = vk.alloc_buffer(cur as usize * 4, false)?;

        let io_hidden_in = 0u32;
        let io_tok_in = align16(io_hidden_in + bh as u32);
        let io_out_ids = align16(io_tok_in + 16);
        let io_out_probs = align16(io_out_ids + MAX_DRAFT_K.max(16) as u32);
        let io_hidden_out = align16(io_out_probs + MAX_DRAFT_K.max(16) as u32);
        let io_total = align16(io_hidden_out + bh as u32) as usize;
        let io_buf = vk.alloc_buffer(io_total * 4, true)?;

        Ok(Self {
            cfg,
            head_fmt,
            confidence_threshold: 0.0,
            vk,
            pipes: Some(pipes),
            draft_dir: None,
            target_embed,
            kv_layout,
            bound_kv_buf: None,
            kv_len: 0,
            weight_slab,
            order_buf,
            head_lo,
            head_hi,
            head_q8_sc_word_off,
            head_vocab_half,
            weight_bytes,
            head_bytes,
            pre_projection,
            post_projection,
            final_norm_f32,
            layers,
            masked,
            act_buf,
            io_buf,
            off_concat,
            off_cur_h,
            off_h,
            off_norm,
            off_q_in,
            off_q,
            off_attn_out,
            off_o,
            off_mlp,
            off_cent_scores,
            off_top_cent,
            off_cand_scores,
            off_cand_ids,
            off_tok_buf,
            off_out_ids,
            off_out_probs,
            io_hidden_in,
            io_tok_in,
            io_out_ids,
            io_out_probs,
            io_hidden_out,
            last_profile: None,
        })
    }

    /// Bind a non-owning target session KV buffer handle for `MtpDrafter::draft`.
    pub fn bind_target_kv(&mut self, kv_buf: &VkBuf) {
        self.bound_kv_buf = Some(VkBuf {
            buffer: kv_buf.buffer,
            memory: kv_buf.memory,
            size: kv_buf.size,
            mapped: kv_buf.mapped,
        });
    }

    #[inline]
    pub fn set_kv_len(&mut self, kv_len: usize) {
        self.kv_len = kv_len;
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub fn draft_dir(&self) -> Option<&Path> {
        self.draft_dir.as_deref()
    }

    /// Device memory occupied by quantized linear weights, norms, and token ordering.
    pub fn weight_vram_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Device memory occupied by the candidate head (`model.embed_tokens.weight`).
    pub fn head_vram_bytes(&self) -> usize {
        self.head_bytes
    }

    /// Total device + scratch VRAM allocated by the GPU drafter (excluding target model buffers).
    pub fn total_vram_bytes(&self) -> usize {
        self.weight_bytes + self.head_bytes + self.act_buf.size + self.io_buf.size
    }

    /// Last GPU timestamp breakdown collected when `AEGON_VK_PROFILE=1` (total ms, per-stage ms).
    pub fn last_profile(&self) -> Option<&(f64, Vec<(&'static str, f64)>)> {
        self.last_profile.as_ref()
    }

    fn dispatch_q8_gemv(&self, mat: Q8MatLoc, x_f32_off: u32, y_f32_off: u32) -> Result<(), String> {
        let pipes = self.pipes.as_ref().unwrap();
        let push = MtpQ8GemvPush {
            rows: mat.rows,
            cols: mat.cols,
            qs_word_off: mat.qs_word_off,
            sc_word_off: mat.sc_word_off,
            x_vec4_off: x_f32_off >> 2,
            y_f32_off,
        };
        if mat.cols <= 512 {
            self.vk.dispatch(
                &pipes.q8_gemv_narrow,
                &[&self.weight_slab, &self.act_buf, &self.act_buf],
                &push,
                (mat.rows + 7) / 8,
                1,
                1,
            )
        } else {
            self.vk.dispatch(
                &pipes.q8_gemv_wide,
                &[&self.weight_slab, &self.act_buf, &self.act_buf],
                &push,
                (mat.rows + 1) / 2,
                1,
                1,
            )
        }
    }

    fn dispatch_target_embed(&self, step: u32, known_tok: Option<u32>) -> Result<(), String> {
        let pipes = self.pipes.as_ref().unwrap();
        let bh = self.cfg.backbone_hidden_size as u32;
        let scale = (bh as f32).sqrt();
        let gx = (bh + 63) / 64;
        let tok_idx = self.off_tok_buf + step;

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
                    dst_off: self.off_concat,
                    kind: mat_kind_code(c.mat.kind),
                    scale,
                    dst_stride: 0,
                };
                self.vk.dispatch(
                    &pipes.embed_fetch,
                    &[&c.slab, &self.act_buf, &self.act_buf],
                    &push,
                    gx,
                    1,
                    1,
                )?;
            }
            if had_log2 > 0 {
                self.vk.barrier();
                self.vk.cmd_fwht(
                    &self.act_buf,
                    &self.act_buf,
                    self.off_concat,
                    self.off_concat,
                    bh,
                    had_log2,
                )?;
            }
            Ok(())
        };

        match &self.target_embed {
            TargetEmbedGpu::TargetModel(m) => dispatch_chunks(m.lm_chunks()),
            TargetEmbedGpu::OwnedChunks(chunks) => dispatch_chunks(chunks),
            TargetEmbedGpu::OwnedF32 {
                buf,
                vocab,
                cols,
                prescaled,
            } => {
                let push = MtpEmbedFetchPush {
                    tok_idx,
                    row_start: 0,
                    rows: *vocab,
                    cols: *cols,
                    qs_word_off: 0,
                    hi1_word_off: 0,
                    sc_word_off: 0,
                    dst_off: self.off_concat,
                    kind: 4,
                    scale: if *prescaled { 1.0 } else { scale },
                    dst_stride: 0,
                };
                self.vk.dispatch(
                    &pipes.embed_fetch,
                    &[buf, &self.act_buf, &self.act_buf],
                    &push,
                    (*cols + 63) / 64,
                    1,
                    1,
                )
            }
        }
    }

    /// Run `k_max` draft steps in ONE Vulkan command buffer submission against `kv_buf` at `kv_len`.
    pub fn draft_with_kv(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        kv_buf: &VkBuf,
        kv_len: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.draft_with_kv_and_hidden(
            last_token,
            last_hidden,
            k_max,
            kv_buf,
            kv_len,
            out_tokens,
            out_confidence,
            None,
        )
    }

    /// Same as `draft_with_kv`, optionally copying out the final step's `post_projection` hidden state.
    pub fn draft_with_kv_and_hidden(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        kv_buf: &VkBuf,
        kv_len: usize,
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
                "Gemma4MtpVulkanDrafter::draft: k_max ({k_max}) exceeds MAX_DRAFT_K ({MAX_DRAFT_K})"
            ));
        }
        let bh = self.cfg.backbone_hidden_size;
        let h = self.cfg.hidden_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let n_heads = self.cfg.num_attention_heads as u32;
        let n_kv = self.cfg.num_key_value_heads as u32;
        if last_hidden.len() != bh {
            return Err(format!(
                "Gemma4MtpVulkanDrafter::draft: last_hidden len {} != backbone_hidden_size {bh}",
                last_hidden.len()
            ));
        }
        if let Some(ref nh) = out_last_next_hidden {
            if nh.len() != bh {
                return Err(format!(
                    "Gemma4MtpVulkanDrafter::draft: out_last_next_hidden len {} != {bh}",
                    nh.len()
                ));
            }
        }

        // Write initial hidden state & last_token into host-visible io_buf.
        unsafe {
            let base = self.io_buf.mapped as *mut f32;
            ptr::copy_nonoverlapping(
                last_hidden.as_ptr(),
                base.add(self.io_hidden_in as usize),
                bh,
            );
            *(self.io_buf.mapped as *mut u32).add(self.io_tok_in as usize) = last_token;
        }

        let vk = &self.vk;
        let pipes = self.pipes.as_ref().unwrap();
        let prof = vk.is_profiling();
        let pos_id = kv_len as u32;
        let num_layers = self.layers.len();

        vk.begin_batch()?;
        if prof {
            vk.prof_begin();
        }

        // Stage initial hidden state into act_buf[off_cur_h] and initial token into act_buf[off_tok_buf].
        vk.cmd_copy(
            &self.io_buf,
            self.io_hidden_in as usize * 4,
            &self.act_buf,
            self.off_cur_h as usize * 4,
            bh * 4,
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
            // 1. Fetch & scale target embedding for tok_buf[step] directly into act_buf[off_concat..+bh].
            let known = if step == 0 { Some(last_token) } else { None };
            self.dispatch_target_embed(step, known)?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_embed");
            }

            // 2. pre_projection([embed, cur_h]) -> h[256] + layer 0 input_layernorm -> norm_buf[256].
            self.dispatch_q8_gemv(self.pre_projection, self.off_concat, self.off_h)?;
            vk.barrier();
            if num_layers > 0 {
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, &self.weight_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: h,
                        x_off: self.off_h,
                        w_off: self.layers[0].in_norm_f32 | 0x8000_0000,
                        y_off: self.off_norm,
                        eps,
                    },
                    1,
                    1,
                    1,
                )?;
                vk.barrier();
            }
            if prof {
                vk.prof_mark("mtp_pre");
            }

            // 3. Four Q-only KV-shared decoder layers (constant position_id = kv_len).
            for l in 0..num_layers {
                let layer = &self.layers[l];
                let hd = layer.head_dim;
                let q_dim = n_heads * hd;

                // 3a. q_proj -> q_in
                self.dispatch_q8_gemv(layer.q_proj, self.off_norm, self.off_q_in)?;
                vk.barrier();

                // 3b. Q-norm + RoPE (Q-only: gx = n_heads, never touches kv_buf).
                let (rope_angles, rope_theta) = if layer.is_sliding {
                    (hd / 2, self.cfg.rope_theta_sliding)
                } else {
                    (
                        ((self.cfg.partial_rotary_factor_full * hd as f32) / 2.0) as u32,
                        self.cfg.rope_theta_full,
                    )
                };
                vk.dispatch(
                    &vk.p_qknorm_rope_q8,
                    &[&self.act_buf, &self.weight_slab, &self.act_buf, kv_buf],
                    &QkNormRopeQ8Push {
                        n_heads,
                        n_kv,
                        hd,
                        rope_angles,
                        rope_pair_stride: hd / 2,
                        rope_denom: hd,
                        q_in_off: self.off_q_in,
                        k_in_off: 0,
                        v_in_off: 0,
                        q_out_off: self.off_q,
                        gate_out_off: u32::MAX,
                        q_norm_off: layer.q_norm_f32,
                        k_norm_off: 0,
                        kv_k_q8_off: 0,
                        kv_k_sc_off: 0,
                        kv_v_q8_off: 0,
                        kv_v_sc_off: 0,
                        kv_slot: 0,
                        kv_stride: n_kv * hd,
                        pos: pos_id,
                        rope_theta,
                        eps,
                        norm_v: 0,
                    },
                    n_heads,
                    1,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("mtp_qkv");
                }

                // 3c. Cross-attention reading target's Q8_G32 kv_buf directly (scale = 1.0).
                if kv_len == 0 {
                    vk.cmd_fill_zero(
                        &self.act_buf,
                        self.off_attn_out as usize * 4,
                        q_dim as usize * 4,
                    );
                } else {
                    let kv_l = if layer.is_sliding {
                        &self.kv_layout.sliding
                    } else {
                        &self.kv_layout.full
                    };
                    let (start_pos, seq_len, is_sliding_arg) = if layer.is_sliding {
                        let eff_win = self.kv_layout.sliding_window.min(kv_l.kv_cap);
                        let sp = if (kv_len as u32) > eff_win {
                            (kv_len as u32) - eff_win
                        } else {
                            0
                        };
                        (sp, (kv_len as u32) - sp, eff_win)
                    } else {
                        (0u32, kv_len as u32, 0u32)
                    };
                    vk.dispatch_attn_q8(
                        &self.act_buf,
                        kv_buf,
                        &self.act_buf,
                        &self.act_buf,
                        &AttnQ8Push {
                            n_heads,
                            n_kv,
                            hd,
                            kv_stride: n_kv * hd,
                            kv_cap: kv_l.kv_cap,
                            is_sliding: is_sliding_arg,
                            start_pos,
                            seq_len,
                            q_off: self.off_q,
                            k_q8_off: kv_l.k_q8_off,
                            k_sc_off: kv_l.k_sc_off,
                            v_q8_off: kv_l.v_q8_off,
                            v_sc_off: kv_l.v_sc_off,
                            gate_off: u32::MAX,
                            out_off: self.off_attn_out,
                            scale: 1.0,
                        },
                        1,
                        None,
                    )?;
                }
                vk.barrier();
                if prof {
                    vk.prof_mark("mtp_attn");
                }

                // 3d. o_proj + fused(post_attn_norm + residual + pre_ffn_norm).
                self.dispatch_q8_gemv(layer.o_proj, self.off_attn_out, self.off_o)?;
                vk.barrier();
                vk.dispatch(
                    &vk.p_rmsnorm_fuse,
                    &[&self.act_buf, &self.weight_slab, &self.weight_slab],
                    &RmsNormFusePush {
                        group_size: h,
                        x_off: self.off_o,
                        h_off: self.off_h,
                        y_off: self.off_norm,
                        w1_off: layer.post_attn_norm_f32,
                        w2_off: layer.pre_ffn_norm_f32,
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

                // 3e. Fused GeGLU MLP + down_proj + fused(post_ffn_norm + residual + scalar + next norm).
                vk.dispatch(
                    &pipes.q8_gemv_glu,
                    &[&self.weight_slab, &self.act_buf, &self.act_buf],
                    &MtpQ8GemvGluPush {
                        rows: layer.gate_proj.rows,
                        cols: layer.gate_proj.cols,
                        g_qs_word_off: layer.gate_proj.qs_word_off,
                        g_sc_word_off: layer.gate_proj.sc_word_off,
                        u_qs_word_off: layer.up_proj.qs_word_off,
                        u_sc_word_off: layer.up_proj.sc_word_off,
                        x_vec4_off: self.off_norm >> 2,
                        y_f32_off: self.off_mlp,
                    },
                    (layer.gate_proj.rows + 7) / 8,
                    1,
                    1,
                )?;
                vk.barrier();
                self.dispatch_q8_gemv(layer.down_proj, self.off_mlp, self.off_o)?;
                vk.barrier();

                let next_w2_off = if l + 1 < num_layers {
                    self.layers[l + 1].in_norm_f32
                } else {
                    self.final_norm_f32
                };
                vk.dispatch(
                    &vk.p_rmsnorm_fuse,
                    &[&self.act_buf, &self.weight_slab, &self.weight_slab],
                    &RmsNormFusePush {
                        group_size: h,
                        x_off: self.off_o,
                        h_off: self.off_h,
                        y_off: self.off_norm,
                        w1_off: layer.post_ffn_norm_f32,
                        w2_off: next_w2_off,
                        eps,
                        x_scale: 1.0,
                        h_scale: layer.layer_scalar,
                    },
                    1,
                    1,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("mtp_mlp");
                }
            }

            if num_layers == 0 {
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, &self.weight_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: h,
                        x_off: self.off_h,
                        w_off: self.final_norm_f32 | 0x8000_0000,
                        y_off: self.off_norm,
                        eps,
                    },
                    1,
                    1,
                    1,
                )?;
                vk.barrier();
            }

            // 4. post_projection -> cur_h (for next step) + centroid scores (concurrent!).
            let need_post = (step + 1 < k_max as u32) || out_last_next_hidden.is_some();
            if need_post {
                self.dispatch_q8_gemv(self.post_projection, self.off_norm, self.off_cur_h)?;
            }
            if let Some(ref m) = self.masked {
                self.dispatch_q8_gemv(m.centroids, self.off_norm, self.off_cent_scores)?;
            }
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_post_cent");
            }

            // 5. Top-K centroid selection (if masked).
            let (n_cands, per_centroid) = if let Some(ref m) = self.masked {
                vk.dispatch(
                    &pipes.topk,
                    &[&self.act_buf, &self.act_buf],
                    &MtpTopkPush {
                        n_items: m.num_centroids,
                        top_k: m.top_k,
                        scores_off: self.off_cent_scores,
                        out_off: self.off_top_cent,
                    },
                    1,
                    1,
                    1,
                )?;
                vk.barrier();
                if prof {
                    vk.prof_mark("mtp_topk");
                }
                (m.top_k * m.per_centroid, m.per_centroid)
            } else {
                (self.cfg.vocab_size as u32, 0u32)
            };

            // 6. Candidate head dot products (Q8_G32 or 2-part BF16).
            let (cand_pipe, head_hi_ref) = match self.head_fmt {
                MtpHeadFormat::Q8G32 => (&pipes.cand_head_q8, &self.head_lo),
                MtpHeadFormat::Bf16Split => (
                    &pipes.cand_head_bf16,
                    self.head_hi.as_ref().unwrap_or(&self.head_lo),
                ),
            };
            vk.dispatch(
                cand_pipe,
                &[
                    &self.head_lo,
                    head_hi_ref,
                    &self.order_buf,
                    &self.act_buf,
                    &self.act_buf,
                    &self.act_buf,
                ],
                &MtpCandHeadPush {
                    n_cands,
                    per_centroid,
                    cols: h,
                    vocab_half: self.head_vocab_half,
                    qs_word_off: 0,
                    sc_word_off: self.head_q8_sc_word_off,
                    cent_off: self.off_top_cent,
                    x_vec4_off: self.off_norm >> 2,
                    out_scores_off: self.off_cand_scores,
                    out_ids_off: self.off_cand_ids,
                },
                (n_cands + 7) / 8,
                1,
                1,
            )?;
            vk.barrier();
            if prof {
                vk.prof_mark("mtp_cand_head");
            }

            // 7. Argmax + top-1 softmax probability -> writes tok_buf[step + 1], out_ids[step], out_probs[step].
            vk.dispatch(
                &pipes.cand_argmax_prob,
                &[&self.act_buf, &self.act_buf],
                &MtpArgmaxProbPush {
                    n_cands,
                    scores_off: self.off_cand_scores,
                    ids_off: self.off_cand_ids,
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

        // 8. Copy only k token IDs + k probabilities (and optional final hidden) back to io_buf.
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
                self.off_cur_h as usize * 4,
                &self.io_buf,
                self.io_hidden_out as usize * 4,
                bh * 4,
            );
        }
        vk.submit_and_wait()?;

        if prof {
            self.last_profile = vk.prof_collect_ms();
        }

        // Read back k IDs and k probabilities from host-visible io_buf.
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
                ptr::copy_nonoverlapping(h_ptr, nh.as_mut_ptr(), bh);
            }
        }
        Ok(())
    }
}

impl MtpDrafter for Gemma4MtpVulkanDrafter {
    fn draft(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        let kv_buf = self
            .bound_kv_buf
            .as_ref()
            .map(|b| VkBuf {
                buffer: b.buffer,
                memory: b.memory,
                size: b.size,
                mapped: b.mapped,
            })
            .ok_or_else(|| "Gemma4MtpVulkanDrafter::draft: no target kv_buf bound".to_string())?;
        let kv_len = self.kv_len;
        self.draft_with_kv(
            last_token,
            last_hidden,
            k_max,
            &kv_buf,
            kv_len,
            out_tokens,
            out_confidence,
        )
    }

    fn commit(&mut self, accepted_tokens: &[u32], real_hiddens: &[f32]) -> Result<(), String> {
        let expected = accepted_tokens.len() * self.cfg.backbone_hidden_size;
        if real_hiddens.len() != expected {
            return Err(format!(
                "Gemma4MtpVulkanDrafter::commit: real_hiddens len {} != {} * {}",
                real_hiddens.len(),
                accepted_tokens.len(),
                self.cfg.backbone_hidden_size
            ));
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.kv_len = 0;
    }

    fn rollback(&mut self, pos: usize) {
        assert!(
            pos <= self.kv_len,
            "Gemma4MtpVulkanDrafter::rollback({pos}) > kv_len ({})",
            self.kv_len
        );
        self.kv_len = pos;
    }
}

impl Drop for Gemma4MtpVulkanDrafter {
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
            std::mem::replace(&mut self.weight_slab, zero()),
            std::mem::replace(&mut self.order_buf, zero()),
            std::mem::replace(&mut self.head_lo, zero()),
            std::mem::replace(&mut self.act_buf, zero()),
            std::mem::replace(&mut self.io_buf, zero()),
        ] {
            if b.buffer != 0 {
                self.vk.free_buffer(b);
            }
        }
        if let Some(b) = self.head_hi.take() {
            if b.buffer != 0 {
                self.vk.free_buffer(b);
            }
        }
        match &mut self.target_embed {
            TargetEmbedGpu::TargetModel(_) => {}
            TargetEmbedGpu::OwnedF32 { buf, .. } => {
                let b = std::mem::replace(buf, zero());
                if b.buffer != 0 {
                    self.vk.free_buffer(b);
                }
            }
            TargetEmbedGpu::OwnedChunks(chunks) => {
                for c in chunks.drain(..) {
                    if c.slab.buffer != 0 {
                        self.vk.free_buffer(c.slab);
                    }
                }
            }
        }
    }
}
