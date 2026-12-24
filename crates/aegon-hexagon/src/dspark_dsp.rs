//! Hexagon v75 NPU DSpark parallel block speculative drafter (FastRPC Method 31, subops 5/6).
//!
//! Runs the 5-layer bidirectional DSpark draft model, the target's already-mapped `lm_head`
//! (zero-copy VA reuse, computing ONLY the `k` requested rows), and the sequential Markov +
//! confidence heads inside ONE FastRPC call (`DSPARK_SUBOP_DRAFT`).
//!
//! Context ingestion (`DSPARK_SUBOP_INGEST`) accepts either a target DSP virtual address
//! (`AuxHiddenChunk::DeviceBuffer`, zero host readback when the target runs on Hexagon) or host
//! `f32` slices (`AuxHiddenChunk::HostF32`, for hybrid / non-DSP prefill backends), storing FP16
//! Zero-Shuffle `Vhf` context K/V in a bounded ring buffer (default `512` positions -> `2.5–5.2 MiB`).

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aegon_core::dspark::{
    AuxHiddenChunk, AuxHiddenDtype, AuxHiddenSink, DSparkConfig, DSparkLoader, DSparkTensor,
};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{q4_g32_scales_offset, q4_g32_total_bytes};

use crate::fastrpc::{RemoteArg, RemoteBuf};
use crate::mtp_qwen35_dsp::RpcmemMapping;
use crate::qwen35_dsp::Qwen35HexagonModel;
use crate::{elapsed_ms, q4_stripe_rearrange_in_place, ticks_to_ms};

pub const DSP_METHOD_DSPARK: u32 = 31;
pub const DSPARK_SUBOP_INGEST: u32 = 5;
pub const DSPARK_SUBOP_DRAFT: u32 = 6;

pub const DSPARK_MAX_LAYERS: usize = 8;
pub const DSPARK_MAX_BLOCK: usize = 16;

pub const DSPARK_LM_HEAD_PLAIN: u32 = 0;
pub const DSPARK_LM_HEAD_STRIPED: u32 = 1;

/// Default FP16 context KV ring window (`512` retains 92–100% of full-context acceptance
/// across MiniCPM5-2B/15B and LFM2.5-8B while using only 2.6–5.2 MiB of DSP VA).
pub const DSPARK_DEFAULT_KV_WINDOW: usize = 512;

/// Runtime configuration for [`DSparkHexagonDrafter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DSparkHexagonConfig {
    /// Context KV ring window in positions (default `512`, overridable via `AEGON_DSPARK_CTX_WINDOW`).
    pub kv_window: usize,
    /// Use MSE-optimal Q4_G32 scale search while packing the striped weight slab.
    pub mse_q4: bool,
}

impl Default for DSparkHexagonConfig {
    fn default() -> Self {
        Self {
            kv_window: DSPARK_DEFAULT_KV_WINDOW,
            mse_q4: false,
        }
    }
}

impl DSparkHexagonConfig {
    pub fn from_env() -> Result<Self, String> {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("AEGON_DSPARK_CTX_WINDOW") {
            let s = v.trim();
            if !s.is_empty() {
                let w: usize = s.parse().map_err(|_| {
                    format!("invalid AEGON_DSPARK_CTX_WINDOW='{s}' (expected positive integer)")
                })?;
                if w == 0 || w > 2048 {
                    return Err(format!(
                        "AEGON_DSPARK_CTX_WINDOW={w} out of supported range 1..=2048"
                    ));
                }
                cfg.kv_window = w;
            }
        }
        if let Ok(v) = std::env::var("AEGON_DSPARK_MSE") {
            let s = v.trim().to_ascii_lowercase();
            if matches!(s.as_str(), "1" | "true" | "yes" | "on") {
                cfg.mse_q4 = true;
            }
        }
        Ok(cfg)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DSparkLayerOff {
    pub input_ln_off: u32,
    pub post_attn_ln_off: u32,
    pub q_norm_off: u32,
    pub k_norm_off: u32,
    pub q_qs_off: u32,
    pub q_sc_off: u32,
    pub k_qs_off: u32,
    pub k_sc_off: u32,
    pub v_qs_off: u32,
    pub v_sc_off: u32,
    pub o_qs_off: u32,
    pub o_sc_off: u32,
    pub gate_qs_off: u32,
    pub gate_sc_off: u32,
    pub up_qs_off: u32,
    pub up_sc_off: u32,
    pub down_qs_off: u32,
    pub down_sc_off: u32,
}

const _: () = assert!(std::mem::size_of::<DSparkLayerOff>() == 72);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DSparkDesc {
    pub subop: u32,
    pub lm_head_layout: u32,
    pub num_layers: u32,
    pub num_tap_layers: u32,

    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub markov_rank: u32,
    pub block_size: u32,

    pub kv_window: u32,
    pub kv_slot_cap: u32,
    pub kv_layer_stride: u32,
    pub kv_v_off: u32,

    pub ctx_len: u32,
    pub n_tokens: u32,
    pub k_max: u32,
    pub anchor_token: u32,

    pub rms_norm_eps: f32,
    pub conf_bias: f32,

    pub weight_slab_va: u32,
    pub kv_buf_va: u32,
    pub base_logits_off: u32,
    pub lm_head_va: u32,
    pub lm_head_sc_off: u32,
    pub aux_dsp_va: u32,

    pub mask_embed_off: u32,
    pub hidden_norm_off: u32,
    pub final_norm_off: u32,
    pub conf_w_off: u32,

    pub fc_qs_off: u32,
    pub fc_sc_off: u32,
    pub markov_w1_qs_off: u32,
    pub markov_w1_sc_off: u32,
    pub markov_w2_qs_off: u32,
    pub markov_w2_sc_off: u32,
    pub reserved0: u32,
    pub reserved1: u32,

    pub layers: [DSparkLayerOff; DSPARK_MAX_LAYERS],
}

const _: () = assert!(std::mem::size_of::<DSparkDesc>() == 160 + DSPARK_MAX_LAYERS * 72);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DSparkOut {
    pub produced: u32,
    pub ctx_len_after: u32,
    pub tokens: [u32; DSPARK_MAX_BLOCK],
    pub conf_logits: [f32; DSPARK_MAX_BLOCK],
    pub conf_probs: [f32; DSPARK_MAX_BLOCK],
}

impl Default for DSparkOut {
    fn default() -> Self {
        Self {
            produced: 0,
            ctx_len_after: 0,
            tokens: [0u32; DSPARK_MAX_BLOCK],
            conf_logits: [0.0f32; DSPARK_MAX_BLOCK],
            conf_probs: [0.0f32; DSPARK_MAX_BLOCK],
        }
    }
}

const _: () = assert!(std::mem::size_of::<DSparkOut>() == 8 + DSPARK_MAX_BLOCK * 12);

/// Word-stripe a `Q4_G32` SoA matrix in place for `q4_stripe_hvx.inc` (`cols` multiple of 256).
/// Scales (`buf[q4_g32_scales_offset(rows, cols)..]`) are untouched.
pub fn stripe_q4_g32_in_place(buf: &mut [u8], rows: usize, cols: usize) {
    debug_assert_eq!(cols % 256, 0);
    q4_stripe_rearrange_in_place(buf, rows, cols);
}

/// Byte offsets of every tensor inside the DSpark Q4 striped weight slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DSparkSlabLayout {
    pub total_bytes: usize,
    pub mask_embed_off: u32,
    pub hidden_norm_off: u32,
    pub final_norm_off: u32,
    pub conf_w_off: u32,
    pub fc_qs_off: u32,
    pub fc_sc_off: u32,
    pub markov_w1_qs_off: u32,
    pub markov_w1_sc_off: u32,
    pub markov_w2_qs_off: u32,
    pub markov_w2_sc_off: u32,
    pub layers: [DSparkLayerOff; DSPARK_MAX_LAYERS],
}

impl DSparkSlabLayout {
    pub fn compute(cfg: &DSparkConfig) -> Result<Self, String> {
        if cfg.num_hidden_layers == 0 || cfg.num_hidden_layers > DSPARK_MAX_LAYERS {
            return Err(format!(
                "DSparkHexagonDrafter unsupported num_hidden_layers={} (max {DSPARK_MAX_LAYERS})",
                cfg.num_hidden_layers
            ));
        }
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let hd = cfg.head_dim;

        let mut cursor = 0u64;
        let alloc_f32 = |cur: &mut u64, n: usize| -> Result<u32, String> {
            *cur = align_up(*cur, DATA_ALIGN);
            let off = u32::try_from(*cur).map_err(|_| "DSpark weight slab overflow (>4 GiB)")?;
            *cur += (n * 4) as u64;
            Ok(off)
        };
        let alloc_q4 = |cur: &mut u64, rows: usize, cols: usize| -> Result<(u32, u32), String> {
            if cols % 256 != 0 {
                return Err(format!(
                    "DSpark Q4 striped matrix cols ({cols}) must be a multiple of 256"
                ));
            }
            *cur = align_up(*cur, DATA_ALIGN);
            let qs_off =
                u32::try_from(*cur).map_err(|_| "DSpark weight slab overflow (>4 GiB)")?;
            let sc_rel = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let sc_off = u32::try_from(*cur + sc_rel as u64)
                .map_err(|_| "DSpark weight slab overflow (>4 GiB)")?;
            *cur += total as u64;
            Ok((qs_off, sc_off))
        };

        let mask_embed_off = alloc_f32(&mut cursor, hs)?;
        let hidden_norm_off = alloc_f32(&mut cursor, hs)?;
        let final_norm_off = alloc_f32(&mut cursor, hs)?;
        let conf_w_off = alloc_f32(&mut cursor, hs + cfg.markov_rank)?;

        let (fc_qs_off, fc_sc_off) = alloc_q4(&mut cursor, hs, cfg.aux_dim())?;
        let (markov_w1_qs_off, markov_w1_sc_off) =
            alloc_q4(&mut cursor, cfg.vocab_size, cfg.markov_rank)?;
        let (markov_w2_qs_off, markov_w2_sc_off) =
            alloc_q4(&mut cursor, cfg.vocab_size, cfg.markov_rank)?;

        let mut layers = [DSparkLayerOff::default(); DSPARK_MAX_LAYERS];
        for l in 0..cfg.num_hidden_layers {
            let input_ln_off = alloc_f32(&mut cursor, hs)?;
            let post_attn_ln_off = alloc_f32(&mut cursor, hs)?;
            let q_norm_off = alloc_f32(&mut cursor, hd)?;
            let k_norm_off = alloc_f32(&mut cursor, hd)?;
            let (q_qs_off, q_sc_off) = alloc_q4(&mut cursor, q_dim, hs)?;
            let (k_qs_off, k_sc_off) = alloc_q4(&mut cursor, kv_dim, hs)?;
            let (v_qs_off, v_sc_off) = alloc_q4(&mut cursor, kv_dim, hs)?;
            let (o_qs_off, o_sc_off) = alloc_q4(&mut cursor, hs, q_dim)?;
            let (gate_qs_off, gate_sc_off) = alloc_q4(&mut cursor, inter, hs)?;
            let (up_qs_off, up_sc_off) = alloc_q4(&mut cursor, inter, hs)?;
            let (down_qs_off, down_sc_off) = alloc_q4(&mut cursor, hs, inter)?;
            layers[l] = DSparkLayerOff {
                input_ln_off,
                post_attn_ln_off,
                q_norm_off,
                k_norm_off,
                q_qs_off,
                q_sc_off,
                k_qs_off,
                k_sc_off,
                v_qs_off,
                v_sc_off,
                o_qs_off,
                o_sc_off,
                gate_qs_off,
                gate_sc_off,
                up_qs_off,
                up_sc_off,
                down_qs_off,
                down_sc_off,
            };
        }

        let total_bytes = align_up(cursor, 4096) as usize;
        Ok(Self {
            total_bytes,
            mask_embed_off,
            hidden_norm_off,
            final_norm_off,
            conf_w_off,
            fc_qs_off,
            fc_sc_off,
            markov_w1_qs_off,
            markov_w1_sc_off,
            markov_w2_qs_off,
            markov_w2_sc_off,
            layers,
        })
    }
}

/// Byte layout of the DSpark FP16 Vhf context KV ring slab (+ fallback `base_logits` buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DSparkKvLayout {
    pub kv_window: usize,
    pub kv_slot_cap: usize,
    pub max_rollback_guard: usize,
    pub kv_v_off: u32,
    pub kv_layer_stride: u32,
    pub base_logits_off: u32,
    pub kv_only_bytes: usize,
    pub total_bytes: usize,
}

impl DSparkKvLayout {
    pub fn compute(cfg: &DSparkConfig, kv_window: usize) -> Result<Self, String> {
        if kv_window == 0 || kv_window > 2048 {
            return Err(format!(
                "DSparkKvLayout: kv_window ({kv_window}) must be in 1..=2048"
            ));
        }
        // Ring capacity must hold:
        //  1) `kv_window` live context slots `[ctx_len - kv_window, ctx_len)`,
        //  2) `max_draft_k` (= `cfg.block_size`) guard slots so unverified draft tokens ingested
        //     before verification/rollback never overwrite a live slot, and
        //  3) `cfg.block_size` ephemeral draft-block slots written during `DSPARK_SUBOP_DRAFT`.
        // Aligned to 16 (>= 16) so `hvx_attn_gqa_fp16`'s 16-slot prefetch wrap stays in bounds.
        let max_draft_k = cfg.block_size;
        let min_slots = kv_window + max_draft_k + cfg.block_size;
        let kv_slot_cap = align_up(min_slots as u64, 16).max(16) as usize;
        assert!(
            kv_slot_cap >= kv_window + max_draft_k + cfg.block_size,
            "DSparkKvLayout ring capacity invariant violated: kv_slot_cap={kv_slot_cap} < kv_window({kv_window}) + max_draft_k({max_draft_k}) + block_size({})",
            cfg.block_size
        );
        let max_rollback_guard = kv_slot_cap - kv_window - cfg.block_size;
        let half_bytes =
            align_up((cfg.num_key_value_heads * kv_slot_cap * cfg.head_dim * 2) as u64, DATA_ALIGN);
        let layer_stride = align_up(half_bytes * 2, DATA_ALIGN);
        let kv_only_bytes = (cfg.num_hidden_layers as u64 * layer_stride) as usize;
        let base_logits_off = align_up(kv_only_bytes as u64, DATA_ALIGN);
        let base_bytes = (cfg.block_size * cfg.vocab_size * 4) as u64;
        // Allocate fallback base_logits only when block_size * vocab * 4 exceeds 4 MiB g_prefill_l2.
        let need_fallback = base_bytes > (4096 * 1024);
        let total_bytes = align_up(
            base_logits_off + if need_fallback { base_bytes } else { 0 },
            4096,
        ) as usize;
        Ok(Self {
            kv_window,
            kv_slot_cap,
            max_rollback_guard,
            kv_v_off: u32::try_from(half_bytes).map_err(|_| "DSpark KV overflow")?,
            kv_layer_stride: u32::try_from(layer_stride).map_err(|_| "DSpark KV overflow")?,
            base_logits_off: u32::try_from(base_logits_off).map_err(|_| "DSpark KV overflow")?,
            kv_only_bytes,
            total_bytes,
        })
    }
}

/// Pack all DSpark norms, cached `mask_embed`, and word-striped `Q4_G32` matrices into `slab`.
/// Applies non-neox RoPE head reordering automatically via [`DSparkLoader`].
pub fn pack_dspark_weight_slab_into(
    loader: &DSparkLoader,
    mask_embed: &[f32],
    layout: &DSparkSlabLayout,
    mse_q4: bool,
    num_threads: usize,
    slab: &mut [u8],
) -> Result<f32, String> {
    let cfg = loader.cfg();
    if slab.len() < layout.total_bytes {
        return Err(format!(
            "DSpark weight slab too small: {} < {}",
            slab.len(),
            layout.total_bytes
        ));
    }
    if mask_embed.len() != cfg.hidden_size {
        return Err(format!(
            "DSpark mask_embed len {} != hidden_size {}",
            mask_embed.len(),
            cfg.hidden_size
        ));
    }
    let write_f32 = |dst_slab: &mut [u8], off: u32, vals: &[f32]| {
        let s = off as usize;
        for (i, &v) in vals.iter().enumerate() {
            dst_slab[s + i * 4..s + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    };
    let n_thr = num_threads.max(1);
    let write_q4_striped =
        |dst_slab: &mut [u8], tensor: DSparkTensor, qs_off: u32| -> Result<(), String> {
            let (mut bytes, rows, cols) = loader.quantize_matrix_q4_g32(tensor, mse_q4, n_thr)?;
            stripe_q4_g32_in_place(&mut bytes, rows, cols);
            let s = qs_off as usize;
            dst_slab[s..s + bytes.len()].copy_from_slice(&bytes);
            Ok(())
        };

    write_f32(slab, layout.mask_embed_off, mask_embed);
    write_f32(
        slab,
        layout.hidden_norm_off,
        &loader.read_vector_f32(DSparkTensor::HiddenNorm)?,
    );
    write_f32(
        slab,
        layout.final_norm_off,
        &loader.read_vector_f32(DSparkTensor::Norm)?,
    );
    write_f32(
        slab,
        layout.conf_w_off,
        &loader.read_vector_f32(DSparkTensor::ConfWeight)?,
    );
    let conf_bias = loader.read_vector_f32(DSparkTensor::ConfBias)?[0];

    write_q4_striped(slab, DSparkTensor::Fc, layout.fc_qs_off)?;
    write_q4_striped(slab, DSparkTensor::MarkovW1, layout.markov_w1_qs_off)?;
    write_q4_striped(slab, DSparkTensor::MarkovW2, layout.markov_w2_qs_off)?;

    for l in 0..cfg.num_hidden_layers {
        let lo = &layout.layers[l];
        write_f32(
            slab,
            lo.input_ln_off,
            &loader.read_vector_f32(DSparkTensor::LayerInputNorm(l))?,
        );
        write_f32(
            slab,
            lo.post_attn_ln_off,
            &loader.read_vector_f32(DSparkTensor::LayerPostAttnNorm(l))?,
        );
        write_f32(
            slab,
            lo.q_norm_off,
            &loader.read_vector_f32(DSparkTensor::LayerQNorm(l))?,
        );
        write_f32(
            slab,
            lo.k_norm_off,
            &loader.read_vector_f32(DSparkTensor::LayerKNorm(l))?,
        );
        write_q4_striped(slab, DSparkTensor::LayerQProj(l), lo.q_qs_off)?;
        write_q4_striped(slab, DSparkTensor::LayerKProj(l), lo.k_qs_off)?;
        write_q4_striped(slab, DSparkTensor::LayerVProj(l), lo.v_qs_off)?;
        write_q4_striped(slab, DSparkTensor::LayerOProj(l), lo.o_qs_off)?;
        write_q4_striped(slab, DSparkTensor::LayerGateProj(l), lo.gate_qs_off)?;
        write_q4_striped(slab, DSparkTensor::LayerUpProj(l), lo.up_qs_off)?;
        write_q4_striped(slab, DSparkTensor::LayerDownProj(l), lo.down_qs_off)?;
    }

    Ok(conf_bias)
}

/// Fill one position's 128-float `[cos[0..64], sin[0..64]]` RoPE table for DSpark.
#[inline]
pub fn fill_dspark_rope_cs(inv_freq: &[f32], pos: usize, dst: &mut [f32]) {
    debug_assert!(dst.len() >= 128 && inv_freq.len() <= 64);
    let pos_f = pos as f32;
    let half = inv_freq.len();
    for i in 0..half {
        let ang = pos_f * inv_freq[i];
        dst[i] = ang.cos();
        dst[64 + i] = ang.sin();
    }
    for i in half..64 {
        dst[i] = 1.0;
        dst[64 + i] = 0.0;
    }
}

/// Memory footprint summary for a DSpark drafter on Hexagon v75.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DSparkDspMemorySummary {
    pub weight_slab_bytes: usize,
    pub kv_slab_bytes: usize,
    pub kv_only_bytes: usize,
    pub total_dsp_va_bytes: usize,
    pub bytes_touched_per_draft_k: usize,
}

/// Compute exact DSP VA footprint and per-draft DRAM bytes touched for `k` drafted tokens.
pub fn estimate_dspark_dsp_memory(
    cfg: &DSparkConfig,
    kv_window: usize,
    k: usize,
) -> Result<DSparkDspMemorySummary, String> {
    let w_layout = DSparkSlabLayout::compute(cfg)?;
    let kv_layout = DSparkKvLayout::compute(cfg, kv_window)?;
    let k_eff = k.min(cfg.block_size);
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let layer_bytes = q4_g32_total_bytes(q_dim, hs)
        + 2 * q4_g32_total_bytes(kv_dim, hs)
        + q4_g32_total_bytes(hs, q_dim)
        + 2 * q4_g32_total_bytes(inter, hs)
        + q4_g32_total_bytes(hs, inter);
    let lm_head_bytes = q4_g32_total_bytes(cfg.vocab_size, hs);
    let mw2_bytes = q4_g32_total_bytes(cfg.vocab_size, cfg.markov_rank);
    let bytes_touched =
        cfg.num_hidden_layers * layer_bytes + lm_head_bytes + k_eff * mw2_bytes + kv_layout.kv_only_bytes;
    Ok(DSparkDspMemorySummary {
        weight_slab_bytes: w_layout.total_bytes,
        kv_slab_bytes: kv_layout.total_bytes,
        kv_only_bytes: kv_layout.kv_only_bytes,
        total_dsp_va_bytes: w_layout.total_bytes + kv_layout.total_bytes,
        bytes_touched_per_draft_k: bytes_touched,
    })
}

/// Hexagon v75 NPU implementation of the DSpark parallel block speculative drafter.
///
/// Field drop order matters: `kv_map` and `weight_map` are declared *before* `model` so both
/// rpcmem static mappings are unmapped and freed while `model.dsp_handle` is still open.
pub struct DSparkHexagonDrafter {
    pub cfg: DSparkConfig,
    pub dsp_cfg: DSparkHexagonConfig,

    draft_dir: PathBuf,
    slab_layout: DSparkSlabLayout,
    kv_layout: DSparkKvLayout,
    conf_bias: f32,
    weight_va: u32,
    kv_va: u32,
    lm_head_va: u32,
    lm_head_sc_off: u32,
    lm_head_layout: u32,

    // Dropped before `model` so unmap_static/free_rpcmem run while dsp_handle is valid.
    kv_map: RpcmemMapping,
    weight_map: RpcmemMapping,
    model: Arc<Qwen35HexagonModel>,

    inv_freq: Vec<f32>,
    ctx_len: usize,
    /// Exclusive upper bound of logical positions written into the KV ring since `reset()`,
    /// including ephemeral draft-block slots (`ctx_len + block_size`).
    high_water_written: usize,

    // Reusable host staging buffers (zero per-step allocation)
    anchor_embed_buf: Vec<f32>,
    call_rope_cs: Vec<f32>,
    prefers_device_prefill: bool,
    profile: bool,
}

unsafe impl Send for DSparkHexagonDrafter {}

impl DSparkHexagonDrafter {
    /// Load and validate a Hexagon NPU DSpark drafter attached to a target [`Qwen35HexagonModel`].
    /// Reuses the target's mapped `lm_head_dsp_va` with zero copy.
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        model: Arc<Qwen35HexagonModel>,
        dsp_cfg: DSparkHexagonConfig,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let loader = DSparkLoader::open(dir)?;
        let cfg = loader.cfg().clone();
        cfg.validate_against_target(&model.cfg)?;

        let (lm_head_va, lm_head_sc_off, lm_head_is_striped) = model
            .lm_head_dsp_info_any()
            .ok_or_else(|| {
                "DSparkHexagonDrafter requires a Q4_G32 target lm_head mapped on the Hexagon DSP"
                    .to_string()
            })?;
        let lm_head_layout = if lm_head_is_striped {
            DSPARK_LM_HEAD_STRIPED
        } else {
            DSPARK_LM_HEAD_PLAIN
        };

        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;

        if hs == 0 || hs > 2048 || hs % 256 != 0 {
            return Err(format!(
                "DSparkHexagonDrafter requires hidden_size ({hs}) in 256..=2048 and multiple of 256"
            ));
        }
        if inter == 0 || inter > 8192 || inter % 256 != 0 {
            return Err(format!(
                "DSparkHexagonDrafter requires intermediate_size ({inter}) in 256..=8192 and multiple of 256"
            ));
        }
        if (hd != 64 && hd != 128) || q_dim > 4096 || kv_dim > 512 {
            return Err(format!(
                "DSparkHexagonDrafter unsupported attention geometry (nh={}, nkv={}, hd={hd})",
                cfg.num_attention_heads, cfg.num_key_value_heads
            ));
        }
        if cfg.block_size < 2 || cfg.block_size > 9 {
            return Err(format!(
                "DSparkHexagonDrafter unsupported block_size={} (expected 2..=9)",
                cfg.block_size
            ));
        }

        let slab_layout = DSparkSlabLayout::compute(&cfg)?;
        let kv_layout = DSparkKvLayout::compute(&cfg, dsp_cfg.kv_window)?;

        // Lookup cached mask token embedding from target's WeightSource (works for tied & untied).
        let mut mask_embed = vec![0.0f32; hs];
        model
            .weights
            .lookup_row_f32("token_embd.weight", cfg.mask_token_id as usize, &mut mask_embed)?;

        // 1. Allocate & populate Q4 striped weight slab directly in rpcmem.
        let mut weight_map =
            RpcmemMapping::alloc_zeroed(Arc::clone(&model.rpc), slab_layout.total_bytes)?;
        let conf_bias = pack_dspark_weight_slab_into(
            &loader,
            &mask_embed,
            &slab_layout,
            dsp_cfg.mse_q4,
            num_threads,
            weight_map.as_mut_slice(),
        )?;
        let weight_va = weight_map.sync_and_map(model.dsp_handle, "dspark_weights")?;

        // 2. Allocate & map FP16 Vhf context KV ring slab (+ optional fallback base_logits).
        let mut kv_map =
            RpcmemMapping::alloc_zeroed(Arc::clone(&model.rpc), kv_layout.total_bytes)?;
        let kv_va = kv_map.sync_and_map(model.dsp_handle, "dspark_kv")?;

        let half = hd / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32))
            .collect();

        Ok(Self {
            cfg,
            dsp_cfg,
            draft_dir: dir.to_path_buf(),
            slab_layout,
            kv_layout,
            conf_bias,
            weight_va,
            kv_va,
            lm_head_va,
            lm_head_sc_off,
            lm_head_layout,
            kv_map,
            weight_map,
            model,
            inv_freq,
            ctx_len: 0,
            high_water_written: 0,
            anchor_embed_buf: vec![0.0f32; hs],
            call_rope_cs: Vec::with_capacity(64 * 128),
            prefers_device_prefill: true,
            profile: crate::dense_profile_enabled(),
        })
    }

    #[inline]
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    #[inline]
    pub fn kv_window(&self) -> usize {
        self.kv_layout.kv_window
    }

    #[inline]
    pub fn kv_slot_cap(&self) -> usize {
        self.kv_layout.kv_slot_cap
    }

    #[inline]
    pub fn max_rollback_guard(&self) -> usize {
        self.kv_layout.max_rollback_guard
    }

    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weight_map.as_slice().len()
    }

    #[inline]
    pub fn kv_bytes(&self) -> usize {
        self.kv_map.as_slice().len()
    }

    #[inline]
    pub fn total_dsp_va_bytes(&self) -> usize {
        self.weight_map.as_slice().len() + self.kv_map.as_slice().len()
    }

    #[inline]
    pub fn draft_dir(&self) -> &Path {
        &self.draft_dir
    }

    #[inline]
    pub fn set_prefers_device_prefill(&mut self, enable: bool) {
        self.prefers_device_prefill = enable;
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.high_water_written = 0;
    }

    pub fn rollback(&mut self, new_pos: usize) {
        let target = new_pos.min(self.ctx_len);
        if target > 0 {
            let live_start = target.saturating_sub(self.kv_layout.kv_window);
            debug_assert!(
                self.high_water_written <= live_start + self.kv_layout.kv_slot_cap,
                "DSparkHexagonDrafter::rollback({new_pos}) exceeds KV ring guard: \
                 high_water_written={} > live_start({live_start}) + kv_slot_cap({})",
                self.high_water_written,
                self.kv_layout.kv_slot_cap
            );
        } else {
            self.high_water_written = 0;
        }
        self.ctx_len = target;
    }

    fn build_desc(
        &self,
        subop: u32,
        n_tokens: usize,
        k_max: usize,
        anchor_token: u32,
        aux_dsp_va: u32,
    ) -> DSparkDesc {
        DSparkDesc {
            subop,
            lm_head_layout: self.lm_head_layout,
            num_layers: self.cfg.num_hidden_layers as u32,
            num_tap_layers: self.cfg.target_layer_ids.len() as u32,
            hidden_size: self.cfg.hidden_size as u32,
            intermediate_size: self.cfg.intermediate_size as u32,
            num_heads: self.cfg.num_attention_heads as u32,
            num_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            vocab_size: self.cfg.vocab_size as u32,
            markov_rank: self.cfg.markov_rank as u32,
            block_size: self.cfg.block_size as u32,
            kv_window: self.kv_layout.kv_window as u32,
            kv_slot_cap: self.kv_layout.kv_slot_cap as u32,
            kv_layer_stride: self.kv_layout.kv_layer_stride,
            kv_v_off: self.kv_layout.kv_v_off,
            ctx_len: self.ctx_len as u32,
            n_tokens: n_tokens as u32,
            k_max: k_max as u32,
            anchor_token,
            rms_norm_eps: self.cfg.rms_norm_eps,
            conf_bias: self.conf_bias,
            weight_slab_va: self.weight_va,
            kv_buf_va: self.kv_va,
            base_logits_off: self.kv_layout.base_logits_off,
            lm_head_va: self.lm_head_va,
            lm_head_sc_off: self.lm_head_sc_off,
            aux_dsp_va,
            mask_embed_off: self.slab_layout.mask_embed_off,
            hidden_norm_off: self.slab_layout.hidden_norm_off,
            final_norm_off: self.slab_layout.final_norm_off,
            conf_w_off: self.slab_layout.conf_w_off,
            fc_qs_off: self.slab_layout.fc_qs_off,
            fc_sc_off: self.slab_layout.fc_sc_off,
            markov_w1_qs_off: self.slab_layout.markov_w1_qs_off,
            markov_w1_sc_off: self.slab_layout.markov_w1_sc_off,
            markov_w2_qs_off: self.slab_layout.markov_w2_qs_off,
            markov_w2_sc_off: self.slab_layout.markov_w2_sc_off,
            reserved0: 0,
            reserved1: 0,
            layers: self.slab_layout.layers,
        }
    }

    fn ingest_inner(
        &mut self,
        start_pos: usize,
        count: usize,
        host_aux: Option<&[f32]>,
        aux_dsp_va: u32,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if start_pos != self.ctx_len {
            return Err(format!(
                "DSparkHexagonDrafter ingest: start_pos {start_pos} != ctx_len {}",
                self.ctx_len
            ));
        }
        let aux_dim = self.cfg.aux_dim();
        if let Some(sl) = host_aux {
            if sl.len() != count * aux_dim {
                return Err(format!(
                    "DSparkHexagonDrafter ingest: aux len {} != count({count}) * aux_dim({aux_dim})",
                    sl.len()
                ));
            }
        }

        self.call_rope_cs.resize(count * 128, 0.0);
        for i in 0..count {
            fill_dspark_rope_cs(
                &self.inv_freq,
                start_pos + i,
                &mut self.call_rope_cs[i * 128..(i + 1) * 128],
            );
        }

        let desc = self.build_desc(DSPARK_SUBOP_INGEST, count, 0, 0, aux_dsp_va);
        let mut dummy_aux = 0.0f32;
        let (aux_ptr, aux_len) = match host_aux {
            Some(sl) => (sl.as_ptr() as *mut c_void, sl.len() * std::mem::size_of::<f32>()),
            None => ((&mut dummy_aux as *mut f32).cast(), std::mem::size_of::<f32>()),
        };
        let mut out = DSparkOut::default();
        let mut stats = [0u64; 8];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const DSparkDesc as *mut DSparkDesc).cast(),
                    n_len: std::mem::size_of::<DSparkDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: aux_ptr,
                    n_len: aux_len,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.call_rope_cs.as_ptr() as *mut c_void,
                    n_len: self.call_rope_cs.len() * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut out as *mut DSparkOut).cast(),
                    n_len: std::mem::size_of::<DSparkOut>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: stats.len() * std::mem::size_of::<u64>(),
                },
            },
        ];

        self.model.ensure_dsp_active()?;
        let t0 = Instant::now();
        self.model
            .rpc
            .invoke(self.model.dsp_handle, DSP_METHOD_DSPARK, 3, 2, &mut args)?;
        self.ctx_len = out.ctx_len_after as usize;
        self.high_water_written = self.high_water_written.max(self.ctx_len);
        if self.profile {
            eprintln!(
                "[dspark-hex] ingest n={count} pos={start_pos}..{} device={} wall={:.2}ms dsp={:.2}ms (proj={:.2}ms)",
                self.ctx_len,
                aux_dsp_va != 0,
                elapsed_ms(Some(t0)),
                ticks_to_ms(stats[1]),
                ticks_to_ms(stats[2]),
            );
        }
        Ok(())
    }

    /// Ingest `count` committed target aux-hidden rows from host `f32` memory.
    pub fn ingest_aux_context(
        &mut self,
        start_pos: usize,
        count: usize,
        aux_f32: &[f32],
    ) -> Result<(), String> {
        self.ingest_inner(start_pos, count, Some(aux_f32), 0)
    }

    /// Ingest `count` committed target aux-hidden rows directly from a 32-bit Hexagon DSP VA
    /// (zero host readback when target runs on Hexagon).
    pub fn ingest_aux_device(
        &mut self,
        start_pos: usize,
        count: usize,
        aux_dsp_va: u64,
    ) -> Result<(), String> {
        let va32 = u32::try_from(aux_dsp_va)
            .map_err(|_| format!("DSpark aux_dsp_va {aux_dsp_va:#x} out of 32-bit DSP range"))?;
        if va32 == 0 {
            return Err("DSpark aux_dsp_va is null".into());
        }
        self.ingest_inner(start_pos, count, None, va32)
    }

    /// Run ONE FastRPC call (`DSPARK_SUBOP_DRAFT`) to propose `k_max.min(block_size)` candidate
    /// tokens and their calibrated acceptance probabilities (`sigmoid(conf_logit)`).
    pub fn draft(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        let g = self.cfg.block_size;
        let k_keep = k_max.min(g);
        if k_keep == 0 {
            return Ok(());
        }

        self.model.weights.lookup_row_f32(
            "token_embd.weight",
            anchor_token as usize,
            &mut self.anchor_embed_buf,
        )?;
        self.call_rope_cs.resize(g * 128, 0.0);
        for t in 0..g {
            fill_dspark_rope_cs(
                &self.inv_freq,
                self.ctx_len + t,
                &mut self.call_rope_cs[t * 128..(t + 1) * 128],
            );
        }

        let desc = self.build_desc(DSPARK_SUBOP_DRAFT, 0, k_keep, anchor_token, 0);
        let mut out = DSparkOut::default();
        let mut stats = [0u64; 8];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const DSparkDesc as *mut DSparkDesc).cast(),
                    n_len: std::mem::size_of::<DSparkDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.anchor_embed_buf.as_ptr() as *mut c_void,
                    n_len: self.anchor_embed_buf.len() * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.call_rope_cs.as_ptr() as *mut c_void,
                    n_len: self.call_rope_cs.len() * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut out as *mut DSparkOut).cast(),
                    n_len: std::mem::size_of::<DSparkOut>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: stats.len() * std::mem::size_of::<u64>(),
                },
            },
        ];

        self.model.ensure_dsp_active()?;
        let t0 = Instant::now();
        self.model
            .rpc
            .invoke(self.model.dsp_handle, DSP_METHOD_DSPARK, 3, 2, &mut args)?;
        self.high_water_written = self.high_water_written.max(self.ctx_len + g);

        let n = (out.produced as usize).min(k_keep);
        out_tokens.extend_from_slice(&out.tokens[..n]);
        out_confidence.extend_from_slice(&out.conf_probs[..n]);

        if self.profile {
            eprintln!(
                "[dspark-hex] draft k={n}/{g} ctx={} wall={:.2}ms dsp={:.2}ms (layers={:.2}ms attn={:.2}ms head={:.2}ms markov={:.2}ms)",
                self.ctx_len,
                elapsed_ms(Some(t0)),
                ticks_to_ms(stats[1]),
                ticks_to_ms(stats[3]),
                ticks_to_ms(stats[2]),
                ticks_to_ms(stats[4]),
                ticks_to_ms(stats[5]),
            );
        }
        Ok(())
    }
}

impl AuxHiddenSink for DSparkHexagonDrafter {
    fn prefers_device_buffer(&self) -> bool {
        self.prefers_device_prefill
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
                        "DSparkHexagonDrafter expects AuxHiddenDtype::F32, got {dtype:?}"
                    ));
                }
                let va = handle
                    .checked_add(byte_offset)
                    .ok_or("DSpark aux_dsp_va overflow")?;
                self.ingest_aux_device(start_pos, count, va)
            }
            AuxHiddenChunk::HostF32(sl) => self.ingest_aux_context(start_pos, count, sl),
        }
    }

    fn rollback(&mut self, pos: usize) {
        DSparkHexagonDrafter::rollback(self, pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fastrpc::test_va_rpc::TestVaGuard;
    use crate::qwen35_dsp::{
        HEXAGON_MAX_MAPPED_RPCMEM_BYTES, Qwen35HexStateLayout, compute_q35_moe_max_prefill_batch,
    };
    use crate::qwen4_moe_dsp::{
        EXP_FMT_Q3_STRIPE, EXP_FMT_Q4_STRIPE, ExpertNames, HexagonExpertCache, MoeExpertStore,
        run_miss_jobs,
    };
    use aegon_core::weights::WeightSource;

    #[test]
    fn moe_va_limit_set_draft_fails_without_release_and_passes_with_release_and_restore() {
        // Synthetic MoE sizing that mimics 15B slab geometry scaled down for fast unit execution:
        // slot_stride = 1 MiB, static = 80 MiB, VA limit = 656 MiB => free_va = 560 MiB (16 MiB headroom).
        // EXPERT_CACHE_SLAB_BYTES = 256 MiB -> 2 full slabs (256+256) + 48 MiB remainder = 560 slots.
        const MIB: usize = 1024 * 1024;
        const HEADROOM: usize = 16 * MIB;
        let va_limit = 656 * MIB;
        let static_bytes = 80 * MIB;
        let drafter_weight_bytes = 180 * MIB;
        let drafter_kv_bytes = 6 * MIB;
        let drafter_total = drafter_weight_bytes + drafter_kv_bytes; // 186 MiB
        let aux_tap_bytes = 1_310_720usize; // 32 * 5 * 2048 * 4 = 1.25 MiB

        let guard = TestVaGuard::new(va_limit);
        guard.reserve_static_mapped(static_bytes);

        let free_va = va_limit - static_bytes - HEADROOM;
        let max_expert_bytes = MIB - 4096; // align_up(max_expert_bytes + 128, 4096) == 1 MiB
        let mut cache = HexagonExpertCache::new_with_max_va(
            Arc::clone(&guard.rpc),
            1,
            28,
            160,
            16,
            max_expert_bytes,
            Some(free_va),
            27 * 160,
        )
        .expect("init full expert cache");
        assert_eq!(cache.slot_stride(), MIB);
        assert_eq!(cache.slot_count(), 560);
        assert_eq!(cache.total_bytes(), 560 * MIB);
        assert_eq!(guard.mapped_bytes(), static_bytes + 560 * MIB);

        // 1. Without releasing expert cache VA, mapping the drafter MUST FAIL (only 16 MiB left).
        let mut w_fail =
            RpcmemMapping::alloc_zeroed(Arc::clone(&guard.rpc), drafter_weight_bytes).unwrap();
        assert!(
            w_fail.sync_and_map(1, "dspark_weights").is_err(),
            "mapping drafter without releasing expert-cache VA must fail under enforced VA limit"
        );
        drop(w_fail);

        // 2. Refusing to drop below min_slots leaves cache completely untouched.
        let err = cache.release_va(1, 540 * MIB, 32, 27 * 160);
        assert!(err.is_err(), "release violating min_slots must fail");
        assert_eq!(cache.slot_count(), 560);
        assert_eq!(cache.total_bytes(), 560 * MIB);

        // 3. Releasing drafter_total (186 MiB) pops the 48 MiB remainder slab + 256 MiB slab 1
        //    (304 MiB freed) and re-allocates a 118 MiB remainder slab => exact 186 MiB freed!
        let freed = cache
            .release_va(1, drafter_total, 32, 27 * 160)
            .expect("release_va for drafter");
        assert_eq!(freed, drafter_total);
        assert_eq!(cache.slot_count(), 560 - 186);
        assert_eq!(cache.total_bytes(), (560 - 186) * MIB);

        // 4. Now mapping drafter (weight + KV) AND aux_tap (1.25 MiB) SUCCEEDS inside VA limit!
        let mut w_ok =
            RpcmemMapping::alloc_zeroed(Arc::clone(&guard.rpc), drafter_weight_bytes).unwrap();
        let w_va = w_ok.sync_and_map(1, "dspark_weights").expect("map drafter weights");
        assert!(w_va != 0);
        let mut kv_ok =
            RpcmemMapping::alloc_zeroed(Arc::clone(&guard.rpc), drafter_kv_bytes).unwrap();
        let kv_va = kv_ok.sync_and_map(1, "dspark_kv").expect("map drafter kv");
        assert!(kv_va != 0);
        let mut aux_ok = RpcmemMapping::alloc_zeroed(Arc::clone(&guard.rpc), aux_tap_bytes).unwrap();
        let aux_va = aux_ok.sync_and_map(1, "aux_tap").expect("map aux_tap");
        assert!(aux_va != 0);

        let remaining_headroom = guard.va_limit() - guard.mapped_bytes();
        assert_eq!(remaining_headroom, HEADROOM - aux_tap_bytes);
        assert!(remaining_headroom >= 14 * MIB);

        // 5. Simulate drafter detach / load failure -> drop mappings and restore full cache.
        drop(aux_ok);
        drop(kv_ok);
        drop(w_ok);
        let restored = cache.restore_va(1, free_va, 27 * 160);
        assert_eq!(restored, drafter_total);
        assert_eq!(cache.slot_count(), 560);
        assert_eq!(cache.total_bytes(), 560 * MIB);
        assert_eq!(guard.mapped_bytes(), static_bytes + 560 * MIB);
    }

    #[test]
    fn moe_warm_cache_mid_session_release_real_15b_preserves_bytes_and_updates_batch() {
        let model_path = Path::new("/srv/code/aegon/.local/models/minicpm5-15b-q3m.aegon");
        let dspark_dir = Path::new("/srv/code/aegon/.local/models/hf/MiniCPM5-15B-A2.5B-DSpark");
        if !model_path.exists() || !dspark_dir.exists() {
            eprintln!("skipping real 15B warm-cache VA release test: artifacts missing");
            return;
        }
        let ws = WeightSource::open(model_path).expect("open minicpm5-15b-q3m.aegon");
        let cfg = ws.load_qwen35_config().expect("load 15B config");
        let moe = cfg.moe.as_ref().expect("15B moe config");
        let dcfg = DSparkConfig::from_file(dspark_dir.join("config.json")).expect("load 15B dspark");
        let dmem = estimate_dspark_dsp_memory(&dcfg, DSPARK_DEFAULT_KV_WINDOW, dcfg.block_size)
            .expect("estimate 15B dspark mem");

        // Real Layer 1 (Q4_G32) and Layer 3 (Q3_G32) expert descriptors from minicpm5-15b-q3m.aegon
        let hs = cfg.hidden_size;
        let inter = moe.expert_intermediate;
        let make_en = |layer: usize, is_q3: bool| -> ExpertNames {
            let g_name = format!("blk.{layer}.ffn_gate_exps.weight");
            let u_name = format!("blk.{layer}.ffn_up_exps.weight");
            let d_name = format!("blk.{layer}.ffn_down_exps.weight");
            let sz = |name: &str| match ws.expert_matrix(name, 0).expect("expert_matrix") {
                aegon_core::weights::TensorView::AegonQ4Soa { bytes, .. }
                | aegon_core::weights::TensorView::AegonQ3Soa { bytes, .. } => bytes.len(),
                _ => panic!("unexpected tensor view for {name}"),
            };
            let fmt = if is_q3 { EXP_FMT_Q3_STRIPE } else { EXP_FMT_Q4_STRIPE };
            ExpertNames {
                is_aegon_q2g32: false,
                is_aegon_q2g64: false,
                is_aegon_3d: true,
                aegon_homo_dtype: None,
                aegon_mixed_dtypes: None,
                exp_fmt: fmt,
                down_fmt: fmt,
                hs,
                inter,
                exps_had_log2: 0,
                gate: g_name.clone(),
                up: u_name.clone(),
                down: d_name.clone(),
                gate_is_q4k: false,
                up_is_q4k: false,
                down_is_q4k: false,
                gate_bytes: sz(&g_name),
                up_bytes: sz(&u_name),
                down_bytes: sz(&d_name),
            }
        };
        let en1 = make_en(1, false); // Q4_G32
        let en3 = make_en(3, true); // Q3_G32
        let max_exp_bytes = (en1.gate_bytes + en1.up_bytes + en1.down_bytes)
            .max(en3.gate_bytes + en3.up_bytes + en3.down_bytes);
        let slot_stride = align_up((max_exp_bytes + 128) as u64, 4096) as usize;
        assert_eq!(slot_stride, 1_773_568);

        // Give the cache 315 slots (2 full 256 MiB slabs = 151+151 + 13-slot remainder = 558.7 MiB)
        // + 16 MiB headroom = 574.7 MiB test VA limit.
        const HEADROOM: usize = 16 * 1024 * 1024;
        let initial_cache_va = 315 * slot_stride;
        let va_limit = initial_cache_va + HEADROOM;
        let guard = TestVaGuard::new(va_limit);
        let total_model_experts = (cfg.num_hidden_layers - moe.first_moe_layer) * moe.num_experts;

        let mut cache = HexagonExpertCache::new_with_max_va(
            Arc::clone(&guard.rpc),
            1,
            cfg.num_hidden_layers,
            moe.num_experts,
            moe.top_k,
            max_exp_bytes,
            Some(initial_cache_va),
            total_model_experts,
        )
        .expect("init 15B expert cache");
        assert_eq!(cache.slot_count(), 315);

        // Warm the cache across BOTH Slab 0 (slots 0..151) and Slab 1/2 (slots 151..315)
        // by loading 160 Layer 1 experts + 128 Layer 3 experts = 288 experts (> 151 slots!).
        let weights_one = [1.0f32; 16];
        let mut ref_payloads: std::collections::HashMap<(usize, u32), Vec<u8>> =
            std::collections::HashMap::new();
        for chunk in 0..10u32 {
            let eids: Vec<u32> = (chunk * 16..(chunk + 1) * 16).collect();
            let plan = cache
                .plan_decode_layer(&ws, 1, &en1, &eids, &weights_one)
                .expect("warm L1");
            run_miss_jobs(&plan.miss_jobs, &en1, slot_stride);
            for (k, &eid) in eids.iter().enumerate() {
                let job = &plan.miss_jobs[k];
                let slice =
                    unsafe { std::slice::from_raw_parts(job.dst_addr as *const u8, slot_stride) };
                ref_payloads.insert((1, eid), slice.to_vec());
            }
        }
        for chunk in 0..8u32 {
            let eids: Vec<u32> = (chunk * 16..(chunk + 1) * 16).collect();
            let plan = cache
                .plan_decode_layer(&ws, 3, &en3, &eids, &weights_one)
                .expect("warm L3");
            run_miss_jobs(&plan.miss_jobs, &en3, slot_stride);
            for (k, &eid) in eids.iter().enumerate() {
                let job = &plan.miss_jobs[k];
                let slice =
                    unsafe { std::slice::from_raw_parts(job.dst_addr as *const u8, slot_stride) };
                ref_payloads.insert((3, eid), slice.to_vec());
            }
        }
        // Issue active async prefetches for Layer 3 experts 128..144 before mid-session release!
        let pref_eids: Vec<u32> = (128..144).collect();
        let issued = cache.hint_next_layer_experts(&ws, 3, &en3, &pref_eids);
        assert!(issued > 0, "expected active prefetches before mid-session release");

        // Without release, mapping the real 232.62 MiB 15B DSpark drafter MUST FAIL.
        let mut fail_w =
            RpcmemMapping::alloc_zeroed(Arc::clone(&guard.rpc), dmem.weight_slab_bytes).unwrap();
        assert!(fail_w.sync_and_map(1, "dspark_15b_w").is_err());
        drop(fail_w);

        // Mid-session release for the exact 15B DSpark VA need (232.62 MiB = 138 slots).
        let min_slots = (moe.top_k * 2).max(32);
        let freed = cache
            .release_va(1, dmem.total_dsp_va_bytes, min_slots, total_model_experts)
            .expect("release_va for 15B DSpark");
        let expected_slots_lost = dmem.total_dsp_va_bytes.div_ceil(slot_stride);
        assert_eq!(expected_slots_lost, 138);
        assert_eq!(cache.slot_count(), 315 - 138);
        assert_eq!(freed, 138 * slot_stride);

        // Verify max_prefill_batch recomputation reflects the new 177-slot capacity.
        let b_after = compute_q35_moe_max_prefill_batch(&cfg, moe, cache.slot_count(), 32);
        assert_eq!(b_after, 32); // 160 + 16 = 176 <= 177!
        let b_tight = compute_q35_moe_max_prefill_batch(&cfg, moe, 80, 32);
        assert_eq!(b_tight, 4);

        // Map real 15B DSpark weight + KV slabs AND 1.25 MiB aux_tap -> MUST SUCCEED!
        let mut w_ok =
            RpcmemMapping::alloc_zeroed(Arc::clone(&guard.rpc), dmem.weight_slab_bytes).unwrap();
        w_ok.sync_and_map(1, "dspark_15b_w").expect("map 15B drafter weights");
        let mut kv_ok =
            RpcmemMapping::alloc_zeroed(Arc::clone(&guard.rpc), dmem.kv_slab_bytes).unwrap();
        kv_ok.sync_and_map(1, "dspark_15b_kv").expect("map 15B drafter kv");
        let mut aux_ok =
            RpcmemMapping::alloc_zeroed(Arc::clone(&guard.rpc), 1_310_720).unwrap();
        aux_ok.sync_and_map(1, "aux_tap").expect("map 15B aux_tap");

        // Verify warm cache integrity after mid-session release:
        // - Layer 1 experts 0..16 (in kept Slab 0!) must still be pure hits (0 misses)
        //   with byte-exact payloads matching pre-release bytes.
        // - Layer 3 experts 16..32 (which lived in dropped Slab 1!) must cleanly miss and
        //   reload byte-exact payloads matching pre-release bytes.
        let kept_eids: Vec<u32> = (0..16).collect();
        let plan_kept = cache
            .plan_decode_layer(&ws, 1, &en1, &kept_eids, &weights_one)
            .expect("plan kept L1");
        assert_eq!(
            plan_kept.miss_jobs.len(),
            0,
            "surviving Slab 0 experts should remain hot hits after mid-session release"
        );
        assert_eq!(plan_kept.hits.len(), 16);

        let dropped_eids: Vec<u32> = (16..32).collect();
        let plan_drop = cache
            .plan_decode_layer(&ws, 3, &en3, &dropped_eids, &weights_one)
            .expect("plan dropped L3");
        assert!(
            !plan_drop.miss_jobs.is_empty(),
            "experts in dropped Slab 1 must be marked absent and reloaded"
        );
        run_miss_jobs(&plan_drop.miss_jobs, &en3, slot_stride);
        for (j_idx, job) in plan_drop.miss_jobs.iter().enumerate() {
            let reloaded =
                unsafe { std::slice::from_raw_parts(job.dst_addr as *const u8, slot_stride) };
            // Find which expert in dropped_eids matched this miss_exec entry by verifying exact byte equality
            let matched = dropped_eids.iter().any(|&eid| {
                ref_payloads
                    .get(&(3, eid))
                    .map(|r| r.as_slice() == reloaded)
                    .unwrap_or(false)
            });
            assert!(matched, "reloaded expert miss_job[{j_idx}] did not match pre-release bytes");
        }

        // Restore cache after detaching drafter
        drop(aux_ok);
        drop(kv_ok);
        drop(w_ok);
        let restored = cache.restore_va(1, initial_cache_va, total_model_experts);
        assert_eq!(restored, 138 * slot_stride);
        assert_eq!(cache.slot_count(), 315);
    }

    #[test]
    fn dense_and_moe_full_va_budget_accounting_with_16mib_headroom() {
        const HEADROOM: u64 = 16 * 1024 * 1024;
        const AUX_TAP: u64 = 32 * 5 * 2048 * 4; // 1.25 MiB
        assert!(AUX_TAP < HEADROOM);

        let pairs = [
            ("MiniCPM5-2B-q4", "minicpm5-2b-q4.aegon", "MiniCPM5-2B-DSpark"),
            ("MiniCPM5-2B-q3m", "minicpm5-2b-q3m.aegon", "MiniCPM5-2B-DSpark"),
            ("LFM2.5-8B-q4", "lfm2.5-8b-q4.aegon", "LFM2.5-8B-A1B-DSpark"),
            ("MiniCPM5-15B-q3m", "minicpm5-15b-q3m.aegon", "MiniCPM5-15B-A2.5B-DSpark"),
        ];
        for (label, aegon_file, dspark_sub) in pairs {
            let model_p = Path::new("/srv/code/aegon/.local/models").join(aegon_file);
            let dspark_p = Path::new("/srv/code/aegon/.local/models/hf").join(dspark_sub);
            if !model_p.exists() || !dspark_p.exists() {
                continue;
            }
            let ws = WeightSource::open(&model_p).expect("open aegon");
            let cfg = ws.load_qwen35_config().expect("load cfg");
            let dcfg = DSparkConfig::from_file(dspark_p.join("config.json")).expect("dspark cfg");
            let dmem = estimate_dspark_dsp_memory(&dcfg, DSPARK_DEFAULT_KV_WINDOW, dcfg.block_size)
                .expect("dspark mem");
            let kv_layout = Qwen35HexStateLayout::from_config(&cfg, 2048);
            if cfg.moe.is_none() {
                let archive_bytes = std::fs::metadata(&model_p).unwrap().len();
                let est_static = archive_bytes + kv_layout.total_bytes as u64 + 16 * 1024 * 1024;
                let total = est_static + dmem.total_dsp_va_bytes as u64 + HEADROOM;
                eprintln!(
                    "[{label}] dense est_static={:.1} MiB + dspark={:.2} MiB + headroom=16.0 MiB = {:.1} MiB / {:.1} MiB limit",
                    est_static as f64 / 1048576.0,
                    dmem.total_dsp_va_bytes as f64 / 1048576.0,
                    total as f64 / 1048576.0,
                    HEXAGON_MAX_MAPPED_RPCMEM_BYTES as f64 / 1048576.0,
                );
                assert!(
                    total <= HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
                    "{label} exceeds HEXAGON_MAX_MAPPED_RPCMEM_BYTES"
                );
            } else {
                eprintln!(
                    "[{label}] MoE kv_state(2048)={:.2} MiB, dspark(w=512)={:.2} MiB, headroom=16.0 MiB (aux_tap={:.2} MiB)",
                    kv_layout.total_bytes as f64 / 1048576.0,
                    dmem.total_dsp_va_bytes as f64 / 1048576.0,
                    AUX_TAP as f64 / 1048576.0,
                );
            }
        }
    }

    #[test]
    fn dspark_kv_layout_enforces_guard_slot_invariant() {
        for &block_size in &[2usize, 5, 7, 9] {
            let cfg = DSparkConfig {
                architecture: "Qwen3DSparkModel".into(),
                vocab_size: 130_560,
                hidden_size: 2048,
                intermediate_size: 6144,
                num_hidden_layers: 5,
                num_attention_heads: 16,
                num_key_value_heads: 2,
                head_dim: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 5_000_000.0,
                rope_is_neox_style: true,
                block_size,
                mask_token_id: 1,
                target_layer_ids: vec![1, 10, 20, 30, 39],
                num_target_layers: Some(42),
                markov_rank: 256,
                eos_token_ids: vec![1],
            };
            for &kv_window in &[1usize, 16, 24, 512, 2048] {
                let layout = DSparkKvLayout::compute(&cfg, kv_window).unwrap();
                assert_eq!(layout.kv_window, kv_window);
                assert_eq!(layout.kv_slot_cap % 16, 0);
                assert!(layout.kv_slot_cap >= 16);
                assert!(
                    layout.kv_slot_cap >= kv_window + 2 * block_size,
                    "win={kv_window} block={block_size} cap={}",
                    layout.kv_slot_cap
                );
                assert!(layout.max_rollback_guard >= block_size);
                assert_eq!(
                    layout.max_rollback_guard,
                    layout.kv_slot_cap - kv_window - block_size
                );
            }
        }
    }
}
