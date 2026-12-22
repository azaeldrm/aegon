//! DSpark parallel block speculative drafter configuration, tensor loader, and target aux-hidden tap.
//!
//! Supports the 5-layer DSpark drafter family (`MiniCPM5-2B-DSpark`, `MiniCPM5-15B-A2.5B-DSpark`,
//! `LFM2.5-8B-A1B-DSpark`) across CPU, Vulkan (`mx-vk`), and Hexagon (`mx-hex`) backends.
//!
//! # Target Aux-Hidden Tap Contract (for CPU, Vulkan, and Hexagon)
//!
//! DSpark conditions on the target model's residual stream after `target_layer_ids` (block output
//! after the FFN residual add, before the next layer and before any final `output_norm`). For 5
//! layers at `hidden_size = 2048`, one token is `5 * 2048 * 4 = 40 KiB` in `f32`, so long prompts
//! must **never** materialize `[prompt_len, aux_dim]` in RAM.
//!
//! Target sessions expose:
//! - `supports_aux_hidden(&self) -> bool`
//! - `set_aux_hidden_layers(&mut self, layers: &[usize])`: empty slice disables capture with zero
//!   allocations and zero runtime overhead.
//! - `prefill_tokens_with_aux` / `prefill_spans_with_aux(..., aux_sink: Option<&mut dyn AuxHiddenSink>)`:
//!   processes prefill in micro-chunks (e.g. `<= 64` tokens, `<= 2.5 MiB`) and invokes
//!   `sink.on_aux_chunk(start_pos, count, chunk)` once per chunk.
//!   - If `sink.prefers_device_buffer()` is `false` (CPU drafter or cross-device target -> CPU
//!     drafter), the target supplies `AuxHiddenChunk::HostF32(&[f32])` with layout
//!     `[count, num_tap_layers, hidden_size]` row-major.
//!   - If `sink.prefers_device_buffer()` is `true` (GPU target + GPU drafter on `mx-vk`, or NPU
//!     target + NPU drafter on `mx-hex`), the target may supply `AuxHiddenChunk::DeviceBuffer`
//!     pointing directly at its on-device chunk buffer (Vulkan `vk::Buffer::as_raw()` or Hexagon
//!     DSP VA) so `fc -> hidden_norm -> K/V` runs on device without host readback.
//! - `verify_aux_hidden(&self, row: usize) -> &[f32]`: returns `[num_tap_layers * hidden_size]` for
//!   `row in 0..B` after `forward_token` (`B = 1`) or `forward_verify_batch` (`B = 1..=8`). Callers
//!   only ingest committed rows `0..keep_tokens` after `commit_verify`.
//! - `verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView>`: optional zero-readback view
//!   of the same `B` verify rows on GPU/NPU.

use std::path::Path;

use crate::config::Qwen35Config;
use crate::json::parse_json;
use crate::mtp::MtpDrafterCost;
use crate::mtp_weights::{
    SafetensorDtype, SafetensorsFile, decode_raw_f32_row, q8_g32_scales_offset,
    q8_g32_total_bytes, quantize_row_q8_g32,
};
use crate::quant::{
    q4_g32_scales_offset, q4_g32_total_bytes, quantize_row_q4_g32, quantize_row_q4_g32_mse,
};

/// Element dtype for an on-device aux-hidden buffer (`AuxHiddenChunk::DeviceBuffer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuxHiddenDtype {
    F32,
    F16,
}

/// On-device view of `rows` (`1..=8`) verify/decode aux-hidden rows for GPU/NPU drafters.
///
/// Layout: `[rows, num_tap_layers, hidden_size]` row-major with `row_stride_bytes` between rows.
/// Valid immediately after `forward_token` / `forward_verify_batch` / `commit_verify` until the
/// next target forward call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuxHiddenDeviceView {
    /// Opaque backend buffer handle (`vk::Buffer::as_raw()` on Vulkan, DSP VA on Hexagon).
    pub handle: u64,
    /// Byte offset of row 0 inside `handle`.
    pub byte_offset: u64,
    /// Byte stride between consecutive token rows (`>= num_tap_layers * hidden_size * elem_bytes`).
    pub row_stride_bytes: usize,
    /// Number of valid rows (`B`) written by the last forward/verify step.
    pub rows: usize,
    /// Element dtype stored in the device buffer.
    pub dtype: AuxHiddenDtype,
}

/// One chunk of tapped target aux-hidden states covering `start_pos .. start_pos + count`.
///
/// Layout: `[count, num_tap_layers, hidden_size]` row-major (each token's concatenated layer
/// outputs in the exact order passed to `set_aux_hidden_layers`).
#[derive(Debug, Clone, Copy)]
pub enum AuxHiddenChunk<'a> {
    /// Host `f32` slice of length `count * num_tap_layers * hidden_size`.
    HostF32(&'a [f32]),
    /// On-device buffer valid for the duration of `AuxHiddenSink::on_aux_chunk`.
    DeviceBuffer {
        /// Opaque backend buffer handle (`vk::Buffer::as_raw()` on Vulkan, DSP VA on Hexagon).
        handle: u64,
        /// Byte offset of position `start_pos` inside `handle`.
        byte_offset: u64,
        /// Element dtype stored in the device buffer.
        dtype: AuxHiddenDtype,
    },
}

/// Streaming consumer of target aux-hidden chunks during prefill.
pub trait AuxHiddenSink {
    /// Return `true` if this sink can consume `AuxHiddenChunk::DeviceBuffer` on the same device
    /// as the target (e.g. Vulkan target + Vulkan DSpark drafter) without host readback.
    fn prefers_device_buffer(&self) -> bool {
        false
    }

    /// Consume `count` consecutive token positions starting at `start_pos`.
    fn on_aux_chunk(
        &mut self,
        start_pos: usize,
        count: usize,
        chunk: AuxHiddenChunk<'_>,
    ) -> Result<(), String>;

    /// Roll back any previously ingested positions past `pos` (used on prefill fallback/error).
    fn rollback(&mut self, _pos: usize) {}
}

/// Parsed and validated configuration for a DSpark speculative draft model.
#[derive(Debug, Clone, PartialEq)]
pub struct DSparkConfig {
    pub architecture: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_is_neox_style: bool,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: Option<usize>,
    pub markov_rank: usize,
    pub eos_token_ids: Vec<u32>,
}

impl DSparkConfig {
    /// Return `true` if `config.json` bytes describe a DSpark draft model.
    pub fn is_dspark_json(bytes: &[u8]) -> bool {
        let Ok(root) = parse_json(bytes) else {
            return false;
        };
        if let Some(archs) = root.get("architectures").and_then(|v| v.as_arr()) {
            if archs
                .iter()
                .filter_map(|v| v.as_str())
                .any(|a| a.contains("DSpark"))
            {
                return true;
            }
        }
        if root.get("projector_type").and_then(|v| v.as_str()) == Some("dspark") {
            return true;
        }
        root.get("markov_rank").is_some() && root.get("block_size").is_some()
    }

    /// Return `true` if `dir` contains a DSpark `config.json`.
    pub fn is_dspark_dir(dir: &Path) -> bool {
        let cfg_path = dir.join("config.json");
        let Ok(bytes) = std::fs::read(&cfg_path) else {
            return false;
        };
        Self::is_dspark_json(&bytes)
    }

    /// Parse and strictly validate a DSpark `config.json`.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes)?;
        if !Self::is_dspark_json(bytes) {
            return Err("config.json is not a DSpark draft model".into());
        }

        let req_u = |k: &str| -> Result<usize, String> {
            root.get(k)
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("DSpark config missing integer field '{k}'"))
        };
        let req_f = |k: &str| -> Result<f32, String> {
            root.get(k)
                .and_then(|v| v.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| format!("DSpark config missing numeric field '{k}'"))
        };

        let architecture = root
            .get("architectures")
            .and_then(|v| v.as_arr())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        if let Some(act) = root.get("hidden_act").and_then(|v| v.as_str()) {
            if act != "silu" {
                return Err(format!("DSpark unsupported hidden_act '{act}' (expected 'silu')"));
            }
        }
        if root.get("attention_bias").and_then(|v| v.as_bool()) == Some(true) {
            return Err("DSpark unsupported attention_bias=true".into());
        }
        if root.get("mlp_bias").and_then(|v| v.as_bool()) == Some(true) {
            return Err("DSpark unsupported mlp_bias=true".into());
        }
        if root.get("use_sliding_window").and_then(|v| v.as_bool()) == Some(true) {
            return Err("DSpark unsupported use_sliding_window=true".into());
        }
        if let Some(mt) = root.get("markov_head_type").and_then(|v| v.as_str()) {
            if mt != "vanilla" {
                return Err(format!(
                    "DSpark unsupported markov_head_type '{mt}' (expected 'vanilla')"
                ));
            }
        }
        if root.get("enable_confidence_head").and_then(|v| v.as_bool()) == Some(false) {
            return Err("DSpark enable_confidence_head=false is not supported".into());
        }
        if root
            .get("confidence_head_with_markov")
            .and_then(|v| v.as_bool())
            == Some(false)
        {
            return Err("DSpark confidence_head_with_markov=false is not supported".into());
        }
        if let Some(alpha) = root.get("confidence_head_alpha").and_then(|v| v.as_f64()) {
            if (alpha - 1.0).abs() > 1e-6 {
                return Err(format!(
                    "DSpark unsupported confidence_head_alpha={alpha} (expected 1.0)"
                ));
            }
        }

        let vocab_size = req_u("vocab_size")?;
        if let Some(dv) = root.get("draft_vocab_size").and_then(|v| v.as_usize()) {
            if dv != vocab_size {
                return Err(format!(
                    "DSpark draft_vocab_size ({dv}) != vocab_size ({vocab_size})"
                ));
            }
        }
        let hidden_size = req_u("hidden_size")?;
        let intermediate_size = req_u("intermediate_size")?;
        let num_hidden_layers = req_u("num_hidden_layers")?;
        let num_attention_heads = req_u("num_attention_heads")?;
        let num_key_value_heads = req_u("num_key_value_heads")?;
        let head_dim = req_u("head_dim")?;
        let rms_norm_eps = req_f("rms_norm_eps")?;
        let block_size = req_u("block_size")?;
        let markov_rank = req_u("markov_rank")?;

        if let Some(lt) = root.get("layer_types").and_then(|v| v.as_arr()) {
            if lt.len() != num_hidden_layers {
                return Err(format!(
                    "DSpark layer_types len ({}) != num_hidden_layers ({num_hidden_layers})",
                    lt.len()
                ));
            }
            for (i, item) in lt.iter().enumerate() {
                if item.as_str() != Some("full_attention") {
                    return Err(format!(
                        "DSpark layer_types[{i}] = {:?} (expected 'full_attention')",
                        item.as_str()
                    ));
                }
            }
        }

        let rope_params = root.get("rope_parameters");
        if let Some(rt) = rope_params
            .and_then(|r| r.get("rope_type"))
            .and_then(|v| v.as_str())
        {
            if rt != "default" {
                return Err(format!("DSpark unsupported rope_type '{rt}'"));
            }
        }
        let rope_theta = root
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                rope_params
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .map(|x| x as f32)
            .ok_or_else(|| "DSpark config missing rope_theta".to_string())?;
        let rope_is_neox_style = root
            .get("rope_is_neox_style")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let dflash = root.get("dflash_config");
        let mask_token_id = root
            .get("mask_token_id")
            .and_then(|v| v.as_usize())
            .or_else(|| {
                dflash
                    .and_then(|d| d.get("mask_token_id"))
                    .and_then(|v| v.as_usize())
            })
            .ok_or_else(|| "DSpark config missing mask_token_id".to_string())?;

        let target_layer_arr = root
            .get("target_layer_ids")
            .and_then(|v| v.as_arr())
            .or_else(|| {
                dflash
                    .and_then(|d| d.get("target_layer_ids"))
                    .and_then(|v| v.as_arr())
            })
            .ok_or_else(|| "DSpark config missing target_layer_ids".to_string())?;
        let mut target_layer_ids = Vec::with_capacity(target_layer_arr.len());
        for item in target_layer_arr {
            let id = item
                .as_usize()
                .ok_or_else(|| "DSpark target_layer_ids entry is not an unsigned integer".to_string())?;
            target_layer_ids.push(id);
        }

        let num_target_layers = root
            .get("num_target_layers")
            .and_then(|v| v.as_usize())
            .or_else(|| {
                dflash
                    .and_then(|d| d.get("num_target_layers"))
                    .and_then(|v| v.as_usize())
            });

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = root.get("eos_token_id") {
            if let Some(id) = eos.as_usize() {
                eos_token_ids.push(id as u32);
            } else if let Some(arr) = eos.as_arr() {
                for item in arr {
                    if let Some(id) = item.as_usize() {
                        eos_token_ids.push(id as u32);
                    }
                }
            }
        }

        // Structural invariants
        if vocab_size == 0 || hidden_size == 0 || intermediate_size == 0 || num_hidden_layers == 0 {
            return Err("DSpark config has zero dimension or layer count".into());
        }
        if num_attention_heads == 0
            || num_key_value_heads == 0
            || num_attention_heads % num_key_value_heads != 0
        {
            return Err(format!(
                "DSpark invalid head counts: num_attention_heads={num_attention_heads}, num_key_value_heads={num_key_value_heads}"
            ));
        }
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(format!("DSpark head_dim ({head_dim}) must be a positive even integer"));
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(format!("DSpark invalid rms_norm_eps={rms_norm_eps}"));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!("DSpark invalid rope_theta={rope_theta}"));
        }
        if block_size < 2 {
            return Err(format!("DSpark block_size ({block_size}) must be >= 2"));
        }
        if markov_rank == 0 {
            return Err("DSpark markov_rank must be > 0".into());
        }
        if mask_token_id >= vocab_size {
            return Err(format!(
                "DSpark mask_token_id ({mask_token_id}) >= vocab_size ({vocab_size})"
            ));
        }
        if target_layer_ids.is_empty() {
            return Err("DSpark target_layer_ids must not be empty".into());
        }
        for w in target_layer_ids.windows(2) {
            if w[0] >= w[1] {
                return Err(format!(
                    "DSpark target_layer_ids must be strictly increasing, got {:?}",
                    target_layer_ids
                ));
            }
        }
        if let Some(nt) = num_target_layers {
            if let Some(&max_id) = target_layer_ids.last() {
                if max_id >= nt {
                    return Err(format!(
                        "DSpark target_layer_ids max ({max_id}) >= num_target_layers ({nt})"
                    ));
                }
            }
        }

        Ok(Self {
            architecture,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_is_neox_style,
            block_size,
            mask_token_id: mask_token_id as u32,
            target_layer_ids,
            num_target_layers,
            markov_rank,
            eos_token_ids,
        })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        Self::from_json_bytes(&bytes)
    }

    /// Concatenated target aux-hidden dimension per token (`target_layer_ids.len() * hidden_size`).
    #[inline]
    pub fn aux_dim(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }

    /// Validate that this DSpark draft model belongs to `target` (rejects cross-model pairings).
    pub fn validate_against_target(&self, target: &Qwen35Config) -> Result<(), String> {
        if self.vocab_size != target.vocab_size {
            return Err(format!(
                "DSpark draft model mismatch: vocab_size {} != target vocab_size {}",
                self.vocab_size, target.vocab_size
            ));
        }
        if self.hidden_size != target.hidden_size {
            return Err(format!(
                "DSpark draft model mismatch: hidden_size {} != target hidden_size {}",
                self.hidden_size, target.hidden_size
            ));
        }
        if let Some(nt) = self.num_target_layers {
            if nt != target.num_hidden_layers {
                return Err(format!(
                    "DSpark draft model mismatch: num_target_layers {} != target num_hidden_layers {}",
                    nt, target.num_hidden_layers
                ));
            }
        }
        if let Some(&max_id) = self.target_layer_ids.last() {
            if max_id >= target.num_hidden_layers {
                return Err(format!(
                    "DSpark draft model mismatch: target_layer_ids max {max_id} >= target num_hidden_layers {}",
                    target.num_hidden_layers
                ));
            }
        }
        if self.head_dim != target.head_dim {
            return Err(format!(
                "DSpark draft model mismatch: head_dim {} != target head_dim {}",
                self.head_dim, target.head_dim
            ));
        }
        if (self.rms_norm_eps - target.rms_norm_eps).abs() > 1e-6 * target.rms_norm_eps.max(1e-5) {
            return Err(format!(
                "DSpark draft model mismatch: rms_norm_eps {} != target rms_norm_eps {}",
                self.rms_norm_eps, target.rms_norm_eps
            ));
        }
        // A target with partial RoPE (LFM3) stores the folded base `theta^(rotary_dim / head_dim)`.
        // The drafter rotates the whole head, so compare against the unfolded base.
        let target_theta = if target.rotary_dim > 0 && target.rotary_dim < target.head_dim {
            let unfold = target.head_dim as f64 / target.rotary_dim as f64;
            (target.rope_theta as f64).powf(unfold) as f32
        } else {
            target.rope_theta
        };
        if (self.rope_theta - target_theta).abs() > 1e-3 * target_theta.max(1.0) {
            return Err(format!(
                "DSpark draft model mismatch: rope_theta {} != target rope_theta {}",
                self.rope_theta, target_theta
            ));
        }
        if self.architecture.contains("Lfm2") {
            // LFM3 drafters reuse this architecture name; head_dim and rope_theta above tell LFM2.5
            // and LFM3 pairings apart.
            if target.conv_mix.is_none() {
                return Err(
                    "DSpark LFM draft model requires an LFM target (target has no conv_mix)".into(),
                );
            }
        } else if self.architecture.contains("Qwen3DSpark") {
            if target.conv_mix.is_some() {
                return Err(
                    "DSpark Qwen3/MiniCPM5 draft model cannot pair with a conv_mix (LFM) target"
                        .into(),
                );
            }
            if target.full_attention_interval != 1 {
                return Err(
                    "DSpark Qwen3/MiniCPM5 draft model cannot pair with a DeltaNet Qwen3.5 target"
                        .into(),
                );
            }
        }
        for &eos in &self.eos_token_ids {
            if !target.eos_token_ids.is_empty() && !target.eos_token_ids.contains(&eos) {
                return Err(format!(
                    "DSpark draft model mismatch: draft eos_token_id {eos} not in target eos_token_ids {:?}",
                    target.eos_token_ids
                ));
            }
        }
        Ok(())
    }

    /// Permutation mapping non-neox interleaved RoPE pairs `(2i, 2i+1)` into standard half-split
    /// pairs `(i, i + head_dim/2)`: `perm[i] = 2*i` for `i < half`, `perm[half + i] = 2*i + 1`.
    pub fn non_neox_perm(head_dim: usize) -> Vec<usize> {
        let half = head_dim / 2;
        let mut perm = Vec::with_capacity(head_dim);
        for i in 0..half {
            perm.push(2 * i);
        }
        for i in 0..half {
            perm.push(2 * i + 1);
        }
        perm
    }
}

/// Logical tensor identifier for a DSpark draft model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSparkTensor {
    Fc,
    HiddenNorm,
    Norm,
    MarkovW1,
    MarkovW2,
    ConfWeight,
    ConfBias,
    LayerInputNorm(usize),
    LayerPostAttnNorm(usize),
    LayerQProj(usize),
    LayerKProj(usize),
    LayerVProj(usize),
    LayerOProj(usize),
    LayerQNorm(usize),
    LayerKNorm(usize),
    LayerGateProj(usize),
    LayerUpProj(usize),
    LayerDownProj(usize),
}

impl DSparkTensor {
    pub fn name(self) -> String {
        match self {
            Self::Fc => "fc.weight".into(),
            Self::HiddenNorm => "hidden_norm.weight".into(),
            Self::Norm => "norm.weight".into(),
            Self::MarkovW1 => "markov_head.markov_w1.weight".into(),
            Self::MarkovW2 => "markov_head.markov_w2.weight".into(),
            Self::ConfWeight => "confidence_head.proj.weight".into(),
            Self::ConfBias => "confidence_head.proj.bias".into(),
            Self::LayerInputNorm(l) => format!("layers.{l}.input_layernorm.weight"),
            Self::LayerPostAttnNorm(l) => format!("layers.{l}.post_attention_layernorm.weight"),
            Self::LayerQProj(l) => format!("layers.{l}.self_attn.q_proj.weight"),
            Self::LayerKProj(l) => format!("layers.{l}.self_attn.k_proj.weight"),
            Self::LayerVProj(l) => format!("layers.{l}.self_attn.v_proj.weight"),
            Self::LayerOProj(l) => format!("layers.{l}.self_attn.o_proj.weight"),
            Self::LayerQNorm(l) => format!("layers.{l}.self_attn.q_norm.weight"),
            Self::LayerKNorm(l) => format!("layers.{l}.self_attn.k_norm.weight"),
            Self::LayerGateProj(l) => format!("layers.{l}.mlp.gate_proj.weight"),
            Self::LayerUpProj(l) => format!("layers.{l}.mlp.up_proj.weight"),
            Self::LayerDownProj(l) => format!("layers.{l}.mlp.down_proj.weight"),
        }
    }

    pub fn expected_shape(self, cfg: &DSparkConfig) -> Vec<usize> {
        let hs = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        match self {
            Self::Fc => vec![hs, cfg.aux_dim()],
            Self::HiddenNorm | Self::Norm | Self::LayerInputNorm(_) | Self::LayerPostAttnNorm(_) => {
                vec![hs]
            }
            Self::MarkovW1 | Self::MarkovW2 => vec![cfg.vocab_size, cfg.markov_rank],
            Self::ConfWeight => vec![1, hs + cfg.markov_rank],
            Self::ConfBias => vec![1],
            Self::LayerQProj(_) => vec![q_dim, hs],
            Self::LayerKProj(_) | Self::LayerVProj(_) => vec![kv_dim, hs],
            Self::LayerOProj(_) => vec![hs, q_dim],
            Self::LayerQNorm(_) | Self::LayerKNorm(_) => vec![cfg.head_dim],
            Self::LayerGateProj(_) | Self::LayerUpProj(_) => vec![inter, hs],
            Self::LayerDownProj(_) => vec![hs, inter],
        }
    }

    #[inline]
    pub fn needs_neox_reorder(self, cfg: &DSparkConfig) -> bool {
        !cfg.rope_is_neox_style
            && matches!(
                self,
                Self::LayerQProj(_)
                    | Self::LayerKProj(_)
                    | Self::LayerQNorm(_)
                    | Self::LayerKNorm(_)
            )
    }

    pub fn all_for_config(cfg: &DSparkConfig) -> Vec<Self> {
        let mut out = Vec::with_capacity(7 + 11 * cfg.num_hidden_layers);
        out.push(Self::Fc);
        out.push(Self::HiddenNorm);
        out.push(Self::Norm);
        out.push(Self::MarkovW1);
        out.push(Self::MarkovW2);
        out.push(Self::ConfWeight);
        out.push(Self::ConfBias);
        for l in 0..cfg.num_hidden_layers {
            out.push(Self::LayerInputNorm(l));
            out.push(Self::LayerPostAttnNorm(l));
            out.push(Self::LayerQProj(l));
            out.push(Self::LayerKProj(l));
            out.push(Self::LayerVProj(l));
            out.push(Self::LayerOProj(l));
            out.push(Self::LayerQNorm(l));
            out.push(Self::LayerKNorm(l));
            out.push(Self::LayerGateProj(l));
            out.push(Self::LayerUpProj(l));
            out.push(Self::LayerDownProj(l));
        }
        out
    }
}

/// Shared DSpark safetensors loader for CPU, Vulkan, and Hexagon backends.
///
/// Validates all tensors up front and transparently applies the non-neox RoPE head permutation
/// (`[0, 2, 4, ..., 1, 3, 5, ...]`) to `q_proj`, `k_proj`, `q_norm`, and `k_norm` when
/// `!cfg.rope_is_neox_style`.
pub struct DSparkLoader {
    cfg: DSparkConfig,
    st: SafetensorsFile,
    neox_perm: Vec<usize>,
}

impl DSparkLoader {
    /// Open a DSpark HuggingFace directory (`config.json` + `model.safetensors`).
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = DSparkConfig::from_file(dir.join("config.json"))?;
        let st_path = dir.join("model.safetensors");
        if !st_path.is_file() {
            return Err(format!(
                "DSpark draft model '{}' is missing model.safetensors",
                dir.display()
            ));
        }
        let st = SafetensorsFile::open(&st_path)?;
        Self::from_parts(cfg, st)
    }

    /// Construct from an already-parsed config and safetensors reader (useful for tests).
    pub fn from_parts(cfg: DSparkConfig, st: SafetensorsFile) -> Result<Self, String> {
        let all = DSparkTensor::all_for_config(&cfg);
        for &t in &all {
            let name = t.name();
            let shape = t.expected_shape(&cfg);
            let (info, _) = st.tensor_bytes_checked(&name, &shape)?;
            if !matches!(
                info.dtype,
                SafetensorDtype::F32 | SafetensorDtype::BF16 | SafetensorDtype::F16
            ) {
                return Err(format!(
                    "DSpark tensor '{name}' has unsupported dtype {:?}",
                    info.dtype
                ));
            }
        }
        let neox_perm = if cfg.rope_is_neox_style {
            Vec::new()
        } else {
            DSparkConfig::non_neox_perm(cfg.head_dim)
        };
        Ok(Self { cfg, st, neox_perm })
    }

    #[inline]
    pub fn cfg(&self) -> &DSparkConfig {
        &self.cfg
    }

    #[inline]
    pub fn safetensors(&self) -> &SafetensorsFile {
        &self.st
    }

    #[inline]
    pub fn disk_bytes(&self) -> u64 {
        self.st.file_size()
    }

    #[inline]
    pub fn tensor_bytes(&self) -> u64 {
        self.st.total_tensor_bytes()
    }

    /// Resource summary for a single DSpark draft block pass (`g = block_size`).
    pub fn cost(&self) -> MtpDrafterCost {
        let c = &self.cfg;
        let hs = c.hidden_size as u64;
        let q_dim = (c.num_attention_heads * c.head_dim) as u64;
        let kv_dim = (c.num_key_value_heads * c.head_dim) as u64;
        let inter = c.intermediate_size as u64;
        let per_layer_macs =
            q_dim * hs + 2 * kv_dim * hs + hs * q_dim + 3 * inter * hs;
        let block_macs = (c.block_size as u64)
            * (c.num_hidden_layers as u64 * per_layer_macs
                + c.vocab_size as u64 * (hs + c.markov_rank as u64));
        let f32_bytes = self
            .st
            .tensor_names()
            .filter_map(|n| self.st.tensor_info(n))
            .map(|info| (info.numel() as u64) * 4)
            .sum();
        MtpDrafterCost {
            disk_bytes: self.st.file_size(),
            tensor_bytes: self.st.total_tensor_bytes(),
            f32_weight_bytes: f32_bytes,
            linear_macs_per_token: block_macs / (c.block_size as u64).max(1),
        }
    }

    #[inline]
    fn map_row(&self, tensor: DSparkTensor, logical_row: usize) -> usize {
        if tensor.needs_neox_reorder(&self.cfg) {
            let hd = self.cfg.head_dim;
            let h = logical_row / hd;
            let d = logical_row % hd;
            h * hd + self.neox_perm[d]
        } else {
            logical_row
        }
    }

    /// Read a 1D vector (or `[1, N]` tensor such as `ConfWeight`) as `Vec<f32>`.
    /// Automatically reorders `q_norm` and `k_norm` when `!cfg.rope_is_neox_style`.
    pub fn read_vector_f32(&self, tensor: DSparkTensor) -> Result<Vec<f32>, String> {
        let name = tensor.name();
        let shape = tensor.expected_shape(&self.cfg);
        let raw_v = self.st.read_f32_checked_ref(&name, &shape)?;
        if tensor.needs_neox_reorder(&self.cfg) {
            let mut out = vec![0.0f32; raw_v.len()];
            for (dst_i, &src_i) in self.neox_perm.iter().enumerate() {
                out[dst_i] = raw_v[src_i];
            }
            Ok(out)
        } else {
            Ok(raw_v)
        }
    }

    /// Read a single logical row `row` of a 2D tensor into `dst[0..cols]` (with non-neox reorder).
    pub fn read_matrix_row_f32(
        &self,
        tensor: DSparkTensor,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let name = tensor.name();
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!("DSpark tensor '{name}' is not 2D (shape {:?})", shape));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if row >= rows || dst.len() != cols {
            return Err(format!(
                "DSpark tensor '{name}' row {row} (rows={rows}) or dst len {} (cols={cols}) out of bounds",
                dst.len()
            ));
        }
        let (info, raw) = self.st.tensor_bytes_checked(&name, &shape)?;
        let src_row = self.map_row(tensor, row);
        let stride = cols * info.dtype.elem_bytes();
        decode_raw_f32_row(info.dtype, &raw[src_row * stride..(src_row + 1) * stride], dst)
            .map_err(|e| format!("DSpark tensor '{name}' row {row}: {e}"))
    }

    /// Read a full 2D matrix as row-major `Vec<f32>` (with non-neox per-head row reorder).
    pub fn read_matrix_f32(&self, tensor: DSparkTensor) -> Result<Vec<f32>, String> {
        let name = tensor.name();
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!("DSpark tensor '{name}' is not 2D (shape {:?})", shape));
        }
        let (rows, cols) = (shape[0], shape[1]);
        let (info, raw) = self.st.tensor_bytes_checked(&name, &shape)?;
        let stride = cols * info.dtype.elem_bytes();
        let mut out = vec![0.0f32; rows * cols];
        if !tensor.needs_neox_reorder(&self.cfg) {
            decode_raw_f32_row(info.dtype, raw, &mut out)
                .map_err(|e| format!("DSpark tensor '{name}': {e}"))?;
        } else {
            for r in 0..rows {
                let src_r = self.map_row(tensor, r);
                decode_raw_f32_row(
                    info.dtype,
                    &raw[src_r * stride..(src_r + 1) * stride],
                    &mut out[r * cols..(r + 1) * cols],
                )
                .map_err(|e| format!("DSpark tensor '{name}' row {r}: {e}"))?;
            }
        }
        Ok(out)
    }

    /// Stream a 2D matrix row-by-row as `f32` in logical (reordered) order without materializing
    /// the full matrix. Ideal for Vulkan/Hexagon staging upload or custom quantization.
    pub fn stream_matrix_rows_f32<F>(&self, tensor: DSparkTensor, mut f: F) -> Result<(), String>
    where
        F: FnMut(usize, &[f32]) -> Result<(), String>,
    {
        let name = tensor.name();
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!("DSpark tensor '{name}' is not 2D (shape {:?})", shape));
        }
        let (rows, cols) = (shape[0], shape[1]);
        let (info, raw) = self.st.tensor_bytes_checked(&name, &shape)?;
        let stride = cols * info.dtype.elem_bytes();
        let mut row_buf = vec![0.0f32; cols];
        for r in 0..rows {
            let src_r = self.map_row(tensor, r);
            decode_raw_f32_row(
                info.dtype,
                &raw[src_r * stride..(src_r + 1) * stride],
                &mut row_buf,
            )
            .map_err(|e| format!("DSpark tensor '{name}' row {r}: {e}"))?;
            f(r, &row_buf)?;
        }
        Ok(())
    }

    /// Stream-quantize a 2D tensor into `Q8_G32` SoA bytes (with non-neox reorder and multithreading).
    pub fn quantize_matrix_q8_g32(
        &self,
        tensor: DSparkTensor,
        num_threads: usize,
    ) -> Result<(Vec<u8>, usize, usize), String> {
        let name = tensor.name();
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!("DSpark tensor '{name}' is not 2D (shape {:?})", shape));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if !tensor.needs_neox_reorder(&self.cfg) {
            let bytes = self.st.quantize_tensor_q8_g32(&name, rows, cols, num_threads)?;
            return Ok((bytes, rows, cols));
        }
        if cols % 32 != 0 {
            return Err(format!("Q8_G32 tensor '{name}' cols ({cols}) not multiple of 32"));
        }
        let (info, raw) = self.st.tensor_bytes_checked(&name, &shape)?;
        let dtype = info.dtype;
        let raw_stride = cols * dtype.elem_bytes();
        let scales_off = q8_g32_scales_offset(rows, cols);
        let mut out = vec![0u8; q8_g32_total_bytes(rows, cols)];
        let s_stride = (cols / 32) * 2;
        let (qs_all, rest) = out.split_at_mut(scales_off);
        let sc_all = &mut rest[..rows * s_stride];
        let mut f32_row = vec![0.0f32; cols];
        for r in 0..rows {
            let src_r = self.map_row(tensor, r);
            decode_raw_f32_row(
                dtype,
                &raw[src_r * raw_stride..(src_r + 1) * raw_stride],
                &mut f32_row,
            )?;
            quantize_row_q8_g32(
                &f32_row,
                &mut qs_all[r * cols..(r + 1) * cols],
                &mut sc_all[r * s_stride..(r + 1) * s_stride],
            );
        }
        Ok((out, rows, cols))
    }

    /// Stream-quantize a 2D tensor into `Q4_G32` SoA bytes (with non-neox reorder and multithreading).
    pub fn quantize_matrix_q4_g32(
        &self,
        tensor: DSparkTensor,
        mse: bool,
        num_threads: usize,
    ) -> Result<(Vec<u8>, usize, usize), String> {
        let name = tensor.name();
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!("DSpark tensor '{name}' is not 2D (shape {:?})", shape));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if !tensor.needs_neox_reorder(&self.cfg) {
            let bytes = self
                .st
                .quantize_tensor_q4_g32(&name, rows, cols, mse, num_threads)?;
            return Ok((bytes, rows, cols));
        }
        if cols % 32 != 0 {
            return Err(format!("Q4_G32 tensor '{name}' cols ({cols}) not multiple of 32"));
        }
        let (info, raw) = self.st.tensor_bytes_checked(&name, &shape)?;
        let dtype = info.dtype;
        let raw_stride = cols * dtype.elem_bytes();
        let scales_off = q4_g32_scales_offset(rows, cols);
        let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        let (qs_all, rest) = out.split_at_mut(scales_off);
        let sc_all = &mut rest[..rows * s_stride];
        let mut f32_row = vec![0.0f32; cols];
        let mut sc_u16 = vec![0u16; n_groups];
        for r in 0..rows {
            let src_r = self.map_row(tensor, r);
            decode_raw_f32_row(
                dtype,
                &raw[src_r * raw_stride..(src_r + 1) * raw_stride],
                &mut f32_row,
            )?;
            if mse {
                quantize_row_q4_g32_mse(
                    &f32_row,
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_u16,
                );
            } else {
                quantize_row_q4_g32(
                    &f32_row,
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_u16,
                );
            }
            let sc_dst = &mut sc_all[r * s_stride..(r + 1) * s_stride];
            for (g, &h) in sc_u16.iter().enumerate() {
                let b = h.to_le_bytes();
                sc_dst[g * 2] = b[0];
                sc_dst[g * 2 + 1] = b[1];
            }
        }
        Ok((out, rows, cols))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ConvMixConfig, DenseLayerKind};

    fn make_minicpm5_2b_target() -> Qwen35Config {
        Qwen35Config {
            vocab_size: 130_560,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 42,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            rotary_dim: 128,
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![1, 130_073],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: false,
            gated_attention: false,
            qk_norm: true,
            attention_scale: 1.0 / (128.0f32).sqrt(),
            moe: None,
            conv_mix: None,
        }
    }

    fn make_lfm25_target() -> Qwen35Config {
        Qwen35Config {
            vocab_size: 128_000,
            hidden_size: 2048,
            intermediate_size: 7168,
            num_hidden_layers: 24,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![124_900],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: true,
            gated_attention: false,
            qk_norm: true,
            attention_scale: 1.0 / (64.0f32).sqrt(),
            moe: None,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: vec![DenseLayerKind::ShortConv; 24],
                conv_kernel: 3,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        }
    }

    fn build_synthetic_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        for &(name, shape, data) in tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let hbytes = header.as_bytes();
        let mut buf = Vec::with_capacity(8 + hbytes.len() + payload.len());
        buf.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(hbytes);
        buf.extend_from_slice(&payload);
        buf
    }

    #[test]
    fn parse_detect_and_validate_minicpm5_and_lfm25_configs() {
        let mc_json = br#"{
            "architectures": ["Qwen3DSparkModel"],
            "block_size": 7,
            "draft_vocab_size": 130560,
            "eos_token_id": [1, 130073],
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_hidden_layers": 5,
            "num_key_value_heads": 2,
            "num_target_layers": 42,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"},
            "vocab_size": 130560,
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "mask_token_id": 75982,
            "projector_type": "dspark",
            "target_layer_ids": [1, 10, 20, 30, 39]
        }"#;
        assert!(DSparkConfig::is_dspark_json(mc_json));
        let mc = DSparkConfig::from_json_bytes(mc_json).unwrap();
        assert!(mc.rope_is_neox_style);
        assert_eq!(mc.block_size, 7);
        assert_eq!(mc.target_layer_ids, vec![1, 10, 20, 30, 39]);

        let mc_target = make_minicpm5_2b_target();
        mc.validate_against_target(&mc_target).unwrap();

        let lfm_json = br#"{
            "architectures": ["Lfm2DSparkDraftModel"],
            "hidden_size": 2048,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "intermediate_size": 6144,
            "rms_norm_eps": 1e-5,
            "vocab_size": 128000,
            "rope_theta": 5000000.0,
            "block_size": 9,
            "dflash_config": {
                "mask_token_id": 125017,
                "target_layer_ids": [2, 6, 10, 14, 18],
                "num_target_layers": 24
            },
            "markov_rank": 256,
            "rope_is_neox_style": false,
            "enable_confidence_head": true,
            "markov_head_type": "vanilla"
        }"#;
        assert!(DSparkConfig::is_dspark_json(lfm_json));
        let lfm = DSparkConfig::from_json_bytes(lfm_json).unwrap();
        assert!(!lfm.rope_is_neox_style);
        assert_eq!(lfm.block_size, 9);
        assert_eq!(lfm.mask_token_id, 125017);

        let lfm_target = make_lfm25_target();
        lfm.validate_against_target(&lfm_target).unwrap();

        // Cross-target mismatches must fail clearly
        assert!(mc.validate_against_target(&lfm_target).is_err());
        assert!(lfm.validate_against_target(&mc_target).is_err());

        // LFM3: 128-wide heads, half of each rotated, folded base 1e6^(64/128) = 1000
        let mut lfm3_target = lfm_target.clone();
        lfm3_target.intermediate_size = 6144;
        lfm3_target.num_attention_heads = 16;
        lfm3_target.num_key_value_heads = 4;
        lfm3_target.head_dim = 128;
        lfm3_target.rotary_dim = 64;
        lfm3_target.rope_theta = 1000.0;
        lfm3_target.gated_attention = true;
        lfm3_target.conv_mix.as_mut().unwrap().sandwich_norm = true;
        let mut lfm3 = lfm.clone();
        lfm3.num_attention_heads = 16;
        lfm3.num_key_value_heads = 4;
        lfm3.head_dim = 128;
        lfm3.rope_theta = 1_000_000.0;
        lfm3.validate_against_target(&lfm3_target).unwrap();
        // The drafter's base must match the unfolded one, not the folded one
        let mut folded = lfm3.clone();
        folded.rope_theta = 1000.0;
        assert!(folded.validate_against_target(&lfm3_target).is_err());
        // LFM2.5 and LFM3 drafters are not interchangeable
        assert!(lfm.validate_against_target(&lfm3_target).is_err());
        assert!(lfm3.validate_against_target(&lfm_target).is_err());

        // Non-DSpark config must not detect as DSpark
        assert!(!DSparkConfig::is_dspark_json(
            br#"{"model_type":"qwen3_5","hidden_size":2048}"#
        ));
    }

    #[test]
    fn loader_applies_non_neox_reorder_on_qk_and_norms_only() {
        let cfg = DSparkConfig {
            architecture: "Lfm2DSparkDraftModel".into(),
            vocab_size: 16,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_is_neox_style: false,
            block_size: 4,
            mask_token_id: 1,
            target_layer_ids: vec![0, 1],
            num_target_layers: Some(2),
            markov_rank: 32,
            eos_token_ids: vec![],
        };

        let q_dim = cfg.num_attention_heads * cfg.head_dim; // 16
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim; // 8
        let hs = cfg.hidden_size; // 32
        let inter = cfg.intermediate_size; // 64

        // Fill q_proj rows with row index, k_proj rows with 100 + row index, v_proj with 200 + row index
        let mut q_proj = vec![0.0f32; q_dim * hs];
        for r in 0..q_dim {
            for c in 0..hs {
                q_proj[r * hs + c] = r as f32;
            }
        }
        let mut k_proj = vec![0.0f32; kv_dim * hs];
        for r in 0..kv_dim {
            for c in 0..hs {
                k_proj[r * hs + c] = 100.0 + r as f32;
            }
        }
        let mut v_proj = vec![0.0f32; kv_dim * hs];
        for r in 0..kv_dim {
            for c in 0..hs {
                v_proj[r * hs + c] = 200.0 + r as f32;
            }
        }
        let q_norm: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let k_norm: Vec<f32> = (0..8).map(|i| 10.0 + i as f32).collect();
        let ones_hs = vec![1.0f32; hs];
        let fc = vec![0.1f32; hs * cfg.aux_dim()];
        let o_proj = vec![0.1f32; hs * q_dim];
        let gate_up = vec![0.1f32; inter * hs];
        let down = vec![0.1f32; hs * inter];
        let mw = vec![0.1f32; cfg.vocab_size * cfg.markov_rank];
        let cw = vec![0.1f32; hs + cfg.markov_rank];
        let cb = vec![0.0f32; 1];

        let raw = build_synthetic_safetensors(&[
            ("fc.weight", &[hs, cfg.aux_dim()], &fc),
            ("hidden_norm.weight", &[hs], &ones_hs),
            ("norm.weight", &[hs], &ones_hs),
            ("markov_head.markov_w1.weight", &[cfg.vocab_size, cfg.markov_rank], &mw),
            ("markov_head.markov_w2.weight", &[cfg.vocab_size, cfg.markov_rank], &mw),
            ("confidence_head.proj.weight", &[1, hs + cfg.markov_rank], &cw),
            ("confidence_head.proj.bias", &[1], &cb),
            ("layers.0.input_layernorm.weight", &[hs], &ones_hs),
            ("layers.0.post_attention_layernorm.weight", &[hs], &ones_hs),
            ("layers.0.self_attn.q_proj.weight", &[q_dim, hs], &q_proj),
            ("layers.0.self_attn.k_proj.weight", &[kv_dim, hs], &k_proj),
            ("layers.0.self_attn.v_proj.weight", &[kv_dim, hs], &v_proj),
            ("layers.0.self_attn.o_proj.weight", &[hs, q_dim], &o_proj),
            ("layers.0.self_attn.q_norm.weight", &[8], &q_norm),
            ("layers.0.self_attn.k_norm.weight", &[8], &k_norm),
            ("layers.0.mlp.gate_proj.weight", &[inter, hs], &gate_up),
            ("layers.0.mlp.up_proj.weight", &[inter, hs], &gate_up),
            ("layers.0.mlp.down_proj.weight", &[hs, inter], &down),
        ]);

        let st = SafetensorsFile::from_bytes(raw).unwrap();
        let loader = DSparkLoader::from_parts(cfg, st).unwrap();

        // q_norm / k_norm permuted as [0, 2, 4, 6, 1, 3, 5, 7]
        assert_eq!(
            loader.read_vector_f32(DSparkTensor::LayerQNorm(0)).unwrap(),
            vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]
        );
        assert_eq!(
            loader.read_vector_f32(DSparkTensor::LayerKNorm(0)).unwrap(),
            vec![10.0, 12.0, 14.0, 16.0, 11.0, 13.0, 15.0, 17.0]
        );

        // q_proj permuted per head (head 0: 0,2,4,6,1,3,5,7; head 1: 8,10,12,14,9,11,13,15)
        let qm = loader.read_matrix_f32(DSparkTensor::LayerQProj(0)).unwrap();
        let got_q_rows: Vec<f32> = (0..q_dim).map(|r| qm[r * hs]).collect();
        assert_eq!(
            got_q_rows,
            vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0, 8.0, 10.0, 12.0, 14.0, 9.0, 11.0, 13.0, 15.0]
        );

        // stream_matrix_rows_f32 matches read_matrix_f32
        let mut streamed_rows = Vec::new();
        loader
            .stream_matrix_rows_f32(DSparkTensor::LayerQProj(0), |_r, row| {
                streamed_rows.push(row[0]);
                Ok(())
            })
            .unwrap();
        assert_eq!(streamed_rows, got_q_rows);

        // v_proj is NEVER reordered
        let vm = loader.read_matrix_f32(DSparkTensor::LayerVProj(0)).unwrap();
        let got_v_rows: Vec<f32> = (0..kv_dim).map(|r| vm[r * hs]).collect();
        assert_eq!(got_v_rows, vec![200.0, 201.0, 202.0, 203.0, 204.0, 205.0, 206.0, 207.0]);

        // Quantize helpers succeed with non-neox reorder
        let (q8, r8, c8) = loader.quantize_matrix_q8_g32(DSparkTensor::LayerQProj(0), 2).unwrap();
        assert_eq!((r8, c8), (q_dim, hs));
        assert!(!q8.is_empty());
        let (q4, r4, c4) = loader
            .quantize_matrix_q4_g32(DSparkTensor::LayerKProj(0), false, 2)
            .unwrap();
        assert_eq!((r4, c4), (kv_dim, hs));
        assert!(!q4.is_empty());
    }
}
