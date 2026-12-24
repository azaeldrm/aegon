//! Streaming Safetensors or GGUF -> `.aegon` v1 quantizer & packer.
//!
//! Supports Gemma 4 (E2B / E4B), Qwen3.5, and Qwen4 MoE (including contiguous `Q2_G32` experts)
//! with streaming low-RAM I/O, atomic `<output>.tmp` -> `<output>` writes, monotonic progress
//! reporting, and prompt cancellation with partial-file cleanup.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use crate::config::{
    ConvMixConfig, DenseLayerKind, Gemma4Config, LayerType, ModelArch, MoeFfnConfig, Qwen35Config,
};
use crate::format::{
    AEGON_VERSION, AegonFile, AegonWriter, ArchId, DATA_ALIGN, DType, EXPERT_ALIGN,
    EXPS_MAP_MAX_LOCAL_IDX, ExpertDType, HEADER_SIZE, RawFileHeader, TENSOR_ENTRY_SIZE,
    TENSOR_FLAG_EXPERT_ALIGN_4K, TensorEntry, align_up, encode_expert_map_entry,
};
use crate::gguf_quant::dequantize_gguf_row;
use crate::gptq::{
    CalibLayer, CalibMeta, CalibReport, CalibSplit, DEFAULT_MOE_MIXED_ALPHA,
    DEFAULT_MOE_MIXED_PIN_SUPER, ExpertSensitivity, GPTQ_DAMP_GATE_UP, GPTQ_DAMP_Q3_GATE_UP,
    GPTQ_DAMP_Q4_TRUNK, LayerCalibMetrics, MixedAllocConfig, MixedAllocPlan, TrunkHessDir,
    allocate_mixed_experts_from_layer, compute_hessian, compute_hinv_chol,
    compute_layer_expert_sensitivities_with, gptq_quantize_q4_g32_mse_slice, pack_expert_gptq_fmt,
    rtn_quantize_matrix_fmt,
};
use crate::json::{JsonValue, parse_json};
use crate::quant::{
    bf16_to_f32, f16_to_f32, f32_to_f16, fwht_inplace, q2_g32_scales_offset, q2_g32_total_bytes,
    q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes,
    quantize_row_packed_q4_g32, quantize_row_packed_q4_g32_mse, quantize_row_q2_g32, quantize_row_q2_g32_mse, quantize_row_q2_g64,
    quantize_row_q3_g32, quantize_row_q4_g32, quantize_row_q4_g32_mse,
};
use crate::tokenizer::AegonTokenizer;
use crate::vision_model::{VisionArch, VisionConfig, VisionWeights};
use crate::weights::{
    HfSafetensorsSource, HfSkippedSummary, TensorView, WeightSource, aegon_expert_matrix_stride,
};

mod options;
mod report;
mod progress;
mod vision_tensors;
mod safetensors;
mod st_tensors;
mod moe;
mod gguf_tensors;
mod estimate;
mod from_weights;
mod repack;
mod hf_config;
mod hf_tensors;
mod hf_dense;
mod from_safetensors;

pub use options::*;
pub use report::*;
pub use progress::*;
use vision_tensors::*;
use safetensors::*;
use st_tensors::*;
use moe::*;
use gguf_tensors::*;
pub use estimate::*;
use from_weights::*;
pub use repack::*;
use hf_config::*;
use hf_tensors::*;
use hf_dense::*;
use from_safetensors::*;

/// Stream-pack a GGUF file (or HuggingFace Safetensors directory) into an `.aegon` v1 archive.
///
/// Writes to `<output>.tmp` and renames atomically to `output` on success.
/// `progress` is called monotonically from `0.0` up to `1.0`; returning `false` cancels
/// packing promptly, deletes the partial `<output>.tmp`, and returns `Err(PackError::Cancelled)`.
pub fn pack_file(
    input: &Path,
    output: &Path,
    opts: &PackOptions,
    progress: &mut dyn FnMut(PackProgress) -> bool,
) -> Result<PackSummary, PackError> {
    pack_file_with_vision(input, None, output, opts, progress)
}

/// Stream-pack a text model and optional `mmproj` vision encoder GGUF into a single `.aegon` v1 archive.
///
/// When `vision` is `None`, the output is byte-identical to [`pack_file`]. When `vision` is `Some`,
/// the vision file is opened and checked against the text model before any output bytes are written.
pub fn pack_file_with_vision(
    input: &Path,
    vision: Option<&Path>,
    output: &Path,
    opts: &PackOptions,
    progress: &mut dyn FnMut(PackProgress) -> bool,
) -> Result<PackSummary, PackError> {
    if input.as_os_str().is_empty() || output.as_os_str().is_empty() {
        return Err(PackError::InvalidArg("input and output paths must not be empty".into()));
    }
    if let Some(vp) = vision {
        if vp.as_os_str().is_empty() {
            return Err(PackError::InvalidArg("vision path must not be empty".into()));
        }
    }
    let eff_had = opts.effective_had_log2();
    if !matches!(eff_had, 0 | 6 | 7) {
        return Err(PackError::InvalidArg(format!(
            "unsupported had_log2 {eff_had} (expected 0, 6, or 7)"
        )));
    }
    if opts.calib_dir.is_none() && (opts.calib_report.is_some() || opts.calib_holdout.is_some()) {
        return Err(PackError::InvalidArg(
            "--calib-report and --calib-holdout/--calib-all-tokens require --calib".into(),
        ));
    }
    if let Some(budget) = opts.moe_mixed_budget {
        if opts.calib_dir.is_none() {
            return Err(PackError::InvalidArg(
                "--moe-mixed requires --calib".into(),
            ));
        }
        if !budget.is_finite() || budget <= 0.0 {
            return Err(PackError::InvalidArg(format!(
                "invalid --moe-mixed budget {budget} (must be finite and > 0)"
            )));
        }
        if !opts.moe_mixed_alpha.is_finite() || !(0.0..=1.0).contains(&opts.moe_mixed_alpha) {
            return Err(PackError::InvalidArg(format!(
                "invalid --moe-mixed-alpha {} (must be in [0.0, 1.0])",
                opts.moe_mixed_alpha
            )));
        }
    }
    let meta = std::fs::metadata(input)
        .map_err(|e| PackError::Io(format!("stat {}: {e}", input.display())))?;
    let vision_weights = match vision {
        Some(vp) => Some(open_vision_weights(vp)?),
        None => None,
    };
    let mut tracker = ProgressTracker::new(progress);
    tracker.emit("Opening model", 0.0)?;

    if meta.is_file() {
        pack_from_gguf(input, vision_weights.as_ref(), output, opts, &mut tracker)
    } else if meta.is_dir() {
        pack_from_safetensors_dir(input, vision_weights.as_ref(), output, opts, &mut tracker)
    } else {
        Err(PackError::InvalidArg(format!(
            "input path is neither a file nor a directory: {}",
            input.display()
        )))
    }
}

#[cfg(test)]
mod tests;
