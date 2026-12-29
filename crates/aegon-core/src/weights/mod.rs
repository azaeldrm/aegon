use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use crate::config::{Gemma4Config, LayerType, ModelArch, Qwen35Config, Qwen4MoeConfig};
use crate::dory2::Dory2Config;
pub use crate::format::{ExpertDType, decode_expert_map_entry, encode_expert_map_entry};
use crate::format::{
    AEGON_MAGIC, AegonFile, ArchId, DATA_ALIGN, DType, EXPERT_ALIGN, MmapFile, align_up,
};
use crate::gguf::{GGUF_MAGIC, GgmlType, GgufFile, GgufValue};
use crate::gguf_quant::dequantize_gguf_row;
use crate::json::{JsonValue, parse_json};
use crate::quant::{
    bf16_to_f32, dequantize_row_packed_q4_g32, dequantize_row_packed_q8_g32,
    dequantize_row_q2_g32, dequantize_row_q2_g64, dequantize_row_q3_g32_bytes,
    dequantize_row_q4_g32, f16_to_f32, q2_g32_scales_offset, q2_g32_total_bytes,
    q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes,
    q8_row_stride_bytes, quantize_row_q2_g32_mse, quantize_row_q2_g64, quantize_row_q3_g32,
    quantize_row_q4_g32, quantize_row_q4_g32_mse,
};
use crate::tokenizer::AegonTokenizer;

#[derive(Clone)]
pub enum WeightSource {
    Aegon(Arc<AegonFile>),
    Gguf(Arc<GgufFile>),
    HfSafetensors(Arc<HfSafetensorsSource>),
}

mod gguf_source;
mod hf_read;
mod hf_safetensors;
mod soa_encode;
mod views;

pub use hf_safetensors::{HfSafetensorsSource, HfSkippedSummary};
use hf_safetensors::{HfArchConfig, LogicalHfTensor, StShardTensor};
pub use views::{
    AegonExpertLocation, AegonExpertTensor, TensorView, aegon_expert_matrix_stride,
    interior_page_range,
};
use views::{
    aegon_expert_slice_and_loc, dequantize_view_row, madvise_dontneed_interior,
    madvise_random_interior,
};

#[cfg(test)]
mod tests;
