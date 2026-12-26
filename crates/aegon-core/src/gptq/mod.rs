use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::format::ExpertDType;
use crate::gguf_quant::dequantize_gguf_row;
use crate::quant::{
    dequantize_row_q2_g32, dequantize_row_q2_g64, dequantize_row_q3_g32_bytes, f16_to_f32,
    f32_to_f16, find_q2_mse_scale, find_q3_mse_scale, fwht_inplace, q2_g32_scales_offset,
    q2_g64_scales_offset, q3_g32_hi1_offset, q3_g32_scales_offset, quantize_row_q2_g32_mse,
    quantize_row_q2_g64, quantize_row_q3_g32,
};
use crate::weights::{TensorView, WeightSource};

pub const GPTQ_BLOCK_SIZE: usize = 128;

pub const GPTQ_DAMP_GATE_UP: f64 = 0.70;

pub const GPTQ_DAMP_DOWN: f64 = 1.00;

pub const GPTQ_DAMP_Q3_GATE_UP: f64 = 0.15;

pub const GPTQ_DAMP_Q3_DOWN: f64 = 0.25;

pub const GPTQ_DAMP_Q4_TRUNK: f64 = 0.01;

pub const DEFAULT_MOE_MIXED_ALPHA: f64 = 0.50;

pub const DEFAULT_MOE_MIXED_PIN_SUPER: usize = 20;

pub const DOWN_SUPPLEMENT_GAMMA: f32 = 0.1;

mod calib;
mod hessian;
mod mixed_alloc;
mod quantize;
mod trunk_hess;

pub use calib::{CalibLayer, CalibMeta, CalibReport, CalibSplit};
pub use hessian::{
    compute_hessian, compute_hinv_chol, compute_hinv_chol_parallel, ledoit_wolf_shrink_inplace,
    try_compute_hinv_chol_parallel,
};
use hessian::{sgemm_nt, sgemm_sub_strided};
pub use mixed_alloc::{
    ExpertSensitivity, LayerAllocSummary, MixedAllocConfig, MixedAllocPlan,
    allocate_mixed_experts, allocate_mixed_experts_from_layer, compute_layer_expert_sensitivities,
    compute_layer_expert_sensitivities_with,
};
pub use quantize::{
    ErrorAccum, LayerCalibMetrics, gptq_quantize_q2, gptq_quantize_q3_g32, gptq_quantize_q4_g32_mse,
    gptq_quantize_q4_g32_mse_parallel, gptq_quantize_q4_g32_mse_slice, pack_expert_gptq,
    pack_expert_gptq_fmt, rtn_quantize_matrix_fmt,
};
use quantize::{rtn_quantize_dequant_fmt, silu};
#[cfg(test)]
use quantize::{accum_weighted_output_error, rtn_quantize_dequant_q2};
pub use trunk_hess::{
    TrunkHessDir, TrunkHessMeta, fwht_inplace_f64, load_triu_f64_hessian,
    rotate_hessian_fwht_f64, write_triu_f64_hessian,
};

#[cfg(test)]
mod tests;
