//! Streaming Safetensors or GGUF -> `.aegon` v1 quantizer & packer.
//!
//! Supports Gemma 4 (E2B / E4B), Qwen3.5, and Qwen4 MoE (including contiguous `Q2_G32` experts)
//! with streaming low-RAM I/O, atomic `<output>.tmp` -> `<output>` writes, monotonic progress
//! reporting, and prompt cancellation with partial-file cleanup.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use crate::config::{Gemma4Config, LayerType, ModelArch};
use crate::format::{AegonWriter, ArchId, DType, EXPS_MAP_MAX_LOCAL_IDX, ExpertDType, encode_expert_map_entry};
use crate::gguf_quant::dequantize_gguf_row;
use crate::gptq::{
    CalibLayer, CalibMeta, CalibReport, CalibSplit, DEFAULT_MOE_MIXED_ALPHA,
    DEFAULT_MOE_MIXED_PIN_SUPER, ExpertSensitivity, GPTQ_DAMP_GATE_UP, GPTQ_DAMP_Q3_GATE_UP,
    LayerCalibMetrics, MixedAllocConfig, MixedAllocPlan, allocate_mixed_experts, compute_hessian,
    compute_hinv_chol, compute_layer_expert_sensitivities, pack_expert_gptq, pack_expert_gptq_fmt,
    rtn_quantize_matrix_fmt,
};
use crate::json::{JsonValue, parse_json};
use crate::quant::{
    bf16_to_f32, f16_to_f32, f32_to_f16, fwht_inplace, q2_g32_scales_offset, q2_g32_total_bytes,
    q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes,
    quantize_row_packed_q4_g32, quantize_row_q2_g32, quantize_row_q2_g32_mse, quantize_row_q2_g64,
    quantize_row_q3_g32, quantize_row_q4_g32, quantize_row_q4_g32_mse,
};
use crate::tokenizer::AegonTokenizer;
use crate::vision_model::{VisionArch, VisionConfig, VisionWeights};
use crate::weights::{TensorView, WeightSource};

/// Default Hadamard block size for `--profile q2_m` (B=64, `had_log2 = 6`).
pub const DEFAULT_HADAMARD_BLOCK: usize = 64;

/// Parse a CLI `--hadamard-block` value (`"64"` or `"128"`) into its `log2(block_size)` (`6` or `7`).
pub fn parse_hadamard_block(val: &str) -> Result<u32, String> {
    match val {
        "64" => Ok(6),
        "128" => Ok(7),
        other => Err(format!(
            "invalid --hadamard-block '{other}' (expected 64 or 128)"
        )),
    }
}

/// Quantization profile for packing trunk linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackProfile {
    /// All trunk linear projections at Q4_G32 (default, 100% backward compatible).
    Q4,
    /// Zero-quality-loss mixed-precision: middle-layer (`1..num_layers-2`) MLP gate/up/down at Q3_G32,
    /// keeping Layer 0, final 2 layers, all Attention/DeltaNet, PLE, embed/lm_head at Q4_G32.
    Q3M,
    /// Speed-focused mixed-precision: middle-layer (`1..num_layers-2`) MLP + Attn/DeltaNet
    /// projections with `cols >= 512 && cols % 512 == 0` at Q3_G32, keeping Layer 0, final 2 layers,
    /// PLE, embed/lm_head at Q4_G32.
    Q3S,
    /// Sub-3-bit QuaRot Hadamard + mixed-precision:
    /// - First & last 2 layers (`l == 0 || l + 2 >= num_layers`): rotated MSE `Q4_G32` (4.50 bpw) for every trunk matrix
    /// - MoE shared expert (`ffn_{gate,up,down}_shexp`): rotated MSE `Q4_G32` (4.50 bpw) in every layer
    /// - Full-Attention `attn_v`/`attn_output`: rotated MSE `Q4_G32` (4.50 bpw); `attn_q`/`attn_k`: rotated MSE `Q3_G32` (3.50 bpw) when eligible, else `Q4_G32`
    /// - Middle Sliding-Attention / DeltaNet (`attn_qkv_gate`, `attn_qkv`, `attn_gate`, `ssm_out`, sliding `q/k/v/o`): rotated MSE `Q3_G32` (3.50 bpw) when eligible, else `Q4_G32`
    /// - Middle dense MLP (`ffn_{gate,up,down}`): rotated MSE `Q2_G64` (2.25 bpw) / `Q2_G32` (2.50 bpw)
    /// - MoE routed experts (`exps_q2g32`/`exps_q2g64`): rotated MSE `Q2_G32` (2.50 bpw) / `Q2_G64` (2.25 bpw)
    /// - Embeddings, lm_head, norms, routers, PLE, HC: unchanged from `q3_m` (never rotated).
    Q2M,
}

/// Logical category of a trunk projection used by [`PackProfile::trunk_quant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrunkKind {
    /// Full-attention query / key projections (`attn_q`, `attn_k`, `q`, `k`).
    FullAttnQk,
    /// Full-attention value / output projections (`attn_v`, `attn_output`, `v`, `o`).
    FullAttnVo,
    /// Sliding-window attention or Gated DeltaNet projections (`attn_qkv_gate`, `attn_qkv`, `attn_gate`, `ssm_out`, sliding `q/k/v/o`).
    SlidingOrDeltaNet,
    /// Dense FFN / MLP projections (`ffn_gate`, `ffn_up`, `ffn_down`, `gate`, `up`, `down`).
    Mlp,
    /// MoE shared-expert projections (`ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`).
    SharedExpert,
}

/// Target quantized matrix format chosen for a trunk projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixQuant {
    Q4G32,
    Q3G32,
    Q2G32,
    Q2G64,
}

impl PackProfile {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "q4" => Ok(Self::Q4),
            "q3_m" => Ok(Self::Q3M),
            "q3_s" => Ok(Self::Q3S),
            "q2_m" => Ok(Self::Q2M),
            other => Err(format!(
                "unknown --profile '{other}' (expected q4, q3_m, q3_s, or q2_m)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q4 => "q4",
            Self::Q3M => "q3_m",
            Self::Q3S => "q3_s",
            Self::Q2M => "q2_m",
        }
    }

    #[inline]
    pub fn is_middle_layer(layer: usize, num_layers: usize) -> bool {
        layer >= 1 && layer + 2 < num_layers
    }

    #[inline]
    pub fn is_edge_layer_q2m(layer: usize, num_layers: usize) -> bool {
        layer == 0 || layer + 2 >= num_layers
    }

    #[inline]
    pub fn want_q3_mlp(self, layer: usize, num_layers: usize) -> bool {
        matches!(self, Self::Q3M | Self::Q3S) && Self::is_middle_layer(layer, num_layers)
    }

    #[inline]
    pub fn want_q3_attn(self, layer: usize, num_layers: usize) -> bool {
        matches!(self, Self::Q3S) && Self::is_middle_layer(layer, num_layers)
    }

    #[inline]
    pub fn eligible_q3_cols(cols: usize) -> bool {
        cols >= 512 && cols % 512 == 0
    }

    /// Choose target quantization format for a trunk matrix `(layer, num_layers, kind, cols)`.
    #[inline]
    pub fn trunk_quant(
        self,
        layer: usize,
        num_layers: usize,
        kind: TrunkKind,
        cols: usize,
    ) -> MatrixQuant {
        match self {
            Self::Q4 => MatrixQuant::Q4G32,
            Self::Q3M => {
                if kind == TrunkKind::Mlp
                    && Self::is_middle_layer(layer, num_layers)
                    && Self::eligible_q3_cols(cols)
                {
                    MatrixQuant::Q3G32
                } else {
                    MatrixQuant::Q4G32
                }
            }
            Self::Q3S => {
                if kind != TrunkKind::SharedExpert
                    && Self::is_middle_layer(layer, num_layers)
                    && Self::eligible_q3_cols(cols)
                {
                    MatrixQuant::Q3G32
                } else {
                    MatrixQuant::Q4G32
                }
            }
            Self::Q2M => {
                if Self::is_edge_layer_q2m(layer, num_layers) {
                    return MatrixQuant::Q4G32;
                }
                match kind {
                    TrunkKind::SharedExpert | TrunkKind::FullAttnVo => MatrixQuant::Q4G32,
                    TrunkKind::FullAttnQk | TrunkKind::SlidingOrDeltaNet => {
                        if Self::eligible_q3_cols(cols) {
                            MatrixQuant::Q3G32
                        } else {
                            MatrixQuant::Q4G32
                        }
                    }
                    TrunkKind::Mlp => {
                        if cols >= 64 && cols % 64 == 0 {
                            MatrixQuant::Q2G64
                        } else if cols >= 32 && cols % 32 == 0 {
                            MatrixQuant::Q2G32
                        } else {
                            MatrixQuant::Q4G32
                        }
                    }
                }
            }
        }
    }

    /// Returns `had_log2` (`6` for B=64, `7` for B=128) for a trunk input group whose members have
    /// column widths `group_cols`, or `0` if not rotated.
    #[inline]
    pub fn trunk_group_had_log2(self, had_log2: u32, group_cols: &[usize]) -> u32 {
        if self != Self::Q2M || had_log2 == 0 {
            return 0;
        }
        let block = 1usize << had_log2;
        if group_cols.iter().all(|&c| c > 0 && c % block == 0) {
            had_log2
        } else {
            0
        }
    }
}

/// Options controlling `pack_file`.
#[derive(Debug, Clone, PartialEq)]
pub struct PackOptions {
    pub profile: PackProfile,
    /// Force MSE-optimal clipping on Q4_G32 tensors (also enabled automatically for non-`Q4` profiles).
    pub mse_q4: bool,
    /// Pack MoE routed experts using MSE-clipped `Q2_G64` (2.25 bpw, `-10%` slot size) instead of
    /// `Q2_G32` (2.50 bpw). Enabled automatically for `Q3M`/`Q3S` profiles and via `--moe-g64`.
    pub moe_q2_g64: bool,
    /// Hadamard rotation `log2(block_size)` used when `profile == PackProfile::Q2M` (`6` for B=64, `7` for B=128, `0` to disable).
    pub had_log2: u32,
    /// Print CLI-style progress lines to stderr (false by default for library / C ABI callers).
    pub verbose_stderr: bool,
    /// Optional calibration capture directory for GPTQ rounding of Qwen4 MoE routed experts.
    /// When `None`, expert quantization is unchanged (byte-identical RTN).
    pub calib_dir: Option<PathBuf>,
    /// Optional JSON path for per-layer RTN vs GPTQ activation-weighted output error metrics.
    pub calib_report: Option<PathBuf>,
    /// Override whether calibration uses an 80/20 train/holdout split (by doc).
    /// `None` defaults to `true` when `calib_report.is_some()` and `false` otherwise (fit on 100%).
    pub calib_holdout: Option<bool>,
    /// Stage 3 per-expert mixed-precision (`{Q2_G64, Q3_G32}`) byte budget multiplier relative to
    /// uniform `Q2_G32` expert bytes (e.g. `Some(1.00)`). Requires `calib_dir.is_some()`.
    pub moe_mixed_budget: Option<f64>,
    /// Empirical-Bayes shrinkage factor `α ∈ [0.0, 1.0]` toward each layer's mean sensitivity
    /// (default `0.50`). Used only when `moe_mixed_budget.is_some()`.
    pub moe_mixed_alpha: f64,
    /// If `true`, normalize per-expert sensitivity by each layer's total output signal energy
    /// (`false` = raw objective, default). Used only when `moe_mixed_budget.is_some()`.
    pub moe_mixed_layer_norm: bool,
    /// Number of top SuMoE super experts (`S_max`) pinned to `Q3_G32` regardless of slope
    /// (default `20`). Used only when `moe_mixed_budget.is_some()`.
    pub moe_mixed_pin_super: usize,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self::new(PackProfile::Q4)
    }
}

impl PackOptions {
    pub fn new(profile: PackProfile) -> Self {
        Self {
            profile,
            mse_q4: profile != PackProfile::Q4,
            moe_q2_g64: matches!(profile, PackProfile::Q3M | PackProfile::Q3S),
            had_log2: DEFAULT_HADAMARD_BLOCK.trailing_zeros(),
            verbose_stderr: false,
            calib_dir: None,
            calib_report: None,
            calib_holdout: None,
            moe_mixed_budget: None,
            moe_mixed_alpha: DEFAULT_MOE_MIXED_ALPHA,
            moe_mixed_layer_norm: false,
            moe_mixed_pin_super: DEFAULT_MOE_MIXED_PIN_SUPER,
        }
    }

    #[inline]
    pub fn effective_calib_holdout(&self) -> bool {
        self.calib_holdout.unwrap_or(self.calib_report.is_some())
    }

    #[inline]
    pub fn effective_mse_q4(&self) -> bool {
        self.mse_q4 || self.profile != PackProfile::Q4
    }

    #[inline]
    pub fn effective_had_log2(&self) -> u32 {
        if self.profile == PackProfile::Q2M {
            self.had_log2
        } else {
            0
        }
    }
}

/// Progress update emitted during `pack_file`.
#[derive(Debug, Clone)]
pub struct PackProgress {
    /// Human-readable stage text (UTF-8).
    pub stage: String,
    /// Output bytes written so far (estimated work completed).
    pub done: u64,
    /// Total estimated output bytes (0 before header/metadata is parsed).
    pub total: u64,
    /// Monotonically non-decreasing fraction in `[0.0, 1.0]`.
    pub fraction: f32,
}

/// Error type returned by `pack_file`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError {
    /// Packing was cancelled via the progress callback returning `false`.
    Cancelled,
    /// Invalid arguments (e.g. non-file/non-directory path).
    InvalidArg(String),
    /// Filesystem / I/O failure.
    Io(String),
    /// Unsupported or malformed model/tensor format.
    Format(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "packing cancelled"),
            Self::InvalidArg(m) | Self::Io(m) | Self::Format(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for PackError {}

/// Per-dtype tensor and byte statistics collected during packing.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PackStats {
    pub q3_tensors: usize,
    pub q3_bytes: u64,
    pub q4_soa_tensors: usize,
    pub q4_soa_bytes: u64,
    pub q4_row_tensors: usize,
    pub q4_row_bytes: u64,
    pub q2_g32_tensors: usize,
    pub q2_g32_bytes: u64,
    pub q2_g64_tensors: usize,
    pub q2_g64_bytes: u64,
    pub f16_tensors: usize,
    pub f16_bytes: u64,
    pub f32_tensors: usize,
    pub f32_bytes: u64,
    pub rotated_tensors: usize,
    pub trunk_elems: u64,
    pub trunk_bytes: u64,
}

impl PackStats {
    pub fn record_trunk(&mut self, rows: usize, cols: usize, bytes: u64) {
        self.trunk_elems += (rows as u64) * (cols as u64);
        self.trunk_bytes += bytes;
    }

    pub fn trunk_bpw(&self) -> f64 {
        if self.trunk_elems == 0 {
            0.0
        } else {
            (self.trunk_bytes as f64 * 8.0) / (self.trunk_elems as f64)
        }
    }

    /// Print the CLI tensor breakdown. `had_log2` is the effective Hadamard block (`0` when unrotated).
    pub fn print(&self, profile: PackProfile, use_mse_q4: bool, had_log2: u32) {
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        let q4_total_t = self.q4_soa_tensors + self.q4_row_tensors;
        let q4_total_b = self.q4_soa_bytes + self.q4_row_bytes;
        let had_b = if profile == PackProfile::Q2M && had_log2 > 0 {
            1usize << had_log2
        } else {
            0
        };
        eprintln!(
            "Tensor breakdown (profile={}, mse_q4={}, had_block={}):",
            profile.as_str(),
            use_mse_q4,
            had_b
        );
        if self.q2_g64_tensors > 0 {
            eprintln!(
                "  Q2_G64 (SoA):        {:>4} tensors, {:>8.2} MB ({} bytes)",
                self.q2_g64_tensors,
                mb(self.q2_g64_bytes),
                self.q2_g64_bytes
            );
        }
        if self.q2_g32_tensors > 0 {
            eprintln!(
                "  Q2_G32 (SoA/MoE):    {:>4} tensors, {:>8.2} MB ({} bytes)",
                self.q2_g32_tensors,
                mb(self.q2_g32_bytes),
                self.q2_g32_bytes
            );
        }
        eprintln!(
            "  Q3_G32 (SoA):        {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.q3_tensors,
            mb(self.q3_bytes),
            self.q3_bytes
        );
        eprintln!(
            "  Q4_G32 (SoA):        {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.q4_soa_tensors,
            mb(self.q4_soa_bytes),
            self.q4_soa_bytes
        );
        eprintln!(
            "  Q4_G32 (row-packed): {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.q4_row_tensors,
            mb(self.q4_row_bytes),
            self.q4_row_bytes
        );
        eprintln!(
            "  Q4_G32 (total):      {:>4} tensors, {:>8.2} MB ({} bytes)",
            q4_total_t,
            mb(q4_total_b),
            q4_total_b
        );
        if self.f16_tensors > 0 {
            eprintln!(
                "  F16:                 {:>4} tensors, {:>8.2} MB ({} bytes)",
                self.f16_tensors,
                mb(self.f16_bytes),
                self.f16_bytes
            );
        }
        eprintln!(
            "  F32:                 {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.f32_tensors,
            mb(self.f32_bytes),
            self.f32_bytes
        );
        if self.trunk_elems > 0 {
            eprintln!(
                "  Trunk bpw:           {:.3} bpw ({:.2} MB over {:.2}M trunk weights, {} rotated tensors)",
                self.trunk_bpw(),
                mb(self.trunk_bytes),
                self.trunk_elems as f64 / 1e6,
                self.rotated_tensors
            );
        }
    }
}

/// Summary returned upon successful completion of `pack_file`.
#[derive(Debug, Clone)]
pub struct PackSummary {
    pub arch: ModelArch,
    pub profile: PackProfile,
    pub mse_q4: bool,
    pub had_log2: u32,
    pub stats: PackStats,
    pub output_bytes: u64,
    pub elapsed_secs: f64,
}

/// Constructs `<output>.tmp` in the same directory so the final rename is atomic.
pub fn tmp_path_for(output: &Path) -> PathBuf {
    let mut os = output.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

struct TmpFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TmpFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TmpFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

struct ProgressTracker<'a> {
    cb: &'a mut dyn FnMut(PackProgress) -> bool,
    done: u64,
    total: u64,
    last_fraction: f32,
}

impl<'a> ProgressTracker<'a> {
    fn new(cb: &'a mut dyn FnMut(PackProgress) -> bool) -> Self {
        Self {
            cb,
            done: 0,
            total: 0,
            last_fraction: 0.0,
        }
    }

    fn set_total(&mut self, total: u64) {
        self.total = total;
    }

    fn emit(&mut self, stage: impl Into<String>, fraction: f32) -> Result<(), PackError> {
        let clamped = fraction.clamp(self.last_fraction, 1.0);
        self.last_fraction = clamped;
        let cont = (self.cb)(PackProgress {
            stage: stage.into(),
            done: self.done.min(self.total),
            total: self.total,
            fraction: clamped,
        });
        if cont {
            Ok(())
        } else {
            Err(PackError::Cancelled)
        }
    }

    fn advance(&mut self, bytes: u64, stage: impl Into<String>) -> Result<(), PackError> {
        self.done = self.done.saturating_add(bytes);
        let frac = if self.total > 0 {
            let ratio = (self.done as f64 / self.total as f64).clamp(0.0, 1.0);
            (0.02 + 0.96 * ratio) as f32
        } else {
            0.02
        };
        let clamped = frac.clamp(self.last_fraction, 0.98);
        self.last_fraction = clamped;
        let cont = (self.cb)(PackProgress {
            stage: stage.into(),
            done: self.done.min(self.total),
            total: self.total,
            fraction: clamped,
        });
        if cont {
            Ok(())
        } else {
            Err(PackError::Cancelled)
        }
    }

    fn finish(&mut self) {
        self.done = self.total;
        self.last_fraction = 1.0;
        let _ = (self.cb)(PackProgress {
            stage: "Complete".to_string(),
            done: self.total,
            total: self.total,
            fraction: 1.0,
        });
    }
}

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

// ---------------------------------------------------------------------------
// Vision encoder packing helpers
// ---------------------------------------------------------------------------

struct PlannedVisionTensor {
    name: String,
    shape: Vec<u64>,
    out_dtype: DType,
    convert_f32_to_f16: bool,
    out_bytes: u64,
}

fn open_vision_weights(path: &Path) -> Result<VisionWeights, PackError> {
    VisionWeights::open_gguf(path).map_err(|e| {
        if e.starts_with("open ") || e.starts_with("stat ") || e.starts_with("mmap failed:") {
            PackError::Io(e)
        } else {
            PackError::Format(e)
        }
    })
}

fn validate_vision_compat(
    text_arch: ModelArch,
    hidden_size: usize,
    vw: &VisionWeights,
) -> Result<(), PackError> {
    let expected = match text_arch {
        ModelArch::Gemma4 => VisionArch::Gemma4,
        ModelArch::Qwen35 => VisionArch::Qwen35,
        ModelArch::Qwen4Moe => {
            return Err(PackError::Format(
                "vision encoder packing is only supported for Gemma 4 and Qwen3.5 text models".into(),
            ));
        }
    };
    if vw.cfg.arch != expected {
        return Err(PackError::Format(format!(
            "vision architecture {:?} does not match text architecture {:?}",
            vw.cfg.arch, text_arch
        )));
    }
    if vw.cfg.out_dim != hidden_size {
        return Err(PackError::Format(format!(
            "vision out_dim {} does not match text hidden_size {hidden_size}",
            vw.cfg.out_dim
        )));
    }
    Ok(())
}

/// True if every F32 value in `raw_f32` is finite and converts to F16 with max error < 1e-3 * max_abs.
fn can_downcast_f32_to_f16(raw_f32: &[u8]) -> bool {
    if raw_f32.is_empty() || raw_f32.len() % 4 != 0 {
        return false;
    }
    let mut max_abs = 0.0f32;
    let mut max_err = 0.0f32;
    for ch in raw_f32.chunks_exact(4) {
        let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        if !v.is_finite() {
            return false;
        }
        let r = f16_to_f32(f32_to_f16(v));
        if !r.is_finite() {
            return false;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        let err = (v - r).abs();
        if err > max_err {
            max_err = err;
        }
    }
    max_abs > 0.0 && max_err < 1e-3 * max_abs
}

fn plan_vision_tensors(vw: &VisionWeights) -> Result<(Vec<PlannedVisionTensor>, u64), PackError> {
    let names = vw.tensor_names();
    let mut plan = Vec::with_capacity(names.len());
    let mut total_bytes = 0u64;
    for name in names {
        if name.len() > 63 {
            return Err(PackError::Format(format!(
                "vision tensor name '{name}' exceeds 63-byte .aegon limit"
            )));
        }
        let dims = vw.dims(&name).map_err(PackError::Format)?;
        if dims.is_empty() || dims.len() > 4 {
            return Err(PackError::Format(format!(
                "vision tensor '{name}' has unsupported rank {}",
                dims.len()
            )));
        }
        let (raw, is_f16) = vw.raw(&name).map_err(PackError::Format)?;
        let (out_dtype, convert_f32_to_f16, out_bytes) = if is_f16 {
            (DType::F16, false, raw.len() as u64)
        } else if name == "v.position_embd.weight" && can_downcast_f32_to_f16(raw) {
            (DType::F16, true, (raw.len() / 2) as u64)
        } else {
            (DType::F32, false, raw.len() as u64)
        };
        total_bytes = total_bytes.saturating_add(out_bytes);
        plan.push(PlannedVisionTensor {
            name,
            shape: dims.into_iter().map(|d| d as u64).collect(),
            out_dtype,
            convert_f32_to_f16,
            out_bytes,
        });
    }
    Ok((plan, total_bytes))
}

fn embed_vision_config_json(
    cfg_bytes: &[u8],
    vision_cfg: &VisionConfig,
) -> Result<Vec<u8>, PackError> {
    let trimmed_end = cfg_bytes
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .ok_or_else(|| PackError::Format("text model config JSON is empty".into()))?;
    if cfg_bytes[trimmed_end] != b'}' {
        return Err(PackError::Format(
            "text model config JSON does not end with '}'".into(),
        ));
    }
    let prefix = &cfg_bytes[..trimmed_end];
    let has_entries = prefix
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map(|i| prefix[i] != b'{')
        .unwrap_or(false);
    let vision_json = vision_cfg.to_json();
    let mut out = Vec::with_capacity(trimmed_end + vision_json.len() + 16);
    out.extend_from_slice(prefix);
    if has_entries {
        out.push(b',');
    }
    out.extend_from_slice(b"\"vision\":");
    out.extend_from_slice(vision_json.as_bytes());
    out.push(b'}');
    Ok(out)
}

fn pack_vision_tensors(
    vw: &VisionWeights,
    plan: &[PlannedVisionTensor],
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
    const CHUNK_BYTES: usize = 4 * 1024 * 1024;
    let mut f16_buf: Vec<u8> = Vec::new();
    let total_tensors = plan.len();

    for (idx, item) in plan.iter().enumerate() {
        let stage = format!("Packing vision ({}/{})", idx + 1, total_tensors);
        let (raw, _is_f16) = vw.raw(&item.name).map_err(PackError::Format)?;
        let tidx = writer
            .begin_streaming_tensor(&item.name, item.out_dtype, &item.shape)
            .map_err(PackError::Io)?;

        if item.convert_f32_to_f16 {
            let in_chunk = CHUNK_BYTES * 2;
            if f16_buf.len() < CHUNK_BYTES {
                f16_buf.resize(CHUNK_BYTES, 0);
            }
            for src_chunk in raw.chunks(in_chunk) {
                let mut off = 0usize;
                for c in src_chunk.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let h = f32_to_f16(v).to_le_bytes();
                    f16_buf[off] = h[0];
                    f16_buf[off + 1] = h[1];
                    off += 2;
                }
                writer
                    .write_tensor_chunk(tidx, &f16_buf[..off])
                    .map_err(PackError::Io)?;
                tracker.advance(off as u64, stage.clone())?;
            }
        } else {
            for src_chunk in raw.chunks(CHUNK_BYTES) {
                writer
                    .write_tensor_chunk(tidx, src_chunk)
                    .map_err(PackError::Io)?;
                tracker.advance(src_chunk.len() as u64, stage.clone())?;
            }
        }

        match item.out_dtype {
            DType::F16 => {
                stats.f16_tensors += 1;
                stats.f16_bytes += item.out_bytes;
            }
            DType::F32 => {
                stats.f32_tensors += 1;
                stats.f32_bytes += item.out_bytes;
            }
            _ => {}
        }
    }
    if verbose {
        eprintln!("  Packed {total_tensors} vision tensors");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Safetensors helpers
// ---------------------------------------------------------------------------

struct StTensorInfo {
    dtype: String,
    shape: Vec<u64>,
    data_start: u64,
    data_end: u64,
}

fn parse_safetensors_header(file: &mut File) -> Result<(u64, HashMap<String, StTensorInfo>), PackError> {
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| PackError::Io(e.to_string()))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr_bytes)
        .map_err(|e| PackError::Io(e.to_string()))?;
    let data_base = 8 + hdr_len;

    let root = parse_json(&hdr_bytes).map_err(PackError::Format)?;
    let obj = root
        .as_obj()
        .ok_or_else(|| PackError::Format("safetensors header is not a JSON object".into()))?;
    let mut map = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| PackError::Format(format!("missing dtype for {k}")))?
            .to_string();
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| PackError::Format(format!("missing shape for {k}")))?
            .iter()
            .filter_map(JsonValue::as_u64)
            .collect();
        let offs = v
            .get("data_offsets")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| PackError::Format(format!("missing data_offsets for {k}")))?;
        if offs.len() < 2 {
            return Err(PackError::Format(format!("bad data_offsets for {k}")));
        }
        let s = offs[0]
            .as_u64()
            .ok_or_else(|| PackError::Format("bad offset[0]".into()))?;
        let e = offs[1]
            .as_u64()
            .ok_or_else(|| PackError::Format("bad offset[1]".into()))?;
        map.insert(
            k.clone(),
            StTensorInfo {
                dtype,
                shape,
                data_start: data_base + s,
                data_end: data_base + e,
            },
        );
    }
    Ok((data_base, map))
}

fn decode_raw_to_f32(raw: &[u8], dtype: &str, out: &mut [f32]) -> Result<(), String> {
    match dtype {
        "BF16" => {
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        "F16" => {
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        "F32" => {
            for (i, ch) in raw.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        other => return Err(format!("unsupported safetensors dtype {other}")),
    }
    Ok(())
}

fn elem_size(dtype: &str) -> usize {
    match dtype {
        "BF16" | "F16" => 2,
        "F32" => 4,
        _ => 2,
    }
}

fn read_tensor_f32(file: &mut File, info: &StTensorInfo) -> Result<Vec<f32>, PackError> {
    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    file.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    file.read_exact(&mut raw)
        .map_err(|e| PackError::Io(e.to_string()))?;
    let n_elems: usize = info.shape.iter().map(|&x| x as usize).product();
    let mut out = vec![0.0f32; n_elems];
    decode_raw_to_f32(&raw, &info.dtype, &mut out).map_err(PackError::Format)?;
    Ok(out)
}

fn pack_f32_tensor(
    st: &mut File,
    map: &HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let info = map
        .get(src_name)
        .ok_or_else(|| PackError::Format(format!("missing tensor {src_name}")))?;
    let vals = read_tensor_f32(st, info)?;
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let len = bytes.len() as u64;
    stats.f32_tensors += 1;
    stats.f32_bytes += len;
    writer
        .add_tensor(dst_name, DType::F32, &info.shape, &bytes)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn pack_q4_soa_tensor(
    st: &mut File,
    map: &HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    use_mse: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let info = map
        .get(src_name)
        .ok_or_else(|| PackError::Format(format!("missing tensor {src_name}")))?;
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    if cols % 32 != 0 {
        return Err(PackError::Format(format!(
            "cols={cols} not multiple of 32 for {src_name}"
        )));
    }

    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    st.read_exact(&mut raw)
        .map_err(|e| PackError::Io(e.to_string()))?;

    let scales_off = q4_g32_scales_offset(rows, cols);
    let total_bytes = q4_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total_bytes];
    let n_groups = cols / 32;
    let row_raw_bytes = cols * elem_size(&info.dtype);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let (qs_all, sc_all_padded) = out.split_at_mut(scales_off);
    let sc_all = &mut sc_all_padded[..rows * n_groups * 2];

    let rows_per_thr = (rows + n_threads - 1) / n_threads;
    let dtype = info.dtype.as_str();
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|s| {
        let mut qs_rem = qs_all;
        let mut sc_rem = sc_all;
        let mut row_start = 0usize;
        while row_start < rows {
            let take = rows_per_thr.min(rows - row_start);
            let (qs_chunk, qs_next) = qs_rem.split_at_mut(take * (cols / 2));
            let (sc_chunk, sc_next) = sc_rem.split_at_mut(take * n_groups * 2);
            let raw_chunk = &raw[row_start * row_raw_bytes..(row_start + take) * row_raw_bytes];
            qs_rem = qs_next;
            sc_rem = sc_next;
            row_start += take;
            let err_ref = &first_err;

            s.spawn(move || {
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..take {
                    let rr = &raw_chunk[r * row_raw_bytes..(r + 1) * row_raw_bytes];
                    if let Err(e) = decode_raw_to_f32(rr, dtype, &mut f32_row) {
                        let mut guard = err_ref.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        return;
                    }
                    let qr = &mut qs_chunk[r * (cols / 2)..(r + 1) * (cols / 2)];
                    if use_mse {
                        quantize_row_q4_g32_mse(&f32_row, qr, &mut sc_tmp);
                    } else {
                        quantize_row_q4_g32(&f32_row, qr, &mut sc_tmp);
                    }
                    let sr = &mut sc_chunk[r * n_groups * 2..(r + 1) * n_groups * 2];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        let b = h.to_le_bytes();
                        sr[g * 2] = b[0];
                        sr[g * 2 + 1] = b[1];
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(PackError::Format(e));
    }

    let len = out.len() as u64;
    stats.q4_soa_tensors += 1;
    stats.q4_soa_bytes += len;
    writer
        .add_tensor(dst_name, DType::Q4G32, &info.shape, &out)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn pack_q3_soa_tensor(
    st: &mut File,
    map: &HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let info = map
        .get(src_name)
        .ok_or_else(|| PackError::Format(format!("missing tensor {src_name}")))?;
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    if cols % 32 != 0 {
        return Err(PackError::Format(format!(
            "cols={cols} not multiple of 32 for {src_name}"
        )));
    }

    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    st.read_exact(&mut raw)
        .map_err(|e| PackError::Io(e.to_string()))?;

    let hi1_off = q3_g32_hi1_offset(rows, cols);
    let sc_off = q3_g32_scales_offset(rows, cols);
    let total_bytes = q3_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total_bytes];
    let n_groups = cols / 32;
    let lo2_stride = cols / 4;
    let hi1_stride = cols / 8;
    let sc_stride = n_groups * 2;
    let row_raw_bytes = cols * elem_size(&info.dtype);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let (lo2_part, rest1) = out.split_at_mut(hi1_off);
    let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
    let lo2_all = &mut lo2_part[..rows * lo2_stride];
    let hi1_all = &mut hi1_part[..rows * hi1_stride];
    let sc_all = &mut rest2[..rows * sc_stride];

    let rows_per_thr = (rows + n_threads - 1) / n_threads;
    let dtype = info.dtype.as_str();
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|s| {
        let mut lo2_rem = lo2_all;
        let mut hi1_rem = hi1_all;
        let mut sc_rem = sc_all;
        let mut row_start = 0usize;
        while row_start < rows {
            let take = rows_per_thr.min(rows - row_start);
            let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
            let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
            let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
            let raw_chunk = &raw[row_start * row_raw_bytes..(row_start + take) * row_raw_bytes];
            lo2_rem = lo2_n;
            hi1_rem = hi1_n;
            sc_rem = sc_n;
            row_start += take;
            let err_ref = &first_err;

            s.spawn(move || {
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..take {
                    let rr = &raw_chunk[r * row_raw_bytes..(r + 1) * row_raw_bytes];
                    if let Err(e) = decode_raw_to_f32(rr, dtype, &mut f32_row) {
                        let mut guard = err_ref.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        return;
                    }
                    quantize_row_q3_g32(
                        &f32_row,
                        &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                        &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                        &mut sc_tmp,
                    );
                    let sr = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        let b = h.to_le_bytes();
                        sr[g * 2] = b[0];
                        sr[g * 2 + 1] = b[1];
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(PackError::Format(e));
    }

    let len = out.len() as u64;
    stats.q3_tensors += 1;
    stats.q3_bytes += len;
    writer
        .add_tensor(dst_name, DType::Q3G32, &info.shape, &out)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn pack_st_matrix_general(
    st: &mut File,
    map: &HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let info = map
        .get(src_name)
        .ok_or_else(|| PackError::Format(format!("missing tensor {src_name}")))?;
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;

    // Fast path for legacy unrotated Q4 / Q3 (byte-identical to pre-sub3 behavior)
    if had_log2 == 0 {
        match quant {
            MatrixQuant::Q4G32 => {
                let len = pack_q4_soa_tensor(st, map, src_name, dst_name, use_mse_q4, writer, stats)?;
                stats.record_trunk(rows, cols, len);
                return Ok(len);
            }
            MatrixQuant::Q3G32 => {
                let len = pack_q3_soa_tensor(st, map, src_name, dst_name, writer, stats)?;
                stats.record_trunk(rows, cols, len);
                return Ok(len);
            }
            _ => {}
        }
    }

    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    st.read_exact(&mut raw)
        .map_err(|e| PackError::Io(e.to_string()))?;
    let row_raw_bytes = cols * elem_size(&info.dtype);
    let dtype_str = info.dtype.as_str();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let rows_per_thr = (rows + n_threads - 1) / n_threads;
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    let (out_dtype, out) = match quant {
        MatrixQuant::Q2G64 => {
            if cols % 64 != 0 {
                return Err(PackError::Format(format!(
                    "Q2_G64 requires cols % 64 == 0 for {src_name} (got {cols})"
                )));
            }
            let sc_off = q2_g64_scales_offset(rows, cols);
            let total = q2_g64_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let q_stride = cols / 4;
            let n_groups = cols / 64;
            let s_stride = n_groups * 2;
            let (qs_part, sc_rest) = out.split_at_mut(sc_off);
            let qs_all = &mut qs_part[..rows * q_stride];
            let sc_all = &mut sc_rest[..rows * s_stride];
            std::thread::scope(|s| {
                let mut q_rem = qs_all;
                let mut s_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = rows_per_thr.min(rows - r0);
                    let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                    let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                    let r_chunk = &raw[r0 * row_raw_bytes..(r0 + take) * row_raw_bytes];
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = decode_raw_to_f32(
                                &r_chunk[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                                dtype_str,
                                &mut f32_row,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            if had_log2 > 0 {
                                fwht_inplace(&mut f32_row, had_log2);
                            }
                            quantize_row_q2_g64(
                                &f32_row,
                                &mut qc[r * q_stride..(r + 1) * q_stride],
                                &mut sc_tmp,
                            );
                            let sr = &mut sc[r * s_stride..(r + 1) * s_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(PackError::Format(e));
            }
            stats.q2_g64_tensors += 1;
            stats.q2_g64_bytes += out.len() as u64;
            (DType::Q2G64, out)
        }
        MatrixQuant::Q2G32 => {
            if cols % 32 != 0 {
                return Err(PackError::Format(format!(
                    "Q2_G32 requires cols % 32 == 0 for {src_name} (got {cols})"
                )));
            }
            let sc_off = q2_g32_scales_offset(rows, cols);
            let total = q2_g32_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let q_stride = cols / 4;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (qs_part, sc_rest) = out.split_at_mut(sc_off);
            let qs_all = &mut qs_part[..rows * q_stride];
            let sc_all = &mut sc_rest[..rows * s_stride];
            std::thread::scope(|s| {
                let mut q_rem = qs_all;
                let mut s_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = rows_per_thr.min(rows - r0);
                    let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                    let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                    let r_chunk = &raw[r0 * row_raw_bytes..(r0 + take) * row_raw_bytes];
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = decode_raw_to_f32(
                                &r_chunk[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                                dtype_str,
                                &mut f32_row,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            if had_log2 > 0 {
                                fwht_inplace(&mut f32_row, had_log2);
                            }
                            quantize_row_q2_g32_mse(
                                &f32_row,
                                &mut qc[r * q_stride..(r + 1) * q_stride],
                                &mut sc_tmp,
                            );
                            let sr = &mut sc[r * s_stride..(r + 1) * s_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(PackError::Format(e));
            }
            stats.q2_g32_tensors += 1;
            stats.q2_g32_bytes += out.len() as u64;
            (DType::Q2G32, out)
        }
        MatrixQuant::Q3G32 => {
            if cols % 32 != 0 {
                return Err(PackError::Format(format!(
                    "Q3_G32 requires cols % 32 == 0 for {src_name} (got {cols})"
                )));
            }
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let n_groups = cols / 32;
            let sc_stride = n_groups * 2;
            let (lo2_part, rest1) = out.split_at_mut(hi1_off);
            let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
            let lo2_all = &mut lo2_part[..rows * lo2_stride];
            let hi1_all = &mut hi1_part[..rows * hi1_stride];
            let sc_all = &mut rest2[..rows * sc_stride];
            std::thread::scope(|s| {
                let mut lo2_rem = lo2_all;
                let mut hi1_rem = hi1_all;
                let mut sc_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = rows_per_thr.min(rows - r0);
                    let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                    let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                    let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                    let r_chunk = &raw[r0 * row_raw_bytes..(r0 + take) * row_raw_bytes];
                    lo2_rem = lo2_n;
                    hi1_rem = hi1_n;
                    sc_rem = sc_n;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = decode_raw_to_f32(
                                &r_chunk[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                                dtype_str,
                                &mut f32_row,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            if had_log2 > 0 {
                                fwht_inplace(&mut f32_row, had_log2);
                            }
                            quantize_row_q3_g32(
                                &f32_row,
                                &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                &mut sc_tmp,
                            );
                            let sr = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(PackError::Format(e));
            }
            stats.q3_tensors += 1;
            stats.q3_bytes += out.len() as u64;
            (DType::Q3G32, out)
        }
        MatrixQuant::Q4G32 => {
            if cols % 32 != 0 {
                return Err(PackError::Format(format!(
                    "Q4_G32 requires cols % 32 == 0 for {src_name} (got {cols})"
                )));
            }
            let sc_off = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let q_stride = cols / 2;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (qs_part, sc_rest) = out.split_at_mut(sc_off);
            let qs_all = &mut qs_part[..rows * q_stride];
            let sc_all = &mut sc_rest[..rows * s_stride];
            std::thread::scope(|s| {
                let mut q_rem = qs_all;
                let mut s_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = rows_per_thr.min(rows - r0);
                    let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                    let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                    let r_chunk = &raw[r0 * row_raw_bytes..(r0 + take) * row_raw_bytes];
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = decode_raw_to_f32(
                                &r_chunk[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                                dtype_str,
                                &mut f32_row,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            if had_log2 > 0 {
                                fwht_inplace(&mut f32_row, had_log2);
                            }
                            if use_mse_q4 {
                                quantize_row_q4_g32_mse(
                                    &f32_row,
                                    &mut qc[r * q_stride..(r + 1) * q_stride],
                                    &mut sc_tmp,
                                );
                            } else {
                                quantize_row_q4_g32(
                                    &f32_row,
                                    &mut qc[r * q_stride..(r + 1) * q_stride],
                                    &mut sc_tmp,
                                );
                            }
                            let sr = &mut sc[r * s_stride..(r + 1) * s_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(PackError::Format(e));
            }
            stats.q4_soa_tensors += 1;
            stats.q4_soa_bytes += out.len() as u64;
            (DType::Q4G32, out)
        }
    };

    if had_log2 > 0 {
        stats.rotated_tensors += 1;
    }
    let len = out.len() as u64;
    stats.record_trunk(rows, cols, len);
    writer
        .add_tensor_with_flags(dst_name, out_dtype, &info.shape, had_log2, &out)
        .map_err(PackError::Io)?;
    Ok(len)
}

/// Stream-quantize giant embedding tables (`embed_tokens`, `embed_tokens_per_layer`) in row-packed Q4_G32
/// so each row is contiguous for O(1) lookup and peak RAM stays tiny.
fn pack_q4_rowpacked_streaming(
    st: &mut File,
    map: &HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
    let info = map
        .get(src_name)
        .ok_or_else(|| PackError::Format(format!("missing tensor {src_name}")))?;
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    let esz = elem_size(&info.dtype);
    let row_in_bytes = cols * esz;
    let row_out_bytes = q4_row_stride_bytes(cols);
    let chunk_rows = (64 * 1024 * 1024 / row_in_bytes.max(1)).clamp(64, 4096);
    let alloc_rows = chunk_rows.min(rows.max(1));
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let tidx = writer
        .begin_streaming_tensor(dst_name, DType::Q4G32, &info.shape)
        .map_err(PackError::Io)?;
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;

    let mut raw_buf = vec![0u8; alloc_rows * row_in_bytes];
    let mut out_buf = vec![0u8; alloc_rows * row_out_bytes];
    let dtype = info.dtype.as_str();

    let mut done = 0usize;
    while done < rows {
        let take = alloc_rows.min(rows - done);
        let raw_slice = &mut raw_buf[..take * row_in_bytes];
        st.read_exact(raw_slice)
            .map_err(|e| PackError::Io(e.to_string()))?;
        let out_slice = &mut out_buf[..take * row_out_bytes];

        let per_thr = (take + n_threads - 1) / n_threads;
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            let mut out_rem = out_slice;
            let mut r0 = 0usize;
            while r0 < take {
                let cnt = per_thr.min(take - r0);
                let (o_ch, o_next) = out_rem.split_at_mut(cnt * row_out_bytes);
                let r_ch = &raw_slice[r0 * row_in_bytes..(r0 + cnt) * row_in_bytes];
                out_rem = o_next;
                r0 += cnt;
                let err_ref = &first_err;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    for r in 0..cnt {
                        if let Err(e) = decode_raw_to_f32(
                            &r_ch[r * row_in_bytes..(r + 1) * row_in_bytes],
                            dtype,
                            &mut f32_row,
                        ) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        quantize_row_packed_q4_g32(
                            &f32_row,
                            &mut o_ch[r * row_out_bytes..(r + 1) * row_out_bytes],
                        );
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(PackError::Format(e));
        }

        let chunk_out_bytes = take * row_out_bytes;
        writer
            .write_tensor_chunk(tidx, &out_buf[..chunk_out_bytes])
            .map_err(PackError::Io)?;
        done += take;
        if verbose && (done % (chunk_rows * 16) == 0 || done == rows) {
            eprintln!("  [{dst_name}] {done}/{rows} rows quantized");
        }
        tracker.advance(chunk_out_bytes as u64, format!("Packing {dst_name}"))?;
    }
    stats.q4_row_tensors += 1;
    stats.q4_row_bytes += (rows as u64) * (row_out_bytes as u64);
    Ok(())
}

// ---------------------------------------------------------------------------
// GGUF helpers
// ---------------------------------------------------------------------------

fn pack_gguf_f32(
    w: &WeightSource,
    name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let vals = w.read_f32_vec(name).map_err(PackError::Format)?;
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let len = bytes.len() as u64;
    stats.f32_tensors += 1;
    stats.f32_bytes += len;
    writer
        .add_tensor(name, DType::F32, &[vals.len() as u64], &bytes)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn pack_gguf_q4_soa(
    w: &WeightSource,
    name: &str,
    use_mse: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let (rows, cols) = w.matrix_shape(name).map_err(PackError::Format)?;
    let total = w.q4_soa_size_bytes(name).map_err(PackError::Format)?;
    let mut out = vec![0u8; total];
    if use_mse {
        w.write_matrix_as_q4_soa_mse(name, &mut out)
            .map_err(PackError::Format)?;
    } else {
        w.write_matrix_as_q4_soa(name, &mut out)
            .map_err(PackError::Format)?;
    }
    let len = out.len() as u64;
    stats.q4_soa_tensors += 1;
    stats.q4_soa_bytes += len;
    writer
        .add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &out)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn pack_gguf_q3_soa(
    w: &WeightSource,
    name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let (rows, cols) = w.matrix_shape(name).map_err(PackError::Format)?;
    let total = w.q3_soa_size_bytes(name).map_err(PackError::Format)?;
    let mut out = vec![0u8; total];
    w.write_matrix_as_q3_soa(name, &mut out)
        .map_err(PackError::Format)?;
    let len = out.len() as u64;
    stats.q3_tensors += 1;
    stats.q3_bytes += len;
    writer
        .add_tensor(name, DType::Q3G32, &[rows as u64, cols as u64], &out)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn pack_gguf_matrix_general(
    w: &WeightSource,
    name: &str,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let (rows, cols) = w.matrix_shape(name).map_err(PackError::Format)?;
    // Fast path for legacy unrotated Q4 / Q3 (byte-identical to pre-sub3 behavior)
    if had_log2 == 0 {
        match quant {
            MatrixQuant::Q4G32 => {
                let len = pack_gguf_q4_soa(w, name, use_mse_q4, writer, stats)?;
                stats.record_trunk(rows, cols, len);
                return Ok(len);
            }
            MatrixQuant::Q3G32 => {
                let len = pack_gguf_q3_soa(w, name, writer, stats)?;
                stats.record_trunk(rows, cols, len);
                return Ok(len);
            }
            _ => {}
        }
    }

    let view = w.matrix(name).map_err(PackError::Format)?;
    let (ggml_type, raw_bytes) = match view {
        TensorView::Gguf {
            ggml_type, bytes, ..
        } => (ggml_type, bytes),
        _ => return Err(PackError::Format(format!("expected GGUF matrix for {name}"))),
    };
    let row_in = ggml_type.row_bytes(cols).map_err(PackError::Format)?;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(rows.max(1));
    let rows_per_thr = (rows + n_threads - 1) / n_threads;
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    let (out_dtype, out) = match quant {
        MatrixQuant::Q2G64 => {
            if cols % 64 != 0 {
                return Err(PackError::Format(format!(
                    "Q2_G64 requires cols % 64 == 0 for {name} (got {cols})"
                )));
            }
            let sc_off = q2_g64_scales_offset(rows, cols);
            let total = q2_g64_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let q_stride = cols / 4;
            let n_groups = cols / 64;
            let s_stride = n_groups * 2;
            let (qs_part, sc_rest) = out.split_at_mut(sc_off);
            let qs_all = &mut qs_part[..rows * q_stride];
            let sc_all = &mut sc_rest[..rows * s_stride];
            std::thread::scope(|s| {
                let mut q_rem = qs_all;
                let mut s_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = rows_per_thr.min(rows - r0);
                    let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                    let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                    let in_chunk = &raw_bytes[r0 * row_in..(r0 + take) * row_in];
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = dequantize_gguf_row(
                                ggml_type,
                                &in_chunk[r * row_in..(r + 1) * row_in],
                                &mut f32_row,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            if had_log2 > 0 {
                                fwht_inplace(&mut f32_row, had_log2);
                            }
                            quantize_row_q2_g64(
                                &f32_row,
                                &mut qc[r * q_stride..(r + 1) * q_stride],
                                &mut sc_tmp,
                            );
                            let sr = &mut sc[r * s_stride..(r + 1) * s_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(PackError::Format(e));
            }
            stats.q2_g64_tensors += 1;
            stats.q2_g64_bytes += out.len() as u64;
            (DType::Q2G64, out)
        }
        MatrixQuant::Q2G32 => {
            if cols % 32 != 0 {
                return Err(PackError::Format(format!(
                    "Q2_G32 requires cols % 32 == 0 for {name} (got {cols})"
                )));
            }
            let sc_off = q2_g32_scales_offset(rows, cols);
            let total = q2_g32_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let q_stride = cols / 4;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (qs_part, sc_rest) = out.split_at_mut(sc_off);
            let qs_all = &mut qs_part[..rows * q_stride];
            let sc_all = &mut sc_rest[..rows * s_stride];
            std::thread::scope(|s| {
                let mut q_rem = qs_all;
                let mut s_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = rows_per_thr.min(rows - r0);
                    let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                    let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                    let in_chunk = &raw_bytes[r0 * row_in..(r0 + take) * row_in];
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = dequantize_gguf_row(
                                ggml_type,
                                &in_chunk[r * row_in..(r + 1) * row_in],
                                &mut f32_row,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            if had_log2 > 0 {
                                fwht_inplace(&mut f32_row, had_log2);
                            }
                            quantize_row_q2_g32_mse(
                                &f32_row,
                                &mut qc[r * q_stride..(r + 1) * q_stride],
                                &mut sc_tmp,
                            );
                            let sr = &mut sc[r * s_stride..(r + 1) * s_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(PackError::Format(e));
            }
            stats.q2_g32_tensors += 1;
            stats.q2_g32_bytes += out.len() as u64;
            (DType::Q2G32, out)
        }
        MatrixQuant::Q3G32 => {
            if cols % 32 != 0 {
                return Err(PackError::Format(format!(
                    "Q3_G32 requires cols % 32 == 0 for {name} (got {cols})"
                )));
            }
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let n_groups = cols / 32;
            let sc_stride = n_groups * 2;
            let (lo2_part, rest1) = out.split_at_mut(hi1_off);
            let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
            let lo2_all = &mut lo2_part[..rows * lo2_stride];
            let hi1_all = &mut hi1_part[..rows * hi1_stride];
            let sc_all = &mut rest2[..rows * sc_stride];
            std::thread::scope(|s| {
                let mut lo2_rem = lo2_all;
                let mut hi1_rem = hi1_all;
                let mut sc_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = rows_per_thr.min(rows - r0);
                    let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                    let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                    let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                    let in_chunk = &raw_bytes[r0 * row_in..(r0 + take) * row_in];
                    lo2_rem = lo2_n;
                    hi1_rem = hi1_n;
                    sc_rem = sc_n;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = dequantize_gguf_row(
                                ggml_type,
                                &in_chunk[r * row_in..(r + 1) * row_in],
                                &mut f32_row,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            if had_log2 > 0 {
                                fwht_inplace(&mut f32_row, had_log2);
                            }
                            quantize_row_q3_g32(
                                &f32_row,
                                &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                &mut sc_tmp,
                            );
                            let sr = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(PackError::Format(e));
            }
            stats.q3_tensors += 1;
            stats.q3_bytes += out.len() as u64;
            (DType::Q3G32, out)
        }
        MatrixQuant::Q4G32 => {
            if cols % 32 != 0 {
                return Err(PackError::Format(format!(
                    "Q4_G32 requires cols % 32 == 0 for {name} (got {cols})"
                )));
            }
            let sc_off = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let q_stride = cols / 2;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (qs_part, sc_rest) = out.split_at_mut(sc_off);
            let qs_all = &mut qs_part[..rows * q_stride];
            let sc_all = &mut sc_rest[..rows * s_stride];
            std::thread::scope(|s| {
                let mut q_rem = qs_all;
                let mut s_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = rows_per_thr.min(rows - r0);
                    let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                    let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                    let in_chunk = &raw_bytes[r0 * row_in..(r0 + take) * row_in];
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = dequantize_gguf_row(
                                ggml_type,
                                &in_chunk[r * row_in..(r + 1) * row_in],
                                &mut f32_row,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            if had_log2 > 0 {
                                fwht_inplace(&mut f32_row, had_log2);
                            }
                            if use_mse_q4 {
                                quantize_row_q4_g32_mse(
                                    &f32_row,
                                    &mut qc[r * q_stride..(r + 1) * q_stride],
                                    &mut sc_tmp,
                                );
                            } else {
                                quantize_row_q4_g32(
                                    &f32_row,
                                    &mut qc[r * q_stride..(r + 1) * q_stride],
                                    &mut sc_tmp,
                                );
                            }
                            let sr = &mut sc[r * s_stride..(r + 1) * s_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(PackError::Format(e));
            }
            stats.q4_soa_tensors += 1;
            stats.q4_soa_bytes += out.len() as u64;
            (DType::Q4G32, out)
        }
    };

    if had_log2 > 0 {
        stats.rotated_tensors += 1;
    }
    let len = out.len() as u64;
    stats.record_trunk(rows, cols, len);
    writer
        .add_tensor_with_flags(name, out_dtype, &[rows as u64, cols as u64], had_log2, &out)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn pack_gguf_q4_rowpacked_streaming(
    w: &WeightSource,
    name: &str,
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
    let view = w.matrix(name).map_err(PackError::Format)?;
    let (ggml_type, raw_bytes, rows, cols) = match view {
        TensorView::Gguf {
            ggml_type,
            bytes,
            rows,
            cols,
        } => (ggml_type, bytes, rows, cols),
        _ => return Err(PackError::Format(format!("expected GGUF matrix for {name}"))),
    };
    let row_in_bytes = ggml_type.row_bytes(cols).map_err(PackError::Format)?;
    let row_out_bytes = q4_row_stride_bytes(cols);
    let chunk_rows = (32 * 1024 * 1024 / row_out_bytes.max(1)).clamp(64, 131072);
    let alloc_rows = chunk_rows.min(rows.max(1));
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let tidx = writer
        .begin_streaming_tensor(name, DType::Q4G32, &[rows as u64, cols as u64])
        .map_err(PackError::Io)?;
    let mut out_buf = vec![0u8; alloc_rows * row_out_bytes];
    let mut done = 0usize;
    while done < rows {
        let take = alloc_rows.min(rows - done);
        let out_slice = &mut out_buf[..take * row_out_bytes];
        let in_slice = &raw_bytes[done * row_in_bytes..(done + take) * row_in_bytes];
        let per_thr = (take + n_threads - 1) / n_threads;
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            let mut out_rem = out_slice;
            let mut r0 = 0usize;
            while r0 < take {
                let cnt = per_thr.min(take - r0);
                let (o_ch, o_next) = out_rem.split_at_mut(cnt * row_out_bytes);
                let r_ch = &in_slice[r0 * row_in_bytes..(r0 + cnt) * row_in_bytes];
                out_rem = o_next;
                r0 += cnt;
                let err_ref = &first_err;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    for r in 0..cnt {
                        if let Err(e) = dequantize_gguf_row(
                            ggml_type,
                            &r_ch[r * row_in_bytes..(r + 1) * row_in_bytes],
                            &mut f32_row,
                        ) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        quantize_row_packed_q4_g32(
                            &f32_row,
                            &mut o_ch[r * row_out_bytes..(r + 1) * row_out_bytes],
                        );
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(PackError::Format(e));
        }
        let chunk_out_bytes = take * row_out_bytes;
        writer
            .write_tensor_chunk(tidx, &out_buf[..chunk_out_bytes])
            .map_err(PackError::Io)?;
        done += take;
        tracker.advance(chunk_out_bytes as u64, format!("Packing {name}"))?;
    }
    stats.q4_row_tensors += 1;
    stats.q4_row_bytes += (rows as u64) * (row_out_bytes as u64);
    if verbose {
        eprintln!("  [{name}] {rows}x{cols} row-packed Q4_G32 done");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Output-byte estimators (for accurate, monotonic progress fractions)
// ---------------------------------------------------------------------------

fn est_gguf_rowpacked(w: &WeightSource, name: &str) -> u64 {
    w.matrix_shape(name)
        .map(|(r, c)| (r as u64) * (q4_row_stride_bytes(c) as u64))
        .unwrap_or(0)
}

fn quant_total_bytes(quant: MatrixQuant, rows: usize, cols: usize) -> u64 {
    match quant {
        MatrixQuant::Q4G32 => q4_g32_total_bytes(rows, cols) as u64,
        MatrixQuant::Q3G32 => q3_g32_total_bytes(rows, cols) as u64,
        MatrixQuant::Q2G32 => q2_g32_total_bytes(rows, cols) as u64,
        MatrixQuant::Q2G64 => q2_g64_total_bytes(rows, cols) as u64,
    }
}

fn est_gguf_q4(w: &WeightSource, name: &str) -> u64 {
    w.matrix_shape(name)
        .map(|(r, c)| q4_g32_total_bytes(r, c) as u64)
        .unwrap_or(0)
}

fn est_gguf_trunk(
    w: &WeightSource,
    name: &str,
    profile: PackProfile,
    layer: usize,
    num_layers: usize,
    kind: TrunkKind,
) -> u64 {
    w.matrix_shape(name)
        .map(|(r, c)| quant_total_bytes(profile.trunk_quant(layer, num_layers, kind, c), r, c))
        .unwrap_or(0)
}

fn est_st_rowpacked(map: &HashMap<String, StTensorInfo>, name: &str) -> u64 {
    map.get(name)
        .filter(|i| i.shape.len() == 2)
        .map(|i| i.shape[0] * (q4_row_stride_bytes(i.shape[1] as usize) as u64))
        .unwrap_or(0)
}

fn est_st_q4(map: &HashMap<String, StTensorInfo>, name: &str) -> u64 {
    map.get(name)
        .filter(|i| i.shape.len() == 2)
        .map(|i| q4_g32_total_bytes(i.shape[0] as usize, i.shape[1] as usize) as u64)
        .unwrap_or(0)
}

fn est_st_trunk(
    map: &HashMap<String, StTensorInfo>,
    name: &str,
    profile: PackProfile,
    layer: usize,
    num_layers: usize,
    kind: TrunkKind,
) -> u64 {
    map.get(name)
        .filter(|i| i.shape.len() == 2)
        .map(|i| {
            let r = i.shape[0] as usize;
            let c = i.shape[1] as usize;
            quant_total_bytes(profile.trunk_quant(layer, num_layers, kind, c), r, c)
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// GGUF packer
// ---------------------------------------------------------------------------

fn pack_from_gguf(
    gguf_path: &Path,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let t0 = Instant::now();
    let profile = opts.profile;
    let use_mse_q4 = opts.effective_mse_q4();
    let eff_had = opts.effective_had_log2();
    let verbose = opts.verbose_stderr;

    let w = WeightSource::open(gguf_path).map_err(|e| {
        if e.starts_with("open ") || e.starts_with("read header ") {
            PackError::Io(e)
        } else {
            PackError::Format(e)
        }
    })?;
    if !matches!(w, WeightSource::Gguf(_)) {
        return Err(PackError::Format(format!(
            "input file is not a GGUF archive: {}",
            gguf_path.display()
        )));
    }
    let arch = w.arch();
    let tok = w.load_tokenizer().map_err(PackError::Format)?;
    let tok_bin = tok.to_bytes();
    let mut stats = PackStats::default();
    if verbose {
        eprintln!(
            "Opened GGUF {:?} (arch={:?}, profile={}, mse_q4={}, had_block={}, tokenizer={:.2} MB)",
            gguf_path.file_name().unwrap_or_default(),
            arch,
            profile.as_str(),
            use_mse_q4,
            if eff_had > 0 { 1usize << eff_had } else { 0 },
            tok_bin.len() as f64 / (1024.0 * 1024.0)
        );
    }

    let tmp_path = tmp_path_for(out_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());
    if opts.calib_dir.is_some() && arch != ModelArch::Qwen4Moe {
        return Err(PackError::InvalidArg(format!(
            "--calib is currently only supported for Qwen4Moe models (got {arch:?})"
        )));
    }
    let mut calib_done_report: Option<CalibReport> = None;
    let mut calib_applied_info: Option<(usize, f64)> = None;

    match arch {
        ModelArch::Gemma4 => {
            let cfg = w.load_gemma4_config().map_err(PackError::Format)?;
            let vision_plan = match vision {
                Some(vw) => {
                    validate_vision_compat(ModelArch::Gemma4, cfg.hidden_size, vw)?;
                    Some(plan_vision_tensors(vw)?)
                }
                None => None,
            };
            let mut est_total = est_gguf_rowpacked(&w, "embed");
            if cfg.hidden_size_per_layer_input > 0 {
                est_total += est_gguf_rowpacked(&w, "ple");
                est_total += est_gguf_q4(&w, "ple_model_proj");
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("l{l}");
                let (qk_kind, vo_kind) = if cfg.layer_types[l] == LayerType::Full {
                    (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
                } else {
                    (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
                };
                est_total += est_gguf_trunk(&w, &format!("{p}.q"), profile, l, cfg.num_hidden_layers, qk_kind);
                est_total += est_gguf_trunk(&w, &format!("{p}.o"), profile, l, cfg.num_hidden_layers, vo_kind);
                if !cfg.is_kv_shared(l) {
                    est_total += est_gguf_trunk(&w, &format!("{p}.k"), profile, l, cfg.num_hidden_layers, qk_kind);
                    if w.has_tensor(&format!("{p}.v")) {
                        est_total += est_gguf_trunk(&w, &format!("{p}.v"), profile, l, cfg.num_hidden_layers, vo_kind);
                    }
                }
                est_total += est_gguf_trunk(&w, &format!("{p}.gate"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.up"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.down"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                if cfg.hidden_size_per_layer_input > 0 {
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_gate"));
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_proj"));
                }
            }
            if let Some((_, vision_bytes)) = &vision_plan {
                est_total = est_total.saturating_add(*vision_bytes);
            }
            tracker.set_total(est_total);
            tracker.emit("Preparing Gemma 4 archive", 0.02)?;

            let cfg_bytes = match vision {
                Some(vw) => embed_vision_config_json(&cfg.to_json_bytes(), &vw.cfg)?,
                None => cfg.to_json_bytes(),
            };
            let mut writer = AegonWriter::create(&tmp_path, ArchId::Gemma4Text, &cfg_bytes, &tok_bin)
                .map_err(PackError::Io)?;
            pack_gguf_q4_rowpacked_streaming(&w, "embed", verbose, &mut writer, &mut stats, tracker)?;
            if cfg.hidden_size_per_layer_input > 0 {
                pack_gguf_q4_rowpacked_streaming(&w, "ple", verbose, &mut writer, &mut stats, tracker)?;
                let b = pack_gguf_q4_soa(&w, "ple_model_proj", use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, "Packing ple_model_proj")?;
                pack_gguf_f32(&w, "ple_proj_norm", &mut writer, &mut stats)?;
            }
            pack_gguf_f32(&w, "final_norm", &mut writer, &mut stats)?;
            for l in 0..cfg.num_hidden_layers {
                let p = format!("l{l}");
                let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
                let (qk_kind, vo_kind) = if cfg.layer_types[l] == LayerType::Full {
                    (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
                } else {
                    (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
                };
                pack_gguf_f32(&w, &format!("{p}.in_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_attn_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.pre_ffn_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_ffn_norm"), &mut writer, &mut stats)?;
                if w.has_tensor(&format!("{p}.scalar")) {
                    pack_gguf_f32(&w, &format!("{p}.scalar"), &mut writer, &mut stats)?;
                }
                pack_gguf_f32(&w, &format!("{p}.q_norm"), &mut writer, &mut stats)?;

                let q_name = format!("{p}.q");
                let o_name = format!("{p}.o");
                let k_name = format!("{p}.k");
                let v_name = format!("{p}.v");
                let (_, q_cols) = w.matrix_shape(&q_name).map_err(PackError::Format)?;
                let (_, o_cols) = w.matrix_shape(&o_name).map_err(PackError::Format)?;
                let mut qkv_cols = vec![q_cols];
                let has_v = !cfg.is_kv_shared(l) && w.has_tensor(&v_name);
                if !cfg.is_kv_shared(l) {
                    qkv_cols.push(w.matrix_shape(&k_name).map_err(PackError::Format)?.1);
                    if has_v {
                        qkv_cols.push(w.matrix_shape(&v_name).map_err(PackError::Format)?.1);
                    }
                }
                let qkv_had = profile.trunk_group_had_log2(eff_had, &qkv_cols);
                let o_had = profile.trunk_group_had_log2(eff_had, &[o_cols]);

                let q_q = profile.trunk_quant(l, cfg.num_hidden_layers, qk_kind, q_cols);
                let o_q = profile.trunk_quant(l, cfg.num_hidden_layers, vo_kind, o_cols);
                let b = pack_gguf_matrix_general(&w, &q_name, q_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix_general(&w, &o_name, o_q, o_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if !cfg.is_kv_shared(l) {
                    pack_gguf_f32(&w, &format!("{p}.k_norm"), &mut writer, &mut stats)?;
                    let k_cols = w.matrix_shape(&k_name).map_err(PackError::Format)?.1;
                    let k_q = profile.trunk_quant(l, cfg.num_hidden_layers, qk_kind, k_cols);
                    let b = pack_gguf_matrix_general(&w, &k_name, k_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    if has_v {
                        let v_cols = w.matrix_shape(&v_name).map_err(PackError::Format)?.1;
                        let v_q = profile.trunk_quant(l, cfg.num_hidden_layers, vo_kind, v_cols);
                        let b = pack_gguf_matrix_general(&w, &v_name, v_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                }

                let gate_name = format!("{p}.gate");
                let up_name = format!("{p}.up");
                let down_name = format!("{p}.down");
                let g_cols = w.matrix_shape(&gate_name).map_err(PackError::Format)?.1;
                let u_cols = w.matrix_shape(&up_name).map_err(PackError::Format)?.1;
                let d_cols = w.matrix_shape(&down_name).map_err(PackError::Format)?.1;
                let gu_had = profile.trunk_group_had_log2(eff_had, &[g_cols, u_cols]);
                let d_had = profile.trunk_group_had_log2(eff_had, &[d_cols]);
                let g_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, g_cols);
                let u_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, u_cols);
                let d_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, d_cols);
                let b = pack_gguf_matrix_general(&w, &gate_name, g_q, gu_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix_general(&w, &up_name, u_q, gu_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix_general(&w, &down_name, d_q, d_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if cfg.hidden_size_per_layer_input > 0 {
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ple_gate"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ple_proj"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.post_ple_norm"), &mut writer, &mut stats)?;
                }
                if verbose && ((l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers) {
                    eprintln!(
                        "  Packed layer {}/{} ({:.1}s)",
                        l + 1,
                        cfg.num_hidden_layers,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            if let (Some(vw), Some((plan, _))) = (vision, vision_plan.as_ref()) {
                pack_vision_tensors(vw, plan, verbose, &mut writer, &mut stats, tracker)?;
            }
            tracker.emit("Finalizing archive", 0.99)?;
            writer.finish().map_err(PackError::Io)?;
        }
        ModelArch::Qwen35 => {
            let cfg = w.load_qwen35_config().map_err(PackError::Format)?;
            let vision_plan = match vision {
                Some(vw) => {
                    validate_vision_compat(ModelArch::Qwen35, cfg.hidden_size, vw)?;
                    Some(plan_vision_tensors(vw)?)
                }
                None => None,
            };
            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_q4(&w, "output.weight");
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                if cfg.is_full_attention(l) {
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_q.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_k.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_v.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_output.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                } else {
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_qkv.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_gate.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_gguf_trunk(&w, &format!("{p}.ssm_out.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                }
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_gate.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_up.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_down.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            }
            if let Some((_, vision_bytes)) = &vision_plan {
                est_total = est_total.saturating_add(*vision_bytes);
            }
            tracker.set_total(est_total);
            tracker.emit("Preparing Qwen3.5 archive", 0.02)?;

            let cfg_bytes = match vision {
                Some(vw) => embed_vision_config_json(&cfg.to_json_bytes(), &vw.cfg)?,
                None => cfg.to_json_bytes(),
            };
            let mut writer = AegonWriter::create(&tmp_path, ArchId::QwenDense, &cfg_bytes, &tok_bin)
                .map_err(PackError::Io)?;
            pack_gguf_q4_rowpacked_streaming(
                &w,
                "token_embd.weight",
                verbose,
                &mut writer,
                &mut stats,
                tracker,
            )?;
            if !cfg.tie_word_embeddings {
                let b = pack_gguf_q4_soa(&w, "output.weight", use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, "Packing output.weight")?;
            }
            pack_gguf_f32(&w, "output_norm.weight", &mut writer, &mut stats)?;
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.attn_norm.weight"), &mut writer, &mut stats)?;
                pack_gguf_f32(
                    &w,
                    &format!("{p}.post_attention_norm.weight"),
                    &mut writer,
                    &mut stats,
                )?;
                if cfg.is_full_attention(l) {
                    let qn = format!("{p}.attn_q.weight");
                    let kn = format!("{p}.attn_k.weight");
                    let vn = format!("{p}.attn_v.weight");
                    let on = format!("{p}.attn_output.weight");
                    let qc = w.matrix_shape(&qn).map_err(PackError::Format)?.1;
                    let kc = w.matrix_shape(&kn).map_err(PackError::Format)?.1;
                    let vc = w.matrix_shape(&vn).map_err(PackError::Format)?.1;
                    let oc = w.matrix_shape(&on).map_err(PackError::Format)?.1;
                    let qkv_had = profile.trunk_group_had_log2(eff_had, &[qc, kc, vc]);
                    let o_had = profile.trunk_group_had_log2(eff_had, &[oc]);
                    let qq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnQk, qc);
                    let kq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnQk, kc);
                    let vq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnVo, vc);
                    let oq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnVo, oc);
                    let b = pack_gguf_matrix_general(&w, &qn, qq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &kn, kq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &vn, vq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &on, oq, o_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                } else {
                    let qkvn = format!("{p}.attn_qkv.weight");
                    let gn = format!("{p}.attn_gate.weight");
                    let on = format!("{p}.ssm_out.weight");
                    let qkvc = w.matrix_shape(&qkvn).map_err(PackError::Format)?.1;
                    let gc = w.matrix_shape(&gn).map_err(PackError::Format)?.1;
                    let oc = w.matrix_shape(&on).map_err(PackError::Format)?.1;
                    let in_had = profile.trunk_group_had_log2(eff_had, &[qkvc, gc]);
                    let out_had = profile.trunk_group_had_log2(eff_had, &[oc]);
                    let qkvq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, qkvc);
                    let gq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, gc);
                    let oq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, oc);
                    let b = pack_gguf_matrix_general(&w, &qkvn, qkvq, in_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &gn, gq, in_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &on, oq, out_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_alpha.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_beta.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_conv1d.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_a"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_dt.bias"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_norm.weight"), &mut writer, &mut stats)?;
                }
                let gn = format!("{p}.ffn_gate.weight");
                let un = format!("{p}.ffn_up.weight");
                let dn = format!("{p}.ffn_down.weight");
                let gc = w.matrix_shape(&gn).map_err(PackError::Format)?.1;
                let uc = w.matrix_shape(&un).map_err(PackError::Format)?.1;
                let dc = w.matrix_shape(&dn).map_err(PackError::Format)?.1;
                let gu_had = profile.trunk_group_had_log2(eff_had, &[gc, uc]);
                let d_had = profile.trunk_group_had_log2(eff_had, &[dc]);
                let gq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, gc);
                let uq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, uc);
                let dq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, dc);
                let b = pack_gguf_matrix_general(&w, &gn, gq, gu_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix_general(&w, &un, uq, gu_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix_general(&w, &dn, dq, d_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if verbose && ((l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers) {
                    eprintln!(
                        "  Packed layer {}/{} ({:.1}s)",
                        l + 1,
                        cfg.num_hidden_layers,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            if let (Some(vw), Some((plan, _))) = (vision, vision_plan.as_ref()) {
                pack_vision_tensors(vw, plan, verbose, &mut writer, &mut stats, tracker)?;
            }
            tracker.emit("Finalizing archive", 0.99)?;
            writer.finish().map_err(PackError::Io)?;
        }
        ModelArch::Qwen4Moe => {
            let cfg = w.load_qwen4_moe_config().map_err(PackError::Format)?;
            if let Some(vw) = vision {
                validate_vision_compat(ModelArch::Qwen4Moe, cfg.hidden_size, vw)?;
            }
            let hs = cfg.hidden_size;
            let moe_inter = cfg.moe_intermediate_size;
            let sh_inter = cfg.shared_expert_intermediate_size;
            let use_moe_g64 = opts.moe_q2_g64 && (hs % 64 == 0) && (moe_inter % 64 == 0);
            let calib_ctx: Option<(&Path, CalibMeta, CalibSplit)> = match opts.calib_dir.as_deref() {
                Some(dir) => {
                    let meta = CalibMeta::load(dir).map_err(PackError::Format)?;
                    meta.validate_qwen4_moe(cfg.num_hidden_layers, hs, cfg.num_experts)
                        .map_err(PackError::Format)?;
                    let split = meta.compute_split(opts.effective_calib_holdout());
                    if verbose {
                        eprintln!(
                            "Loaded GPTQ calibration from {} (tokens={}, docs={}, fit={}, eval={}, holdout={})",
                            dir.display(),
                            meta.tokens,
                            meta.docs,
                            split.fit_tokens,
                            split.total_tokens - split.eval_start,
                            split.is_holdout
                        );
                    }
                    Some((dir, meta, split))
                }
                None => None,
            };
            let do_calib_eval = calib_ctx.is_some() && opts.calib_report.is_some();
            let mut calib_layer_reports: Vec<LayerCalibMetrics> = Vec::new();
            let mut calib_totals = LayerCalibMetrics::default();
            let mut gptq_experts_secs = 0.0f64;
            let (g_bytes, u_bytes, d_bytes, g_sc_off, d_sc_off) = if use_moe_g64 {
                let gb = q2_g64_total_bytes(moe_inter, hs);
                let db = q2_g64_total_bytes(hs, moe_inter);
                (
                    gb,
                    gb,
                    db,
                    q2_g64_scales_offset(moe_inter, hs),
                    q2_g64_scales_offset(hs, moe_inter),
                )
            } else {
                let gb = q2_g32_total_bytes(moe_inter, hs);
                let db = q2_g32_total_bytes(hs, moe_inter);
                (
                    gb,
                    gb,
                    db,
                    q2_g32_scales_offset(moe_inter, hs),
                    q2_g32_scales_offset(hs, moe_inter),
                )
            };
            let exp_stride = g_bytes + u_bytes + d_bytes;
            let exp_had = profile.trunk_group_had_log2(eff_had, &[hs, moe_inter]);
            let exp_use_mse = profile == PackProfile::Q2M || use_moe_g64;
            let gptq_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .max(1);

            // Stage 3 Pass 1: per-expert sensitivity + SuMoE S_max + shrunk knapsack allocation.
            let mixed_plan: Option<MixedAllocPlan> = if let Some(budget) = opts.moe_mixed_budget {
                if (hs % 64 != 0) || (moe_inter % 64 != 0) {
                    return Err(PackError::Format(format!(
                        "--moe-mixed requires hidden_size ({hs}) and moe_intermediate_size ({moe_inter}) divisible by 64"
                    )));
                }
                if cfg.num_experts > EXPS_MAP_MAX_LOCAL_IDX + 1 {
                    return Err(PackError::Format(format!(
                        "--moe-mixed supports at most {} experts per layer (got {})",
                        EXPS_MAP_MAX_LOCAL_IDX + 1,
                        cfg.num_experts
                    )));
                }
                let (calib_dir, calib_meta, calib_split) = calib_ctx
                    .as_ref()
                    .ok_or_else(|| PackError::InvalidArg("--moe-mixed requires --calib".into()))?;
                let t_sens = Instant::now();
                let mut all_sens: Vec<ExpertSensitivity> =
                    Vec::with_capacity(cfg.num_hidden_layers * cfg.num_experts);
                for l in 0..cfg.num_hidden_layers {
                    tracker.emit(
                        format!(
                            "Analyzing layer {}/{} expert sensitivity",
                            l + 1,
                            cfg.num_hidden_layers
                        ),
                        0.005
                            + 0.014 * (l as f32 / cfg.num_hidden_layers.max(1) as f32),
                    )?;
                    let calib_layer =
                        CalibLayer::load(calib_dir, calib_meta, l, exp_had, gptq_threads)
                            .map_err(PackError::Format)?;
                    let layer_sens = compute_layer_expert_sensitivities(
                        &w,
                        &calib_layer,
                        l,
                        hs,
                        moe_inter,
                        cfg.num_experts,
                        exp_had,
                        calib_split.fit_tokens,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                    all_sens.extend(layer_sens);
                }
                let mixed_cfg = MixedAllocConfig {
                    budget,
                    alpha: opts.moe_mixed_alpha,
                    layer_normalized: opts.moe_mixed_layer_norm,
                    pin_super: opts.moe_mixed_pin_super,
                };
                let plan = allocate_mixed_experts(
                    &all_sens,
                    cfg.num_hidden_layers,
                    cfg.num_experts,
                    hs,
                    moe_inter,
                    mixed_cfg,
                )
                .map_err(PackError::InvalidArg)?;
                if verbose {
                    eprintln!(
                        "Sensitivity scan completed in {:.1}s",
                        t_sens.elapsed().as_secs_f64()
                    );
                    plan.print_stderr();
                }
                Some(plan)
            } else {
                None
            };

            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_q4(&w, "output.weight");
            }
            est_total += est_gguf_q4(&w, "output_hc_down.weight");
            est_total += est_gguf_q4(&w, "output_hc_up.weight");
            if !cfg.ple_layers.is_empty() {
                est_total += est_gguf_rowpacked(&w, "per_layer_token_embd.weight");
            }
            let est_moe_trunk = |name: &str, l: usize, kind: TrunkKind| -> u64 {
                if profile == PackProfile::Q2M {
                    est_gguf_trunk(&w, name, profile, l, cfg.num_hidden_layers, kind)
                } else {
                    est_gguf_q4(&w, name)
                }
            };
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                est_total += est_gguf_q4(&w, &format!("{p}.hc_attn_down_inject.weight"));
                est_total += est_gguf_q4(&w, &format!("{p}.hc_attn_up.weight"));
                if cfg.is_recurrent(l) {
                    est_total += est_moe_trunk(&format!("{p}.attn_qkv_gate.weight"), l, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_moe_trunk(&format!("{p}.ssm_out.weight"), l, TrunkKind::SlidingOrDeltaNet);
                } else {
                    est_total += est_moe_trunk(&format!("{p}.attn_q.weight"), l, TrunkKind::FullAttnQk);
                    est_total += est_moe_trunk(&format!("{p}.attn_k.weight"), l, TrunkKind::FullAttnQk);
                    est_total += est_moe_trunk(&format!("{p}.attn_v.weight"), l, TrunkKind::FullAttnVo);
                    est_total += est_moe_trunk(&format!("{p}.attn_output.weight"), l, TrunkKind::FullAttnVo);
                }
                est_total += est_gguf_q4(&w, &format!("{p}.hc_ffn_down_inject.weight"));
                est_total += est_gguf_q4(&w, &format!("{p}.hc_ffn_up.weight"));
                est_total += est_moe_trunk(&format!("{p}.ffn_gate_shexp.weight"), l, TrunkKind::SharedExpert);
                est_total += est_moe_trunk(&format!("{p}.ffn_up_shexp.weight"), l, TrunkKind::SharedExpert);
                est_total += est_moe_trunk(&format!("{p}.ffn_down_shexp.weight"), l, TrunkKind::SharedExpert);
                if cfg.has_ple(l) {
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_key.weight"));
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_value.weight"));
                }
                if let Some(ref plan) = mixed_plan {
                    est_total += plan.layers[l].expert_bytes;
                } else {
                    est_total += (cfg.num_experts as u64) * (exp_stride as u64);
                }
            }
            tracker.set_total(est_total);
            tracker.emit("Preparing Qwen4 MoE archive", 0.02)?;

            let cfg_bytes = cfg.to_json_bytes();
            let mut writer = AegonWriter::create(&tmp_path, ArchId::QwenMoE, &cfg_bytes, &tok_bin)
                .map_err(PackError::Io)?;
            pack_gguf_q4_rowpacked_streaming(
                &w,
                "token_embd.weight",
                verbose,
                &mut writer,
                &mut stats,
                tracker,
            )?;
            if !cfg.tie_word_embeddings {
                let b = pack_gguf_q4_soa(&w, "output.weight", use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, "Packing output.weight")?;
            }
            pack_gguf_f32(&w, "output_hc_norm.weight", &mut writer, &mut stats)?;
            let b = pack_gguf_q4_soa(&w, "output_hc_down.weight", use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, "Packing output_hc_down.weight")?;
            let b = pack_gguf_q4_soa(&w, "output_hc_up.weight", use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, "Packing output_hc_up.weight")?;
            if !cfg.ple_layers.is_empty() {
                pack_gguf_q4_rowpacked_streaming(
                    &w,
                    "per_layer_token_embd.weight",
                    verbose,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }

            let pack_mat_q2 = |view: TensorView<'_>, sc_off: usize, dst: &mut [u8]| -> Result<(), String> {
                let (ggml_type, bytes, rows, cols) = match view {
                    TensorView::Gguf {
                        ggml_type,
                        bytes,
                        rows,
                        cols,
                    } => (ggml_type, bytes, rows, cols),
                    _ => return Err("expected GGUF expert matrix".into()),
                };
                let row_in = ggml_type.row_bytes(cols)?;
                let n_groups = if use_moe_g64 { cols / 64 } else { cols / 32 };
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..rows {
                    dequantize_gguf_row(
                        ggml_type,
                        &bytes[r * row_in..(r + 1) * row_in],
                        &mut f32_row,
                    )?;
                    if exp_had > 0 {
                        fwht_inplace(&mut f32_row, exp_had);
                    }
                    if use_moe_g64 {
                        quantize_row_q2_g64(
                            &f32_row,
                            &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)],
                            &mut sc_tmp,
                        );
                    } else if exp_use_mse {
                        quantize_row_q2_g32_mse(
                            &f32_row,
                            &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)],
                            &mut sc_tmp,
                        );
                    } else {
                        quantize_row_q2_g32(
                            &f32_row,
                            &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)],
                            &mut sc_tmp,
                        );
                    }
                    let sd = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                Ok(())
            };
            let dequant_gguf_matrix_rot = |view: TensorView<'_>, had_log2: u32| -> Result<Vec<f32>, String> {
                let (ggml_type, bytes, rows, cols) = match view {
                    TensorView::Gguf {
                        ggml_type,
                        bytes,
                        rows,
                        cols,
                    } => (ggml_type, bytes, rows, cols),
                    _ => return Err("expected GGUF expert matrix".into()),
                };
                let row_in = ggml_type.row_bytes(cols)?;
                let mut mat = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let row = &mut mat[r * cols..(r + 1) * cols];
                    dequantize_gguf_row(ggml_type, &bytes[r * row_in..(r + 1) * row_in], row)?;
                    if had_log2 > 0 {
                        fwht_inplace(row, had_log2);
                    }
                }
                Ok(mat)
            };
            let max_exp_stride = if mixed_plan.is_some() {
                ExpertDType::Q3G32.record_bytes(hs, moe_inter)
            } else {
                exp_stride
            };
            let mut chunk_buf = if calib_ctx.is_some() {
                vec![0u8; gptq_threads.min(cfg.num_experts.max(1)) * max_exp_stride]
            } else {
                vec![0u8; 8 * exp_stride]
            };

            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.hc_attn_norm.weight"), &mut writer, &mut stats)?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_attn_down_inject.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_attn_up.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if cfg.is_recurrent(l) {
                    if profile == PackProfile::Q2M {
                        let qkvgn = format!("{p}.attn_qkv_gate.weight");
                        let on = format!("{p}.ssm_out.weight");
                        let qc = w.matrix_shape(&qkvgn).map_err(PackError::Format)?.1;
                        let oc = w.matrix_shape(&on).map_err(PackError::Format)?.1;
                        let in_had = profile.trunk_group_had_log2(eff_had, &[qc]);
                        let out_had = profile.trunk_group_had_log2(eff_had, &[oc]);
                        let qq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, qc);
                        let oq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, oc);
                        let b = pack_gguf_matrix_general(&w, &qkvgn, qq, in_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        pack_gguf_f32(&w, &format!("{p}.ssm_beta_alpha.weight"), &mut writer, &mut stats)?;
                        let b = pack_gguf_matrix_general(&w, &on, oq, out_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    } else {
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_qkv_gate.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        pack_gguf_f32(&w, &format!("{p}.ssm_beta_alpha.weight"), &mut writer, &mut stats)?;
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.ssm_out.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                    pack_gguf_f32(&w, &format!("{p}.ssm_conv1d.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_a"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_dt.bias"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_norm.weight"), &mut writer, &mut stats)?;
                } else {
                    if profile == PackProfile::Q2M {
                        let qn = format!("{p}.attn_q.weight");
                        let kn = format!("{p}.attn_k.weight");
                        let vn = format!("{p}.attn_v.weight");
                        let on = format!("{p}.attn_output.weight");
                        let qc = w.matrix_shape(&qn).map_err(PackError::Format)?.1;
                        let kc = w.matrix_shape(&kn).map_err(PackError::Format)?.1;
                        let vc = w.matrix_shape(&vn).map_err(PackError::Format)?.1;
                        let oc = w.matrix_shape(&on).map_err(PackError::Format)?.1;
                        let qkv_had = profile.trunk_group_had_log2(eff_had, &[qc, kc, vc]);
                        let o_had = profile.trunk_group_had_log2(eff_had, &[oc]);
                        let qq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnQk, qc);
                        let kq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnQk, kc);
                        let vq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnVo, vc);
                        let oq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnVo, oc);
                        let b = pack_gguf_matrix_general(&w, &qn, qq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &kn, kq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &vn, vq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &on, oq, o_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    } else {
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_q.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_k.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_v.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_output.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                    pack_gguf_f32(&w, &format!("{p}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                }
                pack_gguf_f32(&w, &format!("{p}.hc_ffn_norm.weight"), &mut writer, &mut stats)?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_ffn_down_inject.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_ffn_up.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                pack_gguf_f32(&w, &format!("{p}.ffn_gate_inp.weight"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.ffn_gate_inp_shexp.weight"), &mut writer, &mut stats)?;
                if profile == PackProfile::Q2M {
                    let sgn = format!("{p}.ffn_gate_shexp.weight");
                    let sun = format!("{p}.ffn_up_shexp.weight");
                    let sdn = format!("{p}.ffn_down_shexp.weight");
                    let sh_in_had = exp_had;
                    let sh_down_had = profile.trunk_group_had_log2(eff_had, &[sh_inter]);
                    let sgq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SharedExpert, hs);
                    let sdq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SharedExpert, sh_inter);
                    let b = pack_gguf_matrix_general(&w, &sgn, sgq, sh_in_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &sun, sgq, sh_in_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &sdn, sdq, sh_down_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                } else {
                    let b = pack_gguf_matrix_general(&w, &format!("{p}.ffn_gate_shexp.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &format!("{p}.ffn_up_shexp.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &format!("{p}.ffn_down_shexp.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                }
                if cfg.has_ple(l) {
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ple_key.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ple_value.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_key.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_query.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_conv.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_conv1d.weight"), &mut writer, &mut stats)?;
                }

                // Stream-pack all MoE experts contiguously (gate+up+down).
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                if let Some(ref plan) = mixed_plan {
                    let (calib_dir, calib_meta, calib_split) = calib_ctx.as_ref().unwrap();
                    let t_exp = Instant::now();
                    let calib_layer =
                        CalibLayer::load(calib_dir, calib_meta, l, exp_had, gptq_threads)
                            .map_err(PackError::Format)?;
                    let layer_dtypes = &plan.dtypes[l];
                    let mut q2g64_eids = Vec::new();
                    let mut q3g32_eids = Vec::new();
                    for (eid, &dt) in layer_dtypes.iter().enumerate() {
                        match dt {
                            ExpertDType::Q2G64 => q2g64_eids.push(eid),
                            ExpertDType::Q3G32 => q3g32_eids.push(eid),
                            other => {
                                return Err(PackError::Format(format!(
                                    "unexpected format {other:?} in mixed plan"
                                )));
                            }
                        }
                    }

                    let use_gptq = calib_split.fit_tokens > 0;
                    let (u_gu_q2, u_gu_q3, fit_routes, eval_routes) = if use_gptq {
                        let h_layer = compute_hessian(
                            &calib_layer.x_rot[..calib_split.fit_tokens * hs],
                            calib_split.fit_tokens,
                            hs,
                            None,
                            gptq_threads,
                        );
                        let u_q2 = if !q2g64_eids.is_empty() {
                            Some(compute_hinv_chol(&h_layer, hs, GPTQ_DAMP_GATE_UP))
                        } else {
                            None
                        };
                        let u_q3 = if !q3g32_eids.is_empty() {
                            Some(compute_hinv_chol(&h_layer, hs, GPTQ_DAMP_Q3_GATE_UP))
                        } else {
                            None
                        };
                        let fr = calib_layer.expert_routes(
                            0,
                            calib_split.fit_tokens,
                            cfg.num_experts,
                        );
                        let er = if do_calib_eval {
                            Some(calib_layer.expert_routes(
                                calib_split.eval_start,
                                calib_split.total_tokens,
                                cfg.num_experts,
                            ))
                        } else {
                            None
                        };
                        (u_q2, u_q3, Some(fr), er)
                    } else {
                        (None, None, None, None)
                    };

                    let mut layer_metrics = LayerCalibMetrics {
                        layer: l,
                        ..Default::default()
                    };
                    let mut packed_in_layer = 0usize;
                    let mut layer_exp_bytes = 0u64;

                    for (fmt, eids_list, u_gu_opt) in [
                        (ExpertDType::Q2G64, &q2g64_eids, u_gu_q2.as_deref()),
                        (ExpertDType::Q3G32, &q3g32_eids, u_gu_q3.as_deref()),
                    ] {
                        if eids_list.is_empty() {
                            continue;
                        }
                        let stride = fmt.record_bytes(hs, moe_inter);
                        let fg_bytes = fmt.gate_bytes(hs, moe_inter);
                        let fu_bytes = fg_bytes;
                        let tidx = writer
                            .begin_streaming_tensor_with_flags(
                                &fmt.tensor_name(l),
                                fmt.dtype(),
                                &[eids_list.len() as u64, stride as u64],
                                exp_had,
                            )
                            .map_err(PackError::Io)?;
                        let chunk_n = gptq_threads.min(eids_list.len()).max(1);
                        let mut pos_i = 0usize;
                        while pos_i < eids_list.len() {
                            let take = chunk_n.min(eids_list.len() - pos_i);
                            let slice = &mut chunk_buf[..take * stride];
                            let w_ref = &w;
                            let g_ref = g_name.as_str();
                            let u_ref = u_name.as_str();
                            let d_ref = d_name.as_str();
                            let calib_ref = &calib_layer;
                            let fr_ref = fit_routes.as_deref();
                            let er_ref = eval_routes.as_deref();
                            let fit_tokens = calib_split.fit_tokens;
                            let first_err: Mutex<Option<String>> = Mutex::new(None);
                            let mut slot_metrics = vec![LayerCalibMetrics::default(); take];
                            let sub_eids = &eids_list[pos_i..pos_i + take];
                            std::thread::scope(|s| {
                                let mut rem = slice;
                                for (k, slot_m) in slot_metrics.iter_mut().enumerate() {
                                    let (esl, next) = rem.split_at_mut(stride);
                                    rem = next;
                                    let eid = sub_eids[k];
                                    let err_ref = &first_err;
                                    let deq_fn = &dequant_gguf_matrix_rot;
                                    s.spawn(move || {
                                        let (g_sl, rest) = esl.split_at_mut(fg_bytes);
                                        let (u_sl, d_sl) = rest.split_at_mut(fu_bytes);
                                        let res = (|| -> Result<LayerCalibMetrics, String> {
                                            let mut wg =
                                                deq_fn(w_ref.expert_matrix(g_ref, eid)?, exp_had)?;
                                            let mut wu =
                                                deq_fn(w_ref.expert_matrix(u_ref, eid)?, exp_had)?;
                                            let mut wd =
                                                deq_fn(w_ref.expert_matrix(d_ref, eid)?, exp_had)?;
                                            if let (Some(u_gu), Some(fr)) = (u_gu_opt, fr_ref) {
                                                let ev = er_ref.map(|er| er[eid].as_slice());
                                                Ok(pack_expert_gptq_fmt(
                                                    eid,
                                                    hs,
                                                    moe_inter,
                                                    exp_had,
                                                    fmt,
                                                    &mut wg,
                                                    &mut wu,
                                                    &mut wd,
                                                    u_gu,
                                                    calib_ref,
                                                    fit_tokens,
                                                    &fr[eid],
                                                    ev,
                                                    g_sl,
                                                    u_sl,
                                                    d_sl,
                                                ))
                                            } else {
                                                rtn_quantize_matrix_fmt(&wg, moe_inter, hs, fmt, g_sl);
                                                rtn_quantize_matrix_fmt(&wu, moe_inter, hs, fmt, u_sl);
                                                rtn_quantize_matrix_fmt(&wd, hs, moe_inter, fmt, d_sl);
                                                Ok(LayerCalibMetrics::default())
                                            }
                                        })();
                                        match res {
                                            Ok(m) => *slot_m = m,
                                            Err(e) => {
                                                let mut guard = err_ref.lock().unwrap();
                                                if guard.is_none() {
                                                    *guard = Some(e);
                                                }
                                            }
                                        }
                                    });
                                }
                            });
                            if let Some(e) = first_err.into_inner().unwrap() {
                                return Err(PackError::Format(e));
                            }
                            for m in &slot_metrics {
                                layer_metrics.accumulate(m);
                            }
                            let chunk_bytes = take * stride;
                            writer
                                .write_tensor_chunk(tidx, &chunk_buf[..chunk_bytes])
                                .map_err(PackError::Io)?;
                            pos_i += take;
                            packed_in_layer += take;
                            tracker.advance(
                                chunk_bytes as u64,
                                format!(
                                    "Packing layer {}/{} mixed experts ({}/{})",
                                    l + 1,
                                    cfg.num_hidden_layers,
                                    packed_in_layer,
                                    cfg.num_experts
                                ),
                            )?;
                        }
                        let fmt_bytes = (eids_list.len() as u64) * (stride as u64);
                        layer_exp_bytes += fmt_bytes;
                        match fmt {
                            ExpertDType::Q2G64 => {
                                stats.q2_g64_tensors += 1;
                                stats.q2_g64_bytes += fmt_bytes;
                            }
                            ExpertDType::Q3G32 => {
                                stats.q3_tensors += 1;
                                stats.q3_bytes += fmt_bytes;
                            }
                            _ => {}
                        }
                        if exp_had > 0 {
                            stats.rotated_tensors += 1;
                        }
                    }

                    // Write blk.L.exps_map ONLY when the layer is mixed (omitted when homogeneous).
                    if !q2g64_eids.is_empty() && !q3g32_eids.is_empty() {
                        let mut map_bytes = vec![0u8; cfg.num_experts * 2];
                        for (local_idx, &eid) in q2g64_eids.iter().enumerate() {
                            let entry = encode_expert_map_entry(ExpertDType::Q2G64, local_idx)
                                .map_err(PackError::Format)?;
                            map_bytes[eid * 2..eid * 2 + 2].copy_from_slice(&entry.to_le_bytes());
                        }
                        for (local_idx, &eid) in q3g32_eids.iter().enumerate() {
                            let entry = encode_expert_map_entry(ExpertDType::Q3G32, local_idx)
                                .map_err(PackError::Format)?;
                            map_bytes[eid * 2..eid * 2 + 2].copy_from_slice(&entry.to_le_bytes());
                        }
                        writer
                            .add_tensor(
                                &format!("{p}.exps_map"),
                                DType::U16,
                                &[cfg.num_experts as u64],
                                &map_bytes,
                            )
                            .map_err(PackError::Io)?;
                    }

                    gptq_experts_secs += t_exp.elapsed().as_secs_f64();
                    calib_totals.accumulate(&layer_metrics);
                    if verbose && do_calib_eval {
                        eprintln!(
                            "  [MIX L{:02} Q3={:>3}/Q2_64={:>3}] gate {:.5}->{:.5} | up {:.5}->{:.5} | down {:.5}->{:.5} | e2e {:.5}->{:.5} | cold={} ({:.1}s)",
                            l,
                            q3g32_eids.len(),
                            q2g64_eids.len(),
                            layer_metrics.gate.rtn_rel(),
                            layer_metrics.gate.gptq_rel(),
                            layer_metrics.up.rtn_rel(),
                            layer_metrics.up.gptq_rel(),
                            layer_metrics.down.rtn_rel(),
                            layer_metrics.down.gptq_rel(),
                            layer_metrics.ffn_e2e.rtn_rel(),
                            layer_metrics.ffn_e2e.gptq_rel(),
                            layer_metrics.cold_experts,
                            t_exp.elapsed().as_secs_f64()
                        );
                    }
                    calib_layer_reports.push(layer_metrics);
                    let exps_total_elems =
                        (cfg.num_experts as u64) * 3 * (hs as u64) * (moe_inter as u64);
                    stats.trunk_elems += exps_total_elems;
                    stats.trunk_bytes += layer_exp_bytes;
                } else {
                    // Homogeneous path (unchanged from Stage 1 / Stage 2 — byte-identical without --moe-mixed).
                    let (exps_name, exps_dtype) = if use_moe_g64 {
                        (format!("{p}.exps_q2g64"), DType::Q2G64)
                    } else {
                        (format!("{p}.exps_q2g32"), DType::Q2G32)
                    };
                    let tidx = writer
                        .begin_streaming_tensor_with_flags(
                            &exps_name,
                            exps_dtype,
                            &[cfg.num_experts as u64, exp_stride as u64],
                            exp_had,
                        )
                        .map_err(PackError::Io)?;
                    if let Some((calib_dir, ref calib_meta, ref calib_split)) = calib_ctx {
                        let t_exp = Instant::now();
                        let calib_layer =
                            CalibLayer::load(calib_dir, calib_meta, l, exp_had, gptq_threads)
                                .map_err(PackError::Format)?;
                        let h_layer = compute_hessian(
                            &calib_layer.x_rot[..calib_split.fit_tokens * hs],
                            calib_split.fit_tokens,
                            hs,
                            None,
                            gptq_threads,
                        );
                        let u_gu = compute_hinv_chol(&h_layer, hs, GPTQ_DAMP_GATE_UP);
                        let fit_routes = calib_layer.expert_routes(
                            0,
                            calib_split.fit_tokens,
                            cfg.num_experts,
                        );
                        let eval_routes = if do_calib_eval {
                            Some(calib_layer.expert_routes(
                                calib_split.eval_start,
                                calib_split.total_tokens,
                                cfg.num_experts,
                            ))
                        } else {
                            None
                        };
                        let mut layer_metrics = LayerCalibMetrics {
                            layer: l,
                            ..Default::default()
                        };
                        let chunk_n = gptq_threads.min(cfg.num_experts).max(1);
                        let mut e0 = 0usize;
                        while e0 < cfg.num_experts {
                            let take = chunk_n.min(cfg.num_experts - e0);
                            let slice = &mut chunk_buf[..take * exp_stride];
                            let w_ref = &w;
                            let g_ref = g_name.as_str();
                            let u_ref = u_name.as_str();
                            let d_ref = d_name.as_str();
                            let u_gu_ref = &u_gu;
                            let calib_ref = &calib_layer;
                            let fit_routes_ref = &fit_routes;
                            let eval_routes_ref = eval_routes.as_deref();
                            let fit_tokens = calib_split.fit_tokens;
                            let first_err: Mutex<Option<String>> = Mutex::new(None);
                            let mut slot_metrics = vec![LayerCalibMetrics::default(); take];
                            std::thread::scope(|s| {
                                let mut rem = slice;
                                for (k, slot_m) in slot_metrics.iter_mut().enumerate() {
                                    let (esl, next) = rem.split_at_mut(exp_stride);
                                    rem = next;
                                    let eid = e0 + k;
                                    let err_ref = &first_err;
                                    let deq_fn = &dequant_gguf_matrix_rot;
                                    s.spawn(move || {
                                        let (g_sl, rest) = esl.split_at_mut(g_bytes);
                                        let (u_sl, d_sl) = rest.split_at_mut(u_bytes);
                                        let res = (|| -> Result<LayerCalibMetrics, String> {
                                            let mut wg =
                                                deq_fn(w_ref.expert_matrix(g_ref, eid)?, exp_had)?;
                                            let mut wu =
                                                deq_fn(w_ref.expert_matrix(u_ref, eid)?, exp_had)?;
                                            let mut wd =
                                                deq_fn(w_ref.expert_matrix(d_ref, eid)?, exp_had)?;
                                            let ev = eval_routes_ref.map(|er| er[eid].as_slice());
                                            Ok(pack_expert_gptq(
                                                eid,
                                                hs,
                                                moe_inter,
                                                exp_had,
                                                use_moe_g64,
                                                g_sc_off,
                                                d_sc_off,
                                                &mut wg,
                                                &mut wu,
                                                &mut wd,
                                                u_gu_ref,
                                                calib_ref,
                                                fit_tokens,
                                                &fit_routes_ref[eid],
                                                ev,
                                                g_sl,
                                                u_sl,
                                                d_sl,
                                            ))
                                        })();
                                        match res {
                                            Ok(m) => *slot_m = m,
                                            Err(e) => {
                                                let mut guard = err_ref.lock().unwrap();
                                                if guard.is_none() {
                                                    *guard = Some(e);
                                                }
                                            }
                                        }
                                    });
                                }
                            });
                            if let Some(e) = first_err.into_inner().unwrap() {
                                return Err(PackError::Format(e));
                            }
                            for m in &slot_metrics {
                                layer_metrics.accumulate(m);
                            }
                            let chunk_bytes = take * exp_stride;
                            writer
                                .write_tensor_chunk(tidx, &chunk_buf[..chunk_bytes])
                                .map_err(PackError::Io)?;
                            e0 += take;
                            tracker.advance(
                                chunk_bytes as u64,
                                format!(
                                    "Packing layer {}/{} GPTQ experts ({}/{})",
                                    l + 1,
                                    cfg.num_hidden_layers,
                                    e0,
                                    cfg.num_experts
                                ),
                            )?;
                        }
                        gptq_experts_secs += t_exp.elapsed().as_secs_f64();
                        calib_totals.accumulate(&layer_metrics);
                        if verbose && do_calib_eval {
                            eprintln!(
                                "  [GPTQ L{:02}] gate {:.5}->{:.5} | up {:.5}->{:.5} | down {:.5}->{:.5} | e2e {:.5}->{:.5} | cold={} ({:.1}s)",
                                l,
                                layer_metrics.gate.rtn_rel(),
                                layer_metrics.gate.gptq_rel(),
                                layer_metrics.up.rtn_rel(),
                                layer_metrics.up.gptq_rel(),
                                layer_metrics.down.rtn_rel(),
                                layer_metrics.down.gptq_rel(),
                                layer_metrics.ffn_e2e.rtn_rel(),
                                layer_metrics.ffn_e2e.gptq_rel(),
                                layer_metrics.cold_experts,
                                t_exp.elapsed().as_secs_f64()
                            );
                        }
                        calib_layer_reports.push(layer_metrics);
                    } else {
                        let mut e0 = 0usize;
                        while e0 < cfg.num_experts {
                            let take = 8.min(cfg.num_experts - e0);
                            let slice = &mut chunk_buf[..take * exp_stride];
                            slice.fill(0);
                            let w_ref = &w;
                            let g_ref = g_name.as_str();
                            let u_ref = u_name.as_str();
                            let d_ref = d_name.as_str();
                            let first_err: Mutex<Option<String>> = Mutex::new(None);
                            std::thread::scope(|s| {
                                let mut rem = slice;
                                for k in 0..take {
                                    let (esl, next) = rem.split_at_mut(exp_stride);
                                    rem = next;
                                    let eid = e0 + k;
                                    let err_ref = &first_err;
                                    s.spawn(move || {
                                        let (g_sl, rest) = esl.split_at_mut(g_bytes);
                                        let (u_sl, d_sl) = rest.split_at_mut(u_bytes);
                                        let res = w_ref
                                            .expert_matrix(g_ref, eid)
                                            .and_then(|v| pack_mat_q2(v, g_sc_off, g_sl))
                                            .and_then(|()| w_ref.expert_matrix(u_ref, eid))
                                            .and_then(|v| pack_mat_q2(v, g_sc_off, u_sl))
                                            .and_then(|()| w_ref.expert_matrix(d_ref, eid))
                                            .and_then(|v| pack_mat_q2(v, d_sc_off, d_sl));
                                        if let Err(e) = res {
                                            let mut guard = err_ref.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(e);
                                            }
                                        }
                                    });
                                }
                            });
                            if let Some(e) = first_err.into_inner().unwrap() {
                                return Err(PackError::Format(e));
                            }
                            let chunk_bytes = take * exp_stride;
                            writer
                                .write_tensor_chunk(tidx, &chunk_buf[..chunk_bytes])
                                .map_err(PackError::Io)?;
                            e0 += take;
                            tracker.advance(
                                chunk_bytes as u64,
                                format!(
                                    "Packing layer {}/{} experts ({}/{})",
                                    l + 1,
                                    cfg.num_hidden_layers,
                                    e0,
                                    cfg.num_experts
                                ),
                            )?;
                        }
                    }
                    let exps_total_bytes = (cfg.num_experts as u64) * (exp_stride as u64);
                    let exps_total_elems =
                        (cfg.num_experts as u64) * 3 * (hs as u64) * (moe_inter as u64);
                    if use_moe_g64 {
                        stats.q2_g64_tensors += 1;
                        stats.q2_g64_bytes += exps_total_bytes;
                    } else {
                        stats.q2_g32_tensors += 1;
                        stats.q2_g32_bytes += exps_total_bytes;
                    }
                    if exp_had > 0 {
                        stats.rotated_tensors += 1;
                    }
                    stats.trunk_elems += exps_total_elems;
                    stats.trunk_bytes += exps_total_bytes;
                }
                if verbose && ((l + 1) % 4 == 0 || l + 1 == cfg.num_hidden_layers) {
                    eprintln!(
                        "  Packed Qwen4 MoE layer {}/{} ({:.1}s)",
                        l + 1,
                        cfg.num_hidden_layers,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            tracker.emit("Finalizing archive", 0.99)?;
            writer.finish().map_err(PackError::Io)?;
            if let Some((calib_dir, _, calib_split)) = calib_ctx {
                if do_calib_eval {
                    let moe_dtype = if mixed_plan.is_some() {
                        "MIXED(Q2_G64+Q3_G32)".to_string()
                    } else if use_moe_g64 {
                        "Q2_G64".to_string()
                    } else {
                        "Q2_G32".to_string()
                    };
                    calib_done_report = Some(CalibReport {
                        calib_dir: calib_dir.display().to_string(),
                        model: gguf_path.display().to_string(),
                        profile: profile.as_str().to_string(),
                        had_block: if exp_had > 0 { 1usize << exp_had } else { 0 },
                        moe_dtype,
                        split: calib_split,
                        pack_secs: 0.0,
                        gptq_experts_secs,
                        layers: calib_layer_reports,
                        totals: calib_totals,
                        mixed_plan,
                    });
                } else {
                    calib_applied_info = Some((calib_split.fit_tokens, gptq_experts_secs));
                }
            }
        }
    }

    std::fs::rename(&tmp_path, out_path)
        .map_err(|e| PackError::Io(format!("rename {} -> {}: {e}", tmp_path.display(), out_path.display())))?;
    guard.disarm();
    let output_bytes = std::fs::metadata(out_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();
    tracker.finish();

    if let Some(mut rep) = calib_done_report {
        rep.pack_secs = elapsed_secs;
        if verbose || opts.calib_report.is_some() {
            rep.print_stderr();
        }
        if let Some(ref rep_path) = opts.calib_report {
            if let Some(parent) = rep_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        PackError::Io(format!("create_dir_all {}: {e}", parent.display()))
                    })?;
                }
            }
            std::fs::write(rep_path, rep.to_json())
                .map_err(|e| PackError::Io(format!("write {}: {e}", rep_path.display())))?;
            if verbose {
                eprintln!("Wrote calibration report to {}", rep_path.display());
            }
        }
    } else if let Some((fit_tok, exp_secs)) = calib_applied_info {
        if verbose {
            eprintln!("GPTQ calibration applied (fit_tokens={fit_tok}, experts={exp_secs:.1}s)");
        }
    }

    if verbose {
        stats.print(profile, use_mse_q4, eff_had);
        eprintln!(
            "DONE: packed {} -> {} ({:.2} GB) in {:.1}s",
            gguf_path.display(),
            out_path.display(),
            output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            elapsed_secs
        );
    }

    Ok(PackSummary {
        arch,
        profile,
        mse_q4: use_mse_q4,
        had_log2: eff_had,
        stats,
        output_bytes,
        elapsed_secs,
    })
}

// ---------------------------------------------------------------------------
// HuggingFace Safetensors directory packer (Gemma 4)
// ---------------------------------------------------------------------------

fn pack_from_safetensors_dir(
    model_dir: &Path,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    if opts.calib_dir.is_some() {
        return Err(PackError::InvalidArg(
            "--calib is currently only supported for Qwen4Moe GGUF models".into(),
        ));
    }
    let t0 = Instant::now();
    let profile = opts.profile;
    let use_mse_q4 = opts.effective_mse_q4();
    let eff_had = opts.effective_had_log2();
    let verbose = opts.verbose_stderr;
    let mut stats = PackStats::default();

    let raw_cfg_bytes = std::fs::read(model_dir.join("config.json"))
        .map_err(|e| PackError::Io(format!("read config.json: {e}")))?;
    let cfg = Gemma4Config::from_json_bytes(&raw_cfg_bytes).map_err(PackError::Format)?;
    let vision_plan = match vision {
        Some(vw) => {
            validate_vision_compat(ModelArch::Gemma4, cfg.hidden_size, vw)?;
            Some(plan_vision_tensors(vw)?)
        }
        None => None,
    };
    let cfg_bytes = match vision {
        Some(vw) => embed_vision_config_json(&raw_cfg_bytes, &vw.cfg)?,
        None => raw_cfg_bytes,
    };
    if verbose {
        eprintln!(
            "Loaded Gemma4 config (profile={}, mse_q4={}, had_block={}): layers={} hidden={} inter={} heads={}/{} head_dim={}/{} kv_shared={} ple_dim={}",
            profile.as_str(),
            use_mse_q4,
            if eff_had > 0 { 1usize << eff_had } else { 0 },
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.global_head_dim,
            cfg.num_kv_shared_layers,
            cfg.hidden_size_per_layer_input
        );
        eprintln!("Compiling tokenizer.json -> AEGTOK1 binary...");
    }

    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| PackError::Io(format!("read tokenizer.json: {e}")))?;
    let tok_bin = AegonTokenizer::compile_hf_json(&tok_json).map_err(PackError::Format)?;
    if verbose {
        eprintln!(
            "  Compiled tokenizer: {:.2} MB",
            tok_bin.len() as f64 / (1024.0 * 1024.0)
        );
    }

    let mut st = File::open(model_dir.join("model.safetensors"))
        .map_err(|e| PackError::Io(format!("open model.safetensors: {e}")))?;
    let (_, map) = parse_safetensors_header(&mut st)?;
    if verbose {
        eprintln!("Parsed safetensors header: {} tensors", map.len());
    }

    let mut est_total = est_st_rowpacked(&map, "model.language_model.embed_tokens.weight");
    if cfg.hidden_size_per_layer_input > 0 {
        est_total += est_st_rowpacked(&map, "model.language_model.embed_tokens_per_layer.weight");
        est_total += est_st_q4(
            &map,
            "model.language_model.per_layer_model_projection.weight",
        );
    }
    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let (qk_kind, vo_kind) = if cfg.layer_types[l] == LayerType::Full {
            (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
        } else {
            (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
        };
        est_total += est_st_trunk(&map, &format!("{pfx}.self_attn.q_proj.weight"), profile, l, cfg.num_hidden_layers, qk_kind);
        est_total += est_st_trunk(&map, &format!("{pfx}.self_attn.o_proj.weight"), profile, l, cfg.num_hidden_layers, vo_kind);
        if !cfg.is_kv_shared(l) {
            est_total += est_st_trunk(&map, &format!("{pfx}.self_attn.k_proj.weight"), profile, l, cfg.num_hidden_layers, qk_kind);
            est_total += est_st_trunk(&map, &format!("{pfx}.self_attn.v_proj.weight"), profile, l, cfg.num_hidden_layers, vo_kind);
        }
        est_total += est_st_trunk(&map, &format!("{pfx}.mlp.gate_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
        est_total += est_st_trunk(&map, &format!("{pfx}.mlp.up_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
        est_total += est_st_trunk(&map, &format!("{pfx}.mlp.down_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
        if cfg.hidden_size_per_layer_input > 0 {
            est_total += est_st_q4(&map, &format!("{pfx}.per_layer_input_gate.weight"));
            est_total += est_st_q4(&map, &format!("{pfx}.per_layer_projection.weight"));
        }
    }
    if let Some((_, vision_bytes)) = &vision_plan {
        est_total = est_total.saturating_add(*vision_bytes);
    }
    tracker.set_total(est_total);
    tracker.emit("Preparing Gemma 4 archive", 0.02)?;

    let tmp_path = tmp_path_for(out_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());
    let mut writer = AegonWriter::create(&tmp_path, ArchId::Gemma4Text, &cfg_bytes, &tok_bin)
        .map_err(PackError::Io)?;

    if verbose {
        eprintln!("Packing embed_tokens (row-packed Q4_G32)...");
    }
    pack_q4_rowpacked_streaming(
        &mut st,
        &map,
        "model.language_model.embed_tokens.weight",
        "embed",
        verbose,
        &mut writer,
        &mut stats,
        tracker,
    )?;

    if cfg.hidden_size_per_layer_input > 0 {
        if verbose {
            eprintln!("Packing embed_tokens_per_layer (row-packed Q4_G32, mmap'd at runtime)...");
        }
        pack_q4_rowpacked_streaming(
            &mut st,
            &map,
            "model.language_model.embed_tokens_per_layer.weight",
            "ple",
            verbose,
            &mut writer,
            &mut stats,
            tracker,
        )?;
        let b = pack_q4_soa_tensor(
            &mut st,
            &map,
            "model.language_model.per_layer_model_projection.weight",
            "ple_model_proj",
            use_mse_q4,
            &mut writer,
            &mut stats,
        )?;
        tracker.advance(b, "Packing ple_model_proj")?;
        pack_f32_tensor(
            &mut st,
            &map,
            "model.language_model.per_layer_projection_norm.weight",
            "ple_proj_norm",
            &mut writer,
            &mut stats,
        )?;
    }

    pack_f32_tensor(
        &mut st,
        &map,
        "model.language_model.norm.weight",
        "final_norm",
        &mut writer,
        &mut stats,
    )?;

    let st_cols = |name: &str| -> Result<usize, PackError> {
        let info = map
            .get(name)
            .ok_or_else(|| PackError::Format(format!("missing tensor {name}")))?;
        Ok(*info
            .shape
            .get(1)
            .ok_or_else(|| PackError::Format(format!("expected 2D matrix for {name}")))?
            as usize)
    };

    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let dst = format!("l{l}");
        let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
        let (qk_kind, vo_kind) = if cfg.layer_types[l] == LayerType::Full {
            (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
        } else {
            (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
        };

        pack_f32_tensor(&mut st, &map, &format!("{pfx}.input_layernorm.weight"), &format!("{dst}.in_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_attention_layernorm.weight"), &format!("{dst}.post_attn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.pre_feedforward_layernorm.weight"), &format!("{dst}.pre_ffn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_feedforward_layernorm.weight"), &format!("{dst}.post_ffn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.layer_scalar"), &format!("{dst}.scalar"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.q_norm.weight"), &format!("{dst}.q_norm"), &mut writer, &mut stats)?;

        let q_src = format!("{pfx}.self_attn.q_proj.weight");
        let o_src = format!("{pfx}.self_attn.o_proj.weight");
        let k_src = format!("{pfx}.self_attn.k_proj.weight");
        let v_src = format!("{pfx}.self_attn.v_proj.weight");
        let q_cols = st_cols(&q_src)?;
        let o_cols = st_cols(&o_src)?;
        let mut qkv_cols = vec![q_cols];
        if !cfg.is_kv_shared(l) {
            qkv_cols.push(st_cols(&k_src)?);
            qkv_cols.push(st_cols(&v_src)?);
        }
        let qkv_had = profile.trunk_group_had_log2(eff_had, &qkv_cols);
        let o_had = profile.trunk_group_had_log2(eff_had, &[o_cols]);

        let q_q = profile.trunk_quant(l, cfg.num_hidden_layers, qk_kind, q_cols);
        let o_q = profile.trunk_quant(l, cfg.num_hidden_layers, vo_kind, o_cols);
        let b = pack_st_matrix_general(&mut st, &map, &q_src, &format!("{dst}.q"), q_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;
        let b = pack_st_matrix_general(&mut st, &map, &o_src, &format!("{dst}.o"), o_q, o_had, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;

        if !cfg.is_kv_shared(l) {
            pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.k_norm.weight"), &format!("{dst}.k_norm"), &mut writer, &mut stats)?;
            let k_cols = st_cols(&k_src)?;
            let v_cols = st_cols(&v_src)?;
            let k_q = profile.trunk_quant(l, cfg.num_hidden_layers, qk_kind, k_cols);
            let v_q = profile.trunk_quant(l, cfg.num_hidden_layers, vo_kind, v_cols);
            let b = pack_st_matrix_general(&mut st, &map, &k_src, &format!("{dst}.k"), k_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            let b = pack_st_matrix_general(&mut st, &map, &v_src, &format!("{dst}.v"), v_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
        }

        let g_src = format!("{pfx}.mlp.gate_proj.weight");
        let u_src = format!("{pfx}.mlp.up_proj.weight");
        let d_src = format!("{pfx}.mlp.down_proj.weight");
        let g_cols = st_cols(&g_src)?;
        let u_cols = st_cols(&u_src)?;
        let d_cols = st_cols(&d_src)?;
        let gu_had = profile.trunk_group_had_log2(eff_had, &[g_cols, u_cols]);
        let d_had = profile.trunk_group_had_log2(eff_had, &[d_cols]);
        let g_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, g_cols);
        let u_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, u_cols);
        let d_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, d_cols);
        let b = pack_st_matrix_general(&mut st, &map, &g_src, &format!("{dst}.gate"), g_q, gu_had, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;
        let b = pack_st_matrix_general(&mut st, &map, &u_src, &format!("{dst}.up"), u_q, gu_had, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;
        let b = pack_st_matrix_general(&mut st, &map, &d_src, &format!("{dst}.down"), d_q, d_had, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;

        if cfg.hidden_size_per_layer_input > 0 {
            let b = pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.per_layer_input_gate.weight"), &format!("{dst}.ple_gate"), use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            let b = pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.per_layer_projection.weight"), &format!("{dst}.ple_proj"), use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_per_layer_input_norm.weight"), &format!("{dst}.post_ple_norm"), &mut writer, &mut stats)?;
        }

        if verbose && ((l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers) {
            eprintln!(
                "  Packed layer {}/{} ({:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    if let (Some(vw), Some((plan, _))) = (vision, vision_plan.as_ref()) {
        pack_vision_tensors(vw, plan, verbose, &mut writer, &mut stats, tracker)?;
    }

    tracker.emit("Finalizing archive", 0.99)?;
    writer.finish().map_err(PackError::Io)?;
    std::fs::rename(&tmp_path, out_path)
        .map_err(|e| PackError::Io(format!("rename {} -> {}: {e}", tmp_path.display(), out_path.display())))?;
    guard.disarm();

    let output_bytes = std::fs::metadata(out_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();
    tracker.finish();

    if verbose {
        stats.print(profile, use_mse_q4, eff_had);
        eprintln!(
            "DONE: wrote {} ({:.2} GB) in {:.1}s",
            out_path.display(),
            output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            elapsed_secs
        );
    }

    Ok(PackSummary {
        arch: ModelArch::Gemma4,
        profile,
        mse_q4: use_mse_q4,
        had_log2: eff_had,
        stats,
        output_bytes,
        elapsed_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_profile_layer_and_col_policy() {
        let n_layers = 42usize;
        // q4: never Q3
        for l in 0..n_layers {
            assert!(!PackProfile::Q4.want_q3_mlp(l, n_layers));
            assert!(!PackProfile::Q4.want_q3_attn(l, n_layers));
        }
        // q3_m: middle layers 1..40 MLP only, never attn
        for l in 0..n_layers {
            let expected_mid = l >= 1 && l < n_layers - 2;
            assert_eq!(PackProfile::Q3M.want_q3_mlp(l, n_layers), expected_mid);
            assert!(!PackProfile::Q3M.want_q3_attn(l, n_layers));
        }
        // q3_s: middle layers 1..40 both MLP and attn
        for l in 0..n_layers {
            let expected_mid = l >= 1 && l < n_layers - 2;
            assert_eq!(PackProfile::Q3S.want_q3_mlp(l, n_layers), expected_mid);
            assert_eq!(PackProfile::Q3S.want_q3_attn(l, n_layers), expected_mid);
        }
        // Layer 0 and final 2 layers always Q4
        assert!(!PackProfile::Q3S.want_q3_mlp(0, 42));
        assert!(!PackProfile::Q3S.want_q3_mlp(40, 42));
        assert!(!PackProfile::Q3S.want_q3_mlp(41, 42));
        assert!(PackProfile::Q3S.want_q3_mlp(1, 42));
        assert!(PackProfile::Q3S.want_q3_mlp(39, 42));

        // Column alignment eligibility (keeps ple_proj cols=256 in Q4_G32)
        assert!(!PackProfile::eligible_q3_cols(256));
        assert!(!PackProfile::eligible_q3_cols(384));
        assert!(PackProfile::eligible_q3_cols(512));
        assert!(PackProfile::eligible_q3_cols(1536));
        assert!(PackProfile::eligible_q3_cols(2560));
        assert!(PackProfile::eligible_q3_cols(10240));
    }

    #[test]
    fn q2_m_policy_and_trunk_bpw_targets() {
        assert_eq!(PackProfile::from_str("q2_m").unwrap(), PackProfile::Q2M);
        assert_eq!(parse_hadamard_block("64").unwrap(), 6);
        assert_eq!(parse_hadamard_block("128").unwrap(), 7);
        assert!(parse_hadamard_block("32").is_err());

        // Group Hadamard eligibility: only Q2M sets flags, and only when every member is divisible by B
        assert_eq!(PackProfile::Q4.trunk_group_had_log2(6, &[2048, 2048]), 0);
        assert_eq!(PackProfile::Q3M.trunk_group_had_log2(6, &[2048, 2048]), 0);
        assert_eq!(PackProfile::Q3S.trunk_group_had_log2(6, &[2048, 2048]), 0);
        assert_eq!(PackProfile::Q2M.trunk_group_had_log2(6, &[2560, 2560, 2560]), 6);
        assert_eq!(PackProfile::Q2M.trunk_group_had_log2(7, &[2560, 2560, 2560]), 7);
        assert_eq!(PackProfile::Q2M.trunk_group_had_log2(7, &[2560, 192]), 0);
        assert_eq!(PackProfile::Q2M.trunk_group_had_log2(6, &[2560, 192]), 6);

        // Exhaustive decision table for Q2M: each TrunkKind x edge/middle x eligible/ineligible cols
        let n = 40usize;
        let edge_layers = [0usize, n - 2, n - 1];
        let mid_layers = [1usize, 3, 20, n - 3];
        let all_kinds = [
            TrunkKind::FullAttnQk,
            TrunkKind::FullAttnVo,
            TrunkKind::SlidingOrDeltaNet,
            TrunkKind::Mlp,
            TrunkKind::SharedExpert,
        ];
        // Edge layers: Q4_G32 for EVERY trunk kind and column width
        for &l in &edge_layers {
            for &k in &all_kinds {
                for &c in &[16usize, 32, 64, 256, 384, 512, 2048, 4096, 6144] {
                    assert_eq!(
                        PackProfile::Q2M.trunk_quant(l, n, k, c),
                        MatrixQuant::Q4G32,
                        "edge layer l={l} kind={k:?} cols={c} must be Q4G32"
                    );
                }
            }
        }
        // Middle layers:
        for &l in &mid_layers {
            // SharedExpert & FullAttnVo: always Q4_G32 regardless of cols
            for &k in &[TrunkKind::SharedExpert, TrunkKind::FullAttnVo] {
                for &c in &[32usize, 64, 256, 512, 2048, 4096] {
                    assert_eq!(
                        PackProfile::Q2M.trunk_quant(l, n, k, c),
                        MatrixQuant::Q4G32,
                        "middle l={l} kind={k:?} cols={c} must be Q4G32"
                    );
                }
            }
            // FullAttnQk & SlidingOrDeltaNet: Q3_G32 when cols eligible (>=512 && %512==0), else Q4_G32
            for &k in &[TrunkKind::FullAttnQk, TrunkKind::SlidingOrDeltaNet] {
                for &c in &[512usize, 1536, 2048, 4096] {
                    assert_eq!(
                        PackProfile::Q2M.trunk_quant(l, n, k, c),
                        MatrixQuant::Q3G32,
                        "middle l={l} kind={k:?} eligible cols={c} must be Q3G32"
                    );
                }
                for &c in &[32usize, 64, 256, 384, 768] {
                    assert_eq!(
                        PackProfile::Q2M.trunk_quant(l, n, k, c),
                        MatrixQuant::Q4G32,
                        "middle l={l} kind={k:?} ineligible cols={c} must be Q4G32"
                    );
                }
            }
            // Dense Mlp: Q2_G64 when %64==0, Q2_G32 when %32==0, else Q4_G32
            for &c in &[64usize, 256, 512, 2048, 6144] {
                assert_eq!(
                    PackProfile::Q2M.trunk_quant(l, n, TrunkKind::Mlp, c),
                    MatrixQuant::Q2G64,
                    "middle l={l} Mlp cols={c} must be Q2G64"
                );
            }
            for &c in &[32usize, 96, 160] {
                assert_eq!(
                    PackProfile::Q2M.trunk_quant(l, n, TrunkKind::Mlp, c),
                    MatrixQuant::Q2G32,
                    "middle l={l} Mlp cols={c} must be Q2G32"
                );
            }
            assert_eq!(PackProfile::Q2M.trunk_quant(l, n, TrunkKind::Mlp, 16), MatrixQuant::Q4G32);
        }

        // Non-Q2M profiles keep existing behavior across all TrunkKind variants
        for &l in &[0usize, 1, 3, n - 2, n - 1] {
            for &k in &all_kinds {
                assert_eq!(PackProfile::Q4.trunk_quant(l, n, k, 2048), MatrixQuant::Q4G32);
                let exp_q3m = if k == TrunkKind::Mlp && l >= 1 && l + 2 < n {
                    MatrixQuant::Q3G32
                } else {
                    MatrixQuant::Q4G32
                };
                assert_eq!(PackProfile::Q3M.trunk_quant(l, n, k, 2048), exp_q3m);
                let exp_q3s = if k != TrunkKind::SharedExpert && l >= 1 && l + 2 < n {
                    MatrixQuant::Q3G32
                } else {
                    MatrixQuant::Q4G32
                };
                assert_eq!(PackProfile::Q3S.trunk_quant(l, n, k, 2048), exp_q3s);
            }
        }

        // 1. Qwen3.5-2B (24L, hs=2048, inter=6144, full attn every 4th layer)
        let mut st_qwen2b = PackStats::default();
        for l in 0..24usize {
            let is_full = (l + 1) % 4 == 0;
            if is_full {
                for &(r, c, k) in &[
                    (4096, 2048, TrunkKind::FullAttnQk),
                    (512, 2048, TrunkKind::FullAttnQk),
                    (512, 2048, TrunkKind::FullAttnVo),
                    (2048, 2048, TrunkKind::FullAttnVo),
                ] {
                    let q = PackProfile::Q2M.trunk_quant(l, 24, k, c);
                    st_qwen2b.record_trunk(r, c, quant_total_bytes(q, r, c));
                }
            } else {
                for &(r, c) in &[(6144, 2048), (2048, 2048), (2048, 2048)] {
                    let q = PackProfile::Q2M.trunk_quant(l, 24, TrunkKind::SlidingOrDeltaNet, c);
                    st_qwen2b.record_trunk(r, c, quant_total_bytes(q, r, c));
                }
            }
            for &(r, c) in &[(6144, 2048), (6144, 2048), (2048, 6144)] {
                let q = PackProfile::Q2M.trunk_quant(l, 24, TrunkKind::Mlp, c);
                st_qwen2b.record_trunk(r, c, quant_total_bytes(q, r, c));
            }
        }
        let bpw_qwen2b = st_qwen2b.trunk_bpw();
        assert!(
            (2.75..=3.05).contains(&bpw_qwen2b),
            "Qwen3.5-2B trunk bpw={bpw_qwen2b:.3} outside 2.75..=3.05"
        );

        // 2. Gemma4-E4B (42L, hs=2560, inter=10240, full attn every 6th layer, 18 shared KV layers)
        let mut st_gemma = PackStats::default();
        for l in 0..42usize {
            let is_full = (l + 1) % 6 == 0;
            let shared = l >= 24;
            let (qk_kind, vo_kind) = if is_full {
                (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
            } else {
                (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
            };
            let (q_dim, kv_dim) = if is_full { (4096, 1024) } else { (2048, 512) };
            for &(r, c, k) in &[(q_dim, 2560, qk_kind), (2560, q_dim, vo_kind)] {
                let q = PackProfile::Q2M.trunk_quant(l, 42, k, c);
                st_gemma.record_trunk(r, c, quant_total_bytes(q, r, c));
            }
            if !shared {
                for &(r, c, k) in &[(kv_dim, 2560, qk_kind), (kv_dim, 2560, vo_kind)] {
                    let q = PackProfile::Q2M.trunk_quant(l, 42, k, c);
                    st_gemma.record_trunk(r, c, quant_total_bytes(q, r, c));
                }
            }
            for &(r, c) in &[(10240, 2560), (10240, 2560), (2560, 10240)] {
                let q = PackProfile::Q2M.trunk_quant(l, 42, TrunkKind::Mlp, c);
                st_gemma.record_trunk(r, c, quant_total_bytes(q, r, c));
            }
        }
        let bpw_gemma = st_gemma.trunk_bpw();
        assert!(
            (2.50..=2.80).contains(&bpw_gemma),
            "Gemma4-E4B trunk bpw={bpw_gemma:.3} outside 2.50..=2.80"
        );
    }

    // Minimal zero-dependency GGUF v3 builder for unit testing all 3 packer architectures.
    struct TestGgufBuilder {
        kvs: Vec<(String, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }

    impl TestGgufBuilder {
        fn new() -> Self {
            Self {
                kvs: Vec::new(),
                tensors: Vec::new(),
            }
        }

        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        fn kv_str(&mut self, k: &str, v: &str) {
            let mut b = Vec::new();
            b.extend_from_slice(&8u32.to_le_bytes());
            Self::push_str(&mut b, v);
            self.kvs.push((k.to_string(), b));
        }

        fn kv_u32(&mut self, k: &str, v: u32) {
            let mut b = Vec::new();
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            self.kvs.push((k.to_string(), b));
        }

        fn kv_f32(&mut self, k: &str, v: f32) {
            let mut b = Vec::new();
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            self.kvs.push((k.to_string(), b));
        }

        fn kv_str_array(&mut self, k: &str, vals: &[&str]) {
            let mut b = Vec::new();
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                Self::push_str(&mut b, v);
            }
            self.kvs.push((k.to_string(), b));
        }

        fn kv_bool_array(&mut self, k: &str, vals: &[bool]) {
            let mut b = Vec::new();
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&7u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.push(if v { 1 } else { 0 });
            }
            self.kvs.push((k.to_string(), b));
        }

        fn kv_u32_array(&mut self, k: &str, vals: &[u32]) {
            let mut b = Vec::new();
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            self.kvs.push((k.to_string(), b));
        }

        fn add_f32_tensor(&mut self, name: &str, dims: &[u64], seed: u32) {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = (((i as u32).wrapping_add(seed) as f32) * 0.13).sin() * 0.5;
                data.extend_from_slice(&v.to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), 0u32, data));
        }

        fn add_f32_tensor_vals(&mut self, name: &str, dims: &[u64], vals: &[f32]) {
            let mut data = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), 0u32, data));
        }

        fn add_f16_tensor(&mut self, name: &str, dims: &[u64], seed: u32) {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i as u32).wrapping_add(seed) as f32) * 0.17).cos() * 0.5;
                data.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), 1u32, data));
        }

        fn write_to(&self, path: &Path) {
            use std::io::Write;
            let align = 32usize;
            let mut hdr = Vec::new();
            hdr.extend_from_slice(b"GGUF");
            hdr.extend_from_slice(&3u32.to_le_bytes());
            hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            hdr.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            for (k, v) in &self.kvs {
                Self::push_str(&mut hdr, k);
                hdr.extend_from_slice(v);
            }
            let mut rel_off = 0usize;
            let mut rel_offs = Vec::with_capacity(self.tensors.len());
            for (_, _, _, data) in &self.tensors {
                rel_off = (rel_off + align - 1) & !(align - 1);
                rel_offs.push(rel_off as u64);
                rel_off += data.len();
            }
            for ((name, dims, gtype, _), &off) in self.tensors.iter().zip(rel_offs.iter()) {
                Self::push_str(&mut hdr, name);
                hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    hdr.extend_from_slice(&d.to_le_bytes());
                }
                hdr.extend_from_slice(&gtype.to_le_bytes());
                hdr.extend_from_slice(&off.to_le_bytes());
            }
            let pad = ((hdr.len() + align - 1) & !(align - 1)) - hdr.len();
            hdr.resize(hdr.len() + pad, 0);

            let mut f = File::create(path).unwrap();
            f.write_all(&hdr).unwrap();
            let mut cur = 0usize;
            for ((_, _, _, data), &off) in self.tensors.iter().zip(rel_offs.iter()) {
                let target = off as usize;
                if target > cur {
                    f.write_all(&vec![0u8; target - cur]).unwrap();
                    cur = target;
                }
                f.write_all(data).unwrap();
                cur += data.len();
            }
            f.flush().unwrap();
        }
    }

    fn test_tmp_file(tag: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!("aegon_pack_test_{}_{}_{}", std::process::id(), id, tag))
    }

    fn build_tiny_gemma4_gguf(path: &Path) {
        let mut b = TestGgufBuilder::new();
        b.kv_str("general.architecture", "gemma4");
        b.kv_u32("gemma4.block_count", 4);
        b.kv_u32("gemma4.embedding_length", 512);
        b.kv_u32("gemma4.feed_forward_length", 512);
        b.kv_u32("gemma4.attention.head_count", 2);
        b.kv_u32("gemma4.attention.head_count_kv", 1);
        b.kv_u32("gemma4.attention.key_length", 256);
        b.kv_u32("gemma4.attention.key_length_swa", 256);
        b.kv_u32("gemma4.attention.sliding_window", 64);
        b.kv_u32("gemma4.attention.shared_kv_layers", 1);
        b.kv_u32("gemma4.embedding_length_per_layer_input", 256);
        b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<eos>", "<bos>", "hello", "world", "!", "a", "b"]);
        b.kv_u32("tokenizer.ggml.bos_token_id", 2);
        b.kv_u32("tokenizer.ggml.eos_token_id", 1);

        // dims are [cols, rows] in GGUF order
        b.add_f32_tensor("token_embd.weight", &[512, 8], 1);
        b.add_f32_tensor("per_layer_token_embd.weight", &[1024, 8], 2);
        b.add_f32_tensor("per_layer_model_proj.weight", &[512, 1024], 3);
        b.add_f32_tensor("per_layer_proj_norm.weight", &[256], 4);
        b.add_f32_tensor("output_norm.weight", &[512], 5);
        for l in 0..4u32 {
            let s = 100 + l * 20;
            b.add_f32_tensor(&format!("blk.{l}.attn_norm.weight"), &[512], s);
            b.add_f32_tensor(&format!("blk.{l}.post_attention_norm.weight"), &[512], s + 1);
            b.add_f32_tensor(&format!("blk.{l}.ffn_norm.weight"), &[512], s + 2);
            b.add_f32_tensor(&format!("blk.{l}.post_ffw_norm.weight"), &[512], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.layer_output_scale.weight"), &[1], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[256], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 7);
            if l < 3 {
                b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[256], s + 8);
                b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[512, 256], s + 9);
                b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[512, 256], s + 10);
            }
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate.weight"), &[512, 512], s + 11);
            b.add_f32_tensor(&format!("blk.{l}.ffn_up.weight"), &[512, 512], s + 12);
            b.add_f32_tensor(&format!("blk.{l}.ffn_down.weight"), &[512, 512], s + 13);
            b.add_f32_tensor(&format!("blk.{l}.inp_gate.weight"), &[512, 256], s + 14);
            b.add_f32_tensor(&format!("blk.{l}.proj.weight"), &[256, 512], s + 15);
            b.add_f32_tensor(&format!("blk.{l}.post_norm.weight"), &[512], s + 16);
        }
        b.write_to(path);
    }

    fn build_tiny_qwen35_gguf(path: &Path) {
        let mut b = TestGgufBuilder::new();
        b.kv_str("general.architecture", "qwen35");
        b.kv_u32("qwen35.block_count", 4);
        b.kv_u32("qwen35.embedding_length", 512);
        b.kv_u32("qwen35.feed_forward_length", 512);
        b.kv_u32("qwen35.full_attention_interval", 4);
        b.kv_u32("qwen35.attention.head_count", 2);
        b.kv_u32("qwen35.attention.head_count_kv", 1);
        b.kv_u32("qwen35.attention.key_length", 256);
        b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "hi", "there"]);
        b.kv_u32("tokenizer.ggml.eos_token_id", 1);

        b.add_f32_tensor("token_embd.weight", &[512, 4], 1);
        b.add_f32_tensor("output.weight", &[512, 4], 2);
        b.add_f32_tensor("output_norm.weight", &[512], 3);
        for l in 0..4u32 {
            let s = 200 + l * 20;
            b.add_f32_tensor(&format!("blk.{l}.attn_norm.weight"), &[512], s);
            b.add_f32_tensor(&format!("blk.{l}.post_attention_norm.weight"), &[512], s + 1);
            if l == 3 {
                b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 2);
                b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[512, 256], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[512, 256], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[256], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[256], s + 7);
            } else {
                b.add_f32_tensor(&format!("blk.{l}.attn_qkv.weight"), &[512, 512], s + 2);
                b.add_f32_tensor(&format!("blk.{l}.attn_gate.weight"), &[512, 512], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[512, 512], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.ssm_alpha.weight"), &[64], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.ssm_beta.weight"), &[64], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[64], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[16], s + 8);
                b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[16], s + 9);
                b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[128], s + 10);
            }
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate.weight"), &[512, 512], s + 11);
            b.add_f32_tensor(&format!("blk.{l}.ffn_up.weight"), &[512, 512], s + 12);
            b.add_f32_tensor(&format!("blk.{l}.ffn_down.weight"), &[512, 512], s + 13);
        }
        b.write_to(path);
    }

    fn build_tiny_qwen4_moe_gguf(path: &Path) {
        let mut b = TestGgufBuilder::new();
        b.kv_str("general.architecture", "qwen4exp");
        b.kv_u32("qwen4exp.block_count", 2);
        b.kv_u32("qwen4exp.embedding_length", 64);
        b.kv_bool_array("qwen4exp.attention.recurrent_layers", &[true, false]);
        b.kv_u32("qwen4exp.expert_count", 10);
        b.kv_u32("qwen4exp.expert_used_count", 2);
        b.kv_u32("qwen4exp.expert_feed_forward_length", 64);
        b.kv_u32("qwen4exp.expert_shared_feed_forward_length", 64);
        b.kv_u32_array("qwen4exp.ple.layers", &[0]);
        b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "moe", "test"]);
        b.kv_u32("tokenizer.ggml.eos_token_id", 1);

        b.add_f32_tensor("token_embd.weight", &[64, 4], 1);
        b.add_f32_tensor("output.weight", &[64, 4], 2);
        b.add_f32_tensor("output_hc_norm.weight", &[64], 3);
        b.add_f32_tensor("output_hc_down.weight", &[64, 64], 4);
        b.add_f32_tensor("output_hc_up.weight", &[64, 64], 5);
        b.add_f32_tensor("per_layer_token_embd.weight", &[64, 4], 6);
        for l in 0..2u32 {
            let s = 300 + l * 30;
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_norm.weight"), &[64], s);
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_down_inject.weight"), &[64, 64], s + 1);
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_up.weight"), &[64, 64], s + 2);
            if l == 0 {
                b.add_f32_tensor(&format!("blk.{l}.attn_qkv_gate.weight"), &[64, 64], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.ssm_beta_alpha.weight"), &[32], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[64, 64], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[32], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[8], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[8], s + 8);
                b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[32], s + 9);
            } else {
                b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[64, 64], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[64, 64], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[64, 64], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[64, 64], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[32], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[32], s + 8);
            }
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_norm.weight"), &[64], s + 10);
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_down_inject.weight"), &[64, 64], s + 11);
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_up.weight"), &[64, 64], s + 12);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[64], s + 13);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[64], s + 14);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[64, 64], s + 15);
            b.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[64, 64], s + 16);
            b.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[64, 64], s + 17);
            if l == 0 {
                b.add_f32_tensor(&format!("blk.{l}.ple_key.weight"), &[64, 64], s + 18);
                b.add_f32_tensor(&format!("blk.{l}.ple_value.weight"), &[64, 64], s + 19);
                b.add_f32_tensor(&format!("blk.{l}.ple_norm_key.weight"), &[64], s + 20);
                b.add_f32_tensor(&format!("blk.{l}.ple_norm_query.weight"), &[64], s + 21);
                b.add_f32_tensor(&format!("blk.{l}.ple_norm_conv.weight"), &[64], s + 22);
                b.add_f32_tensor(&format!("blk.{l}.ple_conv1d.weight"), &[32], s + 23);
            }
            // 3D expert tensors [cols, rows, num_experts]
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[64, 64, 10], s + 24);
            b.add_f32_tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[64, 64, 10], s + 25);
            b.add_f32_tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[64, 64, 10], s + 26);
        }
        b.write_to(path);
    }

    fn assert_progress_monotonic_to_one(events: &[PackProgress]) {
        assert!(events.len() >= 4, "expected >=4 progress events, got {}", events.len());
        assert_eq!(events.first().unwrap().fraction, 0.0);
        assert_eq!(events.last().unwrap().fraction, 1.0);
        for w in events.windows(2) {
            assert!(
                w[1].fraction >= w[0].fraction,
                "progress not monotonic: {} -> {}",
                w[0].fraction,
                w[1].fraction
            );
            assert!(w[1].fraction >= 0.0 && w[1].fraction <= 1.0);
        }
        assert!(events.iter().all(|e| !e.stage.is_empty()));
    }

    #[test]
    fn pack_file_gemma4_profiles_progress_and_roundtrip() {
        let gguf = test_tmp_file("gemma4.gguf");
        build_tiny_gemma4_gguf(&gguf);

        for profile in [PackProfile::Q4, PackProfile::Q3M, PackProfile::Q3S, PackProfile::Q2M] {
            let out = test_tmp_file(&format!("gemma4_{}.aegon", profile.as_str()));
            let mut events = Vec::new();
            let summary = pack_file(&gguf, &out, &PackOptions::new(profile), &mut |p| {
                events.push(p);
                true
            })
            .unwrap();

            assert_eq!(summary.arch, ModelArch::Gemma4);
            assert_eq!(summary.profile, profile);
            assert_eq!(summary.had_log2, if profile == PackProfile::Q2M { 6 } else { 0 });
            assert!(summary.output_bytes > 4096);
            assert!(!tmp_path_for(&out).exists(), ".tmp file must be cleaned up");
            assert_progress_monotonic_to_one(&events);

            let ws = WeightSource::open(&out).unwrap();
            assert_eq!(ws.arch(), ModelArch::Gemma4);
            if profile == PackProfile::Q2M {
                // Edge layers (0, 2, 3) -> rotated Q4_G32
                for t in ["l0.gate", "l0.q", "l2.gate", "l3.gate", "l3.q", "l3.o"] {
                    assert!(!ws.is_q3_g32(t) && !ws.is_q2_g64(t) && !ws.is_q2_g32(t), "{t} must be Q4_G32");
                    assert_eq!(ws.hadamard_log2(t), 6, "{t} must be rotated");
                }
                // Middle sliding layer 1: MLP -> rotated Q2_G64, sliding attn -> rotated Q3_G32
                assert!(ws.is_q2_g64("l1.gate"));
                assert!(ws.is_q3_g32("l1.q"));
                assert!(ws.is_q3_g32("l1.k"));
                assert!(ws.is_q3_g32("l1.v"));
                assert!(ws.is_q3_g32("l1.o"));
                assert_eq!(ws.hadamard_log2("l1.gate"), 6);
                assert_eq!(ws.hadamard_log2("l1.q"), 6);
                // PLE never rotated, stays Q4
                assert!(!ws.is_q3_g32("l1.ple_proj"));
                assert!(!ws.is_q2_g64("l1.ple_proj"));
                assert_eq!(ws.hadamard_log2("l1.ple_proj"), 0);
                assert!(summary.stats.q2_g64_tensors > 0);
                assert!(summary.stats.q3_tensors > 0);
                assert!(summary.stats.rotated_tensors > 0);
            } else {
                assert!(!ws.is_q3_g32("l0.gate"));
                assert!(!ws.is_q3_g32("l2.gate"));
                assert!(!ws.is_q3_g32("l3.gate"));
                assert_eq!(ws.is_q3_g32("l1.gate"), matches!(profile, PackProfile::Q3M | PackProfile::Q3S));
                assert_eq!(ws.is_q3_g32("l1.q"), matches!(profile, PackProfile::Q3S));
                assert_eq!(ws.hadamard_log2("l1.gate"), 0);
                // ple_proj has cols=256 so always Q4 even in Q3S
                assert!(!ws.is_q3_g32("l1.ple_proj"));
            }

            let _ = std::fs::remove_file(&out);
        }
        let _ = std::fs::remove_file(&gguf);
    }

    #[test]
    fn pack_file_qwen35_profiles_progress_and_roundtrip() {
        let gguf = test_tmp_file("qwen35.gguf");
        build_tiny_qwen35_gguf(&gguf);

        for profile in [PackProfile::Q4, PackProfile::Q3M, PackProfile::Q3S, PackProfile::Q2M] {
            let out = test_tmp_file(&format!("qwen35_{}.aegon", profile.as_str()));
            let mut events = Vec::new();
            let summary = pack_file(&gguf, &out, &PackOptions::new(profile), &mut |p| {
                events.push(p);
                true
            })
            .unwrap();

            assert_eq!(summary.arch, ModelArch::Qwen35);
            assert!(!tmp_path_for(&out).exists());
            assert_progress_monotonic_to_one(&events);

            let ws = WeightSource::open(&out).unwrap();
            assert_eq!(ws.arch(), ModelArch::Qwen35);
            if profile == PackProfile::Q2M {
                // Middle DeltaNet layer 1: MLP -> Q2_G64, DeltaNet projections -> Q3_G32
                assert!(ws.is_q2_g64("blk.1.ffn_gate.weight"));
                assert!(ws.is_q3_g32("blk.1.attn_qkv.weight"));
                assert!(ws.is_q3_g32("blk.1.attn_gate.weight"));
                assert!(ws.is_q3_g32("blk.1.ssm_out.weight"));
                assert_eq!(ws.hadamard_log2("blk.1.ffn_gate.weight"), 6);
                assert_eq!(ws.hadamard_log2("blk.1.attn_qkv.weight"), 6);
                // Edge layer 3 (last 2): Q4_G32 (rotated)
                for t in [
                    "blk.0.ffn_gate.weight",
                    "blk.2.ffn_gate.weight",
                    "blk.3.attn_q.weight",
                    "blk.3.attn_v.weight",
                    "blk.3.attn_output.weight",
                ] {
                    assert!(!ws.is_q3_g32(t) && !ws.is_q2_g64(t) && !ws.is_q2_g32(t), "{t} must be Q4_G32");
                    assert_eq!(ws.hadamard_log2(t), 6, "{t} must be rotated");
                }
            } else {
                assert_eq!(
                    ws.is_q3_g32("blk.1.ffn_gate.weight"),
                    matches!(profile, PackProfile::Q3M | PackProfile::Q3S)
                );
                assert_eq!(
                    ws.is_q3_g32("blk.1.attn_qkv.weight"),
                    matches!(profile, PackProfile::Q3S)
                );
                assert_eq!(ws.hadamard_log2("blk.1.ffn_gate.weight"), 0);
            }
            let _ = std::fs::remove_file(&out);
        }
        let _ = std::fs::remove_file(&gguf);
    }

    #[test]
    fn pack_file_qwen4_moe_q2g32_progress_and_roundtrip() {
        let gguf = test_tmp_file("qwen4_moe.gguf");
        build_tiny_qwen4_moe_gguf(&gguf);

        for profile in [PackProfile::Q4, PackProfile::Q2M] {
            let out = test_tmp_file(&format!("qwen4_moe_{}.aegon", profile.as_str()));
            let mut events = Vec::new();
            let summary = pack_file(&gguf, &out, &PackOptions::new(profile), &mut |p| {
                events.push(p);
                true
            })
            .unwrap();

            assert_eq!(summary.arch, ModelArch::Qwen4Moe);
            assert_eq!(summary.stats.q2_g32_tensors, 2);
            assert!(summary.stats.q2_g32_bytes > 0);
            assert!(!tmp_path_for(&out).exists());
            assert_progress_monotonic_to_one(&events);

            let ws = WeightSource::open(&out).unwrap();
            assert_eq!(ws.arch(), ModelArch::Qwen4Moe);
            let exp_had = if profile == PackProfile::Q2M { 6 } else { 0 };
            for l in 0..2 {
                assert_eq!(ws.hadamard_log2(&format!("blk.{l}.exps_q2g32")), exp_had);
                for eid in 0..10 {
                    let slice = ws.aegon_q2g32_expert(l, eid).unwrap();
                    assert!(!slice.is_empty());
                }
            }

            let _ = std::fs::remove_file(&out);
        }
        let _ = std::fs::remove_file(&gguf);
    }

    #[test]
    fn pack_file_qwen4_moe_q2m_stage1_allocation() {
        // 6-layer Qwen4 MoE with cols=512 (Q3-eligible):
        //   edge layers: 0 (DeltaNet), 4 (DeltaNet), 5 (FullAttn) -> all Q4_G32
        //   middle DeltaNet: 1, 2 -> attn_qkv_gate & ssm_out Q3_G32; shexp Q4_G32
        //   middle FullAttn: 3    -> attn_q & attn_k Q3_G32; attn_v & attn_output Q4_G32; shexp Q4_G32
        let gguf = test_tmp_file("qwen4_moe_6l.gguf");
        let mut b = TestGgufBuilder::new();
        let n_layers = 6usize;
        let rec = [true, true, true, false, true, false];
        b.kv_str("general.architecture", "qwen4exp");
        b.kv_u32("qwen4exp.block_count", n_layers as u32);
        b.kv_u32("qwen4exp.embedding_length", 512);
        b.kv_bool_array("qwen4exp.attention.recurrent_layers", &rec);
        b.kv_u32("qwen4exp.expert_count", 2);
        b.kv_u32("qwen4exp.expert_used_count", 1);
        b.kv_u32("qwen4exp.expert_feed_forward_length", 512);
        b.kv_u32("qwen4exp.expert_shared_feed_forward_length", 512);
        b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "moe", "test"]);
        b.kv_u32("tokenizer.ggml.eos_token_id", 1);

        b.add_f32_tensor("token_embd.weight", &[512, 4], 1);
        b.add_f32_tensor("output.weight", &[512, 4], 2);
        b.add_f32_tensor("output_hc_norm.weight", &[512], 3);
        b.add_f32_tensor("output_hc_down.weight", &[512, 64], 4);
        b.add_f32_tensor("output_hc_up.weight", &[64, 512], 5);
        for l in 0..n_layers {
            let s = 500 + (l as u32) * 30;
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_norm.weight"), &[512], s);
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_down_inject.weight"), &[512, 64], s + 1);
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_up.weight"), &[64, 512], s + 2);
            if rec[l] {
                b.add_f32_tensor(&format!("blk.{l}.attn_qkv_gate.weight"), &[512, 512], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.ssm_beta_alpha.weight"), &[32], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[512, 512], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[32], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[8], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[8], s + 8);
                b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[32], s + 9);
            } else {
                b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[512, 512], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[512, 512], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[32], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[32], s + 8);
            }
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_norm.weight"), &[512], s + 10);
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_down_inject.weight"), &[512, 64], s + 11);
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_up.weight"), &[64, 512], s + 12);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[512], s + 13);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[512], s + 14);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[512, 512], s + 15);
            b.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[512, 512], s + 16);
            b.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[512, 512], s + 17);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[512, 512, 2], s + 24);
            b.add_f32_tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[512, 512, 2], s + 25);
            b.add_f32_tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[512, 512, 2], s + 26);
        }
        b.write_to(&gguf);

        let out = test_tmp_file("qwen4_moe_6l_q2m.aegon");
        let summary = pack_file(&gguf, &out, &PackOptions::new(PackProfile::Q2M), &mut |_| true).unwrap();
        assert_eq!(summary.arch, ModelArch::Qwen4Moe);
        assert_eq!(summary.stats.q2_g64_tensors, 0, "no trunk tensor should be Q2_G64 in Qwen4 MoE");

        let ws = WeightSource::open(&out).unwrap();
        let assert_q4_rot = |name: &str| {
            assert!(!ws.is_q3_g32(name) && !ws.is_q2_g32(name) && !ws.is_q2_g64(name), "{name} must be Q4_G32");
            assert_eq!(ws.hadamard_log2(name), 6, "{name} must have had_log2=6");
        };
        let assert_q3_rot = |name: &str| {
            assert!(ws.is_q3_g32(name), "{name} must be Q3_G32");
            assert_eq!(ws.hadamard_log2(name), 6, "{name} must have had_log2=6");
        };

        // Non-trunk stays unrotated Q4_G32
        assert_eq!(ws.hadamard_log2("token_embd.weight"), 0);
        assert_eq!(ws.hadamard_log2("output.weight"), 0);
        assert!(!ws.is_q3_g32("output.weight"));

        for l in 0..n_layers {
            let p = format!("blk.{l}");
            // Shared expert: Q4_G32 (rotated) in EVERY layer
            assert_q4_rot(&format!("{p}.ffn_gate_shexp.weight"));
            assert_q4_rot(&format!("{p}.ffn_up_shexp.weight"));
            assert_q4_rot(&format!("{p}.ffn_down_shexp.weight"));
            // Routed experts: rotated Q2_G32
            assert_eq!(ws.hadamard_log2(&format!("{p}.exps_q2g32")), 6);

            let is_edge = l == 0 || l + 2 >= n_layers;
            if rec[l] {
                if is_edge {
                    assert_q4_rot(&format!("{p}.attn_qkv_gate.weight"));
                    assert_q4_rot(&format!("{p}.ssm_out.weight"));
                } else {
                    assert_q3_rot(&format!("{p}.attn_qkv_gate.weight"));
                    assert_q3_rot(&format!("{p}.ssm_out.weight"));
                }
            } else if is_edge {
                assert_q4_rot(&format!("{p}.attn_q.weight"));
                assert_q4_rot(&format!("{p}.attn_k.weight"));
                assert_q4_rot(&format!("{p}.attn_v.weight"));
                assert_q4_rot(&format!("{p}.attn_output.weight"));
            } else {
                // Middle full-attention: Q/K = Q3_G32, V/O = Q4_G32, all sharing qkv_had=6
                assert_q3_rot(&format!("{p}.attn_q.weight"));
                assert_q3_rot(&format!("{p}.attn_k.weight"));
                assert_q4_rot(&format!("{p}.attn_v.weight"));
                assert_q4_rot(&format!("{p}.attn_output.weight"));
            }
        }

        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&gguf);
    }

    #[test]
    fn pack_file_cancel_deletes_partial_output() {
        let gguf = test_tmp_file("gemma4_cancel.gguf");
        build_tiny_gemma4_gguf(&gguf);
        let out = test_tmp_file("gemma4_cancel.aegon");
        let tmp = tmp_path_for(&out);

        // Cancel mid-way once fraction > 0.25 (after tmp file has been created and written to)
        let mut last_frac = 0.0f32;
        let err = pack_file(&gguf, &out, &PackOptions::new(PackProfile::Q3M), &mut |p| {
            last_frac = p.fraction;
            p.fraction <= 0.25
        })
        .unwrap_err();

        assert_eq!(err, PackError::Cancelled);
        assert!(last_frac > 0.25 && last_frac < 1.0, "expected mid-pack cancel, got {last_frac}");
        assert!(!out.exists(), "cancelled pack must not create output file");
        assert!(!tmp.exists(), "cancelled pack must delete partial .tmp file");

        // Cancel immediately at 0.0 when an existing output file is present: must leave existing intact
        std::fs::write(&out, b"existing-sentinel").unwrap();
        let err2 = pack_file(&gguf, &out, &PackOptions::new(PackProfile::Q4), &mut |_| false)
            .unwrap_err();
        assert_eq!(err2, PackError::Cancelled);
        assert_eq!(std::fs::read(&out).unwrap(), b"existing-sentinel");
        assert!(!tmp.exists());

        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&gguf);
    }

    fn build_tiny_vision_gguf(
        path: &Path,
        projector: &str,
        out_dim: u32,
        pos_overflow: bool,
        include_audio: bool,
    ) {
        let mut b = TestGgufBuilder::new();
        b.kv_str("general.architecture", "clip");
        if projector == "gemma4v" {
            b.kv_str("clip.vision.projector_type", projector);
        } else {
            b.kv_str("clip.projector_type", projector);
        }
        b.kv_u32("clip.vision.embedding_length", 64);
        b.kv_u32("clip.vision.feed_forward_length", 128);
        b.kv_u32("clip.vision.block_count", 2);
        b.kv_u32("clip.vision.attention.head_count", 4);
        b.kv_u32("clip.vision.patch_size", 16);
        b.kv_u32("clip.vision.projection_dim", out_dim);
        b.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6);

        if include_audio {
            b.add_f32_tensor("a.blk.0.ln1.weight", &[64], 1);
            b.add_f16_tensor("mm.a.input_projection.weight", &[64, out_dim as u64], 2);
        }
        b.add_f16_tensor("mm.input_projection.weight", &[64, out_dim as u64], 10);
        b.add_f32_tensor("v.blk.0.ln1.weight", &[64], 11);
        b.add_f16_tensor("v.blk.0.attn_q.weight", &[64, 64], 12);
        b.add_f16_tensor("v.patch_embd.weight", &[16, 16, 3, 64], 13);
        let pos_dims: &[u64] = if projector == "gemma4v" { &[64, 8, 2] } else { &[64, 16] };
        if pos_overflow {
            let n: usize = pos_dims.iter().map(|&d| d as usize).product();
            let mut vals = vec![1.0f32; n];
            vals[0] = 100_000.0; // overflows f16 max (65504)
            b.add_f32_tensor_vals("v.position_embd.weight", pos_dims, &vals);
        } else {
            b.add_f32_tensor("v.position_embd.weight", pos_dims, 14);
        }
        b.write_to(path);
    }

    #[test]
    fn pack_file_with_vision_roundtrip_gemma4_and_qwen35() {
        let gemma_txt = test_tmp_file("vis_rt_gemma_txt.gguf");
        let gemma_vis = test_tmp_file("vis_rt_gemma_vis.gguf");
        let gemma_vis_ovf = test_tmp_file("vis_rt_gemma_vis_ovf.gguf");
        let gemma_out = test_tmp_file("vis_rt_gemma.aegon");
        let gemma_out_ovf = test_tmp_file("vis_rt_gemma_ovf.aegon");
        let gemma_out_txt = test_tmp_file("vis_rt_gemma_txt.aegon");

        build_tiny_gemma4_gguf(&gemma_txt);
        build_tiny_vision_gguf(&gemma_vis, "gemma4v", 512, false, true);
        build_tiny_vision_gguf(&gemma_vis_ovf, "gemma4v", 512, true, false);

        // Text-only pack has no vision block.
        pack_file(&gemma_txt, &gemma_out_txt, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
        let ws_txt = WeightSource::open(&gemma_out_txt).unwrap();
        assert!(VisionWeights::from_model(&ws_txt).unwrap().is_none());

        // Gemma 4 + Gemma vision round-trip (position_embd downcast to F16, audio excluded).
        let mut events = Vec::new();
        let summary = pack_file_with_vision(
            &gemma_txt,
            Some(&gemma_vis),
            &gemma_out,
            &PackOptions::new(PackProfile::Q4),
            &mut |p| {
                events.push(p);
                true
            },
        )
        .unwrap();
        assert_progress_monotonic_to_one(&events);
        assert!(events.iter().any(|e| e.stage.starts_with("Packing vision")));
        assert!(summary.stats.f16_tensors >= 4);

        let src_vw = VisionWeights::open_gguf(&gemma_vis).unwrap();
        let ws = WeightSource::open(&gemma_out).unwrap();
        let _ = ws.load_gemma4_config().unwrap();
        let packed_vw = VisionWeights::from_model(&ws).unwrap().expect("embedded vision");
        assert_eq!(packed_vw.cfg, src_vw.cfg);
        assert_eq!(packed_vw.tensor_names(), src_vw.tensor_names());
        assert!(!packed_vw.has_tensor("a.blk.0.ln1.weight"));
        assert!(!packed_vw.has_tensor("mm.a.input_projection.weight"));
        for name in src_vw.tensor_names() {
            assert_eq!(packed_vw.dims(&name).unwrap(), src_vw.dims(&name).unwrap(), "{name}");
            if name == "v.position_embd.weight" {
                let (_, is_f16) = packed_vw.raw(&name).unwrap();
                assert!(is_f16, "position_embd should downcast to F16");
                let src_vals = src_vw.tensor_f32(&name).unwrap();
                let dst_vals = packed_vw.tensor_f32(&name).unwrap();
                assert_eq!(src_vals.len(), dst_vals.len());
                let max_abs = src_vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let max_err = src_vals
                    .iter()
                    .zip(dst_vals.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err < 1e-3 * max_abs);
            } else {
                assert_eq!(packed_vw.raw(&name).unwrap(), src_vw.raw(&name).unwrap(), "{name}");
            }
        }

        // Overflowing v.position_embd.weight stays F32 byte-for-byte.
        pack_file_with_vision(
            &gemma_txt,
            Some(&gemma_vis_ovf),
            &gemma_out_ovf,
            &PackOptions::new(PackProfile::Q4),
            &mut |_| true,
        )
        .unwrap();
        let src_ovf = VisionWeights::open_gguf(&gemma_vis_ovf).unwrap();
        let ws_ovf = WeightSource::open(&gemma_out_ovf).unwrap();
        let packed_ovf = VisionWeights::from_model(&ws_ovf).unwrap().unwrap();
        let (bytes, is_f16) = packed_ovf.raw("v.position_embd.weight").unwrap();
        assert!(!is_f16, "overflowing position_embd must remain F32");
        assert_eq!(bytes, src_ovf.raw("v.position_embd.weight").unwrap().0);

        // Qwen3.5 + Qwen vision round-trip.
        let qwen_txt = test_tmp_file("vis_rt_qwen_txt.gguf");
        let qwen_vis = test_tmp_file("vis_rt_qwen_vis.gguf");
        let qwen_out = test_tmp_file("vis_rt_qwen.aegon");
        build_tiny_qwen35_gguf(&qwen_txt);
        build_tiny_vision_gguf(&qwen_vis, "qwen3vl_merger", 512, false, false);

        let mut q_events = Vec::new();
        pack_file_with_vision(
            &qwen_txt,
            Some(&qwen_vis),
            &qwen_out,
            &PackOptions::new(PackProfile::Q4),
            &mut |p| {
                q_events.push(p);
                true
            },
        )
        .unwrap();
        assert_progress_monotonic_to_one(&q_events);

        let src_qvw = VisionWeights::open_gguf(&qwen_vis).unwrap();
        let qws = WeightSource::open(&qwen_out).unwrap();
        let _ = qws.load_qwen35_config().unwrap();
        let packed_qvw = VisionWeights::from_model(&qws).unwrap().expect("embedded qwen vision");
        assert_eq!(packed_qvw.cfg, src_qvw.cfg);
        assert_eq!(packed_qvw.tensor_names(), src_qvw.tensor_names());
        for name in src_qvw.tensor_names() {
            assert_eq!(packed_qvw.dims(&name).unwrap(), src_qvw.dims(&name).unwrap());
            if name == "v.position_embd.weight" {
                assert!(packed_qvw.raw(&name).unwrap().1);
            } else {
                assert_eq!(packed_qvw.raw(&name).unwrap(), src_qvw.raw(&name).unwrap());
            }
        }

        for p in [
            gemma_txt,
            gemma_vis,
            gemma_vis_ovf,
            gemma_out,
            gemma_out_ovf,
            gemma_out_txt,
            qwen_txt,
            qwen_vis,
            qwen_out,
        ] {
            let _ = std::fs::remove_file(&p);
        }
    }

    #[test]
    fn pack_file_with_vision_rejects_mismatches_before_writing() {
        let gemma_txt = test_tmp_file("vis_err_gemma_txt.gguf");
        let qwen_txt = test_tmp_file("vis_err_qwen_txt.gguf");
        let moe_txt = test_tmp_file("vis_err_moe_txt.gguf");
        let gemma_vis_512 = test_tmp_file("vis_err_gemma_512.gguf");
        let gemma_vis_256 = test_tmp_file("vis_err_gemma_256.gguf");
        let qwen_vis_512 = test_tmp_file("vis_err_qwen_512.gguf");
        let out = test_tmp_file("vis_err_out.aegon");

        build_tiny_gemma4_gguf(&gemma_txt);
        build_tiny_qwen35_gguf(&qwen_txt);
        build_tiny_qwen4_moe_gguf(&moe_txt);
        build_tiny_vision_gguf(&gemma_vis_512, "gemma4v", 512, false, false);
        build_tiny_vision_gguf(&gemma_vis_256, "gemma4v", 256, false, false);
        build_tiny_vision_gguf(&qwen_vis_512, "qwen3vl_merger", 512, false, false);

        for (txt, vis) in [
            (&gemma_txt, &qwen_vis_512),
            (&qwen_txt, &gemma_vis_512),
            (&gemma_txt, &gemma_vis_256),
            (&moe_txt, &qwen_vis_512),
        ] {
            let err = pack_file_with_vision(
                txt,
                Some(vis),
                &out,
                &PackOptions::new(PackProfile::Q4),
                &mut |_| true,
            )
            .unwrap_err();
            assert!(matches!(err, PackError::Format(_)), "expected Format error, got {err:?}");
            assert!(!out.exists());
            assert!(!tmp_path_for(&out).exists());
        }

        let missing = test_tmp_file("does_not_exist_mmproj.gguf");
        let err = pack_file_with_vision(
            &gemma_txt,
            Some(&missing),
            &out,
            &PackOptions::new(PackProfile::Q4),
            &mut |_| true,
        )
        .unwrap_err();
        assert!(matches!(err, PackError::Io(_)), "expected Io error, got {err:?}");
        assert!(!out.exists());
        assert!(!tmp_path_for(&out).exists());

        for p in [gemma_txt, qwen_txt, moe_txt, gemma_vis_512, gemma_vis_256, qwen_vis_512, out] {
            let _ = std::fs::remove_file(&p);
        }
    }

    #[test]
    fn pack_file_with_vision_cancel_during_vision_deletes_tmp() {
        let gemma_txt = test_tmp_file("vis_cancel_txt.gguf");
        let gemma_vis = test_tmp_file("vis_cancel_vis.gguf");
        let out = test_tmp_file("vis_cancel_out.aegon");
        let tmp = tmp_path_for(&out);

        build_tiny_gemma4_gguf(&gemma_txt);
        build_tiny_vision_gguf(&gemma_vis, "gemma4v", 512, false, false);

        let mut saw_vision = false;
        let err = pack_file_with_vision(
            &gemma_txt,
            Some(&gemma_vis),
            &out,
            &PackOptions::new(PackProfile::Q4),
            &mut |p| {
                if p.stage.starts_with("Packing vision") {
                    saw_vision = true;
                    return false;
                }
                true
            },
        )
        .unwrap_err();

        assert_eq!(err, PackError::Cancelled);
        assert!(saw_vision, "expected cancellation during vision stage");
        assert!(!out.exists());
        assert!(!tmp.exists(), ".tmp must be deleted when cancelled during vision packing");

        let _ = std::fs::remove_file(&gemma_txt);
        let _ = std::fs::remove_file(&gemma_vis);
    }

    fn write_synthetic_calib_dir(
        dir: &Path,
        layers: usize,
        hidden: usize,
        experts: usize,
        topk: usize,
        doc_lens: &[usize],
    ) {
        std::fs::create_dir_all(dir).unwrap();
        let tokens: usize = doc_lens.iter().sum();
        let doc_lens_str = doc_lens
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let meta = format!(
            "version=1\nmodel=synthetic.gguf\nhidden={hidden}\nlayers={layers}\ntopk={topk}\nexperts={experts}\ntokens={tokens}\ndocs={}\ndoc_lens={doc_lens_str}\n",
            doc_lens.len()
        );
        std::fs::write(dir.join("meta.txt"), meta).unwrap();

        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_norm = || -> f32 {
            let mut u = || -> f32 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
            };
            let u1 = u();
            let u2 = u();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        };

        let rank = (hidden / 4).max(4);
        for l in 0..layers {
            // Correlated low-rank + noise basis so Hessian has strong off-diagonal structure
            let basis: Vec<f32> = (0..rank * hidden).map(|_| next_norm()).collect();
            let mut x_bytes = Vec::with_capacity(tokens * hidden * 2);
            let mut eids = Vec::with_capacity(tokens * topk);
            let mut w_bytes = Vec::with_capacity(tokens * topk * 2);
            for t in 0..tokens {
                let z: Vec<f32> = (0..rank).map(|_| next_norm()).collect();
                for c in 0..hidden {
                    let mut s = 0.0f32;
                    for k in 0..rank {
                        s += z[k] * basis[k * hidden + c];
                    }
                    let val = s / (rank as f32).sqrt() + 0.05 * next_norm();
                    x_bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
                }
                let mut sum_w = 0.0f32;
                let mut rw = Vec::with_capacity(topk);
                for k in 0..topk {
                    let eid = ((t * 3 + k * 7 + l) % experts) as u8;
                    eids.push(eid);
                    let v = 1.0f32 / ((k + 1) as f32);
                    rw.push(v);
                    sum_w += v;
                }
                for v in rw {
                    w_bytes.extend_from_slice(&f32_to_f16(v / sum_w).to_le_bytes());
                }
            }
            std::fs::write(dir.join(format!("layer{l:02}.x.f16")), &x_bytes).unwrap();
            std::fs::write(dir.join(format!("layer{l:02}.eid.u8")), &eids).unwrap();
            std::fs::write(dir.join(format!("layer{l:02}.w.f16")), &w_bytes).unwrap();
        }
    }

    #[test]
    fn pack_file_qwen4_moe_without_calib_is_byte_identical() {
        let gguf = test_tmp_file("qwen4_moe_nocalib.gguf");
        build_tiny_qwen4_moe_gguf(&gguf);
        let out_a = test_tmp_file("qwen4_moe_nocalib_a.aegon");
        let out_b = test_tmp_file("qwen4_moe_nocalib_b.aegon");

        let opts = PackOptions::new(PackProfile::Q2M);
        assert!(opts.calib_dir.is_none());
        pack_file(&gguf, &out_a, &opts, &mut |_| true).unwrap();
        pack_file(&gguf, &out_b, &opts, &mut |_| true).unwrap();

        let bytes_a = std::fs::read(&out_a).unwrap();
        let bytes_b = std::fs::read(&out_b).unwrap();
        assert_eq!(bytes_a, bytes_b, "non-calib packing must be deterministic and byte-identical");

        // Independently verify expert 0 of layer 0 matches direct Hadamard + quantize_row_q2_g32_mse
        let src = WeightSource::open(&gguf).unwrap();
        let dst = WeightSource::open(&out_a).unwrap();
        let exp0 = dst.aegon_q2g32_expert(0, 0).unwrap();
        let g_bytes = q2_g32_total_bytes(64, 64);
        let g_sc_off = q2_g32_scales_offset(64, 64);
        let mut expected_g = vec![0u8; g_bytes];
        let view = src.expert_matrix("blk.0.ffn_gate_exps.weight", 0).unwrap();
        let TensorView::Gguf { ggml_type, bytes, rows, cols } = view else {
            panic!("expected gguf");
        };
        let row_in = ggml_type.row_bytes(cols).unwrap();
        let (qs_all, sc_rest) = expected_g.split_at_mut(g_sc_off);
        let mut row_f32 = vec![0.0f32; cols];
        let mut sc_tmp = vec![0u16; cols / 32];
        for r in 0..rows {
            dequantize_gguf_row(ggml_type, &bytes[r * row_in..(r + 1) * row_in], &mut row_f32).unwrap();
            fwht_inplace(&mut row_f32, 6);
            quantize_row_q2_g32_mse(&row_f32, &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)], &mut sc_tmp);
            for (g, &h) in sc_tmp.iter().enumerate() {
                sc_rest[r * (cols / 32) * 2 + g * 2..r * (cols / 32) * 2 + g * 2 + 2]
                    .copy_from_slice(&h.to_le_bytes());
            }
        }
        assert_eq!(&exp0[..g_bytes], &expected_g[..]);

        for p in [gguf, out_a, out_b] {
            let _ = std::fs::remove_file(&p);
        }
    }

    #[test]
    fn pack_file_qwen4_moe_with_synthetic_calib_gptq_and_report() {
        // Build a synthetic Qwen4 MoE GGUF with realistic Gaussian expert weights (hs=128, moe_inter=128)
        let gguf = test_tmp_file("qwen4_moe_gptq.gguf");
        let hs = 128usize;
        let moe_inter = 128usize;
        let n_layers = 2usize;
        let n_experts = 4usize;
        let topk = 2usize;
        let mut b = TestGgufBuilder::new();
        b.kv_str("general.architecture", "qwen4exp");
        b.kv_u32("qwen4exp.block_count", n_layers as u32);
        b.kv_u32("qwen4exp.embedding_length", hs as u32);
        b.kv_bool_array("qwen4exp.attention.recurrent_layers", &[true, false]);
        b.kv_u32("qwen4exp.expert_count", n_experts as u32);
        b.kv_u32("qwen4exp.expert_used_count", topk as u32);
        b.kv_u32("qwen4exp.expert_feed_forward_length", moe_inter as u32);
        b.kv_u32("qwen4exp.expert_shared_feed_forward_length", moe_inter as u32);
        b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "moe", "test"]);
        b.kv_u32("tokenizer.ggml.eos_token_id", 1);

        let mut st = 0x1234_5678_9abc_def1u64;
        let mut gen_gauss = |n: usize, scale: f32| -> Vec<f32> {
            let mut u = || -> f32 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
            };
            let mut v = Vec::with_capacity(n);
            while v.len() < n {
                let r = (-2.0 * u().ln()).sqrt();
                let th = 2.0 * std::f32::consts::PI * u();
                v.push(r * th.cos() * scale);
                if v.len() < n {
                    v.push(r * th.sin() * scale);
                }
            }
            v
        };

        b.add_f32_tensor("token_embd.weight", &[hs as u64, 4], 1);
        b.add_f32_tensor("output.weight", &[hs as u64, 4], 2);
        b.add_f32_tensor("output_hc_norm.weight", &[hs as u64], 3);
        b.add_f32_tensor("output_hc_down.weight", &[hs as u64, 64], 4);
        b.add_f32_tensor("output_hc_up.weight", &[64, hs as u64], 5);
        for l in 0..n_layers {
            let s = 700 + (l as u32) * 30;
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_norm.weight"), &[hs as u64], s);
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_down_inject.weight"), &[hs as u64, 64], s + 1);
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_up.weight"), &[64, hs as u64], s + 2);
            if l == 0 {
                b.add_f32_tensor(&format!("blk.{l}.attn_qkv_gate.weight"), &[hs as u64, hs as u64], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.ssm_beta_alpha.weight"), &[32], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[hs as u64, hs as u64], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[32], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[8], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[8], s + 8);
                b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[32], s + 9);
            } else {
                b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[hs as u64, hs as u64], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[hs as u64, hs as u64], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[hs as u64, hs as u64], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[hs as u64, hs as u64], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[32], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[32], s + 8);
            }
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_norm.weight"), &[hs as u64], s + 10);
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_down_inject.weight"), &[hs as u64, 64], s + 11);
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_up.weight"), &[64, hs as u64], s + 12);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[hs as u64], s + 13);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[hs as u64], s + 14);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[hs as u64, moe_inter as u64], s + 15);
            b.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[hs as u64, moe_inter as u64], s + 16);
            b.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[moe_inter as u64, hs as u64], s + 17);
            let wg = gen_gauss(hs * moe_inter * n_experts, 0.08);
            let wu = gen_gauss(hs * moe_inter * n_experts, 0.08);
            let wd = gen_gauss(moe_inter * hs * n_experts, 0.08);
            b.add_f32_tensor_vals(&format!("blk.{l}.ffn_gate_exps.weight"), &[hs as u64, moe_inter as u64, n_experts as u64], &wg);
            b.add_f32_tensor_vals(&format!("blk.{l}.ffn_up_exps.weight"), &[hs as u64, moe_inter as u64, n_experts as u64], &wu);
            b.add_f32_tensor_vals(&format!("blk.{l}.ffn_down_exps.weight"), &[moe_inter as u64, hs as u64, n_experts as u64], &wd);
        }
        b.write_to(&gguf);

        let calib_dir = test_tmp_file("qwen4_moe_calib_dir");
        write_synthetic_calib_dir(&calib_dir, n_layers, hs, n_experts, topk, &[128, 128, 128, 128, 128]);

        for use_g64 in [false, true] {
            let tag = if use_g64 { "g64" } else { "g32" };
            let out_rtn = test_tmp_file(&format!("qwen4_moe_rtn_{tag}.aegon"));
            let out_gptq = test_tmp_file(&format!("qwen4_moe_gptq_{tag}.aegon"));
            let report_path = test_tmp_file(&format!("qwen4_moe_gptq_{tag}_report.json"));

            let mut opts_rtn = PackOptions::new(PackProfile::Q2M);
            opts_rtn.moe_q2_g64 = use_g64;
            let sum_rtn = pack_file(&gguf, &out_rtn, &opts_rtn, &mut |_| true).unwrap();

            let mut opts_gptq = opts_rtn.clone();
            opts_gptq.calib_dir = Some(calib_dir.clone());
            opts_gptq.calib_report = Some(report_path.clone());
            let sum_gptq = pack_file(&gguf, &out_gptq, &opts_gptq, &mut |_| true).unwrap();

            // Exact same archive byte size, stats, and Hadamard flags
            assert_eq!(sum_gptq.output_bytes, sum_rtn.output_bytes);
            assert_eq!(sum_gptq.stats, sum_rtn.stats);

            let ws = WeightSource::open(&out_gptq).unwrap();
            assert_eq!(ws.arch(), ModelArch::Qwen4Moe);
            let exps_tensor = if use_g64 { "blk.0.exps_q2g64" } else { "blk.0.exps_q2g32" };
            assert_eq!(ws.hadamard_log2(exps_tensor), 6);

            // Verify JSON report parses and GPTQ reduces held-out output error
            let rep_str = std::fs::read_to_string(&report_path).unwrap();
            let rep_json = parse_json(rep_str.as_bytes()).unwrap();
            assert_eq!(rep_json.get("split").and_then(|v| v.as_str()), Some("holdout"));
            assert_eq!(rep_json.get("fit_tokens").and_then(|v| v.as_u64()), Some(512));
            assert_eq!(rep_json.get("eval_tokens").and_then(|v| v.as_u64()), Some(128));
            let layers = rep_json.get("layers").and_then(|v| v.as_arr()).unwrap();
            assert_eq!(layers.len(), n_layers);
            let totals = rep_json.get("totals").unwrap();
            for proj in ["gate", "up", "down", "ffn_e2e"] {
                let rtn = totals.get(&format!("{proj}_rtn")).and_then(|v| v.as_f64()).unwrap();
                let gptq = totals.get(&format!("{proj}_gptq")).and_then(|v| v.as_f64()).unwrap();
                assert!(
                    gptq < rtn,
                    "{tag} {proj}: expected GPTQ ({gptq:.6}) < RTN ({rtn:.6})"
                );
            }

            // Also test --calib-all-tokens (no report, fits all 640 tokens)
            let out_all = test_tmp_file(&format!("qwen4_moe_gptq_all_{tag}.aegon"));
            let mut opts_all = opts_rtn.clone();
            opts_all.calib_dir = Some(calib_dir.clone());
            opts_all.calib_holdout = Some(false);
            let sum_all = pack_file(&gguf, &out_all, &opts_all, &mut |_| true).unwrap();
            assert_eq!(sum_all.output_bytes, sum_rtn.output_bytes);

            for p in [out_rtn, out_gptq, out_all, report_path] {
                let _ = std::fs::remove_file(&p);
            }
        }

        let _ = std::fs::remove_file(&gguf);
        let _ = std::fs::remove_dir_all(&calib_dir);
    }

    #[test]
    fn pack_file_qwen4_moe_mixed_precision_roundtrip_and_report() {
        let gguf = test_tmp_file("qwen4_moe_s3mix.gguf");
        let hs = 128usize;
        let moe_inter = 128usize;
        let n_layers = 2usize;
        let n_experts = 10usize;
        let topk = 2usize;
        let mut b = TestGgufBuilder::new();
        b.kv_str("general.architecture", "qwen4exp");
        b.kv_u32("qwen4exp.block_count", n_layers as u32);
        b.kv_u32("qwen4exp.embedding_length", hs as u32);
        b.kv_bool_array("qwen4exp.attention.recurrent_layers", &[true, false]);
        b.kv_u32("qwen4exp.expert_count", n_experts as u32);
        b.kv_u32("qwen4exp.expert_used_count", topk as u32);
        b.kv_u32("qwen4exp.expert_feed_forward_length", moe_inter as u32);
        b.kv_u32("qwen4exp.expert_shared_feed_forward_length", moe_inter as u32);
        b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "moe", "test"]);
        b.kv_u32("tokenizer.ggml.eos_token_id", 1);

        let mut st = 0x5555_aaaa_1234_5679u64;
        let mut gen_gauss = |n: usize, scale: f32| -> Vec<f32> {
            let mut u = || -> f32 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
            };
            let mut v = Vec::with_capacity(n);
            while v.len() < n {
                let r = (-2.0 * u().ln()).sqrt();
                let th = 2.0 * std::f32::consts::PI * u();
                v.push(r * th.cos() * scale);
                if v.len() < n {
                    v.push(r * th.sin() * scale);
                }
            }
            v
        };

        b.add_f32_tensor("token_embd.weight", &[hs as u64, 4], 1);
        b.add_f32_tensor("output.weight", &[hs as u64, 4], 2);
        b.add_f32_tensor("output_hc_norm.weight", &[hs as u64], 3);
        b.add_f32_tensor("output_hc_down.weight", &[hs as u64, 64], 4);
        b.add_f32_tensor("output_hc_up.weight", &[64, hs as u64], 5);
        for l in 0..n_layers {
            let s = 900 + (l as u32) * 30;
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_norm.weight"), &[hs as u64], s);
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_down_inject.weight"), &[hs as u64, 64], s + 1);
            b.add_f32_tensor(&format!("blk.{l}.hc_attn_up.weight"), &[64, hs as u64], s + 2);
            if l == 0 {
                b.add_f32_tensor(&format!("blk.{l}.attn_qkv_gate.weight"), &[hs as u64, hs as u64], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.ssm_beta_alpha.weight"), &[32], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[hs as u64, hs as u64], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[32], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[8], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[8], s + 8);
                b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[32], s + 9);
            } else {
                b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[hs as u64, hs as u64], s + 3);
                b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[hs as u64, hs as u64], s + 4);
                b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[hs as u64, hs as u64], s + 5);
                b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[hs as u64, hs as u64], s + 6);
                b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[32], s + 7);
                b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[32], s + 8);
            }
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_norm.weight"), &[hs as u64], s + 10);
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_down_inject.weight"), &[hs as u64, 64], s + 11);
            b.add_f32_tensor(&format!("blk.{l}.hc_ffn_up.weight"), &[64, hs as u64], s + 12);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[hs as u64], s + 13);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[hs as u64], s + 14);
            b.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[hs as u64, moe_inter as u64], s + 15);
            b.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[hs as u64, moe_inter as u64], s + 16);
            b.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[moe_inter as u64, hs as u64], s + 17);
            // Make expert scales vary so both layers get mixed allocations
            let wg = gen_gauss(hs * moe_inter * n_experts, 0.08);
            let wu = gen_gauss(hs * moe_inter * n_experts, 0.08);
            let mut wd = gen_gauss(moe_inter * hs * n_experts, 0.08);
            // Boost expert 0 in layer 0 and expert 1 in layer 1 so they are clear Q3 winners
            let boost_e = if l == 0 { 0 } else { 1 };
            for v in &mut wd[boost_e * hs * moe_inter..(boost_e + 1) * hs * moe_inter] {
                *v *= 4.0;
            }
            b.add_f32_tensor_vals(&format!("blk.{l}.ffn_gate_exps.weight"), &[hs as u64, moe_inter as u64, n_experts as u64], &wg);
            b.add_f32_tensor_vals(&format!("blk.{l}.ffn_up_exps.weight"), &[hs as u64, moe_inter as u64, n_experts as u64], &wu);
            b.add_f32_tensor_vals(&format!("blk.{l}.ffn_down_exps.weight"), &[moe_inter as u64, hs as u64, n_experts as u64], &wd);
        }
        b.write_to(&gguf);

        let calib_dir = test_tmp_file("qwen4_moe_s3mix_calib");
        write_synthetic_calib_dir(&calib_dir, n_layers, hs, n_experts, topk, &[128, 128, 128, 128, 128]);

        let out_mix = test_tmp_file("qwen4_moe_s3mix.aegon");
        let rep_path = test_tmp_file("qwen4_moe_s3mix_report.json");

        // Reject --moe-mixed without --calib
        let mut bad_opts = PackOptions::new(PackProfile::Q2M);
        bad_opts.moe_mixed_budget = Some(1.00);
        assert!(matches!(
            pack_file(&gguf, &out_mix, &bad_opts, &mut |_| true),
            Err(PackError::InvalidArg(_))
        ));

        let mut opts = PackOptions::new(PackProfile::Q2M);
        opts.calib_dir = Some(calib_dir.clone());
        opts.calib_report = Some(rep_path.clone());
        opts.moe_mixed_budget = Some(1.00);
        opts.moe_mixed_pin_super = 2;
        opts.moe_mixed_layer_norm = true;

        let mut events = Vec::new();
        pack_file(&gguf, &out_mix, &opts, &mut |p| {
            events.push(p);
            true
        })
        .unwrap();
        assert_progress_monotonic_to_one(&events);

        let ws = WeightSource::open(&out_mix).unwrap();
        assert_eq!(ws.max_expert_bytes(), ExpertDType::Q3G32.record_bytes(hs, moe_inter));
        let mut total_q3 = 0usize;
        let mut total_q2g64 = 0usize;
        for l in 0..n_layers {
            assert!(ws.has_aegon_experts(l));
            assert_eq!(ws.layer_expert_had_log2(l), 6);
            let dts = ws.layer_expert_dtypes(l).unwrap();
            assert_eq!(dts.len(), n_experts);
            let n_q3 = dts.iter().filter(|&&d| d == ExpertDType::Q3G32).count();
            let n_q2 = dts.iter().filter(|&&d| d == ExpertDType::Q2G64).count();
            assert_eq!(n_q3 + n_q2, n_experts);
            assert_eq!(ws.has_tensor(&format!("blk.{l}.exps_map")), n_q3 > 0 && n_q2 > 0);
            for (eid, &dt) in dts.iter().enumerate() {
                let (loc_dt, _, len, had) = ws.expert_location(l, eid).unwrap();
                assert_eq!(loc_dt, dt);
                assert_eq!(len, dt.record_bytes(hs, moe_inter));
                assert_eq!(had, 6);
                assert_eq!(ws.expert_bytes(l, eid).unwrap().len(), len);
            }
            total_q3 += n_q3;
            total_q2g64 += n_q2;
        }
        assert!(total_q3 > 0 && total_q2g64 > 0);
        // Boosted experts (L0,E0) and (L1,E1) should be Q3_G32
        assert_eq!(ws.expert_dtype(0, 0).unwrap(), ExpertDType::Q3G32);
        assert_eq!(ws.expert_dtype(1, 1).unwrap(), ExpertDType::Q3G32);

        let rep_str = std::fs::read_to_string(&rep_path).unwrap();
        let rep_json = parse_json(rep_str.as_bytes()).unwrap();
        assert_eq!(
            rep_json.get("moe_dtype").and_then(|v| v.as_str()),
            Some("MIXED(Q2_G64+Q3_G32)")
        );
        let ma = rep_json.get("mixed_alloc").expect("mixed_alloc in JSON");
        assert_eq!(ma.get("total_q3_g32").and_then(|v| v.as_u64()), Some(total_q3 as u64));
        assert_eq!(ma.get("total_q2_g64").and_then(|v| v.as_u64()), Some(total_q2g64 as u64));
        let totals = rep_json.get("totals").unwrap();
        let e2e_rtn = totals.get("ffn_e2e_rtn").and_then(|v| v.as_f64()).unwrap();
        let e2e_gptq = totals.get("ffn_e2e_gptq").and_then(|v| v.as_f64()).unwrap();
        assert!(e2e_gptq < e2e_rtn, "mixed GPTQ ({e2e_gptq:.6}) must beat RTN ({e2e_rtn:.6})");

        for p in [gguf, out_mix, rep_path] {
            let _ = std::fs::remove_file(&p);
        }
        let _ = std::fs::remove_dir_all(&calib_dir);
    }
}
