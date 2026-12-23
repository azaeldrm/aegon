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

/// Parse a CLI `--trunk-hadamard-block` value (`"0"`, `"none"`, `"64"`, or `"128"`) into `log2(block_size)`.
pub fn parse_trunk_hadamard_block(val: &str) -> Result<u32, String> {
    match val {
        "0" | "none" => Ok(0),
        "64" => Ok(6),
        "128" => Ok(7),
        other => Err(format!(
            "invalid --trunk-hadamard-block '{other}' (expected 0, none, 64, or 128)"
        )),
    }
}

/// Worker thread count for packing, optionally capped by `AEGON_PACK_THREADS`.
fn pack_thread_count() -> usize {
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .max(1);
    if let Ok(raw) = std::env::var("AEGON_PACK_THREADS") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            if v >= 1 {
                return v.min(hw);
            }
        }
    }
    hw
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
    /// Unquantized BF16 reference profile (exact raw BF16 bytes for trunk, lm_head, and embeddings)
    /// for CPU reference oracle verification without quantization noise.
    Bf16,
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
    Bf16,
}

impl PackProfile {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "q4" => Ok(Self::Q4),
            "q3_m" => Ok(Self::Q3M),
            "q3_s" => Ok(Self::Q3S),
            "q2_m" => Ok(Self::Q2M),
            "bf16" => Ok(Self::Bf16),
            other => Err(format!(
                "unknown --profile '{other}' (expected q4, q3_m, q3_s, q2_m, or bf16)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q4 => "q4",
            Self::Q3M => "q3_m",
            Self::Q3S => "q3_s",
            Self::Q2M => "q2_m",
            Self::Bf16 => "bf16",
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
            Self::Bf16 => MatrixQuant::Bf16,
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
    /// MSE-optimal clipping on Q4_G32 tensors (default). `false` with the `Q4` profile keeps plain max-abs
    /// rounding, which is faster but measurably less accurate; other profiles always clip.
    pub mse_q4: bool,
    /// Pack MoE routed experts using MSE-clipped `Q2_G64` (2.25 bpw, `-10%` slot size) instead of
    /// `Q2_G32` (2.50 bpw). Enabled automatically for `Q3M`/`Q3S` profiles and via `--moe-g64`.
    pub moe_q2_g64: bool,
    /// Hadamard rotation `log2(block_size)` used when `profile == PackProfile::Q2M` (`6` for B=64, `7` for B=128, `0` to disable).
    pub had_log2: u32,
    /// Align MoE expert tensors and per-expert strides to 4 KiB (`EXPERT_ALIGN`) with zero padding
    /// so each expert can be loaded via a single `O_DIRECT` pread (default: `true`).
    /// Set to `false` to emit the legacy 128B-aligned, unpadded layout.
    pub align_experts_4k: bool,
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
    /// If `true`, give every MoE layer the same Q3 count (largest that fits `moe_mixed_budget`,
    /// remainder handed out one per layer from `first_moe_layer`), picking top experts inside each
    /// layer by sensitivity (ties by expert id). Mutually exclusive with `moe_mixed_layer_norm`
    /// and `moe_mixed_pin_edge_layers > 0`. Used only when `moe_mixed_budget.is_some()`.
    pub moe_mixed_per_layer: bool,
    /// Number of top SuMoE super experts (`S_max`) pinned to `Q3_G32` regardless of slope
    /// (default `20`). Used only when `moe_mixed_budget.is_some()`.
    pub moe_mixed_pin_super: usize,
    /// Optional number of edge MoE layers at both ends (`first_moe_layer..first+N` and
    /// `num_layers-N..num_layers`) pinned to `Q3_G32` (default `0`, off). Used only when
    /// `moe_mixed_budget.is_some()`.
    pub moe_mixed_pin_edge_layers: usize,
    /// Opt-in `Q4_G32 MSE + GPTQ` (`damp=0.01`) quantization of trunk projections (`attn q/k/v/o`,
    /// dense MLP, shared experts, and unrotated `lm_head`) using on-disk `trunk_hess/` Hessians
    /// under `calib_dir` (default `false`; when `false`, output is byte-identical to prior behavior).
    pub trunk_gptq: bool,
    /// Hadamard rotation `log2(block_size)` (`0` = none, `6` = B=64, `7` = B=128) for trunk
    /// projections when `trunk_gptq == true` (`lm_head` always stays unrotated `had_log2 = 0`).
    pub trunk_had_log2: u32,
    /// Optional existing `.aegon` pack of the same model from which routed-expert records
    /// (`blk.L.exps_*`) and `blk.L.exps_map` are copied byte-for-byte (skipping expert
    /// calibration & requantization).
    pub copy_experts_from: Option<PathBuf>,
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
            mse_q4: profile != PackProfile::Bf16,
            moe_q2_g64: matches!(profile, PackProfile::Q3M | PackProfile::Q3S),
            had_log2: DEFAULT_HADAMARD_BLOCK.trailing_zeros(),
            align_experts_4k: true,
            verbose_stderr: false,
            calib_dir: None,
            calib_report: None,
            calib_holdout: None,
            moe_mixed_budget: None,
            moe_mixed_alpha: DEFAULT_MOE_MIXED_ALPHA,
            moe_mixed_layer_norm: false,
            moe_mixed_per_layer: false,
            moe_mixed_pin_super: DEFAULT_MOE_MIXED_PIN_SUPER,
            moe_mixed_pin_edge_layers: 0,
            trunk_gptq: false,
            trunk_had_log2: 0,
            copy_experts_from: None,
        }
    }

    #[inline]
    pub fn effective_calib_holdout(&self) -> bool {
        self.calib_holdout.unwrap_or(self.calib_report.is_some())
    }

    #[inline]
    pub fn effective_mse_q4(&self) -> bool {
        self.mse_q4 || !matches!(self.profile, PackProfile::Q4 | PackProfile::Bf16)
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
    pub bf16_tensors: usize,
    pub bf16_bytes: u64,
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
        if self.bf16_tensors > 0 {
            eprintln!(
                "  BF16:                {:>4} tensors, {:>8.2} MB ({} bytes)",
                self.bf16_tensors,
                mb(self.bf16_bytes),
                self.bf16_bytes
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
        ModelArch::Qwen4Moe | ModelArch::GqaDense => {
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

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // Quiet NaN
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn pack_bf16_streaming_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<u64, PackError> {
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    let out_bytes = (rows as u64) * (cols as u64) * 2;
    let tidx = writer
        .begin_streaming_tensor(dst_name, DType::BF16, &info.shape)
        .map_err(PackError::Io)?;
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;

    const CHUNK_BYTES: usize = 16 * 1024 * 1024;
    if info.dtype == "BF16" {
        let mut rem = out_bytes as usize;
        let mut buf = vec![0u8; rem.min(CHUNK_BYTES)];
        while rem > 0 {
            let take = rem.min(buf.len());
            st.read_exact(&mut buf[..take])
                .map_err(|e| PackError::Io(e.to_string()))?;
            writer
                .write_tensor_chunk(tidx, &buf[..take])
                .map_err(PackError::Io)?;
            rem -= take;
            tracker.advance(take as u64, format!("Packing {dst_name}"))?;
        }
    } else {
        let esz = elem_size(&info.dtype);
        let row_in_bytes = cols * esz;
        let row_out_bytes = cols * 2;
        let chunk_rows = (CHUNK_BYTES / row_in_bytes.max(1)).clamp(1, 4096).min(rows.max(1));
        let mut raw_buf = vec![0u8; chunk_rows * row_in_bytes];
        let mut f32_row = vec![0.0f32; cols];
        let mut out_buf = vec![0u8; chunk_rows * row_out_bytes];
        let mut done = 0usize;
        while done < rows {
            let take = chunk_rows.min(rows - done);
            st.read_exact(&mut raw_buf[..take * row_in_bytes])
                .map_err(|e| PackError::Io(e.to_string()))?;
            for r in 0..take {
                decode_raw_to_f32(
                    &raw_buf[r * row_in_bytes..(r + 1) * row_in_bytes],
                    &info.dtype,
                    &mut f32_row,
                )
                .map_err(PackError::Format)?;
                let dst = &mut out_buf[r * row_out_bytes..(r + 1) * row_out_bytes];
                for (c, &v) in f32_row.iter().enumerate() {
                    let b = f32_to_bf16(v).to_le_bytes();
                    dst[c * 2] = b[0];
                    dst[c * 2 + 1] = b[1];
                }
            }
            let chunk_out = take * row_out_bytes;
            writer
                .write_tensor_chunk(tidx, &out_buf[..chunk_out])
                .map_err(PackError::Io)?;
            done += take;
            tracker.advance(chunk_out as u64, format!("Packing {dst_name}"))?;
        }
    }
    stats.bf16_tensors += 1;
    stats.bf16_bytes += out_bytes;
    Ok(out_bytes)
}

fn pack_f32_tensor_info(
    st: &mut File,
    info: &StTensorInfo,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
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
    pack_f32_tensor_info(st, info, dst_name, writer, stats)
}

fn pack_q4_soa_tensor_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    dst_name: &str,
    use_mse: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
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

    let n_threads = pack_thread_count().min(rows.max(1));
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
    pack_q4_soa_tensor_info(st, src_name, info, dst_name, use_mse, writer, stats)
}

fn pack_q3_soa_tensor_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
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

    let n_threads = pack_thread_count().min(rows.max(1));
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

/// Quantize a 2D safetensors matrix as `Q4_G32 MSE + GPTQ` (with optional blockwise FWHT
/// rotation `had_log2`) using precomputed upper-triangular `hinv_u` (`(H_rot + λI)^{-1} = U^T U`).
/// Processes rows in cache-friendly batches across `num_threads` so even `lm_head` uses tiny RAM.
#[allow(clippy::too_many_arguments)]
fn pack_q4_gptq_tensor_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    dst_name: &str,
    had_log2: u32,
    hinv_u: &[f32],
    num_threads: usize,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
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
    if had_log2 > 0 {
        if had_log2 != 6 && had_log2 != 7 {
            return Err(PackError::InvalidArg(format!(
                "unsupported trunk had_log2={had_log2} for {src_name} (expected 0, 6, or 7)"
            )));
        }
        let blk = 1usize << had_log2;
        if cols % blk != 0 {
            return Err(PackError::Format(format!(
                "had_log2={had_log2} requires cols % {blk} == 0 for {src_name} (got {cols})"
            )));
        }
    }
    if hinv_u.len() != cols * cols {
        return Err(PackError::Format(format!(
            "hinv_u len {} != cols*cols {} for {src_name}",
            hinv_u.len(),
            cols * cols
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
    let q_stride = cols / 2;
    let n_groups = cols / 32;
    let s_stride = n_groups * 2;
    let row_raw_bytes = cols * elem_size(&info.dtype);
    let dtype_str = info.dtype.as_str();

    let n_threads = num_threads.clamp(1, rows.max(1));
    let rows_per_thr = (rows + n_threads - 1) / n_threads;
    let (qs_all, sc_all_padded) = out.split_at_mut(scales_off);
    let sc_all = &mut sc_all_padded[..rows * s_stride];
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|s| {
        let mut qs_rem = qs_all;
        let mut sc_rem = sc_all;
        let mut row_start = 0usize;
        while row_start < rows {
            let take = rows_per_thr.min(rows - row_start);
            let (qs_chunk, qs_next) = qs_rem.split_at_mut(take * q_stride);
            let (sc_chunk, sc_next) = sc_rem.split_at_mut(take * s_stride);
            let raw_chunk = &raw[row_start * row_raw_bytes..(row_start + take) * row_raw_bytes];
            qs_rem = qs_next;
            sc_rem = sc_next;
            row_start += take;
            let err_ref = &first_err;

            s.spawn(move || {
                const BATCH_ROWS: usize = 256;
                let mut w_buf = vec![0.0f32; BATCH_ROWS.min(take) * cols];
                let mut r0 = 0usize;
                while r0 < take {
                    let b = BATCH_ROWS.min(take - r0);
                    let w_sub = &mut w_buf[..b * cols];
                    for r in 0..b {
                        let rr = &raw_chunk[(r0 + r) * row_raw_bytes..(r0 + r + 1) * row_raw_bytes];
                        let w_row = &mut w_sub[r * cols..(r + 1) * cols];
                        if let Err(e) = decode_raw_to_f32(rr, dtype_str, w_row) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        if had_log2 > 0 {
                            fwht_inplace(w_row, had_log2);
                        }
                    }
                    let qs_sub = &mut qs_chunk[r0 * q_stride..(r0 + b) * q_stride];
                    let sc_sub = &mut sc_chunk[r0 * s_stride..(r0 + b) * s_stride];
                    gptq_quantize_q4_g32_mse_slice(w_sub, b, cols, hinv_u, qs_sub, sc_sub, None);
                    r0 += b;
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
    if had_log2 > 0 {
        stats.rotated_tensors += 1;
    }
    writer
        .add_tensor_with_flags(dst_name, DType::Q4G32, &info.shape, had_log2, &out)
        .map_err(PackError::Io)?;
    Ok(len)
}

/// Validate that `src_path` is an existing `.aegon` archive of the exact same `GqaDense-MoE`
/// model whose routed-expert records (`blk.L.exps_*` and `blk.L.exps_map`) match shapes,
/// formats, alignment, and rotation rules so they can be copied byte-for-byte.
fn validate_copy_experts_source(
    src_path: &Path,
    cfg: &Qwen35Config,
    align_experts_4k: bool,
) -> Result<AegonFile, PackError> {
    let moe = cfg.moe.as_ref().ok_or_else(|| {
        PackError::InvalidArg("--copy-experts-from is only supported for MoE models".into())
    })?;
    let af = AegonFile::open(src_path).map_err(|e| {
        PackError::Format(format!(
            "open --copy-experts-from '{}': {e}",
            src_path.display()
        ))
    })?;
    if af.header.arch_id != ArchId::GqaDense {
        return Err(PackError::Format(format!(
            "--copy-experts-from '{}' arch {:?} != GqaDense",
            src_path.display(),
            af.header.arch_id
        )));
    }
    let src_cfg = Qwen35Config::from_json_bytes(af.config_bytes()).map_err(|e| {
        PackError::Format(format!(
            "--copy-experts-from '{}' invalid Qwen35Config: {e}",
            src_path.display()
        ))
    })?;
    let src_moe = src_cfg.moe.as_ref().ok_or_else(|| {
        PackError::Format(format!(
            "--copy-experts-from '{}' is not a MoE archive",
            src_path.display()
        ))
    })?;
    if src_cfg.num_hidden_layers != cfg.num_hidden_layers
        || src_cfg.hidden_size != cfg.hidden_size
        || src_moe.num_experts != moe.num_experts
        || src_moe.top_k != moe.top_k
        || src_moe.expert_intermediate != moe.expert_intermediate
        || src_moe.first_moe_layer != moe.first_moe_layer
    {
        return Err(PackError::Format(format!(
            "--copy-experts-from '{}' model mismatch: src=(layers={}, hidden={}, experts={}, top_k={}, exp_inter={}, first_moe={}) vs dst=(layers={}, hidden={}, experts={}, top_k={}, exp_inter={}, first_moe={})",
            src_path.display(),
            src_cfg.num_hidden_layers,
            src_cfg.hidden_size,
            src_moe.num_experts,
            src_moe.top_k,
            src_moe.expert_intermediate,
            src_moe.first_moe_layer,
            cfg.num_hidden_layers,
            cfg.hidden_size,
            moe.num_experts,
            moe.top_k,
            moe.expert_intermediate,
            moe.first_moe_layer,
        )));
    }

    for l in 0..moe.first_moe_layer {
        if af.moe_experts.contains_key(&l) {
            return Err(PackError::Format(format!(
                "--copy-experts-from '{}' has unexpected expert records on dense layer {l}",
                src_path.display()
            )));
        }
    }

    for l in moe.first_moe_layer..cfg.num_hidden_layers {
        let tbl = af.moe_experts.get(&l).ok_or_else(|| {
            PackError::Format(format!(
                "--copy-experts-from '{}' missing .aegon 2D expert records for layer {l}",
                src_path.display()
            ))
        })?;
        if tbl.slots.len() != moe.num_experts {
            return Err(PackError::Format(format!(
                "--copy-experts-from '{}' layer {l} has {} experts != {}",
                src_path.display(),
                tbl.slots.len(),
                moe.num_experts
            )));
        }
        let had = tbl.had_log2;
        if had != 0 && had != 6 && had != 7 {
            return Err(PackError::Format(format!(
                "--copy-experts-from '{}' layer {l} unsupported expert had_log2={had}",
                src_path.display()
            )));
        }
        if had > 0 {
            let blk = 1usize << had;
            if cfg.hidden_size % blk != 0 || moe.expert_intermediate % blk != 0 {
                return Err(PackError::Format(format!(
                    "--copy-experts-from '{}' layer {l} expert had_log2={had} incompatible with hidden={} exp_inter={}",
                    src_path.display(),
                    cfg.hidden_size,
                    moe.expert_intermediate
                )));
            }
        }

        let mut total_rows = 0usize;
        let mut present_cnt = 0usize;
        for fmt in ExpertDType::ALL {
            let name = fmt.tensor_name(l);
            if let Ok((entry, bytes)) = af.tensor(&name) {
                present_cnt += 1;
                if entry.ndim != 2 {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' ndim {} != 2",
                        src_path.display(),
                        entry.ndim
                    )));
                }
                if entry.dtype != fmt.dtype() {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' dtype {:?} != {:?}",
                        src_path.display(),
                        entry.dtype,
                        fmt.dtype()
                    )));
                }
                if entry.is_expert_align_4k() != align_experts_4k {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' align_4k={} != requested align_experts_4k={align_experts_4k}",
                        src_path.display(),
                        entry.is_expert_align_4k()
                    )));
                }
                if entry.had_log2() != had {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' had_log2={} != layer had_log2={had}",
                        src_path.display(),
                        entry.had_log2()
                    )));
                }
                let raw_rec = fmt.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                let exp_stride = if align_experts_4k {
                    align_up(raw_rec, EXPERT_ALIGN)
                } else {
                    raw_rec
                };
                if entry.shape[1] != exp_stride {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' stride {} != expected {exp_stride}",
                        src_path.display(),
                        entry.shape[1]
                    )));
                }
                let exp_bytes = entry
                    .shape[0]
                    .checked_mul(entry.shape[1])
                    .ok_or_else(|| PackError::Format(format!("'{name}' byte size overflow")))?;
                if entry.data_size != exp_bytes || bytes.len() as u64 != exp_bytes {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' size {} != {}",
                        src_path.display(),
                        entry.data_size,
                        exp_bytes
                    )));
                }
                total_rows += entry.shape[0] as usize;
            }
        }
        if total_rows != moe.num_experts {
            return Err(PackError::Format(format!(
                "--copy-experts-from '{}' layer {l} total expert rows {total_rows} != {}",
                src_path.display(),
                moe.num_experts
            )));
        }
        let map_name = format!("blk.{l}.exps_map");
        if present_cnt > 1 {
            let (me, mb) = af.tensor(&map_name).map_err(|_| {
                PackError::Format(format!(
                    "--copy-experts-from '{}' layer {l} has {present_cnt} expert tensors but missing '{map_name}'",
                    src_path.display()
                ))
            })?;
            if me.dtype != DType::U16
                || me.ndim != 1
                || me.shape[0] as usize != moe.num_experts
                || mb.len() != moe.num_experts * 2
                || me.flags != 0
            {
                return Err(PackError::Format(format!(
                    "--copy-experts-from '{}' invalid '{map_name}' metadata",
                    src_path.display()
                )));
            }
        }
    }

    Ok(af)
}

/// Copy one MoE layer's routed-expert records (`blk.L.exps_*`) and optional `blk.L.exps_map`
/// byte-for-byte from a validated source `AegonFile` into `writer`.
fn copy_moe_layer_aegon_records(
    src_af: &AegonFile,
    layer: usize,
    num_layers: usize,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<u64, PackError> {
    const CHUNK: usize = 16 * 1024 * 1024;
    let mut layer_bytes = 0u64;
    let stage = format!(
        "Copying layer {}/{} routed experts",
        layer + 1,
        num_layers
    );
    for fmt in ExpertDType::ALL {
        let name = fmt.tensor_name(layer);
        if let Ok((entry, bytes)) = src_af.tensor(&name) {
            let tidx = writer
                .begin_streaming_tensor_with_flags(
                    &name,
                    entry.dtype,
                    &entry.shape[..entry.ndim as usize],
                    entry.flags,
                )
                .map_err(PackError::Io)?;
            for chunk in bytes.chunks(CHUNK) {
                writer.write_tensor_chunk(tidx, chunk).map_err(PackError::Io)?;
            }
            let len = bytes.len() as u64;
            match fmt {
                ExpertDType::Q2G64 => {
                    stats.q2_g64_tensors += 1;
                    stats.q2_g64_bytes += len;
                }
                ExpertDType::Q2G32 => {
                    stats.q2_g32_tensors += 1;
                    stats.q2_g32_bytes += len;
                }
                ExpertDType::Q3G32 => {
                    stats.q3_tensors += 1;
                    stats.q3_bytes += len;
                }
                ExpertDType::Q4G32 => {
                    stats.q4_soa_tensors += 1;
                    stats.q4_soa_bytes += len;
                }
            }
            if entry.had_log2() > 0 {
                stats.rotated_tensors += 1;
            }
            layer_bytes += len;
            tracker.advance(len, stage.clone())?;
        }
    }
    let map_name = format!("blk.{layer}.exps_map");
    if let Ok((entry, bytes)) = src_af.tensor(&map_name) {
        writer
            .add_tensor_with_flags(
                &map_name,
                entry.dtype,
                &entry.shape[..entry.ndim as usize],
                entry.flags,
                bytes,
            )
            .map_err(PackError::Io)?;
        let len = bytes.len() as u64;
        layer_bytes += len;
        tracker.advance(len, stage)?;
    }
    Ok(layer_bytes)
}

fn pack_st_matrix_general_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    dst_name: &str,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;

    // Fast path for legacy unrotated Q4 / Q3 (byte-identical to pre-sub3 behavior)
    if had_log2 == 0 {
        match quant {
            MatrixQuant::Q4G32 => {
                let len = pack_q4_soa_tensor_info(st, src_name, info, dst_name, use_mse_q4, writer, stats)?;
                stats.record_trunk(rows, cols, len);
                return Ok(len);
            }
            MatrixQuant::Q3G32 => {
                let len = pack_q3_soa_tensor_info(st, src_name, info, dst_name, writer, stats)?;
                stats.record_trunk(rows, cols, len);
                return Ok(len);
            }
            MatrixQuant::Bf16 => {
                return Err(PackError::InvalidArg(
                    "BF16 matrices must be packed via streaming BF16 helper".into(),
                ));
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
    let n_threads = pack_thread_count().min(rows.max(1));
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
        MatrixQuant::Bf16 => {
            return Err(PackError::InvalidArg(
                "BF16 matrices do not support Hadamard rotation".into(),
            ));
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
    pack_st_matrix_general_info(
        st, src_name, info, dst_name, quant, had_log2, use_mse_q4, writer, stats,
    )
}

/// Stream-quantize giant embedding tables (`embed_tokens`, `embed_tokens_per_layer`) in row-packed Q4_G32
/// so each row is contiguous for O(1) lookup and peak RAM stays tiny.
fn pack_q4_rowpacked_streaming_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    dst_name: &str,
    use_mse_q4: bool,
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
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
                        let out_row = &mut o_ch[r * row_out_bytes..(r + 1) * row_out_bytes];
                        if use_mse_q4 {
                            quantize_row_packed_q4_g32_mse(&f32_row, out_row);
                        } else {
                            quantize_row_packed_q4_g32(&f32_row, out_row);
                        }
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

fn pack_q4_rowpacked_streaming(
    st: &mut File,
    map: &HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    use_mse_q4: bool,
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
    let info = map
        .get(src_name)
        .ok_or_else(|| PackError::Format(format!("missing tensor {src_name}")))?;
    pack_q4_rowpacked_streaming_info(st, src_name, info, dst_name, use_mse_q4, verbose, writer, stats, tracker)
}

// ---------------------------------------------------------------------------
// WeightSource (GGUF + HF Safetensors) shared packing helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum PackMatSrc<'a> {
    Gguf {
        ggml_type: crate::gguf::GgmlType,
        bytes: &'a [u8],
        row_in: usize,
    },
    HfVirtual {
        w: &'a WeightSource,
        name: &'a str,
    },
}

impl<'a> PackMatSrc<'a> {
    fn open(w: &'a WeightSource, name: &'a str) -> Result<(Self, usize, usize), PackError> {
        match w.matrix(name) {
            Ok(TensorView::Gguf {
                ggml_type,
                bytes,
                rows,
                cols,
            }) => {
                let row_in = ggml_type.row_bytes(cols).map_err(PackError::Format)?;
                Ok((
                    Self::Gguf {
                        ggml_type,
                        bytes,
                        row_in,
                    },
                    rows,
                    cols,
                ))
            }
            Ok(_) => Err(PackError::Format(format!(
                "expected GGUF/HF matrix for {name}"
            ))),
            Err(_) if matches!(w, WeightSource::HfSafetensors(_)) => {
                let (rows, cols) = w.matrix_shape(name).map_err(PackError::Format)?;
                Ok((Self::HfVirtual { w, name }, rows, cols))
            }
            Err(e) => Err(PackError::Format(e)),
        }
    }

    #[inline]
    fn read_row(&self, r: usize, dst: &mut [f32]) -> Result<(), String> {
        match *self {
            Self::Gguf {
                ggml_type,
                bytes,
                row_in,
            } => dequantize_gguf_row(ggml_type, &bytes[r * row_in..(r + 1) * row_in], dst),
            Self::HfVirtual { w, name } => w.read_matrix_row_f32(name, r, dst),
        }
    }
}

fn pack_gguf_f32(
    w: &WeightSource,
    name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let vals = w.read_f32_vec(name).map_err(PackError::Format)?;
    w.release_tensor_pages(name);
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
    w.release_tensor_pages(name);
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
    w.release_tensor_pages(name);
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

    let (src, _, _) = PackMatSrc::open(w, name)?;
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
                    let start_r = r0;
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = src.read_row(start_r + r, &mut f32_row) {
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
                    let start_r = r0;
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = src.read_row(start_r + r, &mut f32_row) {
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
                    let start_r = r0;
                    lo2_rem = lo2_n;
                    hi1_rem = hi1_n;
                    sc_rem = sc_n;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = src.read_row(start_r + r, &mut f32_row) {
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
                    let start_r = r0;
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = src.read_row(start_r + r, &mut f32_row) {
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
        MatrixQuant::Bf16 => {
            return Err(PackError::InvalidArg(
                "bf16 profile is only supported for HF safetensors llama/granite models".into(),
            ));
        }
    };

    w.release_tensor_pages(name);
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
    use_mse_q4: bool,
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
    let (src, rows, cols) = PackMatSrc::open(w, name)?;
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
        let per_thr = (take + n_threads - 1) / n_threads;
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            let mut out_rem = out_slice;
            let mut r0 = 0usize;
            while r0 < take {
                let cnt = per_thr.min(take - r0);
                let (o_ch, o_next) = out_rem.split_at_mut(cnt * row_out_bytes);
                let start_r = done + r0;
                out_rem = o_next;
                r0 += cnt;
                let err_ref = &first_err;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    for r in 0..cnt {
                        if let Err(e) = src.read_row(start_r + r, &mut f32_row) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        let out_row = &mut o_ch[r * row_out_bytes..(r + 1) * row_out_bytes];
                        if use_mse_q4 {
                            quantize_row_packed_q4_g32_mse(&f32_row, out_row);
                        } else {
                            quantize_row_packed_q4_g32(&f32_row, out_row);
                        }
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
        w.release_matrix_rows(name, done, done + take);
        done += take;
        tracker.advance(chunk_out_bytes as u64, format!("Packing {name}"))?;
    }
    w.release_tensor_pages(name);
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
        MatrixQuant::Bf16 => (rows as u64) * (cols as u64) * 2,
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
// Shared WeightSource packer (GGUF + HF Qwen3.5 / Qwen4MoE safetensors)
// ---------------------------------------------------------------------------

/// Dry-run header and size plan produced by [`estimate_pack_plan`] without writing output tensors.
#[derive(Debug, Clone)]
pub struct PackPlanEstimate {
    pub arch: ModelArch,
    pub arch_id: ArchId,
    pub config_bytes: Vec<u8>,
    pub tokenizer_bytes: usize,
    pub planned_tensor_count: usize,
    pub estimated_payload_bytes: u64,
    pub skipped: Option<HfSkippedSummary>,
}

/// Optional test-only env hook `AEGON_PACK_TEST_MIXED_Q3_FRAC` (in `(0.0, 1.0)`) to emit a
/// data-free mixed `Q2_G64`/`Q3_G32` per-expert layout pack for format/runtime verification.
fn parse_test_mixed_q3_frac_env() -> Result<Option<f64>, PackError> {
    let Ok(raw) = std::env::var("AEGON_PACK_TEST_MIXED_Q3_FRAC") else {
        return Ok(None);
    };
    let s = raw.trim();
    if s.is_empty() {
        return Ok(None);
    }
    let v = s.parse::<f64>().map_err(|_| {
        PackError::InvalidArg(format!(
            "invalid AEGON_PACK_TEST_MIXED_Q3_FRAC='{s}' (expected float in (0.0, 1.0))"
        ))
    })?;
    if !v.is_finite() || v <= 0.0 || v >= 1.0 {
        return Err(PackError::InvalidArg(format!(
            "invalid AEGON_PACK_TEST_MIXED_Q3_FRAC={v} (expected strictly inside (0.0, 1.0))"
        )));
    }
    Ok(Some(v))
}

/// Deterministic interleaved `{Q2_G64, Q3_G32}` assignment with `~q3_frac` of experts in `Q3_G32`.
fn make_data_free_mixed_layer_dtypes(num_experts: usize, q3_frac: f64) -> Vec<ExpertDType> {
    if num_experts == 0 {
        return Vec::new();
    }
    let n_q3 = if num_experts == 1 {
        usize::from(q3_frac >= 0.5)
    } else {
        ((num_experts as f64) * q3_frac)
            .round()
            .clamp(1.0, (num_experts - 1) as f64) as usize
    };
    (0..num_experts)
        .map(|e| {
            if ((e + 1) * n_q3) / num_experts > (e * n_q3) / num_experts {
                ExpertDType::Q3G32
            } else {
                ExpertDType::Q2G64
            }
        })
        .collect()
}

/// Shared Stage 3 Pass 1: sensitivity scan + SuMoE `S_max` + shrunk MCKP mixed-precision planner
/// for any MoE architecture (`Qwen4Moe`, `GqaDense-MoE`, etc.).
#[allow(clippy::too_many_arguments)]
fn plan_moe_mixed_alloc<FL, FR>(
    first_moe_layer: usize,
    num_layers: usize,
    num_experts: usize,
    hs: usize,
    moe_inter: usize,
    exp_had: u32,
    opts: &PackOptions,
    calib_ctx: Option<(&Path, &CalibMeta, &CalibSplit)>,
    gptq_threads: usize,
    tracker: &mut ProgressTracker<'_>,
    load_expert: FL,
    release_layer: FR,
) -> Result<Option<MixedAllocPlan>, PackError>
where
    FL: Fn(usize, usize, &mut [f32], &mut [f32], &mut [f32]) -> Result<(), String> + Sync,
    FR: Fn(usize),
{
    let Some(budget) = opts.moe_mixed_budget else {
        return Ok(None);
    };
    if (hs % 64 != 0) || (moe_inter % 64 != 0) {
        return Err(PackError::Format(format!(
            "--moe-mixed requires hidden_size ({hs}) and moe_intermediate_size ({moe_inter}) divisible by 64"
        )));
    }
    if num_experts > EXPS_MAP_MAX_LOCAL_IDX + 1 {
        return Err(PackError::Format(format!(
            "--moe-mixed supports at most {} experts per layer (got {})",
            EXPS_MAP_MAX_LOCAL_IDX + 1,
            num_experts
        )));
    }
    let (calib_dir, calib_meta, calib_split) = calib_ctx
        .ok_or_else(|| PackError::InvalidArg("--moe-mixed requires --calib".into()))?;
    let moe_layers = num_layers.saturating_sub(first_moe_layer);
    let t_sens = Instant::now();
    let mut all_sens: Vec<ExpertSensitivity> = Vec::with_capacity(moe_layers * num_experts);
    for (li, l) in (first_moe_layer..num_layers).enumerate() {
        tracker.emit(
            format!(
                "Analyzing layer {}/{} expert sensitivity",
                l + 1,
                num_layers
            ),
            0.005 + 0.014 * (li as f32 / moe_layers.max(1) as f32),
        )?;
        let calib_layer = CalibLayer::load(calib_dir, calib_meta, l, exp_had, gptq_threads)
            .map_err(PackError::Format)?;
        let load_ref = &load_expert;
        let layer_sens = compute_layer_expert_sensitivities_with(
            &calib_layer,
            l,
            hs,
            moe_inter,
            num_experts,
            exp_had,
            calib_split.fit_tokens,
            gptq_threads,
            |eid, wg, wu, wd| load_ref(l, eid, wg, wu, wd),
        )
        .map_err(PackError::Format)?;
        release_layer(l);
        all_sens.extend(layer_sens);
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_layer_norm {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-layer-norm".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_pin_edge_layers > 0 {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-pin-edge-layers".into(),
        ));
    }
    let mixed_cfg = MixedAllocConfig {
        budget,
        alpha: opts.moe_mixed_alpha,
        layer_normalized: opts.moe_mixed_layer_norm,
        per_layer: opts.moe_mixed_per_layer,
        pin_super: opts.moe_mixed_pin_super,
        pin_edge_layers: opts.moe_mixed_pin_edge_layers,
    };
    let plan = allocate_mixed_experts_from_layer(
        &all_sens,
        first_moe_layer,
        num_layers,
        num_experts,
        hs,
        moe_inter,
        mixed_cfg,
    )
    .map_err(PackError::InvalidArg)?;
    if opts.verbose_stderr {
        eprintln!(
            "Sensitivity scan completed in {:.1}s",
            t_sens.elapsed().as_secs_f64()
        );
        plan.print_stderr();
    }
    Ok(Some(plan))
}

enum MoeLayerPackPlan<'a> {
    Mixed(&'a [ExpertDType]),
    Homogeneous { fmt: ExpertDType, use_mse: bool },
}

fn rtn_quantize_matrix_with_mse(
    w: &[f32],
    rows: usize,
    cols: usize,
    fmt: ExpertDType,
    use_mse: bool,
    dst: &mut [u8],
) {
    if fmt == ExpertDType::Q2G32 && !use_mse {
        dst.fill(0);
        let sc_off = q2_g32_scales_offset(rows, cols);
        let n_groups = cols / 32;
        let q_stride = cols / 4;
        let s_stride = n_groups * 2;
        let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
        let mut sc_tmp = vec![0u16; n_groups];
        for r in 0..rows {
            quantize_row_q2_g32(
                &w[r * cols..(r + 1) * cols],
                &mut qs_all[r * q_stride..(r + 1) * q_stride],
                &mut sc_tmp,
            );
            let sd = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
            for (g, &h) in sc_tmp.iter().enumerate() {
                sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
    } else {
        rtn_quantize_matrix_fmt(w, rows, cols, fmt, dst);
    }
}

/// Shared per-expert record packer for one MoE layer (`blk.L.exps_*` + optional `blk.L.exps_map`),
/// supporting both homogeneous and mixed `{Q2_G64, Q3_G32}` formats, with or without GPTQ calibration.
#[allow(clippy::too_many_arguments)]
fn pack_moe_layer_aegon_records<FL>(
    layer: usize,
    num_layers: usize,
    num_experts: usize,
    hs: usize,
    moe_inter: usize,
    exp_had: u32,
    exp_flags: u32,
    align_experts_4k: bool,
    plan: MoeLayerPackPlan<'_>,
    calib_ctx: Option<(&Path, &CalibMeta, &CalibSplit)>,
    do_calib_eval: bool,
    gptq_threads: usize,
    verbose: bool,
    chunk_buf: &mut [u8],
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
    load_expert_f32_rot: FL,
) -> Result<(Option<LayerCalibMetrics>, f64), PackError>
where
    FL: Fn(usize, &mut [f32], &mut [f32], &mut [f32]) -> Result<(), String> + Sync,
{
    let p = format!("blk.{layer}");
    match plan {
        MoeLayerPackPlan::Mixed(layer_dtypes) => {
            if layer_dtypes.len() != num_experts {
                return Err(PackError::Format(format!(
                    "layer {layer} mixed plan len {} != num_experts {num_experts}",
                    layer_dtypes.len()
                )));
            }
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

            let t_exp = Instant::now();
            let calib_layer = match calib_ctx {
                Some((calib_dir, calib_meta, _)) => Some(
                    CalibLayer::load(calib_dir, calib_meta, layer, exp_had, gptq_threads)
                        .map_err(PackError::Format)?,
                ),
                None => None,
            };
            let fit_tokens = calib_ctx.map(|(_, _, s)| s.fit_tokens).unwrap_or(0);
            let use_gptq = calib_layer.is_some() && fit_tokens > 0;
            let (u_gu_q2, u_gu_q3, fit_routes, eval_routes) = if let (Some(cl), Some((_, _, split))) =
                (calib_layer.as_ref(), calib_ctx)
                && use_gptq
            {
                let h_layer = compute_hessian(
                    &cl.x_rot[..split.fit_tokens * hs],
                    split.fit_tokens,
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
                let fr = cl.expert_routes(0, split.fit_tokens, num_experts);
                let er = if do_calib_eval {
                    Some(cl.expert_routes(split.eval_start, split.total_tokens, num_experts))
                } else {
                    None
                };
                (u_q2, u_q3, Some(fr), er)
            } else {
                (None, None, None, None)
            };

            let mut layer_metrics = LayerCalibMetrics {
                layer,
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
                let payload_bytes = fmt.record_bytes(hs, moe_inter);
                let stride = if align_experts_4k {
                    align_up(payload_bytes as u64, EXPERT_ALIGN) as usize
                } else {
                    payload_bytes
                };
                let fg_bytes = fmt.gate_bytes(hs, moe_inter);
                let fu_bytes = fg_bytes;
                let fd_bytes = fmt.down_bytes(hs, moe_inter);
                let tidx = writer
                    .begin_streaming_tensor_with_flags(
                        &fmt.tensor_name(layer),
                        fmt.dtype(),
                        &[eids_list.len() as u64, stride as u64],
                        exp_flags,
                    )
                    .map_err(PackError::Io)?;
                let max_slots = (chunk_buf.len() / stride).max(1);
                let chunk_n = gptq_threads.min(eids_list.len()).min(max_slots).max(1);
                let mut pos_i = 0usize;
                while pos_i < eids_list.len() {
                    let take = chunk_n.min(eids_list.len() - pos_i);
                    let slice = &mut chunk_buf[..take * stride];
                    slice.fill(0);
                    let calib_ref = calib_layer.as_ref();
                    let fr_ref = fit_routes.as_deref();
                    let er_ref = eval_routes.as_deref();
                    let load_ref = &load_expert_f32_rot;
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
                            s.spawn(move || {
                                let (g_sl, rest) = esl.split_at_mut(fg_bytes);
                                let (u_sl, rest2) = rest.split_at_mut(fu_bytes);
                                let d_sl = &mut rest2[..fd_bytes];
                                let res = (|| -> Result<LayerCalibMetrics, String> {
                                    let mut wg = vec![0.0f32; moe_inter * hs];
                                    let mut wu = vec![0.0f32; moe_inter * hs];
                                    let mut wd = vec![0.0f32; hs * moe_inter];
                                    load_ref(eid, &mut wg, &mut wu, &mut wd)?;
                                    if let (Some(u_gu), Some(fr), Some(cl)) =
                                        (u_gu_opt, fr_ref, calib_ref)
                                    {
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
                                            cl,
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
                            layer + 1,
                            num_layers,
                            packed_in_layer,
                            num_experts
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
                let mut map_bytes = vec![0u8; num_experts * 2];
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
                        &[num_experts as u64],
                        &map_bytes,
                    )
                    .map_err(PackError::Io)?;
            }

            let elapsed = if calib_ctx.is_some() {
                t_exp.elapsed().as_secs_f64()
            } else {
                0.0
            };
            if verbose && do_calib_eval && calib_ctx.is_some() {
                eprintln!(
                    "  [MIX L{:02} Q3={:>3}/Q2_64={:>3}] gate {:.5}->{:.5} | up {:.5}->{:.5} | down {:.5}->{:.5} | e2e {:.5}->{:.5} | cold={} ({:.1}s)",
                    layer,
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
                    elapsed
                );
            }
            let exps_total_elems = (num_experts as u64) * 3 * (hs as u64) * (moe_inter as u64);
            stats.trunk_elems += exps_total_elems;
            stats.trunk_bytes += layer_exp_bytes;
            Ok((calib_ctx.map(|_| layer_metrics), elapsed))
        }
        MoeLayerPackPlan::Homogeneous { fmt, use_mse } => {
            let payload_bytes = fmt.record_bytes(hs, moe_inter);
            let stride = if align_experts_4k {
                align_up(payload_bytes as u64, EXPERT_ALIGN) as usize
            } else {
                payload_bytes
            };
            let g_bytes = fmt.gate_bytes(hs, moe_inter);
            let u_bytes = g_bytes;
            let d_bytes = fmt.down_bytes(hs, moe_inter);
            let tidx = writer
                .begin_streaming_tensor_with_flags(
                    &fmt.tensor_name(layer),
                    fmt.dtype(),
                    &[num_experts as u64, stride as u64],
                    exp_flags,
                )
                .map_err(PackError::Io)?;
            let max_slots = (chunk_buf.len() / stride).max(1);
            let mut out_metrics: Option<LayerCalibMetrics> = None;
            let mut elapsed = 0.0f64;

            if let Some((calib_dir, calib_meta, calib_split)) = calib_ctx {
                let t_exp = Instant::now();
                let calib_layer =
                    CalibLayer::load(calib_dir, calib_meta, layer, exp_had, gptq_threads)
                        .map_err(PackError::Format)?;
                let h_layer = compute_hessian(
                    &calib_layer.x_rot[..calib_split.fit_tokens * hs],
                    calib_split.fit_tokens,
                    hs,
                    None,
                    gptq_threads,
                );
                let damp_gu = if fmt == ExpertDType::Q3G32 {
                    GPTQ_DAMP_Q3_GATE_UP
                } else {
                    GPTQ_DAMP_GATE_UP
                };
                let u_gu = compute_hinv_chol(&h_layer, hs, damp_gu);
                let fit_routes = calib_layer.expert_routes(0, calib_split.fit_tokens, num_experts);
                let eval_routes = if do_calib_eval {
                    Some(calib_layer.expert_routes(
                        calib_split.eval_start,
                        calib_split.total_tokens,
                        num_experts,
                    ))
                } else {
                    None
                };
                let mut layer_metrics = LayerCalibMetrics {
                    layer,
                    ..Default::default()
                };
                let chunk_n = gptq_threads.min(num_experts).min(max_slots).max(1);
                let mut e0 = 0usize;
                while e0 < num_experts {
                    let take = chunk_n.min(num_experts - e0);
                    let slice = &mut chunk_buf[..take * stride];
                    slice.fill(0);
                    let u_gu_ref = &u_gu;
                    let calib_ref = &calib_layer;
                    let fit_routes_ref = &fit_routes;
                    let eval_routes_ref = eval_routes.as_deref();
                    let fit_tokens = calib_split.fit_tokens;
                    let load_ref = &load_expert_f32_rot;
                    let first_err: Mutex<Option<String>> = Mutex::new(None);
                    let mut slot_metrics = vec![LayerCalibMetrics::default(); take];
                    std::thread::scope(|s| {
                        let mut rem = slice;
                        for (k, slot_m) in slot_metrics.iter_mut().enumerate() {
                            let (esl, next) = rem.split_at_mut(stride);
                            rem = next;
                            let eid = e0 + k;
                            let err_ref = &first_err;
                            s.spawn(move || {
                                let (g_sl, rest) = esl.split_at_mut(g_bytes);
                                let (u_sl, rest2) = rest.split_at_mut(u_bytes);
                                let d_sl = &mut rest2[..d_bytes];
                                let res = (|| -> Result<LayerCalibMetrics, String> {
                                    let mut wg = vec![0.0f32; moe_inter * hs];
                                    let mut wu = vec![0.0f32; moe_inter * hs];
                                    let mut wd = vec![0.0f32; hs * moe_inter];
                                    load_ref(eid, &mut wg, &mut wu, &mut wd)?;
                                    let ev = eval_routes_ref.map(|er| er[eid].as_slice());
                                    Ok(pack_expert_gptq_fmt(
                                        eid,
                                        hs,
                                        moe_inter,
                                        exp_had,
                                        fmt,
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
                    let chunk_bytes = take * stride;
                    writer
                        .write_tensor_chunk(tidx, &chunk_buf[..chunk_bytes])
                        .map_err(PackError::Io)?;
                    e0 += take;
                    tracker.advance(
                        chunk_bytes as u64,
                        format!(
                            "Packing layer {}/{} GPTQ experts ({}/{})",
                            layer + 1,
                            num_layers,
                            e0,
                            num_experts
                        ),
                    )?;
                }
                elapsed = t_exp.elapsed().as_secs_f64();
                if verbose && do_calib_eval {
                    eprintln!(
                        "  [GPTQ L{:02}] gate {:.5}->{:.5} | up {:.5}->{:.5} | down {:.5}->{:.5} | e2e {:.5}->{:.5} | cold={} ({:.1}s)",
                        layer,
                        layer_metrics.gate.rtn_rel(),
                        layer_metrics.gate.gptq_rel(),
                        layer_metrics.up.rtn_rel(),
                        layer_metrics.up.gptq_rel(),
                        layer_metrics.down.rtn_rel(),
                        layer_metrics.down.gptq_rel(),
                        layer_metrics.ffn_e2e.rtn_rel(),
                        layer_metrics.ffn_e2e.gptq_rel(),
                        layer_metrics.cold_experts,
                        elapsed
                    );
                }
                out_metrics = Some(layer_metrics);
            } else {
                let chunk_n = 8.min(num_experts).min(max_slots).max(1);
                let mut e0 = 0usize;
                while e0 < num_experts {
                    let take = chunk_n.min(num_experts - e0);
                    let slice = &mut chunk_buf[..take * stride];
                    slice.fill(0);
                    let load_ref = &load_expert_f32_rot;
                    let first_err: Mutex<Option<String>> = Mutex::new(None);
                    std::thread::scope(|s| {
                        let mut rem = slice;
                        for k in 0..take {
                            let (esl, next) = rem.split_at_mut(stride);
                            rem = next;
                            let eid = e0 + k;
                            let err_ref = &first_err;
                            s.spawn(move || {
                                let (g_sl, rest) = esl.split_at_mut(g_bytes);
                                let (u_sl, rest2) = rest.split_at_mut(u_bytes);
                                let d_sl = &mut rest2[..d_bytes];
                                let res = (|| -> Result<(), String> {
                                    let mut wg = vec![0.0f32; moe_inter * hs];
                                    let mut wu = vec![0.0f32; moe_inter * hs];
                                    let mut wd = vec![0.0f32; hs * moe_inter];
                                    load_ref(eid, &mut wg, &mut wu, &mut wd)?;
                                    rtn_quantize_matrix_with_mse(
                                        &wg, moe_inter, hs, fmt, use_mse, g_sl,
                                    );
                                    rtn_quantize_matrix_with_mse(
                                        &wu, moe_inter, hs, fmt, use_mse, u_sl,
                                    );
                                    rtn_quantize_matrix_with_mse(
                                        &wd, hs, moe_inter, fmt, use_mse, d_sl,
                                    );
                                    Ok(())
                                })();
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
                    let chunk_bytes = take * stride;
                    writer
                        .write_tensor_chunk(tidx, &chunk_buf[..chunk_bytes])
                        .map_err(PackError::Io)?;
                    e0 += take;
                    tracker.advance(
                        chunk_bytes as u64,
                        format!(
                            "Packing layer {}/{} experts ({}/{})",
                            layer + 1,
                            num_layers,
                            e0,
                            num_experts
                        ),
                    )?;
                }
            }
            let exps_total_bytes = (num_experts as u64) * (stride as u64);
            let exps_total_elems = (num_experts as u64) * 3 * (hs as u64) * (moe_inter as u64);
            match fmt {
                ExpertDType::Q2G64 => {
                    stats.q2_g64_tensors += 1;
                    stats.q2_g64_bytes += exps_total_bytes;
                }
                ExpertDType::Q2G32 => {
                    stats.q2_g32_tensors += 1;
                    stats.q2_g32_bytes += exps_total_bytes;
                }
                ExpertDType::Q3G32 => {
                    stats.q3_tensors += 1;
                    stats.q3_bytes += exps_total_bytes;
                }
                ExpertDType::Q4G32 => {
                    stats.q4_soa_tensors += 1;
                    stats.q4_soa_bytes += exps_total_bytes;
                }
            }
            if exp_had > 0 {
                stats.rotated_tensors += 1;
            }
            stats.trunk_elems += exps_total_elems;
            stats.trunk_bytes += exps_total_bytes;
            Ok((out_metrics, elapsed))
        }
    }
}

/// Emit calibration JSON report / stderr summary shared by Qwen4MoE and GqaDense-MoE packers.
fn emit_calib_report(
    calib_done_report: Option<CalibReport>,
    calib_applied_info: Option<(usize, f64)>,
    elapsed_secs: f64,
    opts: &PackOptions,
) -> Result<(), PackError> {
    if let Some(mut rep) = calib_done_report {
        rep.pack_secs = elapsed_secs;
        if opts.verbose_stderr || opts.calib_report.is_some() {
            rep.print_stderr();
        }
        if let Some(ref rep_path) = opts.calib_report {
            if let Some(parent) = rep_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    PackError::Io(format!("create_dir_all {}: {e}", parent.display()))
                })?;
            }
            std::fs::write(rep_path, rep.to_json())
                .map_err(|e| PackError::Io(format!("write {}: {e}", rep_path.display())))?;
            if opts.verbose_stderr {
                eprintln!("Wrote calibration report to {}", rep_path.display());
            }
        }
    } else if let Some((fit_tok, exp_secs)) = calib_applied_info
        && opts.verbose_stderr
    {
        eprintln!("GPTQ calibration applied (fit_tokens={fit_tok}, experts={exp_secs:.1}s)");
    }
    Ok(())
}

/// Estimate total on-disk bytes for routed MoE experts under `--moe-mixed <budget>`.
fn estimate_mixed_moe_expert_bytes(
    n_moe_layers: usize,
    num_experts: usize,
    hs: usize,
    moe_inter: usize,
    budget: f64,
    align_experts_4k: bool,
) -> Result<(u64, usize, usize), PackError> {
    if !budget.is_finite() || budget <= 0.0 {
        return Err(PackError::InvalidArg(format!(
            "invalid --moe-mixed budget {budget}"
        )));
    }
    let n_total = (n_moe_layers * num_experts) as u64;
    let b_q2g64 = ExpertDType::Q2G64.record_bytes(hs, moe_inter) as u64;
    let b_q2g32 = ExpertDType::Q2G32.record_bytes(hs, moe_inter) as u64;
    let b_q3g32 = ExpertDType::Q3G32.record_bytes(hs, moe_inter) as u64;
    let delta = b_q3g32 - b_q2g64;
    let uniform_q2g32 = n_total * b_q2g32;
    let budget_bytes = ((uniform_q2g32 as f64) * budget).round() as u64;
    let min_bytes = n_total * b_q2g64;
    let max_bytes = n_total * b_q3g32;
    if budget_bytes < min_bytes {
        return Err(PackError::InvalidArg(format!(
            "--moe-mixed budget {:.4}x ({budget_bytes} B) is smaller than all-Q2_G64 minimum ({min_bytes} B = {:.4}x)",
            budget,
            min_bytes as f64 / uniform_q2g32.max(1) as f64
        )));
    }
    let n_q3 = ((budget_bytes.min(max_bytes) - min_bytes) / delta) as usize;
    let n_q2 = (n_total as usize) - n_q3;
    let s_q2 = if align_experts_4k {
        align_up(b_q2g64, EXPERT_ALIGN)
    } else {
        b_q2g64
    };
    let s_q3 = if align_experts_4k {
        align_up(b_q3g32, EXPERT_ALIGN)
    } else {
        b_q3g32
    };
    let mut bytes = (n_q2 as u64) * s_q2 + (n_q3 as u64) * s_q3;
    if n_q2 > 0 && n_q3 > 0 {
        // Upper bound on blk.L.exps_map metadata across MoE layers.
        bytes += (n_moe_layers as u64) * (num_experts as u64) * 2;
    }
    Ok((bytes, n_q3, n_q2))
}

/// Validate an input `.gguf` or HF Qwen3.5 / Qwen4MoE / GqaDense safetensors folder and run the
/// exact header/size estimator without performing quantization or writing output files.
pub fn estimate_pack_plan(input: &Path, opts: &PackOptions) -> Result<PackPlanEstimate, PackError> {
    let meta = std::fs::metadata(input)
        .map_err(|e| PackError::Io(format!("stat {}: {e}", input.display())))?;
    if meta.is_dir() {
        let raw_cfg_bytes = std::fs::read(input.join("config.json"))
            .map_err(|e| PackError::Io(format!("read config.json: {e}")))?;
        let cfg_root = parse_json(&raw_cfg_bytes).map_err(PackError::Format)?;
        if HfSafetensorsSource::detect_qwen_hf_arch(&cfg_root).is_none() {
            let model_type = cfg_root.get("model_type").and_then(JsonValue::as_str);
            if matches!(
                model_type,
                Some(
                    "llama"
                        | "granite"
                        | "minicpm"
                        | "minicpm3"
                        | "minicpm5"
                        | "minicpm5_moe"
                        | "lfm2"
                        | "lfm2_moe"
                        | "lfm3"
                )
            ) {
                return estimate_hf_gqa_dense_plan(input, &cfg_root, opts);
            }
        }
    }
    let w = if meta.is_file() {
        let ws = WeightSource::open(input).map_err(|e| {
            if e.starts_with("open ") || e.starts_with("read header ") {
                PackError::Io(e)
            } else {
                PackError::Format(e)
            }
        })?;
        if !matches!(ws, WeightSource::Gguf(_)) {
            return Err(PackError::Format(format!(
                "input file is not a GGUF archive: {}",
                input.display()
            )));
        }
        ws
    } else if meta.is_dir() {
        WeightSource::open_hf_dir(input).map_err(|e| {
            if e.starts_with("read ") || e.starts_with("open ") || e.starts_with("mmap failed:") {
                PackError::Io(e)
            } else {
                PackError::Format(e)
            }
        })?
    } else {
        return Err(PackError::InvalidArg(format!(
            "input path is neither a file nor a directory: {}",
            input.display()
        )));
    };

    let arch = w.arch();
    let profile = opts.profile;
    let tok_bin = w.load_tokenizer().map_err(PackError::Format)?.to_bytes();
    let skipped = w.hf_source().map(|h| h.skipped_summary().clone());

    match arch {
        ModelArch::Qwen35 => {
            let cfg = w.load_qwen35_config().map_err(PackError::Format)?;
            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            let mut tensor_count = 2usize; // token_embd + output_norm
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_q4(&w, "output.weight");
                tensor_count += 1;
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                tensor_count += 2; // attn_norm + post_attention_norm
                if cfg.is_full_attention(l) {
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_q.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_k.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_v.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_output.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                    tensor_count += 6; // q, k, v, o, q_norm, k_norm
                } else {
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_qkv.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_gate.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_gguf_trunk(&w, &format!("{p}.ssm_out.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    tensor_count += 9; // qkv, gate, out, alpha, beta, conv1d, a, dt_bias, norm
                }
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_gate.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_up.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_down.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                tensor_count += 3;
            }
            Ok(PackPlanEstimate {
                arch,
                arch_id: ArchId::QwenDense,
                config_bytes: cfg.to_json_bytes(),
                tokenizer_bytes: tok_bin.len(),
                planned_tensor_count: tensor_count,
                estimated_payload_bytes: est_total,
                skipped,
            })
        }
        ModelArch::Qwen4Moe => {
            let cfg = w.load_qwen4_moe_config().map_err(PackError::Format)?;
            let hs = cfg.hidden_size;
            let moe_inter = cfg.moe_intermediate_size;
            let use_moe_g64 = opts.moe_q2_g64 && (hs % 64 == 0) && (moe_inter % 64 == 0);
            let exp_payload_bytes = if use_moe_g64 {
                ExpertDType::Q2G64.record_bytes(hs, moe_inter)
            } else {
                ExpertDType::Q2G32.record_bytes(hs, moe_inter)
            };
            let exp_stride = if opts.align_experts_4k {
                align_up(exp_payload_bytes as u64, EXPERT_ALIGN) as usize
            } else {
                exp_payload_bytes
            };
            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            let mut tensor_count = 4usize; // token_embd + output_hc_{norm,down,up}
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_q4(&w, "output.weight");
                tensor_count += 1;
            }
            est_total += est_gguf_q4(&w, "output_hc_down.weight");
            est_total += est_gguf_q4(&w, "output_hc_up.weight");
            if !cfg.ple_layers.is_empty() {
                est_total += est_gguf_rowpacked(&w, "per_layer_token_embd.weight");
                tensor_count += 1;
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
                tensor_count += 3;
                if cfg.is_recurrent(l) {
                    est_total += est_moe_trunk(&format!("{p}.attn_qkv_gate.weight"), l, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_moe_trunk(&format!("{p}.ssm_out.weight"), l, TrunkKind::SlidingOrDeltaNet);
                    tensor_count += 7;
                } else {
                    est_total += est_moe_trunk(&format!("{p}.attn_q.weight"), l, TrunkKind::FullAttnQk);
                    est_total += est_moe_trunk(&format!("{p}.attn_k.weight"), l, TrunkKind::FullAttnQk);
                    est_total += est_moe_trunk(&format!("{p}.attn_v.weight"), l, TrunkKind::FullAttnVo);
                    est_total += est_moe_trunk(&format!("{p}.attn_output.weight"), l, TrunkKind::FullAttnVo);
                    tensor_count += 6;
                }
                est_total += est_gguf_q4(&w, &format!("{p}.hc_ffn_down_inject.weight"));
                est_total += est_gguf_q4(&w, &format!("{p}.hc_ffn_up.weight"));
                est_total += est_moe_trunk(&format!("{p}.ffn_gate_shexp.weight"), l, TrunkKind::SharedExpert);
                est_total += est_moe_trunk(&format!("{p}.ffn_up_shexp.weight"), l, TrunkKind::SharedExpert);
                est_total += est_moe_trunk(&format!("{p}.ffn_down_shexp.weight"), l, TrunkKind::SharedExpert);
                tensor_count += 8; // hc_ffn(3) + gate_inp(2) + shexp(3)
                if cfg.has_ple(l) {
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_key.weight"));
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_value.weight"));
                    tensor_count += 6;
                }
                if let Some(budget) = opts.moe_mixed_budget {
                    let uniform_q2g32 =
                        (cfg.num_experts as u64) * (ExpertDType::Q2G32.record_bytes(hs, moe_inter) as u64);
                    est_total += ((uniform_q2g32 as f64) * budget).round() as u64;
                    tensor_count += 3; // upper bound: exps_q2g64 + exps_q3g32 + exps_map
                } else {
                    est_total += (cfg.num_experts as u64) * (exp_stride as u64);
                    tensor_count += 1;
                }
            }
            Ok(PackPlanEstimate {
                arch,
                arch_id: ArchId::QwenMoE,
                config_bytes: cfg.to_json_bytes(),
                tokenizer_bytes: tok_bin.len(),
                planned_tensor_count: tensor_count,
                estimated_payload_bytes: est_total,
                skipped,
            })
        }
        other => Err(PackError::Format(format!(
            "estimate_pack_plan supports Qwen35 and Qwen4Moe (got {other:?})"
        ))),
    }
}

fn pack_from_gguf(
    gguf_path: &Path,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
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
    pack_from_weight_source(w, gguf_path, vision, out_path, opts, tracker)
}

fn pack_from_weight_source(
    w: WeightSource,
    src_path: &Path,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let t0 = Instant::now();
    let profile = opts.profile;
    if opts.trunk_gptq || opts.trunk_had_log2 > 0 || opts.copy_experts_from.is_some() {
        return Err(PackError::InvalidArg(
            "--trunk-gptq, --trunk-hadamard-block, and --copy-experts-from are only supported for HF GqaDense/MiniCPM5-MoE models"
                .into(),
        ));
    }
    if profile == PackProfile::Bf16 {
        return Err(PackError::InvalidArg(
            "bf16 profile is only supported for HF safetensors llama/granite models".into(),
        ));
    }
    let use_mse_q4 = opts.effective_mse_q4();
    let eff_had = opts.effective_had_log2();
    let verbose = opts.verbose_stderr;

    let arch = w.arch();
    let tok = w.load_tokenizer().map_err(PackError::Format)?;
    let tok_bin = tok.to_bytes();
    let mut stats = PackStats::default();
    if verbose {
        if let Some(hf) = w.hf_source() {
            let sk = hf.skipped_summary();
            eprintln!(
                "Opened HF safetensors {:?} ({} shards, {} tensors; skipped: vision={}, mtp={}, indexer={}, ple_meta={}) (arch={:?}, profile={}, mse_q4={}, had_block={}, tokenizer={:.2} MB)",
                src_path.file_name().unwrap_or_default(),
                hf.num_shards(),
                hf.total_safetensors_tensors(),
                sk.vision_tensors,
                sk.mtp_tensors,
                sk.indexer_tensors,
                sk.ple_meta_tensors,
                arch,
                profile.as_str(),
                use_mse_q4,
                if eff_had > 0 { 1usize << eff_had } else { 0 },
                tok_bin.len() as f64 / (1024.0 * 1024.0)
            );
        } else {
            eprintln!(
                "Opened GGUF {:?} (arch={:?}, profile={}, mse_q4={}, had_block={}, tokenizer={:.2} MB)",
                src_path.file_name().unwrap_or_default(),
                arch,
                profile.as_str(),
                use_mse_q4,
                if eff_had > 0 { 1usize << eff_had } else { 0 },
                tok_bin.len() as f64 / (1024.0 * 1024.0)
            );
        }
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
        ModelArch::GqaDense => {
            return Err(PackError::Format(
                "GQA dense models are packed from their Hugging Face safetensors folder".into(),
            ));
        }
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
            pack_gguf_q4_rowpacked_streaming(&w, "embed", use_mse_q4, verbose, &mut writer, &mut stats, tracker)?;
            if cfg.hidden_size_per_layer_input > 0 {
                pack_gguf_q4_rowpacked_streaming(&w, "ple", use_mse_q4, verbose, &mut writer, &mut stats, tracker)?;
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
                use_mse_q4,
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
            let exp_fmt = if use_moe_g64 {
                ExpertDType::Q2G64
            } else {
                ExpertDType::Q2G32
            };
            let exp_payload_bytes = exp_fmt.record_bytes(hs, moe_inter);
            let exp_stride = if opts.align_experts_4k {
                align_up(exp_payload_bytes as u64, EXPERT_ALIGN) as usize
            } else {
                exp_payload_bytes
            };
            let exp_had = profile.trunk_group_had_log2(eff_had, &[hs, moe_inter]);
            let exp_flags = exp_had
                | if opts.align_experts_4k {
                    TENSOR_FLAG_EXPERT_ALIGN_4K
                } else {
                    0
                };
            let exp_use_mse = profile == PackProfile::Q2M || use_moe_g64;
            let gptq_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .max(1);

            let dequant_gguf_matrix_rot_into =
                |view: TensorView<'_>,
                 expected_rows: usize,
                 expected_cols: usize,
                 had_log2: u32,
                 dst: &mut [f32]|
                 -> Result<(), String> {
                    let (ggml_type, bytes, rows, cols) = match view {
                        TensorView::Gguf {
                            ggml_type,
                            bytes,
                            rows,
                            cols,
                        } => (ggml_type, bytes, rows, cols),
                        _ => return Err("expected GGUF expert matrix".into()),
                    };
                    if rows != expected_rows || cols != expected_cols {
                        return Err(format!(
                            "expert matrix shape mismatch: got [{rows}, {cols}], expected [{expected_rows}, {expected_cols}]"
                        ));
                    }
                    let row_in = ggml_type.row_bytes(cols)?;
                    for r in 0..rows {
                        let row = &mut dst[r * cols..(r + 1) * cols];
                        dequantize_gguf_row(
                            ggml_type,
                            &bytes[r * row_in..(r + 1) * row_in],
                            row,
                        )?;
                        if had_log2 > 0 {
                            fwht_inplace(row, had_log2);
                        }
                    }
                    Ok(())
                };

            // Stage 3 Pass 1: per-expert sensitivity + SuMoE S_max + shrunk knapsack allocation.
            let calib_ctx_ref = calib_ctx.as_ref().map(|(d, m, s)| (*d, m, s));
            let mixed_plan: Option<MixedAllocPlan> = plan_moe_mixed_alloc(
                0,
                cfg.num_hidden_layers,
                cfg.num_experts,
                hs,
                moe_inter,
                exp_had,
                opts,
                calib_ctx_ref,
                gptq_threads,
                tracker,
                |layer, eid, wg, wu, wd| {
                    let p = format!("blk.{layer}");
                    dequant_gguf_matrix_rot_into(
                        w.expert_matrix(&format!("{p}.ffn_gate_exps.weight"), eid)?,
                        moe_inter,
                        hs,
                        exp_had,
                        wg,
                    )?;
                    dequant_gguf_matrix_rot_into(
                        w.expert_matrix(&format!("{p}.ffn_up_exps.weight"), eid)?,
                        moe_inter,
                        hs,
                        exp_had,
                        wu,
                    )?;
                    dequant_gguf_matrix_rot_into(
                        w.expert_matrix(&format!("{p}.ffn_down_exps.weight"), eid)?,
                        hs,
                        moe_inter,
                        exp_had,
                        wd,
                    )?;
                    Ok(())
                },
                |layer| w.release_layer_expert_pages(layer),
            )?;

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
                    if opts.align_experts_4k {
                        let q2_s = align_up(
                            ExpertDType::Q2G64.record_bytes(hs, moe_inter) as u64,
                            EXPERT_ALIGN,
                        );
                        let q3_s = align_up(
                            ExpertDType::Q3G32.record_bytes(hs, moe_inter) as u64,
                            EXPERT_ALIGN,
                        );
                        est_total += (plan.layers[l].q2g64_count as u64) * q2_s
                            + (plan.layers[l].q3_count as u64) * q3_s;
                    } else {
                        est_total += plan.layers[l].expert_bytes;
                    }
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
                use_mse_q4,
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
                    use_mse_q4,
                    verbose,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }

            let max_exp_stride = if mixed_plan.is_some() {
                let raw = ExpertDType::Q3G32.record_bytes(hs, moe_inter);
                if opts.align_experts_4k {
                    align_up(raw as u64, EXPERT_ALIGN) as usize
                } else {
                    raw
                }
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
                let layer_plan = match mixed_plan.as_ref() {
                    Some(plan) => MoeLayerPackPlan::Mixed(&plan.dtypes[l]),
                    None => MoeLayerPackPlan::Homogeneous {
                        fmt: exp_fmt,
                        use_mse: exp_use_mse,
                    },
                };
                let (lm_opt, exp_secs) = pack_moe_layer_aegon_records(
                    l,
                    cfg.num_hidden_layers,
                    cfg.num_experts,
                    hs,
                    moe_inter,
                    exp_had,
                    exp_flags,
                    opts.align_experts_4k,
                    layer_plan,
                    calib_ctx_ref,
                    do_calib_eval,
                    gptq_threads,
                    verbose,
                    &mut chunk_buf,
                    &mut writer,
                    &mut stats,
                    tracker,
                    |eid, wg, wu, wd| {
                        dequant_gguf_matrix_rot_into(
                            w.expert_matrix(&g_name, eid)?,
                            moe_inter,
                            hs,
                            exp_had,
                            wg,
                        )?;
                        dequant_gguf_matrix_rot_into(
                            w.expert_matrix(&u_name, eid)?,
                            moe_inter,
                            hs,
                            exp_had,
                            wu,
                        )?;
                        dequant_gguf_matrix_rot_into(
                            w.expert_matrix(&d_name, eid)?,
                            hs,
                            moe_inter,
                            exp_had,
                            wd,
                        )?;
                        Ok(())
                    },
                )?;
                gptq_experts_secs += exp_secs;
                if let Some(lm) = lm_opt {
                    calib_totals.accumulate(&lm);
                    calib_layer_reports.push(lm);
                }
                w.release_layer_expert_pages(l);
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
                        model: src_path.display().to_string(),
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

    emit_calib_report(calib_done_report, calib_applied_info, elapsed_secs, opts)?;

    if verbose {
        stats.print(profile, use_mse_q4, eff_had);
        eprintln!(
            "DONE: packed {} -> {} ({:.2} GB) in {:.1}s",
            src_path.display(),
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

/// Summary returned by [`repack_aegon_align_4k`].
#[derive(Debug, Clone)]
pub struct RepackSummary {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub total_tensors: usize,
    pub aligned_expert_tensors: usize,
    pub total_experts_verified: usize,
    pub elapsed_secs: f64,
}

fn is_packed_2d_expert_tensor(e: &TensorEntry) -> bool {
    e.ndim == 2
        && (e.name.ends_with(".exps_q2g64")
            || e.name.ends_with(".exps_q2g32")
            || e.name.ends_with(".exps_q3g32")
            || e.name.ends_with(".exps_q4g32"))
}

fn is_aligned_3d_expert_tensor(e: &TensorEntry) -> bool {
    if e.ndim != 3 || !e.name.ends_with("_exps.weight") {
        return false;
    }
    let n_exp = e.shape[0];
    n_exp > 0
        && e.data_size.is_multiple_of(n_exp)
        && (e.data_size / n_exp).is_multiple_of(EXPERT_ALIGN)
}

fn stream_copy_range(
    src: &mut File,
    src_off: u64,
    dst: &mut File,
    len: u64,
    buf: &mut [u8],
) -> Result<(), PackError> {
    src.seek(SeekFrom::Start(src_off))
        .map_err(|e| PackError::Io(format!("seek src {src_off}: {e}")))?;
    let mut rem = len;
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        src.read_exact(&mut buf[..take])
            .map_err(|e| PackError::Io(format!("read src ({take} B): {e}")))?;
        dst.write_all(&buf[..take])
            .map_err(|e| PackError::Io(format!("write dst ({take} B): {e}")))?;
        rem -= take as u64;
    }
    Ok(())
}

fn stream_write_zeros(dst: &mut File, mut count: u64, zero_buf: &[u8]) -> Result<(), PackError> {
    while count > 0 {
        let take = (count as usize).min(zero_buf.len());
        dst.write_all(&zero_buf[..take])
            .map_err(|e| PackError::Io(format!("write padding: {e}")))?;
        count -= take as u64;
    }
    Ok(())
}

fn stream_pad_to(dst: &mut File, cursor: u64, align: u64, zero_buf: &[u8]) -> Result<u64, PackError> {
    let target = align_up(cursor, align);
    if target > cursor {
        stream_write_zeros(dst, target - cursor, zero_buf)?;
    }
    Ok(target)
}

struct CompareBufs {
    a: Vec<u8>,
    b: Vec<u8>,
}

fn stream_compare_ranges(
    src: &mut File,
    src_off: u64,
    dst: &mut File,
    dst_off: u64,
    len: u64,
    bufs: &mut CompareBufs,
    label: &str,
) -> Result<(), PackError> {
    src.seek(SeekFrom::Start(src_off))
        .map_err(|e| PackError::Io(format!("verify seek src ({label}): {e}")))?;
    dst.seek(SeekFrom::Start(dst_off))
        .map_err(|e| PackError::Io(format!("verify seek dst ({label}): {e}")))?;
    let mut done = 0u64;
    let cap = bufs.a.len().min(bufs.b.len());
    while done < len {
        let take = ((len - done) as usize).min(cap);
        src.read_exact(&mut bufs.a[..take])
            .map_err(|e| PackError::Io(format!("verify read src ({label}): {e}")))?;
        dst.read_exact(&mut bufs.b[..take])
            .map_err(|e| PackError::Io(format!("verify read dst ({label}): {e}")))?;
        if bufs.a[..take] != bufs.b[..take] {
            return Err(PackError::Format(format!(
                "verification mismatch in {label} at byte offset {done}"
            )));
        }
        done += take as u64;
    }
    Ok(())
}

fn stream_verify_zeros(
    file: &mut File,
    off: u64,
    len: u64,
    buf: &mut [u8],
    label: &str,
) -> Result<(), PackError> {
    if len == 0 {
        return Ok(());
    }
    file.seek(SeekFrom::Start(off))
        .map_err(|e| PackError::Io(format!("verify zero-pad seek ({label}): {e}")))?;
    let mut rem = len;
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        file.read_exact(&mut buf[..take])
            .map_err(|e| PackError::Io(format!("verify zero-pad read ({label}): {e}")))?;
        if buf[..take].iter().any(|&b| b != 0) {
            return Err(PackError::Format(format!(
                "non-zero trailing padding byte in {label}"
            )));
        }
        rem -= take as u64;
    }
    Ok(())
}

fn read_aegon_header_and_entries(file: &mut File) -> Result<(RawFileHeader, Vec<TensorEntry>), PackError> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| PackError::Io(format!("seek header: {e}")))?;
    let mut hdr_buf = [0u8; HEADER_SIZE];
    file.read_exact(&mut hdr_buf)
        .map_err(|e| PackError::Io(format!("read header: {e}")))?;
    let header = RawFileHeader::decode(&hdr_buf).map_err(PackError::Format)?;

    let tbl_bytes = (header.tensor_count as usize)
        .checked_mul(TENSOR_ENTRY_SIZE)
        .ok_or_else(|| PackError::Format("tensor table size overflow".into()))?;
    let mut tbl = vec![0u8; tbl_bytes];
    file.seek(SeekFrom::Start(header.tensor_table_offset))
        .map_err(|e| PackError::Io(format!("seek tensor table: {e}")))?;
    file.read_exact(&mut tbl)
        .map_err(|e| PackError::Io(format!("read tensor table: {e}")))?;

    let mut entries = Vec::with_capacity(header.tensor_count as usize);
    for i in 0..header.tensor_count as usize {
        let off = i * TENSOR_ENTRY_SIZE;
        let arr: &[u8; TENSOR_ENTRY_SIZE] = tbl[off..off + TENSOR_ENTRY_SIZE].try_into().unwrap();
        entries.push(TensorEntry::decode(arr).map_err(PackError::Format)?);
    }
    Ok((header, entries))
}

/// Convert an existing `.aegon` v1 file to the 4 KiB-aligned MoE expert layout by streaming raw bytes
/// (no re-quantization, ~4 MiB peak RAM).
///
/// - Packed 2D expert tensors (`blk.{l}.exps_q2g64` / `blk.{l}.exps_q2g32`): aligned to a 4 KiB file
///   offset, with per-expert stride (`shape[1]`) padded up to a 4 KiB multiple with trailing zeros and
///   `TENSOR_FLAG_EXPERT_ALIGN_4K` set.
/// - 3D expert tensors (`*_exps.weight`) whose per-expert byte size is already a 4 KiB multiple
///   (e.g., MiniCPM5 / GqaDense-MoE): aligned to a 4 KiB file offset with `TENSOR_FLAG_EXPERT_ALIGN_4K`.
/// - All non-expert tensors, config JSON, and tokenizer bytes are copied byte-identically.
/// - When `verify` is true, streams back both files to verify every non-expert tensor, every expert's
///   payload bytes, trailing zero padding, and 4 KiB alignment before atomically renaming `<dst>.tmp`.
pub fn repack_aegon_align_4k(
    src_path: &Path,
    dst_path: &Path,
    verify: bool,
    verbose: bool,
) -> Result<RepackSummary, PackError> {
    if src_path.as_os_str().is_empty() || dst_path.as_os_str().is_empty() {
        return Err(PackError::InvalidArg("input and output paths must not be empty".into()));
    }
    if src_path == dst_path {
        return Err(PackError::InvalidArg(
            "repack input and output paths must differ (never overwrite source in place)".into(),
        ));
    }
    if let (Ok(sc), Ok(dc)) = (std::fs::canonicalize(src_path), std::fs::canonicalize(dst_path))
        && sc == dc
    {
        return Err(PackError::InvalidArg(
            "repack input and output resolve to the same file".into(),
        ));
    }

    let t0 = Instant::now();
    let input_bytes = std::fs::metadata(src_path)
        .map_err(|e| PackError::Io(format!("stat {}: {e}", src_path.display())))?
        .len();
    let mut src_file = File::open(src_path)
        .map_err(|e| PackError::Io(format!("open {}: {e}", src_path.display())))?;
    let (src_hdr, src_entries) = read_aegon_header_and_entries(&mut src_file)?;

    let tmp_path = tmp_path_for(dst_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());

    const COPY_BUF_BYTES: usize = 4 * 1024 * 1024;
    let mut copy_buf = vec![0u8; COPY_BUF_BYTES];
    let zero_buf = vec![0u8; 64 * 1024];

    let mut dst_entries = Vec::with_capacity(src_entries.len());
    let mut aligned_expert_tensors = 0usize;

    {
        let mut dst_file = File::create(&tmp_path)
            .map_err(|e| PackError::Io(format!("create {}: {e}", tmp_path.display())))?;
        dst_file
            .write_all(&[0u8; HEADER_SIZE])
            .map_err(|e| PackError::Io(format!("write header placeholder: {e}")))?;
        let mut cursor = HEADER_SIZE as u64;

        let config_offset = cursor;
        stream_copy_range(
            &mut src_file,
            src_hdr.config_offset,
            &mut dst_file,
            src_hdr.config_len,
            &mut copy_buf,
        )?;
        cursor += src_hdr.config_len;
        cursor = stream_pad_to(&mut dst_file, cursor, DATA_ALIGN, &zero_buf)?;

        let tokenizer_offset = cursor;
        stream_copy_range(
            &mut src_file,
            src_hdr.tokenizer_offset,
            &mut dst_file,
            src_hdr.tokenizer_len,
            &mut copy_buf,
        )?;
        cursor += src_hdr.tokenizer_len;
        cursor = stream_pad_to(&mut dst_file, cursor, DATA_ALIGN, &zero_buf)?;

        for (ti, e) in src_entries.iter().enumerate() {
            if is_packed_2d_expert_tensor(e) {
                let n_exp = e.shape[0];
                let src_stride = e.shape[1];
                if n_exp.checked_mul(src_stride) != Some(e.data_size) {
                    return Err(PackError::Format(format!(
                        "tensor '{}': data_size {} != shape[0] ({}) * shape[1] ({})",
                        e.name, e.data_size, n_exp, src_stride
                    )));
                }
                cursor = stream_pad_to(&mut dst_file, cursor, EXPERT_ALIGN, &zero_buf)?;
                let dst_offset = cursor;
                let dst_stride = align_up(src_stride, EXPERT_ALIGN);
                let pad_per_exp = dst_stride - src_stride;

                if pad_per_exp == 0 {
                    stream_copy_range(&mut src_file, e.data_offset, &mut dst_file, e.data_size, &mut copy_buf)?;
                    cursor += e.data_size;
                } else {
                    for exp_idx in 0..n_exp {
                        let exp_src_off = e.data_offset + exp_idx * src_stride;
                        stream_copy_range(&mut src_file, exp_src_off, &mut dst_file, src_stride, &mut copy_buf)?;
                        stream_write_zeros(&mut dst_file, pad_per_exp, &zero_buf)?;
                        cursor += dst_stride;
                    }
                }

                let dst_size = n_exp
                    .checked_mul(dst_stride)
                    .ok_or_else(|| PackError::Format(format!("tensor '{}': dst size overflow", e.name)))?;
                dst_entries.push(TensorEntry {
                    name: e.name.clone(),
                    dtype: e.dtype,
                    ndim: e.ndim,
                    shape: [n_exp, dst_stride, 0, 0],
                    data_offset: dst_offset,
                    data_size: dst_size,
                    flags: e.flags | TENSOR_FLAG_EXPERT_ALIGN_4K,
                });
                aligned_expert_tensors += 1;
            } else if is_aligned_3d_expert_tensor(e) {
                cursor = stream_pad_to(&mut dst_file, cursor, EXPERT_ALIGN, &zero_buf)?;
                let dst_offset = cursor;
                stream_copy_range(&mut src_file, e.data_offset, &mut dst_file, e.data_size, &mut copy_buf)?;
                cursor += e.data_size;
                dst_entries.push(TensorEntry {
                    name: e.name.clone(),
                    dtype: e.dtype,
                    ndim: e.ndim,
                    shape: e.shape,
                    data_offset: dst_offset,
                    data_size: e.data_size,
                    flags: e.flags | TENSOR_FLAG_EXPERT_ALIGN_4K,
                });
                aligned_expert_tensors += 1;
            } else {
                let align = if e.is_expert_align_4k() {
                    EXPERT_ALIGN
                } else {
                    DATA_ALIGN
                };
                cursor = stream_pad_to(&mut dst_file, cursor, align, &zero_buf)?;
                let dst_offset = cursor;
                stream_copy_range(&mut src_file, e.data_offset, &mut dst_file, e.data_size, &mut copy_buf)?;
                cursor += e.data_size;
                dst_entries.push(TensorEntry {
                    name: e.name.clone(),
                    dtype: e.dtype,
                    ndim: e.ndim,
                    shape: e.shape,
                    data_offset: dst_offset,
                    data_size: e.data_size,
                    flags: e.flags,
                });
            }
            if verbose && ((ti + 1) % 64 == 0 || ti + 1 == src_entries.len()) {
                eprintln!(
                    "  Repacked {}/{} tensors ({:.1}s)",
                    ti + 1,
                    src_entries.len(),
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        cursor = stream_pad_to(&mut dst_file, cursor, DATA_ALIGN, &zero_buf)?;
        let tensor_table_offset = cursor;
        for entry in &dst_entries {
            dst_file
                .write_all(&entry.encode())
                .map_err(|e| PackError::Io(format!("write tensor entry: {e}")))?;
        }
        let dst_hdr = RawFileHeader {
            version: AEGON_VERSION,
            arch_id_raw: src_hdr.arch_id_raw,
            config_offset,
            config_len: src_hdr.config_len,
            tokenizer_offset,
            tokenizer_len: src_hdr.tokenizer_len,
            tensor_table_offset,
            tensor_count: dst_entries.len() as u32,
        };
        dst_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| PackError::Io(format!("seek header: {e}")))?;
        dst_file
            .write_all(&dst_hdr.encode())
            .map_err(|e| PackError::Io(format!("write header: {e}")))?;
        dst_file
            .flush()
            .map_err(|e| PackError::Io(format!("flush dst: {e}")))?;
    }

    let mut total_experts_verified = 0usize;
    if verify {
        if verbose {
            eprintln!("  Verifying repacked archive byte-for-byte...");
        }
        let mut dst_verify = File::open(&tmp_path)
            .map_err(|e| PackError::Io(format!("reopen {}: {e}", tmp_path.display())))?;
        let (dst_hdr, parsed_dst_entries) = read_aegon_header_and_entries(&mut dst_verify)?;
        if dst_hdr.arch_id_raw != src_hdr.arch_id_raw {
            return Err(PackError::Format("verify: arch_id mismatch".into()));
        }
        if dst_hdr.config_len != src_hdr.config_len || dst_hdr.tokenizer_len != src_hdr.tokenizer_len {
            return Err(PackError::Format("verify: metadata length mismatch".into()));
        }
        if parsed_dst_entries.len() != src_entries.len() {
            return Err(PackError::Format("verify: tensor count mismatch".into()));
        }

        let mut bufs = CompareBufs {
            a: vec![0u8; 2 * 1024 * 1024],
            b: vec![0u8; 2 * 1024 * 1024],
        };
        stream_compare_ranges(
            &mut src_file,
            src_hdr.config_offset,
            &mut dst_verify,
            dst_hdr.config_offset,
            src_hdr.config_len,
            &mut bufs,
            "config_json",
        )?;
        stream_compare_ranges(
            &mut src_file,
            src_hdr.tokenizer_offset,
            &mut dst_verify,
            dst_hdr.tokenizer_offset,
            src_hdr.tokenizer_len,
            &mut bufs,
            "tokenizer_json",
        )?;

        for (se, de) in src_entries.iter().zip(parsed_dst_entries.iter()) {
            if se.name != de.name || se.dtype != de.dtype || se.ndim != de.ndim {
                return Err(PackError::Format(format!(
                    "verify: tensor header mismatch for '{}'",
                    se.name
                )));
            }
            if is_packed_2d_expert_tensor(se) {
                if !de.is_expert_align_4k()
                    || de.data_offset % EXPERT_ALIGN != 0
                    || de.shape[1] % EXPERT_ALIGN != 0
                {
                    return Err(PackError::Format(format!(
                        "verify: '{}' is not 4 KiB-aligned (off={}, stride={}, flags=0x{:x})",
                        de.name, de.data_offset, de.shape[1], de.flags
                    )));
                }
                let n_exp = se.shape[0];
                let src_stride = se.shape[1];
                let dst_stride = de.shape[1];
                if de.shape[0] != n_exp || dst_stride < src_stride {
                    return Err(PackError::Format(format!(
                        "verify: '{}' shape mismatch",
                        de.name
                    )));
                }
                let pad_len = dst_stride - src_stride;
                for exp_idx in 0..n_exp {
                    let s_off = se.data_offset + exp_idx * src_stride;
                    let d_off = de.data_offset + exp_idx * dst_stride;
                    if d_off % EXPERT_ALIGN != 0 {
                        return Err(PackError::Format(format!(
                            "verify: '{}' expert {exp_idx} offset {d_off} not 4 KiB-aligned",
                            de.name
                        )));
                    }
                    stream_compare_ranges(
                        &mut src_file,
                        s_off,
                        &mut dst_verify,
                        d_off,
                        src_stride,
                        &mut bufs,
                        &format!("{}[{exp_idx}]", de.name),
                    )?;
                    stream_verify_zeros(
                        &mut dst_verify,
                        d_off + src_stride,
                        pad_len,
                        &mut bufs.b,
                        &format!("{}[{exp_idx}].pad", de.name),
                    )?;
                    total_experts_verified += 1;
                }
            } else if is_aligned_3d_expert_tensor(se) {
                let n_exp = de.shape[0];
                let per_exp = de.data_size / n_exp;
                if !de.is_expert_align_4k()
                    || de.data_offset % EXPERT_ALIGN != 0
                    || per_exp % EXPERT_ALIGN != 0
                {
                    return Err(PackError::Format(format!(
                        "verify: 3D expert '{}' not 4 KiB-aligned",
                        de.name
                    )));
                }
                stream_compare_ranges(
                    &mut src_file,
                    se.data_offset,
                    &mut dst_verify,
                    de.data_offset,
                    se.data_size,
                    &mut bufs,
                    &de.name,
                )?;
                total_experts_verified += n_exp as usize;
            } else {
                if se.shape != de.shape || se.flags != de.flags || se.data_size != de.data_size {
                    return Err(PackError::Format(format!(
                        "verify: non-expert tensor '{}' metadata changed",
                        se.name
                    )));
                }
                stream_compare_ranges(
                    &mut src_file,
                    se.data_offset,
                    &mut dst_verify,
                    de.data_offset,
                    se.data_size,
                    &mut bufs,
                    &de.name,
                )?;
            }
        }
    }

    std::fs::rename(&tmp_path, dst_path).map_err(|e| {
        PackError::Io(format!("rename {} -> {}: {e}", tmp_path.display(), dst_path.display()))
    })?;
    guard.disarm();
    let output_bytes = std::fs::metadata(dst_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();

    if verbose {
        let delta = output_bytes as i64 - input_bytes as i64;
        let pct = if input_bytes > 0 {
            (delta as f64 / input_bytes as f64) * 100.0
        } else {
            0.0
        };
        eprintln!(
            "DONE: repacked {} ({} B) -> {} ({} B, {:+} B / {:+.3}%), {} expert tensors aligned ({} experts verified={verify}) in {:.1}s",
            src_path.display(),
            input_bytes,
            dst_path.display(),
            output_bytes,
            delta,
            pct,
            aligned_expert_tensors,
            total_experts_verified,
            elapsed_secs
        );
    }

    Ok(RepackSummary {
        input_bytes,
        output_bytes,
        total_tensors: dst_entries.len(),
        aligned_expert_tensors,
        total_experts_verified,
        elapsed_secs,
    })
}

// ---------------------------------------------------------------------------
// Sharded Safetensors reader & HF GqaDense (Llama / Granite) packer
// ---------------------------------------------------------------------------

struct StShardSet {
    files: Vec<File>,
    tensors: HashMap<String, (usize, StTensorInfo)>,
}

impl StShardSet {
    fn open(model_dir: &Path) -> Result<Self, PackError> {
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let idx_bytes = std::fs::read(&index_path)
                .map_err(|e| PackError::Io(format!("read {}: {e}", index_path.display())))?;
            let idx_root = parse_json(&idx_bytes).map_err(PackError::Format)?;
            let weight_map = idx_root
                .get("weight_map")
                .and_then(JsonValue::as_obj)
                .ok_or_else(|| {
                    PackError::Format("model.safetensors.index.json missing weight_map".into())
                })?;
            let mut shard_names: Vec<String> = weight_map
                .values()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            shard_names.sort();
            shard_names.dedup();
            if shard_names.is_empty() {
                return Err(PackError::Format(
                    "model.safetensors.index.json weight_map is empty".into(),
                ));
            }
            let mut files = Vec::with_capacity(shard_names.len());
            let mut shard_idx_by_name: HashMap<String, usize> =
                HashMap::with_capacity(shard_names.len());
            let mut shard_maps: Vec<HashMap<String, StTensorInfo>> =
                Vec::with_capacity(shard_names.len());
            for (sidx, fname) in shard_names.iter().enumerate() {
                let spath = model_dir.join(fname);
                let mut f = File::open(&spath)
                    .map_err(|e| PackError::Io(format!("open {}: {e}", spath.display())))?;
                let (_, smap) = parse_safetensors_header(&mut f)?;
                shard_idx_by_name.insert(fname.clone(), sidx);
                files.push(f);
                shard_maps.push(smap);
            }
            let mut tensors = HashMap::with_capacity(weight_map.len());
            for (tname, fval) in weight_map {
                let fname = fval.as_str().ok_or_else(|| {
                    PackError::Format(format!("non-string shard name for '{tname}'"))
                })?;
                let sidx = shard_idx_by_name[fname];
                let info = shard_maps[sidx].remove(tname).ok_or_else(|| {
                    PackError::Format(format!(
                        "tensor '{tname}' listed in index under '{fname}' not found in shard header"
                    ))
                })?;
                tensors.insert(tname.clone(), (sidx, info));
            }
            return Ok(Self { files, tensors });
        }

        let single = if model_dir.join("model.safetensors").exists() {
            model_dir.join("model.safetensors")
        } else if model_dir.join("model-00000-of-00001.safetensors").exists() {
            model_dir.join("model-00000-of-00001.safetensors")
        } else {
            return Err(PackError::Io(format!(
                "no model.safetensors.index.json, model.safetensors, or model-00000-of-00001.safetensors in {}",
                model_dir.display()
            )));
        };
        let mut f = File::open(&single)
            .map_err(|e| PackError::Io(format!("open {}: {e}", single.display())))?;
        let (_, smap) = parse_safetensors_header(&mut f)?;
        let tensors = smap.into_iter().map(|(k, v)| (k, (0usize, v))).collect();
        Ok(Self {
            files: vec![f],
            tensors,
        })
    }

    fn info(&self, name: &str) -> Result<&StTensorInfo, PackError> {
        self.tensors
            .get(name)
            .map(|(_, info)| info)
            .ok_or_else(|| PackError::Format(format!("missing tensor {name}")))
    }

    fn cols(&self, name: &str) -> Result<usize, PackError> {
        let info = self.info(name)?;
        info.shape
            .get(1)
            .copied()
            .map(|v| v as usize)
            .ok_or_else(|| PackError::Format(format!("expected 2D matrix for {name}")))
    }

    fn file_and_info_mut(&mut self, name: &str) -> Result<(&mut File, &StTensorInfo), PackError> {
        let (sidx, info) = self
            .tensors
            .get(name)
            .ok_or_else(|| PackError::Format(format!("missing tensor {name}")))?;
        Ok((&mut self.files[*sidx], info))
    }

    fn read_matrix_f32_rot(
        &self,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
        had_log2: u32,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let (sidx, info) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if info.shape.len() != 2
            || info.shape[0] as usize != expected_rows
            || info.shape[1] as usize != expected_cols
        {
            return Err(format!(
                "expert tensor '{name}' shape {:?} != [{expected_rows}, {expected_cols}]",
                info.shape
            ));
        }
        let n_bytes = (info.data_end - info.data_start) as usize;
        let mut raw = vec![0u8; n_bytes];
        let file = &self.files[*sidx];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut done = 0usize;
            while done < n_bytes {
                let n = file
                    .read_at(&mut raw[done..], info.data_start + done as u64)
                    .map_err(|e| format!("pread {name}: {e}"))?;
                if n == 0 {
                    return Err(format!("unexpected EOF reading {name}"));
                }
                done += n;
            }
        }
        #[cfg(not(unix))]
        {
            let mut dup = file.try_clone().map_err(|e| format!("clone {name}: {e}"))?;
            dup.seek(SeekFrom::Start(info.data_start))
                .map_err(|e| format!("seek {name}: {e}"))?;
            dup.read_exact(&mut raw)
                .map_err(|e| format!("read {name}: {e}"))?;
        }
        let row_raw_bytes = expected_cols * elem_size(&info.dtype);
        for r in 0..expected_rows {
            let row = &mut dst[r * expected_cols..(r + 1) * expected_cols];
            decode_raw_to_f32(
                &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                &info.dtype,
                row,
            )?;
            if had_log2 > 0 {
                fwht_inplace(row, had_log2);
            }
        }
        Ok(())
    }

    fn est_matrix_bytes(
        &self,
        name: &str,
        profile: PackProfile,
        layer: usize,
        num_layers: usize,
        kind: TrunkKind,
    ) -> u64 {
        self.tensors
            .get(name)
            .filter(|(_, i)| i.shape.len() == 2)
            .map(|(_, i)| {
                let r = i.shape[0] as usize;
                let c = i.shape[1] as usize;
                quant_total_bytes(profile.trunk_quant(layer, num_layers, kind, c), r, c)
            })
            .unwrap_or(0)
    }
}

fn push_u32_or_list(v: &JsonValue, out: &mut Vec<u32>) {
    if let Some(u) = v.as_u64() {
        let id = u as u32;
        if !out.contains(&id) {
            out.push(id);
        }
    } else if let Some(arr) = v.as_arr() {
        for item in arr {
            if let Some(u) = item.as_u64() {
                let id = u as u32;
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
    }
}

fn check_unit_multiplier(root: &JsonValue, key: &str) -> Result<(), PackError> {
    if let Some(v) = root.get(key) {
        if !matches!(v, JsonValue::Null) {
            let f = v.as_f64().ok_or_else(|| {
                PackError::Format(format!("config.json '{key}' must be a number"))
            })?;
            if (f - 1.0).abs() > 1e-6 {
                return Err(PackError::Format(format!(
                    "unsupported {key}={f} (only 1.0 is supported)"
                )));
            }
        }
    }
    Ok(())
}

fn parse_hf_gqa_dense_config(
    model_dir: &Path,
    root: &JsonValue,
) -> Result<(Qwen35Config, Option<u32>), PackError> {
    let model_type = root
        .get("model_type")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if !matches!(
        model_type,
        "llama" | "granite" | "minicpm5_moe" | "lfm3" | "lfm2_moe"
    ) {
        return Err(PackError::Format(format!(
            "unsupported model_type '{model_type}' for GqaDense packer"
        )));
    }
    let is_lfm3 = model_type == "lfm3";
    let is_lfm2_moe = model_type == "lfm2_moe";

    check_unit_multiplier(root, "embedding_multiplier")?;
    check_unit_multiplier(root, "residual_multiplier")?;
    check_unit_multiplier(root, "logits_scaling")?;

    for bias_key in ["attention_bias", "qkv_bias", "mlp_bias", "conv_bias"] {
        if root.get(bias_key).and_then(JsonValue::as_bool) == Some(true) {
            return Err(PackError::Format(format!(
                "unsupported {bias_key}=true (attention/MLP/conv biases are not supported)"
            )));
        }
    }

    if let Some(act) = root.get("hidden_act").and_then(JsonValue::as_str) {
        if act != "silu" {
            return Err(PackError::Format(format!(
                "unsupported hidden_act='{act}' (only 'silu' is supported)"
            )));
        }
    }

    if !is_lfm3 {
        if let Some(rp) = root.get("rope_parameters") {
            if !matches!(rp, JsonValue::Null) {
                let rt = rp
                    .get("rope_type")
                    .or_else(|| rp.get("type"))
                    .and_then(JsonValue::as_str);
                if let Some(rt) = rt {
                    if rt != "default" {
                        return Err(PackError::Format(format!(
                            "unsupported rope_parameters.rope_type='{rt}' (only 'default' is supported)"
                        )));
                    }
                }
                if let Some(prf) = rp.get("partial_rotary_factor").and_then(JsonValue::as_f64) {
                    if (prf - 1.0).abs() > 1e-6 {
                        return Err(PackError::Format(format!(
                            "unsupported rope_parameters.partial_rotary_factor={prf}"
                        )));
                    }
                }
            }
        }
    }

    if let Some(rs) = root.get("rope_scaling") {
        if !matches!(rs, JsonValue::Null) {
            let rt = rs
                .get("rope_type")
                .or_else(|| rs.get("type"))
                .and_then(JsonValue::as_str);
            if rt != Some("default") {
                return Err(PackError::Format(format!(
                    "unsupported rope_scaling (rope_type={rt:?}, only null or 'default' is supported)"
                )));
            }
        }
    }

    if let Some(prf) = root.get("partial_rotary_factor").and_then(JsonValue::as_f64) {
        if (prf - 1.0).abs() > 1e-6 {
            return Err(PackError::Format(format!(
                "unsupported partial_rotary_factor={prf} (only 1.0 is supported)"
            )));
        }
    }

    let req_usize = |k: &str| -> Result<usize, PackError> {
        root.get(k)
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| PackError::Format(format!("config.json missing '{k}'")))
    };
    let vocab_size = req_usize("vocab_size")?;
    let hidden_size = req_usize("hidden_size")?;
    let intermediate_size = req_usize("intermediate_size")?;
    let num_hidden_layers = req_usize("num_hidden_layers")?;
    let num_attention_heads = req_usize("num_attention_heads")?;
    let num_key_value_heads = root
        .get("num_key_value_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(num_attention_heads);
    if num_attention_heads == 0 || num_key_value_heads == 0 || num_attention_heads % num_key_value_heads != 0 {
        return Err(PackError::Format(format!(
            "invalid attention head counts: {num_attention_heads}/{num_key_value_heads}"
        )));
    }
    let head_dim = root
        .get("head_dim")
        .and_then(JsonValue::as_usize)
        .unwrap_or(hidden_size / num_attention_heads);
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(PackError::Format(format!("invalid head_dim={head_dim}")));
    }

    let rms_norm_eps = root
        .get("rms_norm_eps")
        .or_else(|| root.get("norm_eps"))
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .ok_or_else(|| PackError::Format("config.json missing 'rms_norm_eps'/'norm_eps'".into()))?;

    let (rotary_dim, rope_theta, sliding_window, sliding_rope_theta) = if is_lfm3 {
        let rp = root
            .get("rope_parameters")
            .ok_or_else(|| PackError::Format("lfm3 config.json missing 'rope_parameters'".into()))?;
        let check_sub_rope = |sub: &JsonValue, label: &str| -> Result<(f64, f64), PackError> {
            if let Some(rt) = sub
                .get("rope_type")
                .or_else(|| sub.get("type"))
                .and_then(JsonValue::as_str)
            {
                if rt != "default" {
                    return Err(PackError::Format(format!(
                        "unsupported lfm3 rope_parameters.{label}.rope_type='{rt}'"
                    )));
                }
            }
            let theta = sub
                .get("rope_theta")
                .and_then(JsonValue::as_f64)
                .ok_or_else(|| {
                    PackError::Format(format!("lfm3 rope_parameters.{label} missing 'rope_theta'"))
                })?;
            let prf = sub
                .get("partial_rotary_factor")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1.0);
            Ok((theta, prf))
        };
        let (full_theta, full_prf) = if let Some(fa) = rp.get("full_attention") {
            check_sub_rope(fa, "full_attention")?
        } else {
            check_sub_rope(rp, "rope_parameters")?
        };
        let (rdim, adj_theta) = if (full_prf - 1.0).abs() <= 1e-6 {
            (head_dim, full_theta as f32)
        } else {
            let rdim = (full_prf * head_dim as f64).round() as usize;
            if rdim == 0
                || rdim > head_dim
                || rdim % 2 != 0
                || ((rdim as f64 / head_dim as f64) - full_prf).abs() > 1e-6
            {
                return Err(PackError::Format(format!(
                    "unsupported lfm3 partial_rotary_factor={full_prf} for head_dim={head_dim}"
                )));
            }
            // Equivalent base for prefix partial RoPE after Q/K head-dim permutation:
            // full_theta^(2d / head_dim) == adj_theta^(2d / rotary_dim).
            let adj_theta = full_theta.powf(rdim as f64 / head_dim as f64) as f32;
            (rdim, adj_theta)
        };
        let (sw, sw_theta) = if let Some(sa) = rp.get("sliding_attention") {
            let (st, sprf) = check_sub_rope(sa, "sliding_attention")?;
            if (sprf - 1.0).abs() > 1e-6 {
                return Err(PackError::Format(format!(
                    "unsupported lfm3 sliding_attention partial_rotary_factor={sprf} (must be 1.0)"
                )));
            }
            let sw = root
                .get("sliding_window")
                .and_then(JsonValue::as_usize)
                .unwrap_or(0);
            (sw, st as f32)
        } else {
            (
                root.get("sliding_window")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0),
                0.0f32,
            )
        };
        (rdim, adj_theta, sw, sw_theta)
    } else {
        let theta = root
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .or_else(|| root.get("rope_theta").and_then(JsonValue::as_f64))
            .map(|v| v as f32)
            .ok_or_else(|| {
                PackError::Format(
                    "config.json missing 'rope_theta' (top-level or rope_parameters)".into(),
                )
            })?;
        (head_dim, theta, 0usize, 0.0f32)
    };

    let attention_scale = root
        .get("attention_multiplier")
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .unwrap_or_else(|| Qwen35Config::default_attention_scale(head_dim));

    let tie_word_embeddings = root
        .get("tie_word_embeddings")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let mut bos_id = root
        .get("bos_token_id")
        .and_then(JsonValue::as_u64)
        .map(|u| u as u32);
    let mut eos_token_ids: Vec<u32> = Vec::new();
    if let Some(v) = root.get("eos_token_id") {
        push_u32_or_list(v, &mut eos_token_ids);
    }
    if let Some(v) = root.get("eos_token_ids") {
        push_u32_or_list(v, &mut eos_token_ids);
    }

    let gen_cfg_path = model_dir.join("generation_config.json");
    if gen_cfg_path.exists() {
        let gen_bytes = std::fs::read(&gen_cfg_path)
            .map_err(|e| PackError::Io(format!("read generation_config.json: {e}")))?;
        let gen_root = parse_json(&gen_bytes).map_err(PackError::Format)?;
        if let Some(v) = gen_root.get("eos_token_id") {
            push_u32_or_list(v, &mut eos_token_ids);
        }
        if bos_id.is_none() {
            bos_id = gen_root
                .get("bos_token_id")
                .and_then(JsonValue::as_u64)
                .map(|u| u as u32);
        }
    }

    let parse_lfm_layer_kinds = |allow_sliding: bool| -> Result<Vec<DenseLayerKind>, PackError> {
        let arr = root
            .get("layer_types")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| PackError::Format("config.json missing 'layer_types' array".into()))?;
        if arr.len() != num_hidden_layers {
            return Err(PackError::Format(format!(
                "layer_types len {} != num_hidden_layers {num_hidden_layers}",
                arr.len()
            )));
        }
        let mut kinds = Vec::with_capacity(num_hidden_layers);
        for (idx, item) in arr.iter().enumerate() {
            match item.as_str() {
                Some("conv") => kinds.push(DenseLayerKind::ShortConv),
                Some("full_attention") => kinds.push(DenseLayerKind::FullAttn),
                Some("sliding_attention") if allow_sliding => {
                    kinds.push(DenseLayerKind::SlidingAttn);
                }
                other => {
                    return Err(PackError::Format(format!(
                        "unsupported layer_types[{idx}]={other:?} for {model_type}"
                    )));
                }
            }
        }
        Ok(kinds)
    };

    let (qk_norm, gated_attention, moe, conv_mix) = if model_type == "minicpm5_moe" {
        if root.get("use_gated_attention").and_then(JsonValue::as_bool) == Some(false) {
            return Err(PackError::Format(
                "unsupported use_gated_attention=false for minicpm5_moe".into(),
            ));
        }
        if let Some(v) = root.get("n_group").filter(|v| !matches!(v, JsonValue::Null)) {
            let ng = v.as_usize().ok_or_else(|| {
                PackError::Format("config.json 'n_group' must be a positive integer".into())
            })?;
            if ng != 1 {
                return Err(PackError::Format(format!(
                    "unsupported n_group={ng} for minicpm5_moe (only 1 is supported)"
                )));
            }
        }
        if let Some(v) = root.get("topk_group").filter(|v| !matches!(v, JsonValue::Null)) {
            let tg = v.as_usize().ok_or_else(|| {
                PackError::Format("config.json 'topk_group' must be a positive integer".into())
            })?;
            if tg != 1 {
                return Err(PackError::Format(format!(
                    "unsupported topk_group={tg} for minicpm5_moe (only 1 is supported)"
                )));
            }
        }
        if let Some(v) = root
            .get("norm_topk_prob")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            if v.as_bool() != Some(true) {
                return Err(PackError::Format(
                    "unsupported norm_topk_prob=false for minicpm5_moe (must be true)".into(),
                ));
            }
        }

        let num_experts = root
            .get("n_routed_experts")
            .or_else(|| root.get("num_local_experts"))
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                PackError::Format("config.json missing 'n_routed_experts'".into())
            })?;
        let top_k = req_usize("num_experts_per_tok")?;
        let expert_intermediate = req_usize("moe_intermediate_size")?;
        if num_experts == 0 || top_k == 0 || top_k > num_experts || expert_intermediate == 0 {
            return Err(PackError::Format(format!(
                "invalid minicpm5_moe expert dimensions: num_experts={num_experts} top_k={top_k} moe_intermediate_size={expert_intermediate}"
            )));
        }
        let n_shared_experts = match root
            .get("n_shared_experts")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            Some(v) => v.as_usize().ok_or_else(|| {
                PackError::Format("config.json 'n_shared_experts' must be an integer".into())
            })?,
            None => 1,
        };
        let shared_intermediate = n_shared_experts * expert_intermediate;

        let first_moe_layer = if let Some(lt) = root
            .get("mlp_layer_types")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            let arr = lt.as_arr().ok_or_else(|| {
                PackError::Format("config.json 'mlp_layer_types' must be an array".into())
            })?;
            if arr.len() != num_hidden_layers {
                return Err(PackError::Format(format!(
                    "mlp_layer_types len {} != num_hidden_layers {num_hidden_layers}",
                    arr.len()
                )));
            }
            let mut seen_sparse = false;
            let mut first = num_hidden_layers;
            for (idx, item) in arr.iter().enumerate() {
                match item.as_str() {
                    Some("dense") => {
                        if seen_sparse {
                            return Err(PackError::Format(format!(
                                "unsupported interleaved dense layer {idx} after sparse MoE layer"
                            )));
                        }
                    }
                    Some("sparse") => {
                        if !seen_sparse {
                            seen_sparse = true;
                            first = idx;
                        }
                    }
                    other => {
                        return Err(PackError::Format(format!(
                            "unsupported mlp_layer_types[{idx}]={other:?}"
                        )));
                    }
                }
            }
            if let Some(fk) = root
                .get("first_k_dense_replace")
                .and_then(JsonValue::as_usize)
            {
                if fk != first {
                    return Err(PackError::Format(format!(
                        "first_k_dense_replace={fk} disagrees with mlp_layer_types (first sparse={first})"
                    )));
                }
            }
            first
        } else {
            root.get("first_k_dense_replace")
                .and_then(JsonValue::as_usize)
                .unwrap_or(1)
        };
        if first_moe_layer > num_hidden_layers {
            return Err(PackError::Format(format!(
                "first_k_dense_replace={first_moe_layer} > num_hidden_layers={num_hidden_layers}"
            )));
        }

        let routed_scaling = root
            .get("routed_scaling_factor")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32)
            .unwrap_or(3.66);

        (
            false,
            true,
            Some(MoeFfnConfig {
                num_experts,
                top_k,
                expert_intermediate,
                shared_intermediate,
                first_moe_layer,
                routed_scaling,
                norm_eps: 1e-20,
            }),
            None,
        )
    } else if is_lfm3 {
        let layer_kinds = parse_lfm_layer_kinds(true)?;
        let conv_kernel = req_usize("conv_L_cache")?;
        if conv_kernel < 2 {
            return Err(PackError::Format(format!(
                "invalid lfm3 conv_L_cache={conv_kernel} (must be >= 2)"
            )));
        }
        let has_sliding = layer_kinds.contains(&DenseLayerKind::SlidingAttn);
        if has_sliding && (sliding_window == 0 || sliding_rope_theta <= 0.0) {
            return Err(PackError::Format(format!(
                "lfm3 sliding_attention requires sliding_window > 0 and sliding_rope_theta > 0 (got {sliding_window}, {sliding_rope_theta})"
            )));
        }
        let sandwich_norm = root
            .get("use_sandwich_norm")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        (
            true,
            false,
            None,
            Some(ConvMixConfig {
                layer_kinds,
                conv_kernel,
                sandwich_norm,
                head_gate: true,
                sliding_window: if has_sliding { sliding_window } else { 0 },
                sliding_rope_theta: if has_sliding { sliding_rope_theta } else { 0.0 },
            }),
        )
    } else if is_lfm2_moe {
        let layer_kinds = parse_lfm_layer_kinds(false)?;
        let conv_kernel = req_usize("conv_L_cache")?;
        if conv_kernel < 2 {
            return Err(PackError::Format(format!(
                "invalid lfm2_moe conv_L_cache={conv_kernel} (must be >= 2)"
            )));
        }
        if root.get("use_sandwich_norm").and_then(JsonValue::as_bool) == Some(true) {
            return Err(PackError::Format(
                "unsupported use_sandwich_norm=true for lfm2_moe".into(),
            ));
        }
        if let Some(v) = root
            .get("norm_topk_prob")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            if v.as_bool() != Some(true) {
                return Err(PackError::Format(
                    "unsupported norm_topk_prob=false for lfm2_moe (must be true)".into(),
                ));
            }
        }
        let num_experts = req_usize("num_experts")?;
        let top_k = req_usize("num_experts_per_tok")?;
        let expert_intermediate = req_usize("moe_intermediate_size")?;
        if num_experts == 0 || top_k == 0 || top_k > num_experts || expert_intermediate == 0 {
            return Err(PackError::Format(format!(
                "invalid lfm2_moe expert dimensions: num_experts={num_experts} top_k={top_k} moe_intermediate_size={expert_intermediate}"
            )));
        }
        let first_moe_layer = root
            .get("num_dense_layers")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        if first_moe_layer > num_hidden_layers {
            return Err(PackError::Format(format!(
                "num_dense_layers={first_moe_layer} > num_hidden_layers={num_hidden_layers}"
            )));
        }
        let routed_scaling = root
            .get("routed_scaling_factor")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32)
            .unwrap_or(1.0);
        (
            true,
            false,
            Some(MoeFfnConfig {
                num_experts,
                top_k,
                expert_intermediate,
                shared_intermediate: 0,
                first_moe_layer,
                routed_scaling,
                norm_eps: 1e-6,
            }),
            Some(ConvMixConfig {
                layer_kinds,
                conv_kernel,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        )
    } else {
        (false, false, None, None)
    };

    let cfg = Qwen35Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        full_attention_interval: 1,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        mrope_sections: Qwen35Config::default_mrope_sections(rotary_dim),
        rope_theta,
        rms_norm_eps,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings,
        eos_token_ids,
        qk_norm,
        gated_attention,
        attention_scale,
        moe,
        conv_mix,
    };
    Ok((cfg, bos_id))
}

/// Permutation of head dimensions for LFM3 full-attention partial RoPE:
/// maps source `[0..r_half, half..half+r_half, r_half..half, half+r_half..head_dim]` to `[0..head_dim]`
/// so Aegon's prefix partial RoPE `(d, d + rotary_dim/2)` with `theta^(rotary_dim/head_dim)` is exact.
fn lfm3_rope_reorder_perm(head_dim: usize, rotary_dim: usize) -> Vec<usize> {
    let half = head_dim / 2;
    let r_half = rotary_dim / 2;
    let mut perm = Vec::with_capacity(head_dim);
    for d in 0..r_half {
        perm.push(d);
    }
    for d in half..half + r_half {
        perm.push(d);
    }
    for d in r_half..half {
        perm.push(d);
    }
    for d in half + r_half..head_dim {
        perm.push(d);
    }
    perm
}

fn pack_f32_permuted_info(
    st: &mut File,
    info: &StTensorInfo,
    perm: &[usize],
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let vals = read_tensor_f32(st, info)?;
    if vals.len() != perm.len() {
        return Err(PackError::Format(format!(
            "permuted F32 tensor '{dst_name}' len {} != perm len {}",
            vals.len(),
            perm.len()
        )));
    }
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &src_idx in perm {
        bytes.extend_from_slice(&vals[src_idx].to_le_bytes());
    }
    let len = bytes.len() as u64;
    stats.f32_tensors += 1;
    stats.f32_bytes += len;
    writer
        .add_tensor(dst_name, DType::F32, &info.shape, &bytes)
        .map_err(PackError::Io)?;
    Ok(len)
}

#[allow(clippy::too_many_arguments)]
fn pack_st_matrix_reordered_heads_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    head_dim: usize,
    perm: &[usize],
    dst_name: &str,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    if rows % head_dim != 0 || perm.len() != head_dim {
        return Err(PackError::Format(format!(
            "cannot reorder heads for '{src_name}': rows={rows} head_dim={head_dim}"
        )));
    }
    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    st.read_exact(&mut raw)
        .map_err(|e| PackError::Io(e.to_string()))?;

    let row_bytes = cols * elem_size(&info.dtype);
    let mut reordered = vec![0u8; n_bytes];
    let n_heads = rows / head_dim;
    for h in 0..n_heads {
        for (dst_d, &src_d) in perm.iter().enumerate() {
            let sr = h * head_dim + src_d;
            let dr = h * head_dim + dst_d;
            reordered[dr * row_bytes..(dr + 1) * row_bytes]
                .copy_from_slice(&raw[sr * row_bytes..(sr + 1) * row_bytes]);
        }
    }

    let dtype = matrix_quant_to_dtype(quant);
    let total_bytes = quant_total_bytes(quant, rows, cols) as usize;
    let mut out = vec![0u8; total_bytes];
    encode_st_matrix_into(
        &reordered,
        &info.dtype,
        rows,
        cols,
        quant,
        had_log2,
        use_mse_q4,
        &mut out,
    )
    .map_err(PackError::Format)?;

    writer
        .add_tensor_with_flags(dst_name, dtype, &[rows as u64, cols as u64], had_log2, &out)
        .map_err(PackError::Io)?;
    let len = out.len() as u64;
    match quant {
        MatrixQuant::Bf16 => {
            stats.bf16_tensors += 1;
            stats.bf16_bytes += len;
        }
        MatrixQuant::Q4G32 => {
            stats.q4_soa_tensors += 1;
            stats.q4_soa_bytes += len;
        }
        MatrixQuant::Q3G32 => {
            stats.q3_tensors += 1;
            stats.q3_bytes += len;
        }
        MatrixQuant::Q2G32 => {
            stats.q2_g32_tensors += 1;
            stats.q2_g32_bytes += len;
        }
        MatrixQuant::Q2G64 => {
            stats.q2_g64_tensors += 1;
            stats.q2_g64_bytes += len;
        }
    }
    if had_log2 > 0 {
        stats.rotated_tensors += 1;
    }
    stats.record_trunk(rows, cols, len);
    Ok(len)
}

fn moe_expert_quant_and_had(
    profile: PackProfile,
    eff_had: u32,
    layer: usize,
    num_layers: usize,
    moe: &MoeFfnConfig,
    hidden_size: usize,
) -> (MatrixQuant, u32) {
    match profile {
        PackProfile::Bf16 => (MatrixQuant::Bf16, 0),
        PackProfile::Q4 => (MatrixQuant::Q4G32, 0),
        PackProfile::Q3M => {
            let is_edge = layer < moe.first_moe_layer + 2 || layer + 2 >= num_layers;
            if is_edge {
                (MatrixQuant::Q4G32, 0)
            } else {
                (MatrixQuant::Q3G32, 0)
            }
        }
        PackProfile::Q3S => (MatrixQuant::Q3G32, 0),
        PackProfile::Q2M => {
            let had = if eff_had > 0 {
                let blk = 1usize << eff_had;
                if hidden_size % blk == 0 && moe.expert_intermediate % blk == 0 {
                    eff_had
                } else {
                    0
                }
            } else {
                0
            };
            (MatrixQuant::Q2G32, had)
        }
    }
}

fn matrix_quant_to_dtype(quant: MatrixQuant) -> DType {
    match quant {
        MatrixQuant::Bf16 => DType::BF16,
        MatrixQuant::Q4G32 => DType::Q4G32,
        MatrixQuant::Q3G32 => DType::Q3G32,
        MatrixQuant::Q2G32 => DType::Q2G32,
        MatrixQuant::Q2G64 => DType::Q2G64,
    }
}

fn encode_st_matrix_into(
    raw: &[u8],
    src_dtype: &str,
    rows: usize,
    cols: usize,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    dst: &mut [u8],
) -> Result<(), String> {
    if had_log2 > 0 {
        let blk = 1usize << had_log2;
        if cols % blk != 0 {
            return Err(format!("had_log2={had_log2} requires cols % {blk} == 0 (got {cols})"));
        }
    }
    let row_raw_bytes = cols * elem_size(src_dtype);
    match quant {
        MatrixQuant::Bf16 => {
            if src_dtype == "BF16" {
                dst[..rows * cols * 2].copy_from_slice(raw);
            } else {
                let mut f32_row = vec![0.0f32; cols];
                let row_out_bytes = cols * 2;
                for r in 0..rows {
                    decode_raw_to_f32(
                        &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                        src_dtype,
                        &mut f32_row,
                    )?;
                    let row_dst = &mut dst[r * row_out_bytes..(r + 1) * row_out_bytes];
                    for (c, &v) in f32_row.iter().enumerate() {
                        let b = f32_to_bf16(v).to_le_bytes();
                        row_dst[c * 2] = b[0];
                        row_dst[c * 2 + 1] = b[1];
                    }
                }
            }
        }
        MatrixQuant::Q4G32 => {
            if cols % 32 != 0 {
                return Err(format!("Q4_G32 requires cols % 32 == 0 (got {cols})"));
            }
            let sc_off = q4_g32_scales_offset(rows, cols);
            let q_stride = cols / 2;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (qs_part, sc_part) = dst.split_at_mut(sc_off);
            let mut f32_row = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_to_f32(
                    &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                    src_dtype,
                    &mut f32_row,
                )?;
                if had_log2 > 0 {
                    fwht_inplace(&mut f32_row, had_log2);
                }
                if use_mse_q4 {
                    quantize_row_q4_g32_mse(
                        &f32_row,
                        &mut qs_part[r * q_stride..(r + 1) * q_stride],
                        &mut sc_tmp,
                    );
                } else {
                    quantize_row_q4_g32(
                        &f32_row,
                        &mut qs_part[r * q_stride..(r + 1) * q_stride],
                        &mut sc_tmp,
                    );
                }
                let sr = &mut sc_part[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        MatrixQuant::Q3G32 => {
            if cols % 32 != 0 {
                return Err(format!("Q3_G32 requires cols % 32 == 0 (got {cols})"));
            }
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
            let (hi1_part, sc_part) = rest1.split_at_mut(sc_off - hi1_off);
            let mut f32_row = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_to_f32(
                    &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                    src_dtype,
                    &mut f32_row,
                )?;
                if had_log2 > 0 {
                    fwht_inplace(&mut f32_row, had_log2);
                }
                quantize_row_q3_g32(
                    &f32_row,
                    &mut lo2_part[r * lo2_stride..(r + 1) * lo2_stride],
                    &mut hi1_part[r * hi1_stride..(r + 1) * hi1_stride],
                    &mut sc_tmp,
                );
                let sr = &mut sc_part[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        MatrixQuant::Q2G32 => {
            if cols % 32 != 0 {
                return Err(format!("Q2_G32 requires cols % 32 == 0 (got {cols})"));
            }
            let sc_off = q2_g32_scales_offset(rows, cols);
            let q_stride = cols / 4;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (qs_part, sc_part) = dst.split_at_mut(sc_off);
            let mut f32_row = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_to_f32(
                    &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                    src_dtype,
                    &mut f32_row,
                )?;
                if had_log2 > 0 {
                    fwht_inplace(&mut f32_row, had_log2);
                }
                quantize_row_q2_g32_mse(
                    &f32_row,
                    &mut qs_part[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                let sr = &mut sc_part[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        MatrixQuant::Q2G64 => {
            if cols % 64 != 0 {
                return Err(format!("Q2_G64 requires cols % 64 == 0 (got {cols})"));
            }
            let sc_off = q2_g64_scales_offset(rows, cols);
            let q_stride = cols / 4;
            let n_groups = cols / 64;
            let s_stride = n_groups * 2;
            let (qs_part, sc_part) = dst.split_at_mut(sc_off);
            let mut f32_row = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_to_f32(
                    &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                    src_dtype,
                    &mut f32_row,
                )?;
                if had_log2 > 0 {
                    fwht_inplace(&mut f32_row, had_log2);
                }
                quantize_row_q2_g64(
                    &f32_row,
                    &mut qs_part[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                let sr = &mut sc_part[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pack_st_experts_3d(
    shards: &mut StShardSet,
    layer: usize,
    num_layers: usize,
    num_experts: usize,
    expected_rows: usize,
    expected_cols: usize,
    mlp_prefix: &str,
    proj_suffix: &str,
    dst_name: &str,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<u64, PackError> {
    let dtype = matrix_quant_to_dtype(quant);
    let exp_stride = aegon_expert_matrix_stride(dtype, expected_rows, expected_cols)
        .map_err(PackError::Format)?;

    for e in 0..num_experts {
        let src = format!("model.layers.{layer}.{mlp_prefix}.experts.{e}.{proj_suffix}.weight");
        let info = shards.info(&src)?;
        if info.shape.len() != 2
            || info.shape[0] as usize != expected_rows
            || info.shape[1] as usize != expected_cols
        {
            return Err(PackError::Format(format!(
                "expert tensor '{src}' shape {:?} != [{expected_rows}, {expected_cols}]",
                info.shape
            )));
        }
    }

    let tidx = writer
        .begin_streaming_tensor_with_flags(
            dst_name,
            dtype,
            &[num_experts as u64, expected_rows as u64, expected_cols as u64],
            had_log2,
        )
        .map_err(PackError::Io)?;

    let batch = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(1, 16)
        .min(num_experts.max(1));
    let mut raw_bufs: Vec<(String, Vec<u8>)> = (0..batch).map(|_| (String::new(), Vec::new())).collect();
    let mut chunk_buf = vec![0u8; batch * exp_stride];

    let mut e0 = 0usize;
    while e0 < num_experts {
        let take = batch.min(num_experts - e0);
        for k in 0..take {
            let src = format!(
                "model.layers.{layer}.{mlp_prefix}.experts.{}.{proj_suffix}.weight",
                e0 + k
            );
            let (st, info) = shards.file_and_info_mut(&src)?;
            let n_bytes = (info.data_end - info.data_start) as usize;
            let (dt_slot, buf) = &mut raw_bufs[k];
            dt_slot.clear();
            dt_slot.push_str(&info.dtype);
            buf.resize(n_bytes, 0);
            st.seek(SeekFrom::Start(info.data_start))
                .map_err(|e| PackError::Io(e.to_string()))?;
            st.read_exact(buf)
                .map_err(|e| PackError::Io(e.to_string()))?;
        }

        let out_slice = &mut chunk_buf[..take * exp_stride];
        out_slice.fill(0);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            let mut rem = out_slice;
            for k in 0..take {
                let (esl, next) = rem.split_at_mut(exp_stride);
                rem = next;
                let (dt_ref, raw_ref) = (&raw_bufs[k].0, &raw_bufs[k].1);
                let err_ref = &first_err;
                s.spawn(move || {
                    if let Err(e) = encode_st_matrix_into(
                        raw_ref,
                        dt_ref.as_str(),
                        expected_rows,
                        expected_cols,
                        quant,
                        had_log2,
                        use_mse_q4,
                        esl,
                    ) {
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
                "Packing layer {}/{} {proj_suffix} experts ({}/{})",
                layer + 1,
                num_layers,
                e0,
                num_experts
            ),
        )?;
    }

    let total_bytes = (num_experts as u64) * (exp_stride as u64);
    match quant {
        MatrixQuant::Bf16 => {
            stats.bf16_tensors += 1;
            stats.bf16_bytes += total_bytes;
        }
        MatrixQuant::Q4G32 => {
            stats.q4_soa_tensors += 1;
            stats.q4_soa_bytes += total_bytes;
        }
        MatrixQuant::Q3G32 => {
            stats.q3_tensors += 1;
            stats.q3_bytes += total_bytes;
        }
        MatrixQuant::Q2G32 => {
            stats.q2_g32_tensors += 1;
            stats.q2_g32_bytes += total_bytes;
        }
        MatrixQuant::Q2G64 => {
            stats.q2_g64_tensors += 1;
            stats.q2_g64_bytes += total_bytes;
        }
    }
    if had_log2 > 0 {
        stats.rotated_tensors += 1;
    }
    stats.record_trunk(num_experts * expected_rows, expected_cols, total_bytes);
    Ok(total_bytes)
}

fn estimate_hf_gqa_dense_plan(
    model_dir: &Path,
    cfg_root: &JsonValue,
    opts: &PackOptions,
) -> Result<PackPlanEstimate, PackError> {
    let profile = opts.profile;
    let eff_had = opts.effective_had_log2();
    let (cfg, bos_id) = parse_hf_gqa_dense_config(model_dir, cfg_root)?;
    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| PackError::Io(format!("read tokenizer.json: {e}")))?;
    let tok_bin = AegonTokenizer::compile_hf_json_with_config(
        &tok_json,
        bos_id,
        cfg.eos_token_ids.first().copied(),
        Some(false),
    )
    .map_err(PackError::Format)?;
    let shards = StShardSet::open(model_dir)?;

    let is_lfm = cfg.conv_mix.is_some();
    let is_moe_model = cfg.moe.is_some();
    let use_aegon_expert_records = is_moe_model && profile == PackProfile::Q2M;
    if opts.trunk_had_log2 > 0 && !opts.trunk_gptq {
        return Err(PackError::InvalidArg(
            "--trunk-hadamard-block requires --trunk-gptq".into(),
        ));
    }
    if opts.trunk_gptq && profile == PackProfile::Bf16 {
        return Err(PackError::InvalidArg(
            "--trunk-gptq cannot be combined with --profile bf16".into(),
        ));
    }
    if opts.copy_experts_from.is_some() && !use_aegon_expert_records {
        return Err(PackError::InvalidArg(
            "--copy-experts-from requires a GqaDense-MoE model with --profile q2_m".into(),
        ));
    }
    if opts.copy_experts_from.is_some() && opts.moe_mixed_budget.is_some() {
        return Err(PackError::InvalidArg(
            "--copy-experts-from cannot be combined with --moe-mixed".into(),
        ));
    }
    if opts.moe_mixed_budget.is_none() && opts.moe_mixed_per_layer {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer requires --moe-mixed".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_layer_norm {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-layer-norm".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_pin_edge_layers > 0 {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-pin-edge-layers".into(),
        ));
    }
    if opts.moe_mixed_budget.is_some() && !use_aegon_expert_records {
        return Err(PackError::InvalidArg(
            "--moe-mixed on GqaDense requires a MoE model with --profile q2_m".into(),
        ));
    }
    let copy_af_est: Option<AegonFile> = if let Some(ref src_p) = opts.copy_experts_from {
        Some(validate_copy_experts_source(src_p, &cfg, opts.align_experts_4k)?)
    } else {
        None
    };

    let mut tensor_count = 2usize; // token_embd + output_norm
    let mut est_total = if profile == PackProfile::Bf16 {
        let mut t = shards
            .info("model.embed_tokens.weight")
            .map(|i| i.shape[0] * i.shape[1] * 2)
            .unwrap_or(0);
        if !cfg.tie_word_embeddings {
            t += shards
                .info("lm_head.weight")
                .map(|i| i.shape[0] * i.shape[1] * 2)
                .unwrap_or(0);
            tensor_count += 1;
        }
        t
    } else {
        let mut t = shards
            .info("model.embed_tokens.weight")
            .map(|i| i.shape[0] * (q4_row_stride_bytes(i.shape[1] as usize) as u64))
            .unwrap_or(0);
        if !cfg.tie_word_embeddings {
            t += shards
                .info("lm_head.weight")
                .map(|i| q4_g32_total_bytes(i.shape[0] as usize, i.shape[1] as usize) as u64)
                .unwrap_or(0);
            tensor_count += 1;
        }
        t
    };
    est_total += (cfg.hidden_size as u64) * 4; // output_norm

    let n_moe_layers = cfg
        .moe
        .as_ref()
        .map(|m| cfg.num_hidden_layers.saturating_sub(m.first_moe_layer))
        .unwrap_or(0);
    let mixed_est = if use_aegon_expert_records
        && let (Some(moe), Some(budget)) = (cfg.moe.as_ref(), opts.moe_mixed_budget)
    {
        if (cfg.hidden_size % 64 != 0) || (moe.expert_intermediate % 64 != 0) {
            return Err(PackError::Format(format!(
                "--moe-mixed requires hidden_size ({}) and expert_intermediate ({}) divisible by 64",
                cfg.hidden_size, moe.expert_intermediate
            )));
        }
        Some(estimate_mixed_moe_expert_bytes(
            n_moe_layers,
            moe.num_experts,
            cfg.hidden_size,
            moe.expert_intermediate,
            budget,
            opts.align_experts_4k,
        )?)
    } else {
        None
    };

    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.layers.{l}");
        let kind = cfg.layer_kind(l);
        tensor_count += 2; // attn_norm + post_attention_norm
        est_total += (cfg.hidden_size as u64) * 8;
        if cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm) {
            tensor_count += 2;
            est_total += (cfg.hidden_size as u64) * 8;
        }
        let q_name = if shards.tensors.contains_key(&format!("{pfx}.self_attn.q_proj.weight")) {
            format!("{pfx}.self_attn.q_proj.weight")
        } else {
            format!("{pfx}.self_attn.q_gate_proj.weight")
        };
        let o_name = if shards.tensors.contains_key(&format!("{pfx}.self_attn.o_proj.weight")) {
            format!("{pfx}.self_attn.o_proj.weight")
        } else {
            format!("{pfx}.self_attn.out_proj.weight")
        };
        let (mlp_g, mlp_u, mlp_d) = if is_lfm {
            (
                format!("{pfx}.feed_forward.w1.weight"),
                format!("{pfx}.feed_forward.w3.weight"),
                format!("{pfx}.feed_forward.w2.weight"),
            )
        } else {
            (
                format!("{pfx}.mlp.gate_proj.weight"),
                format!("{pfx}.mlp.up_proj.weight"),
                format!("{pfx}.mlp.down_proj.weight"),
            )
        };
        if is_moe_model {
            let trunk_q = if profile == PackProfile::Bf16 {
                MatrixQuant::Bf16
            } else {
                MatrixQuant::Q4G32
            };
            let est_fixed = |name: &str| -> u64 {
                shards
                    .tensors
                    .get(name)
                    .filter(|(_, i)| i.shape.len() == 2)
                    .map(|(_, i)| quant_total_bytes(trunk_q, i.shape[0] as usize, i.shape[1] as usize))
                    .unwrap_or(0)
            };
            if kind == DenseLayerKind::ShortConv {
                est_total += est_fixed(&format!("{pfx}.conv.in_proj.weight"));
                est_total += est_fixed(&format!("{pfx}.conv.out_proj.weight"));
                let conv_k = cfg.conv_mix.as_ref().map(|m| m.conv_kernel).unwrap_or(0);
                est_total += (cfg.hidden_size as u64) * (conv_k as u64) * 4;
                tensor_count += 3;
            } else {
                est_total += est_fixed(&q_name);
                est_total += est_fixed(&format!("{pfx}.self_attn.k_proj.weight"));
                est_total += est_fixed(&format!("{pfx}.self_attn.v_proj.weight"));
                est_total += est_fixed(&o_name);
                tensor_count += 4;
                if cfg.qk_norm {
                    est_total += (cfg.head_dim as u64) * 8;
                    tensor_count += 2;
                }
                if cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate) {
                    est_total += (cfg.num_attention_heads as u64) * (cfg.hidden_size as u64) * 4;
                    tensor_count += 1;
                }
            }
            if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(l)) {
                est_total += (moe.num_experts as u64) * (cfg.hidden_size as u64) * 4;
                est_total += (moe.num_experts as u64) * 4;
                tensor_count += 2; // router + bias
                if moe.shared_intermediate > 0 {
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.gate_proj.weight"));
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.up_proj.weight"));
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.down_proj.weight"));
                    tensor_count += 3;
                }
                if use_aegon_expert_records {
                    if let Some(ref src_af) = copy_af_est {
                        for fmt in ExpertDType::ALL {
                            if let Ok((e, _)) = src_af.tensor(&fmt.tensor_name(l)) {
                                est_total += e.data_size;
                                tensor_count += 1;
                            }
                        }
                        if let Ok((me, _)) = src_af.tensor(&format!("blk.{l}.exps_map")) {
                            est_total += me.data_size;
                            tensor_count += 1;
                        }
                    } else if let Some((_, n_q3, n_q2)) = mixed_est {
                        tensor_count += if n_q3 > 0 && n_q2 > 0 { 3 } else { 1 };
                    } else {
                        let use_moe_g64 = opts.moe_q2_g64
                            && (cfg.hidden_size % 64 == 0)
                            && (moe.expert_intermediate % 64 == 0);
                        let fmt = if use_moe_g64 {
                            ExpertDType::Q2G64
                        } else {
                            ExpertDType::Q2G32
                        };
                        let raw = fmt.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                        let stride = if opts.align_experts_4k {
                            align_up(raw, EXPERT_ALIGN)
                        } else {
                            raw
                        };
                        est_total += (moe.num_experts as u64) * stride;
                        tensor_count += 1;
                    }
                } else {
                    let (eq, _) = moe_expert_quant_and_had(
                        profile,
                        eff_had,
                        l,
                        cfg.num_hidden_layers,
                        moe,
                        cfg.hidden_size,
                    );
                    let edt = matrix_quant_to_dtype(eq);
                    let g_stride =
                        aegon_expert_matrix_stride(edt, moe.expert_intermediate, cfg.hidden_size)
                            .unwrap_or(0) as u64;
                    let d_stride =
                        aegon_expert_matrix_stride(edt, cfg.hidden_size, moe.expert_intermediate)
                            .unwrap_or(0) as u64;
                    est_total += (moe.num_experts as u64) * (2 * g_stride + d_stride);
                    tensor_count += 3;
                }
            } else {
                est_total += est_fixed(&mlp_g);
                est_total += est_fixed(&mlp_u);
                est_total += est_fixed(&mlp_d);
                tensor_count += 3;
            }
        } else {
            if kind == DenseLayerKind::ShortConv {
                est_total += shards.est_matrix_bytes(&format!("{pfx}.conv.in_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.conv.out_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                let conv_k = cfg.conv_mix.as_ref().map(|m| m.conv_kernel).unwrap_or(0);
                est_total += (cfg.hidden_size as u64) * (conv_k as u64) * 4;
                tensor_count += 3;
            } else {
                est_total += shards.est_matrix_bytes(&q_name, profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.self_attn.k_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.self_attn.v_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                est_total += shards.est_matrix_bytes(&o_name, profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                tensor_count += 4;
                if cfg.qk_norm {
                    est_total += (cfg.head_dim as u64) * 8;
                    tensor_count += 2;
                }
                if cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate) {
                    est_total += (cfg.num_attention_heads as u64) * (cfg.hidden_size as u64) * 4;
                    tensor_count += 1;
                }
            }
            est_total += shards.est_matrix_bytes(&mlp_g, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            est_total += shards.est_matrix_bytes(&mlp_u, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            est_total += shards.est_matrix_bytes(&mlp_d, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            tensor_count += 3;
        }
    }
    if let Some((mixed_bytes, _, _)) = mixed_est {
        est_total += mixed_bytes;
    }

    Ok(PackPlanEstimate {
        arch: ModelArch::GqaDense,
        arch_id: ArchId::GqaDense,
        config_bytes: cfg.to_json_bytes(),
        tokenizer_bytes: tok_bin.len(),
        planned_tensor_count: tensor_count,
        estimated_payload_bytes: est_total,
        skipped: None,
    })
}

fn pack_from_hf_gqa_dense(
    model_dir: &Path,
    cfg_root: &JsonValue,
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
    let mut stats = PackStats::default();

    let (cfg, bos_id) = parse_hf_gqa_dense_config(model_dir, cfg_root)?;
    if let Some(vw) = vision {
        validate_vision_compat(ModelArch::GqaDense, cfg.hidden_size, vw)?;
    }

    let is_moe_model = cfg.moe.is_some();
    let use_aegon_expert_records = is_moe_model && profile == PackProfile::Q2M;
    let trunk_gptq = opts.trunk_gptq;
    let trunk_had = opts.trunk_had_log2;
    if trunk_had > 0 && !trunk_gptq {
        return Err(PackError::InvalidArg(
            "--trunk-hadamard-block requires --trunk-gptq".into(),
        ));
    }
    if trunk_gptq {
        if profile == PackProfile::Bf16 {
            return Err(PackError::InvalidArg(
                "--trunk-gptq cannot be combined with --profile bf16".into(),
            ));
        }
        if opts.calib_dir.is_none() {
            return Err(PackError::InvalidArg(
                "--trunk-gptq requires --calib <dir> containing trunk_hess/".into(),
            ));
        }
        if trunk_had != 0 && trunk_had != 6 && trunk_had != 7 {
            return Err(PackError::InvalidArg(format!(
                "unsupported --trunk-hadamard-block log2={trunk_had} (expected 0, 6, or 7)"
            )));
        }
    }
    if opts.copy_experts_from.is_some() {
        if !is_moe_model || !use_aegon_expert_records {
            return Err(PackError::InvalidArg(
                "--copy-experts-from requires a GqaDense-MoE model with --profile q2_m".into(),
            ));
        }
        if opts.moe_mixed_budget.is_some() {
            return Err(PackError::InvalidArg(
                "--copy-experts-from cannot be combined with --moe-mixed".into(),
            ));
        }
        if opts.calib_report.is_some() {
            return Err(PackError::InvalidArg(
                "--calib-report cannot be combined with --copy-experts-from".into(),
            ));
        }
    }
    if opts.moe_mixed_budget.is_none() && opts.moe_mixed_per_layer {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer requires --moe-mixed".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_layer_norm {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-layer-norm".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_pin_edge_layers > 0 {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-pin-edge-layers".into(),
        ));
    }
    if opts.moe_mixed_budget.is_some() && !use_aegon_expert_records {
        return Err(PackError::InvalidArg(
            "--moe-mixed on GqaDense requires a MoE model with --profile q2_m".into(),
        ));
    }
    if opts.calib_dir.is_some() && !trunk_gptq {
        if !is_moe_model {
            return Err(PackError::InvalidArg(
                "--calib without --trunk-gptq is only supported for MoE models".into(),
            ));
        }
        if !use_aegon_expert_records {
            return Err(PackError::InvalidArg(
                "--calib without --trunk-gptq on GqaDense-MoE requires --profile q2_m".into(),
            ));
        }
    }

    if verbose {
        eprintln!(
            "Loaded HF GqaDense config (profile={}, mse_q4={}, had_block={}): layers={} hidden={} inter={} heads={}/{} head_dim={} vocab={} scale={} rope={} eos={:?}",
            profile.as_str(),
            use_mse_q4,
            if eff_had > 0 { 1usize << eff_had } else { 0 },
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.vocab_size,
            cfg.attention_scale,
            cfg.rope_theta,
            cfg.eos_token_ids,
        );
        eprintln!("Compiling tokenizer.json -> AEGTOK1 binary...");
    }

    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| PackError::Io(format!("read tokenizer.json: {e}")))?;
    let tok_bin = AegonTokenizer::compile_hf_json_with_config(
        &tok_json,
        bos_id,
        cfg.eos_token_ids.first().copied(),
        Some(false),
    )
    .map_err(PackError::Format)?;
    if verbose {
        eprintln!(
            "  Compiled tokenizer: {:.2} MB",
            tok_bin.len() as f64 / (1024.0 * 1024.0)
        );
    }

    let mut shards = StShardSet::open(model_dir)?;
    if verbose {
        eprintln!(
            "Parsed safetensors: {} shards, {} tensors",
            shards.files.len(),
            shards.tensors.len()
        );
    }

    for name in shards.tensors.keys() {
        if name.ends_with(".bias")
            && (name.contains(".self_attn.")
                || name.contains(".mlp.")
                || name.contains(".conv.")
                || name.contains(".feed_forward."))
        {
            return Err(PackError::Format(format!(
                "unsupported bias tensor '{name}' in safetensors"
            )));
        }
    }

    let is_lfm = cfg.conv_mix.is_some();
    let is_lfm3 = cfg_root.get("model_type").and_then(JsonValue::as_str) == Some("lfm3");
    let use_lfm2_expert_bias = cfg_root
        .get("use_expert_bias")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let lfm3_perm: Option<Vec<usize>> = if is_lfm3 && cfg.rotary_dim < cfg.head_dim {
        Some(lfm3_rope_reorder_perm(cfg.head_dim, cfg.rotary_dim))
    } else {
        None
    };

    if trunk_gptq && (is_lfm || lfm3_perm.is_some()) {
        return Err(PackError::InvalidArg(
            "--trunk-gptq is not supported for ShortConv or LFM3 head-reordered models".into(),
        ));
    }

    let (mlp_pfx_moe, gate_suf_moe, up_suf_moe, down_suf_moe) = if is_lfm {
        ("feed_forward", "w1", "w3", "w2")
    } else {
        ("mlp", "gate_proj", "up_proj", "down_proj")
    };

    let gptq_threads = pack_thread_count();

    let copy_experts_af: Option<AegonFile> = if let Some(ref src_p) = opts.copy_experts_from {
        let af = validate_copy_experts_source(src_p, &cfg, opts.align_experts_4k)?;
        if verbose {
            eprintln!(
                "Validated --copy-experts-from {} (byte-for-byte routed experts copy)",
                src_p.display()
            );
        }
        Some(af)
    } else {
        None
    };

    let trunk_hess: Option<TrunkHessDir> = if trunk_gptq {
        let dir = opts.calib_dir.as_deref().unwrap();
        let th = TrunkHessDir::open(dir).map_err(PackError::Format)?;
        let first_moe = cfg
            .moe
            .as_ref()
            .map(|m| m.first_moe_layer)
            .unwrap_or(cfg.num_hidden_layers);
        let shared_inter = cfg.moe.as_ref().map(|m| m.shared_intermediate).unwrap_or(0);
        let attn_o_cols = cfg.num_attention_heads * cfg.head_dim;
        th.meta
            .validate_gqa_dense(
                cfg.num_hidden_layers,
                first_moe,
                cfg.hidden_size,
                attn_o_cols,
                cfg.intermediate_size,
                shared_inter,
            )
            .map_err(PackError::Format)?;
        if trunk_had > 0 {
            let blk = 1usize << trunk_had;
            if cfg.hidden_size % blk != 0
                || attn_o_cols % blk != 0
                || (first_moe > 0 && cfg.intermediate_size % blk != 0)
                || (shared_inter > 0 && shared_inter % blk != 0)
            {
                return Err(PackError::Format(format!(
                    "--trunk-hadamard-block {blk} incompatible with trunk dims (hidden={}, attn_o_cols={attn_o_cols}, dense_inter={}, shared_inter={shared_inter})",
                    cfg.hidden_size, cfg.intermediate_size
                )));
            }
        }
        if verbose {
            eprintln!(
                "Loaded trunk GPTQ Hessians from {} (format={}, tokens={}, had_block={}, damp={}, threads={})",
                th.dir.display(),
                th.meta.format,
                th.meta.tokens,
                if trunk_had > 0 { 1usize << trunk_had } else { 0 },
                GPTQ_DAMP_Q4_TRUNK,
                gptq_threads
            );
        }
        Some(th)
    } else {
        None
    };

    let calib_ctx: Option<(&Path, CalibMeta, CalibSplit)> = if copy_experts_af.is_none()
        && use_aegon_expert_records
        && let (Some(dir), Some(moe)) = (opts.calib_dir.as_deref(), cfg.moe.as_ref())
    {
            let meta = CalibMeta::load(dir).map_err(PackError::Format)?;
            meta.validate_moe(
                cfg.num_hidden_layers,
                cfg.hidden_size,
                moe.num_experts,
                Some(moe.top_k),
            )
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
        } else {
            None
        };
    let calib_ctx_ref = calib_ctx.as_ref().map(|(d, m, s)| (*d, m, s));
    let do_calib_eval = calib_ctx.is_some() && opts.calib_report.is_some();
    let mut calib_layer_reports: Vec<LayerCalibMetrics> = Vec::new();
    let mut calib_totals = LayerCalibMetrics::default();
    let mut gptq_experts_secs = 0.0f64;

    let (aegon_exp_had, aegon_exp_flags, aegon_exp_fmt, aegon_use_moe_g64) =
        if use_aegon_expert_records
            && let Some(moe) = cfg.moe.as_ref()
        {
            let use_g64 = opts.moe_q2_g64
                && (cfg.hidden_size % 64 == 0)
                && (moe.expert_intermediate % 64 == 0);
            let fmt = if use_g64 {
                ExpertDType::Q2G64
            } else {
                ExpertDType::Q2G32
            };
            let had = profile.trunk_group_had_log2(eff_had, &[cfg.hidden_size, moe.expert_intermediate]);
            let flags = had
                | if opts.align_experts_4k {
                    TENSOR_FLAG_EXPERT_ALIGN_4K
                } else {
                    0
                };
            (had, flags, fmt, use_g64)
        } else {
            (0, 0, ExpertDType::Q2G32, false)
        };

    // Stage 3 Pass 1 (GqaDense-MoE): shared sensitivity scan + MCKP allocator, or data-free test hook.
    let mixed_plan: Option<MixedAllocPlan> = if copy_experts_af.is_none()
        && use_aegon_expert_records
        && let Some(moe) = cfg.moe.as_ref()
    {
        let shards_ref = &shards;
        plan_moe_mixed_alloc(
            moe.first_moe_layer,
            cfg.num_hidden_layers,
            moe.num_experts,
            cfg.hidden_size,
            moe.expert_intermediate,
            aegon_exp_had,
            opts,
            calib_ctx_ref,
            gptq_threads,
            tracker,
            |layer, eid, wg, wu, wd| {
                let ep = format!("model.layers.{layer}.{mlp_pfx_moe}.experts.{eid}");
                shards_ref.read_matrix_f32_rot(
                    &format!("{ep}.{gate_suf_moe}.weight"),
                    moe.expert_intermediate,
                    cfg.hidden_size,
                    aegon_exp_had,
                    wg,
                )?;
                shards_ref.read_matrix_f32_rot(
                    &format!("{ep}.{up_suf_moe}.weight"),
                    moe.expert_intermediate,
                    cfg.hidden_size,
                    aegon_exp_had,
                    wu,
                )?;
                shards_ref.read_matrix_f32_rot(
                    &format!("{ep}.{down_suf_moe}.weight"),
                    cfg.hidden_size,
                    moe.expert_intermediate,
                    aegon_exp_had,
                    wd,
                )?;
                Ok(())
            },
            |_| {},
        )?
    } else {
        None
    };

    let data_free_mixed_dtypes: Option<Vec<ExpertDType>> = if copy_experts_af.is_none()
        && use_aegon_expert_records
        && mixed_plan.is_none()
        && let Some(moe) = cfg.moe.as_ref()
        && let Some(frac) = parse_test_mixed_q3_frac_env()?
    {
        if (cfg.hidden_size % 64 != 0) || (moe.expert_intermediate % 64 != 0) {
            return Err(PackError::Format(format!(
                "AEGON_PACK_TEST_MIXED_Q3_FRAC requires hidden_size ({}) and expert_intermediate ({}) divisible by 64",
                cfg.hidden_size, moe.expert_intermediate
            )));
        }
        let dts = make_data_free_mixed_layer_dtypes(moe.num_experts, frac);
        if verbose {
            let n_q3 = dts.iter().filter(|&&d| d == ExpertDType::Q3G32).count();
            let n_q2 = dts.len() - n_q3;
            eprintln!(
                "Using data-free mixed expert layout (AEGON_PACK_TEST_MIXED_Q3_FRAC={frac}): Q3_G32={n_q3}, Q2_G64={n_q2} per MoE layer"
            );
        }
        Some(dts)
    } else {
        None
    };

    let mut est_total = if profile == PackProfile::Bf16 {
        let mut t = shards
            .info("model.embed_tokens.weight")
            .map(|i| i.shape[0] * i.shape[1] * 2)
            .unwrap_or(0);
        if !cfg.tie_word_embeddings {
            t += shards
                .info("lm_head.weight")
                .map(|i| i.shape[0] * i.shape[1] * 2)
                .unwrap_or(0);
        }
        t
    } else {
        let mut t = shards
            .info("model.embed_tokens.weight")
            .map(|i| i.shape[0] * (q4_row_stride_bytes(i.shape[1] as usize) as u64))
            .unwrap_or(0);
        if !cfg.tie_word_embeddings {
            t += shards
                .info("lm_head.weight")
                .map(|i| q4_g32_total_bytes(i.shape[0] as usize, i.shape[1] as usize) as u64)
                .unwrap_or(0);
        }
        t
    };
    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.layers.{l}");
        let kind = cfg.layer_kind(l);
        let q_name = if shards.tensors.contains_key(&format!("{pfx}.self_attn.q_proj.weight")) {
            format!("{pfx}.self_attn.q_proj.weight")
        } else {
            format!("{pfx}.self_attn.q_gate_proj.weight")
        };
        let o_name = if shards.tensors.contains_key(&format!("{pfx}.self_attn.o_proj.weight")) {
            format!("{pfx}.self_attn.o_proj.weight")
        } else {
            format!("{pfx}.self_attn.out_proj.weight")
        };
        let (mlp_g, mlp_u, mlp_d) = if is_lfm {
            (
                format!("{pfx}.feed_forward.w1.weight"),
                format!("{pfx}.feed_forward.w3.weight"),
                format!("{pfx}.feed_forward.w2.weight"),
            )
        } else {
            (
                format!("{pfx}.mlp.gate_proj.weight"),
                format!("{pfx}.mlp.up_proj.weight"),
                format!("{pfx}.mlp.down_proj.weight"),
            )
        };
        if is_moe_model {
            let trunk_q = if profile == PackProfile::Bf16 {
                MatrixQuant::Bf16
            } else {
                MatrixQuant::Q4G32
            };
            let est_fixed = |name: &str| -> u64 {
                shards
                    .tensors
                    .get(name)
                    .filter(|(_, i)| i.shape.len() == 2)
                    .map(|(_, i)| quant_total_bytes(trunk_q, i.shape[0] as usize, i.shape[1] as usize))
                    .unwrap_or(0)
            };
            if kind == DenseLayerKind::ShortConv {
                est_total += est_fixed(&format!("{pfx}.conv.in_proj.weight"));
                est_total += est_fixed(&format!("{pfx}.conv.out_proj.weight"));
            } else {
                est_total += est_fixed(&q_name);
                est_total += est_fixed(&format!("{pfx}.self_attn.k_proj.weight"));
                est_total += est_fixed(&format!("{pfx}.self_attn.v_proj.weight"));
                est_total += est_fixed(&o_name);
            }
            if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(l)) {
                est_total += (moe.num_experts as u64) * (cfg.hidden_size as u64) * 4;
                if moe.shared_intermediate > 0 {
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.gate_proj.weight"));
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.up_proj.weight"));
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.down_proj.weight"));
                }
                if use_aegon_expert_records {
                    if let Some(ref src_af) = copy_experts_af {
                        for fmt in ExpertDType::ALL {
                            if let Ok((e, _)) = src_af.tensor(&fmt.tensor_name(l)) {
                                est_total += e.data_size;
                            }
                        }
                        if let Ok((me, _)) = src_af.tensor(&format!("blk.{l}.exps_map")) {
                            est_total += me.data_size;
                        }
                    } else {
                        let s_q2 = {
                            let raw = ExpertDType::Q2G64.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                            if opts.align_experts_4k { align_up(raw, EXPERT_ALIGN) } else { raw }
                        };
                        let s_q3 = {
                            let raw = ExpertDType::Q3G32.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                            if opts.align_experts_4k { align_up(raw, EXPERT_ALIGN) } else { raw }
                        };
                        if let Some(ls) = mixed_plan.as_ref().and_then(|p| p.layer_summary(l)) {
                            est_total += (ls.q2g64_count as u64) * s_q2 + (ls.q3_count as u64) * s_q3;
                        } else if let Some(ref dts) = data_free_mixed_dtypes {
                            let n_q3 = dts.iter().filter(|&&d| d == ExpertDType::Q3G32).count() as u64;
                            let n_q2 = (dts.len() as u64) - n_q3;
                            est_total += n_q2 * s_q2 + n_q3 * s_q3;
                        } else {
                            let raw = aegon_exp_fmt.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                            let stride = if opts.align_experts_4k { align_up(raw, EXPERT_ALIGN) } else { raw };
                            est_total += (moe.num_experts as u64) * stride;
                        }
                    }
                } else {
                    let (eq, _) = moe_expert_quant_and_had(
                        profile,
                        eff_had,
                        l,
                        cfg.num_hidden_layers,
                        moe,
                        cfg.hidden_size,
                    );
                    let edt = matrix_quant_to_dtype(eq);
                    let g_stride = aegon_expert_matrix_stride(edt, moe.expert_intermediate, cfg.hidden_size)
                        .unwrap_or(0) as u64;
                    let d_stride = aegon_expert_matrix_stride(edt, cfg.hidden_size, moe.expert_intermediate)
                        .unwrap_or(0) as u64;
                    est_total += (moe.num_experts as u64) * (2 * g_stride + d_stride);
                }
            } else {
                est_total += est_fixed(&mlp_g);
                est_total += est_fixed(&mlp_u);
                est_total += est_fixed(&mlp_d);
            }
        } else {
            if kind == DenseLayerKind::ShortConv {
                est_total += shards.est_matrix_bytes(&format!("{pfx}.conv.in_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.conv.out_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
            } else {
                est_total += shards.est_matrix_bytes(&q_name, profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.self_attn.k_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.self_attn.v_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                est_total += shards.est_matrix_bytes(&o_name, profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
            }
            est_total += shards.est_matrix_bytes(&mlp_g, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            est_total += shards.est_matrix_bytes(&mlp_u, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            est_total += shards.est_matrix_bytes(&mlp_d, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
        }
    }
    tracker.set_total(est_total);
    tracker.emit("Preparing GqaDense archive", 0.02)?;

    let cfg_bytes = cfg.to_json_bytes();
    let tmp_path = tmp_path_for(out_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());
    let mut writer = AegonWriter::create(&tmp_path, ArchId::GqaDense, &cfg_bytes, &tok_bin)
        .map_err(PackError::Io)?;

    {
        let (st, info) = shards.file_and_info_mut("model.embed_tokens.weight")?;
        if profile == PackProfile::Bf16 {
            if verbose {
                eprintln!("Packing token_embd.weight (BF16)...");
            }
            pack_bf16_streaming_info(
                st,
                "model.embed_tokens.weight",
                info,
                "token_embd.weight",
                &mut writer,
                &mut stats,
                tracker,
            )?;
        } else {
            if verbose {
                eprintln!("Packing token_embd.weight (row-packed Q4_G32)...");
            }
            pack_q4_rowpacked_streaming_info(
                st,
                "model.embed_tokens.weight",
                info,
                "token_embd.weight",
                use_mse_q4,
                verbose,
                &mut writer,
                &mut stats,
                tracker,
            )?;
        }
    }

    if !cfg.tie_word_embeddings {
        let (st, info) = shards.file_and_info_mut("lm_head.weight")?;
        if profile == PackProfile::Bf16 {
            if verbose {
                eprintln!("Packing output.weight (BF16)...");
            }
            pack_bf16_streaming_info(
                st,
                "lm_head.weight",
                info,
                "output.weight",
                &mut writer,
                &mut stats,
                tracker,
            )?;
        } else if let Some(ref th) = trunk_hess {
            if verbose {
                eprintln!("Packing output.weight (Q4_G32 MSE + GPTQ, unrotated)...");
            }
            let lm_cols = info.shape[1] as usize;
            let u_lm = th
                .load_hinv_chol(
                    &th.lm_head_in_path(),
                    lm_cols,
                    0,
                    GPTQ_DAMP_Q4_TRUNK,
                    gptq_threads,
                )
                .map_err(PackError::Format)?;
            let b = pack_q4_gptq_tensor_info(
                st,
                "lm_head.weight",
                info,
                "output.weight",
                0,
                &u_lm,
                gptq_threads,
                &mut writer,
                &mut stats,
            )?;
            tracker.advance(b, "Packing output.weight")?;
        } else {
            if verbose {
                eprintln!("Packing output.weight (Q4_G32 SoA)...");
            }
            let b = pack_q4_soa_tensor_info(
                st,
                "lm_head.weight",
                info,
                "output.weight",
                use_mse_q4,
                &mut writer,
                &mut stats,
            )?;
            tracker.advance(b, "Packing output.weight")?;
        }
    }

    {
        let final_norm_src = if is_lfm {
            "model.embedding_norm.weight"
        } else {
            "model.norm.weight"
        };
        let (st, info) = shards.file_and_info_mut(final_norm_src)?;
        pack_f32_tensor_info(st, info, "output_norm.weight", &mut writer, &mut stats)?;
    }

    let mut aegon_exp_chunk_buf: Vec<u8> = if copy_experts_af.is_none()
        && use_aegon_expert_records
        && let Some(moe) = cfg.moe.as_ref()
    {
        let max_raw = if mixed_plan.is_some() || data_free_mixed_dtypes.is_some() {
            ExpertDType::Q3G32.record_bytes(cfg.hidden_size, moe.expert_intermediate)
        } else {
            aegon_exp_fmt.record_bytes(cfg.hidden_size, moe.expert_intermediate)
        };
        let max_stride = if opts.align_experts_4k {
            align_up(max_raw as u64, EXPERT_ALIGN) as usize
        } else {
            max_raw
        };
        let slots = if calib_ctx.is_some() || mixed_plan.is_some() || data_free_mixed_dtypes.is_some() {
            gptq_threads.min(moe.num_experts.max(1))
        } else {
            8.min(moe.num_experts.max(1))
        };
        vec![0u8; slots * max_stride]
    } else {
        Vec::new()
    };

    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.layers.{l}");
        let dst = format!("blk.{l}");
        let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
        let kind = cfg.layer_kind(l);

        {
            let src = if is_lfm {
                format!("{pfx}.operator_norm.weight")
            } else {
                format!("{pfx}.input_layernorm.weight")
            };
            let (st, info) = shards.file_and_info_mut(&src)?;
            pack_f32_tensor_info(st, info, &format!("{dst}.attn_norm.weight"), &mut writer, &mut stats)?;
        }
        {
            let src = if is_lfm {
                format!("{pfx}.ffn_norm.weight")
            } else {
                format!("{pfx}.post_attention_layernorm.weight")
            };
            let (st, info) = shards.file_and_info_mut(&src)?;
            pack_f32_tensor_info(
                st,
                info,
                &format!("{dst}.post_attention_norm.weight"),
                &mut writer,
                &mut stats,
            )?;
        }
        if cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm) {
            {
                let src = format!("{pfx}.post_operator_norm.weight");
                let (st, info) = shards.file_and_info_mut(&src)?;
                pack_f32_tensor_info(st, info, &format!("{dst}.post_op_norm.weight"), &mut writer, &mut stats)?;
            }
            {
                let src = format!("{pfx}.post_ffn_norm.weight");
                let (st, info) = shards.file_and_info_mut(&src)?;
                pack_f32_tensor_info(st, info, &format!("{dst}.post_ffn_norm.weight"), &mut writer, &mut stats)?;
            }
        }

        let pack_trunk_mat = |shards: &mut StShardSet,
                              src_name: &str,
                              dst_name: &str,
                              q: MatrixQuant,
                              cols: usize,
                              had: u32,
                              writer: &mut AegonWriter,
                              stats: &mut PackStats,
                              tracker: &mut ProgressTracker<'_>|
         -> Result<(), PackError> {
            let (st, info) = shards.file_and_info_mut(src_name)?;
            if q == MatrixQuant::Bf16 {
                let rows = info.shape[0] as usize;
                let len = pack_bf16_streaming_info(
                    st,
                    src_name,
                    info,
                    dst_name,
                    writer,
                    stats,
                    tracker,
                )?;
                stats.record_trunk(rows, cols, len);
            } else {
                let b = pack_st_matrix_general_info(
                    st,
                    src_name,
                    info,
                    dst_name,
                    q,
                    had,
                    use_mse_q4,
                    writer,
                    stats,
                )?;
                tracker.advance(b, stage.clone())?;
            }
            Ok(())
        };

        let choose_trunk_q = |kind: TrunkKind, cols: usize| -> MatrixQuant {
            if is_moe_model {
                if profile == PackProfile::Bf16 {
                    MatrixQuant::Bf16
                } else {
                    MatrixQuant::Q4G32
                }
            } else {
                profile.trunk_quant(l, cfg.num_hidden_layers, kind, cols)
            }
        };

        if kind == DenseLayerKind::ShortConv {
            let conv_k = cfg
                .conv_mix
                .as_ref()
                .map(|m| m.conv_kernel)
                .ok_or_else(|| PackError::Format("ShortConv layer missing conv_mix".into()))?;
            let in_src = format!("{pfx}.conv.in_proj.weight");
            let out_src = format!("{pfx}.conv.out_proj.weight");
            let conv_src = format!("{pfx}.conv.conv.weight");

            let in_info = shards.info(&in_src)?;
            if in_info.shape != [(3 * cfg.hidden_size) as u64, cfg.hidden_size as u64] {
                return Err(PackError::Format(format!(
                    "'{in_src}' shape {:?} != [{}, {}]",
                    in_info.shape,
                    3 * cfg.hidden_size,
                    cfg.hidden_size
                )));
            }
            let out_info = shards.info(&out_src)?;
            if out_info.shape != [cfg.hidden_size as u64, cfg.hidden_size as u64] {
                return Err(PackError::Format(format!(
                    "'{out_src}' shape {:?} != [{}, {}]",
                    out_info.shape, cfg.hidden_size, cfg.hidden_size
                )));
            }
            let ic = shards.cols(&in_src)?;
            let oc = shards.cols(&out_src)?;
            let in_had = if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[ic])
            };
            let out_had = if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[oc])
            };
            pack_trunk_mat(
                &mut shards,
                &in_src,
                &format!("{dst}.shortconv.in_proj.weight"),
                choose_trunk_q(TrunkKind::SlidingOrDeltaNet, ic),
                ic,
                in_had,
                &mut writer,
                &mut stats,
                tracker,
            )?;
            pack_trunk_mat(
                &mut shards,
                &out_src,
                &format!("{dst}.shortconv.out_proj.weight"),
                choose_trunk_q(TrunkKind::SlidingOrDeltaNet, oc),
                oc,
                out_had,
                &mut writer,
                &mut stats,
                tracker,
            )?;
            {
                let (st, info) = shards.file_and_info_mut(&conv_src)?;
                let valid_shape = info.shape == [cfg.hidden_size as u64, 1, conv_k as u64]
                    || info.shape == [cfg.hidden_size as u64, conv_k as u64];
                if !valid_shape {
                    return Err(PackError::Format(format!(
                        "'{conv_src}' shape {:?} != [{}, 1, {conv_k}]",
                        info.shape, cfg.hidden_size
                    )));
                }
                let vals = read_tensor_f32(st, info)?;
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                let len = bytes.len() as u64;
                stats.f32_tensors += 1;
                stats.f32_bytes += len;
                writer
                    .add_tensor(
                        &format!("{dst}.shortconv.conv.weight"),
                        DType::F32,
                        &[cfg.hidden_size as u64, conv_k as u64],
                        &bytes,
                    )
                    .map_err(PackError::Io)?;
            }
        } else {
            let q_src = if shards.tensors.contains_key(&format!("{pfx}.self_attn.q_proj.weight")) {
                format!("{pfx}.self_attn.q_proj.weight")
            } else {
                format!("{pfx}.self_attn.q_gate_proj.weight")
            };
            let q_info = shards.info(&q_src)?;
            if q_info.shape.len() != 2 || q_info.shape[0] as usize != cfg.attn_q_rows() {
                return Err(PackError::Format(format!(
                    "'{q_src}' shape {:?} does not match expected attn_q_rows={}",
                    q_info.shape,
                    cfg.attn_q_rows()
                )));
            }
            let k_src = format!("{pfx}.self_attn.k_proj.weight");
            let v_src = format!("{pfx}.self_attn.v_proj.weight");
            let o_src = if shards.tensors.contains_key(&format!("{pfx}.self_attn.o_proj.weight")) {
                format!("{pfx}.self_attn.o_proj.weight")
            } else {
                format!("{pfx}.self_attn.out_proj.weight")
            };

            let qc = shards.cols(&q_src)?;
            let kc = shards.cols(&k_src)?;
            let vc = shards.cols(&v_src)?;
            let oc = shards.cols(&o_src)?;

            let qkv_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[qc, kc, vc])
            };
            let o_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[oc])
            };

            let reorder_full = kind == DenseLayerKind::FullAttn && lfm3_perm.is_some();
            if let Some(ref th) = trunk_hess {
                let u_attn_in = th
                    .load_hinv_chol(
                        &th.attn_in_path(l),
                        qc,
                        qkv_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                for (src_name, dst_name) in [
                    (q_src.as_str(), format!("{dst}.attn_q.weight")),
                    (k_src.as_str(), format!("{dst}.attn_k.weight")),
                    (v_src.as_str(), format!("{dst}.attn_v.weight")),
                ] {
                    let (st, info) = shards.file_and_info_mut(src_name)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_q4_gptq_tensor_info(
                        st,
                        src_name,
                        info,
                        &dst_name,
                        qkv_had,
                        &u_attn_in,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
                let u_o_in = th
                    .load_hinv_chol(
                        &th.attn_o_in_path(l),
                        oc,
                        o_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                {
                    let (st, info) = shards.file_and_info_mut(&o_src)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_q4_gptq_tensor_info(
                        st,
                        &o_src,
                        info,
                        &format!("{dst}.attn_output.weight"),
                        o_had,
                        &u_o_in,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
            } else {
                if let Some(perm) = lfm3_perm.as_deref().filter(|_| reorder_full) {
                    let qq = choose_trunk_q(TrunkKind::FullAttnQk, qc);
                    let (st, info) = shards.file_and_info_mut(&q_src)?;
                    let b = pack_st_matrix_reordered_heads_info(
                        st,
                        &q_src,
                        info,
                        cfg.head_dim,
                        perm,
                        &format!("{dst}.attn_q.weight"),
                        qq,
                        qkv_had,
                        use_mse_q4,
                        &mut writer,
                        &mut stats,
                    )?;
                    tracker.advance(b, stage.clone())?;

                    let kq = choose_trunk_q(TrunkKind::FullAttnQk, kc);
                    let (st, info) = shards.file_and_info_mut(&k_src)?;
                    let b = pack_st_matrix_reordered_heads_info(
                        st,
                        &k_src,
                        info,
                        cfg.head_dim,
                        perm,
                        &format!("{dst}.attn_k.weight"),
                        kq,
                        qkv_had,
                        use_mse_q4,
                        &mut writer,
                        &mut stats,
                    )?;
                    tracker.advance(b, stage.clone())?;
                } else {
                    pack_trunk_mat(
                        &mut shards,
                        &q_src,
                        &format!("{dst}.attn_q.weight"),
                        choose_trunk_q(TrunkKind::FullAttnQk, qc),
                        qc,
                        qkv_had,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                    pack_trunk_mat(
                        &mut shards,
                        &k_src,
                        &format!("{dst}.attn_k.weight"),
                        choose_trunk_q(TrunkKind::FullAttnQk, kc),
                        kc,
                        qkv_had,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                }
                pack_trunk_mat(
                    &mut shards,
                    &v_src,
                    &format!("{dst}.attn_v.weight"),
                    choose_trunk_q(TrunkKind::FullAttnVo, vc),
                    vc,
                    qkv_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_trunk_mat(
                    &mut shards,
                    &o_src,
                    &format!("{dst}.attn_output.weight"),
                    choose_trunk_q(TrunkKind::FullAttnVo, oc),
                    oc,
                    o_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }

            if cfg.qk_norm {
                let qn_src = if shards.tensors.contains_key(&format!("{pfx}.self_attn.q_norm.weight")) {
                    format!("{pfx}.self_attn.q_norm.weight")
                } else {
                    format!("{pfx}.self_attn.q_layernorm.weight")
                };
                let kn_src = if shards.tensors.contains_key(&format!("{pfx}.self_attn.k_norm.weight")) {
                    format!("{pfx}.self_attn.k_norm.weight")
                } else {
                    format!("{pfx}.self_attn.k_layernorm.weight")
                };
                if let Some(perm) = lfm3_perm.as_deref().filter(|_| reorder_full) {
                    {
                        let (st, info) = shards.file_and_info_mut(&qn_src)?;
                        pack_f32_permuted_info(st, info, perm, &format!("{dst}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    }
                    {
                        let (st, info) = shards.file_and_info_mut(&kn_src)?;
                        pack_f32_permuted_info(st, info, perm, &format!("{dst}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                    }
                } else {
                    {
                        let (st, info) = shards.file_and_info_mut(&qn_src)?;
                        pack_f32_tensor_info(st, info, &format!("{dst}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    }
                    {
                        let (st, info) = shards.file_and_info_mut(&kn_src)?;
                        pack_f32_tensor_info(st, info, &format!("{dst}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                    }
                }
            }

            if cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate) {
                let gate_src = format!("{pfx}.self_attn.gate_proj.weight");
                let ginfo = shards.info(&gate_src)?;
                if ginfo.shape != [cfg.num_attention_heads as u64, cfg.hidden_size as u64] {
                    return Err(PackError::Format(format!(
                        "head gate '{gate_src}' shape {:?} != [{}, {}]",
                        ginfo.shape, cfg.num_attention_heads, cfg.hidden_size
                    )));
                }
                let (st, info) = shards.file_and_info_mut(&gate_src)?;
                pack_f32_tensor_info(st, info, &format!("{dst}.attn_head_gate.weight"), &mut writer, &mut stats)?;
            }
        }

        if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(l)) {
            let (mlp_pfx, gate_suf, up_suf, down_suf) = if is_lfm {
                ("feed_forward", "w1", "w3", "w2")
            } else {
                ("mlp", "gate_proj", "up_proj", "down_proj")
            };
            {
                let router_src = format!("{pfx}.{mlp_pfx}.gate.weight");
                let rinfo = shards.info(&router_src)?;
                if rinfo.shape != [moe.num_experts as u64, cfg.hidden_size as u64] {
                    return Err(PackError::Format(format!(
                        "router '{router_src}' shape {:?} != [{}, {}]",
                        rinfo.shape, moe.num_experts, cfg.hidden_size
                    )));
                }
                let (st, info) = shards.file_and_info_mut(&router_src)?;
                let b = pack_f32_tensor_info(
                    st,
                    info,
                    &format!("{dst}.ffn_gate_inp.weight"),
                    &mut writer,
                    &mut stats,
                )?;
                tracker.advance(b, stage.clone())?;
            }
            if is_lfm && !use_lfm2_expert_bias {
                let zeros = vec![0u8; moe.num_experts * 4];
                stats.f32_tensors += 1;
                stats.f32_bytes += zeros.len() as u64;
                writer
                    .add_tensor(
                        &format!("{dst}.exp_probs_b.bias"),
                        DType::F32,
                        &[moe.num_experts as u64],
                        &zeros,
                    )
                    .map_err(PackError::Io)?;
            } else {
                let bias_src = if is_lfm {
                    format!("{pfx}.feed_forward.expert_bias")
                } else {
                    format!("{pfx}.mlp.gate.e_score_correction_bias")
                };
                let binfo = shards.info(&bias_src)?;
                if binfo.shape != [moe.num_experts as u64] {
                    return Err(PackError::Format(format!(
                        "router bias '{bias_src}' shape {:?} != [{}]",
                        binfo.shape, moe.num_experts
                    )));
                }
                let (st, info) = shards.file_and_info_mut(&bias_src)?;
                pack_f32_tensor_info(
                    st,
                    info,
                    &format!("{dst}.exp_probs_b.bias"),
                    &mut writer,
                    &mut stats,
                )?;
            }

            if moe.shared_intermediate > 0 {
                let sg_src = format!("{pfx}.mlp.shared_experts.gate_proj.weight");
                let su_src = format!("{pfx}.mlp.shared_experts.up_proj.weight");
                let sd_src = format!("{pfx}.mlp.shared_experts.down_proj.weight");
                let sgc = shards.cols(&sg_src)?;
                let suc = shards.cols(&su_src)?;
                let sdc = shards.cols(&sd_src)?;
                if let Some(ref th) = trunk_hess {
                    let sgu_had = trunk_had;
                    let sd_had = trunk_had;
                    let u_sh_in = th
                        .load_hinv_chol(
                            &th.shared_in_path(l),
                            sgc,
                            sgu_had,
                            GPTQ_DAMP_Q4_TRUNK,
                            gptq_threads,
                        )
                        .map_err(PackError::Format)?;
                    for (src_name, dst_name) in [
                        (sg_src.as_str(), format!("{dst}.ffn_gate_shexp.weight")),
                        (su_src.as_str(), format!("{dst}.ffn_up_shexp.weight")),
                    ] {
                        let (st, info) = shards.file_and_info_mut(src_name)?;
                        let rows = info.shape[0] as usize;
                        let cols = info.shape[1] as usize;
                        let b = pack_q4_gptq_tensor_info(
                            st,
                            src_name,
                            info,
                            &dst_name,
                            sgu_had,
                            &u_sh_in,
                            gptq_threads,
                            &mut writer,
                            &mut stats,
                        )?;
                        stats.record_trunk(rows, cols, b);
                        tracker.advance(b, stage.clone())?;
                    }
                    let u_sh_down = th
                        .load_hinv_chol(
                            &th.shared_down_in_path(l),
                            sdc,
                            sd_had,
                            GPTQ_DAMP_Q4_TRUNK,
                            gptq_threads,
                        )
                        .map_err(PackError::Format)?;
                    {
                        let (st, info) = shards.file_and_info_mut(&sd_src)?;
                        let rows = info.shape[0] as usize;
                        let cols = info.shape[1] as usize;
                        let b = pack_q4_gptq_tensor_info(
                            st,
                            &sd_src,
                            info,
                            &format!("{dst}.ffn_down_shexp.weight"),
                            sd_had,
                            &u_sh_down,
                            gptq_threads,
                            &mut writer,
                            &mut stats,
                        )?;
                        stats.record_trunk(rows, cols, b);
                        tracker.advance(b, stage.clone())?;
                    }
                } else {
                    pack_trunk_mat(
                        &mut shards,
                        &sg_src,
                        &format!("{dst}.ffn_gate_shexp.weight"),
                        choose_trunk_q(TrunkKind::Mlp, sgc),
                        sgc,
                        0,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                    pack_trunk_mat(
                        &mut shards,
                        &su_src,
                        &format!("{dst}.ffn_up_shexp.weight"),
                        choose_trunk_q(TrunkKind::Mlp, suc),
                        suc,
                        0,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                    pack_trunk_mat(
                        &mut shards,
                        &sd_src,
                        &format!("{dst}.ffn_down_shexp.weight"),
                        choose_trunk_q(TrunkKind::Mlp, sdc),
                        sdc,
                        0,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                }
            }

            if use_aegon_expert_records {
                if let Some(ref src_af) = copy_experts_af {
                    copy_moe_layer_aegon_records(
                        src_af,
                        l,
                        cfg.num_hidden_layers,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                } else {
                    let layer_plan = if let Some(ref plan) = mixed_plan {
                        MoeLayerPackPlan::Mixed(&plan.dtypes[l])
                    } else if let Some(ref dts) = data_free_mixed_dtypes {
                        MoeLayerPackPlan::Mixed(dts.as_slice())
                    } else {
                        MoeLayerPackPlan::Homogeneous {
                            fmt: aegon_exp_fmt,
                            use_mse: true,
                        }
                    };
                    let shards_ref = &shards;
                    let (lm_opt, exp_secs) = pack_moe_layer_aegon_records(
                        l,
                        cfg.num_hidden_layers,
                        moe.num_experts,
                        cfg.hidden_size,
                        moe.expert_intermediate,
                        aegon_exp_had,
                        aegon_exp_flags,
                        opts.align_experts_4k,
                        layer_plan,
                        calib_ctx_ref,
                        do_calib_eval,
                        gptq_threads,
                        verbose,
                        &mut aegon_exp_chunk_buf,
                        &mut writer,
                        &mut stats,
                        tracker,
                        |eid, wg, wu, wd| {
                            let ep = format!("model.layers.{l}.{mlp_pfx}.experts.{eid}");
                            shards_ref.read_matrix_f32_rot(
                                &format!("{ep}.{gate_suf}.weight"),
                                moe.expert_intermediate,
                                cfg.hidden_size,
                                aegon_exp_had,
                                wg,
                            )?;
                            shards_ref.read_matrix_f32_rot(
                                &format!("{ep}.{up_suf}.weight"),
                                moe.expert_intermediate,
                                cfg.hidden_size,
                                aegon_exp_had,
                                wu,
                            )?;
                            shards_ref.read_matrix_f32_rot(
                                &format!("{ep}.{down_suf}.weight"),
                                cfg.hidden_size,
                                moe.expert_intermediate,
                                aegon_exp_had,
                                wd,
                            )?;
                            Ok(())
                        },
                    )?;
                    gptq_experts_secs += exp_secs;
                    if let Some(lm) = lm_opt {
                        calib_totals.accumulate(&lm);
                        calib_layer_reports.push(lm);
                    }
                }
            } else {
                let (exp_q, exp_had) = moe_expert_quant_and_had(
                    profile,
                    eff_had,
                    l,
                    cfg.num_hidden_layers,
                    moe,
                    cfg.hidden_size,
                );
                pack_st_experts_3d(
                    &mut shards,
                    l,
                    cfg.num_hidden_layers,
                    moe.num_experts,
                    moe.expert_intermediate,
                    cfg.hidden_size,
                    mlp_pfx,
                    gate_suf,
                    &format!("{dst}.ffn_gate_exps.weight"),
                    exp_q,
                    exp_had,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_st_experts_3d(
                    &mut shards,
                    l,
                    cfg.num_hidden_layers,
                    moe.num_experts,
                    moe.expert_intermediate,
                    cfg.hidden_size,
                    mlp_pfx,
                    up_suf,
                    &format!("{dst}.ffn_up_exps.weight"),
                    exp_q,
                    exp_had,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_st_experts_3d(
                    &mut shards,
                    l,
                    cfg.num_hidden_layers,
                    moe.num_experts,
                    cfg.hidden_size,
                    moe.expert_intermediate,
                    mlp_pfx,
                    down_suf,
                    &format!("{dst}.ffn_down_exps.weight"),
                    exp_q,
                    exp_had,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }
        } else {
            let (g_src, u_src, d_src) = if is_lfm {
                (
                    format!("{pfx}.feed_forward.w1.weight"),
                    format!("{pfx}.feed_forward.w3.weight"),
                    format!("{pfx}.feed_forward.w2.weight"),
                )
            } else {
                (
                    format!("{pfx}.mlp.gate_proj.weight"),
                    format!("{pfx}.mlp.up_proj.weight"),
                    format!("{pfx}.mlp.down_proj.weight"),
                )
            };
            let gc = shards.cols(&g_src)?;
            let uc = shards.cols(&u_src)?;
            let dc = shards.cols(&d_src)?;
            let gu_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[gc, uc])
            };
            let d_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[dc])
            };
            if let Some(ref th) = trunk_hess {
                let u_mlp_in = th
                    .load_hinv_chol(
                        &th.mlp_in_path(l),
                        gc,
                        gu_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                for (src_name, dst_name) in [
                    (g_src.as_str(), format!("{dst}.ffn_gate.weight")),
                    (u_src.as_str(), format!("{dst}.ffn_up.weight")),
                ] {
                    let (st, info) = shards.file_and_info_mut(src_name)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_q4_gptq_tensor_info(
                        st,
                        src_name,
                        info,
                        &dst_name,
                        gu_had,
                        &u_mlp_in,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
                let u_mlp_down = th
                    .load_hinv_chol(
                        &th.mlp_down_in_path(l),
                        dc,
                        d_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                {
                    let (st, info) = shards.file_and_info_mut(&d_src)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_q4_gptq_tensor_info(
                        st,
                        &d_src,
                        info,
                        &format!("{dst}.ffn_down.weight"),
                        d_had,
                        &u_mlp_down,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
            } else {
                pack_trunk_mat(
                    &mut shards,
                    &g_src,
                    &format!("{dst}.ffn_gate.weight"),
                    choose_trunk_q(TrunkKind::Mlp, gc),
                    gc,
                    gu_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_trunk_mat(
                    &mut shards,
                    &u_src,
                    &format!("{dst}.ffn_up.weight"),
                    choose_trunk_q(TrunkKind::Mlp, uc),
                    uc,
                    gu_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_trunk_mat(
                    &mut shards,
                    &d_src,
                    &format!("{dst}.ffn_down.weight"),
                    choose_trunk_q(TrunkKind::Mlp, dc),
                    dc,
                    d_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }
        }

        if verbose && ((l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers || is_moe_model) {
            eprintln!(
                "  Packed layer {}/{} ({:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    tracker.emit("Finalizing archive", 0.99)?;
    writer.finish().map_err(PackError::Io)?;
    std::fs::rename(&tmp_path, out_path).map_err(|e| {
        PackError::Io(format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            out_path.display()
        ))
    })?;
    guard.disarm();

    let mut calib_done_report: Option<CalibReport> = None;
    let mut calib_applied_info: Option<(usize, f64)> = None;
    if let Some((calib_dir, _, calib_split)) = calib_ctx {
        if do_calib_eval {
            let moe_dtype = if mixed_plan.is_some() {
                "MIXED(Q2_G64+Q3_G32)".to_string()
            } else if aegon_use_moe_g64 {
                "Q2_G64".to_string()
            } else {
                "Q2_G32".to_string()
            };
            calib_done_report = Some(CalibReport {
                calib_dir: calib_dir.display().to_string(),
                model: model_dir.display().to_string(),
                profile: profile.as_str().to_string(),
                had_block: if aegon_exp_had > 0 {
                    1usize << aegon_exp_had
                } else {
                    0
                },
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

    let output_bytes = std::fs::metadata(out_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();
    tracker.finish();

    emit_calib_report(calib_done_report, calib_applied_info, elapsed_secs, opts)?;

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
        arch: ModelArch::GqaDense,
        profile,
        mse_q4: use_mse_q4,
        had_log2: eff_had,
        stats,
        output_bytes,
        elapsed_secs,
    })
}

// ---------------------------------------------------------------------------
// HuggingFace Safetensors directory packer (Gemma 4 + Llama / Granite)
// ---------------------------------------------------------------------------

fn pack_from_safetensors_dir(
    model_dir: &Path,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let raw_cfg_bytes = std::fs::read(model_dir.join("config.json"))
        .map_err(|e| PackError::Io(format!("read config.json: {e}")))?;
    let cfg_root = parse_json(&raw_cfg_bytes).map_err(PackError::Format)?;
    if HfSafetensorsSource::detect_qwen_hf_arch(&cfg_root).is_some() {
        let w = WeightSource::open_hf_dir(model_dir).map_err(|e| {
            if e.starts_with("read ") || e.starts_with("open ") || e.starts_with("mmap failed:") {
                PackError::Io(e)
            } else {
                PackError::Format(e)
            }
        })?;
        return pack_from_weight_source(w, model_dir, vision, out_path, opts, tracker);
    }
    if matches!(
        cfg_root.get("model_type").and_then(JsonValue::as_str),
        Some("llama" | "granite" | "minicpm5_moe" | "lfm3" | "lfm2_moe")
    ) {
        return pack_from_hf_gqa_dense(model_dir, &cfg_root, vision, out_path, opts, tracker);
    }

    let t0 = Instant::now();
    let profile = opts.profile;
    if opts.trunk_gptq || opts.trunk_had_log2 > 0 || opts.copy_experts_from.is_some() {
        return Err(PackError::InvalidArg(
            "--trunk-gptq, --trunk-hadamard-block, and --copy-experts-from are only supported for HF GqaDense/MiniCPM5-MoE models"
                .into(),
        ));
    }
    if profile == PackProfile::Bf16 {
        return Err(PackError::InvalidArg(
            "bf16 profile is only supported for HF safetensors llama/granite models".into(),
        ));
    }
    let use_mse_q4 = opts.effective_mse_q4();
    let eff_had = opts.effective_had_log2();
    let verbose = opts.verbose_stderr;
    let mut stats = PackStats::default();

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
        use_mse_q4,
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
            use_mse_q4,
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

        fn add_bf16_tensor(&mut self, name: &str, dims: &[u64], seed: u32) {
            let n = dims.iter().product::<u64>() as u32;
            let v = |i: u32| (i.wrapping_add(seed) as f32 * 0.17).cos() * 0.5;
            let data = (0..n).flat_map(|i| f32_to_bf16(v(i)).to_le_bytes()).collect();
            self.tensors.push((name.to_string(), dims.to_vec(), 30u32, data));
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

    /// Plain max-abs Q4 made Qwen3.5-2B and MiniCPM5-2B stop calling tools, so `q4` must clip by default.
    #[test]
    fn pack_q4_profile_clips_by_default() {
        let gguf = test_tmp_file("qwen35_mse_src.gguf");
        build_tiny_qwen35_gguf(&gguf);
        let src = WeightSource::open(&gguf).unwrap();
        let names = ["token_embd.weight", "blk.0.attn_qkv.weight", "blk.1.ffn_down.weight", "blk.3.attn_q.weight"];
        let mut errs = [0.0f64; 2];
        for (i, plain) in [true, false].into_iter().enumerate() {
            let out = test_tmp_file(&format!("qwen35_mse_{i}.aegon"));
            let mut opts = PackOptions::new(PackProfile::Q4);
            if plain {
                opts.mse_q4 = false;
            }
            pack_file(&gguf, &out, &opts, &mut |_| true).unwrap();
            let ws = WeightSource::open(&out).unwrap();
            for n in names {
                let (rows, cols) = src.matrix_shape(n).unwrap();
                let (mut a, mut b) = (vec![0.0f32; cols], vec![0.0f32; cols]);
                for r in 0..rows {
                    src.read_matrix_row_f32(n, r, &mut a).unwrap();
                    ws.read_matrix_row_f32(n, r, &mut b).unwrap();
                    errs[i] += a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>();
                }
            }
            drop(ws);
            let _ = std::fs::remove_file(&out);
        }
        let _ = std::fs::remove_file(&gguf);
        assert!(errs[1] < 0.95 * errs[0], "default q4 error {} vs plain {}", errs[1], errs[0]);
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
        b.add_bf16_tensor("v.blk.0.attn_q.weight", &[64, 64], 12); // Google's own mmproj files are BF16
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
                assert_eq!(packed_vw.tensor_f32(&name).unwrap(), src_vw.tensor_f32(&name).unwrap(), "{name}");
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

    fn write_minimal_safetensors(path: &Path, tensors: &[(&str, &str, Vec<u64>, &[u8])]) {
        let mut hdr_entries = Vec::new();
        let mut off = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            let end = off + bytes.len();
            let sh: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            hdr_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                sh.join(",")
            ));
            off = end;
        }
        let hdr = format!("{{{}}}", hdr_entries.join(","));
        let hdr_bytes = hdr.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + off);
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_bytes);
        for (_, _, _, bytes) in tensors {
            out.extend_from_slice(bytes);
        }
        std::fs::write(path, out).unwrap();
    }

    fn write_minimal_hf_byte_tokenizer(path: &Path) {
        let mut vocab_entries = Vec::new();
        for b in 0u8..=255 {
            let ch = match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as char,
                _ => {
                    let mut n = 0u32;
                    for x in 0..b {
                        if !matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                            n += 1;
                        }
                    }
                    char::from_u32(256 + n).unwrap()
                }
            };
            let s = match ch {
                '"' => "\\\"".to_string(),
                '\\' => "\\\\".to_string(),
                c => c.to_string(),
            };
            vocab_entries.push(format!("\"{s}\":{b}"));
        }
        let json = format!(
            r#"{{
                "normalizer": null,
                "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}},
                "added_tokens": [
                    {{"id": 256, "content": "<|im_start|>", "special": true}},
                    {{"id": 257, "content": "<|im_end|>", "special": true}}
                ],
                "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}
            }}"#,
            vocab_entries.join(",")
        );
        std::fs::write(path, json).unwrap();
    }

    fn build_tiny_hf_gqa_dir(dir: &Path, config_json: &str, sharded: bool, extra_bias: bool) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), config_json).unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [257, 258]}"#,
        )
        .unwrap();
        write_minimal_hf_byte_tokenizer(&dir.join("tokenizer.json"));

        let vocab = 260usize;
        let hs = 64usize;
        let inter = 128usize;
        let kv_dim = 32usize;
        let mk_bf16 = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let v = (((i + seed) % 17) as f32 - 8.0) * 0.05;
                    f32_to_bf16(v).to_le_bytes()
                })
                .collect()
        };
        let norm_one = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| f32_to_bf16(1.0).to_le_bytes()).collect()
        };

        let emb = mk_bf16(vocab * hs, 1);
        let lm = mk_bf16(vocab * hs, 2);
        let fnorm = norm_one(hs);
        let n1 = norm_one(hs);
        let n2 = norm_one(hs);
        let q = mk_bf16(hs * hs, 3);
        let k = mk_bf16(kv_dim * hs, 4);
        let v = mk_bf16(kv_dim * hs, 5);
        let o = mk_bf16(hs * hs, 6);
        let gate = mk_bf16(inter * hs, 7);
        let up = mk_bf16(inter * hs, 8);
        let down = mk_bf16(hs * inter, 9);
        let bias = mk_bf16(hs, 10);

        if sharded {
            let s1_name = "model-00001-of-00002.safetensors";
            let s2_name = "model-00002-of-00002.safetensors";
            let s1_tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
                ("model.embed_tokens.weight", "BF16", vec![vocab as u64, hs as u64], &emb),
                ("model.norm.weight", "BF16", vec![hs as u64], &fnorm),
                ("model.layers.0.input_layernorm.weight", "BF16", vec![hs as u64], &n1),
                ("model.layers.0.post_attention_layernorm.weight", "BF16", vec![hs as u64], &n2),
                ("model.layers.0.self_attn.q_proj.weight", "BF16", vec![hs as u64, hs as u64], &q),
                ("model.layers.0.self_attn.k_proj.weight", "BF16", vec![kv_dim as u64, hs as u64], &k),
                ("model.layers.0.self_attn.v_proj.weight", "BF16", vec![kv_dim as u64, hs as u64], &v),
                ("model.layers.0.self_attn.o_proj.weight", "BF16", vec![hs as u64, hs as u64], &o),
            ];
            let mut s2_tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
                ("lm_head.weight", "BF16", vec![vocab as u64, hs as u64], &lm),
                ("model.layers.0.mlp.gate_proj.weight", "BF16", vec![inter as u64, hs as u64], &gate),
                ("model.layers.0.mlp.up_proj.weight", "BF16", vec![inter as u64, hs as u64], &up),
                ("model.layers.0.mlp.down_proj.weight", "BF16", vec![hs as u64, inter as u64], &down),
            ];
            if extra_bias {
                s2_tensors.push(("model.layers.0.self_attn.q_proj.bias", "BF16", vec![hs as u64], &bias));
            }
            write_minimal_safetensors(&dir.join(s1_name), &s1_tensors);
            write_minimal_safetensors(&dir.join(s2_name), &s2_tensors);
            let mut wm = Vec::new();
            for (name, _, _, _) in &s1_tensors {
                wm.push(format!("\"{name}\":\"{s1_name}\""));
            }
            for (name, _, _, _) in &s2_tensors {
                wm.push(format!("\"{name}\":\"{s2_name}\""));
            }
            let idx = format!("{{\"weight_map\":{{{}}}}}", wm.join(","));
            std::fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
        } else {
            let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
                ("model.embed_tokens.weight", "BF16", vec![vocab as u64, hs as u64], &emb),
                ("lm_head.weight", "BF16", vec![vocab as u64, hs as u64], &lm),
                ("model.norm.weight", "BF16", vec![hs as u64], &fnorm),
                ("model.layers.0.input_layernorm.weight", "BF16", vec![hs as u64], &n1),
                ("model.layers.0.post_attention_layernorm.weight", "BF16", vec![hs as u64], &n2),
                ("model.layers.0.self_attn.q_proj.weight", "BF16", vec![hs as u64, hs as u64], &q),
                ("model.layers.0.self_attn.k_proj.weight", "BF16", vec![kv_dim as u64, hs as u64], &k),
                ("model.layers.0.self_attn.v_proj.weight", "BF16", vec![kv_dim as u64, hs as u64], &v),
                ("model.layers.0.self_attn.o_proj.weight", "BF16", vec![hs as u64, hs as u64], &o),
                ("model.layers.0.mlp.gate_proj.weight", "BF16", vec![inter as u64, hs as u64], &gate),
                ("model.layers.0.mlp.up_proj.weight", "BF16", vec![inter as u64, hs as u64], &up),
                ("model.layers.0.mlp.down_proj.weight", "BF16", vec![hs as u64, inter as u64], &down),
            ];
            write_minimal_safetensors(&dir.join("model-00000-of-00001.safetensors"), &tensors);
        }
    }

    #[test]
    fn pack_hf_granite_sharded_and_llama_single_shard_and_bf16() {
        let granite_cfg = r#"{
            "model_type": "granite",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
            "attention_multiplier": 0.0625,
            "embedding_multiplier": 1.0,
            "residual_multiplier": 1.0,
            "logits_scaling": 1.0,
            "attention_bias": false,
            "mlp_bias": false,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 256,
            "eos_token_id": 257
        }"#;
        let dir = test_tmp_file("hf_granite_sharded");
        let out_q4 = test_tmp_file("hf_granite_sharded_q4.aegon");
        let out_bf16 = test_tmp_file("hf_granite_sharded_bf16.aegon");
        build_tiny_hf_gqa_dir(&dir, granite_cfg, true, false);

        let sum_q4 = pack_file(&dir, &out_q4, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
        assert_eq!(sum_q4.arch, ModelArch::GqaDense);
        let ws = WeightSource::open(&out_q4).unwrap();
        assert_eq!(ws.arch(), ModelArch::GqaDense);
        let cfg = ws.load_qwen35_config().unwrap();
        assert_eq!(cfg.head_dim, 16);
        assert_eq!(cfg.rotary_dim, 16);
        assert_eq!(cfg.full_attention_interval, 1);
        assert!(!cfg.qk_norm);
        assert!(!cfg.gated_attention);
        assert_eq!(cfg.attention_scale, 0.0625);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
        assert_eq!(cfg.eos_token_ids, vec![257, 258]);
        assert!(!ws.has_tensor("blk.0.attn_q_norm.weight"));
        assert!(ws.has_tensor("output.weight"));

        // BF16 profile keeps exact raw BF16 bytes and exposes TensorView::Gguf(BF16)
        let sum_bf16 = pack_file(&dir, &out_bf16, &PackOptions::new(PackProfile::Bf16), &mut |_| true).unwrap();
        assert_eq!(sum_bf16.arch, ModelArch::GqaDense);
        assert_eq!(sum_bf16.stats.bf16_tensors, 9); // embed + lm_head + 7 trunk
        let ws_bf16 = WeightSource::open(&out_bf16).unwrap();
        assert!(matches!(
            ws_bf16.matrix("blk.0.attn_q.weight").unwrap(),
            TensorView::Gguf { ggml_type: crate::gguf::GgmlType::BF16, rows: 64, cols: 64, .. }
        ));
        assert!(matches!(
            ws_bf16.matrix("token_embd.weight").unwrap(),
            TensorView::Gguf { ggml_type: crate::gguf::GgmlType::BF16, rows: 260, cols: 64, .. }
        ));

        // Single-shard model-00000-of-00001.safetensors without index.json (Llama)
        let llama_cfg = r#"{
            "model_type": "llama",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 0,
            "eos_token_id": [1, 257]
        }"#;
        let dir2 = test_tmp_file("hf_llama_single");
        let out2 = test_tmp_file("hf_llama_single.aegon");
        build_tiny_hf_gqa_dir(&dir2, llama_cfg, false, false);
        let sum2 = pack_file(&dir2, &out2, &PackOptions::new(PackProfile::Q3M), &mut |_| true).unwrap();
        assert_eq!(sum2.arch, ModelArch::GqaDense);
        let ws2 = WeightSource::open(&out2).unwrap();
        let cfg2 = ws2.load_qwen35_config().unwrap();
        assert_eq!(cfg2.eos_token_ids, vec![1, 257, 258]);
        assert_eq!(cfg2.attention_scale, Qwen35Config::default_attention_scale(16));

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
        let _ = std::fs::remove_file(&out_q4);
        let _ = std::fs::remove_file(&out_bf16);
        let _ = std::fs::remove_file(&out2);
    }

    #[test]
    fn pack_hf_gqa_rejects_unsupported_config_options() {
        let base = |extra: &str| {
            format!(
                r#"{{
                    "model_type": "granite",
                    "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
                    "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-5, "rope_theta": 10000000, "hidden_act": "silu",
                    {extra}
                    "tie_word_embeddings": false
                }}"#
            )
        };
        let bad_configs = [
            base(r#""embedding_multiplier": 12.0,"#),
            base(r#""residual_multiplier": 0.22,"#),
            base(r#""logits_scaling": 16.0,"#),
            base(r#""attention_bias": true,"#),
            base(r#""mlp_bias": true,"#),
            base(r#""rope_parameters": {"rope_theta": 10000000, "rope_type": "yarn"},"#),
            base(r#""rope_scaling": {"rope_type": "llama3", "factor": 8.0},"#),
            r#"{
                "model_type": "llama", "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6, "rope_theta": 5000000, "hidden_act": "gelu"
            }"#
            .to_string(),
        ];

        let dir = test_tmp_file("hf_gqa_reject");
        let out = test_tmp_file("hf_gqa_reject.aegon");
        for (i, cfg) in bad_configs.iter().enumerate() {
            build_tiny_hf_gqa_dir(&dir, cfg, true, false);
            let err = pack_file(&dir, &out, &PackOptions::new(PackProfile::Q4), &mut |_| true)
                .expect_err(&format!("case {i} must be rejected"));
            assert!(matches!(err, PackError::Format(_)), "case {i}: {err:?}");
            assert!(!out.exists());
        }

        // Also reject unexpected bias tensor even when config doesn't set attention_bias=true
        build_tiny_hf_gqa_dir(&dir, &base(""), true, true);
        let err = pack_file(&dir, &out, &PackOptions::new(PackProfile::Q4), &mut |_| true)
            .expect_err("bias tensor must be rejected");
        assert!(matches!(err, PackError::Format(_)), "{err:?}");

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn repack_synthetic_qwen35_and_gemma4_is_byte_identical() {
        let qwen_src = test_tmp_file("det_qwen.gguf");
        let qwen_a = test_tmp_file("det_qwen_a.aegon");
        let qwen_b = test_tmp_file("det_qwen_b.aegon");
        build_tiny_qwen35_gguf(&qwen_src);
        pack_file(&qwen_src, &qwen_a, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
        pack_file(&qwen_src, &qwen_b, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
        assert_eq!(std::fs::read(&qwen_a).unwrap(), std::fs::read(&qwen_b).unwrap());

        let gemma_src = test_tmp_file("det_gemma.gguf");
        let gemma_a = test_tmp_file("det_gemma_a.aegon");
        let gemma_b = test_tmp_file("det_gemma_b.aegon");
        build_tiny_gemma4_gguf(&gemma_src);
        pack_file(&gemma_src, &gemma_a, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
        pack_file(&gemma_src, &gemma_b, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
        assert_eq!(std::fs::read(&gemma_a).unwrap(), std::fs::read(&gemma_b).unwrap());

        for p in [qwen_src, qwen_a, qwen_b, gemma_src, gemma_a, gemma_b] {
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
        let out_mix_legacy = test_tmp_file("qwen4_moe_s3mix_legacy.aegon");
        let out_mix_repacked = test_tmp_file("qwen4_moe_s3mix_repacked.aegon");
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

        // Also pack legacy (non-4K-aligned) mixed pack and verify repack_aegon_align_4k matches aligned pack byte-for-byte
        let mut opts_leg = opts.clone();
        opts_leg.align_experts_4k = false;
        opts_leg.calib_report = None;
        opts_leg.calib_holdout = Some(true);
        pack_file(&gguf, &out_mix_legacy, &opts_leg, &mut |_| true).unwrap();
        let rep_sum = repack_aegon_align_4k(&out_mix_legacy, &out_mix_repacked, true, false).unwrap();
        assert!(rep_sum.aligned_expert_tensors >= n_layers);
        assert_eq!(
            std::fs::read(&out_mix).unwrap(),
            std::fs::read(&out_mix_repacked).unwrap(),
            "4K-aligned mixed pack and repacked legacy mixed pack must be byte-identical"
        );

        let ws = WeightSource::open(&out_mix).unwrap();
        let ws_leg = WeightSource::open(&out_mix_legacy).unwrap();
        assert_eq!(ws.max_expert_bytes(), ExpertDType::Q3G32.record_bytes(hs, moe_inter));
        assert_eq!(
            ws.max_expert_padded_bytes() as u64,
            align_up(ExpertDType::Q3G32.record_bytes(hs, moe_inter) as u64, EXPERT_ALIGN)
        );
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
                let (loc_dt, off, len, had) = ws.expert_location(l, eid).unwrap();
                let (io_dt, io_loc, io_had) = ws.expert_io_location(l, eid).unwrap();
                assert_eq!(loc_dt, dt);
                assert_eq!(io_dt, dt);
                assert_eq!(len, dt.record_bytes(hs, moe_inter));
                assert_eq!(io_loc.file_offset, off);
                assert_eq!(io_loc.payload_len, len);
                assert!(io_loc.aligned_4k, "mixed expert (L{l}, E{eid}) must be 4 KiB aligned");
                assert_eq!(io_loc.file_offset % EXPERT_ALIGN, 0);
                assert_eq!(io_loc.padded_len as u64 % EXPERT_ALIGN, 0);
                assert_eq!(had, 6);
                assert_eq!(io_had, 6);
                assert_eq!(ws.expert_bytes(l, eid).unwrap().len(), len);
                assert_eq!(
                    ws.expert_bytes(l, eid).unwrap(),
                    ws_leg.expert_bytes(l, eid).unwrap(),
                    "aligned and legacy mixed expert payloads must match byte-for-byte"
                );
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

        for p in [gguf, out_mix, out_mix_legacy, out_mix_repacked, rep_path] {
            let _ = std::fs::remove_file(&p);
        }
        let _ = std::fs::remove_dir_all(&calib_dir);
    }

    fn build_tiny_hf_minicpm5_moe_dir(
        dir: &Path,
        config_json: &str,
        num_layers: usize,
        first_moe_layer: usize,
        num_experts: usize,
        n_shared: usize,
        extra_bias: bool,
    ) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), config_json).unwrap();
        write_minimal_hf_byte_tokenizer(&dir.join("tokenizer.json"));

        let hs = 64usize;
        let dense_inter = 128usize;
        let exp_inter = 64usize;
        let sh_inter = n_shared * exp_inter;
        let vocab = 260usize;
        let q_rows = 128usize; // gated: 2 * (4 * 16)
        let kv_dim = 32usize;  // 2 * 16
        let q_dim = 64usize;   // 4 * 16

        let make_bf16 = |n: usize, seed: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i.wrapping_mul(17).wrapping_add(seed * 31)) % 101) as f32 - 50.0) * 0.01;
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        };
        let make_f32_bias = |n: usize, seed: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = ((i as f32) - (n as f32) * 0.5 + (seed as f32) * 0.1) * 0.05;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };

        let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
        owned.push(("model.embed_tokens.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], make_bf16(vocab * hs, 1)));
        owned.push(("lm_head.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], make_bf16(vocab * hs, 2)));
        owned.push(("model.norm.weight".into(), "BF16".into(), vec![hs as u64], make_bf16(hs, 3)));

        for l in 0..num_layers {
            let p = format!("model.layers.{l}");
            owned.push((format!("{p}.input_layernorm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 10 + l)));
            owned.push((format!("{p}.post_attention_layernorm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 20 + l)));
            owned.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![q_rows as u64, hs as u64], make_bf16(q_rows * hs, 30 + l)));
            owned.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], make_bf16(kv_dim * hs, 40 + l)));
            owned.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], make_bf16(kv_dim * hs, 50 + l)));
            owned.push((format!("{p}.self_attn.o_proj.weight"), "BF16".into(), vec![hs as u64, q_dim as u64], make_bf16(hs * q_dim, 60 + l)));
            if extra_bias && l == 0 {
                owned.push((format!("{p}.self_attn.q_proj.bias"), "BF16".into(), vec![q_rows as u64], make_bf16(q_rows, 999)));
            }
            if l < first_moe_layer {
                owned.push((format!("{p}.mlp.gate_proj.weight"), "BF16".into(), vec![dense_inter as u64, hs as u64], make_bf16(dense_inter * hs, 70 + l)));
                owned.push((format!("{p}.mlp.up_proj.weight"), "BF16".into(), vec![dense_inter as u64, hs as u64], make_bf16(dense_inter * hs, 80 + l)));
                owned.push((format!("{p}.mlp.down_proj.weight"), "BF16".into(), vec![hs as u64, dense_inter as u64], make_bf16(hs * dense_inter, 90 + l)));
            } else {
                owned.push((format!("{p}.mlp.gate.weight"), "BF16".into(), vec![num_experts as u64, hs as u64], make_bf16(num_experts * hs, 100 + l)));
                owned.push((format!("{p}.mlp.gate.e_score_correction_bias"), "F32".into(), vec![num_experts as u64], make_f32_bias(num_experts, 110 + l)));
                if sh_inter > 0 {
                    owned.push((format!("{p}.mlp.shared_experts.gate_proj.weight"), "BF16".into(), vec![sh_inter as u64, hs as u64], make_bf16(sh_inter * hs, 120 + l)));
                    owned.push((format!("{p}.mlp.shared_experts.up_proj.weight"), "BF16".into(), vec![sh_inter as u64, hs as u64], make_bf16(sh_inter * hs, 130 + l)));
                    owned.push((format!("{p}.mlp.shared_experts.down_proj.weight"), "BF16".into(), vec![hs as u64, sh_inter as u64], make_bf16(hs * sh_inter, 140 + l)));
                }
                for e in 0..num_experts {
                    owned.push((format!("{p}.mlp.experts.{e}.gate_proj.weight"), "BF16".into(), vec![exp_inter as u64, hs as u64], make_bf16(exp_inter * hs, 200 + l * 32 + e)));
                    owned.push((format!("{p}.mlp.experts.{e}.up_proj.weight"), "BF16".into(), vec![exp_inter as u64, hs as u64], make_bf16(exp_inter * hs, 300 + l * 32 + e)));
                    owned.push((format!("{p}.mlp.experts.{e}.down_proj.weight"), "BF16".into(), vec![hs as u64, exp_inter as u64], make_bf16(hs * exp_inter, 400 + l * 32 + e)));
                }
            }
        }

        // Split across 2 shards with index.json to test sharded streaming.
        let split = owned.len() / 2;
        let s0 = "model-00001-of-00002.safetensors";
        let s1 = "model-00002-of-00002.safetensors";
        let refs0: Vec<(&str, &str, Vec<u64>, &[u8])> = owned[..split]
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
            .collect();
        let refs1: Vec<(&str, &str, Vec<u64>, &[u8])> = owned[split..]
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
            .collect();
        write_minimal_safetensors(&dir.join(s0), &refs0);
        write_minimal_safetensors(&dir.join(s1), &refs1);
        let mut wm = String::from("{\"weight_map\":{");
        for (i, (n, _, _, _)) in owned.iter().enumerate() {
            if i > 0 {
                wm.push(',');
            }
            let shard = if i < split { s0 } else { s1 };
            wm.push_str(&format!("\"{n}\":\"{shard}\""));
        }
        wm.push_str("}}");
        std::fs::write(dir.join("model.safetensors.index.json"), wm).unwrap();
    }

    #[test]
    fn pack_hf_minicpm5_moe_profiles_and_3d_layout() {
        // 6 layers: layer 0 dense, layers 1..=5 MoE -> in q3m: edge MoE layers {1,2,4,5} are Q4, middle {3} is Q3!
        let cfg_json = r#"{
            "model_type": "minicpm5_moe",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 0,
            "eos_token_id": [1, 257],
            "moe_intermediate_size": 64,
            "n_routed_experts": 6,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true
        }"#;
        let dir = test_tmp_file("hf_minicpm5_moe");
        build_tiny_hf_minicpm5_moe_dir(&dir, cfg_json, 6, 1, 6, 1, false);

        // 1. Q3M: edge MoE layers (1,2,4,5) Q4, middle (3) Q3; trunk/shared/layer0/head Q4
        let out_q3m = test_tmp_file("hf_minicpm5_moe_q3m.aegon");
        let mut events = Vec::new();
        let sum = pack_file(&dir, &out_q3m, &PackOptions::new(PackProfile::Q3M), &mut |p| {
            events.push(p);
            true
        })
        .unwrap();
        assert_eq!(sum.arch, ModelArch::GqaDense);
        assert_progress_monotonic_to_one(&events);

        let ws = WeightSource::open(&out_q3m).unwrap();
        assert_eq!(ws.arch(), ModelArch::GqaDense);
        let cfg = ws.load_qwen35_config().unwrap();
        assert!(cfg.gated_attention && !cfg.qk_norm);
        let moe = cfg.moe.as_ref().expect("moe config must be present");
        assert_eq!(moe.num_experts, 6);
        assert_eq!(moe.top_k, 2);
        assert_eq!(moe.expert_intermediate, 64);
        assert_eq!(moe.shared_intermediate, 64);
        assert_eq!(moe.first_moe_layer, 1);
        assert_eq!(moe.routed_scaling, 3.66);
        assert_eq!(moe.norm_eps, 1e-20);

        // Layer 0 dense FFN Q4; attention Q4 everywhere
        assert!(ws.has_tensor("blk.0.ffn_gate.weight"));
        assert!(!ws.has_tensor("blk.0.ffn_gate_exps.weight"));
        assert!(!ws.is_q3_g32("blk.0.ffn_gate.weight"));
        assert!(!ws.is_q3_g32("blk.3.attn_q.weight"));
        assert!(!ws.is_q3_g32("blk.3.ffn_gate_shexp.weight"));
        for l in 1..6 {
            let expected_dt = if l == 3 { DType::Q3G32 } else { DType::Q4G32 };
            let g = ws.aegon_expert_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap();
            assert_eq!(g.dtype, expected_dt, "layer {l} gate_exps dtype");
            assert_eq!((g.num_experts, g.rows, g.cols, g.had_log2), (6, 64, 64, 0));
            assert_eq!(g.expert_stride % 128, 0);
            assert_eq!(g.bytes.len(), 6 * g.expert_stride);
            // Every expert addressable by offset via WeightSource::expert_matrix
            for e in 0..6 {
                let v = ws.expert_matrix(&format!("blk.{l}.ffn_down_exps.weight"), e).unwrap();
                match expected_dt {
                    DType::Q3G32 => assert!(matches!(v, TensorView::AegonQ3Soa { rows: 64, cols: 64, .. })),
                    DType::Q4G32 => assert!(matches!(v, TensorView::AegonQ4Soa { rows: 64, cols: 64, .. })),
                    _ => unreachable!(),
                }
            }
            assert_eq!(ws.read_f32_vec(&format!("blk.{l}.ffn_gate_inp.weight")).unwrap().len(), 6 * 64);
            assert_eq!(ws.read_f32_vec(&format!("blk.{l}.exp_probs_b.bias")).unwrap().len(), 6);
        }

        // 2. Q4, Q2M (rotated Q2_G32 experts), and BF16 profiles
        let out_q4 = test_tmp_file("hf_minicpm5_moe_q4.aegon");
        pack_file(&dir, &out_q4, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
        let ws_q4 = WeightSource::open(&out_q4).unwrap();
        for l in 1..6 {
            assert_eq!(ws_q4.aegon_expert_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap().dtype, DType::Q4G32);
        }

        let out_q2m = test_tmp_file("hf_minicpm5_moe_q2m.aegon");
        pack_file(&dir, &out_q2m, &PackOptions::new(PackProfile::Q2M), &mut |_| true).unwrap();
        let ws_q2m = WeightSource::open(&out_q2m).unwrap();
        assert!(!ws_q2m.has_aegon_experts(0));
        assert!(ws_q2m.has_tensor("blk.0.ffn_gate.weight"));
        let expected_q2_payload = ExpertDType::Q2G32.record_bytes(64, 64);
        let expected_q2_stride = align_up(expected_q2_payload as u64, EXPERT_ALIGN) as usize;
        assert_eq!(ws_q2m.max_expert_bytes(), expected_q2_payload);
        assert_eq!(ws_q2m.max_expert_padded_bytes(), expected_q2_stride);
        for l in 1..6 {
            assert!(ws_q2m.has_aegon_experts(l));
            assert!(!ws_q2m.has_tensor(&format!("blk.{l}.ffn_gate_exps.weight")));
            assert_eq!(ws_q2m.layer_expert_had_log2(l), 6);
            assert_eq!(ws_q2m.layer_expert_dtypes(l).unwrap(), vec![ExpertDType::Q2G32; 6]);
            for e in 0..6 {
                let loc = ws_q2m.aegon_expert_location(l, e).unwrap();
                assert!(loc.aligned_4k);
                assert_eq!(loc.file_offset % EXPERT_ALIGN, 0);
                assert_eq!(loc.payload_len, expected_q2_payload);
                assert_eq!(loc.padded_len, expected_q2_stride);
                assert_eq!(ws_q2m.expert_bytes(l, e).unwrap().len(), expected_q2_payload);
            }
            assert_eq!(ws_q2m.hadamard_log2(&format!("blk.{l}.attn_q.weight")), 0);
            assert_eq!(ws_q2m.hadamard_log2(&format!("blk.{l}.ffn_gate_shexp.weight")), 0);
        }

        let out_bf16 = test_tmp_file("hf_minicpm5_moe_bf16.aegon");
        pack_file(&dir, &out_bf16, &PackOptions::new(PackProfile::Bf16), &mut |_| true).unwrap();
        let ws_bf16 = WeightSource::open(&out_bf16).unwrap();
        let gb = ws_bf16.aegon_expert_tensor("blk.3.ffn_gate_exps.weight").unwrap();
        assert_eq!(gb.dtype, DType::BF16);
        assert!(matches!(
            ws_bf16.expert_matrix("blk.3.ffn_gate_exps.weight", 2).unwrap(),
            TensorView::Gguf { ggml_type: crate::gguf::GgmlType::BF16, rows: 64, cols: 64, .. }
        ));

        for p in [&out_q3m, &out_q4, &out_q2m, &out_bf16] {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_hf_minicpm5_moe_rejects_unsupported_configs_and_biases() {
        let base = |extra: &str| {
            format!(
                r#"{{
                    "model_type": "minicpm5_moe",
                    "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
                    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 5000000,
                    "hidden_act": "silu", "tie_word_embeddings": false,
                    "moe_intermediate_size": 64, "n_routed_experts": 4, "n_shared_experts": 1,
                    "num_experts_per_tok": 2, "first_k_dense_replace": 1,
                    "routed_scaling_factor": 3.66,
                    {extra}
                    "bos_token_id": 0
                }}"#
            )
        };
        let bad = [
            base(r#""n_group": 2,"#),
            base(r#""topk_group": 2,"#),
            base(r#""norm_topk_prob": false,"#),
            base(r#""use_gated_attention": false,"#),
            base(r#""attention_bias": true,"#),
            base(r#""mlp_layer_types": ["sparse", "dense"],"#),
            r#"{
                "model_type": "minicpm5_moe",
                "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 5000000,
                "hidden_act": "gelu", "moe_intermediate_size": 64,
                "n_routed_experts": 4, "num_experts_per_tok": 2
            }"#
            .to_string(),
        ];

        let dir = test_tmp_file("hf_minicpm5_moe_reject");
        let out = test_tmp_file("hf_minicpm5_moe_reject.aegon");
        for (i, cfg) in bad.iter().enumerate() {
            build_tiny_hf_minicpm5_moe_dir(&dir, cfg, 2, 1, 4, 1, false);
            let err = pack_file(&dir, &out, &PackOptions::new(PackProfile::Q4), &mut |_| true)
                .expect_err(&format!("case {i} must be rejected"));
            assert!(matches!(err, PackError::Format(_)), "case {i}: {err:?}");
        }

        // Extra .bias tensor rejected even when config has valid options
        build_tiny_hf_minicpm5_moe_dir(&dir, &base(""), 2, 1, 4, 1, true);
        let err = pack_file(&dir, &out, &PackOptions::new(PackProfile::Q4), &mut |_| true)
            .expect_err("extra .bias tensor must be rejected");
        assert!(matches!(err, PackError::Format(_)), "{err:?}");

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&out);
    }

    fn build_tiny_hf_lfm3_dir(dir: &Path, config_json: &str, extra_conv_bias: bool) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), config_json).unwrap();
        write_minimal_hf_byte_tokenizer(&dir.join("tokenizer.json"));

        let hs = 64usize;
        let inter = 128usize;
        let vocab = 260usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 16usize;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let conv_k = 7usize;

        let make_bf16 = |n: usize, seed: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i.wrapping_mul(17).wrapping_add(seed * 31)) % 101) as f32 - 50.0) * 0.01;
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        };
        // Distinctive per-row values for Q/K and per-element values for q_norm/k_norm to test permutation!
        let make_tagged_rows_bf16 = |rows: usize, cols: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                let v = (r as f32 + 1.0) * 0.01;
                let b = f32_to_bf16(v).to_le_bytes();
                for _ in 0..cols {
                    out.extend_from_slice(&b);
                }
            }
            out
        };
        let make_ramp_bf16 = |n: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (i as f32 + 1.0) * 0.1;
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        };

        let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
        owned.push(("model.embed_tokens.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], make_bf16(vocab * hs, 1)));
        owned.push(("model.embedding_norm.weight".into(), "BF16".into(), vec![hs as u64], make_bf16(hs, 2)));

        // 4 layers: conv, full_attention, sliding_attention, conv
        let kinds = ["conv", "full_attention", "sliding_attention", "conv"];
        for (l, &k) in kinds.iter().enumerate() {
            let p = format!("model.layers.{l}");
            owned.push((format!("{p}.operator_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 10 + l)));
            owned.push((format!("{p}.ffn_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 20 + l)));
            owned.push((format!("{p}.post_operator_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 30 + l)));
            owned.push((format!("{p}.post_ffn_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 40 + l)));
            if k == "conv" {
                owned.push((format!("{p}.conv.in_proj.weight"), "BF16".into(), vec![(3 * hs) as u64, hs as u64], make_bf16(3 * hs * hs, 50 + l)));
                owned.push((format!("{p}.conv.out_proj.weight"), "BF16".into(), vec![hs as u64, hs as u64], make_bf16(hs * hs, 60 + l)));
                owned.push((format!("{p}.conv.conv.weight"), "BF16".into(), vec![hs as u64, 1, conv_k as u64], make_bf16(hs * conv_k, 70 + l)));
                if extra_conv_bias && l == 0 {
                    owned.push((format!("{p}.conv.conv.bias"), "BF16".into(), vec![hs as u64], make_bf16(hs, 999)));
                }
            } else {
                owned.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![q_dim as u64, hs as u64], make_tagged_rows_bf16(q_dim, hs)));
                owned.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], make_tagged_rows_bf16(kv_dim, hs)));
                owned.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], make_bf16(kv_dim * hs, 80 + l)));
                owned.push((format!("{p}.self_attn.o_proj.weight"), "BF16".into(), vec![hs as u64, q_dim as u64], make_bf16(hs * q_dim, 90 + l)));
                owned.push((format!("{p}.self_attn.q_norm.weight"), "BF16".into(), vec![hd as u64], make_ramp_bf16(hd)));
                owned.push((format!("{p}.self_attn.k_norm.weight"), "BF16".into(), vec![hd as u64], make_ramp_bf16(hd)));
                owned.push((format!("{p}.self_attn.gate_proj.weight"), "BF16".into(), vec![n_heads as u64, hs as u64], make_bf16(n_heads * hs, 100 + l)));
            }
            owned.push((format!("{p}.feed_forward.w1.weight"), "BF16".into(), vec![inter as u64, hs as u64], make_bf16(inter * hs, 110 + l)));
            owned.push((format!("{p}.feed_forward.w3.weight"), "BF16".into(), vec![inter as u64, hs as u64], make_bf16(inter * hs, 120 + l)));
            owned.push((format!("{p}.feed_forward.w2.weight"), "BF16".into(), vec![hs as u64, inter as u64], make_bf16(hs * inter, 130 + l)));
        }
        let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
            .collect();
        write_minimal_safetensors(&dir.join("model.safetensors"), &refs);
    }

    #[test]
    fn pack_hf_lfm3_reorder_and_config_validation() {
        let valid_cfg = r#"{
            "model_type": "lfm3",
            "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "norm_eps": 1e-5, "conv_L_cache": 7, "conv_bias": false,
            "layer_types": ["conv", "full_attention", "sliding_attention", "conv"],
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
            },
            "sliding_window": 256, "tie_word_embeddings": true, "use_sandwich_norm": true,
            "bos_token_id": 0, "eos_token_id": 1
        }"#;
        let dir = test_tmp_file("hf_lfm3");
        let out_bf16 = test_tmp_file("hf_lfm3_bf16.aegon");
        let out_q4 = test_tmp_file("hf_lfm3_q4.aegon");
        build_tiny_hf_lfm3_dir(&dir, valid_cfg, false);

        pack_file(&dir, &out_bf16, &PackOptions::new(PackProfile::Bf16), &mut |_| true).unwrap();
        pack_file(&dir, &out_q4, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
        let ws = WeightSource::open(&out_bf16).unwrap();
        let cfg = ws.load_qwen35_config().unwrap();
        assert!(cfg.qk_norm && !cfg.gated_attention && cfg.tie_word_embeddings);
        assert_eq!(cfg.rotary_dim, 8);
        assert!((cfg.rope_theta - 1000.0).abs() < 1e-3);
        let cm = cfg.conv_mix.as_ref().expect("conv_mix must be set");
        assert_eq!(cm.conv_kernel, 7);
        assert!(cm.sandwich_norm && cm.head_gate);
        assert_eq!(cm.sliding_window, 256);
        assert_eq!(cm.sliding_rope_theta, 10000.0);

        // Full-attention layer 1 q_norm/k_norm ARE reordered [0..4, 8..12, 4..8, 12..16];
        // Sliding-attention layer 2 q_norm/k_norm are NOT reordered!
        let perm = [0usize, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15];
        let qn_full = ws.read_f32_vec("blk.1.attn_q_norm.weight").unwrap();
        let qn_slide = ws.read_f32_vec("blk.2.attn_q_norm.weight").unwrap();
        for d in 0..16 {
            let expected_full = bf16_to_f32(f32_to_bf16((perm[d] as f32 + 1.0) * 0.1));
            let expected_slide = bf16_to_f32(f32_to_bf16((d as f32 + 1.0) * 0.1));
            assert_eq!(qn_full[d], expected_full, "full q_norm[{d}]");
            assert_eq!(qn_slide[d], expected_slide, "slide q_norm[{d}]");
        }
        // Full-attention layer 1 attn_q rows are reordered per head; layer 2 is untouched
        let mut row = vec![0.0f32; 64];
        for h in 0..4 {
            for d in 0..16 {
                ws.lookup_row_f32("blk.1.attn_q.weight", h * 16 + d, &mut row).unwrap();
                let want = bf16_to_f32(f32_to_bf16(((h * 16 + perm[d]) as f32 + 1.0) * 0.01));
                assert_eq!(row[0], want, "full attn_q head={h} d={d}");
                ws.lookup_row_f32("blk.2.attn_q.weight", h * 16 + d, &mut row).unwrap();
                let want_s = bf16_to_f32(f32_to_bf16(((h * 16 + d) as f32 + 1.0) * 0.01));
                assert_eq!(row[0], want_s, "slide attn_q head={h} d={d}");
            }
        }
        assert_eq!(ws.read_f32_vec("blk.0.shortconv.conv.weight").unwrap().len(), 64 * 7);
        assert_eq!(ws.read_f32_vec("blk.1.attn_head_gate.weight").unwrap().len(), 4 * 64);
        assert_eq!(ws.read_f32_vec("blk.1.post_op_norm.weight").unwrap().len(), 64);
        assert_eq!(ws.read_f32_vec("blk.1.post_ffn_norm.weight").unwrap().len(), 64);

        // Rejection tests: conv_bias=true, bad rope_type, extra conv bias tensor
        let bad_conv_bias = valid_cfg.replace("\"conv_bias\": false", "\"conv_bias\": true");
        let bad_rope = valid_cfg.replace("\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"");
        let out_bad = test_tmp_file("hf_lfm3_bad.aegon");
        for bad in [&bad_conv_bias, &bad_rope] {
            build_tiny_hf_lfm3_dir(&dir, bad, false);
            assert!(pack_file(&dir, &out_bad, &PackOptions::new(PackProfile::Q4), &mut |_| true).is_err());
        }
        build_tiny_hf_lfm3_dir(&dir, valid_cfg, true);
        assert!(pack_file(&dir, &out_bad, &PackOptions::new(PackProfile::Q4), &mut |_| true).is_err());

        for p in [&out_bf16, &out_q4, &out_bad] {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_hf_lfm2_moe_profiles_and_validation() {
        let cfg_json = r#"{
            "model_type": "lfm2_moe",
            "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "norm_eps": 1e-5, "conv_L_cache": 3, "conv_bias": false,
            "layer_types": ["conv", "full_attention", "conv", "conv", "full_attention", "conv"],
            "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"},
            "tie_word_embeddings": true,
            "num_dense_layers": 1, "num_experts": 6, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "norm_topk_prob": true,
            "routed_scaling_factor": 1.0, "use_expert_bias": true,
            "bos_token_id": 0, "eos_token_id": 1
        }"#;
        let dir = test_tmp_file("hf_lfm2_moe");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();
        write_minimal_hf_byte_tokenizer(&dir.join("tokenizer.json"));

        let hs = 64usize;
        let inter = 128usize;
        let exp_inter = 64usize;
        let n_exp = 6usize;
        let vocab = 260usize;
        let make_bf16 = |n: usize, seed: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i.wrapping_mul(19).wrapping_add(seed * 23)) % 97) as f32 - 48.0) * 0.01;
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        };
        let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
        owned.push(("model.embed_tokens.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], make_bf16(vocab * hs, 1)));
        owned.push(("model.embedding_norm.weight".into(), "BF16".into(), vec![hs as u64], make_bf16(hs, 2)));
        let kinds = ["conv", "full_attention", "conv", "conv", "full_attention", "conv"];
        for (l, &k) in kinds.iter().enumerate() {
            let p = format!("model.layers.{l}");
            owned.push((format!("{p}.operator_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 10 + l)));
            owned.push((format!("{p}.ffn_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 20 + l)));
            if k == "conv" {
                owned.push((format!("{p}.conv.in_proj.weight"), "BF16".into(), vec![(3 * hs) as u64, hs as u64], make_bf16(3 * hs * hs, 30 + l)));
                owned.push((format!("{p}.conv.out_proj.weight"), "BF16".into(), vec![hs as u64, hs as u64], make_bf16(hs * hs, 40 + l)));
                owned.push((format!("{p}.conv.conv.weight"), "BF16".into(), vec![hs as u64, 1, 3], make_bf16(hs * 3, 50 + l)));
            } else {
                owned.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![64, hs as u64], make_bf16(64 * hs, 60 + l)));
                owned.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![32, hs as u64], make_bf16(32 * hs, 70 + l)));
                owned.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![32, hs as u64], make_bf16(32 * hs, 80 + l)));
                owned.push((format!("{p}.self_attn.out_proj.weight"), "BF16".into(), vec![hs as u64, 64], make_bf16(hs * 64, 90 + l)));
                owned.push((format!("{p}.self_attn.q_layernorm.weight"), "BF16".into(), vec![16], make_bf16(16, 91 + l)));
                owned.push((format!("{p}.self_attn.k_layernorm.weight"), "BF16".into(), vec![16], make_bf16(16, 92 + l)));
            }
            if l == 0 {
                owned.push((format!("{p}.feed_forward.w1.weight"), "BF16".into(), vec![inter as u64, hs as u64], make_bf16(inter * hs, 100 + l)));
                owned.push((format!("{p}.feed_forward.w3.weight"), "BF16".into(), vec![inter as u64, hs as u64], make_bf16(inter * hs, 110 + l)));
                owned.push((format!("{p}.feed_forward.w2.weight"), "BF16".into(), vec![hs as u64, inter as u64], make_bf16(hs * inter, 120 + l)));
            } else {
                owned.push((format!("{p}.feed_forward.gate.weight"), "BF16".into(), vec![n_exp as u64, hs as u64], make_bf16(n_exp * hs, 130 + l)));
                let bias: Vec<u8> = (0..n_exp).flat_map(|e| ((e as f32) * 0.02).to_le_bytes()).collect();
                owned.push((format!("{p}.feed_forward.expert_bias"), "F32".into(), vec![n_exp as u64], bias));
                for e in 0..n_exp {
                    owned.push((format!("{p}.feed_forward.experts.{e}.w1.weight"), "BF16".into(), vec![exp_inter as u64, hs as u64], make_bf16(exp_inter * hs, 200 + l * 16 + e)));
                    owned.push((format!("{p}.feed_forward.experts.{e}.w3.weight"), "BF16".into(), vec![exp_inter as u64, hs as u64], make_bf16(exp_inter * hs, 300 + l * 16 + e)));
                    owned.push((format!("{p}.feed_forward.experts.{e}.w2.weight"), "BF16".into(), vec![hs as u64, exp_inter as u64], make_bf16(hs * exp_inter, 400 + l * 16 + e)));
                }
            }
        }
        let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
            .collect();
        write_minimal_safetensors(&dir.join("model.safetensors"), &refs);

        let out_q3m = test_tmp_file("hf_lfm2_moe_q3m.aegon");
        pack_file(&dir, &out_q3m, &PackOptions::new(PackProfile::Q3M), &mut |_| true).unwrap();
        let ws = WeightSource::open(&out_q3m).unwrap();
        let cfg = ws.load_qwen35_config().unwrap();
        let moe = cfg.moe.as_ref().unwrap();
        assert_eq!(moe.num_experts, 6);
        assert_eq!(moe.top_k, 2);
        assert_eq!(moe.shared_intermediate, 0);
        assert_eq!(moe.norm_eps, 1e-6);
        assert_eq!(moe.routed_scaling, 1.0);
        assert_eq!(cfg.conv_mix.as_ref().unwrap().conv_kernel, 3);
        // Edge MoE layers (1,2,4,5) Q4; middle MoE layer (3) Q3
        assert_eq!(ws.aegon_expert_tensor("blk.1.ffn_gate_exps.weight").unwrap().dtype, DType::Q4G32);
        assert_eq!(ws.aegon_expert_tensor("blk.3.ffn_gate_exps.weight").unwrap().dtype, DType::Q3G32);
        assert_eq!(ws.aegon_expert_tensor("blk.5.ffn_gate_exps.weight").unwrap().dtype, DType::Q4G32);
        assert!(!ws.has_tensor("blk.3.ffn_gate_shexp.weight"));

        // Reject norm_topk_prob=false
        std::fs::write(dir.join("config.json"), cfg_json.replace("\"norm_topk_prob\": true", "\"norm_topk_prob\": false")).unwrap();
        let out_bad = test_tmp_file("hf_lfm2_moe_bad.aegon");
        assert!(pack_file(&dir, &out_bad, &PackOptions::new(PackProfile::Q4), &mut |_| true).is_err());

        for p in [&out_q3m, &out_bad] {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_and_repack_qwen4_moe_4k_alignment_roundtrip() {
        let gguf = test_tmp_file("qwen4_moe_align4k.gguf");
        build_tiny_qwen4_moe_gguf(&gguf);

        // Test both Q2_G32 (unrotated Q4 profile), Q2_G64 (Q3M profile), and rotated Q2_G32 (Q2M profile)
        for (tag, profile, moe_g64) in [
            ("q2g32", PackProfile::Q4, false),
            ("q2g64", PackProfile::Q3M, true),
            ("q2m_rot", PackProfile::Q2M, false),
        ] {
            let legacy_path = test_tmp_file(&format!("qwen4_moe_{tag}_legacy.aegon"));
            let aligned_path = test_tmp_file(&format!("qwen4_moe_{tag}_aligned.aegon"));
            let repacked_path = test_tmp_file(&format!("qwen4_moe_{tag}_repacked.aegon"));
            let repacked2_path = test_tmp_file(&format!("qwen4_moe_{tag}_repacked2.aegon"));

            let mut legacy_opts = PackOptions::new(profile);
            legacy_opts.moe_q2_g64 = moe_g64;
            legacy_opts.align_experts_4k = false;

            let mut aligned_opts = PackOptions::new(profile);
            aligned_opts.moe_q2_g64 = moe_g64;
            aligned_opts.align_experts_4k = true;

            pack_file(&gguf, &legacy_path, &legacy_opts, &mut |_| true).unwrap();
            pack_file(&gguf, &aligned_path, &aligned_opts, &mut |_| true).unwrap();

            let rep_sum = repack_aegon_align_4k(&legacy_path, &repacked_path, true, false).unwrap();
            assert_eq!(rep_sum.aligned_expert_tensors, 2);
            assert_eq!(rep_sum.total_experts_verified, 20);

            // Idempotency: repacking an already-aligned archive succeeds and matches byte-for-byte
            let rep_sum2 = repack_aegon_align_4k(&repacked_path, &repacked2_path, true, false).unwrap();
            assert_eq!(rep_sum2.output_bytes, rep_sum.output_bytes);
            assert_eq!(
                std::fs::read(&repacked_path).unwrap(),
                std::fs::read(&repacked2_path).unwrap()
            );

            // Freshly packed aligned file and repacked legacy file must be byte-for-byte identical!
            assert_eq!(
                std::fs::read(&aligned_path).unwrap(),
                std::fs::read(&repacked_path).unwrap(),
                "aligned pack and repacked legacy archive diverged for {tag}"
            );

            // Reject overwriting source in place
            assert!(repack_aegon_align_4k(&legacy_path, &legacy_path, true, false).is_err());

            let ws_legacy = WeightSource::open(&legacy_path).unwrap();
            let ws_aligned = WeightSource::open(&aligned_path).unwrap();
            let ws_repacked = WeightSource::open(&repacked_path).unwrap();

            let exp_had = if profile == PackProfile::Q2M { 6 } else { 0 };
            let exp_tensor_suffix = if moe_g64 { "exps_q2g64" } else { "exps_q2g32" };

            for l in 0..2 {
                let tname = format!("blk.{l}.{exp_tensor_suffix}");
                assert_eq!(ws_legacy.hadamard_log2(&tname), exp_had);
                assert_eq!(ws_aligned.hadamard_log2(&tname), exp_had);
                assert_eq!(ws_repacked.hadamard_log2(&tname), exp_had);

                // Inspect raw TensorEntry flags and padding on aligned file
                if let WeightSource::Aegon(af_leg) = &ws_legacy {
                    let (el, _) = af_leg.tensor(&tname).unwrap();
                    assert!(!el.is_expert_align_4k());
                }
                if let WeightSource::Aegon(af_al) = &ws_aligned {
                    let (ea, raw_bytes) = af_al.tensor(&tname).unwrap();
                    assert!(ea.is_expert_align_4k());
                    assert_eq!(ea.data_offset % EXPERT_ALIGN, 0);
                    assert_eq!(ea.shape[1] % EXPERT_ALIGN, 0);
                    let stride = ea.shape[1] as usize;
                    let loc0 = ws_aligned.aegon_expert_location(l, 0).unwrap();
                    assert!(loc0.payload_len < loc0.padded_len);
                    for eid in 0..10 {
                        let tail = &raw_bytes[eid * stride + loc0.payload_len..(eid + 1) * stride];
                        assert!(tail.iter().all(|&b| b == 0), "non-zero padding in {tname}[{eid}]");
                    }
                }

                for eid in 0..10 {
                    let loc_leg = ws_legacy.aegon_expert_location(l, eid).unwrap();
                    let loc_al = ws_aligned.aegon_expert_location(l, eid).unwrap();
                    let loc_rep = ws_repacked.aegon_expert_location(l, eid).unwrap();

                    assert_eq!(loc_leg.payload_len, loc_leg.padded_len);
                    assert!(!loc_leg.aligned_4k, "tiny synthetic legacy expert should not be 4K-aligned");

                    assert_eq!(loc_al, loc_rep);
                    assert!(loc_al.aligned_4k);
                    assert_eq!(loc_al.file_offset % EXPERT_ALIGN, 0);
                    assert_eq!(loc_al.padded_len as u64 % EXPERT_ALIGN, 0);
                    assert_eq!(loc_al.payload_len, loc_leg.payload_len);
                    assert_eq!(
                        loc_al.padded_len as u64,
                        align_up(loc_leg.payload_len as u64, EXPERT_ALIGN)
                    );

                    // Payload slices returned by legacy and aligned loaders must be byte-identical
                    let (s_leg, s_al, s_rep) = if moe_g64 {
                        (
                            ws_legacy.aegon_q2g64_expert(l, eid).unwrap(),
                            ws_aligned.aegon_q2g64_expert(l, eid).unwrap(),
                            ws_repacked.aegon_q2g64_expert(l, eid).unwrap(),
                        )
                    } else {
                        (
                            ws_legacy.aegon_q2g32_expert(l, eid).unwrap(),
                            ws_aligned.aegon_q2g32_expert(l, eid).unwrap(),
                            ws_repacked.aegon_q2g32_expert(l, eid).unwrap(),
                        )
                    };
                    assert_eq!(s_leg.len(), loc_leg.payload_len);
                    assert_eq!(s_al, s_leg, "payload mismatch between legacy and aligned for {tag} l={l} e={eid}");
                    assert_eq!(s_rep, s_leg, "payload mismatch between legacy and repacked for {tag} l={l} e={eid}");
                }
            }

            for p in [&legacy_path, &aligned_path, &repacked_path, &repacked2_path] {
                let _ = std::fs::remove_file(p);
            }
        }
        let _ = std::fs::remove_file(&gguf);
    }

    #[test]
    fn pack_hf_gqa_dense_moe_stage3_gptq_mixed_estimator_and_repack() {
        // 4 layers: layer 0 dense, layers 1..4 MoE (6 experts, top_k=2, hs=64, exp_inter=64)
        let cfg_json = r#"{
            "model_type": "minicpm5_moe",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 0,
            "eos_token_id": [1, 257],
            "moe_intermediate_size": 64,
            "n_routed_experts": 6,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true
        }"#;
        let dir = test_tmp_file("hf_gqa_moe_stage3");
        build_tiny_hf_minicpm5_moe_dir(&dir, cfg_json, 4, 1, 6, 1, false);

        // 1. Estimator works for GqaDense-MoE across budgets 1.0 / 1.15 / 1.3 / 1.4 (all-Q3)
        let mut prev_bytes = 0u64;
        for (budget, expect_mixed) in [(1.00, true), (1.15, true), (1.30, true), (1.40, false)] {
            let mut opts = PackOptions::new(PackProfile::Q2M);
            opts.moe_mixed_budget = Some(budget);
            let est = estimate_pack_plan(&dir, &opts).unwrap();
            assert_eq!(est.arch, ModelArch::GqaDense);
            assert_eq!(est.arch_id, ArchId::GqaDense);
            assert!(est.estimated_payload_bytes > prev_bytes);
            prev_bytes = est.estimated_payload_bytes;
            if !expect_mixed {
                let mut opts_mix = PackOptions::new(PackProfile::Q2M);
                opts_mix.moe_mixed_budget = Some(1.15);
                let est_mix = estimate_pack_plan(&dir, &opts_mix).unwrap();
                assert!(est.planned_tensor_count < est_mix.planned_tensor_count);
            }
        }

        // 2. Build synthetic calibration capture omitting layer00.* (first_moe_layer=1),
        //    with topk=2, experts=6, layers=4, and routing weights scaled by 3.66.
        let calib_dir = test_tmp_file("hf_gqa_moe_stage3_calib");
        let _ = std::fs::remove_dir_all(&calib_dir);
        std::fs::create_dir_all(&calib_dir).unwrap();
        let n_tok = 96usize;
        let hs = 64usize;
        let topk = 2usize;
        let num_experts = 6usize;
        std::fs::write(
            calib_dir.join("meta.txt"),
            format!(
                "version=1\nmodel=synth\nhidden={hs}\nlayers=4\ntopk={topk}\nexperts={num_experts}\ntokens={n_tok}\ndocs=4\ndoc_lens=24,24,24,24\n"
            ),
        )
        .unwrap();
        let mut st = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for l in 1..4usize {
            let mut xb = Vec::with_capacity(n_tok * hs * 2);
            let mut eb = Vec::with_capacity(n_tok * topk);
            let mut wb = Vec::with_capacity(n_tok * topk * 2);
            // Correlated low-rank + strong-channel activations so GPTQ beats RTN substantially.
            let mut basis = vec![0.0f32; 8 * hs];
            for v in &mut basis {
                *v = next_f();
            }
            for t in 0..n_tok {
                let mut x = vec![0.0f32; hs];
                for k in 0..8 {
                    let c = next_f() * (if k < 2 { 4.0 } else { 0.5 });
                    for j in 0..hs {
                        x[j] += c * basis[k * hs + j];
                    }
                }
                for &v in &x {
                    xb.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                let e0 = ((t + l) % num_experts) as u8;
                let e1 = ((t + l + 3) % num_experts) as u8;
                eb.push(e0);
                eb.push(e1);
                // Final multipliers including 3.66 scaling
                wb.extend_from_slice(&f32_to_f16(0.65 * 3.66).to_le_bytes());
                wb.extend_from_slice(&f32_to_f16(0.35 * 3.66).to_le_bytes());
            }
            let pfx = format!("layer{l:02}");
            std::fs::write(calib_dir.join(format!("{pfx}.x.f16")), xb).unwrap();
            std::fs::write(calib_dir.join(format!("{pfx}.eid.u8")), eb).unwrap();
            std::fs::write(calib_dir.join(format!("{pfx}.w.f16")), wb).unwrap();
        }
        assert!(!calib_dir.join("layer00.x.f16").exists());

        // 3. Calibrated GPTQ pack with report lowers FFN e2e error vs RTN
        let out_gptq = test_tmp_file("hf_gqa_moe_stage3_gptq.aegon");
        let rep_path = test_tmp_file("hf_gqa_moe_stage3_report.json");
        let mut opts_gptq = PackOptions::new(PackProfile::Q2M);
        opts_gptq.moe_q2_g64 = true;
        opts_gptq.calib_dir = Some(calib_dir.clone());
        opts_gptq.calib_report = Some(rep_path.clone());
        pack_file(&dir, &out_gptq, &opts_gptq, &mut |_| true).unwrap();
        let rep_json = std::fs::read_to_string(&rep_path).unwrap();
        let rep_val = parse_json(rep_json.as_bytes()).unwrap();
        let totals = rep_val.get("totals").unwrap();
        let rtn = totals.get("ffn_e2e_rtn").unwrap().as_f64().unwrap();
        let gptq = totals.get("ffn_e2e_gptq").unwrap().as_f64().unwrap();
        assert!(
            gptq < rtn,
            "expected GPTQ to lower GqaDense-MoE FFN e2e error vs RTN: rtn={rtn:.5}, gptq={gptq:.5}"
        );
        assert_eq!(rep_val.get("layers").unwrap().as_arr().unwrap().len(), 3);

        // 4. Mixed pack (budget=1.15, 4K-aligned & legacy) + repack roundtrip
        let out_mix_4k = test_tmp_file("hf_gqa_moe_stage3_mix_4k.aegon");
        let out_mix_leg = test_tmp_file("hf_gqa_moe_stage3_mix_leg.aegon");
        let out_mix_repack_same = test_tmp_file("hf_gqa_moe_stage3_mix_repack_same.aegon");
        let out_mix_repack_leg = test_tmp_file("hf_gqa_moe_stage3_mix_repack_leg.aegon");
        let mut opts_mix = PackOptions::new(PackProfile::Q2M);
        opts_mix.calib_dir = Some(calib_dir.clone());
        opts_mix.calib_holdout = Some(false);
        opts_mix.moe_mixed_budget = Some(1.15);
        opts_mix.moe_mixed_pin_super = 2;
        pack_file(&dir, &out_mix_4k, &opts_mix, &mut |_| true).unwrap();

        let mut opts_mix_leg = opts_mix.clone();
        opts_mix_leg.align_experts_4k = false;
        pack_file(&dir, &out_mix_leg, &opts_mix_leg, &mut |_| true).unwrap();

        let ws_mix = WeightSource::open(&out_mix_4k).unwrap();
        assert!(!ws_mix.has_aegon_experts(0));
        assert!(ws_mix.has_tensor("blk.0.ffn_gate.weight"));
        assert_eq!(ws_mix.hadamard_log2("blk.0.ffn_gate.weight"), 0);
        let mut total_q3 = 0usize;
        let mut total_q2 = 0usize;
        for l in 1..4usize {
            assert!(ws_mix.has_aegon_experts(l));
            assert_eq!(ws_mix.layer_expert_had_log2(l), 6);
            assert_eq!(ws_mix.hadamard_log2(&format!("blk.{l}.attn_q.weight")), 0);
            assert_eq!(ws_mix.hadamard_log2(&format!("blk.{l}.ffn_gate_shexp.weight")), 0);
            let dts = ws_mix.layer_expert_dtypes(l).unwrap();
            assert_eq!(dts.len(), num_experts);
            for (e, &dt) in dts.iter().enumerate() {
                match dt {
                    ExpertDType::Q3G32 => total_q3 += 1,
                    ExpertDType::Q2G64 => total_q2 += 1,
                    other => panic!("unexpected dtype {other:?}"),
                }
                let loc = ws_mix.aegon_expert_location(l, e).unwrap();
                assert!(loc.aligned_4k);
                assert_eq!(loc.file_offset % EXPERT_ALIGN, 0);
                assert_eq!(loc.payload_len, dt.record_bytes(hs, 64));
                assert_eq!(ws_mix.expert_bytes(l, e).unwrap().len(), loc.payload_len);
            }
        }
        assert_eq!(total_q3, 9, "budget=1.15 on 18 experts should upgrade 50% (9) to Q3_G32");
        assert_eq!(total_q2, 9);

        // repack copies already-4K-aligned new-layout pack unchanged, and converts legacy to match 4K byte-for-byte
        let rep_same = repack_aegon_align_4k(&out_mix_4k, &out_mix_repack_same, true, false).unwrap();
        assert_eq!(rep_same.input_bytes, rep_same.output_bytes);
        assert_eq!(
            std::fs::read(&out_mix_4k).unwrap(),
            std::fs::read(&out_mix_repack_same).unwrap(),
            "repack must copy already-4K-aligned new-layout pack byte-for-byte unchanged"
        );
        repack_aegon_align_4k(&out_mix_leg, &out_mix_repack_leg, true, false).unwrap();
        assert_eq!(
            std::fs::read(&out_mix_4k).unwrap(),
            std::fs::read(&out_mix_repack_leg).unwrap(),
            "repack of legacy new-layout pack must match 4K-aligned pack byte-for-byte"
        );

        // 5. All-Q3 budget (1.40x) upgrades all 18 experts to Q3_G32 and omits blk.L.exps_map
        let out_all_q3 = test_tmp_file("hf_gqa_moe_stage3_allq3.aegon");
        let mut opts_all_q3 = opts_mix.clone();
        opts_all_q3.moe_mixed_budget = Some(1.40);
        pack_file(&dir, &out_all_q3, &opts_all_q3, &mut |_| true).unwrap();
        let ws_q3 = WeightSource::open(&out_all_q3).unwrap();
        for l in 1..4usize {
            assert_eq!(ws_q3.layer_expert_dtypes(l).unwrap(), vec![ExpertDType::Q3G32; num_experts]);
            assert!(!ws_q3.has_tensor(&format!("blk.{l}.exps_map")));
        }

        // 6. Old 3D pack still works through repack_aegon_align_4k
        let out_old_3d = test_tmp_file("hf_gqa_moe_stage3_old3d.aegon");
        let out_old_3d_rep = test_tmp_file("hf_gqa_moe_stage3_old3d_rep.aegon");
        pack_file(&dir, &out_old_3d, &PackOptions::new(PackProfile::Q3M), &mut |_| true).unwrap();
        repack_aegon_align_4k(&out_old_3d, &out_old_3d_rep, true, false).unwrap();
        assert!(WeightSource::open(&out_old_3d_rep).unwrap().has_tensor("blk.1.ffn_gate_exps.weight"));

        for p in [
            &out_gptq,
            &rep_path,
            &out_mix_4k,
            &out_mix_leg,
            &out_mix_repack_same,
            &out_mix_repack_leg,
            &out_all_q3,
            &out_old_3d,
            &out_old_3d_rep,
        ] {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(&calib_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_hf_gqa_dense_moe_trunk_gptq_had64_and_copy_experts() {
        use crate::gptq::write_triu_f64_hessian;
        use crate::quant::dequantize_row_q4_g32;

        // 4 layers: layer 0 dense, layers 1..4 MoE (6 experts, top_k=2, hs=64, attn_o=64, inter=128, exp=64, shared=64)
        let cfg_json = r#"{
            "model_type": "minicpm5_moe",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 0,
            "eos_token_id": [1, 257],
            "moe_intermediate_size": 64,
            "n_routed_experts": 6,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true
        }"#;
        let dir = test_tmp_file("hf_gqa_moe_trunk_gptq");
        build_tiny_hf_minicpm5_moe_dir(&dir, cfg_json, 4, 1, 6, 1, false);

        // 1. Build base mixed pack (Q2_G64 + Q3_G32 experts, unrotated RTN trunk) via calib
        let calib_dir = test_tmp_file("hf_gqa_moe_trunk_gptq_calib");
        let _ = std::fs::remove_dir_all(&calib_dir);
        let th_dir = calib_dir.join("trunk_hess");
        std::fs::create_dir_all(&th_dir).unwrap();

        let hs = 64usize;
        let n_tok = 96usize;
        let topk = 2usize;
        let num_experts = 6usize;
        std::fs::write(
            calib_dir.join("meta.txt"),
            format!(
                "version=1\nmodel=synth\nhidden={hs}\nlayers=4\ntopk={topk}\nexperts={num_experts}\ntokens={n_tok}\ndocs=4\ndoc_lens=24,24,24,24\n"
            ),
        )
        .unwrap();
        let mut st = 0x9988_7766_5544_3322u64;
        let mut next_f = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for l in 1..4usize {
            let mut xb = Vec::with_capacity(n_tok * hs * 2);
            let mut eb = Vec::with_capacity(n_tok * topk);
            let mut wb = Vec::with_capacity(n_tok * topk * 2);
            for t in 0..n_tok {
                for _ in 0..hs {
                    xb.extend_from_slice(&f32_to_f16(next_f()).to_le_bytes());
                }
                eb.push(((t + l) % num_experts) as u8);
                eb.push(((t + l + 2) % num_experts) as u8);
                wb.extend_from_slice(&f32_to_f16(0.6 * 3.66).to_le_bytes());
                wb.extend_from_slice(&f32_to_f16(0.4 * 3.66).to_le_bytes());
            }
            let pfx = format!("layer{l:02}");
            std::fs::write(calib_dir.join(format!("{pfx}.x.f16")), xb).unwrap();
            std::fs::write(calib_dir.join(format!("{pfx}.eid.u8")), eb).unwrap();
            std::fs::write(calib_dir.join(format!("{pfx}.w.f16")), wb).unwrap();
        }

        // Helper to create strongly correlated SPD Hessian H = (1/M) X^T X
        let mut make_corr_hess = |cols: usize| -> Vec<f64> {
            let m = cols * 3;
            let mut basis = vec![0.0f64; 4 * cols];
            for v in &mut basis {
                *v = next_f() as f64;
            }
            let mut h = vec![0.0f64; cols * cols];
            let mut x = vec![0.0f64; cols];
            for _ in 0..m {
                let c0 = (next_f() as f64) * 12.0;
                let c1 = (next_f() as f64) * 8.0;
                let c2 = (next_f() as f64) * 4.0;
                let c3 = (next_f() as f64) * 2.0;
                for j in 0..cols {
                    x[j] = c0 * basis[j]
                        + c1 * basis[cols + j]
                        + c2 * basis[2 * cols + j]
                        + c3 * basis[3 * cols + j]
                        + (next_f() as f64) * 0.25;
                }
                for i in 0..cols {
                    let xi = x[i];
                    for j in i..cols {
                        h[i * cols + j] += xi * x[j];
                    }
                }
            }
            for i in 0..cols {
                h[i * cols + i] /= m as f64;
                for j in (i + 1)..cols {
                    let v = h[i * cols + j] / (m as f64);
                    h[i * cols + j] = v;
                    h[j * cols + i] = v;
                }
            }
            h
        };

        std::fs::write(
            th_dir.join("meta.txt"),
            "version=1\nformat=triu_f64_le\nmodel=synth\ntokens=96\ndocs=4\nlayers=4\nfirst_moe_layer=1\nhidden=64\nattn_o_cols=64\ndense_inter=128\nshared_inter=64\n",
        )
        .unwrap();
        let h_l0_attn = make_corr_hess(64);
        write_triu_f64_hessian(&th_dir.join("layer00.attn_in.triu.f64"), &h_l0_attn, 64).unwrap();
        write_triu_f64_hessian(&th_dir.join("layer00.attn_o_in.triu.f64"), &make_corr_hess(64), 64).unwrap();
        write_triu_f64_hessian(&th_dir.join("layer00.mlp_in.triu.f64"), &make_corr_hess(64), 64).unwrap();
        write_triu_f64_hessian(&th_dir.join("layer00.mlp_down_in.triu.f64"), &make_corr_hess(128), 128).unwrap();
        for l in 1..4usize {
            write_triu_f64_hessian(&th_dir.join(format!("layer{l:02}.attn_in.triu.f64")), &make_corr_hess(64), 64).unwrap();
            write_triu_f64_hessian(&th_dir.join(format!("layer{l:02}.attn_o_in.triu.f64")), &make_corr_hess(64), 64).unwrap();
            write_triu_f64_hessian(&th_dir.join(format!("layer{l:02}.shared_in.triu.f64")), &make_corr_hess(64), 64).unwrap();
            write_triu_f64_hessian(&th_dir.join(format!("layer{l:02}.shared_down_in.triu.f64")), &make_corr_hess(64), 64).unwrap();
        }
        let h_lm = make_corr_hess(64);
        write_triu_f64_hessian(&th_dir.join("lm_head_in.triu.f64"), &h_lm, 64).unwrap();

        // Pack base mixed archive (unrotated RTN trunk)
        let out_base = test_tmp_file("hf_gqa_moe_trunk_base.aegon");
        let mut opts_base = PackOptions::new(PackProfile::Q2M);
        opts_base.calib_dir = Some(calib_dir.clone());
        opts_base.calib_holdout = Some(false);
        opts_base.moe_mixed_budget = Some(1.15);
        opts_base.moe_mixed_pin_super = 1;
        pack_file(&dir, &out_base, &opts_base, &mut |_| true).unwrap();

        // 2. Pack trunk GPTQ (unrotated, had=0) + copy experts from base
        let out_t0 = test_tmp_file("hf_gqa_moe_trunk_t0.aegon");
        let mut opts_t0 = PackOptions::new(PackProfile::Q2M);
        opts_t0.calib_dir = Some(calib_dir.clone());
        opts_t0.trunk_gptq = true;
        opts_t0.trunk_had_log2 = 0;
        opts_t0.copy_experts_from = Some(out_base.clone());
        pack_file(&dir, &out_t0, &opts_t0, &mut |_| true).unwrap();

        // 3. Pack trunk GPTQ + Had64 (had=6) + copy experts from base
        let out_t64 = test_tmp_file("hf_gqa_moe_trunk_t64.aegon");
        let mut opts_t64 = PackOptions::new(PackProfile::Q2M);
        opts_t64.calib_dir = Some(calib_dir.clone());
        opts_t64.trunk_gptq = true;
        opts_t64.trunk_had_log2 = 6;
        opts_t64.copy_experts_from = Some(out_base.clone());
        let est_t64 = estimate_pack_plan(&dir, &opts_t64).unwrap();
        assert!(est_t64.estimated_payload_bytes > 0);
        pack_file(&dir, &out_t64, &opts_t64, &mut |_| true).unwrap();

        // Verify flags & exact byte-for-byte expert copy
        let af_base = AegonFile::open(&out_base).unwrap();
        let af_t0 = AegonFile::open(&out_t0).unwrap();
        let af_t64 = AegonFile::open(&out_t64).unwrap();

        // lm_head is ALWAYS unrotated
        assert_eq!(af_t0.tensor("output.weight").unwrap().0.had_log2(), 0);
        assert_eq!(af_t64.tensor("output.weight").unwrap().0.had_log2(), 0);

        for l in 0..4usize {
            let p = format!("blk.{l}");
            for suf in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
                let name = format!("{p}.{suf}");
                assert_eq!(af_t0.tensor(&name).unwrap().0.had_log2(), 0);
                assert_eq!(af_t64.tensor(&name).unwrap().0.had_log2(), 6, "{name}");
            }
            if l == 0 {
                for suf in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                    let name = format!("{p}.{suf}");
                    assert_eq!(af_t0.tensor(&name).unwrap().0.had_log2(), 0);
                    assert_eq!(af_t64.tensor(&name).unwrap().0.had_log2(), 6, "{name}");
                }
            } else {
                for suf in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"] {
                    let name = format!("{p}.{suf}");
                    assert_eq!(af_t0.tensor(&name).unwrap().0.had_log2(), 0);
                    assert_eq!(af_t64.tensor(&name).unwrap().0.had_log2(), 6, "{name}");
                }
                // Byte-for-byte expert records & exps_map copy
                for fmt in ExpertDType::ALL {
                    let name = fmt.tensor_name(l);
                    match af_base.tensor(&name) {
                        Ok((eb, bb)) => {
                            for af_x in [&af_t0, &af_t64] {
                                let (ex, bx) = af_x.tensor(&name).unwrap();
                                assert_eq!(ex.dtype, eb.dtype);
                                assert_eq!(ex.shape, eb.shape);
                                assert_eq!(ex.flags, eb.flags);
                                assert_eq!(bx, bb, "expert payload mismatch for {name}");
                            }
                        }
                        Err(_) => {
                            assert!(af_t0.tensor(&name).is_err());
                            assert!(af_t64.tensor(&name).is_err());
                        }
                    }
                }
                let map_name = format!("{p}.exps_map");
                let (mb_e, mb_b) = af_base.tensor(&map_name).unwrap();
                for af_x in [&af_t0, &af_t64] {
                    let (mx_e, mx_b) = af_x.tensor(&map_name).unwrap();
                    assert_eq!(mx_e.shape, mb_e.shape);
                    assert_eq!(mx_b, mb_b, "exps_map mismatch for {map_name}");
                }
            }
        }

        // Verify GPTQ (both t0 and t64) strictly lowers weighted output MSE vs RTN on blk.0.attn_k & lm_head
        let shards = StShardSet::open(&dir).unwrap();
        let eval_q4_mse = |af: &AegonFile, aegon_name: &str, hf_name: &str, h: &[f64]| -> f64 {
            let (e, b) = af.tensor(aegon_name).unwrap();
            let rows = e.shape[0] as usize;
            let cols = e.shape[1] as usize;
            let had = e.had_log2();
            let mut w_ref = vec![0.0f32; rows * cols];
            shards.read_matrix_f32_rot(hf_name, rows, cols, 0, &mut w_ref).unwrap();

            let sc_off = q4_g32_scales_offset(rows, cols);
            let q_stride = cols / 2;
            let s_stride = (cols / 32) * 2;
            let (qs_p, sc_p) = b.split_at(sc_off);
            let mut mse = 0.0f64;
            let mut row_q = vec![0.0f32; cols];
            let mut diff = vec![0.0f64; cols];
            for r in 0..rows {
                dequantize_row_q4_g32(
                    &qs_p[r * q_stride..(r + 1) * q_stride],
                    &sc_p[r * s_stride..(r + 1) * s_stride],
                    &mut row_q,
                );
                if had > 0 {
                    // W_rot = W R => deq W = W_rot R (R is symmetric orthogonal)
                    fwht_inplace(&mut row_q, had);
                }
                for c in 0..cols {
                    diff[c] = (w_ref[r * cols + c] - row_q[c]) as f64;
                }
                for i in 0..cols {
                    let mut s = 0.0f64;
                    for j in 0..cols {
                        s += h[i * cols + j] * diff[j];
                    }
                    mse += diff[i] * s;
                }
            }
            mse
        };
        let mse_k_rtn = eval_q4_mse(&af_base, "blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", &h_l0_attn);
        let mse_k_t0 = eval_q4_mse(&af_t0, "blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", &h_l0_attn);
        let mse_k_t64 = eval_q4_mse(&af_t64, "blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", &h_l0_attn);
        assert!(mse_k_t0 < mse_k_rtn * 0.80, "t0 k_proj MSE {mse_k_t0:.3e} vs RTN {mse_k_rtn:.3e}");
        assert!(mse_k_t64 < mse_k_rtn * 0.80, "t64 k_proj MSE {mse_k_t64:.3e} vs RTN {mse_k_rtn:.3e}");

        let mse_lm_rtn = eval_q4_mse(&af_base, "output.weight", "lm_head.weight", &h_lm);
        let mse_lm_t64 = eval_q4_mse(&af_t64, "output.weight", "lm_head.weight", &h_lm);
        assert!(mse_lm_t64 < mse_lm_rtn * 0.80, "lm_head GPTQ MSE {mse_lm_t64:.3e} vs RTN {mse_lm_rtn:.3e}");

        // 4. Negative validation checks
        let out_bad = test_tmp_file("hf_gqa_moe_trunk_bad.aegon");
        // (a) trunk_had_log2 without trunk_gptq
        let mut bad1 = PackOptions::new(PackProfile::Q2M);
        bad1.trunk_had_log2 = 6;
        assert!(pack_file(&dir, &out_bad, &bad1, &mut |_| true).is_err());
        // (b) copy_experts_from combined with moe_mixed_budget
        let mut bad2 = opts_t64.clone();
        bad2.moe_mixed_budget = Some(1.0);
        assert!(pack_file(&dir, &out_bad, &bad2, &mut |_| true).is_err());
        // (c) copy_experts_from alignment mismatch (source is 4K, requested legacy)
        let mut bad3 = opts_t64.clone();
        bad3.align_experts_4k = false;
        assert!(pack_file(&dir, &out_bad, &bad3, &mut |_| true).is_err());
        // (d) copy_experts_from mismatched model dimensions (num_experts=4 vs 6)
        let cfg_mismatch = cfg_json.replace("\"n_routed_experts\": 6", "\"n_routed_experts\": 4");
        let dir_mm = test_tmp_file("hf_gqa_moe_trunk_mm");
        build_tiny_hf_minicpm5_moe_dir(&dir_mm, &cfg_mismatch, 4, 1, 4, 1, false);
        let mut bad4 = PackOptions::new(PackProfile::Q2M);
        bad4.copy_experts_from = Some(out_base.clone());
        assert!(pack_file(&dir_mm, &out_bad, &bad4, &mut |_| true).is_err());

        // (e) unfactorizable (all-zero) trunk Hessian errors naming the Hessian file (never silently falls back to RTN)
        write_triu_f64_hessian(&th_dir.join("layer00.attn_in.triu.f64"), &vec![0.0f64; 64 * 64], 64).unwrap();
        let err_bad_h = pack_file(&dir, &out_bad, &opts_t64, &mut |_| true).unwrap_err();
        let err_bad_h_msg = err_bad_h.to_string();
        assert!(
            err_bad_h_msg.contains("layer00.attn_in.triu.f64"),
            "expected trunk Hessian error to name layer00.attn_in.triu.f64, got: {err_bad_h_msg}"
        );

        // (f) --moe-mixed-per-layer end-to-end packing (equal Q3 counts + remainder rule) and flag conflicts
        let out_per_layer = test_tmp_file("hf_gqa_moe_per_layer.aegon");
        let mut opts_pl = PackOptions::new(PackProfile::Q2M);
        opts_pl.calib_dir = Some(calib_dir.clone());
        opts_pl.calib_holdout = Some(false);
        // 3 MoE layers × 6 experts = 18 experts; each upgrade adds 0.5/18x.
        // budget = 0.90 + 10/36 + 1e-6 -> 10 Q3 total => L1: 4, L2: 3, L3: 3
        opts_pl.moe_mixed_budget = Some(0.90 + 10.0 / 36.0 + 1e-4);
        opts_pl.moe_mixed_per_layer = true;
        opts_pl.moe_mixed_pin_super = 0;
        pack_file(&dir, &out_per_layer, &opts_pl, &mut |_| true).unwrap();
        let ws_pl = WeightSource::open(&out_per_layer).unwrap();
        let q3_counts: Vec<usize> = (1..4)
            .map(|l| {
                ws_pl
                    .layer_expert_dtypes(l)
                    .unwrap()
                    .iter()
                    .filter(|&&d| d == ExpertDType::Q3G32)
                    .count()
            })
            .collect();
        assert_eq!(q3_counts, vec![4, 3, 3], "expected equal Q3 counts with remainder on L1");
        let _ = std::fs::remove_file(&out_per_layer);

        // Flag conflict: --moe-mixed-per-layer + --moe-mixed-layer-norm rejected
        let mut bad_pl_ln = opts_pl.clone();
        bad_pl_ln.moe_mixed_layer_norm = true;
        assert!(pack_file(&dir, &out_bad, &bad_pl_ln, &mut |_| true).is_err());
        // Flag conflict: --moe-mixed-per-layer without --moe-mixed rejected
        let mut bad_pl_nobudget = PackOptions::new(PackProfile::Q2M);
        bad_pl_nobudget.moe_mixed_per_layer = true;
        assert!(pack_file(&dir, &out_bad, &bad_pl_nobudget, &mut |_| true).is_err());

        for p in [&out_base, &out_t0, &out_t64, &out_bad] {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(&calib_dir);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir_mm);
    }
}
