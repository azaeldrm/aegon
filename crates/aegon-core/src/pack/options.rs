//! Pack profiles and options.

use super::*;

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
pub(super) fn pack_thread_count() -> usize {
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
