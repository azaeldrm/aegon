use super::*;

pub const DEFAULT_HADAMARD_BLOCK: usize = 64;

pub fn parse_hadamard_block(val: &str) -> Result<u32, String> {
    match val {
        "64" => Ok(6),
        "128" => Ok(7),
        other => Err(format!(
            "invalid --hadamard-block '{other}' (expected 64 or 128)"
        )),
    }
}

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

pub(super) fn pack_thread_count() -> usize {
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .max(1);
    if let Ok(raw) = std::env::var("AEGON_PACK_THREADS")
        && let Ok(v) = raw.trim().parse::<usize>()
        && v >= 1
    {
        return v.min(hw);
    }
    hw
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackProfile {
    Q4,
    Q3M,
    Q3S,
    Q2M,
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrunkKind {
    FullAttnQk,
    FullAttnVo,
    SlidingOrDeltaNet,
    Mlp,
    SharedExpert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixQuant {
    Q4G32,
    Q3G32,
    Q2G32,
    Q2G64,
    Bf16,
}

impl PackProfile {
    pub fn parse(s: &str) -> Result<Self, String> {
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
        cols >= 512 && cols.is_multiple_of(512)
    }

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
                        if cols >= 64 && cols.is_multiple_of(64) {
                            MatrixQuant::Q2G64
                        } else if cols >= 32 && cols.is_multiple_of(32) {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngramDType {
    #[default]
    Q4,
    Q8,
    Bf16,
}

impl EngramDType {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "q4" => Ok(Self::Q4),
            "q8" => Ok(Self::Q8),
            "bf16" => Ok(Self::Bf16),
            other => Err(format!(
                "unknown --engram-dtype '{other}' (expected q4, q8, or bf16)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q4 => "q4",
            Self::Q8 => "q8",
            Self::Bf16 => "bf16",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackOptions {
    pub profile: PackProfile,
    pub mse_q4: bool,
    pub moe_q2_g64: bool,
    pub engram_dtype: EngramDType,
    pub had_log2: u32,
    pub align_experts_4k: bool,
    pub verbose_stderr: bool,
    pub calib_dir: Option<PathBuf>,
    pub calib_report: Option<PathBuf>,
    pub calib_holdout: Option<bool>,
    pub moe_mixed_budget: Option<f64>,
    pub moe_mixed_alpha: f64,
    pub moe_mixed_layer_norm: bool,
    pub moe_mixed_per_layer: bool,
    pub moe_mixed_pin_super: usize,
    pub moe_mixed_pin_edge_layers: usize,
    pub trunk_gptq: bool,
    pub trunk_had_log2: u32,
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
            engram_dtype: EngramDType::Q4,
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
