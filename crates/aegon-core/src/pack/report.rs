//! Progress, errors, statistics and the pack summary.

use super::*;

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
