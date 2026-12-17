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

use crate::config::{Gemma4Config, ModelArch};
use crate::format::{AegonWriter, ArchId, DType};
use crate::gguf_quant::dequantize_gguf_row;
use crate::json::{JsonValue, parse_json};
use crate::quant::{
    bf16_to_f32, f16_to_f32, q2_g32_scales_offset, q2_g32_total_bytes, q3_g32_hi1_offset,
    q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
    q4_row_stride_bytes, quantize_row_packed_q4_g32, quantize_row_q2_g32, quantize_row_q3_g32,
    quantize_row_q4_g32, quantize_row_q4_g32_mse,
};
use crate::tokenizer::AegonTokenizer;
use crate::weights::{TensorView, WeightSource};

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
}

impl PackProfile {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "q4" => Ok(Self::Q4),
            "q3_m" => Ok(Self::Q3M),
            "q3_s" => Ok(Self::Q3S),
            other => Err(format!(
                "unknown --profile '{other}' (expected q4, q3_m, or q3_s)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q4 => "q4",
            Self::Q3M => "q3_m",
            Self::Q3S => "q3_s",
        }
    }

    #[inline]
    pub fn is_middle_layer(layer: usize, num_layers: usize) -> bool {
        layer >= 1 && layer + 2 < num_layers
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
}

/// Options controlling `pack_file`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackOptions {
    pub profile: PackProfile,
    /// Force MSE-optimal clipping on Q4_G32 tensors (also enabled automatically for `Q3M` and `Q3S`).
    pub mse_q4: bool,
    /// Print CLI-style progress lines to stderr (false by default for library / C ABI callers).
    pub verbose_stderr: bool,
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
            verbose_stderr: false,
        }
    }

    #[inline]
    pub fn effective_mse_q4(&self) -> bool {
        self.mse_q4 || self.profile != PackProfile::Q4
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
    pub q2_tensors: usize,
    pub q2_bytes: u64,
    pub f32_tensors: usize,
    pub f32_bytes: u64,
}

impl PackStats {
    pub fn print(&self, profile: PackProfile, use_mse_q4: bool) {
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        let q4_total_t = self.q4_soa_tensors + self.q4_row_tensors;
        let q4_total_b = self.q4_soa_bytes + self.q4_row_bytes;
        eprintln!(
            "Tensor breakdown (profile={}, mse_q4={}):",
            profile.as_str(),
            use_mse_q4
        );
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
        if self.q2_tensors > 0 {
            eprintln!(
                "  Q2_G32 (MoE):        {:>4} tensors, {:>8.2} MB ({} bytes)",
                self.q2_tensors,
                mb(self.q2_bytes),
                self.q2_bytes
            );
        }
        eprintln!(
            "  F32:                 {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.f32_tensors,
            mb(self.f32_bytes),
            self.f32_bytes
        );
    }
}

/// Summary returned upon successful completion of `pack_file`.
#[derive(Debug, Clone)]
pub struct PackSummary {
    pub arch: ModelArch,
    pub profile: PackProfile,
    pub mse_q4: bool,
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
    if input.as_os_str().is_empty() || output.as_os_str().is_empty() {
        return Err(PackError::InvalidArg("input and output paths must not be empty".into()));
    }
    let meta = std::fs::metadata(input)
        .map_err(|e| PackError::Io(format!("stat {}: {e}", input.display())))?;
    let mut tracker = ProgressTracker::new(progress);
    tracker.emit("Opening model", 0.0)?;

    if meta.is_file() {
        pack_from_gguf(input, output, opts, &mut tracker)
    } else if meta.is_dir() {
        pack_from_safetensors_dir(input, output, opts, &mut tracker)
    } else {
        Err(PackError::InvalidArg(format!(
            "input path is neither a file nor a directory: {}",
            input.display()
        )))
    }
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

fn pack_st_matrix(
    st: &mut File,
    map: &HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    want_q3: bool,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let info = map
        .get(src_name)
        .ok_or_else(|| PackError::Format(format!("missing tensor {src_name}")))?;
    let cols = *info
        .shape
        .get(1)
        .ok_or_else(|| PackError::Format(format!("expected 2D matrix for {src_name}")))? as usize;
    if want_q3 && PackProfile::eligible_q3_cols(cols) {
        pack_q3_soa_tensor(st, map, src_name, dst_name, writer, stats)
    } else {
        pack_q4_soa_tensor(st, map, src_name, dst_name, use_mse_q4, writer, stats)
    }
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

fn pack_gguf_matrix(
    w: &WeightSource,
    name: &str,
    want_q3: bool,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let (_, cols) = w.matrix_shape(name).map_err(PackError::Format)?;
    if want_q3 && PackProfile::eligible_q3_cols(cols) {
        pack_gguf_q3_soa(w, name, writer, stats)
    } else {
        pack_gguf_q4_soa(w, name, use_mse_q4, writer, stats)
    }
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

fn est_gguf_matrix(w: &WeightSource, name: &str, want_q3: bool) -> u64 {
    w.matrix_shape(name)
        .map(|(r, c)| {
            if want_q3 && PackProfile::eligible_q3_cols(c) {
                q3_g32_total_bytes(r, c) as u64
            } else {
                q4_g32_total_bytes(r, c) as u64
            }
        })
        .unwrap_or(0)
}

fn est_st_rowpacked(map: &HashMap<String, StTensorInfo>, name: &str) -> u64 {
    map.get(name)
        .filter(|i| i.shape.len() == 2)
        .map(|i| i.shape[0] * (q4_row_stride_bytes(i.shape[1] as usize) as u64))
        .unwrap_or(0)
}

fn est_st_matrix(map: &HashMap<String, StTensorInfo>, name: &str, want_q3: bool) -> u64 {
    map.get(name)
        .filter(|i| i.shape.len() == 2)
        .map(|i| {
            let r = i.shape[0] as usize;
            let c = i.shape[1] as usize;
            if want_q3 && PackProfile::eligible_q3_cols(c) {
                q3_g32_total_bytes(r, c) as u64
            } else {
                q4_g32_total_bytes(r, c) as u64
            }
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// GGUF packer
// ---------------------------------------------------------------------------

fn pack_from_gguf(
    gguf_path: &Path,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let t0 = Instant::now();
    let profile = opts.profile;
    let use_mse_q4 = opts.effective_mse_q4();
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
            "Opened GGUF {:?} (arch={:?}, profile={}, mse_q4={}, tokenizer={:.2} MB)",
            gguf_path.file_name().unwrap_or_default(),
            arch,
            profile.as_str(),
            use_mse_q4,
            tok_bin.len() as f64 / (1024.0 * 1024.0)
        );
    }

    let tmp_path = tmp_path_for(out_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());

    match arch {
        ModelArch::Gemma4 => {
            let cfg = w.load_gemma4_config().map_err(PackError::Format)?;
            let mut est_total = est_gguf_rowpacked(&w, "embed");
            if cfg.hidden_size_per_layer_input > 0 {
                est_total += est_gguf_rowpacked(&w, "ple");
                est_total += est_gguf_matrix(&w, "ple_model_proj", false);
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("l{l}");
                let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
                let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);
                est_total += est_gguf_matrix(&w, &format!("{p}.q"), q3_attn);
                est_total += est_gguf_matrix(&w, &format!("{p}.o"), q3_attn);
                if !cfg.is_kv_shared(l) {
                    est_total += est_gguf_matrix(&w, &format!("{p}.k"), q3_attn);
                    if w.has_tensor(&format!("{p}.v")) {
                        est_total += est_gguf_matrix(&w, &format!("{p}.v"), q3_attn);
                    }
                }
                est_total += est_gguf_matrix(&w, &format!("{p}.gate"), q3_mlp);
                est_total += est_gguf_matrix(&w, &format!("{p}.up"), q3_mlp);
                est_total += est_gguf_matrix(&w, &format!("{p}.down"), q3_mlp);
                if cfg.hidden_size_per_layer_input > 0 {
                    est_total += est_gguf_matrix(&w, &format!("{p}.ple_gate"), false);
                    est_total += est_gguf_matrix(&w, &format!("{p}.ple_proj"), false);
                }
            }
            tracker.set_total(est_total);
            tracker.emit("Preparing Gemma 4 archive", 0.02)?;

            let cfg_bytes = cfg.to_json_bytes();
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
                let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
                let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.in_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_attn_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.pre_ffn_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_ffn_norm"), &mut writer, &mut stats)?;
                if w.has_tensor(&format!("{p}.scalar")) {
                    pack_gguf_f32(&w, &format!("{p}.scalar"), &mut writer, &mut stats)?;
                }
                pack_gguf_f32(&w, &format!("{p}.q_norm"), &mut writer, &mut stats)?;
                let b = pack_gguf_matrix(&w, &format!("{p}.q"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix(&w, &format!("{p}.o"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if !cfg.is_kv_shared(l) {
                    pack_gguf_f32(&w, &format!("{p}.k_norm"), &mut writer, &mut stats)?;
                    let b = pack_gguf_matrix(&w, &format!("{p}.k"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    if w.has_tensor(&format!("{p}.v")) {
                        let b = pack_gguf_matrix(&w, &format!("{p}.v"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                }
                let b = pack_gguf_matrix(&w, &format!("{p}.gate"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix(&w, &format!("{p}.up"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix(&w, &format!("{p}.down"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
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
            tracker.emit("Finalizing archive", 0.99)?;
            writer.finish().map_err(PackError::Io)?;
        }
        ModelArch::Qwen35 => {
            let cfg = w.load_qwen35_config().map_err(PackError::Format)?;
            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_matrix(&w, "output.weight", false);
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
                let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);
                if cfg.is_full_attention(l) {
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_q.weight"), q3_attn);
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_k.weight"), q3_attn);
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_v.weight"), q3_attn);
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_output.weight"), q3_attn);
                } else {
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_qkv.weight"), q3_attn);
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_gate.weight"), q3_attn);
                    est_total += est_gguf_matrix(&w, &format!("{p}.ssm_out.weight"), q3_attn);
                }
                est_total += est_gguf_matrix(&w, &format!("{p}.ffn_gate.weight"), q3_mlp);
                est_total += est_gguf_matrix(&w, &format!("{p}.ffn_up.weight"), q3_mlp);
                est_total += est_gguf_matrix(&w, &format!("{p}.ffn_down.weight"), q3_mlp);
            }
            tracker.set_total(est_total);
            tracker.emit("Preparing Qwen3.5 archive", 0.02)?;

            let cfg_bytes = cfg.to_json_bytes();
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
                let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
                let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.attn_norm.weight"), &mut writer, &mut stats)?;
                pack_gguf_f32(
                    &w,
                    &format!("{p}.post_attention_norm.weight"),
                    &mut writer,
                    &mut stats,
                )?;
                if cfg.is_full_attention(l) {
                    let b = pack_gguf_matrix(&w, &format!("{p}.attn_q.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix(&w, &format!("{p}.attn_k.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix(&w, &format!("{p}.attn_v.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix(&w, &format!("{p}.attn_output.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                } else {
                    let b = pack_gguf_matrix(&w, &format!("{p}.attn_qkv.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix(&w, &format!("{p}.attn_gate.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix(&w, &format!("{p}.ssm_out.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_alpha.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_beta.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_conv1d.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_a"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_dt.bias"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_norm.weight"), &mut writer, &mut stats)?;
                }
                let b = pack_gguf_matrix(&w, &format!("{p}.ffn_gate.weight"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix(&w, &format!("{p}.ffn_up.weight"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix(&w, &format!("{p}.ffn_down.weight"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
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
            tracker.emit("Finalizing archive", 0.99)?;
            writer.finish().map_err(PackError::Io)?;
        }
        ModelArch::Qwen4Moe => {
            let cfg = w.load_qwen4_moe_config().map_err(PackError::Format)?;
            let hs = cfg.hidden_size;
            let moe_inter = cfg.moe_intermediate_size;
            let g_bytes = q2_g32_total_bytes(moe_inter, hs);
            let u_bytes = q2_g32_total_bytes(moe_inter, hs);
            let d_bytes = q2_g32_total_bytes(hs, moe_inter);
            let g_sc_off = q2_g32_scales_offset(moe_inter, hs);
            let d_sc_off = q2_g32_scales_offset(hs, moe_inter);
            let exp_stride = g_bytes + u_bytes + d_bytes;

            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_matrix(&w, "output.weight", false);
            }
            est_total += est_gguf_matrix(&w, "output_hc_down.weight", false);
            est_total += est_gguf_matrix(&w, "output_hc_up.weight", false);
            if !cfg.ple_layers.is_empty() {
                est_total += est_gguf_rowpacked(&w, "per_layer_token_embd.weight");
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                est_total += est_gguf_matrix(&w, &format!("{p}.hc_attn_down_inject.weight"), false);
                est_total += est_gguf_matrix(&w, &format!("{p}.hc_attn_up.weight"), false);
                if cfg.is_recurrent(l) {
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_qkv_gate.weight"), false);
                    est_total += est_gguf_matrix(&w, &format!("{p}.ssm_out.weight"), false);
                } else {
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_q.weight"), false);
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_k.weight"), false);
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_v.weight"), false);
                    est_total += est_gguf_matrix(&w, &format!("{p}.attn_output.weight"), false);
                }
                est_total += est_gguf_matrix(&w, &format!("{p}.hc_ffn_down_inject.weight"), false);
                est_total += est_gguf_matrix(&w, &format!("{p}.hc_ffn_up.weight"), false);
                est_total += est_gguf_matrix(&w, &format!("{p}.ffn_gate_shexp.weight"), false);
                est_total += est_gguf_matrix(&w, &format!("{p}.ffn_up_shexp.weight"), false);
                est_total += est_gguf_matrix(&w, &format!("{p}.ffn_down_shexp.weight"), false);
                if cfg.has_ple(l) {
                    est_total += est_gguf_matrix(&w, &format!("{p}.ple_key.weight"), false);
                    est_total += est_gguf_matrix(&w, &format!("{p}.ple_value.weight"), false);
                }
                est_total += (cfg.num_experts as u64) * (exp_stride as u64);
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

            let pack_mat_q2g32 = |view: TensorView<'_>, sc_off: usize, dst: &mut [u8]| -> Result<(), String> {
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
                let n_groups = cols / 32;
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..rows {
                    dequantize_gguf_row(
                        ggml_type,
                        &bytes[r * row_in..(r + 1) * row_in],
                        &mut f32_row,
                    )?;
                    quantize_row_q2_g32(
                        &f32_row,
                        &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)],
                        &mut sc_tmp,
                    );
                    let sd = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                Ok(())
            };
            let mut chunk_buf = vec![0u8; 8 * exp_stride];

            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.hc_attn_norm.weight"), &mut writer, &mut stats)?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_attn_down_inject.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_attn_up.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if cfg.is_recurrent(l) {
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.attn_qkv_gate.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_beta_alpha.weight"), &mut writer, &mut stats)?;
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ssm_out.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_conv1d.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_a"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_dt.bias"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_norm.weight"), &mut writer, &mut stats)?;
                } else {
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.attn_q.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.attn_k.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.attn_v.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.attn_output.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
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
                let b = pack_gguf_q4_soa(&w, &format!("{p}.ffn_gate_shexp.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.ffn_up_shexp.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.ffn_down_shexp.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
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

                // Stream-pack all MoE experts contiguously (gate+up+down) into Q2_G32 (2.5 bpw).
                let tidx = writer
                    .begin_streaming_tensor(
                        &format!("{p}.exps_q2g32"),
                        DType::Q2G32,
                        &[cfg.num_experts as u64, exp_stride as u64],
                    )
                    .map_err(PackError::Io)?;
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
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
                                    .and_then(|v| pack_mat_q2g32(v, g_sc_off, g_sl))
                                    .and_then(|()| w_ref.expert_matrix(u_ref, eid))
                                    .and_then(|v| pack_mat_q2g32(v, g_sc_off, u_sl))
                                    .and_then(|()| w_ref.expert_matrix(d_ref, eid))
                                    .and_then(|v| pack_mat_q2g32(v, d_sc_off, d_sl));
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
                stats.q2_tensors += 1;
                stats.q2_bytes += (cfg.num_experts as u64) * (exp_stride as u64);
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

    if verbose {
        stats.print(profile, use_mse_q4);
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
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let t0 = Instant::now();
    let profile = opts.profile;
    let use_mse_q4 = opts.effective_mse_q4();
    let verbose = opts.verbose_stderr;
    let mut stats = PackStats::default();

    let cfg_bytes = std::fs::read(model_dir.join("config.json"))
        .map_err(|e| PackError::Io(format!("read config.json: {e}")))?;
    let cfg = Gemma4Config::from_json_bytes(&cfg_bytes).map_err(PackError::Format)?;
    if verbose {
        eprintln!(
            "Loaded Gemma4 config (profile={}, mse_q4={}): layers={} hidden={} inter={} heads={}/{} head_dim={}/{} kv_shared={} ple_dim={}",
            profile.as_str(),
            use_mse_q4,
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
        est_total += est_st_matrix(
            &map,
            "model.language_model.per_layer_model_projection.weight",
            false,
        );
    }
    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
        let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);
        est_total += est_st_matrix(&map, &format!("{pfx}.self_attn.q_proj.weight"), q3_attn);
        est_total += est_st_matrix(&map, &format!("{pfx}.self_attn.o_proj.weight"), q3_attn);
        if !cfg.is_kv_shared(l) {
            est_total += est_st_matrix(&map, &format!("{pfx}.self_attn.k_proj.weight"), q3_attn);
            est_total += est_st_matrix(&map, &format!("{pfx}.self_attn.v_proj.weight"), q3_attn);
        }
        est_total += est_st_matrix(&map, &format!("{pfx}.mlp.gate_proj.weight"), q3_mlp);
        est_total += est_st_matrix(&map, &format!("{pfx}.mlp.up_proj.weight"), q3_mlp);
        est_total += est_st_matrix(&map, &format!("{pfx}.mlp.down_proj.weight"), q3_mlp);
        if cfg.hidden_size_per_layer_input > 0 {
            est_total += est_st_matrix(&map, &format!("{pfx}.per_layer_input_gate.weight"), false);
            est_total += est_st_matrix(&map, &format!("{pfx}.per_layer_projection.weight"), false);
        }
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

    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let dst = format!("l{l}");
        let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
        let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
        let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);

        pack_f32_tensor(&mut st, &map, &format!("{pfx}.input_layernorm.weight"), &format!("{dst}.in_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_attention_layernorm.weight"), &format!("{dst}.post_attn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.pre_feedforward_layernorm.weight"), &format!("{dst}.pre_ffn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_feedforward_layernorm.weight"), &format!("{dst}.post_ffn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.layer_scalar"), &format!("{dst}.scalar"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.q_norm.weight"), &format!("{dst}.q_norm"), &mut writer, &mut stats)?;

        let b = pack_st_matrix(&mut st, &map, &format!("{pfx}.self_attn.q_proj.weight"), &format!("{dst}.q"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;
        let b = pack_st_matrix(&mut st, &map, &format!("{pfx}.self_attn.o_proj.weight"), &format!("{dst}.o"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;

        if !cfg.is_kv_shared(l) {
            pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.k_norm.weight"), &format!("{dst}.k_norm"), &mut writer, &mut stats)?;
            let b = pack_st_matrix(&mut st, &map, &format!("{pfx}.self_attn.k_proj.weight"), &format!("{dst}.k"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            let b = pack_st_matrix(&mut st, &map, &format!("{pfx}.self_attn.v_proj.weight"), &format!("{dst}.v"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
        }

        let b = pack_st_matrix(&mut st, &map, &format!("{pfx}.mlp.gate_proj.weight"), &format!("{dst}.gate"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;
        let b = pack_st_matrix(&mut st, &map, &format!("{pfx}.mlp.up_proj.weight"), &format!("{dst}.up"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
        tracker.advance(b, stage.clone())?;
        let b = pack_st_matrix(&mut st, &map, &format!("{pfx}.mlp.down_proj.weight"), &format!("{dst}.down"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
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
        stats.print(profile, use_mse_q4);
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

        for profile in [PackProfile::Q4, PackProfile::Q3M, PackProfile::Q3S] {
            let out = test_tmp_file(&format!("gemma4_{}.aegon", profile.as_str()));
            let mut events = Vec::new();
            let summary = pack_file(&gguf, &out, &PackOptions::new(profile), &mut |p| {
                events.push(p);
                true
            })
            .unwrap();

            assert_eq!(summary.arch, ModelArch::Gemma4);
            assert_eq!(summary.profile, profile);
            assert!(summary.output_bytes > 4096);
            assert!(!tmp_path_for(&out).exists(), ".tmp file must be cleaned up");
            assert_progress_monotonic_to_one(&events);

            let ws = WeightSource::open(&out).unwrap();
            assert_eq!(ws.arch(), ModelArch::Gemma4);
            assert!(!ws.is_q3_g32("l0.gate"));
            assert!(!ws.is_q3_g32("l2.gate"));
            assert!(!ws.is_q3_g32("l3.gate"));
            assert_eq!(ws.is_q3_g32("l1.gate"), matches!(profile, PackProfile::Q3M | PackProfile::Q3S));
            assert_eq!(ws.is_q3_g32("l1.q"), matches!(profile, PackProfile::Q3S));
            // ple_proj has cols=256 so always Q4 even in Q3S
            assert!(!ws.is_q3_g32("l1.ple_proj"));

            let _ = std::fs::remove_file(&out);
        }
        let _ = std::fs::remove_file(&gguf);
    }

    #[test]
    fn pack_file_qwen35_profiles_progress_and_roundtrip() {
        let gguf = test_tmp_file("qwen35.gguf");
        build_tiny_qwen35_gguf(&gguf);

        for profile in [PackProfile::Q4, PackProfile::Q3M, PackProfile::Q3S] {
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
            assert_eq!(
                ws.is_q3_g32("blk.1.ffn_gate.weight"),
                matches!(profile, PackProfile::Q3M | PackProfile::Q3S)
            );
            assert_eq!(
                ws.is_q3_g32("blk.1.attn_qkv.weight"),
                matches!(profile, PackProfile::Q3S)
            );
            let _ = std::fs::remove_file(&out);
        }
        let _ = std::fs::remove_file(&gguf);
    }

    #[test]
    fn pack_file_qwen4_moe_q2g32_progress_and_roundtrip() {
        let gguf = test_tmp_file("qwen4_moe.gguf");
        build_tiny_qwen4_moe_gguf(&gguf);
        let out = test_tmp_file("qwen4_moe.aegon");

        let mut events = Vec::new();
        let summary = pack_file(&gguf, &out, &PackOptions::new(PackProfile::Q4), &mut |p| {
            events.push(p);
            true
        })
        .unwrap();

        assert_eq!(summary.arch, ModelArch::Qwen4Moe);
        assert_eq!(summary.stats.q2_tensors, 2);
        assert!(summary.stats.q2_bytes > 0);
        assert!(!tmp_path_for(&out).exists());
        assert_progress_monotonic_to_one(&events);

        let ws = WeightSource::open(&out).unwrap();
        assert_eq!(ws.arch(), ModelArch::Qwen4Moe);
        for l in 0..2 {
            for eid in 0..10 {
                let slice = ws.aegon_q2g32_expert(l, eid).unwrap();
                assert!(!slice.is_empty());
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
}
