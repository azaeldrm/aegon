//! Unified zero-copy weight source supporting both native `.gguf` (HuggingFace/Unsloth)
//! and `.aegon` v1 containers transparently via magic-byte detection.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use crate::config::{Gemma4Config, LayerType, ModelArch, Qwen35Config, Qwen4MoeConfig};
pub use crate::format::{ExpertDType, decode_expert_map_entry, encode_expert_map_entry};
use crate::format::{
    AEGON_MAGIC, AegonFile, ArchId, DATA_ALIGN, DType, EXPERT_ALIGN, MmapFile, align_up,
};
use crate::gguf::{GGUF_MAGIC, GgmlType, GgufFile, GgufValue};
use crate::gguf_quant::dequantize_gguf_row;
use crate::json::{JsonValue, parse_json};
use crate::quant::{
    bf16_to_f32, dequantize_row_packed_q4_g32, dequantize_row_q2_g32, dequantize_row_q2_g64,
    dequantize_row_q3_g32_bytes, dequantize_row_q4_g32, f16_to_f32, q2_g32_scales_offset,
    q2_g32_total_bytes, q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset,
    q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
    q4_row_stride_bytes, quantize_row_q2_g32_mse, quantize_row_q2_g64, quantize_row_q3_g32,
    quantize_row_q4_g32, quantize_row_q4_g32_mse,
};
use crate::tokenizer::AegonTokenizer;

/// On-disk location and sizing metadata for one packed MoE expert (`gate + up + down`) in an `.aegon` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AegonExpertLocation {
    /// Absolute byte offset of this expert in the `.aegon` file.
    pub file_offset: u64,
    /// Exact unpadded payload length (`gate + up + down`) in bytes.
    pub payload_len: usize,
    /// On-disk per-expert stride in bytes (`>= payload_len`; 4 KiB-multiple when `aligned_4k`).
    pub padded_len: usize,
    /// True when `file_offset % 4096 == 0 && padded_len % 4096 == 0` (ready for a single `O_DIRECT` pread).
    pub aligned_4k: bool,
}

fn aegon_expert_slice_and_loc<'a>(
    f: &'a AegonFile,
    name: &str,
    expert_idx: usize,
) -> Result<(&'a [u8], AegonExpertLocation), String> {
    let (e, bytes) = f.tensor(name)?;
    let n_exp = e.shape[0] as usize;
    let stride = e.shape[1] as usize;
    if expert_idx >= n_exp {
        return Err(format!("expert_idx {expert_idx} out of range for {name} ({n_exp})"));
    }
    let rel_start = expert_idx
        .checked_mul(stride)
        .ok_or_else(|| format!("expert offset overflow for {name} expert {expert_idx}"))?;
    let rel_end = rel_start
        .checked_add(stride)
        .ok_or_else(|| format!("expert end overflow for {name} expert {expert_idx}"))?;
    if rel_end > bytes.len() {
        return Err(format!(
            "expert {expert_idx} of {name} out of bounds ({rel_end} > {})",
            bytes.len()
        ));
    }
    let payload_len = if e.is_expert_align_4k() {
        match f.moe_expert_payload_bytes(e.dtype) {
            Some(p) => {
                if p > stride {
                    return Err(format!(
                        "{name}: expert payload_len {p} exceeds padded stride {stride}"
                    ));
                }
                p
            }
            None => stride,
        }
    } else {
        stride
    };
    let file_offset = e.data_offset + (rel_start as u64);
    let aligned_4k = (file_offset % EXPERT_ALIGN == 0) && ((stride as u64) % EXPERT_ALIGN == 0);
    let loc = AegonExpertLocation {
        file_offset,
        payload_len,
        padded_len: stride,
        aligned_4k,
    };
    Ok((&bytes[rel_start..rel_start + payload_len], loc))
}

#[derive(Clone)]
pub enum WeightSource {
    Aegon(Arc<AegonFile>),
    Gguf(Arc<GgufFile>),
    HfSafetensors(Arc<HfSafetensorsSource>),
}

/// Compute the maximal page-aligned `[start, end)` address range wholly contained inside
/// `[addr, addr + len)`. Partial leading and trailing pages are excluded so `madvise` never
/// alters access advice on pages shared with a neighbouring tensor.
#[inline]
pub fn interior_page_range(addr: usize, len: usize, page_size: usize) -> Option<(usize, usize)> {
    if len == 0 || page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let end = addr.checked_add(len)?;
    let mask = page_size - 1;
    let aligned_start = addr.checked_add(mask)? & !mask;
    let aligned_end = end & !mask;
    if aligned_end > aligned_start {
        Some((aligned_start, aligned_end))
    } else {
        None
    }
}

#[cfg(unix)]
fn madvise_random_interior(ptr: *const u8, len: usize) -> bool {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_RANDOM: i32 = 1;
    if ptr.is_null() || len == 0 {
        return false;
    }
    let ps = unsafe { getpagesize() };
    let page_size = if ps > 0 && (ps as usize).is_power_of_two() {
        ps as usize
    } else {
        4096usize
    };
    let Some((start, end)) = interior_page_range(ptr as usize, len, page_size) else {
        return false;
    };
    unsafe { madvise(start as *mut std::ffi::c_void, end - start, MADV_RANDOM) == 0 }
}

#[cfg(not(unix))]
fn madvise_random_interior(_ptr: *const u8, _len: usize) -> bool {
    false
}

#[derive(Clone, Copy)]
pub enum TensorView<'a> {
    AegonQ4Soa { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ4RowPacked { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ3Soa { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ2G32Soa { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ2G64Soa { bytes: &'a [u8], rows: usize, cols: usize },
    Gguf { ggml_type: GgmlType, bytes: &'a [u8], rows: usize, cols: usize },
}

fn dequantize_view_row(view: TensorView<'_>, r: usize, dst: &mut [f32]) -> Result<(), String> {
    match view {
        TensorView::AegonQ4Soa { bytes, rows, cols } => {
            let q_stride = cols / 2;
            let s_stride = (cols / 32) * 2;
            let sc_off = q4_g32_scales_offset(rows, cols);
            dequantize_row_q4_g32(
                &bytes[r * q_stride..(r + 1) * q_stride],
                &bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                dst,
            );
            Ok(())
        }
        TensorView::AegonQ4RowPacked { bytes, cols, .. } => {
            let stride = q4_row_stride_bytes(cols);
            dequantize_row_packed_q4_g32(&bytes[r * stride..(r + 1) * stride], dst);
            Ok(())
        }
        TensorView::AegonQ3Soa { bytes, rows, cols } => {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let sc_stride = (cols / 32) * 2;
            dequantize_row_q3_g32_bytes(
                &bytes[r * lo2_stride..(r + 1) * lo2_stride],
                &bytes[hi1_off + r * hi1_stride..hi1_off + (r + 1) * hi1_stride],
                &bytes[sc_off + r * sc_stride..sc_off + (r + 1) * sc_stride],
                dst,
            );
            Ok(())
        }
        TensorView::AegonQ2G32Soa { bytes, rows, cols } => {
            let sc_off = q2_g32_scales_offset(rows, cols);
            let q_stride = cols / 4;
            let s_stride = (cols / 32) * 2;
            dequantize_row_q2_g32(
                &bytes[r * q_stride..(r + 1) * q_stride],
                &bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                dst,
            );
            Ok(())
        }
        TensorView::AegonQ2G64Soa { bytes, rows, cols } => {
            let sc_off = q2_g64_scales_offset(rows, cols);
            let q_stride = cols / 4;
            let s_stride = (cols / 64) * 2;
            dequantize_row_q2_g64(
                &bytes[r * q_stride..(r + 1) * q_stride],
                &bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                dst,
            );
            Ok(())
        }
        TensorView::Gguf { ggml_type, bytes, cols, .. } => {
            let stride = ggml_type.row_bytes(cols)?;
            dequantize_gguf_row(ggml_type, &bytes[r * stride..(r + 1) * stride], dst)
        }
    }
}

/// Per-expert byte stride inside a 3D `.aegon` MoE expert tensor (`shape = [num_experts, rows, cols]`).
/// Every expert starts on a `DATA_ALIGN` (128-byte) boundary and has identical stride.
#[inline]
pub fn aegon_expert_matrix_stride(dtype: DType, rows: usize, cols: usize) -> Result<usize, String> {
    let raw = match dtype {
        DType::BF16 => rows * cols * 2,
        DType::Q4G32 => q4_g32_total_bytes(rows, cols),
        DType::Q3G32 => q3_g32_total_bytes(rows, cols),
        DType::Q2G32 => q2_g32_total_bytes(rows, cols),
        DType::Q2G64 => q2_g64_total_bytes(rows, cols),
        other => return Err(format!("unsupported .aegon 3D expert dtype {other:?}")),
    };
    Ok(align_up(raw as u64, DATA_ALIGN) as usize)
}

/// Metadata and zero-copy byte slice for a 3D `.aegon` MoE expert tensor `[num_experts, rows, cols]`.
#[derive(Clone, Copy)]
pub struct AegonExpertTensor<'a> {
    pub dtype: DType,
    pub num_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub expert_stride: usize,
    pub had_log2: u32,
    pub bytes: &'a [u8],
}

impl WeightSource {
    /// Auto-detect `.gguf` vs `.aegon` by magic bytes and open zero-copy `mmap`.
    /// Rejects directories so runtime backends never accidentally load an HF safetensors folder
    /// (use [`WeightSource::open_hf_dir`] in the packer instead).
    pub fn open(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        if meta.is_dir() {
            return Err(format!(
                "{} is a directory; WeightSource::open() only opens .aegon or .gguf files",
                path.display()
            ));
        }
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)
            .map_err(|e| format!("read header {}: {e}", path.display()))?;
        drop(f);

        if magic[0..4] == GGUF_MAGIC {
            Ok(Self::Gguf(Arc::new(GgufFile::open(path)?)))
        } else if magic == AEGON_MAGIC {
            Ok(Self::Aegon(Arc::new(AegonFile::open(path)?)))
        } else {
            Err(format!("unrecognized model magic in {}", path.display()))
        }
    }

    /// Explicitly open a HuggingFace Qwen3.5 / Qwen4MoE safetensors directory for packing.
    pub fn open_hf_dir(dir: &Path) -> Result<Self, String> {
        Ok(Self::HfSafetensors(Arc::new(HfSafetensorsSource::open(dir)?)))
    }

    /// Access the underlying `HfSafetensorsSource`, if this `WeightSource` was opened via [`open_hf_dir`].
    pub fn hf_source(&self) -> Option<&HfSafetensorsSource> {
        match self {
            Self::HfSafetensors(h) => Some(h),
            Self::Aegon(_) | Self::Gguf(_) => None,
        }
    }

    pub fn arch(&self) -> ModelArch {
        match self {
            Self::Aegon(f) => match f.header.arch_id {
                ArchId::QwenDense => ModelArch::Qwen35,
                ArchId::QwenMoE => ModelArch::Qwen4Moe,
                ArchId::Gemma4Text => ModelArch::Gemma4,
                ArchId::GqaDense => ModelArch::GqaDense,
            },
            Self::Gguf(g) => match g.arch() {
                Some("qwen35") => ModelArch::Qwen35,
                Some("qwen4exp") | Some("qwen4_moe") => ModelArch::Qwen4Moe,
                _ => ModelArch::Gemma4,
            },
            Self::HfSafetensors(h) => h.arch(),
        }
    }

    pub fn has_tensor(&self, logical_name: &str) -> bool {
        match self {
            Self::Aegon(f) => f.tensor(logical_name).is_ok(),
            Self::Gguf(g) => g.has_tensor(&Self::map_to_gguf_name(logical_name)),
            Self::HfSafetensors(h) => h.has_tensor(logical_name),
        }
    }

    pub fn load_gemma4_config(&self) -> Result<Gemma4Config, String> {
        match self {
            Self::Aegon(f) => Gemma4Config::from_json_bytes(f.config_bytes()),
            Self::Gguf(g) => gemma4_config_from_gguf(g),
            Self::HfSafetensors(_) => {
                Err("Gemma4 config is not loaded via WeightSource::HfSafetensors".into())
            }
        }
    }

    /// The config an engine should run: [`Self::load_qwen35_config`] with the experts-per-token
    /// setting applied (see [`crate::config::with_moe_top_k`]). Packing needs the stored config.
    pub fn load_qwen35_runtime_config(&self) -> Result<Qwen35Config, String> {
        let mut cfg = self.load_qwen35_config()?;
        cfg.apply_runtime_moe_top_k(!matches!(self, Self::HfSafetensors(_)))?;
        Ok(cfg)
    }

    pub fn load_qwen35_config(&self) -> Result<Qwen35Config, String> {
        match self {
            Self::Gguf(g) => qwen35_config_from_gguf(g),
            Self::Aegon(f) => Qwen35Config::from_json_bytes(f.config_bytes()),
            Self::HfSafetensors(h) => h.load_qwen35_config(),
        }
    }

    pub fn load_qwen4_moe_config(&self) -> Result<Qwen4MoeConfig, String> {
        match self {
            Self::Gguf(g) => qwen4_moe_config_from_gguf(g),
            Self::Aegon(f) => Qwen4MoeConfig::from_json_bytes(f.config_bytes()),
            Self::HfSafetensors(h) => h.load_qwen4_moe_config(),
        }
    }

    /// Path of the underlying `.aegon` file, if this `WeightSource` is backed by an `.aegon` archive.
    pub fn aegon_file_path(&self) -> Option<&Path> {
        match self {
            Self::Aegon(f) => Some(f.path()),
            Self::Gguf(_) | Self::HfSafetensors(_) => None,
        }
    }

    /// Zero-copy payload slice for a single contiguous Q2_G32 MoE expert (`gate + up + down`) in `.aegon`.
    /// Uses `shape[1]` (padded stride) strictly for indexing and returns the exact payload bytes.
    pub fn aegon_q2g32_expert(&self, layer: usize, expert_idx: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q2g32");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.0)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q2_G32 expert archive".into())
            }
        }
    }

    /// Zero-copy payload slice for a single contiguous Q2_G64 MoE expert (`gate + up + down`) in `.aegon`.
    /// Uses `shape[1]` (padded stride) strictly for indexing and returns the exact payload bytes.
    pub fn aegon_q2g64_expert(&self, layer: usize, expert_idx: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q2g64");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.0)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q2_G64 expert archive".into())
            }
        }
    }

    /// Zero-copy payload slice for a single contiguous Q3_G32 MoE expert (`gate + up + down`) in `.aegon`.
    /// Uses `shape[1]` (padded stride) strictly for indexing and returns the exact payload bytes.
    pub fn aegon_q3g32_expert(&self, layer: usize, expert_idx: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q3g32");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.0)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q3_G32 expert archive".into())
            }
        }
    }

    /// File-offset, payload length, padded length, and 4 KiB-alignment metadata for a Q2_G32 expert.
    pub fn aegon_q2g32_expert_location(
        &self,
        layer: usize,
        expert_idx: usize,
    ) -> Result<AegonExpertLocation, String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q2g32");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.1)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q2_G32 expert archive".into())
            }
        }
    }

    /// File-offset, payload length, padded length, and 4 KiB-alignment metadata for a Q2_G64 expert.
    pub fn aegon_q2g64_expert_location(
        &self,
        layer: usize,
        expert_idx: usize,
    ) -> Result<AegonExpertLocation, String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q2g64");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.1)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q2_G64 expert archive".into())
            }
        }
    }

    /// Returns true if `layer` has `.aegon` packed MoE expert tensors (homogeneous or mixed).
    pub fn has_aegon_experts(&self, layer: usize) -> bool {
        match self {
            Self::Aegon(f) => f.moe_experts.contains_key(&layer),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    /// Returns the Hadamard `log2(block_size)` shared by all `.aegon` expert tensors of `layer`
    /// (`0` if unrotated, GGUF, or no expert tensors in `layer`).
    pub fn layer_expert_had_log2(&self, layer: usize) -> u32 {
        match self {
            Self::Aegon(f) => f.moe_experts.get(&layer).map(|t| t.had_log2).unwrap_or(0),
            Self::Gguf(_) | Self::HfSafetensors(_) => 0,
        }
    }

    /// Resolve a routed expert's storage format, on-disk location (`file_offset`, `payload_len`,
    /// `padded_len`, `aligned_4k`), and layer Hadamard `had_log2` in an `.aegon` archive
    /// (works for both homogeneous legacy/aligned files and mixed per-expert `blk.L.exps_map` files).
    pub fn expert_io_location(
        &self,
        layer: usize,
        eid: usize,
    ) -> Result<(ExpertDType, AegonExpertLocation, u32), String> {
        match self {
            Self::Aegon(f) => {
                let tbl = f
                    .moe_experts
                    .get(&layer)
                    .ok_or_else(|| format!("layer {layer} has no .aegon expert tensors"))?;
                let slot = tbl.slots.get(eid).ok_or_else(|| {
                    format!(
                        "expert_idx {eid} out of range for layer {layer} ({} experts)",
                        tbl.slots.len()
                    )
                })?;
                Ok((
                    slot.dtype,
                    AegonExpertLocation {
                        file_offset: slot.file_offset,
                        payload_len: slot.payload_len,
                        padded_len: slot.padded_len,
                        aligned_4k: slot.aligned_4k,
                    },
                    tbl.had_log2,
                ))
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("expert_io_location is only supported for .aegon archives".into())
            }
        }
    }

    /// File-offset, payload length, padded length, and 4 KiB-alignment metadata for `(layer, expert_idx)`
    /// in an `.aegon` MoE archive (works for both homogeneous and mixed per-expert layers).
    pub fn aegon_expert_location(
        &self,
        layer: usize,
        expert_idx: usize,
    ) -> Result<AegonExpertLocation, String> {
        self.expert_io_location(layer, expert_idx).map(|(_, loc, _)| loc)
    }

    /// Resolve a routed expert's storage format, absolute file byte offset, payload byte length,
    /// and layer Hadamard `had_log2` in an `.aegon` archive (works for both homogeneous legacy
    /// files and mixed per-expert `blk.L.exps_map` files).
    pub fn expert_location(
        &self,
        layer: usize,
        eid: usize,
    ) -> Result<(ExpertDType, u64, usize, u32), String> {
        let (dt, loc, had) = self.expert_io_location(layer, eid)?;
        Ok((dt, loc.file_offset, loc.payload_len, had))
    }

    /// Cheap O(1) lookup of a single routed expert's `ExpertDType` in an `.aegon` archive.
    pub fn expert_dtype(&self, layer: usize, eid: usize) -> Result<ExpertDType, String> {
        self.expert_location(layer, eid).map(|(dt, _, _, _)| dt)
    }

    /// Zero-copy slice for a single routed expert payload (`gate | up | down`) in an `.aegon`
    /// archive, supporting both homogeneous and mixed per-expert layers (excludes any trailing 4 KiB padding).
    pub fn expert_bytes(&self, layer: usize, eid: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let (_, file_offset, len, _) = self.expert_location(layer, eid)?;
                let start = file_offset as usize;
                let end = start + len;
                Ok(&f.mmap.as_bytes()[start..end])
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("expert_bytes is only supported for .aegon archives".into())
            }
        }
    }

    /// Maximum expert payload byte length across all layers and experts in an `.aegon` archive
    /// (`0` if the archive has no `.aegon` MoE experts or is a GGUF file).
    pub fn max_expert_bytes(&self) -> usize {
        match self {
            Self::Aegon(f) => f.max_expert_bytes,
            Self::Gguf(_) | Self::HfSafetensors(_) => 0,
        }
    }

    /// Maximum on-disk padded expert stride across all layers and experts in an `.aegon` archive
    /// (`>= max_expert_bytes()`, 4 KiB-multiple when `TENSOR_FLAG_EXPERT_ALIGN_4K` is set).
    pub fn max_expert_padded_bytes(&self) -> usize {
        match self {
            Self::Aegon(f) => f.max_expert_padded_bytes,
            Self::Gguf(_) | Self::HfSafetensors(_) => 0,
        }
    }

    /// Returns the `ExpertDType` of every routed expert `0..num_experts` in `layer`.
    pub fn layer_expert_dtypes(&self, layer: usize) -> Result<Vec<ExpertDType>, String> {
        match self {
            Self::Aegon(f) => {
                let tbl = f
                    .moe_experts
                    .get(&layer)
                    .ok_or_else(|| format!("layer {layer} has no .aegon expert tensors"))?;
                Ok(tbl.slots.iter().map(|s| s.dtype).collect())
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("layer_expert_dtypes is only supported for .aegon archives".into())
            }
        }
    }

    pub fn load_tokenizer(&self) -> Result<AegonTokenizer, String> {
        match self {
            Self::Aegon(f) => AegonTokenizer::from_bytes(f.tokenizer_bytes()),
            Self::Gguf(g) => g.build_tokenizer(),
            Self::HfSafetensors(h) => h.load_tokenizer(),
        }
    }

    /// Map our canonical logical Gemma 4 tensor name to GGUF naming convention.
    fn map_to_gguf_name(logical: &str) -> String {
        match logical {
            "embed" => "token_embd.weight".to_string(),
            "ple" => "per_layer_token_embd.weight".to_string(),
            "ple_model_proj" => "per_layer_model_proj.weight".to_string(),
            "ple_proj_norm" => "per_layer_proj_norm.weight".to_string(),
            "final_norm" => "output_norm.weight".to_string(),
            other => {
                if let Some(rest) = other.strip_prefix('l') {
                    if let Some((idx, field)) = rest.split_once('.') {
                        let mapped = match field {
                            "in_norm" => "attn_norm.weight",
                            "post_attn_norm" => "post_attention_norm.weight",
                            "pre_ffn_norm" => "ffn_norm.weight",
                            "post_ffn_norm" => "post_ffw_norm.weight",
                            "post_ple_norm" => "post_norm.weight",
                            "q_norm" => "attn_q_norm.weight",
                            "k_norm" => "attn_k_norm.weight",
                            "scalar" => "layer_output_scale.weight",
                            "q" => "attn_q.weight",
                            "k" => "attn_k.weight",
                            "v" => "attn_v.weight",
                            "o" => "attn_output.weight",
                            "gate" => "ffn_gate.weight",
                            "up" => "ffn_up.weight",
                            "down" => "ffn_down.weight",
                            "ple_gate" => "inp_gate.weight",
                            "ple_proj" => "proj.weight",
                            _ => field,
                        };
                        return format!("blk.{idx}.{mapped}");
                    }
                }
                other.to_string()
            }
        }
    }

    /// Exact byte length of a tensor when materialized as `f32` (metadata-only, zero allocation).
    pub fn f32_vec_bytes(&self, logical_name: &str) -> Result<usize, String> {
        match self {
            Self::Aegon(f) => {
                let (_, bytes) = f.tensor(logical_name)?;
                Ok(bytes.len())
            }
            Self::Gguf(g) => {
                let gname = Self::map_to_gguf_name(logical_name);
                let (info, _) = g.tensor(&gname)?;
                let n: usize = info.dims.iter().map(|&d| d as usize).product();
                Ok(n.saturating_mul(4))
            }
            Self::HfSafetensors(h) => Ok(h.read_f32_vec(logical_name)?.len().saturating_mul(4)),
        }
    }

    /// Read a 1D F32 vector (norms, layer_scalar) from `.aegon`, `.gguf`, or HF safetensors.
    pub fn read_f32_vec(&self, logical_name: &str) -> Result<Vec<f32>, String> {
        match self {
            Self::Aegon(f) => {
                let (_, bytes) = f.tensor(logical_name)?;
                Ok(bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            Self::Gguf(g) => {
                let gname = Self::map_to_gguf_name(logical_name);
                let (info, bytes) = g.tensor(&gname)?;
                let n: usize = info.dims.iter().map(|&d| d as usize).product();
                let mut out = vec![0.0f32; n];
                dequantize_gguf_row(info.ggml_type, bytes, &mut out)?;
                Ok(out)
            }
            Self::HfSafetensors(h) => h.read_f32_vec(logical_name),
        }
    }

    /// Get a zero-copy 2D matrix view `[rows, cols]` for GEMV or embedding row lookup.
    pub fn matrix(&self, logical_name: &str) -> Result<TensorView<'_>, String> {
        match self {
            Self::Aegon(f) => {
                let (e, bytes) = f.tensor(logical_name)?;
                if e.ndim < 2 {
                    return Err(format!(
                        ".aegon tensor '{logical_name}' expected 2D, got ndim={}",
                        e.ndim
                    ));
                }
                let rows = e.shape[0] as usize;
                let cols = e.shape[1] as usize;
                match e.dtype {
                    DType::F32 => Ok(TensorView::Gguf {
                        ggml_type: GgmlType::F32,
                        bytes,
                        rows,
                        cols,
                    }),
                    DType::F16 => Ok(TensorView::Gguf {
                        ggml_type: GgmlType::F16,
                        bytes,
                        rows,
                        cols,
                    }),
                    DType::BF16 => Ok(TensorView::Gguf {
                        ggml_type: GgmlType::BF16,
                        bytes,
                        rows,
                        cols,
                    }),
                    DType::Q4G32
                        if matches!(
                            logical_name,
                            "embed" | "ple" | "token_embd.weight" | "per_layer_token_embd.weight"
                        ) =>
                    {
                        Ok(TensorView::AegonQ4RowPacked { bytes, rows, cols })
                    }
                    DType::Q4G32 => Ok(TensorView::AegonQ4Soa { bytes, rows, cols }),
                    DType::Q3G32 => Ok(TensorView::AegonQ3Soa { bytes, rows, cols }),
                    DType::Q2G32 => Ok(TensorView::AegonQ2G32Soa { bytes, rows, cols }),
                    DType::Q2G64 => Ok(TensorView::AegonQ2G64Soa { bytes, rows, cols }),
                    DType::U16 => Err(format!("tensor '{logical_name}' is a U16 map, not a weight matrix")),
                    DType::Q8G32 => Err(format!(
                        "unsupported .aegon matrix dtype Q8G32 for tensor '{logical_name}'"
                    )),
                }
            }
            Self::Gguf(g) => {
                let gname = Self::map_to_gguf_name(logical_name);
                let (info, bytes) = g.tensor(&gname)?;
                if info.dims.len() < 2 {
                    return Err(format!("GGUF tensor '{gname}' expected 2D, got {:?}", info.dims));
                }
                // GGUF dims are innermost-first: dims[0] = cols, dims[1] = rows!
                let cols = info.dims[0] as usize;
                let rows = info.dims[1] as usize;
                Ok(TensorView::Gguf {
                    ggml_type: info.ggml_type,
                    bytes,
                    rows,
                    cols,
                })
            }
            Self::HfSafetensors(h) => h.direct_matrix_view(logical_name),
        }
    }

    /// Returns the Hadamard rotation `log2(block_size)` for `name` (0 for GGUF / unrotated / missing).
    pub fn hadamard_log2(&self, name: &str) -> u32 {
        match self {
            Self::Aegon(f) => f.tensor(name).map(|(e, _)| e.had_log2()).unwrap_or(0),
            Self::Gguf(_) | Self::HfSafetensors(_) => 0,
        }
    }

    /// Returns true when the tensor exists in an `.aegon` archive with `DType::Q3G32`.
    pub fn is_q3_g32(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q3G32)
                .unwrap_or(false),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    /// Returns true when the tensor exists in an `.aegon` archive with `DType::Q2G32`.
    pub fn is_q2_g32(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q2G32)
                .unwrap_or(false),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    /// Returns true when the tensor exists in an `.aegon` archive with `DType::Q2G64`.
    pub fn is_q2_g64(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q2G64)
                .unwrap_or(false),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    /// Inspect a 3D `.aegon` MoE expert tensor `[num_experts, rows, cols]` with contiguous
    /// equally-sized experts addressed by `expert_idx * expert_stride`.
    pub fn aegon_expert_tensor(&self, name: &str) -> Result<AegonExpertTensor<'_>, String> {
        let Self::Aegon(f) = self else {
            return Err(format!("'{name}' is not in an .aegon archive"));
        };
        let (e, bytes) = f.tensor(name)?;
        if e.ndim != 3 {
            return Err(format!(
                ".aegon tensor '{name}' expected 3D [num_experts, rows, cols], got ndim={}",
                e.ndim
            ));
        }
        let num_experts = e.shape[0] as usize;
        let rows = e.shape[1] as usize;
        let cols = e.shape[2] as usize;
        let expert_stride = aegon_expert_matrix_stride(e.dtype, rows, cols)?;
        if num_experts.checked_mul(expert_stride) != Some(bytes.len()) {
            return Err(format!(
                ".aegon tensor '{name}' size {} != num_experts({num_experts}) * stride({expert_stride})",
                bytes.len()
            ));
        }
        Ok(AegonExpertTensor {
            dtype: e.dtype,
            num_experts,
            rows,
            cols,
            expert_stride,
            had_log2: e.had_log2(),
            bytes,
        })
    }

    /// Zero-copy 2D `[rows, cols]` slice of a 3D MoE expert tensor
    /// (`[cols, rows, num_experts]` in GGUF; `[num_experts, rows, cols]` in `.aegon`).
    pub fn expert_matrix(&self, gguf_name: &str, expert_idx: usize) -> Result<TensorView<'_>, String> {
        match self {
            Self::Gguf(g) => {
                let (info, bytes) = g.tensor(gguf_name)?;
                if info.dims.len() < 3 {
                    return Err(format!("GGUF tensor '{gguf_name}' expected 3D, got {:?}", info.dims));
                }
                let cols = info.dims[0] as usize;
                let rows = info.dims[1] as usize;
                let num_experts = info.dims[2] as usize;
                if expert_idx >= num_experts {
                    return Err(format!(
                        "expert_idx {expert_idx} out of range for '{gguf_name}' ({num_experts})"
                    ));
                }
                let exp_bytes = rows * info.ggml_type.row_bytes(cols)?;
                let start = expert_idx * exp_bytes;
                let end = start + exp_bytes;
                Ok(TensorView::Gguf {
                    ggml_type: info.ggml_type,
                    bytes: &bytes[start..end],
                    rows,
                    cols,
                })
            }
            Self::Aegon(_) => {
                let t = self.aegon_expert_tensor(gguf_name)?;
                if expert_idx >= t.num_experts {
                    return Err(format!(
                        "expert_idx {expert_idx} out of range for '{gguf_name}' ({})",
                        t.num_experts
                    ));
                }
                let start = expert_idx * t.expert_stride;
                let slice = &t.bytes[start..start + t.expert_stride];
                let rows = t.rows;
                let cols = t.cols;
                match t.dtype {
                    DType::BF16 => Ok(TensorView::Gguf {
                        ggml_type: GgmlType::BF16,
                        bytes: &slice[..rows * cols * 2],
                        rows,
                        cols,
                    }),
                    DType::Q4G32 => Ok(TensorView::AegonQ4Soa {
                        bytes: &slice[..q4_g32_total_bytes(rows, cols)],
                        rows,
                        cols,
                    }),
                    DType::Q3G32 => Ok(TensorView::AegonQ3Soa {
                        bytes: &slice[..q3_g32_total_bytes(rows, cols)],
                        rows,
                        cols,
                    }),
                    DType::Q2G32 => Ok(TensorView::AegonQ2G32Soa {
                        bytes: &slice[..q2_g32_total_bytes(rows, cols)],
                        rows,
                        cols,
                    }),
                    DType::Q2G64 => Ok(TensorView::AegonQ2G64Soa {
                        bytes: &slice[..q2_g64_total_bytes(rows, cols)],
                        rows,
                        cols,
                    }),
                    other => Err(format!(
                        "unsupported .aegon 3D expert dtype {other:?} in '{gguf_name}'"
                    )),
                }
            }
            Self::HfSafetensors(h) => h.expert_matrix(gguf_name, expert_idx),
        }
    }

    /// Drop clean mmap pages backing `name` when streaming from an HF safetensors directory.
    /// No-op for `.aegon` and `.gguf`.
    pub fn release_tensor_pages(&self, name: &str) {
        if let Self::HfSafetensors(h) = self {
            h.release_tensor_pages(name);
        }
    }

    /// Drop clean mmap pages backing rows `[row_start..row_end)` of `name` when streaming from HF.
    pub fn release_matrix_rows(&self, name: &str, row_start: usize, row_end: usize) {
        if let Self::HfSafetensors(h) = self {
            h.release_matrix_rows(name, row_start, row_end);
        }
    }

    /// Drop clean mmap pages backing layer `layer`'s MoE expert tensors when streaming from HF.
    pub fn release_layer_expert_pages(&self, layer: usize) {
        if let Self::HfSafetensors(h) = self {
            h.release_layer_expert_pages(layer);
        }
    }

    /// Ask the OS to start reading a row that [`lookup_row_f32`](Self::lookup_row_f32) will need soon.
    pub fn hint_row(&self, logical_name: &str, row_idx: usize) {
        let (bytes, stride, rows) = match self.matrix(logical_name) {
            Ok(TensorView::AegonQ4RowPacked { bytes, rows, cols }) => (bytes, q4_row_stride_bytes(cols), rows),
            Ok(TensorView::Gguf { ggml_type, bytes, rows, cols }) => match ggml_type.row_bytes(cols) {
                Ok(stride) => (bytes, stride, rows),
                Err(_) => return,
            },
            _ => return,
        };
        let r = row_idx.min(rows.saturating_sub(1));
        if let Some(row) = bytes.get(r * stride..(r + 1) * stride) {
            crate::moe_prefetch::madvise_willneed(row.as_ptr(), row.len());
        }
    }

    /// Issue `MADV_WILLNEED` for a batch of scattered row indices of `logical_name`.
    pub fn hint_rows(&self, logical_name: &str, row_indices: &[u32]) {
        for &idx in row_indices {
            self.hint_row(logical_name, idx as usize);
        }
    }

    /// Apply `MADV_RANDOM` strictly to the full pages wholly contained inside `logical_name`,
    /// never touching any partial leading/trailing page shared with a neighbouring tensor.
    pub fn advise_tensor_random(&self, logical_name: &str) -> bool {
        let bytes = match self.matrix(logical_name) {
            Ok(TensorView::AegonQ4Soa { bytes, .. })
            | Ok(TensorView::AegonQ4RowPacked { bytes, .. })
            | Ok(TensorView::AegonQ3Soa { bytes, .. })
            | Ok(TensorView::AegonQ2G32Soa { bytes, .. })
            | Ok(TensorView::AegonQ2G64Soa { bytes, .. })
            | Ok(TensorView::Gguf { bytes, .. }) => bytes,
            Err(_) => return false,
        };
        madvise_random_interior(bytes.as_ptr(), bytes.len())
    }

    /// Dequantize a single row `row_idx` of a 2D embedding/PLE/weight matrix into `dst[0..cols]`.
    pub fn lookup_row_f32(&self, logical_name: &str, row_idx: usize, dst: &mut [f32]) -> Result<(), String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, _) = h.matrix_shape(logical_name)?;
            let r = row_idx.min(rows.saturating_sub(1));
            return h.read_matrix_row_f32(logical_name, r, dst);
        }
        let view = self.matrix(logical_name)?;
        match view {
            TensorView::AegonQ4RowPacked { bytes, rows, cols } => {
                let r = row_idx.min(rows - 1);
                let stride = q4_row_stride_bytes(cols);
                dequantize_row_packed_q4_g32(&bytes[r * stride..(r + 1) * stride], dst);
                Ok(())
            }
            TensorView::AegonQ3Soa { bytes, rows, cols } => {
                let r = row_idx.min(rows - 1);
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let sc_stride = (cols / 32) * 2;
                dequantize_row_q3_g32_bytes(
                    &bytes[r * lo2_stride..(r + 1) * lo2_stride],
                    &bytes[hi1_off + r * hi1_stride..hi1_off + (r + 1) * hi1_stride],
                    &bytes[sc_off + r * sc_stride..sc_off + (r + 1) * sc_stride],
                    dst,
                );
                Ok(())
            }
            TensorView::Gguf { ggml_type, bytes, rows, cols } => {
                let r = row_idx.min(rows - 1);
                let stride = ggml_type.row_bytes(cols)?;
                dequantize_gguf_row(ggml_type, &bytes[r * stride..(r + 1) * stride], dst)
            }
            TensorView::AegonQ2G32Soa { rows, .. } | TensorView::AegonQ2G64Soa { rows, .. } => {
                let r = row_idx.min(rows - 1);
                dequantize_view_row(view, r, dst)
            }
            TensorView::AegonQ4Soa { .. } => {
                Err(format!("cannot row-lookup SoA matrix '{logical_name}'"))
            }
        }
    }

    /// Copy or repack a 2D weight matrix into a Hexagon-native `Q4_G32` SoA byte buffer.
    /// - `.aegon` Q4_G32 SoA: direct memcpy (zero math!)
    /// - `.gguf` Q4_0: 100% lossless byte shuffle (zero requantization!)
    /// - `.gguf` Q4_K/Q6_K/Q5_K/Q8_0/BF16/F16/F32 or `.aegon` Q3_G32: fast parallel repack directly into `dst`!
    pub fn write_matrix_as_q4_soa(&self, logical_name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        self.write_matrix_as_q4_soa_impl(logical_name, dst, false)
    }

    /// Same as [`write_matrix_as_q4_soa`](Self::write_matrix_as_q4_soa), but uses MSE-optimal
    /// scale clipping (`quantize_row_q4_g32_mse`) whenever re-quantizing non-Q4_0 weights.
    pub fn write_matrix_as_q4_soa_mse(&self, logical_name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        self.write_matrix_as_q4_soa_impl(logical_name, dst, true)
    }

    fn write_matrix_as_q4_soa_impl(
        &self,
        logical_name: &str,
        dst: &mut [u8],
        use_mse: bool,
    ) -> Result<(usize, usize), String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(logical_name)?;
            let sc_off = q4_g32_scales_offset(rows, cols);
            let expected = q4_g32_total_bytes(rows, cols);
            if dst.len() < expected {
                return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
            }
            let q_stride = cols / 2;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            dst[rows * q_stride..sc_off].fill(0);
            dst[sc_off + rows * s_stride..expected].fill(0);
            let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
            let sc_all = &mut sc_rest[..rows * s_stride];
            let n_thr = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(rows.max(1));
            let per_thr = (rows + n_thr - 1) / n_thr;
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                let mut q_rem = &mut qs_all[..rows * q_stride];
                let mut s_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = per_thr.min(rows - r0);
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
                            if let Err(e) = h.read_matrix_row_f32(logical_name, start_r + r, &mut f32_row) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                            if use_mse {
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
                            let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                            for (g, &hv) in sc_tmp.iter().enumerate() {
                                let b = hv.to_le_bytes();
                                sd[g * 2] = b[0];
                                sd[g * 2 + 1] = b[1];
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            return Ok((rows, cols));
        }
        let view = self.matrix(logical_name)?;
        match view {
            TensorView::AegonQ4Soa { bytes, rows, cols } => {
                if dst.len() < bytes.len() {
                    return Err(format!("dst too small for {logical_name}: {} < {}", dst.len(), bytes.len()));
                }
                dst[..bytes.len()].copy_from_slice(bytes);
                Ok((rows, cols))
            }
            TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. } => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let expected = q4_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
                }
                let q_stride = cols / 2;
                let n_groups = cols / 32;
                let s_stride = n_groups * 2;
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let sc_all = &mut sc_rest[..rows * s_stride];
                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(rows.max(1));
                let per_thr = (rows + n_thr - 1) / n_thr;
                std::thread::scope(|s| {
                    let mut q_rem = &mut qs_all[..rows * q_stride];
                    let mut s_rem = sc_all;
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let take = per_thr.min(rows - r0);
                        let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                        let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                        let start_r = r0;
                        q_rem = qn;
                        s_rem = sn;
                        r0 += take;
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            let mut sc_tmp = vec![0u16; n_groups];
                            for r in 0..take {
                                dequantize_view_row(view, start_r + r, &mut f32_row).unwrap();
                                if use_mse {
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
                                let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                                for (g, &h) in sc_tmp.iter().enumerate() {
                                    let b = h.to_le_bytes();
                                    sd[g * 2] = b[0];
                                    sd[g * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                Ok((rows, cols))
            }
            TensorView::Gguf { ggml_type, bytes, rows, cols } => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let expected = q4_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
                }
                let q_stride = cols / 2;
                let n_groups = cols / 32;
                let s_stride = n_groups * 2;
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let sc_all = &mut sc_rest[..rows * s_stride];

                if ggml_type == GgmlType::Q4_0 {
                    // 100% LOSSLESS zero-math AoS -> SoA byte shuffle!
                    let row_in = n_groups * 18;
                    for r in 0..rows {
                        let src_row = &bytes[r * row_in..(r + 1) * row_in];
                        let q_dst = &mut qs_all[r * q_stride..(r + 1) * q_stride];
                        let s_dst = &mut sc_all[r * s_stride..(r + 1) * s_stride];
                        for g in 0..n_groups {
                            let blk = &src_row[g * 18..(g + 1) * 18];
                            s_dst[g * 2] = blk[0];
                            s_dst[g * 2 + 1] = blk[1];
                            q_dst[g * 16..(g + 1) * 16].copy_from_slice(&blk[2..18]);
                        }
                    }
                } else {
                    // Parallel row dequantize -> Q4_G32 SoA pack
                    let row_in = ggml_type.row_bytes(cols)?;
                    let n_thr = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(rows.max(1));
                    let per_thr = (rows + n_thr - 1) / n_thr;
                    std::thread::scope(|s| {
                        let mut q_rem = &mut qs_all[..rows * q_stride];
                        let mut s_rem = sc_all;
                        let mut r0 = 0usize;
                        while r0 < rows {
                            let take = per_thr.min(rows - r0);
                            let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                            let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                            let in_chunk = &bytes[r0 * row_in..(r0 + take) * row_in];
                            q_rem = qn;
                            s_rem = sn;
                            r0 += take;
                            s.spawn(move || {
                                let mut f32_row = vec![0.0f32; cols];
                                let mut sc_tmp = vec![0u16; n_groups];
                                for r in 0..take {
                                    dequantize_gguf_row(
                                        ggml_type,
                                        &in_chunk[r * row_in..(r + 1) * row_in],
                                        &mut f32_row,
                                    )
                                    .unwrap();
                                    if use_mse {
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
                                    let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                                    for (g, &h) in sc_tmp.iter().enumerate() {
                                        let b = h.to_le_bytes();
                                        sd[g * 2] = b[0];
                                        sd[g * 2 + 1] = b[1];
                                    }
                                }
                            });
                        }
                    });
                }
                Ok((rows, cols))
            }
            TensorView::AegonQ4RowPacked { bytes, rows, cols } => {
                // Zero-math lossless row-packed Q4_G32 -> SoA Q4_G32 byte split!
                let sc_off = q4_g32_scales_offset(rows, cols);
                let expected = q4_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
                }
                let q_stride = cols / 2;
                let s_stride = (cols / 32) * 2;
                let row_stride = q4_row_stride_bytes(cols);
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let sc_all = &mut sc_rest[..rows * s_stride];
                for r in 0..rows {
                    let src = &bytes[r * row_stride..(r + 1) * row_stride];
                    qs_all[r * q_stride..(r + 1) * q_stride].copy_from_slice(&src[..q_stride]);
                    sc_all[r * s_stride..(r + 1) * s_stride].copy_from_slice(&src[q_stride..q_stride + s_stride]);
                }
                Ok((rows, cols))
            }
        }
    }

    pub fn q4_soa_size_bytes(&self, logical_name: &str) -> Result<usize, String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(logical_name)?;
            return Ok(q4_g32_total_bytes(rows, cols));
        }
        let view = self.matrix(logical_name)?;
        match view {
            TensorView::AegonQ4Soa { bytes, .. } => Ok(bytes.len()),
            TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. } => {
                Ok(q4_g32_total_bytes(rows, cols))
            }
        }
    }

    /// Byte size required for a `Q3_G32` 3-plane 128B-aligned SoA copy of `name`.
    pub fn q3_soa_size_bytes(&self, name: &str) -> Result<usize, String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(name)?;
            return Ok(q3_g32_total_bytes(rows, cols));
        }
        let view = self.matrix(name)?;
        match view {
            TensorView::AegonQ3Soa { bytes, .. } => Ok(bytes.len()),
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => Ok(q3_g32_total_bytes(rows, cols)),
        }
    }

    /// Byte size required for a `Q2_G32` 128B-aligned SoA copy of `name`.
    pub fn q2_g32_soa_size_bytes(&self, name: &str) -> Result<usize, String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(name)?;
            return Ok(q2_g32_total_bytes(rows, cols));
        }
        let view = self.matrix(name)?;
        match view {
            TensorView::AegonQ2G32Soa { bytes, .. } => Ok(bytes.len()),
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => Ok(q2_g32_total_bytes(rows, cols)),
        }
    }

    /// Byte size required for a `Q2_G64` 128B-aligned SoA copy of `name`.
    pub fn q2_g64_soa_size_bytes(&self, name: &str) -> Result<usize, String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(name)?;
            return Ok(q2_g64_total_bytes(rows, cols));
        }
        let view = self.matrix(name)?;
        match view {
            TensorView::AegonQ2G64Soa { bytes, .. } => Ok(bytes.len()),
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => Ok(q2_g64_total_bytes(rows, cols)),
        }
    }

    /// Copy or repack a 2D weight matrix into the 128B-aligned `Q2_G32` SoA byte buffer.
    /// - `.aegon` `DType::Q2G32`: direct memcpy (zero math!)
    /// - Any other source: parallel row-wise MSE `quantize_row_q2_g32_mse`.
    pub fn write_matrix_as_q2_g32_soa(&self, name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        let view = self.matrix(name)?;
        if let TensorView::AegonQ2G32Soa { bytes, rows, cols } = view {
            if dst.len() < bytes.len() {
                return Err(format!("dst too small for {name}: {} < {}", dst.len(), bytes.len()));
            }
            dst[..bytes.len()].copy_from_slice(bytes);
            return Ok((rows, cols));
        }
        let (rows, cols) = self.matrix_shape(name)?;
        let sc_off = q2_g32_scales_offset(rows, cols);
        let expected = q2_g32_total_bytes(rows, cols);
        if dst.len() < expected {
            return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
        }
        let q_stride = cols / 4;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        dst[rows * q_stride..sc_off].fill(0);
        dst[sc_off + rows * s_stride..expected].fill(0);

        let (qs_part, sc_rest) = dst.split_at_mut(sc_off);
        let qs_all = &mut qs_part[..rows * q_stride];
        let sc_all = &mut sc_rest[..rows * s_stride];
        let n_thr = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(rows.max(1));
        let per_thr = (rows + n_thr - 1) / n_thr;
        std::thread::scope(|s| {
            let mut q_rem = qs_all;
            let mut s_rem = sc_all;
            let mut r0 = 0usize;
            while r0 < rows {
                let take = per_thr.min(rows - r0);
                let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                let start_r = r0;
                q_rem = qn;
                s_rem = sn;
                r0 += take;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    let mut sc_tmp = vec![0u16; n_groups];
                    for r in 0..take {
                        dequantize_view_row(view, start_r + r, &mut f32_row).unwrap();
                        quantize_row_q2_g32_mse(
                            &f32_row,
                            &mut qc[r * q_stride..(r + 1) * q_stride],
                            &mut sc_tmp,
                        );
                        let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                        for (g, &h) in sc_tmp.iter().enumerate() {
                            let b = h.to_le_bytes();
                            sd[g * 2] = b[0];
                            sd[g * 2 + 1] = b[1];
                        }
                    }
                });
            }
        });
        Ok((rows, cols))
    }

    /// Copy or repack a 2D weight matrix into the 128B-aligned `Q2_G64` SoA byte buffer.
    /// - `.aegon` `DType::Q2G64`: direct memcpy (zero math!)
    /// - Any other source: parallel row-wise MSE `quantize_row_q2_g64`.
    pub fn write_matrix_as_q2_g64_soa(&self, name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        let view = self.matrix(name)?;
        if let TensorView::AegonQ2G64Soa { bytes, rows, cols } = view {
            if dst.len() < bytes.len() {
                return Err(format!("dst too small for {name}: {} < {}", dst.len(), bytes.len()));
            }
            dst[..bytes.len()].copy_from_slice(bytes);
            return Ok((rows, cols));
        }
        let (rows, cols) = self.matrix_shape(name)?;
        if cols % 64 != 0 {
            return Err(format!("Q2_G64 requires cols % 64 == 0 for {name}, got {cols}"));
        }
        let sc_off = q2_g64_scales_offset(rows, cols);
        let expected = q2_g64_total_bytes(rows, cols);
        if dst.len() < expected {
            return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
        }
        let q_stride = cols / 4;
        let n_groups = cols / 64;
        let s_stride = n_groups * 2;
        dst[rows * q_stride..sc_off].fill(0);
        dst[sc_off + rows * s_stride..expected].fill(0);

        let (qs_part, sc_rest) = dst.split_at_mut(sc_off);
        let qs_all = &mut qs_part[..rows * q_stride];
        let sc_all = &mut sc_rest[..rows * s_stride];
        let n_thr = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(rows.max(1));
        let per_thr = (rows + n_thr - 1) / n_thr;
        std::thread::scope(|s| {
            let mut q_rem = qs_all;
            let mut s_rem = sc_all;
            let mut r0 = 0usize;
            while r0 < rows {
                let take = per_thr.min(rows - r0);
                let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                let start_r = r0;
                q_rem = qn;
                s_rem = sn;
                r0 += take;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    let mut sc_tmp = vec![0u16; n_groups];
                    for r in 0..take {
                        dequantize_view_row(view, start_r + r, &mut f32_row).unwrap();
                        quantize_row_q2_g64(
                            &f32_row,
                            &mut qc[r * q_stride..(r + 1) * q_stride],
                            &mut sc_tmp,
                        );
                        let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                        for (g, &h) in sc_tmp.iter().enumerate() {
                            let b = h.to_le_bytes();
                            sd[g * 2] = b[0];
                            sd[g * 2 + 1] = b[1];
                        }
                    }
                });
            }
        });
        Ok((rows, cols))
    }

    /// Copy or repack a 2D weight matrix into the 3-plane 128B-aligned `Q3_G32` SoA byte buffer.
    /// - `.aegon` `DType::Q3G32`: direct memcpy (zero math!)
    /// - Any other source (`.gguf` or `.aegon` `Q4_G32`): parallel row-wise `quantize_row_q3_g32`!
    pub fn write_matrix_as_q3_soa(&self, name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(name)?;
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let expected = q3_g32_total_bytes(rows, cols);
            if dst.len() < expected {
                return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
            }
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let n_groups = cols / 32;
            let sc_stride = n_groups * 2;
            dst[rows * lo2_stride..hi1_off].fill(0);
            dst[hi1_off + rows * hi1_stride..sc_off].fill(0);
            dst[sc_off + rows * sc_stride..expected].fill(0);
            let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
            let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
            let lo2_all = &mut lo2_part[..rows * lo2_stride];
            let hi1_all = &mut hi1_part[..rows * hi1_stride];
            let sc_all = &mut rest2[..rows * sc_stride];
            let n_thr = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(rows.max(1));
            let per_thr = (rows + n_thr - 1) / n_thr;
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                let mut lo2_rem = lo2_all;
                let mut hi1_rem = hi1_all;
                let mut sc_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = per_thr.min(rows - r0);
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
                            if let Err(e) = h.read_matrix_row_f32(name, start_r + r, &mut f32_row) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                            quantize_row_q3_g32(
                                &f32_row,
                                &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                &mut sc_tmp,
                            );
                            let sd = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                            for (g, &hv) in sc_tmp.iter().enumerate() {
                                let b = hv.to_le_bytes();
                                sd[g * 2] = b[0];
                                sd[g * 2 + 1] = b[1];
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            return Ok((rows, cols));
        }
        let view = self.matrix(name)?;
        match view {
            TensorView::AegonQ3Soa { bytes, rows, cols } => {
                if dst.len() < bytes.len() {
                    return Err(format!("dst too small for {name}: {} < {}", dst.len(), bytes.len()));
                }
                dst[..bytes.len()].copy_from_slice(bytes);
                Ok((rows, cols))
            }
            TensorView::Gguf { ggml_type, bytes, rows, cols } => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let expected = q3_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
                }
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let n_groups = cols / 32;
                let sc_stride = n_groups * 2;
                // Zero-fill alignment padding gaps so output bytes are deterministic
                dst[rows * lo2_stride..hi1_off].fill(0);
                dst[hi1_off + rows * hi1_stride..sc_off].fill(0);
                dst[sc_off + rows * sc_stride..expected].fill(0);

                let row_in = ggml_type.row_bytes(cols)?;
                let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
                let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
                let lo2_all = &mut lo2_part[..rows * lo2_stride];
                let hi1_all = &mut hi1_part[..rows * hi1_stride];
                let sc_all = &mut rest2[..rows * sc_stride];

                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(rows.max(1));
                let per_thr = (rows + n_thr - 1) / n_thr;
                std::thread::scope(|s| {
                    let mut lo2_rem = lo2_all;
                    let mut hi1_rem = hi1_all;
                    let mut sc_rem = sc_all;
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let take = per_thr.min(rows - r0);
                        let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                        let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                        let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                        let in_chunk = &bytes[r0 * row_in..(r0 + take) * row_in];
                        lo2_rem = lo2_n;
                        hi1_rem = hi1_n;
                        sc_rem = sc_n;
                        r0 += take;
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            let mut sc_tmp = vec![0u16; n_groups];
                            for r in 0..take {
                                dequantize_gguf_row(
                                    ggml_type,
                                    &in_chunk[r * row_in..(r + 1) * row_in],
                                    &mut f32_row,
                                )
                                .unwrap();
                                quantize_row_q3_g32(
                                    &f32_row,
                                    &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                    &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                    &mut sc_tmp,
                                );
                                let sd = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                                for (g, &h) in sc_tmp.iter().enumerate() {
                                    let b = h.to_le_bytes();
                                    sd[g * 2] = b[0];
                                    sd[g * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                Ok((rows, cols))
            }
            TensorView::AegonQ4Soa { bytes, rows, cols } => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let expected = q3_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
                }
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let n_groups = cols / 32;
                let sc_stride = n_groups * 2;
                let q4_stride = cols / 2;
                let q4_sc_off = q4_g32_scales_offset(rows, cols);
                dst[rows * lo2_stride..hi1_off].fill(0);
                dst[hi1_off + rows * hi1_stride..sc_off].fill(0);
                dst[sc_off + rows * sc_stride..expected].fill(0);

                let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
                let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
                let lo2_all = &mut lo2_part[..rows * lo2_stride];
                let hi1_all = &mut hi1_part[..rows * hi1_stride];
                let sc_all = &mut rest2[..rows * sc_stride];

                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(rows.max(1));
                let per_thr = (rows + n_thr - 1) / n_thr;
                std::thread::scope(|s| {
                    let mut lo2_rem = lo2_all;
                    let mut hi1_rem = hi1_all;
                    let mut sc_rem = sc_all;
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let take = per_thr.min(rows - r0);
                        let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                        let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                        let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                        let start_r = r0;
                        lo2_rem = lo2_n;
                        hi1_rem = hi1_n;
                        sc_rem = sc_n;
                        r0 += take;
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            let mut sc_tmp = vec![0u16; n_groups];
                            for r in 0..take {
                                let rr = start_r + r;
                                dequantize_row_q4_g32(
                                    &bytes[rr * q4_stride..(rr + 1) * q4_stride],
                                    &bytes[q4_sc_off + rr * sc_stride..q4_sc_off + (rr + 1) * sc_stride],
                                    &mut f32_row,
                                );
                                quantize_row_q3_g32(
                                    &f32_row,
                                    &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                    &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                    &mut sc_tmp,
                                );
                                let sd = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                                for (g, &h) in sc_tmp.iter().enumerate() {
                                    let b = h.to_le_bytes();
                                    sd[g * 2] = b[0];
                                    sd[g * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                Ok((rows, cols))
            }
            TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. } => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let expected = q3_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
                }
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let n_groups = cols / 32;
                let sc_stride = n_groups * 2;
                dst[rows * lo2_stride..hi1_off].fill(0);
                dst[hi1_off + rows * hi1_stride..sc_off].fill(0);
                dst[sc_off + rows * sc_stride..expected].fill(0);

                let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
                let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
                let lo2_all = &mut lo2_part[..rows * lo2_stride];
                let hi1_all = &mut hi1_part[..rows * hi1_stride];
                let sc_all = &mut rest2[..rows * sc_stride];

                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(rows.max(1));
                let per_thr = (rows + n_thr - 1) / n_thr;
                std::thread::scope(|s| {
                    let mut lo2_rem = lo2_all;
                    let mut hi1_rem = hi1_all;
                    let mut sc_rem = sc_all;
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let take = per_thr.min(rows - r0);
                        let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                        let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                        let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                        let start_r = r0;
                        lo2_rem = lo2_n;
                        hi1_rem = hi1_n;
                        sc_rem = sc_n;
                        r0 += take;
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            let mut sc_tmp = vec![0u16; n_groups];
                            for r in 0..take {
                                dequantize_view_row(view, start_r + r, &mut f32_row).unwrap();
                                quantize_row_q3_g32(
                                    &f32_row,
                                    &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                    &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                    &mut sc_tmp,
                                );
                                let sd = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                                for (g, &h) in sc_tmp.iter().enumerate() {
                                    let b = h.to_le_bytes();
                                    sd[g * 2] = b[0];
                                    sd[g * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                Ok((rows, cols))
            }
        }
    }

    pub fn matrix_shape(&self, logical_name: &str) -> Result<(usize, usize), String> {
        if let Self::HfSafetensors(h) = self {
            return h.matrix_shape(logical_name);
        }
        let view = self.matrix(logical_name)?;
        Ok(match view {
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => (rows, cols),
        })
    }

    /// Read a single row `row` of any 2D matrix into `dst[0..cols]` (works for `.aegon`,
    /// `.gguf`, and both direct and transformed HF safetensors matrices).
    pub fn read_matrix_row_f32(
        &self,
        logical_name: &str,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        if let Self::HfSafetensors(h) = self {
            return h.read_matrix_row_f32(logical_name, row, dst);
        }
        let view = self.matrix(logical_name)?;
        dequantize_view_row(view, row, dst)
    }

    /// Convert a contiguous row slice `[row_start .. row_start + row_count)` of a 2D matrix into `Q4_G32` SoA.
    pub fn write_matrix_rows_as_q4_soa(
        &self,
        logical_name: &str,
        row_start: usize,
        row_count: usize,
        dst: &mut [u8],
    ) -> Result<(usize, usize), String> {
        let view = self.matrix(logical_name)?;
        let (total_rows, cols) = match view {
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => (rows, cols),
        };
        if row_start + row_count > total_rows {
            return Err(format!(
                "row slice {row_start}..{} out of bounds for '{logical_name}' ({total_rows})",
                row_start + row_count
            ));
        }
        let sc_off = q4_g32_scales_offset(row_count, cols);
        let expected = q4_g32_total_bytes(row_count, cols);
        if dst.len() < expected {
            return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
        }
        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
        let sc_all = &mut sc_rest[..row_count * s_stride];

        match view {
            TensorView::AegonQ4Soa { bytes, rows, .. } => {
                let src_sc_off = q4_g32_scales_offset(rows, cols);
                qs_all[..row_count * q_stride]
                    .copy_from_slice(&bytes[row_start * q_stride..(row_start + row_count) * q_stride]);
                sc_all.copy_from_slice(
                    &bytes[src_sc_off + row_start * s_stride..src_sc_off + (row_start + row_count) * s_stride],
                );
            }
            TensorView::AegonQ3Soa { .. }
            | TensorView::AegonQ2G32Soa { .. }
            | TensorView::AegonQ2G64Soa { .. } => {
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..row_count {
                    dequantize_view_row(view, row_start + r, &mut f32_row)?;
                    quantize_row_q4_g32(
                        &f32_row,
                        &mut qs_all[r * q_stride..(r + 1) * q_stride],
                        &mut sc_tmp,
                    );
                    let sd = &mut sc_all[r * s_stride..(r + 1) * s_stride];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        let b = h.to_le_bytes();
                        sd[g * 2] = b[0];
                        sd[g * 2 + 1] = b[1];
                    }
                }
            }
            TensorView::Gguf { ggml_type, bytes, .. } => {
                if ggml_type == GgmlType::Q4_0 {
                    let row_in = n_groups * 18;
                    for r in 0..row_count {
                        let src_row = &bytes[(row_start + r) * row_in..(row_start + r + 1) * row_in];
                        let q_dst = &mut qs_all[r * q_stride..(r + 1) * q_stride];
                        let s_dst = &mut sc_all[r * s_stride..(r + 1) * s_stride];
                        for g in 0..n_groups {
                            let blk = &src_row[g * 18..(g + 1) * 18];
                            s_dst[g * 2] = blk[0];
                            s_dst[g * 2 + 1] = blk[1];
                            q_dst[g * 16..(g + 1) * 16].copy_from_slice(&blk[2..18]);
                        }
                    }
                } else {
                    let row_in = ggml_type.row_bytes(cols)?;
                    let n_thr = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(row_count.max(1));
                    let per_thr = (row_count + n_thr - 1) / n_thr;
                    std::thread::scope(|s| {
                        let mut q_rem = &mut qs_all[..row_count * q_stride];
                        let mut s_rem = sc_all;
                        let mut r0 = 0usize;
                        while r0 < row_count {
                            let take = per_thr.min(row_count - r0);
                            let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                            let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                            let in_chunk =
                                &bytes[(row_start + r0) * row_in..(row_start + r0 + take) * row_in];
                            q_rem = qn;
                            s_rem = sn;
                            r0 += take;
                            s.spawn(move || {
                                let mut f32_row = vec![0.0f32; cols];
                                let mut sc_tmp = vec![0u16; n_groups];
                                for r in 0..take {
                                    dequantize_gguf_row(
                                        ggml_type,
                                        &in_chunk[r * row_in..(r + 1) * row_in],
                                        &mut f32_row,
                                    )
                                    .unwrap();
                                    quantize_row_q4_g32(
                                        &f32_row,
                                        &mut qc[r * q_stride..(r + 1) * q_stride],
                                        &mut sc_tmp,
                                    );
                                    let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                                    for (g, &h) in sc_tmp.iter().enumerate() {
                                        let b = h.to_le_bytes();
                                        sd[g * 2] = b[0];
                                        sd[g * 2 + 1] = b[1];
                                    }
                                }
                            });
                        }
                    });
                }
            }
            TensorView::AegonQ4RowPacked { bytes, .. } => {
                // Zero-math lossless row-packed Q4_G32 -> SoA Q4_G32 slice split!
                let row_stride = q4_row_stride_bytes(cols);
                for r in 0..row_count {
                    let src = &bytes[(row_start + r) * row_stride..(row_start + r + 1) * row_stride];
                    qs_all[r * q_stride..(r + 1) * q_stride].copy_from_slice(&src[..q_stride]);
                    sc_all[r * s_stride..(r + 1) * s_stride].copy_from_slice(&src[q_stride..q_stride + s_stride]);
                }
            }
        }
        Ok((row_count, cols))
    }
}

fn gemma4_config_from_gguf(g: &GgufFile) -> Result<Gemma4Config, String> {
    let arch = g.arch().unwrap_or("gemma4");
    if arch != "gemma4" {
        return Err(format!("expected gemma4 GGUF architecture, got '{arch}'"));
    }
    let get_u = |k: &str, def: usize| -> usize {
        g.meta(k).and_then(GgufValue::as_usize).unwrap_or(def)
    };
    let get_f = |k: &str, def: f32| -> f32 {
        g.meta(k).and_then(GgufValue::as_f32).unwrap_or(def)
    };

    let num_hidden_layers = get_u("gemma4.block_count", 42);
    let hidden_size = get_u("gemma4.embedding_length", 2560);
    let (intermediate_size, use_double_wide_mlp) = match g.meta("gemma4.feed_forward_length") {
        Some(GgufValue::Array { elem_type, count, offset }) if *count > 0 => {
            let raw = g.mmap.as_bytes();
            let read_at = |i: usize| -> usize {
                match *elem_type {
                    4 | 5 => u32::from_le_bytes(raw[*offset + i * 4..*offset + i * 4 + 4].try_into().unwrap()) as usize,
                    10 | 11 => u64::from_le_bytes(raw[*offset + i * 8..*offset + i * 8 + 8].try_into().unwrap()) as usize,
                    _ => 10240,
                }
            };
            let first = read_at(0);
            let last = read_at(*count - 1);
            (first, last == first * 2)
        }
        _ => (get_u("gemma4.feed_forward_length", 10240), false),
    };
    let num_attention_heads = get_u("gemma4.attention.head_count", 8);
    let num_key_value_heads = get_u("gemma4.attention.head_count_kv", 2);
    let global_head_dim = get_u("gemma4.attention.key_length", 512);
    let head_dim = get_u("gemma4.attention.key_length_swa", 256);
    let sliding_window = get_u("gemma4.attention.sliding_window", 512);
    let num_kv_shared_layers = get_u("gemma4.attention.shared_kv_layers", 18);
    let hidden_size_per_layer_input = get_u("gemma4.embedding_length_per_layer_input", 256);

    let (vocab_size, vocab_size_per_layer_input) = {
        let vs = g
            .tensor("token_embd.weight")
            .map(|(info, _)| info.dims[1] as usize)
            .unwrap_or(262144);
        let pvs = g
            .tensor("per_layer_token_embd.weight")
            .map(|(info, _)| info.dims[1] as usize)
            .unwrap_or(vs);
        (vs, pvs)
    };

    // Parse sliding_window_pattern bool array
    let layer_types = if let Some(GgufValue::Array { elem_type: 7, count, offset }) =
        g.meta("gemma4.attention.sliding_window_pattern")
    {
        let raw = &g.mmap.as_bytes()[*offset..*offset + *count];
        raw.iter()
            .map(|&b| if b != 0 { LayerType::Sliding } else { LayerType::Full })
            .collect()
    } else {
        (0..num_hidden_layers)
            .map(|i| if (i + 1) % 6 == 0 { LayerType::Full } else { LayerType::Sliding })
            .collect()
    };

    // Detect partial_rotary_factor_full from `rope_freqs.weight` if present (entries <= 1e10 are rotary)
    let partial_rotary_factor_full = if let Ok((info, bytes)) = g.tensor("rope_freqs.weight") {
        let half = info.dims[0] as usize;
        let rot_pairs = bytes
            .chunks_exact(4)
            .take(half)
            .filter(|c| {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                v.is_finite() && v < 1e10
            })
            .count();
        (rot_pairs as f32) / (half as f32)
    } else {
        0.25
    };

    let bos_token_id = get_u("tokenizer.ggml.bos_token_id", 2) as u32;
    let eos_primary = get_u("tokenizer.ggml.eos_token_id", 106) as u32;
    let mut eos_token_ids = vec![1, 106, 50];
    if !eos_token_ids.contains(&eos_primary) {
        eos_token_ids.push(eos_primary);
    }

    Ok(Gemma4Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        use_double_wide_mlp,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        global_head_dim,
        sliding_window,
        num_kv_shared_layers,
        hidden_size_per_layer_input,
        vocab_size_per_layer_input,
        rms_norm_eps: get_f("gemma4.attention.layer_norm_rms_epsilon", 1e-6),
        final_logit_softcapping: get_f("gemma4.final_logit_softcapping", 30.0),
        rope_theta_sliding: get_f("gemma4.rope.freq_base_swa", 10000.0),
        rope_theta_full: get_f("gemma4.rope.freq_base", 1_000_000.0),
        partial_rotary_factor_full,
        tie_word_embeddings: true,
        bos_token_id,
        eos_token_ids,
        layer_types,
    })
}

fn qwen35_config_from_gguf(g: &GgufFile) -> Result<Qwen35Config, String> {
    let get_u = |k: &str, def: usize| -> usize {
        g.meta(k).and_then(GgufValue::as_u64).map(|v| v as usize).unwrap_or(def)
    };
    let get_f = |k: &str, def: f32| -> f32 {
        g.meta(k).and_then(GgufValue::as_f32).unwrap_or(def)
    };

    let (emb_info, _) = g.tensor("token_embd.weight")?;
    let hidden_size = get_u("qwen35.embedding_length", emb_info.dims[0] as usize);
    let vocab_size = emb_info.dims[1] as usize;
    let num_hidden_layers = get_u("qwen35.block_count", 24);
    let intermediate_size = get_u("qwen35.feed_forward_length", 6144);
    let full_attention_interval = get_u("qwen35.full_attention_interval", 4);
    let num_attention_heads = get_u("qwen35.attention.head_count", 8);
    let num_key_value_heads = get_u("qwen35.attention.head_count_kv", 2);
    let head_dim = get_u("qwen35.attention.key_length", 256);
    let rotary_dim = get_u("qwen35.rope.dimension_count", 64);
    let mrope_sections = g
        .meta_u64_array("qwen35.rope.dimension_sections")
        .filter(|a| a.len() >= 3 && a[0] + a[1] + a[2] > 0)
        .map(|a| [a[0] as usize, a[1] as usize, a[2] as usize])
        .unwrap_or_else(|| Qwen35Config::default_mrope_sections(rotary_dim));
    let rope_theta = get_f("qwen35.rope.freq_base", 10_000_000.0);
    let rms_norm_eps = get_f("qwen35.attention.layer_norm_rms_epsilon", 1e-6);

    let ssm_conv_kernel = get_u("qwen35.ssm.conv_kernel", 4);
    let ssm_state_size = get_u("qwen35.ssm.state_size", 128);
    let ssm_num_k_heads = get_u("qwen35.ssm.group_count", 16);
    let ssm_num_v_heads = get_u("qwen35.ssm.time_step_rank", 16);
    let ssm_inner_size = get_u("qwen35.ssm.inner_size", 2048);

    let tie_word_embeddings = !g.has_tensor("output.weight");
    let eos_primary = get_u("tokenizer.ggml.eos_token_id", 248046) as u32;
    let mut eos_token_ids = vec![eos_primary];
    if let Some(tokens) = g.meta_string_array("tokenizer.ggml.tokens") {
        for sp in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokens.iter().position(|t| t == sp) {
                let id = id as u32;
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
    }

    Ok(Qwen35Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        full_attention_interval,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        mrope_sections,
        rope_theta,
        rms_norm_eps,
        ssm_conv_kernel,
        ssm_state_size,
        ssm_num_k_heads,
        ssm_num_v_heads,
        ssm_inner_size,
        tie_word_embeddings,
        eos_token_ids,
        qk_norm: true,
        gated_attention: true,
        attention_scale: Qwen35Config::default_attention_scale(head_dim),
        moe: None,
        conv_mix: None,
    })
}

fn qwen4_moe_config_from_gguf(g: &GgufFile) -> Result<Qwen4MoeConfig, String> {
    let get_u = |k: &str, def: usize| -> usize {
        g.meta(k).and_then(GgufValue::as_u64).map(|v| v as usize).unwrap_or(def)
    };
    let get_f = |k: &str, def: f32| -> f32 {
        g.meta(k).and_then(GgufValue::as_f32).unwrap_or(def)
    };

    let (emb_info, _) = g.tensor("token_embd.weight")?;
    let hidden_size = get_u("qwen4exp.embedding_length", emb_info.dims[0] as usize);
    let vocab_size = emb_info.dims[1] as usize;
    let num_hidden_layers = get_u("qwen4exp.block_count", 40);
    let hc_count = get_u("qwen4exp.hyper_connection.count", 4);
    let hc_lowrank = get_u("qwen4exp.hyper_connection.low_rank", 256);

    let num_attention_heads = get_u("qwen4exp.attention.head_count", 16);
    let num_key_value_heads = get_u("qwen4exp.attention.head_count_kv", 2);
    let head_dim = get_u("qwen4exp.attention.key_length", 256);
    let rotary_dim = get_u("qwen4exp.rope.dimension_count", 64);
    let rope_theta = get_f("qwen4exp.rope.freq_base", 10_000_000.0);
    let rms_norm_eps = get_f("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);

    let recurrent_layers = g
        .meta_bool_array("qwen4exp.attention.recurrent_layers")
        .unwrap_or_else(|| {
            let interval = get_u("qwen4exp.full_attention_interval", 4);
            (0..num_hidden_layers).map(|i| (i + 1) % interval != 0).collect()
        });
    let indexer_n_heads = get_u("qwen4exp.attention.indexer.head_count", 4);
    let indexer_head_dim = get_u("qwen4exp.attention.indexer.key_length", 128);
    let indexer_budget = get_u("qwen4exp.attention.indexer.top_k", 2048);
    let indexer_compress_ratio = g
        .meta_u64_array("qwen4exp.attention.compress_ratios")
        .and_then(|v| v.into_iter().find(|&r| r > 0).map(|r| r as usize))
        .unwrap_or(4);

    let ssm_conv_kernel = get_u("qwen4exp.ssm.conv_kernel", 4);
    let ssm_state_size = get_u("qwen4exp.ssm.state_size", 128);
    let ssm_num_k_heads = get_u("qwen4exp.ssm.group_count", 16);
    let ssm_num_v_heads = get_u("qwen4exp.ssm.time_step_rank", 32);
    let ssm_inner_size = get_u("qwen4exp.ssm.inner_size", 4096);

    let num_experts = get_u("qwen4exp.expert_count", 256);
    let num_experts_per_tok = get_u("qwen4exp.expert_used_count", 8);
    let moe_intermediate_size = get_u("qwen4exp.expert_feed_forward_length", 512);
    let shared_expert_intermediate_size = get_u("qwen4exp.expert_shared_feed_forward_length", 512);

    let ple_layers: Vec<usize> = g
        .meta_u64_array("qwen4exp.ple.layers")
        .unwrap_or_default()
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let ple_ngram_size = get_u("qwen4exp.ple.ngram_size", 3);
    let ple_heads_per_ngram = get_u("qwen4exp.ple.heads_per_ngram", 8);
    let ple_head_dim = get_u("qwen4exp.embedding_length_per_layer_input", 128);
    let ple_conv_kernel = get_u("qwen4exp.ple.conv_kernel", 4);
    let ple_eos_token_id = get_u("qwen4exp.ple.eos_token_id", 248044) as u32;
    let ple_layer_multipliers = g.meta_u64_array("qwen4exp.ple.layer_multipliers").unwrap_or_default();
    let ple_head_offsets = g.meta_u64_array("qwen4exp.ple.head_offsets").unwrap_or_default();
    let ple_head_vocab_sizes = g.meta_u64_array("qwen4exp.ple.head_vocab_sizes").unwrap_or_default();

    let tie_word_embeddings = !g.has_tensor("output.weight");
    let eos_primary = get_u("tokenizer.ggml.eos_token_id", 248046) as u32;
    let mut eos_token_ids = vec![eos_primary];
    if let Some(tokens) = g.meta_string_array("tokenizer.ggml.tokens") {
        for sp in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokens.iter().position(|t| t == sp) {
                let id = id as u32;
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
    }

    Ok(Qwen4MoeConfig {
        vocab_size,
        hidden_size,
        num_hidden_layers,
        hc_count,
        hc_lowrank,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        rope_theta,
        rms_norm_eps,
        recurrent_layers,
        indexer_n_heads,
        indexer_head_dim,
        indexer_budget,
        indexer_compress_ratio,
        ssm_conv_kernel,
        ssm_state_size,
        ssm_num_k_heads,
        ssm_num_v_heads,
        ssm_inner_size,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        ple_layers,
        ple_ngram_size,
        ple_heads_per_ngram,
        ple_head_dim,
        ple_conv_kernel,
        ple_eos_token_id,
        ple_layer_multipliers,
        ple_head_offsets,
        ple_head_vocab_sizes,
        tie_word_embeddings,
        eos_token_ids,
    })
}

// ---------------------------------------------------------------------------
// HuggingFace sharded BF16/F16/F32 safetensors source for Qwen3.5 & Qwen4MoE
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn madvise_dontneed_interior(ptr: *const u8, len: usize) -> bool {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_DONTNEED: i32 = 4;
    if ptr.is_null() || len == 0 {
        return false;
    }
    let ps = unsafe { getpagesize() };
    let page_size = if ps > 0 && (ps as usize).is_power_of_two() {
        ps as usize
    } else {
        4096usize
    };
    let Some((start, end)) = interior_page_range(ptr as usize, len, page_size) else {
        return false;
    };
    unsafe { madvise(start as *mut std::ffi::c_void, end - start, MADV_DONTNEED) == 0 }
}

#[cfg(not(target_os = "linux"))]
fn madvise_dontneed_interior(_ptr: *const u8, _len: usize) -> bool {
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StDType {
    BF16,
    F16,
    F32,
    I64,
}

impl StDType {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            "I64" => Ok(Self::I64),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }

    #[inline]
    fn elem_bytes(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }

    #[inline]
    fn to_ggml_type(self) -> Result<GgmlType, String> {
        match self {
            Self::BF16 => Ok(GgmlType::BF16),
            Self::F16 => Ok(GgmlType::F16),
            Self::F32 => Ok(GgmlType::F32),
            Self::I64 => Err("I64 safetensors tensor is not a floating-point weight".into()),
        }
    }

    fn decode_slice_to_f32(self, raw: &[u8], dst: &mut [f32]) -> Result<(), String> {
        let need = dst.len().saturating_mul(self.elem_bytes());
        if raw.len() < need {
            return Err(format!(
                "safetensors slice too short: {} < {need} for {:?} ({} elems)",
                raw.len(),
                self,
                dst.len()
            ));
        }
        match self {
            Self::BF16 => {
                for (i, ch) in raw[..need].chunks_exact(2).enumerate() {
                    dst[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            Self::F16 => {
                for (i, ch) in raw[..need].chunks_exact(2).enumerate() {
                    dst[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            Self::F32 => {
                for (i, ch) in raw[..need].chunks_exact(4).enumerate() {
                    dst[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
            Self::I64 => {
                return Err("cannot decode I64 tensor as f32".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct StShardTensor {
    shard_idx: usize,
    dtype: StDType,
    shape: Vec<usize>,
    data_offset: usize,
    data_len: usize,
}

#[derive(Debug, Clone)]
struct ConcatPart {
    src: StShardTensor,
    row_offset_in_out: usize,
    rows: usize,
    unpermuted_prefix_rows: usize,
    block_rows: usize,
    perm: Option<Vec<usize>>,
}

#[derive(Debug, Clone)]
enum LogicalHfTensor {
    Direct {
        src: StShardTensor,
        rows: usize,
        cols: usize,
    },
    DirectRowSlice {
        src: StShardTensor,
        row_offset: usize,
        rows: usize,
        cols: usize,
    },
    Norm1D {
        src: StShardTensor,
        add_one: bool,
    },
    SsmA {
        src: StShardTensor,
        v_perm: Option<Vec<usize>>,
    },
    SsmDtBias {
        src: StShardTensor,
        v_perm: Option<Vec<usize>>,
    },
    SsmConv1D {
        src: StShardTensor,
        qk_rows: usize,
        v_head_dim: usize,
        v_perm: Option<Vec<usize>>,
    },
    PleConv1D {
        src: StShardTensor,
    },
    Concat2D {
        parts: Vec<ConcatPart>,
        rows: usize,
        cols: usize,
    },
    ColPermuted2D {
        src: StShardTensor,
        head_dim: usize,
        perm: Vec<usize>,
        rows: usize,
        cols: usize,
    },
    Expert3D {
        src: StShardTensor,
        num_experts: usize,
        expert_row_stride: usize,
        row_offset_in_expert: usize,
        rows: usize,
        cols: usize,
    },
}

/// Counts of intentionally skipped safetensors tensors when loading an HF directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HfSkippedSummary {
    pub vision_tensors: usize,
    pub mtp_tensors: usize,
    pub indexer_tensors: usize,
    pub ple_meta_tensors: usize,
}

enum HfArchConfig {
    Qwen35(Qwen35Config),
    Qwen4Moe(Qwen4MoeConfig),
}

/// Streaming zero-copy mmap source over a HuggingFace safetensors directory for Qwen3.5 and
/// Qwen4MoE, exposing the exact canonical GGUF/Aegon tensor names, shapes, and transforms.
pub struct HfSafetensorsSource {
    shards: Vec<MmapFile>,
    arch_cfg: HfArchConfig,
    tokenizer_bytes: Vec<u8>,
    logical: HashMap<String, LogicalHfTensor>,
    skipped: HfSkippedSummary,
    total_st_tensors: usize,
}

/// GGUF/llama.cpp V-head permutation for Gated DeltaNet when `n_v > n_k`:
/// HF groups V-heads by K-head `(k, sub) -> k * ratio + sub`, whereas GGUF interleaves them
/// `(sub, k) -> sub * n_k + k` so `gguf_v % n_k == k`.
/// Returns `perm` such that `gguf[i] = hf[perm[i]]`, or `None` when `n_v == n_k`.
fn ssm_v_head_perm(n_k: usize, n_v: usize) -> Result<Option<Vec<usize>>, String> {
    if n_k == 0 || n_v == 0 || n_v % n_k != 0 {
        return Err(format!("invalid SSM head counts n_k={n_k}, n_v={n_v}"));
    }
    if n_v == n_k {
        return Ok(None);
    }
    let ratio = n_v / n_k;
    let mut perm = Vec::with_capacity(n_v);
    for sub in 0..ratio {
        for k in 0..n_k {
            perm.push(k * ratio + sub);
        }
    }
    Ok(Some(perm))
}

fn parse_mmap_safetensors_header(
    mmap: &MmapFile,
    shard_idx: usize,
    label: &str,
) -> Result<HashMap<String, StShardTensor>, String> {
    let bytes = mmap.as_bytes();
    if bytes.len() < 8 {
        return Err(format!("safetensors shard {label} truncated (< 8 bytes)"));
    }
    let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_base = 8usize
        .checked_add(hdr_len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| format!("safetensors shard {label} header_len {hdr_len} out of bounds"))?;
    let root = parse_json(&bytes[8..data_base])?;
    let obj = root
        .as_obj()
        .ok_or_else(|| format!("safetensors shard {label} header is not a JSON object"))?;

    let mut map = HashMap::with_capacity(obj.len());
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = val
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("safetensors {label}: missing dtype for '{name}'"))?;
        let dtype = StDType::parse(dtype_str)?;
        let shape_arr = val
            .get("shape")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| format!("safetensors {label}: missing shape for '{name}'"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(
                d.as_usize()
                    .ok_or_else(|| format!("safetensors {label}: bad shape dim for '{name}'"))?,
            );
        }
        let offs = val
            .get("data_offsets")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| format!("safetensors {label}: missing data_offsets for '{name}'"))?;
        if offs.len() < 2 {
            return Err(format!("safetensors {label}: bad data_offsets for '{name}'"));
        }
        let s = offs[0]
            .as_usize()
            .ok_or_else(|| format!("safetensors {label}: bad offset[0] for '{name}'"))?;
        let e = offs[1]
            .as_usize()
            .ok_or_else(|| format!("safetensors {label}: bad offset[1] for '{name}'"))?;
        if e < s {
            return Err(format!(
                "safetensors {label}: data_offsets[{s}, {e}] inverted for '{name}'"
            ));
        }
        let data_offset = data_base
            .checked_add(s)
            .ok_or_else(|| format!("safetensors {label}: offset overflow for '{name}'"))?;
        let data_len = e - s;
        let data_end = data_offset
            .checked_add(data_len)
            .ok_or_else(|| format!("safetensors {label}: end overflow for '{name}'"))?;
        if data_end > bytes.len() {
            return Err(format!(
                "safetensors {label}: tensor '{name}' range {data_offset}..{data_end} exceeds shard size {}",
                bytes.len()
            ));
        }
        let expected_elems: usize = shape.iter().copied().try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| format!("safetensors {label}: shape overflow for '{name}'"))?;
        let expected_bytes = expected_elems
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| format!("safetensors {label}: byte size overflow for '{name}'"))?;
        if data_len != expected_bytes {
            return Err(format!(
                "safetensors {label}: tensor '{name}' byte length {data_len} != shape {:?} * {}",
                shape,
                dtype.elem_bytes()
            ));
        }
        map.insert(
            name.clone(),
            StShardTensor {
                shard_idx,
                dtype,
                shape,
                data_offset,
                data_len,
            },
        );
    }
    Ok(map)
}

fn open_hf_mmap_shards(
    model_dir: &Path,
) -> Result<(Vec<MmapFile>, HashMap<String, StShardTensor>), String> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let idx_bytes = std::fs::read(&index_path)
            .map_err(|e| format!("read {}: {e}", index_path.display()))?;
        let idx_root = parse_json(&idx_bytes)?;
        let weight_map = idx_root
            .get("weight_map")
            .and_then(JsonValue::as_obj)
            .ok_or_else(|| "model.safetensors.index.json missing weight_map".to_string())?;
        let mut shard_names: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();
        if shard_names.is_empty() {
            return Err("model.safetensors.index.json weight_map is empty".into());
        }

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut shard_idx_by_name: HashMap<String, usize> =
            HashMap::with_capacity(shard_names.len());
        let mut shard_maps: Vec<HashMap<String, StShardTensor>> =
            Vec::with_capacity(shard_names.len());
        for (sidx, fname) in shard_names.iter().enumerate() {
            let spath = model_dir.join(fname);
            let mmap = MmapFile::open(&spath)?;
            let smap = parse_mmap_safetensors_header(&mmap, sidx, fname)?;
            shard_idx_by_name.insert(fname.clone(), sidx);
            shards.push(mmap);
            shard_maps.push(smap);
        }

        let mut all = HashMap::with_capacity(weight_map.len());
        for (tname, fval) in weight_map {
            let fname = fval
                .as_str()
                .ok_or_else(|| format!("non-string shard name for '{tname}'"))?;
            let sidx = shard_idx_by_name[fname];
            let info = shard_maps[sidx].remove(tname).ok_or_else(|| {
                format!(
                    "tensor '{tname}' listed in index under '{fname}' not found in shard header"
                )
            })?;
            all.insert(tname.clone(), info);
        }
        // Include any tensors present in shards but missing from index so accounting catches them.
        for smap in shard_maps {
            for (k, v) in smap {
                all.entry(k).or_insert(v);
            }
        }
        return Ok((shards, all));
    }

    let candidates = [
        "model.safetensors",
        "model-00000-of-00001.safetensors",
        "model.safetensors-00001-of-00001.safetensors",
    ];
    for c in candidates {
        let p = model_dir.join(c);
        if p.exists() {
            let mmap = MmapFile::open(&p)?;
            let all = parse_mmap_safetensors_header(&mmap, 0, c)?;
            return Ok((vec![mmap], all));
        }
    }
    Err(format!(
        "no model.safetensors.index.json or single safetensors file found in {}",
        model_dir.display()
    ))
}

fn read_st_i64_vec(shards: &[MmapFile], info: &StShardTensor, name: &str) -> Result<Vec<u64>, String> {
    if info.dtype != StDType::I64 {
        return Err(format!(
            "expected I64 dtype for '{name}', got {:?}",
            info.dtype
        ));
    }
    let bytes = &shards[info.shard_idx].as_bytes()[info.data_offset..info.data_offset + info.data_len];
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for ch in bytes.chunks_exact(8) {
        let v = i64::from_le_bytes(ch.try_into().unwrap());
        if v < 0 {
            return Err(format!("negative value {v} in I64 metadata tensor '{name}'"));
        }
        out.push(v as u64);
    }
    Ok(out)
}

impl HfSafetensorsSource {
    /// Detect whether `config.json` in `model_dir` is a Qwen3.5 or Qwen4MoE HF checkpoint.
    pub fn detect_qwen_hf_arch(cfg_root: &JsonValue) -> Option<ModelArch> {
        let mt = cfg_root.get("model_type").and_then(JsonValue::as_str);
        let tmt = cfg_root
            .get("text_config")
            .and_then(|tc| tc.get("model_type"))
            .and_then(JsonValue::as_str);
        match mt.or(tmt) {
            Some("qwen3_5" | "qwen3_5_text") => Some(ModelArch::Qwen35),
            Some("qwen4_moe" | "qwen4_moe_text") => Some(ModelArch::Qwen4Moe),
            _ => match tmt {
                Some("qwen3_5_text") => Some(ModelArch::Qwen35),
                Some("qwen4_moe_text") => Some(ModelArch::Qwen4Moe),
                _ => None,
            },
        }
    }

    /// Open a HuggingFace Qwen3.5 or Qwen4MoE BF16/F16/F32 safetensors directory zero-copy via mmap.
    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
        let cfg_root = parse_json(&cfg_bytes)?;
        let arch = Self::detect_qwen_hf_arch(&cfg_root).ok_or_else(|| {
            format!(
                "unsupported HF safetensors model_type {:?} in {}",
                cfg_root.get("model_type").and_then(JsonValue::as_str),
                cfg_path.display()
            )
        })?;

        let gen_cfg: Option<JsonValue> = {
            let p = model_dir.join("generation_config.json");
            if p.exists() {
                let bytes = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                Some(parse_json(&bytes)?)
            } else {
                None
            }
        };

        let tc = cfg_root.get("text_config").unwrap_or(&cfg_root);
        let pad_vocab_size = tc
            .get("vocab_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        let tokenizer = AegonTokenizer::from_hf_qwen_dir(model_dir, pad_vocab_size)?;
        let tok_eos_id = Some(tokenizer.eos_id);
        let tokenizer_bytes = tokenizer.to_bytes();

        let (shards, st_tensors) = open_hf_mmap_shards(model_dir)?;
        let total_st_tensors = st_tensors.len();
        let lm_pfx = if st_tensors.contains_key("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        let mut consumed: HashSet<String> = HashSet::with_capacity(st_tensors.len());
        let mut logical: HashMap<String, LogicalHfTensor> = HashMap::new();
        let mut skipped = HfSkippedSummary::default();

        let take_st = |name: &str,
                       st_map: &HashMap<String, StShardTensor>,
                       consumed: &mut HashSet<String>|
         -> Result<StShardTensor, String> {
            let info = st_map
                .get(name)
                .ok_or_else(|| format!("missing safetensors tensor '{name}'"))?
                .clone();
            consumed.insert(name.to_string());
            Ok(info)
        };

        let check_shape = |name: &str, info: &StShardTensor, expected: &[usize]| -> Result<(), String> {
            if info.shape != expected {
                return Err(format!(
                    "tensor '{name}' shape {:?} != expected {expected:?}",
                    info.shape
                ));
            }
            Ok(())
        };

        let check_float = |name: &str, info: &StShardTensor| -> Result<(), String> {
            info.dtype
                .to_ggml_type()
                .map(|_| ())
                .map_err(|e| format!("tensor '{name}': {e}"))
        };

        let arch_cfg = match arch {
            ModelArch::Qwen35 => {
                let cfg = Qwen35Config::from_hf_config(
                    &cfg_root,
                    gen_cfg.as_ref(),
                    tok_eos_id,
                    &|tok| tokenizer.token_to_id.get(tok).copied(),
                )?;
                let hs = cfg.hidden_size;
                let inter = cfg.intermediate_size;
                let qkv_dim = cfg.ssm_qkv_dim();
                let qk_rows = 2 * cfg.ssm_num_k_heads * cfg.ssm_state_size;
                let v_head_dim = cfg.ssm_v_head_dim();
                let v_perm = ssm_v_head_perm(cfg.ssm_num_k_heads, cfg.ssm_num_v_heads)?;

                // Embeddings & output norm
                let emb_name = format!("{lm_pfx}.embed_tokens.weight");
                let emb = take_st(&emb_name, &st_tensors, &mut consumed)?;
                check_float(&emb_name, &emb)?;
                check_shape(&emb_name, &emb, &[cfg.vocab_size, hs])?;
                logical.insert(
                    "token_embd.weight".into(),
                    LogicalHfTensor::Direct {
                        src: emb,
                        rows: cfg.vocab_size,
                        cols: hs,
                    },
                );

                if !cfg.tie_word_embeddings {
                    let lm_name = "lm_head.weight";
                    let lm = take_st(lm_name, &st_tensors, &mut consumed)?;
                    check_float(lm_name, &lm)?;
                    check_shape(lm_name, &lm, &[cfg.vocab_size, hs])?;
                    logical.insert(
                        "output.weight".into(),
                        LogicalHfTensor::Direct {
                            src: lm,
                            rows: cfg.vocab_size,
                            cols: hs,
                        },
                    );
                }

                let norm_name = format!("{lm_pfx}.norm.weight");
                let norm = take_st(&norm_name, &st_tensors, &mut consumed)?;
                check_float(&norm_name, &norm)?;
                check_shape(&norm_name, &norm, &[hs])?;
                logical.insert(
                    "output_norm.weight".into(),
                    LogicalHfTensor::Norm1D {
                        src: norm,
                        add_one: true,
                    },
                );

                for l in 0..cfg.num_hidden_layers {
                    let lp = format!("{lm_pfx}.layers.{l}");
                    let bp = format!("blk.{l}");

                    let in_n = format!("{lp}.input_layernorm.weight");
                    let info = take_st(&in_n, &st_tensors, &mut consumed)?;
                    check_float(&in_n, &info)?;
                    check_shape(&in_n, &info, &[hs])?;
                    logical.insert(
                        format!("{bp}.attn_norm.weight"),
                        LogicalHfTensor::Norm1D {
                            src: info,
                            add_one: true,
                        },
                    );

                    let post_n = format!("{lp}.post_attention_layernorm.weight");
                    let info = take_st(&post_n, &st_tensors, &mut consumed)?;
                    check_float(&post_n, &info)?;
                    check_shape(&post_n, &info, &[hs])?;
                    logical.insert(
                        format!("{bp}.post_attention_norm.weight"),
                        LogicalHfTensor::Norm1D {
                            src: info,
                            add_one: true,
                        },
                    );

                    if cfg.is_full_attention(l) {
                        let q_rows = cfg.attn_q_rows();
                        let kv_rows = cfg.num_key_value_heads * cfg.head_dim;
                        let o_cols = cfg.num_attention_heads * cfg.head_dim;
                        for (src_s, dst_s, er, ec) in [
                            ("self_attn.q_proj.weight", "attn_q.weight", q_rows, hs),
                            ("self_attn.k_proj.weight", "attn_k.weight", kv_rows, hs),
                            ("self_attn.v_proj.weight", "attn_v.weight", kv_rows, hs),
                            ("self_attn.o_proj.weight", "attn_output.weight", hs, o_cols),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[er, ec])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Direct {
                                    src: info,
                                    rows: er,
                                    cols: ec,
                                },
                            );
                        }
                        for (src_s, dst_s) in [
                            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
                            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[cfg.head_dim])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Norm1D {
                                    src: info,
                                    add_one: true,
                                },
                            );
                        }
                    } else {
                        // Gated DeltaNet
                        let qkv_n = format!("{lp}.linear_attn.in_proj_qkv.weight");
                        let qkv = take_st(&qkv_n, &st_tensors, &mut consumed)?;
                        check_float(&qkv_n, &qkv)?;
                        check_shape(&qkv_n, &qkv, &[qkv_dim, hs])?;
                        logical.insert(
                            format!("{bp}.attn_qkv.weight"),
                            if let Some(ref p) = v_perm {
                                LogicalHfTensor::Concat2D {
                                    parts: vec![ConcatPart {
                                        src: qkv,
                                        row_offset_in_out: 0,
                                        rows: qkv_dim,
                                        unpermuted_prefix_rows: qk_rows,
                                        block_rows: v_head_dim,
                                        perm: Some(p.clone()),
                                    }],
                                    rows: qkv_dim,
                                    cols: hs,
                                }
                            } else {
                                LogicalHfTensor::Direct {
                                    src: qkv,
                                    rows: qkv_dim,
                                    cols: hs,
                                }
                            },
                        );

                        let z_n = format!("{lp}.linear_attn.in_proj_z.weight");
                        let z = take_st(&z_n, &st_tensors, &mut consumed)?;
                        check_float(&z_n, &z)?;
                        check_shape(&z_n, &z, &[cfg.ssm_inner_size, hs])?;
                        logical.insert(
                            format!("{bp}.attn_gate.weight"),
                            if let Some(ref p) = v_perm {
                                LogicalHfTensor::Concat2D {
                                    parts: vec![ConcatPart {
                                        src: z,
                                        row_offset_in_out: 0,
                                        rows: cfg.ssm_inner_size,
                                        unpermuted_prefix_rows: 0,
                                        block_rows: v_head_dim,
                                        perm: Some(p.clone()),
                                    }],
                                    rows: cfg.ssm_inner_size,
                                    cols: hs,
                                }
                            } else {
                                LogicalHfTensor::Direct {
                                    src: z,
                                    rows: cfg.ssm_inner_size,
                                    cols: hs,
                                }
                            },
                        );

                        let out_n = format!("{lp}.linear_attn.out_proj.weight");
                        let out_w = take_st(&out_n, &st_tensors, &mut consumed)?;
                        check_float(&out_n, &out_w)?;
                        check_shape(&out_n, &out_w, &[hs, cfg.ssm_inner_size])?;
                        logical.insert(
                            format!("{bp}.ssm_out.weight"),
                            if let Some(ref p) = v_perm {
                                LogicalHfTensor::ColPermuted2D {
                                    src: out_w,
                                    head_dim: v_head_dim,
                                    perm: p.clone(),
                                    rows: hs,
                                    cols: cfg.ssm_inner_size,
                                }
                            } else {
                                LogicalHfTensor::Direct {
                                    src: out_w,
                                    rows: hs,
                                    cols: cfg.ssm_inner_size,
                                }
                            },
                        );

                        for (src_s, dst_s) in [
                            ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
                            ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[cfg.ssm_num_v_heads, hs])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                if let Some(ref p) = v_perm {
                                    LogicalHfTensor::Concat2D {
                                        parts: vec![ConcatPart {
                                            src: info,
                                            row_offset_in_out: 0,
                                            rows: cfg.ssm_num_v_heads,
                                            unpermuted_prefix_rows: 0,
                                            block_rows: 1,
                                            perm: Some(p.clone()),
                                        }],
                                        rows: cfg.ssm_num_v_heads,
                                        cols: hs,
                                    }
                                } else {
                                    LogicalHfTensor::Direct {
                                        src: info,
                                        rows: cfg.ssm_num_v_heads,
                                        cols: hs,
                                    }
                                },
                            );
                        }

                        let conv_n = format!("{lp}.linear_attn.conv1d.weight");
                        let conv = take_st(&conv_n, &st_tensors, &mut consumed)?;
                        check_float(&conv_n, &conv)?;
                        if conv.shape != [qkv_dim, 1, cfg.ssm_conv_kernel]
                            && conv.shape != [qkv_dim, cfg.ssm_conv_kernel]
                        {
                            return Err(format!(
                                "tensor '{conv_n}' shape {:?} != [{qkv_dim}, 1, {}]",
                                conv.shape, cfg.ssm_conv_kernel
                            ));
                        }
                        logical.insert(
                            format!("{bp}.ssm_conv1d.weight"),
                            LogicalHfTensor::SsmConv1D {
                                src: conv,
                                qk_rows,
                                v_head_dim,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let a_n = format!("{lp}.linear_attn.A_log");
                        let a_info = take_st(&a_n, &st_tensors, &mut consumed)?;
                        check_float(&a_n, &a_info)?;
                        check_shape(&a_n, &a_info, &[cfg.ssm_num_v_heads])?;
                        logical.insert(
                            format!("{bp}.ssm_a"),
                            LogicalHfTensor::SsmA {
                                src: a_info,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let dt_n = format!("{lp}.linear_attn.dt_bias");
                        let dt_info = take_st(&dt_n, &st_tensors, &mut consumed)?;
                        check_float(&dt_n, &dt_info)?;
                        check_shape(&dt_n, &dt_info, &[cfg.ssm_num_v_heads])?;
                        logical.insert(
                            format!("{bp}.ssm_dt.bias"),
                            LogicalHfTensor::SsmDtBias {
                                src: dt_info,
                                v_perm: v_perm.clone(),
                            },
                        );

                        // NOTE: ssm_norm is NOT zero-centered (no +1.0 offset)!
                        let sn_n = format!("{lp}.linear_attn.norm.weight");
                        let sn_info = take_st(&sn_n, &st_tensors, &mut consumed)?;
                        check_float(&sn_n, &sn_info)?;
                        check_shape(&sn_n, &sn_info, &[v_head_dim])?;
                        logical.insert(
                            format!("{bp}.ssm_norm.weight"),
                            LogicalHfTensor::Norm1D {
                                src: sn_info,
                                add_one: false,
                            },
                        );
                    }

                    // Dense SwiGLU MLP
                    for (src_s, dst_s, er, ec) in [
                        ("mlp.gate_proj.weight", "ffn_gate.weight", inter, hs),
                        ("mlp.up_proj.weight", "ffn_up.weight", inter, hs),
                        ("mlp.down_proj.weight", "ffn_down.weight", hs, inter),
                    ] {
                        let sn = format!("{lp}.{src_s}");
                        let info = take_st(&sn, &st_tensors, &mut consumed)?;
                        check_float(&sn, &info)?;
                        check_shape(&sn, &info, &[er, ec])?;
                        logical.insert(
                            format!("{bp}.{dst_s}"),
                            LogicalHfTensor::Direct {
                                src: info,
                                rows: er,
                                cols: ec,
                            },
                        );
                    }
                }

                HfArchConfig::Qwen35(cfg)
            }
            ModelArch::Qwen4Moe => {
                // Pre-extract PLE I64 metadata tensors if ple_layer_ids is non-empty.
                let mut ple_layer_multipliers = Vec::new();
                let mut ple_head_offsets = Vec::new();
                let mut ple_head_vocab_sizes = Vec::new();
                let ple_ids_0based: Vec<usize> = tc
                    .get("ple_layer_ids")
                    .and_then(JsonValue::as_arr)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(JsonValue::as_usize)
                            .filter(|&id| id > 0)
                            .map(|id| id - 1)
                            .collect()
                    })
                    .unwrap_or_default();
                if let Some(&ple_l) = ple_ids_0based.first() {
                    let pfx = format!("{lm_pfx}.layers.{ple_l}.ple.ple_embedding");
                    let lm_n = format!("{pfx}.layer_multipliers");
                    let ho_n = format!("{pfx}.ngram_heads_offsets");
                    let hv_n = format!("{pfx}.ngram_heads_vocab_sizes");
                    let lm_i = take_st(&lm_n, &st_tensors, &mut consumed)?;
                    let ho_i = take_st(&ho_n, &st_tensors, &mut consumed)?;
                    let hv_i = take_st(&hv_n, &st_tensors, &mut consumed)?;
                    ple_layer_multipliers = read_st_i64_vec(&shards, &lm_i, &lm_n)?;
                    ple_head_offsets = read_st_i64_vec(&shards, &ho_i, &ho_n)?;
                    ple_head_vocab_sizes = read_st_i64_vec(&shards, &hv_i, &hv_n)?;
                    skipped.ple_meta_tensors += 3;
                }

                let cfg = Qwen4MoeConfig::from_hf_config(
                    &cfg_root,
                    gen_cfg.as_ref(),
                    tok_eos_id,
                    &|tok| tokenizer.token_to_id.get(tok).copied(),
                    ple_layer_multipliers,
                    ple_head_offsets,
                    ple_head_vocab_sizes,
                )?;
                let hs = cfg.hidden_size;
                let hc_hs = cfg.hc_hidden_size();
                let hc_lr = cfg.hc_lowrank;
                let hc_cnt = cfg.hc_count;
                let qkv_dim = cfg.ssm_qkv_dim();
                let qk_rows = 2 * cfg.ssm_num_k_heads * cfg.ssm_state_size;
                let v_head_dim = cfg.ssm_v_head_dim();
                let v_perm = ssm_v_head_perm(cfg.ssm_num_k_heads, cfg.ssm_num_v_heads)?;
                let moe_inter = cfg.moe_intermediate_size;
                let sh_inter = cfg.shared_expert_intermediate_size;

                // Embeddings, lm_head, and output hyper-connection mixer
                let emb_name = format!("{lm_pfx}.embed_tokens.weight");
                let emb = take_st(&emb_name, &st_tensors, &mut consumed)?;
                check_float(&emb_name, &emb)?;
                check_shape(&emb_name, &emb, &[cfg.vocab_size, hs])?;
                logical.insert(
                    "token_embd.weight".into(),
                    LogicalHfTensor::Direct {
                        src: emb,
                        rows: cfg.vocab_size,
                        cols: hs,
                    },
                );

                if !cfg.tie_word_embeddings {
                    let lm_name = "lm_head.weight";
                    let lm = take_st(lm_name, &st_tensors, &mut consumed)?;
                    check_float(lm_name, &lm)?;
                    check_shape(lm_name, &lm, &[cfg.vocab_size, hs])?;
                    logical.insert(
                        "output.weight".into(),
                        LogicalHfTensor::Direct {
                            src: lm,
                            rows: cfg.vocab_size,
                            cols: hs,
                        },
                    );
                }

                let ohc_norm_n = format!("{lm_pfx}.hyper_connection_mixer.hc_norm.weight");
                let ohc_norm = take_st(&ohc_norm_n, &st_tensors, &mut consumed)?;
                check_float(&ohc_norm_n, &ohc_norm)?;
                check_shape(&ohc_norm_n, &ohc_norm, &[hc_hs])?;
                logical.insert(
                    "output_hc_norm.weight".into(),
                    LogicalHfTensor::Norm1D {
                        src: ohc_norm,
                        add_one: true,
                    },
                );

                let ohc_dn_n = format!("{lm_pfx}.hyper_connection_mixer.input_mix_weight_down.weight");
                let ohc_dn = take_st(&ohc_dn_n, &st_tensors, &mut consumed)?;
                check_float(&ohc_dn_n, &ohc_dn)?;
                check_shape(&ohc_dn_n, &ohc_dn, &[hc_lr, hc_hs])?;
                logical.insert(
                    "output_hc_down.weight".into(),
                    LogicalHfTensor::Direct {
                        src: ohc_dn,
                        rows: hc_lr,
                        cols: hc_hs,
                    },
                );

                let ohc_up_n = format!("{lm_pfx}.hyper_connection_mixer.input_mix_weight_up.weight");
                let ohc_up = take_st(&ohc_up_n, &st_tensors, &mut consumed)?;
                check_float(&ohc_up_n, &ohc_up)?;
                check_shape(&ohc_up_n, &ohc_up, &[hc_hs, hc_lr])?;
                logical.insert(
                    "output_hc_up.weight".into(),
                    LogicalHfTensor::Direct {
                        src: ohc_up,
                        rows: hc_hs,
                        cols: hc_lr,
                    },
                );

                // Sharded 20B Engram PLE table: concatenate in NUMERIC shard order 0..split_ngram_parts
                if let Some(&ple_l) = cfg.ple_layers.first() {
                    let split_parts = tc
                        .get("split_ngram_parts")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(1);
                    let ngram_pfx = format!("{lm_pfx}.layers.{ple_l}.ple.ple_embedding.ngram_embedding");
                    let single_name = format!("{ngram_pfx}.weight");
                    let mut parts = Vec::with_capacity(split_parts.max(1));
                    let mut total_rows = 0usize;
                    if split_parts <= 1 && st_tensors.contains_key(&single_name) {
                        let info = take_st(&single_name, &st_tensors, &mut consumed)?;
                        check_float(&single_name, &info)?;
                        if info.shape.len() != 2 || info.shape[1] != cfg.ple_head_dim {
                            return Err(format!(
                                "engram tensor '{single_name}' shape {:?} expected [*, {}]",
                                info.shape, cfg.ple_head_dim
                            ));
                        }
                        let r = info.shape[0];
                        parts.push(ConcatPart {
                            src: info,
                            row_offset_in_out: 0,
                            rows: r,
                            unpermuted_prefix_rows: r,
                            block_rows: 1,
                            perm: None,
                        });
                        total_rows = r;
                    } else {
                        for s in 0..split_parts {
                            let sn = format!("{ngram_pfx}.shard_{s}.weight");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            if info.shape.len() != 2 || info.shape[1] != cfg.ple_head_dim {
                                return Err(format!(
                                    "engram shard '{sn}' shape {:?} expected [*, {}]",
                                    info.shape, cfg.ple_head_dim
                                ));
                            }
                            let r = info.shape[0];
                            parts.push(ConcatPart {
                                src: info,
                                row_offset_in_out: total_rows,
                                rows: r,
                                unpermuted_prefix_rows: r,
                                block_rows: 1,
                                perm: None,
                            });
                            total_rows += r;
                        }
                    }
                    let req_rows = cfg
                        .ple_head_offsets
                        .iter()
                        .zip(cfg.ple_head_vocab_sizes.iter())
                        .map(|(&o, &v)| (o + v) as usize)
                        .max()
                        .unwrap_or(0);
                    if total_rows < req_rows {
                        return Err(format!(
                            "engram total rows {total_rows} < required head range {req_rows}"
                        ));
                    }
                    logical.insert(
                        "per_layer_token_embd.weight".into(),
                        LogicalHfTensor::Concat2D {
                            parts,
                            rows: total_rows,
                            cols: cfg.ple_head_dim,
                        },
                    );
                }

                for l in 0..cfg.num_hidden_layers {
                    let lp = format!("{lm_pfx}.layers.{l}");
                    let bp = format!("blk.{l}");

                    // Attention & FFN Hyper-Connections
                    for (hf_hc, g_hc) in [
                        ("attn_hyper_connection", "hc_attn"),
                        ("mlp_hyper_connection", "hc_ffn"),
                    ] {
                        let hn = format!("{lp}.{hf_hc}.hc_norm.weight");
                        let hni = take_st(&hn, &st_tensors, &mut consumed)?;
                        check_float(&hn, &hni)?;
                        check_shape(&hn, &hni, &[hc_hs])?;
                        logical.insert(
                            format!("{bp}.{g_hc}_norm.weight"),
                            LogicalHfTensor::Norm1D {
                                src: hni,
                                add_one: true,
                            },
                        );

                        let dn = format!("{lp}.{hf_hc}.input_mix_weight_down.weight");
                        let dni = take_st(&dn, &st_tensors, &mut consumed)?;
                        check_float(&dn, &dni)?;
                        check_shape(&dn, &dni, &[hc_lr, hc_hs])?;

                        let inj = format!("{lp}.{hf_hc}.block_inject_weight.weight");
                        let inji = take_st(&inj, &st_tensors, &mut consumed)?;
                        check_float(&inj, &inji)?;
                        check_shape(&inj, &inji, &[hc_cnt, hc_hs])?;

                        logical.insert(
                            format!("{bp}.{g_hc}_down_inject.weight"),
                            LogicalHfTensor::Concat2D {
                                parts: vec![
                                    ConcatPart {
                                        src: dni,
                                        row_offset_in_out: 0,
                                        rows: hc_lr,
                                        unpermuted_prefix_rows: hc_lr,
                                        block_rows: 1,
                                        perm: None,
                                    },
                                    ConcatPart {
                                        src: inji,
                                        row_offset_in_out: hc_lr,
                                        rows: hc_cnt,
                                        unpermuted_prefix_rows: hc_cnt,
                                        block_rows: 1,
                                        perm: None,
                                    },
                                ],
                                rows: hc_lr + hc_cnt,
                                cols: hc_hs,
                            },
                        );

                        let up = format!("{lp}.{hf_hc}.input_mix_weight_up.weight");
                        let upi = take_st(&up, &st_tensors, &mut consumed)?;
                        check_float(&up, &upi)?;
                        check_shape(&up, &upi, &[hc_hs, hc_lr])?;
                        logical.insert(
                            format!("{bp}.{g_hc}_up.weight"),
                            LogicalHfTensor::Direct {
                                src: upi,
                                rows: hc_hs,
                                cols: hc_lr,
                            },
                        );
                    }

                    if cfg.is_recurrent(l) {
                        let qkv_n = format!("{lp}.linear_attn.in_proj_qkv.weight");
                        let qkv = take_st(&qkv_n, &st_tensors, &mut consumed)?;
                        check_float(&qkv_n, &qkv)?;
                        check_shape(&qkv_n, &qkv, &[qkv_dim, hs])?;

                        let z_n = format!("{lp}.linear_attn.in_proj_z.weight");
                        let z = take_st(&z_n, &st_tensors, &mut consumed)?;
                        check_float(&z_n, &z)?;
                        check_shape(&z_n, &z, &[cfg.ssm_inner_size, hs])?;

                        logical.insert(
                            format!("{bp}.attn_qkv_gate.weight"),
                            LogicalHfTensor::Concat2D {
                                parts: vec![
                                    ConcatPart {
                                        src: qkv,
                                        row_offset_in_out: 0,
                                        rows: qkv_dim,
                                        unpermuted_prefix_rows: qk_rows,
                                        block_rows: v_head_dim,
                                        perm: v_perm.clone(),
                                    },
                                    ConcatPart {
                                        src: z,
                                        row_offset_in_out: qkv_dim,
                                        rows: cfg.ssm_inner_size,
                                        unpermuted_prefix_rows: 0,
                                        block_rows: v_head_dim,
                                        perm: v_perm.clone(),
                                    },
                                ],
                                rows: qkv_dim + cfg.ssm_inner_size,
                                cols: hs,
                            },
                        );

                        let b_n = format!("{lp}.linear_attn.in_proj_b.weight");
                        let b_in = take_st(&b_n, &st_tensors, &mut consumed)?;
                        check_float(&b_n, &b_in)?;
                        check_shape(&b_n, &b_in, &[cfg.ssm_num_v_heads, hs])?;

                        let a_in_n = format!("{lp}.linear_attn.in_proj_a.weight");
                        let a_in = take_st(&a_in_n, &st_tensors, &mut consumed)?;
                        check_float(&a_in_n, &a_in)?;
                        check_shape(&a_in_n, &a_in, &[cfg.ssm_num_v_heads, hs])?;

                        logical.insert(
                            format!("{bp}.ssm_beta_alpha.weight"),
                            LogicalHfTensor::Concat2D {
                                parts: vec![
                                    ConcatPart {
                                        src: b_in,
                                        row_offset_in_out: 0,
                                        rows: cfg.ssm_num_v_heads,
                                        unpermuted_prefix_rows: 0,
                                        block_rows: 1,
                                        perm: v_perm.clone(),
                                    },
                                    ConcatPart {
                                        src: a_in,
                                        row_offset_in_out: cfg.ssm_num_v_heads,
                                        rows: cfg.ssm_num_v_heads,
                                        unpermuted_prefix_rows: 0,
                                        block_rows: 1,
                                        perm: v_perm.clone(),
                                    },
                                ],
                                rows: 2 * cfg.ssm_num_v_heads,
                                cols: hs,
                            },
                        );

                        let out_n = format!("{lp}.linear_attn.out_proj.weight");
                        let out_w = take_st(&out_n, &st_tensors, &mut consumed)?;
                        check_float(&out_n, &out_w)?;
                        check_shape(&out_n, &out_w, &[hs, cfg.ssm_inner_size])?;
                        logical.insert(
                            format!("{bp}.ssm_out.weight"),
                            if let Some(ref p) = v_perm {
                                LogicalHfTensor::ColPermuted2D {
                                    src: out_w,
                                    head_dim: v_head_dim,
                                    perm: p.clone(),
                                    rows: hs,
                                    cols: cfg.ssm_inner_size,
                                }
                            } else {
                                LogicalHfTensor::Direct {
                                    src: out_w,
                                    rows: hs,
                                    cols: cfg.ssm_inner_size,
                                }
                            },
                        );

                        let conv_n = format!("{lp}.linear_attn.conv1d.weight");
                        let conv = take_st(&conv_n, &st_tensors, &mut consumed)?;
                        check_float(&conv_n, &conv)?;
                        if conv.shape != [qkv_dim, 1, cfg.ssm_conv_kernel]
                            && conv.shape != [qkv_dim, cfg.ssm_conv_kernel]
                        {
                            return Err(format!(
                                "tensor '{conv_n}' shape {:?} != [{qkv_dim}, 1, {}]",
                                conv.shape, cfg.ssm_conv_kernel
                            ));
                        }
                        logical.insert(
                            format!("{bp}.ssm_conv1d.weight"),
                            LogicalHfTensor::SsmConv1D {
                                src: conv,
                                qk_rows,
                                v_head_dim,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let a_n = format!("{lp}.linear_attn.A_log");
                        let a_info = take_st(&a_n, &st_tensors, &mut consumed)?;
                        check_float(&a_n, &a_info)?;
                        check_shape(&a_n, &a_info, &[cfg.ssm_num_v_heads])?;
                        logical.insert(
                            format!("{bp}.ssm_a"),
                            LogicalHfTensor::SsmA {
                                src: a_info,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let dt_n = format!("{lp}.linear_attn.dt_bias");
                        let dt_info = take_st(&dt_n, &st_tensors, &mut consumed)?;
                        check_float(&dt_n, &dt_info)?;
                        check_shape(&dt_n, &dt_info, &[cfg.ssm_num_v_heads])?;
                        logical.insert(
                            format!("{bp}.ssm_dt.bias"),
                            LogicalHfTensor::SsmDtBias {
                                src: dt_info,
                                v_perm: v_perm.clone(),
                            },
                        );

                        // NOTE: ssm_norm is NOT zero-centered (no +1.0 offset)!
                        let sn_n = format!("{lp}.linear_attn.norm.weight");
                        let sn_info = take_st(&sn_n, &st_tensors, &mut consumed)?;
                        check_float(&sn_n, &sn_info)?;
                        check_shape(&sn_n, &sn_info, &[v_head_dim])?;
                        logical.insert(
                            format!("{bp}.ssm_norm.weight"),
                            LogicalHfTensor::Norm1D {
                                src: sn_info,
                                add_one: false,
                            },
                        );
                    } else {
                        // Full gated GQA
                        let q_rows = cfg.num_attention_heads * cfg.head_dim * 2;
                        let kv_rows = cfg.num_key_value_heads * cfg.head_dim;
                        let o_cols = cfg.num_attention_heads * cfg.head_dim;
                        for (src_s, dst_s, er, ec) in [
                            ("self_attn.q_proj.weight", "attn_q.weight", q_rows, hs),
                            ("self_attn.k_proj.weight", "attn_k.weight", kv_rows, hs),
                            ("self_attn.v_proj.weight", "attn_v.weight", kv_rows, hs),
                            ("self_attn.o_proj.weight", "attn_output.weight", hs, o_cols),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[er, ec])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Direct {
                                    src: info,
                                    rows: er,
                                    cols: ec,
                                },
                            );
                        }
                        for (src_s, dst_s) in [
                            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
                            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[cfg.head_dim])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Norm1D {
                                    src: info,
                                    add_one: true,
                                },
                            );
                        }

                        // QSA Sparse-Attention Indexer: expose for verification/parity while
                        // recording them as skipped by the packer (matching the GGUF pack route).
                        let idx_qk_n = format!("{lp}.self_attn.indexer.index_qk_proj.weight");
                        if st_tensors.contains_key(&idx_qk_n) {
                            let iq_rows = cfg.indexer_n_heads * cfg.indexer_head_dim;
                            let ik_rows = cfg.indexer_head_dim;
                            let info = take_st(&idx_qk_n, &st_tensors, &mut consumed)?;
                            check_float(&idx_qk_n, &info)?;
                            check_shape(&idx_qk_n, &info, &[iq_rows + ik_rows, hs])?;
                            logical.insert(
                                format!("{bp}.indexer.q_proj.weight"),
                                LogicalHfTensor::DirectRowSlice {
                                    src: info.clone(),
                                    row_offset: 0,
                                    rows: iq_rows,
                                    cols: hs,
                                },
                            );
                            logical.insert(
                                format!("{bp}.indexer.k_proj.weight"),
                                LogicalHfTensor::DirectRowSlice {
                                    src: info,
                                    row_offset: iq_rows,
                                    rows: ik_rows,
                                    cols: hs,
                                },
                            );
                            skipped.indexer_tensors += 1;

                            for (src_s, dst_s) in [
                                ("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight"),
                                ("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight"),
                            ] {
                                let sn = format!("{lp}.{src_s}");
                                let ni = take_st(&sn, &st_tensors, &mut consumed)?;
                                check_float(&sn, &ni)?;
                                check_shape(&sn, &ni, &[cfg.indexer_head_dim])?;
                                logical.insert(
                                    format!("{bp}.{dst_s}"),
                                    LogicalHfTensor::Norm1D {
                                        src: ni,
                                        add_one: true,
                                    },
                                );
                                skipped.indexer_tensors += 1;
                            }
                        }
                    }

                    // MoE router, shared expert, and routed experts
                    let rtr_n = format!("{lp}.mlp.gate.weight");
                    let rtr = take_st(&rtr_n, &st_tensors, &mut consumed)?;
                    check_float(&rtr_n, &rtr)?;
                    check_shape(&rtr_n, &rtr, &[cfg.num_experts, hs])?;
                    logical.insert(
                        format!("{bp}.ffn_gate_inp.weight"),
                        LogicalHfTensor::Direct {
                            src: rtr,
                            rows: cfg.num_experts,
                            cols: hs,
                        },
                    );

                    let sh_rtr_n = format!("{lp}.mlp.shared_expert_gate.weight");
                    let sh_rtr = take_st(&sh_rtr_n, &st_tensors, &mut consumed)?;
                    check_float(&sh_rtr_n, &sh_rtr)?;
                    if sh_rtr.shape != [1, hs] && sh_rtr.shape != [hs] {
                        return Err(format!(
                            "tensor '{sh_rtr_n}' shape {:?} != [1, {hs}] or [{hs}]",
                            sh_rtr.shape
                        ));
                    }
                    logical.insert(
                        format!("{bp}.ffn_gate_inp_shexp.weight"),
                        LogicalHfTensor::Norm1D {
                            src: sh_rtr,
                            add_one: false,
                        },
                    );

                    for (src_s, dst_s, er, ec) in [
                        ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", sh_inter, hs),
                        ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", sh_inter, hs),
                        ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", hs, sh_inter),
                    ] {
                        let sn = format!("{lp}.{src_s}");
                        let info = take_st(&sn, &st_tensors, &mut consumed)?;
                        check_float(&sn, &info)?;
                        check_shape(&sn, &info, &[er, ec])?;
                        logical.insert(
                            format!("{bp}.{dst_s}"),
                            LogicalHfTensor::Direct {
                                src: info,
                                rows: er,
                                cols: ec,
                            },
                        );
                    }

                    let gu_n = format!("{lp}.mlp.experts.gate_up_proj");
                    let gu = take_st(&gu_n, &st_tensors, &mut consumed)?;
                    check_float(&gu_n, &gu)?;
                    check_shape(&gu_n, &gu, &[cfg.num_experts, 2 * moe_inter, hs])?;
                    logical.insert(
                        format!("{bp}.ffn_gate_exps.weight"),
                        LogicalHfTensor::Expert3D {
                            src: gu.clone(),
                            num_experts: cfg.num_experts,
                            expert_row_stride: 2 * moe_inter,
                            row_offset_in_expert: 0,
                            rows: moe_inter,
                            cols: hs,
                        },
                    );
                    logical.insert(
                        format!("{bp}.ffn_up_exps.weight"),
                        LogicalHfTensor::Expert3D {
                            src: gu,
                            num_experts: cfg.num_experts,
                            expert_row_stride: 2 * moe_inter,
                            row_offset_in_expert: moe_inter,
                            rows: moe_inter,
                            cols: hs,
                        },
                    );

                    let dn_n = format!("{lp}.mlp.experts.down_proj");
                    let dn = take_st(&dn_n, &st_tensors, &mut consumed)?;
                    check_float(&dn_n, &dn)?;
                    check_shape(&dn_n, &dn, &[cfg.num_experts, hs, moe_inter])?;
                    logical.insert(
                        format!("{bp}.ffn_down_exps.weight"),
                        LogicalHfTensor::Expert3D {
                            src: dn,
                            num_experts: cfg.num_experts,
                            expert_row_stride: hs,
                            row_offset_in_expert: 0,
                            rows: hs,
                            cols: moe_inter,
                        },
                    );

                    // Engram PLE projection & conv weights on the PLE layer(s)
                    if cfg.has_ple(l) {
                        let ple_dim = cfg.ple_embed_dim();
                        for (src_s, dst_s, er, ec) in [
                            ("ple.key_proj.weight", "ple_key.weight", hc_hs, ple_dim),
                            ("ple.value_proj.weight", "ple_value.weight", hs, ple_dim),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[er, ec])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Direct {
                                    src: info,
                                    rows: er,
                                    cols: ec,
                                },
                            );
                        }
                        for (src_s, dst_s) in [
                            ("ple.norm_key.weight", "ple_norm_key.weight"),
                            ("ple.norm_query.weight", "ple_norm_query.weight"),
                            ("ple.norm_conv.weight", "ple_norm_conv.weight"),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[hc_hs])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Norm1D {
                                    src: info,
                                    add_one: true,
                                },
                            );
                        }
                        let pc_n = format!("{lp}.ple.conv1d.weight");
                        let pc = take_st(&pc_n, &st_tensors, &mut consumed)?;
                        check_float(&pc_n, &pc)?;
                        if pc.shape != [hc_hs, 1, cfg.ple_conv_kernel]
                            && pc.shape != [hc_hs, cfg.ple_conv_kernel]
                        {
                            return Err(format!(
                                "tensor '{pc_n}' shape {:?} != [{hc_hs}, 1, {}]",
                                pc.shape, cfg.ple_conv_kernel
                            ));
                        }
                        logical.insert(
                            format!("{bp}.ple_conv1d.weight"),
                            LogicalHfTensor::PleConv1D { src: pc },
                        );
                    }
                }

                HfArchConfig::Qwen4Moe(cfg)
            }
            _ => unreachable!(),
        };

        // Account for EVERY remaining tensor: only `model.visual.*` (vision) and `mtp.*` (MTP)
        // may remain unconsumed; any other unexpected tensor is a hard error.
        let mut unexpected: Vec<String> = Vec::new();
        for name in st_tensors.keys() {
            if consumed.contains(name) {
                continue;
            }
            if name.starts_with("model.visual.") || name.starts_with("visual.") {
                skipped.vision_tensors += 1;
            } else if name.starts_with("mtp.") {
                skipped.mtp_tensors += 1;
            } else {
                unexpected.push(name.clone());
            }
        }
        if !unexpected.is_empty() {
            unexpected.sort();
            let preview: Vec<&str> = unexpected.iter().take(10).map(String::as_str).collect();
            return Err(format!(
                "unconsumed safetensors tensor(s) ({} total): {}{}",
                unexpected.len(),
                preview.join(", "),
                if unexpected.len() > 10 { ", ..." } else { "" }
            ));
        }

        Ok(Self {
            shards,
            arch_cfg,
            tokenizer_bytes,
            logical,
            skipped,
            total_st_tensors,
        })
    }

    pub fn arch(&self) -> ModelArch {
        match self.arch_cfg {
            HfArchConfig::Qwen35(_) => ModelArch::Qwen35,
            HfArchConfig::Qwen4Moe(_) => ModelArch::Qwen4Moe,
        }
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn total_safetensors_tensors(&self) -> usize {
        self.total_st_tensors
    }

    pub fn skipped_summary(&self) -> &HfSkippedSummary {
        &self.skipped
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.logical.contains_key(name)
    }

    pub fn load_qwen35_config(&self) -> Result<Qwen35Config, String> {
        match &self.arch_cfg {
            HfArchConfig::Qwen35(c) => Ok(c.clone()),
            HfArchConfig::Qwen4Moe(_) => Err("not a Qwen3.5 HF safetensors model".into()),
        }
    }

    pub fn load_qwen4_moe_config(&self) -> Result<Qwen4MoeConfig, String> {
        match &self.arch_cfg {
            HfArchConfig::Qwen4Moe(c) => Ok(c.clone()),
            HfArchConfig::Qwen35(_) => Err("not a Qwen4MoE HF safetensors model".into()),
        }
    }

    pub fn load_tokenizer(&self) -> Result<AegonTokenizer, String> {
        AegonTokenizer::from_bytes(&self.tokenizer_bytes)
    }

    pub fn tokenizer_bytes(&self) -> &[u8] {
        &self.tokenizer_bytes
    }

    fn shard_slice(&self, src: &StShardTensor) -> &[u8] {
        &self.shards[src.shard_idx].as_bytes()[src.data_offset..src.data_offset + src.data_len]
    }

    pub fn matrix_shape(&self, name: &str) -> Result<(usize, usize), String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF tensor '{name}'"))?;
        match t {
            LogicalHfTensor::Direct { rows, cols, .. }
            | LogicalHfTensor::DirectRowSlice { rows, cols, .. }
            | LogicalHfTensor::Concat2D { rows, cols, .. }
            | LogicalHfTensor::ColPermuted2D { rows, cols, .. } => Ok((*rows, *cols)),
            _ => Err(format!("HF tensor '{name}' is not a 2D matrix")),
        }
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF tensor '{name}'"))?;
        match t {
            LogicalHfTensor::Norm1D { src, add_one } => {
                let n: usize = src.shape.iter().product();
                let mut out = vec![0.0f32; n];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut out)?;
                if *add_one {
                    for v in &mut out {
                        *v += 1.0;
                    }
                }
                Ok(out)
            }
            LogicalHfTensor::SsmA { src, v_perm } => {
                let n: usize = src.shape.iter().product();
                let mut raw = vec![0.0f32; n];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut raw)?;
                for v in &mut raw {
                    *v = -v.exp();
                }
                if let Some(perm) = v_perm {
                    Ok(perm.iter().map(|&idx| raw[idx]).collect())
                } else {
                    Ok(raw)
                }
            }
            LogicalHfTensor::SsmDtBias { src, v_perm } => {
                let n: usize = src.shape.iter().product();
                let mut raw = vec![0.0f32; n];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut raw)?;
                if let Some(perm) = v_perm {
                    Ok(perm.iter().map(|&idx| raw[idx]).collect())
                } else {
                    Ok(raw)
                }
            }
            LogicalHfTensor::SsmConv1D {
                src,
                qk_rows,
                v_head_dim,
                v_perm,
            } => {
                let total_rows = src.shape[0];
                let k = *src.shape.last().unwrap_or(&1);
                let mut raw = vec![0.0f32; total_rows * k];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut raw)?;
                let Some(perm) = v_perm else {
                    return Ok(raw);
                };
                let mut out = vec![0.0f32; total_rows * k];
                let qk_elems = (*qk_rows) * k;
                out[..qk_elems].copy_from_slice(&raw[..qk_elems]);
                let blk_elems = (*v_head_dim) * k;
                for (dst_h, &src_h) in perm.iter().enumerate() {
                    let s0 = qk_elems + src_h * blk_elems;
                    let d0 = qk_elems + dst_h * blk_elems;
                    out[d0..d0 + blk_elems].copy_from_slice(&raw[s0..s0 + blk_elems]);
                }
                Ok(out)
            }
            LogicalHfTensor::PleConv1D { src } => {
                let n: usize = src.shape.iter().product();
                let mut out = vec![0.0f32; n];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut out)?;
                Ok(out)
            }
            LogicalHfTensor::Direct { rows, cols, .. }
            | LogicalHfTensor::DirectRowSlice { rows, cols, .. }
            | LogicalHfTensor::Concat2D { rows, cols, .. }
            | LogicalHfTensor::ColPermuted2D { rows, cols, .. } => {
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..*rows {
                    self.read_matrix_row_f32_entry(t, r, &mut out[r * cols..(r + 1) * cols])?;
                }
                Ok(out)
            }
            LogicalHfTensor::Expert3D { .. } => {
                Err(format!("cannot read 3D expert tensor '{name}' as flat f32 vec"))
            }
        }
    }

    fn read_matrix_row_f32_entry(
        &self,
        t: &LogicalHfTensor,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        match t {
            LogicalHfTensor::Direct { src, rows, cols } => {
                if row >= *rows {
                    return Err(format!("row {row} out of range ({rows})"));
                }
                let rb = cols * src.dtype.elem_bytes();
                let bytes = self.shard_slice(src);
                src.dtype
                    .decode_slice_to_f32(&bytes[row * rb..(row + 1) * rb], dst)
            }
            LogicalHfTensor::DirectRowSlice {
                src,
                row_offset,
                rows,
                cols,
            } => {
                if row >= *rows {
                    return Err(format!("row {row} out of range ({rows})"));
                }
                let rb = cols * src.dtype.elem_bytes();
                let sr = row_offset + row;
                let bytes = self.shard_slice(src);
                src.dtype
                    .decode_slice_to_f32(&bytes[sr * rb..(sr + 1) * rb], dst)
            }
            LogicalHfTensor::Concat2D { parts, rows, cols } => {
                if row >= *rows {
                    return Err(format!("row {row} out of range ({rows})"));
                }
                let pidx = parts
                    .partition_point(|p| p.row_offset_in_out + p.rows <= row);
                let part = parts
                    .get(pidx)
                    .ok_or_else(|| format!("row {row} not covered by Concat2D parts"))?;
                let lr = row - part.row_offset_in_out;
                let src_row = match &part.perm {
                    Some(perm) if lr >= part.unpermuted_prefix_rows => {
                        let rel = lr - part.unpermuted_prefix_rows;
                        let h = rel / part.block_rows;
                        let off = rel % part.block_rows;
                        part.unpermuted_prefix_rows + perm[h] * part.block_rows + off
                    }
                    _ => lr,
                };
                let rb = cols * part.src.dtype.elem_bytes();
                let bytes = self.shard_slice(&part.src);
                part.src
                    .dtype
                    .decode_slice_to_f32(&bytes[src_row * rb..(src_row + 1) * rb], dst)
            }
            LogicalHfTensor::ColPermuted2D {
                src,
                head_dim,
                perm,
                rows,
                cols,
            } => {
                if row >= *rows {
                    return Err(format!("row {row} out of range ({rows})"));
                }
                let esz = src.dtype.elem_bytes();
                let rb = cols * esz;
                let h_bytes = head_dim * esz;
                let row_raw = &self.shard_slice(src)[row * rb..(row + 1) * rb];
                for (dst_h, &src_h) in perm.iter().enumerate() {
                    let s0 = src_h * h_bytes;
                    let d0 = dst_h * head_dim;
                    src.dtype.decode_slice_to_f32(
                        &row_raw[s0..s0 + h_bytes],
                        &mut dst[d0..d0 + head_dim],
                    )?;
                }
                Ok(())
            }
            _ => Err("not a 2D HF matrix".into()),
        }
    }

    pub fn read_matrix_row_f32(&self, name: &str, row: usize, dst: &mut [f32]) -> Result<(), String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF tensor '{name}'"))?;
        self.read_matrix_row_f32_entry(t, row, dst)
    }

    /// Zero-copy `TensorView` for direct contiguous 2D HF matrices (returns Err for virtual
    /// concatenated/permuted matrices, which should be read via `read_matrix_row_f32`).
    pub fn direct_matrix_view(&self, name: &str) -> Result<TensorView<'_>, String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF tensor '{name}'"))?;
        match t {
            LogicalHfTensor::Direct { src, rows, cols } => Ok(TensorView::Gguf {
                ggml_type: src.dtype.to_ggml_type()?,
                bytes: self.shard_slice(src),
                rows: *rows,
                cols: *cols,
            }),
            LogicalHfTensor::DirectRowSlice {
                src,
                row_offset,
                rows,
                cols,
            } => {
                let rb = cols * src.dtype.elem_bytes();
                let start = row_offset * rb;
                let end = start + rows * rb;
                Ok(TensorView::Gguf {
                    ggml_type: src.dtype.to_ggml_type()?,
                    bytes: &self.shard_slice(src)[start..end],
                    rows: *rows,
                    cols: *cols,
                })
            }
            _ => Err(format!(
                "HF tensor '{name}' is virtual/transformed (use row-streaming reader)"
            )),
        }
    }

    /// Zero-copy 2D `[rows, cols]` slice of a 3D MoE expert tensor (`gate`, `up`, or `down`).
    pub fn expert_matrix(&self, name: &str, expert_idx: usize) -> Result<TensorView<'_>, String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF expert tensor '{name}'"))?;
        let LogicalHfTensor::Expert3D {
            src,
            num_experts,
            expert_row_stride,
            row_offset_in_expert,
            rows,
            cols,
        } = t
        else {
            return Err(format!("HF tensor '{name}' is not a 3D expert tensor"));
        };
        if expert_idx >= *num_experts {
            return Err(format!(
                "expert_idx {expert_idx} out of range for '{name}' ({num_experts})"
            ));
        }
        let rb = cols * src.dtype.elem_bytes();
        let start_row = expert_idx * expert_row_stride + row_offset_in_expert;
        let start = start_row * rb;
        let end = start + rows * rb;
        Ok(TensorView::Gguf {
            ggml_type: src.dtype.to_ggml_type()?,
            bytes: &self.shard_slice(src)[start..end],
            rows: *rows,
            cols: *cols,
        })
    }

    /// Advise the kernel to drop clean page-cache pages for rows `[row_start..row_end)` of `name`.
    pub fn release_matrix_rows(&self, name: &str, row_start: usize, row_end: usize) {
        if row_end <= row_start {
            return;
        }
        let Some(t) = self.logical.get(name) else {
            return;
        };
        match t {
            LogicalHfTensor::Direct { src, rows, cols }
            | LogicalHfTensor::ColPermuted2D { src, rows, cols, .. } => {
                let s = row_start.min(*rows);
                let e = row_end.min(*rows);
                if e > s {
                    let rb = cols * src.dtype.elem_bytes();
                    let slice = &self.shard_slice(src)[s * rb..e * rb];
                    madvise_dontneed_interior(slice.as_ptr(), slice.len());
                }
            }
            LogicalHfTensor::Concat2D { parts, cols, .. } => {
                let mut pidx = parts.partition_point(|p| p.row_offset_in_out + p.rows <= row_start);
                while pidx < parts.len() {
                    let part = &parts[pidx];
                    if part.row_offset_in_out >= row_end {
                        break;
                    }
                    let p_end = part.row_offset_in_out + part.rows;
                    let ov_s = row_start.max(part.row_offset_in_out) - part.row_offset_in_out;
                    let ov_e = row_end.min(p_end) - part.row_offset_in_out;
                    let rb = cols * part.src.dtype.elem_bytes();
                    if part.perm.is_none() {
                        let slice = &self.shard_slice(&part.src)[ov_s * rb..ov_e * rb];
                        madvise_dontneed_interior(slice.as_ptr(), slice.len());
                    } else if row_end >= p_end {
                        let slice = self.shard_slice(&part.src);
                        madvise_dontneed_interior(slice.as_ptr(), slice.len());
                    }
                    pidx += 1;
                }
            }
            _ => {}
        }
    }

    /// Advise the kernel to drop clean pages backing every safetensors slice used by `name`.
    pub fn release_tensor_pages(&self, name: &str) {
        let Some(t) = self.logical.get(name) else {
            return;
        };
        let drop_src = |src: &StShardTensor| {
            let slice = self.shard_slice(src);
            madvise_dontneed_interior(slice.as_ptr(), slice.len());
        };
        match t {
            LogicalHfTensor::Direct { src, .. }
            | LogicalHfTensor::DirectRowSlice { src, .. }
            | LogicalHfTensor::Norm1D { src, .. }
            | LogicalHfTensor::SsmA { src, .. }
            | LogicalHfTensor::SsmDtBias { src, .. }
            | LogicalHfTensor::SsmConv1D { src, .. }
            | LogicalHfTensor::PleConv1D { src }
            | LogicalHfTensor::ColPermuted2D { src, .. }
            | LogicalHfTensor::Expert3D { src, .. } => drop_src(src),
            LogicalHfTensor::Concat2D { parts, .. } => {
                for p in parts {
                    drop_src(&p.src);
                }
            }
        }
    }

    /// Drop clean pages backing layer `layer`'s MoE expert tensors (`gate_up_proj` + `down_proj`).
    pub fn release_layer_expert_pages(&self, layer: usize) {
        self.release_tensor_pages(&format!("blk.{layer}.ffn_gate_exps.weight"));
        self.release_tensor_pages(&format!("blk.{layer}.ffn_down_exps.weight"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::AegonWriter;
    use crate::quant::{quantize_matrix_q3_g32, quantize_matrix_q4_g32};

    #[test]
    fn aegon_q3_g32_weight_source_roundtrip() {
        let rows = 16usize;
        let cols = 512usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.6)
            .collect();
        let q3_bytes = quantize_matrix_q3_g32(&w, rows, cols);
        let q4_bytes = quantize_matrix_q4_g32(&w, rows, cols);

        let path = std::env::temp_dir().join(format!(
            "aegon_q3_roundtrip_test_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&path, ArchId::Gemma4Text, b"{}", b"").unwrap();
            wr.add_tensor("l1.gate", DType::Q3G32, &[rows as u64, cols as u64], &q3_bytes)
                .unwrap();
            wr.add_tensor("l0.gate", DType::Q4G32, &[rows as u64, cols as u64], &q4_bytes)
                .unwrap();
            wr.finish().unwrap();
        }

        let ws = WeightSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(ws.is_q3_g32("l1.gate"));
        assert!(!ws.is_q3_g32("l0.gate"));
        assert!(!ws.is_q3_g32("missing"));

        // Direct AegonQ3Soa view & memcpy path
        assert!(matches!(
            ws.matrix("l1.gate").unwrap(),
            TensorView::AegonQ3Soa { rows: 16, cols: 512, .. }
        ));
        assert_eq!(ws.q3_soa_size_bytes("l1.gate").unwrap(), q3_bytes.len());
        let mut copy_q3 = vec![0u8; ws.q3_soa_size_bytes("l1.gate").unwrap()];
        assert_eq!(ws.write_matrix_as_q3_soa("l1.gate", &mut copy_q3).unwrap(), (rows, cols));
        assert_eq!(copy_q3, q3_bytes);

        // Fallback repack Q4_G32 -> Q3_G32
        let mut repacked_q3 = vec![0u8; ws.q3_soa_size_bytes("l0.gate").unwrap()];
        assert_eq!(
            ws.write_matrix_as_q3_soa("l0.gate", &mut repacked_q3).unwrap(),
            (rows, cols)
        );
        assert_eq!(repacked_q3.len(), q3_g32_total_bytes(rows, cols));

        // Graceful fallback Q3_G32 -> Q4_G32 & row lookup
        let mut repacked_q4 = vec![0u8; ws.q4_soa_size_bytes("l1.gate").unwrap()];
        assert_eq!(
            ws.write_matrix_as_q4_soa("l1.gate", &mut repacked_q4).unwrap(),
            (rows, cols)
        );
        let mut row_f32 = vec![0.0f32; cols];
        ws.lookup_row_f32("l1.gate", 3, &mut row_f32).unwrap();
        let mut ref_row = vec![0.0f32; cols];
        let hi1_off = q3_g32_hi1_offset(rows, cols);
        let sc_off = q3_g32_scales_offset(rows, cols);
        dequantize_row_q3_g32_bytes(
            &q3_bytes[3 * (cols / 4)..4 * (cols / 4)],
            &q3_bytes[hi1_off + 3 * (cols / 8)..hi1_off + 4 * (cols / 8)],
            &q3_bytes[sc_off + 3 * (cols / 32) * 2..sc_off + 4 * (cols / 32) * 2],
            &mut ref_row,
        );
        assert_eq!(row_f32, ref_row);
    }

    #[test]
    fn aegon_q2_and_hadamard_weight_source_roundtrip() {
        use crate::quant::{quantize_matrix_q2_g32, quantize_matrix_q2_g64};
        let rows = 16usize;
        let cols = 512usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.23).sin()) * 0.5)
            .collect();
        let q2_32 = quantize_matrix_q2_g32(&w, rows, cols);
        let q2_64 = quantize_matrix_q2_g64(&w, rows, cols);

        let path = std::env::temp_dir().join(format!(
            "aegon_q2_had_roundtrip_test_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenDense, b"{}", b"").unwrap();
            wr.add_tensor_with_flags("blk.1.ffn_gate.weight", DType::Q2G64, &[rows as u64, cols as u64], 6, &q2_64)
                .unwrap();
            wr.add_tensor_with_flags("blk.1.ffn_down.weight", DType::Q2G32, &[rows as u64, cols as u64], 7, &q2_32)
                .unwrap();
            wr.finish().unwrap();
        }

        let ws = WeightSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(ws.is_q2_g64("blk.1.ffn_gate.weight"));
        assert!(!ws.is_q2_g32("blk.1.ffn_gate.weight"));
        assert_eq!(ws.hadamard_log2("blk.1.ffn_gate.weight"), 6);

        assert!(ws.is_q2_g32("blk.1.ffn_down.weight"));
        assert!(!ws.is_q2_g64("blk.1.ffn_down.weight"));
        assert_eq!(ws.hadamard_log2("blk.1.ffn_down.weight"), 7);

        assert_eq!(ws.hadamard_log2("missing"), 0);

        assert!(matches!(
            ws.matrix("blk.1.ffn_gate.weight").unwrap(),
            TensorView::AegonQ2G64Soa { rows: 16, cols: 512, .. }
        ));
        assert!(matches!(
            ws.matrix("blk.1.ffn_down.weight").unwrap(),
            TensorView::AegonQ2G32Soa { rows: 16, cols: 512, .. }
        ));

        let mut dst64 = vec![0u8; ws.q2_g64_soa_size_bytes("blk.1.ffn_gate.weight").unwrap()];
        assert_eq!(ws.write_matrix_as_q2_g64_soa("blk.1.ffn_gate.weight", &mut dst64).unwrap(), (rows, cols));
        assert_eq!(dst64, q2_64);

        let mut dst32 = vec![0u8; ws.q2_g32_soa_size_bytes("blk.1.ffn_down.weight").unwrap()];
        assert_eq!(ws.write_matrix_as_q2_g32_soa("blk.1.ffn_down.weight", &mut dst32).unwrap(), (rows, cols));
        assert_eq!(dst32, q2_32);
    }

    #[test]
    fn mixed_and_homogeneous_expert_format_roundtrip_and_legacy_compat() {
        let hs = 64usize;
        let inter = 64usize;
        let s_q2g64 = ExpertDType::Q2G64.record_bytes(hs, inter);
        let s_q2g32 = ExpertDType::Q2G32.record_bytes(hs, inter);
        let s_q3g32 = ExpertDType::Q3G32.record_bytes(hs, inter);
        let s_q4g32 = ExpertDType::Q4G32.record_bytes(hs, inter);
        assert!(s_q2g64 < s_q2g32 && s_q2g32 < s_q3g32 && s_q3g32 < s_q4g32);

        // Distinct deterministic payloads per expert so we verify exact slicing and offsets.
        let make_rec = |len: usize, tag: u8| -> Vec<u8> {
            (0..len).map(|i| tag.wrapping_add((i % 251) as u8)).collect()
        };

        let path = std::env::temp_dir().join(format!(
            "aegon_mixed_experts_rt_{}.aegon",
            std::process::id()
        ));
        // Layer 0: legacy-style homogeneous Q2_G32 (flags=0, no exps_map)
        let l0_e0 = make_rec(s_q2g32, 10);
        let l0_e1 = make_rec(s_q2g32, 11);
        let l0_e2 = make_rec(s_q2g32, 12);
        let l0_e3 = make_rec(s_q2g32, 13);
        let mut l0_blob = Vec::new();
        for b in [&l0_e0, &l0_e1, &l0_e2, &l0_e3] {
            l0_blob.extend_from_slice(b);
        }

        // Layer 1: homogeneous Q3_G32 (had_log2=6, no exps_map)
        let l1_recs: Vec<Vec<u8>> = (0..4).map(|e| make_rec(s_q3g32, 20 + e as u8)).collect();
        let mut l1_blob = Vec::new();
        for b in &l1_recs {
            l1_blob.extend_from_slice(b);
        }

        // Layer 2: mixed Q2_G64 (eids 0, 2) + Q3_G32 (eids 1, 3) with blk.2.exps_map (had_log2=6)
        let l2_e0 = make_rec(s_q2g64, 30);
        let l2_e1 = make_rec(s_q3g32, 31);
        let l2_e2 = make_rec(s_q2g64, 32);
        let l2_e3 = make_rec(s_q3g32, 33);
        let mut l2_q2 = Vec::new();
        l2_q2.extend_from_slice(&l2_e0);
        l2_q2.extend_from_slice(&l2_e2);
        let mut l2_q3 = Vec::new();
        l2_q3.extend_from_slice(&l2_e1);
        l2_q3.extend_from_slice(&l2_e3);
        let l2_map_u16 = [
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
        ];
        let l2_map_bytes: Vec<u8> = l2_map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();

        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, b"{}", b"").unwrap();
            wr.add_tensor("blk.0.exps_q2g32", DType::Q2G32, &[4, s_q2g32 as u64], &l0_blob)
                .unwrap();
            wr.add_tensor_with_flags("blk.1.exps_q3g32", DType::Q3G32, &[4, s_q3g32 as u64], 6, &l1_blob)
                .unwrap();
            wr.add_tensor_with_flags("blk.2.exps_q2g64", DType::Q2G64, &[2, s_q2g64 as u64], 6, &l2_q2)
                .unwrap();
            wr.add_tensor_with_flags("blk.2.exps_q3g32", DType::Q3G32, &[2, s_q3g32 as u64], 6, &l2_q3)
                .unwrap();
            wr.add_tensor("blk.2.exps_map", DType::U16, &[4], &l2_map_bytes)
                .unwrap();
            wr.finish().unwrap();
        }

        let ws = WeightSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(ws.max_expert_bytes(), s_q3g32);
        assert!(ws.has_aegon_experts(0));
        assert!(ws.has_aegon_experts(1));
        assert!(ws.has_aegon_experts(2));
        assert!(!ws.has_aegon_experts(3));

        // Layer 0 (legacy homogeneous Q2_G32)
        assert_eq!(ws.layer_expert_had_log2(0), 0);
        assert_eq!(ws.layer_expert_dtypes(0).unwrap(), vec![ExpertDType::Q2G32; 4]);
        assert_eq!(ws.expert_bytes(0, 0).unwrap(), l0_e0.as_slice());
        assert_eq!(ws.expert_bytes(0, 2).unwrap(), l0_e2.as_slice());
        assert_eq!(ws.aegon_q2g32_expert(0, 2).unwrap(), l0_e2.as_slice());
        let (dt, off, len, had) = ws.expert_location(0, 3).unwrap();
        assert_eq!((dt, len, had), (ExpertDType::Q2G32, s_q2g32, 0));
        assert!(off > 0);

        // Layer 1 (homogeneous Q3_G32)
        assert_eq!(ws.layer_expert_had_log2(1), 6);
        assert_eq!(ws.layer_expert_dtypes(1).unwrap(), vec![ExpertDType::Q3G32; 4]);
        for e in 0..4 {
            assert_eq!(ws.expert_bytes(1, e).unwrap(), l1_recs[e].as_slice());
            assert_eq!(ws.aegon_q3g32_expert(1, e).unwrap(), l1_recs[e].as_slice());
        }

        // Layer 2 (mixed Q2_G64 + Q3_G32)
        assert_eq!(ws.layer_expert_had_log2(2), 6);
        assert_eq!(
            ws.layer_expert_dtypes(2).unwrap(),
            vec![
                ExpertDType::Q2G64,
                ExpertDType::Q3G32,
                ExpertDType::Q2G64,
                ExpertDType::Q3G32
            ]
        );
        assert_eq!(ws.expert_bytes(2, 0).unwrap(), l2_e0.as_slice());
        assert_eq!(ws.expert_bytes(2, 1).unwrap(), l2_e1.as_slice());
        assert_eq!(ws.expert_bytes(2, 2).unwrap(), l2_e2.as_slice());
        assert_eq!(ws.expert_bytes(2, 3).unwrap(), l2_e3.as_slice());
        let (dt1, _, len1, had1) = ws.expert_location(2, 1).unwrap();
        assert_eq!((dt1, len1, had1), (ExpertDType::Q3G32, s_q3g32, 6));
        assert!(ws.expert_location(2, 4).is_err());
    }

    #[test]
    fn mixed_expert_map_validation_rejects_malformed_files() {
        let s_q2 = ExpertDType::Q2G64.record_bytes(64, 64);
        let s_q3 = ExpertDType::Q3G32.record_bytes(64, 64);
        let p_q2 = vec![0u8; 2 * s_q2];
        let p_q3 = vec![0u8; 2 * s_q3];
        let u16_bytes = |vals: &[u16]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        let check_err = |tag: &str, build: &dyn Fn(&mut AegonWriter)| {
            let path = std::env::temp_dir().join(format!(
                "aegon_bad_exps_{tag}_{}.aegon",
                std::process::id()
            ));
            {
                let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, b"{}", b"").unwrap();
                build(&mut wr);
                wr.finish().unwrap();
            }
            let res = WeightSource::open(&path);
            let _ = std::fs::remove_file(&path);
            assert!(res.is_err(), "expected validation failure for case '{tag}'");
        };

        // 1. Two expert tensors without blk.0.exps_map
        check_err("missing_map", &|wr| {
            wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
            wr.add_tensor("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], &p_q3).unwrap();
        });

        // 2. Duplicate (fmt, local_idx) in map
        check_err("dup_entry", &|wr| {
            wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
            wr.add_tensor("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], &p_q3).unwrap();
            let map = u16_bytes(&[
                encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
            ]);
            wr.add_tensor("blk.0.exps_map", DType::U16, &[4], &map).unwrap();
        });

        // 3. local_idx out of range
        check_err("oob_local_idx", &|wr| {
            wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
            wr.add_tensor("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], &p_q3).unwrap();
            let map = u16_bytes(&[
                encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q2G64, 2).unwrap(),
                encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
            ]);
            wr.add_tensor("blk.0.exps_map", DType::U16, &[4], &map).unwrap();
        });

        // 4. Map references absent format tensor
        check_err("absent_fmt", &|wr| {
            wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
            let map = u16_bytes(&[
                encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
            ]);
            wr.add_tensor("blk.0.exps_map", DType::U16, &[2], &map).unwrap();
        });

        // 5. Map length != sum of tensor rows
        check_err("len_mismatch", &|wr| {
            wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
            wr.add_tensor("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], &p_q3).unwrap();
            let map = u16_bytes(&[
                encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
            ]);
            wr.add_tensor("blk.0.exps_map", DType::U16, &[2], &map).unwrap();
        });

        // 6. Mismatched had_log2 between expert tensors in same layer
        check_err("mismatched_had", &|wr| {
            wr.add_tensor_with_flags("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], 6, &p_q2)
                .unwrap();
            wr.add_tensor_with_flags("blk.0.exps_q3g32", DType::Q3G32, &[2, s_q3 as u64], 0, &p_q3)
                .unwrap();
            let map = u16_bytes(&[
                encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
                encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
            ]);
            wr.add_tensor("blk.0.exps_map", DType::U16, &[4], &map).unwrap();
        });

        // 7. Map with wrong DType (F16 instead of U16)
        check_err("wrong_map_dtype", &|wr| {
            wr.add_tensor("blk.0.exps_q2g64", DType::Q2G64, &[2, s_q2 as u64], &p_q2).unwrap();
            let map = u16_bytes(&[
                encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
                encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
            ]);
            wr.add_tensor("blk.0.exps_map", DType::F16, &[2], &map).unwrap();
        });

        // 8. Map present with 0 expert tensors
        check_err("map_only", &|wr| {
            let map = u16_bytes(&[0u16, 1u16]);
            wr.add_tensor("blk.0.exps_map", DType::U16, &[2], &map).unwrap();
        });

        // 9. Wrong dtype on expert tensor (exps_q3g32 tagged as Q2G32)
        check_err("wrong_exp_dtype", &|wr| {
            wr.add_tensor("blk.0.exps_q3g32", DType::Q2G32, &[2, s_q3 as u64], &p_q3).unwrap();
        });
    }

    #[test]
    fn aegon_matrix_explicit_dtype_dispatch() {
        use crate::quant::f32_to_f16;
        let path = std::env::temp_dir().join(format!(
            "aegon_weights_dtype_dispatch_{}.aegon",
            std::process::id()
        ));
        let f32_vals = [1.25f32, -2.5, 3.0, 4.5, -0.5, 0.25, 6.0, -7.0];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f16_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect();
        let q4_bytes = vec![0u8; q4_g32_total_bytes(2, 32)];
        let q4_rp_bytes = vec![0u8; 2 * q4_row_stride_bytes(32)];
        let q8_bytes = vec![0u8; 2 * 32 + 4];
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenDense, b"{}", b"").unwrap();
            wr.add_tensor("m_f32", DType::F32, &[2, 4], &f32_bytes).unwrap();
            wr.add_tensor("m_f16", DType::F16, &[2, 4], &f16_bytes).unwrap();
            wr.add_tensor("m_q4", DType::Q4G32, &[2, 32], &q4_bytes).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[2, 32], &q4_rp_bytes).unwrap();
            wr.add_tensor("m_q8", DType::Q8G32, &[2, 32], &q8_bytes).unwrap();
            wr.add_tensor("m_u16", DType::U16, &[2, 4], &[0u8; 16]).unwrap();
            wr.add_tensor("vec_1d", DType::F32, &[4], &f32_bytes[..16]).unwrap();
            wr.finish().unwrap();
        }
        let ws = WeightSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(matches!(
            ws.matrix("m_f32").unwrap(),
            TensorView::Gguf { ggml_type: GgmlType::F32, rows: 2, cols: 4, .. }
        ));
        assert!(matches!(
            ws.matrix("m_f16").unwrap(),
            TensorView::Gguf { ggml_type: GgmlType::F16, rows: 2, cols: 4, .. }
        ));
        assert!(matches!(
            ws.matrix("m_q4").unwrap(),
            TensorView::AegonQ4Soa { rows: 2, cols: 32, .. }
        ));
        assert!(matches!(
            ws.matrix("token_embd.weight").unwrap(),
            TensorView::AegonQ4RowPacked { rows: 2, cols: 32, .. }
        ));
        assert!(ws.matrix("m_q8").is_err());
        assert!(ws.matrix("m_u16").is_err());
        assert!(ws.matrix("vec_1d").is_err());

        let mut row1 = [0.0f32; 4];
        ws.lookup_row_f32("m_f32", 1, &mut row1).unwrap();
        assert_eq!(row1, [-0.5, 0.25, 6.0, -7.0]);
        ws.lookup_row_f32("m_f16", 1, &mut row1).unwrap();
        assert_eq!(row1, [-0.5, 0.25, 6.0, -7.0]);
    }

    #[test]
    fn gqa_dense_moe_format_index_accepts_contract_and_validates() {
        use crate::config::{MoeFfnConfig, Qwen35Config};
        use crate::format::TENSOR_FLAG_EXPERT_ALIGN_4K;

        let hs = 64usize;
        let inter = 64usize;
        let num_experts = 6usize;
        let cfg = Qwen35Config {
            num_hidden_layers: 3,
            hidden_size: hs,
            intermediate_size: 128,
            vocab_size: 64,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            rotary_dim: 16,
            mrope_sections: [0, 0, 0],
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
            qk_norm: false,
            gated_attention: true,
            attention_scale: 0.25,
            conv_mix: None,
            moe: Some(MoeFfnConfig {
                num_experts,
                top_k: 2,
                expert_intermediate: inter,
                shared_intermediate: 64,
                first_moe_layer: 1,
                routed_scaling: 3.66,
                norm_eps: 1e-20,
            }),
        };
        let cfg_bytes = cfg.to_json_bytes();

        let p_q2 = ExpertDType::Q2G64.record_bytes(hs, inter);
        let p_q3 = ExpertDType::Q3G32.record_bytes(hs, inter);
        let p_q4 = ExpertDType::Q4G32.record_bytes(hs, inter);
        let s_q2 = align_up(p_q2 as u64, EXPERT_ALIGN) as usize;
        let s_q3 = align_up(p_q3 as u64, EXPERT_ALIGN) as usize;
        let s_q4 = align_up(p_q4 as u64, EXPERT_ALIGN) as usize;

        let make_padded = |payload_len: usize, stride: usize, tag: u8| -> Vec<u8> {
            let mut v = vec![0u8; stride];
            for (i, b) in v[..payload_len].iter_mut().enumerate() {
                *b = tag.wrapping_add((i % 251) as u8);
            }
            v
        };

        // Layer 1: mixed Q2_G64 (eids 0,1,3,4) + Q3_G32 (eids 2,5), 4K aligned, had_log2=6
        let mut l1_q2 = Vec::new();
        for tag in [10u8, 11, 13, 14] {
            l1_q2.extend_from_slice(&make_padded(p_q2, s_q2, tag));
        }
        let mut l1_q3 = Vec::new();
        for tag in [12u8, 15] {
            l1_q3.extend_from_slice(&make_padded(p_q3, s_q3, tag));
        }
        let l1_map_u16 = [
            encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
            encode_expert_map_entry(ExpertDType::Q2G64, 2).unwrap(),
            encode_expert_map_entry(ExpertDType::Q2G64, 3).unwrap(),
            encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
        ];
        let l1_map_bytes: Vec<u8> = l1_map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Layer 2: homogeneous Q4_G32, 4K aligned, had_log2=0
        let mut l2_q4 = Vec::new();
        for e in 0..num_experts {
            l2_q4.extend_from_slice(&make_padded(p_q4, s_q4, 40 + e as u8));
        }

        let path = std::env::temp_dir().join(format!(
            "aegon_gqa_dense_moe_idx_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg_bytes, b"").unwrap();
            wr.add_tensor_with_flags(
                "blk.1.exps_q2g64",
                DType::Q2G64,
                &[4, s_q2 as u64],
                6 | TENSOR_FLAG_EXPERT_ALIGN_4K,
                &l1_q2,
            )
            .unwrap();
            wr.add_tensor_with_flags(
                "blk.1.exps_q3g32",
                DType::Q3G32,
                &[2, s_q3 as u64],
                6 | TENSOR_FLAG_EXPERT_ALIGN_4K,
                &l1_q3,
            )
            .unwrap();
            wr.add_tensor("blk.1.exps_map", DType::U16, &[num_experts as u64], &l1_map_bytes)
                .unwrap();
            wr.add_tensor_with_flags(
                "blk.2.exps_q4g32",
                DType::Q4G32,
                &[num_experts as u64, s_q4 as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &l2_q4,
            )
            .unwrap();
            wr.finish().unwrap();
        }

        let ws = WeightSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(ws.arch(), ModelArch::GqaDense);
        assert!(!ws.has_aegon_experts(0));
        assert!(ws.has_aegon_experts(1));
        assert!(ws.has_aegon_experts(2));
        assert_eq!(ws.max_expert_bytes(), p_q4);
        assert_eq!(ws.max_expert_padded_bytes(), s_q4);
        assert_eq!(ws.layer_expert_had_log2(0), 0);
        assert_eq!(ws.layer_expert_had_log2(1), 6);
        assert_eq!(ws.layer_expert_had_log2(2), 0);
        assert_eq!(
            ws.layer_expert_dtypes(1).unwrap(),
            vec![
                ExpertDType::Q2G64,
                ExpertDType::Q2G64,
                ExpertDType::Q3G32,
                ExpertDType::Q2G64,
                ExpertDType::Q2G64,
                ExpertDType::Q3G32,
            ]
        );
        let loc_1_2 = ws.aegon_expert_location(1, 2).unwrap();
        assert!(loc_1_2.aligned_4k);
        assert_eq!(loc_1_2.file_offset % EXPERT_ALIGN, 0);
        assert_eq!(loc_1_2.payload_len, p_q3);
        assert_eq!(loc_1_2.padded_len, s_q3);
        assert_eq!(ws.expert_bytes(1, 2).unwrap(), &l1_q3[..p_q3]);
        assert_eq!(ws.expert_bytes(1, 5).unwrap(), &l1_q3[s_q3..s_q3 + p_q3]);
        assert_eq!(ws.expert_bytes(2, 3).unwrap(), &l2_q4[3 * s_q4..3 * s_q4 + p_q4]);

        // Reject expert tensor placed in dense layer 0 (< first_moe_layer)
        let bad0 = std::env::temp_dir().join(format!(
            "aegon_gqa_dense_moe_bad0_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&bad0, ArchId::GqaDense, &cfg_bytes, b"").unwrap();
            wr.add_tensor_with_flags(
                "blk.0.exps_q4g32",
                DType::Q4G32,
                &[num_experts as u64, s_q4 as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &l2_q4,
            )
            .unwrap();
            wr.finish().unwrap();
        }
        assert!(WeightSource::open(&bad0).is_err());
        let _ = std::fs::remove_file(&bad0);

        // Reject expert tensor in a dense GqaDense archive without cfg.moe
        let mut dense_cfg = cfg.clone();
        dense_cfg.moe = None;
        let bad_dense = std::env::temp_dir().join(format!(
            "aegon_gqa_dense_nomoe_bad_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&bad_dense, ArchId::GqaDense, &dense_cfg.to_json_bytes(), b"").unwrap();
            wr.add_tensor_with_flags(
                "blk.1.exps_q4g32",
                DType::Q4G32,
                &[num_experts as u64, s_q4 as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &l2_q4,
            )
            .unwrap();
            wr.finish().unwrap();
        }
        assert!(WeightSource::open(&bad_dense).is_err());
        let _ = std::fs::remove_file(&bad_dense);
    }
}
