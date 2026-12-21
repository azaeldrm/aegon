//! Unified zero-copy weight source supporting both native `.gguf` (HuggingFace/Unsloth)
//! and `.aegon` v1 containers transparently via magic-byte detection.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use crate::config::{Gemma4Config, LayerType, ModelArch, Qwen35Config, Qwen4MoeConfig};
pub use crate::format::{ExpertDType, decode_expert_map_entry, encode_expert_map_entry};
use crate::format::{AEGON_MAGIC, AegonFile, ArchId, DATA_ALIGN, DType, EXPERT_ALIGN, align_up};
use crate::gguf::{GGUF_MAGIC, GgmlType, GgufFile, GgufValue};
use crate::gguf_quant::dequantize_gguf_row;
use crate::quant::{
    dequantize_row_packed_q4_g32, dequantize_row_q2_g32, dequantize_row_q2_g64,
    dequantize_row_q3_g32_bytes, dequantize_row_q4_g32, q2_g32_scales_offset, q2_g32_total_bytes,
    q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes,
    quantize_row_q2_g32_mse, quantize_row_q2_g64, quantize_row_q3_g32, quantize_row_q4_g32,
    quantize_row_q4_g32_mse,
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
    pub fn open(path: &Path) -> Result<Self, String> {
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
        }
    }

    pub fn has_tensor(&self, logical_name: &str) -> bool {
        match self {
            Self::Aegon(f) => f.tensor(logical_name).is_ok(),
            Self::Gguf(g) => g.has_tensor(&Self::map_to_gguf_name(logical_name)),
        }
    }

    pub fn load_gemma4_config(&self) -> Result<Gemma4Config, String> {
        match self {
            Self::Aegon(f) => Gemma4Config::from_json_bytes(f.config_bytes()),
            Self::Gguf(g) => gemma4_config_from_gguf(g),
        }
    }

    pub fn load_qwen35_config(&self) -> Result<Qwen35Config, String> {
        match self {
            Self::Gguf(g) => qwen35_config_from_gguf(g),
            Self::Aegon(f) => Qwen35Config::from_json_bytes(f.config_bytes()),
        }
    }

    pub fn load_qwen4_moe_config(&self) -> Result<Qwen4MoeConfig, String> {
        match self {
            Self::Gguf(g) => qwen4_moe_config_from_gguf(g),
            Self::Aegon(f) => Qwen4MoeConfig::from_json_bytes(f.config_bytes()),
        }
    }

    /// Path of the underlying `.aegon` file, if this `WeightSource` is backed by an `.aegon` archive.
    pub fn aegon_file_path(&self) -> Option<&Path> {
        match self {
            Self::Aegon(f) => Some(f.path()),
            Self::Gguf(_) => None,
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
            Self::Gguf(_) => Err("not an .aegon Q2_G32 expert archive".into()),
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
            Self::Gguf(_) => Err("not an .aegon Q2_G64 expert archive".into()),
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
            Self::Gguf(_) => Err("not an .aegon Q3_G32 expert archive".into()),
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
            Self::Gguf(_) => Err("not an .aegon Q2_G32 expert archive".into()),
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
            Self::Gguf(_) => Err("not an .aegon Q2_G64 expert archive".into()),
        }
    }

    /// Returns true if `layer` has `.aegon` packed MoE expert tensors (homogeneous or mixed).
    pub fn has_aegon_experts(&self, layer: usize) -> bool {
        match self {
            Self::Aegon(f) => f.moe_experts.contains_key(&layer),
            Self::Gguf(_) => false,
        }
    }

    /// Returns the Hadamard `log2(block_size)` shared by all `.aegon` expert tensors of `layer`
    /// (`0` if unrotated, GGUF, or no expert tensors in `layer`).
    pub fn layer_expert_had_log2(&self, layer: usize) -> u32 {
        match self {
            Self::Aegon(f) => f.moe_experts.get(&layer).map(|t| t.had_log2).unwrap_or(0),
            Self::Gguf(_) => 0,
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
            Self::Gguf(_) => Err("expert_io_location is only supported for .aegon archives".into()),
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
            Self::Gguf(_) => Err("expert_bytes is only supported for .aegon archives".into()),
        }
    }

    /// Maximum expert payload byte length across all layers and experts in an `.aegon` archive
    /// (`0` if the archive has no `.aegon` MoE experts or is a GGUF file).
    pub fn max_expert_bytes(&self) -> usize {
        match self {
            Self::Aegon(f) => f.max_expert_bytes,
            Self::Gguf(_) => 0,
        }
    }

    /// Maximum on-disk padded expert stride across all layers and experts in an `.aegon` archive
    /// (`>= max_expert_bytes()`, 4 KiB-multiple when `TENSOR_FLAG_EXPERT_ALIGN_4K` is set).
    pub fn max_expert_padded_bytes(&self) -> usize {
        match self {
            Self::Aegon(f) => f.max_expert_padded_bytes,
            Self::Gguf(_) => 0,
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
            Self::Gguf(_) => Err("layer_expert_dtypes is only supported for .aegon archives".into()),
        }
    }

    pub fn load_tokenizer(&self) -> Result<AegonTokenizer, String> {
        match self {
            Self::Aegon(f) => AegonTokenizer::from_bytes(f.tokenizer_bytes()),
            Self::Gguf(g) => g.build_tokenizer(),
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
        }
    }

    /// Read a 1D F32 vector (norms, layer_scalar) from either `.aegon` or `.gguf`.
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
        }
    }

    /// Returns the Hadamard rotation `log2(block_size)` for `name` (0 for GGUF / unrotated / missing).
    pub fn hadamard_log2(&self, name: &str) -> u32 {
        match self {
            Self::Aegon(f) => f.tensor(name).map(|(e, _)| e.had_log2()).unwrap_or(0),
            Self::Gguf(_) => 0,
        }
    }

    /// Returns true when the tensor exists in an `.aegon` archive with `DType::Q3G32`.
    pub fn is_q3_g32(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q3G32)
                .unwrap_or(false),
            Self::Gguf(_) => false,
        }
    }

    /// Returns true when the tensor exists in an `.aegon` archive with `DType::Q2G32`.
    pub fn is_q2_g32(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q2G32)
                .unwrap_or(false),
            Self::Gguf(_) => false,
        }
    }

    /// Returns true when the tensor exists in an `.aegon` archive with `DType::Q2G64`.
    pub fn is_q2_g64(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q2G64)
                .unwrap_or(false),
            Self::Gguf(_) => false,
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

    /// Dequantize a single row `row_idx` of a 2D embedding/PLE table into `dst[0..cols]`.
    pub fn lookup_row_f32(&self, logical_name: &str, row_idx: usize, dst: &mut [f32]) -> Result<(), String> {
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
}
