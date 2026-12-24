//! Matrix slices by weight format, and how they are uploaded.

use super::*;

/// Quantization format of a weight matrix stored inside a Vulkan storage slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MatKind {
    #[default]
    Q4G32,
    Q3G32,
    Q2G32,
    Q2G64,
}

/// Mixed-precision weight matrix slice inside a Vulkan storage slab
/// (`Q4_G32`, `Q3_G32`, `Q2_G32`, or `Q2_G64`) with optional online Hadamard rotation (`had_log2`).
#[derive(Clone, Copy, Default)]
pub struct MatSlice {
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub rows: u32,
    pub cols: u32,
    pub kind: MatKind,
    pub had_log2: u32,
}

impl MatSlice {
    #[inline]
    pub fn from_q4(m: crate::ops::Q4MatLoc) -> Self {
        Self::from_q4_with_had(m, 0)
    }

    #[inline]
    pub fn from_q4_with_had(m: crate::ops::Q4MatLoc, had_log2: u32) -> Self {
        Self {
            qs_word_off: m.qs_word_off,
            hi1_word_off: 0,
            sc_word_off: m.sc_word_off,
            rows: m.rows,
            cols: m.cols,
            kind: MatKind::Q4G32,
            had_log2,
        }
    }

    #[inline]
    pub fn needs_dp4a_quant(&self, vk: &VkContext, batch: u32) -> bool {
        match self.kind {
            MatKind::Q3G32 => vk.p_q3g32_gemm_dp4a.is_some() || vk.p_q3g32_gemm_dp4a_tiled.is_some(),
            MatKind::Q2G32 => vk.p_q2g32_trunk_gemm_dp4a.is_some() || vk.p_q2g32_gemm_dp4a_tiled.is_some(),
            MatKind::Q2G64 => vk.p_q2g64_gemm_dp4a.is_some() || vk.p_q2g64_gemm_dp4a_tiled.is_some(),
            MatKind::Q4G32 => !(batch >= 8 && vk.p_q4_gemm_f16.is_some()) && vk.p_q4_gemm_dp4a.is_some(),
        }
    }

    #[inline]
    pub fn needs_f32_gemm_input(&self, vk: &VkContext, batch: u32) -> bool {
        !self.needs_dp4a_quant(vk, batch)
    }
}

fn validate_had_log2(name: &str, had_log2: u32, cols: usize) -> Result<(), String> {
    match had_log2 {
        0 => Ok(()),
        6 | 7 => {
            let block = 1usize << had_log2;
            if cols % block != 0 {
                return Err(format!(
                    "tensor '{name}' has had_log2={had_log2} (B={block}) but cols={cols} is not divisible by {block}"
                ));
            }
            Ok(())
        }
        _ => Err(format!("unsupported had_log2={had_log2} on tensor '{name}'")),
    }
}

/// Pack a 2D weight matrix into a `SlabBuilder` in its native `.aegon` SoA format
/// (`Q2_G64`, `Q2_G32`, `Q3_G32`, or `Q4_G32`), preserving its `had_log2` rotation flag.
pub fn push_matrix_auto(
    sb: &mut crate::ops::SlabBuilder,
    weights: &aegon_core::weights::WeightSource,
    name: &str,
) -> Result<MatSlice, String> {
    let had_log2 = weights.hadamard_log2(name);
    if weights.is_q2_g64(name) {
        let aligned = aegon_core::format::align_up(
            sb.data.len() as u64,
            aegon_core::format::DATA_ALIGN,
        ) as usize;
        sb.data.resize(aligned, 0);
        let start = sb.data.len();
        let sz = weights.q2_g64_soa_size_bytes(name)?;
        sb.data.resize(start + sz, 0);
        let (rows, cols) = weights.write_matrix_as_q2_g64_soa(name, &mut sb.data[start..start + sz])?;
        validate_had_log2(name, had_log2, cols)?;
        let sc_off = start + aegon_core::quant::q2_g64_scales_offset(rows, cols);
        Ok(MatSlice {
            qs_word_off: (start / 4) as u32,
            hi1_word_off: 0,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
            kind: MatKind::Q2G64,
            had_log2,
        })
    } else if weights.is_q2_g32(name) {
        let aligned = aegon_core::format::align_up(
            sb.data.len() as u64,
            aegon_core::format::DATA_ALIGN,
        ) as usize;
        sb.data.resize(aligned, 0);
        let start = sb.data.len();
        let sz = weights.q2_g32_soa_size_bytes(name)?;
        sb.data.resize(start + sz, 0);
        let (rows, cols) = weights.write_matrix_as_q2_g32_soa(name, &mut sb.data[start..start + sz])?;
        validate_had_log2(name, had_log2, cols)?;
        let sc_off = start + aegon_core::quant::q2_g32_scales_offset(rows, cols);
        Ok(MatSlice {
            qs_word_off: (start / 4) as u32,
            hi1_word_off: 0,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
            kind: MatKind::Q2G32,
            had_log2,
        })
    } else if weights.is_q3_g32(name) {
        let aligned = aegon_core::format::align_up(
            sb.data.len() as u64,
            aegon_core::format::DATA_ALIGN,
        ) as usize;
        sb.data.resize(aligned, 0);
        let start = sb.data.len();
        let sz = weights.q3_soa_size_bytes(name)?;
        sb.data.resize(start + sz, 0);
        let (rows, cols) = weights.write_matrix_as_q3_soa(name, &mut sb.data[start..start + sz])?;
        validate_had_log2(name, had_log2, cols)?;
        let hi1_off = start + aegon_core::quant::q3_g32_hi1_offset(rows, cols);
        let sc_off = start + aegon_core::quant::q3_g32_scales_offset(rows, cols);
        Ok(MatSlice {
            qs_word_off: (start / 4) as u32,
            hi1_word_off: (hi1_off / 4) as u32,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
            kind: MatKind::Q3G32,
            had_log2,
        })
    } else {
        let loc = sb.push_q4_matrix(weights, name)?;
        validate_had_log2(name, had_log2, loc.cols as usize)?;
        Ok(MatSlice::from_q4_with_had(loc, had_log2))
    }
}

/// One row-slice chunk of a large `lm_head` matrix (`Q4_G32`, `Q3_G32`, `Q2_G32`, or `Q2_G64`),
/// kept strictly <= 112 MiB so every Vulkan storage buffer obeys Adreno/Mali `maxStorageBufferRange = 128 MiB`.
pub struct MixedLmHeadChunk {
    pub slab: VkBuf,
    pub mat: MatSlice,
    pub row_start: u32,
}

pub fn build_lm_head_chunks_auto(
    vk: &VkContext,
    weights: &aegon_core::weights::WeightSource,
    name: &str,
) -> Result<Vec<MixedLmHeadChunk>, String> {
    const MAX_CHUNK_BYTES: usize = 112 * 1024 * 1024;
    let had_log2 = weights.hadamard_log2(name);
    if weights.is_q2_g64(name) {
        let view = weights.matrix(name)?;
        let (bytes, total_rows, cols) = match view {
            aegon_core::weights::TensorView::AegonQ2G64Soa { bytes, rows, cols } => (bytes, rows, cols),
            _ => return Err(format!("expected Q2_G64 SoA tensor for '{name}'")),
        };
        validate_had_log2(name, had_log2, cols)?;
        let q_stride = cols / 4;
        let sc_stride = (cols / 64) * 2;
        let src_sc_off = aegon_core::quant::q2_g64_scales_offset(total_rows, cols);
        let max_rows = ((MAX_CHUNK_BYTES / (q_stride + sc_stride).max(1)) & !15usize).max(16);
        let mut chunks = Vec::new();
        let mut row_start = 0usize;
        while row_start < total_rows {
            let row_count = max_rows.min(total_rows - row_start);
            let dst_sc = aegon_core::quant::q2_g64_scales_offset(row_count, cols);
            let total = aegon_core::quant::q2_g64_total_bytes(row_count, cols);
            let mut sb = crate::ops::SlabBuilder::new();
            sb.data.resize(total, 0);
            sb.data[..row_count * q_stride]
                .copy_from_slice(&bytes[row_start * q_stride..(row_start + row_count) * q_stride]);
            sb.data[dst_sc..dst_sc + row_count * sc_stride].copy_from_slice(
                &bytes[src_sc_off + row_start * sc_stride..src_sc_off + (row_start + row_count) * sc_stride],
            );
            let slab = sb.upload(vk)?;
            chunks.push(MixedLmHeadChunk {
                slab,
                mat: MatSlice {
                    qs_word_off: 0,
                    hi1_word_off: 0,
                    sc_word_off: (dst_sc / 4) as u32,
                    rows: row_count as u32,
                    cols: cols as u32,
                    kind: MatKind::Q2G64,
                    had_log2,
                },
                row_start: row_start as u32,
            });
            row_start += row_count;
        }
        return Ok(chunks);
    }
    if weights.is_q2_g32(name) {
        let view = weights.matrix(name)?;
        let (bytes, total_rows, cols) = match view {
            aegon_core::weights::TensorView::AegonQ2G32Soa { bytes, rows, cols } => (bytes, rows, cols),
            _ => return Err(format!("expected Q2_G32 SoA tensor for '{name}'")),
        };
        validate_had_log2(name, had_log2, cols)?;
        let q_stride = cols / 4;
        let sc_stride = (cols / 32) * 2;
        let src_sc_off = aegon_core::quant::q2_g32_scales_offset(total_rows, cols);
        let max_rows = ((MAX_CHUNK_BYTES / (q_stride + sc_stride).max(1)) & !15usize).max(16);
        let mut chunks = Vec::new();
        let mut row_start = 0usize;
        while row_start < total_rows {
            let row_count = max_rows.min(total_rows - row_start);
            let dst_sc = aegon_core::quant::q2_g32_scales_offset(row_count, cols);
            let total = aegon_core::quant::q2_g32_total_bytes(row_count, cols);
            let mut sb = crate::ops::SlabBuilder::new();
            sb.data.resize(total, 0);
            sb.data[..row_count * q_stride]
                .copy_from_slice(&bytes[row_start * q_stride..(row_start + row_count) * q_stride]);
            sb.data[dst_sc..dst_sc + row_count * sc_stride].copy_from_slice(
                &bytes[src_sc_off + row_start * sc_stride..src_sc_off + (row_start + row_count) * sc_stride],
            );
            let slab = sb.upload(vk)?;
            chunks.push(MixedLmHeadChunk {
                slab,
                mat: MatSlice {
                    qs_word_off: 0,
                    hi1_word_off: 0,
                    sc_word_off: (dst_sc / 4) as u32,
                    rows: row_count as u32,
                    cols: cols as u32,
                    kind: MatKind::Q2G32,
                    had_log2,
                },
                row_start: row_start as u32,
            });
            row_start += row_count;
        }
        return Ok(chunks);
    }
    if !weights.is_q3_g32(name) {
        let q4_chunks = crate::ops::build_lm_head_chunks(vk, weights, name)?;
        if let Some(first) = q4_chunks.first() {
            validate_had_log2(name, had_log2, first.mat.cols as usize)?;
        }
        return Ok(q4_chunks
            .into_iter()
            .map(|c| MixedLmHeadChunk {
                slab: c.slab,
                mat: MatSlice::from_q4_with_had(c.mat, had_log2),
                row_start: c.row_start,
            })
            .collect());
    }
    let view = weights.matrix(name)?;
    let (bytes, total_rows, cols) = match view {
        aegon_core::weights::TensorView::AegonQ3Soa { bytes, rows, cols } => (bytes, rows, cols),
        _ => return Err(format!("expected Q3_G32 SoA tensor for '{name}'")),
    };
    validate_had_log2(name, had_log2, cols)?;
    let lo2_stride = cols / 4;
    let hi1_stride = cols / 8;
    let sc_stride = (cols / 32) * 2;
    let src_hi1_off = aegon_core::quant::q3_g32_hi1_offset(total_rows, cols);
    let src_sc_off = aegon_core::quant::q3_g32_scales_offset(total_rows, cols);
    let bytes_per_row = lo2_stride + hi1_stride + sc_stride;
    let max_rows = ((MAX_CHUNK_BYTES / bytes_per_row.max(1)) & !15usize).max(16);

    let mut chunks = Vec::new();
    let mut row_start = 0usize;
    while row_start < total_rows {
        let row_count = max_rows.min(total_rows - row_start);
        let dst_hi1 = aegon_core::quant::q3_g32_hi1_offset(row_count, cols);
        let dst_sc = aegon_core::quant::q3_g32_scales_offset(row_count, cols);
        let total = aegon_core::quant::q3_g32_total_bytes(row_count, cols);
        let mut sb = crate::ops::SlabBuilder::new();
        sb.data.resize(total, 0);
        sb.data[..row_count * lo2_stride]
            .copy_from_slice(&bytes[row_start * lo2_stride..(row_start + row_count) * lo2_stride]);
        sb.data[dst_hi1..dst_hi1 + row_count * hi1_stride].copy_from_slice(
            &bytes[src_hi1_off + row_start * hi1_stride..src_hi1_off + (row_start + row_count) * hi1_stride],
        );
        sb.data[dst_sc..dst_sc + row_count * sc_stride].copy_from_slice(
            &bytes[src_sc_off + row_start * sc_stride..src_sc_off + (row_start + row_count) * sc_stride],
        );
        let slab = sb.upload(vk)?;
        chunks.push(MixedLmHeadChunk {
            slab,
            mat: MatSlice {
                qs_word_off: 0,
                hi1_word_off: (dst_hi1 / 4) as u32,
                sc_word_off: (dst_sc / 4) as u32,
                rows: row_count as u32,
                cols: cols as u32,
                kind: MatKind::Q3G32,
                had_log2,
            },
            row_start: row_start as u32,
        });
        row_start += row_count;
    }
    Ok(chunks)
}
