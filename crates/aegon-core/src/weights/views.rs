use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AegonExpertLocation {
    pub file_offset: u64,
    pub payload_len: usize,
    pub padded_len: usize,
    pub aligned_4k: bool,
}

pub(super) fn aegon_expert_slice_and_loc<'a>(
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
    let aligned_4k = file_offset.is_multiple_of(EXPERT_ALIGN) && (stride as u64).is_multiple_of(EXPERT_ALIGN);
    let loc = AegonExpertLocation {
        file_offset,
        payload_len,
        padded_len: stride,
        aligned_4k,
    };
    Ok((&bytes[rel_start..rel_start + payload_len], loc))
}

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
pub(super) fn madvise_random_interior(ptr: *const u8, len: usize) -> bool {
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
pub(super) fn madvise_random_interior(_ptr: *const u8, _len: usize) -> bool {
    false
}

#[derive(Clone, Copy)]
pub enum TensorView<'a> {
    AegonQ4Soa { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ4RowPacked { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ8RowPacked { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ3Soa { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ2G32Soa { bytes: &'a [u8], rows: usize, cols: usize },
    AegonQ2G64Soa { bytes: &'a [u8], rows: usize, cols: usize },
    AegonFitq { bytes: &'a [u8], rows: usize, cols: usize },
    Gguf { ggml_type: GgmlType, bytes: &'a [u8], rows: usize, cols: usize },
}

pub(super) fn dequantize_view_row(view: TensorView<'_>, r: usize, dst: &mut [f32]) -> Result<(), String> {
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
        TensorView::AegonQ8RowPacked { bytes, cols, .. } => {
            let stride = q8_row_stride_bytes(cols);
            dequantize_row_packed_q8_g32(&bytes[r * stride..(r + 1) * stride], dst);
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
        TensorView::AegonFitq { .. } => {
            Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into())
        }
        TensorView::Gguf { ggml_type, bytes, cols, .. } => {
            let stride = ggml_type.row_bytes(cols)?;
            dequantize_gguf_row(ggml_type, &bytes[r * stride..(r + 1) * stride], dst)
        }
    }
}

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

#[cfg(target_os = "linux")]
pub(super) fn madvise_dontneed_interior(ptr: *const u8, len: usize) -> bool {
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
pub(super) fn madvise_dontneed_interior(_ptr: *const u8, _len: usize) -> bool {
    false
}
