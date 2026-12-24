//! Writing one tensor from safetensors: BF16, Q3, Q4 (plain, GPTQ, row-packed) and general matrices.

use super::*;

pub(super) fn pack_bf16_streaming_info(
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

pub(super) fn pack_f32_tensor_info(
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

pub(super) fn pack_f32_tensor(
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

pub(super) fn pack_q4_soa_tensor_info(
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

pub(super) fn pack_q4_soa_tensor(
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
pub(super) fn pack_q4_gptq_tensor_info(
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

pub(super) fn pack_st_matrix_general_info(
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

pub(super) fn pack_st_matrix_general(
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
pub(super) fn pack_q4_rowpacked_streaming_info(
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

pub(super) fn pack_q4_rowpacked_streaming(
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
