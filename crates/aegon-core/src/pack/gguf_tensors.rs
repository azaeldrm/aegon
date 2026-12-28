use super::*;

pub(super) fn pack_gguf_f32(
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

pub(super) fn pack_gguf_q4_soa(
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

pub(super) fn pack_gguf_matrix_general(
    w: &WeightSource,
    name: &str,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let (rows, cols) = w.matrix_shape(name).map_err(PackError::Format)?;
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
    let rows_per_thr = rows.div_ceil(n_threads);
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

pub(super) fn pack_gguf_q4_rowpacked_streaming(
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
        let per_thr = take.div_ceil(n_threads);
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

pub(super) fn pack_gguf_q8_rowpacked_streaming(
    w: &WeightSource,
    name: &str,
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
    let (src, rows, cols) = PackMatSrc::open(w, name)?;
    if !cols.is_multiple_of(32) {
        return Err(PackError::Format(format!(
            "Q8_G32 requires cols % 32 == 0 for {name} (got {cols})"
        )));
    }
    let row_out_bytes = q8_row_stride_bytes(cols);
    let chunk_rows = (32 * 1024 * 1024 / row_out_bytes.max(1)).clamp(64, 131072);
    let alloc_rows = chunk_rows.min(rows.max(1));
    let n_threads = pack_thread_count();

    let tidx = writer
        .begin_streaming_tensor(name, DType::Q8G32, &[rows as u64, cols as u64])
        .map_err(PackError::Io)?;
    let mut out_buf = vec![0u8; alloc_rows * row_out_bytes];
    let mut done = 0usize;
    while done < rows {
        let take = alloc_rows.min(rows - done);
        let out_slice = &mut out_buf[..take * row_out_bytes];
        let per_thr = take.div_ceil(n_threads);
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
                        quantize_row_packed_q8_g32(&f32_row, out_row);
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
    stats.q8_row_tensors += 1;
    stats.q8_row_bytes += (rows as u64) * (row_out_bytes as u64);
    if verbose {
        eprintln!("  [{name}] {rows}x{cols} row-packed Q8_G32 done");
    }
    Ok(())
}

pub(super) fn pack_gguf_bf16_rowpacked_streaming(
    w: &WeightSource,
    name: &str,
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
    let (rows, cols) = w.matrix_shape(name).map_err(PackError::Format)?;
    let row_out_bytes = cols
        .checked_mul(2)
        .ok_or_else(|| PackError::Format(format!("{name}: row width {cols} overflow")))?;
    let total_bytes = (rows as u64)
        .checked_mul(row_out_bytes as u64)
        .ok_or_else(|| PackError::Format(format!("{name}: shape {rows}x{cols} overflow")))?;
    let tidx = writer
        .begin_streaming_tensor(name, DType::BF16, &[rows as u64, cols as u64])
        .map_err(PackError::Io)?;
    const CHUNK_BYTES: usize = 32 * 1024 * 1024;
    if let Ok(TensorView::Gguf {
        ggml_type: crate::gguf::GgmlType::BF16,
        bytes,
        ..
    }) = w.matrix(name)
    {
        if bytes.len() as u64 != total_bytes {
            return Err(PackError::Format(format!(
                "{name}: BF16 byte length {} != expected {total_bytes}",
                bytes.len()
            )));
        }
        let mut off = 0usize;
        while off < bytes.len() {
            let take = CHUNK_BYTES.min(bytes.len() - off);
            writer
                .write_tensor_chunk(tidx, &bytes[off..off + take])
                .map_err(PackError::Io)?;
            off += take;
            tracker.advance(take as u64, format!("Packing {name}"))?;
        }
    } else {
        let (src, _, _) = PackMatSrc::open(w, name)?;
        let chunk_rows = (CHUNK_BYTES / row_out_bytes.max(1)).clamp(64, 131072);
        let alloc_rows = chunk_rows.min(rows.max(1));
        let n_threads = pack_thread_count();
        let mut out_buf = vec![0u8; alloc_rows * row_out_bytes];
        let mut done = 0usize;
        while done < rows {
            let take = alloc_rows.min(rows - done);
            let out_slice = &mut out_buf[..take * row_out_bytes];
            let per_thr = take.div_ceil(n_threads);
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
                            for (c, &v) in f32_row.iter().enumerate() {
                                let b = f32_to_bf16(v).to_le_bytes();
                                out_row[c * 2] = b[0];
                                out_row[c * 2 + 1] = b[1];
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
    }
    w.release_tensor_pages(name);
    stats.bf16_tensors += 1;
    stats.bf16_bytes += total_bytes;
    if verbose {
        eprintln!("  [{name}] {rows}x{cols} row-major BF16 done");
    }
    Ok(())
}

pub(super) fn read_weight_source_matrix_f32(
    w: &WeightSource,
    name: &str,
) -> Result<(Vec<f32>, usize, usize), PackError> {
    let (src, rows, cols) = PackMatSrc::open(w, name)?;
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| PackError::Format(format!("{name}: shape {rows}x{cols} overflow")))?;
    let mut buf = vec![0.0f32; total];
    let n_threads = pack_thread_count().min(rows.max(1));
    if n_threads <= 1 || rows < 64 {
        for r in 0..rows {
            src.read_row(r, &mut buf[r * cols..(r + 1) * cols])
                .map_err(PackError::Format)?;
        }
    } else {
        let rows_per_thr = rows.div_ceil(n_threads);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            let mut rem = buf.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < rows {
                let take = rows_per_thr.min(rows - r0);
                let (chunk, next) = rem.split_at_mut(take * cols);
                let start_r = r0;
                rem = next;
                r0 += take;
                let err_ref = &first_err;
                s.spawn(move || {
                    for r in 0..take {
                        if let Err(e) =
                            src.read_row(start_r + r, &mut chunk[r * cols..(r + 1) * cols])
                        {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(PackError::Format(e));
        }
    }
    w.release_tensor_pages(name);
    Ok((buf, rows, cols))
}

pub(super) fn pack_ws_matrix_gptq(
    w: &WeightSource,
    name: &str,
    had_log2: u32,
    hinv_u: &[f32],
    num_threads: usize,
    record_trunk: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let (mut mat, rows, cols) = read_weight_source_matrix_f32(w, name)?;
    let len = write_trunk_gptq_f32(
        MatrixQuant::Q4G32,
        &mut mat,
        &[rows as u64, cols as u64],
        name,
        had_log2,
        hinv_u,
        num_threads,
        writer,
        stats,
    )?;
    if record_trunk {
        stats.record_trunk(rows, cols, len);
    }
    Ok(len)
}
