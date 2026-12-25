use super::*;
use crate::gptq::{gptq_quantize_q2, gptq_quantize_q3_g32, gptq_quantize_q4_g32_mse_parallel};
use crate::quant::hadamard_rotate_rows;

struct PlaneLayout {
    planes: Vec<(usize, usize)>,
    total: usize,
}

fn plane_layout(quant: MatrixQuant, rows: usize, cols: usize) -> PlaneLayout {
    match quant {
        MatrixQuant::Q3G32 => PlaneLayout {
            planes: vec![
                (0, cols / 4),
                (q3_g32_hi1_offset(rows, cols), cols / 8),
                (q3_g32_scales_offset(rows, cols), (cols / 32) * 2),
            ],
            total: q3_g32_total_bytes(rows, cols),
        },
        MatrixQuant::Q2G32 => PlaneLayout {
            planes: vec![(0, cols / 4), (q2_g32_scales_offset(rows, cols), (cols / 32) * 2)],
            total: q2_g32_total_bytes(rows, cols),
        },
        MatrixQuant::Q2G64 => PlaneLayout {
            planes: vec![(0, cols / 4), (q2_g64_scales_offset(rows, cols), (cols / 64) * 2)],
            total: q2_g64_total_bytes(rows, cols),
        },
        MatrixQuant::Q4G32 => PlaneLayout {
            planes: vec![(0, cols / 2), (q4_g32_scales_offset(rows, cols), (cols / 32) * 2)],
            total: q4_g32_total_bytes(rows, cols),
        },
        MatrixQuant::Bf16 => PlaneLayout { planes: Vec::new(), total: rows * cols * 2 },
    }
}

fn quantize_chunk(quant: MatrixQuant, w: &mut [f32], rows: usize, cols: usize, hinv_u: &[f32]) -> Vec<u8> {
    let mut dst = vec![0u8; plane_layout(quant, rows, cols).total];
    match quant {
        MatrixQuant::Q3G32 => {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            gptq_quantize_q3_g32(w, rows, cols, hinv_u, &mut dst, hi1_off, sc_off, None);
        }
        MatrixQuant::Q2G32 => {
            let sc_off = q2_g32_scales_offset(rows, cols);
            gptq_quantize_q2(w, rows, cols, hinv_u, false, &mut dst, sc_off, None);
        }
        MatrixQuant::Q2G64 => {
            let sc_off = q2_g64_scales_offset(rows, cols);
            gptq_quantize_q2(w, rows, cols, hinv_u, true, &mut dst, sc_off, None);
        }
        MatrixQuant::Q4G32 => {
            let sc_off = q4_g32_scales_offset(rows, cols);
            gptq_quantize_q4_g32_mse_parallel(w, rows, cols, hinv_u, &mut dst, sc_off, 1);
        }
        MatrixQuant::Bf16 => unreachable!("bf16 is rejected before quantization"),
    }
    dst
}

pub(super) fn gptq_quantize_trunk_f32(
    quant: MatrixQuant,
    w: &mut [f32],
    rows: usize,
    cols: usize,
    had_log2: u32,
    hinv_u: &[f32],
    num_threads: usize,
) -> Result<Vec<u8>, PackError> {
    if quant == MatrixQuant::Bf16 {
        return Err(PackError::InvalidArg("trunk GPTQ cannot produce bf16 tensors".into()));
    }
    if w.len() != rows * cols {
        return Err(PackError::Format(format!(
            "trunk GPTQ weight len {} != rows*cols {}",
            w.len(),
            rows * cols
        )));
    }
    if hinv_u.len() != cols * cols {
        return Err(PackError::Format(format!(
            "trunk GPTQ hinv_u len {} != cols*cols {}",
            hinv_u.len(),
            cols * cols
        )));
    }
    let group = if quant == MatrixQuant::Q2G64 { 64 } else { 32 };
    if !cols.is_multiple_of(group) {
        return Err(PackError::Format(format!(
            "trunk GPTQ cols={cols} not a multiple of group {group}"
        )));
    }
    if had_log2 > 0 {
        if had_log2 != 6 && had_log2 != 7 {
            return Err(PackError::InvalidArg(format!(
                "unsupported trunk had_log2={had_log2} (expected 0, 6, or 7)"
            )));
        }
        if !cols.is_multiple_of(1usize << had_log2) {
            return Err(PackError::Format(format!(
                "trunk had_log2={had_log2} requires cols % {} == 0 (got {cols})",
                1usize << had_log2
            )));
        }
        hadamard_rotate_rows(w, rows, cols, had_log2);
    }
    if quant == MatrixQuant::Q4G32 {
        let sc_off = q4_g32_scales_offset(rows, cols);
        let mut dst = vec![0u8; q4_g32_total_bytes(rows, cols)];
        gptq_quantize_q4_g32_mse_parallel(w, rows, cols, hinv_u, &mut dst, sc_off, num_threads);
        return Ok(dst);
    }
    let layout = plane_layout(quant, rows, cols);
    let mut out = vec![0u8; layout.total];
    let n_thr = num_threads.clamp(1, rows.max(1));
    let rows_per = if n_thr == 1 || rows < 64 { rows.max(1) } else { rows.div_ceil(n_thr) };
    let chunks: Vec<(usize, usize, Vec<u8>)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut w_rem: &mut [f32] = w;
        let mut r0 = 0usize;
        while r0 < rows {
            let take = rows_per.min(rows - r0);
            let (wc, wn) = std::mem::take(&mut w_rem).split_at_mut(take * cols);
            w_rem = wn;
            let start = r0;
            handles.push(s.spawn(move || (start, take, quantize_chunk(quant, wc, take, cols, hinv_u))));
            r0 += take;
        }
        handles.into_iter().map(|h| h.join().expect("trunk GPTQ worker panicked")).collect()
    });
    for (start, take, buf) in chunks {
        let local = plane_layout(quant, take, cols);
        for ((dst_off, stride), (src_off, _)) in layout.planes.iter().zip(local.planes.iter()) {
            let n = take * stride;
            out[dst_off + start * stride..dst_off + start * stride + n]
                .copy_from_slice(&buf[*src_off..src_off + n]);
        }
    }
    Ok(out)
}

pub(super) fn record_quant_stats(stats: &mut PackStats, quant: MatrixQuant, bytes: u64, had_log2: u32) {
    match quant {
        MatrixQuant::Q4G32 => {
            stats.q4_soa_tensors += 1;
            stats.q4_soa_bytes += bytes;
        }
        MatrixQuant::Q3G32 => {
            stats.q3_tensors += 1;
            stats.q3_bytes += bytes;
        }
        MatrixQuant::Q2G32 => {
            stats.q2_g32_tensors += 1;
            stats.q2_g32_bytes += bytes;
        }
        MatrixQuant::Q2G64 => {
            stats.q2_g64_tensors += 1;
            stats.q2_g64_bytes += bytes;
        }
        MatrixQuant::Bf16 => {
            stats.bf16_tensors += 1;
            stats.bf16_bytes += bytes;
        }
    }
    if had_log2 > 0 {
        stats.rotated_tensors += 1;
    }
}

pub(super) fn write_trunk_gptq_f32(
    quant: MatrixQuant,
    w: &mut [f32],
    shape: &[u64],
    dst_name: &str,
    had_log2: u32,
    hinv_u: &[f32],
    num_threads: usize,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    if shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {dst_name}")));
    }
    let rows = shape[0] as usize;
    let cols = shape[1] as usize;
    let out = gptq_quantize_trunk_f32(quant, w, rows, cols, had_log2, hinv_u, num_threads)
        .map_err(|e| match e {
            PackError::Format(m) => PackError::Format(format!("{dst_name}: {m}")),
            PackError::InvalidArg(m) => PackError::InvalidArg(format!("{dst_name}: {m}")),
            other => other,
        })?;
    let len = out.len() as u64;
    record_quant_stats(stats, quant, len, had_log2);
    writer
        .add_tensor_with_flags(dst_name, matrix_quant_to_dtype(quant), shape, had_log2, &out)
        .map_err(PackError::Io)?;
    Ok(len)
}

pub(super) fn pack_gptq_tensor_info(
    quant: MatrixQuant,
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
    if quant == MatrixQuant::Q4G32 {
        return pack_q4_gptq_tensor_info(
            st, src_name, info, dst_name, had_log2, hinv_u, num_threads, writer, stats,
        );
    }
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    st.read_exact(&mut raw).map_err(|e| PackError::Io(e.to_string()))?;
    let mut w = vec![0.0f32; rows * cols];
    decode_raw_to_f32(&raw, info.dtype.as_str(), &mut w)
        .map_err(|e| PackError::Format(format!("{src_name}: {e}")))?;
    drop(raw);
    write_trunk_gptq_f32(
        quant, &mut w, &info.shape, dst_name, had_log2, hinv_u, num_threads, writer, stats,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(cols: usize) -> Vec<f32> {
        let mut u = vec![0.0f32; cols * cols];
        for i in 0..cols {
            u[i * cols + i] = 1.0;
        }
        u
    }

    #[test]
    fn trunk_gptq_parallel_matches_single_thread_for_every_format() {
        let rows = 200;
        let cols = 128;
        let base: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.37).sin() + (i as f32 * 0.011).cos()) * 0.05)
            .collect();
        let u = identity(cols);
        for quant in [MatrixQuant::Q4G32, MatrixQuant::Q3G32, MatrixQuant::Q2G32, MatrixQuant::Q2G64] {
            let mut w1 = base.clone();
            let mut w8 = base.clone();
            let one = gptq_quantize_trunk_f32(quant, &mut w1, rows, cols, 6, &u, 1).unwrap();
            let many = gptq_quantize_trunk_f32(quant, &mut w8, rows, cols, 6, &u, 8).unwrap();
            assert_eq!(one.len(), plane_layout(quant, rows, cols).total);
            assert_eq!(one, many, "{quant:?} differs across thread counts");
        }
    }

    #[test]
    fn trunk_gptq_rejects_bf16_and_bad_shapes() {
        let u = identity(64);
        let mut w = vec![0.0f32; 64 * 64];
        assert!(gptq_quantize_trunk_f32(MatrixQuant::Bf16, &mut w, 64, 64, 0, &u, 1).is_err());
        assert!(gptq_quantize_trunk_f32(MatrixQuant::Q4G32, &mut w, 64, 64, 7, &u, 1).is_err());
        assert!(gptq_quantize_trunk_f32(MatrixQuant::Q4G32, &mut w[..64], 64, 64, 0, &u, 1).is_err());
    }
}
