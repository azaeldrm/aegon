//! Reordered attention heads, and expert tensors from Hugging Face checkpoints.

use super::*;

/// Permutation of head dimensions for LFM3 full-attention partial RoPE:
/// maps source `[0..r_half, half..half+r_half, r_half..half, half+r_half..head_dim]` to `[0..head_dim]`
/// so Aegon's prefix partial RoPE `(d, d + rotary_dim/2)` with `theta^(rotary_dim/head_dim)` is exact.
pub(super) fn lfm3_rope_reorder_perm(head_dim: usize, rotary_dim: usize) -> Vec<usize> {
    let half = head_dim / 2;
    let r_half = rotary_dim / 2;
    let mut perm = Vec::with_capacity(head_dim);
    for d in 0..r_half {
        perm.push(d);
    }
    for d in half..half + r_half {
        perm.push(d);
    }
    for d in r_half..half {
        perm.push(d);
    }
    for d in half + r_half..head_dim {
        perm.push(d);
    }
    perm
}

pub(super) fn pack_f32_permuted_info(
    st: &mut File,
    info: &StTensorInfo,
    perm: &[usize],
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let vals = read_tensor_f32(st, info)?;
    if vals.len() != perm.len() {
        return Err(PackError::Format(format!(
            "permuted F32 tensor '{dst_name}' len {} != perm len {}",
            vals.len(),
            perm.len()
        )));
    }
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &src_idx in perm {
        bytes.extend_from_slice(&vals[src_idx].to_le_bytes());
    }
    let len = bytes.len() as u64;
    stats.f32_tensors += 1;
    stats.f32_bytes += len;
    writer
        .add_tensor(dst_name, DType::F32, &info.shape, &bytes)
        .map_err(PackError::Io)?;
    Ok(len)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_st_matrix_reordered_heads_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    head_dim: usize,
    perm: &[usize],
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
    if rows % head_dim != 0 || perm.len() != head_dim {
        return Err(PackError::Format(format!(
            "cannot reorder heads for '{src_name}': rows={rows} head_dim={head_dim}"
        )));
    }
    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    st.read_exact(&mut raw)
        .map_err(|e| PackError::Io(e.to_string()))?;

    let row_bytes = cols * elem_size(&info.dtype);
    let mut reordered = vec![0u8; n_bytes];
    let n_heads = rows / head_dim;
    for h in 0..n_heads {
        for (dst_d, &src_d) in perm.iter().enumerate() {
            let sr = h * head_dim + src_d;
            let dr = h * head_dim + dst_d;
            reordered[dr * row_bytes..(dr + 1) * row_bytes]
                .copy_from_slice(&raw[sr * row_bytes..(sr + 1) * row_bytes]);
        }
    }

    let dtype = matrix_quant_to_dtype(quant);
    let total_bytes = quant_total_bytes(quant, rows, cols) as usize;
    let mut out = vec![0u8; total_bytes];
    encode_st_matrix_into(
        &reordered,
        &info.dtype,
        rows,
        cols,
        quant,
        had_log2,
        use_mse_q4,
        &mut out,
    )
    .map_err(PackError::Format)?;

    writer
        .add_tensor_with_flags(dst_name, dtype, &[rows as u64, cols as u64], had_log2, &out)
        .map_err(PackError::Io)?;
    let len = out.len() as u64;
    match quant {
        MatrixQuant::Bf16 => {
            stats.bf16_tensors += 1;
            stats.bf16_bytes += len;
        }
        MatrixQuant::Q4G32 => {
            stats.q4_soa_tensors += 1;
            stats.q4_soa_bytes += len;
        }
        MatrixQuant::Q3G32 => {
            stats.q3_tensors += 1;
            stats.q3_bytes += len;
        }
        MatrixQuant::Q2G32 => {
            stats.q2_g32_tensors += 1;
            stats.q2_g32_bytes += len;
        }
        MatrixQuant::Q2G64 => {
            stats.q2_g64_tensors += 1;
            stats.q2_g64_bytes += len;
        }
    }
    if had_log2 > 0 {
        stats.rotated_tensors += 1;
    }
    stats.record_trunk(rows, cols, len);
    Ok(len)
}

pub(super) fn moe_expert_quant_and_had(
    profile: PackProfile,
    eff_had: u32,
    layer: usize,
    num_layers: usize,
    moe: &MoeFfnConfig,
    hidden_size: usize,
) -> (MatrixQuant, u32) {
    match profile {
        PackProfile::Bf16 => (MatrixQuant::Bf16, 0),
        PackProfile::Q4 => (MatrixQuant::Q4G32, 0),
        PackProfile::Q3M => {
            let is_edge = layer < moe.first_moe_layer + 2 || layer + 2 >= num_layers;
            if is_edge {
                (MatrixQuant::Q4G32, 0)
            } else {
                (MatrixQuant::Q3G32, 0)
            }
        }
        PackProfile::Q3S => (MatrixQuant::Q3G32, 0),
        PackProfile::Q2M => {
            let had = if eff_had > 0 {
                let blk = 1usize << eff_had;
                if hidden_size % blk == 0 && moe.expert_intermediate % blk == 0 {
                    eff_had
                } else {
                    0
                }
            } else {
                0
            };
            (MatrixQuant::Q2G32, had)
        }
    }
}

pub(super) fn matrix_quant_to_dtype(quant: MatrixQuant) -> DType {
    match quant {
        MatrixQuant::Bf16 => DType::BF16,
        MatrixQuant::Q4G32 => DType::Q4G32,
        MatrixQuant::Q3G32 => DType::Q3G32,
        MatrixQuant::Q2G32 => DType::Q2G32,
        MatrixQuant::Q2G64 => DType::Q2G64,
    }
}

fn encode_st_matrix_into(
    raw: &[u8],
    src_dtype: &str,
    rows: usize,
    cols: usize,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    dst: &mut [u8],
) -> Result<(), String> {
    if had_log2 > 0 {
        let blk = 1usize << had_log2;
        if cols % blk != 0 {
            return Err(format!("had_log2={had_log2} requires cols % {blk} == 0 (got {cols})"));
        }
    }
    let row_raw_bytes = cols * elem_size(src_dtype);
    match quant {
        MatrixQuant::Bf16 => {
            if src_dtype == "BF16" {
                dst[..rows * cols * 2].copy_from_slice(raw);
            } else {
                let mut f32_row = vec![0.0f32; cols];
                let row_out_bytes = cols * 2;
                for r in 0..rows {
                    decode_raw_to_f32(
                        &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                        src_dtype,
                        &mut f32_row,
                    )?;
                    let row_dst = &mut dst[r * row_out_bytes..(r + 1) * row_out_bytes];
                    for (c, &v) in f32_row.iter().enumerate() {
                        let b = f32_to_bf16(v).to_le_bytes();
                        row_dst[c * 2] = b[0];
                        row_dst[c * 2 + 1] = b[1];
                    }
                }
            }
        }
        MatrixQuant::Q4G32 => {
            if cols % 32 != 0 {
                return Err(format!("Q4_G32 requires cols % 32 == 0 (got {cols})"));
            }
            let sc_off = q4_g32_scales_offset(rows, cols);
            let q_stride = cols / 2;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (qs_part, sc_part) = dst.split_at_mut(sc_off);
            let mut f32_row = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_to_f32(
                    &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                    src_dtype,
                    &mut f32_row,
                )?;
                if had_log2 > 0 {
                    fwht_inplace(&mut f32_row, had_log2);
                }
                if use_mse_q4 {
                    quantize_row_q4_g32_mse(
                        &f32_row,
                        &mut qs_part[r * q_stride..(r + 1) * q_stride],
                        &mut sc_tmp,
                    );
                } else {
                    quantize_row_q4_g32(
                        &f32_row,
                        &mut qs_part[r * q_stride..(r + 1) * q_stride],
                        &mut sc_tmp,
                    );
                }
                let sr = &mut sc_part[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        MatrixQuant::Q3G32 => {
            if cols % 32 != 0 {
                return Err(format!("Q3_G32 requires cols % 32 == 0 (got {cols})"));
            }
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
            let (hi1_part, sc_part) = rest1.split_at_mut(sc_off - hi1_off);
            let mut f32_row = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_to_f32(
                    &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                    src_dtype,
                    &mut f32_row,
                )?;
                if had_log2 > 0 {
                    fwht_inplace(&mut f32_row, had_log2);
                }
                quantize_row_q3_g32(
                    &f32_row,
                    &mut lo2_part[r * lo2_stride..(r + 1) * lo2_stride],
                    &mut hi1_part[r * hi1_stride..(r + 1) * hi1_stride],
                    &mut sc_tmp,
                );
                let sr = &mut sc_part[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        MatrixQuant::Q2G32 => {
            if cols % 32 != 0 {
                return Err(format!("Q2_G32 requires cols % 32 == 0 (got {cols})"));
            }
            let sc_off = q2_g32_scales_offset(rows, cols);
            let q_stride = cols / 4;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            let (qs_part, sc_part) = dst.split_at_mut(sc_off);
            let mut f32_row = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_to_f32(
                    &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                    src_dtype,
                    &mut f32_row,
                )?;
                if had_log2 > 0 {
                    fwht_inplace(&mut f32_row, had_log2);
                }
                quantize_row_q2_g32_mse(
                    &f32_row,
                    &mut qs_part[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                let sr = &mut sc_part[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        MatrixQuant::Q2G64 => {
            if cols % 64 != 0 {
                return Err(format!("Q2_G64 requires cols % 64 == 0 (got {cols})"));
            }
            let sc_off = q2_g64_scales_offset(rows, cols);
            let q_stride = cols / 4;
            let n_groups = cols / 64;
            let s_stride = n_groups * 2;
            let (qs_part, sc_part) = dst.split_at_mut(sc_off);
            let mut f32_row = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_to_f32(
                    &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                    src_dtype,
                    &mut f32_row,
                )?;
                if had_log2 > 0 {
                    fwht_inplace(&mut f32_row, had_log2);
                }
                quantize_row_q2_g64(
                    &f32_row,
                    &mut qs_part[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                let sr = &mut sc_part[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_st_experts_3d(
    shards: &mut StShardSet,
    layer: usize,
    num_layers: usize,
    num_experts: usize,
    expected_rows: usize,
    expected_cols: usize,
    mlp_prefix: &str,
    proj_suffix: &str,
    dst_name: &str,
    quant: MatrixQuant,
    had_log2: u32,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<u64, PackError> {
    let dtype = matrix_quant_to_dtype(quant);
    let exp_stride = aegon_expert_matrix_stride(dtype, expected_rows, expected_cols)
        .map_err(PackError::Format)?;

    for e in 0..num_experts {
        let src = format!("model.layers.{layer}.{mlp_prefix}.experts.{e}.{proj_suffix}.weight");
        let info = shards.info(&src)?;
        if info.shape.len() != 2
            || info.shape[0] as usize != expected_rows
            || info.shape[1] as usize != expected_cols
        {
            return Err(PackError::Format(format!(
                "expert tensor '{src}' shape {:?} != [{expected_rows}, {expected_cols}]",
                info.shape
            )));
        }
    }

    let tidx = writer
        .begin_streaming_tensor_with_flags(
            dst_name,
            dtype,
            &[num_experts as u64, expected_rows as u64, expected_cols as u64],
            had_log2,
        )
        .map_err(PackError::Io)?;

    let batch = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(1, 16)
        .min(num_experts.max(1));
    let mut raw_bufs: Vec<(String, Vec<u8>)> = (0..batch).map(|_| (String::new(), Vec::new())).collect();
    let mut chunk_buf = vec![0u8; batch * exp_stride];

    let mut e0 = 0usize;
    while e0 < num_experts {
        let take = batch.min(num_experts - e0);
        for k in 0..take {
            let src = format!(
                "model.layers.{layer}.{mlp_prefix}.experts.{}.{proj_suffix}.weight",
                e0 + k
            );
            let (st, info) = shards.file_and_info_mut(&src)?;
            let n_bytes = (info.data_end - info.data_start) as usize;
            let (dt_slot, buf) = &mut raw_bufs[k];
            dt_slot.clear();
            dt_slot.push_str(&info.dtype);
            buf.resize(n_bytes, 0);
            st.seek(SeekFrom::Start(info.data_start))
                .map_err(|e| PackError::Io(e.to_string()))?;
            st.read_exact(buf)
                .map_err(|e| PackError::Io(e.to_string()))?;
        }

        let out_slice = &mut chunk_buf[..take * exp_stride];
        out_slice.fill(0);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            let mut rem = out_slice;
            for k in 0..take {
                let (esl, next) = rem.split_at_mut(exp_stride);
                rem = next;
                let (dt_ref, raw_ref) = (&raw_bufs[k].0, &raw_bufs[k].1);
                let err_ref = &first_err;
                s.spawn(move || {
                    if let Err(e) = encode_st_matrix_into(
                        raw_ref,
                        dt_ref.as_str(),
                        expected_rows,
                        expected_cols,
                        quant,
                        had_log2,
                        use_mse_q4,
                        esl,
                    ) {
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
                "Packing layer {}/{} {proj_suffix} experts ({}/{})",
                layer + 1,
                num_layers,
                e0,
                num_experts
            ),
        )?;
    }

    let total_bytes = (num_experts as u64) * (exp_stride as u64);
    match quant {
        MatrixQuant::Bf16 => {
            stats.bf16_tensors += 1;
            stats.bf16_bytes += total_bytes;
        }
        MatrixQuant::Q4G32 => {
            stats.q4_soa_tensors += 1;
            stats.q4_soa_bytes += total_bytes;
        }
        MatrixQuant::Q3G32 => {
            stats.q3_tensors += 1;
            stats.q3_bytes += total_bytes;
        }
        MatrixQuant::Q2G32 => {
            stats.q2_g32_tensors += 1;
            stats.q2_g32_bytes += total_bytes;
        }
        MatrixQuant::Q2G64 => {
            stats.q2_g64_tensors += 1;
            stats.q2_g64_bytes += total_bytes;
        }
    }
    if had_log2 > 0 {
        stats.rotated_tensors += 1;
    }
    stats.record_trunk(num_experts * expected_rows, expected_cols, total_bytes);
    Ok(total_bytes)
}
