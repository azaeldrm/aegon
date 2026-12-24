//! Rewriting an `.aegon` file with 4 KiB aligned tensors.

use super::*;

/// Summary returned by [`repack_aegon_align_4k`].
#[derive(Debug, Clone)]
pub struct RepackSummary {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub total_tensors: usize,
    pub aligned_expert_tensors: usize,
    pub total_experts_verified: usize,
    pub elapsed_secs: f64,
}

fn is_packed_2d_expert_tensor(e: &TensorEntry) -> bool {
    e.ndim == 2
        && (e.name.ends_with(".exps_q2g64")
            || e.name.ends_with(".exps_q2g32")
            || e.name.ends_with(".exps_q3g32")
            || e.name.ends_with(".exps_q4g32"))
}

fn is_aligned_3d_expert_tensor(e: &TensorEntry) -> bool {
    if e.ndim != 3 || !e.name.ends_with("_exps.weight") {
        return false;
    }
    let n_exp = e.shape[0];
    n_exp > 0
        && e.data_size.is_multiple_of(n_exp)
        && (e.data_size / n_exp).is_multiple_of(EXPERT_ALIGN)
}

fn stream_copy_range(
    src: &mut File,
    src_off: u64,
    dst: &mut File,
    len: u64,
    buf: &mut [u8],
) -> Result<(), PackError> {
    src.seek(SeekFrom::Start(src_off))
        .map_err(|e| PackError::Io(format!("seek src {src_off}: {e}")))?;
    let mut rem = len;
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        src.read_exact(&mut buf[..take])
            .map_err(|e| PackError::Io(format!("read src ({take} B): {e}")))?;
        dst.write_all(&buf[..take])
            .map_err(|e| PackError::Io(format!("write dst ({take} B): {e}")))?;
        rem -= take as u64;
    }
    Ok(())
}

fn stream_write_zeros(dst: &mut File, mut count: u64, zero_buf: &[u8]) -> Result<(), PackError> {
    while count > 0 {
        let take = (count as usize).min(zero_buf.len());
        dst.write_all(&zero_buf[..take])
            .map_err(|e| PackError::Io(format!("write padding: {e}")))?;
        count -= take as u64;
    }
    Ok(())
}

fn stream_pad_to(dst: &mut File, cursor: u64, align: u64, zero_buf: &[u8]) -> Result<u64, PackError> {
    let target = align_up(cursor, align);
    if target > cursor {
        stream_write_zeros(dst, target - cursor, zero_buf)?;
    }
    Ok(target)
}

pub(super) struct CompareBufs {
    pub(super) a: Vec<u8>,
    pub(super) b: Vec<u8>,
}

fn stream_compare_ranges(
    src: &mut File,
    src_off: u64,
    dst: &mut File,
    dst_off: u64,
    len: u64,
    bufs: &mut CompareBufs,
    label: &str,
) -> Result<(), PackError> {
    src.seek(SeekFrom::Start(src_off))
        .map_err(|e| PackError::Io(format!("verify seek src ({label}): {e}")))?;
    dst.seek(SeekFrom::Start(dst_off))
        .map_err(|e| PackError::Io(format!("verify seek dst ({label}): {e}")))?;
    let mut done = 0u64;
    let cap = bufs.a.len().min(bufs.b.len());
    while done < len {
        let take = ((len - done) as usize).min(cap);
        src.read_exact(&mut bufs.a[..take])
            .map_err(|e| PackError::Io(format!("verify read src ({label}): {e}")))?;
        dst.read_exact(&mut bufs.b[..take])
            .map_err(|e| PackError::Io(format!("verify read dst ({label}): {e}")))?;
        if bufs.a[..take] != bufs.b[..take] {
            return Err(PackError::Format(format!(
                "verification mismatch in {label} at byte offset {done}"
            )));
        }
        done += take as u64;
    }
    Ok(())
}

fn stream_verify_zeros(
    file: &mut File,
    off: u64,
    len: u64,
    buf: &mut [u8],
    label: &str,
) -> Result<(), PackError> {
    if len == 0 {
        return Ok(());
    }
    file.seek(SeekFrom::Start(off))
        .map_err(|e| PackError::Io(format!("verify zero-pad seek ({label}): {e}")))?;
    let mut rem = len;
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        file.read_exact(&mut buf[..take])
            .map_err(|e| PackError::Io(format!("verify zero-pad read ({label}): {e}")))?;
        if buf[..take].iter().any(|&b| b != 0) {
            return Err(PackError::Format(format!(
                "non-zero trailing padding byte in {label}"
            )));
        }
        rem -= take as u64;
    }
    Ok(())
}

fn read_aegon_header_and_entries(file: &mut File) -> Result<(RawFileHeader, Vec<TensorEntry>), PackError> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| PackError::Io(format!("seek header: {e}")))?;
    let mut hdr_buf = [0u8; HEADER_SIZE];
    file.read_exact(&mut hdr_buf)
        .map_err(|e| PackError::Io(format!("read header: {e}")))?;
    let header = RawFileHeader::decode(&hdr_buf).map_err(PackError::Format)?;

    let tbl_bytes = (header.tensor_count as usize)
        .checked_mul(TENSOR_ENTRY_SIZE)
        .ok_or_else(|| PackError::Format("tensor table size overflow".into()))?;
    let mut tbl = vec![0u8; tbl_bytes];
    file.seek(SeekFrom::Start(header.tensor_table_offset))
        .map_err(|e| PackError::Io(format!("seek tensor table: {e}")))?;
    file.read_exact(&mut tbl)
        .map_err(|e| PackError::Io(format!("read tensor table: {e}")))?;

    let mut entries = Vec::with_capacity(header.tensor_count as usize);
    for i in 0..header.tensor_count as usize {
        let off = i * TENSOR_ENTRY_SIZE;
        let arr: &[u8; TENSOR_ENTRY_SIZE] = tbl[off..off + TENSOR_ENTRY_SIZE].try_into().unwrap();
        entries.push(TensorEntry::decode(arr).map_err(PackError::Format)?);
    }
    Ok((header, entries))
}

/// Convert an existing `.aegon` v1 file to the 4 KiB-aligned MoE expert layout by streaming raw bytes
/// (no re-quantization, ~4 MiB peak RAM).
///
/// - Packed 2D expert tensors (`blk.{l}.exps_q2g64` / `blk.{l}.exps_q2g32`): aligned to a 4 KiB file
///   offset, with per-expert stride (`shape[1]`) padded up to a 4 KiB multiple with trailing zeros and
///   `TENSOR_FLAG_EXPERT_ALIGN_4K` set.
/// - 3D expert tensors (`*_exps.weight`) whose per-expert byte size is already a 4 KiB multiple
///   (e.g., MiniCPM5 / GqaDense-MoE): aligned to a 4 KiB file offset with `TENSOR_FLAG_EXPERT_ALIGN_4K`.
/// - All non-expert tensors, config JSON, and tokenizer bytes are copied byte-identically.
/// - When `verify` is true, streams back both files to verify every non-expert tensor, every expert's
///   payload bytes, trailing zero padding, and 4 KiB alignment before atomically renaming `<dst>.tmp`.
pub fn repack_aegon_align_4k(
    src_path: &Path,
    dst_path: &Path,
    verify: bool,
    verbose: bool,
) -> Result<RepackSummary, PackError> {
    if src_path.as_os_str().is_empty() || dst_path.as_os_str().is_empty() {
        return Err(PackError::InvalidArg("input and output paths must not be empty".into()));
    }
    if src_path == dst_path {
        return Err(PackError::InvalidArg(
            "repack input and output paths must differ (never overwrite source in place)".into(),
        ));
    }
    if let (Ok(sc), Ok(dc)) = (std::fs::canonicalize(src_path), std::fs::canonicalize(dst_path))
        && sc == dc
    {
        return Err(PackError::InvalidArg(
            "repack input and output resolve to the same file".into(),
        ));
    }

    let t0 = Instant::now();
    let input_bytes = std::fs::metadata(src_path)
        .map_err(|e| PackError::Io(format!("stat {}: {e}", src_path.display())))?
        .len();
    let mut src_file = File::open(src_path)
        .map_err(|e| PackError::Io(format!("open {}: {e}", src_path.display())))?;
    let (src_hdr, src_entries) = read_aegon_header_and_entries(&mut src_file)?;

    let tmp_path = tmp_path_for(dst_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());

    const COPY_BUF_BYTES: usize = 4 * 1024 * 1024;
    let mut copy_buf = vec![0u8; COPY_BUF_BYTES];
    let zero_buf = vec![0u8; 64 * 1024];

    let mut dst_entries = Vec::with_capacity(src_entries.len());
    let mut aligned_expert_tensors = 0usize;

    {
        let mut dst_file = File::create(&tmp_path)
            .map_err(|e| PackError::Io(format!("create {}: {e}", tmp_path.display())))?;
        dst_file
            .write_all(&[0u8; HEADER_SIZE])
            .map_err(|e| PackError::Io(format!("write header placeholder: {e}")))?;
        let mut cursor = HEADER_SIZE as u64;

        let config_offset = cursor;
        stream_copy_range(
            &mut src_file,
            src_hdr.config_offset,
            &mut dst_file,
            src_hdr.config_len,
            &mut copy_buf,
        )?;
        cursor += src_hdr.config_len;
        cursor = stream_pad_to(&mut dst_file, cursor, DATA_ALIGN, &zero_buf)?;

        let tokenizer_offset = cursor;
        stream_copy_range(
            &mut src_file,
            src_hdr.tokenizer_offset,
            &mut dst_file,
            src_hdr.tokenizer_len,
            &mut copy_buf,
        )?;
        cursor += src_hdr.tokenizer_len;
        cursor = stream_pad_to(&mut dst_file, cursor, DATA_ALIGN, &zero_buf)?;

        for (ti, e) in src_entries.iter().enumerate() {
            if is_packed_2d_expert_tensor(e) {
                let n_exp = e.shape[0];
                let src_stride = e.shape[1];
                if n_exp.checked_mul(src_stride) != Some(e.data_size) {
                    return Err(PackError::Format(format!(
                        "tensor '{}': data_size {} != shape[0] ({}) * shape[1] ({})",
                        e.name, e.data_size, n_exp, src_stride
                    )));
                }
                cursor = stream_pad_to(&mut dst_file, cursor, EXPERT_ALIGN, &zero_buf)?;
                let dst_offset = cursor;
                let dst_stride = align_up(src_stride, EXPERT_ALIGN);
                let pad_per_exp = dst_stride - src_stride;

                if pad_per_exp == 0 {
                    stream_copy_range(&mut src_file, e.data_offset, &mut dst_file, e.data_size, &mut copy_buf)?;
                    cursor += e.data_size;
                } else {
                    for exp_idx in 0..n_exp {
                        let exp_src_off = e.data_offset + exp_idx * src_stride;
                        stream_copy_range(&mut src_file, exp_src_off, &mut dst_file, src_stride, &mut copy_buf)?;
                        stream_write_zeros(&mut dst_file, pad_per_exp, &zero_buf)?;
                        cursor += dst_stride;
                    }
                }

                let dst_size = n_exp
                    .checked_mul(dst_stride)
                    .ok_or_else(|| PackError::Format(format!("tensor '{}': dst size overflow", e.name)))?;
                dst_entries.push(TensorEntry {
                    name: e.name.clone(),
                    dtype: e.dtype,
                    ndim: e.ndim,
                    shape: [n_exp, dst_stride, 0, 0],
                    data_offset: dst_offset,
                    data_size: dst_size,
                    flags: e.flags | TENSOR_FLAG_EXPERT_ALIGN_4K,
                });
                aligned_expert_tensors += 1;
            } else if is_aligned_3d_expert_tensor(e) {
                cursor = stream_pad_to(&mut dst_file, cursor, EXPERT_ALIGN, &zero_buf)?;
                let dst_offset = cursor;
                stream_copy_range(&mut src_file, e.data_offset, &mut dst_file, e.data_size, &mut copy_buf)?;
                cursor += e.data_size;
                dst_entries.push(TensorEntry {
                    name: e.name.clone(),
                    dtype: e.dtype,
                    ndim: e.ndim,
                    shape: e.shape,
                    data_offset: dst_offset,
                    data_size: e.data_size,
                    flags: e.flags | TENSOR_FLAG_EXPERT_ALIGN_4K,
                });
                aligned_expert_tensors += 1;
            } else {
                let align = if e.is_expert_align_4k() {
                    EXPERT_ALIGN
                } else {
                    DATA_ALIGN
                };
                cursor = stream_pad_to(&mut dst_file, cursor, align, &zero_buf)?;
                let dst_offset = cursor;
                stream_copy_range(&mut src_file, e.data_offset, &mut dst_file, e.data_size, &mut copy_buf)?;
                cursor += e.data_size;
                dst_entries.push(TensorEntry {
                    name: e.name.clone(),
                    dtype: e.dtype,
                    ndim: e.ndim,
                    shape: e.shape,
                    data_offset: dst_offset,
                    data_size: e.data_size,
                    flags: e.flags,
                });
            }
            if verbose && ((ti + 1) % 64 == 0 || ti + 1 == src_entries.len()) {
                eprintln!(
                    "  Repacked {}/{} tensors ({:.1}s)",
                    ti + 1,
                    src_entries.len(),
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        cursor = stream_pad_to(&mut dst_file, cursor, DATA_ALIGN, &zero_buf)?;
        let tensor_table_offset = cursor;
        for entry in &dst_entries {
            dst_file
                .write_all(&entry.encode())
                .map_err(|e| PackError::Io(format!("write tensor entry: {e}")))?;
        }
        let dst_hdr = RawFileHeader {
            version: AEGON_VERSION,
            arch_id_raw: src_hdr.arch_id_raw,
            config_offset,
            config_len: src_hdr.config_len,
            tokenizer_offset,
            tokenizer_len: src_hdr.tokenizer_len,
            tensor_table_offset,
            tensor_count: dst_entries.len() as u32,
        };
        dst_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| PackError::Io(format!("seek header: {e}")))?;
        dst_file
            .write_all(&dst_hdr.encode())
            .map_err(|e| PackError::Io(format!("write header: {e}")))?;
        dst_file
            .flush()
            .map_err(|e| PackError::Io(format!("flush dst: {e}")))?;
    }

    let mut total_experts_verified = 0usize;
    if verify {
        if verbose {
            eprintln!("  Verifying repacked archive byte-for-byte...");
        }
        let mut dst_verify = File::open(&tmp_path)
            .map_err(|e| PackError::Io(format!("reopen {}: {e}", tmp_path.display())))?;
        let (dst_hdr, parsed_dst_entries) = read_aegon_header_and_entries(&mut dst_verify)?;
        if dst_hdr.arch_id_raw != src_hdr.arch_id_raw {
            return Err(PackError::Format("verify: arch_id mismatch".into()));
        }
        if dst_hdr.config_len != src_hdr.config_len || dst_hdr.tokenizer_len != src_hdr.tokenizer_len {
            return Err(PackError::Format("verify: metadata length mismatch".into()));
        }
        if parsed_dst_entries.len() != src_entries.len() {
            return Err(PackError::Format("verify: tensor count mismatch".into()));
        }

        let mut bufs = CompareBufs {
            a: vec![0u8; 2 * 1024 * 1024],
            b: vec![0u8; 2 * 1024 * 1024],
        };
        stream_compare_ranges(
            &mut src_file,
            src_hdr.config_offset,
            &mut dst_verify,
            dst_hdr.config_offset,
            src_hdr.config_len,
            &mut bufs,
            "config_json",
        )?;
        stream_compare_ranges(
            &mut src_file,
            src_hdr.tokenizer_offset,
            &mut dst_verify,
            dst_hdr.tokenizer_offset,
            src_hdr.tokenizer_len,
            &mut bufs,
            "tokenizer_json",
        )?;

        for (se, de) in src_entries.iter().zip(parsed_dst_entries.iter()) {
            if se.name != de.name || se.dtype != de.dtype || se.ndim != de.ndim {
                return Err(PackError::Format(format!(
                    "verify: tensor header mismatch for '{}'",
                    se.name
                )));
            }
            if is_packed_2d_expert_tensor(se) {
                if !de.is_expert_align_4k()
                    || de.data_offset % EXPERT_ALIGN != 0
                    || de.shape[1] % EXPERT_ALIGN != 0
                {
                    return Err(PackError::Format(format!(
                        "verify: '{}' is not 4 KiB-aligned (off={}, stride={}, flags=0x{:x})",
                        de.name, de.data_offset, de.shape[1], de.flags
                    )));
                }
                let n_exp = se.shape[0];
                let src_stride = se.shape[1];
                let dst_stride = de.shape[1];
                if de.shape[0] != n_exp || dst_stride < src_stride {
                    return Err(PackError::Format(format!(
                        "verify: '{}' shape mismatch",
                        de.name
                    )));
                }
                let pad_len = dst_stride - src_stride;
                for exp_idx in 0..n_exp {
                    let s_off = se.data_offset + exp_idx * src_stride;
                    let d_off = de.data_offset + exp_idx * dst_stride;
                    if d_off % EXPERT_ALIGN != 0 {
                        return Err(PackError::Format(format!(
                            "verify: '{}' expert {exp_idx} offset {d_off} not 4 KiB-aligned",
                            de.name
                        )));
                    }
                    stream_compare_ranges(
                        &mut src_file,
                        s_off,
                        &mut dst_verify,
                        d_off,
                        src_stride,
                        &mut bufs,
                        &format!("{}[{exp_idx}]", de.name),
                    )?;
                    stream_verify_zeros(
                        &mut dst_verify,
                        d_off + src_stride,
                        pad_len,
                        &mut bufs.b,
                        &format!("{}[{exp_idx}].pad", de.name),
                    )?;
                    total_experts_verified += 1;
                }
            } else if is_aligned_3d_expert_tensor(se) {
                let n_exp = de.shape[0];
                let per_exp = de.data_size / n_exp;
                if !de.is_expert_align_4k()
                    || de.data_offset % EXPERT_ALIGN != 0
                    || per_exp % EXPERT_ALIGN != 0
                {
                    return Err(PackError::Format(format!(
                        "verify: 3D expert '{}' not 4 KiB-aligned",
                        de.name
                    )));
                }
                stream_compare_ranges(
                    &mut src_file,
                    se.data_offset,
                    &mut dst_verify,
                    de.data_offset,
                    se.data_size,
                    &mut bufs,
                    &de.name,
                )?;
                total_experts_verified += n_exp as usize;
            } else {
                if se.shape != de.shape || se.flags != de.flags || se.data_size != de.data_size {
                    return Err(PackError::Format(format!(
                        "verify: non-expert tensor '{}' metadata changed",
                        se.name
                    )));
                }
                stream_compare_ranges(
                    &mut src_file,
                    se.data_offset,
                    &mut dst_verify,
                    de.data_offset,
                    se.data_size,
                    &mut bufs,
                    &de.name,
                )?;
            }
        }
    }

    std::fs::rename(&tmp_path, dst_path).map_err(|e| {
        PackError::Io(format!("rename {} -> {}: {e}", tmp_path.display(), dst_path.display()))
    })?;
    guard.disarm();
    let output_bytes = std::fs::metadata(dst_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();

    if verbose {
        let delta = output_bytes as i64 - input_bytes as i64;
        let pct = if input_bytes > 0 {
            (delta as f64 / input_bytes as f64) * 100.0
        } else {
            0.0
        };
        eprintln!(
            "DONE: repacked {} ({} B) -> {} ({} B, {:+} B / {:+.3}%), {} expert tensors aligned ({} experts verified={verify}) in {:.1}s",
            src_path.display(),
            input_bytes,
            dst_path.display(),
            output_bytes,
            delta,
            pct,
            aligned_expert_tensors,
            total_experts_verified,
            elapsed_secs
        );
    }

    Ok(RepackSummary {
        input_bytes,
        output_bytes,
        total_tensors: dst_entries.len(),
        aligned_expert_tensors,
        total_experts_verified,
        elapsed_secs,
    })
}
