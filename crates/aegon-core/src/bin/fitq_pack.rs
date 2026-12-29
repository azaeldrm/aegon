use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::fitq::{FitqCheckpoint, FitqRecordKind, fitq_code_name};
use aegon_core::format::{
    AegonFile, AegonWriter, DType, EXPERT_ALIGN, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up,
    encode_fitq_layer_dir,
};
use aegon_core::json::parse_json;
use aegon_core::quant::{
    bf16_to_f32, f16_to_f32, f32_to_f16, q4_row_stride_bytes, q8_row_stride_bytes,
    quantize_matrix_q2_g32, quantize_matrix_q2_g64, quantize_matrix_q3_g32, quantize_matrix_q4_g32,
    quantize_row_packed_q4_g32, quantize_row_packed_q8_g32,
};

struct OverlayEntry {
    dtype: DType,
    shape: Vec<u64>,
    flags: u32,
    file: PathBuf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrunkDTypeMode {
    MatchBase,
    Q4G32,
    Q3G32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EngramDTypeMode {
    Q4,
    Q8,
    Bf16,
}

fn parse_engram_dtype_mode(s: &str) -> Result<EngramDTypeMode, String> {
    match s {
        "q4" => Ok(EngramDTypeMode::Q4),
        "q8" => Ok(EngramDTypeMode::Q8),
        "bf16" => Ok(EngramDTypeMode::Bf16),
        other => Err(format!(
            "unknown --engram-dtype '{other}' (expected q4, q8, or bf16)"
        )),
    }
}

fn resolve_fitq_engram_sources(
    ckpt: &FitqCheckpoint,
    cfg: &Qwen4MoeConfig,
) -> Result<Vec<String>, String> {
    let lm_pfx = ckpt
        .names
        .layers
        .strip_suffix(".layers.")
        .unwrap_or(ckpt.names.layers.trim_end_matches('.'));
    for &ple_l in &cfg.ple_layers {
        let base = format!("{lm_pfx}.layers.{ple_l}.ple.ple_embedding.ngram_embedding");
        let single = format!("{base}.weight");
        if ckpt.records().contains_key(&single) {
            return Ok(vec![single]);
        }
        let shard_pfx = format!("{base}.shard_");
        let mut shards: Vec<(usize, String)> = Vec::new();
        for name in ckpt.records().keys() {
            if let Some(rest) = name.strip_prefix(&shard_pfx)
                && let Some(idx_str) = rest.strip_suffix(".weight")
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                shards.push((idx, name.clone()));
            }
        }
        if !shards.is_empty() {
            shards.sort_by_key(|(idx, _)| *idx);
            for (expected, (got, _)) in shards.iter().enumerate() {
                if *got != expected {
                    return Err(format!(
                        "non-contiguous FITQ engram shard index {got} (expected {expected})"
                    ));
                }
            }
            return Ok(shards.into_iter().map(|(_, name)| name).collect());
        }
    }
    for fallback in [
        "per_layer_token_embd.weight".to_string(),
        format!("{lm_pfx}.per_layer_embedding.weight"),
    ] {
        if ckpt.records().contains_key(&fallback) {
            return Ok(vec![fallback]);
        }
    }
    Err("no exact engram table found in FITQ checkpoint".into())
}

fn stream_fitq_engram_bf16(
    ckpt: &FitqCheckpoint,
    cfg: &Qwen4MoeConfig,
    base_shape: &[u64],
    writer: &mut AegonWriter,
) -> Result<u64, String> {
    if base_shape.len() != 2 {
        return Err(format!(
            "base per_layer_token_embd.weight must be 2D, got {base_shape:?}"
        ));
    }
    let exp_rows = base_shape[0];
    let exp_cols = base_shape[1];
    let sources = resolve_fitq_engram_sources(ckpt, cfg)?;
    let mut total_rows = 0u64;
    for name in &sources {
        let rec = &ckpt.records()[name];
        if rec.shape.len() != 2 || rec.shape[1] as u64 != exp_cols {
            return Err(format!(
                "FITQ engram '{name}' shape {:?} expected [*, {exp_cols}]",
                rec.shape
            ));
        }
        match &rec.kind {
            FitqRecordKind::Exact { dtype, .. }
                if matches!(dtype.as_str(), "BF16" | "F16" | "F32") => {}
            other => {
                return Err(format!(
                    "FITQ engram '{name}' must be exact BF16/F16/F32, got {other:?}"
                ));
            }
        }
        total_rows = total_rows
            .checked_add(rec.shape[0] as u64)
            .ok_or_else(|| "FITQ engram row count overflow".to_string())?;
    }
    if total_rows != exp_rows {
        return Err(format!(
            "FITQ engram total rows {total_rows} != base shape rows {exp_rows}"
        ));
    }
    let total_bytes = total_rows
        .checked_mul(exp_cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "FITQ engram byte size overflow".to_string())?;
    let tidx = writer.begin_streaming_tensor_with_flags(
        "per_layer_token_embd.weight",
        DType::BF16,
        &[total_rows, exp_cols],
        0,
    )?;
    const CHUNK_ELEMS: usize = 4 * 1024 * 1024;
    let mut out_buf = Vec::new();
    for name in &sources {
        let rec = &ckpt.records()[name];
        let elems = rec.shape[0]
            .checked_mul(rec.shape[1])
            .ok_or_else(|| format!("FITQ engram '{name}' shape overflow"))?;
        match &rec.kind {
            FitqRecordKind::Exact { dtype, data_key } if dtype == "BF16" => {
                let raw = ckpt.raw_part(data_key)?;
                let want = elems
                    .checked_mul(2)
                    .ok_or_else(|| format!("FITQ engram '{name}' byte size overflow"))?;
                if raw.len() != want {
                    return Err(format!(
                        "FITQ engram '{name}' BF16 bytes {} != {want}",
                        raw.len()
                    ));
                }
                writer.write_tensor_chunk(tidx, raw)?;
            }
            FitqRecordKind::Exact { dtype, data_key } if dtype == "F32" => {
                let raw = ckpt.raw_part(data_key)?;
                let want = elems
                    .checked_mul(4)
                    .ok_or_else(|| format!("FITQ engram '{name}' byte size overflow"))?;
                if raw.len() != want {
                    return Err(format!(
                        "FITQ engram '{name}' F32 bytes {} != {want}",
                        raw.len()
                    ));
                }
                let mut off = 0usize;
                while off < elems {
                    let take = CHUNK_ELEMS.min(elems - off);
                    out_buf.resize(take * 2, 0);
                    let src = &raw[off * 4..(off + take) * 4];
                    for (i, c) in src.chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        out_buf[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16_round(v).to_le_bytes());
                    }
                    writer.write_tensor_chunk(tidx, &out_buf[..take * 2])?;
                    off += take;
                }
            }
            FitqRecordKind::Exact { dtype, data_key } if dtype == "F16" => {
                let raw = ckpt.raw_part(data_key)?;
                let want = elems
                    .checked_mul(2)
                    .ok_or_else(|| format!("FITQ engram '{name}' byte size overflow"))?;
                if raw.len() != want {
                    return Err(format!(
                        "FITQ engram '{name}' F16 bytes {} != {want}",
                        raw.len()
                    ));
                }
                let mut off = 0usize;
                while off < elems {
                    let take = CHUNK_ELEMS.min(elems - off);
                    out_buf.resize(take * 2, 0);
                    let src = &raw[off * 2..(off + take) * 2];
                    for (i, c) in src.chunks_exact(2).enumerate() {
                        let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        out_buf[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16_round(v).to_le_bytes());
                    }
                    writer.write_tensor_chunk(tidx, &out_buf[..take * 2])?;
                    off += take;
                }
            }
            other => {
                return Err(format!(
                    "FITQ engram '{name}' must be exact BF16/F16/F32, got {other:?}"
                ));
            }
        }
    }
    Ok(total_bytes)
}

fn stream_fitq_engram_q8(
    ckpt: &FitqCheckpoint,
    cfg: &Qwen4MoeConfig,
    base_shape: &[u64],
    writer: &mut AegonWriter,
) -> Result<u64, String> {
    if base_shape.len() != 2 {
        return Err(format!(
            "base per_layer_token_embd.weight must be 2D, got {base_shape:?}"
        ));
    }
    let exp_rows = base_shape[0];
    let exp_cols = base_shape[1] as usize;
    if !exp_cols.is_multiple_of(32) {
        return Err(format!(
            "Q8_G32 engram cols ({exp_cols}) must be a multiple of 32"
        ));
    }
    let sources = resolve_fitq_engram_sources(ckpt, cfg)?;
    let mut total_rows = 0u64;
    for name in &sources {
        let rec = &ckpt.records()[name];
        if rec.shape.len() != 2 || rec.shape[1] as u64 != exp_cols as u64 {
            return Err(format!(
                "FITQ engram '{name}' shape {:?} expected [*, {exp_cols}]",
                rec.shape
            ));
        }
        match &rec.kind {
            FitqRecordKind::Exact { dtype, .. }
                if matches!(dtype.as_str(), "BF16" | "F16" | "F32") => {}
            other => {
                return Err(format!(
                    "FITQ engram '{name}' must be exact BF16/F16/F32, got {other:?}"
                ));
            }
        }
        total_rows = total_rows
            .checked_add(rec.shape[0] as u64)
            .ok_or_else(|| "FITQ engram row count overflow".to_string())?;
    }
    if total_rows != exp_rows {
        return Err(format!(
            "FITQ engram total rows {total_rows} != base shape rows {exp_rows}"
        ));
    }
    let row_out_bytes = q8_row_stride_bytes(exp_cols);
    let total_bytes = total_rows
        .checked_mul(row_out_bytes as u64)
        .ok_or_else(|| "FITQ engram byte size overflow".to_string())?;
    let tidx = writer.begin_streaming_tensor_with_flags(
        "per_layer_token_embd.weight",
        DType::Q8G32,
        &[total_rows, exp_cols as u64],
        0,
    )?;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .max(1);
    let chunk_rows = (32 * 1024 * 1024 / row_out_bytes.max(1)).clamp(64, 131072);
    let mut out_buf = Vec::new();
    for name in &sources {
        let rec = &ckpt.records()[name];
        let rows = rec.shape[0];
        let elems = rows
            .checked_mul(exp_cols)
            .ok_or_else(|| format!("FITQ engram '{name}' shape overflow"))?;
        let (dtype_tag, raw) = match &rec.kind {
            FitqRecordKind::Exact { dtype, data_key } if dtype == "BF16" => {
                let raw = ckpt.raw_part(data_key)?;
                let want = elems
                    .checked_mul(2)
                    .ok_or_else(|| format!("FITQ engram '{name}' byte size overflow"))?;
                if raw.len() != want {
                    return Err(format!("FITQ engram '{name}' BF16 bytes {} != {want}", raw.len()));
                }
                (0u8, raw)
            }
            FitqRecordKind::Exact { dtype, data_key } if dtype == "F16" => {
                let raw = ckpt.raw_part(data_key)?;
                let want = elems
                    .checked_mul(2)
                    .ok_or_else(|| format!("FITQ engram '{name}' byte size overflow"))?;
                if raw.len() != want {
                    return Err(format!("FITQ engram '{name}' F16 bytes {} != {want}", raw.len()));
                }
                (1u8, raw)
            }
            FitqRecordKind::Exact { dtype, data_key } if dtype == "F32" => {
                let raw = ckpt.raw_part(data_key)?;
                let want = elems
                    .checked_mul(4)
                    .ok_or_else(|| format!("FITQ engram '{name}' byte size overflow"))?;
                if raw.len() != want {
                    return Err(format!("FITQ engram '{name}' F32 bytes {} != {want}", raw.len()));
                }
                (2u8, raw)
            }
            other => {
                return Err(format!(
                    "FITQ engram '{name}' must be exact BF16/F16/F32, got {other:?}"
                ));
            }
        };
        let row_in_bytes = if dtype_tag == 2 { exp_cols * 4 } else { exp_cols * 2 };
        let mut done = 0usize;
        while done < rows {
            let take = chunk_rows.min(rows - done);
            out_buf.resize(take * row_out_bytes, 0);
            let per_thr = take.div_ceil(n_threads);
            let raw_chunk = &raw[done * row_in_bytes..(done + take) * row_in_bytes];
            std::thread::scope(|s| {
                let mut out_rem = out_buf.as_mut_slice();
                let mut r0 = 0usize;
                while r0 < take {
                    let cnt = per_thr.min(take - r0);
                    let (o_ch, o_next) = out_rem.split_at_mut(cnt * row_out_bytes);
                    let in_ch = &raw_chunk[r0 * row_in_bytes..(r0 + cnt) * row_in_bytes];
                    out_rem = o_next;
                    r0 += cnt;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; exp_cols];
                        for r in 0..cnt {
                            let src_row = &in_ch[r * row_in_bytes..(r + 1) * row_in_bytes];
                            match dtype_tag {
                                0 => {
                                    for (c, ch) in src_row.chunks_exact(2).enumerate() {
                                        f32_row[c] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                                    }
                                }
                                1 => {
                                    for (c, ch) in src_row.chunks_exact(2).enumerate() {
                                        f32_row[c] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                                    }
                                }
                                _ => {
                                    for (c, ch) in src_row.chunks_exact(4).enumerate() {
                                        f32_row[c] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                                    }
                                }
                            }
                            quantize_row_packed_q8_g32(
                                &f32_row,
                                &mut o_ch[r * row_out_bytes..(r + 1) * row_out_bytes],
                            );
                        }
                    });
                }
            });
            writer.write_tensor_chunk(tidx, &out_buf[..take * row_out_bytes])?;
            done += take;
        }
    }
    Ok(total_bytes)
}

fn parse_overlay_dtype(s: &str) -> Result<DType, String> {
    match s {
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        "Q8_G32" | "Q8G32" => Ok(DType::Q8G32),
        "Q4_G32" | "Q4G32" => Ok(DType::Q4G32),
        "Q2_G32" | "Q2G32" => Ok(DType::Q2G32),
        "Q3_G32" | "Q3G32" => Ok(DType::Q3G32),
        "Q2_G64" | "Q2G64" => Ok(DType::Q2G64),
        "U16" => Ok(DType::U16),
        "Fitq" | "FITQ" => Ok(DType::Fitq),
        other => Err(format!("unsupported overlay dtype '{other}'")),
    }
}

fn load_overlay(dir: &Path) -> Result<BTreeMap<String, OverlayEntry>, String> {
    let idx_path = dir.join("index.json");
    let raw = fs::read(&idx_path).map_err(|e| format!("read {}: {e}", idx_path.display()))?;
    let val = parse_json(&raw)?;
    let arr = val
        .as_arr()
        .ok_or_else(|| format!("{}: expected JSON array", idx_path.display()))?;
    let mut out = BTreeMap::new();
    for item in arr {
        let name = item
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "overlay entry missing name".to_string())?
            .to_string();
        let dtype_str = item
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("overlay '{name}' missing dtype"))?;
        let dtype = parse_overlay_dtype(dtype_str)?;
        let shape_arr = item
            .get("shape")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| format!("overlay '{name}' missing shape"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for s in shape_arr {
            shape.push(
                s.as_u64()
                    .ok_or_else(|| format!("overlay '{name}' bad shape"))?,
            );
        }
        let flags = item
            .get("flags")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("overlay '{name}' missing flags"))? as u32;
        let file_rel = item
            .get("file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("overlay '{name}' missing file"))?;
        let file = dir.join(file_rel);
        if !file.is_file() {
            return Err(format!("overlay file missing: {}", file.display()));
        }
        if out
            .insert(
                name.clone(),
                OverlayEntry {
                    dtype,
                    shape,
                    flags,
                    file,
                },
            )
            .is_some()
        {
            return Err(format!("duplicate overlay entry '{name}'"));
        }
    }
    Ok(out)
}

fn parse_legacy_expert_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (ls, suffix) = rest.split_once('.')?;
    match suffix {
        "exps_q2g64" | "exps_q2g32" | "exps_q3g32" | "exps_q4g32" | "exps_map" | "exps_fitq" => {
            ls.parse::<usize>().ok()
        }
        _ => None,
    }
}

fn ssm_v_head_perm(n_k: usize, n_v: usize) -> Option<Vec<usize>> {
    if n_k == 0 || n_v == 0 || !n_v.is_multiple_of(n_k) || n_v == n_k {
        return None;
    }
    let ratio = n_v / n_k;
    let mut perm = Vec::with_capacity(n_v);
    for sub in 0..ratio {
        for k in 0..n_k {
            perm.push(k * ratio + sub);
        }
    }
    Some(perm)
}

fn decode_fitq_tensor_f32(ckpt: &FitqCheckpoint, name: &str) -> Result<Vec<f32>, String> {
    let rec = ckpt
        .records()
        .get(name)
        .ok_or_else(|| format!("missing FITQ tensor '{name}'"))?;
    match &rec.kind {
        FitqRecordKind::Exact { dtype, data_key } => {
            let raw = ckpt.raw_part(data_key)?;
            match dtype.as_str() {
                "F32" => {
                    if !raw.len().is_multiple_of(4) {
                        return Err(format!("exact F32 '{name}' len {} not multiple of 4", raw.len()));
                    }
                    Ok(raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect())
                }
                "BF16" => {
                    if !raw.len().is_multiple_of(2) {
                        return Err(format!("exact BF16 '{name}' len {} not multiple of 2", raw.len()));
                    }
                    Ok(raw
                        .chunks_exact(2)
                        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect())
                }
                "F16" => {
                    if !raw.len().is_multiple_of(2) {
                        return Err(format!("exact F16 '{name}' len {} not multiple of 2", raw.len()));
                    }
                    Ok(raw
                        .chunks_exact(2)
                        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect())
                }
                other => Err(format!("unsupported exact dtype '{other}' for '{name}'")),
            }
        }
        FitqRecordKind::Packed { .. }
        | FitqRecordKind::Plain8 { .. }
        | FitqRecordKind::Int8Row { .. }
        | FitqRecordKind::PackedRow { .. } => ckpt.decode_unrotated_f32(name),
        FitqRecordKind::Signs { .. } => Err(format!("cannot decode signs tensor '{name}' as f32")),
    }
}

fn permute_rows_blocked(
    src: &[f32],
    rows: usize,
    cols: usize,
    unpermuted_prefix_rows: usize,
    block_rows: usize,
    perm: Option<&[usize]>,
) -> Vec<f32> {
    let Some(p) = perm else {
        return src.to_vec();
    };
    let mut out = vec![0.0f32; rows * cols];
    let prefix_elems = unpermuted_prefix_rows * cols;
    out[..prefix_elems].copy_from_slice(&src[..prefix_elems]);
    let blk_elems = block_rows * cols;
    for (dst_h, &src_h) in p.iter().enumerate() {
        let s0 = prefix_elems + src_h * blk_elems;
        let d0 = prefix_elems + dst_h * blk_elems;
        out[d0..d0 + blk_elems].copy_from_slice(&src[s0..s0 + blk_elems]);
    }
    out
}

fn permute_cols_blocked(
    src: &[f32],
    rows: usize,
    cols: usize,
    head_dim: usize,
    perm: Option<&[usize]>,
) -> Vec<f32> {
    let Some(p) = perm else {
        return src.to_vec();
    };
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let sr = &src[r * cols..(r + 1) * cols];
        let dr = &mut out[r * cols..(r + 1) * cols];
        for (dst_h, &src_h) in p.iter().enumerate() {
            let s0 = src_h * head_dim;
            let d0 = dst_h * head_dim;
            dr[d0..d0 + head_dim].copy_from_slice(&sr[s0..s0 + head_dim]);
        }
    }
    out
}

fn try_extract_fitq_trunk_f32(
    ckpt: &FitqCheckpoint,
    cfg: &Qwen4MoeConfig,
    base_name: &str,
) -> Result<Option<Vec<f32>>, String> {
    let lm_pfx = ckpt
        .names
        .layers
        .strip_suffix(".layers.")
        .unwrap_or(ckpt.names.layers.trim_end_matches('.'));
    let v_perm = ssm_v_head_perm(cfg.ssm_num_k_heads, cfg.ssm_num_v_heads);
    let qk_rows = 2 * cfg.ssm_num_k_heads * cfg.ssm_state_size;
    let v_head_dim = cfg.ssm_v_head_dim();
    let hs = cfg.hidden_size;

    let add_one_vec = |mut v: Vec<f32>| -> Vec<f32> {
        for x in &mut v {
            *x += 1.0;
        }
        v
    };

    if base_name == "token_embd.weight" {
        if ckpt.records().contains_key(&ckpt.names.embedding) {
            return Ok(Some(decode_fitq_tensor_f32(ckpt, &ckpt.names.embedding)?));
        }
        return Ok(None);
    }
    if base_name == "output.weight" {
        if ckpt.records().contains_key(&ckpt.names.head) {
            return Ok(Some(decode_fitq_tensor_f32(ckpt, &ckpt.names.head)?));
        }
        return Ok(None);
    }
    if base_name == "output_hc_norm.weight" {
        let k = format!("{lm_pfx}.hyper_connection_mixer.hc_norm.weight");
        if ckpt.records().contains_key(&k) {
            return Ok(Some(add_one_vec(decode_fitq_tensor_f32(ckpt, &k)?)));
        }
        return Ok(None);
    }
    if base_name == "output_hc_down.weight" {
        let k = format!("{lm_pfx}.hyper_connection_mixer.input_mix_weight_down.weight");
        if ckpt.records().contains_key(&k) {
            return Ok(Some(decode_fitq_tensor_f32(ckpt, &k)?));
        }
        return Ok(None);
    }
    if base_name == "output_hc_up.weight" {
        let k = format!("{lm_pfx}.hyper_connection_mixer.input_mix_weight_up.weight");
        if ckpt.records().contains_key(&k) {
            return Ok(Some(decode_fitq_tensor_f32(ckpt, &k)?));
        }
        return Ok(None);
    }

    let Some(rest) = base_name.strip_prefix("blk.") else {
        return Ok(None);
    };
    let Some((ls, suffix)) = rest.split_once('.') else {
        return Ok(None);
    };
    let Ok(l) = ls.parse::<usize>() else {
        return Ok(None);
    };
    let lp = format!("{}{l}", ckpt.names.layers);

    let try_direct = |key: String| -> Result<Option<Vec<f32>>, String> {
        if ckpt.records().contains_key(&key) {
            Ok(Some(decode_fitq_tensor_f32(ckpt, &key)?))
        } else {
            Ok(None)
        }
    };
    let try_norm_plus1 = |key: String| -> Result<Option<Vec<f32>>, String> {
        if ckpt.records().contains_key(&key) {
            Ok(Some(add_one_vec(decode_fitq_tensor_f32(ckpt, &key)?)))
        } else {
            Ok(None)
        }
    };

    match suffix {
        "hc_attn_norm.weight" => try_norm_plus1(format!("{lp}.attn_hyper_connection.hc_norm.weight")),
        "hc_ffn_norm.weight" => try_norm_plus1(format!("{lp}.mlp_hyper_connection.hc_norm.weight")),
        "hc_attn_up.weight" => try_direct(format!("{lp}.attn_hyper_connection.input_mix_weight_up.weight")),
        "hc_ffn_up.weight" => try_direct(format!("{lp}.mlp_hyper_connection.input_mix_weight_up.weight")),
        "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight" => {
            let hc_pfx = if suffix.starts_with("hc_attn") {
                "attn_hyper_connection"
            } else {
                "mlp_hyper_connection"
            };
            let dn_k = format!("{lp}.{hc_pfx}.input_mix_weight_down.weight");
            let inj_k = format!("{lp}.{hc_pfx}.block_inject_weight.weight");
            if ckpt.records().contains_key(&dn_k) && ckpt.records().contains_key(&inj_k) {
                let mut v = decode_fitq_tensor_f32(ckpt, &dn_k)?;
                v.extend_from_slice(&decode_fitq_tensor_f32(ckpt, &inj_k)?);
                Ok(Some(v))
            } else {
                Ok(None)
            }
        }
        "attn_qkv_gate.weight" => {
            let fused_k = format!("{lp}.linear_attn.in_proj_qkv_gate.weight");
            if ckpt.records().contains_key(&fused_k) {
                return Ok(Some(decode_fitq_tensor_f32(ckpt, &fused_k)?));
            }
            let qkv_k = format!("{lp}.linear_attn.in_proj_qkv.weight");
            let z_k = format!("{lp}.linear_attn.in_proj_z.weight");
            if ckpt.records().contains_key(&qkv_k) && ckpt.records().contains_key(&z_k) {
                let qkv_dim = cfg.ssm_qkv_dim();
                let qkv = permute_rows_blocked(
                    &decode_fitq_tensor_f32(ckpt, &qkv_k)?,
                    qkv_dim,
                    hs,
                    qk_rows,
                    v_head_dim,
                    v_perm.as_deref(),
                );
                let z = permute_rows_blocked(
                    &decode_fitq_tensor_f32(ckpt, &z_k)?,
                    cfg.ssm_inner_size,
                    hs,
                    0,
                    v_head_dim,
                    v_perm.as_deref(),
                );
                let mut out = qkv;
                out.extend_from_slice(&z);
                Ok(Some(out))
            } else {
                Ok(None)
            }
        }
        "ssm_beta_alpha.weight" => {
            let fused_k = format!("{lp}.linear_attn.in_proj_beta_alpha.weight");
            if ckpt.records().contains_key(&fused_k) {
                return Ok(Some(decode_fitq_tensor_f32(ckpt, &fused_k)?));
            }
            let b_k = format!("{lp}.linear_attn.in_proj_b.weight");
            let a_k = format!("{lp}.linear_attn.in_proj_a.weight");
            if ckpt.records().contains_key(&b_k) && ckpt.records().contains_key(&a_k) {
                let b = permute_rows_blocked(
                    &decode_fitq_tensor_f32(ckpt, &b_k)?,
                    cfg.ssm_num_v_heads,
                    hs,
                    0,
                    1,
                    v_perm.as_deref(),
                );
                let a = permute_rows_blocked(
                    &decode_fitq_tensor_f32(ckpt, &a_k)?,
                    cfg.ssm_num_v_heads,
                    hs,
                    0,
                    1,
                    v_perm.as_deref(),
                );
                let mut out = b;
                out.extend_from_slice(&a);
                Ok(Some(out))
            } else {
                Ok(None)
            }
        }
        "ssm_out.weight" => {
            let k = format!("{lp}.linear_attn.out_proj.weight");
            if ckpt.records().contains_key(&k) {
                let v = decode_fitq_tensor_f32(ckpt, &k)?;
                Ok(Some(permute_cols_blocked(
                    &v,
                    hs,
                    cfg.ssm_inner_size,
                    v_head_dim,
                    v_perm.as_deref(),
                )))
            } else {
                Ok(None)
            }
        }
        "ssm_conv1d.weight" => {
            let k = format!("{lp}.linear_attn.conv1d.weight");
            if ckpt.records().contains_key(&k) {
                let rec = &ckpt.records()[&k];
                let kern = *rec.shape.last().unwrap_or(&1);
                let v = decode_fitq_tensor_f32(ckpt, &k)?;
                Ok(Some(permute_rows_blocked(
                    &v,
                    rec.shape[0],
                    kern,
                    qk_rows,
                    v_head_dim,
                    v_perm.as_deref(),
                )))
            } else {
                Ok(None)
            }
        }
        "ssm_a" => {
            let k = format!("{lp}.linear_attn.A_log");
            if ckpt.records().contains_key(&k) {
                let mut raw = decode_fitq_tensor_f32(ckpt, &k)?;
                for x in &mut raw {
                    *x = -x.exp();
                }
                if let Some(ref p) = v_perm {
                    Ok(Some(p.iter().map(|&idx| raw[idx]).collect()))
                } else {
                    Ok(Some(raw))
                }
            } else {
                Ok(None)
            }
        }
        "ssm_dt.bias" => {
            let k = format!("{lp}.linear_attn.dt_bias");
            if ckpt.records().contains_key(&k) {
                let raw = decode_fitq_tensor_f32(ckpt, &k)?;
                if let Some(ref p) = v_perm {
                    Ok(Some(p.iter().map(|&idx| raw[idx]).collect()))
                } else {
                    Ok(Some(raw))
                }
            } else {
                Ok(None)
            }
        }
        "ssm_norm.weight" => try_direct(format!("{lp}.linear_attn.norm.weight")),
        "attn_q.weight" => try_direct(format!("{lp}.self_attn.q_proj.weight")),
        "attn_k.weight" => try_direct(format!("{lp}.self_attn.k_proj.weight")),
        "attn_v.weight" => try_direct(format!("{lp}.self_attn.v_proj.weight")),
        "attn_output.weight" => try_direct(format!("{lp}.self_attn.o_proj.weight")),
        "attn_q_norm.weight" => try_norm_plus1(format!("{lp}.self_attn.q_norm.weight")),
        "attn_k_norm.weight" => try_norm_plus1(format!("{lp}.self_attn.k_norm.weight")),
        "indexer.q_proj.weight" | "indexer.k_proj.weight" => {
            let qk_k = format!("{lp}.self_attn.indexer.index_qk_proj.weight");
            if ckpt.records().contains_key(&qk_k) {
                let iq_rows = cfg.indexer_n_heads * cfg.indexer_head_dim;
                let ik_rows = cfg.indexer_head_dim;
                let v = decode_fitq_tensor_f32(ckpt, &qk_k)?;
                if suffix == "indexer.q_proj.weight" {
                    Ok(Some(v[..iq_rows * hs].to_vec()))
                } else {
                    Ok(Some(v[iq_rows * hs..(iq_rows + ik_rows) * hs].to_vec()))
                }
            } else {
                Ok(None)
            }
        }
        "indexer.q_norm.weight" => try_norm_plus1(format!("{lp}.self_attn.indexer.q_layernorm.weight")),
        "indexer.k_norm.weight" => try_norm_plus1(format!("{lp}.self_attn.indexer.k_layernorm.weight")),
        "ffn_gate_inp.weight" => try_direct(format!("{lp}.mlp.gate.weight")),
        "ffn_gate_inp_shexp.weight" => try_direct(format!("{lp}.mlp.shared_expert_gate.weight")),
        "ffn_gate_shexp.weight" => try_direct(format!("{lp}.mlp.shared_expert.gate_proj.weight")),
        "ffn_up_shexp.weight" => try_direct(format!("{lp}.mlp.shared_expert.up_proj.weight")),
        "ffn_down_shexp.weight" => try_direct(format!("{lp}.mlp.shared_expert.down_proj.weight")),
        "ple_key.weight" => try_direct(format!("{lp}.ple.key_proj.weight")),
        "ple_value.weight" => try_direct(format!("{lp}.ple.value_proj.weight")),
        "ple_norm_key.weight" => try_norm_plus1(format!("{lp}.ple.norm_key.weight")),
        "ple_norm_query.weight" => try_norm_plus1(format!("{lp}.ple.norm_query.weight")),
        "ple_norm_conv.weight" => try_norm_plus1(format!("{lp}.ple.norm_conv.weight")),
        "ple_conv1d.weight" => try_direct(format!("{lp}.ple.conv1d.weight")),
        _ => Ok(None),
    }
}

fn f32_to_bf16_round(x: f32) -> u16 {
    let bits = x.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

fn encode_trunk_tensor(
    name: &str,
    vals: &[f32],
    shape: &[u64],
    base_dtype: DType,
    mode: TrunkDTypeMode,
) -> Result<(DType, Vec<u8>), String> {
    let is_row_packed_table = name == "token_embd.weight" || name == "per_layer_token_embd.weight";
    let target_dtype = if is_row_packed_table {
        base_dtype
    } else {
        match mode {
            TrunkDTypeMode::MatchBase => base_dtype,
            TrunkDTypeMode::Q4G32 => match base_dtype {
                DType::Q4G32 | DType::Q3G32 | DType::Q2G32 | DType::Q2G64 => DType::Q4G32,
                other => other,
            },
            TrunkDTypeMode::Q3G32 => match base_dtype {
                DType::Q4G32 | DType::Q3G32 | DType::Q2G32 | DType::Q2G64 => DType::Q3G32,
                other => other,
            },
        }
    };
    let bytes = match target_dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            out
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_round(v).to_le_bytes());
            }
            out
        }
        DType::Q8G32 => {
            if !is_row_packed_table || shape.len() != 2 {
                return Err(format!("Q8G32 trunk '{name}' must be a 2D row-packed table, got {shape:?}"));
            }
            let r = shape[0] as usize;
            let c = shape[1] as usize;
            if !c.is_multiple_of(32) {
                return Err(format!("Q8G32 trunk '{name}' cols ({c}) must be a multiple of 32"));
            }
            let rs = q8_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                quantize_row_packed_q8_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        }
        DType::Q4G32 => {
            if shape.len() != 2 {
                return Err(format!("Q4G32 trunk '{name}' must be 2D, got {shape:?}"));
            }
            let r = shape[0] as usize;
            let c = shape[1] as usize;
            if is_row_packed_table {
                let rs = q4_row_stride_bytes(c);
                let mut out = vec![0u8; r * rs];
                for row in 0..r {
                    quantize_row_packed_q4_g32(
                        &vals[row * c..(row + 1) * c],
                        &mut out[row * rs..(row + 1) * rs],
                    );
                }
                out
            } else {
                quantize_matrix_q4_g32(vals, r, c)
            }
        }
        DType::Q3G32 => {
            if shape.len() != 2 {
                return Err(format!("Q3G32 trunk '{name}' must be 2D, got {shape:?}"));
            }
            quantize_matrix_q3_g32(vals, shape[0] as usize, shape[1] as usize)
        }
        DType::Q2G64 => {
            if shape.len() != 2 {
                return Err(format!("Q2G64 trunk '{name}' must be 2D, got {shape:?}"));
            }
            quantize_matrix_q2_g64(vals, shape[0] as usize, shape[1] as usize)
        }
        DType::Q2G32 => {
            if shape.len() != 2 {
                return Err(format!("Q2G32 trunk '{name}' must be 2D, got {shape:?}"));
            }
            quantize_matrix_q2_g32(vals, shape[0] as usize, shape[1] as usize)
        }
        other => return Err(format!("unsupported trunk target dtype {other:?} for '{name}'")),
    };
    Ok((target_dtype, bytes))
}

fn usage() -> ! {
    eprintln!(
        "usage: fitq_pack --base <p00.aegon> --fitq <fitq_dir> --out <out.aegon> [--overlay <dir>] [--fitq-trunk] [--trunk-dtype match-base|q4g32|q3g32] [--engram-dtype q4|q8|bf16] [--allow-partial] [--allow-trim] [--no-verify]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut base_path: Option<PathBuf> = None;
    let mut overlay_dir: Option<PathBuf> = None;
    let mut fitq_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut fitq_trunk = false;
    let mut trunk_dtype_mode = TrunkDTypeMode::MatchBase;
    let mut engram_dtype_mode = EngramDTypeMode::Q4;
    let mut allow_partial = false;
    let mut allow_trim = false;
    let mut verify_digests = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => {
                i += 1;
                base_path = args.get(i).map(PathBuf::from);
            }
            "--overlay" => {
                i += 1;
                overlay_dir = args.get(i).map(PathBuf::from);
            }
            "--fitq" => {
                i += 1;
                fitq_dir = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_path = args.get(i).map(PathBuf::from);
            }
            "--fitq-trunk" => fitq_trunk = true,
            "--trunk-dtype" => {
                i += 1;
                trunk_dtype_mode = match args.get(i).map(String::as_str) {
                    Some("match-base") => TrunkDTypeMode::MatchBase,
                    Some("q4g32") => TrunkDTypeMode::Q4G32,
                    Some("q3g32") => TrunkDTypeMode::Q3G32,
                    _ => usage(),
                };
            }
            "--engram-dtype" => {
                i += 1;
                let Some(val) = args.get(i).map(String::as_str) else {
                    eprintln!("--engram-dtype requires a value (q4 | q8 | bf16)");
                    usage();
                };
                engram_dtype_mode = parse_engram_dtype_mode(val).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    usage();
                });
            }
            s if s.starts_with("--engram-dtype=") => {
                let val = s.strip_prefix("--engram-dtype=").unwrap();
                engram_dtype_mode = parse_engram_dtype_mode(val).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    usage();
                });
            }
            "--allow-partial" => allow_partial = true,
            "--allow-trim" => allow_trim = true,
            "--no-verify" => verify_digests = false,
            _ => usage(),
        }
        i += 1;
    }
    let base_path = base_path.unwrap_or_else(|| usage());
    let fitq_dir = fitq_dir.unwrap_or_else(|| usage());
    let out_path = out_path.unwrap_or_else(|| usage());

    let base = AegonFile::open(&base_path).expect("open base .aegon");
    let cfg = Qwen4MoeConfig::from_json_bytes(base.config_bytes()).expect("parse Qwen4MoeConfig");
    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let num_experts = cfg.num_experts;
    let num_layers = cfg.num_hidden_layers;

    let overlay = match overlay_dir {
        Some(ref dir) => load_overlay(dir).expect("load overlay"),
        None => BTreeMap::new(),
    };
    let ckpt = FitqCheckpoint::open_with_options(&fitq_dir, allow_partial, allow_trim, verify_digests)
        .expect("open FITQ checkpoint");

    let mut fitq_layers = BTreeSet::new();
    for l in 0..num_layers {
        let gu0 = ckpt.expert_tensor_name(l, 0, "gate_up");
        let dn0 = ckpt.expert_tensor_name(l, 0, "down");
        if ckpt.records().contains_key(&gu0) && ckpt.records().contains_key(&dn0) {
            fitq_layers.insert(l);
        }
    }
    if fitq_layers.is_empty() {
        panic!("no FITQ routed expert layers found in {}", fitq_dir.display());
    }

    let mut writer = AegonWriter::create(
        &out_path,
        base.header.arch_id,
        base.config_bytes(),
        base.tokenizer_bytes(),
    )
    .expect("create output .aegon");

    let mut used_overlay = BTreeSet::new();
    let mut fitq_trunk_tensors = 0usize;
    let mut non_expert_bytes = 0u64;
    let mut ple_bytes = 0u64;
    let mut base_expert_bytes_kept = 0u64;
    let mut wrote_engram_override = false;

    for t in &base.tensors {
        if let Some(l) = parse_legacy_expert_layer(&t.name)
            && fitq_layers.contains(&l)
        {
            continue;
        }
        let is_expert = parse_legacy_expert_layer(&t.name).is_some();
        let is_ple =
            t.name.contains("per_layer_token_embd") || t.name.contains("ple_") || t.name.contains(".ple.");
        if t.name == "per_layer_token_embd.weight" && engram_dtype_mode != EngramDTypeMode::Q4 {
            if overlay.contains_key(&t.name) {
                panic!(
                    "cannot combine --engram-dtype {} with overlay entry '{}'",
                    match engram_dtype_mode {
                        EngramDTypeMode::Q4 => "q4",
                        EngramDTypeMode::Q8 => "q8",
                        EngramDTypeMode::Bf16 => "bf16",
                    },
                    t.name
                );
            }
            let ndim = t.ndim as usize;
            let shape = &t.shape[..ndim];
            let written = match engram_dtype_mode {
                EngramDTypeMode::Bf16 => stream_fitq_engram_bf16(&ckpt, &cfg, shape, &mut writer)
                    .unwrap_or_else(|e| panic!("stream fitq bf16 engram: {e}")),
                EngramDTypeMode::Q8 => stream_fitq_engram_q8(&ckpt, &cfg, shape, &mut writer)
                    .unwrap_or_else(|e| panic!("stream fitq q8 engram: {e}")),
                EngramDTypeMode::Q4 => unreachable!(),
            };
            non_expert_bytes += written;
            ple_bytes += written;
            wrote_engram_override = true;
        } else if let Some(ov) = overlay.get(&t.name) {
            let bytes = fs::read(&ov.file)
                .unwrap_or_else(|e| panic!("read overlay {}: {e}", ov.file.display()));
            writer
                .add_tensor_with_flags(&t.name, ov.dtype, &ov.shape, ov.flags, &bytes)
                .expect("write overlay tensor");
            used_overlay.insert(t.name.clone());
            non_expert_bytes += bytes.len() as u64;
            if is_ple {
                ple_bytes += bytes.len() as u64;
            }
        } else if fitq_trunk
            && !is_expert
            && let Some(vals) = try_extract_fitq_trunk_f32(&ckpt, &cfg, &t.name)
                .unwrap_or_else(|e| panic!("extract fitq trunk '{}': {e}", t.name))
        {
            let ndim = t.ndim as usize;
            let shape = &t.shape[..ndim];
            let exp_elems: usize = shape.iter().map(|&d| d as usize).product();
            if vals.len() != exp_elems {
                panic!(
                    "fitq trunk '{}' element count {} != base shape {:?} ({exp_elems})",
                    t.name,
                    vals.len(),
                    shape
                );
            }
            let (out_dtype, bytes) =
                encode_trunk_tensor(&t.name, &vals, shape, t.dtype, trunk_dtype_mode)
                    .unwrap_or_else(|e| panic!("encode fitq trunk '{}': {e}", t.name));
            writer
                .add_tensor_with_flags(&t.name, out_dtype, shape, 0, &bytes)
                .expect("write fitq trunk tensor");
            fitq_trunk_tensors += 1;
            non_expert_bytes += bytes.len() as u64;
            if is_ple {
                ple_bytes += bytes.len() as u64;
            }
        } else {
            let ndim = t.ndim as usize;
            let shape = &t.shape[..ndim];
            let (_, data) = base.tensor(&t.name).expect("read base tensor");
            writer
                .add_tensor_with_flags(&t.name, t.dtype, shape, t.flags, data)
                .expect("write base tensor");
            if is_expert {
                base_expert_bytes_kept += data.len() as u64;
            } else {
                non_expert_bytes += data.len() as u64;
                if is_ple {
                    ple_bytes += data.len() as u64;
                }
            }
        }
    }

    if engram_dtype_mode != EngramDTypeMode::Q4
        && !cfg.ple_layers.is_empty()
        && !wrote_engram_override
    {
        panic!(
            "--engram-dtype {} requested but base pack lacks per_layer_token_embd.weight",
            match engram_dtype_mode {
                EngramDTypeMode::Q4 => "q4",
                EngramDTypeMode::Q8 => "q8",
                EngramDTypeMode::Bf16 => "bf16",
            }
        );
    }

    for name in overlay.keys() {
        if !used_overlay.contains(name) {
            panic!("overlay tensor '{name}' not found in base pack");
        }
    }

    let mut exp_streams_bytes = 0u64;
    let mut exp_scales_bytes = 0u64;
    let mut exp_out_signs_bytes = 0u64;
    let mut exp_dn_in_signs_bytes = 0u64;
    let mut exp_gu_in_signs_bytes = 0u64;
    let mut exp_padded_total_bytes = 0u64;
    let mut seen_gu_sign_keys = BTreeSet::new();
    let mut code_counts: BTreeMap<String, usize> = BTreeMap::new();

    for &l in &fitq_layers {
        let mut recs: Vec<Vec<u8>> = Vec::with_capacity(num_experts);
        let mut dir_entries: Vec<(u64, u32, u32)> = Vec::with_capacity(num_experts);
        let dir_bytes = align_up((16 + num_experts * 16) as u64, EXPERT_ALIGN);
        let mut cur_rel = dir_bytes;

        for eid in 0..num_experts {
            let gu_name = ckpt.expert_tensor_name(l, eid, "gate_up");
            let dn_name = ckpt.expert_tensor_name(l, eid, "down");
            let gu_rec = ckpt
                .records()
                .get(&gu_name)
                .unwrap_or_else(|| panic!("missing {gu_name}"));
            let dn_rec = ckpt
                .records()
                .get(&dn_name)
                .unwrap_or_else(|| panic!("missing {dn_name}"));

            let (gu_st_b, gu_sc_b, gu_os_b, gu_sign_in) = match &gu_rec.kind {
                FitqRecordKind::Packed {
                    streams_key,
                    s_row_key,
                    out_signs_key,
                    sign_in,
                    ..
                } => (
                    ckpt.raw_part(streams_key).unwrap().len() as u64,
                    ckpt.raw_part(s_row_key).unwrap().len() as u64,
                    out_signs_key
                        .as_deref()
                        .map(|k| ckpt.raw_part(k).unwrap().len() as u64)
                        .unwrap_or(0),
                    sign_in.clone(),
                ),
                FitqRecordKind::Plain8 {
                    u8_key,
                    s_row_key,
                    out_signs_key,
                    sign_in,
                    ..
                } => (
                    ckpt.raw_part(u8_key).unwrap().len() as u64,
                    ckpt.raw_part(s_row_key).unwrap().len() as u64,
                    out_signs_key
                        .as_deref()
                        .map(|k| ckpt.raw_part(k).unwrap().len() as u64)
                        .unwrap_or(0),
                    sign_in.clone(),
                ),
                _ => panic!("unexpected kind for {gu_name}"),
            };
            let (dn_st_b, dn_sc_b, dn_os_b, dn_is_b) = match &dn_rec.kind {
                FitqRecordKind::Packed {
                    streams_key,
                    s_row_key,
                    out_signs_key,
                    sign_in,
                    rot_in,
                    ..
                } => {
                    let is_b = if *rot_in > 1 {
                        let sk = sign_in.as_deref().unwrap();
                        let (_, _, sw) = ckpt.read_signs_words(sk).unwrap();
                        (sw.len() * 4) as u64
                    } else {
                        0
                    };
                    (
                        ckpt.raw_part(streams_key).unwrap().len() as u64,
                        ckpt.raw_part(s_row_key).unwrap().len() as u64,
                        out_signs_key
                            .as_deref()
                            .map(|k| ckpt.raw_part(k).unwrap().len() as u64)
                            .unwrap_or(0),
                        is_b,
                    )
                }
                FitqRecordKind::Plain8 {
                    u8_key,
                    s_row_key,
                    out_signs_key,
                    sign_in,
                    rot_in,
                    ..
                } => {
                    let is_b = if *rot_in > 1 {
                        let sk = sign_in.as_deref().unwrap();
                        let (_, _, sw) = ckpt.read_signs_words(sk).unwrap();
                        (sw.len() * 4) as u64
                    } else {
                        0
                    };
                    (
                        ckpt.raw_part(u8_key).unwrap().len() as u64,
                        ckpt.raw_part(s_row_key).unwrap().len() as u64,
                        out_signs_key
                            .as_deref()
                            .map(|k| ckpt.raw_part(k).unwrap().len() as u64)
                            .unwrap_or(0),
                        is_b,
                    )
                }
                _ => panic!("unexpected kind for {dn_name}"),
            };
            exp_streams_bytes += gu_st_b + dn_st_b;
            exp_scales_bytes += gu_sc_b + dn_sc_b;
            exp_out_signs_bytes += gu_os_b + dn_os_b;
            exp_dn_in_signs_bytes += dn_is_b;
            if let Some(sk) = gu_sign_in
                && seen_gu_sign_keys.insert(sk.clone())
            {
                let (_, _, sw) = ckpt.read_signs_words(&sk).unwrap();
                exp_gu_in_signs_bytes += (sw.len() * 4) as u64;
            }

            let (blob, hdr, _, _) = ckpt
                .pack_expert_record(l, eid, hs, inter)
                .unwrap_or_else(|e| panic!("pack layer {l} expert {eid}: {e}"));
            let gu_cname = fitq_code_name(hdr.gu_code_id as u8).unwrap();
            let dn_cname = fitq_code_name(hdr.dn_code_id as u8).unwrap();
            *code_counts.entry(format!("gu:{gu_cname}")).or_insert(0) += 1;
            *code_counts.entry(format!("dn:{dn_cname}")).or_insert(0) += 1;

            let payload_len = blob.len() as u32;
            let padded_len = align_up(blob.len() as u64, EXPERT_ALIGN) as u32;
            dir_entries.push((cur_rel, payload_len, padded_len));
            cur_rel += padded_len as u64;
            recs.push(blob);
        }

        let dir_buf = encode_fitq_layer_dir(&dir_entries);
        let tname = format!("blk.{l}.exps_fitq");
        let idx = writer
            .begin_streaming_tensor_with_flags(
                &tname,
                DType::Fitq,
                &[cur_rel],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
            )
            .expect("begin fitq tensor");
        writer
            .write_tensor_chunk(idx, &dir_buf)
            .expect("write fitq layer directory");
        let mut pad_buf = Vec::new();
        for (blob, &(_, _, padded_len)) in recs.iter().zip(dir_entries.iter()) {
            writer
                .write_tensor_chunk(idx, blob)
                .expect("write fitq expert payload");
            let pad = padded_len as usize - blob.len();
            if pad > 0 {
                if pad_buf.len() < pad {
                    pad_buf.resize(pad, 0);
                }
                writer
                    .write_tensor_chunk(idx, &pad_buf[..pad])
                    .expect("write fitq expert padding");
            }
        }
        exp_padded_total_bytes += cur_rel;
    }

    writer.finish().expect("finish output .aegon");

    let exp_real_total = exp_streams_bytes
        + exp_scales_bytes
        + exp_out_signs_bytes
        + exp_dn_in_signs_bytes
        + exp_gu_in_signs_bytes
        + base_expert_bytes_kept;
    let total_real = exp_real_total + non_expert_bytes;
    let total_padded = exp_padded_total_bytes + base_expert_bytes_kept + non_expert_bytes;
    let gb = |b: u64| -> f64 { b as f64 / 1e9 };
    println!("fitq_layers={}", fitq_layers.len());
    println!("overlay_tensors={}", used_overlay.len());
    println!("fitq_trunk_tensors={fitq_trunk_tensors}");
    println!("experts_streams_bytes={exp_streams_bytes} ({:.6} GB)", gb(exp_streams_bytes));
    println!("experts_scales_bytes={exp_scales_bytes} ({:.6} GB)", gb(exp_scales_bytes));
    println!("experts_out_signs_bytes={exp_out_signs_bytes} ({:.6} GB)", gb(exp_out_signs_bytes));
    println!("experts_down_in_signs_bytes={exp_dn_in_signs_bytes} ({:.6} GB)", gb(exp_dn_in_signs_bytes));
    println!("experts_gu_in_signs_shared_bytes={exp_gu_in_signs_bytes} ({:.6} GB)", gb(exp_gu_in_signs_bytes));
    if base_expert_bytes_kept > 0 {
        println!("experts_base_kept_bytes={base_expert_bytes_kept} ({:.6} GB)", gb(base_expert_bytes_kept));
    }
    println!("experts_real_total_bytes={exp_real_total} ({:.6} GB)", gb(exp_real_total));
    println!("experts_padded_total_bytes={exp_padded_total_bytes} ({:.6} GB)", gb(exp_padded_total_bytes));
    println!("non_expert_bytes={non_expert_bytes} ({:.6} GB)", gb(non_expert_bytes));
    println!("non_expert_ple_bytes={ple_bytes} ({:.6} GB)", gb(ple_bytes));
    println!(
        "non_expert_other_bytes={} ({:.6} GB)",
        non_expert_bytes - ple_bytes,
        gb(non_expert_bytes - ple_bytes)
    );
    println!("total_real_bytes={total_real} ({:.6} GB)", gb(total_real));
    println!("total_padded_bytes={total_padded} ({:.6} GB)", gb(total_padded));
    let hist: Vec<String> = code_counts
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    println!("code_counts={}", hist.join(","));
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::fitq::{compute_weights_sha256_v2, sha256_hex};
    use aegon_core::format::ArchId;

    fn make_st_shard(tensors: &[(&str, &str, &[u64], &[u8])]) -> (Vec<u8>, usize) {
        let mut header = String::from("{");
        let mut body = Vec::new();
        for (idx, (name, dtype, shape, raw)) in tensors.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            let start = body.len();
            body.extend_from_slice(raw);
            let end = body.len();
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        header.push('}');
        let hdr_bytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + body.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_bytes);
        out.extend_from_slice(&body);
        (out, 8 + hdr_bytes.len())
    }

    fn write_fitq_exact_engram_ckpt(
        dir: &Path,
        tensors: &[(&str, &str, &[u64], &[u8])],
    ) -> FitqCheckpoint {
        let _ = fs::remove_dir_all(dir);
        fs::create_dir_all(dir).unwrap();
        let (shard_bytes, data_off) = make_st_shard(tensors);
        let shard_name = "model-00000-of-00001.safetensors";
        fs::write(dir.join(shard_name), &shard_bytes).unwrap();
        let shard_sha = sha256_hex(&shard_bytes);

        let mut t_entries = Vec::new();
        let mut ts_entries = Vec::new();
        for (name, dtype, shape, raw) in tensors {
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            t_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"kind\":\"exact\",\"layer\":1,\"parts\":{{\"data\":\"{name}\"}},\"role\":\"table\",\"shape\":[{shape_s}],\"shard\":0}}"
            ));
            ts_entries.push(format!("\"{name}\":\"{}\"", sha256_hex(raw)));
        }
        let tensors_json = format!("{{{}}}", t_entries.join(","));
        let ts_json = format!("{{{}}}", ts_entries.join(","));
        let tensors_val = parse_json(tensors_json.as_bytes()).unwrap();
        let ts_val = parse_json(ts_json.as_bytes()).unwrap();
        let weights_sha = compute_weights_sha256_v2(&tensors_val, &ts_val).unwrap();
        let zero_sig = "0".repeat(64);
        let mk_manifest = |sig: &str| {
            format!(
                "{{\"format\":\"FITQ\",\"meta\":{{\"a8_block_size\":128,\"names\":{{\"embedding\":\"model.language_model.embed_tokens.weight\",\"experts\":\"model.language_model.layers.{{l}}.mlp.experts.\",\"head\":\"lm_head.weight\",\"layers\":\"model.language_model.layers.\"}},\"partial\":null,\"shards\":[{{\"bytes\":{},\"data_offset\":{data_off},\"file\":\"{shard_name}\",\"sha256\":\"{shard_sha}\"}}],\"signature\":\"{sig}\",\"tensor_sha256\":{ts_json},\"weights_sha256\":\"{weights_sha}\"}},\"tensors\":{tensors_json},\"tile_order\":\"input_major\",\"version\":2}}",
                shard_bytes.len()
            )
        };
        let sig = sha256_hex(mk_manifest(&zero_sig).as_bytes());
        let manifest = mk_manifest(&sig);
        fs::write(dir.join("fitq_manifest.json"), manifest.as_bytes()).unwrap();
        FitqCheckpoint::open_with_options(dir, false, false, true).unwrap()
    }

    fn test_cfg(ple_layers: Vec<usize>) -> Qwen4MoeConfig {
        Qwen4MoeConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            recurrent_layers: vec![true, false],
            hc_count: 2,
            hc_lowrank: 16,
            rms_norm_eps: 1e-6,
            vocab_size: 8,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10000.0,
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: 2,
            num_experts_per_tok: 1,
            moe_intermediate_size: 64,
            shared_expert_intermediate_size: 64,
            ple_layers,
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 4,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![131, 257, 521],
            ple_head_offsets: vec![0, 2, 4, 6],
            ple_head_vocab_sizes: vec![2, 2, 2, 2],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        }
    }

    #[test]
    fn engram_dtype_parser_accepts_q4_q8_and_bf16_and_rejects_others() {
        assert!(parse_engram_dtype_mode("q4").unwrap() == EngramDTypeMode::Q4);
        assert!(parse_engram_dtype_mode("q8").unwrap() == EngramDTypeMode::Q8);
        assert!(parse_engram_dtype_mode("bf16").unwrap() == EngramDTypeMode::Bf16);
        assert!(parse_engram_dtype_mode("fp16").is_err());
        assert!(parse_engram_dtype_mode("").is_err());
    }

    #[test]
    fn stream_fitq_engram_bf16_concatenates_shards_exact() {
        let dir = env::temp_dir().join(format!("aegon_fitq_engram_sharded_{}", std::process::id()));
        let out = env::temp_dir().join(format!("aegon_fitq_engram_sharded_{}.aegon", std::process::id()));
        let s0_vals: Vec<u16> = (0..16u16).map(|i| f32_to_bf16_round((i as f32) * 0.25 - 2.0)).collect();
        let s1_vals: Vec<u16> = (16..32u16).map(|i| f32_to_bf16_round((i as f32) * 0.25 - 2.0)).collect();
        let s0_bytes: Vec<u8> = s0_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let s1_bytes: Vec<u8> = s1_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ckpt = write_fitq_exact_engram_ckpt(
            &dir,
            &[
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    "BF16",
                    &[4, 4],
                    &s0_bytes,
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                    "BF16",
                    &[4, 4],
                    &s1_bytes,
                ),
            ],
        );
        let cfg = test_cfg(vec![1]);
        let mut wr = AegonWriter::create(&out, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
        let written = stream_fitq_engram_bf16(&ckpt, &cfg, &[8, 4], &mut wr).unwrap();
        assert_eq!(written, 8 * 4 * 2);
        wr.finish().unwrap();

        let af = AegonFile::open(&out).unwrap();
        let (entry, got) = af.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(entry.dtype, DType::BF16);
        assert_eq!(entry.ndim, 2);
        assert_eq!(&entry.shape[..2], &[8, 4]);
        assert_eq!(entry.flags, 0);
        let mut want = s0_bytes.clone();
        want.extend_from_slice(&s1_bytes);
        assert_eq!(got, want.as_slice());

        let _ = fs::remove_file(&out);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stream_fitq_engram_bf16_handles_single_and_f32_and_errors_when_missing() {
        let dir = env::temp_dir().join(format!("aegon_fitq_engram_f32_{}", std::process::id()));
        let out = env::temp_dir().join(format!("aegon_fitq_engram_f32_{}.aegon", std::process::id()));
        let vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ckpt = write_fitq_exact_engram_ckpt(
            &dir,
            &[("model.language_model.per_layer_embedding.weight", "F32", &[3, 4], &f32_bytes)],
        );
        let cfg = test_cfg(vec![1]);
        let mut wr = AegonWriter::create(&out, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
        let written = stream_fitq_engram_bf16(&ckpt, &cfg, &[3, 4], &mut wr).unwrap();
        assert_eq!(written, 3 * 4 * 2);
        wr.finish().unwrap();

        let af = AegonFile::open(&out).unwrap();
        let (entry, got) = af.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(entry.dtype, DType::BF16);
        assert_eq!(entry.flags, 0);
        let want: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f32_to_bf16_round(v).to_le_bytes())
            .collect();
        assert_eq!(got, want.as_slice());

        let dir_empty = env::temp_dir().join(format!("aegon_fitq_engram_empty_{}", std::process::id()));
        let ckpt_empty = write_fitq_exact_engram_ckpt(&dir_empty, &[]);
        let mut wr2 = AegonWriter::create(&out, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
        assert!(stream_fitq_engram_bf16(&ckpt_empty, &cfg, &[3, 4], &mut wr2).is_err());

        let _ = fs::remove_file(&out);
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir_empty);
    }

    #[test]
    fn stream_fitq_engram_q8_handles_sharded_bf16_and_f32() {
        let dir = env::temp_dir().join(format!("aegon_fitq_engram_q8_{}", std::process::id()));
        let out = env::temp_dir().join(format!("aegon_fitq_engram_q8_{}.aegon", std::process::id()));
        let rows = 6usize;
        let cols = 128usize;
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37) % 1009) as f32 / 504.5 - 1.0) * 0.5)
            .collect();
        let half = (rows / 2) * cols;
        let s0_bytes: Vec<u8> = vals[..half]
            .iter()
            .flat_map(|&v| f32_to_bf16_round(v).to_le_bytes())
            .collect();
        let s1_bytes: Vec<u8> = vals[half..]
            .iter()
            .flat_map(|&v| f32_to_bf16_round(v).to_le_bytes())
            .collect();
        let ckpt = write_fitq_exact_engram_ckpt(
            &dir,
            &[
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    "BF16",
                    &[(rows / 2) as u64, cols as u64],
                    &s0_bytes,
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                    "BF16",
                    &[(rows / 2) as u64, cols as u64],
                    &s1_bytes,
                ),
            ],
        );
        let cfg = test_cfg(vec![1]);
        let mut wr = AegonWriter::create(&out, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
        let written = stream_fitq_engram_q8(&ckpt, &cfg, &[rows as u64, cols as u64], &mut wr).unwrap();
        let want_bytes = (rows * q8_row_stride_bytes(cols)) as u64;
        assert_eq!(q8_row_stride_bytes(cols), 136);
        assert_eq!(written, want_bytes);
        wr.finish().unwrap();

        let af = AegonFile::open(&out).unwrap();
        let (entry, got) = af.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(entry.dtype, DType::Q8G32);
        assert_eq!(entry.ndim, 2);
        assert_eq!(&entry.shape[..2], &[rows as u64, cols as u64]);
        assert_eq!(entry.flags, 0);
        assert_eq!(got.len() as u64, want_bytes);

        let ws = aegon_core::weights::WeightSource::open(&out).unwrap();
        let mut row_out = vec![0.0f32; cols];
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for r in 0..rows {
            ws.lookup_row_f32("per_layer_token_embd.weight", r, &mut row_out)
                .unwrap();
            for c in 0..cols {
                let ref_v = bf16_to_f32(f32_to_bf16_round(vals[r * cols + c]));
                let d = (row_out[c] - ref_v) as f64;
                sq_err += d * d;
                sq_ref += (ref_v as f64) * (ref_v as f64);
            }
        }
        let rel_rmse = (sq_err / sq_ref.max(1e-12)).sqrt();
        assert!(rel_rmse < 0.01, "fitq Q8_G32 rel_rmse too high: {rel_rmse}");

        let _ = fs::remove_file(&out);
        let _ = fs::remove_dir_all(&dir);
    }
}
