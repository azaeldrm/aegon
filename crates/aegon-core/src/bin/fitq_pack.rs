use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use aegon_core::config::{Qwen35Config, Qwen4MoeConfig};
use aegon_core::fitq::{
    FitqCheckpoint, FitqExpertHeader, FitqRecordKind, fitq_code_name, pack_dense_fitq_from_base,
    pack_dense_fitq_from_hf,
};
use aegon_core::format::{
    AegonFile, AegonWriter, ArchId, DType, EXPERT_ALIGN, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up,
    encode_fitq_layer_dir,
};
use aegon_core::json::parse_json;
use aegon_core::quant::{
    bf16_to_f32, f16_to_f32, q8_row_stride_bytes, quantize_row_packed_q8_g32,
};
use aegon_core::weights::WeightSource;

struct OverlayEntry {
    dtype: DType,
    shape: Vec<u64>,
    flags: u32,
    file: PathBuf,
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
        "exps_q2g64"
        | "exps_q2g32"
        | "exps_q3g32"
        | "exps_q4g32"
        | "exps_map"
        | "exps_fitq"
        | "ffn_gate_exps.weight"
        | "ffn_up_exps.weight"
        | "ffn_down_exps.weight" => ls.parse::<usize>().ok(),
        _ => None,
    }
}

#[derive(Debug)]
struct MoeFitqPackReport {
    fitq_layers: usize,
    overlay_tensors: usize,
    exp_streams_bytes: u64,
    exp_scales_bytes: u64,
    exp_out_signs_bytes: u64,
    exp_dn_in_signs_bytes: u64,
    exp_gu_in_signs_bytes: u64,
    base_expert_bytes_kept: u64,
    exp_padded_total_bytes: u64,
    non_expert_bytes: u64,
    ple_bytes: u64,
    code_counts: BTreeMap<String, usize>,
}

fn engram_dtype_mode_name(mode: EngramDTypeMode) -> &'static str {
    match mode {
        EngramDTypeMode::Q4 => "q4",
        EngramDTypeMode::Q8 => "q8",
        EngramDTypeMode::Bf16 => "bf16",
    }
}

fn verify_packed_moe_fitq(
    out_path: &Path,
    expected_arch: ArchId,
    first_moe_layer: usize,
    fitq_layers: &BTreeSet<usize>,
    num_experts: usize,
    hs: usize,
    inter: usize,
    kept_tensors: &BTreeSet<String>,
) -> Result<(), String> {
    let af = AegonFile::open(out_path)
        .map_err(|e| format!("verify reopen {}: {e}", out_path.display()))?;
    let ws = WeightSource::open(out_path)
        .map_err(|e| format!("verify open WeightSource {}: {e}", out_path.display()))?;
    if af.header.arch_id != expected_arch {
        return Err(format!(
            "verify arch mismatch: got {:?}, expected {expected_arch:?}",
            af.header.arch_id
        ));
    }
    for l in 0..first_moe_layer {
        if ws.has_fitq_experts(l) {
            return Err(format!(
                "verify failed: dense layer {l} (< first_moe_layer={first_moe_layer}) has exps_fitq"
            ));
        }
    }
    let out_names: BTreeSet<&str> = af.tensors.iter().map(|t| t.name.as_str()).collect();
    for name in kept_tensors {
        if !out_names.contains(name.as_str()) {
            return Err(format!("verify failed: kept base tensor '{name}' missing from output"));
        }
    }
    for t in &af.tensors {
        if let Some(l) = parse_legacy_expert_layer(&t.name)
            && fitq_layers.contains(&l)
            && t.name != format!("blk.{l}.exps_fitq")
        {
            return Err(format!(
                "verify failed: legacy expert tensor '{}' remained for FITQ layer {l}",
                t.name
            ));
        }
    }
    for &l in fitq_layers {
        if !ws.has_fitq_experts(l) {
            return Err(format!("verify failed: missing exps_fitq table for layer {l}"));
        }
        let n_slots = ws.fitq_expert_count(l)?;
        if n_slots != num_experts {
            return Err(format!(
                "verify failed: layer {l} exps_fitq slot count {n_slots} != {num_experts}"
            ));
        }
        for eid in 0..num_experts {
            let loc = ws.fitq_expert_location(l, eid)?;
            if !loc.aligned_4k
                || !loc.file_offset.is_multiple_of(EXPERT_ALIGN)
                || !(loc.padded_len as u64).is_multiple_of(EXPERT_ALIGN)
            {
                return Err(format!(
                    "verify failed: layer {l} expert {eid} not 4 KiB aligned (offset={} padded_len={} aligned_4k={})",
                    loc.file_offset, loc.padded_len, loc.aligned_4k
                ));
            }
            let blob = ws.fitq_expert_bytes(l, eid)?;
            let hdr = FitqExpertHeader::from_bytes(blob)
                .map_err(|e| format!("verify failed: layer {l} expert {eid} header: {e}"))?;
            hdr.validate_against_dims(hs, inter)
                .map_err(|e| format!("verify failed: layer {l} expert {eid} dims: {e}"))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pack_moe_fitq(
    base_path: &Path,
    fitq_dir: &Path,
    out_path: &Path,
    overlay_dir: Option<&Path>,
    engram_dtype_mode: EngramDTypeMode,
    allow_partial: bool,
    allow_trim: bool,
    verify_digests: bool,
) -> Result<MoeFitqPackReport, String> {
    let base = AegonFile::open(base_path)?;
    let (hs, inter, num_experts, first_moe_layer, num_layers, qwen4_cfg) = match base.header.arch_id {
        ArchId::QwenMoE => {
            let cfg = Qwen4MoeConfig::from_json_bytes(base.config_bytes())
                .map_err(|e| format!("parse Qwen4MoeConfig: {e}"))?;
            (
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                cfg.num_experts,
                0usize,
                cfg.num_hidden_layers,
                Some(cfg),
            )
        }
        ArchId::GqaDense => {
            if engram_dtype_mode != EngramDTypeMode::Q4 {
                return Err(format!(
                    "--engram-dtype {} is not supported for GqaDense (no Engram table)",
                    engram_dtype_mode_name(engram_dtype_mode)
                ));
            }
            let cfg = Qwen35Config::from_json_bytes(base.config_bytes())
                .map_err(|e| format!("parse Qwen35Config: {e}"))?;
            let moe = cfg
                .moe
                .as_ref()
                .ok_or_else(|| "GqaDense base pack has no MoE config; use --dense for dense models".to_string())?;
            if moe.first_moe_layer >= cfg.num_hidden_layers {
                return Err(format!(
                    "GqaDense MoE first_moe_layer={} >= num_hidden_layers={}",
                    moe.first_moe_layer, cfg.num_hidden_layers
                ));
            }
            (
                cfg.hidden_size,
                moe.expert_intermediate,
                moe.num_experts,
                moe.first_moe_layer,
                cfg.num_hidden_layers,
                None,
            )
        }
        other => {
            return Err(format!(
                "unsupported arch_id {:?} for MoE FITQ pack (expected QwenMoE or GqaDense)",
                other
            ));
        }
    };

    let overlay = match overlay_dir {
        Some(dir) => load_overlay(dir)?,
        None => BTreeMap::new(),
    };
    let ckpt = FitqCheckpoint::open_with_options(fitq_dir, allow_partial, allow_trim, verify_digests)?;

    for l in 0..first_moe_layer {
        for eid in 0..num_experts {
            let gu = ckpt.expert_tensor_name(l, eid, "gate_up");
            let dn = ckpt.expert_tensor_name(l, eid, "down");
            if ckpt.records().contains_key(&gu) || ckpt.records().contains_key(&dn) {
                return Err(format!(
                    "FITQ checkpoint contains routed expert {eid} for dense layer {l} (< first_moe_layer={first_moe_layer})"
                ));
            }
        }
    }

    let mut fitq_layers = BTreeSet::new();
    for l in first_moe_layer..num_layers {
        let mut present = 0usize;
        let expected = num_experts * 2;
        for eid in 0..num_experts {
            let gu = ckpt.expert_tensor_name(l, eid, "gate_up");
            let dn = ckpt.expert_tensor_name(l, eid, "down");
            if ckpt.records().contains_key(&gu) {
                present += 1;
            }
            if ckpt.records().contains_key(&dn) {
                present += 1;
            }
        }
        if present != 0 && present != expected {
            return Err(format!(
                "FITQ checkpoint layer {l} is partially populated ({present}/{expected} expert matrices present)"
            ));
        }
        if present == expected {
            fitq_layers.insert(l);
        }
    }
    if fitq_layers.is_empty() {
        return Err(format!(
            "no FITQ routed expert layers found in {}",
            fitq_dir.display()
        ));
    }
    if !allow_partial {
        for l in first_moe_layer..num_layers {
            if !fitq_layers.contains(&l) {
                return Err(format!(
                    "FITQ checkpoint missing MoE layer {l} (expected all layers {first_moe_layer}..{num_layers} without --allow-partial)"
                ));
            }
        }
    }

    let mut writer = AegonWriter::create(
        out_path,
        base.header.arch_id,
        base.config_bytes(),
        base.tokenizer_bytes(),
    )?;

    let mut used_overlay = BTreeSet::new();
    let mut kept_tensors = BTreeSet::new();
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
            let cfg = qwen4_cfg
                .as_ref()
                .ok_or_else(|| "engram override requested for non-QwenMoE archive".to_string())?;
            if overlay.contains_key(&t.name) {
                return Err(format!(
                    "cannot combine --engram-dtype {} with overlay entry '{}'",
                    engram_dtype_mode_name(engram_dtype_mode),
                    t.name
                ));
            }
            let ndim = t.ndim as usize;
            let shape = &t.shape[..ndim];
            let written = match engram_dtype_mode {
                EngramDTypeMode::Bf16 => stream_fitq_engram_bf16(&ckpt, cfg, shape, &mut writer)
                    .map_err(|e| format!("stream fitq bf16 engram: {e}"))?,
                EngramDTypeMode::Q8 => stream_fitq_engram_q8(&ckpt, cfg, shape, &mut writer)
                    .map_err(|e| format!("stream fitq q8 engram: {e}"))?,
                EngramDTypeMode::Q4 => unreachable!(),
            };
            non_expert_bytes += written;
            ple_bytes += written;
            wrote_engram_override = true;
            kept_tensors.insert(t.name.clone());
        } else if let Some(ov) = overlay.get(&t.name) {
            let bytes = fs::read(&ov.file)
                .map_err(|e| format!("read overlay {}: {e}", ov.file.display()))?;
            writer.add_tensor_with_flags(&t.name, ov.dtype, &ov.shape, ov.flags, &bytes)?;
            used_overlay.insert(t.name.clone());
            kept_tensors.insert(t.name.clone());
            non_expert_bytes += bytes.len() as u64;
            if is_ple {
                ple_bytes += bytes.len() as u64;
            }
        } else {
            let ndim = t.ndim as usize;
            let shape = &t.shape[..ndim];
            let (_, data) = base.tensor(&t.name)?;
            writer.add_tensor_with_flags(&t.name, t.dtype, shape, t.flags, data)?;
            kept_tensors.insert(t.name.clone());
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

    if let Some(cfg) = qwen4_cfg.as_ref()
        && engram_dtype_mode != EngramDTypeMode::Q4
        && !cfg.ple_layers.is_empty()
        && !wrote_engram_override
    {
        return Err(format!(
            "--engram-dtype {} requested but base pack lacks per_layer_token_embd.weight",
            engram_dtype_mode_name(engram_dtype_mode)
        ));
    }

    for name in overlay.keys() {
        if !used_overlay.contains(name) {
            return Err(format!("overlay tensor '{name}' not found in base pack"));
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
                .ok_or_else(|| format!("missing {gu_name}"))?;
            let dn_rec = ckpt
                .records()
                .get(&dn_name)
                .ok_or_else(|| format!("missing {dn_name}"))?;

            let (gu_st_b, gu_sc_b, gu_os_b, gu_sign_in) = match &gu_rec.kind {
                FitqRecordKind::Packed {
                    streams_key,
                    s_row_key,
                    out_signs_key,
                    sign_in,
                    ..
                } => (
                    ckpt.raw_part(streams_key)?.len() as u64,
                    ckpt.raw_part(s_row_key)?.len() as u64,
                    out_signs_key
                        .as_deref()
                        .map(|k| ckpt.raw_part(k).map(|b| b.len() as u64))
                        .transpose()?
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
                    ckpt.raw_part(u8_key)?.len() as u64,
                    ckpt.raw_part(s_row_key)?.len() as u64,
                    out_signs_key
                        .as_deref()
                        .map(|k| ckpt.raw_part(k).map(|b| b.len() as u64))
                        .transpose()?
                        .unwrap_or(0),
                    sign_in.clone(),
                ),
                _ => return Err(format!("unexpected kind for {gu_name}")),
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
                        let sk = sign_in
                            .as_deref()
                            .ok_or_else(|| format!("{dn_name}: missing sign_in"))?;
                        let (_, _, sw) = ckpt.read_signs_words(sk)?;
                        (sw.len() * 4) as u64
                    } else {
                        0
                    };
                    (
                        ckpt.raw_part(streams_key)?.len() as u64,
                        ckpt.raw_part(s_row_key)?.len() as u64,
                        out_signs_key
                            .as_deref()
                            .map(|k| ckpt.raw_part(k).map(|b| b.len() as u64))
                            .transpose()?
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
                        let sk = sign_in
                            .as_deref()
                            .ok_or_else(|| format!("{dn_name}: missing sign_in"))?;
                        let (_, _, sw) = ckpt.read_signs_words(sk)?;
                        (sw.len() * 4) as u64
                    } else {
                        0
                    };
                    (
                        ckpt.raw_part(u8_key)?.len() as u64,
                        ckpt.raw_part(s_row_key)?.len() as u64,
                        out_signs_key
                            .as_deref()
                            .map(|k| ckpt.raw_part(k).map(|b| b.len() as u64))
                            .transpose()?
                            .unwrap_or(0),
                        is_b,
                    )
                }
                _ => return Err(format!("unexpected kind for {dn_name}")),
            };
            exp_streams_bytes += gu_st_b + dn_st_b;
            exp_scales_bytes += gu_sc_b + dn_sc_b;
            exp_out_signs_bytes += gu_os_b + dn_os_b;
            exp_dn_in_signs_bytes += dn_is_b;
            if let Some(sk) = gu_sign_in
                && seen_gu_sign_keys.insert(sk.clone())
            {
                let (_, _, sw) = ckpt.read_signs_words(&sk)?;
                exp_gu_in_signs_bytes += (sw.len() * 4) as u64;
            }

            let (blob, hdr, _, _) = ckpt
                .pack_expert_record(l, eid, hs, inter)
                .map_err(|e| format!("pack layer {l} expert {eid}: {e}"))?;
            let gu_cname = fitq_code_name(hdr.gu_code_id as u8)?;
            let dn_cname = fitq_code_name(hdr.dn_code_id as u8)?;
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
        let idx = writer.begin_streaming_tensor_with_flags(
            &tname,
            DType::Fitq,
            &[cur_rel],
            TENSOR_FLAG_EXPERT_ALIGN_4K,
        )?;
        writer.write_tensor_chunk(idx, &dir_buf)?;
        let mut pad_buf = Vec::new();
        for (blob, &(_, _, padded_len)) in recs.iter().zip(dir_entries.iter()) {
            writer.write_tensor_chunk(idx, blob)?;
            let pad = padded_len as usize - blob.len();
            if pad > 0 {
                if pad_buf.len() < pad {
                    pad_buf.resize(pad, 0);
                }
                writer.write_tensor_chunk(idx, &pad_buf[..pad])?;
            }
        }
        exp_padded_total_bytes += cur_rel;
    }

    writer.finish()?;

    verify_packed_moe_fitq(
        out_path,
        base.header.arch_id,
        first_moe_layer,
        &fitq_layers,
        num_experts,
        hs,
        inter,
        &kept_tensors,
    )?;

    Ok(MoeFitqPackReport {
        fitq_layers: fitq_layers.len(),
        overlay_tensors: used_overlay.len(),
        exp_streams_bytes,
        exp_scales_bytes,
        exp_out_signs_bytes,
        exp_dn_in_signs_bytes,
        exp_gu_in_signs_bytes,
        base_expert_bytes_kept,
        exp_padded_total_bytes,
        non_expert_bytes,
        ple_bytes,
        code_counts,
    })
}

fn f32_to_bf16_round(x: f32) -> u16 {
    let bits = x.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

fn usage() -> ! {
    eprintln!(
        "usage: fitq_pack --base <p00.aegon> --fitq <fitq_dir> --out <out.aegon> [--overlay <dir>] [--engram-dtype q4|q8|bf16] [--allow-partial] [--allow-trim] [--no-verify]\n       fitq_pack --dense (--base <base.aegon> | --hf-dir <hf_dir>) --fitq <fitq_dir> --out <out.aegon> [--allow-partial] [--allow-trim] [--no-verify]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut dense = false;
    let mut base_path: Option<PathBuf> = None;
    let mut hf_dir: Option<PathBuf> = None;
    let mut overlay_dir: Option<PathBuf> = None;
    let mut fitq_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut engram_dtype_mode = EngramDTypeMode::Q4;
    let mut allow_partial = false;
    let mut allow_trim = false;
    let mut verify_digests = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dense" => dense = true,
            "--base" => {
                i += 1;
                base_path = args.get(i).map(PathBuf::from);
            }
            "--hf-dir" => {
                i += 1;
                hf_dir = args.get(i).map(PathBuf::from);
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
    if dense {
        if overlay_dir.is_some() || engram_dtype_mode != EngramDTypeMode::Q4 {
            eprintln!("--dense does not support --overlay or --engram-dtype");
            usage();
        }
        let fitq_dir = fitq_dir.unwrap_or_else(|| usage());
        let out_path = out_path.unwrap_or_else(|| usage());
        let report = match (base_path, hf_dir) {
            (Some(base), None) => pack_dense_fitq_from_base(
                &base,
                &fitq_dir,
                &out_path,
                allow_partial,
                allow_trim,
                verify_digests,
            ),
            (None, Some(hf)) => pack_dense_fitq_from_hf(
                &hf,
                &fitq_dir,
                &out_path,
                allow_partial,
                allow_trim,
                verify_digests,
            ),
            _ => usage(),
        }
        .unwrap_or_else(|e| {
            eprintln!("dense fitq pack failed: {e}");
            std::process::exit(1);
        });
        let gb = |b: u64| -> f64 { b as f64 / 1e9 };
        println!("mode=dense");
        println!("fitq_tensors={}", report.fitq_tensors);
        println!("kept_tensors={}", report.kept_tensors);
        println!("fitq_bytes={} ({:.6} GB)", report.fitq_bytes, gb(report.fitq_bytes));
        println!("kept_bytes={} ({:.6} GB)", report.kept_bytes, gb(report.kept_bytes));
        let total = report.fitq_bytes + report.kept_bytes;
        println!("total_bytes={total} ({:.6} GB)", gb(total));
        let hist: Vec<String> = report
            .code_counts
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("code_counts={}", hist.join(","));
        if !report.unmatched_records.is_empty() {
            eprintln!(
                "warning: {} unmatched FITQ records skipped: {}",
                report.unmatched_records.len(),
                report.unmatched_records.join(", ")
            );
        }
        return;
    }
    if hf_dir.is_some() {
        eprintln!("--hf-dir requires --dense");
        usage();
    }
    let base_path = base_path.unwrap_or_else(|| usage());
    let fitq_dir = fitq_dir.unwrap_or_else(|| usage());
    let out_path = out_path.unwrap_or_else(|| usage());

    let report = pack_moe_fitq(
        &base_path,
        &fitq_dir,
        &out_path,
        overlay_dir.as_deref(),
        engram_dtype_mode,
        allow_partial,
        allow_trim,
        verify_digests,
    )
    .unwrap_or_else(|e| {
        eprintln!("fitq pack failed: {e}");
        std::process::exit(1);
    });

    let exp_real_total = report.exp_streams_bytes
        + report.exp_scales_bytes
        + report.exp_out_signs_bytes
        + report.exp_dn_in_signs_bytes
        + report.exp_gu_in_signs_bytes
        + report.base_expert_bytes_kept;
    let total_real = exp_real_total + report.non_expert_bytes;
    let total_padded = report.exp_padded_total_bytes + report.base_expert_bytes_kept + report.non_expert_bytes;
    let gb = |b: u64| -> f64 { b as f64 / 1e9 };
    println!("fitq_layers={}", report.fitq_layers);
    println!("overlay_tensors={}", report.overlay_tensors);
    println!("experts_streams_bytes={} ({:.6} GB)", report.exp_streams_bytes, gb(report.exp_streams_bytes));
    println!("experts_scales_bytes={} ({:.6} GB)", report.exp_scales_bytes, gb(report.exp_scales_bytes));
    println!("experts_out_signs_bytes={} ({:.6} GB)", report.exp_out_signs_bytes, gb(report.exp_out_signs_bytes));
    println!("experts_down_in_signs_bytes={} ({:.6} GB)", report.exp_dn_in_signs_bytes, gb(report.exp_dn_in_signs_bytes));
    println!("experts_gu_in_signs_shared_bytes={} ({:.6} GB)", report.exp_gu_in_signs_bytes, gb(report.exp_gu_in_signs_bytes));
    if report.base_expert_bytes_kept > 0 {
        println!("experts_base_kept_bytes={} ({:.6} GB)", report.base_expert_bytes_kept, gb(report.base_expert_bytes_kept));
    }
    println!("experts_real_total_bytes={exp_real_total} ({:.6} GB)", gb(exp_real_total));
    println!("experts_padded_total_bytes={} ({:.6} GB)", report.exp_padded_total_bytes, gb(report.exp_padded_total_bytes));
    println!("non_expert_bytes={} ({:.6} GB)", report.non_expert_bytes, gb(report.non_expert_bytes));
    println!("non_expert_ple_bytes={} ({:.6} GB)", report.ple_bytes, gb(report.ple_bytes));
    println!(
        "non_expert_other_bytes={} ({:.6} GB)",
        report.non_expert_bytes - report.ple_bytes,
        gb(report.non_expert_bytes - report.ple_bytes)
    );
    println!("total_real_bytes={total_real} ({:.6} GB)", gb(total_real));
    println!("total_padded_bytes={total_padded} ({:.6} GB)", gb(total_padded));
    let hist: Vec<String> = report
        .code_counts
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

    fn test_gqa_moe_cfg(num_layers: usize, first_moe_layer: usize, num_experts: usize) -> Qwen35Config {
        use aegon_core::config::MoeFfnConfig;
        Qwen35Config {
            vocab_size: 8,
            hidden_size: 64,
            intermediate_size: 64,
            num_hidden_layers: num_layers,
            full_attention_interval: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            rotary_dim: 16,
            mrope_sections: Qwen35Config::default_mrope_sections(16),
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
            qk_norm: false,
            gated_attention: true,
            attention_scale: Qwen35Config::default_attention_scale(32),
            moe: Some(MoeFfnConfig {
                num_experts,
                top_k: 2,
                expert_intermediate: 64,
                shared_intermediate: 64,
                first_moe_layer,
                routed_scaling: 2.5,
                norm_eps: 1e-20,
            }),
            conv_mix: None,
        }
    }

    fn write_fitq_moe_ckpt(
        dir: &Path,
        layers_prefix: &str,
        experts_name: &str,
        moe_layers: &[usize],
        num_experts: usize,
        hs: usize,
        inter: usize,
    ) {
        let mut specs = Vec::new();
        for &l in moe_layers {
            for eid in 0..num_experts {
                specs.push((l, eid, "gate_up"));
                specs.push((l, eid, "down"));
            }
        }
        write_fitq_moe_ckpt_selected(dir, layers_prefix, experts_name, &specs, hs, inter);
    }

    fn write_fitq_moe_ckpt_selected(
        dir: &Path,
        layers_prefix: &str,
        experts_name: &str,
        specs: &[(usize, usize, &str)],
        hs: usize,
        inter: usize,
    ) {
        use aegon_core::fitq::fitq_code_by_name;
        let _ = fs::remove_dir_all(dir);
        fs::create_dir_all(dir).unwrap();
        let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut t_entries = Vec::new();
        let mut ts_entries = Vec::new();

        let in_sign_name = format!("{layers_prefix}shared_in_signs");
        let in_sign_words = vec![0x5A3C_96F0u32; hs.div_ceil(32)];
        let in_sign_bytes: Vec<u8> = in_sign_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        owned.push((in_sign_name.clone(), "U32".into(), vec![in_sign_words.len() as u64], in_sign_bytes.clone()));
        t_entries.push(format!(
            "\"{in_sign_name}\":{{\"block\":64,\"kind\":\"signs\",\"layer\":-1,\"n\":{hs},\"parts\":{{\"bits\":\"{in_sign_name}\"}},\"role\":\"sign\",\"shape\":[{}],\"shard\":0}}",
            in_sign_words.len()
        ));
        ts_entries.push(format!("\"{in_sign_name}\":\"{}\"", sha256_hex(&in_sign_bytes)));

        let codes = ["fq2", "fq3"];
        for &(l, eid, part) in specs {
            let exp_prefix = if experts_name.contains("{l}") {
                experts_name.replace("{l}", &l.to_string())
            } else {
                format!("{layers_prefix}{l}.{experts_name}")
            };
            let exp_prefix = exp_prefix.trim_end_matches('.');
            let cs = fitq_code_by_name(codes[(l + eid) % codes.len()]).unwrap();
            let (rows, cols, use_in_sign) = if part == "gate_up" {
                (2 * inter, hs, true)
            } else {
                (hs, inter, false)
            };
            let tname = format!("{exp_prefix}.{eid}.{part}");
            let n_words = (rows / 16) * (cols / 16) * cs.words_per_tile;
            let streams: Vec<u8> = (0..n_words)
                .flat_map(|w| {
                    ((l * 1000 + eid * 100 + w) as u32)
                        .wrapping_mul(0x9E37_79B9)
                        .to_le_bytes()
                })
                .collect();
            let s_row: Vec<u8> = (0..rows)
                .flat_map(|r| (0.02f32 + 0.001 * (r % 7) as f32).to_le_bytes())
                .collect();
            let st_key = format!("{tname}.streams");
            let sr_key = format!("{tname}.s_row");
            owned.push((st_key.clone(), "U32".into(), vec![n_words as u64], streams.clone()));
            owned.push((sr_key.clone(), "F32".into(), vec![rows as u64], s_row.clone()));
            let (rot_in, sign_in_json) = if use_in_sign {
                (64usize, format!("\"{in_sign_name}\""))
            } else {
                (1usize, "null".to_string())
            };
            let mut combined = Vec::with_capacity(s_row.len() + streams.len());
            combined.extend_from_slice(&s_row);
            combined.extend_from_slice(&streams);
            let part_sha = sha256_hex(&combined);
            let parts_json = format!("\"s_row\":\"{sr_key}\",\"streams\":\"{st_key}\"");
            t_entries.push(format!(
                "\"{tname}\":{{\"code\":\"{}\",\"kind\":\"packed\",\"layer\":{l},\"parts\":{{{parts_json}}},\"role\":\"expert\",\"rot_in\":{rot_in},\"rot_out\":1,\"shape\":[{rows},{cols}],\"shard\":0,\"sign_in\":{sign_in_json},\"tile_order\":\"input_major\",\"unit\":{}}}",
                cs.name,
                cs.default_unit
            ));
            ts_entries.push(format!("\"{tname}\":\"{part_sha}\""));
        }

        let refs: Vec<(&str, &str, &[u64], &[u8])> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        let (shard_bytes, data_off) = make_st_shard(&refs);
        let shard_name = "model-00000-of-00001.safetensors";
        fs::write(dir.join(shard_name), &shard_bytes).unwrap();
        let shard_sha = sha256_hex(&shard_bytes);

        let tensors_json = format!("{{{}}}", t_entries.join(","));
        let ts_json = format!("{{{}}}", ts_entries.join(","));
        let tensors_val = parse_json(tensors_json.as_bytes()).unwrap();
        let ts_val = parse_json(ts_json.as_bytes()).unwrap();
        let weights_sha = compute_weights_sha256_v2(&tensors_val, &ts_val).unwrap();
        let zero_sig = "0".repeat(64);
        let mk_manifest = |sig: &str| {
            format!(
                "{{\"format\":\"FITQ\",\"meta\":{{\"a8_block_size\":128,\"names\":{{\"embedding\":\"model.embed_tokens.weight\",\"experts\":\"{experts_name}\",\"head\":\"lm_head.weight\",\"layers\":\"{layers_prefix}\"}},\"partial\":null,\"shards\":[{{\"bytes\":{},\"data_offset\":{data_off},\"file\":\"{shard_name}\",\"sha256\":\"{shard_sha}\"}}],\"signature\":\"{sig}\",\"tensor_sha256\":{ts_json},\"weights_sha256\":\"{weights_sha}\"}},\"tensors\":{tensors_json},\"tile_order\":\"input_major\",\"version\":2}}",
                shard_bytes.len()
            )
        };
        let sig = sha256_hex(mk_manifest(&zero_sig).as_bytes());
        fs::write(dir.join("fitq_manifest.json"), mk_manifest(&sig).as_bytes()).unwrap();
    }

    fn write_synth_gqa_moe_base(path: &Path, cfg: &Qwen35Config, use_3d_legacy: bool) {
        let mut wr = AegonWriter::create(path, ArchId::GqaDense, &cfg.to_json_bytes(), b"").unwrap();
        let hs = cfg.hidden_size;
        let moe = cfg.moe.as_ref().unwrap();
        let dummy_f32 = |n: usize, v: f32| -> Vec<u8> {
            (0..n).flat_map(|_| v.to_le_bytes()).collect()
        };
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &dummy_f32(hs, 1.0))
            .unwrap();
        wr.add_tensor("token_embd.weight", DType::F32, &[cfg.vocab_size as u64, hs as u64], &dummy_f32(cfg.vocab_size * hs, 0.1))
            .unwrap();
        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &dummy_f32(hs, 1.0))
                .unwrap();
            if l < moe.first_moe_layer {
                wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::F32, &[cfg.intermediate_size as u64, hs as u64], &dummy_f32(cfg.intermediate_size * hs, 0.2))
                    .unwrap();
            } else {
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[moe.num_experts as u64, hs as u64], &dummy_f32(moe.num_experts * hs, 0.05))
                    .unwrap();
                wr.add_tensor(&format!("{p}.exp_probs_b.bias"), DType::F32, &[moe.num_experts as u64], &dummy_f32(moe.num_experts, 0.01))
                    .unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::F32, &[moe.shared_intermediate as u64, hs as u64], &dummy_f32(moe.shared_intermediate * hs, 0.03))
                    .unwrap();
                if use_3d_legacy {
                    wr.add_tensor(&format!("{p}.ffn_gate_exps.weight"), DType::F32, &[moe.num_experts as u64, moe.expert_intermediate as u64, hs as u64], &dummy_f32(moe.num_experts * moe.expert_intermediate * hs, 0.0))
                        .unwrap();
                    wr.add_tensor(&format!("{p}.ffn_up_exps.weight"), DType::F32, &[moe.num_experts as u64, moe.expert_intermediate as u64, hs as u64], &dummy_f32(moe.num_experts * moe.expert_intermediate * hs, 0.0))
                        .unwrap();
                    wr.add_tensor(&format!("{p}.ffn_down_exps.weight"), DType::F32, &[moe.num_experts as u64, hs as u64, moe.expert_intermediate as u64], &dummy_f32(moe.num_experts * hs * moe.expert_intermediate, 0.0))
                        .unwrap();
                } else {
                    let stride = aegon_core::format::ExpertDType::Q2G64
                        .record_bytes(hs, moe.expert_intermediate);
                    wr.add_tensor(
                        &format!("{p}.exps_q2g64"),
                        DType::Q2G64,
                        &[moe.num_experts as u64, stride as u64],
                        &vec![0u8; moe.num_experts * stride],
                    )
                    .unwrap();
                    let map_bytes: Vec<u8> = (0..moe.num_experts)
                        .flat_map(|e| (e as u16).to_le_bytes())
                        .collect();
                    wr.add_tensor(
                        &format!("{p}.exps_map"),
                        DType::U16,
                        &[moe.num_experts as u64],
                        &map_bytes,
                    )
                    .unwrap();
                }
            }
        }
        wr.finish().unwrap();
    }

    #[test]
    fn pack_moe_fitq_gqa_dense_preserves_layer0_and_packs_moe_layers() {
        let cfg = test_gqa_moe_cfg(3, 1, 2);
        let pid = std::process::id();
        for (tag, layers_pfx, exp_name, use_3d) in [
            ("template_minicpm", "model.layers.", "model.layers.{l}.mlp.experts.", false),
            ("template_qwen4", "model.language_model.layers.", "model.language_model.layers.{l}.mlp.experts.", true),
            ("relative_mlp", "model.layers.", "mlp.experts", false),
        ] {
            let base = env::temp_dir().join(format!("aegon_gqa_moe_base_{tag}_{pid}.aegon"));
            let ckpt_dir = env::temp_dir().join(format!("aegon_gqa_moe_ckpt_{tag}_{pid}"));
            let out = env::temp_dir().join(format!("aegon_gqa_moe_out_{tag}_{pid}.aegon"));
            let ov_dir = env::temp_dir().join(format!("aegon_gqa_moe_ov_{tag}_{pid}"));
            write_synth_gqa_moe_base(&base, &cfg, use_3d);
            write_fitq_moe_ckpt(&ckpt_dir, layers_pfx, exp_name, &[1, 2], 2, 64, 64);

            let _ = fs::remove_dir_all(&ov_dir);
            fs::create_dir_all(&ov_dir).unwrap();
            let ov_bytes: Vec<u8> = (0..64).flat_map(|_| 1.5f32.to_le_bytes()).collect();
            fs::write(ov_dir.join("out_norm.bin"), &ov_bytes).unwrap();
            fs::write(
                ov_dir.join("index.json"),
                "[{\"name\":\"output_norm.weight\",\"dtype\":\"F32\",\"shape\":[64],\"flags\":0,\"file\":\"out_norm.bin\"}]",
            )
            .unwrap();

            let report = pack_moe_fitq(
                &base,
                &ckpt_dir,
                &out,
                Some(&ov_dir),
                EngramDTypeMode::Q4,
                false,
                false,
                true,
            )
            .unwrap();
            assert_eq!(report.fitq_layers, 2, "{tag}");
            assert_eq!(report.overlay_tensors, 1, "{tag}");

            let ws = WeightSource::open(&out).unwrap();
            assert!(!ws.has_fitq_experts(0), "{tag}: layer 0 dense must not have exps_fitq");
            assert!(ws.has_tensor("blk.0.ffn_gate.weight"), "{tag}: layer 0 dense MLP lost");
            for l in [1usize, 2] {
                assert!(ws.has_fitq_experts(l), "{tag}: layer {l} missing exps_fitq");
                assert_eq!(ws.fitq_expert_count(l).unwrap(), 2);
                assert!(ws.has_tensor(&format!("blk.{l}.ffn_gate_inp.weight")));
                assert!(ws.has_tensor(&format!("blk.{l}.exp_probs_b.bias")));
                assert!(ws.has_tensor(&format!("blk.{l}.ffn_gate_shexp.weight")));
                assert!(!ws.has_tensor(&format!("blk.{l}.exps_q2g64")));
                assert!(!ws.has_tensor(&format!("blk.{l}.exps_map")));
                assert!(!ws.has_tensor(&format!("blk.{l}.ffn_gate_exps.weight")));
                for eid in 0..2 {
                    let loc = ws.fitq_expert_location(l, eid).unwrap();
                    assert!(loc.aligned_4k);
                    assert_eq!(loc.file_offset % EXPERT_ALIGN, 0);
                    let hdr = ws.fitq_expert_header(l, eid).unwrap();
                    hdr.validate_against_dims(64, 64).unwrap();
                }
            }
            assert_eq!(ws.read_f32_vec("output_norm.weight").unwrap(), vec![1.5f32; 64]);

            let _ = fs::remove_file(&base);
            let _ = fs::remove_file(&out);
            let _ = fs::remove_dir_all(&ckpt_dir);
            let _ = fs::remove_dir_all(&ov_dir);
        }
    }

    #[test]
    fn pack_moe_fitq_rejects_invalid_gqa_dense_cases() {
        let pid = std::process::id();
        let cfg = test_gqa_moe_cfg(3, 1, 2);
        let base = env::temp_dir().join(format!("aegon_gqa_moe_rej_base_{pid}.aegon"));
        let ckpt_dense_l0 = env::temp_dir().join(format!("aegon_gqa_moe_rej_l0_{pid}"));
        let out = env::temp_dir().join(format!("aegon_gqa_moe_rej_out_{pid}.aegon"));
        write_synth_gqa_moe_base(&base, &cfg, false);
        write_fitq_moe_ckpt(&ckpt_dense_l0, "model.layers.", "model.layers.{l}.mlp.experts.", &[0, 1], 2, 64, 64);

        assert!(
            pack_moe_fitq(&base, &ckpt_dense_l0, &out, None, EngramDTypeMode::Q8, false, false, true)
                .unwrap_err()
                .contains("--engram-dtype")
        );
        assert!(
            pack_moe_fitq(&base, &ckpt_dense_l0, &out, None, EngramDTypeMode::Bf16, false, false, true)
                .unwrap_err()
                .contains("--engram-dtype")
        );
        assert!(
            pack_moe_fitq(&base, &ckpt_dense_l0, &out, None, EngramDTypeMode::Q4, false, false, true)
                .unwrap_err()
                .contains("dense layer 0")
        );

        let mut dense_cfg = cfg.clone();
        dense_cfg.moe = None;
        let dense_base = env::temp_dir().join(format!("aegon_gqa_non_moe_base_{pid}.aegon"));
        let mut wr = AegonWriter::create(&dense_base, ArchId::GqaDense, &dense_cfg.to_json_bytes(), b"").unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[64], &vec![0u8; 256]).unwrap();
        wr.finish().unwrap();
        assert!(
            pack_moe_fitq(&dense_base, &ckpt_dense_l0, &out, None, EngramDTypeMode::Q4, false, false, true)
                .unwrap_err()
                .contains("no MoE config")
        );

        let bad_arch_base = env::temp_dir().join(format!("aegon_bad_arch_base_{pid}.aegon"));
        let mut wr2 = AegonWriter::create(&bad_arch_base, ArchId::Gemma4Text, b"{}", b"").unwrap();
        wr2.add_tensor("output_norm.weight", DType::F32, &[64], &vec![0u8; 256]).unwrap();
        wr2.finish().unwrap();
        assert!(
            pack_moe_fitq(&bad_arch_base, &ckpt_dense_l0, &out, None, EngramDTypeMode::Q4, false, false, true)
                .unwrap_err()
                .contains("unsupported arch_id")
        );

        let _ = fs::remove_file(&base);
        let _ = fs::remove_file(&dense_base);
        let _ = fs::remove_file(&bad_arch_base);
        let _ = fs::remove_file(&out);
        let _ = fs::remove_dir_all(&ckpt_dense_l0);
    }

    #[test]
    fn pack_moe_fitq_rejects_dense_eid1_partial_layer_and_missing_moe_layer() {
        let pid = std::process::id();
        let cfg = test_gqa_moe_cfg(3, 1, 2);
        let base = env::temp_dir().join(format!("aegon_gqa_moe_m4_base_{pid}.aegon"));
        let out = env::temp_dir().join(format!("aegon_gqa_moe_m4_out_{pid}.aegon"));
        write_synth_gqa_moe_base(&base, &cfg, false);

        let ckpt_dense_e1 = env::temp_dir().join(format!("aegon_gqa_moe_m4_de1_{pid}"));
        write_fitq_moe_ckpt_selected(
            &ckpt_dense_e1,
            "model.layers.",
            "model.layers.{l}.mlp.experts.",
            &[
                (0, 1, "gate_up"),
                (1, 0, "gate_up"),
                (1, 0, "down"),
                (1, 1, "gate_up"),
                (1, 1, "down"),
                (2, 0, "gate_up"),
                (2, 0, "down"),
                (2, 1, "gate_up"),
                (2, 1, "down"),
            ],
            64,
            64,
        );
        let err_e1 = pack_moe_fitq(&base, &ckpt_dense_e1, &out, None, EngramDTypeMode::Q4, false, false, true)
            .unwrap_err();
        assert!(err_e1.contains("expert 1") && err_e1.contains("dense layer 0"), "unexpected: {err_e1}");

        let ckpt_partial_l2 = env::temp_dir().join(format!("aegon_gqa_moe_m4_pl2_{pid}"));
        write_fitq_moe_ckpt_selected(
            &ckpt_partial_l2,
            "model.layers.",
            "model.layers.{l}.mlp.experts.",
            &[
                (1, 0, "gate_up"),
                (1, 0, "down"),
                (1, 1, "gate_up"),
                (1, 1, "down"),
                (2, 1, "gate_up"),
                (2, 1, "down"),
            ],
            64,
            64,
        );
        let err_p = pack_moe_fitq(&base, &ckpt_partial_l2, &out, None, EngramDTypeMode::Q4, true, false, true)
            .unwrap_err();
        assert!(err_p.contains("partially populated") && err_p.contains("layer 2"), "unexpected: {err_p}");

        let ckpt_missing_l2 = env::temp_dir().join(format!("aegon_gqa_moe_m4_ml2_{pid}"));
        write_fitq_moe_ckpt(&ckpt_missing_l2, "model.layers.", "model.layers.{l}.mlp.experts.", &[1], 2, 64, 64);
        let err_m = pack_moe_fitq(&base, &ckpt_missing_l2, &out, None, EngramDTypeMode::Q4, false, false, true)
            .unwrap_err();
        assert!(err_m.contains("missing MoE layer 2"), "unexpected: {err_m}");

        let _ = fs::remove_file(&base);
        let _ = fs::remove_file(&out);
        let _ = fs::remove_dir_all(&ckpt_dense_e1);
        let _ = fs::remove_dir_all(&ckpt_partial_l2);
        let _ = fs::remove_dir_all(&ckpt_missing_l2);
    }
}
