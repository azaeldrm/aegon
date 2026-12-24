//! Vision encoder tensors.

use super::*;

// ---------------------------------------------------------------------------
// Vision encoder packing helpers
// ---------------------------------------------------------------------------

pub(super) struct PlannedVisionTensor {
    pub(super) name: String,
    pub(super) shape: Vec<u64>,
    pub(super) out_dtype: DType,
    convert_f32_to_f16: bool,
    pub(super) out_bytes: u64,
}

pub(super) fn open_vision_weights(path: &Path) -> Result<VisionWeights, PackError> {
    VisionWeights::open_gguf(path).map_err(|e| {
        if e.starts_with("open ") || e.starts_with("stat ") || e.starts_with("mmap failed:") {
            PackError::Io(e)
        } else {
            PackError::Format(e)
        }
    })
}

pub(super) fn validate_vision_compat(
    text_arch: ModelArch,
    hidden_size: usize,
    vw: &VisionWeights,
) -> Result<(), PackError> {
    let expected = match text_arch {
        ModelArch::Gemma4 => VisionArch::Gemma4,
        ModelArch::Qwen35 => VisionArch::Qwen35,
        ModelArch::Qwen4Moe | ModelArch::GqaDense => {
            return Err(PackError::Format(
                "vision encoder packing is only supported for Gemma 4 and Qwen3.5 text models".into(),
            ));
        }
    };
    if vw.cfg.arch != expected {
        return Err(PackError::Format(format!(
            "vision architecture {:?} does not match text architecture {:?}",
            vw.cfg.arch, text_arch
        )));
    }
    if vw.cfg.out_dim != hidden_size {
        return Err(PackError::Format(format!(
            "vision out_dim {} does not match text hidden_size {hidden_size}",
            vw.cfg.out_dim
        )));
    }
    Ok(())
}

/// True if every F32 value in `raw_f32` is finite and converts to F16 with max error < 1e-3 * max_abs.
fn can_downcast_f32_to_f16(raw_f32: &[u8]) -> bool {
    if raw_f32.is_empty() || raw_f32.len() % 4 != 0 {
        return false;
    }
    let mut max_abs = 0.0f32;
    let mut max_err = 0.0f32;
    for ch in raw_f32.chunks_exact(4) {
        let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        if !v.is_finite() {
            return false;
        }
        let r = f16_to_f32(f32_to_f16(v));
        if !r.is_finite() {
            return false;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        let err = (v - r).abs();
        if err > max_err {
            max_err = err;
        }
    }
    max_abs > 0.0 && max_err < 1e-3 * max_abs
}

pub(super) fn plan_vision_tensors(vw: &VisionWeights) -> Result<(Vec<PlannedVisionTensor>, u64), PackError> {
    let names = vw.tensor_names();
    let mut plan = Vec::with_capacity(names.len());
    let mut total_bytes = 0u64;
    for name in names {
        if name.len() > 63 {
            return Err(PackError::Format(format!(
                "vision tensor name '{name}' exceeds 63-byte .aegon limit"
            )));
        }
        let dims = vw.dims(&name).map_err(PackError::Format)?;
        if dims.is_empty() || dims.len() > 4 {
            return Err(PackError::Format(format!(
                "vision tensor '{name}' has unsupported rank {}",
                dims.len()
            )));
        }
        let (raw, is_f16) = vw.raw(&name).map_err(PackError::Format)?;
        let (out_dtype, convert_f32_to_f16, out_bytes) = if is_f16 {
            (DType::F16, false, raw.len() as u64)
        } else if name == "v.position_embd.weight" && can_downcast_f32_to_f16(raw) {
            (DType::F16, true, (raw.len() / 2) as u64)
        } else {
            (DType::F32, false, raw.len() as u64)
        };
        total_bytes = total_bytes.saturating_add(out_bytes);
        plan.push(PlannedVisionTensor {
            name,
            shape: dims.into_iter().map(|d| d as u64).collect(),
            out_dtype,
            convert_f32_to_f16,
            out_bytes,
        });
    }
    Ok((plan, total_bytes))
}

pub(super) fn embed_vision_config_json(
    cfg_bytes: &[u8],
    vision_cfg: &VisionConfig,
) -> Result<Vec<u8>, PackError> {
    let trimmed_end = cfg_bytes
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .ok_or_else(|| PackError::Format("text model config JSON is empty".into()))?;
    if cfg_bytes[trimmed_end] != b'}' {
        return Err(PackError::Format(
            "text model config JSON does not end with '}'".into(),
        ));
    }
    let prefix = &cfg_bytes[..trimmed_end];
    let has_entries = prefix
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map(|i| prefix[i] != b'{')
        .unwrap_or(false);
    let vision_json = vision_cfg.to_json();
    let mut out = Vec::with_capacity(trimmed_end + vision_json.len() + 16);
    out.extend_from_slice(prefix);
    if has_entries {
        out.push(b',');
    }
    out.extend_from_slice(b"\"vision\":");
    out.extend_from_slice(vision_json.as_bytes());
    out.push(b'}');
    Ok(out)
}

pub(super) fn pack_vision_tensors(
    vw: &VisionWeights,
    plan: &[PlannedVisionTensor],
    verbose: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<(), PackError> {
    const CHUNK_BYTES: usize = 4 * 1024 * 1024;
    let mut f16_buf: Vec<u8> = Vec::new();
    let total_tensors = plan.len();

    for (idx, item) in plan.iter().enumerate() {
        let stage = format!("Packing vision ({}/{})", idx + 1, total_tensors);
        let (raw, _is_f16) = vw.raw(&item.name).map_err(PackError::Format)?;
        let tidx = writer
            .begin_streaming_tensor(&item.name, item.out_dtype, &item.shape)
            .map_err(PackError::Io)?;

        if item.convert_f32_to_f16 {
            let in_chunk = CHUNK_BYTES * 2;
            if f16_buf.len() < CHUNK_BYTES {
                f16_buf.resize(CHUNK_BYTES, 0);
            }
            for src_chunk in raw.chunks(in_chunk) {
                let mut off = 0usize;
                for c in src_chunk.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let h = f32_to_f16(v).to_le_bytes();
                    f16_buf[off] = h[0];
                    f16_buf[off + 1] = h[1];
                    off += 2;
                }
                writer
                    .write_tensor_chunk(tidx, &f16_buf[..off])
                    .map_err(PackError::Io)?;
                tracker.advance(off as u64, stage.clone())?;
            }
        } else {
            for src_chunk in raw.chunks(CHUNK_BYTES) {
                writer
                    .write_tensor_chunk(tidx, src_chunk)
                    .map_err(PackError::Io)?;
                tracker.advance(src_chunk.len() as u64, stage.clone())?;
            }
        }

        match item.out_dtype {
            DType::F16 => {
                stats.f16_tensors += 1;
                stats.f16_bytes += item.out_bytes;
            }
            DType::F32 => {
                stats.f32_tensors += 1;
                stats.f32_bytes += item.out_bytes;
            }
            _ => {}
        }
    }
    if verbose {
        eprintln!("  Packed {total_tensors} vision tensors");
    }
    Ok(())
}
