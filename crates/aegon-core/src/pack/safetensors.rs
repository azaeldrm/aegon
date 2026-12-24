//! Reading safetensors files and shard sets.

use super::*;

// ---------------------------------------------------------------------------
// Safetensors helpers
// ---------------------------------------------------------------------------

pub(super) struct StTensorInfo {
    pub(super) dtype: String,
    pub(super) shape: Vec<u64>,
    pub(super) data_start: u64,
    pub(super) data_end: u64,
}

pub(super) fn parse_safetensors_header(file: &mut File) -> Result<(u64, HashMap<String, StTensorInfo>), PackError> {
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| PackError::Io(e.to_string()))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr_bytes)
        .map_err(|e| PackError::Io(e.to_string()))?;
    let data_base = 8 + hdr_len;

    let root = parse_json(&hdr_bytes).map_err(PackError::Format)?;
    let obj = root
        .as_obj()
        .ok_or_else(|| PackError::Format("safetensors header is not a JSON object".into()))?;
    let mut map = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| PackError::Format(format!("missing dtype for {k}")))?
            .to_string();
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| PackError::Format(format!("missing shape for {k}")))?
            .iter()
            .filter_map(JsonValue::as_u64)
            .collect();
        let offs = v
            .get("data_offsets")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| PackError::Format(format!("missing data_offsets for {k}")))?;
        if offs.len() < 2 {
            return Err(PackError::Format(format!("bad data_offsets for {k}")));
        }
        let s = offs[0]
            .as_u64()
            .ok_or_else(|| PackError::Format("bad offset[0]".into()))?;
        let e = offs[1]
            .as_u64()
            .ok_or_else(|| PackError::Format("bad offset[1]".into()))?;
        map.insert(
            k.clone(),
            StTensorInfo {
                dtype,
                shape,
                data_start: data_base + s,
                data_end: data_base + e,
            },
        );
    }
    Ok((data_base, map))
}

pub(super) fn decode_raw_to_f32(raw: &[u8], dtype: &str, out: &mut [f32]) -> Result<(), String> {
    match dtype {
        "BF16" => {
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        "F16" => {
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        "F32" => {
            for (i, ch) in raw.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        other => return Err(format!("unsupported safetensors dtype {other}")),
    }
    Ok(())
}

pub(super) fn elem_size(dtype: &str) -> usize {
    match dtype {
        "BF16" | "F16" => 2,
        "F32" => 4,
        _ => 2,
    }
}

pub(super) fn read_tensor_f32(file: &mut File, info: &StTensorInfo) -> Result<Vec<f32>, PackError> {
    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    file.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    file.read_exact(&mut raw)
        .map_err(|e| PackError::Io(e.to_string()))?;
    let n_elems: usize = info.shape.iter().map(|&x| x as usize).product();
    let mut out = vec![0.0f32; n_elems];
    decode_raw_to_f32(&raw, &info.dtype, &mut out).map_err(PackError::Format)?;
    Ok(out)
}

pub(super) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // Quiet NaN
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

// ---------------------------------------------------------------------------
// Sharded Safetensors reader & HF GqaDense (Llama / Granite) packer
// ---------------------------------------------------------------------------

pub(super) struct StShardSet {
    pub(super) files: Vec<File>,
    pub(super) tensors: HashMap<String, (usize, StTensorInfo)>,
}

impl StShardSet {
    pub(super) fn open(model_dir: &Path) -> Result<Self, PackError> {
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let idx_bytes = std::fs::read(&index_path)
                .map_err(|e| PackError::Io(format!("read {}: {e}", index_path.display())))?;
            let idx_root = parse_json(&idx_bytes).map_err(PackError::Format)?;
            let weight_map = idx_root
                .get("weight_map")
                .and_then(JsonValue::as_obj)
                .ok_or_else(|| {
                    PackError::Format("model.safetensors.index.json missing weight_map".into())
                })?;
            let mut shard_names: Vec<String> = weight_map
                .values()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            shard_names.sort();
            shard_names.dedup();
            if shard_names.is_empty() {
                return Err(PackError::Format(
                    "model.safetensors.index.json weight_map is empty".into(),
                ));
            }
            let mut files = Vec::with_capacity(shard_names.len());
            let mut shard_idx_by_name: HashMap<String, usize> =
                HashMap::with_capacity(shard_names.len());
            let mut shard_maps: Vec<HashMap<String, StTensorInfo>> =
                Vec::with_capacity(shard_names.len());
            for (sidx, fname) in shard_names.iter().enumerate() {
                let spath = model_dir.join(fname);
                let mut f = File::open(&spath)
                    .map_err(|e| PackError::Io(format!("open {}: {e}", spath.display())))?;
                let (_, smap) = parse_safetensors_header(&mut f)?;
                shard_idx_by_name.insert(fname.clone(), sidx);
                files.push(f);
                shard_maps.push(smap);
            }
            let mut tensors = HashMap::with_capacity(weight_map.len());
            for (tname, fval) in weight_map {
                let fname = fval.as_str().ok_or_else(|| {
                    PackError::Format(format!("non-string shard name for '{tname}'"))
                })?;
                let sidx = shard_idx_by_name[fname];
                let info = shard_maps[sidx].remove(tname).ok_or_else(|| {
                    PackError::Format(format!(
                        "tensor '{tname}' listed in index under '{fname}' not found in shard header"
                    ))
                })?;
                tensors.insert(tname.clone(), (sidx, info));
            }
            return Ok(Self { files, tensors });
        }

        let single = if model_dir.join("model.safetensors").exists() {
            model_dir.join("model.safetensors")
        } else if model_dir.join("model-00000-of-00001.safetensors").exists() {
            model_dir.join("model-00000-of-00001.safetensors")
        } else {
            return Err(PackError::Io(format!(
                "no model.safetensors.index.json, model.safetensors, or model-00000-of-00001.safetensors in {}",
                model_dir.display()
            )));
        };
        let mut f = File::open(&single)
            .map_err(|e| PackError::Io(format!("open {}: {e}", single.display())))?;
        let (_, smap) = parse_safetensors_header(&mut f)?;
        let tensors = smap.into_iter().map(|(k, v)| (k, (0usize, v))).collect();
        Ok(Self {
            files: vec![f],
            tensors,
        })
    }

    pub(super) fn info(&self, name: &str) -> Result<&StTensorInfo, PackError> {
        self.tensors
            .get(name)
            .map(|(_, info)| info)
            .ok_or_else(|| PackError::Format(format!("missing tensor {name}")))
    }

    pub(super) fn cols(&self, name: &str) -> Result<usize, PackError> {
        let info = self.info(name)?;
        info.shape
            .get(1)
            .copied()
            .map(|v| v as usize)
            .ok_or_else(|| PackError::Format(format!("expected 2D matrix for {name}")))
    }

    pub(super) fn file_and_info_mut(&mut self, name: &str) -> Result<(&mut File, &StTensorInfo), PackError> {
        let (sidx, info) = self
            .tensors
            .get(name)
            .ok_or_else(|| PackError::Format(format!("missing tensor {name}")))?;
        Ok((&mut self.files[*sidx], info))
    }

    pub(super) fn read_matrix_f32_rot(
        &self,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
        had_log2: u32,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let (sidx, info) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if info.shape.len() != 2
            || info.shape[0] as usize != expected_rows
            || info.shape[1] as usize != expected_cols
        {
            return Err(format!(
                "expert tensor '{name}' shape {:?} != [{expected_rows}, {expected_cols}]",
                info.shape
            ));
        }
        let n_bytes = (info.data_end - info.data_start) as usize;
        let mut raw = vec![0u8; n_bytes];
        let file = &self.files[*sidx];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut done = 0usize;
            while done < n_bytes {
                let n = file
                    .read_at(&mut raw[done..], info.data_start + done as u64)
                    .map_err(|e| format!("pread {name}: {e}"))?;
                if n == 0 {
                    return Err(format!("unexpected EOF reading {name}"));
                }
                done += n;
            }
        }
        #[cfg(not(unix))]
        {
            let mut dup = file.try_clone().map_err(|e| format!("clone {name}: {e}"))?;
            dup.seek(SeekFrom::Start(info.data_start))
                .map_err(|e| format!("seek {name}: {e}"))?;
            dup.read_exact(&mut raw)
                .map_err(|e| format!("read {name}: {e}"))?;
        }
        let row_raw_bytes = expected_cols * elem_size(&info.dtype);
        for r in 0..expected_rows {
            let row = &mut dst[r * expected_cols..(r + 1) * expected_cols];
            decode_raw_to_f32(
                &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes],
                &info.dtype,
                row,
            )?;
            if had_log2 > 0 {
                fwht_inplace(row, had_log2);
            }
        }
        Ok(())
    }

    pub(super) fn est_matrix_bytes(
        &self,
        name: &str,
        profile: PackProfile,
        layer: usize,
        num_layers: usize,
        kind: TrunkKind,
    ) -> u64 {
        self.tensors
            .get(name)
            .filter(|(_, i)| i.shape.len() == 2)
            .map(|(_, i)| {
                let r = i.shape[0] as usize;
                let c = i.shape[1] as usize;
                quant_total_bytes(profile.trunk_quant(layer, num_layers, kind, c), r, c)
            })
            .unwrap_or(0)
    }
}
