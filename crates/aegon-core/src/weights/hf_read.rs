use super::*;

impl HfSafetensorsSource {
    pub fn arch(&self) -> ModelArch {
        match self.arch_cfg {
            HfArchConfig::Qwen35(_) => ModelArch::Qwen35,
            HfArchConfig::Qwen4Moe(_) => ModelArch::Qwen4Moe,
        }
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn total_safetensors_tensors(&self) -> usize {
        self.total_st_tensors
    }

    pub fn skipped_summary(&self) -> &HfSkippedSummary {
        &self.skipped
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.logical.contains_key(name)
    }

    pub fn load_qwen35_config(&self) -> Result<Qwen35Config, String> {
        match &self.arch_cfg {
            HfArchConfig::Qwen35(c) => Ok(c.clone()),
            HfArchConfig::Qwen4Moe(_) => Err("not a Qwen3.5 HF safetensors model".into()),
        }
    }

    pub fn load_qwen4_moe_config(&self) -> Result<Qwen4MoeConfig, String> {
        match &self.arch_cfg {
            HfArchConfig::Qwen4Moe(c) => Ok(c.clone()),
            HfArchConfig::Qwen35(_) => Err("not a Qwen4MoE HF safetensors model".into()),
        }
    }

    pub fn load_tokenizer(&self) -> Result<AegonTokenizer, String> {
        AegonTokenizer::from_bytes(&self.tokenizer_bytes)
    }

    pub fn tokenizer_bytes(&self) -> &[u8] {
        &self.tokenizer_bytes
    }

    fn shard_slice(&self, src: &StShardTensor) -> &[u8] {
        &self.shards[src.shard_idx].as_bytes()[src.data_offset..src.data_offset + src.data_len]
    }

    pub fn matrix_shape(&self, name: &str) -> Result<(usize, usize), String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF tensor '{name}'"))?;
        match t {
            LogicalHfTensor::Direct { rows, cols, .. }
            | LogicalHfTensor::DirectRowSlice { rows, cols, .. }
            | LogicalHfTensor::Concat2D { rows, cols, .. }
            | LogicalHfTensor::ColPermuted2D { rows, cols, .. } => Ok((*rows, *cols)),
            _ => Err(format!("HF tensor '{name}' is not a 2D matrix")),
        }
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF tensor '{name}'"))?;
        match t {
            LogicalHfTensor::Norm1D { src, add_one } => {
                let n: usize = src.shape.iter().product();
                let mut out = vec![0.0f32; n];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut out)?;
                if *add_one {
                    for v in &mut out {
                        *v += 1.0;
                    }
                }
                Ok(out)
            }
            LogicalHfTensor::SsmA { src, v_perm } => {
                let n: usize = src.shape.iter().product();
                let mut raw = vec![0.0f32; n];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut raw)?;
                for v in &mut raw {
                    *v = -v.exp();
                }
                if let Some(perm) = v_perm {
                    Ok(perm.iter().map(|&idx| raw[idx]).collect())
                } else {
                    Ok(raw)
                }
            }
            LogicalHfTensor::SsmDtBias { src, v_perm } => {
                let n: usize = src.shape.iter().product();
                let mut raw = vec![0.0f32; n];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut raw)?;
                if let Some(perm) = v_perm {
                    Ok(perm.iter().map(|&idx| raw[idx]).collect())
                } else {
                    Ok(raw)
                }
            }
            LogicalHfTensor::SsmConv1D {
                src,
                qk_rows,
                v_head_dim,
                v_perm,
            } => {
                let total_rows = src.shape[0];
                let k = *src.shape.last().unwrap_or(&1);
                let mut raw = vec![0.0f32; total_rows * k];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut raw)?;
                let Some(perm) = v_perm else {
                    return Ok(raw);
                };
                let mut out = vec![0.0f32; total_rows * k];
                let qk_elems = (*qk_rows) * k;
                out[..qk_elems].copy_from_slice(&raw[..qk_elems]);
                let blk_elems = (*v_head_dim) * k;
                for (dst_h, &src_h) in perm.iter().enumerate() {
                    let s0 = qk_elems + src_h * blk_elems;
                    let d0 = qk_elems + dst_h * blk_elems;
                    out[d0..d0 + blk_elems].copy_from_slice(&raw[s0..s0 + blk_elems]);
                }
                Ok(out)
            }
            LogicalHfTensor::PleConv1D { src } => {
                let n: usize = src.shape.iter().product();
                let mut out = vec![0.0f32; n];
                src.dtype.decode_slice_to_f32(self.shard_slice(src), &mut out)?;
                Ok(out)
            }
            LogicalHfTensor::Direct { rows, cols, .. }
            | LogicalHfTensor::DirectRowSlice { rows, cols, .. }
            | LogicalHfTensor::Concat2D { rows, cols, .. }
            | LogicalHfTensor::ColPermuted2D { rows, cols, .. } => {
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..*rows {
                    self.read_matrix_row_f32_entry(t, r, &mut out[r * cols..(r + 1) * cols])?;
                }
                Ok(out)
            }
            LogicalHfTensor::Expert3D { .. } => {
                Err(format!("cannot read 3D expert tensor '{name}' as flat f32 vec"))
            }
        }
    }

    fn read_matrix_row_f32_entry(
        &self,
        t: &LogicalHfTensor,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        match t {
            LogicalHfTensor::Direct { src, rows, cols } => {
                if row >= *rows {
                    return Err(format!("row {row} out of range ({rows})"));
                }
                let rb = cols * src.dtype.elem_bytes();
                let bytes = self.shard_slice(src);
                src.dtype
                    .decode_slice_to_f32(&bytes[row * rb..(row + 1) * rb], dst)
            }
            LogicalHfTensor::DirectRowSlice {
                src,
                row_offset,
                rows,
                cols,
            } => {
                if row >= *rows {
                    return Err(format!("row {row} out of range ({rows})"));
                }
                let rb = cols * src.dtype.elem_bytes();
                let sr = row_offset + row;
                let bytes = self.shard_slice(src);
                src.dtype
                    .decode_slice_to_f32(&bytes[sr * rb..(sr + 1) * rb], dst)
            }
            LogicalHfTensor::Concat2D { parts, rows, cols } => {
                if row >= *rows {
                    return Err(format!("row {row} out of range ({rows})"));
                }
                let pidx = parts
                    .partition_point(|p| p.row_offset_in_out + p.rows <= row);
                let part = parts
                    .get(pidx)
                    .ok_or_else(|| format!("row {row} not covered by Concat2D parts"))?;
                let lr = row - part.row_offset_in_out;
                let src_row = match &part.perm {
                    Some(perm) if lr >= part.unpermuted_prefix_rows => {
                        let rel = lr - part.unpermuted_prefix_rows;
                        let h = rel / part.block_rows;
                        let off = rel % part.block_rows;
                        part.unpermuted_prefix_rows + perm[h] * part.block_rows + off
                    }
                    _ => lr,
                };
                let rb = cols * part.src.dtype.elem_bytes();
                let bytes = self.shard_slice(&part.src);
                part.src
                    .dtype
                    .decode_slice_to_f32(&bytes[src_row * rb..(src_row + 1) * rb], dst)
            }
            LogicalHfTensor::ColPermuted2D {
                src,
                head_dim,
                perm,
                rows,
                cols,
            } => {
                if row >= *rows {
                    return Err(format!("row {row} out of range ({rows})"));
                }
                let esz = src.dtype.elem_bytes();
                let rb = cols * esz;
                let h_bytes = head_dim * esz;
                let row_raw = &self.shard_slice(src)[row * rb..(row + 1) * rb];
                for (dst_h, &src_h) in perm.iter().enumerate() {
                    let s0 = src_h * h_bytes;
                    let d0 = dst_h * head_dim;
                    src.dtype.decode_slice_to_f32(
                        &row_raw[s0..s0 + h_bytes],
                        &mut dst[d0..d0 + head_dim],
                    )?;
                }
                Ok(())
            }
            _ => Err("not a 2D HF matrix".into()),
        }
    }

    pub fn read_matrix_row_f32(&self, name: &str, row: usize, dst: &mut [f32]) -> Result<(), String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF tensor '{name}'"))?;
        self.read_matrix_row_f32_entry(t, row, dst)
    }

    pub fn direct_matrix_view(&self, name: &str) -> Result<TensorView<'_>, String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF tensor '{name}'"))?;
        match t {
            LogicalHfTensor::Direct { src, rows, cols } => Ok(TensorView::Gguf {
                ggml_type: src.dtype.to_ggml_type()?,
                bytes: self.shard_slice(src),
                rows: *rows,
                cols: *cols,
            }),
            LogicalHfTensor::DirectRowSlice {
                src,
                row_offset,
                rows,
                cols,
            } => {
                let rb = cols * src.dtype.elem_bytes();
                let start = row_offset * rb;
                let end = start + rows * rb;
                Ok(TensorView::Gguf {
                    ggml_type: src.dtype.to_ggml_type()?,
                    bytes: &self.shard_slice(src)[start..end],
                    rows: *rows,
                    cols: *cols,
                })
            }
            _ => Err(format!(
                "HF tensor '{name}' is virtual/transformed (use row-streaming reader)"
            )),
        }
    }

    pub fn expert_matrix(&self, name: &str, expert_idx: usize) -> Result<TensorView<'_>, String> {
        let t = self
            .logical
            .get(name)
            .ok_or_else(|| format!("missing HF expert tensor '{name}'"))?;
        let LogicalHfTensor::Expert3D {
            src,
            num_experts,
            expert_row_stride,
            row_offset_in_expert,
            rows,
            cols,
        } = t
        else {
            return Err(format!("HF tensor '{name}' is not a 3D expert tensor"));
        };
        if expert_idx >= *num_experts {
            return Err(format!(
                "expert_idx {expert_idx} out of range for '{name}' ({num_experts})"
            ));
        }
        let rb = cols * src.dtype.elem_bytes();
        let start_row = expert_idx * expert_row_stride + row_offset_in_expert;
        let start = start_row * rb;
        let end = start + rows * rb;
        Ok(TensorView::Gguf {
            ggml_type: src.dtype.to_ggml_type()?,
            bytes: &self.shard_slice(src)[start..end],
            rows: *rows,
            cols: *cols,
        })
    }

    pub fn release_matrix_rows(&self, name: &str, row_start: usize, row_end: usize) {
        if row_end <= row_start {
            return;
        }
        let Some(t) = self.logical.get(name) else {
            return;
        };
        match t {
            LogicalHfTensor::Direct { src, rows, cols }
            | LogicalHfTensor::ColPermuted2D { src, rows, cols, .. } => {
                let s = row_start.min(*rows);
                let e = row_end.min(*rows);
                if e > s {
                    let rb = cols * src.dtype.elem_bytes();
                    let slice = &self.shard_slice(src)[s * rb..e * rb];
                    madvise_dontneed_interior(slice.as_ptr(), slice.len());
                }
            }
            LogicalHfTensor::Concat2D { parts, cols, .. } => {
                let mut pidx = parts.partition_point(|p| p.row_offset_in_out + p.rows <= row_start);
                while pidx < parts.len() {
                    let part = &parts[pidx];
                    if part.row_offset_in_out >= row_end {
                        break;
                    }
                    let p_end = part.row_offset_in_out + part.rows;
                    let ov_s = row_start.max(part.row_offset_in_out) - part.row_offset_in_out;
                    let ov_e = row_end.min(p_end) - part.row_offset_in_out;
                    let rb = cols * part.src.dtype.elem_bytes();
                    if part.perm.is_none() {
                        let slice = &self.shard_slice(&part.src)[ov_s * rb..ov_e * rb];
                        madvise_dontneed_interior(slice.as_ptr(), slice.len());
                    } else if row_end >= p_end {
                        let slice = self.shard_slice(&part.src);
                        madvise_dontneed_interior(slice.as_ptr(), slice.len());
                    }
                    pidx += 1;
                }
            }
            _ => {}
        }
    }

    pub fn release_tensor_pages(&self, name: &str) {
        let Some(t) = self.logical.get(name) else {
            return;
        };
        let drop_src = |src: &StShardTensor| {
            let slice = self.shard_slice(src);
            madvise_dontneed_interior(slice.as_ptr(), slice.len());
        };
        match t {
            LogicalHfTensor::Direct { src, .. }
            | LogicalHfTensor::DirectRowSlice { src, .. }
            | LogicalHfTensor::Norm1D { src, .. }
            | LogicalHfTensor::SsmA { src, .. }
            | LogicalHfTensor::SsmDtBias { src, .. }
            | LogicalHfTensor::SsmConv1D { src, .. }
            | LogicalHfTensor::PleConv1D { src }
            | LogicalHfTensor::ColPermuted2D { src, .. }
            | LogicalHfTensor::Expert3D { src, .. } => drop_src(src),
            LogicalHfTensor::Concat2D { parts, .. } => {
                for p in parts {
                    drop_src(&p.src);
                }
            }
        }
    }

    pub fn release_layer_expert_pages(&self, layer: usize) {
        self.release_tensor_pages(&format!("blk.{layer}.ffn_gate_exps.weight"));
        self.release_tensor_pages(&format!("blk.{layer}.ffn_down_exps.weight"));
    }
}
