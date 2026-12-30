use super::*;

impl WeightSource {
    pub fn open(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        if meta.is_dir() {
            return Err(format!(
                "{} is a directory; WeightSource::open() only opens .aegon or .gguf files",
                path.display()
            ));
        }
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)
            .map_err(|e| format!("read header {}: {e}", path.display()))?;
        drop(f);

        if magic[0..4] == GGUF_MAGIC {
            Ok(Self::Gguf(Arc::new(GgufFile::open(path)?)))
        } else if magic == AEGON_MAGIC {
            Ok(Self::Aegon(Arc::new(AegonFile::open(path)?)))
        } else {
            Err(format!("unrecognized model magic in {}", path.display()))
        }
    }

    pub fn open_hf_dir(dir: &Path) -> Result<Self, String> {
        Ok(Self::HfSafetensors(Arc::new(HfSafetensorsSource::open(dir)?)))
    }

    pub fn hf_source(&self) -> Option<&HfSafetensorsSource> {
        match self {
            Self::HfSafetensors(h) => Some(h),
            Self::Aegon(_) | Self::Gguf(_) => None,
        }
    }

    pub fn arch(&self) -> ModelArch {
        match self {
            Self::Aegon(f) => match f.header.arch_id {
                ArchId::QwenDense => ModelArch::Qwen35,
                ArchId::QwenMoE => ModelArch::Qwen4Moe,
                ArchId::Gemma4Text => ModelArch::Gemma4,
                ArchId::GqaDense => ModelArch::GqaDense,
                ArchId::Dory2 => ModelArch::Dory2,
            },
            Self::Gguf(g) => match g.arch() {
                Some("qwen35") => ModelArch::Qwen35,
                Some("qwen4exp") | Some("qwen4_moe") => ModelArch::Qwen4Moe,
                _ => ModelArch::Gemma4,
            },
            Self::HfSafetensors(h) => h.arch(),
        }
    }

    pub fn has_tensor(&self, logical_name: &str) -> bool {
        match self {
            Self::Aegon(f) => f.tensor(logical_name).is_ok(),
            Self::Gguf(g) => g.has_tensor(&Self::map_to_gguf_name(logical_name)),
            Self::HfSafetensors(h) => h.has_tensor(logical_name),
        }
    }

    pub fn load_gemma4_config(&self) -> Result<Gemma4Config, String> {
        match self {
            Self::Aegon(f) => Gemma4Config::from_json_bytes(f.config_bytes()),
            Self::Gguf(g) => gemma4_config_from_gguf(g),
            Self::HfSafetensors(_) => {
                Err("Gemma4 config is not loaded via WeightSource::HfSafetensors".into())
            }
        }
    }

    pub fn load_qwen35_runtime_config(&self) -> Result<Qwen35Config, String> {
        let mut cfg = self.load_qwen35_config()?;
        cfg.apply_runtime_moe_top_k(!matches!(self, Self::HfSafetensors(_)))?;
        Ok(cfg)
    }

    pub fn load_qwen35_config(&self) -> Result<Qwen35Config, String> {
        match self {
            Self::Gguf(g) => qwen35_config_from_gguf(g),
            Self::Aegon(f) => Qwen35Config::from_json_bytes(f.config_bytes()),
            Self::HfSafetensors(h) => h.load_qwen35_config(),
        }
    }

    pub fn load_qwen4_moe_config(&self) -> Result<Qwen4MoeConfig, String> {
        match self {
            Self::Gguf(g) => qwen4_moe_config_from_gguf(g),
            Self::Aegon(f) => Qwen4MoeConfig::from_json_bytes(f.config_bytes()),
            Self::HfSafetensors(h) => h.load_qwen4_moe_config(),
        }
    }

    pub fn load_dory2_config(&self) -> Result<Dory2Config, String> {
        match self {
            Self::Aegon(f) => Dory2Config::from_json_bytes(f.config_bytes()),
            Self::Gguf(_) => Err("Dory2 is not supported from GGUF".into()),
            Self::HfSafetensors(_) => {
                Err("Dory2 config is not loaded via WeightSource::HfSafetensors".into())
            }
        }
    }

    pub fn aegon_file_path(&self) -> Option<&Path> {
        match self {
            Self::Aegon(f) => Some(f.path()),
            Self::Gguf(_) | Self::HfSafetensors(_) => None,
        }
    }

    pub fn aegon_q2g32_expert(&self, layer: usize, expert_idx: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q2g32");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.0)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q2_G32 expert archive".into())
            }
        }
    }

    pub fn aegon_q2g64_expert(&self, layer: usize, expert_idx: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q2g64");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.0)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q2_G64 expert archive".into())
            }
        }
    }

    pub fn aegon_q3g32_expert(&self, layer: usize, expert_idx: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q3g32");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.0)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q3_G32 expert archive".into())
            }
        }
    }

    pub fn aegon_q2g32_expert_location(
        &self,
        layer: usize,
        expert_idx: usize,
    ) -> Result<AegonExpertLocation, String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q2g32");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.1)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q2_G32 expert archive".into())
            }
        }
    }

    pub fn aegon_q2g64_expert_location(
        &self,
        layer: usize,
        expert_idx: usize,
    ) -> Result<AegonExpertLocation, String> {
        match self {
            Self::Aegon(f) => {
                let name = format!("blk.{layer}.exps_q2g64");
                Ok(aegon_expert_slice_and_loc(f, &name, expert_idx)?.1)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("not an .aegon Q2_G64 expert archive".into())
            }
        }
    }

    pub fn has_aegon_experts(&self, layer: usize) -> bool {
        match self {
            Self::Aegon(f) => f.moe_experts.contains_key(&layer),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    pub fn has_fitq_experts(&self, layer: usize) -> bool {
        match self {
            Self::Aegon(f) => f.fitq_experts.contains_key(&layer),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    pub fn fitq_expert_count(&self, layer: usize) -> Result<usize, String> {
        match self {
            Self::Aegon(f) => {
                let tbl = f
                    .fitq_experts
                    .get(&layer)
                    .ok_or_else(|| format!("layer {layer} has no FITQ experts"))?;
                Ok(tbl.slots.len())
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("fitq_expert_count is only supported for .aegon archives".into())
            }
        }
    }

    pub fn fitq_expert_location(
        &self,
        layer: usize,
        eid: usize,
    ) -> Result<AegonExpertLocation, String> {
        match self {
            Self::Aegon(f) => {
                let tbl = f
                    .fitq_experts
                    .get(&layer)
                    .ok_or_else(|| format!("layer {layer} has no FITQ experts"))?;
                let slot = tbl.slots.get(eid).ok_or_else(|| {
                    format!(
                        "FITQ expert_idx {eid} out of range for layer {layer} ({} experts)",
                        tbl.slots.len()
                    )
                })?;
                Ok(AegonExpertLocation {
                    file_offset: slot.file_offset,
                    payload_len: slot.payload_len,
                    padded_len: slot.padded_len,
                    aligned_4k: slot.aligned_4k,
                })
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("fitq_expert_location is only supported for .aegon archives".into())
            }
        }
    }

    pub fn fitq_expert_header(
        &self,
        layer: usize,
        eid: usize,
    ) -> Result<crate::fitq::FitqExpertHeader, String> {
        match self {
            Self::Aegon(f) => {
                let tbl = f
                    .fitq_experts
                    .get(&layer)
                    .ok_or_else(|| format!("layer {layer} has no FITQ experts"))?;
                let slot = tbl.slots.get(eid).ok_or_else(|| {
                    format!(
                        "FITQ expert_idx {eid} out of range for layer {layer} ({} experts)",
                        tbl.slots.len()
                    )
                })?;
                Ok(slot.header)
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("fitq_expert_header is only supported for .aegon archives".into())
            }
        }
    }

    pub fn fitq_expert_bytes(&self, layer: usize, eid: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let loc = self.fitq_expert_location(layer, eid)?;
                let start = loc.file_offset as usize;
                let end = start + loc.payload_len;
                Ok(&f.mmap.as_bytes()[start..end])
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("fitq_expert_bytes is only supported for .aegon archives".into())
            }
        }
    }

    pub fn fitq_layer_shared_gu_in(&self, layer: usize) -> bool {
        match self {
            Self::Aegon(f) => f
                .fitq_experts
                .get(&layer)
                .map(|t| t.shared_gu_in)
                .unwrap_or(false),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    pub fn layer_expert_had_log2(&self, layer: usize) -> u32 {
        match self {
            Self::Aegon(f) => f.moe_experts.get(&layer).map(|t| t.had_log2).unwrap_or(0),
            Self::Gguf(_) | Self::HfSafetensors(_) => 0,
        }
    }

    pub fn expert_io_location(
        &self,
        layer: usize,
        eid: usize,
    ) -> Result<(ExpertDType, AegonExpertLocation, u32), String> {
        match self {
            Self::Aegon(f) => {
                let tbl = f
                    .moe_experts
                    .get(&layer)
                    .ok_or_else(|| format!("layer {layer} has no .aegon expert tensors"))?;
                let slot = tbl.slots.get(eid).ok_or_else(|| {
                    format!(
                        "expert_idx {eid} out of range for layer {layer} ({} experts)",
                        tbl.slots.len()
                    )
                })?;
                Ok((
                    slot.dtype,
                    AegonExpertLocation {
                        file_offset: slot.file_offset,
                        payload_len: slot.payload_len,
                        padded_len: slot.padded_len,
                        aligned_4k: slot.aligned_4k,
                    },
                    tbl.had_log2,
                ))
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("expert_io_location is only supported for .aegon archives".into())
            }
        }
    }

    pub fn aegon_expert_location(
        &self,
        layer: usize,
        expert_idx: usize,
    ) -> Result<AegonExpertLocation, String> {
        self.expert_io_location(layer, expert_idx).map(|(_, loc, _)| loc)
    }

    pub fn expert_location(
        &self,
        layer: usize,
        eid: usize,
    ) -> Result<(ExpertDType, u64, usize, u32), String> {
        let (dt, loc, had) = self.expert_io_location(layer, eid)?;
        Ok((dt, loc.file_offset, loc.payload_len, had))
    }

    pub fn expert_dtype(&self, layer: usize, eid: usize) -> Result<ExpertDType, String> {
        self.expert_location(layer, eid).map(|(dt, _, _, _)| dt)
    }

    pub fn expert_bytes(&self, layer: usize, eid: usize) -> Result<&[u8], String> {
        match self {
            Self::Aegon(f) => {
                let (_, file_offset, len, _) = self.expert_location(layer, eid)?;
                let start = file_offset as usize;
                let end = start + len;
                Ok(&f.mmap.as_bytes()[start..end])
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("expert_bytes is only supported for .aegon archives".into())
            }
        }
    }

    pub fn max_expert_bytes(&self) -> usize {
        match self {
            Self::Aegon(f) => f.max_expert_bytes,
            Self::Gguf(_) | Self::HfSafetensors(_) => 0,
        }
    }

    pub fn max_expert_padded_bytes(&self) -> usize {
        match self {
            Self::Aegon(f) => f.max_expert_padded_bytes,
            Self::Gguf(_) | Self::HfSafetensors(_) => 0,
        }
    }

    pub fn layer_expert_dtypes(&self, layer: usize) -> Result<Vec<ExpertDType>, String> {
        match self {
            Self::Aegon(f) => {
                let tbl = f
                    .moe_experts
                    .get(&layer)
                    .ok_or_else(|| format!("layer {layer} has no .aegon expert tensors"))?;
                Ok(tbl.slots.iter().map(|s| s.dtype).collect())
            }
            Self::Gguf(_) | Self::HfSafetensors(_) => {
                Err("layer_expert_dtypes is only supported for .aegon archives".into())
            }
        }
    }

    pub fn load_tokenizer(&self) -> Result<AegonTokenizer, String> {
        match self {
            Self::Aegon(f) => AegonTokenizer::from_bytes(f.tokenizer_bytes()),
            Self::Gguf(g) => g.build_tokenizer(),
            Self::HfSafetensors(h) => h.load_tokenizer(),
        }
    }

    fn map_to_gguf_name(logical: &str) -> String {
        match logical {
            "embed" => "token_embd.weight".to_string(),
            "ple" => "per_layer_token_embd.weight".to_string(),
            "ple_model_proj" => "per_layer_model_proj.weight".to_string(),
            "ple_proj_norm" => "per_layer_proj_norm.weight".to_string(),
            "final_norm" => "output_norm.weight".to_string(),
            other => {
                if let Some(rest) = other.strip_prefix('l')
                    && let Some((idx, field)) = rest.split_once('.')
                {
                    let mapped = match field {
                        "in_norm" => "attn_norm.weight",
                        "post_attn_norm" => "post_attention_norm.weight",
                        "pre_ffn_norm" => "ffn_norm.weight",
                        "post_ffn_norm" => "post_ffw_norm.weight",
                        "post_ple_norm" => "post_norm.weight",
                        "q_norm" => "attn_q_norm.weight",
                        "k_norm" => "attn_k_norm.weight",
                        "scalar" => "layer_output_scale.weight",
                        "q" => "attn_q.weight",
                        "k" => "attn_k.weight",
                        "v" => "attn_v.weight",
                        "o" => "attn_output.weight",
                        "gate" => "ffn_gate.weight",
                        "up" => "ffn_up.weight",
                        "down" => "ffn_down.weight",
                        "ple_gate" => "inp_gate.weight",
                        "ple_proj" => "proj.weight",
                        _ => field,
                    };
                    return format!("blk.{idx}.{mapped}");
                }
                other.to_string()
            }
        }
    }

    pub fn f32_vec_bytes(&self, logical_name: &str) -> Result<usize, String> {
        match self {
            Self::Aegon(f) => {
                let (_, bytes) = f.tensor(logical_name)?;
                Ok(bytes.len())
            }
            Self::Gguf(g) => {
                let gname = Self::map_to_gguf_name(logical_name);
                let (info, _) = g.tensor(&gname)?;
                let n: usize = info.dims.iter().map(|&d| d as usize).product();
                Ok(n.saturating_mul(4))
            }
            Self::HfSafetensors(h) => Ok(h.read_f32_vec(logical_name)?.len().saturating_mul(4)),
        }
    }

    pub fn read_f32_vec(&self, logical_name: &str) -> Result<Vec<f32>, String> {
        match self {
            Self::Aegon(f) => {
                let (_, bytes) = f.tensor(logical_name)?;
                Ok(bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            Self::Gguf(g) => {
                let gname = Self::map_to_gguf_name(logical_name);
                let (info, bytes) = g.tensor(&gname)?;
                let n: usize = info.dims.iter().map(|&d| d as usize).product();
                let mut out = vec![0.0f32; n];
                dequantize_gguf_row(info.ggml_type, bytes, &mut out)?;
                Ok(out)
            }
            Self::HfSafetensors(h) => h.read_f32_vec(logical_name),
        }
    }

    pub fn matrix(&self, logical_name: &str) -> Result<TensorView<'_>, String> {
        match self {
            Self::Aegon(f) => {
                let (e, bytes) = f.tensor(logical_name)?;
                if e.ndim < 2 {
                    return Err(format!(
                        ".aegon tensor '{logical_name}' expected 2D, got ndim={}",
                        e.ndim
                    ));
                }
                let rows = e.shape[0] as usize;
                let cols = e.shape[1] as usize;
                match e.dtype {
                    DType::F32 => Ok(TensorView::Gguf {
                        ggml_type: GgmlType::F32,
                        bytes,
                        rows,
                        cols,
                    }),
                    DType::F16 => Ok(TensorView::Gguf {
                        ggml_type: GgmlType::F16,
                        bytes,
                        rows,
                        cols,
                    }),
                    DType::BF16 => Ok(TensorView::Gguf {
                        ggml_type: GgmlType::BF16,
                        bytes,
                        rows,
                        cols,
                    }),
                    DType::Q4G32
                        if matches!(
                            logical_name,
                            "embed" | "ple" | "token_embd.weight" | "per_layer_token_embd.weight"
                        ) =>
                    {
                        Ok(TensorView::AegonQ4RowPacked { bytes, rows, cols })
                    }
                    DType::Q4G32 => Ok(TensorView::AegonQ4Soa { bytes, rows, cols }),
                    DType::Q8G32
                        if matches!(
                            logical_name,
                            "embed" | "ple" | "token_embd.weight" | "per_layer_token_embd.weight"
                        ) =>
                    {
                        if !cols.is_multiple_of(32) {
                            return Err(format!(
                                "Q8_G32 row-packed tensor '{logical_name}' cols ({cols}) must be a multiple of 32"
                            ));
                        }
                        let expected = rows.checked_mul(q8_row_stride_bytes(cols));
                        if expected != Some(bytes.len()) {
                            return Err(format!(
                                "Q8_G32 row-packed tensor '{logical_name}' byte length {} != expected {expected:?}",
                                bytes.len()
                            ));
                        }
                        Ok(TensorView::AegonQ8RowPacked { bytes, rows, cols })
                    }
                    DType::Q3G32 => Ok(TensorView::AegonQ3Soa { bytes, rows, cols }),
                    DType::Q2G32 => Ok(TensorView::AegonQ2G32Soa { bytes, rows, cols }),
                    DType::Q2G64 => Ok(TensorView::AegonQ2G64Soa { bytes, rows, cols }),
                    DType::U16 => Err(format!("tensor '{logical_name}' is a U16 map, not a weight matrix")),
                    DType::Fitq => {
                        if e.ndim != 2 {
                            return Err(format!(
                                "tensor '{logical_name}' is a FITQ expert tensor (ndim={}), not a 2D weight matrix",
                                e.ndim
                            ));
                        }
                        let hdr = crate::fitq::validate_fitq_matrix_record(bytes)?;
                        hdr.validate_against_dims(rows, cols)?;
                        Ok(TensorView::AegonFitq { bytes, rows, cols })
                    }
                    DType::Q8G32 => Err(format!(
                        "unsupported .aegon matrix dtype Q8G32 for tensor '{logical_name}'"
                    )),
                }
            }
            Self::Gguf(g) => {
                let gname = Self::map_to_gguf_name(logical_name);
                let (info, bytes) = g.tensor(&gname)?;
                if info.dims.len() < 2 {
                    return Err(format!("GGUF tensor '{gname}' expected 2D, got {:?}", info.dims));
                }
                let cols = info.dims[0] as usize;
                let rows = info.dims[1] as usize;
                Ok(TensorView::Gguf {
                    ggml_type: info.ggml_type,
                    bytes,
                    rows,
                    cols,
                })
            }
            Self::HfSafetensors(h) => h.direct_matrix_view(logical_name),
        }
    }

    pub fn hadamard_log2(&self, name: &str) -> u32 {
        match self {
            Self::Aegon(f) => f.tensor(name).map(|(e, _)| e.had_log2()).unwrap_or(0),
            Self::Gguf(_) | Self::HfSafetensors(_) => 0,
        }
    }

    pub fn is_q3_g32(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q3G32)
                .unwrap_or(false),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    pub fn is_q2_g32(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q2G32)
                .unwrap_or(false),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    pub fn is_q2_g64(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Q2G64)
                .unwrap_or(false),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    pub fn is_fitq(&self, name: &str) -> bool {
        match self {
            Self::Aegon(f) => f
                .tensor(name)
                .map(|(e, _)| e.dtype == DType::Fitq && e.ndim == 2)
                .unwrap_or(false),
            Self::Gguf(_) | Self::HfSafetensors(_) => false,
        }
    }

    pub fn fitq_matrix_bytes(&self, name: &str) -> Result<(&[u8], crate::fitq::FitqMatrixHeader), String> {
        let Self::Aegon(f) = self else {
            return Err(format!("'{name}' is not in an .aegon archive"));
        };
        let (e, bytes) = f.tensor(name)?;
        if e.dtype != DType::Fitq || e.ndim != 2 {
            return Err(format!(
                "tensor '{name}' is not a 2D FITQ weight matrix (dtype={:?}, ndim={})",
                e.dtype, e.ndim
            ));
        }
        let rows = e.shape[0] as usize;
        let cols = e.shape[1] as usize;
        let hdr = crate::fitq::validate_fitq_matrix_record(bytes)?;
        hdr.validate_against_dims(rows, cols)?;
        Ok((bytes, hdr))
    }

    pub fn fitq_matrix_size_bytes(&self, name: &str) -> Result<usize, String> {
        let Self::Aegon(f) = self else {
            return Err(format!("'{name}' is not in an .aegon archive"));
        };
        let (e, bytes) = f.tensor(name)?;
        if e.dtype != DType::Fitq || e.ndim != 2 {
            return Err(format!(
                "tensor '{name}' is not a 2D FITQ weight matrix (dtype={:?}, ndim={})",
                e.dtype, e.ndim
            ));
        }
        let rows = e.shape[0] as usize;
        let cols = e.shape[1] as usize;
        let hdr = crate::fitq::FitqMatrixHeader::from_bytes(bytes)?;
        hdr.validate_against_dims(rows, cols)?;
        Ok(bytes.len())
    }

    pub fn aegon_expert_tensor(&self, name: &str) -> Result<AegonExpertTensor<'_>, String> {
        let Self::Aegon(f) = self else {
            return Err(format!("'{name}' is not in an .aegon archive"));
        };
        let (e, bytes) = f.tensor(name)?;
        if e.ndim != 3 {
            return Err(format!(
                ".aegon tensor '{name}' expected 3D [num_experts, rows, cols], got ndim={}",
                e.ndim
            ));
        }
        let num_experts = e.shape[0] as usize;
        let rows = e.shape[1] as usize;
        let cols = e.shape[2] as usize;
        let expert_stride = aegon_expert_matrix_stride(e.dtype, rows, cols)?;
        if num_experts.checked_mul(expert_stride) != Some(bytes.len()) {
            return Err(format!(
                ".aegon tensor '{name}' size {} != num_experts({num_experts}) * stride({expert_stride})",
                bytes.len()
            ));
        }
        Ok(AegonExpertTensor {
            dtype: e.dtype,
            num_experts,
            rows,
            cols,
            expert_stride,
            had_log2: e.had_log2(),
            bytes,
        })
    }

    pub fn expert_matrix(&self, gguf_name: &str, expert_idx: usize) -> Result<TensorView<'_>, String> {
        match self {
            Self::Gguf(g) => {
                let (info, bytes) = g.tensor(gguf_name)?;
                if info.dims.len() < 3 {
                    return Err(format!("GGUF tensor '{gguf_name}' expected 3D, got {:?}", info.dims));
                }
                let cols = info.dims[0] as usize;
                let rows = info.dims[1] as usize;
                let num_experts = info.dims[2] as usize;
                if expert_idx >= num_experts {
                    return Err(format!(
                        "expert_idx {expert_idx} out of range for '{gguf_name}' ({num_experts})"
                    ));
                }
                let exp_bytes = rows * info.ggml_type.row_bytes(cols)?;
                let start = expert_idx * exp_bytes;
                let end = start + exp_bytes;
                Ok(TensorView::Gguf {
                    ggml_type: info.ggml_type,
                    bytes: &bytes[start..end],
                    rows,
                    cols,
                })
            }
            Self::Aegon(_) => {
                let t = self.aegon_expert_tensor(gguf_name)?;
                if expert_idx >= t.num_experts {
                    return Err(format!(
                        "expert_idx {expert_idx} out of range for '{gguf_name}' ({})",
                        t.num_experts
                    ));
                }
                let start = expert_idx * t.expert_stride;
                let slice = &t.bytes[start..start + t.expert_stride];
                let rows = t.rows;
                let cols = t.cols;
                match t.dtype {
                    DType::BF16 => Ok(TensorView::Gguf {
                        ggml_type: GgmlType::BF16,
                        bytes: &slice[..rows * cols * 2],
                        rows,
                        cols,
                    }),
                    DType::Q4G32 => Ok(TensorView::AegonQ4Soa {
                        bytes: &slice[..q4_g32_total_bytes(rows, cols)],
                        rows,
                        cols,
                    }),
                    DType::Q3G32 => Ok(TensorView::AegonQ3Soa {
                        bytes: &slice[..q3_g32_total_bytes(rows, cols)],
                        rows,
                        cols,
                    }),
                    DType::Q2G32 => Ok(TensorView::AegonQ2G32Soa {
                        bytes: &slice[..q2_g32_total_bytes(rows, cols)],
                        rows,
                        cols,
                    }),
                    DType::Q2G64 => Ok(TensorView::AegonQ2G64Soa {
                        bytes: &slice[..q2_g64_total_bytes(rows, cols)],
                        rows,
                        cols,
                    }),
                    other => Err(format!(
                        "unsupported .aegon 3D expert dtype {other:?} in '{gguf_name}'"
                    )),
                }
            }
            Self::HfSafetensors(h) => h.expert_matrix(gguf_name, expert_idx),
        }
    }

    pub fn release_tensor_pages(&self, name: &str) {
        if let Self::HfSafetensors(h) = self {
            h.release_tensor_pages(name);
        }
    }

    pub fn release_matrix_rows(&self, name: &str, row_start: usize, row_end: usize) {
        if let Self::HfSafetensors(h) = self {
            h.release_matrix_rows(name, row_start, row_end);
        }
    }

    pub fn release_layer_expert_pages(&self, layer: usize) {
        if let Self::HfSafetensors(h) = self {
            h.release_layer_expert_pages(layer);
        }
    }

    pub fn hint_row(&self, logical_name: &str, row_idx: usize) {
        let (bytes, stride, rows) = match self.matrix(logical_name) {
            Ok(TensorView::AegonQ4RowPacked { bytes, rows, cols }) => (bytes, q4_row_stride_bytes(cols), rows),
            Ok(TensorView::AegonQ8RowPacked { bytes, rows, cols }) => (bytes, q8_row_stride_bytes(cols), rows),
            Ok(TensorView::Gguf { ggml_type, bytes, rows, cols }) => match ggml_type.row_bytes(cols) {
                Ok(stride) => (bytes, stride, rows),
                Err(_) => return,
            },
            _ => return,
        };
        let r = row_idx.min(rows.saturating_sub(1));
        if let Some(row) = bytes.get(r * stride..(r + 1) * stride) {
            crate::moe_prefetch::madvise_willneed(row.as_ptr(), row.len());
        }
    }

    pub fn hint_rows(&self, logical_name: &str, row_indices: &[u32]) {
        for &idx in row_indices {
            self.hint_row(logical_name, idx as usize);
        }
    }

    pub fn advise_tensor_random(&self, logical_name: &str) -> bool {
        let bytes = match self.matrix(logical_name) {
            Ok(TensorView::AegonQ4Soa { bytes, .. })
            | Ok(TensorView::AegonQ4RowPacked { bytes, .. })
            | Ok(TensorView::AegonQ8RowPacked { bytes, .. })
            | Ok(TensorView::AegonQ3Soa { bytes, .. })
            | Ok(TensorView::AegonQ2G32Soa { bytes, .. })
            | Ok(TensorView::AegonQ2G64Soa { bytes, .. })
            | Ok(TensorView::AegonFitq { bytes, .. })
            | Ok(TensorView::Gguf { bytes, .. }) => bytes,
            Err(_) => return false,
        };
        madvise_random_interior(bytes.as_ptr(), bytes.len())
    }

    pub fn lookup_row_f32(&self, logical_name: &str, row_idx: usize, dst: &mut [f32]) -> Result<(), String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, _) = h.matrix_shape(logical_name)?;
            let r = row_idx.min(rows.saturating_sub(1));
            return h.read_matrix_row_f32(logical_name, r, dst);
        }
        let view = self.matrix(logical_name)?;
        match view {
            TensorView::AegonQ4RowPacked { bytes, rows, cols } => {
                let r = row_idx.min(rows - 1);
                let stride = q4_row_stride_bytes(cols);
                dequantize_row_packed_q4_g32(&bytes[r * stride..(r + 1) * stride], dst);
                Ok(())
            }
            TensorView::AegonQ8RowPacked { bytes, rows, cols } => {
                let r = row_idx.min(rows - 1);
                let stride = q8_row_stride_bytes(cols);
                dequantize_row_packed_q8_g32(&bytes[r * stride..(r + 1) * stride], dst);
                Ok(())
            }
            TensorView::AegonQ3Soa { bytes, rows, cols } => {
                let r = row_idx.min(rows - 1);
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let sc_stride = (cols / 32) * 2;
                dequantize_row_q3_g32_bytes(
                    &bytes[r * lo2_stride..(r + 1) * lo2_stride],
                    &bytes[hi1_off + r * hi1_stride..hi1_off + (r + 1) * hi1_stride],
                    &bytes[sc_off + r * sc_stride..sc_off + (r + 1) * sc_stride],
                    dst,
                );
                Ok(())
            }
            TensorView::Gguf { ggml_type, bytes, rows, cols } => {
                let r = row_idx.min(rows - 1);
                let stride = ggml_type.row_bytes(cols)?;
                dequantize_gguf_row(ggml_type, &bytes[r * stride..(r + 1) * stride], dst)
            }
            TensorView::AegonQ2G32Soa { rows, .. } | TensorView::AegonQ2G64Soa { rows, .. } => {
                let r = row_idx.min(rows - 1);
                dequantize_view_row(view, r, dst)
            }
            TensorView::AegonQ4Soa { .. } => {
                Err(format!("cannot row-lookup SoA matrix '{logical_name}'"))
            }
            TensorView::AegonFitq { .. } => {
                Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into())
            }
        }
    }
}

impl WeightSource {
    pub fn matrix_shape(&self, logical_name: &str) -> Result<(usize, usize), String> {
        if let Self::HfSafetensors(h) = self {
            return h.matrix_shape(logical_name);
        }
        let view = self.matrix(logical_name)?;
        Ok(match view {
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::AegonFitq { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => (rows, cols),
        })
    }

    pub fn read_matrix_row_f32(
        &self,
        logical_name: &str,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        if let Self::HfSafetensors(h) = self {
            return h.read_matrix_row_f32(logical_name, row, dst);
        }
        let view = self.matrix(logical_name)?;
        dequantize_view_row(view, row, dst)
    }

    pub fn write_matrix_rows_as_q4_soa(
        &self,
        logical_name: &str,
        row_start: usize,
        row_count: usize,
        dst: &mut [u8],
    ) -> Result<(usize, usize), String> {
        let view = self.matrix(logical_name)?;
        if matches!(view, TensorView::AegonFitq { .. }) {
            return Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into());
        }
        let (total_rows, cols) = match view {
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::AegonFitq { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => (rows, cols),
        };
        if row_start + row_count > total_rows {
            return Err(format!(
                "row slice {row_start}..{} out of bounds for '{logical_name}' ({total_rows})",
                row_start + row_count
            ));
        }
        let sc_off = q4_g32_scales_offset(row_count, cols);
        let expected = q4_g32_total_bytes(row_count, cols);
        if dst.len() < expected {
            return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
        }
        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
        let sc_all = &mut sc_rest[..row_count * s_stride];

        match view {
            TensorView::AegonQ4Soa { bytes, rows, .. } => {
                let src_sc_off = q4_g32_scales_offset(rows, cols);
                qs_all[..row_count * q_stride]
                    .copy_from_slice(&bytes[row_start * q_stride..(row_start + row_count) * q_stride]);
                sc_all.copy_from_slice(
                    &bytes[src_sc_off + row_start * s_stride..src_sc_off + (row_start + row_count) * s_stride],
                );
            }
            TensorView::AegonQ3Soa { .. }
            | TensorView::AegonQ2G32Soa { .. }
            | TensorView::AegonQ2G64Soa { .. }
            | TensorView::AegonQ8RowPacked { .. } => {
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..row_count {
                    dequantize_view_row(view, row_start + r, &mut f32_row)?;
                    quantize_row_q4_g32(
                        &f32_row,
                        &mut qs_all[r * q_stride..(r + 1) * q_stride],
                        &mut sc_tmp,
                    );
                    let sd = &mut sc_all[r * s_stride..(r + 1) * s_stride];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        let b = h.to_le_bytes();
                        sd[g * 2] = b[0];
                        sd[g * 2 + 1] = b[1];
                    }
                }
            }
            TensorView::Gguf { ggml_type, bytes, .. } => {
                if ggml_type == GgmlType::Q4_0 {
                    let row_in = n_groups * 18;
                    for r in 0..row_count {
                        let src_row = &bytes[(row_start + r) * row_in..(row_start + r + 1) * row_in];
                        let q_dst = &mut qs_all[r * q_stride..(r + 1) * q_stride];
                        let s_dst = &mut sc_all[r * s_stride..(r + 1) * s_stride];
                        for g in 0..n_groups {
                            let blk = &src_row[g * 18..(g + 1) * 18];
                            s_dst[g * 2] = blk[0];
                            s_dst[g * 2 + 1] = blk[1];
                            q_dst[g * 16..(g + 1) * 16].copy_from_slice(&blk[2..18]);
                        }
                    }
                } else {
                    let row_in = ggml_type.row_bytes(cols)?;
                    let n_thr = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(row_count.max(1));
                    let per_thr = row_count.div_ceil(n_thr);
                    std::thread::scope(|s| {
                        let mut q_rem = &mut qs_all[..row_count * q_stride];
                        let mut s_rem = sc_all;
                        let mut r0 = 0usize;
                        while r0 < row_count {
                            let take = per_thr.min(row_count - r0);
                            let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                            let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                            let in_chunk =
                                &bytes[(row_start + r0) * row_in..(row_start + r0 + take) * row_in];
                            q_rem = qn;
                            s_rem = sn;
                            r0 += take;
                            s.spawn(move || {
                                let mut f32_row = vec![0.0f32; cols];
                                let mut sc_tmp = vec![0u16; n_groups];
                                for r in 0..take {
                                    dequantize_gguf_row(
                                        ggml_type,
                                        &in_chunk[r * row_in..(r + 1) * row_in],
                                        &mut f32_row,
                                    )
                                    .unwrap();
                                    quantize_row_q4_g32(
                                        &f32_row,
                                        &mut qc[r * q_stride..(r + 1) * q_stride],
                                        &mut sc_tmp,
                                    );
                                    let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                                    for (g, &h) in sc_tmp.iter().enumerate() {
                                        let b = h.to_le_bytes();
                                        sd[g * 2] = b[0];
                                        sd[g * 2 + 1] = b[1];
                                    }
                                }
                            });
                        }
                    });
                }
            }
            TensorView::AegonFitq { .. } => {
                return Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into());
            }
            TensorView::AegonQ4RowPacked { bytes, .. } => {
                let row_stride = q4_row_stride_bytes(cols);
                for r in 0..row_count {
                    let src = &bytes[(row_start + r) * row_stride..(row_start + r + 1) * row_stride];
                    qs_all[r * q_stride..(r + 1) * q_stride].copy_from_slice(&src[..q_stride]);
                    sc_all[r * s_stride..(r + 1) * s_stride].copy_from_slice(&src[q_stride..q_stride + s_stride]);
                }
            }
        }
        Ok((row_count, cols))
    }
}

fn gemma4_config_from_gguf(g: &GgufFile) -> Result<Gemma4Config, String> {
    let arch = g.arch().unwrap_or("gemma4");
    if arch != "gemma4" {
        return Err(format!("expected gemma4 GGUF architecture, got '{arch}'"));
    }
    let get_u = |k: &str, def: usize| -> usize {
        g.meta(k).and_then(GgufValue::as_usize).unwrap_or(def)
    };
    let get_f = |k: &str, def: f32| -> f32 {
        g.meta(k).and_then(GgufValue::as_f32).unwrap_or(def)
    };

    let num_hidden_layers = get_u("gemma4.block_count", 42);
    let hidden_size = get_u("gemma4.embedding_length", 2560);
    let (intermediate_size, use_double_wide_mlp) = match g.meta("gemma4.feed_forward_length") {
        Some(GgufValue::Array { elem_type, count, offset }) if *count > 0 => {
            let raw = g.mmap.as_bytes();
            let read_at = |i: usize| -> usize {
                match *elem_type {
                    4 | 5 => u32::from_le_bytes(raw[*offset + i * 4..*offset + i * 4 + 4].try_into().unwrap()) as usize,
                    10 | 11 => u64::from_le_bytes(raw[*offset + i * 8..*offset + i * 8 + 8].try_into().unwrap()) as usize,
                    _ => 10240,
                }
            };
            let first = read_at(0);
            let last = read_at(*count - 1);
            (first, last == first * 2)
        }
        _ => (get_u("gemma4.feed_forward_length", 10240), false),
    };
    let num_attention_heads = get_u("gemma4.attention.head_count", 8);
    let num_key_value_heads = get_u("gemma4.attention.head_count_kv", 2);
    let global_head_dim = get_u("gemma4.attention.key_length", 512);
    let head_dim = get_u("gemma4.attention.key_length_swa", 256);
    let sliding_window = get_u("gemma4.attention.sliding_window", 512);
    let num_kv_shared_layers = get_u("gemma4.attention.shared_kv_layers", 18);
    let hidden_size_per_layer_input = get_u("gemma4.embedding_length_per_layer_input", 256);

    let (vocab_size, vocab_size_per_layer_input) = {
        let vs = g
            .tensor("token_embd.weight")
            .map(|(info, _)| info.dims[1] as usize)
            .unwrap_or(262144);
        let pvs = g
            .tensor("per_layer_token_embd.weight")
            .map(|(info, _)| info.dims[1] as usize)
            .unwrap_or(vs);
        (vs, pvs)
    };

    let layer_types = if let Some(GgufValue::Array { elem_type: 7, count, offset }) =
        g.meta("gemma4.attention.sliding_window_pattern")
    {
        let raw = &g.mmap.as_bytes()[*offset..*offset + *count];
        raw.iter()
            .map(|&b| if b != 0 { LayerType::Sliding } else { LayerType::Full })
            .collect()
    } else {
        (0..num_hidden_layers)
            .map(|i| if (i + 1) % 6 == 0 { LayerType::Full } else { LayerType::Sliding })
            .collect()
    };

    let partial_rotary_factor_full = if let Ok((info, bytes)) = g.tensor("rope_freqs.weight") {
        let half = info.dims[0] as usize;
        let rot_pairs = bytes
            .chunks_exact(4)
            .take(half)
            .filter(|c| {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                v.is_finite() && v < 1e10
            })
            .count();
        (rot_pairs as f32) / (half as f32)
    } else {
        0.25
    };

    let bos_token_id = get_u("tokenizer.ggml.bos_token_id", 2) as u32;
    let eos_primary = get_u("tokenizer.ggml.eos_token_id", 106) as u32;
    let mut eos_token_ids = vec![1, 106, 50];
    if !eos_token_ids.contains(&eos_primary) {
        eos_token_ids.push(eos_primary);
    }

    Ok(Gemma4Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        use_double_wide_mlp,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        global_head_dim,
        sliding_window,
        num_kv_shared_layers,
        hidden_size_per_layer_input,
        vocab_size_per_layer_input,
        rms_norm_eps: get_f("gemma4.attention.layer_norm_rms_epsilon", 1e-6),
        final_logit_softcapping: get_f("gemma4.final_logit_softcapping", 30.0),
        rope_theta_sliding: get_f("gemma4.rope.freq_base_swa", 10000.0),
        rope_theta_full: get_f("gemma4.rope.freq_base", 1_000_000.0),
        partial_rotary_factor_full,
        tie_word_embeddings: true,
        bos_token_id,
        eos_token_ids,
        layer_types,
    })
}

fn qwen35_config_from_gguf(g: &GgufFile) -> Result<Qwen35Config, String> {
    let get_u = |k: &str, def: usize| -> usize {
        g.meta(k).and_then(GgufValue::as_u64).map(|v| v as usize).unwrap_or(def)
    };
    let get_f = |k: &str, def: f32| -> f32 {
        g.meta(k).and_then(GgufValue::as_f32).unwrap_or(def)
    };

    let (emb_info, _) = g.tensor("token_embd.weight")?;
    let hidden_size = get_u("qwen35.embedding_length", emb_info.dims[0] as usize);
    let vocab_size = emb_info.dims[1] as usize;
    let num_hidden_layers = get_u("qwen35.block_count", 24);
    let intermediate_size = get_u("qwen35.feed_forward_length", 6144);
    let full_attention_interval = get_u("qwen35.full_attention_interval", 4);
    let num_attention_heads = get_u("qwen35.attention.head_count", 8);
    let num_key_value_heads = get_u("qwen35.attention.head_count_kv", 2);
    let head_dim = get_u("qwen35.attention.key_length", 256);
    let rotary_dim = get_u("qwen35.rope.dimension_count", 64);
    let mrope_sections = g
        .meta_u64_array("qwen35.rope.dimension_sections")
        .filter(|a| a.len() >= 3 && a[0] + a[1] + a[2] > 0)
        .map(|a| [a[0] as usize, a[1] as usize, a[2] as usize])
        .unwrap_or_else(|| Qwen35Config::default_mrope_sections(rotary_dim));
    let rope_theta = get_f("qwen35.rope.freq_base", 10_000_000.0);
    let rms_norm_eps = get_f("qwen35.attention.layer_norm_rms_epsilon", 1e-6);

    let ssm_conv_kernel = get_u("qwen35.ssm.conv_kernel", 4);
    let ssm_state_size = get_u("qwen35.ssm.state_size", 128);
    let ssm_num_k_heads = get_u("qwen35.ssm.group_count", 16);
    let ssm_num_v_heads = get_u("qwen35.ssm.time_step_rank", 16);
    let ssm_inner_size = get_u("qwen35.ssm.inner_size", 2048);

    let tie_word_embeddings = !g.has_tensor("output.weight");
    let eos_primary = get_u("tokenizer.ggml.eos_token_id", 248046) as u32;
    let mut eos_token_ids = vec![eos_primary];
    if let Some(tokens) = g.meta_string_array("tokenizer.ggml.tokens") {
        for sp in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokens.iter().position(|t| t == sp) {
                let id = id as u32;
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
    }

    Ok(Qwen35Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        full_attention_interval,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        mrope_sections,
        rope_theta,
        rms_norm_eps,
        ssm_conv_kernel,
        ssm_state_size,
        ssm_num_k_heads,
        ssm_num_v_heads,
        ssm_inner_size,
        tie_word_embeddings,
        eos_token_ids,
        qk_norm: true,
        gated_attention: true,
        attention_scale: Qwen35Config::default_attention_scale(head_dim),
        moe: None,
        conv_mix: None,
    })
}

fn qwen4_moe_config_from_gguf(g: &GgufFile) -> Result<Qwen4MoeConfig, String> {
    let get_u = |k: &str, def: usize| -> usize {
        g.meta(k).and_then(GgufValue::as_u64).map(|v| v as usize).unwrap_or(def)
    };
    let get_f = |k: &str, def: f32| -> f32 {
        g.meta(k).and_then(GgufValue::as_f32).unwrap_or(def)
    };

    let (emb_info, _) = g.tensor("token_embd.weight")?;
    let hidden_size = get_u("qwen4exp.embedding_length", emb_info.dims[0] as usize);
    let vocab_size = emb_info.dims[1] as usize;
    let num_hidden_layers = get_u("qwen4exp.block_count", 40);
    let hc_count = get_u("qwen4exp.hyper_connection.count", 4);
    let hc_lowrank = get_u("qwen4exp.hyper_connection.low_rank", 256);

    let num_attention_heads = get_u("qwen4exp.attention.head_count", 16);
    let num_key_value_heads = get_u("qwen4exp.attention.head_count_kv", 2);
    let head_dim = get_u("qwen4exp.attention.key_length", 256);
    let rotary_dim = get_u("qwen4exp.rope.dimension_count", 64);
    let rope_theta = get_f("qwen4exp.rope.freq_base", 10_000_000.0);
    let rms_norm_eps = get_f("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);

    let recurrent_layers = g
        .meta_bool_array("qwen4exp.attention.recurrent_layers")
        .unwrap_or_else(|| {
            let interval = get_u("qwen4exp.full_attention_interval", 4);
            (0..num_hidden_layers).map(|i| (i + 1) % interval != 0).collect()
        });
    let indexer_n_heads = get_u("qwen4exp.attention.indexer.head_count", 4);
    let indexer_head_dim = get_u("qwen4exp.attention.indexer.key_length", 128);
    let indexer_budget = get_u("qwen4exp.attention.indexer.top_k", 2048);
    let indexer_compress_ratio = g
        .meta_u64_array("qwen4exp.attention.compress_ratios")
        .and_then(|v| v.into_iter().find(|&r| r > 0).map(|r| r as usize))
        .unwrap_or(4);

    let ssm_conv_kernel = get_u("qwen4exp.ssm.conv_kernel", 4);
    let ssm_state_size = get_u("qwen4exp.ssm.state_size", 128);
    let ssm_num_k_heads = get_u("qwen4exp.ssm.group_count", 16);
    let ssm_num_v_heads = get_u("qwen4exp.ssm.time_step_rank", 32);
    let ssm_inner_size = get_u("qwen4exp.ssm.inner_size", 4096);

    let num_experts = get_u("qwen4exp.expert_count", 256);
    let num_experts_per_tok = get_u("qwen4exp.expert_used_count", 8);
    let moe_intermediate_size = get_u("qwen4exp.expert_feed_forward_length", 512);
    let shared_expert_intermediate_size = get_u("qwen4exp.expert_shared_feed_forward_length", 512);

    let ple_layers: Vec<usize> = g
        .meta_u64_array("qwen4exp.ple.layers")
        .unwrap_or_default()
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let ple_ngram_size = get_u("qwen4exp.ple.ngram_size", 3);
    let ple_heads_per_ngram = get_u("qwen4exp.ple.heads_per_ngram", 8);
    let ple_head_dim = get_u("qwen4exp.embedding_length_per_layer_input", 128);
    let ple_conv_kernel = get_u("qwen4exp.ple.conv_kernel", 4);
    let ple_eos_token_id = get_u("qwen4exp.ple.eos_token_id", 248044) as u32;
    let ple_layer_multipliers = g.meta_u64_array("qwen4exp.ple.layer_multipliers").unwrap_or_default();
    let ple_head_offsets = g.meta_u64_array("qwen4exp.ple.head_offsets").unwrap_or_default();
    let ple_head_vocab_sizes = g.meta_u64_array("qwen4exp.ple.head_vocab_sizes").unwrap_or_default();

    let tie_word_embeddings = !g.has_tensor("output.weight");
    let eos_primary = get_u("tokenizer.ggml.eos_token_id", 248046) as u32;
    let mut eos_token_ids = vec![eos_primary];
    if let Some(tokens) = g.meta_string_array("tokenizer.ggml.tokens") {
        for sp in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokens.iter().position(|t| t == sp) {
                let id = id as u32;
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
    }

    Ok(Qwen4MoeConfig {
        vocab_size,
        hidden_size,
        num_hidden_layers,
        hc_count,
        hc_lowrank,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        rope_theta,
        rms_norm_eps,
        recurrent_layers,
        indexer_n_heads,
        indexer_head_dim,
        indexer_budget,
        indexer_compress_ratio,
        ssm_conv_kernel,
        ssm_state_size,
        ssm_num_k_heads,
        ssm_num_v_heads,
        ssm_inner_size,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        ple_layers,
        ple_ngram_size,
        ple_heads_per_ngram,
        ple_head_dim,
        ple_conv_kernel,
        ple_eos_token_id,
        ple_layer_multipliers,
        ple_head_offsets,
        ple_head_vocab_sizes,
        tie_word_embeddings,
        eos_token_ids,
    })
}
