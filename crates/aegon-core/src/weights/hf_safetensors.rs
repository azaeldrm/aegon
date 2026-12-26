use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StDType {
    BF16,
    F16,
    F32,
    I64,
}

impl StDType {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            "I64" => Ok(Self::I64),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }

    #[inline]
    pub(super) fn elem_bytes(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }

    #[inline]
    pub(super) fn to_ggml_type(self) -> Result<GgmlType, String> {
        match self {
            Self::BF16 => Ok(GgmlType::BF16),
            Self::F16 => Ok(GgmlType::F16),
            Self::F32 => Ok(GgmlType::F32),
            Self::I64 => Err("I64 safetensors tensor is not a floating-point weight".into()),
        }
    }

    pub(super) fn decode_slice_to_f32(self, raw: &[u8], dst: &mut [f32]) -> Result<(), String> {
        let need = dst.len().saturating_mul(self.elem_bytes());
        if raw.len() < need {
            return Err(format!(
                "safetensors slice too short: {} < {need} for {:?} ({} elems)",
                raw.len(),
                self,
                dst.len()
            ));
        }
        match self {
            Self::BF16 => {
                for (i, ch) in raw[..need].chunks_exact(2).enumerate() {
                    dst[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            Self::F16 => {
                for (i, ch) in raw[..need].chunks_exact(2).enumerate() {
                    dst[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            Self::F32 => {
                for (i, ch) in raw[..need].chunks_exact(4).enumerate() {
                    dst[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
            Self::I64 => {
                return Err("cannot decode I64 tensor as f32".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(super) struct StShardTensor {
    pub(super) shard_idx: usize,
    pub(super) dtype: StDType,
    pub(super) shape: Vec<usize>,
    pub(super) data_offset: usize,
    pub(super) data_len: usize,
}

#[derive(Debug, Clone)]
pub(super) struct ConcatPart {
    pub(super) src: StShardTensor,
    pub(super) row_offset_in_out: usize,
    pub(super) rows: usize,
    pub(super) unpermuted_prefix_rows: usize,
    pub(super) block_rows: usize,
    pub(super) perm: Option<Vec<usize>>,
}

#[derive(Debug, Clone)]
pub(super) enum LogicalHfTensor {
    Direct {
        src: StShardTensor,
        rows: usize,
        cols: usize,
    },
    DirectRowSlice {
        src: StShardTensor,
        row_offset: usize,
        rows: usize,
        cols: usize,
    },
    Norm1D {
        src: StShardTensor,
        add_one: bool,
    },
    SsmA {
        src: StShardTensor,
        v_perm: Option<Vec<usize>>,
    },
    SsmDtBias {
        src: StShardTensor,
        v_perm: Option<Vec<usize>>,
    },
    SsmConv1D {
        src: StShardTensor,
        qk_rows: usize,
        v_head_dim: usize,
        v_perm: Option<Vec<usize>>,
    },
    PleConv1D {
        src: StShardTensor,
    },
    Concat2D {
        parts: Vec<ConcatPart>,
        rows: usize,
        cols: usize,
    },
    ColPermuted2D {
        src: StShardTensor,
        head_dim: usize,
        perm: Vec<usize>,
        rows: usize,
        cols: usize,
    },
    Expert3D {
        src: StShardTensor,
        num_experts: usize,
        expert_row_stride: usize,
        row_offset_in_expert: usize,
        rows: usize,
        cols: usize,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HfSkippedSummary {
    pub vision_tensors: usize,
    pub mtp_tensors: usize,
    pub indexer_tensors: usize,
    pub ple_meta_tensors: usize,
}

pub(super) enum HfArchConfig {
    Qwen35(Qwen35Config),
    Qwen4Moe(Qwen4MoeConfig),
}

pub struct HfSafetensorsSource {
    pub(super) shards: Vec<MmapFile>,
    pub(super) arch_cfg: HfArchConfig,
    pub(super) tokenizer_bytes: Vec<u8>,
    pub(super) logical: HashMap<String, LogicalHfTensor>,
    pub(super) skipped: HfSkippedSummary,
    pub(super) total_st_tensors: usize,
}

fn ssm_v_head_perm(n_k: usize, n_v: usize) -> Result<Option<Vec<usize>>, String> {
    if n_k == 0 || n_v == 0 || !n_v.is_multiple_of(n_k) {
        return Err(format!("invalid SSM head counts n_k={n_k}, n_v={n_v}"));
    }
    if n_v == n_k {
        return Ok(None);
    }
    let ratio = n_v / n_k;
    let mut perm = Vec::with_capacity(n_v);
    for sub in 0..ratio {
        for k in 0..n_k {
            perm.push(k * ratio + sub);
        }
    }
    Ok(Some(perm))
}

fn parse_mmap_safetensors_header(
    mmap: &MmapFile,
    shard_idx: usize,
    label: &str,
) -> Result<HashMap<String, StShardTensor>, String> {
    let bytes = mmap.as_bytes();
    if bytes.len() < 8 {
        return Err(format!("safetensors shard {label} truncated (< 8 bytes)"));
    }
    let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_base = 8usize
        .checked_add(hdr_len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| format!("safetensors shard {label} header_len {hdr_len} out of bounds"))?;
    let root = parse_json(&bytes[8..data_base])?;
    let obj = root
        .as_obj()
        .ok_or_else(|| format!("safetensors shard {label} header is not a JSON object"))?;

    let mut map = HashMap::with_capacity(obj.len());
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = val
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("safetensors {label}: missing dtype for '{name}'"))?;
        let dtype = StDType::parse(dtype_str)?;
        let shape_arr = val
            .get("shape")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| format!("safetensors {label}: missing shape for '{name}'"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(
                d.as_usize()
                    .ok_or_else(|| format!("safetensors {label}: bad shape dim for '{name}'"))?,
            );
        }
        let offs = val
            .get("data_offsets")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| format!("safetensors {label}: missing data_offsets for '{name}'"))?;
        if offs.len() < 2 {
            return Err(format!("safetensors {label}: bad data_offsets for '{name}'"));
        }
        let s = offs[0]
            .as_usize()
            .ok_or_else(|| format!("safetensors {label}: bad offset[0] for '{name}'"))?;
        let e = offs[1]
            .as_usize()
            .ok_or_else(|| format!("safetensors {label}: bad offset[1] for '{name}'"))?;
        if e < s {
            return Err(format!(
                "safetensors {label}: data_offsets[{s}, {e}] inverted for '{name}'"
            ));
        }
        let data_offset = data_base
            .checked_add(s)
            .ok_or_else(|| format!("safetensors {label}: offset overflow for '{name}'"))?;
        let data_len = e - s;
        let data_end = data_offset
            .checked_add(data_len)
            .ok_or_else(|| format!("safetensors {label}: end overflow for '{name}'"))?;
        if data_end > bytes.len() {
            return Err(format!(
                "safetensors {label}: tensor '{name}' range {data_offset}..{data_end} exceeds shard size {}",
                bytes.len()
            ));
        }
        let expected_elems: usize = shape.iter().copied().try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| format!("safetensors {label}: shape overflow for '{name}'"))?;
        let expected_bytes = expected_elems
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| format!("safetensors {label}: byte size overflow for '{name}'"))?;
        if data_len != expected_bytes {
            return Err(format!(
                "safetensors {label}: tensor '{name}' byte length {data_len} != shape {:?} * {}",
                shape,
                dtype.elem_bytes()
            ));
        }
        map.insert(
            name.clone(),
            StShardTensor {
                shard_idx,
                dtype,
                shape,
                data_offset,
                data_len,
            },
        );
    }
    Ok(map)
}

fn open_hf_mmap_shards(
    model_dir: &Path,
) -> Result<(Vec<MmapFile>, HashMap<String, StShardTensor>), String> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let idx_bytes = std::fs::read(&index_path)
            .map_err(|e| format!("read {}: {e}", index_path.display()))?;
        let idx_root = parse_json(&idx_bytes)?;
        let weight_map = idx_root
            .get("weight_map")
            .and_then(JsonValue::as_obj)
            .ok_or_else(|| "model.safetensors.index.json missing weight_map".to_string())?;
        let mut shard_names: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();
        if shard_names.is_empty() {
            return Err("model.safetensors.index.json weight_map is empty".into());
        }

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut shard_idx_by_name: HashMap<String, usize> =
            HashMap::with_capacity(shard_names.len());
        let mut shard_maps: Vec<HashMap<String, StShardTensor>> =
            Vec::with_capacity(shard_names.len());
        for (sidx, fname) in shard_names.iter().enumerate() {
            let spath = model_dir.join(fname);
            let mmap = MmapFile::open(&spath)?;
            let smap = parse_mmap_safetensors_header(&mmap, sidx, fname)?;
            shard_idx_by_name.insert(fname.clone(), sidx);
            shards.push(mmap);
            shard_maps.push(smap);
        }

        let mut all = HashMap::with_capacity(weight_map.len());
        for (tname, fval) in weight_map {
            let fname = fval
                .as_str()
                .ok_or_else(|| format!("non-string shard name for '{tname}'"))?;
            let sidx = shard_idx_by_name[fname];
            let info = shard_maps[sidx].remove(tname).ok_or_else(|| {
                format!(
                    "tensor '{tname}' listed in index under '{fname}' not found in shard header"
                )
            })?;
            all.insert(tname.clone(), info);
        }
        for smap in shard_maps {
            for (k, v) in smap {
                all.entry(k).or_insert(v);
            }
        }
        return Ok((shards, all));
    }

    let candidates = [
        "model.safetensors",
        "model-00000-of-00001.safetensors",
        "model.safetensors-00001-of-00001.safetensors",
    ];
    for c in candidates {
        let p = model_dir.join(c);
        if p.exists() {
            let mmap = MmapFile::open(&p)?;
            let all = parse_mmap_safetensors_header(&mmap, 0, c)?;
            return Ok((vec![mmap], all));
        }
    }
    Err(format!(
        "no model.safetensors.index.json or single safetensors file found in {}",
        model_dir.display()
    ))
}

fn read_st_i64_vec(shards: &[MmapFile], info: &StShardTensor, name: &str) -> Result<Vec<u64>, String> {
    if info.dtype != StDType::I64 {
        return Err(format!(
            "expected I64 dtype for '{name}', got {:?}",
            info.dtype
        ));
    }
    let bytes = &shards[info.shard_idx].as_bytes()[info.data_offset..info.data_offset + info.data_len];
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for ch in bytes.chunks_exact(8) {
        let v = i64::from_le_bytes(ch.try_into().unwrap());
        if v < 0 {
            return Err(format!("negative value {v} in I64 metadata tensor '{name}'"));
        }
        out.push(v as u64);
    }
    Ok(out)
}

impl HfSafetensorsSource {
    pub fn detect_qwen_hf_arch(cfg_root: &JsonValue) -> Option<ModelArch> {
        let mt = cfg_root.get("model_type").and_then(JsonValue::as_str);
        let tmt = cfg_root
            .get("text_config")
            .and_then(|tc| tc.get("model_type"))
            .and_then(JsonValue::as_str);
        match mt.or(tmt) {
            Some("qwen3_5" | "qwen3_5_text") => Some(ModelArch::Qwen35),
            Some("qwen4_moe" | "qwen4_moe_text") => Some(ModelArch::Qwen4Moe),
            _ => match tmt {
                Some("qwen3_5_text") => Some(ModelArch::Qwen35),
                Some("qwen4_moe_text") => Some(ModelArch::Qwen4Moe),
                _ => None,
            },
        }
    }

    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
        let cfg_root = parse_json(&cfg_bytes)?;
        let arch = Self::detect_qwen_hf_arch(&cfg_root).ok_or_else(|| {
            format!(
                "unsupported HF safetensors model_type {:?} in {}",
                cfg_root.get("model_type").and_then(JsonValue::as_str),
                cfg_path.display()
            )
        })?;

        let gen_cfg: Option<JsonValue> = {
            let p = model_dir.join("generation_config.json");
            if p.exists() {
                let bytes = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                Some(parse_json(&bytes)?)
            } else {
                None
            }
        };

        let tc = cfg_root.get("text_config").unwrap_or(&cfg_root);
        let pad_vocab_size = tc
            .get("vocab_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        let tokenizer = AegonTokenizer::from_hf_qwen_dir(model_dir, pad_vocab_size)?;
        let tok_eos_id = Some(tokenizer.eos_id);
        let tokenizer_bytes = tokenizer.to_bytes();

        let (shards, st_tensors) = open_hf_mmap_shards(model_dir)?;
        let total_st_tensors = st_tensors.len();
        let lm_pfx = if st_tensors.contains_key("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        let mut consumed: HashSet<String> = HashSet::with_capacity(st_tensors.len());
        let mut logical: HashMap<String, LogicalHfTensor> = HashMap::new();
        let mut skipped = HfSkippedSummary::default();

        let take_st = |name: &str,
                       st_map: &HashMap<String, StShardTensor>,
                       consumed: &mut HashSet<String>|
         -> Result<StShardTensor, String> {
            let info = st_map
                .get(name)
                .ok_or_else(|| format!("missing safetensors tensor '{name}'"))?
                .clone();
            consumed.insert(name.to_string());
            Ok(info)
        };

        let check_shape = |name: &str, info: &StShardTensor, expected: &[usize]| -> Result<(), String> {
            if info.shape != expected {
                return Err(format!(
                    "tensor '{name}' shape {:?} != expected {expected:?}",
                    info.shape
                ));
            }
            Ok(())
        };

        let check_float = |name: &str, info: &StShardTensor| -> Result<(), String> {
            info.dtype
                .to_ggml_type()
                .map(|_| ())
                .map_err(|e| format!("tensor '{name}': {e}"))
        };

        let arch_cfg = match arch {
            ModelArch::Qwen35 => {
                let cfg = Qwen35Config::from_hf_config(
                    &cfg_root,
                    gen_cfg.as_ref(),
                    tok_eos_id,
                    &|tok| tokenizer.token_to_id.get(tok).copied(),
                )?;
                let hs = cfg.hidden_size;
                let inter = cfg.intermediate_size;
                let qkv_dim = cfg.ssm_qkv_dim();
                let qk_rows = 2 * cfg.ssm_num_k_heads * cfg.ssm_state_size;
                let v_head_dim = cfg.ssm_v_head_dim();
                let v_perm = ssm_v_head_perm(cfg.ssm_num_k_heads, cfg.ssm_num_v_heads)?;

                let emb_name = format!("{lm_pfx}.embed_tokens.weight");
                let emb = take_st(&emb_name, &st_tensors, &mut consumed)?;
                check_float(&emb_name, &emb)?;
                check_shape(&emb_name, &emb, &[cfg.vocab_size, hs])?;
                logical.insert(
                    "token_embd.weight".into(),
                    LogicalHfTensor::Direct {
                        src: emb,
                        rows: cfg.vocab_size,
                        cols: hs,
                    },
                );

                if !cfg.tie_word_embeddings {
                    let lm_name = "lm_head.weight";
                    let lm = take_st(lm_name, &st_tensors, &mut consumed)?;
                    check_float(lm_name, &lm)?;
                    check_shape(lm_name, &lm, &[cfg.vocab_size, hs])?;
                    logical.insert(
                        "output.weight".into(),
                        LogicalHfTensor::Direct {
                            src: lm,
                            rows: cfg.vocab_size,
                            cols: hs,
                        },
                    );
                }

                let norm_name = format!("{lm_pfx}.norm.weight");
                let norm = take_st(&norm_name, &st_tensors, &mut consumed)?;
                check_float(&norm_name, &norm)?;
                check_shape(&norm_name, &norm, &[hs])?;
                logical.insert(
                    "output_norm.weight".into(),
                    LogicalHfTensor::Norm1D {
                        src: norm,
                        add_one: true,
                    },
                );

                for l in 0..cfg.num_hidden_layers {
                    let lp = format!("{lm_pfx}.layers.{l}");
                    let bp = format!("blk.{l}");

                    let in_n = format!("{lp}.input_layernorm.weight");
                    let info = take_st(&in_n, &st_tensors, &mut consumed)?;
                    check_float(&in_n, &info)?;
                    check_shape(&in_n, &info, &[hs])?;
                    logical.insert(
                        format!("{bp}.attn_norm.weight"),
                        LogicalHfTensor::Norm1D {
                            src: info,
                            add_one: true,
                        },
                    );

                    let post_n = format!("{lp}.post_attention_layernorm.weight");
                    let info = take_st(&post_n, &st_tensors, &mut consumed)?;
                    check_float(&post_n, &info)?;
                    check_shape(&post_n, &info, &[hs])?;
                    logical.insert(
                        format!("{bp}.post_attention_norm.weight"),
                        LogicalHfTensor::Norm1D {
                            src: info,
                            add_one: true,
                        },
                    );

                    if cfg.is_full_attention(l) {
                        let q_rows = cfg.attn_q_rows();
                        let kv_rows = cfg.num_key_value_heads * cfg.head_dim;
                        let o_cols = cfg.num_attention_heads * cfg.head_dim;
                        for (src_s, dst_s, er, ec) in [
                            ("self_attn.q_proj.weight", "attn_q.weight", q_rows, hs),
                            ("self_attn.k_proj.weight", "attn_k.weight", kv_rows, hs),
                            ("self_attn.v_proj.weight", "attn_v.weight", kv_rows, hs),
                            ("self_attn.o_proj.weight", "attn_output.weight", hs, o_cols),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[er, ec])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Direct {
                                    src: info,
                                    rows: er,
                                    cols: ec,
                                },
                            );
                        }
                        for (src_s, dst_s) in [
                            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
                            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[cfg.head_dim])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Norm1D {
                                    src: info,
                                    add_one: true,
                                },
                            );
                        }
                    } else {
                        let qkv_n = format!("{lp}.linear_attn.in_proj_qkv.weight");
                        let qkv = take_st(&qkv_n, &st_tensors, &mut consumed)?;
                        check_float(&qkv_n, &qkv)?;
                        check_shape(&qkv_n, &qkv, &[qkv_dim, hs])?;
                        logical.insert(
                            format!("{bp}.attn_qkv.weight"),
                            if let Some(ref p) = v_perm {
                                LogicalHfTensor::Concat2D {
                                    parts: vec![ConcatPart {
                                        src: qkv,
                                        row_offset_in_out: 0,
                                        rows: qkv_dim,
                                        unpermuted_prefix_rows: qk_rows,
                                        block_rows: v_head_dim,
                                        perm: Some(p.clone()),
                                    }],
                                    rows: qkv_dim,
                                    cols: hs,
                                }
                            } else {
                                LogicalHfTensor::Direct {
                                    src: qkv,
                                    rows: qkv_dim,
                                    cols: hs,
                                }
                            },
                        );

                        let z_n = format!("{lp}.linear_attn.in_proj_z.weight");
                        let z = take_st(&z_n, &st_tensors, &mut consumed)?;
                        check_float(&z_n, &z)?;
                        check_shape(&z_n, &z, &[cfg.ssm_inner_size, hs])?;
                        logical.insert(
                            format!("{bp}.attn_gate.weight"),
                            if let Some(ref p) = v_perm {
                                LogicalHfTensor::Concat2D {
                                    parts: vec![ConcatPart {
                                        src: z,
                                        row_offset_in_out: 0,
                                        rows: cfg.ssm_inner_size,
                                        unpermuted_prefix_rows: 0,
                                        block_rows: v_head_dim,
                                        perm: Some(p.clone()),
                                    }],
                                    rows: cfg.ssm_inner_size,
                                    cols: hs,
                                }
                            } else {
                                LogicalHfTensor::Direct {
                                    src: z,
                                    rows: cfg.ssm_inner_size,
                                    cols: hs,
                                }
                            },
                        );

                        let out_n = format!("{lp}.linear_attn.out_proj.weight");
                        let out_w = take_st(&out_n, &st_tensors, &mut consumed)?;
                        check_float(&out_n, &out_w)?;
                        check_shape(&out_n, &out_w, &[hs, cfg.ssm_inner_size])?;
                        logical.insert(
                            format!("{bp}.ssm_out.weight"),
                            if let Some(ref p) = v_perm {
                                LogicalHfTensor::ColPermuted2D {
                                    src: out_w,
                                    head_dim: v_head_dim,
                                    perm: p.clone(),
                                    rows: hs,
                                    cols: cfg.ssm_inner_size,
                                }
                            } else {
                                LogicalHfTensor::Direct {
                                    src: out_w,
                                    rows: hs,
                                    cols: cfg.ssm_inner_size,
                                }
                            },
                        );

                        for (src_s, dst_s) in [
                            ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
                            ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[cfg.ssm_num_v_heads, hs])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                if let Some(ref p) = v_perm {
                                    LogicalHfTensor::Concat2D {
                                        parts: vec![ConcatPart {
                                            src: info,
                                            row_offset_in_out: 0,
                                            rows: cfg.ssm_num_v_heads,
                                            unpermuted_prefix_rows: 0,
                                            block_rows: 1,
                                            perm: Some(p.clone()),
                                        }],
                                        rows: cfg.ssm_num_v_heads,
                                        cols: hs,
                                    }
                                } else {
                                    LogicalHfTensor::Direct {
                                        src: info,
                                        rows: cfg.ssm_num_v_heads,
                                        cols: hs,
                                    }
                                },
                            );
                        }

                        let conv_n = format!("{lp}.linear_attn.conv1d.weight");
                        let conv = take_st(&conv_n, &st_tensors, &mut consumed)?;
                        check_float(&conv_n, &conv)?;
                        if conv.shape != [qkv_dim, 1, cfg.ssm_conv_kernel]
                            && conv.shape != [qkv_dim, cfg.ssm_conv_kernel]
                        {
                            return Err(format!(
                                "tensor '{conv_n}' shape {:?} != [{qkv_dim}, 1, {}]",
                                conv.shape, cfg.ssm_conv_kernel
                            ));
                        }
                        logical.insert(
                            format!("{bp}.ssm_conv1d.weight"),
                            LogicalHfTensor::SsmConv1D {
                                src: conv,
                                qk_rows,
                                v_head_dim,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let a_n = format!("{lp}.linear_attn.A_log");
                        let a_info = take_st(&a_n, &st_tensors, &mut consumed)?;
                        check_float(&a_n, &a_info)?;
                        check_shape(&a_n, &a_info, &[cfg.ssm_num_v_heads])?;
                        logical.insert(
                            format!("{bp}.ssm_a"),
                            LogicalHfTensor::SsmA {
                                src: a_info,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let dt_n = format!("{lp}.linear_attn.dt_bias");
                        let dt_info = take_st(&dt_n, &st_tensors, &mut consumed)?;
                        check_float(&dt_n, &dt_info)?;
                        check_shape(&dt_n, &dt_info, &[cfg.ssm_num_v_heads])?;
                        logical.insert(
                            format!("{bp}.ssm_dt.bias"),
                            LogicalHfTensor::SsmDtBias {
                                src: dt_info,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let sn_n = format!("{lp}.linear_attn.norm.weight");
                        let sn_info = take_st(&sn_n, &st_tensors, &mut consumed)?;
                        check_float(&sn_n, &sn_info)?;
                        check_shape(&sn_n, &sn_info, &[v_head_dim])?;
                        logical.insert(
                            format!("{bp}.ssm_norm.weight"),
                            LogicalHfTensor::Norm1D {
                                src: sn_info,
                                add_one: false,
                            },
                        );
                    }

                    for (src_s, dst_s, er, ec) in [
                        ("mlp.gate_proj.weight", "ffn_gate.weight", inter, hs),
                        ("mlp.up_proj.weight", "ffn_up.weight", inter, hs),
                        ("mlp.down_proj.weight", "ffn_down.weight", hs, inter),
                    ] {
                        let sn = format!("{lp}.{src_s}");
                        let info = take_st(&sn, &st_tensors, &mut consumed)?;
                        check_float(&sn, &info)?;
                        check_shape(&sn, &info, &[er, ec])?;
                        logical.insert(
                            format!("{bp}.{dst_s}"),
                            LogicalHfTensor::Direct {
                                src: info,
                                rows: er,
                                cols: ec,
                            },
                        );
                    }
                }

                HfArchConfig::Qwen35(cfg)
            }
            ModelArch::Qwen4Moe => {
                let mut ple_layer_multipliers = Vec::new();
                let mut ple_head_offsets = Vec::new();
                let mut ple_head_vocab_sizes = Vec::new();
                let ple_ids_0based: Vec<usize> = tc
                    .get("ple_layer_ids")
                    .and_then(JsonValue::as_arr)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(JsonValue::as_usize)
                            .filter(|&id| id > 0)
                            .map(|id| id - 1)
                            .collect()
                    })
                    .unwrap_or_default();
                if let Some(&ple_l) = ple_ids_0based.first() {
                    let pfx = format!("{lm_pfx}.layers.{ple_l}.ple.ple_embedding");
                    let lm_n = format!("{pfx}.layer_multipliers");
                    let ho_n = format!("{pfx}.ngram_heads_offsets");
                    let hv_n = format!("{pfx}.ngram_heads_vocab_sizes");
                    let lm_i = take_st(&lm_n, &st_tensors, &mut consumed)?;
                    let ho_i = take_st(&ho_n, &st_tensors, &mut consumed)?;
                    let hv_i = take_st(&hv_n, &st_tensors, &mut consumed)?;
                    ple_layer_multipliers = read_st_i64_vec(&shards, &lm_i, &lm_n)?;
                    ple_head_offsets = read_st_i64_vec(&shards, &ho_i, &ho_n)?;
                    ple_head_vocab_sizes = read_st_i64_vec(&shards, &hv_i, &hv_n)?;
                    skipped.ple_meta_tensors += 3;
                }

                let cfg = Qwen4MoeConfig::from_hf_config(
                    &cfg_root,
                    gen_cfg.as_ref(),
                    tok_eos_id,
                    &|tok| tokenizer.token_to_id.get(tok).copied(),
                    ple_layer_multipliers,
                    ple_head_offsets,
                    ple_head_vocab_sizes,
                )?;
                let hs = cfg.hidden_size;
                let hc_hs = cfg.hc_hidden_size();
                let hc_lr = cfg.hc_lowrank;
                let hc_cnt = cfg.hc_count;
                let qkv_dim = cfg.ssm_qkv_dim();
                let qk_rows = 2 * cfg.ssm_num_k_heads * cfg.ssm_state_size;
                let v_head_dim = cfg.ssm_v_head_dim();
                let v_perm = ssm_v_head_perm(cfg.ssm_num_k_heads, cfg.ssm_num_v_heads)?;
                let moe_inter = cfg.moe_intermediate_size;
                let sh_inter = cfg.shared_expert_intermediate_size;

                let emb_name = format!("{lm_pfx}.embed_tokens.weight");
                let emb = take_st(&emb_name, &st_tensors, &mut consumed)?;
                check_float(&emb_name, &emb)?;
                check_shape(&emb_name, &emb, &[cfg.vocab_size, hs])?;
                logical.insert(
                    "token_embd.weight".into(),
                    LogicalHfTensor::Direct {
                        src: emb,
                        rows: cfg.vocab_size,
                        cols: hs,
                    },
                );

                if !cfg.tie_word_embeddings {
                    let lm_name = "lm_head.weight";
                    let lm = take_st(lm_name, &st_tensors, &mut consumed)?;
                    check_float(lm_name, &lm)?;
                    check_shape(lm_name, &lm, &[cfg.vocab_size, hs])?;
                    logical.insert(
                        "output.weight".into(),
                        LogicalHfTensor::Direct {
                            src: lm,
                            rows: cfg.vocab_size,
                            cols: hs,
                        },
                    );
                }

                let ohc_norm_n = format!("{lm_pfx}.hyper_connection_mixer.hc_norm.weight");
                let ohc_norm = take_st(&ohc_norm_n, &st_tensors, &mut consumed)?;
                check_float(&ohc_norm_n, &ohc_norm)?;
                check_shape(&ohc_norm_n, &ohc_norm, &[hc_hs])?;
                logical.insert(
                    "output_hc_norm.weight".into(),
                    LogicalHfTensor::Norm1D {
                        src: ohc_norm,
                        add_one: true,
                    },
                );

                let ohc_dn_n = format!("{lm_pfx}.hyper_connection_mixer.input_mix_weight_down.weight");
                let ohc_dn = take_st(&ohc_dn_n, &st_tensors, &mut consumed)?;
                check_float(&ohc_dn_n, &ohc_dn)?;
                check_shape(&ohc_dn_n, &ohc_dn, &[hc_lr, hc_hs])?;
                logical.insert(
                    "output_hc_down.weight".into(),
                    LogicalHfTensor::Direct {
                        src: ohc_dn,
                        rows: hc_lr,
                        cols: hc_hs,
                    },
                );

                let ohc_up_n = format!("{lm_pfx}.hyper_connection_mixer.input_mix_weight_up.weight");
                let ohc_up = take_st(&ohc_up_n, &st_tensors, &mut consumed)?;
                check_float(&ohc_up_n, &ohc_up)?;
                check_shape(&ohc_up_n, &ohc_up, &[hc_hs, hc_lr])?;
                logical.insert(
                    "output_hc_up.weight".into(),
                    LogicalHfTensor::Direct {
                        src: ohc_up,
                        rows: hc_hs,
                        cols: hc_lr,
                    },
                );

                if let Some(&ple_l) = cfg.ple_layers.first() {
                    let split_parts = tc
                        .get("split_ngram_parts")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(1);
                    let ngram_pfx = format!("{lm_pfx}.layers.{ple_l}.ple.ple_embedding.ngram_embedding");
                    let single_name = format!("{ngram_pfx}.weight");
                    let mut parts = Vec::with_capacity(split_parts.max(1));
                    let mut total_rows = 0usize;
                    if split_parts <= 1 && st_tensors.contains_key(&single_name) {
                        let info = take_st(&single_name, &st_tensors, &mut consumed)?;
                        check_float(&single_name, &info)?;
                        if info.shape.len() != 2 || info.shape[1] != cfg.ple_head_dim {
                            return Err(format!(
                                "engram tensor '{single_name}' shape {:?} expected [*, {}]",
                                info.shape, cfg.ple_head_dim
                            ));
                        }
                        let r = info.shape[0];
                        parts.push(ConcatPart {
                            src: info,
                            row_offset_in_out: 0,
                            rows: r,
                            unpermuted_prefix_rows: r,
                            block_rows: 1,
                            perm: None,
                        });
                        total_rows = r;
                    } else {
                        for s in 0..split_parts {
                            let sn = format!("{ngram_pfx}.shard_{s}.weight");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            if info.shape.len() != 2 || info.shape[1] != cfg.ple_head_dim {
                                return Err(format!(
                                    "engram shard '{sn}' shape {:?} expected [*, {}]",
                                    info.shape, cfg.ple_head_dim
                                ));
                            }
                            let r = info.shape[0];
                            parts.push(ConcatPart {
                                src: info,
                                row_offset_in_out: total_rows,
                                rows: r,
                                unpermuted_prefix_rows: r,
                                block_rows: 1,
                                perm: None,
                            });
                            total_rows += r;
                        }
                    }
                    let req_rows = cfg
                        .ple_head_offsets
                        .iter()
                        .zip(cfg.ple_head_vocab_sizes.iter())
                        .map(|(&o, &v)| (o + v) as usize)
                        .max()
                        .unwrap_or(0);
                    if total_rows < req_rows {
                        return Err(format!(
                            "engram total rows {total_rows} < required head range {req_rows}"
                        ));
                    }
                    logical.insert(
                        "per_layer_token_embd.weight".into(),
                        LogicalHfTensor::Concat2D {
                            parts,
                            rows: total_rows,
                            cols: cfg.ple_head_dim,
                        },
                    );
                }

                for l in 0..cfg.num_hidden_layers {
                    let lp = format!("{lm_pfx}.layers.{l}");
                    let bp = format!("blk.{l}");

                    for (hf_hc, g_hc) in [
                        ("attn_hyper_connection", "hc_attn"),
                        ("mlp_hyper_connection", "hc_ffn"),
                    ] {
                        let hn = format!("{lp}.{hf_hc}.hc_norm.weight");
                        let hni = take_st(&hn, &st_tensors, &mut consumed)?;
                        check_float(&hn, &hni)?;
                        check_shape(&hn, &hni, &[hc_hs])?;
                        logical.insert(
                            format!("{bp}.{g_hc}_norm.weight"),
                            LogicalHfTensor::Norm1D {
                                src: hni,
                                add_one: true,
                            },
                        );

                        let dn = format!("{lp}.{hf_hc}.input_mix_weight_down.weight");
                        let dni = take_st(&dn, &st_tensors, &mut consumed)?;
                        check_float(&dn, &dni)?;
                        check_shape(&dn, &dni, &[hc_lr, hc_hs])?;

                        let inj = format!("{lp}.{hf_hc}.block_inject_weight.weight");
                        let inji = take_st(&inj, &st_tensors, &mut consumed)?;
                        check_float(&inj, &inji)?;
                        check_shape(&inj, &inji, &[hc_cnt, hc_hs])?;

                        logical.insert(
                            format!("{bp}.{g_hc}_down_inject.weight"),
                            LogicalHfTensor::Concat2D {
                                parts: vec![
                                    ConcatPart {
                                        src: dni,
                                        row_offset_in_out: 0,
                                        rows: hc_lr,
                                        unpermuted_prefix_rows: hc_lr,
                                        block_rows: 1,
                                        perm: None,
                                    },
                                    ConcatPart {
                                        src: inji,
                                        row_offset_in_out: hc_lr,
                                        rows: hc_cnt,
                                        unpermuted_prefix_rows: hc_cnt,
                                        block_rows: 1,
                                        perm: None,
                                    },
                                ],
                                rows: hc_lr + hc_cnt,
                                cols: hc_hs,
                            },
                        );

                        let up = format!("{lp}.{hf_hc}.input_mix_weight_up.weight");
                        let upi = take_st(&up, &st_tensors, &mut consumed)?;
                        check_float(&up, &upi)?;
                        check_shape(&up, &upi, &[hc_hs, hc_lr])?;
                        logical.insert(
                            format!("{bp}.{g_hc}_up.weight"),
                            LogicalHfTensor::Direct {
                                src: upi,
                                rows: hc_hs,
                                cols: hc_lr,
                            },
                        );
                    }

                    if cfg.is_recurrent(l) {
                        let qkv_n = format!("{lp}.linear_attn.in_proj_qkv.weight");
                        let qkv = take_st(&qkv_n, &st_tensors, &mut consumed)?;
                        check_float(&qkv_n, &qkv)?;
                        check_shape(&qkv_n, &qkv, &[qkv_dim, hs])?;

                        let z_n = format!("{lp}.linear_attn.in_proj_z.weight");
                        let z = take_st(&z_n, &st_tensors, &mut consumed)?;
                        check_float(&z_n, &z)?;
                        check_shape(&z_n, &z, &[cfg.ssm_inner_size, hs])?;

                        logical.insert(
                            format!("{bp}.attn_qkv_gate.weight"),
                            LogicalHfTensor::Concat2D {
                                parts: vec![
                                    ConcatPart {
                                        src: qkv,
                                        row_offset_in_out: 0,
                                        rows: qkv_dim,
                                        unpermuted_prefix_rows: qk_rows,
                                        block_rows: v_head_dim,
                                        perm: v_perm.clone(),
                                    },
                                    ConcatPart {
                                        src: z,
                                        row_offset_in_out: qkv_dim,
                                        rows: cfg.ssm_inner_size,
                                        unpermuted_prefix_rows: 0,
                                        block_rows: v_head_dim,
                                        perm: v_perm.clone(),
                                    },
                                ],
                                rows: qkv_dim + cfg.ssm_inner_size,
                                cols: hs,
                            },
                        );

                        let b_n = format!("{lp}.linear_attn.in_proj_b.weight");
                        let b_in = take_st(&b_n, &st_tensors, &mut consumed)?;
                        check_float(&b_n, &b_in)?;
                        check_shape(&b_n, &b_in, &[cfg.ssm_num_v_heads, hs])?;

                        let a_in_n = format!("{lp}.linear_attn.in_proj_a.weight");
                        let a_in = take_st(&a_in_n, &st_tensors, &mut consumed)?;
                        check_float(&a_in_n, &a_in)?;
                        check_shape(&a_in_n, &a_in, &[cfg.ssm_num_v_heads, hs])?;

                        logical.insert(
                            format!("{bp}.ssm_beta_alpha.weight"),
                            LogicalHfTensor::Concat2D {
                                parts: vec![
                                    ConcatPart {
                                        src: b_in,
                                        row_offset_in_out: 0,
                                        rows: cfg.ssm_num_v_heads,
                                        unpermuted_prefix_rows: 0,
                                        block_rows: 1,
                                        perm: v_perm.clone(),
                                    },
                                    ConcatPart {
                                        src: a_in,
                                        row_offset_in_out: cfg.ssm_num_v_heads,
                                        rows: cfg.ssm_num_v_heads,
                                        unpermuted_prefix_rows: 0,
                                        block_rows: 1,
                                        perm: v_perm.clone(),
                                    },
                                ],
                                rows: 2 * cfg.ssm_num_v_heads,
                                cols: hs,
                            },
                        );

                        let out_n = format!("{lp}.linear_attn.out_proj.weight");
                        let out_w = take_st(&out_n, &st_tensors, &mut consumed)?;
                        check_float(&out_n, &out_w)?;
                        check_shape(&out_n, &out_w, &[hs, cfg.ssm_inner_size])?;
                        logical.insert(
                            format!("{bp}.ssm_out.weight"),
                            if let Some(ref p) = v_perm {
                                LogicalHfTensor::ColPermuted2D {
                                    src: out_w,
                                    head_dim: v_head_dim,
                                    perm: p.clone(),
                                    rows: hs,
                                    cols: cfg.ssm_inner_size,
                                }
                            } else {
                                LogicalHfTensor::Direct {
                                    src: out_w,
                                    rows: hs,
                                    cols: cfg.ssm_inner_size,
                                }
                            },
                        );

                        let conv_n = format!("{lp}.linear_attn.conv1d.weight");
                        let conv = take_st(&conv_n, &st_tensors, &mut consumed)?;
                        check_float(&conv_n, &conv)?;
                        if conv.shape != [qkv_dim, 1, cfg.ssm_conv_kernel]
                            && conv.shape != [qkv_dim, cfg.ssm_conv_kernel]
                        {
                            return Err(format!(
                                "tensor '{conv_n}' shape {:?} != [{qkv_dim}, 1, {}]",
                                conv.shape, cfg.ssm_conv_kernel
                            ));
                        }
                        logical.insert(
                            format!("{bp}.ssm_conv1d.weight"),
                            LogicalHfTensor::SsmConv1D {
                                src: conv,
                                qk_rows,
                                v_head_dim,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let a_n = format!("{lp}.linear_attn.A_log");
                        let a_info = take_st(&a_n, &st_tensors, &mut consumed)?;
                        check_float(&a_n, &a_info)?;
                        check_shape(&a_n, &a_info, &[cfg.ssm_num_v_heads])?;
                        logical.insert(
                            format!("{bp}.ssm_a"),
                            LogicalHfTensor::SsmA {
                                src: a_info,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let dt_n = format!("{lp}.linear_attn.dt_bias");
                        let dt_info = take_st(&dt_n, &st_tensors, &mut consumed)?;
                        check_float(&dt_n, &dt_info)?;
                        check_shape(&dt_n, &dt_info, &[cfg.ssm_num_v_heads])?;
                        logical.insert(
                            format!("{bp}.ssm_dt.bias"),
                            LogicalHfTensor::SsmDtBias {
                                src: dt_info,
                                v_perm: v_perm.clone(),
                            },
                        );

                        let sn_n = format!("{lp}.linear_attn.norm.weight");
                        let sn_info = take_st(&sn_n, &st_tensors, &mut consumed)?;
                        check_float(&sn_n, &sn_info)?;
                        check_shape(&sn_n, &sn_info, &[v_head_dim])?;
                        logical.insert(
                            format!("{bp}.ssm_norm.weight"),
                            LogicalHfTensor::Norm1D {
                                src: sn_info,
                                add_one: false,
                            },
                        );
                    } else {
                        let q_rows = cfg.num_attention_heads * cfg.head_dim * 2;
                        let kv_rows = cfg.num_key_value_heads * cfg.head_dim;
                        let o_cols = cfg.num_attention_heads * cfg.head_dim;
                        for (src_s, dst_s, er, ec) in [
                            ("self_attn.q_proj.weight", "attn_q.weight", q_rows, hs),
                            ("self_attn.k_proj.weight", "attn_k.weight", kv_rows, hs),
                            ("self_attn.v_proj.weight", "attn_v.weight", kv_rows, hs),
                            ("self_attn.o_proj.weight", "attn_output.weight", hs, o_cols),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[er, ec])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Direct {
                                    src: info,
                                    rows: er,
                                    cols: ec,
                                },
                            );
                        }
                        for (src_s, dst_s) in [
                            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
                            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[cfg.head_dim])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Norm1D {
                                    src: info,
                                    add_one: true,
                                },
                            );
                        }

                        let idx_qk_n = format!("{lp}.self_attn.indexer.index_qk_proj.weight");
                        if st_tensors.contains_key(&idx_qk_n) {
                            let iq_rows = cfg.indexer_n_heads * cfg.indexer_head_dim;
                            let ik_rows = cfg.indexer_head_dim;
                            let info = take_st(&idx_qk_n, &st_tensors, &mut consumed)?;
                            check_float(&idx_qk_n, &info)?;
                            check_shape(&idx_qk_n, &info, &[iq_rows + ik_rows, hs])?;
                            logical.insert(
                                format!("{bp}.indexer.q_proj.weight"),
                                LogicalHfTensor::DirectRowSlice {
                                    src: info.clone(),
                                    row_offset: 0,
                                    rows: iq_rows,
                                    cols: hs,
                                },
                            );
                            logical.insert(
                                format!("{bp}.indexer.k_proj.weight"),
                                LogicalHfTensor::DirectRowSlice {
                                    src: info,
                                    row_offset: iq_rows,
                                    rows: ik_rows,
                                    cols: hs,
                                },
                            );
                            skipped.indexer_tensors += 1;

                            for (src_s, dst_s) in [
                                ("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight"),
                                ("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight"),
                            ] {
                                let sn = format!("{lp}.{src_s}");
                                let ni = take_st(&sn, &st_tensors, &mut consumed)?;
                                check_float(&sn, &ni)?;
                                check_shape(&sn, &ni, &[cfg.indexer_head_dim])?;
                                logical.insert(
                                    format!("{bp}.{dst_s}"),
                                    LogicalHfTensor::Norm1D {
                                        src: ni,
                                        add_one: true,
                                    },
                                );
                                skipped.indexer_tensors += 1;
                            }
                        }
                    }

                    let rtr_n = format!("{lp}.mlp.gate.weight");
                    let rtr = take_st(&rtr_n, &st_tensors, &mut consumed)?;
                    check_float(&rtr_n, &rtr)?;
                    check_shape(&rtr_n, &rtr, &[cfg.num_experts, hs])?;
                    logical.insert(
                        format!("{bp}.ffn_gate_inp.weight"),
                        LogicalHfTensor::Direct {
                            src: rtr,
                            rows: cfg.num_experts,
                            cols: hs,
                        },
                    );

                    let sh_rtr_n = format!("{lp}.mlp.shared_expert_gate.weight");
                    let sh_rtr = take_st(&sh_rtr_n, &st_tensors, &mut consumed)?;
                    check_float(&sh_rtr_n, &sh_rtr)?;
                    if sh_rtr.shape != [1, hs] && sh_rtr.shape != [hs] {
                        return Err(format!(
                            "tensor '{sh_rtr_n}' shape {:?} != [1, {hs}] or [{hs}]",
                            sh_rtr.shape
                        ));
                    }
                    logical.insert(
                        format!("{bp}.ffn_gate_inp_shexp.weight"),
                        LogicalHfTensor::Norm1D {
                            src: sh_rtr,
                            add_one: false,
                        },
                    );

                    for (src_s, dst_s, er, ec) in [
                        ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", sh_inter, hs),
                        ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", sh_inter, hs),
                        ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", hs, sh_inter),
                    ] {
                        let sn = format!("{lp}.{src_s}");
                        let info = take_st(&sn, &st_tensors, &mut consumed)?;
                        check_float(&sn, &info)?;
                        check_shape(&sn, &info, &[er, ec])?;
                        logical.insert(
                            format!("{bp}.{dst_s}"),
                            LogicalHfTensor::Direct {
                                src: info,
                                rows: er,
                                cols: ec,
                            },
                        );
                    }

                    let gu_n = format!("{lp}.mlp.experts.gate_up_proj");
                    let gu = take_st(&gu_n, &st_tensors, &mut consumed)?;
                    check_float(&gu_n, &gu)?;
                    check_shape(&gu_n, &gu, &[cfg.num_experts, 2 * moe_inter, hs])?;
                    logical.insert(
                        format!("{bp}.ffn_gate_exps.weight"),
                        LogicalHfTensor::Expert3D {
                            src: gu.clone(),
                            num_experts: cfg.num_experts,
                            expert_row_stride: 2 * moe_inter,
                            row_offset_in_expert: 0,
                            rows: moe_inter,
                            cols: hs,
                        },
                    );
                    logical.insert(
                        format!("{bp}.ffn_up_exps.weight"),
                        LogicalHfTensor::Expert3D {
                            src: gu,
                            num_experts: cfg.num_experts,
                            expert_row_stride: 2 * moe_inter,
                            row_offset_in_expert: moe_inter,
                            rows: moe_inter,
                            cols: hs,
                        },
                    );

                    let dn_n = format!("{lp}.mlp.experts.down_proj");
                    let dn = take_st(&dn_n, &st_tensors, &mut consumed)?;
                    check_float(&dn_n, &dn)?;
                    check_shape(&dn_n, &dn, &[cfg.num_experts, hs, moe_inter])?;
                    logical.insert(
                        format!("{bp}.ffn_down_exps.weight"),
                        LogicalHfTensor::Expert3D {
                            src: dn,
                            num_experts: cfg.num_experts,
                            expert_row_stride: hs,
                            row_offset_in_expert: 0,
                            rows: hs,
                            cols: moe_inter,
                        },
                    );

                    if cfg.has_ple(l) {
                        let ple_dim = cfg.ple_embed_dim();
                        for (src_s, dst_s, er, ec) in [
                            ("ple.key_proj.weight", "ple_key.weight", hc_hs, ple_dim),
                            ("ple.value_proj.weight", "ple_value.weight", hs, ple_dim),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[er, ec])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Direct {
                                    src: info,
                                    rows: er,
                                    cols: ec,
                                },
                            );
                        }
                        for (src_s, dst_s) in [
                            ("ple.norm_key.weight", "ple_norm_key.weight"),
                            ("ple.norm_query.weight", "ple_norm_query.weight"),
                            ("ple.norm_conv.weight", "ple_norm_conv.weight"),
                        ] {
                            let sn = format!("{lp}.{src_s}");
                            let info = take_st(&sn, &st_tensors, &mut consumed)?;
                            check_float(&sn, &info)?;
                            check_shape(&sn, &info, &[hc_hs])?;
                            logical.insert(
                                format!("{bp}.{dst_s}"),
                                LogicalHfTensor::Norm1D {
                                    src: info,
                                    add_one: true,
                                },
                            );
                        }
                        let pc_n = format!("{lp}.ple.conv1d.weight");
                        let pc = take_st(&pc_n, &st_tensors, &mut consumed)?;
                        check_float(&pc_n, &pc)?;
                        if pc.shape != [hc_hs, 1, cfg.ple_conv_kernel]
                            && pc.shape != [hc_hs, cfg.ple_conv_kernel]
                        {
                            return Err(format!(
                                "tensor '{pc_n}' shape {:?} != [{hc_hs}, 1, {}]",
                                pc.shape, cfg.ple_conv_kernel
                            ));
                        }
                        logical.insert(
                            format!("{bp}.ple_conv1d.weight"),
                            LogicalHfTensor::PleConv1D { src: pc },
                        );
                    }
                }

                HfArchConfig::Qwen4Moe(cfg)
            }
            _ => unreachable!(),
        };

        let mut unexpected: Vec<String> = Vec::new();
        for name in st_tensors.keys() {
            if consumed.contains(name) {
                continue;
            }
            if name.starts_with("model.visual.") || name.starts_with("visual.") {
                skipped.vision_tensors += 1;
            } else if name.starts_with("mtp.") {
                skipped.mtp_tensors += 1;
            } else {
                unexpected.push(name.clone());
            }
        }
        if !unexpected.is_empty() {
            unexpected.sort();
            let preview: Vec<&str> = unexpected.iter().take(10).map(String::as_str).collect();
            return Err(format!(
                "unconsumed safetensors tensor(s) ({} total): {}{}",
                unexpected.len(),
                preview.join(", "),
                if unexpected.len() > 10 { ", ..." } else { "" }
            ));
        }

        Ok(Self {
            shards,
            arch_cfg,
            tokenizer_bytes,
            logical,
            skipped,
            total_st_tensors,
        })
    }
}
