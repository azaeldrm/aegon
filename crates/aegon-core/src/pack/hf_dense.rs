use super::*;

#[allow(clippy::too_many_arguments)]
fn pack_q4_gptq_reordered_heads_info(
    st: &mut File,
    src_name: &str,
    info: &StTensorInfo,
    head_dim: usize,
    perm: &[usize],
    dst_name: &str,
    had_log2: u32,
    hinv_u: &[f32],
    num_threads: usize,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    if !rows.is_multiple_of(head_dim) || perm.len() != head_dim {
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
    let mut w = vec![0.0f32; rows * cols];
    let n_heads = rows / head_dim;
    for h in 0..n_heads {
        for (dst_d, &src_d) in perm.iter().enumerate() {
            let sr = h * head_dim + src_d;
            let dr = h * head_dim + dst_d;
            decode_raw_to_f32(
                &raw[sr * row_bytes..(sr + 1) * row_bytes],
                info.dtype.as_str(),
                &mut w[dr * cols..(dr + 1) * cols],
            )
            .map_err(|e| PackError::Format(format!("{src_name}: {e}")))?;
        }
    }
    drop(raw);
    write_trunk_gptq_f32(
        MatrixQuant::Q4G32,
        &mut w,
        &info.shape,
        dst_name,
        had_log2,
        hinv_u,
        num_threads,
        writer,
        stats,
    )
}

pub(super) fn estimate_hf_gqa_dense_plan(
    model_dir: &Path,
    cfg_root: &JsonValue,
    opts: &PackOptions,
) -> Result<PackPlanEstimate, PackError> {
    let profile = opts.profile;
    let eff_had = opts.effective_had_log2();
    let (cfg, bos_id) = parse_hf_gqa_dense_config(model_dir, cfg_root)?;
    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| PackError::Io(format!("read tokenizer.json: {e}")))?;
    let tok_bin = AegonTokenizer::compile_hf_json_with_config(
        &tok_json,
        bos_id,
        cfg.eos_token_ids.first().copied(),
        Some(false),
    )
    .map_err(PackError::Format)?;
    let shards = StShardSet::open(model_dir)?;

    let is_lfm = cfg.conv_mix.is_some();
    let is_moe_model = cfg.moe.is_some();
    let use_aegon_expert_records = is_moe_model && profile == PackProfile::Q2M;
    if opts.trunk_had_log2 > 0 && !opts.trunk_gptq {
        return Err(PackError::InvalidArg(
            "--trunk-hadamard-block requires --trunk-gptq".into(),
        ));
    }
    if opts.trunk_gptq {
        if profile == PackProfile::Bf16 {
            return Err(PackError::InvalidArg(
                "--trunk-gptq cannot be combined with --profile bf16".into(),
            ));
        }
        if !is_moe_model && profile != PackProfile::Q4 {
            return Err(PackError::InvalidArg(format!(
                "--trunk-gptq on dense GqaDense models only supports --profile q4 (got '{}')",
                profile.as_str()
            )));
        }
        if opts.trunk_had_log2 != 0 && opts.trunk_had_log2 != 6 && opts.trunk_had_log2 != 7 {
            return Err(PackError::InvalidArg(format!(
                "unsupported --trunk-hadamard-block log2={} (expected 0, 6, or 7)",
                opts.trunk_had_log2
            )));
        }
    }
    if opts.copy_experts_from.is_some() && !use_aegon_expert_records {
        return Err(PackError::InvalidArg(
            "--copy-experts-from requires a GqaDense-MoE model with --profile q2_m".into(),
        ));
    }
    if opts.copy_experts_from.is_some() && opts.moe_mixed_budget.is_some() {
        return Err(PackError::InvalidArg(
            "--copy-experts-from cannot be combined with --moe-mixed".into(),
        ));
    }
    if opts.moe_mixed_budget.is_none() && opts.moe_mixed_per_layer {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer requires --moe-mixed".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_layer_norm {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-layer-norm".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_pin_edge_layers > 0 {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-pin-edge-layers".into(),
        ));
    }
    if opts.moe_mixed_budget.is_some() && !use_aegon_expert_records {
        return Err(PackError::InvalidArg(
            "--moe-mixed on GqaDense requires a MoE model with --profile q2_m".into(),
        ));
    }
    let copy_af_est: Option<AegonFile> = if let Some(ref src_p) = opts.copy_experts_from {
        Some(validate_copy_experts_source(src_p, &cfg, opts.align_experts_4k)?)
    } else {
        None
    };

    let mut tensor_count = 2usize;
    let mut est_total = if profile == PackProfile::Bf16 {
        let mut t = shards
            .info("model.embed_tokens.weight")
            .map(|i| i.shape[0] * i.shape[1] * 2)
            .unwrap_or(0);
        if !cfg.tie_word_embeddings {
            t += shards
                .info("lm_head.weight")
                .map(|i| i.shape[0] * i.shape[1] * 2)
                .unwrap_or(0);
            tensor_count += 1;
        }
        t
    } else {
        let mut t = shards
            .info("model.embed_tokens.weight")
            .map(|i| i.shape[0] * (q4_row_stride_bytes(i.shape[1] as usize) as u64))
            .unwrap_or(0);
        if !cfg.tie_word_embeddings {
            t += shards
                .info("lm_head.weight")
                .map(|i| q4_g32_total_bytes(i.shape[0] as usize, i.shape[1] as usize) as u64)
                .unwrap_or(0);
            tensor_count += 1;
        }
        t
    };
    est_total += (cfg.hidden_size as u64) * 4;

    let n_moe_layers = cfg
        .moe
        .as_ref()
        .map(|m| cfg.num_hidden_layers.saturating_sub(m.first_moe_layer))
        .unwrap_or(0);
    let mixed_est = if use_aegon_expert_records
        && let (Some(moe), Some(budget)) = (cfg.moe.as_ref(), opts.moe_mixed_budget)
    {
        if (cfg.hidden_size % 64 != 0) || (moe.expert_intermediate % 64 != 0) {
            return Err(PackError::Format(format!(
                "--moe-mixed requires hidden_size ({}) and expert_intermediate ({}) divisible by 64",
                cfg.hidden_size, moe.expert_intermediate
            )));
        }
        Some(estimate_mixed_moe_expert_bytes(
            n_moe_layers,
            moe.num_experts,
            cfg.hidden_size,
            moe.expert_intermediate,
            budget,
            opts.align_experts_4k,
        )?)
    } else {
        None
    };

    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.layers.{l}");
        let kind = cfg.layer_kind(l);
        tensor_count += 2;
        est_total += (cfg.hidden_size as u64) * 8;
        if cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm) {
            tensor_count += 2;
            est_total += (cfg.hidden_size as u64) * 8;
        }
        let q_name = if shards.tensors.contains_key(&format!("{pfx}.self_attn.q_proj.weight")) {
            format!("{pfx}.self_attn.q_proj.weight")
        } else {
            format!("{pfx}.self_attn.q_gate_proj.weight")
        };
        let o_name = if shards.tensors.contains_key(&format!("{pfx}.self_attn.o_proj.weight")) {
            format!("{pfx}.self_attn.o_proj.weight")
        } else {
            format!("{pfx}.self_attn.out_proj.weight")
        };
        let (mlp_g, mlp_u, mlp_d) = if is_lfm {
            (
                format!("{pfx}.feed_forward.w1.weight"),
                format!("{pfx}.feed_forward.w3.weight"),
                format!("{pfx}.feed_forward.w2.weight"),
            )
        } else {
            (
                format!("{pfx}.mlp.gate_proj.weight"),
                format!("{pfx}.mlp.up_proj.weight"),
                format!("{pfx}.mlp.down_proj.weight"),
            )
        };
        if is_moe_model {
            let trunk_q = if profile == PackProfile::Bf16 {
                MatrixQuant::Bf16
            } else {
                MatrixQuant::Q4G32
            };
            let est_fixed = |name: &str| -> u64 {
                shards
                    .tensors
                    .get(name)
                    .filter(|(_, i)| i.shape.len() == 2)
                    .map(|(_, i)| quant_total_bytes(trunk_q, i.shape[0] as usize, i.shape[1] as usize))
                    .unwrap_or(0)
            };
            if kind == DenseLayerKind::ShortConv {
                est_total += est_fixed(&format!("{pfx}.conv.in_proj.weight"));
                est_total += est_fixed(&format!("{pfx}.conv.out_proj.weight"));
                let conv_k = cfg.conv_mix.as_ref().map(|m| m.conv_kernel).unwrap_or(0);
                est_total += (cfg.hidden_size as u64) * (conv_k as u64) * 4;
                tensor_count += 3;
            } else {
                est_total += est_fixed(&q_name);
                est_total += est_fixed(&format!("{pfx}.self_attn.k_proj.weight"));
                est_total += est_fixed(&format!("{pfx}.self_attn.v_proj.weight"));
                est_total += est_fixed(&o_name);
                tensor_count += 4;
                if cfg.qk_norm {
                    est_total += (cfg.head_dim as u64) * 8;
                    tensor_count += 2;
                }
                if cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate) {
                    est_total += (cfg.num_attention_heads as u64) * (cfg.hidden_size as u64) * 4;
                    tensor_count += 1;
                }
            }
            if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(l)) {
                est_total += (moe.num_experts as u64) * (cfg.hidden_size as u64) * 4;
                est_total += (moe.num_experts as u64) * 4;
                tensor_count += 2;
                if moe.shared_intermediate > 0 {
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.gate_proj.weight"));
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.up_proj.weight"));
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.down_proj.weight"));
                    tensor_count += 3;
                }
                if use_aegon_expert_records {
                    if let Some(ref src_af) = copy_af_est {
                        for fmt in ExpertDType::ALL {
                            if let Ok((e, _)) = src_af.tensor(&fmt.tensor_name(l)) {
                                est_total += e.data_size;
                                tensor_count += 1;
                            }
                        }
                        if let Ok((me, _)) = src_af.tensor(&format!("blk.{l}.exps_map")) {
                            est_total += me.data_size;
                            tensor_count += 1;
                        }
                    } else if let Some((_, n_q3, n_q2)) = mixed_est {
                        tensor_count += if n_q3 > 0 && n_q2 > 0 { 3 } else { 1 };
                    } else {
                        let use_moe_g64 = opts.moe_q2_g64
                            && (cfg.hidden_size % 64 == 0)
                            && (moe.expert_intermediate % 64 == 0);
                        let fmt = if use_moe_g64 {
                            ExpertDType::Q2G64
                        } else {
                            ExpertDType::Q2G32
                        };
                        let raw = fmt.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                        let stride = if opts.align_experts_4k {
                            align_up(raw, EXPERT_ALIGN)
                        } else {
                            raw
                        };
                        est_total += (moe.num_experts as u64) * stride;
                        tensor_count += 1;
                    }
                } else {
                    let (eq, _) = moe_expert_quant_and_had(
                        profile,
                        eff_had,
                        l,
                        cfg.num_hidden_layers,
                        moe,
                        cfg.hidden_size,
                    );
                    let edt = matrix_quant_to_dtype(eq);
                    let g_stride =
                        aegon_expert_matrix_stride(edt, moe.expert_intermediate, cfg.hidden_size)
                            .unwrap_or(0) as u64;
                    let d_stride =
                        aegon_expert_matrix_stride(edt, cfg.hidden_size, moe.expert_intermediate)
                            .unwrap_or(0) as u64;
                    est_total += (moe.num_experts as u64) * (2 * g_stride + d_stride);
                    tensor_count += 3;
                }
            } else {
                est_total += est_fixed(&mlp_g);
                est_total += est_fixed(&mlp_u);
                est_total += est_fixed(&mlp_d);
                tensor_count += 3;
            }
        } else {
            if kind == DenseLayerKind::ShortConv {
                est_total += shards.est_matrix_bytes(&format!("{pfx}.conv.in_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.conv.out_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                let conv_k = cfg.conv_mix.as_ref().map(|m| m.conv_kernel).unwrap_or(0);
                est_total += (cfg.hidden_size as u64) * (conv_k as u64) * 4;
                tensor_count += 3;
            } else {
                est_total += shards.est_matrix_bytes(&q_name, profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.self_attn.k_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.self_attn.v_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                est_total += shards.est_matrix_bytes(&o_name, profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                tensor_count += 4;
                if cfg.qk_norm {
                    est_total += (cfg.head_dim as u64) * 8;
                    tensor_count += 2;
                }
                if cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate) {
                    est_total += (cfg.num_attention_heads as u64) * (cfg.hidden_size as u64) * 4;
                    tensor_count += 1;
                }
            }
            est_total += shards.est_matrix_bytes(&mlp_g, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            est_total += shards.est_matrix_bytes(&mlp_u, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            est_total += shards.est_matrix_bytes(&mlp_d, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            tensor_count += 3;
        }
    }
    if let Some((mixed_bytes, _, _)) = mixed_est {
        est_total += mixed_bytes;
    }

    Ok(PackPlanEstimate {
        arch: ModelArch::GqaDense,
        arch_id: ArchId::GqaDense,
        config_bytes: cfg.to_json_bytes(),
        tokenizer_bytes: tok_bin.len(),
        planned_tensor_count: tensor_count,
        estimated_payload_bytes: est_total,
        skipped: None,
    })
}

pub(super) fn pack_from_hf_gqa_dense(
    model_dir: &Path,
    cfg_root: &JsonValue,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let t0 = Instant::now();
    let profile = opts.profile;
    let use_mse_q4 = opts.effective_mse_q4();
    let eff_had = opts.effective_had_log2();
    let verbose = opts.verbose_stderr;
    let mut stats = PackStats::default();

    let (cfg, bos_id) = parse_hf_gqa_dense_config(model_dir, cfg_root)?;
    if let Some(vw) = vision {
        validate_vision_compat(ModelArch::GqaDense, cfg.hidden_size, vw)?;
    }

    let is_moe_model = cfg.moe.is_some();
    let use_aegon_expert_records = is_moe_model && profile == PackProfile::Q2M;
    let trunk_gptq = opts.trunk_gptq;
    let trunk_had = opts.trunk_had_log2;
    if trunk_had > 0 && !trunk_gptq {
        return Err(PackError::InvalidArg(
            "--trunk-hadamard-block requires --trunk-gptq".into(),
        ));
    }
    if trunk_gptq {
        if profile == PackProfile::Bf16 {
            return Err(PackError::InvalidArg(
                "--trunk-gptq cannot be combined with --profile bf16".into(),
            ));
        }
        if !is_moe_model && profile != PackProfile::Q4 {
            return Err(PackError::InvalidArg(format!(
                "--trunk-gptq on dense GqaDense models only supports --profile q4 (got '{}')",
                profile.as_str()
            )));
        }
        if opts.calib_dir.is_none() {
            return Err(PackError::InvalidArg(
                "--trunk-gptq requires --calib <dir> containing trunk_hess/".into(),
            ));
        }
        if trunk_had != 0 && trunk_had != 6 && trunk_had != 7 {
            return Err(PackError::InvalidArg(format!(
                "unsupported --trunk-hadamard-block log2={trunk_had} (expected 0, 6, or 7)"
            )));
        }
    }
    if opts.copy_experts_from.is_some() {
        if !is_moe_model || !use_aegon_expert_records {
            return Err(PackError::InvalidArg(
                "--copy-experts-from requires a GqaDense-MoE model with --profile q2_m".into(),
            ));
        }
        if opts.moe_mixed_budget.is_some() {
            return Err(PackError::InvalidArg(
                "--copy-experts-from cannot be combined with --moe-mixed".into(),
            ));
        }
        if opts.calib_report.is_some() {
            return Err(PackError::InvalidArg(
                "--calib-report cannot be combined with --copy-experts-from".into(),
            ));
        }
    }
    if opts.moe_mixed_budget.is_none() && opts.moe_mixed_per_layer {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer requires --moe-mixed".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_layer_norm {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-layer-norm".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_pin_edge_layers > 0 {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-pin-edge-layers".into(),
        ));
    }
    if opts.moe_mixed_budget.is_some() && !use_aegon_expert_records {
        return Err(PackError::InvalidArg(
            "--moe-mixed on GqaDense requires a MoE model with --profile q2_m".into(),
        ));
    }
    if opts.calib_dir.is_some() && !trunk_gptq {
        if !is_moe_model {
            return Err(PackError::InvalidArg(
                "--calib without --trunk-gptq is only supported for MoE models".into(),
            ));
        }
        if !use_aegon_expert_records {
            return Err(PackError::InvalidArg(
                "--calib without --trunk-gptq on GqaDense-MoE requires --profile q2_m".into(),
            ));
        }
    }

    if verbose {
        eprintln!(
            "Loaded HF GqaDense config (profile={}, mse_q4={}, had_block={}): layers={} hidden={} inter={} heads={}/{} head_dim={} vocab={} scale={} rope={} eos={:?}",
            profile.as_str(),
            use_mse_q4,
            if eff_had > 0 { 1usize << eff_had } else { 0 },
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.vocab_size,
            cfg.attention_scale,
            cfg.rope_theta,
            cfg.eos_token_ids,
        );
        eprintln!("Compiling tokenizer.json -> AEGTOK1 binary...");
    }

    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| PackError::Io(format!("read tokenizer.json: {e}")))?;
    let tok_bin = AegonTokenizer::compile_hf_json_with_config(
        &tok_json,
        bos_id,
        cfg.eos_token_ids.first().copied(),
        Some(false),
    )
    .map_err(PackError::Format)?;
    if verbose {
        eprintln!(
            "  Compiled tokenizer: {:.2} MB",
            tok_bin.len() as f64 / (1024.0 * 1024.0)
        );
    }

    let mut shards = StShardSet::open(model_dir)?;
    if verbose {
        eprintln!(
            "Parsed safetensors: {} shards, {} tensors",
            shards.files.len(),
            shards.tensors.len()
        );
    }

    for name in shards.tensors.keys() {
        if name.ends_with(".bias")
            && (name.contains(".self_attn.")
                || name.contains(".mlp.")
                || name.contains(".conv.")
                || name.contains(".feed_forward."))
        {
            return Err(PackError::Format(format!(
                "unsupported bias tensor '{name}' in safetensors"
            )));
        }
    }

    let is_lfm = cfg.conv_mix.is_some();
    let is_lfm3 = cfg_root.get("model_type").and_then(JsonValue::as_str) == Some("lfm3");
    let use_lfm2_expert_bias = cfg_root
        .get("use_expert_bias")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let lfm3_perm: Option<Vec<usize>> = if is_lfm3 && cfg.rotary_dim < cfg.head_dim {
        Some(lfm3_rope_reorder_perm(cfg.head_dim, cfg.rotary_dim))
    } else {
        None
    };

    let (mlp_pfx_moe, gate_suf_moe, up_suf_moe, down_suf_moe) = if is_lfm {
        ("feed_forward", "w1", "w3", "w2")
    } else {
        ("mlp", "gate_proj", "up_proj", "down_proj")
    };

    let gptq_threads = pack_thread_count();

    let copy_experts_af: Option<AegonFile> = if let Some(ref src_p) = opts.copy_experts_from {
        let af = validate_copy_experts_source(src_p, &cfg, opts.align_experts_4k)?;
        if verbose {
            eprintln!(
                "Validated --copy-experts-from {} (byte-for-byte routed experts copy)",
                src_p.display()
            );
        }
        Some(af)
    } else {
        None
    };

    let trunk_hess: Option<TrunkHessDir> = if trunk_gptq {
        let dir = opts.calib_dir.as_deref().unwrap();
        let th = TrunkHessDir::open(dir).map_err(PackError::Format)?;
        let first_moe = cfg
            .moe
            .as_ref()
            .map(|m| m.first_moe_layer)
            .unwrap_or(cfg.num_hidden_layers);
        let shared_inter = cfg.moe.as_ref().map(|m| m.shared_intermediate).unwrap_or(0);
        let attn_o_cols = cfg.num_attention_heads * cfg.head_dim;
        th.meta
            .validate_gqa_dense(
                cfg.num_hidden_layers,
                first_moe,
                cfg.hidden_size,
                attn_o_cols,
                cfg.intermediate_size,
                shared_inter,
            )
            .map_err(PackError::Format)?;
        if trunk_had > 0 {
            let blk = 1usize << trunk_had;
            if cfg.hidden_size % blk != 0
                || attn_o_cols % blk != 0
                || (first_moe > 0 && cfg.intermediate_size % blk != 0)
                || (shared_inter > 0 && shared_inter % blk != 0)
            {
                return Err(PackError::Format(format!(
                    "--trunk-hadamard-block {blk} incompatible with trunk dims (hidden={}, attn_o_cols={attn_o_cols}, dense_inter={}, shared_inter={shared_inter})",
                    cfg.hidden_size, cfg.intermediate_size
                )));
            }
        }
        if verbose {
            eprintln!(
                "Loaded trunk GPTQ Hessians from {} (format={}, tokens={}, had_block={}, damp={}, threads={})",
                th.dir.display(),
                th.meta.format,
                th.meta.tokens,
                if trunk_had > 0 { 1usize << trunk_had } else { 0 },
                GPTQ_DAMP_Q4_TRUNK,
                gptq_threads
            );
        }
        Some(th)
    } else {
        None
    };

    let calib_ctx: Option<(&Path, CalibMeta, CalibSplit)> = if copy_experts_af.is_none()
        && use_aegon_expert_records
        && let (Some(dir), Some(moe)) = (opts.calib_dir.as_deref(), cfg.moe.as_ref())
    {
            let meta = CalibMeta::load(dir).map_err(PackError::Format)?;
            meta.validate_moe(
                cfg.num_hidden_layers,
                cfg.hidden_size,
                moe.num_experts,
                Some(moe.top_k),
            )
            .map_err(PackError::Format)?;
            let split = meta.compute_split(opts.effective_calib_holdout());
            if verbose {
                eprintln!(
                    "Loaded GPTQ calibration from {} (tokens={}, docs={}, fit={}, eval={}, holdout={})",
                    dir.display(),
                    meta.tokens,
                    meta.docs,
                    split.fit_tokens,
                    split.total_tokens - split.eval_start,
                    split.is_holdout
                );
            }
            Some((dir, meta, split))
        } else {
            None
        };
    let calib_ctx_ref = calib_ctx.as_ref().map(|(d, m, s)| (*d, m, s));
    let do_calib_eval = calib_ctx.is_some() && opts.calib_report.is_some();
    let mut calib_layer_reports: Vec<LayerCalibMetrics> = Vec::new();
    let mut calib_totals = LayerCalibMetrics::default();
    let mut gptq_experts_secs = 0.0f64;

    let (aegon_exp_had, aegon_exp_flags, aegon_exp_fmt, aegon_use_moe_g64) =
        if use_aegon_expert_records
            && let Some(moe) = cfg.moe.as_ref()
        {
            let use_g64 = opts.moe_q2_g64
                && (cfg.hidden_size % 64 == 0)
                && (moe.expert_intermediate % 64 == 0);
            let fmt = if use_g64 {
                ExpertDType::Q2G64
            } else {
                ExpertDType::Q2G32
            };
            let had = profile.trunk_group_had_log2(eff_had, &[cfg.hidden_size, moe.expert_intermediate]);
            let flags = had
                | if opts.align_experts_4k {
                    TENSOR_FLAG_EXPERT_ALIGN_4K
                } else {
                    0
                };
            (had, flags, fmt, use_g64)
        } else {
            (0, 0, ExpertDType::Q2G32, false)
        };

    let mixed_plan: Option<MixedAllocPlan> = if copy_experts_af.is_none()
        && use_aegon_expert_records
        && let Some(moe) = cfg.moe.as_ref()
    {
        let shards_ref = &shards;
        plan_moe_mixed_alloc(
            moe.first_moe_layer,
            cfg.num_hidden_layers,
            moe.num_experts,
            cfg.hidden_size,
            moe.expert_intermediate,
            aegon_exp_had,
            opts,
            calib_ctx_ref,
            gptq_threads,
            tracker,
            |layer, eid, wg, wu, wd| {
                let ep = format!("model.layers.{layer}.{mlp_pfx_moe}.experts.{eid}");
                shards_ref.read_matrix_f32_rot(
                    &format!("{ep}.{gate_suf_moe}.weight"),
                    moe.expert_intermediate,
                    cfg.hidden_size,
                    aegon_exp_had,
                    wg,
                )?;
                shards_ref.read_matrix_f32_rot(
                    &format!("{ep}.{up_suf_moe}.weight"),
                    moe.expert_intermediate,
                    cfg.hidden_size,
                    aegon_exp_had,
                    wu,
                )?;
                shards_ref.read_matrix_f32_rot(
                    &format!("{ep}.{down_suf_moe}.weight"),
                    cfg.hidden_size,
                    moe.expert_intermediate,
                    aegon_exp_had,
                    wd,
                )?;
                Ok(())
            },
            |_| {},
        )?
    } else {
        None
    };

    let data_free_mixed_dtypes: Option<Vec<ExpertDType>> = if copy_experts_af.is_none()
        && use_aegon_expert_records
        && mixed_plan.is_none()
        && let Some(moe) = cfg.moe.as_ref()
        && let Some(frac) = parse_test_mixed_q3_frac_env()?
    {
        if (cfg.hidden_size % 64 != 0) || (moe.expert_intermediate % 64 != 0) {
            return Err(PackError::Format(format!(
                "AEGON_PACK_TEST_MIXED_Q3_FRAC requires hidden_size ({}) and expert_intermediate ({}) divisible by 64",
                cfg.hidden_size, moe.expert_intermediate
            )));
        }
        let dts = make_data_free_mixed_layer_dtypes(moe.num_experts, frac);
        if verbose {
            let n_q3 = dts.iter().filter(|&&d| d == ExpertDType::Q3G32).count();
            let n_q2 = dts.len() - n_q3;
            eprintln!(
                "Using data-free mixed expert layout (AEGON_PACK_TEST_MIXED_Q3_FRAC={frac}): Q3_G32={n_q3}, Q2_G64={n_q2} per MoE layer"
            );
        }
        Some(dts)
    } else {
        None
    };

    let mut est_total = if profile == PackProfile::Bf16 {
        let mut t = shards
            .info("model.embed_tokens.weight")
            .map(|i| i.shape[0] * i.shape[1] * 2)
            .unwrap_or(0);
        if !cfg.tie_word_embeddings {
            t += shards
                .info("lm_head.weight")
                .map(|i| i.shape[0] * i.shape[1] * 2)
                .unwrap_or(0);
        }
        t
    } else {
        let mut t = shards
            .info("model.embed_tokens.weight")
            .map(|i| i.shape[0] * (q4_row_stride_bytes(i.shape[1] as usize) as u64))
            .unwrap_or(0);
        if !cfg.tie_word_embeddings {
            t += shards
                .info("lm_head.weight")
                .map(|i| q4_g32_total_bytes(i.shape[0] as usize, i.shape[1] as usize) as u64)
                .unwrap_or(0);
        }
        t
    };
    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.layers.{l}");
        let kind = cfg.layer_kind(l);
        let q_name = if shards.tensors.contains_key(&format!("{pfx}.self_attn.q_proj.weight")) {
            format!("{pfx}.self_attn.q_proj.weight")
        } else {
            format!("{pfx}.self_attn.q_gate_proj.weight")
        };
        let o_name = if shards.tensors.contains_key(&format!("{pfx}.self_attn.o_proj.weight")) {
            format!("{pfx}.self_attn.o_proj.weight")
        } else {
            format!("{pfx}.self_attn.out_proj.weight")
        };
        let (mlp_g, mlp_u, mlp_d) = if is_lfm {
            (
                format!("{pfx}.feed_forward.w1.weight"),
                format!("{pfx}.feed_forward.w3.weight"),
                format!("{pfx}.feed_forward.w2.weight"),
            )
        } else {
            (
                format!("{pfx}.mlp.gate_proj.weight"),
                format!("{pfx}.mlp.up_proj.weight"),
                format!("{pfx}.mlp.down_proj.weight"),
            )
        };
        if is_moe_model {
            let trunk_q = if profile == PackProfile::Bf16 {
                MatrixQuant::Bf16
            } else {
                MatrixQuant::Q4G32
            };
            let est_fixed = |name: &str| -> u64 {
                shards
                    .tensors
                    .get(name)
                    .filter(|(_, i)| i.shape.len() == 2)
                    .map(|(_, i)| quant_total_bytes(trunk_q, i.shape[0] as usize, i.shape[1] as usize))
                    .unwrap_or(0)
            };
            if kind == DenseLayerKind::ShortConv {
                est_total += est_fixed(&format!("{pfx}.conv.in_proj.weight"));
                est_total += est_fixed(&format!("{pfx}.conv.out_proj.weight"));
            } else {
                est_total += est_fixed(&q_name);
                est_total += est_fixed(&format!("{pfx}.self_attn.k_proj.weight"));
                est_total += est_fixed(&format!("{pfx}.self_attn.v_proj.weight"));
                est_total += est_fixed(&o_name);
            }
            if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(l)) {
                est_total += (moe.num_experts as u64) * (cfg.hidden_size as u64) * 4;
                if moe.shared_intermediate > 0 {
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.gate_proj.weight"));
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.up_proj.weight"));
                    est_total += est_fixed(&format!("{pfx}.mlp.shared_experts.down_proj.weight"));
                }
                if use_aegon_expert_records {
                    if let Some(ref src_af) = copy_experts_af {
                        for fmt in ExpertDType::ALL {
                            if let Ok((e, _)) = src_af.tensor(&fmt.tensor_name(l)) {
                                est_total += e.data_size;
                            }
                        }
                        if let Ok((me, _)) = src_af.tensor(&format!("blk.{l}.exps_map")) {
                            est_total += me.data_size;
                        }
                    } else {
                        let s_q2 = {
                            let raw = ExpertDType::Q2G64.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                            if opts.align_experts_4k { align_up(raw, EXPERT_ALIGN) } else { raw }
                        };
                        let s_q3 = {
                            let raw = ExpertDType::Q3G32.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                            if opts.align_experts_4k { align_up(raw, EXPERT_ALIGN) } else { raw }
                        };
                        if let Some(ls) = mixed_plan.as_ref().and_then(|p| p.layer_summary(l)) {
                            est_total += (ls.q2g64_count as u64) * s_q2 + (ls.q3_count as u64) * s_q3;
                        } else if let Some(ref dts) = data_free_mixed_dtypes {
                            let n_q3 = dts.iter().filter(|&&d| d == ExpertDType::Q3G32).count() as u64;
                            let n_q2 = (dts.len() as u64) - n_q3;
                            est_total += n_q2 * s_q2 + n_q3 * s_q3;
                        } else {
                            let raw = aegon_exp_fmt.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                            let stride = if opts.align_experts_4k { align_up(raw, EXPERT_ALIGN) } else { raw };
                            est_total += (moe.num_experts as u64) * stride;
                        }
                    }
                } else {
                    let (eq, _) = moe_expert_quant_and_had(
                        profile,
                        eff_had,
                        l,
                        cfg.num_hidden_layers,
                        moe,
                        cfg.hidden_size,
                    );
                    let edt = matrix_quant_to_dtype(eq);
                    let g_stride = aegon_expert_matrix_stride(edt, moe.expert_intermediate, cfg.hidden_size)
                        .unwrap_or(0) as u64;
                    let d_stride = aegon_expert_matrix_stride(edt, cfg.hidden_size, moe.expert_intermediate)
                        .unwrap_or(0) as u64;
                    est_total += (moe.num_experts as u64) * (2 * g_stride + d_stride);
                }
            } else {
                est_total += est_fixed(&mlp_g);
                est_total += est_fixed(&mlp_u);
                est_total += est_fixed(&mlp_d);
            }
        } else {
            if kind == DenseLayerKind::ShortConv {
                est_total += shards.est_matrix_bytes(&format!("{pfx}.conv.in_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.conv.out_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
            } else {
                est_total += shards.est_matrix_bytes(&q_name, profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.self_attn.k_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                est_total += shards.est_matrix_bytes(&format!("{pfx}.self_attn.v_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                est_total += shards.est_matrix_bytes(&o_name, profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
            }
            est_total += shards.est_matrix_bytes(&mlp_g, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            est_total += shards.est_matrix_bytes(&mlp_u, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            est_total += shards.est_matrix_bytes(&mlp_d, profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
        }
    }
    tracker.set_total(est_total);
    tracker.emit("Preparing GqaDense archive", 0.02)?;

    let cfg_bytes = cfg.to_json_bytes();
    let tmp_path = tmp_path_for(out_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());
    let mut writer = AegonWriter::create(&tmp_path, ArchId::GqaDense, &cfg_bytes, &tok_bin)
        .map_err(PackError::Io)?;

    {
        let (st, info) = shards.file_and_info_mut("model.embed_tokens.weight")?;
        if profile == PackProfile::Bf16 {
            if verbose {
                eprintln!("Packing token_embd.weight (BF16)...");
            }
            pack_bf16_streaming_info(
                st,
                "model.embed_tokens.weight",
                info,
                "token_embd.weight",
                &mut writer,
                &mut stats,
                tracker,
            )?;
        } else {
            if verbose {
                eprintln!("Packing token_embd.weight (row-packed Q4_G32)...");
            }
            pack_q4_rowpacked_streaming_info(
                st,
                "model.embed_tokens.weight",
                info,
                "token_embd.weight",
                use_mse_q4,
                verbose,
                &mut writer,
                &mut stats,
                tracker,
            )?;
        }
    }

    if !cfg.tie_word_embeddings {
        let (st, info) = shards.file_and_info_mut("lm_head.weight")?;
        if profile == PackProfile::Bf16 {
            if verbose {
                eprintln!("Packing output.weight (BF16)...");
            }
            pack_bf16_streaming_info(
                st,
                "lm_head.weight",
                info,
                "output.weight",
                &mut writer,
                &mut stats,
                tracker,
            )?;
        } else if let Some(ref th) = trunk_hess {
            if verbose {
                eprintln!("Packing output.weight (Q4_G32 MSE + GPTQ, unrotated)...");
            }
            let lm_cols = info.shape[1] as usize;
            let u_lm = th
                .load_hinv_chol(
                    &th.lm_head_in_path(),
                    lm_cols,
                    0,
                    GPTQ_DAMP_Q4_TRUNK,
                    gptq_threads,
                )
                .map_err(PackError::Format)?;
            let b = pack_gptq_tensor_info(
                MatrixQuant::Q4G32,
                st,
                "lm_head.weight",
                info,
                "output.weight",
                0,
                &u_lm,
                gptq_threads,
                &mut writer,
                &mut stats,
            )?;
            tracker.advance(b, "Packing output.weight")?;
        } else {
            if verbose {
                eprintln!("Packing output.weight (Q4_G32 SoA)...");
            }
            let b = pack_q4_soa_tensor_info(
                st,
                "lm_head.weight",
                info,
                "output.weight",
                use_mse_q4,
                &mut writer,
                &mut stats,
            )?;
            tracker.advance(b, "Packing output.weight")?;
        }
    }

    {
        let final_norm_src = if is_lfm {
            "model.embedding_norm.weight"
        } else {
            "model.norm.weight"
        };
        let (st, info) = shards.file_and_info_mut(final_norm_src)?;
        pack_f32_tensor_info(st, info, "output_norm.weight", &mut writer, &mut stats)?;
    }

    let mut aegon_exp_chunk_buf: Vec<u8> = if copy_experts_af.is_none()
        && use_aegon_expert_records
        && let Some(moe) = cfg.moe.as_ref()
    {
        let max_raw = if mixed_plan.is_some() || data_free_mixed_dtypes.is_some() {
            ExpertDType::Q3G32.record_bytes(cfg.hidden_size, moe.expert_intermediate)
        } else {
            aegon_exp_fmt.record_bytes(cfg.hidden_size, moe.expert_intermediate)
        };
        let max_stride = if opts.align_experts_4k {
            align_up(max_raw as u64, EXPERT_ALIGN) as usize
        } else {
            max_raw
        };
        let slots = if calib_ctx.is_some() || mixed_plan.is_some() || data_free_mixed_dtypes.is_some() {
            gptq_threads.min(moe.num_experts.max(1))
        } else {
            8.min(moe.num_experts.max(1))
        };
        vec![0u8; slots * max_stride]
    } else {
        Vec::new()
    };

    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.layers.{l}");
        let dst = format!("blk.{l}");
        let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
        let kind = cfg.layer_kind(l);

        {
            let src = if is_lfm {
                format!("{pfx}.operator_norm.weight")
            } else {
                format!("{pfx}.input_layernorm.weight")
            };
            let (st, info) = shards.file_and_info_mut(&src)?;
            pack_f32_tensor_info(st, info, &format!("{dst}.attn_norm.weight"), &mut writer, &mut stats)?;
        }
        {
            let src = if is_lfm {
                format!("{pfx}.ffn_norm.weight")
            } else {
                format!("{pfx}.post_attention_layernorm.weight")
            };
            let (st, info) = shards.file_and_info_mut(&src)?;
            pack_f32_tensor_info(
                st,
                info,
                &format!("{dst}.post_attention_norm.weight"),
                &mut writer,
                &mut stats,
            )?;
        }
        if cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm) {
            {
                let src = format!("{pfx}.post_operator_norm.weight");
                let (st, info) = shards.file_and_info_mut(&src)?;
                pack_f32_tensor_info(st, info, &format!("{dst}.post_op_norm.weight"), &mut writer, &mut stats)?;
            }
            {
                let src = format!("{pfx}.post_ffn_norm.weight");
                let (st, info) = shards.file_and_info_mut(&src)?;
                pack_f32_tensor_info(st, info, &format!("{dst}.post_ffn_norm.weight"), &mut writer, &mut stats)?;
            }
        }

        let pack_trunk_mat = |shards: &mut StShardSet,
                              src_name: &str,
                              dst_name: &str,
                              q: MatrixQuant,
                              cols: usize,
                              had: u32,
                              writer: &mut AegonWriter,
                              stats: &mut PackStats,
                              tracker: &mut ProgressTracker<'_>|
         -> Result<(), PackError> {
            let (st, info) = shards.file_and_info_mut(src_name)?;
            if q == MatrixQuant::Bf16 {
                let rows = info.shape[0] as usize;
                let len = pack_bf16_streaming_info(
                    st,
                    src_name,
                    info,
                    dst_name,
                    writer,
                    stats,
                    tracker,
                )?;
                stats.record_trunk(rows, cols, len);
            } else {
                let b = pack_st_matrix_general_info(
                    st,
                    src_name,
                    info,
                    dst_name,
                    q,
                    had,
                    use_mse_q4,
                    writer,
                    stats,
                )?;
                tracker.advance(b, stage.clone())?;
            }
            Ok(())
        };

        let choose_trunk_q = |kind: TrunkKind, cols: usize| -> MatrixQuant {
            if is_moe_model {
                if profile == PackProfile::Bf16 {
                    MatrixQuant::Bf16
                } else {
                    MatrixQuant::Q4G32
                }
            } else {
                profile.trunk_quant(l, cfg.num_hidden_layers, kind, cols)
            }
        };

        if kind == DenseLayerKind::ShortConv {
            let conv_k = cfg
                .conv_mix
                .as_ref()
                .map(|m| m.conv_kernel)
                .ok_or_else(|| PackError::Format("ShortConv layer missing conv_mix".into()))?;
            let in_src = format!("{pfx}.conv.in_proj.weight");
            let out_src = format!("{pfx}.conv.out_proj.weight");
            let conv_src = format!("{pfx}.conv.conv.weight");

            let in_info = shards.info(&in_src)?;
            if in_info.shape != [(3 * cfg.hidden_size) as u64, cfg.hidden_size as u64] {
                return Err(PackError::Format(format!(
                    "'{in_src}' shape {:?} != [{}, {}]",
                    in_info.shape,
                    3 * cfg.hidden_size,
                    cfg.hidden_size
                )));
            }
            let out_info = shards.info(&out_src)?;
            if out_info.shape != [cfg.hidden_size as u64, cfg.hidden_size as u64] {
                return Err(PackError::Format(format!(
                    "'{out_src}' shape {:?} != [{}, {}]",
                    out_info.shape, cfg.hidden_size, cfg.hidden_size
                )));
            }
            let ic = shards.cols(&in_src)?;
            let oc = shards.cols(&out_src)?;
            let in_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[ic])
            };
            let out_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[oc])
            };
            if let Some(ref th) = trunk_hess {
                let u_in = th
                    .load_hinv_chol(
                        &th.attn_in_path(l),
                        ic,
                        in_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                {
                    let (st, info) = shards.file_and_info_mut(&in_src)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_gptq_tensor_info(
                        MatrixQuant::Q4G32,
                        st,
                        &in_src,
                        info,
                        &format!("{dst}.shortconv.in_proj.weight"),
                        in_had,
                        &u_in,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
                let u_out = th
                    .load_hinv_chol(
                        &th.attn_o_in_path(l),
                        oc,
                        out_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                {
                    let (st, info) = shards.file_and_info_mut(&out_src)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_gptq_tensor_info(
                        MatrixQuant::Q4G32,
                        st,
                        &out_src,
                        info,
                        &format!("{dst}.shortconv.out_proj.weight"),
                        out_had,
                        &u_out,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
            } else {
                pack_trunk_mat(
                    &mut shards,
                    &in_src,
                    &format!("{dst}.shortconv.in_proj.weight"),
                    choose_trunk_q(TrunkKind::SlidingOrDeltaNet, ic),
                    ic,
                    in_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_trunk_mat(
                    &mut shards,
                    &out_src,
                    &format!("{dst}.shortconv.out_proj.weight"),
                    choose_trunk_q(TrunkKind::SlidingOrDeltaNet, oc),
                    oc,
                    out_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }
            {
                let (st, info) = shards.file_and_info_mut(&conv_src)?;
                let valid_shape = info.shape == [cfg.hidden_size as u64, 1, conv_k as u64]
                    || info.shape == [cfg.hidden_size as u64, conv_k as u64];
                if !valid_shape {
                    return Err(PackError::Format(format!(
                        "'{conv_src}' shape {:?} != [{}, 1, {conv_k}]",
                        info.shape, cfg.hidden_size
                    )));
                }
                let vals = read_tensor_f32(st, info)?;
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                let len = bytes.len() as u64;
                stats.f32_tensors += 1;
                stats.f32_bytes += len;
                writer
                    .add_tensor(
                        &format!("{dst}.shortconv.conv.weight"),
                        DType::F32,
                        &[cfg.hidden_size as u64, conv_k as u64],
                        &bytes,
                    )
                    .map_err(PackError::Io)?;
            }
        } else {
            let q_src = if shards.tensors.contains_key(&format!("{pfx}.self_attn.q_proj.weight")) {
                format!("{pfx}.self_attn.q_proj.weight")
            } else {
                format!("{pfx}.self_attn.q_gate_proj.weight")
            };
            let q_info = shards.info(&q_src)?;
            if q_info.shape.len() != 2 || q_info.shape[0] as usize != cfg.attn_q_rows() {
                return Err(PackError::Format(format!(
                    "'{q_src}' shape {:?} does not match expected attn_q_rows={}",
                    q_info.shape,
                    cfg.attn_q_rows()
                )));
            }
            let k_src = format!("{pfx}.self_attn.k_proj.weight");
            let v_src = format!("{pfx}.self_attn.v_proj.weight");
            let o_src = if shards.tensors.contains_key(&format!("{pfx}.self_attn.o_proj.weight")) {
                format!("{pfx}.self_attn.o_proj.weight")
            } else {
                format!("{pfx}.self_attn.out_proj.weight")
            };

            let qc = shards.cols(&q_src)?;
            let kc = shards.cols(&k_src)?;
            let vc = shards.cols(&v_src)?;
            let oc = shards.cols(&o_src)?;

            let qkv_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[qc, kc, vc])
            };
            let o_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[oc])
            };

            let reorder_full = kind == DenseLayerKind::FullAttn && lfm3_perm.is_some();
            if let Some(ref th) = trunk_hess {
                let u_attn_in = th
                    .load_hinv_chol(
                        &th.attn_in_path(l),
                        qc,
                        qkv_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                for (src_name, dst_name, perm_opt) in [
                    (
                        q_src.as_str(),
                        format!("{dst}.attn_q.weight"),
                        lfm3_perm.as_deref().filter(|_| reorder_full),
                    ),
                    (
                        k_src.as_str(),
                        format!("{dst}.attn_k.weight"),
                        lfm3_perm.as_deref().filter(|_| reorder_full),
                    ),
                    (v_src.as_str(), format!("{dst}.attn_v.weight"), None),
                ] {
                    let (st, info) = shards.file_and_info_mut(src_name)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = if let Some(perm) = perm_opt {
                        pack_q4_gptq_reordered_heads_info(
                            st,
                            src_name,
                            info,
                            cfg.head_dim,
                            perm,
                            &dst_name,
                            qkv_had,
                            &u_attn_in,
                            gptq_threads,
                            &mut writer,
                            &mut stats,
                        )?
                    } else {
                        pack_gptq_tensor_info(
                            MatrixQuant::Q4G32,
                            st,
                            src_name,
                            info,
                            &dst_name,
                            qkv_had,
                            &u_attn_in,
                            gptq_threads,
                            &mut writer,
                            &mut stats,
                        )?
                    };
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
                let u_o_in = th
                    .load_hinv_chol(
                        &th.attn_o_in_path(l),
                        oc,
                        o_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                {
                    let (st, info) = shards.file_and_info_mut(&o_src)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_gptq_tensor_info(
                        MatrixQuant::Q4G32,
                        st,
                        &o_src,
                        info,
                        &format!("{dst}.attn_output.weight"),
                        o_had,
                        &u_o_in,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
            } else {
                if let Some(perm) = lfm3_perm.as_deref().filter(|_| reorder_full) {
                    let qq = choose_trunk_q(TrunkKind::FullAttnQk, qc);
                    let (st, info) = shards.file_and_info_mut(&q_src)?;
                    let b = pack_st_matrix_reordered_heads_info(
                        st,
                        &q_src,
                        info,
                        cfg.head_dim,
                        perm,
                        &format!("{dst}.attn_q.weight"),
                        qq,
                        qkv_had,
                        use_mse_q4,
                        &mut writer,
                        &mut stats,
                    )?;
                    tracker.advance(b, stage.clone())?;

                    let kq = choose_trunk_q(TrunkKind::FullAttnQk, kc);
                    let (st, info) = shards.file_and_info_mut(&k_src)?;
                    let b = pack_st_matrix_reordered_heads_info(
                        st,
                        &k_src,
                        info,
                        cfg.head_dim,
                        perm,
                        &format!("{dst}.attn_k.weight"),
                        kq,
                        qkv_had,
                        use_mse_q4,
                        &mut writer,
                        &mut stats,
                    )?;
                    tracker.advance(b, stage.clone())?;
                } else {
                    pack_trunk_mat(
                        &mut shards,
                        &q_src,
                        &format!("{dst}.attn_q.weight"),
                        choose_trunk_q(TrunkKind::FullAttnQk, qc),
                        qc,
                        qkv_had,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                    pack_trunk_mat(
                        &mut shards,
                        &k_src,
                        &format!("{dst}.attn_k.weight"),
                        choose_trunk_q(TrunkKind::FullAttnQk, kc),
                        kc,
                        qkv_had,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                }
                pack_trunk_mat(
                    &mut shards,
                    &v_src,
                    &format!("{dst}.attn_v.weight"),
                    choose_trunk_q(TrunkKind::FullAttnVo, vc),
                    vc,
                    qkv_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_trunk_mat(
                    &mut shards,
                    &o_src,
                    &format!("{dst}.attn_output.weight"),
                    choose_trunk_q(TrunkKind::FullAttnVo, oc),
                    oc,
                    o_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }

            if cfg.qk_norm {
                let qn_src = if shards.tensors.contains_key(&format!("{pfx}.self_attn.q_norm.weight")) {
                    format!("{pfx}.self_attn.q_norm.weight")
                } else {
                    format!("{pfx}.self_attn.q_layernorm.weight")
                };
                let kn_src = if shards.tensors.contains_key(&format!("{pfx}.self_attn.k_norm.weight")) {
                    format!("{pfx}.self_attn.k_norm.weight")
                } else {
                    format!("{pfx}.self_attn.k_layernorm.weight")
                };
                if let Some(perm) = lfm3_perm.as_deref().filter(|_| reorder_full) {
                    {
                        let (st, info) = shards.file_and_info_mut(&qn_src)?;
                        pack_f32_permuted_info(st, info, perm, &format!("{dst}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    }
                    {
                        let (st, info) = shards.file_and_info_mut(&kn_src)?;
                        pack_f32_permuted_info(st, info, perm, &format!("{dst}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                    }
                } else {
                    {
                        let (st, info) = shards.file_and_info_mut(&qn_src)?;
                        pack_f32_tensor_info(st, info, &format!("{dst}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    }
                    {
                        let (st, info) = shards.file_and_info_mut(&kn_src)?;
                        pack_f32_tensor_info(st, info, &format!("{dst}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                    }
                }
            }

            if cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate) {
                let gate_src = format!("{pfx}.self_attn.gate_proj.weight");
                let ginfo = shards.info(&gate_src)?;
                if ginfo.shape != [cfg.num_attention_heads as u64, cfg.hidden_size as u64] {
                    return Err(PackError::Format(format!(
                        "head gate '{gate_src}' shape {:?} != [{}, {}]",
                        ginfo.shape, cfg.num_attention_heads, cfg.hidden_size
                    )));
                }
                let (st, info) = shards.file_and_info_mut(&gate_src)?;
                pack_f32_tensor_info(st, info, &format!("{dst}.attn_head_gate.weight"), &mut writer, &mut stats)?;
            }
        }

        if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(l)) {
            let (mlp_pfx, gate_suf, up_suf, down_suf) = if is_lfm {
                ("feed_forward", "w1", "w3", "w2")
            } else {
                ("mlp", "gate_proj", "up_proj", "down_proj")
            };
            {
                let router_src = format!("{pfx}.{mlp_pfx}.gate.weight");
                let rinfo = shards.info(&router_src)?;
                if rinfo.shape != [moe.num_experts as u64, cfg.hidden_size as u64] {
                    return Err(PackError::Format(format!(
                        "router '{router_src}' shape {:?} != [{}, {}]",
                        rinfo.shape, moe.num_experts, cfg.hidden_size
                    )));
                }
                let (st, info) = shards.file_and_info_mut(&router_src)?;
                let b = pack_f32_tensor_info(
                    st,
                    info,
                    &format!("{dst}.ffn_gate_inp.weight"),
                    &mut writer,
                    &mut stats,
                )?;
                tracker.advance(b, stage.clone())?;
            }
            if is_lfm && !use_lfm2_expert_bias {
                let zeros = vec![0u8; moe.num_experts * 4];
                stats.f32_tensors += 1;
                stats.f32_bytes += zeros.len() as u64;
                writer
                    .add_tensor(
                        &format!("{dst}.exp_probs_b.bias"),
                        DType::F32,
                        &[moe.num_experts as u64],
                        &zeros,
                    )
                    .map_err(PackError::Io)?;
            } else {
                let bias_src = if is_lfm {
                    format!("{pfx}.feed_forward.expert_bias")
                } else {
                    format!("{pfx}.mlp.gate.e_score_correction_bias")
                };
                let binfo = shards.info(&bias_src)?;
                if binfo.shape != [moe.num_experts as u64] {
                    return Err(PackError::Format(format!(
                        "router bias '{bias_src}' shape {:?} != [{}]",
                        binfo.shape, moe.num_experts
                    )));
                }
                let (st, info) = shards.file_and_info_mut(&bias_src)?;
                pack_f32_tensor_info(
                    st,
                    info,
                    &format!("{dst}.exp_probs_b.bias"),
                    &mut writer,
                    &mut stats,
                )?;
            }

            if moe.shared_intermediate > 0 {
                let sg_src = format!("{pfx}.mlp.shared_experts.gate_proj.weight");
                let su_src = format!("{pfx}.mlp.shared_experts.up_proj.weight");
                let sd_src = format!("{pfx}.mlp.shared_experts.down_proj.weight");
                let sgc = shards.cols(&sg_src)?;
                let suc = shards.cols(&su_src)?;
                let sdc = shards.cols(&sd_src)?;
                if let Some(ref th) = trunk_hess {
                    let sgu_had = trunk_had;
                    let sd_had = trunk_had;
                    let u_sh_in = th
                        .load_hinv_chol(
                            &th.shared_in_path(l),
                            sgc,
                            sgu_had,
                            GPTQ_DAMP_Q4_TRUNK,
                            gptq_threads,
                        )
                        .map_err(PackError::Format)?;
                    for (src_name, dst_name) in [
                        (sg_src.as_str(), format!("{dst}.ffn_gate_shexp.weight")),
                        (su_src.as_str(), format!("{dst}.ffn_up_shexp.weight")),
                    ] {
                        let (st, info) = shards.file_and_info_mut(src_name)?;
                        let rows = info.shape[0] as usize;
                        let cols = info.shape[1] as usize;
                        let b = pack_gptq_tensor_info(
                            MatrixQuant::Q4G32,
                            st,
                            src_name,
                            info,
                            &dst_name,
                            sgu_had,
                            &u_sh_in,
                            gptq_threads,
                            &mut writer,
                            &mut stats,
                        )?;
                        stats.record_trunk(rows, cols, b);
                        tracker.advance(b, stage.clone())?;
                    }
                    let u_sh_down = th
                        .load_hinv_chol(
                            &th.shared_down_in_path(l),
                            sdc,
                            sd_had,
                            GPTQ_DAMP_Q4_TRUNK,
                            gptq_threads,
                        )
                        .map_err(PackError::Format)?;
                    {
                        let (st, info) = shards.file_and_info_mut(&sd_src)?;
                        let rows = info.shape[0] as usize;
                        let cols = info.shape[1] as usize;
                        let b = pack_gptq_tensor_info(
                            MatrixQuant::Q4G32,
                            st,
                            &sd_src,
                            info,
                            &format!("{dst}.ffn_down_shexp.weight"),
                            sd_had,
                            &u_sh_down,
                            gptq_threads,
                            &mut writer,
                            &mut stats,
                        )?;
                        stats.record_trunk(rows, cols, b);
                        tracker.advance(b, stage.clone())?;
                    }
                } else {
                    pack_trunk_mat(
                        &mut shards,
                        &sg_src,
                        &format!("{dst}.ffn_gate_shexp.weight"),
                        choose_trunk_q(TrunkKind::Mlp, sgc),
                        sgc,
                        0,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                    pack_trunk_mat(
                        &mut shards,
                        &su_src,
                        &format!("{dst}.ffn_up_shexp.weight"),
                        choose_trunk_q(TrunkKind::Mlp, suc),
                        suc,
                        0,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                    pack_trunk_mat(
                        &mut shards,
                        &sd_src,
                        &format!("{dst}.ffn_down_shexp.weight"),
                        choose_trunk_q(TrunkKind::Mlp, sdc),
                        sdc,
                        0,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                }
            }

            if use_aegon_expert_records {
                if let Some(ref src_af) = copy_experts_af {
                    copy_moe_layer_aegon_records(
                        src_af,
                        l,
                        cfg.num_hidden_layers,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?;
                } else {
                    let layer_plan = if let Some(ref plan) = mixed_plan {
                        MoeLayerPackPlan::Mixed(&plan.dtypes[l])
                    } else if let Some(ref dts) = data_free_mixed_dtypes {
                        MoeLayerPackPlan::Mixed(dts.as_slice())
                    } else {
                        MoeLayerPackPlan::Homogeneous {
                            fmt: aegon_exp_fmt,
                            use_mse: true,
                        }
                    };
                    let shards_ref = &shards;
                    let (lm_opt, exp_secs) = pack_moe_layer_aegon_records(
                        l,
                        cfg.num_hidden_layers,
                        moe.num_experts,
                        cfg.hidden_size,
                        moe.expert_intermediate,
                        aegon_exp_had,
                        aegon_exp_flags,
                        opts.align_experts_4k,
                        layer_plan,
                        calib_ctx_ref,
                        do_calib_eval,
                        gptq_threads,
                        verbose,
                        &mut aegon_exp_chunk_buf,
                        &mut writer,
                        &mut stats,
                        tracker,
                        |eid, wg, wu, wd| {
                            let ep = format!("model.layers.{l}.{mlp_pfx}.experts.{eid}");
                            shards_ref.read_matrix_f32_rot(
                                &format!("{ep}.{gate_suf}.weight"),
                                moe.expert_intermediate,
                                cfg.hidden_size,
                                aegon_exp_had,
                                wg,
                            )?;
                            shards_ref.read_matrix_f32_rot(
                                &format!("{ep}.{up_suf}.weight"),
                                moe.expert_intermediate,
                                cfg.hidden_size,
                                aegon_exp_had,
                                wu,
                            )?;
                            shards_ref.read_matrix_f32_rot(
                                &format!("{ep}.{down_suf}.weight"),
                                cfg.hidden_size,
                                moe.expert_intermediate,
                                aegon_exp_had,
                                wd,
                            )?;
                            Ok(())
                        },
                    )?;
                    gptq_experts_secs += exp_secs;
                    if let Some(lm) = lm_opt {
                        calib_totals.accumulate(&lm);
                        calib_layer_reports.push(lm);
                    }
                }
            } else {
                let (exp_q, exp_had) = moe_expert_quant_and_had(
                    profile,
                    eff_had,
                    l,
                    cfg.num_hidden_layers,
                    moe,
                    cfg.hidden_size,
                );
                pack_st_experts_3d(
                    &mut shards,
                    l,
                    cfg.num_hidden_layers,
                    moe.num_experts,
                    moe.expert_intermediate,
                    cfg.hidden_size,
                    mlp_pfx,
                    gate_suf,
                    &format!("{dst}.ffn_gate_exps.weight"),
                    exp_q,
                    exp_had,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_st_experts_3d(
                    &mut shards,
                    l,
                    cfg.num_hidden_layers,
                    moe.num_experts,
                    moe.expert_intermediate,
                    cfg.hidden_size,
                    mlp_pfx,
                    up_suf,
                    &format!("{dst}.ffn_up_exps.weight"),
                    exp_q,
                    exp_had,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_st_experts_3d(
                    &mut shards,
                    l,
                    cfg.num_hidden_layers,
                    moe.num_experts,
                    cfg.hidden_size,
                    moe.expert_intermediate,
                    mlp_pfx,
                    down_suf,
                    &format!("{dst}.ffn_down_exps.weight"),
                    exp_q,
                    exp_had,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }
        } else {
            let (g_src, u_src, d_src) = if is_lfm {
                (
                    format!("{pfx}.feed_forward.w1.weight"),
                    format!("{pfx}.feed_forward.w3.weight"),
                    format!("{pfx}.feed_forward.w2.weight"),
                )
            } else {
                (
                    format!("{pfx}.mlp.gate_proj.weight"),
                    format!("{pfx}.mlp.up_proj.weight"),
                    format!("{pfx}.mlp.down_proj.weight"),
                )
            };
            let gc = shards.cols(&g_src)?;
            let uc = shards.cols(&u_src)?;
            let dc = shards.cols(&d_src)?;
            let gu_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[gc, uc])
            };
            let d_had = if trunk_hess.is_some() {
                trunk_had
            } else if is_moe_model {
                0
            } else {
                profile.trunk_group_had_log2(eff_had, &[dc])
            };
            if let Some(ref th) = trunk_hess {
                let u_mlp_in = th
                    .load_hinv_chol(
                        &th.mlp_in_path(l),
                        gc,
                        gu_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                for (src_name, dst_name) in [
                    (g_src.as_str(), format!("{dst}.ffn_gate.weight")),
                    (u_src.as_str(), format!("{dst}.ffn_up.weight")),
                ] {
                    let (st, info) = shards.file_and_info_mut(src_name)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_gptq_tensor_info(
                        MatrixQuant::Q4G32,
                        st,
                        src_name,
                        info,
                        &dst_name,
                        gu_had,
                        &u_mlp_in,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
                let u_mlp_down = th
                    .load_hinv_chol(
                        &th.mlp_down_in_path(l),
                        dc,
                        d_had,
                        GPTQ_DAMP_Q4_TRUNK,
                        gptq_threads,
                    )
                    .map_err(PackError::Format)?;
                {
                    let (st, info) = shards.file_and_info_mut(&d_src)?;
                    let rows = info.shape[0] as usize;
                    let cols = info.shape[1] as usize;
                    let b = pack_gptq_tensor_info(
                        MatrixQuant::Q4G32,
                        st,
                        &d_src,
                        info,
                        &format!("{dst}.ffn_down.weight"),
                        d_had,
                        &u_mlp_down,
                        gptq_threads,
                        &mut writer,
                        &mut stats,
                    )?;
                    stats.record_trunk(rows, cols, b);
                    tracker.advance(b, stage.clone())?;
                }
            } else {
                pack_trunk_mat(
                    &mut shards,
                    &g_src,
                    &format!("{dst}.ffn_gate.weight"),
                    choose_trunk_q(TrunkKind::Mlp, gc),
                    gc,
                    gu_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_trunk_mat(
                    &mut shards,
                    &u_src,
                    &format!("{dst}.ffn_up.weight"),
                    choose_trunk_q(TrunkKind::Mlp, uc),
                    uc,
                    gu_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_trunk_mat(
                    &mut shards,
                    &d_src,
                    &format!("{dst}.ffn_down.weight"),
                    choose_trunk_q(TrunkKind::Mlp, dc),
                    dc,
                    d_had,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }
        }

        if verbose && ((l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers || is_moe_model) {
            eprintln!(
                "  Packed layer {}/{} ({:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    tracker.emit("Finalizing archive", 0.99)?;
    writer.finish().map_err(PackError::Io)?;
    std::fs::rename(&tmp_path, out_path).map_err(|e| {
        PackError::Io(format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            out_path.display()
        ))
    })?;
    guard.disarm();

    let mut calib_done_report: Option<CalibReport> = None;
    let mut calib_applied_info: Option<(usize, f64)> = None;
    if let Some((calib_dir, _, calib_split)) = calib_ctx {
        if do_calib_eval {
            let moe_dtype = if mixed_plan.is_some() {
                "MIXED(Q2_G64+Q3_G32)".to_string()
            } else if aegon_use_moe_g64 {
                "Q2_G64".to_string()
            } else {
                "Q2_G32".to_string()
            };
            calib_done_report = Some(CalibReport {
                calib_dir: calib_dir.display().to_string(),
                model: model_dir.display().to_string(),
                profile: profile.as_str().to_string(),
                had_block: if aegon_exp_had > 0 {
                    1usize << aegon_exp_had
                } else {
                    0
                },
                moe_dtype,
                split: calib_split,
                pack_secs: 0.0,
                gptq_experts_secs,
                layers: calib_layer_reports,
                totals: calib_totals,
                mixed_plan,
            });
        } else {
            calib_applied_info = Some((calib_split.fit_tokens, gptq_experts_secs));
        }
    }

    let output_bytes = std::fs::metadata(out_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();
    tracker.finish();

    emit_calib_report(calib_done_report, calib_applied_info, elapsed_secs, opts)?;

    if verbose {
        stats.print(profile, use_mse_q4, eff_had);
        eprintln!(
            "DONE: wrote {} ({:.2} GB) in {:.1}s",
            out_path.display(),
            output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            elapsed_secs
        );
    }

    Ok(PackSummary {
        arch: ModelArch::GqaDense,
        profile,
        mse_q4: use_mse_q4,
        had_log2: eff_had,
        stats,
        output_bytes,
        elapsed_secs,
    })
}
