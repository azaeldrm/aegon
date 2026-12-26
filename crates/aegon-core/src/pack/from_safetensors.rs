use super::*;

fn pack_st_gptq_q4(
    st: &mut File,
    map: &HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    had_log2: u32,
    hinv_u: &[f32],
    num_threads: usize,
    record_trunk: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let info = map
        .get(src_name)
        .ok_or_else(|| PackError::Format(format!("missing tensor {src_name}")))?;
    let b = pack_gptq_tensor_info(
        MatrixQuant::Q4G32,
        st,
        src_name,
        info,
        dst_name,
        had_log2,
        hinv_u,
        num_threads,
        writer,
        stats,
    )?;
    if record_trunk {
        let rows = info.shape[0] as usize;
        let cols = info.shape[1] as usize;
        stats.record_trunk(rows, cols, b);
    }
    Ok(b)
}

pub(super) fn pack_from_safetensors_dir(
    model_dir: &Path,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let raw_cfg_bytes = std::fs::read(model_dir.join("config.json"))
        .map_err(|e| PackError::Io(format!("read config.json: {e}")))?;
    let cfg_root = parse_json(&raw_cfg_bytes).map_err(PackError::Format)?;
    if HfSafetensorsSource::detect_qwen_hf_arch(&cfg_root).is_some() {
        let w = WeightSource::open_hf_dir(model_dir).map_err(|e| {
            if e.starts_with("read ") || e.starts_with("open ") || e.starts_with("mmap failed:") {
                PackError::Io(e)
            } else {
                PackError::Format(e)
            }
        })?;
        return pack_from_weight_source(w, model_dir, vision, out_path, opts, tracker);
    }
    if cfg_root.get("model_type").and_then(JsonValue::as_str) == Some("dory2") {
        return pack_from_hf_dory2(model_dir, &cfg_root, vision, out_path, opts, tracker);
    }
    if matches!(
        cfg_root.get("model_type").and_then(JsonValue::as_str),
        Some("llama" | "granite" | "minicpm5_moe" | "lfm3" | "lfm2_moe")
    ) {
        return pack_from_hf_gqa_dense(model_dir, &cfg_root, vision, out_path, opts, tracker);
    }

    let t0 = Instant::now();
    let profile = opts.profile;
    let trunk_gptq = opts.trunk_gptq;
    let trunk_had = opts.trunk_had_log2;
    if opts.copy_experts_from.is_some() {
        return Err(PackError::InvalidArg(
            "--copy-experts-from is not supported for Gemma 4 models".into(),
        ));
    }
    if trunk_had > 0 && !trunk_gptq {
        return Err(PackError::InvalidArg(
            "--trunk-hadamard-block requires --trunk-gptq".into(),
        ));
    }
    if trunk_gptq {
        if profile != PackProfile::Q4 {
            return Err(PackError::InvalidArg(format!(
                "--trunk-gptq on Gemma 4 only supports --profile q4 (got {})",
                profile.as_str()
            )));
        }
        if opts.calib_dir.is_none() {
            return Err(PackError::InvalidArg(
                "--trunk-gptq requires --calib <dir> containing trunk_hess/".into(),
            ));
        }
        if !matches!(trunk_had, 0 | 6 | 7) {
            return Err(PackError::InvalidArg(format!(
                "unsupported --trunk-hadamard-block log2={trunk_had} (expected 0, 6, or 7)"
            )));
        }
    } else if opts.calib_dir.is_some() {
        return Err(PackError::InvalidArg(
            "--calib on Gemma 4 requires --trunk-gptq".into(),
        ));
    }
    if profile == PackProfile::Bf16 {
        return Err(PackError::InvalidArg(
            "bf16 profile is only supported for HF safetensors llama/granite models".into(),
        ));
    }
    let use_mse_q4 = opts.effective_mse_q4();
    let eff_had = opts.effective_had_log2();
    let summary_had = if trunk_gptq { trunk_had } else { eff_had };
    let verbose = opts.verbose_stderr;
    let mut stats = PackStats::default();

    let cfg = Gemma4Config::from_json_bytes(&raw_cfg_bytes).map_err(PackError::Format)?;
    let vision_plan = match vision {
        Some(vw) => {
            validate_vision_compat(ModelArch::Gemma4, cfg.hidden_size, vw)?;
            Some(plan_vision_tensors(vw)?)
        }
        None => None,
    };
    let cfg_bytes = match vision {
        Some(vw) => embed_vision_config_json(&raw_cfg_bytes, &vw.cfg)?,
        None => raw_cfg_bytes,
    };
    if verbose {
        eprintln!(
            "Loaded Gemma4 config (profile={}, mse_q4={}, had_block={}): layers={} hidden={} inter={} heads={}/{} head_dim={}/{} kv_shared={} ple_dim={}",
            profile.as_str(),
            use_mse_q4,
            if summary_had > 0 { 1usize << summary_had } else { 0 },
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.global_head_dim,
            cfg.num_kv_shared_layers,
            cfg.hidden_size_per_layer_input
        );
        eprintln!("Compiling tokenizer.json -> AEGTOK1 binary...");
    }

    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| PackError::Io(format!("read tokenizer.json: {e}")))?;
    let tok_bin = AegonTokenizer::compile_hf_json(&tok_json).map_err(PackError::Format)?;
    if verbose {
        eprintln!(
            "  Compiled tokenizer: {:.2} MB",
            tok_bin.len() as f64 / (1024.0 * 1024.0)
        );
    }

    let mut st = File::open(model_dir.join("model.safetensors"))
        .map_err(|e| PackError::Io(format!("open model.safetensors: {e}")))?;
    let (_, map) = parse_safetensors_header(&mut st)?;
    if verbose {
        eprintln!("Parsed safetensors header: {} tensors", map.len());
    }

    let st_cols = |name: &str| -> Result<usize, PackError> {
        let info = map
            .get(name)
            .ok_or_else(|| PackError::Format(format!("missing tensor {name}")))?;
        Ok(*info
            .shape
            .get(1)
            .ok_or_else(|| PackError::Format(format!("expected 2D matrix for {name}")))?
            as usize)
    };

    let gptq_threads = pack_thread_count();
    let trunk_hess: Option<TrunkHessDir> = if trunk_gptq {
        let dir = opts.calib_dir.as_deref().unwrap();
        let th = TrunkHessDir::open(dir).map_err(PackError::Format)?;
        th.meta
            .validate_arch("gemma4", cfg.num_hidden_layers, cfg.hidden_size)
            .map_err(PackError::Format)?;
        if trunk_had > 0 {
            let blk = 1usize << trunk_had;
            let check_div = |name: &str| -> Result<(), PackError> {
                let cols = st_cols(name)?;
                if !cols.is_multiple_of(blk) {
                    return Err(PackError::Format(format!(
                        "--trunk-hadamard-block {blk} requires cols % {blk} == 0 for {name} (got {cols})"
                    )));
                }
                Ok(())
            };
            for l in 0..cfg.num_hidden_layers {
                let pfx = format!("model.language_model.layers.{l}");
                check_div(&format!("{pfx}.self_attn.q_proj.weight"))?;
                check_div(&format!("{pfx}.self_attn.o_proj.weight"))?;
                if !cfg.is_kv_shared(l) {
                    check_div(&format!("{pfx}.self_attn.k_proj.weight"))?;
                    let v_src = format!("{pfx}.self_attn.v_proj.weight");
                    if map.contains_key(&v_src) {
                        check_div(&v_src)?;
                    }
                }
                check_div(&format!("{pfx}.mlp.gate_proj.weight"))?;
                check_div(&format!("{pfx}.mlp.up_proj.weight"))?;
                check_div(&format!("{pfx}.mlp.down_proj.weight"))?;
                if cfg.hidden_size_per_layer_input > 0 {
                    if th.layer_path(l, "ple_gate_in").is_file() {
                        check_div(&format!("{pfx}.per_layer_input_gate.weight"))?;
                    }
                    if th.layer_path(l, "ple_proj_in").is_file() {
                        check_div(&format!("{pfx}.per_layer_projection.weight"))?;
                    }
                }
            }
        }
        if verbose {
            eprintln!(
                "Loaded Gemma4 trunk GPTQ Hessians from {} (format={}, tokens={}, had_block={}, damp={}, threads={})",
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

    let mut est_total = est_st_rowpacked(&map, "model.language_model.embed_tokens.weight");
    if cfg.hidden_size_per_layer_input > 0 {
        est_total += est_st_rowpacked(&map, "model.language_model.embed_tokens_per_layer.weight");
        est_total += est_st_q4(
            &map,
            "model.language_model.per_layer_model_projection.weight",
        );
    }
    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let (qk_kind, vo_kind) = if cfg.layer_types[l] == LayerType::Full {
            (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
        } else {
            (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
        };
        est_total += est_st_trunk(&map, &format!("{pfx}.self_attn.q_proj.weight"), profile, l, cfg.num_hidden_layers, qk_kind);
        est_total += est_st_trunk(&map, &format!("{pfx}.self_attn.o_proj.weight"), profile, l, cfg.num_hidden_layers, vo_kind);
        if !cfg.is_kv_shared(l) {
            est_total += est_st_trunk(&map, &format!("{pfx}.self_attn.k_proj.weight"), profile, l, cfg.num_hidden_layers, qk_kind);
            est_total += est_st_trunk(&map, &format!("{pfx}.self_attn.v_proj.weight"), profile, l, cfg.num_hidden_layers, vo_kind);
        }
        est_total += est_st_trunk(&map, &format!("{pfx}.mlp.gate_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
        est_total += est_st_trunk(&map, &format!("{pfx}.mlp.up_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
        est_total += est_st_trunk(&map, &format!("{pfx}.mlp.down_proj.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
        if cfg.hidden_size_per_layer_input > 0 {
            est_total += est_st_q4(&map, &format!("{pfx}.per_layer_input_gate.weight"));
            est_total += est_st_q4(&map, &format!("{pfx}.per_layer_projection.weight"));
        }
    }
    if let Some((_, vision_bytes)) = &vision_plan {
        est_total = est_total.saturating_add(*vision_bytes);
    }
    tracker.set_total(est_total);
    tracker.emit("Preparing Gemma 4 archive", 0.02)?;

    let tmp_path = tmp_path_for(out_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());
    let mut writer = AegonWriter::create(&tmp_path, ArchId::Gemma4Text, &cfg_bytes, &tok_bin)
        .map_err(PackError::Io)?;

    if verbose {
        eprintln!("Packing embed_tokens (row-packed Q4_G32)...");
    }
    pack_q4_rowpacked_streaming(
        &mut st,
        &map,
        "model.language_model.embed_tokens.weight",
        "embed",
        use_mse_q4,
        verbose,
        &mut writer,
        &mut stats,
        tracker,
    )?;

    if cfg.hidden_size_per_layer_input > 0 {
        if verbose {
            eprintln!("Packing embed_tokens_per_layer (row-packed Q4_G32, mmap'd at runtime)...");
        }
        pack_q4_rowpacked_streaming(
            &mut st,
            &map,
            "model.language_model.embed_tokens_per_layer.weight",
            "ple",
            use_mse_q4,
            verbose,
            &mut writer,
            &mut stats,
            tracker,
        )?;
        let b = pack_q4_soa_tensor(
            &mut st,
            &map,
            "model.language_model.per_layer_model_projection.weight",
            "ple_model_proj",
            use_mse_q4,
            &mut writer,
            &mut stats,
        )?;
        tracker.advance(b, "Packing ple_model_proj")?;
        pack_f32_tensor(
            &mut st,
            &map,
            "model.language_model.per_layer_projection_norm.weight",
            "ple_proj_norm",
            &mut writer,
            &mut stats,
        )?;
    }

    pack_f32_tensor(
        &mut st,
        &map,
        "model.language_model.norm.weight",
        "final_norm",
        &mut writer,
        &mut stats,
    )?;

    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let dst = format!("l{l}");
        let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
        let (qk_kind, vo_kind) = if cfg.layer_types[l] == LayerType::Full {
            (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
        } else {
            (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
        };

        pack_f32_tensor(&mut st, &map, &format!("{pfx}.input_layernorm.weight"), &format!("{dst}.in_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_attention_layernorm.weight"), &format!("{dst}.post_attn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.pre_feedforward_layernorm.weight"), &format!("{dst}.pre_ffn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_feedforward_layernorm.weight"), &format!("{dst}.post_ffn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.layer_scalar"), &format!("{dst}.scalar"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.q_norm.weight"), &format!("{dst}.q_norm"), &mut writer, &mut stats)?;

        let q_src = format!("{pfx}.self_attn.q_proj.weight");
        let o_src = format!("{pfx}.self_attn.o_proj.weight");
        let k_src = format!("{pfx}.self_attn.k_proj.weight");
        let v_src = format!("{pfx}.self_attn.v_proj.weight");
        let q_cols = st_cols(&q_src)?;
        let o_cols = st_cols(&o_src)?;

        if let Some(ref th) = trunk_hess {
            let u_attn_in = th
                .load_hinv_chol(&th.attn_in_path(l), q_cols, trunk_had, GPTQ_DAMP_Q4_TRUNK, gptq_threads)
                .map_err(PackError::Format)?;
            let b = pack_st_gptq_q4(&mut st, &map, &q_src, &format!("{dst}.q"), trunk_had, &u_attn_in, gptq_threads, true, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            if !cfg.is_kv_shared(l) {
                pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.k_norm.weight"), &format!("{dst}.k_norm"), &mut writer, &mut stats)?;
                let b = pack_st_gptq_q4(&mut st, &map, &k_src, &format!("{dst}.k"), trunk_had, &u_attn_in, gptq_threads, true, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if map.contains_key(&v_src) {
                    let b = pack_st_gptq_q4(&mut st, &map, &v_src, &format!("{dst}.v"), trunk_had, &u_attn_in, gptq_threads, true, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                }
            }
            drop(u_attn_in);
            let u_o_in = th
                .load_hinv_chol(&th.attn_o_in_path(l), o_cols, trunk_had, GPTQ_DAMP_Q4_TRUNK, gptq_threads)
                .map_err(PackError::Format)?;
            let b = pack_st_gptq_q4(&mut st, &map, &o_src, &format!("{dst}.o"), trunk_had, &u_o_in, gptq_threads, true, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
        } else {
            let mut qkv_cols = vec![q_cols];
            if !cfg.is_kv_shared(l) {
                qkv_cols.push(st_cols(&k_src)?);
                qkv_cols.push(st_cols(&v_src)?);
            }
            let qkv_had = profile.trunk_group_had_log2(eff_had, &qkv_cols);
            let o_had = profile.trunk_group_had_log2(eff_had, &[o_cols]);

            let q_q = profile.trunk_quant(l, cfg.num_hidden_layers, qk_kind, q_cols);
            let o_q = profile.trunk_quant(l, cfg.num_hidden_layers, vo_kind, o_cols);
            let b = pack_st_matrix_general(&mut st, &map, &q_src, &format!("{dst}.q"), q_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            let b = pack_st_matrix_general(&mut st, &map, &o_src, &format!("{dst}.o"), o_q, o_had, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;

            if !cfg.is_kv_shared(l) {
                pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.k_norm.weight"), &format!("{dst}.k_norm"), &mut writer, &mut stats)?;
                let k_cols = st_cols(&k_src)?;
                let v_cols = st_cols(&v_src)?;
                let k_q = profile.trunk_quant(l, cfg.num_hidden_layers, qk_kind, k_cols);
                let v_q = profile.trunk_quant(l, cfg.num_hidden_layers, vo_kind, v_cols);
                let b = pack_st_matrix_general(&mut st, &map, &k_src, &format!("{dst}.k"), k_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_st_matrix_general(&mut st, &map, &v_src, &format!("{dst}.v"), v_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
            }
        }

        let g_src = format!("{pfx}.mlp.gate_proj.weight");
        let u_src = format!("{pfx}.mlp.up_proj.weight");
        let d_src = format!("{pfx}.mlp.down_proj.weight");
        let g_cols = st_cols(&g_src)?;
        let u_cols = st_cols(&u_src)?;
        let d_cols = st_cols(&d_src)?;
        if let Some(ref th) = trunk_hess {
            let u_mlp_in = th
                .load_hinv_chol(&th.mlp_in_path(l), g_cols, trunk_had, GPTQ_DAMP_Q4_TRUNK, gptq_threads)
                .map_err(PackError::Format)?;
            let b = pack_st_gptq_q4(&mut st, &map, &g_src, &format!("{dst}.gate"), trunk_had, &u_mlp_in, gptq_threads, true, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            let b = pack_st_gptq_q4(&mut st, &map, &u_src, &format!("{dst}.up"), trunk_had, &u_mlp_in, gptq_threads, true, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            drop(u_mlp_in);
            let u_down_in = th
                .load_hinv_chol(&th.mlp_down_in_path(l), d_cols, trunk_had, GPTQ_DAMP_Q4_TRUNK, gptq_threads)
                .map_err(PackError::Format)?;
            let b = pack_st_gptq_q4(&mut st, &map, &d_src, &format!("{dst}.down"), trunk_had, &u_down_in, gptq_threads, true, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
        } else {
            let gu_had = profile.trunk_group_had_log2(eff_had, &[g_cols, u_cols]);
            let d_had = profile.trunk_group_had_log2(eff_had, &[d_cols]);
            let g_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, g_cols);
            let u_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, u_cols);
            let d_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, d_cols);
            let b = pack_st_matrix_general(&mut st, &map, &g_src, &format!("{dst}.gate"), g_q, gu_had, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            let b = pack_st_matrix_general(&mut st, &map, &u_src, &format!("{dst}.up"), u_q, gu_had, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
            let b = pack_st_matrix_general(&mut st, &map, &d_src, &format!("{dst}.down"), d_q, d_had, use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, stage.clone())?;
        }

        if cfg.hidden_size_per_layer_input > 0 {
            let pg_src = format!("{pfx}.per_layer_input_gate.weight");
            let pp_src = format!("{pfx}.per_layer_projection.weight");
            if let Some(ref th) = trunk_hess {
                let pg_hess = th.layer_path(l, "ple_gate_in");
                let b = if pg_hess.is_file() {
                    let pg_cols = st_cols(&pg_src)?;
                    let u_pg = th
                        .load_hinv_chol(&pg_hess, pg_cols, trunk_had, GPTQ_DAMP_Q4_TRUNK, gptq_threads)
                        .map_err(PackError::Format)?;
                    pack_st_gptq_q4(&mut st, &map, &pg_src, &format!("{dst}.ple_gate"), trunk_had, &u_pg, gptq_threads, false, &mut writer, &mut stats)?
                } else {
                    pack_q4_soa_tensor(&mut st, &map, &pg_src, &format!("{dst}.ple_gate"), use_mse_q4, &mut writer, &mut stats)?
                };
                tracker.advance(b, stage.clone())?;

                let pp_hess = th.layer_path(l, "ple_proj_in");
                let b = if pp_hess.is_file() {
                    let pp_cols = st_cols(&pp_src)?;
                    let u_pp = th
                        .load_hinv_chol(&pp_hess, pp_cols, trunk_had, GPTQ_DAMP_Q4_TRUNK, gptq_threads)
                        .map_err(PackError::Format)?;
                    pack_st_gptq_q4(&mut st, &map, &pp_src, &format!("{dst}.ple_proj"), trunk_had, &u_pp, gptq_threads, false, &mut writer, &mut stats)?
                } else {
                    pack_q4_soa_tensor(&mut st, &map, &pp_src, &format!("{dst}.ple_proj"), use_mse_q4, &mut writer, &mut stats)?
                };
                tracker.advance(b, stage.clone())?;
            } else {
                let b = pack_q4_soa_tensor(&mut st, &map, &pg_src, &format!("{dst}.ple_gate"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_q4_soa_tensor(&mut st, &map, &pp_src, &format!("{dst}.ple_proj"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
            }
            pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_per_layer_input_norm.weight"), &format!("{dst}.post_ple_norm"), &mut writer, &mut stats)?;
        }

        if verbose && ((l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers) {
            eprintln!(
                "  Packed layer {}/{} ({:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    if let (Some(vw), Some((plan, _))) = (vision, vision_plan.as_ref()) {
        pack_vision_tensors(vw, plan, verbose, &mut writer, &mut stats, tracker)?;
    }

    tracker.emit("Finalizing archive", 0.99)?;
    writer.finish().map_err(PackError::Io)?;
    std::fs::rename(&tmp_path, out_path)
        .map_err(|e| PackError::Io(format!("rename {} -> {}: {e}", tmp_path.display(), out_path.display())))?;
    guard.disarm();

    let output_bytes = std::fs::metadata(out_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();
    tracker.finish();

    if verbose {
        stats.print(profile, use_mse_q4, summary_had);
        eprintln!(
            "DONE: wrote {} ({:.2} GB) in {:.1}s",
            out_path.display(),
            output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            elapsed_secs
        );
    }

    Ok(PackSummary {
        arch: ModelArch::Gemma4,
        profile,
        mse_q4: use_mse_q4,
        had_log2: summary_had,
        stats,
        output_bytes,
        elapsed_secs,
    })
}
