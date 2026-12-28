use super::*;

fn qwen35_ssm_v_head_perm(n_k: usize, n_v: usize) -> Result<Option<Vec<usize>>, PackError> {
    if n_k == 0 || n_v == 0 || !n_v.is_multiple_of(n_k) {
        return Err(PackError::Format(format!(
            "invalid SSM head counts n_k={n_k}, n_v={n_v}"
        )));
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

fn load_hinv_chol_head_permuted(
    th: &TrunkHessDir,
    path: &Path,
    cols: usize,
    head_dim: usize,
    perm: Option<&[usize]>,
    had_log2: u32,
    damp_ratio: f64,
    num_threads: usize,
) -> Result<Vec<f32>, PackError> {
    let Some(perm) = perm else {
        return th
            .load_hinv_chol(path, cols, had_log2, damp_ratio, num_threads)
            .map_err(PackError::Format);
    };
    if perm.len() * head_dim != cols {
        return Err(PackError::Format(format!(
            "head permutation length {} * head_dim {head_dim} != cols {cols}",
            perm.len()
        )));
    }
    let h_src = crate::gptq::load_triu_f64_hessian(path, cols).map_err(PackError::Format)?;
    let mut h_perm = vec![0.0f64; cols * cols];
    for (dst_hi, &src_hi) in perm.iter().enumerate() {
        let d_r0 = dst_hi * head_dim;
        let s_r0 = src_hi * head_dim;
        for r in 0..head_dim {
            let d_row = (d_r0 + r) * cols;
            let s_row = (s_r0 + r) * cols;
            for (dst_hj, &src_hj) in perm.iter().enumerate() {
                let d_c0 = dst_hj * head_dim;
                let s_c0 = src_hj * head_dim;
                h_perm[d_row + d_c0..d_row + d_c0 + head_dim]
                    .copy_from_slice(&h_src[s_row + s_c0..s_row + s_c0 + head_dim]);
            }
        }
    }
    drop(h_src);
    if had_log2 > 0 {
        crate::gptq::rotate_hessian_fwht_f64(&mut h_perm, cols, had_log2)
            .map_err(PackError::Format)?;
    }
    let (u, mult) =
        crate::gptq::try_compute_hinv_chol_parallel(&h_perm, cols, damp_ratio, num_threads)
            .map_err(|reason| {
                PackError::Format(format!(
                    "trunk Hessian '{}' cannot be factorized: {reason}",
                    path.display()
                ))
            })?;
    if mult > 1.0 {
        eprintln!(
            "WARNING: trunk Hessian '{}' required escalated damping {:.4} ({:.0}x base {:.4})",
            path.display(),
            damp_ratio * mult,
            mult,
            damp_ratio
        );
    }
    Ok(u)
}

pub(super) fn pack_from_gguf(
    gguf_path: &Path,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let w = WeightSource::open(gguf_path).map_err(|e| {
        if e.starts_with("open ") || e.starts_with("read header ") {
            PackError::Io(e)
        } else {
            PackError::Format(e)
        }
    })?;
    if !matches!(w, WeightSource::Gguf(_)) {
        return Err(PackError::Format(format!(
            "input file is not a GGUF archive: {}",
            gguf_path.display()
        )));
    }
    pack_from_weight_source(w, gguf_path, vision, out_path, opts, tracker)
}

pub(super) fn pack_from_weight_source(
    w: WeightSource,
    src_path: &Path,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let t0 = Instant::now();
    let profile = opts.profile;
    let arch = w.arch();
    if opts.copy_experts_from.is_some() {
        return Err(PackError::InvalidArg(
            "--copy-experts-from is only supported for HF GqaDense/MiniCPM5-MoE models".into(),
        ));
    }
    if opts.trunk_had_log2 > 0 && !opts.trunk_gptq {
        return Err(PackError::InvalidArg(
            "--trunk-hadamard-block requires --trunk-gptq".into(),
        ));
    }
    if opts.trunk_gptq {
        if !matches!(w, WeightSource::HfSafetensors(_)) {
            return Err(PackError::InvalidArg(
                "--trunk-gptq is not supported for GGUF inputs (use HF safetensors directory)"
                    .into(),
            ));
        }
        if arch != ModelArch::Qwen35 {
            return Err(PackError::InvalidArg(format!(
                "--trunk-gptq is only supported for HF Qwen3.5 in this path (got {arch:?})"
            )));
        }
        if profile != PackProfile::Q4 {
            return Err(PackError::InvalidArg(format!(
                "--trunk-gptq for Qwen3.5 only supports --profile q4 (got --profile {})",
                profile.as_str()
            )));
        }
        if opts.calib_dir.is_none() {
            return Err(PackError::InvalidArg(
                "--trunk-gptq requires --calib <dir> containing trunk_hess/".into(),
            ));
        }
        if !matches!(opts.trunk_had_log2, 0 | 6 | 7) {
            return Err(PackError::InvalidArg(format!(
                "unsupported --trunk-hadamard-block log2={} (expected 0, 6, or 7)",
                opts.trunk_had_log2
            )));
        }
    }
    if profile == PackProfile::Bf16 {
        return Err(PackError::InvalidArg(
            "bf16 profile is only supported for HF safetensors llama/granite models".into(),
        ));
    }
    let use_mse_q4 = opts.effective_mse_q4();
    let eff_had = opts.effective_had_log2();
    let verbose = opts.verbose_stderr;

    let tok = w.load_tokenizer().map_err(PackError::Format)?;
    let tok_bin = tok.to_bytes();
    let mut stats = PackStats::default();
    if verbose {
        if let Some(hf) = w.hf_source() {
            let sk = hf.skipped_summary();
            eprintln!(
                "Opened HF safetensors {:?} ({} shards, {} tensors; skipped: vision={}, mtp={}, indexer={}, ple_meta={}) (arch={:?}, profile={}, mse_q4={}, had_block={}, tokenizer={:.2} MB)",
                src_path.file_name().unwrap_or_default(),
                hf.num_shards(),
                hf.total_safetensors_tensors(),
                sk.vision_tensors,
                sk.mtp_tensors,
                sk.indexer_tensors,
                sk.ple_meta_tensors,
                arch,
                profile.as_str(),
                use_mse_q4,
                if eff_had > 0 { 1usize << eff_had } else { 0 },
                tok_bin.len() as f64 / (1024.0 * 1024.0)
            );
        } else {
            eprintln!(
                "Opened GGUF {:?} (arch={:?}, profile={}, mse_q4={}, had_block={}, tokenizer={:.2} MB)",
                src_path.file_name().unwrap_or_default(),
                arch,
                profile.as_str(),
                use_mse_q4,
                if eff_had > 0 { 1usize << eff_had } else { 0 },
                tok_bin.len() as f64 / (1024.0 * 1024.0)
            );
        }
    }

    let tmp_path = tmp_path_for(out_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());
    if opts.calib_dir.is_some()
        && arch != ModelArch::Qwen4Moe
        && !(arch == ModelArch::Qwen35 && opts.trunk_gptq)
    {
        return Err(PackError::InvalidArg(format!(
            "--calib without --trunk-gptq is only supported for Qwen4Moe models (got {arch:?})"
        )));
    }
    let mut calib_done_report: Option<CalibReport> = None;
    let mut calib_applied_info: Option<(usize, f64)> = None;

    match arch {
        ModelArch::GqaDense => {
            return Err(PackError::Format(
                "GQA dense models are packed from their Hugging Face safetensors folder".into(),
            ));
        }
        ModelArch::Dory2 => {
            return Err(PackError::Format(
                "Dory2 models are packed from their Hugging Face safetensors folder".into(),
            ));
        }
        ModelArch::Gemma4 => {
            let cfg = w.load_gemma4_config().map_err(PackError::Format)?;
            let vision_plan = match vision {
                Some(vw) => {
                    validate_vision_compat(ModelArch::Gemma4, cfg.hidden_size, vw)?;
                    Some(plan_vision_tensors(vw)?)
                }
                None => None,
            };
            let mut est_total = est_gguf_rowpacked(&w, "embed");
            if cfg.hidden_size_per_layer_input > 0 {
                est_total += est_gguf_rowpacked(&w, "ple");
                est_total += est_gguf_q4(&w, "ple_model_proj");
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("l{l}");
                let (qk_kind, vo_kind) = if cfg.layer_types[l] == LayerType::Full {
                    (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
                } else {
                    (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
                };
                est_total += est_gguf_trunk(&w, &format!("{p}.q"), profile, l, cfg.num_hidden_layers, qk_kind);
                est_total += est_gguf_trunk(&w, &format!("{p}.o"), profile, l, cfg.num_hidden_layers, vo_kind);
                if !cfg.is_kv_shared(l) {
                    est_total += est_gguf_trunk(&w, &format!("{p}.k"), profile, l, cfg.num_hidden_layers, qk_kind);
                    if w.has_tensor(&format!("{p}.v")) {
                        est_total += est_gguf_trunk(&w, &format!("{p}.v"), profile, l, cfg.num_hidden_layers, vo_kind);
                    }
                }
                est_total += est_gguf_trunk(&w, &format!("{p}.gate"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.up"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.down"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                if cfg.hidden_size_per_layer_input > 0 {
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_gate"));
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_proj"));
                }
            }
            if let Some((_, vision_bytes)) = &vision_plan {
                est_total = est_total.saturating_add(*vision_bytes);
            }
            tracker.set_total(est_total);
            tracker.emit("Preparing Gemma 4 archive", 0.02)?;

            let cfg_bytes = match vision {
                Some(vw) => embed_vision_config_json(&cfg.to_json_bytes(), &vw.cfg)?,
                None => cfg.to_json_bytes(),
            };
            let mut writer = AegonWriter::create(&tmp_path, ArchId::Gemma4Text, &cfg_bytes, &tok_bin)
                .map_err(PackError::Io)?;
            pack_gguf_q4_rowpacked_streaming(&w, "embed", use_mse_q4, verbose, &mut writer, &mut stats, tracker)?;
            if cfg.hidden_size_per_layer_input > 0 {
                pack_gguf_q4_rowpacked_streaming(&w, "ple", use_mse_q4, verbose, &mut writer, &mut stats, tracker)?;
                let b = pack_gguf_q4_soa(&w, "ple_model_proj", use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, "Packing ple_model_proj")?;
                pack_gguf_f32(&w, "ple_proj_norm", &mut writer, &mut stats)?;
            }
            pack_gguf_f32(&w, "final_norm", &mut writer, &mut stats)?;
            for l in 0..cfg.num_hidden_layers {
                let p = format!("l{l}");
                let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
                let (qk_kind, vo_kind) = if cfg.layer_types[l] == LayerType::Full {
                    (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
                } else {
                    (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
                };
                pack_gguf_f32(&w, &format!("{p}.in_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_attn_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.pre_ffn_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_ffn_norm"), &mut writer, &mut stats)?;
                if w.has_tensor(&format!("{p}.scalar")) {
                    pack_gguf_f32(&w, &format!("{p}.scalar"), &mut writer, &mut stats)?;
                }
                pack_gguf_f32(&w, &format!("{p}.q_norm"), &mut writer, &mut stats)?;

                let q_name = format!("{p}.q");
                let o_name = format!("{p}.o");
                let k_name = format!("{p}.k");
                let v_name = format!("{p}.v");
                let (_, q_cols) = w.matrix_shape(&q_name).map_err(PackError::Format)?;
                let (_, o_cols) = w.matrix_shape(&o_name).map_err(PackError::Format)?;
                let mut qkv_cols = vec![q_cols];
                let has_v = !cfg.is_kv_shared(l) && w.has_tensor(&v_name);
                if !cfg.is_kv_shared(l) {
                    qkv_cols.push(w.matrix_shape(&k_name).map_err(PackError::Format)?.1);
                    if has_v {
                        qkv_cols.push(w.matrix_shape(&v_name).map_err(PackError::Format)?.1);
                    }
                }
                let qkv_had = profile.trunk_group_had_log2(eff_had, &qkv_cols);
                let o_had = profile.trunk_group_had_log2(eff_had, &[o_cols]);

                let q_q = profile.trunk_quant(l, cfg.num_hidden_layers, qk_kind, q_cols);
                let o_q = profile.trunk_quant(l, cfg.num_hidden_layers, vo_kind, o_cols);
                let b = pack_gguf_matrix_general(&w, &q_name, q_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix_general(&w, &o_name, o_q, o_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if !cfg.is_kv_shared(l) {
                    pack_gguf_f32(&w, &format!("{p}.k_norm"), &mut writer, &mut stats)?;
                    let k_cols = w.matrix_shape(&k_name).map_err(PackError::Format)?.1;
                    let k_q = profile.trunk_quant(l, cfg.num_hidden_layers, qk_kind, k_cols);
                    let b = pack_gguf_matrix_general(&w, &k_name, k_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    if has_v {
                        let v_cols = w.matrix_shape(&v_name).map_err(PackError::Format)?.1;
                        let v_q = profile.trunk_quant(l, cfg.num_hidden_layers, vo_kind, v_cols);
                        let b = pack_gguf_matrix_general(&w, &v_name, v_q, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                }

                let gate_name = format!("{p}.gate");
                let up_name = format!("{p}.up");
                let down_name = format!("{p}.down");
                let g_cols = w.matrix_shape(&gate_name).map_err(PackError::Format)?.1;
                let u_cols = w.matrix_shape(&up_name).map_err(PackError::Format)?.1;
                let d_cols = w.matrix_shape(&down_name).map_err(PackError::Format)?.1;
                let gu_had = profile.trunk_group_had_log2(eff_had, &[g_cols, u_cols]);
                let d_had = profile.trunk_group_had_log2(eff_had, &[d_cols]);
                let g_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, g_cols);
                let u_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, u_cols);
                let d_q = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, d_cols);
                let b = pack_gguf_matrix_general(&w, &gate_name, g_q, gu_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix_general(&w, &up_name, u_q, gu_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_matrix_general(&w, &down_name, d_q, d_had, use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if cfg.hidden_size_per_layer_input > 0 {
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ple_gate"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ple_proj"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.post_ple_norm"), &mut writer, &mut stats)?;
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
        }
        ModelArch::Qwen35 => {
            let cfg = w.load_qwen35_config().map_err(PackError::Format)?;
            let vision_plan = match vision {
                Some(vw) => {
                    validate_vision_compat(ModelArch::Qwen35, cfg.hidden_size, vw)?;
                    Some(plan_vision_tensors(vw)?)
                }
                None => None,
            };
            let trunk_had = opts.trunk_had_log2;
            let gptq_threads = pack_thread_count();
            let has_full = (0..cfg.num_hidden_layers).any(|l| cfg.is_full_attention(l));
            let has_linear = (0..cfg.num_hidden_layers).any(|l| !cfg.is_full_attention(l));
            let trunk_hess: Option<TrunkHessDir> = if opts.trunk_gptq {
                let dir = opts.calib_dir.as_deref().unwrap();
                let th = TrunkHessDir::open(dir).map_err(PackError::Format)?;
                th.meta
                    .validate_arch("qwen35", cfg.num_hidden_layers, cfg.hidden_size)
                    .map_err(PackError::Format)?;
                if trunk_had > 0 {
                    let blk = 1usize << trunk_had;
                    let full_o_cols = cfg.num_attention_heads * cfg.head_dim;
                    let ssm_o_cols = cfg.ssm_inner_size;
                    if !cfg.hidden_size.is_multiple_of(blk)
                        || !cfg.intermediate_size.is_multiple_of(blk)
                        || (has_full && !full_o_cols.is_multiple_of(blk))
                        || (has_linear && !ssm_o_cols.is_multiple_of(blk))
                    {
                        return Err(PackError::Format(format!(
                            "--trunk-hadamard-block {blk} incompatible with Qwen3.5 trunk dims (hidden={}, inter={}, attn_o_cols={full_o_cols}, ssm_inner_size={ssm_o_cols})",
                            cfg.hidden_size, cfg.intermediate_size
                        )));
                    }
                }
                if verbose {
                    eprintln!(
                        "Loaded Qwen3.5 trunk GPTQ Hessians from {} (format={}, tokens={}, had_block={}, damp={}, threads={})",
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
            let ssm_v_perm: Option<Vec<usize>> = if trunk_hess.is_some() && has_linear {
                qwen35_ssm_v_head_perm(cfg.ssm_num_k_heads, cfg.ssm_num_v_heads)?
            } else {
                None
            };
            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_q4(&w, "output.weight");
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                if cfg.is_full_attention(l) {
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_q.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_k.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_v.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_output.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                } else {
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_qkv.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_gate.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_gguf_trunk(&w, &format!("{p}.ssm_out.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                }
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_gate.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_up.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_down.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
            }
            if let Some((_, vision_bytes)) = &vision_plan {
                est_total = est_total.saturating_add(*vision_bytes);
            }
            tracker.set_total(est_total);
            tracker.emit("Preparing Qwen3.5 archive", 0.02)?;

            let cfg_bytes = match vision {
                Some(vw) => embed_vision_config_json(&cfg.to_json_bytes(), &vw.cfg)?,
                None => cfg.to_json_bytes(),
            };
            let mut writer = AegonWriter::create(&tmp_path, ArchId::QwenDense, &cfg_bytes, &tok_bin)
                .map_err(PackError::Io)?;
            pack_gguf_q4_rowpacked_streaming(
                &w,
                "token_embd.weight",
                use_mse_q4,
                verbose,
                &mut writer,
                &mut stats,
                tracker,
            )?;
            if !cfg.tie_word_embeddings {
                let b = if let Some(ref th) = trunk_hess
                    && th.lm_head_in_path().is_file()
                {
                    if verbose {
                        eprintln!("Packing output.weight (Q4_G32 MSE + GPTQ, unrotated)...");
                    }
                    let lm_cols = w.matrix_shape("output.weight").map_err(PackError::Format)?.1;
                    let u_lm = th
                        .load_hinv_chol(
                            &th.lm_head_in_path(),
                            lm_cols,
                            0,
                            GPTQ_DAMP_Q4_TRUNK,
                            gptq_threads,
                        )
                        .map_err(PackError::Format)?;
                    pack_ws_matrix_gptq(
                        &w,
                        "output.weight",
                        0,
                        &u_lm,
                        gptq_threads,
                        false,
                        &mut writer,
                        &mut stats,
                    )?
                } else {
                    pack_gguf_q4_soa(&w, "output.weight", use_mse_q4, &mut writer, &mut stats)?
                };
                tracker.advance(b, "Packing output.weight")?;
            }
            pack_gguf_f32(&w, "output_norm.weight", &mut writer, &mut stats)?;
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.attn_norm.weight"), &mut writer, &mut stats)?;
                pack_gguf_f32(
                    &w,
                    &format!("{p}.post_attention_norm.weight"),
                    &mut writer,
                    &mut stats,
                )?;
                if cfg.is_full_attention(l) {
                    let qn = format!("{p}.attn_q.weight");
                    let kn = format!("{p}.attn_k.weight");
                    let vn = format!("{p}.attn_v.weight");
                    let on = format!("{p}.attn_output.weight");
                    let qc = w.matrix_shape(&qn).map_err(PackError::Format)?.1;
                    let kc = w.matrix_shape(&kn).map_err(PackError::Format)?.1;
                    let vc = w.matrix_shape(&vn).map_err(PackError::Format)?.1;
                    let oc = w.matrix_shape(&on).map_err(PackError::Format)?.1;
                    if let Some(ref th) = trunk_hess {
                        let u_attn_in = th
                            .load_hinv_chol(
                                &th.attn_in_path(l),
                                qc,
                                trunk_had,
                                GPTQ_DAMP_Q4_TRUNK,
                                gptq_threads,
                            )
                            .map_err(PackError::Format)?;
                        for name in [&qn, &kn, &vn] {
                            let b = pack_ws_matrix_gptq(
                                &w,
                                name,
                                trunk_had,
                                &u_attn_in,
                                gptq_threads,
                                true,
                                &mut writer,
                                &mut stats,
                            )?;
                            tracker.advance(b, stage.clone())?;
                        }
                        let u_o_in = th
                            .load_hinv_chol(
                                &th.attn_o_in_path(l),
                                oc,
                                trunk_had,
                                GPTQ_DAMP_Q4_TRUNK,
                                gptq_threads,
                            )
                            .map_err(PackError::Format)?;
                        let b = pack_ws_matrix_gptq(
                            &w,
                            &on,
                            trunk_had,
                            &u_o_in,
                            gptq_threads,
                            true,
                            &mut writer,
                            &mut stats,
                        )?;
                        tracker.advance(b, stage.clone())?;
                    } else {
                        let qkv_had = profile.trunk_group_had_log2(eff_had, &[qc, kc, vc]);
                        let o_had = profile.trunk_group_had_log2(eff_had, &[oc]);
                        let qq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnQk, qc);
                        let kq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnQk, kc);
                        let vq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnVo, vc);
                        let oq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnVo, oc);
                        let b = pack_gguf_matrix_general(&w, &qn, qq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &kn, kq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &vn, vq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &on, oq, o_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                    pack_gguf_f32(&w, &format!("{p}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                } else {
                    let qkvn = format!("{p}.attn_qkv.weight");
                    let gn = format!("{p}.attn_gate.weight");
                    let on = format!("{p}.ssm_out.weight");
                    let qkvc = w.matrix_shape(&qkvn).map_err(PackError::Format)?.1;
                    let gc = w.matrix_shape(&gn).map_err(PackError::Format)?.1;
                    let oc = w.matrix_shape(&on).map_err(PackError::Format)?.1;
                    if let Some(ref th) = trunk_hess {
                        let u_attn_in = th
                            .load_hinv_chol(
                                &th.attn_in_path(l),
                                qkvc,
                                trunk_had,
                                GPTQ_DAMP_Q4_TRUNK,
                                gptq_threads,
                            )
                            .map_err(PackError::Format)?;
                        for name in [&qkvn, &gn] {
                            let b = pack_ws_matrix_gptq(
                                &w,
                                name,
                                trunk_had,
                                &u_attn_in,
                                gptq_threads,
                                true,
                                &mut writer,
                                &mut stats,
                            )?;
                            tracker.advance(b, stage.clone())?;
                        }
                        let u_o_in = load_hinv_chol_head_permuted(
                            th,
                            &th.attn_o_in_path(l),
                            oc,
                            cfg.ssm_v_head_dim(),
                            ssm_v_perm.as_deref(),
                            trunk_had,
                            GPTQ_DAMP_Q4_TRUNK,
                            gptq_threads,
                        )?;
                        let b = pack_ws_matrix_gptq(
                            &w,
                            &on,
                            trunk_had,
                            &u_o_in,
                            gptq_threads,
                            true,
                            &mut writer,
                            &mut stats,
                        )?;
                        tracker.advance(b, stage.clone())?;
                    } else {
                        let in_had = profile.trunk_group_had_log2(eff_had, &[qkvc, gc]);
                        let out_had = profile.trunk_group_had_log2(eff_had, &[oc]);
                        let qkvq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, qkvc);
                        let gq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, gc);
                        let oq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, oc);
                        let b = pack_gguf_matrix_general(&w, &qkvn, qkvq, in_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &gn, gq, in_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &on, oq, out_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                    pack_gguf_f32(&w, &format!("{p}.ssm_alpha.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_beta.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_conv1d.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_a"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_dt.bias"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_norm.weight"), &mut writer, &mut stats)?;
                }
                let gn = format!("{p}.ffn_gate.weight");
                let un = format!("{p}.ffn_up.weight");
                let dn = format!("{p}.ffn_down.weight");
                let gc = w.matrix_shape(&gn).map_err(PackError::Format)?.1;
                let uc = w.matrix_shape(&un).map_err(PackError::Format)?.1;
                let dc = w.matrix_shape(&dn).map_err(PackError::Format)?.1;
                if let Some(ref th) = trunk_hess {
                    let u_mlp_in = th
                        .load_hinv_chol(
                            &th.mlp_in_path(l),
                            gc,
                            trunk_had,
                            GPTQ_DAMP_Q4_TRUNK,
                            gptq_threads,
                        )
                        .map_err(PackError::Format)?;
                    for name in [&gn, &un] {
                        let b = pack_ws_matrix_gptq(
                            &w,
                            name,
                            trunk_had,
                            &u_mlp_in,
                            gptq_threads,
                            true,
                            &mut writer,
                            &mut stats,
                        )?;
                        tracker.advance(b, stage.clone())?;
                    }
                    let u_down_in = th
                        .load_hinv_chol(
                            &th.mlp_down_in_path(l),
                            dc,
                            trunk_had,
                            GPTQ_DAMP_Q4_TRUNK,
                            gptq_threads,
                        )
                        .map_err(PackError::Format)?;
                    let b = pack_ws_matrix_gptq(
                        &w,
                        &dn,
                        trunk_had,
                        &u_down_in,
                        gptq_threads,
                        true,
                        &mut writer,
                        &mut stats,
                    )?;
                    tracker.advance(b, stage.clone())?;
                } else {
                    let gu_had = profile.trunk_group_had_log2(eff_had, &[gc, uc]);
                    let d_had = profile.trunk_group_had_log2(eff_had, &[dc]);
                    let gq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, gc);
                    let uq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, uc);
                    let dq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::Mlp, dc);
                    let b = pack_gguf_matrix_general(&w, &gn, gq, gu_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &un, uq, gu_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &dn, dq, d_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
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
        }
        ModelArch::Qwen4Moe => {
            let cfg = w.load_qwen4_moe_config().map_err(PackError::Format)?;
            if let Some(vw) = vision {
                validate_vision_compat(ModelArch::Qwen4Moe, cfg.hidden_size, vw)?;
            }
            let hs = cfg.hidden_size;
            let moe_inter = cfg.moe_intermediate_size;
            let sh_inter = cfg.shared_expert_intermediate_size;
            let use_moe_g64 = opts.moe_q2_g64 && (hs % 64 == 0) && (moe_inter % 64 == 0);
            let calib_ctx: Option<(&Path, CalibMeta, CalibSplit)> = match opts.calib_dir.as_deref() {
                Some(dir) => {
                    let meta = CalibMeta::load(dir).map_err(PackError::Format)?;
                    meta.validate_qwen4_moe(cfg.num_hidden_layers, hs, cfg.num_experts)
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
                }
                None => None,
            };
            let do_calib_eval = calib_ctx.is_some() && opts.calib_report.is_some();
            let mut calib_layer_reports: Vec<LayerCalibMetrics> = Vec::new();
            let mut calib_totals = LayerCalibMetrics::default();
            let mut gptq_experts_secs = 0.0f64;
            let exp_fmt = if use_moe_g64 {
                ExpertDType::Q2G64
            } else {
                ExpertDType::Q2G32
            };
            let exp_payload_bytes = exp_fmt.record_bytes(hs, moe_inter);
            let exp_stride = if opts.align_experts_4k {
                align_up(exp_payload_bytes as u64, EXPERT_ALIGN) as usize
            } else {
                exp_payload_bytes
            };
            let exp_had = profile.trunk_group_had_log2(eff_had, &[hs, moe_inter]);
            let exp_flags = exp_had
                | if opts.align_experts_4k {
                    TENSOR_FLAG_EXPERT_ALIGN_4K
                } else {
                    0
                };
            let exp_use_mse = profile == PackProfile::Q2M || use_moe_g64;
            let gptq_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .max(1);

            let dequant_gguf_matrix_rot_into =
                |view: TensorView<'_>,
                 expected_rows: usize,
                 expected_cols: usize,
                 had_log2: u32,
                 dst: &mut [f32]|
                 -> Result<(), String> {
                    let (ggml_type, bytes, rows, cols) = match view {
                        TensorView::Gguf {
                            ggml_type,
                            bytes,
                            rows,
                            cols,
                        } => (ggml_type, bytes, rows, cols),
                        _ => return Err("expected GGUF expert matrix".into()),
                    };
                    if rows != expected_rows || cols != expected_cols {
                        return Err(format!(
                            "expert matrix shape mismatch: got [{rows}, {cols}], expected [{expected_rows}, {expected_cols}]"
                        ));
                    }
                    let row_in = ggml_type.row_bytes(cols)?;
                    for r in 0..rows {
                        let row = &mut dst[r * cols..(r + 1) * cols];
                        dequantize_gguf_row(
                            ggml_type,
                            &bytes[r * row_in..(r + 1) * row_in],
                            row,
                        )?;
                        if had_log2 > 0 {
                            fwht_inplace(row, had_log2);
                        }
                    }
                    Ok(())
                };

            let calib_ctx_ref = calib_ctx.as_ref().map(|(d, m, s)| (*d, m, s));
            let mixed_plan: Option<MixedAllocPlan> = plan_moe_mixed_alloc(
                0,
                cfg.num_hidden_layers,
                cfg.num_experts,
                hs,
                moe_inter,
                exp_had,
                opts,
                calib_ctx_ref,
                gptq_threads,
                tracker,
                |layer, eid, wg, wu, wd| {
                    let p = format!("blk.{layer}");
                    dequant_gguf_matrix_rot_into(
                        w.expert_matrix(&format!("{p}.ffn_gate_exps.weight"), eid)?,
                        moe_inter,
                        hs,
                        exp_had,
                        wg,
                    )?;
                    dequant_gguf_matrix_rot_into(
                        w.expert_matrix(&format!("{p}.ffn_up_exps.weight"), eid)?,
                        moe_inter,
                        hs,
                        exp_had,
                        wu,
                    )?;
                    dequant_gguf_matrix_rot_into(
                        w.expert_matrix(&format!("{p}.ffn_down_exps.weight"), eid)?,
                        hs,
                        moe_inter,
                        exp_had,
                        wd,
                    )?;
                    Ok(())
                },
                |layer| w.release_layer_expert_pages(layer),
            )?;

            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_q4(&w, "output.weight");
            }
            est_total += est_gguf_q4(&w, "output_hc_down.weight");
            est_total += est_gguf_q4(&w, "output_hc_up.weight");
            if !cfg.ple_layers.is_empty() {
                est_total += est_gguf_engram(&w, "per_layer_token_embd.weight", opts.engram_dtype);
            }
            let est_moe_trunk = |name: &str, l: usize, kind: TrunkKind| -> u64 {
                if profile == PackProfile::Q2M {
                    est_gguf_trunk(&w, name, profile, l, cfg.num_hidden_layers, kind)
                } else {
                    est_gguf_q4(&w, name)
                }
            };
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                est_total += est_gguf_q4(&w, &format!("{p}.hc_attn_down_inject.weight"));
                est_total += est_gguf_q4(&w, &format!("{p}.hc_attn_up.weight"));
                if cfg.is_recurrent(l) {
                    est_total += est_moe_trunk(&format!("{p}.attn_qkv_gate.weight"), l, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_moe_trunk(&format!("{p}.ssm_out.weight"), l, TrunkKind::SlidingOrDeltaNet);
                } else {
                    est_total += est_moe_trunk(&format!("{p}.attn_q.weight"), l, TrunkKind::FullAttnQk);
                    est_total += est_moe_trunk(&format!("{p}.attn_k.weight"), l, TrunkKind::FullAttnQk);
                    est_total += est_moe_trunk(&format!("{p}.attn_v.weight"), l, TrunkKind::FullAttnVo);
                    est_total += est_moe_trunk(&format!("{p}.attn_output.weight"), l, TrunkKind::FullAttnVo);
                }
                est_total += est_gguf_q4(&w, &format!("{p}.hc_ffn_down_inject.weight"));
                est_total += est_gguf_q4(&w, &format!("{p}.hc_ffn_up.weight"));
                est_total += est_moe_trunk(&format!("{p}.ffn_gate_shexp.weight"), l, TrunkKind::SharedExpert);
                est_total += est_moe_trunk(&format!("{p}.ffn_up_shexp.weight"), l, TrunkKind::SharedExpert);
                est_total += est_moe_trunk(&format!("{p}.ffn_down_shexp.weight"), l, TrunkKind::SharedExpert);
                if cfg.has_ple(l) {
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_key.weight"));
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_value.weight"));
                }
                if let Some(ref plan) = mixed_plan {
                    if opts.align_experts_4k {
                        let q2_s = align_up(
                            ExpertDType::Q2G64.record_bytes(hs, moe_inter) as u64,
                            EXPERT_ALIGN,
                        );
                        let q3_s = align_up(
                            ExpertDType::Q3G32.record_bytes(hs, moe_inter) as u64,
                            EXPERT_ALIGN,
                        );
                        est_total += (plan.layers[l].q2g64_count as u64) * q2_s
                            + (plan.layers[l].q3_count as u64) * q3_s;
                    } else {
                        est_total += plan.layers[l].expert_bytes;
                    }
                } else {
                    est_total += (cfg.num_experts as u64) * (exp_stride as u64);
                }
            }
            tracker.set_total(est_total);
            tracker.emit("Preparing Qwen4 MoE archive", 0.02)?;

            let cfg_bytes = cfg.to_json_bytes();
            let mut writer = AegonWriter::create(&tmp_path, ArchId::QwenMoE, &cfg_bytes, &tok_bin)
                .map_err(PackError::Io)?;
            pack_gguf_q4_rowpacked_streaming(
                &w,
                "token_embd.weight",
                use_mse_q4,
                verbose,
                &mut writer,
                &mut stats,
                tracker,
            )?;
            if !cfg.tie_word_embeddings {
                let b = pack_gguf_q4_soa(&w, "output.weight", use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, "Packing output.weight")?;
            }
            pack_gguf_f32(&w, "output_hc_norm.weight", &mut writer, &mut stats)?;
            let b = pack_gguf_q4_soa(&w, "output_hc_down.weight", use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, "Packing output_hc_down.weight")?;
            let b = pack_gguf_q4_soa(&w, "output_hc_up.weight", use_mse_q4, &mut writer, &mut stats)?;
            tracker.advance(b, "Packing output_hc_up.weight")?;
            if !cfg.ple_layers.is_empty() {
                match opts.engram_dtype {
                    EngramDType::Q4 => pack_gguf_q4_rowpacked_streaming(
                        &w,
                        "per_layer_token_embd.weight",
                        use_mse_q4,
                        verbose,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?,
                    EngramDType::Q8 => pack_gguf_q8_rowpacked_streaming(
                        &w,
                        "per_layer_token_embd.weight",
                        verbose,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?,
                    EngramDType::Bf16 => pack_gguf_bf16_rowpacked_streaming(
                        &w,
                        "per_layer_token_embd.weight",
                        verbose,
                        &mut writer,
                        &mut stats,
                        tracker,
                    )?,
                }
            }

            let max_exp_stride = if mixed_plan.is_some() {
                let raw = ExpertDType::Q3G32.record_bytes(hs, moe_inter);
                if opts.align_experts_4k {
                    align_up(raw as u64, EXPERT_ALIGN) as usize
                } else {
                    raw
                }
            } else {
                exp_stride
            };
            let mut chunk_buf = if calib_ctx.is_some() {
                vec![0u8; gptq_threads.min(cfg.num_experts.max(1)) * max_exp_stride]
            } else {
                vec![0u8; 8 * exp_stride]
            };

            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                let stage = format!("Packing layer {}/{}", l + 1, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.hc_attn_norm.weight"), &mut writer, &mut stats)?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_attn_down_inject.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_attn_up.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                if cfg.is_recurrent(l) {
                    if profile == PackProfile::Q2M {
                        let qkvgn = format!("{p}.attn_qkv_gate.weight");
                        let on = format!("{p}.ssm_out.weight");
                        let qc = w.matrix_shape(&qkvgn).map_err(PackError::Format)?.1;
                        let oc = w.matrix_shape(&on).map_err(PackError::Format)?.1;
                        let in_had = profile.trunk_group_had_log2(eff_had, &[qc]);
                        let out_had = profile.trunk_group_had_log2(eff_had, &[oc]);
                        let qq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, qc);
                        let oq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet, oc);
                        let b = pack_gguf_matrix_general(&w, &qkvgn, qq, in_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        pack_gguf_f32(&w, &format!("{p}.ssm_beta_alpha.weight"), &mut writer, &mut stats)?;
                        let b = pack_gguf_matrix_general(&w, &on, oq, out_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    } else {
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_qkv_gate.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        pack_gguf_f32(&w, &format!("{p}.ssm_beta_alpha.weight"), &mut writer, &mut stats)?;
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.ssm_out.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                    pack_gguf_f32(&w, &format!("{p}.ssm_conv1d.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_a"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_dt.bias"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_norm.weight"), &mut writer, &mut stats)?;
                } else {
                    if profile == PackProfile::Q2M {
                        let qn = format!("{p}.attn_q.weight");
                        let kn = format!("{p}.attn_k.weight");
                        let vn = format!("{p}.attn_v.weight");
                        let on = format!("{p}.attn_output.weight");
                        let qc = w.matrix_shape(&qn).map_err(PackError::Format)?.1;
                        let kc = w.matrix_shape(&kn).map_err(PackError::Format)?.1;
                        let vc = w.matrix_shape(&vn).map_err(PackError::Format)?.1;
                        let oc = w.matrix_shape(&on).map_err(PackError::Format)?.1;
                        let qkv_had = profile.trunk_group_had_log2(eff_had, &[qc, kc, vc]);
                        let o_had = profile.trunk_group_had_log2(eff_had, &[oc]);
                        let qq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnQk, qc);
                        let kq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnQk, kc);
                        let vq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnVo, vc);
                        let oq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::FullAttnVo, oc);
                        let b = pack_gguf_matrix_general(&w, &qn, qq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &kn, kq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &vn, vq, qkv_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &on, oq, o_had, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    } else {
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_q.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_k.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_v.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                        let b = pack_gguf_matrix_general(&w, &format!("{p}.attn_output.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                        tracker.advance(b, stage.clone())?;
                    }
                    pack_gguf_f32(&w, &format!("{p}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                }
                pack_gguf_f32(&w, &format!("{p}.hc_ffn_norm.weight"), &mut writer, &mut stats)?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_ffn_down_inject.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                let b = pack_gguf_q4_soa(&w, &format!("{p}.hc_ffn_up.weight"), use_mse_q4, &mut writer, &mut stats)?;
                tracker.advance(b, stage.clone())?;
                pack_gguf_f32(&w, &format!("{p}.ffn_gate_inp.weight"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.ffn_gate_inp_shexp.weight"), &mut writer, &mut stats)?;
                if profile == PackProfile::Q2M {
                    let sgn = format!("{p}.ffn_gate_shexp.weight");
                    let sun = format!("{p}.ffn_up_shexp.weight");
                    let sdn = format!("{p}.ffn_down_shexp.weight");
                    let sh_in_had = exp_had;
                    let sh_down_had = profile.trunk_group_had_log2(eff_had, &[sh_inter]);
                    let sgq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SharedExpert, hs);
                    let sdq = profile.trunk_quant(l, cfg.num_hidden_layers, TrunkKind::SharedExpert, sh_inter);
                    let b = pack_gguf_matrix_general(&w, &sgn, sgq, sh_in_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &sun, sgq, sh_in_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &sdn, sdq, sh_down_had, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                } else {
                    let b = pack_gguf_matrix_general(&w, &format!("{p}.ffn_gate_shexp.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &format!("{p}.ffn_up_shexp.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_matrix_general(&w, &format!("{p}.ffn_down_shexp.weight"), MatrixQuant::Q4G32, 0, use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                }
                if cfg.has_ple(l) {
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ple_key.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    let b = pack_gguf_q4_soa(&w, &format!("{p}.ple_value.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    tracker.advance(b, stage.clone())?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_key.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_query.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_conv.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_conv1d.weight"), &mut writer, &mut stats)?;
                }

                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                let layer_plan = match mixed_plan.as_ref() {
                    Some(plan) => MoeLayerPackPlan::Mixed(&plan.dtypes[l]),
                    None => MoeLayerPackPlan::Homogeneous {
                        fmt: exp_fmt,
                        use_mse: exp_use_mse,
                    },
                };
                let (lm_opt, exp_secs) = pack_moe_layer_aegon_records(
                    l,
                    cfg.num_hidden_layers,
                    cfg.num_experts,
                    hs,
                    moe_inter,
                    exp_had,
                    exp_flags,
                    opts.align_experts_4k,
                    layer_plan,
                    calib_ctx_ref,
                    do_calib_eval,
                    gptq_threads,
                    verbose,
                    &mut chunk_buf,
                    &mut writer,
                    &mut stats,
                    tracker,
                    |eid, wg, wu, wd| {
                        dequant_gguf_matrix_rot_into(
                            w.expert_matrix(&g_name, eid)?,
                            moe_inter,
                            hs,
                            exp_had,
                            wg,
                        )?;
                        dequant_gguf_matrix_rot_into(
                            w.expert_matrix(&u_name, eid)?,
                            moe_inter,
                            hs,
                            exp_had,
                            wu,
                        )?;
                        dequant_gguf_matrix_rot_into(
                            w.expert_matrix(&d_name, eid)?,
                            hs,
                            moe_inter,
                            exp_had,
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
                w.release_layer_expert_pages(l);
                if verbose && ((l + 1) % 4 == 0 || l + 1 == cfg.num_hidden_layers) {
                    eprintln!(
                        "  Packed Qwen4 MoE layer {}/{} ({:.1}s)",
                        l + 1,
                        cfg.num_hidden_layers,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            tracker.emit("Finalizing archive", 0.99)?;
            writer.finish().map_err(PackError::Io)?;
            if let Some((calib_dir, _, calib_split)) = calib_ctx {
                if do_calib_eval {
                    let moe_dtype = if mixed_plan.is_some() {
                        "MIXED(Q2_G64+Q3_G32)".to_string()
                    } else if use_moe_g64 {
                        "Q2_G64".to_string()
                    } else {
                        "Q2_G32".to_string()
                    };
                    calib_done_report = Some(CalibReport {
                        calib_dir: calib_dir.display().to_string(),
                        model: src_path.display().to_string(),
                        profile: profile.as_str().to_string(),
                        had_block: if exp_had > 0 { 1usize << exp_had } else { 0 },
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
        }
    }

    std::fs::rename(&tmp_path, out_path)
        .map_err(|e| PackError::Io(format!("rename {} -> {}: {e}", tmp_path.display(), out_path.display())))?;
    guard.disarm();
    let output_bytes = std::fs::metadata(out_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();
    tracker.finish();

    emit_calib_report(calib_done_report, calib_applied_info, elapsed_secs, opts)?;

    if verbose {
        stats.print(profile, use_mse_q4, eff_had);
        eprintln!(
            "DONE: packed {} -> {} ({:.2} GB) in {:.1}s",
            src_path.display(),
            out_path.display(),
            output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            elapsed_secs
        );
    }

    Ok(PackSummary {
        arch,
        profile,
        mse_q4: use_mse_q4,
        had_log2: eff_had,
        stats,
        output_bytes,
        elapsed_secs,
    })
}
