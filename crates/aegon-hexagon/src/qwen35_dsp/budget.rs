use super::*;

struct Qwen35WeightBreakdown {
    pub(super) total_slab_bytes: u64,
    pub(super) lm_head_size: usize,
    pub(super) meta_size: usize,
    pub(super) has_moe: bool,
    pub(super) total_model_experts: usize,
    pub(super) slot_stride: u64,
    pub(super) min_cache_bytes: u64,
    pub(super) max_model_bytes: u64,
    pub(super) moe_expert_names: Vec<ExpertNames>,
    pub(super) moe_max_expert_bytes: usize,
}

fn qwen35_static_weight_breakdown(
    weights: &WeightSource,
    cfg: &Qwen35Config,
) -> Result<Qwen35WeightBreakdown, String> {
    let lm_head_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };

    let qkv_dim = cfg.ssm_qkv_dim();
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let q_rows = cfg.attn_q_rows();
    let hs = cfg.hidden_size;
    let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
    let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);

    let dense_layer_end = cfg
        .moe
        .as_ref()
        .map(|m| m.first_moe_layer.min(cfg.num_hidden_layers))
        .unwrap_or(cfg.num_hidden_layers);
    let has_moe = cfg
        .moe
        .as_ref()
        .is_some_and(|m| m.first_moe_layer < cfg.num_hidden_layers);

    let mut total_slab_bytes = 0u64;
    let mut num_dense_slabs = 0usize;
    let alloc_f32 = |cur: &mut u64, name: &str| -> Result<(), String> {
        let len = weights.f32_vec_bytes(name)? as u64;
        *cur = align_up(*cur, DATA_ALIGN);
        *cur += len;
        Ok(())
    };

    let mut start = 0usize;
    while start < dense_layer_end {
        let end = (start + LAYERS_PER_SLAB).min(dense_layer_end);
        let mut cursor = 0u64;
        for l in start..end {
            let p = format!("blk.{l}");
            let kind = cfg.layer_kind(l);
            alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?;
            alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?;
            if sandwich_norm {
                alloc_f32(&mut cursor, &format!("{p}.post_op_norm.weight"))?;
                alloc_f32(&mut cursor, &format!("{p}.post_ffn_norm.weight"))?;
            }
            match kind {
                DenseLayerKind::DeltaNet => {
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_qkv.weight"), qkv_dim, hs)?;
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_gate.weight"), cfg.ssm_inner_size, hs)?;
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.ssm_out.weight"), hs, cfg.ssm_inner_size)?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_alpha.weight"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_beta.weight"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                    alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
                }
                DenseLayerKind::ShortConv => {
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.shortconv.in_proj.weight"), 3 * hs, hs)?;
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.shortconv.out_proj.weight"), hs, hs)?;
                    alloc_f32(&mut cursor, &format!("{p}.shortconv.conv.weight"))?;
                }
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    if cfg.qk_norm {
                        alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                        alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                    }
                    if head_gate_enabled {
                        alloc_f32(&mut cursor, &format!("{p}.attn_head_gate.weight"))?;
                    }
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_q.weight"), q_rows, hs)?;
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_k.weight"), kv_dim, hs)?;
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_v.weight"), kv_dim, hs)?;
                    crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_output.weight"), hs, q_dim)?;
                }
            }
            crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.ffn_gate.weight"), cfg.intermediate_size, hs)?;
            crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.ffn_up.weight"), cfg.intermediate_size, hs)?;
            crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.ffn_down.weight"), hs, cfg.intermediate_size)?;
        }
        total_slab_bytes = total_slab_bytes.saturating_add(align_up(cursor, 4096));
        num_dense_slabs += 1;
        start = end;
    }

    let mut moe_max_expert_bytes = 0usize;
    let mut moe_expert_names = Vec::new();
    if has_moe {
        let moe = cfg.moe.as_ref().unwrap();
        let sh_inter = moe.shared_intermediate;
        let mut mstart = dense_layer_end;
        while mstart < cfg.num_hidden_layers {
            let mend = (mstart + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let mut cursor = 0u64;
            for l in mstart..mend {
                let p = format!("blk.{l}");
                let is_sc = cfg.layer_kind(l) == DenseLayerKind::ShortConv;
                alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?;
                alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?;
                if is_sc {
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.shortconv.in_proj.weight"), 3 * hs, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.shortconv.out_proj.weight"), hs, hs)?;
                    alloc_f32(&mut cursor, &format!("{p}.shortconv.conv.weight"))?;
                } else {
                    if cfg.qk_norm {
                        alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                        alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                    }
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_q.weight"), q_rows, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_k.weight"), kv_dim, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_v.weight"), kv_dim, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_output.weight"), hs, q_dim)?;
                }
                alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp.weight"))?;
                let bias_name = format!("{p}.exp_probs_b.bias");
                if weights.has_tensor(&bias_name) {
                    alloc_f32(&mut cursor, &bias_name)?;
                }
                if sh_inter > 0 {
                    let shg_name = format!("{p}.ffn_gate_inp_shexp.weight");
                    if weights.has_tensor(&shg_name) {
                        alloc_f32(&mut cursor, &shg_name)?;
                    }
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_gate_shexp.weight"), sh_inter, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_up_shexp.weight"), sh_inter, hs)?;
                    alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_down_shexp.weight"), hs, sh_inter)?;
                }
                let en = inspect_qwen35_moe_layer_experts(weights, cfg, moe, l)?;
                moe_max_expert_bytes = moe_max_expert_bytes.max(en.max_payload_bytes());
                moe_expert_names.push(en);
            }
            total_slab_bytes = total_slab_bytes.saturating_add(align_up(cursor, 4096));
            mstart = mend;
        }
        let all_fitq = !moe_expert_names.is_empty() && moe_expert_names.iter().all(|en| en.is_fitq);
        if moe_expert_names.iter().all(|en| en.is_aegon() || en.is_fitq) {
            moe_max_expert_bytes = moe_max_expert_bytes.max(weights.max_expert_bytes());
            if !all_fitq {
                moe_max_expert_bytes = moe_max_expert_bytes.max(weights.max_expert_padded_bytes());
            }
        }
    }

    let lm_head_size = if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
        && weights.hadamard_log2(lm_head_name) == 0
        && !weights.is_q2_g32(lm_head_name)
        && !weights.is_q2_g64(lm_head_name)
    {
        let lm_is_q3 = hs >= 512 && hs.is_multiple_of(512) && weights.is_q3_g32(lm_head_name);
        let sz_res = if lm_is_q3 {
            weights.q3_soa_size_bytes(lm_head_name)
        } else {
            weights.q4_soa_size_bytes(lm_head_name)
        };
        sz_res.map(|sz| align_up(sz as u64, 4096) as usize).unwrap_or(0)
    } else {
        0
    };

    let meta_size = if !has_moe && num_dense_slabs > 0 {
        let descs_bytes = num_dense_slabs * std::mem::size_of::<Qwen35SlabDesc>();
        let fn_off = align_up(descs_bytes as u64, 128) as usize;
        let fn_bytes = hs * std::mem::size_of::<f32>();
        align_up((fn_off + fn_bytes) as u64, 4096) as usize
    } else {
        0
    };

    let (total_model_experts, slot_stride, min_cache_bytes, max_model_bytes) = if has_moe {
        let moe = cfg.moe.as_ref().unwrap();
        qwen35_moe_min_cache_bytes(cfg, moe, moe_max_expert_bytes)
    } else {
        (0, 0, 0, 0)
    };

    Ok(Qwen35WeightBreakdown {
        total_slab_bytes,
        lm_head_size,
        meta_size,
        has_moe,
        total_model_experts,
        slot_stride,
        min_cache_bytes,
        max_model_bytes,
        moe_expert_names,
        moe_max_expert_bytes,
    })
}

pub(crate) fn qwen35_moe_min_cache_bytes(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    max_expert_bytes: usize,
) -> (usize, u64, u64, u64) {
    let n_moe_layers = cfg.num_hidden_layers.saturating_sub(moe.first_moe_layer);
    let total_exps = n_moe_layers.saturating_mul(moe.num_experts);
    let stride = align_up((max_expert_bytes + 128) as u64, 4096);
    let floor_slots = (moe.top_k * 2).max(32).min(total_exps.max(1));
    let floor_b = (floor_slots as u64).saturating_mul(stride);
    let max_b = (total_exps as u64).saturating_mul(stride);
    let min_b = MOE_MIN_EXPERT_CACHE_BYTES.max(floor_b).min(max_b);
    (total_exps, stride, min_b, max_b)
}

pub(crate) fn qwen35_moe_should_use_dsp_lm_head(
    static_without_lm: u64,
    lm_head_bytes: u64,
    min_cache_bytes: u64,
    va_reserve: u64,
    window_bytes: u64,
) -> bool {
    if lm_head_bytes == 0 {
        return false;
    }
    static_without_lm
        .saturating_add(lm_head_bytes)
        .saturating_add(min_cache_bytes)
        .saturating_add(va_reserve)
        <= window_bytes
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen35_moe_should_map_optional_dsp_lm_head(
    static_without_lm: u64,
    lm_head_bytes: u64,
    min_cache_bytes: u64,
    va_reserve: u64,
    window_bytes: u64,
    mem_available_bytes: Option<u64>,
    margin_bytes: u64,
) -> bool {
    if !qwen35_moe_should_use_dsp_lm_head(
        static_without_lm,
        lm_head_bytes,
        min_cache_bytes,
        va_reserve,
        window_bytes,
    ) {
        return false;
    }
    match mem_available_bytes {
        None => true,
        Some(avail) => {
            static_without_lm
                .saturating_add(lm_head_bytes)
                .saturating_add(min_cache_bytes)
                <= avail.saturating_sub(margin_bytes)
        }
    }
}

pub fn max_hexagon_ctx_for_arch(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
    dsp_arch: Option<u32>,
) -> Result<usize, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    validate_qwen35_hexagon_config(&cfg)?;
    validate_qwen35_hexagon_norm_quant_tails(&cfg, weights)?;
    let wb = qwen35_static_weight_breakdown(weights, &cfg)?;
    let max_b = max_verify_batch_for_config(&cfg);
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        max_b,
        Q4_PREFILL_MAX_B,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let step_link_bytes = if wb.has_moe {
        align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096)
    } else {
        0
    };
    let fixed_bytes = wb
        .total_slab_bytes
        .saturating_add(wb.meta_size as u64)
        .saturating_add(step_link_bytes)
        .saturating_add(wb.min_cache_bytes)
        .saturating_add(va_reserve)
        .saturating_add(drafter_reserve_bytes);
    let window_bytes = hexagon_window_bytes_for_arch(wb.has_moe, dsp_arch);
    let ceiling = max_ctx_ceiling(weights, fmt);
    Ok(binary_search_max_ctx(ceiling, |ctx| {
        let st = Qwen35HexStateLayout::from_config_with_format(&cfg, ctx, fmt);
        let (_, _, snap_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, ctx, fmt);
        fixed_bytes
            .saturating_add(st.total_bytes as u64)
            .saturating_add(snap_bytes)
            <= window_bytes
    }))
}

pub fn max_hexagon_ctx(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
) -> Result<usize, String> {
    max_hexagon_ctx_for_arch(weights, fmt, drafter_reserve_bytes, None)
}

pub fn dsp_lm_head_max_ctx_for_arch(
    weights: &WeightSource,
    fmt: KvFormat,
    dsp_arch: Option<u32>,
) -> Result<usize, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    validate_qwen35_hexagon_config(&cfg)?;
    validate_qwen35_hexagon_norm_quant_tails(&cfg, weights)?;
    let wb = qwen35_static_weight_breakdown(weights, &cfg)?;
    let max_fit = max_hexagon_ctx_for_arch(weights, fmt, 0, dsp_arch)?;
    if max_fit == 0 || wb.lm_head_size == 0 {
        return Ok(0);
    }
    let max_b = max_verify_batch_for_config(&cfg);
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        max_b,
        Q4_PREFILL_MAX_B,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let window_bytes = hexagon_window_bytes_for_arch(wb.has_moe, dsp_arch);
    if wb.has_moe {
        return Ok(binary_search_max_ctx(max_fit, |ctx| {
            let st = Qwen35HexStateLayout::from_config_with_format(&cfg, ctx, fmt);
            let (_, _, snap_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, ctx, fmt);
            let base = qwen35_static_mapped_bytes(
                wb.total_slab_bytes,
                0,
                wb.meta_size,
                st.total_bytes,
                snap_bytes,
                true,
            );
            qwen35_moe_should_use_dsp_lm_head(
                base,
                wb.lm_head_size as u64,
                wb.min_cache_bytes,
                va_reserve,
                window_bytes,
            )
        }));
    }
    let legacy_st = Qwen35HexStateLayout::from_config_with_format(
        &cfg,
        crate::HEXAGON_LEGACY_DEFAULT_CTX,
        KvFormat::F16,
    );
    let (_, _, legacy_snap) = qwen35_snap_budget_bytes_with_format(
        &cfg,
        crate::HEXAGON_LEGACY_DEFAULT_CTX,
        KvFormat::F16,
    );
    let legacy_state_kv = (legacy_st.total_bytes as u64).saturating_add(legacy_snap);
    Ok(binary_search_max_ctx(max_fit, |ctx| {
        let st = Qwen35HexStateLayout::from_config_with_format(&cfg, ctx, fmt);
        let (_, _, snap_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, ctx, fmt);
        let state_kv = (st.total_bytes as u64).saturating_add(snap_bytes);
        let mandatory = qwen35_static_mapped_bytes(
            wb.total_slab_bytes,
            0,
            wb.meta_size,
            st.total_bytes,
            snap_bytes,
            false,
        );
        crate::should_try_dsp_lm_head_with_window(
            mandatory,
            wb.lm_head_size as u64,
            va_reserve,
            state_kv,
            legacy_state_kv,
            window_bytes,
        )
    }))
}

pub fn dsp_lm_head_max_ctx(weights: &WeightSource, fmt: KvFormat) -> Result<usize, String> {
    dsp_lm_head_max_ctx_for_arch(weights, fmt, None)
}

pub fn estimate_qwen35_moe_expert_slots(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<Option<(usize, usize, usize)>, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    validate_qwen35_hexagon_config(&cfg)?;
    validate_qwen35_hexagon_norm_quant_tails(&cfg, weights)?;
    let wb = qwen35_static_weight_breakdown(weights, &cfg)?;
    if !wb.has_moe {
        return Ok(None);
    }
    let st = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, fmt);
    let (_, _, snap_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, max_ctx, fmt);
    let static_mapped = qwen35_static_mapped_bytes(
        wb.total_slab_bytes,
        wb.lm_head_size,
        wb.meta_size,
        st.total_bytes,
        snap_bytes,
        true,
    );
    const RUNTIME_VA_HEADROOM: u64 = 16 * 1024 * 1024;
    let free_va = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
        .saturating_sub(static_mapped.saturating_add(RUNTIME_VA_HEADROOM));
    let budget = free_va.min(wb.max_model_bytes);
    let (full_slabs, per_slab, rem_slots) = crate::qwen4_moe_dsp::plan_expert_cache_slabs_for_va(
        budget as usize,
        wb.slot_stride as usize,
        wb.total_model_experts,
    );
    let slots = full_slabs.saturating_mul(per_slab).saturating_add(rem_slots);
    Ok(Some((slots, wb.total_model_experts, wb.slot_stride as usize)))
}

pub(crate) fn planned_qwen35_hexagon_budget_report_for_arch_with_mem(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
    dsp_arch: Option<u32>,
    mem_avail: Option<u64>,
    mem_margin: u64,
) -> Result<Qwen35HexagonBudgetReport, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    validate_qwen35_hexagon_config(&cfg)?;
    validate_qwen35_hexagon_norm_quant_tails(&cfg, weights)?;
    let wb = qwen35_static_weight_breakdown(weights, &cfg)?;

    let state_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, fmt);
    let (max_b, _, snap_total_bytes) = qwen35_snap_budget_bytes_with_format(&cfg, max_ctx, fmt);
    let state_total_bytes = state_layout.total_bytes;

    let window_bytes = hexagon_window_bytes_for_arch(wb.has_moe, dsp_arch);
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        max_b,
        Q4_PREFILL_MAX_B,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let base = qwen35_static_mapped_bytes(
        wb.total_slab_bytes,
        0,
        wb.meta_size,
        state_total_bytes,
        snap_total_bytes,
        wb.has_moe,
    );
    let lm_head_effective = if wb.has_moe {
        if qwen35_moe_should_map_optional_dsp_lm_head(
            base,
            wb.lm_head_size as u64,
            wb.min_cache_bytes,
            va_reserve,
            window_bytes,
            mem_avail,
            mem_margin,
        ) {
            wb.lm_head_size
        } else {
            0
        }
    } else {
        let legacy_st = Qwen35HexStateLayout::from_config_with_format(
            &cfg,
            crate::HEXAGON_LEGACY_DEFAULT_CTX,
            KvFormat::F16,
        );
        let (_, _, legacy_snap) = qwen35_snap_budget_bytes_with_format(
            &cfg,
            crate::HEXAGON_LEGACY_DEFAULT_CTX,
            KvFormat::F16,
        );
        let state_kv = (state_total_bytes as u64).saturating_add(snap_total_bytes);
        let legacy_state_kv = (legacy_st.total_bytes as u64).saturating_add(legacy_snap);
        if crate::should_map_optional_dsp_lm_head(
            base,
            wb.lm_head_size as u64,
            va_reserve,
            state_kv,
            legacy_state_kv,
            window_bytes,
            mem_avail,
            mem_margin,
        ) {
            wb.lm_head_size
        } else {
            0
        }
    };

    let static_mapped = qwen35_static_mapped_bytes(
        wb.total_slab_bytes,
        lm_head_effective,
        wb.meta_size,
        state_total_bytes,
        snap_total_bytes,
        wb.has_moe,
    );

    if wb.has_moe {
        let moe = cfg.moe.as_ref().unwrap();
        let mut env = Qwen35BudgetEnv::from_live(None);
        env.mem_avail = mem_avail;
        env.margin_bytes = mem_margin;
        let plan = plan_qwen35_moe_cache_with_window(
            &cfg,
            moe,
            &wb.moe_expert_names,
            wb.moe_max_expert_bytes,
            static_mapped,
            static_mapped,
            env,
            window_bytes,
        );
        Ok(budget_report_from_plan(static_mapped, Some(&plan)))
    } else {
        Ok(budget_report_from_plan(static_mapped, None))
    }
}

pub fn planned_qwen35_hexagon_budget_report_for_arch(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
    dsp_arch: Option<u32>,
) -> Result<Qwen35HexagonBudgetReport, String> {
    planned_qwen35_hexagon_budget_report_for_arch_with_mem(
        weights,
        max_ctx,
        fmt,
        dsp_arch,
        aegon_core::mem_guard::read_mem_available_bytes(),
        aegon_core::mem_guard::mem_margin_bytes(),
    )
}

pub fn planned_qwen35_hexagon_budget_report_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<Qwen35HexagonBudgetReport, String> {
    planned_qwen35_hexagon_budget_report_for_arch(weights, max_ctx, fmt, None)
}

pub fn planned_qwen35_hexagon_budget_report(
    weights: &WeightSource,
    max_ctx: usize,
) -> Result<Qwen35HexagonBudgetReport, String> {
    let fmt = hex_kv_format_from_env()?;
    planned_qwen35_hexagon_budget_report_with_format(weights, max_ctx, fmt)
}

pub fn planned_qwen35_hexagon_bytes_for_arch(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
    dsp_arch: Option<u32>,
) -> Result<u64, String> {
    planned_qwen35_hexagon_budget_report_for_arch(weights, max_ctx, fmt, dsp_arch)
        .map(|r| r.total_planned_bytes)
}

pub fn planned_qwen35_hexagon_bytes_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<u64, String> {
    planned_qwen35_hexagon_bytes_for_arch(weights, max_ctx, fmt, None)
}

pub fn planned_qwen35_hexagon_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    let fmt = hex_kv_format_from_env()?;
    planned_qwen35_hexagon_bytes_with_format(weights, max_ctx, fmt)
}

