//! Checking a config, and working out memory, context and expert slot budgets.

use super::*;

/// Metadata-only upper estimate of Hexagon pinned `rpcmem` bytes required by a
/// Validate that `cfg` fits the fixed `g_l2_scratch` and `g_q4_*` buffers in the
/// Hexagon v75 Qwen4 MoE trunk (`run_qwen4_trunk_inplace`) and expert kernels.
pub fn validate_qwen4_moe_hexagon_config(cfg: &Qwen4MoeConfig) -> Result<(), String> {
    if cfg.num_hidden_layers == 0 {
        return Err("Hexagon Qwen4 MoE requires num_hidden_layers > 0".into());
    }
    if cfg.hidden_size == 0 || cfg.hidden_size > 2048 || cfg.hidden_size % 512 != 0 {
        return Err(format!(
            "Hexagon Qwen4 MoE requires hidden_size in 512..=2048 (multiple of 512), got {}",
            cfg.hidden_size
        ));
    }
    if cfg.hc_count == 0 || cfg.hc_count > 4 {
        return Err(format!(
            "Hexagon Qwen4 MoE requires hc_count in 1..=4, got {}",
            cfg.hc_count
        ));
    }
    if cfg.hc_hidden_size() > 8192 {
        return Err(format!(
            "Hexagon Qwen4 MoE requires hc_count*hidden_size <= 8192, got {}",
            cfg.hc_hidden_size()
        ));
    }
    if cfg.hc_lowrank == 0
        || cfg.hc_lowrank.saturating_add(cfg.hc_count) > 1024
        || cfg.hc_lowrank % 256 != 0
    {
        return Err(format!(
            "Hexagon Qwen4 MoE requires hc_lowrank > 0 (multiple of 256) with hc_lowrank+hc_count <= 1024, got hc_lowrank={} hc_count={}",
            cfg.hc_lowrank, cfg.hc_count
        ));
    }
    if cfg.num_experts == 0 || cfg.num_experts > 1024 {
        return Err(format!(
            "Hexagon Qwen4 MoE requires num_experts in 1..=1024, got {}",
            cfg.num_experts
        ));
    }
    if cfg.num_experts_per_tok == 0
        || cfg.num_experts_per_tok > 16
        || cfg.num_experts_per_tok > cfg.num_experts
    {
        return Err(format!(
            "Hexagon Qwen4 MoE requires num_experts_per_tok in 1..=min(16, num_experts={}), got {}",
            cfg.num_experts, cfg.num_experts_per_tok
        ));
    }
    if cfg.moe_intermediate_size == 0
        || cfg.moe_intermediate_size > 2048
        || cfg.moe_intermediate_size % 256 != 0
    {
        return Err(format!(
            "Hexagon Qwen4 MoE requires moe_intermediate_size in 256..=2048 (multiple of 256), got {}",
            cfg.moe_intermediate_size
        ));
    }
    if cfg.shared_expert_intermediate_size > 2048
        || cfg.shared_expert_intermediate_size % 256 != 0
    {
        return Err(format!(
            "Hexagon Qwen4 MoE trunk scratch requires shared_expert_intermediate_size <= 2048 (multiple of 256), got {}",
            cfg.shared_expert_intermediate_size
        ));
    }

    let has_full = (0..cfg.num_hidden_layers).any(|l| !cfg.is_recurrent(l));
    if has_full {
        if cfg.num_key_value_heads == 0
            || cfg.num_attention_heads < cfg.num_key_value_heads
            || cfg.num_attention_heads % cfg.num_key_value_heads != 0
        {
            return Err(format!(
                "Hexagon Qwen4 MoE requires num_attention_heads ({}) divisible by num_key_value_heads ({}) > 0",
                cfg.num_attention_heads, cfg.num_key_value_heads
            ));
        }
        if cfg.head_dim == 0 || cfg.head_dim > 512 || cfg.head_dim % 64 != 0 {
            return Err(format!(
                "Hexagon Qwen4 MoE requires head_dim in 64..=512 (multiple of 64), got {}",
                cfg.head_dim
            ));
        }
        if cfg.rotary_dim > cfg.head_dim || cfg.rotary_dim > 128 || cfg.rotary_dim % 2 != 0 {
            return Err(format!(
                "Hexagon Qwen4 MoE requires even rotary_dim <= min(head_dim, 128), got rotary_dim={} head_dim={}",
                cfg.rotary_dim, cfg.head_dim
            ));
        }
        let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
        let kv_dim = cfg.num_key_value_heads.saturating_mul(cfg.head_dim);
        if q_dim == 0 || q_dim > 4096 || q_dim % 512 != 0 {
            return Err(format!(
                "Hexagon Qwen4 MoE trunk scratch requires q_dim=n_heads*head_dim in 512..=4096 (multiple of 512), got {q_dim}"
            ));
        }
        if kv_dim == 0 || kv_dim > 2048 {
            return Err(format!(
                "Hexagon Qwen4 MoE trunk scratch requires kv_dim=n_kv*head_dim in 1..=2048, got {kv_dim}"
            ));
        }
    }

    let has_rec = (0..cfg.num_hidden_layers).any(|l| cfg.is_recurrent(l));
    if has_rec {
        if cfg.ssm_conv_kernel < 1 {
            return Err(format!(
                "Hexagon Qwen4 MoE DeltaNet requires ssm_conv_kernel >= 1, got {}",
                cfg.ssm_conv_kernel
            ));
        }
        if cfg.ssm_num_k_heads == 0
            || cfg.ssm_num_v_heads == 0
            || cfg.ssm_num_v_heads > 32
            || cfg.ssm_state_size == 0
        {
            return Err(format!(
                "Hexagon Qwen4 MoE DeltaNet requires ssm_num_k_heads>0, ssm_num_v_heads in 1..=32, ssm_state_size>0 (got k={} v={} d_k={})",
                cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_state_size
            ));
        }
        let inner = cfg.ssm_inner_size;
        if inner == 0
            || inner > 4096
            || inner % 256 != 0
            || inner % cfg.ssm_num_v_heads != 0
        {
            return Err(format!(
                "Hexagon Qwen4 MoE DeltaNet trunk scratch requires ssm_inner_size in 256..=4096 (multiple of 256 and ssm_num_v_heads={}), got {inner}",
                cfg.ssm_num_v_heads
            ));
        }
        let qk_dim = cfg.ssm_num_k_heads.saturating_mul(cfg.ssm_state_size);
        let qkv_dim = qk_dim.saturating_mul(2).saturating_add(inner);
        if qkv_dim > 8192 || qkv_dim.saturating_add(inner) > 12288 {
            return Err(format!(
                "Hexagon Qwen4 MoE DeltaNet trunk scratch requires qkv_dim <= 8192 and qkv_dim+ssm_inner_size <= 12288 (got qkv_dim={qkv_dim}, inner={inner})"
            ));
        }
    }

    Ok(())
}

pub(super) struct Qwen4MoeWeightBreakdown {
    trunk_plus_lm_bytes: u64,
    lm_head_bytes: u64,
    pub(super) max_expert_bytes: usize,
    pub(super) total_model_experts: usize,
    pub(super) slot_stride: u64,
    pub(super) floor_bytes: u64,
    min_cache_bytes: u64,
    max_model_bytes: u64,
}

fn qwen4_moe_static_weight_breakdown(
    weights: &WeightSource,
    cfg: &Qwen4MoeConfig,
) -> Result<Qwen4MoeWeightBreakdown, String> {
    let hs = cfg.hidden_size;
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let sh_inter = cfg.shared_expert_intermediate_size;
    let lm_head_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };

    let alloc_f32 = |cur: &mut u64, name: &str| -> Result<(), String> {
        let len = weights.f32_vec_bytes(name)? as u64;
        *cur = align_up(*cur, DATA_ALIGN);
        *cur += len;
        Ok(())
    };
    let alloc_q4_hc = |cur: &mut u64, name: &str| -> Result<(), String> {
        let len = weights.q4_soa_size_bytes(name)? as u64;
        *cur = align_up(*cur, DATA_ALIGN);
        *cur += len;
        Ok(())
    };

    let mut trunk_plus_lm_bytes = 0u64;
    let mut max_expert_bytes = 0usize;
    let mut start = 0usize;
    while start < cfg.num_hidden_layers {
        let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
        let mut cursor = 0u64;
        for l in start..end {
            let p = format!("blk.{l}");
            let is_full = !cfg.is_recurrent(l);
            alloc_f32(&mut cursor, &format!("{p}.hc_attn_norm.weight"))?;
            alloc_q4_hc(&mut cursor, &format!("{p}.hc_attn_down_inject.weight"))?;
            alloc_q4_hc(&mut cursor, &format!("{p}.hc_attn_up.weight"))?;
            if !is_full {
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_qkv_gate.weight"), qkv_dim + inner, hs)?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_beta_alpha.weight"))?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ssm_out.weight"), hs, inner)?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
            } else {
                alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_q.weight"), q_dim * 2, hs)?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_k.weight"), kv_dim, hs)?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_v.weight"), kv_dim, hs)?;
                alloc_dsp_mat(weights, &mut cursor, &format!("{p}.attn_output.weight"), hs, q_dim)?;
            }
            alloc_f32(&mut cursor, &format!("{p}.hc_ffn_norm.weight"))?;
            alloc_q4_hc(&mut cursor, &format!("{p}.hc_ffn_down_inject.weight"))?;
            alloc_q4_hc(&mut cursor, &format!("{p}.hc_ffn_up.weight"))?;
            alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp.weight"))?;
            alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp_shexp.weight"))?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_gate_shexp.weight"), sh_inter, hs)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_up_shexp.weight"), sh_inter, hs)?;
            alloc_dsp_mat(weights, &mut cursor, &format!("{p}.ffn_down_shexp.weight"), hs, sh_inter)?;

            if weights.has_aegon_experts(l) {
                let dtypes = weights.layer_expert_dtypes(l)?;
                for dt in dtypes {
                    max_expert_bytes = max_expert_bytes.max(dt.record_bytes(hs, cfg.moe_intermediate_size));
                }
            } else {
                let gb = match weights.expert_matrix(&format!("{p}.ffn_gate_exps.weight"), 0)? {
                    TensorView::Gguf { bytes, .. } => bytes.len(),
                    _ => 0,
                };
                let ub = match weights.expert_matrix(&format!("{p}.ffn_up_exps.weight"), 0)? {
                    TensorView::Gguf { bytes, .. } => bytes.len(),
                    _ => 0,
                };
                let db = match weights.expert_matrix(&format!("{p}.ffn_down_exps.weight"), 0)? {
                    TensorView::Gguf { bytes, .. } => bytes.len(),
                    _ => 0,
                };
                max_expert_bytes = max_expert_bytes.max(gb + ub + db);
            }
        }
        trunk_plus_lm_bytes = trunk_plus_lm_bytes.saturating_add(align_up(cursor, 4096));
        start = end;
    }
    max_expert_bytes = max_expert_bytes
        .max(weights.max_expert_bytes())
        .max(weights.max_expert_padded_bytes());

    let lm_head_dsp_ok = weights.hadamard_log2(lm_head_name) == 0
        && !weights.is_q2_g32(lm_head_name)
        && !weights.is_q2_g64(lm_head_name);
    let lm_head_bytes = if lm_head_dsp_ok {
        weights
            .q4_soa_size_bytes(lm_head_name)
            .map(|sz| align_up(sz as u64, 4096))
            .unwrap_or(0)
    } else {
        0
    };
    trunk_plus_lm_bytes = trunk_plus_lm_bytes.saturating_add(lm_head_bytes);

    let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
    let (slot_stride, floor_bytes, min_cache_bytes, max_model_bytes) = if max_expert_bytes > 0 {
        let stride = align_up((max_expert_bytes + 128) as u64, 4096);
        let floor_slots = (cfg.num_experts_per_tok * 2)
            .max(64)
            .min(total_model_experts.max(1));
        let floor_b = (floor_slots as u64).saturating_mul(stride);
        let max_b = (total_model_experts as u64).saturating_mul(stride);
        let min_b = MOE_MIN_EXPERT_CACHE_BYTES.max(floor_b).min(max_b);
        (stride, floor_b, min_b, max_b)
    } else {
        (0, 0, 0, 0)
    };

    Ok(Qwen4MoeWeightBreakdown {
        trunk_plus_lm_bytes,
        lm_head_bytes,
        max_expert_bytes,
        total_model_experts,
        slot_stride,
        floor_bytes,
        min_cache_bytes,
        max_model_bytes,
    })
}

/// Largest Qwen4 MoE context (multiple of 256) whose mapped DSP memory fits inside
/// [`HEXAGON_MAX_MAPPED_RPCMEM_BYTES`] together with weights, DeltaNet verify snapshots,
/// `StepLinkMem`, minimum expert cache ([`MOE_MIN_EXPERT_CACHE_BYTES`]), `drafter_reserve_bytes`,
/// and the commit `737e722` dynamic VA reserve. Metadata-only (zero weight reads or allocations).
pub fn max_hexagon_ctx(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
) -> Result<usize, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    let spec_on = hex_speculative_enabled();
    let va_reserve = compute_dsp_dynamic_va_reserve(&cfg, spec_on) as u64;
    let step_link_bytes = align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096);
    let fixed_bytes = wb
        .trunk_plus_lm_bytes
        .saturating_add(step_link_bytes)
        .saturating_add(wb.min_cache_bytes)
        .saturating_add(va_reserve)
        .saturating_add(drafter_reserve_bytes);
    let ceiling = max_ctx_ceiling(weights, fmt);
    Ok(binary_search_max_ctx(ceiling, |ctx| {
        let state_snap = build_state_and_snap_layout(&cfg, ctx, fmt);
        let snap_bytes = if spec_on && state_snap.snap_step_stride > 0 {
            align_up((3 * state_snap.snap_step_stride) as u64, 4096)
        } else {
            0
        };
        fixed_bytes
            .saturating_add(state_snap.state_total_bytes as u64)
            .saturating_add(snap_bytes)
            <= HEXAGON_MAX_MAPPED_RPCMEM_BYTES
    }))
}

/// Largest Qwen4 MoE context (multiple of 256, `<= max_hexagon_ctx(weights, fmt, 0)`) for which
/// DSP `lm_head` mapping is attempted. Qwen4 MoE always maps eligible DSP `lm_head` across all
/// fitting contexts, so this equals [`max_hexagon_ctx`] when `lm_head` is DSP-eligible.
pub fn dsp_lm_head_max_ctx(weights: &WeightSource, fmt: KvFormat) -> Result<usize, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    if wb.lm_head_bytes == 0 {
        return Ok(0);
    }
    max_hexagon_ctx(weights, fmt, 0)
}

/// Metadata-only estimate of `(cache_slots, total_model_experts, slot_stride)` for Qwen4 MoE at
/// `(max_ctx, fmt)` inside [`HEXAGON_MAX_MAPPED_RPCMEM_BYTES`], subtracting only the KV cost of
/// `max_ctx` plus the commit `737e722` dynamic VA reserve.
pub fn estimate_qwen4_moe_expert_slots(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<(usize, usize, usize), String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    if wb.slot_stride == 0 {
        return Ok((0, wb.total_model_experts, 0));
    }
    let spec_on = hex_speculative_enabled();
    let state_snap = build_state_and_snap_layout(&cfg, max_ctx, fmt);
    let snap_bytes = if spec_on && state_snap.snap_step_stride > 0 {
        align_up((3 * state_snap.snap_step_stride) as u64, 4096)
    } else {
        0
    };
    let step_link_bytes = align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096);
    let va_reserve = compute_dsp_dynamic_va_reserve(&cfg, spec_on) as u64;
    let used = wb
        .trunk_plus_lm_bytes
        .saturating_add(state_snap.state_total_bytes as u64)
        .saturating_add(snap_bytes)
        .saturating_add(step_link_bytes)
        .saturating_add(va_reserve);
    let free_va = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
        .saturating_sub(used)
        .min(wb.max_model_bytes);
    let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
        free_va as usize,
        wb.slot_stride as usize,
        wb.total_model_experts,
    );
    let slots = full_slabs.saturating_mul(per_slab).saturating_add(rem_slots);
    Ok((slots, wb.total_model_experts, wb.slot_stride as usize))
}

/// Metadata-only upper estimate of Hexagon pinned `rpcmem` bytes required by a
/// [`Qwen4MoeHexagonModel`] plus its active [`Qwen4MoeHexagonSession`] for an explicit [`KvFormat`].
pub fn planned_qwen4_moe_hexagon_bytes_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<u64, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    let spec_on = hex_speculative_enabled();
    let state_snap = build_state_and_snap_layout(&cfg, max_ctx, fmt);
    let mut static_total = wb
        .trunk_plus_lm_bytes
        .saturating_add(state_snap.state_total_bytes as u64);
    if spec_on && state_snap.snap_step_stride > 0 {
        static_total = static_total
            .saturating_add(align_up((3 * state_snap.snap_step_stride) as u64, 4096));
    }
    static_total = static_total.saturating_add(align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096));
    let va_reserve = compute_dsp_dynamic_va_reserve(&cfg, spec_on) as u64;

    // Expert cache planned size: bounded by 32-bit CDSP VA window (minus dynamic VA reserve),
    // explicit env budget, and available system RAM (avail - margin - static), floored at minimum slots.
    let cache_bytes = if wb.max_expert_bytes > 0 {
        let va_rem = HEXAGON_MAX_MAPPED_RPCMEM_BYTES
            .saturating_sub(static_total.saturating_add(va_reserve));
        let mem_avail = aegon_core::mem_guard::read_mem_available_bytes();
        let margin = aegon_core::mem_guard::mem_margin_bytes();
        let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
        let desired = if let Some(req) = explicit {
            req.max(wb.slot_stride).min(va_rem).min(wb.max_model_bytes)
        } else {
            let sys_mem = mem_avail.map(|avail| {
                let total = read_system_memory()
                    .map(|(t, _)| t.max(avail))
                    .unwrap_or(avail);
                (total, avail)
            });
            let auto = cache_budget_bytes_with(wb.slot_stride as usize, None, None, sys_mem) as u64;
            auto.max(wb.slot_stride).min(va_rem).min(wb.max_model_bytes)
        };
        let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
            desired,
            explicit,
            static_total,
            wb.floor_bytes,
            mem_avail,
            margin,
        );
        let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
            clamped.budget_bytes as usize,
            wb.slot_stride as usize,
            wb.total_model_experts,
        );
        let planned_slots = full_slabs
            .saturating_mul(per_slab)
            .saturating_add(rem_slots)
            .max(1);
        (planned_slots as u64).saturating_mul(wb.slot_stride)
    } else {
        0
    };

    Ok(static_total.saturating_add(cache_bytes))
}

/// [`Qwen4MoeHexagonModel`] plus its active [`Qwen4MoeHexagonSession`] (40-layer trunk slabs,
/// optional `lm_head`, KV/DeltaNet state, verify snapshots, `StepLinkMem`, and expert cache).
/// Performs zero FastRPC or `rpcmem` allocations.
pub fn planned_qwen4_moe_hexagon_bytes(
    weights: &WeightSource,
    max_ctx: usize,
) -> Result<u64, String> {
    let fmt = hex_kv_format_from_env()?;
    planned_qwen4_moe_hexagon_bytes_with_format(weights, max_ctx, fmt)
}
