use super::*;

pub fn validate_qwen4_moe_hexagon_config(cfg: &Qwen4MoeConfig) -> Result<(), String> {
    if cfg.num_hidden_layers == 0 {
        return Err("Hexagon Qwen4 MoE requires num_hidden_layers > 0".into());
    }
    if cfg.hidden_size == 0 || cfg.hidden_size > 2048 || !cfg.hidden_size.is_multiple_of(512) {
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
        || !cfg.hc_lowrank.is_multiple_of(256)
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
        || !cfg.moe_intermediate_size.is_multiple_of(256)
    {
        return Err(format!(
            "Hexagon Qwen4 MoE requires moe_intermediate_size in 256..=2048 (multiple of 256), got {}",
            cfg.moe_intermediate_size
        ));
    }
    if cfg.shared_expert_intermediate_size > 2048
        || !cfg.shared_expert_intermediate_size.is_multiple_of(256)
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
            || !cfg.num_attention_heads.is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(format!(
                "Hexagon Qwen4 MoE requires num_attention_heads ({}) divisible by num_key_value_heads ({}) > 0",
                cfg.num_attention_heads, cfg.num_key_value_heads
            ));
        }
        if cfg.head_dim == 0 || cfg.head_dim > 512 || !cfg.head_dim.is_multiple_of(64) {
            return Err(format!(
                "Hexagon Qwen4 MoE requires head_dim in 64..=512 (multiple of 64), got {}",
                cfg.head_dim
            ));
        }
        if cfg.rotary_dim > cfg.head_dim || cfg.rotary_dim > 128 || !cfg.rotary_dim.is_multiple_of(2) {
            return Err(format!(
                "Hexagon Qwen4 MoE requires even rotary_dim <= min(head_dim, 128), got rotary_dim={} head_dim={}",
                cfg.rotary_dim, cfg.head_dim
            ));
        }
        let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
        let kv_dim = cfg.num_key_value_heads.saturating_mul(cfg.head_dim);
        if q_dim == 0 || q_dim > 4096 || !q_dim.is_multiple_of(512) {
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
            || !inner.is_multiple_of(256)
            || !inner.is_multiple_of(cfg.ssm_num_v_heads)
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
    pub(super) trunk_plus_lm_bytes: u64,
    lm_head_bytes: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) output_hc_bytes: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) ple_dsp_bytes: u64,
    pub(super) max_expert_bytes: usize,
    pub(super) total_model_experts: usize,
    pub(super) slot_stride: u64,
    pub(super) floor_bytes: u64,
    min_cache_bytes: u64,
    max_model_bytes: u64,
}

pub(super) fn qwen4_moe_static_weight_breakdown(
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
    let mut all_fitq_strides: Vec<u64> = Vec::new();
    let mut all_layers_fitq = cfg.num_hidden_layers > 0;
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

            if weights.has_fitq_experts(l) {
                let n_exp = weights.fitq_expert_count(l)?;
                for eid in 0..n_exp {
                    let loc = weights.fitq_expert_location(l, eid)?;
                    max_expert_bytes = max_expert_bytes.max(loc.payload_len);
                    all_fitq_strides.push(align_up((loc.payload_len + 128) as u64, 4096));
                }
            } else if weights.has_aegon_experts(l) {
                all_layers_fitq = false;
                let dtypes = weights.layer_expert_dtypes(l)?;
                for dt in dtypes {
                    max_expert_bytes = max_expert_bytes.max(dt.record_bytes(hs, cfg.moe_intermediate_size));
                }
            } else {
                all_layers_fitq = false;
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
    max_expert_bytes = max_expert_bytes.max(weights.max_expert_bytes());
    if !all_layers_fitq {
        max_expert_bytes = max_expert_bytes.max(weights.max_expert_padded_bytes());
    }

    let lm_had = validate_host_had_log2(lm_head_name, weights.hadamard_log2(lm_head_name), hs)?;
    let lm_had_ok = lm_had == 0 || hs.is_multiple_of(32);
    let lm_head_dsp_ok = lm_had_ok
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

    let ohc_down_name = "output_hc_down.weight";
    let ohc_up_name = "output_hc_up.weight";
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let ohc_down_had = validate_host_had_log2(ohc_down_name, weights.hadamard_log2(ohc_down_name), hc_hs)?;
    let ohc_up_had = validate_host_had_log2(ohc_up_name, weights.hadamard_log2(ohc_up_name), lr)?;
    let ohc_dsp_ok = cfg.hidden_size.is_multiple_of(256)
        && cfg.hc_lowrank.is_multiple_of(256)
        && cfg.hc_count <= 4
        && hc_hs <= 8192
        && (ohc_down_had == 0 || hc_hs.is_multiple_of(32))
        && (ohc_up_had == 0 || lr.is_multiple_of(32))
        && !weights.is_q2_g32(ohc_down_name)
        && !weights.is_q2_g64(ohc_down_name)
        && !weights.is_q2_g32(ohc_up_name)
        && !weights.is_q2_g64(ohc_up_name);
    let output_hc_bytes = if ohc_dsp_ok
        && let (Ok(norm_sz), Ok(down_sz), Ok(up_sz)) = (
            weights.f32_vec_bytes("output_hc_norm.weight"),
            weights.q4_soa_size_bytes(ohc_down_name),
            weights.q4_soa_size_bytes(ohc_up_name),
        )
    {
        let mut cur = align_up(norm_sz as u64, DATA_ALIGN);
        cur = align_up(cur.saturating_add(down_sz as u64), DATA_ALIGN);
        cur = cur.saturating_add(up_sz as u64);
        align_up(cur, 4096)
    } else {
        0
    };
    trunk_plus_lm_bytes = trunk_plus_lm_bytes.saturating_add(output_hc_bytes);

    let ple_dim = cfg.ple_embed_dim();
    for l in 0..cfg.num_hidden_layers {
        if cfg.has_ple(l) {
            let kp = format!("blk.{l}.ple_key.weight");
            let vp = format!("blk.{l}.ple_value.weight");
            validate_host_had_log2(&kp, weights.hadamard_log2(&kp), ple_dim)?;
            validate_host_had_log2(&vp, weights.hadamard_log2(&vp), ple_dim)?;
        }
    }

    let ple_dsp_bytes = if let Some(ple_l) = (0..cfg.num_hidden_layers).find(|&l| cfg.has_ple(l))
        && cfg.hidden_size.is_multiple_of(256)
        && cfg.hc_count <= 4
        && cfg.hc_hidden_size() <= 8192
        && cfg.ple_embed_dim().is_multiple_of(256)
        && cfg.ple_embed_dim() <= 2048
    {
        let p = format!("blk.{ple_l}");
        let nk_name = format!("{p}.ple_norm_key.weight");
        let kp_name = format!("{p}.ple_key.weight");
        let vp_name = format!("{p}.ple_value.weight");
        let ple_dsp_ok = weights.hadamard_log2(&kp_name) == 0
            && weights.hadamard_log2(&vp_name) == 0
            && !weights.is_q2_g32(&kp_name)
            && !weights.is_q2_g64(&kp_name)
            && !weights.is_q3_g32(&kp_name)
            && !weights.is_q2_g32(&vp_name)
            && !weights.is_q2_g64(&vp_name)
            && !weights.is_q3_g32(&vp_name);
        if ple_dsp_ok
            && let (Ok(nk_sz), Ok(k_sz), Ok(v_sz)) = (
                weights.f32_vec_bytes(&nk_name),
                weights.q4_soa_size_bytes(&kp_name),
                weights.q4_soa_size_bytes(&vp_name),
            )
        {
            let mut cur = align_up(nk_sz as u64, DATA_ALIGN);
            cur = align_up(cur.saturating_add(k_sz as u64), DATA_ALIGN);
            cur = align_up(cur.saturating_add(v_sz as u64), DATA_ALIGN);
            cur = cur.saturating_add((hs * 4) as u64);
            align_up(cur, 4096)
        } else {
            0
        }
    } else {
        0
    };
    trunk_plus_lm_bytes = trunk_plus_lm_bytes.saturating_add(ple_dsp_bytes);

    let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
    let (slot_stride, floor_bytes, min_cache_bytes, max_model_bytes) = if max_expert_bytes > 0 {
        let stride = align_up((max_expert_bytes + 128) as u64, 4096);
        let floor_slots = (cfg.num_experts_per_tok * 2)
            .max(64)
            .min(total_model_experts.max(1));
        let floor_b = (floor_slots as u64).saturating_mul(stride);
        let max_b = if all_layers_fitq && !all_fitq_strides.is_empty() {
            all_fitq_strides.iter().copied().fold(0u64, u64::saturating_add)
        } else {
            (total_model_experts as u64).saturating_mul(stride)
        };
        let min_b = MOE_MIN_EXPERT_CACHE_BYTES.max(floor_b).min(max_b);
        (stride, floor_b, min_b, max_b)
    } else {
        (0, 0, 0, 0)
    };

    Ok(Qwen4MoeWeightBreakdown {
        trunk_plus_lm_bytes,
        lm_head_bytes,
        output_hc_bytes,
        ple_dsp_bytes,
        max_expert_bytes,
        total_model_experts,
        slot_stride,
        floor_bytes,
        min_cache_bytes,
        max_model_bytes,
    })
}

#[inline]
pub(crate) fn snap_bytes_for_batch(
    snap_base_bytes: usize,
    n_recurrent: usize,
    snap_input_row_bytes: usize,
    verify_batch: usize,
) -> u64 {
    let rows = verify_batch.saturating_sub(1).min(MAX_VERIFY_BATCH - 1);
    if rows == 0 || snap_base_bytes == 0 || n_recurrent == 0 {
        0
    } else {
        let total = (snap_base_bytes as u64).saturating_add(
            (n_recurrent as u64)
                .saturating_mul(rows as u64)
                .saturating_mul(snap_input_row_bytes as u64),
        );
        align_up(total, 4096)
    }
}

pub fn max_hexagon_ctx_for_verify(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
    verify_batch: usize,
) -> Result<usize, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    let eff_batch = verify_batch.clamp(1, MAX_VERIFY_BATCH);
    let va_reserve = compute_dsp_dynamic_va_reserve_batch(&cfg, eff_batch) as u64;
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
        let snap_bytes = snap_bytes_for_batch(
            state_snap.snap_step_stride,
            state_snap.n_recurrent,
            state_snap.snap_input_row_bytes,
            eff_batch,
        );
        fixed_bytes
            .saturating_add(state_snap.state_total_bytes as u64)
            .saturating_add(snap_bytes)
            <= HEXAGON_MAX_MAPPED_RPCMEM_BYTES
    }))
}

pub fn max_hexagon_ctx(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
) -> Result<usize, String> {
    let spec_on = hex_speculative_enabled();
    let verify_batch = if !spec_on {
        1
    } else if drafter_reserve_bytes > 0 {
        MAX_VERIFY_BATCH
    } else {
        DEFAULT_VERIFY_BATCH
    };
    max_hexagon_ctx_for_verify(weights, fmt, drafter_reserve_bytes, verify_batch)
}

pub fn dsp_lm_head_max_ctx(weights: &WeightSource, fmt: KvFormat) -> Result<usize, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    if wb.lm_head_bytes == 0 {
        return Ok(0);
    }
    max_hexagon_ctx(weights, fmt, 0)
}

pub fn estimate_qwen4_moe_expert_slots_for_verify(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
    verify_batch: usize,
) -> Result<(usize, usize, usize), String> {
    let cfg = weights.load_qwen4_moe_config()?;
    validate_qwen4_moe_hexagon_config(&cfg)?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    if wb.slot_stride == 0 {
        return Ok((0, wb.total_model_experts, 0));
    }
    let eff_batch = verify_batch.clamp(1, MAX_VERIFY_BATCH);
    let state_snap = build_state_and_snap_layout(&cfg, max_ctx, fmt);
    let snap_bytes = snap_bytes_for_batch(
        state_snap.snap_step_stride,
        state_snap.n_recurrent,
        state_snap.snap_input_row_bytes,
        eff_batch,
    );
    let step_link_bytes = align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096);
    let va_reserve = compute_dsp_dynamic_va_reserve_batch(&cfg, eff_batch) as u64;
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

pub fn estimate_qwen4_moe_expert_slots(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<(usize, usize, usize), String> {
    let verify_batch = if hex_speculative_enabled() {
        DEFAULT_VERIFY_BATCH
    } else {
        1
    };
    estimate_qwen4_moe_expert_slots_for_verify(weights, max_ctx, fmt, verify_batch)
}

pub fn planned_qwen4_moe_hexagon_bytes_for_verify(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
    verify_batch: usize,
) -> Result<u64, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    let eff_batch = verify_batch.clamp(1, MAX_VERIFY_BATCH);
    let state_snap = build_state_and_snap_layout(&cfg, max_ctx, fmt);
    let mut static_total = wb
        .trunk_plus_lm_bytes
        .saturating_add(state_snap.state_total_bytes as u64)
        .saturating_add(snap_bytes_for_batch(
            state_snap.snap_step_stride,
            state_snap.n_recurrent,
            state_snap.snap_input_row_bytes,
            eff_batch,
        ));
    static_total = static_total.saturating_add(align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096));
    let va_reserve = compute_dsp_dynamic_va_reserve_batch(&cfg, eff_batch) as u64;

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

pub fn planned_qwen4_moe_hexagon_bytes_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<u64, String> {
    let verify_batch = if hex_speculative_enabled() {
        DEFAULT_VERIFY_BATCH
    } else {
        1
    };
    planned_qwen4_moe_hexagon_bytes_for_verify(weights, max_ctx, fmt, verify_batch)
}

pub(crate) fn check_qwen4_moe_va_window(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
    verify_batch: usize,
    window_bytes: u64,
) -> Result<(), String> {
    let cfg = weights.load_qwen4_moe_config()?;
    let wb = qwen4_moe_static_weight_breakdown(weights, &cfg)?;
    let eff_batch = verify_batch.clamp(1, MAX_VERIFY_BATCH);
    let state_snap = build_state_and_snap_layout(&cfg, max_ctx, fmt);
    let snap_bytes = snap_bytes_for_batch(
        state_snap.snap_step_stride,
        state_snap.n_recurrent,
        state_snap.snap_input_row_bytes,
        eff_batch,
    );
    let step_link_bytes = align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096);
    let va_reserve = compute_dsp_dynamic_va_reserve_batch(&cfg, eff_batch) as u64;
    let required = wb
        .trunk_plus_lm_bytes
        .saturating_add(wb.min_cache_bytes)
        .saturating_add(state_snap.state_total_bytes as u64)
        .saturating_add(snap_bytes)
        .saturating_add(step_link_bytes)
        .saturating_add(va_reserve);
    if required > window_bytes {
        let gib = 1024.0 * 1024.0 * 1024.0;
        return Err(format!(
            "qwen4 moe hexagon requires {:.2} GiB of mapped rpcmem ({:.2} GiB trunk + {:.2} GiB min cache + {:.2} GiB state/snap + {:.2} GiB step_link/VA reserve), \
             exceeding the ~{:.2} GiB 32-bit CDSP address window; reduce max_ctx or use the Vulkan or CPU backend",
            required as f64 / gib,
            wb.trunk_plus_lm_bytes as f64 / gib,
            wb.min_cache_bytes as f64 / gib,
            (state_snap.state_total_bytes as u64).saturating_add(snap_bytes) as f64 / gib,
            step_link_bytes.saturating_add(va_reserve) as f64 / gib,
            window_bytes as f64 / gib,
        ));
    }
    Ok(())
}
