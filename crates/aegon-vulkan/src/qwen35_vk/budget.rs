use super::*;

#[cfg(unix)]
pub(super) fn madvise_dontneed_slice(bytes: &[u8]) {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_DONTNEED: i32 = 4;
    if bytes.is_empty() {
        return;
    }
    let ps = unsafe { getpagesize() };
    let page_size = if ps > 0 && (ps as usize).is_power_of_two() {
        ps as usize
    } else {
        4096
    };
    if let Some((start, end)) =
        aegon_core::weights::interior_page_range(bytes.as_ptr() as usize, bytes.len(), page_size)
    {
        unsafe {
            madvise(start as *mut std::ffi::c_void, end - start, MADV_DONTNEED);
        }
    }
}

#[cfg(not(unix))]
pub(super) fn madvise_dontneed_slice(_bytes: &[u8]) {}

pub(super) fn release_matrix_pages(weights: &WeightSource, name: &str) {
    if name == "token_embd.weight" {
        return;
    }
    if let Ok(view) = weights.matrix(name) {
        let bytes = match view {
            TensorView::AegonQ4Soa { bytes, .. }
            | TensorView::AegonQ4RowPacked { bytes, .. }
            | TensorView::AegonQ8RowPacked { bytes, .. }
            | TensorView::AegonQ3Soa { bytes, .. }
            | TensorView::AegonQ2G32Soa { bytes, .. }
            | TensorView::AegonQ2G64Soa { bytes, .. }
            | TensorView::AegonFitq { bytes, .. }
            | TensorView::Gguf { bytes, .. } => bytes,
        };
        madvise_dontneed_slice(bytes);
    }
}

pub(super) fn expert_mat_layout(dtype: DType, rows: usize, cols: usize) -> Result<(MatKind, usize, usize, usize), String> {
    match dtype {
        DType::Q4G32 => Ok((
            MatKind::Q4G32,
            q4_g32_total_bytes(rows, cols),
            0,
            q4_g32_scales_offset(rows, cols),
        )),
        DType::Q3G32 => Ok((
            MatKind::Q3G32,
            q3_g32_total_bytes(rows, cols),
            q3_g32_hi1_offset(rows, cols),
            q3_g32_scales_offset(rows, cols),
        )),
        DType::Q2G32 => Ok((
            MatKind::Q2G32,
            q2_g32_total_bytes(rows, cols),
            0,
            q2_g32_scales_offset(rows, cols),
        )),
        other => Err(format!("unsupported Vulkan resident MoE expert dtype {other:?} (expected Q4G32/Q3G32/Q2G32)")),
    }
}

pub(super) fn validate_moe_had(name: &str, had_log2: u32, cols: usize) -> Result<(), String> {
    if had_log2 == 0 {
        return Ok(());
    }
    if had_log2 != 6 && had_log2 != 7 {
        return Err(format!("unsupported had_log2={had_log2} on {name} (expected 0, 6, or 7)"));
    }
    let blk = 1usize << had_log2;
    if !cols.is_multiple_of(blk) {
        return Err(format!("had_log2={had_log2} on {name} requires cols ({cols}) % {blk} == 0"));
    }
    Ok(())
}

pub(super) fn packed_matrix_bytes(weights: &WeightSource, name: &str) -> Result<usize, String> {
    let sz = if weights.is_fitq(name) {
        weights.fitq_matrix_size_bytes(name)?
    } else if weights.is_q2_g64(name) {
        weights.q2_g64_soa_size_bytes(name)?
    } else if weights.is_q2_g32(name) {
        weights.q2_g32_soa_size_bytes(name)?
    } else if weights.is_q3_g32(name) {
        weights.q3_soa_size_bytes(name)?
    } else {
        weights.q4_soa_size_bytes(name)?
    };
    Ok(align_up(sz as u64, DATA_ALIGN) as usize)
}

pub(super) fn qwen35_vk_prefill_batch_size(
    cfg: &Qwen35Config,
    is_bounded_moe: bool,
    env_override: Option<usize>,
) -> usize {
    let default_batch = if is_bounded_moe {
        32
    } else if cfg.hidden_size >= 2560 || cfg.moe.is_some() {
        64
    } else {
        PREFILL_BATCH
    };
    env_override
        .map(|v| v.clamp(16, PREFILL_BATCH))
        .unwrap_or(default_batch)
}

#[inline]
pub(super) fn packed_f32_bytes(elems: usize) -> usize {
    align_up((elems * 4) as u64, DATA_ALIGN) as usize
}

pub(super) fn qwen35_layer_macs(cfg: &Qwen35Config, layer: &VkQwen35Layer, b: usize, pos0: usize) -> u64 {
    let b64 = b as u64;
    let hs = cfg.hidden_size as u64;
    let mat = |m: &MatSlice| {
        let mult = if m.kind == MatKind::Fitq { 4u64 } else { 1u64 };
        (m.rows as u64)
            .saturating_mul(m.cols as u64)
            .saturating_mul(b64)
            .saturating_mul(mult)
    };
    let op_macs = match &layer.spec {
        VkLayerSpec::DeltaNet { qkv, gate, ssm_out, .. } => {
            let n_vh = cfg.ssm_num_v_heads as u64;
            let d_k = cfg.ssm_state_size as u64;
            let d_v = cfg.ssm_v_head_dim() as u64;
            mat(qkv)
                .saturating_add(mat(gate))
                .saturating_add(mat(ssm_out))
                .saturating_add(2u64.saturating_mul(b64).saturating_mul(n_vh).saturating_mul(hs))
                .saturating_add(2u64.saturating_mul(b64).saturating_mul(n_vh).saturating_mul(d_k).saturating_mul(d_v))
        }
        VkLayerSpec::FullAttn { q, k, v, o, head_gate_vec4, sliding_window, .. } => {
            let n_heads = cfg.num_attention_heads as u64;
            let hd = cfg.head_dim as u64;
            let eff_seq = if *sliding_window > 0 {
                ((pos0 + b) as u64).min(*sliding_window as u64)
            } else {
                (pos0 + b) as u64
            };
            let gate_macs = if *head_gate_vec4 != u32::MAX {
                b64.saturating_mul(n_heads).saturating_mul(hs)
            } else {
                0
            };
            mat(q)
                .saturating_add(mat(k))
                .saturating_add(mat(v))
                .saturating_add(mat(o))
                .saturating_add(gate_macs)
                .saturating_add(2u64.saturating_mul(b64).saturating_mul(n_heads).saturating_mul(eff_seq).saturating_mul(hd))
        }
        VkLayerSpec::ShortConv { in_proj, out_proj, kernel, .. } => {
            mat(in_proj)
                .saturating_add(mat(out_proj))
                .saturating_add(b64.saturating_mul(hs).saturating_mul(*kernel as u64))
        }
    };
    let ffn_macs = match &layer.ffn {
        VkFfnSpec::Dense { gate, up, down, .. } => {
            mat(gate).saturating_add(mat(up)).saturating_add(mat(down))
        }
        VkFfnSpec::Moe { shared, .. }
        | VkFfnSpec::AegonMoeResident { shared, .. }
        | VkFfnSpec::AegonMoeBounded { shared, .. }
        | VkFfnSpec::FitqMoeResident { shared, .. }
        | VkFfnSpec::FitqMoeBounded { shared, .. } => {
            let mut acc = 0u64;
            if let Some(moe_cfg) = &cfg.moe {
                let ne = moe_cfg.num_experts as u64;
                let tk = moe_cfg.top_k as u64;
                let ei = moe_cfg.expert_intermediate as u64;
                acc = acc
                    .saturating_add(b64.saturating_mul(ne).saturating_mul(hs))
                    .saturating_add(3u64.saturating_mul(b64).saturating_mul(tk).saturating_mul(hs).saturating_mul(ei));
            }
            if let Some(sh) = shared {
                acc = acc
                    .saturating_add(mat(&sh.gate))
                    .saturating_add(mat(&sh.up))
                    .saturating_add(mat(&sh.down));
            }
            acc
        }
    };
    op_macs.saturating_add(ffn_macs)
}

pub fn plan_qwen35_vulkan_budget(
    weights: &WeightSource,
    max_ctx: usize,
) -> Result<Qwen35VkMoeBudgetPlan, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    if cfg.full_attention_interval == 0 && cfg.conv_mix.is_none() {
        return Err("invalid full_attention_interval=0".into());
    }
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qkv_dim = cfg.ssm_qkv_dim();
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inner = cfg.ssm_inner_size;
    let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
    let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
    let sc_kernel = cfg.conv_mix.as_ref().map_or(0, |m| m.conv_kernel);
    let is_aegon_moe = weights_has_aegon_moe(weights, &cfg);
    let is_fitq_moe = weights_has_fitq_moe(weights, &cfg);
    let is_packed_moe = is_aegon_moe || is_fitq_moe;

    let mut trunk = VK_CONTEXT_SCRATCH_BYTES;
    let mut legacy_exp_bytes = 0u64;
    let mut st_f32 = 0u64;
    let mut num_kv_bufs = 0u64;
    let mut dn_layers = 0u64;
    let mut sc_layers = 0u64;
    let mut any_moe_down_had = false;

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let kind = cfg.layer_kind(l);
        match kind {
            DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                num_kv_bufs += 1;
                trunk = trunk
                    .saturating_add(packed_f32_bytes(hs) as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_q.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_k.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_v.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_output.weight"))? as u64);
                if cfg.qk_norm {
                    trunk = trunk.saturating_add(2 * packed_f32_bytes(cfg.head_dim) as u64);
                }
                if head_gate_enabled {
                    trunk = trunk.saturating_add(packed_f32_bytes(cfg.num_attention_heads * hs) as u64);
                }
            }
            DenseLayerKind::DeltaNet => {
                dn_layers += 1;
                st_f32 = st_f32
                    .saturating_add((cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim) as u64)
                    .saturating_add((cfg.ssm_num_v_heads * d_k * d_v) as u64);
                trunk = trunk
                    .saturating_add(packed_f32_bytes(hs) as u64)
                    .saturating_add(2 * packed_f32_bytes(cfg.ssm_num_v_heads * hs) as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_qkv.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_gate.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ssm_out.weight"))? as u64)
                    .saturating_add(packed_f32_bytes(cfg.ssm_conv_kernel * qkv_dim) as u64)
                    .saturating_add(2 * packed_f32_bytes(cfg.ssm_num_v_heads) as u64)
                    .saturating_add(packed_f32_bytes(d_v) as u64);
            }
            DenseLayerKind::ShortConv => {
                sc_layers += 1;
                st_f32 = st_f32.saturating_add((sc_kernel.saturating_sub(1) * hs) as u64);
                trunk = trunk
                    .saturating_add(packed_f32_bytes(hs) as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.shortconv.in_proj.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.shortconv.out_proj.weight"))? as u64)
                    .saturating_add(packed_f32_bytes(hs * sc_kernel) as u64);
            }
        }
        if sandwich_norm {
            trunk = trunk.saturating_add(2 * packed_f32_bytes(hs) as u64);
        }

        if cfg.is_moe_layer(l) {
            let moe = cfg.moe.as_ref().unwrap();
            let bias_name = format!("{p}.exp_probs_b.bias");
            trunk = trunk
                .saturating_add(packed_f32_bytes(hs) as u64)
                .saturating_add(packed_f32_bytes(moe.num_experts * hs) as u64);
            if weights.has_tensor(&bias_name) {
                trunk = trunk.saturating_add(packed_f32_bytes(moe.num_experts) as u64);
            }
            if moe.shared_intermediate > 0 {
                trunk = trunk
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_gate_shexp.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_up_shexp.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_down_shexp.weight"))? as u64);
            }
            if is_fitq_moe {
                if !weights.has_fitq_experts(l) {
                    return Err(format!("{p} expected FITQ experts in FITQ MoE model"));
                }
            } else if is_aegon_moe {
                if weights.layer_expert_had_log2(l) > 0 {
                    any_moe_down_had = true;
                }
            } else {
                let gt = weights.aegon_expert_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                let ut = weights.aegon_expert_tensor(&format!("{p}.ffn_up_exps.weight"))?;
                let dt = weights.aegon_expert_tensor(&format!("{p}.ffn_down_exps.weight"))?;
                if dt.had_log2 > 0 {
                    any_moe_down_had = true;
                }
                let (_, g_bytes, _, _) = expert_mat_layout(gt.dtype, gt.rows, gt.cols)?;
                let (_, u_bytes, _, _) = expert_mat_layout(ut.dtype, ut.rows, ut.cols)?;
                let (_, d_bytes, _, _) = expert_mat_layout(dt.dtype, dt.rows, dt.cols)?;
                let u_base = align_up(g_bytes as u64, DATA_ALIGN);
                let d_base = align_up(u_base.saturating_add(u_bytes as u64), DATA_ALIGN);
                let exp_stride = align_up(d_base.saturating_add(d_bytes as u64), DATA_ALIGN);
                legacy_exp_bytes =
                    legacy_exp_bytes.saturating_add(exp_stride.saturating_mul(moe.num_experts as u64));
            }
        } else {
            trunk = trunk
                .saturating_add(packed_f32_bytes(hs) as u64)
                .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_gate.weight"))? as u64)
                .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_up.weight"))? as u64)
                .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_down.weight"))? as u64);
        }
    }

    let lm_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    trunk = trunk
        .saturating_add(packed_f32_bytes(hs) as u64)
        .saturating_add(packed_matrix_bytes(weights, lm_name)? as u64);

    let kv_q8_words = (max_ctx as u64).saturating_mul((kv_dim / 4) as u64);
    let kv_sc_words = (max_ctx as u64).saturating_mul((kv_dim / 64) as u64);
    let kv_bytes = 2u64
        .saturating_mul(kv_q8_words.saturating_add(kv_sc_words))
        .saturating_mul(4);
    let kv_and_state_bytes = st_f32
        .saturating_mul(4)
        .saturating_add(num_kv_bufs.saturating_mul(kv_bytes));

    let moe_shared_inter = cfg.moe.as_ref().map(|m| m.shared_intermediate).unwrap_or(0);
    let mlp_inter = inter.max(moe_shared_inter);
    let qkv_span = qkv_dim
        .max(cfg.attn_q_rows())
        .max(if sc_layers > 0 { 3 * hs } else { 0 });
    let z_span = inner
        .max(if cfg.gated_attention { q_dim } else { 0 })
        .max(if head_gate_enabled { cfg.num_attention_heads } else { 0 });
    let attn_out_span = q_dim.max(inner).max(if sc_layers > 0 { hs } else { 0 });
    let max_rot = hs.max(mlp_inter).max(q_dim).max(inner).max(32);
    let moe_per_tok = cfg.moe.as_ref().map_or(0usize, |m| {
        let mid_mult = if any_moe_down_had { 2 } else { 1 };
        m.num_experts + mid_mult * m.top_k * m.expert_intermediate + m.top_k * hs
    });
    let vmax = session_vmax(&cfg);
    let fitq_dec_extra_f32 = if is_fitq_moe {
        cfg.moe.as_ref().map_or(0u64, |m| {
            let chunk = m.top_k.max(16) as u64;
            (vmax as u64)
                .saturating_mul(m.top_k as u64)
                .saturating_add(chunk.saturating_mul((hs + 2 * m.expert_intermediate) as u64))
        })
    } else {
        0
    };
    let decode_act_f32 = (vmax as u64)
        .saturating_mul(
            (3 * hs
                + qkv_span
                + qkv_dim.max(q_dim)
                + z_span
                + 2 * kv_dim
                + attn_out_span
                + 2 * mlp_inter
                + max_rot
                + moe_per_tok) as u64,
        )
        .saturating_add(fitq_dec_extra_f32)
        .saturating_add(dn_layers.saturating_mul((vmax * (qkv_dim + 2 * cfg.ssm_num_v_heads)) as u64))
        .saturating_add(sc_layers.saturating_mul((vmax * hs) as u64));
    let io_and_logits_f32 = ((vmax + 1) as u64)
        .saturating_mul(cfg.vocab_size as u64)
        .saturating_add(((2 * vmax + 1) * hs) as u64);
    let env_prefill_batch = std::env::var("AEGON_VK_PREFILL_BATCH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    let calc_trunk_and_scratch = |is_bounded_moe: bool| -> u64 {
        let prefill_b =
            qwen35_vk_prefill_batch_size(&cfg, is_bounded_moe, env_prefill_batch) as u64;
        let fitq_pre_extra_f32 = if is_fitq_moe {
            cfg.moe.as_ref().map_or(0u64, |m| {
                let chunk = (prefill_b as usize).max(m.top_k) as u64;
                prefill_b
                    .saturating_mul(m.top_k as u64)
                    .saturating_add(chunk.saturating_mul((hs + 2 * m.expert_intermediate) as u64))
            })
        } else {
            0
        };
        let prefill_f32 = prefill_b
            .saturating_mul(
                (4 * hs
                    + qkv_span
                    + qkv_dim.max(q_dim)
                    + z_span
                    + 2 * cfg.ssm_num_v_heads
                    + 2 * kv_dim
                    + attn_out_span
                    + 3 * mlp_inter
                    + max_rot
                    + moe_per_tok) as u64,
            )
            .saturating_add(fitq_pre_extra_f32);
        let prefill_qm_bytes = prefill_b.saturating_mul((max_rot * 5 / 4) as u64);
        trunk
            .saturating_add(decode_act_f32.saturating_mul(4))
            .saturating_add(io_and_logits_f32.saturating_mul(4))
            .saturating_add(prefill_f32.saturating_mul(4))
            .saturating_add(prefill_qm_bytes)
    };

    if is_packed_moe {
        let is_uma = vk_device_shares_system_ram();
        let resident_trunk = calc_trunk_and_scratch(false);
        let resident_plan = plan_qwen35_vk_moe_budget_live(
            weights,
            &cfg,
            is_uma,
            resident_trunk,
            kv_and_state_bytes,
        )?;
        if resident_plan.mode == Qwen35MoeMode::AegonBounded {
            let bounded_trunk = calc_trunk_and_scratch(true);
            if bounded_trunk != resident_trunk {
                let bounded_plan = plan_qwen35_vk_moe_budget_live(
                    weights,
                    &cfg,
                    is_uma,
                    bounded_trunk,
                    kv_and_state_bytes,
                )?;
                if bounded_plan.mode == Qwen35MoeMode::AegonBounded {
                    return Ok(bounded_plan);
                }
            }
        }
        Ok(resident_plan)
    } else {
        let trunk_and_scratch_bytes = calc_trunk_and_scratch(false);
        Ok(Qwen35VkMoeBudgetPlan {
            mode: Qwen35MoeMode::LegacyResident,
            trunk_and_scratch_bytes,
            kv_and_state_bytes,
            all_resident_expert_bytes: legacy_exp_bytes,
            planned_expert_bytes: legacy_exp_bytes,
            total_planned_bytes: trunk_and_scratch_bytes
                .saturating_add(kv_and_state_bytes)
                .saturating_add(legacy_exp_bytes),
            ceiling_bytes: None,
            max_slot_stride: 0,
            min_cache_slots: 0,
            refusal: None,
        })
    }
}

pub fn planned_qwen35_vulkan_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    Ok(plan_qwen35_vulkan_budget(weights, max_ctx)?.total_planned_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cfg(hs: usize, inter: usize, n_heads: usize, n_kv: usize, hd: usize) -> Qwen35Config {
        Qwen35Config {
            vocab_size: 1024,
            hidden_size: hs,
            intermediate_size: inter,
            num_hidden_layers: 1,
            full_attention_interval: 1,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            mrope_sections: Qwen35Config::default_mrope_sections(hd),
            rope_theta: 1e6,
            rms_norm_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: true,
            eos_token_ids: vec![2],
            qk_norm: false,
            gated_attention: false,
            attention_scale: Qwen35Config::default_attention_scale(hd),
            moe: None,
            conv_mix: None,
        }
    }

    fn mk_layer(kind: MatKind) -> VkQwen35Layer {
        let mk_mat = |rows: u32, cols: u32| MatSlice {
            rows,
            cols,
            kind,
            ..Default::default()
        };
        VkQwen35Layer {
            attn_slab_idx: 0,
            post_op_norm_slab_idx: 0,
            post_attn_norm_slab_idx: 0,
            post_ffn_norm_slab_idx: 0,
            attn_norm_f32: 0,
            post_op_norm_f32: u32::MAX,
            post_attn_norm_f32: 0,
            post_ffn_norm_f32: u32::MAX,
            spec: VkLayerSpec::FullAttn {
                q: mk_mat(512, 256),
                k: mk_mat(128, 256),
                v: mk_mat(128, 256),
                o: mk_mat(256, 512),
                q_norm_f32: u32::MAX,
                k_norm_f32: u32::MAX,
                head_gate_vec4: u32::MAX,
                sliding_window: 0,
                rotary_dim: 64,
                rope_theta: 1e6,
                kv_buf_idx: 0,
            },
            ffn: VkFfnSpec::Dense {
                gu_slab_idx: 0,
                down_slab_idx: 0,
                gate: mk_mat(1024, 256),
                up: mk_mat(1024, 256),
                down: mk_mat(256, 1024),
            },
        }
    }

    #[test]
    fn qwen35_layer_macs_weights_fitq_4x() {
        let cfg = mk_cfg(256, 1024, 8, 2, 64);
        let q4_layer = mk_layer(MatKind::Q4G32);
        let fitq_layer = mk_layer(MatKind::Fitq);
        let b = 64usize;
        let pos0 = 16usize;
        let attn_macs = 2u64 * (b as u64) * 8 * ((pos0 + b) as u64) * 64;
        let raw_mat_macs = (512 * 256 + 128 * 256 + 128 * 256 + 256 * 512 + 1024 * 256 + 1024 * 256 + 256 * 1024) as u64 * b as u64;
        assert_eq!(qwen35_layer_macs(&cfg, &q4_layer, b, pos0), raw_mat_macs + attn_macs);
        assert_eq!(qwen35_layer_macs(&cfg, &fitq_layer, b, pos0), 4 * raw_mat_macs + attn_macs);
    }

    #[test]
    fn qwen35_vk_prefill_batch_size_matches_resident_bounded_and_env() {
        let mut dense_small = mk_cfg(2048, 4096, 16, 4, 128);
        assert_eq!(qwen35_vk_prefill_batch_size(&dense_small, false, None), PREFILL_BATCH);
        assert_eq!(qwen35_vk_prefill_batch_size(&dense_small, false, Some(8)), 16);
        assert_eq!(qwen35_vk_prefill_batch_size(&dense_small, false, Some(256)), PREFILL_BATCH);

        dense_small.hidden_size = 2560;
        assert_eq!(qwen35_vk_prefill_batch_size(&dense_small, false, None), 64);

        let mut moe_cfg = mk_cfg(2048, 4096, 16, 4, 128);
        moe_cfg.moe = Some(aegon_core::config::MoeFfnConfig {
            num_experts: 64,
            top_k: 8,
            expert_intermediate: 512,
            shared_intermediate: 512,
            first_moe_layer: 1,
            routed_scaling: 1.0,
            norm_eps: 1e-6,
        });
        assert_eq!(qwen35_vk_prefill_batch_size(&moe_cfg, false, None), 64);
        assert_eq!(qwen35_vk_prefill_batch_size(&moe_cfg, true, None), 32);
        assert_eq!(qwen35_vk_prefill_batch_size(&moe_cfg, false, Some(96)), 96);
        assert_eq!(qwen35_vk_prefill_batch_size(&moe_cfg, true, Some(96)), 96);
        assert_eq!(qwen35_vk_prefill_batch_size(&moe_cfg, true, Some(4)), 16);
        assert_eq!(qwen35_vk_prefill_batch_size(&moe_cfg, false, Some(512)), 128);
    }
}
