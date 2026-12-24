//! Hugging Face `config.json` of the dense and MoE GQA families.

use super::*;

fn push_u32_or_list(v: &JsonValue, out: &mut Vec<u32>) {
    if let Some(u) = v.as_u64() {
        let id = u as u32;
        if !out.contains(&id) {
            out.push(id);
        }
    } else if let Some(arr) = v.as_arr() {
        for item in arr {
            if let Some(u) = item.as_u64() {
                let id = u as u32;
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
    }
}

fn check_unit_multiplier(root: &JsonValue, key: &str) -> Result<(), PackError> {
    if let Some(v) = root.get(key) {
        if !matches!(v, JsonValue::Null) {
            let f = v.as_f64().ok_or_else(|| {
                PackError::Format(format!("config.json '{key}' must be a number"))
            })?;
            if (f - 1.0).abs() > 1e-6 {
                return Err(PackError::Format(format!(
                    "unsupported {key}={f} (only 1.0 is supported)"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn parse_hf_gqa_dense_config(
    model_dir: &Path,
    root: &JsonValue,
) -> Result<(Qwen35Config, Option<u32>), PackError> {
    let model_type = root
        .get("model_type")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if !matches!(
        model_type,
        "llama" | "granite" | "minicpm5_moe" | "lfm3" | "lfm2_moe"
    ) {
        return Err(PackError::Format(format!(
            "unsupported model_type '{model_type}' for GqaDense packer"
        )));
    }
    let is_lfm3 = model_type == "lfm3";
    let is_lfm2_moe = model_type == "lfm2_moe";

    check_unit_multiplier(root, "embedding_multiplier")?;
    check_unit_multiplier(root, "residual_multiplier")?;
    check_unit_multiplier(root, "logits_scaling")?;

    for bias_key in ["attention_bias", "qkv_bias", "mlp_bias", "conv_bias"] {
        if root.get(bias_key).and_then(JsonValue::as_bool) == Some(true) {
            return Err(PackError::Format(format!(
                "unsupported {bias_key}=true (attention/MLP/conv biases are not supported)"
            )));
        }
    }

    if let Some(act) = root.get("hidden_act").and_then(JsonValue::as_str) {
        if act != "silu" {
            return Err(PackError::Format(format!(
                "unsupported hidden_act='{act}' (only 'silu' is supported)"
            )));
        }
    }

    if !is_lfm3 {
        if let Some(rp) = root.get("rope_parameters") {
            if !matches!(rp, JsonValue::Null) {
                let rt = rp
                    .get("rope_type")
                    .or_else(|| rp.get("type"))
                    .and_then(JsonValue::as_str);
                if let Some(rt) = rt {
                    if rt != "default" {
                        return Err(PackError::Format(format!(
                            "unsupported rope_parameters.rope_type='{rt}' (only 'default' is supported)"
                        )));
                    }
                }
                if let Some(prf) = rp.get("partial_rotary_factor").and_then(JsonValue::as_f64) {
                    if (prf - 1.0).abs() > 1e-6 {
                        return Err(PackError::Format(format!(
                            "unsupported rope_parameters.partial_rotary_factor={prf}"
                        )));
                    }
                }
            }
        }
    }

    if let Some(rs) = root.get("rope_scaling") {
        if !matches!(rs, JsonValue::Null) {
            let rt = rs
                .get("rope_type")
                .or_else(|| rs.get("type"))
                .and_then(JsonValue::as_str);
            if rt != Some("default") {
                return Err(PackError::Format(format!(
                    "unsupported rope_scaling (rope_type={rt:?}, only null or 'default' is supported)"
                )));
            }
        }
    }

    if let Some(prf) = root.get("partial_rotary_factor").and_then(JsonValue::as_f64) {
        if (prf - 1.0).abs() > 1e-6 {
            return Err(PackError::Format(format!(
                "unsupported partial_rotary_factor={prf} (only 1.0 is supported)"
            )));
        }
    }

    let req_usize = |k: &str| -> Result<usize, PackError> {
        root.get(k)
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| PackError::Format(format!("config.json missing '{k}'")))
    };
    let vocab_size = req_usize("vocab_size")?;
    let hidden_size = req_usize("hidden_size")?;
    let intermediate_size = req_usize("intermediate_size")?;
    let num_hidden_layers = req_usize("num_hidden_layers")?;
    let num_attention_heads = req_usize("num_attention_heads")?;
    let num_key_value_heads = root
        .get("num_key_value_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(num_attention_heads);
    if num_attention_heads == 0 || num_key_value_heads == 0 || num_attention_heads % num_key_value_heads != 0 {
        return Err(PackError::Format(format!(
            "invalid attention head counts: {num_attention_heads}/{num_key_value_heads}"
        )));
    }
    let head_dim = root
        .get("head_dim")
        .and_then(JsonValue::as_usize)
        .unwrap_or(hidden_size / num_attention_heads);
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(PackError::Format(format!("invalid head_dim={head_dim}")));
    }

    let rms_norm_eps = root
        .get("rms_norm_eps")
        .or_else(|| root.get("norm_eps"))
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .ok_or_else(|| PackError::Format("config.json missing 'rms_norm_eps'/'norm_eps'".into()))?;

    let (rotary_dim, rope_theta, sliding_window, sliding_rope_theta) = if is_lfm3 {
        let rp = root
            .get("rope_parameters")
            .ok_or_else(|| PackError::Format("lfm3 config.json missing 'rope_parameters'".into()))?;
        let check_sub_rope = |sub: &JsonValue, label: &str| -> Result<(f64, f64), PackError> {
            if let Some(rt) = sub
                .get("rope_type")
                .or_else(|| sub.get("type"))
                .and_then(JsonValue::as_str)
            {
                if rt != "default" {
                    return Err(PackError::Format(format!(
                        "unsupported lfm3 rope_parameters.{label}.rope_type='{rt}'"
                    )));
                }
            }
            let theta = sub
                .get("rope_theta")
                .and_then(JsonValue::as_f64)
                .ok_or_else(|| {
                    PackError::Format(format!("lfm3 rope_parameters.{label} missing 'rope_theta'"))
                })?;
            let prf = sub
                .get("partial_rotary_factor")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1.0);
            Ok((theta, prf))
        };
        let (full_theta, full_prf) = if let Some(fa) = rp.get("full_attention") {
            check_sub_rope(fa, "full_attention")?
        } else {
            check_sub_rope(rp, "rope_parameters")?
        };
        let (rdim, adj_theta) = if (full_prf - 1.0).abs() <= 1e-6 {
            (head_dim, full_theta as f32)
        } else {
            let rdim = (full_prf * head_dim as f64).round() as usize;
            if rdim == 0
                || rdim > head_dim
                || rdim % 2 != 0
                || ((rdim as f64 / head_dim as f64) - full_prf).abs() > 1e-6
            {
                return Err(PackError::Format(format!(
                    "unsupported lfm3 partial_rotary_factor={full_prf} for head_dim={head_dim}"
                )));
            }
            // Equivalent base for prefix partial RoPE after Q/K head-dim permutation:
            // full_theta^(2d / head_dim) == adj_theta^(2d / rotary_dim).
            let adj_theta = full_theta.powf(rdim as f64 / head_dim as f64) as f32;
            (rdim, adj_theta)
        };
        let (sw, sw_theta) = if let Some(sa) = rp.get("sliding_attention") {
            let (st, sprf) = check_sub_rope(sa, "sliding_attention")?;
            if (sprf - 1.0).abs() > 1e-6 {
                return Err(PackError::Format(format!(
                    "unsupported lfm3 sliding_attention partial_rotary_factor={sprf} (must be 1.0)"
                )));
            }
            let sw = root
                .get("sliding_window")
                .and_then(JsonValue::as_usize)
                .unwrap_or(0);
            (sw, st as f32)
        } else {
            (
                root.get("sliding_window")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0),
                0.0f32,
            )
        };
        (rdim, adj_theta, sw, sw_theta)
    } else {
        let theta = root
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .or_else(|| root.get("rope_theta").and_then(JsonValue::as_f64))
            .map(|v| v as f32)
            .ok_or_else(|| {
                PackError::Format(
                    "config.json missing 'rope_theta' (top-level or rope_parameters)".into(),
                )
            })?;
        (head_dim, theta, 0usize, 0.0f32)
    };

    let attention_scale = root
        .get("attention_multiplier")
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .unwrap_or_else(|| Qwen35Config::default_attention_scale(head_dim));

    let tie_word_embeddings = root
        .get("tie_word_embeddings")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let mut bos_id = root
        .get("bos_token_id")
        .and_then(JsonValue::as_u64)
        .map(|u| u as u32);
    let mut eos_token_ids: Vec<u32> = Vec::new();
    if let Some(v) = root.get("eos_token_id") {
        push_u32_or_list(v, &mut eos_token_ids);
    }
    if let Some(v) = root.get("eos_token_ids") {
        push_u32_or_list(v, &mut eos_token_ids);
    }

    let gen_cfg_path = model_dir.join("generation_config.json");
    if gen_cfg_path.exists() {
        let gen_bytes = std::fs::read(&gen_cfg_path)
            .map_err(|e| PackError::Io(format!("read generation_config.json: {e}")))?;
        let gen_root = parse_json(&gen_bytes).map_err(PackError::Format)?;
        if let Some(v) = gen_root.get("eos_token_id") {
            push_u32_or_list(v, &mut eos_token_ids);
        }
        if bos_id.is_none() {
            bos_id = gen_root
                .get("bos_token_id")
                .and_then(JsonValue::as_u64)
                .map(|u| u as u32);
        }
    }

    let parse_lfm_layer_kinds = |allow_sliding: bool| -> Result<Vec<DenseLayerKind>, PackError> {
        let arr = root
            .get("layer_types")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| PackError::Format("config.json missing 'layer_types' array".into()))?;
        if arr.len() != num_hidden_layers {
            return Err(PackError::Format(format!(
                "layer_types len {} != num_hidden_layers {num_hidden_layers}",
                arr.len()
            )));
        }
        let mut kinds = Vec::with_capacity(num_hidden_layers);
        for (idx, item) in arr.iter().enumerate() {
            match item.as_str() {
                Some("conv") => kinds.push(DenseLayerKind::ShortConv),
                Some("full_attention") => kinds.push(DenseLayerKind::FullAttn),
                Some("sliding_attention") if allow_sliding => {
                    kinds.push(DenseLayerKind::SlidingAttn);
                }
                other => {
                    return Err(PackError::Format(format!(
                        "unsupported layer_types[{idx}]={other:?} for {model_type}"
                    )));
                }
            }
        }
        Ok(kinds)
    };

    let (qk_norm, gated_attention, moe, conv_mix) = if model_type == "minicpm5_moe" {
        if root.get("use_gated_attention").and_then(JsonValue::as_bool) == Some(false) {
            return Err(PackError::Format(
                "unsupported use_gated_attention=false for minicpm5_moe".into(),
            ));
        }
        if let Some(v) = root.get("n_group").filter(|v| !matches!(v, JsonValue::Null)) {
            let ng = v.as_usize().ok_or_else(|| {
                PackError::Format("config.json 'n_group' must be a positive integer".into())
            })?;
            if ng != 1 {
                return Err(PackError::Format(format!(
                    "unsupported n_group={ng} for minicpm5_moe (only 1 is supported)"
                )));
            }
        }
        if let Some(v) = root.get("topk_group").filter(|v| !matches!(v, JsonValue::Null)) {
            let tg = v.as_usize().ok_or_else(|| {
                PackError::Format("config.json 'topk_group' must be a positive integer".into())
            })?;
            if tg != 1 {
                return Err(PackError::Format(format!(
                    "unsupported topk_group={tg} for minicpm5_moe (only 1 is supported)"
                )));
            }
        }
        if let Some(v) = root
            .get("norm_topk_prob")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            if v.as_bool() != Some(true) {
                return Err(PackError::Format(
                    "unsupported norm_topk_prob=false for minicpm5_moe (must be true)".into(),
                ));
            }
        }

        let num_experts = root
            .get("n_routed_experts")
            .or_else(|| root.get("num_local_experts"))
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                PackError::Format("config.json missing 'n_routed_experts'".into())
            })?;
        let top_k = req_usize("num_experts_per_tok")?;
        let expert_intermediate = req_usize("moe_intermediate_size")?;
        if num_experts == 0 || top_k == 0 || top_k > num_experts || expert_intermediate == 0 {
            return Err(PackError::Format(format!(
                "invalid minicpm5_moe expert dimensions: num_experts={num_experts} top_k={top_k} moe_intermediate_size={expert_intermediate}"
            )));
        }
        let n_shared_experts = match root
            .get("n_shared_experts")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            Some(v) => v.as_usize().ok_or_else(|| {
                PackError::Format("config.json 'n_shared_experts' must be an integer".into())
            })?,
            None => 1,
        };
        let shared_intermediate = n_shared_experts * expert_intermediate;

        let first_moe_layer = if let Some(lt) = root
            .get("mlp_layer_types")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            let arr = lt.as_arr().ok_or_else(|| {
                PackError::Format("config.json 'mlp_layer_types' must be an array".into())
            })?;
            if arr.len() != num_hidden_layers {
                return Err(PackError::Format(format!(
                    "mlp_layer_types len {} != num_hidden_layers {num_hidden_layers}",
                    arr.len()
                )));
            }
            let mut seen_sparse = false;
            let mut first = num_hidden_layers;
            for (idx, item) in arr.iter().enumerate() {
                match item.as_str() {
                    Some("dense") => {
                        if seen_sparse {
                            return Err(PackError::Format(format!(
                                "unsupported interleaved dense layer {idx} after sparse MoE layer"
                            )));
                        }
                    }
                    Some("sparse") => {
                        if !seen_sparse {
                            seen_sparse = true;
                            first = idx;
                        }
                    }
                    other => {
                        return Err(PackError::Format(format!(
                            "unsupported mlp_layer_types[{idx}]={other:?}"
                        )));
                    }
                }
            }
            if let Some(fk) = root
                .get("first_k_dense_replace")
                .and_then(JsonValue::as_usize)
            {
                if fk != first {
                    return Err(PackError::Format(format!(
                        "first_k_dense_replace={fk} disagrees with mlp_layer_types (first sparse={first})"
                    )));
                }
            }
            first
        } else {
            root.get("first_k_dense_replace")
                .and_then(JsonValue::as_usize)
                .unwrap_or(1)
        };
        if first_moe_layer > num_hidden_layers {
            return Err(PackError::Format(format!(
                "first_k_dense_replace={first_moe_layer} > num_hidden_layers={num_hidden_layers}"
            )));
        }

        let routed_scaling = root
            .get("routed_scaling_factor")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32)
            .unwrap_or(3.66);

        (
            false,
            true,
            Some(MoeFfnConfig {
                num_experts,
                top_k,
                expert_intermediate,
                shared_intermediate,
                first_moe_layer,
                routed_scaling,
                norm_eps: 1e-20,
            }),
            None,
        )
    } else if is_lfm3 {
        let layer_kinds = parse_lfm_layer_kinds(true)?;
        let conv_kernel = req_usize("conv_L_cache")?;
        if conv_kernel < 2 {
            return Err(PackError::Format(format!(
                "invalid lfm3 conv_L_cache={conv_kernel} (must be >= 2)"
            )));
        }
        let has_sliding = layer_kinds.contains(&DenseLayerKind::SlidingAttn);
        if has_sliding && (sliding_window == 0 || sliding_rope_theta <= 0.0) {
            return Err(PackError::Format(format!(
                "lfm3 sliding_attention requires sliding_window > 0 and sliding_rope_theta > 0 (got {sliding_window}, {sliding_rope_theta})"
            )));
        }
        let sandwich_norm = root
            .get("use_sandwich_norm")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        (
            true,
            false,
            None,
            Some(ConvMixConfig {
                layer_kinds,
                conv_kernel,
                sandwich_norm,
                head_gate: true,
                sliding_window: if has_sliding { sliding_window } else { 0 },
                sliding_rope_theta: if has_sliding { sliding_rope_theta } else { 0.0 },
            }),
        )
    } else if is_lfm2_moe {
        let layer_kinds = parse_lfm_layer_kinds(false)?;
        let conv_kernel = req_usize("conv_L_cache")?;
        if conv_kernel < 2 {
            return Err(PackError::Format(format!(
                "invalid lfm2_moe conv_L_cache={conv_kernel} (must be >= 2)"
            )));
        }
        if root.get("use_sandwich_norm").and_then(JsonValue::as_bool) == Some(true) {
            return Err(PackError::Format(
                "unsupported use_sandwich_norm=true for lfm2_moe".into(),
            ));
        }
        if let Some(v) = root
            .get("norm_topk_prob")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            if v.as_bool() != Some(true) {
                return Err(PackError::Format(
                    "unsupported norm_topk_prob=false for lfm2_moe (must be true)".into(),
                ));
            }
        }
        let num_experts = req_usize("num_experts")?;
        let top_k = req_usize("num_experts_per_tok")?;
        let expert_intermediate = req_usize("moe_intermediate_size")?;
        if num_experts == 0 || top_k == 0 || top_k > num_experts || expert_intermediate == 0 {
            return Err(PackError::Format(format!(
                "invalid lfm2_moe expert dimensions: num_experts={num_experts} top_k={top_k} moe_intermediate_size={expert_intermediate}"
            )));
        }
        let first_moe_layer = root
            .get("num_dense_layers")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        if first_moe_layer > num_hidden_layers {
            return Err(PackError::Format(format!(
                "num_dense_layers={first_moe_layer} > num_hidden_layers={num_hidden_layers}"
            )));
        }
        let routed_scaling = root
            .get("routed_scaling_factor")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32)
            .unwrap_or(1.0);
        (
            true,
            false,
            Some(MoeFfnConfig {
                num_experts,
                top_k,
                expert_intermediate,
                shared_intermediate: 0,
                first_moe_layer,
                routed_scaling,
                norm_eps: 1e-6,
            }),
            Some(ConvMixConfig {
                layer_kinds,
                conv_kernel,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        )
    } else {
        (false, false, None, None)
    };

    let cfg = Qwen35Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        full_attention_interval: 1,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        mrope_sections: Qwen35Config::default_mrope_sections(rotary_dim),
        rope_theta,
        rms_norm_eps,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings,
        eos_token_ids,
        qk_norm,
        gated_attention,
        attention_scale,
        moe,
        conv_mix,
    };
    Ok((cfg, bos_id))
}
