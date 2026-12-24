//! Output size estimates.

use super::*;

// ---------------------------------------------------------------------------
// Output-byte estimators (for accurate, monotonic progress fractions)
// ---------------------------------------------------------------------------

pub(super) fn est_gguf_rowpacked(w: &WeightSource, name: &str) -> u64 {
    w.matrix_shape(name)
        .map(|(r, c)| (r as u64) * (q4_row_stride_bytes(c) as u64))
        .unwrap_or(0)
}

pub(super) fn quant_total_bytes(quant: MatrixQuant, rows: usize, cols: usize) -> u64 {
    match quant {
        MatrixQuant::Q4G32 => q4_g32_total_bytes(rows, cols) as u64,
        MatrixQuant::Q3G32 => q3_g32_total_bytes(rows, cols) as u64,
        MatrixQuant::Q2G32 => q2_g32_total_bytes(rows, cols) as u64,
        MatrixQuant::Q2G64 => q2_g64_total_bytes(rows, cols) as u64,
        MatrixQuant::Bf16 => (rows as u64) * (cols as u64) * 2,
    }
}

pub(super) fn est_gguf_q4(w: &WeightSource, name: &str) -> u64 {
    w.matrix_shape(name)
        .map(|(r, c)| q4_g32_total_bytes(r, c) as u64)
        .unwrap_or(0)
}

pub(super) fn est_gguf_trunk(
    w: &WeightSource,
    name: &str,
    profile: PackProfile,
    layer: usize,
    num_layers: usize,
    kind: TrunkKind,
) -> u64 {
    w.matrix_shape(name)
        .map(|(r, c)| quant_total_bytes(profile.trunk_quant(layer, num_layers, kind, c), r, c))
        .unwrap_or(0)
}

pub(super) fn est_st_rowpacked(map: &HashMap<String, StTensorInfo>, name: &str) -> u64 {
    map.get(name)
        .filter(|i| i.shape.len() == 2)
        .map(|i| i.shape[0] * (q4_row_stride_bytes(i.shape[1] as usize) as u64))
        .unwrap_or(0)
}

pub(super) fn est_st_q4(map: &HashMap<String, StTensorInfo>, name: &str) -> u64 {
    map.get(name)
        .filter(|i| i.shape.len() == 2)
        .map(|i| q4_g32_total_bytes(i.shape[0] as usize, i.shape[1] as usize) as u64)
        .unwrap_or(0)
}

pub(super) fn est_st_trunk(
    map: &HashMap<String, StTensorInfo>,
    name: &str,
    profile: PackProfile,
    layer: usize,
    num_layers: usize,
    kind: TrunkKind,
) -> u64 {
    map.get(name)
        .filter(|i| i.shape.len() == 2)
        .map(|i| {
            let r = i.shape[0] as usize;
            let c = i.shape[1] as usize;
            quant_total_bytes(profile.trunk_quant(layer, num_layers, kind, c), r, c)
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Shared WeightSource packer (GGUF + HF Qwen3.5 / Qwen4MoE safetensors)
// ---------------------------------------------------------------------------

/// Dry-run header and size plan produced by [`estimate_pack_plan`] without writing output tensors.
#[derive(Debug, Clone)]
pub struct PackPlanEstimate {
    pub arch: ModelArch,
    pub arch_id: ArchId,
    pub config_bytes: Vec<u8>,
    pub tokenizer_bytes: usize,
    pub planned_tensor_count: usize,
    pub estimated_payload_bytes: u64,
    pub skipped: Option<HfSkippedSummary>,
}

/// Estimate total on-disk bytes for routed MoE experts under `--moe-mixed <budget>`.
pub(super) fn estimate_mixed_moe_expert_bytes(
    n_moe_layers: usize,
    num_experts: usize,
    hs: usize,
    moe_inter: usize,
    budget: f64,
    align_experts_4k: bool,
) -> Result<(u64, usize, usize), PackError> {
    if !budget.is_finite() || budget <= 0.0 {
        return Err(PackError::InvalidArg(format!(
            "invalid --moe-mixed budget {budget}"
        )));
    }
    let n_total = (n_moe_layers * num_experts) as u64;
    let b_q2g64 = ExpertDType::Q2G64.record_bytes(hs, moe_inter) as u64;
    let b_q2g32 = ExpertDType::Q2G32.record_bytes(hs, moe_inter) as u64;
    let b_q3g32 = ExpertDType::Q3G32.record_bytes(hs, moe_inter) as u64;
    let delta = b_q3g32 - b_q2g64;
    let uniform_q2g32 = n_total * b_q2g32;
    let budget_bytes = ((uniform_q2g32 as f64) * budget).round() as u64;
    let min_bytes = n_total * b_q2g64;
    let max_bytes = n_total * b_q3g32;
    if budget_bytes < min_bytes {
        return Err(PackError::InvalidArg(format!(
            "--moe-mixed budget {:.4}x ({budget_bytes} B) is smaller than all-Q2_G64 minimum ({min_bytes} B = {:.4}x)",
            budget,
            min_bytes as f64 / uniform_q2g32.max(1) as f64
        )));
    }
    let n_q3 = ((budget_bytes.min(max_bytes) - min_bytes) / delta) as usize;
    let n_q2 = (n_total as usize) - n_q3;
    let s_q2 = if align_experts_4k {
        align_up(b_q2g64, EXPERT_ALIGN)
    } else {
        b_q2g64
    };
    let s_q3 = if align_experts_4k {
        align_up(b_q3g32, EXPERT_ALIGN)
    } else {
        b_q3g32
    };
    let mut bytes = (n_q2 as u64) * s_q2 + (n_q3 as u64) * s_q3;
    if n_q2 > 0 && n_q3 > 0 {
        // Upper bound on blk.L.exps_map metadata across MoE layers.
        bytes += (n_moe_layers as u64) * (num_experts as u64) * 2;
    }
    Ok((bytes, n_q3, n_q2))
}

/// Validate an input `.gguf` or HF Qwen3.5 / Qwen4MoE / GqaDense safetensors folder and run the
/// exact header/size estimator without performing quantization or writing output files.
pub fn estimate_pack_plan(input: &Path, opts: &PackOptions) -> Result<PackPlanEstimate, PackError> {
    let meta = std::fs::metadata(input)
        .map_err(|e| PackError::Io(format!("stat {}: {e}", input.display())))?;
    if meta.is_dir() {
        let raw_cfg_bytes = std::fs::read(input.join("config.json"))
            .map_err(|e| PackError::Io(format!("read config.json: {e}")))?;
        let cfg_root = parse_json(&raw_cfg_bytes).map_err(PackError::Format)?;
        if HfSafetensorsSource::detect_qwen_hf_arch(&cfg_root).is_none() {
            let model_type = cfg_root.get("model_type").and_then(JsonValue::as_str);
            if matches!(
                model_type,
                Some(
                    "llama"
                        | "granite"
                        | "minicpm"
                        | "minicpm3"
                        | "minicpm5"
                        | "minicpm5_moe"
                        | "lfm2"
                        | "lfm2_moe"
                        | "lfm3"
                )
            ) {
                return estimate_hf_gqa_dense_plan(input, &cfg_root, opts);
            }
        }
    }
    let w = if meta.is_file() {
        let ws = WeightSource::open(input).map_err(|e| {
            if e.starts_with("open ") || e.starts_with("read header ") {
                PackError::Io(e)
            } else {
                PackError::Format(e)
            }
        })?;
        if !matches!(ws, WeightSource::Gguf(_)) {
            return Err(PackError::Format(format!(
                "input file is not a GGUF archive: {}",
                input.display()
            )));
        }
        ws
    } else if meta.is_dir() {
        WeightSource::open_hf_dir(input).map_err(|e| {
            if e.starts_with("read ") || e.starts_with("open ") || e.starts_with("mmap failed:") {
                PackError::Io(e)
            } else {
                PackError::Format(e)
            }
        })?
    } else {
        return Err(PackError::InvalidArg(format!(
            "input path is neither a file nor a directory: {}",
            input.display()
        )));
    };

    let arch = w.arch();
    let profile = opts.profile;
    let tok_bin = w.load_tokenizer().map_err(PackError::Format)?.to_bytes();
    let skipped = w.hf_source().map(|h| h.skipped_summary().clone());

    match arch {
        ModelArch::Qwen35 => {
            let cfg = w.load_qwen35_config().map_err(PackError::Format)?;
            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            let mut tensor_count = 2usize; // token_embd + output_norm
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_q4(&w, "output.weight");
                tensor_count += 1;
            }
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                tensor_count += 2; // attn_norm + post_attention_norm
                if cfg.is_full_attention(l) {
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_q.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_k.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnQk);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_v.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_output.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::FullAttnVo);
                    tensor_count += 6; // q, k, v, o, q_norm, k_norm
                } else {
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_qkv.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_gguf_trunk(&w, &format!("{p}.attn_gate.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_gguf_trunk(&w, &format!("{p}.ssm_out.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::SlidingOrDeltaNet);
                    tensor_count += 9; // qkv, gate, out, alpha, beta, conv1d, a, dt_bias, norm
                }
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_gate.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_up.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                est_total += est_gguf_trunk(&w, &format!("{p}.ffn_down.weight"), profile, l, cfg.num_hidden_layers, TrunkKind::Mlp);
                tensor_count += 3;
            }
            Ok(PackPlanEstimate {
                arch,
                arch_id: ArchId::QwenDense,
                config_bytes: cfg.to_json_bytes(),
                tokenizer_bytes: tok_bin.len(),
                planned_tensor_count: tensor_count,
                estimated_payload_bytes: est_total,
                skipped,
            })
        }
        ModelArch::Qwen4Moe => {
            let cfg = w.load_qwen4_moe_config().map_err(PackError::Format)?;
            let hs = cfg.hidden_size;
            let moe_inter = cfg.moe_intermediate_size;
            let use_moe_g64 = opts.moe_q2_g64 && (hs % 64 == 0) && (moe_inter % 64 == 0);
            let exp_payload_bytes = if use_moe_g64 {
                ExpertDType::Q2G64.record_bytes(hs, moe_inter)
            } else {
                ExpertDType::Q2G32.record_bytes(hs, moe_inter)
            };
            let exp_stride = if opts.align_experts_4k {
                align_up(exp_payload_bytes as u64, EXPERT_ALIGN) as usize
            } else {
                exp_payload_bytes
            };
            let mut est_total = est_gguf_rowpacked(&w, "token_embd.weight");
            let mut tensor_count = 4usize; // token_embd + output_hc_{norm,down,up}
            if !cfg.tie_word_embeddings {
                est_total += est_gguf_q4(&w, "output.weight");
                tensor_count += 1;
            }
            est_total += est_gguf_q4(&w, "output_hc_down.weight");
            est_total += est_gguf_q4(&w, "output_hc_up.weight");
            if !cfg.ple_layers.is_empty() {
                est_total += est_gguf_rowpacked(&w, "per_layer_token_embd.weight");
                tensor_count += 1;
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
                tensor_count += 3;
                if cfg.is_recurrent(l) {
                    est_total += est_moe_trunk(&format!("{p}.attn_qkv_gate.weight"), l, TrunkKind::SlidingOrDeltaNet);
                    est_total += est_moe_trunk(&format!("{p}.ssm_out.weight"), l, TrunkKind::SlidingOrDeltaNet);
                    tensor_count += 7;
                } else {
                    est_total += est_moe_trunk(&format!("{p}.attn_q.weight"), l, TrunkKind::FullAttnQk);
                    est_total += est_moe_trunk(&format!("{p}.attn_k.weight"), l, TrunkKind::FullAttnQk);
                    est_total += est_moe_trunk(&format!("{p}.attn_v.weight"), l, TrunkKind::FullAttnVo);
                    est_total += est_moe_trunk(&format!("{p}.attn_output.weight"), l, TrunkKind::FullAttnVo);
                    tensor_count += 6;
                }
                est_total += est_gguf_q4(&w, &format!("{p}.hc_ffn_down_inject.weight"));
                est_total += est_gguf_q4(&w, &format!("{p}.hc_ffn_up.weight"));
                est_total += est_moe_trunk(&format!("{p}.ffn_gate_shexp.weight"), l, TrunkKind::SharedExpert);
                est_total += est_moe_trunk(&format!("{p}.ffn_up_shexp.weight"), l, TrunkKind::SharedExpert);
                est_total += est_moe_trunk(&format!("{p}.ffn_down_shexp.weight"), l, TrunkKind::SharedExpert);
                tensor_count += 8; // hc_ffn(3) + gate_inp(2) + shexp(3)
                if cfg.has_ple(l) {
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_key.weight"));
                    est_total += est_gguf_q4(&w, &format!("{p}.ple_value.weight"));
                    tensor_count += 6;
                }
                if let Some(budget) = opts.moe_mixed_budget {
                    let uniform_q2g32 =
                        (cfg.num_experts as u64) * (ExpertDType::Q2G32.record_bytes(hs, moe_inter) as u64);
                    est_total += ((uniform_q2g32 as f64) * budget).round() as u64;
                    tensor_count += 3; // upper bound: exps_q2g64 + exps_q3g32 + exps_map
                } else {
                    est_total += (cfg.num_experts as u64) * (exp_stride as u64);
                    tensor_count += 1;
                }
            }
            Ok(PackPlanEstimate {
                arch,
                arch_id: ArchId::QwenMoE,
                config_bytes: cfg.to_json_bytes(),
                tokenizer_bytes: tok_bin.len(),
                planned_tensor_count: tensor_count,
                estimated_payload_bytes: est_total,
                skipped,
            })
        }
        other => Err(PackError::Format(format!(
            "estimate_pack_plan supports Qwen35 and Qwen4Moe (got {other:?})"
        ))),
    }
}
