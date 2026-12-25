use std::collections::HashMap;
use std::path::Path;

use crate::config::{Qwen4MoeConfig, Qwen35Config};
use crate::dspark::DSparkConfig;
use crate::json::{JsonValue, parse_json};
use crate::mtp::MtpDrafterCost;
use crate::mtp_weights::{
    SafetensorDtype, SafetensorsFile, decode_raw_f32_row, q8_g32_scales_offset,
    q8_g32_total_bytes, quantize_row_q8_g32,
};
use crate::quant::{
    q4_g32_scales_offset, q4_g32_total_bytes, quantize_row_q4_g32, quantize_row_q4_g32_mse,
};

pub const LFM3_DFLASH2_DEFAULT_MASK_TOKEN_ID: u32 = 124_893;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashVariant {
    Lfm3DFlash2,
    RadixArkDFlash2,
    SpeculatorsDFlash2,
    SpeculatorsDFlashV1,
}

impl DFlashVariant {
    #[inline]
    pub const fn is_v2(self) -> bool {
        !matches!(self, Self::SpeculatorsDFlashV1)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lfm3DFlash2 => "lfm3_dflash2",
            Self::RadixArkDFlash2 => "radixark_dflash2",
            Self::SpeculatorsDFlash2 => "speculators_dflash2",
            Self::SpeculatorsDFlashV1 => "speculators_dflash_v1",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlashConvConfig {
    pub kernel_size: usize,
    pub group_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlashSelectorConfig {
    pub rank: usize,
    pub top_k: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DFlashConfig {
    pub variant: DFlashVariant,
    pub architecture: String,
    pub verifier_architecture: Option<String>,
    pub vocab_size: usize,
    pub draft_vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_is_neox_style: bool,
    pub sliding_window: Option<usize>,
    pub block_causal: bool,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: Option<usize>,
    pub conv: Option<DFlashConvConfig>,
    pub selector: Option<DFlashSelectorConfig>,
    pub eos_token_ids: Vec<u32>,
}

fn detect_variant(root: &JsonValue) -> Option<DFlashVariant> {
    let archs = root.get("architectures").and_then(|v| v.as_arr());
    let has_arch = |target: &str| {
        archs.is_some_and(|a| a.iter().filter_map(|v| v.as_str()).any(|s| s == target))
    };
    let spec_type = root.get("speculators_model_type").and_then(|v| v.as_str());

    if has_arch("DFlash2DraftLfm3") {
        return Some(DFlashVariant::Lfm3DFlash2);
    }
    if has_arch("DFlash2DraftModel") {
        if spec_type == Some("dflash2") || root.get("transformer_layer_config").is_some() {
            return Some(DFlashVariant::SpeculatorsDFlash2);
        }
        if root.get("dflash_config").is_some() {
            return Some(DFlashVariant::RadixArkDFlash2);
        }
        return None;
    }
    if has_arch("DFlashDraftModel") {
        return Some(DFlashVariant::SpeculatorsDFlashV1);
    }
    match spec_type {
        Some("dflash2") => Some(DFlashVariant::SpeculatorsDFlash2),
        Some("dflash") => Some(DFlashVariant::SpeculatorsDFlashV1),
        _ => {
            if root.get("model_type").and_then(|v| v.as_str()) == Some("lfm3_dflash2_draft") {
                Some(DFlashVariant::Lfm3DFlash2)
            } else {
                None
            }
        }
    }
}

fn check_no_true_flag(node: &JsonValue, key: &str) -> Result<(), String> {
    if node.get(key).and_then(|v| v.as_bool()) == Some(true) {
        return Err(format!("DFlash unsupported {key}=true"));
    }
    Ok(())
}

impl DFlashConfig {
    pub fn is_dflash_json(bytes: &[u8]) -> bool {
        if DSparkConfig::is_dspark_json(bytes) {
            return false;
        }
        let Ok(root) = parse_json(bytes) else {
            return false;
        };
        detect_variant(&root).is_some()
    }

    pub fn is_dflash_dir(dir: &Path) -> bool {
        let cfg_path = dir.join("config.json");
        let Ok(bytes) = std::fs::read(&cfg_path) else {
            return false;
        };
        Self::is_dflash_json(&bytes)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        if DSparkConfig::is_dspark_json(bytes) {
            return Err("config.json is a DSpark draft model, not DFlash/DFlash2".into());
        }
        let root = parse_json(bytes)?;
        let variant = detect_variant(&root)
            .ok_or_else(|| "config.json is not a supported DFlash/DFlash2 draft model".to_string())?;

        let tc = match variant {
            DFlashVariant::SpeculatorsDFlash2 | DFlashVariant::SpeculatorsDFlashV1 => {
                root.get("transformer_layer_config").unwrap_or(&root)
            }
            DFlashVariant::Lfm3DFlash2 | DFlashVariant::RadixArkDFlash2 => &root,
        };
        let df = root.get("dflash_config");

        let architecture = root
            .get("architectures")
            .and_then(|v| v.as_arr())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let verifier_architecture = root
            .get("speculators_config")
            .and_then(|s| s.get("verifier"))
            .and_then(|v| v.get("architectures"))
            .and_then(|a| a.as_arr())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        if let Some(act) = tc.get("hidden_act").and_then(|v| v.as_str())
            && act != "silu"
        {
            return Err(format!("DFlash unsupported hidden_act '{act}' (expected 'silu')"));
        }
        check_no_true_flag(tc, "attention_bias")?;
        check_no_true_flag(tc, "mlp_bias")?;
        check_no_true_flag(tc, "use_gemma_norm")?;
        check_no_true_flag(tc, "attention_sink_bias")?;
        check_no_true_flag(&root, "has_embed_tokens")?;
        check_no_true_flag(&root, "sample_from_anchor")?;
        if let Some(d) = df {
            check_no_true_flag(d, "attention_sink_bias")?;
            if let Some(am) = d.get("attention_mode").and_then(|v| v.as_str())
                && am != "gqa"
            {
                return Err(format!("DFlash unsupported attention_mode '{am}' (expected 'gqa')"));
            }
            if let Some(om) = d.get("output_multiplier").and_then(|v| v.as_f64())
                && (om - 1.0).abs() > 1e-6
            {
                return Err(format!("DFlash unsupported output_multiplier={om} (expected 1.0)"));
            }
            if let Some(sc) = d.get("final_logit_softcapping").and_then(|v| v.as_f64())
                && sc != 0.0
            {
                return Err(format!("DFlash unsupported final_logit_softcapping={sc}"));
            }
            if let Some(avs) = d.get("attention_value_scale").and_then(|v| v.as_f64())
                && (avs - 1.0).abs() > 1e-6
            {
                return Err(format!("DFlash unsupported attention_value_scale={avs}"));
            }
        }

        let req_tc_u = |k: &str| -> Result<usize, String> {
            tc.get(k)
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("DFlash config missing integer field '{k}'"))
        };

        let vocab_size = req_tc_u("vocab_size")?;
        let draft_vocab_size = root
            .get("draft_vocab_size")
            .and_then(|v| v.as_usize())
            .or_else(|| tc.get("draft_vocab_size").and_then(|v| v.as_usize()))
            .unwrap_or(vocab_size);
        let hidden_size = req_tc_u("hidden_size")?;
        if let Some(ths) = root.get("target_hidden_size").and_then(|v| v.as_usize())
            && ths != hidden_size
        {
            return Err(format!(
                "DFlash unsupported target_hidden_size ({ths}) != hidden_size ({hidden_size})"
            ));
        }
        let intermediate_size = req_tc_u("intermediate_size")?;
        let num_hidden_layers = req_tc_u("num_hidden_layers")?;
        let num_attention_heads = req_tc_u("num_attention_heads")?;
        let num_key_value_heads = req_tc_u("num_key_value_heads")?;
        let head_dim = req_tc_u("head_dim")?;

        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .or_else(|| tc.get("norm_eps").and_then(|v| v.as_f64()))
            .or_else(|| root.get("rms_norm_eps").and_then(|v| v.as_f64()))
            .or_else(|| root.get("norm_eps").and_then(|v| v.as_f64()))
            .map(|x| x as f32)
            .ok_or_else(|| "DFlash config missing rms_norm_eps / norm_eps".to_string())?;

        let rope_params = tc.get("rope_parameters");
        let rope_scaling = tc.get("rope_scaling");
        for node in [rope_params, rope_scaling].into_iter().flatten() {
            if let Some(rt) = node
                .get("rope_type")
                .or_else(|| node.get("type"))
                .and_then(|v| v.as_str())
                && rt != "default"
            {
                return Err(format!("DFlash unsupported rope_type '{rt}'"));
            }
            if node.get("use_fope").and_then(|v| v.as_bool()) == Some(true) {
                return Err("DFlash unsupported use_fope=true".into());
            }
            if let Some(prf) = node.get("partial_rotary_factor").and_then(|v| v.as_f64())
                && (prf - 1.0).abs() > 1e-6
            {
                return Err(format!(
                    "DFlash unsupported partial_rotary_factor={prf} (expected 1.0)"
                ));
            }
        }
        if let Some(prf) = tc.get("partial_rotary_factor").and_then(|v| v.as_f64())
            && (prf - 1.0).abs() > 1e-6
        {
            return Err(format!(
                "DFlash unsupported partial_rotary_factor={prf} (expected 1.0)"
            ));
        }

        let rope_theta = tc
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                rope_params
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .or_else(|| {
                rope_scaling
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .map(|x| x as f32)
            .ok_or_else(|| "DFlash config missing rope_theta".to_string())?;

        let rope_is_neox_style = root
            .get("rope_is_neox_style")
            .and_then(|v| v.as_bool())
            .or_else(|| tc.get("rope_is_neox_style").and_then(|v| v.as_bool()))
            .or_else(|| tc.get("is_neox_style").and_then(|v| v.as_bool()))
            .unwrap_or(variant != DFlashVariant::Lfm3DFlash2);

        let mut layer_has_sliding = false;
        if let Some(lt) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            if lt.len() != num_hidden_layers {
                return Err(format!(
                    "DFlash layer_types len ({}) != num_hidden_layers ({num_hidden_layers})",
                    lt.len()
                ));
            }
            let first = lt.first().and_then(|v| v.as_str()).unwrap_or("");
            for (i, item) in lt.iter().enumerate() {
                let s = item.as_str().unwrap_or("");
                if s != "full_attention" && s != "sliding_attention" {
                    return Err(format!(
                        "DFlash unsupported layer_types[{i}] = {s:?}"
                    ));
                }
                if s != first {
                    return Err(format!(
                        "DFlash mixed layer_types ({first} and {s}) are not supported"
                    ));
                }
            }
            layer_has_sliding = first == "sliding_attention";
        }
        let use_sw = tc.get("use_sliding_window").and_then(|v| v.as_bool());
        let sw_val = tc.get("sliding_window").and_then(|v| v.as_usize());
        let sliding_window = if layer_has_sliding || use_sw == Some(true) {
            let w = sw_val.ok_or_else(|| {
                "DFlash sliding attention enabled but sliding_window missing".to_string()
            })?;
            if w == 0 {
                return Err("DFlash sliding_window must be > 0".into());
            }
            Some(w)
        } else {
            None
        };
        let block_causal = if let Some(c) = root.get("is_causal").and_then(|v| v.as_bool()) {
            c
        } else if let Some(c) = df.and_then(|d| d.get("causal")).and_then(|v| v.as_bool()) {
            c
        } else if let Some(nc) = root
            .get("sliding_window_non_causal")
            .and_then(|v| v.as_bool())
            && sliding_window.is_some()
        {
            !nc
        } else {
            sliding_window.is_some()
        };

        let block_size = root
            .get("block_size")
            .and_then(|v| v.as_usize())
            .or_else(|| df.and_then(|d| d.get("block_size")).and_then(|v| v.as_usize()))
            .ok_or_else(|| "DFlash config missing block_size".to_string())?;
        if let Some(va) = root.get("verified_anchor_tokens").and_then(|v| v.as_usize())
            && va != 1
        {
            return Err(format!(
                "DFlash unsupported verified_anchor_tokens={va} (expected 1)"
            ));
        }
        if let Some(pt) = root.get("prediction_tokens").and_then(|v| v.as_usize())
            && pt + 1 != block_size
        {
            return Err(format!(
                "DFlash prediction_tokens ({pt}) + 1 != block_size ({block_size})"
            ));
        }

        let mask_token_id = root
            .get("mask_token_id")
            .and_then(|v| v.as_usize())
            .or_else(|| {
                df.and_then(|d| d.get("mask_token_id"))
                    .and_then(|v| v.as_usize())
            })
            .or_else(|| {
                if variant == DFlashVariant::Lfm3DFlash2 {
                    Some(LFM3_DFLASH2_DEFAULT_MASK_TOKEN_ID as usize)
                } else {
                    None
                }
            })
            .ok_or_else(|| "DFlash config missing mask_token_id".to_string())?;

        let target_layer_arr = root
            .get("target_layer_ids")
            .and_then(|v| v.as_arr())
            .or_else(|| {
                df.and_then(|d| d.get("target_layer_ids"))
                    .and_then(|v| v.as_arr())
            })
            .or_else(|| {
                root.get("aux_hidden_state_layer_ids")
                    .and_then(|v| v.as_arr())
            })
            .ok_or_else(|| "DFlash config missing target_layer_ids".to_string())?;
        let mut target_layer_ids = Vec::with_capacity(target_layer_arr.len());
        for item in target_layer_arr {
            let id = item
                .as_usize()
                .ok_or_else(|| "DFlash target_layer_ids entry is not an unsigned integer".to_string())?;
            target_layer_ids.push(id);
        }

        let num_target_layers = root
            .get("num_target_layers")
            .and_then(|v| v.as_usize())
            .or_else(|| {
                df.and_then(|d| d.get("num_target_layers"))
                    .and_then(|v| v.as_usize())
            });

        let (conv, selector) = if variant.is_v2() {
            let kernel_size = root
                .get("conv_kernel_size")
                .and_then(|v| v.as_usize())
                .or_else(|| {
                    df.and_then(|d| d.get("conv_kernel_size"))
                        .and_then(|v| v.as_usize())
                })
                .ok_or_else(|| "DFlash2 config missing conv_kernel_size".to_string())?;
            let group_size = root
                .get("conv_group_size")
                .and_then(|v| v.as_usize())
                .or_else(|| {
                    df.and_then(|d| d.get("conv_group_size"))
                        .and_then(|v| v.as_usize())
                })
                .ok_or_else(|| "DFlash2 config missing conv_group_size".to_string())?;
            if kernel_size != 2 {
                return Err(format!(
                    "DFlash2 unsupported conv_kernel_size={kernel_size} (expected 2)"
                ));
            }
            if group_size == 0 || !hidden_size.is_multiple_of(group_size) {
                return Err(format!(
                    "DFlash2 invalid conv_group_size={group_size} for hidden_size={hidden_size}"
                ));
            }
            let rank = root
                .get("selector_rank")
                .and_then(|v| v.as_usize())
                .or_else(|| {
                    df.and_then(|d| d.get("selector_rank"))
                        .and_then(|v| v.as_usize())
                })
                .ok_or_else(|| "DFlash2 config missing selector_rank".to_string())?;
            let top_k = root
                .get("selector_top_k")
                .and_then(|v| v.as_usize())
                .or_else(|| {
                    df.and_then(|d| d.get("selector_top_k"))
                        .and_then(|v| v.as_usize())
                })
                .ok_or_else(|| "DFlash2 config missing selector_top_k".to_string())?;
            if rank == 0 || top_k == 0 || top_k > draft_vocab_size {
                return Err(format!(
                    "DFlash2 invalid selector config: rank={rank}, top_k={top_k}, draft_vocab_size={draft_vocab_size}"
                ));
            }
            (
                Some(DFlashConvConfig {
                    kernel_size,
                    group_size,
                }),
                Some(DFlashSelectorConfig { rank, top_k }),
            )
        } else {
            if root.get("conv_kernel_size").is_some() || root.get("selector_rank").is_some() {
                return Err("DFlash v1 config unexpectedly defines conv or selector fields".into());
            }
            (None, None)
        };

        let mut eos_token_ids = Vec::new();
        for eos in [root.get("eos_token_id"), tc.get("eos_token_id")]
            .into_iter()
            .flatten()
        {
            if let Some(id) = eos.as_usize() {
                if !eos_token_ids.contains(&(id as u32)) {
                    eos_token_ids.push(id as u32);
                }
            } else if let Some(arr) = eos.as_arr() {
                for item in arr {
                    if let Some(id) = item.as_usize()
                        && !eos_token_ids.contains(&(id as u32))
                    {
                        eos_token_ids.push(id as u32);
                    }
                }
            }
        }

        if vocab_size == 0
            || draft_vocab_size == 0
            || draft_vocab_size > vocab_size
            || hidden_size == 0
            || intermediate_size == 0
            || num_hidden_layers == 0
        {
            return Err("DFlash config has invalid zero or out-of-range dimension".into());
        }
        if num_attention_heads == 0
            || num_key_value_heads == 0
            || !num_attention_heads.is_multiple_of(num_key_value_heads)
        {
            return Err(format!(
                "DFlash invalid head counts: num_attention_heads={num_attention_heads}, num_key_value_heads={num_key_value_heads}"
            ));
        }
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(format!(
                "DFlash head_dim ({head_dim}) must be a positive even integer"
            ));
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(format!("DFlash invalid rms_norm_eps={rms_norm_eps}"));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!("DFlash invalid rope_theta={rope_theta}"));
        }
        if block_size < 2 {
            return Err(format!("DFlash block_size ({block_size}) must be >= 2"));
        }
        if mask_token_id >= vocab_size {
            return Err(format!(
                "DFlash mask_token_id ({mask_token_id}) >= vocab_size ({vocab_size})"
            ));
        }
        if target_layer_ids.is_empty() {
            return Err("DFlash target_layer_ids must not be empty".into());
        }
        for w in target_layer_ids.windows(2) {
            if w[0] >= w[1] {
                return Err(format!(
                    "DFlash target_layer_ids must be strictly increasing, got {:?}",
                    target_layer_ids
                ));
            }
        }
        if let Some(nt) = num_target_layers
            && let Some(&max_id) = target_layer_ids.last()
            && max_id >= nt
        {
            return Err(format!(
                "DFlash target_layer_ids max ({max_id}) >= num_target_layers ({nt})"
            ));
        }

        Ok(Self {
            variant,
            architecture,
            verifier_architecture,
            vocab_size,
            draft_vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_is_neox_style,
            sliding_window,
            block_causal,
            block_size,
            mask_token_id: mask_token_id as u32,
            target_layer_ids,
            num_target_layers,
            conv,
            selector,
            eos_token_ids,
        })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        Self::from_json_bytes(&bytes)
    }

    #[inline]
    pub fn aux_dim(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }

    #[inline]
    pub fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    #[inline]
    pub fn has_reduced_vocab(&self) -> bool {
        self.draft_vocab_size < self.vocab_size
    }

    #[inline]
    pub fn conv_groups(&self) -> usize {
        self.conv
            .map_or(0, |c| self.hidden_size / c.group_size)
    }

    #[inline]
    pub fn conv_proj_rows(&self) -> usize {
        self.conv
            .map_or(0, |c| 2 * c.kernel_size * (self.hidden_size / c.group_size))
    }

    pub fn tap_input_layers(&self) -> Vec<usize> {
        match self.variant {
            DFlashVariant::Lfm3DFlash2 | DFlashVariant::RadixArkDFlash2 => {
                self.target_layer_ids.iter().map(|&i| i + 1).collect()
            }
            DFlashVariant::SpeculatorsDFlash2 | DFlashVariant::SpeculatorsDFlashV1 => {
                self.target_layer_ids.clone()
            }
        }
    }

    pub fn tap_after_layers(&self) -> Result<Vec<usize>, String> {
        let inputs = self.tap_input_layers();
        let mut out = Vec::with_capacity(inputs.len());
        for layer in inputs {
            let after = layer.checked_sub(1).ok_or_else(|| {
                format!(
                    "DFlash ({}) taps input of layer 0, which has no preceding after-layer index",
                    self.variant.as_str()
                )
            })?;
            out.push(after);
        }
        Ok(out)
    }

    pub fn validate_against_target(&self, target: &Qwen35Config) -> Result<(), String> {
        if let Some(va) = self.verifier_architecture.as_deref()
            && va.contains("Qwen4Moe")
        {
            return Err(format!(
                "DFlash draft model targets {va}, not a dense/Qwen35 target"
            ));
        }
        if self.vocab_size != target.vocab_size {
            return Err(format!(
                "DFlash draft model mismatch: vocab_size {} != target vocab_size {}",
                self.vocab_size, target.vocab_size
            ));
        }
        if self.hidden_size != target.hidden_size {
            return Err(format!(
                "DFlash draft model mismatch: hidden_size {} != target hidden_size {}",
                self.hidden_size, target.hidden_size
            ));
        }
        if let Some(nt) = self.num_target_layers
            && nt != target.num_hidden_layers
        {
            return Err(format!(
                "DFlash draft model mismatch: num_target_layers {} != target num_hidden_layers {}",
                nt, target.num_hidden_layers
            ));
        }
        if let Some(&max_id) = self.target_layer_ids.last()
            && max_id >= target.num_hidden_layers
        {
            return Err(format!(
                "DFlash draft model mismatch: target_layer_ids max {max_id} >= target num_hidden_layers {}",
                target.num_hidden_layers
            ));
        }
        if (self.rms_norm_eps - target.rms_norm_eps).abs() > 1e-6 * target.rms_norm_eps.max(1e-5) {
            return Err(format!(
                "DFlash draft model mismatch: rms_norm_eps {} != target rms_norm_eps {}",
                self.rms_norm_eps, target.rms_norm_eps
            ));
        }
        let target_theta = if target.rotary_dim > 0 && target.rotary_dim < target.head_dim {
            let unfold = target.head_dim as f64 / target.rotary_dim as f64;
            (target.rope_theta as f64).powf(unfold) as f32
        } else {
            target.rope_theta
        };
        if (self.rope_theta - target_theta).abs() > 1e-3 * target_theta.max(1.0) {
            return Err(format!(
                "DFlash draft model mismatch: rope_theta {} != target rope_theta {}",
                self.rope_theta, target_theta
            ));
        }
        match self.variant {
            DFlashVariant::Lfm3DFlash2 => {
                if target.conv_mix.is_none() {
                    return Err(
                        "DFlash2 LFM3 draft model requires an LFM target (target has no conv_mix)"
                            .into(),
                    );
                }
            }
            DFlashVariant::SpeculatorsDFlashV1 => {
                if let Some(va) = self.verifier_architecture.as_deref()
                    && va.contains("Granite")
                {
                    if target.conv_mix.is_some() {
                        return Err(
                            "DFlash Granite draft model cannot pair with a conv_mix (LFM) target"
                                .into(),
                        );
                    }
                    if target.full_attention_interval != 1 {
                        return Err(
                            "DFlash Granite draft model cannot pair with a DeltaNet Qwen3.5 target"
                                .into(),
                        );
                    }
                }
            }
            DFlashVariant::RadixArkDFlash2 | DFlashVariant::SpeculatorsDFlash2 => {
                if target.conv_mix.is_some() {
                    return Err(
                        "DFlash2 Qwen draft model cannot pair with a conv_mix (LFM) target".into(),
                    );
                }
            }
        }
        for &eos in &self.eos_token_ids {
            if !target.eos_token_ids.is_empty() && !target.eos_token_ids.contains(&eos) {
                return Err(format!(
                    "DFlash draft model mismatch: draft eos_token_id {eos} not in target eos_token_ids {:?}",
                    target.eos_token_ids
                ));
            }
        }
        Ok(())
    }

    pub fn validate_against_qwen4_moe(&self, target: &Qwen4MoeConfig) -> Result<(), String> {
        if self.variant == DFlashVariant::Lfm3DFlash2 {
            return Err("DFlash2 LFM3 draft model cannot pair with a Qwen4 MoE target".into());
        }
        if let Some(va) = self.verifier_architecture.as_deref()
            && !va.contains("Qwen4")
        {
            return Err(format!(
                "DFlash draft model targets {va}, not Qwen4 MoE"
            ));
        }
        if self.vocab_size != target.vocab_size {
            return Err(format!(
                "DFlash draft model mismatch: vocab_size {} != Qwen4 target vocab_size {}",
                self.vocab_size, target.vocab_size
            ));
        }
        if self.hidden_size != target.hidden_size {
            return Err(format!(
                "DFlash draft model mismatch: hidden_size {} != Qwen4 target hidden_size {}",
                self.hidden_size, target.hidden_size
            ));
        }
        if let Some(nt) = self.num_target_layers
            && nt != target.num_hidden_layers
        {
            return Err(format!(
                "DFlash draft model mismatch: num_target_layers {} != Qwen4 target num_hidden_layers {}",
                nt, target.num_hidden_layers
            ));
        }
        if let Some(&max_id) = self.target_layer_ids.last()
            && max_id >= target.num_hidden_layers
        {
            return Err(format!(
                "DFlash draft model mismatch: target_layer_ids max {max_id} >= Qwen4 target num_hidden_layers {}",
                target.num_hidden_layers
            ));
        }
        if (self.rms_norm_eps - target.rms_norm_eps).abs() > 1e-6 * target.rms_norm_eps.max(1e-5) {
            return Err(format!(
                "DFlash draft model mismatch: rms_norm_eps {} != Qwen4 target rms_norm_eps {}",
                self.rms_norm_eps, target.rms_norm_eps
            ));
        }
        if (self.rope_theta - target.rope_theta).abs() > 1e-3 * target.rope_theta.max(1.0) {
            return Err(format!(
                "DFlash draft model mismatch: rope_theta {} != Qwen4 target rope_theta {}",
                self.rope_theta, target.rope_theta
            ));
        }
        for &eos in &self.eos_token_ids {
            if !target.eos_token_ids.is_empty() && !target.eos_token_ids.contains(&eos) {
                return Err(format!(
                    "DFlash draft model mismatch: draft eos_token_id {eos} not in Qwen4 target eos_token_ids {:?}",
                    target.eos_token_ids
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DFlashTensor {
    Fc,
    HiddenNorm,
    Norm,
    DraftLmHead,
    LayerInputNorm(usize),
    LayerPostAttnNorm(usize),
    LayerQProj(usize),
    LayerKProj(usize),
    LayerVProj(usize),
    LayerOProj(usize),
    LayerQNorm(usize),
    LayerKNorm(usize),
    LayerGateProj(usize),
    LayerUpProj(usize),
    LayerDownProj(usize),
    LayerAttnConvBase(usize),
    LayerAttnConvProj(usize),
    LayerMlpConvBase(usize),
    LayerMlpConvProj(usize),
    SelectorHiddenProj,
    SelectorPredCodebook,
    SelectorSuccCodebook,
}

impl DFlashTensor {
    pub fn candidate_names(self, variant: DFlashVariant) -> Vec<String> {
        match variant {
            DFlashVariant::Lfm3DFlash2 => vec![match self {
                Self::Fc => "fc.weight".into(),
                Self::HiddenNorm => "hidden_norm.weight".into(),
                Self::Norm => "norm.weight".into(),
                Self::DraftLmHead => "lm_head.weight".into(),
                Self::LayerInputNorm(l) => format!("layers.{l}.input_layernorm.weight"),
                Self::LayerPostAttnNorm(l) => format!("layers.{l}.post_attention_layernorm.weight"),
                Self::LayerQProj(l) => format!("layers.{l}.self_attn.q_proj.weight"),
                Self::LayerKProj(l) => format!("layers.{l}.self_attn.k_proj.weight"),
                Self::LayerVProj(l) => format!("layers.{l}.self_attn.v_proj.weight"),
                Self::LayerOProj(l) => format!("layers.{l}.self_attn.out_proj.weight"),
                Self::LayerQNorm(l) => format!("layers.{l}.self_attn.q_layernorm.weight"),
                Self::LayerKNorm(l) => format!("layers.{l}.self_attn.k_layernorm.weight"),
                Self::LayerGateProj(l) => format!("layers.{l}.mlp.w1.weight"),
                Self::LayerUpProj(l) => format!("layers.{l}.mlp.w3.weight"),
                Self::LayerDownProj(l) => format!("layers.{l}.mlp.w2.weight"),
                Self::LayerAttnConvBase(l) => format!("layers.{l}.attention_conv.base_kernel"),
                Self::LayerAttnConvProj(l) => {
                    format!("layers.{l}.attention_conv.kernel_projection.weight")
                }
                Self::LayerMlpConvBase(l) => format!("layers.{l}.mlp_conv.base_kernel"),
                Self::LayerMlpConvProj(l) => {
                    format!("layers.{l}.mlp_conv.kernel_projection.weight")
                }
                Self::SelectorHiddenProj => "candidate_selector.hidden_projection.weight".into(),
                Self::SelectorPredCodebook => "candidate_selector.predecessor_codebook".into(),
                Self::SelectorSuccCodebook => "candidate_selector.successor_codebook".into(),
            }],
            DFlashVariant::RadixArkDFlash2
            | DFlashVariant::SpeculatorsDFlash2
            | DFlashVariant::SpeculatorsDFlashV1 => {
                let stems: Vec<String> = match self {
                    Self::Fc => vec!["fc.weight".into(), "model.fc.weight".into()],
                    Self::HiddenNorm => {
                        vec!["hidden_norm.weight".into(), "model.hidden_norm.weight".into()]
                    }
                    Self::Norm => vec!["norm.weight".into(), "model.norm.weight".into()],
                    Self::DraftLmHead => vec!["lm_head.weight".into(), "draft_lm_head.weight".into()],
                    Self::LayerInputNorm(l) => vec![
                        format!("layers.{l}.input_layernorm.weight"),
                        format!("model.layers.{l}.input_layernorm.weight"),
                    ],
                    Self::LayerPostAttnNorm(l) => vec![
                        format!("layers.{l}.post_attention_layernorm.weight"),
                        format!("model.layers.{l}.post_attention_layernorm.weight"),
                    ],
                    Self::LayerQProj(l) => vec![
                        format!("layers.{l}.self_attn.q_proj.weight"),
                        format!("model.layers.{l}.self_attn.q_proj.weight"),
                    ],
                    Self::LayerKProj(l) => vec![
                        format!("layers.{l}.self_attn.k_proj.weight"),
                        format!("model.layers.{l}.self_attn.k_proj.weight"),
                    ],
                    Self::LayerVProj(l) => vec![
                        format!("layers.{l}.self_attn.v_proj.weight"),
                        format!("model.layers.{l}.self_attn.v_proj.weight"),
                    ],
                    Self::LayerOProj(l) => vec![
                        format!("layers.{l}.self_attn.o_proj.weight"),
                        format!("model.layers.{l}.self_attn.o_proj.weight"),
                    ],
                    Self::LayerQNorm(l) => vec![
                        format!("layers.{l}.self_attn.q_norm.weight"),
                        format!("model.layers.{l}.self_attn.q_norm.weight"),
                    ],
                    Self::LayerKNorm(l) => vec![
                        format!("layers.{l}.self_attn.k_norm.weight"),
                        format!("model.layers.{l}.self_attn.k_norm.weight"),
                    ],
                    Self::LayerGateProj(l) => vec![
                        format!("layers.{l}.mlp.gate_proj.weight"),
                        format!("model.layers.{l}.mlp.gate_proj.weight"),
                    ],
                    Self::LayerUpProj(l) => vec![
                        format!("layers.{l}.mlp.up_proj.weight"),
                        format!("model.layers.{l}.mlp.up_proj.weight"),
                    ],
                    Self::LayerDownProj(l) => vec![
                        format!("layers.{l}.mlp.down_proj.weight"),
                        format!("model.layers.{l}.mlp.down_proj.weight"),
                    ],
                    Self::LayerAttnConvBase(l) => vec![
                        format!("layers.{l}.attention_conv.base_kernel"),
                        format!("model.layers.{l}.attention_conv.base_kernel"),
                        format!("layers.{l}.attn_conv.base_kernel"),
                        format!("model.layers.{l}.attn_conv.base_kernel"),
                    ],
                    Self::LayerAttnConvProj(l) => vec![
                        format!("layers.{l}.attention_conv.kernel_projection.weight"),
                        format!("model.layers.{l}.attention_conv.kernel_projection.weight"),
                        format!("layers.{l}.attn_conv.kernel_projection.weight"),
                        format!("model.layers.{l}.attn_conv.kernel_projection.weight"),
                    ],
                    Self::LayerMlpConvBase(l) => vec![
                        format!("layers.{l}.mlp_conv.base_kernel"),
                        format!("model.layers.{l}.mlp_conv.base_kernel"),
                    ],
                    Self::LayerMlpConvProj(l) => vec![
                        format!("layers.{l}.mlp_conv.kernel_projection.weight"),
                        format!("model.layers.{l}.mlp_conv.kernel_projection.weight"),
                    ],
                    Self::SelectorHiddenProj => vec![
                        "candidate_selector.hidden_projection.weight".into(),
                        "model.candidate_selector.hidden_projection.weight".into(),
                        "selector.hidden_projection.weight".into(),
                    ],
                    Self::SelectorPredCodebook => vec![
                        "candidate_selector.predecessor_codebook".into(),
                        "candidate_selector.predecessor_codebook.weight".into(),
                        "model.candidate_selector.predecessor_codebook".into(),
                        "model.candidate_selector.predecessor_codebook.weight".into(),
                        "selector.predecessor_codebook".into(),
                        "selector.predecessor_codebook.weight".into(),
                    ],
                    Self::SelectorSuccCodebook => vec![
                        "candidate_selector.successor_codebook".into(),
                        "candidate_selector.successor_codebook.weight".into(),
                        "model.candidate_selector.successor_codebook".into(),
                        "model.candidate_selector.successor_codebook.weight".into(),
                        "selector.successor_codebook".into(),
                        "selector.successor_codebook.weight".into(),
                    ],
                };
                stems
            }
        }
    }

    pub fn expected_shape(self, cfg: &DFlashConfig) -> Vec<usize> {
        let hs = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        match self {
            Self::Fc => vec![hs, cfg.aux_dim()],
            Self::HiddenNorm | Self::Norm | Self::LayerInputNorm(_) | Self::LayerPostAttnNorm(_) => {
                vec![hs]
            }
            Self::DraftLmHead => vec![cfg.draft_vocab_size, hs],
            Self::LayerQProj(_) => vec![q_dim, hs],
            Self::LayerKProj(_) | Self::LayerVProj(_) => vec![kv_dim, hs],
            Self::LayerOProj(_) => vec![hs, q_dim],
            Self::LayerQNorm(_) | Self::LayerKNorm(_) => vec![cfg.head_dim],
            Self::LayerGateProj(_) | Self::LayerUpProj(_) => vec![inter, hs],
            Self::LayerDownProj(_) => vec![hs, inter],
            Self::LayerAttnConvBase(_) | Self::LayerMlpConvBase(_) => {
                let k = cfg.conv.map_or(2, |c| c.kernel_size);
                vec![2, k, hs]
            }
            Self::LayerAttnConvProj(_) | Self::LayerMlpConvProj(_) => {
                vec![cfg.conv_proj_rows(), hs]
            }
            Self::SelectorHiddenProj => {
                let rank = cfg.selector.map_or(0, |s| s.rank);
                vec![rank, hs]
            }
            Self::SelectorPredCodebook => {
                let rank = cfg.selector.map_or(0, |s| s.rank);
                vec![cfg.vocab_size, rank]
            }
            Self::SelectorSuccCodebook => {
                let rank = cfg.selector.map_or(0, |s| s.rank);
                vec![cfg.draft_vocab_size, rank]
            }
        }
    }

    #[inline]
    pub fn needs_neox_reorder(self, cfg: &DFlashConfig) -> bool {
        !cfg.rope_is_neox_style
            && matches!(
                self,
                Self::LayerQProj(_)
                    | Self::LayerKProj(_)
                    | Self::LayerQNorm(_)
                    | Self::LayerKNorm(_)
            )
    }

    pub fn required_for_config(cfg: &DFlashConfig) -> Vec<Self> {
        let mut out = Vec::new();
        out.push(Self::Fc);
        out.push(Self::HiddenNorm);
        out.push(Self::Norm);
        for l in 0..cfg.num_hidden_layers {
            out.push(Self::LayerInputNorm(l));
            out.push(Self::LayerPostAttnNorm(l));
            out.push(Self::LayerQProj(l));
            out.push(Self::LayerKProj(l));
            out.push(Self::LayerVProj(l));
            out.push(Self::LayerOProj(l));
            out.push(Self::LayerQNorm(l));
            out.push(Self::LayerKNorm(l));
            out.push(Self::LayerGateProj(l));
            out.push(Self::LayerUpProj(l));
            out.push(Self::LayerDownProj(l));
            if cfg.conv.is_some() {
                out.push(Self::LayerAttnConvBase(l));
                out.push(Self::LayerAttnConvProj(l));
                out.push(Self::LayerMlpConvBase(l));
                out.push(Self::LayerMlpConvProj(l));
            }
        }
        if cfg.selector.is_some() {
            out.push(Self::SelectorHiddenProj);
            out.push(Self::SelectorPredCodebook);
            out.push(Self::SelectorSuccCodebook);
        }
        out
    }
}

pub struct DFlashLoader {
    cfg: DFlashConfig,
    st: SafetensorsFile,
    resolved: HashMap<DFlashTensor, String>,
    neox_perm: Vec<usize>,
    draft_to_target: Option<Vec<u32>>,
    has_draft_lm_head: bool,
}

fn decode_d2t_map(
    st: &SafetensorsFile,
    vocab_size: usize,
    draft_vocab_size: usize,
) -> Result<Option<Vec<u32>>, String> {
    if draft_vocab_size == vocab_size {
        return Ok(None);
    }
    for name in ["t2d", "model.t2d"] {
        if let Some(info) = st.tensor_info(name) {
            if info.shape.as_slice() != [vocab_size] {
                return Err(format!(
                    "DFlash tensor '{name}' shape {:?} != [{vocab_size}]",
                    info.shape
                ));
            }
            let (_, raw) = st.tensor_bytes(name)?;
            if !matches!(info.dtype, SafetensorDtype::U8 | SafetensorDtype::Bool) {
                return Err(format!(
                    "DFlash tensor '{name}' has unsupported dtype {:?}",
                    info.dtype
                ));
            }
            let mut map = Vec::with_capacity(draft_vocab_size);
            for (tid, &flag) in raw.iter().enumerate() {
                if flag != 0 {
                    map.push(tid as u32);
                }
            }
            if map.len() != draft_vocab_size {
                return Err(format!(
                    "DFlash tensor '{name}' selected {} tokens != draft_vocab_size {draft_vocab_size}",
                    map.len()
                ));
            }
            return Ok(Some(map));
        }
    }
    for name in ["d2t", "model.d2t"] {
        if let Some(info) = st.tensor_info(name) {
            if info.shape.as_slice() != [draft_vocab_size] {
                return Err(format!(
                    "DFlash tensor '{name}' shape {:?} != [{draft_vocab_size}]",
                    info.shape
                ));
            }
            let (_, raw) = st.tensor_bytes(name)?;
            let mut map = Vec::with_capacity(draft_vocab_size);
            match info.dtype {
                SafetensorDtype::I64 => {
                    for (d, ch) in raw.chunks_exact(8).enumerate() {
                        let delta = i64::from_le_bytes(ch.try_into().unwrap());
                        let tid = (d as i64)
                            .checked_add(delta)
                            .ok_or_else(|| format!("DFlash d2t overflow at {d}"))?;
                        if tid < 0 || (tid as usize) >= vocab_size {
                            return Err(format!(
                                "DFlash d2t[{d}] -> target id {tid} out of range 0..{vocab_size}"
                            ));
                        }
                        map.push(tid as u32);
                    }
                }
                SafetensorDtype::I32 => {
                    for (d, ch) in raw.chunks_exact(4).enumerate() {
                        let delta = i32::from_le_bytes(ch.try_into().unwrap()) as i64;
                        let tid = (d as i64)
                            .checked_add(delta)
                            .ok_or_else(|| format!("DFlash d2t overflow at {d}"))?;
                        if tid < 0 || (tid as usize) >= vocab_size {
                            return Err(format!(
                                "DFlash d2t[{d}] -> target id {tid} out of range 0..{vocab_size}"
                            ));
                        }
                        map.push(tid as u32);
                    }
                }
                other => {
                    return Err(format!(
                        "DFlash tensor '{name}' has unsupported dtype {other:?}"
                    ));
                }
            }
            return Ok(Some(map));
        }
    }
    for name in ["draft_to_target", "draft_vocab_ids", "dvocab"] {
        if let Some(info) = st.tensor_info(name) {
            if info.shape.as_slice() != [draft_vocab_size] {
                return Err(format!(
                    "DFlash tensor '{name}' shape {:?} != [{draft_vocab_size}]",
                    info.shape
                ));
            }
            let ids = st.read_u32_indices_ref(name)?;
            for (d, &tid) in ids.iter().enumerate() {
                if (tid as usize) >= vocab_size {
                    return Err(format!(
                        "DFlash {name}[{d}] = {tid} out of range 0..{vocab_size}"
                    ));
                }
            }
            return Ok(Some(ids));
        }
    }
    Err(format!(
        "DFlash reduced vocab ({draft_vocab_size} < {vocab_size}) requires d2t, t2d, or draft_to_target tensor"
    ))
}

impl DFlashLoader {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = DFlashConfig::from_file(dir.join("config.json"))?;
        let st_path = dir.join("model.safetensors");
        if !st_path.is_file() {
            return Err(format!(
                "DFlash draft model '{}' is missing model.safetensors",
                dir.display()
            ));
        }
        let st = SafetensorsFile::open(&st_path)?;
        Self::from_parts(cfg, st)
    }

    pub fn from_parts(cfg: DFlashConfig, st: SafetensorsFile) -> Result<Self, String> {
        let mut resolved = HashMap::new();
        for t in DFlashTensor::required_for_config(&cfg) {
            let candidates = t.candidate_names(cfg.variant);
            let picked = candidates
                .iter()
                .find(|name| st.tensor_info(name).is_some())
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "DFlash ({}) missing tensor {:?} (tried {:?})",
                        cfg.variant.as_str(),
                        t,
                        candidates
                    )
                })?;
            let shape = t.expected_shape(&cfg);
            let (info, _) = st.tensor_bytes_checked(&picked, &shape)?;
            if !matches!(
                info.dtype,
                SafetensorDtype::F32 | SafetensorDtype::BF16 | SafetensorDtype::F16
            ) {
                return Err(format!(
                    "DFlash tensor '{picked}' has unsupported dtype {:?}",
                    info.dtype
                ));
            }
            resolved.insert(t, picked);
        }

        let mut has_draft_lm_head = false;
        let head_candidates = DFlashTensor::DraftLmHead.candidate_names(cfg.variant);
        if let Some(picked) = head_candidates
            .iter()
            .find(|name| st.tensor_info(name).is_some())
            .cloned()
        {
            let shape = DFlashTensor::DraftLmHead.expected_shape(&cfg);
            let (info, _) = st.tensor_bytes_checked(&picked, &shape)?;
            if !matches!(
                info.dtype,
                SafetensorDtype::F32 | SafetensorDtype::BF16 | SafetensorDtype::F16
            ) {
                return Err(format!(
                    "DFlash tensor '{picked}' has unsupported dtype {:?}",
                    info.dtype
                ));
            }
            resolved.insert(DFlashTensor::DraftLmHead, picked);
            has_draft_lm_head = true;
        }

        let draft_to_target = decode_d2t_map(&st, cfg.vocab_size, cfg.draft_vocab_size)?;

        let neox_perm = if cfg.rope_is_neox_style {
            Vec::new()
        } else {
            DSparkConfig::non_neox_perm(cfg.head_dim)
        };

        Ok(Self {
            cfg,
            st,
            resolved,
            neox_perm,
            draft_to_target,
            has_draft_lm_head,
        })
    }

    #[inline]
    pub fn cfg(&self) -> &DFlashConfig {
        &self.cfg
    }

    #[inline]
    pub fn safetensors(&self) -> &SafetensorsFile {
        &self.st
    }

    #[inline]
    pub fn has_draft_lm_head(&self) -> bool {
        self.has_draft_lm_head
    }

    #[inline]
    pub fn draft_to_target(&self) -> Option<&[u32]> {
        self.draft_to_target.as_deref()
    }

    pub fn tensor_name(&self, tensor: DFlashTensor) -> Result<&str, String> {
        self.resolved
            .get(&tensor)
            .map(|s| s.as_str())
            .ok_or_else(|| format!("DFlash tensor {:?} not present in checkpoint", tensor))
    }

    #[inline]
    pub fn disk_bytes(&self) -> u64 {
        self.st.file_size()
    }

    #[inline]
    pub fn tensor_bytes(&self) -> u64 {
        self.st.total_tensor_bytes()
    }

    pub fn cost(&self) -> MtpDrafterCost {
        let c = &self.cfg;
        let hs = c.hidden_size as u64;
        let q_dim = (c.num_attention_heads * c.head_dim) as u64;
        let kv_dim = (c.num_key_value_heads * c.head_dim) as u64;
        let inter = c.intermediate_size as u64;
        let conv_macs = 2 * (c.conv_proj_rows() as u64) * hs;
        let per_layer_macs =
            q_dim * hs + 2 * kv_dim * hs + hs * q_dim + 3 * inter * hs + conv_macs;
        let pred_rows = c.max_draft_tokens() as u64;
        let head_macs = pred_rows * (c.draft_vocab_size as u64) * hs;
        let sel_macs = c.selector.map_or(0, |s| {
            pred_rows * (s.rank as u64) * (hs + s.top_k as u64)
        });
        let block_macs = (c.block_size as u64) * (c.num_hidden_layers as u64) * per_layer_macs
            + head_macs
            + sel_macs;
        let f32_bytes = self
            .st
            .tensor_names()
            .filter_map(|n| self.st.tensor_info(n))
            .map(|info| (info.numel() as u64) * 4)
            .sum();
        MtpDrafterCost {
            disk_bytes: self.st.file_size(),
            tensor_bytes: self.st.total_tensor_bytes(),
            f32_weight_bytes: f32_bytes,
            linear_macs_per_token: block_macs / pred_rows.max(1),
        }
    }

    #[inline]
    fn map_row(&self, tensor: DFlashTensor, logical_row: usize) -> usize {
        if tensor.needs_neox_reorder(&self.cfg) {
            let hd = self.cfg.head_dim;
            let h = logical_row / hd;
            let d = logical_row % hd;
            h * hd + self.neox_perm[d]
        } else {
            logical_row
        }
    }

    pub fn read_vector_f32(&self, tensor: DFlashTensor) -> Result<Vec<f32>, String> {
        let name = self.tensor_name(tensor)?;
        let shape = tensor.expected_shape(&self.cfg);
        let raw_v = self.st.read_f32_checked_ref(name, &shape)?;
        if tensor.needs_neox_reorder(&self.cfg) {
            let mut out = vec![0.0f32; raw_v.len()];
            for (dst_i, &src_i) in self.neox_perm.iter().enumerate() {
                out[dst_i] = raw_v[src_i];
            }
            Ok(out)
        } else {
            Ok(raw_v)
        }
    }

    pub fn read_matrix_row_f32(
        &self,
        tensor: DFlashTensor,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let name = self.tensor_name(tensor)?;
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!(
                "DFlash tensor '{name}' is not 2D (shape {:?})",
                shape
            ));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if row >= rows || dst.len() != cols {
            return Err(format!(
                "DFlash tensor '{name}' row {row} (rows={rows}) or dst len {} (cols={cols}) out of bounds",
                dst.len()
            ));
        }
        let (info, raw) = self.st.tensor_bytes_checked(name, &shape)?;
        let src_row = self.map_row(tensor, row);
        let stride = cols * info.dtype.elem_bytes();
        decode_raw_f32_row(
            info.dtype,
            &raw[src_row * stride..(src_row + 1) * stride],
            dst,
        )
        .map_err(|e| format!("DFlash tensor '{name}' row {row}: {e}"))
    }

    pub fn read_matrix_f32(&self, tensor: DFlashTensor) -> Result<Vec<f32>, String> {
        let name = self.tensor_name(tensor)?;
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!(
                "DFlash tensor '{name}' is not 2D (shape {:?})",
                shape
            ));
        }
        let (rows, cols) = (shape[0], shape[1]);
        let (info, raw) = self.st.tensor_bytes_checked(name, &shape)?;
        let stride = cols * info.dtype.elem_bytes();
        let mut out = vec![0.0f32; rows * cols];
        if !tensor.needs_neox_reorder(&self.cfg) {
            decode_raw_f32_row(info.dtype, raw, &mut out)
                .map_err(|e| format!("DFlash tensor '{name}': {e}"))?;
        } else {
            for r in 0..rows {
                let src_r = self.map_row(tensor, r);
                decode_raw_f32_row(
                    info.dtype,
                    &raw[src_r * stride..(src_r + 1) * stride],
                    &mut out[r * cols..(r + 1) * cols],
                )
                .map_err(|e| format!("DFlash tensor '{name}' row {r}: {e}"))?;
            }
        }
        Ok(out)
    }

    pub fn stream_matrix_rows_f32<F>(&self, tensor: DFlashTensor, mut f: F) -> Result<(), String>
    where
        F: FnMut(usize, &[f32]) -> Result<(), String>,
    {
        let name = self.tensor_name(tensor)?;
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!(
                "DFlash tensor '{name}' is not 2D (shape {:?})",
                shape
            ));
        }
        let (rows, cols) = (shape[0], shape[1]);
        let (info, raw) = self.st.tensor_bytes_checked(name, &shape)?;
        let stride = cols * info.dtype.elem_bytes();
        let mut row_buf = vec![0.0f32; cols];
        for r in 0..rows {
            let src_r = self.map_row(tensor, r);
            decode_raw_f32_row(
                info.dtype,
                &raw[src_r * stride..(src_r + 1) * stride],
                &mut row_buf,
            )
            .map_err(|e| format!("DFlash tensor '{name}' row {r}: {e}"))?;
            f(r, &row_buf)?;
        }
        Ok(())
    }

    pub fn quantize_matrix_q8_g32(
        &self,
        tensor: DFlashTensor,
        num_threads: usize,
    ) -> Result<(Vec<u8>, usize, usize), String> {
        let name = self.tensor_name(tensor)?;
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!(
                "DFlash tensor '{name}' is not 2D (shape {:?})",
                shape
            ));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if !tensor.needs_neox_reorder(&self.cfg) {
            let bytes = self.st.quantize_tensor_q8_g32(name, rows, cols, num_threads)?;
            return Ok((bytes, rows, cols));
        }
        if !cols.is_multiple_of(32) {
            return Err(format!(
                "Q8_G32 tensor '{name}' cols ({cols}) not multiple of 32"
            ));
        }
        let (info, raw) = self.st.tensor_bytes_checked(name, &shape)?;
        let dtype = info.dtype;
        let raw_stride = cols * dtype.elem_bytes();
        let scales_off = q8_g32_scales_offset(rows, cols);
        let mut out = vec![0u8; q8_g32_total_bytes(rows, cols)];
        let s_stride = (cols / 32) * 2;
        let (qs_all, rest) = out.split_at_mut(scales_off);
        let sc_all = &mut rest[..rows * s_stride];
        let mut f32_row = vec![0.0f32; cols];
        for r in 0..rows {
            let src_r = self.map_row(tensor, r);
            decode_raw_f32_row(
                dtype,
                &raw[src_r * raw_stride..(src_r + 1) * raw_stride],
                &mut f32_row,
            )?;
            quantize_row_q8_g32(
                &f32_row,
                &mut qs_all[r * cols..(r + 1) * cols],
                &mut sc_all[r * s_stride..(r + 1) * s_stride],
            );
        }
        Ok((out, rows, cols))
    }

    pub fn quantize_matrix_q4_g32(
        &self,
        tensor: DFlashTensor,
        mse: bool,
        num_threads: usize,
    ) -> Result<(Vec<u8>, usize, usize), String> {
        let name = self.tensor_name(tensor)?;
        let shape = tensor.expected_shape(&self.cfg);
        if shape.len() != 2 {
            return Err(format!(
                "DFlash tensor '{name}' is not 2D (shape {:?})",
                shape
            ));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if !tensor.needs_neox_reorder(&self.cfg) {
            let bytes = self
                .st
                .quantize_tensor_q4_g32(name, rows, cols, mse, num_threads)?;
            return Ok((bytes, rows, cols));
        }
        if !cols.is_multiple_of(32) {
            return Err(format!(
                "Q4_G32 tensor '{name}' cols ({cols}) not multiple of 32"
            ));
        }
        let (info, raw) = self.st.tensor_bytes_checked(name, &shape)?;
        let dtype = info.dtype;
        let raw_stride = cols * dtype.elem_bytes();
        let scales_off = q4_g32_scales_offset(rows, cols);
        let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        let (qs_all, rest) = out.split_at_mut(scales_off);
        let sc_all = &mut rest[..rows * s_stride];
        let mut f32_row = vec![0.0f32; cols];
        let mut sc_u16 = vec![0u16; n_groups];
        for r in 0..rows {
            let src_r = self.map_row(tensor, r);
            decode_raw_f32_row(
                dtype,
                &raw[src_r * raw_stride..(src_r + 1) * raw_stride],
                &mut f32_row,
            )?;
            if mse {
                quantize_row_q4_g32_mse(
                    &f32_row,
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_u16,
                );
            } else {
                quantize_row_q4_g32(
                    &f32_row,
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_u16,
                );
            }
            let sc_dst = &mut sc_all[r * s_stride..(r + 1) * s_stride];
            for (g, &h) in sc_u16.iter().enumerate() {
                let b = h.to_le_bytes();
                sc_dst[g * 2] = b[0];
                sc_dst[g * 2 + 1] = b[1];
            }
        }
        Ok((out, rows, cols))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ConvMixConfig, DenseLayerKind};

    const LFM3_DFLASH2_JSON: &[u8] = br#"{
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "block_size": 16,
        "target_layer_ids": [2, 6, 10, 18, 22],
        "max_position_embeddings": 128000,
        "rope_theta": 1000000.0,
        "norm_eps": 1e-05,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "vocab_size": 128000,
        "architectures": ["DFlash2DraftLfm3"],
        "model_type": "lfm3_dflash2_draft",
        "prediction_tokens": 15,
        "verified_anchor_tokens": 1,
        "rope_is_neox_style": false
    }"#;

    const RADIXARK_QWEN4_JSON: &[u8] = br#"{
        "hidden_size": 2048,
        "vocab_size": 248320,
        "draft_vocab_size": 248320,
        "num_hidden_layers": 5,
        "model_type": "qwen3",
        "intermediate_size": 6144,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-06,
        "use_gemma_norm": false,
        "num_attention_heads": 16,
        "attention_bias": false,
        "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
        "sliding_window": 2048,
        "use_sliding_window": true,
        "rope_theta": 10000000,
        "partial_rotary_factor": 1.0,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
        "rope_is_neox_style": true,
        "attention_sink_bias": false,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "block_size": 8,
        "num_target_layers": null,
        "has_embed_tokens": false,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "num_target_layers": null,
            "mask_token_id": 248077,
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": null,
            "attention_sink_bias": false,
            "attention_value_scale": null
        },
        "architectures": ["DFlash2DraftModel"]
    }"#;

    const REDHAT_QWEN4_JSON: &[u8] = br#"{
        "architectures": ["DFlash2DraftModel"],
        "aux_hidden_state_layer_ids": [0, 3, 28, 35, 39],
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "draft_vocab_size": 248320,
        "mask_token_id": 248044,
        "sample_from_anchor": false,
        "selector_rank": 256,
        "selector_top_k": 16,
        "sliding_window_non_causal": true,
        "speculators_config": {
            "algorithm": "dflash2",
            "verifier": {"architectures": ["Qwen4MoeForConditionalGeneration"]}
        },
        "speculators_model_type": "dflash2",
        "target_hidden_size": null,
        "transformer_layer_config": {
            "attention_bias": false,
            "head_dim": 256,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
            "num_attention_heads": 16,
            "num_hidden_layers": 5,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {"partial_rotary_factor": 1.0, "rope_theta": 10000000, "rope_type": "default"},
            "sliding_window": 2048,
            "use_sliding_window": true,
            "vocab_size": 248320
        }
    }"#;

    const GRANITE_DFLASH_JSON: &[u8] = br#"{
        "architectures": ["DFlashDraftModel"],
        "aux_hidden_state_layer_ids": [2, 20, 37],
        "block_size": 16,
        "draft_vocab_size": 32000,
        "mask_token_id": 100257,
        "sample_from_anchor": false,
        "sliding_window_non_causal": false,
        "speculators_config": {
            "algorithm": "dflash",
            "verifier": {"architectures": ["GraniteForCausalLM"]}
        },
        "speculators_model_type": "dflash",
        "target_hidden_size": null,
        "transformer_layer_config": {
            "attention_bias": false,
            "head_dim": 64,
            "hidden_act": "silu",
            "hidden_size": 2560,
            "intermediate_size": 8192,
            "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
            "num_attention_heads": 40,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
            "sliding_window": 2048,
            "use_sliding_window": true,
            "vocab_size": 100352
        }
    }"#;

    const DSPARK_MINICPM5_JSON: &[u8] = br#"{
        "architectures": ["Qwen3DSparkModel"],
        "block_size": 7,
        "head_dim": 128,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_hidden_layers": 5,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000,
        "vocab_size": 130560,
        "markov_rank": 256,
        "mask_token_id": 75982,
        "projector_type": "dspark",
        "target_layer_ids": [1, 10, 20, 30, 39]
    }"#;

    const DSPARK_LFM_JSON: &[u8] = br#"{
        "architectures": ["Lfm2DSparkDraftModel"],
        "hidden_size": 2048,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 6144,
        "rms_norm_eps": 1e-5,
        "vocab_size": 128000,
        "rope_theta": 1000000.0,
        "block_size": 9,
        "dflash_config": {
            "mask_token_id": 124893,
            "target_layer_ids": [2, 6, 10, 18, 22],
            "num_target_layers": 24
        },
        "markov_rank": 256,
        "rope_is_neox_style": false
    }"#;

    fn make_lfm3_target() -> Qwen35Config {
        Qwen35Config {
            vocab_size: 128_000,
            hidden_size: 2048,
            intermediate_size: 7680,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            rotary_dim: 64,
            rope_theta: 1000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![124_900],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: true,
            gated_attention: true,
            qk_norm: true,
            attention_scale: 1.0 / (128.0f32).sqrt(),
            moe: None,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: vec![DenseLayerKind::ShortConv; 24],
                conv_kernel: 7,
                sandwich_norm: true,
                head_gate: true,
                sliding_window: 256,
                sliding_rope_theta: 10_000.0,
            }),
        }
    }

    fn make_granite_target() -> Qwen35Config {
        Qwen35Config {
            vocab_size: 100_352,
            hidden_size: 2560,
            intermediate_size: 8192,
            num_hidden_layers: 40,
            num_attention_heads: 40,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![100_257],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: false,
            gated_attention: false,
            qk_norm: false,
            attention_scale: 0.015625,
            moe: None,
            conv_mix: None,
        }
    }

    fn make_qwen4_moe_target() -> Qwen4MoeConfig {
        Qwen4MoeConfig::from_json_bytes(b"{}").unwrap()
    }

    fn build_synthetic_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, raw) in tensors {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let hbytes = header.as_bytes();
        let mut buf = Vec::with_capacity(8 + hbytes.len() + payload.len());
        buf.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(hbytes);
        buf.extend_from_slice(&payload);
        buf
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn detect_mutual_exclusion_dflash_vs_dspark_and_targets() {
        let dflash_jsons = [
            LFM3_DFLASH2_JSON,
            RADIXARK_QWEN4_JSON,
            REDHAT_QWEN4_JSON,
            GRANITE_DFLASH_JSON,
        ];
        let dspark_jsons = [DSPARK_MINICPM5_JSON, DSPARK_LFM_JSON];
        let other_jsons: [&[u8]; 3] = [
            br#"{"model_type":"qwen3_5","hidden_size":2048}"#,
            br#"{"architectures":["Lfm3ForCausalLM"],"hidden_size":2048}"#,
            br#"{"architectures":["GraniteForCausalLM"],"hidden_size":2560}"#,
        ];

        for j in dflash_jsons {
            assert!(DFlashConfig::is_dflash_json(j));
            assert!(!DSparkConfig::is_dspark_json(j));
        }
        for j in dspark_jsons {
            assert!(DSparkConfig::is_dspark_json(j));
            assert!(!DFlashConfig::is_dflash_json(j));
            assert!(DFlashConfig::from_json_bytes(j).is_err());
        }
        for j in other_jsons {
            assert!(!DFlashConfig::is_dflash_json(j));
            assert!(!DSparkConfig::is_dspark_json(j));
        }
    }

    #[test]
    fn parse_and_validate_all_four_variants() {
        let lfm3 = DFlashConfig::from_json_bytes(LFM3_DFLASH2_JSON).unwrap();
        assert_eq!(lfm3.variant, DFlashVariant::Lfm3DFlash2);
        assert_eq!(lfm3.block_size, 16);
        assert_eq!(lfm3.max_draft_tokens(), 15);
        assert_eq!(lfm3.mask_token_id, LFM3_DFLASH2_DEFAULT_MASK_TOKEN_ID);
        assert!(!lfm3.rope_is_neox_style);
        assert_eq!(lfm3.sliding_window, None);
        assert!(!lfm3.block_causal);
        assert_eq!(lfm3.conv, Some(DFlashConvConfig { kernel_size: 2, group_size: 16 }));
        assert_eq!(lfm3.selector, Some(DFlashSelectorConfig { rank: 256, top_k: 16 }));
        assert_eq!(lfm3.target_layer_ids, vec![2, 6, 10, 18, 22]);

        let radix = DFlashConfig::from_json_bytes(RADIXARK_QWEN4_JSON).unwrap();
        assert_eq!(radix.variant, DFlashVariant::RadixArkDFlash2);
        assert_eq!(radix.block_size, 8);
        assert_eq!(radix.head_dim, 128);
        assert_eq!(radix.sliding_window, Some(2048));
        assert!(radix.block_causal);
        assert_eq!(radix.mask_token_id, 248077);
        assert!(radix.rope_is_neox_style);
        assert_eq!(radix.target_layer_ids, vec![19, 23, 27, 31, 35]);

        let redhat = DFlashConfig::from_json_bytes(REDHAT_QWEN4_JSON).unwrap();
        assert_eq!(redhat.variant, DFlashVariant::SpeculatorsDFlash2);
        assert_eq!(redhat.block_size, 8);
        assert_eq!(redhat.head_dim, 256);
        assert_eq!(redhat.sliding_window, Some(2048));
        assert!(!redhat.block_causal);
        assert_eq!(redhat.mask_token_id, 248044);
        assert!(redhat.rope_is_neox_style);
        assert_eq!(redhat.target_layer_ids, vec![0, 3, 28, 35, 39]);

        let granite = DFlashConfig::from_json_bytes(GRANITE_DFLASH_JSON).unwrap();
        assert_eq!(granite.variant, DFlashVariant::SpeculatorsDFlashV1);
        assert_eq!(granite.block_size, 16);
        assert_eq!(granite.vocab_size, 100_352);
        assert_eq!(granite.draft_vocab_size, 32_000);
        assert!(granite.has_reduced_vocab());
        assert_eq!(granite.head_dim, 64);
        assert_eq!(granite.sliding_window, Some(2048));
        assert!(granite.block_causal);
        assert_eq!(granite.mask_token_id, 100257);
        assert!(granite.conv.is_none());
        assert!(granite.selector.is_none());
        assert_eq!(granite.target_layer_ids, vec![2, 20, 37]);

        let lfm3_t = make_lfm3_target();
        let granite_t = make_granite_target();
        let qwen4_t = make_qwen4_moe_target();

        lfm3.validate_against_target(&lfm3_t).unwrap();
        assert!(lfm3.validate_against_target(&granite_t).is_err());
        assert!(lfm3.validate_against_qwen4_moe(&qwen4_t).is_err());

        granite.validate_against_target(&granite_t).unwrap();
        assert!(granite.validate_against_target(&lfm3_t).is_err());
        assert!(granite.validate_against_qwen4_moe(&qwen4_t).is_err());

        radix.validate_against_qwen4_moe(&qwen4_t).unwrap();
        redhat.validate_against_qwen4_moe(&qwen4_t).unwrap();
        assert!(radix.validate_against_target(&lfm3_t).is_err());
        assert!(redhat.validate_against_target(&lfm3_t).is_err());
        assert!(redhat.validate_against_target(&granite_t).is_err());
    }

    #[test]
    fn reject_unsupported_dflash_configs() {
        let bad_conv_k = br#"{
            "architectures": ["DFlash2DraftLfm3"],
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "vocab_size": 64, "rope_theta": 10000.0, "norm_eps": 1e-5,
            "block_size": 4, "mask_token_id": 1, "target_layer_ids": [0],
            "conv_kernel_size": 3, "conv_group_size": 8,
            "selector_rank": 16, "selector_top_k": 4
        }"#;
        assert!(DFlashConfig::from_json_bytes(bad_conv_k).is_err());

        let bad_sample_anchor = br#"{
            "architectures": ["DFlashDraftModel"],
            "aux_hidden_state_layer_ids": [0],
            "block_size": 4, "mask_token_id": 1, "sample_from_anchor": true,
            "transformer_layer_config": {
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                "vocab_size": 64, "rope_theta": 10000.0, "rms_norm_eps": 1e-5
            }
        }"#;
        assert!(DFlashConfig::from_json_bytes(bad_sample_anchor).is_err());

        let bad_missing_mask = br#"{
            "architectures": ["DFlashDraftModel"],
            "aux_hidden_state_layer_ids": [0],
            "block_size": 4,
            "transformer_layer_config": {
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                "vocab_size": 64, "rope_theta": 10000.0, "rms_norm_eps": 1e-5
            }
        }"#;
        assert!(DFlashConfig::from_json_bytes(bad_missing_mask).is_err());
    }

    #[test]
    fn loader_non_neox_reorder_and_reduced_vocab_d2t() {
        let cfg = DFlashConfig {
            variant: DFlashVariant::Lfm3DFlash2,
            architecture: "DFlash2DraftLfm3".into(),
            verifier_architecture: None,
            vocab_size: 16,
            draft_vocab_size: 16,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_is_neox_style: false,
            sliding_window: None,
            block_causal: false,
            block_size: 4,
            mask_token_id: 1,
            target_layer_ids: vec![0, 1],
            num_target_layers: Some(2),
            conv: Some(DFlashConvConfig {
                kernel_size: 2,
                group_size: 8,
            }),
            selector: Some(DFlashSelectorConfig { rank: 32, top_k: 4 }),
            eos_token_ids: vec![],
        };
        let hs = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let mut q_proj = vec![0.0f32; q_dim * hs];
        for r in 0..q_dim {
            for c in 0..hs {
                q_proj[r * hs + c] = r as f32;
            }
        }
        let q_norm: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let k_norm: Vec<f32> = (0..8).map(|i| 10.0 + i as f32).collect();
        let ones_hs = f32_bytes(&vec![1.0f32; hs]);
        let fc = f32_bytes(&vec![0.1f32; hs * cfg.aux_dim()]);
        let qp = f32_bytes(&q_proj);
        let kvp = f32_bytes(&vec![0.1f32; kv_dim * hs]);
        let op = f32_bytes(&vec![0.1f32; hs * q_dim]);
        let qn = f32_bytes(&q_norm);
        let kn = f32_bytes(&k_norm);
        let gu = f32_bytes(&vec![0.1f32; inter * hs]);
        let dn = f32_bytes(&vec![0.1f32; hs * inter]);
        let cb = f32_bytes(&vec![0.25f32; 2 * 2 * hs]);
        let cp = f32_bytes(&vec![0.05f32; cfg.conv_proj_rows() * hs]);
        let sh = f32_bytes(&vec![0.1f32; 32 * hs]);
        let scb = f32_bytes(&vec![0.1f32; 16 * 32]);

        let raw = build_synthetic_safetensors(&[
            ("fc.weight", "F32", &[hs, cfg.aux_dim()], &fc),
            ("hidden_norm.weight", "F32", &[hs], &ones_hs),
            ("norm.weight", "F32", &[hs], &ones_hs),
            ("layers.0.input_layernorm.weight", "F32", &[hs], &ones_hs),
            ("layers.0.post_attention_layernorm.weight", "F32", &[hs], &ones_hs),
            ("layers.0.self_attn.q_proj.weight", "F32", &[q_dim, hs], &qp),
            ("layers.0.self_attn.k_proj.weight", "F32", &[kv_dim, hs], &kvp),
            ("layers.0.self_attn.v_proj.weight", "F32", &[kv_dim, hs], &kvp),
            ("layers.0.self_attn.out_proj.weight", "F32", &[hs, q_dim], &op),
            ("layers.0.self_attn.q_layernorm.weight", "F32", &[8], &qn),
            ("layers.0.self_attn.k_layernorm.weight", "F32", &[8], &kn),
            ("layers.0.mlp.w1.weight", "F32", &[inter, hs], &gu),
            ("layers.0.mlp.w3.weight", "F32", &[inter, hs], &gu),
            ("layers.0.mlp.w2.weight", "F32", &[hs, inter], &dn),
            ("layers.0.attention_conv.base_kernel", "F32", &[2, 2, hs], &cb),
            ("layers.0.attention_conv.kernel_projection.weight", "F32", &[cfg.conv_proj_rows(), hs], &cp),
            ("layers.0.mlp_conv.base_kernel", "F32", &[2, 2, hs], &cb),
            ("layers.0.mlp_conv.kernel_projection.weight", "F32", &[cfg.conv_proj_rows(), hs], &cp),
            ("candidate_selector.hidden_projection.weight", "F32", &[32, hs], &sh),
            ("candidate_selector.predecessor_codebook", "F32", &[16, 32], &scb),
            ("candidate_selector.successor_codebook", "F32", &[16, 32], &scb),
        ]);
        let st = SafetensorsFile::from_bytes(raw).unwrap();
        let loader = DFlashLoader::from_parts(cfg, st).unwrap();
        assert_eq!(
            loader.read_vector_f32(DFlashTensor::LayerQNorm(0)).unwrap(),
            vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]
        );
        let qm = loader.read_matrix_f32(DFlashTensor::LayerQProj(0)).unwrap();
        let got_q_rows: Vec<f32> = (0..q_dim).map(|r| qm[r * hs]).collect();
        assert_eq!(
            got_q_rows,
            vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0, 8.0, 10.0, 12.0, 14.0, 9.0, 11.0, 13.0, 15.0]
        );
        let (q4, r4, c4) = loader
            .quantize_matrix_q4_g32(DFlashTensor::LayerQProj(0), false, 2)
            .unwrap();
        assert_eq!((r4, c4), (q_dim, hs));
        assert!(!q4.is_empty());

        let v1_cfg = DFlashConfig {
            variant: DFlashVariant::SpeculatorsDFlashV1,
            architecture: "DFlashDraftModel".into(),
            verifier_architecture: Some("GraniteForCausalLM".into()),
            vocab_size: 16,
            draft_vocab_size: 8,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_is_neox_style: true,
            sliding_window: Some(8),
            block_causal: true,
            block_size: 4,
            mask_token_id: 15,
            target_layer_ids: vec![0, 1],
            num_target_layers: Some(2),
            conv: None,
            selector: None,
            eos_token_ids: vec![],
        };
        let d2t_deltas: Vec<u8> = [0i64, 1, 2, 2, 3, 4, 4, 5]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let lm_head = f32_bytes(&vec![0.1f32; 8 * hs]);
        let v1_raw = build_synthetic_safetensors(&[
            ("fc.weight", "F32", &[hs, v1_cfg.aux_dim()], &fc),
            ("hidden_norm.weight", "F32", &[hs], &ones_hs),
            ("norm.weight", "F32", &[hs], &ones_hs),
            ("lm_head.weight", "F32", &[8, hs], &lm_head),
            ("d2t", "I64", &[8], &d2t_deltas),
            ("layers.0.input_layernorm.weight", "F32", &[hs], &ones_hs),
            ("layers.0.post_attention_layernorm.weight", "F32", &[hs], &ones_hs),
            ("layers.0.self_attn.q_proj.weight", "F32", &[q_dim, hs], &qp),
            ("layers.0.self_attn.k_proj.weight", "F32", &[kv_dim, hs], &kvp),
            ("layers.0.self_attn.v_proj.weight", "F32", &[kv_dim, hs], &kvp),
            ("layers.0.self_attn.o_proj.weight", "F32", &[hs, q_dim], &op),
            ("layers.0.self_attn.q_norm.weight", "F32", &[8], &qn),
            ("layers.0.self_attn.k_norm.weight", "F32", &[8], &kn),
            ("layers.0.mlp.gate_proj.weight", "F32", &[inter, hs], &gu),
            ("layers.0.mlp.up_proj.weight", "F32", &[inter, hs], &gu),
            ("layers.0.mlp.down_proj.weight", "F32", &[hs, inter], &dn),
        ]);
        let v1_st = SafetensorsFile::from_bytes(v1_raw).unwrap();
        let v1_loader = DFlashLoader::from_parts(v1_cfg, v1_st).unwrap();
        assert!(v1_loader.has_draft_lm_head());
        assert_eq!(
            v1_loader.draft_to_target(),
            Some([0u32, 2, 4, 5, 7, 9, 10, 12].as_slice())
        );
    }

    #[test]
    fn tap_input_and_after_layers_all_variants() {
        let mk = |variant: DFlashVariant, ids: Vec<usize>| DFlashConfig {
            variant,
            architecture: "DFlash2DraftModel".into(),
            verifier_architecture: None,
            vocab_size: 32,
            draft_vocab_size: 32,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_is_neox_style: true,
            sliding_window: None,
            block_causal: false,
            block_size: 4,
            mask_token_id: 31,
            target_layer_ids: ids,
            num_target_layers: Some(40),
            conv: None,
            selector: None,
            eos_token_ids: vec![],
        };

        let lfm3 = mk(DFlashVariant::Lfm3DFlash2, vec![2, 6, 10, 18, 22]);
        assert_eq!(lfm3.target_layer_ids, vec![2, 6, 10, 18, 22]);
        assert_eq!(lfm3.tap_input_layers(), vec![3, 7, 11, 19, 23]);
        assert_eq!(lfm3.tap_after_layers().unwrap(), vec![2, 6, 10, 18, 22]);

        let radix = mk(DFlashVariant::RadixArkDFlash2, vec![19, 23, 27, 31, 35]);
        assert_eq!(radix.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(radix.tap_input_layers(), vec![20, 24, 28, 32, 36]);
        assert_eq!(radix.tap_after_layers().unwrap(), vec![19, 23, 27, 31, 35]);

        let redhat = mk(DFlashVariant::SpeculatorsDFlash2, vec![0, 3, 28, 35, 39]);
        assert_eq!(redhat.target_layer_ids, vec![0, 3, 28, 35, 39]);
        assert_eq!(redhat.tap_input_layers(), vec![0, 3, 28, 35, 39]);
        assert!(redhat.tap_after_layers().is_err());

        let redhat_nonzero = mk(DFlashVariant::SpeculatorsDFlash2, vec![1, 4, 28, 35, 39]);
        assert_eq!(redhat_nonzero.tap_input_layers(), vec![1, 4, 28, 35, 39]);
        assert_eq!(
            redhat_nonzero.tap_after_layers().unwrap(),
            vec![0, 3, 27, 34, 38]
        );

        let granite_zero = mk(DFlashVariant::SpeculatorsDFlashV1, vec![0, 5, 10]);
        assert_eq!(granite_zero.tap_input_layers(), vec![0, 5, 10]);
        assert!(granite_zero.tap_after_layers().is_err());

        let granite_nz = mk(DFlashVariant::SpeculatorsDFlashV1, vec![2, 7, 12]);
        assert_eq!(granite_nz.tap_input_layers(), vec![2, 7, 12]);
        assert_eq!(granite_nz.tap_after_layers().unwrap(), vec![1, 6, 11]);
    }
}
