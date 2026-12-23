//! Model configurations (Gemma 4 & Qwen3.5) parsed from HuggingFace `config.json` or GGUF metadata.

use std::collections::HashMap;

use crate::gguf::{GgufFile, GgufValue};
use crate::json::{JsonValue, parse_json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Gemma4,
    Qwen35,
    Qwen4Moe,
    /// Generic pre-norm GQA + SwiGLU decoders (Llama, Granite). Runs on the Qwen3.5 dense engines
    /// with every layer set to full attention; see the attention flags on [`Qwen35Config`].
    GqaDense,
}

#[derive(Debug, Clone)]
pub struct Qwen4MoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub recurrent_layers: Vec<bool>,
    // QSA Sparse Attention Indexer
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    // Gated DeltaNet
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_num_k_heads: usize,
    pub ssm_num_v_heads: usize,
    pub ssm_inner_size: usize,
    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    // 20B Engram PLE
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
}

impl Qwen4MoeConfig {
    #[inline]
    pub fn is_recurrent(&self, layer: usize) -> bool {
        self.recurrent_layers.get(layer).copied().unwrap_or(true)
    }

    #[inline]
    pub fn has_ple(&self, layer: usize) -> bool {
        self.ple_layers.contains(&layer)
    }

    #[inline]
    pub fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    #[inline]
    pub fn ssm_qkv_dim(&self) -> usize {
        2 * self.ssm_num_k_heads * self.ssm_state_size + self.ssm_inner_size
    }

    #[inline]
    pub fn ssm_v_head_dim(&self) -> usize {
        self.ssm_inner_size / self.ssm_num_v_heads
    }

    #[inline]
    pub fn ple_embed_dim(&self) -> usize {
        (self.ple_ngram_size - 1) * self.ple_heads_per_ngram * self.ple_head_dim
    }

    pub fn to_json_bytes(&self) -> Vec<u8> {
        let rec: Vec<&str> = self.recurrent_layers.iter().map(|&b| if b { "true" } else { "false" }).collect();
        let ple: Vec<String> = self.ple_layers.iter().map(|x| x.to_string()).collect();
        let mul: Vec<String> = self.ple_layer_multipliers.iter().map(|x| x.to_string()).collect();
        let off: Vec<String> = self.ple_head_offsets.iter().map(|x| x.to_string()).collect();
        let vsz: Vec<String> = self.ple_head_vocab_sizes.iter().map(|x| x.to_string()).collect();
        let eos: Vec<String> = self.eos_token_ids.iter().map(|x| x.to_string()).collect();
        format!(
            concat!(
                "{{\"vocab_size\":{},\"hidden_size\":{},\"num_hidden_layers\":{},",
                "\"hc_count\":{},\"hc_lowrank\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},",
                "\"head_dim\":{},\"rotary_dim\":{},\"rope_theta\":{},\"rms_norm_eps\":{},",
                "\"recurrent_layers\":[{}],\"indexer_n_heads\":{},\"indexer_head_dim\":{},",
                "\"indexer_budget\":{},\"indexer_compress_ratio\":{},",
                "\"ssm_conv_kernel\":{},\"ssm_state_size\":{},\"ssm_num_k_heads\":{},",
                "\"ssm_num_v_heads\":{},\"ssm_inner_size\":{},\"num_experts\":{},",
                "\"num_experts_per_tok\":{},\"moe_intermediate_size\":{},\"shared_expert_intermediate_size\":{},",
                "\"ple_layers\":[{}],\"ple_ngram_size\":{},\"ple_heads_per_ngram\":{},\"ple_head_dim\":{},",
                "\"ple_conv_kernel\":{},\"ple_eos_token_id\":{},\"ple_layer_multipliers\":[{}],",
                "\"ple_head_offsets\":[{}],\"ple_head_vocab_sizes\":[{}],\"tie_word_embeddings\":{},",
                "\"eos_token_ids\":[{}]}}"
            ),
            self.vocab_size, self.hidden_size, self.num_hidden_layers,
            self.hc_count, self.hc_lowrank, self.num_attention_heads, self.num_key_value_heads,
            self.head_dim, self.rotary_dim, self.rope_theta, self.rms_norm_eps,
            rec.join(","), self.indexer_n_heads, self.indexer_head_dim,
            self.indexer_budget, self.indexer_compress_ratio,
            self.ssm_conv_kernel, self.ssm_state_size, self.ssm_num_k_heads,
            self.ssm_num_v_heads, self.ssm_inner_size, self.num_experts,
            self.num_experts_per_tok, self.moe_intermediate_size, self.shared_expert_intermediate_size,
            ple.join(","), self.ple_ngram_size, self.ple_heads_per_ngram, self.ple_head_dim,
            self.ple_conv_kernel, self.ple_eos_token_id, mul.join(","),
            off.join(","), vsz.join(","), self.tie_word_embeddings,
            eos.join(",")
        )
        .into_bytes()
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes)?;
        let get_u = |k: &str, def: usize| -> usize {
            root.get(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            root.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(def)
        };
        let get_u64_arr = |k: &str| -> Vec<u64> {
            root.get(k)
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                .unwrap_or_default()
        };
        let recurrent_layers: Vec<bool> = root
            .get("recurrent_layers")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|x| x.as_bool().unwrap_or(true)).collect())
            .unwrap_or_default();
        let ple_layers: Vec<usize> = root
            .get("ple_layers")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_usize()).collect())
            .unwrap_or_default();
        let eos_token_ids: Vec<u32> = root
            .get("eos_token_ids")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
            .filter(|v: &Vec<u32>| !v.is_empty())
            .unwrap_or_else(|| vec![248044, 248046]);
        Ok(Self {
            vocab_size: get_u("vocab_size", 248320),
            hidden_size: get_u("hidden_size", 2048),
            num_hidden_layers: get_u("num_hidden_layers", 40),
            hc_count: get_u("hc_count", 4),
            hc_lowrank: get_u("hc_lowrank", 128),
            num_attention_heads: get_u("num_attention_heads", 16),
            num_key_value_heads: get_u("num_key_value_heads", 2),
            head_dim: get_u("head_dim", 256),
            rotary_dim: get_u("rotary_dim", 64),
            rope_theta: get_f("rope_theta", 10_000_000.0),
            rms_norm_eps: get_f("rms_norm_eps", 1e-6),
            recurrent_layers,
            indexer_n_heads: get_u("indexer_n_heads", 4),
            indexer_head_dim: get_u("indexer_head_dim", 64),
            indexer_budget: get_u("indexer_budget", 2048),
            indexer_compress_ratio: get_u("indexer_compress_ratio", 16),
            ssm_conv_kernel: get_u("ssm_conv_kernel", 4),
            ssm_state_size: get_u("ssm_state_size", 128),
            ssm_num_k_heads: get_u("ssm_num_k_heads", 16),
            ssm_num_v_heads: get_u("ssm_num_v_heads", 32),
            ssm_inner_size: get_u("ssm_inner_size", 4096),
            num_experts: get_u("num_experts", 256),
            num_experts_per_tok: get_u("num_experts_per_tok", 8),
            moe_intermediate_size: get_u("moe_intermediate_size", 512),
            shared_expert_intermediate_size: get_u("shared_expert_intermediate_size", 512),
            ple_layers,
            ple_ngram_size: get_u("ple_ngram_size", 3),
            ple_heads_per_ngram: get_u("ple_heads_per_ngram", 8),
            ple_head_dim: get_u("ple_head_dim", 64),
            ple_conv_kernel: get_u("ple_conv_kernel", 4),
            ple_eos_token_id: get_u("ple_eos_token_id", 248044) as u32,
            ple_layer_multipliers: get_u64_arr("ple_layer_multipliers"),
            ple_head_offsets: get_u64_arr("ple_head_offsets"),
            ple_head_vocab_sizes: get_u64_arr("ple_head_vocab_sizes"),
            tie_word_embeddings: root.get("tie_word_embeddings").and_then(|v| v.as_bool()).unwrap_or(false),
            eos_token_ids,
        })
    }

    /// Parse HuggingFace `config.json` (with nested `text_config`) into `Qwen4MoeConfig`,
    /// rejecting unsupported settings with a clear error.
    ///
    /// Note on `ple_layer_ids`: HF uses 1-based layer numbering (`[2]` = 2nd layer), whereas the
    /// safetensors weights (`model.language_model.layers.1.ple.*`), GGUF (`qwen4exp.ple.layers = [1]`),
    /// and runtime (`cfg.has_ple(1)`) are 0-based. We convert `id -> id - 1` and validate bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn from_hf_config(
        root: &JsonValue,
        gen_cfg: Option<&JsonValue>,
        tok_eos_id: Option<u32>,
        tok_lookup: &dyn Fn(&str) -> Option<u32>,
        ple_layer_multipliers: Vec<u64>,
        ple_head_offsets: Vec<u64>,
        ple_head_vocab_sizes: Vec<u64>,
    ) -> Result<Self, String> {
        let tc = root.get("text_config").unwrap_or(root);

        if tc.get("attention_bias").and_then(JsonValue::as_bool) == Some(true) {
            return Err("unsupported qwen4_moe setting: attention_bias=true".into());
        }
        if let Some(act) = tc.get("hidden_act").and_then(JsonValue::as_str) {
            if act != "silu" {
                return Err(format!(
                    "unsupported qwen4_moe hidden_act='{act}' (only 'silu' is supported)"
                ));
            }
        }
        if let Some(gt) = tc.get("output_gate_type").and_then(JsonValue::as_str) {
            if gt != "sigmoid" {
                return Err(format!(
                    "unsupported qwen4_moe output_gate_type='{gt}' (only 'sigmoid' is supported)"
                ));
            }
        }
        if let Some(ikh) = tc.get("indexer_kv_heads").and_then(JsonValue::as_usize) {
            if ikh != 1 {
                return Err(format!(
                    "unsupported qwen4_moe indexer_kv_heads={ikh} (only 1 is supported)"
                ));
            }
        }

        let req_u = |k: &str| -> Result<usize, String> {
            tc.get(k)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("qwen4_moe text_config missing '{k}'"))
        };
        let vocab_size = req_u("vocab_size")?;
        let hidden_size = req_u("hidden_size")?;
        let num_hidden_layers = req_u("num_hidden_layers")?;
        let hc_count = req_u("hc_count")?;
        let hc_lowrank = req_u("hc_lowrank")?;
        let num_attention_heads = req_u("num_attention_heads")?;
        let num_key_value_heads = req_u("num_key_value_heads")?;
        if num_attention_heads == 0
            || num_key_value_heads == 0
            || num_attention_heads % num_key_value_heads != 0
        {
            return Err(format!(
                "invalid qwen4_moe attention head counts {num_attention_heads}/{num_key_value_heads}"
            ));
        }
        let head_dim = req_u("head_dim")?;
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(format!("invalid qwen4_moe head_dim={head_dim}"));
        }

        let rp = tc.get("rope_parameters");
        if let Some(rp) = rp {
            if let Some(rt) = rp
                .get("rope_type")
                .or_else(|| rp.get("type"))
                .and_then(JsonValue::as_str)
            {
                if rt != "default" {
                    return Err(format!(
                        "unsupported qwen4_moe rope_type='{rt}' (only 'default' is supported)"
                    ));
                }
            }
            if rp.get("mrope_interleaved").and_then(JsonValue::as_bool) == Some(false) {
                return Err("unsupported qwen4_moe mrope_interleaved=false".into());
            }
        }
        let prf = rp
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(JsonValue::as_f64)
            .or_else(|| tc.get("partial_rotary_factor").and_then(JsonValue::as_f64))
            .unwrap_or(1.0);
        let rotary_dim = (head_dim as f64 * prf).round() as usize;
        if rotary_dim == 0
            || rotary_dim > head_dim
            || rotary_dim % 2 != 0
            || ((rotary_dim as f64 / head_dim as f64) - prf).abs() > 1e-6
        {
            return Err(format!(
                "unsupported qwen4_moe partial_rotary_factor={prf} for head_dim={head_dim}"
            ));
        }
        let rope_theta = rp
            .and_then(|r| r.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .or_else(|| tc.get("rope_theta").and_then(JsonValue::as_f64))
            .ok_or_else(|| "qwen4_moe text_config missing rope_theta".to_string())?
            as f32;
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| "qwen4_moe text_config missing rms_norm_eps".to_string())?
            as f32;

        let recurrent_layers: Vec<bool> =
            if let Some(arr) = tc.get("layer_types").and_then(JsonValue::as_arr) {
                if arr.len() != num_hidden_layers {
                    return Err(format!(
                        "qwen4_moe layer_types len {} != num_hidden_layers {num_hidden_layers}",
                        arr.len()
                    ));
                }
                let mut out = Vec::with_capacity(num_hidden_layers);
                for (i, item) in arr.iter().enumerate() {
                    match item.as_str() {
                        Some("linear_attention") => out.push(true),
                        Some("full_attention") => out.push(false),
                        other => {
                            return Err(format!(
                                "unsupported qwen4_moe layer_types[{i}]={other:?}"
                            ));
                        }
                    }
                }
                out
            } else {
                let interval = tc
                    .get("full_attention_interval")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(4);
                (0..num_hidden_layers)
                    .map(|i| (i + 1) % interval != 0)
                    .collect()
            };

        let indexer_n_heads = tc.get("indexer_n_heads").and_then(JsonValue::as_usize).unwrap_or(4);
        let indexer_head_dim = tc
            .get("indexer_head_dim")
            .and_then(JsonValue::as_usize)
            .unwrap_or(128);
        let indexer_budget = tc
            .get("indexer_budget")
            .and_then(JsonValue::as_usize)
            .unwrap_or(2048);
        let indexer_compress_ratio = tc
            .get("indexer_compress_ratio")
            .and_then(JsonValue::as_usize)
            .unwrap_or(4);

        let ssm_conv_kernel = req_u("linear_conv_kernel_dim")?;
        let ssm_state_size = req_u("linear_key_head_dim")?;
        let ssm_num_k_heads = req_u("linear_num_key_heads")?;
        let ssm_num_v_heads = req_u("linear_num_value_heads")?;
        let ssm_v_head_dim = req_u("linear_value_head_dim")?;
        if ssm_num_k_heads == 0 || ssm_num_v_heads == 0 || ssm_num_v_heads % ssm_num_k_heads != 0 {
            return Err(format!(
                "invalid qwen4_moe SSM head counts k={ssm_num_k_heads} v={ssm_num_v_heads}"
            ));
        }
        let ssm_inner_size = ssm_num_v_heads * ssm_v_head_dim;

        let num_experts = req_u("num_experts")?;
        let num_experts_per_tok = req_u("num_experts_per_tok")?;
        let moe_intermediate_size = req_u("moe_intermediate_size")?;
        let shared_expert_intermediate_size = req_u("shared_expert_intermediate_size")?;
        if num_experts == 0 || num_experts_per_tok == 0 || num_experts_per_tok > num_experts {
            return Err(format!(
                "invalid qwen4_moe expert counts {num_experts_per_tok}/{num_experts}"
            ));
        }

        // Convert 1-based HF `ple_layer_ids` (e.g. [2]) -> 0-based `ple_layers` (e.g. [1]).
        let mut ple_layers = Vec::new();
        if let Some(arr) = tc.get("ple_layer_ids").and_then(JsonValue::as_arr) {
            for item in arr {
                let id_1based = item.as_usize().ok_or_else(|| {
                    "qwen4_moe ple_layer_ids must contain positive integers".to_string()
                })?;
                if id_1based == 0 || id_1based > num_hidden_layers {
                    return Err(format!(
                        "invalid 1-based qwen4_moe ple_layer_ids entry {id_1based} for {num_hidden_layers} layers"
                    ));
                }
                ple_layers.push(id_1based - 1);
            }
        }
        if ple_layers.len() > 1 {
            return Err(format!(
                "unsupported qwen4_moe ple_layer_ids with {} layers (at most 1 supported)",
                ple_layers.len()
            ));
        }
        let ple_ngram_size = tc.get("ngram_size").and_then(JsonValue::as_usize).unwrap_or(3);
        let ple_heads_per_ngram = tc
            .get("heads_per_ngram")
            .and_then(JsonValue::as_usize)
            .unwrap_or(8);
        let ple_conv_kernel = tc
            .get("ple_conv_kernel_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(4);
        let ple_total_heads = ple_ngram_size.saturating_sub(1) * ple_heads_per_ngram;
        let ple_embed_dim = tc
            .get("ple_embed_dim")
            .and_then(JsonValue::as_usize)
            .unwrap_or(ple_total_heads * 128);
        if !ple_layers.is_empty() && (ple_total_heads == 0 || ple_embed_dim % ple_total_heads != 0) {
            return Err(format!(
                "invalid qwen4_moe PLE dims: ple_embed_dim={ple_embed_dim}, ngram_size={ple_ngram_size}, heads_per_ngram={ple_heads_per_ngram}"
            ));
        }
        let ple_head_dim = if ple_total_heads > 0 {
            ple_embed_dim / ple_total_heads
        } else {
            128
        };
        let ple_eos_token_id = tc
            .get("eos_token_id")
            .and_then(JsonValue::as_u64)
            .or_else(|| tok_lookup("<|endoftext|>").map(|v| v as u64))
            .unwrap_or(248044) as u32;

        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .and_then(JsonValue::as_bool)
            .or_else(|| root.get("tie_word_embeddings").and_then(JsonValue::as_bool))
            .unwrap_or(false);

        let eos_token_ids = collect_qwen_eos_ids(tc, gen_cfg, tok_eos_id, tok_lookup);

        Ok(Self {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            hc_count,
            hc_lowrank,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            rms_norm_eps,
            recurrent_layers,
            indexer_n_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_num_k_heads,
            ssm_num_v_heads,
            ssm_inner_size,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            tie_word_embeddings,
            eos_token_ids,
        })
    }
}

fn collect_qwen_eos_ids(
    tc: &JsonValue,
    gen_cfg: Option<&JsonValue>,
    tok_eos_id: Option<u32>,
    tok_lookup: &dyn Fn(&str) -> Option<u32>,
) -> Vec<u32> {
    let mut out = Vec::new();
    let mut push = |id: u32| {
        if !out.contains(&id) {
            out.push(id);
        }
    };
    if let Some(id) = tok_eos_id {
        push(id);
    }
    if let Some(g) = gen_cfg {
        if let Some(v) = g.get("eos_token_id") {
            if let Some(u) = v.as_u64() {
                push(u as u32);
            } else if let Some(arr) = v.as_arr() {
                for item in arr {
                    if let Some(u) = item.as_u64() {
                        push(u as u32);
                    }
                }
            }
        }
    }
    for sp in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tok_lookup(sp) {
            push(id);
        }
    }
    if let Some(v) = tc.get("eos_token_id") {
        if let Some(u) = v.as_u64() {
            push(u as u32);
        } else if let Some(arr) = v.as_arr() {
            for item in arr {
                if let Some(u) = item.as_u64() {
                    push(u as u32);
                }
            }
        }
    }
    if out.is_empty() {
        out.push(248046);
        out.push(248044);
    }
    out
}

/// Mixture-of-experts FFN: sigmoid router, top-k choice on `score + bias`, normalized weights,
/// SwiGLU experts and an optional always-on shared expert.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeFfnConfig {
    pub num_experts: usize,
    /// Experts run per token.
    pub top_k: usize,
    pub expert_intermediate: usize,
    /// Intermediate size of the shared expert; 0 when the model has none.
    pub shared_intermediate: usize,
    /// Layers before this one keep the dense `intermediate_size` FFN.
    pub first_moe_layer: usize,
    /// Multiplier on the normalized expert weights.
    pub routed_scaling: f32,
    /// Added to the sum of the chosen scores before dividing.
    pub norm_eps: f32,
}

/// Experts per token MiniCPM5-15B-A2.5B runs with by default. The model was trained with 16;
/// 12 reads and computes less per token at a small quality cost (`BENCHMARKS.md` section U).
pub const MINICPM5_15B_DEFAULT_TOP_K: usize = 12;

thread_local! {
    static MOE_TOP_K: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with an explicit experts-per-token setting for every model loaded on this thread
/// inside it. `None` keeps the read-only env `AEGON_MOE_TOP_K`, else the model's default.
pub fn with_moe_top_k<R>(top_k: Option<usize>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MOE_TOP_K.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(MOE_TOP_K.with(|c| c.replace(top_k)));
    f()
}

/// Experts per token to run: explicit setting, then env, then `default`. A request must be in
/// `1..=native`: scores beyond the trained count were never used by the model.
fn resolve_moe_top_k(
    explicit: Option<usize>,
    env: Option<&str>,
    default: usize,
    native: usize,
) -> Result<usize, String> {
    let (source, k) = match (explicit, env.map(str::trim).filter(|s| !s.is_empty())) {
        (Some(k), _) => ("moe top_k", k),
        (None, Some(raw)) => (
            "AEGON_MOE_TOP_K",
            raw.parse().map_err(|_| format!("AEGON_MOE_TOP_K='{raw}' is not a number"))?,
        ),
        (None, None) => return Ok(default),
    };
    if k == 0 || k > native {
        return Err(format!("{source}={k} is outside 1..={native} for this model"));
    }
    Ok(k)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseLayerKind {
    DeltaNet,
    FullAttn,
    /// Full attention limited to the last `ConvMixConfig::sliding_window` tokens.
    SlidingAttn,
    ShortConv,
}

impl DenseLayerKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::DeltaNet => "deltanet",
            Self::FullAttn => "full_attention",
            Self::SlidingAttn => "sliding_attention",
            Self::ShortConv => "conv",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        [Self::DeltaNet, Self::FullAttn, Self::SlidingAttn, Self::ShortConv]
            .into_iter()
            .find(|k| k.as_str() == s)
            .ok_or_else(|| format!("unknown layer kind '{s}'"))
    }
}

/// Decoders that mix gated short convolutions with attention (LFM2.5, LFM3).
#[derive(Debug, Clone, PartialEq)]
pub struct ConvMixConfig {
    /// One entry per layer; replaces the `full_attention_interval` rule.
    pub layer_kinds: Vec<DenseLayerKind>,
    /// Width of the causal depthwise convolution.
    pub conv_kernel: usize,
    /// RMSNorm on each branch output before the residual add.
    pub sandwich_norm: bool,
    /// One sigmoid gate per attention head (`attn_head_gate.weight`).
    pub head_gate: bool,
    /// Tokens a sliding layer sees, the current one included; 0 when there are no sliding layers.
    pub sliding_window: usize,
    /// RoPE base of sliding layers, which rotate the whole head.
    pub sliding_rope_theta: f32,
}

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub full_attention_interval: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    /// Interleaved M-RoPE section counts `[temporal, height, width]` (sum = `rotary_dim / 2`).
    pub mrope_sections: [usize; 3],
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_num_k_heads: usize,
    pub ssm_num_v_heads: usize,
    pub ssm_inner_size: usize,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
    /// RMSNorm on each Q and K head before RoPE (`attn_q_norm` / `attn_k_norm` tensors exist).
    pub qk_norm: bool,
    /// `attn_q` outputs per-head `[q, gate]` pairs and `sigmoid(gate)` scales the attention output.
    pub gated_attention: bool,
    /// Factor applied to `q . k` before softmax (`1 / sqrt(head_dim)` unless the model overrides it).
    pub attention_scale: f32,
    /// Experts replace the dense FFN from `first_moe_layer` on.
    pub moe: Option<MoeFfnConfig>,
    /// Short-convolution and sliding-attention layers.
    pub conv_mix: Option<ConvMixConfig>,
}

impl Qwen35Config {
    /// Default experts per token of a packed model: the trained count, except for MiniCPM5-15B.
    fn default_moe_top_k(&self, moe: &MoeFfnConfig) -> usize {
        let minicpm5_15b = self.num_hidden_layers == 28
            && self.hidden_size == 2048
            && moe.num_experts == 160
            && moe.top_k == 16;
        if minicpm5_15b { MINICPM5_15B_DEFAULT_TOP_K } else { moe.top_k }
    }

    /// Replaces the trained `moe.top_k` with the one to run. The chosen experts' weights are
    /// normalized over the smaller set by every backend, so nothing else changes.
    /// `packed` is false for original weights, which keep the trained count unless told otherwise.
    pub(crate) fn apply_runtime_moe_top_k(&mut self, packed: bool) -> Result<(), String> {
        let Some(moe) = &self.moe else { return Ok(()) };
        let default = if packed { self.default_moe_top_k(moe) } else { moe.top_k };
        let env = std::env::var("AEGON_MOE_TOP_K").ok();
        let k = resolve_moe_top_k(MOE_TOP_K.with(|c| c.get()), env.as_deref(), default, moe.top_k)?;
        self.moe.as_mut().unwrap().top_k = k;
        Ok(())
    }

    #[inline]
    pub fn is_moe_layer(&self, layer: usize) -> bool {
        self.moe.as_ref().is_some_and(|m| layer >= m.first_moe_layer)
    }

    /// Row count of `attn_q.weight`: doubled when the sigmoid output gate is packed with Q.
    #[inline]
    pub fn attn_q_rows(&self) -> usize {
        self.num_attention_heads * self.head_dim * if self.gated_attention { 2 } else { 1 }
    }

    #[inline]
    pub fn default_attention_scale(head_dim: usize) -> f32 {
        1.0 / (head_dim as f32).sqrt()
    }

    #[inline]
    pub fn layer_kind(&self, layer: usize) -> DenseLayerKind {
        match &self.conv_mix {
            Some(m) => m.layer_kinds[layer],
            None if (layer + 1) % self.full_attention_interval == 0 => DenseLayerKind::FullAttn,
            None => DenseLayerKind::DeltaNet,
        }
    }

    #[inline]
    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.layer_kind(layer) == DenseLayerKind::FullAttn
    }

    /// `(rotary_dim, rope_theta)` of an attention layer.
    #[inline]
    pub fn rope_for_layer(&self, layer: usize) -> (usize, f32) {
        match &self.conv_mix {
            Some(m) if m.layer_kinds[layer] == DenseLayerKind::SlidingAttn => (self.head_dim, m.sliding_rope_theta),
            _ => (self.rotary_dim, self.rope_theta),
        }
    }

    #[inline]
    pub fn ssm_qkv_dim(&self) -> usize {
        2 * self.ssm_num_k_heads * self.ssm_state_size + self.ssm_inner_size
    }

    #[inline]
    pub fn ssm_v_head_dim(&self) -> usize {
        self.ssm_inner_size / self.ssm_num_v_heads.max(1)
    }

    #[inline]
    pub fn default_mrope_sections(rotary_dim: usize) -> [usize; 3] {
        let half = rotary_dim / 2;
        let base = half / 3;
        let rem = half % 3;
        [
            base + usize::from(rem > 0),
            base + usize::from(rem > 1),
            base,
        ]
    }

    pub fn to_json_bytes(&self) -> Vec<u8> {
        let eos: Vec<String> = self.eos_token_ids.iter().map(|x| x.to_string()).collect();
        // Written only when they differ from Qwen3.5, so Qwen3.5 archives stay byte-identical.
        let mut attn = String::new();
        if !self.qk_norm {
            attn.push_str(",\"qk_norm\":false");
        }
        if !self.gated_attention {
            attn.push_str(",\"gated_attention\":false");
        }
        if self.attention_scale != Self::default_attention_scale(self.head_dim) {
            attn.push_str(&format!(",\"attention_scale\":{}", self.attention_scale));
        }
        if let Some(m) = &self.moe {
            attn.push_str(&format!(
                concat!(
                    ",\"moe\":{{\"num_experts\":{},\"top_k\":{},\"expert_intermediate\":{},",
                    "\"shared_intermediate\":{},\"first_moe_layer\":{},\"routed_scaling\":{},\"norm_eps\":{}}}"
                ),
                m.num_experts, m.top_k, m.expert_intermediate,
                m.shared_intermediate, m.first_moe_layer, m.routed_scaling, m.norm_eps
            ));
        }
        if let Some(m) = &self.conv_mix {
            let kinds: Vec<String> = m.layer_kinds.iter().map(|k| format!("\"{}\"", k.as_str())).collect();
            attn.push_str(&format!(
                concat!(
                    ",\"conv_mix\":{{\"layer_kinds\":[{}],\"conv_kernel\":{},\"sandwich_norm\":{},",
                    "\"head_gate\":{},\"sliding_window\":{},\"sliding_rope_theta\":{}}}"
                ),
                kinds.join(","), m.conv_kernel, m.sandwich_norm, m.head_gate, m.sliding_window, m.sliding_rope_theta
            ));
        }
        format!(
            concat!(
                "{{\"vocab_size\":{},\"hidden_size\":{},\"intermediate_size\":{},",
                "\"num_hidden_layers\":{},\"full_attention_interval\":{},",
                "\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},",
                "\"rotary_dim\":{},\"mrope_sections\":[{},{},{}],\"rope_theta\":{},\"rms_norm_eps\":{},",
                "\"ssm_conv_kernel\":{},\"ssm_state_size\":{},\"ssm_num_k_heads\":{},",
                "\"ssm_num_v_heads\":{},\"ssm_inner_size\":{},\"tie_word_embeddings\":{},",
                "\"eos_token_ids\":[{}]{}}}"
            ),
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.full_attention_interval,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.rotary_dim,
            self.mrope_sections[0],
            self.mrope_sections[1],
            self.mrope_sections[2],
            self.rope_theta,
            self.rms_norm_eps,
            self.ssm_conv_kernel,
            self.ssm_state_size,
            self.ssm_num_k_heads,
            self.ssm_num_v_heads,
            self.ssm_inner_size,
            self.tie_word_embeddings,
            eos.join(","),
            attn
        )
        .into_bytes()
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes)?;
        let get_u = |k: &str, def: usize| -> usize {
            root.get(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            root.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(def)
        };
        let eos_token_ids: Vec<u32> = root
            .get("eos_token_ids")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
            .filter(|v: &Vec<u32>| !v.is_empty())
            .unwrap_or_else(|| vec![248044, 248046]);
        let get_b = |k: &str, def: bool| -> bool {
            root.get(k).and_then(|v| v.as_bool()).unwrap_or(def)
        };
        let rotary_dim = get_u("rotary_dim", 64);
        let head_dim = get_u("head_dim", 256);
        let moe = match root.get("moe") {
            None => None,
            Some(m) => {
                let int = |k: &str| -> Result<usize, String> {
                    m.get(k).and_then(|v| v.as_usize()).ok_or_else(|| format!("config moe.{k} missing"))
                };
                let num = |k: &str| -> Result<f32, String> {
                    m.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).ok_or_else(|| format!("config moe.{k} missing"))
                };
                let cfg = MoeFfnConfig {
                    num_experts: int("num_experts")?,
                    top_k: int("top_k")?,
                    expert_intermediate: int("expert_intermediate")?,
                    shared_intermediate: int("shared_intermediate")?,
                    first_moe_layer: int("first_moe_layer")?,
                    routed_scaling: num("routed_scaling")?,
                    norm_eps: num("norm_eps")?,
                };
                if cfg.top_k == 0 || cfg.top_k > cfg.num_experts || cfg.expert_intermediate == 0 {
                    return Err(format!("invalid moe config: {cfg:?}"));
                }
                Some(cfg)
            }
        };
        let conv_mix = match root.get("conv_mix") {
            None => None,
            Some(m) => {
                let miss = |k: &str| format!("config conv_mix.{k} missing");
                let int = |k: &str| m.get(k).and_then(|v| v.as_usize()).ok_or_else(|| miss(k));
                let flag = |k: &str| m.get(k).and_then(|v| v.as_bool()).ok_or_else(|| miss(k));
                let kinds = m.get("layer_kinds").and_then(|v| v.as_arr()).ok_or_else(|| miss("layer_kinds"))?;
                let cfg = ConvMixConfig {
                    layer_kinds: kinds
                        .iter()
                        .map(|k| DenseLayerKind::parse(k.as_str().unwrap_or("")))
                        .collect::<Result<_, _>>()?,
                    conv_kernel: int("conv_kernel")?,
                    sandwich_norm: flag("sandwich_norm")?,
                    head_gate: flag("head_gate")?,
                    sliding_window: int("sliding_window")?,
                    sliding_rope_theta: m
                        .get("sliding_rope_theta")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| miss("sliding_rope_theta"))? as f32,
                };
                let layers = get_u("num_hidden_layers", 24);
                let has = |k: DenseLayerKind| cfg.layer_kinds.contains(&k);
                if cfg.layer_kinds.len() != layers
                    || (has(DenseLayerKind::ShortConv) && cfg.conv_kernel < 2)
                    || (has(DenseLayerKind::SlidingAttn) && cfg.sliding_window == 0)
                {
                    return Err(format!("invalid conv_mix config for {layers} layers: {cfg:?}"));
                }
                Some(cfg)
            }
        };
        let mrope_sections = root
            .get("mrope_sections")
            .and_then(|v| v.as_arr())
            .and_then(|a| {
                if a.len() >= 3 {
                    Some([a[0].as_usize()?, a[1].as_usize()?, a[2].as_usize()?])
                } else {
                    None
                }
            })
            .unwrap_or_else(|| Self::default_mrope_sections(rotary_dim));
        Ok(Self {
            vocab_size: get_u("vocab_size", 248320),
            hidden_size: get_u("hidden_size", 2048),
            intermediate_size: get_u("intermediate_size", 6144),
            num_hidden_layers: get_u("num_hidden_layers", 24),
            full_attention_interval: get_u("full_attention_interval", 4),
            num_attention_heads: get_u("num_attention_heads", 8),
            num_key_value_heads: get_u("num_key_value_heads", 2),
            head_dim,
            rotary_dim,
            mrope_sections,
            rope_theta: get_f("rope_theta", 10_000_000.0),
            rms_norm_eps: get_f("rms_norm_eps", 1e-6),
            ssm_conv_kernel: get_u("ssm_conv_kernel", 4),
            ssm_state_size: get_u("ssm_state_size", 128),
            ssm_num_k_heads: get_u("ssm_num_k_heads", 16),
            ssm_num_v_heads: get_u("ssm_num_v_heads", 16),
            ssm_inner_size: get_u("ssm_inner_size", 2048),
            tie_word_embeddings: root
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            eos_token_ids,
            qk_norm: get_b("qk_norm", true),
            gated_attention: get_b("gated_attention", true),
            attention_scale: get_f("attention_scale", Self::default_attention_scale(head_dim)),
            moe,
            conv_mix,
        })
    }

    /// Parse HuggingFace `config.json` (with nested `text_config`) into `Qwen35Config`,
    /// rejecting unsupported settings with a clear error.
    pub fn from_hf_config(
        root: &JsonValue,
        gen_cfg: Option<&JsonValue>,
        tok_eos_id: Option<u32>,
        tok_lookup: &dyn Fn(&str) -> Option<u32>,
    ) -> Result<Self, String> {
        let tc = root.get("text_config").unwrap_or(root);

        if tc.get("attention_bias").and_then(JsonValue::as_bool) == Some(true) {
            return Err("unsupported qwen3_5 setting: attention_bias=true".into());
        }
        if tc.get("attn_output_gate").and_then(JsonValue::as_bool) == Some(false) {
            return Err("unsupported qwen3_5 setting: attn_output_gate=false".into());
        }
        if let Some(act) = tc.get("hidden_act").and_then(JsonValue::as_str) {
            if act != "silu" {
                return Err(format!(
                    "unsupported qwen3_5 hidden_act='{act}' (only 'silu' is supported)"
                ));
            }
        }
        if let Some(arr) = tc.get("mlp_only_layers").and_then(JsonValue::as_arr) {
            if !arr.is_empty() {
                return Err(format!(
                    "unsupported qwen3_5 non-empty mlp_only_layers ({} entries)",
                    arr.len()
                ));
            }
        }

        let req_u = |k: &str| -> Result<usize, String> {
            tc.get(k)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("qwen3_5 text_config missing '{k}'"))
        };
        let vocab_size = req_u("vocab_size")?;
        let hidden_size = req_u("hidden_size")?;
        let intermediate_size = req_u("intermediate_size")?;
        let num_hidden_layers = req_u("num_hidden_layers")?;
        let full_attention_interval = tc
            .get("full_attention_interval")
            .and_then(JsonValue::as_usize)
            .unwrap_or(4);
        if full_attention_interval == 0 {
            return Err("invalid qwen3_5 full_attention_interval=0".into());
        }

        if let Some(arr) = tc.get("layer_types").and_then(JsonValue::as_arr) {
            if arr.len() != num_hidden_layers {
                return Err(format!(
                    "qwen3_5 layer_types len {} != num_hidden_layers {num_hidden_layers}",
                    arr.len()
                ));
            }
            for (l, item) in arr.iter().enumerate() {
                let expect_full = (l + 1) % full_attention_interval == 0;
                match (item.as_str(), expect_full) {
                    (Some("full_attention"), true) | (Some("linear_attention"), false) => {}
                    (other, _) => {
                        return Err(format!(
                            "unsupported qwen3_5 layer_types[{l}]={other:?} (does not match full_attention_interval={full_attention_interval})"
                        ));
                    }
                }
            }
        }

        let num_attention_heads = req_u("num_attention_heads")?;
        let num_key_value_heads = req_u("num_key_value_heads")?;
        if num_attention_heads == 0
            || num_key_value_heads == 0
            || num_attention_heads % num_key_value_heads != 0
        {
            return Err(format!(
                "invalid qwen3_5 attention head counts {num_attention_heads}/{num_key_value_heads}"
            ));
        }
        let head_dim = req_u("head_dim")?;
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(format!("invalid qwen3_5 head_dim={head_dim}"));
        }

        let rp = tc.get("rope_parameters");
        if let Some(rp) = rp {
            if let Some(rt) = rp
                .get("rope_type")
                .or_else(|| rp.get("type"))
                .and_then(JsonValue::as_str)
            {
                if rt != "default" {
                    return Err(format!(
                        "unsupported qwen3_5 rope_type='{rt}' (only 'default' is supported)"
                    ));
                }
            }
            if rp.get("mrope_interleaved").and_then(JsonValue::as_bool) == Some(false) {
                return Err("unsupported qwen3_5 mrope_interleaved=false".into());
            }
        }
        let prf = rp
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(JsonValue::as_f64)
            .or_else(|| tc.get("partial_rotary_factor").and_then(JsonValue::as_f64))
            .unwrap_or(1.0);
        let rotary_dim = (head_dim as f64 * prf).round() as usize;
        if rotary_dim == 0
            || rotary_dim > head_dim
            || rotary_dim % 2 != 0
            || ((rotary_dim as f64 / head_dim as f64) - prf).abs() > 1e-6
        {
            return Err(format!(
                "unsupported qwen3_5 partial_rotary_factor={prf} for head_dim={head_dim}"
            ));
        }
        let mrope_sections = if let Some(arr) = rp
            .and_then(|r| r.get("mrope_section"))
            .and_then(JsonValue::as_arr)
        {
            if arr.len() < 3 {
                return Err(format!(
                    "invalid qwen3_5 mrope_section len {} (expected 3)",
                    arr.len()
                ));
            }
            let s0 = arr[0].as_usize().ok_or("bad mrope_section[0]")?;
            let s1 = arr[1].as_usize().ok_or("bad mrope_section[1]")?;
            let s2 = arr[2].as_usize().ok_or("bad mrope_section[2]")?;
            if s0 + s1 + s2 != rotary_dim / 2 {
                return Err(format!(
                    "qwen3_5 mrope_section sum {} != rotary_dim/2 ({})",
                    s0 + s1 + s2,
                    rotary_dim / 2
                ));
            }
            [s0, s1, s2]
        } else {
            Self::default_mrope_sections(rotary_dim)
        };
        let rope_theta = rp
            .and_then(|r| r.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .or_else(|| tc.get("rope_theta").and_then(JsonValue::as_f64))
            .ok_or_else(|| "qwen3_5 text_config missing rope_theta".to_string())?
            as f32;
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| "qwen3_5 text_config missing rms_norm_eps".to_string())?
            as f32;

        let ssm_conv_kernel = req_u("linear_conv_kernel_dim")?;
        let ssm_state_size = req_u("linear_key_head_dim")?;
        let ssm_num_k_heads = req_u("linear_num_key_heads")?;
        let ssm_num_v_heads = req_u("linear_num_value_heads")?;
        let ssm_v_head_dim = req_u("linear_value_head_dim")?;
        if ssm_num_k_heads == 0 || ssm_num_v_heads == 0 || ssm_num_v_heads % ssm_num_k_heads != 0 {
            return Err(format!(
                "invalid qwen3_5 SSM head counts k={ssm_num_k_heads} v={ssm_num_v_heads}"
            ));
        }
        let ssm_inner_size = ssm_num_v_heads * ssm_v_head_dim;

        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .and_then(JsonValue::as_bool)
            .or_else(|| root.get("tie_word_embeddings").and_then(JsonValue::as_bool))
            .unwrap_or(true);
        let eos_token_ids = collect_qwen_eos_ids(tc, gen_cfg, tok_eos_id, tok_lookup);

        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            full_attention_interval,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rotary_dim,
            mrope_sections,
            rope_theta,
            rms_norm_eps,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_num_k_heads,
            ssm_num_v_heads,
            ssm_inner_size,
            tie_word_embeddings,
            eos_token_ids,
            qk_norm: true,
            gated_attention: true,
            attention_scale: Self::default_attention_scale(head_dim),
            moe: None,
            conv_mix: None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    Sliding,
    Full,
}

#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub use_double_wide_mlp: bool,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub sliding_window: usize,
    pub num_kv_shared_layers: usize,
    pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    pub rope_theta_sliding: f32,
    pub rope_theta_full: f32,
    pub partial_rotary_factor_full: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub layer_types: Vec<LayerType>,
}

impl Gemma4Config {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_u = |k: &str, def: usize| -> usize {
            tc.get(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            tc.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(def)
        };

        let num_hidden_layers = get_u("num_hidden_layers", 42);
        let layer_types = if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("full_attention") => LayerType::Full,
                    _ => LayerType::Sliding,
                })
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|i| if (i + 1) % 6 == 0 { LayerType::Full } else { LayerType::Sliding })
                .collect()
        };

        let rope = tc.get("rope_parameters");
        let rope_theta_sliding = rope
            .and_then(|r| r.get("sliding_attention"))
            .and_then(|s| s.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(10000.0);
        let rope_theta_full = rope
            .and_then(|r| r.get("full_attention"))
            .and_then(|s| s.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(1_000_000.0);
        let partial_rotary_factor_full = rope
            .and_then(|r| r.get("full_attention"))
            .and_then(|s| s.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(0.25);

        let eos_token_ids: Vec<u32> = tc
            .get("eos_token_ids")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
            .filter(|v: &Vec<u32>| !v.is_empty())
            .unwrap_or_else(|| {
                let eos_token_id = tc.get("eos_token_id").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
                vec![eos_token_id, 106, 50]
            });

        Ok(Self {
            vocab_size: get_u("vocab_size", 262144),
            hidden_size: get_u("hidden_size", 2560),
            intermediate_size: get_u("intermediate_size", 10240),
            use_double_wide_mlp: tc
                .get("use_double_wide_mlp")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            num_hidden_layers,
            num_attention_heads: get_u("num_attention_heads", 8),
            num_key_value_heads: get_u("num_key_value_heads", 2),
            head_dim: get_u("head_dim", 256),
            global_head_dim: get_u("global_head_dim", 512),
            sliding_window: get_u("sliding_window", 512),
            num_kv_shared_layers: get_u("num_kv_shared_layers", 18),
            hidden_size_per_layer_input: get_u("hidden_size_per_layer_input", 256),
            vocab_size_per_layer_input: get_u("vocab_size_per_layer_input", 262144),
            rms_norm_eps: get_f("rms_norm_eps", 1e-6),
            final_logit_softcapping: get_f("final_logit_softcapping", 30.0),
            rope_theta_sliding,
            rope_theta_full,
            partial_rotary_factor_full,
            tie_word_embeddings: tc
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            bos_token_id: tc.get("bos_token_id").and_then(|v| v.as_u64()).unwrap_or(2) as u32,
            eos_token_ids,
            layer_types,
        })
    }

    pub fn to_json_bytes(&self) -> Vec<u8> {
        let lt: Vec<&str> = self
            .layer_types
            .iter()
            .map(|t| match t {
                LayerType::Full => "\"full_attention\"",
                LayerType::Sliding => "\"sliding_attention\"",
            })
            .collect();
        let eos: Vec<String> = self.eos_token_ids.iter().map(|x| x.to_string()).collect();
        format!(
            concat!(
                "{{\"vocab_size\":{},\"hidden_size\":{},\"intermediate_size\":{},\"use_double_wide_mlp\":{},",
                "\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},",
                "\"head_dim\":{},\"global_head_dim\":{},\"sliding_window\":{},",
                "\"num_kv_shared_layers\":{},\"hidden_size_per_layer_input\":{},",
                "\"vocab_size_per_layer_input\":{},\"rms_norm_eps\":{},",
                "\"final_logit_softcapping\":{},\"tie_word_embeddings\":{},",
                "\"bos_token_id\":{},\"eos_token_ids\":[{}],\"layer_types\":[{}],",
                "\"rope_parameters\":{{\"sliding_attention\":{{\"rope_theta\":{}}},",
                "\"full_attention\":{{\"rope_theta\":{},\"partial_rotary_factor\":{}}}}}}}"
            ),
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.use_double_wide_mlp,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.global_head_dim,
            self.sliding_window,
            self.num_kv_shared_layers,
            self.hidden_size_per_layer_input,
            self.vocab_size_per_layer_input,
            self.rms_norm_eps,
            self.final_logit_softcapping,
            self.tie_word_embeddings,
            self.bos_token_id,
            eos.join(","),
            lt.join(","),
            self.rope_theta_sliding,
            self.rope_theta_full,
            self.partial_rotary_factor_full,
        )
        .into_bytes()
    }

    #[inline]
    pub fn first_kv_shared_layer(&self) -> usize {
        self.num_hidden_layers - self.num_kv_shared_layers
    }

    #[inline]
    pub fn is_kv_shared(&self, layer: usize) -> bool {
        layer >= self.first_kv_shared_layer()
    }

    #[inline]
    pub fn layer_intermediate_size(&self, layer: usize) -> usize {
        if self.use_double_wide_mlp && self.is_kv_shared(layer) {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    #[inline]
    pub fn max_intermediate_size(&self) -> usize {
        if self.use_double_wide_mlp && self.num_kv_shared_layers > 0 {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    #[inline]
    pub fn layer_head_dim(&self, layer: usize) -> usize {
        match self.layer_types[layer] {
            LayerType::Sliding => self.head_dim,
            LayerType::Full => self.global_head_dim,
        }
    }

    /// Returns the producer layer index whose KV cache `layer` reads from.
    /// For non-shared layers (< first_kv_shared_layer), returns `layer`.
    /// For shared layers (>= first_kv_shared_layer), returns the last non-shared layer of the same LayerType.
    pub fn kv_cache_layer(&self, layer: usize) -> usize {
        let first_shared = self.first_kv_shared_layer();
        if layer < first_shared {
            return layer;
        }
        let target = self.layer_types[layer];
        for i in (0..first_shared).rev() {
            if self.layer_types[i] == target {
                return i;
            }
        }
        0
    }
}

/// Generic Multi-Token Prediction (MTP) metadata parsed from GGUF KV metadata
/// (`{arch}.nextn_predict_layers`) or HuggingFace `config.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MtpMetadata {
    /// Architecture prefix from GGUF `general.architecture` (if present).
    pub arch: Option<String>,
    /// Base number of transformer layers (`n_layer`), so llama.cpp `nextn` layers live at
    /// `blk.{num_base_layers + i}.nextn.*`.
    pub num_base_layers: usize,
    /// Declared number of native MTP prediction layers (`0` when absent).
    pub nextn_predict_layers: usize,
}

impl MtpMetadata {
    /// Extract MTP metadata from a parsed [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        Self::from_gguf_kv(&gguf.metadata, 0)
    }

    /// Extract MTP metadata from a GGUF key-value map.
    ///
    /// Checks `{arch}.nextn_predict_layers` (llama.cpp standard), plus fallback keys
    /// `nextn_predict_layers` and `mtp.num_predict_layers`, and reads `{arch}.block_count`
    /// for `num_base_layers`.
    pub fn from_gguf_kv(metadata: &HashMap<String, GgufValue>, fallback_num_layers: usize) -> Self {
        let arch = metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .map(|s| s.to_string());

        let num_base_layers = arch
            .as_deref()
            .and_then(|a| metadata.get(&format!("{a}.block_count")))
            .and_then(GgufValue::as_usize)
            .unwrap_or(fallback_num_layers);

        let nextn_predict_layers = arch
            .as_deref()
            .and_then(|a| metadata.get(&format!("{a}.nextn_predict_layers")))
            .and_then(GgufValue::as_usize)
            .or_else(|| {
                metadata
                    .get("nextn_predict_layers")
                    .and_then(GgufValue::as_usize)
            })
            .or_else(|| {
                metadata
                    .get("mtp.num_predict_layers")
                    .and_then(GgufValue::as_usize)
            })
            .unwrap_or(0);

        Self {
            arch,
            num_base_layers,
            nextn_predict_layers,
        }
    }

    /// Extract MTP metadata from HuggingFace / `.aegon` JSON config bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes)?;
        let tc = root.get("text_config").unwrap_or(&root);
        let num_base_layers = tc
            .get("num_hidden_layers")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let nextn_predict_layers = tc
            .get("num_nextn_predict_layers")
            .and_then(|v| v.as_usize())
            .or_else(|| tc.get("nextn_predict_layers").and_then(|v| v.as_usize()))
            .or_else(|| tc.get("mtp_num_hidden_layers").and_then(|v| v.as_usize()))
            .unwrap_or(0);
        let arch = tc
            .get("model_type")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        Ok(Self {
            arch,
            num_base_layers,
            nextn_predict_layers,
        })
    }

    #[inline]
    pub const fn has_mtp(&self) -> bool {
        self.nextn_predict_layers > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_top_k_setting_order_and_limits() {
        let r = resolve_moe_top_k;
        assert_eq!(r(None, None, 12, 16), Ok(12));
        assert_eq!(r(None, Some(" "), 12, 16), Ok(12));
        assert_eq!(r(None, Some("10"), 12, 16), Ok(10));
        assert_eq!(r(Some(16), Some("10"), 12, 16), Ok(16));
        for bad in ["0", "17", "x", "-1"] {
            assert!(r(None, Some(bad), 12, 16).unwrap_err().contains("AEGON_MOE_TOP_K"), "{bad}");
        }
        assert!(r(Some(17), None, 12, 16).is_err());

        let inner = with_moe_top_k(Some(10), || {
            with_moe_top_k(None, || MOE_TOP_K.with(|c| c.get()));
            MOE_TOP_K.with(|c| c.get())
        });
        assert_eq!(inner, Some(10));
        assert_eq!(MOE_TOP_K.with(|c| c.get()), None);
    }

    #[test]
    fn qwen35_mrope_sections_json_roundtrip_and_legacy_default() {
        let legacy = br#"{"vocab_size":248320,"hidden_size":2048,"rotary_dim":64}"#;
        let cfg = Qwen35Config::from_json_bytes(legacy).unwrap();
        assert_eq!(cfg.mrope_sections, [11, 11, 10]);

        let mut custom = cfg.clone();
        custom.mrope_sections = [12, 10, 10];
        let rt = Qwen35Config::from_json_bytes(&custom.to_json_bytes()).unwrap();
        assert_eq!(rt.mrope_sections, [12, 10, 10]);
    }
}

#[cfg(test)]
mod moe_config_tests {
    use super::*;

    #[test]
    fn moe_json_round_trips_and_is_absent_by_default() {
        let base = Qwen35Config::from_json_bytes(b"{}").unwrap();
        assert!(base.moe.is_none() && !base.is_moe_layer(27));
        assert!(!String::from_utf8(base.to_json_bytes()).unwrap().contains("moe"));
        let moe = MoeFfnConfig {
            num_experts: 160, top_k: 16, expert_intermediate: 512, shared_intermediate: 512,
            first_moe_layer: 1, routed_scaling: 3.66, norm_eps: 1e-20,
        };
        let cfg = Qwen35Config { moe: Some(moe.clone()), ..base };
        let back = Qwen35Config::from_json_bytes(&cfg.to_json_bytes()).unwrap();
        assert_eq!(back.moe, Some(moe));
        assert!(!back.is_moe_layer(0) && back.is_moe_layer(1));
    }

    #[test]
    fn conv_mix_json_round_trips_and_is_absent_by_default() {
        use DenseLayerKind::*;
        let base = Qwen35Config::from_json_bytes(b"{}").unwrap();
        assert!(!String::from_utf8(base.to_json_bytes()).unwrap().contains("conv_mix"));
        assert_eq!((base.layer_kind(0), base.layer_kind(3)), (DeltaNet, FullAttn));
        let mix = ConvMixConfig {
            layer_kinds: vec![ShortConv, FullAttn, SlidingAttn],
            conv_kernel: 7, sandwich_norm: true, head_gate: true, sliding_window: 256, sliding_rope_theta: 1e4,
        };
        let cfg = Qwen35Config {
            num_hidden_layers: 3, head_dim: 128, rotary_dim: 64, rope_theta: 1000.0,
            conv_mix: Some(mix.clone()), ..base
        };
        let back = Qwen35Config::from_json_bytes(&cfg.to_json_bytes()).unwrap();
        assert_eq!(back.conv_mix, Some(mix));
        assert_eq!(back.rope_for_layer(1), (64, 1000.0));
        assert_eq!(back.rope_for_layer(2), (128, 1e4));
        assert!(back.is_full_attention(1) && !back.is_full_attention(2));
    }
}
