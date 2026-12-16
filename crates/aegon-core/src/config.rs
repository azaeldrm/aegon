//! Model configurations (Gemma 4 & Qwen3.5) parsed from HuggingFace `config.json` or GGUF metadata.

use crate::json::parse_json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Gemma4,
    Qwen35,
    Qwen4Moe,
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
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_num_k_heads: usize,
    pub ssm_num_v_heads: usize,
    pub ssm_inner_size: usize,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
}

impl Qwen35Config {
    #[inline]
    pub fn is_full_attention(&self, layer: usize) -> bool {
        (layer + 1) % self.full_attention_interval == 0
    }

    #[inline]
    pub fn ssm_qkv_dim(&self) -> usize {
        2 * self.ssm_num_k_heads * self.ssm_state_size + self.ssm_inner_size
    }

    #[inline]
    pub fn ssm_v_head_dim(&self) -> usize {
        self.ssm_inner_size / self.ssm_num_v_heads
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

        let eos_token_id = tc.get("eos_token_id").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
        let eos_token_ids = vec![eos_token_id, 106, 50];

        Ok(Self {
            vocab_size: get_u("vocab_size", 262144),
            hidden_size: get_u("hidden_size", 2560),
            intermediate_size: get_u("intermediate_size", 10240),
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

    #[inline]
    pub fn first_kv_shared_layer(&self) -> usize {
        self.num_hidden_layers - self.num_kv_shared_layers
    }

    #[inline]
    pub fn is_kv_shared(&self, layer: usize) -> bool {
        layer >= self.first_kv_shared_layer()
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
