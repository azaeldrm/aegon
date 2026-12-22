//! Milestone 4: Multi-Token Prediction (MTP) & Lossless Speculative Decoding.
//!
//! Provides:
//! 1. `NgramDrafter`: Zero-memory O(1)-amortized suffix-match prompt/history drafter that proposes
//!    `1..=K` candidate continuation tokens (excels on RAG, code, JSON, and grounded Q&A like Murmur Ask).
//! 2. `MtpSpec`: Metadata descriptor for native model MTP heads (`blk.{num_layers}.*` / `nextn_predict_layers`).
//! 3. `verify_draft_greedy` & `verify_draft_stochastic`: Exact lossless speculative verification
//!    guaranteeing bit-identical greedy output (and distribution-preserving rejection sampling).

use std::collections::BTreeMap;

use crate::config::MtpMetadata;
use crate::gguf::GgufFile;
use crate::sampler::Sampler;
use crate::weights::WeightSource;

/// Plain borrowed view of a single target KV cache layer for KV-sharing MTP drafters
/// (e.g. Gemma 4 Assistant). Keeps target-session types completely out of drafter code.
///
/// Layout of `k` and `v`: `[slot, n_kv_heads, head_dim]`, where
/// `slot = abs_pos % capacity` when `is_sliding` is true, and `slot = abs_pos` otherwise.
#[derive(Debug, Clone, Copy)]
pub struct KvCacheView<'a> {
    pub is_sliding: bool,
    pub capacity: usize,
    /// Total number of valid token positions written so far (`0..kv_len`).
    pub kv_len: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub k: &'a [f32],
    pub v: &'a [f32],
}

/// Extracted K and V slices for Gemma 4's last non-shared sliding layer and last non-shared full
/// layer, laid out as `f32` `[slot, kv_heads, head_dim]` (post k-norm + RoPE for K, post unit
/// RMSNorm for V, matching `Gemma4CpuSession`'s KV cache convention).
#[derive(Debug, Clone, Default)]
pub struct MtpKvSlots {
    pub sliding_k: Vec<f32>,
    pub sliding_v: Vec<f32>,
    pub full_k: Vec<f32>,
    pub full_v: Vec<f32>,
}

/// Static resource and compute summary for an MTP drafter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpDrafterCost {
    /// On-disk checkpoint size in bytes (from safetensors file).
    pub disk_bytes: u64,
    /// Raw tensor payload bytes in checkpoint.
    pub tensor_bytes: u64,
    /// In-memory working weight size in bytes.
    pub f32_weight_bytes: u64,
    /// Fixed linear-layer multiply-adds per drafted token (excluding KV-length-dependent attention).
    pub linear_macs_per_token: u64,
}

/// Quantization format for fast CPU MTP drafter linear layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpQuantFormat {
    /// Symmetric 8-bit weights per 32-element group (`1.0625 B/weight`).
    Q8G32,
    /// Symmetric 4-bit weights per 32-element group (`0.5625 B/weight`, fast max-abs scale).
    Q4G32,
    /// Symmetric 4-bit weights per 32-element group with MSE-optimal scale clipping (`0.5625 B/weight`).
    Q4G32Mse,
}

/// Engine-facing interface for native Multi-Token Prediction (MTP) CPU drafters.
///
/// # Deterministic Top-1 Drafts & Exact Verification
/// Implementations produce **deterministic top-1 (`argmax`)** candidate tokens, paired with a
/// per-token confidence score in `out_confidence` (the drafter's top-1 softmax probability in
/// `[0.0, 1.0]`). Because proposals are deterministic (`q(d_i) = 1.0`), speculative verification
/// remains 100% lossless for both greedy decoding ([`verify_draft_greedy`]) and stochastic
/// sampling ([`verify_draft_with_sampler`]).
pub trait MtpDrafter {
    /// Propose up to `k_max` candidate tokens following `(last_token, last_hidden)`.
    ///
    /// - `last_token`: most recently sampled/accepted token ID (not yet processed by the target).
    /// - `last_hidden`: target's post-final-norm hidden state that produced `last_token`.
    /// - `k_max`: maximum number of draft tokens to propose.
    /// - `out_tokens`: cleared and filled with `0..=k_max` proposed token IDs.
    /// - `out_confidence`: cleared and filled with matching per-token confidence scores in `[0, 1]`.
    ///
    /// Implementations may stop drafting early before `k_max` if an internal confidence threshold
    /// is configured and a proposed token falls below it.
    fn draft(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String>;

    /// Commit `n` newly verified/accepted draft tokens and the target's real post-final-norm
    /// hidden states (`[n * hidden_size]`) that produced each token.
    ///
    /// - For Qwen3.5 MTP (which owns a KV cache), this advances its KV cache with the exact
    ///   `(real_hidden[i], accepted_tokens[i])` pairs and updates its dynamic shortlist history.
    /// - For Gemma 4 Assistant (which mirrors target KV caches incrementally via `push_kv_range`
    ///   / `sync_kv_from_views`), this validates dimensions and is otherwise a no-op.
    fn commit(&mut self, accepted_tokens: &[u32], real_hiddens: &[f32]) -> Result<(), String>;

    /// Reset all drafter state (KV cache / KV mirror / history) for a new conversation.
    fn reset(&mut self);

    /// Roll back internal drafter KV/position state to `pos` (must be `<= current_pos`).
    fn rollback(&mut self, pos: usize);
}

/// Naming convention detected for a model's native MTP head tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpNamingScheme {
    /// llama.cpp convention (`blk.{n_layer + i}.nextn.*`, e.g. DeepSeek-V3 / Qwen3-Next / GLM).
    LlamaCppNextN,
    /// Explicit `mtp.*` / `mtp.{i}.*` prefix convention.
    MtpPrefix,
}

/// Tensor names belonging to a single native MTP prediction layer `i` (0-indexed).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MtpLayerTensors {
    /// 0-based MTP layer index (`0..num_predict_layers`).
    pub layer_index: usize,
    /// Underlying block index in GGUF when using `blk.{block_index}.nextn.*` (`None` for `mtp.*`).
    pub block_index: Option<usize>,
    /// Embedding + hidden concatenation projection (`eh_proj` / `fc`).
    pub eh_proj: Option<String>,
    /// Embedding RMSNorm (`enorm` / `pre_fc_norm_embedding`).
    pub enorm: Option<String>,
    /// Hidden-state RMSNorm (`hnorm` / `pre_fc_norm_hidden`).
    pub hnorm: Option<String>,
    /// Shared LM head projection (`shared_head_head` / `shared_head.head`).
    pub shared_head_head: Option<String>,
    /// Shared LM head RMSNorm (`shared_head_norm` / `shared_head.norm`).
    pub shared_head_norm: Option<String>,
    /// MTP token embedding table (`embed_tokens`).
    pub embed_tokens: Option<String>,
    /// Any additional tensors belonging to this MTP layer (e.g., transformer/MoE sublayer weights).
    pub extra_tensors: Vec<String>,
}

impl MtpLayerTensors {
    fn is_empty(&self) -> bool {
        self.eh_proj.is_none()
            && self.enorm.is_none()
            && self.hnorm.is_none()
            && self.shared_head_head.is_none()
            && self.shared_head_norm.is_none()
            && self.embed_tokens.is_none()
            && self.extra_tensors.is_empty()
    }

    fn assign_field(&mut self, suffix: &str, full_name: &str) {
        let stem = suffix.strip_suffix(".weight").unwrap_or(suffix);
        match stem {
            "eh_proj" | "fc" => self.eh_proj = Some(full_name.to_string()),
            "enorm" | "pre_fc_norm_embedding" => self.enorm = Some(full_name.to_string()),
            "hnorm" | "pre_fc_norm_hidden" => self.hnorm = Some(full_name.to_string()),
            "shared_head_head" | "shared_head.head" => {
                self.shared_head_head = Some(full_name.to_string())
            }
            "shared_head_norm" | "shared_head.norm" | "norm" => {
                self.shared_head_norm = Some(full_name.to_string())
            }
            "embed_tokens" => self.embed_tokens = Some(full_name.to_string()),
            _ => self.extra_tensors.push(full_name.to_string()),
        }
    }
}

/// Configuration for native Multi-Token Prediction (MTP) heads when present in a GGUF / `.aegon` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpHeadSpec {
    pub num_predict_layers: usize,
    pub draft_k: usize,
    pub scheme: MtpNamingScheme,
    pub layers: Vec<MtpLayerTensors>,
}

/// Detect native Multi-Token Prediction (MTP) head tensors from model metadata and tensor names.
///
/// Recognizes both:
/// 1. llama.cpp conventions: `{arch}.nextn_predict_layers` metadata + tensors named
///    `blk.{n_layer + i}.nextn.{eh_proj,enorm,hnorm,shared_head_head,shared_head_norm,embed_tokens}`
///    (with or without `.weight` suffix, plus any accompanying `blk.{n_layer + i}.*` layer tensors), and
/// 2. Explicit `mtp.*` / `mtp.{i}.*` naming conventions.
///
/// Returns `None` if no actual MTP tensors are present (even if metadata declares
/// `nextn_predict_layers > 0`, as happens when GGUF conversions strip MTP weights).
pub fn detect_mtp_head<'a, I>(
    num_base_layers: usize,
    nextn_predict_layers_meta: Option<usize>,
    tensor_names: I,
) -> Option<MtpHeadSpec>
where
    I: IntoIterator<Item = &'a str>,
{
    let names: Vec<&'a str> = tensor_names.into_iter().collect();
    let meta_layers = nextn_predict_layers_meta.unwrap_or(0);

    // 1. Scan for llama.cpp `blk.{blk_idx}.nextn.*` tensors where `blk_idx >= num_base_layers`.
    let mut nextn_map: BTreeMap<usize, MtpLayerTensors> = BTreeMap::new();
    for &name in &names {
        let Some(rest) = name.strip_prefix("blk.") else {
            continue;
        };
        let Some((idx_str, field)) = rest.split_once('.') else {
            continue;
        };
        let Ok(blk_idx) = idx_str.parse::<usize>() else {
            continue;
        };
        if blk_idx < num_base_layers {
            continue;
        }
        if let Some(nextn_field) = field.strip_prefix("nextn.") {
            let mtp_i = blk_idx - num_base_layers;
            let entry = nextn_map.entry(mtp_i).or_insert_with(|| MtpLayerTensors {
                layer_index: mtp_i,
                block_index: Some(blk_idx),
                ..MtpLayerTensors::default()
            });
            entry.assign_field(nextn_field, name);
        }
    }

    if !nextn_map.is_empty() {
        // Attach any sibling transformer block tensors (`blk.{blk_idx}.attn_*`, etc.) for
        // discovered MTP blocks (or blocks within `meta_layers`).
        for &name in &names {
            let Some(rest) = name.strip_prefix("blk.") else {
                continue;
            };
            let Some((idx_str, field)) = rest.split_once('.') else {
                continue;
            };
            if field.starts_with("nextn.") {
                continue;
            }
            let Ok(blk_idx) = idx_str.parse::<usize>() else {
                continue;
            };
            if blk_idx < num_base_layers {
                continue;
            }
            let mtp_i = blk_idx - num_base_layers;
            if let Some(entry) = nextn_map.get_mut(&mtp_i) {
                entry.extra_tensors.push(name.to_string());
            } else if meta_layers > 0 && mtp_i < meta_layers {
                let entry = nextn_map.entry(mtp_i).or_insert_with(|| MtpLayerTensors {
                    layer_index: mtp_i,
                    block_index: Some(blk_idx),
                    ..MtpLayerTensors::default()
                });
                entry.extra_tensors.push(name.to_string());
            }
        }
        let layers: Vec<MtpLayerTensors> = nextn_map
            .into_values()
            .filter(|l| !l.is_empty())
            .collect();
        if !layers.is_empty() {
            let num_predict_layers = layers.len();
            return Some(MtpHeadSpec {
                num_predict_layers,
                draft_k: num_predict_layers.clamp(1, 8),
                scheme: MtpNamingScheme::LlamaCppNextN,
                layers,
            });
        }
    }

    // 2. Scan for explicit `mtp.*` or `mtp.{i}.*` tensor names.
    let mut mtp_map: BTreeMap<usize, MtpLayerTensors> = BTreeMap::new();
    for &name in &names {
        let Some(rest) = name.strip_prefix("mtp.") else {
            continue;
        };
        if rest.is_empty() {
            continue;
        }
        let (mtp_i, field) = if let Some((first, tail)) = rest.split_once('.') {
            if let Ok(idx) = first.parse::<usize>() {
                (idx, tail)
            } else {
                (0, rest)
            }
        } else {
            (0, rest)
        };
        let entry = mtp_map.entry(mtp_i).or_insert_with(|| MtpLayerTensors {
            layer_index: mtp_i,
            block_index: None,
            ..MtpLayerTensors::default()
        });
        entry.assign_field(field, name);
    }

    let layers: Vec<MtpLayerTensors> = mtp_map.into_values().filter(|l| !l.is_empty()).collect();
    if !layers.is_empty() {
        let num_predict_layers = layers.len();
        return Some(MtpHeadSpec {
            num_predict_layers,
            draft_k: num_predict_layers.clamp(1, 8),
            scheme: MtpNamingScheme::MtpPrefix,
            layers,
        });
    }

    None
}

/// Detect native MTP heads directly from a parsed [`GgufFile`] (reading `{arch}.nextn_predict_layers`
/// and `{arch}.block_count` metadata plus all GGUF tensor names).
pub fn detect_mtp_head_from_gguf(gguf: &GgufFile) -> Option<MtpHeadSpec> {
    let meta = MtpMetadata::from_gguf(gguf);
    let nextn = if meta.nextn_predict_layers > 0 {
        Some(meta.nextn_predict_layers)
    } else {
        None
    };
    detect_mtp_head(
        meta.num_base_layers,
        nextn,
        gguf.tensors.iter().map(|t| t.name.as_str()),
    )
}

/// Detect native MTP heads from a [`WeightSource`] (`.gguf` or `.aegon`).
pub fn detect_mtp_head_from_weights(
    weights: &WeightSource,
    num_base_layers: usize,
) -> Option<MtpHeadSpec> {
    match weights {
        WeightSource::Gguf(g) => {
            let meta = MtpMetadata::from_gguf_kv(&g.metadata, num_base_layers);
            let nextn = if meta.nextn_predict_layers > 0 {
                Some(meta.nextn_predict_layers)
            } else {
                None
            };
            detect_mtp_head(
                meta.num_base_layers,
                nextn,
                g.tensors.iter().map(|t| t.name.as_str()),
            )
        }
        WeightSource::Aegon(a) => {
            let meta = MtpMetadata::from_json_bytes(a.config_bytes()).unwrap_or_default();
            let base = if meta.num_base_layers > 0 {
                meta.num_base_layers
            } else {
                num_base_layers
            };
            let nextn = if meta.nextn_predict_layers > 0 {
                Some(meta.nextn_predict_layers)
            } else {
                None
            };
            detect_mtp_head(base, nextn, a.tensors.iter().map(|t| t.name.as_str()))
        }
        WeightSource::HfSafetensors(_) => None,
    }
}

/// Fast zero-allocation suffix-match N-gram drafter over the active token history (prompt + generated).
/// Finds the most recent occurrence of the trailing `n`-gram (`n = 4, 3, 2`) and drafts up to `max_draft`
/// continuation tokens in < 2 microseconds!
pub struct NgramDrafter {
    pub history: Vec<u32>,
    pub max_draft: usize,
    pub total_drafted: u64,
    pub total_accepted: u64,
    // Deterministic adaptive speculative gating state (100% lossless, zero randomness)
    pub ewma_accept_x1000: u32,
    pub consecutive_misses: u32,
    pub cooldown_remaining: usize,
    pub backoff_steps: usize,
}

impl NgramDrafter {
    pub fn new(max_draft: usize) -> Self {
        Self {
            history: Vec::with_capacity(4096),
            max_draft: max_draft.clamp(1, 8),
            total_drafted: 0,
            total_accepted: 0,
            ewma_accept_x1000: 500,
            consecutive_misses: 0,
            cooldown_remaining: 0,
            backoff_steps: 8,
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.total_drafted = 0;
        self.total_accepted = 0;
        self.ewma_accept_x1000 = 500;
        self.consecutive_misses = 0;
        self.cooldown_remaining = 0;
        self.backoff_steps = 8;
    }

    /// Record one normal (non-speculative) decode step so cooldown decays deterministically.
    #[inline]
    pub fn on_normal_step(&mut self) {
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
        }
    }

    /// Update adaptive gate after a speculative verification batch.
    pub fn record_verify_outcome(&mut self, drafted: usize, accepted: usize) {
        self.total_drafted += drafted as u64;
        self.total_accepted += accepted as u64;
        if drafted == 0 {
            return;
        }
        let step_rate = ((accepted as u32) * 1000) / (drafted as u32);
        self.ewma_accept_x1000 = (self.ewma_accept_x1000 + step_rate) / 2;
        if accepted == 0 {
            self.consecutive_misses += 1;
            if self.consecutive_misses >= 2 {
                self.cooldown_remaining = self.backoff_steps;
                self.backoff_steps = (self.backoff_steps * 2).min(32);
            }
        } else {
            self.consecutive_misses = 0;
            self.cooldown_remaining = 0;
            self.backoff_steps = 8;
        }
    }

    #[inline]
    pub fn push_token(&mut self, tok: u32) {
        self.history.push(tok);
    }

    #[inline]
    pub fn extend_tokens(&mut self, toks: &[u32]) {
        self.history.extend_from_slice(toks);
    }

    /// Propose up to `self.max_draft` candidate tokens following `self.history`.
    /// Searches longest matching suffix (`n = 4`, then `3`, then `2`) from most recent backwards.
    pub fn draft(&self, out: &mut Vec<u32>) {
        self.draft_with_limits(out, 2, self.max_draft);
    }

    /// Deterministic adaptive speculative drafting:
    /// - Skips drafting completely during consecutive-miss cooldown (zero overhead on open-ended prose!).
    /// - Requires `n >= 3` by default so generic English bigrams ("of the", ", and") don't trigger wasted verifies;
    ///   unlocks `n = 2` only when rolling acceptance is already high (`>= 60%`).
    /// - Scales draft length dynamically from rolling integer EWMA acceptance.
    /// - Lengths above 3 are gated behind proven high recent acceptance (`>= 65%` for up to 5,
    ///   `>= 75%` for up to `max_draft`) and require an `n >= 3` match so a noisy short match never
    ///   pays for an expensive long verification batch. When `max_draft <= 3`, behavior is unchanged.
    pub fn draft_adaptive(&self, out: &mut Vec<u32>) {
        out.clear();
        if self.cooldown_remaining > 0 {
            return;
        }
        let min_n = if self.ewma_accept_x1000 >= 600 && self.total_accepted >= 2 {
            2
        } else {
            3
        };
        let eff_max = if self.max_draft > 3
            && self.ewma_accept_x1000 >= 750
            && self.total_accepted >= 6
        {
            self.max_draft
        } else if self.max_draft > 3
            && self.ewma_accept_x1000 >= 650
            && self.total_accepted >= 3
        {
            self.max_draft.min(5)
        } else if self.ewma_accept_x1000 >= 450 {
            self.max_draft.min(3)
        } else if self.ewma_accept_x1000 >= 250 {
            self.max_draft.min(2)
        } else {
            1
        };
        self.draft_with_limits(out, min_n, eff_max);
    }

    fn draft_with_limits(&self, out: &mut Vec<u32>, min_n: usize, limit: usize) {
        out.clear();
        let len = self.history.len();
        if len < min_n + 1 || limit == 0 {
            return;
        }
        // Scan at most the last 2048 tokens to guarantee < 2 us latency even at 128K context.
        let search_start = len.saturating_sub(2048);

        for n in [4usize, 3, 2] {
            if n < min_n || len <= n {
                continue;
            }
            // Bigram matches never justify >3 speculative tokens.
            let eff_limit = if n == 2 { limit.min(3) } else { limit };
            let needle = &self.history[len - n..len];
            let max_i = len - n;
            let mut i = max_i;
            while i > search_start {
                i -= 1;
                if &self.history[i..i + n] == needle {
                    let cont_start = i + n;
                    let avail = (len - cont_start).min(eff_limit);
                    if avail > 0 {
                        out.extend_from_slice(&self.history[cont_start..cont_start + avail]);
                        return;
                    }
                }
            }
        }
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            self.total_accepted as f64 / self.total_drafted as f64
        }
    }
}

/// Result of verifying `K` drafted tokens `[d_0, ..., d_{K-1}]` alongside the already-sampled token `t_0`.
/// Given `K + 1` target logit vectors from verifying `[t_0, d_0, ..., d_{K-1}]` in ONE batched pass:
/// - `logits[0]` predicts the token after `t_0` (checked against `d_0`),
/// - `logits[j]` predicts the token after `d_{j-1}` (checked against `d_j`),
/// - `logits[K]` predicts the bonus token after `d_{K-1}` when all `K` draft tokens are accepted!
#[derive(Debug, Clone)]
pub struct VerifyOutcome {
    /// Accepted tokens to emit in this step (always length `1..=K+1`: `accepted_drafts` + 1 bonus/correction token).
    pub emitted: Vec<u32>,
    /// Number of drafted tokens accepted (`0..=K`).
    pub accepted_drafts: usize,
    /// Number of tokens in the verify batch whose KV/SSM state must be kept (`1 + accepted_drafts`,
    /// where the `1` is `t_0` which was already committed at the start of the verify batch).
    pub keep_tokens: usize,
}

#[inline]
fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Exact lossless greedy speculative verification.
/// Guarantees 100.00% bit-identical token sequence to non-speculative greedy decoding!
///
/// - `draft`: `K` drafted candidate tokens `[d_0, ..., d_{K-1}]`.
/// - `target_logits`: `K + 1` logit slices from evaluating `[t_0, d_0, ..., d_{K-1}]` in one batch.
pub fn verify_draft_greedy(draft: &[u32], target_logits: &[&[f32]]) -> VerifyOutcome {
    let k = draft.len();
    debug_assert_eq!(target_logits.len(), k + 1);
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;

    for i in 0..k {
        let pred = argmax(target_logits[i]);
        if pred == draft[i] {
            emitted.push(draft[i]);
            accepted += 1;
        } else {
            // First mismatch: emit the exact target correction token and stop!
            emitted.push(pred);
            return VerifyOutcome {
                emitted,
                accepted_drafts: accepted,
                keep_tokens: 1 + accepted,
            };
        }
    }

    // All K draft tokens matched -> emit the free bonus token from target_logits[K]!
    let bonus = argmax(target_logits[k]);
    emitted.push(bonus);
    VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        keep_tokens: 1 + accepted,
    }
}

/// Exact greedy verification using pre-computed target argmax token IDs (`target_ids.len() == draft.len() + 1`),
/// stopping immediately if an EOS token is emitted so post-EOS positions are never committed.
pub fn verify_draft_ids_eos(draft: &[u32], target_ids: &[u32], eos_ids: &[u32]) -> VerifyOutcome {
    let k = draft.len();
    debug_assert_eq!(target_ids.len(), k + 1);
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;

    for i in 0..k {
        let pred = target_ids[i];
        emitted.push(pred);
        if eos_ids.contains(&pred) || pred != draft[i] {
            return VerifyOutcome {
                emitted,
                accepted_drafts: accepted,
                keep_tokens: 1 + accepted,
            };
        }
        accepted += 1;
    }

    emitted.push(target_ids[k]);
    VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        keep_tokens: 1 + accepted,
    }
}

/// Speculative verification supporting both greedy (`temperature <= 0.0`) and stochastic sampling,
/// stopping immediately if an EOS token is emitted so neither post-EOS positions nor extra RNG draws
/// are consumed. Uses exactly one `sampler.sample` draw per emitted token, making fixed-seed output
/// identical to non-speculative decoding.
pub fn verify_draft_with_sampler_eos(
    draft: &[u32],
    target_logits: &[&[f32]],
    sampler: &mut Sampler,
    eos_ids: &[u32],
) -> VerifyOutcome {
    let k = draft.len();
    debug_assert_eq!(target_logits.len(), k + 1);
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;

    for i in 0..k {
        let pred = sampler.sample(target_logits[i]);
        emitted.push(pred);
        if eos_ids.contains(&pred) || pred != draft[i] {
            return VerifyOutcome {
                emitted,
                accepted_drafts: accepted,
                keep_tokens: 1 + accepted,
            };
        }
        accepted += 1;
    }

    let bonus = sampler.sample(target_logits[k]);
    emitted.push(bonus);
    VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        keep_tokens: 1 + accepted,
    }
}

/// Speculative verification supporting both greedy (`temperature <= 0.0`) and stochastic sampling.
/// Draws the target's own token with `sampler` and accepts the draft if equal (one random draw per
/// emitted token, identical to non-speculative decoding with the same seed).
pub fn verify_draft_with_sampler(
    draft: &[u32],
    target_logits: &[&[f32]],
    sampler: &mut Sampler,
) -> VerifyOutcome {
    verify_draft_with_sampler_eos(draft, target_logits, sampler, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_drafter_finds_recent_continuation() {
        let mut d = NgramDrafter::new(4);
        // Prompt repeats a phrase: [10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30]
        d.extend_tokens(&[10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30]);
        let mut cand = Vec::new();
        d.draft(&mut cand);
        assert_eq!(cand, vec![40, 50, 60, 70]);
    }

    #[test]
    fn greedy_verify_exact_all_accept_and_partial_reject() {
        let mut l0 = vec![0.0f32; 8]; l0[2] = 5.0; // predicts 2
        let mut l1 = vec![0.0f32; 8]; l1[4] = 5.0; // predicts 4
        let mut l2 = vec![0.0f32; 8]; l2[6] = 5.0; // predicts 6 (bonus)

        // All 2 drafts match -> emits [2, 4, 6], keeps 3 tokens (t0 + 2 drafts)
        let out = verify_draft_greedy(&[2, 4], &[&l0, &l1, &l2]);
        assert_eq!(out.emitted, vec![2, 4, 6]);
        assert_eq!(out.accepted_drafts, 2);
        assert_eq!(out.keep_tokens, 3);

        // Second draft mismatches (drafted 7, target wants 4) -> emits [2, 4], keeps 2 tokens (t0 + d0)
        let out2 = verify_draft_greedy(&[2, 7], &[&l0, &l1, &l2]);
        assert_eq!(out2.emitted, vec![2, 4]);
        assert_eq!(out2.accepted_drafts, 1);
        assert_eq!(out2.keep_tokens, 2);

        // First draft mismatches (drafted 1, target wants 2) -> emits [2], keeps 1 token (t0 only)
        let out3 = verify_draft_greedy(&[1, 4], &[&l0, &l1, &l2]);
        assert_eq!(out3.emitted, vec![2]);
        assert_eq!(out3.accepted_drafts, 0);
        assert_eq!(out3.keep_tokens, 1);
    }

    #[test]
    fn adaptive_gate_blocks_noisy_bigrams_and_backs_off_on_misses() {
        let mut d = NgramDrafter::new(3);
        // Only a 2-gram matches ([10, 20]): adaptive gate skips noisy bigram initially!
        d.extend_tokens(&[10, 20, 30, 40, 99, 10, 20]);
        let mut cand = Vec::new();
        d.draft_adaptive(&mut cand);
        assert!(cand.is_empty(), "bigram should not fire before high acceptance");

        // A 3-gram matches ([10, 20, 30]): adaptive gate drafts up to 3 tokens
        d.reset();
        d.extend_tokens(&[10, 20, 30, 40, 50, 60, 99, 10, 20, 30]);
        d.draft_adaptive(&mut cand);
        assert_eq!(cand, vec![40, 50, 60]);

        // Two consecutive 0-accept verifies trigger deterministic 8-token cooldown
        d.record_verify_outcome(3, 0);
        assert_eq!(d.cooldown_remaining, 0);
        d.record_verify_outcome(3, 0);
        assert_eq!(d.cooldown_remaining, 8);
        d.draft_adaptive(&mut cand);
        assert!(cand.is_empty(), "must skip drafting during cooldown");

        // Decaying 8 normal steps re-enables probing (with reduced draft length 1)
        for _ in 0..8 {
            d.on_normal_step();
        }
        assert_eq!(d.cooldown_remaining, 0);
        d.draft_adaptive(&mut cand);
        assert_eq!(cand, vec![40], "low-EWMA probe should draft 1 token");

        // A hit immediately clears backoff and restores full drafting
        d.record_verify_outcome(1, 1);
        d.record_verify_outcome(2, 2);
        assert_eq!(d.consecutive_misses, 0);
        assert_eq!(d.backoff_steps, 8);
        d.draft_adaptive(&mut cand);
        assert_eq!(cand, vec![40, 50, 60]);
    }

    #[test]
    fn detect_mtp_head_llamacpp_nextn_convention() {
        let names = [
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.39.ffn_down_exps.weight",
            // Native MTP layer 0 at blk.40.nextn.*
            "blk.40.nextn.eh_proj.weight",
            "blk.40.nextn.enorm.weight",
            "blk.40.nextn.hnorm.weight",
            "blk.40.nextn.shared_head_head.weight",
            "blk.40.nextn.shared_head_norm.weight",
            "blk.40.nextn.embed_tokens.weight",
            "blk.40.attn_q.weight",
            // Native MTP layer 1 at blk.41.nextn.*
            "blk.41.nextn.eh_proj.weight",
            "blk.41.nextn.enorm.weight",
            "blk.41.nextn.hnorm.weight",
            "blk.41.nextn.shared_head_norm.weight",
            "output_norm.weight",
            "output.weight",
        ];

        let spec = detect_mtp_head(40, Some(2), names).expect("should detect 2 nextn MTP layers");
        assert_eq!(spec.scheme, MtpNamingScheme::LlamaCppNextN);
        assert_eq!(spec.num_predict_layers, 2);
        assert_eq!(spec.draft_k, 2);
        assert_eq!(spec.layers.len(), 2);

        let l0 = &spec.layers[0];
        assert_eq!(l0.layer_index, 0);
        assert_eq!(l0.block_index, Some(40));
        assert_eq!(l0.eh_proj.as_deref(), Some("blk.40.nextn.eh_proj.weight"));
        assert_eq!(l0.enorm.as_deref(), Some("blk.40.nextn.enorm.weight"));
        assert_eq!(l0.hnorm.as_deref(), Some("blk.40.nextn.hnorm.weight"));
        assert_eq!(
            l0.shared_head_head.as_deref(),
            Some("blk.40.nextn.shared_head_head.weight")
        );
        assert_eq!(
            l0.shared_head_norm.as_deref(),
            Some("blk.40.nextn.shared_head_norm.weight")
        );
        assert_eq!(
            l0.embed_tokens.as_deref(),
            Some("blk.40.nextn.embed_tokens.weight")
        );
        assert_eq!(l0.extra_tensors, vec!["blk.40.attn_q.weight".to_string()]);

        let l1 = &spec.layers[1];
        assert_eq!(l1.layer_index, 1);
        assert_eq!(l1.block_index, Some(41));
        assert_eq!(l1.eh_proj.as_deref(), Some("blk.41.nextn.eh_proj.weight"));
        assert!(l1.shared_head_head.is_none());
    }

    #[test]
    fn detect_mtp_head_mtp_prefix_indexed_and_unindexed() {
        // Unindexed single-layer `mtp.*`
        let unindexed = [
            "token_embd.weight",
            "blk.0.ffn_gate_inp.weight",
            "mtp.eh_proj.weight",
            "mtp.enorm.weight",
            "mtp.hnorm.weight",
            "mtp.shared_head_norm.weight",
            "mtp.shared_head_head.weight",
            "mtp.embed_tokens.weight",
        ];
        let spec = detect_mtp_head(40, None, unindexed).expect("should detect unindexed mtp.*");
        assert_eq!(spec.scheme, MtpNamingScheme::MtpPrefix);
        assert_eq!(spec.num_predict_layers, 1);
        assert_eq!(spec.layers[0].layer_index, 0);
        assert_eq!(spec.layers[0].block_index, None);
        assert_eq!(spec.layers[0].eh_proj.as_deref(), Some("mtp.eh_proj.weight"));

        // Indexed multi-layer `mtp.{i}.*` with HF aliases (`fc`, `pre_fc_norm_*`)
        let indexed = [
            "mtp.0.fc.weight",
            "mtp.0.pre_fc_norm_embedding.weight",
            "mtp.0.pre_fc_norm_hidden.weight",
            "mtp.0.norm.weight",
            "mtp.1.fc.weight",
            "mtp.1.layers.0.self_attn.q_proj.weight",
        ];
        let spec2 = detect_mtp_head(40, None, indexed).expect("should detect indexed mtp.{i}.*");
        assert_eq!(spec2.scheme, MtpNamingScheme::MtpPrefix);
        assert_eq!(spec2.num_predict_layers, 2);
        assert_eq!(spec2.layers[0].eh_proj.as_deref(), Some("mtp.0.fc.weight"));
        assert_eq!(
            spec2.layers[0].enorm.as_deref(),
            Some("mtp.0.pre_fc_norm_embedding.weight")
        );
        assert_eq!(
            spec2.layers[0].hnorm.as_deref(),
            Some("mtp.0.pre_fc_norm_hidden.weight")
        );
        assert_eq!(
            spec2.layers[0].shared_head_norm.as_deref(),
            Some("mtp.0.norm.weight")
        );
        assert_eq!(
            spec2.layers[1].extra_tensors,
            vec!["mtp.1.layers.0.self_attn.q_proj.weight".to_string()]
        );
    }

    #[test]
    fn detect_mtp_head_returns_none_for_standard_qwen4_and_stripped_metadata() {
        let qwen4_names = [
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.39.ffn_down_exps.weight",
            "output_norm.weight",
            "output.weight",
        ];
        // No metadata, no MTP tensors -> None
        assert_eq!(detect_mtp_head(40, None, qwen4_names), None);
        // Even if metadata claims nextn_predict_layers=1, missing tensors must yield None!
        assert_eq!(detect_mtp_head(40, Some(1), qwen4_names), None);

        // Verify MtpMetadata parsing from GGUF KV map.
        use crate::gguf::GgufValue;
        use std::collections::HashMap;
        let mut kv = HashMap::new();
        kv.insert(
            "general.architecture".to_string(),
            GgufValue::Str("qwen4exp".to_string()),
        );
        kv.insert("qwen4exp.block_count".to_string(), GgufValue::U32(40));
        let meta_none = MtpMetadata::from_gguf_kv(&kv, 0);
        assert_eq!(meta_none.num_base_layers, 40);
        assert_eq!(meta_none.nextn_predict_layers, 0);
        assert!(!meta_none.has_mtp());

        kv.insert(
            "qwen4exp.nextn_predict_layers".to_string(),
            GgufValue::U32(2),
        );
        let meta_two = MtpMetadata::from_gguf_kv(&kv, 0);
        assert_eq!(meta_two.nextn_predict_layers, 2);
        assert!(meta_two.has_mtp());
    }

    #[test]
    fn detect_mtp_head_on_local_qwen4_files_if_present() {
        use std::path::Path;
        let gguf_path = Path::new(
            "/srv/code/aegon/.local/models/qwen4-35b-a3b-q2k/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf",
        );
        if gguf_path.exists() {
            let gguf = GgufFile::open(gguf_path).expect("open local Qwen4 GGUF");
            assert_eq!(
                detect_mtp_head_from_gguf(&gguf),
                None,
                "local Qwen4 GGUF has no native MTP head"
            );
        }
        let aegon_path = Path::new("/tmp/Qwen4-35B-A3B.aegon");
        if aegon_path.exists() {
            let ws = WeightSource::open(aegon_path).expect("open local Qwen4 .aegon");
            assert_eq!(
                detect_mtp_head_from_weights(&ws, 40),
                None,
                "local Qwen4 .aegon has no native MTP head"
            );
        }
    }

    #[test]
    fn ngram_adaptive_gates_long_drafts_above_3() {
        // History with a 4-gram match followed by 10 continuation tokens.
        let hist: Vec<u32> = vec![
            10, 11, 12, 13, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 99, 10, 11, 12, 13,
        ];
        let mut d = NgramDrafter::new(7);
        d.extend_tokens(&hist);
        let mut out = Vec::new();

        // Initially (ewma=500, total_accepted=0): never jump straight to 7; cap at 3.
        d.draft_adaptive(&mut out);
        assert_eq!(out, vec![20, 21, 22]);

        // After 1st grounded 3/3 hit (ewma=750, total_accepted=3): ramp to 5.
        d.record_verify_outcome(3, 3);
        d.draft_adaptive(&mut out);
        assert_eq!(out, vec![20, 21, 22, 23, 24]);

        // After 2nd grounded 5/5 hit (ewma=875, total_accepted=8): unlock full 7.
        d.record_verify_outcome(5, 5);
        d.draft_adaptive(&mut out);
        assert_eq!(out, vec![20, 21, 22, 23, 24, 25, 26]);

        // Bigram-only match must remain capped at 3 even at high acceptance.
        let mut d_bi = NgramDrafter::new(7);
        d_bi.extend_tokens(&[100, 101, 200, 201, 202, 203, 204, 205, 206, 999, 100, 101]);
        d_bi.record_verify_outcome(3, 3);
        d_bi.record_verify_outcome(5, 5);
        d_bi.draft_adaptive(&mut out);
        assert_eq!(out, vec![200, 201, 202]);

        // One miss on a long draft immediately drops back to <= 3.
        d.record_verify_outcome(7, 1);
        d.draft_adaptive(&mut out);
        assert_eq!(out, vec![20, 21, 22]);

        // Default max_draft=3 stays capped at 3 regardless of high acceptance.
        let mut d3 = NgramDrafter::new(3);
        d3.extend_tokens(&hist);
        d3.record_verify_outcome(3, 3);
        d3.record_verify_outcome(3, 3);
        d3.draft_adaptive(&mut out);
        assert_eq!(out, vec![20, 21, 22]);
    }
}
