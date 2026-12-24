//! Batch limits, grouping tokens by expert, and predicting the next layer's experts.

use super::*;

/// Checks whether every phase of DSP Method 16 (`q4p_hc_mix_batch`, DeltaNet, Full GQA,
/// Router + Shared Expert, and MoE group FFN) fits inside `g_prefill_l2` (4096 KB) at `batch`.
pub(super) fn q4p_batch_fits_l2(cfg: &Qwen4MoeConfig, batch: usize) -> bool {
    if batch == 0 || batch > Q4_PREFILL_MAX_B {
        return false;
    }
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    // Phase 1 & 4: HC mix
    let hc_end = Q4P_OFF_SCRATCH
        + q4p_align128(batch * hc_hs * 4)
        + q4p_align128(batch * (lr + hc) * 4)
        + q4p_align128(batch * lr * 4)
        + q4p_align128(batch * hc_hs * 4);
    if hc_end > Q4_PREFILL_L2_BYTES {
        return false;
    }

    // Phase 2a: DeltaNet (phase-overlaid)
    let has_recurrent = (0..cfg.num_hidden_layers).any(|l| cfg.is_recurrent(l));
    if has_recurrent {
        let qkv_gate_bytes = q4p_align128(batch * (qkv_dim + inner) * 4);
        let qkv_bytes = q4p_align128(batch * qkv_dim * 4);
        let inner_bytes = q4p_align128(batch * inner * 4);
        let hs_bytes = q4p_align128(batch * hs * 4);
        let z_off = Q4P_OFF_SCRATCH + qkv_gate_bytes.max(qkv_bytes + inner_bytes);
        let sub_off = if hs_bytes <= qkv_bytes {
            Q4P_OFF_SCRATCH
        } else {
            Q4P_OFF_SCRATCH + qkv_bytes + inner_bytes
        };
        if z_off + inner_bytes > Q4_PREFILL_L2_BYTES || sub_off + hs_bytes > Q4_PREFILL_L2_BYTES {
            return false;
        }
    }

    // Phase 2b: Full GQA (phase-overlaid)
    let has_full = (0..cfg.num_hidden_layers).any(|l| !cfg.is_recurrent(l));
    if has_full {
        let q_gate_bytes = q4p_align128(batch * q_dim * 2 * 4);
        let kv_bytes = q4p_align128(batch * kv_dim * 4);
        let q_bytes = q4p_align128(batch * q_dim * 4);
        let hs_bytes = q4p_align128(batch * hs * 4);
        let rope_end = Q4P_OFF_SCRATCH + q_gate_bytes + 2 * kv_bytes + 2 * q_bytes;
        let out_end = Q4P_OFF_SCRATCH + q_bytes + hs_bytes;
        if rope_end > Q4_PREFILL_L2_BYTES || out_end > Q4_PREFILL_L2_BYTES {
            return false;
        }
    }

    // Phase 5 & 6: Router + Shared Expert
    let r_end = Q4P_OFF_SCRATCH
        + q4p_align128(batch * cfg.num_experts * 4)
        + 2 * q4p_align128(batch * cfg.shared_expert_intermediate_size * 4);
    if r_end > Q4_PREFILL_L2_BYTES {
        return false;
    }

    // Op 1: MoE gate_b + up_b + canonical [batch][top_k][hs] f32 reduction buffer
    let moe_end = Q4P_OFF_SCRATCH + 2 * q4p_align128(batch * cfg.moe_intermediate_size * 4);
    let exp_out_end = Q4P_OFF_SCRATCH + q4p_align128(batch * cfg.num_experts_per_tok * hs * 4);
    moe_end <= Q4_PREFILL_L2_BYTES && exp_out_end <= Q4_PREFILL_CANONICAL_L2_BYTES
}

/// Computes the largest safe Method 16 batch size `<= requested_b` that satisfies both
/// the DSP 4 MB `g_prefill_l2` scratch budget and expert cache slot pinning headroom.
pub(super) fn compute_max_prefill_batch(cfg: &Qwen4MoeConfig, cache_slots: usize, requested_b: usize) -> usize {
    let cap_b = requested_b.clamp(1, Q4_PREFILL_MAX_B);
    for b in (1..=cap_b).rev() {
        let max_uniq = (b * cfg.num_experts_per_tok).min(cfg.num_experts);
        if max_uniq + 16 <= cache_slots && q4p_batch_fits_l2(cfg, b) {
            return b;
        }
    }
    0
}

/// Two-pool variant of [`compute_max_prefill_batch`]: guarantees that for BOTH size classes,
/// the worst-case unique experts a single layer can demand in batch `b` (`min(b * top_k, max_layer_experts[c])`)
/// fits inside `class_caps[c]` with 16 slots of headroom so `plan_grouped` can never overflow either pool.
pub(super) fn compute_max_prefill_batch_two_pool(
    cfg: &Qwen4MoeConfig,
    class_caps: [usize; 2],
    max_layer_experts: [usize; 2],
    requested_b: usize,
) -> usize {
    let cap_b = requested_b.clamp(1, Q4_PREFILL_MAX_B);
    for b in (1..=cap_b).rev() {
        let need0 = (b * cfg.num_experts_per_tok).min(max_layer_experts[0]);
        let need1 = (b * cfg.num_experts_per_tok).min(max_layer_experts[1]);
        if need0 + 16 <= class_caps[0]
            && need1 + 16 <= class_caps[1]
            && q4p_batch_fits_l2(cfg, b)
        {
            return b;
        }
    }
    0
}

pub(super) fn supports_method16_batch(cfg: &Qwen4MoeConfig, all_aegon_experts: bool) -> bool {
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let lr = cfg.hc_lowrank;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let inner = cfg.ssm_inner_size;
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let qkv_dim = cfg.ssm_qkv_dim();
    let top_k = cfg.num_experts_per_tok;
    let has_recurrent = (0..cfg.num_hidden_layers).any(|l| cfg.is_recurrent(l));

    all_aegon_experts
        && cfg.ple_layers.len() <= 1
        && (!has_recurrent || cfg.ssm_conv_kernel == 4)
        && hs <= 2048
        && hc <= 4
        && (hs & 511) == 0
        && (lr & 255) == 0
        && (inner & 255) == 0
        && (q_dim & 255) == 0
        && (cfg.shared_expert_intermediate_size & 255) == 0
        && cfg.moe_intermediate_size <= 1024
        && (cfg.moe_intermediate_size & 511) == 0
        && (qkv_dim & 31) == 0
        && d_k == 128
        && d_v == 128
        && cfg.ssm_num_v_heads <= 64
        && cfg.num_experts <= 512
        && top_k <= 16
}

/// Resolves canonical router rank `k` in `0..top_k` for `(tok, expert)` so batched
/// grouped execution writes into the same rank slot as single-token decode (even with duplicate experts).
#[inline]
pub(super) fn resolve_tok_rank_k(
    routes: &[Qwen4RouteOut],
    tok: usize,
    expert: u32,
    top_k: usize,
    used_mask: &mut [u16; Q4_PREFILL_MAX_B],
) -> u8 {
    let r = &routes[tok];
    let mask = used_mask[tok];
    for k in 0..top_k {
        if ((mask >> k) & 1) == 0 && r.top_idx[k] == expert {
            used_mask[tok] |= 1u16 << k;
            return k as u8;
        }
    }
    0
}

/// Groups all `routes.len() * top_k` routed `(token, weight)` pairs by unique `expert_id`.
/// Deterministic insertion order (first-seen expert order); pure Rust for host unit testing.
#[cfg(test)]
pub(super) fn group_routed_experts(
    routes: &[Qwen4RouteOut],
    top_k: usize,
    num_experts: usize,
) -> (Vec<u32>, Vec<Qwen4ExpGroup>) {
    let table_len = num_experts.max(512);
    let mut eid_to_grp = vec![u16::MAX; table_len];
    let mut unique_eids: Vec<u32> = Vec::with_capacity(routes.len() * top_k);
    let mut groups: Vec<Qwen4ExpGroup> = Vec::with_capacity(routes.len() * top_k);

    for (t, r) in routes.iter().enumerate() {
        for k in 0..top_k {
            let eid = r.top_idx[k] as usize;
            if eid >= eid_to_grp.len() {
                continue;
            }
            let g_idx = if eid_to_grp[eid] == u16::MAX {
                let idx = groups.len();
                eid_to_grp[eid] = idx as u16;
                unique_eids.push(eid as u32);
                groups.push(Qwen4ExpGroup::default());
                idx
            } else {
                eid_to_grp[eid] as usize
            };
            let grp = &mut groups[g_idx];
            let pos = grp.n_toks as usize;
            if pos < Q4_PREFILL_MAX_B {
                grp.tok_idx[pos] = t as u8;
                grp.tok_k[pos] = k as u8;
                grp.tok_w[pos] = r.top_w[k];
                grp.n_toks += 1;
            }
        }
    }

    (unique_eids, groups)
}

impl Default for Qwen4ExpGroup {
    fn default() -> Self {
        Self {
            exp_dsp_va: 0,
            n_toks: 0,
            tok_idx: [0; Q4_PREFILL_MAX_B],
            tok_k: [0; Q4_PREFILL_MAX_B],
            tok_w: [0.0; Q4_PREFILL_MAX_B],
        }
    }
}

pub(crate) enum MissSrc<'a> {
    Aegon(&'a [u8]),
    AegonDirect {
        file: DirectExpertFile,
        offset: u64,
        payload_len: usize,
        padded_len: usize,
    },
    Gguf {
        gate: &'a [u8],
        up: &'a [u8],
        down: &'a [u8],
    },
}

pub(crate) struct MissJob<'a> {
    pub(crate) dst_addr: usize,
    pub(crate) slot_stride: usize,
    pub(crate) src: MissSrc<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StepExpertItem {
    pub(crate) dsp_va: u32,
    pub(crate) weight: f32,
    pub(crate) slot_k: u8,
    pub(crate) dtype: Option<ExpertDType>,
}

pub(crate) struct LayerExpertPlan<'a> {
    pub(crate) hits: Vec<(u32, f32, u8)>,
    pub(crate) miss_exec: Vec<(u32, f32, u8)>,
    pub(super) hit_dtypes: Vec<Option<ExpertDType>>,
    pub(super) miss_dtypes: Vec<Option<ExpertDType>>,
    pub(crate) miss_ptrs: Vec<usize>,
    /// DSP addresses of `miss_ptrs`.
    pub(crate) miss_vas: Vec<u32>,
    /// Per-miss cache-coherence sync length (`(payload_bytes + 128).min(slot_stride)`), 1-to-1 with `miss_ptrs`.
    pub(crate) miss_sync_lens: Vec<usize>,
    /// Per-miss destination slot stride (bytes), 1-to-1 with `miss_ptrs`.
    pub(crate) miss_slot_strides: Vec<usize>,
    pub(crate) miss_jobs: Vec<MissJob<'a>>,
}

impl LayerExpertPlan<'_> {
    pub(crate) fn hit_items(&self) -> Vec<StepExpertItem> {
        self.hits
            .iter()
            .zip(self.hit_dtypes.iter())
            .map(|(&(dsp_va, weight, slot_k), &dtype)| StepExpertItem {
                dsp_va,
                weight,
                slot_k,
                dtype,
            })
            .collect()
    }

    pub(crate) fn miss_items(&self) -> Vec<StepExpertItem> {
        self.miss_exec
            .iter()
            .zip(self.miss_dtypes.iter())
            .map(|(&(dsp_va, weight, slot_k), &dtype)| StepExpertItem {
                dsp_va,
                weight,
                slot_k,
                dtype,
            })
            .collect()
    }

    pub(crate) fn all_items(&self) -> Vec<StepExpertItem> {
        let mut out = Vec::with_capacity(self.hits.len() + self.miss_exec.len());
        out.extend(self.hit_items());
        out.extend(self.miss_items());
        out
    }
}

pub(crate) struct PrefillExpertPlan<'a> {
    pub(crate) hit_groups: Vec<Qwen4ExpGroup>,
    pub(crate) miss_groups: Vec<Qwen4ExpGroup>,
    pub(crate) miss_ptrs: Vec<usize>,
    /// Per-miss FastRPC sync length (`(payload_bytes + 128).min(slot_stride)`), 1-to-1 with `miss_ptrs`.
    pub(crate) miss_sync_lens: Vec<usize>,
    /// 1-to-1 with `miss_groups`: `Some(job)` for demand misses requiring copy, `None` for
    /// background-prefetched slots already in RAM that only need FastRPC cache sync.
    pub(crate) miss_jobs: Vec<Option<MissJob<'a>>>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ExpertStripeSpec {
    pub(crate) exp_fmt: u32,
    pub(crate) down_fmt: u32,
    pub(crate) hs: usize,
    pub(crate) inter: usize,
    pub(crate) gate_bytes: usize,
    pub(crate) up_bytes: usize,
    pub(crate) down_bytes: usize,
}

/// Predict up to `max_candidates` unique `L+1` expert IDs for a batch of `B` residual hidden
/// states (`mixed_in_b: [B * hs]`), prioritizing experts shared across multiple tokens in the batch.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn predict_batch_lookahead_experts(
    mixed_in_b: &[f32],
    batch: usize,
    hs: usize,
    router: &RouterI8,
    num_experts: usize,
    top_k: usize,
    max_candidates: usize,
    out_candidates: &mut Vec<u32>,
    scratch: &mut Vec<i16>,
) {
    out_candidates.clear();
    if batch == 0 || hs == 0 || num_experts == 0 || top_k == 0 || max_candidates == 0 {
        return;
    }
    let k = top_k.min(16).min(num_experts);
    let mut tok_top = [0u32; 16];
    let mut tok_scores = [0.0f32; 16];

    if batch == 1 {
        let n = router.predict(
            &mixed_in_b[..hs],
            &mut tok_top[..k],
            Some(&mut tok_scores[..k]),
            scratch,
        );
        out_candidates.extend_from_slice(&tok_top[..n.min(max_candidates)]);
        return;
    }

    let mut votes: Vec<(u32, f32)> = vec![(0u32, f32::NEG_INFINITY); num_experts];
    let mut seen: Vec<u32> = Vec::with_capacity(batch * k);
    for t in 0..batch {
        let n = router.predict(
            &mixed_in_b[t * hs..(t + 1) * hs],
            &mut tok_top[..k],
            Some(&mut tok_scores[..k]),
            scratch,
        );
        for i in 0..n {
            let eid = tok_top[i];
            let sc = tok_scores[i];
            let entry = &mut votes[eid as usize];
            if entry.0 == 0 {
                seen.push(eid);
            }
            entry.0 += 1;
            if sc > entry.1 {
                entry.1 = sc;
            }
        }
    }
    seen.sort_unstable_by(|&a, &b| {
        let va = votes[a as usize];
        let vb = votes[b as usize];
        vb.0.cmp(&va.0)
            .then_with(|| vb.1.total_cmp(&va.1))
            .then_with(|| a.cmp(&b))
    });
    let take = seen.len().min(max_candidates);
    out_candidates.extend_from_slice(&seen[..take]);
}

/// Predict up to `max_candidates` unique `(eid, softmax_prob)` `L+1` experts for a batch of `B`
/// residual hidden states using full-vocabulary softmax probabilities from [`RouterI8::predict_with_probs`].
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_batch_lookahead_with_probs(
    mixed_in_b: &[f32],
    batch: usize,
    hs: usize,
    router: &RouterI8,
    num_experts: usize,
    top_k: usize,
    max_candidates: usize,
    out_candidates: &mut Vec<(u32, f32)>,
    scratch: &mut Vec<i16>,
) {
    out_candidates.clear();
    if batch == 0 || hs == 0 || num_experts == 0 || top_k == 0 || max_candidates == 0 {
        return;
    }
    let k = top_k.min(16).min(num_experts);
    let mut tok_top = [0u32; 16];
    let mut tok_probs = [0.0f32; 16];

    if batch == 1 {
        let n = router.predict_with_probs(
            &mixed_in_b[..hs],
            &mut tok_top[..k],
            &mut tok_probs[..k],
            scratch,
        );
        let take = n.min(max_candidates);
        for i in 0..take {
            out_candidates.push((tok_top[i], tok_probs[i]));
        }
        return;
    }

    let mut votes: Vec<(u32, f32)> = vec![(0u32, 0.0f32); num_experts];
    let mut seen: Vec<u32> = Vec::with_capacity(batch * k);
    for t in 0..batch {
        let n = router.predict_with_probs(
            &mixed_in_b[t * hs..(t + 1) * hs],
            &mut tok_top[..k],
            &mut tok_probs[..k],
            scratch,
        );
        for i in 0..n {
            let eid = tok_top[i];
            let p = tok_probs[i];
            let entry = &mut votes[eid as usize];
            if entry.0 == 0 {
                seen.push(eid);
            }
            entry.0 += 1;
            if p > entry.1 {
                entry.1 = p;
            }
        }
    }
    seen.sort_unstable_by(|&a, &b| {
        let va = votes[a as usize];
        let vb = votes[b as usize];
        vb.0.cmp(&va.0)
            .then_with(|| vb.1.total_cmp(&va.1))
            .then_with(|| a.cmp(&b))
    });
    let take = seen.len().min(max_candidates);
    for &eid in &seen[..take] {
        out_candidates.push((eid, votes[eid as usize].1));
    }
}
