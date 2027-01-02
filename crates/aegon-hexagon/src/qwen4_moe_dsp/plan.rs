use super::*;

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

    let hc_end = Q4P_OFF_SCRATCH
        + q4p_align128(batch * hc_hs * 4)
        + q4p_align128(batch * (lr + hc) * 4)
        + q4p_align128(batch * lr * 4)
        + q4p_align128(batch * hc_hs * 4);
    if hc_end > Q4_PREFILL_L2_BYTES {
        return false;
    }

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

    let r_end = Q4P_OFF_SCRATCH
        + q4p_align128(batch * cfg.num_experts * 4)
        + 2 * q4p_align128(batch * cfg.shared_expert_intermediate_size * 4);
    if r_end > Q4_PREFILL_L2_BYTES {
        return false;
    }

    let moe_end = Q4P_OFF_SCRATCH + 2 * q4p_align128(batch * cfg.moe_intermediate_size * 4);
    let exp_out_end = Q4P_OFF_SCRATCH + q4p_align128(batch * cfg.num_experts_per_tok * hs * 4);
    moe_end <= Q4_PREFILL_L2_BYTES && exp_out_end <= Q4_PREFILL_CANONICAL_L2_BYTES
}

pub(super) const Q4P_Q2G_TOK_STRIDE: usize = 2432;
pub(super) const Q4P_Q3G_TOK_STRIDE: usize = 2688;
pub(super) const Q4P_TOTAL_L2_BYTES: usize = 34816 * 1024;

pub(super) fn supports_big_prefill_batch(cfg: &Qwen4MoeConfig) -> bool {
    cfg.hc_count > 1
        && cfg.hc_count <= 4
        && cfg.hidden_size <= 2048
        && (cfg.hidden_size & 511) == 0
        && cfg.num_experts_per_tok <= 16
        && cfg.ple_layers.len() <= 1
}

#[cfg(test)]
pub(super) fn q4p_big_batch_fits_l2(cfg: &Qwen4MoeConfig, batch: usize, is_mixed: bool) -> bool {
    q4p_big_batch_fits_l2_ex(cfg, batch, is_mixed, false, false)
}

pub(super) fn fitq_a8_tok_stride(hs: usize) -> usize {
    let q_b = q4p_align128(hs);
    let n_blk = (hs >> 7).max(1);
    q_b + q4p_align128(n_blk * 8)
}

pub(super) fn q4p_big_batch_fits_l2_ex(
    cfg: &Qwen4MoeConfig,
    batch: usize,
    is_mixed: bool,
    is_fitq: bool,
    fitq_shared_gu: bool,
) -> bool {
    if batch == 0 || batch > Q4P_BIG_MAX_B || !supports_big_prefill_batch(cfg) {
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
    let sub_b = if is_fitq {
        batch.min(Q4P_TRUNK_MAX_SUB_B)
    } else {
        batch.min(Q4_PREFILL_MAX_B)
    };

    let persist_base = q4p_align128(batch * hc_hs * 4)
        + q4p_align128(batch * hs * 4)
        + q4p_align128(batch * hc * 4);
    let (persist_end, sub_scratch) = if is_fitq {
        let mixed_bytes = q4p_align128(batch * hs * 4);
        let moe_persist = if fitq_shared_gu {
            let a8_bytes = q4p_align128(batch * fitq_a8_tok_stride(hs));
            let tmp_end = persist_base + mixed_bytes.max(a8_bytes) + a8_bytes;
            if tmp_end > Q4P_TOTAL_L2_BYTES {
                return false;
            }
            persist_base + a8_bytes
        } else {
            persist_base + mixed_bytes
        };
        (moe_persist, persist_base + mixed_bytes)
    } else {
        let end = persist_base
            + q4p_align128(batch * Q4P_Q2G_TOK_STRIDE)
            + if is_mixed {
                q4p_align128(batch * Q4P_Q3G_TOK_STRIDE)
            } else {
                0
            };
        (end, end + q4p_align128(sub_b * hs * 4))
    };
    if persist_end >= Q4P_TOTAL_L2_BYTES || sub_scratch >= Q4P_TOTAL_L2_BYTES {
        return false;
    }
    let hc_end = sub_scratch
        + q4p_align128(sub_b * hc_hs * 4)
        + q4p_align128(sub_b * (lr + hc) * 4)
        + q4p_align128(sub_b * lr * 4)
        + q4p_align128(sub_b * hc_hs * 4);
    if hc_end > Q4P_TOTAL_L2_BYTES {
        return false;
    }
    if (0..cfg.num_hidden_layers).any(|l| cfg.is_recurrent(l)) {
        let qkv_gate_bytes = q4p_align128(sub_b * (qkv_dim + inner) * 4);
        let qkv_bytes = q4p_align128(sub_b * qkv_dim * 4);
        let inner_bytes = q4p_align128(sub_b * inner * 4);
        let hs_bytes = q4p_align128(sub_b * hs * 4);
        let z_off = sub_scratch + qkv_gate_bytes.max(qkv_bytes + inner_bytes);
        let sub_off = if hs_bytes <= qkv_bytes {
            sub_scratch
        } else {
            sub_scratch + qkv_bytes + inner_bytes
        };
        if z_off + inner_bytes > Q4P_TOTAL_L2_BYTES || sub_off + hs_bytes > Q4P_TOTAL_L2_BYTES {
            return false;
        }
    }
    if (0..cfg.num_hidden_layers).any(|l| !cfg.is_recurrent(l)) {
        let q_gate_bytes = q4p_align128(sub_b * q_dim * 2 * 4);
        let kv_bytes = q4p_align128(sub_b * kv_dim * 4);
        let q_bytes = q4p_align128(sub_b * q_dim * 4);
        let hs_bytes = q4p_align128(sub_b * hs * 4);
        let rope_end = sub_scratch + q_gate_bytes + 2 * kv_bytes + 2 * q_bytes;
        let out_end = sub_scratch + q_bytes + hs_bytes;
        if rope_end > Q4P_TOTAL_L2_BYTES || out_end > Q4P_TOTAL_L2_BYTES {
            return false;
        }
    }
    let r_end = sub_scratch
        + q4p_align128(sub_b * cfg.num_experts * 4)
        + 2 * q4p_align128(sub_b * cfg.shared_expert_intermediate_size * 4);
    if r_end > Q4P_TOTAL_L2_BYTES {
        return false;
    }
    if is_fitq && batch > Q4P_TRUNK_MAX_SUB_B {
        return persist_end <= Q4P_TOTAL_L2_BYTES;
    }
    let exp_out_end = persist_end + q4p_align128(batch * cfg.num_experts_per_tok * hs * 4);
    exp_out_end <= Q4P_TOTAL_L2_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrefillBatchChoice {
    pub(super) used: usize,
    pub(super) requested: usize,
}

#[inline]
pub(super) fn is_striped_exp_fmt(fmt: u32) -> bool {
    fmt == EXP_FMT_Q4_STRIPE || fmt == EXP_FMT_Q3_STRIPE
}

#[inline]
pub(super) fn is_expert_striped(spec: ExpertStripeSpec) -> bool {
    is_striped_exp_fmt(spec.exp_fmt) || is_striped_exp_fmt(spec.down_fmt)
}

#[inline]
pub(super) fn is_big_batch_expert_fmt(spec: ExpertStripeSpec) -> bool {
    !is_expert_striped(spec)
        && (matches!(spec.exp_fmt, 2..=5) || spec.exp_fmt == Q4_EXP_MODE_FITQ)
        && (matches!(spec.down_fmt, 2..=5) || spec.down_fmt == Q4_EXP_MODE_FITQ)
}

pub(super) fn choose_prefill_batch_multi(
    cfg: &Qwen4MoeConfig,
    expert_names: &[ExpertNames],
    has_aux_hidden_layers: bool,
    multi_pool: Option<(&[usize], &[usize])>,
    single_pool_slots: usize,
    env_prefill_b: Option<usize>,
) -> PrefillBatchChoice {
    let any_mixed = expert_names.iter().any(|e| e.is_aegon_mixed());
    let any_fitq = expert_names.iter().any(|e| e.is_fitq);
    let fitq_shared_gu = expert_names.iter().all(|e| !e.is_fitq || e.fitq_shared_gu_in);
    let all_big_fmt = expert_names
        .iter()
        .all(|e| is_big_batch_expert_fmt(e.stripe_spec()));
    let allow_big = supports_big_prefill_batch(cfg) && !has_aux_hidden_layers && all_big_fmt;
    let max_req = if allow_big {
        if any_fitq {
            Q4P_BIG_MAX_B
        } else {
            Q4P_TRUNK_MAX_SUB_B
        }
    } else {
        Q4_PREFILL_MAX_B
    };
    let requested = env_prefill_b.unwrap_or(max_req).max(1);
    let clamped_req = requested.min(max_req);
    let used = if let Some((caps, max_layer)) = multi_pool {
        let pools_ok = !caps.is_empty()
            && caps.len() == max_layer.len()
            && caps
                .iter()
                .zip(max_layer.iter())
                .all(|(&cap, &ml)| ml == 0 || cap >= 1);
        if !pools_ok {
            0
        } else {
            let cap_b = if supports_big_prefill_batch(cfg) {
                clamped_req.clamp(1, Q4P_BIG_MAX_B)
            } else {
                clamped_req.clamp(1, Q4_PREFILL_MAX_B)
            };
            let mut found = 0usize;
            for b in (1..=cap_b).rev() {
                let fits = if b <= Q4_PREFILL_MAX_B {
                    q4p_batch_fits_l2(cfg, b)
                } else {
                    q4p_big_batch_fits_l2_ex(cfg, b, any_mixed, any_fitq, fitq_shared_gu)
                };
                if fits {
                    found = b;
                    break;
                }
            }
            found
        }
    } else if single_pool_slots == 0 {
        0
    } else {
        let cap_b = if supports_big_prefill_batch(cfg) {
            clamped_req.clamp(1, Q4P_BIG_MAX_B)
        } else {
            clamped_req.clamp(1, Q4_PREFILL_MAX_B)
        };
        let mut found = 0usize;
        for b in (1..=cap_b).rev() {
            let fits = if b <= Q4_PREFILL_MAX_B {
                q4p_batch_fits_l2(cfg, b)
            } else {
                q4p_big_batch_fits_l2_ex(cfg, b, any_mixed, any_fitq, fitq_shared_gu)
            };
            if fits {
                found = b;
                break;
            }
        }
        found
    };
    PrefillBatchChoice { used, requested }
}

#[cfg(test)]
pub(super) fn choose_prefill_batch(
    cfg: &Qwen4MoeConfig,
    expert_names: &[ExpertNames],
    has_aux_hidden_layers: bool,
    two_pool: Option<([usize; 2], [usize; 2])>,
    single_pool_slots: usize,
    env_prefill_b: Option<usize>,
) -> PrefillBatchChoice {
    if let Some((caps, ml)) = two_pool {
        choose_prefill_batch_multi(
            cfg,
            expert_names,
            has_aux_hidden_layers,
            Some((&caps, &ml)),
            single_pool_slots,
            env_prefill_b,
        )
    } else {
        choose_prefill_batch_multi(
            cfg,
            expert_names,
            has_aux_hidden_layers,
            None,
            single_pool_slots,
            env_prefill_b,
        )
    }
}

pub(super) fn format_prefill_b(used: usize, requested: usize) -> String {
    if used < requested {
        format!("B={used} (asked {requested})")
    } else {
        format!("B={used}")
    }
}

#[cfg(test)]
pub(super) fn compute_max_prefill_batch_big(
    cfg: &Qwen4MoeConfig,
    cache_slots: usize,
    is_mixed: bool,
    requested_b: usize,
) -> usize {
    let cap_b = if supports_big_prefill_batch(cfg) {
        requested_b.clamp(1, Q4P_BIG_MAX_B)
    } else {
        requested_b.clamp(1, Q4_PREFILL_MAX_B)
    };
    for b in (1..=cap_b).rev() {
        let max_uniq = (b * cfg.num_experts_per_tok).min(cfg.num_experts);
        if max_uniq + 16 > cache_slots {
            continue;
        }
        if b <= Q4_PREFILL_MAX_B {
            if q4p_batch_fits_l2(cfg, b) {
                return b;
            }
        } else if q4p_big_batch_fits_l2(cfg, b, is_mixed) {
            return b;
        }
    }
    0
}

#[cfg(test)]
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

#[inline]
pub(super) fn resolve_tok_rank_k(
    routes: &[Qwen4RouteOut],
    tok: usize,
    expert: u32,
    top_k: usize,
    used_mask: &mut [u16],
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
    pub(crate) miss_vas: Vec<u32>,
    pub(crate) miss_sync_lens: Vec<usize>,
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

pub(crate) struct T2PendingBatch {
    tier: Arc<MoeRamTier>,
    pending: Option<Box<dyn std::any::Any + Send>>,
    clean_dcache: bool,
}

impl T2PendingBatch {
    pub(crate) fn new(
        tier: Arc<MoeRamTier>,
        pending: Box<dyn std::any::Any + Send>,
        clean_dcache: bool,
    ) -> Self {
        Self {
            tier,
            pending: Some(pending),
            clean_dcache,
        }
    }

    pub(crate) fn execute_and_finish(mut self, pool: &CpuPool) {
        let Some(mut pending) = self.pending.take() else {
            return;
        };
        let clean_dcache = self.clean_dcache;
        let on_hit = move |t1_ptr: *mut u8, new_len: usize, slot_stride: usize| {
            let tail_end = (new_len + 128).min(slot_stride);
            if new_len < tail_end {
                // SAFETY: `t1_ptr` is exclusively owned for this slot and `tail_end <= slot_stride`.
                unsafe {
                    std::ptr::write_bytes(t1_ptr.add(new_len), 0, tail_end - new_len);
                }
            }
            if clean_dcache {
                cache_write_back(t1_ptr, tail_end);
            }
        };
        let runner = |n: usize, f: &(dyn Fn(usize, usize) + Sync)| {
            pool_parallel_for(pool, n, f);
        };
        let prof = moe_prof::on().then(std::time::Instant::now);
        self.tier
            .execute_planned_batch(&mut *pending, &on_hit, Some(&runner));
        self.tier.finish_planned_batch(pending);
        if let Some(t) = prof {
            moe_prof::DEMAND_RAM.add(t);
        }
    }
}

pub(crate) struct PrefillExpertPlan<'a> {
    pub(crate) unique_experts: u64,
    pub(crate) hit_groups: Vec<Qwen4ExpGroup>,
    pub(crate) miss_groups: Vec<Qwen4ExpGroup>,
    pub(crate) miss_group_ranges: Vec<std::ops::Range<usize>>,
    pub(crate) miss_ptrs: Vec<usize>,
    pub(crate) miss_sync_lens: Vec<usize>,
    pub(crate) miss_jobs: Vec<Option<MissJob<'a>>>,
    pub(crate) t2_pending: Option<T2PendingBatch>,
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

pub(super) fn predict_batch_lookahead_with_probs(
    mixed_in_b: &[f32],
    batch: usize,
    hs: usize,
    router: &RouterI8,
    num_experts: usize,
    top_k: usize,
    max_candidates: usize,
    out_candidates: &mut Vec<(u32, f32)>,
    _scratch: &mut Vec<i16>,
) {
    out_candidates.clear();
    if batch == 0 || hs == 0 || num_experts == 0 || top_k == 0 || max_candidates == 0 {
        return;
    }
    let k = top_k.min(16).min(num_experts);

    if batch == 1 {
        let mut tok_top = [0u32; 16];
        let mut tok_probs = [0.0f32; 16];
        let n = router.predict_batch_with_probs(
            &mixed_in_b[..hs],
            1,
            k,
            &mut tok_top[..k],
            &mut tok_probs[..k],
        );
        let take = n.min(max_candidates);
        for i in 0..take {
            out_candidates.push((tok_top[i], tok_probs[i]));
        }
        return;
    }

    let mut all_top = vec![0u32; batch * k];
    let mut all_probs = vec![0.0f32; batch * k];
    let eff_k = router.predict_batch_with_probs(
        &mixed_in_b[..batch * hs],
        batch,
        k,
        &mut all_top,
        &mut all_probs,
    );
    let mut votes: Vec<(u32, f32)> = vec![(0u32, 0.0f32); num_experts];
    let mut seen: Vec<u32> = Vec::with_capacity((batch * eff_k).min(num_experts));
    for t in 0..batch {
        let base = t * k;
        for i in 0..eff_k {
            let eid = all_top[base + i];
            let p = all_probs[base + i];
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

pub(super) fn predict_batch_lookahead_with_probs_pool(
    pool: &CpuPool,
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
    if batch < 8 || pool.num_threads() <= 1 || hs == 0 || num_experts == 0 || top_k == 0 || max_candidates == 0 {
        predict_batch_lookahead_with_probs(
            mixed_in_b,
            batch,
            hs,
            router,
            num_experts,
            top_k,
            max_candidates,
            out_candidates,
            scratch,
        );
        return;
    }

    out_candidates.clear();
    let k = top_k.min(16).min(num_experts);
    let n_thr = pool.num_threads();
    let mut per_thread_votes: Vec<Vec<(u32, f32)>> =
        (0..n_thr).map(|_| vec![(0u32, 0.0f32); num_experts]).collect();
    let votes_ptrs: Vec<*mut (u32, f32)> =
        per_thread_votes.iter_mut().map(|v| v.as_mut_ptr()).collect();

    struct LookaheadCtx<'a> {
        mixed_in_b: &'a [f32],
        batch: usize,
        hs: usize,
        router: &'a RouterI8,
        num_experts: usize,
        k: usize,
        votes_ptrs: &'a [*mut (u32, f32)],
    }

    fn worker(tid: usize, nt: usize, ctx_ptr: usize) {
        // SAFETY: `ctx_ptr` points to `LookaheadCtx` on the caller stack for `dispatch`.
        let ctx = unsafe { &*(ctx_ptr as *const LookaheadCtx<'_>) };
        let chunk = ctx.batch.div_ceil(nt);
        let t0 = tid * chunk;
        let t1 = (t0 + chunk).min(ctx.batch);
        if t0 >= t1 {
            return;
        }
        // SAFETY: each `tid` exclusively owns `votes_ptrs[tid]` of length `ctx.num_experts`.
        let votes = unsafe { std::slice::from_raw_parts_mut(ctx.votes_ptrs[tid], ctx.num_experts) };
        let n_tok = t1 - t0;
        let mut local_eids = vec![0u32; n_tok * ctx.k];
        let mut local_probs = vec![0.0f32; n_tok * ctx.k];
        let eff_k = ctx.router.predict_batch_with_probs(
            &ctx.mixed_in_b[t0 * ctx.hs..t1 * ctx.hs],
            n_tok,
            ctx.k,
            &mut local_eids,
            &mut local_probs,
        );
        for t in 0..n_tok {
            let base = t * ctx.k;
            for i in 0..eff_k {
                let entry = &mut votes[local_eids[base + i] as usize];
                entry.0 += 1;
                if local_probs[base + i] > entry.1 {
                    entry.1 = local_probs[base + i];
                }
            }
        }
    }

    let ctx = LookaheadCtx {
        mixed_in_b,
        batch,
        hs,
        router,
        num_experts,
        k,
        votes_ptrs: &votes_ptrs,
    };
    pool.dispatch(&ctx, worker);

    let (first, rest) = per_thread_votes.split_at_mut(1);
    let merged = &mut first[0];
    for other in rest {
        for (dst, src) in merged.iter_mut().zip(other.iter()) {
            if src.0 > 0 {
                dst.0 += src.0;
                if src.1 > dst.1 {
                    dst.1 = src.1;
                }
            }
        }
    }

    let mut seen: Vec<u32> = Vec::with_capacity((batch * k).min(num_experts));
    for (eid, &(cnt, _)) in merged.iter().enumerate() {
        if cnt > 0 {
            seen.push(eid as u32);
        }
    }
    seen.sort_unstable_by(|&a, &b| {
        let va = merged[a as usize];
        let vb = merged[b as usize];
        vb.0.cmp(&va.0)
            .then_with(|| vb.1.total_cmp(&va.1))
            .then_with(|| a.cmp(&b))
    });
    let take = seen.len().min(max_candidates);
    for &eid in &seen[..take] {
        out_candidates.push((eid, merged[eid as usize].1));
    }
}

#[cfg(test)]
mod lookahead_pool_tests {
    use super::*;

    fn make_router(num_experts: usize, hs: usize, seed: u64) -> RouterI8 {
        let mut w = vec![0.0f32; num_experts * hs];
        let mut x = seed;
        for v in &mut w {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = ((x % 2001) as f32 - 1000.0) * 0.001;
        }
        RouterI8::new(&w, num_experts)
    }

    fn make_mixed(batch: usize, hs: usize, seed: u64) -> Vec<f32> {
        let mut v = vec![0.0f32; batch * hs];
        let mut x = seed;
        for val in &mut v {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *val = ((x % 4001) as f32 - 2000.0) * 0.001;
        }
        v
    }

    #[test]
    fn predict_batch_lookahead_pool_matches_serial_exact() {
        let pool = CpuPool::new(4);
        let num_experts = 64usize;
        let hs = 128usize;
        let top_k = 8usize;
        let router = make_router(num_experts, hs, 0x9e37_79b9_7f4a_7c15);

        for &batch in &[1usize, 7, 32, 128] {
            let mixed = make_mixed(batch, hs, 0xbf58_476d_1ce4_e5b9 ^ batch as u64);
            let max_cand = (batch * top_k).min(MAX_BATCH_LOOKAHEAD_EXPERTS);
            let mut out_serial = Vec::new();
            let mut out_pool = Vec::new();
            let mut scratch_s = Vec::new();
            let mut scratch_p = Vec::new();

            predict_batch_lookahead_with_probs(
                &mixed,
                batch,
                hs,
                &router,
                num_experts,
                top_k,
                max_cand,
                &mut out_serial,
                &mut scratch_s,
            );
            predict_batch_lookahead_with_probs_pool(
                &pool,
                &mixed,
                batch,
                hs,
                &router,
                num_experts,
                top_k,
                max_cand,
                &mut out_pool,
                &mut scratch_p,
            );

            assert_eq!(out_pool.len(), out_serial.len(), "batch={batch}");
            for (i, (&(ep, pp), &(es, ps))) in out_pool.iter().zip(out_serial.iter()).enumerate() {
                assert_eq!(ep, es, "batch={batch} idx={i} eid mismatch");
                assert_eq!(pp.to_bits(), ps.to_bits(), "batch={batch} idx={i} prob mismatch");
            }
        }
    }
}
