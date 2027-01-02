use super::*;

#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct AegonAuxTapCfg {
    pub tap_buf_dsp_va: u32,
    pub row_stride_f32: u32,
    pub hs: u32,
    pub num_taps: u32,
    pub tap_layers: [u32; AEGON_AUX_TAP_MAX_LAYERS],
}
const _: () = assert!(std::mem::size_of::<AegonAuxTapCfg>() == 48);

#[doc(hidden)]
pub struct AuxTapOwnerTracker {
    next_id: AtomicU64,
    owner: AtomicU64,
    lock: Mutex<()>,
}

impl AuxTapOwnerTracker {
    pub fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            owner: AtomicU64::new(0),
            lock: Mutex::new(()),
        }
    }

    pub fn alloc_session_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn current_owner(&self) -> u64 {
        self.owner.load(Ordering::Acquire)
    }

    pub fn ensure_active<F>(
        &self,
        session_id: u64,
        desired: Option<&AegonAuxTapCfg>,
        mut send: F,
    ) -> Result<(), String>
    where
        F: FnMut(&AegonAuxTapCfg) -> Result<(), String>,
    {
        let want_owner = if desired.is_some() { session_id } else { 0 };
        if self.owner.load(Ordering::Acquire) == want_owner {
            return Ok(());
        }
        let _guard = self.lock.lock().unwrap();
        if self.owner.load(Ordering::Acquire) == want_owner {
            return Ok(());
        }
        let zero = AegonAuxTapCfg::default();
        let cfg = desired.unwrap_or(&zero);
        send(cfg)?;
        self.owner.store(want_owner, Ordering::Release);
        Ok(())
    }

    pub fn release_if_owner<F>(&self, session_id: u64, mut send: F) -> Result<(), String>
    where
        F: FnMut(&AegonAuxTapCfg) -> Result<(), String>,
    {
        if self.owner.load(Ordering::Acquire) != session_id {
            return Ok(());
        }
        let _guard = self.lock.lock().unwrap();
        if self.owner.load(Ordering::Acquire) != session_id {
            return Ok(());
        }
        let zero = AegonAuxTapCfg::default();
        send(&zero)?;
        self.owner.store(0, Ordering::Release);
        Ok(())
    }

    pub fn install<F>(
        &self,
        session_id: u64,
        cfg: &AegonAuxTapCfg,
        mut send: F,
    ) -> Result<(), String>
    where
        F: FnMut(&AegonAuxTapCfg) -> Result<(), String>,
    {
        let _guard = self.lock.lock().unwrap();
        send(cfg)?;
        self.owner.store(session_id, Ordering::Release);
        Ok(())
    }
}

impl Default for AuxTapOwnerTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Qwen35LayerDesc {
    pub(super) layer_idx: u32,
    pub(super) is_full_attn: u32,
    pub(super) attn_norm_off: u32,
    pub(super) post_attn_norm_off: u32,
    pub(super) qkv_qs_off: u32,
    pub(super) qkv_sc_off: u32,
    pub(super) gate_dn_qs_off: u32,
    pub(super) gate_dn_sc_off: u32,
    pub(super) ssm_out_qs_off: u32,
    pub(super) ssm_out_sc_off: u32,
    pub(super) ssm_alpha_f32_off: u32,
    pub(super) ssm_beta_f32_off: u32,
    pub(super) ssm_conv1d_off: u32,
    pub(super) ssm_a_off: u32,
    pub(super) ssm_dt_bias_off: u32,
    pub(super) ssm_norm_off: u32,
    pub(super) state_conv_off: u32,
    pub(super) state_s_off: u32,
    pub(super) snap_conv_off: u32,
    pub(super) snap_s_off: u32,
    pub(super) q_qs_off: u32,
    pub(super) q_sc_off: u32,
    pub(super) k_qs_off: u32,
    pub(super) k_sc_off: u32,
    pub(super) v_qs_off: u32,
    pub(super) v_sc_off: u32,
    pub(super) o_qs_off: u32,
    pub(super) o_sc_off: u32,
    pub(super) q_norm_off: u32,
    pub(super) k_norm_off: u32,
    pub(super) kv_k_off: u32,
    pub(super) kv_v_off: u32,
    pub(super) ffn_gate_qs_off: u32,
    pub(super) ffn_gate_sc_off: u32,
    pub(super) ffn_up_qs_off: u32,
    pub(super) ffn_up_sc_off: u32,
    pub(super) ffn_down_qs_off: u32,
    pub(super) ffn_down_sc_off: u32,
    pub(super) q3_mask: u32,
    pub(super) qkv_hi_off: u32,
    pub(super) gate_dn_hi_off: u32,
    pub(super) ssm_out_hi_off: u32,
    pub(super) q_hi_off: u32,
    pub(super) k_hi_off: u32,
    pub(super) v_hi_off: u32,
    pub(super) o_hi_off: u32,
    pub(super) ffn_gate_hi_off: u32,
    pub(super) ffn_up_hi_off: u32,
    pub(super) ffn_down_hi_off: u32,
    pub(super) mat_dtypes: u32,
    pub(super) had_log2_pack: u32,
    pub(super) post_op_norm_off: u32,
    pub(super) post_ffn_norm_off: u32,
    pub(super) head_gate_f32_off: u32,
    pub(super) fitq_mask: u32,
}
const _: () = assert!(std::mem::size_of::<Qwen35LayerDesc>() == 220);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Qwen35SlabDesc {
    pub(super) num_layers: u32,
    pub(super) pos: u32,
    pub(super) hidden_size: u32,
    pub(super) intermediate_size: u32,
    pub(super) num_heads: u32,
    pub(super) num_kv_heads: u32,
    pub(super) head_dim: u32,
    pub(super) rotary_dim: u32,
    pub(super) ssm_num_k_heads: u32,
    pub(super) ssm_num_v_heads: u32,
    pub(super) ssm_state_size: u32,
    pub(super) ssm_inner_size: u32,
    pub(super) kv_capacity: u32,
    pub(super) rms_norm_eps: f32,
    pub(super) slab_dsp_va: u32,
    pub(super) state_dsp_va: u32,
    pub(super) snap_dsp_va: u32,
    pub(super) snap_step_stride: u32,
    pub(super) attention_scale: f32,
    pub(super) flags: u32,
    pub(super) conv_kernel: u32,
    pub(super) sliding_window: u32,
    pub(super) sw_kv_capacity: u32,
    pub(super) layers: [Qwen35LayerDesc; MAX_SLAB_LAYERS],
}
const _: () = assert!(std::mem::size_of::<Qwen35SlabDesc>() == 92 + MAX_SLAB_LAYERS * 220);

#[inline]
fn record_layer_slot_dtype(d: &mut Qwen35LayerDesc, slot: u32, dt: u32) {
    if dt == MAT_DTYPE_Q3_G32 {
        d.q3_mask |= 1u32 << slot;
    }
    if dt == MAT_DTYPE_FITQ {
        d.fitq_mask |= 1u32 << slot;
    } else {
        pack_mat_dtype(&mut d.mat_dtypes, slot, dt);
    }
}

#[inline]
fn layer_slot_dtype(d: &Qwen35LayerDesc, slot: u32) -> u32 {
    if (d.fitq_mask & (1u32 << slot)) != 0 {
        MAT_DTYPE_FITQ
    } else {
        mat_dtype_at(d.mat_dtypes, slot)
    }
}

pub(super) const MAX_RESTORE_ENTRIES: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Qwen35RestoreEntry {
    pub dst_off: u32,
    pub src_off: u32,
    pub n_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Qwen35RestoreDesc {
    pub(super) state_dsp_va: u32,
    pub(super) snap_slot_dsp_va: u32,
    pub(super) num_entries: u32,
    pub(super) _pad: u32,
    pub(super) entries: [Qwen35RestoreEntry; MAX_RESTORE_ENTRIES],
}
const _: () = {
    assert!(
        std::mem::size_of::<Qwen35RestoreEntry>() == 12,
        "Qwen35RestoreEntry must match DSP memcpy_entry_t (12 bytes)"
    );
    assert!(
        std::mem::size_of::<Qwen35RestoreDesc>() == 16 + MAX_RESTORE_ENTRIES * 12,
        "Qwen35RestoreDesc must match DSP qwen35_restore_desc_t"
    );
};

pub(super) struct Qwen35RpcSlab {
    pub(super) ptr: *mut u8,
    pub(super) size: usize,
    pub(super) dsp_va: u64,
    pub(super) desc_template: Qwen35SlabDesc,
}

unsafe impl Send for Qwen35RpcSlab {}
unsafe impl Sync for Qwen35RpcSlab {}

pub(super) struct MoeTrunkSlab {
    pub(super) ptr: *mut u8,
    pub(super) size: usize,
    pub(super) dsp_va: u64,
}

unsafe impl Send for MoeTrunkSlab {}
unsafe impl Sync for MoeTrunkSlab {}

pub(crate) struct BiasRouterI8 {
    weights: Vec<i8>,
    scales: Vec<f32>,
    bias: Vec<f32>,
    hidden_size: usize,
    num_experts: usize,
}

impl BiasRouterI8 {
    pub(crate) fn new(router_w: &[f32], bias: Option<&[f32]>, num_experts: usize) -> Self {
        let hidden_size = router_w.len() / num_experts.max(1);
        let mut weights = Vec::with_capacity(num_experts * hidden_size);
        let mut scales = Vec::with_capacity(num_experts);
        for row in router_w.chunks_exact(hidden_size.max(1)).take(num_experts) {
            let scale = row.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30) / 127.0;
            weights.extend(row.iter().map(|v| (v / scale).round() as i8));
            scales.push(scale);
        }
        let bias = bias
            .filter(|b| b.len() >= num_experts)
            .map(|b| b[..num_experts].to_vec())
            .unwrap_or_default();
        Self {
            weights,
            scales,
            bias,
            hidden_size,
            num_experts,
        }
    }

    pub(crate) fn predict_batch(
        &self,
        hidden_b: &[f32],
        batch: usize,
        top_k: usize,
        max_candidates: usize,
        out_eids: &mut Vec<u32>,
        scratch: &mut Vec<i16>,
    ) {
        out_eids.clear();
        let n_exp = self.num_experts;
        let hs = self.hidden_size;
        if batch == 0 || top_k == 0 || max_candidates == 0 || n_exp == 0 || hs == 0 {
            return;
        }
        let k = top_k.min(n_exp).min(16);
        scratch.resize(hs, 0);
        let mut vote_cnt = vec![0u16; n_exp];
        let mut vote_sum = vec![0.0f32; n_exp];
        let mut top: [(u32, f32); 16] = [(0, f32::NEG_INFINITY); 16];

        for t in 0..batch {
            let h = &hidden_b[t * hs..(t + 1) * hs];
            let max_abs = h.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
            let x_scale = max_abs / 127.0;
            let inv_x = 127.0 / max_abs;
            for (dst, &v) in scratch.iter_mut().zip(h.iter()) {
                *dst = (v * inv_x).round() as i16;
            }

            top[..k].fill((u32::MAX, f32::NEG_INFINITY));
            for e in 0..n_exp {
                let row = &self.weights[e * hs..(e + 1) * hs];
                let mut acc = 0i32;
                for (&w, &x) in row.iter().zip(scratch.iter()) {
                    acc += (w as i32) * (x as i32);
                }
                let logit = (acc as f32) * self.scales[e] * x_scale;
                let mut score = 1.0f32 / (1.0f32 + (-logit).exp());
                if !self.bias.is_empty() {
                    score += self.bias[e];
                }
                let last = top[k - 1];
                if score > last.1 || (score == last.1 && (e as u32) < last.0) {
                    let mut pos = k - 1;
                    while pos > 0 {
                        let prev = top[pos - 1];
                        if score > prev.1 || (score == prev.1 && (e as u32) < prev.0) {
                            top[pos] = prev;
                            pos -= 1;
                        } else {
                            break;
                        }
                    }
                    top[pos] = (e as u32, score);
                }
            }
            for &(eid, sc) in &top[..k] {
                let idx = eid as usize;
                if idx < n_exp {
                    vote_cnt[idx] = vote_cnt[idx].saturating_add(1);
                    vote_sum[idx] += sc;
                }
            }
        }

        let mut ranked: Vec<(u32, u16, f32)> = (0..n_exp)
            .filter_map(|e| (vote_cnt[e] > 0).then_some((e as u32, vote_cnt[e], vote_sum[e])))
            .collect();
        ranked.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        for &(eid, _, _) in ranked.iter().take(max_candidates) {
            out_eids.push(eid);
        }
    }
}

pub(super) struct Qwen35MoeModelData {
    pub(super) moe_cfg: MoeFfnConfig,
    pub(super) trunk_slabs: Vec<MoeTrunkSlab>,
    pub(super) layer_descs: Vec<Qwen4LayerDesc>,
    pub(super) expert_names: Vec<ExpertNames>,
    pub(super) max_expert_bytes: usize,
    pub(super) lookahead_routers: Vec<BiasRouterI8>,
}

#[inline]
fn q35_moe_align128(x: usize) -> usize {
    (x + 127) & !127
}

pub(crate) fn q35_moe_batch_fits_l2(cfg: &Qwen35Config, moe: &MoeFfnConfig, batch: usize) -> bool {
    const L2_BYTES: usize = 4096 * 1024;
    const CANONICAL_L2_BYTES: usize = 5888 * 1024;
    const OFF_SCRATCH: usize = 1700 * 1024;
    if batch == 0 || batch > Q4_PREFILL_MAX_B {
        return false;
    }
    let hs = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let q_bytes = q35_moe_align128(batch * q_dim * 4);
    let kv_bytes = q35_moe_align128(batch * kv_dim * 4);
    let hs_bytes = q35_moe_align128(batch * hs * 4);

    if cfg.gated_attention {
        let q_gate_bytes = q35_moe_align128(batch * q_dim * 2 * 4);
        let rope_end = OFF_SCRATCH + q_gate_bytes + 2 * kv_bytes + 2 * q_bytes;
        let out_end = OFF_SCRATCH + q_bytes + hs_bytes;
        if rope_end > L2_BYTES || out_end > L2_BYTES {
            return false;
        }
    } else {
        let attn_end = OFF_SCRATCH + 2 * q_bytes + 2 * kv_bytes;
        if attn_end > L2_BYTES || OFF_SCRATCH + hs_bytes > L2_BYTES {
            return false;
        }
    }

    if cfg.conv_mix.as_ref().is_some_and(|m| m.layer_kinds.contains(&DenseLayerKind::ShortConv)) {
        let sc_end = OFF_SCRATCH + q35_moe_align128(batch * 3 * hs * 4) + hs_bytes;
        if sc_end > L2_BYTES {
            return false;
        }
    }

    let r_end = OFF_SCRATCH
        + q35_moe_align128(batch * moe.num_experts * 4)
        + 2 * q35_moe_align128(batch * moe.shared_intermediate * 4);
    let exp_out_end = OFF_SCRATCH + q35_moe_align128(batch * moe.top_k * hs * 4);
    r_end <= L2_BYTES && exp_out_end <= CANONICAL_L2_BYTES
}

pub(crate) fn compute_q35_moe_max_prefill_batch(
    cfg: &Qwen35Config,
    moe: &MoeFfnConfig,
    cache_slots: usize,
    requested_b: usize,
) -> usize {
    let cap_b = requested_b.clamp(1, Q4_PREFILL_MAX_B);
    for b in (1..=cap_b).rev() {
        let max_uniq = (b * moe.top_k).min(moe.num_experts);
        if max_uniq + 16 <= cache_slots && q35_moe_batch_fits_l2(cfg, moe, b) {
            return b;
        }
    }
    1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlidingRestoreLayer {
    pub kv_k_off: u32,
    pub kv_v_off: u32,
    pub snap_k_off: u32,
    pub snap_v_off: u32,
    pub cap: usize,
}

pub fn build_sliding_restore_entries(
    layers: &[SlidingRestoreLayer],
    fmt: KvFormat,
    n_kv: usize,
    hd: usize,
    abs_pos: usize,
    out: &mut Vec<Qwen35RestoreEntry>,
) {
    out.clear();
    for sl in layers {
        if abs_pos < sl.cap {
            continue;
        }
        let ring_slot = abs_pos % sl.cap;
        match fmt {
            KvFormat::F16 => {
                let row_bytes = (hd * 2) as u32;
                for head in 0..n_kv {
                    let kv_off_bytes = ((head * sl.cap + ring_slot) * hd * 2) as u32;
                    let sn_off_bytes = (head * hd * 2) as u32;
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_k_off + kv_off_bytes,
                        src_off: sl.snap_k_off + sn_off_bytes,
                        n_bytes: row_bytes,
                    });
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_v_off + kv_off_bytes,
                        src_off: sl.snap_v_off + sn_off_bytes,
                        n_bytes: row_bytes,
                    });
                }
            }
            KvFormat::Q8G32 => {
                let q_row_bytes = hd as u32;
                let sc_row_bytes = ((hd / 32) * 2) as u32;
                let kv_sc_base = kv_q8_scale_offset(n_kv, sl.cap, hd) as u32;
                let sn_sc_base = kv_q8_scale_offset(n_kv, 1, hd) as u32;
                for head in 0..n_kv {
                    let kv_q_off = ((head * sl.cap + ring_slot) * hd) as u32;
                    let sn_q_off = (head * hd) as u32;
                    let kv_sc_off = kv_sc_base + ((head * sl.cap + ring_slot) * (hd / 32) * 2) as u32;
                    let sn_sc_off = sn_sc_base + (head * (hd / 32) * 2) as u32;
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_k_off + kv_q_off,
                        src_off: sl.snap_k_off + sn_q_off,
                        n_bytes: q_row_bytes,
                    });
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_k_off + kv_sc_off,
                        src_off: sl.snap_k_off + sn_sc_off,
                        n_bytes: sc_row_bytes,
                    });
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_v_off + kv_q_off,
                        src_off: sl.snap_v_off + sn_q_off,
                        n_bytes: q_row_bytes,
                    });
                    out.push(Qwen35RestoreEntry {
                        dst_off: sl.kv_v_off + kv_sc_off,
                        src_off: sl.snap_v_off + sn_sc_off,
                        n_bytes: sc_row_bytes,
                    });
                }
            }
        }
    }
}

pub struct Qwen35HexagonModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    pub dsp_threads: u32,
    pub power_vote_mask: u32,
    pub hmx_on: bool,
    pub(super) dsp_lease: DspResourceLease,
    pub(super) slabs: Vec<Qwen35RpcSlab>,
    pub(super) moe: Option<Qwen35MoeModelData>,
    pub(super) lm_head_name: String,
    pub(super) lm_head_ptr: *mut u8,
    pub(super) lm_head_size: usize,
    pub(super) lm_head_dsp_va: u64,
    pub(super) lm_head_sc_off: u32,
    pub(super) lm_head_hi_off: u32,
    pub(super) lm_head_is_q3: bool,
    pub(crate) lm_head_striped: bool,
    pub(super) meta_ptr: *mut u8,
    pub(super) meta_size: usize,
    pub(super) meta_dsp_va: u64,
    pub(super) meta_final_norm_off: u32,
    pub(super) kv_format: KvFormat,
    pub(super) state_layout: Qwen35HexStateLayout,
    pub(super) state_total_bytes: usize,
    pub(super) max_verify_batch: usize,
    pub(super) snap_step_stride: usize,
    pub(super) layer_snap_offs: Vec<(u32, u32)>,
    pub(super) restore_entries: Vec<Qwen35RestoreEntry>,
    pub(super) sliding_restore_layers: Vec<SlidingRestoreLayer>,
    pub(super) static_mapped_bytes: u64,
    pub(super) model_pinned_bytes: u64,
    pub(super) va_window_bytes: u64,
    pub(super) mem_avail_at_load: Option<u64>,
    pub(super) aux_tap_tracker: AuxTapOwnerTracker,
    pub(super) final_norm: Vec<f32>,
    pub(super) inv_freq: Vec<f32>,
    pub(super) sliding_inv_freq: Option<Vec<f32>>,
}

unsafe impl Send for Qwen35HexagonModel {}
unsafe impl Sync for Qwen35HexagonModel {}


impl Qwen35HexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let kv_format = hex_kv_format_from_env()?;
        let mem_avail_at_load = aegon_core::mem_guard::read_mem_available_bytes();
        let mem_margin_at_load = aegon_core::mem_guard::mem_margin_bytes();
        let cfg = weights.load_qwen35_runtime_config()?;
        validate_qwen35_hexagon_config(&cfg)?;
        validate_qwen35_hexagon_norm_quant_tails(&cfg, &weights)?;
        if max_ctx == 0 {
            return Err("qwen35 hexagon: max_ctx must be > 0".into());
        }
        let preloaded_rpc = FastRpc::load(Some(dsp_dir)).ok().map(Arc::new);
        let dsp_arch = preloaded_rpc.as_ref().and_then(|r| r.dsp_arch());
        let max_fit = max_hexagon_ctx_for_arch(&weights, kv_format, 0, dsp_arch)?;
        if max_ctx > max_fit {
            let mode = match kv_format {
                KvFormat::Q8G32 => "q8",
                KvFormat::F16 => "fp",
            };
            return Err(format!(
                "qwen35 hexagon: requested max_ctx {max_ctx} exceeds 32-bit DSP VA / {mode} kernel limit (largest that fits: {max_fit})"
            ));
        }
        let planned = planned_qwen35_hexagon_budget_report_for_arch_with_mem(
            &weights,
            max_ctx,
            kv_format,
            dsp_arch,
            mem_avail_at_load,
            mem_margin_at_load,
        )?
        .total_planned_bytes;
        if planned > 0 && mem_avail_at_load.is_none() {
            eprintln!(
                "aegon: warning: could not read MemAvailable from /proc/meminfo; skipping pinned-memory guard"
            );
        }
        aegon_core::mem_guard::check_pinned_memory_decision(
            planned,
            mem_avail_at_load,
            mem_margin_at_load,
            Some("try --backend cpu"),
        )?;
        let tokenizer = weights.load_tokenizer()?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };

        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let q_rows = cfg.attn_q_rows();

        let state_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, kv_format);
        let mut snap_cursor = 0u64;
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_snap_offs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut restore_entries = Vec::new();
        let mut sliding_restore_layers = Vec::new();
        for off in &state_layout.layers {
            match *off {
                Qwen35HexLayerOff::FullAttn { k_off, v_off } => {
                    layer_state_offs.push((k_off as u32, v_off as u32));
                    layer_snap_offs.push((0u32, 0u32));
                }
                Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap } => {
                    layer_state_offs.push((k_off as u32, v_off as u32));
                    let slot_kv_bytes =
                        hex_kv_snapshot_slot_bytes(kv_format, cfg.num_key_value_heads, cfg.head_dim) as u64;
                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_k_off = snap_cursor as u32;
                    snap_cursor += slot_kv_bytes;
                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_v_off = snap_cursor as u32;
                    snap_cursor += slot_kv_bytes;
                    layer_snap_offs.push((snap_k_off, snap_v_off));
                    sliding_restore_layers.push(SlidingRestoreLayer {
                        kv_k_off: k_off as u32,
                        kv_v_off: v_off as u32,
                        snap_k_off,
                        snap_v_off,
                        cap,
                    });
                }
                Qwen35HexLayerOff::DeltaNet { conv_off, s_off } => {
                    let conv_bytes = (state_layout.conv_len * 4) as u64;
                    let s_bytes = (state_layout.s_len * 4) as u64;
                    layer_state_offs.push((conv_off as u32, s_off as u32));

                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_conv_off = snap_cursor as u32;
                    snap_cursor += conv_bytes;
                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_s_off = snap_cursor as u32;
                    snap_cursor += s_bytes;
                    layer_snap_offs.push((snap_conv_off, snap_s_off));

                    restore_entries.push(Qwen35RestoreEntry {
                        dst_off: conv_off as u32,
                        src_off: snap_conv_off,
                        n_bytes: conv_bytes as u32,
                    });
                    restore_entries.push(Qwen35RestoreEntry {
                        dst_off: s_off as u32,
                        src_off: snap_s_off,
                        n_bytes: s_bytes as u32,
                    });
                }
                Qwen35HexLayerOff::ShortConv { conv_off, conv_len } => {
                    let conv_bytes = (conv_len * 4) as u64;
                    layer_state_offs.push((conv_off as u32, 0u32));

                    snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                    let snap_conv_off = snap_cursor as u32;
                    snap_cursor += conv_bytes;
                    layer_snap_offs.push((snap_conv_off, 0u32));

                    restore_entries.push(Qwen35RestoreEntry {
                        dst_off: conv_off as u32,
                        src_off: snap_conv_off,
                        n_bytes: conv_bytes as u32,
                    });
                }
            }
        }
        let state_total_bytes = state_layout.total_bytes;
        let max_verify_batch = max_verify_batch_for_config(&cfg);
        let snap_step_stride = align_up(snap_cursor, DATA_ALIGN) as usize;
        let snap_total_bytes = if snap_step_stride > 0 {
            align_up(((max_verify_batch - 1) * snap_step_stride) as u64, 4096)
        } else {
            0
        };
        let _ = (d_k, d_v);

        let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
        let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let conv_kernel = cfg.conv_mix.as_ref().map_or(0, |m| m.conv_kernel);
        let sliding_window = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let has_sliding = (0..cfg.num_hidden_layers).any(|l| cfg.layer_kind(l) == DenseLayerKind::SlidingAttn);
        let sliding_inv_freq: Option<Vec<f32>> = if has_sliding {
            let sl = (0..cfg.num_hidden_layers)
                .find(|&l| cfg.layer_kind(l) == DenseLayerKind::SlidingAttn)
                .unwrap();
            let (s_rot, s_theta) = cfg.rope_for_layer(sl);
            let half_s = s_rot / 2;
            Some(
                (0..half_s)
                    .map(|k| 1.0 / s_theta.powf((2 * k) as f32 / s_rot as f32))
                    .collect(),
            )
        } else {
            None
        };

        let dense_layer_end = cfg
            .moe
            .as_ref()
            .map(|m| m.first_moe_layer.min(cfg.num_hidden_layers))
            .unwrap_or(cfg.num_hidden_layers);
        let has_moe = cfg
            .moe
            .as_ref()
            .is_some_and(|m| m.first_moe_layer < cfg.num_hidden_layers);

        struct SlabPlan {
            start: usize,
            end: usize,
            slab_size: usize,
            descs: [Qwen35LayerDesc; MAX_SLAB_LAYERS],
        }
        let mut slab_plans = Vec::new();
        let mut total_slab_bytes = 0u64;
        let mut start = 0usize;
        while start < dense_layer_end {
            let end = (start + LAYERS_PER_SLAB).min(dense_layer_end);
            let mut cursor = 0u64;
            let mut descs = [Qwen35LayerDesc::default(); MAX_SLAB_LAYERS];

            let alloc_f32 = |cur: &mut u64, name: &str| -> Result<u32, String> {
                let v = weights.read_f32_vec(name)?;
                let len = (v.len() * 4) as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("blk.{l}");
                let kind = cfg.layer_kind(l);
                let kind_u32 = match kind {
                    DenseLayerKind::DeltaNet => QWEN35_LAYER_DELTANET,
                    DenseLayerKind::FullAttn => QWEN35_LAYER_FULL_ATTN,
                    DenseLayerKind::SlidingAttn => QWEN35_LAYER_SLIDING_ATTN,
                    DenseLayerKind::ShortConv => QWEN35_LAYER_SHORTCONV,
                };
                let mut d = Qwen35LayerDesc {
                    layer_idx: l as u32,
                    is_full_attn: kind_u32,
                    attn_norm_off: alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?,
                    post_attn_norm_off: alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?,
                    ..Default::default()
                };
                if sandwich_norm {
                    d.post_op_norm_off = alloc_f32(&mut cursor, &format!("{p}.post_op_norm.weight"))?;
                    d.post_ffn_norm_off = alloc_f32(&mut cursor, &format!("{p}.post_ffn_norm.weight"))?;
                }

                match kind {
                    DenseLayerKind::DeltaNet => {
                        let (conv_off, s_off) = layer_state_offs[l];
                        let (snap_conv_off, snap_s_off) = layer_snap_offs[l];
                        d.state_conv_off = conv_off;
                        d.state_s_off = s_off;
                        d.snap_conv_off = snap_conv_off;
                        d.snap_s_off = snap_s_off;
                        let qkv_name = format!("{p}.attn_qkv.weight");
                        let (o, h, s, dt, qkv_had) =
                            crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &qkv_name, qkv_dim, cfg.hidden_size)?;
                        d.qkv_qs_off = o; d.qkv_hi_off = h; d.qkv_sc_off = s;
                        record_layer_slot_dtype(&mut d, 0, dt);

                        let gdn_name = format!("{p}.attn_gate.weight");
                        let (o, h, s, dt, gdn_had) =
                            crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &gdn_name, cfg.ssm_inner_size, cfg.hidden_size)?;
                        d.gate_dn_qs_off = o; d.gate_dn_hi_off = h; d.gate_dn_sc_off = s;
                        record_layer_slot_dtype(&mut d, 1, dt);
                        let in_had = merge_group_had(&format!("{p}.dn_in"), &qkv_name, qkv_had, &gdn_name, gdn_had)?;
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let (o, h, s, dt, out_had) = crate::alloc_dsp_mat_allow_fitq(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ssm_out.weight"),
                            cfg.hidden_size,
                            cfg.ssm_inner_size,
                        )?;
                        d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                        record_layer_slot_dtype(&mut d, 3, dt);
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                        d.ssm_alpha_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_alpha.weight"))?;
                        d.ssm_beta_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_beta.weight"))?;
                        d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                        d.ssm_a_off = alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                        d.ssm_dt_bias_off = alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                        d.ssm_norm_off = alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
                    }
                    DenseLayerKind::ShortConv => {
                        let (conv_off, _) = layer_state_offs[l];
                        let (snap_conv_off, _) = layer_snap_offs[l];
                        d.state_conv_off = conv_off;
                        d.snap_conv_off = snap_conv_off;
                        let in_name = format!("{p}.shortconv.in_proj.weight");
                        let (o, h, s, dt, in_had) = crate::alloc_dsp_mat_allow_fitq(
                            &weights,
                            &mut cursor,
                            &in_name,
                            3 * cfg.hidden_size,
                            cfg.hidden_size,
                        )?;
                        d.qkv_qs_off = o; d.qkv_hi_off = h; d.qkv_sc_off = s;
                        record_layer_slot_dtype(&mut d, 0, dt);
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let (o, h, s, dt, out_had) = crate::alloc_dsp_mat_allow_fitq(
                            &weights,
                            &mut cursor,
                            &format!("{p}.shortconv.out_proj.weight"),
                            cfg.hidden_size,
                            cfg.hidden_size,
                        )?;
                        d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                        record_layer_slot_dtype(&mut d, 3, dt);
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                        d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.shortconv.conv.weight"))?;
                    }
                    DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                        let (k_off, v_off) = layer_state_offs[l];
                        let (snap_k_off, snap_v_off) = layer_snap_offs[l];
                        d.kv_k_off = k_off;
                        d.kv_v_off = v_off;
                        d.snap_conv_off = snap_k_off;
                        d.snap_s_off = snap_v_off;
                        if cfg.qk_norm {
                            d.q_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                            d.k_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                        }
                        if head_gate_enabled {
                            d.head_gate_f32_off =
                                alloc_f32(&mut cursor, &format!("{p}.attn_head_gate.weight"))?;
                        }

                        let q_name = format!("{p}.attn_q.weight");
                        let (o, h, s, dt, q_had) =
                            crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &q_name, q_rows, cfg.hidden_size)?;
                        d.q_qs_off = o; d.q_hi_off = h; d.q_sc_off = s;
                        record_layer_slot_dtype(&mut d, 0, dt);

                        let k_name = format!("{p}.attn_k.weight");
                        let (o, h, s, dt, k_had) =
                            crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &k_name, kv_dim, cfg.hidden_size)?;
                        d.k_qs_off = o; d.k_hi_off = h; d.k_sc_off = s;
                        record_layer_slot_dtype(&mut d, 1, dt);
                        let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, q_had, &k_name, k_had)?;

                        let v_name = format!("{p}.attn_v.weight");
                        let (o, h, s, dt, v_had) =
                            crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &v_name, kv_dim, cfg.hidden_size)?;
                        d.v_qs_off = o; d.v_hi_off = h; d.v_sc_off = s;
                        record_layer_slot_dtype(&mut d, 2, dt);
                        let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, in_had, &v_name, v_had)?;
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let (o, h, s, dt, out_had) = crate::alloc_dsp_mat_allow_fitq(
                            &weights,
                            &mut cursor,
                            &format!("{p}.attn_output.weight"),
                            cfg.hidden_size,
                            q_dim,
                        )?;
                        d.o_qs_off = o; d.o_hi_off = h; d.o_sc_off = s;
                        record_layer_slot_dtype(&mut d, 3, dt);
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);
                    }
                }

                let fg_name = format!("{p}.ffn_gate.weight");
                let (o, h, s, dt, fg_had) =
                    crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &fg_name, cfg.intermediate_size, cfg.hidden_size)?;
                d.ffn_gate_qs_off = o; d.ffn_gate_hi_off = h; d.ffn_gate_sc_off = s;
                record_layer_slot_dtype(&mut d, 4, dt);

                let fu_name = format!("{p}.ffn_up.weight");
                let (o, h, s, dt, fu_had) =
                    crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &fu_name, cfg.intermediate_size, cfg.hidden_size)?;
                d.ffn_up_qs_off = o; d.ffn_up_hi_off = h; d.ffn_up_sc_off = s;
                record_layer_slot_dtype(&mut d, 5, dt);
                let gu_had = merge_group_had(&format!("{p}.ffn_gu"), &fg_name, fg_had, &fu_name, fu_had)?;
                pack_had_log2(&mut d.had_log2_pack, 2, gu_had);

                let (o, h, s, dt, fd_had) = crate::alloc_dsp_mat_allow_fitq(
                    &weights,
                    &mut cursor,
                    &format!("{p}.ffn_down.weight"),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                )?;
                d.ffn_down_qs_off = o; d.ffn_down_hi_off = h; d.ffn_down_sc_off = s;
                record_layer_slot_dtype(&mut d, 6, dt);
                pack_had_log2(&mut d.had_log2_pack, 3, fd_had);

                descs[li] = d;
            }

            let slab_size = align_up(cursor, 4096) as usize;
            total_slab_bytes = total_slab_bytes.saturating_add(slab_size as u64);
            slab_plans.push(SlabPlan { start, end, slab_size, descs });
            start = end;
        }

        struct MoeTrunkSlabPlan {
            start: usize,
            end: usize,
            slab_size: usize,
            descs: Vec<Qwen4LayerDesc>,
        }
        let mut moe_slab_plans: Vec<MoeTrunkSlabPlan> = Vec::new();
        let mut moe_expert_names: Vec<ExpertNames> = Vec::new();
        let mut moe_max_expert_bytes = 0usize;
        let mut moe_lookahead_routers: Vec<BiasRouterI8> = Vec::new();
        let mut moe_min_cache_bytes = 0u64;

        if has_moe {
            let moe = cfg.moe.as_ref().unwrap();
            let hs = cfg.hidden_size;
            let sh_inter = moe.shared_intermediate;
            let mut mstart = dense_layer_end;
            while mstart < cfg.num_hidden_layers {
                let mend = (mstart + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
                let mut cursor = 0u64;
                let mut mdescs = Vec::with_capacity(mend - mstart);

                let alloc_f32_len = |cur: &mut u64, n_f32: usize| -> u32 {
                    let len = (n_f32 * 4) as u64;
                    *cur = align_up(*cur, DATA_ALIGN);
                    let off = *cur as u32;
                    *cur += len;
                    off
                };
                let alloc_f32 = |cur: &mut u64, name: &str| -> Result<u32, String> {
                    let v = weights.read_f32_vec(name)?;
                    Ok(alloc_f32_len(cur, v.len()))
                };

                for l in mstart..mend {
                    let p = format!("blk.{l}");
                    let is_sc = cfg.layer_kind(l) == DenseLayerKind::ShortConv;
                    let (st0, st1) = layer_state_offs[l];
                    let has_shexp_gate = sh_inter > 0
                        && weights
                            .read_f32_vec(&format!("{p}.ffn_gate_inp_shexp.weight"))
                            .is_ok();
                    let kv_flag = match kv_format {
                        KvFormat::Q8G32 => Q4_LAYER_FLAG_KV_Q8,
                        KvFormat::F16 => Q4_LAYER_FLAG_KV_FP16,
                    };
                    let layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL
                        | kv_flag
                        | Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS
                        | if !cfg.qk_norm { Q4_LAYER_FLAG_NO_QK_NORM } else { 0 }
                        | if !cfg.gated_attention { Q4_LAYER_FLAG_UNGATED_ATTN } else { 0 }
                        | if !has_shexp_gate { Q4_LAYER_FLAG_NO_SHEXP_GATE } else { 0 }
                        | if is_sc { Q4_LAYER_FLAG_SHORTCONV } else { 0 };

                    let mut d = Qwen4LayerDesc {
                        is_full_attn: if is_sc { 0 } else { 1 },
                        pos: 0,
                        hidden_size: hs as u32,
                        hc_count: 1,
                        hc_lowrank: 0,
                        num_heads: cfg.num_attention_heads as u32,
                        num_kv_heads: cfg.num_key_value_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        rotary_dim: cfg.rotary_dim as u32,
                        ssm_num_k_heads: 0,
                        ssm_num_v_heads: 0,
                        ssm_state_size: if is_sc { conv_kernel as u32 } else { 0 },
                        ssm_inner_size: 0,
                        num_experts: moe.num_experts as u32,
                        top_k: moe.top_k as u32,
                        shexp_inter: sh_inter as u32,
                        kv_capacity: max_ctx as u32,
                        rms_norm_eps: cfg.rms_norm_eps,
                        state_conv_off: if is_sc { st0 } else { 0 },
                        kv_k_off: if is_sc { 0 } else { st0 },
                        kv_v_off: if is_sc { 0 } else { st1 },
                        layer_flags,
                        attention_scale: cfg.attention_scale,
                        routed_scaling: moe.routed_scaling,
                        router_norm_eps: moe.norm_eps,
                        layer_idx: l as u32,
                        ..Default::default()
                    };

                    d.hc_attn_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?;
                    d.hc_ffn_norm_off = alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?;
                    let pack_moe_dt = |mask: &mut u32, slot: u32, dt: u32, name: &str| -> Result<(), String> {
                        if dt == MAT_DTYPE_FITQ {
                            return Err(format!("FITQ dense matrices are not supported in MoE trunk slabs: '{name}'"));
                        }
                        pack_mat_dtype(mask, slot, dt);
                        Ok(())
                    };
                    if is_sc {
                        let in_name = format!("{p}.shortconv.in_proj.weight");
                        let (o, h, s, dt, in_had) = alloc_dsp_mat(&weights, &mut cursor, &in_name, 3 * hs, hs)?;
                        d.qkv_gate_qs_off = o; d.qkv_gate_hi_off = h; d.qkv_gate_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 0, dt, &in_name)?;
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let out_name = format!("{p}.shortconv.out_proj.weight");
                        let (o, h, s, dt, out_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &out_name,
                            hs,
                            hs,
                        )?;
                        d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 3, dt, &out_name)?;
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                        d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.shortconv.conv.weight"))?;
                    } else {
                        if cfg.qk_norm {
                            d.q_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                            d.k_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                        }

                        let q_name = format!("{p}.attn_q.weight");
                        let (o, h, s, dt, q_had) = alloc_dsp_mat(&weights, &mut cursor, &q_name, q_rows, hs)?;
                        d.q_qs_off = o; d.q_hi_off = h; d.q_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 0, dt, &q_name)?;

                        let k_name = format!("{p}.attn_k.weight");
                        let (o, h, s, dt, k_had) = alloc_dsp_mat(&weights, &mut cursor, &k_name, kv_dim, hs)?;
                        d.k_qs_off = o; d.k_hi_off = h; d.k_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 1, dt, &k_name)?;
                        let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, q_had, &k_name, k_had)?;

                        let v_name = format!("{p}.attn_v.weight");
                        let (o, h, s, dt, v_had) = alloc_dsp_mat(&weights, &mut cursor, &v_name, kv_dim, hs)?;
                        d.v_qs_off = o; d.v_hi_off = h; d.v_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 2, dt, &v_name)?;
                        let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, in_had, &v_name, v_had)?;
                        pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                        let o_name = format!("{p}.attn_output.weight");
                        let (o, h, s, dt, out_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &o_name,
                            hs,
                            q_dim,
                        )?;
                        d.o_qs_off = o; d.o_hi_off = h; d.o_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 3, dt, &o_name)?;
                        pack_had_log2(&mut d.had_log2_pack, 1, out_had);
                    }

                    let router_w = weights.read_f32_vec(&format!("{p}.ffn_gate_inp.weight"))?;
                    if router_w.len() != moe.num_experts * hs {
                        return Err(format!(
                            "layer {l} router len {} != num_experts*hs ({})",
                            router_w.len(),
                            moe.num_experts * hs
                        ));
                    }
                    d.router_f32_off = alloc_f32_len(&mut cursor, router_w.len());

                    let bias_opt = weights.read_f32_vec(&format!("{p}.exp_probs_b.bias")).ok();
                    if let Some(ref b) = bias_opt {
                        if b.len() != moe.num_experts {
                            return Err(format!(
                                "layer {l} router bias len {} != num_experts ({})",
                                b.len(),
                                moe.num_experts
                            ));
                        }
                        d.router_bias_f32_off = alloc_f32_len(&mut cursor, b.len());
                    }
                    moe_lookahead_routers.push(BiasRouterI8::new(
                        &router_w,
                        bias_opt.as_deref(),
                        moe.num_experts,
                    ));

                    if sh_inter > 0 {
                        if has_shexp_gate {
                            d.shexp_gate_inp_off =
                                alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp_shexp.weight"))?;
                        }
                        let sg_name = format!("{p}.ffn_gate_shexp.weight");
                        let (o, h, s, dt, sg_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &sg_name, sh_inter, hs)?;
                        d.shexp_gate_qs_off = o; d.shexp_gate_hi_off = h; d.shexp_gate_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 4, dt, &sg_name)?;

                        let su_name = format!("{p}.ffn_up_shexp.weight");
                        let (o, h, s, dt, su_had) =
                            alloc_dsp_mat(&weights, &mut cursor, &su_name, sh_inter, hs)?;
                        d.shexp_up_qs_off = o; d.shexp_up_hi_off = h; d.shexp_up_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 5, dt, &su_name)?;
                        let sgu_had =
                            merge_group_had(&format!("{p}.shexp_gu"), &sg_name, sg_had, &su_name, su_had)?;
                        pack_had_log2(&mut d.had_log2_pack, 2, sgu_had);

                        let sd_name = format!("{p}.ffn_down_shexp.weight");
                        let (o, h, s, dt, sd_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &sd_name,
                            hs,
                            sh_inter,
                        )?;
                        d.shexp_down_qs_off = o; d.shexp_down_hi_off = h; d.shexp_down_sc_off = s;
                        pack_moe_dt(&mut d.mat_dtypes, 6, dt, &sd_name)?;
                        pack_had_log2(&mut d.had_log2_pack, 3, sd_had);
                    }

                    let en = inspect_qwen35_moe_layer_experts(&weights, &cfg, moe, l)?;
                    moe_max_expert_bytes = moe_max_expert_bytes.max(en.max_payload_bytes());
                    moe_expert_names.push(en);

                    mdescs.push(d);
                }

                let slab_size = align_up(cursor, 4096) as usize;
                total_slab_bytes = total_slab_bytes.saturating_add(slab_size as u64);
                moe_slab_plans.push(MoeTrunkSlabPlan {
                    start: mstart,
                    end: mend,
                    slab_size,
                    descs: mdescs,
                });
                mstart = mend;
            }
            let all_fitq =
                !moe_expert_names.is_empty() && moe_expert_names.iter().all(|en| en.is_fitq);
            if moe_expert_names.iter().all(|en| en.is_aegon() || en.is_fitq) {
                moe_max_expert_bytes = moe_max_expert_bytes.max(weights.max_expert_bytes());
                if !all_fitq {
                    moe_max_expert_bytes =
                        moe_max_expert_bytes.max(weights.max_expert_padded_bytes());
                }
            }
            let (_, _, min_b, _) = qwen35_moe_min_cache_bytes(&cfg, moe, moe_max_expert_bytes);
            moe_min_cache_bytes = min_b;
        }

        let va_reserve = compute_dsp_dynamic_va_reserve_generic(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.hidden_size,
            max_verify_batch,
            Q4_PREFILL_MAX_B,
            hex_speculative_enabled(),
            dsp_va_reserve_env_override_mb(),
        );
        let window_bytes = hexagon_window_bytes_for_arch(has_moe, dsp_arch);
        check_qwen35_hexagon_memory_budget_with_reserve(
            total_slab_bytes.saturating_add(moe_min_cache_bytes),
            state_total_bytes as u64,
            snap_total_bytes,
            va_reserve,
            window_bytes,
        )?;

        let rpc = match preloaded_rpc {
            Some(r) => r,
            None => Arc::new(FastRpc::load(Some(dsp_dir))?),
        };
        let window_bytes = hexagon_window_bytes_for_arch(has_moe, rpc.dsp_arch());
        check_qwen35_hexagon_memory_budget_with_reserve(
            total_slab_bytes.saturating_add(moe_min_cache_bytes),
            state_total_bytes as u64,
            snap_total_bytes,
            va_reserve,
            window_bytes,
        )?;
        rpc.enable_unsigned_pd()?;
        let uri = rpc.dsp_skel_uri()?;
        let dsp_handle = rpc.open(uri)?;

        let mut load_guard = crate::fastrpc::LoadGuard::new(Arc::clone(&rpc), dsp_handle);

        let init_out = rpc.dsp_init_with_udma_watched(dsp_handle, 4, 8 * 1024 * 1024)?;
        let stripe_on = hvx_stripe_enabled(init_out[1]);
        let hmx_on = hmx_init_ok(init_out[5]);
        let has_3d_moe = moe_expert_names.iter().any(|en| en.is_aegon_3d);
        if has_3d_moe && !stripe_on {
            return Err(
                "Hexagon Q3/Q4 MoE requires VTCM striped HVX kernels (VTCM >= 6.5 MB and AEGON_HVX_NO_STRIPE unset)"
                    .into(),
            );
        }
        let dsp_lease = DspResourceLease::new(4, 8 * 1024 * 1024, stripe_on, hmx_on, true);
        dsp_lease.yield_resources(&rpc, dsp_handle);
        let mut stripe_rearrange_dur = std::time::Duration::ZERO;
        let mut stripe_mat_count = 0usize;
        let slab_flags = (if cfg.qk_norm { QWEN35_SLAB_FLAG_QK_NORM } else { 0 })
            | (if cfg.gated_attention { QWEN35_SLAB_FLAG_GATED_ATTN } else { 0 })
            | (if sandwich_norm { QWEN35_SLAB_FLAG_SANDWICH_NORM } else { 0 })
            | (if head_gate_enabled { QWEN35_SLAB_FLAG_HEAD_GATE } else { 0 })
            | (if sliding_inv_freq.is_some() { QWEN35_SLAB_FLAG_DUAL_ROPE } else { 0 })
            | (if kv_format == KvFormat::Q8G32 { QWEN35_SLAB_FLAG_KV_Q8 } else { 0 });

        let copy_shortconv_w_transposed = |buf: &mut [u8], name: &str, off: u32, hs: usize, k: usize| -> Result<(), String> {
            let v = weights.read_f32_vec(name)?;
            if v.len() != hs * k {
                return Err(format!("{name}: len {} != hs({hs}) * kernel({k})", v.len()));
            }
            let dst = &mut buf[off as usize..off as usize + v.len() * 4];
            for j in 0..k {
                for d in 0..hs {
                    let out_idx = j * hs + d;
                    dst[out_idx * 4..out_idx * 4 + 4].copy_from_slice(&v[d * k + j].to_le_bytes());
                }
            }
            Ok(())
        };

        let mut slabs = Vec::with_capacity(slab_plans.len());
        for mut plan in slab_plans {
            let start = plan.start;
            let end = plan.end;
            let slab_size = plan.slab_size;
            for li in 0..(end - start) {
                let d = &mut plan.descs[li];
                let dtypes = d.mat_dtypes;
                let fitq_mask = d.fitq_mask;
                let slot_dt = |slot: u32| -> u32 {
                    if (fitq_mask & (1u32 << slot)) != 0 {
                        MAT_DTYPE_FITQ
                    } else {
                        mat_dtype_at(dtypes, slot)
                    }
                };
                if d.is_full_attn == QWEN35_LAYER_DELTANET {
                    pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(slot_dt(0), qkv_dim, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 1, stripe_on && should_stripe_mat(slot_dt(1), cfg.ssm_inner_size, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(slot_dt(3), cfg.hidden_size, cfg.ssm_inner_size));
                } else if d.is_full_attn == QWEN35_LAYER_SHORTCONV {
                    pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(slot_dt(0), 3 * cfg.hidden_size, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(slot_dt(3), cfg.hidden_size, cfg.hidden_size));
                } else {
                    pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(slot_dt(0), q_rows, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 1, stripe_on && should_stripe_mat(slot_dt(1), kv_dim, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 2, stripe_on && should_stripe_mat(slot_dt(2), kv_dim, cfg.hidden_size));
                    pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(slot_dt(3), cfg.hidden_size, q_dim));
                }
                pack_mat_striped(&mut d.mat_dtypes, 4, stripe_on && should_stripe_mat(slot_dt(4), cfg.intermediate_size, cfg.hidden_size));
                pack_mat_striped(&mut d.mat_dtypes, 5, stripe_on && should_stripe_mat(slot_dt(5), cfg.intermediate_size, cfg.hidden_size));
                pack_mat_striped(&mut d.mat_dtypes, 6, stripe_on && should_stripe_mat(slot_dt(6), cfg.hidden_size, cfg.intermediate_size));
            }
            let descs = plan.descs;

            let ptr = rpc.alloc_rpcmem(slab_size)?;
            let guard_idx = load_guard.track(ptr, 0, slab_size);
            let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, slab_size) };

            let copy_f32 = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };

            for (li, l) in (start..end).enumerate() {
                let p = format!("blk.{l}");
                let d = &descs[li];
                let md = d.mat_dtypes;
                let mut copy_slot = |buf: &mut [u8], name: &str, off: u32, slot: u32, rows: usize, cols: usize| -> Result<(), String> {
                    let dt = layer_slot_dtype(d, slot);
                    let st = dt != MAT_DTYPE_FITQ && mat_is_striped(md, slot);
                    let dur = copy_dsp_mat_striped(&weights, buf, name, off, dt, rows, cols, st)?;
                    if st {
                        stripe_rearrange_dur += dur;
                        stripe_mat_count += 1;
                    }
                    Ok(())
                };
                copy_f32(slab_slice, &format!("{p}.attn_norm.weight"), d.attn_norm_off)?;
                copy_f32(slab_slice, &format!("{p}.post_attention_norm.weight"), d.post_attn_norm_off)?;
                if sandwich_norm {
                    copy_f32(slab_slice, &format!("{p}.post_op_norm.weight"), d.post_op_norm_off)?;
                    copy_f32(slab_slice, &format!("{p}.post_ffn_norm.weight"), d.post_ffn_norm_off)?;
                }
                if d.is_full_attn == QWEN35_LAYER_DELTANET {
                    copy_slot(slab_slice, &format!("{p}.attn_qkv.weight"), d.qkv_qs_off, 0, qkv_dim, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.attn_gate.weight"), d.gate_dn_qs_off, 1, cfg.ssm_inner_size, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.ssm_out.weight"), d.ssm_out_qs_off, 3, cfg.hidden_size, cfg.ssm_inner_size)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_alpha.weight"), d.ssm_alpha_f32_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_beta.weight"), d.ssm_beta_f32_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_conv1d.weight"), d.ssm_conv1d_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_a"), d.ssm_a_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_dt.bias"), d.ssm_dt_bias_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_norm.weight"), d.ssm_norm_off)?;
                } else if d.is_full_attn == QWEN35_LAYER_SHORTCONV {
                    copy_slot(slab_slice, &format!("{p}.shortconv.in_proj.weight"), d.qkv_qs_off, 0, 3 * cfg.hidden_size, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.shortconv.out_proj.weight"), d.ssm_out_qs_off, 3, cfg.hidden_size, cfg.hidden_size)?;
                    copy_shortconv_w_transposed(slab_slice, &format!("{p}.shortconv.conv.weight"), d.ssm_conv1d_off, cfg.hidden_size, conv_kernel)?;
                } else {
                    if cfg.qk_norm {
                        copy_f32(slab_slice, &format!("{p}.attn_q_norm.weight"), d.q_norm_off)?;
                        copy_f32(slab_slice, &format!("{p}.attn_k_norm.weight"), d.k_norm_off)?;
                    }
                    if head_gate_enabled {
                        copy_f32(slab_slice, &format!("{p}.attn_head_gate.weight"), d.head_gate_f32_off)?;
                    }
                    copy_slot(slab_slice, &format!("{p}.attn_q.weight"), d.q_qs_off, 0, q_rows, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.attn_k.weight"), d.k_qs_off, 1, kv_dim, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.attn_v.weight"), d.v_qs_off, 2, kv_dim, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.attn_output.weight"), d.o_qs_off, 3, cfg.hidden_size, q_dim)?;
                }
                copy_slot(slab_slice, &format!("{p}.ffn_gate.weight"), d.ffn_gate_qs_off, 4, cfg.intermediate_size, cfg.hidden_size)?;
                copy_slot(slab_slice, &format!("{p}.ffn_up.weight"), d.ffn_up_qs_off, 5, cfg.intermediate_size, cfg.hidden_size)?;
                copy_slot(slab_slice, &format!("{p}.ffn_down.weight"), d.ffn_down_qs_off, 6, cfg.hidden_size, cfg.intermediate_size)?;
            }

            let dsp_va = crate::fastrpc::map_mandatory_rpcmem(
                &rpc,
                dsp_handle,
                ptr,
                slab_size,
                &format!("qwen35 slab {start}..{end}"),
            )?;
            load_guard.set_va(guard_idx, dsp_va);

            let desc_template = Qwen35SlabDesc {
                num_layers: (end - start) as u32,
                pos: 0,
                hidden_size: cfg.hidden_size as u32,
                intermediate_size: cfg.intermediate_size as u32,
                num_heads: cfg.num_attention_heads as u32,
                num_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                rotary_dim: cfg.rotary_dim as u32,
                ssm_num_k_heads: cfg.ssm_num_k_heads as u32,
                ssm_num_v_heads: cfg.ssm_num_v_heads as u32,
                ssm_state_size: cfg.ssm_state_size as u32,
                ssm_inner_size: cfg.ssm_inner_size as u32,
                kv_capacity: max_ctx as u32,
                rms_norm_eps: cfg.rms_norm_eps,
                slab_dsp_va: dsp_va as u32,
                state_dsp_va: 0,
                snap_dsp_va: 0,
                snap_step_stride: 0,
                attention_scale: cfg.attention_scale,
                flags: slab_flags,
                conv_kernel: conv_kernel as u32,
                sliding_window: sliding_window as u32,
                sw_kv_capacity: state_layout.sliding_kv_capacity() as u32,
                layers: descs,
            };
            slabs.push(Qwen35RpcSlab {
                ptr,
                size: slab_size,
                dsp_va,
                desc_template,
            });
        }

        let moe = if has_moe {
            let moe_cfg = cfg.moe.clone().unwrap();
            let hs = cfg.hidden_size;
            let sh_inter = moe_cfg.shared_intermediate;
            let mut trunk_slabs = Vec::with_capacity(moe_slab_plans.len());
            let mut layer_descs = Vec::with_capacity(cfg.num_hidden_layers - dense_layer_end);

            let copy_f32 = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };

            for mut plan in moe_slab_plans {
                let ptr = rpc.alloc_rpcmem(plan.slab_size)?;
                let guard_idx = load_guard.track(ptr, 0, plan.slab_size);
                let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, plan.slab_size) };
                slab_slice.fill(0);

                for (li, l) in (plan.start..plan.end).enumerate() {
                    let p = format!("blk.{l}");
                    let d = &mut plan.descs[li];
                    let is_sc = (d.layer_flags & Q4_LAYER_FLAG_SHORTCONV) != 0;
                    let dtypes = d.mat_dtypes;
                    if is_sc {
                        pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 0), 3 * hs, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 3), hs, hs));
                    } else {
                        pack_mat_striped(&mut d.mat_dtypes, 0, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 0), q_rows, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 1, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 1), kv_dim, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 2, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 2), kv_dim, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 3, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 3), hs, q_dim));
                    }
                    if sh_inter > 0 {
                        pack_mat_striped(&mut d.mat_dtypes, 4, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 4), sh_inter, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 5, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 5), sh_inter, hs));
                        pack_mat_striped(&mut d.mat_dtypes, 6, stripe_on && should_stripe_mat(mat_dtype_at(dtypes, 6), hs, sh_inter));
                    }

                    let md = d.mat_dtypes;
                    let mut copy_slot = |buf: &mut [u8], name: &str, off: u32, slot: u32, rows: usize, cols: usize| -> Result<(), String> {
                        let st = mat_is_striped(md, slot);
                        let dt = mat_dtype_at(md, slot);
                        let dur = copy_dsp_mat_striped(&weights, buf, name, off, dt, rows, cols, st)?;
                        if st {
                            stripe_rearrange_dur += dur;
                            stripe_mat_count += 1;
                        }
                        Ok(())
                    };

                    copy_f32(slab_slice, &format!("{p}.attn_norm.weight"), d.hc_attn_norm_off)?;
                    copy_f32(slab_slice, &format!("{p}.post_attention_norm.weight"), d.hc_ffn_norm_off)?;
                    if is_sc {
                        copy_slot(slab_slice, &format!("{p}.shortconv.in_proj.weight"), d.qkv_gate_qs_off, 0, 3 * hs, hs)?;
                        copy_slot(slab_slice, &format!("{p}.shortconv.out_proj.weight"), d.ssm_out_qs_off, 3, hs, hs)?;
                        copy_shortconv_w_transposed(slab_slice, &format!("{p}.shortconv.conv.weight"), d.ssm_conv1d_off, hs, conv_kernel)?;
                    } else {
                        if cfg.qk_norm {
                            copy_f32(slab_slice, &format!("{p}.attn_q_norm.weight"), d.q_norm_off)?;
                            copy_f32(slab_slice, &format!("{p}.attn_k_norm.weight"), d.k_norm_off)?;
                        }
                        copy_slot(slab_slice, &format!("{p}.attn_q.weight"), d.q_qs_off, 0, q_rows, hs)?;
                        copy_slot(slab_slice, &format!("{p}.attn_k.weight"), d.k_qs_off, 1, kv_dim, hs)?;
                        copy_slot(slab_slice, &format!("{p}.attn_v.weight"), d.v_qs_off, 2, kv_dim, hs)?;
                        copy_slot(slab_slice, &format!("{p}.attn_output.weight"), d.o_qs_off, 3, hs, q_dim)?;
                    }
                    copy_f32(slab_slice, &format!("{p}.ffn_gate_inp.weight"), d.router_f32_off)?;
                    if d.router_bias_f32_off != 0 {
                        copy_f32(slab_slice, &format!("{p}.exp_probs_b.bias"), d.router_bias_f32_off)?;
                    }
                    if sh_inter > 0 {
                        if d.shexp_gate_inp_off != 0 {
                            copy_f32(slab_slice, &format!("{p}.ffn_gate_inp_shexp.weight"), d.shexp_gate_inp_off)?;
                        }
                        copy_slot(slab_slice, &format!("{p}.ffn_gate_shexp.weight"), d.shexp_gate_qs_off, 4, sh_inter, hs)?;
                        copy_slot(slab_slice, &format!("{p}.ffn_up_shexp.weight"), d.shexp_up_qs_off, 5, sh_inter, hs)?;
                        copy_slot(slab_slice, &format!("{p}.ffn_down_shexp.weight"), d.shexp_down_qs_off, 6, hs, sh_inter)?;
                    }
                }

                let dsp_va = crate::fastrpc::map_mandatory_rpcmem(
                    &rpc,
                    dsp_handle,
                    ptr,
                    plan.slab_size,
                    &format!("qwen35 moe trunk slab {}..{}", plan.start, plan.end),
                )?;
                load_guard.set_va(guard_idx, dsp_va);
                for mut d in plan.descs {
                    d.slab_dsp_va = dsp_va as u32;
                    layer_descs.push(d);
                }
                trunk_slabs.push(MoeTrunkSlab {
                    ptr,
                    size: plan.slab_size,
                    dsp_va,
                });
            }

            Some(Qwen35MoeModelData {
                moe_cfg,
                trunk_slabs,
                layer_descs,
                expert_names: moe_expert_names,
                max_expert_bytes: moe_max_expert_bytes,
                lookahead_routers: moe_lookahead_routers,
            })
        } else {
            None
        };

        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let mut lm_head_striped = false;
        let lm_head_is_q3 =
            cfg.hidden_size >= 512 && cfg.hidden_size % 512 == 0 && weights.is_q3_g32(&lm_head_name);
        let lm_head_dt = if lm_head_is_q3 { MAT_DTYPE_Q3_G32 } else { MAT_DTYPE_Q4_G32 };
        let want_lm_head_stripe = stripe_on && should_stripe_mat(lm_head_dt, cfg.vocab_size, cfg.hidden_size);
        let (lm_head_hi_off, lm_head_sc_off) = if lm_head_is_q3 {
            (
                q3_g32_hi1_offset(cfg.vocab_size, cfg.hidden_size) as u32,
                q3_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32,
            )
        } else {
            (0u32, q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32)
        };
        if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
            && weights.hadamard_log2(&lm_head_name) == 0
            && !weights.is_q2_g32(&lm_head_name)
            && !weights.is_q2_g64(&lm_head_name)
        {
            let sz_res = if lm_head_is_q3 {
                weights.q3_soa_size_bytes(&lm_head_name)
            } else {
                weights.q4_soa_size_bytes(&lm_head_name)
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                let try_dsp_lm = if has_moe {
                    let base = qwen35_static_mapped_bytes(
                        total_slab_bytes,
                        0,
                        0,
                        state_total_bytes,
                        snap_total_bytes,
                        true,
                    );
                    let floor_min_cache = moe
                        .as_ref()
                        .map(|m| qwen35_moe_min_cache_bytes(&cfg, &m.moe_cfg, m.max_expert_bytes).2)
                        .unwrap_or(0);
                    qwen35_moe_should_map_optional_dsp_lm_head(
                        base,
                        alloc_sz as u64,
                        floor_min_cache,
                        va_reserve,
                        window_bytes,
                        mem_avail_at_load,
                        mem_margin_at_load,
                    )
                } else {
                    let meta_size_est = if !slabs.is_empty() {
                        let descs_bytes = slabs.len() * std::mem::size_of::<Qwen35SlabDesc>();
                        let fn_off = align_up(descs_bytes as u64, 128) as usize;
                        let fn_bytes = cfg.hidden_size * std::mem::size_of::<f32>();
                        align_up((fn_off + fn_bytes) as u64, 4096) as usize
                    } else {
                        0
                    };
                    let mandatory = qwen35_static_mapped_bytes(
                        total_slab_bytes,
                        0,
                        meta_size_est,
                        state_total_bytes,
                        snap_total_bytes,
                        false,
                    );
                    let legacy_st = Qwen35HexStateLayout::from_config_with_format(
                        &cfg,
                        crate::HEXAGON_LEGACY_DEFAULT_CTX,
                        KvFormat::F16,
                    );
                    let (_, _, legacy_snap) = qwen35_snap_budget_bytes_with_format(
                        &cfg,
                        crate::HEXAGON_LEGACY_DEFAULT_CTX,
                        KvFormat::F16,
                    );
                    let state_kv = (state_total_bytes as u64).saturating_add(snap_total_bytes);
                    let legacy_state_kv =
                        (legacy_st.total_bytes as u64).saturating_add(legacy_snap);
                    crate::should_map_optional_dsp_lm_head(
                        mandatory,
                        alloc_sz as u64,
                        va_reserve,
                        state_kv,
                        legacy_state_kv,
                        window_bytes,
                        mem_avail_at_load,
                        mem_margin_at_load,
                    )
                };
                if try_dsp_lm
                && let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz)
            {
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                let ok = if lm_head_is_q3 {
                    weights.write_matrix_as_q3_soa(&lm_head_name, slice).is_ok()
                } else {
                    weights.write_matrix_as_q4_soa(&lm_head_name, slice).is_ok()
                };
                if ok {
                    if want_lm_head_stripe {
                        let t0 = std::time::Instant::now();
                        if lm_head_is_q3 {
                            crate::q3_stripe_rearrange_in_place(slice, cfg.vocab_size, cfg.hidden_size);
                        } else {
                            crate::q4_stripe_rearrange_in_place(slice, cfg.vocab_size, cfg.hidden_size);
                        }
                        stripe_rearrange_dur += t0.elapsed();
                        stripe_mat_count += 1;
                    }
                    if let Ok(fd) = rpc.to_fd(ptr) {
                        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz } }];
                        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                        if let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz) {
                            if rva != 0 && rva.saturating_add(alloc_sz as u64) <= u32::MAX as u64 {
                                lm_head_ptr = ptr;
                                lm_head_size = alloc_sz;
                                lm_head_dsp_va = rva;
                                lm_head_striped = want_lm_head_stripe;
                                load_guard.track(ptr, rva, alloc_sz);
                            } else {
                                if rva != 0 {
                                    rpc.unmap_static(rva, alloc_sz);
                                }
                                rpc.free_rpcmem(ptr);
                            }
                        } else {
                            rpc.free_rpcmem(ptr);
                        }
                    } else {
                        rpc.free_rpcmem(ptr);
                    }
                } else {
                    rpc.free_rpcmem(ptr);
                }
            }
            }
        }
        if crate::dense_profile_enabled() {
            eprintln!(
                "[qwen35-hex] stripe_on={stripe_on} hmx_on={hmx_on} striped_mats={stripe_mat_count} lm_head_striped={lm_head_striped} rearrange_ms={:.2}",
                stripe_rearrange_dur.as_secs_f64() * 1e3
            );
        }

        let final_norm = weights.read_f32_vec("output_norm.weight")?;
        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();

        let mut meta_ptr: *mut u8 = std::ptr::null_mut();
        let mut meta_size: usize = 0;
        let mut meta_dsp_va: u64 = 0;
        let mut meta_final_norm_off: u32 = 0;
        if !has_moe && !slabs.is_empty() && slabs.iter().all(|s| s.dsp_va != 0) {
            let descs_bytes = slabs.len() * std::mem::size_of::<Qwen35SlabDesc>();
            let fn_off = align_up(descs_bytes as u64, 128) as usize;
            let fn_bytes = final_norm.len() * std::mem::size_of::<f32>();
            let alloc_sz = align_up((fn_off + fn_bytes) as u64, 4096) as usize;
            if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                unsafe {
                    std::ptr::write_bytes(ptr, 0, alloc_sz);
                    let dst_slabs = ptr as *mut Qwen35SlabDesc;
                    for (i, s) in slabs.iter().enumerate() {
                        std::ptr::write(dst_slabs.add(i), s.desc_template);
                    }
                    std::ptr::copy_nonoverlapping(
                        final_norm.as_ptr() as *const u8,
                        ptr.add(fn_off),
                        fn_bytes,
                    );
                }
                let mut mapped_va = 0u64;
                if let Ok(fd) = rpc.to_fd(ptr) {
                    let mut sync_args = [RemoteArg {
                        buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz },
                    }];
                    if rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args).is_ok()
                        && let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz)
                    {
                        if rva != 0 && rva.saturating_add(alloc_sz as u64) <= u32::MAX as u64 {
                            mapped_va = rva;
                        } else if rva != 0 {
                            rpc.unmap_static(rva, alloc_sz);
                        }
                    }
                }
                if mapped_va != 0 {
                    meta_ptr = ptr;
                    meta_size = alloc_sz;
                    meta_dsp_va = mapped_va;
                    meta_final_norm_off = fn_off as u32;
                    load_guard.track(ptr, mapped_va, alloc_sz);
                } else {
                    rpc.free_rpcmem(ptr);
                }
            }
        }

        let static_mapped_bytes = qwen35_static_mapped_bytes(
            total_slab_bytes,
            lm_head_size,
            meta_size,
            state_total_bytes,
            snap_total_bytes,
            has_moe,
        );
        let model_pinned_bytes = total_slab_bytes
            .saturating_add(lm_head_size as u64)
            .saturating_add(meta_size as u64);

        load_guard.disarm();
        Ok(Self {
            weights,
            cfg,
            tokenizer,
            rpc,
            dsp_handle,
            vtcm_bytes: init_out[1],
            dsp_threads: init_out[2] as u32,
            power_vote_mask: init_out[3] as u32,
            hmx_on,
            dsp_lease,
            slabs,
            moe,
            lm_head_name,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            lm_head_hi_off,
            lm_head_is_q3,
            lm_head_striped,
            meta_ptr,
            meta_size,
            meta_dsp_va,
            meta_final_norm_off,
            kv_format,
            state_layout,
            state_total_bytes,
            max_verify_batch,
            snap_step_stride,
            layer_snap_offs,
            restore_entries,
            sliding_restore_layers,
            static_mapped_bytes,
            model_pinned_bytes,
            va_window_bytes: window_bytes,
            mem_avail_at_load,
            aux_tap_tracker: AuxTapOwnerTracker::new(),
            final_norm,
            inv_freq,
            sliding_inv_freq,
        })
    }

    #[inline]
    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    #[inline]
    pub fn lm_head_striped(&self) -> bool {
        self.lm_head_striped
    }

    pub fn ensure_dsp_active(&self) -> Result<(), String> {
        self.dsp_lease.ensure_active_watched(&self.rpc, self.dsp_handle)
    }

    pub fn yield_dsp(&self) {
        self.dsp_lease.yield_resources(&self.rpc, self.dsp_handle);
    }

    pub fn force_yield_dsp(&self) {
        self.dsp_lease.force_yield_resources(&self.rpc, self.dsp_handle);
    }

    pub fn is_dsp_dropped(&self) -> bool {
        self.dsp_lease.is_dropped()
    }

    pub(super) fn invoke_dsp_mat(
        &self,
        dsp_va: u64,
        is_q3: bool,
        striped: bool,
        hi_off: u32,
        sc_off: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<u64, String> {
        let mut dummy_mat = 0u32;
        let mut stats = [0u64; 4];
        let stripe_flag = if striped { crate::AEGON_GEMV_FLAG_STRIPE } else { 0u32 };
        if is_q3 {
            let params = [
                rows as u32,
                cols as u32,
                hi_off,
                sc_off,
                batch as u32,
                1u32,
                dsp_va as u32,
                u32::MAX,
                0u32,
                stripe_flag,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 19, 3, 2, &mut args)?;
            Ok(stats[1])
        } else if batch == 1 {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                1u32,
                dsp_va as u32,
                u32::MAX,
                0u32,
                stripe_flag,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 3, 3, 2, &mut args)?;
            Ok(stats[1])
        } else {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                batch as u32,
                dsp_va as u32,
                0u32,
                0u32,
                stripe_flag,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 10, 3, 2, &mut args)?;
            Ok(stats[1])
        }
    }

    pub(super) fn invoke_dsp_mat_top2(
        &self,
        dsp_va: u64,
        striped: bool,
        sc_off: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &[f32],
        out_top2: &mut [crate::DspTop2],
    ) -> Result<u64, String> {
        debug_assert!((1..=MAX_VERIFY_BATCH).contains(&batch) && out_top2.len() >= batch);
        let mut dummy_mat = 0u32;
        let mut stats = [0u64; 4];
        let flags = crate::AEGON_GEMV_FLAG_TOP2
            | if striped { crate::AEGON_GEMV_FLAG_STRIPE } else { 0u32 };
        if batch == 1 {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                1u32,
                dsp_va as u32,
                u32::MAX,
                0u32,
                flags,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: out_top2.as_mut_ptr().cast(), n_len: std::mem::size_of::<crate::DspTop2>() } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 3, 3, 2, &mut args)?;
            Ok(stats[1])
        } else {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                batch as u32,
                dsp_va as u32,
                0u32,
                0u32,
                flags,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: out_top2.as_mut_ptr().cast(), n_len: batch * std::mem::size_of::<crate::DspTop2>() } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 10, 3, 2, &mut args)?;
            Ok(stats[1])
        }
    }

    #[inline]
    pub(crate) fn lm_head_dsp_info(&self) -> Option<(u32, u32)> {
        if self.cfg.tie_word_embeddings
            && !self.lm_head_is_q3
            && self.lm_head_dsp_va != 0
            && self.lm_head_dsp_va <= u32::MAX as u64
        {
            Some((self.lm_head_dsp_va as u32, self.lm_head_sc_off))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn lm_head_dsp_info_any(&self) -> Option<(u32, u32, bool)> {
        if !self.lm_head_is_q3
            && self.lm_head_dsp_va != 0
            && self.lm_head_dsp_va <= u32::MAX as u64
        {
            Some((
                self.lm_head_dsp_va as u32,
                self.lm_head_sc_off,
                self.lm_head_striped,
            ))
        } else {
            None
        }
    }
}

impl Drop for Qwen35HexagonModel {
    fn drop(&mut self) {
        if self.meta_dsp_va != 0 {
            self.rpc.unmap_static(self.meta_dsp_va, self.meta_size);
        }
        if !self.meta_ptr.is_null() {
            self.rpc.free_rpcmem(self.meta_ptr);
        }
        if self.lm_head_dsp_va != 0 {
            self.rpc.unmap_static(self.lm_head_dsp_va, self.lm_head_size);
        }
        if !self.lm_head_ptr.is_null() {
            self.rpc.free_rpcmem(self.lm_head_ptr);
        }
        for slab in &self.slabs {
            if slab.dsp_va != 0 {
                self.rpc.unmap_static(slab.dsp_va, slab.size);
            }
            self.rpc.free_rpcmem(slab.ptr);
        }
        if let Some(ref moe) = self.moe {
            for slab in &moe.trunk_slabs {
                if slab.dsp_va != 0 {
                    self.rpc.unmap_static(slab.dsp_va, slab.size);
                }
                self.rpc.free_rpcmem(slab.ptr);
            }
        }
        self.rpc.close(self.dsp_handle);
    }
}

#[inline]
pub fn fill_qwen35_mrope_aux(
    inv_freq: &[f32],
    sections: [usize; 3],
    rope: RopePos,
    aux_128: &mut [f32],
) {
    for (i, &inv_f) in inv_freq.iter().enumerate() {
        let ang = rope[mrope_axis(i, sections)] as f32 * inv_f;
        aux_128[i] = ang.cos();
        aux_128[64 + i] = ang.sin();
    }
}

fn fill_qwen35_sliding_rope_aux(inv_freq: &[f32], rope: RopePos, aux_128: &mut [f32]) {
    let p = rope[0] as f32;
    for (i, &inv_f) in inv_freq.iter().enumerate() {
        let ang = p * inv_f;
        aux_128[i] = ang.cos();
        aux_128[64 + i] = ang.sin();
    }
}

pub(super) fn fill_qwen35_aux_batch(
    model: &Qwen35HexagonModel,
    ropes: &[RopePos],
    aux_buf: &mut [f32],
) -> usize {
    let b = ropes.len();
    let sections = model.cfg.mrope_sections;
    for (t, &rp) in ropes.iter().enumerate() {
        fill_qwen35_mrope_aux(&model.inv_freq, sections, rp, &mut aux_buf[t * 128..(t + 1) * 128]);
    }
    if let Some(ref s_inv) = model.sliding_inv_freq {
        let base = b * 128;
        for (t, &rp) in ropes.iter().enumerate() {
            fill_qwen35_sliding_rope_aux(
                s_inv,
                rp,
                &mut aux_buf[base + t * 128..base + (t + 1) * 128],
            );
        }
        b * 256
    } else {
        b * 128
    }
}

