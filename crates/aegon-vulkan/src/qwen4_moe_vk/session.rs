use super::*;

pub struct Qwen4MoeVulkanSession {
    pub model: Arc<Qwen4MoeVulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pub(super) pool: CpuPool,
    pub(super) state_buf: VkBuf,
    pub(super) kv_bufs: Vec<VkBuf>,
    pub(super) act_buf: VkBuf,
    pub(super) io_buf: VkBuf,
    pub(super) expert_cache: VkExpertCache,
    pub(super) prewarm_wait_pending: bool,
    pub(super) lookahead: bool,
    pub(super) grouped_plan: GroupedPlan,
    pub(super) pred_hidden: Vec<f32>,
    pub(super) pred_eids: Vec<u32>,
    pub(super) pred_probs: Vec<f32>,
    pub(super) pred_scratch: Vec<f32>,
    pub(super) prefill_last_preds: Vec<Vec<(u32, f32)>>,
    pub(super) recording_prefill_preds: bool,
    pub(super) ple_state: Option<PleState>,
    verify_ws: Option<BatchWorkspace>,
    pub(super) verify_snap_bufs: Vec<VkBuf>,
    pub(super) verify_ple_snaps: Vec<PleState>,
    pub(super) verify_ple_snaps_valid: bool,
    pub(super) off_h_streams: u32,
    pub(super) off_hc_norm: u32,
    pub(super) off_hc_down_inj: u32,
    pub(super) off_hc_down_act: u32,
    pub(super) off_hc_inj: u32,
    pub(super) off_hc_up: u32,
    pub(super) off_mixed: u32,
    pub(super) off_sublayer: u32,
    pub(super) off_qkv_gate: u32,
    pub(super) off_beta_alpha: u32,
    pub(super) off_conv: u32,
    pub(super) off_k: u32,
    pub(super) off_v: u32,
    pub(super) off_attn_out: u32,
    pub(super) off_shexp_act: u32,
    pub(super) off_shexp_up: u32,
    pub(super) off_moe_acc: u32,
    pub(super) off_exp_gate: u32,
    pub(super) off_exp_up: u32,
    pub(super) off_exp_gu: u32,
    pub(super) off_exp_act: u32,
    pub(super) off_exp_down: u32,
    pub(super) off_exp_w: u32,
    pub(super) off_rot: u32,
    pub(super) off_shexp_in_rot: u32,
    pub(super) off_exp_in_rot: u32,
    pub(super) io_router_f32: u32,
    pub(super) io_shdot_f32: u32,
    pub(super) io_exp_w_f32: u32,
    pub(super) io_hidden_f32: u32,
    pub(super) io_logits_f32: u32,
    pub(super) cal_dump: Option<Box<CalDumpWriter>>,
    pub(super) profile: bool,
    pub(super) prof_tokens: u64,
    pub(super) prof_gpu_us: u64,
    pub(super) prof_miss_us: u64,
    pub(super) prof_ple_us: u64,
    pub(super) vk_prof_totals: std::collections::BTreeMap<&'static str, f64>,
    pub(super) vk_prof_pre_toks: u64,
    pub(super) vk_prof_dec_toks: u64,
    pub(super) vk_prof_pre_groups: [u64; 4],
    pub(super) vk_prof_pre_m2_groups: [u64; 4],
    pub(super) vk_prof_pre_assigns: [u64; 4],
    pub(super) vk_prof_pre_m2_assigns: [u64; 4],
    pub(super) vk_prof_dec_assigns: [u64; 4],
    pub(super) total_routed_assignments: u64,
    pub(super) total_unique_expert_reads: u64,
    pub(super) h_streams_host: Vec<f32>,
    pub(super) emb_tmp: Vec<f32>,
    pub(super) ple_emb: Vec<f32>,
    pub(super) ple_key: Vec<f32>,
    pub(super) ple_key_n: Vec<f32>,
    pub(super) ple_query_n: Vec<f32>,
    pub(super) ple_val: Vec<f32>,
    pub(super) ple_gv: Vec<f32>,
    pub(super) ple_gv_n: Vec<f32>,
    pub(super) act_q: Vec<i8>,
    pub(super) act_sc: Vec<f32>,
    pub(super) act_sum: Vec<i32>,
    pub logits: Vec<f32>,
    pub(super) logits_valid: bool,
    pub(super) logits_hash_enabled: bool,
    pub(super) logits_hash: u64,
    pub(super) logits_hash_steps: u64,
    pub(super) verify_hashes_after: [u64; MAX_VERIFY_BATCH],
    pub(super) verify_hashes_len: usize,
    pub(super) aux_layers: Vec<usize>,
    pub(super) aux_layer_slot: Vec<Option<u32>>,
    pub(super) p_aux_tap: Option<VkPipelineObj>,
    pub(super) aux_verify_dev: Option<VkBuf>,
    pub(super) aux_verify_host_buf: Option<VkBuf>,
    pub(super) aux_verify_host: Vec<f32>,
    pub(super) aux_host_readback: bool,
    pub(super) aux_verify_rows: usize,
}

unsafe impl Send for Qwen4MoeVulkanSession {}

impl Qwen4MoeVulkanSession {
    pub fn new(model: Arc<Qwen4MoeVulkanModel>, max_ctx: usize, num_threads: usize) -> Result<Self, String> {
        Self::new_with_speculative(model, max_ctx, num_threads, true)
    }

    pub fn new_with_speculative(
        model: Arc<Qwen4MoeVulkanModel>,
        max_ctx: usize,
        num_threads: usize,
        speculative: bool,
    ) -> Result<Self, String> {
        Self::new_with_lookahead_and_speculative(
            model,
            max_ctx,
            num_threads,
            lookahead_env_enabled(),
            speculative,
        )
    }

    #[cfg(test)]
    pub(super) fn new_with_lookahead(
        model: Arc<Qwen4MoeVulkanModel>,
        max_ctx: usize,
        num_threads: usize,
        lookahead: bool,
    ) -> Result<Self, String> {
        Self::new_with_lookahead_and_speculative(model, max_ctx, num_threads, lookahead, true)
    }

    fn new_with_lookahead_and_speculative(
        model: Arc<Qwen4MoeVulkanModel>,
        max_ctx: usize,
        num_threads: usize,
        lookahead: bool,
        speculative_wanted: bool,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;
        let moe_inter = cfg.moe_intermediate_size;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let state_bytes = model.state_total_f32 * 4;
        let kv_layer_bytes = 2 * (model.max_ctx * (kv_dim / 4) + model.max_ctx * (kv_dim / 64)) * 4;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let SingleActOffsets {
            off_h_streams,
            off_hc_norm,
            off_hc_down_inj,
            off_hc_down_act,
            off_exp_w,
            off_hc_inj,
            off_hc_up,
            off_mixed,
            off_sublayer,
            off_qkv_gate,
            off_beta_alpha,
            off_conv,
            off_k,
            off_v,
            off_attn_out,
            off_shexp_act,
            off_shexp_up,
            off_moe_acc,
            off_exp_gate,
            off_exp_up,
            off_exp_gu,
            off_exp_act,
            off_exp_down,
            off_rot,
            off_shexp_in_rot,
            off_exp_in_rot,
            total_f32: cur,
        } = compute_single_act_offsets(
            hs,
            hc_hs,
            lr,
            cfg.hc_count,
            qkv_dim,
            inner,
            q_dim,
            kv_dim,
            sh_inter,
            moe_inter,
            cfg.ssm_num_v_heads,
            cfg.num_experts_per_tok,
        );
        let top_k = cfg.num_experts_per_tok;

        let act_bytes = cur as usize * 4;
        let io_router_f32 = align16(hc_hs as u32);
        let io_shdot_f32 = align16(io_router_f32 + cfg.num_experts as u32);
        let io_exp_w_f32 = align16(io_shdot_f32 + 16);
        let io_hidden_f32 = align16(io_exp_w_f32 + 16);
        let io_logits_f32 = align16(io_hidden_f32 + hs as u32);
        let io_bytes = (io_logits_f32 as usize + cfg.vocab_size) * 4;

        let model_trunk_pinned = model.pinned_trunk_bytes();
        let trunk_pinned = model_trunk_pinned
            .saturating_add(act_bytes as u64)
            .saturating_add(io_bytes as u64);
        let verify_snap_reserve = if speculative_wanted && model.state_total_f32 > 0 {
            ((DEFAULT_VERIFY_BATCH - 1) as u64).saturating_mul(state_bytes.max(256) as u64)
        } else {
            0
        };
        let kv_pinned = (state_bytes.max(256) as u64)
            .saturating_add(
                (model.num_full_attn as u64).saturating_mul(kv_layer_bytes.max(256) as u64),
            )
            .saturating_add(verify_snap_reserve);
        let eff_mem = effective_mem_at_load(
            model.mem_at_load,
            read_system_memory(),
            model_trunk_pinned,
        );

        let cache_layout = VkExpertCache::compute_layout_and_plan(
            model.vk.is_uma,
            model.max_expert_bytes,
            lookahead,
            trunk_pinned,
            kv_pinned,
            0,
            eff_mem,
        )?;

        let state_buf = model.vk.alloc_buffer(state_bytes.max(256), true)?;
        unsafe { ptr::write_bytes(state_buf.mapped, 0, state_bytes) };

        let mut kv_bufs = Vec::with_capacity(model.num_full_attn);
        for _ in 0..model.num_full_attn {
            match model.vk.alloc_buffer(kv_layer_bytes.max(256), false) {
                Ok(kb) => kv_bufs.push(kb),
                Err(e) => {
                    for b in kv_bufs.drain(..) {
                        model.vk.free_buffer(b);
                    }
                    model.vk.free_buffer(state_buf);
                    return Err(e);
                }
            }
        }

        let expert_cache = match VkExpertCache::new_with_plan(
            Arc::clone(&model.vk),
            &model.weights,
            &model.expert_names,
            hs,
            moe_inter,
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            lookahead,
            cache_layout,
        ) {
            Ok(c) => c,
            Err(e) => {
                for b in kv_bufs.drain(..) {
                    model.vk.free_buffer(b);
                }
                model.vk.free_buffer(state_buf);
                return Err(e);
            }
        };

        let act_buf = match model.vk.alloc_buffer(act_bytes, false) {
            Ok(b) => b,
            Err(e) => {
                drop(expert_cache);
                for b in kv_bufs.drain(..) {
                    model.vk.free_buffer(b);
                }
                model.vk.free_buffer(state_buf);
                return Err(e);
            }
        };
        let io_buf = match model.vk.alloc_buffer(io_bytes, true) {
            Ok(b) => b,
            Err(e) => {
                model.vk.free_buffer(act_buf);
                drop(expert_cache);
                for b in kv_bufs.drain(..) {
                    model.vk.free_buffer(b);
                }
                model.vk.free_buffer(state_buf);
                return Err(e);
            }
        };
        let profile = std::env::var("AEGON_PROFILE").map(|v| v == "1").unwrap_or(false)
            || moe_prof::on();
        let logits_hash_enabled = logits_hash_env_enabled();
        let cal_dump = match std::env::var("AEGON_CAL_DUMP") {
            Ok(dir) if !dir.trim().is_empty() => Some(Box::new(CalDumpWriter::create(
                Path::new(dir.trim()),
                cfg.num_hidden_layers,
                hs,
                top_k,
                cfg.num_experts,
            )?)),
            _ => None,
        };

        let ple_state = if !cfg.ple_layers.is_empty() {
            let dilation = cfg.ple_ngram_size;
            let state_len = (cfg.ple_conv_kernel - 1) * dilation;
            Some(PleState {
                prev_tokens: [cfg.ple_eos_token_id; 2],
                conv_hist: vec![0.0f32; state_len * hc_hs],
                ring_pos: 0,
                state_len,
                dilation,
            })
        } else {
            None
        };

        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(4)
        } else {
            num_threads
        };

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            pool: CpuPool::new(n_thr),
            state_buf,
            kv_bufs,
            act_buf,
            io_buf,
            expert_cache,
            prewarm_wait_pending: prewarm_wait_from_env(),
            lookahead,
            grouped_plan: GroupedPlan::with_capacity(cfg.num_experts, 64 * top_k),
            pred_hidden: vec![0.0f32; hs],
            pred_eids: vec![0u32; top_k],
            pred_probs: vec![0.0f32; top_k],
            pred_scratch: Vec::with_capacity(hs),
            prefill_last_preds: vec![Vec::new(); cfg.num_hidden_layers],
            recording_prefill_preds: false,
            ple_state,
            verify_ws: None,
            verify_snap_bufs: Vec::new(),
            verify_ple_snaps: Vec::new(),
            verify_ple_snaps_valid: false,
            off_h_streams,
            off_hc_norm,
            off_hc_down_inj,
            off_hc_down_act,
            off_hc_inj,
            off_hc_up,
            off_mixed,
            off_sublayer,
            off_qkv_gate,
            off_beta_alpha,
            off_conv,
            off_k,
            off_v,
            off_attn_out,
            off_shexp_act,
            off_shexp_up,
            off_moe_acc,
            off_exp_gate,
            off_exp_up,
            off_exp_gu,
            off_exp_act,
            off_exp_down,
            off_exp_w,
            off_rot,
            off_shexp_in_rot,
            off_exp_in_rot,
            io_router_f32,
            io_shdot_f32,
            io_exp_w_f32,
            io_hidden_f32,
            io_logits_f32,
            cal_dump,
            profile,
            prof_tokens: 0,
            prof_gpu_us: 0,
            prof_miss_us: 0,
            prof_ple_us: 0,
            vk_prof_totals: std::collections::BTreeMap::new(),
            vk_prof_pre_toks: 0,
            vk_prof_dec_toks: 0,
            vk_prof_pre_groups: [0; 4],
            vk_prof_pre_m2_groups: [0; 4],
            vk_prof_pre_assigns: [0; 4],
            vk_prof_pre_m2_assigns: [0; 4],
            vk_prof_dec_assigns: [0; 4],
            total_routed_assignments: 0,
            total_unique_expert_reads: 0,
            h_streams_host: vec![0.0f32; hc_hs],
            emb_tmp: vec![0.0f32; hs],
            ple_emb: vec![0.0f32; cfg.ple_embed_dim()],
            ple_key: vec![0.0f32; hc_hs],
            ple_key_n: vec![0.0f32; hc_hs],
            ple_query_n: vec![0.0f32; hc_hs],
            ple_val: vec![0.0f32; hs],
            ple_gv: vec![0.0f32; hc_hs],
            ple_gv_n: vec![0.0f32; hc_hs],
            act_q: vec![0i8; hc_hs],
            act_sc: vec![0.0f32; hc_hs / 32],
            act_sum: vec![0i32; hc_hs / 32],
            logits: vec![0.0f32; cfg.vocab_size],
            logits_valid: false,
            logits_hash_enabled,
            logits_hash: LOGITS_HASH_INIT,
            logits_hash_steps: 0,
            verify_hashes_after: [0u64; MAX_VERIFY_BATCH],
            verify_hashes_len: 0,
            aux_layers: Vec::new(),
            aux_layer_slot: Vec::new(),
            p_aux_tap: None,
            aux_verify_dev: None,
            aux_verify_host_buf: None,
            aux_verify_host: Vec::new(),
            aux_host_readback: true,
            aux_verify_rows: 0,
            model,
        })
    }

    pub fn reset(&mut self) {
        let _prewarm_guard = self.expert_cache.enter_foreground();
        self.expert_cache.cancel_all_prefetches();
        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        self.recording_prefill_preds = false;
        self.pos = 0;
        self.verify_ple_snaps_valid = false;
        self.logits_valid = false;
        self.logits_hash = LOGITS_HASH_INIT;
        self.logits_hash_steps = 0;
        self.verify_hashes_len = 0;
        self.aux_verify_rows = 0;
        unsafe { ptr::write_bytes(self.state_buf.mapped, 0, self.model.state_total_f32 * 4) };
        if let Some(ple) = &mut self.ple_state {
            ple.prev_tokens = [self.model.cfg.ple_eos_token_id; 2];
            ple.conv_hist.fill(0.0);
            ple.ring_pos = 0;
        }
    }

    pub fn enable_cal_dump(&mut self, dir: &Path) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let writer = CalDumpWriter::create(
            dir,
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.num_experts_per_tok,
            cfg.num_experts,
        )?;
        if let Some(ws) = self.verify_ws.take() {
            ws.free(&self.model.vk);
        }
        self.cal_dump = Some(Box::new(writer));
        Ok(())
    }

    pub fn flush_cal_dump(&mut self) -> Result<u64, String> {
        if let Some(cal) = &mut self.cal_dump {
            cal.flush()?;
            let counts = cal.tokens_per_layer();
            let first = counts.first().copied().unwrap_or(0);
            for (l, &c) in counts.iter().enumerate() {
                if c != first {
                    return Err(format!(
                        "AEGON_CAL_DUMP: layer {l} captured {c} tokens != layer 0 ({first})"
                    ));
                }
            }
            Ok(first)
        } else {
            Ok(0)
        }
    }

    #[inline]
    pub fn cache_stats(&self) -> CacheStats {
        self.expert_cache.stats()
    }

    #[inline]
    pub fn prewarm_stats(&self) -> PrewarmStats {
        self.expert_cache.prewarm_stats()
    }

    pub fn wait_prewarm_done(&mut self) -> PrewarmStats {
        self.prewarm_wait_pending = false;
        self.expert_cache.wait_prewarm_done()
    }

    #[inline]
    pub fn prewarm_wait_pending(&self) -> bool {
        self.prewarm_wait_pending
    }

    pub fn wait_prewarm_if_pending(&mut self) {
        if self.prewarm_wait_pending {
            let _ = self.wait_prewarm_done();
        }
    }

    #[inline]
    pub fn expert_cache_stats(&self) -> (u64, u64, u64, u64) {
        let st = self.expert_cache.stats();
        (
            st.hits,
            st.misses,
            self.total_routed_assignments,
            self.total_unique_expert_reads,
        )
    }

    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        (1..=MAX_VERIFY_BATCH).contains(&batch_len)
            && self.pos + batch_len <= self.max_ctx
            && self.model.cfg.ple_layers.len() <= 1
    }

    #[inline]
    pub fn pinned_bytes(&self) -> u64 {
        let kv: u64 = self.kv_bufs.iter().map(|b| b.size as u64).sum();
        let snaps: u64 = self.verify_snap_bufs.iter().map(|b| b.size as u64).sum();
        let ws_bytes: u64 = self.verify_ws.as_ref().map_or(0, |w| {
            (w.act_buf.size as u64)
                .saturating_add(w.q_buf.size as u64)
                .saturating_add(w.m_buf.size as u64)
                .saturating_add(w.meta_buf.size as u64)
                .saturating_add(w.io_buf.size as u64)
        });
        self.model
            .pinned_trunk_bytes()
            .saturating_add(self.state_buf.size as u64)
            .saturating_add(kv)
            .saturating_add(self.act_buf.size as u64)
            .saturating_add(self.io_buf.size as u64)
            .saturating_add(self.expert_cache.total_bytes())
            .saturating_add(snaps)
            .saturating_add(ws_bytes)
    }

    fn recheck_turn_headroom(&self) {
        let pinned = self.pinned_bytes();
        let _ = self.expert_cache.check_t2_pressure_now(pinned);
        if let HeadroomStatus::Low {
            mem_available,
            pinned_bytes,
            margin_bytes,
            deficit_bytes,
            ..
        } = recheck_pinned_headroom(pinned, aegon_core::mem_guard::mem_margin_bytes())
        {
            const GIB_F: f64 = (1024 * 1024 * 1024) as f64;
            eprintln!(
                "[aegon:vk-moe] WARNING: low between-turn memory headroom (MemAvailable={:.2} GiB < {:.2} GiB margin, pinned={:.2} GiB, deficit={:.2} GiB)",
                mem_available as f64 / GIB_F,
                margin_bytes as f64 / GIB_F,
                pinned_bytes as f64 / GIB_F,
                deficit_bytes as f64 / GIB_F,
            );
        }
    }

    #[inline]
    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    #[inline]
    pub fn aux_hidden_layers(&self) -> &[usize] {
        &self.aux_layers
    }

    pub fn set_aux_host_readback(&mut self, enable: bool) {
        self.aux_host_readback = enable;
        if !enable {
            if let Some(b) = self.aux_verify_host_buf.take() {
                self.model.vk.free_buffer(b);
            }
            self.aux_verify_host.clear();
        }
    }

    pub(super) fn ensure_aux_verify_host_buf(&mut self) -> Result<(), String> {
        if self.aux_layers.is_empty() || !self.aux_host_readback {
            return Ok(());
        }
        let need_bytes = MAX_VERIFY_BATCH * self.aux_layers.len() * self.model.cfg.hidden_size * 4;
        if self
            .aux_verify_host_buf
            .as_ref()
            .is_none_or(|b| b.size < need_bytes)
        {
            if let Some(old) = self.aux_verify_host_buf.take() {
                self.model.vk.free_buffer(old);
            }
            self.aux_verify_host_buf = Some(self.model.vk.alloc_buffer(need_bytes, true)?);
        }
        Ok(())
    }

    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let vk = &self.model.vk;
        let cfg = &self.model.cfg;
        if layers.is_empty() {
            self.aux_layers.clear();
            self.aux_layer_slot.clear();
            self.aux_verify_rows = 0;
            self.aux_verify_host.clear();
            if let Some(b) = self.aux_verify_dev.take() {
                vk.free_buffer(b);
            }
            if let Some(b) = self.aux_verify_host_buf.take() {
                vk.free_buffer(b);
            }
            if let Some(p) = self.p_aux_tap.take() {
                vk.destroy_compute_pipeline(p);
            }
            return Ok(());
        }
        let mut slots = vec![None; cfg.num_hidden_layers + 1];
        for (slot, &l) in layers.iter().enumerate() {
            if l > cfg.num_hidden_layers {
                return Err(format!(
                    "aux hidden layer {l} out of range (num_hidden_layers={})",
                    cfg.num_hidden_layers
                ));
            }
            if slots[l].is_some() {
                return Err(format!("duplicate aux hidden layer index {l}"));
            }
            slots[l] = Some(slot as u32);
        }
        let need_bytes = MAX_VERIFY_BATCH * layers.len() * cfg.hidden_size * 4;
        if self.p_aux_tap.is_none() {
            self.p_aux_tap = Some(vk.create_compute_pipeline(
                SPV_AUX_TAP,
                2,
                std::mem::size_of::<AuxTapPush>() as u32,
            )?);
        }
        if self
            .aux_verify_dev
            .as_ref()
            .is_none_or(|b| b.size < need_bytes)
        {
            if let Some(old) = self.aux_verify_dev.take() {
                vk.free_buffer(old);
            }
            self.aux_verify_dev = Some(vk.alloc_buffer(need_bytes, false)?);
        }
        if self
            .aux_verify_host_buf
            .as_ref()
            .is_some_and(|b| b.size < need_bytes)
            && let Some(old) = self.aux_verify_host_buf.take()
        {
            vk.free_buffer(old);
        }
        self.aux_layers = layers.to_vec();
        self.aux_layer_slot = slots;
        self.aux_verify_rows = 0;
        Ok(())
    }

    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        let stride = self.aux_layers.len() * self.model.cfg.hidden_size;
        if self.aux_layers.is_empty()
            || row >= self.aux_verify_rows
            || self.aux_verify_host.len() < (row + 1) * stride
        {
            return &[];
        }
        &self.aux_verify_host[row * stride..(row + 1) * stride]
    }

    pub fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        if self.aux_layers.is_empty() || self.aux_verify_rows == 0 {
            return None;
        }
        let dev = self.aux_verify_dev.as_ref()?;
        Some(AuxHiddenDeviceView {
            handle: dev.buffer,
            byte_offset: 0,
            row_stride_bytes: self.aux_layers.len() * self.model.cfg.hidden_size * 4,
            rows: self.aux_verify_rows,
            dtype: AuxHiddenDtype::F32,
        })
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_tokens_with_aux(tokens, None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        mut aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err("context length exceeded".into());
        }
        if aux_sink.is_some() && self.aux_layers.is_empty() {
            return Err("prefill_tokens_with_aux called without set_aux_hidden_layers".into());
        }
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self.expert_cache.enter_foreground();
        self.recheck_turn_headroom();
        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        let initial_pos = self.pos;
        let n_aux = self.aux_layers.len();
        let hs = self.model.cfg.hidden_size;
        let sink_prefers_dev = aux_sink
            .as_ref()
            .is_some_and(|s| s.prefers_device_buffer());
        let batch_cap = std::env::var("AEGON_VK_MOE_PREFILL_B")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(1, 64))
            .unwrap_or(32);

        if batch_cap == 1 || tokens.len() == 1 {
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = i + 1 == tokens.len();
                let tok_pos = self.pos;
                self.recording_prefill_preds = is_last;
                let r = self.forward_token(tok, is_last);
                self.recording_prefill_preds = false;
                if let Err(e) = r {
                    if let Some(sink) = aux_sink.as_deref_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
                if let Some(sink) = aux_sink.as_deref_mut() {
                    let emit_res = if sink_prefers_dev {
                        let dev = self.aux_verify_dev.as_ref().unwrap();
                        sink.on_aux_chunk(
                            tok_pos,
                            1,
                            AuxHiddenChunk::DeviceBuffer {
                                handle: dev.buffer,
                                byte_offset: 0,
                                dtype: AuxHiddenDtype::F32,
                            },
                        )
                    } else {
                        let aux_slice = self.verify_aux_hidden(0);
                        sink.on_aux_chunk(tok_pos, 1, AuxHiddenChunk::HostF32(aux_slice))
                    };
                    if let Err(e) = emit_res {
                        sink.rollback(initial_pos);
                        return Err(e);
                    }
                }
            }
            let model = Arc::clone(&self.model);
            self.expert_cache.submit_warmup_prefetches(
                &model.weights,
                &model.expert_names,
                &self.prefill_last_preds,
            );
            return Ok(());
        }

        let model = Arc::clone(&self.model);
        let bmax = tokens.len().min(batch_cap);
        let ws = BatchWorkspace::new(&model, bmax, false, self.cal_dump.is_some())?;
        let batch_aux_dev = if aux_sink.is_some() {
            Some(model.vk.alloc_buffer(bmax * n_aux * hs * 4, false)?)
        } else {
            None
        };
        let batch_aux_host = if aux_sink.is_some() && !sink_prefers_dev {
            Some(model.vk.alloc_buffer(bmax * n_aux * hs * 4, true)?)
        } else {
            None
        };
        let res = (|| -> Result<(), String> {
            let mut offset = 0usize;
            while offset < tokens.len() {
                let b = (tokens.len() - offset).min(bmax);
                let is_final = offset + b == tokens.len();
                let pos0 = self.pos;
                if b == 1 {
                    self.recording_prefill_preds = is_final;
                    let r = self.forward_token(tokens[offset], is_final);
                    self.recording_prefill_preds = false;
                    r?;
                    if let Some(sink) = aux_sink.as_deref_mut() {
                        if sink_prefers_dev {
                            let dev = self.aux_verify_dev.as_ref().unwrap();
                            sink.on_aux_chunk(
                                pos0,
                                1,
                                AuxHiddenChunk::DeviceBuffer {
                                    handle: dev.buffer,
                                    byte_offset: 0,
                                    dtype: AuxHiddenDtype::F32,
                                },
                            )?;
                        } else {
                            let aux_slice = self.verify_aux_hidden(0);
                            sink.on_aux_chunk(pos0, 1, AuxHiddenChunk::HostF32(aux_slice))?;
                        }
                    }
                } else {
                    self.run_batch_chunk(
                        &ws,
                        &tokens[offset..offset + b],
                        if is_final {
                            LogitsMode::LastOnly
                        } else {
                            LogitsMode::None
                        },
                        false,
                        None,
                        batch_aux_dev.as_ref(),
                        batch_aux_host.as_ref(),
                    )?;
                    self.aux_verify_rows = 0;
                    if let Some(sink) = aux_sink.as_deref_mut() {
                        if sink_prefers_dev {
                            let dev = batch_aux_dev.as_ref().unwrap();
                            sink.on_aux_chunk(
                                pos0,
                                b,
                                AuxHiddenChunk::DeviceBuffer {
                                    handle: dev.buffer,
                                    byte_offset: 0,
                                    dtype: AuxHiddenDtype::F32,
                                },
                            )?;
                        } else {
                            let host = batch_aux_host.as_ref().unwrap();
                            // SAFETY: `host` is host-visible and holds `b * n_aux * hs` f32s copied by GPU.
                            let slice = unsafe {
                                std::slice::from_raw_parts(host.mapped as *const f32, b * n_aux * hs)
                            };
                            sink.on_aux_chunk(pos0, b, AuxHiddenChunk::HostF32(slice))?;
                        }
                    }
                }
                offset += b;
            }
            Ok(())
        })();
        if let Some(b) = batch_aux_host {
            model.vk.free_buffer(b);
        }
        if let Some(b) = batch_aux_dev {
            model.vk.free_buffer(b);
        }
        ws.free(&model.vk);
        if res.is_err()
            && let Some(sink) = aux_sink
        {
            sink.rollback(initial_pos);
        }
        if res.is_ok() {
            self.expert_cache.submit_warmup_prefetches(
                &model.weights,
                &model.expert_names,
                &self.prefill_last_preds,
            );
        }
        res
    }

    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        logits_out: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > MAX_VERIFY_BATCH {
            return Err(format!(
                "forward_verify_batch expects 1..={MAX_VERIFY_BATCH} tokens"
            ));
        }
        if self.pos + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self.expert_cache.enter_foreground();
        if b == 1 {
            self.forward_token(tokens[0], true)?;
            logits_out.resize_with(1, || vec![0.0f32; self.model.cfg.vocab_size]);
            logits_out[0].resize(self.model.cfg.vocab_size, 0.0);
            logits_out[0].copy_from_slice(&self.logits);
            self.verify_ple_snaps_valid = false;
            return Ok(());
        }

        let target_bmax = if b <= DEFAULT_VERIFY_BATCH {
            DEFAULT_VERIFY_BATCH
        } else {
            MAX_VERIFY_BATCH
        };
        let model = Arc::clone(&self.model);
        let need_new_ws = self.verify_ws.as_ref().is_none_or(|w| w.bmax < b);
        if need_new_ws {
            if let Some(old_ws) = self.verify_ws.take() {
                old_ws.free(&model.vk);
            }
            self.verify_ws = Some(BatchWorkspace::new(
                &model,
                target_bmax,
                true,
                self.cal_dump.is_some(),
            )?);
        }
        let need_snaps = target_bmax - 1;
        if self.verify_snap_bufs.len() < need_snaps && model.state_total_f32 > 0 {
            let state_bytes = (model.state_total_f32 * 4).max(256);
            while self.verify_snap_bufs.len() < need_snaps {
                self.verify_snap_bufs
                    .push(model.vk.alloc_buffer(state_bytes, true)?);
            }
        }

        self.ensure_aux_verify_host_buf()?;
        let ws = self.verify_ws.take().unwrap();
        let aux_dev = self.aux_verify_dev.take();
        let aux_host = if self.aux_host_readback {
            self.aux_verify_host_buf.take()
        } else {
            None
        };
        let res = self.run_batch_chunk(
            &ws,
            tokens,
            LogitsMode::All,
            true,
            Some(logits_out),
            aux_dev.as_ref(),
            aux_host.as_ref(),
        );
        self.verify_ws = Some(ws);
        self.aux_verify_dev = aux_dev;
        if let Some(hbuf) = aux_host {
            if res.is_ok() && !self.aux_layers.is_empty() {
                let total = b * self.aux_layers.len() * self.model.cfg.hidden_size;
                self.aux_verify_host.resize(total, 0.0);
                // SAFETY: `hbuf` is host-visible and holds `total` f32s copied by GPU.
                unsafe {
                    ptr::copy_nonoverlapping(
                        hbuf.mapped as *const f32,
                        self.aux_verify_host.as_mut_ptr(),
                        total,
                    );
                }
            }
            self.aux_verify_host_buf = Some(hbuf);
        }
        if res.is_ok() {
            self.aux_verify_rows = if self.aux_layers.is_empty() { 0 } else { b };
        }
        res
    }

    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        if keep_tokens == 0 || keep_tokens > batch_len {
            return Err(format!(
                "commit_verify invalid keep_tokens={keep_tokens} for batch_len={batch_len}"
            ));
        }
        if self.logits_hash_enabled
            && self.verify_hashes_len == batch_len
            && keep_tokens <= MAX_VERIFY_BATCH
        {
            self.logits_hash = self.verify_hashes_after[keep_tokens - 1];
            self.logits_hash_steps += keep_tokens as u64;
            self.verify_hashes_len = 0;
        }
        if keep_tokens == batch_len {
            return Ok(());
        }
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;

        let snap_idx = keep_tokens - 1;
        if snap_idx < self.verify_snap_bufs.len() && self.model.state_total_f32 > 0 {
            let state_bytes = self.model.state_total_f32 * 4;
            unsafe {
                ptr::copy_nonoverlapping(
                    self.verify_snap_bufs[snap_idx].mapped,
                    self.state_buf.mapped,
                    state_bytes,
                );
            }
        }
        if self.verify_ple_snaps_valid && snap_idx < self.verify_ple_snaps.len() {
            self.ple_state = Some(self.verify_ple_snaps[snap_idx].clone());
        }
        Ok(())
    }
}

impl Drop for Qwen4MoeVulkanSession {
    fn drop(&mut self) {
        self.expert_cache.stop_prewarmer();
        let st = self.expert_cache.stats();
        let les = self.expert_cache.les_stats;
        let t1_prot = self.expert_cache.cache.pred_protected_count();
        let t2_prot = self
            .expert_cache
            .ram_tier
            .as_ref()
            .map(|t| t.pred_protected_count())
            .unwrap_or(0);
        self.expert_cache.cancel_all_prefetches();
        if self.profile && self.prof_tokens > 0 {
            let n = self.prof_tokens as f64;
            eprintln!(
                "[Qwen4-VK Profile] tokens={} slots={} ({} MiB) | avg/tok: gpu={:.1}ms miss_io={:.1}ms ple={:.1}ms | cache hit={:.1}% ({}/{}) evict={} promo={} | lookahead={} pf_issued={} pf_hits={} pf_wasted={} pf_hit_rate={:.1}%",
                self.prof_tokens,
                self.expert_cache.slot_locs.len(),
                self.expert_cache.slabs.iter().map(|s| s.size).sum::<usize>() / (1024 * 1024),
                (self.prof_gpu_us as f64 / 1000.0) / n,
                (self.prof_miss_us as f64 / 1000.0) / n,
                (self.prof_ple_us as f64 / 1000.0) / n,
                100.0 * st.hit_rate(),
                st.hits,
                st.hits + st.misses,
                st.evictions,
                st.promotions,
                if self.lookahead { "on" } else { "off" },
                st.prefetch_issued,
                st.prefetch_hits,
                st.prefetch_wasted,
                100.0 * st.prefetch_hit_rate(),
            );
            if let Some((path_label, dio)) = self.expert_cache.direct_io_stats() {
                eprintln!(
                    "[aegon-dio vk] path={} direct_reads={} bounce_reads={} buffered_reads={} bytes={} ({:.1} MiB)",
                    path_label,
                    dio.direct_reads,
                    dio.bounce_reads,
                    dio.buffered_reads,
                    dio.bytes_read,
                    dio.bytes_read as f64 / (1024.0 * 1024.0),
                );
            } else {
                eprintln!("[aegon-dio vk] path=legacy_mmap direct_reads=0 bounce_reads=0 buffered_reads=0 bytes=0");
            }
            if let Some(t2) = self.expert_cache.ram_tier_stats() {
                let t2_classes = self
                    .expert_cache
                    .ram_tier
                    .as_ref()
                    .map(|t| t.num_classes())
                    .unwrap_or(0);
                eprintln!(
                    "[aegon-t2 vk] backend={} classes={} hits={} misses={} ({:.1}%) demotions={} evictions={} resident={:.1} MiB (peak={:.1} MiB) chunks={} freed_pressure={} freed_trim={} eff_max={:.1} MiB cap_grows={} cap_shrinks={}",
                    if t2.is_page_cache { "pagecache" } else { "anon" },
                    t2_classes,
                    t2.hits,
                    t2.misses,
                    t2.hit_rate() * 100.0,
                    t2.demotions,
                    t2.evictions,
                    t2.bytes_resident as f64 / (1024.0 * 1024.0),
                    t2.peak_bytes_resident as f64 / (1024.0 * 1024.0),
                    t2.chunks_resident,
                    t2.chunks_freed_pressure,
                    t2.chunks_freed_trim,
                    t2.effective_max_bytes as f64 / (1024.0 * 1024.0),
                    t2.cap_grows,
                    t2.cap_shrinks,
                );
            } else {
                eprintln!("[aegon-t2 vk] disabled");
            }
            let pw = self.expert_cache.prewarm_stats();
            eprintln!(
                "[aegon-prewarm vk] prewarm_experts={} (t1={} t2={} total={}) prewarm_mb={:.1} prewarm_ms={} active_ms={} prewarm_mb_s={:.1} prewarm_status={}",
                pw.experts_prewarmed,
                pw.t1_experts,
                pw.t2_experts,
                pw.experts_total,
                pw.bytes_prewarmed as f64 / (1024.0 * 1024.0),
                pw.elapsed_ms,
                pw.active_ms,
                pw.active_mb_per_s(),
                pw.status.as_str(),
            );
            let gate_cfg = self.expert_cache.gate.cfg;
            eprintln!(
                "[aegon-les vk] gate={} min_p={:.3} max={} | pf/tok: sub={:.2} used={:.2} waste={:.2} cancel={:.2} gated={:.2} res_prot={:.2} (tot sub={} used={} waste={} cancel={} [stale={} dem={}]) | prot_slots: t1={}(peak={}) t2={}(peak={}) | pf_wait={:.3}ms/tok ({}x) | demand_reads={:.2}/tok (tot={}) | warmup_sub={}",
                gate_cfg.enabled as u8,
                gate_cfg.min_expected_prob,
                if gate_cfg.max_per_layer == usize::MAX {
                    "unlim".to_string()
                } else {
                    gate_cfg.max_per_layer.to_string()
                },
                les.submitted as f64 / n,
                st.prefetch_hits as f64 / n,
                st.prefetch_wasted as f64 / n,
                st.prefetch_cancelled as f64 / n,
                les.gated_out as f64 / n,
                les.resident_protected as f64 / n,
                les.submitted,
                st.prefetch_hits,
                st.prefetch_wasted,
                st.prefetch_cancelled,
                les.cancelled_stale,
                les.cancelled_for_demand,
                t1_prot,
                les.peak_t1_protected,
                t2_prot,
                les.peak_t2_protected,
                (les.wait_ns as f64 / 1e6) / n,
                les.wait_events,
                les.demand_flash_reads as f64 / n,
                les.demand_flash_reads,
                les.warmup_submitted,
            );
        }
        if self.logits_hash_enabled && self.logits_hash_steps > 0 {
            eprintln!(
                "[aegon-logits-hash] steps={} hash={:016x}",
                self.logits_hash_steps, self.logits_hash
            );
        }
        if !self.vk_prof_totals.is_empty() {
            eprint!(
                "[Qwen4-VK GPU-TS] pre_toks={} dec_toks={} |",
                self.vk_prof_pre_toks, self.vk_prof_dec_toks
            );
            for (k, v) in &self.vk_prof_totals {
                eprint!(" {k}={v:.1}ms");
            }
            eprintln!();
            eprintln!(
                "[Qwen4-VK Dtype] pre_grp={:?} pre_m2_grp={:?} pre_asgn={:?} pre_m2_asgn={:?} dec_asgn={:?}",
                self.vk_prof_pre_groups,
                self.vk_prof_pre_m2_groups,
                self.vk_prof_pre_assigns,
                self.vk_prof_pre_m2_assigns,
                self.vk_prof_dec_assigns
            );
        }
        let vk = &self.model.vk;
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
        let b1 = std::mem::replace(&mut self.state_buf, z());
        let b2 = std::mem::replace(&mut self.act_buf, z());
        let b3 = std::mem::replace(&mut self.io_buf, z());
        if b1.buffer != 0 { vk.free_buffer(b1); }
        if b2.buffer != 0 { vk.free_buffer(b2); }
        if b3.buffer != 0 { vk.free_buffer(b3); }
        for kb in self.kv_bufs.drain(..) {
            if kb.buffer != 0 { vk.free_buffer(kb); }
        }
        if let Some(ws) = self.verify_ws.take() {
            ws.free(vk);
        }
        for sb in self.verify_snap_bufs.drain(..) {
            if sb.buffer != 0 { vk.free_buffer(sb); }
        }
        if let Some(b) = self.aux_verify_dev.take() {
            vk.free_buffer(b);
        }
        if let Some(b) = self.aux_verify_host_buf.take() {
            vk.free_buffer(b);
        }
        if let Some(p) = self.p_aux_tap.take() {
            vk.destroy_compute_pipeline(p);
        }
    }
}

struct SingleActOffsets {
    off_h_streams: u32,
    off_hc_norm: u32,
    off_hc_down_inj: u32,
    off_hc_down_act: u32,
    off_exp_w: u32,
    off_hc_inj: u32,
    off_hc_up: u32,
    off_mixed: u32,
    off_sublayer: u32,
    off_qkv_gate: u32,
    off_beta_alpha: u32,
    off_conv: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_shexp_act: u32,
    off_shexp_up: u32,
    off_moe_acc: u32,
    off_exp_gate: u32,
    off_exp_up: u32,
    off_exp_gu: u32,
    off_exp_act: u32,
    off_exp_down: u32,
    off_rot: u32,
    off_shexp_in_rot: u32,
    off_exp_in_rot: u32,
    total_f32: u32,
}

fn compute_single_act_offsets(
    hs: usize,
    hc_hs: usize,
    lr: usize,
    hc_count: usize,
    qkv_dim: usize,
    inner: usize,
    q_dim: usize,
    kv_dim: usize,
    sh_inter: usize,
    moe_inter: usize,
    ssm_num_v_heads: usize,
    top_k: usize,
) -> SingleActOffsets {
    let align16 = |x: u32| -> u32 { (x + 15) & !15 };
    let mut cur = 0u32;
    let off_h_streams = cur; cur = align16(cur + hc_hs as u32);
    let off_hc_norm = cur; cur = align16(cur + hc_hs as u32);
    let off_hc_down_inj = cur; cur = align16(cur + (lr + hc_count) as u32);
    let off_hc_down_act = cur; cur = align16(cur + lr as u32);
    let off_exp_w = cur; cur = align16(cur + 16);
    let off_hc_inj = cur; cur = align16(cur + 16);
    assert_eq!(
        off_hc_inj,
        off_exp_w + 16,
        "off_hc_inj must sit at off_exp_w + 16 for vk_hc_ops mode 5"
    );
    let off_hc_up = cur; cur = align16(cur + hc_hs as u32);
    let off_mixed = cur; cur = align16(cur + hs as u32);
    let off_sublayer = cur; cur = align16(cur + hs as u32);
    let off_qkv_gate = cur; cur = align16(cur + (qkv_dim + inner).max(q_dim * 2) as u32);
    let off_beta_alpha = cur; cur = align16(cur + (2 * ssm_num_v_heads) as u32);
    let off_conv = cur; cur = align16(cur + qkv_dim.max(q_dim * 2) as u32);
    let off_k = cur; cur = align16(cur + kv_dim as u32);
    let off_v = cur; cur = align16(cur + kv_dim as u32);
    let off_attn_out = cur; cur = align16(cur + q_dim.max(inner) as u32);
    let off_shexp_act = cur; cur = align16(cur + sh_inter as u32);
    let off_shexp_up = cur; cur = align16(cur + sh_inter as u32);
    let off_moe_acc = cur; cur = align16(cur + hs as u32);
    let off_exp_gate = cur; cur = align16(cur + (top_k * moe_inter) as u32);
    let off_exp_up = cur; cur = align16(cur + (top_k * moe_inter) as u32);
    let off_exp_gu = cur; cur = align16(cur + (2 * top_k * moe_inter) as u32);
    let off_exp_act = cur; cur = align16(cur + (top_k * moe_inter) as u32);
    let off_exp_down = cur; cur = align16(cur + (top_k * hs) as u32);
    let max_rot = hc_hs.max(q_dim).max(inner).max(sh_inter).max(16);
    let off_rot = cur; cur = align16(cur + max_rot as u32);
    let off_shexp_in_rot = cur; cur = align16(cur + hs as u32);
    let off_exp_in_rot = cur; cur = align16(cur + hs as u32);
    SingleActOffsets {
        off_h_streams,
        off_hc_norm,
        off_hc_down_inj,
        off_hc_down_act,
        off_exp_w,
        off_hc_inj,
        off_hc_up,
        off_mixed,
        off_sublayer,
        off_qkv_gate,
        off_beta_alpha,
        off_conv,
        off_k,
        off_v,
        off_attn_out,
        off_shexp_act,
        off_shexp_up,
        off_moe_acc,
        off_exp_gate,
        off_exp_up,
        off_exp_gu,
        off_exp_act,
        off_exp_down,
        off_rot,
        off_shexp_in_rot,
        off_exp_in_rot,
        total_f32: cur,
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn single_act_offsets_place_hc_inj_at_exp_w_plus_16_for_fused_mode5() {
        for &(hs, hc, lr) in &[(2048usize, 4usize, 128usize), (512, 4, 64), (1024, 2, 32)] {
            let off = compute_single_act_offsets(
                hs,
                hc * hs,
                lr,
                hc,
                8192,
                4096,
                4096,
                512,
                512,
                512,
                32,
                8,
            );
            assert_eq!(off.off_hc_inj, off.off_exp_w + 16);
            assert_eq!(off.off_exp_w % 16, 0);
            assert_eq!(off.off_hc_inj % 16, 0);
            assert!(off.off_exp_gu >= off.off_exp_up + (8 * 512));
            assert!(off.off_exp_act >= off.off_exp_gu + (2 * 8 * 512));
            assert!(off.total_f32 > off.off_exp_in_rot);
        }
    }
}
