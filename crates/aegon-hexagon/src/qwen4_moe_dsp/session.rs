use super::*;

pub struct Qwen4MoeHexagonSession {
    pub model: Arc<Qwen4MoeHexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pub(super) pool: Arc<CpuPool>,
    pub(super) state_ptr: *mut u8,
    pub(super) state_size: usize,
    pub(super) state_dsp_va: u64,
    pub(super) snap_ptr: *mut u8,
    pub(super) snap_size: usize,
    pub(super) snap_dsp_va: u64,
    pub(super) snap_max_batch: usize,
    pub(super) speculative_wanted: bool,
    pub(super) verify_buf_cap: usize,
    pub(super) drafter_reserved_va: usize,
    pub(super) expert_cache: HexagonExpertCache,
    pub(super) prewarm_wait_pending: bool,
    pub(super) step_link: Option<StepLink>,
    pub(super) step_link_mem: Option<(*mut u8, u64)>,
    pub(super) lookahead_enabled: bool,
    pub(super) lookahead_routers: Vec<RouterI8>,
    pub(super) prefetch_top: usize,
    pub(super) profile: bool,
    pub(super) prof_tokens: u64,
    pub(super) verify_passes: u64,
    pub(super) verify_tokens_total: u64,
    pub(super) verify_unique_experts_total: u64,
    pub(super) verify_routed_assignments_total: u64,
    pub(super) verify_demand_misses_total: u64,
    pub(super) verify_demand_miss_bytes_total: u64,
    pub(super) verify_dio_bytes_total: u64,
    pub(super) last_verify_stats: Qwen4VerifyStats,
    pub(super) last_replay_us: u64,
    pub(super) logits_hash_enabled: bool,
    pub(super) logits_hash: u64,
    pub(super) logits_hash_steps: u64,
    pub(super) verify_hashes_after: [u64; MAX_VERIFY_BATCH],
    pub(super) verify_hashes_len: usize,
    pub(super) lookahead_hidden: Vec<f32>,
    pub(super) lookahead_mixed_b: Vec<f32>,
    pub(super) lookahead_eids: Vec<(u32, f32)>,
    pub(super) lookahead_scratch: Vec<i16>,
    pub(super) prefill_last_preds: Vec<Vec<(u32, f32)>>,
    pub(super) recording_prefill_preds: bool,
    pub(super) ple_state: Option<PleState>,
    pub(super) ngram_worker: Option<NgramWorker>,
    pub(super) ple_dsp_on: bool,
    pub(super) verify_ple_snaps: PleVerifySnapshots,
    pub(super) verify_h_streams_b: Vec<f32>,
    pub(super) verify_aux_b: Vec<f32>,
    pub(super) verify_mixed_b: Vec<f32>,
    pub(super) verify_logits_batch: Vec<f32>,
    pub(super) verify_top2: [DspTop2; MAX_VERIFY_BATCH],
    pub(super) verify_logits_valid: bool,
    pub(super) hex_argmax: bool,
    pub(super) last_top2: DspTop2,
    pub(super) last_verify_batch: usize,
    pub(super) h_streams: Vec<f32>,
    pub(super) hc_norm_buf: Vec<f32>,
    pub(super) hc_down_act: Vec<f32>,
    pub(super) hc_up_buf: Vec<f32>,
    pub(super) mixed_in: Vec<f32>,
    pub(super) ple_query_n: Vec<f32>,
    pub(super) ple_gv: Vec<f32>,
    pub(super) ple_gv_n: Vec<f32>,
    pub(super) act_q: Vec<i8>,
    pub(super) act_sc: Vec<f32>,
    pub(super) act_sum: Vec<i32>,
    pub(super) aux_buf: [f32; 128],
    pub(super) session_id: u64,
    pub(super) aux_hidden_layers: Vec<usize>,
    pub(super) aux_final_slot: Option<usize>,
    pub(super) aux_tap_cfg: AegonAuxTapCfg,
    pub(super) aux_tap_ptr: *mut u8,
    pub(super) aux_tap_size: usize,
    pub(super) aux_tap_dsp_va: u64,
    pub(super) aux_tap_rows: usize,
    pub(super) aux_tap_host_synced: Cell<bool>,
    pub logits: Vec<f32>,
    pub(super) logits_valid: bool,
}

unsafe impl Send for Qwen4MoeHexagonSession {}

pub(crate) fn open_step_link_raw(rpc: &Arc<FastRpc>, dsp_handle: u64) -> Result<(StepLink, (*mut u8, u64)), String> {
    if std::env::var("AEGON_STEP_LINK").is_ok_and(|v| v == "0") {
        return Err("AEGON_STEP_LINK=0".into());
    }
    let size = size_of::<StepLinkMem>();
    let ptr = rpc.alloc_rpcmem(size)?;
    // SAFETY: freshly allocated, `size` bytes.
    unsafe { std::ptr::write_bytes(ptr, 0, size) };
    let mapped = rpc.to_fd(ptr).and_then(|fd| rpc.map_static(fd, ptr as u64, size));
    let dsp_va = match mapped {
        Ok(va) => va,
        Err(e) => {
            rpc.free_rpcmem(ptr);
            return Err(e);
        }
    };
    let (rpc_c, handle) = (Arc::clone(rpc), dsp_handle);
    let serve = Box::new(move |params: [u32; 3]| {
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: size_of_val(&params) },
        }];
        rpc_c.invoke_untimed(handle, METHOD_STEP_LINK_SERVE, 1, 0, &mut args)
    });
    let link = if dsp_va == 0 || dsp_va > u32::MAX as u64 || !(ptr as usize).is_multiple_of(align_of::<StepLinkMem>()) {
        Err("mailbox address unusable".to_string())
    } else {
        // SAFETY: zeroed, aligned, mapped, and freed only after the link is dropped.
        unsafe { StepLink::new(ptr.cast(), dsp_va as u32, serve) }
    };
    match link {
        Ok(mut link) => {
            if let Err(e) = link.pause() {
                drop(link);
                if dsp_va != 0 {
                    rpc.unmap_static(dsp_va, size);
                }
                rpc.free_rpcmem(ptr);
                return Err(e);
            }
            Ok((link, (ptr, dsp_va)))
        }
        Err(e) => {
            if dsp_va != 0 {
                rpc.unmap_static(dsp_va, size);
            }
            rpc.free_rpcmem(ptr);
            Err(e)
        }
    }
}

fn open_step_link(model: &Qwen4MoeHexagonModel) -> Result<(StepLink, (*mut u8, u64)), String> {
    open_step_link_raw(&model.rpc, model.dsp_handle)
}

impl Qwen4MoeHexagonSession {
    pub fn new(model: Arc<Qwen4MoeHexagonModel>, max_ctx: usize, num_threads: usize) -> Result<Self, String> {
        Self::new_with_speculative(model, max_ctx, num_threads, true)
    }

    pub fn new_with_speculative(
        model: Arc<Qwen4MoeHexagonModel>,
        max_ctx: usize,
        num_threads: usize,
        speculative_wanted: bool,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let state_size = model.state_total_bytes;

        let initial_verify_batch = if speculative_wanted {
            DEFAULT_VERIFY_BATCH
        } else {
            1
        };
        let snap_size_est = if speculative_wanted
            && model.can_batch_method16
            && model.snap_step_stride > 0
        {
            snap_bytes_for_batch(
                model.snap_step_stride,
                model.n_recurrent,
                model.snap_input_row_bytes,
                initial_verify_batch,
            )
        } else {
            0
        };
        let model_trunk_pinned = model.pinned_trunk_bytes();
        let trunk_pinned = model_trunk_pinned.saturating_add(size_of::<StepLinkMem>() as u64);
        let eff_mem = effective_mem_at_load(
            model.mem_at_load,
            read_system_memory(),
            model_trunk_pinned,
        );

        let (allow_snap, slot_stride, budget) = if snap_size_est > 0 {
            match HexagonExpertCache::plan_budget(
                model.max_expert_bytes,
                trunk_pinned,
                (state_size as u64).saturating_add(snap_size_est),
                0,
                eff_mem,
            ) {
                Ok((stride, plan)) => (true, stride, plan),
                Err(_) => {
                    let (stride, plan) = HexagonExpertCache::plan_budget(
                        model.max_expert_bytes,
                        trunk_pinned,
                        state_size as u64,
                        0,
                        eff_mem,
                    )?;
                    (false, stride, plan)
                }
            }
        } else {
            let (stride, plan) = HexagonExpertCache::plan_budget(
                model.max_expert_bytes,
                trunk_pinned,
                state_size as u64,
                0,
                eff_mem,
            )?;
            (false, stride, plan)
        };

        let state_ptr = model.rpc.alloc_rpcmem(state_size)?;
        unsafe { std::ptr::write_bytes(state_ptr, 0, state_size) };

        let fd = match model.rpc.to_fd(state_ptr) {
            Ok(fd) => fd,
            Err(e) => {
                model.rpc.free_rpcmem(state_ptr);
                return Err(e);
            }
        };
        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: state_ptr.cast(), n_len: state_size } }];
        let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
        let state_dsp_va = match model.rpc.map_static(fd, state_ptr as u64, state_size) {
            Ok(va) => va,
            Err(e) => {
                model.rpc.free_rpcmem(state_ptr);
                return Err(e);
            }
        };
        if state_dsp_va == 0 || state_dsp_va > u32::MAX as u64 {
            if state_dsp_va != 0 {
                model.rpc.unmap_static(state_dsp_va, state_size);
            }
            model.rpc.free_rpcmem(state_ptr);
            return Err("map_static failed for Qwen4 state buffer".into());
        }

        let (snap_ptr, snap_size, snap_dsp_va, snap_max_batch) = if allow_snap {
            match try_alloc_snap_rpcmem_for_batch(
                &model.rpc,
                model.dsp_handle,
                model.snap_step_stride,
                model.n_recurrent,
                model.snap_input_row_bytes,
                initial_verify_batch,
            ) {
                Ok((p, s, rva)) => (p, s, rva, initial_verify_batch),
                Err(_) => (std::ptr::null_mut(), 0, 0, 0),
            }
        } else {
            (std::ptr::null_mut(), 0, 0, 0)
        };

        let profile = profile_enabled();

        let (step_link, step_link_mem) = match open_step_link(&model) {
            Ok((link, mem)) => (Some(link), Some(mem)),
            Err(e) => {
                if profile {
                    eprintln!("[Qwen4-HVX] one call per step: {e}");
                }
                (None, None)
            }
        };

        let spec_va_needed = speculative_wanted
            && model.can_batch_method16
            && (model.restore_entries.is_empty() || snap_dsp_va != 0);
        let cache_verify_batch = if spec_va_needed {
            initial_verify_batch
        } else {
            1
        };
        let va_reserve_bytes = compute_dsp_dynamic_va_reserve_batch(cfg, cache_verify_batch);

        let expert_cache = match HexagonExpertCache::new_with_plan_for_verify(
            Arc::clone(&model.rpc),
            model.dsp_handle,
            &model.weights,
            cfg,
            &model.expert_names,
            slot_stride,
            budget,
            va_reserve_bytes,
            cache_verify_batch,
        ) {
            Ok(c) => c,
            Err(e) => {
                drop(step_link);
                if let Some((ptr, dsp_va)) = step_link_mem {
                    model.rpc.unmap_static(dsp_va, size_of::<StepLinkMem>());
                    model.rpc.free_rpcmem(ptr);
                }
                if !snap_ptr.is_null() {
                    if snap_dsp_va != 0 {
                        model.rpc.unmap_static(snap_dsp_va, snap_size);
                    }
                    model.rpc.free_rpcmem(snap_ptr);
                }
                model.rpc.unmap_static(state_dsp_va, state_size);
                model.rpc.free_rpcmem(state_ptr);
                return Err(e);
            }
        };

        let ple_state = if !cfg.ple_layers.is_empty() {
            let dilation = cfg.ple_ngram_size;
            let state_len = (cfg.ple_conv_kernel - 1) * dilation;
            Some(PleState::new(cfg.ple_eos_token_id, state_len, dilation, hc_hs))
        } else {
            None
        };
        let ple_dsp_on = !std::env::var("AEGON_HEX_PLE_DSP").is_ok_and(|v| v == "0");

        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(4)
        } else {
            num_threads
        };

        let lookahead_enabled = moe_lookahead_enabled();
        let lookahead_routers = if lookahead_enabled {
            (0..model.cfg.num_hidden_layers)
                .map(|l| RouterI8::new(model.layer_router_f32(l), model.cfg.num_experts))
                .collect()
        } else {
            Vec::new()
        };
        let logits_hash_enabled = logits_hash_env_enabled();
        let effective_ctx = max_ctx.min(model.state_layout.kv_capacity);

        let pool = Arc::new(CpuPool::new(n_thr));
        let ngram_worker = if ple_state.is_some() {
            NgramWorker::new(Arc::clone(&model), Arc::clone(&pool)).ok()
        } else {
            None
        };
        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            pool,
            state_ptr,
            state_size,
            state_dsp_va,
            snap_ptr,
            snap_size,
            snap_dsp_va,
            snap_max_batch,
            speculative_wanted,
            verify_buf_cap: 0,
            drafter_reserved_va: 0,
            expert_cache,
            prewarm_wait_pending: prewarm_wait_from_env(),
            step_link,
            step_link_mem,
            lookahead_enabled,
            lookahead_routers,
            prefetch_top: std::env::var("AEGON_MOE_PREFETCH_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            profile,
            prof_tokens: 0,
            verify_passes: 0,
            verify_tokens_total: 0,
            verify_unique_experts_total: 0,
            verify_routed_assignments_total: 0,
            verify_demand_misses_total: 0,
            verify_demand_miss_bytes_total: 0,
            verify_dio_bytes_total: 0,
            last_verify_stats: Qwen4VerifyStats::default(),
            last_replay_us: 0,
            logits_hash_enabled,
            logits_hash: LOGITS_HASH_INIT,
            logits_hash_steps: 0,
            verify_hashes_after: [0u64; MAX_VERIFY_BATCH],
            verify_hashes_len: 0,
            lookahead_hidden: vec![0.0f32; hs],
            lookahead_mixed_b: Vec::new(),
            lookahead_eids: Vec::with_capacity(MAX_BATCH_LOOKAHEAD_EXPERTS),
            lookahead_scratch: Vec::new(),
            prefill_last_preds: vec![Vec::new(); model.cfg.num_hidden_layers],
            recording_prefill_preds: false,
            ple_state,
            ngram_worker,
            ple_dsp_on,
            verify_ple_snaps: PleVerifySnapshots::new(),
            verify_h_streams_b: Vec::new(),
            verify_aux_b: Vec::new(),
            verify_mixed_b: Vec::new(),
            verify_logits_batch: Vec::new(),
            verify_top2: [DspTop2::default(); MAX_VERIFY_BATCH],
            verify_logits_valid: false,
            hex_argmax: crate::hex_argmax_enabled(),
            last_top2: DspTop2::default(),
            last_verify_batch: 0,
            h_streams: vec![0.0f32; hc_hs],
            hc_norm_buf: vec![0.0f32; hc_hs],
            hc_down_act: vec![0.0f32; cfg.hc_lowrank],
            hc_up_buf: vec![0.0f32; hc_hs],
            mixed_in: vec![0.0f32; hs],
            ple_query_n: vec![0.0f32; hc_hs],
            ple_gv: vec![0.0f32; hc_hs],
            ple_gv_n: vec![0.0f32; hc_hs],
            act_q: vec![0i8; hc_hs],
            act_sc: vec![0.0f32; hc_hs / 32],
            act_sum: vec![0i32; hc_hs / 32],
            aux_buf: [0.0f32; 128],
            session_id: model.aux_tap_tracker.alloc_session_id(),
            aux_hidden_layers: Vec::new(),
            aux_final_slot: None,
            aux_tap_cfg: AegonAuxTapCfg::default(),
            aux_tap_ptr: std::ptr::null_mut(),
            aux_tap_size: 0,
            aux_tap_dsp_va: 0,
            aux_tap_rows: 0,
            aux_tap_host_synced: Cell::new(false),
            logits: vec![0.0f32; cfg.vocab_size],
            logits_valid: false,
            model,
        })
    }

    pub fn pause_step_link(&mut self) -> Result<(), String> {
        if let Some(link) = self.step_link.as_mut() {
            link.pause()?;
        }
        Ok(())
    }

    fn drain_dsp_state(&mut self) {
        let _ = self.pause_step_link();
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut args);
    }

    pub fn reset(&mut self) {
        let _prewarm_guard = self.expert_cache.enter_foreground();
        self.expert_cache.drain_prefetches();
        let _ = self.pause_step_link();
        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        self.recording_prefill_preds = false;
        self.pos = 0;
        self.last_verify_batch = 0;
        self.verify_logits_valid = false;
        self.last_top2 = DspTop2::default();
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);
        self.logits_hash = LOGITS_HASH_INIT;
        self.logits_hash_steps = 0;
        self.verify_hashes_len = 0;
        self.logits_valid = false;
        self.drain_dsp_state();
        unsafe { std::ptr::write_bytes(self.state_ptr, 0, self.state_size) };
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
        if let Some(ple) = &mut self.ple_state {
            ple.reset(self.model.cfg.ple_eos_token_id);
        }
    }

    #[inline]
    pub fn last_verify_stats(&self) -> Qwen4VerifyStats {
        self.last_verify_stats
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
    pub fn last_replay_us(&self) -> u64 {
        self.last_replay_us
    }

    #[inline]
    pub fn cache_io_counters(&self) -> (u64, u64, u64, u64) {
        let st = self.expert_cache.stats();
        let dio = self
            .expert_cache
            .direct_io_stats()
            .map(|(_, s)| s.bytes_read)
            .unwrap_or(0);
        let t2_hits = self
            .expert_cache
            .ram_tier_stats()
            .map(|s| s.hits)
            .unwrap_or(0);
        (st.hits, st.misses, dio, t2_hits)
    }

    #[inline]
    pub fn ram_tier_bytes_resident(&self) -> u64 {
        self.expert_cache
            .ram_tier_stats()
            .map(|s| s.bytes_resident)
            .unwrap_or(0)
    }

    #[inline]
    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    #[inline]
    pub fn aux_hidden_layers(&self) -> &[usize] {
        &self.aux_hidden_layers
    }

    fn send_aux_tap_cfg(&self, cfg: &AegonAuxTapCfg) -> Result<(), String> {
        let pdesc = Qwen4PrefillDesc { op_code: 2, flags: 6, ..Default::default() };
        let mut dummy_out = 0u32;
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&pdesc as *const Qwen4PrefillDesc) as *mut c_void,
                    n_len: size_of::<Qwen4PrefillDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (cfg as *const AegonAuxTapCfg) as *mut c_void,
                    n_len: size_of::<AegonAuxTapCfg>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut dummy_out as *mut u32).cast(),
                    n_len: 4,
                },
            },
        ];
        self.model.rpc.invoke(self.model.dsp_handle, 16, 2, 1, &mut args)
    }

    fn free_aux_tap_buf(&mut self) {
        if self.aux_tap_dsp_va != 0 {
            self.model.rpc.unmap_static(self.aux_tap_dsp_va, self.aux_tap_size);
            self.aux_tap_dsp_va = 0;
        }
        if !self.aux_tap_ptr.is_null() {
            self.model.rpc.free_rpcmem(self.aux_tap_ptr);
            self.aux_tap_ptr = std::ptr::null_mut();
        }
        self.aux_tap_size = 0;
    }

    pub(super) fn ensure_aux_tap_active(&mut self) -> Result<(), String> {
        let want_owner = if self.aux_hidden_layers.is_empty() {
            0
        } else {
            self.session_id
        };
        if self.model.aux_tap_tracker.current_owner() == want_owner {
            return Ok(());
        }
        self.pause_step_link()?;
        let desired = if self.aux_hidden_layers.is_empty() {
            None
        } else {
            Some(&self.aux_tap_cfg)
        };
        let model = Arc::clone(&self.model);
        let sid = self.session_id;
        model
            .aux_tap_tracker
            .ensure_active(sid, desired, |cfg| self.send_aux_tap_cfg(cfg))
    }

    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let n_layers = self.model.cfg.num_hidden_layers;
        if layers.len() > AEGON_AUX_TAP_MAX_LAYERS {
            return Err(format!(
                "set_aux_hidden_layers: {} layers exceeds Hexagon max {AEGON_AUX_TAP_MAX_LAYERS}",
                layers.len()
            ));
        }
        let mut seen = Vec::with_capacity(layers.len());
        for &l in layers {
            if l > n_layers {
                return Err(format!(
                    "set_aux_hidden_layers: layer {l} > num_hidden_layers {n_layers}"
                ));
            }
            if seen.contains(&l) {
                return Err(format!("set_aux_hidden_layers: duplicate layer {l}"));
            }
            seen.push(l);
        }

        self.pause_step_link()?;
        let model = Arc::clone(&self.model);
        let sid = self.session_id;
        model
            .aux_tap_tracker
            .release_if_owner(sid, |cfg| self.send_aux_tap_cfg(cfg))?;
        self.free_aux_tap_buf();
        self.aux_hidden_layers.clear();
        self.aux_final_slot = None;
        self.aux_tap_cfg = AegonAuxTapCfg::default();
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);

        if seen.is_empty() {
            return Ok(());
        }

        let hs = self.model.cfg.hidden_size;
        let aux_dim = seen.len() * hs;
        let max_b = Q4_PREFILL_MAX_B.max(MAX_VERIFY_BATCH);
        let tap_bytes = align_up((max_b * aux_dim * 4) as u64, 4096) as usize;
        let ptr = self.model.rpc.alloc_rpcmem(tap_bytes)?;
        // SAFETY: freshly allocated RPCMEM buffer of `tap_bytes` bytes.
        unsafe { std::ptr::write_bytes(ptr, 0, tap_bytes) };
        let fd = match self.model.rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                self.model.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: tap_bytes } }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
        let mut map_res = self.model.rpc.map_static(fd, ptr as u64, tap_bytes);
        if map_res.is_err() {
            let cfg = &self.model.cfg;
            let min_slots = (self.snap_max_batch.max(1) * cfg.num_experts_per_tok)
                .min(cfg.num_experts)
                .saturating_add(16);
            let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
            let _ = self.expert_cache.release_va(
                self.model.dsp_handle,
                tap_bytes,
                min_slots,
                total_model_experts,
            );
            map_res = self.model.rpc.map_static(fd, ptr as u64, tap_bytes);
        }
        let rva = match map_res {
            Ok(rva) if rva != 0 && rva.saturating_add(tap_bytes as u64) <= u32::MAX as u64 => rva,
            Ok(rva) => {
                if rva != 0 {
                    self.model.rpc.unmap_static(rva, tap_bytes);
                }
                self.model.rpc.free_rpcmem(ptr);
                return Err("failed to map Hexagon aux-hidden tap buffer into 32-bit DSP VA".into());
            }
            Err(e) => {
                self.model.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };

        let mut dsp_cfg = AegonAuxTapCfg {
            tap_buf_dsp_va: rva as u32,
            row_stride_f32: aux_dim as u32,
            hs: hs as u32,
            num_taps: seen.len() as u32,
            tap_layers: [0u32; AEGON_AUX_TAP_MAX_LAYERS],
        };
        for (i, &l) in seen.iter().enumerate() {
            dsp_cfg.tap_layers[i] = l as u32;
        }
        if let Err(e) = model
            .aux_tap_tracker
            .install(sid, &dsp_cfg, |cfg| self.send_aux_tap_cfg(cfg))
        {
            self.model.rpc.unmap_static(rva, tap_bytes);
            self.model.rpc.free_rpcmem(ptr);
            return Err(e);
        }

        self.aux_final_slot = seen.iter().position(|&l| l == n_layers);
        self.aux_hidden_layers = seen;
        self.aux_tap_cfg = dsp_cfg;
        self.aux_tap_ptr = ptr;
        self.aux_tap_size = tap_bytes;
        self.aux_tap_dsp_va = rva;
        Ok(())
    }

    pub(super) fn sync_aux_tap_to_host(&self, rows: usize) -> Result<(), String> {
        if rows == 0 || self.aux_tap_ptr.is_null() || self.aux_hidden_layers.is_empty() {
            return Ok(());
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        let bytes = (rows * aux_dim * 4).min(self.aux_tap_size);
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.aux_tap_ptr.cast(), n_len: bytes },
        }];
        self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)
    }

    fn sync_aux_tap_to_dsp(&self, rows: usize) -> Result<(), String> {
        if rows == 0 || self.aux_tap_ptr.is_null() || self.aux_hidden_layers.is_empty() {
            return Ok(());
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        let bytes = (rows * aux_dim * 4).min(self.aux_tap_size);
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.aux_tap_ptr.cast(), n_len: bytes },
        }];
        self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args)
    }

    pub(super) fn write_final_aux_tap_rows(&mut self, mixed_rows: &[f32], rows: usize) -> Result<(), String> {
        let Some(slot) = self.aux_final_slot else {
            return Ok(());
        };
        if rows == 0 || self.aux_tap_ptr.is_null() {
            return Ok(());
        }
        let hs = self.model.cfg.hidden_size;
        let aux_dim = self.aux_hidden_layers.len() * hs;
        self.pause_step_link()?;
        self.sync_aux_tap_to_host(rows)?;
        // SAFETY: `aux_tap_ptr` is allocated for at least `rows * aux_dim` f32s and synced to host.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.aux_tap_ptr as *mut f32, rows * aux_dim)
        };
        for t in 0..rows {
            let src_row = &mixed_rows[t * hs..(t + 1) * hs];
            let dst_off = t * aux_dim + slot * hs;
            dst[dst_off..dst_off + hs].copy_from_slice(src_row);
        }
        self.sync_aux_tap_to_dsp(rows)?;
        self.aux_tap_host_synced.set(true);
        Ok(())
    }

    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        if self.aux_hidden_layers.is_empty()
            || self.aux_tap_ptr.is_null()
            || row >= self.aux_tap_rows
        {
            return &[];
        }
        if !self.aux_tap_host_synced.get()
            && self.sync_aux_tap_to_host(self.aux_tap_rows).is_ok()
        {
            self.aux_tap_host_synced.set(true);
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        // SAFETY: `aux_tap_ptr` holds `aux_tap_rows * aux_dim` f32s synced from DSP.
        let all = unsafe {
            std::slice::from_raw_parts(self.aux_tap_ptr as *const f32, self.aux_tap_rows * aux_dim)
        };
        &all[row * aux_dim..(row + 1) * aux_dim]
    }

    pub fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        if self.aux_hidden_layers.is_empty()
            || self.aux_tap_dsp_va == 0
            || self.aux_tap_rows == 0
        {
            return None;
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        Some(AuxHiddenDeviceView {
            handle: self.aux_tap_dsp_va,
            byte_offset: 0,
            row_stride_bytes: aux_dim * 4,
            rows: self.aux_tap_rows,
            dtype: AuxHiddenDtype::F32,
        })
    }

    #[inline]
    pub fn snap_bytes(&self) -> usize {
        self.snap_size
    }

    #[inline]
    pub fn snap_max_batch(&self) -> usize {
        self.snap_max_batch
    }

    #[inline]
    pub fn expert_cache_slot_count(&self) -> usize {
        self.expert_cache.slot_count()
    }

    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        if !(1..=MAX_VERIFY_BATCH).contains(&batch_len) || self.pos + batch_len > self.max_ctx {
            return false;
        }
        if batch_len == 1 {
            return self.state_dsp_va != 0;
        }
        let cfg = &self.model.cfg;
        let cache_ok = if let Some((caps, _, max_layer)) = self.expert_cache.multi_pool_info() {
            !caps.is_empty()
                && caps.len() == max_layer.len()
                && caps
                    .iter()
                    .zip(max_layer.iter())
                    .all(|(&cap, &ml)| ml == 0 || cap >= 1)
        } else {
            self.expert_cache.slot_count() >= 1
        };
        let snap_ok = if self.model.restore_entries.is_empty() {
            true
        } else if self.snap_dsp_va == 0 {
            false
        } else if self.snap_max_batch >= batch_len {
            true
        } else {
            let target_bytes = snap_bytes_for_batch(
                self.model.snap_step_stride,
                self.model.n_recurrent,
                self.model.snap_input_row_bytes,
                batch_len,
            ) as usize;
            let delta = target_bytes.saturating_sub(self.snap_size);
            self.expert_cache.can_release_va_for(delta, batch_len, cfg)
        };
        self.state_dsp_va != 0
            && self.model.can_batch_method16
            && cache_ok
            && q4p_batch_fits_l2(cfg, batch_len)
            && snap_ok
    }

    fn realloc_snap_for_batch(&mut self, target_batch: usize) -> Result<(), String> {
        let target_batch = target_batch.clamp(1, MAX_VERIFY_BATCH);
        if self.model.snap_step_stride == 0 {
            return Ok(());
        }
        if target_batch <= 1 {
            self.pause_step_link()?;
            if !self.snap_ptr.is_null() {
                if self.snap_dsp_va != 0 {
                    self.model.rpc.unmap_static(self.snap_dsp_va, self.snap_size);
                }
                self.model.rpc.free_rpcmem(self.snap_ptr);
                self.snap_ptr = std::ptr::null_mut();
                self.snap_size = 0;
                self.snap_dsp_va = 0;
                self.snap_max_batch = 0;
            }
            self.expert_cache.set_verify_batch_floor(1);
            return Ok(());
        }
        if self.snap_max_batch == target_batch && self.snap_dsp_va != 0 {
            return Ok(());
        }

        let cfg = &self.model.cfg;
        let target_size = snap_bytes_for_batch(
            self.model.snap_step_stride,
            self.model.n_recurrent,
            self.model.snap_input_row_bytes,
            target_batch,
        ) as usize;
        let old_size = self.snap_size;
        let old_max_batch = self.snap_max_batch;
        let delta = target_size.saturating_sub(old_size);
        let min_slots = (target_batch * cfg.num_experts_per_tok)
            .min(cfg.num_experts)
            .saturating_add(16);
        let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);

        self.pause_step_link()?;
        self.expert_cache.set_verify_batch_floor(target_batch);

        if !self.snap_ptr.is_null() {
            if self.snap_dsp_va != 0 {
                self.model.rpc.unmap_static(self.snap_dsp_va, self.snap_size);
            }
            self.model.rpc.free_rpcmem(self.snap_ptr);
            self.snap_ptr = std::ptr::null_mut();
            self.snap_size = 0;
            self.snap_dsp_va = 0;
            self.snap_max_batch = 0;
        }

        let alloc_res = match try_alloc_snap_rpcmem_for_batch(
            &self.model.rpc,
            self.model.dsp_handle,
            self.model.snap_step_stride,
            self.model.n_recurrent,
            self.model.snap_input_row_bytes,
            target_batch,
        ) {
            Ok(t) => Ok(t),
            Err(first_err) => {
                if delta > 0
                    && self
                        .expert_cache
                        .release_va(self.model.dsp_handle, delta, min_slots, total_model_experts)
                        .is_ok()
                {
                    try_alloc_snap_rpcmem_for_batch(
                        &self.model.rpc,
                        self.model.dsp_handle,
                        self.model.snap_step_stride,
                        self.model.n_recurrent,
                        self.model.snap_input_row_bytes,
                        target_batch,
                    )
                } else {
                    Err(first_err)
                }
            }
        };

        match alloc_res {
            Ok((ptr, size, rva)) => {
                self.snap_ptr = ptr;
                self.snap_size = size;
                self.snap_dsp_va = rva;
                self.snap_max_batch = target_batch;
                Ok(())
            }
            Err(e) => {
                if old_max_batch >= 2
                    && let Ok((ptr, size, rva)) = try_alloc_snap_rpcmem_for_batch(
                        &self.model.rpc,
                        self.model.dsp_handle,
                        self.model.snap_step_stride,
                        self.model.n_recurrent,
                        self.model.snap_input_row_bytes,
                        old_max_batch,
                    )
                {
                    self.snap_ptr = ptr;
                    self.snap_size = size;
                    self.snap_dsp_va = rva;
                    self.snap_max_batch = old_max_batch;
                }
                self.expert_cache
                    .set_verify_batch_floor(self.snap_max_batch.max(1));
                Err(e)
            }
        }
    }

    #[inline]
    pub fn last_top2(&self) -> DspTop2 {
        self.last_top2
    }

    #[inline]
    pub(super) fn can_dsp_lm_top2(&self) -> bool {
        self.hex_argmax
            && self.model.lm_head_dsp_info_any().is_some()
            && self.model.cfg.hidden_size.is_multiple_of(256)
            && self.model.cfg.vocab_size > 0
    }

    pub fn ensure_verify_batch_cap(&mut self, batch_len: usize) -> Result<(), String> {
        self.ensure_verify_batch_cap_ex(batch_len, true)
    }

    pub(super) fn ensure_verify_batch_cap_ex(
        &mut self,
        batch_len: usize,
        need_logits: bool,
    ) -> Result<(), String> {
        if batch_len <= 1 {
            return Ok(());
        }
        if batch_len > MAX_VERIFY_BATCH {
            return Err(format!(
                "Qwen4MoE verify batch {batch_len} exceeds MAX_VERIFY_BATCH={MAX_VERIFY_BATCH}"
            ));
        }
        let cfg = &self.model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let vocab = cfg.vocab_size;
        let target_cap = self.verify_buf_cap.max(batch_len);
        if target_cap > self.verify_buf_cap {
            self.verify_h_streams_b.resize(target_cap * hc_hs, 0.0f32);
            self.verify_aux_b.resize(target_cap * 128, 0.0f32);
            self.verify_mixed_b.resize(target_cap * hs, 0.0f32);
            self.verify_buf_cap = target_cap;
        }
        if need_logits && self.verify_logits_batch.len() < target_cap * vocab {
            self.verify_logits_batch.resize(target_cap * vocab, 0.0f32);
        }
        if let Some(ple) = &self.ple_state {
            self.verify_ple_snaps.ensure_for(ple, target_cap);
        }
        if self.model.snap_step_stride > 0 && self.snap_max_batch < batch_len {
            self.realloc_snap_for_batch(batch_len)?;
        }
        Ok(())
    }

    pub fn reserve_va_for_drafter(&mut self, drafter_va_bytes: usize) -> Result<(), String> {
        self.ensure_verify_batch_cap(MAX_VERIFY_BATCH)?;
        if drafter_va_bytes == 0 {
            return Ok(());
        }
        let cfg = &self.model.cfg;
        let min_slots = (MAX_VERIFY_BATCH * cfg.num_experts_per_tok)
            .min(cfg.num_experts)
            .saturating_add(16);
        let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
        let freed = self.expert_cache.release_va(
            self.model.dsp_handle,
            drafter_va_bytes,
            min_slots,
            total_model_experts,
        )?;
        self.drafter_reserved_va = self.drafter_reserved_va.saturating_add(freed);
        Ok(())
    }

    pub fn restore_drafter_va(&mut self) {
        let base_batch = if self.speculative_wanted {
            DEFAULT_VERIFY_BATCH
        } else {
            1
        };
        if self.snap_max_batch > base_batch {
            let _ = self.realloc_snap_for_batch(base_batch);
        } else {
            self.expert_cache.set_verify_batch_floor(base_batch);
        }
        let cfg = &self.model.cfg;
        let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
        let step_link_bytes = if self.step_link_mem.is_some() {
            align_up(size_of::<StepLinkMem>() as u64, 4096)
        } else {
            0
        };
        let va_reserve = compute_dsp_dynamic_va_reserve_batch(cfg, base_batch) as u64;
        let used = self
            .model
            .pinned_trunk_bytes()
            .saturating_add(self.state_size as u64)
            .saturating_add(self.snap_size as u64)
            .saturating_add(step_link_bytes)
            .saturating_add(va_reserve);
        let target_cache_va = HEXAGON_MAX_MAPPED_RPCMEM_BYTES.saturating_sub(used) as usize;
        let _ = self.expert_cache.restore_va_for_verify(
            self.model.dsp_handle,
            target_cache_va,
            total_model_experts,
            base_batch,
        );
        self.drafter_reserved_va = 0;
    }

    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        logits_out: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let b = tokens.len();
        if !(1..=MAX_VERIFY_BATCH).contains(&b) {
            return Err(format!(
                "Qwen4MoE forward_verify_batch expects 1..={MAX_VERIFY_BATCH} tokens"
            ));
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self.expert_cache.enter_foreground();
        let vocab = self.model.cfg.vocab_size;

        if b == 1 {
            let stats_before = self.expert_cache.stats();
            let dio_before = self
                .expert_cache
                .direct_io_stats()
                .map(|(_, s)| s.bytes_read)
                .unwrap_or(0);
            self.forward_token(tokens[0], true)?;
            if logits_out.is_empty() {
                logits_out.push(vec![0.0f32; vocab]);
            }
            if logits_out[0].len() != vocab {
                logits_out[0].resize(vocab, 0.0f32);
            }
            logits_out[0].copy_from_slice(&self.logits);
            self.last_verify_batch = 1;
            let stats_after = self.expert_cache.stats();
            let dio_after = self
                .expert_cache
                .direct_io_stats()
                .map(|(_, s)| s.bytes_read)
                .unwrap_or(0);
            let n_layers = self.model.cfg.num_hidden_layers as u64;
            let top_k = self.model.cfg.num_experts_per_tok as u64;
            let misses = stats_after.misses.saturating_sub(stats_before.misses);
            let dio_delta = dio_after.saturating_sub(dio_before);
            self.last_verify_stats = Qwen4VerifyStats {
                batch: 1,
                unique_experts: n_layers * top_k,
                routed_assignments: n_layers * top_k,
                demand_misses: misses,
                demand_miss_bytes: dio_delta,
                dio_bytes: dio_delta,
            };
            return Ok(());
        }

        self.ensure_verify_batch_cap(b)?;
        if !self.can_speculative_verify(b) {
            return Err("Qwen4MoE speculative verify unsupported for current model/cache config".into());
        }
        self.ensure_aux_tap_active()?;

        let model = Arc::clone(&self.model);
        if verify_debug_enabled() {
            return self.forward_verify_batch_debug(&model, tokens, logits_out);
        }
        let stats_before = self.expert_cache.stats();
        let dio_before = self
            .expert_cache
            .direct_io_stats()
            .map(|(_, s)| s.bytes_read)
            .unwrap_or(0);
        let mut h_streams_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut aux_b = std::mem::take(&mut self.verify_aux_b);
        let mut routes = [Qwen4RouteOut::default(); MAX_VERIFY_BATCH];

        let t_verify = moe_prof::start();
        let _prof_guard = moe_prof::PhaseGuard::enter(moe_prof::UNTIMED);
        let run_res = self.run_method16_chunk(
            &model,
            tokens,
            pos0,
            true,
            true,
            &mut h_streams_b,
            &mut aux_b,
            &mut routes[..b],
        );
        self.verify_h_streams_b = h_streams_b;
        self.verify_aux_b = aux_b;
        let mut pass_stats = run_res?;

        self.compute_final_logits_batch(&model, b)?;
        self.verify_logits_valid = true;
        drop(_prof_guard);
        if let Some(t) = t_verify {
            moe_prof::VERIFY_RPC.add(t);
        }
        if !self.aux_hidden_layers.is_empty() {
            self.aux_tap_rows = b;
            self.aux_tap_host_synced.set(false);
            if self.aux_final_slot.is_some() {
                let m_b = std::mem::take(&mut self.verify_mixed_b);
                let wres = self.write_final_aux_tap_rows(&m_b, b);
                self.verify_mixed_b = m_b;
                wres?;
            }
        }

        if logits_out.len() < b {
            logits_out.resize_with(b, || vec![0.0f32; vocab]);
        }
        let mut running_h = self.logits_hash;
        for t in 0..b {
            if logits_out[t].len() != vocab {
                logits_out[t].resize(vocab, 0.0f32);
            }
            logits_out[t].copy_from_slice(&self.verify_logits_batch[t * vocab..(t + 1) * vocab]);
            if self.logits_hash_enabled && t < MAX_VERIFY_BATCH {
                running_h = logits_hash_fold(running_h, &logits_out[t]);
                self.verify_hashes_after[t] = running_h;
            }
        }
        if self.logits_hash_enabled {
            self.verify_hashes_len = b.min(MAX_VERIFY_BATCH);
        }

        let dio_after = self
            .expert_cache
            .direct_io_stats()
            .map(|(_, s)| s.bytes_read)
            .unwrap_or(0);
        pass_stats.dio_bytes = dio_after.saturating_sub(dio_before);
        self.last_verify_stats = pass_stats;
        self.verify_passes += 1;
        self.verify_tokens_total += b as u64;
        self.verify_unique_experts_total += pass_stats.unique_experts;
        self.verify_routed_assignments_total += pass_stats.routed_assignments;
        self.verify_demand_misses_total += pass_stats.demand_misses;
        self.verify_demand_miss_bytes_total += pass_stats.demand_miss_bytes;
        self.verify_dio_bytes_total += pass_stats.dio_bytes;

        self.pos += b;
        self.last_verify_batch = b;
        if self.profile {
            self.prof_tokens += b as u64;
        }

        if debug_moe_enabled() {
            let sa = self.expert_cache.stats();
            let dh = sa.hits - stats_before.hits;
            let dm = sa.misses - stats_before.misses;
            let tot = (dh + dm).max(1);
            let n_layers = self.model.cfg.num_hidden_layers.max(1) as f64;
            let shared_pct = if pass_stats.routed_assignments > 0 {
                100.0
                    * (1.0 - (pass_stats.unique_experts as f64)
                        / (pass_stats.routed_assignments as f64))
            } else {
                0.0
            };
            eprintln!(
                "[aegon-qwen4-moe] verify B={} pos={} uniq_exps={} ({:.2}/layer, routed={}, shared={:.1}%) miss_reads={} miss_bytes={} ({:.2} MiB) dio_bytes={} ({:.2} MiB) uniq_hits={} uniq_misses={} hit_rate={:.1}% pf_hit={} pf_waste={} slots={}",
                b,
                pos0,
                pass_stats.unique_experts,
                pass_stats.unique_experts as f64 / n_layers,
                pass_stats.routed_assignments,
                shared_pct,
                pass_stats.demand_misses,
                pass_stats.demand_miss_bytes,
                pass_stats.demand_miss_bytes as f64 / (1024.0 * 1024.0),
                pass_stats.dio_bytes,
                pass_stats.dio_bytes as f64 / (1024.0 * 1024.0),
                dh,
                dm,
                100.0 * (dh as f64) / (tot as f64),
                sa.prefetch_hits - stats_before.prefetch_hits,
                sa.prefetch_wasted - stats_before.prefetch_wasted,
                self.expert_cache.slot_count()
            );
        }
        Ok(())
    }

    pub fn forward_verify_batch_greedy(
        &mut self,
        tokens: &[u32],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let b = tokens.len();
        if !(1..=MAX_VERIFY_BATCH).contains(&b) {
            return Err(format!(
                "Qwen4MoE forward_verify_batch_greedy expects 1..={MAX_VERIFY_BATCH} tokens"
            ));
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self.expert_cache.enter_foreground();
        let vocab = self.model.cfg.vocab_size;

        if b == 1 {
            let stats_before = self.expert_cache.stats();
            let dio_before = self
                .expert_cache
                .direct_io_stats()
                .map(|(_, s)| s.bytes_read)
                .unwrap_or(0);
            let tok = self.forward_token_argmax(tokens[0])?;
            out_tokens.clear();
            out_tokens.push(tok);
            self.verify_hashes_len = 0;
            self.verify_logits_valid = self.logits_valid;
            self.last_verify_batch = 1;
            let stats_after = self.expert_cache.stats();
            let dio_after = self
                .expert_cache
                .direct_io_stats()
                .map(|(_, s)| s.bytes_read)
                .unwrap_or(0);
            let n_layers = self.model.cfg.num_hidden_layers as u64;
            let top_k = self.model.cfg.num_experts_per_tok as u64;
            let misses = stats_after.misses.saturating_sub(stats_before.misses);
            let dio_delta = dio_after.saturating_sub(dio_before);
            self.last_verify_stats = Qwen4VerifyStats {
                batch: 1,
                unique_experts: n_layers * top_k,
                routed_assignments: n_layers * top_k,
                demand_misses: misses,
                demand_miss_bytes: dio_delta,
                dio_bytes: dio_delta,
            };
            return Ok(());
        }

        let use_top2 = self.can_dsp_lm_top2() && !verify_debug_enabled();
        self.ensure_verify_batch_cap_ex(b, !use_top2)?;
        if !self.can_speculative_verify(b) {
            return Err("Qwen4MoE speculative verify unsupported for current model/cache config".into());
        }
        if !use_top2 {
            let mut logits_tmp = Vec::new();
            self.forward_verify_batch(tokens, &mut logits_tmp)?;
            out_tokens.clear();
            out_tokens.reserve(b);
            for row in logits_tmp.iter().take(b) {
                out_tokens.push(crate::gemma4_dsp::argmax_raw(row));
            }
            return Ok(());
        }
        self.ensure_aux_tap_active()?;

        let model = Arc::clone(&self.model);
        let dio_before = self
            .expert_cache
            .direct_io_stats()
            .map(|(_, s)| s.bytes_read)
            .unwrap_or(0);
        let mut h_streams_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut aux_b = std::mem::take(&mut self.verify_aux_b);
        let mut routes = [Qwen4RouteOut::default(); MAX_VERIFY_BATCH];

        let t_verify = moe_prof::start();
        let _prof_guard = moe_prof::PhaseGuard::enter(moe_prof::UNTIMED);
        let run_res = self.run_method16_chunk(
            &model,
            tokens,
            pos0,
            true,
            true,
            &mut h_streams_b,
            &mut aux_b,
            &mut routes[..b],
        );
        self.verify_h_streams_b = h_streams_b;
        self.verify_aux_b = aux_b;
        let mut pass_stats = run_res?;

        let used_top2 = self.compute_final_logits_batch_top2(&model, b)?;
        self.verify_logits_valid = !used_top2;
        drop(_prof_guard);
        if let Some(t) = t_verify {
            moe_prof::VERIFY_RPC.add(t);
        }
        if !self.aux_hidden_layers.is_empty() {
            self.aux_tap_rows = b;
            self.aux_tap_host_synced.set(false);
            if self.aux_final_slot.is_some() {
                let m_b = std::mem::take(&mut self.verify_mixed_b);
                let wres = self.write_final_aux_tap_rows(&m_b, b);
                self.verify_mixed_b = m_b;
                wres?;
            }
        }

        out_tokens.clear();
        out_tokens.reserve(b);
        let mut running_h = self.logits_hash;
        if used_top2 {
            for t in 0..b {
                let id = self.verify_top2[t].best_id;
                out_tokens.push(id);
                if (self.profile || self.logits_hash_enabled) && t < MAX_VERIFY_BATCH {
                    running_h = hash_top2_entry(running_h, id, self.verify_top2[t]);
                    self.verify_hashes_after[t] = running_h;
                }
            }
        } else {
            for t in 0..b {
                let row = &self.verify_logits_batch[t * vocab..(t + 1) * vocab];
                let id = crate::gemma4_dsp::argmax_raw(row);
                out_tokens.push(id);
                if (self.profile || self.logits_hash_enabled) && t < MAX_VERIFY_BATCH {
                    running_h = logits_hash_fold(running_h, row);
                    self.verify_hashes_after[t] = running_h;
                }
            }
        }
        if self.profile || self.logits_hash_enabled {
            self.verify_hashes_len = b.min(MAX_VERIFY_BATCH);
        }

        let dio_after = self
            .expert_cache
            .direct_io_stats()
            .map(|(_, s)| s.bytes_read)
            .unwrap_or(0);
        pass_stats.dio_bytes = dio_after.saturating_sub(dio_before);
        self.last_verify_stats = pass_stats;
        self.verify_passes += 1;
        self.verify_tokens_total += b as u64;
        self.verify_unique_experts_total += pass_stats.unique_experts;
        self.verify_routed_assignments_total += pass_stats.routed_assignments;
        self.verify_demand_misses_total += pass_stats.demand_misses;
        self.verify_demand_miss_bytes_total += pass_stats.demand_miss_bytes;
        self.verify_dio_bytes_total += pass_stats.dio_bytes;

        self.pos += b;
        self.last_verify_batch = b;
        self.logits_valid = false;
        if self.profile {
            self.prof_tokens += b as u64;
        }
        Ok(())
    }

    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        if keep_tokens < 1 || keep_tokens > batch_len || self.pos < batch_len {
            return Err(format!(
                "invalid commit_verify(batch_len={batch_len}, keep_tokens={keep_tokens}, pos={})",
                self.pos
            ));
        }
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;

        let hc_hs = self.model.cfg.hc_hidden_size();
        let vocab = self.model.cfg.vocab_size;
        if self.last_verify_batch >= 2 && batch_len >= 2 {
            let k_idx = keep_tokens - 1;
            if self.verify_h_streams_b.len() >= (k_idx + 1) * hc_hs {
                self.h_streams
                    .copy_from_slice(&self.verify_h_streams_b[k_idx * hc_hs..(k_idx + 1) * hc_hs]);
            }
            if self.verify_logits_valid && self.verify_logits_batch.len() >= (k_idx + 1) * vocab {
                self.logits
                    .copy_from_slice(&self.verify_logits_batch[k_idx * vocab..(k_idx + 1) * vocab]);
                self.logits_valid = true;
            } else {
                self.logits_valid = false;
            }
        }
        if (self.profile || self.logits_hash_enabled)
            && self.verify_hashes_len == batch_len
            && keep_tokens <= MAX_VERIFY_BATCH
        {
            self.logits_hash = self.verify_hashes_after[keep_tokens - 1];
            self.logits_hash_steps += keep_tokens as u64;
            self.verify_hashes_len = 0;
        }
        self.verify_logits_valid = false;
        self.last_verify_batch = 0;
        self.last_replay_us = 0;

        if keep_tokens == batch_len {
            return Ok(());
        }

        if let Some(ple) = &mut self.ple_state {
            self.verify_ple_snaps.restore_kept(keep_tokens, ple)?;
        }

        if self.model.n_recurrent > 0 {
            if self.state_dsp_va == 0 || self.snap_dsp_va == 0 {
                return Err("Qwen4MoE DeltaNet replay requires statically mapped DSP VA".into());
            }
            let cfg = &self.model.cfg;
            let mut entries = Vec::with_capacity(self.model.n_recurrent);
            for l in 0..cfg.num_hidden_layers {
                if let Some(dn_i) = self.model.layer_dn_idx[l] {
                    let ld = &self.model.layer_descs[l];
                    let (snap_conv_off, snap_s_off) = self.model.layer_snap_offs[l];
                    let snap_inputs_off = layer_snap_inputs_off(
                        self.model.snap_step_stride,
                        dn_i,
                        self.snap_max_batch,
                        self.model.snap_input_row_bytes,
                    );
                    entries.push(Qwen4DnReplayEntry {
                        slab_dsp_va: ld.slab_dsp_va,
                        ssm_conv1d_off: ld.ssm_conv1d_off,
                        ssm_a_off: ld.ssm_a_off,
                        ssm_dt_bias_off: ld.ssm_dt_bias_off,
                        ssm_norm_off: ld.ssm_norm_off,
                        state_conv_off: ld.state_conv_off,
                        state_s_off: ld.state_s_off,
                        snap_conv_off,
                        snap_s_off,
                        snap_inputs_off,
                    });
                }
            }
            let pdesc = Qwen4PrefillDesc { op_code: 2, flags: 7, ..Default::default() };
            let hdr = Qwen4DnReplayHdr {
                state_dsp_va: self.state_dsp_va as u32,
                snap_dsp_va: self.snap_dsp_va as u32,
                keep_tokens: keep_tokens as u32,
                num_layers: entries.len() as u32,
                n_kh: cfg.ssm_num_k_heads as u32,
                n_vh: cfg.ssm_num_v_heads as u32,
                d_k: cfg.ssm_state_size as u32,
                inner: cfg.ssm_inner_size as u32,
                eps: cfg.rms_norm_eps,
                _pad: 0,
            };
            let mut stats = [0u64; 2];
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&pdesc as *const Qwen4PrefillDesc) as *mut c_void,
                        n_len: size_of::<Qwen4PrefillDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&hdr as *const Qwen4DnReplayHdr) as *mut c_void,
                        n_len: size_of::<Qwen4DnReplayHdr>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: entries.as_ptr() as *mut c_void,
                        n_len: entries.len() * size_of::<Qwen4DnReplayEntry>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: size_of_val(&stats),
                    },
                },
            ];
            self.model
                .rpc
                .invoke(self.model.dsp_handle, 16, 3, 1, &mut args)?;
            self.last_replay_us = utimer_ns(stats[1]) / 1000;
        }
        Ok(())
    }

    #[inline]
    pub fn pinned_bytes(&self) -> u64 {
        let step_link_bytes = if self.step_link_mem.is_some() {
            size_of::<StepLinkMem>() as u64
        } else {
            0
        };
        self.model
            .pinned_trunk_bytes()
            .saturating_add(self.state_size as u64)
            .saturating_add(self.snap_size as u64)
            .saturating_add(self.aux_tap_size as u64)
            .saturating_add(self.expert_cache.total_bytes() as u64)
            .saturating_add(step_link_bytes)
    }

    pub(super) fn recheck_turn_headroom(&self) {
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
                "[aegon:hvx-moe] WARNING: low between-turn memory headroom (MemAvailable={:.2} GiB < {:.2} GiB margin, pinned={:.2} GiB, deficit={:.2} GiB)",
                mem_available as f64 / GIB_F,
                margin_bytes as f64 / GIB_F,
                pinned_bytes as f64 / GIB_F,
                deficit_bytes as f64 / GIB_F,
            );
        }
    }
}

impl KvStateHandoff for Qwen4MoeHexagonSession {
    fn handoff_arch(&self) -> &'static str {
        QWEN4_MOE_HANDOFF_ARCH
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        self.pause_step_link()?;
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: self.state_ptr.cast(),
                n_len: self.state_size,
            },
        }];
        self.model
            .rpc
            .invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        let state_slice = unsafe { std::slice::from_raw_parts(self.state_ptr, self.state_size) };
        let logits = if self.logits_valid {
            &self.logits[..]
        } else {
            &[]
        };
        export_qwen4_moe_state_from_bytes(
            &self.model.state_layout,
            state_slice,
            self.ple_state.as_ref(),
            self.pos,
            logits,
            out,
        )
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        self.pause_step_link()?;
        if self.pos > 0 {
            self.drain_dsp_state();
        }
        let state_slice =
            unsafe { std::slice::from_raw_parts_mut(self.state_ptr, self.state_size) };
        import_qwen4_moe_state_into_bytes(
            &self.model.state_layout,
            state_slice,
            &mut self.ple_state,
            self.max_ctx,
            st,
        )?;

        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: self.state_ptr.cast(),
                n_len: self.state_size,
            },
        }];
        if let Err(e) = self
            .model
            .rpc
            .invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args)
        {
            self.reset();
            return Err(format!(
                "Hexagon Qwen4 MoE state cache sync failed during import_state: {e}"
            ));
        }

        self.pos = st.pos;
        self.last_verify_batch = 0;
        self.verify_hashes_len = 0;
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        Ok(())
    }
}

impl Drop for Qwen4MoeHexagonSession {
    fn drop(&mut self) {
        self.expert_cache.prewarmer.stop();
        self.step_link = None;
        if let Some((ptr, dsp_va)) = self.step_link_mem.take() {
            self.model.rpc.unmap_static(dsp_va, size_of::<StepLinkMem>());
            self.model.rpc.free_rpcmem(ptr);
        }
        let st = self.expert_cache.stats();
        let tp_stats = self.expert_cache.two_pool_stats();
        let mp_stats = self.expert_cache.multi_pool_stats();
        let (les, t1_prot, t2_prot, gate_cfg) = self.expert_cache.les_stats();
        self.expert_cache.drain_prefetches();
        if self.profile && self.prof_tokens > 0 {
            moe_prof::report("decode");
            self.report_trunk_steps("decode");
            eprintln!("[moe-prof] logits hash {:016x}", self.logits_hash);
            let tot = st.hits + st.misses;
            let cache_mib = self.expert_cache.total_bytes() / (1024 * 1024);
            eprintln!(
                "[Qwen4-HVX Profile] tokens={} slots={} ({} MiB) lookahead={} | cache hit={:.1}% ({}/{}) evict={} promo={} | prefetch issued={} hit={} ({:.1}%) waste={}",
                self.prof_tokens,
                self.expert_cache.slot_count(),
                cache_mib,
                self.lookahead_enabled as u8,
                st.hit_rate() * 100.0,
                st.hits,
                tot,
                st.evictions,
                st.promotions,
                st.prefetch_issued,
                st.prefetch_hits,
                st.prefetch_hit_rate() * 100.0,
                st.prefetch_wasted,
            );
            if self.verify_passes > 0 {
                let p = self.verify_passes as f64;
                let n_layers = self.model.cfg.num_hidden_layers.max(1) as f64;
                let shared_pct = if self.verify_routed_assignments_total > 0 {
                    100.0
                        * (1.0 - (self.verify_unique_experts_total as f64)
                            / (self.verify_routed_assignments_total as f64))
                } else {
                    0.0
                };
                eprintln!(
                    "[Qwen4-HVX Verify] passes={} tokens={} avg_B={:.2} | uniq_exps/pass={:.1} ({:.2}/layer, routed={}, shared={:.1}%) | miss_reads/pass={:.1} miss_bytes/pass={:.2} MiB (tot={:.1} MiB) dio_bytes/pass={:.2} MiB (tot={:.1} MiB)",
                    self.verify_passes,
                    self.verify_tokens_total,
                    self.verify_tokens_total as f64 / p,
                    self.verify_unique_experts_total as f64 / p,
                    (self.verify_unique_experts_total as f64 / p) / n_layers,
                    self.verify_routed_assignments_total,
                    shared_pct,
                    self.verify_demand_misses_total as f64 / p,
                    (self.verify_demand_miss_bytes_total as f64 / p) / (1024.0 * 1024.0),
                    self.verify_demand_miss_bytes_total as f64 / (1024.0 * 1024.0),
                    (self.verify_dio_bytes_total as f64 / p) / (1024.0 * 1024.0),
                    self.verify_dio_bytes_total as f64 / (1024.0 * 1024.0),
                );
            }
            if let Some((strides, caps, pbytes, cs)) = mp_stats {
                let parts: Vec<String> = (0..strides.len())
                    .map(|c| {
                        format!(
                            "{}KiB={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={})",
                            strides[c] / 1024,
                            cs[c].hit_rate() * 100.0,
                            cs[c].hits,
                            cs[c].hits + cs[c].misses,
                            caps[c],
                            pbytes[c] as f64 / (1024.0 * 1024.0),
                            cs[c].evictions,
                        )
                    })
                    .collect();
                eprintln!("[Qwen4-HVX Profile] multi-pool: {}", parts.join(" | "));
            }
            if let Some((dts, caps, pbytes, cs)) = tp_stats {
                eprintln!(
                    "[Qwen4-HVX Profile] two-pool: {}={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={}) | {}={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={})",
                    expert_dtype_label(dts[0]),
                    cs[0].hit_rate() * 100.0,
                    cs[0].hits,
                    cs[0].hits + cs[0].misses,
                    caps[0],
                    pbytes[0] as f64 / (1024.0 * 1024.0),
                    cs[0].evictions,
                    expert_dtype_label(dts[1]),
                    cs[1].hit_rate() * 100.0,
                    cs[1].hits,
                    cs[1].hits + cs[1].misses,
                    caps[1],
                    pbytes[1] as f64 / (1024.0 * 1024.0),
                    cs[1].evictions,
                );
            }
            if let Some((path_label, dio)) = self.expert_cache.direct_io_stats() {
                eprintln!(
                    "[aegon-dio dsp] path={} direct_reads={} bounce_reads={} buffered_reads={} bytes={} ({:.1} MiB)",
                    path_label,
                    dio.direct_reads,
                    dio.bounce_reads,
                    dio.buffered_reads,
                    dio.bytes_read,
                    dio.bytes_read as f64 / (1024.0 * 1024.0),
                );
            } else {
                eprintln!(
                    "[aegon-dio dsp] path=legacy_mmap direct_reads=0 bounce_reads=0 buffered_reads=0 bytes=0"
                );
            }
            if let Some(t2) = self.expert_cache.ram_tier_stats() {
                eprintln!(
                    "[aegon-t2 dsp] hits={} misses={} ({:.1}%) demotions={} evictions={} resident={:.1} MiB (peak={:.1} MiB) chunks={} freed_pressure={} freed_trim={} eff_max={:.1} MiB cap_grows={} cap_shrinks={}",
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
                eprintln!("[aegon-t2 dsp] disabled");
            }
            let pw = self.expert_cache.prewarm_stats();
            eprintln!(
                "[aegon-prewarm dsp] prewarm_experts={} (t1={} t2={} total={}) prewarm_mb={:.1} prewarm_ms={} active_ms={} prewarm_mb_s={:.1} prewarm_status={}",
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
            let n = self.prof_tokens as f64;
            eprintln!(
                "[aegon-les dsp] gate={} min_p={:.3} max={} | pf/tok: sub={:.2} used={:.2} waste={:.2} cancel={:.2} gated={:.2} res_prot={:.2} (tot sub={} used={} waste={} cancel={} [stale={} dem={}]) | prot_slots: t1={}(peak={}) t2={}(peak={}) | pf_wait={:.3}ms/tok ({}x) | demand_reads={:.2}/tok (tot={}) | warmup_sub={}",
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
        if !self.aux_hidden_layers.is_empty() {
            let _ = self.pause_step_link();
            let model = Arc::clone(&self.model);
            let sid = self.session_id;
            let _ = model
                .aux_tap_tracker
                .release_if_owner(sid, |cfg| self.send_aux_tap_cfg(cfg));
        }
        self.free_aux_tap_buf();
        if !self.snap_ptr.is_null() {
            if self.snap_dsp_va != 0 {
                self.model.rpc.unmap_static(self.snap_dsp_va, self.snap_size);
            }
            self.model.rpc.free_rpcmem(self.snap_ptr);
        }
        if !self.state_ptr.is_null() {
            if self.state_dsp_va != 0 {
                self.model.rpc.unmap_static(self.state_dsp_va, self.state_size);
            }
            self.model.rpc.free_rpcmem(self.state_ptr);
        }
    }
}
