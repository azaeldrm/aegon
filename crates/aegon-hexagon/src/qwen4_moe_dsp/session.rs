//! The session: creation, step link, reset, speculative verify and the backend handoff.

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
    pub(super) expert_cache: HexagonExpertCache,
    /// Runs decode steps without a FastRPC call each; `None` falls back to one call per step.
    pub(super) step_link: Option<StepLink>,
    pub(super) step_link_mem: Option<(*mut u8, u64)>,
    pub(super) lookahead_enabled: bool,
    /// 8-bit router per layer; empty when lookahead is off.
    pub(super) lookahead_routers: Vec<RouterI8>,
    /// How many of the predicted experts to load early while decoding (`AEGON_MOE_PREFETCH_TOP`).
    pub(super) prefetch_top: usize,
    pub(super) profile: bool,
    pub(super) prof_tokens: u64,
    /// Running FNV-1a hash of every decoded token's logits, to compare two builds bit for bit.
    pub(super) logits_hash_enabled: bool,
    pub(super) logits_hash: u64,
    pub(super) logits_hash_steps: u64,
    pub(super) verify_hashes_after: [u64; 4],
    pub(super) verify_hashes_len: usize,
    pub(super) lookahead_hidden: Vec<f32>,
    pub(super) lookahead_mixed_b: Vec<f32>,
    pub(super) lookahead_eids: Vec<(u32, f32)>,
    pub(super) lookahead_scratch: Vec<i16>,
    pub(super) prefill_last_preds: Vec<Vec<(u32, f32)>>,
    pub(super) recording_prefill_preds: bool,
    pub(super) ple_state: Option<PleState>,
    pub(super) verify_ple_snaps: PleVerifySnapshots,
    pub(super) verify_h_streams_b: Vec<f32>,
    pub(super) verify_aux_b: Vec<f32>,
    pub(super) verify_mixed_b: Vec<f32>,
    pub(super) verify_logits_batch: Vec<f32>,
    pub(super) last_verify_batch: usize,
    pub(super) h_streams: Vec<f32>,
    // Tiny Layer-1 PLE + final output_hc scratch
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
    pub logits: Vec<f32>,
    pub(super) logits_valid: bool,
}

unsafe impl Send for Qwen4MoeHexagonSession {}

/// Map a mailbox and start the step link (`AEGON_STEP_LINK=0` turns it off).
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
    let link = if dsp_va == 0 || dsp_va > u32::MAX as u64 || ptr as usize % align_of::<StepLinkMem>() != 0 {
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

        let snap_size_est = if speculative_wanted
            && model.can_batch_method16
            && model.snap_step_stride > 0
        {
            align_up(((MAX_VERIFY_BATCH - 1) * model.snap_step_stride) as u64, 4096)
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

        // Plan and validate the hard pinned ceiling BEFORE allocating session rpcmem.
        // If optional speculative snapshot buffer would push past the ceiling, drop snap_ptr
        // first before refusing the session outright.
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

        // Reserve DeltaNet speculative snapshot buffer BEFORE expert cache slabs so the expert
        // cache cannot starve it out of the 32-bit DSP VA window when AEGON_SPECULATIVE != 0.
        let (snap_ptr, snap_size, snap_dsp_va) = if allow_snap {
            match try_alloc_snap_rpcmem(&model.rpc, model.dsp_handle, model.snap_step_stride) {
                Ok(t) => t,
                Err(_) => (std::ptr::null_mut(), 0, 0),
            }
        } else {
            (std::ptr::null_mut(), 0, 0)
        };

        let profile = profile_enabled();

        // Map the StepLink mailbox BEFORE expert cache slabs so it is permanently placed in
        // 32-bit DSP VA before the cache takes slabs (`open_step_link` pauses Method 27 before
        // returning, so it does not overlap with expert cache Method 6 syncs).
        let (step_link, step_link_mem) = match open_step_link(&model) {
            Ok((link, mem)) => (Some(link), Some(mem)),
            Err(e) => {
                if profile {
                    eprintln!("[Qwen4-HVX] one call per step: {e}");
                }
                (None, None)
            }
        };

        // Reserve 32-bit CDSP VA headroom BEFORE expert cache slabs so dynamic FastRPC mappings
        // (Method 3 single-token logits, Method 16 prefill, and Method 10 speculative verify
        // `verify_logits_batch` + `verify_mixed_b`) cannot fail with 0x00000002 when a smaller
        // trunk lets the cache fit an extra slab.
        let spec_va_needed = speculative_wanted
            && model.can_batch_method16
            && (model.restore_entries.is_empty() || snap_dsp_va != 0);
        let va_reserve_bytes = compute_dsp_dynamic_va_reserve(cfg, spec_va_needed);

        let expert_cache = match HexagonExpertCache::new_with_plan(
            Arc::clone(&model.rpc),
            model.dsp_handle,
            &model.weights,
            cfg,
            &model.expert_names,
            slot_stride,
            budget,
            va_reserve_bytes,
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

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            pool: Arc::new(CpuPool::new(n_thr)),
            state_ptr,
            state_size,
            state_dsp_va,
            snap_ptr,
            snap_size,
            snap_dsp_va,
            expert_cache,
            step_link,
            step_link_mem,
            lookahead_enabled,
            lookahead_routers,
            prefetch_top: std::env::var("AEGON_MOE_PREFETCH_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            profile,
            prof_tokens: 0,
            logits_hash_enabled,
            logits_hash: LOGITS_HASH_INIT,
            logits_hash_steps: 0,
            verify_hashes_after: [0u64; 4],
            verify_hashes_len: 0,
            lookahead_hidden: vec![0.0f32; hs],
            lookahead_mixed_b: Vec::new(),
            lookahead_eids: Vec::with_capacity(MAX_BATCH_LOOKAHEAD_EXPERTS),
            lookahead_scratch: Vec::new(),
            prefill_last_preds: vec![Vec::new(); model.cfg.num_hidden_layers],
            recording_prefill_preds: false,
            ple_state,
            verify_ple_snaps: PleVerifySnapshots::new(),
            verify_h_streams_b: Vec::new(),
            verify_aux_b: Vec::new(),
            verify_mixed_b: Vec::new(),
            verify_logits_batch: Vec::new(),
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
            logits: vec![0.0f32; cfg.vocab_size],
            logits_valid: false,
            model,
        })
    }

    pub(super) fn pause_step_link(&mut self) -> Result<(), String> {
        if let Some(link) = self.step_link.as_mut() {
            link.pause()?;
        }
        Ok(())
    }

    /// Write the DSP's dirty L2 lines of `state_ptr` back to memory. Call it before the CPU overwrites the
    /// state: otherwise a later write-back can land old recurrent state on top of the new contents.
    fn drain_dsp_state(&mut self) {
        let _ = self.pause_step_link();
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut args);
    }

    pub fn reset(&mut self) {
        self.expert_cache.drain_prefetches();
        let _ = self.pause_step_link();
        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        self.recording_prefill_preds = false;
        self.pos = 0;
        self.last_verify_batch = 0;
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
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        if batch_len < 1 || batch_len > MAX_VERIFY_BATCH || self.pos + batch_len > self.max_ctx {
            return false;
        }
        if batch_len == 1 {
            return self.state_dsp_va != 0;
        }
        let cfg = &self.model.cfg;
        let cache_ok = if let Some((_, caps, _, max_layer)) = self.expert_cache.two_pool_info() {
            let need0 = (batch_len * cfg.num_experts_per_tok).min(max_layer[0]);
            let need1 = (batch_len * cfg.num_experts_per_tok).min(max_layer[1]);
            caps[0] >= need0 + 16 && caps[1] >= need1 + 16
        } else {
            let max_uniq = (batch_len * cfg.num_experts_per_tok).min(cfg.num_experts);
            self.expert_cache.slot_count() >= max_uniq + 16
        };
        self.state_dsp_va != 0
            && self.model.can_batch_method16
            && cache_ok
            && q4p_batch_fits_l2(cfg, batch_len)
            && (self.model.restore_entries.is_empty() || self.snap_dsp_va != 0)
    }

    fn ensure_verify_bufs(&mut self) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let vocab = cfg.vocab_size;
        if self.verify_h_streams_b.len() < MAX_VERIFY_BATCH * hc_hs {
            self.verify_h_streams_b.resize(MAX_VERIFY_BATCH * hc_hs, 0.0f32);
            self.verify_aux_b.resize(MAX_VERIFY_BATCH * 128, 0.0f32);
            self.verify_mixed_b.resize(MAX_VERIFY_BATCH * hs, 0.0f32);
            self.verify_logits_batch.resize(MAX_VERIFY_BATCH * vocab, 0.0f32);
        }
        if let Some(ple) = &self.ple_state {
            self.verify_ple_snaps.ensure_for(ple);
        }
        if self.snap_ptr.is_null() && self.model.snap_step_stride > 0 {
            self.pause_step_link()?;
            let (ptr, size, rva) = try_alloc_snap_rpcmem(
                &self.model.rpc,
                self.model.dsp_handle,
                self.model.snap_step_stride,
            )?;
            self.snap_ptr = ptr;
            self.snap_size = size;
            self.snap_dsp_va = rva;
        }
        Ok(())
    }

    /// Batched speculative verification for Qwen4 MoE (`1..=4` tokens) on Hexagon v75 4-HVX!
    /// Reuses Method 16 expert-grouped Q2_G32 execution so draft tokens share one expert read,
    /// captures per-step DeltaNet (`conv_hist` + `s_state`) and PLE/Engram snapshots (`t = 0..B-2`),
    /// and computes all-token logits via batched Method 10 `lm_head`.
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        logits_out: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let b = tokens.len();
        if b < 1 || b > MAX_VERIFY_BATCH {
            return Err("Qwen4MoE forward_verify_batch expects 1..=4 tokens".into());
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let vocab = self.model.cfg.vocab_size;

        if b == 1 {
            self.forward_token(tokens[0], true)?;
            if logits_out.is_empty() {
                logits_out.push(vec![0.0f32; vocab]);
            }
            if logits_out[0].len() != vocab {
                logits_out[0].resize(vocab, 0.0f32);
            }
            logits_out[0].copy_from_slice(&self.logits);
            self.last_verify_batch = 1;
            return Ok(());
        }

        self.ensure_verify_bufs()?;
        if !self.can_speculative_verify(b) {
            return Err("Qwen4MoE speculative verify unsupported for current model/cache config".into());
        }

        let model = Arc::clone(&self.model);
        if verify_debug_enabled() {
            return self.forward_verify_batch_debug(&model, tokens, logits_out);
        }
        let stats_before = self.expert_cache.stats();
        let mut h_streams_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut aux_b = std::mem::take(&mut self.verify_aux_b);
        let mut routes = [Qwen4RouteOut::default(); MAX_VERIFY_BATCH];

        let run_res = self.run_method16_chunk(
            &model,
            tokens,
            pos0,
            true,
            true,
            &mut h_streams_b,
            &mut aux_b,
            &mut routes,
        );
        self.verify_h_streams_b = h_streams_b;
        self.verify_aux_b = aux_b;
        run_res?;

        self.compute_final_logits_batch(&model, b)?;

        if logits_out.len() < b {
            logits_out.resize_with(b, || vec![0.0f32; vocab]);
        }
        let mut running_h = self.logits_hash;
        for t in 0..b {
            if logits_out[t].len() != vocab {
                logits_out[t].resize(vocab, 0.0f32);
            }
            logits_out[t].copy_from_slice(&self.verify_logits_batch[t * vocab..(t + 1) * vocab]);
            if self.logits_hash_enabled && t < 4 {
                running_h = logits_hash_fold(running_h, &logits_out[t]);
                self.verify_hashes_after[t] = running_h;
            }
        }
        if self.logits_hash_enabled {
            self.verify_hashes_len = b.min(4);
        }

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
            eprintln!(
                "[aegon-qwen4-moe] verify B={} pos={} uniq_hits={} uniq_misses={} hit_rate={:.1}% pf_hit={} pf_waste={} slots={}",
                b,
                pos0,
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

    /// Commit `keep_tokens` (`1..=batch_len`) from the just-completed `forward_verify_batch`.
    /// - Rolls back `self.pos` (which also rolls back Full-Attention KV cache).
    /// - Restores `self.h_streams` and `self.logits` to token `keep_tokens - 1`.
    /// - When `keep_tokens == batch_len`: 0 ms NO-OP for DeltaNet and PLE state!
    /// - When `keep_tokens < batch_len`: restores PLE/Engram state from `verify_ple_snaps[keep_tokens - 1]`
    ///   and restores all DeltaNet `conv_hist` + `s_state` buffers on 4 HVX threads via DSP Method 18!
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
            if self.verify_logits_batch.len() >= (k_idx + 1) * vocab {
                self.logits
                    .copy_from_slice(&self.verify_logits_batch[k_idx * vocab..(k_idx + 1) * vocab]);
                self.logits_valid = true;
            }
        }
        if self.logits_hash_enabled && self.verify_hashes_len == batch_len && keep_tokens <= 4 {
            self.logits_hash = self.verify_hashes_after[keep_tokens - 1];
            self.logits_hash_steps += keep_tokens as u64;
            self.verify_hashes_len = 0;
        }
        self.last_verify_batch = 0;

        if keep_tokens == batch_len {
            return Ok(());
        }

        // 1. Roll back host-side PLE / Engram n-gram & dilated Conv1D ring state
        if let Some(ple) = &mut self.ple_state {
            self.verify_ple_snaps.restore_kept(keep_tokens, ple)?;
        }

        // 2. Roll back DSP-side DeltaNet conv_hist + s_state via Method 18 (chunked <= 64 entries)
        if !self.model.restore_entries.is_empty() {
            if self.state_dsp_va == 0 || self.snap_dsp_va == 0 {
                return Err("Qwen4MoE DeltaNet restore requires statically mapped DSP VA".into());
            }
            let slot_off = (keep_tokens - 1) * self.model.snap_step_stride;
            let snap_slot_va = (self.snap_dsp_va as u32) + slot_off as u32;
            let mut stats = [0u64; 2];
            for chunk in self.model.restore_entries.chunks(MAX_RESTORE_ENTRIES) {
                let mut desc = Qwen4RestoreDesc {
                    state_dsp_va: self.state_dsp_va as u32,
                    snap_slot_dsp_va: snap_slot_va,
                    num_entries: chunk.len() as u32,
                    _pad: 0,
                    entries: [Qwen4RestoreEntry::default(); MAX_RESTORE_ENTRIES],
                };
                for (i, &e) in chunk.iter().enumerate() {
                    desc.entries[i] = e;
                }
                let mut args = [
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&desc as *const Qwen4RestoreDesc as *mut Qwen4RestoreDesc).cast(),
                            n_len: std::mem::size_of::<Qwen4RestoreDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&stats),
                        },
                    },
                ];
                self.model
                    .rpc
                    .invoke(self.model.dsp_handle, 18, 1, 1, &mut args)?;
            }
        }
        Ok(())
    }

    /// Total statically-mapped `rpcmem` bytes currently held by this session + its model.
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
            .saturating_add(self.expert_cache.total_bytes() as u64)
            .saturating_add(step_link_bytes)
    }

    /// Between-turn headroom re-check (shrinks reclaimable T2 chunks under pressure; never frees
    /// T1 slabs per token; logs a warning if live `MemAvailable` remains below
    /// [`TURN_HEADROOM_MIN_BYTES`] or pinned exceeds cap).
    pub(super) fn recheck_turn_headroom(&self) {
        let pinned = self.pinned_bytes();
        let _ = self.expert_cache.check_t2_pressure_now(pinned);
        if let HeadroomStatus::Low {
            mem_available,
            pinned_bytes,
            margin_bytes,
            deficit_bytes,
            ..
        } = recheck_pinned_headroom(pinned, TURN_HEADROOM_MIN_BYTES)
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

    fn accepts_q8_state(&self) -> bool {
        self.model.kv_format == KvFormat::Q8G32
    }

    fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
        if self.model.kv_format != KvFormat::Q8G32 {
            return Ok(false);
        }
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
        export_qwen4_moe_state_q8_from_bytes(
            &self.model.state_layout,
            state_slice,
            self.ple_state.as_ref(),
            self.pos,
            logits,
            out,
        )?;
        Ok(true)
    }

    /// Export Hexagon `state_ptr` + host-side PLE state into canonical [`HandoffState`]:
    /// - Invokes FastRPC Method 6 `(n_in = 0, n_out = 1)` to flush DSP caches and invalidate CPU D-cache.
    /// - Converts FP32 slot-major KV (`kv_is_fp16 == 0u`) -> canonical FP16 head-major and copies
    ///   DeltaNet `conv`/`s` f32 + linearized PLE state + logits.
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

    /// Import canonical [`HandoffState`] into Hexagon `state_ptr` + host-side PLE state:
    /// - Converts canonical FP16 head-major KV -> Hexagon FP32 slot-major (`kv_is_fp16 == 0u`),
    ///   copies DeltaNet `conv`/`s` f32, restores linearized PLE state (`ring_pos = 0`).
    /// - Flushes CPU->DSP cache via Method 6 `(n_in = 1, n_out = 0)` (same path as `reset()`).
    /// - Invalidates any pending speculative verify state (`last_verify_batch = 0`).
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
        // The DSP must leave the mailbox before any memory it uses goes away.
        self.step_link = None;
        if let Some((ptr, dsp_va)) = self.step_link_mem.take() {
            self.model.rpc.unmap_static(dsp_va, size_of::<StepLinkMem>());
            self.model.rpc.free_rpcmem(ptr);
        }
        // Snapshot live stats before teardown drain so Drop doesn't distort counters.
        let st = self.expert_cache.stats();
        let tp_stats = self.expert_cache.two_pool_stats();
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
                    "[aegon-t2 dsp] hits={} misses={} ({:.1}%) demotions={} evictions={} resident={:.1} MiB (peak={:.1} MiB) chunks={} freed_pressure={} freed_trim={}",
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
                );
            } else {
                eprintln!("[aegon-t2 dsp] disabled");
            }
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
