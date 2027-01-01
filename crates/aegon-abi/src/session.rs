use super::*;

#[inline]
pub(super) fn speculative_room_step_down(
    max_ctx: usize,
    pos: usize,
    max_k: usize,
    mut can_verify: impl FnMut(usize) -> bool,
) -> usize {
    let mut r = max_ctx.saturating_sub(pos + 1).min(max_k);
    while r >= 1 && !can_verify(1 + r) {
        r -= 1;
    }
    r
}

pub(super) fn parse_spec_max_k_str(val: Option<&str>) -> usize {
    val.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|k| k.clamp(1, aegon_core::spec_policy::MAX_DRAFT_K))
        .unwrap_or(aegon_core::spec_policy::DEFAULT_MAX_DRAFT_K)
}

pub(super) fn session_spec_max_k(inner: &SessionInner) -> usize {
    match inner {
        SessionInner::Gemma4Vulkan(_)
        | SessionInner::Qwen35Vulkan(_)
        | SessionInner::Qwen4MoeVulkan(_) => {
            let env_v = std::env::var("AEGON_SPEC_MAX_K").ok();
            parse_spec_max_k_str(env_v.as_deref())
        }
        _ => aegon_core::spec_policy::DEFAULT_MAX_DRAFT_K,
    }
}

pub struct AegonSession {
    pub(super) inner: SessionInner,
    pub(super) coord: Arc<EngineCoordinator>,
    pub(super) npu_wait_ms: u32,
    pub(super) model_path: PathBuf,
    pub(super) num_threads: usize,
    pub(super) vision: Option<Arc<VisionRuntime>>,
    pub(super) vision_totals: VisionTotals,
    pub(super) sampler: Sampler,
    pub(super) active_route: AegonRoute,
    pub(super) prefill_tokens: u32,
    pub(super) prefill_ms: f64,
    pub(super) decode_tokens: u32,
    pub(super) decode_ms: f64,
    pub(super) vtcm_bytes: u64,
    pub(super) last_token: Option<u32>,
    pub(super) last_token_emitted: bool,
    pub(super) last_hidden: Vec<f32>,
    pub(super) speculative_enabled: bool,
    pub(super) spec_max_k: usize,
    pub(super) drafter: NgramDrafter,
    pub(super) mtp_drafter: Option<MtpSessionDrafter>,
    pub(super) dspark_tap_layers: Vec<usize>,
    pub(super) dspark_paused_for_session: bool,
    pub(super) dspark_cpu_aux_start: usize,
    pub(super) dspark_cpu_aux_buf: Vec<f32>,
    pub(super) dflash_npu_aux_start: usize,
    pub(super) dflash_npu_aux_buf: Vec<f32>,
    pub(super) mtp_kv_slots: MtpKvSlots,
    pub(super) mtp_commit_tokens: Vec<u32>,
    pub(super) mtp_commit_hiddens: Vec<f32>,
    pub(super) qwen_pending_tokens: Vec<u32>,
    pub(super) qwen_pending_hiddens: Vec<f32>,
    pub(super) spec_policy: AdaptiveSpecPolicy,
    pub(super) spec_stats: AegonSpecStats,
    pub(super) pending_tokens: VecDeque<u32>,
    pub(super) draft_buf: Vec<u32>,
    pub(super) draft_conf_buf: Vec<f32>,
    pub(super) verify_batch_buf: Vec<u32>,
    pub(super) verify_logits_buf: Vec<Vec<f32>>,
    pub(super) verify_ids_buf: Vec<u32>,
    pub(super) test_hooks: Option<SpecTestHooks>,
    pub(super) test_step_idx: usize,
}

pub(super) fn resolve_engine_speculative(mode: AegonSpeculativeMode) -> bool {
    match mode {
        AegonSpeculativeMode::On => true,
        AegonSpeculativeMode::Off => false,
        AegonSpeculativeMode::Default => std::env::var("AEGON_SPECULATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true),
    }
}

pub(super) fn resolve_session_speculative(
    mode: AegonSpeculativeMode,
    engine_speculative: bool,
) -> bool {
    match mode {
        AegonSpeculativeMode::Default => engine_speculative,
        AegonSpeculativeMode::On => true,
        AegonSpeculativeMode::Off => false,
    }
}

pub(super) fn create_session_box(
    eng: &AegonEngine,
    opts: &AegonSessionOpts,
) -> Result<Box<AegonSession>, (AegonStatus, String)> {
    let spec_mode = AegonSpeculativeMode::try_from(opts.speculative_mode).map_err(|()| {
        (
            AegonStatus::ErrInvalidUse,
            format!("invalid speculative_mode value: {}", opts.speculative_mode),
        )
    })?;
    if !opts.temperature.is_finite() || !opts.top_p.is_finite() {
        return Err((
            AegonStatus::ErrInvalidUse,
            "non-finite sampling parameter in aegon_session_opts".into(),
        ));
    }
    let req_ctx = if opts.max_context_len == 0 {
        2048usize
    } else {
        opts.max_context_len as usize
    };
    let speculative_enabled = resolve_session_speculative(spec_mode, eng.speculative_enabled);
    let max_ctx = match eng.loaded_max_ctx {
        Some(model_ctx) => req_ctx.min(model_ctx),
        None => req_ctx,
    };

    let (inner, vtcm_bytes) = match &eng.model {
        ModelInner::Gemma4Cpu(cm) => (
            SessionInner::Gemma4Cpu(Gemma4CpuSession::new(
                Arc::clone(cm),
                max_ctx,
                eng.num_threads,
            )),
            0u64,
        ),
        ModelInner::Gemma4Hexagon(hm) => {
            let vtcm = hm.vtcm_bytes;
            let hs = Gemma4HexagonSession::new(Arc::clone(hm), max_ctx, eng.num_threads)
                .map_err(|e| (backend_err_status(&e), e))?;
            (SessionInner::Gemma4Hexagon(hs), vtcm)
        }
        ModelInner::Gemma4Vulkan(vm) => {
            let vs = Gemma4VulkanSession::new(Arc::clone(vm), max_ctx, eng.num_threads)
                .map_err(|e| (backend_err_status(&e), e))?;
            (SessionInner::Gemma4Vulkan(vs), 0u64)
        }
        ModelInner::Qwen35Cpu(qm) => (
            SessionInner::Qwen35Cpu(Qwen35CpuSession::new(
                Arc::clone(qm),
                max_ctx,
                eng.num_threads,
            )),
            0u64,
        ),
        ModelInner::Qwen35Hexagon(qm) => {
            let vtcm = qm.vtcm_bytes;
            let qs = Qwen35HexagonSession::new(Arc::clone(qm), max_ctx, eng.num_threads)
                .map_err(|e| (backend_err_status(&e), e))?;
            (SessionInner::Qwen35Hexagon(qs), vtcm)
        }
        ModelInner::Qwen35Vulkan(qm) => {
            let qs = Qwen35VulkanSession::new(Arc::clone(qm), max_ctx)
                .map_err(|e| (backend_err_status(&e), e))?;
            (SessionInner::Qwen35Vulkan(qs), 0u64)
        }
        ModelInner::Qwen4MoeCpu(qm) => (
            SessionInner::Qwen4MoeCpu(Qwen4MoeCpuSession::new(
                Arc::clone(qm),
                max_ctx,
                eng.num_threads,
            )),
            0u64,
        ),
        ModelInner::Qwen4MoeHexagon(qm) => {
            let vtcm = qm.vtcm_bytes;
            let qs = Qwen4MoeHexagonSession::new_with_speculative(
                Arc::clone(qm),
                max_ctx,
                eng.num_threads,
                speculative_enabled,
            )
            .map_err(|e| (backend_err_status(&e), e))?;
            (SessionInner::Qwen4MoeHexagon(qs), vtcm)
        }
        ModelInner::Qwen4MoeVulkan(qm) => {
            let qs = Qwen4MoeVulkanSession::new_with_speculative(
                Arc::clone(qm),
                max_ctx,
                eng.num_threads,
                speculative_enabled,
            )
            .map_err(|e| (backend_err_status(&e), e))?;
            (SessionInner::Qwen4MoeVulkan(qs), 0u64)
        }
        ModelInner::Dory2Cpu(dm) => (
            SessionInner::Dory2Cpu(Dory2CpuSession::new(
                Arc::clone(dm),
                max_ctx,
                eng.num_threads,
            )),
            0u64,
        ),
        ModelInner::Dory2Hexagon(dm) => {
            let ds = Dory2HexagonSession::new(Arc::clone(dm), max_ctx, eng.num_threads)
                .map_err(|e| (backend_err_status(&e), e))?;
            (SessionInner::Dory2Hexagon(ds), dm.vtcm_bytes())
        }
        ModelInner::Dory2Vulkan(dm) => {
            let ds = Dory2VulkanSession::new(Arc::clone(dm), max_ctx)
                .map_err(|e| (backend_err_status(&e), e))?;
            (SessionInner::Dory2Vulkan(ds), 0u64)
        }
    };

    let spec_max_k = session_spec_max_k(&inner);
    let cap = spec_max_k + 1;
    Ok(Box::new(AegonSession {
        inner,
        coord: Arc::clone(&eng.coord),
        npu_wait_ms: eng.npu_wait_ms,
        model_path: eng.model_path.clone(),
        num_threads: eng.num_threads,
        vision: eng.vision.clone(),
        vision_totals: VisionTotals::default(),
        sampler: Sampler::new(opts.temperature, opts.top_k as usize, opts.top_p, opts.seed),
        active_route: eng.coord.route(),
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes,
        last_token: None,
        last_token_emitted: false,
        last_hidden: Vec::new(),
        speculative_enabled,
        spec_max_k,
        drafter: NgramDrafter::new(spec_max_k),
        mtp_drafter: None,
        dspark_tap_layers: Vec::new(),
        dspark_paused_for_session: false,
        dspark_cpu_aux_start: 0,
        dspark_cpu_aux_buf: Vec::new(),
        dflash_npu_aux_start: 0,
        dflash_npu_aux_buf: Vec::new(),
        mtp_kv_slots: MtpKvSlots::default(),
        mtp_commit_tokens: Vec::with_capacity(cap),
        mtp_commit_hiddens: Vec::new(),
        qwen_pending_tokens: Vec::new(),
        qwen_pending_hiddens: Vec::new(),
        spec_policy: AdaptiveSpecPolicy::with_max_k(spec_max_k),
        spec_stats: AegonSpecStats::default(),
        pending_tokens: VecDeque::with_capacity(cap.max(8)),
        draft_buf: Vec::with_capacity(cap),
        draft_conf_buf: Vec::with_capacity(cap),
        verify_batch_buf: Vec::with_capacity(cap),
        verify_logits_buf: Vec::new(),
        verify_ids_buf: Vec::with_capacity(cap),
        test_hooks: None,
        test_step_idx: 0,
    }))
}

pub(super) fn reset_session_inner(s: &mut AegonSession) {
    s.inner.reset();
    s.inner.yield_npu();
    s.vision_totals = VisionTotals::default();
    s.prefill_tokens = 0;
    s.prefill_ms = 0.0;
    s.decode_tokens = 0;
    s.decode_ms = 0.0;
    s.last_token = None;
    s.last_token_emitted = false;
    s.last_hidden.clear();
    s.qwen_pending_tokens.clear();
    s.qwen_pending_hiddens.clear();
    s.drafter.reset();
    if let Some(d) = &mut s.mtp_drafter {
        d.reset();
    }
    if s.dspark_paused_for_session {
        s.dspark_paused_for_session = false;
        if !s.dspark_tap_layers.is_empty() {
            let _ = s.inner.set_aux_hidden_layers(&s.dspark_tap_layers);
        }
    }
    s.dspark_cpu_aux_start = 0;
    s.dspark_cpu_aux_buf.clear();
    s.dflash_npu_aux_start = 0;
    s.dflash_npu_aux_buf.clear();
    s.spec_policy.start_conversation();
    s.spec_stats = AegonSpecStats::default();
    s.pending_tokens.clear();
    s.test_step_idx = 0;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_create(
    engine: *mut AegonEngine,
    opts: *const AegonSessionOpts,
    out_session: *mut *mut AegonSession,
) -> AegonStatus {
    ffi_status_guard("aegon_session_create", AegonStatus::ErrInternal, || {
        if !out_session.is_null() {
            // SAFETY: `out_session` is non-null.
            unsafe { *out_session = std::ptr::null_mut() };
        }
        if engine.is_null() || out_session.is_null() {
            set_last_error("null argument to aegon_session_create");
            return AegonStatus::ErrInvalidUse;
        }
        let parsed = if opts.is_null() {
            AegonSessionOpts::default()
        } else {
            // SAFETY: `opts` is non-null and starts with `struct_size`.
            match unsafe { read_versioned_struct(opts) } {
                Ok(v) => v,
                Err(msg) => {
                    set_last_error(format!("invalid aegon_session_opts: {msg}"));
                    return AegonStatus::ErrInvalidUse;
                }
            }
        };
        // SAFETY: `engine` is non-null.
        let eng = unsafe { &*engine };
        match create_session_box(eng, &parsed) {
            Ok(sess) => {
                // SAFETY: `out_session` is non-null.
                unsafe { *out_session = Box::into_raw(sess) };
                AegonStatus::Ok
            }
            Err((st, msg)) => {
                set_last_error(msg);
                st
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_spec_stats(
    session: *const AegonSession,
    out_stats: *mut AegonSpecStats,
) -> AegonStatus {
    ffi_status_guard("aegon_session_get_spec_stats", AegonStatus::ErrInternal, || {
        if session.is_null() || out_stats.is_null() {
            set_last_error("null argument to aegon_session_get_spec_stats");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `session` and `out_stats` are non-null.
        let s = unsafe { &*session };
        // SAFETY: `out_stats` starts with `struct_size`.
        let caller_size = unsafe { *out_stats.cast::<usize>() };
        // SAFETY: `out_stats` is valid for `caller_size` (or full struct if 0).
        unsafe { write_versioned_struct(out_stats, caller_size, s.spec_stats) };
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_set_sampling(
    session: *mut AegonSession,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: u64,
) -> AegonStatus {
    ffi_status_guard("aegon_session_set_sampling", AegonStatus::ErrInternal, || {
        if session.is_null() {
            set_last_error("null session argument to aegon_session_set_sampling");
            return AegonStatus::ErrInvalidUse;
        }
        if !temperature.is_finite() {
            set_last_error(format!("non-finite temperature value: {temperature}"));
            return AegonStatus::ErrInvalidUse;
        }
        if !top_p.is_finite() {
            set_last_error(format!("non-finite top_p value: {top_p}"));
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `session` is non-null.
        let s = unsafe { &mut *session };
        s.sampler = Sampler::new(temperature, top_k as usize, top_p, seed);
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_reset(session: *mut AegonSession) {
    ffi_void_guard("aegon_session_reset", || {
        if !session.is_null() {
            // SAFETY: `session` is non-null.
            reset_session_inner(unsafe { &mut *session });
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_destroy(session: *mut AegonSession) {
    ffi_void_guard("aegon_session_destroy", || {
        if !session.is_null() {
            // SAFETY: `session` was allocated by `aegon_session_create`.
            let mut boxed = unsafe { Box::from_raw(session) };
            let _ = boxed.inner.pause_dsp_step_link();
            drop(boxed);
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_max_context(session: *const AegonSession) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if session.is_null() {
            return 0;
        }
        // SAFETY: `session` is non-null.
        let s = unsafe { &*session };
        s.inner.max_ctx().min(u32::MAX as usize) as u32
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_set_loops(
    session: *mut AegonSession,
    loops: u32,
    share_attention_cache: i32,
) -> AegonStatus {
    ffi_status_guard("aegon_session_set_loops", AegonStatus::ErrInternal, || {
        if session.is_null() {
            set_last_error("null session argument to aegon_session_set_loops");
            return AegonStatus::ErrInvalidUse;
        }
        let kv_mode = match share_attention_cache {
            0 => Dory2KvMode::PerLoop,
            1 => Dory2KvMode::LastLoop,
            other => {
                set_last_error(format!(
                    "invalid share_attention_cache value {other} (expected 0 or 1)"
                ));
                return AegonStatus::ErrInvalidUse;
            }
        };
        // SAFETY: `session` is non-null.
        let s = unsafe { &mut *session };
        match s.inner.set_loops(loops as usize, kv_mode) {
            Ok(()) => AegonStatus::Ok,
            Err((status, msg)) => {
                set_last_error(msg);
                status
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_loops(
    session: *const AegonSession,
    out_loops: *mut u32,
    out_max_loops: *mut u32,
) -> AegonStatus {
    ffi_status_guard("aegon_session_get_loops", AegonStatus::ErrInternal, || {
        if session.is_null() {
            set_last_error("null session argument to aegon_session_get_loops");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `session` is non-null.
        let s = unsafe { &*session };
        let (loops, max_loops) = s.inner.loops_info();
        if !out_loops.is_null() {
            // SAFETY: `out_loops` is non-null.
            unsafe { *out_loops = loops };
        }
        if !out_max_loops.is_null() {
            // SAFETY: `out_max_loops` is non-null.
            unsafe { *out_max_loops = max_loops };
        }
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_stats(
    session: *const AegonSession,
    out_stats: *mut AegonStats,
) -> AegonStatus {
    ffi_status_guard("aegon_session_get_stats", AegonStatus::ErrInternal, || {
        if session.is_null() || out_stats.is_null() {
            set_last_error("null argument to aegon_session_get_stats");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `session` and `out_stats` are non-null.
        let s = unsafe { &*session };
        // SAFETY: `out_stats` starts with `struct_size`.
        let caller_size = unsafe { *out_stats.cast::<usize>() };
        let stats = AegonStats {
            struct_size: std::mem::size_of::<AegonStats>(),
            route: s.active_route,
            prefill_tokens: s.prefill_tokens,
            prefill_ms: s.prefill_ms,
            decode_tokens: s.decode_tokens,
            decode_ms: s.decode_ms,
            vtcm_bytes: s.vtcm_bytes,
        };
        // SAFETY: `out_stats` points to caller buffer.
        unsafe { write_versioned_struct(out_stats, caller_size, stats) };
        AegonStatus::Ok
    })
}

// SAFETY: caller must pass a valid non-null `AegonSession` pointer exclusively owned for this call.
pub unsafe fn session_wait_prewarm(
    session: *mut AegonSession,
) -> Option<aegon_core::moe_ram_tier::PrewarmStats> {
    if session.is_null() {
        return None;
    }
    // SAFETY: `session` is non-null and exclusively borrowed per caller contract.
    let s = unsafe { &mut *session };
    s.inner.wait_prewarm_done()
}

// SAFETY: caller must pass a valid non-null `AegonSession` pointer for the duration of this call.
pub unsafe fn session_prewarm_wait_pending(session: *const AegonSession) -> bool {
    if session.is_null() {
        return false;
    }
    // SAFETY: `session` is non-null and readable for the duration of this call.
    let s = unsafe { &*session };
    s.inner.prewarm_wait_pending()
}
