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
        SessionInner::Gemma4Vulkan(_) | SessionInner::Qwen35Vulkan(_) => {
            let env_v = std::env::var("AEGON_SPEC_MAX_K").ok();
            parse_spec_max_k_str(env_v.as_deref())
        }
        _ => aegon_core::spec_policy::DEFAULT_MAX_DRAFT_K,
    }
}

pub struct AegonSession {
    pub(super) inner: SessionInner,
    pub(super) model_path: PathBuf,
    pub(super) num_threads: usize,
    pub(super) vision: Option<Arc<VisionRuntime>>,
    pub(super) vision_totals: VisionTotals,
    pub(super) sampler: Sampler,
    pub(super) active_backend: AegonBackend,
    pub(super) prefill_tokens: u32,
    pub(super) prefill_ms: f64,
    pub(super) decode_tokens: u32,
    pub(super) decode_ms: f64,
    pub(super) vtcm_bytes: u64,
    pub(super) last_token: Option<u32>,
    pub(super) last_hidden: Vec<f32>,
    pub(super) speculative_enabled: bool,
    pub(super) spec_max_k: usize,
    pub(super) drafter: NgramDrafter,
    pub(super) mtp_drafter: Option<MtpSessionDrafter>,
    pub(super) dspark_tap_layers: Vec<usize>,
    pub(super) dspark_paused_for_session: bool,
    pub(super) dspark_cpu_aux_start: usize,
    pub(super) dspark_cpu_aux_buf: Vec<f32>,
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

fn resolve_session_speculative(mode: AegonSpeculativeMode, engine_speculative: bool) -> bool {
    match mode {
        AegonSpeculativeMode::Default => engine_speculative,
        AegonSpeculativeMode::On => true,
        AegonSpeculativeMode::Off => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_create(
    model: *mut AegonModel,
    opts: *const AegonSessionOpts,
    out_session: *mut *mut AegonSession,
) -> AegonStatus {
    ffi_status_guard("aegon_session_create", AegonStatus::ErrBackend, || {
        unsafe { aegon_session_create_inner(model, opts, out_session) }
    })
}

unsafe fn aegon_session_create_inner(
    model: *mut AegonModel,
    opts: *const AegonSessionOpts,
    out_session: *mut *mut AegonSession,
) -> AegonStatus {
    if model.is_null() || out_session.is_null() {
        set_last_error("null argument to aegon_session_create");
        return AegonStatus::ErrInvalidArg;
    }
    let m = unsafe { &*model };
    let (max_ctx, temp, top_p, top_k, seed, spec_mode) = if opts.is_null() {
        (
            2048usize,
            0.0f32,
            0.95f32,
            64usize,
            0u64,
            AegonSpeculativeMode::Default,
        )
    } else {
        let o = unsafe { &*opts };
        let spec_mode = match AegonSpeculativeMode::try_from(o.speculative_mode) {
            Ok(m) => m,
            Err(()) => {
                set_last_error(format!(
                    "invalid speculative_mode value: {}",
                    o.speculative_mode
                ));
                return AegonStatus::ErrInvalidArg;
            }
        };
        (
            if o.max_context_len == 0 { 2048 } else { o.max_context_len as usize },
            o.temperature,
            o.top_p,
            o.top_k as usize,
            o.seed,
            spec_mode,
        )
    };
    let speculative_enabled = resolve_session_speculative(spec_mode, m.speculative_enabled);
    let max_ctx = match m.loaded_max_ctx {
        Some(model_ctx) => max_ctx.min(model_ctx),
        None => max_ctx,
    };

    let (inner, vtcm_bytes) = match &m.inner {
        ModelInner::Gemma4Cpu(cm) => (
            SessionInner::Gemma4Cpu(Gemma4CpuSession::new(Arc::clone(cm), max_ctx, m.num_threads)),
            0u64,
        ),
        ModelInner::Gemma4Hexagon(hm) => {
            let vtcm = hm.vtcm_bytes;
            match Gemma4HexagonSession::new(Arc::clone(hm), max_ctx, m.num_threads) {
                Ok(hs) => (SessionInner::Gemma4Hexagon(hs), vtcm),
                Err(e) => {
                    set_last_error(e);
                    return AegonStatus::ErrBackend;
                }
            }
        }
        ModelInner::Gemma4Vulkan(vm) => match Gemma4VulkanSession::new(Arc::clone(vm), max_ctx, m.num_threads) {
            Ok(vs) => (SessionInner::Gemma4Vulkan(vs), 0u64),
            Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
        },
        ModelInner::Gemma4Hybrid(slot) => {
            let effective_ctx = max_ctx;
            let vtcm = slot.decode.vtcm_bytes;
            let hex_sess = match Gemma4HexagonSession::new(Arc::clone(&slot.decode), effective_ctx, m.num_threads) {
                Ok(hs) => hs,
                Err(e) => { set_last_error(format!("hybrid hexagon session failed: {e}")); return AegonStatus::ErrBackend; }
            };
            let vk_sess = match slot.acquire_prefill() {
                Some(vm) => match Gemma4VulkanSession::new(vm, effective_ctx, m.num_threads) {
                    Ok(vs) => Some(vs),
                    Err(e) => { set_last_error(format!("hybrid vulkan session failed: {e}")); return AegonStatus::ErrBackend; }
                },
                None => None,
            };
            let hybrid = HybridSession::new(
                vk_sess,
                hex_sess,
                HybridConfig::from_env(),
                Some(slot.make_release_hook()),
            );
            (SessionInner::Gemma4Hybrid(hybrid), vtcm)
        }
        ModelInner::Gemma4StagedHybrid(hm) => {
            let effective_ctx = max_ctx;
            match Gemma4StagedHybridSession::new(
                Arc::clone(hm),
                effective_ctx,
                m.num_threads,
                StagedHybridConfig::from_env(),
            ) {
                Ok(hs) => {
                    let vtcm = hs.vtcm_bytes();
                    (SessionInner::Gemma4StagedHybrid(hs), vtcm)
                }
                Err(e) => {
                    set_last_error(format!("hybrid staged session failed: {e}"));
                    return AegonStatus::ErrBackend;
                }
            }
        }
        ModelInner::Qwen35Cpu(qm) => (
            SessionInner::Qwen35Cpu(Qwen35CpuSession::new(Arc::clone(qm), max_ctx, m.num_threads)),
            0u64,
        ),
        ModelInner::Qwen35Hexagon(qm) => {
            let vtcm = qm.vtcm_bytes;
            match Qwen35HexagonSession::new(Arc::clone(qm), max_ctx, m.num_threads) {
                Ok(qs) => (SessionInner::Qwen35Hexagon(qs), vtcm),
                Err(e) => {
                    set_last_error(e);
                    return AegonStatus::ErrBackend;
                }
            }
        }
        ModelInner::Qwen35Vulkan(qm) => match Qwen35VulkanSession::new(Arc::clone(qm), max_ctx) {
            Ok(qs) => (SessionInner::Qwen35Vulkan(qs), 0u64),
            Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
        },
        ModelInner::Qwen35Hybrid(slot) => {
            let effective_ctx = max_ctx;
            let vtcm = slot.decode.vtcm_bytes;
            let hex_sess = match Qwen35HexagonSession::new(Arc::clone(&slot.decode), effective_ctx, m.num_threads) {
                Ok(hs) => hs,
                Err(e) => { set_last_error(format!("hybrid hexagon session failed: {e}")); return AegonStatus::ErrBackend; }
            };
            let vk_sess = match slot.acquire_prefill() {
                Some(vm) => match Qwen35VulkanSession::new(vm, effective_ctx) {
                    Ok(vs) => Some(vs),
                    Err(e) => { set_last_error(format!("hybrid vulkan session failed: {e}")); return AegonStatus::ErrBackend; }
                },
                None => None,
            };
            let hybrid = HybridSession::new(
                vk_sess,
                hex_sess,
                HybridConfig::from_env(),
                Some(slot.make_release_hook()),
            );
            (SessionInner::Qwen35Hybrid(hybrid), vtcm)
        }
        ModelInner::Qwen35StagedHybrid(hm) => {
            let effective_ctx = max_ctx;
            match Qwen35StagedHybridSession::new(
                Arc::clone(hm),
                effective_ctx,
                m.num_threads,
                StagedHybridConfig::from_env(),
            ) {
                Ok(hs) => {
                    let vtcm = hs.vtcm_bytes();
                    (SessionInner::Qwen35StagedHybrid(hs), vtcm)
                }
                Err(e) => {
                    set_last_error(format!("hybrid staged session failed: {e}"));
                    return AegonStatus::ErrBackend;
                }
            }
        }
        ModelInner::Qwen4MoeCpu(qm) => (
            SessionInner::Qwen4MoeCpu(Qwen4MoeCpuSession::new(Arc::clone(qm), max_ctx, m.num_threads)),
            0u64,
        ),
        ModelInner::Qwen4MoeHexagon(qm) => {
            let vtcm = qm.vtcm_bytes;
            match Qwen4MoeHexagonSession::new_with_speculative(
                Arc::clone(qm),
                max_ctx,
                m.num_threads,
                speculative_enabled,
            ) {
                Ok(qs) => (SessionInner::Qwen4MoeHexagon(qs), vtcm),
                Err(e) => {
                    set_last_error(e);
                    return AegonStatus::ErrBackend;
                }
            }
        }
        ModelInner::Qwen4MoeVulkan(qm) => match Qwen4MoeVulkanSession::new_with_speculative(
            Arc::clone(qm),
            max_ctx,
            m.num_threads,
            speculative_enabled,
        ) {
            Ok(qs) => (SessionInner::Qwen4MoeVulkan(qs), 0u64),
            Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
        },
        ModelInner::Qwen4MoeHybrid(hm) => {
            let effective_ctx = max_ctx;
            let mut staged_cfg = StagedHybridConfig::from_env();
            staged_cfg.speculative = speculative_enabled;
            match Qwen4MoeHybridSession::new(
                Arc::clone(hm),
                effective_ctx,
                m.num_threads,
                staged_cfg,
            ) {
                Ok(hs) => {
                    let vtcm = hs.vtcm_bytes();
                    (SessionInner::Qwen4MoeHybrid(hs), vtcm)
                }
                Err(e) => {
                    set_last_error(format!("hybrid moe session failed: {e}"));
                    return AegonStatus::ErrBackend;
                }
            }
        }
        ModelInner::Dory2Cpu(dm) => (
            SessionInner::Dory2Cpu(Dory2CpuSession::new(Arc::clone(dm), max_ctx, m.num_threads)),
            0u64,
        ),
        ModelInner::Dory2Hexagon(dm) => {
            match Dory2HexagonSession::new(Arc::clone(dm), max_ctx, m.num_threads) {
                Ok(ds) => (SessionInner::Dory2Hexagon(ds), dm.vtcm_bytes()),
                Err(e) => {
                    set_last_error(e);
                    return AegonStatus::ErrBackend;
                }
            }
        }
        ModelInner::Dory2Vulkan(dm) => match Dory2VulkanSession::new(Arc::clone(dm), max_ctx) {
            Ok(ds) => (SessionInner::Dory2Vulkan(ds), 0u64),
            Err(e) => {
                set_last_error(e);
                return AegonStatus::ErrBackend;
            }
        },
    };

    let spec_max_k = session_spec_max_k(&inner);
    let cap = spec_max_k + 1;
    let sess = Box::new(AegonSession {
        inner,
        model_path: m.model_path.clone(),
        num_threads: m.num_threads,
        vision: m.vision.clone(),
        vision_totals: VisionTotals::default(),
        sampler: Sampler::new(temp, top_k, top_p, seed),
        active_backend: m.active_backend,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes,
        last_token: None,
        last_hidden: Vec::new(),
        speculative_enabled,
        spec_max_k,
        drafter: NgramDrafter::new(spec_max_k),
        mtp_drafter: None,
        dspark_tap_layers: Vec::new(),
        dspark_paused_for_session: false,
        dspark_cpu_aux_start: 0,
        dspark_cpu_aux_buf: Vec::new(),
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
    });
    unsafe { *out_session = Box::into_raw(sess) };
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_spec_stats(
    session: *const AegonSession,
    out_stats: *mut AegonSpecStats,
) -> AegonStatus {
    ffi_status_guard("aegon_session_get_spec_stats", AegonStatus::ErrBackend, || {
        if session.is_null() || out_stats.is_null() {
            return AegonStatus::ErrInvalidArg;
        }
        let s = unsafe { &*session };
        unsafe { *out_stats = s.spec_stats };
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
    ffi_status_guard("aegon_session_set_sampling", AegonStatus::ErrBackend, || {
        if session.is_null() {
            set_last_error("null session argument to aegon_session_set_sampling");
            return AegonStatus::ErrInvalidArg;
        }
        if !temperature.is_finite() {
            set_last_error(format!("non-finite temperature value: {temperature}"));
            return AegonStatus::ErrInvalidArg;
        }
        if !top_p.is_finite() {
            set_last_error(format!("non-finite top_p value: {top_p}"));
            return AegonStatus::ErrInvalidArg;
        }
        let s = unsafe { &mut *session };
        s.sampler = Sampler::new(temperature, top_k as usize, top_p, seed);
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_reset(session: *mut AegonSession) {
    ffi_void_guard("aegon_session_reset", || {
        if !session.is_null() {
            let s = unsafe { &mut *session };
            s.inner.reset();
            s.inner.yield_npu();
            s.vision_totals = VisionTotals::default();
            s.prefill_tokens = 0;
            s.prefill_ms = 0.0;
            s.decode_tokens = 0;
            s.decode_ms = 0.0;
            s.last_token = None;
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
            s.spec_policy.start_conversation();
            s.spec_stats = AegonSpecStats::default();
            s.pending_tokens.clear();
            s.test_step_idx = 0;
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_destroy(session: *mut AegonSession) {
    ffi_void_guard("aegon_session_destroy", || {
        if !session.is_null() {
            unsafe { drop(Box::from_raw(session)) };
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_max_context(session: *const AegonSession) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if session.is_null() {
            return 0;
        }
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
    ffi_status_guard("aegon_session_set_loops", AegonStatus::ErrBackend, || {
        if session.is_null() {
            set_last_error("null session argument to aegon_session_set_loops");
            return AegonStatus::ErrInvalidArg;
        }
        let kv_mode = match share_attention_cache {
            0 => Dory2KvMode::PerLoop,
            1 => Dory2KvMode::LastLoop,
            other => {
                set_last_error(format!(
                    "invalid share_attention_cache value {other} (expected 0 or 1)"
                ));
                return AegonStatus::ErrInvalidArg;
            }
        };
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
    ffi_status_guard("aegon_session_get_loops", AegonStatus::ErrBackend, || {
        if session.is_null() {
            set_last_error("null session argument to aegon_session_get_loops");
            return AegonStatus::ErrInvalidArg;
        }
        let s = unsafe { &*session };
        let (loops, max_loops) = s.inner.loops_info();
        if !out_loops.is_null() {
            unsafe { *out_loops = loops };
        }
        if !out_max_loops.is_null() {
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
    ffi_status_guard("aegon_session_get_stats", AegonStatus::ErrBackend, || {
        if session.is_null() || out_stats.is_null() {
            return AegonStatus::ErrInvalidArg;
        }
        let s = unsafe { &*session };
        unsafe {
            *out_stats = AegonStats {
                active_backend: s.active_backend,
                prefill_tokens: s.prefill_tokens,
                prefill_ms: s.prefill_ms,
                decode_tokens: s.decode_tokens,
                decode_ms: s.decode_ms,
                vtcm_bytes: s.inner.vtcm_bytes().unwrap_or(s.vtcm_bytes),
            };
        }
        AegonStatus::Ok
    })
}
