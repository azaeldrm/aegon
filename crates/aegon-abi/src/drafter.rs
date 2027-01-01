use super::*;
use aegon_core::dflash::{DFlashConfig, DFlashLoader};
use aegon_cpu::dflash::{DFlashCpuDrafter, DFlashQuantFormat};
use aegon_hexagon::dflash_dsp::{
    DFlashHexagonConfig, DFlashHexagonDrafter, estimate_dflash_dsp_memory,
};
use aegon_vulkan::{DFlashGpuQuant, DFlashTargetGpu, DFlashVulkanDrafter};

pub(super) enum MtpSessionDrafter {
    Gemma4(Box<FastGemma4MtpDrafter>),
    Gemma4Gpu(Box<Gemma4MtpVulkanDrafter>),
    Gemma4Npu(Box<Gemma4MtpDspDrafter>),
    Qwen35(Box<FastQwen35MtpDrafter>),
    Qwen35Gpu(Box<Qwen35MtpVulkanDrafter>),
    Qwen35Npu(Box<Qwen35MtpDspDrafter>),
    DSpark(Box<DSparkCpuDrafter>),
    DSparkGpu(Box<DSparkVulkanDrafter>),
    DSparkNpu(Box<DSparkHexagonDrafter>),
    DFlash(Box<DFlashCpuDrafter>),
    DFlashGpu(Box<DFlashVulkanDrafter>),
    DFlashNpu(Box<DFlashHexagonDrafter>),
}

impl MtpSessionDrafter {
    pub(super) fn reset(&mut self) {
        match self {
            MtpSessionDrafter::Gemma4(d) => d.reset(),
            MtpSessionDrafter::Gemma4Gpu(d) => d.reset(),
            MtpSessionDrafter::Gemma4Npu(d) => d.reset(),
            MtpSessionDrafter::Qwen35(d) => d.reset(),
            MtpSessionDrafter::Qwen35Gpu(d) => d.reset(),
            MtpSessionDrafter::Qwen35Npu(d) => d.reset(),
            MtpSessionDrafter::DSpark(d) => d.reset(),
            MtpSessionDrafter::DSparkGpu(d) => d.reset(),
            MtpSessionDrafter::DSparkNpu(d) => d.reset(),
            MtpSessionDrafter::DFlash(d) => d.reset(),
            MtpSessionDrafter::DFlashGpu(d) => d.reset(),
            MtpSessionDrafter::DFlashNpu(d) => d.reset(),
        }
    }
    pub(super) fn draft_with_session(
        &mut self,
        inner: &SessionInner,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        match self {
            MtpSessionDrafter::Gemma4(d) => {
                d.draft(last_token, last_hidden, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::Gemma4Gpu(d) => match inner {
                SessionInner::Gemma4Vulkan(vk_sess) => {
                    debug_assert_eq!(d.kv_len(), vk_sess.pos);
                    d.draft_with_kv(
                        last_token,
                        last_hidden,
                        k_max,
                        vk_sess.kv_buf(),
                        vk_sess.pos,
                        out_tokens,
                        out_confidence,
                    )
                }
                _ => Err("Gemma4MtpVulkanDrafter requires Gemma4VulkanSession".into()),
            },
            MtpSessionDrafter::Gemma4Npu(d) => match inner {
                SessionInner::Gemma4Hexagon(hex_sess) => {
                    debug_assert_eq!(d.kv_len(), hex_sess.pos);
                    d.draft_with_session(
                        hex_sess,
                        last_token,
                        last_hidden,
                        k_max,
                        out_tokens,
                        out_confidence,
                    )
                }
                _ => Err("Gemma4MtpDspDrafter requires Gemma4Hexagon session".into()),
            },
            MtpSessionDrafter::Qwen35(d) => {
                d.draft(last_token, last_hidden, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::Qwen35Gpu(d) => {
                d.draft(last_token, last_hidden, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::Qwen35Npu(d) => {
                d.draft(last_token, last_hidden, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::DSpark(d) => {
                d.draft(last_token, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::DSparkGpu(d) => {
                d.draft(last_token, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::DSparkNpu(d) => {
                d.draft(last_token, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::DFlash(d) => {
                d.draft(last_token, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::DFlashGpu(d) => {
                d.draft(last_token, k_max, out_tokens, out_confidence)
            }
            MtpSessionDrafter::DFlashNpu(d) => {
                d.draft(last_token, k_max, out_tokens, out_confidence)
            }
        }
    }
    pub(super) fn is_qwen35(&self) -> bool {
        matches!(
            self,
            MtpSessionDrafter::Qwen35(_)
                | MtpSessionDrafter::Qwen35Gpu(_)
                | MtpSessionDrafter::Qwen35Npu(_)
        )
    }
    #[cfg(test)]
    pub(super) fn is_dspark(&self) -> bool {
        matches!(
            self,
            MtpSessionDrafter::DSpark(_)
                | MtpSessionDrafter::DSparkGpu(_)
                | MtpSessionDrafter::DSparkNpu(_)
        )
    }
    #[cfg(test)]
    pub(super) fn is_dflash(&self) -> bool {
        matches!(
            self,
            MtpSessionDrafter::DFlash(_)
                | MtpSessionDrafter::DFlashGpu(_)
                | MtpSessionDrafter::DFlashNpu(_)
        )
    }
    pub(super) fn uses_aux_taps(&self) -> bool {
        matches!(
            self,
            MtpSessionDrafter::DSpark(_)
                | MtpSessionDrafter::DSparkGpu(_)
                | MtpSessionDrafter::DSparkNpu(_)
                | MtpSessionDrafter::DFlash(_)
                | MtpSessionDrafter::DFlashGpu(_)
                | MtpSessionDrafter::DFlashNpu(_)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MtpDevicePref {
    Auto,
    Cpu,
    Gpu,
    Npu,
}

pub(super) fn parse_mtp_device_pref(val: Option<&str>) -> MtpDevicePref {
    match val {
        None => MtpDevicePref::Auto,
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" => MtpDevicePref::Auto,
            "cpu" => MtpDevicePref::Cpu,
            "gpu" => MtpDevicePref::Gpu,
            "npu" => MtpDevicePref::Npu,
            other => {
                eprintln!(
                    "aegon: unrecognized AEGON_MTP_DEVICE='{other}' (expected 'cpu', 'gpu', or 'npu'); using CPU drafter"
                );
                MtpDevicePref::Cpu
            }
        },
    }
}

fn mtp_device_pref() -> MtpDevicePref {
    let v = std::env::var("AEGON_MTP_DEVICE").ok();
    parse_mtp_device_pref(v.as_deref())
}

fn mtp_prefer_gpu() -> bool {
    matches!(mtp_device_pref(), MtpDevicePref::Auto | MtpDevicePref::Gpu)
}

fn default_mtp_threads(num_threads: usize) -> usize {
    if num_threads > 0 {
        return num_threads;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(target_arch = "aarch64")]
    {
        avail.clamp(1, 3)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        avail.clamp(1, 8)
    }
}

fn warm_up_drafter(drafter: &mut impl MtpDrafter, hidden_size: usize) {
    let (mut toks, mut conf) = (Vec::new(), Vec::new());
    let _ = drafter.draft(0, &vec![0.0f32; hidden_size], 1, &mut toks, &mut conf);
    drafter.reset();
}

fn detach_draft_model(s: &mut AegonSession) -> Result<(), String> {
    s.inner.pause_dsp_step_link()?;
    s.mtp_drafter = None;
    s.dspark_tap_layers.clear();
    s.dspark_paused_for_session = false;
    s.dspark_cpu_aux_start = 0;
    s.dspark_cpu_aux_buf.clear();
    s.dflash_npu_aux_start = 0;
    s.dflash_npu_aux_buf.clear();
    s.dflash_npu_aux_buf.shrink_to_fit();
    s.inner.set_prefill_hidden_window(0);
    s.inner.set_aux_host_readback(true);
    let _ = s.inner.set_aux_hidden_layers(&[]);
    s.inner.restore_drafter_va();
    let base_k = session_spec_max_k(&s.inner);
    s.spec_max_k = base_k;
    s.drafter = NgramDrafter::new(base_k);
    s.spec_policy.reconfigure(base_k, DraftCostModel::PerToken);
    s.last_hidden.clear();
    s.qwen_pending_tokens.clear();
    s.qwen_pending_hiddens.clear();
    Ok(())
}

fn configure_per_token_mtp(s: &mut AegonSession) {
    s.dspark_tap_layers.clear();
    s.dspark_paused_for_session = false;
    s.dspark_cpu_aux_start = 0;
    s.dspark_cpu_aux_buf.clear();
    s.dflash_npu_aux_start = 0;
    s.dflash_npu_aux_buf.clear();
    s.dflash_npu_aux_buf.shrink_to_fit();
    s.inner.set_aux_host_readback(true);
    let _ = s.inner.set_aux_hidden_layers(&[]);
    s.inner.restore_drafter_va();
    let base_k = session_spec_max_k(&s.inner);
    s.spec_max_k = base_k;
    s.drafter = NgramDrafter::new(base_k);
    s.spec_policy.reconfigure(base_k, DraftCostModel::PerToken);
    s.last_hidden.clear();
    s.qwen_pending_tokens.clear();
    s.qwen_pending_hiddens.clear();
}

fn attach_dflash_draft_model(
    s: &mut AegonSession,
    dir: &Path,
    dcfg: &DFlashConfig,
    tap_layers: Vec<usize>,
    max_ctx: usize,
    mtp_threads: usize,
) -> Result<(), (AegonStatus, String)> {
    let st_path = dir.join("model.safetensors");
    if !st_path.is_file() {
        return Err((
            AegonStatus::ErrModelInvalid,
            format!(
                "DFlash draft model '{}' is missing model.safetensors",
                dir.display()
            ),
        ));
    }
    if !s.speculative_enabled {
        detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
        return Ok(());
    }
    if !s.inner.supports_aux_hidden() {
        return Err((
            AegonStatus::ErrHardwareFailed,
            format!(
                "DFlash draft model '{}' requires a target backend with aux-hidden tap support",
                dir.display()
            ),
        ));
    }
    let loader = DFlashLoader::open(dir).map_err(|e| {
        (
            AegonStatus::ErrModelInvalid,
            format!("DFlash draft model '{}': {e}", dir.display()),
        )
    })?;

    let cap_k = dcfg.max_draft_tokens().min(MAX_DRAFT_K);
    let max_wanted = match std::env::var("AEGON_SPEC_MAX_K").ok() {
        Some(v) => parse_spec_max_k_str(Some(&v)),
        None => cap_k,
    }
    .min(cap_k)
    .min(MAX_DRAFT_K);

    let dev_pref = mtp_device_pref();
    if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Gpu) {
        let gpu_target = match &s.inner {
            SessionInner::Qwen35Vulkan(vk_sess) => {
                Some(DFlashTargetGpu::from_qwen35(Arc::clone(&vk_sess.model)))
            }
            SessionInner::Qwen4MoeVulkan(vk_sess) => {
                Some(DFlashTargetGpu::from_qwen4_moe(Arc::clone(&vk_sess.model)))
            }
            _ => None,
        };
        if let Some(target_gpu) = gpu_target {
            detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
            let mut eff_max_k = max_wanted;
            while eff_max_k > 1 && !s.inner.can_speculative_verify(1 + eff_max_k) {
                eff_max_k -= 1;
            }
            let gpu_fmt = DFlashGpuQuant::from_env_or(DFlashVulkanDrafter::RECOMMENDED_QUANT);
            match DFlashVulkanDrafter::from_loader(
                &loader,
                target_gpu,
                gpu_fmt,
                max_ctx,
                mtp_threads,
            ) {
                Ok(mut gpu_d) => {
                    let (mut warm_t, mut warm_c) = (Vec::new(), Vec::new());
                    let _ = gpu_d.draft(0, 1, &mut warm_t, &mut warm_c);
                    gpu_d.reset();

                    s.inner.set_prefill_hidden_window(0);
                    s.inner.set_aux_host_readback(false);
                    s.inner.set_aux_hidden_layers(&tap_layers).map_err(|e| {
                        (
                            AegonStatus::ErrHardwareFailed,
                            format!("DFlash draft model '{}': {e}", dir.display()),
                        )
                    })?;

                    s.spec_max_k = eff_max_k;
                    s.drafter = NgramDrafter::new(eff_max_k);
                    s.spec_policy
                        .reconfigure(eff_max_k, DraftCostModel::FixedPass);
                    s.spec_policy.set_cold_start_guard(true);
                    s.dspark_tap_layers = tap_layers;
                    s.dspark_paused_for_session = false;
                    s.mtp_drafter = Some(MtpSessionDrafter::DFlashGpu(Box::new(gpu_d)));
                    return Ok(());
                }
                Err(e) => {
                    if dev_pref == MtpDevicePref::Gpu {
                        return Err((
                            AegonStatus::ErrHardwareFailed,
                            format!(
                                "GPU DFlash draft load failed for '{}': {e}",
                                dir.display()
                            ),
                        ));
                    }
                    eprintln!(
                        "aegon: GPU DFlash draft load failed for '{}' ({e}), falling back to CPU",
                        dir.display()
                    );
                }
            }
        }
    }

    if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Npu) {
        enum DFlashHexTargetKind {
            Qwen35(Arc<Qwen35HexagonModel>),
            Qwen4Moe(Arc<Qwen4MoeHexagonModel>),
        }
        let hex_target = match &s.inner {
            SessionInner::Qwen35Hexagon(hex_sess) => {
                Some(DFlashHexTargetKind::Qwen35(Arc::clone(&hex_sess.model)))
            }
            SessionInner::Qwen4MoeHexagon(hex_sess) => {
                Some(DFlashHexTargetKind::Qwen4Moe(Arc::clone(&hex_sess.model)))
            }
            _ => None,
        };
        if let Some(target_kind) = hex_target {
            detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
            let npu_res: Result<DFlashHexagonDrafter, String> = (|| {
                let dsp_cfg = DFlashHexagonConfig::default();
                let has_own_lm_head = loader.has_draft_lm_head();
                let has_d2t_mask = loader.draft_to_target().is_some() && !has_own_lm_head;
                let mem = estimate_dflash_dsp_memory(
                    dcfg,
                    has_own_lm_head,
                    has_d2t_mask,
                    dsp_cfg.kv_window_override,
                    dsp_cfg.kv_q8,
                )?;
                s.inner.pause_dsp_step_link()?;
                s.inner.reserve_va_for_drafter(mem.total_dsp_va_bytes)?;
                let loaded = match target_kind {
                    DFlashHexTargetKind::Qwen35(hex_model) => {
                        DFlashHexagonDrafter::load_for_target(dir, hex_model, dsp_cfg, mtp_threads)
                    }
                    DFlashHexTargetKind::Qwen4Moe(hex_model) => {
                        DFlashHexagonDrafter::load_for_qwen4(dir, hex_model, dsp_cfg, mtp_threads)
                    }
                };
                match loaded {
                    Ok(d) => Ok(d),
                    Err(e) => {
                        s.inner.restore_drafter_va();
                        Err(e)
                    }
                }
            })();
            match npu_res {
                Ok(mut npu_d) => {
                    npu_d.set_prefers_device_prefill(true);
                    if let Err(e) = s.inner.pause_dsp_step_link() {
                        drop(npu_d);
                        s.inner.restore_drafter_va();
                        return Err((
                            AegonStatus::ErrHardwareFailed,
                            format!(
                                "DFlash draft model '{}' step-link pause failed: {e}",
                                dir.display()
                            ),
                        ));
                    }
                    let (mut warm_t, mut warm_c) = (Vec::new(), Vec::new());
                    let _ = npu_d.draft(0, 1, &mut warm_t, &mut warm_c);
                    npu_d.reset();

                    s.inner.set_prefill_hidden_window(0);
                    s.inner.set_aux_host_readback(false);
                    if let Err(e) = s.inner.set_aux_hidden_layers(&tap_layers) {
                        let pause_err = s.inner.pause_dsp_step_link().err();
                        drop(npu_d);
                        s.inner.restore_drafter_va();
                        let msg = match pause_err {
                            Some(pe) => format!(
                                "DFlash draft model '{}': {e}; step-link pause failed: {pe}",
                                dir.display()
                            ),
                            None => format!("DFlash draft model '{}': {e}", dir.display()),
                        };
                        return Err((AegonStatus::ErrHardwareFailed, msg));
                    }

                    let mut npu_eff_max_k = max_wanted;
                    while npu_eff_max_k > 1 && !s.inner.can_speculative_verify(1 + npu_eff_max_k) {
                        npu_eff_max_k -= 1;
                    }

                    s.spec_max_k = npu_eff_max_k;
                    s.drafter = NgramDrafter::new(npu_eff_max_k);
                    s.spec_policy
                        .reconfigure(npu_eff_max_k, DraftCostModel::FixedPass);
                    s.spec_policy.set_cold_start_guard(true);
                    s.dspark_tap_layers = tap_layers;
                    s.dspark_paused_for_session = false;
                    s.mtp_drafter = Some(MtpSessionDrafter::DFlashNpu(Box::new(npu_d)));
                    return Ok(());
                }
                Err(e) => {
                    if dev_pref == MtpDevicePref::Npu {
                        return Err((
                            AegonStatus::ErrHardwareFailed,
                            format!(
                                "NPU DFlash draft load failed for '{}': {e}",
                                dir.display()
                            ),
                        ));
                    }
                    eprintln!(
                        "aegon: NPU DFlash draft load failed for '{}' ({e}), falling back to CPU",
                        dir.display()
                    );
                }
            }
        }
    }

    let ws = WeightSource::open(&s.model_path).map_err(|e| {
        (
            AegonStatus::ErrModelInvalid,
            format!("DFlash draft model '{}': {e}", dir.display()),
        )
    })?;
    let target_head = DSparkTargetHead::from_weight_source(ws);
    let fmt = DFlashQuantFormat::from_env_or(DFlashCpuDrafter::RECOMMENDED_QUANT);
    let mut drafter = DFlashCpuDrafter::from_loader(&loader, target_head, fmt, max_ctx, mtp_threads)
        .map_err(|e| {
            (
                AegonStatus::ErrModelInvalid,
                format!("DFlash draft model '{}': {e}", dir.display()),
            )
        })?;

    let (mut warm_t, mut warm_c) = (Vec::new(), Vec::new());
    let _ = drafter.draft(0, 1, &mut warm_t, &mut warm_c);
    drafter.reset();

    s.mtp_drafter = None;
    s.dspark_cpu_aux_start = 0;
    s.dspark_cpu_aux_buf.clear();
    s.dflash_npu_aux_start = 0;
    s.dflash_npu_aux_buf.clear();
    s.dflash_npu_aux_buf.shrink_to_fit();
    s.inner.restore_drafter_va();
    let mut eff_max_k = max_wanted;
    while eff_max_k > 1 && !s.inner.can_speculative_verify(1 + eff_max_k) {
        eff_max_k -= 1;
    }
    s.inner.set_prefill_hidden_window(0);
    s.inner.set_aux_host_readback(true);
    s.inner.set_aux_hidden_layers(&tap_layers).map_err(|e| {
        (
            AegonStatus::ErrHardwareFailed,
            format!("DFlash draft model '{}': {e}", dir.display()),
        )
    })?;

    s.spec_max_k = eff_max_k;
    s.drafter = NgramDrafter::new(eff_max_k);
    s.spec_policy
        .reconfigure(eff_max_k, DraftCostModel::FixedPass);
    s.spec_policy.set_cold_start_guard(true);
    s.dspark_tap_layers = tap_layers;
    s.dspark_paused_for_session = false;
    s.mtp_drafter = Some(MtpSessionDrafter::DFlash(Box::new(drafter)));
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_set_draft_model(
    session: *mut AegonSession,
    draft_model_dir: *const c_char,
) -> AegonStatus {
    ffi_status_guard("aegon_session_set_draft_model", AegonStatus::ErrModelInvalid, || {
        unsafe { aegon_session_set_draft_model_inner(session, draft_model_dir) }
    })
}

unsafe fn aegon_session_set_draft_model_inner(
    session: *mut AegonSession,
    draft_model_dir: *const c_char,
) -> AegonStatus {
    if session.is_null() {
        set_last_error("null session argument to aegon_session_set_draft_model");
        return AegonStatus::ErrInvalidUse;
    }
    let s = unsafe { &mut *session };
    if draft_model_dir.is_null() {
        if let Err(e) = detach_draft_model(s) {
            set_last_error(e);
            return AegonStatus::ErrHardwareFailed;
        }
        return AegonStatus::Ok;
    }
    let dir_cstr = unsafe { CStr::from_ptr(draft_model_dir) };
    let dir_str = dir_cstr.to_string_lossy();
    if dir_str.is_empty() {
        if let Err(e) = detach_draft_model(s) {
            set_last_error(e);
            return AegonStatus::ErrHardwareFailed;
        }
        return AegonStatus::Ok;
    }
    if s.inner.pos() > 0 {
        set_last_error(
            "aegon_session_set_draft_model must be called before prefill or after aegon_session_reset",
        );
        return AegonStatus::ErrInvalidUse;
    }
    let dir = Path::new(dir_str.as_ref());
    if !dir.is_dir() {
        set_last_error(format!(
            "draft model directory does not exist: '{}'",
            dir.display()
        ));
        return AegonStatus::ErrModelInvalid;
    }

    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        set_last_error(format!(
            "draft model directory '{}' is missing config.json",
            dir.display()
        ));
        return AegonStatus::ErrModelInvalid;
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), (AegonStatus, String)> {
        let mtp_threads = default_mtp_threads(s.num_threads);
        let _fast = FastCoreGuard::new();
        let max_ctx = s.inner.max_ctx();

        if let Some(target_cfg) = s.inner.gemma4_cfg().cloned() {
            let st_path = dir.join("model.safetensors");
            let dcfg = Gemma4MtpConfig::from_file(&cfg_path).map_err(|e| {
                (
                    AegonStatus::ErrModelInvalid,
                    format!(
                        "draft model '{}' is not a valid Gemma 4 Assistant drafter: {e}",
                        dir.display()
                    ),
                )
            })?;
            FastGemma4MtpDrafter::validate_against_target(&dcfg, &target_cfg)
                .map_err(|e| (AegonStatus::ErrModelInvalid, e))?;
            if !st_path.is_file() {
                return Err((
                    AegonStatus::ErrModelInvalid,
                    format!(
                        "Gemma 4 draft model '{}' is missing model.safetensors",
                        dir.display()
                    ),
                ));
            }
            if !s.speculative_enabled {
                detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                return Ok(());
            }
            let dev_pref = mtp_device_pref();
            if let SessionInner::Gemma4Vulkan(vk_sess) = &s.inner
                && mtp_prefer_gpu()
            {
                let vk_model = Arc::clone(&vk_sess.model);
                detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                let gpu_res = MtpHeadFormat::from_env().and_then(|head_fmt| {
                    Gemma4MtpVulkanDrafter::load_for_target(
                        dir,
                        vk_model,
                        head_fmt,
                        mtp_threads,
                    )
                });
                match gpu_res {
                    Ok(mut drafter) => {
                        if let SessionInner::Gemma4Vulkan(vk_sess) = &s.inner {
                            drafter.bind_target_kv(vk_sess.kv_buf());
                        }
                        let h = drafter.cfg.backbone_hidden_size;
                        warm_up_drafter(&mut drafter, h);
                        configure_per_token_mtp(s);
                        s.mtp_drafter = Some(MtpSessionDrafter::Gemma4Gpu(Box::new(drafter)));
                        return Ok(());
                    }
                    Err(e) => {
                        eprintln!(
                            "aegon: GPU Gemma 4 MTP drafter setup failed ({e}); falling back to CPU drafter"
                        );
                    }
                }
            }
            let hex_target = match &s.inner {
                SessionInner::Gemma4Hexagon(hex_sess) => {
                    Some((Arc::clone(&hex_sess.model), hex_sess.kv_dsp_va()))
                }
                _ => None,
            };
            if let Some((hex_model, kv_va)) = hex_target {
                if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Npu) {
                    detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                    let npu_res = kv_va
                        .ok_or_else(|| {
                            "target Gemma 4 session has no statically mapped kv_dsp_va".to_string()
                        })
                        .and_then(|va| {
                            Gemma4MtpDspDrafter::load_for_target(dir, hex_model, mtp_threads)
                                .map(|mut d| {
                                    d.bind_target_kv_va(va);
                                    d
                                })
                        });
                    match npu_res {
                        Ok(mut drafter) => {
                            let h = drafter.cfg.backbone_hidden_size;
                            warm_up_drafter(&mut drafter, h);
                            configure_per_token_mtp(s);
                            s.mtp_drafter = Some(MtpSessionDrafter::Gemma4Npu(Box::new(drafter)));
                            return Ok(());
                        }
                        Err(e) => {
                            eprintln!(
                                "aegon: NPU Gemma 4 MTP drafter setup failed ({e}); falling back to CPU drafter"
                            );
                        }
                    }
                }
            } else if dev_pref == MtpDevicePref::Npu {
                eprintln!(
                    "aegon: AEGON_MTP_DEVICE=npu requested on non-Hexagon session; falling back to CPU drafter"
                );
            }
            let ws = WeightSource::open(&s.model_path).map_err(|e| (AegonStatus::ErrModelInvalid, e))?;
            let mut drafter = FastGemma4MtpDrafter::load_for_target(
                dir,
                &target_cfg,
                ws,
                FastGemma4MtpDrafter::RECOMMENDED_QUANT,
                max_ctx,
                mtp_threads,
            )
            .map_err(|e| (AegonStatus::ErrModelInvalid, e))?;
            let h = drafter.cfg.backbone_hidden_size;
            warm_up_drafter(&mut drafter, h);
            s.mtp_drafter = None;
            configure_per_token_mtp(s);
            s.mtp_drafter = Some(MtpSessionDrafter::Gemma4(Box::new(drafter)));
            return Ok(());
        }

        if let Some(target_cfg) = s.inner.qwen35_cfg().cloned() {
            if DSparkConfig::is_dspark_dir(dir) {
                let st_path = dir.join("model.safetensors");
                let dcfg = DSparkConfig::from_file(&cfg_path).map_err(|e| {
                    (
                        AegonStatus::ErrModelInvalid,
                        format!(
                            "draft model '{}' is not a valid DSpark drafter: {e}",
                            dir.display()
                        ),
                    )
                })?;
                dcfg.validate_against_target(&target_cfg)
                    .map_err(|e| (AegonStatus::ErrModelInvalid, e))?;
                if !st_path.is_file() {
                    return Err((
                        AegonStatus::ErrModelInvalid,
                        format!(
                            "DSpark draft model '{}' is missing model.safetensors",
                            dir.display()
                        ),
                    ));
                }
                if !s.speculative_enabled {
                    detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                    return Ok(());
                }
                if !s.inner.supports_aux_hidden() {
                    return Err((
                        AegonStatus::ErrHardwareFailed,
                        "DSpark draft model requires a target backend with aux-hidden tap support"
                            .to_string(),
                    ));
                }

                let max_wanted = match std::env::var("AEGON_SPEC_MAX_K").ok() {
                    Some(v) => parse_spec_max_k_str(Some(&v)),
                    None => dcfg.block_size.min(MAX_DRAFT_K),
                }
                .min(dcfg.block_size)
                .min(MAX_DRAFT_K);

                let dev_pref = mtp_device_pref();
                if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Gpu)
                    && let SessionInner::Qwen35Vulkan(vk_sess) = &s.inner
                {
                    let vk_model = Arc::clone(&vk_sess.model);
                    detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                    let mut eff_max_k = max_wanted;
                    while eff_max_k > 1 && !s.inner.can_speculative_verify(1 + eff_max_k) {
                        eff_max_k -= 1;
                    }
                    let gpu_fmt =
                        DSparkGpuQuant::from_env_or(DSparkVulkanDrafter::RECOMMENDED_QUANT);
                    match DSparkVulkanDrafter::load_for_target(
                        dir,
                        vk_model,
                        gpu_fmt,
                        max_ctx,
                        mtp_threads,
                    ) {
                        Ok(mut gpu_d) => {
                            let (mut warm_t, mut warm_c) = (Vec::new(), Vec::new());
                            let _ = gpu_d.draft(0, 1, &mut warm_t, &mut warm_c);
                            gpu_d.reset();

                            s.inner.set_prefill_hidden_window(0);
                            s.inner.set_aux_host_readback(false);
                            s.inner
                                .set_aux_hidden_layers(&dcfg.target_layer_ids)
                                .map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;

                            s.spec_max_k = eff_max_k;
                            s.drafter = NgramDrafter::new(eff_max_k);
                            s.spec_policy
                                .reconfigure(eff_max_k, DraftCostModel::FixedPass);
                            s.dspark_tap_layers = dcfg.target_layer_ids.clone();
                            s.dspark_paused_for_session = false;
                            s.mtp_drafter =
                                Some(MtpSessionDrafter::DSparkGpu(Box::new(gpu_d)));
                            return Ok(());
                        }
                        Err(e) => {
                            if dev_pref == MtpDevicePref::Gpu {
                                return Err((
                                    AegonStatus::ErrHardwareFailed,
                                    format!("GPU DSpark draft load failed: {e}"),
                                ));
                            }
                            eprintln!(
                                "aegon: GPU DSpark draft load failed ({e}), falling back to CPU"
                            );
                        }
                    }
                }

                if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Npu) {
                    let hex_model = match &s.inner {
                        SessionInner::Qwen35Hexagon(hex_sess) => {
                            Some(Arc::clone(&hex_sess.model))
                        }
                        _ => None,
                    };
                    if let Some(hex_model) = hex_model {
                        detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                        let npu_res: Result<DSparkHexagonDrafter, String> = (|| {
                            let dsp_cfg = DSparkHexagonConfig::from_env()?;
                            let mem = estimate_dspark_dsp_memory(
                                &dcfg,
                                dsp_cfg.kv_window,
                                dcfg.block_size,
                            )?;
                            s.inner.reserve_va_for_drafter(mem.total_dsp_va_bytes)?;
                            match DSparkHexagonDrafter::load_for_target(
                                dir,
                                hex_model,
                                dsp_cfg,
                                mtp_threads,
                            ) {
                                Ok(d) => Ok(d),
                                Err(e) => {
                                    s.inner.restore_drafter_va();
                                    Err(e)
                                }
                            }
                        })();
                        match npu_res {
                            Ok(mut npu_d) => {
                                let (mut warm_t, mut warm_c) = (Vec::new(), Vec::new());
                                let _ = npu_d.draft(0, 1, &mut warm_t, &mut warm_c);
                                npu_d.reset();

                                s.inner.set_prefill_hidden_window(0);
                                s.inner.set_aux_host_readback(false);
                                if let Err(e) = s.inner.set_aux_hidden_layers(&dcfg.target_layer_ids)
                                {
                                    drop(npu_d);
                                    s.inner.restore_drafter_va();
                                    return Err((AegonStatus::ErrHardwareFailed, e));
                                }

                                let mut npu_eff_max_k = max_wanted;
                                while npu_eff_max_k > 1
                                    && !s.inner.can_speculative_verify(1 + npu_eff_max_k)
                                {
                                    npu_eff_max_k -= 1;
                                }

                                s.spec_max_k = npu_eff_max_k;
                                s.drafter = NgramDrafter::new(npu_eff_max_k);
                                s.spec_policy
                                    .reconfigure(npu_eff_max_k, DraftCostModel::FixedPass);
                                s.dspark_tap_layers = dcfg.target_layer_ids.clone();
                                s.dspark_paused_for_session = false;
                                s.mtp_drafter =
                                    Some(MtpSessionDrafter::DSparkNpu(Box::new(npu_d)));
                                return Ok(());
                            }
                            Err(e) => {
                                if dev_pref == MtpDevicePref::Npu {
                                    return Err((
                                        AegonStatus::ErrHardwareFailed,
                                        format!("NPU DSpark draft load failed: {e}"),
                                    ));
                                }
                                eprintln!(
                                    "aegon: NPU DSpark draft load failed ({e}), falling back to CPU"
                                );
                            }
                        }
                    }
                }

                let ws = WeightSource::open(&s.model_path).map_err(|e| (AegonStatus::ErrModelInvalid, e))?;
                let target_head = DSparkTargetHead::from_weight_source(ws);
                let fmt = DSparkQuantFormat::from_env_or(DSparkCpuDrafter::RECOMMENDED_QUANT);
                let mut drafter = DSparkCpuDrafter::load(dir, target_head, fmt, max_ctx, mtp_threads)
                    .map_err(|e| (AegonStatus::ErrModelInvalid, e))?;

                let (mut warm_t, mut warm_c) = (Vec::new(), Vec::new());
                let _ = drafter.draft(0, 1, &mut warm_t, &mut warm_c);
                drafter.reset();

                s.mtp_drafter = None;
                s.inner.restore_drafter_va();
                let mut eff_max_k = max_wanted;
                while eff_max_k > 1 && !s.inner.can_speculative_verify(1 + eff_max_k) {
                    eff_max_k -= 1;
                }
                s.inner.set_prefill_hidden_window(0);
                s.inner.set_aux_host_readback(true);
                s.inner
                    .set_aux_hidden_layers(&dcfg.target_layer_ids)
                    .map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;

                s.spec_max_k = eff_max_k;
                s.drafter = NgramDrafter::new(eff_max_k);
                s.spec_policy
                    .reconfigure(eff_max_k, DraftCostModel::FixedPass);
                s.dspark_tap_layers = dcfg.target_layer_ids.clone();
                s.dspark_paused_for_session = false;
                s.mtp_drafter = Some(MtpSessionDrafter::DSpark(Box::new(drafter)));
                return Ok(());
            }

            if DFlashConfig::is_dflash_dir(dir) {
                let dcfg = DFlashConfig::from_file(&cfg_path).map_err(|e| {
                    (
                        AegonStatus::ErrModelInvalid,
                        format!(
                            "draft model '{}' is not a valid DFlash drafter: {e}",
                            dir.display()
                        ),
                    )
                })?;
                dcfg.validate_against_target(&target_cfg).map_err(|e| {
                    (
                        AegonStatus::ErrModelInvalid,
                        format!(
                            "draft model '{}' incompatible with target: {e}",
                            dir.display()
                        ),
                    )
                })?;
                let tap_layers = dcfg.tap_after_layers().map_err(|e| {
                    (
                        AegonStatus::ErrModelInvalid,
                        format!("draft model '{}': {e}", dir.display()),
                    )
                })?;
                return attach_dflash_draft_model(s, dir, &dcfg, tap_layers, max_ctx, mtp_threads);
            }

            let st_path = dir.join("mtp.safetensors");
            let dcfg = Qwen35MtpConfig::from_file(&cfg_path).map_err(|e| {
                (
                    AegonStatus::ErrModelInvalid,
                    format!(
                        "draft model '{}' is not a valid Qwen3.5 MTP drafter: {e}",
                        dir.display()
                    ),
                )
            })?;
            FastQwen35MtpDrafter::validate_against_target(&dcfg, &target_cfg)
                .map_err(|e| (AegonStatus::ErrModelInvalid, e))?;
            if !st_path.is_file() {
                return Err((
                    AegonStatus::ErrModelInvalid,
                    format!(
                        "Qwen3.5 draft model '{}' is missing mtp.safetensors",
                        dir.display()
                    ),
                ));
            }
            if !s.speculative_enabled {
                detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                return Ok(());
            }
            let dev_pref = mtp_device_pref();
            if let SessionInner::Qwen35Vulkan(vk_sess) = &s.inner
                && matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Gpu)
            {
                let vk_model = Arc::clone(&vk_sess.model);
                let hidden_size = vk_model.cfg.hidden_size;
                detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                let gpu_res = Qwen35MtpGpuConfig::from_env_for_hidden(hidden_size).and_then(
                    |gpu_cfg| {
                        Qwen35MtpVulkanDrafter::load_for_target(
                            dir,
                            vk_model,
                            gpu_cfg,
                            max_ctx,
                            mtp_threads,
                        )
                    },
                );
                match gpu_res {
                    Ok(mut drafter) => {
                        let h = drafter.cfg.hidden_size;
                        warm_up_drafter(&mut drafter, h);
                        configure_per_token_mtp(s);
                        s.mtp_drafter = Some(MtpSessionDrafter::Qwen35Gpu(Box::new(drafter)));
                        s.inner.set_prefill_hidden_window(
                            FastQwen35MtpDrafter::RECOMMENDED_PROMPT_WINDOW + 1,
                        );
                        return Ok(());
                    }
                    Err(e) => {
                        eprintln!(
                            "aegon: GPU Qwen3.5 MTP drafter setup failed ({e}); falling back to CPU drafter"
                        );
                    }
                }
            }
            let hex_model = match &s.inner {
                SessionInner::Qwen35Hexagon(hex_sess) => Some(Arc::clone(&hex_sess.model)),
                _ => None,
            };
            if let Some(hex_model) = hex_model {
                match Qwen35MtpDspConfig::from_env_for_hidden(hex_model.cfg.hidden_size) {
                    Ok(dsp_cfg) => {
                        let try_npu = match dev_pref {
                            MtpDevicePref::Npu => true,
                            MtpDevicePref::Auto => dsp_cfg.is_supported_on_dsp(),
                            MtpDevicePref::Cpu | MtpDevicePref::Gpu => false,
                        };
                        if try_npu {
                            detach_draft_model(s).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                            match Qwen35MtpDspDrafter::load_for_target(
                                dir,
                                hex_model,
                                dsp_cfg,
                                max_ctx,
                                mtp_threads,
                            ) {
                                Ok(mut drafter) => {
                                    let h = drafter.cfg.hidden_size;
                                    warm_up_drafter(&mut drafter, h);
                                    configure_per_token_mtp(s);
                                    s.mtp_drafter =
                                        Some(MtpSessionDrafter::Qwen35Npu(Box::new(drafter)));
                                    s.inner.set_prefill_hidden_window(
                                        FastQwen35MtpDrafter::RECOMMENDED_PROMPT_WINDOW + 1,
                                    );
                                    return Ok(());
                                }
                                Err(e) => {
                                    eprintln!(
                                        "aegon: NPU Qwen3.5 MTP drafter setup failed ({e}); falling back to CPU drafter"
                                    );
                                }
                            }
                        }
                    }
                    Err(e) => {
                        if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Npu) {
                            eprintln!(
                                "aegon: NPU Qwen3.5 MTP drafter config invalid ({e}); falling back to CPU drafter"
                            );
                        }
                    }
                }
            } else if dev_pref == MtpDevicePref::Npu {
                eprintln!(
                    "aegon: AEGON_MTP_DEVICE=npu requested on non-Hexagon session; falling back to CPU drafter"
                );
            }
            let ws = WeightSource::open(&s.model_path).map_err(|e| (AegonStatus::ErrModelInvalid, e))?;
            let mut drafter = FastQwen35MtpDrafter::load_for_target(
                dir,
                &target_cfg,
                ws,
                FastQwen35MtpDrafter::RECOMMENDED_QUANT,
                FastQwen35MtpDrafter::RECOMMENDED_SHORTLIST_N,
                max_ctx,
                mtp_threads,
            )
            .map_err(|e| (AegonStatus::ErrModelInvalid, e))?;
            let h = drafter.cfg.hidden_size;
            warm_up_drafter(&mut drafter, h);
            s.mtp_drafter = None;
            configure_per_token_mtp(s);
            s.mtp_drafter = Some(MtpSessionDrafter::Qwen35(Box::new(drafter)));
            s.inner
                .set_prefill_hidden_window(FastQwen35MtpDrafter::RECOMMENDED_PROMPT_WINDOW + 1);
            return Ok(());
        }

        if let Some(target_cfg) = s.inner.qwen4_moe_cfg().cloned() {
            let dcfg = DFlashConfig::from_file(&cfg_path).map_err(|e| {
                (
                    AegonStatus::ErrModelInvalid,
                    format!(
                        "draft model '{}' is not a valid DFlash drafter for Qwen4 MoE: {e}",
                        dir.display()
                    ),
                )
            })?;
            dcfg.validate_against_qwen4_moe(&target_cfg).map_err(|e| {
                (
                    AegonStatus::ErrModelInvalid,
                    format!(
                        "draft model '{}' incompatible with Qwen4 MoE target: {e}",
                        dir.display()
                    ),
                )
            })?;
            let tap_layers = dcfg.tap_input_layers();
            return attach_dflash_draft_model(s, dir, &dcfg, tap_layers, max_ctx, mtp_threads);
        }

        Err((
            AegonStatus::ErrModelInvalid,
            format!(
                "draft model '{}': draft models are not supported for this target architecture",
                dir.display()
            ),
        ))
    }));

    if !session.is_null() {
        unsafe { (&mut *session).inner.yield_npu() };
    }
    match result {
        Ok(Ok(())) => AegonStatus::Ok,
        Ok(Err((st, msg))) => {
            set_last_error(msg);
            st
        }
        Err(_) => {
            set_last_error("internal panic while loading draft model");
            AegonStatus::ErrModelInvalid
        }
    }
}
