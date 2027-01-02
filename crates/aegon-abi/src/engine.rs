use super::*;

pub(super) struct CachedModelMeta {
    pub(super) id: CString,
    pub(super) name: CString,
    pub(super) family: CString,
    pub(super) license: CString,
    pub(super) memory_bytes: i64,
    pub(super) max_context_len: u32,
    pub(super) vocab_size: u32,
    pub(super) has_vision: i32,
    pub(super) is_moe: i32,
    pub(super) max_loops: u32,
    pub(super) vtcm_bytes: u64,
}

pub(super) struct StandaloneSessionSlot {
    pub(super) max_ctx: usize,
    pub(super) speculative_enabled: bool,
    pub(super) session: Box<AegonSession>,
}

pub struct AegonEngine {
    pub(super) model: ModelInner,
    pub(super) model_path: PathBuf,
    pub(super) vision: Option<Arc<VisionRuntime>>,
    pub(super) coord: Arc<EngineCoordinator>,
    pub(super) meta: CachedModelMeta,
    pub(super) num_threads: usize,
    pub(super) npu_wait_ms: u32,
    pub(super) loaded_max_ctx: Option<usize>,
    pub(super) speculative_enabled: bool,
    pub(super) standalone: Mutex<Option<StandaloneSessionSlot>>,
}

fn resolve_engine_vk_cache_path(opt_path: Option<String>) -> Option<PathBuf> {
    if let Some(p) = opt_path
        && !p.is_empty()
    {
        return Some(PathBuf::from(p));
    }
    std::env::var("AEGON_VK_CACHE_PATH")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

const DEFAULT_ENGINE_MAX_CTX: usize = 8192;
const DEFAULT_HEXAGON_DENSE_CTX: usize = 8192;
const DEFAULT_HEXAGON_MOE_CTX: usize = 4096;

pub(super) fn resolve_engine_max_ctx_with_env(
    opt_max_ctx: u32,
    env_max_ctx: Option<&str>,
) -> (usize, usize) {
    if opt_max_ctx > 0 {
        let n = (opt_max_ctx as usize).max(256);
        return (n, n);
    }
    if let Some(n) = env_max_ctx
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 256)
    {
        return (n, n);
    }
    (0, DEFAULT_ENGINE_MAX_CTX)
}

fn resolve_engine_max_ctx(opt_max_ctx: u32) -> (usize, usize) {
    let env_val = std::env::var("AEGON_MAX_CTX").ok();
    resolve_engine_max_ctx_with_env(opt_max_ctx, env_val.as_deref())
}

pub(super) fn choose_hexagon_max_ctx(
    requested: usize,
    engine_default: usize,
    model_limit: usize,
    is_moe: bool,
) -> Result<usize, String> {
    if requested > 0 {
        if requested > model_limit {
            return Err(format!(
                "requested max_context_len ({requested}) exceeds Hexagon limit for this model (largest usable context: {model_limit})"
            ));
        }
        return Ok(requested);
    }
    if model_limit == 0 {
        return Err("model does not fit on Hexagon (largest usable context: 0)".to_string());
    }
    let default_cap = if is_moe {
        engine_default.min(DEFAULT_HEXAGON_MOE_CTX)
    } else {
        engine_default.min(DEFAULT_HEXAGON_DENSE_CTX)
    };
    let chosen = default_cap.min(model_limit);
    if chosen == 0 {
        return Err("resolved Hexagon context is 0 (largest usable context: 0)".to_string());
    }
    Ok(chosen)
}

pub(super) fn hexagon_model_limit_and_moe(weights: &WeightSource) -> Result<(usize, bool), String> {
    let fmt = hex_kv_format_from_env()?;
    match weights.arch() {
        ModelArch::Gemma4 => Ok((gemma4_max_hexagon_ctx(weights, fmt, 0)?, false)),
        ModelArch::Qwen35 | ModelArch::GqaDense => {
            let cfg = weights.load_qwen35_config()?;
            let is_moe = cfg
                .moe
                .as_ref()
                .is_some_and(|m| m.first_moe_layer < cfg.num_hidden_layers);
            Ok((qwen35_max_hexagon_ctx(weights, fmt, 0)?, is_moe))
        }
        ModelArch::Qwen4Moe => Ok((qwen4_moe_max_hexagon_ctx(weights, fmt, 0)?, true)),
        ModelArch::Dory2 => {
            let cfg = weights.load_dory2_config()?;
            Ok((
                dory2_max_hexagon_ctx(weights, cfg.default_loops, Dory2KvMode::PerLoop, fmt)?,
                false,
            ))
        }
    }
}

fn resolve_hexagon_ctx(
    weights: &WeightSource,
    requested_max_ctx: usize,
    engine_default_ctx: usize,
) -> Result<usize, String> {
    let (limit, is_moe) = hexagon_model_limit_and_moe(weights)?;
    choose_hexagon_max_ctx(requested_max_ctx, engine_default_ctx, limit, is_moe)
}

const CPU_ONLY_BUILD: bool = cfg!(all(target_os = "android", target_arch = "x86_64"));

pub(super) fn resolve_build_route(route: AegonRoute, cpu_only: bool) -> Result<AegonRoute, String> {
    match route {
        AegonRoute::Auto if cpu_only => Ok(AegonRoute::Cpu),
        AegonRoute::Npu | AegonRoute::Gpu if cpu_only => Err(format!(
            "route {route:?} is not supported in the Android x86_64 build (CPU only); use AUTO or CPU"
        )),
        other => Ok(other),
    }
}

pub(super) fn route_skip_bit(route: AegonRoute) -> i32 {
    1 << (route as i32)
}

pub(super) fn validate_skip_routes(skip_routes: i32) -> Result<i32, String> {
    if (skip_routes & !VALID_SKIP_ROUTES_MASK) != 0 {
        return Err(format!(
            "invalid skip_routes mask 0x{:x}: only NPU (2), GPU (4), and CPU (8) bits are allowed",
            skip_routes as u32
        ));
    }
    if skip_routes == VALID_SKIP_ROUTES_MASK {
        return Err(
            "invalid skip_routes mask: cannot skip all routes (NPU, GPU, and CPU)".to_string(),
        );
    }
    Ok(skip_routes)
}

pub(super) fn plan_load_routes(
    route: AegonRoute,
    skip_routes: i32,
    cpu_only: bool,
) -> Result<Vec<AegonRoute>, (AegonStatus, String)> {
    validate_skip_routes(skip_routes).map_err(|e| (AegonStatus::ErrInvalidUse, e))?;
    match route {
        AegonRoute::Auto => {
            let base: &[AegonRoute] = if cpu_only {
                &[AegonRoute::Cpu]
            } else {
                &[AegonRoute::Npu, AegonRoute::Gpu, AegonRoute::Cpu]
            };
            let allowed: Vec<AegonRoute> = base
                .iter()
                .copied()
                .filter(|&r| (skip_routes & route_skip_bit(r)) == 0)
                .collect();
            if allowed.is_empty() {
                return Err((
                    AegonStatus::ErrHardwareFailed,
                    "no allowed routes remain in this build after applying skip_routes".to_string(),
                ));
            }
            Ok(allowed)
        }
        fixed => {
            resolve_build_route(fixed, cpu_only).map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
            Ok(vec![fixed])
        }
    }
}

pub(super) fn resolve_vision_device(
    route: AegonRoute,
    skip_routes: i32,
    model_device: VisionDevice,
) -> VisionDevice {
    if route == AegonRoute::Auto
        && (skip_routes & route_skip_bit(AegonRoute::Gpu)) != 0
        && matches!(model_device, VisionDevice::Vulkan(_))
    {
        VisionDevice::Cpu
    } else {
        model_device
    }
}

pub(super) fn execute_load_plan<T, FNpu, FGpu, FCpu>(
    route: AegonRoute,
    skip_routes: i32,
    cpu_only: bool,
    mut load_npu: FNpu,
    mut load_gpu: FGpu,
    mut load_cpu: FCpu,
) -> Result<(T, AegonRoute, Option<usize>), (AegonStatus, String)>
where
    FNpu: FnMut() -> Result<(T, usize), String>,
    FGpu: FnMut() -> Result<(T, usize), String>,
    FCpu: FnMut() -> Result<T, String>,
{
    let candidates = plan_load_routes(route, skip_routes, cpu_only)?;
    if route != AegonRoute::Auto {
        return match candidates[0] {
            AegonRoute::Npu => match load_npu() {
                Ok((m, ctx)) => Ok((m, AegonRoute::Npu, Some(ctx))),
                Err(e) => Err((npu_load_err_status(&e), e)),
            },
            AegonRoute::Gpu => match load_gpu() {
                Ok((m, ctx)) => Ok((m, AegonRoute::Gpu, Some(ctx))),
                Err(e) => Err((gpu_load_err_status(&e), e)),
            },
            AegonRoute::Cpu => match load_cpu() {
                Ok(m) => Ok((m, AegonRoute::Cpu, None)),
                Err(e) => Err((AegonStatus::ErrModelInvalid, e)),
            },
            AegonRoute::Auto => unreachable!(),
        };
    }

    let mut errors: Vec<(&'static str, AegonStatus, String)> = Vec::with_capacity(candidates.len());
    for &cand in &candidates {
        match cand {
            AegonRoute::Npu => match load_npu() {
                Ok((m, ctx)) => {
                    if !errors.is_empty() {
                        aegon_log(AegonLogLevel::Warn, "auto route: fell back to npu");
                    }
                    return Ok((m, AegonRoute::Npu, Some(ctx)));
                }
                Err(e) => {
                    if classify_npu_error(&e) == NpuAcquireErrorKind::Busy {
                        return Err((AegonStatus::ErrNpuBusy, e));
                    }
                    aegon_log(AegonLogLevel::Warn, &format!("auto route: skipping npu: {e}"));
                    errors.push(("npu", npu_load_err_status(&e), e));
                }
            },
            AegonRoute::Gpu => match load_gpu() {
                Ok((m, ctx)) => {
                    if !errors.is_empty() {
                        aegon_log(AegonLogLevel::Warn, "auto route: fell back to gpu");
                    }
                    return Ok((m, AegonRoute::Gpu, Some(ctx)));
                }
                Err(e) => {
                    aegon_log(AegonLogLevel::Warn, &format!("auto route: skipping gpu: {e}"));
                    errors.push(("gpu", gpu_load_err_status(&e), e));
                }
            },
            AegonRoute::Cpu => match load_cpu() {
                Ok(m) => {
                    if !errors.is_empty() {
                        aegon_log(AegonLogLevel::Warn, "auto route: fell back to cpu");
                    }
                    return Ok((m, AegonRoute::Cpu, None));
                }
                Err(e) => errors.push(("cpu", AegonStatus::ErrModelInvalid, e)),
            },
            AegonRoute::Auto => unreachable!(),
        }
    }

    let detail = errors
        .iter()
        .map(|(name, _, msg)| format!("{name}: {msg}"))
        .collect::<Vec<_>>()
        .join("; ");
    let prefix = if skip_routes == 0 {
        "all routes failed"
    } else {
        "all allowed routes failed"
    };
    let status = if candidates.contains(&AegonRoute::Cpu) {
        AegonStatus::ErrModelInvalid
    } else if errors
        .iter()
        .any(|(_, st, _)| *st == AegonStatus::ErrOutOfMemory)
    {
        AegonStatus::ErrOutOfMemory
    } else {
        AegonStatus::ErrHardwareFailed
    };
    Err((status, format!("{prefix}: {detail}")))
}

fn npu_load_err_status(err: &str) -> AegonStatus {
    match classify_npu_error(err) {
        NpuAcquireErrorKind::Busy => AegonStatus::ErrNpuBusy,
        NpuAcquireErrorKind::Timeout => AegonStatus::ErrTimeout,
        NpuAcquireErrorKind::Broken
        | NpuAcquireErrorKind::NotSupported
        | NpuAcquireErrorKind::Internal => AegonStatus::ErrHardwareFailed,
    }
}

fn gpu_load_err_status(err: &str) -> AegonStatus {
    if err.contains("out of memory")
        || err.contains("OOM")
        || err.contains("memory guard")
        || err.contains("pinned memory")
        || err.contains("exceeds available")
    {
        AegonStatus::ErrOutOfMemory
    } else {
        AegonStatus::ErrHardwareFailed
    }
}

fn load_hexagon_model(
    weights: WeightSource,
    dsp_dir: &str,
    requested_max_ctx: usize,
    default_max_ctx: usize,
    npu_wait_ms: u32,
) -> Result<(ModelInner, usize), String> {
    let hex_ctx = resolve_hexagon_ctx(&weights, requested_max_ctx, default_max_ctx)?;
    with_npu_wait_ms(npu_wait_ms, || match weights.arch() {
        ModelArch::Gemma4 => Gemma4HexagonModel::load(weights, dsp_dir, hex_ctx)
            .map(|m| (ModelInner::Gemma4Hexagon(Arc::new(m)), hex_ctx)),
        ModelArch::Qwen35 | ModelArch::GqaDense => {
            Qwen35HexagonModel::load(weights, dsp_dir, hex_ctx)
                .map(|m| (ModelInner::Qwen35Hexagon(Arc::new(m)), hex_ctx))
        }
        ModelArch::Qwen4Moe => Qwen4MoeHexagonModel::load(weights, dsp_dir, hex_ctx)
            .map(|m| (ModelInner::Qwen4MoeHexagon(Arc::new(m)), hex_ctx)),
        ModelArch::Dory2 => Dory2HexagonModel::load(weights, dsp_dir, hex_ctx)
            .map(|m| (ModelInner::Dory2Hexagon(Arc::new(m)), hex_ctx)),
    })
}

fn load_vulkan_model(
    weights: WeightSource,
    vk_max_ctx: usize,
    vk_cache: Option<&Path>,
    low_priority: bool,
) -> Result<(ModelInner, usize), String> {
    with_vk_low_priority(low_priority, || {
        with_vk_cache_path(vk_cache, || match weights.arch() {
            ModelArch::Gemma4 => Gemma4VulkanModel::load(weights, vk_max_ctx)
                .map(|m| (ModelInner::Gemma4Vulkan(Arc::new(m)), vk_max_ctx)),
            ModelArch::Qwen35 | ModelArch::GqaDense => {
                Qwen35VulkanModel::load(weights, vk_max_ctx)
                    .map(|m| (ModelInner::Qwen35Vulkan(Arc::new(m)), vk_max_ctx))
            }
            ModelArch::Qwen4Moe => Qwen4MoeVulkanModel::load(weights, vk_max_ctx)
                .map(|m| (ModelInner::Qwen4MoeVulkan(Arc::new(m)), vk_max_ctx)),
            ModelArch::Dory2 => Dory2VulkanModel::load(weights, vk_max_ctx)
                .map(|m| (ModelInner::Dory2Vulkan(Arc::new(m)), vk_max_ctx)),
        })
    })
}

fn load_cpu_model(weights: WeightSource) -> Result<ModelInner, String> {
    match weights.arch() {
        ModelArch::Gemma4 => Gemma4CpuModel::load(weights).map(|m| ModelInner::Gemma4Cpu(Arc::new(m))),
        ModelArch::Qwen35 | ModelArch::GqaDense => {
            Qwen35CpuModel::load(weights).map(|m| ModelInner::Qwen35Cpu(Arc::new(m)))
        }
        ModelArch::Qwen4Moe => {
            Qwen4MoeCpuModel::load(weights).map(|m| ModelInner::Qwen4MoeCpu(Arc::new(m)))
        }
        ModelArch::Dory2 => Dory2CpuModel::load(weights).map(|m| ModelInner::Dory2Cpu(Arc::new(m))),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_load(
    p: *const AegonOptions,
    out: *mut *mut AegonEngine,
) -> AegonStatus {
    ffi_status_guard("aegon_load", AegonStatus::ErrInternal, || {
        // SAFETY: pointers are checked inside `aegon_load_inner`.
        unsafe { aegon_load_inner(p, out) }
    })
}

unsafe fn aegon_load_inner(p: *const AegonOptions, out: *mut *mut AegonEngine) -> AegonStatus {
    if !out.is_null() {
        // SAFETY: `out` is non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    if p.is_null() || out.is_null() {
        set_last_error("null argument to aegon_load");
        return AegonStatus::ErrInvalidUse;
    }
    // SAFETY: `p` is non-null; `read_versioned_struct` checks `struct_size`.
    let raw = match unsafe { read_versioned_struct(p.cast::<RawAegonOptions>()) } {
        Ok(r) => r,
        Err(msg) => {
            set_last_error(format!("invalid aegon_options: {msg}"));
            return AegonStatus::ErrInvalidUse;
        }
    };
    if raw.model_path.is_null() {
        set_last_error("model_path is NULL in aegon_options");
        return AegonStatus::ErrInvalidUse;
    }
    let Ok(route_opt) = AegonRoute::try_from(raw.route) else {
        set_last_error(format!("invalid route enum value: {}", raw.route));
        return AegonStatus::ErrInvalidUse;
    };
    if raw.threads < 0 {
        set_last_error(format!("negative threads in aegon_options: {}", raw.threads));
        return AegonStatus::ErrInvalidUse;
    }
    if raw.npu_wait_ms < 0 {
        set_last_error(format!(
            "negative npu_wait_ms in aegon_options: {}",
            raw.npu_wait_ms
        ));
        return AegonStatus::ErrInvalidUse;
    }
    let Ok(spec_mode) = AegonSpeculativeMode::try_from(raw.speculative_mode) else {
        set_last_error(format!(
            "invalid speculative_mode value: {}",
            raw.speculative_mode
        ));
        return AegonStatus::ErrInvalidUse;
    };
    let skip_routes = match validate_skip_routes(raw.skip_routes) {
        Ok(mask) => mask,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrInvalidUse;
        }
    };
    if let Err((st, e)) = plan_load_routes(route_opt, skip_routes, CPU_ONLY_BUILD) {
        set_last_error(e);
        return st;
    }
    // SAFETY: `raw.model_path` is non-null NUL-terminated string.
    let path_str = unsafe { CStr::from_ptr(raw.model_path) }
        .to_string_lossy()
        .into_owned();
    if path_str.is_empty() {
        set_last_error("empty model_path in aegon_options");
        return AegonStatus::ErrModelInvalid;
    }
    let dsp_dir = if raw.dsp_lib_dir.is_null() {
        String::new()
    } else {
        // SAFETY: `raw.dsp_lib_dir` is non-null NUL-terminated string.
        unsafe { CStr::from_ptr(raw.dsp_lib_dir) }
            .to_string_lossy()
            .into_owned()
    };
    let vk_cache_opt = if raw.vk_cache_path.is_null() {
        None
    } else {
        // SAFETY: `raw.vk_cache_path` is non-null NUL-terminated string.
        let s = unsafe { CStr::from_ptr(raw.vk_cache_path) }
            .to_string_lossy()
            .into_owned();
        Some(s)
    };
    let vk_cache_path = resolve_engine_vk_cache_path(vk_cache_opt);
    let low_priority = raw.low_priority != 0;
    let npu_wait_ms = raw.npu_wait_ms as u32;
    let num_threads = raw.threads as usize;
    let (requested_max_ctx, resolved_max_ctx) = resolve_engine_max_ctx(raw.max_context_len);
    let speculative_enabled = resolve_engine_speculative(spec_mode);
    let moe_top_k = raw.moe_top_k;

    with_moe_top_k((moe_top_k > 0).then_some(moe_top_k as usize), || {
        let model_path = PathBuf::from(&path_str);
        let weights = match WeightSource::open(&model_path) {
            Ok(w) => w,
            Err(e) => {
                set_last_error(e);
                return AegonStatus::ErrModelInvalid;
            }
        };
        let vision_weights = match VisionWeights::from_model(&weights) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(e);
                return AegonStatus::ErrModelInvalid;
            }
        };
        let arch = weights.arch();
        if matches!(arch, ModelArch::Qwen35 | ModelArch::GqaDense) {
            let top_k = |c: Result<Qwen35Config, String>| c.map(|c| c.moe.map(|m| m.top_k));
            match (
                top_k(weights.load_qwen35_runtime_config()),
                top_k(weights.load_qwen35_config()),
            ) {
                (Ok(Some(run)), Ok(Some(trained))) if run != trained => {
                    aegon_log(
                        AegonLogLevel::Info,
                        &format!("experts per token: {run} (model trained with {trained})"),
                    );
                }
                (Err(e), Ok(_)) => {
                    set_last_error(e);
                    return AegonStatus::ErrInvalidUse;
                }
                _ => {}
            }
        }
        let is_moe = is_moe_weights(&weights);
        let declared_max_ctx = declared_model_max_context(&weights, &model_path).unwrap_or(0);
        let vk_cache = vk_cache_path.as_deref();

        let (model, active_route, loaded_max_ctx) = match execute_load_plan(
            route_opt,
            skip_routes,
            CPU_ONLY_BUILD,
            || {
                load_hexagon_model(
                    weights.clone(),
                    &dsp_dir,
                    requested_max_ctx,
                    resolved_max_ctx,
                    npu_wait_ms,
                )
            },
            || load_vulkan_model(weights.clone(), resolved_max_ctx, vk_cache, low_priority),
            || load_cpu_model(weights.clone()),
        ) {
            Ok(loaded) => loaded,
            Err((st, e)) => {
                set_last_error(e);
                return st;
            }
        };

        let vision_device = resolve_vision_device(route_opt, skip_routes, model.vision_device());
        let vision = if model.supports_vision() {
            vision_weights.map(|w| {
                Arc::new(VisionRuntime::new(
                    w,
                    vision_device,
                    num_threads,
                    vk_cache_path.clone(),
                    low_priority,
                ))
            })
        } else {
            None
        };

        let id_str = model_id_from_path(&model_path);
        let family_str = arch_family_name(arch);
        let meta = CachedModelMeta {
            id: CString::new(id_str.replace('\0', "_")).unwrap_or_else(|_| CString::new("model").unwrap()),
            name: CString::new(id_str.replace('\0', "_")).unwrap_or_else(|_| CString::new("model").unwrap()),
            family: CString::new(family_str).unwrap(),
            license: CString::new("").unwrap(),
            memory_bytes: estimate_model_memory_bytes(&model_path),
            max_context_len: loaded_max_ctx
                .unwrap_or(declared_max_ctx)
                .min(u32::MAX as usize) as u32,
            vocab_size: model.tokenizer().vocab.len().min(u32::MAX as usize) as u32,
            has_vision: vision.is_some() as i32,
            is_moe: is_moe as i32,
            max_loops: model.max_loops(),
            vtcm_bytes: model.vtcm_bytes(),
        };

        let eng = Box::new(AegonEngine {
            model,
            model_path,
            vision,
            coord: Arc::new(EngineCoordinator::new(active_route)),
            meta,
            num_threads,
            npu_wait_ms,
            loaded_max_ctx,
            speculative_enabled,
            standalone: Mutex::new(None),
        });
        // SAFETY: `out` is non-null.
        unsafe { *out = Box::into_raw(eng) };
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_unload(engine: *mut AegonEngine) {
    ffi_void_guard("aegon_unload", || {
        if !engine.is_null() {
            // SAFETY: `engine` was allocated by `aegon_load` via `Box::into_raw`.
            let boxed = unsafe { Box::from_raw(engine) };
            boxed.coord.close_and_drain();
            if let Some(mut slot) = boxed.standalone.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = slot.session.inner.pause_dsp_step_link();
                drop(slot);
            }
            boxed.model.force_yield_dsp();
            drop(boxed);
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_get_model_info(
    engine: *const AegonEngine,
    out: *mut AegonModelInfo,
) -> AegonStatus {
    ffi_status_guard("aegon_get_model_info", AegonStatus::ErrInternal, || {
        if engine.is_null() || out.is_null() {
            set_last_error("null argument to aegon_get_model_info");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `engine` and `out` are non-null.
        let eng = unsafe { &*engine };
        // SAFETY: `out` starts with `struct_size: usize`.
        let caller_size = unsafe { *out.cast::<usize>() };
        let info = AegonModelInfo {
            struct_size: std::mem::size_of::<AegonModelInfo>(),
            id: eng.meta.id.as_ptr(),
            name: eng.meta.name.as_ptr(),
            family: eng.meta.family.as_ptr(),
            license: eng.meta.license.as_ptr(),
            memory_bytes: eng.meta.memory_bytes,
            route: eng.coord.route(),
            max_context_len: eng.meta.max_context_len,
            vocab_size: eng.meta.vocab_size,
            has_vision: eng.meta.has_vision,
            is_moe: eng.meta.is_moe,
            max_loops: eng.meta.max_loops,
            vtcm_bytes: eng.meta.vtcm_bytes,
        };
        // SAFETY: `out` points to caller's `aegon_model_info` buffer.
        unsafe { write_versioned_struct(out, caller_size, info) };
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_generate(
    engine: *mut AegonEngine,
    p: *const AegonGenerateParams,
    out: *mut AegonResult,
) -> AegonStatus {
    ffi_status_guard("aegon_generate", AegonStatus::ErrInternal, || {
        if engine.is_null() || p.is_null() {
            set_last_error("null argument to aegon_generate");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `p` is non-null and validated via `struct_size`.
        let params = match unsafe { read_versioned_struct(p) } {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(format!("invalid aegon_generate_params: {msg}"));
                return AegonStatus::ErrInvalidUse;
            }
        };
        let Ok(spec_mode) = AegonSpeculativeMode::try_from(params.speculative_mode) else {
            set_last_error(format!(
                "invalid speculative_mode value: {}",
                params.speculative_mode
            ));
            return AegonStatus::ErrInvalidUse;
        };
        if !params.temperature.is_finite() || !params.top_p.is_finite() {
            set_last_error("non-finite sampling parameter in aegon_generate");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `engine` is non-null.
        let eng = unsafe { &*engine };
        let job_id = eng.coord.resolve_job_id(params.job);
        let _job_guard = match eng.coord.begin_job(job_id) {
            Ok(g) => g,
            Err(st) => return st,
        };

        let spec_enabled = resolve_session_speculative(spec_mode, eng.speculative_enabled);
        let req_ctx = if params.max_context_len == 0 {
            eng.loaded_max_ctx.unwrap_or(2048)
        } else {
            params.max_context_len as usize
        };
        let max_ctx = match eng.loaded_max_ctx {
            Some(limit) => req_ctx.min(limit),
            None => req_ctx,
        };

        let mut slot = eng.standalone.lock().unwrap_or_else(|e| e.into_inner());
        let needs_new = slot
            .as_ref()
            .is_none_or(|s| s.max_ctx != max_ctx || s.speculative_enabled != spec_enabled);
        if needs_new {
            let sess_opts = AegonSessionOpts {
                struct_size: std::mem::size_of::<AegonSessionOpts>(),
                max_context_len: max_ctx as u32,
                temperature: params.temperature,
                top_p: params.top_p,
                top_k: params.top_k,
                seed: params.seed,
                speculative_mode: params.speculative_mode,
            };
            match create_session_box(eng, &sess_opts) {
                Ok(session) => {
                    *slot = Some(StandaloneSessionSlot {
                        max_ctx,
                        speculative_enabled: spec_enabled,
                        session,
                    });
                }
                Err((st, msg)) => {
                    set_last_error(msg);
                    return st;
                }
            }
        }
        let s = &mut *slot.as_mut().unwrap().session;
        reset_session_inner(s);
        s.sampler = Sampler::new(
            params.temperature,
            params.top_k as usize,
            params.top_p,
            params.seed,
        );
        // SAFETY: `params` pointers and `out` are validated inside `run_generate_locked`.
        let st = unsafe { run_generate_locked(s, job_id, &params, out) };
        reset_session_inner(s);
        st
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_cancel(engine: *mut AegonEngine, job: i64) {
    ffi_void_guard("aegon_cancel", || {
        if !engine.is_null() {
            // SAFETY: `engine` is non-null.
            unsafe { &*engine }.coord.cancel(job);
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_yield(engine: *mut AegonEngine, timeout_ms: i32) -> AegonStatus {
    ffi_status_guard("aegon_yield", AegonStatus::ErrInternal, || {
        if engine.is_null() {
            set_last_error("null engine passed to aegon_yield");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `engine` is non-null.
        unsafe { &*engine }.coord.yield_hardware(timeout_ms)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_resume(engine: *mut AegonEngine) -> AegonStatus {
    ffi_status_guard("aegon_resume", AegonStatus::ErrInternal, || {
        if engine.is_null() {
            set_last_error("null engine passed to aegon_resume");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `engine` is non-null.
        unsafe { &*engine }.coord.resume_hardware()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_hardware_listener_set(
    engine: *mut AegonEngine,
    fn_ptr: AegonHardwareFn,
    user: *mut c_void,
) {
    ffi_void_guard("aegon_hardware_listener_set", || {
        if !engine.is_null() {
            // SAFETY: `engine` is non-null.
            unsafe { &*engine }.coord.set_hardware_listener(fn_ptr, user);
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_active_route(engine: *const AegonEngine) -> AegonRoute {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if engine.is_null() {
            AegonRoute::Auto
        } else {
            // SAFETY: `engine` is non-null.
            unsafe { &*engine }.coord.route()
        }
    }))
    .unwrap_or(AegonRoute::Auto)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_is_hardware_yielded(engine: *const AegonEngine) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `engine` is null-checked before dereferencing.
        (!engine.is_null() && unsafe { &*engine }.coord.is_yielded()) as i32
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_trim_memory(level: i32) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        aegon_core::moe_ram_tier::trim_all_ram_tiers(level)
    }))
    .unwrap_or(0)
}
