//! `aegon_engine_*`: backend choice and context limits.

use super::*;

pub struct AegonEngine {
    pub(super) backend: AegonBackend,
    pub(super) num_threads: usize,
    pub(super) dsp_lib_dir: String,
    pub(super) vk_cache_path: Option<PathBuf>,
    pub(super) max_context_len: usize,
    /// Explicit context request from `AegonEngineOpts::max_context_len` or `AEGON_MAX_CTX`
    /// (`0` when neither was provided).
    requested_max_context_len: usize,
    pub(super) speculative_enabled: bool,
    /// Experts per token for models loaded next; 0 = env, else the model's default.
    pub(super) moe_top_k: AtomicU32,
}

fn resolve_engine_vk_cache_path(opt_path: Option<String>) -> Option<PathBuf> {
    if let Some(p) = opt_path {
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    std::env::var("AEGON_VK_CACHE_PATH")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

const DEFAULT_ENGINE_MAX_CTX: usize = 8192;
const DEFAULT_HEXAGON_DENSE_CTX: usize = 8192;
const DEFAULT_HEXAGON_MOE_CTX: usize = 4096;

/// Returns `(requested, resolved_default)` where `requested` is `0` when neither
/// `opts.max_context_len` nor `AEGON_MAX_CTX` specified a context length, and
/// `resolved_default` is the engine context cap used by Vulkan (defaulting to 8192).
pub(super) fn resolve_engine_max_ctx_with_env(opt_max_ctx: u32, env_max_ctx: Option<&str>) -> (usize, usize) {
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

/// Pure Hexagon / Hybrid context selection helper.
///
/// - Explicit request (`requested > 0`, from `opts.max_context_len` or `AEGON_MAX_CTX`):
///   used as is; fails with a clear error naming both `requested` and `model_limit` if
///   `requested > model_limit`. Never clamps silently.
/// - No request (`requested == 0`): dense models use `min(engine_default, 8192, model_limit)`;
///   MoE models use `min(engine_default, 4096, model_limit)` so the routed-expert cache retains
///   its slots by default.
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

/// Metadata-only query for a model's Hexagon maximum context and whether it is MoE.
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
    }
}

pub(super) fn resolve_hexagon_ctx_for_engine(
    weights: &WeightSource,
    eng: &AegonEngine,
) -> Result<usize, String> {
    let (limit, is_moe) = hexagon_model_limit_and_moe(weights)?;
    choose_hexagon_max_ctx(
        eng.requested_max_context_len,
        eng.max_context_len,
        limit,
        is_moe,
    )
}

/// `true` for the Android x86_64 (emulator) build, which runs on the CPU backend only.
const CPU_ONLY_BUILD: bool = cfg!(all(target_os = "android", target_arch = "x86_64"));

/// Backend an engine actually uses in this build. A CPU-only build resolves `Auto` to `Cpu` up
/// front (never probing FastRPC or an emulator's Vulkan driver) and rejects accelerator requests.
pub(super) fn resolve_build_backend(backend: AegonBackend, cpu_only: bool) -> Result<AegonBackend, String> {
    match backend {
        AegonBackend::Auto if cpu_only => Ok(AegonBackend::Cpu),
        AegonBackend::Hexagon | AegonBackend::Vulkan | AegonBackend::Hybrid if cpu_only => Err(format!(
            "backend {backend:?} is not supported in the Android x86_64 build (CPU only); use AUTO or CPU"
        )),
        other => Ok(other),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_engine_create(
    opts: *const AegonEngineOpts,
    out_engine: *mut *mut AegonEngine,
) -> AegonStatus {
    ffi_status_guard("aegon_engine_create", AegonStatus::ErrBackend, || {
        if out_engine.is_null() {
            set_last_error("out_engine is NULL");
            return AegonStatus::ErrInvalidArg;
        }
        let (backend, num_threads, dsp_dir, vk_cache_opt, max_ctx_opt, spec_mode) = if opts.is_null() {
            (
                AegonBackend::Auto,
                0usize,
                String::new(),
                None,
                0u32,
                AegonSpeculativeMode::Default,
            )
        } else {
            // Read via RawAegonEngineOpts so an invalid C enum value is validated cleanly without UB.
            let raw = unsafe { &*opts.cast::<RawAegonEngineOpts>() };
            let backend = match AegonBackend::try_from(raw.backend) {
                Ok(b) => b,
                Err(()) => {
                    set_last_error(format!("invalid backend enum value: {}", raw.backend));
                    return AegonStatus::ErrInvalidArg;
                }
            };
            let spec_mode = match AegonSpeculativeMode::try_from(raw.speculative_mode) {
                Ok(m) => m,
                Err(()) => {
                    set_last_error(format!(
                        "invalid speculative_mode value: {}",
                        raw.speculative_mode
                    ));
                    return AegonStatus::ErrInvalidArg;
                }
            };
            let dir = if raw.dsp_lib_dir.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(raw.dsp_lib_dir) }
                    .to_string_lossy()
                    .into_owned()
            };
            let vk_cache = if raw.vk_cache_path.is_null() {
                None
            } else {
                Some(
                    unsafe { CStr::from_ptr(raw.vk_cache_path) }
                        .to_string_lossy()
                        .into_owned(),
                )
            };
            (
                backend,
                raw.num_threads as usize,
                dir,
                vk_cache,
                raw.max_context_len,
                spec_mode,
            )
        };
        let backend = match resolve_build_backend(backend, CPU_ONLY_BUILD) {
            Ok(b) => b,
            Err(e) => {
                set_last_error(e);
                return AegonStatus::ErrBackend;
            }
        };
        let (requested_max_ctx, resolved_max_ctx) = resolve_engine_max_ctx(max_ctx_opt);
        let eng = Box::new(AegonEngine {
            backend,
            num_threads,
            dsp_lib_dir: dsp_dir,
            vk_cache_path: resolve_engine_vk_cache_path(vk_cache_opt),
            max_context_len: resolved_max_ctx,
            requested_max_context_len: requested_max_ctx,
            speculative_enabled: resolve_engine_speculative(spec_mode),
            moe_top_k: AtomicU32::new(0),
        });
        unsafe { *out_engine = Box::into_raw(eng) };
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_engine_destroy(engine: *mut AegonEngine) {
    ffi_void_guard("aegon_engine_destroy", || {
        if !engine.is_null() {
            unsafe { drop(Box::from_raw(engine)) };
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_engine_set_moe_top_k(engine: *mut AegonEngine, top_k: u32) -> AegonStatus {
    ffi_status_guard("aegon_engine_set_moe_top_k", AegonStatus::ErrBackend, || {
        if engine.is_null() {
            set_last_error("null engine passed to aegon_engine_set_moe_top_k");
            return AegonStatus::ErrInvalidArg;
        }
        unsafe { &*engine }.moe_top_k.store(top_k, Ordering::Relaxed);
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_trim_memory(level: i32) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        aegon_core::moe_ram_tier::trim_all_ram_tiers(level)
    }))
    .unwrap_or(0)
}
