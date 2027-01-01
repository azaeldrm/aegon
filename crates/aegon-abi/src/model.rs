use super::*;

pub(super) enum ModelInner {
    Gemma4Cpu(Arc<Gemma4CpuModel>),
    Gemma4Hexagon(Arc<Gemma4HexagonModel>),
    Gemma4Vulkan(Arc<Gemma4VulkanModel>),
    Qwen35Cpu(Arc<Qwen35CpuModel>),
    Qwen35Hexagon(Arc<Qwen35HexagonModel>),
    Qwen35Vulkan(Arc<Qwen35VulkanModel>),
    Qwen4MoeCpu(Arc<Qwen4MoeCpuModel>),
    Qwen4MoeHexagon(Arc<Qwen4MoeHexagonModel>),
    Qwen4MoeVulkan(Arc<Qwen4MoeVulkanModel>),
    Dory2Cpu(Arc<Dory2CpuModel>),
    Dory2Hexagon(Arc<Dory2HexagonModel>),
    Dory2Vulkan(Arc<Dory2VulkanModel>),
}

impl ModelInner {
    pub(super) fn supports_vision(&self) -> bool {
        matches!(
            self,
            ModelInner::Gemma4Cpu(_)
                | ModelInner::Gemma4Hexagon(_)
                | ModelInner::Gemma4Vulkan(_)
                | ModelInner::Qwen35Cpu(_)
                | ModelInner::Qwen35Hexagon(_)
                | ModelInner::Qwen35Vulkan(_)
        )
    }

    pub(super) fn vision_device(&self) -> VisionDevice {
        match self {
            ModelInner::Gemma4Cpu(_)
            | ModelInner::Qwen35Cpu(_)
            | ModelInner::Qwen4MoeCpu(_)
            | ModelInner::Dory2Cpu(_) => VisionDevice::Cpu,
            ModelInner::Gemma4Vulkan(m) => VisionDevice::Vulkan(Some(Arc::clone(&m.vk))),
            ModelInner::Qwen35Vulkan(m) => VisionDevice::Vulkan(Some(Arc::clone(&m.vk))),
            ModelInner::Dory2Vulkan(m) => VisionDevice::Vulkan(Some(Arc::clone(&m.vk))),
            ModelInner::Gemma4Hexagon(_)
            | ModelInner::Qwen35Hexagon(_)
            | ModelInner::Qwen4MoeHexagon(_)
            | ModelInner::Qwen4MoeVulkan(_)
            | ModelInner::Dory2Hexagon(_) => VisionDevice::Vulkan(None),
        }
    }

    pub(super) fn tokenizer(&self) -> &AegonTokenizer {
        match self {
            ModelInner::Gemma4Cpu(m) => &m.tokenizer,
            ModelInner::Gemma4Hexagon(m) => &m.tokenizer,
            ModelInner::Gemma4Vulkan(m) => &m.tokenizer,
            ModelInner::Qwen35Cpu(m) => &m.tokenizer,
            ModelInner::Qwen35Hexagon(m) => &m.tokenizer,
            ModelInner::Qwen35Vulkan(m) => &m.tokenizer,
            ModelInner::Qwen4MoeCpu(m) => &m.tokenizer,
            ModelInner::Qwen4MoeHexagon(m) => &m.tokenizer,
            ModelInner::Qwen4MoeVulkan(m) => &m.tokenizer,
            ModelInner::Dory2Cpu(m) => &m.tokenizer,
            ModelInner::Dory2Hexagon(m) => &m.tokenizer,
            ModelInner::Dory2Vulkan(m) => &m.tokenizer,
        }
    }

    pub(super) fn vtcm_bytes(&self) -> u64 {
        match self {
            ModelInner::Gemma4Hexagon(m) => m.vtcm_bytes,
            ModelInner::Qwen35Hexagon(m) => m.vtcm_bytes,
            ModelInner::Qwen4MoeHexagon(m) => m.vtcm_bytes,
            ModelInner::Dory2Hexagon(m) => m.vtcm_bytes(),
            _ => 0,
        }
    }

    pub(super) fn max_loops(&self) -> u32 {
        match self {
            ModelInner::Dory2Cpu(m) => m.cfg.max_loops as u32,
            ModelInner::Dory2Hexagon(m) => m.cfg.max_loops as u32,
            ModelInner::Dory2Vulkan(m) => m.cfg.max_loops as u32,
            _ => 1,
        }
    }

    pub(super) fn force_yield_dsp(&self) {
        match self {
            ModelInner::Gemma4Hexagon(m) => m.force_yield_dsp(),
            ModelInner::Qwen35Hexagon(m) => m.force_yield_dsp(),
            ModelInner::Qwen4MoeHexagon(m) => m.force_yield_dsp(),
            ModelInner::Dory2Hexagon(m) => m.force_yield_dsp(),
            _ => {}
        }
    }
}

pub(super) fn declared_model_max_context(weights: &WeightSource, path: &Path) -> Option<usize> {
    fn from_config_bytes(bytes: &[u8]) -> Option<usize> {
        let root = aegon_core::json::parse_json(bytes).ok()?;
        let tc = root.get("text_config").unwrap_or(&root);
        for key in ["max_position_embeddings", "max_seq_len", "context_length"] {
            if let Some(n) = tc.get(key).and_then(|v| v.as_usize())
                && n > 0
            {
                return Some(n);
            }
        }
        if root.get("text_config").is_some() {
            for key in ["max_position_embeddings", "max_seq_len", "context_length"] {
                if let Some(n) = root.get(key).and_then(|v| v.as_usize())
                    && n > 0
                {
                    return Some(n);
                }
            }
        }
        None
    }

    match weights {
        WeightSource::Aegon(f) => from_config_bytes(f.config_bytes()),
        WeightSource::Gguf(g) => {
            for (k, v) in &g.metadata {
                if k.ends_with(".context_length")
                    && let Some(n) = v.as_usize()
                    && n > 0
                {
                    return Some(n);
                }
            }
            None
        }
        WeightSource::HfSafetensors(_) => {
            let cfg_bytes = std::fs::read(path.join("config.json")).ok()?;
            from_config_bytes(&cfg_bytes)
        }
    }
}

pub(super) fn estimate_model_memory_bytes(path: &Path) -> i64 {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.is_file() {
            return meta.len().min(i64::MAX as u64) as i64;
        }
        if meta.is_dir()
            && let Ok(rd) = std::fs::read_dir(path)
        {
            let mut total = 0u64;
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "safetensors")
                    && let Ok(m) = entry.metadata()
                {
                    total = total.saturating_add(m.len());
                }
            }
            return total.min(i64::MAX as u64) as i64;
        }
    }
    0
}

pub(super) fn model_id_from_path(path: &Path) -> String {
    path.file_stem()
        .or_else(|| path.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "model".to_string())
}

pub(super) fn arch_family_name(arch: ModelArch) -> &'static str {
    match arch {
        ModelArch::Gemma4 => "gemma4",
        ModelArch::Qwen35 => "qwen35",
        ModelArch::GqaDense => "gqa_dense",
        ModelArch::Qwen4Moe => "qwen4",
        ModelArch::Dory2 => "dory2",
    }
}

pub(super) fn is_moe_weights(weights: &WeightSource) -> bool {
    match weights.arch() {
        ModelArch::Qwen4Moe => true,
        ModelArch::Qwen35 | ModelArch::GqaDense => weights
            .load_qwen35_config()
            .ok()
            .and_then(|c| c.moe.map(|m| m.first_moe_layer < c.num_hidden_layers))
            .unwrap_or(false),
        ModelArch::Gemma4 | ModelArch::Dory2 => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_verify_model(model: *const c_char) -> AegonStatus {
    ffi_status_guard("aegon_verify_model", AegonStatus::ErrInternal, || {
        if model.is_null() {
            set_last_error("null model path passed to aegon_verify_model");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `model` is non-null NUL-terminated C string per caller contract.
        let path_str = unsafe { CStr::from_ptr(model) }.to_string_lossy();
        if path_str.is_empty() {
            set_last_error("empty model path passed to aegon_verify_model");
            return AegonStatus::ErrModelInvalid;
        }
        let path = Path::new(path_str.as_ref());
        let weights = match WeightSource::open(path) {
            Ok(w) => w,
            Err(e) => {
                set_last_error(e);
                return AegonStatus::ErrModelInvalid;
            }
        };
        let cfg_res: Result<(), String> = match weights.arch() {
            ModelArch::Gemma4 => weights.load_gemma4_config().map(|_| ()),
            ModelArch::Qwen35 | ModelArch::GqaDense => weights.load_qwen35_config().map(|_| ()),
            ModelArch::Qwen4Moe => weights.load_qwen4_moe_config().map(|_| ()),
            ModelArch::Dory2 => weights.load_dory2_config().map(|_| ()),
        };
        if let Err(e) = cfg_res {
            set_last_error(e);
            return AegonStatus::ErrModelInvalid;
        }
        if let Err(e) = VisionWeights::from_model(&weights) {
            set_last_error(e);
            return AegonStatus::ErrModelInvalid;
        }
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_has_vision(engine: *const AegonEngine) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `engine` is null-checked before dereferencing.
        (!engine.is_null() && unsafe { &*engine }.vision.is_some()) as i32
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_max_context(
    route: c_int,
    model_path: *const c_char,
    out_max_context: *mut u32,
) -> AegonStatus {
    ffi_status_guard("aegon_model_max_context", AegonStatus::ErrInternal, || {
        // SAFETY: pointers are validated inside `aegon_model_max_context_inner`.
        unsafe { aegon_model_max_context_inner(route, model_path, out_max_context) }
    })
}

unsafe fn aegon_model_max_context_inner(
    route: c_int,
    model_path: *const c_char,
    out_max_context: *mut u32,
) -> AegonStatus {
    if !out_max_context.is_null() {
        // SAFETY: `out_max_context` is non-null.
        unsafe { *out_max_context = 0 };
    }
    if model_path.is_null() || out_max_context.is_null() {
        set_last_error("null argument to aegon_model_max_context");
        return AegonStatus::ErrInvalidUse;
    }
    let Ok(route) = AegonRoute::try_from(route) else {
        set_last_error(format!("invalid route enum value: {route}"));
        return AegonStatus::ErrInvalidUse;
    };
    // SAFETY: `model_path` is non-null NUL-terminated string.
    let path_str = unsafe { CStr::from_ptr(model_path) }.to_string_lossy();
    let path = Path::new(path_str.as_ref());
    let weights = match WeightSource::open(path) {
        Ok(w) => w,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrModelInvalid;
        }
    };

    match route {
        AegonRoute::Npu => match hexagon_model_limit_and_moe(&weights) {
            Ok((limit, _)) if limit > 0 => {
                // SAFETY: `out_max_context` is non-null.
                unsafe { *out_max_context = limit.min(u32::MAX as usize) as u32 };
                AegonStatus::Ok
            }
            Ok((0, _)) => {
                set_last_error("model does not fit on Hexagon (largest usable context: 0)");
                AegonStatus::ErrHardwareFailed
            }
            Ok(_) => unreachable!(),
            Err(e) => {
                set_last_error(e);
                AegonStatus::ErrHardwareFailed
            }
        },
        AegonRoute::Gpu | AegonRoute::Cpu | AegonRoute::Auto => {
            let declared = declared_model_max_context(&weights, path).unwrap_or(0);
            // SAFETY: `out_max_context` is non-null.
            unsafe { *out_max_context = declared.min(u32::MAX as usize) as u32 };
            AegonStatus::Ok
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_tokenize(
    engine: *const AegonEngine,
    text: *const c_char,
    text_len: usize,
    add_bos: i32,
    out_tokens: *mut i32,
    max_tokens: usize,
    out_count: *mut usize,
) -> AegonStatus {
    ffi_status_guard("aegon_tokenize", AegonStatus::ErrInternal, || {
        if engine.is_null()
            || text.is_null()
            || out_count.is_null()
            || !valid_slice_len::<u8>(text_len)
            || (!out_tokens.is_null() && !valid_slice_len::<i32>(max_tokens))
        {
            set_last_error("invalid argument to aegon_tokenize");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `engine`, `text`, and `out_count` were null- and length-checked above.
        let eng = unsafe { &*engine };
        // SAFETY: `text` has `text_len` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(text.cast::<u8>(), text_len) };
        let s = String::from_utf8_lossy(bytes);
        let ids = eng.model.tokenizer().encode(&s, add_bos != 0);
        // SAFETY: `out_count` is non-null.
        unsafe { *out_count = ids.len() };
        if !out_tokens.is_null() {
            let copy = ids.len().min(max_tokens);
            for (i, &id) in ids.iter().take(copy).enumerate() {
                // SAFETY: `i < copy <= max_tokens` within caller buffer.
                unsafe { *out_tokens.add(i) = id as i32 };
            }
        }
        AegonStatus::Ok
    })
}
