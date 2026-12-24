use super::*;

pub(super) enum ModelInner {
    Gemma4Cpu(Arc<Gemma4CpuModel>),
    Gemma4Hexagon(Arc<Gemma4HexagonModel>),
    Gemma4Vulkan(Arc<Gemma4VulkanModel>),
    Gemma4Hybrid(HybridModelSlot<Gemma4VulkanModel, Gemma4HexagonModel>),
    Gemma4StagedHybrid(Arc<Gemma4StagedHybridModel>),
    Qwen35Cpu(Arc<Qwen35CpuModel>),
    Qwen35Hexagon(Arc<Qwen35HexagonModel>),
    Qwen35Vulkan(Arc<Qwen35VulkanModel>),
    Qwen35Hybrid(HybridModelSlot<Qwen35VulkanModel, Qwen35HexagonModel>),
    Qwen35StagedHybrid(Arc<Qwen35StagedHybridModel>),
    Qwen4MoeCpu(Arc<Qwen4MoeCpuModel>),
    Qwen4MoeHexagon(Arc<Qwen4MoeHexagonModel>),
    Qwen4MoeVulkan(Arc<Qwen4MoeVulkanModel>),
    Qwen4MoeHybrid(Arc<Qwen4MoeHybridModel>),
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
                | ModelInner::Gemma4Hybrid(_)
                | ModelInner::Qwen35Cpu(_)
                | ModelInner::Qwen35Hexagon(_)
                | ModelInner::Qwen35Vulkan(_)
                | ModelInner::Qwen35Hybrid(_)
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
            ModelInner::Gemma4Hybrid(p) => VisionDevice::Vulkan(p.acquire_prefill().map(|m| Arc::clone(&m.vk))),
            ModelInner::Qwen35Hybrid(p) => VisionDevice::Vulkan(p.acquire_prefill().map(|m| Arc::clone(&m.vk))),
            ModelInner::Gemma4Hexagon(_)
            | ModelInner::Gemma4StagedHybrid(_)
            | ModelInner::Qwen35Hexagon(_)
            | ModelInner::Qwen35StagedHybrid(_)
            | ModelInner::Qwen4MoeHexagon(_)
            | ModelInner::Qwen4MoeVulkan(_)
            | ModelInner::Qwen4MoeHybrid(_)
            | ModelInner::Dory2Hexagon(_) => VisionDevice::Vulkan(None),
        }
    }

    pub(super) fn tokenizer(&self) -> &AegonTokenizer {
        match self {
            ModelInner::Gemma4Cpu(m) => &m.tokenizer,
            ModelInner::Gemma4Hexagon(m) => &m.tokenizer,
            ModelInner::Gemma4Vulkan(m) => &m.tokenizer,
            ModelInner::Gemma4Hybrid(p) => &p.decode.tokenizer,
            ModelInner::Gemma4StagedHybrid(m) => &m.tokenizer,
            ModelInner::Qwen35Cpu(m) => &m.tokenizer,
            ModelInner::Qwen35Hexagon(m) => &m.tokenizer,
            ModelInner::Qwen35Vulkan(m) => &m.tokenizer,
            ModelInner::Qwen35Hybrid(p) => &p.decode.tokenizer,
            ModelInner::Qwen35StagedHybrid(m) => &m.tokenizer,
            ModelInner::Qwen4MoeCpu(m) => &m.tokenizer,
            ModelInner::Qwen4MoeHexagon(m) => &m.tokenizer,
            ModelInner::Qwen4MoeVulkan(m) => &m.tokenizer,
            ModelInner::Qwen4MoeHybrid(m) => &m.tokenizer,
            ModelInner::Dory2Cpu(m) => &m.tokenizer,
            ModelInner::Dory2Hexagon(m) => &m.tokenizer,
            ModelInner::Dory2Vulkan(m) => &m.tokenizer,
        }
    }
}

pub struct AegonModel {
    pub(super) inner: ModelInner,
    pub(super) model_path: PathBuf,
    pub(super) vision: Option<Arc<VisionRuntime>>,
    pub(super) num_threads: usize,
    pub(super) active_backend: AegonBackend,
    pub(super) loaded_max_ctx: Option<usize>,
    pub(super) speculative_enabled: bool,
}

fn declared_model_max_context(weights: &WeightSource, path: &Path) -> Option<usize> {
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_load(
    engine: *mut AegonEngine,
    aegon_path: *const c_char,
    out_model: *mut *mut AegonModel,
) -> AegonStatus {
    ffi_status_guard("aegon_model_load", AegonStatus::ErrBackend, || {
        let top_k = unsafe { engine.as_ref() }.map_or(0, |e| e.moe_top_k.load(Ordering::Relaxed));
        with_moe_top_k((top_k > 0).then_some(top_k as usize), || unsafe {
            aegon_model_load_inner(engine, aegon_path, out_model)
        })
    })
}

unsafe fn aegon_model_load_inner(
    engine: *mut AegonEngine,
    aegon_path: *const c_char,
    out_model: *mut *mut AegonModel,
) -> AegonStatus {
    if engine.is_null() || aegon_path.is_null() || out_model.is_null() {
        set_last_error("null argument to aegon_model_load");
        return AegonStatus::ErrInvalidArg;
    }
    let eng = unsafe { &*engine };
    let path_str = unsafe { CStr::from_ptr(aegon_path) }.to_string_lossy();
    let weights = match WeightSource::open(Path::new(path_str.as_ref())) {
        Ok(w) => w,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrIo;
        }
    };

    let vision_weights = match VisionWeights::from_model(&weights) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrFormat;
        }
    };
    let arch = weights.arch();
    if matches!(arch, ModelArch::Qwen35 | ModelArch::GqaDense) {
        let top_k = |c: Result<Qwen35Config, String>| c.map(|c| c.moe.map(|m| m.top_k));
        match (top_k(weights.load_qwen35_runtime_config()), top_k(weights.load_qwen35_config())) {
            (Ok(Some(run)), Ok(Some(trained))) if run != trained => {
                eprintln!("[aegon] experts per token: {run} (model trained with {trained})");
            }
            (Err(e), Ok(_)) => { set_last_error(e); return AegonStatus::ErrInvalidArg; }
            _ => {}
        }
    }
    let vk_max_ctx = eng.max_context_len;
    let vk_cache = eng.vk_cache_path.as_deref();
    let (inner, active_backend, loaded_max_ctx) = match arch {
        ModelArch::Gemma4 => match eng.backend {
            AegonBackend::Hexagon => {
                let hex_max_ctx = match resolve_hexagon_ctx_for_engine(&weights, eng) {
                    Ok(c) => c,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                match Gemma4HexagonModel::load(weights, &eng.dsp_lib_dir, hex_max_ctx) {
                    Ok(m) => (ModelInner::Gemma4Hexagon(Arc::new(m)), AegonBackend::Hexagon, Some(hex_max_ctx)),
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                }
            }
            AegonBackend::Vulkan => match with_vk_cache_path(vk_cache, || Gemma4VulkanModel::load(weights, vk_max_ctx)) {
                Ok(m) => (ModelInner::Gemma4Vulkan(Arc::new(m)), AegonBackend::Vulkan, Some(vk_max_ctx)),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Hybrid => {
                let hybrid_max_ctx = match resolve_hexagon_ctx_for_engine(&weights, eng) {
                    Ok(c) => c,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                let hex_pinned = match planned_gemma4_hexagon_bytes(&weights, hybrid_max_ctx) {
                    Ok(b) => b,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                let vk_pinned = if aegon_vulkan::vk_device_shares_system_ram() {
                    match aegon_vulkan::planned_gemma4_vulkan_bytes(&weights, hybrid_max_ctx) {
                        Ok(b) => b,
                        Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                    }
                } else {
                    0
                };
                let mode = match choose_hybrid_mode_live(
                    false,
                    vk_pinned,
                    hex_pinned,
                    Some("try --backend hexagon"),
                ) {
                    Ok(m) => m,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                match mode {
                    HybridMode::Simultaneous => {
                        let hm = match Gemma4HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, hybrid_max_ctx) {
                            Ok(m) => Arc::new(m),
                            Err(e) => { set_last_error(format!("hybrid hexagon load failed: {e}")); return AegonStatus::ErrBackend; }
                        };
                        let vm = match with_vk_cache_path(vk_cache, || Gemma4VulkanModel::load(weights, hybrid_max_ctx)) {
                            Ok(m) => Arc::new(m),
                            Err(e) => { set_last_error(format!("hybrid vulkan load failed: {e}")); return AegonStatus::ErrBackend; }
                        };
                        (ModelInner::Gemma4Hybrid(HybridModelSlot::new(vm, hm, hybrid_max_ctx)), AegonBackend::Hybrid, Some(hybrid_max_ctx))
                    }
                    HybridMode::Staged => {
                        match Gemma4StagedHybridModel::load_gemma4_with_vk_cache(
                            weights,
                            eng.dsp_lib_dir.clone(),
                            hybrid_max_ctx,
                            eng.vk_cache_path.clone(),
                        ) {
                            Ok(m) => (ModelInner::Gemma4StagedHybrid(Arc::new(m)), AegonBackend::Hybrid, Some(hybrid_max_ctx)),
                            Err(e) => { set_last_error(format!("hybrid staged load failed: {e}")); return AegonStatus::ErrBackend; }
                        }
                    }
                }
            }
            AegonBackend::Auto => {
                let hex_res = resolve_hexagon_ctx_for_engine(&weights, eng).and_then(|hex_ctx| {
                    Gemma4HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, hex_ctx)
                        .map(|m| (m, hex_ctx))
                });
                match hex_res {
                    Ok((m, hex_ctx)) => (ModelInner::Gemma4Hexagon(Arc::new(m)), AegonBackend::Hexagon, Some(hex_ctx)),
                    Err(hex_err) => match with_vk_cache_path(vk_cache, || Gemma4VulkanModel::load(weights.clone(), vk_max_ctx)) {
                        Ok(m) => (ModelInner::Gemma4Vulkan(Arc::new(m)), AegonBackend::Vulkan, Some(vk_max_ctx)),
                        Err(vk_err) => match Gemma4CpuModel::load(weights) {
                            Ok(m) => (ModelInner::Gemma4Cpu(Arc::new(m)), AegonBackend::Cpu, None),
                            Err(cpu_err) => {
                                set_last_error(format!(
                                    "all backends failed: hexagon: {hex_err}; vulkan: {vk_err}; cpu: {cpu_err}"
                                ));
                                return AegonStatus::ErrFormat;
                            }
                        },
                    },
                }
            }
            AegonBackend::Cpu => match Gemma4CpuModel::load(weights) {
                Ok(m) => (ModelInner::Gemma4Cpu(Arc::new(m)), AegonBackend::Cpu, None),
                Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
            },
        },
        ModelArch::Qwen35 | ModelArch::GqaDense => match eng.backend {
            AegonBackend::Hexagon => {
                let hex_max_ctx = match resolve_hexagon_ctx_for_engine(&weights, eng) {
                    Ok(c) => c,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                match Qwen35HexagonModel::load(weights, &eng.dsp_lib_dir, hex_max_ctx) {
                    Ok(m) => (ModelInner::Qwen35Hexagon(Arc::new(m)), AegonBackend::Hexagon, Some(hex_max_ctx)),
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                }
            }
            AegonBackend::Vulkan => match with_vk_cache_path(vk_cache, || Qwen35VulkanModel::load(weights, vk_max_ctx)) {
                Ok(m) => (ModelInner::Qwen35Vulkan(Arc::new(m)), AegonBackend::Vulkan, Some(vk_max_ctx)),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Hybrid => {
                let cfg = match weights.load_qwen35_runtime_config() {
                    Ok(c) => c,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
                };
                let is_moe = cfg
                    .moe
                    .as_ref()
                    .is_some_and(|m| m.first_moe_layer < cfg.num_hidden_layers);
                let hybrid_max_ctx = match resolve_hexagon_ctx_for_engine(&weights, eng) {
                    Ok(c) => c,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                let hex_pinned = match planned_qwen35_hexagon_bytes(&weights, hybrid_max_ctx) {
                    Ok(b) => b,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                let vk_pinned = if aegon_vulkan::vk_device_shares_system_ram() {
                    let plan = match aegon_vulkan::plan_qwen35_vulkan_budget(&weights, hybrid_max_ctx) {
                        Ok(p) => p,
                        Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                    };
                    if let Some(refusal) = plan.refusal {
                        set_last_error(refusal);
                        return AegonStatus::ErrBackend;
                    }
                    plan.total_planned_bytes
                } else {
                    0
                };
                let mode = match choose_hybrid_mode_live(
                    is_moe,
                    vk_pinned,
                    hex_pinned,
                    Some("try --backend hexagon"),
                ) {
                    Ok(m) => m,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                match mode {
                    HybridMode::Simultaneous => {
                        let hm = match Qwen35HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, hybrid_max_ctx) {
                            Ok(m) => Arc::new(m),
                            Err(e) => { set_last_error(format!("hybrid hexagon load failed: {e}")); return AegonStatus::ErrBackend; }
                        };
                        let vm = match with_vk_cache_path(vk_cache, || Qwen35VulkanModel::load(weights, hybrid_max_ctx)) {
                            Ok(m) => Arc::new(m),
                            Err(e) => { set_last_error(format!("hybrid vulkan load failed: {e}")); return AegonStatus::ErrBackend; }
                        };
                        (ModelInner::Qwen35Hybrid(HybridModelSlot::new(vm, hm, hybrid_max_ctx)), AegonBackend::Hybrid, Some(hybrid_max_ctx))
                    }
                    HybridMode::Staged => {
                        match Qwen35StagedHybridModel::load_qwen35_with_vk_cache(
                            weights,
                            eng.dsp_lib_dir.clone(),
                            hybrid_max_ctx,
                            eng.vk_cache_path.clone(),
                        ) {
                            Ok(m) => (ModelInner::Qwen35StagedHybrid(Arc::new(m)), AegonBackend::Hybrid, Some(hybrid_max_ctx)),
                            Err(e) => { set_last_error(format!("hybrid staged load failed: {e}")); return AegonStatus::ErrBackend; }
                        }
                    }
                }
            }
            AegonBackend::Auto => {
                let hex_res = resolve_hexagon_ctx_for_engine(&weights, eng).and_then(|hex_ctx| {
                    Qwen35HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, hex_ctx)
                        .map(|m| (m, hex_ctx))
                });
                match hex_res {
                    Ok((m, hex_ctx)) => (ModelInner::Qwen35Hexagon(Arc::new(m)), AegonBackend::Hexagon, Some(hex_ctx)),
                    Err(hex_err) => match with_vk_cache_path(vk_cache, || Qwen35VulkanModel::load(weights.clone(), vk_max_ctx)) {
                        Ok(m) => (ModelInner::Qwen35Vulkan(Arc::new(m)), AegonBackend::Vulkan, Some(vk_max_ctx)),
                        Err(vk_err) => match Qwen35CpuModel::load(weights) {
                            Ok(m) => (ModelInner::Qwen35Cpu(Arc::new(m)), AegonBackend::Cpu, None),
                            Err(cpu_err) => {
                                set_last_error(format!(
                                    "all backends failed: hexagon: {hex_err}; vulkan: {vk_err}; cpu: {cpu_err}"
                                ));
                                return AegonStatus::ErrFormat;
                            }
                        },
                    },
                }
            }
            AegonBackend::Cpu => match Qwen35CpuModel::load(weights) {
                Ok(m) => (ModelInner::Qwen35Cpu(Arc::new(m)), AegonBackend::Cpu, None),
                Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
            },
        },
        ModelArch::Qwen4Moe => match eng.backend {
            AegonBackend::Hexagon => {
                let hex_max_ctx = match resolve_hexagon_ctx_for_engine(&weights, eng) {
                    Ok(c) => c,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                match Qwen4MoeHexagonModel::load(weights, &eng.dsp_lib_dir, hex_max_ctx) {
                    Ok(m) => (ModelInner::Qwen4MoeHexagon(Arc::new(m)), AegonBackend::Hexagon, Some(hex_max_ctx)),
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                }
            }
            AegonBackend::Vulkan => match with_vk_cache_path(vk_cache, || Qwen4MoeVulkanModel::load(weights, vk_max_ctx)) {
                Ok(m) => (ModelInner::Qwen4MoeVulkan(Arc::new(m)), AegonBackend::Vulkan, Some(vk_max_ctx)),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Hybrid => {
                let hybrid_max_ctx = match resolve_hexagon_ctx_for_engine(&weights, eng) {
                    Ok(c) => c,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                let hex_pinned = match planned_qwen4_moe_hexagon_bytes(&weights, hybrid_max_ctx) {
                    Ok(b) => b,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                let vk_pinned = if aegon_vulkan::vk_device_shares_system_ram() {
                    match aegon_vulkan::planned_qwen4_moe_vulkan_bytes(&weights, hybrid_max_ctx) {
                        Ok(b) => b,
                        Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                    }
                } else {
                    0
                };
                if let Err(e) = choose_hybrid_mode_live(
                    true,
                    vk_pinned,
                    hex_pinned,
                    Some("try --backend hexagon"),
                ) {
                    set_last_error(e);
                    return AegonStatus::ErrBackend;
                }
                match Qwen4MoeHybridModel::load_qwen4_moe_with_vk_cache(
                    weights,
                    eng.dsp_lib_dir.clone(),
                    hybrid_max_ctx,
                    eng.vk_cache_path.clone(),
                ) {
                    Ok(m) => (ModelInner::Qwen4MoeHybrid(Arc::new(m)), AegonBackend::Hybrid, Some(hybrid_max_ctx)),
                    Err(e) => { set_last_error(format!("hybrid moe model load failed: {e}")); return AegonStatus::ErrBackend; }
                }
            }
            AegonBackend::Auto => {
                let hex_res = resolve_hexagon_ctx_for_engine(&weights, eng).and_then(|hex_ctx| {
                    Qwen4MoeHexagonModel::load(weights.clone(), &eng.dsp_lib_dir, hex_ctx)
                        .map(|m| (m, hex_ctx))
                });
                match hex_res {
                    Ok((m, hex_ctx)) => (ModelInner::Qwen4MoeHexagon(Arc::new(m)), AegonBackend::Hexagon, Some(hex_ctx)),
                    Err(hex_err) => match with_vk_cache_path(vk_cache, || Qwen4MoeVulkanModel::load(weights.clone(), vk_max_ctx)) {
                        Ok(m) => (ModelInner::Qwen4MoeVulkan(Arc::new(m)), AegonBackend::Vulkan, Some(vk_max_ctx)),
                        Err(vk_err) => match Qwen4MoeCpuModel::load(weights) {
                            Ok(m) => (ModelInner::Qwen4MoeCpu(Arc::new(m)), AegonBackend::Cpu, None),
                            Err(cpu_err) => {
                                set_last_error(format!(
                                    "all backends failed: hexagon: {hex_err}; vulkan: {vk_err}; cpu: {cpu_err}"
                                ));
                                return AegonStatus::ErrFormat;
                            }
                        },
                    },
                }
            }
            AegonBackend::Cpu => match Qwen4MoeCpuModel::load(weights) {
                Ok(m) => (ModelInner::Qwen4MoeCpu(Arc::new(m)), AegonBackend::Cpu, None),
                Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
            },
        },
        ModelArch::Dory2 => match eng.backend {
            AegonBackend::Hexagon => {
                let hex_max_ctx = match resolve_hexagon_ctx_for_engine(&weights, eng) {
                    Ok(c) => c,
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                };
                match Dory2HexagonModel::load(weights, &eng.dsp_lib_dir, hex_max_ctx) {
                    Ok(m) => (ModelInner::Dory2Hexagon(Arc::new(m)), AegonBackend::Hexagon, Some(hex_max_ctx)),
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                }
            }
            AegonBackend::Hybrid => {
                set_last_error("Dory2 Hybrid backend is not supported yet");
                return AegonStatus::ErrBackend;
            }
            AegonBackend::Vulkan => {
                if aegon_vulkan::vk_device_shares_system_ram() {
                    let planned = match aegon_vulkan::planned_dory2_vulkan_bytes(&weights, vk_max_ctx) {
                        Ok(b) => b,
                        Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                    };
                    if let Err(e) = aegon_core::mem_guard::check_pinned_memory(planned, None) {
                        set_last_error(e);
                        return AegonStatus::ErrBackend;
                    }
                }
                match with_vk_cache_path(vk_cache, || Dory2VulkanModel::load(weights, vk_max_ctx)) {
                    Ok(m) => (ModelInner::Dory2Vulkan(Arc::new(m)), AegonBackend::Vulkan, Some(vk_max_ctx)),
                    Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
                }
            }
            AegonBackend::Auto => {
                let hex_res = resolve_hexagon_ctx_for_engine(&weights, eng).and_then(|hex_ctx| {
                    Dory2HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, hex_ctx)
                        .map(|m| (m, hex_ctx))
                });
                match hex_res {
                    Ok((m, hex_ctx)) => (ModelInner::Dory2Hexagon(Arc::new(m)), AegonBackend::Hexagon, Some(hex_ctx)),
                    Err(hex_err) => {
                        let vk_res = (|| -> Result<Dory2VulkanModel, String> {
                            if aegon_vulkan::vk_device_shares_system_ram() {
                                let planned = aegon_vulkan::planned_dory2_vulkan_bytes(&weights, vk_max_ctx)?;
                                aegon_core::mem_guard::check_pinned_memory(planned, None)?;
                            }
                            with_vk_cache_path(vk_cache, || Dory2VulkanModel::load(weights.clone(), vk_max_ctx))
                        })();
                        match vk_res {
                            Ok(m) => (ModelInner::Dory2Vulkan(Arc::new(m)), AegonBackend::Vulkan, Some(vk_max_ctx)),
                            Err(vk_err) => match Dory2CpuModel::load(weights) {
                                Ok(m) => (ModelInner::Dory2Cpu(Arc::new(m)), AegonBackend::Cpu, None),
                                Err(cpu_err) => {
                                    set_last_error(format!(
                                        "all backends failed: hexagon: {hex_err}; vulkan: {vk_err}; cpu: {cpu_err}"
                                    ));
                                    return AegonStatus::ErrFormat;
                                }
                            },
                        }
                    }
                }
            }
            AegonBackend::Cpu => match Dory2CpuModel::load(weights) {
                Ok(m) => (ModelInner::Dory2Cpu(Arc::new(m)), AegonBackend::Cpu, None),
                Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
            },
        },
    };

    let vision = if inner.supports_vision() {
        vision_weights.map(|w| {
            Arc::new(VisionRuntime::new(
                w,
                inner.vision_device(),
                eng.num_threads,
                eng.vk_cache_path.clone(),
            ))
        })
    } else {
        None
    };
    let model = Box::new(AegonModel {
        inner,
        model_path: PathBuf::from(path_str.as_ref()),
        vision,
        num_threads: eng.num_threads,
        active_backend,
        loaded_max_ctx,
        speculative_enabled: eng.speculative_enabled,
    });
    unsafe { *out_model = Box::into_raw(model) };
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_free(model: *mut AegonModel) {
    ffi_void_guard("aegon_model_free", || {
        if !model.is_null() {
            unsafe { drop(Box::from_raw(model)) };
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_max_context(
    engine: *const AegonEngine,
    model_path: *const c_char,
    out_max_context: *mut u32,
) -> AegonStatus {
    ffi_status_guard("aegon_model_max_context", AegonStatus::ErrBackend, || {
        unsafe { aegon_model_max_context_inner(engine, model_path, out_max_context) }
    })
}

unsafe fn aegon_model_max_context_inner(
    engine: *const AegonEngine,
    model_path: *const c_char,
    out_max_context: *mut u32,
) -> AegonStatus {
    if !out_max_context.is_null() {
        unsafe { *out_max_context = 0 };
    }
    if engine.is_null() || model_path.is_null() || out_max_context.is_null() {
        set_last_error("null argument to aegon_model_max_context");
        return AegonStatus::ErrInvalidArg;
    }
    let eng = unsafe { &*engine };
    let path_str = unsafe { CStr::from_ptr(model_path) }.to_string_lossy();
    let path = Path::new(path_str.as_ref());
    let weights = match WeightSource::open(path) {
        Ok(w) => w,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrIo;
        }
    };

    match eng.backend {
        AegonBackend::Hexagon | AegonBackend::Hybrid => {
            if eng.backend == AegonBackend::Hybrid && weights.arch() == ModelArch::Dory2 {
                set_last_error("Dory2 Hybrid backend is not supported yet");
                unsafe { *out_max_context = 0 };
                return AegonStatus::ErrBackend;
            }
            match hexagon_model_limit_and_moe(&weights) {
                Ok((limit, _)) if limit > 0 => {
                    unsafe { *out_max_context = limit.min(u32::MAX as usize) as u32 };
                    AegonStatus::Ok
                }
                Ok((0, _)) => {
                    set_last_error("model does not fit on Hexagon (largest usable context: 0)");
                    unsafe { *out_max_context = 0 };
                    AegonStatus::ErrBackend
                }
                Ok(_) => unreachable!(),
                Err(e) => {
                    set_last_error(e);
                    unsafe { *out_max_context = 0 };
                    AegonStatus::ErrBackend
                }
            }
        }
        AegonBackend::Vulkan | AegonBackend::Cpu | AegonBackend::Auto => {
            let declared = declared_model_max_context(&weights, path).unwrap_or(0);
            unsafe { *out_max_context = declared.min(u32::MAX as usize) as u32 };
            AegonStatus::Ok
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_tokenize(
    model: *const AegonModel,
    text: *const c_char,
    text_len: usize,
    add_bos: i32,
    out_tokens: *mut i32,
    max_tokens: usize,
    out_count: *mut usize,
) -> AegonStatus {
    ffi_status_guard("aegon_tokenize", AegonStatus::ErrBackend, || {
        if model.is_null()
            || text.is_null()
            || out_count.is_null()
            || !valid_slice_len::<u8>(text_len)
            || (!out_tokens.is_null() && !valid_slice_len::<i32>(max_tokens))
        {
            set_last_error("invalid argument to aegon_tokenize");
            return AegonStatus::ErrInvalidArg;
        }
        let m = unsafe { &*model };
        let bytes = unsafe { std::slice::from_raw_parts(text.cast::<u8>(), text_len) };
        let s = String::from_utf8_lossy(bytes);
        let ids = m.inner.tokenizer().encode(&s, add_bos != 0);
        unsafe { *out_count = ids.len() };
        if !out_tokens.is_null() {
            let copy = ids.len().min(max_tokens);
            for i in 0..copy {
                unsafe { *out_tokens.add(i) = ids[i] as i32 };
            }
        }
        AegonStatus::Ok
    })
}
