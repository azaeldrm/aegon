//! Stable C ABI (`libaegon.so` matching `include/aegon.h`).
//! Supports CPU (`aegon-cpu`) and Hexagon v75 NPU (`aegon-hexagon`) backends seamlessly.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::ModelArch;
use aegon_core::mtp::{NgramDrafter, verify_draft_with_sampler};
use aegon_core::sampler::Sampler;
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_cpu::qwen4_moe::{Qwen4MoeCpuModel, Qwen4MoeCpuSession};
use aegon_hexagon::gemma4_dsp::{Gemma4HexagonModel, Gemma4HexagonSession};
use aegon_hexagon::qwen35_dsp::{Qwen35HexagonModel, Qwen35HexagonSession};
use aegon_hexagon::qwen4_moe_dsp::{Qwen4MoeHexagonModel, Qwen4MoeHexagonSession};
use aegon_vulkan::{
    Gemma4VulkanModel, Gemma4VulkanSession, Qwen35VulkanModel, Qwen35VulkanSession,
    Qwen4MoeVulkanModel, Qwen4MoeVulkanSession,
};

thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl AsRef<str>) {
    let s = msg.as_ref().replace('\0', " ");
    LAST_ERR.with(|c| {
        *c.borrow_mut() = CString::new(s).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonBackend {
    Auto = 0,
    Cpu = 1,
    Hexagon = 2,
    Vulkan = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonStatus {
    Ok = 0,
    ErrInvalidArg = -1,
    ErrIo = -2,
    ErrFormat = -3,
    ErrBackend = -4,
    ErrOom = -5,
    ErrContextFull = -6,
}

#[repr(C)]
pub struct AegonEngineOpts {
    pub backend: AegonBackend,
    pub num_threads: u32,
    pub dsp_lib_dir: *const c_char,
}

#[repr(C)]
pub struct AegonSessionOpts {
    pub max_context_len: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
}

#[repr(C)]
pub struct AegonStats {
    pub active_backend: AegonBackend,
    pub prefill_tokens: u32,
    pub prefill_ms: f64,
    pub decode_tokens: u32,
    pub decode_ms: f64,
    pub vtcm_bytes: u64,
}

pub type AegonTokenCb =
    Option<unsafe extern "C" fn(i32, *const c_char, usize, *mut c_void) -> c_int>;

pub struct AegonEngine {
    backend: AegonBackend,
    num_threads: usize,
    dsp_lib_dir: String,
}

enum ModelInner {
    Gemma4Cpu(Arc<Gemma4CpuModel>),
    Gemma4Hexagon(Arc<Gemma4HexagonModel>),
    Gemma4Vulkan(Arc<Gemma4VulkanModel>),
    Qwen35Cpu(Arc<Qwen35CpuModel>),
    Qwen35Hexagon(Arc<Qwen35HexagonModel>),
    Qwen35Vulkan(Arc<Qwen35VulkanModel>),
    Qwen4MoeCpu(Arc<Qwen4MoeCpuModel>),
    Qwen4MoeHexagon(Arc<Qwen4MoeHexagonModel>),
    Qwen4MoeVulkan(Arc<Qwen4MoeVulkanModel>),
}

impl ModelInner {
    fn tokenizer(&self) -> &AegonTokenizer {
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
        }
    }
}

pub struct AegonModel {
    inner: ModelInner,
    num_threads: usize,
    active_backend: AegonBackend,
}

enum SessionInner {
    Gemma4Cpu(Gemma4CpuSession),
    Gemma4Hexagon(Gemma4HexagonSession),
    Gemma4Vulkan(Gemma4VulkanSession),
    Qwen35Cpu(Qwen35CpuSession),
    Qwen35Hexagon(Qwen35HexagonSession),
    Qwen35Vulkan(Qwen35VulkanSession),
    Qwen4MoeCpu(Qwen4MoeCpuSession),
    Qwen4MoeHexagon(Qwen4MoeHexagonSession),
    Qwen4MoeVulkan(Qwen4MoeVulkanSession),
}

impl SessionInner {
    fn pos(&self) -> usize {
        match self {
            SessionInner::Gemma4Cpu(s) => s.pos,
            SessionInner::Gemma4Hexagon(s) => s.pos,
            SessionInner::Gemma4Vulkan(s) => s.pos,
            SessionInner::Qwen35Cpu(s) => s.pos,
            SessionInner::Qwen35Hexagon(s) => s.pos,
            SessionInner::Qwen35Vulkan(s) => s.pos,
            SessionInner::Qwen4MoeCpu(s) => s.pos,
            SessionInner::Qwen4MoeHexagon(s) => s.pos,
            SessionInner::Qwen4MoeVulkan(s) => s.pos,
        }
    }
    fn reset(&mut self) {
        match self {
            SessionInner::Gemma4Cpu(s) => s.reset(),
            SessionInner::Gemma4Hexagon(s) => s.reset(),
            SessionInner::Gemma4Vulkan(s) => s.reset(),
            SessionInner::Qwen35Cpu(s) => s.reset(),
            SessionInner::Qwen35Hexagon(s) => s.reset(),
            SessionInner::Qwen35Vulkan(s) => s.reset(),
            SessionInner::Qwen4MoeCpu(s) => s.reset(),
            SessionInner::Qwen4MoeHexagon(s) => s.reset(),
            SessionInner::Qwen4MoeVulkan(s) => s.reset(),
        }
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Vulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Vulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeCpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeHexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeVulkan(s) => s.forward_token(token_id, compute_logits),
        }
    }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeHexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeVulkan(s) => return s.prefill_tokens(tokens),
            _ => {}
        }
        for (i, &tok) in tokens.iter().enumerate() {
            self.forward_token(tok, i + 1 == tokens.len())?;
        }
        Ok(())
    }
    fn logits(&self) -> &[f32] {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.logits,
            SessionInner::Gemma4Hexagon(s) => &s.logits,
            SessionInner::Gemma4Vulkan(s) => &s.logits,
            SessionInner::Qwen35Cpu(s) => &s.logits,
            SessionInner::Qwen35Hexagon(s) => &s.logits,
            SessionInner::Qwen35Vulkan(s) => &s.logits,
            SessionInner::Qwen4MoeCpu(s) => &s.logits,
            SessionInner::Qwen4MoeHexagon(s) => &s.logits,
            SessionInner::Qwen4MoeVulkan(s) => &s.logits,
        }
    }
    fn eos_token_ids(&self) -> &[u32] {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Gemma4Hexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Gemma4Vulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Cpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Hexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Vulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeCpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeHexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeVulkan(s) => &s.model.cfg.eos_token_ids,
        }
    }
    fn tokenizer(&self) -> &AegonTokenizer {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.model.tokenizer,
            SessionInner::Gemma4Hexagon(s) => &s.model.tokenizer,
            SessionInner::Gemma4Vulkan(s) => &s.model.tokenizer,
            SessionInner::Qwen35Cpu(s) => &s.model.tokenizer,
            SessionInner::Qwen35Hexagon(s) => &s.model.tokenizer,
            SessionInner::Qwen35Vulkan(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeCpu(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeHexagon(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeVulkan(s) => &s.model.tokenizer,
        }
    }
}

pub struct AegonSession {
    inner: SessionInner,
    sampler: Sampler,
    active_backend: AegonBackend,
    prefill_tokens: u32,
    prefill_ms: f64,
    decode_tokens: u32,
    decode_ms: f64,
    vtcm_bytes: u64,
    last_token: Option<u32>,
    // Milestone 4: Lossless speculative decoding state (prompt/history N-gram drafter + verified queue)
    speculative_enabled: bool,
    drafter: NgramDrafter,
    pending_tokens: VecDeque<u32>,
    draft_buf: Vec<u32>,
    verify_batch_buf: Vec<u32>,
    verify_logits_buf: Vec<Vec<f32>>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_last_error() -> *const c_char {
    LAST_ERR.with(|c| c.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_engine_create(
    opts: *const AegonEngineOpts,
    out_engine: *mut *mut AegonEngine,
) -> AegonStatus {
    if out_engine.is_null() {
        set_last_error("out_engine is NULL");
        return AegonStatus::ErrInvalidArg;
    }
    let (backend, num_threads, dsp_dir) = if opts.is_null() {
        (AegonBackend::Auto, 0usize, String::new())
    } else {
        let o = unsafe { &*opts };
        let dir = if o.dsp_lib_dir.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(o.dsp_lib_dir) }
                .to_string_lossy()
                .into_owned()
        };
        (o.backend, o.num_threads as usize, dir)
    };
    let eng = Box::new(AegonEngine {
        backend,
        num_threads,
        dsp_lib_dir: dsp_dir,
    });
    unsafe { *out_engine = Box::into_raw(eng) };
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_engine_destroy(engine: *mut AegonEngine) {
    if !engine.is_null() {
        unsafe { drop(Box::from_raw(engine)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_load(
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

    let arch = weights.arch();
    let vk_max_ctx = std::env::var("AEGON_MAX_CTX")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 256)
        .unwrap_or(8192);
    let (inner, active_backend) = match arch {
        ModelArch::Gemma4 => match eng.backend {
            AegonBackend::Hexagon => match Gemma4HexagonModel::load(weights, &eng.dsp_lib_dir, 2048) {
                Ok(m) => (ModelInner::Gemma4Hexagon(Arc::new(m)), AegonBackend::Hexagon),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Vulkan => match Gemma4VulkanModel::load(weights, vk_max_ctx) {
                Ok(m) => (ModelInner::Gemma4Vulkan(Arc::new(m)), AegonBackend::Vulkan),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Auto => {
                if let Ok(m) = Gemma4HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, 2048) {
                    (ModelInner::Gemma4Hexagon(Arc::new(m)), AegonBackend::Hexagon)
                } else if let Ok(m) = Gemma4VulkanModel::load(weights.clone(), vk_max_ctx) {
                    (ModelInner::Gemma4Vulkan(Arc::new(m)), AegonBackend::Vulkan)
                } else {
                    match Gemma4CpuModel::load(weights) {
                        Ok(m) => (ModelInner::Gemma4Cpu(Arc::new(m)), AegonBackend::Cpu),
                        Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
                    }
                }
            }
            AegonBackend::Cpu => match Gemma4CpuModel::load(weights) {
                Ok(m) => (ModelInner::Gemma4Cpu(Arc::new(m)), AegonBackend::Cpu),
                Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
            },
        },
        ModelArch::Qwen35 => match eng.backend {
            AegonBackend::Hexagon => match Qwen35HexagonModel::load(weights, &eng.dsp_lib_dir, 2048) {
                Ok(m) => (ModelInner::Qwen35Hexagon(Arc::new(m)), AegonBackend::Hexagon),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Vulkan => match Qwen35VulkanModel::load(weights, vk_max_ctx) {
                Ok(m) => (ModelInner::Qwen35Vulkan(Arc::new(m)), AegonBackend::Vulkan),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Auto => {
                if let Ok(m) = Qwen35HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, 2048) {
                    (ModelInner::Qwen35Hexagon(Arc::new(m)), AegonBackend::Hexagon)
                } else if let Ok(m) = Qwen35VulkanModel::load(weights.clone(), vk_max_ctx) {
                    (ModelInner::Qwen35Vulkan(Arc::new(m)), AegonBackend::Vulkan)
                } else {
                    match Qwen35CpuModel::load(weights) {
                        Ok(m) => (ModelInner::Qwen35Cpu(Arc::new(m)), AegonBackend::Cpu),
                        Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
                    }
                }
            }
            AegonBackend::Cpu => match Qwen35CpuModel::load(weights) {
                Ok(m) => (ModelInner::Qwen35Cpu(Arc::new(m)), AegonBackend::Cpu),
                Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
            },
        },
        ModelArch::Qwen4Moe => match eng.backend {
            AegonBackend::Hexagon => match Qwen4MoeHexagonModel::load(weights, &eng.dsp_lib_dir, 2048) {
                Ok(m) => (ModelInner::Qwen4MoeHexagon(Arc::new(m)), AegonBackend::Hexagon),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Vulkan => match Qwen4MoeVulkanModel::load(weights, vk_max_ctx) {
                Ok(m) => (ModelInner::Qwen4MoeVulkan(Arc::new(m)), AegonBackend::Vulkan),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Auto => {
                if let Ok(m) = Qwen4MoeHexagonModel::load(weights.clone(), &eng.dsp_lib_dir, 2048) {
                    (ModelInner::Qwen4MoeHexagon(Arc::new(m)), AegonBackend::Hexagon)
                } else if let Ok(m) = Qwen4MoeVulkanModel::load(weights.clone(), vk_max_ctx) {
                    (ModelInner::Qwen4MoeVulkan(Arc::new(m)), AegonBackend::Vulkan)
                } else {
                    match Qwen4MoeCpuModel::load(weights) {
                        Ok(m) => (ModelInner::Qwen4MoeCpu(Arc::new(m)), AegonBackend::Cpu),
                        Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
                    }
                }
            }
            AegonBackend::Cpu => match Qwen4MoeCpuModel::load(weights) {
                Ok(m) => (ModelInner::Qwen4MoeCpu(Arc::new(m)), AegonBackend::Cpu),
                Err(e) => { set_last_error(e); return AegonStatus::ErrFormat; }
            },
        },
    };

    let model = Box::new(AegonModel {
        inner,
        num_threads: eng.num_threads,
        active_backend,
    });
    unsafe { *out_model = Box::into_raw(model) };
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_free(model: *mut AegonModel) {
    if !model.is_null() {
        unsafe { drop(Box::from_raw(model)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_create(
    model: *mut AegonModel,
    opts: *const AegonSessionOpts,
    out_session: *mut *mut AegonSession,
) -> AegonStatus {
    if model.is_null() || out_session.is_null() {
        set_last_error("null argument to aegon_session_create");
        return AegonStatus::ErrInvalidArg;
    }
    let m = unsafe { &*model };
    let (max_ctx, temp, top_p, top_k, seed) = if opts.is_null() {
        (2048usize, 0.0f32, 0.95f32, 64usize, 0u64)
    } else {
        let o = unsafe { &*opts };
        (
            if o.max_context_len == 0 { 2048 } else { o.max_context_len as usize },
            o.temperature,
            o.top_p,
            o.top_k as usize,
            o.seed,
        )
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
        ModelInner::Qwen4MoeCpu(qm) => (
            SessionInner::Qwen4MoeCpu(Qwen4MoeCpuSession::new(Arc::clone(qm), max_ctx, m.num_threads)),
            0u64,
        ),
        ModelInner::Qwen4MoeHexagon(qm) => {
            let vtcm = qm.vtcm_bytes;
            match Qwen4MoeHexagonSession::new(Arc::clone(qm), max_ctx, m.num_threads) {
                Ok(qs) => (SessionInner::Qwen4MoeHexagon(qs), vtcm),
                Err(e) => {
                    set_last_error(e);
                    return AegonStatus::ErrBackend;
                }
            }
        }
        ModelInner::Qwen4MoeVulkan(qm) => match Qwen4MoeVulkanSession::new(Arc::clone(qm), max_ctx, m.num_threads) {
            Ok(qs) => (SessionInner::Qwen4MoeVulkan(qs), 0u64),
            Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
        },
    };

    let speculative_enabled = std::env::var("AEGON_SPECULATIVE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);

    let sess = Box::new(AegonSession {
        inner,
        sampler: Sampler::new(temp, top_k, top_p, seed),
        active_backend: m.active_backend,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes,
        last_token: None,
        speculative_enabled,
        drafter: NgramDrafter::new(3),
        pending_tokens: VecDeque::with_capacity(8),
        draft_buf: Vec::with_capacity(4),
        verify_batch_buf: Vec::with_capacity(4),
        verify_logits_buf: Vec::new(),
    });
    unsafe { *out_session = Box::into_raw(sess) };
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_reset(session: *mut AegonSession) {
    if !session.is_null() {
        let s = unsafe { &mut *session };
        s.inner.reset();
        s.prefill_tokens = 0;
        s.prefill_ms = 0.0;
        s.decode_tokens = 0;
        s.decode_ms = 0.0;
        s.last_token = None;
        s.drafter.reset();
        s.pending_tokens.clear();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_destroy(session: *mut AegonSession) {
    if !session.is_null() {
        unsafe { drop(Box::from_raw(session)) };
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
    if model.is_null() || text.is_null() || out_count.is_null() {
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
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_prefill(
    session: *mut AegonSession,
    tokens: *const i32,
    count: usize,
) -> AegonStatus {
    if session.is_null() || (count > 0 && tokens.is_null()) {
        return AegonStatus::ErrInvalidArg;
    }
    let s = unsafe { &mut *session };
    let toks = unsafe { std::slice::from_raw_parts(tokens, count) };
    let toks_u32: Vec<u32> = toks.iter().map(|&t| t as u32).collect();
    let t0 = Instant::now();
    if let Err(e) = s.inner.prefill_tokens(&toks_u32) {
        set_last_error(e);
        return AegonStatus::ErrContextFull;
    }
    s.prefill_tokens += count as u32;
    s.prefill_ms += t0.elapsed().as_secs_f64() * 1e3;
    s.pending_tokens.clear();
    if count > 0 {
        s.drafter.extend_tokens(&toks_u32);
        let next = s.sampler.sample(s.inner.logits());
        s.last_token = Some(next);
        s.drafter.push_token(next);
    }
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_decode_step(
    session: *mut AegonSession,
    out_next_token: *mut i32,
) -> AegonStatus {
    if session.is_null() || out_next_token.is_null() {
        return AegonStatus::ErrInvalidArg;
    }
    let s = unsafe { &mut *session };

    // Fast path: emit an already GPU-verified speculative token from the queue!
    if let Some(tok) = s.pending_tokens.pop_front() {
        s.decode_tokens += 1;
        unsafe { *out_next_token = tok as i32 };
        return AegonStatus::Ok;
    }

    let tok = match s.last_token {
        Some(t) => t,
        None => {
            set_last_error("aegon_decode_step called before prefill");
            return AegonStatus::ErrInvalidArg;
        }
    };

    // Deterministic adaptive speculative decode path (Qwen3.5 & Gemma 4 on Vulkan & Hexagon v75):
    // Zero-overhead cooldown on open-ended prose, full 4-token verify speedup on RAG/code/grounded Q&A!
    if s.speculative_enabled {
        let room = match &s.inner {
            SessionInner::Qwen35Vulkan(vs) => vs.max_ctx.saturating_sub(vs.pos + 1).min(3),
            SessionInner::Gemma4Vulkan(gs) => {
                let r = gs.max_ctx.saturating_sub(gs.pos + 1).min(3);
                if r >= 1 && gs.can_speculative_verify(1 + r) { r } else { 0 }
            }
            SessionInner::Qwen35Hexagon(qs) => {
                let r = qs.max_ctx.saturating_sub(qs.pos + 1).min(3);
                if r >= 1 && qs.can_speculative_verify(1 + r) { r } else { 0 }
            }
            SessionInner::Qwen4MoeHexagon(qs) => {
                let r = qs.max_ctx.saturating_sub(qs.pos + 1).min(3);
                if r >= 1 && qs.can_speculative_verify(1 + r) { r } else { 0 }
            }
            SessionInner::Qwen4MoeVulkan(qs) => {
                let r = qs.max_ctx.saturating_sub(qs.pos + 1).min(3);
                if r >= 1 && qs.can_speculative_verify(1 + r) { r } else { 0 }
            }
            SessionInner::Gemma4Hexagon(gs) => {
                let r = gs.max_ctx.saturating_sub(gs.pos + 1).min(3);
                if r >= 1 && gs.can_speculative_verify(1 + r) { r } else { 0 }
            }
            _ => 0,
        };
        if room >= 1 {
            s.drafter.draft_adaptive(&mut s.draft_buf);
            if s.draft_buf.len() > room {
                s.draft_buf.truncate(room);
            }
            if !s.draft_buf.is_empty() {
                let k = s.draft_buf.len();
                s.verify_batch_buf.clear();
                s.verify_batch_buf.push(tok);
                s.verify_batch_buf.extend_from_slice(&s.draft_buf);

                let t0 = Instant::now();
                let fwd_res = match &mut s.inner {
                    SessionInner::Qwen35Vulkan(vs) => vs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
                    SessionInner::Gemma4Vulkan(gs) => gs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
                    SessionInner::Qwen35Hexagon(qs) => qs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
                    SessionInner::Qwen4MoeHexagon(qs) => qs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
                    SessionInner::Qwen4MoeVulkan(qs) => qs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
                    SessionInner::Gemma4Hexagon(gs) => gs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
                    _ => unreachable!(),
                };
                if let Err(e) = fwd_res {
                    set_last_error(e);
                    return AegonStatus::ErrContextFull;
                }
                let logit_refs: Vec<&[f32]> = s.verify_logits_buf[..k + 1]
                    .iter()
                    .map(|v| v.as_slice())
                    .collect();
                let mut outcome = verify_draft_with_sampler(&s.draft_buf, &logit_refs, &mut s.sampler);

                // Stop cleanly if an EOS token appears inside the verified batch so post-EOS never commits
                let eos_ids = s.inner.eos_token_ids();
                if let Some(eos_idx) = outcome.emitted.iter().position(|t| eos_ids.contains(t)) {
                    outcome.emitted.truncate(eos_idx + 1);
                    outcome.accepted_drafts = outcome.accepted_drafts.min(eos_idx);
                    outcome.keep_tokens = 1 + outcome.accepted_drafts;
                }

                let commit_res = match &mut s.inner {
                    SessionInner::Qwen35Vulkan(vs) => vs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
                    SessionInner::Gemma4Vulkan(gs) => gs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
                    SessionInner::Qwen35Hexagon(qs) => qs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
                    SessionInner::Qwen4MoeHexagon(qs) => qs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
                    SessionInner::Qwen4MoeVulkan(qs) => qs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
                    SessionInner::Gemma4Hexagon(gs) => gs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
                    _ => unreachable!(),
                };
                if let Err(e) = commit_res {
                    set_last_error(e);
                    return AegonStatus::ErrBackend;
                }
                s.decode_ms += t0.elapsed().as_secs_f64() * 1e3;
                s.drafter.record_verify_outcome(k, outcome.accepted_drafts);

                let first = outcome.emitted[0];
                let last_unfed = *outcome.emitted.last().unwrap();
                s.drafter.extend_tokens(&outcome.emitted);
                for &t in &outcome.emitted[1..] {
                    s.pending_tokens.push_back(t);
                }
                s.last_token = Some(last_unfed);
                s.decode_tokens += 1;
                unsafe { *out_next_token = first as i32 };
                return AegonStatus::Ok;
            }
        }
    }

    let t0 = Instant::now();
    if let Err(e) = s.inner.forward_token(tok, true) {
        set_last_error(e);
        return AegonStatus::ErrContextFull;
    }
    let next = s.sampler.sample(s.inner.logits());
    s.decode_tokens += 1;
    s.decode_ms += t0.elapsed().as_secs_f64() * 1e3;
    s.last_token = Some(next);
    s.drafter.on_normal_step();
    s.drafter.push_token(next);
    unsafe { *out_next_token = next as i32 };
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_generate(
    session: *mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    max_new_tokens: u32,
    cb: AegonTokenCb,
    user_data: *mut c_void,
) -> AegonStatus {
    if session.is_null() || prompt.is_null() {
        return AegonStatus::ErrInvalidArg;
    }
    let s = unsafe { &mut *session };
    let bytes = unsafe { std::slice::from_raw_parts(prompt.cast::<u8>(), prompt_len) };
    let prompt_str = String::from_utf8_lossy(bytes);
    let ids = s.inner.tokenizer().encode(&prompt_str, s.inner.pos() == 0);
    let ids_i32: Vec<i32> = ids.iter().map(|&x| x as i32).collect();

    let st = unsafe { aegon_prefill(session, ids_i32.as_ptr(), ids_i32.len()) };
    if st != AegonStatus::Ok {
        return st;
    }

    let eos_ids = s.inner.eos_token_ids().to_vec();
    let mut cur = match s.last_token {
        Some(t) => t,
        None => return AegonStatus::Ok,
    };

    for step in 0..max_new_tokens {
        if eos_ids.contains(&cur) {
            break;
        }
        if let Some(f) = cb {
            let piece = s.inner.tokenizer().decode_token(cur);
            let stop = unsafe { f(cur as i32, piece.as_ptr().cast(), piece.len(), user_data) };
            if stop != 0 {
                break;
            }
        }
        if step + 1 == max_new_tokens {
            break;
        }
        let mut next_i32 = 0i32;
        let st = unsafe { aegon_decode_step(session, &mut next_i32) };
        if st != AegonStatus::Ok {
            return st;
        }
        cur = next_i32 as u32;
    }
    if s.drafter.total_drafted > 0 && std::env::var("AEGON_DEBUG_SPEC").is_ok() {
        eprintln!(
            "[aegon:spec] drafted={} accepted={} rate={:.1}%",
            s.drafter.total_drafted,
            s.drafter.total_accepted,
            s.drafter.acceptance_rate() * 100.0
        );
    }
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_stats(
    session: *const AegonSession,
    out_stats: *mut AegonStats,
) -> AegonStatus {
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
            vtcm_bytes: s.vtcm_bytes,
        };
    }
    AegonStatus::Ok
}
