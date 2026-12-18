//! Stable C ABI (`libaegon.so` matching `include/aegon.h`).
//! Supports CPU (`aegon-cpu`), Hexagon v75 NPU (`aegon-hexagon`), Vulkan Compute (`aegon-vulkan`),
//! and Hybrid (Vulkan prefill + Hexagon decode) backends seamlessly.

pub mod hybrid;
pub mod hybrid_moe;
mod multimodal;
pub use multimodal::parse_ppm;
pub use hybrid::{
    HybridBackendSession, HybridConfig, HybridHandoffStats, HybridModelSlot, HybridSession,
    ProcMemoryKiB, read_proc_self_memory_kib,
};
pub use hybrid_moe::{
    Qwen4MoeHybridModel, Qwen4MoeHybridSession, Qwen4MoeStagedFactory, StagedHybridConfig,
    StagedHybridFactory, StagedHybridModel, StagedHybridSession, StagedHybridStats,
};

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::ModelArch;
use aegon_core::mtp::{NgramDrafter, verify_draft_with_sampler};
use aegon_core::pack::{PackError, PackOptions, PackProfile, PackProgress, pack_file_with_vision};
use aegon_core::sampler::Sampler;
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillSpan, spans_len};
use aegon_core::vision_image::RgbImage;
use aegon_core::vision_model::VisionWeights;
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_cpu::qwen4_moe::{Qwen4MoeCpuModel, Qwen4MoeCpuSession};
use multimodal::{VisionDevice, VisionRuntime, VisionTotals, interleave};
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
    Hybrid = 4,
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
    ErrCancelled = -7,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonPackProfile {
    Q4 = 0,
    Q3M = 1,
    Q3S = 2,
}

impl From<AegonPackProfile> for PackProfile {
    fn from(p: AegonPackProfile) -> Self {
        match p {
            AegonPackProfile::Q4 => PackProfile::Q4,
            AegonPackProfile::Q3M => PackProfile::Q3M,
            AegonPackProfile::Q3S => PackProfile::Q3S,
        }
    }
}

pub type AegonPackProgressCb =
    Option<unsafe extern "C" fn(f32, *const c_char, *mut c_void) -> c_int>;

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

impl HybridBackendSession for Gemma4VulkanSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Gemma4VulkanSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Gemma4VulkanSession::prefill_tokens(self, tokens)
    }
    fn prefill_spans(&mut self, spans: &[aegon_core::vision::PrefillSpan<'_>]) -> Result<(), String> {
        Gemma4VulkanSession::prefill_spans(self, spans)
    }
    fn hidden_size(&self) -> Option<usize> {
        Some(self.model.cfg.hidden_size)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Gemma4VulkanSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Gemma4VulkanSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Gemma4VulkanSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Gemma4VulkanSession::commit_verify(self, batch_len, keep_tokens)
    }
}

impl HybridBackendSession for Gemma4HexagonSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Gemma4HexagonSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Gemma4HexagonSession::prefill_tokens(self, tokens)
    }
    fn prefill_spans(&mut self, spans: &[aegon_core::vision::PrefillSpan<'_>]) -> Result<(), String> {
        Gemma4HexagonSession::prefill_spans(self, spans)
    }
    fn hidden_size(&self) -> Option<usize> {
        Some(self.model.cfg.hidden_size)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Gemma4HexagonSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Gemma4HexagonSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Gemma4HexagonSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Gemma4HexagonSession::commit_verify(self, batch_len, keep_tokens)
    }
}

impl HybridBackendSession for Qwen35VulkanSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen35VulkanSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen35VulkanSession::prefill_tokens(self, tokens)
    }
    fn prefill_spans(&mut self, spans: &[aegon_core::vision::PrefillSpan<'_>]) -> Result<(), String> {
        Qwen35VulkanSession::prefill_spans(self, spans)
    }
    fn hidden_size(&self) -> Option<usize> {
        Some(self.model.cfg.hidden_size)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen35VulkanSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        batch_len >= 1 && batch_len <= 4 && self.pos + batch_len <= self.max_ctx
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen35VulkanSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen35VulkanSession::commit_verify(self, batch_len, keep_tokens)
    }
}

impl HybridBackendSession for Qwen35HexagonSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen35HexagonSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen35HexagonSession::prefill_tokens(self, tokens)
    }
    fn prefill_spans(&mut self, spans: &[aegon_core::vision::PrefillSpan<'_>]) -> Result<(), String> {
        Qwen35HexagonSession::prefill_spans(self, spans)
    }
    fn hidden_size(&self) -> Option<usize> {
        Some(self.model.cfg.hidden_size)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen35HexagonSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen35HexagonSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen35HexagonSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen35HexagonSession::commit_verify(self, batch_len, keep_tokens)
    }
}

impl HybridBackendSession for Qwen4MoeVulkanSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen4MoeVulkanSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen4MoeVulkanSession::prefill_tokens(self, tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen4MoeVulkanSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen4MoeVulkanSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen4MoeVulkanSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen4MoeVulkanSession::commit_verify(self, batch_len, keep_tokens)
    }
}

impl HybridBackendSession for Qwen4MoeHexagonSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen4MoeHexagonSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen4MoeHexagonSession::prefill_tokens(self, tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen4MoeHexagonSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen4MoeHexagonSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen4MoeHexagonSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen4MoeHexagonSession::commit_verify(self, batch_len, keep_tokens)
    }
}

enum ModelInner {
    Gemma4Cpu(Arc<Gemma4CpuModel>),
    Gemma4Hexagon(Arc<Gemma4HexagonModel>),
    Gemma4Vulkan(Arc<Gemma4VulkanModel>),
    Gemma4Hybrid(HybridModelSlot<Gemma4VulkanModel, Gemma4HexagonModel>),
    Qwen35Cpu(Arc<Qwen35CpuModel>),
    Qwen35Hexagon(Arc<Qwen35HexagonModel>),
    Qwen35Vulkan(Arc<Qwen35VulkanModel>),
    Qwen35Hybrid(HybridModelSlot<Qwen35VulkanModel, Qwen35HexagonModel>),
    Qwen4MoeCpu(Arc<Qwen4MoeCpuModel>),
    Qwen4MoeHexagon(Arc<Qwen4MoeHexagonModel>),
    Qwen4MoeVulkan(Arc<Qwen4MoeVulkanModel>),
    Qwen4MoeHybrid(Arc<Qwen4MoeHybridModel>),
}

impl ModelInner {
    /// The vision encoder runs on the GPU for every backend but the CPU one: Hexagon has no
    /// vision kernels, and the GPU is far faster than the CPU cores.
    fn vision_device(&self) -> VisionDevice {
        match self {
            ModelInner::Gemma4Cpu(_) | ModelInner::Qwen35Cpu(_) | ModelInner::Qwen4MoeCpu(_) => VisionDevice::Cpu,
            ModelInner::Gemma4Vulkan(m) => VisionDevice::Vulkan(Some(Arc::clone(&m.vk))),
            ModelInner::Qwen35Vulkan(m) => VisionDevice::Vulkan(Some(Arc::clone(&m.vk))),
            ModelInner::Gemma4Hybrid(p) => VisionDevice::Vulkan(p.acquire_prefill().map(|m| Arc::clone(&m.vk))),
            ModelInner::Qwen35Hybrid(p) => VisionDevice::Vulkan(p.acquire_prefill().map(|m| Arc::clone(&m.vk))),
            ModelInner::Gemma4Hexagon(_)
            | ModelInner::Qwen35Hexagon(_)
            | ModelInner::Qwen4MoeHexagon(_)
            | ModelInner::Qwen4MoeVulkan(_)
            | ModelInner::Qwen4MoeHybrid(_) => VisionDevice::Vulkan(None),
        }
    }

    fn tokenizer(&self) -> &AegonTokenizer {
        match self {
            ModelInner::Gemma4Cpu(m) => &m.tokenizer,
            ModelInner::Gemma4Hexagon(m) => &m.tokenizer,
            ModelInner::Gemma4Vulkan(m) => &m.tokenizer,
            ModelInner::Gemma4Hybrid(p) => &p.decode.tokenizer,
            ModelInner::Qwen35Cpu(m) => &m.tokenizer,
            ModelInner::Qwen35Hexagon(m) => &m.tokenizer,
            ModelInner::Qwen35Vulkan(m) => &m.tokenizer,
            ModelInner::Qwen35Hybrid(p) => &p.decode.tokenizer,
            ModelInner::Qwen4MoeCpu(m) => &m.tokenizer,
            ModelInner::Qwen4MoeHexagon(m) => &m.tokenizer,
            ModelInner::Qwen4MoeVulkan(m) => &m.tokenizer,
            ModelInner::Qwen4MoeHybrid(m) => &m.tokenizer,
        }
    }
}

pub struct AegonModel {
    inner: ModelInner,
    vision: Option<Arc<VisionRuntime>>,
    num_threads: usize,
    active_backend: AegonBackend,
}

enum SessionInner {
    Gemma4Cpu(Gemma4CpuSession),
    Gemma4Hexagon(Gemma4HexagonSession),
    Gemma4Vulkan(Gemma4VulkanSession),
    Gemma4Hybrid(HybridSession<Gemma4VulkanSession, Gemma4HexagonSession>),
    Qwen35Cpu(Qwen35CpuSession),
    Qwen35Hexagon(Qwen35HexagonSession),
    Qwen35Vulkan(Qwen35VulkanSession),
    Qwen35Hybrid(HybridSession<Qwen35VulkanSession, Qwen35HexagonSession>),
    Qwen4MoeCpu(Qwen4MoeCpuSession),
    Qwen4MoeHexagon(Qwen4MoeHexagonSession),
    Qwen4MoeVulkan(Qwen4MoeVulkanSession),
    Qwen4MoeHybrid(Qwen4MoeHybridSession),
}

impl SessionInner {
    fn pos(&self) -> usize {
        match self {
            SessionInner::Gemma4Cpu(s) => s.pos,
            SessionInner::Gemma4Hexagon(s) => s.pos,
            SessionInner::Gemma4Vulkan(s) => s.pos,
            SessionInner::Gemma4Hybrid(s) => s.pos(),
            SessionInner::Qwen35Cpu(s) => s.pos,
            SessionInner::Qwen35Hexagon(s) => s.pos,
            SessionInner::Qwen35Vulkan(s) => s.pos,
            SessionInner::Qwen35Hybrid(s) => s.pos(),
            SessionInner::Qwen4MoeCpu(s) => s.pos,
            SessionInner::Qwen4MoeHexagon(s) => s.pos,
            SessionInner::Qwen4MoeVulkan(s) => s.pos,
            SessionInner::Qwen4MoeHybrid(s) => s.pos(),
        }
    }
    fn reset(&mut self) {
        match self {
            SessionInner::Gemma4Cpu(s) => s.reset(),
            SessionInner::Gemma4Hexagon(s) => s.reset(),
            SessionInner::Gemma4Vulkan(s) => s.reset(),
            SessionInner::Gemma4Hybrid(s) => s.reset(),
            SessionInner::Qwen35Cpu(s) => s.reset(),
            SessionInner::Qwen35Hexagon(s) => s.reset(),
            SessionInner::Qwen35Vulkan(s) => s.reset(),
            SessionInner::Qwen35Hybrid(s) => s.reset(),
            SessionInner::Qwen4MoeCpu(s) => s.reset(),
            SessionInner::Qwen4MoeHexagon(s) => s.reset(),
            SessionInner::Qwen4MoeVulkan(s) => s.reset(),
            SessionInner::Qwen4MoeHybrid(s) => s.reset(),
        }
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Vulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Hybrid(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Vulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Hybrid(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeCpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeHexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeVulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeHybrid(s) => s.forward_token(token_id, compute_logits),
        }
    }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4Hybrid(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Hybrid(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeHexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeVulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeHybrid(s) => return s.prefill_tokens(tokens),
            _ => {}
        }
        for (i, &tok) in tokens.iter().enumerate() {
            self.forward_token(tok, i + 1 == tokens.len())?;
        }
        Ok(())
    }
    fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.prefill_spans(spans),
            SessionInner::Gemma4Hexagon(s) => s.prefill_spans(spans),
            SessionInner::Gemma4Vulkan(s) => s.prefill_spans(spans),
            SessionInner::Gemma4Hybrid(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Cpu(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Hexagon(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Vulkan(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Hybrid(s) => s.prefill_spans(spans),
            SessionInner::Qwen4MoeCpu(_)
            | SessionInner::Qwen4MoeHexagon(_)
            | SessionInner::Qwen4MoeVulkan(_)
            | SessionInner::Qwen4MoeHybrid(_) => Err("this model does not accept images".into()),
        }
    }
    fn logits(&self) -> &[f32] {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.logits,
            SessionInner::Gemma4Hexagon(s) => &s.logits,
            SessionInner::Gemma4Vulkan(s) => &s.logits,
            SessionInner::Gemma4Hybrid(s) => s.logits(),
            SessionInner::Qwen35Cpu(s) => &s.logits,
            SessionInner::Qwen35Hexagon(s) => &s.logits,
            SessionInner::Qwen35Vulkan(s) => &s.logits,
            SessionInner::Qwen35Hybrid(s) => s.logits(),
            SessionInner::Qwen4MoeCpu(s) => &s.logits,
            SessionInner::Qwen4MoeHexagon(s) => &s.logits,
            SessionInner::Qwen4MoeVulkan(s) => &s.logits,
            SessionInner::Qwen4MoeHybrid(s) => s.logits(),
        }
    }
    fn eos_token_ids(&self) -> &[u32] {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Gemma4Hexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Gemma4Vulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Gemma4Hybrid(s) => &s.decode().model.cfg.eos_token_ids,
            SessionInner::Qwen35Cpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Hexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Vulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Hybrid(s) => &s.decode().model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeCpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeHexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeVulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeHybrid(s) => s.eos_token_ids(),
        }
    }
    fn tokenizer(&self) -> &AegonTokenizer {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.model.tokenizer,
            SessionInner::Gemma4Hexagon(s) => &s.model.tokenizer,
            SessionInner::Gemma4Vulkan(s) => &s.model.tokenizer,
            SessionInner::Gemma4Hybrid(s) => &s.decode().model.tokenizer,
            SessionInner::Qwen35Cpu(s) => &s.model.tokenizer,
            SessionInner::Qwen35Hexagon(s) => &s.model.tokenizer,
            SessionInner::Qwen35Vulkan(s) => &s.model.tokenizer,
            SessionInner::Qwen35Hybrid(s) => &s.decode().model.tokenizer,
            SessionInner::Qwen4MoeCpu(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeHexagon(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeVulkan(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeHybrid(s) => s.tokenizer(),
        }
    }
    fn hybrid_stats(&self) -> Option<HybridHandoffStats> {
        match self {
            SessionInner::Gemma4Hybrid(s) => Some(s.handoff_stats().clone()),
            SessionInner::Qwen35Hybrid(s) => Some(s.handoff_stats().clone()),
            SessionInner::Qwen4MoeHybrid(s) => Some(s.handoff_stats()),
            _ => None,
        }
    }
    fn staged_hybrid_stats(&self) -> Option<StagedHybridStats> {
        match self {
            SessionInner::Qwen4MoeHybrid(s) => Some(s.staged_stats().clone()),
            _ => None,
        }
    }
    fn vtcm_bytes(&self) -> Option<u64> {
        match self {
            SessionInner::Qwen4MoeHybrid(s) => Some(s.vtcm_bytes()),
            _ => None,
        }
    }
}

pub struct AegonSession {
    inner: SessionInner,
    vision: Option<Arc<VisionRuntime>>,
    vision_totals: VisionTotals,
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

    let vision_weights = match VisionWeights::from_model(&weights) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrFormat;
        }
    };
    let arch = weights.arch();
    const HEXAGON_MAX_CTX: usize = 2048;
    let vk_max_ctx = std::env::var("AEGON_MAX_CTX")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 256)
        .unwrap_or(8192);
    let hybrid_max_ctx = vk_max_ctx.min(HEXAGON_MAX_CTX);
    let (inner, active_backend) = match arch {
        ModelArch::Gemma4 => match eng.backend {
            AegonBackend::Hexagon => match Gemma4HexagonModel::load(weights, &eng.dsp_lib_dir, HEXAGON_MAX_CTX) {
                Ok(m) => (ModelInner::Gemma4Hexagon(Arc::new(m)), AegonBackend::Hexagon),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Vulkan => match Gemma4VulkanModel::load(weights, vk_max_ctx) {
                Ok(m) => (ModelInner::Gemma4Vulkan(Arc::new(m)), AegonBackend::Vulkan),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Hybrid => {
                let hm = match Gemma4HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, hybrid_max_ctx) {
                    Ok(m) => Arc::new(m),
                    Err(e) => { set_last_error(format!("hybrid hexagon load failed: {e}")); return AegonStatus::ErrBackend; }
                };
                let vm = match Gemma4VulkanModel::load(weights, hybrid_max_ctx) {
                    Ok(m) => Arc::new(m),
                    Err(e) => { set_last_error(format!("hybrid vulkan load failed: {e}")); return AegonStatus::ErrBackend; }
                };
                (ModelInner::Gemma4Hybrid(HybridModelSlot::new(vm, hm, hybrid_max_ctx)), AegonBackend::Hybrid)
            }
            AegonBackend::Auto => {
                if let Ok(m) = Gemma4HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, HEXAGON_MAX_CTX) {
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
            AegonBackend::Hexagon => match Qwen35HexagonModel::load(weights, &eng.dsp_lib_dir, HEXAGON_MAX_CTX) {
                Ok(m) => (ModelInner::Qwen35Hexagon(Arc::new(m)), AegonBackend::Hexagon),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Vulkan => match Qwen35VulkanModel::load(weights, vk_max_ctx) {
                Ok(m) => (ModelInner::Qwen35Vulkan(Arc::new(m)), AegonBackend::Vulkan),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Hybrid => {
                let hm = match Qwen35HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, hybrid_max_ctx) {
                    Ok(m) => Arc::new(m),
                    Err(e) => { set_last_error(format!("hybrid hexagon load failed: {e}")); return AegonStatus::ErrBackend; }
                };
                let vm = match Qwen35VulkanModel::load(weights, hybrid_max_ctx) {
                    Ok(m) => Arc::new(m),
                    Err(e) => { set_last_error(format!("hybrid vulkan load failed: {e}")); return AegonStatus::ErrBackend; }
                };
                (ModelInner::Qwen35Hybrid(HybridModelSlot::new(vm, hm, hybrid_max_ctx)), AegonBackend::Hybrid)
            }
            AegonBackend::Auto => {
                if let Ok(m) = Qwen35HexagonModel::load(weights.clone(), &eng.dsp_lib_dir, HEXAGON_MAX_CTX) {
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
            AegonBackend::Hexagon => match Qwen4MoeHexagonModel::load(weights, &eng.dsp_lib_dir, HEXAGON_MAX_CTX) {
                Ok(m) => (ModelInner::Qwen4MoeHexagon(Arc::new(m)), AegonBackend::Hexagon),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Vulkan => match Qwen4MoeVulkanModel::load(weights, vk_max_ctx) {
                Ok(m) => (ModelInner::Qwen4MoeVulkan(Arc::new(m)), AegonBackend::Vulkan),
                Err(e) => { set_last_error(e); return AegonStatus::ErrBackend; }
            },
            AegonBackend::Hybrid => {
                match Qwen4MoeHybridModel::load_qwen4_moe(weights, eng.dsp_lib_dir.clone(), hybrid_max_ctx) {
                    Ok(m) => (ModelInner::Qwen4MoeHybrid(Arc::new(m)), AegonBackend::Hybrid),
                    Err(e) => { set_last_error(format!("hybrid moe model load failed: {e}")); return AegonStatus::ErrBackend; }
                }
            }
            AegonBackend::Auto => {
                if let Ok(m) = Qwen4MoeHexagonModel::load(weights.clone(), &eng.dsp_lib_dir, HEXAGON_MAX_CTX) {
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

    let vision = vision_weights.map(|w| Arc::new(VisionRuntime::new(w, inner.vision_device(), eng.num_threads)));
    let model = Box::new(AegonModel {
        inner,
        vision,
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
        ModelInner::Gemma4Hybrid(slot) => {
            let effective_ctx = max_ctx.min(slot.max_ctx);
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
            let effective_ctx = max_ctx.min(slot.max_ctx);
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
        ModelInner::Qwen4MoeHybrid(hm) => {
            let effective_ctx = max_ctx.min(hm.max_ctx);
            match Qwen4MoeHybridSession::new(
                Arc::clone(hm),
                effective_ctx,
                m.num_threads,
                StagedHybridConfig::from_env(),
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
    };

    let speculative_enabled = std::env::var("AEGON_SPECULATIVE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);

    let sess = Box::new(AegonSession {
        inner,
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
        s.vision_totals = VisionTotals::default();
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

/// Prefill `spans`, update the statistics and sample the first new token.
fn run_prefill(s: &mut AegonSession, spans: &[PrefillSpan<'_>]) -> AegonStatus {
    let t0 = Instant::now();
    let result = match spans {
        [] => Ok(()),
        [PrefillSpan::Tokens(tokens)] => s.inner.prefill_tokens(tokens),
        _ => s.inner.prefill_spans(spans),
    };
    if let Err(e) = result {
        let is_context_full = e.contains("context full") || e.contains("context length exceeded");
        let is_backend =
            !is_context_full && (e.contains("hybrid handoff") || e.contains("hybrid moe"));
        set_last_error(e);
        return if is_backend {
            AegonStatus::ErrBackend
        } else {
            AegonStatus::ErrContextFull
        };
    }
    s.prefill_tokens += spans_len(spans) as u32;
    s.prefill_ms += t0.elapsed().as_secs_f64() * 1e3;
    s.pending_tokens.clear();
    if !spans.is_empty() {
        for span in spans {
            if let PrefillSpan::Tokens(tokens) = span {
                s.drafter.extend_tokens(tokens);
            }
        }
        let next = s.sampler.sample(s.inner.logits());
        s.last_token = Some(next);
        s.drafter.push_token(next);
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
    let toks: Vec<u32> = if count == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(tokens, count) }.iter().map(|&t| t as u32).collect()
    };
    if toks.is_empty() {
        run_prefill(s, &[])
    } else {
        run_prefill(s, &[PrefillSpan::Tokens(&toks)])
    }
}

/// `aegon_image_t`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonImage {
    pub rgb: *const u8,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub max_tokens: u32,
}

/// `aegon_vision_stats_t`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonVisionStats {
    pub images: u32,
    pub image_tokens: u32,
    pub encode_ms: f64,
    pub load_ms: f64,
    pub encoder_backend: AegonBackend,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_has_vision(model: *const AegonModel) -> i32 {
    (!model.is_null() && unsafe { &*model }.vision.is_some()) as i32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_prefill_multimodal(
    session: *mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    images: *const AegonImage,
    image_count: usize,
) -> AegonStatus {
    if session.is_null() || prompt.is_null() || (image_count > 0 && images.is_null()) {
        set_last_error("null argument to aegon_session_prefill_multimodal");
        return AegonStatus::ErrInvalidArg;
    }
    let s = unsafe { &mut *session };
    let bytes = unsafe { std::slice::from_raw_parts(prompt.cast::<u8>(), prompt_len) };
    let prompt = String::from_utf8_lossy(bytes);
    let add_bos = s.inner.pos() == 0;
    if image_count == 0 {
        let ids = s.inner.tokenizer().encode(&prompt, add_bos);
        return if ids.is_empty() { AegonStatus::Ok } else { run_prefill(s, &[PrefillSpan::Tokens(&ids)]) };
    }
    let Some(vision) = s.vision.clone() else {
        set_last_error("this model file has no vision encoder");
        return AegonStatus::ErrInvalidArg;
    };
    let mut views = Vec::with_capacity(image_count);
    for (i, img) in unsafe { std::slice::from_raw_parts(images, image_count) }.iter().enumerate() {
        let row = img.width as usize * 3;
        let stride = if img.stride == 0 { row } else { img.stride as usize };
        let len = stride.checked_mul(img.height as usize).filter(|&n| n <= isize::MAX as usize);
        let (Some(len), false) = (len, img.rgb.is_null()) else {
            set_last_error(format!("image {i} has no pixels or an invalid size"));
            return AegonStatus::ErrInvalidArg;
        };
        // The last row may end before the full stride.
        let len = len.saturating_sub(stride.saturating_sub(row));
        let rgb = unsafe { std::slice::from_raw_parts(img.rgb, len) };
        match RgbImage::new(rgb, img.width as usize, img.height as usize, stride) {
            Ok(v) => views.push((v, (img.max_tokens > 0).then_some(img.max_tokens as usize))),
            Err(e) => {
                set_last_error(format!("image {i}: {e}"));
                return AegonStatus::ErrInvalidArg;
            }
        }
    }
    let text = match vision.tokenize_around_images(s.inner.tokenizer(), &prompt, image_count, add_bos) {
        Ok(t) => t,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrInvalidArg;
        }
    };
    let embeds = match vision.encode(&views, &mut s.vision_totals) {
        Ok(e) => e,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrBackend;
        }
    };
    run_prefill(s, &interleave(&text, &embeds))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_vision_stats(
    session: *const AegonSession,
    out_stats: *mut AegonVisionStats,
) -> AegonStatus {
    if session.is_null() || out_stats.is_null() {
        return AegonStatus::ErrInvalidArg;
    }
    let v = unsafe { &*session }.vision_totals;
    unsafe {
        *out_stats = AegonVisionStats {
            images: v.images,
            image_tokens: v.image_tokens,
            encode_ms: v.encode_ms,
            load_ms: v.load_ms,
            encoder_backend: v.backend,
        }
    };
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
            SessionInner::Gemma4Hybrid(hs) => hs.speculative_room(),
            SessionInner::Qwen35Hybrid(hs) => hs.speculative_room(),
            SessionInner::Qwen4MoeHybrid(hs) => hs.speculative_room(),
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
                    SessionInner::Gemma4Hybrid(hs) => hs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
                    SessionInner::Qwen35Hybrid(hs) => hs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
                    SessionInner::Qwen4MoeHybrid(hs) => hs.forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf),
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
                    SessionInner::Gemma4Hybrid(hs) => hs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
                    SessionInner::Qwen35Hybrid(hs) => hs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
                    SessionInner::Qwen4MoeHybrid(hs) => hs.commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens),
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
    unsafe {
        aegon_generate_multimodal(session, prompt, prompt_len, std::ptr::null(), 0, max_new_tokens, cb, user_data)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_generate_multimodal(
    session: *mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    images: *const AegonImage,
    image_count: usize,
    max_new_tokens: u32,
    cb: AegonTokenCb,
    user_data: *mut c_void,
) -> AegonStatus {
    let st = unsafe { aegon_session_prefill_multimodal(session, prompt, prompt_len, images, image_count) };
    if st != AegonStatus::Ok {
        return st;
    }
    let s = unsafe { &mut *session };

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
            vtcm_bytes: s.inner.vtcm_bytes().unwrap_or(s.vtcm_bytes),
        };
    }
    AegonStatus::Ok
}

/// Rust-only helper for CLI/diagnostics: returns hybrid handoff telemetry if this session
/// uses the hybrid backend, without changing the stable C ABI `aegon_stats_t` layout.
pub unsafe fn session_hybrid_stats(session: *const AegonSession) -> Option<HybridHandoffStats> {
    if session.is_null() {
        return None;
    }
    let s = unsafe { &*session };
    s.inner.hybrid_stats()
}

/// Rust-only helper for CLI/diagnostics: returns staged hybrid MoE telemetry (separating
/// Vulkan load/release and Hexagon init from pure state handoff) without changing C ABI.
pub unsafe fn session_staged_hybrid_stats(session: *const AegonSession) -> Option<StagedHybridStats> {
    if session.is_null() {
        return None;
    }
    let s = unsafe { &*session };
    s.inner.staged_hybrid_stats()
}

#[cfg(test)]
mod abi_tests {
    use super::*;

    #[test]
    fn engine_create_accepts_hybrid_backend() {
        let opts = AegonEngineOpts {
            backend: AegonBackend::Hybrid,
            num_threads: 0,
            dsp_lib_dir: std::ptr::null(),
        };
        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let st = unsafe { aegon_engine_create(&opts, &mut engine) };
        assert_eq!(st, AegonStatus::Ok);
        assert!(!engine.is_null());
        assert_eq!(AegonBackend::Hybrid as i32, 4);
        unsafe { aegon_engine_destroy(engine) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_pack_file(
    input_gguf_path: *const c_char,
    output_aegon_path: *const c_char,
    profile: AegonPackProfile,
    cb: AegonPackProgressCb,
    user_data: *mut c_void,
) -> AegonStatus {
    unsafe {
        aegon_pack_file_with_vision(input_gguf_path, std::ptr::null(), output_aegon_path, profile, cb, user_data)
    }
}

unsafe fn path_arg(p: *const c_char) -> std::path::PathBuf {
    let c = unsafe { CStr::from_ptr(p) };
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Path::new(std::ffi::OsStr::from_bytes(c.to_bytes())).to_path_buf()
    }
    #[cfg(not(unix))]
    {
        Path::new(c.to_string_lossy().as_ref()).to_path_buf()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_pack_file_with_vision(
    input_gguf_path: *const c_char,
    vision_gguf_path: *const c_char,
    output_aegon_path: *const c_char,
    profile: AegonPackProfile,
    cb: AegonPackProgressCb,
    user_data: *mut c_void,
) -> AegonStatus {
    if input_gguf_path.is_null() || output_aegon_path.is_null() {
        set_last_error("null path argument to aegon_pack_file");
        return AegonStatus::ErrInvalidArg;
    }
    let in_path = unsafe { path_arg(input_gguf_path) };
    let out_path = unsafe { path_arg(output_aegon_path) };
    let vision_path = (!vision_gguf_path.is_null()).then(|| unsafe { path_arg(vision_gguf_path) });
    if [Some(&in_path), Some(&out_path), vision_path.as_ref()].into_iter().flatten().any(|p| p.as_os_str().is_empty()) {
        set_last_error("empty path argument to aegon_pack_file");
        return AegonStatus::ErrInvalidArg;
    }

    let opts = PackOptions::new(PackProfile::from(profile));
    let mut progress_cb = |p: PackProgress| -> bool {
        let Some(f) = cb else {
            return true;
        };
        let clean = p.stage.replace('\0', " ");
        let c_stage = CString::new(clean).ok();
        let stage_ptr = c_stage.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        let rc = unsafe { f(p.fraction, stage_ptr, user_data) };
        rc == 0
    };

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pack_file_with_vision(&in_path, vision_path.as_deref(), &out_path, &opts, &mut progress_cb)
    }));

    match result {
        Ok(Ok(_summary)) => AegonStatus::Ok,
        Ok(Err(err)) => {
            set_last_error(err.to_string());
            match err {
                PackError::Cancelled => AegonStatus::ErrCancelled,
                PackError::InvalidArg(_) => AegonStatus::ErrInvalidArg,
                PackError::Io(_) => AegonStatus::ErrIo,
                PackError::Format(_) => AegonStatus::ErrFormat,
            }
        }
        Err(_) => {
            set_last_error("internal panic during aegon_pack_file");
            AegonStatus::ErrFormat
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::pack::pack_file;
    use std::fs::File;
    use std::io::Write;
    use std::path::PathBuf;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(kvs: &mut Vec<(String, Vec<u8>)>, k: &str, v: &str) {
        let mut b = Vec::new();
        b.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut b, v);
        kvs.push((k.to_string(), b));
    }

    fn kv_u32(kvs: &mut Vec<(String, Vec<u8>)>, k: &str, v: u32) {
        let mut b = Vec::new();
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
        kvs.push((k.to_string(), b));
    }

    fn build_tiny_gemma4_gguf(path: &Path) {
        let mut kvs: Vec<(String, Vec<u8>)> = Vec::new();
        kv_str(&mut kvs, "general.architecture", "gemma4");
        kv_u32(&mut kvs, "gemma4.block_count", 4);
        kv_u32(&mut kvs, "gemma4.embedding_length", 512);
        kv_u32(&mut kvs, "gemma4.feed_forward_length", 512);
        kv_u32(&mut kvs, "gemma4.attention.head_count", 2);
        kv_u32(&mut kvs, "gemma4.attention.head_count_kv", 1);
        kv_u32(&mut kvs, "gemma4.attention.key_length", 256);
        kv_u32(&mut kvs, "gemma4.attention.key_length_swa", 256);
        kv_u32(&mut kvs, "gemma4.attention.sliding_window", 64);
        kv_u32(&mut kvs, "gemma4.attention.shared_kv_layers", 1);
        kv_u32(&mut kvs, "gemma4.embedding_length_per_layer_input", 0);
        {
            let toks = ["<pad>", "<eos>", "<bos>", "hello", "world", "a", "b", "c"];
            let mut b = Vec::new();
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(toks.len() as u64).to_le_bytes());
            for t in toks {
                push_str(&mut b, t);
            }
            kvs.push(("tokenizer.ggml.tokens".to_string(), b));
        }
        kv_u32(&mut kvs, "tokenizer.ggml.bos_token_id", 2);
        kv_u32(&mut kvs, "tokenizer.ggml.eos_token_id", 1);

        let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut add_f32 = |name: &str, dims: &[u64], seed: u32| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = (((i as u32).wrapping_add(seed) as f32) * 0.17).sin() * 0.5;
                data.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push((name.to_string(), dims.to_vec(), data));
        };

        add_f32("token_embd.weight", &[512, 8], 1);
        add_f32("output_norm.weight", &[512], 2);
        for l in 0..4u32 {
            let s = 10 + l * 20;
            add_f32(&format!("blk.{l}.attn_norm.weight"), &[512], s);
            add_f32(&format!("blk.{l}.post_attention_norm.weight"), &[512], s + 1);
            add_f32(&format!("blk.{l}.ffn_norm.weight"), &[512], s + 2);
            add_f32(&format!("blk.{l}.post_ffw_norm.weight"), &[512], s + 3);
            add_f32(&format!("blk.{l}.layer_output_scale.weight"), &[1], s + 4);
            add_f32(&format!("blk.{l}.attn_q_norm.weight"), &[256], s + 5);
            add_f32(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 6);
            add_f32(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 7);
            if l < 3 {
                add_f32(&format!("blk.{l}.attn_k_norm.weight"), &[256], s + 8);
                add_f32(&format!("blk.{l}.attn_k.weight"), &[512, 256], s + 9);
                add_f32(&format!("blk.{l}.attn_v.weight"), &[512, 256], s + 10);
            }
            add_f32(&format!("blk.{l}.ffn_gate.weight"), &[512, 512], s + 11);
            add_f32(&format!("blk.{l}.ffn_up.weight"), &[512, 512], s + 12);
            add_f32(&format!("blk.{l}.ffn_down.weight"), &[512, 512], s + 13);
        }

        let align = 32usize;
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in &kvs {
            push_str(&mut hdr, k);
            hdr.extend_from_slice(v);
        }
        let mut rel_off = 0usize;
        let mut rel_offs = Vec::with_capacity(tensors.len());
        for (_, _, data) in &tensors {
            rel_off = (rel_off + align - 1) & !(align - 1);
            rel_offs.push(rel_off as u64);
            rel_off += data.len();
        }
        for ((name, dims, _), &off) in tensors.iter().zip(rel_offs.iter()) {
            push_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        let pad = ((hdr.len() + align - 1) & !(align - 1)) - hdr.len();
        hdr.resize(hdr.len() + pad, 0);

        let mut f = File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
        let mut cur = 0usize;
        for ((_, _, data), &off) in tensors.iter().zip(rel_offs.iter()) {
            let target = off as usize;
            if target > cur {
                f.write_all(&vec![0u8; target - cur]).unwrap();
                cur = target;
            }
            f.write_all(data).unwrap();
            cur += data.len();
        }
        f.flush().unwrap();
    }

    fn tmp_file(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("aegon_abi_pack_test_{}_{}", std::process::id(), tag))
    }

    struct CbState {
        fractions: Vec<f32>,
        stages: Vec<String>,
        cancel_after: Option<f32>,
    }

    unsafe extern "C" fn test_progress_cb(
        fraction: f32,
        stage: *const c_char,
        user_data: *mut c_void,
    ) -> c_int {
        let state = unsafe { &mut *(user_data as *mut CbState) };
        state.fractions.push(fraction);
        if !stage.is_null() {
            let s = unsafe { CStr::from_ptr(stage) }.to_string_lossy().into_owned();
            state.stages.push(s);
        }
        if let Some(thresh) = state.cancel_after {
            if fraction > thresh {
                return 1;
            }
        }
        0
    }

    #[test]
    fn c_abi_pack_file_roundtrip_progress_and_matches_library() {
        let gguf = tmp_file("gemma4.gguf");
        let out_c = tmp_file("gemma4_cabi.aegon");
        let out_rs = tmp_file("gemma4_rust.aegon");
        build_tiny_gemma4_gguf(&gguf);

        let c_in = CString::new(gguf.to_string_lossy().as_ref()).unwrap();
        let c_out = CString::new(out_c.to_string_lossy().as_ref()).unwrap();

        let mut state = CbState {
            fractions: Vec::new(),
            stages: Vec::new(),
            cancel_after: None,
        };
        let status = unsafe {
            aegon_pack_file(
                c_in.as_ptr(),
                c_out.as_ptr(),
                AegonPackProfile::Q3M,
                Some(test_progress_cb),
                (&mut state as *mut CbState).cast(),
            )
        };
        assert_eq!(status, AegonStatus::Ok);
        assert!(state.fractions.len() >= 4);
        assert_eq!(*state.fractions.first().unwrap(), 0.0);
        assert_eq!(*state.fractions.last().unwrap(), 1.0);
        for w in state.fractions.windows(2) {
            assert!(w[1] >= w[0], "non-monotonic C ABI progress: {} -> {}", w[0], w[1]);
        }
        assert_eq!(state.stages.len(), state.fractions.len());

        // Matches Rust library byte-for-byte
        pack_file(&gguf, &out_rs, &PackOptions::new(PackProfile::Q3M), &mut |_| true).unwrap();
        assert_eq!(std::fs::read(&out_c).unwrap(), std::fs::read(&out_rs).unwrap());

        // Also works with NULL progress callback
        let out_null_cb = tmp_file("gemma4_null_cb.aegon");
        let c_out_null = CString::new(out_null_cb.to_string_lossy().as_ref()).unwrap();
        let status_null = unsafe {
            aegon_pack_file(
                c_in.as_ptr(),
                c_out_null.as_ptr(),
                AegonPackProfile::Q4,
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(status_null, AegonStatus::Ok);
        assert!(out_null_cb.exists());

        let _ = std::fs::remove_file(&gguf);
        let _ = std::fs::remove_file(&out_c);
        let _ = std::fs::remove_file(&out_rs);
        let _ = std::fs::remove_file(&out_null_cb);
    }

    #[test]
    fn c_abi_pack_file_cancel_and_error_codes() {
        let gguf = tmp_file("gemma4_cancel.gguf");
        let out_cancel = tmp_file("gemma4_cancel.aegon");
        let tmp_cancel = aegon_core::pack::tmp_path_for(&out_cancel);
        build_tiny_gemma4_gguf(&gguf);

        let c_in = CString::new(gguf.to_string_lossy().as_ref()).unwrap();
        let c_out = CString::new(out_cancel.to_string_lossy().as_ref()).unwrap();

        let mut state = CbState {
            fractions: Vec::new(),
            stages: Vec::new(),
            cancel_after: Some(0.25),
        };
        let status = unsafe {
            aegon_pack_file(
                c_in.as_ptr(),
                c_out.as_ptr(),
                AegonPackProfile::Q3S,
                Some(test_progress_cb),
                (&mut state as *mut CbState).cast(),
            )
        };
        assert_eq!(status, AegonStatus::ErrCancelled);
        assert_eq!(status as i32, -7);
        assert!(!out_cancel.exists());
        assert!(!tmp_cancel.exists());
        let err_msg = unsafe { CStr::from_ptr(aegon_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(!err_msg.is_empty());

        // Null pointer -> ErrInvalidArg
        let st_null = unsafe {
            aegon_pack_file(
                std::ptr::null(),
                c_out.as_ptr(),
                AegonPackProfile::Q4,
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(st_null, AegonStatus::ErrInvalidArg);

        // Missing file -> ErrIo
        let c_missing = CString::new("/tmp/aegon_definitely_missing_input_file.gguf").unwrap();
        let st_io = unsafe {
            aegon_pack_file(
                c_missing.as_ptr(),
                c_out.as_ptr(),
                AegonPackProfile::Q4,
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(st_io, AegonStatus::ErrIo);

        // Invalid magic -> ErrFormat
        let bad_file = tmp_file("bad_magic.gguf");
        std::fs::write(&bad_file, b"NOT_A_GGUF_FILE_AT_ALL_12345").unwrap();
        let c_bad = CString::new(bad_file.to_string_lossy().as_ref()).unwrap();
        let st_fmt = unsafe {
            aegon_pack_file(
                c_bad.as_ptr(),
                c_out.as_ptr(),
                AegonPackProfile::Q4,
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(st_fmt, AegonStatus::ErrFormat);

        let _ = std::fs::remove_file(&bad_file);
        let _ = std::fs::remove_file(&gguf);
    }
}
