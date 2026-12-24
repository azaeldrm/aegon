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
    Gemma4StagedFactory, Gemma4StagedHybridModel, Gemma4StagedHybridSession, Qwen35StagedFactory,
    Qwen35StagedHybridModel, Qwen35StagedHybridSession, Qwen4MoeHybridModel, Qwen4MoeHybridSession,
    Qwen4MoeStagedFactory, StagedHybridConfig, StagedHybridFactory, StagedHybridModel,
    StagedHybridSession, StagedHybridStats,
};

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use aegon_core::config::{Gemma4Config, ModelArch, Qwen35Config, with_moe_top_k};
use aegon_core::dspark::{AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink, DSparkConfig};
use aegon_core::mem_guard::{HybridMode, choose_hybrid_mode_live};
use aegon_core::mtp::{
    MtpDrafter, MtpKvSlots, MtpQuantFormat, NgramDrafter, verify_draft_ids_eos,
    verify_draft_with_sampler_eos,
};
use aegon_core::pack::{PackError, PackOptions, PackProfile, PackProgress, pack_file_with_vision};
use aegon_core::quant::f16_to_f32;
use aegon_core::sampler::Sampler;
use aegon_core::spec_policy::{AdaptiveSpecPolicy, DraftCostModel, DraftPlan, MAX_DRAFT_K};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillSpan, spans_len};
use aegon_core::vision_image::RgbImage;
use aegon_core::vision_model::VisionWeights;
use aegon_core::weights::WeightSource;
use aegon_cpu::dspark::{DSparkCpuDrafter, DSparkQuantFormat, DSparkTargetHead};
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_cpu::mtp_gemma4::{FastGemma4MtpDrafter, Gemma4EmbedSource, Gemma4MtpConfig};
use aegon_cpu::mtp_qwen35::{FastQwen35MtpDrafter, Qwen35MtpConfig};
use aegon_cpu::pool::FastCoreGuard;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_cpu::qwen4_moe::{Qwen4MoeCpuModel, Qwen4MoeCpuSession};
use multimodal::{VisionDevice, VisionRuntime, VisionTotals, interleave};
use aegon_hexagon::dspark_dsp::{
    DSparkHexagonConfig, DSparkHexagonDrafter, estimate_dspark_dsp_memory,
};
use aegon_hexagon::gemma4_dsp::{
    Gemma4HexagonModel, Gemma4HexagonSession, max_hexagon_ctx as gemma4_max_hexagon_ctx,
    planned_gemma4_hexagon_bytes,
};
use aegon_hexagon::hex_kv_format_from_env;
use aegon_hexagon::mtp_gemma4_dsp::Gemma4MtpDspDrafter;
use aegon_hexagon::mtp_qwen35_dsp::{Qwen35MtpDspConfig, Qwen35MtpDspDrafter};
use aegon_hexagon::qwen35_dsp::{
    Qwen35HexagonModel, Qwen35HexagonSession, max_hexagon_ctx as qwen35_max_hexagon_ctx,
    planned_qwen35_hexagon_bytes,
};
use aegon_hexagon::qwen4_moe_dsp::{
    Qwen4MoeHexagonModel, Qwen4MoeHexagonSession, max_hexagon_ctx as qwen4_moe_max_hexagon_ctx,
    planned_qwen4_moe_hexagon_bytes,
};
use aegon_vulkan::{
    DSparkGpuQuant, DSparkVulkanDrafter, Gemma4MtpVulkanDrafter, Gemma4VulkanModel,
    Gemma4VulkanSession, MtpHeadFormat, Qwen35MtpGpuConfig, Qwen35MtpVulkanDrafter,
    Qwen35VulkanModel, Qwen35VulkanSession, Qwen4MoeVulkanModel, Qwen4MoeVulkanSession,
};
use aegon_vulkan::vk::with_vk_cache_path;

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

impl TryFrom<c_int> for AegonBackend {
    type Error = ();
    fn try_from(v: c_int) -> Result<Self, ()> {
        match v {
            0 => Ok(AegonBackend::Auto),
            1 => Ok(AegonBackend::Cpu),
            2 => Ok(AegonBackend::Hexagon),
            3 => Ok(AegonBackend::Vulkan),
            4 => Ok(AegonBackend::Hybrid),
            _ => Err(()),
        }
    }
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

impl TryFrom<c_int> for AegonPackProfile {
    type Error = ();
    fn try_from(v: c_int) -> Result<Self, ()> {
        match v {
            0 => Ok(AegonPackProfile::Q4),
            1 => Ok(AegonPackProfile::Q3M),
            2 => Ok(AegonPackProfile::Q3S),
            _ => Err(()),
        }
    }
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

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonSpeculativeMode {
    Default = 0,
    On = 1,
    Off = 2,
}

impl TryFrom<u32> for AegonSpeculativeMode {
    type Error = ();
    fn try_from(v: u32) -> Result<Self, ()> {
        match v {
            0 => Ok(AegonSpeculativeMode::Default),
            1 => Ok(AegonSpeculativeMode::On),
            2 => Ok(AegonSpeculativeMode::Off),
            _ => Err(()),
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
    pub vk_cache_path: *const c_char,
    pub max_context_len: u32,
    pub speculative_mode: u32,
}

/// ABI-identical mirror of `AegonEngineOpts` with `backend` as a raw `c_int` so
/// `aegon_engine_create` can read and validate the discriminant without creating
/// a Rust enum value (which would be UB for an out-of-range C `int`).
#[repr(C)]
struct RawAegonEngineOpts {
    backend: c_int,
    num_threads: u32,
    dsp_lib_dir: *const c_char,
    vk_cache_path: *const c_char,
    max_context_len: u32,
    speculative_mode: u32,
}

const _: () = {
    assert!(std::mem::size_of::<AegonBackend>() == std::mem::size_of::<c_int>());
    assert!(std::mem::align_of::<AegonBackend>() == std::mem::align_of::<c_int>());
    assert!(std::mem::size_of::<AegonPackProfile>() == std::mem::size_of::<c_int>());
    assert!(std::mem::align_of::<AegonPackProfile>() == std::mem::align_of::<c_int>());
    assert!(std::mem::size_of::<AegonSpeculativeMode>() == std::mem::size_of::<c_int>());
    assert!(std::mem::align_of::<AegonSpeculativeMode>() == std::mem::align_of::<c_int>());
    assert!(std::mem::size_of::<RawAegonEngineOpts>() == std::mem::size_of::<AegonEngineOpts>());
    assert!(std::mem::align_of::<RawAegonEngineOpts>() == std::mem::align_of::<AegonEngineOpts>());
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, backend)
            == std::mem::offset_of!(AegonEngineOpts, backend)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, num_threads)
            == std::mem::offset_of!(AegonEngineOpts, num_threads)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, dsp_lib_dir)
            == std::mem::offset_of!(AegonEngineOpts, dsp_lib_dir)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, vk_cache_path)
            == std::mem::offset_of!(AegonEngineOpts, vk_cache_path)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, max_context_len)
            == std::mem::offset_of!(AegonEngineOpts, max_context_len)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, speculative_mode)
            == std::mem::offset_of!(AegonEngineOpts, speculative_mode)
    );
};

#[inline]
fn valid_slice_len<T>(len: usize) -> bool {
    let elem = std::mem::size_of::<T>();
    elem == 0 || len <= (isize::MAX as usize) / elem
}

#[inline]
fn ffi_status_guard(
    fn_name: &'static str,
    panic_status: AegonStatus,
    f: impl FnOnce() -> AegonStatus,
) -> AegonStatus {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(st) => st,
        Err(_) => {
            set_last_error(format!("internal panic in {fn_name}"));
            panic_status
        }
    }
}

#[inline]
fn ffi_void_guard(fn_name: &'static str, f: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
        set_last_error(format!("internal panic in {fn_name}"));
    }
}

#[repr(C)]
pub struct AegonSessionOpts {
    pub max_context_len: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    pub speculative_mode: u32,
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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AegonSpecStats {
    pub ngram_rounds: u64,
    pub ngram_drafted: u64,
    pub ngram_accepted: u64,
    pub mtp_rounds: u64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub plain_steps: u64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub plain_ms: f64,
}

pub type AegonTokenCb =
    Option<unsafe extern "C" fn(i32, *const c_char, usize, *mut c_void) -> c_int>;

pub struct AegonEngine {
    backend: AegonBackend,
    num_threads: usize,
    dsp_lib_dir: String,
    vk_cache_path: Option<PathBuf>,
    max_context_len: usize,
    /// Explicit context request from `AegonEngineOpts::max_context_len` or `AEGON_MAX_CTX`
    /// (`0` when neither was provided).
    requested_max_context_len: usize,
    speculative_enabled: bool,
    /// Experts per token for models loaded next; 0 = env, else the model's default.
    moe_top_k: AtomicU32,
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
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        Gemma4VulkanSession::forward_token_argmax(self, token_id)
    }
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Gemma4VulkanSession::forward_verify_argmax(self, tokens, out_ids)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Gemma4VulkanSession::verify_hidden(self, row)
    }
    fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        Gemma4VulkanSession::read_mtp_kv(self, from, to, out)
    }
}

impl HybridBackendSession for Gemma4HexagonSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Gemma4HexagonSession::reset(self); }
    fn yield_npu(&mut self) { Gemma4HexagonSession::yield_dsp(self); }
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
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        Gemma4HexagonSession::forward_token_argmax(self, token_id)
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
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Gemma4HexagonSession::forward_verify_batch_greedy(self, tokens, out_ids)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Gemma4HexagonSession::verify_hidden(self, row)
    }
    fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        Gemma4HexagonSession::read_mtp_kv(self, from, to, out)
    }
    fn hint_draft_tokens(&self, tokens: &[u32]) {
        Gemma4HexagonSession::hint_ple_tokens(self, tokens);
    }
}

impl HybridBackendSession for Gemma4CpuSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Gemma4CpuSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Gemma4CpuSession::prefill_tokens(self, tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Gemma4CpuSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Gemma4CpuSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Gemma4CpuSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Gemma4CpuSession::commit_verify(self, batch_len, keep_tokens)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Gemma4CpuSession::verify_hidden(self, row)
    }
    fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        Gemma4CpuSession::read_mtp_kv(self, from, to, out)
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
        Qwen35VulkanSession::can_speculative_verify(self, batch_len)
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
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        Qwen35VulkanSession::forward_token_argmax(self, token_id)
    }
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Qwen35VulkanSession::forward_verify_argmax(self, tokens, out_ids)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Qwen35VulkanSession::verify_hidden(self, row)
    }
    fn set_prefill_hidden_window(&mut self, n: usize) {
        Qwen35VulkanSession::set_prefill_hidden_window(self, n)
    }
    fn prefill_hidden(&self) -> (usize, &[f32]) {
        Qwen35VulkanSession::prefill_hidden(self)
    }
    fn supports_aux_hidden(&self) -> bool {
        Qwen35VulkanSession::supports_aux_hidden(self)
    }
    fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        Qwen35VulkanSession::set_aux_hidden_layers(self, layers)
    }
    fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        Qwen35VulkanSession::verify_aux_hidden(self, row)
    }
    fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        Qwen35VulkanSession::verify_aux_hidden_device(self)
    }
    fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35VulkanSession::prefill_tokens_with_aux(self, tokens, aux_sink)
    }
    fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35VulkanSession::prefill_spans_with_aux(self, spans, aux_sink)
    }
}

impl HybridBackendSession for Qwen35HexagonSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen35HexagonSession::reset(self); }
    fn yield_npu(&mut self) { Qwen35HexagonSession::yield_dsp(self); }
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
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        Qwen35HexagonSession::forward_token_argmax(self, token_id)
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
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Qwen35HexagonSession::forward_verify_batch_greedy(self, tokens, out_ids)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Qwen35HexagonSession::verify_hidden(self, row)
    }
    fn set_prefill_hidden_window(&mut self, n: usize) {
        Qwen35HexagonSession::set_prefill_hidden_window(self, n)
    }
    fn prefill_hidden(&self) -> (usize, &[f32]) {
        Qwen35HexagonSession::prefill_hidden(self)
    }
    fn supports_aux_hidden(&self) -> bool {
        Qwen35HexagonSession::supports_aux_hidden(self)
    }
    fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        Qwen35HexagonSession::set_aux_hidden_layers(self, layers)
    }
    fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        Qwen35HexagonSession::verify_aux_hidden(self, row)
    }
    fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        Qwen35HexagonSession::verify_aux_hidden_device(self)
    }
    fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35HexagonSession::prefill_tokens_with_aux(self, tokens, aux_sink)
    }
    fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35HexagonSession::prefill_spans_with_aux(self, spans, aux_sink)
    }
}

impl HybridBackendSession for Qwen35CpuSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen35CpuSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen35CpuSession::prefill_tokens(self, tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen35CpuSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen35CpuSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen35CpuSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen35CpuSession::commit_verify(self, batch_len, keep_tokens)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Qwen35CpuSession::verify_hidden(self, row)
    }
    fn set_prefill_hidden_window(&mut self, n: usize) {
        Qwen35CpuSession::set_prefill_hidden_window(self, n)
    }
    fn prefill_hidden(&self) -> (usize, &[f32]) {
        Qwen35CpuSession::prefill_hidden(self)
    }
    fn supports_aux_hidden(&self) -> bool {
        Qwen35CpuSession::supports_aux_hidden(self)
    }
    fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        Qwen35CpuSession::set_aux_hidden_layers(self, layers)
    }
    fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        Qwen35CpuSession::verify_aux_hidden(self, row)
    }
    fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35CpuSession::prefill_tokens_with_aux(self, tokens, aux_sink)
    }
    fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35CpuSession::prefill_spans_with_aux(self, spans, aux_sink)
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
    fn yield_npu(&mut self) { Qwen4MoeHexagonSession::yield_dsp(self); }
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
}

impl ModelInner {
    /// True iff sessions created from this model support multimodal image-span prefill.
    /// Must stay in sync with `SessionInner::supports_prefill_spans` / `prefill_spans`.
    fn supports_vision(&self) -> bool {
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
            | ModelInner::Gemma4StagedHybrid(_)
            | ModelInner::Qwen35Hexagon(_)
            | ModelInner::Qwen35StagedHybrid(_)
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
        }
    }
}

pub struct AegonModel {
    inner: ModelInner,
    model_path: PathBuf,
    vision: Option<Arc<VisionRuntime>>,
    num_threads: usize,
    active_backend: AegonBackend,
    /// Fixed context length the model was loaded with on Hexagon/Vulkan/Hybrid (`None` on CPU,
    /// where sessions allocate KV caches independently for any requested context length).
    loaded_max_ctx: Option<usize>,
    speculative_enabled: bool,
}

enum MtpSessionDrafter {
    Gemma4(Box<FastGemma4MtpDrafter>),
    Gemma4Gpu(Box<Gemma4MtpVulkanDrafter>),
    Gemma4Npu(Box<Gemma4MtpDspDrafter>),
    Qwen35(Box<FastQwen35MtpDrafter>),
    Qwen35Gpu(Box<Qwen35MtpVulkanDrafter>),
    Qwen35Npu(Box<Qwen35MtpDspDrafter>),
    DSpark(Box<DSparkCpuDrafter>),
    DSparkGpu(Box<DSparkVulkanDrafter>),
    DSparkNpu(Box<DSparkHexagonDrafter>),
}

impl MtpSessionDrafter {
    fn reset(&mut self) {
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
        }
    }
    fn draft_with_session(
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
                SessionInner::Gemma4Hybrid(hyb_sess) => {
                    let hex_sess = hyb_sess.decode_session();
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
                _ => Err("Gemma4MtpDspDrafter requires Gemma4Hexagon or Gemma4Hybrid session".into()),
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
        }
    }
    fn is_qwen35(&self) -> bool {
        matches!(
            self,
            MtpSessionDrafter::Qwen35(_)
                | MtpSessionDrafter::Qwen35Gpu(_)
                | MtpSessionDrafter::Qwen35Npu(_)
        )
    }
    fn is_dspark(&self) -> bool {
        matches!(
            self,
            MtpSessionDrafter::DSpark(_)
                | MtpSessionDrafter::DSparkGpu(_)
                | MtpSessionDrafter::DSparkNpu(_)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MtpDevicePref {
    Auto,
    Cpu,
    Gpu,
    Npu,
}

fn parse_mtp_device_pref(val: Option<&str>) -> MtpDevicePref {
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

/// Optional deterministic test controls for forcing draft lengths and wrong drafts.
#[derive(Clone, Debug, Default)]
pub struct SpecTestHooks {
    /// Repeating sequence of K values (`0..=3`) forced for MTP steps (empty = use adaptive policy).
    pub forced_k_pattern: Vec<usize>,
    /// If true, bypass N-gram drafting so MTP + `forced_k_pattern` runs on every step.
    pub disable_ngram: bool,
    /// Optional repeating pattern of draft positions to corrupt (`Some(idx)` flips `draft[idx]`,
    /// forcing a mismatch at `idx`; `None` leaves drafts intact).
    pub corrupt_pos_pattern: Vec<Option<usize>>,
}

enum SessionInner {
    Gemma4Cpu(Gemma4CpuSession),
    Gemma4Hexagon(Gemma4HexagonSession),
    Gemma4Vulkan(Gemma4VulkanSession),
    Gemma4Hybrid(HybridSession<Gemma4VulkanSession, Gemma4HexagonSession>),
    Gemma4HybridVk(HybridSession<Gemma4VulkanSession, Gemma4VulkanSession>),
    Gemma4StagedHybrid(Gemma4StagedHybridSession),
    Qwen35Cpu(Qwen35CpuSession),
    Qwen35Hexagon(Qwen35HexagonSession),
    Qwen35Vulkan(Qwen35VulkanSession),
    Qwen35Hybrid(HybridSession<Qwen35VulkanSession, Qwen35HexagonSession>),
    Qwen35HybridVk(HybridSession<Qwen35VulkanSession, Qwen35VulkanSession>),
    Qwen35StagedHybrid(Qwen35StagedHybridSession),
    Qwen4MoeCpu(Qwen4MoeCpuSession),
    Qwen4MoeHexagon(Qwen4MoeHexagonSession),
    Qwen4MoeVulkan(Qwen4MoeVulkanSession),
    Qwen4MoeHybrid(Qwen4MoeHybridSession),
}

impl SessionInner {
    fn max_ctx(&self) -> usize {
        match self {
            SessionInner::Gemma4Cpu(s) => s.max_ctx,
            SessionInner::Gemma4Hexagon(s) => s.max_ctx,
            SessionInner::Gemma4Vulkan(s) => s.max_ctx,
            SessionInner::Gemma4Hybrid(s) => s.max_ctx(),
            SessionInner::Gemma4HybridVk(s) => s.max_ctx(),
            SessionInner::Gemma4StagedHybrid(s) => s.max_ctx(),
            SessionInner::Qwen35Cpu(s) => s.max_ctx,
            SessionInner::Qwen35Hexagon(s) => s.max_ctx,
            SessionInner::Qwen35Vulkan(s) => s.max_ctx,
            SessionInner::Qwen35Hybrid(s) => s.max_ctx(),
            SessionInner::Qwen35HybridVk(s) => s.max_ctx(),
            SessionInner::Qwen35StagedHybrid(s) => s.max_ctx(),
            SessionInner::Qwen4MoeCpu(s) => s.max_ctx,
            SessionInner::Qwen4MoeHexagon(s) => s.max_ctx,
            SessionInner::Qwen4MoeVulkan(s) => s.max_ctx,
            SessionInner::Qwen4MoeHybrid(s) => s.max_ctx(),
        }
    }
    fn pos(&self) -> usize {
        match self {
            SessionInner::Gemma4Cpu(s) => s.pos,
            SessionInner::Gemma4Hexagon(s) => s.pos,
            SessionInner::Gemma4Vulkan(s) => s.pos,
            SessionInner::Gemma4Hybrid(s) => s.pos(),
            SessionInner::Gemma4HybridVk(s) => s.pos(),
            SessionInner::Gemma4StagedHybrid(s) => s.pos(),
            SessionInner::Qwen35Cpu(s) => s.pos,
            SessionInner::Qwen35Hexagon(s) => s.pos,
            SessionInner::Qwen35Vulkan(s) => s.pos,
            SessionInner::Qwen35Hybrid(s) => s.pos(),
            SessionInner::Qwen35HybridVk(s) => s.pos(),
            SessionInner::Qwen35StagedHybrid(s) => s.pos(),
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
            SessionInner::Gemma4HybridVk(s) => s.reset(),
            SessionInner::Gemma4StagedHybrid(s) => s.reset(),
            SessionInner::Qwen35Cpu(s) => s.reset(),
            SessionInner::Qwen35Hexagon(s) => s.reset(),
            SessionInner::Qwen35Vulkan(s) => s.reset(),
            SessionInner::Qwen35Hybrid(s) => s.reset(),
            SessionInner::Qwen35HybridVk(s) => s.reset(),
            SessionInner::Qwen35StagedHybrid(s) => s.reset(),
            SessionInner::Qwen4MoeCpu(s) => s.reset(),
            SessionInner::Qwen4MoeHexagon(s) => s.reset(),
            SessionInner::Qwen4MoeVulkan(s) => s.reset(),
            SessionInner::Qwen4MoeHybrid(s) => s.reset(),
        }
    }
    fn yield_npu(&mut self) {
        match self {
            SessionInner::Gemma4Hexagon(s) => s.yield_dsp(),
            SessionInner::Gemma4Hybrid(s) => s.yield_npu(),
            SessionInner::Gemma4StagedHybrid(s) => s.yield_npu(),
            SessionInner::Qwen35Hexagon(s) => s.yield_dsp(),
            SessionInner::Qwen35Hybrid(s) => s.yield_npu(),
            SessionInner::Qwen35StagedHybrid(s) => s.yield_npu(),
            SessionInner::Qwen4MoeHexagon(s) => s.yield_dsp(),
            SessionInner::Qwen4MoeHybrid(s) => s.yield_npu(),
            _ => {}
        }
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Vulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Hybrid(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4HybridVk(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4StagedHybrid(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Vulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Hybrid(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35HybridVk(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35StagedHybrid(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeCpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeHexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeVulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeHybrid(s) => s.forward_token(token_id, compute_logits),
        }
    }
    fn supports_greedy_token_fast_path(&self) -> bool {
        matches!(
            self,
            SessionInner::Gemma4Vulkan(_)
                | SessionInner::Qwen35Vulkan(_)
                | SessionInner::Gemma4Hexagon(_)
                | SessionInner::Qwen35Hexagon(_)
                | SessionInner::Gemma4Hybrid(_)
                | SessionInner::Qwen35Hybrid(_)
                | SessionInner::Gemma4HybridVk(_)
                | SessionInner::Qwen35HybridVk(_)
                | SessionInner::Gemma4StagedHybrid(_)
                | SessionInner::Qwen35StagedHybrid(_)
        )
    }
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        match self {
            SessionInner::Gemma4Vulkan(s) => s.forward_token_argmax(token_id),
            SessionInner::Qwen35Vulkan(s) => s.forward_token_argmax(token_id),
            SessionInner::Gemma4Hexagon(s) => s.forward_token_argmax(token_id),
            SessionInner::Qwen35Hexagon(s) => s.forward_token_argmax(token_id),
            SessionInner::Gemma4Hybrid(s) => s.forward_token_argmax(token_id),
            SessionInner::Qwen35Hybrid(s) => s.forward_token_argmax(token_id),
            SessionInner::Gemma4HybridVk(s) => s.forward_token_argmax(token_id),
            SessionInner::Qwen35HybridVk(s) => s.forward_token_argmax(token_id),
            SessionInner::Gemma4StagedHybrid(s) => s.forward_token_argmax(token_id),
            SessionInner::Qwen35StagedHybrid(s) => s.forward_token_argmax(token_id),
            _ => unreachable!(),
        }
    }
    fn supports_greedy_verify_fast_path(&self) -> bool {
        matches!(
            self,
            SessionInner::Gemma4Vulkan(_)
                | SessionInner::Qwen35Vulkan(_)
                | SessionInner::Gemma4Hexagon(_)
                | SessionInner::Qwen35Hexagon(_)
                | SessionInner::Gemma4Hybrid(_)
                | SessionInner::Qwen35Hybrid(_)
                | SessionInner::Gemma4HybridVk(_)
                | SessionInner::Qwen35HybridVk(_)
                | SessionInner::Gemma4StagedHybrid(_)
                | SessionInner::Qwen35StagedHybrid(_)
        )
    }
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Vulkan(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Qwen35Vulkan(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Gemma4Hexagon(s) => s.forward_verify_batch_greedy(tokens, out_ids),
            SessionInner::Qwen35Hexagon(s) => s.forward_verify_batch_greedy(tokens, out_ids),
            SessionInner::Gemma4Hybrid(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Qwen35Hybrid(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Gemma4HybridVk(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Qwen35HybridVk(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Gemma4StagedHybrid(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Qwen35StagedHybrid(s) => s.forward_verify_argmax(tokens, out_ids),
            _ => unreachable!(),
        }
    }
    fn hint_draft_tokens(&self, tokens: &[u32]) {
        match self {
            SessionInner::Gemma4Hexagon(s) => s.hint_ple_tokens(tokens),
            SessionInner::Gemma4Hybrid(s) => s.hint_draft_tokens(tokens),
            _ => {}
        }
    }
    fn speculative_room(&self, max_k: usize) -> usize {
        match self {
            SessionInner::Gemma4Cpu(s) => {
                speculative_room_step_down(s.max_ctx, s.pos, max_k, |b| s.can_speculative_verify(b))
            }
            SessionInner::Qwen35Cpu(s) => {
                speculative_room_step_down(s.max_ctx, s.pos, max_k, |b| s.can_speculative_verify(b))
            }
            SessionInner::Qwen35Vulkan(vs) => speculative_room_step_down(
                vs.max_ctx,
                vs.pos,
                max_k,
                |b| vs.can_speculative_verify(b),
            ),
            SessionInner::Gemma4Vulkan(gs) => speculative_room_step_down(
                gs.max_ctx,
                gs.pos,
                max_k,
                |b| gs.can_speculative_verify(b),
            ),
            SessionInner::Qwen35Hexagon(qs) => speculative_room_step_down(
                qs.max_ctx,
                qs.pos,
                max_k,
                |b| qs.can_speculative_verify(b),
            ),
            SessionInner::Qwen4MoeHexagon(qs) => speculative_room_step_down(
                qs.max_ctx,
                qs.pos,
                max_k,
                |b| qs.can_speculative_verify(b),
            ),
            SessionInner::Qwen4MoeVulkan(qs) => speculative_room_step_down(
                qs.max_ctx,
                qs.pos,
                max_k,
                |b| qs.can_speculative_verify(b),
            ),
            SessionInner::Gemma4Hexagon(gs) => speculative_room_step_down(
                gs.max_ctx,
                gs.pos,
                max_k,
                |b| gs.can_speculative_verify(b),
            ),
            SessionInner::Gemma4Hybrid(hs) => hs.speculative_room_up_to(max_k),
            SessionInner::Gemma4HybridVk(hs) => hs.speculative_room_up_to(max_k),
            SessionInner::Gemma4StagedHybrid(hs) => hs.speculative_room_up_to(max_k),
            SessionInner::Qwen35Hybrid(hs) => hs.speculative_room_up_to(max_k),
            SessionInner::Qwen35HybridVk(hs) => hs.speculative_room_up_to(max_k),
            SessionInner::Qwen35StagedHybrid(hs) => hs.speculative_room_up_to(max_k),
            SessionInner::Qwen4MoeHybrid(hs) => hs.speculative_room_up_to(max_k),
            SessionInner::Qwen4MoeCpu(_) => 0,
        }
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35Cpu(s) => s.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35Vulkan(vs) => vs.forward_verify_batch(tokens, out_logits),
            SessionInner::Gemma4Vulkan(gs) => gs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35Hexagon(qs) => qs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen4MoeHexagon(qs) => qs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen4MoeVulkan(qs) => qs.forward_verify_batch(tokens, out_logits),
            SessionInner::Gemma4Hexagon(gs) => gs.forward_verify_batch(tokens, out_logits),
            SessionInner::Gemma4Hybrid(hs) => hs.forward_verify_batch(tokens, out_logits),
            SessionInner::Gemma4HybridVk(hs) => hs.forward_verify_batch(tokens, out_logits),
            SessionInner::Gemma4StagedHybrid(hs) => hs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35Hybrid(hs) => hs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35HybridVk(hs) => hs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35StagedHybrid(hs) => hs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen4MoeHybrid(hs) => hs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen4MoeCpu(_) => Err("speculative verify unsupported on Qwen4Moe CPU".into()),
        }
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35Cpu(s) => s.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35Vulkan(vs) => vs.commit_verify(batch_len, keep_tokens),
            SessionInner::Gemma4Vulkan(gs) => gs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35Hexagon(qs) => qs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen4MoeHexagon(qs) => qs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen4MoeVulkan(qs) => qs.commit_verify(batch_len, keep_tokens),
            SessionInner::Gemma4Hexagon(gs) => gs.commit_verify(batch_len, keep_tokens),
            SessionInner::Gemma4Hybrid(hs) => hs.commit_verify(batch_len, keep_tokens),
            SessionInner::Gemma4HybridVk(hs) => hs.commit_verify(batch_len, keep_tokens),
            SessionInner::Gemma4StagedHybrid(hs) => hs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35Hybrid(hs) => hs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35HybridVk(hs) => hs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35StagedHybrid(hs) => hs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen4MoeHybrid(hs) => hs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen4MoeCpu(_) => Err("speculative verify unsupported on Qwen4Moe CPU".into()),
        }
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        match self {
            SessionInner::Gemma4Cpu(s) => s.verify_hidden(row),
            SessionInner::Gemma4Vulkan(s) => s.verify_hidden(row),
            SessionInner::Gemma4Hexagon(s) => s.verify_hidden(row),
            SessionInner::Gemma4Hybrid(s) => s.verify_hidden(row),
            SessionInner::Gemma4HybridVk(s) => s.verify_hidden(row),
            SessionInner::Qwen35Cpu(s) => s.verify_hidden(row),
            SessionInner::Qwen35Vulkan(s) => s.verify_hidden(row),
            SessionInner::Qwen35Hexagon(s) => s.verify_hidden(row),
            SessionInner::Qwen35Hybrid(s) => s.verify_hidden(row),
            SessionInner::Qwen35HybridVk(s) => s.verify_hidden(row),
            _ => &[],
        }
    }
    fn set_prefill_hidden_window(&mut self, n: usize) {
        match self {
            SessionInner::Qwen35Cpu(s) => s.set_prefill_hidden_window(n),
            SessionInner::Qwen35Vulkan(s) => s.set_prefill_hidden_window(n),
            SessionInner::Qwen35Hexagon(s) => s.set_prefill_hidden_window(n),
            SessionInner::Qwen35Hybrid(s) => s.set_prefill_hidden_window(n),
            SessionInner::Qwen35HybridVk(s) => s.set_prefill_hidden_window(n),
            _ => {}
        }
    }
    fn prefill_hidden(&self) -> (usize, &[f32]) {
        match self {
            SessionInner::Qwen35Cpu(s) => s.prefill_hidden(),
            SessionInner::Qwen35Vulkan(s) => s.prefill_hidden(),
            SessionInner::Qwen35Hexagon(s) => s.prefill_hidden(),
            SessionInner::Qwen35Hybrid(s) => s.prefill_hidden(),
            SessionInner::Qwen35HybridVk(s) => s.prefill_hidden(),
            _ => (0, &[]),
        }
    }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        match self {
            SessionInner::Gemma4Cpu(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen35Cpu(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen35Vulkan(s) => s.can_speculative_verify(batch_len),
            SessionInner::Gemma4Vulkan(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen35Hexagon(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen4MoeHexagon(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen4MoeVulkan(s) => s.can_speculative_verify(batch_len),
            SessionInner::Gemma4Hexagon(s) => s.can_speculative_verify(batch_len),
            SessionInner::Gemma4Hybrid(hs) => hs.decode().can_speculative_verify(batch_len),
            SessionInner::Gemma4HybridVk(hs) => hs.decode().can_speculative_verify(batch_len),
            SessionInner::Gemma4StagedHybrid(hs) => hs.decode().is_some_and(|d| d.can_speculative_verify(batch_len)),
            SessionInner::Qwen35Hybrid(hs) => hs.decode().can_speculative_verify(batch_len),
            SessionInner::Qwen35HybridVk(hs) => hs.decode().can_speculative_verify(batch_len),
            SessionInner::Qwen35StagedHybrid(hs) => hs.decode().is_some_and(|d| d.can_speculative_verify(batch_len)),
            SessionInner::Qwen4MoeHybrid(_) | SessionInner::Qwen4MoeCpu(_) => false,
        }
    }
    fn supports_aux_hidden(&self) -> bool {
        match self {
            SessionInner::Qwen35Cpu(s) => s.supports_aux_hidden(),
            SessionInner::Qwen35Vulkan(s) => s.supports_aux_hidden(),
            SessionInner::Qwen35Hexagon(s) => s.supports_aux_hidden(),
            SessionInner::Qwen35Hybrid(s) => s.supports_aux_hidden(),
            SessionInner::Qwen35HybridVk(s) => s.supports_aux_hidden(),
            _ => false,
        }
    }
    fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        match self {
            SessionInner::Qwen35Cpu(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen35Vulkan(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen35Hexagon(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen35Hybrid(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen35HybridVk(s) => s.set_aux_hidden_layers(layers),
            _ => {
                if layers.is_empty() {
                    Ok(())
                } else {
                    Err("aux hidden tap not supported on this backend".into())
                }
            }
        }
    }
    fn set_aux_host_readback(&mut self, enable: bool) {
        if let SessionInner::Qwen35Vulkan(s) = self {
            s.set_aux_host_readback(enable);
        }
    }
    fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        match self {
            SessionInner::Qwen35Cpu(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen35Vulkan(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen35Hexagon(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen35Hybrid(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen35HybridVk(s) => s.verify_aux_hidden(row),
            _ => &[],
        }
    }
    fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        match self {
            SessionInner::Qwen35Vulkan(s) => s.verify_aux_hidden_device(),
            SessionInner::Qwen35Hexagon(s) => s.verify_aux_hidden_device(),
            SessionInner::Qwen35Hybrid(s) => s.verify_aux_hidden_device(),
            SessionInner::Qwen35HybridVk(s) => s.verify_aux_hidden_device(),
            _ => None,
        }
    }
    fn reserve_va_for_drafter(&mut self, drafter_va_bytes: usize) -> Result<(), String> {
        match self {
            SessionInner::Qwen35Hexagon(s) => s.reserve_va_for_drafter(drafter_va_bytes),
            SessionInner::Qwen35Hybrid(s) => {
                s.decode_session_mut().reserve_va_for_drafter(drafter_va_bytes)
            }
            _ => Ok(()),
        }
    }
    fn restore_drafter_va(&mut self) {
        match self {
            SessionInner::Qwen35Hexagon(s) => s.restore_drafter_va(),
            SessionInner::Qwen35Hybrid(s) => s.decode_session_mut().restore_drafter_va(),
            _ => {}
        }
    }
    fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        match self {
            SessionInner::Qwen35Cpu(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen35Vulkan(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen35Hexagon(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen35Hybrid(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen35HybridVk(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            _ => {
                if aux_sink.is_some() {
                    Err("aux hidden prefill tap not supported on this backend".into())
                } else {
                    self.prefill_tokens(tokens)
                }
            }
        }
    }
    fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        match self {
            SessionInner::Qwen35Cpu(s) => s.prefill_spans_with_aux(spans, aux_sink),
            SessionInner::Qwen35Vulkan(s) => s.prefill_spans_with_aux(spans, aux_sink),
            SessionInner::Qwen35Hexagon(s) => s.prefill_spans_with_aux(spans, aux_sink),
            SessionInner::Qwen35Hybrid(s) => s.prefill_spans_with_aux(spans, aux_sink),
            SessionInner::Qwen35HybridVk(s) => s.prefill_spans_with_aux(spans, aux_sink),
            _ => {
                if aux_sink.is_some() {
                    Err("aux hidden prefill tap not supported on this backend".into())
                } else {
                    self.prefill_spans(spans)
                }
            }
        }
    }
    fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.read_mtp_kv(from, to, out),
            SessionInner::Gemma4Vulkan(s) => s.read_mtp_kv(from, to, out),
            SessionInner::Gemma4Hexagon(s) => s.read_mtp_kv(from, to, out),
            SessionInner::Gemma4Hybrid(s) => s.read_mtp_kv(from, to, out),
            SessionInner::Gemma4HybridVk(s) => s.read_mtp_kv(from, to, out),
            _ => Err("read_mtp_kv is only supported for Gemma 4 sessions".into()),
        }
    }
    fn gemma4_cfg(&self) -> Option<&Gemma4Config> {
        match self {
            SessionInner::Gemma4Cpu(s) => Some(&s.model.cfg),
            SessionInner::Gemma4Vulkan(s) => Some(&s.model.cfg),
            SessionInner::Gemma4Hexagon(s) => Some(&s.model.cfg),
            SessionInner::Gemma4Hybrid(s) => Some(&s.decode().model.cfg),
            SessionInner::Gemma4HybridVk(s) => Some(&s.decode().model.cfg),
            _ => None,
        }
    }
    fn qwen35_cfg(&self) -> Option<&Qwen35Config> {
        match self {
            SessionInner::Qwen35Cpu(s) => Some(&s.model.cfg),
            SessionInner::Qwen35Vulkan(s) => Some(&s.model.cfg),
            SessionInner::Qwen35Hexagon(s) => Some(&s.model.cfg),
            SessionInner::Qwen35Hybrid(s) => Some(&s.decode().model.cfg),
            SessionInner::Qwen35HybridVk(s) => Some(&s.decode().model.cfg),
            _ => None,
        }
    }
    fn vocab_size(&self) -> usize {
        if let Some(c) = self.gemma4_cfg() {
            c.vocab_size
        } else if let Some(c) = self.qwen35_cfg() {
            c.vocab_size
        } else {
            self.logits().len().max(1)
        }
    }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4Hybrid(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4HybridVk(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4StagedHybrid(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Cpu(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Hybrid(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35HybridVk(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35StagedHybrid(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeHexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeVulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeHybrid(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeCpu(_) => {}
        }
        for (i, &tok) in tokens.iter().enumerate() {
            self.forward_token(tok, i + 1 == tokens.len())?;
        }
        Ok(())
    }
    fn supports_prefill_spans(&self) -> bool {
        matches!(
            self,
            SessionInner::Gemma4Cpu(_)
                | SessionInner::Gemma4Hexagon(_)
                | SessionInner::Gemma4Vulkan(_)
                | SessionInner::Gemma4Hybrid(_)
                | SessionInner::Gemma4HybridVk(_)
                | SessionInner::Qwen35Cpu(_)
                | SessionInner::Qwen35Hexagon(_)
                | SessionInner::Qwen35Vulkan(_)
                | SessionInner::Qwen35Hybrid(_)
                | SessionInner::Qwen35HybridVk(_)
        )
    }
    fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.prefill_spans(spans),
            SessionInner::Gemma4Hexagon(s) => s.prefill_spans(spans),
            SessionInner::Gemma4Vulkan(s) => s.prefill_spans(spans),
            SessionInner::Gemma4Hybrid(s) => s.prefill_spans(spans),
            SessionInner::Gemma4HybridVk(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Cpu(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Hexagon(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Vulkan(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Hybrid(s) => s.prefill_spans(spans),
            SessionInner::Qwen35HybridVk(s) => s.prefill_spans(spans),
            SessionInner::Gemma4StagedHybrid(_)
            | SessionInner::Qwen35StagedHybrid(_)
            | SessionInner::Qwen4MoeCpu(_)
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
            SessionInner::Gemma4HybridVk(s) => s.logits(),
            SessionInner::Gemma4StagedHybrid(s) => s.logits(),
            SessionInner::Qwen35Cpu(s) => &s.logits,
            SessionInner::Qwen35Hexagon(s) => &s.logits,
            SessionInner::Qwen35Vulkan(s) => &s.logits,
            SessionInner::Qwen35Hybrid(s) => s.logits(),
            SessionInner::Qwen35HybridVk(s) => s.logits(),
            SessionInner::Qwen35StagedHybrid(s) => s.logits(),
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
            SessionInner::Gemma4HybridVk(s) => &s.decode().model.cfg.eos_token_ids,
            SessionInner::Gemma4StagedHybrid(s) => s.eos_token_ids(),
            SessionInner::Qwen35Cpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Hexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Vulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Hybrid(s) => &s.decode().model.cfg.eos_token_ids,
            SessionInner::Qwen35HybridVk(s) => &s.decode().model.cfg.eos_token_ids,
            SessionInner::Qwen35StagedHybrid(s) => s.eos_token_ids(),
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
            SessionInner::Gemma4HybridVk(s) => &s.decode().model.tokenizer,
            SessionInner::Gemma4StagedHybrid(s) => s.tokenizer(),
            SessionInner::Qwen35Cpu(s) => &s.model.tokenizer,
            SessionInner::Qwen35Hexagon(s) => &s.model.tokenizer,
            SessionInner::Qwen35Vulkan(s) => &s.model.tokenizer,
            SessionInner::Qwen35Hybrid(s) => &s.decode().model.tokenizer,
            SessionInner::Qwen35HybridVk(s) => &s.decode().model.tokenizer,
            SessionInner::Qwen35StagedHybrid(s) => s.tokenizer(),
            SessionInner::Qwen4MoeCpu(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeHexagon(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeVulkan(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeHybrid(s) => s.tokenizer(),
        }
    }
    fn hybrid_stats(&self) -> Option<HybridHandoffStats> {
        match self {
            SessionInner::Gemma4Hybrid(s) => Some(s.handoff_stats().clone()),
            SessionInner::Gemma4HybridVk(s) => Some(s.handoff_stats().clone()),
            SessionInner::Gemma4StagedHybrid(s) => Some(s.handoff_stats()),
            SessionInner::Qwen35Hybrid(s) => Some(s.handoff_stats().clone()),
            SessionInner::Qwen35HybridVk(s) => Some(s.handoff_stats().clone()),
            SessionInner::Qwen35StagedHybrid(s) => Some(s.handoff_stats()),
            SessionInner::Qwen4MoeHybrid(s) => Some(s.handoff_stats()),
            _ => None,
        }
    }
    fn staged_hybrid_stats(&self) -> Option<StagedHybridStats> {
        match self {
            SessionInner::Gemma4StagedHybrid(s) => Some(s.staged_stats().clone()),
            SessionInner::Qwen35StagedHybrid(s) => Some(s.staged_stats().clone()),
            SessionInner::Qwen4MoeHybrid(s) => Some(s.staged_stats().clone()),
            _ => None,
        }
    }
    fn vtcm_bytes(&self) -> Option<u64> {
        match self {
            SessionInner::Gemma4StagedHybrid(s) => Some(s.vtcm_bytes()),
            SessionInner::Qwen35StagedHybrid(s) => Some(s.vtcm_bytes()),
            SessionInner::Qwen4MoeHybrid(s) => Some(s.vtcm_bytes()),
            _ => None,
        }
    }
}

#[inline]
fn speculative_room_step_down(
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

/// Parse `AEGON_SPEC_MAX_K` (`1..=7`, default `3`), used only for dense Gemma 4 / Qwen3.5 Vulkan sessions.
fn parse_spec_max_k_str(val: Option<&str>) -> usize {
    val.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|k| k.clamp(1, aegon_core::spec_policy::MAX_DRAFT_K))
        .unwrap_or(aegon_core::spec_policy::DEFAULT_MAX_DRAFT_K)
}

fn session_spec_max_k(inner: &SessionInner) -> usize {
    match inner {
        SessionInner::Gemma4Vulkan(_) | SessionInner::Qwen35Vulkan(_) => {
            let env_v = std::env::var("AEGON_SPEC_MAX_K").ok();
            parse_spec_max_k_str(env_v.as_deref())
        }
        _ => aegon_core::spec_policy::DEFAULT_MAX_DRAFT_K,
    }
}

pub struct AegonSession {
    inner: SessionInner,
    model_path: PathBuf,
    num_threads: usize,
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
    last_hidden: Vec<f32>,
    // Lossless speculative decoding state (N-gram + optional native MTP drafter)
    speculative_enabled: bool,
    spec_max_k: usize,
    drafter: NgramDrafter,
    mtp_drafter: Option<MtpSessionDrafter>,
    dspark_tap_layers: Vec<usize>,
    dspark_paused_for_session: bool,
    dspark_cpu_aux_start: usize,
    dspark_cpu_aux_buf: Vec<f32>,
    mtp_kv_slots: MtpKvSlots,
    mtp_commit_tokens: Vec<u32>,
    mtp_commit_hiddens: Vec<f32>,
    qwen_pending_tokens: Vec<u32>,
    qwen_pending_hiddens: Vec<f32>,
    spec_policy: AdaptiveSpecPolicy,
    spec_stats: AegonSpecStats,
    pending_tokens: VecDeque<u32>,
    draft_buf: Vec<u32>,
    draft_conf_buf: Vec<f32>,
    verify_batch_buf: Vec<u32>,
    verify_logits_buf: Vec<Vec<f32>>,
    verify_ids_buf: Vec<u32>,
    test_hooks: Option<SpecTestHooks>,
    test_step_idx: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_last_error() -> *const c_char {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        LAST_ERR.with(|c| c.borrow().as_ptr())
    }))
    .unwrap_or(c"".as_ptr())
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
fn resolve_engine_max_ctx_with_env(opt_max_ctx: u32, env_max_ctx: Option<&str>) -> (usize, usize) {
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
fn choose_hexagon_max_ctx(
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
fn hexagon_model_limit_and_moe(weights: &WeightSource) -> Result<(usize, bool), String> {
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

fn resolve_hexagon_ctx_for_engine(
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

/// Best-effort metadata-only lookup of a model's declared maximum context length.
fn declared_model_max_context(weights: &WeightSource, path: &Path) -> Option<usize> {
    fn from_config_bytes(bytes: &[u8]) -> Option<usize> {
        let root = aegon_core::json::parse_json(bytes).ok()?;
        let tc = root.get("text_config").unwrap_or(&root);
        for key in ["max_position_embeddings", "max_seq_len", "context_length"] {
            if let Some(n) = tc.get(key).and_then(|v| v.as_usize()) {
                if n > 0 {
                    return Some(n);
                }
            }
        }
        if root.get("text_config").is_some() {
            for key in ["max_position_embeddings", "max_seq_len", "context_length"] {
                if let Some(n) = root.get(key).and_then(|v| v.as_usize()) {
                    if n > 0 {
                        return Some(n);
                    }
                }
            }
        }
        None
    }

    match weights {
        WeightSource::Aegon(f) => from_config_bytes(f.config_bytes()),
        WeightSource::Gguf(g) => {
            for (k, v) in &g.metadata {
                if k.ends_with(".context_length") {
                    if let Some(n) = v.as_usize() {
                        if n > 0 {
                            return Some(n);
                        }
                    }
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

fn resolve_engine_speculative(mode: AegonSpeculativeMode) -> bool {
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

/// `true` for the Android x86_64 (emulator) build, which runs on the CPU backend only.
const CPU_ONLY_BUILD: bool = cfg!(all(target_os = "android", target_arch = "x86_64"));

/// Backend an engine actually uses in this build. A CPU-only build resolves `Auto` to `Cpu` up
/// front (never probing FastRPC or an emulator's Vulkan driver) and rejects accelerator requests.
fn resolve_build_backend(backend: AegonBackend, cpu_only: bool) -> Result<AegonBackend, String> {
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
        AegonBackend::Hexagon | AegonBackend::Hybrid => match hexagon_model_limit_and_moe(&weights) {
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
        },
        AegonBackend::Vulkan | AegonBackend::Cpu | AegonBackend::Auto => {
            let declared = declared_model_max_context(&weights, path).unwrap_or(0);
            unsafe { *out_max_context = declared.min(u32::MAX as usize) as u32 };
            AegonStatus::Ok
        }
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

fn default_mtp_threads(num_threads: usize) -> usize {
    if num_threads > 0 {
        return num_threads;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(target_arch = "aarch64")]
    {
        // More threads than fast cores only adds wake-ups between the DSP or GPU steps.
        avail.clamp(1, 3)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        avail.clamp(1, 8)
    }
}

/// Runs one throwaway draft so the first real one does not pay for paging weights in.
/// The result is discarded, and a failure here would surface again in the first real draft.
fn warm_up_drafter(drafter: &mut impl MtpDrafter, hidden_size: usize) {
    let (mut toks, mut conf) = (Vec::new(), Vec::new());
    let _ = drafter.draft(0, &vec![0.0f32; hidden_size], 1, &mut toks, &mut conf);
    drafter.reset();
}

/// Detach any attached MTP/DSpark drafter and restore target session defaults.
fn detach_draft_model(s: &mut AegonSession) {
    s.mtp_drafter = None;
    s.dspark_tap_layers.clear();
    s.dspark_paused_for_session = false;
    s.dspark_cpu_aux_start = 0;
    s.dspark_cpu_aux_buf.clear();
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
}

/// Reconfigure session state for a PerToken MTP drafter (Gemma 4 or Qwen3.5),
/// clearing any residual DSpark taps/pause state and restoring target drafter VA.
fn configure_per_token_mtp(s: &mut AegonSession) {
    s.dspark_tap_layers.clear();
    s.dspark_paused_for_session = false;
    s.dspark_cpu_aux_start = 0;
    s.dspark_cpu_aux_buf.clear();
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_set_draft_model(
    session: *mut AegonSession,
    draft_model_dir: *const c_char,
) -> AegonStatus {
    ffi_status_guard("aegon_session_set_draft_model", AegonStatus::ErrFormat, || {
        unsafe { aegon_session_set_draft_model_inner(session, draft_model_dir) }
    })
}

unsafe fn aegon_session_set_draft_model_inner(
    session: *mut AegonSession,
    draft_model_dir: *const c_char,
) -> AegonStatus {
    if session.is_null() {
        set_last_error("null session argument to aegon_session_set_draft_model");
        return AegonStatus::ErrInvalidArg;
    }
    let s = unsafe { &mut *session };
    if draft_model_dir.is_null() {
        detach_draft_model(s);
        return AegonStatus::Ok;
    }
    let dir_cstr = unsafe { CStr::from_ptr(draft_model_dir) };
    let dir_str = dir_cstr.to_string_lossy();
    if dir_str.is_empty() {
        detach_draft_model(s);
        return AegonStatus::Ok;
    }
    if s.inner.pos() > 0 {
        set_last_error(
            "aegon_session_set_draft_model must be called before prefill or after aegon_session_reset",
        );
        return AegonStatus::ErrInvalidArg;
    }
    let dir = Path::new(dir_str.as_ref());
    if !dir.is_dir() {
        set_last_error(format!(
            "draft model directory does not exist: '{}'",
            dir.display()
        ));
        return AegonStatus::ErrIo;
    }

    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        set_last_error(format!(
            "draft model directory '{}' is missing config.json",
            dir.display()
        ));
        return AegonStatus::ErrIo;
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), (AegonStatus, String)> {
        let mtp_threads = default_mtp_threads(s.num_threads);
        // The drafter's worker threads inherit this for their lifetime.
        let _fast = FastCoreGuard::new();
        let max_ctx = s.inner.max_ctx();

        if let Some(target_cfg) = s.inner.gemma4_cfg().cloned() {
            let st_path = dir.join("model.safetensors");
            let dcfg = Gemma4MtpConfig::from_file(&cfg_path).map_err(|e| {
                (
                    AegonStatus::ErrFormat,
                    format!(
                        "draft model '{}' is not a valid Gemma 4 Assistant drafter: {e}",
                        dir.display()
                    ),
                )
            })?;
            FastGemma4MtpDrafter::validate_against_target(&dcfg, &target_cfg)
                .map_err(|e| (AegonStatus::ErrFormat, e))?;
            if !st_path.is_file() {
                return Err((
                    AegonStatus::ErrIo,
                    format!(
                        "Gemma 4 draft model '{}' is missing model.safetensors",
                        dir.display()
                    ),
                ));
            }
            if !s.speculative_enabled {
                detach_draft_model(s);
                return Ok(());
            }
            let dev_pref = mtp_device_pref();
            if let SessionInner::Gemma4Vulkan(vk_sess) = &s.inner {
                if mtp_prefer_gpu() {
                    let vk_model = Arc::clone(&vk_sess.model);
                    detach_draft_model(s);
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
            }
            let hex_target = match &s.inner {
                SessionInner::Gemma4Hexagon(hex_sess) => {
                    Some((Arc::clone(&hex_sess.model), hex_sess.kv_dsp_va()))
                }
                SessionInner::Gemma4Hybrid(hyb_sess) => {
                    let dec = hyb_sess.decode_session();
                    Some((Arc::clone(&dec.model), dec.kv_dsp_va()))
                }
                _ => None,
            };
            if let Some((hex_model, kv_va)) = hex_target {
                if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Npu) {
                    // Free any previously attached drafter before mapping new DSP buffers.
                    detach_draft_model(s);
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
            let ws = WeightSource::open(&s.model_path).map_err(|e| (AegonStatus::ErrIo, e))?;
            let mut drafter = FastGemma4MtpDrafter::load_for_target(
                dir,
                &target_cfg,
                ws,
                FastGemma4MtpDrafter::RECOMMENDED_QUANT,
                max_ctx,
                mtp_threads,
            )
            .map_err(|e| (AegonStatus::ErrFormat, e))?;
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
                        AegonStatus::ErrFormat,
                        format!(
                            "draft model '{}' is not a valid DSpark drafter: {e}",
                            dir.display()
                        ),
                    )
                })?;
                dcfg.validate_against_target(&target_cfg)
                    .map_err(|e| (AegonStatus::ErrFormat, e))?;
                if !st_path.is_file() {
                    return Err((
                        AegonStatus::ErrIo,
                        format!(
                            "DSpark draft model '{}' is missing model.safetensors",
                            dir.display()
                        ),
                    ));
                }
                if !s.speculative_enabled {
                    detach_draft_model(s);
                    return Ok(());
                }
                if !s.inner.supports_aux_hidden() {
                    return Err((
                        AegonStatus::ErrBackend,
                        "DSpark draft model requires a target backend with aux-hidden tap support"
                            .to_string(),
                    ));
                }

                // Allow k up to 7 (bounded by block_size and backend verify batch capacity).
                let max_wanted = match std::env::var("AEGON_SPEC_MAX_K").ok() {
                    Some(v) => parse_spec_max_k_str(Some(&v)),
                    None => dcfg.block_size.min(MAX_DRAFT_K),
                }
                .min(dcfg.block_size)
                .min(MAX_DRAFT_K);

                // Prefer GPU DSpark drafter on Qwen35Vulkan unless AEGON_MTP_DEVICE=cpu.
                let dev_pref = mtp_device_pref();
                if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Gpu) {
                    if let SessionInner::Qwen35Vulkan(vk_sess) = &s.inner {
                        let vk_model = Arc::clone(&vk_sess.model);
                        detach_draft_model(s);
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
                                    .map_err(|e| (AegonStatus::ErrBackend, e))?;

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
                                        AegonStatus::ErrBackend,
                                        format!("GPU DSpark draft load failed: {e}"),
                                    ));
                                }
                                eprintln!(
                                    "aegon: GPU DSpark draft load failed ({e}), falling back to CPU"
                                );
                            }
                        }
                    }
                }

                // Prefer NPU DSpark drafter on Qwen35Hexagon / Qwen35Hybrid unless AEGON_MTP_DEVICE=cpu|gpu.
                if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Npu) {
                    let hex_info = match &s.inner {
                        SessionInner::Qwen35Hexagon(hex_sess) => {
                            Some((Arc::clone(&hex_sess.model), true))
                        }
                        SessionInner::Qwen35Hybrid(hyb_sess) => {
                            Some((Arc::clone(&hyb_sess.decode_session().model), false))
                        }
                        _ => None,
                    };
                    if let Some((hex_model, is_pure_hexagon)) = hex_info {
                        // Free any previously attached drafter and restore VA before reserving DSP VA.
                        detach_draft_model(s);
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
                                // Pure Hexagon prefill passes a DSP VA directly; Hybrid prefills on
                                // Vulkan (a different device), so request host f32 prefill chunks there.
                                npu_d.set_prefers_device_prefill(is_pure_hexagon);
                                let (mut warm_t, mut warm_c) = (Vec::new(), Vec::new());
                                let _ = npu_d.draft(0, 1, &mut warm_t, &mut warm_c);
                                npu_d.reset();

                                s.inner.set_prefill_hidden_window(0);
                                s.inner.set_aux_host_readback(!is_pure_hexagon);
                                if let Err(e) = s.inner.set_aux_hidden_layers(&dcfg.target_layer_ids)
                                {
                                    drop(npu_d);
                                    s.inner.restore_drafter_va();
                                    return Err((AegonStatus::ErrBackend, e));
                                }

                                // Re-clamp eff_max_k against the post-release expert cache batch cap.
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
                                        AegonStatus::ErrBackend,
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

                // Load CPU DSpark drafter before mutating session state so load failures leave
                // any still-attached drafter intact (and restore VA if switching off an NPU drafter).
                let ws = WeightSource::open(&s.model_path).map_err(|e| (AegonStatus::ErrIo, e))?;
                let target_head = DSparkTargetHead::from_weight_source(ws);
                let fmt = DSparkQuantFormat::from_env_or(DSparkCpuDrafter::RECOMMENDED_QUANT);
                let mut drafter = DSparkCpuDrafter::load(dir, target_head, fmt, max_ctx, mtp_threads)
                    .map_err(|e| (AegonStatus::ErrFormat, e))?;

                // Warm up one throwaway pass so weight paging happens up front, then reset.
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
                    .map_err(|e| (AegonStatus::ErrBackend, e))?;

                s.spec_max_k = eff_max_k;
                s.drafter = NgramDrafter::new(eff_max_k);
                s.spec_policy
                    .reconfigure(eff_max_k, DraftCostModel::FixedPass);
                s.dspark_tap_layers = dcfg.target_layer_ids.clone();
                s.dspark_paused_for_session = false;
                s.mtp_drafter = Some(MtpSessionDrafter::DSpark(Box::new(drafter)));
                return Ok(());
            }

            let st_path = dir.join("mtp.safetensors");
            let dcfg = Qwen35MtpConfig::from_file(&cfg_path).map_err(|e| {
                (
                    AegonStatus::ErrFormat,
                    format!(
                        "draft model '{}' is not a valid Qwen3.5 MTP drafter: {e}",
                        dir.display()
                    ),
                )
            })?;
            FastQwen35MtpDrafter::validate_against_target(&dcfg, &target_cfg)
                .map_err(|e| (AegonStatus::ErrFormat, e))?;
            if !st_path.is_file() {
                return Err((
                    AegonStatus::ErrIo,
                    format!(
                        "Qwen3.5 draft model '{}' is missing mtp.safetensors",
                        dir.display()
                    ),
                ));
            }
            if !s.speculative_enabled {
                detach_draft_model(s);
                return Ok(());
            }
            let dev_pref = mtp_device_pref();
            if let SessionInner::Qwen35Vulkan(vk_sess) = &s.inner {
                if matches!(dev_pref, MtpDevicePref::Auto | MtpDevicePref::Gpu) {
                    let vk_model = Arc::clone(&vk_sess.model);
                    let hidden_size = vk_model.cfg.hidden_size;
                    detach_draft_model(s);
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
            }
            let hex_model = match &s.inner {
                SessionInner::Qwen35Hexagon(hex_sess) => Some(Arc::clone(&hex_sess.model)),
                SessionInner::Qwen35Hybrid(hyb_sess) => {
                    Some(Arc::clone(&hyb_sess.decode_session().model))
                }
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
                            // Free any previously attached drafter and restore target VA before mapping new DSP buffers.
                            detach_draft_model(s);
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
            let ws = WeightSource::open(&s.model_path).map_err(|e| (AegonStatus::ErrIo, e))?;
            let mut drafter = FastQwen35MtpDrafter::load_for_target(
                dir,
                &target_cfg,
                ws,
                FastQwen35MtpDrafter::RECOMMENDED_QUANT,
                FastQwen35MtpDrafter::RECOMMENDED_SHORTLIST_N,
                max_ctx,
                mtp_threads,
            )
            .map_err(|e| (AegonStatus::ErrFormat, e))?;
            let h = drafter.cfg.hidden_size;
            warm_up_drafter(&mut drafter, h);
            s.mtp_drafter = None;
            configure_per_token_mtp(s);
            s.mtp_drafter = Some(MtpSessionDrafter::Qwen35(Box::new(drafter)));
            s.inner
                .set_prefill_hidden_window(FastQwen35MtpDrafter::RECOMMENDED_PROMPT_WINDOW + 1);
            return Ok(());
        }

        Err((
            AegonStatus::ErrFormat,
            "MTP draft models are not supported for this target architecture".to_string(),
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
            AegonStatus::ErrFormat
        }
    }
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

#[inline]
fn backend_err_status(e: &str) -> AegonStatus {
    if e.contains("context full") || e.contains("context length exceeded") {
        AegonStatus::ErrContextFull
    } else {
        AegonStatus::ErrBackend
    }
}

fn flush_qwen_pending(s: &mut AegonSession) -> Result<f64, String> {
    if s.qwen_pending_tokens.is_empty() {
        return Ok(0.0);
    }
    let t0 = Instant::now();
    let res = match s.mtp_drafter.as_mut() {
        Some(MtpSessionDrafter::Qwen35(drafter)) => {
            let _fast = FastCoreGuard::new();
            drafter.commit(&s.qwen_pending_tokens, &s.qwen_pending_hiddens)
        }
        Some(MtpSessionDrafter::Qwen35Gpu(drafter)) => {
            // Queued inside the GPU drafter and batched into the next draft() submit.
            drafter.commit(&s.qwen_pending_tokens, &s.qwen_pending_hiddens)
        }
        Some(MtpSessionDrafter::Qwen35Npu(drafter)) => {
            // Queued inside the NPU drafter and batched into the next Method 31 draft() call.
            drafter.commit(&s.qwen_pending_tokens, &s.qwen_pending_hiddens)
        }
        _ => {
            s.qwen_pending_tokens.clear();
            s.qwen_pending_hiddens.clear();
            return Ok(0.0);
        }
    };
    s.qwen_pending_tokens.clear();
    s.qwen_pending_hiddens.clear();
    res?;
    Ok(t0.elapsed().as_secs_f64() * 1e3)
}

fn flush_dspark_cpu_aux(s: &mut AegonSession) -> Result<(usize, f64), String> {
    if s.dspark_cpu_aux_buf.is_empty() {
        return Ok((0, 0.0));
    }
    let Some(MtpSessionDrafter::DSpark(d)) = s.mtp_drafter.as_mut() else {
        s.dspark_cpu_aux_buf.clear();
        s.dspark_cpu_aux_start = 0;
        return Ok((0, 0.0));
    };
    let aux_dim = d.cfg.aux_dim();
    let count = if aux_dim > 0 {
        s.dspark_cpu_aux_buf.len() / aux_dim
    } else {
        0
    };
    let start_pos = s.dspark_cpu_aux_start;
    let t0 = Instant::now();
    let res = if count > 0 {
        d.ingest_aux_context(start_pos, count, &s.dspark_cpu_aux_buf)
    } else {
        Ok(())
    };
    s.dspark_cpu_aux_buf.clear();
    s.dspark_cpu_aux_start = 0;
    res?;
    Ok((count, t0.elapsed().as_secs_f64() * 1e3))
}

/// Prefill `spans`, update the statistics and sample the first new token.
fn run_prefill(s: &mut AegonSession, spans: &[PrefillSpan<'_>]) -> AegonStatus {
    let count = spans_len(spans);
    let prev_pos = s.inner.pos();
    if prev_pos > 0 && count > 0 {
        s.spec_policy.on_new_turn();
    }
    let prev_last_hidden = if s.mtp_drafter.is_some() && prev_pos > 0 && !s.last_hidden.is_empty() {
        Some(s.last_hidden.clone())
    } else {
        None
    };

    let t0 = Instant::now();
    let dspark_active = !s.dspark_paused_for_session;
    if dspark_active && !s.dspark_cpu_aux_buf.is_empty() {
        if let Err(e) = flush_dspark_cpu_aux(s) {
            set_last_error(format!("DSpark CPU prefill pending flush failed: {e}"));
            return AegonStatus::ErrBackend;
        }
    }
    let result = match s.mtp_drafter.as_mut() {
        Some(MtpSessionDrafter::DSpark(d)) if dspark_active => {
            let r = match spans {
                [] => Ok(()),
                [PrefillSpan::Tokens(tokens)] => {
                    s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                }
                _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
            };
            if r.is_err() {
                d.rollback(prev_pos);
            }
            r
        }
        Some(MtpSessionDrafter::DSparkGpu(d)) if dspark_active => {
            if let Err(e) = d.flush_pending_aux() {
                set_last_error(format!("DSpark GPU prefill pending flush failed: {e}"));
                return AegonStatus::ErrBackend;
            }
            let r = match spans {
                [] => Ok(()),
                [PrefillSpan::Tokens(tokens)] => {
                    s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                }
                _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
            };
            if r.is_err() {
                d.rollback(prev_pos);
            }
            r
        }
        Some(MtpSessionDrafter::DSparkNpu(d)) if dspark_active => {
            let r = match spans {
                [] => Ok(()),
                [PrefillSpan::Tokens(tokens)] => {
                    s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                }
                _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
            };
            if r.is_err() {
                d.rollback(prev_pos);
            }
            r
        }
        _ => match spans {
            [] => Ok(()),
            [PrefillSpan::Tokens(tokens)] => s.inner.prefill_tokens(tokens),
            _ => s.inner.prefill_spans(spans),
        },
    };
    if let Err(e) = result {
        let status = backend_err_status(&e);
        set_last_error(e);
        return status;
    }
    s.pending_tokens.clear();
    if count > 0 {
        for span in spans {
            if let PrefillSpan::Tokens(tokens) = span {
                s.drafter.extend_tokens(tokens);
            }
        }
        let next = s.sampler.sample(s.inner.logits());
        s.last_token = Some(next);
        s.drafter.push_token(next);

        let skip_dspark_sync = s.dspark_paused_for_session
            && s.mtp_drafter.as_ref().is_some_and(|d| d.is_dspark());
        if s.mtp_drafter.is_some() && !skip_dspark_sync {
            let new_pos = s.inner.pos();
            if !s.mtp_drafter.as_ref().unwrap().is_dspark() {
                let vh0 = s.inner.verify_hidden(0);
                s.last_hidden.clear();
                s.last_hidden.extend_from_slice(vh0);
            }

            if prev_pos > 0 && !s.qwen_pending_tokens.is_empty() {
                if let Err(e) = flush_qwen_pending(s) {
                    set_last_error(format!("MTP prefill pending flush failed: {e}"));
                    return AegonStatus::ErrBackend;
                }
            } else if prev_pos == 0 {
                s.qwen_pending_tokens.clear();
                s.qwen_pending_hiddens.clear();
            }

            let sync_res: Result<(), String> = match s.mtp_drafter.as_mut().unwrap() {
                MtpSessionDrafter::Gemma4(drafter) => {
                    let sw = s
                        .inner
                        .gemma4_cfg()
                        .map(|c| c.sliding_window)
                        .unwrap_or(512);
                    let sync_from = prev_pos.max(new_pos.saturating_sub(sw));
                    if sync_from < new_pos {
                        s.inner
                            .read_mtp_kv(sync_from, new_pos, &mut s.mtp_kv_slots)
                            .and_then(|()| {
                                drafter.push_kv_range(
                                    sync_from,
                                    new_pos,
                                    &s.mtp_kv_slots.sliding_k,
                                    &s.mtp_kv_slots.sliding_v,
                                    &s.mtp_kv_slots.full_k,
                                    &s.mtp_kv_slots.full_v,
                                )
                            })
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::Gemma4Gpu(drafter) => {
                    // GPU drafter reads target session's kv_buf directly; no readback or mirror sync.
                    drafter.set_kv_len(new_pos);
                    Ok(())
                }
                MtpSessionDrafter::Gemma4Npu(drafter) => {
                    // NPU drafter reads target session's kv_dsp_va directly; no readback or mirror sync.
                    drafter.set_kv_len(new_pos);
                    Ok(())
                }
                MtpSessionDrafter::DSpark(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DSpark prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::DSparkGpu(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DSpark GPU prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::DSparkNpu(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DSpark NPU prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::Qwen35(_)
                | MtpSessionDrafter::Qwen35Gpu(_)
                | MtpSessionDrafter::Qwen35Npu(_) => {
                    let hs = match s.mtp_drafter.as_ref().unwrap() {
                        MtpSessionDrafter::Qwen35(d) => d.cfg.hidden_size,
                        MtpSessionDrafter::Qwen35Gpu(d) => d.cfg.hidden_size,
                        MtpSessionDrafter::Qwen35Npu(d) => d.cfg.hidden_size,
                        _ => unreachable!(),
                    };
                    let (first_pos, prefill_h) = s.inner.prefill_hidden();
                    let captured = if hs > 0 { prefill_h.len() / hs } else { 0 };
                    let has_image = spans.iter().any(|sp| matches!(sp, PrefillSpan::Image(_)));
                    let toks_u32: Vec<u32> = spans
                        .iter()
                        .filter_map(|sp| match sp {
                            PrefillSpan::Tokens(tokens) => Some(*tokens),
                            PrefillSpan::Image(_) => None,
                        })
                        .flatten()
                        .copied()
                        .collect();
                    let do_prefill_window = |d: &mut MtpSessionDrafter,
                                             all_toks: &[u32],
                                             fp: usize,
                                             win_t: &[u32],
                                             win_h: &[f32],
                                             reset_hist: bool|
                     -> Result<(), String> {
                        match d {
                            MtpSessionDrafter::Qwen35(cpu_d) => {
                                cpu_d.prefill_prompt_window(all_toks, fp, win_t, win_h, reset_hist)
                            }
                            MtpSessionDrafter::Qwen35Gpu(gpu_d) => {
                                gpu_d.prefill_prompt_window(all_toks, fp, win_t, win_h, reset_hist)
                            }
                            MtpSessionDrafter::Qwen35Npu(npu_d) => {
                                npu_d.prefill_prompt_window(all_toks, fp, win_t, win_h, reset_hist)
                            }
                            _ => unreachable!(),
                        }
                    };
                    let drafter = s.mtp_drafter.as_mut().unwrap();
                    if has_image {
                        // The drafter only takes token ids, so anchor it on the text after the
                        // last image. It attends by relative position, which is contiguous there.
                        let tail: &[u32] = match spans.last() {
                            Some(PrefillSpan::Tokens(tokens)) => tokens,
                            _ => &[],
                        };
                        let captured = if first_pos + captured == new_pos { captured } else { 0 };
                        let n = captured.min(tail.len());
                        do_prefill_window(
                            drafter,
                            &toks_u32,
                            new_pos - n,
                            &tail[tail.len() - n..],
                            &prefill_h[(captured - n) * hs..captured * hs],
                            prev_pos == 0,
                        )
                    } else if prev_pos == 0 {
                        let offset = first_pos.min(count);
                        let win_toks = &toks_u32[offset..count];
                        let win_h = if captured == win_toks.len() {
                            prefill_h
                        } else {
                            &[]
                        };
                        if win_h.len() == win_toks.len() * hs {
                            do_prefill_window(drafter, &toks_u32, first_pos, win_toks, win_h, true)
                        } else {
                            // Fallback: no window captured, advance rope_offset cleanly.
                            do_prefill_window(drafter, &toks_u32, new_pos, &[], &[], true)
                        }
                    } else if captured == count
                        && first_pos == prev_pos
                        && prev_last_hidden.as_ref().map_or(false, |h| h.len() == hs)
                    {
                        // Multi-turn contiguous prefill: commit exact (h_{p-1}, tok_p) pairs
                        // so drafter KV matches a fresh drafter fed the concatenated history.
                        let prev_h = prev_last_hidden.as_deref().unwrap();
                        s.mtp_commit_tokens.clear();
                        s.mtp_commit_hiddens.clear();
                        s.mtp_commit_tokens.push(toks_u32[0]);
                        s.mtp_commit_hiddens.extend_from_slice(prev_h);
                        if count > 1 {
                            s.mtp_commit_tokens.extend_from_slice(&toks_u32[1..count]);
                            s.mtp_commit_hiddens
                                .extend_from_slice(&prefill_h[..(count - 1) * hs]);
                        }
                        match drafter {
                            MtpSessionDrafter::Qwen35(cpu_d) => {
                                cpu_d.commit(&s.mtp_commit_tokens, &s.mtp_commit_hiddens)
                            }
                            MtpSessionDrafter::Qwen35Gpu(gpu_d) => {
                                gpu_d.commit(&s.mtp_commit_tokens, &s.mtp_commit_hiddens)
                            }
                            MtpSessionDrafter::Qwen35Npu(npu_d) => {
                                npu_d.commit(&s.mtp_commit_tokens, &s.mtp_commit_hiddens)
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        // Long follow-up turn exceeding the capture window: re-anchor on suffix.
                        let offset = first_pos.saturating_sub(prev_pos).min(count);
                        let win_toks = &toks_u32[offset..count];
                        if captured == win_toks.len() {
                            do_prefill_window(
                                drafter, &toks_u32, first_pos, win_toks, prefill_h, false,
                            )
                        } else {
                            do_prefill_window(drafter, &toks_u32, new_pos, &[], &[], false)
                        }
                    }
                }
            };
            if let Err(e) = sync_res {
                set_last_error(format!("MTP prefill sync failed: {e}"));
                return AegonStatus::ErrBackend;
            }
        }
    }
    s.prefill_tokens += count as u32;
    s.prefill_ms += t0.elapsed().as_secs_f64() * 1e3;
    AegonStatus::Ok
}

enum DraftSource {
    None,
    Ngram,
    Mtp {
        drafted_k: usize,
        draft_ms: f64,
    },
}

fn decode_step_inner(
    s: &mut AegonSession,
    out_next_token: &mut i32,
    max_emit_budget: usize,
) -> AegonStatus {
    // Fast path: emit an already verified speculative token from the queue.
    if let Some(tok) = s.pending_tokens.pop_front() {
        s.decode_tokens += 1;
        *out_next_token = tok as i32;
        return AegonStatus::Ok;
    }

    // Drafting, sampling and waking up for DSP/GPU results are all slower on the little cores.
    let _fast = FastCoreGuard::new();

    let tok = match s.last_token {
        Some(t) => t,
        None => {
            set_last_error("aegon_decode_step called before prefill");
            return AegonStatus::ErrInvalidArg;
        }
    };

    let room = if s.speculative_enabled && max_emit_budget > 1 {
        s.inner
            .speculative_room(s.spec_max_k)
            .min(max_emit_budget.saturating_sub(1))
    } else {
        0
    };

    s.draft_buf.clear();
    s.draft_conf_buf.clear();
    let mut source = DraftSource::None;
    let mut qwen_step0_committed = false;
    let mut post_draft_plain: Option<(usize, f64)> = None;

    if room >= 1 {
        let disable_ngram = s
            .test_hooks
            .as_ref()
            .map(|h| h.disable_ngram)
            .unwrap_or(false);

        // 1. N-gram match first when free and competitive against plain + active MTP/DSpark.
        if !disable_ngram {
            s.drafter.draft_adaptive(&mut s.draft_buf);
            if !s.draft_buf.is_empty() {
                let ng_k = if s.mtp_drafter.is_some() {
                    s.spec_policy.select_ngram_k(s.draft_buf.len().min(room), true)
                } else {
                    s.draft_buf.len().min(room)
                };
                s.draft_buf.truncate(ng_k);
                if !s.draft_buf.is_empty() {
                    source = DraftSource::Ngram;
                }
            }
        }

        // 2. Otherwise MTP drafter (if attached and not paused) using AdaptiveSpecPolicy (or test forced K).
        let mtp_active = s.mtp_drafter.is_some()
            && (!s.dspark_paused_for_session
                || s.test_hooks
                    .as_ref()
                    .is_some_and(|h| !h.forced_k_pattern.is_empty()));
        if s.draft_buf.is_empty() && mtp_active {
            let forced_k = s.test_hooks.as_ref().and_then(|h| {
                if h.forced_k_pattern.is_empty() {
                    None
                } else {
                    Some(h.forced_k_pattern[s.test_step_idx % h.forced_k_pattern.len()].min(room))
                }
            });
            let (plan, is_forced) = match forced_k {
                Some(k) => (DraftPlan { k, is_probe: true }, true),
                None => (s.spec_policy.choose_draft_k(room), false),
            };
            // On Hexagon NPU DSpark (which lacks a DSP-side aux gather buffer), tear down aux
            // taps on pause to avoid per-step DSP ingest; Vulkan GPU and CPU DSpark keep aux
            // gathered cheaply so they can recover mid-turn and on follow-up turns.
            if !is_forced
                && s.spec_policy.is_paused()
                && !s.dspark_paused_for_session
                && matches!(s.mtp_drafter.as_ref(), Some(MtpSessionDrafter::DSparkNpu(_)))
            {
                s.dspark_paused_for_session = true;
                let _ = s.inner.set_aux_hidden_layers(&[]);
                if let Some(d) = s.mtp_drafter.as_mut() {
                    d.reset();
                }
            }
            if plan.k > 0 {
                let mut flush_ms = 0.0;
                if !s.qwen_pending_tokens.is_empty() {
                    match flush_qwen_pending(s) {
                        Ok(ms) => {
                            flush_ms = ms;
                            s.spec_stats.draft_ms += ms;
                            s.decode_ms += ms;
                        }
                        Err(e) => {
                            set_last_error(format!("MTP pending commit flush failed: {e}"));
                            return AegonStatus::ErrBackend;
                        }
                    }
                }
                // Flush any large gathered aux backlog before timing the steady-state draft pass
                // (still billed to total decode_ms and spec_stats.draft_ms).
                if !s.dspark_cpu_aux_buf.is_empty() {
                    match flush_dspark_cpu_aux(s) {
                        Ok((rows, ms)) => {
                            s.spec_stats.draft_ms += ms;
                            s.decode_ms += ms;
                            if rows <= 8 {
                                flush_ms += ms;
                            }
                        }
                        Err(e) => {
                            set_last_error(format!("DSpark CPU gathered aux flush failed: {e}"));
                            return AegonStatus::ErrBackend;
                        }
                    }
                }
                if let Some(MtpSessionDrafter::DSparkGpu(d)) = s.mtp_drafter.as_mut() {
                    if d.gathered_aux_rows() > 8 {
                        let t_fl = Instant::now();
                        if let Err(e) = d.flush_gathered_aux() {
                            set_last_error(format!("DSpark GPU gathered aux flush failed: {e}"));
                            return AegonStatus::ErrBackend;
                        }
                        let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
                        s.spec_stats.draft_ms += fl_ms;
                        s.decode_ms += fl_ms;
                    }
                }
                let t_draft = Instant::now();
                let draft_res = s.mtp_drafter.as_mut().unwrap().draft_with_session(
                    &s.inner,
                    tok,
                    &s.last_hidden,
                    plan.k,
                    &mut s.draft_buf,
                    &mut s.draft_conf_buf,
                );
                let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;
                if let Err(e) = draft_res {
                    set_last_error(format!("MTP draft failed: {e}"));
                    return AegonStatus::ErrBackend;
                }
                s.spec_stats.draft_ms += draft_ms;
                s.decode_ms += draft_ms;
                if s.mtp_drafter.as_ref().unwrap().is_qwen35() {
                    qwen_step0_committed = true;
                }
                let drafted_k = s.draft_buf.len();
                static MTP_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *MTP_TRACE.get_or_init(|| {
                    std::env::var("AEGON_MTP_TRACE").ok().as_deref() == Some("1")
                }) {
                    eprintln!(
                        "[mtp-trace] pos={} tok={} req={} k={} ms={:.2} flush={:.2} draft={:?}",
                        s.inner.pos(),
                        tok,
                        plan.k,
                        drafted_k,
                        draft_ms,
                        flush_ms,
                        &s.draft_buf[..drafted_k],
                    );
                }
                let vk = if is_forced {
                    drafted_k
                } else {
                    s.spec_policy.select_verify_k(plan, &s.draft_conf_buf)
                };
                s.draft_buf.truncate(vk);
                s.draft_conf_buf.truncate(vk);
                if vk > 0 {
                    source = DraftSource::Mtp {
                        drafted_k,
                        draft_ms: draft_ms + flush_ms,
                    };
                } else {
                    post_draft_plain = Some((drafted_k, draft_ms + flush_ms));
                }
            }
        }

        // Optional test hook: inject wrong draft token to exercise partial/full rejection paths.
        if !s.draft_buf.is_empty() {
            if let Some(ref hooks) = s.test_hooks {
                if !hooks.corrupt_pos_pattern.is_empty() {
                    if let Some(pos_c) =
                        hooks.corrupt_pos_pattern[s.test_step_idx % hooks.corrupt_pos_pattern.len()]
                    {
                        if pos_c < s.draft_buf.len() {
                            let vocab = s.inner.vocab_size() as u32;
                            s.draft_buf[pos_c] = (s.draft_buf[pos_c].wrapping_add(1)) % vocab;
                        }
                    }
                }
            }
        }
    }
    s.test_step_idx = s.test_step_idx.wrapping_add(1);

    if !s.draft_buf.is_empty() {
        let mut pre_verify_flush_ms = 0.0;
        if !s.dspark_paused_for_session {
            if let Some(MtpSessionDrafter::DSparkGpu(d)) = s.mtp_drafter.as_mut() {
                let t_fl = Instant::now();
                if let Err(e) = d.stash_pending_aux() {
                    set_last_error(format!("DSpark GPU pending stash failed: {e}"));
                    return AegonStatus::ErrBackend;
                }
                let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
                pre_verify_flush_ms = fl_ms;
                s.spec_stats.draft_ms += fl_ms;
                s.decode_ms += fl_ms;
            }
        }
        s.inner.hint_draft_tokens(&s.draft_buf);
        let pos_before = s.inner.pos();
        let k = s.draft_buf.len();
        s.verify_batch_buf.clear();
        s.verify_batch_buf.push(tok);
        s.verify_batch_buf.extend_from_slice(&s.draft_buf);

        let t_ver = Instant::now();
        let use_greedy_fast =
            s.sampler.temperature <= 0.0 && s.inner.supports_greedy_verify_fast_path();
        let outcome = if use_greedy_fast {
            if let Err(e) = s
                .inner
                .forward_verify_argmax(&s.verify_batch_buf, &mut s.verify_ids_buf)
            {
                let status = backend_err_status(&e);
                set_last_error(e);
                return status;
            }
            let eos_ids = s.inner.eos_token_ids();
            verify_draft_ids_eos(&s.draft_buf, &s.verify_ids_buf[..k + 1], eos_ids)
        } else {
            if let Err(e) = s
                .inner
                .forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf)
            {
                let status = backend_err_status(&e);
                set_last_error(e);
                return status;
            }
            let eos_ids = s.inner.eos_token_ids().to_vec();
            let logit_refs: Vec<&[f32]> = s.verify_logits_buf[..k + 1]
                .iter()
                .map(|v| v.as_slice())
                .collect();
            verify_draft_with_sampler_eos(&s.draft_buf, &logit_refs, &mut s.sampler, &eos_ids)
        };

        if let Err(e) = s
            .inner
            .commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens)
        {
            set_last_error(e);
            return AegonStatus::ErrBackend;
        }
        let verify_ms = t_ver.elapsed().as_secs_f64() * 1e3;
        s.spec_stats.verify_ms += verify_ms;
        s.decode_ms += verify_ms;

        let hit_eos = s
            .inner
            .eos_token_ids()
            .contains(outcome.emitted.last().unwrap());

        let mut verify_sync_ms = 0.0;
        if s.mtp_drafter.is_some()
            && !(s.dspark_paused_for_session
                && s.mtp_drafter.as_ref().is_some_and(|d| d.is_dspark()))
        {
            let t_sync = Instant::now();
            let acc = outcome.accepted_drafts;
            let sync_res: Result<(), String> = match s.mtp_drafter.as_mut().unwrap() {
                MtpSessionDrafter::Gemma4(drafter) => {
                    let pos_after = pos_before + 1 + acc;
                    s.inner
                        .read_mtp_kv(pos_before, pos_after, &mut s.mtp_kv_slots)
                        .and_then(|()| {
                            drafter.push_kv_range(
                                pos_before,
                                pos_after,
                                &s.mtp_kv_slots.sliding_k,
                                &s.mtp_kv_slots.sliding_v,
                                &s.mtp_kv_slots.full_k,
                                &s.mtp_kv_slots.full_v,
                            )
                        })
                }
                MtpSessionDrafter::Gemma4Gpu(drafter) => {
                    drafter.set_kv_len(pos_before + 1 + acc);
                    Ok(())
                }
                MtpSessionDrafter::Gemma4Npu(drafter) => {
                    drafter.set_kv_len(pos_before + 1 + acc);
                    Ok(())
                }
                MtpSessionDrafter::DSpark(drafter) => {
                    let keep = outcome.keep_tokens;
                    if s.spec_policy.is_paused() || matches!(source, DraftSource::Ngram) {
                        if s.dspark_cpu_aux_buf.is_empty() {
                            s.dspark_cpu_aux_start = pos_before;
                        }
                        for j in 0..keep {
                            s.dspark_cpu_aux_buf
                                .extend_from_slice(s.inner.verify_aux_hidden(j));
                        }
                        Ok(())
                    } else {
                        s.mtp_commit_hiddens.clear();
                        for j in 0..keep {
                            s.mtp_commit_hiddens
                                .extend_from_slice(s.inner.verify_aux_hidden(j));
                        }
                        drafter.ingest_aux_context(pos_before, keep, &s.mtp_commit_hiddens)
                    }
                }
                MtpSessionDrafter::DSparkGpu(drafter) => s
                    .inner
                    .verify_aux_hidden_device()
                    .ok_or_else(|| {
                        "DSpark GPU drafter requires verify_aux_hidden_device()".to_string()
                    })
                    .and_then(|view| {
                        drafter.defer_device_aux(pos_before, outcome.keep_tokens, view)
                    }),
                MtpSessionDrafter::DSparkNpu(drafter) => {
                    let keep = outcome.keep_tokens;
                    if let Some(view) = s.inner.verify_aux_hidden_device()
                        && view.dtype == AuxHiddenDtype::F32
                        && view.rows >= keep
                        && view.handle != 0
                        && view.handle.saturating_add(view.byte_offset) <= u32::MAX as u64
                    {
                        drafter.ingest_aux_device(
                            pos_before,
                            keep,
                            view.handle + view.byte_offset,
                        )
                    } else {
                        s.mtp_commit_hiddens.clear();
                        for j in 0..keep {
                            s.mtp_commit_hiddens
                                .extend_from_slice(s.inner.verify_aux_hidden(j));
                        }
                        drafter.ingest_aux_context(pos_before, keep, &s.mtp_commit_hiddens)
                    }
                }
                MtpSessionDrafter::Qwen35(_)
                | MtpSessionDrafter::Qwen35Gpu(_)
                | MtpSessionDrafter::Qwen35Npu(_) => {
                    // Defer Qwen3.5 commits lazily until the next MTP draft or Turn 2 prefill
                    // so plain/N-gram/end-of-turn steps pay zero CPU/GPU/NPU MTP layer cost.
                    if !qwen_step0_committed {
                        s.qwen_pending_tokens.push(tok);
                        s.qwen_pending_hiddens.extend_from_slice(&s.last_hidden);
                    }
                    for j in 0..acc {
                        s.qwen_pending_tokens.push(s.draft_buf[j]);
                        s.qwen_pending_hiddens
                            .extend_from_slice(s.inner.verify_hidden(j));
                    }
                    Ok(())
                }
            };
            if let Err(e) = sync_res {
                set_last_error(format!("MTP verify sync failed: {e}"));
                return AegonStatus::ErrBackend;
            }
            if !s.mtp_drafter.as_ref().unwrap().is_dspark() {
                let vh_last = s.inner.verify_hidden(acc);
                s.last_hidden.clear();
                s.last_hidden.extend_from_slice(vh_last);
            }
            let sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
            verify_sync_ms = sync_ms;
            s.spec_stats.draft_ms += sync_ms;
            s.decode_ms += sync_ms;
        }

        match source {
            DraftSource::Ngram => {
                s.drafter.record_verify_outcome(k, outcome.accepted_drafts);
                s.spec_stats.ngram_rounds += 1;
                s.spec_stats.ngram_drafted += k as u64;
                s.spec_stats.ngram_accepted += outcome.accepted_drafts as u64;
                if s.mtp_drafter.is_some() {
                    s.spec_policy.record_ngram_verify(
                        k,
                        verify_ms,
                        outcome.accepted_drafts,
                        hit_eos,
                    );
                }
            }
            DraftSource::Mtp {
                drafted_k,
                draft_ms,
            } => {
                for _ in 0..outcome.emitted.len() {
                    s.drafter.on_normal_step();
                }
                s.spec_stats.mtp_rounds += 1;
                s.spec_stats.mtp_drafted += k as u64;
                s.spec_stats.mtp_accepted += outcome.accepted_drafts as u64;
                s.spec_policy.record_mtp_verify(
                    drafted_k,
                    draft_ms + pre_verify_flush_ms + verify_sync_ms,
                    k,
                    verify_ms,
                    outcome.accepted_drafts,
                    &s.draft_conf_buf[..k],
                    hit_eos,
                );
            }
            DraftSource::None => unreachable!(),
        }

        let first = outcome.emitted[0];
        let last_unfed = *outcome.emitted.last().unwrap();
        s.drafter.extend_tokens(&outcome.emitted);
        for &t in &outcome.emitted[1..] {
            s.pending_tokens.push_back(t);
        }
        s.last_token = Some(last_unfed);
        s.decode_tokens += 1;
        *out_next_token = first as i32;
        return AegonStatus::Ok;
    }

    // Plain decode step (K = 0).
    let mut plain_flush_ms = 0.0;
    if !s.dspark_paused_for_session {
        if let Some(MtpSessionDrafter::DSparkGpu(d)) = s.mtp_drafter.as_mut() {
            let t_fl = Instant::now();
            if let Err(e) = d.stash_pending_aux() {
                set_last_error(format!("DSpark GPU pending stash failed: {e}"));
                return AegonStatus::ErrBackend;
            }
            let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
            plain_flush_ms = fl_ms;
            s.spec_stats.draft_ms += fl_ms;
            s.decode_ms += fl_ms;
        }
    }
    let pos_before = s.inner.pos();
    let t_plain = Instant::now();
    let next = if s.sampler.temperature <= 0.0 && s.inner.supports_greedy_token_fast_path() {
        match s.inner.forward_token_argmax(tok) {
            Ok(id) => id,
            Err(e) => {
                let status = backend_err_status(&e);
                set_last_error(e);
                return status;
            }
        }
    } else {
        if let Err(e) = s.inner.forward_token(tok, true) {
            let status = backend_err_status(&e);
            set_last_error(e);
            return status;
        }
        s.sampler.sample(s.inner.logits())
    };
    let plain_ms = t_plain.elapsed().as_secs_f64() * 1e3;
    s.spec_stats.plain_steps += 1;
    s.spec_stats.plain_ms += plain_ms;
    s.decode_ms += plain_ms;

    if s.mtp_drafter.is_some() {
        let mut sync_ms = 0.0;
        let skip_dspark_sync = s.dspark_paused_for_session
            && s.mtp_drafter.as_ref().is_some_and(|d| d.is_dspark());
        if !skip_dspark_sync {
            let t_sync = Instant::now();
            let sync_res: Result<(), String> = match s.mtp_drafter.as_mut().unwrap() {
                MtpSessionDrafter::Gemma4(drafter) => s
                    .inner
                    .read_mtp_kv(pos_before, pos_before + 1, &mut s.mtp_kv_slots)
                    .and_then(|()| {
                        drafter.push_kv_range(
                            pos_before,
                            pos_before + 1,
                            &s.mtp_kv_slots.sliding_k,
                            &s.mtp_kv_slots.sliding_v,
                            &s.mtp_kv_slots.full_k,
                            &s.mtp_kv_slots.full_v,
                        )
                    }),
                MtpSessionDrafter::Gemma4Gpu(drafter) => {
                    drafter.set_kv_len(pos_before + 1);
                    Ok(())
                }
                MtpSessionDrafter::Gemma4Npu(drafter) => {
                    drafter.set_kv_len(pos_before + 1);
                    Ok(())
                }
                MtpSessionDrafter::DSpark(_drafter) => {
                    if s.dspark_cpu_aux_buf.is_empty() {
                        s.dspark_cpu_aux_start = pos_before;
                    }
                    s.dspark_cpu_aux_buf
                        .extend_from_slice(s.inner.verify_aux_hidden(0));
                    Ok(())
                }
                MtpSessionDrafter::DSparkGpu(drafter) => s
                    .inner
                    .verify_aux_hidden_device()
                    .ok_or_else(|| {
                        "DSpark GPU drafter requires verify_aux_hidden_device()".to_string()
                    })
                    .and_then(|view| drafter.defer_device_aux(pos_before, 1, view)),
                MtpSessionDrafter::DSparkNpu(drafter) => {
                    if let Some(view) = s.inner.verify_aux_hidden_device()
                        && view.dtype == AuxHiddenDtype::F32
                        && view.rows >= 1
                        && view.handle != 0
                        && view.handle.saturating_add(view.byte_offset) <= u32::MAX as u64
                    {
                        drafter.ingest_aux_device(pos_before, 1, view.handle + view.byte_offset)
                    } else {
                        let aux0 = s.inner.verify_aux_hidden(0);
                        drafter.ingest_aux_context(pos_before, 1, aux0)
                    }
                }
                MtpSessionDrafter::Qwen35(_)
                | MtpSessionDrafter::Qwen35Gpu(_)
                | MtpSessionDrafter::Qwen35Npu(_) => {
                    if !qwen_step0_committed {
                        s.qwen_pending_tokens.push(tok);
                        s.qwen_pending_hiddens.extend_from_slice(&s.last_hidden);
                    }
                    Ok(())
                }
            };
            if let Err(e) = sync_res {
                set_last_error(format!("MTP plain sync failed: {e}"));
                return AegonStatus::ErrBackend;
            }
            if !s.mtp_drafter.as_ref().unwrap().is_dspark() {
                let vh0 = s.inner.verify_hidden(0);
                s.last_hidden.clear();
                s.last_hidden.extend_from_slice(vh0);
            }
            sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
            s.spec_stats.draft_ms += sync_ms;
            s.decode_ms += sync_ms;
        }

        if let Some((drafted_k, draft_ms)) = post_draft_plain {
            s.spec_policy
                .record_draft_then_plain(drafted_k, draft_ms + plain_flush_ms + sync_ms, plain_ms);
        } else {
            s.spec_policy.record_plain(plain_ms);
        }
    }

    s.decode_tokens += 1;
    s.last_token = Some(next);
    s.drafter.on_normal_step();
    s.drafter.push_token(next);
    *out_next_token = next as i32;
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_prefill(
    session: *mut AegonSession,
    tokens: *const i32,
    count: usize,
) -> AegonStatus {
    ffi_status_guard("aegon_prefill", AegonStatus::ErrBackend, || {
        if session.is_null() || (count > 0 && tokens.is_null()) || !valid_slice_len::<i32>(count) {
            set_last_error("invalid argument to aegon_prefill");
            return AegonStatus::ErrInvalidArg;
        }
        let s = unsafe { &mut *session };
        let guard = NpuYieldGuard(s);
        let s = &mut *guard.0;
        let mut toks = Vec::new();
        if count > 0 {
            let raw = unsafe { std::slice::from_raw_parts(tokens, count) };
            if toks.try_reserve_exact(count).is_err() {
                set_last_error("out of memory in aegon_prefill");
                return AegonStatus::ErrOom;
            }
            for (i, &t) in raw.iter().enumerate() {
                if t < 0 {
                    set_last_error(format!("negative token id {t} at index {i} in aegon_prefill"));
                    return AegonStatus::ErrInvalidArg;
                }
                toks.push(t as u32);
            }
        }
        if toks.is_empty() {
            run_prefill(s, &[])
        } else {
            run_prefill(s, &[PrefillSpan::Tokens(&toks)])
        }
    })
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
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (!model.is_null() && unsafe { &*model }.vision.is_some()) as i32
    }))
    .unwrap_or(0)
}

struct NpuYieldGuard<'a>(&'a mut AegonSession);

impl Drop for NpuYieldGuard<'_> {
    fn drop(&mut self) {
        self.0.inner.yield_npu();
    }
}

unsafe fn prefill_multimodal_inner(
    s: &mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    images: *const AegonImage,
    image_count: usize,
) -> AegonStatus {
    if prompt.is_null()
        || (image_count > 0 && images.is_null())
        || !valid_slice_len::<u8>(prompt_len)
        || !valid_slice_len::<AegonImage>(image_count)
    {
        set_last_error("invalid argument to aegon_session_prefill_multimodal");
        return AegonStatus::ErrInvalidArg;
    }
    let bytes = unsafe { std::slice::from_raw_parts(prompt.cast::<u8>(), prompt_len) };
    let prompt = String::from_utf8_lossy(bytes);
    let add_bos = s.inner.pos() == 0;
    if image_count == 0 {
        let ids = s.inner.tokenizer().encode(&prompt, add_bos);
        return if ids.is_empty() {
            AegonStatus::Ok
        } else {
            run_prefill(s, &[PrefillSpan::Tokens(&ids)])
        };
    }
    if !s.inner.supports_prefill_spans() {
        set_last_error("this model does not accept images");
        return AegonStatus::ErrInvalidArg;
    }
    let Some(vision) = s.vision.clone() else {
        set_last_error("this model file has no vision encoder");
        return AegonStatus::ErrInvalidArg;
    };
    // Validate image markers first so `image_count` is bounded by `prompt` before allocating.
    let text = match vision.tokenize_around_images(
        s.inner.tokenizer(),
        &prompt,
        image_count,
        add_bos,
    ) {
        Ok(t) => t,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrInvalidArg;
        }
    };
    let mut views = Vec::new();
    if views.try_reserve_exact(image_count).is_err() {
        set_last_error("out of memory in aegon_session_prefill_multimodal");
        return AegonStatus::ErrOom;
    }
    for (i, img) in unsafe { std::slice::from_raw_parts(images, image_count) }
        .iter()
        .enumerate()
    {
        let Some(row) = (img.width as usize).checked_mul(3) else {
            set_last_error(format!("image {i} width overflows row byte count"));
            return AegonStatus::ErrInvalidArg;
        };
        let stride = if img.stride == 0 { row } else { img.stride as usize };
        if stride < row {
            set_last_error(format!("image {i} stride {stride} is smaller than row {row}"));
            return AegonStatus::ErrInvalidArg;
        }
        let len = stride
            .checked_mul(img.height as usize)
            .filter(|&n| n <= isize::MAX as usize);
        let (Some(len), false) = (len, img.rgb.is_null()) else {
            set_last_error(format!("image {i} has no pixels or an invalid size"));
            return AegonStatus::ErrInvalidArg;
        };
        // The last row may end before the full stride.
        let len = len.saturating_sub(stride.saturating_sub(row));
        let rgb = unsafe { std::slice::from_raw_parts(img.rgb, len) };
        match RgbImage::new(rgb, img.width as usize, img.height as usize, stride) {
            Ok(v) => {
                views.push((v, (img.max_tokens > 0).then_some(img.max_tokens as usize)))
            }
            Err(e) => {
                set_last_error(e);
                return AegonStatus::ErrInvalidArg;
            }
        }
    }
    let mut delta = VisionTotals {
        backend: s.vision_totals.backend,
        ..VisionTotals::default()
    };
    let embeds = match vision.encode(&views, &mut delta) {
        Ok(e) => e,
        Err(e) => {
            s.vision_totals.load_ms += delta.load_ms;
            set_last_error(e);
            return AegonStatus::ErrBackend;
        }
    };
    s.vision_totals.load_ms += delta.load_ms;
    let st = run_prefill(s, &interleave(&text, &embeds));
    if st == AegonStatus::Ok {
        s.vision_totals.images += delta.images;
        s.vision_totals.image_tokens += delta.image_tokens;
        s.vision_totals.encode_ms += delta.encode_ms;
        s.vision_totals.backend = delta.backend;
    }
    st
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_prefill_multimodal(
    session: *mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    images: *const AegonImage,
    image_count: usize,
) -> AegonStatus {
    ffi_status_guard(
        "aegon_session_prefill_multimodal",
        AegonStatus::ErrBackend,
        || {
            if session.is_null() {
                set_last_error("invalid argument to aegon_session_prefill_multimodal");
                return AegonStatus::ErrInvalidArg;
            }
            let guard = NpuYieldGuard(unsafe { &mut *session });
            unsafe { prefill_multimodal_inner(guard.0, prompt, prompt_len, images, image_count) }
        },
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_vision_stats(
    session: *const AegonSession,
    out_stats: *mut AegonVisionStats,
) -> AegonStatus {
    ffi_status_guard("aegon_session_get_vision_stats", AegonStatus::ErrBackend, || {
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
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_decode_step(
    session: *mut AegonSession,
    out_next_token: *mut i32,
) -> AegonStatus {
    ffi_status_guard("aegon_decode_step", AegonStatus::ErrBackend, || {
        if session.is_null() || out_next_token.is_null() {
            return AegonStatus::ErrInvalidArg;
        }
        let s = unsafe { &mut *session };
        let mut next = 0i32;
        let st = decode_step_inner(s, &mut next, usize::MAX);
        if st == AegonStatus::Ok {
            unsafe { *out_next_token = next };
            if s.inner.eos_token_ids().contains(&(next as u32)) {
                s.inner.yield_npu();
            }
        } else {
            s.inner.yield_npu();
        }
        st
    })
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
    ffi_status_guard("aegon_generate", AegonStatus::ErrBackend, || unsafe {
        aegon_generate_multimodal(
            session,
            prompt,
            prompt_len,
            std::ptr::null(),
            0,
            max_new_tokens,
            cb,
            user_data,
        )
    })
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
    ffi_status_guard("aegon_generate_multimodal", AegonStatus::ErrBackend, || {
        if session.is_null() {
            set_last_error("invalid argument to aegon_generate_multimodal");
            return AegonStatus::ErrInvalidArg;
        }
        let guard = NpuYieldGuard(unsafe { &mut *session });
        let s = &mut *guard.0;
        let st = unsafe {
            prefill_multimodal_inner(s, prompt, prompt_len, images, image_count)
        };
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
                let stop =
                    unsafe { f(cur as i32, piece.as_ptr().cast(), piece.len(), user_data) };
                if stop != 0 {
                    break;
                }
            }
            if step + 1 == max_new_tokens {
                break;
            }
            let remaining_calls = (max_new_tokens as usize - 1) - (step as usize);
            let mut next_i32 = 0i32;
            let st = decode_step_inner(s, &mut next_i32, remaining_calls);
            if st != AegonStatus::Ok {
                return st;
            }
            cur = next_i32 as u32;
        }
        if (s.spec_stats.ngram_drafted > 0 || s.spec_stats.mtp_drafted > 0)
            && std::env::var("AEGON_DEBUG_SPEC").is_ok()
        {
            eprintln!(
                "[aegon:spec] ngram={}/{} ({} r) mtp={}/{} ({} r) plain={} draft_ms={:.1} verify_ms={:.1}",
                s.spec_stats.ngram_accepted,
                s.spec_stats.ngram_drafted,
                s.spec_stats.ngram_rounds,
                s.spec_stats.mtp_accepted,
                s.spec_stats.mtp_drafted,
                s.spec_stats.mtp_rounds,
                s.spec_stats.plain_steps,
                s.spec_stats.draft_ms,
                s.spec_stats.verify_ms,
            );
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

/// Rust-only test helper: configure forced K patterns and/or draft corruption on a session.
pub unsafe fn session_set_spec_test_hooks(
    session: *mut AegonSession,
    hooks: Option<SpecTestHooks>,
) {
    if !session.is_null() {
        let s = unsafe { &mut *session };
        s.test_hooks = hooks;
        s.test_step_idx = 0;
    }
}

/// Rust-only test helper: override `speculative_enabled` on an existing session without mutating env.
pub unsafe fn session_set_speculative_enabled(session: *mut AegonSession, enabled: bool) {
    if !session.is_null() {
        let s = unsafe { &mut *session };
        s.speculative_enabled = enabled;
    }
}

/// Rust-only test helper: current target token position of the session.
pub unsafe fn session_pos(session: *const AegonSession) -> usize {
    if session.is_null() {
        return 0;
    }
    unsafe { &*session }.inner.pos()
}

/// Rust-only test helper: copy post-final-norm hidden state for `row`.
pub unsafe fn session_verify_hidden(session: *const AegonSession, row: usize) -> Vec<f32> {
    if session.is_null() {
        return Vec::new();
    }
    unsafe { &*session }.inner.verify_hidden(row).to_vec()
}

/// Rust-only test helper: configure trailing prefill hidden window.
pub unsafe fn session_set_prefill_hidden_window(session: *mut AegonSession, n: usize) {
    if !session.is_null() {
        unsafe { &mut *session }.inner.set_prefill_hidden_window(n);
    }
}

/// Rust-only test helper: copy trailing prefill hidden window `(first_pos, flat_hiddens)`.
pub unsafe fn session_prefill_hidden(session: *const AegonSession) -> (usize, Vec<f32>) {
    if session.is_null() {
        return (0, Vec::new());
    }
    let (fp, sl) = unsafe { &*session }.inner.prefill_hidden();
    (fp, sl.to_vec())
}

/// Rust-only test helper: read Gemma 4 MTP KV slots `[from, to)` from the session.
pub unsafe fn session_read_mtp_kv(
    session: *mut AegonSession,
    from: usize,
    to: usize,
    out: &mut MtpKvSlots,
) -> Result<(), String> {
    if session.is_null() {
        return Err("null session".into());
    }
    unsafe { &mut *session }.inner.read_mtp_kv(from, to, out)
}

/// Rust-only test helper: query whether the session's adaptive speculation policy is currently paused.
pub unsafe fn session_spec_policy_is_paused(session: *const AegonSession) -> bool {
    if session.is_null() {
        return false;
    }
    unsafe { (*session).spec_policy.is_paused() }
}

/// Rust-only test helper: query how many skipped aux rows are currently staged in the DSpark GPU gather buffer.
pub unsafe fn session_dspark_gpu_gathered_rows(session: *const AegonSession) -> usize {
    if session.is_null() {
        return 0;
    }
    match unsafe { (*session).mtp_drafter.as_ref() } {
        Some(MtpSessionDrafter::DSparkGpu(d)) => d.gathered_aux_rows(),
        _ => 0,
    }
}

/// Rust-only test helper: prime the session's policy with unprofitable observations so the next
/// decode step organically enters a recoverable pause (used by parity tests to exercise real
/// mid-turn pause -> aux-gather -> wake-up probe -> recovery through the C ABI).
pub unsafe fn session_test_prime_recoverable_pause(session: *mut AegonSession, disable_ngram: bool) {
    if session.is_null() {
        return;
    }
    let s = unsafe { &mut *session };
    if disable_ngram {
        s.test_hooks = Some(SpecTestHooks {
            forced_k_pattern: Vec::new(),
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    // Feed marginal-losing observations (not cost_impossible, so periodic wake-up probes remain active
    // at INITIAL_PROBE_INTERVAL = 24 and recover organically on the next strong probe!).
    s.spec_policy.record_plain(4.0);
    s.spec_policy.record_plain(4.0);
    for _ in 0..4 {
        s.spec_policy
            .record_mtp_verify(3, 2.0, 3, 4.5, 0, &[0.2, 0.2, 0.2], false);
    }
}

/// Rust-only test helper: wrap an existing `Gemma4VulkanSession` in an `AegonSession`
/// (allows tests to reuse one loaded Vulkan model across Vulkan + Hybrid tests without
/// exceeding driver VkInstance limits).
pub fn session_create_vk_gemma4(
    model_path: PathBuf,
    vk: Gemma4VulkanSession,
    num_threads: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    speculative_enabled: bool,
) -> *mut AegonSession {
    let inner = SessionInner::Gemma4Vulkan(vk);
    let spec_max_k = session_spec_max_k(&inner);
    let cap = spec_max_k + 1;
    Box::into_raw(Box::new(AegonSession {
        inner,
        model_path,
        num_threads,
        vision: None,
        vision_totals: VisionTotals::default(),
        sampler: Sampler::new(temperature, top_k, top_p, seed),
        active_backend: AegonBackend::Vulkan,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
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
    }))
}

/// Rust-only test helper: wrap an existing `Qwen35VulkanSession` in an `AegonSession`.
pub fn session_create_vk_qwen35(
    model_path: PathBuf,
    vk: Qwen35VulkanSession,
    num_threads: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    speculative_enabled: bool,
) -> *mut AegonSession {
    let inner = SessionInner::Qwen35Vulkan(vk);
    let spec_max_k = session_spec_max_k(&inner);
    let cap = spec_max_k + 1;
    Box::into_raw(Box::new(AegonSession {
        inner,
        model_path,
        num_threads,
        vision: None,
        vision_totals: VisionTotals::default(),
        sampler: Sampler::new(temperature, top_k, top_p, seed),
        active_backend: AegonBackend::Vulkan,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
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
    }))
}

/// Rust-only test helper: compare the session's live Gemma 4 MTP drafter state against a fresh drafter.
pub unsafe fn session_gemma4_drafter_state_equals(
    session: *const AegonSession,
    fresh: &FastGemma4MtpDrafter,
) -> bool {
    if session.is_null() {
        return false;
    }
    let s = unsafe { &*session };
    match &s.mtp_drafter {
        Some(MtpSessionDrafter::Gemma4(d)) => d.state_equals(fresh),
        Some(MtpSessionDrafter::Gemma4Gpu(d)) => {
            let SessionInner::Gemma4Vulkan(vk_sess) = &s.inner else {
                return false;
            };
            if d.kv_len() != fresh.kv_len() || d.kv_len() != vk_sess.pos {
                return false;
            }
            if d.kv_len() == 0 {
                return true;
            }
            let Some(dir) = d.draft_dir() else {
                return false;
            };
            let bh = d.cfg.backbone_hidden_size;
            let embed_src = Gemma4EmbedSource::Table {
                hidden_size: bh,
                entries: std::collections::HashMap::new(),
                fallback: vec![0.0f32; bh],
            };
            let Ok(mut tmp) = FastGemma4MtpDrafter::load_standalone(
                dir,
                embed_src,
                FastGemma4MtpDrafter::RECOMMENDED_QUANT,
                vk_sess.max_ctx,
                1,
            ) else {
                return false;
            };
            let mut kv = MtpKvSlots::default();
            if vk_sess.read_mtp_kv_readonly(0, vk_sess.pos, &mut kv).is_err() {
                return false;
            }
            if tmp
                .push_kv_range(
                    0,
                    vk_sess.pos,
                    &kv.sliding_k,
                    &kv.sliding_v,
                    &kv.full_k,
                    &kv.full_v,
                )
                .is_err()
            {
                return false;
            }
            tmp.state_equals(fresh)
        }
        _ => false,
    }
}

/// Per-position K/V relative L2 comparison result between GPU and CPU Qwen3.5 MTP drafters.
#[derive(Debug, Clone, Copy)]
pub struct Qwen35KvDiffStats {
    pub positions: usize,
    pub max_k_rel_l2: f64,
    pub max_v_rel_l2: f64,
    pub mean_k_rel_l2: f64,
    pub mean_v_rel_l2: f64,
    pub k_tol: f64,
    pub v_tol: f64,
    pub passed: bool,
}

/// Compare two flat `[kv_len, kv_dim]` K/V caches position-by-position using relative L2 error.
pub fn qwen35_compare_kv_per_position(
    k_a: &[f32],
    v_a: &[f32],
    k_b: &[f32],
    v_b: &[f32],
    kv_dim: usize,
    k_tol: f64,
    v_tol: f64,
) -> Qwen35KvDiffStats {
    if kv_dim == 0
        || k_a.len() != k_b.len()
        || v_a.len() != v_b.len()
        || k_a.len() != v_a.len()
        || k_a.len() % kv_dim != 0
    {
        return Qwen35KvDiffStats {
            positions: 0,
            max_k_rel_l2: f64::INFINITY,
            max_v_rel_l2: f64::INFINITY,
            mean_k_rel_l2: f64::INFINITY,
            mean_v_rel_l2: f64::INFINITY,
            k_tol,
            v_tol,
            passed: false,
        };
    }
    let positions = k_a.len() / kv_dim;
    let mut max_k = 0.0f64;
    let mut max_v = 0.0f64;
    let mut sum_k = 0.0f64;
    let mut sum_v = 0.0f64;
    let mut ok = true;

    for p in 0..positions {
        let base = p * kv_dim;
        let (mut nk, mut dk, mut nv, mut dv) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for d in 0..kv_dim {
            let ka = k_a[base + d];
            let kb = k_b[base + d];
            let va = v_a[base + d];
            let vb = v_b[base + d];
            if !ka.is_finite() || !kb.is_finite() || !va.is_finite() || !vb.is_finite() {
                ok = false;
            }
            let diff_k = (ka - kb) as f64;
            let diff_v = (va - vb) as f64;
            nk += diff_k * diff_k;
            dk += (kb as f64) * (kb as f64);
            nv += diff_v * diff_v;
            dv += (vb as f64) * (vb as f64);
        }
        let rk = (nk / dk.max(1e-12)).sqrt();
        let rv = (nv / dv.max(1e-12)).sqrt();
        max_k = max_k.max(rk);
        max_v = max_v.max(rv);
        sum_k += rk;
        sum_v += rv;
        if rk > k_tol || rv > v_tol {
            ok = false;
        }
    }

    let denom = positions.max(1) as f64;
    Qwen35KvDiffStats {
        positions,
        max_k_rel_l2: max_k,
        max_v_rel_l2: max_v,
        mean_k_rel_l2: sum_k / denom,
        mean_v_rel_l2: sum_v / denom,
        k_tol,
        v_tol,
        passed: ok,
    }
}

/// Per-position K/V tolerance between GPU Q8_G32 KV and CPU f16 KV (`FastQwen35MtpDrafter`).
/// Calibrated just above measured real-model activation/weight quantization noise (see `s2-finish-report.md`):
/// - Q8 GPU vs Q8 CPU: measured max K=0.0353, V=0.0437 across 224 slots -> tol (0.06, 0.06).
/// - Q4 GPU vs Q8 CPU: measured max K=0.2323, V=0.1497 across 224 slots -> tol (0.28, 0.20).
/// Swapped/neighbour-replaced/shifted KV corruptions measure 0.41-2.34 (2.4-39x above tol).
pub fn qwen35_gpu_vs_cpu_kv_tol(quant_fmt: MtpQuantFormat) -> (f64, f64) {
    match quant_fmt {
        MtpQuantFormat::Q8G32 => (0.06, 0.06),
        MtpQuantFormat::Q4G32 | MtpQuantFormat::Q4G32Mse => (0.28, 0.20),
    }
}

/// Rust-only test helper: compare the session's live Qwen3.5 MTP drafter state against a fresh
/// CPU drafter (`kv_len`, `rope_offset`, `extra_ids`, and every KV position of K and V).
/// Returns `(matched, Some(kv_diff_stats))` for GPU drafter or `(matched, None)` for CPU drafter.
pub unsafe fn session_qwen35_drafter_state_diff(
    session: *mut AegonSession,
    fresh: &FastQwen35MtpDrafter,
) -> (bool, Option<Qwen35KvDiffStats>) {
    if session.is_null() {
        return (false, None);
    }
    let s = unsafe { &mut *session };
    if flush_qwen_pending(s).is_err() {
        return (false, None);
    }
    match &mut s.mtp_drafter {
        Some(MtpSessionDrafter::Qwen35(d)) => (d.state_equals(fresh), None),
        Some(MtpSessionDrafter::Qwen35Gpu(d)) => {
            if d.flush_pending().is_err() {
                return (false, None);
            }
            if d.kv_len() != fresh.kv_len() || d.rope_offset() != fresh.rope_offset() {
                return (false, None);
            }
            if d.use_extra_shortlist && d.shortlist_n == fresh.shortlist_n {
                let mut a = d.extra_ids().to_vec();
                let mut b = fresh.extra_ids().to_vec();
                a.sort_unstable();
                b.sort_unstable();
                if a != b {
                    return (false, None);
                }
            }
            let (mut k_gpu, mut v_gpu) = (Vec::new(), Vec::new());
            if d.read_kv_f32(&mut k_gpu, &mut v_gpu).is_err() {
                return (false, None);
            }
            let k_cpu: Vec<f32> = fresh.kv_k_f16().iter().map(|&h| f16_to_f32(h)).collect();
            let v_cpu: Vec<f32> = fresh.kv_v_f16().iter().map(|&h| f16_to_f32(h)).collect();
            let kv_dim = d.cfg.num_key_value_heads * d.cfg.head_dim;
            let (k_tol, v_tol) = qwen35_gpu_vs_cpu_kv_tol(d.quant_fmt);
            let stats = qwen35_compare_kv_per_position(
                &k_gpu, &v_gpu, &k_cpu, &v_cpu, kv_dim, k_tol, v_tol,
            );
            (stats.passed, Some(stats))
        }
        Some(MtpSessionDrafter::Qwen35Npu(d)) => {
            if d.flush_pending().is_err() {
                return (false, None);
            }
            if d.kv_len() != fresh.kv_len() || d.rope_offset() != fresh.rope_offset() {
                return (false, None);
            }
            if d.use_extra_shortlist && d.shortlist_n == fresh.shortlist_n {
                let mut a = d.extra_ids().to_vec();
                let mut b = fresh.extra_ids().to_vec();
                a.sort_unstable();
                b.sort_unstable();
                if a != b {
                    return (false, None);
                }
            }
            let (mut k_npu, mut v_npu) = (Vec::new(), Vec::new());
            if d.read_kv_f32(&mut k_npu, &mut v_npu).is_err() {
                return (false, None);
            }
            let k_cpu: Vec<f32> = fresh.kv_k_f16().iter().map(|&h| f16_to_f32(h)).collect();
            let v_cpu: Vec<f32> = fresh.kv_v_f16().iter().map(|&h| f16_to_f32(h)).collect();
            let kv_dim = d.cfg.num_key_value_heads * d.cfg.head_dim;
            let (k_tol, v_tol) = qwen35_gpu_vs_cpu_kv_tol(d.quant_fmt);
            let stats = qwen35_compare_kv_per_position(
                &k_npu, &v_npu, &k_cpu, &v_cpu, kv_dim, k_tol, v_tol,
            );
            (stats.passed, Some(stats))
        }
        _ => (false, None),
    }
}

/// Rust-only test helper: compare the session's live Qwen3.5 MTP drafter state against a fresh drafter.
pub unsafe fn session_qwen35_drafter_state_equals(
    session: *mut AegonSession,
    fresh: &FastQwen35MtpDrafter,
) -> bool {
    unsafe { session_qwen35_drafter_state_diff(session, fresh).0 }
}

/// Rust-only test helper: exact bit-for-bit state parity between a session's live GPU Qwen3.5 MTP
/// drafter and a fresh `Qwen35MtpVulkanDrafter` fed the same history.
pub unsafe fn session_qwen35_gpu_drafter_state_equals(
    session: *mut AegonSession,
    fresh_gpu: &mut Qwen35MtpVulkanDrafter,
) -> bool {
    if session.is_null() {
        return false;
    }
    let s = unsafe { &mut *session };
    if flush_qwen_pending(s).is_err() {
        return false;
    }
    match &mut s.mtp_drafter {
        Some(MtpSessionDrafter::Qwen35Gpu(d)) => d.state_equals(fresh_gpu).unwrap_or(false),
        _ => false,
    }
}

/// Rust-only test helper: read back the active GPU KV cache `[0..kv_len * kv_dim]` of a Qwen3.5
/// session (for corruption/bite tests).
pub unsafe fn session_qwen35_gpu_read_kv(
    session: *mut AegonSession,
    out_k: &mut Vec<f32>,
    out_v: &mut Vec<f32>,
) -> bool {
    if session.is_null() {
        return false;
    }
    let s = unsafe { &mut *session };
    if flush_qwen_pending(s).is_err() {
        return false;
    }
    match &mut s.mtp_drafter {
        Some(MtpSessionDrafter::Qwen35Gpu(d)) => d.read_kv_f32(out_k, out_v).is_ok(),
        _ => false,
    }
}

/// Rust-only test helper: wrap a GPU-visible `HybridSession<Gemma4VulkanSession, Gemma4VulkanSession>`
/// in an `AegonSession` so host tests exercise the full `aegon_prefill`/`aegon_decode_step`/MTP pipeline
/// through `HybridSession` without Hexagon hardware.
pub fn session_create_hybrid_vk_gemma4(
    model_path: PathBuf,
    hybrid: HybridSession<Gemma4VulkanSession, Gemma4VulkanSession>,
    num_threads: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    speculative_enabled: bool,
) -> *mut AegonSession {
    Box::into_raw(Box::new(AegonSession {
        inner: SessionInner::Gemma4HybridVk(hybrid),
        model_path,
        num_threads,
        vision: None,
        vision_totals: VisionTotals::default(),
        sampler: Sampler::new(temperature, top_k, top_p, seed),
        active_backend: AegonBackend::Hybrid,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
        last_token: None,
        last_hidden: Vec::new(),
        speculative_enabled,
        spec_max_k: aegon_core::spec_policy::DEFAULT_MAX_DRAFT_K,
        drafter: NgramDrafter::new(3),
        mtp_drafter: None,
        dspark_tap_layers: Vec::new(),
        dspark_paused_for_session: false,
        dspark_cpu_aux_start: 0,
        dspark_cpu_aux_buf: Vec::new(),
        mtp_kv_slots: MtpKvSlots::default(),
        mtp_commit_tokens: Vec::with_capacity(4),
        mtp_commit_hiddens: Vec::new(),
        qwen_pending_tokens: Vec::new(),
        qwen_pending_hiddens: Vec::new(),
        spec_policy: AdaptiveSpecPolicy::new(),
        spec_stats: AegonSpecStats::default(),
        pending_tokens: VecDeque::with_capacity(8),
        draft_buf: Vec::with_capacity(4),
        draft_conf_buf: Vec::with_capacity(4),
        verify_batch_buf: Vec::with_capacity(4),
        verify_logits_buf: Vec::new(),
        verify_ids_buf: Vec::with_capacity(4),
        test_hooks: None,
        test_step_idx: 0,
    }))
}

/// Rust-only test helper: wrap a GPU-visible `HybridSession<Qwen35VulkanSession, Qwen35VulkanSession>`
/// in an `AegonSession` so host tests exercise the full `aegon_prefill`/`aegon_decode_step`/MTP pipeline
/// through `HybridSession` without Hexagon hardware.
pub fn session_create_hybrid_vk_qwen35(
    model_path: PathBuf,
    hybrid: HybridSession<Qwen35VulkanSession, Qwen35VulkanSession>,
    num_threads: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    speculative_enabled: bool,
) -> *mut AegonSession {
    Box::into_raw(Box::new(AegonSession {
        inner: SessionInner::Qwen35HybridVk(hybrid),
        model_path,
        num_threads,
        vision: None,
        vision_totals: VisionTotals::default(),
        sampler: Sampler::new(temperature, top_k, top_p, seed),
        active_backend: AegonBackend::Hybrid,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
        last_token: None,
        last_hidden: Vec::new(),
        speculative_enabled,
        spec_max_k: aegon_core::spec_policy::DEFAULT_MAX_DRAFT_K,
        drafter: NgramDrafter::new(3),
        mtp_drafter: None,
        dspark_tap_layers: Vec::new(),
        dspark_paused_for_session: false,
        dspark_cpu_aux_start: 0,
        dspark_cpu_aux_buf: Vec::new(),
        mtp_kv_slots: MtpKvSlots::default(),
        mtp_commit_tokens: Vec::with_capacity(4),
        mtp_commit_hiddens: Vec::new(),
        qwen_pending_tokens: Vec::new(),
        qwen_pending_hiddens: Vec::new(),
        spec_policy: AdaptiveSpecPolicy::new(),
        spec_stats: AegonSpecStats::default(),
        pending_tokens: VecDeque::with_capacity(8),
        draft_buf: Vec::with_capacity(4),
        draft_conf_buf: Vec::with_capacity(4),
        verify_batch_buf: Vec::with_capacity(4),
        verify_logits_buf: Vec::new(),
        verify_ids_buf: Vec::with_capacity(4),
        test_hooks: None,
        test_step_idx: 0,
    }))
}

#[cfg(test)]
mod abi_tests {
    use super::*;

    #[test]
    fn opts_struct_c_abi_layout_64bit() {
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(std::mem::size_of::<AegonEngineOpts>(), 32);
            assert_eq!(std::mem::align_of::<AegonEngineOpts>(), 8);
            assert_eq!(std::mem::offset_of!(AegonEngineOpts, backend), 0);
            assert_eq!(std::mem::offset_of!(AegonEngineOpts, num_threads), 4);
            assert_eq!(std::mem::offset_of!(AegonEngineOpts, dsp_lib_dir), 8);
            assert_eq!(std::mem::offset_of!(AegonEngineOpts, vk_cache_path), 16);
            assert_eq!(std::mem::offset_of!(AegonEngineOpts, max_context_len), 24);
            assert_eq!(std::mem::offset_of!(AegonEngineOpts, speculative_mode), 28);

            assert_eq!(std::mem::size_of::<AegonSessionOpts>(), 32);
            assert_eq!(std::mem::align_of::<AegonSessionOpts>(), 8);
            assert_eq!(std::mem::offset_of!(AegonSessionOpts, max_context_len), 0);
            assert_eq!(std::mem::offset_of!(AegonSessionOpts, temperature), 4);
            assert_eq!(std::mem::offset_of!(AegonSessionOpts, top_p), 8);
            assert_eq!(std::mem::offset_of!(AegonSessionOpts, top_k), 12);
            assert_eq!(std::mem::offset_of!(AegonSessionOpts, seed), 16);
            assert_eq!(std::mem::offset_of!(AegonSessionOpts, speculative_mode), 24);
        }
        assert_eq!(AegonSpeculativeMode::Default as u32, 0);
        assert_eq!(AegonSpeculativeMode::On as u32, 1);
        assert_eq!(AegonSpeculativeMode::Off as u32, 2);
    }

    #[test]
    fn engine_create_accepts_hybrid_backend_and_explicit_options() {
        let c_cache = CString::new("/tmp/aegon_explicit_vk_cache.bin").unwrap();
        let opts = AegonEngineOpts {
            backend: AegonBackend::Hybrid,
            num_threads: 4,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: c_cache.as_ptr(),
            max_context_len: 4096,
            speculative_mode: AegonSpeculativeMode::Off as u32,
        };
        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let st = unsafe { aegon_engine_create(&opts, &mut engine) };
        assert_eq!(st, AegonStatus::Ok);
        assert!(!engine.is_null());
        assert_eq!(AegonBackend::Hybrid as i32, 4);
        unsafe {
            assert_eq!(
                (*engine).vk_cache_path.as_deref(),
                Some(Path::new("/tmp/aegon_explicit_vk_cache.bin"))
            );
            assert_eq!((*engine).max_context_len, 4096);
            assert!(!(*engine).speculative_enabled);
            aegon_engine_destroy(engine);
        }

        // Invalid speculative_mode rejected cleanly.
        for bad_spec in [3u32, 99, u32::MAX] {
            let bad_opts = AegonEngineOpts {
                backend: AegonBackend::Cpu,
                num_threads: 1,
                dsp_lib_dir: std::ptr::null(),
                vk_cache_path: std::ptr::null(),
                max_context_len: 0,
                speculative_mode: bad_spec,
            };
            let mut eng: *mut AegonEngine = std::ptr::null_mut();
            let st = unsafe { aegon_engine_create(&bad_opts, &mut eng) };
            assert_eq!(st, AegonStatus::ErrInvalidArg, "bad_spec={bad_spec}");
            assert!(eng.is_null());
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_pack_file(
    input_gguf_path: *const c_char,
    output_aegon_path: *const c_char,
    profile: c_int,
    cb: AegonPackProgressCb,
    user_data: *mut c_void,
) -> AegonStatus {
    ffi_status_guard("aegon_pack_file", AegonStatus::ErrFormat, || unsafe {
        aegon_pack_file_with_vision(
            input_gguf_path,
            std::ptr::null(),
            output_aegon_path,
            profile,
            cb,
            user_data,
        )
    })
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
pub unsafe extern "C" fn aegon_trim_memory(level: i32) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        aegon_core::moe_ram_tier::trim_all_ram_tiers(level)
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_pack_file_with_vision(
    input_gguf_path: *const c_char,
    vision_gguf_path: *const c_char,
    output_aegon_path: *const c_char,
    profile: c_int,
    cb: AegonPackProgressCb,
    user_data: *mut c_void,
) -> AegonStatus {
    ffi_status_guard("aegon_pack_file_with_vision", AegonStatus::ErrFormat, || {
        let profile = match AegonPackProfile::try_from(profile) {
            Ok(p) => p,
            Err(()) => {
                set_last_error(format!("invalid pack profile enum value: {profile}"));
                return AegonStatus::ErrInvalidArg;
            }
        };
        if input_gguf_path.is_null() || output_aegon_path.is_null() {
            set_last_error("null path argument to aegon_pack_file");
            return AegonStatus::ErrInvalidArg;
        }
        let in_path = unsafe { path_arg(input_gguf_path) };
        let out_path = unsafe { path_arg(output_aegon_path) };
        let vision_path =
            (!vision_gguf_path.is_null()).then(|| unsafe { path_arg(vision_gguf_path) });
        if [Some(&in_path), Some(&out_path), vision_path.as_ref()]
            .into_iter()
            .flatten()
            .any(|p| p.as_os_str().is_empty())
        {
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

        match pack_file_with_vision(
            &in_path,
            vision_path.as_deref(),
            &out_path,
            &opts,
            &mut progress_cb,
        ) {
            Ok(_summary) => AegonStatus::Ok,
            Err(err) => {
                set_last_error(err.to_string());
                match err {
                    PackError::Cancelled => AegonStatus::ErrCancelled,
                    PackError::InvalidArg(_) => AegonStatus::ErrInvalidArg,
                    PackError::Io(_) => AegonStatus::ErrIo,
                    PackError::Format(_) => AegonStatus::ErrFormat,
                }
            }
        }
    })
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
                AegonPackProfile::Q3M as c_int,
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
                AegonPackProfile::Q4 as c_int,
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
                AegonPackProfile::Q3S as c_int,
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
                AegonPackProfile::Q4 as c_int,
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
                AegonPackProfile::Q4 as c_int,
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
                AegonPackProfile::Q4 as c_int,
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(st_fmt, AegonStatus::ErrFormat);

        let _ = std::fs::remove_file(&bad_file);
        let _ = std::fs::remove_file(&gguf);
    }

    #[test]
    fn parse_spec_max_k_defaults_and_clamps() {
        assert_eq!(parse_spec_max_k_str(None), 3);
        assert_eq!(parse_spec_max_k_str(Some("")), 3);
        assert_eq!(parse_spec_max_k_str(Some("bad")), 3);
        assert_eq!(parse_spec_max_k_str(Some("0")), 1);
        assert_eq!(parse_spec_max_k_str(Some("1")), 1);
        assert_eq!(parse_spec_max_k_str(Some("3")), 3);
        assert_eq!(parse_spec_max_k_str(Some("7")), 7);
        assert_eq!(parse_spec_max_k_str(Some("99")), 7);
    }

    #[test]
    fn speculative_room_step_down_respects_verify_cap_and_context_edge() {
        // Verify cap = 3 (K <= 2): must step down from max_k=3 and max_k=7 to 2, never 0.
        assert_eq!(speculative_room_step_down(128, 10, 3, |b| b <= 3), 2);
        assert_eq!(speculative_room_step_down(128, 10, 7, |b| b <= 3), 2);
        // Verify cap = 8 (DSpark K=7): honors max_k=7 instead of clipping to 3.
        assert_eq!(speculative_room_step_down(128, 10, 7, |b| b <= 8), 7);
        // Verify cap = 2 (K=1): steps down to 1.
        assert_eq!(speculative_room_step_down(128, 10, 7, |b| b <= 2), 1);
        // Verify cap = 1 (no speculation): returns 0.
        assert_eq!(speculative_room_step_down(128, 10, 3, |b| b <= 1), 0);
        // Near max_ctx: clamps to max_ctx - (pos + 1).
        assert_eq!(speculative_room_step_down(128, 125, 7, |b| b <= 8), 2);
        assert_eq!(speculative_room_step_down(128, 127, 7, |b| b <= 8), 0);
    }

    #[test]
    fn parse_mtp_device_pref_accepts_cpu_gpu_npu_and_auto() {
        assert_eq!(parse_mtp_device_pref(None), MtpDevicePref::Auto);
        assert_eq!(parse_mtp_device_pref(Some("")), MtpDevicePref::Auto);
        assert_eq!(parse_mtp_device_pref(Some("   ")), MtpDevicePref::Auto);
        assert_eq!(parse_mtp_device_pref(Some("cpu")), MtpDevicePref::Cpu);
        assert_eq!(parse_mtp_device_pref(Some("CPU")), MtpDevicePref::Cpu);
        assert_eq!(parse_mtp_device_pref(Some("gpu")), MtpDevicePref::Gpu);
        assert_eq!(parse_mtp_device_pref(Some("Gpu")), MtpDevicePref::Gpu);
        assert_eq!(parse_mtp_device_pref(Some("npu")), MtpDevicePref::Npu);
        assert_eq!(parse_mtp_device_pref(Some(" NPU ")), MtpDevicePref::Npu);
        assert_eq!(parse_mtp_device_pref(Some("bogus")), MtpDevicePref::Cpu);
    }

    #[test]
    fn dspark_abi_spec_parity_followup_rollback_and_reset() {
        use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
        use aegon_core::format::{AegonWriter, ArchId, DType};

        let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 32, 3);
        let layer_kinds = vec![
            DenseLayerKind::ShortConv,
            DenseLayerKind::FullAttn,
            DenseLayerKind::ShortConv,
            DenseLayerKind::FullAttn,
        ];
        let target_cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            num_hidden_layers: layer_kinds.len(),
            num_attention_heads: nh,
            num_key_value_heads: nkv,
            head_dim: hd,
            rotary_dim: hd,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![0],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: true,
            gated_attention: false,
            qk_norm: true,
            attention_scale: 1.0 / (hd as f32).sqrt(),
            moe: None,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: layer_kinds.clone(),
                conv_kernel: conv_k,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        };

        let mut seed = 0xAB10_D59Au64;
        let mut nf = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.3
        };
        let mut mk_f32_bytes = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| nf().to_le_bytes()).collect()
        };
        let ones_bytes = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
        };

        let dummy_tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 1,
            eos_id: 0,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
        };
        let target_path = tmp_file("dspark_target.aegon");
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut wr = AegonWriter::create(
            &target_path,
            ArchId::GqaDense,
            &target_cfg.to_json_bytes(),
            &dummy_tok.to_bytes(),
        )
        .unwrap();
        wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &mk_f32_bytes(vocab * hs)).unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        for (l, &k) in layer_kinds.iter().enumerate() {
            wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
            if k == DenseLayerKind::ShortConv {
                wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::F32, &[(3 * hs) as u64, hs as u64], &mk_f32_bytes(3 * hs * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::F32, &[hs as u64, hs as u64], &mk_f32_bytes(hs * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &mk_f32_bytes(hs * conv_k)).unwrap();
            } else {
                wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::F32, &[q_dim as u64, hs as u64], &mk_f32_bytes(q_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_bytes(kv_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_bytes(kv_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &mk_f32_bytes(hs * q_dim)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
            }
            wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_bytes(inter * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_bytes(inter * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::F32, &[hs as u64, inter as u64], &mk_f32_bytes(hs * inter)).unwrap();
        }
        wr.finish().unwrap();

        // Build matching synthetic DSpark directory
        let draft_dir = tmp_file("dspark_draft_dir");
        let bad_dir = tmp_file("dspark_bad_dir");
        std::fs::create_dir_all(&draft_dir).unwrap();
        std::fs::create_dir_all(&bad_dir).unwrap();

        let rank = 32usize;
        let d_cfg_json = format!(
            "{{\"architectures\":[\"Lfm2DSparkDraftModel\"],\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":1e-5,\"vocab_size\":{vocab},\"rope_theta\":10000.0,\"block_size\":7,\"dflash_config\":{{\"mask_token_id\":31,\"target_layer_ids\":[0,2,3],\"num_target_layers\":4}},\"markov_rank\":{rank},\"rope_is_neox_style\":false,\"enable_confidence_head\":true,\"markov_head_type\":\"vanilla\"}}"
        );
        std::fs::write(draft_dir.join("config.json"), &d_cfg_json).unwrap();
        let bad_cfg_json = d_cfg_json.replace("\"num_target_layers\":4", "\"num_target_layers\":99");
        std::fs::write(bad_dir.join("config.json"), &bad_cfg_json).unwrap();

        let aux_dim = 3 * hs;
        let mut st_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            ("fc.weight".into(), vec![hs, aux_dim], mk_f32_bytes(hs * aux_dim)),
            ("hidden_norm.weight".into(), vec![hs], ones_bytes(hs)),
            ("norm.weight".into(), vec![hs], ones_bytes(hs)),
            ("markov_head.markov_w1.weight".into(), vec![vocab, rank], mk_f32_bytes(vocab * rank)),
            ("markov_head.markov_w2.weight".into(), vec![vocab, rank], mk_f32_bytes(vocab * rank)),
            ("confidence_head.proj.weight".into(), vec![1, hs + rank], mk_f32_bytes(hs + rank)),
            ("confidence_head.proj.bias".into(), vec![1], 0.5f32.to_le_bytes().to_vec()),
        ];
        for l in 0..2 {
            st_tensors.push((format!("layers.{l}.input_layernorm.weight"), vec![hs], ones_bytes(hs)));
            st_tensors.push((format!("layers.{l}.post_attention_layernorm.weight"), vec![hs], ones_bytes(hs)));
            st_tensors.push((format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, hs], mk_f32_bytes(q_dim * hs)));
            st_tensors.push((format!("layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)));
            st_tensors.push((format!("layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)));
            st_tensors.push((format!("layers.{l}.self_attn.o_proj.weight"), vec![hs, q_dim], mk_f32_bytes(hs * q_dim)));
            st_tensors.push((format!("layers.{l}.self_attn.q_norm.weight"), vec![hd], ones_bytes(hd)));
            st_tensors.push((format!("layers.{l}.self_attn.k_norm.weight"), vec![hd], ones_bytes(hd)));
            st_tensors.push((format!("layers.{l}.mlp.gate_proj.weight"), vec![inter, hs], mk_f32_bytes(inter * hs)));
            st_tensors.push((format!("layers.{l}.mlp.up_proj.weight"), vec![inter, hs], mk_f32_bytes(inter * hs)));
            st_tensors.push((format!("layers.{l}.mlp.down_proj.weight"), vec![hs, inter], mk_f32_bytes(hs * inter)));
        }
        let mut hdr_entries = Vec::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &st_tensors {
            let s = payload.len();
            payload.extend_from_slice(data);
            let e = payload.len();
            let ss = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            hdr_entries.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{ss}],\"data_offsets\":[{s},{e}]}}"));
        }
        let hdr = format!("{{{}}}", hdr_entries.join(","));
        let mut st_bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
        st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(hdr.as_bytes());
        st_bytes.extend_from_slice(&payload);
        std::fs::write(draft_dir.join("model.safetensors"), &st_bytes).unwrap();
        std::fs::write(bad_dir.join("model.safetensors"), &st_bytes).unwrap();

        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let opts = AegonEngineOpts {
            backend: AegonBackend::Cpu,
            num_threads: 2,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: AegonSpeculativeMode::Default as u32,
        };
        assert_eq!(unsafe { aegon_engine_create(&opts, &mut engine) }, AegonStatus::Ok);

        let mut model: *mut AegonModel = std::ptr::null_mut();
        let c_target = CString::new(target_path.to_string_lossy().as_ref()).unwrap();
        assert_eq!(
            unsafe { aegon_model_load(engine, c_target.as_ptr(), &mut model) },
            AegonStatus::Ok
        );

        let s_opts = AegonSessionOpts {
            max_context_len: 128,
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 42,
            speculative_mode: AegonSpeculativeMode::Default as u32,
        };
        let mut base_s: *mut AegonSession = std::ptr::null_mut();
        let mut spec_s: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(model, &s_opts, &mut base_s) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_create(model, &s_opts, &mut spec_s) }, AegonStatus::Ok);
        unsafe { (*base_s).speculative_enabled = false };
        unsafe { (*spec_s).speculative_enabled = true };

        // 1. Mismatched DSpark target must fail clearly
        let c_bad = CString::new(bad_dir.to_string_lossy().as_ref()).unwrap();
        assert_eq!(
            unsafe { aegon_session_set_draft_model(spec_s, c_bad.as_ptr()) },
            AegonStatus::ErrFormat
        );

        // 2. Valid DSpark dir attaches with max_k=7 and FixedPass cost model
        let c_draft = CString::new(draft_dir.to_string_lossy().as_ref()).unwrap();
        assert_eq!(
            unsafe { aegon_session_set_draft_model(spec_s, c_draft.as_ptr()) },
            AegonStatus::Ok
        );
        unsafe {
            assert_eq!((*spec_s).spec_max_k, 7);
            assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::FixedPass);
            // Force K=7, 5, 3 and inject corruptions at pos 0 (full reject), pos 2 (partial reject), and None
            (*spec_s).test_hooks = Some(SpecTestHooks {
                disable_ngram: true,
                forced_k_pattern: vec![7, 5, 3],
                corrupt_pos_pattern: vec![Some(0), Some(2), None],
            });
        }

        let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
            assert_eq!(
                unsafe { aegon_prefill(s, prompt.as_ptr(), prompt.len()) },
                AegonStatus::Ok
            );
            let mut out = Vec::with_capacity(steps);
            for _ in 0..steps {
                let mut tok = -1i32;
                assert_eq!(unsafe { aegon_decode_step(s, &mut tok) }, AegonStatus::Ok);
                out.push(tok);
            }
            out
        };

        let p1 = [1i32, 2, 3, 4, 5, 6, 7, 8];
        let p2 = [9i32, 10, 11, 12];
        let b1 = run_turn(base_s, &p1, 20);
        let s1 = run_turn(spec_s, &p1, 20);
        assert_eq!(b1, s1, "Turn 1 SPEC on != SPEC off");
        let b2 = run_turn(base_s, &p2, 16);
        let s2 = run_turn(spec_s, &p2, 16);
        assert_eq!(b2, s2, "Follow-up turn SPEC on != SPEC off");

        let mut stats = AegonSpecStats::default();
        assert_eq!(unsafe { aegon_session_get_spec_stats(spec_s, &mut stats) }, AegonStatus::Ok);
        assert!(stats.mtp_rounds >= 3, "expected DSpark verify rounds, got {stats:?}");

        // 3. Reset and rerun Turn 1 -> must match Turn 1 bit-for-bit
        unsafe {
            aegon_session_reset(base_s);
            aegon_session_reset(spec_s);
        }
        let b1_after = run_turn(base_s, &p1, 20);
        let s1_after = run_turn(spec_s, &p1, 20);
        assert_eq!(b1, b1_after);
        assert_eq!(b1, s1_after, "Post-reset Turn 1 SPEC on != SPEC off");

        // 4. Detach draft model restores PerToken and clears aux layers
        unsafe {
            aegon_session_reset(spec_s);
            assert_eq!(aegon_session_set_draft_model(spec_s, std::ptr::null()), AegonStatus::Ok);
            assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::PerToken);
            assert_eq!((*spec_s).spec_max_k, 3);
        }

        unsafe {
            aegon_session_destroy(base_s);
            aegon_session_destroy(spec_s);
            aegon_model_free(model);
            aegon_engine_destroy(engine);
        }
        let _ = std::fs::remove_file(&target_path);
        let _ = std::fs::remove_dir_all(&draft_dir);
        let _ = std::fs::remove_dir_all(&bad_dir);
    }

    #[test]
    fn aegon_trim_memory_drops_registered_t2_chunks() {
        use aegon_core::moe_cache::ExpertKey;
        use aegon_core::moe_ram_tier::{MoeRamTier, RamTierConfig, TRIM_LEVEL_BACKGROUND};

        let mut cfg = RamTierConfig::new(2, 16, 4096, 32 * 4096);
        cfg.chunk_bytes = 8 * 4096;
        cfg.reserve_bytes = 0;
        cfg.register_global = true;
        let t2 = MoeRamTier::new(cfg);

        assert!(t2.demote(ExpertKey::new(0, 1), &vec![0x42u8; 4096], 2));
        assert_eq!(t2.chunks_resident(), 1);
        let expected_bytes = t2.bytes_resident();
        assert!(expected_bytes > 0);

        let freed = unsafe { aegon_trim_memory(TRIM_LEVEL_BACKGROUND) };
        assert!(freed >= expected_bytes);
        assert_eq!(t2.chunks_resident(), 0);
        assert_eq!(t2.bytes_resident(), 0);
    }

    fn build_tiny_qwen35_vision_aegon(path: &Path) {
        use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
        use aegon_core::format::{AegonWriter, ArchId, DType};
        use aegon_core::vision_model::{VisionArch, VisionConfig};

        let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 32, 3);
        let layer_kinds = vec![DenseLayerKind::ShortConv, DenseLayerKind::FullAttn];
        let target_cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            num_hidden_layers: layer_kinds.len(),
            num_attention_heads: nh,
            num_key_value_heads: nkv,
            head_dim: hd,
            rotary_dim: hd,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![0],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: true,
            gated_attention: false,
            qk_norm: true,
            attention_scale: 1.0 / (hd as f32).sqrt(),
            moe: None,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: layer_kinds.clone(),
                conv_kernel: conv_k,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        };
        let vcfg = VisionConfig {
            arch: VisionArch::Qwen35,
            hidden_size: 4,
            intermediate_size: 4,
            num_layers: 1,
            num_heads: 1,
            patch_size: 2,
            merge: 2,
            out_dim: hs,
            norm_eps: 1e-5,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            min_tokens: 1,
            max_tokens: 16,
        };
        // Inject "vision" key into the config JSON object.
        let base_json = String::from_utf8(target_cfg.to_json_bytes()).unwrap();
        let trimmed = base_json.trim_end();
        let cfg_with_vision = format!(
            "{},\"vision\":{}}}",
            &trimmed[..trimmed.len() - 1],
            vcfg.to_json()
        );

        let mut vocab_vec: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        vocab_vec[2] = "<|vision_start|>".to_string();
        vocab_vec[3] = "<|vision_end|>".to_string();
        let token_to_id: std::collections::HashMap<String, u32> = vocab_vec
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let dummy_tok = AegonTokenizer {
            vocab: vocab_vec,
            token_to_id,
            merges: std::collections::HashMap::new(),
            special_tokens: vec![
                ("<|vision_start|>".to_string(), 2),
                ("<|vision_end|>".to_string(), 3),
            ],
            byte_tokens: [0; 256],
            bos_id: 1,
            eos_id: 0,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
        };

        let zeros = |n: usize| -> Vec<u8> { vec![0u8; n * 4] };
        let ones = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
        };
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut wr = AegonWriter::create(
            path,
            ArchId::GqaDense,
            cfg_with_vision.as_bytes(),
            &dummy_tok.to_bytes(),
        )
        .unwrap();
        wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &zeros(vocab * hs)).unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones(hs)).unwrap();
        for (l, &k) in layer_kinds.iter().enumerate() {
            wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones(hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones(hs)).unwrap();
            if k == DenseLayerKind::ShortConv {
                wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::F32, &[(3 * hs) as u64, hs as u64], &zeros(3 * hs * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::F32, &[hs as u64, hs as u64], &zeros(hs * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &zeros(hs * conv_k)).unwrap();
            } else {
                wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::F32, &[q_dim as u64, hs as u64], &zeros(q_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &zeros(kv_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &zeros(kv_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &zeros(hs * q_dim)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones(hd)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones(hd)).unwrap();
            }
            wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::F32, &[inter as u64, hs as u64], &zeros(inter * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::F32, &[inter as u64, hs as u64], &zeros(inter * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::F32, &[hs as u64, inter as u64], &zeros(hs * inter)).unwrap();
        }
        // Vision tensors (1 ViT layer, patch=2, merge=2, h=4, out_dim=hs).
        let (vh, vff, vp, merge_dim) = (4usize, 4usize, 2usize, 16usize);
        wr.add_tensor("v.patch_embd.weight", DType::F32, &[vp as u64, vp as u64, 3, vh as u64], &zeros(vp * vp * 3 * vh)).unwrap();
        wr.add_tensor("v.patch_embd.weight.1", DType::F32, &[vp as u64, vp as u64, 3, vh as u64], &zeros(vp * vp * 3 * vh)).unwrap();
        wr.add_tensor("v.patch_embd.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
        wr.add_tensor("v.position_embd.weight", DType::F32, &[vh as u64, 16], &zeros(vh * 16)).unwrap();
        wr.add_tensor("v.blk.0.ln1.weight", DType::F32, &[vh as u64], &ones(vh)).unwrap();
        wr.add_tensor("v.blk.0.ln1.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
        wr.add_tensor("v.blk.0.attn_qkv.weight", DType::F32, &[vh as u64, (3 * vh) as u64], &zeros(3 * vh * vh)).unwrap();
        wr.add_tensor("v.blk.0.attn_qkv.bias", DType::F32, &[(3 * vh) as u64], &zeros(3 * vh)).unwrap();
        wr.add_tensor("v.blk.0.attn_out.weight", DType::F32, &[vh as u64, vh as u64], &zeros(vh * vh)).unwrap();
        wr.add_tensor("v.blk.0.attn_out.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
        wr.add_tensor("v.blk.0.ln2.weight", DType::F32, &[vh as u64], &ones(vh)).unwrap();
        wr.add_tensor("v.blk.0.ln2.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
        wr.add_tensor("v.blk.0.ffn_up.weight", DType::F32, &[vh as u64, vff as u64], &zeros(vh * vff)).unwrap();
        wr.add_tensor("v.blk.0.ffn_up.bias", DType::F32, &[vff as u64], &zeros(vff)).unwrap();
        wr.add_tensor("v.blk.0.ffn_down.weight", DType::F32, &[vff as u64, vh as u64], &zeros(vff * vh)).unwrap();
        wr.add_tensor("v.blk.0.ffn_down.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
        wr.add_tensor("v.post_ln.weight", DType::F32, &[vh as u64], &ones(vh)).unwrap();
        wr.add_tensor("v.post_ln.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
        wr.add_tensor("mm.0.weight", DType::F32, &[merge_dim as u64, merge_dim as u64], &zeros(merge_dim * merge_dim)).unwrap();
        wr.add_tensor("mm.0.bias", DType::F32, &[merge_dim as u64], &zeros(merge_dim)).unwrap();
        wr.add_tensor("mm.2.weight", DType::F32, &[merge_dim as u64, hs as u64], &zeros(merge_dim * hs)).unwrap();
        wr.add_tensor("mm.2.bias", DType::F32, &[hs as u64], &zeros(hs)).unwrap();
        wr.finish().unwrap();
    }

    #[test]
    fn staged_hybrid_reports_no_vision_and_rejects_multimodal_before_encoding() {
        let path = tmp_file("staged_vision_gate.aegon");
        build_tiny_qwen35_vision_aegon(&path);

        let ws = WeightSource::open(&path).unwrap();
        let vw = VisionWeights::from_model(&ws).unwrap().expect("embedded vision weights");
        let staged_model = Qwen35StagedHybridModel::load_qwen35(ws, String::new(), 64).unwrap();
        let model_inner = ModelInner::Qwen35StagedHybrid(Arc::new(staged_model));
        assert!(!model_inner.supports_vision());

        // Mirror aegon_model_load gating: vision must be None for staged hybrid.
        let vision_for_model = if model_inner.supports_vision() {
            Some(Arc::new(VisionRuntime::new(vw.clone(), model_inner.vision_device(), 1, None)))
        } else {
            None
        };
        let aegon_model = AegonModel {
            inner: model_inner,
            model_path: path.clone(),
            vision: vision_for_model,
            num_threads: 1,
            active_backend: AegonBackend::Hybrid,
            loaded_max_ctx: Some(64),
            speculative_enabled: true,
        };
        assert_eq!(unsafe { aegon_model_has_vision(&aegon_model) }, 0);

        // Even if a non-span session had a VisionRuntime attached, prefill must fail before encoding.
        let mut s_ptr: *mut AegonSession = std::ptr::null_mut();
        let s_opts = AegonSessionOpts { max_context_len: 64, temperature: 0.0, top_p: 1.0, top_k: 1, seed: 1, speculative_mode: 0 };
        assert_eq!(
            unsafe { aegon_session_create(&aegon_model as *const AegonModel as *mut AegonModel, &s_opts, &mut s_ptr) },
            AegonStatus::Ok
        );
        let rt = Arc::new(VisionRuntime::new(vw, VisionDevice::Cpu, 1, None));
        unsafe { (*s_ptr).vision = Some(Arc::clone(&rt)) };

        let prompt = format!("t4{}t5", aegon_core::vision::IMAGE_MARKER);
        let rgb = vec![100u8; 8 * 8 * 3];
        let img = AegonImage { rgb: rgb.as_ptr(), width: 8, height: 8, stride: 0, max_tokens: 8 };
        let st = unsafe {
            aegon_session_prefill_multimodal(
                s_ptr,
                prompt.as_ptr().cast(),
                prompt.len(),
                &img,
                1,
            )
        };
        assert_eq!(st, AegonStatus::ErrInvalidArg);
        assert!(!rt.is_loaded(), "encoder must not be loaded/run on non-span backend");
        let mut vs = AegonVisionStats {
            images: 99,
            image_tokens: 99,
            encode_ms: 99.0,
            load_ms: 99.0,
            encoder_backend: AegonBackend::Vulkan,
        };
        assert_eq!(unsafe { aegon_session_get_vision_stats(s_ptr, &mut vs) }, AegonStatus::Ok);
        assert_eq!(vs.images, 0);
        assert_eq!(vs.image_tokens, 0);
        assert_eq!(vs.encode_ms, 0.0);
        assert_eq!(vs.load_ms, 0.0);

        unsafe { aegon_session_destroy(s_ptr) };
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn multimodal_prefill_error_does_not_count_vision_encode_stats_but_keeps_load_ms() {
        let path = tmp_file("vision_stats_commit.aegon");
        build_tiny_qwen35_vision_aegon(&path);

        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let e_opts = AegonEngineOpts { backend: AegonBackend::Cpu, num_threads: 1, dsp_lib_dir: std::ptr::null(), vk_cache_path: std::ptr::null(), max_context_len: 0, speculative_mode: 0 };
        assert_eq!(unsafe { aegon_engine_create(&e_opts, &mut engine) }, AegonStatus::Ok);
        let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();
        let mut model: *mut AegonModel = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_model_has_vision(model) }, 1);

        // Tiny max_context_len = 4 so the 8x8 image (4..=9 tokens + boundary tokens) fails run_prefill with ErrContextFull.
        let small_opts = AegonSessionOpts { max_context_len: 4, temperature: 0.0, top_p: 1.0, top_k: 1, seed: 1, speculative_mode: 0 };
        let mut small_sess: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(model, &small_opts, &mut small_sess) }, AegonStatus::Ok);

        let prompt = format!("t4{}t5", aegon_core::vision::IMAGE_MARKER);
        let rgb = vec![128u8; 8 * 8 * 3];
        let img = AegonImage { rgb: rgb.as_ptr(), width: 8, height: 8, stride: 0, max_tokens: 8 };
        let st = unsafe {
            aegon_session_prefill_multimodal(
                small_sess,
                prompt.as_ptr().cast(),
                prompt.len(),
                &img,
                1,
            )
        };
        assert_eq!(st, AegonStatus::ErrContextFull);
        let mut vs = AegonVisionStats {
            images: 99,
            image_tokens: 99,
            encode_ms: 99.0,
            load_ms: -1.0,
            encoder_backend: AegonBackend::Vulkan,
        };
        assert_eq!(unsafe { aegon_session_get_vision_stats(small_sess, &mut vs) }, AegonStatus::Ok);
        assert_eq!(vs.images, 0, "failed prefill must not increment vision images");
        assert_eq!(vs.image_tokens, 0, "failed prefill must not increment image_tokens");
        assert_eq!(vs.encode_ms, 0.0, "failed prefill must not add encode_ms");
        assert!(vs.load_ms >= 0.0, "load_ms must be preserved");
        assert!(
            unsafe { (*model).vision.as_ref().unwrap().is_loaded() },
            "encoder must remain cached after failed prefill"
        );

        // Larger session succeeds and reuses the already-loaded encoder (load_ms == 0).
        let ok_opts = AegonSessionOpts { max_context_len: 64, temperature: 0.0, top_p: 1.0, top_k: 1, seed: 1, speculative_mode: 0 };
        let mut ok_sess: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(model, &ok_opts, &mut ok_sess) }, AegonStatus::Ok);
        let st2 = unsafe {
            aegon_session_prefill_multimodal(
                ok_sess,
                prompt.as_ptr().cast(),
                prompt.len(),
                &img,
                1,
            )
        };
        assert_eq!(st2, AegonStatus::Ok);
        let mut vs2 = AegonVisionStats {
            images: 0,
            image_tokens: 0,
            encode_ms: 0.0,
            load_ms: -1.0,
            encoder_backend: AegonBackend::Vulkan,
        };
        assert_eq!(unsafe { aegon_session_get_vision_stats(ok_sess, &mut vs2) }, AegonStatus::Ok);
        assert_eq!(vs2.images, 1);
        assert!(vs2.image_tokens > 0);
        assert!(vs2.encode_ms >= 0.0);
        assert_eq!(vs2.load_ms, 0.0, "cached encoder must not reload");
        assert_eq!(vs2.encoder_backend, AegonBackend::Cpu);

        unsafe {
            aegon_session_destroy(small_sess);
            aegon_session_destroy(ok_sess);
            aegon_model_free(model);
            aegon_engine_destroy(engine);
        }
        let _ = std::fs::remove_file(&path);
    }

    struct SyntheticQwen35DraftFixture {
        target_path: PathBuf,
        dspark_dir: PathBuf,
        qwen_mtp_dir: PathBuf,
        invalid_non_dspark_dir: PathBuf,
        missing_weights_mtp_dir: PathBuf,
    }

    impl Drop for SyntheticQwen35DraftFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.target_path);
            let _ = std::fs::remove_dir_all(&self.dspark_dir);
            let _ = std::fs::remove_dir_all(&self.qwen_mtp_dir);
            let _ = std::fs::remove_dir_all(&self.invalid_non_dspark_dir);
            let _ = std::fs::remove_dir_all(&self.missing_weights_mtp_dir);
        }
    }

    impl SyntheticQwen35DraftFixture {
        fn build(tag: &str) -> Self {
            use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
            use aegon_core::format::{AegonWriter, ArchId, DType};

            let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 32, 3);
            let layer_kinds = vec![
                DenseLayerKind::ShortConv,
                DenseLayerKind::FullAttn,
                DenseLayerKind::ShortConv,
                DenseLayerKind::FullAttn,
            ];
            let target_cfg = Qwen35Config {
                vocab_size: vocab,
                hidden_size: hs,
                intermediate_size: inter,
                num_hidden_layers: layer_kinds.len(),
                num_attention_heads: nh,
                num_key_value_heads: nkv,
                head_dim: hd,
                rotary_dim: hd,
                rope_theta: 10000.0,
                rms_norm_eps: 1e-5,
                full_attention_interval: 1,
                ssm_conv_kernel: 0,
                ssm_state_size: 0,
                ssm_num_v_heads: 0,
                ssm_num_k_heads: 0,
                ssm_inner_size: 0,
                eos_token_ids: vec![0],
                mrope_sections: [0, 0, 0],
                tie_word_embeddings: true,
                gated_attention: false,
                qk_norm: true,
                attention_scale: 1.0 / (hd as f32).sqrt(),
                moe: None,
                conv_mix: Some(ConvMixConfig {
                    layer_kinds: layer_kinds.clone(),
                    conv_kernel: conv_k,
                    sandwich_norm: false,
                    head_gate: false,
                    sliding_window: 0,
                    sliding_rope_theta: 0.0,
                }),
            };

            let mut seed = 0xC401_C405u64;
            let mut nf = || -> f32 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.3
            };
            let mut mk_f32_bytes = |n: usize| -> Vec<u8> {
                (0..n).flat_map(|_| nf().to_le_bytes()).collect()
            };
            let ones_bytes = |n: usize| -> Vec<u8> {
                (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
            };
            let zeros_bytes = |n: usize| -> Vec<u8> { vec![0u8; n * 4] };

            let dummy_tok = AegonTokenizer {
                vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
                token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
                merges: std::collections::HashMap::new(),
                special_tokens: Vec::new(),
                byte_tokens: [0; 256],
                bos_id: 1,
                eos_id: 0,
                is_gpt2_byte_bpe: false,
                add_bos_default: false,
                pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
            };

            let target_path = tmp_file(&format!("{tag}_target.aegon"));
            let q_dim = nh * hd;
            let kv_dim = nkv * hd;
            let mut wr = AegonWriter::create(
                &target_path,
                ArchId::GqaDense,
                &target_cfg.to_json_bytes(),
                &dummy_tok.to_bytes(),
            )
            .unwrap();
            wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &mk_f32_bytes(vocab * hs)).unwrap();
            wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
            for (l, &k) in layer_kinds.iter().enumerate() {
                wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
                if k == DenseLayerKind::ShortConv {
                    wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::F32, &[(3 * hs) as u64, hs as u64], &mk_f32_bytes(3 * hs * hs)).unwrap();
                    wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::F32, &[hs as u64, hs as u64], &mk_f32_bytes(hs * hs)).unwrap();
                    wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &mk_f32_bytes(hs * conv_k)).unwrap();
                } else {
                    wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::F32, &[q_dim as u64, hs as u64], &mk_f32_bytes(q_dim * hs)).unwrap();
                    wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_bytes(kv_dim * hs)).unwrap();
                    wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_bytes(kv_dim * hs)).unwrap();
                    wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &mk_f32_bytes(hs * q_dim)).unwrap();
                    wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
                    wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
                }
                wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_bytes(inter * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_bytes(inter * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::F32, &[hs as u64, inter as u64], &mk_f32_bytes(hs * inter)).unwrap();
            }
            wr.finish().unwrap();

            let write_safetensors = |path: &Path, tensors: &[(String, Vec<usize>, Vec<u8>)]| {
                let mut hdr_entries = Vec::new();
                let mut payload = Vec::new();
                for (name, shape, data) in tensors {
                    let s = payload.len();
                    payload.extend_from_slice(data);
                    let e = payload.len();
                    let ss = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
                    hdr_entries.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{ss}],\"data_offsets\":[{s},{e}]}}"));
                }
                let hdr = format!("{{{}}}", hdr_entries.join(","));
                let mut bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
                bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
                bytes.extend_from_slice(hdr.as_bytes());
                bytes.extend_from_slice(&payload);
                std::fs::write(path, &bytes).unwrap();
            };

            // 1. DSpark draft dir
            let dspark_dir = tmp_file(&format!("{tag}_dspark"));
            std::fs::create_dir_all(&dspark_dir).unwrap();
            let rank = 32usize;
            let d_cfg_json = format!(
                "{{\"architectures\":[\"Lfm2DSparkDraftModel\"],\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":1e-5,\"vocab_size\":{vocab},\"rope_theta\":10000.0,\"block_size\":7,\"dflash_config\":{{\"mask_token_id\":31,\"target_layer_ids\":[0,2,3],\"num_target_layers\":4}},\"markov_rank\":{rank},\"rope_is_neox_style\":false,\"enable_confidence_head\":true,\"markov_head_type\":\"vanilla\"}}"
            );
            std::fs::write(dspark_dir.join("config.json"), &d_cfg_json).unwrap();
            let aux_dim = 3 * hs;
            let mut ds_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
                ("fc.weight".into(), vec![hs, aux_dim], mk_f32_bytes(hs * aux_dim)),
                ("hidden_norm.weight".into(), vec![hs], ones_bytes(hs)),
                ("norm.weight".into(), vec![hs], ones_bytes(hs)),
                ("markov_head.markov_w1.weight".into(), vec![vocab, rank], mk_f32_bytes(vocab * rank)),
                ("markov_head.markov_w2.weight".into(), vec![vocab, rank], mk_f32_bytes(vocab * rank)),
                ("confidence_head.proj.weight".into(), vec![1, hs + rank], mk_f32_bytes(hs + rank)),
                ("confidence_head.proj.bias".into(), vec![1], 0.5f32.to_le_bytes().to_vec()),
            ];
            for l in 0..2 {
                ds_tensors.push((format!("layers.{l}.input_layernorm.weight"), vec![hs], ones_bytes(hs)));
                ds_tensors.push((format!("layers.{l}.post_attention_layernorm.weight"), vec![hs], ones_bytes(hs)));
                ds_tensors.push((format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, hs], mk_f32_bytes(q_dim * hs)));
                ds_tensors.push((format!("layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)));
                ds_tensors.push((format!("layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)));
                ds_tensors.push((format!("layers.{l}.self_attn.o_proj.weight"), vec![hs, q_dim], mk_f32_bytes(hs * q_dim)));
                ds_tensors.push((format!("layers.{l}.self_attn.q_norm.weight"), vec![hd], ones_bytes(hd)));
                ds_tensors.push((format!("layers.{l}.self_attn.k_norm.weight"), vec![hd], ones_bytes(hd)));
                ds_tensors.push((format!("layers.{l}.mlp.gate_proj.weight"), vec![inter, hs], mk_f32_bytes(inter * hs)));
                ds_tensors.push((format!("layers.{l}.mlp.up_proj.weight"), vec![inter, hs], mk_f32_bytes(inter * hs)));
                ds_tensors.push((format!("layers.{l}.mlp.down_proj.weight"), vec![hs, inter], mk_f32_bytes(hs * inter)));
            }
            write_safetensors(&dspark_dir.join("model.safetensors"), &ds_tensors);

            // 2. Qwen3.5 MTP draft dir
            let qwen_mtp_dir = tmp_file(&format!("{tag}_qwen_mtp"));
            std::fs::create_dir_all(&qwen_mtp_dir).unwrap();
            let q_cfg_json = format!(
                "{{\"vocab_size\":{vocab},\"hidden_size\":{hs},\"intermediate_size\":{inter},\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"rope_parameters\":{{\"rope_theta\":10000.0,\"partial_rotary_factor\":1.0}},\"rms_norm_eps\":1e-5}}"
            );
            std::fs::write(qwen_mtp_dir.join("config.json"), &q_cfg_json).unwrap();
            let q_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
                ("mtp.pre_fc_norm_embedding.weight".into(), vec![hs], zeros_bytes(hs)),
                ("mtp.pre_fc_norm_hidden.weight".into(), vec![hs], zeros_bytes(hs)),
                ("mtp.fc.weight".into(), vec![hs, 2 * hs], mk_f32_bytes(hs * 2 * hs)),
                ("mtp.layers.0.input_layernorm.weight".into(), vec![hs], zeros_bytes(hs)),
                ("mtp.layers.0.self_attn.q_proj.weight".into(), vec![q_dim * 2, hs], mk_f32_bytes(q_dim * 2 * hs)),
                ("mtp.layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)),
                ("mtp.layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)),
                ("mtp.layers.0.self_attn.o_proj.weight".into(), vec![hs, q_dim], mk_f32_bytes(hs * q_dim)),
                ("mtp.layers.0.self_attn.q_norm.weight".into(), vec![hd], zeros_bytes(hd)),
                ("mtp.layers.0.self_attn.k_norm.weight".into(), vec![hd], zeros_bytes(hd)),
                ("mtp.layers.0.post_attention_layernorm.weight".into(), vec![hs], zeros_bytes(hs)),
                ("mtp.layers.0.mlp.gate_proj.weight".into(), vec![inter, hs], mk_f32_bytes(inter * hs)),
                ("mtp.layers.0.mlp.up_proj.weight".into(), vec![inter, hs], mk_f32_bytes(inter * hs)),
                ("mtp.layers.0.mlp.down_proj.weight".into(), vec![hs, inter], mk_f32_bytes(hs * inter)),
                ("mtp.norm.weight".into(), vec![hs], zeros_bytes(hs)),
            ];
            write_safetensors(&qwen_mtp_dir.join("mtp.safetensors"), &q_tensors);

            // 3. Invalid non-DSpark dir (bad config.json) & valid config missing mtp.safetensors
            let invalid_non_dspark_dir = tmp_file(&format!("{tag}_bad_mtp"));
            std::fs::create_dir_all(&invalid_non_dspark_dir).unwrap();
            std::fs::write(invalid_non_dspark_dir.join("config.json"), b"{not valid json").unwrap();

            let missing_weights_mtp_dir = tmp_file(&format!("{tag}_missing_mtp"));
            std::fs::create_dir_all(&missing_weights_mtp_dir).unwrap();
            std::fs::write(missing_weights_mtp_dir.join("config.json"), &q_cfg_json).unwrap();

            Self {
                target_path,
                dspark_dir,
                qwen_mtp_dir,
                invalid_non_dspark_dir,
                missing_weights_mtp_dir,
            }
        }
    }

    #[test]
    fn dspark_paused_for_session_allows_turn2_prefill_and_decode() {
        let fx = SyntheticQwen35DraftFixture::build("c4_01_pause");
        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let e_opts = AegonEngineOpts { backend: AegonBackend::Cpu, num_threads: 2, dsp_lib_dir: std::ptr::null(), vk_cache_path: std::ptr::null(), max_context_len: 0, speculative_mode: 0 };
        assert_eq!(unsafe { aegon_engine_create(&e_opts, &mut engine) }, AegonStatus::Ok);
        let c_target = CString::new(fx.target_path.to_string_lossy().as_ref()).unwrap();
        let mut model: *mut AegonModel = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_model_load(engine, c_target.as_ptr(), &mut model) }, AegonStatus::Ok);

        let s_opts = AegonSessionOpts { max_context_len: 128, temperature: 0.0, top_k: 1, top_p: 1.0, seed: 42, speculative_mode: 0 };
        let mut base_s: *mut AegonSession = std::ptr::null_mut();
        let mut spec_s: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(model, &s_opts, &mut base_s) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_create(model, &s_opts, &mut spec_s) }, AegonStatus::Ok);
        unsafe {
            (*base_s).speculative_enabled = false;
            (*spec_s).speculative_enabled = true;
        }
        let c_dspark = CString::new(fx.dspark_dir.to_string_lossy().as_ref()).unwrap();
        assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dspark.as_ptr()) }, AegonStatus::Ok);

        // Disable N-gram so adaptive policy runs on DSpark; feed unprofitable FixedPass observations
        // so the very next decode_step_inner organically triggers `dspark_paused_for_session = true`
        // (and calls `set_aux_hidden_layers(&[])` + `drafter.reset()`).
        unsafe {
            (*spec_s).test_hooks = Some(SpecTestHooks {
                forced_k_pattern: Vec::new(),
                disable_ngram: true,
                corrupt_pos_pattern: Vec::new(),
            });
            (*spec_s).spec_policy.record_plain(1.0);
            for _ in 0..6 {
                (*spec_s).spec_policy.record_mtp_verify(3, 10.0, 3, 10.0, 0, &[0.1, 0.1, 0.1], false);
            }
        }

        let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
            assert_eq!(
                unsafe { aegon_prefill(s, prompt.as_ptr(), prompt.len()) },
                AegonStatus::Ok,
                "prefill failed: {}",
                unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy()
            );
            let mut out = Vec::with_capacity(steps);
            for _ in 0..steps {
                let mut tok = -1i32;
                assert_eq!(unsafe { aegon_decode_step(s, &mut tok) }, AegonStatus::Ok);
                out.push(tok);
            }
            out
        };

        let p1 = [1i32, 2, 3, 4, 5, 6];
        let p2 = [7i32, 8, 9, 10];
        let b1 = run_turn(base_s, &p1, 8);
        let s1 = run_turn(spec_s, &p1, 8);
        assert_eq!(b1, s1, "Turn 1 mismatch");
        unsafe {
            assert!((*spec_s).spec_policy.is_paused(), "expected adaptive pause on Turn 1");
            assert!(
                !(*spec_s).dspark_cpu_aux_buf.is_empty(),
                "paused CPU DSpark should buffer skipped aux rows for cheap recovery"
            );
        }

        // Turn 2 prefill + decode must succeed (flushing buffered aux rows cleanly) and match bit-for-bit.
        let b2 = run_turn(base_s, &p2, 8);
        let s2 = run_turn(spec_s, &p2, 8);
        assert_eq!(b2, s2, "Turn 2 mismatch after DSpark pause");

        // Resetting clears the pause and re-enables DSpark drafting cleanly.
        unsafe {
            aegon_session_reset(base_s);
            aegon_session_reset(spec_s);
            assert!(!(*spec_s).dspark_paused_for_session);
            assert!(!(*spec_s).spec_policy.is_paused());
            assert!((*spec_s).dspark_cpu_aux_buf.is_empty());
            (*spec_s).test_hooks = Some(SpecTestHooks {
                forced_k_pattern: vec![3],
                disable_ngram: true,
                corrupt_pos_pattern: Vec::new(),
            });
        }
        let b1_post = run_turn(base_s, &p1, 8);
        let s1_post = run_turn(spec_s, &p1, 8);
        assert_eq!(b1_post, s1_post, "Post-reset Turn 1 mismatch");

        unsafe {
            aegon_session_destroy(base_s);
            aegon_session_destroy(spec_s);
            aegon_model_free(model);
            aegon_engine_destroy(engine);
        }
    }

    #[test]
    fn draft_model_detach_error_isolation_and_dspark_to_qwen35_switch() {
        let fx = SyntheticQwen35DraftFixture::build("c4_05_switch");
        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let e_opts = AegonEngineOpts { backend: AegonBackend::Cpu, num_threads: 2, dsp_lib_dir: std::ptr::null(), vk_cache_path: std::ptr::null(), max_context_len: 0, speculative_mode: 0 };
        assert_eq!(unsafe { aegon_engine_create(&e_opts, &mut engine) }, AegonStatus::Ok);
        let c_target = CString::new(fx.target_path.to_string_lossy().as_ref()).unwrap();
        let mut model: *mut AegonModel = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_model_load(engine, c_target.as_ptr(), &mut model) }, AegonStatus::Ok);

        let s_opts = AegonSessionOpts { max_context_len: 128, temperature: 0.0, top_k: 1, top_p: 1.0, seed: 42, speculative_mode: 0 };
        let mut base_s: *mut AegonSession = std::ptr::null_mut();
        let mut spec_s: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(model, &s_opts, &mut base_s) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_create(model, &s_opts, &mut spec_s) }, AegonStatus::Ok);
        unsafe {
            (*base_s).speculative_enabled = false;
            (*spec_s).speculative_enabled = true;
        }

        let c_dspark = CString::new(fx.dspark_dir.to_string_lossy().as_ref()).unwrap();
        let c_qwen = CString::new(fx.qwen_mtp_dir.to_string_lossy().as_ref()).unwrap();
        let c_bad = CString::new(fx.invalid_non_dspark_dir.to_string_lossy().as_ref()).unwrap();
        let c_missing = CString::new(fx.missing_weights_mtp_dir.to_string_lossy().as_ref()).unwrap();
        let c_empty = CString::new("").unwrap();

        // 1. Attach DSpark, mark paused, detach via NULL and via "", then reset:
        //    dspark_tap_layers and dspark_paused_for_session must be cleared so reset does NOT re-enable taps.
        for detach_ptr in [std::ptr::null(), c_empty.as_ptr()] {
            assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dspark.as_ptr()) }, AegonStatus::Ok);
            unsafe {
                assert!(!(*spec_s).dspark_tap_layers.is_empty());
                (*spec_s).dspark_paused_for_session = true;
                assert_eq!(aegon_session_set_draft_model(spec_s, detach_ptr), AegonStatus::Ok);
                assert!((*spec_s).dspark_tap_layers.is_empty());
                assert!(!(*spec_s).dspark_paused_for_session);
                aegon_session_reset(spec_s);
                assert!((*spec_s).dspark_tap_layers.is_empty());
                assert!(!(*spec_s).dspark_paused_for_session);
            }
            // Prefill + decode after detach+reset must NOT capture aux hiddens.
            let p = [1i32, 2, 3, 4];
            assert_eq!(unsafe { aegon_prefill(spec_s, p.as_ptr(), p.len()) }, AegonStatus::Ok);
            let mut tok = -1i32;
            assert_eq!(unsafe { aegon_decode_step(spec_s, &mut tok) }, AegonStatus::Ok);
            assert!(unsafe { (*spec_s).inner.verify_aux_hidden(0).is_empty() });
            unsafe { aegon_session_reset(spec_s) };
        }

        // 2. Active DSpark must remain completely intact if attaching an invalid non-DSpark dir fails.
        assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dspark.as_ptr()) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_bad.as_ptr()) }, AegonStatus::ErrFormat);
        assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_missing.as_ptr()) }, AegonStatus::ErrIo);
        unsafe {
            assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_dspark()));
            assert_eq!((*spec_s).spec_max_k, 7);
            assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::FixedPass);
            (*spec_s).test_hooks = Some(SpecTestHooks {
                forced_k_pattern: vec![3],
                disable_ngram: true,
                corrupt_pos_pattern: Vec::new(),
            });
        }
        let p1 = [1i32, 2, 3, 4, 5, 6];
        let p2 = [7i32, 8, 9, 10];
        let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
            assert_eq!(unsafe { aegon_prefill(s, prompt.as_ptr(), prompt.len()) }, AegonStatus::Ok);
            let mut out = Vec::with_capacity(steps);
            for _ in 0..steps {
                let mut tok = -1i32;
                assert_eq!(unsafe { aegon_decode_step(s, &mut tok) }, AegonStatus::Ok);
                out.push(tok);
            }
            out
        };
        let b1 = run_turn(base_s, &p1, 8);
        let s1 = run_turn(spec_s, &p1, 8);
        assert_eq!(b1, s1, "DSpark broken after rejected replacement draft dir");
        let mut st = AegonSpecStats::default();
        assert_eq!(unsafe { aegon_session_get_spec_stats(spec_s, &mut st) }, AegonStatus::Ok);
        assert!(st.mtp_rounds > 0);

        // 3. Switch directly from DSpark -> Qwen3.5 MTP (without prior detach):
        //    must clear DSpark taps/pause and reconfigure spec_max_k/drafter/policy to PerToken.
        unsafe {
            aegon_session_reset(base_s);
            aegon_session_reset(spec_s);
        }
        assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_qwen.as_ptr()) }, AegonStatus::Ok);
        unsafe {
            assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_qwen35()));
            assert_eq!((*spec_s).spec_max_k, 3);
            assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::PerToken);
            assert!((*spec_s).dspark_tap_layers.is_empty());
            assert!(!(*spec_s).dspark_paused_for_session);
            (*spec_s).test_hooks = Some(SpecTestHooks {
                forced_k_pattern: vec![3, 2, 1],
                disable_ngram: true,
                corrupt_pos_pattern: vec![None, Some(0), Some(1)],
            });
        }
        let b1_q = run_turn(base_s, &p1, 8);
        let s1_q = run_turn(spec_s, &p1, 8);
        assert_eq!(b1_q, s1_q, "Turn 1 mismatch after DSpark -> Qwen3.5 MTP switch");
        let b2_q = run_turn(base_s, &p2, 8);
        let s2_q = run_turn(spec_s, &p2, 8);
        assert_eq!(b2_q, s2_q, "Turn 2 mismatch after DSpark -> Qwen3.5 MTP switch");
        let mut st2 = AegonSpecStats::default();
        assert_eq!(unsafe { aegon_session_get_spec_stats(spec_s, &mut st2) }, AegonStatus::Ok);
        assert!(st2.mtp_rounds > 0);

        unsafe {
            aegon_session_destroy(base_s);
            aegon_session_destroy(spec_s);
            aegon_model_free(model);
            aegon_engine_destroy(engine);
        }
    }

    #[test]
    fn ffi_rejects_invalid_enum_values_negative_tokens_and_oversized_slices() {
        // 1. Invalid backend enum values passed through RawAegonEngineOpts -> ErrInvalidArg (no UB).
        for bad_backend in [-1 as c_int, 5, 999, c_int::MIN, c_int::MAX] {
            let raw = RawAegonEngineOpts {
                backend: bad_backend,
                num_threads: 1,
                dsp_lib_dir: std::ptr::null(),
                vk_cache_path: std::ptr::null(),
                max_context_len: 0,
                speculative_mode: 0,
            };
            let mut engine: *mut AegonEngine = std::ptr::null_mut();
            let st = unsafe {
                aegon_engine_create(
                    (&raw as *const RawAegonEngineOpts).cast::<AegonEngineOpts>(),
                    &mut engine,
                )
            };
            assert_eq!(st, AegonStatus::ErrInvalidArg, "backend={bad_backend}");
            assert!(engine.is_null());
            let err = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy();
            assert!(err.contains("invalid backend"), "unexpected err: {err}");
        }

        // 2. Invalid pack profile enum values -> ErrInvalidArg (no UB).
        let c_in = CString::new("/tmp/does_not_matter_in.gguf").unwrap();
        let c_out = CString::new("/tmp/does_not_matter_out.aegon").unwrap();
        for bad_profile in [-1 as c_int, 3, 42, c_int::MIN, c_int::MAX] {
            let st = unsafe {
                aegon_pack_file(
                    c_in.as_ptr(),
                    c_out.as_ptr(),
                    bad_profile,
                    None,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(st, AegonStatus::ErrInvalidArg, "profile={bad_profile}");
            let st2 = unsafe {
                aegon_pack_file_with_vision(
                    c_in.as_ptr(),
                    std::ptr::null(),
                    c_out.as_ptr(),
                    bad_profile,
                    None,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(st2, AegonStatus::ErrInvalidArg, "profile={bad_profile}");
        }

        // 3. Negative token IDs and oversized slice lengths in aegon_prefill / aegon_tokenize / multimodal.
        let path = tmp_file("ffi_hardening_model.aegon");
        build_tiny_qwen35_vision_aegon(&path);
        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let e_opts = AegonEngineOpts { backend: AegonBackend::Cpu, num_threads: 1, dsp_lib_dir: std::ptr::null(), vk_cache_path: std::ptr::null(), max_context_len: 0, speculative_mode: 0 };
        assert_eq!(unsafe { aegon_engine_create(&e_opts, &mut engine) }, AegonStatus::Ok);
        let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();
        let mut model: *mut AegonModel = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) }, AegonStatus::Ok);
        let s_opts = AegonSessionOpts { max_context_len: 64, temperature: 0.0, top_p: 1.0, top_k: 1, seed: 1, speculative_mode: 0 };
        let mut sess: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(model, &s_opts, &mut sess) }, AegonStatus::Ok);

        // Negative token ID rejected without advancing session position.
        let bad_toks = [1i32, -1, 2];
        assert_eq!(
            unsafe { aegon_prefill(sess, bad_toks.as_ptr(), bad_toks.len()) },
            AegonStatus::ErrInvalidArg
        );
        assert_eq!(unsafe { session_pos(sess) }, 0);
        let min_tok = [i32::MIN];
        assert_eq!(
            unsafe { aegon_prefill(sess, min_tok.as_ptr(), min_tok.len()) },
            AegonStatus::ErrInvalidArg
        );
        assert_eq!(unsafe { session_pos(sess) }, 0);

        // Oversized slice length rejected before from_raw_parts.
        let huge_i32_len = (isize::MAX as usize) / std::mem::size_of::<i32>() + 1;
        let dummy_tok = 1i32;
        assert_eq!(
            unsafe { aegon_prefill(sess, &dummy_tok, huge_i32_len) },
            AegonStatus::ErrInvalidArg
        );
        let mut out_count = 0usize;
        let dummy_text = b"hi";
        assert_eq!(
            unsafe {
                aegon_tokenize(
                    model,
                    dummy_text.as_ptr().cast(),
                    (isize::MAX as usize) + 1,
                    0,
                    std::ptr::null_mut(),
                    0,
                    &mut out_count,
                )
            },
            AegonStatus::ErrInvalidArg
        );
        let mut dummy_out = 0i32;
        assert_eq!(
            unsafe {
                aegon_tokenize(
                    model,
                    dummy_text.as_ptr().cast(),
                    dummy_text.len(),
                    0,
                    &mut dummy_out,
                    huge_i32_len,
                    &mut out_count,
                )
            },
            AegonStatus::ErrInvalidArg
        );

        // Oversized prompt_len / image_count / invalid image dimensions in multimodal prefill.
        let dummy_px = [0u8; 3];
        let huge_img = AegonImage {
            rgb: dummy_px.as_ptr(),
            width: u32::MAX,
            height: 1,
            stride: 0,
            max_tokens: 0,
        };
        let prompt = format!("t4{}t5", aegon_core::vision::IMAGE_MARKER);
        assert_eq!(
            unsafe {
                aegon_session_prefill_multimodal(
                    sess,
                    prompt.as_ptr().cast(),
                    (isize::MAX as usize) + 1,
                    std::ptr::null(),
                    0,
                )
            },
            AegonStatus::ErrInvalidArg
        );
        let huge_img_count = (isize::MAX as usize) / std::mem::size_of::<AegonImage>() + 1;
        assert_eq!(
            unsafe {
                aegon_session_prefill_multimodal(
                    sess,
                    prompt.as_ptr().cast(),
                    prompt.len(),
                    &huge_img,
                    huge_img_count,
                )
            },
            AegonStatus::ErrInvalidArg
        );
        assert_eq!(
            unsafe {
                aegon_session_prefill_multimodal(
                    sess,
                    prompt.as_ptr().cast(),
                    prompt.len(),
                    &huge_img,
                    1,
                )
            },
            AegonStatus::ErrInvalidArg
        );

        // 4. Panic guard catches panics cleanly instead of aborting across extern "C".
        let st_panic = ffi_status_guard("test_panic", AegonStatus::ErrBackend, || {
            panic!("synthetic ffi panic")
        });
        assert_eq!(st_panic, AegonStatus::ErrBackend);
        let err = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy();
        assert!(err.contains("internal panic in test_panic"), "unexpected err: {err}");

        unsafe {
            aegon_session_destroy(sess);
            aegon_model_free(model);
            aegon_engine_destroy(engine);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn session_speculative_mode_inherits_engine_and_allows_explicit_override() {
        let path = tmp_file("session_spec_mode.aegon");
        build_tiny_qwen35_vision_aegon(&path);
        let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();

        for (eng_mode, expected_default) in [
            (AegonSpeculativeMode::Off, false),
            (AegonSpeculativeMode::On, true),
        ] {
            let e_opts = AegonEngineOpts {
                backend: AegonBackend::Cpu,
                num_threads: 1,
                dsp_lib_dir: std::ptr::null(),
                vk_cache_path: std::ptr::null(),
                max_context_len: 512,
                speculative_mode: eng_mode as u32,
            };
            let mut engine: *mut AegonEngine = std::ptr::null_mut();
            assert_eq!(unsafe { aegon_engine_create(&e_opts, &mut engine) }, AegonStatus::Ok);
            let mut model: *mut AegonModel = std::ptr::null_mut();
            assert_eq!(unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) }, AegonStatus::Ok);

            let cases = [
                (AegonSpeculativeMode::Default as u32, expected_default),
                (AegonSpeculativeMode::On as u32, true),
                (AegonSpeculativeMode::Off as u32, false),
            ];
            for (sess_mode, expected) in cases {
                let s_opts = AegonSessionOpts {
                    max_context_len: 64,
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 1,
                    seed: 1,
                    speculative_mode: sess_mode,
                };
                let mut sess: *mut AegonSession = std::ptr::null_mut();
                assert_eq!(unsafe { aegon_session_create(model, &s_opts, &mut sess) }, AegonStatus::Ok);
                assert_eq!(unsafe { (*sess).speculative_enabled }, expected);
                unsafe { aegon_session_destroy(sess) };
            }

            // Invalid session speculative_mode is rejected.
            let bad_s_opts = AegonSessionOpts {
                max_context_len: 64,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 1,
                seed: 1,
                speculative_mode: 9,
            };
            let mut bad_sess: *mut AegonSession = std::ptr::null_mut();
            assert_eq!(
                unsafe { aegon_session_create(model, &bad_s_opts, &mut bad_sess) },
                AegonStatus::ErrInvalidArg
            );
            assert!(bad_sess.is_null());

            unsafe {
                aegon_model_free(model);
                aegon_engine_destroy(engine);
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn choose_hexagon_max_ctx_enforces_explicit_and_default_rules() {
        // Explicit requests within limit are used as is for both dense and MoE.
        assert_eq!(choose_hexagon_max_ctx(1024, 8192, 9472, false), Ok(1024));
        assert_eq!(choose_hexagon_max_ctx(16384, 8192, 65536, false), Ok(16384));
        assert_eq!(choose_hexagon_max_ctx(16384, 8192, 45568, true), Ok(16384));
        assert_eq!(choose_hexagon_max_ctx(9472, 8192, 9472, false), Ok(9472));

        // Explicit requests above limit fail clearly without clamping silently.
        let err = choose_hexagon_max_ctx(16384, 8192, 9472, false).unwrap_err();
        assert!(err.contains("16384"), "missing requested in err: {err}");
        assert!(err.contains("9472"), "missing limit in err: {err}");

        let err_zero = choose_hexagon_max_ctx(4096, 8192, 0, false).unwrap_err();
        assert!(err_zero.contains("4096"), "missing requested in err: {err_zero}");
        assert!(err_zero.contains('0'), "missing limit in err: {err_zero}");

        // No explicit request: dense defaults to min(8192, limit), MoE defaults to min(4096, limit).
        assert_eq!(choose_hexagon_max_ctx(0, 8192, 65536, false), Ok(8192));
        assert_eq!(choose_hexagon_max_ctx(0, 8192, 4096, false), Ok(4096));
        assert_eq!(choose_hexagon_max_ctx(0, 8192, 45568, true), Ok(4096));
        assert_eq!(choose_hexagon_max_ctx(0, 8192, 2048, true), Ok(2048));
        assert!(choose_hexagon_max_ctx(0, 8192, 0, false).is_err());
        assert!(choose_hexagon_max_ctx(0, 8192, 0, true).is_err());

        // Engine env/opt resolution distinguishes explicit requests from default 8192.
        assert_eq!(resolve_engine_max_ctx_with_env(4096, None), (4096, 4096));
        assert_eq!(resolve_engine_max_ctx_with_env(4096, Some("16384")), (4096, 4096));
        assert_eq!(resolve_engine_max_ctx_with_env(64, None), (256, 256));
        assert_eq!(resolve_engine_max_ctx_with_env(0, Some("12288")), (12288, 12288));
        assert_eq!(resolve_engine_max_ctx_with_env(0, Some("128")), (0, 8192));
        assert_eq!(resolve_engine_max_ctx_with_env(0, Some("not-a-num")), (0, 8192));
        assert_eq!(resolve_engine_max_ctx_with_env(0, None), (0, 8192));
    }

    fn build_tiny_gqa_aegon_for_ctx_tests(path: &Path, head_dim: usize, max_pos: Option<usize>) {
        use aegon_core::format::{AegonWriter, ArchId, DType};
        let hs = 256usize;
        let nh = 4usize;
        let nkv = 2usize;
        let inter = 256usize;
        let vocab = 64usize;
        let q_dim = nh * head_dim;
        let kv_dim = nkv * head_dim;

        let max_pos_field = match max_pos {
            Some(n) => format!(r#""max_position_embeddings":{n},"#),
            None => String::new(),
        };
        let cfg_json = format!(
            r#"{{"model_type":"gqa_dense","hidden_size":{hs},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{head_dim},"vocab_size":{vocab},"rms_norm_eps":1e-6,"rope_theta":10000.0,"partial_rotary_factor":1.0,"full_attention_interval":1,"ssm_conv_kernel":0,"ssm_state_size":0,"ssm_num_k_heads":0,"ssm_num_v_heads":0,"ssm_inner_size":0,"eos_token_ids":[0],"tie_word_embeddings":true,"gated_attention":false,"qk_norm":false,"attention_scale":0.125,{max_pos_field}"layer_kinds":["full_attn"]}}"#
        );

        let dummy_tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 1,
            eos_id: 0,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
        };

        let zeros = |n: usize| vec![0u8; n * 4];
        let mut wr = AegonWriter::create(
            path,
            ArchId::GqaDense,
            cfg_json.as_bytes(),
            &dummy_tok.to_bytes(),
        )
        .unwrap();
        wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &zeros(vocab * hs)).unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &zeros(hs)).unwrap();
        wr.add_tensor("blk.0.attn_norm.weight", DType::F32, &[hs as u64], &zeros(hs)).unwrap();
        wr.add_tensor("blk.0.post_attention_norm.weight", DType::F32, &[hs as u64], &zeros(hs)).unwrap();
        wr.add_tensor("blk.0.attn_q.weight", DType::F32, &[q_dim as u64, hs as u64], &zeros(q_dim * hs)).unwrap();
        wr.add_tensor("blk.0.attn_k.weight", DType::F32, &[kv_dim as u64, hs as u64], &zeros(kv_dim * hs)).unwrap();
        wr.add_tensor("blk.0.attn_v.weight", DType::F32, &[kv_dim as u64, hs as u64], &zeros(kv_dim * hs)).unwrap();
        wr.add_tensor("blk.0.attn_output.weight", DType::F32, &[hs as u64, q_dim as u64], &zeros(hs * q_dim)).unwrap();
        wr.add_tensor("blk.0.ffn_gate.weight", DType::F32, &[inter as u64, hs as u64], &zeros(inter * hs)).unwrap();
        wr.add_tensor("blk.0.ffn_up.weight", DType::F32, &[inter as u64, hs as u64], &zeros(inter * hs)).unwrap();
        wr.add_tensor("blk.0.ffn_down.weight", DType::F32, &[hs as u64, inter as u64], &zeros(hs * inter)).unwrap();
        wr.finish().unwrap();
    }

    #[test]
    fn cpu_only_build_resolves_auto_to_cpu_and_rejects_accelerators() {
        use AegonBackend::*;
        assert_eq!(resolve_build_backend(Auto, true), Ok(Cpu));
        assert_eq!(resolve_build_backend(Cpu, true), Ok(Cpu));
        for b in [Hexagon, Vulkan, Hybrid] {
            assert!(resolve_build_backend(b, true).unwrap_err().contains("CPU only"));
        }
        for b in [Auto, Cpu, Hexagon, Vulkan, Hybrid] {
            assert_eq!(resolve_build_backend(b, false), Ok(b));
        }
    }

    #[test]
    fn aegon_model_max_context_metadata_only_and_unambiguous_zero() {
        let with_max = tmp_file("max_ctx_with_declared.aegon");
        let without_max = tmp_file("max_ctx_without_declared.aegon");
        let unsupported_hex = tmp_file("max_ctx_unsupported_hex.aegon");
        build_tiny_gqa_aegon_for_ctx_tests(&with_max, 64, Some(32768));
        build_tiny_gqa_aegon_for_ctx_tests(&without_max, 64, None);
        build_tiny_gqa_aegon_for_ctx_tests(&unsupported_hex, 16, Some(8192));

        let c_with = CString::new(with_max.to_string_lossy().as_ref()).unwrap();
        let c_without = CString::new(without_max.to_string_lossy().as_ref()).unwrap();
        let c_unsup = CString::new(unsupported_hex.to_string_lossy().as_ref()).unwrap();
        let c_missing = CString::new("/tmp/aegon_nonexistent_max_ctx_model.aegon").unwrap();

        let make_eng = |backend: AegonBackend, max_ctx: u32| -> *mut AegonEngine {
            let opts = AegonEngineOpts {
                backend,
                num_threads: 1,
                dsp_lib_dir: std::ptr::null(),
                vk_cache_path: std::ptr::null(),
                max_context_len: max_ctx,
                speculative_mode: 0,
            };
            let mut eng = std::ptr::null_mut();
            assert_eq!(unsafe { aegon_engine_create(&opts, &mut eng) }, AegonStatus::Ok);
            eng
        };

        let eng_hex = make_eng(AegonBackend::Hexagon, 0);
        let eng_hyb = make_eng(AegonBackend::Hybrid, 0);
        let eng_vk = make_eng(AegonBackend::Vulkan, 0);
        let eng_cpu = make_eng(AegonBackend::Cpu, 0);
        let eng_auto = make_eng(AegonBackend::Auto, 0);

        // Null args -> ErrInvalidArg.
        let mut out: u32 = 999;
        assert_eq!(
            unsafe { aegon_model_max_context(std::ptr::null(), c_with.as_ptr(), &mut out) },
            AegonStatus::ErrInvalidArg
        );
        assert_eq!(out, 0);
        assert_eq!(
            unsafe { aegon_model_max_context(eng_hex, std::ptr::null(), &mut out) },
            AegonStatus::ErrInvalidArg
        );
        assert_eq!(
            unsafe { aegon_model_max_context(eng_hex, c_with.as_ptr(), std::ptr::null_mut()) },
            AegonStatus::ErrInvalidArg
        );

        // Missing file -> ErrIo.
        out = 999;
        assert_eq!(
            unsafe { aegon_model_max_context(eng_hex, c_missing.as_ptr(), &mut out) },
            AegonStatus::ErrIo
        );
        assert_eq!(out, 0);

        // Model with declared max_position_embeddings = 32768.
        let mut hex_max: u32 = 0;
        assert_eq!(
            unsafe { aegon_model_max_context(eng_hex, c_with.as_ptr(), &mut hex_max) },
            AegonStatus::Ok
        );
        assert_eq!(hex_max, 32768);

        let mut hyb_max: u32 = 0;
        assert_eq!(
            unsafe { aegon_model_max_context(eng_hyb, c_with.as_ptr(), &mut hyb_max) },
            AegonStatus::Ok
        );
        assert_eq!(hyb_max, hex_max);

        for eng in [eng_vk, eng_cpu, eng_auto] {
            let mut declared: u32 = 0;
            assert_eq!(
                unsafe { aegon_model_max_context(eng, c_with.as_ptr(), &mut declared) },
                AegonStatus::Ok
            );
            assert_eq!(declared, 32768);
        }

        // Model without declared max: VULKAN/CPU/AUTO return Ok with 0 ("no known limit").
        for eng in [eng_vk, eng_cpu, eng_auto] {
            let mut declared: u32 = 123;
            assert_eq!(
                unsafe { aegon_model_max_context(eng, c_without.as_ptr(), &mut declared) },
                AegonStatus::Ok
            );
            assert_eq!(declared, 0);
        }

        // Unsupported Hexagon geometry: HEXAGON/HYBRID return ErrBackend + 0 (never ambiguous with Ok + 0).
        for eng in [eng_hex, eng_hyb] {
            let mut lim: u32 = 123;
            assert_eq!(
                unsafe { aegon_model_max_context(eng, c_unsup.as_ptr(), &mut lim) },
                AegonStatus::ErrBackend
            );
            assert_eq!(lim, 0);
            let err = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy();
            assert!(!err.is_empty());
        }

        // Explicit request above Hexagon limit fails cleanly before touching DSP.
        let eng_hex_over = make_eng(AegonBackend::Hexagon, 65536);
        let mut model = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_model_load(eng_hex_over, c_with.as_ptr(), &mut model) },
            AegonStatus::ErrBackend
        );
        assert!(model.is_null());
        let err = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy().into_owned();
        assert!(err.contains("65536"), "error should name requested ctx: {err}");
        assert!(err.contains("32768"), "error should name model limit: {err}");

        let eng_hyb_over = make_eng(AegonBackend::Hybrid, 65536);
        assert_eq!(
            unsafe { aegon_model_load(eng_hyb_over, c_with.as_ptr(), &mut model) },
            AegonStatus::ErrBackend
        );
        let err_hyb = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy().into_owned();
        assert!(err_hyb.contains("65536") && err_hyb.contains("32768"), "err={err_hyb}");

        unsafe {
            aegon_engine_destroy(eng_hex);
            aegon_engine_destroy(eng_hyb);
            aegon_engine_destroy(eng_vk);
            aegon_engine_destroy(eng_cpu);
            aegon_engine_destroy(eng_auto);
            aegon_engine_destroy(eng_hex_over);
            aegon_engine_destroy(eng_hyb_over);
        }
        let _ = std::fs::remove_file(&with_max);
        let _ = std::fs::remove_file(&without_max);
        let _ = std::fs::remove_file(&unsupported_hex);
    }

    #[test]
    fn session_max_ctx_clamps_to_loaded_model_and_reports_via_aegon_session_max_context() {
        assert_eq!(unsafe { aegon_session_max_context(std::ptr::null()) }, 0);

        let path = tmp_file("sess_ctx_bounds.aegon");
        build_tiny_qwen35_vision_aegon(&path);
        let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();

        // 1. CPU model has no model-level cap: sessions larger than engine max_context_len keep
        // their requested size, and session max_context_len == 0 / NULL stays 2048.
        let e_opts = AegonEngineOpts {
            backend: AegonBackend::Cpu,
            num_threads: 1,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 512,
            speculative_mode: 0,
        };
        let mut engine = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_engine_create(&e_opts, &mut engine) }, AegonStatus::Ok);
        let mut cpu_model = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut cpu_model) }, AegonStatus::Ok);

        let mut sess_big = std::ptr::null_mut();
        let big_opts = AegonSessionOpts {
            max_context_len: 4096,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: 1,
            speculative_mode: 0,
        };
        assert_eq!(unsafe { aegon_session_create(cpu_model, &big_opts, &mut sess_big) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_max_context(sess_big) }, 4096);

        let mut sess_def = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(cpu_model, std::ptr::null(), &mut sess_def) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_max_context(sess_def) }, 2048);

        unsafe {
            aegon_session_destroy(sess_big);
            aegon_session_destroy(sess_def);
            aegon_model_free(cpu_model);
            aegon_engine_destroy(engine);
        }

        // 2. Fixed-context model (loaded_max_ctx = 64): sessions requesting > 64 (including
        // default 0 -> 2048 and NULL opts) succeed and report the reduced context via
        // aegon_session_max_context.
        let ws = WeightSource::open(&path).unwrap();
        let staged = Qwen35StagedHybridModel::load_qwen35(ws, String::new(), 64).unwrap();
        let fixed_model = AegonModel {
            inner: ModelInner::Qwen35StagedHybrid(Arc::new(staged)),
            model_path: path.clone(),
            vision: None,
            num_threads: 1,
            active_backend: AegonBackend::Hybrid,
            loaded_max_ctx: Some(64),
            speculative_enabled: true,
        };
        let fixed_ptr = &fixed_model as *const AegonModel as *mut AegonModel;

        for (req_ctx, expected_ctx) in [(32u32, 32u32), (64, 64), (128, 64), (0, 64)] {
            let mut s = std::ptr::null_mut();
            let s_opts = AegonSessionOpts {
                max_context_len: req_ctx,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 1,
                seed: 1,
                speculative_mode: 0,
            };
            assert_eq!(
                unsafe { aegon_session_create(fixed_ptr, &s_opts, &mut s) },
                AegonStatus::Ok,
                "req_ctx={req_ctx}"
            );
            assert_eq!(
                unsafe { aegon_session_max_context(s) },
                expected_ctx,
                "req_ctx={req_ctx}"
            );
            unsafe { aegon_session_destroy(s) };
        }

        let mut null_opts_sess = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_session_create(fixed_ptr, std::ptr::null(), &mut null_opts_sess) },
            AegonStatus::Ok
        );
        assert_eq!(unsafe { aegon_session_max_context(null_opts_sess) }, 64);
        unsafe { aegon_session_destroy(null_opts_sess) };

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn session_set_sampling_preserves_kv_repro_and_validates_args() {
        use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
        use aegon_core::format::{AegonWriter, ArchId, DType};

        // Null session is rejected immediately.
        assert_eq!(
            unsafe { aegon_session_set_sampling(std::ptr::null_mut(), 0.7, 0.95, 64, 1) },
            AegonStatus::ErrInvalidArg
        );

        let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 32, 3);
        let layer_kinds = vec![DenseLayerKind::FullAttn, DenseLayerKind::FullAttn];
        let cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            num_hidden_layers: layer_kinds.len(),
            num_attention_heads: nh,
            num_key_value_heads: nkv,
            head_dim: hd,
            rotary_dim: hd,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![0],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: true,
            gated_attention: false,
            qk_norm: true,
            attention_scale: 1.0 / (hd as f32).sqrt(),
            moe: None,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: layer_kinds.clone(),
                conv_kernel: conv_k,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        };

        let mut rng = 0x5A11_91E5u64;
        let mut nf_scaled = |scale: f32| -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * scale
        };
        let mut mk_f32_scaled = |n: usize, scale: f32| -> Vec<u8> {
            (0..n).flat_map(|_| nf_scaled(scale).to_le_bytes()).collect()
        };
        let ones = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
        };

        let dummy_tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 1,
            eos_id: 0,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
        };

        let path = tmp_file("set_sampling_synth.aegon");
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut wr = AegonWriter::create(
            &path,
            ArchId::GqaDense,
            &cfg.to_json_bytes(),
            &dummy_tok.to_bytes(),
        )
        .unwrap();
        wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &mk_f32_scaled(vocab * hs, 0.8)).unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones(hs)).unwrap();
        for l in 0..layer_kinds.len() {
            wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones(hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones(hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::F32, &[q_dim as u64, hs as u64], &mk_f32_scaled(q_dim * hs, 1.0)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_scaled(kv_dim * hs, 1.0)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_scaled(kv_dim * hs, 1.5)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &mk_f32_scaled(hs * q_dim, 1.5)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones(hd)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones(hd)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_scaled(inter * hs, 0.1)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_scaled(inter * hs, 0.1)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::F32, &[hs as u64, inter as u64], &mk_f32_scaled(hs * inter, 0.1)).unwrap();
        }
        wr.finish().unwrap();

        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let e_opts = AegonEngineOpts {
            backend: AegonBackend::Cpu,
            num_threads: 1,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: AegonSpeculativeMode::Off as u32,
        };
        assert_eq!(unsafe { aegon_engine_create(&e_opts, &mut engine) }, AegonStatus::Ok);

        let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();
        let mut model: *mut AegonModel = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) }, AegonStatus::Ok);

        // aegon_session_create continues accepting negative temperature (greedy) and top_p > 1.
        let legacy_opts = AegonSessionOpts {
            max_context_len: 64,
            temperature: -0.5,
            top_p: 1.5,
            top_k: 0,
            seed: 7,
            speculative_mode: AegonSpeculativeMode::Off as u32,
        };
        let mut legacy_s: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_session_create(model, &legacy_opts, &mut legacy_s) },
            AegonStatus::Ok
        );
        unsafe { aegon_session_destroy(legacy_s) };

        let greedy_opts = AegonSessionOpts {
            max_context_len: 128,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 1,
            speculative_mode: AegonSpeculativeMode::Off as u32,
        };
        let mut ref_s: *mut AegonSession = std::ptr::null_mut();
        let mut mut_s: *mut AegonSession = std::ptr::null_mut();
        let mut cold_s: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(model, &greedy_opts, &mut ref_s) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_create(model, &greedy_opts, &mut mut_s) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_create(model, &greedy_opts, &mut cold_s) }, AegonStatus::Ok);

        // Non-finite values are rejected in set_sampling and leave the existing sampler untouched.
        let non_finite_cases = [
            (f32::NAN, 0.95f32),
            (f32::INFINITY, 0.95f32),
            (f32::NEG_INFINITY, 0.95f32),
            (0.7f32, f32::NAN),
            (0.7f32, f32::INFINITY),
            (0.7f32, f32::NEG_INFINITY),
        ];
        for (bad_t, bad_p) in non_finite_cases {
            assert_eq!(
                unsafe { aegon_session_set_sampling(mut_s, bad_t, bad_p, 16, 99) },
                AegonStatus::ErrInvalidArg,
                "set_sampling should reject non-finite temp={bad_t}, top_p={bad_p}"
            );
        }
        unsafe {
            assert_eq!((*mut_s).sampler.temperature, 0.0);
            assert_eq!((*mut_s).sampler.top_p, 1.0);
            assert_eq!((*mut_s).sampler.top_k, 0);
        }

        // Negative temperature (greedy) and top_p > 1 are accepted in set_sampling just as in session_create.
        assert_eq!(unsafe { aegon_session_set_sampling(mut_s, -0.5, 1.5, 0, 1) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_set_sampling(mut_s, 0.0, 1.0, 0, 1) }, AegonStatus::Ok);

        let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
            assert_eq!(unsafe { aegon_prefill(s, prompt.as_ptr(), prompt.len()) }, AegonStatus::Ok);
            let mut out = Vec::with_capacity(steps);
            for _ in 0..steps {
                let mut tok = -1i32;
                assert_eq!(unsafe { aegon_decode_step(s, &mut tok) }, AegonStatus::Ok);
                out.push(tok);
            }
            out
        };

        // Turn 1 on both ref_s and mut_s under greedy.
        let p1 = [1i32, 3, 5, 7, 9, 11, 13, 15];
        let p2 = [2i32, 4, 6, 8];
        let t1_ref = run_turn(ref_s, &p1, 8);
        let t1_mut = run_turn(mut_s, &p1, 8);
        assert_eq!(t1_ref, t1_mut);

        let pos_before = unsafe { (*mut_s).inner.pos() };
        let last_tok_before = unsafe { (*mut_s).last_token };
        assert!(pos_before > p1.len());

        // Switch mut_s to stochastic and back to greedy with different top_p/top_k/seed; KV & pos stay intact.
        assert_eq!(unsafe { aegon_session_set_sampling(mut_s, 0.8, 0.9, 16, 123) }, AegonStatus::Ok);
        assert_eq!(unsafe { (*mut_s).inner.pos() }, pos_before);
        assert_eq!(unsafe { (*mut_s).last_token }, last_tok_before);

        assert_eq!(unsafe { aegon_session_set_sampling(mut_s, 0.0, 0.0, 64, 999) }, AegonStatus::Ok);
        assert_eq!(unsafe { (*mut_s).inner.pos() }, pos_before);
        assert_eq!(unsafe { (*mut_s).last_token }, last_tok_before);

        // Turn 2 continuation under greedy matches ref_s (which never called set_sampling) bit-for-bit.
        let t2_ref = run_turn(ref_s, &p2, 10);
        let t2_mut = run_turn(mut_s, &p2, 10);
        assert_eq!(t2_ref, t2_mut, "continuation after set_sampling must match untouched session");
        assert_eq!(unsafe { (*ref_s).inner.pos() }, unsafe { (*mut_s).inner.pos() });

        // Sanity check: cold session with only p2 (no Turn 1 KV) does not match the warm continuation.
        let t2_cold = run_turn(cold_s, &p2, 10);
        assert_ne!(t2_mut, t2_cold, "continuation must depend on preserved Turn 1 KV cache");

        // Seeded reproducibility: set_sampling with seed S gives the same stream as a fresh session with seed S.
        let seeded_opts = AegonSessionOpts {
            max_context_len: 128,
            temperature: 1.2,
            top_p: 0.95,
            top_k: 32,
            seed: 4242,
            speculative_mode: AegonSpeculativeMode::Off as u32,
        };
        let mut fresh_seeded: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(model, &seeded_opts, &mut fresh_seeded) }, AegonStatus::Ok);
        let seeded_fresh_out = run_turn(fresh_seeded, &p1, 12);

        unsafe { aegon_session_reset(mut_s) };
        assert_eq!(unsafe { aegon_session_set_sampling(mut_s, 1.2, 0.95, 32, 4242) }, AegonStatus::Ok);
        let seeded_via_set = run_turn(mut_s, &p1, 12);
        assert_eq!(seeded_via_set, seeded_fresh_out, "set_sampling with seed S must match fresh session with seed S");

        // Reset does NOT reseed the sampler: running again after reset continues the RNG stream.
        unsafe { aegon_session_reset(mut_s) };
        let after_reset_out = run_turn(mut_s, &p1, 12);
        assert_ne!(after_reset_out, seeded_via_set, "aegon_session_reset must not reseed the sampler");

        unsafe {
            aegon_session_destroy(fresh_seeded);
            aegon_session_destroy(cold_s);
            aegon_session_destroy(mut_s);
            aegon_session_destroy(ref_s);
            aegon_model_free(model);
            aegon_engine_destroy(engine);
        }
        let _ = std::fs::remove_file(&path);
    }
}
