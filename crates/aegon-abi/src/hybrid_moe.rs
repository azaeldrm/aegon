//! Staged hybrid prefill+decode engine for large MoE models (e.g. Qwen4-35B-A3B).
//!
//! Unlike dense models ([`crate::hybrid::HybridSession`]) where Vulkan and Hexagon can stay
//! resident simultaneously, Qwen4-35B-A3B's Vulkan weights + expert cache (~5.6–6.7 GB) and
//! Hexagon weights + expert cache (~2.2–2.6 GB) would exceed a 12 GB Android device's `lmkd`
//! headroom if ever co-resident.
//!
//! ## Strict Non-Overlapping Lifecycle
//! 1. Model load (`StagedHybridModel::new`) opens only lightweight metadata (`WeightSource` mmap,
//!    config, tokenizer) — neither Vulkan nor Hexagon is initialized yet.
//! 2. On the first prefill:
//!    - **Short prompt** (`tokens.len() < prefill_min_tokens`, controlled by
//!      `AEGON_HYBRID_PREFILL_MIN_TOKENS`, default `32`): skips Vulkan entirely and initializes
//!      Hexagon directly.
//!    - **Long prompt** (`tokens.len() >= prefill_min_tokens`):
//!      1. Load Vulkan model & session.
//!      2. Run batched Vulkan prefill.
//!      3. Export canonical [`HandoffState`] to host RAM.
//!      4. **Drop the Vulkan session AND Vulkan model completely** (freeing weight slabs,
//!         expert cache slabs, staging buffers, `PrefetchPool` / `CpuPool` threads, and `VkContext`).
//!      5. **Only after Vulkan is fully dropped**, initialize the Hexagon model & session.
//!      6. Import [`HandoffState`] into Hexagon and immediately drop the host staging payload.
//!      7. Decode and all subsequent turns run exclusively on Hexagon.
//!
//! ## Policy Decisions
//! - **`reset()` after release**: resets the Hexagon session in place; Vulkan is never reloaded
//!   while Hexagon is resident. Subsequent prompts run directly on Hexagon.
//! - **Multiple sessions on one model**: serialized through `StagedHybridModel`'s transition lock.
//!   Once any session initializes Hexagon, all other (existing or newly created) sessions on the
//!   same model attach directly to the resident `Arc<DecodeModel>` and never load Vulkan alongside
//!   Hexagon.
//! - **Partial failure (e.g. Hexagon init fails after Vulkan was dropped)**: Vulkan is already
//!   dropped, the host `HandoffState` is freed, the model stays `Idle` (no leaked handles), and
//!   the session enters `Failed(msg)` so any follow-up call returns a clear error with no crash,
//!   panic, or fake success.
//! - **Honest telemetry**: [`StagedHybridStats`] tracks `prefill_load_ms`, `prefill_exec_ms`,
//!   `handoff_export_ms`, `handoff_import_ms`, `prefill_release_ms`, and `decode_init_ms`
//!   separately so transition cost is never disguised as a tiny state-copy number.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aegon_core::config::with_moe_top_k;
use aegon_core::handoff::{HandoffState, KvStateHandoff};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;
use aegon_hexagon::gemma4_dsp::{Gemma4HexagonModel, Gemma4HexagonSession};
use aegon_hexagon::qwen35_dsp::{Qwen35HexagonModel, Qwen35HexagonSession};
use aegon_hexagon::qwen4_moe_dsp::{Qwen4MoeHexagonModel, Qwen4MoeHexagonSession};
use aegon_vulkan::{
    Gemma4VulkanModel, Gemma4VulkanSession, Qwen35VulkanModel, Qwen35VulkanSession,
    Qwen4MoeVulkanModel, Qwen4MoeVulkanSession,
};
use aegon_vulkan::vk::with_vk_cache_path;

use crate::hybrid::{
    HybridBackendSession, HybridConfig, HybridHandoffStats, read_proc_self_memory_kib,
};

/// Configuration knobs for [`StagedHybridSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedHybridConfig {
    /// `AEGON_HYBRID_PREFILL_MIN_TOKENS` (default `32`): prompts shorter than this skip Vulkan
    /// and start directly on Hexagon.
    pub prefill_min_tokens: usize,
    /// `AEGON_HYBRID_VERBOSE` (default `false`): log RSS before drop, after drop, and after
    /// Hexagon init plus per-phase timings to `stderr`.
    pub verbose: bool,
    pub prefill_label: &'static str,
    pub decode_label: &'static str,
    /// Whether speculative verification snapshot buffers should be reserved on session creation.
    pub speculative: bool,
}

impl Default for StagedHybridConfig {
    fn default() -> Self {
        Self {
            prefill_min_tokens: 32,
            verbose: false,
            prefill_label: "vulkan",
            decode_label: "hexagon",
            speculative: true,
        }
    }
}

impl StagedHybridConfig {
    pub fn from_env() -> Self {
        let base = HybridConfig::from_env();
        Self {
            prefill_min_tokens: base.prefill_min_tokens,
            verbose: base.verbose,
            prefill_label: base.prefill_label,
            decode_label: base.decode_label,
            speculative: true,
        }
    }
}

/// Detailed telemetry for a [`StagedHybridSession`].
///
/// Separates pure state transfer (`handoff_export_ms` + `handoff_import_ms`) from backend
/// lifecycle costs (`prefill_load_ms`, `prefill_release_ms`, `decode_init_ms`).
#[derive(Clone, Debug, Default)]
pub struct StagedHybridStats {
    pub handoff_count: u32,
    pub prefill_to_decode_count: u32,
    /// Wall time spent loading the prefill model and creating its session (ms).
    pub prefill_load_ms: f64,
    /// Wall time spent running prefill forward pass on the prefill backend (ms).
    pub prefill_exec_ms: f64,
    /// Pure state handoff: exporting state from prefill backend to host `HandoffState` (ms).
    pub handoff_export_ms: f64,
    /// Pure state handoff: importing host `HandoffState` into decode backend (ms).
    pub handoff_import_ms: f64,
    /// Wall time spent dropping the prefill session AND prefill model (ms).
    pub prefill_release_ms: f64,
    /// Wall time spent initializing the decode model AND session after prefill release (ms).
    pub decode_init_ms: f64,
    /// Payload size of transferred `HandoffState` (bytes).
    pub total_handoff_bytes: u64,
    pub prefill_on_prefill_tokens: u64,
    pub prefill_on_decode_tokens: u64,
    pub prefill_released: bool,
    /// True if the first prompt was `< prefill_min_tokens` (or model already had decode resident)
    /// and skipped loading the prefill backend entirely.
    pub skipped_prefill_backend: bool,
    /// `/proc/self/status` `VmRSS` (KiB) right before dropping Vulkan session + model.
    pub rss_before_drop_kib: Option<u64>,
    /// `/proc/self/status` `VmRSS` (KiB) right after dropping Vulkan session + model.
    pub rss_after_drop_kib: Option<u64>,
    /// `/proc/self/status` `VmRSS` (KiB) right after initializing Hexagon model + session.
    pub rss_after_decode_init_kib: Option<u64>,
}

impl StagedHybridStats {
    /// Pure state export + import time (ms), excluding Vulkan drop and Hexagon init.
    #[inline]
    pub fn state_handoff_ms(&self) -> f64 {
        self.handoff_export_ms + self.handoff_import_ms
    }

    /// Time to drop Vulkan and initialize Hexagon (ms), excluding state export/import.
    #[inline]
    pub fn stage_transition_ms(&self) -> f64 {
        self.prefill_release_ms + self.decode_init_ms
    }

    /// Summary compatible with existing [`HybridHandoffStats`] consumers (e.g. `aegon-cli`).
    /// Note: callers that want release/init breakdown separately should read [`StagedHybridStats`].
    pub fn to_hybrid_handoff_stats(&self) -> HybridHandoffStats {
        HybridHandoffStats {
            handoff_count: self.handoff_count,
            prefill_to_decode_count: self.prefill_to_decode_count,
            decode_to_prefill_count: 0,
            prefill_to_decode_ms: self.state_handoff_ms(),
            decode_to_prefill_ms: 0.0,
            total_handoff_bytes: self.total_handoff_bytes,
            prefill_on_prefill_tokens: self.prefill_on_prefill_tokens,
            prefill_on_decode_tokens: self.prefill_on_decode_tokens,
            prefill_released: self.prefill_released,
            ..Default::default()
        }
    }
}

/// Backend loader abstraction for [`StagedHybridModel`] / [`StagedHybridSession`].
pub trait StagedHybridFactory: Send + Sync + 'static {
    type PrefillModel: Send + Sync + 'static;
    type PrefillSession: HybridBackendSession;
    type DecodeModel: Send + Sync + 'static;
    type DecodeSession: HybridBackendSession;

    fn load_prefill_model(&self, max_ctx: usize) -> Result<Arc<Self::PrefillModel>, String>;
    fn create_prefill_session(
        &self,
        model: Arc<Self::PrefillModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self::PrefillSession, String>;
    fn create_prefill_session_with_speculative(
        &self,
        model: Arc<Self::PrefillModel>,
        max_ctx: usize,
        num_threads: usize,
        _speculative: bool,
    ) -> Result<Self::PrefillSession, String> {
        self.create_prefill_session(model, max_ctx, num_threads)
    }

    fn load_decode_model(&self, max_ctx: usize) -> Result<Arc<Self::DecodeModel>, String>;
    fn create_decode_session(
        &self,
        model: Arc<Self::DecodeModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self::DecodeSession, String>;
    fn create_decode_session_with_speculative(
        &self,
        model: Arc<Self::DecodeModel>,
        max_ctx: usize,
        num_threads: usize,
        _speculative: bool,
    ) -> Result<Self::DecodeSession, String> {
        self.create_decode_session(model, max_ctx, num_threads)
    }

    fn decode_vtcm_bytes(_model: &Self::DecodeModel) -> u64 {
        0
    }

    /// Whether the decode session produced by this factory accepts [`aegon_core::handoff::LayerState::KvQ8`].
    fn decode_accepts_q8_state(&self) -> bool {
        false
    }
}

/// Production factory for Qwen4-35B-A3B MoE: Adreno Vulkan prefill -> Hexagon v75 decode.
pub struct Qwen4MoeStagedFactory {
    weights: WeightSource,
    dsp_lib_dir: String,
    vk_cache_path: Option<PathBuf>,
}

impl Qwen4MoeStagedFactory {
    pub fn new(weights: WeightSource, dsp_lib_dir: String, vk_cache_path: Option<PathBuf>) -> Self {
        Self {
            weights,
            dsp_lib_dir,
            vk_cache_path,
        }
    }
}

impl StagedHybridFactory for Qwen4MoeStagedFactory {
    type PrefillModel = Qwen4MoeVulkanModel;
    type PrefillSession = Qwen4MoeVulkanSession;
    type DecodeModel = Qwen4MoeHexagonModel;
    type DecodeSession = Qwen4MoeHexagonSession;

    fn load_prefill_model(&self, max_ctx: usize) -> Result<Arc<Self::PrefillModel>, String> {
        with_vk_cache_path(self.vk_cache_path.as_deref(), || {
            Qwen4MoeVulkanModel::load(self.weights.clone(), max_ctx).map(Arc::new)
        })
    }

    fn create_prefill_session(
        &self,
        model: Arc<Self::PrefillModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self::PrefillSession, String> {
        Qwen4MoeVulkanSession::new(model, max_ctx, num_threads)
    }

    fn create_prefill_session_with_speculative(
        &self,
        model: Arc<Self::PrefillModel>,
        max_ctx: usize,
        num_threads: usize,
        speculative: bool,
    ) -> Result<Self::PrefillSession, String> {
        Qwen4MoeVulkanSession::new_with_speculative(model, max_ctx, num_threads, speculative)
    }

    fn load_decode_model(&self, max_ctx: usize) -> Result<Arc<Self::DecodeModel>, String> {
        Qwen4MoeHexagonModel::load(self.weights.clone(), &self.dsp_lib_dir, max_ctx).map(Arc::new)
    }

    fn create_decode_session(
        &self,
        model: Arc<Self::DecodeModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self::DecodeSession, String> {
        Qwen4MoeHexagonSession::new(model, max_ctx, num_threads)
    }

    fn create_decode_session_with_speculative(
        &self,
        model: Arc<Self::DecodeModel>,
        max_ctx: usize,
        num_threads: usize,
        speculative: bool,
    ) -> Result<Self::DecodeSession, String> {
        Qwen4MoeHexagonSession::new_with_speculative(model, max_ctx, num_threads, speculative)
    }

    fn decode_vtcm_bytes(model: &Self::DecodeModel) -> u64 {
        model.vtcm_bytes
    }

    fn decode_accepts_q8_state(&self) -> bool {
        matches!(
            aegon_hexagon::hex_kv_format_from_env(),
            Ok(aegon_core::handoff::KvFormat::Q8G32)
        )
    }
}

enum ModelStage<DM> {
    Idle,
    Decode(Arc<DM>),
}

/// Shared staged model controller enforcing that `PrefillModel` and `DecodeModel` are NEVER
/// co-resident across any session created from this model.
pub struct StagedHybridModel<F: StagedHybridFactory> {
    factory: F,
    pub tokenizer: AegonTokenizer,
    pub eos_token_ids: Vec<u32>,
    pub max_ctx: usize,
    stage: Mutex<ModelStage<F::DecodeModel>>,
}

impl<F: StagedHybridFactory> StagedHybridModel<F> {
    pub fn new(
        factory: F,
        tokenizer: AegonTokenizer,
        eos_token_ids: Vec<u32>,
        max_ctx: usize,
    ) -> Self {
        Self {
            factory,
            tokenizer,
            eos_token_ids,
            max_ctx,
            stage: Mutex::new(ModelStage::Idle),
        }
    }

    /// Returns `true` once the decode model (Hexagon) has been initialized and made resident.
    pub fn has_decode_model(&self) -> bool {
        matches!(*self.stage.lock().unwrap_or_else(|e| e.into_inner()), ModelStage::Decode(_))
    }

    pub fn decode_vtcm_bytes(&self) -> u64 {
        match *self.stage.lock().unwrap_or_else(|e| e.into_inner()) {
            ModelStage::Decode(ref dm) => F::decode_vtcm_bytes(dm),
            ModelStage::Idle => 0,
        }
    }
}

pub type Qwen4MoeHybridModel = StagedHybridModel<Qwen4MoeStagedFactory>;
pub type Qwen4MoeHybridSession = StagedHybridSession<Qwen4MoeStagedFactory>;

impl Qwen4MoeHybridModel {
    pub fn load_qwen4_moe(
        weights: WeightSource,
        dsp_lib_dir: String,
        max_ctx: usize,
    ) -> Result<Self, String> {
        Self::load_qwen4_moe_with_vk_cache(weights, dsp_lib_dir, max_ctx, None)
    }

    pub fn load_qwen4_moe_with_vk_cache(
        weights: WeightSource,
        dsp_lib_dir: String,
        max_ctx: usize,
        vk_cache_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        let cfg = weights.load_qwen4_moe_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let eos_token_ids = cfg.eos_token_ids;
        let factory = Qwen4MoeStagedFactory::new(weights, dsp_lib_dir, vk_cache_path);
        Ok(Self::new(factory, tokenizer, eos_token_ids, max_ctx))
    }
}

/// Staged hybrid factory for Qwen3.5 / GqaDense / GqaDense-MoE (e.g. MiniCPM5-15B-MoE):
/// Adreno Vulkan prefill -> host export -> full Vulkan drop -> Hexagon v75 decode.
pub struct Qwen35StagedFactory {
    weights: WeightSource,
    dsp_lib_dir: String,
    vk_cache_path: Option<PathBuf>,
    moe_top_k: Option<usize>,
}

impl Qwen35StagedFactory {
    pub fn new(
        weights: WeightSource,
        dsp_lib_dir: String,
        vk_cache_path: Option<PathBuf>,
        moe_top_k: Option<usize>,
    ) -> Self {
        Self {
            weights,
            dsp_lib_dir,
            vk_cache_path,
            moe_top_k,
        }
    }
}

impl StagedHybridFactory for Qwen35StagedFactory {
    type PrefillModel = Qwen35VulkanModel;
    type PrefillSession = Qwen35VulkanSession;
    type DecodeModel = Qwen35HexagonModel;
    type DecodeSession = Qwen35HexagonSession;

    fn load_prefill_model(&self, max_ctx: usize) -> Result<Arc<Self::PrefillModel>, String> {
        with_vk_cache_path(self.vk_cache_path.as_deref(), || {
            with_moe_top_k(self.moe_top_k, || Qwen35VulkanModel::load(self.weights.clone(), max_ctx)).map(Arc::new)
        })
    }

    fn create_prefill_session(
        &self,
        model: Arc<Self::PrefillModel>,
        max_ctx: usize,
        _num_threads: usize,
    ) -> Result<Self::PrefillSession, String> {
        Qwen35VulkanSession::new(model, max_ctx)
    }

    fn load_decode_model(&self, max_ctx: usize) -> Result<Arc<Self::DecodeModel>, String> {
        with_moe_top_k(self.moe_top_k, || {
            Qwen35HexagonModel::load(self.weights.clone(), &self.dsp_lib_dir, max_ctx).map(Arc::new)
        })
    }

    fn create_decode_session(
        &self,
        model: Arc<Self::DecodeModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self::DecodeSession, String> {
        Qwen35HexagonSession::new(model, max_ctx, num_threads)
    }

    fn decode_vtcm_bytes(model: &Self::DecodeModel) -> u64 {
        model.vtcm_bytes
    }

    fn decode_accepts_q8_state(&self) -> bool {
        matches!(
            aegon_hexagon::hex_kv_format_from_env(),
            Ok(aegon_core::handoff::KvFormat::Q8G32)
        )
    }
}

pub type Qwen35StagedHybridModel = StagedHybridModel<Qwen35StagedFactory>;
pub type Qwen35StagedHybridSession = StagedHybridSession<Qwen35StagedFactory>;

impl Qwen35StagedHybridModel {
    pub fn load_qwen35(
        weights: WeightSource,
        dsp_lib_dir: String,
        max_ctx: usize,
    ) -> Result<Self, String> {
        Self::load_qwen35_with_vk_cache(weights, dsp_lib_dir, max_ctx, None)
    }

    pub fn load_qwen35_with_vk_cache(
        weights: WeightSource,
        dsp_lib_dir: String,
        max_ctx: usize,
        vk_cache_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        let cfg = weights.load_qwen35_runtime_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let eos_token_ids = cfg.eos_token_ids;
        // Both models load later, so keep the count this load was asked for.
        let moe_top_k = cfg.moe.as_ref().map(|m| m.top_k);
        let factory = Qwen35StagedFactory::new(weights, dsp_lib_dir, vk_cache_path, moe_top_k);
        Ok(Self::new(factory, tokenizer, eos_token_ids, max_ctx))
    }
}

/// Staged hybrid factory for Gemma 4 when simultaneous Vulkan + Hexagon does not fit RAM:
/// Adreno Vulkan prefill -> host export -> full Vulkan drop -> Hexagon v75 decode.
pub struct Gemma4StagedFactory {
    weights: WeightSource,
    dsp_lib_dir: String,
    vk_cache_path: Option<PathBuf>,
}

impl Gemma4StagedFactory {
    pub fn new(weights: WeightSource, dsp_lib_dir: String, vk_cache_path: Option<PathBuf>) -> Self {
        Self {
            weights,
            dsp_lib_dir,
            vk_cache_path,
        }
    }
}

impl StagedHybridFactory for Gemma4StagedFactory {
    type PrefillModel = Gemma4VulkanModel;
    type PrefillSession = Gemma4VulkanSession;
    type DecodeModel = Gemma4HexagonModel;
    type DecodeSession = Gemma4HexagonSession;

    fn load_prefill_model(&self, max_ctx: usize) -> Result<Arc<Self::PrefillModel>, String> {
        with_vk_cache_path(self.vk_cache_path.as_deref(), || {
            Gemma4VulkanModel::load(self.weights.clone(), max_ctx).map(Arc::new)
        })
    }

    fn create_prefill_session(
        &self,
        model: Arc<Self::PrefillModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self::PrefillSession, String> {
        Gemma4VulkanSession::new(model, max_ctx, num_threads)
    }

    fn load_decode_model(&self, max_ctx: usize) -> Result<Arc<Self::DecodeModel>, String> {
        Gemma4HexagonModel::load(self.weights.clone(), &self.dsp_lib_dir, max_ctx).map(Arc::new)
    }

    fn create_decode_session(
        &self,
        model: Arc<Self::DecodeModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self::DecodeSession, String> {
        Gemma4HexagonSession::new(model, max_ctx, num_threads)
    }

    fn decode_vtcm_bytes(model: &Self::DecodeModel) -> u64 {
        model.vtcm_bytes
    }

    fn decode_accepts_q8_state(&self) -> bool {
        matches!(
            aegon_hexagon::hex_kv_format_from_env(),
            Ok(aegon_core::handoff::KvFormat::Q8G32)
        )
    }
}

pub type Gemma4StagedHybridModel = StagedHybridModel<Gemma4StagedFactory>;
pub type Gemma4StagedHybridSession = StagedHybridSession<Gemma4StagedFactory>;

impl Gemma4StagedHybridModel {
    pub fn load_gemma4(
        weights: WeightSource,
        dsp_lib_dir: String,
        max_ctx: usize,
    ) -> Result<Self, String> {
        Self::load_gemma4_with_vk_cache(weights, dsp_lib_dir, max_ctx, None)
    }

    pub fn load_gemma4_with_vk_cache(
        weights: WeightSource,
        dsp_lib_dir: String,
        max_ctx: usize,
        vk_cache_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        let cfg = weights.load_gemma4_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let eos_token_ids = cfg.eos_token_ids;
        let factory = Gemma4StagedFactory::new(weights, dsp_lib_dir, vk_cache_path);
        Ok(Self::new(factory, tokenizer, eos_token_ids, max_ctx))
    }
}

enum SessionStage<DS> {
    Unstarted,
    Decode(DS),
    Failed(String),
}

/// Staged hybrid session: runs one-shot Vulkan prefill -> host export -> full Vulkan drop ->
/// Hexagon init -> state import, then stays exclusively on Hexagon for decode, speculative
/// verification, follow-up turns, and `reset()`.
pub struct StagedHybridSession<F: StagedHybridFactory> {
    model: Arc<StagedHybridModel<F>>,
    max_ctx: usize,
    num_threads: usize,
    config: StagedHybridConfig,
    stage: SessionStage<F::DecodeSession>,
    vtcm_bytes: u64,
    stats: StagedHybridStats,
}

fn fmt_rss_mib(kib: Option<u64>) -> String {
    match kib {
        Some(k) => format!("{:.1} MiB", k as f64 / 1024.0),
        None => "n/a".to_string(),
    }
}

impl<F: StagedHybridFactory> StagedHybridSession<F> {
    pub fn new(
        model: Arc<StagedHybridModel<F>>,
        max_ctx: usize,
        num_threads: usize,
        config: StagedHybridConfig,
    ) -> Result<Self, String> {
        let effective_ctx = max_ctx.min(model.max_ctx);
        let existing_dm = match *model.stage.lock().unwrap_or_else(|e| e.into_inner()) {
            ModelStage::Decode(ref dm) => Some(Arc::clone(dm)),
            ModelStage::Idle => None,
        };

        if let Some(dm) = existing_dm {
            let t_init = Instant::now();
            let ds = model
                .factory
                .create_decode_session_with_speculative(
                    Arc::clone(&dm),
                    effective_ctx,
                    num_threads,
                    config.speculative,
                )
                .map_err(|e| format!("hybrid moe {} session failed: {e}", config.decode_label))?;
            let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
            let vtcm = F::decode_vtcm_bytes(&dm);
            let mut stats = StagedHybridStats::default();
            stats.decode_init_ms = init_ms;
            stats.prefill_released = true;
            stats.skipped_prefill_backend = true;
            stats.rss_after_decode_init_kib =
                read_proc_self_memory_kib().and_then(|m| m.vm_rss_kib);
            if config.verbose {
                eprintln!(
                    "[aegon:hybrid-moe] attached new session directly to resident {} (session_init={:.1} ms, rss={})",
                    config.decode_label,
                    init_ms,
                    fmt_rss_mib(stats.rss_after_decode_init_kib),
                );
            }
            Ok(Self {
                model,
                max_ctx: effective_ctx,
                num_threads,
                config,
                stage: SessionStage::Decode(ds),
                vtcm_bytes: vtcm,
                stats,
            })
        } else {
            Ok(Self {
                model,
                max_ctx: effective_ctx,
                num_threads,
                config,
                stage: SessionStage::Unstarted,
                vtcm_bytes: 0,
                stats: StagedHybridStats::default(),
            })
        }
    }

    #[inline]
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    #[inline]
    pub fn pos(&self) -> usize {
        match &self.stage {
            SessionStage::Decode(ds) => ds.pos(),
            SessionStage::Unstarted | SessionStage::Failed(_) => 0,
        }
    }

    #[inline]
    pub fn logits(&self) -> &[f32] {
        match &self.stage {
            SessionStage::Decode(ds) => ds.logits(),
            SessionStage::Unstarted | SessionStage::Failed(_) => &[],
        }
    }

    #[inline]
    pub fn tokenizer(&self) -> &AegonTokenizer {
        &self.model.tokenizer
    }

    #[inline]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.model.eos_token_ids
    }

    #[inline]
    pub fn vtcm_bytes(&self) -> u64 {
        self.vtcm_bytes
    }

    #[inline]
    pub fn staged_stats(&self) -> &StagedHybridStats {
        &self.stats
    }

    #[inline]
    pub fn handoff_stats(&self) -> HybridHandoffStats {
        self.stats.to_hybrid_handoff_stats()
    }

    #[inline]
    pub fn is_failed(&self) -> bool {
        matches!(self.stage, SessionStage::Failed(_))
    }

    #[inline]
    pub fn decode(&self) -> Option<&F::DecodeSession> {
        match &self.stage {
            SessionStage::Decode(ds) => Some(ds),
            _ => None,
        }
    }

    pub fn yield_npu(&mut self) {
        if let SessionStage::Decode(ds) = &mut self.stage {
            ds.yield_npu();
        }
    }

    /// Reset the session:
    /// - If Hexagon is already active, resets Hexagon in place (Hexagon-only from now on; never
    ///   reloads Vulkan).
    /// - If unstarted, no-op.
    /// - If previously failed, clears failure back to `Unstarted` so a caller can retry cleanly.
    pub fn reset(&mut self) {
        match &mut self.stage {
            SessionStage::Decode(ds) => {
                ds.reset();
                self.stats = StagedHybridStats {
                    prefill_released: true,
                    skipped_prefill_backend: self.stats.skipped_prefill_backend,
                    ..Default::default()
                };
            }
            SessionStage::Unstarted => {
                self.stats = StagedHybridStats::default();
            }
            SessionStage::Failed(_) => {
                self.stage = SessionStage::Unstarted;
                self.stats = StagedHybridStats::default();
            }
        }
    }

    /// Ensure the session has an initialized decode backend (skipping Vulkan).
    fn ensure_decode_direct(&mut self, reason: &str) -> Result<(), String> {
        if let SessionStage::Failed(ref msg) = self.stage {
            return Err(msg.clone());
        }
        if matches!(self.stage, SessionStage::Decode(_)) {
            return Ok(());
        }

        let mut guard = self.model.stage.lock().unwrap_or_else(|e| e.into_inner());
        let t_init = Instant::now();
        let (dm, loaded_model) = match *guard {
            ModelStage::Decode(ref existing) => (Arc::clone(existing), false),
            ModelStage::Idle => {
                let dm = match self.model.factory.load_decode_model(self.model.max_ctx) {
                    Ok(m) => m,
                    Err(e) => {
                        let msg = format!(
                            "hybrid moe {} init failed ({reason}): {e}",
                            self.config.decode_label
                        );
                        self.stats.decode_init_ms += t_init.elapsed().as_secs_f64() * 1e3;
                        self.stage = SessionStage::Failed(msg.clone());
                        return Err(msg);
                    }
                };
                *guard = ModelStage::Decode(Arc::clone(&dm));
                (dm, true)
            }
        };
        drop(guard);

        let ds = match self.model.factory.create_decode_session_with_speculative(
            Arc::clone(&dm),
            self.max_ctx,
            self.num_threads,
            self.config.speculative,
        ) {
            Ok(s) => s,
            Err(e) => {
                let msg = format!(
                    "hybrid moe {} session create failed ({reason}): {e}",
                    self.config.decode_label
                );
                self.stats.decode_init_ms += t_init.elapsed().as_secs_f64() * 1e3;
                self.stage = SessionStage::Failed(msg.clone());
                return Err(msg);
            }
        };
        let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
        let rss_after = read_proc_self_memory_kib().and_then(|m| m.vm_rss_kib);

        self.vtcm_bytes = F::decode_vtcm_bytes(&dm);
        self.stats.decode_init_ms += init_ms;
        self.stats.prefill_released = true;
        self.stats.skipped_prefill_backend = true;
        self.stats.rss_after_decode_init_kib = rss_after;
        self.stage = SessionStage::Decode(ds);

        if self.config.verbose {
            eprintln!(
                "[aegon:hybrid-moe] skipped {} ({reason}); started {} directly (model_loaded={}, init={:.1} ms, rss={})",
                self.config.prefill_label,
                self.config.decode_label,
                loaded_model,
                init_ms,
                fmt_rss_mib(rss_after),
            );
        }
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        match &mut self.stage {
            SessionStage::Failed(msg) => return Err(msg.clone()),
            SessionStage::Decode(ds) => {
                let start_pos = ds.pos();
                let end_pos = start_pos.saturating_add(tokens.len());
                // Reject prompts that fill or exceed max_ctx up front: pos == max_ctx leaves no
                // room to decode the sampled next token (and Gemma 4 Vulkan prefill requires pos + len < max_ctx).
                if end_pos >= self.max_ctx {
                    return Err(format!(
                        "context full: hybrid moe pos={} + prefill={} >= max_ctx={}",
                        start_pos,
                        tokens.len(),
                        self.max_ctx
                    ));
                }
                if self.config.verbose {
                    eprintln!(
                        "[aegon:hybrid-moe] prefill on {} ({} released): {} tok, pos {}->{}",
                        self.config.decode_label,
                        self.config.prefill_label,
                        tokens.len(),
                        start_pos,
                        end_pos
                    );
                }
                ds.prefill_tokens(tokens)?;
                self.stats.prefill_on_decode_tokens += tokens.len() as u64;
                return Ok(());
            }
            SessionStage::Unstarted => {}
        }

        if tokens.len() >= self.max_ctx {
            return Err(format!(
                "context full: hybrid moe pos=0 + prefill={} >= max_ctx={}",
                tokens.len(),
                self.max_ctx
            ));
        }

        // Short prompt: skip Vulkan completely and start directly on Hexagon.
        if tokens.len() < self.config.prefill_min_tokens {
            let reason = format!(
                "prompt {} < min_tokens {}",
                tokens.len(),
                self.config.prefill_min_tokens
            );
            self.ensure_decode_direct(&reason)?;
            let SessionStage::Decode(ds) = &mut self.stage else {
                unreachable!();
            };
            ds.prefill_tokens(tokens)?;
            self.stats.prefill_on_decode_tokens += tokens.len() as u64;
            return Ok(());
        }

        // Hold the model transition lock across the entire Vulkan load -> prefill -> export ->
        // drop -> Hexagon init sequence so two sessions can NEVER have Vulkan and Hexagon
        // co-resident at the same time.
        let mut guard = self.model.stage.lock().unwrap_or_else(|e| e.into_inner());
        if let ModelStage::Decode(ref existing) = *guard {
            let dm = Arc::clone(existing);
            drop(guard);
            let t_init = Instant::now();
            let mut ds = match self.model.factory.create_decode_session_with_speculative(
                Arc::clone(&dm),
                self.max_ctx,
                self.num_threads,
                self.config.speculative,
            ) {
                Ok(s) => s,
                Err(e) => {
                    let msg = format!(
                        "hybrid moe {} session create failed: {e}",
                        self.config.decode_label
                    );
                    self.stage = SessionStage::Failed(msg.clone());
                    return Err(msg);
                }
            };
            let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
            let rss_after = read_proc_self_memory_kib().and_then(|m| m.vm_rss_kib);
            self.vtcm_bytes = F::decode_vtcm_bytes(&dm);
            self.stats.decode_init_ms += init_ms;
            self.stats.prefill_released = true;
            self.stats.skipped_prefill_backend = true;
            self.stats.rss_after_decode_init_kib = rss_after;
            if self.config.verbose {
                eprintln!(
                    "[aegon:hybrid-moe] skipped {} (model already in {} stage); prefilling {} tok on {}",
                    self.config.prefill_label,
                    self.config.decode_label,
                    tokens.len(),
                    self.config.decode_label
                );
            }
            ds.prefill_tokens(tokens)?;
            self.stats.prefill_on_decode_tokens += tokens.len() as u64;
            self.stage = SessionStage::Decode(ds);
            return Ok(());
        }

        // 1. Load prefill backend (Vulkan) model + session.
        let t_load = Instant::now();
        let pm = match self.model.factory.load_prefill_model(self.model.max_ctx) {
            Ok(m) => m,
            Err(e) => {
                let msg = format!(
                    "hybrid moe {} load failed: {e}",
                    self.config.prefill_label
                );
                self.stats.prefill_load_ms += t_load.elapsed().as_secs_f64() * 1e3;
                self.stage = SessionStage::Failed(msg.clone());
                return Err(msg);
            }
        };
        let mut ps = match self.model.factory.create_prefill_session_with_speculative(
            Arc::clone(&pm),
            self.max_ctx,
            self.num_threads,
            self.config.speculative,
        ) {
            Ok(s) => s,
            Err(e) => {
                drop(pm);
                let msg = format!(
                    "hybrid moe {} session create failed: {e}",
                    self.config.prefill_label
                );
                self.stats.prefill_load_ms += t_load.elapsed().as_secs_f64() * 1e3;
                self.stage = SessionStage::Failed(msg.clone());
                return Err(msg);
            }
        };
        let prefill_load_ms = t_load.elapsed().as_secs_f64() * 1e3;

        // 2. Run batched prefill on Vulkan.
        let t_pf = Instant::now();
        if let Err(e) = ps.prefill_tokens(tokens) {
            drop(ps);
            drop(pm);
            let msg = format!(
                "hybrid moe {} prefill failed: {e}",
                self.config.prefill_label
            );
            self.stats.prefill_load_ms += prefill_load_ms;
            self.stats.prefill_exec_ms += t_pf.elapsed().as_secs_f64() * 1e3;
            self.stats.prefill_released = true;
            self.stage = SessionStage::Failed(msg.clone());
            return Err(msg);
        }
        let prefill_exec_ms = t_pf.elapsed().as_secs_f64() * 1e3;

        // 3. Export state to host RAM (prefer Q8_G32 directly when the decode side accepts it).
        let mut handoff = HandoffState::default();
        let t_exp = Instant::now();
        let exp_res = if self.model.factory.decode_accepts_q8_state() {
            match ps.export_state_q8(&mut handoff) {
                Ok(true) => Ok(()),
                Ok(false) => ps.export_state(&mut handoff),
                Err(e) => Err(e),
            }
        } else {
            ps.export_state(&mut handoff)
        };
        if let Err(e) = exp_res {
            drop(ps);
            drop(pm);
            let msg = format!(
                "hybrid moe handoff {}->{} export failed: {e}",
                self.config.prefill_label, self.config.decode_label
            );
            self.stats.prefill_load_ms += prefill_load_ms;
            self.stats.prefill_exec_ms += prefill_exec_ms;
            self.stats.handoff_export_ms += t_exp.elapsed().as_secs_f64() * 1e3;
            self.stats.prefill_released = true;
            self.stage = SessionStage::Failed(msg.clone());
            return Err(msg);
        }
        let export_ms = t_exp.elapsed().as_secs_f64() * 1e3;
        let handoff_bytes = handoff.payload_bytes() as u64;

        // 4. Measure RSS before drop, then FULLY drop Vulkan session AND Vulkan model.
        //    Runtime check (not debug-only): if any external Arc clone to the Vulkan model
        //    survives after dropping the session, refuse to initialize Hexagon so both
        //    models can never be co-resident on a 12 GB device.
        let rss_before_drop = read_proc_self_memory_kib().and_then(|m| m.vm_rss_kib);
        let t_rel = Instant::now();
        drop(ps);
        match Arc::try_unwrap(pm) {
            Ok(owned_pm) => {
                drop(owned_pm);
            }
            Err(shared_pm) => {
                let remaining = Arc::strong_count(&shared_pm).saturating_sub(1);
                drop(shared_pm);
                drop(handoff);
                let release_ms = t_rel.elapsed().as_secs_f64() * 1e3;
                let rss_after_drop = read_proc_self_memory_kib().and_then(|m| m.vm_rss_kib);
                let msg = format!(
                    "hybrid moe {} release incomplete: {remaining} external Arc clone(s) still alive; refusing to initialize {}",
                    self.config.prefill_label, self.config.decode_label
                );
                self.stats.prefill_load_ms += prefill_load_ms;
                self.stats.prefill_exec_ms += prefill_exec_ms;
                self.stats.handoff_export_ms += export_ms;
                self.stats.prefill_release_ms += release_ms;
                self.stats.prefill_released = false;
                self.stats.rss_before_drop_kib = rss_before_drop;
                self.stats.rss_after_drop_kib = rss_after_drop;
                self.stage = SessionStage::Failed(msg.clone());
                return Err(msg);
            }
        }
        let release_ms = t_rel.elapsed().as_secs_f64() * 1e3;
        let rss_after_drop = read_proc_self_memory_kib().and_then(|m| m.vm_rss_kib);

        // 5. ONLY NOW initialize Hexagon model and session.
        let t_init = Instant::now();
        let dm = match self.model.factory.load_decode_model(self.model.max_ctx) {
            Ok(m) => m,
            Err(e) => {
                drop(handoff);
                let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
                let msg = format!(
                    "hybrid moe {} init failed after {} release: {e}",
                    self.config.decode_label, self.config.prefill_label
                );
                self.stats.prefill_load_ms += prefill_load_ms;
                self.stats.prefill_exec_ms += prefill_exec_ms;
                self.stats.handoff_export_ms += export_ms;
                self.stats.prefill_release_ms += release_ms;
                self.stats.decode_init_ms += init_ms;
                self.stats.prefill_released = true;
                self.stats.rss_before_drop_kib = rss_before_drop;
                self.stats.rss_after_drop_kib = rss_after_drop;
                self.stage = SessionStage::Failed(msg.clone());
                return Err(msg);
            }
        };
        let mut ds = match self.model.factory.create_decode_session_with_speculative(
            Arc::clone(&dm),
            self.max_ctx,
            self.num_threads,
            self.config.speculative,
        ) {
            Ok(s) => s,
            Err(e) => {
                drop(handoff);
                drop(dm);
                let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
                let msg = format!(
                    "hybrid moe {} session create failed after {} release: {e}",
                    self.config.decode_label, self.config.prefill_label
                );
                self.stats.prefill_load_ms += prefill_load_ms;
                self.stats.prefill_exec_ms += prefill_exec_ms;
                self.stats.handoff_export_ms += export_ms;
                self.stats.prefill_release_ms += release_ms;
                self.stats.decode_init_ms += init_ms;
                self.stats.prefill_released = true;
                self.stats.rss_before_drop_kib = rss_before_drop;
                self.stats.rss_after_drop_kib = rss_after_drop;
                self.stage = SessionStage::Failed(msg.clone());
                return Err(msg);
            }
        };
        let decode_init_ms = t_init.elapsed().as_secs_f64() * 1e3;
        let rss_after_init = read_proc_self_memory_kib().and_then(|m| m.vm_rss_kib);
        let vtcm = F::decode_vtcm_bytes(&dm);
        *guard = ModelStage::Decode(Arc::clone(&dm));
        drop(guard);

        // 6. Import HandoffState into Hexagon and immediately drop host payload.
        let t_imp = Instant::now();
        let imp_res = ds.import_state(&handoff);
        drop(handoff);
        if let Err(e) = imp_res {
            drop(ds);
            let import_ms = t_imp.elapsed().as_secs_f64() * 1e3;
            let msg = format!(
                "hybrid moe handoff {}->{} import failed: {e}",
                self.config.prefill_label, self.config.decode_label
            );
            self.stats.prefill_load_ms += prefill_load_ms;
            self.stats.prefill_exec_ms += prefill_exec_ms;
            self.stats.handoff_export_ms += export_ms;
            self.stats.handoff_import_ms += import_ms;
            self.stats.prefill_release_ms += release_ms;
            self.stats.decode_init_ms += decode_init_ms;
            self.stats.prefill_released = true;
            self.stats.rss_before_drop_kib = rss_before_drop;
            self.stats.rss_after_drop_kib = rss_after_drop;
            self.stats.rss_after_decode_init_kib = rss_after_init;
            self.stage = SessionStage::Failed(msg.clone());
            return Err(msg);
        }
        let import_ms = t_imp.elapsed().as_secs_f64() * 1e3;

        let got_pos = ds.pos();
        if got_pos != tokens.len() {
            drop(ds);
            let msg = format!(
                "hybrid moe handoff {}->{} position mismatch: expected {}, got {}",
                self.config.prefill_label,
                self.config.decode_label,
                tokens.len(),
                got_pos
            );
            self.stage = SessionStage::Failed(msg.clone());
            return Err(msg);
        }

        self.vtcm_bytes = vtcm;
        self.stats.handoff_count += 1;
        self.stats.prefill_to_decode_count += 1;
        self.stats.prefill_load_ms += prefill_load_ms;
        self.stats.prefill_exec_ms += prefill_exec_ms;
        self.stats.handoff_export_ms += export_ms;
        self.stats.handoff_import_ms += import_ms;
        self.stats.prefill_release_ms += release_ms;
        self.stats.decode_init_ms += decode_init_ms;
        self.stats.total_handoff_bytes += handoff_bytes;
        self.stats.prefill_on_prefill_tokens += tokens.len() as u64;
        self.stats.prefill_released = true;
        self.stats.rss_before_drop_kib = rss_before_drop;
        self.stats.rss_after_drop_kib = rss_after_drop;
        self.stats.rss_after_decode_init_kib = rss_after_init;
        self.stage = SessionStage::Decode(ds);

        if self.config.verbose {
            eprintln!(
                "[aegon:hybrid-moe] staged {}->{}: tokens={} payload={:.2} MiB | load_{}={:.1} ms prefill={:.1} ms export={:.1} ms release_{}={:.1} ms init_{}={:.1} ms import={:.1} ms | rss: before_drop={} after_drop={} after_{}_init={}",
                self.config.prefill_label,
                self.config.decode_label,
                tokens.len(),
                handoff_bytes as f64 / (1024.0 * 1024.0),
                self.config.prefill_label,
                prefill_load_ms,
                prefill_exec_ms,
                export_ms,
                self.config.prefill_label,
                release_ms,
                self.config.decode_label,
                decode_init_ms,
                import_ms,
                fmt_rss_mib(rss_before_drop),
                fmt_rss_mib(rss_after_drop),
                self.config.decode_label,
                fmt_rss_mib(rss_after_init),
            );
        }

        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        if matches!(self.stage, SessionStage::Unstarted) {
            self.ensure_decode_direct("single-token decode before prefill")?;
        }
        match &mut self.stage {
            SessionStage::Failed(msg) => Err(msg.clone()),
            SessionStage::Decode(ds) => {
                let cur = ds.pos();
                if cur >= self.max_ctx {
                    return Err(format!(
                        "context full: hybrid moe pos={} >= max_ctx={}",
                        cur, self.max_ctx
                    ));
                }
                ds.forward_token(token_id, compute_logits)
            }
            SessionStage::Unstarted => unreachable!(),
        }
    }

    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        if matches!(self.stage, SessionStage::Unstarted) {
            self.ensure_decode_direct("single-token decode before prefill")?;
        }
        match &mut self.stage {
            SessionStage::Failed(msg) => Err(msg.clone()),
            SessionStage::Decode(ds) => {
                let cur = ds.pos();
                if cur >= self.max_ctx {
                    return Err(format!(
                        "context full: hybrid moe pos={} >= max_ctx={}",
                        cur, self.max_ctx
                    ));
                }
                ds.forward_token_argmax(token_id)
            }
            SessionStage::Unstarted => unreachable!(),
        }
    }

    pub fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        match &mut self.stage {
            SessionStage::Failed(msg) => Err(msg.clone()),
            SessionStage::Unstarted => {
                Err("hybrid moe forward_verify_argmax called before decode init".into())
            }
            SessionStage::Decode(ds) => {
                let cur = ds.pos();
                if cur.saturating_add(tokens.len()) > self.max_ctx {
                    return Err(format!(
                        "context full: hybrid moe verify pos={} + batch={} > max_ctx={}",
                        cur,
                        tokens.len(),
                        self.max_ctx
                    ));
                }
                ds.forward_verify_argmax(tokens, out_ids)
            }
        }
    }

    pub fn speculative_room(&self) -> usize {
        self.speculative_room_up_to(3)
    }

    /// Maximum draft tokens (`0..=max_k`) supported by the decode backend within `max_ctx`,
    /// stepping down when the backend's verify batch cap is smaller than `1 + max_k`.
    pub fn speculative_room_up_to(&self, max_k: usize) -> usize {
        let SessionStage::Decode(ds) = &self.stage else {
            return 0;
        };
        let mut r = self.max_ctx.saturating_sub(ds.pos() + 1).min(max_k);
        while r >= 1 && !ds.can_speculative_verify(1 + r) {
            r -= 1;
        }
        r
    }

    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        match &mut self.stage {
            SessionStage::Failed(msg) => Err(msg.clone()),
            SessionStage::Unstarted => {
                Err("hybrid moe forward_verify_batch called before decode init".into())
            }
            SessionStage::Decode(ds) => {
                let cur = ds.pos();
                if cur.saturating_add(tokens.len()) > self.max_ctx {
                    return Err(format!(
                        "context full: hybrid moe verify pos={} + batch={} > max_ctx={}",
                        cur,
                        tokens.len(),
                        self.max_ctx
                    ));
                }
                ds.forward_verify_batch(tokens, out_logits)
            }
        }
    }

    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        match &mut self.stage {
            SessionStage::Failed(msg) => Err(msg.clone()),
            SessionStage::Unstarted => {
                Err("hybrid moe commit_verify called before decode init".into())
            }
            SessionStage::Decode(ds) => ds.commit_verify(batch_len, keep_tokens),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::handoff::{KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState};
    use aegon_core::quant::f32_to_f16;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const MOCK_VOCAB: usize = 32;

    #[derive(Default)]
    struct LifecycleLog {
        events: Mutex<Vec<&'static str>>,
        prefill_models_live: AtomicUsize,
        prefill_sessions_live: AtomicUsize,
        decode_models_live: AtomicUsize,
        decode_sessions_live: AtomicUsize,
        prefill_loads: AtomicUsize,
        decode_loads: AtomicUsize,
        ever_both_resident: AtomicBool,
    }

    impl LifecycleLog {
        fn record(&self, ev: &'static str) {
            self.events.lock().unwrap().push(ev);
        }

        fn check_non_overlap(&self) {
            let p_live = self.prefill_models_live.load(Ordering::SeqCst)
                + self.prefill_sessions_live.load(Ordering::SeqCst);
            let d_live = self.decode_models_live.load(Ordering::SeqCst)
                + self.decode_sessions_live.load(Ordering::SeqCst);
            if p_live > 0 && d_live > 0 {
                self.ever_both_resident.store(true, Ordering::SeqCst);
            }
        }

        fn snapshot(&self) -> Vec<&'static str> {
            self.events.lock().unwrap().clone()
        }
    }

    struct MockModel {
        is_prefill: bool,
        vtcm: u64,
        log: Arc<LifecycleLog>,
    }

    impl Drop for MockModel {
        fn drop(&mut self) {
            if self.is_prefill {
                self.log.prefill_models_live.fetch_sub(1, Ordering::SeqCst);
                self.log.record("prefill_model_drop");
            } else {
                self.log.decode_models_live.fetch_sub(1, Ordering::SeqCst);
                self.log.record("decode_model_drop");
            }
        }
    }

    struct MockSession {
        is_prefill: bool,
        max_ctx: usize,
        max_verify_batch: usize,
        pos: usize,
        history: Vec<u32>,
        ple_prev: [u32; 2],
        state_acc: f32,
        logits: Vec<f32>,
        verify_snaps: Vec<(usize, [u32; 2], f32)>,
        _model: Arc<MockModel>,
        log: Arc<LifecycleLog>,
    }

    impl Drop for MockSession {
        fn drop(&mut self) {
            if self.is_prefill {
                self.log.prefill_sessions_live.fetch_sub(1, Ordering::SeqCst);
                self.log.record("prefill_session_drop");
            } else {
                self.log.decode_sessions_live.fetch_sub(1, Ordering::SeqCst);
                self.log.record("decode_session_drop");
            }
        }
    }

    impl MockSession {
        fn step(&mut self, tok: u32, compute_logits: bool) -> Result<(), String> {
            if self.pos >= self.max_ctx {
                return Err(format!("mock ctx full: {} >= {}", self.pos, self.max_ctx));
            }
            let ngram_mix = (tok ^ self.ple_prev[1].wrapping_mul(3) ^ self.ple_prev[0].wrapping_mul(7)) & 0xFF;
            self.ple_prev = [self.ple_prev[1], tok];
            self.history.push(tok);
            self.pos += 1;
            self.state_acc = (self.state_acc * 0.75
                + (tok as f32) * 0.125
                + (ngram_mix as f32) * 0.03125
                + (self.pos as f32) * 0.0625)
                .rem_euclid(512.0);
            if compute_logits {
                self.recompute_logits();
            }
            Ok(())
        }

        fn recompute_logits(&mut self) {
            let best = ((self.state_acc * 11.0) as usize + self.pos * 5) % MOCK_VOCAB;
            for (i, l) in self.logits.iter_mut().enumerate() {
                *l = if i == best { 12.0 } else { -(i as f32) * 0.02 };
            }
        }
    }

    impl KvStateHandoff for MockSession {
        fn handoff_arch(&self) -> &'static str {
            "qwen4_moe"
        }

        fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
            self.log.record("export_state");
            out.arch = "qwen4_moe".into();
            out.pos = self.pos;
            let mut kv = KvLayerF16::new(1, 4, self.max_ctx, false);
            for (p, &tok) in self.history.iter().enumerate() {
                let o = kv.offset(0, p);
                kv.k[o] = tok as u16;
                kv.v[o] = f32_to_f16(p as f32);
            }
            out.layers = vec![
                LayerState::Kv(kv),
                LayerState::Recurrent(RecurrentLayerState {
                    conv: vec![self.state_acc],
                    s: vec![self.ple_prev[0] as f32, self.ple_prev[1] as f32],
                }),
            ];
            out.logits = self.logits.clone();
            Ok(())
        }

        fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
            self.log.record("export_state_q8");
            out.arch = "qwen4_moe".into();
            out.pos = self.pos;
            let mut kv = aegon_core::handoff::KvLayerQ8::new(1, 64, self.pos.max(1), false);
            for (p, &tok) in self.history.iter().enumerate() {
                let o = p * 64;
                kv.k[o] = (tok & 0xFF) as u8;
                kv.k_sc[p * 2] = (tok >> 8) as u16;
            }
            out.layers = vec![
                LayerState::KvQ8(kv),
                LayerState::Recurrent(RecurrentLayerState {
                    conv: vec![self.state_acc],
                    s: vec![self.ple_prev[0] as f32, self.ple_prev[1] as f32],
                }),
            ];
            out.logits = self.logits.clone();
            Ok(true)
        }

        fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
            self.log.record("import_state");
            if st.arch != "qwen4_moe" {
                return Err(format!("arch mismatch: {}", st.arch));
            }
            self.pos = st.pos;
            self.history.clear();
            match &st.layers[0] {
                LayerState::Kv(kv) => {
                    for p in 0..st.pos {
                        self.history.push(kv.k[kv.offset(0, p)] as u32);
                    }
                }
                LayerState::KvQ8(kv) => {
                    self.log.record("import_state_q8");
                    for p in 0..st.pos {
                        let tok = (kv.k[p * 64] as u32) | ((kv.k_sc[p * 2] as u32) << 8);
                        self.history.push(tok);
                    }
                }
                _ => {}
            }
            if let LayerState::Recurrent(r) = &st.layers[1] {
                self.state_acc = r.conv[0];
                self.ple_prev = [r.s[0] as u32, r.s[1] as u32];
            }
            self.logits = st.logits.clone();
            Ok(())
        }
    }

    impl HybridBackendSession for MockSession {
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset(&mut self) {
            self.pos = 0;
            self.history.clear();
            self.ple_prev = [99, 99];
            self.state_acc = 0.0;
            self.logits.fill(0.0);
            self.verify_snaps.clear();
        }
        fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
            self.log.record(if self.is_prefill {
                "prefill_run"
            } else {
                "decode_prefill_run"
            });
            for (i, &t) in tokens.iter().enumerate() {
                self.step(t, i + 1 == tokens.len())?;
            }
            Ok(())
        }
        fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
            self.log.record("decode_step");
            self.step(token_id, compute_logits)
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
        fn can_speculative_verify(&self, batch_len: usize) -> bool {
            !self.is_prefill
                && batch_len >= 1
                && batch_len <= self.max_verify_batch
                && self.pos + batch_len <= self.max_ctx
        }
        fn forward_verify_batch(
            &mut self,
            tokens: &[u32],
            out_logits: &mut Vec<Vec<f32>>,
        ) -> Result<(), String> {
            self.verify_snaps.clear();
            out_logits.resize_with(tokens.len(), || vec![0.0; MOCK_VOCAB]);
            for (i, &t) in tokens.iter().enumerate() {
                self.step(t, true)?;
                self.verify_snaps.push((self.pos, self.ple_prev, self.state_acc));
                out_logits[i].copy_from_slice(&self.logits);
            }
            Ok(())
        }
        fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
            assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
            let (p, ple, acc) = self.verify_snaps[keep_tokens - 1];
            self.pos = p;
            self.history.truncate(p);
            self.ple_prev = ple;
            self.state_acc = acc;
            self.recompute_logits();
            Ok(())
        }
    }

    struct MockFactory {
        log: Arc<LifecycleLog>,
        max_verify_batch: AtomicUsize,
        fail_prefill_load: AtomicBool,
        fail_decode_load: AtomicBool,
        fail_decode_session: AtomicBool,
        retain_prefill_clone: AtomicBool,
        retained_prefill: Mutex<Option<Arc<MockModel>>>,
        decode_accepts_q8: AtomicBool,
    }

    impl MockFactory {
        fn new(log: Arc<LifecycleLog>) -> Self {
            Self {
                log,
                max_verify_batch: AtomicUsize::new(4),
                fail_prefill_load: AtomicBool::new(false),
                fail_decode_load: AtomicBool::new(false),
                fail_decode_session: AtomicBool::new(false),
                retain_prefill_clone: AtomicBool::new(false),
                retained_prefill: Mutex::new(None),
                decode_accepts_q8: AtomicBool::new(false),
            }
        }
    }

    impl StagedHybridFactory for MockFactory {
        type PrefillModel = MockModel;
        type PrefillSession = MockSession;
        type DecodeModel = MockModel;
        type DecodeSession = MockSession;

        fn load_prefill_model(&self, _max_ctx: usize) -> Result<Arc<MockModel>, String> {
            self.log.record("prefill_model_load");
            if self.fail_prefill_load.load(Ordering::SeqCst) {
                return Err("simulated vulkan OOM".into());
            }
            self.log.prefill_loads.fetch_add(1, Ordering::SeqCst);
            self.log.prefill_models_live.fetch_add(1, Ordering::SeqCst);
            self.log.check_non_overlap();
            let m = Arc::new(MockModel {
                is_prefill: true,
                vtcm: 0,
                log: Arc::clone(&self.log),
            });
            if self.retain_prefill_clone.load(Ordering::SeqCst) {
                *self.retained_prefill.lock().unwrap() = Some(Arc::clone(&m));
            }
            Ok(m)
        }

        fn create_prefill_session(
            &self,
            model: Arc<MockModel>,
            max_ctx: usize,
            _num_threads: usize,
        ) -> Result<MockSession, String> {
            self.log.record("prefill_session_new");
            self.log.prefill_sessions_live.fetch_add(1, Ordering::SeqCst);
            self.log.check_non_overlap();
            Ok(MockSession {
                is_prefill: true,
                max_ctx,
                max_verify_batch: self.max_verify_batch.load(Ordering::SeqCst),
                pos: 0,
                history: Vec::new(),
                ple_prev: [99, 99],
                state_acc: 0.0,
                logits: vec![0.0; MOCK_VOCAB],
                verify_snaps: Vec::new(),
                _model: model,
                log: Arc::clone(&self.log),
            })
        }

        fn load_decode_model(&self, _max_ctx: usize) -> Result<Arc<MockModel>, String> {
            self.log.record("decode_model_load");
            // Critical invariant check: Vulkan MUST already be dropped BEFORE Hexagon init starts!
            assert_eq!(
                self.log.prefill_models_live.load(Ordering::SeqCst),
                0,
                "prefill model still live when decode model init started"
            );
            assert_eq!(
                self.log.prefill_sessions_live.load(Ordering::SeqCst),
                0,
                "prefill session still live when decode model init started"
            );
            if self.fail_decode_load.load(Ordering::SeqCst) {
                return Err("simulated hexagon FastRPC open failed".into());
            }
            self.log.decode_loads.fetch_add(1, Ordering::SeqCst);
            self.log.decode_models_live.fetch_add(1, Ordering::SeqCst);
            self.log.check_non_overlap();
            Ok(Arc::new(MockModel {
                is_prefill: false,
                vtcm: 8 * 1024 * 1024,
                log: Arc::clone(&self.log),
            }))
        }

        fn create_decode_session(
            &self,
            model: Arc<MockModel>,
            max_ctx: usize,
            _num_threads: usize,
        ) -> Result<MockSession, String> {
            self.log.record("decode_session_new");
            if self.fail_decode_session.load(Ordering::SeqCst) {
                return Err("simulated hexagon rpcmem alloc failed".into());
            }
            self.log.decode_sessions_live.fetch_add(1, Ordering::SeqCst);
            self.log.check_non_overlap();
            Ok(MockSession {
                is_prefill: false,
                max_ctx,
                max_verify_batch: self.max_verify_batch.load(Ordering::SeqCst),
                pos: 0,
                history: Vec::new(),
                ple_prev: [99, 99],
                state_acc: 0.0,
                logits: vec![0.0; MOCK_VOCAB],
                verify_snaps: Vec::new(),
                _model: model,
                log: Arc::clone(&self.log),
            })
        }

        fn decode_vtcm_bytes(model: &MockModel) -> u64 {
            model.vtcm
        }

        fn decode_accepts_q8_state(&self) -> bool {
            self.decode_accepts_q8.load(Ordering::SeqCst)
        }
    }

    fn dummy_tokenizer() -> AegonTokenizer {
        AegonTokenizer {
            vocab: vec!["<eos>".into(), "a".into(), "b".into()],
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 0,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::SentencePiece,
        }
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    #[test]
    fn staged_order_strictly_drops_prefill_before_decode_init_and_matches_reference() {
        let log = Arc::new(LifecycleLog::default());
        let model = Arc::new(StagedHybridModel::new(
            MockFactory::new(Arc::clone(&log)),
            dummy_tokenizer(),
            vec![0],
            256,
        ));

        let cfg = StagedHybridConfig {
            prefill_min_tokens: 16,
            verbose: true,
            prefill_label: "mock_vk",
            decode_label: "mock_hex",
            speculative: true,
        };
        let mut sess = StagedHybridSession::new(Arc::clone(&model), 256, 0, cfg).unwrap();

        let prompt: Vec<u32> = (1..=40).map(|i| i % 29).collect();
        sess.prefill_tokens(&prompt).unwrap();

        // Exact lifecycle order check: prefill session + model dropped BEFORE decode model load!
        let evs = log.snapshot();
        assert_eq!(
            evs,
            vec![
                "prefill_model_load",
                "prefill_session_new",
                "prefill_run",
                "export_state",
                "prefill_session_drop",
                "prefill_model_drop",
                "decode_model_load",
                "decode_session_new",
                "import_state",
            ]
        );
        assert!(!log.ever_both_resident.load(Ordering::SeqCst));
        assert_eq!(log.prefill_models_live.load(Ordering::SeqCst), 0);
        assert_eq!(log.prefill_sessions_live.load(Ordering::SeqCst), 0);
        assert_eq!(log.decode_models_live.load(Ordering::SeqCst), 1);
        assert_eq!(log.decode_sessions_live.load(Ordering::SeqCst), 1);
        assert_eq!(sess.vtcm_bytes(), 8 * 1024 * 1024);

        // Compare logits & continued decode + turn 2 against uninterrupted reference.
        let ref_log = Arc::new(LifecycleLog::default());
        let ref_model = Arc::new(MockModel {
            is_prefill: false,
            vtcm: 0,
            log: Arc::clone(&ref_log),
        });
        let mut reference = MockSession {
            is_prefill: false,
            max_ctx: 256,
            max_verify_batch: 4,
            pos: 0,
            history: Vec::new(),
            ple_prev: [99, 99],
            state_acc: 0.0,
            logits: vec![0.0; MOCK_VOCAB],
            verify_snaps: Vec::new(),
            _model: ref_model,
            log: ref_log,
        };
        reference.prefill_tokens(&prompt).unwrap();
        assert_eq!(sess.logits(), reference.logits());

        let mut tok = argmax(sess.logits());
        for _ in 0..10 {
            sess.forward_token(tok, true).unwrap();
            reference.forward_token(tok, true).unwrap();
            assert_eq!(sess.logits(), reference.logits());
            tok = argmax(sess.logits());
        }

        // Turn 2 (even >= prefill_min_tokens) stays strictly on decode backend!
        let turn2: Vec<u32> = (5..=25).collect();
        sess.prefill_tokens(&turn2).unwrap();
        reference.prefill_tokens(&turn2).unwrap();
        assert_eq!(sess.logits(), reference.logits());
        assert_eq!(log.prefill_loads.load(Ordering::SeqCst), 1);
        assert_eq!(sess.staged_stats().prefill_on_prefill_tokens, 40);
        assert_eq!(sess.staged_stats().prefill_on_decode_tokens, 21);
        assert!(sess.staged_stats().prefill_released);
        assert!(sess.staged_stats().rss_before_drop_kib.is_some());
        assert!(sess.staged_stats().rss_after_drop_kib.is_some());
        assert!(sess.staged_stats().rss_after_decode_init_kib.is_some());
    }

    #[test]
    fn short_prompt_skips_prefill_backend_entirely() {
        let log = Arc::new(LifecycleLog::default());
        let model = Arc::new(StagedHybridModel::new(
            MockFactory::new(Arc::clone(&log)),
            dummy_tokenizer(),
            vec![0],
            256,
        ));
        let cfg = StagedHybridConfig {
            prefill_min_tokens: 32,
            verbose: false,
            ..Default::default()
        };
        let mut sess = StagedHybridSession::new(Arc::clone(&model), 256, 0, cfg).unwrap();
        let short: Vec<u32> = (1..=10).collect();
        sess.prefill_tokens(&short).unwrap();

        assert_eq!(log.prefill_loads.load(Ordering::SeqCst), 0);
        assert_eq!(log.decode_loads.load(Ordering::SeqCst), 1);
        assert!(sess.staged_stats().skipped_prefill_backend);
        assert_eq!(sess.staged_stats().handoff_count, 0);
        assert_eq!(sess.staged_stats().prefill_on_decode_tokens, 10);
        assert_eq!(sess.pos(), 10);
    }

    #[test]
    fn reset_after_release_stays_on_decode_backend_only() {
        let log = Arc::new(LifecycleLog::default());
        let model = Arc::new(StagedHybridModel::new(
            MockFactory::new(Arc::clone(&log)),
            dummy_tokenizer(),
            vec![0],
            256,
        ));
        let cfg = StagedHybridConfig {
            prefill_min_tokens: 8,
            verbose: false,
            ..Default::default()
        };
        let mut sess = StagedHybridSession::new(Arc::clone(&model), 256, 0, cfg).unwrap();
        sess.prefill_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).unwrap();
        assert_eq!(log.prefill_loads.load(Ordering::SeqCst), 1);
        assert_eq!(sess.pos(), 10);

        sess.reset();
        assert_eq!(sess.pos(), 0);
        assert!(sess.staged_stats().prefill_released);

        // Even a long prompt after reset runs on decode backend (never reloads Vulkan).
        let long2: Vec<u32> = (1..=20).collect();
        sess.prefill_tokens(&long2).unwrap();
        assert_eq!(log.prefill_loads.load(Ordering::SeqCst), 1);
        assert_eq!(sess.pos(), 20);
        assert_eq!(sess.staged_stats().prefill_on_decode_tokens, 20);
    }

    #[test]
    fn multiple_sessions_on_one_model_never_overlap_backends() {
        let log = Arc::new(LifecycleLog::default());
        let model = Arc::new(StagedHybridModel::new(
            MockFactory::new(Arc::clone(&log)),
            dummy_tokenizer(),
            vec![0],
            256,
        ));
        let cfg = StagedHybridConfig {
            prefill_min_tokens: 8,
            verbose: false,
            ..Default::default()
        };

        // Create two sessions while model is Idle.
        let mut s1 = StagedHybridSession::new(Arc::clone(&model), 256, 0, cfg.clone()).unwrap();
        let mut s2 = StagedHybridSession::new(Arc::clone(&model), 256, 0, cfg.clone()).unwrap();

        // s1 triggers staged prefill -> drop -> decode init.
        s1.prefill_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        assert_eq!(log.prefill_loads.load(Ordering::SeqCst), 1);
        assert_eq!(log.decode_loads.load(Ordering::SeqCst), 1);

        // s2 prefills long prompt: must attach directly to resident decode model, NEVER reload Vulkan!
        s2.prefill_tokens(&[10, 11, 12, 13, 14, 15, 16, 17, 18]).unwrap();
        assert_eq!(log.prefill_loads.load(Ordering::SeqCst), 1);
        assert_eq!(log.decode_loads.load(Ordering::SeqCst), 1);
        assert!(!log.ever_both_resident.load(Ordering::SeqCst));
        assert!(s2.staged_stats().skipped_prefill_backend);

        // s3 created after decode is already resident attaches immediately.
        let s3 = StagedHybridSession::new(Arc::clone(&model), 256, 0, cfg).unwrap();
        assert_eq!(s3.vtcm_bytes(), 8 * 1024 * 1024);
        assert_eq!(log.prefill_loads.load(Ordering::SeqCst), 1);
        assert_eq!(log.decode_loads.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn decode_init_failure_after_prefill_drop_returns_clear_error_with_no_crash() {
        let log = Arc::new(LifecycleLog::default());
        let factory = MockFactory::new(Arc::clone(&log));
        factory.fail_decode_load.store(true, Ordering::SeqCst);
        let model = Arc::new(StagedHybridModel::new(
            factory,
            dummy_tokenizer(),
            vec![0],
            256,
        ));
        let cfg = StagedHybridConfig {
            prefill_min_tokens: 4,
            verbose: false,
            ..Default::default()
        };
        let mut sess = StagedHybridSession::new(Arc::clone(&model), 256, 0, cfg).unwrap();

        let err = sess.prefill_tokens(&[1, 2, 3, 4, 5]).unwrap_err();
        assert!(
            err.contains("init failed after vulkan release"),
            "unexpected error: {err}"
        );
        assert!(sess.is_failed());
        assert_eq!(log.prefill_models_live.load(Ordering::SeqCst), 0);
        assert_eq!(log.prefill_sessions_live.load(Ordering::SeqCst), 0);
        assert_eq!(log.decode_models_live.load(Ordering::SeqCst), 0);
        assert!(!model.has_decode_model());

        // Follow-up calls fail cleanly with no crash or fake success.
        assert_eq!(sess.pos(), 0);
        assert!(sess.logits().is_empty());
        assert_eq!(sess.speculative_room(), 0);
        assert!(sess.forward_token(1, true).is_err());
        assert!(sess.prefill_tokens(&[1]).is_err());
    }

    #[test]
    fn prefill_load_failure_and_decode_session_failure_are_clean() {
        // 1. Vulkan load fails
        let log1 = Arc::new(LifecycleLog::default());
        let f1 = MockFactory::new(Arc::clone(&log1));
        f1.fail_prefill_load.store(true, Ordering::SeqCst);
        let m1 = Arc::new(StagedHybridModel::new(f1, dummy_tokenizer(), vec![0], 64));
        let mut s1 = StagedHybridSession::new(
            Arc::clone(&m1),
            64,
            0,
            StagedHybridConfig { prefill_min_tokens: 4, ..Default::default() },
        )
        .unwrap();
        let e1 = s1.prefill_tokens(&[1, 2, 3, 4]).unwrap_err();
        assert!(e1.contains("load failed"), "unexpected: {e1}");
        assert_eq!(log1.prefill_models_live.load(Ordering::SeqCst), 0);
        assert_eq!(log1.decode_models_live.load(Ordering::SeqCst), 0);

        // 2. Hexagon session create fails after Vulkan dropped
        let log2 = Arc::new(LifecycleLog::default());
        let f2 = MockFactory::new(Arc::clone(&log2));
        f2.fail_decode_session.store(true, Ordering::SeqCst);
        let m2 = Arc::new(StagedHybridModel::new(f2, dummy_tokenizer(), vec![0], 64));
        let mut s2 = StagedHybridSession::new(
            Arc::clone(&m2),
            64,
            0,
            StagedHybridConfig { prefill_min_tokens: 4, ..Default::default() },
        )
        .unwrap();
        let e2 = s2.prefill_tokens(&[1, 2, 3, 4]).unwrap_err();
        assert!(e2.contains("session create failed after vulkan release"), "unexpected: {e2}");
        assert_eq!(log2.prefill_models_live.load(Ordering::SeqCst), 0);
        assert_eq!(log2.decode_models_live.load(Ordering::SeqCst), 0);
        assert!(!m2.has_decode_model());
    }

    #[test]
    fn surviving_prefill_model_arc_blocks_decode_init_and_enters_failed_stage() {
        let log = Arc::new(LifecycleLog::default());
        let factory = MockFactory::new(Arc::clone(&log));
        factory.retain_prefill_clone.store(true, Ordering::SeqCst);
        let model = Arc::new(StagedHybridModel::new(
            factory,
            dummy_tokenizer(),
            vec![0],
            256,
        ));
        let cfg = StagedHybridConfig {
            prefill_min_tokens: 4,
            verbose: false,
            ..Default::default()
        };
        let mut sess = StagedHybridSession::new(Arc::clone(&model), 256, 0, cfg).unwrap();

        let err = sess.prefill_tokens(&[1, 2, 3, 4, 5]).unwrap_err();
        assert!(
            err.contains("release incomplete") && err.contains("refusing to initialize hexagon"),
            "unexpected error: {err}"
        );
        // Critical invariant: decode backend was NEVER initialized while Vulkan Arc survived!
        assert_eq!(log.decode_loads.load(Ordering::SeqCst), 0);
        assert_eq!(log.decode_models_live.load(Ordering::SeqCst), 0);
        assert_eq!(log.prefill_sessions_live.load(Ordering::SeqCst), 0);
        assert_eq!(log.prefill_models_live.load(Ordering::SeqCst), 1);
        assert!(!log.ever_both_resident.load(Ordering::SeqCst));
        assert!(!model.has_decode_model());
        assert!(sess.is_failed());
        assert!(!sess.staged_stats().prefill_released);

        // Subsequent calls fail cleanly with no crash or fake success.
        assert_eq!(sess.pos(), 0);
        assert!(sess.logits().is_empty());
        assert_eq!(sess.speculative_room(), 0);
        assert!(sess.forward_token(1, true).is_err());
        assert!(sess.prefill_tokens(&[1]).is_err());
    }

    #[test]
    fn prefill_tokens_rejects_exact_max_ctx_before_loading_backends() {
        let log = Arc::new(LifecycleLog::default());
        let model = Arc::new(StagedHybridModel::new(
            MockFactory::new(Arc::clone(&log)),
            dummy_tokenizer(),
            vec![0],
            16,
        ));
        let cfg = StagedHybridConfig {
            prefill_min_tokens: 4,
            verbose: false,
            ..Default::default()
        };
        let mut sess = StagedHybridSession::new(Arc::clone(&model), 16, 0, cfg).unwrap();

        // Exact max_ctx prompt while Unstarted must fail before loading Vulkan or Hexagon.
        let full_prompt: Vec<u32> = (1..=16).collect();
        let err = sess.prefill_tokens(&full_prompt).unwrap_err();
        assert!(err.contains("context full"), "unexpected error: {err}");
        assert!(!sess.is_failed());
        assert_eq!(log.prefill_loads.load(Ordering::SeqCst), 0);
        assert_eq!(log.decode_loads.load(Ordering::SeqCst), 0);

        // Prompt leaving room for at least 1 decoded token succeeds.
        let ok_prompt: Vec<u32> = (1..=10).collect();
        sess.prefill_tokens(&ok_prompt).unwrap();
        assert_eq!(sess.pos(), 10);

        // Follow-up filling exact max_ctx in Decode stage must also be rejected.
        let fill_rest: Vec<u32> = (11..=16).collect();
        let err2 = sess.prefill_tokens(&fill_rest).unwrap_err();
        assert!(err2.contains("context full"), "unexpected error: {err2}");
        assert_eq!(sess.pos(), 10);
    }

    #[test]
    fn speculative_room_steps_down_against_verify_cap_and_max_k() {
        let log = Arc::new(LifecycleLog::default());
        let factory = MockFactory::new(Arc::clone(&log));
        // Verify cap = 3 (K <= 2), so batch=4 (K=3) is unsupported while K=2 is valid.
        factory.max_verify_batch.store(3, Ordering::SeqCst);
        let model = Arc::new(StagedHybridModel::new(factory, dummy_tokenizer(), vec![0], 32));
        let cfg = StagedHybridConfig {
            prefill_min_tokens: 4,
            verbose: false,
            ..Default::default()
        };
        let mut sess = StagedHybridSession::new(Arc::clone(&model), 32, 0, cfg).unwrap();
        sess.prefill_tokens(&[1, 2, 3, 4]).unwrap();
        assert_eq!(sess.speculative_room(), 2);
        assert_eq!(sess.speculative_room_up_to(7), 2);

        // With verify cap = 8, speculative_room_up_to(7) reaches 7 while default speculative_room() stays 3.
        let log2 = Arc::new(LifecycleLog::default());
        let factory2 = MockFactory::new(Arc::clone(&log2));
        factory2.max_verify_batch.store(8, Ordering::SeqCst);
        let model2 = Arc::new(StagedHybridModel::new(factory2, dummy_tokenizer(), vec![0], 32));
        let mut sess2 = StagedHybridSession::new(
            Arc::clone(&model2),
            32,
            0,
            StagedHybridConfig { prefill_min_tokens: 4, verbose: false, ..Default::default() },
        )
        .unwrap();
        sess2.prefill_tokens(&[1, 2, 3, 4]).unwrap();
        assert_eq!(sess2.speculative_room(), 3);
        assert_eq!(sess2.speculative_room_up_to(7), 7);

        // Near max_ctx: pos = 28 -> max_ctx - (pos + 1) = 3.
        let more: Vec<u32> = (5..=28).collect();
        sess2.prefill_tokens(&more).unwrap();
        assert_eq!(sess2.pos(), 28);
        assert_eq!(sess2.speculative_room_up_to(7), 3);
    }

    #[test]
    fn staged_handoff_uses_export_state_q8_when_decode_accepts_q8() {
        let log = Arc::new(LifecycleLog::default());
        let factory = MockFactory::new(Arc::clone(&log));
        factory.decode_accepts_q8.store(true, Ordering::SeqCst);
        let model = Arc::new(StagedHybridModel::new(factory, dummy_tokenizer(), vec![0], 64));
        let mut sess = StagedHybridSession::new(
            Arc::clone(&model),
            64,
            0,
            StagedHybridConfig { prefill_min_tokens: 4, verbose: false, ..Default::default() },
        )
        .unwrap();
        let prompt: Vec<u32> = (1..=10).collect();
        sess.prefill_tokens(&prompt).unwrap();
        assert!(!log.ever_both_resident.load(Ordering::SeqCst));
        let evs = log.snapshot();
        assert!(evs.contains(&"export_state_q8"), "expected export_state_q8 in {evs:?}");
        assert!(!evs.contains(&"export_state"), "should not fall back to export_state: {evs:?}");
        assert!(evs.contains(&"import_state_q8"), "expected import_state_q8 in {evs:?}");
        assert_eq!(sess.pos(), 10);
    }
}
