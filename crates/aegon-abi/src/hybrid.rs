//! Generic hybrid prefill+decode session engine (e.g. Adreno Vulkan prefill + Hexagon v75 decode).
//!
//! Operates strictly against [`aegon_core::handoff::KvStateHandoff`] and [`HybridBackendSession`],
//! keeping control flow, multi-turn synchronization, memory release (`AEGON_HYBRID_KEEP_VK`),
//! context-limit enforcement, and speculative-decode delegation independent of concrete backends.
//!
//! ## Environment Knobs
//! - `AEGON_HYBRID_KEEP_VK` (default `1`):
//!   - `1` (true): keep the Vulkan model and session resident across turns for fast multi-turn
//!     prefill (resyncing Hexagon → Vulkan before long follow-up prompts).
//!   - `0` (false): after the first Vulkan prefill + handoff, drop the Vulkan session, release
//!     the reusable `HandoffState` staging buffers, and drop the Vulkan model's weight slabs
//!     if no other live session holds an `Arc` to it. Subsequent turns prefill directly on Hexagon.
//! - `AEGON_HYBRID_PREFILL_MIN_TOKENS` (default `32`):
//!   - Prefill chunks shorter than this threshold run directly on the decode backend (Hexagon)
//!     without incurring a state handoff.
//!   - Prefill chunks `>=` this threshold run on the prefill backend (Vulkan) when resident.
//! - `AEGON_HYBRID_VERBOSE` (default `0`):
//!   - When non-zero (`1`/`true`), logs each handoff (direction, `[gpu]`/`[cpu]`, positions,
//!     payload bytes, total time and phase split `gpu`, `memcpy`, `sync` in ms), short-prefill
//!     bypasses, and Vulkan release events to `stderr`.
//! - `AEGON_HYBRID_GPU_HANDOFF` (default `1`):
//!   - `1` (true): use direct GPU compute `Vhf` export/import + single-memcpy handoff when both
//!     backends support it (falling back automatically to CPU if unsupported).
//!   - `0` (false): force the canonical CPU reference handoff path.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use aegon_core::dspark::{AuxHiddenDeviceView, AuxHiddenSink};
use aegon_core::handoff::{HandoffPhaseTimings, HandoffState, KvStateHandoff};
use aegon_core::mtp::MtpKvSlots;
use aegon_core::vision::{PrefillSpan, spans_len};

#[inline]
fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn gpu_handoff_enabled_from_env() -> bool {
    std::env::var("AEGON_HYBRID_GPU_HANDOFF")
        .map(|v| {
            let s = v.trim();
            s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("no")
        })
        .unwrap_or(true)
}

/// Runtime knobs controlling [`HybridSession`] lifecycle and routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridConfig {
    /// `AEGON_HYBRID_KEEP_VK` (default `true`): keep prefill backend resident across turns.
    pub keep_prefill: bool,
    /// `AEGON_HYBRID_PREFILL_MIN_TOKENS` (default `32`): minimum chunk size routed to prefill backend.
    pub prefill_min_tokens: usize,
    /// `AEGON_HYBRID_VERBOSE` (default `false`): log handoff details to `stderr`.
    pub verbose: bool,
    /// Label for the prefill backend in verbose logs (e.g. `"vulkan"`).
    pub prefill_label: &'static str,
    /// Label for the decode backend in verbose logs (e.g. `"hexagon"`).
    pub decode_label: &'static str,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            keep_prefill: true,
            prefill_min_tokens: 32,
            verbose: false,
            prefill_label: "vulkan",
            decode_label: "hexagon",
        }
    }
}

impl HybridConfig {
    /// Load hybrid lifecycle configuration from environment variables.
    pub fn from_env() -> Self {
        let keep_prefill = std::env::var("AEGON_HYBRID_KEEP_VK")
            .map(|v| {
                let s = v.trim();
                s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("no")
            })
            .unwrap_or(true);

        let prefill_min_tokens = std::env::var("AEGON_HYBRID_PREFILL_MIN_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(32);

        let verbose = std::env::var("AEGON_HYBRID_VERBOSE")
            .map(|v| {
                let s = v.trim();
                !s.is_empty()
                    && s != "0"
                    && !s.eq_ignore_ascii_case("false")
                    && !s.eq_ignore_ascii_case("no")
            })
            .unwrap_or(false);

        Self {
            keep_prefill,
            prefill_min_tokens,
            verbose,
            prefill_label: "vulkan",
            decode_label: "hexagon",
        }
    }
}

/// Cumulative handoff and routing telemetry for a [`HybridSession`].
#[derive(Clone, Debug, Default)]
pub struct HybridHandoffStats {
    pub handoff_count: u32,
    pub gpu_handoff_count: u32,
    pub prefill_to_decode_count: u32,
    pub decode_to_prefill_count: u32,
    pub prefill_to_decode_ms: f64,
    pub decode_to_prefill_ms: f64,
    pub handoff_gpu_ms: f64,
    pub handoff_memcpy_ms: f64,
    pub handoff_sync_ms: f64,
    pub total_handoff_bytes: u64,
    pub prefill_on_prefill_tokens: u64,
    pub prefill_on_decode_tokens: u64,
    pub prefill_released: bool,
}

impl HybridHandoffStats {
    pub fn total_handoff_ms(&self) -> f64 {
        self.prefill_to_decode_ms + self.decode_to_prefill_ms
    }
}

/// Model pair holding a permanently resident decode model (`H`) alongside a releasable
/// prefill model slot (`V`) and the consistent context ceiling `min(vk_max_ctx, hex_max_ctx)`.
pub struct HybridModelSlot<V, H> {
    pub decode: Arc<H>,
    pub prefill: Arc<Mutex<Option<Arc<V>>>>,
    pub max_ctx: usize,
}

impl<V: Send + Sync + 'static, H> HybridModelSlot<V, H> {
    pub fn new(prefill: Arc<V>, decode: Arc<H>, max_ctx: usize) -> Self {
        Self {
            decode,
            prefill: Arc::new(Mutex::new(Some(prefill))),
            max_ctx,
        }
    }

    /// Acquire a shared reference to the prefill model if it has not been released.
    pub fn acquire_prefill(&self) -> Option<Arc<V>> {
        self.prefill.lock().ok().and_then(|g| g.as_ref().map(Arc::clone))
    }

    /// Build a release hook for a session created from this model pair.
    ///
    /// When invoked (after the session drops its own prefill session holding `Arc<V>`),
    /// drops the slot's `Arc<V>` **only if** `Arc::strong_count == 1` (no other session
    /// holds a reference), immediately freeing the Vulkan weight slabs.
    pub fn make_release_hook(&self) -> Box<dyn FnMut() -> bool + Send> {
        let slot = Arc::clone(&self.prefill);
        Box::new(move || {
            if let Ok(mut guard) = slot.lock() {
                if let Some(ref vm) = *guard {
                    if Arc::strong_count(vm) == 1 {
                        *guard = None;
                        return true;
                    }
                }
            }
            false
        })
    }
}

/// Operations required from a backend session participating in [`HybridSession`].
pub trait HybridBackendSession: KvStateHandoff {
    fn max_ctx(&self) -> usize;
    fn pos(&self) -> usize;
    fn reset(&mut self);
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String>;
    fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        let mut tokens = Vec::new();
        for span in spans {
            match *span {
                PrefillSpan::Tokens(t) => tokens.extend_from_slice(t),
                PrefillSpan::Image(_) => {
                    return Err("image spans are not supported on this backend".into());
                }
            }
        }
        self.prefill_tokens(&tokens)
    }
    fn hidden_size(&self) -> Option<usize> {
        None
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String>;
    fn logits(&self) -> &[f32];

    fn can_speculative_verify(&self, _batch_len: usize) -> bool {
        false
    }

    fn forward_verify_batch(
        &mut self,
        _tokens: &[u32],
        _out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Err("speculative verification not supported on this backend".into())
    }

    fn commit_verify(&mut self, _batch_len: usize, _keep_tokens: usize) -> Result<(), String> {
        Err("speculative verification not supported on this backend".into())
    }

    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        self.forward_token(token_id, true)?;
        Ok(argmax_logits(self.logits()))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        let mut logits = Vec::new();
        self.forward_verify_batch(tokens, &mut logits)?;
        out_ids.clear();
        out_ids.reserve(tokens.len());
        for row in &logits[..tokens.len()] {
            out_ids.push(argmax_logits(row));
        }
        Ok(())
    }

    fn verify_hidden(&self, _row: usize) -> &[f32] {
        &[]
    }

    fn set_prefill_hidden_window(&mut self, _n: usize) {}

    fn prefill_hidden(&self) -> (usize, &[f32]) {
        (0, &[])
    }

    /// True if this backend can tap intermediate layer residuals for DSpark (`set_aux_hidden_layers`,
    /// `prefill_*_with_aux`, `verify_aux_hidden`).
    fn supports_aux_hidden(&self) -> bool {
        false
    }

    /// Release NPU fast resources (VTCM, HVX workers, HMX context, turbo power) when idle between
    /// turns, keeping all model weights and KV cache resident. No-op on CPU/Vulkan backends.
    fn yield_npu(&mut self) {}

    /// Configure tapped target layer indices for DSpark (`&[]` disables capture with zero overhead).
    fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        if layers.is_empty() {
            Ok(())
        } else {
            Err("aux hidden tap not supported on this backend".into())
        }
    }

    /// Concatenated post-layer residual stream `[num_tap_layers * hidden_size]` for `row` of the
    /// last `forward_token` (`row == 0`) or `forward_verify_batch` (`row < B`).
    fn verify_aux_hidden(&self, _row: usize) -> &[f32] {
        &[]
    }

    /// Optional zero-readback device view of verify/decode aux-hidden rows (GPU/NPU drafters).
    fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        None
    }

    fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        if aux_sink.is_some() {
            return Err("aux hidden prefill tap not supported on this backend".into());
        }
        self.prefill_tokens(tokens)
    }

    fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        if aux_sink.is_some() {
            return Err("aux hidden prefill tap not supported on this backend".into());
        }
        self.prefill_spans(spans)
    }

    fn read_mtp_kv(
        &mut self,
        _from: usize,
        _to: usize,
        _out: &mut MtpKvSlots,
    ) -> Result<(), String> {
        Err("read_mtp_kv not supported on this backend".into())
    }

    fn hint_draft_tokens(&self, _tokens: &[u32]) {}
}

/// Generic hybrid session pairing a fast prefill backend `P` (e.g. Adreno Vulkan)
/// with an efficient decode backend `D` (e.g. Hexagon v75 NPU).
///
/// Invariant: after every successful public call, `decode` holds the authoritative
/// session position, KV/recurrent state, and latest logits.
pub struct HybridSession<P, D> {
    prefill: Option<P>,
    decode: D,
    max_ctx: usize,
    config: HybridConfig,
    /// True when `prefill` (if present) holds identical state to `decode` at `decode.pos()`.
    prefill_in_sync: bool,
    /// Controlled by `AEGON_HYBRID_GPU_HANDOFF` (default `true`): direct GPU Vhf fast path.
    gpu_handoff: bool,
    /// Reusable handoff staging buffer (allocated once, reused across turns; freed on `KEEP_VK=0` drop).
    handoff_buf: HandoffState,
    /// Optional hook to release the shared prefill model slot once no session holds an `Arc`.
    on_drop_prefill: Option<Box<dyn FnMut() -> bool + Send>>,
    stats: HybridHandoffStats,
    /// MTP hook state preserved across prefill->decode handoff and optional prefill drop.
    prefill_hidden_window: usize,
    cached_last_hidden: Vec<f32>,
    cached_prefill_hidden_first_pos: usize,
    cached_prefill_hidden: Vec<f32>,
    last_step_from_prefill: bool,
    last_prefill_on_prefill: bool,
}

impl<P, D> HybridSession<P, D>
where
    P: HybridBackendSession,
    D: HybridBackendSession,
{
    pub fn new(
        prefill: Option<P>,
        decode: D,
        config: HybridConfig,
        on_drop_prefill: Option<Box<dyn FnMut() -> bool + Send>>,
    ) -> Self {
        let max_ctx = match &prefill {
            Some(p) => p.max_ctx().min(decode.max_ctx()),
            None => decode.max_ctx(),
        };
        let prefill_released = prefill.is_none();
        let prefill_in_sync = match &prefill {
            Some(p) => p.pos() == decode.pos(),
            None => false,
        };
        let mut stats = HybridHandoffStats::default();
        stats.prefill_released = prefill_released;
        if config.verbose && prefill_released {
            eprintln!(
                "[aegon:hybrid] created session with {} already released; prefills will run on {} (max_ctx={})",
                config.prefill_label, config.decode_label, max_ctx
            );
        }
        Self {
            prefill,
            decode,
            max_ctx,
            config,
            prefill_in_sync,
            gpu_handoff: gpu_handoff_enabled_from_env(),
            handoff_buf: HandoffState::default(),
            on_drop_prefill,
            stats,
            prefill_hidden_window: 0,
            cached_last_hidden: Vec::new(),
            cached_prefill_hidden_first_pos: 0,
            cached_prefill_hidden: Vec::new(),
            last_step_from_prefill: false,
            last_prefill_on_prefill: false,
        }
    }

    #[inline]
    pub fn gpu_handoff(&self) -> bool {
        self.gpu_handoff
    }

    #[inline]
    pub fn set_gpu_handoff(&mut self, enabled: bool) {
        self.gpu_handoff = enabled;
    }

    #[inline]
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    #[inline]
    pub fn decode_session(&self) -> &D {
        &self.decode
    }

    #[inline]
    pub fn decode_session_mut(&mut self) -> &mut D {
        &mut self.decode
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.decode.pos()
    }

    #[inline]
    pub fn logits(&self) -> &[f32] {
        self.decode.logits()
    }

    #[inline]
    pub fn decode(&self) -> &D {
        &self.decode
    }

    pub fn yield_npu(&mut self) {
        self.decode.yield_npu();
    }

    #[inline]
    pub fn prefill(&self) -> Option<&P> {
        self.prefill.as_ref()
    }

    #[inline]
    pub fn has_prefill(&self) -> bool {
        self.prefill.is_some()
    }

    #[inline]
    pub fn handoff_stats(&self) -> &HybridHandoffStats {
        &self.stats
    }

    #[inline]
    pub fn config(&self) -> &HybridConfig {
        &self.config
    }

    pub fn reset(&mut self) {
        self.decode.reset();
        if let Some(p) = &mut self.prefill {
            p.reset();
            self.prefill_in_sync = true;
        } else {
            self.prefill_in_sync = false;
        }
        self.handoff_buf.pos = 0;
        self.handoff_buf.rope_delta = 0;
        self.handoff_buf.logits.clear();
        let released = self.prefill.is_none();
        self.stats = HybridHandoffStats {
            prefill_released: released,
            ..Default::default()
        };
        self.cached_last_hidden.clear();
        self.cached_prefill_hidden.clear();
        self.cached_prefill_hidden_first_pos = 0;
        self.last_step_from_prefill = false;
        self.last_prefill_on_prefill = false;
    }

    /// Drop the prefill session and staging, and the model's weight slabs if nothing else holds them.
    /// Returns whether the slabs were freed. Later prefills run on the decode backend.
    fn release_prefill(&mut self) -> bool {
        self.prefill = None;
        self.prefill_in_sync = false;
        self.handoff_buf = HandoffState::default();
        self.stats.prefill_released = true;
        self.on_drop_prefill.as_mut().map(|cb| cb()).unwrap_or(false)
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], aux_sink)
    }

    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.prefill_spans_with_aux(spans, None)
    }

    pub fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        mut aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        // Validate all image spans before mutating state, resyncing, or falling back on errors.
        let expected_dim = self.decode.hidden_size();
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(expected_dim.unwrap_or(embeds.dim))?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            return Ok(());
        }
        let start_pos = self.decode.pos();
        let end_pos = start_pos.saturating_add(total);
        // Reject prompts that fill or exceed max_ctx up front: pos == max_ctx leaves no room
        // to decode the sampled next token (and Gemma 4 Vulkan prefill requires pos + len < max_ctx).
        if end_pos >= self.max_ctx {
            return Err(format!(
                "context full: hybrid pos={} + prefill={} >= max_ctx={}",
                start_pos,
                total,
                self.max_ctx
            ));
        }

        // Route short chunks (or all chunks after Vulkan drop) directly to the decode backend.
        if self.prefill.is_none() || total < self.config.prefill_min_tokens {
            if self.config.verbose {
                if self.prefill.is_none() {
                    eprintln!(
                        "[aegon:hybrid] prefill on {} ({} released): {} tok, pos {}->{}",
                        self.config.decode_label,
                        self.config.prefill_label,
                        total,
                        start_pos,
                        end_pos
                    );
                } else {
                    eprintln!(
                        "[aegon:hybrid] prefill on {} (len={} < min_tokens={}): pos {}->{}",
                        self.config.decode_label,
                        total,
                        self.config.prefill_min_tokens,
                        start_pos,
                        end_pos
                    );
                }
            }
            self.decode.prefill_spans_with_aux(spans, aux_sink)?;
            self.prefill_in_sync = false;
            self.last_step_from_prefill = false;
            self.last_prefill_on_prefill = false;
            self.stats.prefill_on_decode_tokens += total as u64;
            return Ok(());
        }

        // Long prefill with prefill backend resident.
        let mut dropped_now = false;
        {
            let p = self.prefill.as_mut().unwrap();

            // 1. If decode has advanced past prefill (decode steps or short prefills happened),
            //    resync decode -> prefill before running batched prefill.
            if !self.prefill_in_sync || p.pos() != start_pos {
                if start_pos == 0 {
                    p.reset();
                } else {
                    let prev_p_pos = p.pos();
                    let (phases, bytes, total_ms, cpu_split) = run_state_handoff(
                        &mut self.decode,
                        p,
                        &mut self.handoff_buf,
                        self.gpu_handoff,
                        self.config.decode_label,
                        self.config.prefill_label,
                    )?;

                    self.stats.handoff_count += 1;
                    if phases.used_gpu {
                        self.stats.gpu_handoff_count += 1;
                    }
                    self.stats.decode_to_prefill_count += 1;
                    self.stats.decode_to_prefill_ms += total_ms;
                    self.stats.handoff_gpu_ms += phases.gpu_ms;
                    self.stats.handoff_memcpy_ms += phases.memcpy_ms;
                    self.stats.handoff_sync_ms += phases.sync_ms;
                    self.stats.total_handoff_bytes += bytes;

                    if self.config.verbose {
                        if let Some((exp_ms, imp_ms)) = cpu_split {
                            eprintln!(
                                "[aegon:hybrid] handoff {}->{} [cpu] pos={} (prev_prefill_pos={}) bytes={} ({:.2} MiB) time={:.2} ms (export={:.2} ms, import={:.2} ms | gpu={:.2} ms, memcpy={:.2} ms, sync={:.2} ms)",
                                self.config.decode_label,
                                self.config.prefill_label,
                                start_pos,
                                prev_p_pos,
                                bytes,
                                bytes as f64 / (1024.0 * 1024.0),
                                total_ms,
                                exp_ms,
                                imp_ms,
                                phases.gpu_ms,
                                phases.memcpy_ms,
                                phases.sync_ms,
                            );
                        } else {
                            eprintln!(
                                "[aegon:hybrid] handoff {}->{} [gpu] pos={} (prev_prefill_pos={}) bytes={} ({:.2} MiB) time={:.2} ms (gpu={:.2} ms, memcpy={:.2} ms, sync={:.2} ms)",
                                self.config.decode_label,
                                self.config.prefill_label,
                                start_pos,
                                prev_p_pos,
                                bytes,
                                bytes as f64 / (1024.0 * 1024.0),
                                total_ms,
                                phases.gpu_ms,
                                phases.memcpy_ms,
                                phases.sync_ms,
                            );
                        }
                    }
                }
                self.prefill_in_sync = true;
            }

            // 2. Run batched prefill on the prefill backend.
            if self.gpu_handoff && p.supports_vhf_handoff() && self.decode.supports_vhf_handoff() {
                p.prepare_vhf_export(end_pos, self.decode.vhf_layer_specs().as_deref());
            }
            let pre_res = match aux_sink.as_mut() {
                Some(sink) => p.prefill_spans_with_aux(spans, Some(&mut **sink)),
                None => p.prefill_spans_with_aux(spans, None),
            };
            if let Err(e) = pre_res {
                // `decode` has not been touched and still holds the state at `start_pos`, so it can
                // take the whole chunk. A lost Vulkan device never recovers: stop using the session.
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(start_pos);
                }
                eprintln!(
                    "[aegon:hybrid] {} prefill failed ({e}); continuing on {}",
                    self.config.prefill_label, self.config.decode_label
                );
                self.release_prefill();
                self.decode.prefill_spans_with_aux(spans, aux_sink)?;
                self.last_step_from_prefill = false;
                self.last_prefill_on_prefill = false;
                self.stats.prefill_on_decode_tokens += total as u64;
                return Ok(());
            }
            // 3. Handoff updated state + logits from prefill -> decode.
            let (phases, bytes, total_ms, cpu_split) = match run_state_handoff(
                p,
                &mut self.decode,
                &mut self.handoff_buf,
                self.gpu_handoff,
                self.config.prefill_label,
                self.config.decode_label,
            ) {
                Ok(v) => v,
                Err(e) => {
                    self.prefill_in_sync = false;
                    return Err(e);
                }
            };

            if self.decode.pos() != end_pos {
                self.prefill_in_sync = false;
                return Err(format!(
                    "hybrid handoff {}->{} position mismatch: expected {}, got {}",
                    self.config.prefill_label,
                    self.config.decode_label,
                    end_pos,
                    self.decode.pos()
                ));
            }

            // Capture post-norm hidden states from the prefill backend before any KEEP_VK=0 drop,
            // only after handoff and position verification have succeeded.
            let vh = p.verify_hidden(0);
            self.cached_last_hidden.clear();
            self.cached_last_hidden.extend_from_slice(vh);
            if self.prefill_hidden_window > 0 {
                let (fp, sl) = p.prefill_hidden();
                self.cached_prefill_hidden_first_pos = fp;
                self.cached_prefill_hidden.clear();
                self.cached_prefill_hidden.extend_from_slice(sl);
            } else {
                self.cached_prefill_hidden_first_pos = 0;
                self.cached_prefill_hidden.clear();
            }
            self.last_step_from_prefill = true;
            self.last_prefill_on_prefill = true;
            self.stats.prefill_on_prefill_tokens += total as u64;

            self.stats.handoff_count += 1;
            if phases.used_gpu {
                self.stats.gpu_handoff_count += 1;
            }
            self.stats.prefill_to_decode_count += 1;
            self.stats.prefill_to_decode_ms += total_ms;
            self.stats.handoff_gpu_ms += phases.gpu_ms;
            self.stats.handoff_memcpy_ms += phases.memcpy_ms;
            self.stats.handoff_sync_ms += phases.sync_ms;
            self.stats.total_handoff_bytes += bytes;
            self.prefill_in_sync = true;

            if self.config.verbose {
                if let Some((exp_ms, imp_ms)) = cpu_split {
                    eprintln!(
                        "[aegon:hybrid] handoff {}->{} [cpu] pos={}..{} ({} tok) bytes={} ({:.2} MiB) time={:.2} ms (export={:.2} ms, import={:.2} ms | gpu={:.2} ms, memcpy={:.2} ms, sync={:.2} ms)",
                        self.config.prefill_label,
                        self.config.decode_label,
                        start_pos,
                        end_pos,
                        total,
                        bytes,
                        bytes as f64 / (1024.0 * 1024.0),
                        total_ms,
                        exp_ms,
                        imp_ms,
                        phases.gpu_ms,
                        phases.memcpy_ms,
                        phases.sync_ms,
                    );
                } else {
                    eprintln!(
                        "[aegon:hybrid] handoff {}->{} [gpu] pos={}..{} ({} tok) bytes={} ({:.2} MiB) time={:.2} ms (gpu={:.2} ms, memcpy={:.2} ms, sync={:.2} ms)",
                        self.config.prefill_label,
                        self.config.decode_label,
                        start_pos,
                        end_pos,
                        total,
                        bytes,
                        bytes as f64 / (1024.0 * 1024.0),
                        total_ms,
                        phases.gpu_ms,
                        phases.memcpy_ms,
                        phases.sync_ms,
                    );
                }
            }

            if !self.config.keep_prefill {
                dropped_now = true;
            }
        }

        // 4. If AEGON_HYBRID_KEEP_VK=0, drop the prefill session, free staging buffers,
        //    and release the prefill model's weight slabs if no other session holds an Arc.
        if dropped_now {
            let model_freed = self.release_prefill();
            if self.config.verbose {
                eprintln!(
                    "[aegon:hybrid] released {} session (AEGON_HYBRID_KEEP_VK=0, model_slabs_freed={})",
                    self.config.prefill_label, model_freed
                );
            }
        }

        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let cur = self.decode.pos();
        if cur >= self.max_ctx {
            return Err(format!(
                "context full: hybrid pos={} >= max_ctx={}",
                cur, self.max_ctx
            ));
        }
        self.prefill_in_sync = false;
        self.last_step_from_prefill = false;
        self.decode.forward_token(token_id, compute_logits)
    }

    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        let cur = self.decode.pos();
        if cur >= self.max_ctx {
            return Err(format!(
                "context full: hybrid pos={} >= max_ctx={}",
                cur, self.max_ctx
            ));
        }
        self.prefill_in_sync = false;
        self.last_step_from_prefill = false;
        self.decode.forward_token_argmax(token_id)
    }

    /// Maximum draft tokens (`0..=3`) that can be verified on the decode backend
    /// without exceeding the hybrid session's consistent `max_ctx`.
    pub fn speculative_room(&self) -> usize {
        self.speculative_room_up_to(3)
    }

    /// Maximum draft tokens (`0..=max_k`) supported by the decode backend within `max_ctx`.
    pub fn speculative_room_up_to(&self, max_k: usize) -> usize {
        let mut r = self.max_ctx.saturating_sub(self.decode.pos() + 1).min(max_k);
        while r >= 1 && !self.decode.can_speculative_verify(1 + r) {
            r -= 1;
        }
        r
    }

    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let cur = self.decode.pos();
        if cur.saturating_add(tokens.len()) > self.max_ctx {
            return Err(format!(
                "context full: hybrid verify pos={} + batch={} > max_ctx={}",
                cur,
                tokens.len(),
                self.max_ctx
            ));
        }
        self.prefill_in_sync = false;
        self.last_step_from_prefill = false;
        self.decode.forward_verify_batch(tokens, out_logits)
    }

    pub fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        let cur = self.decode.pos();
        if cur.saturating_add(tokens.len()) > self.max_ctx {
            return Err(format!(
                "context full: hybrid verify pos={} + batch={} > max_ctx={}",
                cur,
                tokens.len(),
                self.max_ctx
            ));
        }
        self.prefill_in_sync = false;
        self.last_step_from_prefill = false;
        self.decode.forward_verify_argmax(tokens, out_ids)
    }

    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        self.prefill_in_sync = false;
        self.last_step_from_prefill = false;
        self.decode.commit_verify(batch_len, keep_tokens)
    }

    #[inline]
    pub fn hint_draft_tokens(&self, tokens: &[u32]) {
        self.decode.hint_draft_tokens(tokens);
    }

    /// Post-final-norm hidden state for `row` of the last verify batch, or `row == 0` after
    /// `forward_token` / `prefill_tokens` (from whichever side processed the step).
    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        if self.last_step_from_prefill {
            assert_eq!(
                row, 0,
                "HybridSession::verify_hidden row {row} out of range after prefill"
            );
            &self.cached_last_hidden
        } else {
            self.decode.verify_hidden(row)
        }
    }

    /// Configure the trailing prompt hidden-state window on both prefill and decode sides.
    pub fn set_prefill_hidden_window(&mut self, n: usize) {
        self.prefill_hidden_window = n;
        self.decode.set_prefill_hidden_window(n);
        if let Some(p) = &mut self.prefill {
            p.set_prefill_hidden_window(n);
        }
        if n == 0 {
            self.cached_prefill_hidden_first_pos = 0;
            self.cached_prefill_hidden.clear();
        }
    }

    /// Post-final-norm prompt hidden states from whichever side processed the last `prefill_tokens`.
    pub fn prefill_hidden(&self) -> (usize, &[f32]) {
        if self.last_prefill_on_prefill {
            (self.cached_prefill_hidden_first_pos, &self.cached_prefill_hidden)
        } else {
            self.decode.prefill_hidden()
        }
    }

    /// True if all active sides of this hybrid session support the DSpark aux-hidden tap.
    pub fn supports_aux_hidden(&self) -> bool {
        self.decode.supports_aux_hidden()
            && self.prefill.as_ref().map_or(true, |p| p.supports_aux_hidden())
    }

    /// Configure DSpark aux-hidden tap layers on both decode and prefill sides.
    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        self.decode.set_aux_hidden_layers(layers)?;
        if let Some(p) = &mut self.prefill {
            if let Err(e) = p.set_aux_hidden_layers(layers) {
                let _ = self.decode.set_aux_hidden_layers(&[]);
                return Err(e);
            }
        }
        Ok(())
    }

    /// Verify/decode aux-hidden row from the decode backend (prefill streams via `prefill_*_with_aux`).
    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        self.decode.verify_aux_hidden(row)
    }

    /// Optional zero-readback device view of verify/decode aux-hidden rows from the decode backend.
    pub fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        self.decode.verify_aux_hidden_device()
    }

    /// Read Gemma 4 MTP KV slots `[from, to)` from whichever side processed the prompt (when still
    /// resident and in sync) or from the decode side after handoff / decode / prefill release.
    pub fn read_mtp_kv(
        &mut self,
        from: usize,
        to: usize,
        out: &mut MtpKvSlots,
    ) -> Result<(), String> {
        if self.last_prefill_on_prefill && self.prefill_in_sync {
            if let Some(p) = &mut self.prefill {
                return p.read_mtp_kv(from, to, out);
            }
        }
        self.decode.read_mtp_kv(from, to, out)
    }
}

/// Execute a state handoff from `src` to `dst`, preferring the direct GPU `Vhf` fast path when
/// enabled and supported by both sides, and falling back seamlessly to canonical `HandoffState`.
fn run_state_handoff<S: KvStateHandoff, D: KvStateHandoff>(
    src: &mut S,
    dst: &mut D,
    handoff_buf: &mut HandoffState,
    gpu_handoff: bool,
    src_label: &str,
    dst_label: &str,
) -> Result<(HandoffPhaseTimings, u64, f64, Option<(f64, f64)>), String> {
    if gpu_handoff && src.supports_vhf_handoff() && dst.supports_vhf_handoff() {
        let dst_specs = dst.vhf_layer_specs();
        let t_all = Instant::now();
        let res = src.export_vhf_with(dst_specs.as_deref(), &mut |view| dst.import_vhf(view));
        match res {
            Ok(Some((phases, bytes))) => {
                let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
                return Ok((phases, bytes, total_ms, None));
            }
            Ok(None) => {
                // Automatic fallback to canonical CPU reference path.
            }
            Err(e) => {
                return Err(format!("hybrid handoff {src_label}->{dst_label} gpu vhf failed: {e}"));
            }
        }
    }

    let t_exp = Instant::now();
    let exported_q8 = if dst.accepts_q8_state() {
        src.export_state_q8(handoff_buf)
            .map_err(|e| format!("hybrid handoff {src_label}->{dst_label} q8 export failed: {e}"))?
    } else {
        false
    };
    if !exported_q8 {
        src.export_state(handoff_buf)
            .map_err(|e| format!("hybrid handoff {src_label}->{dst_label} export failed: {e}"))?;
    }
    let exp_ms = t_exp.elapsed().as_secs_f64() * 1e3;

    let bytes = handoff_buf.payload_bytes() as u64;
    let t_imp = Instant::now();
    dst.import_state(handoff_buf)
        .map_err(|e| format!("hybrid handoff {src_label}->{dst_label} import failed: {e}"))?;
    let imp_ms = t_imp.elapsed().as_secs_f64() * 1e3;

    let mut phases = src.last_handoff_phases();
    phases.add_assign(dst.last_handoff_phases());
    phases.used_gpu = false;
    Ok((phases, bytes, exp_ms + imp_ms, Some((exp_ms, imp_ms))))
}

/// Process memory footprint parsed from Linux/Android `/proc/self/status` (in KiB).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcMemoryKiB {
    /// Peak resident set size (`VmHWM`).
    pub vm_hwm_kib: Option<u64>,
    /// Current resident set size (`VmRSS`).
    pub vm_rss_kib: Option<u64>,
}

/// Parse `VmHWM` and `VmRSS` (KiB) from `/proc/self/status` text.
pub fn parse_proc_status_memory_kib(status_text: &str) -> ProcMemoryKiB {
    let mut mem = ProcMemoryKiB::default();
    for line in status_text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            mem.vm_hwm_kib = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            mem.vm_rss_kib = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
    }
    mem
}

/// Read peak and current RSS from `/proc/self/status` (Linux & Android, zero crates).
pub fn read_proc_self_memory_kib() -> Option<ProcMemoryKiB> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let mem = parse_proc_status_memory_kib(&text);
    if mem.vm_hwm_kib.is_some() || mem.vm_rss_kib.is_some() {
        Some(mem)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::handoff::{KvLayerF16, LayerState, RecurrentLayerState};
    use aegon_core::quant::f32_to_f16;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const MOCK_VOCAB: usize = 64;
    const MOCK_HEAD_DIM: usize = 4;

    /// Deterministic stateful mock backend implementing both `HybridBackendSession`
    /// and `KvStateHandoff` (with both attention KV and DeltaNet recurrent layers + speculative verify).
    struct MockSession {
        max_ctx: usize,
        pos: usize,
        rope_delta: i64,
        /// Rolling hash of all tokens processed (stored in both KV slot and recurrent state).
        history: Vec<u32>,
        state_acc: f32,
        logits: Vec<f32>,
        /// Saved state for speculative rollback (`pos` -> `(history_len, state_acc)`).
        verify_snaps: Vec<(usize, f32)>,
        prefill_calls: usize,
        /// Fail this prefill call (1-based) after half its tokens, like a lost GPU device.
        fail_prefill_call: usize,
        /// Fail this import_state call (1-based).
        fail_import_call: usize,
        /// Corrupt self.pos after this import_state call (1-based) to trigger pos mismatch.
        corrupt_import_pos_call: usize,
        decode_calls: usize,
        export_calls: usize,
        import_calls: usize,
        last_hidden: Vec<f32>,
        prefill_hidden_window: usize,
        prefill_hidden_first_pos: usize,
        prefill_hidden_buf: Vec<f32>,
        _model_ref: Option<Arc<DropCounter>>,
    }

    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl MockSession {
        fn new(max_ctx: usize, model_ref: Option<Arc<DropCounter>>) -> Self {
            Self {
                max_ctx,
                pos: 0,
                rope_delta: 0,
                history: Vec::new(),
                state_acc: 0.0,
                logits: vec![0.0; MOCK_VOCAB],
                verify_snaps: Vec::new(),
                prefill_calls: 0,
                fail_prefill_call: 0,
                fail_import_call: 0,
                corrupt_import_pos_call: 0,
                decode_calls: 0,
                export_calls: 0,
                import_calls: 0,
                last_hidden: vec![0.0; MOCK_HEAD_DIM],
                prefill_hidden_window: 0,
                prefill_hidden_first_pos: 0,
                prefill_hidden_buf: Vec::new(),
                _model_ref: model_ref,
            }
        }

        fn step_token(&mut self, tok: u32, compute_logits: bool) -> Result<(), String> {
            let rp = (self.pos as i64 + self.rope_delta) as u32;
            self.step_with_rope(tok, [rp; 3], compute_logits)
        }

        fn step_with_rope(&mut self, tok: u32, rope: [u32; 3], compute_logits: bool) -> Result<(), String> {
            if self.pos >= self.max_ctx {
                return Err(format!("mock context full: pos={} >= {}", self.pos, self.max_ctx));
            }
            self.history.push(tok);
            self.pos += 1;
            let r_mix = (rope[0] as f32) * 0.0625 + (rope[1] as f32) * 0.03125 + (rope[2] as f32) * 0.015625;
            // Deterministic state transition sensitive to order, slot, and M-RoPE coordinates.
            self.state_acc = (self.state_acc * 0.75 + (tok as f32) * 0.125 + r_mix)
                .rem_euclid(1024.0);
            for d in 0..MOCK_HEAD_DIM {
                self.last_hidden[d] = self.pos as f32 * 10.0 + d as f32;
            }
            if compute_logits {
                self.recompute_logits();
            }
            Ok(())
        }

        fn recompute_logits(&mut self) {
            let best = ((self.state_acc * 7.0) as usize + self.pos * 3) % MOCK_VOCAB;
            for (i, l) in self.logits.iter_mut().enumerate() {
                *l = if i == best { 10.0 } else { -(i as f32) * 0.01 };
            }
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
            self.rope_delta = 0;
            self.history.clear();
            self.state_acc = 0.0;
            self.logits.fill(0.0);
            self.verify_snaps.clear();
        }
        fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
            self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
        }
        fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
            self.prefill_calls += 1;
            for span in spans {
                if let PrefillSpan::Image(e) = *span {
                    e.validate(MOCK_HEAD_DIM)?;
                }
            }
            let rope0 = (self.pos as i64 + self.rope_delta) as u32;
            let (rows, next_rope) = aegon_core::vision::flatten_spans(spans, rope0, true);
            let start_pos = self.pos;
            self.prefill_hidden_buf.clear();
            self.prefill_hidden_first_pos = start_pos;
            for (i, inp) in rows.iter().enumerate() {
                if self.prefill_calls == self.fail_prefill_call && i == rows.len() / 2 {
                    return Err("mock device lost".into());
                }
                let tok = match inp.row {
                    aegon_core::vision::PrefillRow::Token(t) => t,
                    aegon_core::vision::PrefillRow::Embed(e) => (e[0].abs() as u32) % 64,
                };
                self.step_with_rope(tok, inp.rope, i + 1 == rows.len())?;
                if self.prefill_hidden_window > 0 {
                    self.prefill_hidden_buf.extend_from_slice(&self.last_hidden);
                }
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            Ok(())
        }
        fn hidden_size(&self) -> Option<usize> {
            Some(MOCK_HEAD_DIM)
        }
        fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
            self.decode_calls += 1;
            self.step_token(token_id, compute_logits)
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
        fn can_speculative_verify(&self, batch_len: usize) -> bool {
            batch_len >= 1 && batch_len <= 4 && self.pos + batch_len <= self.max_ctx
        }
        fn forward_verify_batch(
            &mut self,
            tokens: &[u32],
            out_logits: &mut Vec<Vec<f32>>,
        ) -> Result<(), String> {
            self.verify_snaps.clear();
            out_logits.resize_with(tokens.len(), || vec![0.0; MOCK_VOCAB]);
            for (i, &tok) in tokens.iter().enumerate() {
                self.step_token(tok, true)?;
                self.verify_snaps.push((self.pos, self.state_acc));
                out_logits[i].copy_from_slice(&self.logits);
            }
            Ok(())
        }
        fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
            assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
            let (kept_pos, kept_acc) = self.verify_snaps[keep_tokens - 1];
            self.pos = kept_pos;
            self.history.truncate(kept_pos);
            self.state_acc = kept_acc;
            self.recompute_logits();
            Ok(())
        }
        fn verify_hidden(&self, _row: usize) -> &[f32] {
            &self.last_hidden
        }
        fn set_prefill_hidden_window(&mut self, n: usize) {
            self.prefill_hidden_window = n;
        }
        fn prefill_hidden(&self) -> (usize, &[f32]) {
            (self.prefill_hidden_first_pos, &self.prefill_hidden_buf)
        }
    }

    impl KvStateHandoff for MockSession {
        fn handoff_arch(&self) -> &'static str {
            "mock"
        }

        fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
            self.export_calls += 1;
            out.arch.clear();
            out.arch.push_str(self.handoff_arch());
            out.pos = self.pos;
            out.rope_delta = self.rope_delta;

            if out.layers.len() != 2 {
                out.layers.clear();
                out.layers
                    .push(LayerState::Kv(KvLayerF16::new(1, MOCK_HEAD_DIM, self.max_ctx, false)));
                out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                    conv: vec![0.0; 1],
                    s: vec![0.0; 1],
                }));
            }
            if let LayerState::Kv(kv) = &mut out.layers[0] {
                kv.reshape(1, MOCK_HEAD_DIM, self.max_ctx, false);
                for (p, &tok) in self.history.iter().enumerate() {
                    let o = kv.offset(0, p);
                    kv.k[o] = tok as u16;
                    kv.v[o] = f32_to_f16(p as f32);
                }
            }
            if let LayerState::Recurrent(rec) = &mut out.layers[1] {
                rec.conv.resize(1, 0.0);
                rec.s.resize(1, 0.0);
                rec.conv[0] = self.pos as f32;
                rec.s[0] = self.state_acc;
            }
            out.logits.clear();
            out.logits.extend_from_slice(&self.logits);
            Ok(())
        }

        fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
            self.import_calls += 1;
            if self.import_calls == self.fail_import_call {
                return Err("simulated handoff import failure".into());
            }
            if st.arch != self.handoff_arch() {
                return Err(format!("arch mismatch: {}", st.arch));
            }
            if st.pos > self.max_ctx {
                return Err(format!("import pos {} > max_ctx {}", st.pos, self.max_ctx));
            }
            self.pos = if self.import_calls == self.corrupt_import_pos_call {
                st.pos.saturating_sub(1)
            } else {
                st.pos
            };
            self.rope_delta = st.rope_delta;
            self.history.clear();
            if let LayerState::Kv(kv) = &st.layers[0] {
                for p in 0..st.pos {
                    let o = kv.offset(0, p);
                    self.history.push(kv.k[o] as u32);
                }
            }
            if let LayerState::Recurrent(rec) = &st.layers[1] {
                self.state_acc = rec.s[0];
            }
            self.logits.clear();
            self.logits.extend_from_slice(&st.logits);
            Ok(())
        }
    }

    fn greedy_argmax(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    #[test]
    fn multi_turn_matches_single_backend_reference() {
        let cfg = HybridConfig {
            keep_prefill: true,
            prefill_min_tokens: 32,
            verbose: false,
            prefill_label: "mock_vk",
            decode_label: "mock_hex",
        };
        let mut hybrid = HybridSession::new(
            Some(MockSession::new(512, None)),
            MockSession::new(256, None),
            cfg,
            None,
        );
        assert_eq!(hybrid.max_ctx(), 256);

        let mut reference = MockSession::new(256, None);

        // Turn 1: 60-token prefill (>= 32 -> prefill backend + handoff) -> decode 16
        let turn1: Vec<u32> = (1..=60).map(|x| x % 50).collect();
        hybrid.prefill_tokens(&turn1).unwrap();
        reference.prefill_tokens(&turn1).unwrap();
        assert_eq!(hybrid.pos(), 60);
        assert_eq!(hybrid.logits(), reference.logits());
        assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 1);
        assert_eq!(hybrid.handoff_stats().decode_to_prefill_count, 0);
        assert_eq!(hybrid.prefill().unwrap().prefill_calls, 1);
        assert_eq!(hybrid.decode().prefill_calls, 0);

        let mut tok = greedy_argmax(hybrid.logits());
        for _ in 0..16 {
            hybrid.forward_token(tok, true).unwrap();
            reference.forward_token(tok, true).unwrap();
            assert_eq!(hybrid.logits(), reference.logits());
            tok = greedy_argmax(hybrid.logits());
        }
        assert_eq!(hybrid.pos(), 76);
        assert_eq!(hybrid.prefill().unwrap().pos(), 60); // stayed behind until needed

        // Turn 2: 10-token short prefill (< 32 -> runs directly on decode backend, NO handoff)
        let turn2: Vec<u32> = (100..110).map(|x| x % 50).collect();
        hybrid.prefill_tokens(&turn2).unwrap();
        reference.prefill_tokens(&turn2).unwrap();
        assert_eq!(hybrid.pos(), 86);
        assert_eq!(hybrid.logits(), reference.logits());
        assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 1);
        assert_eq!(hybrid.handoff_stats().decode_to_prefill_count, 0);
        assert_eq!(hybrid.decode().prefill_calls, 1);

        tok = greedy_argmax(hybrid.logits());
        for _ in 0..8 {
            hybrid.forward_token(tok, true).unwrap();
            reference.forward_token(tok, true).unwrap();
            assert_eq!(hybrid.logits(), reference.logits());
            tok = greedy_argmax(hybrid.logits());
        }
        assert_eq!(hybrid.pos(), 94);

        // Turn 3: 40-token long prefill (>= 32 -> resync decode->prefill, prefill on prefill backend, handoff prefill->decode)
        let turn3: Vec<u32> = (200..240).map(|x| x % 50).collect();
        hybrid.prefill_tokens(&turn3).unwrap();
        reference.prefill_tokens(&turn3).unwrap();
        assert_eq!(hybrid.pos(), 134);
        assert_eq!(hybrid.prefill().unwrap().pos(), 134);
        assert_eq!(hybrid.logits(), reference.logits());
        assert_eq!(hybrid.handoff_stats().decode_to_prefill_count, 1);
        assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 2);
        assert_eq!(hybrid.handoff_stats().handoff_count, 3);
        assert!(hybrid.handoff_stats().total_handoff_bytes > 0);

        tok = greedy_argmax(hybrid.logits());
        for _ in 0..8 {
            hybrid.forward_token(tok, true).unwrap();
            reference.forward_token(tok, true).unwrap();
            assert_eq!(hybrid.logits(), reference.logits());
            tok = greedy_argmax(hybrid.logits());
        }
        assert_eq!(hybrid.pos(), 142);
        assert_eq!(reference.pos(), 142);
    }

    #[test]
    fn failed_prefill_falls_back_to_decode_backend() {
        // fail_at 1: fresh prompt. fail_at 2: second turn, after decode has moved on.
        for fail_at in [1usize, 2] {
            let drops = Arc::new(AtomicUsize::new(0));
            let slot = HybridModelSlot::new(Arc::new(DropCounter(Arc::clone(&drops))), Arc::new(()), 256);
            let mut gpu = MockSession::new(256, slot.acquire_prefill());
            gpu.fail_prefill_call = fail_at;
            let mut hybrid = HybridSession::new(
                Some(gpu),
                MockSession::new(256, None),
                HybridConfig::default(),
                Some(slot.make_release_hook()),
            );
            let mut reference = MockSession::new(256, None);
            for turn in 1..=3usize {
                let toks: Vec<u32> = (0..40).map(|x| (x * turn as u32) % 50).collect();
                hybrid.prefill_tokens(&toks).unwrap();
                reference.prefill_tokens(&toks).unwrap();
                assert_eq!(hybrid.logits(), reference.logits(), "fail_at {fail_at} turn {turn}");
                assert_eq!(hybrid.has_prefill(), turn < fail_at);
                for t in [7, 9, 11] {
                    hybrid.forward_token(t, true).unwrap();
                    reference.forward_token(t, true).unwrap();
                    assert_eq!(hybrid.logits(), reference.logits());
                }
            }
            assert!(hybrid.handoff_stats().prefill_released);
            assert_eq!(drops.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn keep_vk_zero_drops_prefill_and_model_when_unshared() {
        let drops = Arc::new(AtomicUsize::new(0));
        let model = Arc::new(DropCounter(Arc::clone(&drops)));
        let decode_model = Arc::new(());
        let slot = HybridModelSlot::new(model, decode_model, 256);

        let vm = slot.acquire_prefill().unwrap();
        let cfg = HybridConfig {
            keep_prefill: false,
            prefill_min_tokens: 32,
            ..Default::default()
        };
        let mut hybrid = HybridSession::new(
            Some(MockSession::new(256, Some(vm))),
            MockSession::new(256, None),
            cfg,
            Some(slot.make_release_hook()),
        );
        let mut reference = MockSession::new(256, None);

        // Short prefill (< 32) does NOT drop Vulkan yet.
        let short_t: Vec<u32> = vec![1, 2, 3, 4, 5];
        hybrid.prefill_tokens(&short_t).unwrap();
        reference.prefill_tokens(&short_t).unwrap();
        assert!(hybrid.has_prefill());
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // First long prefill (>= 32) triggers resync + prefill + handoff, then drops session & model!
        let long_t: Vec<u32> = (10..50).collect();
        hybrid.prefill_tokens(&long_t).unwrap();
        reference.prefill_tokens(&long_t).unwrap();
        assert!(!hybrid.has_prefill());
        assert!(hybrid.handoff_stats().prefill_released);
        assert!(hybrid.handoff_buf.layers.is_empty());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(slot.acquire_prefill().is_none());
        assert_eq!(hybrid.logits(), reference.logits());

        // Later long prefill runs cleanly on decode backend without error.
        let long_t2: Vec<u32> = (60..100).collect();
        hybrid.prefill_tokens(&long_t2).unwrap();
        reference.prefill_tokens(&long_t2).unwrap();
        assert_eq!(hybrid.pos(), reference.pos());
        assert_eq!(hybrid.logits(), reference.logits());
    }

    #[test]
    fn keep_vk_zero_preserves_model_while_second_session_holds_arc() {
        let drops = Arc::new(AtomicUsize::new(0));
        let model = Arc::new(DropCounter(Arc::clone(&drops)));
        let slot = HybridModelSlot::new(model, Arc::new(()), 256);

        let cfg = HybridConfig {
            keep_prefill: false,
            prefill_min_tokens: 16,
            ..Default::default()
        };
        let mut s1 = HybridSession::new(
            Some(MockSession::new(256, Some(slot.acquire_prefill().unwrap()))),
            MockSession::new(256, None),
            cfg.clone(),
            Some(slot.make_release_hook()),
        );
        let mut s2 = HybridSession::new(
            Some(MockSession::new(256, Some(slot.acquire_prefill().unwrap()))),
            MockSession::new(256, None),
            cfg,
            Some(slot.make_release_hook()),
        );

        let prompt: Vec<u32> = (0..20).collect();
        s1.prefill_tokens(&prompt).unwrap();
        assert!(!s1.has_prefill());
        // Model must NOT be dropped while s2 still holds an Arc.
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert!(slot.acquire_prefill().is_some());

        // Now s2 runs its first prefill and drops its prefill session -> model is freed!
        s2.prefill_tokens(&prompt).unwrap();
        assert!(!s2.has_prefill());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(slot.acquire_prefill().is_none());
    }

    #[test]
    fn enforces_min_max_ctx_with_context_full() {
        let cfg = HybridConfig {
            keep_prefill: true,
            prefill_min_tokens: 8,
            ..Default::default()
        };
        let mut hybrid = HybridSession::new(
            Some(MockSession::new(8192, None)),
            MockSession::new(64, None),
            cfg,
            None,
        );
        assert_eq!(hybrid.max_ctx(), 64);

        // Prompts >= max_ctx are rejected up front so there is always room to decode.
        let at_limit: Vec<u32> = vec![1; 64];
        let err = hybrid.prefill_tokens(&at_limit).unwrap_err();
        assert!(err.contains("context full"), "unexpected err: {err}");
        assert_eq!(hybrid.pos(), 0);

        let too_long: Vec<u32> = vec![1; 65];
        let err_over = hybrid.prefill_tokens(&too_long).unwrap_err();
        assert!(err_over.contains("context full"), "unexpected err: {err_over}");
        assert_eq!(hybrid.pos(), 0);

        let max_prefill: Vec<u32> = vec![1; 63];
        hybrid.prefill_tokens(&max_prefill).unwrap();
        assert_eq!(hybrid.pos(), 63);
        assert_eq!(hybrid.speculative_room(), 0);

        // One final decode step fills pos -> 64, then the next fails with context full.
        hybrid.forward_token(2, true).unwrap();
        assert_eq!(hybrid.pos(), 64);

        let err2 = hybrid.forward_token(3, true).unwrap_err();
        assert!(err2.contains("context full"), "unexpected err: {err2}");
        assert_eq!(hybrid.speculative_room(), 0);
    }

    #[test]
    fn speculative_verify_and_commit_resyncs_on_next_turn() {
        let cfg = HybridConfig {
            keep_prefill: true,
            prefill_min_tokens: 16,
            ..Default::default()
        };
        let mut hybrid = HybridSession::new(
            Some(MockSession::new(128, None)),
            MockSession::new(128, None),
            cfg,
            None,
        );
        let mut reference = MockSession::new(128, None);

        let turn1: Vec<u32> = (1..=20).collect();
        hybrid.prefill_tokens(&turn1).unwrap();
        reference.prefill_tokens(&turn1).unwrap();

        // Verify a 3-token batch [t0, d1, d2] on decode side, commit only 2 tokens!
        assert_eq!(hybrid.speculative_room(), 3);
        let mut verify_logits = Vec::new();
        hybrid
            .forward_verify_batch(&[5, 6, 7], &mut verify_logits)
            .unwrap();
        hybrid.commit_verify(3, 2).unwrap();
        reference.forward_token(5, true).unwrap();
        reference.forward_token(6, true).unwrap();
        assert_eq!(hybrid.pos(), 22);
        assert_eq!(hybrid.logits(), reference.logits());

        // Turn 2 long prefill must resync the committed 22 tokens from decode -> prefill.
        let turn2: Vec<u32> = (30..50).collect();
        hybrid.prefill_tokens(&turn2).unwrap();
        reference.prefill_tokens(&turn2).unwrap();
        assert_eq!(hybrid.pos(), 42);
        assert_eq!(hybrid.logits(), reference.logits());
        assert_eq!(hybrid.handoff_stats().decode_to_prefill_count, 1);
        assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 2);
    }

    #[test]
    fn parse_proc_status_vmhwm_and_vmrss() {
        let sample = "\
Name:\taegon-cli
VmPeak:\t 5120000 kB
VmSize:\t 4096000 kB
VmHWM:\t 3456789 kB
VmRSS:\t 2345678 kB
Threads:\t8
";
        let mem = parse_proc_status_memory_kib(sample);
        assert_eq!(mem.vm_hwm_kib, Some(3456789));
        assert_eq!(mem.vm_rss_kib, Some(2345678));

        #[cfg(target_os = "linux")]
        {
            let live = read_proc_self_memory_kib().expect("/proc/self/status readable on linux");
            assert!(live.vm_hwm_kib.unwrap_or(0) > 0);
            assert!(live.vm_rss_kib.unwrap_or(0) > 0);
        }
    }

    #[test]
    fn gpu_handoff_switch_and_fallback_behavior() {
        let cfg = HybridConfig {
            keep_prefill: true,
            prefill_min_tokens: 16,
            verbose: false,
            ..Default::default()
        };
        let mut hybrid = HybridSession::new(
            Some(MockSession::new(128, None)),
            MockSession::new(128, None),
            cfg,
            None,
        );
        // MockSession has default supports_vhf_handoff() == false, so even with gpu_handoff=true
        // it automatically falls back to CPU export_state/import_state cleanly.
        hybrid.set_gpu_handoff(true);
        assert!(hybrid.gpu_handoff());
        let t1: Vec<u32> = (1..=20).collect();
        hybrid.prefill_tokens(&t1).unwrap();
        assert_eq!(hybrid.handoff_stats().handoff_count, 1);
        assert_eq!(hybrid.handoff_stats().gpu_handoff_count, 0);

        // Explicitly disabling GPU handoff also runs the CPU path.
        hybrid.set_gpu_handoff(false);
        assert!(!hybrid.gpu_handoff());
        hybrid.forward_token(7, true).unwrap();
        let t2: Vec<u32> = (30..50).collect();
        hybrid.prefill_tokens(&t2).unwrap();
        assert_eq!(hybrid.handoff_stats().handoff_count, 3);
        assert_eq!(hybrid.handoff_stats().gpu_handoff_count, 0);
    }

    #[test]
    fn prefill_spans_routing_validation_and_rope_delta_handoff() {
        use aegon_core::vision::ImageEmbeds;

        let cfg = HybridConfig {
            keep_prefill: true,
            prefill_min_tokens: 16,
            verbose: false,
            ..Default::default()
        };
        let mut hybrid = HybridSession::new(
            Some(MockSession::new(256, None)),
            MockSession::new(256, None),
            cfg,
            None,
        );
        let mut reference = MockSession::new(256, None);

        // Invalid image width is rejected before changing state or dropping prefill backend.
        let bad_img = ImageEmbeds { data: vec![1.0; 6], dim: 2, grid_w: 3, grid_h: 1 };
        assert!(hybrid.prefill_spans(&[PrefillSpan::Image(&bad_img)]).is_err());
        assert_eq!(hybrid.pos(), 0);
        assert!(hybrid.has_prefill());

        // Turn 1: mixed text + 6x4 image + text (30 rows >= 16 -> prefill backend + handoff)
        let img = ImageEmbeds {
            data: (0..24 * MOCK_HEAD_DIM).map(|i| (i % 17) as f32 + 1.0).collect(),
            dim: MOCK_HEAD_DIM,
            grid_w: 6,
            grid_h: 4,
        };
        let spans1 = [
            PrefillSpan::Tokens(&[1, 2, 3]),
            PrefillSpan::Image(&img),
            PrefillSpan::Tokens(&[4, 5, 6]),
        ];
        hybrid.prefill_spans(&spans1).unwrap();
        reference.prefill_spans(&spans1).unwrap();
        assert_eq!(hybrid.pos(), 30);
        assert_eq!(hybrid.decode().rope_delta, -18);
        assert_eq!(hybrid.logits(), reference.logits());
        assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 1);

        // Decode 4 tokens on decode backend with rope_delta = -18
        for t in [7u32, 8, 9, 10] {
            hybrid.forward_token(t, true).unwrap();
            reference.forward_token(t, true).unwrap();
            assert_eq!(hybrid.logits(), reference.logits());
        }

        // Turn 2: short image span (2x2 = 4 rows < 16 -> runs directly on decode backend)
        let img_small = ImageEmbeds {
            data: (0..4 * MOCK_HEAD_DIM).map(|i| (i % 11) as f32 + 2.0).collect(),
            dim: MOCK_HEAD_DIM,
            grid_w: 2,
            grid_h: 2,
        };
        hybrid.prefill_spans(&[PrefillSpan::Image(&img_small)]).unwrap();
        reference.prefill_spans(&[PrefillSpan::Image(&img_small)]).unwrap();
        assert_eq!(hybrid.decode().rope_delta, -20);
        assert_eq!(hybrid.logits(), reference.logits());
        assert_eq!(hybrid.handoff_stats().prefill_to_decode_count, 1);

        // Turn 3: long text turn (20 >= 16 -> decode->prefill resync must carry rope_delta = -20!)
        let turn3: Vec<u32> = (20..40).collect();
        hybrid.prefill_tokens(&turn3).unwrap();
        reference.prefill_tokens(&turn3).unwrap();
        assert_eq!(hybrid.handoff_stats().decode_to_prefill_count, 1);
        assert_eq!(hybrid.prefill().unwrap().rope_delta, -20);
        assert_eq!(hybrid.decode().rope_delta, -20);
        assert_eq!(hybrid.logits(), reference.logits());
    }

    #[test]
    fn failed_handoff_or_pos_mismatch_does_not_commit_stats_or_hidden_cache() {
        // Case 1: handoff import fails on Turn 2 after Turn 1 succeeded.
        let cfg = HybridConfig {
            keep_prefill: true,
            prefill_min_tokens: 8,
            verbose: false,
            ..Default::default()
        };
        let mut decode = MockSession::new(128, None);
        decode.fail_import_call = 2;
        let mut hybrid = HybridSession::new(Some(MockSession::new(128, None)), decode, cfg.clone(), None);
        hybrid.set_prefill_hidden_window(16);

        let turn1: Vec<u32> = (1..=10).collect();
        hybrid.prefill_tokens(&turn1).unwrap();
        let saved_vh = hybrid.verify_hidden(0).to_vec();
        let (saved_fp, saved_ph) = {
            let (fp, sl) = hybrid.prefill_hidden();
            (fp, sl.to_vec())
        };
        assert_eq!(hybrid.handoff_stats().prefill_on_prefill_tokens, 10);

        // Decode one token so last_step_from_prefill becomes false (verify_hidden reads decode).
        hybrid.forward_token(42, true).unwrap();
        let decode_vh = hybrid.verify_hidden(0).to_vec();
        assert_ne!(decode_vh, saved_vh);

        // Turn 2 long prefill fails at prefill -> decode handoff.
        let turn2: Vec<u32> = (20..30).collect();
        let err = hybrid.prefill_tokens(&turn2).unwrap_err();
        assert!(err.contains("simulated handoff import failure"), "unexpected: {err}");
        assert_eq!(hybrid.handoff_stats().prefill_on_prefill_tokens, 10);
        assert_eq!(hybrid.verify_hidden(0), decode_vh.as_slice());
        assert_eq!(hybrid.prefill_hidden(), (saved_fp, saved_ph.as_slice()));

        // Case 2: position mismatch on Turn 1 handoff must not commit stats or caches.
        let mut decode2 = MockSession::new(128, None);
        decode2.corrupt_import_pos_call = 1;
        let mut hybrid2 = HybridSession::new(Some(MockSession::new(128, None)), decode2, cfg, None);
        hybrid2.set_prefill_hidden_window(16);
        let err2 = hybrid2.prefill_tokens(&turn1).unwrap_err();
        assert!(err2.contains("position mismatch"), "unexpected: {err2}");
        assert_eq!(hybrid2.handoff_stats().prefill_on_prefill_tokens, 0);
        assert_eq!(hybrid2.prefill_hidden(), (0, &[][..]));
        assert!(!hybrid2.last_step_from_prefill);
        assert!(!hybrid2.last_prefill_on_prefill);
    }

    #[test]
    fn run_state_handoff_prefers_export_state_q8_when_receiver_accepts_it() {
        use aegon_core::handoff::{KvLayerQ8, LayerState};

        struct Q8Mock {
            accepts_q8: bool,
            supports_q8_export: bool,
            q8_exports: usize,
            fp_exports: usize,
            got_q8_import: bool,
            pos: usize,
        }
        impl KvStateHandoff for Q8Mock {
            fn handoff_arch(&self) -> &'static str {
                "mock"
            }
            fn accepts_q8_state(&self) -> bool {
                self.accepts_q8
            }
            fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
                if !self.supports_q8_export {
                    return Ok(false);
                }
                self.q8_exports += 1;
                out.arch = "mock".into();
                out.pos = self.pos;
                out.layers = vec![LayerState::KvQ8(KvLayerQ8::new(1, 64, self.pos.max(1), false))];
                Ok(true)
            }
            fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
                self.fp_exports += 1;
                out.arch = "mock".into();
                out.pos = self.pos;
                out.layers = vec![LayerState::Kv(KvLayerF16::new(1, 64, self.pos.max(1), false))];
                Ok(true).map(|_| ())
            }
            fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
                self.got_q8_import = matches!(st.layers.first(), Some(LayerState::KvQ8(_)));
                self.pos = st.pos;
                Ok(())
            }
        }

        let mut buf = HandoffState::default();
        // Receiver accepts Q8, sender exports Q8 -> uses export_state_q8 only.
        let mut src = Q8Mock { accepts_q8: true, supports_q8_export: true, q8_exports: 0, fp_exports: 0, got_q8_import: false, pos: 12 };
        let mut dst = Q8Mock { accepts_q8: true, supports_q8_export: true, q8_exports: 0, fp_exports: 0, got_q8_import: false, pos: 0 };
        run_state_handoff(&mut src, &mut dst, &mut buf, false, "src", "dst").unwrap();
        assert_eq!(src.q8_exports, 1);
        assert_eq!(src.fp_exports, 0);
        assert!(dst.got_q8_import);
        assert_eq!(dst.pos, 12);

        // Receiver accepts Q8, sender returns Ok(false) -> falls back to export_state.
        let mut src_no_q8 = Q8Mock { accepts_q8: false, supports_q8_export: false, q8_exports: 0, fp_exports: 0, got_q8_import: false, pos: 7 };
        let mut dst2 = Q8Mock { accepts_q8: true, supports_q8_export: false, q8_exports: 0, fp_exports: 0, got_q8_import: false, pos: 0 };
        run_state_handoff(&mut src_no_q8, &mut dst2, &mut buf, false, "src", "dst").unwrap();
        assert_eq!(src_no_q8.q8_exports, 0);
        assert_eq!(src_no_q8.fp_exports, 1);
        assert!(!dst2.got_q8_import);
        assert_eq!(dst2.pos, 7);

        // Receiver does not accept Q8 -> calls export_state directly.
        let mut src3 = Q8Mock { accepts_q8: true, supports_q8_export: true, q8_exports: 0, fp_exports: 0, got_q8_import: false, pos: 5 };
        let mut dst3 = Q8Mock { accepts_q8: false, supports_q8_export: true, q8_exports: 0, fp_exports: 0, got_q8_import: false, pos: 0 };
        run_state_handoff(&mut src3, &mut dst3, &mut buf, false, "src", "dst").unwrap();
        assert_eq!(src3.q8_exports, 0);
        assert_eq!(src3.fp_exports, 1);
        assert!(!dst3.got_q8_import);
        assert_eq!(dst3.pos, 5);
    }
}
