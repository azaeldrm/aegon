//! Rust-only functions for the integration tests and benchmark tools. Not part of the C ABI.

use super::*;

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
