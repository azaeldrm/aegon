//! Integration tests for the pinned-memory pre-flight guard and GqaDense-MoE staged hybrid choice.

use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use aegon::{
    AegonBackend, AegonEngineOpts, AegonSessionOpts, AegonStatus, HybridBackendSession,
    StagedHybridConfig, StagedHybridFactory, StagedHybridModel, StagedHybridSession,
    aegon_engine_create, aegon_engine_destroy, aegon_engine_set_moe_top_k, aegon_last_error, aegon_model_free,
    aegon_model_load, aegon_session_create, aegon_session_destroy, aegon_trim_memory,
    session_staged_hybrid_stats,
};
use aegon_core::config::{MoeFfnConfig, Qwen35Config};
use aegon_core::format::{
    AegonWriter, ArchId, DType, EXPERT_ALIGN, ExpertDType, TENSOR_FLAG_EXPERT_ALIGN_4K,
    encode_expert_map_entry,
};
use aegon_core::mem_guard::{
    DEFAULT_MEM_MARGIN_BYTES, HybridMode, ScopedMemAvailableOverride, ScopedVkUmaOverride,
    choose_hybrid_mode,
};
use aegon_core::quant::{
    q4_row_stride_bytes, quantize_matrix_q2_g64, quantize_matrix_q3_g32, quantize_matrix_q4_g32,
    quantize_row_packed_q4_g32,
};
use aegon_core::weights::{WeightSource, aegon_expert_matrix_stride};
use aegon_hexagon::{planned_qwen35_hexagon_bytes, rpcmem_alloc_count};
use aegon_vulkan::{
    Qwen35VulkanModel, Qwen35VulkanSession, planned_qwen35_vulkan_bytes, vk_alloc_count,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

struct TempModelFile(PathBuf);
impl Drop for TempModelFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn make_minimal_tokenizer(vocab_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"AEGTOK1\0");
    out.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    for b in 0..256u32 {
        out.extend_from_slice(&b.min((vocab_size.saturating_sub(1)) as u32).to_le_bytes());
    }
    for id in 0..vocab_size {
        let s = format!("t{id}");
        let sb = s.as_bytes();
        out.extend_from_slice(&(sb.len() as u16).to_le_bytes());
        out.extend_from_slice(sb);
    }
    out.push(0u8);
    out
}

fn add_f32_vec(wr: &mut AegonWriter, name: &str, data: &[f32]) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    wr.add_tensor(name, DType::F32, &[data.len() as u64], &bytes)
        .unwrap();
}

fn add_q4_matrix(wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, rng: &mut Rng) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.05)).collect();
    let bytes = quantize_matrix_q4_g32(&data, rows, cols);
    wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
        .unwrap();
}

fn add_q4_embed(wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, rng: &mut Rng) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.05)).collect();
    let stride = q4_row_stride_bytes(cols);
    let mut bytes = vec![0u8; rows * stride];
    for r in 0..rows {
        quantize_row_packed_q4_g32(
            &data[r * cols..(r + 1) * cols],
            &mut bytes[r * stride..(r + 1) * stride],
        );
    }
    wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
        .unwrap();
}

fn add_q4_experts_3d(
    wr: &mut AegonWriter,
    name: &str,
    num_experts: usize,
    rows: usize,
    cols: usize,
    rng: &mut Rng,
) {
    let stride = aegon_expert_matrix_stride(DType::Q4G32, rows, cols).unwrap();
    let mut bytes = vec![0u8; num_experts * stride];
    for e in 0..num_experts {
        let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.05)).collect();
        let mat = quantize_matrix_q4_g32(&data, rows, cols);
        bytes[e * stride..e * stride + mat.len()].copy_from_slice(&mat);
    }
    wr.add_tensor(
        name,
        DType::Q4G32,
        &[num_experts as u64, rows as u64, cols as u64],
        &bytes,
    )
    .unwrap();
}

fn build_tiny_gqa_dense_moe_file(tag: &str) -> TempModelFile {
    let cfg = Qwen35Config {
        vocab_size: 64,
        hidden_size: 512,
        intermediate_size: 512,
        num_hidden_layers: 2,
        full_attention_interval: 1,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: [0, 0, 0],
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: false,
        gated_attention: true,
        attention_scale: 1.0 / 64.0f32.sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts: 4,
            top_k: 2,
            expert_intermediate: 512,
            shared_intermediate: 512,
            first_moe_layer: 1,
            routed_scaling: 1.0,
            norm_eps: 1e-20,
        }),
    };

    let mut rng = Rng::new(0x5eed_cafe_1234);
    let path = std::env::temp_dir().join(format!(
        "aegon_mem_guard_{tag}_{}.aegon",
        std::process::id()
    ));
    let cfg_json = cfg.to_json_bytes();
    let tok_bytes = make_minimal_tokenizer(cfg.vocab_size);
    let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg_json, &tok_bytes).unwrap();

    let hs = cfg.hidden_size;
    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    add_q4_embed(&mut wr, "token_embd.weight", cfg.vocab_size, hs, &mut rng);
    add_q4_matrix(&mut wr, "output.weight", cfg.vocab_size, hs, &mut rng);
    add_f32_vec(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &vec![1.0f32; hs]);
        add_f32_vec(
            &mut wr,
            &format!("{p}.post_attention_norm.weight"),
            &vec![1.0f32; hs],
        );
        add_q4_matrix(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(
            &mut wr,
            &format!("{p}.attn_output.weight"),
            hs,
            q_dim,
            &mut rng,
        );

        if cfg.is_moe_layer(l) {
            let moe = cfg.moe.as_ref().unwrap();
            let router: Vec<f32> = (0..moe.num_experts * hs).map(|_| rng.f32(0.1)).collect();
            let bias: Vec<f32> = (0..moe.num_experts).map(|_| rng.f32(0.01)).collect();
            add_f32_vec(&mut wr, &format!("{p}.ffn_gate_inp.weight"), &router);
            add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_gate_shexp.weight"),
                moe.shared_intermediate,
                hs,
                &mut rng,
            );
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_up_shexp.weight"),
                moe.shared_intermediate,
                hs,
                &mut rng,
            );
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_down_shexp.weight"),
                hs,
                moe.shared_intermediate,
                &mut rng,
            );
            add_q4_experts_3d(
                &mut wr,
                &format!("{p}.ffn_gate_exps.weight"),
                moe.num_experts,
                moe.expert_intermediate,
                hs,
                &mut rng,
            );
            add_q4_experts_3d(
                &mut wr,
                &format!("{p}.ffn_up_exps.weight"),
                moe.num_experts,
                moe.expert_intermediate,
                hs,
                &mut rng,
            );
            add_q4_experts_3d(
                &mut wr,
                &format!("{p}.ffn_down_exps.weight"),
                moe.num_experts,
                hs,
                moe.expert_intermediate,
                &mut rng,
            );
        } else {
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_gate.weight"),
                cfg.intermediate_size,
                hs,
                &mut rng,
            );
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_up.weight"),
                cfg.intermediate_size,
                hs,
                &mut rng,
            );
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_down.weight"),
                hs,
                cfg.intermediate_size,
                &mut rng,
            );
        }
    }

    wr.finish().unwrap();
    TempModelFile(path)
}

fn last_err_str() -> String {
    let p = unsafe { aegon_last_error() };
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

fn try_abi_load(path: &PathBuf, backend: AegonBackend) -> (AegonStatus, *mut aegon::AegonModel, *mut aegon::AegonEngine, String) {
    let c_dsp = CString::new("/nonexistent/dsp").unwrap();
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let opts = AegonEngineOpts {
        backend,
        num_threads: 1,
        dsp_lib_dir: c_dsp.as_ptr(),
        vk_cache_path: std::ptr::null(),
        max_context_len: 0,
        speculative_mode: 0,
    };
    let mut engine = std::ptr::null_mut();
    let st = unsafe { aegon_engine_create(&opts, &mut engine) };
    assert_eq!(st, AegonStatus::Ok);
    let mut model = std::ptr::null_mut();
    let st = unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) };
    let err = if st != AegonStatus::Ok {
        last_err_str()
    } else {
        String::new()
    };
    (st, model, engine, err)
}

/// The model is made with 2 experts per token: 1 loads, 3 is refused, 0 is the default.
#[test]
fn engine_moe_top_k_applies_to_the_next_model_load() {
    let tmp = build_tiny_gqa_dense_moe_file("top_k");
    let (st, model, engine, err) = try_abi_load(&tmp.0, AegonBackend::Cpu);
    assert_eq!(st, AegonStatus::Ok, "{err}");
    unsafe { aegon_model_free(model) };
    let path = CString::new(tmp.0.to_str().unwrap()).unwrap();
    for (top_k, want) in [(1, AegonStatus::Ok), (3, AegonStatus::ErrInvalidArg), (0, AegonStatus::Ok)] {
        let mut model = std::ptr::null_mut();
        unsafe {
            assert_eq!(aegon_engine_set_moe_top_k(engine, top_k), AegonStatus::Ok);
            assert_eq!(aegon_model_load(engine, path.as_ptr(), &mut model), want, "top_k={top_k}");
        }
        if want == AegonStatus::Ok {
            unsafe { aegon_model_free(model) };
        } else {
            assert!(model.is_null());
            assert!(last_err_str().contains("1..=2"), "{}", last_err_str());
        }
    }
    unsafe {
        aegon_engine_destroy(engine);
        assert_eq!(aegon_engine_set_moe_top_k(std::ptr::null_mut(), 1), AegonStatus::ErrInvalidArg);
    }
}

#[test]
fn mem_guard_refuses_tiny_fake_mem_available_and_allocates_nothing() {
    let tmp = build_tiny_gqa_dense_moe_file("refuse");
    let weights = WeightSource::open(&tmp.0).unwrap();

    let planned_vk = planned_qwen35_vulkan_bytes(&weights, 512).unwrap();
    let planned_hex = planned_qwen35_hexagon_bytes(&weights, 512).unwrap();
    assert!(planned_vk > 0, "expected positive planned_vk");
    assert!(planned_hex > 0, "expected positive planned_hex");

    // Inject tiny fake MemAvailable (64 KiB) without touching /proc.
    let _mem = ScopedMemAvailableOverride::new(Some(64 * 1024));

    // 1. Hexagon load must fail with ErrBackend and allocate zero rpcmem.
    let rpc_before = rpcmem_alloc_count();
    let (st, model, engine, err) = try_abi_load(&tmp.0, AegonBackend::Hexagon);
    assert_eq!(st, AegonStatus::ErrBackend, "expected ErrBackend, err={err}");
    assert!(model.is_null());
    assert!(err.contains("pinned memory"), "unexpected err: {err}");
    assert!(err.contains("MemAvailable"), "unexpected err: {err}");
    assert_eq!(rpcmem_alloc_count(), rpc_before, "Hexagon allocated rpcmem despite guard refusal");
    unsafe { aegon_engine_destroy(engine) };

    // 2. UMA/Android Vulkan load must fail with ErrBackend and allocate zero Vulkan buffers.
    {
        let _uma = ScopedVkUmaOverride::new(true);
        let vk_before = vk_alloc_count();
        let (st, model, engine, err) = try_abi_load(&tmp.0, AegonBackend::Vulkan);
        assert_eq!(st, AegonStatus::ErrBackend, "expected ErrBackend, err={err}");
        assert!(model.is_null());
        assert!(err.contains("pinned memory"), "unexpected err: {err}");
        assert!(err.contains("try --backend hexagon"), "unexpected err: {err}");
        assert_eq!(vk_alloc_count(), vk_before, "Vulkan allocated buffers despite guard refusal");
        unsafe { aegon_engine_destroy(engine) };

        // 3. Hybrid load must fail with ErrBackend and allocate neither Vulkan nor Hexagon buffers.
        let vk_before = vk_alloc_count();
        let rpc_before = rpcmem_alloc_count();
        let (st, model, engine, err) = try_abi_load(&tmp.0, AegonBackend::Hybrid);
        assert_eq!(st, AegonStatus::ErrBackend, "expected ErrBackend, err={err}");
        assert!(model.is_null());
        assert!(err.contains("pinned memory"), "unexpected err: {err}");
        assert!(err.contains("try --backend hexagon"), "unexpected err: {err}");
        assert_eq!(vk_alloc_count(), vk_before, "Hybrid allocated Vulkan buffers despite guard refusal");
        assert_eq!(rpcmem_alloc_count(), rpc_before, "Hybrid allocated rpcmem despite guard refusal");
        unsafe { aegon_engine_destroy(engine) };
    }

    // 4. Discrete GPU Vulkan load is NOT blocked by tiny fake MemAvailable (VRAM not counted).
    {
        let _dgpu = ScopedVkUmaOverride::new(false);
        let (st, model, engine, err) = try_abi_load(&tmp.0, AegonBackend::Vulkan);
        if st == AegonStatus::Ok {
            assert!(!model.is_null());
            unsafe {
                aegon_model_free(model);
                aegon_engine_destroy(engine);
            }
        } else {
            // If this test host has no Vulkan device at all, make sure it did NOT fail from mem_guard.
            assert!(
                !err.contains("pinned memory"),
                "discrete GPU should not trigger pinned-memory guard, got: {err}"
            );
            unsafe { aegon_engine_destroy(engine) };
        }
    }
}

#[test]
fn gqa_dense_moe_hybrid_selects_staged_and_never_double_pins() {
    let tmp = build_tiny_gqa_dense_moe_file("staged_choice");
    let weights = WeightSource::open(&tmp.0).unwrap();
    let planned_vk = planned_qwen35_vulkan_bytes(&weights, 2048).unwrap();
    let planned_hex = planned_qwen35_hexagon_bytes(&weights, 2048).unwrap();

    // Pure hybrid decision: GqaDense-MoE always picks Staged even when sum fits comfortably.
    let mode = choose_hybrid_mode(
        true,
        planned_vk,
        planned_hex,
        Some(16 * 1024 * 1024 * 1024),
        DEFAULT_MEM_MARGIN_BYTES,
        Some("try --backend hexagon"),
    )
    .unwrap();
    assert_eq!(mode, HybridMode::Staged);

    // End-to-end ABI load with ample fake MemAvailable and simulated UMA:
    // Because GqaDense-MoE uses Qwen35StagedHybridModel, aegon_model_load succeeds lazily
    // without allocating Vulkan or opening Hexagon simultaneously, and session_staged_hybrid_stats
    // reports Some(...) confirming the staged path was chosen.
    let _mem = ScopedMemAvailableOverride::new(Some(16 * 1024 * 1024 * 1024));
    let _uma = ScopedVkUmaOverride::new(true);
    let vk_before = vk_alloc_count();
    let rpc_before = rpcmem_alloc_count();

    let (st, model, engine, err) = try_abi_load(&tmp.0, AegonBackend::Hybrid);
    assert_eq!(st, AegonStatus::Ok, "staged hybrid load failed: {err}");
    assert_eq!(vk_alloc_count(), vk_before, "staged model load must not eagerly allocate Vulkan");
    assert_eq!(rpcmem_alloc_count(), rpc_before, "staged model load must not eagerly allocate rpcmem");

    let sess_opts = AegonSessionOpts {
        max_context_len: 256,
        temperature: 0.0,
        top_p: 0.95,
        top_k: 64,
        seed: 42,
        speculative_mode: 0,
    };
    let mut sess = std::ptr::null_mut();
    let st = unsafe { aegon_session_create(model, &sess_opts, &mut sess) };
    assert_eq!(st, AegonStatus::Ok);
    let staged_stats = unsafe { session_staged_hybrid_stats(sess) };
    assert!(
        staged_stats.is_some(),
        "tiny GqaDense-MoE hybrid must produce a staged hybrid session"
    );

    unsafe {
        aegon_session_destroy(sess);
        aegon_model_free(model);
        aegon_engine_destroy(engine);
    }
}

struct TrackingVkModel {
    model: Arc<Qwen35VulkanModel>,
    alive: Arc<AtomicBool>,
}

impl Drop for TrackingVkModel {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::SeqCst);
    }
}

struct TrackingVkSession {
    inner: Qwen35VulkanSession,
    _owner: Arc<TrackingVkModel>,
}

impl aegon_core::handoff::KvStateHandoff for TrackingVkSession {
    fn handoff_arch(&self) -> &'static str {
        self.inner.handoff_arch()
    }
    fn export_state(&mut self, out: &mut aegon_core::handoff::HandoffState) -> Result<(), String> {
        self.inner.export_state(out)
    }
    fn import_state(&mut self, st: &aegon_core::handoff::HandoffState) -> Result<(), String> {
        self.inner.import_state(st)
    }
}

impl HybridBackendSession for TrackingVkSession {
    fn max_ctx(&self) -> usize {
        self.inner.max_ctx
    }
    fn pos(&self) -> usize {
        self.inner.pos
    }
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.inner.prefill_tokens(tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.inner.forward_token(token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] {
        &self.inner.logits
    }
}

struct TinyGqaMoeVkStandinFactory {
    weights: WeightSource,
    prefill_alive: Arc<AtomicBool>,
    decode_saw_prefill_alive: Arc<AtomicUsize>,
}

impl StagedHybridFactory for TinyGqaMoeVkStandinFactory {
    type PrefillModel = TrackingVkModel;
    type PrefillSession = TrackingVkSession;
    type DecodeModel = Qwen35VulkanModel;
    type DecodeSession = Qwen35VulkanSession;

    fn load_prefill_model(&self, max_ctx: usize) -> Result<Arc<Self::PrefillModel>, String> {
        let m = Arc::new(Qwen35VulkanModel::load(self.weights.clone(), max_ctx)?);
        self.prefill_alive.store(true, Ordering::SeqCst);
        Ok(Arc::new(TrackingVkModel {
            model: m,
            alive: Arc::clone(&self.prefill_alive),
        }))
    }

    fn create_prefill_session(
        &self,
        model: Arc<Self::PrefillModel>,
        max_ctx: usize,
        _num_threads: usize,
    ) -> Result<Self::PrefillSession, String> {
        let sess = Qwen35VulkanSession::new(Arc::clone(&model.model), max_ctx)?;
        Ok(TrackingVkSession {
            inner: sess,
            _owner: model,
        })
    }

    fn load_decode_model(&self, max_ctx: usize) -> Result<Arc<Self::DecodeModel>, String> {
        if self.prefill_alive.load(Ordering::SeqCst) {
            self.decode_saw_prefill_alive.fetch_add(1, Ordering::SeqCst);
        }
        Qwen35VulkanModel::load(self.weights.clone(), max_ctx).map(Arc::new)
    }

    fn create_decode_session(
        &self,
        model: Arc<Self::DecodeModel>,
        max_ctx: usize,
        _num_threads: usize,
    ) -> Result<Self::DecodeSession, String> {
        Qwen35VulkanSession::new(model, max_ctx)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[test]
fn tiny_gqa_dense_moe_staged_lifecycle_drops_prefill_before_decode_and_matches_vulkan() {
    let tmp = build_tiny_gqa_dense_moe_file("staged_parity");
    let weights = WeightSource::open(&tmp.0).unwrap();
    let cfg = weights.load_qwen35_config().unwrap();
    let tok = weights.load_tokenizer().unwrap();

    // Verify planned >= actual resident device_bytes on the GPU when Vulkan is present.
    let planned_vk = planned_qwen35_vulkan_bytes(&weights, 256).unwrap();
    let ref_model = match Qwen35VulkanModel::load(weights.clone(), 256) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("skipping GPU staged parity test (no Vulkan device): {e}");
            return;
        }
    };
    assert!(
        planned_vk >= ref_model.device_bytes() as u64,
        "planned_vk ({planned_vk}) < actual device_bytes ({})",
        ref_model.device_bytes()
    );

    let prompt: Vec<u32> = (1..=36).collect();
    let mut ref_sess = Qwen35VulkanSession::new(Arc::clone(&ref_model), 256).unwrap();
    ref_sess.prefill_tokens(&prompt).unwrap();
    let mut ref_tokens = vec![argmax(&ref_sess.logits)];
    for _ in 0..4 {
        let next = *ref_tokens.last().unwrap();
        ref_sess.forward_token(next, true).unwrap();
        ref_tokens.push(argmax(&ref_sess.logits));
    }
    drop(ref_sess);
    drop(ref_model);

    let prefill_alive = Arc::new(AtomicBool::new(false));
    let overlap_count = Arc::new(AtomicUsize::new(0));
    let factory = TinyGqaMoeVkStandinFactory {
        weights,
        prefill_alive: Arc::clone(&prefill_alive),
        decode_saw_prefill_alive: Arc::clone(&overlap_count),
    };
    let staged_model = Arc::new(StagedHybridModel::new(factory, tok, cfg.eos_token_ids, 256));
    let mut staged_cfg = StagedHybridConfig::default();
    staged_cfg.prefill_min_tokens = 16;
    let mut staged_sess = StagedHybridSession::new(staged_model, 256, 1, staged_cfg).unwrap();

    staged_sess.prefill_tokens(&prompt).unwrap();
    assert!(
        !prefill_alive.load(Ordering::SeqCst),
        "prefill model must be dropped before decode"
    );
    assert_eq!(
        overlap_count.load(Ordering::SeqCst),
        0,
        "prefill and decode models must never be co-resident"
    );
    assert!(staged_sess.staged_stats().prefill_released);
    assert_eq!(staged_sess.staged_stats().handoff_count, 1);

    let mut staged_tokens = vec![argmax(staged_sess.logits())];
    for _ in 0..4 {
        let next = *staged_tokens.last().unwrap();
        staged_sess.forward_token(next, true).unwrap();
        staged_tokens.push(argmax(staged_sess.logits()));
    }
    assert_eq!(staged_tokens, ref_tokens, "staged GqaDense-MoE token mismatch vs Vulkan");
}

#[test]
fn aegon_cli_exits_nonzero_with_stderr_message_when_guard_refuses() {
    let tmp = build_tiny_gqa_dense_moe_file("cli_refuse");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_aegon-cli"))
        .arg(&tmp.0)
        .args(["--backend", "hexagon", "--max-tokens", "1"])
        .env("AEGON_MEM_MARGIN_MB", "999999999")
        .output()
        .expect("failed to launch aegon-cli");
    assert!(
        !out.status.success(),
        "expected non-zero exit when mem guard refuses, got status={}",
        out.status
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("pinned memory") && stderr.contains("MemAvailable"),
        "expected pinned-memory message on stderr, got:\n{stderr}"
    );
}

#[test]
fn qwen35_moe_hexagon_clamps_cache_to_budget_and_refuses_below_floor() {
    // Build a tiny GqaDense-MoE with 64 experts (> 32-slot floor) so clamping is observable.
    let cfg = Qwen35Config {
        vocab_size: 64,
        hidden_size: 512,
        intermediate_size: 512,
        num_hidden_layers: 2,
        full_attention_interval: 1,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: [0, 0, 0],
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: false,
        gated_attention: true,
        attention_scale: 1.0 / 64.0f32.sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts: 64,
            top_k: 2,
            expert_intermediate: 512,
            shared_intermediate: 512,
            first_moe_layer: 1,
            routed_scaling: 1.0,
            norm_eps: 1e-20,
        }),
    };
    let mut rng = Rng::new(0x1234_5678);
    let path = std::env::temp_dir().join(format!(
        "aegon_mem_guard_clamp64_{}.aegon",
        std::process::id()
    ));
    let cfg_json = cfg.to_json_bytes();
    let tok_bytes = make_minimal_tokenizer(cfg.vocab_size);
    let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg_json, &tok_bytes).unwrap();
    let hs = cfg.hidden_size;
    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    add_q4_embed(&mut wr, "token_embd.weight", cfg.vocab_size, hs, &mut rng);
    add_q4_matrix(&mut wr, "output.weight", cfg.vocab_size, hs, &mut rng);
    add_f32_vec(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);
    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &vec![1.0f32; hs]);
        add_f32_vec(&mut wr, &format!("{p}.post_attention_norm.weight"), &vec![1.0f32; hs]);
        add_q4_matrix(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, &mut rng);
        if cfg.is_moe_layer(l) {
            let moe = cfg.moe.as_ref().unwrap();
            add_f32_vec(&mut wr, &format!("{p}.ffn_gate_inp.weight"), &vec![0.01f32; moe.num_experts * hs]);
            add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &vec![0.0f32; moe.num_experts]);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_gate_shexp.weight"), moe.shared_intermediate, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_up_shexp.weight"), moe.shared_intermediate, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_down_shexp.weight"), hs, moe.shared_intermediate, &mut rng);
            add_q4_experts_3d(&mut wr, &format!("{p}.ffn_gate_exps.weight"), moe.num_experts, moe.expert_intermediate, hs, &mut rng);
            add_q4_experts_3d(&mut wr, &format!("{p}.ffn_up_exps.weight"), moe.num_experts, moe.expert_intermediate, hs, &mut rng);
            add_q4_experts_3d(&mut wr, &format!("{p}.ffn_down_exps.weight"), moe.num_experts, hs, moe.expert_intermediate, &mut rng);
        } else {
            add_q4_matrix(&mut wr, &format!("{p}.ffn_gate.weight"), cfg.intermediate_size, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_up.weight"), cfg.intermediate_size, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_down.weight"), hs, cfg.intermediate_size, &mut rng);
        }
    }
    wr.finish().unwrap();
    let tmp = TempModelFile(path);
    let weights = WeightSource::open(&tmp.0).unwrap();

    // Plentiful RAM: full 64-expert cache planned.
    let full_planned = {
        let _m = ScopedMemAvailableOverride::new(Some(16 * 1024 * 1024 * 1024));
        planned_qwen35_hexagon_bytes(&weights, 512).unwrap()
    };

    // Each expert is ~112 KiB -> 64 experts ~7.2 MiB, 32-slot floor ~3.6 MiB.
    // Give budget = full_planned - 1 MiB (tight, above floor) -> must clamp cleanly to <= budget!
    let margin = DEFAULT_MEM_MARGIN_BYTES;
    let tight_budget = full_planned - 1024 * 1024;
    let tight_avail = tight_budget + margin;
    {
        let _m = ScopedMemAvailableOverride::new(Some(tight_avail));
        let clamped_planned = planned_qwen35_hexagon_bytes(&weights, 512).unwrap();
        assert!(
            clamped_planned <= tight_budget,
            "expected clamped planned ({clamped_planned}) <= tight_budget ({tight_budget})"
        );
        assert!(
            clamped_planned < full_planned,
            "expected clamped planned ({clamped_planned}) < full ({full_planned})"
        );
        assert!(aegon_core::mem_guard::check_pinned_memory(clamped_planned, None).is_ok());

        // Even with explicit AEGON_MOE_CACHE_MB=2048, must clamp to fit tight_budget instead of refusing.
        unsafe { std::env::set_var("AEGON_MOE_CACHE_MB", "2048") };
        let clamped_explicit = planned_qwen35_hexagon_bytes(&weights, 512).unwrap();
        unsafe { std::env::remove_var("AEGON_MOE_CACHE_MB") };
        assert!(
            clamped_explicit <= tight_budget,
            "explicit cache should clamp to <= tight_budget ({tight_budget}), got {clamped_explicit}"
        );
        assert!(aegon_core::mem_guard::check_pinned_memory(clamped_explicit, None).is_ok());
    }

    // Below floor: budget = 512 KiB (cannot fit static + 32-slot floor) -> must refuse cleanly!
    {
        let _m = ScopedMemAvailableOverride::new(Some(margin + 512 * 1024));
        let floor_planned = planned_qwen35_hexagon_bytes(&weights, 512).unwrap();
        assert!(floor_planned > 512 * 1024);
        let (st, model, engine, err) = try_abi_load(&tmp.0, AegonBackend::Hexagon);
        assert_eq!(st, AegonStatus::ErrBackend, "expected ErrBackend below floor, err={err}");
        assert!(model.is_null());
        assert!(err.contains("pinned memory"), "unexpected err: {err}");
        unsafe { aegon_engine_destroy(engine) };
    }
}

#[test]
fn qwen35_aegon_moe_bounded_trim_memory_and_hybrid_refusal() {
    let hs = 512usize;
    let exp_inter = 512usize;
    let num_experts = 24usize;
    let cfg = Qwen35Config {
        vocab_size: 64,
        hidden_size: hs,
        intermediate_size: hs,
        num_hidden_layers: 3,
        full_attention_interval: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: [0, 0, 0],
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: false,
        gated_attention: true,
        attention_scale: 1.0 / 64.0f32.sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k: 6,
            expert_intermediate: exp_inter,
            shared_intermediate: exp_inter,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
    };
    let mut rng = Rng::new(0x721a_5eed);
    let path = std::env::temp_dir().join(format!(
        "aegon_mem_guard_aegon_moe_t2_{}.aegon",
        std::process::id()
    ));
    let mut wr = AegonWriter::create(
        &path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &make_minimal_tokenizer(cfg.vocab_size),
    )
    .unwrap();
    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    add_q4_embed(&mut wr, "token_embd.weight", cfg.vocab_size, hs, &mut rng);
    add_q4_matrix(&mut wr, "output.weight", cfg.vocab_size, hs, &mut rng);
    add_f32_vec(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);

    let align4k = |x: usize| (x + EXPERT_ALIGN as usize - 1) & !(EXPERT_ALIGN as usize - 1);
    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &vec![1.0f32; hs]);
        add_f32_vec(&mut wr, &format!("{p}.post_attention_norm.weight"), &vec![1.0f32; hs]);
        add_q4_matrix(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, &mut rng);
        if l == 0 {
            add_q4_matrix(&mut wr, &format!("{p}.ffn_gate.weight"), hs, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_up.weight"), hs, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_down.weight"), hs, hs, &mut rng);
        } else {
            let moe = cfg.moe.as_ref().unwrap();
            let router: Vec<f32> = (0..num_experts * hs).map(|_| rng.f32(0.1)).collect();
            let bias: Vec<f32> = (0..num_experts).map(|_| rng.f32(0.02)).collect();
            add_f32_vec(&mut wr, &format!("{p}.ffn_gate_inp.weight"), &router);
            add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_gate_shexp.weight"), exp_inter, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_up_shexp.weight"), exp_inter, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_down_shexp.weight"), hs, exp_inter, &mut rng);
            let mut q2_eids = Vec::new();
            let mut q3_eids = Vec::new();
            let mut map_u16 = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                if e % 3 == 0 {
                    map_u16.push(encode_expert_map_entry(ExpertDType::Q3G32, q3_eids.len()).unwrap());
                    q3_eids.push(e);
                } else {
                    map_u16.push(encode_expert_map_entry(ExpertDType::Q2G64, q2_eids.len()).unwrap());
                    q2_eids.push(e);
                }
            }
            for (dt, cnt) in [
                (ExpertDType::Q2G64, q2_eids.len()),
                (ExpertDType::Q3G32, q3_eids.len()),
            ] {
                let rec = dt.record_bytes(hs, exp_inter);
                let s4k = align4k(rec);
                let mut blob = vec![0u8; cnt * s4k];
                for li in 0..cnt {
                    let gw: Vec<f32> = (0..exp_inter * hs).map(|_| rng.f32(0.05)).collect();
                    let uw: Vec<f32> = (0..exp_inter * hs).map(|_| rng.f32(0.05)).collect();
                    let dw: Vec<f32> = (0..hs * exp_inter).map(|_| rng.f32(0.05)).collect();
                    let (gb, ub, db) = match dt {
                        ExpertDType::Q2G64 => (
                            quantize_matrix_q2_g64(&gw, exp_inter, hs),
                            quantize_matrix_q2_g64(&uw, exp_inter, hs),
                            quantize_matrix_q2_g64(&dw, hs, exp_inter),
                        ),
                        ExpertDType::Q3G32 => (
                            quantize_matrix_q3_g32(&gw, exp_inter, hs),
                            quantize_matrix_q3_g32(&uw, exp_inter, hs),
                            quantize_matrix_q3_g32(&dw, hs, exp_inter),
                        ),
                        _ => unreachable!(),
                    };
                    let b0 = li * s4k;
                    blob[b0..b0 + gb.len()].copy_from_slice(&gb);
                    blob[b0 + gb.len()..b0 + gb.len() + ub.len()].copy_from_slice(&ub);
                    blob[b0 + gb.len() + ub.len()..b0 + rec].copy_from_slice(&db);
                }
                wr.add_tensor_with_flags(
                    &format!("{p}.{}", dt.tensor_suffix()),
                    dt.dtype(),
                    &[cnt as u64, s4k as u64],
                    TENSOR_FLAG_EXPERT_ALIGN_4K | 6,
                    &blob,
                )
                .unwrap();
            }
            let mut map_bytes = Vec::with_capacity(map_u16.len() * 2);
            for &m in &map_u16 {
                map_bytes.extend_from_slice(&m.to_le_bytes());
            }
            wr.add_tensor(
                &format!("{p}.exps_map"),
                DType::U16,
                &[moe.num_experts as u64],
                &map_bytes,
            )
            .unwrap();
        }
    }
    wr.finish().unwrap();
    let tmp = TempModelFile(path);

    // 1. Bounded Vulkan session populates T2 on T1 eviction; aegon_trim_memory(80) frees it.
    unsafe {
        std::env::set_var("AEGON_MOE_CACHE_MB", "1");
        std::env::set_var("AEGON_RAM_TIER", "64");
    }
    let model = Arc::new(Qwen35VulkanModel::load(WeightSource::open(&tmp.0).unwrap(), 64).unwrap());
    assert_eq!(model.moe_mode(), aegon_vulkan::Qwen35MoeMode::AegonBounded);
    let mut sess = Qwen35VulkanSession::new(Arc::clone(&model), 64).unwrap();
    sess.prefill_tokens(&[1, 5, 9, 13, 17, 21, 25, 29]).unwrap();
    for &t in &[3u32, 7, 11, 15] {
        sess.forward_token(t, true).unwrap();
    }
    let freed_while_alive = unsafe { aegon_trim_memory(80) };
    assert!(
        freed_while_alive > 0,
        "expected aegon_trim_memory(80) to free bounded Qwen35 T2 bytes, got 0"
    );
    // Inference continues cleanly after T2 trim.
    sess.forward_token(19, true).unwrap();
    drop(sess);
    drop(model);
    unsafe {
        std::env::remove_var("AEGON_MOE_CACHE_MB");
        std::env::remove_var("AEGON_RAM_TIER");
    }
    let freed_after_drop = unsafe { aegon_trim_memory(80) };
    assert_eq!(
        freed_after_drop, 0,
        "dropping bounded Qwen35 session must release all T2 chunks before Hexagon loads"
    );

    // 2. Fake-UMA refusal on AegonBackend::Vulkan and AegonBackend::Hybrid allocates 0 buffers.
    {
        let _uma = ScopedVkUmaOverride::new(true);
        let _mem = ScopedMemAvailableOverride::new(Some(64 * 1024));
        let vk_before = vk_alloc_count();
        let rpc_before = rpcmem_alloc_count();
        let (st, m_ptr, eng, err) = try_abi_load(&tmp.0, AegonBackend::Vulkan);
        assert_eq!(st, AegonStatus::ErrBackend, "expected Vulkan ErrBackend, err={err}");
        assert!(m_ptr.is_null());
        assert_eq!(vk_alloc_count(), vk_before);
        unsafe { aegon_engine_destroy(eng) };

        let (st, m_ptr, eng, err) = try_abi_load(&tmp.0, AegonBackend::Hybrid);
        assert_eq!(st, AegonStatus::ErrBackend, "expected Hybrid ErrBackend, err={err}");
        assert!(m_ptr.is_null());
        assert_eq!(vk_alloc_count(), vk_before);
        assert_eq!(rpcmem_alloc_count(), rpc_before);
        unsafe { aegon_engine_destroy(eng) };
    }
}

