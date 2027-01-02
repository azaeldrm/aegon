use super::*;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::time::Duration;

fn test_cached_meta(path: &Path, family: &str, vocab_size: u32, max_loops: u32, vtcm_bytes: u64) -> CachedModelMeta {
    let id = model_id_from_path(path).replace('\0', "_");
    CachedModelMeta {
        id: CString::new(id.as_str()).unwrap_or_else(|_| CString::new("model").unwrap()),
        name: CString::new(id.as_str()).unwrap_or_else(|_| CString::new("model").unwrap()),
        family: CString::new(family).unwrap(),
        license: CString::new("").unwrap(),
        memory_bytes: estimate_model_memory_bytes(path),
        max_context_len: 256,
        vocab_size,
        has_vision: 0,
        is_moe: 0,
        max_loops,
        vtcm_bytes,
    }
}

fn make_test_engine(
    model: ModelInner,
    model_path: PathBuf,
    route: AegonRoute,
    loaded_max_ctx: Option<usize>,
    speculative_enabled: bool,
) -> *mut AegonEngine {
    let vocab_size = model.tokenizer().vocab.len().min(u32::MAX as usize) as u32;
    let max_loops = model.max_loops();
    let vtcm_bytes = model.vtcm_bytes();
    let meta = test_cached_meta(&model_path, "dory2", vocab_size, max_loops, vtcm_bytes);
    Box::into_raw(Box::new(AegonEngine {
        model,
        model_path,
        vision: None,
        coord: Arc::new(EngineCoordinator::new(route)),
        meta,
        num_threads: 1,
        npu_wait_ms: DEFAULT_NPU_WAIT_MS as u32,
        loaded_max_ctx,
        speculative_enabled,
        standalone: Mutex::new(None),
    }))
}

fn default_session_opts(max_context_len: u32) -> AegonSessionOpts {
    AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len,
        temperature: 0.0,
        top_p: 0.95,
        top_k: 64,
        seed: 42,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    }
}

fn default_result() -> AegonResult {
    AegonResult {
        struct_size: std::mem::size_of::<AegonResult>(),
        ..AegonResult::default()
    }
}

fn last_err_string() -> String {
    // SAFETY: `aegon_last_error` returns a valid thread-local NUL-terminated string that is never null.
    unsafe { CStr::from_ptr(aegon_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn status_name_string(status: c_int) -> String {
    // SAFETY: `aegon_status_name` returns a static NUL-terminated string for every integer input.
    unsafe { CStr::from_ptr(aegon_status_name(status)) }
        .to_string_lossy()
        .into_owned()
}

fn build_tiny_varied_cpu_gqa_pack(path: &Path) {
    use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
    use aegon_core::format::{AegonWriter, ArchId, DType};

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

    let mut rng = 0xC077_ACEDu64;
    let mut nf_scaled = |scale: f32| -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * scale
    };
    let mut mk_f32_scaled = |n: usize, scale: f32| -> Vec<u8> {
        (0..n).flat_map(|_| nf_scaled(scale).to_le_bytes()).collect()
    };
    let ones = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };

    let tok = AegonTokenizer {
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

    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mut wr = AegonWriter::create(
        path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor(
        "token_embd.weight",
        DType::F32,
        &[vocab as u64, hs as u64],
        &mk_f32_scaled(vocab * hs, 0.8),
    )
    .unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones(hs))
        .unwrap();
    for l in 0..layer_kinds.len() {
        wr.add_tensor(
            &format!("blk.{l}.attn_norm.weight"),
            DType::F32,
            &[hs as u64],
            &ones(hs),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.post_attention_norm.weight"),
            DType::F32,
            &[hs as u64],
            &ones(hs),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.attn_q.weight"),
            DType::F32,
            &[q_dim as u64, hs as u64],
            &mk_f32_scaled(q_dim * hs, 1.0),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.attn_k.weight"),
            DType::F32,
            &[kv_dim as u64, hs as u64],
            &mk_f32_scaled(kv_dim * hs, 1.0),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.attn_v.weight"),
            DType::F32,
            &[kv_dim as u64, hs as u64],
            &mk_f32_scaled(kv_dim * hs, 1.5),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.attn_output.weight"),
            DType::F32,
            &[hs as u64, q_dim as u64],
            &mk_f32_scaled(hs * q_dim, 1.5),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.attn_q_norm.weight"),
            DType::F32,
            &[hd as u64],
            &ones(hd),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.attn_k_norm.weight"),
            DType::F32,
            &[hd as u64],
            &ones(hd),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.ffn_gate.weight"),
            DType::F32,
            &[inter as u64, hs as u64],
            &mk_f32_scaled(inter * hs, 0.2),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.ffn_up.weight"),
            DType::F32,
            &[inter as u64, hs as u64],
            &mk_f32_scaled(inter * hs, 0.2),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.ffn_down.weight"),
            DType::F32,
            &[hs as u64, inter as u64],
            &mk_f32_scaled(hs * inter, 0.2),
        )
        .unwrap();
    }
    wr.finish().unwrap();
}

#[test]
fn opts_struct_c_abi_layout_64bit() {
    assert_eq!(std::mem::offset_of!(AegonOptions, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonModelInfo, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonGenerateParams, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonResult, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonSessionOpts, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonStats, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonSpecStats, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonVisionStats, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonHardwareEvent, struct_size), 0);
    assert_eq!(std::mem::offset_of!(AegonImage, struct_size), 0);

    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(std::mem::align_of::<AegonOptions>(), 8);
        assert_eq!(std::mem::offset_of!(AegonOptions, model_path), 8);
        assert_eq!(std::mem::offset_of!(AegonOptions, route), 16);
        assert_eq!(std::mem::offset_of!(AegonOptions, threads), 20);
        assert_eq!(std::mem::offset_of!(AegonOptions, low_priority), 24);
        assert_eq!(std::mem::offset_of!(AegonOptions, npu_wait_ms), 28);
        assert_eq!(std::mem::offset_of!(AegonOptions, dsp_lib_dir), 32);
        assert_eq!(std::mem::offset_of!(AegonOptions, vk_cache_path), 40);
        assert_eq!(std::mem::offset_of!(AegonOptions, max_context_len), 48);
        assert_eq!(std::mem::offset_of!(AegonOptions, speculative_mode), 52);
        assert_eq!(std::mem::offset_of!(AegonOptions, moe_top_k), 56);
        assert_eq!(std::mem::offset_of!(AegonOptions, skip_routes), 60);
        assert_eq!(std::mem::size_of::<AegonOptions>(), 64);

        assert_eq!(std::mem::size_of::<AegonSessionOpts>(), 40);
        assert_eq!(std::mem::align_of::<AegonSessionOpts>(), 8);
        assert_eq!(std::mem::offset_of!(AegonSessionOpts, max_context_len), 8);
        assert_eq!(std::mem::offset_of!(AegonSessionOpts, temperature), 12);
        assert_eq!(std::mem::offset_of!(AegonSessionOpts, top_p), 16);
        assert_eq!(std::mem::offset_of!(AegonSessionOpts, top_k), 20);
        assert_eq!(std::mem::offset_of!(AegonSessionOpts, seed), 24);
        assert_eq!(std::mem::offset_of!(AegonSessionOpts, speculative_mode), 32);

        assert_eq!(std::mem::size_of::<AegonHardwareEvent>(), 40);
        assert_eq!(std::mem::offset_of!(AegonHardwareEvent, r#type), 8);
        assert_eq!(std::mem::offset_of!(AegonHardwareEvent, route), 12);
        assert_eq!(std::mem::offset_of!(AegonHardwareEvent, reason), 16);
        assert_eq!(std::mem::offset_of!(AegonHardwareEvent, job), 24);
        assert_eq!(std::mem::offset_of!(AegonHardwareEvent, waited_ms), 32);
    }
    assert_eq!(AegonSpeculativeMode::Default as u32, 0);
    assert_eq!(AegonSpeculativeMode::On as u32, 1);
    assert_eq!(AegonSpeculativeMode::Off as u32, 2);
}

#[test]
fn load_accepts_explicit_options_and_rejects_invalid_enums() {
    let path = std::env::temp_dir().join(format!(
        "aegon_load_opts_test_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();

    let mut opts = AegonOptions::default();
    // SAFETY: `opts` is a valid writable `AegonOptions`.
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_path.as_ptr();
    opts.route = AegonRoute::Cpu;
    opts.threads = 2;
    opts.low_priority = 0;
    opts.npu_wait_ms = 500;
    opts.max_context_len = 256;
    opts.speculative_mode = AegonSpeculativeMode::Off as u32;

    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid pointers with NUL-terminated paths.
    let st = unsafe { aegon_load(&opts, &mut engine) };
    assert_eq!(st, AegonStatus::Ok, "{}", last_err_string());
    assert!(!engine.is_null());
    // SAFETY: `engine` was returned by `aegon_load`.
    unsafe {
        assert_eq!(aegon_active_route(engine), AegonRoute::Cpu);
        assert_eq!((*engine).num_threads, 2);
        assert_eq!((*engine).npu_wait_ms, 500);
        assert!(!(*engine).speculative_enabled);
        aegon_unload(engine);
    }

    let mut null_eng: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(
        // SAFETY: testing NULL argument handling.
        unsafe { aegon_load(std::ptr::null(), &mut null_eng) },
        AegonStatus::ErrInvalidUse
    );
    assert!(null_eng.is_null());

    assert_eq!(
        // SAFETY: testing NULL out pointer handling.
        unsafe { aegon_load(&opts, std::ptr::null_mut()) },
        AegonStatus::ErrInvalidUse
    );

    let mut no_path = opts;
    no_path.model_path = std::ptr::null();
    assert_eq!(
        // SAFETY: `no_path` is a valid `AegonOptions` with NULL `model_path`.
        unsafe { aegon_load(&no_path, &mut null_eng) },
        AegonStatus::ErrInvalidUse
    );

    let mut bad_size = opts;
    bad_size.struct_size = 4;
    assert_eq!(
        // SAFETY: `bad_size` is a valid `AegonOptions` with undersized `struct_size`.
        unsafe { aegon_load(&bad_size, &mut null_eng) },
        AegonStatus::ErrInvalidUse
    );

    for bad_route in [-1 as c_int, 4, 99, c_int::MAX] {
        let raw = RawAegonOptions {
            struct_size: std::mem::size_of::<RawAegonOptions>(),
            model_path: c_path.as_ptr(),
            route: bad_route,
            threads: 1,
            low_priority: 1,
            npu_wait_ms: DEFAULT_NPU_WAIT_MS,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: AegonSpeculativeMode::Default as u32,
            moe_top_k: 0,
            skip_routes: 0,
        };
        let mut eng: *mut AegonEngine = std::ptr::null_mut();
        // SAFETY: `RawAegonOptions` matches `AegonOptions` layout per static assertions.
        let st = unsafe {
            aegon_load(
                (&raw as *const RawAegonOptions).cast::<AegonOptions>(),
                &mut eng,
            )
        };
        assert_eq!(st, AegonStatus::ErrInvalidUse, "bad_route={bad_route}");
        assert!(eng.is_null());
    }

    for bad_spec in [3u32, 99, u32::MAX] {
        let mut bad_opts = opts;
        bad_opts.speculative_mode = bad_spec;
        let mut eng: *mut AegonEngine = std::ptr::null_mut();
        // SAFETY: `bad_opts` is a valid `AegonOptions`.
        let st = unsafe { aegon_load(&bad_opts, &mut eng) };
        assert_eq!(st, AegonStatus::ErrInvalidUse, "bad_spec={bad_spec}");
        assert!(eng.is_null());
    }

    let mut neg_threads = opts;
    neg_threads.threads = -1;
    assert_eq!(
        // SAFETY: `neg_threads` is a valid `AegonOptions`.
        unsafe { aegon_load(&neg_threads, &mut null_eng) },
        AegonStatus::ErrInvalidUse
    );

    let mut neg_wait = opts;
    neg_wait.npu_wait_ms = -5;
    assert_eq!(
        // SAFETY: `neg_wait` is a valid `AegonOptions`.
        unsafe { aegon_load(&neg_wait, &mut null_eng) },
        AegonStatus::ErrInvalidUse
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn c_abi_enum_try_from_roundtrip_and_invalid_rejection() {
    let routes = [
        (AegonRoute::Auto, 0),
        (AegonRoute::Npu, 1),
        (AegonRoute::Gpu, 2),
        (AegonRoute::Cpu, 3),
    ];
    for (r, disc) in routes {
        assert_eq!(r as c_int, disc);
        assert_eq!(AegonRoute::try_from(disc), Ok(r));
    }
    assert_eq!(AegonRoute::try_from(-1), Err(()));
    assert_eq!(AegonRoute::try_from(4), Err(()));

    assert_eq!(AegonLogLevel::Info as c_int, 0);
    assert_eq!(AegonLogLevel::Warn as c_int, 1);

    assert_eq!(AegonHardwareEventType::Yielded as c_int, 0);
    assert_eq!(AegonHardwareEventType::Resumed as c_int, 1);
    assert_eq!(AegonHardwareEventType::Waiting as c_int, 2);
    assert_eq!(AegonHardwareEventType::FellBack as c_int, 3);
    assert_eq!(AegonHardwareEventType::Returned as c_int, 4);
    assert_eq!(AegonHardwareEventType::NpuDropped as c_int, 5);

    assert_eq!(AegonHardwareReason::None as c_int, 0);
    assert_eq!(AegonHardwareReason::NpuBusy as c_int, 1);
    assert_eq!(AegonHardwareReason::NpuFailed as c_int, 2);
    assert_eq!(AegonHardwareReason::NotSupported as c_int, 3);
    assert_eq!(AegonHardwareReason::AppRequest as c_int, 4);

    let profiles = [
        (AegonPackProfile::Q4, 0, PackProfile::Q4),
        (AegonPackProfile::Q3M, 1, PackProfile::Q3M),
        (AegonPackProfile::Q3S, 2, PackProfile::Q3S),
    ];
    for (p, disc, expected_core) in profiles {
        assert_eq!(p as c_int, disc);
        assert_eq!(AegonPackProfile::try_from(disc), Ok(p));
        assert_eq!(PackProfile::from(p), expected_core);
    }
    assert_eq!(AegonPackProfile::try_from(-1), Err(()));
    assert_eq!(AegonPackProfile::try_from(3), Err(()));

    let modes = [
        (AegonSpeculativeMode::Default, 0),
        (AegonSpeculativeMode::On, 1),
        (AegonSpeculativeMode::Off, 2),
    ];
    for (m, disc) in modes {
        assert_eq!(m as u32, disc);
        assert_eq!(AegonSpeculativeMode::try_from(disc), Ok(m));
    }
    assert_eq!(AegonSpeculativeMode::try_from(3), Err(()));
    assert_eq!(AegonSpeculativeMode::try_from(u32::MAX), Err(()));
}

#[test]
fn abi_version_status_names_and_error_kinds() {
    // SAFETY: `aegon_abi_version` takes no arguments and has no preconditions.
    assert_eq!(unsafe { aegon_abi_version() }, 1);

    let expected = [
        (AegonStatus::Ok, 0, "OK"),
        (AegonStatus::ErrInvalidUse, 1, "INVALID_USE"),
        (AegonStatus::ErrOutOfMemory, 2, "OUT_OF_MEMORY"),
        (AegonStatus::ErrModelInvalid, 3, "MODEL_INVALID"),
        (AegonStatus::ErrHardwareFailed, 4, "HARDWARE_FAILED"),
        (AegonStatus::ErrNpuBusy, 5, "NPU_BUSY"),
        (AegonStatus::ErrEngineBusy, 6, "ENGINE_BUSY"),
        (AegonStatus::ErrCancelled, 7, "CANCELLED"),
        (AegonStatus::ErrTimeout, 8, "TIMEOUT"),
        (AegonStatus::ErrInput, 9, "INPUT"),
        (AegonStatus::ErrInputTooLong, 10, "INPUT_TOO_LONG"),
        (AegonStatus::ErrPermission, 11, "PERMISSION"),
        (AegonStatus::ErrInternal, 12, "INTERNAL"),
    ];
    for (st, num, name) in expected {
        assert_eq!(st as c_int, num);
        let got = status_name_string(num);
        assert_eq!(got, name);
        assert!(!got.is_empty());
        // SAFETY: `aegon_last_error` never returns null.
        let err_ptr = unsafe { aegon_last_error() };
        assert!(!err_ptr.is_null());
    }
    for bad in [-1 as c_int, -100, 13, 999, c_int::MIN, c_int::MAX] {
        assert_eq!(status_name_string(bad), "UNKNOWN", "bad={bad}");
    }
}

#[test]
fn abi_init_helpers_and_versioned_struct_sizes() {
    let mut opts = std::mem::MaybeUninit::<AegonOptions>::uninit();
    // SAFETY: `opts` is valid writable storage of `size_of::<AegonOptions>()` bytes.
    unsafe { aegon_options_init(opts.as_mut_ptr(), std::mem::size_of::<AegonOptions>()) };
    // SAFETY: `aegon_options_init` initialized the entire struct.
    let opts = unsafe { opts.assume_init() };
    assert_eq!(opts.struct_size, std::mem::size_of::<AegonOptions>());
    assert_eq!(opts.route, AegonRoute::Auto);
    assert_eq!(opts.threads, 0);
    assert_eq!(opts.low_priority, 1);
    assert_eq!(opts.npu_wait_ms, 2000);
    assert!(opts.model_path.is_null());
    assert!(opts.dsp_lib_dir.is_null());
    assert!(opts.vk_cache_path.is_null());
    assert_eq!(opts.max_context_len, 0);
    assert_eq!(opts.speculative_mode, AegonSpeculativeMode::Default as u32);
    assert_eq!(opts.moe_top_k, 0);
    assert_eq!(opts.skip_routes, 0);

    let mut gp = std::mem::MaybeUninit::<AegonGenerateParams>::uninit();
    // SAFETY: `gp` is valid writable storage.
    unsafe {
        aegon_generate_params_init(gp.as_mut_ptr(), std::mem::size_of::<AegonGenerateParams>());
    }
    // SAFETY: `aegon_generate_params_init` initialized the entire struct.
    let gp = unsafe { gp.assume_init() };
    assert_eq!(gp.struct_size, std::mem::size_of::<AegonGenerateParams>());
    assert!(gp.prompt.is_null());
    assert_eq!(gp.prompt_len, 0);
    assert!(gp.listener.is_none());
    assert_eq!(gp.job, 0);
    assert_eq!(gp.max_new_tokens, 256);
    assert_eq!(gp.temperature, 0.0);
    assert_eq!(gp.top_p, 0.95);
    assert_eq!(gp.top_k, 64);

    let mut so = std::mem::MaybeUninit::<AegonSessionOpts>::uninit();
    // SAFETY: `so` is valid writable storage.
    unsafe { aegon_session_opts_init(so.as_mut_ptr(), std::mem::size_of::<AegonSessionOpts>()) };
    // SAFETY: `aegon_session_opts_init` initialized the entire struct.
    let so = unsafe { so.assume_init() };
    assert_eq!(so.struct_size, std::mem::size_of::<AegonSessionOpts>());
    assert_eq!(so.max_context_len, 0);
    assert_eq!(so.temperature, 0.0);
    assert_eq!(so.top_p, 0.95);
    assert_eq!(so.top_k, 64);

    // SAFETY: NULL and zero size must be safe no-ops.
    unsafe {
        aegon_options_init(std::ptr::null_mut(), 64);
        aegon_generate_params_init(std::ptr::null_mut(), 64);
        aegon_session_opts_init(std::ptr::null_mut(), 64);
    }

    let small_size = std::mem::offset_of!(AegonOptions, threads);
    let mut small_buf = vec![0xAAu8; std::mem::size_of::<AegonOptions>()];
    // SAFETY: `small_buf` has `small_size` writable bytes at its start.
    unsafe {
        aegon_options_init(small_buf.as_mut_ptr().cast::<AegonOptions>(), small_size);
    }
    let recorded_size = usize::from_ne_bytes(small_buf[..std::mem::size_of::<usize>()].try_into().unwrap());
    assert_eq!(recorded_size, small_size);
    assert!(small_buf[small_size..].iter().all(|&b| b == 0xAA));

    let path = std::env::temp_dir().join(format!(
        "aegon_small_struct_load_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let small_load_len = std::mem::offset_of!(AegonOptions, low_priority);
    let mut load_buf = vec![0u8; small_load_len];
    let full_opts = AegonOptions {
        struct_size: small_load_len,
        model_path: c_path.as_ptr(),
        route: AegonRoute::Cpu,
        threads: 1,
        ..AegonOptions::default()
    };
    // SAFETY: copying the prefix of `full_opts` into `load_buf` of exact size `small_load_len`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&full_opts as *const AegonOptions).cast::<u8>(),
            load_buf.as_mut_ptr(),
            small_load_len,
        );
    }
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `load_buf` has `struct_size == small_load_len` readable bytes.
    let st = unsafe { aegon_load(load_buf.as_ptr().cast::<AegonOptions>(), &mut engine) };
    assert_eq!(st, AegonStatus::Ok, "{}", last_err_string());
    assert!(!engine.is_null());

    let mut small_info_buf = vec![0xBBu8; std::mem::size_of::<AegonModelInfo>()];
    let small_info_len = std::mem::offset_of!(AegonModelInfo, memory_bytes);
    small_info_buf[..std::mem::size_of::<usize>()].copy_from_slice(&small_info_len.to_ne_bytes());
    // SAFETY: `small_info_buf` has `small_info_len` writable bytes starting with `struct_size`.
    let st_info = unsafe {
        aegon_get_model_info(engine, small_info_buf.as_mut_ptr().cast::<AegonModelInfo>())
    };
    assert_eq!(st_info, AegonStatus::Ok);
    assert!(small_info_buf[small_info_len..].iter().all(|&b| b == 0xBB));

    // SAFETY: `engine` was created by `aegon_load`.
    unsafe { aegon_unload(engine) };
    let _ = std::fs::remove_file(&path);
}

#[test]
fn abi_verify_model_and_get_model_info() {
    let valid_path = std::env::temp_dir().join(format!(
        "aegon_verify_valid_{}.aegon",
        std::process::id()
    ));
    let corrupt_path = std::env::temp_dir().join(format!(
        "aegon_verify_corrupt_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&valid_path);
    std::fs::write(&corrupt_path, b"NOT_A_VALID_AEGON_FILE_HEADER_1234567890").unwrap();

    assert_eq!(
        // SAFETY: testing NULL path handling.
        unsafe { aegon_verify_model(std::ptr::null()) },
        AegonStatus::ErrInvalidUse
    );
    assert!(!last_err_string().is_empty());

    let c_empty = CString::new("").unwrap();
    assert_eq!(
        // SAFETY: `c_empty` is a valid NUL-terminated string.
        unsafe { aegon_verify_model(c_empty.as_ptr()) },
        AegonStatus::ErrModelInvalid
    );

    let c_missing = CString::new("/tmp/aegon_definitely_missing_verify_model.aegon").unwrap();
    assert_eq!(
        // SAFETY: `c_missing` is a valid NUL-terminated string.
        unsafe { aegon_verify_model(c_missing.as_ptr()) },
        AegonStatus::ErrModelInvalid
    );
    assert!(!last_err_string().is_empty());

    let c_corrupt = CString::new(corrupt_path.to_str().unwrap()).unwrap();
    assert_eq!(
        // SAFETY: `c_corrupt` is a valid NUL-terminated string.
        unsafe { aegon_verify_model(c_corrupt.as_ptr()) },
        AegonStatus::ErrModelInvalid
    );
    assert!(!last_err_string().is_empty());

    let c_valid = CString::new(valid_path.to_str().unwrap()).unwrap();
    assert_eq!(
        // SAFETY: `c_valid` is a valid NUL-terminated string.
        unsafe { aegon_verify_model(c_valid.as_ptr()) },
        AegonStatus::Ok,
        "{}",
        last_err_string()
    );

    let mut opts = AegonOptions::default();
    // SAFETY: `opts` is valid writable storage.
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_valid.as_ptr();
    opts.route = AegonRoute::Cpu;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid.
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);

    let mut info = AegonModelInfo {
        struct_size: std::mem::size_of::<AegonModelInfo>(),
        id: std::ptr::null(),
        name: std::ptr::null(),
        family: std::ptr::null(),
        license: std::ptr::null(),
        memory_bytes: 0,
        route: AegonRoute::Auto,
        max_context_len: 0,
        vocab_size: 0,
        has_vision: 99,
        is_moe: 99,
        max_loops: 0,
        vtcm_bytes: 99,
    };
    assert_eq!(
        // SAFETY: NULL argument validation.
        unsafe { aegon_get_model_info(std::ptr::null(), &mut info) },
        AegonStatus::ErrInvalidUse
    );
    assert_eq!(
        // SAFETY: NULL out validation.
        unsafe { aegon_get_model_info(engine, std::ptr::null_mut()) },
        AegonStatus::ErrInvalidUse
    );
    // SAFETY: `engine` and `info` are valid.
    assert_eq!(unsafe { aegon_get_model_info(engine, &mut info) }, AegonStatus::Ok);
    assert_eq!(info.struct_size, std::mem::size_of::<AegonModelInfo>());
    // SAFETY: `info` strings stay valid until `aegon_unload`.
    let (id, name, family, license) = unsafe {
        (
            CStr::from_ptr(info.id).to_string_lossy().into_owned(),
            CStr::from_ptr(info.name).to_string_lossy().into_owned(),
            CStr::from_ptr(info.family).to_string_lossy().into_owned(),
            CStr::from_ptr(info.license).to_string_lossy().into_owned(),
        )
    };
    assert!(id.starts_with("aegon_verify_valid_"), "id={id}");
    assert_eq!(name, id);
    assert_eq!(family, "gqa_dense");
    assert_eq!(license, "");
    assert!(info.memory_bytes > 0);
    assert_eq!(info.route, AegonRoute::Cpu);
    assert_eq!(info.vocab_size, 32);
    assert_eq!(info.has_vision, 0);
    assert_eq!(info.max_loops, 1);
    assert_eq!(info.vtcm_bytes, 0);

    // SAFETY: `engine` was created by `aegon_load`.
    unsafe { aegon_unload(engine) };
    let _ = std::fs::remove_file(&valid_path);
    let _ = std::fs::remove_file(&corrupt_path);
}

static LOG_TEST_MU: Mutex<()> = Mutex::new(());

#[test]
fn abi_log_set_receives_diagnostics_and_clears_cleanly() {
    let _log_lock = LOG_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
    let logs = Arc::new(Mutex::new(Vec::<(i32, String)>::new()));
    struct LogResetGuard;
    impl Drop for LogResetGuard {
        fn drop(&mut self) {
            // SAFETY: clears process-wide log callback to NULL.
            unsafe { aegon_log_set(None, std::ptr::null_mut()) };
        }
    }
    let _guard = LogResetGuard;
    unsafe extern "C" fn capture_log(level: i32, line: *const c_char, user: *mut c_void) {
        // SAFETY: `user` points to `Mutex<Vec<(i32, String)>>` alive until `aegon_log_set(None, null)`.
        let dst = unsafe { &*(user as *const Mutex<Vec<(i32, String)>>) };
        // SAFETY: `line` is a valid NUL-terminated UTF-8 string for this call.
        let s = unsafe { CStr::from_ptr(line) }.to_string_lossy().into_owned();
        dst.lock().unwrap().push((level, s));
    }
    // SAFETY: `logs` outlives the installed callback because `_guard` clears it before return.
    unsafe { aegon_log_set(Some(capture_log), Arc::as_ptr(&logs) as *mut c_void) };
    aegon_log(AegonLogLevel::Info, "diag info message");
    aegon_log(AegonLogLevel::Warn, "diag warn message");
    {
        let got = logs.lock().unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], (0, "diag info message".to_string()));
        assert_eq!(got[1], (1, "diag warn message".to_string()));
    }

    // SAFETY: clears callback cleanly.
    unsafe { aegon_log_set(None, std::ptr::null_mut()) };
    aegon_log(AegonLogLevel::Info, "should not arrive");
    assert_eq!(logs.lock().unwrap().len(), 2);
}

#[derive(Clone, Copy)]
struct EnginePtr(*mut AegonEngine);
// SAFETY: test threads only invoke thread-safe coordinator/ABI operations concurrently on a live engine.
unsafe impl Send for EnginePtr {}
// SAFETY: test threads only invoke thread-safe coordinator/ABI operations concurrently on a live engine.
unsafe impl Sync for EnginePtr {}

#[derive(Clone, Copy)]
struct SessionPtr(*mut AegonSession);
// SAFETY: test threads only submit overlapping calls expecting `ENGINE_BUSY`.
unsafe impl Send for SessionPtr {}

struct EventRecorder {
    events: Mutex<Vec<AegonHardwareEvent>>,
    cv: std::sync::Condvar,
    sleep_ms: AtomicUsize,
}

impl EventRecorder {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            events: Mutex::new(Vec::new()),
            cv: std::sync::Condvar::new(),
            sleep_ms: AtomicUsize::new(0),
        })
    }

    fn snapshot(&self) -> Vec<AegonHardwareEvent> {
        self.events.lock().unwrap().clone()
    }

    fn count_type(&self, ev_type: AegonHardwareEventType) -> usize {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.r#type == ev_type as i32)
            .count()
    }

    fn wait_for_type(&self, ev_type: AegonHardwareEventType, timeout: Duration) -> bool {
        let mut guard = self.events.lock().unwrap();
        let deadline = Instant::now() + timeout;
        while !guard.iter().any(|e| e.r#type == ev_type as i32) {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self.cv.wait_timeout(guard, deadline - now).unwrap();
            guard = next;
        }
        true
    }
}

unsafe extern "C" fn record_hw_event(ev: *const AegonHardwareEvent, user: *mut c_void) {
    // SAFETY: `user` points to a live `EventRecorder` until cleared or `aegon_unload` returns.
    let rec = unsafe { &*(user as *const EventRecorder) };
    let sleep = rec.sleep_ms.load(Ordering::Relaxed);
    if sleep > 0 {
        std::thread::sleep(Duration::from_millis(sleep as u64));
    }
    // SAFETY: `ev` points to a valid `AegonHardwareEvent` for this call.
    let copy = unsafe { *ev };
    rec.events.lock().unwrap().push(copy);
    rec.cv.notify_all();
}

#[test]
fn abi_generate_self_contained_stop_timing_and_busy() {
    let path = std::env::temp_dir().join(format!(
        "aegon_gen_contract_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let mut opts = AegonOptions::default();
    // SAFETY: `opts` is valid writable storage.
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_path.as_ptr();
    opts.route = AegonRoute::Cpu;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid.
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);

    let prompt = "t1 t2 t3";
    struct Collect {
        tokens: Vec<i32>,
        stop_after: usize,
    }
    unsafe extern "C" fn collect_fn(
        tok: i32,
        _piece: *const c_char,
        _len: usize,
        ud: *mut c_void,
    ) -> i32 {
        // SAFETY: `ud` points to a live `Collect`.
        let c = unsafe { &mut *(ud as *mut Collect) };
        c.tokens.push(tok);
        if c.stop_after > 0 && c.tokens.len() >= c.stop_after {
            0
        } else {
            1
        }
    }

    let run = |job: i64, max_new: u32, stop_after: usize| -> (Vec<i32>, AegonResult) {
        let mut c = Collect { tokens: Vec::new(), stop_after };
        let mut gp = AegonGenerateParams::default();
        // SAFETY: `gp` is valid writable storage.
        unsafe { aegon_generate_params_init(&mut gp, std::mem::size_of::<AegonGenerateParams>()) };
        gp.prompt = prompt.as_ptr().cast();
        gp.prompt_len = prompt.len();
        gp.listener = Some(collect_fn);
        gp.listener_user = (&mut c as *mut Collect).cast();
        gp.job = job;
        gp.max_new_tokens = max_new;
        let mut res = default_result();
        // SAFETY: `engine`, `gp`, and `res` are valid.
        let st = unsafe { aegon_generate(engine, &gp, &mut res) };
        assert_eq!(st, AegonStatus::Ok, "{}", last_err_string());
        (c.tokens, res)
    };

    let (t1, r1) = run(42, 6, 0);
    let (t2, r2) = run(0, 6, 0);
    assert_eq!(t1.len(), 6);
    assert_eq!(t1, t2);
    assert_eq!(r1.job, 42);
    assert!(r2.job > 0 && r2.job < (1i64 << 53));
    assert_eq!(r1.stopped, 0);
    assert_eq!(r1.route, AegonRoute::Cpu);
    assert!(r1.first_output_ms >= 0.0 && r1.first_output_ms <= r1.total_ms);

    let (t_stop, r_stop) = run(99, 6, 2);
    assert_eq!(t_stop, t1[..2]);
    assert_eq!(r_stop.stopped, 1);
    assert_eq!(r_stop.job, 99);
    assert!(r_stop.first_output_ms <= r_stop.total_ms);

    let (t_one, r_one) = run(77, 1, 0);
    assert_eq!(t_one.len(), 1);
    assert_eq!(r_one.job, 77);
    assert!(
        (r_one.first_output_ms - r_one.total_ms).abs() < 1e-9,
        "single-token first_output_ms ({}) must equal total_ms ({})",
        r_one.first_output_ms,
        r_one.total_ms
    );

    let s_opts = default_session_opts(128);
    let mut sess: *mut AegonSession = std::ptr::null_mut();
    // SAFETY: `engine`, `s_opts`, and `sess` are valid.
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut sess) }, AegonStatus::Ok);

    struct OverlapState {
        eng: EnginePtr,
        sess: SessionPtr,
        checked: AtomicBool,
        eng_status: AtomicI32,
        sess_status: AtomicI32,
    }
    unsafe extern "C" fn overlap_listener(
        _tok: i32,
        _piece: *const c_char,
        _len: usize,
        ud: *mut c_void,
    ) -> i32 {
        // SAFETY: `ud` points to a live `OverlapState`.
        let st = unsafe { &*(ud as *const OverlapState) };
        if !st.checked.swap(true, Ordering::SeqCst) {
            let eng = st.eng;
            let sess = st.sess;
            let (e_st, s_st) = std::thread::scope(|sc| {
                let h1 = sc.spawn(move || {
                    let e = eng;
                    let mut gp = AegonGenerateParams::default();
                    // SAFETY: `gp` is valid writable storage.
                    unsafe {
                        aegon_generate_params_init(
                            &mut gp,
                            std::mem::size_of::<AegonGenerateParams>(),
                        );
                    }
                    gp.max_new_tokens = 1;
                    let mut r = default_result();
                    // SAFETY: `e` is live while joined inside this listener.
                    unsafe { aegon_generate(e.0, &gp, &mut r) }
                });
                let h2 = sc.spawn(move || {
                    let s = sess;
                    let mut gp = AegonGenerateParams::default();
                    // SAFETY: `gp` is valid writable storage.
                    unsafe {
                        aegon_generate_params_init(
                            &mut gp,
                            std::mem::size_of::<AegonGenerateParams>(),
                        );
                    }
                    gp.max_new_tokens = 1;
                    let mut r = default_result();
                    // SAFETY: `s` is live while joined inside this listener.
                    unsafe { aegon_session_generate(s.0, &gp, &mut r) }
                });
                (h1.join().unwrap(), h2.join().unwrap())
            });
            st.eng_status.store(e_st as i32, Ordering::SeqCst);
            st.sess_status.store(s_st as i32, Ordering::SeqCst);
        }
        0
    }
    let ov = OverlapState {
        eng: EnginePtr(engine),
        sess: SessionPtr(sess),
        checked: AtomicBool::new(false),
        eng_status: AtomicI32::new(-1),
        sess_status: AtomicI32::new(-1),
    };
    let mut gp = AegonGenerateParams::default();
    // SAFETY: `gp` is valid writable storage.
    unsafe { aegon_generate_params_init(&mut gp, std::mem::size_of::<AegonGenerateParams>()) };
    gp.prompt = prompt.as_ptr().cast();
    gp.prompt_len = prompt.len();
    gp.listener = Some(overlap_listener);
    gp.listener_user = (&ov as *const OverlapState).cast_mut().cast();
    gp.max_new_tokens = 4;
    let mut res = default_result();
    // SAFETY: `engine`, `gp`, and `res` are valid.
    assert_eq!(unsafe { aegon_generate(engine, &gp, &mut res) }, AegonStatus::Ok);
    assert_eq!(ov.eng_status.load(Ordering::SeqCst), AegonStatus::ErrEngineBusy as i32);
    assert_eq!(ov.sess_status.load(Ordering::SeqCst), AegonStatus::ErrEngineBusy as i32);

    // SAFETY: `sess` and `engine` are valid handles.
    unsafe {
        aegon_session_destroy(sess);
        aegon_unload(engine);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn abi_yield_idle_duplicate_mid_job_and_listener_rules() {
    let rec = EventRecorder::new();
    let path = std::env::temp_dir().join(format!(
        "aegon_yield_rules_npu_{}.aegon",
        std::process::id()
    ));
    build_mock_hexagon_dory2_pack(&path, 42);
    let weights = WeightSource::open(&path).unwrap();
    let backend = Arc::new(MockDory2DspBackend::new());
    backend.set_token_sequence(&[10, 11, 12, 13, 2]);
    let hex_model = Arc::new(
        Dory2HexagonModel::load_with_backend(
            weights,
            256,
            aegon_core::handoff::KvFormat::Q8G32,
            Arc::clone(&backend) as Arc<dyn aegon_hexagon::dory2_dsp::Dory2DspBackend>,
        )
        .unwrap(),
    );
    let engine = make_test_engine(
        ModelInner::Dory2Hexagon(hex_model),
        path.clone(),
        AegonRoute::Npu,
        Some(256),
        false,
    );
    // SAFETY: `rec` outlives the listener registration until cleared before return.
    unsafe {
        aegon_hardware_listener_set(engine, Some(record_hw_event), Arc::as_ptr(&rec) as *mut c_void);
    }

    // SAFETY: `engine` is live.
    assert_eq!(unsafe { aegon_yield(engine, 500) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_is_hardware_yielded(engine) }, 1);
    assert_eq!(unsafe { aegon_yield(engine, 500) }, AegonStatus::Ok);
    assert!(rec.wait_for_type(AegonHardwareEventType::Yielded, Duration::from_secs(2)));
    // SAFETY: wait for any queued duplicate events by setting a listener ack barrier.
    unsafe {
        aegon_hardware_listener_set(engine, Some(record_hw_event), Arc::as_ptr(&rec) as *mut c_void);
    }
    assert_eq!(rec.count_type(AegonHardwareEventType::Yielded), 1);

    // SAFETY: `engine` is live.
    assert_eq!(unsafe { aegon_resume(engine) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_is_hardware_yielded(engine) }, 0);
    assert!(rec.wait_for_type(AegonHardwareEventType::Resumed, Duration::from_secs(2)));
    // SAFETY: sync barrier.
    unsafe {
        aegon_hardware_listener_set(engine, Some(record_hw_event), Arc::as_ptr(&rec) as *mut c_void);
    }
    assert_eq!(rec.count_type(AegonHardwareEventType::Resumed), 1);

    struct ListenerYieldCtx {
        eng: EnginePtr,
        step: AtomicUsize,
        nonzero_status: AtomicI32,
        zero_status: AtomicI32,
        saw_yielded_after_tok1: AtomicBool,
        rec: Arc<EventRecorder>,
        tokens: Mutex<Vec<i32>>,
    }
    unsafe extern "C" fn yield_from_listener(
        tok: i32,
        _piece: *const c_char,
        _len: usize,
        ud: *mut c_void,
    ) -> i32 {
        // SAFETY: `ud` points to a live `ListenerYieldCtx`.
        let ctx = unsafe { &*(ud as *const ListenerYieldCtx) };
        let idx = ctx.step.fetch_add(1, Ordering::SeqCst);
        ctx.tokens.lock().unwrap().push(tok);
        if idx == 0 {
            // SAFETY: inside job listener, non-zero timeout must fail fast with INVALID_USE.
            let st_nz = unsafe { aegon_yield(ctx.eng.0, 100) };
            ctx.nonzero_status.store(st_nz as i32, Ordering::SeqCst);
            // SAFETY: inside NPU job listener, timeout 0 requests yield and returns TIMEOUT.
            let st_z = unsafe { aegon_yield(ctx.eng.0, 0) };
            ctx.zero_status.store(st_z as i32, Ordering::SeqCst);
        } else if idx == 1 {
            ctx.saw_yielded_after_tok1
                .store(ctx.rec.count_type(AegonHardwareEventType::Yielded) >= 2, Ordering::SeqCst);
        }
        1
    }
    let ctx = Arc::new(ListenerYieldCtx {
        eng: EnginePtr(engine),
        step: AtomicUsize::new(0),
        nonzero_status: AtomicI32::new(-1),
        zero_status: AtomicI32::new(-1),
        saw_yielded_after_tok1: AtomicBool::new(false),
        rec: Arc::clone(&rec),
        tokens: Mutex::new(Vec::new()),
    });

    let eng_send = EnginePtr(engine);
    let ctx_bg = Arc::clone(&ctx);
    let handle = std::thread::spawn(move || {
        let eng_send = eng_send;
        let prompt = "hi";
        let mut gp = AegonGenerateParams::default();
        // SAFETY: `gp` is valid writable storage.
        unsafe { aegon_generate_params_init(&mut gp, std::mem::size_of::<AegonGenerateParams>()) };
        gp.prompt = prompt.as_ptr().cast();
        gp.prompt_len = prompt.len();
        gp.max_new_tokens = 8;
        gp.listener = Some(yield_from_listener);
        gp.listener_user = Arc::as_ptr(&ctx_bg) as *mut c_void;
        let mut res = default_result();
        // SAFETY: `eng_send` remains live until `handle` is joined.
        unsafe { aegon_generate(eng_send.0, &gp, &mut res) }
    });

    let deadline = Instant::now() + Duration::from_secs(3);
    while rec.count_type(AegonHardwareEventType::Yielded) < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(rec.count_type(AegonHardwareEventType::Yielded), 2);
    assert_eq!(ctx.step.load(Ordering::SeqCst), 1);
    assert_eq!(
        ctx.nonzero_status.load(Ordering::SeqCst),
        AegonStatus::ErrInvalidUse as i32
    );
    assert_eq!(
        ctx.zero_status.load(Ordering::SeqCst),
        AegonStatus::ErrTimeout as i32
    );
    // SAFETY: `engine` is live and paused after token 0.
    assert_eq!(unsafe { aegon_is_hardware_yielded(engine) }, 1);
    // SAFETY: resume unblocks the paused job.
    assert_eq!(unsafe { aegon_resume(engine) }, AegonStatus::Ok);

    assert_eq!(handle.join().unwrap(), AegonStatus::Ok);
    assert_eq!(*ctx.tokens.lock().unwrap(), vec![10, 11, 12, 13]);
    assert!(ctx.saw_yielded_after_tok1.load(Ordering::SeqCst));

    // SAFETY: `engine` is live and idle.
    unsafe {
        aegon_hardware_listener_set(engine, None, std::ptr::null_mut());
        aegon_unload(engine);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn abi_multi_pause_greedy_parity() {
    let path = std::env::temp_dir().join(format!(
        "aegon_multi_pause_parity_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let mut opts = AegonOptions::default();
    // SAFETY: `opts` is valid writable storage.
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_path.as_ptr();
    opts.route = AegonRoute::Cpu;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid.
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);

    let rec = EventRecorder::new();
    // SAFETY: `rec` outlives the registered listener.
    unsafe {
        aegon_hardware_listener_set(engine, Some(record_hw_event), Arc::as_ptr(&rec) as *mut c_void);
    }

    let prompt = "t1 t2 t3 t4";
    struct PlainCap {
        tokens: Vec<i32>,
        text: Vec<u8>,
    }
    unsafe extern "C" fn plain_cb(
        tok: i32,
        piece: *const c_char,
        len: usize,
        ud: *mut c_void,
    ) -> i32 {
        // SAFETY: `ud` points to a live `PlainCap`.
        let c = unsafe { &mut *(ud as *mut PlainCap) };
        c.tokens.push(tok);
        if !piece.is_null() && len > 0 {
            // SAFETY: `piece` points to `len` readable bytes.
            let bytes = unsafe { std::slice::from_raw_parts(piece.cast::<u8>(), len) };
            c.text.extend_from_slice(bytes);
        }
        1
    }
    let mut ref_cap = PlainCap { tokens: Vec::new(), text: Vec::new() };
    let mut gp = AegonGenerateParams::default();
    // SAFETY: `gp` is valid writable storage.
    unsafe { aegon_generate_params_init(&mut gp, std::mem::size_of::<AegonGenerateParams>()) };
    gp.prompt = prompt.as_ptr().cast();
    gp.prompt_len = prompt.len();
    gp.max_new_tokens = 12;
    gp.listener = Some(plain_cb);
    gp.listener_user = (&mut ref_cap as *mut PlainCap).cast();
    let mut res_ref = default_result();
    // SAFETY: `engine`, `gp`, and `res_ref` are valid.
    assert_eq!(unsafe { aegon_generate(engine, &gp, &mut res_ref) }, AegonStatus::Ok);
    assert_eq!(ref_cap.tokens.len(), 12);

    struct PauseCap {
        tokens: Vec<i32>,
        text: Vec<u8>,
        pauses_triggered: AtomicUsize,
    }
    let pause_cap = Arc::new(Mutex::new(PauseCap {
        tokens: Vec::new(),
        text: Vec::new(),
        pauses_triggered: AtomicUsize::new(0),
    }));

    struct SafePauseCtx {
        eng: EnginePtr,
        cap: Arc<Mutex<PauseCap>>,
        paused_events: AtomicUsize,
    }
    let sctx = Arc::new(SafePauseCtx {
        eng: EnginePtr(engine),
        cap: Arc::clone(&pause_cap),
        paused_events: AtomicUsize::new(0),
    });
    unsafe extern "C" fn pause_cb_arc(
        tok: i32,
        piece: *const c_char,
        len: usize,
        ud: *mut c_void,
    ) -> i32 {
        // SAFETY: `ud` points to a live `SafePauseCtx`.
        let ctx = unsafe { &*(ud as *const SafePauseCtx) };
        let mut c = ctx.cap.lock().unwrap();
        c.tokens.push(tok);
        if !piece.is_null() && len > 0 {
            // SAFETY: `piece` points to `len` readable bytes.
            let bytes = unsafe { std::slice::from_raw_parts(piece.cast::<u8>(), len) };
            c.text.extend_from_slice(bytes);
        }
        let n = c.tokens.len();
        if n == 2 || n == 6 || n == 9 {
            c.pauses_triggered.fetch_add(1, Ordering::SeqCst);
            drop(c);
            // SAFETY: `timeout_ms = 0` is allowed inside the job listener.
            assert_eq!(unsafe { aegon_yield(ctx.eng.0, 0) }, AegonStatus::Ok);
            ctx.paused_events.fetch_add(1, Ordering::SeqCst);
        }
        1
    }

    let eng_send = EnginePtr(engine);
    let sctx_bg = Arc::clone(&sctx);
    let handle = std::thread::spawn(move || {
        let eng_send = eng_send;
        let mut gp = AegonGenerateParams::default();
        // SAFETY: `gp` is valid writable storage.
        unsafe { aegon_generate_params_init(&mut gp, std::mem::size_of::<AegonGenerateParams>()) };
        gp.prompt = prompt.as_ptr().cast();
        gp.prompt_len = prompt.len();
        gp.max_new_tokens = 12;
        gp.listener = Some(pause_cb_arc);
        gp.listener_user = Arc::as_ptr(&sctx_bg) as *mut c_void;
        let mut res = default_result();
        // SAFETY: `eng_send` remains live until joined.
        unsafe { aegon_generate(eng_send.0, &gp, &mut res) }
    });

    for expected_pauses in 1..=3usize {
        let deadline = Instant::now() + Duration::from_secs(3);
        while sctx.paused_events.load(Ordering::SeqCst) < expected_pauses && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(sctx.paused_events.load(Ordering::SeqCst), expected_pauses);
        std::thread::sleep(Duration::from_millis(15));
        // SAFETY: `engine` is live.
        assert_eq!(unsafe { aegon_is_hardware_yielded(engine) }, 1);
        // SAFETY: resumes the paused generation.
        assert_eq!(unsafe { aegon_resume(engine) }, AegonStatus::Ok);
    }

    assert_eq!(handle.join().unwrap(), AegonStatus::Ok);
    let final_cap = pause_cap.lock().unwrap();
    assert_eq!(final_cap.pauses_triggered.load(Ordering::SeqCst), 3);
    assert_eq!(final_cap.tokens, ref_cap.tokens);
    assert_eq!(
        String::from_utf8_lossy(&final_cap.text),
        String::from_utf8_lossy(&ref_cap.text)
    );
    drop(final_cap);

    // SAFETY: clears listener and frees engine after draining events.
    unsafe { aegon_unload(engine) };
    assert_eq!(rec.count_type(AegonHardwareEventType::Yielded), 3);
    assert_eq!(rec.count_type(AegonHardwareEventType::Resumed), 3);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn abi_cancel_while_yielded_preserves_yield_state() {
    let path = std::env::temp_dir().join(format!(
        "aegon_cancel_yielded_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let mut opts = AegonOptions::default();
    // SAFETY: `opts` is valid writable storage.
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_path.as_ptr();
    opts.route = AegonRoute::Cpu;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid.
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);

    for cancel_target in [777i64, 0i64] {
        // SAFETY: `engine` is live.
        assert_eq!(unsafe { aegon_yield(engine, 500) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_is_hardware_yielded(engine) }, 1);
        let eng_send = EnginePtr(engine);
        let handle = std::thread::spawn(move || {
            let eng_send = eng_send;
            let prompt = "t1 t2";
            let mut gp = AegonGenerateParams::default();
            // SAFETY: `gp` is valid writable storage.
            unsafe {
                aegon_generate_params_init(&mut gp, std::mem::size_of::<AegonGenerateParams>());
            }
            gp.prompt = prompt.as_ptr().cast();
            gp.prompt_len = prompt.len();
            gp.job = 777;
            gp.max_new_tokens = 4;
            let mut res = default_result();
            // SAFETY: `eng_send` remains live until joined.
            unsafe { aegon_generate(eng_send.0, &gp, &mut res) }
        });
        std::thread::sleep(Duration::from_millis(20));
        // SAFETY: `engine` is live.
        unsafe { aegon_cancel(engine, cancel_target) };
        assert_eq!(handle.join().unwrap(), AegonStatus::ErrCancelled);
        // SAFETY: `cancel` must not clear the active yield state.
        assert_eq!(unsafe { aegon_is_hardware_yielded(engine) }, 1);
        assert_eq!(unsafe { aegon_resume(engine) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_is_hardware_yielded(engine) }, 0);
    }

    // SAFETY: `engine` is live and idle.
    unsafe { aegon_unload(engine) };
    let _ = std::fs::remove_file(&path);
}

#[test]
fn abi_unload_while_yielded_or_waiting_drains_events() {
    let rec = EventRecorder::new();
    let path = std::env::temp_dir().join(format!(
        "aegon_unload_drain_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let mut opts = AegonOptions::default();
    // SAFETY: `opts` is valid writable storage.
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_path.as_ptr();
    opts.route = AegonRoute::Cpu;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid.
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);
    // SAFETY: `rec` outlives `aegon_unload`.
    unsafe {
        aegon_hardware_listener_set(engine, Some(record_hw_event), Arc::as_ptr(&rec) as *mut c_void);
        assert_eq!(aegon_yield(engine, 500), AegonStatus::Ok);
        aegon_unload(engine);
    }
    let after_unload = rec.snapshot().len();
    assert!(after_unload >= 1);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(rec.snapshot().len(), after_unload);

    let coord = Arc::new(EngineCoordinator::new(AegonRoute::Npu));
    let coord_rec = EventRecorder::new();
    coord.set_hardware_listener(Some(record_hw_event), Arc::as_ptr(&coord_rec) as *mut c_void);
    let guard = coord.begin_job(1).unwrap();
    let coord_yielder = Arc::clone(&coord);
    let yield_thread = std::thread::spawn(move || coord_yielder.yield_hardware(5_000));
    std::thread::sleep(Duration::from_millis(20));

    let coord_closer = Arc::clone(&coord);
    let close_thread = std::thread::spawn(move || coord_closer.close_and_drain());
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(yield_thread.join().unwrap(), AegonStatus::ErrCancelled);
    drop(guard);
    close_thread.join().unwrap();
    let drained_count = coord_rec.snapshot().len();
    coord.emit_waiting(99);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(coord_rec.snapshot().len(), drained_count);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn abi_slow_hardware_listener_never_delays_jobs_and_delivers_in_order() {
    let rec = EventRecorder::new();
    rec.sleep_ms.store(500, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_slow_listener_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let mut opts = AegonOptions::default();
    // SAFETY: `opts` is valid writable storage.
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_path.as_ptr();
    opts.route = AegonRoute::Cpu;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid.
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);
    // SAFETY: `rec` outlives the registered listener.
    unsafe {
        aegon_hardware_listener_set(engine, Some(record_hw_event), Arc::as_ptr(&rec) as *mut c_void);
    }

    let t0 = Instant::now();
    // SAFETY: `engine` is live.
    assert_eq!(unsafe { aegon_yield(engine, 500) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_resume(engine) }, AegonStatus::Ok);
    let mut gp = AegonGenerateParams::default();
    // SAFETY: `gp` is valid writable storage.
    unsafe { aegon_generate_params_init(&mut gp, std::mem::size_of::<AegonGenerateParams>()) };
    let prompt = "t1 t2";
    gp.prompt = prompt.as_ptr().cast();
    gp.prompt_len = prompt.len();
    gp.max_new_tokens = 2;
    let mut res = default_result();
    // SAFETY: `engine`, `gp`, and `res` are valid.
    assert_eq!(unsafe { aegon_generate(engine, &gp, &mut res) }, AegonStatus::Ok);
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(elapsed_ms < 450, "slow listener delayed generation: {elapsed_ms} ms");

    assert!(rec.wait_for_type(AegonHardwareEventType::Resumed, Duration::from_secs(4)));
    rec.sleep_ms.store(0, Ordering::Relaxed);
    // SAFETY: `engine` is live.
    unsafe {
        assert_eq!(aegon_yield(engine, 500), AegonStatus::Ok);
        assert_eq!(aegon_resume(engine), AegonStatus::Ok);
        assert_eq!(aegon_generate(engine, &gp, &mut res), AegonStatus::Ok);
    }
    // SAFETY: `aegon_unload` drains the dispatcher thread so all events are delivered.
    unsafe { aegon_unload(engine) };
    let types: Vec<i32> = rec.snapshot().into_iter().map(|e| e.r#type).collect();
    assert_eq!(
        types,
        vec![
            AegonHardwareEventType::Yielded as i32,
            AegonHardwareEventType::Resumed as i32,
            AegonHardwareEventType::Yielded as i32,
            AegonHardwareEventType::Resumed as i32,
        ]
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn abi_coordinator_npu_dropped_emits_event_and_fails_fast() {
    let rec = EventRecorder::new();
    let coord = Arc::new(EngineCoordinator::new(AegonRoute::Npu));
    coord.set_hardware_listener(Some(record_hw_event), Arc::as_ptr(&rec) as *mut c_void);

    coord.mark_npu_dropped(17);
    coord.mark_npu_dropped(18);
    assert!(coord.is_npu_dropped());
    assert!(rec.wait_for_type(AegonHardwareEventType::NpuDropped, Duration::from_secs(2)));
    coord.close_and_drain();

    let events = rec.snapshot();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].r#type, AegonHardwareEventType::NpuDropped as i32);
    assert_eq!(events[0].route, AegonRoute::Npu as i32);
    assert_eq!(events[0].reason, AegonHardwareReason::NpuFailed as i32);
    assert_eq!(events[0].job, 17);

    let coord2 = Arc::new(EngineCoordinator::new(AegonRoute::Npu));
    coord2.mark_npu_dropped(21);
    assert_eq!(coord2.begin_job(22).err(), Some(AegonStatus::ErrHardwareFailed));
    assert!(last_err_string().contains("reload"));
    coord2.close_and_drain();
}

struct MockDory2DspBackend {
    next_va: std::sync::atomic::AtomicU64,
    max_alloc_bytes: std::sync::atomic::AtomicUsize,
    alloc_calls: std::sync::atomic::AtomicUsize,
    invoke_calls: std::sync::atomic::AtomicUsize,
    compute_head_invokes: std::sync::atomic::AtomicUsize,
    yield_calls: std::sync::atomic::AtomicUsize,
    forced_top2_id: std::sync::atomic::AtomicU32,
    write_norm_pattern: std::sync::atomic::AtomicBool,
    token_sequence: std::sync::Mutex<VecDeque<u32>>,
    fail_next_ensure_active: std::sync::Mutex<Option<String>>,
}

impl MockDory2DspBackend {
    fn new() -> Self {
        Self {
            next_va: std::sync::atomic::AtomicU64::new(0x1000_0000),
            max_alloc_bytes: std::sync::atomic::AtomicUsize::new(usize::MAX),
            alloc_calls: std::sync::atomic::AtomicUsize::new(0),
            invoke_calls: std::sync::atomic::AtomicUsize::new(0),
            compute_head_invokes: std::sync::atomic::AtomicUsize::new(0),
            yield_calls: std::sync::atomic::AtomicUsize::new(0),
            forced_top2_id: std::sync::atomic::AtomicU32::new(77),
            write_norm_pattern: std::sync::atomic::AtomicBool::new(false),
            token_sequence: std::sync::Mutex::new(VecDeque::new()),
            fail_next_ensure_active: std::sync::Mutex::new(None),
        }
    }

    fn set_token_sequence(&self, tokens: &[u32]) {
        let mut q = self.token_sequence.lock().unwrap();
        q.clear();
        q.extend(tokens.iter().copied());
    }

    fn set_fail_next_ensure_active(&self, err: Option<String>) {
        *self.fail_next_ensure_active.lock().unwrap() = err;
    }
}

impl aegon_hexagon::dory2_dsp::Dory2DspBackend for MockDory2DspBackend {
    fn alloc_mapped(&self, size: usize) -> Result<(*mut u8, u64), String> {
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        let cap = self.max_alloc_bytes.load(Ordering::Relaxed);
        if size > cap {
            return Err(format!("mock rpcmem OOM: requested {size} > cap {cap}"));
        }
        let layout = std::alloc::Layout::from_size_align(size.max(64), 64).unwrap();
        // SAFETY: `layout` has non-zero size and power-of-two alignment.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err("host alloc_zeroed returned null".into());
        }
        let aligned = (size as u64).div_ceil(4096).max(1) * 4096;
        let va = self.next_va.fetch_add(aligned, Ordering::Relaxed);
        Ok((ptr, va))
    }

    fn free_mapped(&self, ptr: *mut u8, _dsp_va: u64, size: usize) {
        if !ptr.is_null() {
            let layout = std::alloc::Layout::from_size_align(size.max(64), 64).unwrap();
            // SAFETY: `ptr` was allocated by `alloc_mapped` with the matching `layout`.
            unsafe { std::alloc::dealloc(ptr, layout) };
        }
    }

    fn sync_to_device(&self, _ptr: *mut u8, _size: usize) -> Result<(), String> {
        Ok(())
    }

    fn sync_from_device(&self, _ptr: *mut u8, _size: usize) -> Result<(), String> {
        Ok(())
    }

    fn invoke_dory2_step(&self, args: &mut [aegon_hexagon::fastrpc::RemoteArg]) -> Result<(), String> {
        use aegon_hexagon::DspTop2;
        use aegon_hexagon::dory2_dsp::{DORY2_STEP_FLAG_COMPUTE_HEAD, Dory2StepDesc};

        self.invoke_calls.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `Dory2HexagonSession::run_dsp_chunk` passes `Dory2StepDesc` in arg 0,
        // `norm_slice` in arg 2, and `DspTop2` in arg 3.
        let (desc, norm_len, norm_ptr) = unsafe {
            (
                &*(args[0].buf.pv as *const Dory2StepDesc),
                args[2].buf.n_len / std::mem::size_of::<f32>(),
                args[2].buf.pv as *mut f32,
            )
        };
        // SAFETY: `norm_ptr` points to `norm_len` writable `f32` elements.
        let norm = unsafe { std::slice::from_raw_parts_mut(norm_ptr, norm_len) };
        if self.write_norm_pattern.load(Ordering::Relaxed) {
            norm.fill(1.0);
        } else {
            norm.fill(0.0);
        }
        if (desc.flags & DORY2_STEP_FLAG_COMPUTE_HEAD) != 0 {
            self.compute_head_invokes.fetch_add(1, Ordering::Relaxed);
            // SAFETY: `args[3].buf.pv` points to a writable `DspTop2`.
            let top2 = unsafe { &mut *(args[3].buf.pv as *mut DspTop2) };
            let next_id = self
                .token_sequence
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| self.forced_top2_id.load(Ordering::Relaxed));
            top2.best_id = next_id;
            top2.best_bits = 12.5f32.to_bits();
            top2.second_id = 1;
            top2.second_bits = 1.0f32.to_bits();
            top2.flags = 0;
        }
        Ok(())
    }

    fn ensure_active(&self) -> Result<(), String> {
        if let Some(err) = self.fail_next_ensure_active.lock().unwrap().take() {
            return Err(err);
        }
        Ok(())
    }

    fn yield_resources(&self) {
        self.yield_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn vtcm_bytes(&self) -> u64 {
        8 * 1024 * 1024
    }
}

pub(super) fn build_mock_hexagon_dory2_pack(path: &Path, hot_token: usize) {
    use aegon_core::dory2::{Dory2Config, Dory2LayerKind, Dory2Region};
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{
        q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
    };

    let cfg = Dory2Config {
        vocab_size: 128,
        hidden_size: 256,
        intermediate_size: 256,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        gdp_value_heads: 8,
        gdp_value_dim: 32,
        gdp_key_heads: 2,
        gdp_key_dim: 64,
        gdp_writes: 2,
        conv_kernel: 4,
        n_input_layers: 1,
        n_recurrent_layers: 2,
        n_output_layers: 1,
        adapter_rank: 256,
        rms_norm_eps: 1e-5,
        max_position_embeddings: 1024,
        layer_kinds: vec![
            Dory2LayerKind::Mlp,
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Mlp,
        ],
        max_loops: 4,
        default_loops: 2,
        eos_token_ids: vec![2],
    };
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let vd = cfg.gdp_value_total();
    let conv_ch = cfg.conv_channels();
    let rank = cfg.adapter_rank;
    let cond_rows = cfg.cond_rows();

    let mut tok = Vec::new();
    tok.extend_from_slice(b"AEGTOK1\0");
    tok.extend_from_slice(&(cfg.vocab_size as u32).to_le_bytes());
    tok.extend_from_slice(&0u32.to_le_bytes());
    tok.extend_from_slice(&0u32.to_le_bytes());
    tok.extend_from_slice(&1u32.to_le_bytes());
    tok.extend_from_slice(&2u32.to_le_bytes());
    for i in 0..256u32 {
        tok.extend_from_slice(&i.min((cfg.vocab_size - 1) as u32).to_le_bytes());
    }
    for i in 0..cfg.vocab_size {
        let s = format!("t{i}");
        tok.extend_from_slice(&(s.len() as u16).to_le_bytes());
        tok.extend_from_slice(s.as_bytes());
    }
    tok.push(0u8);

    let mut wr = AegonWriter::create(path, ArchId::Dory2, &cfg.to_json_bytes(), &tok).unwrap();
    let f32_bytes = |n: usize, val: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        let b = val.to_le_bytes();
        for _ in 0..n {
            out.extend_from_slice(&b);
        }
        out
    };
    let add_q4 = |wr: &mut AegonWriter, name: &str, rows: usize, cols: usize| {
        let zeros = vec![0.0f32; rows * cols];
        let bytes = quantize_matrix_q4_g32(&zeros, rows, cols);
        wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
            .unwrap();
    };

    let stride = q4_row_stride_bytes(hs);
    let mut emb = vec![0u8; cfg.vocab_size * stride];
    let row0 = vec![0.0f32; hs];
    for r in 0..cfg.vocab_size {
        quantize_row_packed_q4_g32(&row0, &mut emb[r * stride..(r + 1) * stride]);
    }
    wr.add_tensor(
        "token_embd.weight",
        DType::Q4G32,
        &[cfg.vocab_size as u64, hs as u64],
        &emb,
    )
    .unwrap();

    let mut lm = vec![0.0f32; cfg.vocab_size * hs];
    for v in &mut lm[hot_token * hs..(hot_token + 1) * hs] {
        *v = 1.0;
    }
    let lm_bytes = quantize_matrix_q4_g32(&lm, cfg.vocab_size, hs);
    wr.add_tensor(
        "output.weight",
        DType::Q4G32,
        &[cfg.vocab_size as u64, hs as u64],
        &lm_bytes,
    )
    .unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &f32_bytes(hs, 1.0))
        .unwrap();
    wr.add_tensor("loop.entry_norm.weight", DType::F32, &[hs as u64], &f32_bytes(hs, 1.0))
        .unwrap();
    wr.add_tensor("loop.base_alpha", DType::F32, &[hs as u64], &f32_bytes(hs, 0.5))
        .unwrap();
    for name in [
        "loop.entry_gamma",
        "loop.entry_beta",
        "loop.input_mix",
        "loop.exit_gate",
    ] {
        wr.add_tensor(
            name,
            DType::F32,
            &[cond_rows as u64, hs as u64],
            &f32_bytes(cond_rows * hs, 0.0),
        )
        .unwrap();
    }
    add_q4(&mut wr, "loop.state_proj.weight", hs, hs);
    wr.add_tensor("loop.state_proj.bias", DType::F32, &[hs as u64], &f32_bytes(hs, 0.0))
        .unwrap();

    for l in 0..cfg.num_layers() {
        let p = format!("blk.{l}");
        wr.add_tensor(&format!("{p}.norm.weight"), DType::F32, &[hs as u64], &f32_bytes(hs, 1.0))
            .unwrap();
        match cfg.region(l) {
            Dory2Region::Input => {}
            Dory2Region::Recurrent | Dory2Region::Output => {
                let rows = if cfg.region(l) == Dory2Region::Recurrent {
                    cond_rows
                } else {
                    cfg.max_loops
                };
                add_q4(&mut wr, &format!("{p}.loop_down.weight"), rank, hs);
                add_q4(&mut wr, &format!("{p}.loop_up.weight"), hs, rank);
                for name in ["loop_gamma", "loop_beta", "loop_gate"] {
                    wr.add_tensor(
                        &format!("{p}.{name}"),
                        DType::F32,
                        &[rows as u64, hs as u64],
                        &f32_bytes(rows * hs, 0.0),
                    )
                    .unwrap();
                }
                wr.add_tensor(
                    &format!("{p}.loop_adapter_gate"),
                    DType::F32,
                    &[rows as u64, rank as u64],
                    &f32_bytes(rows * rank, 0.0),
                )
                .unwrap();
            }
        }
        match cfg.layer_kinds[l] {
            Dory2LayerKind::Mlp => {
                add_q4(&mut wr, &format!("{p}.ffn_up.weight"), inter, hs);
                add_q4(&mut wr, &format!("{p}.ffn_down.weight"), hs, inter);
            }
            Dory2LayerKind::Attention => {
                add_q4(&mut wr, &format!("{p}.attn_q.weight"), q_dim, hs);
                add_q4(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs);
                add_q4(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs);
                add_q4(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim);
            }
            Dory2LayerKind::Gdp => {
                add_q4(&mut wr, &format!("{p}.gdp_in.weight"), cfg.gdp_in_rows(), hs);
                add_q4(&mut wr, &format!("{p}.gdp_out.weight"), hs, vd);
                wr.add_tensor(
                    &format!("{p}.gdp_conv.weight"),
                    DType::F32,
                    &[conv_ch as u64, cfg.conv_kernel as u64],
                    &f32_bytes(conv_ch * cfg.conv_kernel, 0.0),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.gdp_a_log"),
                    DType::F32,
                    &[cfg.gdp_value_heads as u64],
                    &f32_bytes(cfg.gdp_value_heads, 0.0),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.gdp_dt_bias"),
                    DType::F32,
                    &[cfg.gdp_value_heads as u64],
                    &f32_bytes(cfg.gdp_value_heads, 0.0),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.gdp_norm.weight"),
                    DType::F32,
                    &[vd as u64],
                    &f32_bytes(vd, 1.0),
                )
                .unwrap();
            }
        }
    }
    wr.finish().unwrap();
}

#[test]
fn dory2_hexagon_abi_greedy_top2_sampling_and_set_loops_oom_rollback() {
    use aegon_core::handoff::KvFormat;
    use aegon_core::mem_guard::ScopedMemAvailableOverride;

    let hot_tok = 93usize;
    let path = std::env::temp_dir().join(format!(
        "aegon_dory2_hex_abi_unit_{}.aegon",
        std::process::id()
    ));
    build_mock_hexagon_dory2_pack(&path, hot_tok);
    let weights = WeightSource::open(&path).unwrap();
    let backend = Arc::new(MockDory2DspBackend::new());
    let hex_model = Arc::new(
        Dory2HexagonModel::load_with_backend(
            weights,
            256,
            KvFormat::Q8G32,
            Arc::clone(&backend) as Arc<dyn aegon_hexagon::dory2_dsp::Dory2DspBackend>,
        )
        .unwrap(),
    );
    let engine = make_test_engine(
        ModelInner::Dory2Hexagon(Arc::clone(&hex_model)),
        path.clone(),
        AegonRoute::Npu,
        Some(256),
        false,
    );

    let sess_opts = default_session_opts(256);
    let mut sess: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(
        // SAFETY: `engine`, `sess_opts`, and `sess` are valid.
        unsafe { aegon_session_create(engine, &sess_opts, &mut sess) },
        AegonStatus::Ok
    );

    let mut loops = 0u32;
    let mut max_loops = 0u32;
    assert_eq!(
        // SAFETY: `sess`, `loops`, and `max_loops` are valid.
        unsafe { aegon_session_get_loops(sess, &mut loops, &mut max_loops) },
        AegonStatus::Ok
    );
    assert_eq!((loops, max_loops), (2, 4));

    let prompt = [5i32, 6, 7];
    unsafe extern "C" fn take_one(
        tok: i32,
        _piece: *const c_char,
        _len: usize,
        ud: *mut c_void,
    ) -> i32 {
        // SAFETY: `ud` points to a valid `Vec<i32>` for the duration of `aegon_session_generate`.
        unsafe { (&mut *(ud as *mut Vec<i32>)).push(tok) };
        1
    }
    let mut gen_greedy: Vec<i32> = Vec::new();
    let gen_prompt = "hi";
    let mut gp = AegonGenerateParams {
        struct_size: std::mem::size_of::<AegonGenerateParams>(),
        prompt: gen_prompt.as_ptr().cast(),
        prompt_len: gen_prompt.len(),
        listener: Some(take_one),
        listener_user: (&mut gen_greedy as *mut Vec<i32>).cast(),
        max_new_tokens: 1,
        ..AegonGenerateParams::default()
    };
    let mut res = default_result();
    assert_eq!(
        // SAFETY: `sess`, `gp`, and `res` are valid.
        unsafe { aegon_session_generate(sess, &gp, &mut res) },
        AegonStatus::Ok
    );
    assert_eq!(gen_greedy, vec![77]);
    assert_eq!(backend.compute_head_invokes.load(Ordering::Relaxed), 1);

    // SAFETY: `sess` is valid.
    unsafe { aegon_session_reset(sess) };
    backend.write_norm_pattern.store(true, Ordering::Relaxed);
    assert_eq!(
        // SAFETY: `sess` is valid.
        unsafe { aegon_session_set_sampling(sess, 0.8, 1.0, 1, 42) },
        AegonStatus::Ok
    );
    let mut gen_sampled: Vec<i32> = Vec::new();
    gp.listener_user = (&mut gen_sampled as *mut Vec<i32>).cast();
    assert_eq!(
        // SAFETY: `sess`, `gp`, and `res` are valid.
        unsafe { aegon_session_generate(sess, &gp, &mut res) },
        AegonStatus::Ok
    );
    assert_eq!(gen_sampled, vec![hot_tok as i32]);

    // SAFETY: `sess` is valid.
    unsafe { aegon_session_reset(sess) };
    assert_eq!(
        // SAFETY: `sess` is valid.
        unsafe { aegon_session_set_sampling(sess, 0.0, 0.95, 64, 42) },
        AegonStatus::Ok
    );
    backend.write_norm_pattern.store(false, Ordering::Relaxed);
    let head_before = backend.compute_head_invokes.load(Ordering::Relaxed);

    assert_eq!(
        // SAFETY: `sess` and `prompt` are valid.
        unsafe { aegon_session_prefill(sess, prompt.as_ptr(), prompt.len()) },
        AegonStatus::Ok
    );
    assert_eq!(
        backend.compute_head_invokes.load(Ordering::Relaxed),
        head_before + 1
    );

    let mut tok0 = -1i32;
    assert_eq!(
        // SAFETY: `sess` and `tok0` are valid.
        unsafe { aegon_session_decode_step(sess, &mut tok0) },
        AegonStatus::Ok
    );
    assert_eq!(tok0, 77);
    assert_eq!(
        backend.compute_head_invokes.load(Ordering::Relaxed),
        head_before + 2
    );

    let mut stats = AegonStats {
        struct_size: std::mem::size_of::<AegonStats>(),
        route: AegonRoute::Auto,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
    };
    assert_eq!(
        // SAFETY: `sess` and `stats` are valid.
        unsafe { aegon_session_get_stats(sess, &mut stats) },
        AegonStatus::Ok
    );
    assert_eq!(stats.route, AegonRoute::Npu);
    assert_eq!(stats.prefill_tokens, 3);
    assert_eq!(stats.decode_tokens, 1);

    assert_eq!(
        // SAFETY: `sess` is valid.
        unsafe { aegon_session_set_loops(sess, 3, 0) },
        AegonStatus::ErrInvalidUse
    );

    let yields_before = backend.yield_calls.load(Ordering::Relaxed);
    // SAFETY: `sess` is valid.
    unsafe { aegon_session_reset(sess) };
    assert!(backend.yield_calls.load(Ordering::Relaxed) > yields_before);

    backend.write_norm_pattern.store(true, Ordering::Relaxed);
    assert_eq!(
        // SAFETY: `sess` is valid.
        unsafe { aegon_session_set_sampling(sess, 0.8, 1.0, 1, 42) },
        AegonStatus::Ok
    );
    assert_eq!(
        // SAFETY: `sess` and `prompt` are valid.
        unsafe { aegon_session_prefill(sess, prompt.as_ptr(), prompt.len()) },
        AegonStatus::Ok
    );
    let mut tok_sampled = -1i32;
    assert_eq!(
        // SAFETY: `sess` and `tok_sampled` are valid.
        unsafe { aegon_session_decode_step(sess, &mut tok_sampled) },
        AegonStatus::Ok
    );
    assert_eq!(tok_sampled, hot_tok as i32);

    // SAFETY: `sess` is valid.
    unsafe { aegon_session_reset(sess) };
    assert_eq!(
        // SAFETY: `sess` is valid.
        unsafe { aegon_session_set_sampling(sess, 0.0, 0.95, 64, 42) },
        AegonStatus::Ok
    );
    backend.write_norm_pattern.store(false, Ordering::Relaxed);

    assert_eq!(
        // SAFETY: `sess` is valid.
        unsafe { aegon_session_set_loops(sess, 3, 1) },
        AegonStatus::Ok
    );
    assert_eq!(
        // SAFETY: `sess` is valid.
        unsafe { aegon_session_set_loops(sess, 2, 0) },
        AegonStatus::Ok
    );

    {
        let _mem = ScopedMemAvailableOverride::new(Some(64 * 1024));
        let allocs_before = backend.alloc_calls.load(Ordering::Relaxed);
        assert_eq!(
            // SAFETY: `sess` is valid.
            unsafe { aegon_session_set_loops(sess, 4, 0) },
            AegonStatus::ErrOutOfMemory
        );
        let err = last_err_string();
        assert!(err.contains("pinned memory"), "unexpected err: {err}");
        assert!(err.contains("fewer loops"), "unexpected err: {err}");
        assert_eq!(backend.alloc_calls.load(Ordering::Relaxed), allocs_before);
    }

    let k2_bytes = Dory2HexStateLayout::from_config(
        &hex_model.cfg,
        256,
        2,
        Dory2KvMode::PerLoop,
        KvFormat::Q8G32,
    )
    .total_bytes;
    let k4_bytes = Dory2HexStateLayout::from_config(
        &hex_model.cfg,
        256,
        4,
        Dory2KvMode::PerLoop,
        KvFormat::Q8G32,
    )
    .total_bytes;
    assert!(k4_bytes > k2_bytes);
    backend.max_alloc_bytes.store(k2_bytes, Ordering::Relaxed);

    assert_eq!(
        // SAFETY: `sess` is valid.
        unsafe { aegon_session_set_loops(sess, 4, 0) },
        AegonStatus::ErrOutOfMemory
    );
    let oom_err = last_err_string();
    assert!(
        oom_err.contains("fewer loops") && oom_err.contains("share_attention_cache=1"),
        "expected OOM hint, got: {oom_err}"
    );
    assert_eq!(
        // SAFETY: `sess`, `loops`, and `max_loops` are valid.
        unsafe { aegon_session_get_loops(sess, &mut loops, &mut max_loops) },
        AegonStatus::Ok
    );
    assert_eq!((loops, max_loops), (2, 4));

    assert_eq!(
        // SAFETY: `sess` and `prompt` are valid.
        unsafe { aegon_session_prefill(sess, prompt.as_ptr(), prompt.len()) },
        AegonStatus::Ok
    );
    let mut after_oom_tok = -1i32;
    assert_eq!(
        // SAFETY: `sess` and `after_oom_tok` are valid.
        unsafe { aegon_session_decode_step(sess, &mut after_oom_tok) },
        AegonStatus::Ok
    );
    assert_eq!(after_oom_tok, 77);

    // SAFETY: `sess` and `engine` are valid handles.
    unsafe {
        aegon_session_destroy(sess);
        aegon_unload(engine);
    }
    let _ = std::fs::remove_file(&path);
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

struct ResumeTestHarness {
    path: PathBuf,
    backend: Arc<MockDory2DspBackend>,
    engine: *mut AegonEngine,
    sess: *mut AegonSession,
}

impl ResumeTestHarness {
    fn new(tag: &str) -> Self {
        use aegon_core::handoff::KvFormat;

        let path = std::env::temp_dir().join(format!(
            "aegon_resume_test_{tag}_{}.aegon",
            std::process::id()
        ));
        build_mock_hexagon_dory2_pack(&path, 93);
        let weights = WeightSource::open(&path).unwrap();
        let backend = Arc::new(MockDory2DspBackend::new());
        let hex_model = Arc::new(
            Dory2HexagonModel::load_with_backend(
                weights,
                256,
                KvFormat::Q8G32,
                Arc::clone(&backend) as Arc<dyn aegon_hexagon::dory2_dsp::Dory2DspBackend>,
            )
            .unwrap(),
        );
        let engine = make_test_engine(
            ModelInner::Dory2Hexagon(Arc::clone(&hex_model)),
            path.clone(),
            AegonRoute::Npu,
            Some(256),
            false,
        );
        let sess_opts = default_session_opts(256);
        let mut sess: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(
            // SAFETY: `engine`, `sess_opts`, and `sess` are valid.
            unsafe { aegon_session_create(engine, &sess_opts, &mut sess) },
            AegonStatus::Ok
        );
        Self {
            path,
            backend,
            engine,
            sess,
        }
    }

    fn stats(&self) -> AegonStats {
        let mut stats = AegonStats {
            struct_size: std::mem::size_of::<AegonStats>(),
            route: AegonRoute::Auto,
            prefill_tokens: 0,
            prefill_ms: 0.0,
            decode_tokens: 0,
            decode_ms: 0.0,
            vtcm_bytes: 0,
        };
        assert_eq!(
            // SAFETY: `self.sess` and `stats` are valid.
            unsafe { aegon_session_get_stats(self.sess, &mut stats) },
            AegonStatus::Ok
        );
        stats
    }

    fn generate_with_limit_and_text(
        &self,
        prompt: &str,
        max_new_tokens: u32,
        stop_after: usize,
    ) -> (AegonStatus, Vec<i32>, String) {
        struct Collector {
            tokens: Vec<i32>,
            text: Vec<u8>,
            stop_after: usize,
        }
        unsafe extern "C" fn collect_cb(
            tok: i32,
            piece: *const c_char,
            len: usize,
            ud: *mut c_void,
        ) -> i32 {
            // SAFETY: `ud` points to a live `Collector` for the duration of `aegon_session_generate`.
            let c = unsafe { &mut *(ud as *mut Collector) };
            c.tokens.push(tok);
            if !piece.is_null() && len > 0 {
                // SAFETY: `piece` points to `len` readable UTF-8 bytes for this callback.
                let bytes = unsafe { std::slice::from_raw_parts(piece.cast::<u8>(), len) };
                c.text.extend_from_slice(bytes);
            }
            if c.stop_after > 0 && c.tokens.len() >= c.stop_after {
                0
            } else {
                1
            }
        }
        let mut collector = Collector {
            tokens: Vec::new(),
            text: Vec::new(),
            stop_after,
        };
        let gp = AegonGenerateParams {
            struct_size: std::mem::size_of::<AegonGenerateParams>(),
            prompt: prompt.as_ptr().cast(),
            prompt_len: prompt.len(),
            listener: Some(collect_cb),
            listener_user: (&mut collector as *mut Collector).cast(),
            max_new_tokens,
            ..AegonGenerateParams::default()
        };
        let mut res = default_result();
        // SAFETY: `self.sess`, `gp`, and `res` are valid.
        let st = unsafe { aegon_session_generate(self.sess, &gp, &mut res) };
        (
            st,
            collector.tokens,
            String::from_utf8(collector.text).unwrap(),
        )
    }

    fn generate_with_limit(
        &self,
        prompt: &str,
        max_new_tokens: u32,
        stop_after: usize,
    ) -> (AegonStatus, Vec<i32>) {
        let (st, tokens, _text) = self.generate_with_limit_and_text(prompt, max_new_tokens, stop_after);
        (st, tokens)
    }
}

impl Drop for ResumeTestHarness {
    fn drop(&mut self) {
        // SAFETY: `self.sess` and `self.engine` were allocated by `aegon_session_create` and `make_test_engine`.
        unsafe {
            aegon_session_destroy(self.sess);
            aegon_unload(self.engine);
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

#[test]
fn empty_prompt_resume_stop_and_continue_matches_uninterrupted() {
    let seq = [10u32, 11, 12, 13, 14, 15, 2];
    let expected = vec![10i32, 11, 12, 13, 14, 15];
    let h = ResumeTestHarness::new("stop_continue");

    h.backend.set_token_sequence(&seq);
    let (st_ref, ref_tokens, ref_text) = h.generate_with_limit_and_text("hi", 16, 0);
    assert_eq!(st_ref, AegonStatus::Ok);
    assert_eq!(ref_tokens, expected);

    // SAFETY: `h.sess` is a valid session owned by `h`.
    unsafe { aegon_session_reset(h.sess) };
    h.backend.set_token_sequence(&seq);
    let yields0 = h.backend.yield_calls.load(Ordering::Relaxed);

    let (st1, chunk1, text1) = h.generate_with_limit_and_text("hi", 16, 3);
    assert_eq!(st1, AegonStatus::Ok);
    assert_eq!(chunk1, vec![10, 11, 12]);
    let prefill_after_1 = h.stats().prefill_tokens;
    let yields1 = h.backend.yield_calls.load(Ordering::Relaxed);
    assert!(yields1 > yields0);

    let (st2, chunk2, text2) = h.generate_with_limit_and_text("", 16, 0);
    assert_eq!(st2, AegonStatus::Ok);
    assert_eq!(chunk2, vec![13, 14, 15]);
    assert_eq!(h.stats().prefill_tokens, prefill_after_1);
    let yields2 = h.backend.yield_calls.load(Ordering::Relaxed);
    assert!(yields2 > yields1);

    let mut combined = chunk1;
    combined.extend(chunk2);
    assert_eq!(combined, ref_tokens);
    assert_eq!(format!("{text1}{text2}"), ref_text);
}

#[test]
fn empty_prompt_resume_multiple_chunks_matches_uninterrupted() {
    let seq = [20u32, 21, 22, 23, 24, 25, 26, 27, 2];
    let expected = vec![20i32, 21, 22, 23, 24, 25, 26, 27];
    let h = ResumeTestHarness::new("multi_chunk");

    h.backend.set_token_sequence(&seq);
    let (st_ref, ref_tokens, ref_text) = h.generate_with_limit_and_text("hi", 20, 0);
    assert_eq!(st_ref, AegonStatus::Ok);
    assert_eq!(ref_tokens, expected);

    // SAFETY: `h.sess` is a valid session owned by `h`.
    unsafe { aegon_session_reset(h.sess) };
    h.backend.set_token_sequence(&seq);

    let mut yields_prev = h.backend.yield_calls.load(Ordering::Relaxed);
    let (st1, c1, t1) = h.generate_with_limit_and_text("hi", 10, 2);
    assert_eq!(st1, AegonStatus::Ok);
    assert_eq!(c1, vec![20, 21]);
    let prefill_toks = h.stats().prefill_tokens;
    let y1 = h.backend.yield_calls.load(Ordering::Relaxed);
    assert!(y1 > yields_prev);
    yields_prev = y1;

    let (st2, c2, t2) = h.generate_with_limit_and_text("", 2, 0);
    assert_eq!(st2, AegonStatus::Ok);
    assert_eq!(c2, vec![22, 23]);
    assert_eq!(h.stats().prefill_tokens, prefill_toks);
    let y2 = h.backend.yield_calls.load(Ordering::Relaxed);
    assert!(y2 > yields_prev);
    yields_prev = y2;

    let (st3, c3, t3) = h.generate_with_limit_and_text("", 10, 3);
    assert_eq!(st3, AegonStatus::Ok);
    assert_eq!(c3, vec![24, 25, 26]);
    assert_eq!(h.stats().prefill_tokens, prefill_toks);
    let y3 = h.backend.yield_calls.load(Ordering::Relaxed);
    assert!(y3 > yields_prev);
    yields_prev = y3;

    let (st4, c4, t4) = h.generate_with_limit_and_text("", 10, 0);
    assert_eq!(st4, AegonStatus::Ok);
    assert_eq!(c4, vec![27]);
    assert_eq!(h.stats().prefill_tokens, prefill_toks);
    let y4 = h.backend.yield_calls.load(Ordering::Relaxed);
    assert!(y4 > yields_prev);

    let mut combined = Vec::new();
    combined.extend(c1);
    combined.extend(c2);
    combined.extend(c3);
    combined.extend(c4);
    assert_eq!(combined, ref_tokens);
    assert_eq!(format!("{t1}{t2}{t3}{t4}"), ref_text);
}

#[test]
fn empty_prompt_resume_on_final_non_eos_before_eos_stops_cleanly() {
    let seq = [70u32, 71, 72, 2];
    let h = ResumeTestHarness::new("stop_before_eos");

    h.backend.set_token_sequence(&seq);
    let (st1, c1, t1) = h.generate_with_limit_and_text("hi", 10, 3);
    assert_eq!(st1, AegonStatus::Ok);
    assert_eq!(c1, vec![70, 71, 72]);
    let invokes_after_pause = h.backend.invoke_calls.load(Ordering::Relaxed);

    let (st2, c2, t2) = h.generate_with_limit_and_text("", 10, 0);
    assert_eq!(st2, AegonStatus::Ok);
    assert!(c2.is_empty());
    assert!(t2.is_empty());
    let invokes_after_eos = h.backend.invoke_calls.load(Ordering::Relaxed);
    assert!(invokes_after_eos > invokes_after_pause);

    let (st3, c3, t3) = h.generate_with_limit_and_text("", 10, 0);
    assert_eq!(st3, AegonStatus::Ok);
    assert!(c3.is_empty());
    assert!(t3.is_empty());
    assert_eq!(
        h.backend.invoke_calls.load(Ordering::Relaxed),
        invokes_after_eos
    );

    // SAFETY: `h.sess` is a valid session owned by `h`.
    unsafe { aegon_session_reset(h.sess) };
    h.backend.set_token_sequence(&seq);
    let (st_ref, ref_tokens, ref_text) = h.generate_with_limit_and_text("hi", 10, 0);
    assert_eq!(st_ref, AegonStatus::Ok);
    assert_eq!(c1, ref_tokens);
    assert_eq!(t1, ref_text);

    // SAFETY: `h.sess` is a valid session owned by `h`.
    unsafe { aegon_session_reset(h.sess) };
    h.backend.set_token_sequence(&seq);
    let (m1, mc1, mt1) = h.generate_with_limit_and_text("hi", 3, 0);
    assert_eq!(m1, AegonStatus::Ok);
    assert_eq!(mc1, vec![70, 71, 72]);
    assert_eq!(mt1, ref_text);
    let invokes_after_cap = h.backend.invoke_calls.load(Ordering::Relaxed);

    let (m2, mc2, mt2) = h.generate_with_limit_and_text("", 10, 0);
    assert_eq!(m2, AegonStatus::Ok);
    assert!(mc2.is_empty());
    assert!(mt2.is_empty());
    let invokes_after_cap_eos = h.backend.invoke_calls.load(Ordering::Relaxed);
    assert!(invokes_after_cap_eos > invokes_after_cap);

    let (m3, mc3, mt3) = h.generate_with_limit_and_text("", 10, 0);
    assert_eq!(m3, AegonStatus::Ok);
    assert!(mc3.is_empty());
    assert!(mt3.is_empty());
    assert_eq!(
        h.backend.invoke_calls.load(Ordering::Relaxed),
        invokes_after_cap_eos
    );
}

#[test]
fn prefill_then_empty_prompt_generate_emits_first_prefilled_token() {
    let seq = [30u32, 31, 32, 2];
    let h = ResumeTestHarness::new("prefill_then_empty");
    h.backend.set_token_sequence(&seq);
    let prompt = [5i32, 6, 7];

    assert_eq!(
        // SAFETY: `h.sess` and `prompt` are valid.
        unsafe { aegon_session_prefill(h.sess, prompt.as_ptr(), prompt.len()) },
        AegonStatus::Ok
    );
    let prefill_toks = h.stats().prefill_tokens;
    assert_eq!(prefill_toks, 3);

    let (st, out) = h.generate_with_limit("", 10, 0);
    assert_eq!(st, AegonStatus::Ok);
    assert_eq!(out, vec![30, 31, 32]);
    assert_eq!(h.stats().prefill_tokens, prefill_toks);
}

#[test]
fn empty_prompt_resume_after_eos_is_noop() {
    let seq = [40u32, 41, 2];
    let h = ResumeTestHarness::new("after_eos");
    h.backend.set_token_sequence(&seq);

    let (st1, out1) = h.generate_with_limit("hi", 10, 0);
    assert_eq!(st1, AegonStatus::Ok);
    assert_eq!(out1, vec![40, 41]);
    let invokes_after_eos = h.backend.invoke_calls.load(Ordering::Relaxed);

    let (st2, out2) = h.generate_with_limit("", 10, 0);
    assert_eq!(st2, AegonStatus::Ok);
    assert!(out2.is_empty());
    assert_eq!(
        h.backend.invoke_calls.load(Ordering::Relaxed),
        invokes_after_eos
    );
}

#[test]
fn empty_prompt_resume_max_new_tokens_zero_is_noop() {
    let seq = [50u32, 51, 52, 53, 2];
    let h = ResumeTestHarness::new("zero_budget");
    h.backend.set_token_sequence(&seq);

    let (st1, c1) = h.generate_with_limit("hi", 10, 2);
    assert_eq!(st1, AegonStatus::Ok);
    assert_eq!(c1, vec![50, 51]);
    let invokes_after_pause = h.backend.invoke_calls.load(Ordering::Relaxed);

    let (st0, c0) = h.generate_with_limit("", 0, 0);
    assert_eq!(st0, AegonStatus::Ok);
    assert!(c0.is_empty());
    assert_eq!(
        h.backend.invoke_calls.load(Ordering::Relaxed),
        invokes_after_pause
    );

    let (st2, c2) = h.generate_with_limit("", 10, 0);
    assert_eq!(st2, AegonStatus::Ok);
    assert_eq!(c2, vec![52, 53]);
}

#[test]
fn empty_prompt_resume_preserves_pending_tokens_with_trailing_eos_last_token() {
    let h = ResumeTestHarness::new("pending_eos");
    h.backend.set_token_sequence(&[10u32]);

    let (st1, c1) = h.generate_with_limit("hi", 1, 0);
    assert_eq!(st1, AegonStatus::Ok);
    assert_eq!(c1, vec![10]);

    // SAFETY: `h.sess` is exclusively owned by this test.
    unsafe {
        let s = &mut *h.sess;
        s.pending_tokens.clear();
        s.pending_tokens.push_back(20);
        s.pending_tokens.push_back(2);
        s.last_token = Some(2);
        s.last_token_emitted = true;
    }
    let invokes_before = h.backend.invoke_calls.load(Ordering::Relaxed);

    let (st2, c2) = h.generate_with_limit("", 10, 0);
    assert_eq!(st2, AegonStatus::Ok);
    assert_eq!(c2, vec![20]);
    assert_eq!(
        h.backend.invoke_calls.load(Ordering::Relaxed),
        invokes_before
    );

    let (st3, c3) = h.generate_with_limit("", 10, 0);
    assert_eq!(st3, AegonStatus::Ok);
    assert!(c3.is_empty());
    assert_eq!(
        h.backend.invoke_calls.load(Ordering::Relaxed),
        invokes_before
    );
}

#[test]
fn empty_prompt_resume_transient_busy_error_preserves_last_token_emitted() {
    let seq = [60u32, 61, 62, 63, 64, 2];
    let h = ResumeTestHarness::new("transient_busy");
    h.backend.set_token_sequence(&seq);

    let (st1, c1) = h.generate_with_limit("hi", 10, 2);
    assert_eq!(st1, AegonStatus::Ok);
    assert_eq!(c1, vec![60, 61]);
    let prefill_toks = h.stats().prefill_tokens;
    let yields_after_c1 = h.backend.yield_calls.load(Ordering::Relaxed);

    h.backend.set_fail_next_ensure_active(Some(
        "aegon-hexagon: NPU busy (retryable)".to_string(),
    ));
    let (st_err, c_err) = h.generate_with_limit("", 10, 0);
    assert_eq!(st_err, AegonStatus::ErrNpuBusy);
    assert!(c_err.is_empty());
    let err = last_err_string();
    assert!(err.contains("busy"), "unexpected err: {err}");
    assert!(err.contains("retryable"), "unexpected err: {err}");
    let yields_after_err = h.backend.yield_calls.load(Ordering::Relaxed);
    assert!(yields_after_err > yields_after_c1);

    let (st2, c2) = h.generate_with_limit("", 10, 0);
    assert_eq!(st2, AegonStatus::Ok);
    assert_eq!(c2, vec![62, 63, 64]);
    assert_eq!(h.stats().prefill_tokens, prefill_toks);
}

#[test]
fn skip_routes_planner_and_spy_execution_semantics() {
    let _log_lock = LOG_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
    let bit_auto = 1 << (AegonRoute::Auto as i32);
    let bit_npu = 1 << (AegonRoute::Npu as i32);
    let bit_gpu = 1 << (AegonRoute::Gpu as i32);
    let bit_cpu = 1 << (AegonRoute::Cpu as i32);
    assert_eq!(bit_auto, 1);
    assert_eq!(bit_npu, 2);
    assert_eq!(bit_gpu, 4);
    assert_eq!(bit_cpu, 8);
    assert_eq!(VALID_SKIP_ROUTES_MASK, 0x0E);

    let probed = RefCell::new(Vec::new());
    let res = execute_load_plan(
        AegonRoute::Auto,
        0,
        false,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Err("NPU not supported".to_string())
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Err("vulkan unavailable".to_string())
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res, Ok(("cpu-model", AegonRoute::Cpu, None)));
    assert_eq!(
        *probed.borrow(),
        vec![AegonRoute::Npu, AegonRoute::Gpu, AegonRoute::Cpu]
    );

    probed.borrow_mut().clear();
    let res = execute_load_plan(
        AegonRoute::Auto,
        bit_npu,
        false,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Ok(("npu-model", 4096))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Ok(("gpu-model", 8192))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res, Ok(("gpu-model", AegonRoute::Gpu, Some(8192))));
    assert_eq!(*probed.borrow(), vec![AegonRoute::Gpu]);

    probed.borrow_mut().clear();
    let res = execute_load_plan(
        AegonRoute::Auto,
        bit_gpu,
        false,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Err("NPU not supported".to_string())
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Ok(("gpu-model", 8192))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res, Ok(("cpu-model", AegonRoute::Cpu, None)));
    assert_eq!(*probed.borrow(), vec![AegonRoute::Npu, AegonRoute::Cpu]);

    probed.borrow_mut().clear();
    let res = execute_load_plan(
        AegonRoute::Auto,
        bit_npu | bit_gpu,
        false,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Ok(("npu-model", 4096))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Ok(("gpu-model", 8192))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res, Ok(("cpu-model", AegonRoute::Cpu, None)));
    assert_eq!(*probed.borrow(), vec![AegonRoute::Cpu]);

    probed.borrow_mut().clear();
    let res: Result<(&str, AegonRoute, Option<usize>), (AegonStatus, String)> = execute_load_plan(
        AegonRoute::Auto,
        bit_cpu,
        false,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Err("NPU not supported".to_string())
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Err("vulkan unavailable".to_string())
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res.as_ref().unwrap_err().0, AegonStatus::ErrHardwareFailed);
    assert_eq!(*probed.borrow(), vec![AegonRoute::Npu, AegonRoute::Gpu]);

    probed.borrow_mut().clear();
    let res: Result<(&str, AegonRoute, Option<usize>), (AegonStatus, String)> = execute_load_plan(
        AegonRoute::Auto,
        bit_gpu,
        false,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Err("aegon-hexagon: NPU busy (retryable)".to_string())
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Ok(("gpu-model", 8192))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res.as_ref().unwrap_err().0, AegonStatus::ErrNpuBusy);
    assert_eq!(*probed.borrow(), vec![AegonRoute::Npu]);

    probed.borrow_mut().clear();
    let res = execute_load_plan(
        AegonRoute::Cpu,
        bit_cpu,
        false,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Ok(("npu-model", 4096))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Ok(("gpu-model", 8192))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res, Ok(("cpu-model", AegonRoute::Cpu, None)));
    assert_eq!(*probed.borrow(), vec![AegonRoute::Cpu]);

    probed.borrow_mut().clear();
    let res = execute_load_plan(
        AegonRoute::Gpu,
        bit_gpu,
        false,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Ok(("npu-model", 4096))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Ok(("gpu-model", 8192))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res, Ok(("gpu-model", AegonRoute::Gpu, Some(8192))));
    assert_eq!(*probed.borrow(), vec![AegonRoute::Gpu]);

    probed.borrow_mut().clear();
    let res: Result<(&str, AegonRoute, Option<usize>), (AegonStatus, String)> = execute_load_plan(
        AegonRoute::Auto,
        bit_cpu,
        true,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Ok(("npu-model", 4096))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Ok(("gpu-model", 8192))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res.as_ref().unwrap_err().0, AegonStatus::ErrHardwareFailed);
    assert!(probed.borrow().is_empty());

    probed.borrow_mut().clear();
    let res = execute_load_plan(
        AegonRoute::Cpu,
        bit_cpu,
        true,
        || {
            probed.borrow_mut().push(AegonRoute::Npu);
            Ok(("npu-model", 4096))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Gpu);
            Ok(("gpu-model", 8192))
        },
        || {
            probed.borrow_mut().push(AegonRoute::Cpu);
            Ok("cpu-model")
        },
    );
    assert_eq!(res, Ok(("cpu-model", AegonRoute::Cpu, None)));
    assert_eq!(*probed.borrow(), vec![AegonRoute::Cpu]);

    let invalid_masks = [
        bit_auto,
        bit_auto | bit_npu,
        1 << 4,
        -1,
        i32::MIN,
        bit_npu | bit_gpu | bit_cpu,
    ];
    for route in [
        AegonRoute::Auto,
        AegonRoute::Npu,
        AegonRoute::Gpu,
        AegonRoute::Cpu,
    ] {
        for &mask in &invalid_masks {
            probed.borrow_mut().clear();
            let res: Result<(&str, AegonRoute, Option<usize>), (AegonStatus, String)> =
                execute_load_plan(
                    route,
                    mask,
                    false,
                    || {
                        probed.borrow_mut().push(AegonRoute::Npu);
                        Ok(("npu-model", 4096))
                    },
                    || {
                        probed.borrow_mut().push(AegonRoute::Gpu);
                        Ok(("gpu-model", 8192))
                    },
                    || {
                        probed.borrow_mut().push(AegonRoute::Cpu);
                        Ok("cpu-model")
                    },
                );
            assert_eq!(
                res.as_ref().unwrap_err().0,
                AegonStatus::ErrInvalidUse,
                "route={route:?} mask={mask}"
            );
            assert!(probed.borrow().is_empty(), "route={route:?} mask={mask}");
        }
    }
}

#[test]
fn aegon_load_skip_routes_ffi_validation_and_direct_cpu() {
    let path = std::env::temp_dir().join(format!(
        "aegon_skip_routes_ffi_{}.aegon",
        std::process::id()
    ));
    build_tiny_varied_cpu_gqa_pack(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();

    let bit_auto = 1 << (AegonRoute::Auto as i32);
    let bit_npu = 1 << (AegonRoute::Npu as i32);
    let bit_gpu = 1 << (AegonRoute::Gpu as i32);
    let bit_cpu = 1 << (AegonRoute::Cpu as i32);

    let mut opts = AegonOptions::default();
    // SAFETY: `opts` is a valid writable `AegonOptions`.
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_path.as_ptr();
    opts.route = AegonRoute::Auto;
    opts.skip_routes = bit_npu | bit_gpu;

    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid pointers with a NUL-terminated path.
    let st = unsafe { aegon_load(&opts, &mut engine) };
    assert_eq!(st, AegonStatus::Ok, "{}", last_err_string());
    assert!(!engine.is_null());
    // SAFETY: `engine` was returned by `aegon_load`.
    unsafe {
        assert_eq!(aegon_active_route(engine), AegonRoute::Cpu);
        aegon_unload(engine);
    }

    opts.route = AegonRoute::Cpu;
    opts.skip_routes = bit_cpu;
    engine = std::ptr::null_mut();
    // SAFETY: `opts` and `engine` are valid pointers with a NUL-terminated path.
    let st = unsafe { aegon_load(&opts, &mut engine) };
    assert_eq!(st, AegonStatus::Ok, "{}", last_err_string());
    assert!(!engine.is_null());
    // SAFETY: `engine` was returned by `aegon_load`.
    unsafe {
        assert_eq!(aegon_active_route(engine), AegonRoute::Cpu);
        aegon_unload(engine);
    }

    let invalid_masks = [
        bit_auto,
        bit_auto | bit_gpu,
        1 << 4,
        -1,
        i32::MIN,
        bit_npu | bit_gpu | bit_cpu,
    ];
    for route in [
        AegonRoute::Auto,
        AegonRoute::Npu,
        AegonRoute::Gpu,
        AegonRoute::Cpu,
    ] {
        for &mask in &invalid_masks {
            opts.route = route;
            opts.skip_routes = mask;
            engine = std::ptr::null_mut();
            // SAFETY: `opts` and `engine` are valid pointers.
            let st = unsafe { aegon_load(&opts, &mut engine) };
            assert_eq!(
                st,
                AegonStatus::ErrInvalidUse,
                "route={route:?} mask={mask} err={}",
                last_err_string()
            );
            assert!(engine.is_null());
        }
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn skip_routes_gpu_forces_cpu_vision_device_under_auto_only() {
    let bit_npu = 1 << (AegonRoute::Npu as i32);
    let bit_gpu = 1 << (AegonRoute::Gpu as i32);

    assert!(matches!(
        resolve_vision_device(AegonRoute::Auto, bit_gpu, VisionDevice::Vulkan(None)),
        VisionDevice::Cpu
    ));
    assert!(matches!(
        resolve_vision_device(AegonRoute::Auto, bit_npu | bit_gpu, VisionDevice::Vulkan(None)),
        VisionDevice::Cpu
    ));
    assert!(matches!(
        resolve_vision_device(AegonRoute::Auto, 0, VisionDevice::Vulkan(None)),
        VisionDevice::Vulkan(None)
    ));
    assert!(matches!(
        resolve_vision_device(AegonRoute::Auto, bit_npu, VisionDevice::Vulkan(None)),
        VisionDevice::Vulkan(None)
    ));
    assert!(matches!(
        resolve_vision_device(AegonRoute::Npu, bit_gpu, VisionDevice::Vulkan(None)),
        VisionDevice::Vulkan(None)
    ));
    assert!(matches!(
        resolve_vision_device(AegonRoute::Auto, bit_gpu, VisionDevice::Cpu),
        VisionDevice::Cpu
    ));
}

#[test]
fn execute_load_plan_auto_logs_skip_and_fallback_warnings() {
    let _log_lock = LOG_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
    let logs = Arc::new(Mutex::new(Vec::<(i32, String)>::new()));
    struct LogResetGuard;
    impl Drop for LogResetGuard {
        fn drop(&mut self) {
            // SAFETY: clears process-wide log callback to NULL.
            unsafe { aegon_log_set(None, std::ptr::null_mut()) };
        }
    }
    let _guard = LogResetGuard;
    unsafe extern "C" fn capture_log(level: i32, line: *const c_char, user: *mut c_void) {
        // SAFETY: `user` points to `Mutex<Vec<(i32, String)>>` alive until `_guard` drops.
        let dst = unsafe { &*(user as *const Mutex<Vec<(i32, String)>>) };
        // SAFETY: `line` is a valid NUL-terminated string for this call.
        let s = unsafe { CStr::from_ptr(line) }.to_string_lossy().into_owned();
        dst.lock().unwrap().push((level, s));
    }
    // SAFETY: `logs` outlives the callback because `_guard` resets it before return.
    unsafe { aegon_log_set(Some(capture_log), Arc::as_ptr(&logs) as *mut c_void) };

    let res = execute_load_plan(
        AegonRoute::Auto,
        0,
        false,
        || Err("v68 window too small".to_string()),
        || Err("pinned memory exceeded".to_string()),
        || Ok("cpu-model"),
    );
    assert_eq!(res, Ok(("cpu-model", AegonRoute::Cpu, None)));

    let got = logs.lock().unwrap().clone();
    assert_eq!(
        got,
        vec![
            (
                AegonLogLevel::Warn as i32,
                "auto route: skipping npu: v68 window too small".to_string()
            ),
            (
                AegonLogLevel::Warn as i32,
                "auto route: skipping gpu: pinned memory exceeded".to_string()
            ),
            (
                AegonLogLevel::Warn as i32,
                "auto route: fell back to cpu".to_string()
            ),
        ]
    );
}
