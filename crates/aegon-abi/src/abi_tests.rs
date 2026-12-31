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
fn engine_create_accepts_explicit_options_and_rejects_retired_hybrid() {
    let c_cache = CString::new("/tmp/aegon_explicit_vk_cache.bin").unwrap();
    let opts = AegonEngineOpts {
        backend: AegonBackend::Vulkan,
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
    unsafe {
        assert_eq!(
            (*engine).vk_cache_path.as_deref(),
            Some(Path::new("/tmp/aegon_explicit_vk_cache.bin"))
        );
        assert_eq!((*engine).max_context_len, 4096);
        assert!(!(*engine).speculative_enabled);
        aegon_engine_destroy(engine);
    }

    let retired_hybrid_raw = RawAegonEngineOpts {
        backend: 4,
        num_threads: 1,
        dsp_lib_dir: std::ptr::null(),
        vk_cache_path: std::ptr::null(),
        max_context_len: 0,
        speculative_mode: AegonSpeculativeMode::Default as u32,
    };
    let mut eng: *mut AegonEngine = std::ptr::null_mut();
    let st = unsafe {
        aegon_engine_create(
            (&retired_hybrid_raw as *const RawAegonEngineOpts).cast::<AegonEngineOpts>(),
            &mut eng,
        )
    };
    assert_eq!(st, AegonStatus::ErrInvalidArg);
    assert!(eng.is_null());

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

#[test]
fn c_abi_enum_try_from_roundtrip_and_invalid_rejection() {
    let backends = [
        AegonBackend::Auto,
        AegonBackend::Cpu,
        AegonBackend::Hexagon,
        AegonBackend::Vulkan,
    ];
    for b in backends {
        let disc: c_int = match b {
            AegonBackend::Auto => 0,
            AegonBackend::Cpu => 1,
            AegonBackend::Hexagon => 2,
            AegonBackend::Vulkan => 3,
        };
        assert_eq!(b as c_int, disc);
        assert_eq!(AegonBackend::try_from(disc), Ok(b));
    }
    assert_eq!(AegonBackend::try_from(-1), Err(()));
    assert_eq!(AegonBackend::try_from(4), Err(()));
    assert_eq!(AegonBackend::try_from(5), Err(()));

    let profiles = [
        AegonPackProfile::Q4,
        AegonPackProfile::Q3M,
        AegonPackProfile::Q3S,
    ];
    for p in profiles {
        let (disc, expected_core) = match p {
            AegonPackProfile::Q4 => (0, PackProfile::Q4),
            AegonPackProfile::Q3M => (1, PackProfile::Q3M),
            AegonPackProfile::Q3S => (2, PackProfile::Q3S),
        };
        assert_eq!(p as c_int, disc);
        assert_eq!(AegonPackProfile::try_from(disc), Ok(p));
        assert_eq!(PackProfile::from(p), expected_core);
    }
    assert_eq!(AegonPackProfile::try_from(-1), Err(()));
    assert_eq!(AegonPackProfile::try_from(3), Err(()));

    let modes = [
        AegonSpeculativeMode::Default,
        AegonSpeculativeMode::On,
        AegonSpeculativeMode::Off,
    ];
    for m in modes {
        let disc: u32 = match m {
            AegonSpeculativeMode::Default => 0,
            AegonSpeculativeMode::On => 1,
            AegonSpeculativeMode::Off => 2,
        };
        assert_eq!(m as u32, disc);
        assert_eq!(AegonSpeculativeMode::try_from(disc), Ok(m));
    }
    assert_eq!(AegonSpeculativeMode::try_from(3), Err(()));
    assert_eq!(AegonSpeculativeMode::try_from(u32::MAX), Err(()));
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
    let model = Box::into_raw(Box::new(AegonModel {
        inner: ModelInner::Dory2Hexagon(Arc::clone(&hex_model)),
        model_path: path.clone(),
        vision: None,
        num_threads: 1,
        active_backend: AegonBackend::Hexagon,
        loaded_max_ctx: Some(256),
        speculative_enabled: false,
    }));

    let sess_opts = AegonSessionOpts {
        max_context_len: 256,
        temperature: 0.0,
        top_p: 0.95,
        top_k: 64,
        seed: 42,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let mut sess: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_session_create(model, &sess_opts, &mut sess) },
        AegonStatus::Ok
    );

    let mut loops = 0u32;
    let mut max_loops = 0u32;
    assert_eq!(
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
    ) -> c_int {
        // SAFETY: `ud` points to a valid `Vec<i32>` for the duration of `aegon_generate`.
        unsafe { (&mut *(ud as *mut Vec<i32>)).push(tok) };
        0
    }
    let mut gen_greedy: Vec<i32> = Vec::new();
    let gen_prompt = "hi";
    assert_eq!(
        unsafe {
            aegon_generate(
                sess,
                gen_prompt.as_ptr().cast(),
                gen_prompt.len(),
                1,
                Some(take_one),
                (&mut gen_greedy as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok
    );
    assert_eq!(gen_greedy, vec![77]);
    assert_eq!(backend.compute_head_invokes.load(Ordering::Relaxed), 1);

    unsafe { aegon_session_reset(sess) };
    backend.write_norm_pattern.store(true, Ordering::Relaxed);
    assert_eq!(
        unsafe { aegon_session_set_sampling(sess, 0.8, 1.0, 1, 42) },
        AegonStatus::Ok
    );
    let mut gen_sampled: Vec<i32> = Vec::new();
    assert_eq!(
        unsafe {
            aegon_generate(
                sess,
                gen_prompt.as_ptr().cast(),
                gen_prompt.len(),
                1,
                Some(take_one),
                (&mut gen_sampled as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok
    );
    assert_eq!(gen_sampled, vec![hot_tok as i32]);

    unsafe { aegon_session_reset(sess) };
    assert_eq!(
        unsafe { aegon_session_set_sampling(sess, 0.0, 0.95, 64, 42) },
        AegonStatus::Ok
    );
    backend.write_norm_pattern.store(false, Ordering::Relaxed);
    let head_before = backend.compute_head_invokes.load(Ordering::Relaxed);

    assert_eq!(
        unsafe { aegon_prefill(sess, prompt.as_ptr(), prompt.len()) },
        AegonStatus::Ok
    );
    assert_eq!(
        backend.compute_head_invokes.load(Ordering::Relaxed),
        head_before + 1
    );

    let mut tok0 = -1i32;
    assert_eq!(unsafe { aegon_decode_step(sess, &mut tok0) }, AegonStatus::Ok);
    assert_eq!(tok0, 77);
    assert_eq!(
        backend.compute_head_invokes.load(Ordering::Relaxed),
        head_before + 2
    );

    let mut stats = AegonStats {
        active_backend: AegonBackend::Auto,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
    };
    assert_eq!(unsafe { aegon_session_get_stats(sess, &mut stats) }, AegonStatus::Ok);
    assert_eq!(stats.active_backend, AegonBackend::Hexagon);
    assert_eq!(stats.prefill_tokens, 3);
    assert_eq!(stats.decode_tokens, 1);

    assert_eq!(
        unsafe { aegon_session_set_loops(sess, 3, 0) },
        AegonStatus::ErrInvalidArg
    );

    let yields_before = backend.yield_calls.load(Ordering::Relaxed);
    unsafe { aegon_session_reset(sess) };
    assert!(backend.yield_calls.load(Ordering::Relaxed) > yields_before);

    backend.write_norm_pattern.store(true, Ordering::Relaxed);
    assert_eq!(
        unsafe { aegon_session_set_sampling(sess, 0.8, 1.0, 1, 42) },
        AegonStatus::Ok
    );
    assert_eq!(
        unsafe { aegon_prefill(sess, prompt.as_ptr(), prompt.len()) },
        AegonStatus::Ok
    );
    let mut tok_sampled = -1i32;
    assert_eq!(unsafe { aegon_decode_step(sess, &mut tok_sampled) }, AegonStatus::Ok);
    assert_eq!(tok_sampled, hot_tok as i32);

    unsafe { aegon_session_reset(sess) };
    assert_eq!(
        unsafe { aegon_session_set_sampling(sess, 0.0, 0.95, 64, 42) },
        AegonStatus::Ok
    );
    backend.write_norm_pattern.store(false, Ordering::Relaxed);

    assert_eq!(unsafe { aegon_session_set_loops(sess, 3, 1) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_set_loops(sess, 2, 0) }, AegonStatus::Ok);

    {
        let _mem = ScopedMemAvailableOverride::new(Some(64 * 1024));
        let allocs_before = backend.alloc_calls.load(Ordering::Relaxed);
        assert_eq!(
            unsafe { aegon_session_set_loops(sess, 4, 0) },
            AegonStatus::ErrOom
        );
        let err = unsafe { CStr::from_ptr(aegon_last_error()) }
            .to_string_lossy()
            .into_owned();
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
        unsafe { aegon_session_set_loops(sess, 4, 0) },
        AegonStatus::ErrOom
    );
    let oom_err = unsafe { CStr::from_ptr(aegon_last_error()) }
        .to_string_lossy()
        .into_owned();
    assert!(
        oom_err.contains("fewer loops") && oom_err.contains("share_attention_cache=1"),
        "expected OOM hint, got: {oom_err}"
    );
    assert_eq!(
        unsafe { aegon_session_get_loops(sess, &mut loops, &mut max_loops) },
        AegonStatus::Ok
    );
    assert_eq!((loops, max_loops), (2, 4));

    assert_eq!(
        unsafe { aegon_prefill(sess, prompt.as_ptr(), prompt.len()) },
        AegonStatus::Ok
    );
    let mut after_oom_tok = -1i32;
    assert_eq!(
        unsafe { aegon_decode_step(sess, &mut after_oom_tok) },
        AegonStatus::Ok
    );
    assert_eq!(after_oom_tok, 77);

    unsafe {
        aegon_session_destroy(sess);
        aegon_model_free(model);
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
    model: *mut AegonModel,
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
        let model = Box::into_raw(Box::new(AegonModel {
            inner: ModelInner::Dory2Hexagon(Arc::clone(&hex_model)),
            model_path: path.clone(),
            vision: None,
            num_threads: 1,
            active_backend: AegonBackend::Hexagon,
            loaded_max_ctx: Some(256),
            speculative_enabled: false,
        }));
        let sess_opts = AegonSessionOpts {
            max_context_len: 256,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 64,
            seed: 42,
            speculative_mode: AegonSpeculativeMode::Off as u32,
        };
        let mut sess: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_session_create(model, &sess_opts, &mut sess) },
            AegonStatus::Ok
        );
        Self {
            path,
            backend,
            model,
            sess,
        }
    }

    fn stats(&self) -> AegonStats {
        let mut stats = AegonStats {
            active_backend: AegonBackend::Auto,
            prefill_tokens: 0,
            prefill_ms: 0.0,
            decode_tokens: 0,
            decode_ms: 0.0,
            vtcm_bytes: 0,
        };
        assert_eq!(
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
        ) -> c_int {
            // SAFETY: `ud` points to a live `Collector` for the duration of `aegon_generate`.
            let c = unsafe { &mut *(ud as *mut Collector) };
            c.tokens.push(tok);
            if !piece.is_null() && len > 0 {
                // SAFETY: `piece` points to `len` readable UTF-8 bytes for this callback.
                let bytes = unsafe { std::slice::from_raw_parts(piece.cast::<u8>(), len) };
                c.text.extend_from_slice(bytes);
            }
            if c.stop_after > 0 && c.tokens.len() >= c.stop_after {
                1
            } else {
                0
            }
        }
        let mut collector = Collector {
            tokens: Vec::new(),
            text: Vec::new(),
            stop_after,
        };
        let st = unsafe {
            aegon_generate(
                self.sess,
                prompt.as_ptr().cast(),
                prompt.len(),
                max_new_tokens,
                Some(collect_cb),
                (&mut collector as *mut Collector).cast(),
            )
        };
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
        // SAFETY: `self.sess` and `self.model` were allocated by `aegon_session_create` and `Box::into_raw`.
        unsafe {
            aegon_session_destroy(self.sess);
            aegon_model_free(self.model);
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
        unsafe { aegon_prefill(h.sess, prompt.as_ptr(), prompt.len()) },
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
    assert_eq!(st_err, AegonStatus::ErrBackend);
    assert!(c_err.is_empty());
    let err = unsafe { CStr::from_ptr(aegon_last_error()) }
        .to_string_lossy()
        .into_owned();
    assert!(err.contains("busy"), "unexpected err: {err}");
    assert!(err.contains("retryable"), "unexpected err: {err}");
    let yields_after_err = h.backend.yield_calls.load(Ordering::Relaxed);
    assert!(yields_after_err > yields_after_c1);

    let (st2, c2) = h.generate_with_limit("", 10, 0);
    assert_eq!(st2, AegonStatus::Ok);
    assert_eq!(c2, vec![62, 63, 64]);
    assert_eq!(h.stats().prefill_tokens, prefill_toks);
}
