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

#[test]
fn c_abi_enum_try_from_roundtrip_and_invalid_rejection() {
    let backends = [
        AegonBackend::Auto,
        AegonBackend::Cpu,
        AegonBackend::Hexagon,
        AegonBackend::Vulkan,
        AegonBackend::Hybrid,
    ];
    for b in backends {
        let disc: c_int = match b {
            AegonBackend::Auto => 0,
            AegonBackend::Cpu => 1,
            AegonBackend::Hexagon => 2,
            AegonBackend::Vulkan => 3,
            AegonBackend::Hybrid => 4,
        };
        assert_eq!(b as c_int, disc);
        assert_eq!(AegonBackend::try_from(disc), Ok(b));
    }
    assert_eq!(AegonBackend::try_from(-1), Err(()));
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
