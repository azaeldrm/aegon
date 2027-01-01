use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

use aegon::{
    AegonEngine, AegonGenerateParams, AegonOptions, AegonResult, AegonRoute, AegonSession,
    AegonSessionOpts, AegonSpecStats, AegonSpeculativeMode, AegonStatus, aegon_last_error,
    aegon_load, aegon_options_init, aegon_session_create, aegon_session_decode_step,
    aegon_session_destroy, aegon_session_generate, aegon_session_get_spec_stats,
    aegon_session_prefill, aegon_session_reset, aegon_session_set_draft_model, aegon_tokenize,
    aegon_unload, session_dspark_gpu_gathered_rows, session_spec_policy_is_paused,
    session_test_prime_recoverable_pause,
};
use aegon_core::chat::ChatTemplate;

const TARGET_MODEL: &str = "/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon";
const DRAFT_DIR: &str = "/srv/code/aegon/.local/models/hf/LFM3-1.7B-DSpark";

fn last_err() -> String {
    let p = unsafe { aegon_last_error() };
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

unsafe extern "C" fn collect_tok_cb(
    tok: i32,
    _piece: *const c_char,
    _len: usize,
    ud: *mut c_void,
) -> c_int {
    let v = unsafe { &mut *(ud as *mut Vec<i32>) };
    v.push(tok);
    1
}

fn generate_ids(session: *mut AegonSession, prompt: &str, max_tokens: u32) -> Vec<i32> {
    let mut ids = Vec::with_capacity(max_tokens as usize);
    let gp = AegonGenerateParams {
        struct_size: std::mem::size_of::<AegonGenerateParams>(),
        prompt: prompt.as_ptr().cast(),
        prompt_len: prompt.len(),
        listener: Some(collect_tok_cb),
        listener_user: (&mut ids as *mut Vec<i32>).cast(),
        max_new_tokens: max_tokens,
        ..AegonGenerateParams::default()
    };
    let mut res = AegonResult {
        struct_size: std::mem::size_of::<AegonResult>(),
        ..AegonResult::default()
    };
    let st = unsafe { aegon_session_generate(session, &gp, &mut res) };
    assert_eq!(st, AegonStatus::Ok, "aegon_session_generate failed: {}", last_err());
    ids
}

fn tokenize_prompt(engine: *const AegonEngine, prompt: &str) -> Vec<i32> {
    let mut count = 0usize;
    let st = unsafe {
        aegon_tokenize(
            engine,
            prompt.as_ptr().cast(),
            prompt.len(),
            0,
            std::ptr::null_mut(),
            0,
            &mut count,
        )
    };
    assert_eq!(st, AegonStatus::Ok, "aegon_tokenize size failed: {}", last_err());
    let mut buf = vec![0i32; count];
    let st = unsafe {
        aegon_tokenize(
            engine,
            prompt.as_ptr().cast(),
            prompt.len(),
            0,
            buf.as_mut_ptr(),
            buf.len(),
            &mut count,
        )
    };
    assert_eq!(st, AegonStatus::Ok, "aegon_tokenize failed: {}", last_err());
    buf.truncate(count);
    buf
}

fn create_pair(
    engine: *mut AegonEngine,
    draft_c: &CString,
    temp: f32,
    seed: u64,
    max_ctx: u32,
) -> (*mut AegonSession, *mut AegonSession) {
    let base_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: max_ctx,
        temperature: temp,
        top_p: 0.95,
        top_k: 64,
        seed,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let spec_opts = AegonSessionOpts {
        speculative_mode: AegonSpeculativeMode::On as u32,
        ..base_opts
    };
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_session_create(engine, &base_opts, &mut base_s) },
        AegonStatus::Ok,
        "create base session failed: {}",
        last_err()
    );
    assert_eq!(
        unsafe { aegon_session_create(engine, &spec_opts, &mut spec_s) },
        AegonStatus::Ok,
        "create spec session failed: {}",
        last_err()
    );
    assert_eq!(
        unsafe { aegon_session_set_draft_model(spec_s, draft_c.as_ptr()) },
        AegonStatus::Ok,
        "set_draft_model failed: {}",
        last_err()
    );
    (base_s, spec_s)
}

#[test]
#[ignore]
fn real_lfm3_dspark_c_abi_parity_all_modes() {
    assert!(Path::new(TARGET_MODEL).is_file(), "missing {TARGET_MODEL}");
    assert!(Path::new(DRAFT_DIR).is_dir(), "missing {DRAFT_DIR}");

    let model_c = CString::new(TARGET_MODEL).unwrap();
    let draft_c = CString::new(DRAFT_DIR).unwrap();
    let mut opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = model_c.as_ptr();
    opts.route = AegonRoute::Gpu;
    opts.threads = 4;
    opts.max_context_len = 2048;
    opts.speculative_mode = AegonSpeculativeMode::Default as u32;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_load(&opts, &mut engine) },
        AegonStatus::Ok,
        "aegon_load failed: {}",
        last_err()
    );

    let chat = ChatTemplate::Lfm3;

    let (base_g, spec_g) = create_pair(engine, &draft_c, 0.0, 42, 2048);

    let p_long = chat.format_user_turn(
        "Write a complete Python implementation of merge sort and binary search with detailed docstrings, complexity analysis, and comprehensive unit tests.",
        false,
    );
    let base_t1 = generate_ids(base_g, &p_long, 300);
    let spec_t1 = generate_ids(spec_g, &p_long, 300);
    assert_eq!(base_t1.len(), 300, "expected Turn 1 to hit max-token limit (300)");
    assert_eq!(spec_t1, base_t1, "Greedy >256-tok Turn 1 SPEC ON != SPEC OFF");
    let mut st_g = AegonSpecStats::default();
    unsafe { aegon_session_get_spec_stats(spec_g, &mut st_g) };
    assert!(st_g.mtp_rounds > 0, "expected DSpark MTP rounds on Turn 1, got {st_g:?}");
    eprintln!(
        "[parity] 1a. Greedy 300 tok (crosses 256-window, max-token limit): EXACT ({} mtp, {} ng, {} plain)",
        st_g.mtp_rounds, st_g.ngram_rounds, st_g.plain_steps
    );

    let p_turn2 = chat.format_followup_turn(
        "Now add an iterative version of merge sort in Python and compare its memory usage.",
        false,
    );
    let base_t2 = generate_ids(base_g, &p_turn2, 160);
    let spec_t2 = generate_ids(spec_g, &p_turn2, 160);
    assert_eq!(spec_t2, base_t2, "Greedy Turn 2 follow-up SPEC ON != SPEC OFF");
    eprintln!("[parity] 1b. Greedy Turn 2 ({} tok): EXACT", spec_t2.len());

    unsafe {
        aegon_session_reset(base_g);
        aegon_session_reset(spec_g);
    }
    let p_eos = chat.format_user_turn("What is 2 + 2? Answer with just the number.", false);
    let base_eos = generate_ids(base_g, &p_eos, 64);
    let spec_eos = generate_ids(spec_g, &p_eos, 64);
    assert!(
        base_eos.len() < 64,
        "expected short factual prompt to stop at EOS (<64 tok), got {}",
        base_eos.len()
    );
    assert_eq!(spec_eos, base_eos, "Greedy EOS-stop SPEC ON != SPEC OFF");
    eprintln!("[parity] 1c. Greedy EOS stop ({} tok < 64): EXACT", spec_eos.len());

    unsafe {
        aegon_session_destroy(base_g);
        aegon_session_destroy(spec_g);
    }

    let p_samp1 = chat.format_user_turn(
        "Explain how a magnetic compass works and write a short Python helper to convert bearings.",
        false,
    );
    let p_samp2 = chat.format_followup_turn(
        "Give a 2-sentence summary and one short test case.",
        false,
    );
    for seed in [42u64, 1337u64, 2026u64] {
        let (base_s, spec_s) = create_pair(engine, &draft_c, 0.7, seed, 2048);
        let b1 = generate_ids(base_s, &p_samp1, 160);
        let s1 = generate_ids(spec_s, &p_samp1, 160);
        assert_eq!(s1, b1, "Sampled temp=0.7 seed={seed} Turn 1 SPEC ON != SPEC OFF");
        let b2 = generate_ids(base_s, &p_samp2, 96);
        let s2 = generate_ids(spec_s, &p_samp2, 96);
        assert_eq!(s2, b2, "Sampled temp=0.7 seed={seed} Turn 2 SPEC ON != SPEC OFF");
        let mut st = AegonSpecStats::default();
        unsafe { aegon_session_get_spec_stats(spec_s, &mut st) };
        assert!(st.mtp_rounds > 0, "expected MTP rounds on sampled seed={seed}");
        eprintln!(
            "[parity] 2. Sampled temp=0.7 seed={seed}: Turn1={} tok, Turn2={} tok, mtp={} rounds: EXACT",
            s1.len(),
            s2.len(),
            st.mtp_rounds
        );
        unsafe {
            aegon_session_destroy(base_s);
            aegon_session_destroy(spec_s);
        }
    }

    let (base_p, spec_p) = create_pair(engine, &draft_c, 0.0, 42, 2048);
    let p_pause_str = chat.format_user_turn(
        "Write a Python function that merges two sorted lists, with a docstring and tests.",
        false,
    );
    let prompt_ids = tokenize_prompt(engine, &p_pause_str);
    assert_eq!(
        unsafe { aegon_session_prefill(base_p, prompt_ids.as_ptr(), prompt_ids.len()) },
        AegonStatus::Ok
    );
    assert_eq!(
        unsafe { aegon_session_prefill(spec_p, prompt_ids.as_ptr(), prompt_ids.len()) },
        AegonStatus::Ok
    );

    unsafe { session_test_prime_recoverable_pause(spec_p, true) };

    let mut base_out = Vec::with_capacity(160);
    let mut spec_out = Vec::with_capacity(160);
    let mut saw_paused = false;
    let mut max_gathered = 0usize;
    let mut saw_recovered = false;
    let mut mtp_after_pause = 0u64;

    for _ in 0..160 {
        let mut bt = -1i32;
        let mut st_tok = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_p, &mut bt) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_p, &mut st_tok) }, AegonStatus::Ok);
        base_out.push(bt);
        spec_out.push(st_tok);

        let paused = unsafe { session_spec_policy_is_paused(spec_p) };
        let gathered = unsafe { session_dspark_gpu_gathered_rows(spec_p) };
        if gathered > max_gathered {
            max_gathered = gathered;
        }
        if paused {
            saw_paused = true;
        } else if saw_paused {
            saw_recovered = true;
        }
        let mut stats = AegonSpecStats::default();
        unsafe { aegon_session_get_spec_stats(spec_p, &mut stats) };
        if saw_recovered {
            mtp_after_pause = stats.mtp_rounds;
        }
    }
    assert_eq!(spec_out, base_out, "Mid-turn pause+recovery SPEC ON != SPEC OFF");
    assert!(saw_paused, "expected policy to enter pause");
    assert!(
        max_gathered >= 10,
        "expected GPU aux_gather_buf to stage skipped plain rows during pause (max_gathered={max_gathered})"
    );
    assert!(
        saw_recovered && mtp_after_pause >= 5,
        "expected organic mid-turn recovery after pause (saw_recovered={saw_recovered}, mtp_after_pause={mtp_after_pause})"
    );
    eprintln!(
        "[parity] 3. Mid-turn pause -> aux_gather (max={} rows) -> organic recovery ({} mtp rounds): EXACT",
        max_gathered, mtp_after_pause
    );

    unsafe {
        aegon_session_destroy(base_p);
        aegon_session_destroy(spec_p);
        aegon_unload(engine);
    }
}
