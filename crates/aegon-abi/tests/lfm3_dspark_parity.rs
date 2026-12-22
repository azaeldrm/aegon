//! Real-model C ABI parity test for LFM3-1.7B + Q4 DSpark on Vulkan.
//!
//! Covers:
//! 1. Greedy (`temp = 0.0`) crossing the 256-token sliding-attention window and hitting max-token limit.
//! 2. Sampled (`temp = 0.7`, seeds 42, 1337, 2026) — bit-identical token IDs `SPEC=1 == SPEC=0`.
//! 3. Two-turn follow-up conversation (greedy and sampled) — identical token IDs on both turns.
//! 4. Mid-turn pause and organic recovery via GPU aux-gather buffer — identical token IDs.
//! 5. Stopping cleanly at EOS (short answer) and at the max-token limit.
//!
//! Run on GPU 1:
//!   AEGON_VK_DEVICE=1 CARGO_TARGET_DIR=/tmp/aegon-target-lfm3-dflash2-p \
//!     cargo test --locked --release -p aegon-abi --test lfm3_dspark_parity -- --ignored --nocapture --test-threads=1

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

use aegon::{
    AegonBackend, AegonEngine, AegonEngineOpts, AegonModel, AegonSession, AegonSessionOpts,
    AegonSpecStats, AegonSpeculativeMode, AegonStatus, aegon_decode_step, aegon_engine_create,
    aegon_engine_destroy, aegon_generate, aegon_last_error, aegon_model_free, aegon_model_load,
    aegon_prefill, aegon_session_create, aegon_session_destroy, aegon_session_get_spec_stats,
    aegon_session_reset, aegon_session_set_draft_model, aegon_tokenize,
    session_dspark_gpu_gathered_rows, session_spec_policy_is_paused,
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
    0
}

fn generate_ids(session: *mut AegonSession, prompt: &str, max_tokens: u32) -> Vec<i32> {
    let mut ids = Vec::with_capacity(max_tokens as usize);
    let st = unsafe {
        aegon_generate(
            session,
            prompt.as_ptr().cast(),
            prompt.len(),
            max_tokens,
            Some(collect_tok_cb),
            (&mut ids as *mut Vec<i32>).cast(),
        )
    };
    assert_eq!(st, AegonStatus::Ok, "aegon_generate failed: {}", last_err());
    ids
}

fn tokenize_prompt(model: *const AegonModel, prompt: &str) -> Vec<i32> {
    let mut count = 0usize;
    let st = unsafe {
        aegon_tokenize(
            model,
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
            model,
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
    model: *mut AegonModel,
    draft_c: &CString,
    temp: f32,
    seed: u64,
    max_ctx: u32,
) -> (*mut AegonSession, *mut AegonSession) {
    let base_opts = AegonSessionOpts {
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
        unsafe { aegon_session_create(model, &base_opts, &mut base_s) },
        AegonStatus::Ok,
        "create base session failed: {}",
        last_err()
    );
    assert_eq!(
        unsafe { aegon_session_create(model, &spec_opts, &mut spec_s) },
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

    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    let eng_opts = AegonEngineOpts {
        backend: AegonBackend::Vulkan,
        num_threads: 4,
        dsp_lib_dir: std::ptr::null(),
        vk_cache_path: std::ptr::null(),
        max_context_len: 2048,
        speculative_mode: AegonSpeculativeMode::Default as u32,
    };
    assert_eq!(
        unsafe { aegon_engine_create(&eng_opts, &mut engine) },
        AegonStatus::Ok,
        "aegon_engine_create failed: {}",
        last_err()
    );

    let model_c = CString::new(TARGET_MODEL).unwrap();
    let draft_c = CString::new(DRAFT_DIR).unwrap();
    let mut model: *mut AegonModel = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_model_load(engine, model_c.as_ptr(), &mut model) },
        AegonStatus::Ok,
        "aegon_model_load failed: {}",
        last_err()
    );

    let chat = ChatTemplate::Lfm3;

    // -------------------------------------------------------------------------
    // 1. Greedy (> 256 tokens, crossing sliding-attention window, hitting max-token limit)
    //    + Turn 2 follow-up + short EOS-stopping prompt!
    // -------------------------------------------------------------------------
    let (base_g, spec_g) = create_pair(model, &draft_c, 0.0, 42, 2048);

    // 1a. Crossing 256-token window (300 tokens, max-token limit)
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

    // 1b. Two-turn follow-up on the same session
    let p_turn2 = chat.format_followup_turn(
        "Now add an iterative version of merge sort in Python and compare its memory usage.",
        false,
    );
    let base_t2 = generate_ids(base_g, &p_turn2, 160);
    let spec_t2 = generate_ids(spec_g, &p_turn2, 160);
    assert_eq!(spec_t2, base_t2, "Greedy Turn 2 follow-up SPEC ON != SPEC OFF");
    eprintln!("[parity] 1b. Greedy Turn 2 ({} tok): EXACT", spec_t2.len());

    // 1c. Stopping at EOS cleanly (after session reset)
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

    // -------------------------------------------------------------------------
    // 2. Sampled (temperature = 0.7, 3 seeds: 42, 1337, 2026), including two turns!
    // -------------------------------------------------------------------------
    let p_samp1 = chat.format_user_turn(
        "Explain how a magnetic compass works and write a short Python helper to convert bearings.",
        false,
    );
    let p_samp2 = chat.format_followup_turn(
        "Give a 2-sentence summary and one short test case.",
        false,
    );
    for seed in [42u64, 1337u64, 2026u64] {
        let (base_s, spec_s) = create_pair(model, &draft_c, 0.7, seed, 2048);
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

    // -------------------------------------------------------------------------
    // 3. Mid-turn pause -> GPU aux-gather buffer -> organic wake-up recovery!
    // -------------------------------------------------------------------------
    let (base_p, spec_p) = create_pair(model, &draft_c, 0.0, 42, 2048);
    let p_pause_str = chat.format_user_turn(
        "Write a Python function that merges two sorted lists, with a docstring and tests.",
        false,
    );
    let prompt_ids = tokenize_prompt(model, &p_pause_str);
    assert_eq!(
        unsafe { aegon_prefill(base_p, prompt_ids.as_ptr(), prompt_ids.len()) },
        AegonStatus::Ok
    );
    assert_eq!(
        unsafe { aegon_prefill(spec_p, prompt_ids.as_ptr(), prompt_ids.len()) },
        AegonStatus::Ok
    );

    // Prime the policy into a recoverable pause right before decoding begins;
    // during ~24 plain steps it must stay paused and stage aux rows in `aux_gather_buf`,
    // then organically wake up on a periodic probe and finish drafting actively!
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
        assert_eq!(unsafe { aegon_decode_step(base_p, &mut bt) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_decode_step(spec_p, &mut st_tok) }, AegonStatus::Ok);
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
        aegon_model_free(model);
        aegon_engine_destroy(engine);
    }
}
