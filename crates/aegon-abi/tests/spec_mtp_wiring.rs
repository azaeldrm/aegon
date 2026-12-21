//! End-to-end integration tests for MTP + N-gram speculative wiring across CPU, Vulkan,
//! and GPU-visible Hybrid (`HybridSession<Vulkan, Vulkan>`) on all four dense models:
//!   - Gemma 4 E2B (`/tmp/gemma-4-E2B.aegon`)
//!   - Gemma 4 E4B (`/srv/code/aegon/.local/models/unsloth/gemma-4-E4B-it-Q4_K_M.gguf`)
//!   - Qwen3.5-2B  (`/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf`)
//!   - Qwen3.5-4B  (`/srv/code/aegon/.local/models/unsloth/Qwen3.5-4B-Q4_K_M.gguf`)
//!
//! Covers:
//!   1. Clear error handling (missing/mismatched drafter dirs, mid-session attach, detach).
//!   2. Greedy parity vs `AEGON_SPECULATIVE=0` over 128 tokens (two-turn prose & grounded prompt).
//!   3. Forced K patterns & forced wrong drafts (0/1/2-accept partial rejection, sliding-window
//!      wrap past 512 on Gemma 4, DeltaNet rollback on Qwen3.5).
//!   4. Sampled decoding (`temp > 0`) with fixed seed identical to `AEGON_SPECULATIVE=0`.
//!   5. Drafter state parity after mixed rounds vs a fresh drafter fed the same real history.
//!   6. Cross-check against CPU reference so Vulkan plain+spec cannot both be wrong in the same way.
//!   7. GPU-visible Hybrid multi-turn parity (both `keep_prefill=true` and `keep_prefill=false`).
//!
//! Skips cleanly when a model file, drafter directory, or Vulkan device is absent.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use aegon::{
    AegonBackend, AegonEngine, AegonEngineOpts, AegonModel, AegonSession, AegonSessionOpts,
    AegonSpecStats, AegonStatus, HybridConfig, HybridSession, SpecTestHooks, aegon_decode_step,
    aegon_engine_create, aegon_engine_destroy, aegon_generate, aegon_last_error, aegon_model_free,
    aegon_model_load, aegon_prefill, aegon_session_create, aegon_session_destroy,
    aegon_session_get_spec_stats, aegon_session_reset, aegon_session_set_draft_model,
    aegon_tokenize, session_create_hybrid_vk_gemma4, session_create_hybrid_vk_qwen35,
    session_create_vk_gemma4, session_create_vk_qwen35, session_gemma4_drafter_state_equals,
    session_hybrid_stats, session_pos, session_qwen35_drafter_state_diff,
    session_qwen35_drafter_state_equals, session_qwen35_gpu_drafter_state_equals,
    session_qwen35_gpu_read_kv, session_set_spec_test_hooks, session_set_speculative_enabled,
    qwen35_compare_kv_per_position,
};
use aegon_core::mtp::{MtpDrafter, MtpKvSlots};
use aegon_core::quant::f16_to_f32;
use aegon_core::weights::WeightSource;
use aegon_cpu::mtp_gemma4::FastGemma4MtpDrafter;
use aegon_cpu::mtp_qwen35::FastQwen35MtpDrafter;
use aegon_cpu::test_ref::{RefKeyBuilder, get_or_compute};
use aegon_vulkan::{
    Gemma4VulkanModel, Gemma4VulkanSession, Qwen35MtpGpuConfig, Qwen35MtpVulkanDrafter,
    Qwen35VulkanModel, Qwen35VulkanSession,
};

const E2B_MODEL: &str = "/tmp/gemma-4-E2B.aegon";
const E4B_MODEL: &str = "/srv/code/aegon/.local/models/unsloth/gemma-4-E4B-it-Q4_K_M.gguf";
const Q2B_MODEL: &str = "/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf";
const Q4B_MODEL: &str = "/srv/code/aegon/.local/models/unsloth/Qwen3.5-4B-Q4_K_M.gguf";

const E2B_DRAFT: &str = "/srv/code/aegon/.local/models/mtp/gemma-4-E2B-it-assistant";
const E4B_DRAFT: &str = "/srv/code/aegon/.local/models/mtp/gemma-4-E4B-it-assistant";
const Q2B_DRAFT: &str = "/srv/code/aegon/.local/models/mtp/Qwen3.5-2B-mtp";
const Q4B_DRAFT: &str = "/srv/code/aegon/.local/models/mtp/Qwen3.5-4B-mtp";

const PROSE_TURN1: &str = "Explain how a suspension bridge supports heavy traffic across a wide river, focusing on cables and towers.";
const PROSE_TURN2: &str = "Now briefly describe how engineers protect those steel cables against wind vibration and corrosion.";

const GROUNDED_PROMPT: &str = "\
Read the following technical note and reproduce the exact configuration checklist verbatim, then add a short summary.\n\
CHECKLIST:\n\
1. Verify primary coolant pressure is between 14.2 and 14.8 bar before valve opening.\n\
2. Verify secondary coolant pressure is between 14.2 and 14.8 bar before valve opening.\n\
3. Record turbine inlet temperature, exhaust pressure, and bearing vibration every sixty seconds.\n\
4. Confirm backup generator fuel level exceeds eighty percent and test automatic transfer relay.\n\
5. Log operator badge number, timestamp, and checksum into the maintenance ledger.\n\
Repeat items 1 through 5 word for word:";

fn last_err() -> String {
    let p = unsafe { aegon_last_error() };
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

fn format_turn1(is_qwen: bool, prompt: &str) -> String {
    if is_qwen {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
    } else {
        format!("<|turn>user\n{prompt}<turn|>\n<|turn>model\n")
    }
}

fn format_turn2(is_qwen: bool, prompt: &str) -> String {
    if is_qwen {
        format!("<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
    } else {
        format!("<turn|>\n<|turn>user\n{prompt}<turn|>\n<|turn>model\n")
    }
}

struct Capture {
    tokens: Vec<u32>,
    text: String,
}

unsafe extern "C" fn capture_cb(
    tok: i32,
    piece: *const c_char,
    len: usize,
    ud: *mut c_void,
) -> c_int {
    let cap = unsafe { &mut *(ud as *mut Capture) };
    cap.tokens.push(tok as u32);
    let bytes = unsafe { std::slice::from_raw_parts(piece.cast::<u8>(), len) };
    cap.text.push_str(&String::from_utf8_lossy(bytes));
    0
}

fn run_generate(session: *mut AegonSession, prompt: &str, max_new_tokens: u32) -> Capture {
    let mut cap = Capture {
        tokens: Vec::new(),
        text: String::new(),
    };
    let st = unsafe {
        aegon_generate(
            session,
            prompt.as_ptr().cast(),
            prompt.len(),
            max_new_tokens,
            Some(capture_cb),
            (&mut cap as *mut Capture).cast(),
        )
    };
    assert_eq!(st, AegonStatus::Ok, "aegon_generate failed: {}", last_err());
    cap
}

fn get_spec_stats(session: *const AegonSession) -> AegonSpecStats {
    let mut st = AegonSpecStats::default();
    let rc = unsafe { aegon_session_get_spec_stats(session, &mut st) };
    assert_eq!(rc, AegonStatus::Ok);
    st
}

fn attach_draft(session: *mut AegonSession, draft_dir: &str) {
    let c_dir = CString::new(draft_dir).unwrap();
    let st = unsafe { aegon_session_set_draft_model(session, c_dir.as_ptr()) };
    assert_eq!(
        st,
        AegonStatus::Ok,
        "aegon_session_set_draft_model({draft_dir}) failed: {}",
        last_err()
    );
}

struct CpuModelGuard {
    engine: *mut AegonEngine,
    model: *mut AegonModel,
}

impl CpuModelGuard {
    fn open(model_path: &str, num_threads: u32) -> Option<Self> {
        if !Path::new(model_path).is_file() {
            eprintln!("[skip] model file missing: {model_path}");
            return None;
        }
        let eng_opts = AegonEngineOpts {
            backend: AegonBackend::Cpu,
            num_threads,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: 0,
        };
        let mut engine = std::ptr::null_mut();
        let st = unsafe { aegon_engine_create(&eng_opts, &mut engine) };
        if st != AegonStatus::Ok {
            eprintln!("[skip] engine create failed: {}", last_err());
            return None;
        }
        let c_path = CString::new(model_path).unwrap();
        let mut model = std::ptr::null_mut();
        let st = unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) };
        if st != AegonStatus::Ok {
            eprintln!("[skip] cpu model load failed: {}", last_err());
            unsafe { aegon_engine_destroy(engine) };
            return None;
        }
        Some(Self { engine, model })
    }

    fn create_session(
        &self,
        max_ctx: u32,
        temperature: f32,
        seed: u64,
        speculative: bool,
        draft_dir: Option<&str>,
    ) -> *mut AegonSession {
        let opts = AegonSessionOpts {
            max_context_len: max_ctx,
            temperature,
            top_p: 0.95,
            top_k: 64,
            seed,
            speculative_mode: 0,
        };
        let mut session = std::ptr::null_mut();
        let st = unsafe { aegon_session_create(self.model, &opts, &mut session) };
        assert_eq!(st, AegonStatus::Ok, "aegon_session_create failed: {}", last_err());
        unsafe { session_set_speculative_enabled(session, speculative) };
        if let Some(dir) = draft_dir {
            attach_draft(session, dir);
        }
        session
    }

    fn tokenize(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut count = 0usize;
        let st = unsafe {
            aegon_tokenize(
                self.model,
                text.as_ptr().cast(),
                text.len(),
                if add_bos { 1 } else { 0 },
                std::ptr::null_mut(),
                0,
                &mut count,
            )
        };
        assert_eq!(st, AegonStatus::Ok);
        let mut buf = vec![0i32; count];
        let st = unsafe {
            aegon_tokenize(
                self.model,
                text.as_ptr().cast(),
                text.len(),
                if add_bos { 1 } else { 0 },
                buf.as_mut_ptr(),
                buf.len(),
                &mut count,
            )
        };
        assert_eq!(st, AegonStatus::Ok);
        buf.into_iter().map(|t| t as u32).collect()
    }
}

impl Drop for CpuModelGuard {
    fn drop(&mut self) {
        unsafe {
            aegon_model_free(self.model);
            aegon_engine_destroy(self.engine);
        }
    }
}

/// Core speculative parity battery shared by CPU and Vulkan sessions:
/// - two-turn prose (64 + 64 = 128 tok), greedy
/// - grounded prompt (128 tok), greedy
/// - forced K patterns + forced wrong drafts (0/1/2-accept rejections, DeltaNet rollback)
/// - optional sliding-window wrap (>512 tokens) on Gemma 4
/// - sampled decoding (`temp = 0.8, seed = 1337`, 2 turns)
fn run_parity_battery<FNew, FTok>(
    label: &str,
    is_qwen: bool,
    draft_dir: &str,
    run_sliding_wrap: bool,
    mut make_session: FNew,
    mut tokenize: FTok,
) where
    FNew: FnMut(f32, u64, bool, Option<&str>) -> *mut AegonSession,
    FTok: FnMut(&str, bool) -> Vec<u32>,
{
    let t1 = format_turn1(is_qwen, PROSE_TURN1);
    let t2 = format_turn2(is_qwen, PROSE_TURN2);
    let grounded = format_turn1(is_qwen, GROUNDED_PROMPT);

    // 1. Two-turn prose (64 + 64 = 128 tokens), greedy.
    let s_plain = make_session(0.0, 42, false, None);
    let plain_t1 = run_generate(s_plain, &t1, 64);
    let plain_t2 = run_generate(s_plain, &t2, 64);
    let plain_stats = get_spec_stats(s_plain);
    assert_eq!(plain_stats.ngram_rounds, 0);
    assert_eq!(plain_stats.mtp_rounds, 0);

    let s_mtp = make_session(0.0, 42, true, Some(draft_dir));
    let mtp_t1 = run_generate(s_mtp, &t1, 64);
    let mtp_t2 = run_generate(s_mtp, &t2, 64);
    let mtp_stats = get_spec_stats(s_mtp);
    assert_eq!(mtp_t1.tokens, plain_t1.tokens, "[{label}] two-turn prose turn 1 mismatch");
    assert_eq!(mtp_t2.tokens, plain_t2.tokens, "[{label}] two-turn prose turn 2 mismatch");
    assert!(mtp_stats.mtp_rounds > 0, "[{label}] expected MTP rounds > 0 on prose");
    eprintln!(
        "[{label}] two-turn prose (128 tok) EXACT: mtp={}/{} ({} r) ngram={}/{} ({} r) plain={}",
        mtp_stats.mtp_accepted,
        mtp_stats.mtp_drafted,
        mtp_stats.mtp_rounds,
        mtp_stats.ngram_accepted,
        mtp_stats.ngram_drafted,
        mtp_stats.ngram_rounds,
        mtp_stats.plain_steps,
    );

    // 2. Grounded prompt (128 tokens), greedy.
    unsafe {
        aegon_session_reset(s_plain);
        aegon_session_reset(s_mtp);
    }
    let plain_g = run_generate(s_plain, &grounded, 128);
    let mtp_g = run_generate(s_mtp, &grounded, 128);
    let g_stats = get_spec_stats(s_mtp);
    assert_eq!(mtp_g.tokens, plain_g.tokens, "[{label}] grounded 128-token mismatch");
    assert!(
        g_stats.ngram_rounds > 0 || g_stats.mtp_rounds > 0,
        "[{label}] expected speculative rounds on grounded prompt"
    );
    eprintln!(
        "[{label}] grounded (128 tok) EXACT: ngram={}/{} ({} r) mtp={}/{} ({} r) plain={}",
        g_stats.ngram_accepted,
        g_stats.ngram_drafted,
        g_stats.ngram_rounds,
        g_stats.mtp_accepted,
        g_stats.mtp_drafted,
        g_stats.mtp_rounds,
        g_stats.plain_steps,
    );

    // 3. Forced K patterns + forced wrong drafts (partial/full rejection + DeltaNet rollback).
    unsafe {
        aegon_session_reset(s_plain);
        aegon_session_reset(s_mtp);
        session_set_spec_test_hooks(
            s_mtp,
            Some(SpecTestHooks {
                forced_k_pattern: vec![0, 1, 2, 3, 2, 3, 1, 3],
                disable_ngram: true,
                corrupt_pos_pattern: vec![None, Some(0), Some(1), Some(2), None, Some(1), Some(0), None],
            }),
        );
    }
    let plain_f1 = run_generate(s_plain, &t1, 32);
    let plain_f2 = run_generate(s_plain, &t2, 32);
    let mtp_f1 = run_generate(s_mtp, &t1, 32);
    let mtp_f2 = run_generate(s_mtp, &t2, 32);
    assert_eq!(mtp_f1.tokens, plain_f1.tokens, "[{label}] forced-K turn 1 mismatch");
    assert_eq!(mtp_f2.tokens, plain_f2.tokens, "[{label}] forced-K turn 2 mismatch");
    let f_stats = get_spec_stats(s_mtp);
    assert!(f_stats.mtp_rounds >= 10 && f_stats.plain_steps >= 2);
    assert!(
        f_stats.mtp_accepted < f_stats.mtp_drafted,
        "[{label}] forced wrong drafts must cause rejections"
    );

    // 4. Sliding-window wrap (>512 tokens) on Gemma 4 with forced partial rejections.
    if run_sliding_wrap && !is_qwen {
        unsafe {
            aegon_session_reset(s_plain);
            aegon_session_reset(s_mtp);
            session_set_spec_test_hooks(
                s_mtp,
                Some(SpecTestHooks {
                    forced_k_pattern: vec![3, 2, 3, 1, 0, 3],
                    disable_ngram: true,
                    corrupt_pos_pattern: vec![Some(1), Some(0), Some(2), Some(0), None, None],
                }),
            );
        }
        let base_ids = tokenize(&t1, true);
        let mut long_ids: Vec<i32> = Vec::with_capacity(520);
        while long_ids.len() < 520 {
            for &id in &base_ids {
                long_ids.push(id as i32);
                if long_ids.len() == 520 {
                    break;
                }
            }
        }
        assert_eq!(
            unsafe { aegon_prefill(s_plain, long_ids.as_ptr(), long_ids.len()) },
            AegonStatus::Ok
        );
        assert_eq!(
            unsafe { aegon_prefill(s_mtp, long_ids.as_ptr(), long_ids.len()) },
            AegonStatus::Ok
        );
        let mut plain_w = Vec::with_capacity(24);
        let mut mtp_w = Vec::with_capacity(24);
        for _ in 0..24 {
            let mut tp = 0i32;
            let mut tm = 0i32;
            assert_eq!(unsafe { aegon_decode_step(s_plain, &mut tp) }, AegonStatus::Ok);
            assert_eq!(unsafe { aegon_decode_step(s_mtp, &mut tm) }, AegonStatus::Ok);
            plain_w.push(tp);
            mtp_w.push(tm);
        }
        assert_eq!(
            mtp_w, plain_w,
            "[{label}] sliding-window wrap (>512) with forced rejections mismatch"
        );
        eprintln!("[{label}] sliding-window wrap (pos 520..544) with forced rejections EXACT");
    }

    // 5. Sampled decoding (temp=0.8, seed=1337, 2 turns) with forced K + wrong drafts.
    let s_sp_plain = make_session(0.8, 1337, false, None);
    let s_sp_mtp = make_session(0.8, 1337, true, Some(draft_dir));
    unsafe {
        session_set_spec_test_hooks(
            s_sp_mtp,
            Some(SpecTestHooks {
                forced_k_pattern: vec![2, 3, 1, 0, 3],
                disable_ngram: false,
                corrupt_pos_pattern: vec![None, Some(1), Some(0), None, Some(2)],
            }),
        );
    }
    let sp_p1 = run_generate(s_sp_plain, &t1, 32);
    let sp_p2 = run_generate(s_sp_plain, &t2, 32);
    let sp_m1 = run_generate(s_sp_mtp, &t1, 32);
    let sp_m2 = run_generate(s_sp_mtp, &t2, 32);
    assert_eq!(sp_m1.tokens, sp_p1.tokens, "[{label}] sampled turn 1 mismatch");
    assert_eq!(sp_m2.tokens, sp_p2.tokens, "[{label}] sampled turn 2 mismatch");
    eprintln!("[{label}] sampled decoding (temp=0.8, seed=1337, 2 turns) EXACT");

    unsafe {
        aegon_session_destroy(s_plain);
        aegon_session_destroy(s_mtp);
        aegon_session_destroy(s_sp_plain);
        aegon_session_destroy(s_sp_mtp);
    }
}

fn check_vk_vs_cpu_reference<FNew>(
    label: &str,
    model_path: &str,
    draft_dir: &str,
    is_qwen: bool,
    mut make_vk_session: FNew,
) where
    FNew: FnMut(f32, u64, bool, Option<&str>) -> *mut AegonSession,
{
    if !Path::new(model_path).is_file() {
        eprintln!("[skip] model file missing: {model_path}");
        return;
    }
    let prompt = format_turn1(is_qwen, "What is the capital of France? Answer in one short sentence.");
    let mut kb = RefKeyBuilder::new("spec_mtp_wiring::check_vk_vs_cpu_reference");
    kb.field_path("model", Path::new(model_path))
        .field_bool("is_qwen", is_qwen)
        .field_str("prompt", &prompt)
        .field_u64("max_ctx", 1024)
        .field_u64("max_new", 24)
        .field_f32("temp", 0.0)
        .field_u64("seed", 42);
    let key = kb.finish();

    let cpu_out: Option<(Vec<u32>, String)> = get_or_compute(
        "spec_mtp_wiring",
        &key,
        |val: &Option<(Vec<u32>, String)>, w| {
            w.write_bool(val.is_some());
            if let Some((toks, text)) = val {
                w.write_u32_slice(toks);
                w.write_str(text);
            }
        },
        |r| {
            let present = r.read_bool()?;
            if present {
                Some(Some((r.read_u32_vec()?, r.read_str()?)))
            } else {
                Some(None)
            }
        },
        || {
            let Some(cpu_guard) = CpuModelGuard::open(model_path, 12) else {
                return None;
            };
            let s_cpu = cpu_guard.create_session(1024, 0.0, 42, false, None);
            let out = run_generate(s_cpu, &prompt, 24);
            unsafe { aegon_session_destroy(s_cpu) };
            Some((out.tokens, out.text))
        },
    );
    let Some((cpu_tokens, cpu_text)) = cpu_out else {
        return;
    };

    let s_vk = make_vk_session(0.0, 42, true, Some(draft_dir));
    let vk_out = run_generate(s_vk, &prompt, 24);
    unsafe {
        aegon_session_destroy(s_vk);
    }
    assert!(
        cpu_text.to_ascii_lowercase().contains("paris")
            && vk_out.text.to_ascii_lowercase().contains("paris"),
        "[{label}] CPU/Vulkan reference check failed:\n  CPU: {:?}\n  VK:  {:?}",
        cpu_text,
        vk_out.text
    );
    let n = cpu_tokens.len().min(vk_out.tokens.len());
    let matches = cpu_tokens[..n]
        .iter()
        .zip(&vk_out.tokens[..n])
        .filter(|(a, b)| a == b)
        .count();
    assert!(
        matches * 100 >= n * 50,
        "[{label}] Vulkan MTP diverged from CPU reference ({matches}/{n}):\n  CPU: {:?}\n  VK:  {:?}",
        cpu_text,
        vk_out.text
    );
    eprintln!(
        "[{label}] CPU reference parity OK ({matches}/{n} exact tokens): {:?}",
        vk_out.text.trim()
    );
}

/// Full Vulkan + Hybrid + drafter state parity + CPU reference check for a Gemma 4 model,
/// loading ONE `Gemma4VulkanModel` (1 VkInstance total for this model).
fn run_vulkan_and_hybrid_gemma4(label: &str, model_path: &str, draft_dir: &str) {
    if !Path::new(model_path).is_file() || !Path::new(draft_dir).is_dir() {
        eprintln!("[skip] {label}: missing model or drafter");
        return;
    }
    let ws = WeightSource::open(Path::new(model_path)).unwrap();
    let vm = match Gemma4VulkanModel::load(ws.clone(), 1024) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[skip] {label}: Vulkan unavailable: {e}");
            return;
        }
    };

    let make_vk = |temp: f32, seed: u64, spec: bool, drf: Option<&str>| {
        let vs = Gemma4VulkanSession::new(Arc::clone(&vm), 1024, 4).unwrap();
        let s = session_create_vk_gemma4(PathBuf::from(model_path), vs, 4, temp, 64, 0.95, seed, spec);
        if let Some(d) = drf {
            attach_draft(s, d);
        }
        s
    };

    // 1. Vulkan parity battery (128 tok prose, 128 tok grounded, forced K & wrong drafts,
    //    sliding-window wrap past 512, sampled temp=0.8 seed=1337).
    run_parity_battery(
        &format!("vk-{label}"),
        false,
        draft_dir,
        true,
        make_vk,
        |text, bos| vm.tokenizer.encode(text, bos),
    );

    // 2. Drafter state parity after mixed rounds vs fresh drafter on same real history.
    {
        let prompt1 = format_turn1(false, GROUNDED_PROMPT);
        let prompt2 = format_turn2(false, PROSE_TURN2);
        let ids1 = vm.tokenizer.encode(&prompt1, true);
        let ids2 = vm.tokenizer.encode(&prompt2, false);
        let s = make_vk(0.0, 42, true, Some(draft_dir));
        unsafe {
            session_set_spec_test_hooks(
                s,
                Some(SpecTestHooks {
                    forced_k_pattern: vec![0, 2, 3, 1, 0, 3],
                    disable_ngram: false,
                    corrupt_pos_pattern: vec![None, Some(1), Some(0), None, None, Some(2)],
                }),
            );
        }
        let out1 = run_generate(s, &prompt1, 24);
        let pos1 = unsafe { session_pos(s) };
        let out2 = run_generate(s, &prompt2, 24);
        let pos2 = unsafe { session_pos(s) };
        let fed1 = pos1 - ids1.len();
        let fed2 = pos2 - pos1 - ids2.len();

        let mut vs = Gemma4VulkanSession::new(Arc::clone(&vm), 1024, 4).unwrap();
        let mut fresh = FastGemma4MtpDrafter::load_for_target(
            draft_dir,
            &vm.cfg,
            ws.clone(),
            FastGemma4MtpDrafter::RECOMMENDED_QUANT,
            1024,
            4,
        )
        .unwrap();
        let mut kv = MtpKvSlots::default();
        vs.prefill_tokens(&ids1).unwrap();
        vs.read_mtp_kv(0, ids1.len(), &mut kv).unwrap();
        fresh
            .push_kv_range(0, ids1.len(), &kv.sliding_k, &kv.sliding_v, &kv.full_k, &kv.full_v)
            .unwrap();
        for &tok in &out1.tokens[..fed1] {
            let p0 = vs.pos;
            vs.forward_token_argmax(tok).unwrap();
            vs.read_mtp_kv(p0, p0 + 1, &mut kv).unwrap();
            fresh
                .push_kv_range(p0, p0 + 1, &kv.sliding_k, &kv.sliding_v, &kv.full_k, &kv.full_v)
                .unwrap();
        }
        let p_t2 = vs.pos;
        vs.prefill_tokens(&ids2).unwrap();
        vs.read_mtp_kv(p_t2, vs.pos, &mut kv).unwrap();
        fresh
            .push_kv_range(p_t2, vs.pos, &kv.sliding_k, &kv.sliding_v, &kv.full_k, &kv.full_v)
            .unwrap();
        for &tok in &out2.tokens[..fed2] {
            let p0 = vs.pos;
            vs.forward_token_argmax(tok).unwrap();
            vs.read_mtp_kv(p0, p0 + 1, &mut kv).unwrap();
            fresh
                .push_kv_range(p0, p0 + 1, &kv.sliding_k, &kv.sliding_v, &kv.full_k, &kv.full_v)
                .unwrap();
        }
        assert!(
            unsafe { session_gemma4_drafter_state_equals(s, &fresh) },
            "[vk-{label}] Gemma 4 MTP drafter state after mixed rounds != fresh drafter"
        );
        eprintln!("[vk-{label}] drafter state parity vs fresh drafter EXACT (pos={pos2})");
        unsafe { aegon_session_destroy(s) };
    }

    // 3. GPU-visible Hybrid (3 turns: long->short->long, both keep_prefill=true and false).
    {
        let t1 = format_turn1(false, PROSE_TURN1);
        let t2 = format_turn2(false, "Summarize in 10 words.");
        let t3 = format_turn2(false, GROUNDED_PROMPT);
        for &keep_prefill in &[true, false] {
            let cfg = HybridConfig {
                keep_prefill,
                prefill_min_tokens: 24,
                verbose: false,
                prefill_label: "vk_prefill",
                decode_label: "vk_decode",
            };
            let h_plain = HybridSession::new(
                Some(Gemma4VulkanSession::new(Arc::clone(&vm), 1024, 4).unwrap()),
                Gemma4VulkanSession::new(Arc::clone(&vm), 1024, 4).unwrap(),
                cfg.clone(),
                None,
            );
            let h_mtp = HybridSession::new(
                Some(Gemma4VulkanSession::new(Arc::clone(&vm), 1024, 4).unwrap()),
                Gemma4VulkanSession::new(Arc::clone(&vm), 1024, 4).unwrap(),
                cfg,
                None,
            );
            let s_plain = session_create_hybrid_vk_gemma4(
                PathBuf::from(model_path),
                h_plain,
                4,
                0.0,
                64,
                0.95,
                42,
                false,
            );
            let s_mtp = session_create_hybrid_vk_gemma4(
                PathBuf::from(model_path),
                h_mtp,
                4,
                0.0,
                64,
                0.95,
                42,
                true,
            );
            attach_draft(s_mtp, draft_dir);
            unsafe {
                session_set_spec_test_hooks(
                    s_mtp,
                    Some(SpecTestHooks {
                        forced_k_pattern: vec![2, 3, 1, 0, 3],
                        disable_ngram: false,
                        corrupt_pos_pattern: vec![None, Some(1), Some(0), None, Some(2)],
                    }),
                );
            }
            let p1 = run_generate(s_plain, &t1, 32);
            let p2 = run_generate(s_plain, &t2, 24);
            let p3 = run_generate(s_plain, &t3, 32);
            let m1 = run_generate(s_mtp, &t1, 32);
            let m2 = run_generate(s_mtp, &t2, 24);
            let m3 = run_generate(s_mtp, &t3, 32);
            assert_eq!(m1.tokens, p1.tokens, "[hybrid-{label} keep={keep_prefill}] turn 1 mismatch");
            assert_eq!(m2.tokens, p2.tokens, "[hybrid-{label} keep={keep_prefill}] turn 2 mismatch");
            assert_eq!(m3.tokens, p3.tokens, "[hybrid-{label} keep={keep_prefill}] turn 3 mismatch");
            let hs = unsafe { session_hybrid_stats(s_mtp) }.expect("hybrid stats");
            assert!(hs.prefill_to_decode_count >= 1);
            if keep_prefill {
                assert!(hs.decode_to_prefill_count >= 1);
            } else {
                assert!(hs.prefill_released);
            }
            eprintln!(
                "[hybrid-{label} keep_vk={keep_prefill}] 3-turn MTP EXACT (handoffs={})",
                hs.handoff_count
            );
            unsafe {
                aegon_session_destroy(s_plain);
                aegon_session_destroy(s_mtp);
            }
        }
    }

    // 4. Cross-check Vulkan MTP against CPU reference.
    check_vk_vs_cpu_reference(&format!("vk-{label}"), model_path, draft_dir, false, make_vk);
}

/// Full Vulkan + Hybrid + drafter state parity + CPU reference check for a Qwen3.5 model,
/// loading ONE `Qwen35VulkanModel` (1 VkInstance total for this model).
fn run_vulkan_and_hybrid_qwen35(label: &str, model_path: &str, draft_dir: &str) {
    if !Path::new(model_path).is_file() || !Path::new(draft_dir).is_dir() {
        eprintln!("[skip] {label}: missing model or drafter");
        return;
    }
    let ws = WeightSource::open(Path::new(model_path)).unwrap();
    let vm = match Qwen35VulkanModel::load(ws.clone(), 1024) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[skip] {label}: Vulkan unavailable: {e}");
            return;
        }
    };

    let make_vk = |temp: f32, seed: u64, spec: bool, drf: Option<&str>| {
        let vs = Qwen35VulkanSession::new(Arc::clone(&vm), 1024).unwrap();
        let s = session_create_vk_qwen35(PathBuf::from(model_path), vs, 4, temp, 64, 0.95, seed, spec);
        if let Some(d) = drf {
            attach_draft(s, d);
        }
        s
    };

    // 1. Vulkan parity battery (128 tok prose, 128 tok grounded, forced K & wrong drafts
    //    hitting DeltaNet rollback, sampled temp=0.8 seed=1337).
    run_parity_battery(
        &format!("vk-{label}"),
        true,
        draft_dir,
        false,
        make_vk,
        |text, bos| vm.tokenizer.encode(text, bos),
    );

    // 2. Drafter state parity after mixed rounds vs fresh drafter on same real history.
    {
        let prompt1 = format_turn1(true, GROUNDED_PROMPT);
        let prompt2 = format_turn2(true, PROSE_TURN2);
        let ids1 = vm.tokenizer.encode(&prompt1, true);
        let ids2 = vm.tokenizer.encode(&prompt2, false);
        let s = make_vk(0.0, 42, true, Some(draft_dir));
        unsafe {
            session_set_spec_test_hooks(
                s,
                Some(SpecTestHooks {
                    forced_k_pattern: vec![0, 2, 3, 1, 0, 3],
                    disable_ngram: false,
                    corrupt_pos_pattern: vec![None, Some(1), Some(0), None, None, Some(2)],
                }),
            );
        }
        let out1 = run_generate(s, &prompt1, 24);
        let pos1 = unsafe { session_pos(s) };
        let out2 = run_generate(s, &prompt2, 24);
        let pos2 = unsafe { session_pos(s) };
        let fed1 = pos1 - ids1.len();
        let fed2 = pos2 - pos1 - ids2.len();

        let mut vs = Qwen35VulkanSession::new(Arc::clone(&vm), 1024).unwrap();
        vs.set_prefill_hidden_window(FastQwen35MtpDrafter::RECOMMENDED_PROMPT_WINDOW + 1);
        let mut fresh = FastQwen35MtpDrafter::load_for_target(
            draft_dir,
            &vm.cfg,
            ws.clone(),
            FastQwen35MtpDrafter::RECOMMENDED_QUANT,
            FastQwen35MtpDrafter::RECOMMENDED_SHORTLIST_N,
            1024,
            4,
        )
        .unwrap();
        let gpu_cfg = Qwen35MtpGpuConfig::from_env_for_hidden(vm.cfg.hidden_size).unwrap();
        let mut fresh_gpu = Qwen35MtpVulkanDrafter::load_for_target(
            draft_dir,
            Arc::clone(&vm),
            gpu_cfg,
            1024,
            4,
        )
        .unwrap();
        vs.prefill_tokens(&ids1).unwrap();
        let (fp1, ph1) = vs.prefill_hidden();
        fresh
            .prefill_prompt_window(&ids1, fp1, &ids1[fp1..], ph1, true)
            .unwrap();
        fresh_gpu
            .prefill_prompt_window(&ids1, fp1, &ids1[fp1..], ph1, true)
            .unwrap();
        let mut prev_h = vs.verify_hidden(0).to_vec();
        for &tok in &out1.tokens[..fed1] {
            fresh.commit(&[tok], &prev_h).unwrap();
            fresh_gpu.commit(&[tok], &prev_h).unwrap();
            vs.forward_token_argmax(tok).unwrap();
            prev_h.copy_from_slice(vs.verify_hidden(0));
        }
        vs.prefill_tokens(&ids2).unwrap();
        let (_, ph2) = vs.prefill_hidden();
        let hs = vm.cfg.hidden_size;
        fresh.commit(&[ids2[0]], &prev_h).unwrap();
        fresh_gpu.commit(&[ids2[0]], &prev_h).unwrap();
        if ids2.len() > 1 {
            fresh
                .commit(&ids2[1..], &ph2[..(ids2.len() - 1) * hs])
                .unwrap();
            fresh_gpu
                .commit(&ids2[1..], &ph2[..(ids2.len() - 1) * hs])
                .unwrap();
        }
        prev_h.copy_from_slice(vs.verify_hidden(0));
        for &tok in &out2.tokens[..fed2] {
            fresh.commit(&[tok], &prev_h).unwrap();
            fresh_gpu.commit(&[tok], &prev_h).unwrap();
            vs.forward_token_argmax(tok).unwrap();
            prev_h.copy_from_slice(vs.verify_hidden(0));
        }
        let (cpu_ok, diff_opt) = unsafe { session_qwen35_drafter_state_diff(s, &fresh) };
        if let Some(st) = diff_opt {
            eprintln!(
                "[vk-{label}] GPU vs fresh CPU KV parity (pos={pos2}, slots={}): max_k={:.4e} (mean={:.4e}, tol={:.4e}) max_v={:.4e} (mean={:.4e}, tol={:.4e}) passed={}",
                st.positions, st.max_k_rel_l2, st.mean_k_rel_l2, st.k_tol, st.max_v_rel_l2, st.mean_v_rel_l2, st.v_tol, st.passed
            );
            assert!(
                cpu_ok && unsafe { session_qwen35_drafter_state_equals(s, &fresh) },
                "[vk-{label}] GPU Qwen3.5 MTP drafter state != fresh CPU drafter (stats={st:?})"
            );
            // Exact bit-for-bit parity against a fresh GPU drafter on the same real history.
            assert!(
                unsafe { session_qwen35_gpu_drafter_state_equals(s, &mut fresh_gpu) },
                "[vk-{label}] GPU Qwen3.5 MTP drafter state != fresh GPU drafter (exact)"
            );
            eprintln!("[vk-{label}] GPU vs fresh GPU drafter state parity EXACT (pos={pos2})");

            // Bite tests: swapped positions, neighbour replacement, and 1-slot shift MUST all fail!
            let (mut k_gpu, mut v_gpu) = (Vec::new(), Vec::new());
            assert!(unsafe { session_qwen35_gpu_read_kv(s, &mut k_gpu, &mut v_gpu) });
            let k_cpu: Vec<f32> = fresh.kv_k_f16().iter().map(|&x| f16_to_f32(x)).collect();
            let v_cpu: Vec<f32> = fresh.kv_v_f16().iter().map(|&x| f16_to_f32(x)).collect();
            let kv_dim = vm.cfg.num_key_value_heads * vm.cfg.head_dim;
            let n_slots = st.positions;
            assert!(n_slots >= 20);

            // (a) Swapped positions (10 <-> 11)
            let (mut k_swap, mut v_swap) = (k_gpu.clone(), v_gpu.clone());
            for d in 0..kv_dim {
                k_swap.swap(10 * kv_dim + d, 11 * kv_dim + d);
                v_swap.swap(10 * kv_dim + d, 11 * kv_dim + d);
            }
            let st_swap = qwen35_compare_kv_per_position(
                &k_swap, &v_swap, &k_cpu, &v_cpu, kv_dim, st.k_tol, st.v_tol,
            );
            assert!(
                !st_swap.passed,
                "[vk-{label}] bite test (swapped pos 10<->11) unexpectedly passed! {st_swap:?}"
            );

            // (b) One position replaced by its neighbour (pos 10 <- pos 11)
            let (mut k_rep, mut v_rep) = (k_gpu.clone(), v_gpu.clone());
            for d in 0..kv_dim {
                k_rep[10 * kv_dim + d] = k_gpu[11 * kv_dim + d];
                v_rep[10 * kv_dim + d] = v_gpu[11 * kv_dim + d];
            }
            let st_rep = qwen35_compare_kv_per_position(
                &k_rep, &v_rep, &k_cpu, &v_cpu, kv_dim, st.k_tol, st.v_tol,
            );
            assert!(
                !st_rep.passed,
                "[vk-{label}] bite test (neighbour replace pos 10<-11) unexpectedly passed! {st_rep:?}"
            );

            // (c) Entire KV shifted by one slot
            let mut k_shift = vec![0.0f32; k_gpu.len()];
            let mut v_shift = vec![0.0f32; v_gpu.len()];
            k_shift[kv_dim..].copy_from_slice(&k_gpu[..k_gpu.len() - kv_dim]);
            v_shift[kv_dim..].copy_from_slice(&v_gpu[..v_gpu.len() - kv_dim]);
            let st_shift = qwen35_compare_kv_per_position(
                &k_shift, &v_shift, &k_cpu, &v_cpu, kv_dim, st.k_tol, st.v_tol,
            );
            assert!(
                !st_shift.passed,
                "[vk-{label}] bite test (shifted by 1) unexpectedly passed! {st_shift:?}"
            );
            eprintln!(
                "[vk-{label}] bite tests PASS (all failed as required): swap=(k={:.3},v={:.3}) rep=(k={:.3},v={:.3}) shift=(k={:.3},v={:.3})",
                st_swap.max_k_rel_l2,
                st_swap.max_v_rel_l2,
                st_rep.max_k_rel_l2,
                st_rep.max_v_rel_l2,
                st_shift.max_k_rel_l2,
                st_shift.max_v_rel_l2
            );
        } else {
            assert!(
                cpu_ok,
                "[vk-{label}] CPU Qwen3.5 MTP drafter state after mixed rounds != fresh drafter"
            );
            eprintln!("[vk-{label}] CPU drafter state parity vs fresh drafter EXACT (pos={pos2})");
        }
        unsafe { aegon_session_destroy(s) };
    }

    // 3. GPU-visible Hybrid (3 turns: long->short->long, both keep_prefill=true and false).
    {
        let t1 = format_turn1(true, PROSE_TURN1);
        let t2 = format_turn2(true, "Summarize in 10 words.");
        let t3 = format_turn2(true, GROUNDED_PROMPT);
        for &keep_prefill in &[true, false] {
            let cfg = HybridConfig {
                keep_prefill,
                prefill_min_tokens: 24,
                verbose: false,
                prefill_label: "vk_prefill",
                decode_label: "vk_decode",
            };
            let h_plain = HybridSession::new(
                Some(Qwen35VulkanSession::new(Arc::clone(&vm), 1024).unwrap()),
                Qwen35VulkanSession::new(Arc::clone(&vm), 1024).unwrap(),
                cfg.clone(),
                None,
            );
            let h_mtp = HybridSession::new(
                Some(Qwen35VulkanSession::new(Arc::clone(&vm), 1024).unwrap()),
                Qwen35VulkanSession::new(Arc::clone(&vm), 1024).unwrap(),
                cfg,
                None,
            );
            let s_plain = session_create_hybrid_vk_qwen35(
                PathBuf::from(model_path),
                h_plain,
                4,
                0.0,
                64,
                0.95,
                42,
                false,
            );
            let s_mtp = session_create_hybrid_vk_qwen35(
                PathBuf::from(model_path),
                h_mtp,
                4,
                0.0,
                64,
                0.95,
                42,
                true,
            );
            attach_draft(s_mtp, draft_dir);
            unsafe {
                session_set_spec_test_hooks(
                    s_mtp,
                    Some(SpecTestHooks {
                        forced_k_pattern: vec![2, 3, 1, 0, 3],
                        disable_ngram: false,
                        corrupt_pos_pattern: vec![None, Some(1), Some(0), None, Some(2)],
                    }),
                );
            }
            let p1 = run_generate(s_plain, &t1, 32);
            let p2 = run_generate(s_plain, &t2, 24);
            let p3 = run_generate(s_plain, &t3, 32);
            let m1 = run_generate(s_mtp, &t1, 32);
            let m2 = run_generate(s_mtp, &t2, 24);
            let m3 = run_generate(s_mtp, &t3, 32);
            assert_eq!(m1.tokens, p1.tokens, "[hybrid-{label} keep={keep_prefill}] turn 1 mismatch");
            assert_eq!(m2.tokens, p2.tokens, "[hybrid-{label} keep={keep_prefill}] turn 2 mismatch");
            assert_eq!(m3.tokens, p3.tokens, "[hybrid-{label} keep={keep_prefill}] turn 3 mismatch");
            let hs = unsafe { session_hybrid_stats(s_mtp) }.expect("hybrid stats");
            assert!(hs.prefill_to_decode_count >= 1);
            if keep_prefill {
                assert!(hs.decode_to_prefill_count >= 1);
            } else {
                assert!(hs.prefill_released);
            }
            eprintln!(
                "[hybrid-{label} keep_vk={keep_prefill}] 3-turn MTP EXACT (handoffs={})",
                hs.handoff_count
            );
            unsafe {
                aegon_session_destroy(s_plain);
                aegon_session_destroy(s_mtp);
            }
        }
    }

    // 4. Cross-check Vulkan MTP against CPU reference.
    check_vk_vs_cpu_reference(&format!("vk-{label}"), model_path, draft_dir, true, make_vk);
}

#[test]
fn draft_model_validation_errors_are_clear_and_never_crash() {
    let Some(guard) = CpuModelGuard::open(Q2B_MODEL, 4) else {
        return;
    };
    let s = guard.create_session(256, 0.0, 42, true, None);

    // 1. Missing directory -> ErrIo
    let missing = CString::new("/tmp/aegon_nonexistent_draft_dir_99999").unwrap();
    assert_eq!(
        unsafe { aegon_session_set_draft_model(s, missing.as_ptr()) },
        AegonStatus::ErrIo
    );
    assert!(!last_err().is_empty());

    // 2. Wrong architecture (Gemma 4 drafter on Qwen3.5 target) -> ErrFormat
    if Path::new(E2B_DRAFT).is_dir() {
        let wrong_arch = CString::new(E2B_DRAFT).unwrap();
        assert_eq!(
            unsafe { aegon_session_set_draft_model(s, wrong_arch.as_ptr()) },
            AegonStatus::ErrFormat
        );
        assert!(!last_err().is_empty());
    }

    // 3. Wrong size (Qwen3.5-4B drafter on Qwen3.5-2B target) -> ErrFormat
    if Path::new(Q4B_DRAFT).is_dir() {
        let wrong_size = CString::new(Q4B_DRAFT).unwrap();
        assert_eq!(
            unsafe { aegon_session_set_draft_model(s, wrong_size.as_ptr()) },
            AegonStatus::ErrFormat
        );
        assert!(last_err().contains("mismatch"), "expected mismatch error, got: {}", last_err());
    }

    // 4. Null/empty detach -> Ok
    assert_eq!(unsafe { aegon_session_set_draft_model(s, std::ptr::null()) }, AegonStatus::Ok);
    let empty = CString::new("").unwrap();
    assert_eq!(unsafe { aegon_session_set_draft_model(s, empty.as_ptr()) }, AegonStatus::Ok);

    // 5. Attaching mid-conversation (pos > 0) -> ErrInvalidArg
    let tok = [1i32];
    assert_eq!(unsafe { aegon_prefill(s, tok.as_ptr(), 1) }, AegonStatus::Ok);
    if Path::new(Q2B_DRAFT).is_dir() {
        let ok_dir = CString::new(Q2B_DRAFT).unwrap();
        assert_eq!(
            unsafe { aegon_session_set_draft_model(s, ok_dir.as_ptr()) },
            AegonStatus::ErrInvalidArg
        );
    }

    unsafe { aegon_session_destroy(s) };
}

#[test]
fn vulkan_and_hybrid_gemma4_e2b() {
    run_vulkan_and_hybrid_gemma4("E2B", E2B_MODEL, E2B_DRAFT);
}

#[test]
fn vulkan_and_hybrid_gemma4_e4b() {
    run_vulkan_and_hybrid_gemma4("E4B", E4B_MODEL, E4B_DRAFT);
}

#[test]
fn vulkan_and_hybrid_qwen35_2b() {
    run_vulkan_and_hybrid_qwen35("Q2B", Q2B_MODEL, Q2B_DRAFT);
}

#[test]
fn vulkan_and_hybrid_qwen35_4b() {
    run_vulkan_and_hybrid_qwen35("Q4B", Q4B_MODEL, Q4B_DRAFT);
}

#[test]
fn cpu_gemma4_e2b_spec_mtp_parity() {
    if !Path::new(E2B_DRAFT).is_dir() {
        eprintln!("[skip] missing drafter {E2B_DRAFT}");
        return;
    }
    let Some(guard) = CpuModelGuard::open(E2B_MODEL, 12) else {
        return;
    };
    run_parity_battery(
        "cpu-E2B",
        false,
        E2B_DRAFT,
        true,
        |temp, seed, spec, drf| guard.create_session(1024, temp, seed, spec, drf),
        |text, bos| guard.tokenize(text, bos),
    );
}

#[test]
fn cpu_gemma4_e4b_spec_mtp_parity() {
    if !Path::new(E4B_DRAFT).is_dir() {
        eprintln!("[skip] missing drafter {E4B_DRAFT}");
        return;
    }
    let Some(guard) = CpuModelGuard::open(E4B_MODEL, 12) else {
        return;
    };
    run_parity_battery(
        "cpu-E4B",
        false,
        E4B_DRAFT,
        false,
        |temp, seed, spec, drf| guard.create_session(1024, temp, seed, spec, drf),
        |text, bos| guard.tokenize(text, bos),
    );
}

#[test]
fn cpu_qwen35_2b_spec_mtp_parity() {
    if !Path::new(Q2B_DRAFT).is_dir() {
        eprintln!("[skip] missing drafter {Q2B_DRAFT}");
        return;
    }
    let Some(guard) = CpuModelGuard::open(Q2B_MODEL, 12) else {
        return;
    };
    run_parity_battery(
        "cpu-Q2B",
        true,
        Q2B_DRAFT,
        false,
        |temp, seed, spec, drf| guard.create_session(1024, temp, seed, spec, drf),
        |text, bos| guard.tokenize(text, bos),
    );
}

#[test]
fn cpu_qwen35_4b_spec_mtp_parity() {
    if !Path::new(Q4B_DRAFT).is_dir() {
        eprintln!("[skip] missing drafter {Q4B_DRAFT}");
        return;
    }
    let Some(guard) = CpuModelGuard::open(Q4B_MODEL, 12) else {
        return;
    };
    run_parity_battery(
        "cpu-Q4B",
        true,
        Q4B_DRAFT,
        false,
        |temp, seed, spec, drf| guard.create_session(1024, temp, seed, spec, drf),
        |text, bos| guard.tokenize(text, bos),
    );
}
