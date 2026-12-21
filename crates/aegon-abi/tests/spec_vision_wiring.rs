//! Drafting in a conversation that has an image, checked token for token against plain decoding
//! through the C API on the CPU and Vulkan backends.
//!
//! Qwen3.5 text after an image sits at a smaller rotary position than its KV slot, so a draft
//! check that uses the slot as the position passes every text-only test and fails here.
//!
//! Skips when a packed vision model, its draft model or a Vulkan device is absent.

use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;

use aegon::{
    AegonBackend, AegonEngineOpts, AegonImage, AegonSession, AegonSessionOpts, AegonSpecStats,
    AegonStatus, SpecTestHooks, aegon_engine_create, aegon_engine_destroy,
    aegon_generate_multimodal, aegon_model_free, aegon_model_load, aegon_session_create,
    aegon_session_destroy, aegon_session_get_spec_stats, aegon_session_set_draft_model,
    session_set_spec_test_hooks, session_set_speculative_enabled,
};
use aegon_core::vision::IMAGE_MARKER;

const PACKED: &str = "/srv/code/aegon/.local/missions/vision/models/packed";
const DRAFTS: &str = "/srv/code/aegon/.local/models/mtp";
const SIDE: u32 = 224;

unsafe extern "C" fn push_token(tok: i32, _: *const c_char, _: usize, ud: *mut c_void) -> c_int {
    unsafe { &mut *(ud as *mut Vec<i32>) }.push(tok);
    0
}

fn generate(s: *mut AegonSession, prompt: &str, images: &[AegonImage], max_new: u32) -> Vec<i32> {
    let mut out: Vec<i32> = Vec::new();
    let st = unsafe {
        aegon_generate_multimodal(
            s,
            prompt.as_ptr().cast(),
            prompt.len(),
            images.as_ptr(),
            images.len(),
            max_new,
            Some(push_token),
            (&mut out as *mut Vec<i32>).cast(),
        )
    };
    assert_eq!(st, AegonStatus::Ok);
    out
}

fn run(model: &str, draft: &str, backend: AegonBackend) {
    let (model, draft) = (format!("{PACKED}/{model}"), format!("{DRAFTS}/{draft}"));
    if !Path::new(&model).is_file() || !Path::new(&draft).is_dir() {
        eprintln!("[skip] missing {model} or {draft}");
        return;
    }
    let is_qwen = model.contains("Qwen");
    let opts = AegonEngineOpts {
        backend,
        num_threads: 8,
        dsp_lib_dir: std::ptr::null(),
        vk_cache_path: std::ptr::null(),
        max_context_len: 0,
        speculative_mode: 0,
    };
    let mut engine = std::ptr::null_mut();
    if unsafe { aegon_engine_create(&opts, &mut engine) } != AegonStatus::Ok {
        eprintln!("[skip] no {backend:?} engine");
        return;
    }
    let path = CString::new(model.as_str()).unwrap();
    let mut loaded = std::ptr::null_mut();
    if unsafe { aegon_model_load(engine, path.as_ptr(), &mut loaded) } != AegonStatus::Ok {
        eprintln!("[skip] {model} does not load on {backend:?}");
        unsafe { aegon_engine_destroy(engine) };
        return;
    }

    let rgb: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|i| {
            let (x, y) = (i % SIDE, i / SIDE);
            let inside = x.abs_diff(112).pow(2) + y.abs_diff(112).pow(2) < 70 * 70;
            if inside { [220, 30, 30] } else { [(x / 2) as u8, 120, (y / 2) as u8] }
        })
        .collect();
    let image = AegonImage { rgb: rgb.as_ptr(), width: SIDE, height: SIDE, stride: 0, max_tokens: 70 };
    let (open, close) = if is_qwen {
        ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
    } else {
        ("<|turn>user\n", "<turn|>\n<|turn>model\n")
    };
    let end = if is_qwen { "<|im_end|>\n" } else { "<turn|>\n" };
    let turn1 = format!("{open}Read this first.{IMAGE_MARKER}Describe the picture and its colours in detail.{close}");
    let turn2 = format!("{end}{open}Now write two sentences about why circles are used in signs.{close}");
    let turn3 = format!("{end}{open}{IMAGE_MARKER}Is this the same picture?{close}");

    let converse = |drafting: bool| {
        let opts = AegonSessionOpts {
            max_context_len: 1024,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 64,
            seed: 1,
            speculative_mode: 0,
        };
        let mut s = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_session_create(loaded, &opts, &mut s) }, AegonStatus::Ok);
        unsafe { session_set_speculative_enabled(s, drafting) };
        if drafting {
            let dir = CString::new(draft.as_str()).unwrap();
            assert_eq!(unsafe { aegon_session_set_draft_model(s, dir.as_ptr()) }, AegonStatus::Ok);
            unsafe {
                session_set_spec_test_hooks(
                    s,
                    Some(SpecTestHooks {
                        forced_k_pattern: vec![3, 2, 3, 1, 0, 3],
                        disable_ngram: true,
                        corrupt_pos_pattern: vec![None, Some(1), None, Some(0), None, Some(2)],
                    }),
                )
            };
        }
        let out = [
            generate(s, &turn1, &[image], 40),
            generate(s, &turn2, &[], 40),
            generate(s, &turn3, &[image], 16),
        ];
        let mut stats = AegonSpecStats::default();
        unsafe {
            aegon_session_get_spec_stats(s, &mut stats);
            aegon_session_destroy(s);
        }
        (out, stats)
    };
    let (plain, _) = converse(false);
    let (drafted, stats) = converse(true);
    unsafe {
        aegon_model_free(loaded);
        aegon_engine_destroy(engine);
    }
    eprintln!("[{model} {backend:?}] mtp {}/{} in {} rounds", stats.mtp_accepted, stats.mtp_drafted, stats.mtp_rounds);
    assert_eq!(drafted, plain, "drafting changed the answer after an image");
    assert!(stats.mtp_accepted > 0, "no draft was ever accepted after an image");
}

#[test]
fn qwen35_2b_image_chat_drafting_is_exact_on_cpu() {
    run("Qwen3.5-2B-vision.aegon", "Qwen3.5-2B-mtp", AegonBackend::Cpu);
}

#[test]
fn qwen35_2b_image_chat_drafting_is_exact_on_vulkan() {
    run("Qwen3.5-2B-vision.aegon", "Qwen3.5-2B-mtp", AegonBackend::Vulkan);
}

#[test]
fn gemma4_e2b_image_chat_drafting_is_exact_on_cpu() {
    run("gemma-4-E2B-vision.aegon", "gemma-4-E2B-it-assistant", AegonBackend::Cpu);
}

#[test]
fn gemma4_e2b_image_chat_drafting_is_exact_on_vulkan() {
    run("gemma-4-E2B-vision.aegon", "gemma-4-E2B-it-assistant", AegonBackend::Vulkan);
}
