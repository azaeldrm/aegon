use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use aegon_core::chat::ChatTemplate;

use aegon::{
    AegonBackend, AegonEngineOpts, AegonImage, AegonSessionOpts, AegonSpecStats,
    AegonSpeculativeMode, AegonStats, AegonStatus, AegonVisionStats, aegon_engine_create,
    aegon_engine_destroy, aegon_generate, aegon_generate_multimodal, aegon_last_error,
    aegon_model_free, aegon_model_load, aegon_session_create, aegon_session_destroy,
    aegon_session_get_spec_stats, aegon_session_get_stats, aegon_session_get_vision_stats,
    aegon_session_max_context, aegon_session_set_draft_model, aegon_session_set_loops, parse_ppm,
    read_proc_self_memory_kib, session_prewarm_wait_pending, session_wait_prewarm,
};

unsafe extern "C" fn print_cb(
    _tok: i32,
    piece: *const c_char,
    len: usize,
    _ud: *mut c_void,
) -> c_int {
    let bytes = unsafe { std::slice::from_raw_parts(piece.cast::<u8>(), len) };
    let mut out = std::io::stdout();
    let _ = out.write_all(bytes);
    let _ = out.flush();
    0
}

fn last_err() -> String {
    let p = unsafe { aegon_last_error() };
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

struct CliArgs {
    model_path: String,
    prompt: String,
    backend: AegonBackend,
    dsp_dir: String,
    draft_model_dir: Option<String>,
    max_tokens: u32,
    max_ctx: u32,
    num_threads: u32,
    temp: f32,
    seed: u64,
    raw_prompt: bool,
    think: bool,
    followups: Vec<String>,
    extended_stats: bool,
    image_paths: Vec<String>,
    image_tokens: u32,
    loops: Option<u32>,
    share_attn_cache: bool,
    prewarm_wait: bool,
}

fn next_flag_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_cli_args(args: &[String]) -> Result<CliArgs, Box<dyn std::error::Error>> {
    if args.len() < 2 {
        return Err("missing model path".into());
    }
    let model_path = args[1].clone();
    let mut prompt = "What is the capital of France? Answer in one short sentence.".to_string();
    let mut backend = AegonBackend::Auto;
    let mut dsp_dir = "/data/local/tmp/aegon".to_string();
    let mut draft_model_dir: Option<String> = None;
    let mut max_tokens = 64u32;
    let mut max_ctx = 0u32;
    let mut num_threads = 0u32;
    let mut temp = 0.0f32;
    let mut seed = 42u64;
    let mut raw_prompt = false;
    let mut think = false;
    let mut followups: Vec<String> = Vec::new();
    let mut extended_stats = false;
    let mut image_paths: Vec<String> = Vec::new();
    let mut image_tokens = 0u32;
    let mut loops: Option<u32> = None;
    let mut share_attn_cache = false;
    let mut prewarm_wait = false;

    let mut i = 2usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--backend" => {
                backend = match next_flag_value(args, &mut i, flag)? {
                    "cpu" => AegonBackend::Cpu,
                    "hexagon" | "dsp" | "npu" => AegonBackend::Hexagon,
                    "vulkan" | "gpu" => AegonBackend::Vulkan,
                    _ => AegonBackend::Auto,
                };
            }
            "--dsp-dir" => {
                dsp_dir = next_flag_value(args, &mut i, flag)?.to_string();
            }
            "--draft-model" => {
                draft_model_dir = Some(next_flag_value(args, &mut i, flag)?.to_string());
            }
            "--max-tokens" => {
                max_tokens = next_flag_value(args, &mut i, flag)?.parse()?;
            }
            "--max-ctx" => {
                max_ctx = next_flag_value(args, &mut i, flag)?.parse()?;
            }
            "--threads" => {
                num_threads = next_flag_value(args, &mut i, flag)?.parse()?;
            }
            "--temp" => {
                temp = next_flag_value(args, &mut i, flag)?.parse()?;
            }
            "--seed" => {
                seed = next_flag_value(args, &mut i, flag)?.parse()?;
            }
            "--raw" => raw_prompt = true,
            "--think" => think = true,
            "--image" => {
                image_paths.push(next_flag_value(args, &mut i, flag)?.to_string());
            }
            "--image-tokens" => {
                image_tokens = next_flag_value(args, &mut i, flag)?.parse()?;
            }
            "--followup" => {
                followups.push(next_flag_value(args, &mut i, flag)?.to_string());
            }
            "--loops" => {
                loops = Some(next_flag_value(args, &mut i, flag)?.parse()?);
            }
            "--share-attn-cache" => share_attn_cache = true,
            "--prewarm-wait" => prewarm_wait = true,
            "--stats" => extended_stats = true,
            other => prompt = other.to_string(),
        }
        i += 1;
    }

    Ok(CliArgs {
        model_path,
        prompt,
        backend,
        dsp_dir,
        draft_model_dir,
        max_tokens,
        max_ctx,
        num_threads,
        temp,
        seed,
        raw_prompt,
        think,
        followups,
        extended_stats,
        image_paths,
        image_tokens,
        loops,
        share_attn_cache,
        prewarm_wait,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: aegon-cli <model> [prompt] [--backend auto|cpu|hexagon|vulkan] [--dsp-dir DIR] [--draft-model DIR] [--max-tokens N] [--max-ctx N] [--threads T] [--temp F] [--seed N] [--loops N] [--share-attn-cache] [--prewarm-wait] [--raw] [--think] [--stats] [--image FILE.ppm]... [--image-tokens N] [--followup TEXT]...");
        std::process::exit(1);
    }
    let CliArgs {
        model_path,
        mut prompt,
        backend,
        dsp_dir,
        draft_model_dir,
        max_tokens,
        max_ctx,
        num_threads,
        temp,
        seed,
        raw_prompt,
        think,
        followups,
        extended_stats,
        image_paths,
        image_tokens,
        loops,
        share_attn_cache,
        prewarm_wait,
    } = parse_cli_args(&args)?;

    let image_files = image_paths
        .iter()
        .map(|p| std::fs::read(p).map_err(|e| format!("read {p}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let images = image_files
        .iter()
        .zip(&image_paths)
        .map(|(bytes, p)| {
            let (width, height, rgb) = parse_ppm(bytes).map_err(|e| format!("{p}: {e}"))?;
            Ok(AegonImage { rgb: rgb.as_ptr(), width, height, stride: 0, max_tokens: image_tokens })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if !raw_prompt {
        prompt = aegon_core::vision::IMAGE_MARKER.repeat(images.len()) + &prompt;
    }

    let c_dsp = CString::new(dsp_dir)?;
    let c_path = CString::new(model_path.clone())?;

    let eng_opts = AegonEngineOpts {
        backend,
        num_threads,
        dsp_lib_dir: c_dsp.as_ptr(),
        vk_cache_path: std::ptr::null(),
        max_context_len: max_ctx,
        speculative_mode: AegonSpeculativeMode::Default as u32,
    };
    let mut engine = std::ptr::null_mut();
    let st = unsafe { aegon_engine_create(&eng_opts, &mut engine) };
    if st != AegonStatus::Ok {
        return Err(format!("aegon_engine_create failed: {}", last_err()).into());
    }

    let t_load = Instant::now();
    let mut model = std::ptr::null_mut();
    let st = unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) };
    if st != AegonStatus::Ok {
        unsafe { aegon_engine_destroy(engine) };
        return Err(format!("aegon_model_load failed: {}", last_err()).into());
    }
    eprintln!("Loaded {model_path} in {:.1} ms", t_load.elapsed().as_secs_f64() * 1e3);

    let sess_opts = AegonSessionOpts {
        max_context_len: if max_ctx > 0 { max_ctx } else { 8192 },
        temperature: temp,
        top_p: 0.95,
        top_k: 64,
        seed,
        speculative_mode: AegonSpeculativeMode::Default as u32,
    };
    let mut session = std::ptr::null_mut();
    let st = unsafe { aegon_session_create(model, &sess_opts, &mut session) };
    if st != AegonStatus::Ok {
        unsafe {
            aegon_model_free(model);
            aegon_engine_destroy(engine);
        }
        return Err(format!("aegon_session_create failed: {}", last_err()).into());
    }
    eprintln!(
        "Session context: {} tokens",
        unsafe { aegon_session_max_context(session) }
    );

    if let Some(k) = loops {
        let st = unsafe { aegon_session_set_loops(session, k, i32::from(share_attn_cache)) };
        if st != AegonStatus::Ok {
            let err = last_err();
            unsafe {
                aegon_session_destroy(session);
                aegon_model_free(model);
                aegon_engine_destroy(engine);
            }
            return Err(format!("aegon_session_set_loops failed: {err}").into());
        }
    }

    if let Some(ref ddir) = draft_model_dir {
        let t_draft_load = Instant::now();
        let c_ddir = CString::new(ddir.as_str())?;
        let st = unsafe { aegon_session_set_draft_model(session, c_ddir.as_ptr()) };
        if st != AegonStatus::Ok {
            let err = last_err();
            unsafe {
                aegon_session_destroy(session);
                aegon_model_free(model);
                aegon_engine_destroy(engine);
            }
            return Err(format!("aegon_session_set_draft_model failed: {err}").into());
        }
        eprintln!(
            "Loaded draft model {ddir} in {:.1} ms",
            t_draft_load.elapsed().as_secs_f64() * 1e3
        );
    }

    // SAFETY: `session` is a live session pointer created by `aegon_session_create`.
    let env_prewarm_wait = unsafe { session_prewarm_wait_pending(session) };
    if prewarm_wait || env_prewarm_wait {
        let t_pw = Instant::now();
        // SAFETY: `session` is a live session pointer created by `aegon_session_create`.
        if let Some(pw) = unsafe { session_wait_prewarm(session) }
            && (prewarm_wait || pw.status != aegon_core::moe_ram_tier::PrewarmStatus::Disabled)
        {
            eprintln!(
                "Prewarm wait: {:.1} ms (experts={}/{}, t1={}, t2={}, {:.1} MiB, active_ms={}, {:.1} MiB/s, status={})",
                t_pw.elapsed().as_secs_f64() * 1e3,
                pw.experts_prewarmed,
                pw.experts_total,
                pw.t1_experts,
                pw.t2_experts,
                pw.bytes_prewarmed as f64 / (1024.0 * 1024.0),
                pw.active_ms,
                pw.active_mb_per_s(),
                pw.status.as_str(),
            );
        }
    }

    let chat_tmpl = if raw_prompt {
        None
    } else {
        Some(ChatTemplate::from_path(Path::new(&model_path))?)
    };

    let full_prompt = match chat_tmpl {
        None => prompt.clone(),
        Some(tmpl) => tmpl.format_user_turn(&prompt, think),
    };

    let mut gen_err = false;
    let st = unsafe {
        aegon_generate_multimodal(
            session,
            full_prompt.as_ptr().cast(),
            full_prompt.len(),
            images.as_ptr(),
            images.len(),
            max_tokens,
            Some(print_cb),
            std::ptr::null_mut(),
        )
    };
    println!();
    if st != AegonStatus::Ok {
        eprintln!("Generation error: {}", last_err());
        gen_err = true;
    }
    if !gen_err {
        for (ti, f) in followups.iter().enumerate() {
            let turn = match chat_tmpl {
                None => f.clone(),
                Some(tmpl) => tmpl.format_followup_turn(f, think),
            };
            eprintln!("\n--- Turn {} ---", ti + 2);
            let st = unsafe {
                aegon_generate(session, turn.as_ptr().cast(), turn.len(), max_tokens, Some(print_cb), std::ptr::null_mut())
            };
            println!();
            if st != AegonStatus::Ok {
                eprintln!("Generation error (turn {}): {}", ti + 2, last_err());
                gen_err = true;
                break;
            }
        }
    }

    let mut stats = AegonStats {
        active_backend: AegonBackend::Auto,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
    };
    let mut spec_stats = AegonSpecStats::default();
    unsafe {
        aegon_session_get_stats(session, &mut stats);
        aegon_session_get_spec_stats(session, &mut spec_stats);
    }
    let mem_kib = read_proc_self_memory_kib();
    let net_tok_s = stats.decode_tokens as f64 / (stats.decode_ms / 1e3).max(1e-6);
    eprintln!(
        "\n--- Stats ({:?}, VTCM={:.1} MB) ---\n  Prefill: {} tokens in {:.1} ms ({:.2} tok/s)\n  Decode:  {} tokens in {:.1} ms ({:.2} tok/s)",
        stats.active_backend,
        stats.vtcm_bytes as f64 / (1024.0 * 1024.0),
        stats.prefill_tokens,
        stats.prefill_ms,
        stats.prefill_tokens as f64 / (stats.prefill_ms / 1e3).max(1e-6),
        stats.decode_tokens,
        stats.decode_ms,
        net_tok_s,
    );
    let total_spec_rounds = spec_stats.ngram_rounds + spec_stats.mtp_rounds;
    let total_steps = total_spec_rounds + spec_stats.plain_steps;
    if extended_stats || draft_model_dir.is_some() || total_spec_rounds > 0 {
        let total_accepted = spec_stats.ngram_accepted + spec_stats.mtp_accepted;
        let mean_acc_per_step = if total_steps > 0 {
            total_accepted as f64 / total_steps as f64
        } else {
            0.0
        };
        let mean_tok_per_step = if total_steps > 0 {
            stats.decode_tokens as f64 / total_steps as f64
        } else {
            0.0
        };
        eprintln!(
            "  Spec:    ngram={} rounds ({}/{} acc) | mtp={} rounds ({}/{} acc) | plain={} steps ({:.1} ms) | mean_acc={:.2}/step ({:.2} tok/step) | draft={:.1} ms verify={:.1} ms | net={:.2} tok/s",
            spec_stats.ngram_rounds,
            spec_stats.ngram_accepted,
            spec_stats.ngram_drafted,
            spec_stats.mtp_rounds,
            spec_stats.mtp_accepted,
            spec_stats.mtp_drafted,
            spec_stats.plain_steps,
            spec_stats.plain_ms,
            mean_acc_per_step,
            mean_tok_per_step,
            spec_stats.draft_ms,
            spec_stats.verify_ms,
            net_tok_s,
        );
    }
    if !images.is_empty() {
        let mut vs = AegonVisionStats { images: 0, image_tokens: 0, encode_ms: 0.0, load_ms: 0.0, encoder_backend: AegonBackend::Cpu };
        unsafe { aegon_session_get_vision_stats(session, &mut vs) };
        eprintln!(
            "  Vision:  {} image(s), {} tokens in {:.1} ms on {:?} (+ {:.1} ms to load the encoder)",
            vs.images, vs.image_tokens, vs.encode_ms, vs.encoder_backend, vs.load_ms
        );
    }
    if let Some(mem) = mem_kib {
        let hwm_mib = mem.vm_hwm_kib.map(|k| k as f64 / 1024.0);
        let rss_mib = mem.vm_rss_kib.map(|k| k as f64 / 1024.0);
        if extended_stats || hwm_mib.is_some() {
            match (hwm_mib, rss_mib) {
                (Some(hwm), Some(rss)) => {
                    eprintln!("  Memory:  Peak RSS (VmHWM) {:.1} MiB, Current RSS (VmRSS) {:.1} MiB", hwm, rss);
                }
                (Some(hwm), None) => {
                    eprintln!("  Memory:  Peak RSS (VmHWM) {:.1} MiB", hwm);
                }
                (None, Some(rss)) => {
                    eprintln!("  Memory:  Current RSS (VmRSS) {:.1} MiB", rss);
                }
                (None, None) => {}
            }
        }
    }

    unsafe {
        aegon_session_destroy(session);
        aegon_model_free(model);
        aegon_engine_destroy(engine);
    }
    if gen_err {
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailing_value_flags_return_error_instead_of_panicking() {
        let value_flags = [
            "--backend",
            "--dsp-dir",
            "--draft-model",
            "--max-tokens",
            "--max-ctx",
            "--threads",
            "--temp",
            "--seed",
            "--image",
            "--image-tokens",
            "--followup",
            "--loops",
        ];
        for flag in value_flags {
            let args = vec![
                "aegon-cli".to_string(),
                "model.aegon".to_string(),
                flag.to_string(),
            ];
            let err = match parse_cli_args(&args) {
                Ok(_) => panic!("expected error for trailing {flag}"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains(flag) && err.contains("requires a value"),
                "unexpected error for {flag}: {err}"
            );
        }
    }

    #[test]
    fn parse_prewarm_wait_flag() {
        let base = vec!["aegon-cli".to_string(), "model.aegon".to_string()];
        assert!(!parse_cli_args(&base).unwrap().prewarm_wait);

        let with_flag = vec![
            "aegon-cli".to_string(),
            "model.aegon".to_string(),
            "--prewarm-wait".to_string(),
            "hello".to_string(),
        ];
        let parsed = parse_cli_args(&with_flag).unwrap();
        assert!(parsed.prewarm_wait);
        assert_eq!(parsed.prompt, "hello");
    }
}
