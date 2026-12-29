use std::path::PathBuf;

use aegon_core::gptq::{DEFAULT_MOE_MIXED_ALPHA, DEFAULT_MOE_MIXED_PIN_SUPER};
use aegon_core::pack::{
    DEFAULT_HADAMARD_BLOCK, EngramDType, PackOptions, PackProfile, estimate_pack_plan,
    pack_file_with_vision, parse_hadamard_block, parse_trunk_hadamard_block,
    repack_aegon_align_4k,
};

const USAGE: &str = "\
Usage:
  aegon-pack [--profile <q4|q3_m|q3_s|q2_m|bf16>] [--engram-dtype <q4|q8|bf16>] [--hadamard-block <64|128>] [--moe-g64] [--mse] [--legacy-expert-layout] [--mmproj <vision.gguf>] [--calib <dir>] [--calib-report <file>] [--calib-holdout | --calib-all-tokens] [--moe-mixed <budget>] [--moe-mixed-alpha <0..1>] [--moe-mixed-layer-norm | --moe-mixed-per-layer] [--moe-mixed-pin-super <N>] [--moe-mixed-pin-edge-layers <N>] [--trunk-gptq] [--trunk-hadamard-block <0|64|128>] [--copy-experts-from <existing.aegon>] [--dry-run] <hf_model_dir | model.gguf> [output.aegon]
  aegon-pack repack [--no-verify] <input.aegon> <output.aegon>
  Note: --trunk-gptq calibrates Q4_G32 trunk matrices only (--profile q4 on dense models; non-bf16 on MoE).";

enum CliCmd {
    Pack {
        src_path: PathBuf,
        mmproj: Option<PathBuf>,
        out_path: PathBuf,
        opts: PackOptions,
    },
    DryRun {
        src_path: PathBuf,
        opts: PackOptions,
    },
    Repack {
        src_path: PathBuf,
        out_path: PathBuf,
        verify: bool,
    },
}

fn parse_cli_profile(val: &str) -> Result<PackProfile, String> {
    match val {
        "q4" => Ok(PackProfile::Q4),
        "q3_m" | "q3m" => Ok(PackProfile::Q3M),
        "q3_s" | "q3s" => Ok(PackProfile::Q3S),
        "q2_m" | "q2m" => Ok(PackProfile::Q2M),
        "bf16" => Ok(PackProfile::Bf16),
        other => Err(format!(
            "unknown --profile '{other}' (expected q4, q3_m, q3_s, q2_m, or bf16)"
        )),
    }
}

fn parse_cli() -> Result<CliCmd, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("repack")
        || args.first().map(String::as_str) == Some("--repack")
    {
        let mut verify = true;
        let mut positional = Vec::new();
        for a in args.iter().skip(1) {
            match a.as_str() {
                "--no-verify" => verify = false,
                "-h" | "--help" => return Err(USAGE.into()),
                s if s.starts_with('-') => return Err(format!("unknown repack option '{s}'")),
                _ => positional.push(a.clone()),
            }
        }
        if positional.len() != 2 {
            return Err(USAGE.into());
        }
        return Ok(CliCmd::Repack {
            src_path: PathBuf::from(&positional[0]),
            out_path: PathBuf::from(&positional[1]),
            verify,
        });
    }

    let mut profile = PackProfile::Q4;
    let mut engram_dtype = EngramDType::Q4;
    let mut explicit_mse = false;
    let mut explicit_moe_g64 = false;
    let mut had_log2 = DEFAULT_HADAMARD_BLOCK.trailing_zeros();
    let mut align_experts_4k = true;
    let mut dry_run = false;
    let mut mmproj: Option<PathBuf> = None;
    let mut calib_dir: Option<PathBuf> = None;
    let mut calib_report: Option<PathBuf> = None;
    let mut calib_holdout: Option<bool> = None;
    let mut moe_mixed_budget: Option<f64> = None;
    let mut moe_mixed_alpha: Option<f64> = None;
    let mut moe_mixed_layer_norm = false;
    let mut moe_mixed_per_layer = false;
    let mut moe_mixed_pin_super: Option<usize> = None;
    let mut moe_mixed_pin_edge_layers: Option<usize> = None;
    let mut trunk_gptq = false;
    let mut trunk_had_log2: u32 = 0;
    let mut explicit_trunk_had = false;
    let mut copy_experts_from: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--profile" {
            i += 1;
            if i >= args.len() {
                return Err("--profile requires a value (q4 | q3_m | q3_s | q2_m | bf16)".into());
            }
            profile = parse_cli_profile(&args[i])?;
        } else if let Some(val) = a.strip_prefix("--profile=") {
            profile = parse_cli_profile(val)?;
        } else if a == "--engram-dtype" {
            i += 1;
            if i >= args.len() {
                return Err("--engram-dtype requires a value (q4 | q8 | bf16)".into());
            }
            engram_dtype = EngramDType::parse(&args[i])?;
        } else if let Some(val) = a.strip_prefix("--engram-dtype=") {
            engram_dtype = EngramDType::parse(val)?;
        } else if a == "--hadamard-block" {
            i += 1;
            if i >= args.len() {
                return Err("--hadamard-block requires a value (64 | 128)".into());
            }
            had_log2 = parse_hadamard_block(&args[i])?;
        } else if let Some(val) = a.strip_prefix("--hadamard-block=") {
            had_log2 = parse_hadamard_block(val)?;
        } else if a == "--mmproj" {
            i += 1;
            if i >= args.len() || args[i].is_empty() {
                return Err("--mmproj requires a path to a vision GGUF".into());
            }
            mmproj = Some(PathBuf::from(&args[i]));
        } else if let Some(val) = a.strip_prefix("--mmproj=") {
            if val.is_empty() {
                return Err("--mmproj requires a path to a vision GGUF".into());
            }
            mmproj = Some(PathBuf::from(val));
        } else if a == "--calib" {
            i += 1;
            if i >= args.len() || args[i].is_empty() {
                return Err("--calib requires a calibration directory path".into());
            }
            calib_dir = Some(PathBuf::from(&args[i]));
        } else if let Some(val) = a.strip_prefix("--calib=") {
            if val.is_empty() {
                return Err("--calib requires a calibration directory path".into());
            }
            calib_dir = Some(PathBuf::from(val));
        } else if a == "--calib-report" {
            i += 1;
            if i >= args.len() || args[i].is_empty() {
                return Err("--calib-report requires an output JSON file path".into());
            }
            calib_report = Some(PathBuf::from(&args[i]));
        } else if let Some(val) = a.strip_prefix("--calib-report=") {
            if val.is_empty() {
                return Err("--calib-report requires an output JSON file path".into());
            }
            calib_report = Some(PathBuf::from(val));
        } else if a == "--calib-holdout" {
            if calib_holdout == Some(false) {
                return Err("--calib-holdout and --calib-all-tokens are mutually exclusive".into());
            }
            calib_holdout = Some(true);
        } else if a == "--calib-all-tokens" {
            if calib_holdout == Some(true) {
                return Err("--calib-holdout and --calib-all-tokens are mutually exclusive".into());
            }
            calib_holdout = Some(false);
        } else if a == "--moe-mixed" {
            i += 1;
            if i >= args.len() {
                return Err("--moe-mixed requires a positive budget multiplier (e.g. 1.00)".into());
            }
            let v = args[i]
                .parse::<f64>()
                .map_err(|_| format!("invalid --moe-mixed budget '{}'", args[i]))?;
            moe_mixed_budget = Some(v);
        } else if let Some(val) = a.strip_prefix("--moe-mixed=") {
            let v = val
                .parse::<f64>()
                .map_err(|_| format!("invalid --moe-mixed budget '{val}'"))?;
            moe_mixed_budget = Some(v);
        } else if a == "--moe-mixed-alpha" {
            i += 1;
            if i >= args.len() {
                return Err("--moe-mixed-alpha requires a value in [0.0, 1.0]".into());
            }
            let v = args[i]
                .parse::<f64>()
                .map_err(|_| format!("invalid --moe-mixed-alpha '{}'", args[i]))?;
            moe_mixed_alpha = Some(v);
        } else if let Some(val) = a.strip_prefix("--moe-mixed-alpha=") {
            let v = val
                .parse::<f64>()
                .map_err(|_| format!("invalid --moe-mixed-alpha '{val}'"))?;
            moe_mixed_alpha = Some(v);
        } else if a == "--moe-mixed-layer-norm" {
            moe_mixed_layer_norm = true;
        } else if a == "--moe-mixed-per-layer" {
            moe_mixed_per_layer = true;
        } else if a == "--moe-mixed-pin-super" {
            i += 1;
            if i >= args.len() {
                return Err("--moe-mixed-pin-super requires a non-negative integer".into());
            }
            let v = args[i]
                .parse::<usize>()
                .map_err(|_| format!("invalid --moe-mixed-pin-super '{}'", args[i]))?;
            moe_mixed_pin_super = Some(v);
        } else if let Some(val) = a.strip_prefix("--moe-mixed-pin-super=") {
            let v = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --moe-mixed-pin-super '{val}'"))?;
            moe_mixed_pin_super = Some(v);
        } else if a == "--moe-mixed-pin-edge-layers" {
            i += 1;
            if i >= args.len() {
                return Err("--moe-mixed-pin-edge-layers requires a non-negative integer".into());
            }
            let v = args[i]
                .parse::<usize>()
                .map_err(|_| format!("invalid --moe-mixed-pin-edge-layers '{}'", args[i]))?;
            moe_mixed_pin_edge_layers = Some(v);
        } else if let Some(val) = a.strip_prefix("--moe-mixed-pin-edge-layers=") {
            let v = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --moe-mixed-pin-edge-layers '{val}'"))?;
            moe_mixed_pin_edge_layers = Some(v);
        } else if a == "--trunk-gptq" {
            trunk_gptq = true;
        } else if a == "--trunk-hadamard-block" {
            i += 1;
            if i >= args.len() {
                return Err("--trunk-hadamard-block requires a value (0 | none | 64 | 128)".into());
            }
            trunk_had_log2 = parse_trunk_hadamard_block(&args[i])?;
            explicit_trunk_had = true;
        } else if let Some(val) = a.strip_prefix("--trunk-hadamard-block=") {
            trunk_had_log2 = parse_trunk_hadamard_block(val)?;
            explicit_trunk_had = true;
        } else if a == "--copy-experts-from" {
            i += 1;
            if i >= args.len() || args[i].is_empty() {
                return Err("--copy-experts-from requires an existing .aegon path".into());
            }
            copy_experts_from = Some(PathBuf::from(&args[i]));
        } else if let Some(val) = a.strip_prefix("--copy-experts-from=") {
            if val.is_empty() {
                return Err("--copy-experts-from requires an existing .aegon path".into());
            }
            copy_experts_from = Some(PathBuf::from(val));
        } else if a == "--moe-g64" {
            explicit_moe_g64 = true;
        } else if a == "--mse" {
            explicit_mse = true;
        } else if a == "--legacy-expert-layout" {
            align_experts_4k = false;
        } else if a == "--align-experts-4k" {
            align_experts_4k = true;
        } else if a == "--dry-run" {
            dry_run = true;
        } else if a == "-h" || a == "--help" {
            return Err(USAGE.into());
        } else if a.starts_with('-') {
            return Err(format!("unknown option '{a}'"));
        } else {
            positional.push(args[i].clone());
        }
        i += 1;
    }
    if dry_run {
        if positional.is_empty() || positional.len() > 2 {
            return Err(USAGE.into());
        }
    } else if positional.len() != 2 {
        return Err(USAGE.into());
    }
    if calib_dir.is_none() && (calib_report.is_some() || calib_holdout.is_some()) {
        return Err("--calib-report and --calib-holdout/--calib-all-tokens require --calib".into());
    }
    if explicit_trunk_had && !trunk_gptq {
        return Err("--trunk-hadamard-block requires --trunk-gptq".into());
    }
    if trunk_gptq && profile == PackProfile::Bf16 {
        return Err("--trunk-gptq cannot be combined with --profile bf16".into());
    }
    if trunk_gptq && calib_dir.is_none() && !dry_run {
        return Err("--trunk-gptq requires --calib <dir> containing trunk_hess/".into());
    }
    if copy_experts_from.is_some() && moe_mixed_budget.is_some() {
        return Err("--copy-experts-from cannot be combined with --moe-mixed".into());
    }
    if moe_mixed_budget.is_none()
        && (moe_mixed_alpha.is_some()
            || moe_mixed_layer_norm
            || moe_mixed_per_layer
            || moe_mixed_pin_super.is_some()
            || moe_mixed_pin_edge_layers.is_some())
    {
        return Err(
            "--moe-mixed-alpha, --moe-mixed-layer-norm, --moe-mixed-per-layer, --moe-mixed-pin-super, and --moe-mixed-pin-edge-layers require --moe-mixed"
                .into(),
        );
    }
    if moe_mixed_per_layer && moe_mixed_layer_norm {
        return Err(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-layer-norm".into(),
        );
    }
    if moe_mixed_per_layer && moe_mixed_pin_edge_layers.unwrap_or(0) > 0 {
        return Err(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-pin-edge-layers".into(),
        );
    }
    if let Some(b) = moe_mixed_budget {
        if calib_dir.is_none() && !dry_run {
            return Err("--moe-mixed requires --calib".into());
        }
        if !b.is_finite() || b <= 0.0 {
            return Err(format!("invalid --moe-mixed budget {b} (must be finite and > 0)"));
        }
    }
    let alpha = moe_mixed_alpha.unwrap_or(DEFAULT_MOE_MIXED_ALPHA);
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(format!(
            "invalid --moe-mixed-alpha {alpha} (must be in [0.0, 1.0])"
        ));
    }
    let opts = PackOptions {
        profile,
        mse_q4: explicit_mse || profile != PackProfile::Bf16,
        moe_q2_g64: explicit_moe_g64 || matches!(profile, PackProfile::Q3M | PackProfile::Q3S),
        engram_dtype,
        had_log2: if profile == PackProfile::Q2M {
            had_log2
        } else {
            0
        },
        align_experts_4k,
        verbose_stderr: true,
        calib_dir,
        calib_report,
        calib_holdout,
        moe_mixed_budget,
        moe_mixed_alpha: alpha,
        moe_mixed_layer_norm,
        moe_mixed_per_layer,
        moe_mixed_pin_super: moe_mixed_pin_super.unwrap_or(DEFAULT_MOE_MIXED_PIN_SUPER),
        moe_mixed_pin_edge_layers: moe_mixed_pin_edge_layers.unwrap_or(0),
        trunk_gptq,
        trunk_had_log2,
        copy_experts_from,
    };
    if dry_run {
        return Ok(CliCmd::DryRun {
            src_path: PathBuf::from(&positional[0]),
            opts,
        });
    }
    Ok(CliCmd::Pack {
        src_path: PathBuf::from(&positional[0]),
        mmproj,
        out_path: PathBuf::from(&positional[1]),
        opts,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match parse_cli() {
        Ok(CliCmd::Pack {
            src_path,
            mmproj,
            out_path,
            opts,
        }) => {
            pack_file_with_vision(&src_path, mmproj.as_deref(), &out_path, &opts, &mut |_| true)?;
        }
        Ok(CliCmd::DryRun { src_path, opts }) => {
            let est = estimate_pack_plan(&src_path, &opts)?;
            eprintln!(
                "DRY RUN: {} (arch={:?}, arch_id={:?}, profile={}, engram_dtype={}, align_4k={}, moe_g64={}, had_block={})",
                src_path.display(),
                est.arch,
                est.arch_id,
                opts.profile.as_str(),
                opts.engram_dtype.as_str(),
                opts.align_experts_4k,
                opts.moe_q2_g64,
                if opts.effective_had_log2() > 0 { 1usize << opts.effective_had_log2() } else { 0 }
            );
            eprintln!(
                "  config_json: {} B, tokenizer: {:.2} MB ({} B), planned_tensors: {}, est_payload: {:.2} GB ({} B)",
                est.config_bytes.len(),
                est.tokenizer_bytes as f64 / (1024.0 * 1024.0),
                est.tokenizer_bytes,
                est.planned_tensor_count,
                est.estimated_payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                est.estimated_payload_bytes
            );
            if let Some(sk) = est.skipped {
                eprintln!(
                    "  skipped: vision={}, mtp={}, indexer={}, ple_meta={}",
                    sk.vision_tensors, sk.mtp_tensors, sk.indexer_tensors, sk.ple_meta_tensors
                );
            }
        }
        Ok(CliCmd::Repack {
            src_path,
            out_path,
            verify,
        }) => {
            repack_aegon_align_4k(&src_path, &out_path, verify, true)?;
        }
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    }
    Ok(())
}
