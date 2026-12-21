//! `aegon-pack`: Streaming Safetensors or GGUF -> `.aegon` v1 quantizer & packer CLI.
//! Usage: aegon-pack [--profile <q4|q3_m|q3_s|q2_m>] [--hadamard-block <64|128>] [--moe-g64] [--mse] [--mmproj <vision.gguf>] [--calib <dir>] [--calib-report <file>] [--calib-holdout | --calib-all-tokens] [--moe-mixed <budget>] [--moe-mixed-alpha <0..1>] [--moe-mixed-layer-norm] [--moe-mixed-pin-super <N>] <hf_model_dir | model.gguf> <output.aegon>

use std::path::PathBuf;

use aegon_core::gptq::{DEFAULT_MOE_MIXED_ALPHA, DEFAULT_MOE_MIXED_PIN_SUPER};
use aegon_core::pack::{
    DEFAULT_HADAMARD_BLOCK, PackOptions, PackProfile, pack_file_with_vision, parse_hadamard_block,
};

const USAGE: &str = "Usage: aegon-pack [--profile <q4|q3_m|q3_s|q2_m>] [--hadamard-block <64|128>] [--moe-g64] [--mse] [--mmproj <vision.gguf>] [--calib <dir>] [--calib-report <file>] [--calib-holdout | --calib-all-tokens] [--moe-mixed <budget>] [--moe-mixed-alpha <0..1>] [--moe-mixed-layer-norm] [--moe-mixed-pin-super <N>] <hf_model_dir | model.gguf> <output.aegon>";

fn parse_cli() -> Result<(PathBuf, Option<PathBuf>, PathBuf, PackOptions), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut profile = PackProfile::Q4;
    let mut explicit_mse = false;
    let mut explicit_moe_g64 = false;
    let mut had_log2 = DEFAULT_HADAMARD_BLOCK.trailing_zeros(); // 6 (B=64)
    let mut mmproj: Option<PathBuf> = None;
    let mut calib_dir: Option<PathBuf> = None;
    let mut calib_report: Option<PathBuf> = None;
    let mut calib_holdout: Option<bool> = None;
    let mut moe_mixed_budget: Option<f64> = None;
    let mut moe_mixed_alpha: Option<f64> = None;
    let mut moe_mixed_layer_norm = false;
    let mut moe_mixed_pin_super: Option<usize> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--profile" {
            i += 1;
            if i >= args.len() {
                return Err("--profile requires a value (q4 | q3_m | q3_s | q2_m)".into());
            }
            profile = PackProfile::from_str(&args[i])?;
        } else if let Some(val) = a.strip_prefix("--profile=") {
            profile = PackProfile::from_str(val)?;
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
        } else if a == "--moe-g64" {
            explicit_moe_g64 = true;
        } else if a == "--mse" {
            explicit_mse = true;
        } else if a == "-h" || a == "--help" {
            return Err(USAGE.into());
        } else if a.starts_with('-') {
            return Err(format!("unknown option '{a}'"));
        } else {
            positional.push(args[i].clone());
        }
        i += 1;
    }
    if positional.len() != 2 {
        return Err(USAGE.into());
    }
    if calib_dir.is_none() && (calib_report.is_some() || calib_holdout.is_some()) {
        return Err("--calib-report and --calib-holdout/--calib-all-tokens require --calib".into());
    }
    if moe_mixed_budget.is_none()
        && (moe_mixed_alpha.is_some() || moe_mixed_layer_norm || moe_mixed_pin_super.is_some())
    {
        return Err(
            "--moe-mixed-alpha, --moe-mixed-layer-norm, and --moe-mixed-pin-super require --moe-mixed"
                .into(),
        );
    }
    if let Some(b) = moe_mixed_budget {
        if calib_dir.is_none() {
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
        mse_q4: explicit_mse || profile != PackProfile::Q4,
        moe_q2_g64: explicit_moe_g64 || matches!(profile, PackProfile::Q3M | PackProfile::Q3S),
        had_log2,
        verbose_stderr: true,
        calib_dir,
        calib_report,
        calib_holdout,
        moe_mixed_budget,
        moe_mixed_alpha: alpha,
        moe_mixed_layer_norm,
        moe_mixed_pin_super: moe_mixed_pin_super.unwrap_or(DEFAULT_MOE_MIXED_PIN_SUPER),
    };
    Ok((PathBuf::from(&positional[0]), mmproj, PathBuf::from(&positional[1]), opts))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (src_path, mmproj, out_path, opts) = match parse_cli() {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };
    pack_file_with_vision(&src_path, mmproj.as_deref(), &out_path, &opts, &mut |_| true)?;
    Ok(())
}
