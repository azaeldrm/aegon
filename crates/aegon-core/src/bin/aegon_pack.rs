//! `aegon-pack`: Streaming Safetensors or GGUF -> `.aegon` v1 quantizer & packer CLI.
//! Usage: aegon-pack [--profile <q4|q3_m|q3_s|bf16>] [--moe-g64] [--mse] [--mmproj <vision.gguf>] <hf_model_dir | model.gguf> <output.aegon>

use std::path::PathBuf;

use aegon_core::pack::{DEFAULT_HADAMARD_BLOCK, PackOptions, PackProfile, pack_file_with_vision};

const USAGE: &str = "Usage: aegon-pack [--profile <q4|q3_m|q3_s|q2_m|bf16>] [--moe-g64] [--mse] [--mmproj <vision.gguf>] <hf_model_dir | model.gguf> <output.aegon>";

fn parse_cli_profile(val: &str) -> Result<PackProfile, String> {
    match val {
        "q4" => Ok(PackProfile::Q4),
        "q3_m" | "q3m" => Ok(PackProfile::Q3M),
        "q3_s" | "q3s" => Ok(PackProfile::Q3S),
        "q2_m" | "q2m" => Ok(PackProfile::Q2M),
        "bf16" => Ok(PackProfile::Bf16),
        other => Err(format!("unknown --profile '{other}' (expected q4, q3_m, q3_s, q2_m, or bf16)")),
    }
}

fn parse_cli() -> Result<(PathBuf, Option<PathBuf>, PathBuf, PackOptions), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut profile = PackProfile::Q4;
    let mut explicit_mse = false;
    let mut explicit_moe_g64 = false;
    let mut mmproj: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--profile" {
            i += 1;
            if i >= args.len() {
                return Err("--profile requires a value (q4 | q3_m | q3_s | bf16)".into());
            }
            profile = parse_cli_profile(&args[i])?;
        } else if let Some(val) = a.strip_prefix("--profile=") {
            profile = parse_cli_profile(val)?;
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
    let opts = PackOptions {
        profile,
        mse_q4: explicit_mse || !matches!(profile, PackProfile::Q4 | PackProfile::Bf16),
        moe_q2_g64: explicit_moe_g64 || matches!(profile, PackProfile::Q3M | PackProfile::Q3S),
        had_log2: if profile == PackProfile::Q2M {
            DEFAULT_HADAMARD_BLOCK.trailing_zeros()
        } else {
            0
        },
        verbose_stderr: true,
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
