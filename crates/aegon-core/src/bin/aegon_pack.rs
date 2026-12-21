//! `aegon-pack`: Streaming Safetensors or GGUF -> `.aegon` v1 quantizer, packer & 4 KiB repacker CLI.
//! Usage:
//!   aegon-pack [--profile <q4|q3_m|q3_s|q2_m|bf16>] [--moe-g64] [--mse] [--legacy-expert-layout] [--mmproj <vision.gguf>] <hf_model_dir | model.gguf> <output.aegon>
//!   aegon-pack repack [--no-verify] <input.aegon> <output.aegon>

use std::path::PathBuf;

use aegon_core::pack::{
    DEFAULT_HADAMARD_BLOCK, PackOptions, PackProfile, pack_file_with_vision, repack_aegon_align_4k,
};

const USAGE: &str = "\
Usage:
  aegon-pack [--profile <q4|q3_m|q3_s|q2_m|bf16>] [--moe-g64] [--mse] [--legacy-expert-layout] [--mmproj <vision.gguf>] <hf_model_dir | model.gguf> <output.aegon>
  aegon-pack repack [--no-verify] <input.aegon> <output.aegon>";

enum CliCmd {
    Pack {
        src_path: PathBuf,
        mmproj: Option<PathBuf>,
        out_path: PathBuf,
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
    let mut explicit_mse = false;
    let mut explicit_moe_g64 = false;
    let mut align_experts_4k = true;
    let mut mmproj: Option<PathBuf> = None;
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
        } else if a == "--legacy-expert-layout" {
            align_experts_4k = false;
        } else if a == "--align-experts-4k" {
            align_experts_4k = true;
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
        align_experts_4k,
        verbose_stderr: true,
    };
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
