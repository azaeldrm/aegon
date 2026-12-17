//! `aegon-pack`: Streaming Safetensors or GGUF -> `.aegon` v1 quantizer & packer CLI.
//! Usage: aegon-pack [--profile <q4|q3_m|q3_s>] [--mse] <hf_model_dir | model.gguf> <output.aegon>

use std::path::PathBuf;

use aegon_core::pack::{PackOptions, PackProfile, pack_file};

fn parse_cli() -> Result<(PathBuf, PathBuf, PackOptions), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut profile = PackProfile::Q4;
    let mut explicit_mse = false;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--profile" {
            i += 1;
            if i >= args.len() {
                return Err("--profile requires a value (q4 | q3_m | q3_s)".into());
            }
            profile = PackProfile::from_str(&args[i])?;
        } else if let Some(val) = a.strip_prefix("--profile=") {
            profile = PackProfile::from_str(val)?;
        } else if a == "--mse" {
            explicit_mse = true;
        } else if a == "-h" || a == "--help" {
            return Err(
                "Usage: aegon-pack [--profile <q4|q3_m|q3_s>] [--mse] <hf_model_dir | model.gguf> <output.aegon>"
                    .into(),
            );
        } else if a.starts_with('-') {
            return Err(format!("unknown option '{a}'"));
        } else {
            positional.push(args[i].clone());
        }
        i += 1;
    }
    if positional.len() != 2 {
        return Err(
            "Usage: aegon-pack [--profile <q4|q3_m|q3_s>] [--mse] <hf_model_dir | model.gguf> <output.aegon>"
                .into(),
        );
    }
    let opts = PackOptions {
        profile,
        mse_q4: explicit_mse || profile != PackProfile::Q4,
        verbose_stderr: true,
    };
    Ok((PathBuf::from(&positional[0]), PathBuf::from(&positional[1]), opts))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (src_path, out_path, opts) = match parse_cli() {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };
    pack_file(&src_path, &out_path, &opts, &mut |_| true)?;
    Ok(())
}
