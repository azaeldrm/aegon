//! Standalone storage & `O_DIRECT` capability probe CLI (`aegon-io-probe`).
//!
//! Usage:
//!   aegon-io-probe [--file <path>] [--offset <bytes>] [--len <bytes>] [--iters <N>] [--no-vulkan] [path]

use std::path::PathBuf;

use aegon_probe::io_probe::{IoProbeConfig, run_io_probe};

const USAGE: &str = "\
Usage:
  aegon-io-probe [--file <path>] [--offset <bytes>] [--len <bytes>] [--iters <N>] [--no-vulkan] [path]";

fn parse_args() -> Result<IoProbeConfig, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = IoProbeConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--file" => {
                i += 1;
                if i >= args.len() {
                    return Err("--file requires a path".into());
                }
                cfg.file = Some(PathBuf::from(&args[i]));
            }
            "--offset" => {
                i += 1;
                if i >= args.len() {
                    return Err("--offset requires a byte offset".into());
                }
                cfg.offset = args[i]
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --offset '{}'", args[i]))?;
            }
            "--len" => {
                i += 1;
                if i >= args.len() {
                    return Err("--len requires a byte length".into());
                }
                cfg.len = args[i]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --len '{}'", args[i]))?;
            }
            "--iters" => {
                i += 1;
                if i >= args.len() {
                    return Err("--iters requires an integer".into());
                }
                cfg.iters = args[i]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters '{}'", args[i]))?;
            }
            "--no-vulkan" => {
                cfg.skip_vulkan = true;
            }
            "-h" | "--help" => {
                return Err(USAGE.into());
            }
            s if s.starts_with("--file=") => {
                cfg.file = Some(PathBuf::from(&s["--file=".len()..]));
            }
            s if s.starts_with("--offset=") => {
                let v = &s["--offset=".len()..];
                cfg.offset = v.parse::<u64>().map_err(|_| format!("invalid --offset '{v}'"))?;
            }
            s if s.starts_with("--len=") => {
                let v = &s["--len=".len()..];
                cfg.len = v.parse::<usize>().map_err(|_| format!("invalid --len '{v}'"))?;
            }
            s if s.starts_with("--iters=") => {
                let v = &s["--iters=".len()..];
                cfg.iters = v.parse::<usize>().map_err(|_| format!("invalid --iters '{v}'"))?;
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown option '{s}'\n{USAGE}"));
            }
            _ => {
                if cfg.file.is_some() {
                    return Err(format!("unexpected extra argument '{a}'\n{USAGE}"));
                }
                cfg.file = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }
    Ok(cfg)
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };
    print!("{}", run_io_probe(&cfg));
}
