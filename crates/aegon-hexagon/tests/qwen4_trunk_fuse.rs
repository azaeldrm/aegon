use std::path::PathBuf;
use std::process::Command;

fn run_trunk_fuse_verifier(udma_emu: bool) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("dsp/aegon_dsp");
    let src = dsp_dir.join("qwen4_trunk_fuse_verify.c");
    let tag = if udma_emu { "udma" } else { "l2" };
    let out = std::env::temp_dir().join(format!(
        "aegon_qwen4_trunk_fuse_verify_{}_{}",
        tag,
        std::process::id()
    ));
    let mut cmd = Command::new("cc");
    cmd.args([
        "-O0",
        "-Wall",
        "-Wextra",
        "-Wno-psabi",
        "-Wno-unused-function",
        "-Wno-unused-parameter",
        "-Werror",
    ]);
    if udma_emu {
        cmd.arg("-DAEGON_HOST_UDMA_EMU=1");
    }
    let status = cmd
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&src)
        .arg("-o")
        .arg(&out)
        .arg("-lm")
        .arg("-lpthread")
        .status()
        .expect("failed to invoke host C compiler `cc`");
    assert!(status.success(), "compiling qwen4_trunk_fuse_verify.c ({tag}) failed");

    let run = Command::new(&out)
        .output()
        .unwrap_or_else(|e| panic!("failed to run qwen4_trunk_fuse_verify ({tag}): {e}"));
    let _ = std::fs::remove_file(&out);
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "qwen4_trunk_fuse_verify ({tag}) failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let expected = format!("ALL PASS (udma_emu={})", u32::from(udma_emu));
    assert!(
        stdout.contains(&expected),
        "expected {expected:?} in stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    eprint!("{stdout}");
}

#[test]
fn qwen4_trunk_fusion_bit_exact_l2_fallback() {
    run_trunk_fuse_verifier(false);
}

#[test]
fn qwen4_trunk_fusion_bit_exact_udma_emulated() {
    run_trunk_fuse_verifier(true);
}
