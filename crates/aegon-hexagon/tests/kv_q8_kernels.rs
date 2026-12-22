use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

fn build_kv_q8_verifier() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("dsp/aegon_dsp");
        let src = dsp_dir.join("kv_q8_verify.c");
        let out = std::env::temp_dir().join(format!(
            "aegon_kv_q8_verify_{}",
            std::process::id()
        ));
        let status = Command::new("cc")
            .args([
                "-O0",
                "-Wall",
                "-Wextra",
                "-Wno-psabi",
                "-Wno-unused-function",
                "-Wno-unused-parameter",
                "-Werror",
            ])
            .arg(format!("-I{}", dsp_dir.display()))
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .arg("-lm")
            .arg("-lpthread")
            .status()
            .expect("failed to invoke host C compiler `cc`");
        assert!(status.success(), "compiling kv_q8_verify.c failed");
        out
    })
}

fn run_verifier(flag: &str, expected_pass: &str) {
    let out = Command::new(build_kv_q8_verifier())
        .arg(flag)
        .output()
        .unwrap_or_else(|e| panic!("failed to run kv_q8_verify {flag}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "kv_q8_verify {flag} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains(expected_pass),
        "expected {expected_pass:?} in stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    eprint!("{stdout}");
}

#[test]
fn kv_q8_quantizer_exact_bytes_and_canaries() {
    run_verifier("--quant", "PASS --quant:");
}

#[test]
fn kv_q8_attention_accuracy_vs_f64_ref() {
    run_verifier("--attn", "PASS --attn:");
}

#[test]
fn kv_q8_attention_bit_exactness() {
    run_verifier("--bitexact", "PASS --bitexact:");
}

#[test]
fn kv_q8_full_slabs_and_mtp_paths() {
    run_verifier("--slabs", "PASS --slabs:");
}

#[test]
fn kv_q8_method17_bench_and_long_seq() {
    run_verifier("--method17", "PASS --method17:");
}
