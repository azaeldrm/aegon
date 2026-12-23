//! Stack guard for the real Hexagon build.
//!
//! The FastRPC server thread has a 16 KB stack and the widest GEMM leaves use 9-10 KB of it, so the
//! slab bodies above them and the attention chain must stay small. Host tests cannot see an overflow
//! (host stacks are megabytes), so this compiles the v75 library exactly like
//! `scripts/build-android.sh` and checks frame sizes in the disassembly.
//! Skipped when the upstream LLVM toolchain (`scripts/setup-toolchain.sh`) is not installed.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::process::Command;

struct Func {
    frame: u32,
    calls: HashSet<String>,
}

fn parse(dis: &str) -> HashMap<String, Func> {
    let mut funcs: HashMap<String, Func> = HashMap::new();
    let mut cur = String::new();
    for line in dis.lines() {
        if let Some(name) = line.strip_suffix(">:").and_then(|l| l.split_once('<')) {
            cur = name.1.to_string();
            funcs.insert(
                cur.clone(),
                Func {
                    frame: 0,
                    calls: HashSet::new(),
                },
            );
            continue;
        }
        let Some(f) = funcs.get_mut(&cur) else {
            continue;
        };
        if let Some((_, rest)) = line.split_once("allocframe(") {
            let imm = rest.split_once('#').expect("allocframe immediate").1;
            let imm = &imm[..imm.find(')').unwrap()];
            let bytes = match imm.strip_prefix("0x") {
                Some(h) => u32::from_str_radix(h, 16).unwrap(),
                None => imm.parse().unwrap(),
            };
            f.frame = f.frame.max(bytes + 8); // + saved FP/LR
        }
        if line.contains("call") || line.contains("jump") {
            if let Some((target, _)) = line.rsplit_once('<').and_then(|(_, t)| t.split_once('>')) {
                if !target.contains('+') && target != cur {
                    f.calls.insert(target.to_string());
                }
            }
        }
    }
    funcs
}

/// Deepest direct-call chain in bytes (the kernels checked here have no recursion).
fn depth(funcs: &HashMap<String, Func>, name: &str) -> u32 {
    let Some(f) = funcs.get(name) else { return 0 };
    f.frame + f.calls.iter().map(|c| depth(funcs, c)).max().unwrap_or(0)
}

#[test]
fn dsp_frames_fit_the_fastrpc_stack() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let llvm = root.join(".toolchain/llvm/bin");
    if !llvm.join("clang").exists() {
        eprintln!("skipped: {} not found", llvm.display());
        return;
    }
    let script = std::fs::read_to_string(root.join("scripts/build-android.sh")).unwrap();
    assert!(
        script.contains("-O3 -fno-math-errno -fno-trapping-math -ffinite-math-only -fPIC"),
        "DSP flags in build-android.sh changed: update this test to match"
    );
    let so = std::env::temp_dir().join(format!("aegon_dsp_stack_{}.so", std::process::id()));
    let status = Command::new(llvm.join("clang"))
        .args([
            "--target=hexagon-unknown-unknown-elf",
            "-mcpu=hexagonv75",
            "-mhvx=v75",
            "-mhvx-length=128b",
            "-mhmx",
            "-O3",
            "-fno-math-errno",
            "-fno-trapping-math",
            "-ffinite-math-only",
            "-fPIC",
            "-shared",
            "-nostdlib",
            "-fuse-ld=lld",
            "-Wl,--allow-shlib-undefined",
        ])
        .arg(root.join("dsp/aegon_dsp/aegon_dsp_skel.c"))
        .arg("-o")
        .arg(&so)
        .status()
        .unwrap();
    assert!(status.success(), "DSP build failed");
    let out = Command::new(llvm.join("llvm-objdump"))
        .args(["-d", "--no-show-raw-insn", "--mcpu=hexagonv75", "--mattr=+hmx,+hvxv75"])
        .arg(&so)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&so);
    assert!(out.status.success());
    let funcs = parse(&String::from_utf8_lossy(&out.stdout));

    // Frames that stay live while the GEMM leaves run.
    for (name, max) in [
        ("run_qwen35_slab_batch_body", 1100),
        ("run_qwen35_slab_b1_body", 1700),
        ("run_gemma4_slab_batch_body", 1100),
        ("run_gemma4_slab_batch_hmx_body", 1100),
        ("hmx_attn_q8_gqa", 1024),
        ("dispatch_q4_hmx_fused_mlp_b", 1024),
        ("dispatch_q4_hmx_fused_ple_b", 1024),
        ("run_gemma4_slab_b1_body", 1100),
        ("run_qwen4_trunk_inplace", 1100),
        ("mtp_qwen35_draft_steps", 800),
        ("mtp_qwen35_commit_pairs", 700),
    ] {
        let f = funcs
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing (inlined?)"));
        assert!(
            f.frame > 8 && f.frame <= max,
            "{name}: frame {} B, limit {max} B",
            f.frame
        );
    }
    // Whole job chains, run by the server thread below those bodies: attention including its deepest
    // kernel, and batched GEMM including the 3-token leaf used by odd verify batches.
    for (name, max) in [
        ("run_attn_slice", 8500),
        ("run_attn_batch_slice", 8800),
        ("run_q4_gemm_batch_udma_slice", 13300),
        ("run_q3_gemm_batch_udma_slice", 13300),
        ("run_q4_gemm_glu_quant_b_udma_slice", 13300),
        ("run_q3_gemm_glu_quant_b_udma_slice", 13300),
    ] {
        let d = depth(&funcs, name);
        assert!(d > 5000 && d <= max, "{name}: chain {d} B, limit {max} B");
    }
    // HMX job slices keep large scratch in static BSS / VTCM, so their call chains stay tiny.
    for (name, max) in [
        ("run_hmx_pack_act_slice", 2048),
        ("run_hmx_q4_gemm_b_slice", 2048),
        ("run_hmx_bench_wexp_slice", 2048),
        ("run_hmx_bench_outcvt_slice", 2048),
        ("run_geglu_f32_batch_slice", 1024),
        ("run_hmx_attn_pack_q_slice", 2048),
        ("run_hmx_attn_exp_k_slice", 2048),
        ("run_hmx_attn_exp_v_slice", 2048),
        ("run_hmx_attn_softmax_slice", 2048),
        ("run_hmx_attn_acc_o_slice", 2048),
        ("run_hmx_attn_scan_sc_slice", 1024),
        ("run_hmx_fused_gu_geglu_slice", 2048),
        ("run_hmx_fused_rescale_act_slice", 2048),
        ("hmx_fused_geglu_pack_32cols", 2048),
        ("hmx_fused_ple_geglu_pack_32cols", 2048),
    ] {
        assert!(
            funcs.contains_key(name),
            "{name} missing from disassembly (inlined?)"
        );
        let d = depth(&funcs, name);
        assert!(d > 0 && d <= max, "{name}: chain {d} B, limit {max} B");
    }
}
