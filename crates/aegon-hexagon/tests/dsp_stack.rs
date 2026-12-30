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
            f.frame = f.frame.max(bytes + 8);
        }
        if (line.contains("call") || line.contains("jump"))
            && let Some((target, _)) = line.rsplit_once('<').and_then(|(_, t)| t.split_once('>'))
            && !target.contains('+') && target != cur
        {
            f.calls.insert(target.to_string());
        }
    }
    funcs
}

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

    for (name, max) in [
        ("run_qwen35_slab_batch_body", 1100),
        ("run_qwen35_slab_batch_hmx_body", 1100),
        ("qwen35_prefill_mat", 512),
        ("run_qwen35_attn_hvx_chunked", 512),
        ("run_qwen35_attn_sw_wrap_loop", 768),
        ("qwen35_apply_head_gate_f32_b", 256),
        ("run_qwen35_slab_b1_body", 1700),
        ("run_gemma4_slab_batch_body", 1100),
        ("run_gemma4_slab_batch_hmx_body", 1100),
        ("hmx_attn_q8_gqa", 1024),
        ("dispatch_hmx_fused_mlp_b", 1024),
        ("dispatch_hmx_fused_ple_b", 1024),
        ("dispatch_q4_hmx_fused_relu2_mlp_b", 1024),
        ("run_gemma4_slab_b1_body", 1100),
        ("run_qwen4_trunk_inplace", 1100),
        ("mtp_qwen35_draft_steps", 800),
        ("mtp_qwen35_commit_pairs", 700),
        ("op_dflash", 256),
        ("dflash_ingest_body", 800),
        ("dflash_draft_body", 1024),
        ("dflash_head_and_proj", 384),
        ("dflash_head_topk_fold", 256),
        ("run_dflash_topk_slice", 256),
        ("dflash_scan_row_range", 256),
        ("dflash_row_exp_sum_unmasked", 256),
        ("dflash_mat_q4", 256),
        ("dflash_qkv_q4", 256),
        ("dflash_dynamic_conv_side0", 256),
        ("dflash_dynamic_conv_side1_res", 256),
        ("dflash_run_attn", 256),
        ("dflash_run_mlp", 256),
        ("op_run_dory2_step", 512),
        ("run_dory2_step_body", 800),
        ("dory2_run_vlayer", 1024),
        ("dory2_prefill_mat", 512),
        ("dory2_run_attn_hvx_chunked", 512),
        ("run_dory2_gdp_slice", 3584),
        ("dory2_gdp_head_m3_dv32_batch", 3584),
        ("dory2_gdp_prep_gates_kh_exact", 512),
        ("dory2_gdp_prep_kh_vtcm", 1024),
        ("dory2_gdp_pair_m3_dv32_vtcm", 256),
        ("dory2_gdp_single_m3_dv32_vtcm", 256),
        ("dory2_gdp_silu_rmsnorm_kh_vtcm", 1024),
        ("run_dory2_conv_silu_slice", 512),
        ("dory2_conv_block_aligned", 256),
        ("dory2_conv_block_unaligned", 256),
        ("run_dory2_cond_range", 1024),
        ("dory2_relu2_quant_q4st_range", 2048),
        ("q4st_3072_2x4_blk32", 2560),
        ("q4st_3072_2x2_blk32", 2048),
        ("q4st_3072_4x1_blk32", 2048),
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
        ("hmx_fused_swiglu_pack_32cols", 2048),
        ("hmx_fused_ple_geglu_pack_32cols", 2048),
        ("hmx_fused_relu2_pack_32cols", 2048),
        ("hmx_transpose_32x128_q3_hi1_stage12", 1024),
        ("hmx_transpose_qtr_8v", 1024),
        ("hmx_expand_q3_plain_16g", 2048),
        ("hmx_expand_q3_stripe_blk32", 2048),
        ("hmx_expand_q3_stripe_tail16", 2048),
        ("hmx_expand_q3_32rows_kchunk", 2048),
        ("fitq_fq0p5_dot_blk", 2048),
        ("fitq_fq0p75_dot_blk", 2048),
        ("fitq_fq1_dot_blk", 2048),
        ("fitq_fq1p25_dot_blk", 2048),
        ("fitq_fq1p5_dot_blk", 2048),
        ("fitq_fq1p75_dot_blk", 2048),
        ("fitq_fq2_dot_blk", 2048),
        ("fitq_fq2p5_dot_blk", 2048),
        ("fitq_fq3_dot_blk", 2048),
        ("fitq_fq3p5_dot_blk", 2048),
        ("fitq_fq4_dot_blk", 2048),
        ("fitq_fq4p5_dot_blk", 2048),
        ("fitq_fq5_dot_blk", 2048),
        ("fitq_fq5p5_dot_blk", 2048),
        ("fitq_fq6_dot_blk", 2048),
        ("hmx_fitq_decode_tile_hvx", 2048),
        ("hmx_expand_fitq_32rows_kchunk", 2048),
        ("run_fitq_dense_gemv_slice", 2048),
        ("run_fitq_experts_slice", 2048),
        ("run_fitq_experts_batch_slice", 2048),
    ] {
        assert!(
            funcs.contains_key(name),
            "{name} missing from disassembly (inlined?)"
        );
        let d = depth(&funcs, name);
        assert!(d > 0 && d <= max, "{name}: chain {d} B, limit {max} B");
    }
}

fn polyfill_vsf_from_vw_bits(w: i32) -> u32 {
    let lo16 = (w as u32) & 0x0000_FFFF;
    let hi16 = w >> 16;
    let hi_u = ((hi16 as u32) & 0x0000_FFFF) ^ 0x0000_8000;
    let c_lo = f32::from_bits(0x4B00_0000);
    let c_hi_base = 0x5300_0000u32;
    let c_hi_bias = f32::from_bits(0x5300_8000);
    let f_lo = (f32::from_bits(0x4B00_0000 | lo16) - c_lo) as i64;
    let f_hi = (f32::from_bits(c_hi_base | hi_u) - c_hi_bias) as i64;
    let sum = f_hi + f_lo;
    (sum as f32).to_bits()
}

fn polyfill_vsf_from_vw_s22_bits(w: i32) -> u32 {
    let c_bits = 0x4B40_0000u32;
    let c = f32::from_bits(c_bits);
    let biased = f32::from_bits(c_bits.wrapping_add(w as u32));
    (biased - c).to_bits()
}

fn polyfill_vw_from_vsf(f: f32) -> i32 {
    let bits = f.to_bits();
    let sign = (bits as i32) >> 31;
    let abs_bits = bits & 0x7FFF_FFFF;
    let exp = (abs_bits >> 23) as i32;
    let mant = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
    let sh_r = (150 - exp).clamp(0, 31) as u32;
    let sh_l = (exp - 150).clamp(0, 31) as u32;
    let mag_r = mant >> sh_r;
    let mag_l = mant << sh_l;
    let mut mag = if exp > 150 { mag_l } else { mag_r };
    if exp <= 126 {
        mag = 0;
    }
    let signed_val = ((mag as i32) ^ sign).wrapping_sub(sign);
    let sat_val = 0x7FFF_FFFF ^ sign;
    if exp > 157 {
        sat_val
    } else {
        signed_val
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn f32_to_f16_bits(f: f32) -> u16 {
    let u = f.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = ((u >> 23) & 0xff) as i32 - 127 + 15;
    let mant = u & 0x7f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        let r = mant + 0x1000;
        if r >= 0x80_0000 {
            sign | (((exp + 1) as u16) << 10)
        } else {
            sign | ((exp as u16) << 10) | ((r >> 13) as u16)
        }
    }
}

fn polyfill_vhf_from_vh_s10_bits(h: i16) -> u16 {
    let c_bits = 0x6600u16;
    let biased = f16_bits_to_f32(c_bits.wrapping_add(h as u16));
    let c = f16_bits_to_f32(c_bits);
    f32_to_f16_bits(biased - c)
}

#[test]
fn v68_int_float_polyfills_are_bit_exact() {
    for h in -512i16..=511i16 {
        let got = polyfill_vhf_from_vh_s10_bits(h);
        let want = f32_to_f16_bits(h as f32);
        assert_eq!(got, want, "aegon_vhf_from_vh_s10({h}): got 0x{got:04x}, want 0x{want:04x}");
    }
    let mut int_cases = vec![
        i32::MIN,
        i32::MIN + 1,
        i32::MIN + 63,
        i32::MIN + 64,
        i32::MIN + 65,
        i32::MIN + 128,
        -(1 << 30) - 1,
        -(1 << 30),
        -(1 << 30) + 1,
        -16_777_219,
        -16_777_218,
        -16_777_217,
        -16_777_216,
        -16_777_215,
        -8_388_609,
        -8_388_608,
        -8_388_607,
        -65_537,
        -65_536,
        -65_535,
        -32_768,
        -32_767,
        -128,
        -127,
        -1,
        0,
        1,
        127,
        128,
        32_767,
        32_768,
        65_535,
        65_536,
        65_537,
        8_388_607,
        8_388_608,
        8_388_609,
        16_777_215,
        16_777_216,
        16_777_217,
        16_777_218,
        16_777_219,
        (1 << 30) - 1,
        1 << 30,
        (1 << 30) + 1,
        i32::MAX - 128,
        i32::MAX - 65,
        i32::MAX - 64,
        i32::MAX - 1,
        i32::MAX,
    ];
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..10_000 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        int_cases.push((rng >> 32) as i32);
    }
    for w in int_cases {
        let got = polyfill_vsf_from_vw_bits(w);
        let want = (w as f32).to_bits();
        assert_eq!(got, want, "aegon_vsf_from_vw({w}): got 0x{got:08x}, want 0x{want:08x}");
        if (-4_194_304..=4_194_303).contains(&w) {
            let got_s22 = polyfill_vsf_from_vw_s22_bits(w);
            assert_eq!(got_s22, want, "aegon_vsf_from_vw_s22({w}): got 0x{got_s22:08x}, want 0x{want:08x}");
        }
    }
    for &w in &[
        -4_194_304i32,
        -4_194_303,
        -516_128,
        -32_512,
        -16_256,
        -1,
        0,
        1,
        16_256,
        32_512,
        516_128,
        4_194_302,
        4_194_303,
    ] {
        let got_s22 = polyfill_vsf_from_vw_s22_bits(w);
        let want = (w as f32).to_bits();
        assert_eq!(got_s22, want, "aegon_vsf_from_vw_s22({w}): got 0x{got_s22:08x}, want 0x{want:08x}");
    }

    let mut float_cases = vec![
        0.0f32,
        -0.0f32,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007F_FFFF),
        f32::from_bits(0x807F_FFFF),
        0.25,
        -0.25,
        0.5,
        -0.5,
        0.999_999_94,
        -0.999_999_94,
        1.0,
        -1.0,
        1.5,
        -1.5,
        1.999_999_9,
        -1.999_999_9,
        127.5,
        -127.5,
        128.0,
        -128.0,
        32_767.0,
        -32_767.0,
        32_767.996,
        -32_767.996,
        8_388_607.5,
        -8_388_607.5,
        8_388_608.0,
        -8_388_608.0,
        16_777_214.0,
        -16_777_214.0,
        16_777_216.0,
        -16_777_216.0,
        16_777_218.0,
        -16_777_218.0,
        (1i32 << 30) as f32,
        -((1i32 << 30) as f32),
        f32::from_bits(0x4EFF_FFFF),
        f32::from_bits(0xCEFF_FFFF),
        f32::from_bits(0x4F00_0000),
        f32::from_bits(0xCF00_0000),
        f32::from_bits(0x4F00_0001),
        f32::from_bits(0xCF00_0001),
        1e20,
        -1e20,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for _ in 0..10_000 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let bits = (rng >> 32) as u32;
        let f = f32::from_bits(bits);
        if !f.is_nan() {
            float_cases.push(f);
        }
    }
    for f in float_cases {
        let got = polyfill_vw_from_vsf(f);
        let want = f as i32;
        assert_eq!(got, want, "aegon_vw_from_vsf({f} / 0x{:08x}): got {got}, want {want}", f.to_bits());
    }
}

#[test]
fn dsp_v68_builds_cleanly_and_fits_stack() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let llvm = root.join(".toolchain/llvm/bin");
    if !llvm.join("clang").exists() {
        eprintln!("skipped: {} not found", llvm.display());
        return;
    }
    let script = std::fs::read_to_string(root.join("scripts/build-android.sh")).unwrap();
    assert!(
        script.contains("-mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -mhmx")
            && script.contains("-O3 -fno-math-errno -fno-trapping-math -ffinite-math-only -fPIC"),
        "DSP v68 flags in build-android.sh changed: update this test to match"
    );
    let so = std::env::temp_dir().join(format!("aegon_dsp_stack_v68_{}.so", std::process::id()));
    let status = Command::new(llvm.join("clang"))
        .args([
            "--target=hexagon-unknown-unknown-elf",
            "-mcpu=hexagonv68",
            "-mhvx=v68",
            "-mhvx-length=128b",
            "-mhmx",
            "-Wall",
            "-Werror",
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
    assert!(status.success(), "DSP v68 build failed");
    let out = Command::new(llvm.join("llvm-objdump"))
        .args(["-d", "--no-show-raw-insn", "--mcpu=hexagonv68", "--mattr=+hmx,+hvxv68"])
        .arg(&so)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&so);
    assert!(out.status.success());
    let funcs = parse(&String::from_utf8_lossy(&out.stdout));

    for (name, max) in [
        ("run_qwen35_slab_batch_body", 1100),
        ("run_qwen35_slab_batch_hmx_body", 1100),
        ("qwen35_prefill_mat", 512),
        ("run_qwen35_attn_hvx_chunked", 512),
        ("run_qwen35_attn_sw_wrap_loop", 768),
        ("run_qwen35_slab_b1_body", 1700),
        ("run_gemma4_slab_batch_body", 1100),
        ("run_gemma4_slab_batch_hmx_body", 1100),
        ("hmx_attn_q8_gqa", 1024),
        ("dispatch_hmx_fused_mlp_b", 1024),
        ("dispatch_hmx_fused_ple_b", 1024),
        ("dispatch_q4_hmx_fused_relu2_mlp_b", 1024),
        ("run_gemma4_slab_b1_body", 2048),
        ("run_qwen4_trunk_inplace", 1100),
        ("mtp_qwen35_draft_steps", 800),
        ("mtp_qwen35_commit_pairs", 700),
        ("op_dflash", 256),
        ("dflash_ingest_body", 800),
        ("dflash_draft_body", 1100),
        ("op_run_dory2_step", 512),
        ("run_dory2_step_body", 800),
        ("dory2_run_vlayer", 1024),
        ("run_dory2_gdp_slice", 3584),
        ("run_dory2_conv_silu_slice", 2560),
        ("run_dory2_cond_range", 1280),
        ("dory2_relu2_quant_q4st_range", 2048),
        ("hmx_acquire_and_lock_legacy", 640),
    ] {
        let f = funcs
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing from v68 disassembly"));
        assert!(
            f.frame > 8 && f.frame <= max,
            "v68 {name}: frame {} B, limit {max} B",
            f.frame
        );
    }
    let qurt_stack = 32_768u32;
    for (name, max) in [
        ("run_attn_slice", 14_000),
        ("run_attn_batch_slice", 14_000),
        ("run_q4_gemm_batch_udma_slice", 14_500),
        ("run_q3_gemm_batch_udma_slice", 14_000),
        ("run_q4_gemm_glu_quant_b_udma_slice", 14_000),
        ("run_q3_gemm_glu_quant_b_udma_slice", 14_000),
        ("run_fitq_dense_gemv_slice", 2_560),
        ("run_fitq_experts_slice", 2_560),
        ("run_fitq_experts_batch_slice", 2_560),
        ("run_hmx_pack_act_slice", 2_560),
        ("run_hmx_q4_gemm_b_slice", 2_560),
        ("run_hmx_attn_pack_q_slice", 2_560),
        ("run_hmx_attn_exp_k_slice", 2_560),
        ("run_hmx_attn_exp_v_slice", 2_560),
        ("run_hmx_attn_softmax_slice", 2_560),
        ("run_hmx_attn_acc_o_slice", 2_560),
        ("run_hmx_fused_gu_geglu_slice", 2_560),
        ("run_hmx_fused_rescale_act_slice", 2_560),
        ("hmx_fitq_decode_tile_hvx", 2_560),
        ("hmx_expand_fitq_32rows_kchunk", 2_560),
    ] {
        assert!(
            funcs.contains_key(name),
            "v68 {name} missing from disassembly (inlined?)"
        );
        let d = depth(&funcs, name);
        assert!(d > 0 && d <= max, "v68 {name}: chain {d} B, limit {max} B");
        assert!(d * 2 <= qurt_stack, "v68 {name}: chain {d} B exceeds half of {qurt_stack} B QuRT stack");
    }
}
