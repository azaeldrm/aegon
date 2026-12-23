use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Replace the placeholder body of `aegon_sdot4_acc(uint, uint, int)` in disassembled SPIR-V 1.6
/// with hardware `OpSDotAccSat %int %vx %vy %va PackedVectorFormat4x8Bit`, matching the exact
/// declared `OpFunctionParameter` IDs so operand order is 100% deterministic.
fn patch_dp4a_spirv_asm(asm: &str) -> String {
    assert!(
        asm.contains("OpCapability Shader"),
        "expected OpCapability Shader in SPIR-V disassembly"
    );
    let mut out = String::with_capacity(asm.len() + 512);
    let mut injected_caps = false;
    let mut in_fn = false;
    let mut saw_label = false;
    let mut patched_fn = false;
    let mut params: Vec<String> = Vec::new();

    for line in asm.lines() {
        if !injected_caps && line.trim() == "OpCapability Shader" {
            out.push_str(line);
            out.push('\n');
            out.push_str("               OpCapability DotProduct\n");
            out.push_str("               OpCapability DotProductInput4x8BitPacked\n");
            injected_caps = true;
            continue;
        }
        if line.contains("aegon_sdot4_acc") && line.contains("= OpFunction ") {
            in_fn = true;
            saw_label = false;
            params.clear();
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if in_fn {
            if line.contains("OpFunctionParameter") {
                let id = line.split('=').next().unwrap().trim().to_string();
                params.push(id);
                out.push_str(line);
                out.push('\n');
            } else if !saw_label && line.contains("= OpLabel") {
                saw_label = true;
                assert_eq!(params.len(), 3, "aegon_sdot4_acc must take 3 parameters");
                out.push_str(line);
                out.push('\n');
                out.push_str(&format!("       %dp4a_vx = OpLoad %uint {}\n", params[0]));
                out.push_str(&format!("       %dp4a_vy = OpLoad %uint {}\n", params[1]));
                out.push_str(&format!("       %dp4a_va = OpLoad %int {}\n", params[2]));
                out.push_str("       %dp4a_res = OpSDotAccSat %int %dp4a_vx %dp4a_vy %dp4a_va PackedVectorFormat4x8Bit\n");
                out.push_str("               OpReturnValue %dp4a_res\n");
                patched_fn = true;
            } else if line.trim() == "OpFunctionEnd" {
                out.push_str(line);
                out.push('\n');
                in_fn = false;
            }
            // Drop placeholder instructions inside aegon_sdot4_acc
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    assert!(patched_fn, "failed to locate aegon_sdot4_acc in SPIR-V disassembly");
    out
}

fn find_ndk_shader_tools_dir() -> Option<PathBuf> {
    let host_tag = if cfg!(target_os = "macos") {
        "darwin-x86_64"
    } else if cfg!(target_os = "windows") {
        "windows-x86_64"
    } else {
        "linux-x86_64"
    };
    for var in ["ANDROID_NDK_ROOT", "ANDROID_NDK_HOME"] {
        if let Ok(ndk) = env::var(var) {
            let dir = PathBuf::from(ndk).join("shader-tools").join(host_tag);
            if dir.is_dir() {
                return Some(dir);
            }
        }
    }
    let sdk = env::var("ANDROID_HOME")
        .or_else(|_| env::var("ANDROID_SDK_ROOT"))
        .map(PathBuf::from)
        .ok()
        .or_else(|| env::var("HOME").ok().map(|h| PathBuf::from(h).join("Android/Sdk")))?;
    let ndk_parent = sdk.join("ndk");
    let mut versions: Vec<PathBuf> = fs::read_dir(ndk_parent)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    for ndk in versions.into_iter().rev() {
        let dir = ndk.join("shader-tools").join(host_tag);
        if dir.is_dir() {
            return Some(dir);
        }
    }
    None
}

fn resolve_shader_tool(env_key: &str, name: &str, tools_dir: Option<&PathBuf>) -> String {
    env::var(env_key).unwrap_or_else(|_| {
        tools_dir
            .map(|d| d.join(name).to_string_lossy().into_owned())
            .unwrap_or_else(|| name.to_string())
    })
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("../../shaders");

    let tools_dir = find_ndk_shader_tools_dir();
    let glslc = resolve_shader_tool("GLSLC", "glslc", tools_dir.as_ref());
    let spirv_dis = resolve_shader_tool("SPIRV_DIS", "spirv-dis", tools_dir.as_ref());
    let spirv_as = resolve_shader_tool("SPIRV_AS", "spirv-as", tools_dir.as_ref());
    let spirv_opt = resolve_shader_tool("SPIRV_OPT", "spirv-opt", tools_dir.as_ref());
    let spirv_val = resolve_shader_tool("SPIRV_VAL", "spirv-val", tools_dir.as_ref());

    let shaders = [
        "vk_q4_gemv",
        "vk_q4_gemv_flat",
        "vk_q4_gemv_glu",
        "vk_q4_gemv_glu_flat",
        "vk_q4_gemm",
        "vk_q4_gemm_exact",
        "vk_q2k_gemv",
        "vk_q4k_gemv",
        "vk_q2g32_gemv",
        "vk_q2g32_gemv_glu",
        "vk_q2g32_gemm",
        "vk_q2g32_gemm_glu",
        "vk_q2g64_gemv",
        "vk_q2g64_gemv_glu",
        "vk_q3g32_gemv",
        "vk_q3g32_gemv_glu",
        "vk_f32_gemv",
        "vk_rmsnorm",
        "vk_rmsnorm_fuse",
        "vk_act_mul",
        "vk_attn",
        "vk_attn_q8",
        "vk_attn_q8_old",
        "vk_attn_q8_combine",
        "vk_deltanet",
        "vk_conv_silu",
        "vk_qknorm_rope",
        "vk_qknorm_rope_q8",
        "vk_hc_ops",
        "vk_hc_ops_batch",
        "vk_rmsnorm_batch",
        "vk_qwen4_conv_silu",
        "vk_moe_gather_q8",
        "vk_quant_act",
        "vk_fwht",
        "vk_quant_act_had",
        "vk_vis_gemm_f32",
        "vk_vis_attn_f32",
        "vk_vis_norm",
        "vk_vis_gemma4_qkv_norm_rope",
        "vk_vis_qwen_rope",
        "vk_vis_elem",
        "vk_mtp_embed_fetch",
        "vk_mtp_q8_gemv",
        "vk_mtp_q8_gemm",
        "vk_mtp_q8_gemv_glu",
        "vk_mtp_topk",
        "vk_mtp_cand_head",
        "vk_mtp_cand_argmax_prob",
        "vk_mtp_extra_head",
        "vk_mtp_shortlist_s1",
        "vk_mtp_shortlist_s2",
    ];

    for name in shaders {
        let src = shader_dir.join(format!("{name}.comp"));
        let dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());
        let status = Command::new(&glslc)
            .args(["-O", "--target-env=vulkan1.1"])
            .arg(&src)
            .arg("-o")
            .arg(&dst)
            .status()
            .expect("failed to execute glslc");
        assert!(status.success(), "glslc failed for {name}.comp");

        let val_status = Command::new(&spirv_val)
            .args(["--target-env", "vulkan1.1"])
            .arg(&dst)
            .status()
            .expect("failed to execute spirv-val");
        assert!(val_status.success(), "spirv-val failed for {name}.spv");
    }

    // Build crate-local Vulkan 1.1 shaders (KV handoff + unified bit-exact verify/decode + GPU argmax)
    let local_shader_dir = manifest_dir.join("shaders");
    for name in [
        "vk_kv_export_vhf",
        "vk_kv_import_vhf",
        "vk_kv_export_q8",
        "vk_kv_import_q8",
        "vk_q4_verify_gemm",
        "vk_q4_verify_flat8",
        "vk_q4_verify_gemm_glu",
        "vk_q3g32_verify_gemm",
        "vk_q3g32_verify_gemm_glu",
        "vk_q2g32_verify_gemm",
        "vk_q2g32_verify_gemm_glu",
        "vk_q2g64_verify_gemm",
        "vk_q2g64_verify_gemm_glu",
        "vk_q2g64_moe_gemv",
        "vk_q2g64_moe_gemm",
        "vk_q2g64_moe_gemm_glu",
        "vk_q3g32_moe_gemv",
        "vk_q3g32_moe_gemm",
        "vk_q3g32_moe_gemm_glu",
        "vk_conv_silu_verify",
        "vk_deltanet_verify",
        "vk_softcap",
        "vk_argmax_s1",
        "vk_argmax_s2",
        "vk_quant_act_verify",
        "vk_moe_topk",
        "vk_moe_group",
        "vk_moe_reduce",
        "vk_moe_q4_glu",
        "vk_moe_q4_down",
        "vk_moe_q3_glu",
        "vk_moe_q3_down",
        "vk_moe_q2g32_glu",
        "vk_moe_q2g32_down",
        "vk_moe_slot_q2g64_glu",
        "vk_moe_slot_q2g64_down",
        "vk_moe_slot_q2g32_glu",
        "vk_moe_slot_q2g32_down",
        "vk_moe_slot_q3_glu",
        "vk_moe_slot_q3_down",
        "vk_moe_slot_q4_glu",
        "vk_moe_slot_q4_down",
        "vk_shortconv",
        "vk_head_gate",
        "vk_aux_tap",
        "vk_dspark_attn",
        "vk_dspark_markov_s1",
        "vk_dspark_markov_s2",
    ] {
        let src = local_shader_dir.join(format!("{name}.comp"));
        let dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());
        let status = Command::new(&glslc)
            .args(["-O", "--target-env=vulkan1.1"])
            .arg(&src)
            .arg("-o")
            .arg(&dst)
            .status()
            .expect("failed to execute glslc for local shader");
        assert!(status.success(), "glslc failed for {name}.comp");

        let val_status = Command::new(&spirv_val)
            .args(["--target-env", "vulkan1.1"])
            .arg(&dst)
            .status()
            .expect("failed to execute spirv-val for local shader");
        assert!(val_status.success(), "spirv-val failed for {name}.spv");
    }

    // Build crate-local SPIR-V 1.6 hardware INT8 DP4A verify kernels
    for name in [
        "vk_q3g32_verify_dp4a",
        "vk_q3g32_verify_dp4a_glu",
        "vk_q4_verify_dp4a",
        "vk_q4_verify_dp4a_glu",
        "vk_q3g32_verify_dp4a_b8",
        "vk_q3g32_verify_dp4a_glu_b8",
        "vk_q4_verify_dp4a_b8",
        "vk_q4_verify_dp4a_glu_b8",
        "vk_q4_verify_dp4a_lane",
        "vk_q4_verify_dp4a_glu_lane",
        "vk_dspark_markov_s1_dp4a",
    ] {
        let dp4a_src = local_shader_dir.join(format!("{name}.comp"));
        let dp4a_raw = out_dir.join(format!("{name}_raw.spv"));
        let dp4a_asm_path = out_dir.join(format!("{name}.spvasm"));
        let dp4a_patched = out_dir.join(format!("{name}_patched.spv"));
        let dp4a_dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", dp4a_src.display());

        let st = Command::new(&glslc)
            .args(["-O0", "--target-env=vulkan1.3"])
            .arg(&dp4a_src)
            .arg("-o")
            .arg(&dp4a_raw)
            .status()
            .expect("failed to execute glslc for local DP4A shader");
        assert!(st.success(), "glslc failed for {name}.comp");

        let dis_out = Command::new(&spirv_dis)
            .arg(&dp4a_raw)
            .output()
            .expect("failed to execute spirv-dis");
        assert!(dis_out.status.success(), "spirv-dis failed for {name}");
        let patched_asm = patch_dp4a_spirv_asm(&String::from_utf8(dis_out.stdout).unwrap());
        fs::write(&dp4a_asm_path, patched_asm).expect("write patched spvasm");

        let st = Command::new(&spirv_as)
            .args(["--target-env", "vulkan1.3"])
            .arg(&dp4a_asm_path)
            .arg("-o")
            .arg(&dp4a_patched)
            .status()
            .expect("failed to execute spirv-as");
        assert!(st.success(), "spirv-as failed for {name}");

        let st = Command::new(&spirv_opt)
            .arg("-O")
            .arg(&dp4a_patched)
            .arg("-o")
            .arg(&dp4a_dst)
            .status()
            .expect("failed to execute spirv-opt");
        assert!(st.success(), "spirv-opt failed for {name}");

        let st = Command::new(&spirv_val)
            .args(["--target-env", "vulkan1.3"])
            .arg(&dp4a_dst)
            .status()
            .expect("failed to execute spirv-val for local DP4A shader");
        assert!(st.success(), "spirv-val failed for {name}.spv");
    }

    // Build Vulkan 1.2 native FP16 (f16vec4) compute shaders
    for name in [
        "vk_q4_gemm_f16",
        "vk_q4_gemv_f16",
        "vk_q4_gemv_glu_f16",
        "vk_vis_gemm_f16",
        "vk_vis_attn_f16",
    ] {
        let src = shader_dir.join(format!("{name}.comp"));
        let dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());
        let status = Command::new(&glslc)
            .args(["-O", "--target-env=vulkan1.2"])
            .arg(&src)
            .arg("-o")
            .arg(&dst)
            .status()
            .expect("failed to execute glslc for FP16 shader");
        assert!(status.success(), "glslc failed for {name}.comp");

        let val_status = Command::new(&spirv_val)
            .args(["--target-env", "vulkan1.2"])
            .arg(&dst)
            .status()
            .expect("failed to execute spirv-val for FP16 shader");
        assert!(val_status.success(), "spirv-val failed for {name}.spv");
    }

    // Build SPIR-V 1.6 hardware INT8 DP4A shaders (OpSDotAccSat)
    for name in [
        "vk_q4_gemm_dp4a",
        "vk_q4_gemm_dp4a_tiled",
        "vk_q3g32_gemm_dp4a",
        "vk_q3g32_gemm_dp4a_tiled",
        "vk_q2g32_gemm_dp4a",
        "vk_q2g32_gemm_dp4a_glu",
        "vk_q2g32_trunk_gemm_dp4a",
        "vk_q2g32_gemm_dp4a_tiled",
        "vk_q2g64_gemm_dp4a",
        "vk_q2g64_gemm_dp4a_tiled",
    ] {
        let dp4a_src = shader_dir.join(format!("{name}.comp"));
        let dp4a_raw = out_dir.join(format!("{name}_raw.spv"));
        let dp4a_asm_path = out_dir.join(format!("{name}.spvasm"));
        let dp4a_patched = out_dir.join(format!("{name}_patched.spv"));
        let dp4a_dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", dp4a_src.display());

        let st = Command::new(&glslc)
            .args(["-O0", "--target-env=vulkan1.3"])
            .arg(&dp4a_src)
            .arg("-o")
            .arg(&dp4a_raw)
            .status()
            .expect("failed to execute glslc for DP4A shader");
        assert!(st.success(), "glslc failed for {name}.comp");

        let dis_out = Command::new(&spirv_dis)
            .arg(&dp4a_raw)
            .output()
            .expect("failed to execute spirv-dis");
        assert!(dis_out.status.success(), "spirv-dis failed for {name}");
        let patched_asm = patch_dp4a_spirv_asm(&String::from_utf8(dis_out.stdout).unwrap());
        fs::write(&dp4a_asm_path, patched_asm).expect("write patched spvasm");

        let st = Command::new(&spirv_as)
            .args(["--target-env", "vulkan1.3"])
            .arg(&dp4a_asm_path)
            .arg("-o")
            .arg(&dp4a_patched)
            .status()
            .expect("failed to execute spirv-as");
        assert!(st.success(), "spirv-as failed for {name}");

        let st = Command::new(&spirv_opt)
            .arg("-O")
            .arg(&dp4a_patched)
            .arg("-o")
            .arg(&dp4a_dst)
            .status()
            .expect("failed to execute spirv-opt");
        assert!(st.success(), "spirv-opt failed for {name}");

        let st = Command::new(&spirv_val)
            .args(["--target-env", "vulkan1.3"])
            .arg(&dp4a_dst)
            .status()
            .expect("failed to execute spirv-val for DP4A shader");
        assert!(st.success(), "spirv-val failed for {name}.spv");
    }
}
