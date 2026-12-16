use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("../../shaders");

    let glslc = env::var("GLSLC").unwrap_or_else(|_| {
        "/home/azael/Android/Sdk/ndk/27.1.12297006/shader-tools/linux-x86_64/glslc".to_string()
    });
    let spirv_val = env::var("SPIRV_VAL").unwrap_or_else(|_| {
        "/home/azael/Android/Sdk/ndk/27.1.12297006/shader-tools/linux-x86_64/spirv-val".to_string()
    });

    let shaders = [
        "vk_q4_gemv",
        "vk_q4_gemm",
        "vk_q2k_gemv",
        "vk_q4k_gemv",
        "vk_f32_gemv",
        "vk_rmsnorm",
        "vk_act_mul",
        "vk_attn",
        "vk_deltanet",
        "vk_conv_silu",
        "vk_qknorm_rope",
        "vk_hc_ops",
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
}
