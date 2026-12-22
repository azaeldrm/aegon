use std::env;
use std::path::PathBuf;
use std::process::Command;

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
    let mut versions: Vec<PathBuf> = std::fs::read_dir(ndk_parent)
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

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("../../shaders");

    let glslc = env::var("GLSLC").unwrap_or_else(|_| {
        find_ndk_shader_tools_dir()
            .map(|d| d.join("glslc").to_string_lossy().into_owned())
            .unwrap_or_else(|| "glslc".to_string())
    });

    for name in ["probe_bw", "probe_fp16", "probe_fp32"] {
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
    }
}
