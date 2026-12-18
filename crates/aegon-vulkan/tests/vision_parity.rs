//! Parity, oracle, determinism, and timing tests for `VulkanVisionEncoder`.
//!
//! Real-model tests are `#[ignore]` and read paths from environment variables:
//! - `AEGON_VISION_MODELS`: directory containing `*-mmproj-F16.gguf`
//! - `AEGON_VISION_IMAGES`: directory containing `*.ppm` test images
//! - `AEGON_VISION_ORACLE`: directory containing Hugging Face oracle tap subdirectories
//! - `AEGON_VK_DEVICE`: Vulkan physical device index

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aegon_core::vision_model::VisionWeights;
use aegon_cpu::vision::VisionEncoder;
use aegon_vulkan::vk::VkContext;
use aegon_vulkan::VulkanVisionEncoder;

struct CaseMeta {
    model: String,
    width: usize,
    height: usize,
    grid_w: usize,
    grid_h: usize,
    out_dim: usize,
    taps: Vec<String>,
}

fn load_meta(case_dir: &Path) -> CaseMeta {
    let text = std::fs::read_to_string(case_dir.join("meta.txt"))
        .unwrap_or_else(|e| panic!("failed to read meta.txt in {}: {e}", case_dir.display()));
    let mut kv = HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            kv.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    CaseMeta {
        model: kv["model"].clone(),
        width: kv["width"].parse().unwrap(),
        height: kv["height"].parse().unwrap(),
        grid_w: kv["grid_w"].parse().unwrap(),
        grid_h: kv["grid_h"].parse().unwrap(),
        out_dim: kv["out_dim"].parse().unwrap(),
        taps: kv["taps"].split(',').map(|s| s.to_string()).collect(),
    }
}

fn load_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "file {} not a multiple of 4 bytes", path.display());
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Read binary P6 PPM into interleaved RGB u8 plus `(width, height)`.
fn load_ppm(path: &Path) -> (Vec<u8>, usize, usize) {
    let data = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read PPM {}: {e}", path.display()));
    let mut i = 0usize;
    let mut tokens = Vec::with_capacity(4);
    while tokens.len() < 4 && i < data.len() {
        while i < data.len() && data[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < data.len() && data[i] == b'#' {
            while i < data.len() && data[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < data.len() && !data[i].is_ascii_whitespace() {
            i += 1;
        }
        tokens.push(std::str::from_utf8(&data[start..i]).unwrap().to_string());
    }
    assert_eq!(tokens[0], "P6", "expected P6 PPM in {}", path.display());
    let w: usize = tokens[1].parse().unwrap();
    let h: usize = tokens[2].parse().unwrap();
    let maxv: usize = tokens[3].parse().unwrap();
    assert_eq!(maxv, 255);
    // Single whitespace byte follows maxval in P6.
    i += 1;
    let expected = w * h * 3;
    assert_eq!(
        data.len() - i,
        expected,
        "PPM payload mismatch in {}",
        path.display()
    );
    (data[i..].to_vec(), w, h)
}

/// Bilinear resize RGB u8 to `(dst_w, dst_h)` and normalize to planar `[3][H][W]` in `[-1, 1]`.
fn resize_normalize_ppm(path: &Path, dst_w: usize, dst_h: usize) -> Vec<f32> {
    let (rgb, src_w, src_h) = load_ppm(path);
    let plane = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * plane];
    let sx_scale = src_w as f32 / dst_w as f32;
    let sy_scale = src_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy1 = fy - y0 as f32;
        let wy0 = 1.0 - wy1;
        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx1 = fx - x0 as f32;
            let wx0 = 1.0 - wx1;

            let i00 = (y0 * src_w + x0) * 3;
            let i01 = (y0 * src_w + x1) * 3;
            let i10 = (y1 * src_w + x0) * 3;
            let i11 = (y1 * src_w + x1) * 3;

            let dst_idx = y * dst_w + x;
            for c in 0..3 {
                let v = (wy0 * wx0) * rgb[i00 + c] as f32
                    + (wy0 * wx1) * rgb[i01 + c] as f32
                    + (wy1 * wx0) * rgb[i10 + c] as f32
                    + (wy1 * wx1) * rgb[i11 + c] as f32;
                // (v / 255.0 - 0.5) / 0.5
                out[c * plane + dst_idx] = (v / 255.0) * 2.0 - 1.0;
            }
        }
    }
    out
}

fn row_cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn check_tap(label: &str, tap_name: &str, got: &[f32], expected: &[f32], row_dim: usize) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label} tap '{tap_name}': length mismatch ({} vs {})",
        got.len(),
        expected.len()
    );
    assert_eq!(got.len() % row_dim, 0);
    let n_rows = got.len() / row_dim;

    let mut min_cos = f64::INFINITY;
    let mut worst_row = 0usize;
    for r in 0..n_rows {
        let c = row_cosine(
            &got[r * row_dim..(r + 1) * row_dim],
            &expected[r * row_dim..(r + 1) * row_dim],
        );
        if c < min_cos {
            min_cos = c;
            worst_row = r;
        }
    }

    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(g.is_finite(), "{label} tap '{tap_name}': non-finite output {g}");
        let d = (g - e).abs();
        if d > max_abs {
            max_abs = d;
        }
        let ae = e.abs();
        if ae > max_ref {
            max_ref = ae;
        }
    }
    let rel_max = if max_ref > 0.0 { max_abs / max_ref } else { max_abs };

    println!(
        "[{label}] {tap_name:10}: rows={n_rows:4} dim={row_dim:4} min_cos={min_cos:.7} (row {worst_row}) max_abs={max_abs:.6} rel_max={:.5}%",
        rel_max * 100.0
    );

    if tap_name == "out" {
        assert!(
            min_cos > 0.9995,
            "{label} tap '{tap_name}': min row cosine {min_cos:.7} (row {worst_row}) <= 0.9995"
        );
        assert!(
            max_abs < 0.02 * max_ref.max(1e-6),
            "{label} tap '{tap_name}': max_abs {max_abs:.6} >= 2% of max_ref {max_ref:.6}"
        );
    } else {
        assert!(
            min_cos > 0.998,
            "{label} tap '{tap_name}': min row cosine {min_cos:.7} (row {worst_row}) <= 0.998"
        );
        assert!(
            max_abs < 0.02 * max_ref.max(1e-6),
            "{label} tap '{tap_name}': max_abs {max_abs:.6} >= 2% of max_ref {max_ref:.6}"
        );
    }
}

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var(key).unwrap_or_else(|_| panic!("{key} env var required")))
}

fn verify_oracle_case(case_name: &str) {
    let oracle_dir = env_path("AEGON_VISION_ORACLE");
    let models_dir = env_path("AEGON_VISION_MODELS");
    let case_dir = oracle_dir.join(case_name);
    let meta = load_meta(&case_dir);
    let pixels = load_f32(&case_dir.join("input.f32"));

    let weights = VisionWeights::open_gguf(&models_dir.join(&meta.model))
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", meta.model));
    let encoder = VulkanVisionEncoder::load(&weights, None)
        .unwrap_or_else(|e| panic!("failed to load VulkanVisionEncoder: {e}"));
    println!(
        "[oracle {case_name}] device='{}' f16={} weights={:.2} MiB",
        encoder.vk().device_name,
        encoder.using_f16(),
        encoder.weight_bytes() as f64 / (1024.0 * 1024.0),
    );

    let mut recorded: Vec<(String, Vec<f32>)> = Vec::new();
    let embeds = encoder
        .encode_with_taps(&pixels, meta.width, meta.height, &mut |name, vals| {
            recorded.push((name.to_string(), vals.to_vec()));
        })
        .unwrap_or_else(|e| panic!("encode_with_taps failed for {case_name}: {e}"));

    assert_eq!(embeds.grid_w, meta.grid_w);
    assert_eq!(embeds.grid_h, meta.grid_h);
    assert_eq!(embeds.dim, meta.out_dim);
    embeds.validate(meta.out_dim).unwrap();

    let rec_names: Vec<&str> = recorded.iter().map(|(n, _)| n.as_str()).collect();
    let exp_names: Vec<&str> = meta.taps.iter().map(|s| s.as_str()).collect();
    assert_eq!(rec_names, exp_names, "{case_name}: tap sequence mismatch");

    let cfg = encoder.config();
    for (name, got) in &recorded {
        let expected = load_f32(&case_dir.join(format!("{name}.f32")));
        let row_dim = match name.as_str() {
            "out" => meta.out_dim,
            "merged_in" => cfg.hidden_size * cfg.merge * cfg.merge,
            _ => cfg.hidden_size,
        };
        check_tap(&format!("oracle:{case_name}"), name, got, &expected, row_dim);
    }
}

fn verify_model_against_cpu(model_stem: &str) {
    let models_dir = env_path("AEGON_VISION_MODELS");
    let images_dir = env_path("AEGON_VISION_IMAGES");
    let model_file = format!("{model_stem}-mmproj-F16.gguf");
    let weights = VisionWeights::open_gguf(&models_dir.join(&model_file))
        .unwrap_or_else(|e| panic!("failed to open {model_file}: {e}"));

    let shared_vk = Arc::new(VkContext::new().expect("VkContext::new"));
    let t_load = Instant::now();
    let vk_enc = VulkanVisionEncoder::load(&weights, Some(Arc::clone(&shared_vk)))
        .unwrap_or_else(|e| panic!("VulkanVisionEncoder::load failed: {e}"));
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    assert!(Arc::ptr_eq(vk_enc.vk(), &shared_vk));

    let cpu_enc = VisionEncoder::load(&weights, 8).expect("CPU VisionEncoder::load");
    let cfg = vk_enc.config();

    println!(
        "[{model_stem}] device='{}' f16={} load={load_ms:.1} ms weights={:.2} MiB",
        vk_enc.vk().device_name,
        vk_enc.using_f16(),
        vk_enc.weight_bytes() as f64 / (1024.0 * 1024.0),
    );

    // Verify invalid input rejection.
    assert!(vk_enc.encode(&[], 0, 0).is_err());
    assert!(vk_enc.encode(&vec![0.0; 3 * 100 * 100], 100, 100).is_err());

    // 1. Every tap against CPU on all four PPM images across 768x576, portrait, and very wide.
    let cases = [
        ("shapes.ppm", 768usize, 576usize),
        ("newspaper.ppm", 768, 576),
        ("house_portrait.ppm", 288, 576),
        ("menu.ppm", 1152, 192),
    ];

    let mut shapes_768 = Vec::new();
    let mut portrait_288 = Vec::new();

    for (img_name, w, h) in cases {
        let pixels = resize_normalize_ppm(&images_dir.join(img_name), w, h);
        if img_name == "shapes.ppm" {
            shapes_768 = pixels.clone();
        }
        if img_name == "house_portrait.ppm" {
            portrait_288 = pixels.clone();
        }

        let mut cpu_taps: Vec<(String, Vec<f32>)> = Vec::new();
        let cpu_out = cpu_enc
            .encode_with_taps(&pixels, w, h, &mut |name, vals| {
                cpu_taps.push((name.to_string(), vals.to_vec()));
            })
            .unwrap();

        let mut vk_taps: Vec<(String, Vec<f32>)> = Vec::new();
        let vk_out = vk_enc
            .encode_with_taps(&pixels, w, h, &mut |name, vals| {
                vk_taps.push((name.to_string(), vals.to_vec()));
            })
            .unwrap();

        assert_eq!(vk_out.grid_w, cpu_out.grid_w);
        assert_eq!(vk_out.grid_h, cpu_out.grid_h);
        assert_eq!(vk_out.dim, cpu_out.dim);
        assert_eq!(vk_taps.len(), cpu_taps.len());

        let label = format!("{model_stem}:{img_name}@{w}x{h}");
        for ((vn, vv), (cn, cv)) in vk_taps.iter().zip(cpu_taps.iter()) {
            assert_eq!(vn, cn);
            let row_dim = match vn.as_str() {
                "out" => cfg.out_dim,
                "merged_in" => cfg.hidden_size * cfg.merge * cfg.merge,
                _ => cfg.hidden_size,
            };
            check_tap(&label, vn, vv, cv, row_dim);
        }
    }

    // 2. Determinism across two runs and after encoding a different size in between,
    //    plus cold first-image (fresh workspace) and warm second-image timings.
    vk_enc.release_workspace();
    let e1 = vk_enc.encode(&shapes_768, 768, 576).unwrap();
    let p1 = vk_enc.last_profile().unwrap();
    let e2 = vk_enc.encode(&shapes_768, 768, 576).unwrap();
    let p2 = vk_enc.last_profile().unwrap();
    assert_eq!(e1, e2, "{model_stem}: two runs of 768x576 differed");

    let _mid = vk_enc.encode(&portrait_288, 288, 576).unwrap();
    let e3 = vk_enc.encode(&shapes_768, 768, 576).unwrap();
    assert_eq!(
        e1, e3,
        "{model_stem}: output differed after encoding another size in between"
    );
    vk_enc.release_workspace();

    println!(
        "[{model_stem}] 768x576 run1: total={:.2} ms submits={:?}",
        p1.total_ms,
        p1.submit_ms.iter().map(|t| (t * 100.0).round() / 100.0).collect::<Vec<_>>()
    );
    println!(
        "[{model_stem}] 768x576 run2: total={:.2} ms submits={:?}",
        p2.total_ms,
        p2.submit_ms.iter().map(|t| (t * 100.0).round() / 100.0).collect::<Vec<_>>()
    );
    println!(
        "[{model_stem}] peak_gpu_mem={:.2} MiB (weights={:.2} MiB, workspace={:.2} MiB)",
        vk_enc.peak_gpu_bytes() as f64 / (1024.0 * 1024.0),
        vk_enc.weight_bytes() as f64 / (1024.0 * 1024.0),
        (vk_enc.peak_gpu_bytes() - vk_enc.weight_bytes()) as f64 / (1024.0 * 1024.0),
    );
}

#[test]
#[ignore]
fn oracle_gemma4_e2b() {
    verify_oracle_case("gemma4_e2b_96x192");
    verify_oracle_case("gemma4_e2b_768x576");
}

#[test]
#[ignore]
fn oracle_gemma4_e4b() {
    verify_oracle_case("gemma4_e4b_96x192");
}

#[test]
#[ignore]
fn oracle_qwen35_2b() {
    verify_oracle_case("qwen35_2b_96x192");
    verify_oracle_case("qwen35_2b_768x576");
}

#[test]
#[ignore]
fn oracle_qwen35_4b() {
    verify_oracle_case("qwen35_4b_96x192");
}

#[test]
#[ignore]
fn parity_gemma4_e2b() {
    verify_model_against_cpu("gemma-4-E2B");
}

#[test]
#[ignore]
fn parity_gemma4_e4b() {
    verify_model_against_cpu("gemma-4-E4B");
}

#[test]
#[ignore]
fn parity_qwen35_2b() {
    verify_model_against_cpu("Qwen3.5-2B");
}

#[test]
#[ignore]
fn parity_qwen35_4b() {
    verify_model_against_cpu("Qwen3.5-4B");
}
