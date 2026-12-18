//! Reference verification of CPU vision encoders against independent Hugging Face
//! `transformers` oracle taps (`AEGON_VISION_ORACLE` + `AEGON_VISION_MODELS`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use aegon_core::vision_model::VisionWeights;
use aegon_cpu::vision::VisionEncoder;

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

fn check_tap(case_name: &str, tap_name: &str, got: &[f32], expected: &[f32], row_dim: usize) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{case_name} tap '{tap_name}': length mismatch ({} vs {})",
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
        "[{case_name}] {tap_name:10}: rows={n_rows:4} dim={row_dim:4} min_cos={min_cos:.7} (row {worst_row}) max_abs={max_abs:.6} rel_max={:.5}%",
        rel_max * 100.0
    );

    assert!(
        min_cos > 0.9999,
        "{case_name} tap '{tap_name}': min row cosine {min_cos:.7} (row {worst_row}) <= 0.9999"
    );
    assert!(
        max_abs < 0.01 * max_ref.max(1e-6),
        "{case_name} tap '{tap_name}': max_abs {max_abs:.6} >= 1% of max_ref {max_ref:.6}"
    );
}

fn verify_case(oracle_dir: &Path, models_dir: &Path, case_name: &str, num_threads: usize) {
    let case_dir = oracle_dir.join(case_name);
    let meta = load_meta(&case_dir);
    let pixels = load_f32(&case_dir.join("input.f32"));

    let weights = VisionWeights::open_gguf(&models_dir.join(&meta.model))
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", meta.model));
    let encoder = VisionEncoder::load(&weights, num_threads)
        .unwrap_or_else(|e| panic!("failed to load VisionEncoder: {e}"));

    let mut recorded: Vec<(String, Vec<f32>)> = Vec::new();
    let t0 = Instant::now();
    let embeds = encoder
        .encode_with_taps(&pixels, meta.width, meta.height, &mut |name, vals| {
            recorded.push((name.to_string(), vals.to_vec()));
        })
        .unwrap_or_else(|e| panic!("encode failed for {case_name}: {e}"));
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[{case_name}] encode_with_taps ({}x{}, {} threads): {:.1} ms",
        meta.width, meta.height, num_threads, elapsed_ms
    );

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
        check_tap(case_name, name, got, &expected, row_dim);
    }
}

fn oracle_and_models() -> (PathBuf, PathBuf) {
    let oracle = PathBuf::from(
        std::env::var("AEGON_VISION_ORACLE").expect("AEGON_VISION_ORACLE env var required"),
    );
    let models = PathBuf::from(
        std::env::var("AEGON_VISION_MODELS").expect("AEGON_VISION_MODELS env var required"),
    );
    (oracle, models)
}

#[test]
#[ignore]
fn gemma4_matches_hf_oracle() {
    let (oracle, models) = oracle_and_models();
    verify_case(&oracle, &models, "gemma4_e2b_96x192", 12);
    verify_case(&oracle, &models, "gemma4_e4b_96x192", 12);
    verify_case(&oracle, &models, "gemma4_e2b_768x576", 12);
}

#[test]
#[ignore]
fn qwen35_matches_hf_oracle() {
    let (oracle, models) = oracle_and_models();
    verify_case(&oracle, &models, "qwen35_2b_96x192", 12);
    verify_case(&oracle, &models, "qwen35_4b_96x192", 12);
    verify_case(&oracle, &models, "qwen35_2b_768x576", 12);
}

#[test]
#[ignore]
fn benchmark_768x576_12_threads() {
    let (oracle, models) = oracle_and_models();
    for case_name in ["gemma4_e2b_768x576", "qwen35_2b_768x576"] {
        let case_dir = oracle.join(case_name);
        let meta = load_meta(&case_dir);
        let pixels = load_f32(&case_dir.join("input.f32"));

        let t_load = Instant::now();
        let weights = VisionWeights::open_gguf(&models.join(&meta.model)).unwrap();
        let encoder = VisionEncoder::load(&weights, 12).unwrap();
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let e1 = encoder.encode(&pixels, meta.width, meta.height).unwrap();
        let ms1 = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let e2 = encoder.encode(&pixels, meta.width, meta.height).unwrap();
        let ms2 = t2.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(e1, e2);
        println!(
            "[bench] {case_name}: load={load_ms:.1} ms, run1={ms1:.1} ms, run2={ms2:.1} ms (tokens={}x{}, dim={})",
            e1.grid_w, e1.grid_h, e1.dim
        );
    }
}
