use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use aegon_core::pack::{PackOptions, PackProfile, pack_file, pack_file_with_vision};
use aegon_core::quant::{f16_to_f32, f32_to_f16};
use aegon_core::vision_model::VisionWeights;
use aegon_core::weights::WeightSource;

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn kv_str(kvs: &mut Vec<(String, Vec<u8>)>, k: &str, v: &str) {
    let mut b = Vec::new();
    b.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut b, v);
    kvs.push((k.to_string(), b));
}

fn kv_u32(kvs: &mut Vec<(String, Vec<u8>)>, k: &str, v: u32) {
    let mut b = Vec::new();
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
    kvs.push((k.to_string(), b));
}

fn build_tiny_gemma4_gguf(path: &Path) {
    let mut kvs: Vec<(String, Vec<u8>)> = Vec::new();
    kv_str(&mut kvs, "general.architecture", "gemma4");
    kv_u32(&mut kvs, "gemma4.block_count", 4);
    kv_u32(&mut kvs, "gemma4.embedding_length", 512);
    kv_u32(&mut kvs, "gemma4.feed_forward_length", 512);
    kv_u32(&mut kvs, "gemma4.attention.head_count", 2);
    kv_u32(&mut kvs, "gemma4.attention.head_count_kv", 1);
    kv_u32(&mut kvs, "gemma4.attention.key_length", 256);
    kv_u32(&mut kvs, "gemma4.attention.key_length_swa", 256);
    kv_u32(&mut kvs, "gemma4.attention.sliding_window", 64);
    kv_u32(&mut kvs, "gemma4.attention.shared_kv_layers", 1);
    kv_u32(&mut kvs, "gemma4.embedding_length_per_layer_input", 0);
    {
        let toks = ["<pad>", "<eos>", "<bos>", "hello", "world", "a", "b", "c"];
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(toks.len() as u64).to_le_bytes());
        for t in toks {
            push_str(&mut b, t);
        }
        kvs.push(("tokenizer.ggml.tokens".to_string(), b));
    }
    kv_u32(&mut kvs, "tokenizer.ggml.bos_token_id", 2);
    kv_u32(&mut kvs, "tokenizer.ggml.eos_token_id", 1);

    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut add_f32 = |name: &str, dims: &[u64], seed: u32| {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = (((i as u32).wrapping_add(seed) as f32) * 0.19).cos() * 0.4;
            data.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name.to_string(), dims.to_vec(), data));
    };

    add_f32("token_embd.weight", &[512, 8], 1);
    add_f32("output_norm.weight", &[512], 2);
    for l in 0..4u32 {
        let s = 10 + l * 20;
        add_f32(&format!("blk.{l}.attn_norm.weight"), &[512], s);
        add_f32(&format!("blk.{l}.post_attention_norm.weight"), &[512], s + 1);
        add_f32(&format!("blk.{l}.ffn_norm.weight"), &[512], s + 2);
        add_f32(&format!("blk.{l}.post_ffw_norm.weight"), &[512], s + 3);
        add_f32(&format!("blk.{l}.layer_output_scale.weight"), &[1], s + 4);
        add_f32(&format!("blk.{l}.attn_q_norm.weight"), &[256], s + 5);
        add_f32(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 6);
        add_f32(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 7);
        if l < 3 {
            add_f32(&format!("blk.{l}.attn_k_norm.weight"), &[256], s + 8);
            add_f32(&format!("blk.{l}.attn_k.weight"), &[512, 256], s + 9);
            add_f32(&format!("blk.{l}.attn_v.weight"), &[512, 256], s + 10);
        }
        add_f32(&format!("blk.{l}.ffn_gate.weight"), &[512, 512], s + 11);
        add_f32(&format!("blk.{l}.ffn_up.weight"), &[512, 512], s + 12);
        add_f32(&format!("blk.{l}.ffn_down.weight"), &[512, 512], s + 13);
    }

    let align = 32usize;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        push_str(&mut hdr, k);
        hdr.extend_from_slice(v);
    }
    let mut rel_off = 0usize;
    let mut rel_offs = Vec::with_capacity(tensors.len());
    for (_, _, data) in &tensors {
        rel_off = (rel_off + align - 1) & !(align - 1);
        rel_offs.push(rel_off as u64);
        rel_off += data.len();
    }
    for ((name, dims, _), &off) in tensors.iter().zip(rel_offs.iter()) {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }
    let pad = ((hdr.len() + align - 1) & !(align - 1)) - hdr.len();
    hdr.resize(hdr.len() + pad, 0);

    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    let mut cur = 0usize;
    for ((_, _, data), &off) in tensors.iter().zip(rel_offs.iter()) {
        let target = off as usize;
        if target > cur {
            f.write_all(&vec![0u8; target - cur]).unwrap();
            cur = target;
        }
        f.write_all(data).unwrap();
        cur += data.len();
    }
    f.flush().unwrap();
}

fn tmp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("aegon_pack_it_{}_{}", std::process::id(), name))
}

#[test]
fn cli_and_library_produce_identical_bytes() {
    let gguf = tmp_path("gemma4_cli_vs_lib.gguf");
    build_tiny_gemma4_gguf(&gguf);
    let bin = env!("CARGO_BIN_EXE_aegon_pack");

    for (profile, flag) in [
        (PackProfile::Q4, "q4"),
        (PackProfile::Q3M, "q3_m"),
        (PackProfile::Q3S, "q3_s"),
    ] {
        let out_lib = tmp_path(&format!("lib_{flag}.aegon"));
        let out_cli = tmp_path(&format!("cli_{flag}.aegon"));

        pack_file(&gguf, &out_lib, &PackOptions::new(profile), &mut |_| true).unwrap();

        let status = Command::new(bin)
            .args(["--profile", flag])
            .arg(&gguf)
            .arg(&out_cli)
            .status()
            .expect("failed to run aegon_pack binary");
        assert!(status.success(), "aegon_pack CLI failed for profile {flag}");

        let bytes_lib = std::fs::read(&out_lib).unwrap();
        let bytes_cli = std::fs::read(&out_cli).unwrap();
        assert_eq!(bytes_lib.len(), bytes_cli.len(), "size mismatch for {flag}");
        assert_eq!(bytes_lib, bytes_cli, "byte mismatch between CLI and library for {flag}");

        let _ = std::fs::remove_file(&out_lib);
        let _ = std::fs::remove_file(&out_cli);
    }

    let _ = std::fs::remove_file(&gguf);
}

fn build_tiny_gemma4_vision_gguf(path: &Path, out_dim: u32) {
    let mut kvs: Vec<(String, Vec<u8>)> = Vec::new();
    kv_str(&mut kvs, "general.architecture", "clip");
    kv_str(&mut kvs, "clip.vision.projector_type", "gemma4v");
    kv_u32(&mut kvs, "clip.vision.embedding_length", 64);
    kv_u32(&mut kvs, "clip.vision.feed_forward_length", 128);
    kv_u32(&mut kvs, "clip.vision.block_count", 1);
    kv_u32(&mut kvs, "clip.vision.attention.head_count", 4);
    kv_u32(&mut kvs, "clip.vision.patch_size", 16);
    kv_u32(&mut kvs, "clip.vision.projection_dim", out_dim);

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let add_f16 = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, name: &str, dims: &[u64], seed: u32| {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (((i as u32).wrapping_add(seed) as f32) * 0.17).sin() * 0.4;
            data.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        tensors.push((name.to_string(), dims.to_vec(), 1u32, data));
    };
    let add_f32 = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, name: &str, dims: &[u64], seed: u32| {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = (((i as u32).wrapping_add(seed) as f32) * 0.11).cos() * 0.3;
            data.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name.to_string(), dims.to_vec(), 0u32, data));
    };

    add_f16(&mut tensors, "mm.input_projection.weight", &[64, out_dim as u64], 1);
    add_f32(&mut tensors, "v.blk.0.ln1.weight", &[64], 2);
    add_f16(&mut tensors, "v.patch_embd.weight", &[16, 16, 3, 64], 3);
    add_f32(&mut tensors, "v.position_embd.weight", &[64, 8, 2], 4);

    let align = 32usize;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        push_str(&mut hdr, k);
        hdr.extend_from_slice(v);
    }
    let mut rel_off = 0usize;
    let mut rel_offs = Vec::with_capacity(tensors.len());
    for (_, _, _, data) in &tensors {
        rel_off = (rel_off + align - 1) & !(align - 1);
        rel_offs.push(rel_off as u64);
        rel_off += data.len();
    }
    for ((name, dims, gtype, _), &off) in tensors.iter().zip(rel_offs.iter()) {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&gtype.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }
    let pad = ((hdr.len() + align - 1) & !(align - 1)) - hdr.len();
    hdr.resize(hdr.len() + pad, 0);

    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    let mut cur = 0usize;
    for ((_, _, _, data), &off) in tensors.iter().zip(rel_offs.iter()) {
        let target = off as usize;
        if target > cur {
            f.write_all(&vec![0u8; target - cur]).unwrap();
            cur = target;
        }
        f.write_all(data).unwrap();
        cur += data.len();
    }
    f.flush().unwrap();
}

#[test]
fn cli_mmproj_flags_match_library() {
    let gguf = tmp_path("gemma4_mmproj_txt.gguf");
    let vis = tmp_path("gemma4_mmproj_vis.gguf");
    let out_lib = tmp_path("gemma4_mmproj_lib.aegon");
    let out_cli_sep = tmp_path("gemma4_mmproj_cli_sep.aegon");
    let out_cli_eq = tmp_path("gemma4_mmproj_cli_eq.aegon");

    build_tiny_gemma4_gguf(&gguf);
    build_tiny_gemma4_vision_gguf(&vis, 512);
    let bin = env!("CARGO_BIN_EXE_aegon_pack");

    pack_file_with_vision(
        &gguf,
        Some(&vis),
        &out_lib,
        &PackOptions::new(PackProfile::Q4),
        &mut |_| true,
    )
    .unwrap();

    let st1 = Command::new(bin)
        .args(["--profile", "q4", "--mmproj"])
        .arg(&vis)
        .arg(&gguf)
        .arg(&out_cli_sep)
        .status()
        .expect("run aegon_pack --mmproj <path>");
    assert!(st1.success());

    let eq_arg = format!("--mmproj={}", vis.display());
    let st2 = Command::new(bin)
        .args(["--profile=q4", &eq_arg])
        .arg(&gguf)
        .arg(&out_cli_eq)
        .status()
        .expect("run aegon_pack --mmproj=<path>");
    assert!(st2.success());

    let bytes_lib = std::fs::read(&out_lib).unwrap();
    assert_eq!(bytes_lib, std::fs::read(&out_cli_sep).unwrap());
    assert_eq!(bytes_lib, std::fs::read(&out_cli_eq).unwrap());

    let ws = WeightSource::open(&out_cli_eq).unwrap();
    let vw = VisionWeights::from_model(&ws).unwrap().expect("embedded vision");
    assert_eq!(vw.tensor_names().len(), 4);

    for p in [gguf, vis, out_lib, out_cli_sep, out_cli_eq] {
        let _ = std::fs::remove_file(&p);
    }
}

/// Pack a real text + mmproj pair and compare every vision tensor against the source GGUF.
/// Set `AEGON_TEST_TEXT_GGUF` and `AEGON_TEST_VISION_GGUF` to run.
#[test]
#[ignore]
fn pack_real_pair_and_compare_every_vision_tensor() {
    let text_gguf = PathBuf::from(
        std::env::var("AEGON_TEST_TEXT_GGUF").expect("set AEGON_TEST_TEXT_GGUF"),
    );
    let vision_gguf = PathBuf::from(
        std::env::var("AEGON_TEST_VISION_GGUF").expect("set AEGON_TEST_VISION_GGUF"),
    );
    let out = tmp_path("real_vision_verify.aegon");

    pack_file_with_vision(
        &text_gguf,
        Some(&vision_gguf),
        &out,
        &PackOptions::new(PackProfile::Q4),
        &mut |_| true,
    )
    .unwrap();

    let src_vw = VisionWeights::open_gguf(&vision_gguf).unwrap();
    let ws = WeightSource::open(&out).unwrap();
    let packed_vw = VisionWeights::from_model(&ws)
        .unwrap()
        .expect("packed file must contain vision encoder");

    assert_eq!(packed_vw.cfg, src_vw.cfg);
    let src_names = src_vw.tensor_names();
    assert_eq!(packed_vw.tensor_names(), src_names);

    for name in &src_names {
        assert_eq!(
            packed_vw.dims(name).unwrap(),
            src_vw.dims(name).unwrap(),
            "dims mismatch for {name}"
        );
        let (src_raw, src_f16) = src_vw.raw(name).unwrap();
        let (dst_raw, dst_f16) = packed_vw.raw(name).unwrap();
        if name == "v.position_embd.weight" && !src_f16 && dst_f16 {
            assert_eq!(dst_raw.len() * 2, src_raw.len());
            let mut max_abs = 0.0f32;
            let mut max_err = 0.0f32;
            for (s, d) in src_raw.chunks_exact(4).zip(dst_raw.chunks_exact(2)) {
                let sv = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                let dh = u16::from_le_bytes([d[0], d[1]]);
                assert_eq!(dh, f32_to_f16(sv), "f16 encoding mismatch in {name}");
                let dv = f16_to_f32(dh);
                max_abs = max_abs.max(sv.abs());
                max_err = max_err.max((sv - dv).abs());
            }
            assert!(
                max_err < 1e-3 * max_abs,
                "{name} rounding error {max_err} >= 1e-3 * {max_abs}"
            );
        } else {
            assert_eq!(dst_f16, src_f16, "dtype mismatch for {name}");
            assert_eq!(dst_raw, src_raw, "byte mismatch for {name}");
        }
    }

    let _ = std::fs::remove_file(&out);
}
