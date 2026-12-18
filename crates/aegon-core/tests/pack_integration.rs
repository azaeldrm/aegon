use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use aegon_core::pack::{PackOptions, PackProfile, pack_file};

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
        (PackProfile::Q2M, "q2_m"),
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

    // Also verify --hadamard-block 128 parity between CLI and library.
    {
        let out_lib = tmp_path("lib_q2_m_b128.aegon");
        let out_cli = tmp_path("cli_q2_m_b128.aegon");
        let mut opts = PackOptions::new(PackProfile::Q2M);
        opts.had_log2 = 7;
        pack_file(&gguf, &out_lib, &opts, &mut |_| true).unwrap();

        let status = Command::new(bin)
            .args(["--profile", "q2_m", "--hadamard-block", "128"])
            .arg(&gguf)
            .arg(&out_cli)
            .status()
            .expect("failed to run aegon_pack binary");
        assert!(status.success(), "aegon_pack CLI failed for q2_m B=128");

        let bytes_lib = std::fs::read(&out_lib).unwrap();
        let bytes_cli = std::fs::read(&out_cli).unwrap();
        assert_eq!(bytes_lib, bytes_cli, "byte mismatch between CLI and library for q2_m B=128");

        let _ = std::fs::remove_file(&out_lib);
        let _ = std::fs::remove_file(&out_cli);
    }

    let _ = std::fs::remove_file(&gguf);
}
