use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use aegon_core::chat::ChatTemplate;
use aegon_core::config::{ModelArch, Qwen35Config, Qwen4MoeConfig};
use aegon_core::format::{AegonFile, DType};
use aegon_core::gguf_quant::dequantize_gguf_row;
use aegon_core::mtp::detect_mtp_head_from_weights;
use aegon_core::pack::{PackOptions, PackProfile, estimate_pack_plan, pack_file};
use aegon_core::quant::bf16_to_f32;
use aegon_core::weights::{TensorView, WeightSource};

fn tmp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("aegon_hf_qwen_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16;
    rounded.to_le_bytes()
}

fn bf16_vec(n: usize, seed: u32, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let v = (((i as u32).wrapping_mul(17).wrapping_add(seed) as f32) * 0.13).sin() * scale;
        out.extend_from_slice(&f32_to_bf16_le(v));
    }
    out
}

fn bf16_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn f32_vec_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i64_vec_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct StSpec {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn write_safetensors_file(path: &Path, tensors: &[StSpec]) {
    let mut header_entries = Vec::with_capacity(tensors.len());
    let mut off = 0usize;
    for t in tensors {
        let end = off + t.data.len();
        let shape_s: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        header_entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            t.name,
            t.dtype,
            shape_s.join(","),
            off,
            end
        ));
        off = end;
    }
    let mut hdr_json = format!("{{{}}}", header_entries.join(",")).into_bytes();
    while hdr_json.len() % 8 != 0 {
        hdr_json.push(b' ');
    }
    let mut f = File::create(path).unwrap();
    f.write_all(&(hdr_json.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hdr_json).unwrap();
    for t in tensors {
        f.write_all(&t.data).unwrap();
    }
    f.flush().unwrap();
}

fn write_index_json(dir: &Path, mapping: &BTreeMap<String, String>) {
    let entries: Vec<String> = mapping
        .iter()
        .map(|(k, v)| format!("\"{k}\":\"{v}\""))
        .collect();
    let body = format!("{{\"metadata\":{{}},\"weight_map\":{{{}}}}}", entries.join(","));
    fs::write(dir.join("model.safetensors.index.json"), body).unwrap();
}

fn build_gpt2_byte_vocab_entries() -> Vec<(String, u32)> {
    let mut entries = Vec::with_capacity(256);
    let mut extra = 0u32;
    for b in 0..256usize {
        let printable = (b >= b'!' as usize && b <= b'~' as usize)
            || (b >= 0xA1 && b <= 0xAC)
            || (b >= 0xAE && b <= 0xFF);
        let ch = if printable {
            b as u8 as char
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        entries.push((ch.to_string(), b as u32));
    }
    entries
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out
}

fn write_qwen_tokenizer_files(dir: &Path, in_compat_subdir: bool, nfc_normalizer: bool) {
    let target = if in_compat_subdir {
        let sub = dir.join("tokenizer-compat");
        fs::create_dir_all(&sub).unwrap();
        sub
    } else {
        dir.to_path_buf()
    };
    let mut vocab = build_gpt2_byte_vocab_entries();
    vocab.push(("he".into(), 256));
    vocab.push(("ll".into(), 257));
    vocab.push(("hell".into(), 258));
    vocab.push(("hello".into(), 259));
    let vocab_entries: Vec<String> = vocab
        .iter()
        .map(|(k, id)| format!("\"{}\":{id}", json_escape_str(k)))
        .collect();
    let norm = if nfc_normalizer {
        r#"{"type":"NFC"}"#
    } else {
        "null"
    };
    let tok_json = format!(
        r#"{{
  "normalizer": {norm},
  "pre_tokenizer": {{
    "type": "Sequence",
    "pretokenizers": [
      {{"type": "Split", "pattern": {{"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?[\\p{{L}}\\p{{M}}]+|\\p{{N}}| ?[^\\s\\p{{L}}\\p{{M}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}, "behavior": "Isolated", "invert": false}},
      {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}}
    ]
  }},
  "added_tokens": [
    {{"id": 260, "content": "<|endoftext|>", "special": true}},
    {{"id": 261, "content": "<|im_start|>", "special": true}},
    {{"id": 262, "content": "<|im_end|>", "special": true}},
    {{"id": 263, "content": "<think>", "special": false}},
    {{"id": 264, "content": "</think>", "special": false}}
  ],
  "model": {{
    "type": "BPE",
    "vocab": {{{}}},
    "merges": ["h e", "l l", "he ll", "hell o"]
  }}
}}"#,
        vocab_entries.join(",")
    );
    fs::write(target.join("tokenizer.json"), tok_json).unwrap();

    let tok_cfg = r#"{
  "add_bos_token": false,
  "bos_token": null,
  "eos_token": "<|im_end|>",
  "pad_token": "<|endoftext|>",
  "added_tokens_decoder": {
    "260": {"content": "<|endoftext|>", "special": true},
    "261": {"content": "<|im_start|>", "special": true},
    "262": {"content": "<|im_end|>", "special": true},
    "263": {"content": "<think>", "special": false},
    "264": {"content": "</think>", "special": false},
    "265": {"content": "<|audio_start|>", "special": true}
  }
}"#;
    fs::write(dir.join("tokenizer_config.json"), tok_cfg).unwrap();
}

// ---------------------------------------------------------------------------
// Minimal GGUF writer for synthetic parity comparison
// ---------------------------------------------------------------------------

struct GgufBuilder {
    kvs: Vec<(String, Vec<u8>)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }
    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn kv_str(&mut self, k: &str, v: &str) {
        let mut b = Vec::new();
        b.extend_from_slice(&8u32.to_le_bytes());
        Self::push_str(&mut b, v);
        self.kvs.push((k.into(), b));
    }
    fn kv_u32(&mut self, k: &str, v: u32) {
        let mut b = Vec::new();
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push((k.into(), b));
    }
    fn kv_f32(&mut self, k: &str, v: f32) {
        let mut b = Vec::new();
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push((k.into(), b));
    }
    fn kv_bool(&mut self, k: &str, v: bool) {
        let mut b = Vec::new();
        b.extend_from_slice(&7u32.to_le_bytes());
        b.push(u8::from(v));
        self.kvs.push((k.into(), b));
    }
    fn kv_u64_arr(&mut self, k: &str, vals: &[u64]) {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&10u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kvs.push((k.into(), b));
    }
    fn kv_i32_arr(&mut self, k: &str, vals: &[i32]) {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&5u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kvs.push((k.into(), b));
    }
    fn kv_bool_arr(&mut self, k: &str, vals: &[bool]) {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&7u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.push(u8::from(v));
        }
        self.kvs.push((k.into(), b));
    }
    fn kv_str_arr(&mut self, k: &str, vals: &[String]) {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            Self::push_str(&mut b, s);
        }
        self.kvs.push((k.into(), b));
    }
    fn add_qwen_tokenizer(&mut self, vocab_size: usize) {
        let base = build_gpt2_byte_vocab_entries();
        let mut toks: Vec<String> = base.into_iter().map(|(s, _)| s).collect();
        toks.push("he".into());
        toks.push("ll".into());
        toks.push("hell".into());
        toks.push("hello".into());
        toks.push("<|endoftext|>".into());
        toks.push("<|im_start|>".into());
        toks.push("<|im_end|>".into());
        toks.push("<think>".into());
        toks.push("</think>".into());
        toks.push("<|audio_start|>".into());
        let mut types = vec![1i32; toks.len()];
        for id in 260..=265 {
            types[id] = 3;
        }
        while toks.len() < vocab_size {
            let id = toks.len();
            toks.push(format!("[PAD{id}]"));
            types.push(5);
        }
        self.kv_str("tokenizer.ggml.model", "gpt2");
        self.kv_str_arr("tokenizer.ggml.tokens", &toks);
        self.kv_i32_arr("tokenizer.ggml.token_type", &types);
        self.kv_str_arr(
            "tokenizer.ggml.merges",
            &[
                "h e".into(),
                "l l".into(),
                "he ll".into(),
                "hell o".into(),
            ],
        );
        self.kv_u32("tokenizer.ggml.eos_token_id", 262);
        self.kv_bool("tokenizer.ggml.add_bos_token", false);
    }
    fn add_f32(&mut self, name: &str, dims: &[u64], vals: &[f32]) {
        self.tensors
            .push((name.into(), dims.to_vec(), 0u32, f32_vec_bytes(vals)));
    }
    fn add_bf16(&mut self, name: &str, dims: &[u64], bytes: Vec<u8>) {
        self.tensors.push((name.into(), dims.to_vec(), 30u32, bytes));
    }
    fn write(&self, path: &Path) {
        let align = 32usize;
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            Self::push_str(&mut hdr, k);
            hdr.extend_from_slice(v);
        }
        let mut rel_off = 0usize;
        let mut rel_offs = Vec::with_capacity(self.tensors.len());
        for (_, _, _, data) in &self.tensors {
            rel_off = (rel_off + align - 1) & !(align - 1);
            rel_offs.push(rel_off as u64);
            rel_off += data.len();
        }
        for ((name, dims, gtype, _), &off) in self.tensors.iter().zip(rel_offs.iter()) {
            Self::push_str(&mut hdr, name);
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
        for ((_, _, _, data), &off) in self.tensors.iter().zip(rel_offs.iter()) {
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
}

fn perm_bf16_rows(raw: &[u8], rows: usize, cols: usize, prefix_rows: usize, block_rows: usize, perm: &[usize]) -> Vec<u8> {
    let rb = cols * 2;
    let mut out = vec![0u8; rows * rb];
    out[..prefix_rows * rb].copy_from_slice(&raw[..prefix_rows * rb]);
    for (dh, &sh) in perm.iter().enumerate() {
        let s0 = (prefix_rows + sh * block_rows) * rb;
        let d0 = (prefix_rows + dh * block_rows) * rb;
        out[d0..d0 + block_rows * rb].copy_from_slice(&raw[s0..s0 + block_rows * rb]);
    }
    out
}

fn perm_bf16_cols(raw: &[u8], rows: usize, cols: usize, head_dim: usize, perm: &[usize]) -> Vec<u8> {
    let rb = cols * 2;
    let hb = head_dim * 2;
    let mut out = vec![0u8; rows * rb];
    for r in 0..rows {
        for (dh, &sh) in perm.iter().enumerate() {
            let s0 = r * rb + sh * hb;
            let d0 = r * rb + dh * hb;
            out[d0..d0 + hb].copy_from_slice(&raw[s0..s0 + hb]);
        }
    }
    out
}

fn assert_aegon_files_identical(path_a: &Path, path_b: &Path) {
    let fa = AegonFile::open(path_a).unwrap();
    let fb = AegonFile::open(path_b).unwrap();
    assert_eq!(fa.header.arch_id, fb.header.arch_id, "arch_id mismatch");
    assert_eq!(
        std::str::from_utf8(fa.config_bytes()).unwrap(),
        std::str::from_utf8(fb.config_bytes()).unwrap(),
        "config JSON mismatch"
    );
    assert_eq!(fa.tokenizer_bytes(), fb.tokenizer_bytes(), "tokenizer blob mismatch");
    assert_eq!(fa.tensors.len(), fb.tensors.len(), "tensor count mismatch");
    for (ta, tb) in fa.tensors.iter().zip(fb.tensors.iter()) {
        assert_eq!(ta.name, tb.name, "tensor name mismatch");
        assert_eq!(ta.dtype, tb.dtype, "dtype mismatch for {}", ta.name);
        assert_eq!(ta.ndim, tb.ndim, "ndim mismatch for {}", ta.name);
        assert_eq!(ta.shape, tb.shape, "shape mismatch for {}", ta.name);
        assert_eq!(ta.flags, tb.flags, "flags mismatch for {}", ta.name);
        let (_, ba) = fa.tensor(&ta.name).unwrap();
        let (_, bb) = fb.tensor(&tb.name).unwrap();
        assert_eq!(ba, bb, "payload bytes mismatch for {}", ta.name);
    }
}

/// Build a synthetic Qwen3.5 HF safetensors directory AND an equivalent BF16 GGUF,
/// with `n_v = 2 * n_k` (exercising V-head permutation), 4 layers (3 DeltaNet + 1 FullAttn),
/// and skipped vision/MTP tensors.
fn build_synthetic_qwen35_pair(hf_dir: &Path, gguf_path: &Path) {
    let vocab = 272usize;
    let hs = 512usize;
    let inter = 512usize;
    let n_layers = 4usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let head_dim = 128usize;
    let rotary_dim = 32usize;
    let ssm_k_heads = 2usize;
    let ssm_v_heads = 4usize;
    let ssm_state = 64usize;
    let ssm_v_dim = 64usize;
    let ssm_inner = ssm_v_heads * ssm_v_dim; // 256
    let qk_rows = 2 * ssm_k_heads * ssm_state; // 256
    let qkv_dim = qk_rows + ssm_inner; // 512
    let conv_k = 4usize;
    let v_perm = [0usize, 2, 1, 3]; // n_k=2, n_v=4 -> ratio=2

    let cfg_json = format!(
        r#"{{
  "model_type": "qwen3_5",
  "text_config": {{
    "attention_bias": false,
    "attn_output_gate": true,
    "eos_token_id": 260,
    "full_attention_interval": 4,
    "head_dim": {head_dim},
    "hidden_act": "silu",
    "hidden_size": {hs},
    "intermediate_size": {inter},
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": {conv_k},
    "linear_key_head_dim": {ssm_state},
    "linear_num_key_heads": {ssm_k_heads},
    "linear_num_value_heads": {ssm_v_heads},
    "linear_value_head_dim": {ssm_v_dim},
    "mlp_only_layers": [],
    "model_type": "qwen3_5_text",
    "num_attention_heads": {n_heads},
    "num_hidden_layers": {n_layers},
    "num_key_value_heads": {n_kv},
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": true,
    "vocab_size": {vocab},
    "rope_parameters": {{
      "mrope_interleaved": true,
      "mrope_section": [6, 5, 5],
      "rope_type": "default",
      "rope_theta": 10000000,
      "partial_rotary_factor": 0.25
    }}
  }},
  "tie_word_embeddings": true
}}"#
    );
    fs::write(hf_dir.join("config.json"), cfg_json).unwrap();
    write_qwen_tokenizer_files(hf_dir, false, true);

    let mut st: Vec<StSpec> = Vec::new();
    let mut gb = GgufBuilder::new();
    gb.kv_str("general.architecture", "qwen35");
    gb.kv_u32("qwen35.block_count", n_layers as u32);
    gb.kv_u32("qwen35.embedding_length", hs as u32);
    gb.kv_u32("qwen35.feed_forward_length", inter as u32);
    gb.kv_u32("qwen35.full_attention_interval", 4);
    gb.kv_u32("qwen35.attention.head_count", n_heads as u32);
    gb.kv_u32("qwen35.attention.head_count_kv", n_kv as u32);
    gb.kv_u32("qwen35.attention.key_length", head_dim as u32);
    gb.kv_u32("qwen35.rope.dimension_count", rotary_dim as u32);
    gb.kv_u64_arr("qwen35.rope.dimension_sections", &[6, 5, 5, 0]);
    gb.kv_f32("qwen35.rope.freq_base", 10_000_000.0);
    gb.kv_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6);
    gb.kv_u32("qwen35.ssm.conv_kernel", conv_k as u32);
    gb.kv_u32("qwen35.ssm.state_size", ssm_state as u32);
    gb.kv_u32("qwen35.ssm.group_count", ssm_k_heads as u32);
    gb.kv_u32("qwen35.ssm.time_step_rank", ssm_v_heads as u32);
    gb.kv_u32("qwen35.ssm.inner_size", ssm_inner as u32);
    gb.add_qwen_tokenizer(vocab);

    let emb = bf16_vec(vocab * hs, 1, 0.3);
    st.push(StSpec {
        name: "model.language_model.embed_tokens.weight".into(),
        dtype: "BF16",
        shape: vec![vocab, hs],
        data: emb.clone(),
    });
    gb.add_bf16("token_embd.weight", &[hs as u64, vocab as u64], emb);

    let onorm = bf16_vec(hs, 2, 0.2);
    let onorm_p1: Vec<f32> = bf16_to_f32_vec(&onorm).into_iter().map(|v| v + 1.0).collect();
    st.push(StSpec {
        name: "model.language_model.norm.weight".into(),
        dtype: "BF16",
        shape: vec![hs],
        data: onorm,
    });
    gb.add_f32("output_norm.weight", &[hs as u64], &onorm_p1);

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        let bp = format!("blk.{l}");
        let s = (l as u32 + 1) * 100;

        for (hf_s, g_s, sd) in [
            ("input_layernorm.weight", "attn_norm.weight", s),
            ("post_attention_layernorm.weight", "post_attention_norm.weight", s + 1),
        ] {
            let raw = bf16_vec(hs, sd, 0.25);
            let p1: Vec<f32> = bf16_to_f32_vec(&raw).into_iter().map(|v| v + 1.0).collect();
            st.push(StSpec {
                name: format!("{lp}.{hf_s}"),
                dtype: "BF16",
                shape: vec![hs],
                data: raw,
            });
            gb.add_f32(&format!("{bp}.{g_s}"), &[hs as u64], &p1);
        }

        if (l + 1) % 4 == 0 {
            let q = bf16_vec(n_heads * head_dim * 2 * hs, s + 2, 0.3);
            let k = bf16_vec(n_kv * head_dim * hs, s + 3, 0.3);
            let v = bf16_vec(n_kv * head_dim * hs, s + 4, 0.3);
            let o = bf16_vec(hs * n_heads * head_dim, s + 5, 0.3);
            st.push(StSpec { name: format!("{lp}.self_attn.q_proj.weight"), dtype: "BF16", shape: vec![n_heads * head_dim * 2, hs], data: q.clone() });
            st.push(StSpec { name: format!("{lp}.self_attn.k_proj.weight"), dtype: "BF16", shape: vec![n_kv * head_dim, hs], data: k.clone() });
            st.push(StSpec { name: format!("{lp}.self_attn.v_proj.weight"), dtype: "BF16", shape: vec![n_kv * head_dim, hs], data: v.clone() });
            st.push(StSpec { name: format!("{lp}.self_attn.o_proj.weight"), dtype: "BF16", shape: vec![hs, n_heads * head_dim], data: o.clone() });
            gb.add_bf16(&format!("{bp}.attn_q.weight"), &[hs as u64, (n_heads * head_dim * 2) as u64], q);
            gb.add_bf16(&format!("{bp}.attn_k.weight"), &[hs as u64, (n_kv * head_dim) as u64], k);
            gb.add_bf16(&format!("{bp}.attn_v.weight"), &[hs as u64, (n_kv * head_dim) as u64], v);
            gb.add_bf16(&format!("{bp}.attn_output.weight"), &[(n_heads * head_dim) as u64, hs as u64], o);

            for (hf_s, g_s, sd) in [
                ("self_attn.q_norm.weight", "attn_q_norm.weight", s + 6),
                ("self_attn.k_norm.weight", "attn_k_norm.weight", s + 7),
            ] {
                let raw = bf16_vec(head_dim, sd, 0.2);
                let p1: Vec<f32> = bf16_to_f32_vec(&raw).into_iter().map(|v| v + 1.0).collect();
                st.push(StSpec { name: format!("{lp}.{hf_s}"), dtype: "BF16", shape: vec![head_dim], data: raw });
                gb.add_f32(&format!("{bp}.{g_s}"), &[head_dim as u64], &p1);
            }
        } else {
            let qkv = bf16_vec(qkv_dim * hs, s + 2, 0.3);
            let z = bf16_vec(ssm_inner * hs, s + 3, 0.3);
            let out_w = bf16_vec(hs * ssm_inner, s + 4, 0.3);
            let in_a = bf16_vec(ssm_v_heads * hs, s + 5, 0.2);
            let in_b = bf16_vec(ssm_v_heads * hs, s + 6, 0.2);
            let conv = bf16_vec(qkv_dim * conv_k, s + 7, 0.15);
            let a_log: Vec<f32> = (0..ssm_v_heads).map(|i| -0.5 + (i as f32) * 0.4).collect();
            let dt = bf16_vec(ssm_v_heads, s + 8, 1.5);
            let snorm: Vec<f32> = (0..ssm_v_dim).map(|i| 0.8 + (i as f32) * 0.003).collect();

            st.push(StSpec { name: format!("{lp}.linear_attn.in_proj_qkv.weight"), dtype: "BF16", shape: vec![qkv_dim, hs], data: qkv.clone() });
            st.push(StSpec { name: format!("{lp}.linear_attn.in_proj_z.weight"), dtype: "BF16", shape: vec![ssm_inner, hs], data: z.clone() });
            st.push(StSpec { name: format!("{lp}.linear_attn.out_proj.weight"), dtype: "BF16", shape: vec![hs, ssm_inner], data: out_w.clone() });
            st.push(StSpec { name: format!("{lp}.linear_attn.in_proj_a.weight"), dtype: "BF16", shape: vec![ssm_v_heads, hs], data: in_a.clone() });
            st.push(StSpec { name: format!("{lp}.linear_attn.in_proj_b.weight"), dtype: "BF16", shape: vec![ssm_v_heads, hs], data: in_b.clone() });
            st.push(StSpec { name: format!("{lp}.linear_attn.conv1d.weight"), dtype: "BF16", shape: vec![qkv_dim, 1, conv_k], data: conv.clone() });
            st.push(StSpec { name: format!("{lp}.linear_attn.A_log"), dtype: "F32", shape: vec![ssm_v_heads], data: f32_vec_bytes(&a_log) });
            st.push(StSpec { name: format!("{lp}.linear_attn.dt_bias"), dtype: "BF16", shape: vec![ssm_v_heads], data: dt.clone() });
            st.push(StSpec { name: format!("{lp}.linear_attn.norm.weight"), dtype: "F32", shape: vec![ssm_v_dim], data: f32_vec_bytes(&snorm) });

            let g_qkv = perm_bf16_rows(&qkv, qkv_dim, hs, qk_rows, ssm_v_dim, &v_perm);
            let g_z = perm_bf16_rows(&z, ssm_inner, hs, 0, ssm_v_dim, &v_perm);
            let g_out = perm_bf16_cols(&out_w, hs, ssm_inner, ssm_v_dim, &v_perm);
            let g_a = perm_bf16_rows(&in_a, ssm_v_heads, hs, 0, 1, &v_perm);
            let g_b = perm_bf16_rows(&in_b, ssm_v_heads, hs, 0, 1, &v_perm);
            let g_conv_bf = perm_bf16_rows(&conv, qkv_dim, conv_k, qk_rows, ssm_v_dim, &v_perm);
            let g_conv = bf16_to_f32_vec(&g_conv_bf);
            let g_ssm_a: Vec<f32> = v_perm.iter().map(|&i| -a_log[i].exp()).collect();
            let dt_f32 = bf16_to_f32_vec(&dt);
            let g_dt: Vec<f32> = v_perm.iter().map(|&i| dt_f32[i]).collect();

            gb.add_bf16(&format!("{bp}.attn_qkv.weight"), &[hs as u64, qkv_dim as u64], g_qkv);
            gb.add_bf16(&format!("{bp}.attn_gate.weight"), &[hs as u64, ssm_inner as u64], g_z);
            gb.add_bf16(&format!("{bp}.ssm_out.weight"), &[ssm_inner as u64, hs as u64], g_out);
            gb.add_bf16(&format!("{bp}.ssm_alpha.weight"), &[hs as u64, ssm_v_heads as u64], g_a);
            gb.add_bf16(&format!("{bp}.ssm_beta.weight"), &[hs as u64, ssm_v_heads as u64], g_b);
            gb.add_f32(&format!("{bp}.ssm_conv1d.weight"), &[conv_k as u64, qkv_dim as u64], &g_conv);
            gb.add_f32(&format!("{bp}.ssm_a"), &[ssm_v_heads as u64], &g_ssm_a);
            gb.add_f32(&format!("{bp}.ssm_dt.bias"), &[ssm_v_heads as u64], &g_dt);
            gb.add_f32(&format!("{bp}.ssm_norm.weight"), &[ssm_v_dim as u64], &snorm);
        }

        for (hf_s, g_s, r, c, sd) in [
            ("mlp.gate_proj.weight", "ffn_gate.weight", inter, hs, s + 20),
            ("mlp.up_proj.weight", "ffn_up.weight", inter, hs, s + 21),
            ("mlp.down_proj.weight", "ffn_down.weight", hs, inter, s + 22),
        ] {
            let raw = bf16_vec(r * c, sd, 0.3);
            st.push(StSpec { name: format!("{lp}.{hf_s}"), dtype: "BF16", shape: vec![r, c], data: raw.clone() });
            gb.add_bf16(&format!("{bp}.{g_s}"), &[c as u64, r as u64], raw);
        }
    }

    // Intentionally skipped vision + MTP tensors
    st.push(StSpec { name: "model.visual.pos_embed.weight".into(), dtype: "BF16", shape: vec![4, 4], data: bf16_vec(16, 900, 0.1) });
    st.push(StSpec { name: "mtp.fc.weight".into(), dtype: "BF16", shape: vec![4, 4], data: bf16_vec(16, 901, 0.1) });

    write_safetensors_file(&hf_dir.join("model.safetensors"), &st);
    gb.write(gguf_path);
}

/// Build a synthetic sharded Qwen4-MoE HF folder AND an equivalent BF16 GGUF, exercising:
/// - 2 safetensors shards + index json
/// - `ple_layer_ids: [2]` -> layer 1, 4 numeric ngram shards (`shard_0..3`), `I64` PLE metadata
/// - hyper-connection `down + inject` concatenation & `+1.0` norms
/// - DeltaNet with `n_v = 2 * n_k` V-head perm, `in_proj_qkv + in_proj_z`, `in_proj_b + in_proj_a`
/// - Full attention + skipped `indexer.*`
/// - `gate_up_proj` split into `ffn_gate_exps` / `ffn_up_exps` + `down_proj`
/// - `tokenizer-compat/tokenizer.json`, skipped vision + MTP tensors
fn build_synthetic_qwen4_moe_pair(hf_dir: &Path, gguf_path: &Path) {
    let vocab = 272usize;
    let hs = 128usize;
    let hc_cnt = 4usize;
    let hc_hs = hc_cnt * hs; // 512
    let hc_lr = 64usize;
    let n_layers = 4usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let head_dim = 64usize;
    let rotary_dim = 16usize;
    let ssm_k_heads = 2usize;
    let ssm_v_heads = 4usize;
    let ssm_state = 32usize;
    let ssm_v_dim = 32usize;
    let ssm_inner = ssm_v_heads * ssm_v_dim; // 128
    let qk_rows = 2 * ssm_k_heads * ssm_state; // 128
    let qkv_dim = qk_rows + ssm_inner; // 256
    let conv_k = 4usize;
    let v_perm = [0usize, 2, 1, 3];
    let n_exp = 4usize;
    let top_k = 2usize;
    let moe_inter = 64usize;
    let sh_inter = 64usize;
    let idx_n_heads = 2usize;
    let idx_head_dim = 32usize;
    let ple_ngram = 3usize;
    let ple_hpn = 2usize; // (3-1)*2 = 4 heads
    let ple_hdim = 32usize; // ple_embed_dim = 128
    let ple_embed_dim = (ple_ngram - 1) * ple_hpn * ple_hdim;
    let ple_shards = 4usize;
    let ple_rows_per_shard = 16usize; // 64 total rows
    let ple_mults = [101i64, 203, 307];
    let ple_offsets = [0i64, 15, 31, 47];
    let ple_vsizes = [15i64, 16, 16, 17];

    let cfg_json = format!(
        r#"{{
  "model_type": "qwen4_moe",
  "text_config": {{
    "attention_bias": false,
    "bos_token_id": 260,
    "eos_token_id": 260,
    "full_attention_interval": 4,
    "hc_count": {hc_cnt},
    "hc_lowrank": {hc_lr},
    "head_dim": {head_dim},
    "heads_per_ngram": {ple_hpn},
    "hidden_act": "silu",
    "hidden_size": {hs},
    "indexer_budget": 128,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": {idx_head_dim},
    "indexer_kv_heads": 1,
    "indexer_n_heads": {idx_n_heads},
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": {conv_k},
    "linear_key_head_dim": {ssm_state},
    "linear_num_key_heads": {ssm_k_heads},
    "linear_num_value_heads": {ssm_v_heads},
    "linear_value_head_dim": {ssm_v_dim},
    "model_type": "qwen4_moe_text",
    "moe_intermediate_size": {moe_inter},
    "ngram_size": {ple_ngram},
    "num_attention_heads": {n_heads},
    "num_experts": {n_exp},
    "num_experts_per_tok": {top_k},
    "num_hidden_layers": {n_layers},
    "num_key_value_heads": {n_kv},
    "output_gate_type": "sigmoid",
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": {conv_k},
    "ple_embed_dim": {ple_embed_dim},
    "ple_layer_ids": [2],
    "rms_norm_eps": 1e-6,
    "rope_parameters": {{
      "mrope_interleaved": true,
      "mrope_section": [3, 3, 2],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000,
      "rope_type": "default"
    }},
    "shared_expert_intermediate_size": {sh_inter},
    "split_ngram_parts": {ple_shards},
    "tie_word_embeddings": false,
    "vocab_size": {vocab}
  }},
  "tie_word_embeddings": false
}}"#
    );
    fs::write(hf_dir.join("config.json"), cfg_json).unwrap();
    fs::write(
        hf_dir.join("generation_config.json"),
        r#"{"bos_token_id": 260, "eos_token_id": [262, 260]}"#,
    )
    .unwrap();
    write_qwen_tokenizer_files(hf_dir, true, false);

    let mut shard0: Vec<StSpec> = Vec::new();
    let mut shard1: Vec<StSpec> = Vec::new();
    let mut gb = GgufBuilder::new();
    gb.kv_str("general.architecture", "qwen4exp");
    gb.kv_u32("qwen4exp.block_count", n_layers as u32);
    gb.kv_u32("qwen4exp.embedding_length", hs as u32);
    gb.kv_u32("qwen4exp.hyper_connection.count", hc_cnt as u32);
    gb.kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32);
    gb.kv_u32("qwen4exp.attention.head_count", n_heads as u32);
    gb.kv_u32("qwen4exp.attention.head_count_kv", n_kv as u32);
    gb.kv_u32("qwen4exp.attention.key_length", head_dim as u32);
    gb.kv_u32("qwen4exp.rope.dimension_count", rotary_dim as u32);
    gb.kv_f32("qwen4exp.rope.freq_base", 10_000_000.0);
    gb.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    gb.kv_bool_arr("qwen4exp.attention.recurrent_layers", &[true, true, true, false]);
    gb.kv_u32("qwen4exp.attention.indexer.head_count", idx_n_heads as u32);
    gb.kv_u32("qwen4exp.attention.indexer.key_length", idx_head_dim as u32);
    gb.kv_u32("qwen4exp.attention.indexer.top_k", 128);
    gb.kv_u64_arr("qwen4exp.attention.compress_ratios", &[0, 0, 0, 4]);
    gb.kv_u32("qwen4exp.ssm.conv_kernel", conv_k as u32);
    gb.kv_u32("qwen4exp.ssm.state_size", ssm_state as u32);
    gb.kv_u32("qwen4exp.ssm.group_count", ssm_k_heads as u32);
    gb.kv_u32("qwen4exp.ssm.time_step_rank", ssm_v_heads as u32);
    gb.kv_u32("qwen4exp.ssm.inner_size", ssm_inner as u32);
    gb.kv_u32("qwen4exp.expert_count", n_exp as u32);
    gb.kv_u32("qwen4exp.expert_used_count", top_k as u32);
    gb.kv_u32("qwen4exp.expert_feed_forward_length", moe_inter as u32);
    gb.kv_u32("qwen4exp.expert_shared_feed_forward_length", sh_inter as u32);
    gb.kv_u64_arr("qwen4exp.ple.layers", &[1]);
    gb.kv_u32("qwen4exp.ple.ngram_size", ple_ngram as u32);
    gb.kv_u32("qwen4exp.ple.heads_per_ngram", ple_hpn as u32);
    gb.kv_u32("qwen4exp.embedding_length_per_layer_input", ple_hdim as u32);
    gb.kv_u32("qwen4exp.ple.conv_kernel", conv_k as u32);
    gb.kv_u32("qwen4exp.ple.eos_token_id", 260);
    gb.kv_u64_arr("qwen4exp.ple.layer_multipliers", &[101, 203, 307]);
    gb.kv_u64_arr("qwen4exp.ple.head_offsets", &[0, 15, 31, 47]);
    gb.kv_u64_arr("qwen4exp.ple.head_vocab_sizes", &[15, 16, 16, 17]);
    gb.add_qwen_tokenizer(vocab);

    let emb = bf16_vec(vocab * hs, 1, 0.3);
    shard0.push(StSpec { name: "model.language_model.embed_tokens.weight".into(), dtype: "BF16", shape: vec![vocab, hs], data: emb.clone() });
    gb.add_bf16("token_embd.weight", &[hs as u64, vocab as u64], emb);

    let lm = bf16_vec(vocab * hs, 2, 0.3);
    shard0.push(StSpec { name: "lm_head.weight".into(), dtype: "BF16", shape: vec![vocab, hs], data: lm.clone() });
    gb.add_bf16("output.weight", &[hs as u64, vocab as u64], lm);

    let ohc_n = bf16_vec(hc_hs, 3, 0.2);
    let ohc_n_p1: Vec<f32> = bf16_to_f32_vec(&ohc_n).into_iter().map(|v| v + 1.0).collect();
    shard0.push(StSpec { name: "model.language_model.hyper_connection_mixer.hc_norm.weight".into(), dtype: "BF16", shape: vec![hc_hs], data: ohc_n });
    gb.add_f32("output_hc_norm.weight", &[hc_hs as u64], &ohc_n_p1);

    let ohc_d = bf16_vec(hc_lr * hc_hs, 4, 0.2);
    let ohc_u = bf16_vec(hc_hs * hc_lr, 5, 0.2);
    shard0.push(StSpec { name: "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(), dtype: "BF16", shape: vec![hc_lr, hc_hs], data: ohc_d.clone() });
    shard0.push(StSpec { name: "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(), dtype: "BF16", shape: vec![hc_hs, hc_lr], data: ohc_u.clone() });
    gb.add_bf16("output_hc_down.weight", &[hc_hs as u64, hc_lr as u64], ohc_d);
    gb.add_bf16("output_hc_up.weight", &[hc_lr as u64, hc_hs as u64], ohc_u);

    // 4 engram shards split across shard0 and shard1 (numeric order 0..4)
    let mut engram_all = Vec::with_capacity(ple_shards * ple_rows_per_shard * ple_hdim * 2);
    for s in 0..ple_shards {
        let raw = bf16_vec(ple_rows_per_shard * ple_hdim, 50 + s as u32, 0.25);
        engram_all.extend_from_slice(&raw);
        let spec = StSpec {
            name: format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"),
            dtype: "BF16",
            shape: vec![ple_rows_per_shard, ple_hdim],
            data: raw,
        };
        if s < 2 { shard0.push(spec); } else { shard1.push(spec); }
    }
    gb.add_bf16(
        "per_layer_token_embd.weight",
        &[ple_hdim as u64, (ple_shards * ple_rows_per_shard) as u64],
        engram_all,
    );
    shard1.push(StSpec { name: "model.language_model.layers.1.ple.ple_embedding.layer_multipliers".into(), dtype: "I64", shape: vec![3], data: i64_vec_bytes(&ple_mults) });
    shard1.push(StSpec { name: "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets".into(), dtype: "I64", shape: vec![4], data: i64_vec_bytes(&ple_offsets) });
    shard1.push(StSpec { name: "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes".into(), dtype: "I64", shape: vec![4], data: i64_vec_bytes(&ple_vsizes) });

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        let bp = format!("blk.{l}");
        let sd = (l as u32 + 1) * 100;
        let dst = if l < 2 { &mut shard0 } else { &mut shard1 };

        for (hf_hc, g_hc, off_s) in [
            ("attn_hyper_connection", "hc_attn", 0u32),
            ("mlp_hyper_connection", "hc_ffn", 10u32),
        ] {
            let hn = bf16_vec(hc_hs, sd + off_s, 0.2);
            let hn_p1: Vec<f32> = bf16_to_f32_vec(&hn).into_iter().map(|v| v + 1.0).collect();
            let dn = bf16_vec(hc_lr * hc_hs, sd + off_s + 1, 0.2);
            let inj = bf16_vec(hc_cnt * hc_hs, sd + off_s + 2, 0.2);
            let up = bf16_vec(hc_hs * hc_lr, sd + off_s + 3, 0.2);
            let mut di = Vec::with_capacity(dn.len() + inj.len());
            di.extend_from_slice(&dn);
            di.extend_from_slice(&inj);
            dst.push(StSpec { name: format!("{lp}.{hf_hc}.hc_norm.weight"), dtype: "BF16", shape: vec![hc_hs], data: hn });
            dst.push(StSpec { name: format!("{lp}.{hf_hc}.input_mix_weight_down.weight"), dtype: "BF16", shape: vec![hc_lr, hc_hs], data: dn });
            dst.push(StSpec { name: format!("{lp}.{hf_hc}.block_inject_weight.weight"), dtype: "BF16", shape: vec![hc_cnt, hc_hs], data: inj });
            dst.push(StSpec { name: format!("{lp}.{hf_hc}.input_mix_weight_up.weight"), dtype: "BF16", shape: vec![hc_hs, hc_lr], data: up.clone() });
            gb.add_f32(&format!("{bp}.{g_hc}_norm.weight"), &[hc_hs as u64], &hn_p1);
            gb.add_bf16(&format!("{bp}.{g_hc}_down_inject.weight"), &[hc_hs as u64, (hc_lr + hc_cnt) as u64], di);
            gb.add_bf16(&format!("{bp}.{g_hc}_up.weight"), &[hc_lr as u64, hc_hs as u64], up);
        }

        if l < 3 {
            let qkv = bf16_vec(qkv_dim * hs, sd + 20, 0.3);
            let z = bf16_vec(ssm_inner * hs, sd + 21, 0.3);
            let out_w = bf16_vec(hs * ssm_inner, sd + 22, 0.3);
            let in_a = bf16_vec(ssm_v_heads * hs, sd + 23, 0.2);
            let in_b = bf16_vec(ssm_v_heads * hs, sd + 24, 0.2);
            let conv = bf16_vec(qkv_dim * conv_k, sd + 25, 0.2);
            let a_log = bf16_vec(ssm_v_heads, sd + 26, 0.8);
            let dt = bf16_vec(ssm_v_heads, sd + 27, 1.5);
            let snorm = bf16_vec(ssm_v_dim, sd + 28, 0.3);

            dst.push(StSpec { name: format!("{lp}.linear_attn.in_proj_qkv.weight"), dtype: "BF16", shape: vec![qkv_dim, hs], data: qkv.clone() });
            dst.push(StSpec { name: format!("{lp}.linear_attn.in_proj_z.weight"), dtype: "BF16", shape: vec![ssm_inner, hs], data: z.clone() });
            dst.push(StSpec { name: format!("{lp}.linear_attn.out_proj.weight"), dtype: "BF16", shape: vec![hs, ssm_inner], data: out_w.clone() });
            dst.push(StSpec { name: format!("{lp}.linear_attn.in_proj_a.weight"), dtype: "BF16", shape: vec![ssm_v_heads, hs], data: in_a.clone() });
            dst.push(StSpec { name: format!("{lp}.linear_attn.in_proj_b.weight"), dtype: "BF16", shape: vec![ssm_v_heads, hs], data: in_b.clone() });
            dst.push(StSpec { name: format!("{lp}.linear_attn.conv1d.weight"), dtype: "BF16", shape: vec![qkv_dim, 1, conv_k], data: conv.clone() });
            dst.push(StSpec { name: format!("{lp}.linear_attn.A_log"), dtype: "BF16", shape: vec![ssm_v_heads], data: a_log.clone() });
            dst.push(StSpec { name: format!("{lp}.linear_attn.dt_bias"), dtype: "BF16", shape: vec![ssm_v_heads], data: dt.clone() });
            dst.push(StSpec { name: format!("{lp}.linear_attn.norm.weight"), dtype: "BF16", shape: vec![ssm_v_dim], data: snorm.clone() });

            let mut g_qkvz = perm_bf16_rows(&qkv, qkv_dim, hs, qk_rows, ssm_v_dim, &v_perm);
            g_qkvz.extend_from_slice(&perm_bf16_rows(&z, ssm_inner, hs, 0, ssm_v_dim, &v_perm));
            let mut g_ba = perm_bf16_rows(&in_b, ssm_v_heads, hs, 0, 1, &v_perm);
            g_ba.extend_from_slice(&perm_bf16_rows(&in_a, ssm_v_heads, hs, 0, 1, &v_perm));
            let g_out = perm_bf16_cols(&out_w, hs, ssm_inner, ssm_v_dim, &v_perm);
            let g_conv = bf16_to_f32_vec(&perm_bf16_rows(&conv, qkv_dim, conv_k, qk_rows, ssm_v_dim, &v_perm));
            let a_f32 = bf16_to_f32_vec(&a_log);
            let g_ssm_a: Vec<f32> = v_perm.iter().map(|&i| -a_f32[i].exp()).collect();
            let dt_f32 = bf16_to_f32_vec(&dt);
            let g_dt: Vec<f32> = v_perm.iter().map(|&i| dt_f32[i]).collect();
            let g_sn = bf16_to_f32_vec(&snorm);

            gb.add_bf16(&format!("{bp}.attn_qkv_gate.weight"), &[hs as u64, (qkv_dim + ssm_inner) as u64], g_qkvz);
            gb.add_bf16(&format!("{bp}.ssm_beta_alpha.weight"), &[hs as u64, (2 * ssm_v_heads) as u64], g_ba);
            gb.add_bf16(&format!("{bp}.ssm_out.weight"), &[ssm_inner as u64, hs as u64], g_out);
            gb.add_f32(&format!("{bp}.ssm_conv1d.weight"), &[conv_k as u64, qkv_dim as u64], &g_conv);
            gb.add_f32(&format!("{bp}.ssm_a"), &[ssm_v_heads as u64], &g_ssm_a);
            gb.add_f32(&format!("{bp}.ssm_dt.bias"), &[ssm_v_heads as u64], &g_dt);
            gb.add_f32(&format!("{bp}.ssm_norm.weight"), &[ssm_v_dim as u64], &g_sn);
        } else {
            let q = bf16_vec(n_heads * head_dim * 2 * hs, sd + 20, 0.3);
            let k = bf16_vec(n_kv * head_dim * hs, sd + 21, 0.3);
            let v = bf16_vec(n_kv * head_dim * hs, sd + 22, 0.3);
            let o = bf16_vec(hs * n_heads * head_dim, sd + 23, 0.3);
            dst.push(StSpec { name: format!("{lp}.self_attn.q_proj.weight"), dtype: "BF16", shape: vec![n_heads * head_dim * 2, hs], data: q.clone() });
            dst.push(StSpec { name: format!("{lp}.self_attn.k_proj.weight"), dtype: "BF16", shape: vec![n_kv * head_dim, hs], data: k.clone() });
            dst.push(StSpec { name: format!("{lp}.self_attn.v_proj.weight"), dtype: "BF16", shape: vec![n_kv * head_dim, hs], data: v.clone() });
            dst.push(StSpec { name: format!("{lp}.self_attn.o_proj.weight"), dtype: "BF16", shape: vec![hs, n_heads * head_dim], data: o.clone() });
            gb.add_bf16(&format!("{bp}.attn_q.weight"), &[hs as u64, (n_heads * head_dim * 2) as u64], q);
            gb.add_bf16(&format!("{bp}.attn_k.weight"), &[hs as u64, (n_kv * head_dim) as u64], k);
            gb.add_bf16(&format!("{bp}.attn_v.weight"), &[hs as u64, (n_kv * head_dim) as u64], v);
            gb.add_bf16(&format!("{bp}.attn_output.weight"), &[(n_heads * head_dim) as u64, hs as u64], o);

            for (hf_s, g_s, off) in [
                ("self_attn.q_norm.weight", "attn_q_norm.weight", 24),
                ("self_attn.k_norm.weight", "attn_k_norm.weight", 25),
            ] {
                let raw = bf16_vec(head_dim, sd + off, 0.2);
                let p1: Vec<f32> = bf16_to_f32_vec(&raw).into_iter().map(|v| v + 1.0).collect();
                dst.push(StSpec { name: format!("{lp}.{hf_s}"), dtype: "BF16", shape: vec![head_dim], data: raw });
                gb.add_f32(&format!("{bp}.{g_s}"), &[head_dim as u64], &p1);
            }

            // Indexer tensors (skipped during packing, matching GGUF)
            let iq_rows = idx_n_heads * idx_head_dim;
            let ik_rows = idx_head_dim;
            let iqk = bf16_vec((iq_rows + ik_rows) * hs, sd + 26, 0.2);
            let iqn = bf16_vec(idx_head_dim, sd + 27, 0.2);
            let ikn = bf16_vec(idx_head_dim, sd + 28, 0.2);
            dst.push(StSpec { name: format!("{lp}.self_attn.indexer.index_qk_proj.weight"), dtype: "BF16", shape: vec![iq_rows + ik_rows, hs], data: iqk });
            dst.push(StSpec { name: format!("{lp}.self_attn.indexer.q_layernorm.weight"), dtype: "BF16", shape: vec![idx_head_dim], data: iqn });
            dst.push(StSpec { name: format!("{lp}.self_attn.indexer.k_layernorm.weight"), dtype: "BF16", shape: vec![idx_head_dim], data: ikn });
        }

        // MoE router + shared expert + routed experts
        let rtr = bf16_vec(n_exp * hs, sd + 30, 0.2);
        let sh_rtr = bf16_vec(hs, sd + 31, 0.2);
        let sh_g = bf16_vec(sh_inter * hs, sd + 32, 0.3);
        let sh_u = bf16_vec(sh_inter * hs, sd + 33, 0.3);
        let sh_d = bf16_vec(hs * sh_inter, sd + 34, 0.3);
        dst.push(StSpec { name: format!("{lp}.mlp.gate.weight"), dtype: "BF16", shape: vec![n_exp, hs], data: rtr.clone() });
        dst.push(StSpec { name: format!("{lp}.mlp.shared_expert_gate.weight"), dtype: "BF16", shape: vec![1, hs], data: sh_rtr.clone() });
        dst.push(StSpec { name: format!("{lp}.mlp.shared_expert.gate_proj.weight"), dtype: "BF16", shape: vec![sh_inter, hs], data: sh_g.clone() });
        dst.push(StSpec { name: format!("{lp}.mlp.shared_expert.up_proj.weight"), dtype: "BF16", shape: vec![sh_inter, hs], data: sh_u.clone() });
        dst.push(StSpec { name: format!("{lp}.mlp.shared_expert.down_proj.weight"), dtype: "BF16", shape: vec![hs, sh_inter], data: sh_d.clone() });
        gb.add_f32(&format!("{bp}.ffn_gate_inp.weight"), &[hs as u64, n_exp as u64], &bf16_to_f32_vec(&rtr));
        gb.add_f32(&format!("{bp}.ffn_gate_inp_shexp.weight"), &[hs as u64], &bf16_to_f32_vec(&sh_rtr));
        gb.add_bf16(&format!("{bp}.ffn_gate_shexp.weight"), &[hs as u64, sh_inter as u64], sh_g);
        gb.add_bf16(&format!("{bp}.ffn_up_shexp.weight"), &[hs as u64, sh_inter as u64], sh_u);
        gb.add_bf16(&format!("{bp}.ffn_down_shexp.weight"), &[sh_inter as u64, hs as u64], sh_d);

        // Experts: gate_up_proj [n_exp, 2*moe_inter, hs], down_proj [n_exp, hs, moe_inter]
        let gu_all = bf16_vec(n_exp * 2 * moe_inter * hs, sd + 40, 0.3);
        let dn_all = bf16_vec(n_exp * hs * moe_inter, sd + 41, 0.3);
        let mut g_gate = Vec::with_capacity(n_exp * moe_inter * hs * 2);
        let mut g_up = Vec::with_capacity(n_exp * moe_inter * hs * 2);
        let exp_half_bytes = moe_inter * hs * 2;
        for e in 0..n_exp {
            let base = e * 2 * exp_half_bytes;
            g_gate.extend_from_slice(&gu_all[base..base + exp_half_bytes]);
            g_up.extend_from_slice(&gu_all[base + exp_half_bytes..base + 2 * exp_half_bytes]);
        }
        dst.push(StSpec { name: format!("{lp}.mlp.experts.gate_up_proj"), dtype: "BF16", shape: vec![n_exp, 2 * moe_inter, hs], data: gu_all });
        dst.push(StSpec { name: format!("{lp}.mlp.experts.down_proj"), dtype: "BF16", shape: vec![n_exp, hs, moe_inter], data: dn_all.clone() });
        gb.add_bf16(&format!("{bp}.ffn_gate_exps.weight"), &[hs as u64, moe_inter as u64, n_exp as u64], g_gate);
        gb.add_bf16(&format!("{bp}.ffn_up_exps.weight"), &[hs as u64, moe_inter as u64, n_exp as u64], g_up);
        gb.add_bf16(&format!("{bp}.ffn_down_exps.weight"), &[moe_inter as u64, hs as u64, n_exp as u64], dn_all);

        // PLE weights on layer 1 (from 1-based ple_layer_ids: [2])
        if l == 1 {
            let pk = bf16_vec(hc_hs * ple_embed_dim, sd + 50, 0.25);
            let pv = bf16_vec(hs * ple_embed_dim, sd + 51, 0.25);
            let pnk = bf16_vec(hc_hs, sd + 52, 0.2);
            let pnq = bf16_vec(hc_hs, sd + 53, 0.2);
            let pnc = bf16_vec(hc_hs, sd + 54, 0.2);
            let pconv = bf16_vec(hc_hs * conv_k, sd + 55, 0.2);
            dst.push(StSpec { name: format!("{lp}.ple.key_proj.weight"), dtype: "BF16", shape: vec![hc_hs, ple_embed_dim], data: pk.clone() });
            dst.push(StSpec { name: format!("{lp}.ple.value_proj.weight"), dtype: "BF16", shape: vec![hs, ple_embed_dim], data: pv.clone() });
            dst.push(StSpec { name: format!("{lp}.ple.norm_key.weight"), dtype: "BF16", shape: vec![hc_hs], data: pnk.clone() });
            dst.push(StSpec { name: format!("{lp}.ple.norm_query.weight"), dtype: "BF16", shape: vec![hc_hs], data: pnq.clone() });
            dst.push(StSpec { name: format!("{lp}.ple.norm_conv.weight"), dtype: "BF16", shape: vec![hc_hs], data: pnc.clone() });
            dst.push(StSpec { name: format!("{lp}.ple.conv1d.weight"), dtype: "BF16", shape: vec![hc_hs, 1, conv_k], data: pconv.clone() });
            gb.add_bf16(&format!("{bp}.ple_key.weight"), &[ple_embed_dim as u64, hc_hs as u64], pk);
            gb.add_bf16(&format!("{bp}.ple_value.weight"), &[ple_embed_dim as u64, hs as u64], pv);
            gb.add_f32(&format!("{bp}.ple_norm_key.weight"), &[hc_hs as u64], &bf16_to_f32_vec(&pnk).into_iter().map(|v| v + 1.0).collect::<Vec<_>>());
            gb.add_f32(&format!("{bp}.ple_norm_query.weight"), &[hc_hs as u64], &bf16_to_f32_vec(&pnq).into_iter().map(|v| v + 1.0).collect::<Vec<_>>());
            gb.add_f32(&format!("{bp}.ple_norm_conv.weight"), &[hc_hs as u64], &bf16_to_f32_vec(&pnc).into_iter().map(|v| v + 1.0).collect::<Vec<_>>());
            gb.add_f32(&format!("{bp}.ple_conv1d.weight"), &[conv_k as u64, hc_hs as u64], &bf16_to_f32_vec(&pconv));
        }
    }

    // Intentionally skipped vision + MTP tensors
    shard1.push(StSpec { name: "model.visual.blocks.0.attn.qkv.weight".into(), dtype: "BF16", shape: vec![4, 4], data: bf16_vec(16, 910, 0.1) });
    shard1.push(StSpec { name: "mtp.layers.0.mlp.gate.weight".into(), dtype: "BF16", shape: vec![4, 4], data: bf16_vec(16, 911, 0.1) });

    let mut wm = BTreeMap::new();
    for t in &shard0 {
        wm.insert(t.name.clone(), "model-00001-of-00002.safetensors".into());
    }
    for t in &shard1 {
        wm.insert(t.name.clone(), "model-00002-of-00002.safetensors".into());
    }
    write_safetensors_file(&hf_dir.join("model-00001-of-00002.safetensors"), &shard0);
    write_safetensors_file(&hf_dir.join("model-00002-of-00002.safetensors"), &shard1);
    write_index_json(hf_dir, &wm);
    gb.write(gguf_path);
}

#[test]
fn weight_source_open_rejects_hf_directory() {
    let dir = tmp_dir("reject_dir");
    let gguf = dir.join("dummy.gguf");
    let hf_dir = dir.join("hf");
    fs::create_dir_all(&hf_dir).unwrap();
    build_synthetic_qwen35_pair(&hf_dir, &gguf);

    let err = WeightSource::open(&hf_dir)
        .err()
        .expect("WeightSource::open must reject a directory");
    assert!(
        err.contains("directory"),
        "expected clear directory rejection message, got: {err}"
    );

    let ws = WeightSource::open_hf_dir(&hf_dir).expect("open_hf_dir must succeed");
    assert_eq!(ws.arch(), ModelArch::Qwen35);
    assert!(detect_mtp_head_from_weights(&ws, 4).is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_qwen35_hf_pack_bit_identical_to_gguf() {
    let dir = tmp_dir("qwen35_parity");
    let hf_dir = dir.join("hf");
    fs::create_dir_all(&hf_dir).unwrap();
    let gguf = dir.join("qwen35.gguf");
    build_synthetic_qwen35_pair(&hf_dir, &gguf);

    let est = estimate_pack_plan(&hf_dir, &PackOptions::new(PackProfile::Q4)).unwrap();
    assert_eq!(est.arch, ModelArch::Qwen35);
    let sk = est.skipped.unwrap();
    assert_eq!(sk.vision_tensors, 1);
    assert_eq!(sk.mtp_tensors, 1);

    for profile in [PackProfile::Q4, PackProfile::Q3M, PackProfile::Q2M] {
        let out_hf = dir.join(format!("hf_{}.aegon", profile.as_str()));
        let out_gguf = dir.join(format!("gguf_{}.aegon", profile.as_str()));
        pack_file(&hf_dir, &out_hf, &PackOptions::new(profile), &mut |_| true).unwrap();
        pack_file(&gguf, &out_gguf, &PackOptions::new(profile), &mut |_| true).unwrap();
        assert_aegon_files_identical(&out_hf, &out_gguf);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_qwen4_moe_hf_pack_bit_identical_to_gguf() {
    let dir = tmp_dir("qwen4_parity");
    let hf_dir = dir.join("hf");
    fs::create_dir_all(&hf_dir).unwrap();
    let gguf = dir.join("qwen4.gguf");
    build_synthetic_qwen4_moe_pair(&hf_dir, &gguf);

    let ws_hf = WeightSource::open_hf_dir(&hf_dir).unwrap();
    assert_eq!(ws_hf.arch(), ModelArch::Qwen4Moe);
    assert!(detect_mtp_head_from_weights(&ws_hf, 4).is_none());
    let cfg = ws_hf.load_qwen4_moe_config().unwrap();
    assert_eq!(cfg.ple_layers, vec![1]);
    assert_eq!(cfg.ple_layer_multipliers, vec![101, 203, 307]);
    assert_eq!(cfg.ple_head_offsets, vec![0, 15, 31, 47]);
    assert_eq!(cfg.ple_head_vocab_sizes, vec![15, 16, 16, 17]);

    let est = estimate_pack_plan(&hf_dir, &PackOptions::new(PackProfile::Q3M)).unwrap();
    assert_eq!(est.arch, ModelArch::Qwen4Moe);
    let sk = est.skipped.unwrap();
    assert_eq!(sk.vision_tensors, 1);
    assert_eq!(sk.mtp_tensors, 1);
    assert_eq!(sk.indexer_tensors, 3);
    assert_eq!(sk.ple_meta_tensors, 3);

    for profile in [PackProfile::Q4, PackProfile::Q3M, PackProfile::Q2M] {
        let out_hf = dir.join(format!("hf_{}.aegon", profile.as_str()));
        let out_gguf = dir.join(format!("gguf_{}.aegon", profile.as_str()));
        let opts = PackOptions::new(profile);
        pack_file(&hf_dir, &out_hf, &opts, &mut |_| true).unwrap();
        pack_file(&gguf, &out_gguf, &opts, &mut |_| true).unwrap();
        assert_aegon_files_identical(&out_hf, &out_gguf);
        let af = AegonFile::open(&out_hf).unwrap();
        if profile == PackProfile::Q3M {
            assert_eq!(af.tensors.len(), est.planned_tensor_count);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hf_qwen_rejects_unconsumed_tensor_and_unsupported_configs() {
    let dir = tmp_dir("qwen_rejects");
    let hf_dir = dir.join("hf");
    fs::create_dir_all(&hf_dir).unwrap();
    let gguf = dir.join("qwen35.gguf");
    build_synthetic_qwen35_pair(&hf_dir, &gguf);

    // 1. Add an unexpected unconsumed tensor -> must fail clearly
    let bad_st = hf_dir.join("model.safetensors");
    let orig_bytes = fs::read(&bad_st).unwrap();
    let hdr_len = u64::from_le_bytes(orig_bytes[0..8].try_into().unwrap()) as usize;
    let hdr_str = std::str::from_utf8(&orig_bytes[8..8 + hdr_len]).unwrap().trim();
    let data_len = orig_bytes.len() - 8 - hdr_len;
    let new_hdr_str = format!(
        "{},\"model.language_model.unexpected_extra.weight\":{{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[{},{}]}}}}",
        &hdr_str[..hdr_str.len() - 1],
        data_len,
        data_len + 8
    );
    let mut new_hdr = new_hdr_str.into_bytes();
    while new_hdr.len() % 8 != 0 {
        new_hdr.push(b' ');
    }
    let mut patched = Vec::new();
    patched.extend_from_slice(&(new_hdr.len() as u64).to_le_bytes());
    patched.extend_from_slice(&new_hdr);
    patched.extend_from_slice(&orig_bytes[8 + hdr_len..]);
    patched.extend_from_slice(&[0u8; 8]);
    fs::write(&bad_st, patched).unwrap();

    let err = WeightSource::open_hf_dir(&hf_dir)
        .err()
        .expect("must reject unconsumed tensor");
    assert!(
        err.contains("unexpected_extra"),
        "expected unconsumed tensor name in error, got: {err}"
    );
    // Restore safetensors
    fs::write(&bad_st, orig_bytes).unwrap();

    // 2. Reject unsupported config settings
    let good_cfg = fs::read_to_string(hf_dir.join("config.json")).unwrap();
    for (needle, repl, expect_sub) in [
        ("\"attention_bias\": false", "\"attention_bias\": true", "attention_bias"),
        ("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"", "hidden_act"),
        ("\"mrope_interleaved\": true", "\"mrope_interleaved\": false", "mrope_interleaved"),
        ("\"attn_output_gate\": true", "\"attn_output_gate\": false", "attn_output_gate"),
    ] {
        fs::write(hf_dir.join("config.json"), good_cfg.replace(needle, repl)).unwrap();
        let e = WeightSource::open_hf_dir(&hf_dir)
            .err()
            .unwrap_or_else(|| panic!("expected rejection for {repl}"));
        assert!(e.contains(expect_sub), "unexpected error for {repl}: {e}");
    }

    // 3. Reject ple_layer_ids: [0] in Qwen4MoE config
    let q4_bad = r#"{
      "model_type": "qwen4_moe",
      "text_config": {
        "vocab_size": 272, "hidden_size": 128, "num_hidden_layers": 4,
        "hc_count": 4, "hc_lowrank": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 64, "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 32,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
        "ple_layer_ids": [0]
      }
    }"#;
    let root = aegon_core::json::parse_json(q4_bad.as_bytes()).unwrap();
    let e = Qwen4MoeConfig::from_hf_config(&root, None, None, &|_| None, vec![], vec![], vec![])
        .err()
        .expect("must reject 0 in 1-based ple_layer_ids");
    assert!(e.contains("ple_layer_ids"), "unexpected error: {e}");

    // 4. Reject non-matching layer_types vs full_attention_interval in Qwen3.5
    let q35_bad = good_cfg.replace(
        r#"["linear_attention", "linear_attention", "linear_attention", "full_attention"]"#,
        r#"["full_attention", "linear_attention", "linear_attention", "full_attention"]"#,
    );
    let root = aegon_core::json::parse_json(q35_bad.as_bytes()).unwrap();
    let e = Qwen35Config::from_hf_config(&root, None, None, &|_| None)
        .err()
        .expect("must reject mismatched layer_types");
    assert!(e.contains("layer_types"), "unexpected error: {e}");

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Real-model verification tests (ignored by default; run explicitly during verification)
// ---------------------------------------------------------------------------

fn vec_stats(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let mut max_abs = 0.0f64;
    let mut diff2 = 0.0f64;
    let mut b2 = 0.0f64;
    let mut sa = 0.0f64;
    let mut sb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        let d = (xd - yd).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff2 += d * d;
        b2 += yd * yd;
        sa += xd;
        sb += yd;
    }
    let ma = sa / n;
    let mb = sb / n;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let da = x as f64 - ma;
        let db = y as f64 - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    let rel = diff2.sqrt() / (b2.sqrt() + 1e-12);
    let corr = if va > 0.0 && vb > 0.0 {
        cov / (va * vb).sqrt()
    } else {
        1.0
    };
    (max_abs, rel, corr)
}

fn compare_packed_aegon(label: &str, hf_path: &Path, gguf_path: &Path) {
    let fa = AegonFile::open(hf_path).unwrap();
    let fb = AegonFile::open(gguf_path).unwrap();
    assert_eq!(fa.header.arch_id, fb.header.arch_id, "{label}: arch_id");
    assert_eq!(
        std::str::from_utf8(fa.config_bytes()).unwrap(),
        std::str::from_utf8(fb.config_bytes()).unwrap(),
        "{label}: config JSON differs"
    );
    let tok_eq = fa.tokenizer_bytes() == fb.tokenizer_bytes();
    println!(
        "[{label}] config_json: IDENTICAL ({} B) | tokenizer_blob: {} (hf={} B, gguf={} B)",
        fa.config_bytes().len(),
        if tok_eq { "BYTE-IDENTICAL" } else { "DIFFERS" },
        fa.tokenizer_bytes().len(),
        fb.tokenizer_bytes().len(),
    );
    assert!(tok_eq, "{label}: tokenizer blob must be byte-identical");
    assert_eq!(fa.tensors.len(), fb.tensors.len(), "{label}: tensor count");

    let mut exact = 0usize;
    let mut diffs = Vec::new();
    for (ta, tb) in fa.tensors.iter().zip(fb.tensors.iter()) {
        assert_eq!(ta.name, tb.name);
        assert_eq!(ta.dtype, tb.dtype);
        assert_eq!(ta.shape, tb.shape);
        assert_eq!(ta.flags, tb.flags);
        let (_, ba) = fa.tensor(&ta.name).unwrap();
        let (_, bb) = fb.tensor(&tb.name).unwrap();
        if ba == bb {
            exact += 1;
        } else {
            let mut max_f32_diff = 0.0f64;
            let mut diff_bytes = 0usize;
            for (x, y) in ba.iter().zip(bb.iter()) {
                if x != y {
                    diff_bytes += 1;
                }
            }
            if ta.dtype == DType::F32 {
                for (ca, cb) in ba.chunks_exact(4).zip(bb.chunks_exact(4)) {
                    let va = f32::from_le_bytes(ca.try_into().unwrap());
                    let vb = f32::from_le_bytes(cb.try_into().unwrap());
                    max_f32_diff = max_f32_diff.max((va - vb).abs() as f64);
                }
            }
            diffs.push((ta.name.clone(), ta.dtype, diff_bytes, ba.len(), max_f32_diff));
        }
    }
    println!(
        "[{label}] tensors: {exact}/{} bit-identical, {} differ",
        fa.tensors.len(),
        diffs.len()
    );
    for (name, dt, db, tot, mfd) in &diffs {
        println!(
            "  DIFF {name:36} dtype={dt:?} diff_bytes={db}/{tot} max_f32_diff={mfd:.3e}"
        );
    }
    // Only tiny FP rounding (<= 1e-6) in F32 `ssm_a` (-exp(A_log) libm vs Python/PyTorch) is acceptable.
    for (name, dt, _, _, mfd) in &diffs {
        assert!(
            name.ends_with(".ssm_a") && *dt == DType::F32 && *mfd <= 1e-5,
            "{label}: unexpected tensor diff in {name} ({dt:?}, max_f32_diff={mfd})"
        );
    }
}

#[test]
#[ignore]
fn verify_real_qwen35_2b_and_4b_pack_parity() {
    let scratch = PathBuf::from("/srv/data/models/aegon/scratch-w2a-reader");
    fs::create_dir_all(&scratch).unwrap();
    for (tag, hf_dir, gguf_file) in [
        (
            "Qwen3.5-2B",
            "/srv/data/models/aegon/hf/Qwen3.5-2B",
            "/srv/data/models/aegon/hf/Qwen3.5-2B-BF16-gguf/Qwen3.5-2B-BF16.gguf",
        ),
        (
            "Qwen3.5-4B",
            "/srv/data/models/aegon/hf/Qwen3.5-4B",
            "/srv/data/models/aegon/hf/Qwen3.5-4B-BF16-gguf/Qwen3.5-4B-BF16.gguf",
        ),
    ] {
        for profile in [PackProfile::Q4, PackProfile::Q3M] {
            let out_hf = scratch.join(format!("{tag}-hf-{}.aegon", profile.as_str()));
            let out_gguf = scratch.join(format!("{tag}-gguf-{}.aegon", profile.as_str()));
            let mut opts = PackOptions::new(profile);
            opts.verbose_stderr = true;
            pack_file(Path::new(hf_dir), &out_hf, &opts, &mut |_| true).unwrap();
            pack_file(Path::new(gguf_file), &out_gguf, &opts, &mut |_| true).unwrap();
            compare_packed_aegon(&format!("{tag} {}", profile.as_str()), &out_hf, &out_gguf);
            let _ = fs::remove_file(&out_hf);
            let _ = fs::remove_file(&out_gguf);
        }
    }
}

#[test]
#[ignore]
fn verify_real_qwen4_views_tokenizer_and_dry_run() {
    let hf_dir = Path::new("/srv/data/models/aegon/hf/Qwen4-35B-A3B");
    let gguf_path = Path::new(
        "/srv/code/aegon/.local/models/qwen4-35b-a3b-q2k/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf",
    );

    let ws_hf = WeightSource::open_hf_dir(hf_dir).unwrap();
    let ws_gguf = WeightSource::open(gguf_path).unwrap();

    // 1. Config JSON exact parity
    let cfg_hf = ws_hf.load_qwen4_moe_config().unwrap();
    let cfg_gguf = ws_gguf.load_qwen4_moe_config().unwrap();
    let j_hf = String::from_utf8(cfg_hf.to_json_bytes()).unwrap();
    let j_gguf = String::from_utf8(cfg_gguf.to_json_bytes()).unwrap();
    println!("Qwen4 config JSON match: {}", j_hf == j_gguf);
    assert_eq!(j_hf, j_gguf, "Qwen4 config JSON must match GGUF field-for-field");

    // 2. Tokenizer byte parity + corpus encode/decode agreement
    let tok_hf = ws_hf.load_tokenizer().unwrap();
    let tok_gguf = ws_gguf.load_tokenizer().unwrap();
    let b_hf = tok_hf.to_bytes();
    let b_gguf = tok_gguf.to_bytes();
    println!(
        "Qwen4 tokenizer blob byte-identical: {} (hf={} B, gguf={} B)",
        b_hf == b_gguf,
        b_hf.len(),
        b_gguf.len()
    );
    assert_eq!(b_hf, b_gguf, "Qwen4 tokenizer blob must be byte-identical");
    assert_eq!(
        ChatTemplate::from_weights(&ws_hf).unwrap(),
        ChatTemplate::from_weights(&ws_gguf).unwrap()
    );

    let mut texts_checked = 0usize;
    let mut total_tokens_checked = 0usize;
    for dir_str in [
        "/srv/code/aegon/.local/missions/packer-quality/eval/prompts",
        "/srv/code/aegon/.local/missions/packer-quality/eval/calib_corpus",
        "/srv/code/aegon/.local/missions/packer-quality/eval/calib_chat",
    ] {
        let dir = Path::new(dir_str);
        if !dir.exists() {
            continue;
        }
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for entry in fs::read_dir(&d).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Ok(txt) = fs::read_to_string(&p) {
                    let ids_hf = tok_hf.encode(&txt, false);
                    let ids_gguf = tok_gguf.encode(&txt, false);
                    assert_eq!(ids_hf, ids_gguf, "encode mismatch on {}", p.display());
                    assert_eq!(tok_hf.decode(&ids_hf), tok_gguf.decode(&ids_gguf));
                    let chat_t = ChatTemplate::Qwen.format_user_turn(&txt, false);
                    assert_eq!(tok_hf.encode(&chat_t, false), tok_gguf.encode(&chat_t, false));
                    texts_checked += 1;
                    total_tokens_checked += ids_hf.len();
                }
            }
        }
    }
    println!("Qwen4 tokenizer corpus check: {texts_checked} files, {total_tokens_checked} tokens, 0 mismatches");

    // 3. Dry-run estimate_pack_plan (uniform + Stage 3 mixed)
    let mut opts_u = PackOptions::new(PackProfile::Q2M);
    opts_u.moe_q2_g64 = true;
    let est_u = estimate_pack_plan(hf_dir, &opts_u).unwrap();
    println!(
        "Qwen4 dry-run (q2_m + moe_g64 + 4k): tensors={}, est_payload={:.2} GB, skipped={:?}",
        est_u.planned_tensor_count,
        est_u.estimated_payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        est_u.skipped
    );

    let mut opts_m = PackOptions::new(PackProfile::Q2M);
    opts_m.moe_q2_g64 = true;
    opts_m.moe_mixed_budget = Some(1.0);
    let est_m = estimate_pack_plan(hf_dir, &opts_m).unwrap();
    println!(
        "Qwen4 dry-run (q2_m + moe_mixed=1.00 + 4k): tensors<={}, est_payload={:.2} GB",
        est_m.planned_tensor_count,
        est_m.estimated_payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    // 4. Compare trunk tensors across ALL 40 layers + globals
    struct ClassAgg {
        count: usize,
        worst_max_abs: f64,
        worst_rel: f64,
        min_corr: f64,
    }
    impl ClassAgg {
        fn new() -> Self {
            Self { count: 0, worst_max_abs: 0.0, worst_rel: 0.0, min_corr: 1.0 }
        }
        fn record(&mut self, max_abs: f64, rel: f64, corr: f64) {
            self.count += 1;
            self.worst_max_abs = self.worst_max_abs.max(max_abs);
            self.worst_rel = self.worst_rel.max(rel);
            self.min_corr = self.min_corr.min(corr);
        }
    }
    struct Cmp<'a> {
        ws_hf: &'a WeightSource,
        ws_gguf: &'a WeightSource,
        aggs: BTreeMap<String, ClassAgg>,
    }
    impl<'a> Cmp<'a> {
        fn check_f32(&mut self, cls: &str, name: &str) {
            let a = self.ws_hf.read_f32_vec(name).unwrap();
            let b = self.ws_gguf.read_f32_vec(name).unwrap();
            self.ws_hf.release_tensor_pages(name);
            let (ma, rel, corr) = vec_stats(&a, &b);
            self.aggs.entry(cls.into()).or_insert_with(ClassAgg::new).record(ma, rel, corr);
        }

        fn check_mat_rows(&mut self, cls: &str, name: &str, sample_rows: &[usize]) {
            let (rows, cols) = self.ws_hf.matrix_shape(name).unwrap();
            let (gr, gc) = self.ws_gguf.matrix_shape(name).unwrap();
            assert_eq!((rows, cols), (gr, gc), "shape mismatch for {name}");
            let mut a_all = Vec::with_capacity(sample_rows.len() * cols);
            let mut b_all = Vec::with_capacity(sample_rows.len() * cols);
            let mut ra = vec![0.0f32; cols];
            let mut rb = vec![0.0f32; cols];
            for &r in sample_rows {
                if r < rows {
                    self.ws_hf.read_matrix_row_f32(name, r, &mut ra).unwrap();
                    self.ws_gguf.read_matrix_row_f32(name, r, &mut rb).unwrap();
                    a_all.extend_from_slice(&ra);
                    b_all.extend_from_slice(&rb);
                }
            }
            self.ws_hf.release_tensor_pages(name);
            let (ma, rel, corr) = vec_stats(&a_all, &b_all);
            self.aggs.entry(cls.into()).or_insert_with(ClassAgg::new).record(ma, rel, corr);
        }
    }
    let mut cmp = Cmp { ws_hf: &ws_hf, ws_gguf: &ws_gguf, aggs: BTreeMap::new() };

    let emb_rows: Vec<usize> = (0..64).map(|i| i * 3877).collect();
    cmp.check_mat_rows("01_token_embd (Q8_0)", "token_embd.weight", &emb_rows);
    cmp.check_mat_rows("02_output_lm_head (Q8_0)", "output.weight", &emb_rows);
    cmp.check_f32("03_output_hc_norm (F32 +1)", "output_hc_norm.weight");
    cmp.check_mat_rows("04_output_hc_down (BF16)", "output_hc_down.weight", &(0..256).step_by(8).collect::<Vec<_>>());
    cmp.check_mat_rows("05_output_hc_up (BF16)", "output_hc_up.weight", &(0..8192).step_by(256).collect::<Vec<_>>());

    let s32: Vec<usize> = (0..32).collect();
    let hc_di_rows: Vec<usize> = (0..256).step_by(16).chain(256..260).collect();
    let hc_up_rows: Vec<usize> = (0..8192).step_by(256).collect();
    let qkvg_rows: Vec<usize> = [0, 127, 2048, 4096, 4096 + 128, 4096 + 2048, 8192, 8192 + 128, 8192 + 2048, 12287].to_vec();
    let attnq_rows: Vec<usize> = (0..8192).step_by(256).collect();

    for l in 0..cfg_hf.num_hidden_layers {
        let p = format!("blk.{l}");
        cmp.check_f32("06_hc_attn_norm (F32 +1)", &format!("{p}.hc_attn_norm.weight"));
        cmp.check_mat_rows("07_hc_attn_down_inject (Q8_0)", &format!("{p}.hc_attn_down_inject.weight"), &hc_di_rows);
        cmp.check_mat_rows("08_hc_attn_up (Q8_0)", &format!("{p}.hc_attn_up.weight"), &hc_up_rows);
        cmp.check_f32("09_hc_ffn_norm (F32 +1)", &format!("{p}.hc_ffn_norm.weight"));
        cmp.check_mat_rows("10_hc_ffn_down_inject (BF16)", &format!("{p}.hc_ffn_down_inject.weight"), &hc_di_rows);
        cmp.check_mat_rows("11_hc_ffn_up (BF16)", &format!("{p}.hc_ffn_up.weight"), &hc_up_rows);

        if cfg_hf.is_recurrent(l) {
            cmp.check_mat_rows("12_attn_qkv_gate (Q8_0 V-perm)", &format!("{p}.attn_qkv_gate.weight"), &qkvg_rows);
            cmp.check_f32("13_ssm_beta_alpha (BF16 V-perm)", &format!("{p}.ssm_beta_alpha.weight"));
            cmp.check_mat_rows("14_ssm_out (Q8_0 col-V-perm)", &format!("{p}.ssm_out.weight"), &s32);
            cmp.check_f32("15_ssm_conv1d (F32 V-perm)", &format!("{p}.ssm_conv1d.weight"));
            cmp.check_f32("16_ssm_a (F32 -exp V-perm)", &format!("{p}.ssm_a"));
            cmp.check_f32("17_ssm_dt_bias (F32 V-perm)", &format!("{p}.ssm_dt.bias"));
            cmp.check_f32("18_ssm_norm (F32 raw)", &format!("{p}.ssm_norm.weight"));
        } else {
            cmp.check_mat_rows("19_attn_q (Q8_0)", &format!("{p}.attn_q.weight"), &attnq_rows);
            cmp.check_mat_rows("20_attn_k (Q8_0)", &format!("{p}.attn_k.weight"), &s32);
            cmp.check_mat_rows("21_attn_v (Q8_0)", &format!("{p}.attn_v.weight"), &s32);
            cmp.check_mat_rows("22_attn_output (Q8_0)", &format!("{p}.attn_output.weight"), &s32);
            cmp.check_f32("23_attn_q_norm (F32 +1)", &format!("{p}.attn_q_norm.weight"));
            cmp.check_f32("24_attn_k_norm (F32 +1)", &format!("{p}.attn_k_norm.weight"));
            cmp.check_mat_rows("25_indexer_q_proj (BF16 skip)", &format!("{p}.indexer.q_proj.weight"), &s32);
            cmp.check_mat_rows("26_indexer_k_proj (BF16 skip)", &format!("{p}.indexer.k_proj.weight"), &s32);
            cmp.check_f32("27_indexer_q_norm (F32 +1 skip)", &format!("{p}.indexer.q_norm.weight"));
            cmp.check_f32("28_indexer_k_norm (F32 +1 skip)", &format!("{p}.indexer.k_norm.weight"));
        }

        cmp.check_f32("29_ffn_gate_inp (F32)", &format!("{p}.ffn_gate_inp.weight"));
        cmp.check_f32("30_ffn_gate_inp_shexp (F32)", &format!("{p}.ffn_gate_inp_shexp.weight"));
        cmp.check_mat_rows("31_ffn_gate_shexp (Q8_0)", &format!("{p}.ffn_gate_shexp.weight"), &s32);
        cmp.check_mat_rows("32_ffn_up_shexp (Q8_0)", &format!("{p}.ffn_up_shexp.weight"), &s32);
        cmp.check_mat_rows("33_ffn_down_shexp (Q8_0)", &format!("{p}.ffn_down_shexp.weight"), &s32);

        if cfg_hf.has_ple(l) {
            cmp.check_mat_rows("34_ple_key (Q8_0)", &format!("{p}.ple_key.weight"), &hc_up_rows);
            cmp.check_mat_rows("35_ple_value (Q8_0)", &format!("{p}.ple_value.weight"), &s32);
            cmp.check_f32("36_ple_norm_key (F32 +1)", &format!("{p}.ple_norm_key.weight"));
            cmp.check_f32("37_ple_norm_query (F32 +1)", &format!("{p}.ple_norm_query.weight"));
            cmp.check_f32("38_ple_norm_conv (F32 +1)", &format!("{p}.ple_norm_conv.weight"));
            cmp.check_f32("39_ple_conv1d (BF16)", &format!("{p}.ple_conv1d.weight"));
        }
    }
    let mut aggs = cmp.aggs;

    // 5. Experts: 6 layers x 32 experts per layer (gate, up, down)
    let deq_view = |v: TensorView<'_>| -> Vec<f32> {
        let TensorView::Gguf { ggml_type, bytes, rows, cols } = v else {
            panic!("expected Gguf view");
        };
        let stride = ggml_type.row_bytes(cols).unwrap();
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_gguf_row(ggml_type, &bytes[r * stride..(r + 1) * stride], &mut out[r * cols..(r + 1) * cols]).unwrap();
        }
        out
    };
    for &l in &[0usize, 1, 7, 19, 31, 39] {
        let p = format!("blk.{l}");
        for e in (0..cfg_hf.num_experts).step_by(8) {
            // 256 / 8 = 32 experts per layer
            for (cls, suf) in [
                ("40_ffn_gate_exps (Q2_K 6Lx32E)", "ffn_gate_exps.weight"),
                ("41_ffn_up_exps (Q2_K 6Lx32E)", "ffn_up_exps.weight"),
                ("42_ffn_down_exps (Q4_K 6Lx32E)", "ffn_down_exps.weight"),
            ] {
                let tn = format!("{p}.{suf}");
                let a = deq_view(ws_hf.expert_matrix(&tn, e).unwrap());
                let b = deq_view(ws_gguf.expert_matrix(&tn, e).unwrap());
                let (ma, rel, corr) = vec_stats(&a, &b);
                aggs.entry(cls.into()).or_insert_with(ClassAgg::new).record(ma, rel, corr);
            }
        }
        ws_hf.release_layer_expert_pages(l);
    }

    // 6. Engram: 14 shards including 0, 1, 2, 10, 100, 127 (32 rows each)
    let engram_shards = [0usize, 1, 2, 10, 11, 19, 50, 63, 64, 99, 100, 110, 126, 127];
    let rows_per_shard = 1_250_028usize;
    let mut ra = vec![0.0f32; 128];
    let mut rb = vec![0.0f32; 128];
    for &s in &engram_shards {
        let mut a_all = Vec::with_capacity(32 * 128);
        let mut b_all = Vec::with_capacity(32 * 128);
        for k in 0..32usize {
            let r = s * rows_per_shard + k * 39000;
            ws_hf.read_matrix_row_f32("per_layer_token_embd.weight", r, &mut ra).unwrap();
            ws_gguf.read_matrix_row_f32("per_layer_token_embd.weight", r, &mut rb).unwrap();
            a_all.extend_from_slice(&ra);
            b_all.extend_from_slice(&rb);
        }
        ws_hf.release_matrix_rows(
            "per_layer_token_embd.weight",
            s * rows_per_shard,
            (s + 1) * rows_per_shard,
        );
        let (ma, rel, corr) = vec_stats(&a_all, &b_all);
        aggs.entry("43_per_layer_token_embd (IQ4_NL 14 shards)".into())
            .or_insert_with(ClassAgg::new)
            .record(ma, rel, corr);
        println!("  engram shard {s:3}: rel={rel:.4} corr={corr:.6}");
    }

    println!("\n=== QWEN4-35B-A3B HF vs GGUF FULL COMPARISON TABLE ===");
    println!("{:<46} {:>6} {:>11} {:>11} {:>10}", "Tensor Class", "Count", "MaxAbs", "WorstRel", "MinCorr");
    for (cls, agg) in &aggs {
        println!(
            "{:<46} {:>6} {:>11.3e} {:>11.4e} {:>10.6}",
            cls, agg.count, agg.worst_max_abs, agg.worst_rel, agg.min_corr
        );
        if cls.contains("F32") || cls.contains("BF16") {
            let tol = if cls.contains("ssm_a") { 1e-4 } else { 1e-6 };
            assert!(
                agg.worst_max_abs <= tol,
                "{cls}: expected exact F32/BF16 match <= {tol}, got {}",
                agg.worst_max_abs
            );
        } else if cls.contains("Q8_0") {
            assert!(agg.min_corr >= 0.9999, "{cls}: low Q8_0 corr {}", agg.min_corr);
            assert!(agg.worst_rel <= 0.015, "{cls}: high Q8_0 rel {}", agg.worst_rel);
        } else if cls.contains("Q4_K") || cls.contains("IQ4_NL") {
            assert!(agg.min_corr >= 0.99, "{cls}: low 4-bit corr {}", agg.min_corr);
        } else if cls.contains("Q2_K") {
            assert!(agg.min_corr >= 0.92, "{cls}: low Q2_K corr {}", agg.min_corr);
        }
    }

    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if line.starts_with("VmHWM:") || line.starts_with("VmRSS:") {
                println!("Memory: {line}");
            }
        }
    }
}
