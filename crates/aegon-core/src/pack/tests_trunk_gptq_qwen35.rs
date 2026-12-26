use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use super::*;
use crate::gptq::write_triu_f64_hessian;
use crate::quant::dequantize_row_q4_g32;

fn tmp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "aegon_trunk_gptq_qwen35_{}_{}",
        std::process::id(),
        tag
    ))
}

fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16;
    rounded.to_le_bytes()
}

fn bf16_vec(n: usize, seed: u32, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    let mut st = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x243f_6a88_85a3_08d3;
    for _ in 0..n {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u1 = ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u2 = ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
        let v = (u1 + u2) * 0.5 * scale;
        out.extend_from_slice(&f32_to_bf16_le(v));
    }
    out
}

fn f32_vec_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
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

fn build_gpt2_byte_vocab_entries() -> Vec<(String, u32)> {
    let mut entries = Vec::with_capacity(256);
    let mut extra = 0u32;
    for b in 0..256usize {
        let printable = (b >= b'!' as usize && b <= b'~' as usize)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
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

fn write_qwen_tokenizer_files(dir: &Path) {
    let mut vocab = build_gpt2_byte_vocab_entries();
    vocab.push(("he".into(), 256));
    vocab.push(("ll".into(), 257));
    vocab.push(("hell".into(), 258));
    vocab.push(("hello".into(), 259));
    let vocab_entries: Vec<String> = vocab
        .iter()
        .map(|(k, id)| format!("\"{}\":{id}", json_escape_str(k)))
        .collect();
    let tok_json = format!(
        r#"{{
  "normalizer": {{"type":"NFC"}},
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
    fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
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
    "264": {"content": "</think>", "special": false}
  }
}"#;
    fs::write(dir.join("tokenizer_config.json"), tok_cfg).unwrap();
}

struct SynthQwen35Spec {
    vocab: usize,
    hs: usize,
    inter: usize,
    n_layers: usize,
    full_attn_interval: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    ssm_k_heads: usize,
    ssm_v_heads: usize,
    ssm_state: usize,
    ssm_v_dim: usize,
    conv_k: usize,
    tie_word_embeddings: bool,
}

fn build_synthetic_qwen35_hf(dir: &Path, spec: &SynthQwen35Spec) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();
    let ssm_inner = spec.ssm_v_heads * spec.ssm_v_dim;
    let qk_rows = 2 * spec.ssm_k_heads * spec.ssm_state;
    let qkv_dim = qk_rows + ssm_inner;
    let layer_types: Vec<&str> = (0..spec.n_layers)
        .map(|l| {
            if (l + 1).is_multiple_of(spec.full_attn_interval) {
                "\"full_attention\""
            } else {
                "\"linear_attention\""
            }
        })
        .collect();
    let rotary_half = spec.head_dim / 8;
    let s0 = rotary_half / 2;
    let s1 = (rotary_half - s0) / 2;
    let s2 = rotary_half - s0 - s1;

    let cfg_json = format!(
        r#"{{
  "model_type": "qwen3_5",
  "text_config": {{
    "attention_bias": false,
    "attn_output_gate": true,
    "eos_token_id": 260,
    "full_attention_interval": {},
    "head_dim": {},
    "hidden_act": "silu",
    "hidden_size": {},
    "intermediate_size": {},
    "layer_types": [{}],
    "linear_conv_kernel_dim": {},
    "linear_key_head_dim": {},
    "linear_num_key_heads": {},
    "linear_num_value_heads": {},
    "linear_value_head_dim": {},
    "mlp_only_layers": [],
    "model_type": "qwen3_5_text",
    "num_attention_heads": {},
    "num_hidden_layers": {},
    "num_key_value_heads": {},
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": {},
    "vocab_size": {},
    "rope_parameters": {{
      "mrope_interleaved": true,
      "mrope_section": [{s0}, {s1}, {s2}],
      "rope_type": "default",
      "rope_theta": 10000000,
      "partial_rotary_factor": 0.25
    }}
  }},
  "tie_word_embeddings": {}
}}"#,
        spec.full_attn_interval,
        spec.head_dim,
        spec.hs,
        spec.inter,
        layer_types.join(", "),
        spec.conv_k,
        spec.ssm_state,
        spec.ssm_k_heads,
        spec.ssm_v_heads,
        spec.ssm_v_dim,
        spec.n_heads,
        spec.n_layers,
        spec.n_kv,
        spec.tie_word_embeddings,
        spec.vocab,
        spec.tie_word_embeddings,
    );
    fs::write(dir.join("config.json"), cfg_json).unwrap();
    write_qwen_tokenizer_files(dir);

    let mut st: Vec<StSpec> = Vec::new();
    let proj_scale = 0.6 / (spec.hs as f32).sqrt();
    let out_scale = 0.3 / (spec.hs as f32).sqrt();
    let down_scale = 0.3 / (spec.inter as f32).sqrt();
    let ssm_out_scale = 0.3 / (ssm_inner as f32).sqrt();
    let full_o_scale = 0.3 / ((spec.n_heads * spec.head_dim) as f32).sqrt();
    st.push(StSpec {
        name: "model.language_model.embed_tokens.weight".into(),
        dtype: "BF16",
        shape: vec![spec.vocab, spec.hs],
        data: bf16_vec(spec.vocab * spec.hs, 1, 0.5),
    });
    if !spec.tie_word_embeddings {
        st.push(StSpec {
            name: "lm_head.weight".into(),
            dtype: "BF16",
            shape: vec![spec.vocab, spec.hs],
            data: bf16_vec(spec.vocab * spec.hs, 3, 0.5),
        });
    }
    st.push(StSpec {
        name: "model.language_model.norm.weight".into(),
        dtype: "BF16",
        shape: vec![spec.hs],
        data: bf16_vec(spec.hs, 2, 0.1),
    });

    for l in 0..spec.n_layers {
        let lp = format!("model.language_model.layers.{l}");
        let s = (l as u32 + 1) * 100;
        st.push(StSpec {
            name: format!("{lp}.input_layernorm.weight"),
            dtype: "BF16",
            shape: vec![spec.hs],
            data: bf16_vec(spec.hs, s, 0.1),
        });
        st.push(StSpec {
            name: format!("{lp}.post_attention_layernorm.weight"),
            dtype: "BF16",
            shape: vec![spec.hs],
            data: bf16_vec(spec.hs, s + 1, 0.1),
        });
        if (l + 1).is_multiple_of(spec.full_attn_interval) {
            let q_rows = spec.n_heads * spec.head_dim * 2;
            let kv_rows = spec.n_kv * spec.head_dim;
            let o_cols = spec.n_heads * spec.head_dim;
            st.push(StSpec {
                name: format!("{lp}.self_attn.q_proj.weight"),
                dtype: "BF16",
                shape: vec![q_rows, spec.hs],
                data: bf16_vec(q_rows * spec.hs, s + 2, proj_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.self_attn.k_proj.weight"),
                dtype: "BF16",
                shape: vec![kv_rows, spec.hs],
                data: bf16_vec(kv_rows * spec.hs, s + 3, proj_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.self_attn.v_proj.weight"),
                dtype: "BF16",
                shape: vec![kv_rows, spec.hs],
                data: bf16_vec(kv_rows * spec.hs, s + 4, proj_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.self_attn.o_proj.weight"),
                dtype: "BF16",
                shape: vec![spec.hs, o_cols],
                data: bf16_vec(spec.hs * o_cols, s + 5, full_o_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.self_attn.q_norm.weight"),
                dtype: "BF16",
                shape: vec![spec.head_dim],
                data: bf16_vec(spec.head_dim, s + 6, 0.1),
            });
            st.push(StSpec {
                name: format!("{lp}.self_attn.k_norm.weight"),
                dtype: "BF16",
                shape: vec![spec.head_dim],
                data: bf16_vec(spec.head_dim, s + 7, 0.1),
            });
        } else {
            let a_log: Vec<f32> = (0..spec.ssm_v_heads)
                .map(|i| -0.5 + (i as f32) * 0.25)
                .collect();
            let snorm: Vec<f32> = (0..spec.ssm_v_dim)
                .map(|i| 0.8 + (i as f32) * 0.005)
                .collect();
            st.push(StSpec {
                name: format!("{lp}.linear_attn.in_proj_qkv.weight"),
                dtype: "BF16",
                shape: vec![qkv_dim, spec.hs],
                data: bf16_vec(qkv_dim * spec.hs, s + 2, proj_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.linear_attn.in_proj_z.weight"),
                dtype: "BF16",
                shape: vec![ssm_inner, spec.hs],
                data: bf16_vec(ssm_inner * spec.hs, s + 3, proj_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.linear_attn.out_proj.weight"),
                dtype: "BF16",
                shape: vec![spec.hs, ssm_inner],
                data: bf16_vec(spec.hs * ssm_inner, s + 4, ssm_out_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.linear_attn.in_proj_a.weight"),
                dtype: "BF16",
                shape: vec![spec.ssm_v_heads, spec.hs],
                data: bf16_vec(spec.ssm_v_heads * spec.hs, s + 5, out_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.linear_attn.in_proj_b.weight"),
                dtype: "BF16",
                shape: vec![spec.ssm_v_heads, spec.hs],
                data: bf16_vec(spec.ssm_v_heads * spec.hs, s + 6, out_scale),
            });
            st.push(StSpec {
                name: format!("{lp}.linear_attn.conv1d.weight"),
                dtype: "BF16",
                shape: vec![qkv_dim, 1, spec.conv_k],
                data: bf16_vec(qkv_dim * spec.conv_k, s + 7, 0.15),
            });
            st.push(StSpec {
                name: format!("{lp}.linear_attn.A_log"),
                dtype: "F32",
                shape: vec![spec.ssm_v_heads],
                data: f32_vec_bytes(&a_log),
            });
            st.push(StSpec {
                name: format!("{lp}.linear_attn.dt_bias"),
                dtype: "BF16",
                shape: vec![spec.ssm_v_heads],
                data: bf16_vec(spec.ssm_v_heads, s + 8, 1.0),
            });
            st.push(StSpec {
                name: format!("{lp}.linear_attn.norm.weight"),
                dtype: "F32",
                shape: vec![spec.ssm_v_dim],
                data: f32_vec_bytes(&snorm),
            });
        }
        st.push(StSpec {
            name: format!("{lp}.mlp.gate_proj.weight"),
            dtype: "BF16",
            shape: vec![spec.inter, spec.hs],
            data: bf16_vec(spec.inter * spec.hs, s + 20, proj_scale),
        });
        st.push(StSpec {
            name: format!("{lp}.mlp.up_proj.weight"),
            dtype: "BF16",
            shape: vec![spec.inter, spec.hs],
            data: bf16_vec(spec.inter * spec.hs, s + 21, proj_scale),
        });
        st.push(StSpec {
            name: format!("{lp}.mlp.down_proj.weight"),
            dtype: "BF16",
            shape: vec![spec.hs, spec.inter],
            data: bf16_vec(spec.hs * spec.inter, s + 22, down_scale),
        });
    }
    write_safetensors_file(&dir.join("model.safetensors"), &st);
}

struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f64 / (1u64 << 24) as f64) * 2.0 - 1.0
    }

    fn make_corr_hess(&mut self, cols: usize) -> Vec<f64> {
        let m = cols * 4;
        let mut basis = vec![0.0f64; 8 * cols];
        for v in &mut basis {
            *v = self.next_f64();
        }
        let amps = [3.5, 3.0, 2.5, 2.0, 1.6, 1.3, 1.0, 0.8];
        let mut h = vec![0.0f64; cols * cols];
        let mut x = vec![0.0f64; cols];
        for _ in 0..m {
            let mut cs = [0.0f64; 8];
            for k in 0..8 {
                cs[k] = self.next_f64() * amps[k];
            }
            for j in 0..cols {
                let mut acc = self.next_f64() * 0.5;
                for k in 0..8 {
                    acc += cs[k] * basis[k * cols + j];
                }
                x[j] = acc;
            }
            for i in 0..cols {
                let xi = x[i];
                for j in i..cols {
                    h[i * cols + j] += xi * x[j];
                }
            }
        }
        for i in 0..cols {
            h[i * cols + i] /= m as f64;
            for j in (i + 1)..cols {
                let v = h[i * cols + j] / (m as f64);
                h[i * cols + j] = v;
                h[j * cols + i] = v;
            }
        }
        h
    }
}

fn write_synth_qwen35_hess(
    calib_dir: &Path,
    spec: &SynthQwen35Spec,
    arch: &str,
    rng: &mut Rng,
) -> (Vec<f64>, Vec<f64>) {
    let _ = fs::remove_dir_all(calib_dir);
    let th_dir = calib_dir.join("trunk_hess");
    fs::create_dir_all(&th_dir).unwrap();
    fs::write(
        th_dir.join("meta.txt"),
        format!(
            "version=1\nformat=triu_f64_le\narch={arch}\nmodel=synth_qwen35\ntokens=128\ndocs=4\nlayers={}\nhidden={}\n",
            spec.n_layers, spec.hs
        ),
    )
    .unwrap();
    let ssm_inner = spec.ssm_v_heads * spec.ssm_v_dim;
    let full_o_cols = spec.n_heads * spec.head_dim;
    let mut h_l0_ssm_out = Vec::new();
    let mut h_full_attn_in = Vec::new();
    for l in 0..spec.n_layers {
        let is_full = (l + 1).is_multiple_of(spec.full_attn_interval);
        let h_attn = rng.make_corr_hess(spec.hs);
        if is_full && h_full_attn_in.is_empty() {
            h_full_attn_in = h_attn.clone();
        }
        write_triu_f64_hessian(
            &th_dir.join(format!("layer{l:02}.attn_in.triu.f64")),
            &h_attn,
            spec.hs,
        )
        .unwrap();
        let o_cols = if is_full { full_o_cols } else { ssm_inner };
        let h_o = rng.make_corr_hess(o_cols);
        if l == 0 && !is_full {
            h_l0_ssm_out = h_o.clone();
        }
        write_triu_f64_hessian(
            &th_dir.join(format!("layer{l:02}.attn_o_in.triu.f64")),
            &h_o,
            o_cols,
        )
        .unwrap();
        let h_mlp = rng.make_corr_hess(spec.hs);
        write_triu_f64_hessian(
            &th_dir.join(format!("layer{l:02}.mlp_in.triu.f64")),
            &h_mlp,
            spec.hs,
        )
        .unwrap();
        let h_down = rng.make_corr_hess(spec.inter);
        write_triu_f64_hessian(
            &th_dir.join(format!("layer{l:02}.mlp_down_in.triu.f64")),
            &h_down,
            spec.inter,
        )
        .unwrap();
    }
    (h_l0_ssm_out, h_full_attn_in)
}

fn rmsnorm_ref(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn silu_ref(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_ref(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus_ref(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn matvec_packed_q4(ws: &WeightSource, name: &str, x: &[f32], out: &mut [f32]) {
    let had = ws.hadamard_log2(name);
    let mut x_rot = x.to_vec();
    if had > 0 {
        fwht_inplace(&mut x_rot, had);
    }
    match ws.matrix(name) {
        Ok(TensorView::AegonQ4Soa { bytes, rows, cols }) => {
            assert_eq!(cols, x_rot.len());
            assert_eq!(rows, out.len());
            let sc_off = q4_g32_scales_offset(rows, cols);
            let (qs, scales) = bytes.split_at(sc_off);
            let q_stride = cols / 2;
            let s_stride = (cols / 32) * 2;
            let mut row_f = vec![0.0f32; cols];
            for r in 0..rows {
                dequantize_row_q4_g32(
                    &qs[r * q_stride..(r + 1) * q_stride],
                    &scales[r * s_stride..(r + 1) * s_stride],
                    &mut row_f,
                );
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += row_f[c] * x_rot[c];
                }
                out[r] = acc;
            }
        }
        Ok(TensorView::AegonQ4RowPacked { rows, cols, .. }) => {
            assert_eq!(cols, x_rot.len());
            assert_eq!(rows, out.len());
            let mut row_f = vec![0.0f32; cols];
            for r in 0..rows {
                ws.lookup_row_f32(name, r, &mut row_f).unwrap();
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += row_f[c] * x_rot[c];
                }
                out[r] = acc;
            }
        }
        _ => {
            let (mat, rows, cols) = read_weight_source_matrix_f32(ws, name).unwrap();
            assert_eq!(cols, x_rot.len());
            assert_eq!(rows, out.len());
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += mat[r * cols + c] * x_rot[c];
                }
                out[r] = acc;
            }
        }
    }
}

fn run_qwen35_ref_forward_ws(ws: &WeightSource, tokens: &[u32]) -> Vec<f32> {
    let cfg = ws.load_qwen35_config().unwrap();
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let eps = cfg.rms_norm_eps;
    let final_norm = ws.read_f32_vec("output_norm.weight").unwrap();
    let lm_head_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };

    let mut conv_hists: Vec<Vec<f32>> = (0..cfg.num_hidden_layers)
        .map(|_| vec![0.0f32; (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim()])
        .collect();
    let mut s_mats: Vec<Vec<f32>> = (0..cfg.num_hidden_layers)
        .map(|_| vec![0.0f32; cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim()])
        .collect();
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let mut k_caches: Vec<Vec<f32>> = (0..cfg.num_hidden_layers)
        .map(|_| vec![0.0f32; tokens.len() * kv_dim])
        .collect();
    let mut v_caches: Vec<Vec<f32>> = (0..cfg.num_hidden_layers)
        .map(|_| vec![0.0f32; tokens.len() * kv_dim])
        .collect();

    let half_r = cfg.rotary_dim / 2;
    let inv_freq: Vec<f32> = (0..half_r)
        .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
        .collect();

    let mut h = vec![0.0f32; hs];
    let mut norm_buf = vec![0.0f32; hs];
    let mut logits = vec![0.0f32; cfg.vocab_size];

    for (pos, &tok) in tokens.iter().enumerate() {
        ws.lookup_row_f32("token_embd.weight", tok as usize, &mut h)
            .unwrap();
        let cos: Vec<f32> = inv_freq.iter().map(|&f| (pos as f32 * f).cos()).collect();
        let sin: Vec<f32> = inv_freq.iter().map(|&f| (pos as f32 * f).sin()).collect();

        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let attn_norm = ws.read_f32_vec(&format!("{p}.attn_norm.weight")).unwrap();
            let post_norm = ws
                .read_f32_vec(&format!("{p}.post_attention_norm.weight"))
                .unwrap();
            rmsnorm_ref(&h, &attn_norm, eps, &mut norm_buf);

            if cfg.is_full_attention(l) {
                let hd = cfg.head_dim;
                let n_h = cfg.num_attention_heads;
                let n_kv = cfg.num_key_value_heads;
                let mut qg = vec![0.0f32; n_h * hd * 2];
                let mut k = vec![0.0f32; kv_dim];
                let mut v = vec![0.0f32; kv_dim];
                matvec_packed_q4(ws, &format!("{p}.attn_q.weight"), &norm_buf, &mut qg);
                matvec_packed_q4(ws, &format!("{p}.attn_k.weight"), &norm_buf, &mut k);
                matvec_packed_q4(ws, &format!("{p}.attn_v.weight"), &norm_buf, &mut v);
                let qn = ws.read_f32_vec(&format!("{p}.attn_q_norm.weight")).unwrap();
                let kn = ws.read_f32_vec(&format!("{p}.attn_k_norm.weight")).unwrap();
                let mut q_buf = vec![0.0f32; n_h * hd];
                let mut g_buf = vec![0.0f32; n_h * hd];
                let mut tmp = vec![0.0f32; hd];
                for head in 0..n_h {
                    let base = head * hd * 2;
                    g_buf[head * hd..(head + 1) * hd].copy_from_slice(&qg[base + hd..base + 2 * hd]);
                    rmsnorm_ref(&qg[base..base + hd], &qn, eps, &mut tmp);
                    for i in 0..half_r {
                        let x0 = tmp[i];
                        let x1 = tmp[i + half_r];
                        tmp[i] = x0 * cos[i] - x1 * sin[i];
                        tmp[i + half_r] = x1 * cos[i] + x0 * sin[i];
                    }
                    q_buf[head * hd..(head + 1) * hd].copy_from_slice(&tmp);
                }
                for head in 0..n_kv {
                    rmsnorm_ref(&k[head * hd..(head + 1) * hd], &kn, eps, &mut tmp);
                    for i in 0..half_r {
                        let x0 = tmp[i];
                        let x1 = tmp[i + half_r];
                        tmp[i] = x0 * cos[i] - x1 * sin[i];
                        tmp[i + half_r] = x1 * cos[i] + x0 * sin[i];
                    }
                    k[head * hd..(head + 1) * hd].copy_from_slice(&tmp);
                }
                k_caches[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
                v_caches[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
                let gqa = n_h / n_kv;
                let scale = cfg.attention_scale;
                let mut attn_out = vec![0.0f32; n_h * hd];
                for head in 0..n_h {
                    let kvh = head / gqa;
                    let qh = &q_buf[head * hd..(head + 1) * hd];
                    let mut scores = vec![0.0f32; pos + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..=pos {
                        let kh = &k_caches[l][t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                        let dot: f32 = (0..hd).map(|d| qh[d] * kh[d]).sum();
                        scores[t] = dot * scale;
                        max_s = max_s.max(scores[t]);
                    }
                    let mut sum_e = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for t in 0..=pos {
                            acc += (scores[t] / sum_e) * v_caches[l][t * kv_dim + kvh * hd + d];
                        }
                        attn_out[head * hd + d] = acc * sigmoid_ref(g_buf[head * hd + d]);
                    }
                }
                let mut o_buf = vec![0.0f32; hs];
                matvec_packed_q4(ws, &format!("{p}.attn_output.weight"), &attn_out, &mut o_buf);
                for i in 0..hs {
                    h[i] += o_buf[i];
                }
            } else {
                let qkv_dim = cfg.ssm_qkv_dim();
                let inner = cfg.ssm_inner_size;
                let k_sz = cfg.ssm_conv_kernel;
                let n_kh = cfg.ssm_num_k_heads;
                let n_vh = cfg.ssm_num_v_heads;
                let d_k = cfg.ssm_state_size;
                let d_v = cfg.ssm_v_head_dim();
                let ssm_alpha = ws.read_f32_vec(&format!("{p}.ssm_alpha.weight")).unwrap();
                let ssm_beta = ws.read_f32_vec(&format!("{p}.ssm_beta.weight")).unwrap();
                let ssm_conv = ws.read_f32_vec(&format!("{p}.ssm_conv1d.weight")).unwrap();
                let ssm_a = ws.read_f32_vec(&format!("{p}.ssm_a")).unwrap();
                let ssm_dt = ws.read_f32_vec(&format!("{p}.ssm_dt.bias")).unwrap();
                let ssm_norm = ws.read_f32_vec(&format!("{p}.ssm_norm.weight")).unwrap();
                let mut alpha = vec![0.0f32; n_vh];
                let mut beta = vec![0.0f32; n_vh];
                for r in 0..n_vh {
                    alpha[r] = (0..hs).map(|c| ssm_alpha[r * hs + c] * norm_buf[c]).sum();
                    beta[r] = (0..hs).map(|c| ssm_beta[r * hs + c] * norm_buf[c]).sum();
                }
                let mut qkv = vec![0.0f32; qkv_dim];
                let mut z = vec![0.0f32; inner];
                matvec_packed_q4(ws, &format!("{p}.attn_qkv.weight"), &norm_buf, &mut qkv);
                matvec_packed_q4(ws, &format!("{p}.attn_gate.weight"), &norm_buf, &mut z);
                let hist_len = k_sz - 1;
                let mut conv_out = vec![0.0f32; qkv_dim];
                for c in 0..qkv_dim {
                    let mut sum = ssm_conv[c * k_sz + k_sz - 1] * qkv[c];
                    for t in 0..hist_len {
                        sum += ssm_conv[c * k_sz + t] * conv_hists[l][t * qkv_dim + c];
                    }
                    conv_out[c] = silu_ref(sum);
                }
                for t in 0..hist_len - 1 {
                    let (dst_p, src_p) = conv_hists[l].split_at_mut((t + 1) * qkv_dim);
                    dst_p[t * qkv_dim..(t + 1) * qkv_dim].copy_from_slice(&src_p[..qkv_dim]);
                }
                conv_hists[l][(hist_len - 1) * qkv_dim..hist_len * qkv_dim].copy_from_slice(&qkv);

                let qk_dim = n_kh * d_k;
                let q_all = &conv_out[0..qk_dim];
                let k_all = &conv_out[qk_dim..2 * qk_dim];
                let v_all = &conv_out[2 * qk_dim..2 * qk_dim + inner];
                let q_scale = 1.0 / (d_k as f32).sqrt();
                let mut ssm_y = vec![0.0f32; inner];
                for vh in 0..n_vh {
                    let kh = vh % n_kh;
                    let q_src = &q_all[kh * d_k..(kh + 1) * d_k];
                    let k_src = &k_all[kh * d_k..(kh + 1) * d_k];
                    let v_src = &v_all[vh * d_v..(vh + 1) * d_v];
                    let q_inv = q_scale / (q_src.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let k_inv = 1.0 / (k_src.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let decay = (ssm_a[vh] * softplus_ref(alpha[vh] + ssm_dt[vh])).exp();
                    let b = sigmoid_ref(beta[vh]);
                    let sm = &mut s_mats[l][vh * d_k * d_v..(vh + 1) * d_k * d_v];
                    let mut ret = vec![0.0f32; d_v];
                    for i in 0..d_k {
                        let ki = k_src[i] * k_inv;
                        for j in 0..d_v {
                            sm[i * d_v + j] *= decay;
                            ret[j] += sm[i * d_v + j] * ki;
                        }
                    }
                    let mut out_h = vec![0.0f32; d_v];
                    for j in 0..d_v {
                        ret[j] = b * (v_src[j] - ret[j]);
                    }
                    for i in 0..d_k {
                        let ki = k_src[i] * k_inv;
                        let qi = q_src[i] * q_inv;
                        for j in 0..d_v {
                            sm[i * d_v + j] += ki * ret[j];
                            out_h[j] += sm[i * d_v + j] * qi;
                        }
                    }
                    let mut nh = vec![0.0f32; d_v];
                    rmsnorm_ref(&out_h, &ssm_norm, eps, &mut nh);
                    for j in 0..d_v {
                        ssm_y[vh * d_v + j] = nh[j] * silu_ref(z[vh * d_v + j]);
                    }
                }
                let mut o_buf = vec![0.0f32; hs];
                matvec_packed_q4(ws, &format!("{p}.ssm_out.weight"), &ssm_y, &mut o_buf);
                for i in 0..hs {
                    h[i] += o_buf[i];
                }
            }

            rmsnorm_ref(&h, &post_norm, eps, &mut norm_buf);
            let mut gate = vec![0.0f32; inter];
            let mut up = vec![0.0f32; inter];
            matvec_packed_q4(ws, &format!("{p}.ffn_gate.weight"), &norm_buf, &mut gate);
            matvec_packed_q4(ws, &format!("{p}.ffn_up.weight"), &norm_buf, &mut up);
            for i in 0..inter {
                gate[i] = silu_ref(gate[i]) * up[i];
            }
            let mut down = vec![0.0f32; hs];
            matvec_packed_q4(ws, &format!("{p}.ffn_down.weight"), &gate, &mut down);
            for i in 0..hs {
                h[i] += down[i];
            }
        }
    }

    rmsnorm_ref(&h, &final_norm, eps, &mut norm_buf);
    matvec_packed_q4(ws, lm_head_name, &norm_buf, &mut logits);
    logits
}

fn run_qwen35_ref_forward(aegon_path: &Path, tokens: &[u32]) -> Vec<f32> {
    let ws = WeightSource::open(aegon_path).unwrap();
    run_qwen35_ref_forward_ws(&ws, tokens)
}

fn cosine_and_rel_err(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut diff2 = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite logit");
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        diff2 += (xf - yf) * (xf - yf);
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    let rel = diff2.sqrt() / nb.sqrt().max(1e-30);
    (cos, rel)
}

fn eval_aegon_q4_hess_mse(
    af: &AegonFile,
    src_ws: &WeightSource,
    name: &str,
    h_aegon: &[f64],
) -> f64 {
    let (e, b) = af.tensor(name).unwrap();
    let rows = e.shape[0] as usize;
    let cols = e.shape[1] as usize;
    let had = e.had_log2();
    let (w_ref, r2, c2) = read_weight_source_matrix_f32(src_ws, name).unwrap();
    assert_eq!((r2, c2), (rows, cols));
    let sc_off = q4_g32_scales_offset(rows, cols);
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    let (qs_p, sc_p) = b.split_at(sc_off);
    let mut mse = 0.0f64;
    let mut row_q = vec![0.0f32; cols];
    let mut diff = vec![0.0f64; cols];
    for r in 0..rows {
        dequantize_row_q4_g32(
            &qs_p[r * q_stride..(r + 1) * q_stride],
            &sc_p[r * s_stride..(r + 1) * s_stride],
            &mut row_q,
        );
        if had > 0 {
            fwht_inplace(&mut row_q, had);
        }
        for c in 0..cols {
            diff[c] = (w_ref[r * cols + c] - row_q[c]) as f64;
        }
        for i in 0..cols {
            let mut s = 0.0f64;
            for j in 0..cols {
                s += h_aegon[i * cols + j] * diff[j];
            }
            mse += diff[i] * s;
        }
    }
    mse
}

fn permute_hess_blocks(h_src: &[f64], cols: usize, head_dim: usize, perm: &[usize]) -> Vec<f64> {
    let mut h_perm = vec![0.0f64; cols * cols];
    for (dst_hi, &src_hi) in perm.iter().enumerate() {
        for r in 0..head_dim {
            let d_row = (dst_hi * head_dim + r) * cols;
            let s_row = (src_hi * head_dim + r) * cols;
            for (dst_hj, &src_hj) in perm.iter().enumerate() {
                let d_c0 = dst_hj * head_dim;
                let s_c0 = src_hj * head_dim;
                h_perm[d_row + d_c0..d_row + d_c0 + head_dim]
                    .copy_from_slice(&h_src[s_row + s_c0..s_row + s_c0 + head_dim]);
            }
        }
    }
    h_perm
}

#[test]
fn qwen35_trunk_gptq_had64_pack_and_forward_parity() {
    let spec = SynthQwen35Spec {
        vocab: 272,
        hs: 128,
        inter: 192,
        n_layers: 4,
        full_attn_interval: 4,
        n_heads: 2,
        n_kv: 1,
        head_dim: 64,
        ssm_k_heads: 2,
        ssm_v_heads: 6,
        ssm_state: 32,
        ssm_v_dim: 32,
        conv_k: 4,
        tie_word_embeddings: true,
    };
    let hf_dir = tmp_path("hf_tied");
    let calib_dir = tmp_path("calib_tied");
    build_synthetic_qwen35_hf(&hf_dir, &spec);
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let (h_l0_ssm_out_hf, h_l3_attn_in) =
        write_synth_qwen35_hess(&calib_dir, &spec, "qwen35", &mut rng);

    let out_rtn = tmp_path("tied_rtn.aegon");
    let out_had0 = tmp_path("tied_gptq_had0.aegon");
    let out_had64 = tmp_path("tied_gptq_had64.aegon");

    let opts_rtn = PackOptions::new(PackProfile::Q4);
    pack_file(&hf_dir, &out_rtn, &opts_rtn, &mut |_| true).unwrap();

    let mut opts_had0 = PackOptions::new(PackProfile::Q4);
    opts_had0.trunk_gptq = true;
    opts_had0.trunk_had_log2 = 0;
    opts_had0.calib_dir = Some(calib_dir.clone());
    pack_file(&hf_dir, &out_had0, &opts_had0, &mut |_| true).unwrap();

    let mut opts_had64 = PackOptions::new(PackProfile::Q4);
    opts_had64.trunk_gptq = true;
    opts_had64.trunk_had_log2 = 6;
    opts_had64.calib_dir = Some(calib_dir.clone());
    let summary = pack_file(&hf_dir, &out_had64, &opts_had64, &mut |_| true).unwrap();
    assert_eq!(summary.arch, ModelArch::Qwen35);
    assert_eq!(summary.profile, PackProfile::Q4);

    let af_rtn = AegonFile::open(&out_rtn).unwrap();
    let af_had0 = AegonFile::open(&out_had0).unwrap();
    let af_had64 = AegonFile::open(&out_had64).unwrap();
    let ws_had64 = WeightSource::open(&out_had64).unwrap();
    assert_eq!(ws_had64.arch(), ModelArch::Qwen35);
    assert_eq!(ws_had64.hadamard_log2("token_embd.weight"), 0);
    assert_eq!(af_had64.tensor("token_embd.weight").unwrap().0.dtype, DType::Q4G32);

    for l in 0..spec.n_layers {
        let p = format!("blk.{l}");
        let trunk_names: Vec<String> = if (l + 1).is_multiple_of(spec.full_attn_interval) {
            vec![
                format!("{p}.attn_q.weight"),
                format!("{p}.attn_k.weight"),
                format!("{p}.attn_v.weight"),
                format!("{p}.attn_output.weight"),
                format!("{p}.ffn_gate.weight"),
                format!("{p}.ffn_up.weight"),
                format!("{p}.ffn_down.weight"),
            ]
        } else {
            vec![
                format!("{p}.attn_qkv.weight"),
                format!("{p}.attn_gate.weight"),
                format!("{p}.ssm_out.weight"),
                format!("{p}.ffn_gate.weight"),
                format!("{p}.ffn_up.weight"),
                format!("{p}.ffn_down.weight"),
            ]
        };
        for name in &trunk_names {
            let (e64, _) = af_had64.tensor(name).unwrap();
            assert_eq!(e64.dtype, DType::Q4G32, "{name} dtype");
            assert_eq!(e64.had_log2(), 6, "{name} had_log2");
            assert_eq!(ws_had64.hadamard_log2(name), 6, "{name} ws had_log2");
            let (e0, _) = af_had0.tensor(name).unwrap();
            assert_eq!(e0.dtype, DType::Q4G32, "{name} had0 dtype");
            assert_eq!(e0.had_log2(), 0, "{name} had0 had_log2");
        }
    }

    let src_ws = WeightSource::open_hf_dir(&hf_dir).unwrap();
    let mse_k_rtn = eval_aegon_q4_hess_mse(&af_rtn, &src_ws, "blk.3.attn_k.weight", &h_l3_attn_in);
    let mse_k_had0 =
        eval_aegon_q4_hess_mse(&af_had0, &src_ws, "blk.3.attn_k.weight", &h_l3_attn_in);
    let mse_k_had64 =
        eval_aegon_q4_hess_mse(&af_had64, &src_ws, "blk.3.attn_k.weight", &h_l3_attn_in);
    assert!(
        mse_k_had0 < mse_k_rtn * 0.85,
        "full attn_k GPTQ had0 MSE {mse_k_had0:.3e} vs RTN {mse_k_rtn:.3e}"
    );
    assert!(
        mse_k_had64 < mse_k_rtn * 0.85,
        "full attn_k GPTQ had64 MSE {mse_k_had64:.3e} vs RTN {mse_k_rtn:.3e}"
    );

    let v_perm = [0usize, 3, 1, 4, 2, 5];
    let ssm_inner = spec.ssm_v_heads * spec.ssm_v_dim;
    let h_l0_ssm_out_aegon =
        permute_hess_blocks(&h_l0_ssm_out_hf, ssm_inner, spec.ssm_v_dim, &v_perm);
    let mse_ssm_rtn =
        eval_aegon_q4_hess_mse(&af_rtn, &src_ws, "blk.0.ssm_out.weight", &h_l0_ssm_out_aegon);
    let mse_ssm_had0 =
        eval_aegon_q4_hess_mse(&af_had0, &src_ws, "blk.0.ssm_out.weight", &h_l0_ssm_out_aegon);
    let mse_ssm_had64 =
        eval_aegon_q4_hess_mse(&af_had64, &src_ws, "blk.0.ssm_out.weight", &h_l0_ssm_out_aegon);
    let mse_ssm_wrong =
        eval_aegon_q4_hess_mse(&af_had64, &src_ws, "blk.0.ssm_out.weight", &h_l0_ssm_out_hf);
    assert!(
        mse_ssm_had0 < mse_ssm_rtn * 0.85,
        "DeltaNet ssm_out GPTQ had0 MSE {mse_ssm_had0:.3e} vs RTN {mse_ssm_rtn:.3e}"
    );
    assert!(
        mse_ssm_had64 < mse_ssm_rtn * 0.85,
        "DeltaNet ssm_out GPTQ had64 MSE {mse_ssm_had64:.3e} vs RTN {mse_ssm_rtn:.3e}"
    );
    assert!(
        mse_ssm_had64 < mse_ssm_wrong * 0.70,
        "DeltaNet ssm_out permutation check failed: permuted {mse_ssm_had64:.3e} vs unpermuted {mse_ssm_wrong:.3e}"
    );

    let tokens = [5u32, 17, 42];
    let logits_bf16 = run_qwen35_ref_forward_ws(&src_ws, &tokens);
    let logits_rtn = run_qwen35_ref_forward(&out_rtn, &tokens);
    let logits_had0 = run_qwen35_ref_forward(&out_had0, &tokens);
    let logits_had64 = run_qwen35_ref_forward(&out_had64, &tokens);

    let (cos_bf64, rel_bf64) = cosine_and_rel_err(&logits_had64, &logits_bf16);
    let (cos0, rel0) = cosine_and_rel_err(&logits_had0, &logits_rtn);
    let (cos64, rel64) = cosine_and_rel_err(&logits_had64, &logits_rtn);
    assert!(
        cos_bf64 > 0.99 && rel_bf64 < 0.15,
        "had64 vs bf16 logits parity failed: cos={cos_bf64:.6}, rel={rel_bf64:.6}"
    );
    assert!(
        cos0 > 0.99 && rel0 < 0.15,
        "had0 logits parity failed: cos={cos0:.6}, rel={rel0:.6}"
    );
    assert!(
        cos64 > 0.99 && rel64 < 0.15,
        "had64 logits parity failed: cos={cos64:.6}, rel={rel64:.6}"
    );

    for p in [&out_rtn, &out_had0, &out_had64] {
        let _ = fs::remove_file(p);
    }
    let _ = fs::remove_dir_all(&calib_dir);
    let _ = fs::remove_dir_all(&hf_dir);
}

#[test]
fn qwen35_trunk_gptq_untied_lm_head_present_and_absent() {
    let spec = SynthQwen35Spec {
        vocab: 272,
        hs: 64,
        inter: 64,
        n_layers: 2,
        full_attn_interval: 2,
        n_heads: 2,
        n_kv: 1,
        head_dim: 64,
        ssm_k_heads: 2,
        ssm_v_heads: 2,
        ssm_state: 32,
        ssm_v_dim: 32,
        conv_k: 4,
        tie_word_embeddings: false,
    };
    let hf_dir = tmp_path("hf_untied");
    let calib_dir = tmp_path("calib_untied");
    build_synthetic_qwen35_hf(&hf_dir, &spec);
    let mut rng = Rng(0xfeed_face_cafe_beef);
    write_synth_qwen35_hess(&calib_dir, &spec, "qwen35", &mut rng);

    let out_rtn = tmp_path("untied_rtn.aegon");
    let out_no_lm = tmp_path("untied_no_lm.aegon");
    let out_with_lm = tmp_path("untied_with_lm.aegon");

    pack_file(&hf_dir, &out_rtn, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();

    let mut opts = PackOptions::new(PackProfile::Q4);
    opts.trunk_gptq = true;
    opts.trunk_had_log2 = 6;
    opts.calib_dir = Some(calib_dir.clone());
    pack_file(&hf_dir, &out_no_lm, &opts, &mut |_| true).unwrap();

    let af_rtn = AegonFile::open(&out_rtn).unwrap();
    let af_no_lm = AegonFile::open(&out_no_lm).unwrap();
    let (e_rtn, b_rtn) = af_rtn.tensor("output.weight").unwrap();
    let (e_no, b_no) = af_no_lm.tensor("output.weight").unwrap();
    assert_eq!(e_no.dtype, DType::Q4G32);
    assert_eq!(e_no.had_log2(), 0);
    assert_eq!(e_no.shape, e_rtn.shape);
    assert_eq!(b_no, b_rtn);

    let h_lm = rng.make_corr_hess(spec.hs);
    write_triu_f64_hessian(
        &calib_dir.join("trunk_hess").join("lm_head_in.triu.f64"),
        &h_lm,
        spec.hs,
    )
    .unwrap();
    pack_file(&hf_dir, &out_with_lm, &opts, &mut |_| true).unwrap();

    let af_with_lm = AegonFile::open(&out_with_lm).unwrap();
    let (e_w, _) = af_with_lm.tensor("output.weight").unwrap();
    assert_eq!(e_w.dtype, DType::Q4G32);
    assert_eq!(e_w.had_log2(), 0);

    let src_ws = WeightSource::open_hf_dir(&hf_dir).unwrap();
    let mse_lm_rtn = eval_aegon_q4_hess_mse(&af_rtn, &src_ws, "output.weight", &h_lm);
    let mse_lm_gptq = eval_aegon_q4_hess_mse(&af_with_lm, &src_ws, "output.weight", &h_lm);
    assert!(
        mse_lm_gptq < mse_lm_rtn * 0.85,
        "untied output.weight GPTQ MSE {mse_lm_gptq:.3e} vs RTN {mse_lm_rtn:.3e}"
    );

    let tokens = [3u32, 11];
    let logits_rtn = run_qwen35_ref_forward(&out_rtn, &tokens);
    let logits_gptq = run_qwen35_ref_forward(&out_with_lm, &tokens);
    let (cos, rel) = cosine_and_rel_err(&logits_gptq, &logits_rtn);
    assert!(
        cos > 0.99 && rel < 0.15,
        "untied logits parity failed: cos={cos:.6}, rel={rel:.6}"
    );

    for p in [&out_rtn, &out_no_lm, &out_with_lm] {
        let _ = fs::remove_file(p);
    }
    let _ = fs::remove_dir_all(&calib_dir);
    let _ = fs::remove_dir_all(&hf_dir);
}

#[test]
fn qwen35_trunk_gptq_negative_validations() {
    let spec = SynthQwen35Spec {
        vocab: 272,
        hs: 128,
        inter: 192,
        n_layers: 2,
        full_attn_interval: 2,
        n_heads: 2,
        n_kv: 1,
        head_dim: 64,
        ssm_k_heads: 2,
        ssm_v_heads: 6,
        ssm_state: 32,
        ssm_v_dim: 32,
        conv_k: 4,
        tie_word_embeddings: true,
    };
    let hf_dir = tmp_path("hf_neg");
    let calib_dir = tmp_path("calib_neg");
    let out_bad = tmp_path("neg_bad.aegon");
    build_synthetic_qwen35_hf(&hf_dir, &spec);
    let mut rng = Rng(0x0bad_c0de_1122_3344);
    write_synth_qwen35_hess(&calib_dir, &spec, "qwen35", &mut rng);

    for prof in [
        PackProfile::Q3M,
        PackProfile::Q3S,
        PackProfile::Q2M,
        PackProfile::Bf16,
    ] {
        let mut opts = PackOptions::new(prof);
        opts.trunk_gptq = true;
        opts.trunk_had_log2 = 6;
        opts.calib_dir = Some(calib_dir.clone());
        let err = pack_file(&hf_dir, &out_bad, &opts, &mut |_| true).unwrap_err();
        assert!(
            matches!(err, PackError::InvalidArg(_)),
            "expected InvalidArg for {prof:?}, got {err:?}"
        );
    }

    let mut no_gptq_had = PackOptions::new(PackProfile::Q4);
    no_gptq_had.trunk_had_log2 = 6;
    assert!(matches!(
        pack_file(&hf_dir, &out_bad, &no_gptq_had, &mut |_| true),
        Err(PackError::InvalidArg(_))
    ));

    let mut no_calib = PackOptions::new(PackProfile::Q4);
    no_calib.trunk_gptq = true;
    assert!(matches!(
        pack_file(&hf_dir, &out_bad, &no_calib, &mut |_| true),
        Err(PackError::InvalidArg(_))
    ));

    let mut calib_without_gptq = PackOptions::new(PackProfile::Q4);
    calib_without_gptq.calib_dir = Some(calib_dir.clone());
    assert!(matches!(
        pack_file(&hf_dir, &out_bad, &calib_without_gptq, &mut |_| true),
        Err(PackError::InvalidArg(_))
    ));

    let mut with_copy = PackOptions::new(PackProfile::Q4);
    with_copy.copy_experts_from = Some(out_bad.clone());
    assert!(matches!(
        pack_file(&hf_dir, &out_bad, &with_copy, &mut |_| true),
        Err(PackError::InvalidArg(_))
    ));

    let mut bad_had128 = PackOptions::new(PackProfile::Q4);
    bad_had128.trunk_gptq = true;
    bad_had128.trunk_had_log2 = 7;
    bad_had128.calib_dir = Some(calib_dir.clone());
    let err_128 = pack_file(&hf_dir, &out_bad, &bad_had128, &mut |_| true).unwrap_err();
    assert!(
        err_128.to_string().contains("128"),
        "expected block-128 incompatibility error, got: {err_128}"
    );

    let calib_wrong_arch = tmp_path("calib_neg_wrong_arch");
    write_synth_qwen35_hess(&calib_wrong_arch, &spec, "gemma4", &mut rng);
    let mut wrong_arch_opts = PackOptions::new(PackProfile::Q4);
    wrong_arch_opts.trunk_gptq = true;
    wrong_arch_opts.trunk_had_log2 = 6;
    wrong_arch_opts.calib_dir = Some(calib_wrong_arch.clone());
    let err_arch = pack_file(&hf_dir, &out_bad, &wrong_arch_opts, &mut |_| true).unwrap_err();
    assert!(
        err_arch.to_string().contains("qwen35") && err_arch.to_string().contains("gemma4"),
        "expected arch mismatch error, got: {err_arch}"
    );

    let gguf_path = tmp_path("neg_dummy.gguf");
    {
        let mut g = Vec::new();
        g.extend_from_slice(b"GGUF");
        g.extend_from_slice(&3u32.to_le_bytes());
        g.extend_from_slice(&0u64.to_le_bytes());
        g.extend_from_slice(&1u64.to_le_bytes());
        let k = b"general.architecture";
        let v = b"qwen35";
        g.extend_from_slice(&(k.len() as u64).to_le_bytes());
        g.extend_from_slice(k);
        g.extend_from_slice(&8u32.to_le_bytes());
        g.extend_from_slice(&(v.len() as u64).to_le_bytes());
        g.extend_from_slice(v);
        while g.len() % 32 != 0 {
            g.push(0);
        }
        fs::write(&gguf_path, g).unwrap();
    }
    let mut gguf_opts = PackOptions::new(PackProfile::Q4);
    gguf_opts.trunk_gptq = true;
    gguf_opts.trunk_had_log2 = 6;
    gguf_opts.calib_dir = Some(calib_dir.clone());
    let err_gguf = pack_file(&gguf_path, &out_bad, &gguf_opts, &mut |_| true).unwrap_err();
    assert!(
        matches!(err_gguf, PackError::InvalidArg(_))
            && err_gguf.to_string().contains("GGUF"),
        "expected GGUF InvalidArg, got: {err_gguf:?}"
    );
    let _ = fs::remove_file(&gguf_path);

    let missing_file = calib_dir.join("trunk_hess").join("layer00.attn_o_in.triu.f64");
    fs::remove_file(&missing_file).unwrap();
    let mut missing_opts = PackOptions::new(PackProfile::Q4);
    missing_opts.trunk_gptq = true;
    missing_opts.trunk_had_log2 = 6;
    missing_opts.calib_dir = Some(calib_dir.clone());
    let err_missing = pack_file(&hf_dir, &out_bad, &missing_opts, &mut |_| true).unwrap_err();
    assert!(
        err_missing
            .to_string()
            .contains("layer00.attn_o_in.triu.f64"),
        "expected missing file error to name layer00.attn_o_in.triu.f64, got: {err_missing}"
    );

    let _ = fs::remove_file(&out_bad);
    let _ = fs::remove_dir_all(&calib_wrong_arch);
    let _ = fs::remove_dir_all(&calib_dir);
    let _ = fs::remove_dir_all(&hf_dir);
}
