use super::*;
use crate::gptq::write_triu_f64_hessian;
use crate::quant::dequantize_row_q4_g32;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn tmp_path(tag: &str) -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "aegon_gemma4_tgptq_{}_{}_{}",
        std::process::id(),
        id,
        tag
    ))
}

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<u64>, &[u8])]) {
    let mut hdr_entries = Vec::with_capacity(tensors.len());
    let mut off = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        let end = off + bytes.len();
        let sh: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        hdr_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
            sh.join(",")
        ));
        off = end;
    }
    let hdr = format!("{{{}}}", hdr_entries.join(","));
    let hdr_bytes = hdr.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + off);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    for (_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    std::fs::write(path, out).unwrap();
}

fn write_hf_byte_tokenizer(path: &Path) {
    let mut vocab_entries = Vec::new();
    for b in 0u8..=255 {
        let ch = match b {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as char,
            _ => {
                let mut n = 0u32;
                for x in 0..b {
                    if !matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                        n += 1;
                    }
                }
                char::from_u32(256 + n).unwrap()
            }
        };
        let s = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c => c.to_string(),
        };
        vocab_entries.push(format!("\"{s}\":{b}"));
    }
    let json = format!(
        r#"{{
            "normalizer": null,
            "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}},
            "added_tokens": [
                {{"id": 256, "content": "<bos>", "special": true}},
                {{"id": 257, "content": "<eos>", "special": true}}
            ],
            "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}
        }}"#,
        vocab_entries.join(",")
    );
    std::fs::write(path, json).unwrap();
}

fn gen_bf16_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut out = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) * 2.0 - 1.0;
        let b = f32_to_bf16(u * scale);
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

fn gen_bf16_const(n: usize, val: f32) -> Vec<u8> {
    let b = f32_to_bf16(val).to_le_bytes();
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        out.extend_from_slice(&b);
    }
    out
}

fn build_tiny_gemma4_hf_dir(dir: &Path, ple_dim: usize) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();

    let vocab = 260usize;
    let hs = 64usize;
    let inter = 128usize;
    let n_layers = 4usize;
    let n_heads = 2usize;
    let n_kv = 1usize;
    let hd_s = 32usize;
    let hd_f = 64usize;
    let kv_shared = 2usize;

    let cfg_json = format!(
        r#"{{
            "model_type": "gemma4",
            "text_config": {{
                "vocab_size": {vocab},
                "hidden_size": {hs},
                "intermediate_size": {inter},
                "use_double_wide_mlp": true,
                "num_hidden_layers": {n_layers},
                "num_attention_heads": {n_heads},
                "num_key_value_heads": {n_kv},
                "head_dim": {hd_s},
                "global_head_dim": {hd_f},
                "sliding_window": 16,
                "num_kv_shared_layers": {kv_shared},
                "hidden_size_per_layer_input": {ple_dim},
                "vocab_size_per_layer_input": {vocab},
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": true,
                "bos_token_id": 256,
                "eos_token_id": 257,
                "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0}},
                    "full_attention": {{"rope_theta": 1000000.0, "partial_rotary_factor": 0.25}}
                }}
            }}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    write_hf_byte_tokenizer(&dir.join("tokenizer.json"));

    let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    owned.push((
        "model.language_model.embed_tokens.weight".into(),
        vec![vocab as u64, hs as u64],
        gen_bf16_matrix(vocab, hs, 1, 0.08),
    ));
    if ple_dim > 0 {
        owned.push((
            "model.language_model.embed_tokens_per_layer.weight".into(),
            vec![vocab as u64, (n_layers * ple_dim) as u64],
            gen_bf16_matrix(vocab, n_layers * ple_dim, 2, 0.08),
        ));
        owned.push((
            "model.language_model.per_layer_model_projection.weight".into(),
            vec![(n_layers * ple_dim) as u64, hs as u64],
            gen_bf16_matrix(n_layers * ple_dim, hs, 3, 0.08),
        ));
        owned.push((
            "model.language_model.per_layer_projection_norm.weight".into(),
            vec![ple_dim as u64],
            gen_bf16_const(ple_dim, 1.0),
        ));
    }
    owned.push((
        "model.language_model.norm.weight".into(),
        vec![hs as u64],
        gen_bf16_const(hs, 1.0),
    ));

    for l in 0..n_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let is_full = l % 2 == 1;
        let is_shared = l >= n_layers - kv_shared;
        let hd = if is_full { hd_f } else { hd_s };
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let layer_inter = if is_shared { inter * 2 } else { inter };
        let base_seed = 100 + (l as u64) * 32;

        owned.push((format!("{pfx}.input_layernorm.weight"), vec![hs as u64], gen_bf16_const(hs, 1.0)));
        owned.push((format!("{pfx}.post_attention_layernorm.weight"), vec![hs as u64], gen_bf16_const(hs, 0.25)));
        owned.push((format!("{pfx}.pre_feedforward_layernorm.weight"), vec![hs as u64], gen_bf16_const(hs, 1.0)));
        owned.push((format!("{pfx}.post_feedforward_layernorm.weight"), vec![hs as u64], gen_bf16_const(hs, 0.25)));
        owned.push((format!("{pfx}.layer_scalar"), vec![1], gen_bf16_const(1, 1.0)));
        owned.push((format!("{pfx}.self_attn.q_norm.weight"), vec![hd as u64], gen_bf16_const(hd, 1.0)));

        owned.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![q_dim as u64, hs as u64],
            gen_bf16_matrix(q_dim, hs, base_seed + 1, 0.12),
        ));
        owned.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![hs as u64, q_dim as u64],
            gen_bf16_matrix(hs, q_dim, base_seed + 2, 0.12),
        ));
        if !is_shared {
            owned.push((format!("{pfx}.self_attn.k_norm.weight"), vec![hd as u64], gen_bf16_const(hd, 1.0)));
            owned.push((
                format!("{pfx}.self_attn.k_proj.weight"),
                vec![kv_dim as u64, hs as u64],
                gen_bf16_matrix(kv_dim, hs, base_seed + 3, 0.12),
            ));
            owned.push((
                format!("{pfx}.self_attn.v_proj.weight"),
                vec![kv_dim as u64, hs as u64],
                gen_bf16_matrix(kv_dim, hs, base_seed + 4, 0.12),
            ));
        }
        owned.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![layer_inter as u64, hs as u64],
            gen_bf16_matrix(layer_inter, hs, base_seed + 5, 0.12),
        ));
        owned.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![layer_inter as u64, hs as u64],
            gen_bf16_matrix(layer_inter, hs, base_seed + 6, 0.12),
        ));
        owned.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![hs as u64, layer_inter as u64],
            gen_bf16_matrix(hs, layer_inter, base_seed + 7, 0.12),
        ));
        if ple_dim > 0 {
            owned.push((
                format!("{pfx}.per_layer_input_gate.weight"),
                vec![ple_dim as u64, hs as u64],
                gen_bf16_matrix(ple_dim, hs, base_seed + 8, 0.10),
            ));
            owned.push((
                format!("{pfx}.per_layer_projection.weight"),
                vec![hs as u64, ple_dim as u64],
                gen_bf16_matrix(hs, ple_dim, base_seed + 9, 0.10),
            ));
            owned.push((
                format!("{pfx}.post_per_layer_input_norm.weight"),
                vec![hs as u64],
                gen_bf16_const(hs, 0.25),
            ));
        }
    }

    let entries: Vec<(&str, &str, Vec<u64>, &[u8])> = owned
        .iter()
        .map(|(n, s, b)| (n.as_str(), "BF16", s.clone(), b.as_slice()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &entries);
}

fn make_corr_hess(cols: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    let mut next_f = || -> f64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (((s >> 40) as u32) as f64 / ((1u32 << 24) as f64)) * 2.0 - 1.0
    };
    let m = cols * 3;
    let mut basis = vec![0.0f64; 4 * cols];
    for v in &mut basis {
        *v = next_f();
    }
    let mut h = vec![0.0f64; cols * cols];
    let mut x = vec![0.0f64; cols];
    for _ in 0..m {
        let c0 = next_f() * 3.0;
        let c1 = next_f() * 2.0;
        let c2 = next_f() * 1.5;
        let c3 = next_f() * 1.0;
        for j in 0..cols {
            x[j] = c0 * basis[j]
                + c1 * basis[cols + j]
                + c2 * basis[2 * cols + j]
                + c3 * basis[3 * cols + j]
                + next_f();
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

fn write_gemma4_trunk_hess(
    calib_dir: &Path,
    arch: &str,
    layers: usize,
    hidden: usize,
    ple_dim: usize,
    include_ple: bool,
) -> HashMap<String, Vec<f64>> {
    let th_dir = calib_dir.join("trunk_hess");
    let _ = std::fs::remove_dir_all(&th_dir);
    std::fs::create_dir_all(&th_dir).unwrap();
    let extra_meta = if arch == "gqa_dense" {
        "attn_o_cols=64\n"
    } else {
        ""
    };
    std::fs::write(
        th_dir.join("meta.txt"),
        format!(
            "version=1\nformat=triu_f64_le\narch={arch}\nmodel=synth_gemma4\ntokens=256\ndocs=4\nlayers={layers}\nhidden={hidden}\n{extra_meta}"
        ),
    )
    .unwrap();

    let mut hess_map = HashMap::new();
    for l in 0..layers {
        let is_full = l % 2 == 1;
        let is_shared = l >= layers - 2;
        let o_cols = if is_full { 128 } else { 64 };
        let down_cols = if is_shared { 256 } else { 128 };
        let base = (l as u64 + 1) * 100;

        let entries: Vec<(&str, usize, u64)> = {
            let mut v = vec![
                ("attn_in", hidden, base + 1),
                ("attn_o_in", o_cols, base + 2),
                ("mlp_in", hidden, base + 3),
                ("mlp_down_in", down_cols, base + 4),
            ];
            if include_ple && ple_dim > 0 {
                v.push(("ple_gate_in", hidden, base + 5));
                v.push(("ple_proj_in", ple_dim, base + 6));
            }
            v
        };
        for (key, cols, seed) in entries {
            let fname = format!("layer{l:02}.{key}.triu.f64");
            let h = make_corr_hess(cols, seed);
            write_triu_f64_hessian(&th_dir.join(&fname), &h, cols).unwrap();
            hess_map.insert(fname, h);
        }
    }
    hess_map
}

fn eval_q4_hess_mse(
    model_dir: &Path,
    af: &AegonFile,
    aegon_name: &str,
    hf_name: &str,
    h: &[f64],
) -> f64 {
    let shards = StShardSet::open(model_dir).unwrap();
    let (e, b) = af.tensor(aegon_name).unwrap();
    let rows = e.shape[0] as usize;
    let cols = e.shape[1] as usize;
    let had = e.had_log2();
    let mut w_ref = vec![0.0f32; rows * cols];
    shards.read_matrix_f32_rot(hf_name, rows, cols, 0, &mut w_ref).unwrap();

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
                s += h[i * cols + j] * diff[j];
            }
            mse += diff[i] * s;
        }
    }
    mse
}

fn rmsnorm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&xi, &wi)| xi * inv * wi).collect()
}

fn rmsnorm_noscale_ref(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().map(|&xi| xi * inv).collect()
}

fn gelu_tanh_ref(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

fn matvec_ws(ws: &WeightSource, name: &str, x: &[f32]) -> Vec<f32> {
    let (rows, cols) = ws.matrix_shape(name).unwrap();
    assert_eq!(cols, x.len(), "{name} cols mismatch");
    let had = ws.hadamard_log2(name);
    let mut x_rot = x.to_vec();
    if had > 0 {
        fwht_inplace(&mut x_rot, had);
    }
    let mut row = vec![0.0f32; cols];
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        ws.read_matrix_row_f32(name, r, &mut row).unwrap();
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x_rot[c];
        }
        out[r] = acc;
    }
    out
}

fn apply_rope_ref(vec: &mut [f32], pos: usize, theta: f32, partial: f32) {
    let hd = vec.len();
    let half = hd / 2;
    let rot_angles = ((partial * hd as f32) / 2.0) as usize;
    for k in 0..rot_angles {
        let inv = 1.0 / theta.powf((2 * k) as f32 / hd as f32);
        let ang = (pos as f32) * inv;
        let (s, c) = ang.sin_cos();
        let x0 = vec[k];
        let x1 = vec[k + half];
        vec[k] = x0 * c - x1 * s;
        vec[k + half] = x0 * s + x1 * c;
    }
}

fn gemma4_forward_logits(aegon_path: &Path, tokens: &[u32]) -> Vec<f32> {
    let ws = WeightSource::open(aegon_path).unwrap();
    let cfg = ws.load_gemma4_config().unwrap();
    let hs = cfg.hidden_size;
    let ple_dim = cfg.hidden_size_per_layer_input;
    let n_layers = cfg.num_hidden_layers;
    let first_shared = cfg.first_kv_shared_layer();

    for l in 0..n_layers {
        let p = format!("l{l}");
        let q_had = ws.hadamard_log2(&format!("{p}.q"));
        if !cfg.is_kv_shared(l) {
            assert_eq!(ws.hadamard_log2(&format!("{p}.k")), q_had);
            if ws.has_tensor(&format!("{p}.v")) {
                assert_eq!(ws.hadamard_log2(&format!("{p}.v")), q_had);
            }
        }
        assert_eq!(ws.hadamard_log2(&format!("{p}.gate")), ws.hadamard_log2(&format!("{p}.up")));
    }

    let mut kv_k: Vec<Vec<Vec<f32>>> = vec![Vec::new(); first_shared];
    let mut kv_v: Vec<Vec<Vec<f32>>> = vec![Vec::new(); first_shared];
    let final_norm = ws.read_f32_vec("final_norm").unwrap();
    let ple_proj_norm = if ple_dim > 0 {
        ws.read_f32_vec("ple_proj_norm").unwrap()
    } else {
        Vec::new()
    };

    let mut logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let mut h = vec![0.0f32; hs];
        ws.lookup_row_f32("embed", tok as usize, &mut h).unwrap();
        let emb_scale = (hs as f32).sqrt();
        for v in &mut h {
            *v *= emb_scale;
        }

        let ple_all = if ple_dim > 0 {
            let mut ple_tok = vec![0.0f32; n_layers * ple_dim];
            ws.lookup_row_f32("ple", tok as usize, &mut ple_tok).unwrap();
            let ple_s = (ple_dim as f32).sqrt();
            for v in &mut ple_tok {
                *v *= ple_s;
            }
            let mut mp = matvec_ws(&ws, "ple_model_proj", &h);
            let inv_hs = 1.0 / (hs as f32).sqrt();
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            for l in 0..n_layers {
                let s = &mut mp[l * ple_dim..(l + 1) * ple_dim];
                for v in s.iter_mut() {
                    *v *= inv_hs;
                }
                let normed = rmsnorm_ref(s, &ple_proj_norm, cfg.rms_norm_eps);
                for i in 0..ple_dim {
                    ple_tok[l * ple_dim + i] = (normed[i] + ple_tok[l * ple_dim + i]) * inv_sqrt2;
                }
            }
            ple_tok
        } else {
            Vec::new()
        };

        for l in 0..n_layers {
            let p = format!("l{l}");
            let is_full = cfg.layer_types[l] == LayerType::Full;
            let hd = cfg.layer_head_dim(l);
            let theta = if is_full { cfg.rope_theta_full } else { cfg.rope_theta_sliding };
            let partial = if is_full { cfg.partial_rotary_factor_full } else { 1.0 };

            let in_nw = ws.read_f32_vec(&format!("{p}.in_norm")).unwrap();
            let post_attn_nw = ws.read_f32_vec(&format!("{p}.post_attn_norm")).unwrap();
            let pre_ffn_nw = ws.read_f32_vec(&format!("{p}.pre_ffn_norm")).unwrap();
            let post_ffn_nw = ws.read_f32_vec(&format!("{p}.post_ffn_norm")).unwrap();
            let q_nw = ws.read_f32_vec(&format!("{p}.q_norm")).unwrap();
            let scalar = ws.read_f32_vec(&format!("{p}.scalar")).unwrap()[0];

            let xn = rmsnorm_ref(&h, &in_nw, cfg.rms_norm_eps);
            let mut q = matvec_ws(&ws, &format!("{p}.q"), &xn);
            for head in 0..cfg.num_attention_heads {
                let qh = &mut q[head * hd..(head + 1) * hd];
                let qn = rmsnorm_ref(qh, &q_nw, cfg.rms_norm_eps);
                qh.copy_from_slice(&qn);
                apply_rope_ref(qh, pos, theta, partial);
            }

            let kv_idx = cfg.kv_cache_layer(l);
            if !cfg.is_kv_shared(l) {
                let k_nw = ws.read_f32_vec(&format!("{p}.k_norm")).unwrap();
                let mut k = matvec_ws(&ws, &format!("{p}.k"), &xn);
                let mut v = if ws.has_tensor(&format!("{p}.v")) {
                    matvec_ws(&ws, &format!("{p}.v"), &xn)
                } else {
                    k.clone()
                };
                for kvh in 0..cfg.num_key_value_heads {
                    let kh = &mut k[kvh * hd..(kvh + 1) * hd];
                    let kn = rmsnorm_ref(kh, &k_nw, cfg.rms_norm_eps);
                    kh.copy_from_slice(&kn);
                    apply_rope_ref(kh, pos, theta, partial);
                    let vh = &mut v[kvh * hd..(kvh + 1) * hd];
                    let vn = rmsnorm_noscale_ref(vh, cfg.rms_norm_eps);
                    vh.copy_from_slice(&vn);
                }
                kv_k[kv_idx].push(k);
                kv_v[kv_idx].push(v);
            }

            let seq_len = kv_k[kv_idx].len();
            let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;
            let mut attn_out = vec![0.0f32; cfg.num_attention_heads * hd];
            for head in 0..cfg.num_attention_heads {
                let kvh = head / gqa_group;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(seq_len);
                let mut max_s = f32::NEG_INFINITY;
                for s_i in 0..seq_len {
                    let kh = &kv_k[kv_idx][s_i][kvh * hd..(kvh + 1) * hd];
                    let dot: f32 = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum();
                    if dot > max_s {
                        max_s = dot;
                    }
                    scores.push(dot);
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let oh = &mut attn_out[head * hd..(head + 1) * hd];
                for s_i in 0..seq_len {
                    let w = scores[s_i] / sum_e;
                    let vh = &kv_v[kv_idx][s_i][kvh * hd..(kvh + 1) * hd];
                    for d in 0..hd {
                        oh[d] += w * vh[d];
                    }
                }
            }

            let o = matvec_ws(&ws, &format!("{p}.o"), &attn_out);
            let o_n = rmsnorm_ref(&o, &post_attn_nw, cfg.rms_norm_eps);
            for i in 0..hs {
                h[i] += o_n[i];
            }

            let ffn_in = rmsnorm_ref(&h, &pre_ffn_nw, cfg.rms_norm_eps);
            let mut gate = matvec_ws(&ws, &format!("{p}.gate"), &ffn_in);
            let up = matvec_ws(&ws, &format!("{p}.up"), &ffn_in);
            for i in 0..gate.len() {
                gate[i] = gelu_tanh_ref(gate[i]) * up[i];
            }
            let down = matvec_ws(&ws, &format!("{p}.down"), &gate);
            let down_n = rmsnorm_ref(&down, &post_ffn_nw, cfg.rms_norm_eps);
            for i in 0..hs {
                h[i] += down_n[i];
            }

            if ple_dim > 0 {
                let mut pg = matvec_ws(&ws, &format!("{p}.ple_gate"), &h);
                let ple_l = &ple_all[l * ple_dim..(l + 1) * ple_dim];
                for i in 0..ple_dim {
                    pg[i] = gelu_tanh_ref(pg[i]) * ple_l[i];
                }
                let pp = matvec_ws(&ws, &format!("{p}.ple_proj"), &pg);
                let post_ple_nw = ws.read_f32_vec(&format!("{p}.post_ple_norm")).unwrap();
                let pp_n = rmsnorm_ref(&pp, &post_ple_nw, cfg.rms_norm_eps);
                for i in 0..hs {
                    h[i] += pp_n[i];
                }
            }

            for v in &mut h {
                *v *= scalar;
            }
        }

        let hn = rmsnorm_ref(&h, &final_norm, cfg.rms_norm_eps);
        let mut lg = matvec_ws(&ws, "embed", &hn);
        if cfg.final_logit_softcapping > 0.0 {
            let cap = cfg.final_logit_softcapping;
            for v in &mut lg {
                *v = cap * (*v / cap).tanh();
            }
        }
        logits = lg;
    }
    logits
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt())
}

#[test]
fn gemma4_trunk_gptq_had64_without_and_with_ple_and_forward_parity() {
    let model_dir = TempDirGuard(tmp_path("hf_model"));
    build_tiny_gemma4_hf_dir(&model_dir.0, 64);

    let out_rtn_a = TempFileGuard(tmp_path("rtn_a.aegon"));
    let out_rtn_b = TempFileGuard(tmp_path("rtn_b.aegon"));
    let sum_rtn_a = pack_file(&model_dir.0, &out_rtn_a.0, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    let _ = pack_file(&model_dir.0, &out_rtn_b.0, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    assert_eq!(sum_rtn_a.arch, ModelArch::Gemma4);
    assert_eq!(sum_rtn_a.profile, PackProfile::Q4);
    assert_eq!(sum_rtn_a.had_log2, 0);
    assert_eq!(
        std::fs::read(&out_rtn_a.0).unwrap(),
        std::fs::read(&out_rtn_b.0).unwrap(),
        "default RTN Q4 output must remain deterministic and byte-identical"
    );

    let af_rtn = AegonFile::open(&out_rtn_a.0).unwrap();
    for t in &af_rtn.tensors {
        assert_eq!(t.had_log2(), 0, "RTN tensor {} must have had_log2=0", t.name);
    }

    let calib_no_ple = TempDirGuard(tmp_path("calib_no_ple"));
    let hess_no_ple = write_gemma4_trunk_hess(&calib_no_ple.0, "gemma4", 4, 64, 64, false);
    let out_no_ple = TempFileGuard(tmp_path("gptq_had64_no_ple.aegon"));
    let mut opts_no_ple = PackOptions::new(PackProfile::Q4);
    opts_no_ple.trunk_gptq = true;
    opts_no_ple.trunk_had_log2 = 6;
    opts_no_ple.calib_dir = Some(calib_no_ple.0.clone());
    let sum_no_ple = pack_file(&model_dir.0, &out_no_ple.0, &opts_no_ple, &mut |_| true).unwrap();
    assert_eq!(sum_no_ple.arch, ModelArch::Gemma4);
    assert_eq!(sum_no_ple.profile, PackProfile::Q4);
    assert_eq!(sum_no_ple.had_log2, 6);

    let af_no_ple = AegonFile::open(&out_no_ple.0).unwrap();
    for unrot in ["embed", "ple", "ple_model_proj"] {
        let (e, _) = af_no_ple.tensor(unrot).unwrap();
        assert_eq!(e.dtype, DType::Q4G32, "{unrot} must be Q4G32");
        assert_eq!(e.had_log2(), 0, "{unrot} must stay unrotated");
    }
    for l in 0..4usize {
        let p = format!("l{l}");
        for suf in ["q", "o", "gate", "up", "down"] {
            let name = format!("{p}.{suf}");
            let (e, _) = af_no_ple.tensor(&name).unwrap();
            assert_eq!(e.dtype, DType::Q4G32, "{name} must be Q4G32");
            assert_eq!(e.had_log2(), 6, "{name} must have had_log2=6");
        }
        if l < 2 {
            for suf in ["k", "v"] {
                let name = format!("{p}.{suf}");
                let (e, _) = af_no_ple.tensor(&name).unwrap();
                assert_eq!(e.dtype, DType::Q4G32, "{name} must be Q4G32");
                assert_eq!(e.had_log2(), 6, "{name} must have had_log2=6");
            }
        } else {
            assert!(af_no_ple.tensor(&format!("{p}.k")).is_err());
            assert!(af_no_ple.tensor(&format!("{p}.v")).is_err());
            assert!(af_no_ple.tensor(&format!("{p}.k_norm")).is_err());
        }
        for suf in ["ple_gate", "ple_proj"] {
            let name = format!("{p}.{suf}");
            let (e_gptq, b_gptq) = af_no_ple.tensor(&name).unwrap();
            let (e_rtn, b_rtn) = af_rtn.tensor(&name).unwrap();
            assert_eq!(e_gptq.dtype, DType::Q4G32);
            assert_eq!(e_gptq.had_log2(), 0, "{name} must stay unrotated when PLE Hessian is absent");
            assert_eq!(e_gptq.shape, e_rtn.shape);
            assert_eq!(b_gptq, b_rtn, "{name} must match RTN byte-for-byte when PLE Hessian is absent");
        }
    }

    for (aegon_n, hf_n, h_key) in [
        ("l0.q", "model.language_model.layers.0.self_attn.q_proj.weight", "layer00.attn_in.triu.f64"),
        ("l1.o", "model.language_model.layers.1.self_attn.o_proj.weight", "layer01.attn_o_in.triu.f64"),
        ("l2.down", "model.language_model.layers.2.mlp.down_proj.weight", "layer02.mlp_down_in.triu.f64"),
    ] {
        let h = &hess_no_ple[h_key];
        let mse_rtn = eval_q4_hess_mse(&model_dir.0, &af_rtn, aegon_n, hf_n, h);
        let mse_gptq = eval_q4_hess_mse(&model_dir.0, &af_no_ple, aegon_n, hf_n, h);
        assert!(
            mse_gptq < mse_rtn * 0.80,
            "{aegon_n}: expected GPTQ+Had64 MSE ({mse_gptq:.3e}) < 0.80 * RTN ({mse_rtn:.3e})"
        );
    }

    let calib_with_ple = TempDirGuard(tmp_path("calib_with_ple"));
    let hess_with_ple = write_gemma4_trunk_hess(&calib_with_ple.0, "gemma4", 4, 64, 64, true);
    let out_with_ple = TempFileGuard(tmp_path("gptq_had64_with_ple.aegon"));
    let mut opts_with_ple = PackOptions::new(PackProfile::Q4);
    opts_with_ple.trunk_gptq = true;
    opts_with_ple.trunk_had_log2 = 6;
    opts_with_ple.calib_dir = Some(calib_with_ple.0.clone());
    let sum_with_ple = pack_file(&model_dir.0, &out_with_ple.0, &opts_with_ple, &mut |_| true).unwrap();
    assert_eq!(sum_with_ple.had_log2, 6);

    let af_with_ple = AegonFile::open(&out_with_ple.0).unwrap();
    for unrot in ["embed", "ple", "ple_model_proj"] {
        assert_eq!(af_with_ple.tensor(unrot).unwrap().0.had_log2(), 0);
    }
    for l in 0..4usize {
        let p = format!("l{l}");
        for suf in ["q", "o", "gate", "up", "down", "ple_gate", "ple_proj"] {
            let name = format!("{p}.{suf}");
            let (e, _) = af_with_ple.tensor(&name).unwrap();
            assert_eq!(e.dtype, DType::Q4G32, "{name} must be Q4G32");
            assert_eq!(e.had_log2(), 6, "{name} must have had_log2=6");
        }
    }
    let mse_ple_rtn = eval_q4_hess_mse(
        &model_dir.0,
        &af_rtn,
        "l0.ple_proj",
        "model.language_model.layers.0.per_layer_projection.weight",
        &hess_with_ple["layer00.ple_proj_in.triu.f64"],
    );
    let mse_ple_gptq = eval_q4_hess_mse(
        &model_dir.0,
        &af_with_ple,
        "l0.ple_proj",
        "model.language_model.layers.0.per_layer_projection.weight",
        &hess_with_ple["layer00.ple_proj_in.triu.f64"],
    );
    assert!(
        mse_ple_gptq < mse_ple_rtn * 0.80,
        "l0.ple_proj: expected GPTQ+Had64 MSE ({mse_ple_gptq:.3e}) < 0.80 * RTN ({mse_ple_rtn:.3e})"
    );

    let out_had0 = TempFileGuard(tmp_path("gptq_had0.aegon"));
    let mut opts_had0 = PackOptions::new(PackProfile::Q4);
    opts_had0.trunk_gptq = true;
    opts_had0.trunk_had_log2 = 0;
    opts_had0.calib_dir = Some(calib_with_ple.0.clone());
    let sum_had0 = pack_file(&model_dir.0, &out_had0.0, &opts_had0, &mut |_| true).unwrap();
    assert_eq!(sum_had0.had_log2, 0);
    let af_had0 = AegonFile::open(&out_had0.0).unwrap();
    for t in &af_had0.tensors {
        assert_eq!(t.had_log2(), 0, "had0 tensor {} must have had_log2=0", t.name);
    }

    let tokens = [256u32, 65u32];
    let logits_rtn = gemma4_forward_logits(&out_rtn_a.0, &tokens);
    let logits_no_ple = gemma4_forward_logits(&out_no_ple.0, &tokens);
    let logits_with_ple = gemma4_forward_logits(&out_with_ple.0, &tokens);
    let logits_had0 = gemma4_forward_logits(&out_had0.0, &tokens);

    for (tag, lg) in [
        ("rtn", &logits_rtn),
        ("gptq_had64_no_ple", &logits_no_ple),
        ("gptq_had64_with_ple", &logits_with_ple),
        ("gptq_had0", &logits_had0),
    ] {
        assert_eq!(lg.len(), 260, "{tag} vocab len");
        assert!(lg.iter().all(|v| v.is_finite()), "{tag} logits must be finite");
    }
    for (tag, lg) in [
        ("gptq_had64_no_ple", &logits_no_ple),
        ("gptq_had64_with_ple", &logits_with_ple),
        ("gptq_had0", &logits_had0),
    ] {
        let cos = cosine_sim(&logits_rtn, lg);
        let max_diff = logits_rtn
            .iter()
            .zip(lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos > 0.90 && max_diff < 1.0,
            "{tag}: expected cosine similarity > 0.90 and max_diff < 1.0 vs RTN, got cos={cos:.4} max_diff={max_diff:.4}"
        );
    }
}

#[test]
fn gemma4_trunk_gptq_rejects_invalid_profiles_arch_and_dims() {
    let model_dir = TempDirGuard(tmp_path("neg_model"));
    build_tiny_gemma4_hf_dir(&model_dir.0, 64);
    let calib_ok = TempDirGuard(tmp_path("neg_calib_ok"));
    write_gemma4_trunk_hess(&calib_ok.0, "gemma4", 4, 64, 64, false);
    let out_bad = TempFileGuard(tmp_path("neg_out.aegon"));

    for bad_prof in [PackProfile::Q3M, PackProfile::Q3S, PackProfile::Q2M, PackProfile::Bf16] {
        let mut opts = PackOptions::new(bad_prof);
        opts.trunk_gptq = true;
        opts.trunk_had_log2 = 6;
        opts.calib_dir = Some(calib_ok.0.clone());
        let err = pack_file(&model_dir.0, &out_bad.0, &opts, &mut |_| true).unwrap_err();
        assert!(
            matches!(err, PackError::InvalidArg(_)),
            "profile {} must fail with InvalidArg, got {err:?}",
            bad_prof.as_str()
        );
    }

    let mut had_no_gptq = PackOptions::new(PackProfile::Q4);
    had_no_gptq.trunk_had_log2 = 6;
    assert!(matches!(
        pack_file(&model_dir.0, &out_bad.0, &had_no_gptq, &mut |_| true),
        Err(PackError::InvalidArg(_))
    ));

    let mut gptq_no_calib = PackOptions::new(PackProfile::Q4);
    gptq_no_calib.trunk_gptq = true;
    assert!(matches!(
        pack_file(&model_dir.0, &out_bad.0, &gptq_no_calib, &mut |_| true),
        Err(PackError::InvalidArg(_))
    ));

    let mut calib_no_gptq = PackOptions::new(PackProfile::Q4);
    calib_no_gptq.calib_dir = Some(calib_ok.0.clone());
    assert!(matches!(
        pack_file(&model_dir.0, &out_bad.0, &calib_no_gptq, &mut |_| true),
        Err(PackError::InvalidArg(_))
    ));

    for bad_arch in ["qwen35", "gqa_dense"] {
        let calib_arch = TempDirGuard(tmp_path(&format!("neg_arch_{bad_arch}")));
        write_gemma4_trunk_hess(&calib_arch.0, bad_arch, 4, 64, 64, false);
        let mut opts = PackOptions::new(PackProfile::Q4);
        opts.trunk_gptq = true;
        opts.trunk_had_log2 = 6;
        opts.calib_dir = Some(calib_arch.0.clone());
        let err = pack_file(&model_dir.0, &out_bad.0, &opts, &mut |_| true).unwrap_err();
        let msg = err.to_string();
        assert!(
            matches!(err, PackError::Format(_)) && msg.contains("arch"),
            "wrong arch {bad_arch} must fail with arch error, got: {msg}"
        );
    }

    let mut had128 = PackOptions::new(PackProfile::Q4);
    had128.trunk_gptq = true;
    had128.trunk_had_log2 = 7;
    had128.calib_dir = Some(calib_ok.0.clone());
    let err128 = pack_file(&model_dir.0, &out_bad.0, &had128, &mut |_| true).unwrap_err();
    let msg128 = err128.to_string();
    assert!(
        matches!(err128, PackError::Format(_)) && msg128.contains("128"),
        "had128 on hidden=64 must mention block 128, got: {msg128}"
    );

    let model_ple32 = TempDirGuard(tmp_path("neg_ple32_model"));
    build_tiny_gemma4_hf_dir(&model_ple32.0, 32);
    let calib_ple32_yes = TempDirGuard(tmp_path("neg_ple32_calib_yes"));
    write_gemma4_trunk_hess(&calib_ple32_yes.0, "gemma4", 4, 64, 32, true);
    let mut opts_ple32_yes = PackOptions::new(PackProfile::Q4);
    opts_ple32_yes.trunk_gptq = true;
    opts_ple32_yes.trunk_had_log2 = 6;
    opts_ple32_yes.calib_dir = Some(calib_ple32_yes.0.clone());
    let err_ple32 = pack_file(&model_ple32.0, &out_bad.0, &opts_ple32_yes, &mut |_| true).unwrap_err();
    assert!(
        err_ple32.to_string().contains("per_layer_projection"),
        "expected per_layer_projection divisibility error, got: {err_ple32}"
    );

    let calib_ple32_no = TempDirGuard(tmp_path("neg_ple32_calib_no"));
    write_gemma4_trunk_hess(&calib_ple32_no.0, "gemma4", 4, 64, 32, false);
    let out_ple32_ok = TempFileGuard(tmp_path("ple32_ok.aegon"));
    let mut opts_ple32_no = PackOptions::new(PackProfile::Q4);
    opts_ple32_no.trunk_gptq = true;
    opts_ple32_no.trunk_had_log2 = 6;
    opts_ple32_no.calib_dir = Some(calib_ple32_no.0.clone());
    pack_file(&model_ple32.0, &out_ple32_ok.0, &opts_ple32_no, &mut |_| true).unwrap();

    let calib_bad_size = TempDirGuard(tmp_path("neg_bad_size"));
    write_gemma4_trunk_hess(&calib_bad_size.0, "gemma4", 4, 64, 64, false);
    write_triu_f64_hessian(
        &calib_bad_size.0.join("trunk_hess/layer01.attn_o_in.triu.f64"),
        &make_corr_hess(64, 999),
        64,
    )
    .unwrap();
    let mut opts_bad_size = PackOptions::new(PackProfile::Q4);
    opts_bad_size.trunk_gptq = true;
    opts_bad_size.trunk_had_log2 = 6;
    opts_bad_size.calib_dir = Some(calib_bad_size.0.clone());
    assert!(matches!(
        pack_file(&model_dir.0, &out_bad.0, &opts_bad_size, &mut |_| true),
        Err(PackError::Format(_))
    ));
}
