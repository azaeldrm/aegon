use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::gptq::write_triu_f64_hessian;
use crate::quant::dequantize_row_q4_g32;

static DENSE_TMP_CTR: AtomicUsize = AtomicUsize::new(0);

fn dense_tmp_path(tag: &str) -> PathBuf {
    let id = DENSE_TMP_CTR.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "aegon_pack_dense_gptq_{}_{}_{}",
        std::process::id(),
        id,
        tag
    ))
}

fn write_st(path: &Path, tensors: &[(&str, &str, Vec<u64>, &[u8])]) {
    let mut hdr_entries = Vec::new();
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

fn write_byte_tok(path: &Path) {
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
                {{"id": 256, "content": "<|im_start|>", "special": true}},
                {{"id": 257, "content": "<|im_end|>", "special": true}}
            ],
            "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}
        }}"#,
        vocab_entries.join(",")
    );
    std::fs::write(path, json).unwrap();
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn bf16_vec(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let boost = if i % 32 == 0 { 5.0 } else { 1.0 };
            out.extend_from_slice(&f32_to_bf16(self.next_f32() * scale * boost).to_le_bytes());
        }
        out
    }

    fn bf16_corr_embed(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let rank = 8usize;
        let basis: Vec<f32> = (0..rank * cols).map(|_| self.next_f32()).collect();
        let mut out = Vec::with_capacity(rows * cols * 2);
        let mut coeffs = [0.0f32; 8];
        for _ in 0..rows {
            for k in 0..rank {
                coeffs[k] = self.next_f32() * (2.0 / ((k + 1) as f32));
            }
            for c in 0..cols {
                let mut v = self.next_f32() * 0.15;
                for k in 0..rank {
                    v += coeffs[k] * basis[k * cols + c];
                }
                out.extend_from_slice(&f32_to_bf16(v * scale).to_le_bytes());
            }
        }
        out
    }

    fn bf16_norm(&mut self, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&f32_to_bf16(0.9 + 0.2 * self.next_f32().abs()).to_le_bytes());
        }
        out
    }
}

fn eval_q4_hess_mse(
    af: &AegonFile,
    aegon_name: &str,
    w_ref: &[f32],
    h: &[f64],
) -> f64 {
    let (e, b) = af.tensor(aegon_name).unwrap();
    assert_eq!(e.dtype, DType::Q4G32, "{aegon_name} must be Q4G32");
    let rows = e.shape[0] as usize;
    let cols = e.shape[1] as usize;
    let had = e.had_log2();
    assert_eq!(w_ref.len(), rows * cols);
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

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

fn matvec_ws(ws: &WeightSource, name: &str, x: &[f32]) -> Vec<f32> {
    let had = ws.hadamard_log2(name);
    let mut x_rot = x.to_vec();
    if had > 0 {
        fwht_inplace(&mut x_rot, had);
    }
    let view = ws.matrix(name).unwrap();
    match view {
        TensorView::AegonQ4Soa { bytes, rows, cols } => {
            assert_eq!(cols, x_rot.len(), "{name} cols mismatch");
            let q_stride = cols / 2;
            let s_stride = (cols / 32) * 2;
            let sc_off = q4_g32_scales_offset(rows, cols);
            let mut out = vec![0.0f32; rows];
            let mut row_f = vec![0.0f32; cols];
            for r in 0..rows {
                dequantize_row_q4_g32(
                    &bytes[r * q_stride..(r + 1) * q_stride],
                    &bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &mut row_f,
                );
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += row_f[c] * x_rot[c];
                }
                out[r] = acc;
            }
            out
        }
        TensorView::AegonQ4RowPacked { rows, cols, .. }
        | TensorView::Gguf { rows, cols, .. } => {
            assert_eq!(cols, x_rot.len(), "{name} cols mismatch");
            let mut out = vec![0.0f32; rows];
            let mut row_f = vec![0.0f32; cols];
            for r in 0..rows {
                ws.lookup_row_f32(name, r, &mut row_f).unwrap();
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += row_f[c] * x_rot[c];
                }
                out[r] = acc;
            }
            out
        }
        _ => panic!("unexpected tensor view for {name}"),
    }
}

fn apply_rope(v: &mut [f32], n_heads: usize, head_dim: usize, rot_dim: usize, theta: f32, pos: usize) {
    let half = rot_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / (rot_dim as f32));
            let ang = (pos as f32) * freq;
            let (s, c) = ang.sin_cos();
            let a = v[base + i];
            let b = v[base + i + half];
            v[base + i] = a * c - b * s;
            v[base + i + half] = a * s + b * c;
        }
    }
}

struct HessCollector {
    attn_in: Vec<Vec<f64>>,
    attn_o_in: Vec<Vec<f64>>,
    mlp_in: Vec<Vec<f64>>,
    mlp_down_in: Vec<Vec<f64>>,
    lm_head_in: Vec<f64>,
    tokens: usize,
}

impl HessCollector {
    fn new(cfg: &Qwen35Config) -> Self {
        let nl = cfg.num_hidden_layers;
        let hs = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let attn_o_in = (0..nl)
            .map(|l| {
                let c = if cfg.layer_kind(l) == DenseLayerKind::ShortConv {
                    hs
                } else {
                    q_dim
                };
                vec![0.0f64; c * c]
            })
            .collect();
        Self {
            attn_in: vec![vec![0.0f64; hs * hs]; nl],
            attn_o_in,
            mlp_in: vec![vec![0.0f64; hs * hs]; nl],
            mlp_down_in: vec![vec![0.0f64; inter * inter]; nl],
            lm_head_in: vec![0.0f64; hs * hs],
            tokens: 0,
        }
    }

    fn accum(h: &mut [f64], x: &[f32]) {
        let c = x.len();
        for i in 0..c {
            let xi = x[i] as f64;
            for j in i..c {
                h[i * c + j] += xi * (x[j] as f64);
            }
        }
    }

    fn finalize_mat(h: &mut [f64], cols: usize, n: usize) {
        let inv = 1.0 / (n as f64);
        for i in 0..cols {
            h[i * cols + i] *= inv;
            for j in (i + 1)..cols {
                let v = h[i * cols + j] * inv;
                h[i * cols + j] = v;
                h[j * cols + i] = v;
            }
        }
    }

    fn write_dir(&mut self, cfg: &Qwen35Config, th_dir: &Path) {
        let n = self.tokens;
        let hs = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        for l in 0..cfg.num_hidden_layers {
            Self::finalize_mat(&mut self.attn_in[l], hs, n);
            write_triu_f64_hessian(
                &th_dir.join(format!("layer{l:02}.attn_in.triu.f64")),
                &self.attn_in[l],
                hs,
            )
            .unwrap();
            let oc = if cfg.layer_kind(l) == DenseLayerKind::ShortConv {
                hs
            } else {
                q_dim
            };
            Self::finalize_mat(&mut self.attn_o_in[l], oc, n);
            write_triu_f64_hessian(
                &th_dir.join(format!("layer{l:02}.attn_o_in.triu.f64")),
                &self.attn_o_in[l],
                oc,
            )
            .unwrap();
            Self::finalize_mat(&mut self.mlp_in[l], hs, n);
            write_triu_f64_hessian(
                &th_dir.join(format!("layer{l:02}.mlp_in.triu.f64")),
                &self.mlp_in[l],
                hs,
            )
            .unwrap();
            Self::finalize_mat(&mut self.mlp_down_in[l], inter, n);
            write_triu_f64_hessian(
                &th_dir.join(format!("layer{l:02}.mlp_down_in.triu.f64")),
                &self.mlp_down_in[l],
                inter,
            )
            .unwrap();
        }
        if !cfg.tie_word_embeddings {
            Self::finalize_mat(&mut self.lm_head_in, hs, n);
            write_triu_f64_hessian(&th_dir.join("lm_head_in.triu.f64"), &self.lm_head_in, hs)
                .unwrap();
        }
    }
}

fn ref_forward_gqa_dense(
    ws: &WeightSource,
    tokens: &[usize],
    mut collector: Option<&mut HessCollector>,
) -> Vec<f32> {
    let cfg = ws.load_qwen35_config().unwrap();
    let hs = cfg.hidden_size;
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let group = n_heads / n_kv;
    let mut k_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.num_hidden_layers];
    let mut v_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.num_hidden_layers];
    let conv_k = cfg.conv_mix.as_ref().map(|m| m.conv_kernel).unwrap_or(0);
    let mut conv_hist: Vec<Vec<f32>> = vec![vec![0.0f32; hs * conv_k]; cfg.num_hidden_layers];
    let mut last_h = vec![0.0f32; hs];
    let on = ws.read_f32_vec("output_norm.weight").unwrap();

    for (pos, &tok) in tokens.iter().enumerate() {
        let mut h = vec![0.0f32; hs];
        ws.lookup_row_f32("token_embd.weight", tok, &mut h).unwrap();

        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let an = ws.read_f32_vec(&format!("{p}.attn_norm.weight")).unwrap();
            let x = rms_norm(&h, &an, cfg.rms_norm_eps);
            if let Some(col) = collector.as_deref_mut() {
                HessCollector::accum(&mut col.attn_in[l], &x);
            }

            let op_out = match cfg.layer_kind(l) {
                DenseLayerKind::ShortConv => {
                    let bcx = matvec_ws(ws, &format!("{p}.shortconv.in_proj.weight"), &x);
                    let cw = ws.read_f32_vec(&format!("{p}.shortconv.conv.weight")).unwrap();
                    let hist = &mut conv_hist[l];
                    let mut y = vec![0.0f32; hs];
                    for c in 0..hs {
                        let b = bcx[c];
                        let cc = bcx[hs + c];
                        let xv = bcx[2 * hs + c];
                        let bx = b * xv;
                        let h_base = c * conv_k;
                        for k in 0..(conv_k - 1) {
                            hist[h_base + k] = hist[h_base + k + 1];
                        }
                        hist[h_base + conv_k - 1] = bx;
                        let mut acc = 0.0f32;
                        for k in 0..conv_k {
                            acc += hist[h_base + k] * cw[h_base + k];
                        }
                        y[c] = cc * acc;
                    }
                    if let Some(col) = collector.as_deref_mut() {
                        HessCollector::accum(&mut col.attn_o_in[l], &y);
                    }
                    matvec_ws(ws, &format!("{p}.shortconv.out_proj.weight"), &y)
                }
                kind @ (DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn) => {
                    let mut q = matvec_ws(ws, &format!("{p}.attn_q.weight"), &x);
                    let mut k = matvec_ws(ws, &format!("{p}.attn_k.weight"), &x);
                    let v = matvec_ws(ws, &format!("{p}.attn_v.weight"), &x);
                    if cfg.qk_norm {
                        let qn = ws.read_f32_vec(&format!("{p}.attn_q_norm.weight")).unwrap();
                        let kn = ws.read_f32_vec(&format!("{p}.attn_k_norm.weight")).unwrap();
                        for head in 0..n_heads {
                            let sl = &q[head * hd..(head + 1) * hd];
                            let normed = rms_norm(sl, &qn, cfg.rms_norm_eps);
                            q[head * hd..(head + 1) * hd].copy_from_slice(&normed);
                        }
                        for head in 0..n_kv {
                            let sl = &k[head * hd..(head + 1) * hd];
                            let normed = rms_norm(sl, &kn, cfg.rms_norm_eps);
                            k[head * hd..(head + 1) * hd].copy_from_slice(&normed);
                        }
                    }
                    let (rdim, theta) = if kind == DenseLayerKind::SlidingAttn {
                        (hd, cfg.conv_mix.as_ref().unwrap().sliding_rope_theta)
                    } else {
                        (cfg.rotary_dim, cfg.rope_theta)
                    };
                    apply_rope(&mut q, n_heads, hd, rdim, theta, pos);
                    apply_rope(&mut k, n_kv, hd, rdim, theta, pos);
                    k_cache[l].push(k);
                    v_cache[l].push(v);

                    let t_len = k_cache[l].len();
                    let mut attn_cat = vec![0.0f32; n_heads * hd];
                    let gate_vec = if cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate) {
                        let gw = ws.read_f32_vec(&format!("{p}.attn_head_gate.weight")).unwrap();
                        let mut g = vec![0.0f32; n_heads];
                        for head in 0..n_heads {
                            let mut s = 0.0f32;
                            for c in 0..hs {
                                s += gw[head * hs + c] * x[c];
                            }
                            g[head] = 1.0 / (1.0 + (-s).exp());
                        }
                        Some(g)
                    } else {
                        None
                    };
                    for head in 0..n_heads {
                        let kvh = head / group;
                        let qh = &q[head * hd..(head + 1) * hd];
                        let mut scores = vec![0.0f32; t_len];
                        let mut max_s = f32::NEG_INFINITY;
                        for t in 0..t_len {
                            let kh = &k_cache[l][t][kvh * hd..(kvh + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qh[d] * kh[d];
                            }
                            let sc = dot * cfg.attention_scale;
                            scores[t] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            sum_e += *s;
                        }
                        let gmul = gate_vec.as_ref().map(|g| g[head]).unwrap_or(1.0);
                        for t in 0..t_len {
                            let w_t = (scores[t] / sum_e) * gmul;
                            let vh = &v_cache[l][t][kvh * hd..(kvh + 1) * hd];
                            for d in 0..hd {
                                attn_cat[head * hd + d] += w_t * vh[d];
                            }
                        }
                    }
                    if let Some(col) = collector.as_deref_mut() {
                        HessCollector::accum(&mut col.attn_o_in[l], &attn_cat);
                    }
                    matvec_ws(ws, &format!("{p}.attn_output.weight"), &attn_cat)
                }
                DenseLayerKind::DeltaNet => unreachable!(),
            };

            let op_add = if cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm) {
                let pn = ws.read_f32_vec(&format!("{p}.post_op_norm.weight")).unwrap();
                rms_norm(&op_out, &pn, cfg.rms_norm_eps)
            } else {
                op_out
            };
            for i in 0..hs {
                h[i] += op_add[i];
            }

            let fn_w = ws.read_f32_vec(&format!("{p}.post_attention_norm.weight")).unwrap();
            let xf = rms_norm(&h, &fn_w, cfg.rms_norm_eps);
            if let Some(col) = collector.as_deref_mut() {
                HessCollector::accum(&mut col.mlp_in[l], &xf);
            }
            let gate = matvec_ws(ws, &format!("{p}.ffn_gate.weight"), &xf);
            let up = matvec_ws(ws, &format!("{p}.ffn_up.weight"), &xf);
            let mid: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            if let Some(col) = collector.as_deref_mut() {
                HessCollector::accum(&mut col.mlp_down_in[l], &mid);
            }
            let down = matvec_ws(ws, &format!("{p}.ffn_down.weight"), &mid);
            let ffn_add = if cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm) {
                let pn = ws.read_f32_vec(&format!("{p}.post_ffn_norm.weight")).unwrap();
                rms_norm(&down, &pn, cfg.rms_norm_eps)
            } else {
                down
            };
            for i in 0..hs {
                h[i] += ffn_add[i];
            }
        }
        if let Some(col) = collector.as_deref_mut() {
            let x_out_t = rms_norm(&h, &on, cfg.rms_norm_eps);
            if !cfg.tie_word_embeddings {
                HessCollector::accum(&mut col.lm_head_in, &x_out_t);
            }
            col.tokens += 1;
        }
        last_h = h;
    }

    let x_out = rms_norm(&last_h, &on, cfg.rms_norm_eps);
    let lm_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    matvec_ws(ws, lm_name, &x_out)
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

fn build_tiny_granite_dir(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let cfg_json = r#"{
        "model_type": "granite",
        "vocab_size": 260,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "rope_theta": 100000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": false,
        "attention_multiplier": 0.25,
        "embedding_multiplier": 1.0,
        "residual_multiplier": 1.0,
        "logits_scaling": 1.0,
        "bos_token_id": 0,
        "eos_token_id": [1, 257]
    }"#;
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    write_byte_tok(&dir.join("tokenizer.json"));

    let hs = 64usize;
    let inter = 128usize;
    let vocab = 260usize;
    let q_dim = 64usize;
    let kv_dim = 32usize;
    let mut rng = Rng::new(0x1122_3344_5566_7788);

    let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    owned.push((
        "model.embed_tokens.weight".into(),
        "BF16".into(),
        vec![vocab as u64, hs as u64],
        rng.bf16_vec(vocab * hs, 0.2),
    ));
    owned.push((
        "lm_head.weight".into(),
        "BF16".into(),
        vec![vocab as u64, hs as u64],
        rng.bf16_vec(vocab * hs, 0.2),
    ));
    owned.push((
        "model.norm.weight".into(),
        "BF16".into(),
        vec![hs as u64],
        rng.bf16_norm(hs),
    ));
    for l in 0..2usize {
        let p = format!("model.layers.{l}");
        owned.push((format!("{p}.input_layernorm.weight"), "BF16".into(), vec![hs as u64], rng.bf16_norm(hs)));
        owned.push((format!("{p}.post_attention_layernorm.weight"), "BF16".into(), vec![hs as u64], rng.bf16_norm(hs)));
        owned.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![q_dim as u64, hs as u64], rng.bf16_vec(q_dim * hs, 0.15)));
        owned.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], rng.bf16_vec(kv_dim * hs, 0.15)));
        owned.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], rng.bf16_vec(kv_dim * hs, 0.15)));
        owned.push((format!("{p}.self_attn.o_proj.weight"), "BF16".into(), vec![hs as u64, q_dim as u64], rng.bf16_vec(hs * q_dim, 0.15)));
        owned.push((format!("{p}.mlp.gate_proj.weight"), "BF16".into(), vec![inter as u64, hs as u64], rng.bf16_vec(inter * hs, 0.15)));
        owned.push((format!("{p}.mlp.up_proj.weight"), "BF16".into(), vec![inter as u64, hs as u64], rng.bf16_vec(inter * hs, 0.15)));
        owned.push((format!("{p}.mlp.down_proj.weight"), "BF16".into(), vec![hs as u64, inter as u64], rng.bf16_vec(hs * inter, 0.15)));
    }
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
        .collect();
    write_st(&dir.join("model.safetensors"), &refs);
}

#[test]
fn pack_hf_gqa_dense_granite_trunk_gptq_had64_and_profile_guards() {
    let model_dir = dense_tmp_path("granite_model");
    build_tiny_granite_dir(&model_dir);

    let calib_dir = dense_tmp_path("granite_calib");
    let _ = std::fs::remove_dir_all(&calib_dir);
    let th_dir = calib_dir.join("trunk_hess");
    std::fs::create_dir_all(&th_dir).unwrap();

    let out_bf16 = dense_tmp_path("granite_bf16.aegon");
    let out_rtn = dense_tmp_path("granite_rtn.aegon");
    let out_gptq = dense_tmp_path("granite_gptq_had64.aegon");
    let out_bad = dense_tmp_path("granite_bad.aegon");

    pack_file(&model_dir, &out_bf16, &PackOptions::new(PackProfile::Bf16), &mut |_| true).unwrap();
    pack_file(&model_dir, &out_rtn, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();

    let ws_bf16 = WeightSource::open(&out_bf16).unwrap();
    let cfg = ws_bf16.load_qwen35_config().unwrap();
    let mut col = HessCollector::new(&cfg);
    for seq in [
        [1usize, 5, 12, 20, 33, 41, 55, 63],
        [2, 9, 17, 28, 44, 60, 71, 88],
        [3, 11, 19, 31, 47, 65, 79, 95],
        [4, 13, 22, 37, 52, 68, 83, 99],
    ] {
        ref_forward_gqa_dense(&ws_bf16, &seq, Some(&mut col));
    }
    let old_meta = format!(
        "version=1\nformat=triu_f64_le\nmodel=synth_granite\ntokens={}\ndocs=4\nlayers=2\nfirst_moe_layer=2\nhidden=64\nattn_o_cols=64\ndense_inter=128\nshared_inter=0\n",
        col.tokens
    );
    std::fs::write(th_dir.join("meta.txt"), &old_meta).unwrap();
    col.write_dir(&cfg, &th_dir);
    let h_l0_attn = col.attn_in[0].clone();
    let h_l0_down = col.mlp_down_in[0].clone();
    let h_lm = col.lm_head_in.clone();

    let mut opts_gptq = PackOptions::new(PackProfile::Q4);
    opts_gptq.calib_dir = Some(calib_dir.clone());
    opts_gptq.trunk_gptq = true;
    opts_gptq.trunk_had_log2 = 6;

    let est = estimate_pack_plan(&model_dir, &opts_gptq).unwrap();
    assert!(est.estimated_payload_bytes > 0);
    pack_file(&model_dir, &out_gptq, &opts_gptq, &mut |_| true).unwrap();

    let af_rtn = AegonFile::open(&out_rtn).unwrap();
    let af_gptq = AegonFile::open(&out_gptq).unwrap();

    let (e_lm, _) = af_gptq.tensor("output.weight").unwrap();
    assert_eq!(e_lm.dtype, DType::Q4G32);
    assert_eq!(e_lm.had_log2(), 0);
    for l in 0..2usize {
        let p = format!("blk.{l}");
        for suf in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            let name = format!("{p}.{suf}");
            let (e, _) = af_gptq.tensor(&name).unwrap();
            assert_eq!(e.dtype, DType::Q4G32, "{name}");
            assert_eq!(e.had_log2(), 6, "{name}");
        }
    }

    let shards = StShardSet::open(&model_dir).unwrap();
    let mut w_k = vec![0.0f32; 32 * 64];
    shards
        .read_matrix_f32_rot("model.layers.0.self_attn.k_proj.weight", 32, 64, 0, &mut w_k)
        .unwrap();
    let mse_k_rtn = eval_q4_hess_mse(&af_rtn, "blk.0.attn_k.weight", &w_k, &h_l0_attn);
    let mse_k_gptq = eval_q4_hess_mse(&af_gptq, "blk.0.attn_k.weight", &w_k, &h_l0_attn);
    assert!(
        mse_k_gptq < mse_k_rtn * 0.80,
        "granite k_proj GPTQ MSE {mse_k_gptq:.3e} vs RTN {mse_k_rtn:.3e}"
    );

    let mut w_down = vec![0.0f32; 64 * 128];
    shards
        .read_matrix_f32_rot("model.layers.0.mlp.down_proj.weight", 64, 128, 0, &mut w_down)
        .unwrap();
    let mse_d_rtn = eval_q4_hess_mse(&af_rtn, "blk.0.ffn_down.weight", &w_down, &h_l0_down);
    let mse_d_gptq = eval_q4_hess_mse(&af_gptq, "blk.0.ffn_down.weight", &w_down, &h_l0_down);
    assert!(
        mse_d_gptq < mse_d_rtn * 0.80,
        "granite down_proj GPTQ MSE {mse_d_gptq:.3e} vs RTN {mse_d_rtn:.3e}"
    );

    let mut w_lm = vec![0.0f32; 260 * 64];
    shards.read_matrix_f32_rot("lm_head.weight", 260, 64, 0, &mut w_lm).unwrap();
    let mse_lm_rtn = eval_q4_hess_mse(&af_rtn, "output.weight", &w_lm, &h_lm);
    let mse_lm_gptq = eval_q4_hess_mse(&af_gptq, "output.weight", &w_lm, &h_lm);
    assert!(
        mse_lm_gptq < mse_lm_rtn * 0.80,
        "granite lm_head GPTQ MSE {mse_lm_gptq:.3e} vs RTN {mse_lm_rtn:.3e}"
    );

    let ws_rtn = WeightSource::open(&out_rtn).unwrap();
    let ws_gptq = WeightSource::open(&out_gptq).unwrap();
    let logits_bf16 = ref_forward_gqa_dense(&ws_bf16, &[1, 5, 12], None);
    let logits_rtn = ref_forward_gqa_dense(&ws_rtn, &[1, 5, 12], None);
    let logits_gptq = ref_forward_gqa_dense(&ws_gptq, &[1, 5, 12], None);
    assert!(logits_gptq.iter().all(|v| v.is_finite()));
    let cos_rtn_bf16 = cosine_sim(&logits_rtn, &logits_bf16);
    let cos_rtn = cosine_sim(&logits_gptq, &logits_rtn);
    let cos_bf16 = cosine_sim(&logits_gptq, &logits_bf16);
    assert!(
        cos_bf16 > cos_rtn_bf16 && cos_bf16 > 0.99,
        "granite GPTQ vs BF16 cosine {cos_bf16:.5} (RTN {cos_rtn_bf16:.5})"
    );
    assert!(cos_rtn > 0.95, "granite GPTQ vs RTN cosine {cos_rtn:.5}");

    for bad_prof in [PackProfile::Q3M, PackProfile::Q3S, PackProfile::Q2M, PackProfile::Bf16] {
        let mut bad_opts = PackOptions::new(bad_prof);
        bad_opts.calib_dir = Some(calib_dir.clone());
        bad_opts.trunk_gptq = true;
        bad_opts.trunk_had_log2 = 6;
        let est_err = estimate_pack_plan(&model_dir, &bad_opts).unwrap_err();
        let pack_err = pack_file(&model_dir, &out_bad, &bad_opts, &mut |_| true).unwrap_err();
        assert!(
            est_err.to_string().contains("--trunk-gptq"),
            "unexpected estimate error for {bad_prof:?}: {est_err}"
        );
        assert!(
            pack_err.to_string().contains("--trunk-gptq"),
            "unexpected pack error for {bad_prof:?}: {pack_err}"
        );
    }

    std::fs::write(th_dir.join("meta.txt"), format!("{old_meta}arch=gqa_dense\n")).unwrap();
    pack_file(&model_dir, &out_gptq, &opts_gptq, &mut |_| true).unwrap();

    std::fs::write(th_dir.join("meta.txt"), format!("{old_meta}arch=qwen35\n")).unwrap();
    let arch_err = pack_file(&model_dir, &out_bad, &opts_gptq, &mut |_| true).unwrap_err();
    let arch_msg = arch_err.to_string();
    assert!(
        arch_msg.contains("qwen35") && arch_msg.contains("gqa_dense"),
        "expected arch mismatch error, got: {arch_msg}"
    );

    for p in [&out_bf16, &out_rtn, &out_gptq, &out_bad] {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_dir_all(&calib_dir);
    let _ = std::fs::remove_dir_all(&model_dir);
}

fn build_tiny_lfm3_dir(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let cfg_json = r#"{
        "model_type": "lfm3",
        "vocab_size": 260,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "norm_eps": 1e-5,
        "conv_L_cache": 7,
        "conv_bias": false,
        "layer_types": ["conv", "full_attention", "sliding_attention", "conv"],
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
        },
        "sliding_window": 256,
        "tie_word_embeddings": true,
        "use_sandwich_norm": true,
        "bos_token_id": 0,
        "eos_token_id": 1
    }"#;
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    write_byte_tok(&dir.join("tokenizer.json"));

    let hs = 64usize;
    let inter = 128usize;
    let vocab = 260usize;
    let n_heads = 4usize;
    let hd = 16usize;
    let q_dim = n_heads * hd;
    let kv_dim = 2 * hd;
    let conv_k = 7usize;
    let mut rng = Rng::new(0xABCD_1234_5678_90EF);

    let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    owned.push(("model.embed_tokens.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], rng.bf16_corr_embed(vocab, hs, 0.2)));
    owned.push(("model.embedding_norm.weight".into(), "BF16".into(), vec![hs as u64], rng.bf16_norm(hs)));

    let kinds = ["conv", "full_attention", "sliding_attention", "conv"];
    for (l, &k) in kinds.iter().enumerate() {
        let p = format!("model.layers.{l}");
        owned.push((format!("{p}.operator_norm.weight"), "BF16".into(), vec![hs as u64], rng.bf16_norm(hs)));
        owned.push((format!("{p}.ffn_norm.weight"), "BF16".into(), vec![hs as u64], rng.bf16_norm(hs)));
        owned.push((format!("{p}.post_operator_norm.weight"), "BF16".into(), vec![hs as u64], rng.bf16_norm(hs)));
        owned.push((format!("{p}.post_ffn_norm.weight"), "BF16".into(), vec![hs as u64], rng.bf16_norm(hs)));
        if k == "conv" {
            owned.push((format!("{p}.conv.in_proj.weight"), "BF16".into(), vec![(3 * hs) as u64, hs as u64], rng.bf16_vec(3 * hs * hs, 0.15)));
            owned.push((format!("{p}.conv.out_proj.weight"), "BF16".into(), vec![hs as u64, hs as u64], rng.bf16_vec(hs * hs, 0.15)));
            owned.push((format!("{p}.conv.conv.weight"), "BF16".into(), vec![hs as u64, 1, conv_k as u64], rng.bf16_vec(hs * conv_k, 0.2)));
        } else {
            owned.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![q_dim as u64, hs as u64], rng.bf16_vec(q_dim * hs, 0.15)));
            owned.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], rng.bf16_vec(kv_dim * hs, 0.15)));
            owned.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], rng.bf16_vec(kv_dim * hs, 0.15)));
            owned.push((format!("{p}.self_attn.o_proj.weight"), "BF16".into(), vec![hs as u64, q_dim as u64], rng.bf16_vec(hs * q_dim, 0.15)));
            owned.push((format!("{p}.self_attn.q_norm.weight"), "BF16".into(), vec![hd as u64], rng.bf16_norm(hd)));
            owned.push((format!("{p}.self_attn.k_norm.weight"), "BF16".into(), vec![hd as u64], rng.bf16_norm(hd)));
            owned.push((format!("{p}.self_attn.gate_proj.weight"), "BF16".into(), vec![n_heads as u64, hs as u64], rng.bf16_vec(n_heads * hs, 0.15)));
        }
        owned.push((format!("{p}.feed_forward.w1.weight"), "BF16".into(), vec![inter as u64, hs as u64], rng.bf16_vec(inter * hs, 0.15)));
        owned.push((format!("{p}.feed_forward.w3.weight"), "BF16".into(), vec![inter as u64, hs as u64], rng.bf16_vec(inter * hs, 0.15)));
        owned.push((format!("{p}.feed_forward.w2.weight"), "BF16".into(), vec![hs as u64, inter as u64], rng.bf16_vec(hs * inter, 0.15)));
    }
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
        .collect();
    write_st(&dir.join("model.safetensors"), &refs);
}

#[test]
fn pack_hf_lfm3_trunk_gptq_had64_shortconv_and_reordered_heads() {
    let model_dir = dense_tmp_path("lfm3_model");
    build_tiny_lfm3_dir(&model_dir);

    let calib_dir = dense_tmp_path("lfm3_calib");
    let _ = std::fs::remove_dir_all(&calib_dir);
    let th_dir = calib_dir.join("trunk_hess");
    std::fs::create_dir_all(&th_dir).unwrap();
    let out_bf16 = dense_tmp_path("lfm3_bf16.aegon");
    let out_rtn = dense_tmp_path("lfm3_rtn.aegon");
    let out_gptq = dense_tmp_path("lfm3_gptq_had64.aegon");
    let out_bad = dense_tmp_path("lfm3_bad.aegon");

    pack_file(&model_dir, &out_bf16, &PackOptions::new(PackProfile::Bf16), &mut |_| true).unwrap();
    pack_file(&model_dir, &out_rtn, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();

    let ws_bf16 = WeightSource::open(&out_bf16).unwrap();
    let cfg = ws_bf16.load_qwen35_config().unwrap();
    let mut col = HessCollector::new(&cfg);
    for s in 0..20usize {
        let seq: Vec<usize> = (0..8).map(|t| (s * 11 + t * 7 + 2) % 256).collect();
        ref_forward_gqa_dense(&ws_bf16, &seq, Some(&mut col));
    }
    std::fs::write(
        th_dir.join("meta.txt"),
        format!(
            "version=1\nformat=triu_f64_le\narch=gqa_dense\nmodel=synth_lfm3\ntokens={}\ndocs=4\nlayers=4\nfirst_moe_layer=4\nhidden=64\nattn_o_cols=64\ndense_inter=128\nshared_inter=0\n",
            col.tokens
        ),
    )
    .unwrap();
    col.write_dir(&cfg, &th_dir);
    let h_attn_in = col.attn_in;
    let h_attn_o_in = col.attn_o_in;

    let mut opts_gptq = PackOptions::new(PackProfile::Q4);
    opts_gptq.calib_dir = Some(calib_dir.clone());
    opts_gptq.trunk_gptq = true;
    opts_gptq.trunk_had_log2 = 6;
    let est = estimate_pack_plan(&model_dir, &opts_gptq).unwrap();
    assert!(est.estimated_payload_bytes > 0);
    pack_file(&model_dir, &out_gptq, &opts_gptq, &mut |_| true).unwrap();

    let af_rtn = AegonFile::open(&out_rtn).unwrap();
    let af_gptq = AegonFile::open(&out_gptq).unwrap();

    for l in [0usize, 3] {
        for suf in ["shortconv.in_proj.weight", "shortconv.out_proj.weight"] {
            let name = format!("blk.{l}.{suf}");
            let (e, _) = af_gptq.tensor(&name).unwrap();
            assert_eq!(e.dtype, DType::Q4G32, "{name}");
            assert_eq!(e.had_log2(), 6, "{name}");
        }
        assert_eq!(
            af_gptq.tensor(&format!("blk.{l}.shortconv.conv.weight")).unwrap().0.dtype,
            DType::F32
        );
    }
    for l in [1usize, 2] {
        for suf in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
            let name = format!("blk.{l}.{suf}");
            let (e, _) = af_gptq.tensor(&name).unwrap();
            assert_eq!(e.dtype, DType::Q4G32, "{name}");
            assert_eq!(e.had_log2(), 6, "{name}");
        }
    }
    for l in 0..4usize {
        for suf in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
            let name = format!("blk.{l}.{suf}");
            let (e, _) = af_gptq.tensor(&name).unwrap();
            assert_eq!(e.dtype, DType::Q4G32, "{name}");
            assert_eq!(e.had_log2(), 6, "{name}");
        }
    }

    let shards = StShardSet::open(&model_dir).unwrap();
    let mut w_sc_in = vec![0.0f32; 3 * 64 * 64];
    shards
        .read_matrix_f32_rot("model.layers.0.conv.in_proj.weight", 192, 64, 0, &mut w_sc_in)
        .unwrap();
    let mse_sc_in_rtn = eval_q4_hess_mse(&af_rtn, "blk.0.shortconv.in_proj.weight", &w_sc_in, &h_attn_in[0]);
    let mse_sc_in_gptq = eval_q4_hess_mse(&af_gptq, "blk.0.shortconv.in_proj.weight", &w_sc_in, &h_attn_in[0]);
    assert!(
        mse_sc_in_gptq < mse_sc_in_rtn * 0.80,
        "lfm3 shortconv.in_proj MSE {mse_sc_in_gptq:.3e} vs RTN {mse_sc_in_rtn:.3e}"
    );

    let mut w_sc_out = vec![0.0f32; 64 * 64];
    shards
        .read_matrix_f32_rot("model.layers.0.conv.out_proj.weight", 64, 64, 0, &mut w_sc_out)
        .unwrap();
    let mse_sc_out_rtn = eval_q4_hess_mse(&af_rtn, "blk.0.shortconv.out_proj.weight", &w_sc_out, &h_attn_o_in[0]);
    let mse_sc_out_gptq = eval_q4_hess_mse(&af_gptq, "blk.0.shortconv.out_proj.weight", &w_sc_out, &h_attn_o_in[0]);
    assert!(
        mse_sc_out_gptq < mse_sc_out_rtn * 0.80,
        "lfm3 shortconv.out_proj MSE {mse_sc_out_gptq:.3e} vs RTN {mse_sc_out_rtn:.3e}"
    );

    let perm = lfm3_rope_reorder_perm(16, 8);
    let mut w_q_raw = vec![0.0f32; 64 * 64];
    shards
        .read_matrix_f32_rot("model.layers.1.self_attn.q_proj.weight", 64, 64, 0, &mut w_q_raw)
        .unwrap();
    let mut w_q_reordered = vec![0.0f32; 64 * 64];
    for h in 0..4usize {
        for (dst_d, &src_d) in perm.iter().enumerate() {
            let sr = h * 16 + src_d;
            let dr = h * 16 + dst_d;
            w_q_reordered[dr * 64..(dr + 1) * 64].copy_from_slice(&w_q_raw[sr * 64..(sr + 1) * 64]);
        }
    }
    let mse_q_rtn = eval_q4_hess_mse(&af_rtn, "blk.1.attn_q.weight", &w_q_reordered, &h_attn_in[1]);
    let mse_q_gptq = eval_q4_hess_mse(&af_gptq, "blk.1.attn_q.weight", &w_q_reordered, &h_attn_in[1]);
    let mse_q_wrong_order = eval_q4_hess_mse(&af_gptq, "blk.1.attn_q.weight", &w_q_raw, &h_attn_in[1]);
    assert!(
        mse_q_gptq < mse_q_rtn * 0.80,
        "lfm3 reordered attn_q MSE {mse_q_gptq:.3e} vs RTN {mse_q_rtn:.3e}"
    );
    assert!(
        mse_q_gptq * 10.0 < mse_q_wrong_order,
        "lfm3 attn_q must match reordered rows ({mse_q_gptq:.3e} vs unpermuted {mse_q_wrong_order:.3e})"
    );

    let ws_rtn = WeightSource::open(&out_rtn).unwrap();
    let ws_gptq = WeightSource::open(&out_gptq).unwrap();
    let logits_bf16 = ref_forward_gqa_dense(&ws_bf16, &[2, 9, 16], None);
    let logits_rtn = ref_forward_gqa_dense(&ws_rtn, &[2, 9, 16], None);
    let logits_gptq = ref_forward_gqa_dense(&ws_gptq, &[2, 9, 16], None);
    assert!(logits_gptq.iter().all(|v| v.is_finite()));
    let cos_rtn_bf16 = cosine_sim(&logits_rtn, &logits_bf16);
    let cos_rtn = cosine_sim(&logits_gptq, &logits_rtn);
    let cos_bf16 = cosine_sim(&logits_gptq, &logits_bf16);
    assert!(
        cos_bf16 > 0.96,
        "lfm3 GPTQ vs BF16 cosine {cos_bf16:.5} (RTN {cos_rtn_bf16:.5})"
    );
    assert!(cos_rtn > 0.95, "lfm3 GPTQ vs RTN cosine {cos_rtn:.5}");

    let mut bad_q3 = PackOptions::new(PackProfile::Q3M);
    bad_q3.calib_dir = Some(calib_dir.clone());
    bad_q3.trunk_gptq = true;
    assert!(estimate_pack_plan(&model_dir, &bad_q3).is_err());
    assert!(pack_file(&model_dir, &out_bad, &bad_q3, &mut |_| true).is_err());

    for p in [&out_bf16, &out_rtn, &out_gptq, &out_bad] {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_dir_all(&calib_dir);
    let _ = std::fs::remove_dir_all(&model_dir);
}

#[test]
fn dory2_trunk_gptq_error_points_to_dedicated_calibrator() {
    let mut opts = PackOptions::new(PackProfile::Q4);
    opts.trunk_gptq = true;
    let err = validate_dory2_pack_opts(&opts, None).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("calibrate-q4.py") && msg.contains("calibrate_dory2.py"),
        "expected Dory2 error to name calibrate-q4.py / calibrate_dory2.py, got: {msg}"
    );
}
