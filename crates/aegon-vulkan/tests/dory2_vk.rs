use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::json::{JsonValue, parse_json};
use aegon_core::quant::{
    q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32_mse,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::dory2::{Dory2CpuModel, Dory2CpuSession};
use aegon_vulkan::dory2_vk::{Dory2VulkanModel, Dory2VulkanSession};
use aegon_vulkan::vk::VkContext;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
enum TinyWeightFmt {
    Bf16,
    Q4G32,
}

fn fnv1a64(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn gen_vec(name: &str, count: usize, scale: f32, bias: f32) -> Vec<f32> {
    let mut state = fnv1a64(name);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let z = splitmix64_next(&mut state);
        let u = ((z >> 40) as f32) * (1.0 / 8_388_608.0) - 1.0;
        out.push(u * scale + bias);
    }
    out
}

fn lin_scale(cols: usize, mult: f32) -> f32 {
    mult / (cols as f32).sqrt()
}

fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn linear_f64(w: &[f32], b: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = b[r] as f64;
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc += (row[c] as f64) * x[c];
        }
        out[r] = acc;
    }
    out
}

fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn f32_slice_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn add_matrix(
    writer: &mut AegonWriter,
    name: &str,
    data: &[f32],
    rows: usize,
    cols: usize,
    fmt: TinyWeightFmt,
    row_packed_q4: bool,
) {
    assert_eq!(data.len(), rows * cols);
    match fmt {
        TinyWeightFmt::Bf16 => {
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for &v in data {
                bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            writer
                .add_tensor(name, DType::BF16, &[rows as u64, cols as u64], &bytes)
                .unwrap();
        }
        TinyWeightFmt::Q4G32 => {
            let bytes = if row_packed_q4 {
                let stride = q4_row_stride_bytes(cols);
                let mut buf = vec![0u8; rows * stride];
                for r in 0..rows {
                    quantize_row_packed_q4_g32_mse(
                        &data[r * cols..(r + 1) * cols],
                        &mut buf[r * stride..(r + 1) * stride],
                    );
                }
                buf
            } else {
                quantize_matrix_q4_g32(data, rows, cols)
            };
            writer
                .add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
                .unwrap();
        }
    }
}

fn minimal_tokenizer_bytes(vocab_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"AEGTOK1\0");
    out.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&11u32.to_le_bytes());
    for i in 0..256u32 {
        out.extend_from_slice(&i.to_le_bytes());
    }
    for i in 0..vocab_size {
        let s = format!("t{i}");
        let b = s.as_bytes();
        out.extend_from_slice(&(b.len() as u16).to_le_bytes());
        out.extend_from_slice(b);
    }
    out.push(0u8);
    out
}

fn tiny_config() -> Dory2Config {
    Dory2Config {
        vocab_size: 320,
        hidden_size: 256,
        intermediate_size: 512,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        gdp_value_heads: 8,
        gdp_value_dim: 32,
        gdp_key_heads: 2,
        gdp_key_dim: 64,
        gdp_writes: 3,
        conv_kernel: 4,
        n_input_layers: 3,
        n_recurrent_layers: 5,
        n_output_layers: 3,
        adapter_rank: 32,
        rms_norm_eps: 1e-5,
        max_position_embeddings: 1024,
        layer_kinds: vec![
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Mlp,
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Mlp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Mlp,
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Mlp,
        ],
        max_loops: 4,
        default_loops: 2,
        eos_token_ids: vec![2, 11],
    }
}

struct TempPack {
    path: PathBuf,
}

impl Drop for TempPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn build_tiny_pack(fmt: TinyWeightFmt) -> TempPack {
    let cfg = tiny_config();
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.num_attention_heads;
    let nk = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let hv = cfg.gdp_value_heads;
    let m = cfg.gdp_writes;
    let kern = cfg.conv_kernel;
    let vd = cfg.gdp_value_total();
    let kd = cfg.gdp_key_total();
    let conv_ch = cfg.conv_channels();
    let rank = cfg.adapter_rank;
    let cd = 64usize;
    let cond_rows = cfg.cond_rows();

    let mlp0_w = gen_vec("model.loop_conditioner.mlp.0.weight", cd * 2 * cd, lin_scale(2 * cd, 0.5), 0.0);
    let mlp0_b = gen_vec("model.loop_conditioner.mlp.0.bias", cd, 0.05, 0.0);
    let mlp2_w = gen_vec("model.loop_conditioner.mlp.2.weight", cd * cd, lin_scale(cd, 0.5), 0.0);
    let mlp2_b = gen_vec("model.loop_conditioner.mlp.2.bias", cd, 0.05, 0.0);

    let eval_cond = |progress: f64, budget: f64| -> Vec<f64> {
        let half = cd / 2;
        let mut x = Vec::with_capacity(2 * cd);
        for val in [progress, budget] {
            let mut cos_v = Vec::with_capacity(half);
            let mut sin_v = Vec::with_capacity(half);
            for i in 0..half {
                let fr = (-(100.0f64.ln()) * (i as f64) / (half as f64)).exp();
                let a = val * fr * 100.0;
                cos_v.push(a.cos());
                sin_v.push(a.sin());
            }
            x.extend_from_slice(&cos_v);
            x.extend_from_slice(&sin_v);
        }
        let mut h = linear_f64(&mlp0_w, &mlp0_b, cd, 2 * cd, &x);
        for v in &mut h {
            *v = silu_f64(*v);
        }
        linear_f64(&mlp2_w, &mlp2_b, cd, cd, &h)
    };

    let mut rec_cvs = Vec::with_capacity(cond_rows);
    for loops in 1..=cfg.max_loops {
        let budget = (loops as f64) / (cfg.max_loops as f64);
        for k in 0..loops {
            let progress = ((k + 1) as f64) / (loops as f64);
            rec_cvs.push((k, eval_cond(progress, budget)));
        }
    }
    let mut out_cvs = Vec::with_capacity(cfg.max_loops);
    for loops in 1..=cfg.max_loops {
        let budget = (loops as f64) / (cfg.max_loops as f64);
        out_cvs.push(eval_cond(1.0, budget));
    }

    let make_table_rec = |prefix: &str, out_dim: usize, zero_k0: bool| -> Vec<f32> {
        let w = gen_vec(&format!("{prefix}.weight"), out_dim * cd, lin_scale(cd, 0.25), 0.0);
        let b = gen_vec(&format!("{prefix}.bias"), out_dim, 0.05, 0.0);
        let mut tbl = vec![0.0f32; cond_rows * out_dim];
        for (row_idx, (k, cv)) in rec_cvs.iter().enumerate() {
            if zero_k0 && *k == 0 {
                continue;
            }
            let vals = linear_f64(&w, &b, out_dim, cd, cv);
            for j in 0..out_dim {
                tbl[row_idx * out_dim + j] = vals[j] as f32;
            }
        }
        tbl
    };

    let make_table_out = |prefix: &str, out_dim: usize| -> Vec<f32> {
        let w = gen_vec(&format!("{prefix}.weight"), out_dim * cd, lin_scale(cd, 0.25), 0.0);
        let b = gen_vec(&format!("{prefix}.bias"), out_dim, 0.05, 0.0);
        let mut tbl = vec![0.0f32; cfg.max_loops * out_dim];
        for (row_idx, cv) in out_cvs.iter().enumerate() {
            let vals = linear_f64(&w, &b, out_dim, cd, cv);
            for j in 0..out_dim {
                tbl[row_idx * out_dim + j] = vals[j] as f32;
            }
        }
        tbl
    };

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_dory2_vk_tiny_{}_{seq}.aegon",
        std::process::id()
    ));
    let mut writer = AegonWriter::create(
        &path,
        ArchId::Dory2,
        &cfg.to_json_bytes(),
        &minimal_tokenizer_bytes(cfg.vocab_size),
    )
    .unwrap();

    let emb = gen_vec("model.embed_tokens.weight", cfg.vocab_size * hs, 0.5, 0.0);
    add_matrix(&mut writer, "token_embd.weight", &emb, cfg.vocab_size, hs, fmt, true);
    let lm = gen_vec("lm_head.weight", cfg.vocab_size * hs, lin_scale(hs, 0.6), 0.0);
    add_matrix(&mut writer, "output.weight", &lm, cfg.vocab_size, hs, fmt, false);
    let norm_f = gen_vec("model.norm_f.weight", hs, 0.1, 1.0);
    writer.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&norm_f)).unwrap();

    let entry_norm = gen_vec("model.loop_seam.entry_norm.weight", hs, 0.1, 1.0);
    writer.add_tensor("loop.entry_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&entry_norm)).unwrap();
    let base_alpha_raw = gen_vec("model.state_update.base_alpha_raw", hs, 0.4, -0.3);
    let base_alpha: Vec<f32> = base_alpha_raw.into_iter().map(softplus_f32).collect();
    writer.add_tensor("loop.base_alpha", DType::F32, &[hs as u64], &f32_slice_bytes(&base_alpha)).unwrap();

    for (dst, src, zero_k0) in [
        ("loop.entry_gamma", "model.loop_seam.entry_gamma", true),
        ("loop.entry_beta", "model.loop_seam.entry_beta", true),
        ("loop.input_mix", "model.loop_seam.input_mix", true),
        ("loop.exit_gate", "model.loop_seam.exit_gate", false),
    ] {
        let tbl = make_table_rec(src, hs, zero_k0);
        writer
            .add_tensor(dst, DType::F32, &[cond_rows as u64, hs as u64], &f32_slice_bytes(&tbl))
            .unwrap();
    }

    let sp_w = gen_vec("model.state_update.proj.weight", hs * hs, lin_scale(hs, 0.6), 0.0);
    add_matrix(&mut writer, "loop.state_proj.weight", &sp_w, hs, hs, fmt, false);
    let sp_b = gen_vec("model.state_update.proj.bias", hs, 0.05, 0.0);
    writer.add_tensor("loop.state_proj.bias", DType::F32, &[hs as u64], &f32_slice_bytes(&sp_b)).unwrap();

    for l in 0..cfg.num_layers() {
        let hp = format!("model.layers.{l}");
        let ap = format!("blk.{l}");
        let norm = gen_vec(&format!("{hp}.norm.weight"), hs, 0.1, 1.0);
        writer
            .add_tensor(&format!("{ap}.norm.weight"), DType::F32, &[hs as u64], &f32_slice_bytes(&norm))
            .unwrap();

        match cfg.region(l) {
            Dory2Region::Input => {}
            Dory2Region::Recurrent => {
                let down = gen_vec(&format!("{hp}.loop_conditioning.down_proj.weight"), rank * hs, lin_scale(hs, 0.4), 0.0);
                let up = gen_vec(&format!("{hp}.loop_conditioning.up_proj.weight"), hs * rank, lin_scale(rank, 0.4), 0.0);
                add_matrix(&mut writer, &format!("{ap}.loop_down.weight"), &down, rank, hs, fmt, false);
                add_matrix(&mut writer, &format!("{ap}.loop_up.weight"), &up, hs, rank, fmt, false);
                for (dst, head) in [
                    ("loop_gamma", "gamma_head"),
                    ("loop_beta", "beta_head"),
                    ("loop_gate", "gate_head"),
                ] {
                    let tbl = make_table_rec(&format!("{hp}.loop_conditioning.{head}"), hs, false);
                    writer
                        .add_tensor(&format!("{ap}.{dst}"), DType::F32, &[cond_rows as u64, hs as u64], &f32_slice_bytes(&tbl))
                        .unwrap();
                }
                let ag = make_table_rec(&format!("{hp}.loop_conditioning.adapter_gate"), rank, false);
                writer
                    .add_tensor(&format!("{ap}.loop_adapter_gate"), DType::F32, &[cond_rows as u64, rank as u64], &f32_slice_bytes(&ag))
                    .unwrap();
            }
            Dory2Region::Output => {
                let down = gen_vec(&format!("{hp}.loop_conditioning.down_proj.weight"), rank * hs, lin_scale(hs, 0.4), 0.0);
                let up = gen_vec(&format!("{hp}.loop_conditioning.up_proj.weight"), hs * rank, lin_scale(rank, 0.4), 0.0);
                add_matrix(&mut writer, &format!("{ap}.loop_down.weight"), &down, rank, hs, fmt, false);
                add_matrix(&mut writer, &format!("{ap}.loop_up.weight"), &up, hs, rank, fmt, false);
                for (dst, head) in [
                    ("loop_gamma", "gamma_head"),
                    ("loop_beta", "beta_head"),
                    ("loop_gate", "gate_head"),
                ] {
                    let tbl = make_table_out(&format!("{hp}.loop_conditioning.{head}"), hs);
                    writer
                        .add_tensor(&format!("{ap}.{dst}"), DType::F32, &[cfg.max_loops as u64, hs as u64], &f32_slice_bytes(&tbl))
                        .unwrap();
                }
                let ag = make_table_out(&format!("{hp}.loop_conditioning.adapter_gate"), rank);
                writer
                    .add_tensor(&format!("{ap}.loop_adapter_gate"), DType::F32, &[cfg.max_loops as u64, rank as u64], &f32_slice_bytes(&ag))
                    .unwrap();
            }
        }

        match cfg.layer_kinds[l] {
            Dory2LayerKind::Mlp => {
                let up = gen_vec(&format!("{hp}.mixer.up_proj.weight"), inter * hs, lin_scale(hs, 0.6), 0.0);
                let down = gen_vec(&format!("{hp}.mixer.down_proj.weight"), hs * inter, lin_scale(inter, 0.6), 0.0);
                add_matrix(&mut writer, &format!("{ap}.ffn_up.weight"), &up, inter, hs, fmt, false);
                add_matrix(&mut writer, &format!("{ap}.ffn_down.weight"), &down, hs, inter, fmt, false);
            }
            Dory2LayerKind::Attention => {
                let q = gen_vec(&format!("{hp}.mixer.q_proj.weight"), nh * hd * hs, lin_scale(hs, 0.6), 0.0);
                let k = gen_vec(&format!("{hp}.mixer.k_proj.weight"), nk * hd * hs, lin_scale(hs, 0.6), 0.0);
                let v = gen_vec(&format!("{hp}.mixer.v_proj.weight"), nk * hd * hs, lin_scale(hs, 0.6), 0.0);
                let o = gen_vec(&format!("{hp}.mixer.o_proj.weight"), hs * nh * hd, lin_scale(nh * hd, 0.6), 0.0);
                add_matrix(&mut writer, &format!("{ap}.attn_q.weight"), &q, nh * hd, hs, fmt, false);
                add_matrix(&mut writer, &format!("{ap}.attn_k.weight"), &k, nk * hd, hs, fmt, false);
                add_matrix(&mut writer, &format!("{ap}.attn_v.weight"), &v, nk * hd, hs, fmt, false);
                add_matrix(&mut writer, &format!("{ap}.attn_output.weight"), &o, hs, nh * hd, fmt, false);
            }
            Dory2LayerKind::Gdp => {
                let mut gdp_in = Vec::with_capacity(cfg.gdp_in_rows() * hs);
                for (sub, rows) in [
                    ("v_proj", m * vd),
                    ("k_proj", m * kd),
                    ("q_proj", kd),
                    ("z_proj", vd),
                    ("b_proj", m * hv),
                    ("a_proj", hv),
                ] {
                    gdp_in.extend_from_slice(&gen_vec(
                        &format!("{hp}.mixer.{sub}.weight"),
                        rows * hs,
                        lin_scale(hs, 0.6),
                        0.0,
                    ));
                }
                add_matrix(&mut writer, &format!("{ap}.gdp_in.weight"), &gdp_in, cfg.gdp_in_rows(), hs, fmt, false);
                let conv = gen_vec(&format!("{hp}.mixer.conv1d.weight"), conv_ch * kern, 0.35, 0.0);
                writer
                    .add_tensor(&format!("{ap}.gdp_conv.weight"), DType::F32, &[conv_ch as u64, kern as u64], &f32_slice_bytes(&conv))
                    .unwrap();
                let a_log = gen_vec(&format!("{hp}.mixer.A_log"), hv, 0.5, -0.5);
                writer
                    .add_tensor(&format!("{ap}.gdp_a_log"), DType::F32, &[hv as u64], &f32_slice_bytes(&a_log))
                    .unwrap();
                let dt_bias = gen_vec(&format!("{hp}.mixer.dt_bias"), hv, 0.2, 0.0);
                writer
                    .add_tensor(&format!("{ap}.gdp_dt_bias"), DType::F32, &[hv as u64], &f32_slice_bytes(&dt_bias))
                    .unwrap();
                let gnorm = gen_vec(&format!("{hp}.mixer.norm.weight"), vd, 0.1, 1.0);
                writer
                    .add_tensor(&format!("{ap}.gdp_norm.weight"), DType::F32, &[vd as u64], &f32_slice_bytes(&gnorm))
                    .unwrap();
                let gout = gen_vec(&format!("{hp}.mixer.out_proj.weight"), hs * vd, lin_scale(vd, 0.6), 0.0);
                add_matrix(&mut writer, &format!("{ap}.gdp_out.weight"), &gout, hs, vd, fmt, false);
            }
        }
    }

    writer.finish().unwrap();
    TempPack { path }
}

fn compare_vecs(got: &[f32], expected: &[f32]) -> (f32, f64, f64) {
    assert_eq!(got.len(), expected.len());
    let mut max_abs = 0.0f32;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut got_sq = 0.0f64;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        assert!(a.is_finite(), "non-finite output logit {a}");
        max_abs = max_abs.max((a - b).abs());
        let af = a as f64;
        let bf = b as f64;
        diff_sq += (af - bf) * (af - bf);
        ref_sq += bf * bf;
        got_sq += af * af;
        dot += af * bf;
    }
    let rel = (diff_sq / ref_sq.max(1e-30)).sqrt();
    let cos = dot / (got_sq.sqrt() * ref_sq.sqrt()).max(1e-30);
    (max_abs, rel, cos)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

#[test]
fn tiny_model_vk_matches_cpu_all_k_kv_modes_and_splits() {
    let vk = Arc::new(VkContext::new().expect("VkContext::new"));
    let prompt: [u32; 6] = [12, 77, 5, 211, 34, 98];

    for fmt in [TinyWeightFmt::Bf16, TinyWeightFmt::Q4G32] {
        let pack = build_tiny_pack(fmt);
        let cpu_model = Arc::new(Dory2CpuModel::load(WeightSource::open(&pack.path).unwrap()).unwrap());
        let vk_model = Arc::new(
            Dory2VulkanModel::load_with_vk(WeightSource::open(&pack.path).unwrap(), 64, Arc::clone(&vk))
                .unwrap(),
        );
        let rel_lim = if fmt == TinyWeightFmt::Bf16 { 5e-3 } else { 2e-2 };

        for kv_mode in [Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
            for loops in 1..=4 {
                let mut cpu_dec =
                    Dory2CpuSession::with_options(Arc::clone(&cpu_model), 64, 2, loops, kv_mode)
                        .unwrap();
                let mut vk_dec =
                    Dory2VulkanSession::with_options(Arc::clone(&vk_model), 64, loops, kv_mode)
                        .unwrap();
                for (i, &tok) in prompt.iter().enumerate() {
                    let is_last = i + 1 == prompt.len();
                    cpu_dec.forward_token(tok, is_last).unwrap();
                    vk_dec.forward_token(tok, is_last).unwrap();
                }
                let (max_abs, rel, cos) = compare_vecs(&vk_dec.logits, &cpu_dec.logits);
                assert!(
                    rel < rel_lim && cos > 0.999,
                    "decode mismatch fmt={} mode={kv_mode:?} K={loops}: max_abs={max_abs:.3e} rel={rel:.3e} cos={cos:.6}",
                    if fmt == TinyWeightFmt::Bf16 { "bf16" } else { "q4" }
                );
                assert_eq!(argmax(&vk_dec.logits), argmax(&cpu_dec.logits));

                let next_tok = argmax(&vk_dec.logits);
                let mut vk_am =
                    Dory2VulkanSession::with_options(Arc::clone(&vk_model), 64, loops, kv_mode)
                        .unwrap();
                for &tok in &prompt[..prompt.len() - 1] {
                    vk_am.forward_token(tok, false).unwrap();
                }
                let got_id = vk_am.forward_token_argmax(*prompt.last().unwrap()).unwrap();
                assert_eq!(got_id, next_tok);
                let rb = vk_am.read_logits().unwrap();
                let (rb_abs, _, _) = compare_vecs(rb, &vk_dec.logits);
                assert!(rb_abs < 1e-6, "read_logits differed by {rb_abs:.3e}");

                let splits: &[&[usize]] = if kv_mode == Dory2KvMode::PerLoop {
                    &[&[6], &[2, 4], &[3, 1, 2], &[5, 1]]
                } else {
                    &[&[6], &[2, 4]]
                };
                for &split in splits {
                    let mut cpu_sp =
                        Dory2CpuSession::with_options(Arc::clone(&cpu_model), 64, 2, loops, kv_mode)
                            .unwrap();
                    let mut vk_sp =
                        Dory2VulkanSession::with_options(Arc::clone(&vk_model), 64, loops, kv_mode)
                            .unwrap();
                    let mut off = 0usize;
                    for &len in split {
                        cpu_sp.prefill_tokens(&prompt[off..off + len]).unwrap();
                        vk_sp.prefill_tokens(&prompt[off..off + len]).unwrap();
                        off += len;
                    }
                    let (sp_abs, sp_rel, sp_cos) = compare_vecs(&vk_sp.logits, &cpu_sp.logits);
                    assert!(
                        sp_rel < rel_lim && sp_cos > 0.999,
                        "split {split:?} vs CPU failed mode={kv_mode:?} K={loops}: abs={sp_abs:.3e} rel={sp_rel:.3e} cos={sp_cos:.6}"
                    );
                    if kv_mode == Dory2KvMode::PerLoop {
                        let (_, d_rel, d_cos) = compare_vecs(&vk_sp.logits, &vk_dec.logits);
                        assert!(
                            d_rel < rel_lim && d_cos > 0.999,
                            "PerLoop split {split:?} vs decode failed K={loops}: rel={d_rel:.3e} cos={d_cos:.6}"
                        );
                    }
                }
            }
        }

        let mut cpu_all =
            Dory2CpuSession::with_options(Arc::clone(&cpu_model), 64, 2, 2, Dory2KvMode::PerLoop)
                .unwrap();
        let mut vk_all =
            Dory2VulkanSession::with_options(Arc::clone(&vk_model), 64, 2, Dory2KvMode::PerLoop)
                .unwrap();
        let cpu_lg = cpu_all.prefill_tokens_all_logits(&prompt).unwrap();
        let vk_lg = vk_all.prefill_tokens_all_logits(&prompt).unwrap();
        let (_, all_rel, all_cos) = compare_vecs(&vk_lg, &cpu_lg);
        assert!(all_rel < rel_lim && all_cos > 0.999, "all_logits mismatch rel={all_rel:.3e}");
    }
}

#[test]
fn tiny_model_vk_multi_turn_snapshot_restore_reset_and_rules() {
    let vk = Arc::new(VkContext::new().expect("VkContext::new"));
    let pack = build_tiny_pack(TinyWeightFmt::Q4G32);
    let model = Arc::new(
        Dory2VulkanModel::load_with_vk(WeightSource::open(&pack.path).unwrap(), 64, Arc::clone(&vk))
            .unwrap(),
    );
    let prompt: [u32; 6] = [12, 77, 5, 211, 34, 98];

    assert!(Dory2VulkanSession::with_options(Arc::clone(&model), 0, 2, Dory2KvMode::PerLoop).is_err());
    assert!(Dory2VulkanSession::with_options(Arc::clone(&model), 32, 0, Dory2KvMode::PerLoop).is_err());
    assert!(Dory2VulkanSession::with_options(Arc::clone(&model), 32, 5, Dory2KvMode::PerLoop).is_err());

    let mut s = Dory2VulkanSession::new(Arc::clone(&model), 64).unwrap();
    assert_eq!(s.loops(), model.cfg.default_loops);
    assert_eq!(s.kv_mode(), Dory2KvMode::PerLoop);
    assert!(s.set_loops(0).is_err());
    assert!(s.set_loops(5).is_err());
    s.set_loops(3).unwrap();
    assert_eq!(s.loops(), 3);
    assert_eq!(s.virtual_layer_count(), model.cfg.virtual_layers(3));
    s.set_kv_mode(Dory2KvMode::LastLoop).unwrap();
    assert_eq!(s.kv_mode(), Dory2KvMode::LastLoop);
    s.set_kv_mode(Dory2KvMode::PerLoop).unwrap();
    s.set_loops(2).unwrap();

    s.prefill_tokens(&prompt).unwrap();
    let first_bits: Vec<u32> = s.logits.iter().map(|x| x.to_bits()).collect();
    assert!(s.set_loops(2).is_ok());
    assert!(s.set_loops(3).is_err());
    assert!(s.set_kv_mode(Dory2KvMode::PerLoop).is_ok());
    assert!(s.set_kv_mode(Dory2KvMode::LastLoop).is_err());
    assert!(s.truncate(prompt.len()).is_ok());
    assert!(s.truncate(prompt.len() - 1).is_err());
    assert!(s.truncate(prompt.len() + 1).is_err());

    let snap = s.snapshot().unwrap();
    assert_eq!(snap.pos(), prompt.len());
    assert_eq!(snap.loops(), 2);
    assert_eq!(snap.kv_mode(), Dory2KvMode::PerLoop);

    let mut gen1 = Vec::new();
    for _ in 0..3 {
        let next = argmax(&s.logits);
        gen1.push(next);
        s.forward_token(next, true).unwrap();
    }
    let turn2 = [19u32, 104, 3];
    s.prefill_tokens(&turn2).unwrap();
    let multi_logits = s.logits.clone();

    let mut full_seq = prompt.to_vec();
    full_seq.extend_from_slice(&gen1);
    full_seq.extend_from_slice(&turn2);
    let mut fresh =
        Dory2VulkanSession::with_options(Arc::clone(&model), 64, 2, Dory2KvMode::PerLoop).unwrap();
    fresh.prefill_tokens(&full_seq).unwrap();
    let (_, mt_rel, mt_cos) = compare_vecs(&multi_logits, &fresh.logits);
    assert!(mt_rel < 2e-2 && mt_cos > 0.999, "multi-turn mismatch rel={mt_rel:.3e} cos={mt_cos:.6}");

    s.restore(&snap).unwrap();
    assert_eq!(s.pos, prompt.len());
    assert_eq!(s.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), first_bits);
    for &t in &gen1 {
        s.forward_token(t, true).unwrap();
    }
    s.prefill_tokens(&turn2).unwrap();
    assert_eq!(
        s.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        multi_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    s.reset();
    assert_eq!(s.pos, 0);
    s.set_loops(3).unwrap();
    s.set_loops(2).unwrap();
    s.prefill_tokens(&prompt).unwrap();
    assert_eq!(s.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), first_bits);

    let mut s_other =
        Dory2VulkanSession::with_options(Arc::clone(&model), 64, 3, Dory2KvMode::PerLoop).unwrap();
    assert!(s_other.restore(&snap).is_err());
    let mut s_other_kv =
        Dory2VulkanSession::with_options(Arc::clone(&model), 64, 2, Dory2KvMode::LastLoop).unwrap();
    assert!(s_other_kv.restore(&snap).is_err());
}

fn mission_root() -> Option<PathBuf> {
    std::env::var("AEGON_DORY2_MISSION_DIR").ok().map(PathBuf::from).filter(|p| p.is_dir())
}

fn resolve_file(env_var: &str, rel_from_mission: &str) -> Option<PathBuf> {
    if let Ok(v) = std::env::var(env_var) {
        let p = PathBuf::from(v);
        if p.is_file() {
            return Some(p);
        }
    }
    mission_root().and_then(|m| {
        let p = m.join(rel_from_mission);
        p.is_file().then_some(p)
    })
}

fn json_u32_vec(v: &JsonValue) -> Vec<u32> {
    v.as_arr()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn json_f32_vec(v: &JsonValue) -> Vec<f32> {
    v.as_arr()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn top10_rel_err(logits: &[f32], top_ids: &[u32], ref_top_logits: &[f32]) -> (f64, f32) {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&id, &rval) in top_ids.iter().zip(ref_top_logits.iter()) {
        let g = logits[id as usize];
        let d = (g - rval).abs();
        max_abs = max_abs.max(d);
        diff_sq += (g as f64 - rval as f64).powi(2);
        ref_sq += (rval as f64).powi(2);
    }
    ((diff_sq / ref_sq.max(1e-30)).sqrt(), max_abs)
}

fn run_greedy_checks(label: &str, pack_path: &Path, ref_json: &JsonValue, vk: Arc<VkContext>) {
    let model = Arc::new(
        Dory2VulkanModel::load_with_vk(WeightSource::open(pack_path).unwrap(), 512, vk).unwrap(),
    );
    let greedy = ref_json.get("greedy").unwrap();
    let mut session = Dory2VulkanSession::new(Arc::clone(&model), 512).unwrap();

    for loops in 1..=4 {
        session.reset();
        session.set_loops(loops).unwrap();
        for name in ["capital", "math", "think"] {
            let key = format!("{name}/K{loops}");
            let entry = greedy.get(&key).unwrap();
            let prompt = json_u32_vec(entry.get("prompt").unwrap());
            let ref_tokens = json_u32_vec(entry.get("tokens").unwrap());
            let ref_top_ids = json_u32_vec(entry.get("top_ids").unwrap());
            let ref_top_logits = json_f32_vec(entry.get("top_logits").unwrap());

            session.reset();
            session.prefill_tokens(&prompt).unwrap();
            let (rel, max_abs) = top10_rel_err(&session.logits, &ref_top_ids, &ref_top_logits);

            let max_gen = if name == "think" { 48 } else { 32 };
            let mut out_toks = Vec::new();
            let mut next = argmax(&session.logits);
            for _ in 0..max_gen {
                out_toks.push(next);
                if model.cfg.eos_token_ids.contains(&next) {
                    break;
                }
                next = session.forward_token_argmax(next).unwrap();
            }
            let exact_match = out_toks == ref_tokens;
            let prefix_match = out_toks
                .iter()
                .zip(ref_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let decoded = model.tokenizer.decode(&out_toks);
            println!(
                "[{label}] {key}: top10_rel={rel:.4e} top10_max_abs={max_abs:.4e} exact={exact_match} prefix={prefix_match}/{} text={decoded:?}",
                ref_tokens.len()
            );
            assert!(rel.is_finite());
            if label == "BF16" {
                assert!(
                    rel < 5e-3 && exact_match,
                    "BF16 parity regression on {key}: rel={rel:.4e} exact={exact_match}"
                );
            } else {
                assert!(rel < 0.15, "Q4 top10_rel regression on {key}: rel={rel:.4e}");
            }
        }
    }
}

fn mean_nll_from_logits(all_logits: &[f32], vocab: usize, ids: &[u32]) -> f64 {
    let n = ids.len() - 1;
    let mut total = 0.0f64;
    for t in 0..n {
        let row = &all_logits[t * vocab..(t + 1) * vocab];
        let mut max_v = f32::NEG_INFINITY;
        for &x in row {
            if x > max_v {
                max_v = x;
            }
        }
        let mut sum_exp = 0.0f64;
        for &x in row {
            sum_exp += ((x - max_v) as f64).exp();
        }
        let target = ids[t + 1] as usize;
        let log_prob = (row[target] - max_v) as f64 - sum_exp.ln();
        total -= log_prob;
    }
    total / (n as f64)
}

#[test]
fn real_pack_bf16_and_q4_compare_ref() {
    let Some(ref_path) = resolve_file("AEGON_DORY2_REF_JSON", "ref/out/ref_f32.json") else {
        println!("skipping real_pack_bf16_and_q4_compare_ref: ref_f32.json absent");
        return;
    };
    let ref_bytes = std::fs::read(&ref_path).unwrap();
    let ref_json = parse_json(&ref_bytes).unwrap();
    let vk = Arc::new(VkContext::new().expect("VkContext::new"));

    if let Some(bf16_path) = resolve_file("AEGON_DORY2_BF16_PACK", "scratch/dory2-bf16.aegon") {
        run_greedy_checks("BF16", &bf16_path, &ref_json, Arc::clone(&vk));
    } else {
        println!("skipping BF16 pack check: dory2-bf16.aegon absent");
    }

    let Some(q4_path) = resolve_file("AEGON_DORY2_Q4_PACK", "scratch/dory2-q4.aegon") else {
        println!("skipping Q4 pack check: dory2-q4.aegon absent");
        return;
    };
    run_greedy_checks("Q4", &q4_path, &ref_json, Arc::clone(&vk));

    if let Ok(readme_path) = std::env::var("AEGON_DORY2_README")
        && let Ok(text) = std::fs::read_to_string(&readme_path)
        && let Some(idx) = text.find("**NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16** is a 4B")
    {
        let model = Arc::new(
            Dory2VulkanModel::load_with_vk(WeightSource::open(&q4_path).unwrap(), 512, Arc::clone(&vk))
                .unwrap(),
        );
        let excerpt: String = text[idx..].chars().take(2500).collect();
        let mut nll_ids = model.tokenizer.encode(&excerpt, false);
        nll_ids.truncate(400);
        assert_eq!(nll_ids.len(), 400);
        let ref_nll = ref_json.get("nll").unwrap();
        let mut session = Dory2VulkanSession::new(Arc::clone(&model), 512).unwrap();
        for loops in 1..=4 {
            session.reset();
            session.set_loops(loops).unwrap();
            let all = session.prefill_tokens_all_logits(&nll_ids).unwrap();
            let got_nll = mean_nll_from_logits(&all, model.cfg.vocab_size, &nll_ids);
            let exp_nll = ref_nll.get(&format!("K{loops}")).unwrap().as_f64().unwrap();
            println!(
                "[Q4 NLL] K={loops}: got={got_nll:.6} ref={exp_nll:.6} delta={:+.6}",
                got_nll - exp_nll
            );
            assert!((got_nll - exp_nll).abs() < 0.25);
        }
    } else if let Ok(ids_path) = std::env::var("AEGON_DORY2_NLL_IDS")
        && let Ok(raw) = std::fs::read_to_string(&ids_path)
    {
        let nll_ids: Vec<u32> = raw
            .split_whitespace()
            .filter_map(|s| s.parse::<u32>().ok())
            .collect();
        let model = Arc::new(
            Dory2VulkanModel::load_with_vk(WeightSource::open(&q4_path).unwrap(), 512, Arc::clone(&vk))
                .unwrap(),
        );
        let ref_nll = ref_json.get("nll").unwrap();
        let mut session = Dory2VulkanSession::new(Arc::clone(&model), 512).unwrap();
        for loops in 1..=4 {
            session.reset();
            session.set_loops(loops).unwrap();
            let all = session.prefill_tokens_all_logits(&nll_ids).unwrap();
            let got_nll = mean_nll_from_logits(&all, model.cfg.vocab_size, &nll_ids);
            let exp_nll = ref_nll.get(&format!("K{loops}")).unwrap().as_f64().unwrap();
            println!(
                "[Q4 NLL] K={loops}: got={got_nll:.6} ref={exp_nll:.6} delta={:+.6}",
                got_nll - exp_nll
            );
            assert!((got_nll - exp_nll).abs() < 0.25);
        }
    }
}

#[test]
#[ignore]
fn real_pack_q4_speed_bench() {
    let Some(q4_path) = resolve_file("AEGON_DORY2_Q4_PACK", "scratch/dory2-q4.aegon") else {
        println!("skipping real_pack_q4_speed_bench: dory2-q4.aegon absent");
        return;
    };
    let vk = Arc::new(VkContext::new().expect("VkContext::new"));
    let model = Arc::new(
        Dory2VulkanModel::load_with_vk(WeightSource::open(&q4_path).unwrap(), 2560, vk).unwrap(),
    );
    let mut session = Dory2VulkanSession::new(Arc::clone(&model), 2560).unwrap();

    let median = |mut vals: Vec<f64>| -> f64 {
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2]
    };

    let dec_steps = 64usize;
    let prompt = [10u32, 25708, 1010, 11, 1010, 10, 3263, 1010];
    for loops in 1..=4 {
        session.reset();
        session.set_loops(loops).unwrap();
        session.prefill_tokens(&prompt).unwrap();
        let _ = session.forward_token_argmax(100).unwrap();

        let mut runs = Vec::new();
        for _ in 0..3 {
            session.reset();
            session.prefill_tokens(&prompt).unwrap();
            let mut tok = argmax(&session.logits);
            let t0 = Instant::now();
            for _ in 0..dec_steps {
                tok = session.forward_token_argmax(tok).unwrap();
            }
            let secs = t0.elapsed().as_secs_f64();
            runs.push(dec_steps as f64 / secs);
        }
        println!(
            "[Q4 SPEED DECODE] K={loops}: median={:.2} tok/s (runs={:?})",
            median(runs.clone()),
            runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
        );
    }

    for &plen in &[512usize, 2048usize] {
        let toks: Vec<u32> = (0..plen).map(|i| 100 + ((i * 37) % 10000) as u32).collect();
        for loops in 1..=4 {
            session.reset();
            session.set_loops(loops).unwrap();
            session.prefill_tokens(&toks[..64]).unwrap();

            let mut runs = Vec::new();
            for _ in 0..3 {
                session.reset();
                let t0 = Instant::now();
                session.prefill_tokens(&toks).unwrap();
                let secs = t0.elapsed().as_secs_f64();
                runs.push(plen as f64 / secs);
            }
            println!(
                "[Q4 SPEED PREFILL {plen}] K={loops}: median={:.2} tok/s (runs={:?})",
                median(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
#[ignore]
fn real_pack_q4_profile_k2() {
    let Some(q4_path) = resolve_file("AEGON_DORY2_Q4_PACK", "scratch/dory2-q4.aegon") else {
        println!("skipping real_pack_q4_profile_k2: dory2-q4.aegon absent");
        return;
    };
    let vk = Arc::new(VkContext::new_for_bench().expect("VkContext::new_for_bench"));
    let model = Arc::new(
        Dory2VulkanModel::load_with_vk(WeightSource::open(&q4_path).unwrap(), 1024, Arc::clone(&vk))
            .unwrap(),
    );
    let mut session =
        Dory2VulkanSession::with_options(Arc::clone(&model), 1024, 2, Dory2KvMode::PerLoop).unwrap();

    let print_profile = |title: &str, total_ms: f64, mut rows: Vec<(&'static str, f64)>| {
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("=== PROFILE {title} (total={total_ms:.3} ms) ===");
        let mut gdp_rec_ms = 0.0f64;
        let mut gdp_all_ms = 0.0f64;
        for (name, ms) in &rows {
            let pct = 100.0 * ms / total_ms.max(1e-9);
            println!("  {name:<16} {ms:8.3} ms ({pct:5.1}%)");
            if *name == "gdp_rec" {
                gdp_rec_ms += *ms;
            }
            if matches!(
                *name,
                "gdp_in" | "gdp_conv" | "gdp_kq_norm" | "gdp_rec" | "gdp_norm" | "gdp_out"
            ) {
                gdp_all_ms += *ms;
            }
        }
        println!(
            "  [GDP summary] gdp_rec={gdp_rec_ms:.3} ms ({:.1}%), all_gdp={gdp_all_ms:.3} ms ({:.1}%)",
            100.0 * gdp_rec_ms / total_ms.max(1e-9),
            100.0 * gdp_all_ms / total_ms.max(1e-9)
        );
    };

    let prompt: Vec<u32> = (0..128).map(|i| 100 + ((i * 37) % 10000) as u32).collect();
    session.prefill_tokens(&prompt).unwrap();
    let _ = session.forward_token_argmax(100).unwrap();

    let mut dec_totals: Vec<(&'static str, f64)> = Vec::new();
    let mut dec_total_ms = 0.0f64;
    let dec_iters = 8usize;
    let mut tok = 123u32;
    for _ in 0..dec_iters {
        tok = session.forward_token_argmax(tok).unwrap();
        if let Some((tot, rows)) = vk.prof_collect_ms() {
            dec_total_ms += tot;
            for (k, v) in rows {
                if let Some(e) = dec_totals.iter_mut().find(|(n, _)| *n == k) {
                    e.1 += v;
                } else {
                    dec_totals.push((k, v));
                }
            }
        }
    }
    dec_total_ms /= dec_iters as f64;
    for (_, v) in &mut dec_totals {
        *v /= dec_iters as f64;
    }
    print_profile("DECODE K=2 (avg 8 tok)", dec_total_ms, dec_totals);

    session.reset();
    let split_before = vk.split_submit_count();
    session.prefill_tokens(&prompt).unwrap();
    let split_after = vk.split_submit_count();
    if let Some((tot, rows)) = vk.prof_collect_ms() {
        println!(
            "prefill 128 splits={} has_f16={} has_dp4a={}",
            split_after - split_before,
            vk.has_f16,
            vk.has_dp4a
        );
        print_profile("PREFILL 128 K=2", tot, rows);
    }
}

#[test]
fn tiny_model_fitq_vk_matches_cpu() {
    run_tiny_model_fitq_vk_matches_cpu(false);
    run_tiny_model_fitq_vk_matches_cpu(true);
}

fn run_tiny_model_fitq_vk_matches_cpu(mixed_qkv: bool) {
    use aegon_core::fitq::{
        FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record,
    };

    let make_sign_words = |n: usize, state: &mut u64| -> Vec<u32> {
        (0..n.div_ceil(32))
            .map(|_| splitmix64_next(state) as u32)
            .collect()
    };
    let add_fitq_matrix = |writer: &mut AegonWriter,
                           name: &str,
                           rows: usize,
                           cols: usize,
                           code_name: &str,
                           rot_in: usize,
                           rot_out: usize| {
        let mut state = fnv1a64(name);
        let s_row: Vec<f32> = if code_name == "plain8" {
            (0..rows)
                .map(|r| 0.00025 + 0.000003 * (r as f32))
                .collect()
        } else {
            (0..rows)
                .map(|r| 0.002 + 0.00003 * (r as f32))
                .collect()
        };
        let in_sw = (rot_in > 1).then(|| make_sign_words(cols, &mut state));
        let out_sw = (rot_out > 1).then(|| make_sign_words(rows, &mut state));
        let (code_id, unit, raw) = if code_name == "plain8" {
            let bytes: Vec<u8> = (0..rows * cols)
                .map(|_| (splitmix64_next(&mut state) & 0xFF) as u8)
                .collect();
            (FITQ_PLAIN8_CODE_ID, 1.0f32, bytes)
        } else {
            let spec = fitq_code_by_name(code_name).unwrap();
            let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
            let mut bytes = Vec::with_capacity(nw * 4);
            for _ in 0..nw {
                bytes.extend_from_slice(&(splitmix64_next(&mut state) as u32).to_le_bytes());
            }
            (spec.id, spec.default_unit, bytes)
        };
        let (rec, _) = pack_fitq_matrix_record(
            rows,
            cols,
            &FitqMatrixPackInput {
                code_id,
                rot_in,
                rot_out,
                unit,
                streams_or_u8: &raw,
                s_row: &s_row,
                in_signs_words: in_sw.as_deref(),
                out_signs_words: out_sw.as_deref(),
            },
        )
        .unwrap();
        writer
            .add_tensor(name, DType::Fitq, &[rows as u64, cols as u64], &rec)
            .unwrap();
    };

    let mut cfg = tiny_config();
    cfg.gdp_writes = 3;
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.num_attention_heads;
    let nk = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let hv = cfg.gdp_value_heads;
    let kern = cfg.conv_kernel;
    let vd = cfg.gdp_value_total();
    let conv_ch = cfg.conv_channels();
    let rank = cfg.adapter_rank;
    let cd = 64usize;
    let cond_rows = cfg.cond_rows();

    let mlp0_w = gen_vec("model.loop_conditioner.mlp.0.weight", cd * 2 * cd, lin_scale(2 * cd, 0.5), 0.0);
    let mlp0_b = gen_vec("model.loop_conditioner.mlp.0.bias", cd, 0.05, 0.0);
    let mlp2_w = gen_vec("model.loop_conditioner.mlp.2.weight", cd * cd, lin_scale(cd, 0.5), 0.0);
    let mlp2_b = gen_vec("model.loop_conditioner.mlp.2.bias", cd, 0.05, 0.0);

    let eval_cond = |progress: f64, budget: f64| -> Vec<f64> {
        let half = cd / 2;
        let mut x = Vec::with_capacity(2 * cd);
        for val in [progress, budget] {
            let mut cos_v = Vec::with_capacity(half);
            let mut sin_v = Vec::with_capacity(half);
            for i in 0..half {
                let fr = (-(100.0f64.ln()) * (i as f64) / (half as f64)).exp();
                let a = val * fr * 100.0;
                cos_v.push(a.cos());
                sin_v.push(a.sin());
            }
            x.extend_from_slice(&cos_v);
            x.extend_from_slice(&sin_v);
        }
        let mut h = linear_f64(&mlp0_w, &mlp0_b, cd, 2 * cd, &x);
        for v in &mut h {
            *v = silu_f64(*v);
        }
        linear_f64(&mlp2_w, &mlp2_b, cd, cd, &h)
    };

    let mut rec_cvs = Vec::with_capacity(cond_rows);
    for loops in 1..=cfg.max_loops {
        let budget = (loops as f64) / (cfg.max_loops as f64);
        for k in 0..loops {
            let progress = ((k + 1) as f64) / (loops as f64);
            rec_cvs.push((k, eval_cond(progress, budget)));
        }
    }
    let mut out_cvs = Vec::with_capacity(cfg.max_loops);
    for loops in 1..=cfg.max_loops {
        let budget = (loops as f64) / (cfg.max_loops as f64);
        out_cvs.push(eval_cond(1.0, budget));
    }

    let make_table_rec = |prefix: &str, out_dim: usize, zero_k0: bool| -> Vec<f32> {
        let w = gen_vec(&format!("{prefix}.weight"), out_dim * cd, lin_scale(cd, 0.25), 0.0);
        let b = gen_vec(&format!("{prefix}.bias"), out_dim, 0.05, 0.0);
        let mut tbl = vec![0.0f32; cond_rows * out_dim];
        for (row_idx, (k, cv)) in rec_cvs.iter().enumerate() {
            if zero_k0 && *k == 0 {
                continue;
            }
            let vals = linear_f64(&w, &b, out_dim, cd, cv);
            for j in 0..out_dim {
                tbl[row_idx * out_dim + j] = vals[j] as f32;
            }
        }
        tbl
    };

    let make_table_out = |prefix: &str, out_dim: usize| -> Vec<f32> {
        let w = gen_vec(&format!("{prefix}.weight"), out_dim * cd, lin_scale(cd, 0.25), 0.0);
        let b = gen_vec(&format!("{prefix}.bias"), out_dim, 0.05, 0.0);
        let mut tbl = vec![0.0f32; cfg.max_loops * out_dim];
        for (row_idx, cv) in out_cvs.iter().enumerate() {
            let vals = linear_f64(&w, &b, out_dim, cd, cv);
            for j in 0..out_dim {
                tbl[row_idx * out_dim + j] = vals[j] as f32;
            }
        }
        tbl
    };

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_dory2_vk_fitq_{}_{seq}.aegon",
        std::process::id()
    ));
    let mut writer = AegonWriter::create(
        &path,
        ArchId::Dory2,
        &cfg.to_json_bytes(),
        &minimal_tokenizer_bytes(cfg.vocab_size),
    )
    .unwrap();

    let emb = gen_vec("model.embed_tokens.weight", cfg.vocab_size * hs, 0.5, 0.0);
    add_matrix(&mut writer, "token_embd.weight", &emb, cfg.vocab_size, hs, TinyWeightFmt::Q4G32, true);
    let lm = gen_vec("lm_head.weight", cfg.vocab_size * hs, lin_scale(hs, 0.6), 0.0);
    add_matrix(&mut writer, "output.weight", &lm, cfg.vocab_size, hs, TinyWeightFmt::Q4G32, false);
    let norm_f = gen_vec("model.norm_f.weight", hs, 0.1, 1.0);
    writer.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&norm_f)).unwrap();

    let entry_norm = gen_vec("model.loop_seam.entry_norm.weight", hs, 0.1, 1.0);
    writer.add_tensor("loop.entry_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&entry_norm)).unwrap();
    let base_alpha_raw = gen_vec("model.state_update.base_alpha_raw", hs, 0.4, -0.3);
    let base_alpha: Vec<f32> = base_alpha_raw.into_iter().map(softplus_f32).collect();
    writer.add_tensor("loop.base_alpha", DType::F32, &[hs as u64], &f32_slice_bytes(&base_alpha)).unwrap();

    for (dst, src, zero_k0) in [
        ("loop.entry_gamma", "model.loop_seam.entry_gamma", true),
        ("loop.entry_beta", "model.loop_seam.entry_beta", true),
        ("loop.input_mix", "model.loop_seam.input_mix", true),
        ("loop.exit_gate", "model.loop_seam.exit_gate", false),
    ] {
        let tbl = make_table_rec(src, hs, zero_k0);
        writer
            .add_tensor(dst, DType::F32, &[cond_rows as u64, hs as u64], &f32_slice_bytes(&tbl))
            .unwrap();
    }

    add_fitq_matrix(&mut writer, "loop.state_proj.weight", hs, hs, "plain8", 64, 64);
    let sp_b = gen_vec("model.state_update.proj.bias", hs, 0.05, 0.0);
    writer.add_tensor("loop.state_proj.bias", DType::F32, &[hs as u64], &f32_slice_bytes(&sp_b)).unwrap();

    let codes = ["fq2p5", "fq4", "fq1p5", "plain8"];
    for l in 0..cfg.num_layers() {
        let hp = format!("model.layers.{l}");
        let ap = format!("blk.{l}");
        let norm = gen_vec(&format!("{hp}.norm.weight"), hs, 0.1, 1.0);
        writer
            .add_tensor(&format!("{ap}.norm.weight"), DType::F32, &[hs as u64], &f32_slice_bytes(&norm))
            .unwrap();
        let c0 = codes[l % codes.len()];
        let c1 = codes[(l + 1) % codes.len()];
        let c2 = codes[(l + 2) % codes.len()];
        let c3 = codes[(l + 3) % codes.len()];

        match cfg.region(l) {
            Dory2Region::Input => {}
            Dory2Region::Recurrent => {
                add_fitq_matrix(&mut writer, &format!("{ap}.loop_down.weight"), rank, hs, c0, 64, 1);
                add_fitq_matrix(&mut writer, &format!("{ap}.loop_up.weight"), hs, rank, c1, 1, 64);
                for (dst, head) in [
                    ("loop_gamma", "gamma_head"),
                    ("loop_beta", "beta_head"),
                    ("loop_gate", "gate_head"),
                ] {
                    let tbl = make_table_rec(&format!("{hp}.loop_conditioning.{head}"), hs, false);
                    writer
                        .add_tensor(&format!("{ap}.{dst}"), DType::F32, &[cond_rows as u64, hs as u64], &f32_slice_bytes(&tbl))
                        .unwrap();
                }
                let ag = make_table_rec(&format!("{hp}.loop_conditioning.adapter_gate"), rank, false);
                writer
                    .add_tensor(&format!("{ap}.loop_adapter_gate"), DType::F32, &[cond_rows as u64, rank as u64], &f32_slice_bytes(&ag))
                    .unwrap();
            }
            Dory2Region::Output => {
                add_fitq_matrix(&mut writer, &format!("{ap}.loop_down.weight"), rank, hs, c2, 64, 32);
                add_fitq_matrix(&mut writer, &format!("{ap}.loop_up.weight"), hs, rank, c3, 32, 64);
                for (dst, head) in [
                    ("loop_gamma", "gamma_head"),
                    ("loop_beta", "beta_head"),
                    ("loop_gate", "gate_head"),
                ] {
                    let tbl = make_table_out(&format!("{hp}.loop_conditioning.{head}"), hs);
                    writer
                        .add_tensor(&format!("{ap}.{dst}"), DType::F32, &[cfg.max_loops as u64, hs as u64], &f32_slice_bytes(&tbl))
                        .unwrap();
                }
                let ag = make_table_out(&format!("{hp}.loop_conditioning.adapter_gate"), rank);
                writer
                    .add_tensor(&format!("{ap}.loop_adapter_gate"), DType::F32, &[cfg.max_loops as u64, rank as u64], &f32_slice_bytes(&ag))
                    .unwrap();
            }
        }

        match cfg.layer_kinds[l] {
            Dory2LayerKind::Mlp => {
                add_fitq_matrix(&mut writer, &format!("{ap}.ffn_up.weight"), inter, hs, c0, 64, 64);
                add_fitq_matrix(&mut writer, &format!("{ap}.ffn_down.weight"), hs, inter, c1, 64, 64);
            }
            Dory2LayerKind::Attention => {
                add_fitq_matrix(&mut writer, &format!("{ap}.attn_q.weight"), nh * hd, hs, c0, 64, 64);
                if mixed_qkv {
                    let kw = gen_vec(&format!("{hp}.mixer.k_proj.weight"), nk * hd * hs, lin_scale(hs, 0.5), 0.0);
                    let vw = gen_vec(&format!("{hp}.mixer.v_proj.weight"), nk * hd * hs, lin_scale(hs, 0.5), 0.0);
                    add_matrix(&mut writer, &format!("{ap}.attn_k.weight"), &kw, nk * hd, hs, TinyWeightFmt::Q4G32, false);
                    add_matrix(&mut writer, &format!("{ap}.attn_v.weight"), &vw, nk * hd, hs, TinyWeightFmt::Q4G32, false);
                } else {
                    add_fitq_matrix(&mut writer, &format!("{ap}.attn_k.weight"), nk * hd, hs, c1, 1, 64);
                    add_fitq_matrix(&mut writer, &format!("{ap}.attn_v.weight"), nk * hd, hs, c2, 64, 1);
                }
                add_fitq_matrix(&mut writer, &format!("{ap}.attn_output.weight"), hs, nh * hd, c3, 64, 64);
            }
            Dory2LayerKind::Gdp => {
                let gdp_in_rows = cfg.gdp_in_rows();
                let gdp_code = if gdp_in_rows.is_multiple_of(16) && hs.is_multiple_of(16) {
                    c0
                } else {
                    "plain8"
                };
                add_fitq_matrix(&mut writer, &format!("{ap}.gdp_in.weight"), gdp_in_rows, hs, gdp_code, 64, 1);
                let conv = gen_vec(&format!("{hp}.mixer.conv1d.weight"), conv_ch * kern, 0.35, 0.0);
                writer
                    .add_tensor(&format!("{ap}.gdp_conv.weight"), DType::F32, &[conv_ch as u64, kern as u64], &f32_slice_bytes(&conv))
                    .unwrap();
                let a_log = gen_vec(&format!("{hp}.mixer.A_log"), hv, 0.5, -0.5);
                writer
                    .add_tensor(&format!("{ap}.gdp_a_log"), DType::F32, &[hv as u64], &f32_slice_bytes(&a_log))
                    .unwrap();
                let dt_bias = gen_vec(&format!("{hp}.mixer.dt_bias"), hv, 0.2, 0.0);
                writer
                    .add_tensor(&format!("{ap}.gdp_dt_bias"), DType::F32, &[hv as u64], &f32_slice_bytes(&dt_bias))
                    .unwrap();
                let gnorm = gen_vec(&format!("{hp}.mixer.norm.weight"), vd, 0.1, 1.0);
                writer
                    .add_tensor(&format!("{ap}.gdp_norm.weight"), DType::F32, &[vd as u64], &f32_slice_bytes(&gnorm))
                    .unwrap();
                add_fitq_matrix(&mut writer, &format!("{ap}.gdp_out.weight"), hs, vd, c1, 64, 64);
            }
        }
    }

    writer.finish().unwrap();
    let pack = TempPack { path };

    let vk = Arc::new(VkContext::new().expect("VkContext::new"));
    let cpu_model = Arc::new(Dory2CpuModel::load(WeightSource::open(&pack.path).unwrap()).unwrap());
    let vk_model = Arc::new(
        Dory2VulkanModel::load_with_vk(WeightSource::open(&pack.path).unwrap(), 64, vk).unwrap(),
    );

    let prompt4: Vec<u32> = (0..4u32).map(|i| (i * 23 + 5) % cfg.vocab_size as u32).collect();
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 19 + 7) % cfg.vocab_size as u32).collect();
    let decode_toks: [u32; 4] = [31, 64, 127, 203];

    if mixed_qkv {
        let mut cpu_sess =
            Dory2CpuSession::with_options(Arc::clone(&cpu_model), 64, 2, 2, Dory2KvMode::PerLoop).unwrap();
        let mut vk_sess =
            Dory2VulkanSession::with_options(Arc::clone(&vk_model), 64, 2, Dory2KvMode::PerLoop).unwrap();
        cpu_sess.prefill_tokens(&prompt4).unwrap();
        vk_sess.prefill_tokens(&prompt4).unwrap();
        let (pf_abs, pf_rel, pf_cos) = compare_vecs(&vk_sess.logits, &cpu_sess.logits);
        assert!(
            pf_cos > 0.9999,
            "dory2 mixed FITQ+Q4 prefill(4t) mismatch: cos={pf_cos:.8} rel={pf_rel:.3e} max_abs={pf_abs:.3e}"
        );
        assert_eq!(argmax(&vk_sess.logits), argmax(&cpu_sess.logits));
    }

    for kv_mode in [Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
        let mut cpu_sess =
            Dory2CpuSession::with_options(Arc::clone(&cpu_model), 64, 2, 2, kv_mode).unwrap();
        let mut vk_sess =
            Dory2VulkanSession::with_options(Arc::clone(&vk_model), 64, 2, kv_mode).unwrap();

        cpu_sess.prefill_tokens(&prompt).unwrap();
        vk_sess.prefill_tokens(&prompt).unwrap();
        let (pf_abs, pf_rel, pf_cos) = compare_vecs(&vk_sess.logits, &cpu_sess.logits);
        let pf_am_vk = argmax(&vk_sess.logits);
        let pf_am_cpu = argmax(&cpu_sess.logits);
        eprintln!(
            "[dory2_fitq {kv_mode:?}] prefill(12t): cos={pf_cos:.8} rel={pf_rel:.3e} max_abs={pf_abs:.3e} argmax vk={pf_am_vk} cpu={pf_am_cpu}"
        );
        assert!(
            pf_cos > 0.9999,
            "dory2 FITQ prefill mismatch mode={kv_mode:?}: cos={pf_cos:.8} rel={pf_rel:.3e} max_abs={pf_abs:.3e}"
        );
        assert_eq!(pf_am_vk, pf_am_cpu, "dory2 FITQ prefill argmax mismatch mode={kv_mode:?}");

        for (step, &t) in decode_toks.iter().enumerate() {
            cpu_sess.forward_token(t, true).unwrap();
            vk_sess.forward_token(t, true).unwrap();
            let (d_abs, d_rel, d_cos) = compare_vecs(&vk_sess.logits, &cpu_sess.logits);
            let d_am_vk = argmax(&vk_sess.logits);
            let d_am_cpu = argmax(&cpu_sess.logits);
            eprintln!(
                "[dory2_fitq {kv_mode:?}] decode({step}): cos={d_cos:.8} rel={d_rel:.3e} max_abs={d_abs:.3e} argmax vk={d_am_vk} cpu={d_am_cpu}"
            );
            assert!(
                d_cos > 0.9999,
                "dory2 FITQ decode step {step} mismatch mode={kv_mode:?}: cos={d_cos:.8} rel={d_rel:.3e} max_abs={d_abs:.3e}"
            );
            assert_eq!(
                d_am_vk, d_am_cpu,
                "dory2 FITQ decode step {step} argmax mismatch mode={kv_mode:?}"
            );
        }
    }
}
