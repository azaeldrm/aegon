use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::json::parse_json;
use aegon_core::quant::{
    q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32_mse,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::dory2::{Dory2CpuModel, Dory2CpuSession};
use aegon_cpu::test_ref::{RefKeyBuilder, get_or_compute};

const TINY_FIXTURE: &str = include_str!("dory2_tiny_ref.txt");
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
enum TinyWeightFmt {
    F32,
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
        TinyWeightFmt::F32 => {
            writer
                .add_tensor(name, DType::F32, &[rows as u64, cols as u64], &f32_slice_bytes(data))
                .unwrap();
        }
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
        "aegon_dory2_tiny_{}_{seq}.aegon",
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

struct ParsedFixture {
    prompt: Vec<u32>,
    last_loop_prompt: Vec<u32>,
    last_loop_split: Vec<usize>,
    per_loop: BTreeMap<usize, Vec<f32>>,
    last_loop_step: BTreeMap<usize, Vec<f32>>,
    last_loop_batch: BTreeMap<usize, Vec<f32>>,
    last_loop_split_logits: BTreeMap<usize, Vec<f32>>,
    logits_pos: BTreeMap<(String, usize, usize), Vec<f32>>,
    taps: BTreeMap<(usize, usize, usize), Vec<f32>>,
    taps_ll_batch: BTreeMap<(usize, usize, usize), Vec<f32>>,
}

fn load_fixture() -> ParsedFixture {
    let mut prompt = Vec::new();
    let mut last_loop_prompt = Vec::new();
    let mut last_loop_split = Vec::new();
    let mut per_loop = BTreeMap::new();
    let mut last_loop_step = BTreeMap::new();
    let mut last_loop_batch = BTreeMap::new();
    let mut last_loop_split_logits = BTreeMap::new();
    let mut logits_pos = BTreeMap::new();
    let mut taps = BTreeMap::new();
    let mut taps_ll_batch = BTreeMap::new();

    for line in TINY_FIXTURE.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "prompt" => {
                prompt = parts[1..].iter().map(|s| s.parse::<u32>().unwrap()).collect();
            }
            "last_loop_prompt" => {
                last_loop_prompt = parts[1..].iter().map(|s| s.parse::<u32>().unwrap()).collect();
            }
            "last_loop_split" => {
                last_loop_split = parts[1..].iter().map(|s| s.parse::<usize>().unwrap()).collect();
            }
            "logits" => {
                let kind = parts[1];
                let k: usize = parts[2].parse().unwrap();
                let vals: Vec<f32> = parts[3..].iter().map(|s| s.parse::<f32>().unwrap()).collect();
                match kind {
                    "per_loop" => {
                        per_loop.insert(k, vals);
                    }
                    "last_loop_step" => {
                        last_loop_step.insert(k, vals);
                    }
                    "last_loop_batch" => {
                        last_loop_batch.insert(k, vals);
                    }
                    "last_loop_split" => {
                        last_loop_split_logits.insert(k, vals);
                    }
                    other => panic!("unknown logits kind '{other}'"),
                }
            }
            "logits_pos" => {
                let kind = parts[1].to_string();
                let k: usize = parts[2].parse().unwrap();
                let pos: usize = parts[3].parse().unwrap();
                let vals: Vec<f32> = parts[4..].iter().map(|s| s.parse::<f32>().unwrap()).collect();
                logits_pos.insert((kind, k, pos), vals);
            }
            "tap" => {
                let k_total: usize = parts[1].parse().unwrap();
                let layer: usize = parts[2].parse().unwrap();
                let k_idx: usize = parts[3].parse().unwrap();
                let vals: Vec<f32> = parts[4..].iter().map(|s| s.parse::<f32>().unwrap()).collect();
                taps.insert((k_total, layer, k_idx), vals);
            }
            "tap_ll_batch" => {
                let k_total: usize = parts[1].parse().unwrap();
                let layer: usize = parts[2].parse().unwrap();
                let k_idx: usize = parts[3].parse().unwrap();
                let vals: Vec<f32> = parts[4..].iter().map(|s| s.parse::<f32>().unwrap()).collect();
                taps_ll_batch.insert((k_total, layer, k_idx), vals);
            }
            other => panic!("unexpected fixture tag '{other}'"),
        }
    }
    ParsedFixture {
        prompt,
        last_loop_prompt,
        last_loop_split,
        per_loop,
        last_loop_step,
        last_loop_batch,
        last_loop_split_logits,
        logits_pos,
        taps,
        taps_ll_batch,
    }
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
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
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

fn argmax(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}

#[test]
fn tiny_model_matches_pytorch_ref_all_k_and_kv_modes() {
    let fixture = load_fixture();
    let pack = build_tiny_pack(TinyWeightFmt::F32);
    let model = Arc::new(Dory2CpuModel::load(WeightSource::open(&pack.path).unwrap()).unwrap());

    for loops in 1..=4 {
        let mut s_per =
            Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, loops, Dory2KvMode::PerLoop)
                .unwrap();
        s_per.prefill_tokens(&fixture.prompt).unwrap();
        let exp_per = &fixture.per_loop[&loops];
        let (max_abs, rel, cos) = compare_vecs(&s_per.logits, exp_per);
        assert!(
            max_abs < 1e-4 && rel < 1e-4,
            "PerLoop K={loops}: max_abs={max_abs:.3e} rel={rel:.3e} cos={cos:.7}"
        );
        assert_eq!(argmax(&s_per.logits), argmax(exp_per));

        let mut s_ll_step =
            Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, loops, Dory2KvMode::LastLoop)
                .unwrap();
        for (i, &tok) in fixture.prompt.iter().enumerate() {
            s_ll_step
                .forward_token(tok, i + 1 == fixture.prompt.len())
                .unwrap();
        }
        let exp_ll_step = &fixture.last_loop_step[&loops];
        let (max_abs, rel, cos) = compare_vecs(&s_ll_step.logits, exp_ll_step);
        assert!(
            max_abs < 1e-4 && rel < 1e-4,
            "LastLoop step K={loops}: max_abs={max_abs:.3e} rel={rel:.3e} cos={cos:.7}"
        );
        assert_eq!(argmax(&s_ll_step.logits), argmax(exp_ll_step));
    }

    let (ll_diff, _, _) = compare_vecs(&fixture.last_loop_step[&2], &fixture.per_loop[&2]);
    assert!(ll_diff > 1e-3, "expected LastLoop to differ from PerLoop at K=2 (diff={ll_diff})");

    for loops in 2..=4 {
        let mut s_batch =
            Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, loops, Dory2KvMode::LastLoop)
                .unwrap();
        s_batch.prefill_tokens(&fixture.last_loop_prompt).unwrap();
        let exp_batch = &fixture.last_loop_batch[&loops];
        let (max_abs, rel, cos) = compare_vecs(&s_batch.logits, exp_batch);
        assert!(
            max_abs < 1e-4 && rel < 1e-4,
            "LastLoop batched K={loops}: max_abs={max_abs:.3e} rel={rel:.3e} cos={cos:.7}"
        );
        assert_eq!(argmax(&s_batch.logits), argmax(exp_batch));

        let mut s_split =
            Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, loops, Dory2KvMode::LastLoop)
                .unwrap();
        let mut off = 0usize;
        for &sz in &fixture.last_loop_split {
            s_split
                .prefill_tokens(&fixture.last_loop_prompt[off..off + sz])
                .unwrap();
            off += sz;
        }
        assert_eq!(off, fixture.last_loop_prompt.len());
        let exp_split = &fixture.last_loop_split_logits[&loops];
        let (max_abs, rel, cos) = compare_vecs(&s_split.logits, exp_split);
        assert!(
            max_abs < 1e-4 && rel < 1e-4,
            "LastLoop split {:?} K={loops}: max_abs={max_abs:.3e} rel={rel:.3e} cos={cos:.7}",
            fixture.last_loop_split
        );
        assert_eq!(argmax(&s_split.logits), argmax(exp_split));

        let mut s_step9 =
            Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, loops, Dory2KvMode::LastLoop)
                .unwrap();
        for (i, &tok) in fixture.last_loop_prompt.iter().enumerate() {
            s_step9
                .forward_token(tok, i + 1 == fixture.last_loop_prompt.len())
                .unwrap();
        }
        let mut s_split333 =
            Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, loops, Dory2KvMode::LastLoop)
                .unwrap();
        for chunk in fixture.last_loop_prompt.chunks(3) {
            s_split333.prefill_tokens(chunk).unwrap();
        }

        let (d_bs, _, _) = compare_vecs(&s_batch.logits, &s_split.logits);
        let (d_bt, _, _) = compare_vecs(&s_batch.logits, &s_step9.logits);
        let (d_st, _, _) = compare_vecs(&s_split.logits, &s_step9.logits);
        let (d_b3, _, _) = compare_vecs(&s_batch.logits, &s_split333.logits);
        let (d_s3, _, _) = compare_vecs(&s_split.logits, &s_split333.logits);
        assert!(
            d_bs > 1e-4 && d_bt > 1e-4 && d_st > 1e-4 && d_b3 > 1e-4 && d_s3 > 1e-4,
            "LastLoop K={loops}: expected distinct splits to differ (bs={d_bs:.3e} bt={d_bt:.3e} st={d_st:.3e} b3={d_b3:.3e} s3={d_s3:.3e})"
        );
    }

    let vocab = model.cfg.vocab_size;
    let mut all_sess =
        Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, 2, Dory2KvMode::PerLoop).unwrap();
    let all_logits = all_sess.prefill_tokens_all_logits(&fixture.prompt).unwrap();
    assert_eq!(all_logits.len(), fixture.prompt.len() * vocab);
    let (pos2_max, pos2_rel, _) = compare_vecs(
        &all_logits[2 * vocab..3 * vocab],
        &fixture.logits_pos[&("per_loop".to_string(), 2, 2)],
    );
    assert!(pos2_max < 1e-4 && pos2_rel < 1e-4, "pos2 mismatch: {pos2_max:.3e} {pos2_rel:.3e}");
    assert_eq!(&all_logits[(fixture.prompt.len() - 1) * vocab..], all_sess.logits.as_slice());

    let mut all_ll =
        Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, 2, Dory2KvMode::LastLoop).unwrap();
    let all_ll_logits = all_ll
        .prefill_tokens_all_logits(&fixture.last_loop_prompt)
        .unwrap();
    assert_eq!(all_ll_logits.len(), fixture.last_loop_prompt.len() * vocab);
    let (pos4_max, pos4_rel, _) = compare_vecs(
        &all_ll_logits[4 * vocab..5 * vocab],
        &fixture.logits_pos[&("last_loop_batch".to_string(), 2, 4)],
    );
    assert!(
        pos4_max < 1e-4 && pos4_rel < 1e-4,
        "LastLoop pos4 mismatch: {pos4_max:.3e} {pos4_rel:.3e}"
    );
    assert_eq!(
        &all_ll_logits[(fixture.last_loop_prompt.len() - 1) * vocab..],
        all_ll.logits.as_slice()
    );

    let mut tap_sess =
        Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, 2, Dory2KvMode::PerLoop).unwrap();
    let mut recorded: BTreeMap<(usize, usize), Vec<f32>> = BTreeMap::new();
    let mut cb = |layer: usize, k: usize, h: &[f32]| {
        recorded.insert((layer, k), h[..16].to_vec());
    };
    tap_sess
        .prefill_tokens_with_taps(&fixture.prompt, Some(&mut cb))
        .unwrap();
    assert_eq!(recorded.len(), model.cfg.virtual_layers(2));
    for (&(k_total, layer, k_idx), expected) in &fixture.taps {
        assert_eq!(k_total, 2);
        let got = &recorded[&(layer, k_idx)];
        let (max_abs, rel, _) = compare_vecs(got, expected);
        assert!(
            max_abs < 1e-4 && rel < 1e-4,
            "tap ({layer}, {k_idx}): max_abs={max_abs:.3e} rel={rel:.3e}"
        );
    }

    let mut tap_ll =
        Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, 2, Dory2KvMode::LastLoop).unwrap();
    let mut rec_ll: BTreeMap<(usize, usize), Vec<f32>> = BTreeMap::new();
    let mut cb_ll = |layer: usize, k: usize, h: &[f32]| {
        rec_ll.insert((layer, k), h[..16].to_vec());
    };
    tap_ll
        .prefill_tokens_with_taps(&fixture.last_loop_prompt, Some(&mut cb_ll))
        .unwrap();
    assert_eq!(rec_ll.len(), model.cfg.virtual_layers(2));
    for (&(k_total, layer, k_idx), expected) in &fixture.taps_ll_batch {
        assert_eq!(k_total, 2);
        let got = &rec_ll[&(layer, k_idx)];
        let (max_abs, rel, _) = compare_vecs(got, expected);
        assert!(
            max_abs < 1e-4 && rel < 1e-4,
            "LastLoop batch tap ({layer}, {k_idx}): max_abs={max_abs:.3e} rel={rel:.3e}"
        );
    }
}

#[test]
fn tiny_model_bf16_and_q4_packs_match_f32_closely() {
    let fixture = load_fixture();
    for (fmt, min_cos) in [(TinyWeightFmt::Bf16, 0.999), (TinyWeightFmt::Q4G32, 0.95)] {
        let pack = build_tiny_pack(fmt);
        let model = Arc::new(Dory2CpuModel::load(WeightSource::open(&pack.path).unwrap()).unwrap());
        for loops in 1..=4 {
            let mut session =
                Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, loops, Dory2KvMode::PerLoop)
                    .unwrap();
            session.prefill_tokens(&fixture.prompt).unwrap();
            let expected = &fixture.per_loop[&loops];
            let (max_abs, rel, cos) = compare_vecs(&session.logits, expected);
            assert!(
                cos > min_cos,
                "fmt K={loops}: cos={cos:.6} <= {min_cos} (max_abs={max_abs:.3e} rel={rel:.3e})"
            );
        }
    }
}

#[test]
fn tiny_model_split_prefill_is_bit_exact() {
    let fixture = load_fixture();
    let f32_splits: &[&[usize]] = &[&[6], &[1, 1, 1, 1, 1, 1], &[2, 4], &[3, 1, 2], &[5, 1]];
    let quant_splits: &[&[usize]] = &[&[6], &[2, 4], &[1, 1, 1, 1, 1, 1]];

    for fmt in [TinyWeightFmt::F32, TinyWeightFmt::Bf16, TinyWeightFmt::Q4G32] {
        let pack = build_tiny_pack(fmt);
        let model = Arc::new(Dory2CpuModel::load(WeightSource::open(&pack.path).unwrap()).unwrap());
        let (loop_list, splits): (&[usize], &[&[usize]]) = if fmt == TinyWeightFmt::F32 {
            (&[1, 2, 3], f32_splits)
        } else {
            (&[2], quant_splits)
        };
        for &loops in loop_list {
            let mut ref_sess = Dory2CpuSession::with_options(
                Arc::clone(&model),
                32,
                2,
                loops,
                Dory2KvMode::PerLoop,
            )
            .unwrap();
            for (i, &tok) in fixture.prompt.iter().enumerate() {
                ref_sess
                    .forward_token(tok, i + 1 == fixture.prompt.len())
                    .unwrap();
            }
            let ref_bits: Vec<u32> = ref_sess.logits.iter().map(|x| x.to_bits()).collect();

            for &split in splits {
                let mut sess = Dory2CpuSession::with_options(
                    Arc::clone(&model),
                    32,
                    2,
                    loops,
                    Dory2KvMode::PerLoop,
                )
                .unwrap();
                let mut off = 0usize;
                for &len in split {
                    sess.prefill_tokens(&fixture.prompt[off..off + len]).unwrap();
                    off += len;
                }
                assert_eq!(off, fixture.prompt.len());
                assert_eq!(sess.pos, fixture.prompt.len());
                let got_bits: Vec<u32> = sess.logits.iter().map(|x| x.to_bits()).collect();
                assert_eq!(
                    got_bits, ref_bits,
                    "PerLoop split {split:?} K={loops} differed from token-by-token"
                );
            }
        }
        if fmt == TinyWeightFmt::F32 {
            let mut ref_k1 = Dory2CpuSession::with_options(
                Arc::clone(&model),
                32,
                2,
                1,
                Dory2KvMode::LastLoop,
            )
            .unwrap();
            ref_k1.prefill_tokens(&fixture.prompt).unwrap();
            let ref_k1_bits: Vec<u32> = ref_k1.logits.iter().map(|x| x.to_bits()).collect();
            let mut split_k1 = Dory2CpuSession::with_options(
                Arc::clone(&model),
                32,
                2,
                1,
                Dory2KvMode::LastLoop,
            )
            .unwrap();
            split_k1.prefill_tokens(&fixture.prompt[..2]).unwrap();
            split_k1.prefill_tokens(&fixture.prompt[2..]).unwrap();
            assert_eq!(
                split_k1.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_k1_bits
            );
        }
    }
}

#[test]
fn tiny_model_multi_turn_snapshot_restore_reset_and_truncate() {
    let fixture = load_fixture();
    let pack = build_tiny_pack(TinyWeightFmt::F32);
    let model = Arc::new(Dory2CpuModel::load(WeightSource::open(&pack.path).unwrap()).unwrap());

    let mut s1 =
        Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, 2, Dory2KvMode::PerLoop).unwrap();
    s1.prefill_tokens(&fixture.prompt).unwrap();
    let first_logits_bits: Vec<u32> = s1.logits.iter().map(|x| x.to_bits()).collect();

    let snap = s1.snapshot();
    assert_eq!(snap.pos(), fixture.prompt.len());
    assert_eq!(snap.loops(), 2);
    assert_eq!(snap.kv_mode(), Dory2KvMode::PerLoop);

    assert!(s1.truncate(fixture.prompt.len()).is_ok());
    let trunc_err = s1.truncate(fixture.prompt.len() - 1).unwrap_err();
    assert!(
        trunc_err.contains("snapshot") && trunc_err.contains("recurrent"),
        "unexpected truncate err: {trunc_err}"
    );
    assert!(s1.truncate(0).is_err());
    assert!(s1.truncate(fixture.prompt.len() + 1).is_err());

    let mut gen1 = Vec::new();
    for _ in 0..3 {
        let next = argmax(&s1.logits) as u32;
        gen1.push(next);
        s1.forward_token(next, true).unwrap();
    }
    let turn2 = [19u32, 104, 3];
    s1.prefill_tokens(&turn2).unwrap();
    let multi_turn_bits: Vec<u32> = s1.logits.iter().map(|x| x.to_bits()).collect();

    let mut full_seq = fixture.prompt.clone();
    full_seq.extend_from_slice(&gen1);
    full_seq.extend_from_slice(&turn2);
    let mut s_fresh =
        Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, 2, Dory2KvMode::PerLoop).unwrap();
    s_fresh.prefill_tokens(&full_seq).unwrap();
    let fresh_bits: Vec<u32> = s_fresh.logits.iter().map(|x| x.to_bits()).collect();
    assert_eq!(multi_turn_bits, fresh_bits);

    s1.restore(&snap).unwrap();
    assert_eq!(s1.pos, fixture.prompt.len());
    assert_eq!(
        s1.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        first_logits_bits
    );
    for &t in &gen1 {
        s1.forward_token(t, true).unwrap();
    }
    s1.prefill_tokens(&turn2).unwrap();
    assert_eq!(
        s1.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        multi_turn_bits
    );

    s1.reset();
    assert_eq!(s1.pos, 0);
    let (conv, s_mat) = s1.gdp_state(0, 0).unwrap();
    assert!(conv.iter().all(|&x| x == 0.0));
    assert!(s_mat.iter().all(|&x| x == 0.0));
    s1.prefill_tokens(&fixture.prompt).unwrap();
    assert_eq!(
        s1.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        first_logits_bits
    );

    let mut s_other =
        Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, 3, Dory2KvMode::PerLoop).unwrap();
    assert!(s_other.restore(&snap).is_err());
    let mut s_other_kv =
        Dory2CpuSession::with_options(Arc::clone(&model), 32, 2, 2, Dory2KvMode::LastLoop).unwrap();
    assert!(s_other_kv.restore(&snap).is_err());
}

#[test]
fn tiny_model_loops_errors_and_state_bounds() {
    let pack = build_tiny_pack(TinyWeightFmt::F32);
    let model = Arc::new(Dory2CpuModel::load(WeightSource::open(&pack.path).unwrap()).unwrap());
    let cfg = &model.cfg;

    assert!(Dory2CpuSession::with_options(Arc::clone(&model), 0, 1, 2, Dory2KvMode::PerLoop).is_err());
    assert!(Dory2CpuSession::with_options(Arc::clone(&model), 16, 1, 0, Dory2KvMode::PerLoop).is_err());
    assert!(Dory2CpuSession::with_options(Arc::clone(&model), 16, 1, 5, Dory2KvMode::PerLoop).is_err());

    let mut session = Dory2CpuSession::new(Arc::clone(&model), 16, 1);
    assert_eq!(session.loops(), cfg.default_loops);
    assert_eq!(session.kv_mode(), Dory2KvMode::PerLoop);
    assert!(session.set_loops(0).is_err());
    assert!(session.set_loops(5).is_err());
    session.set_loops(3).unwrap();
    assert_eq!(session.loops(), 3);
    assert_eq!(session.virtual_layer_count(), cfg.virtual_layers(3));

    session.forward_token(7, false).unwrap();
    assert_eq!(session.pos, 1);
    assert!(session.set_loops(3).is_ok());
    assert!(session.set_loops(2).is_err());
    assert!(session.set_kv_mode(Dory2KvMode::LastLoop).is_err());

    session.reset();
    session.set_loops(2).unwrap();
    session.set_kv_mode(Dory2KvMode::PerLoop).unwrap();
    session.prefill_tokens(&[7, 42]).unwrap();

    for loops in 1..=4 {
        for kv_mode in [Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
            let mut s =
                Dory2CpuSession::with_options(Arc::clone(&model), 16, 1, loops, kv_mode).unwrap();
            assert_eq!(s.virtual_layer_count(), cfg.virtual_layers(loops));
            s.prefill_tokens(&[7, 42]).unwrap();

            for l in 0..cfg.num_layers() {
                let k_count = if cfg.region(l) == Dory2Region::Recurrent {
                    loops
                } else {
                    1
                };
                for k in 0..k_count {
                    match cfg.layer_kinds[l] {
                        Dory2LayerKind::Gdp => {
                            let (conv, smat) = s.gdp_state(l, k).unwrap();
                            assert_eq!(conv.len(), cfg.conv_state_len());
                            assert_eq!(smat.len(), cfg.gdp_state_len());
                            assert!(s.kv_state(l, k).is_err());
                        }
                        Dory2LayerKind::Attention => {
                            let (kv_k, kv_v) = s.kv_state(l, k).unwrap();
                            let exp = s.pos * cfg.num_key_value_heads * cfg.head_dim;
                            assert_eq!(kv_k.len(), exp);
                            assert_eq!(kv_v.len(), exp);
                            assert!(s.gdp_state(l, k).is_err());
                        }
                        Dory2LayerKind::Mlp => {
                            assert!(s.gdp_state(l, k).is_err());
                            assert!(s.kv_state(l, k).is_err());
                        }
                    }
                }
            }

            if loops >= 2 {
                let (k0, v0) = s.kv_state(5, 0).unwrap();
                let (k1, v1) = s.kv_state(5, 1).unwrap();
                if kv_mode == Dory2KvMode::LastLoop {
                    assert_eq!(k0, k1);
                    assert_eq!(v0, v1);
                } else {
                    assert_ne!(k0, k1);
                }
            }

            assert!(s.gdp_state(cfg.num_layers(), 0).is_err());
            assert!(s.gdp_state(0, 1).is_err());
            assert!(s.gdp_state(3, loops).is_err());
            assert!(s.gdp_state(8, 1).is_err());
            assert!(s.kv_state(1, 1).is_err());
            assert!(s.kv_state(5, loops).is_err());
            assert!(s.kv_state(9, 1).is_err());
        }
    }
}

fn greedy_and_top10(
    model: &Arc<Dory2CpuModel>,
    prompt: &[u32],
    loops: usize,
    max_tokens: usize,
    top_ids: &[usize],
    num_threads: usize,
) -> (Vec<f32>, Vec<u32>) {
    let mut sess =
        Dory2CpuSession::with_options(Arc::clone(model), prompt.len() + max_tokens + 8, num_threads, loops, Dory2KvMode::PerLoop)
            .unwrap();
    sess.prefill_tokens(prompt).unwrap();
    let tracked: Vec<f32> = top_ids.iter().map(|&id| sess.logits[id]).collect();
    let mut generated = Vec::new();
    for _ in 0..max_tokens {
        let tok = argmax(&sess.logits) as u32;
        generated.push(tok);
        if model.cfg.eos_token_ids.contains(&tok) {
            break;
        }
        sess.forward_token(tok, true).unwrap();
    }
    (tracked, generated)
}

fn run_real_pack_check(pack_path: &Path, ref_json_path: &Path, is_bf16: bool) {
    let ref_bytes = std::fs::read(ref_json_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", ref_json_path.display()));
    let root = parse_json(&ref_bytes).unwrap();
    let greedy = root.get("greedy").unwrap();

    let model = Arc::new(Dory2CpuModel::load(WeightSource::open(pack_path).unwrap()).unwrap());
    let num_threads = std::env::var("AEGON_DORY2_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(12)
        .min(12);

    for prompt_name in ["capital", "math"] {
        for loops in 1..=4 {
            let entry_key = format!("{prompt_name}/K{loops}");
            let entry = greedy.get(&entry_key).unwrap();
            let prompt: Vec<u32> = entry
                .get("prompt")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let ref_tokens: Vec<u32> = entry
                .get("tokens")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let top_ids: Vec<usize> = entry
                .get("top_ids")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let ref_top_logits: Vec<f32> = entry
                .get("top_logits")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();

            let mut kb = RefKeyBuilder::new("dory2_real_pack_check_v1");
            kb.field_path("pack", pack_path)
                .field_str("entry", &entry_key)
                .field_u32_slice("prompt", &prompt);
            let cache_key = kb.finish();

            let (got_top, got_tokens) = get_or_compute(
                "dory2_cpu_real",
                &cache_key,
                |(top, toks): &(Vec<f32>, Vec<u32>), w| {
                    w.write_f32_slice(top);
                    w.write_u32_slice(toks);
                },
                |r| {
                    let top = r.read_f32_vec()?;
                    let toks = r.read_u32_vec()?;
                    Some((top, toks))
                },
                || greedy_and_top10(&model, &prompt, loops, 32, &top_ids, num_threads),
            );

            let (max_abs, rel, cos) = compare_vecs(&got_top, &ref_top_logits);
            let decoded = model.tokenizer.decode(&got_tokens);
            let exact_tok = got_tokens == ref_tokens;
            println!(
                "[dory2-real {}] {entry_key}: top10_rel={rel:.6e} max_abs={max_abs:.6e} cos={cos:.7} exact_tokens={exact_tok} got={got_tokens:?} ref={ref_tokens:?} text={decoded:?}",
                if is_bf16 { "bf16" } else { "q4" }
            );
            if is_bf16 {
                assert!(
                    rel < 5e-3,
                    "BF16 {entry_key}: top-10 relative error {rel:.3e} >= 5e-3"
                );
                assert_eq!(got_tokens, ref_tokens, "BF16 {entry_key}: greedy tokens mismatch");
            } else {
                let expected_substr = if prompt_name == "capital" { "Paris" } else { "391" };
                assert!(
                    decoded.contains(expected_substr),
                    "Q4 {entry_key}: expected '{expected_substr}' in {decoded:?}"
                );
            }
        }
    }
}

#[test]
fn real_pack_matches_ref_when_present() {
    let Ok(ref_json_str) = std::env::var("AEGON_DORY2_REF_JSON") else {
        return;
    };
    let ref_json = PathBuf::from(ref_json_str);
    if !ref_json.is_file() {
        return;
    }
    if let Ok(bf16_str) = std::env::var("AEGON_DORY2_BF16_PACK") {
        let p = PathBuf::from(bf16_str);
        if p.is_file() {
            run_real_pack_check(&p, &ref_json, true);
        }
    }
    if let Ok(q4_str) = std::env::var("AEGON_DORY2_Q4_PACK") {
        let p = PathBuf::from(q4_str);
        if p.is_file() {
            run_real_pack_check(&p, &ref_json, false);
        }
    }
}
