use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use aegon::{
    AegonBackend, AegonEngine, AegonEngineOpts, AegonModel, AegonSession, AegonSessionOpts,
    AegonSpecStats, AegonSpeculativeMode, AegonStats, AegonStatus, aegon_decode_step,
    aegon_engine_create, aegon_engine_destroy, aegon_generate, aegon_last_error, aegon_model_free,
    aegon_model_load, aegon_model_max_context, aegon_prefill, aegon_session_create,
    aegon_session_destroy, aegon_session_get_loops, aegon_session_get_spec_stats,
    aegon_session_get_stats, aegon_session_max_context, aegon_session_reset,
    aegon_session_set_draft_model, aegon_session_set_loops,
};
use aegon_core::config::Qwen35Config;
use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::mem_guard::{ScopedMemAvailableOverride, ScopedVkUmaOverride};
use aegon_core::quant::{
    q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
    quantize_row_packed_q4_g32_mse,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::dory2::{Dory2CpuModel, Dory2CpuSession};
use aegon_hexagon::dory2_dsp::dory2_max_hexagon_ctx;
use aegon_hexagon::{hex_kv_format_from_env, rpcmem_alloc_count};
use aegon_vulkan::{planned_dory2_vulkan_bytes, vk_alloc_count};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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

fn f32_slice_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn add_q4_matrix(
    writer: &mut AegonWriter,
    name: &str,
    data: &[f32],
    rows: usize,
    cols: usize,
    row_packed_q4: bool,
) {
    assert_eq!(data.len(), rows * cols);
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

fn minimal_tokenizer_bytes(vocab_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"AEGTOK1\0");
    out.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&11u32.to_le_bytes());
    for i in 0..256u32 {
        out.extend_from_slice(&i.min((vocab_size.saturating_sub(1)) as u32).to_le_bytes());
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

fn tiny_dory2_config() -> Dory2Config {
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
        adapter_rank: 256,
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

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn build_tiny_dory2_pack(lm_head_override: Option<&[f32]>) -> TempFile {
    let cfg = tiny_dory2_config();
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
        "aegon_dory2_abi_{}_{seq}.aegon",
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
    add_q4_matrix(&mut writer, "token_embd.weight", &emb, cfg.vocab_size, hs, true);
    let lm_default = gen_vec("lm_head.weight", cfg.vocab_size * hs, lin_scale(hs, 0.6), 0.0);
    let lm = lm_head_override.unwrap_or(&lm_default);
    add_q4_matrix(&mut writer, "output.weight", lm, cfg.vocab_size, hs, false);
    let norm_f = gen_vec("model.norm_f.weight", hs, 0.1, 1.0);
    writer
        .add_tensor("output_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&norm_f))
        .unwrap();

    let entry_norm = gen_vec("model.loop_seam.entry_norm.weight", hs, 0.1, 1.0);
    writer
        .add_tensor(
            "loop.entry_norm.weight",
            DType::F32,
            &[hs as u64],
            &f32_slice_bytes(&entry_norm),
        )
        .unwrap();
    let base_alpha_raw = gen_vec("model.state_update.base_alpha_raw", hs, 0.4, -0.3);
    let base_alpha: Vec<f32> = base_alpha_raw.into_iter().map(softplus_f32).collect();
    writer
        .add_tensor(
            "loop.base_alpha",
            DType::F32,
            &[hs as u64],
            &f32_slice_bytes(&base_alpha),
        )
        .unwrap();

    for (dst, src, zero_k0) in [
        ("loop.entry_gamma", "model.loop_seam.entry_gamma", true),
        ("loop.entry_beta", "model.loop_seam.entry_beta", true),
        ("loop.input_mix", "model.loop_seam.input_mix", true),
        ("loop.exit_gate", "model.loop_seam.exit_gate", false),
    ] {
        let tbl = make_table_rec(src, hs, zero_k0);
        writer
            .add_tensor(
                dst,
                DType::F32,
                &[cond_rows as u64, hs as u64],
                &f32_slice_bytes(&tbl),
            )
            .unwrap();
    }

    let sp_w = gen_vec("model.state_update.proj.weight", hs * hs, lin_scale(hs, 0.6), 0.0);
    add_q4_matrix(&mut writer, "loop.state_proj.weight", &sp_w, hs, hs, false);
    let sp_b = gen_vec("model.state_update.proj.bias", hs, 0.05, 0.0);
    writer
        .add_tensor(
            "loop.state_proj.bias",
            DType::F32,
            &[hs as u64],
            &f32_slice_bytes(&sp_b),
        )
        .unwrap();

    for l in 0..cfg.num_layers() {
        let hp = format!("model.layers.{l}");
        let ap = format!("blk.{l}");
        let norm = gen_vec(&format!("{hp}.norm.weight"), hs, 0.1, 1.0);
        writer
            .add_tensor(
                &format!("{ap}.norm.weight"),
                DType::F32,
                &[hs as u64],
                &f32_slice_bytes(&norm),
            )
            .unwrap();

        match cfg.region(l) {
            Dory2Region::Input => {}
            Dory2Region::Recurrent => {
                let down = gen_vec(
                    &format!("{hp}.loop_conditioning.down_proj.weight"),
                    rank * hs,
                    lin_scale(hs, 0.4),
                    0.0,
                );
                let up = gen_vec(
                    &format!("{hp}.loop_conditioning.up_proj.weight"),
                    hs * rank,
                    lin_scale(rank, 0.4),
                    0.0,
                );
                add_q4_matrix(&mut writer, &format!("{ap}.loop_down.weight"), &down, rank, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.loop_up.weight"), &up, hs, rank, false);
                for (dst, head) in [
                    ("loop_gamma", "gamma_head"),
                    ("loop_beta", "beta_head"),
                    ("loop_gate", "gate_head"),
                ] {
                    let tbl = make_table_rec(&format!("{hp}.loop_conditioning.{head}"), hs, false);
                    writer
                        .add_tensor(
                            &format!("{ap}.{dst}"),
                            DType::F32,
                            &[cond_rows as u64, hs as u64],
                            &f32_slice_bytes(&tbl),
                        )
                        .unwrap();
                }
                let ag = make_table_rec(&format!("{hp}.loop_conditioning.adapter_gate"), rank, false);
                writer
                    .add_tensor(
                        &format!("{ap}.loop_adapter_gate"),
                        DType::F32,
                        &[cond_rows as u64, rank as u64],
                        &f32_slice_bytes(&ag),
                    )
                    .unwrap();
            }
            Dory2Region::Output => {
                let down = gen_vec(
                    &format!("{hp}.loop_conditioning.down_proj.weight"),
                    rank * hs,
                    lin_scale(hs, 0.4),
                    0.0,
                );
                let up = gen_vec(
                    &format!("{hp}.loop_conditioning.up_proj.weight"),
                    hs * rank,
                    lin_scale(rank, 0.4),
                    0.0,
                );
                add_q4_matrix(&mut writer, &format!("{ap}.loop_down.weight"), &down, rank, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.loop_up.weight"), &up, hs, rank, false);
                for (dst, head) in [
                    ("loop_gamma", "gamma_head"),
                    ("loop_beta", "beta_head"),
                    ("loop_gate", "gate_head"),
                ] {
                    let tbl = make_table_out(&format!("{hp}.loop_conditioning.{head}"), hs);
                    writer
                        .add_tensor(
                            &format!("{ap}.{dst}"),
                            DType::F32,
                            &[cfg.max_loops as u64, hs as u64],
                            &f32_slice_bytes(&tbl),
                        )
                        .unwrap();
                }
                let ag = make_table_out(&format!("{hp}.loop_conditioning.adapter_gate"), rank);
                writer
                    .add_tensor(
                        &format!("{ap}.loop_adapter_gate"),
                        DType::F32,
                        &[cfg.max_loops as u64, rank as u64],
                        &f32_slice_bytes(&ag),
                    )
                    .unwrap();
            }
        }

        match cfg.layer_kinds[l] {
            Dory2LayerKind::Mlp => {
                let up = gen_vec(&format!("{hp}.mixer.up_proj.weight"), inter * hs, lin_scale(hs, 0.6), 0.0);
                let down = gen_vec(&format!("{hp}.mixer.down_proj.weight"), hs * inter, lin_scale(inter, 0.6), 0.0);
                add_q4_matrix(&mut writer, &format!("{ap}.ffn_up.weight"), &up, inter, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.ffn_down.weight"), &down, hs, inter, false);
            }
            Dory2LayerKind::Attention => {
                let q = gen_vec(&format!("{hp}.mixer.q_proj.weight"), nh * hd * hs, lin_scale(hs, 0.6), 0.0);
                let k = gen_vec(&format!("{hp}.mixer.k_proj.weight"), nk * hd * hs, lin_scale(hs, 0.6), 0.0);
                let v = gen_vec(&format!("{hp}.mixer.v_proj.weight"), nk * hd * hs, lin_scale(hs, 0.6), 0.0);
                let o = gen_vec(&format!("{hp}.mixer.o_proj.weight"), hs * nh * hd, lin_scale(nh * hd, 0.6), 0.0);
                add_q4_matrix(&mut writer, &format!("{ap}.attn_q.weight"), &q, nh * hd, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.attn_k.weight"), &k, nk * hd, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.attn_v.weight"), &v, nk * hd, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.attn_output.weight"), &o, hs, nh * hd, false);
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
                add_q4_matrix(
                    &mut writer,
                    &format!("{ap}.gdp_in.weight"),
                    &gdp_in,
                    cfg.gdp_in_rows(),
                    hs,
                    false,
                );
                let conv = gen_vec(&format!("{hp}.mixer.conv1d.weight"), conv_ch * kern, 0.35, 0.0);
                writer
                    .add_tensor(
                        &format!("{ap}.gdp_conv.weight"),
                        DType::F32,
                        &[conv_ch as u64, kern as u64],
                        &f32_slice_bytes(&conv),
                    )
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
                add_q4_matrix(&mut writer, &format!("{ap}.gdp_out.weight"), &gout, hs, vd, false);
            }
        }
    }

    writer.finish().unwrap();
    TempFile(path)
}

fn build_tiny_non_looped_pack() -> TempFile {
    let cfg = Qwen35Config {
        vocab_size: 64,
        hidden_size: 256,
        intermediate_size: 256,
        num_hidden_layers: 1,
        full_attention_interval: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: [0, 0, 0],
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: false,
        gated_attention: true,
        attention_scale: 1.0 / 64.0f32.sqrt(),
        conv_mix: None,
        moe: None,
    };
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_non_looped_abi_{}_{seq}.aegon",
        std::process::id()
    ));
    let mut writer = AegonWriter::create(
        &path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &minimal_tokenizer_bytes(cfg.vocab_size),
    )
    .unwrap();
    let hs = cfg.hidden_size;
    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    let emb = gen_vec("nl.emb", cfg.vocab_size * hs, 0.05, 0.0);
    let stride = q4_row_stride_bytes(hs);
    let mut emb_bytes = vec![0u8; cfg.vocab_size * stride];
    for r in 0..cfg.vocab_size {
        quantize_row_packed_q4_g32(
            &emb[r * hs..(r + 1) * hs],
            &mut emb_bytes[r * stride..(r + 1) * stride],
        );
    }
    writer
        .add_tensor("token_embd.weight", DType::Q4G32, &[cfg.vocab_size as u64, hs as u64], &emb_bytes)
        .unwrap();
    let out_w = gen_vec("nl.out", cfg.vocab_size * hs, 0.05, 0.0);
    add_q4_matrix(&mut writer, "output.weight", &out_w, cfg.vocab_size, hs, false);
    writer
        .add_tensor("output_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&vec![1.0f32; hs]))
        .unwrap();

    writer
        .add_tensor("blk.0.attn_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&vec![1.0f32; hs]))
        .unwrap();
    writer
        .add_tensor("blk.0.post_attention_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&vec![1.0f32; hs]))
        .unwrap();
    let aq = gen_vec("nl.q", q_rows * hs, 0.05, 0.0);
    let ak = gen_vec("nl.k", kv_dim * hs, 0.05, 0.0);
    let av = gen_vec("nl.v", kv_dim * hs, 0.05, 0.0);
    let ao = gen_vec("nl.o", hs * q_dim, 0.05, 0.0);
    let fg = gen_vec("nl.fg", cfg.intermediate_size * hs, 0.05, 0.0);
    let fu = gen_vec("nl.fu", cfg.intermediate_size * hs, 0.05, 0.0);
    let fd = gen_vec("nl.fd", hs * cfg.intermediate_size, 0.05, 0.0);
    add_q4_matrix(&mut writer, "blk.0.attn_q.weight", &aq, q_rows, hs, false);
    add_q4_matrix(&mut writer, "blk.0.attn_k.weight", &ak, kv_dim, hs, false);
    add_q4_matrix(&mut writer, "blk.0.attn_v.weight", &av, kv_dim, hs, false);
    add_q4_matrix(&mut writer, "blk.0.attn_output.weight", &ao, hs, q_dim, false);
    add_q4_matrix(&mut writer, "blk.0.ffn_gate.weight", &fg, cfg.intermediate_size, hs, false);
    add_q4_matrix(&mut writer, "blk.0.ffn_up.weight", &fu, cfg.intermediate_size, hs, false);
    add_q4_matrix(&mut writer, "blk.0.ffn_down.weight", &fd, hs, cfg.intermediate_size, false);
    writer.finish().unwrap();
    TempFile(path)
}

fn build_pack_stopping_at(stop_tok: usize, prompt_text: &str) -> TempFile {
    let base = build_tiny_dory2_pack(None);
    let weights = WeightSource::open(&base.0).unwrap();
    let model = Arc::new(Dory2CpuModel::load(weights).unwrap());
    let prompt_ids = model.tokenizer.encode(prompt_text, true);
    let mut sess = Dory2CpuSession::new(Arc::clone(&model), 128, 1);
    sess.prefill_tokens(&prompt_ids).unwrap();
    let h = sess.last_hidden().to_vec();
    let hs = model.cfg.hidden_size;
    let vocab = model.cfg.vocab_size;
    let mut lm = vec![0.0f32; vocab * hs];
    lm[stop_tok * hs..(stop_tok + 1) * hs].copy_from_slice(&h);
    build_tiny_dory2_pack(Some(&lm))
}

fn last_err() -> String {
    let p = unsafe { aegon_last_error() };
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

struct AbiHandle {
    engine: *mut AegonEngine,
    model: *mut AegonModel,
    session: *mut AegonSession,
}

impl AbiHandle {
    fn open(path: &Path, backend: AegonBackend, max_ctx: u32, spec_mode: AegonSpeculativeMode) -> Self {
        let eng_opts = AegonEngineOpts {
            backend,
            num_threads: 1,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: max_ctx,
            speculative_mode: spec_mode as u32,
        };
        let mut engine = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_engine_create(&eng_opts, &mut engine) },
            AegonStatus::Ok,
            "engine_create: {}",
            last_err()
        );
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let mut model = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) },
            AegonStatus::Ok,
            "model_load: {}",
            last_err()
        );
        let sess_opts = AegonSessionOpts {
            max_context_len: max_ctx,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 64,
            seed: 42,
            speculative_mode: spec_mode as u32,
        };
        let mut session = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_session_create(model, &sess_opts, &mut session) },
            AegonStatus::Ok,
            "session_create: {}",
            last_err()
        );
        Self { engine, model, session }
    }
}

impl Drop for AbiHandle {
    fn drop(&mut self) {
        unsafe {
            if !self.session.is_null() {
                aegon_session_destroy(self.session);
            }
            if !self.model.is_null() {
                aegon_model_free(self.model);
            }
            if !self.engine.is_null() {
                aegon_engine_destroy(self.engine);
            }
        }
    }
}

unsafe extern "C" fn collect_tokens_cb(
    token_id: i32,
    _piece: *const c_char,
    _len: usize,
    user_data: *mut c_void,
) -> c_int {
    let out = unsafe { &mut *(user_data as *mut Vec<i32>) };
    out.push(token_id);
    0
}

fn run_dory2_abi_contract_suite(backend: AegonBackend) {
    let pack = build_tiny_dory2_pack(None);
    let h = AbiHandle::open(&pack.0, backend, 256, AegonSpeculativeMode::Off);

    assert_eq!(unsafe { aegon_session_max_context(h.session) }, 256);

    let mut loops = 0u32;
    let mut max_loops = 0u32;
    assert_eq!(
        unsafe { aegon_session_get_loops(h.session, &mut loops, &mut max_loops) },
        AegonStatus::Ok
    );
    assert_eq!(loops, 2);
    assert_eq!(max_loops, 4);

    assert_eq!(
        unsafe { aegon_session_get_loops(std::ptr::null(), &mut loops, &mut max_loops) },
        AegonStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { aegon_session_set_loops(std::ptr::null_mut(), 2, 0) },
        AegonStatus::ErrInvalidArg
    );

    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 0, 0) },
        AegonStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 5, 0) },
        AegonStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 2, -1) },
        AegonStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 2, 2) },
        AegonStatus::ErrInvalidArg
    );

    for k in 1..=4u32 {
        for share in [0i32, 1i32] {
            assert_eq!(
                unsafe { aegon_session_set_loops(h.session, k, share) },
                AegonStatus::Ok,
                "set_loops(k={k}, share={share}): {}",
                last_err()
            );
            let mut got_k = 0u32;
            let mut got_max = 0u32;
            assert_eq!(
                unsafe { aegon_session_get_loops(h.session, &mut got_k, &mut got_max) },
                AegonStatus::Ok
            );
            assert_eq!(got_k, k);
            assert_eq!(got_max, 4);
        }
    }

    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 3, 0) },
        AegonStatus::Ok
    );
    let toks = [15i32, 22, 31, 44];
    assert_eq!(
        unsafe { aegon_prefill(h.session, toks.as_ptr(), toks.len()) },
        AegonStatus::Ok,
        "prefill: {}",
        last_err()
    );

    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 2, 0) },
        AegonStatus::ErrInvalidArg
    );
    let err = last_err();
    assert!(
        err.contains("reset"),
        "expected reset guidance in error, got: {err}"
    );
    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 3, 0) },
        AegonStatus::ErrInvalidArg
    );

    let mut stats = AegonStats {
        active_backend: AegonBackend::Auto,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
    };
    let mut step_tok = 0i32;
    assert_eq!(
        unsafe { aegon_decode_step(h.session, &mut step_tok) },
        AegonStatus::Ok,
        "decode_step: {}",
        last_err()
    );
    assert_eq!(
        unsafe { aegon_session_get_stats(h.session, &mut stats) },
        AegonStatus::Ok
    );
    assert_eq!(stats.active_backend, backend);
    assert_eq!(stats.prefill_tokens, toks.len() as u32);
    assert_eq!(stats.decode_tokens, 1);

    unsafe { aegon_session_reset(h.session) };
    let mut after_reset_k = 0u32;
    let mut after_reset_max = 0u32;
    assert_eq!(
        unsafe { aegon_session_get_loops(h.session, &mut after_reset_k, &mut after_reset_max) },
        AegonStatus::Ok
    );
    assert_eq!(after_reset_k, 3, "reset must preserve loop setting");
    assert_eq!(after_reset_max, 4);

    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 2, 0) },
        AegonStatus::Ok,
        "set_loops must succeed again after reset: {}",
        last_err()
    );

    let draft_dir = TempDir(std::env::temp_dir().join(format!(
        "aegon_dory2_fake_draft_{}_{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&draft_dir.0).unwrap();
    std::fs::write(draft_dir.0.join("config.json"), b"{}").unwrap();
    let c_draft = CString::new(draft_dir.0.to_str().unwrap()).unwrap();
    assert_eq!(
        unsafe { aegon_session_set_draft_model(h.session, c_draft.as_ptr()) },
        AegonStatus::ErrFormat
    );
    let draft_err = last_err();
    assert!(
        draft_err.contains("not supported"),
        "expected draft refusal message, got: {draft_err}"
    );

    let turn1 = [12i32, 20, 35, 48];
    let turn2 = [60i32, 72, 85];
    let mut combined = Vec::new();
    combined.extend_from_slice(&turn1);
    combined.extend_from_slice(&turn2);

    unsafe { aegon_session_reset(h.session) };
    assert_eq!(
        unsafe { aegon_prefill(h.session, turn1.as_ptr(), turn1.len()) },
        AegonStatus::Ok
    );
    assert_eq!(
        unsafe { aegon_prefill(h.session, turn2.as_ptr(), turn2.len()) },
        AegonStatus::Ok
    );
    let mut multi_out = Vec::new();
    for _ in 0..4 {
        let mut tok = 0i32;
        assert_eq!(unsafe { aegon_decode_step(h.session, &mut tok) }, AegonStatus::Ok);
        multi_out.push(tok);
    }

    unsafe { aegon_session_reset(h.session) };
    assert_eq!(
        unsafe { aegon_prefill(h.session, combined.as_ptr(), combined.len()) },
        AegonStatus::Ok
    );
    let mut fresh_out = Vec::new();
    for _ in 0..4 {
        let mut tok = 0i32;
        assert_eq!(unsafe { aegon_decode_step(h.session, &mut tok) }, AegonStatus::Ok);
        fresh_out.push(tok);
    }
    assert_eq!(multi_out, fresh_out, "multi-turn continuation must match fresh prefill");

    let spec_h = AbiHandle::open(&pack.0, backend, 256, AegonSpeculativeMode::On);
    let rep_prompt = "aaaa aaaa aaaa aaaa aaaa aaaa";
    let mut spec_tokens: Vec<i32> = Vec::new();
    assert_eq!(
        unsafe {
            aegon_generate(
                spec_h.session,
                rep_prompt.as_ptr().cast(),
                rep_prompt.len(),
                8,
                Some(collect_tokens_cb),
                (&mut spec_tokens as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok,
        "spec generate: {}",
        last_err()
    );
    let mut spec_stats = AegonSpecStats::default();
    assert_eq!(
        unsafe { aegon_session_get_spec_stats(spec_h.session, &mut spec_stats) },
        AegonStatus::Ok
    );
    assert_eq!(spec_stats.ngram_rounds, 0);
    assert_eq!(spec_stats.ngram_drafted, 0);
    assert_eq!(spec_stats.mtp_rounds, 0);
    assert!(spec_stats.plain_steps > 0 || spec_tokens.len() <= 1);

    unsafe { aegon_session_reset(h.session) };
    let mut plain_tokens: Vec<i32> = Vec::new();
    assert_eq!(
        unsafe {
            aegon_generate(
                h.session,
                rep_prompt.as_ptr().cast(),
                rep_prompt.len(),
                8,
                Some(collect_tokens_cb),
                (&mut plain_tokens as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok
    );
    assert_eq!(spec_tokens, plain_tokens);

    for stop_tok in [2usize, 11usize] {
        let prompt = "hello";
        let stop_pack = build_pack_stopping_at(stop_tok, prompt);
        let sh = AbiHandle::open(&stop_pack.0, backend, 128, AegonSpeculativeMode::Off);
        let mut emitted: Vec<i32> = Vec::new();
        assert_eq!(
            unsafe {
                aegon_generate(
                    sh.session,
                    prompt.as_ptr().cast(),
                    prompt.len(),
                    8,
                    Some(collect_tokens_cb),
                    (&mut emitted as *mut Vec<i32>).cast(),
                )
            },
            AegonStatus::Ok,
            "stop_tok={stop_tok}: {}",
            last_err()
        );
        assert!(
            emitted.is_empty(),
            "stop token {stop_tok} should stop before emitting, got {emitted:?}"
        );
    }
}

#[test]
fn dory2_cpu_abi_contract_suite() {
    run_dory2_abi_contract_suite(AegonBackend::Cpu);
}

#[test]
fn dory2_vulkan_abi_contract_suite() {
    run_dory2_abi_contract_suite(AegonBackend::Vulkan);
}

#[test]
fn dory2_hexagon_max_context_and_hybrid_refused() {
    let pack = build_tiny_dory2_pack(None);
    let weights = WeightSource::open(&pack.0).unwrap();
    let cfg = weights.load_dory2_config().unwrap();
    let fmt = hex_kv_format_from_env().unwrap();
    let expected_hex_ctx =
        dory2_max_hexagon_ctx(&weights, cfg.default_loops, Dory2KvMode::PerLoop, fmt).unwrap();
    assert!(expected_hex_ctx > 0);
    let c_path = CString::new(pack.0.to_str().unwrap()).unwrap();

    {
        let eng_opts = AegonEngineOpts {
            backend: AegonBackend::Hexagon,
            num_threads: 1,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: 0,
        };
        let mut engine = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_engine_create(&eng_opts, &mut engine) }, AegonStatus::Ok);

        let mut max_ctx = 0u32;
        assert_eq!(
            unsafe { aegon_model_max_context(engine, c_path.as_ptr(), &mut max_ctx) },
            AegonStatus::Ok,
            "hexagon max_context err: {}",
            last_err()
        );
        assert_eq!(max_ctx, expected_hex_ctx as u32);

        let mut model = std::ptr::null_mut();
        let st = unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) };
        if st == AegonStatus::Ok {
            unsafe { aegon_model_free(model) };
        } else {
            assert_eq!(st, AegonStatus::ErrBackend);
            let load_err = last_err();
            assert!(
                !load_err.contains("not supported yet"),
                "Hexagon load should attempt DSP backend, got: {load_err}"
            );
        }
        unsafe { aegon_engine_destroy(engine) };
    }

    {
        let over_ctx = (expected_hex_ctx + 256) as u32;
        let eng_opts = AegonEngineOpts {
            backend: AegonBackend::Hexagon,
            num_threads: 1,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: over_ctx,
            speculative_mode: 0,
        };
        let mut engine = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_engine_create(&eng_opts, &mut engine) }, AegonStatus::Ok);
        let rpc_before = rpcmem_alloc_count();
        let mut model = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) },
            AegonStatus::ErrBackend
        );
        assert!(model.is_null());
        assert!(last_err().contains("exceeds Hexagon limit"), "{}", last_err());
        assert_eq!(rpcmem_alloc_count(), rpc_before);
        unsafe { aegon_engine_destroy(engine) };
    }

    {
        let eng_opts = AegonEngineOpts {
            backend: AegonBackend::Hybrid,
            num_threads: 1,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: 0,
        };
        let mut engine = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_engine_create(&eng_opts, &mut engine) }, AegonStatus::Ok);

        let mut max_ctx = 999u32;
        assert_eq!(
            unsafe { aegon_model_max_context(engine, c_path.as_ptr(), &mut max_ctx) },
            AegonStatus::ErrBackend
        );
        assert_eq!(max_ctx, 0);
        let ctx_err = last_err();
        assert!(
            ctx_err.contains("not supported yet"),
            "Hybrid max_context err: {ctx_err}"
        );

        let mut model = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_model_load(engine, c_path.as_ptr(), &mut model) },
            AegonStatus::ErrBackend
        );
        assert!(model.is_null());
        let load_err = last_err();
        assert!(
            load_err.contains("not supported yet"),
            "Hybrid load err: {load_err}"
        );

        unsafe { aegon_engine_destroy(engine) };
    }

    for backend in [AegonBackend::Cpu, AegonBackend::Vulkan, AegonBackend::Auto] {
        let eng_opts = AegonEngineOpts {
            backend,
            num_threads: 1,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: 0,
        };
        let mut engine = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_engine_create(&eng_opts, &mut engine) }, AegonStatus::Ok);

        let mut max_ctx = 0u32;
        assert_eq!(
            unsafe { aegon_model_max_context(engine, c_path.as_ptr(), &mut max_ctx) },
            AegonStatus::Ok
        );
        assert_eq!(max_ctx, 1024);

        unsafe { aegon_engine_destroy(engine) };
    }
}

#[test]
fn dory2_hexagon_mem_guard_refuses_tight_mem_without_rpcmem_allocs() {
    let pack = build_tiny_dory2_pack(None);
    let _mem = ScopedMemAvailableOverride::new(Some(64 * 1024));
    let rpc_before = rpcmem_alloc_count();

    let c_path = CString::new(pack.0.to_str().unwrap()).unwrap();
    let hex_opts = AegonEngineOpts {
        backend: AegonBackend::Hexagon,
        num_threads: 1,
        dsp_lib_dir: std::ptr::null(),
        vk_cache_path: std::ptr::null(),
        max_context_len: 256,
        speculative_mode: 0,
    };
    let mut hex_eng = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_engine_create(&hex_opts, &mut hex_eng) }, AegonStatus::Ok);
    let mut hex_model = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_model_load(hex_eng, c_path.as_ptr(), &mut hex_model) },
        AegonStatus::ErrBackend
    );
    assert!(hex_model.is_null());
    assert!(last_err().contains("pinned memory"), "{}", last_err());
    assert_eq!(rpcmem_alloc_count(), rpc_before);
    unsafe { aegon_engine_destroy(hex_eng) };
}

#[test]
fn dory2_mem_guard_refuses_tight_uma_without_vk_allocs_and_auto_falls_back_to_cpu() {
    let pack = build_tiny_dory2_pack(None);
    let weights = WeightSource::open(&pack.0).unwrap();
    let planned = planned_dory2_vulkan_bytes(&weights, 256).unwrap();
    assert!(planned > 0);

    let _mem = ScopedMemAvailableOverride::new(Some(64 * 1024));
    let _uma = ScopedVkUmaOverride::new(true);
    let vk_before = vk_alloc_count();
    let rpc_before = rpcmem_alloc_count();

    let c_path = CString::new(pack.0.to_str().unwrap()).unwrap();
    let vk_opts = AegonEngineOpts {
        backend: AegonBackend::Vulkan,
        num_threads: 1,
        dsp_lib_dir: std::ptr::null(),
        vk_cache_path: std::ptr::null(),
        max_context_len: 256,
        speculative_mode: 0,
    };
    let mut vk_eng = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_engine_create(&vk_opts, &mut vk_eng) }, AegonStatus::Ok);
    let mut vk_model = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_model_load(vk_eng, c_path.as_ptr(), &mut vk_model) },
        AegonStatus::ErrBackend
    );
    assert!(vk_model.is_null());
    assert!(last_err().contains("pinned memory"), "{}", last_err());
    assert_eq!(vk_alloc_count(), vk_before);
    unsafe { aegon_engine_destroy(vk_eng) };

    let auto_h = AbiHandle::open(&pack.0, AegonBackend::Auto, 256, AegonSpeculativeMode::Off);
    let mut stats = AegonStats {
        active_backend: AegonBackend::Auto,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
    };
    assert_eq!(
        unsafe { aegon_session_get_stats(auto_h.session, &mut stats) },
        AegonStatus::Ok
    );
    assert_eq!(stats.active_backend, AegonBackend::Cpu);
    assert_eq!(vk_alloc_count(), vk_before);
    assert_eq!(rpcmem_alloc_count(), rpc_before);
}

#[test]
fn non_looped_model_reports_1_of_1_loops_and_rejects_set_loops() {
    let pack = build_tiny_non_looped_pack();
    let h = AbiHandle::open(&pack.0, AegonBackend::Cpu, 128, AegonSpeculativeMode::Off);

    let mut loops = 99u32;
    let mut max_loops = 99u32;
    assert_eq!(
        unsafe { aegon_session_get_loops(h.session, &mut loops, &mut max_loops) },
        AegonStatus::Ok
    );
    assert_eq!(loops, 1);
    assert_eq!(max_loops, 1);

    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 1, 0) },
        AegonStatus::ErrInvalidArg
    );
    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 2, 0) },
        AegonStatus::ErrInvalidArg
    );
}

#[test]
fn dory2_vulkan_auto_picks_vulkan_and_matches_cpu_tokens() {
    let pack = build_tiny_dory2_pack(None);
    let auto_h = AbiHandle::open(&pack.0, AegonBackend::Auto, 256, AegonSpeculativeMode::Off);
    let mut stats = AegonStats {
        active_backend: AegonBackend::Auto,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
    };
    assert_eq!(
        unsafe { aegon_session_get_stats(auto_h.session, &mut stats) },
        AegonStatus::Ok
    );
    assert_eq!(stats.active_backend, AegonBackend::Vulkan);

    let cpu_h = AbiHandle::open(&pack.0, AegonBackend::Cpu, 256, AegonSpeculativeMode::Off);
    let vk_h = AbiHandle::open(&pack.0, AegonBackend::Vulkan, 256, AegonSpeculativeMode::Off);
    let toks = [10i32, 20, 30, 40, 50];
    for k in 1..=4u32 {
        unsafe {
            aegon_session_reset(auto_h.session);
            aegon_session_reset(cpu_h.session);
            aegon_session_reset(vk_h.session);
            assert_eq!(aegon_session_set_loops(auto_h.session, k, 0), AegonStatus::Ok);
            assert_eq!(aegon_session_set_loops(cpu_h.session, k, 0), AegonStatus::Ok);
            assert_eq!(aegon_session_set_loops(vk_h.session, k, 0), AegonStatus::Ok);
            assert_eq!(aegon_prefill(auto_h.session, toks.as_ptr(), toks.len()), AegonStatus::Ok);
            assert_eq!(aegon_prefill(cpu_h.session, toks.as_ptr(), toks.len()), AegonStatus::Ok);
            assert_eq!(aegon_prefill(vk_h.session, toks.as_ptr(), toks.len()), AegonStatus::Ok);
        }
        let mut auto_first = -1i32;
        let mut cpu_first = -2i32;
        let mut vk_first = -3i32;
        assert_eq!(unsafe { aegon_decode_step(auto_h.session, &mut auto_first) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_decode_step(cpu_h.session, &mut cpu_first) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_decode_step(vk_h.session, &mut vk_first) }, AegonStatus::Ok);
        assert_eq!(auto_first, cpu_first, "first token mismatch vs CPU at K={k}");
        assert_eq!(auto_first, vk_first, "first token mismatch vs explicit Vulkan at K={k}");
        for step in 1..4 {
            let mut auto_tok = -1i32;
            let mut vk_tok = -2i32;
            assert_eq!(unsafe { aegon_decode_step(auto_h.session, &mut auto_tok) }, AegonStatus::Ok);
            assert_eq!(unsafe { aegon_decode_step(vk_h.session, &mut vk_tok) }, AegonStatus::Ok);
            assert_eq!(auto_tok, vk_tok, "AUTO vs Vulkan mismatch at K={k} step={step}");
        }
    }
}

#[test]
fn dory2_vulkan_set_loops_enforces_uma_memory_guard_without_allocating() {
    let pack = build_tiny_dory2_pack(None);
    let h = AbiHandle::open(&pack.0, AegonBackend::Vulkan, 256, AegonSpeculativeMode::Off);

    let _mem = ScopedMemAvailableOverride::new(Some(64 * 1024));
    let _uma = ScopedVkUmaOverride::new(true);
    let vk_before = vk_alloc_count();

    assert_eq!(
        unsafe { aegon_session_set_loops(h.session, 4, 0) },
        AegonStatus::ErrOom
    );
    let err = last_err();
    assert!(err.contains("pinned memory"), "unexpected err: {err}");
    assert!(err.contains("fewer loops"), "unexpected err: {err}");
    assert_eq!(vk_alloc_count(), vk_before);

    let mut loops = 0u32;
    let mut max_loops = 0u32;
    assert_eq!(
        unsafe { aegon_session_get_loops(h.session, &mut loops, &mut max_loops) },
        AegonStatus::Ok
    );
    assert_eq!(loops, 2);
    assert_eq!(max_loops, 4);
}
