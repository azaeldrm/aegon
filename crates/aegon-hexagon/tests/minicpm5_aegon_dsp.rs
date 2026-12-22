//! Host-emulator end-to-end verification for GqaDense-MoE (MiniCPM5-15B) in the new
//! 4 KiB-aligned `.aegon` 2D expert layout (all Q2_G64, all Q3_G32, and mixed Q2_G64/Q3_G32
//! with `had_log2 = 6` on routed experts only, layer 0 dense, top-16 of 160).
//!
//! Compares the real Hexagon v75 DSP skeleton (`dsp/aegon_dsp/aegon_dsp_skel.c`, via
//! `dsp/aegon_dsp/hvx_minicpm5_aegon_verify.c` compiled with `-Werror`) directly against
//! the Rust CPU oracle (`aegon_cpu::qwen35::Qwen35Model`) for decode, split StepLink decode
//! (with per-slot `sync_len_128` bounds probing), batched prefill (B=6 & B=20), and
//! speculative verify (B=4 + rollback).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

use aegon_core::config::{MoeFfnConfig, Qwen35Config, with_moe_top_k};
use aegon_core::format::{
    AegonWriter, ArchId, DATA_ALIGN, DType, ExpertDType, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up,
    encode_expert_map_entry,
};
use aegon_core::mem_guard::ScopedMemAvailableOverride;
use aegon_core::moe_prefetch::{
    DirectIoMode, DirectReadReq, PrefetchPool, open_direct_expert_file_for_weights_with_mode,
};
use aegon_core::quant::{
    fwht_inplace, q4_g32_scales_offset, q4_row_stride_bytes, quantize_matrix_q2_g64,
    quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_hexagon::qwen35_dsp::{
    HEXAGON_MAX_MAPPED_RPCMEM_BYTES, QWEN35_LAYER_FULL_ATTN, QWEN35_SLAB_FLAG_GATED_ATTN,
    Qwen35HexLayerOff, Qwen35HexStateLayout, planned_qwen35_hexagon_budget_report,
    planned_qwen35_hexagon_bytes,
};

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SynthLayout {
    AllQ2G64,
    AllQ3G32,
    MixedQ2G64Q3G32,
}

impl SynthLayout {
    fn tag(self) -> &'static str {
        match self {
            Self::AllQ2G64 => "all_q2g64",
            Self::AllQ3G32 => "all_q3g32",
            Self::MixedQ2G64Q3G32 => "mixed_q2_q3",
        }
    }
    fn moe_mode(self) -> u32 {
        match self {
            Self::AllQ2G64 => 3,
            Self::AllQ3G32 => 4,
            Self::MixedQ2G64Q3G32 => 5,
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
    out.extend_from_slice(&2u32.to_le_bytes());
    for b in 0..256u32 {
        out.extend_from_slice(&b.min((vocab_size.saturating_sub(1)) as u32).to_le_bytes());
    }
    for id in 0..vocab_size {
        let s = format!("t{id}");
        let sb = s.as_bytes();
        out.extend_from_slice(&(sb.len() as u16).to_le_bytes());
        out.extend_from_slice(sb);
    }
    out.push(0u8);
    out
}

fn add_f32_vec(wr: &mut AegonWriter, name: &str, data: &[f32]) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    wr.add_tensor(name, DType::F32, &[data.len() as u64], &bytes)
        .unwrap();
}

fn add_q4_matrix_had(
    wr: &mut AegonWriter,
    name: &str,
    rows: usize,
    cols: usize,
    had_log2: u32,
    rng: &mut Rng,
) {
    let mut data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.06)).collect();
    if had_log2 != 0 {
        for r in 0..rows {
            fwht_inplace(&mut data[r * cols..(r + 1) * cols], had_log2);
        }
    }
    let bytes = quantize_matrix_q4_g32(&data, rows, cols);
    wr.add_tensor_with_flags(name, DType::Q4G32, &[rows as u64, cols as u64], had_log2, &bytes)
        .unwrap();
}

fn add_q4_matrix(wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, rng: &mut Rng) {
    add_q4_matrix_had(wr, name, rows, cols, 0, rng);
}

fn add_q4_embed(wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, rng: &mut Rng) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.25)).collect();
    let stride = q4_row_stride_bytes(cols);
    let mut bytes = vec![0u8; rows * stride];
    for r in 0..rows {
        quantize_row_packed_q4_g32(
            &data[r * cols..(r + 1) * cols],
            &mut bytes[r * stride..(r + 1) * stride],
        );
    }
    wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
        .unwrap();
}

fn quantize_rotated_matrix(
    rows: usize,
    cols: usize,
    had_log2: u32,
    dt: ExpertDType,
    rng: &mut Rng,
) -> Vec<u8> {
    let mut w: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.08)).collect();
    if had_log2 != 0 {
        for r in 0..rows {
            fwht_inplace(&mut w[r * cols..(r + 1) * cols], had_log2);
        }
    }
    match dt {
        ExpertDType::Q2G64 => quantize_matrix_q2_g64(&w, rows, cols),
        ExpertDType::Q3G32 => quantize_matrix_q3_g32(&w, rows, cols),
        _ => unreachable!(),
    }
}

fn make_expert_record(hs: usize, inter: usize, had_log2: u32, dt: ExpertDType, rng: &mut Rng) -> Vec<u8> {
    let g = quantize_rotated_matrix(inter, hs, had_log2, dt, rng);
    let u = quantize_rotated_matrix(inter, hs, had_log2, dt, rng);
    let d = quantize_rotated_matrix(hs, inter, had_log2, dt, rng);
    let mut rec = Vec::with_capacity(g.len() + u.len() + d.len());
    rec.extend_from_slice(&g);
    rec.extend_from_slice(&u);
    rec.extend_from_slice(&d);
    assert_eq!(rec.len(), dt.record_bytes(hs, inter));
    rec
}

fn build_synthetic_minicpm5_aegon(layout: SynthLayout) -> (TempFile, Qwen35Config) {
    build_synthetic_minicpm5_aegon_with_trunk_had(layout, 0)
}

fn build_synthetic_minicpm5_aegon_with_trunk_had(
    layout: SynthLayout,
    trunk_had: u32,
) -> (TempFile, Qwen35Config) {
    let hs = 512usize;
    let inter_dense = 512usize;
    let exp_inter = 512usize;
    let shexp_inter = 512usize;
    let num_experts = 160usize;
    let top_k = 16usize;
    let vocab_size = 256usize;
    let num_layers = 3usize; // Layer 0 dense, Layers 1..2 MoE
    let had_log2 = 6u32;

    let cfg = Qwen35Config {
        vocab_size,
        hidden_size: hs,
        intermediate_size: inter_dense,
        num_hidden_layers: num_layers,
        full_attention_interval: 1,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: [0, 0, 0],
        rope_theta: 5_000_000.0,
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
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k,
            expert_intermediate: exp_inter,
            shared_intermediate: shexp_inter,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
    };

    let meta_json = format!(
        r#"{{
            "vocab_size": {vocab_size},
            "hidden_size": {hs},
            "intermediate_size": {inter_dense},
            "num_hidden_layers": {num_layers},
            "full_attention_interval": 1,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "rotary_dim": 64,
            "rope_theta": 5000000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "eos_token_ids": [2],
            "qk_norm": false,
            "gated_attention": true,
            "moe": {{
                "num_experts": {num_experts},
                "top_k": {top_k},
                "expert_intermediate": {exp_inter},
                "shared_intermediate": {shexp_inter},
                "first_moe_layer": 1,
                "routed_scaling": 3.66,
                "norm_eps": 1e-20
            }}
        }}"#
    );

    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_minicpm5_synth_{}_{}_{}.aegon",
        layout.tag(),
        std::process::id(),
        seq,
    ));
    let mut rng = Rng(0x2026_1221_CAFE_0001u64 ^ (layout.moe_mode() as u64));
    let tok_bytes = minimal_tokenizer_bytes(vocab_size);
    let mut wr =
        AegonWriter::create(&path, ArchId::GqaDense, meta_json.as_bytes(), &tok_bytes).unwrap();

    add_q4_embed(&mut wr, "token_embd.weight", vocab_size, hs, &mut rng);
    add_f32_vec(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);
    add_q4_matrix(&mut wr, "output.weight", vocab_size, hs, &mut rng);

    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    for l in 0..num_layers {
        let p = format!("blk.{l}");
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &vec![1.0f32; hs]);
        add_f32_vec(
            &mut wr,
            &format!("{p}.post_attention_norm.weight"),
            &vec![1.0f32; hs],
        );
        add_q4_matrix_had(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, trunk_had, &mut rng);
        add_q4_matrix_had(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, trunk_had, &mut rng);
        add_q4_matrix_had(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, trunk_had, &mut rng);
        add_q4_matrix_had(
            &mut wr,
            &format!("{p}.attn_output.weight"),
            hs,
            q_dim,
            trunk_had,
            &mut rng,
        );

        if l == 0 {
            add_q4_matrix_had(
                &mut wr,
                &format!("{p}.ffn_gate.weight"),
                inter_dense,
                hs,
                trunk_had,
                &mut rng,
            );
            add_q4_matrix_had(
                &mut wr,
                &format!("{p}.ffn_up.weight"),
                inter_dense,
                hs,
                trunk_had,
                &mut rng,
            );
            add_q4_matrix_had(
                &mut wr,
                &format!("{p}.ffn_down.weight"),
                hs,
                inter_dense,
                trunk_had,
                &mut rng,
            );
        } else {
            // Partition the first 64 experts into 4 groups of 16 (each sharing one router row
            // vector, with 12 Q2_G64 + 4 Q3_G32 per group in the mixed pack) and give the
            // remaining 96 experts a negative bias. Different tokens pick different groups
            // (exercising up to 64 unique experts per layer in batched prefill), while the
            // 4-group margin prevents razor-thin FP16/F32 boundary flips at rank 16/17.
            let n_groups = 4usize;
            let group_rows: Vec<Vec<f32>> = (0..n_groups)
                .map(|_| (0..hs).map(|_| rng.f32(0.12)).collect())
                .collect();
            let mut router = vec![0.0f32; num_experts * hs];
            let mut bias = vec![0.0f32; num_experts];
            for e in 0..num_experts {
                let g = e / top_k;
                if g < n_groups {
                    router[e * hs..(e + 1) * hs].copy_from_slice(&group_rows[g]);
                    bias[e] = 0.0001 * ((e % top_k) as f32);
                } else {
                    for c in 0..hs {
                        router[e * hs + c] = rng.f32(0.02);
                    }
                    bias[e] = -2.0;
                }
            }
            add_f32_vec(&mut wr, &format!("{p}.ffn_gate_inp.weight"), &router);
            add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);
            add_q4_matrix_had(
                &mut wr,
                &format!("{p}.ffn_gate_shexp.weight"),
                shexp_inter,
                hs,
                trunk_had,
                &mut rng,
            );
            add_q4_matrix_had(
                &mut wr,
                &format!("{p}.ffn_up_shexp.weight"),
                shexp_inter,
                hs,
                trunk_had,
                &mut rng,
            );
            add_q4_matrix_had(
                &mut wr,
                &format!("{p}.ffn_down_shexp.weight"),
                hs,
                shexp_inter,
                trunk_had,
                &mut rng,
            );

            let flags = TENSOR_FLAG_EXPERT_ALIGN_4K | had_log2;
            let q2_rec = ExpertDType::Q2G64.record_bytes(hs, exp_inter);
            let q3_rec = ExpertDType::Q3G32.record_bytes(hs, exp_inter);
            let q2_stride = align_up(q2_rec as u64, 4096) as usize;
            let q3_stride = align_up(q3_rec as u64, 4096) as usize;

            // Pre-quantize 16 distinct records per dtype so debug-mode test builds finish in < 1s
            // while still storing all 160 real 4 KiB-aligned experts per MoE layer.
            let pool_n = 16usize;
            match layout {
                SynthLayout::AllQ2G64 => {
                    let q2_pool: Vec<Vec<u8>> = (0..pool_n)
                        .map(|_| make_expert_record(hs, exp_inter, had_log2, ExpertDType::Q2G64, &mut rng))
                        .collect();
                    let mut blob = vec![0u8; num_experts * q2_stride];
                    for e in 0..num_experts {
                        let rec = &q2_pool[e % pool_n];
                        blob[e * q2_stride..e * q2_stride + rec.len()].copy_from_slice(rec);
                    }
                    wr.add_tensor_with_flags(
                        &format!("{p}.exps_q2g64"),
                        DType::Q2G64,
                        &[num_experts as u64, q2_stride as u64],
                        flags,
                        &blob,
                    )
                    .unwrap();
                }
                SynthLayout::AllQ3G32 => {
                    let q3_pool: Vec<Vec<u8>> = (0..pool_n)
                        .map(|_| make_expert_record(hs, exp_inter, had_log2, ExpertDType::Q3G32, &mut rng))
                        .collect();
                    let mut blob = vec![0u8; num_experts * q3_stride];
                    for e in 0..num_experts {
                        let rec = &q3_pool[e % pool_n];
                        blob[e * q3_stride..e * q3_stride + rec.len()].copy_from_slice(rec);
                    }
                    wr.add_tensor_with_flags(
                        &format!("{p}.exps_q3g32"),
                        DType::Q3G32,
                        &[num_experts as u64, q3_stride as u64],
                        flags,
                        &blob,
                    )
                    .unwrap();
                }
                SynthLayout::MixedQ2G64Q3G32 => {
                    // Mix Q2_G64 and Q3_G32 per expert (120 Q2 + 40 Q3 per layer, interleaved).
                    let q2_pool: Vec<Vec<u8>> = (0..pool_n)
                        .map(|_| make_expert_record(hs, exp_inter, had_log2, ExpertDType::Q2G64, &mut rng))
                        .collect();
                    let q3_pool: Vec<Vec<u8>> = (0..pool_n)
                        .map(|_| make_expert_record(hs, exp_inter, had_log2, ExpertDType::Q3G32, &mut rng))
                        .collect();
                    let mut q2_idxs: Vec<usize> = Vec::new();
                    let mut q3_idxs: Vec<usize> = Vec::new();
                    let mut map_u16: Vec<u16> = Vec::with_capacity(num_experts);
                    for e in 0..num_experts {
                        let is_q3 = (e + l) % 4 == 0;
                        if is_q3 {
                            let local = q3_idxs.len();
                            q3_idxs.push(e % pool_n);
                            map_u16.push(
                                encode_expert_map_entry(ExpertDType::Q3G32, local).unwrap(),
                            );
                        } else {
                            let local = q2_idxs.len();
                            q2_idxs.push(e % pool_n);
                            map_u16.push(
                                encode_expert_map_entry(ExpertDType::Q2G64, local).unwrap(),
                            );
                        }
                    }
                    let mut q2_blob = vec![0u8; q2_idxs.len() * q2_stride];
                    for (i, &pi) in q2_idxs.iter().enumerate() {
                        let r = &q2_pool[pi];
                        q2_blob[i * q2_stride..i * q2_stride + r.len()].copy_from_slice(r);
                    }
                    let mut q3_blob = vec![0u8; q3_idxs.len() * q3_stride];
                    for (i, &pi) in q3_idxs.iter().enumerate() {
                        let r = &q3_pool[pi];
                        q3_blob[i * q3_stride..i * q3_stride + r.len()].copy_from_slice(r);
                    }
                    wr.add_tensor_with_flags(
                        &format!("{p}.exps_q2g64"),
                        DType::Q2G64,
                        &[q2_idxs.len() as u64, q2_stride as u64],
                        flags,
                        &q2_blob,
                    )
                    .unwrap();
                    wr.add_tensor_with_flags(
                        &format!("{p}.exps_q3g32"),
                        DType::Q3G32,
                        &[q3_idxs.len() as u64, q3_stride as u64],
                        flags,
                        &q3_blob,
                    )
                    .unwrap();
                    let map_bytes: Vec<u8> =
                        map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                    wr.add_tensor(
                        &format!("{p}.exps_map"),
                        DType::U16,
                        &[num_experts as u64],
                        &map_bytes,
                    )
                    .unwrap();
                }
            }
        }
    }

    wr.finish().unwrap();
    (TempFile(path), cfg)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FixtureHdr {
    magic: u32,
    hs: u32,
    inter_dense: u32,
    exp_inter: u32,
    shexp_inter: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    num_experts: u32,
    top_k: u32,
    n_moe_layers: u32,
    vocab_size: u32,
    kv_cap: u32,
    n_tokens: u32,
    n_long_tokens: u32,
    exps_had_log2: u32,
    moe_mode: u32,
    dense_slab_bytes: u32,
    moe_slab_bytes: u32,
    state_bytes: u32,
    lm_head_bytes: u32,
    lm_head_sc_off: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    attention_scale: f32,
    routed_scaling: f32,
    router_norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Cq35LayerDesc {
    layer_idx: u32,
    is_full_attn: u32,
    attn_norm_off: u32,
    post_attn_norm_off: u32,
    qkv_qs_off: u32,
    qkv_sc_off: u32,
    gate_dn_qs_off: u32,
    gate_dn_sc_off: u32,
    ssm_out_qs_off: u32,
    ssm_out_sc_off: u32,
    ssm_alpha_f32_off: u32,
    ssm_beta_f32_off: u32,
    ssm_conv1d_off: u32,
    ssm_a_off: u32,
    ssm_dt_bias_off: u32,
    ssm_norm_off: u32,
    state_conv_off: u32,
    state_s_off: u32,
    snap_conv_off: u32,
    snap_s_off: u32,
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    ffn_gate_qs_off: u32,
    ffn_gate_sc_off: u32,
    ffn_up_qs_off: u32,
    ffn_up_sc_off: u32,
    ffn_down_qs_off: u32,
    ffn_down_sc_off: u32,
    q3_mask: u32,
    qkv_hi_off: u32,
    gate_dn_hi_off: u32,
    ssm_out_hi_off: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    ffn_gate_hi_off: u32,
    ffn_up_hi_off: u32,
    ffn_down_hi_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    post_op_norm_off: u32,
    post_ffn_norm_off: u32,
    head_gate_f32_off: u32,
}
const _: () = assert!(std::mem::size_of::<Cq35LayerDesc>() == 216);

#[repr(C)]
#[derive(Clone, Copy)]
struct Cq35SlabDesc {
    num_layers: u32,
    pos: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    ssm_num_k_heads: u32,
    ssm_num_v_heads: u32,
    ssm_state_size: u32,
    ssm_inner_size: u32,
    kv_capacity: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    state_dsp_va: u32,
    snap_dsp_va: u32,
    snap_step_stride: u32,
    attention_scale: f32,
    flags: u32,
    conv_kernel: u32,
    sliding_window: u32,
    layers: [Cq35LayerDesc; 16],
}
const _: () = assert!(std::mem::size_of::<Cq35SlabDesc>() == 88 + 16 * 216);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Cq4LayerDesc {
    is_full_attn: u32,
    pos: u32,
    hidden_size: u32,
    hc_count: u32,
    hc_lowrank: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    ssm_num_k_heads: u32,
    ssm_num_v_heads: u32,
    ssm_state_size: u32,
    ssm_inner_size: u32,
    num_experts: u32,
    top_k: u32,
    shexp_inter: u32,
    kv_capacity: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    state_dsp_va: u32,
    hc_attn_norm_off: u32,
    hc_attn_down_qs_off: u32,
    hc_attn_down_sc_off: u32,
    hc_attn_up_qs_off: u32,
    hc_attn_up_sc_off: u32,
    qkv_gate_qs_off: u32,
    qkv_gate_sc_off: u32,
    beta_alpha_f32_off: u32,
    ssm_out_qs_off: u32,
    ssm_out_sc_off: u32,
    ssm_conv1d_off: u32,
    ssm_a_off: u32,
    ssm_dt_bias_off: u32,
    ssm_norm_off: u32,
    state_conv_off: u32,
    state_s_off: u32,
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    hc_ffn_norm_off: u32,
    hc_ffn_down_qs_off: u32,
    hc_ffn_down_sc_off: u32,
    hc_ffn_up_qs_off: u32,
    hc_ffn_up_sc_off: u32,
    router_f32_off: u32,
    shexp_gate_inp_off: u32,
    shexp_gate_qs_off: u32,
    shexp_gate_sc_off: u32,
    shexp_up_qs_off: u32,
    shexp_up_sc_off: u32,
    shexp_down_qs_off: u32,
    shexp_down_sc_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    qkv_gate_hi_off: u32,
    ssm_out_hi_off: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    shexp_gate_hi_off: u32,
    shexp_up_hi_off: u32,
    shexp_down_hi_off: u32,
    layer_flags: u32,
    attention_scale: f32,
    router_bias_f32_off: u32,
    routed_scaling: f32,
    router_norm_eps: f32,
    layer_idx: u32,
}
const _: () = assert!(std::mem::size_of::<Cq4LayerDesc>() == 312);

fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T).cast(), std::mem::size_of::<T>()) }
}

fn build_verifier_bin() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("dsp/aegon_dsp");
        let src = dsp_dir.join("hvx_minicpm5_aegon_verify.c");
        let out = std::env::temp_dir().join(format!(
            "aegon_hvx_minicpm5_aegon_verify_{}",
            std::process::id()
        ));
        let status = Command::new("cc")
            .args([
                "-O0",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-I",
            ])
            .arg(&dsp_dir)
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .args(["-lpthread", "-lm"])
            .status()
            .expect("failed to invoke host C compiler for hvx_minicpm5_aegon_verify.c");
        assert!(
            status.success(),
            "compiling hvx_minicpm5_aegon_verify.c failed"
        );
        out
    })
}

fn write_dsp_fixture(
    weights: &WeightSource,
    cfg: &Qwen35Config,
    layout: SynthLayout,
    kv_cap: usize,
    tokens: &[u32],
    n_tokens: usize,
    out_path: &Path,
) {
    let moe = cfg.moe.as_ref().unwrap();
    let hs = cfg.hidden_size;
    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let state_layout = Qwen35HexStateLayout::from_config(cfg, kv_cap);

    let push_f32 = |buf: &mut Vec<u8>, name: &str| -> u32 {
        let v = weights.read_f32_vec(name).unwrap();
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off + v.len() * 4, 0);
        for (i, &x) in v.iter().enumerate() {
            buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        off as u32
    };
    let push_q4 = |buf: &mut Vec<u8>, name: &str, rows: usize, cols: usize| -> (u32, u32) {
        let sz = weights.q4_soa_size_bytes(name).unwrap();
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off + sz, 0);
        weights
            .write_matrix_as_q4_soa(name, &mut buf[off..off + sz])
            .unwrap();
        let sc_off = off + q4_g32_scales_offset(rows, cols);
        (off as u32, sc_off as u32)
    };

    // Layer 0 dense slab
    let mut dense_slab = Vec::new();
    let (k0, v0) = match state_layout.layers[0] {
        Qwen35HexLayerOff::FullAttn { k_off, v_off } => (k_off as u32, v_off as u32),
        _ => panic!("expected FullAttn"),
    };
    let mut ld0 = Cq35LayerDesc {
        layer_idx: 0,
        is_full_attn: QWEN35_LAYER_FULL_ATTN,
        kv_k_off: k0,
        kv_v_off: v0,
        ..Default::default()
    };
    ld0.attn_norm_off = push_f32(&mut dense_slab, "blk.0.attn_norm.weight");
    ld0.post_attn_norm_off = push_f32(&mut dense_slab, "blk.0.post_attention_norm.weight");
    (ld0.q_qs_off, ld0.q_sc_off) = push_q4(&mut dense_slab, "blk.0.attn_q.weight", q_rows, hs);
    (ld0.k_qs_off, ld0.k_sc_off) = push_q4(&mut dense_slab, "blk.0.attn_k.weight", kv_dim, hs);
    (ld0.v_qs_off, ld0.v_sc_off) = push_q4(&mut dense_slab, "blk.0.attn_v.weight", kv_dim, hs);
    (ld0.o_qs_off, ld0.o_sc_off) = push_q4(&mut dense_slab, "blk.0.attn_output.weight", hs, q_dim);
    (ld0.ffn_gate_qs_off, ld0.ffn_gate_sc_off) =
        push_q4(&mut dense_slab, "blk.0.ffn_gate.weight", cfg.intermediate_size, hs);
    (ld0.ffn_up_qs_off, ld0.ffn_up_sc_off) =
        push_q4(&mut dense_slab, "blk.0.ffn_up.weight", cfg.intermediate_size, hs);
    (ld0.ffn_down_qs_off, ld0.ffn_down_sc_off) =
        push_q4(&mut dense_slab, "blk.0.ffn_down.weight", hs, cfg.intermediate_size);
    {
        let in_had = weights.hadamard_log2("blk.0.attn_q.weight");
        assert_eq!(weights.hadamard_log2("blk.0.attn_k.weight"), in_had);
        assert_eq!(weights.hadamard_log2("blk.0.attn_v.weight"), in_had);
        let out_had = weights.hadamard_log2("blk.0.attn_output.weight");
        let gu_had = weights.hadamard_log2("blk.0.ffn_gate.weight");
        assert_eq!(weights.hadamard_log2("blk.0.ffn_up.weight"), gu_had);
        let fd_had = weights.hadamard_log2("blk.0.ffn_down.weight");
        ld0.had_log2_pack = (in_had & 0xf)
            | ((out_had & 0xf) << 4)
            | ((gu_had & 0xf) << 8)
            | ((fd_had & 0xf) << 12);
    }
    let dense_slab_sz = align_up(dense_slab.len() as u64, 4096) as usize;
    dense_slab.resize(dense_slab_sz, 0);

    let mut dense_desc = Cq35SlabDesc {
        num_layers: 1,
        pos: 0,
        hidden_size: hs as u32,
        intermediate_size: cfg.intermediate_size as u32,
        num_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_state_size: 0,
        ssm_inner_size: 0,
        kv_capacity: kv_cap as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        slab_dsp_va: 0,
        state_dsp_va: 0,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        attention_scale: cfg.attention_scale,
        flags: QWEN35_SLAB_FLAG_GATED_ATTN,
        conv_kernel: 0,
        sliding_window: 0,
        layers: [Cq35LayerDesc::default(); 16],
    };
    dense_desc.layers[0] = ld0;

    // MoE trunk slab (layers 1..num_hidden_layers)
    let mut moe_slab = Vec::new();
    let n_moe = cfg.num_hidden_layers - moe.first_moe_layer;
    let mut moe_descs = Vec::with_capacity(n_moe);
    let layer_flags = (1u32 << 0) // STD_RESIDUAL
        | (1u32 << 1)             // KV_FP16
        | (1u32 << 2)             // NO_QK_NORM
        | (1u32 << 4)             // ROUTER_SIGMOID_BIAS
        | (1u32 << 5);            // NO_SHEXP_GATE

    for l in moe.first_moe_layer..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let (kl, vl) = match state_layout.layers[l] {
            Qwen35HexLayerOff::FullAttn { k_off, v_off } => (k_off as u32, v_off as u32),
            _ => panic!("expected FullAttn"),
        };
        let mut d = Cq4LayerDesc {
            is_full_attn: 1,
            hidden_size: hs as u32,
            hc_count: 1,
            num_heads: cfg.num_attention_heads as u32,
            num_kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            rotary_dim: cfg.rotary_dim as u32,
            num_experts: moe.num_experts as u32,
            top_k: moe.top_k as u32,
            shexp_inter: moe.shared_intermediate as u32,
            kv_capacity: kv_cap as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            kv_k_off: kl,
            kv_v_off: vl,
            layer_flags,
            attention_scale: cfg.attention_scale,
            routed_scaling: moe.routed_scaling,
            router_norm_eps: moe.norm_eps,
            layer_idx: l as u32,
            ..Default::default()
        };
        d.hc_attn_norm_off = push_f32(&mut moe_slab, &format!("{p}.attn_norm.weight"));
        d.hc_ffn_norm_off = push_f32(&mut moe_slab, &format!("{p}.post_attention_norm.weight"));
        (d.q_qs_off, d.q_sc_off) = push_q4(&mut moe_slab, &format!("{p}.attn_q.weight"), q_rows, hs);
        (d.k_qs_off, d.k_sc_off) = push_q4(&mut moe_slab, &format!("{p}.attn_k.weight"), kv_dim, hs);
        (d.v_qs_off, d.v_sc_off) = push_q4(&mut moe_slab, &format!("{p}.attn_v.weight"), kv_dim, hs);
        (d.o_qs_off, d.o_sc_off) =
            push_q4(&mut moe_slab, &format!("{p}.attn_output.weight"), hs, q_dim);
        d.router_f32_off = push_f32(&mut moe_slab, &format!("{p}.ffn_gate_inp.weight"));
        d.router_bias_f32_off = push_f32(&mut moe_slab, &format!("{p}.exp_probs_b.bias"));
        (d.shexp_gate_qs_off, d.shexp_gate_sc_off) = push_q4(
            &mut moe_slab,
            &format!("{p}.ffn_gate_shexp.weight"),
            moe.shared_intermediate,
            hs,
        );
        (d.shexp_up_qs_off, d.shexp_up_sc_off) = push_q4(
            &mut moe_slab,
            &format!("{p}.ffn_up_shexp.weight"),
            moe.shared_intermediate,
            hs,
        );
        (d.shexp_down_qs_off, d.shexp_down_sc_off) = push_q4(
            &mut moe_slab,
            &format!("{p}.ffn_down_shexp.weight"),
            hs,
            moe.shared_intermediate,
        );
        {
            let in_had = weights.hadamard_log2(&format!("{p}.attn_q.weight"));
            assert_eq!(weights.hadamard_log2(&format!("{p}.attn_k.weight")), in_had);
            assert_eq!(weights.hadamard_log2(&format!("{p}.attn_v.weight")), in_had);
            let out_had = weights.hadamard_log2(&format!("{p}.attn_output.weight"));
            let sgu_had = weights.hadamard_log2(&format!("{p}.ffn_gate_shexp.weight"));
            assert_eq!(
                weights.hadamard_log2(&format!("{p}.ffn_up_shexp.weight")),
                sgu_had
            );
            let sd_had = weights.hadamard_log2(&format!("{p}.ffn_down_shexp.weight"));
            d.had_log2_pack = (in_had & 0xf)
                | ((out_had & 0xf) << 4)
                | ((sgu_had & 0xf) << 8)
                | ((sd_had & 0xf) << 12);
        }
        moe_descs.push(d);
    }
    let moe_slab_sz = align_up(moe_slab.len() as u64, 4096) as usize;
    moe_slab.resize(moe_slab_sz, 0);

    // lm_head Q4_G32 SoA
    let lm_sz = weights.q4_soa_size_bytes("output.weight").unwrap();
    let lm_alloc = align_up(lm_sz as u64, 4096) as usize;
    let mut lm_head = vec![0u8; lm_alloc];
    weights
        .write_matrix_as_q4_soa("output.weight", &mut lm_head[..lm_sz])
        .unwrap();
    let lm_sc_off = q4_g32_scales_offset(cfg.vocab_size, hs) as u32;

    let final_norm = weights.read_f32_vec("output_norm.weight").unwrap();
    let mut embds = vec![0.0f32; tokens.len() * hs];
    for (t, &tok) in tokens.iter().enumerate() {
        weights
            .lookup_row_f32("token_embd.weight", tok as usize, &mut embds[t * hs..(t + 1) * hs])
            .unwrap();
    }

    let hdr = FixtureHdr {
        magic: 0x4145_4735,
        hs: hs as u32,
        inter_dense: cfg.intermediate_size as u32,
        exp_inter: moe.expert_intermediate as u32,
        shexp_inter: moe.shared_intermediate as u32,
        num_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        num_experts: moe.num_experts as u32,
        top_k: moe.top_k as u32,
        n_moe_layers: n_moe as u32,
        vocab_size: cfg.vocab_size as u32,
        kv_cap: kv_cap as u32,
        n_tokens: n_tokens as u32,
        n_long_tokens: tokens.len() as u32,
        exps_had_log2: weights.layer_expert_had_log2(moe.first_moe_layer),
        moe_mode: layout.moe_mode(),
        dense_slab_bytes: dense_slab.len() as u32,
        moe_slab_bytes: moe_slab.len() as u32,
        state_bytes: state_layout.total_bytes as u32,
        lm_head_bytes: lm_head.len() as u32,
        lm_head_sc_off: lm_sc_off,
        rms_norm_eps: cfg.rms_norm_eps,
        rope_theta: cfg.rope_theta,
        attention_scale: cfg.attention_scale,
        routed_scaling: moe.routed_scaling,
        router_norm_eps: moe.norm_eps,
    };

    let mut out = Vec::new();
    out.extend_from_slice(as_bytes(&hdr));
    out.extend_from_slice(as_bytes(&dense_desc));
    out.extend_from_slice(&dense_slab);
    for d in &moe_descs {
        out.extend_from_slice(as_bytes(d));
    }
    out.extend_from_slice(&moe_slab);

    for l in moe.first_moe_layer..cfg.num_hidden_layers {
        for eid in 0..moe.num_experts {
            let dt = weights.expert_dtype(l, eid).unwrap();
            let raw = weights.expert_bytes(l, eid).unwrap();
            let slot_stride = align_up((raw.len() + 128) as u64, 4096) as u32;
            out.extend_from_slice(&(dt.fmt_id() as u32).to_le_bytes());
            out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            out.extend_from_slice(&slot_stride.to_le_bytes());
            out.extend_from_slice(raw);
        }
    }

    for &v in &final_norm {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&lm_head);
    for &v in &embds {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(out_path, &out).unwrap();
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn argmax(x: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

fn verify_layout_against_cpu_oracle(layout: SynthLayout) {
    verify_layout_with_trunk_had_against_cpu_oracle(layout, 0);
}

fn verify_layout_with_trunk_had_against_cpu_oracle(layout: SynthLayout, trunk_had: u32) {
    let (tmp_model, _) = build_synthetic_minicpm5_aegon_with_trunk_had(layout, trunk_had);
    let weights = WeightSource::open(&tmp_model.0).unwrap();
    let cfg = weights.load_qwen35_runtime_config().unwrap();
    let top_k = cfg.moe.as_ref().unwrap().top_k;

    // 1. Check budget report & two-pool detection
    {
        let _m = ScopedMemAvailableOverride::new(Some(16 * 1024 * 1024 * 1024));
        let rep = planned_qwen35_hexagon_budget_report(&weights, 64).unwrap();
        assert!(rep.all_aegon, "{layout:?} must use .aegon path");
        assert_eq!(
            rep.total_planned_bytes,
            planned_qwen35_hexagon_bytes(&weights, 64).unwrap()
        );
        assert!(
            rep.total_planned_bytes + (rep.va_reserve_bytes as u64)
                <= HEXAGON_MAX_MAPPED_RPCMEM_BYTES
        );
        match layout {
            SynthLayout::MixedQ2G64Q3G32 => {
                let (dts, slots, _, _) = rep.two_pool.expect("mixed pack must activate two-pool");
                assert_eq!(dts, [ExpertDType::Q2G64, ExpertDType::Q3G32]);
                assert_eq!(slots[0] + slots[1], 2 * 160);
            }
            SynthLayout::AllQ2G64 | SynthLayout::AllQ3G32 => {
                assert!(rep.two_pool.is_none(), "uniform pack must stay single-pool");
                assert_eq!(rep.single_pool_slots, 2 * 160);
            }
        }
    }

    // 2. Run CPU oracle (`aegon_cpu::qwen35::Qwen35CpuModel`) over 6 tokens
    let tokens: Vec<u32> = (0..20u32).map(|i| (i * 11 + 5) % 256).collect();
    let n_tokens = 6usize;
    let cpu_model = Arc::new(Qwen35CpuModel::load(weights.clone()).unwrap());
    let mut cpu_sess = Qwen35CpuSession::new(cpu_model, 64, 4);
    let mut cpu_logits = Vec::with_capacity(n_tokens);
    for &tok in &tokens[..n_tokens] {
        cpu_sess.forward_token(tok, true).unwrap();
        cpu_logits.push(cpu_sess.logits.clone());
    }

    // 3. Export fixture and run real DSP host emulator (decode, split StepLink, verify B=4 + rollback, prefill B=6 & B=20)
    let fix_path = TempFile(std::env::temp_dir().join(format!(
        "aegon_minicpm5_fix_{}_had{}_k{top_k}_{}.bin",
        layout.tag(),
        trunk_had,
        std::process::id()
    )));
    let out_path = TempFile(std::env::temp_dir().join(format!(
        "aegon_minicpm5_out_{}_had{}_k{top_k}_{}.bin",
        layout.tag(),
        trunk_had,
        std::process::id()
    )));
    write_dsp_fixture(&weights, &cfg, layout, 64, &tokens, n_tokens, &fix_path.0);

    let bin = build_verifier_bin();
    let output = Command::new(bin)
        .arg(&fix_path.0)
        .arg(&out_path.0)
        .output()
        .expect("failed to execute hvx_minicpm5_aegon_verify");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "hvx_minicpm5_aegon_verify ({layout:?}) failed (code {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );

    // 4. Compare DSP logits against CPU oracle across all 6 tokens
    let raw_out = std::fs::read(&out_path.0).unwrap();
    assert_eq!(raw_out.len(), n_tokens * cfg.vocab_size * 4);
    let dsp_logits: Vec<f32> = raw_out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    for t in 0..n_tokens {
        let dl = &dsp_logits[t * cfg.vocab_size..(t + 1) * cfg.vocab_size];
        let cl = &cpu_logits[t];
        let cos = cosine(dl, cl);
        let max_abs = dl
            .iter()
            .zip(cl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let a_dsp = argmax(dl);
        let a_cpu = argmax(cl);
        // Compute top-1 vs top-2 margin in CPU logits to distinguish genuine mismatches from
        // random-weight near-ties (< 0.05 gap when max_abs is ~0.04 from FP16 activation scale).
        let mut top1 = f32::NEG_INFINITY;
        let mut top2 = f32::NEG_INFINITY;
        for &v in cl {
            if v > top1 {
                top2 = top1;
                top1 = v;
            } else if v > top2 {
                top2 = v;
            }
        }
        let margin = top1 - top2;
        eprintln!(
            "[{layout:?} tok {t}] DSP vs CPU oracle: cos={cos:.6} max_abs={max_abs:.5} argmax dsp={a_dsp} cpu={a_cpu} (top1-top2={margin:.4})"
        );
        assert!(
            cos > 0.999,
            "{layout:?} tok {t}: DSP vs CPU oracle cosine={cos:.6} max_abs={max_abs:.5} argmax dsp={a_dsp} cpu={a_cpu}"
        );
        if margin > 0.15 {
            assert_eq!(
                a_dsp, a_cpu,
                "{layout:?} tok {t}: argmax mismatch dsp={a_dsp} vs cpu={a_cpu} (margin={margin:.4}, cos={cos:.6}, max_abs={max_abs:.5})"
            );
        }
    }
}

#[test]
fn minicpm5_aegon_all_q2g64_dsp_matches_cpu_oracle_decode_prefill_verify() {
    verify_layout_against_cpu_oracle(SynthLayout::AllQ2G64);
}

#[test]
fn minicpm5_aegon_all_q3g32_dsp_matches_cpu_oracle_decode_prefill_verify() {
    verify_layout_against_cpu_oracle(SynthLayout::AllQ3G32);
}

#[test]
fn minicpm5_aegon_mixed_q2g64_q3g32_dsp_matches_cpu_oracle_decode_prefill_verify() {
    verify_layout_against_cpu_oracle(SynthLayout::MixedQ2G64Q3G32);
}

#[test]
fn minicpm5_aegon_mixed_rotated_trunk_had64_dsp_matches_cpu_oracle() {
    verify_layout_with_trunk_had_against_cpu_oracle(SynthLayout::MixedQ2G64Q3G32, 6);
}

#[test]
fn minicpm5_aegon_mixed_fewer_experts_per_token_dsp_matches_cpu_oracle() {
    for k in [12, 10] {
        with_moe_top_k(Some(k), || {
            verify_layout_with_trunk_had_against_cpu_oracle(SynthLayout::MixedQ2G64Q3G32, 6)
        });
    }
}

#[test]
fn minicpm5_aegon_mixed_direct_io_4k_alignment_verified() {
    let (tmp_model, _) = build_synthetic_minicpm5_aegon(SynthLayout::MixedQ2G64Q3G32);
    let weights = WeightSource::open(&tmp_model.0).unwrap();

    // Verify 4 KiB alignment metadata on layers 1 & 2 (layer 0 is dense)
    assert!(!weights.has_aegon_experts(0));
    assert!(weights.has_aegon_experts(1));
    assert!(weights.has_aegon_experts(2));
    for l in 1..=2 {
        for eid in [0usize, 1, 15, 79, 159] {
            let loc = weights.aegon_expert_location(l, eid).unwrap();
            assert!(loc.aligned_4k, "layer {l} expert {eid} must be 4K-aligned");
            assert_eq!(loc.file_offset % 4096, 0);
            assert_eq!(loc.padded_len % 4096, 0);
        }
    }

    // Verify DirectExpertFile opens cleanly in Auto mode and O_DIRECT bounce reads match mmap bit-for-bit
    if let Ok(Some(df)) = open_direct_expert_file_for_weights_with_mode(&weights, DirectIoMode::Auto)
    {
        let pool = PrefetchPool::new_direct(16);
        for l in 1..=2 {
            for eid in [0usize, 1, 2, 3, 159] {
                let loc = weights.aegon_expert_location(l, eid).unwrap();
                let expected = weights.expert_bytes(l, eid).unwrap();
                let stride = align_up((loc.payload_len + 128) as u64, 4096) as usize;
                let mut dst = vec![0xAAu8; stride];
                let req = DirectReadReq {
                    file: df.clone(),
                    offset: loc.file_offset,
                    payload_len: loc.payload_len,
                    padded_len: loc.padded_len,
                    dst: dst.as_mut_ptr(),
                    dst_cap: stride,
                };
                unsafe { pool.read_demand_batch(vec![req]) }.unwrap();
                assert_eq!(&dst[..expected.len()], expected);
            }
        }
    }
}

#[test]
#[ignore = "requires /srv/data/models/aegon/packs/hf-wave2/MiniCPM5-15B-A2.5B-aegon/MiniCPM5-15B-A2.5B-q2_m.aegon"]
fn minicpm5_real_test_pack_budget_table() {
    let path = Path::new("/srv/data/models/aegon/packs/hf-wave2/MiniCPM5-15B-A2.5B-aegon/MiniCPM5-15B-A2.5B-q2_m.aegon");
    assert!(path.exists(), "missing test pack at {}", path.display());
    let weights = WeightSource::open(path).unwrap();
    let gib = 1024u64 * 1024 * 1024;
    println!("| Free RAM | Static (MiB) | VA Reserve (MiB) | Cache (MiB) | Total Planned (MiB / GiB) | Pool 0 (slots / MiB) | Pool 1 (slots / MiB) |");
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for &free_tenths in &[33u64, 39, 45, 55, 70] {
        let avail = (free_tenths * gib) / 10;
        let _m = ScopedMemAvailableOverride::new(Some(avail));
        let rep = planned_qwen35_hexagon_budget_report(&weights, 4096).unwrap();
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let (p0, p1) = if let Some((dts, slots, pbytes, _)) = rep.two_pool {
            (
                format!("{:?} {} / {:.1}", dts[0], slots[0], mib(pbytes[0] as u64)),
                format!("{:?} {} / {:.1}", dts[1], slots[1], mib(pbytes[1] as u64)),
            )
        } else {
            (
                format!("single {} / {:.1}", rep.single_pool_slots, mib(rep.cache_bytes)),
                "-".to_string(),
            )
        };
        println!(
            "| {:.1} GiB | {:.1} | {:.1} | {:.1} | {:.1} ({:.2} GiB) | {} | {} |",
            free_tenths as f64 / 10.0,
            mib(rep.static_mapped_bytes),
            mib(rep.va_reserve_bytes as u64),
            mib(rep.cache_bytes),
            mib(rep.total_planned_bytes),
            rep.total_planned_bytes as f64 / (gib as f64),
            p0,
            p1,
        );
    }
}
