//! End-to-end tests for GqaDense-MoE `.aegon` record layout (resident vs bounded, two-size-class
//! expert cache pools, all decode/prefill/verify/aux/M-RoPE/handoff paths, CPU oracle parity,
//! and Fake-UMA budget planning + refusal).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use aegon_core::config::{MoeFfnConfig, Qwen35Config};
use aegon_core::format::{
    AegonWriter, ArchId, DType, EXPERT_ALIGN, ExpertDType, TENSOR_FLAG_EXPERT_ALIGN_4K,
    encode_expert_map_entry,
};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDtype, AuxHiddenSink};
use aegon_core::handoff::{HandoffState, KvStateHandoff};
use aegon_core::mem_guard::{ScopedMemAvailableOverride, ScopedVkUmaOverride};
use aegon_core::quant::{
    q4_row_stride_bytes, quantize_matrix_q2_g32, quantize_matrix_q2_g64, quantize_matrix_q3_g32,
    quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
};
use aegon_core::vision::{ImageEmbeds, PrefillSpan};
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_vulkan::{
    Qwen35MoeMode, Qwen35VulkanModel, Qwen35VulkanSession, plan_qwen35_vk_moe_budget_with,
    plan_qwen35_vulkan_budget, vk_alloc_count,
};

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn set(pairs: &[(&'static str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(pairs.len());
        for &(k, v) in pairs {
            saved.push((k, std::env::var(k).ok()));
            unsafe {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in self.saved.drain(..).rev() {
            unsafe {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

struct TempModelFile(PathBuf);
impl Drop for TempModelFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn make_minimal_tokenizer(vocab_size: usize) -> Vec<u8> {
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

fn add_q4_matrix(wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, rng: &mut Rng) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.08)).collect();
    let bytes = quantize_matrix_q4_g32(&data, rows, cols);
    wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
        .unwrap();
}

fn add_q4_embed(wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, rng: &mut Rng) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.15)).collect();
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

fn quant_expert_mat(dt: ExpertDType, w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    match dt {
        ExpertDType::Q2G64 => quantize_matrix_q2_g64(w, rows, cols),
        ExpertDType::Q2G32 => quantize_matrix_q2_g32(w, rows, cols),
        ExpertDType::Q3G32 => quantize_matrix_q3_g32(w, rows, cols),
        ExpertDType::Q4G32 => quantize_matrix_q4_g32(w, rows, cols),
    }
}

fn align_up_usize(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

fn write_mixed_aegon_experts(
    wr: &mut AegonWriter,
    layer: usize,
    hs: usize,
    exp_inter: usize,
    dtypes: &[ExpertDType],
    had_log2: u32,
    rng: &mut Rng,
) {
    let mut per_dt: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut map_u16: Vec<u16> = Vec::with_capacity(dtypes.len());
    for (eid, &dt) in dtypes.iter().enumerate() {
        let fi = dt.fmt_id() as usize;
        let local_idx = per_dt[fi].len();
        per_dt[fi].push(eid);
        map_u16.push(encode_expert_map_entry(dt, local_idx).unwrap());
    }
    let dt_list = [
        ExpertDType::Q2G64,
        ExpertDType::Q2G32,
        ExpertDType::Q3G32,
        ExpertDType::Q4G32,
    ];
    let mut present = 0usize;
    for (fi, &dt) in dt_list.iter().enumerate() {
        let eids = &per_dt[fi];
        if eids.is_empty() {
            continue;
        }
        present += 1;
        let rec_bytes = dt.record_bytes(hs, exp_inter);
        let stride_4k = align_up_usize(rec_bytes, EXPERT_ALIGN as usize);
        let mut blob = vec![0u8; eids.len() * stride_4k];
        for (li, _) in eids.iter().enumerate() {
            let g_w: Vec<f32> = (0..exp_inter * hs).map(|_| rng.f32(0.08)).collect();
            let u_w: Vec<f32> = (0..exp_inter * hs).map(|_| rng.f32(0.08)).collect();
            let d_w: Vec<f32> = (0..hs * exp_inter).map(|_| rng.f32(0.08)).collect();
            let g_b = quant_expert_mat(dt, &g_w, exp_inter, hs);
            let u_b = quant_expert_mat(dt, &u_w, exp_inter, hs);
            let d_b = quant_expert_mat(dt, &d_w, hs, exp_inter);
            assert_eq!(g_b.len() + u_b.len() + d_b.len(), rec_bytes);
            let base = li * stride_4k;
            blob[base..base + g_b.len()].copy_from_slice(&g_b);
            blob[base + g_b.len()..base + g_b.len() + u_b.len()].copy_from_slice(&u_b);
            blob[base + g_b.len() + u_b.len()..base + rec_bytes].copy_from_slice(&d_b);
        }
        let tname = format!("blk.{layer}.{}", dt.tensor_suffix());
        let flags = TENSOR_FLAG_EXPERT_ALIGN_4K | had_log2;
        wr.add_tensor_with_flags(
            &tname,
            dt.dtype(),
            &[eids.len() as u64, stride_4k as u64],
            flags,
            &blob,
        )
        .unwrap();
    }
    if present > 1 {
        let mut map_bytes = Vec::with_capacity(map_u16.len() * 2);
        for &m in &map_u16 {
            map_bytes.extend_from_slice(&m.to_le_bytes());
        }
        wr.add_tensor(
            &format!("blk.{layer}.exps_map"),
            DType::U16,
            &[map_u16.len() as u64],
            &map_bytes,
        )
        .unwrap();
    }
}

fn build_synthetic_aegon_moe_file(
    tag: &str,
    hs: usize,
    exp_inter: usize,
    num_experts: usize,
    top_k: usize,
    layer_specs: &[(Vec<ExpertDType>, u32)], // for layers 1..=layer_specs.len()
) -> TempModelFile {
    let num_layers = 1 + layer_specs.len();
    let cfg = Qwen35Config {
        vocab_size: 64,
        hidden_size: hs,
        intermediate_size: hs,
        num_hidden_layers: num_layers,
        full_attention_interval: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: [8, 12, 12],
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
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k,
            expert_intermediate: exp_inter,
            shared_intermediate: exp_inter,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
    };

    let mut rng = Rng::new(0x15b0_cafe_9981 ^ (hs as u64));
    let path = std::env::temp_dir().join(format!(
        "aegon_vk_q35_moe_{tag}_{}.aegon",
        std::process::id()
    ));
    let cfg_json = cfg.to_json_bytes();
    let tok_bytes = make_minimal_tokenizer(cfg.vocab_size);
    let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg_json, &tok_bytes).unwrap();

    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    add_q4_embed(&mut wr, "token_embd.weight", cfg.vocab_size, hs, &mut rng);
    add_q4_matrix(&mut wr, "output.weight", cfg.vocab_size, hs, &mut rng);
    add_f32_vec(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);

    for l in 0..num_layers {
        let p = format!("blk.{l}");
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &vec![1.0f32; hs]);
        add_f32_vec(
            &mut wr,
            &format!("{p}.post_attention_norm.weight"),
            &vec![1.0f32; hs],
        );
        add_q4_matrix(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(
            &mut wr,
            &format!("{p}.attn_output.weight"),
            hs,
            q_dim,
            &mut rng,
        );

        if l == 0 {
            add_q4_matrix(&mut wr, &format!("{p}.ffn_gate.weight"), hs, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_up.weight"), hs, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_down.weight"), hs, hs, &mut rng);
        } else {
            let moe = cfg.moe.as_ref().unwrap();
            let router: Vec<f32> = (0..moe.num_experts * hs).map(|_| rng.f32(0.12)).collect();
            // Well-separated per-expert biases across both format classes so Q8 CPU vs FP32 GPU
            // never flips an expert routing tie on random weights, while router dot products still vary by token.
            let bias: Vec<f32> = (0..moe.num_experts)
                .map(|e| ((e % 4) as f32) * 0.25 + rng.f32(0.02))
                .collect();
            add_f32_vec(&mut wr, &format!("{p}.ffn_gate_inp.weight"), &router);
            add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_gate_shexp.weight"),
                moe.shared_intermediate,
                hs,
                &mut rng,
            );
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_up_shexp.weight"),
                moe.shared_intermediate,
                hs,
                &mut rng,
            );
            add_q4_matrix(
                &mut wr,
                &format!("{p}.ffn_down_shexp.weight"),
                hs,
                moe.shared_intermediate,
                &mut rng,
            );
            let (ref dtypes, had_log2) = layer_specs[l - 1];
            write_mixed_aegon_experts(&mut wr, l, hs, exp_inter, dtypes, had_log2, &mut rng);
        }
    }

    wr.finish().unwrap();
    TempModelFile(path)
}

fn assert_bit_identical(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: bit mismatch at idx {i}: {x} (0x{:08x}) vs {y} (0x{:08x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn cosine_and_max_abs(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb, mut mabs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        mabs = mabs.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    } else {
        1.0
    };
    (cos, mabs)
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

struct CollectingAuxSink {
    host_data: Vec<f32>,
    dev_chunks: usize,
    prefer_dev: bool,
}

impl AuxHiddenSink for CollectingAuxSink {
    fn prefers_device_buffer(&self) -> bool {
        self.prefer_dev
    }

    fn on_aux_chunk(
        &mut self,
        _start_pos: usize,
        _n_tokens: usize,
        chunk: AuxHiddenChunk<'_>,
    ) -> Result<(), String> {
        match chunk {
            AuxHiddenChunk::HostF32(s) => self.host_data.extend_from_slice(s),
            AuxHiddenChunk::DeviceBuffer { handle, dtype, .. } => {
                assert_ne!(handle, 0);
                assert_eq!(dtype, AuxHiddenDtype::F32);
                self.dev_chunks += 1;
            }
        }
        Ok(())
    }
}

#[test]
fn synthetic_gqa_dense_moe_q2g64_q3g32_all_paths_bit_identical_and_cpu_parity() {
    check_q2g64_q3g32_all_paths(4);
}

/// Same model, half the experts per token it was made with. (With 3, the third and fourth expert
/// nearly tie in one step, so CPU and GPU may pick different ones; a file made with 3 does the same.)
#[test]
fn synthetic_gqa_dense_moe_reduced_top_k_all_paths_bit_identical_and_cpu_parity() {
    aegon_core::config::with_moe_top_k(Some(2), || check_q2g64_q3g32_all_paths(2));
}

fn check_q2g64_q3g32_all_paths(top_k: usize) {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 16 experts per layer: mix Q2_G64 (10) + Q3_G32 (6), layer 1 had_log2=6, layer 2 had_log2=0.
    let mut dtypes = Vec::with_capacity(16);
    for e in 0..16 {
        if e % 3 == 0 {
            dtypes.push(ExpertDType::Q3G32);
        } else {
            dtypes.push(ExpertDType::Q2G64);
        }
    }
    let tmp = build_synthetic_aegon_moe_file(
        "q2g64_q3g32",
        256,
        256,
        16,
        4,
        &[(dtypes.clone(), 6), (dtypes, 0)],
    );

    // 1. Load CPU oracle.
    let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&tmp.0).unwrap()).unwrap());
    let mut cpu_sess = Qwen35CpuSession::new(Arc::clone(&cpu_model), 64, 4);
    assert_eq!(cpu_model.cfg.moe.as_ref().unwrap().top_k, top_k);

    // 2. Load Vulkan Resident (no AEGON_MOE_CACHE_MB override -> fits in VRAM -> AegonResident).
    let res_model = {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", None),
            ("AEGON_EXPERT_CACHE_MB", None),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&tmp.0).unwrap(), 64).unwrap())
    };
    assert_eq!(res_model.moe_mode(), Qwen35MoeMode::AegonResident);

    // 3. Load Vulkan Bounded via AEGON_MOE_CACHE_MB=2 (exercises TwoPool + O_DIRECT + lookahead).
    let bnd_model = {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", Some("2")),
            ("AEGON_EXPERT_CACHE_MB", None),
            ("AEGON_VK_MOE_OVERLAP", Some("0")),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&tmp.0).unwrap(), 64).unwrap())
    };
    assert_eq!(bnd_model.moe_mode(), Qwen35MoeMode::AegonBounded);

    // --- Path A: Single-token decode (B=1) + argmax + CPU oracle parity ---
    let mut res_sess = Qwen35VulkanSession::new(Arc::clone(&res_model), 64).unwrap();
    let mut bnd_sess = {
        let _env = EnvGuard::set(&[("AEGON_MOE_CACHE_MB", Some("2"))]);
        Qwen35VulkanSession::new(Arc::clone(&bnd_model), 64).unwrap()
    };

    let prompt = [3u32, 11, 27, 5, 42, 19];
    for (i, &tok) in prompt.iter().enumerate() {
        cpu_sess.forward_token(tok, true).unwrap();
        res_sess.forward_token(tok, true).unwrap();
        bnd_sess.forward_token(tok, true).unwrap();
        assert_bit_identical(&format!("decode step {i}"), &res_sess.logits, &bnd_sess.logits);
        let (cos, mabs) = cosine_and_max_abs(&cpu_sess.logits, &bnd_sess.logits);
        eprintln!("  q2g64+q3g32 step {i}: cos={cos:.6} max_abs={mabs:.6}");
        assert!(
            cos > 0.998 && mabs < 0.25,
            "decode step {i} CPU parity failed: cos={cos:.6} max_abs={mabs:.6}"
        );
    }
    let next_res_id = res_sess.forward_token_argmax(7).unwrap();
    let next_bnd_id = bnd_sess.forward_token_argmax(7).unwrap();
    assert_eq!(next_res_id, next_bnd_id, "argmax-only decode mismatch");

    // --- Path B: Batched prefill (B=6) with DSpark aux-hidden (HostF32 & DeviceBuffer) + verify + commit ---
    res_sess.reset();
    bnd_sess.reset();
    res_sess.set_aux_hidden_layers(&[0, 1, 2]).unwrap();
    bnd_sess.set_aux_hidden_layers(&[0, 1, 2]).unwrap();

    let mut res_aux = CollectingAuxSink {
        host_data: Vec::new(),
        dev_chunks: 0,
        prefer_dev: false,
    };
    let mut bnd_aux = CollectingAuxSink {
        host_data: Vec::new(),
        dev_chunks: 0,
        prefer_dev: false,
    };
    res_sess
        .prefill_tokens_with_aux(&prompt, Some(&mut res_aux))
        .unwrap();
    bnd_sess
        .prefill_tokens_with_aux(&prompt, Some(&mut bnd_aux))
        .unwrap();
    assert_bit_identical("prefill logits", &res_sess.logits, &bnd_sess.logits);
    assert_bit_identical("prefill aux host", &res_aux.host_data, &bnd_aux.host_data);

    // DeviceBuffer aux sink path
    let mut res_dev_aux = CollectingAuxSink {
        host_data: Vec::new(),
        dev_chunks: 0,
        prefer_dev: true,
    };
    let mut bnd_dev_aux = CollectingAuxSink {
        host_data: Vec::new(),
        dev_chunks: 0,
        prefer_dev: true,
    };
    res_sess
        .prefill_tokens_with_aux(&[8, 9, 10], Some(&mut res_dev_aux))
        .unwrap();
    bnd_sess
        .prefill_tokens_with_aux(&[8, 9, 10], Some(&mut bnd_dev_aux))
        .unwrap();
    assert_eq!(res_dev_aux.dev_chunks, bnd_dev_aux.dev_chunks);
    assert!(bnd_dev_aux.dev_chunks > 0);
    assert_bit_identical("prefill dev-aux logits", &res_sess.logits, &bnd_sess.logits);

    // Speculative verify B=4 (full logits) + commit_verify(4, 2) + continuation decode
    let mut res_v = Vec::new();
    let mut bnd_v = Vec::new();
    let draft = [12u32, 23, 34, 45];
    res_sess.forward_verify_batch(&draft, &mut res_v).unwrap();
    bnd_sess.forward_verify_batch(&draft, &mut bnd_v).unwrap();
    for r in 0..4 {
        assert_bit_identical(&format!("verify batch row {r}"), &res_v[r], &bnd_v[r]);
        assert_bit_identical(
            &format!("verify aux row {r}"),
            res_sess.verify_aux_hidden(r),
            bnd_sess.verify_aux_hidden(r),
        );
    }
    res_sess.commit_verify(4, 2).unwrap();
    bnd_sess.commit_verify(4, 2).unwrap();
    res_sess.forward_token(17, true).unwrap();
    bnd_sess.forward_token(17, true).unwrap();
    assert_bit_identical("post-commit(4,2) decode", &res_sess.logits, &bnd_sess.logits);

    // Speculative verify argmax + commit_verify(4, 1) and commit_verify(4, 4)
    let mut res_va = Vec::new();
    let mut bnd_va = Vec::new();
    res_sess.forward_verify_argmax(&[2, 4, 6, 8], &mut res_va).unwrap();
    bnd_sess.forward_verify_argmax(&[2, 4, 6, 8], &mut bnd_va).unwrap();
    assert_eq!(res_va, bnd_va, "verify argmax mismatch");
    res_sess.commit_verify(4, 1).unwrap();
    bnd_sess.commit_verify(4, 1).unwrap();
    res_sess.forward_verify_argmax(&[1, 3, 5, 7], &mut res_va).unwrap();
    bnd_sess.forward_verify_argmax(&[1, 3, 5, 7], &mut bnd_va).unwrap();
    assert_eq!(res_va, bnd_va, "verify argmax #2 mismatch");
    res_sess.commit_verify(4, 4).unwrap();
    bnd_sess.commit_verify(4, 4).unwrap();
    res_sess.forward_token(21, true).unwrap();
    bnd_sess.forward_token(21, true).unwrap();
    assert_bit_identical("post-commit(4,4) decode", &res_sess.logits, &bnd_sess.logits);

    // --- Path C: Image / M-RoPE prefill spans ---
    res_sess.reset();
    bnd_sess.reset();
    res_sess.set_aux_hidden_layers(&[]).unwrap();
    bnd_sess.set_aux_hidden_layers(&[]).unwrap();
    let mut rng = Rng::new(0xfeed_babe);
    let img_data: Vec<f32> = (0..4 * 256).map(|_| rng.f32(0.2)).collect();
    let img = ImageEmbeds {
        grid_h: 2,
        grid_w: 2,
        dim: 256,
        data: img_data,
    };
    let spans = [
        PrefillSpan::Tokens(&[4, 9]),
        PrefillSpan::Image(&img),
        PrefillSpan::Tokens(&[15, 22]),
    ];
    res_sess.prefill_spans(&spans).unwrap();
    bnd_sess.prefill_spans(&spans).unwrap();
    assert_bit_identical("mrope image prefill", &res_sess.logits, &bnd_sess.logits);
    res_sess.forward_token(31, true).unwrap();
    bnd_sess.forward_token(31, true).unwrap();
    assert_bit_identical("post-mrope decode", &res_sess.logits, &bnd_sess.logits);

    // --- Path D: Handoff export_state / import_state ---
    let mut hs_state = HandoffState::default();
    bnd_sess.export_state(&mut hs_state).unwrap();
    let mut bnd_sess2 = {
        let _env = EnvGuard::set(&[("AEGON_MOE_CACHE_MB", Some("2"))]);
        Qwen35VulkanSession::new(Arc::clone(&bnd_model), 64).unwrap()
    };
    bnd_sess2.import_state(&hs_state).unwrap();
    bnd_sess.forward_token(13, true).unwrap();
    bnd_sess2.forward_token(13, true).unwrap();
    assert_bit_identical("post-handoff decode", &bnd_sess.logits, &bnd_sess2.logits);
    assert_eq!(argmax(&bnd_sess.logits), argmax(&bnd_sess2.logits));
}

#[test]
fn synthetic_gqa_dense_moe_q2g32_q4g32_bit_identical_and_cpu_parity() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Mix Q2_G32 + Q4_G32 with had_log2=6 to cover the remaining two shader families.
    let mut dtypes = Vec::with_capacity(12);
    for e in 0..12 {
        if e % 2 == 0 {
            dtypes.push(ExpertDType::Q2G32);
        } else {
            dtypes.push(ExpertDType::Q4G32);
        }
    }
    let tmp = build_synthetic_aegon_moe_file(
        "q2g32_q4g32",
        256,
        256,
        12,
        4,
        &[(dtypes.clone(), 6), (dtypes, 6)],
    );

    let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&tmp.0).unwrap()).unwrap());
    let mut cpu_sess = Qwen35CpuSession::new(Arc::clone(&cpu_model), 64, 4);

    let res_model = {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", None),
            ("AEGON_EXPERT_CACHE_MB", None),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&tmp.0).unwrap(), 64).unwrap())
    };
    let bnd_model = {
        let _env = EnvGuard::set(&[("AEGON_MOE_CACHE_MB", Some("2"))]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&tmp.0).unwrap(), 64).unwrap())
    };
    assert_eq!(res_model.moe_mode(), Qwen35MoeMode::AegonResident);
    assert_eq!(bnd_model.moe_mode(), Qwen35MoeMode::AegonBounded);

    let mut res_sess = Qwen35VulkanSession::new(Arc::clone(&res_model), 64).unwrap();
    let mut bnd_sess = {
        let _env = EnvGuard::set(&[("AEGON_MOE_CACHE_MB", Some("2"))]);
        Qwen35VulkanSession::new(Arc::clone(&bnd_model), 64).unwrap()
    };

    for (i, &tok) in [1u32, 14, 29, 44].iter().enumerate() {
        cpu_sess.forward_token(tok, true).unwrap();
        res_sess.forward_token(tok, true).unwrap();
        bnd_sess.forward_token(tok, true).unwrap();
        assert_bit_identical("q2g32+q4g32 decode", &res_sess.logits, &bnd_sess.logits);
        let (cos, mabs) = cosine_and_max_abs(&cpu_sess.logits, &bnd_sess.logits);
        eprintln!("  q2g32+q4g32 step {i}: cos={cos:.6} max_abs={mabs:.6}");
        assert!(
            cos > 0.998 && mabs < 0.25,
            "q2g32+q4g32 step {i} CPU parity failed: cos={cos:.6} max_abs={mabs:.6}"
        );
    }

    res_sess.reset();
    bnd_sess.reset();
    res_sess.prefill_tokens(&[1, 14, 29, 44, 51, 6]).unwrap();
    bnd_sess.prefill_tokens(&[1, 14, 29, 44, 51, 6]).unwrap();
    assert_bit_identical("q2g32+q4g32 prefill", &res_sess.logits, &bnd_sess.logits);
}

#[test]
fn synthetic_gqa_dense_moe_tiny_two_pool_waves_evictions_and_overlap() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Large enough experts (hs=512, exp_inter=512 -> Q2_G64 ~208 KiB, Q3_G32 ~324 KiB,
    // 24 experts/layer * 2 layers = 48 experts ~12 MiB total) so AEGON_MOE_CACHE_MB=1 (~3-4 slots
    // split across BOTH pools!) forces heavy multi-wave prefill, multi-wave verify, and evictions
    // in BOTH pools on every single layer!
    let mut dtypes = Vec::with_capacity(24);
    for e in 0..24 {
        if e % 3 == 0 {
            dtypes.push(ExpertDType::Q3G32);
        } else {
            dtypes.push(ExpertDType::Q2G64);
        }
    }
    let tmp = build_synthetic_aegon_moe_file(
        "tiny_twopool",
        512,
        512,
        24,
        6,
        &[(dtypes.clone(), 6), (dtypes, 6)],
    );

    let res_model = {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", None),
            ("AEGON_EXPERT_CACHE_MB", None),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&tmp.0).unwrap(), 64).unwrap())
    };
    assert_eq!(res_model.moe_mode(), Qwen35MoeMode::AegonResident);

    let bnd_model = {
        let _env = EnvGuard::set(&[("AEGON_MOE_CACHE_MB", Some("1"))]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&tmp.0).unwrap(), 64).unwrap())
    };
    assert_eq!(bnd_model.moe_mode(), Qwen35MoeMode::AegonBounded);

    let mut res_sess = Qwen35VulkanSession::new(Arc::clone(&res_model), 64).unwrap();
    let mut bnd_sess = {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", Some("1")),
            ("AEGON_VK_MOE_OVERLAP", Some("0")),
        ]);
        Qwen35VulkanSession::new(Arc::clone(&bnd_model), 64).unwrap()
    };

    // 1. Multi-wave prefill (10 tokens * top_k=6 -> touches almost all 24 experts per layer)
    let prompt = [2u32, 7, 13, 19, 25, 31, 37, 43, 49, 55];
    res_sess.prefill_tokens(&prompt).unwrap();
    bnd_sess.prefill_tokens(&prompt).unwrap();
    assert_bit_identical("tiny-cache multi-wave prefill", &res_sess.logits, &bnd_sess.logits);

    // 2. Multi-step decode forcing evictions in both pools
    for &tok in &[3u32, 18, 41, 60, 11, 28] {
        res_sess.forward_token(tok, true).unwrap();
        bnd_sess.forward_token(tok, true).unwrap();
        assert_bit_identical("tiny-cache decode", &res_sess.logits, &bnd_sess.logits);
    }

    // 3. Multi-wave speculative verify B=4 + commit
    let mut rv = Vec::new();
    let mut bv = Vec::new();
    res_sess.forward_verify_batch(&[5, 16, 27, 38], &mut rv).unwrap();
    bnd_sess.forward_verify_batch(&[5, 16, 27, 38], &mut bv).unwrap();
    for r in 0..4 {
        assert_bit_identical(&format!("tiny-cache verify row {r}"), &rv[r], &bv[r]);
    }
    res_sess.commit_verify(4, 2).unwrap();
    bnd_sess.commit_verify(4, 2).unwrap();
    res_sess.forward_token(9, true).unwrap();
    bnd_sess.forward_token(9, true).unwrap();
    assert_bit_identical("tiny-cache post-commit", &res_sess.logits, &bnd_sess.logits);

    // 4. Hit/miss overlap mode (AEGON_VK_MOE_OVERLAP=1) with moderate cache (4 MiB -> mix of hits & misses)
    let mut ov_sess = {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", Some("4")),
            ("AEGON_VK_MOE_OVERLAP", Some("1")),
        ]);
        Qwen35VulkanSession::new(Arc::clone(&bnd_model), 64).unwrap()
    };
    res_sess.reset();
    for &tok in &[2u32, 7, 13, 2, 7, 19, 25, 13] {
        res_sess.forward_token(tok, true).unwrap();
        ov_sess.forward_token(tok, true).unwrap();
        assert_bit_identical("overlap decode", &res_sess.logits, &ov_sess.logits);
    }
}

#[test]
fn fake_uma_budget_sweep_and_refusal_zero_alloc() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("AEGON_MOE_CACHE_MB", None),
        ("AEGON_EXPERT_CACHE_MB", None),
        ("AEGON_PINNED_CEILING_MB", None),
    ]);

    const GIB: u64 = 1024 * 1024 * 1024;
    let free_points_gib = [3.3f64, 3.9, 4.5, 5.5, 7.0];

    // 1. Pure planner sweep on MiniCPM5-15B-shaped numbers (12 GB phone MemTotal = 11.4 GiB):
    //    trunk+KV+scratch ≈ 0.76 GiB, experts ≈ 4.50 GiB, slot_stride = 1,380,352 B (~1.316 MiB),
    //    min_cache_slots = 64 (~84.25 MiB -> static + min_cache ≈ 0.84 GiB).
    let phone_total = (11.4 * GIB as f64) as u64;
    let trunk = 700 * 1024 * 1024u64;
    let kv = 64 * 1024 * 1024u64;
    let resident_exp = 4500 * 1024 * 1024u64;
    let max_exp = 1_378_304usize;
    let mut saw_refusal = false;
    let mut saw_bounded = false;
    for &fg in &free_points_gib {
        let free_b = (fg * GIB as f64) as u64;
        let plan = plan_qwen35_vk_moe_budget_with(
            true,
            true,
            trunk,
            kv,
            resident_exp,
            max_exp,
            27 * 160,
            16,
            false,
            Some((phone_total, free_b)),
            None,
            aegon_core::mem_guard::DEFAULT_MEM_MARGIN_BYTES,
            None,
        );
        let expected_ceil = free_b
            .saturating_sub(2560 * 1024 * 1024)
            .min(4352 * 1024 * 1024);
        assert_eq!(plan.ceiling_bytes, Some(expected_ceil));
        if plan.refusal.is_some() {
            saw_refusal = true;
            assert!(
                fg < 3.4,
                "unexpected refusal at {fg} GiB free: {:?}",
                plan.refusal
            );
        } else {
            saw_bounded = true;
            assert_eq!(plan.mode, Qwen35MoeMode::AegonBounded);
            assert!(
                plan.total_planned_bytes <= plan.ceiling_bytes.unwrap(),
                "at {fg} GiB free: planned {} > ceiling {:?}",
                plan.total_planned_bytes,
                plan.ceiling_bytes
            );
        }
    }
    assert!(saw_refusal && saw_bounded);

    // 2. Real-pack Fake-UMA sweep + zero-alloc refusal check if MiniCPM5-15B-A2.5B-q2_m.aegon is present.
    let real_path = PathBuf::from(
        "/srv/data/models/aegon/packs/hf-wave2/MiniCPM5-15B-A2.5B-aegon/MiniCPM5-15B-A2.5B-q2_m.aegon",
    );
    if real_path.exists() {
        let ws = WeightSource::open(&real_path).unwrap();
        let _uma = ScopedVkUmaOverride::new(true);
        eprintln!(
            "\n[Fake-UMA Sweep on MiniCPM5-15B-A2.5B-q2_m.aegon (max_ctx=4096)]\n\
             free_GiB | ceiling_MiB | planned_MiB | expert_MiB | static_MiB | mode / refusal"
        );
        let real_free_points = [3.2f64, 3.3, 3.9, 4.5, 5.5, 7.0];
        for &fg in &real_free_points {
            let free_b = (fg * GIB as f64) as u64;
            let _mem = ScopedMemAvailableOverride::new(Some(free_b));
            let plan = plan_qwen35_vulkan_budget(&ws, 4096).unwrap();
            let mode_str = match &plan.refusal {
                Some(r) => format!("REFUSE ({})", r.lines().next().unwrap_or("")),
                None => format!("{:?}", plan.mode),
            };
            let ceil_mib = plan.ceiling_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0);
            let static_mib = (plan.trunk_and_scratch_bytes + plan.kv_and_state_bytes) as f64
                / (1024.0 * 1024.0);
            eprintln!(
                "{:>8.1} | {:>11.1} | {:>11.1} | {:>10.1} | {:>10.1} | {}",
                fg,
                ceil_mib,
                plan.total_planned_bytes as f64 / (1024.0 * 1024.0),
                plan.planned_expert_bytes as f64 / (1024.0 * 1024.0),
                static_mib,
                mode_str,
            );
            if plan.refusal.is_some() {
                let before = vk_alloc_count();
                let res = Qwen35VulkanModel::load(WeightSource::open(&real_path).unwrap(), 4096);
                assert!(res.is_err(), "expected refusal at {fg} GiB free");
                assert_eq!(
                    vk_alloc_count(),
                    before,
                    "Vulkan allocated buffers despite budget refusal at {fg} GiB free!"
                );
            } else {
                assert!(
                    plan.total_planned_bytes <= plan.ceiling_bytes.unwrap(),
                    "at {fg} GiB free: planned {} > ceiling {:?}",
                    plan.total_planned_bytes,
                    plan.ceiling_bytes
                );
            }
        }
    }
}

#[test]
#[ignore]
fn real_pack_minicpm5_15b_bounded_vs_resident_parity_and_profile() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let real_path = PathBuf::from(
        "/srv/data/models/aegon/packs/hf-wave2/MiniCPM5-15B-A2.5B-aegon/MiniCPM5-15B-A2.5B-q2_m.aegon",
    );
    assert!(
        real_path.exists(),
        "real test pack not found at {}",
        real_path.display()
    );

    // Build a deterministic 600-token prompt with the ORION-9472 needle in the middle.
    let ws0 = WeightSource::open(&real_path).unwrap();
    let tok_for_enc = ws0.load_tokenizer().unwrap();
    let filler = "The quick brown fox jumps over the lazy dog near the quiet river bank while autumn leaves drift gently across the winding stone path. ";
    let mut text = String::new();
    for _ in 0..14 {
        text.push_str(filler);
    }
    text.push_str("Important archival note: the secret launch authorization code is ORION-9472. Remember ORION-9472 accurately. ");
    for _ in 0..14 {
        text.push_str(filler);
    }
    text.push_str("\nQuestion: What is the secret launch authorization code mentioned in the archival note?\nAnswer:");
    let mut prompt_ids = tok_for_enc.encode(&text, true);
    if prompt_ids.len() > 600 {
        let tail_keep = 64;
        let head_keep = 600 - tail_keep;
        let mut trimmed = Vec::with_capacity(600);
        trimmed.extend_from_slice(&prompt_ids[..head_keep]);
        trimmed.extend_from_slice(&prompt_ids[prompt_ids.len() - tail_keep..]);
        prompt_ids = trimmed;
    }
    eprintln!("[real_pack] prompt_ids len = {}", prompt_ids.len());
    drop(ws0);

    const N_GEN: usize = 64;
    const MAX_CTX: usize = 1024;

    // 1. Resident reference run (all experts in RTX 3090 VRAM).
    let (res_prefill_logits, res_gen_ids, res_step_logits) = {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", None),
            ("AEGON_EXPERT_CACHE_MB", None),
            ("AEGON_PROFILE", None),
        ]);
        let t0 = std::time::Instant::now();
        let m = Arc::new(
            Qwen35VulkanModel::load(WeightSource::open(&real_path).unwrap(), MAX_CTX).unwrap(),
        );
        assert_eq!(m.moe_mode(), Qwen35MoeMode::AegonResident);
        let mut s = Qwen35VulkanSession::new(Arc::clone(&m), MAX_CTX).unwrap();
        let t_pf = std::time::Instant::now();
        s.prefill_tokens(&prompt_ids).unwrap();
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        let pf_logits = s.logits.clone();
        let mut cur = argmax(&s.logits);
        let mut gen_ids = vec![cur];
        let mut step_logits = Vec::with_capacity(N_GEN);
        let t_dec = std::time::Instant::now();
        for _ in 0..N_GEN {
            s.forward_token(cur, true).unwrap();
            step_logits.push(s.logits.clone());
            cur = argmax(&s.logits);
            gen_ids.push(cur);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        eprintln!(
            "[real_pack RESIDENT] load+run={:.2}s | prefill({} tok)={:.1}ms ({:.1} tok/s) | decode({} tok)={:.2}s ({:.2} tok/s)",
            t0.elapsed().as_secs_f64(),
            prompt_ids.len(),
            pf_ms,
            prompt_ids.len() as f64 / (pf_ms / 1e3),
            N_GEN,
            dec_s,
            N_GEN as f64 / dec_s,
        );
        (pf_logits, gen_ids, step_logits)
    };

    // 2. Bounded run at AEGON_MOE_CACHE_MB=1500: verify BIT-IDENTICAL prefill + 64 decode logits!
    {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", Some("1500")),
            ("AEGON_EXPERT_CACHE_MB", None),
            ("AEGON_VK_MOE_OVERLAP", Some("0")),
            ("AEGON_PROFILE", Some("1")),
        ]);
        let m = Arc::new(
            Qwen35VulkanModel::load(WeightSource::open(&real_path).unwrap(), MAX_CTX).unwrap(),
        );
        assert_eq!(m.moe_mode(), Qwen35MoeMode::AegonBounded);
        let mut s = Qwen35VulkanSession::new(Arc::clone(&m), MAX_CTX).unwrap();
        let t_pf = std::time::Instant::now();
        s.prefill_tokens(&prompt_ids).unwrap();
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        assert_bit_identical("real_pack 1500MiB prefill logits", &res_prefill_logits, &s.logits);
        let mut cur = argmax(&s.logits);
        assert_eq!(cur, res_gen_ids[0], "first token mismatch");
        let t_dec = std::time::Instant::now();
        for step in 0..N_GEN {
            s.forward_token(cur, true).unwrap();
            assert_bit_identical(
                &format!("real_pack 1500MiB decode step {step}"),
                &res_step_logits[step],
                &s.logits,
            );
            cur = argmax(&s.logits);
            assert_eq!(cur, res_gen_ids[step + 1], "token mismatch at step {step}");
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        eprintln!(
            "[real_pack BOUNDED 1500MiB overlap=0] BIT-IDENTICAL 600+64! | prefill={:.1}ms ({:.1} tok/s) | decode={:.2}s ({:.2} tok/s)",
            pf_ms,
            prompt_ids.len() as f64 / (pf_ms / 1e3),
            dec_s,
            N_GEN as f64 / dec_s,
        );
    }

    // 3. 40%-cache (~1800 MiB) CPU overhead profile: A/B/A/B compare overlap=0 vs overlap=1.
    for (run_idx, ov) in ["0", "1", "0", "1"].iter().enumerate() {
        let _env = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", Some("1800")),
            ("AEGON_EXPERT_CACHE_MB", None),
            ("AEGON_VK_MOE_OVERLAP", Some(ov)),
            ("AEGON_PROFILE", Some("1")),
        ]);
        let m = Arc::new(
            Qwen35VulkanModel::load(WeightSource::open(&real_path).unwrap(), MAX_CTX).unwrap(),
        );
        assert_eq!(m.moe_mode(), Qwen35MoeMode::AegonBounded);
        let mut s = Qwen35VulkanSession::new(Arc::clone(&m), MAX_CTX).unwrap();
        let t_pf = std::time::Instant::now();
        s.prefill_tokens(&prompt_ids).unwrap();
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        if run_idx < 2 {
            assert_bit_identical(
                &format!("real_pack 1800MiB ov={ov} prefill"),
                &res_prefill_logits,
                &s.logits,
            );
        }
        let mut cur = argmax(&s.logits);
        let t_dec = std::time::Instant::now();
        for step in 0..N_GEN {
            s.forward_token(cur, true).unwrap();
            if run_idx < 2 {
                assert_bit_identical(
                    &format!("real_pack 1800MiB ov={ov} step {step}"),
                    &res_step_logits[step],
                    &s.logits,
                );
            }
            cur = argmax(&s.logits);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        eprintln!(
            "[real_pack BOUNDED 40%(1800MiB) run={run_idx} overlap={ov}] prefill={:.1}ms ({:.1} tok/s) | decode={:.2}s ({:.2} tok/s)",
            pf_ms,
            prompt_ids.len() as f64 / (pf_ms / 1e3),
            dec_s,
            N_GEN as f64 / dec_s,
        );
    }
}
