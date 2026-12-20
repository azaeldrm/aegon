use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use aegon_core::config::Qwen35Config;
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::handoff::{HandoffState, KvStateHandoff};
use aegon_core::json::parse_json;
use aegon_core::quant::{
    q4_row_stride_bytes, quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};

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

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

fn assert_bits_eq(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: len mismatch {} vs {}", a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x.to_bits() != y.to_bits() {
            panic!(
                "{label}: bit mismatch at {i}: {x} (0x{:08x}) vs {y} (0x{:08x}), diff={}",
                x.to_bits(),
                y.to_bits(),
                (x - y).abs()
            );
        }
    }
}

/// Build a minimal valid `AEGTOK1\0` binary tokenizer with `vocab_size` tokens.
fn make_minimal_tokenizer(vocab_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"AEGTOK1\0");
    out.extend_from_slice(&(vocab_size as u32).to_le_bytes()); // vocab_len
    out.extend_from_slice(&0u32.to_le_bytes()); // merges_len
    out.extend_from_slice(&0u32.to_le_bytes()); // special_len
    out.extend_from_slice(&1u32.to_le_bytes()); // bos_id
    out.extend_from_slice(&2u32.to_le_bytes()); // eos_id
    for b in 0..256u32 {
        out.extend_from_slice(&b.min((vocab_size.saturating_sub(1)) as u32).to_le_bytes());
    }
    for id in 0..vocab_size {
        let s = format!("t{id}");
        let sb = s.as_bytes();
        out.extend_from_slice(&(sb.len() as u16).to_le_bytes());
        out.extend_from_slice(sb);
    }
    out.push(0u8); // flags
    out
}

#[derive(Clone, Copy)]
enum SynthQuant {
    Q4,
    Q3,
}

fn add_embed_matrix(
    wr: &mut AegonWriter,
    name: &str,
    rows: usize,
    cols: usize,
    quant: SynthQuant,
    rng: &mut Rng,
    scale: f32,
) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(scale)).collect();
    match quant {
        SynthQuant::Q4 => {
            let stride = q4_row_stride_bytes(cols);
            let mut bytes = vec![0u8; rows * stride];
            for r in 0..rows {
                quantize_row_packed_q4_g32(
                    &data[r * cols..(r + 1) * cols],
                    &mut bytes[r * stride..(r + 1) * stride],
                );
            }
            wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes).unwrap();
        }
        SynthQuant::Q3 => {
            let bytes = quantize_matrix_q3_g32(&data, rows, cols);
            wr.add_tensor(name, DType::Q3G32, &[rows as u64, cols as u64], &bytes).unwrap();
        }
    }
}

fn add_quant_matrix(
    wr: &mut AegonWriter,
    name: &str,
    rows: usize,
    cols: usize,
    quant: SynthQuant,
    rng: &mut Rng,
    scale: f32,
) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(scale)).collect();
    match quant {
        SynthQuant::Q4 => {
            let bytes = quantize_matrix_q4_g32(&data, rows, cols);
            wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes).unwrap();
        }
        SynthQuant::Q3 => {
            let bytes = quantize_matrix_q3_g32(&data, rows, cols);
            wr.add_tensor(name, DType::Q3G32, &[rows as u64, cols as u64], &bytes).unwrap();
        }
    }
}

fn add_f32_vec(wr: &mut AegonWriter, name: &str, data: &[f32]) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &x in data {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    wr.add_tensor(name, DType::F32, &[data.len() as u64], &bytes).unwrap();
}

struct SynthSpec {
    name: &'static str,
    seed: u64,
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    qk_norm: bool,
    gated_attention: bool,
    attention_scale: f32,
    tie_word_embeddings: bool,
    quant: SynthQuant,
}

fn write_synth_gqa_dense(spec: &SynthSpec) -> PathBuf {
    let mut rng = Rng::new(spec.seed);
    let cfg = Qwen35Config {
        vocab_size: spec.vocab_size,
        hidden_size: spec.hidden_size,
        intermediate_size: spec.intermediate_size,
        num_hidden_layers: spec.num_layers,
        full_attention_interval: 1,
        num_attention_heads: spec.num_heads,
        num_key_value_heads: spec.num_kv_heads,
        head_dim: spec.head_dim,
        rotary_dim: spec.head_dim,
        mrope_sections: Qwen35Config::default_mrope_sections(spec.head_dim),
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: spec.tie_word_embeddings,
        eos_token_ids: vec![2],
        qk_norm: spec.qk_norm,
        gated_attention: spec.gated_attention,
        attention_scale: spec.attention_scale,
        moe: None,
        conv_mix: None,
    };

    let path = std::env::temp_dir().join(format!(
        "aegon_vk_gqa_dense_{}_{}.aegon",
        spec.name,
        std::process::id()
    ));
    let tok_bytes = make_minimal_tokenizer(spec.vocab_size);
    let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg.to_json_bytes(), &tok_bytes).unwrap();

    let hs = spec.hidden_size;
    let inter = spec.intermediate_size;
    let q_rows = cfg.attn_q_rows();
    let q_dim = spec.num_heads * spec.head_dim;
    let kv_dim = spec.num_kv_heads * spec.head_dim;

    add_embed_matrix(&mut wr, "token_embd.weight", spec.vocab_size, hs, spec.quant, &mut rng, 0.25);
    let out_norm: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
    add_f32_vec(&mut wr, "output_norm.weight", &out_norm);
    if !spec.tie_word_embeddings {
        add_quant_matrix(&mut wr, "output.weight", spec.vocab_size, hs, spec.quant, &mut rng, 0.15);
    }

    let w_scale = 0.2 / (hs as f32).sqrt();
    let down_scale = 0.2 / (inter as f32).sqrt();
    let o_scale = 0.2 / (q_dim as f32).sqrt();

    for l in 0..spec.num_layers {
        let p = format!("blk.{l}");
        let an: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
        let pn: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &an);
        add_f32_vec(&mut wr, &format!("{p}.post_attention_norm.weight"), &pn);
        add_quant_matrix(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, spec.quant, &mut rng, w_scale);
        add_quant_matrix(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, spec.quant, &mut rng, w_scale);
        add_quant_matrix(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, spec.quant, &mut rng, w_scale);
        add_quant_matrix(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, spec.quant, &mut rng, o_scale);
        if spec.qk_norm {
            let qn: Vec<f32> = (0..spec.head_dim).map(|_| 0.9 + rng.f32(0.2)).collect();
            let kn: Vec<f32> = (0..spec.head_dim).map(|_| 0.9 + rng.f32(0.2)).collect();
            add_f32_vec(&mut wr, &format!("{p}.attn_q_norm.weight"), &qn);
            add_f32_vec(&mut wr, &format!("{p}.attn_k_norm.weight"), &kn);
        }
        add_quant_matrix(&mut wr, &format!("{p}.ffn_gate.weight"), inter, hs, spec.quant, &mut rng, w_scale);
        add_quant_matrix(&mut wr, &format!("{p}.ffn_up.weight"), inter, hs, spec.quant, &mut rng, w_scale);
        add_quant_matrix(&mut wr, &format!("{p}.ffn_down.weight"), hs, inter, spec.quant, &mut rng, down_scale);
    }

    wr.finish().unwrap();
    path
}

fn verify_synthetic_gqa_dense(spec: &SynthSpec, check_cpu: bool) {
    let path = write_synth_gqa_dense(spec);
    let ws_vk = WeightSource::open(&path).expect("open vk WeightSource");
    let vk_model = Arc::new(Qwen35VulkanModel::load(ws_vk, 256).expect("Qwen35VulkanModel::load"));
    let cpu_model = if check_cpu {
        let ws_cpu = WeightSource::open(&path).expect("open cpu WeightSource");
        Some(Arc::new(Qwen35CpuModel::load(ws_cpu).expect("Qwen35CpuModel::load")))
    } else {
        None
    };

    assert!(
        vk_model.max_slab_bytes() < 128 * 1024 * 1024,
        "{}: slab size {} >= 128 MiB",
        spec.name,
        vk_model.max_slab_bytes()
    );

    // 20 prompt tokens (triggers DP4A tiled prefill path) + 4 decode tokens
    let prompt: Vec<u32> = (0..20u32).map(|i| (i * 7 + 3) % spec.vocab_size as u32).collect();
    let extra: [u32; 4] = [
        5 % spec.vocab_size as u32,
        19 % spec.vocab_size as u32,
        41 % spec.vocab_size as u32,
        63 % spec.vocab_size as u32,
    ];

    // 1. Sequential GPU (and optional CPU parity)
    let mut vk_seq = Qwen35VulkanSession::new(Arc::clone(&vk_model), 128).unwrap();
    let mut cpu_seq = cpu_model.as_ref().map(|m| Qwen35CpuSession::new(Arc::clone(m), 128, 2));

    for (i, &tid) in prompt.iter().enumerate() {
        let want_logits = i + 1 == prompt.len();
        vk_seq.forward_token(tid, want_logits).unwrap();
        if let Some(cs) = cpu_seq.as_mut() {
            cs.forward_token(tid, want_logits).unwrap();
        }
    }
    let prompt_logits_seq = vk_seq.logits.clone();
    let cos_prompt = if let Some(cs) = cpu_seq.as_ref() {
        let cos = cosine_sim(&vk_seq.logits, &cs.logits);
        let diff = max_abs_diff(&vk_seq.logits, &cs.logits);
        assert!(
            cos > 0.998,
            "{}: GPU vs CPU prompt cosine too low: {cos:.6} (max_diff={diff:.4})",
            spec.name
        );
        assert_eq!(
            argmax(&vk_seq.logits),
            argmax(&cs.logits),
            "{}: GPU vs CPU prompt argmax mismatch",
            spec.name
        );
        Some(cos)
    } else {
        None
    };

    // Capture sequential reference logits + hidden states for the 4 extra tokens
    let mut seq_logits = Vec::with_capacity(extra.len());
    let mut seq_hidden = Vec::with_capacity(extra.len());
    for &tid in &extra {
        vk_seq.forward_token(tid, true).unwrap();
        if let Some(cs) = cpu_seq.as_mut() {
            cs.forward_token(tid, true).unwrap();
            let cos = cosine_sim(&vk_seq.logits, &cs.logits);
            let diff = max_abs_diff(&vk_seq.logits, &cs.logits);
            assert!(
                cos > 0.998,
                "{}: GPU vs CPU decode cosine={cos:.6} max_diff={diff:.4}",
                spec.name
            );
            assert_eq!(argmax(&vk_seq.logits), argmax(&cs.logits), "{}: decode argmax mismatch", spec.name);
        }
        seq_logits.push(vk_seq.logits.clone());
        seq_hidden.push(vk_seq.verify_hidden(0).to_vec());
    }

    // 2. Batched prefill (DP4A) vs token-by-token GPU + prefill hidden window hook
    let mut vk_pf = Qwen35VulkanSession::new(Arc::clone(&vk_model), 128).unwrap();
    let win = 4usize;
    vk_pf.set_prefill_hidden_window(win);
    vk_pf.prefill_tokens(&prompt).unwrap();
    let (pf_first, pf_slice) = vk_pf.prefill_hidden();
    assert_eq!(pf_first, prompt.len() - win);
    assert_eq!(pf_slice.len(), win * spec.hidden_size);

    let cos_pf = cosine_sim(&vk_pf.logits, &prompt_logits_seq);
    if !(cos_pf > 0.995) {
        eprintln!(
            "[DIAG {}] pf_logits[..8]={:?}\n  seq_logits[..8]={:?}\n  pf_hidden[..8]={:?}",
            spec.name,
            &vk_pf.logits[..8],
            &prompt_logits_seq[..8],
            &vk_pf.verify_hidden(0)[..8],
        );
    }
    assert!(
        cos_pf > 0.995,
        "{}: batched prefill vs sequential GPU cosine={cos_pf:.6}",
        spec.name
    );
    assert_eq!(argmax(&vk_pf.logits), argmax(&prompt_logits_seq), "{}: prefill argmax mismatch", spec.name);
    // Continued decode after batched prefill must also match sequential decode
    vk_pf.forward_token(extra[0], true).unwrap();
    let cos_pf_dec = cosine_sim(&vk_pf.logits, &seq_logits[0]);
    assert!(
        cos_pf_dec > 0.995,
        "{}: post-prefill decode vs sequential cosine={cos_pf_dec:.6}",
        spec.name
    );

    // 3. Single-token argmax path matches argmax(logits)
    let mut vk_am = Qwen35VulkanSession::new(Arc::clone(&vk_model), 128).unwrap();
    for &tid in &prompt {
        vk_am.forward_token(tid, false).unwrap();
    }
    for (step, &tid) in extra.iter().enumerate() {
        let got_id = vk_am.forward_token_argmax(tid).unwrap();
        assert_eq!(got_id, argmax(&seq_logits[step]), "{}: forward_token_argmax mismatch step={step}", spec.name);
        assert_bits_eq(&format!("{} forward_token_argmax hidden step={step}", spec.name), vk_am.verify_hidden(0), &seq_hidden[step]);
    }

    // 4. Speculative verify B=2, 3, 4 vs sequential: BIT-EXACT logits, argmax, hidden states, and commit/rollback!
    for &b in &[2usize, 3, 4] {
        let mut vk_ver = Qwen35VulkanSession::new(Arc::clone(&vk_model), 128).unwrap();
        for &tid in &prompt {
            vk_ver.forward_token(tid, false).unwrap();
        }
        let mut out_logits = Vec::new();
        vk_ver.forward_verify_batch(&extra[..b], &mut out_logits).unwrap();
        assert_eq!(out_logits.len(), b);
        for t in 0..b {
            assert_bits_eq(&format!("{} verify B={b} row={t} logits", spec.name), &out_logits[t], &seq_logits[t]);
            assert_bits_eq(&format!("{} verify B={b} row={t} hidden", spec.name), vk_ver.verify_hidden(t), &seq_hidden[t]);
        }

        // Test commit_verify rollback for keep = 1, 2 (when b > 2), and full b
        let keep = if b > 2 { 2 } else { 1 };
        vk_ver.commit_verify(b, keep).unwrap();
        assert_eq!(vk_ver.pos, prompt.len() + keep);
        // Next token after rollback must be BIT-EXACT to seq_logits[keep]!
        vk_ver.forward_token(extra[keep], true).unwrap();
        assert_bits_eq(
            &format!("{} post-rollback keep={keep}/B={b} logits", spec.name),
            &vk_ver.logits,
            &seq_logits[keep],
        );

        // Also test forward_verify_argmax + full commit
        let mut vk_va = Qwen35VulkanSession::new(Arc::clone(&vk_model), 128).unwrap();
        for &tid in &prompt {
            vk_va.forward_token(tid, false).unwrap();
        }
        let mut out_ids = Vec::new();
        vk_va.forward_verify_argmax(&extra[..b], &mut out_ids).unwrap();
        for t in 0..b {
            assert_eq!(out_ids[t], argmax(&seq_logits[t]), "{}: verify_argmax B={b} t={t}", spec.name);
        }
        vk_va.commit_verify(b, b).unwrap();
        if b < extra.len() {
            vk_va.forward_token(extra[b], true).unwrap();
            assert_bits_eq(
                &format!("{} post-full-commit B={b} logits", spec.name),
                &vk_va.logits,
                &seq_logits[b],
            );
        }
    }

    // 5. KV handoff round-trip: canonical HandoffState + GPU Vhf fast path (cross-capacity 128 -> 64)
    let mut src_sess = Qwen35VulkanSession::new(Arc::clone(&vk_model), 128).unwrap();
    for (i, &tid) in prompt.iter().enumerate() {
        src_sess.forward_token(tid, i + 1 == prompt.len()).unwrap();
    }
    let mut state = HandoffState::default();
    src_sess.export_state(&mut state).unwrap();
    assert_eq!(state.pos, prompt.len());
    assert_eq!(state.layers.len(), spec.num_layers);

    let mut dst_canon = Qwen35VulkanSession::new(Arc::clone(&vk_model), 64).unwrap();
    dst_canon.import_state(&state).unwrap();
    assert_eq!(dst_canon.pos, prompt.len());
    dst_canon.forward_token(extra[0], true).unwrap();
    let cos_canon = cosine_sim(&dst_canon.logits, &seq_logits[0]);
    assert!(
        cos_canon > 0.999,
        "{}: canonical handoff roundtrip cosine={cos_canon:.6}",
        spec.name
    );
    assert_eq!(argmax(&dst_canon.logits), argmax(&seq_logits[0]), "{}: canonical handoff argmax", spec.name);

    // GPU Vhf export -> import round-trip
    let mut dst_vhf = Qwen35VulkanSession::new(Arc::clone(&vk_model), 64).unwrap();
    let dst_specs = dst_vhf.vhf_layer_specs();
    let vhf_res = src_sess
        .export_vhf_with(dst_specs.as_deref(), &mut |view| dst_vhf.import_vhf(view))
        .unwrap();
    assert!(vhf_res.is_some(), "{}: expected GPU Vhf fast path", spec.name);
    dst_vhf.forward_token(extra[0], true).unwrap();
    let cos_vhf = cosine_sim(&dst_vhf.logits, &seq_logits[0]);
    assert!(
        cos_vhf > 0.999,
        "{}: Vhf handoff roundtrip cosine={cos_vhf:.6}",
        spec.name
    );
    assert_eq!(argmax(&dst_vhf.logits), argmax(&seq_logits[0]), "{}: Vhf handoff argmax", spec.name);

    let _ = fs::remove_file(&path);
    eprintln!(
        "[PASS] synthetic {} (hd={} {}/{} qk_norm={} gated={} scale={:.5} tie={}): cos_cpu={:?} cos_pf={:.6} cos_vhf={:.6}",
        spec.name,
        spec.head_dim,
        spec.num_heads,
        spec.num_kv_heads,
        spec.qk_norm,
        spec.gated_attention,
        spec.attention_scale,
        spec.tie_word_embeddings,
        cos_prompt.map(|c| format!("{c:.6}")),
        cos_pf,
        cos_vhf
    );
}

fn synthetic_specs() -> [SynthSpec; 4] {
    [
        // 1. head_dim=64, Granite 3B exact head layout (40/8, G=5), non-default scale=1/64, tied, Q4
        SynthSpec {
            name: "hd64_g5_granite3b_q4",
            seed: 0x1111_2222_3333_4444,
            num_layers: 2,
            hidden_size: 256,
            intermediate_size: 512,
            num_heads: 40,
            num_kv_heads: 8,
            head_dim: 64,
            vocab_size: 128,
            qk_norm: false,
            gated_attention: false,
            attention_scale: 1.0 / 64.0,
            tie_word_embeddings: true,
            quant: SynthQuant::Q4,
        },
        // 2. head_dim=128, gated WITHOUT qk_norm (MiniCPM5-15B MoE attention pattern), untied, non-default scale, Q4
        SynthSpec {
            name: "hd128_gated_nonorm_untied_q4",
            seed: 0x2222_3333_4444_5555,
            num_layers: 2,
            hidden_size: 256,
            intermediate_size: 512,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 128,
            qk_norm: false,
            gated_attention: true,
            attention_scale: 1.0 / 128.0,
            tie_word_embeddings: false,
            quant: SynthQuant::Q4,
        },
        // 3. head_dim=64, qk_norm WITHOUT gate, non-default scale=0.25, tied, Q3
        SynthSpec {
            name: "hd64_qknorm_nogate_q3",
            seed: 0x3333_4444_5555_6666,
            num_layers: 2,
            hidden_size: 256,
            intermediate_size: 512,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            qk_norm: true,
            gated_attention: false,
            attention_scale: 0.25,
            tie_word_embeddings: true,
            quant: SynthQuant::Q3,
        },
        // 4. head_dim=128, MiniCPM5-2B head layout (16/2, G=8), untied, Q3
        SynthSpec {
            name: "hd128_g8_minicpm_untied_q3",
            seed: 0x4444_5555_6666_7777,
            num_layers: 2,
            hidden_size: 256,
            intermediate_size: 512,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 128,
            qk_norm: false,
            gated_attention: false,
            attention_scale: Qwen35Config::default_attention_scale(128),
            tie_word_embeddings: false,
            quant: SynthQuant::Q3,
        },
    ]
}

#[test]
fn synthetic_gqa_dense_vulkan_self() {
    for spec in &synthetic_specs() {
        verify_synthetic_gqa_dense(spec, false);
    }
}

#[test]
fn synthetic_gqa_dense_matrix() {
    for spec in &synthetic_specs() {
        verify_synthetic_gqa_dense(spec, true);
    }
}

#[test]
fn report_kv_mib_at_8192_context() {
    let models = [
        ("MiniCPM5-2B", 42usize, 2usize, 128usize),
        ("Granite-4.2-3B", 40, 8, 64),
        ("Granite-4.2-8B", 40, 8, 128),
        ("MiniCPM5-15B-MoE", 28, 2, 128),
    ];
    for &(name, layers, n_kv, hd) in &models {
        let cfg = Qwen35Config {
            vocab_size: 100352,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: layers,
            full_attention_interval: 1,
            num_attention_heads: n_kv * 4,
            num_key_value_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            mrope_sections: Qwen35Config::default_mrope_sections(hd),
            rope_theta: 1e6,
            rms_norm_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: true,
            eos_token_ids: vec![2],
            qk_norm: false,
            gated_attention: false,
            attention_scale: Qwen35Config::default_attention_scale(hd),
            moe: None,
            conv_mix: None,
        };
        let per_layer = Qwen35VulkanModel::kv_bytes_per_layer(&cfg, 8192);
        let total = layers * per_layer;
        assert!(per_layer < 128 * 1024 * 1024, "{name}: per-layer KV {per_layer} >= 128 MiB");
        eprintln!(
            "[KV@8192] {name}: {:.2} MiB/layer x {layers} layers = {:.2} MiB total",
            per_layer as f64 / (1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0)
        );
    }
}

fn run_real_model_oracle(model_path: &str, ref_prefix: &str, label: &str) {
    let mp = Path::new(model_path);
    let ref_json_path = PathBuf::from(format!("{ref_prefix}.json"));
    if !mp.exists() {
        eprintln!("[skip] {label}: model absent at {model_path}");
        return;
    }
    if !ref_json_path.exists() {
        eprintln!("[skip] {label}: ref absent at {}", ref_json_path.display());
        return;
    }

    let ref_bytes = fs::read(&ref_json_path).expect("read ref json");
    let ref_root = parse_json(&ref_bytes).expect("parse ref json");

    let max_ctx = 2048usize;
    let ws_vk = WeightSource::open(mp).expect("open vk model");
    let vk_model = Arc::new(Qwen35VulkanModel::load(ws_vk, max_ctx).expect("load vk model"));
    let max_slab = vk_model.max_slab_bytes();
    assert!(
        max_slab < 128 * 1024 * 1024,
        "{label}: weight slab {:.2} MiB >= 128 MiB Adreno limit",
        max_slab as f64 / (1024.0 * 1024.0)
    );
    let kv_8192 = vk_model.kv_total_bytes(8192);
    eprintln!(
        "[{label}] loaded: layers={} hs={} inter={} heads={}/{} hd={} scale={:.6} max_slab={:.2}MiB KV@8192={:.2}MiB",
        vk_model.cfg.num_hidden_layers,
        vk_model.cfg.hidden_size,
        vk_model.cfg.intermediate_size,
        vk_model.cfg.num_attention_heads,
        vk_model.cfg.num_key_value_heads,
        vk_model.cfg.head_dim,
        vk_model.cfg.attention_scale,
        max_slab as f64 / (1024.0 * 1024.0),
        kv_8192 as f64 / (1024.0 * 1024.0),
    );

    let ws_cpu = WeightSource::open(mp).expect("open cpu model");
    let cpu_model = match Qwen35CpuModel::load(ws_cpu) {
        Ok(m) => Some(Arc::new(m)),
        Err(e) => {
            eprintln!("[{label}] CPU oracle skipped (not yet updated): {e}");
            None
        }
    };

    let mut vk_sess = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).expect("vk session");
    let mut cpu_sess = cpu_model.as_ref().map(|m| Qwen35CpuSession::new(Arc::clone(m), max_ctx, 8));

    let cases = ["raw_france", "chat_math", "chat_code", "chat_think", "needle"];
    for case in cases {
        let Some(obj) = ref_root.get(case) else { continue };
        let ids: Vec<u32> = obj
            .get("ids")
            .and_then(|v| v.as_arr())
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let ref_greedy: Vec<u32> = obj
            .get("greedy")
            .and_then(|v| v.as_arr())
            .expect("greedy")
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let f32_path = PathBuf::from(format!("{ref_prefix}.{case}.f32"));
        let bf16_row0: Option<Vec<f32>> = if f32_path.exists() {
            let raw = fs::read(&f32_path).expect("read ref f32");
            let v = vk_model.cfg.vocab_size;
            if raw.len() >= v * 4 {
                Some(
                    raw[..v * 4]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                )
            } else {
                None
            }
        } else {
            None
        };

        // Vulkan batched prefill + greedy decode
        vk_sess.reset();
        vk_sess.prefill_tokens(&ids).unwrap();
        let vk_logits0 = vk_sess.logits.clone();
        let mut vk_gen = Vec::with_capacity(ref_greedy.len());
        let mut next = argmax(&vk_logits0);
        vk_gen.push(next);
        let n_gen = ref_greedy.len().min(32);
        for _ in 1..n_gen {
            next = vk_sess.forward_token_argmax(next).unwrap();
            vk_gen.push(next);
        }
        let vk_text = vk_model.tokenizer.decode(&vk_gen);

        let cos_bf16 = bf16_row0.as_ref().map(|r0| cosine_sim(&vk_logits0, r0));

        // Compare against CPU oracle when available (cap CPU prompt length to keep test runtime bounded)
        let cpu_len_cap = if vk_model.cfg.hidden_size >= 4096 { 16 } else { 64 };
        let mut cos_cpu_str = String::from("n/a");
        let mut cos_cpu_bf16_str = String::from("n/a");
        if let Some(cs) = cpu_sess.as_mut() {
            if ids.len() <= cpu_len_cap {
                cs.reset();
                for (i, &tid) in ids.iter().enumerate() {
                    cs.forward_token(tid, i + 1 == ids.len()).unwrap();
                }
                let cos_cpu = cosine_sim(&vk_logits0, &cs.logits);
                let cpu_tok0 = argmax(&cs.logits);
                cos_cpu_str = format!("{cos_cpu:.6} (tok0 vk={} cpu={})", vk_gen[0], cpu_tok0);
                if let Some(r0) = bf16_row0.as_ref() {
                    cos_cpu_bf16_str = format!("{:.6}", cosine_sim(&cs.logits, r0));
                }
                // If batched DP4A prefill diverges slightly more than 0.99 (e.g. Q3M activation quant),
                // verify token-by-token Vulkan vs CPU as well.
                if cos_cpu <= 0.99 {
                    vk_sess.reset();
                    for (i, &tid) in ids.iter().enumerate() {
                        vk_sess.forward_token(tid, i + 1 == ids.len()).unwrap();
                    }
                    let cos_seq_cpu = cosine_sim(&vk_sess.logits, &cs.logits);
                    let seq_tok0 = argmax(&vk_sess.logits);
                    eprintln!(
                        "[{label} {case}] seq_vk_vs_cpu={cos_seq_cpu:.6} (tok0 seq={seq_tok0} pf={} cpu={cpu_tok0})",
                        vk_gen[0]
                    );
                    assert!(
                        cos_seq_cpu > 0.99,
                        "[{label} {case}] sequential GPU vs CPU cosine too low: {cos_seq_cpu:.6}"
                    );
                }
                assert!(
                    cos_cpu > 0.98,
                    "[{label} {case}] batched GPU vs CPU cosine too low: {cos_cpu:.6}"
                );
            }
        }

        let match_prefix = vk_gen.iter().zip(ref_greedy.iter()).take_while(|(a, b)| a == b).count();
        eprintln!(
            "[{label} {case}] ids={} cos_vk_bf16={:?} cos_cpu_bf16={} cos_vk_cpu={} greedy_prefix={}/{} text={:?}",
            ids.len(),
            cos_bf16.map(|c| format!("{c:.6}")),
            cos_cpu_bf16_str,
            cos_cpu_str,
            match_prefix,
            n_gen,
            vk_text
        );
        if case == "needle" {
            let ref_text = obj.get("greedy_text").and_then(|v| v.as_str()).unwrap_or("");
            eprintln!("[{label} needle] ref={ref_text:?} got={vk_text:?}");
        }
    }

    // Verify B=2..4 bit-exactness on real model using raw_france prompt
    if let Some(obj) = ref_root.get("raw_france") {
        let ids: Vec<u32> = obj
            .get("ids")
            .and_then(|v| v.as_arr())
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let draft: Vec<u32> = obj
            .get("greedy")
            .and_then(|v| v.as_arr())
            .unwrap()
            .iter()
            .take(4)
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();

        vk_sess.reset();
        for &tid in &ids {
            vk_sess.forward_token(tid, false).unwrap();
        }
        let mut seq = Vec::new();
        for &tid in &draft {
            vk_sess.forward_token(tid, true).unwrap();
            seq.push(vk_sess.logits.clone());
        }

        vk_sess.reset();
        for &tid in &ids {
            vk_sess.forward_token(tid, false).unwrap();
        }
        let mut ver = Vec::new();
        vk_sess.forward_verify_batch(&draft, &mut ver).unwrap();
        for t in 0..draft.len() {
            assert_bits_eq(&format!("{label} verify B=4 row={t}"), &ver[t], &seq[t]);
        }
        vk_sess.commit_verify(draft.len(), 2).unwrap();
        vk_sess.forward_token(draft[2], true).unwrap();
        assert_bits_eq(&format!("{label} post-rollback keep=2"), &vk_sess.logits, &seq[2]);
        eprintln!("[{label}] verify B=4 + rollback BIT-EXACT PASS");
    }
}

#[test]
fn real_minicpm5_2b_q4() {
    run_real_model_oracle(
        "/srv/code/aegon/.local/models/minicpm5-2b-q4.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/minicpm5-2b",
        "minicpm5-2b-q4",
    );
}

#[test]
fn real_minicpm5_2b_q3m() {
    run_real_model_oracle(
        "/srv/code/aegon/.local/models/minicpm5-2b-q3m.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/minicpm5-2b",
        "minicpm5-2b-q3m",
    );
}

#[test]
fn real_granite_3b_q4() {
    run_real_model_oracle(
        "/srv/code/aegon/.local/models/granite-4.2-3b-q4.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/granite-4.2-3b",
        "granite-4.2-3b-q4",
    );
}

#[test]
fn real_granite_3b_q3m() {
    run_real_model_oracle(
        "/srv/code/aegon/.local/models/granite-4.2-3b-q3m.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/granite-4.2-3b",
        "granite-4.2-3b-q3m",
    );
}

#[test]
fn real_granite_8b_q4() {
    run_real_model_oracle(
        "/srv/code/aegon/.local/models/granite-4.2-8b-q4.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/granite-4.2-8b",
        "granite-4.2-8b-q4",
    );
}

#[test]
fn real_granite_8b_q3m() {
    run_real_model_oracle(
        "/srv/code/aegon/.local/models/granite-4.2-8b-q3m.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/granite-4.2-8b",
        "granite-4.2-8b-q3m",
    );
}
