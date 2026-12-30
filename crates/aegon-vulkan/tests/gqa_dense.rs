use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::{ConvMixConfig, DenseLayerKind, MoeFfnConfig, Qwen35Config};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::handoff::{HandoffState, KvStateHandoff, LayerState as HandoffLayerState};
use aegon_core::json::parse_json;
use aegon_core::quant::{
    fwht_inplace, q2_g32_scales_offset, q2_g32_total_bytes, q4_row_stride_bytes,
    quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
    quantize_row_q2_g32_mse,
};
use aegon_core::weights::{WeightSource, aegon_expert_matrix_stride};
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_cpu::test_ref::{RefKeyBuilder, load_cached, store_cached};
use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};

fn get_or_compute_qwen35_cpu_logits(
    mp: &Path,
    label: &str,
    case: &str,
    max_ctx: usize,
    ids: &[u32],
    cpu_sess_slot: &mut Option<Option<Qwen35CpuSession>>,
    allow_load_skip: bool,
) -> Option<Vec<f32>> {
    let mut kb = RefKeyBuilder::new("gqa_dense::qwen35_cpu_logits");
    kb.field_path("model", mp)
        .field_str("case", case)
        .field_u64("max_ctx", max_ctx as u64)
        .field_u32_slice("ids", ids);
    let key = kb.finish();

    if let Some(logits) = load_cached("gqa_dense", &key, |r| r.read_f32_vec()) {
        return Some(logits);
    }

    let sess_opt = cpu_sess_slot.get_or_insert_with(|| {
        let ws_cpu = WeightSource::open(mp).expect("open cpu model");
        match Qwen35CpuModel::load(ws_cpu) {
            Ok(m) => Some(Qwen35CpuSession::new(Arc::new(m), max_ctx, 8)),
            Err(e) if allow_load_skip => {
                eprintln!("[{label}] CPU oracle skipped (not yet updated): {e}");
                None
            }
            Err(e) => panic!("load cpu model {label}: {e}"),
        }
    });
    let cs = sess_opt.as_mut()?;
    cs.reset();
    for (i, &tid) in ids.iter().enumerate() {
        cs.forward_token(tid, i + 1 == ids.len()).unwrap();
    }
    store_cached("gqa_dense", &key, &cs.logits, |v, w| w.write_f32_slice(v));
    Some(cs.logits.clone())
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

    let prompt: Vec<u32> = (0..20u32).map(|i| (i * 7 + 3) % spec.vocab_size as u32).collect();
    let extra: [u32; 4] = [
        5 % spec.vocab_size as u32,
        19 % spec.vocab_size as u32,
        41 % spec.vocab_size as u32,
        63 % spec.vocab_size as u32,
    ];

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

    let mut vk_pf = Qwen35VulkanSession::new(Arc::clone(&vk_model), 128).unwrap();
    let win = 4usize;
    vk_pf.set_prefill_hidden_window(win);
    vk_pf.prefill_tokens(&prompt).unwrap();
    let (pf_first, pf_slice) = vk_pf.prefill_hidden();
    assert_eq!(pf_first, prompt.len() - win);
    assert_eq!(pf_slice.len(), win * spec.hidden_size);

    let cos_pf = cosine_sim(&vk_pf.logits, &prompt_logits_seq);
    if cos_pf.is_nan() || cos_pf <= 0.995 {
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
    vk_pf.forward_token(extra[0], true).unwrap();
    let cos_pf_dec = cosine_sim(&vk_pf.logits, &seq_logits[0]);
    assert!(
        cos_pf_dec > 0.995,
        "{}: post-prefill decode vs sequential cosine={cos_pf_dec:.6}",
        spec.name
    );

    let mut vk_am = Qwen35VulkanSession::new(Arc::clone(&vk_model), 128).unwrap();
    for &tid in &prompt {
        vk_am.forward_token(tid, false).unwrap();
    }
    for (step, &tid) in extra.iter().enumerate() {
        let got_id = vk_am.forward_token_argmax(tid).unwrap();
        assert_eq!(got_id, argmax(&seq_logits[step]), "{}: forward_token_argmax mismatch step={step}", spec.name);
        assert_bits_eq(&format!("{} forward_token_argmax hidden step={step}", spec.name), vk_am.verify_hidden(0), &seq_hidden[step]);
    }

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

        let keep = if b > 2 { 2 } else { 1 };
        vk_ver.commit_verify(b, keep).unwrap();
        assert_eq!(vk_ver.pos, prompt.len() + keep);
        vk_ver.forward_token(extra[keep], true).unwrap();
        assert_bits_eq(
            &format!("{} post-rollback keep={keep}/B={b} logits", spec.name),
            &vk_ver.logits,
            &seq_logits[keep],
        );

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

    let _ = fs::remove_file(&path);
    eprintln!(
        "[PASS] synthetic {} (hd={} {}/{} qk_norm={} gated={} scale={:.5} tie={}): cos_cpu={:?} cos_pf={:.6} cos_canon={:.6}",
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
        cos_canon
    );
}

fn synthetic_specs() -> [SynthSpec; 4] {
    [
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

    let mut vk_sess = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).expect("vk session");
    let mut cpu_sess_slot: Option<Option<Qwen35CpuSession>> = None;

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

        let cpu_len_cap = if vk_model.cfg.hidden_size >= 4096 { 16 } else { 64 };
        let mut cos_cpu_str = String::from("n/a");
        let mut cos_cpu_bf16_str = String::from("n/a");
        if ids.len() <= cpu_len_cap
            && let Some(cpu_logits) = get_or_compute_qwen35_cpu_logits(
                mp,
                label,
                case,
                max_ctx,
                &ids,
                &mut cpu_sess_slot,
                true,
            ) {
                let cos_cpu = cosine_sim(&vk_logits0, &cpu_logits);
                let cpu_tok0 = argmax(&cpu_logits);
                cos_cpu_str = format!("{cos_cpu:.6} (tok0 vk={} cpu={})", vk_gen[0], cpu_tok0);
                if let Some(r0) = bf16_row0.as_ref() {
                    cos_cpu_bf16_str = format!("{:.6}", cosine_sim(&cpu_logits, r0));
                }
                if cos_cpu <= 0.99 {
                    vk_sess.reset();
                    for (i, &tid) in ids.iter().enumerate() {
                        vk_sess.forward_token(tid, i + 1 == ids.len()).unwrap();
                    }
                    let cos_seq_cpu = cosine_sim(&vk_sess.logits, &cpu_logits);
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

#[derive(Clone, Copy)]
enum SynthMoeExpFmt {
    MixedQ4Q3,
    AllQ4,
    RotatedQ2(u32),
}

struct SynthMoeSpec {
    name: &'static str,
    seed: u64,
    num_layers: usize,
    first_moe_layer: usize,
    hidden_size: usize,
    dense_intermediate: usize,
    num_experts: usize,
    top_k: usize,
    expert_intermediate: usize,
    shared_intermediate: usize,
    routed_scaling: f32,
    norm_eps: f32,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    qk_norm: bool,
    gated_attention: bool,
    tie_word_embeddings: bool,
    has_bias: bool,
    zero_router_tiebreak: bool,
    exp_fmt: SynthMoeExpFmt,
}

fn quantize_matrix_q2_g32_rot(data: &[f32], rows: usize, cols: usize, had_log2: u32) -> Vec<u8> {
    let sc_off = q2_g32_scales_offset(rows, cols);
    let total = q2_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let mut row = vec![0.0f32; cols];
    let mut sc = vec![0u16; cols / 32];
    let q_s = cols / 4;
    let sc_s = (cols / 32) * 2;
    let (q_p, sc_p) = out.split_at_mut(sc_off);
    for r in 0..rows {
        row.copy_from_slice(&data[r * cols..(r + 1) * cols]);
        if had_log2 > 0 {
            fwht_inplace(&mut row, had_log2);
        }
        quantize_row_q2_g32_mse(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
        for (g, &h) in sc.iter().enumerate() {
            sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    out
}

fn write_synth_moe(spec: &SynthMoeSpec) -> PathBuf {
    let mut rng = Rng::new(spec.seed);
    let cfg = Qwen35Config {
        vocab_size: spec.vocab_size,
        hidden_size: spec.hidden_size,
        intermediate_size: spec.dense_intermediate,
        num_hidden_layers: spec.num_layers,
        full_attention_interval: 1,
        num_attention_heads: spec.num_heads,
        num_key_value_heads: spec.num_kv_heads,
        head_dim: spec.head_dim,
        rotary_dim: spec.head_dim,
        mrope_sections: Qwen35Config::default_mrope_sections(spec.head_dim),
        rope_theta: 5_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: spec.tie_word_embeddings,
        eos_token_ids: vec![2],
        qk_norm: spec.qk_norm,
        gated_attention: spec.gated_attention,
        attention_scale: Qwen35Config::default_attention_scale(spec.head_dim),
        moe: Some(MoeFfnConfig {
            num_experts: spec.num_experts,
            top_k: spec.top_k,
            expert_intermediate: spec.expert_intermediate,
            shared_intermediate: spec.shared_intermediate,
            first_moe_layer: spec.first_moe_layer,
            routed_scaling: spec.routed_scaling,
            norm_eps: spec.norm_eps,
        }),
        conv_mix: None,
    };

    let path = std::env::temp_dir().join(format!(
        "aegon_vk_moe_{}_{}.aegon",
        spec.name,
        std::process::id()
    ));
    let tok_bytes = make_minimal_tokenizer(spec.vocab_size);
    let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg.to_json_bytes(), &tok_bytes).unwrap();

    let hs = spec.hidden_size;
    let q_rows = cfg.attn_q_rows();
    let q_dim = spec.num_heads * spec.head_dim;
    let kv_dim = spec.num_kv_heads * spec.head_dim;

    add_embed_matrix(&mut wr, "token_embd.weight", spec.vocab_size, hs, SynthQuant::Q4, &mut rng, 0.25);
    let out_norm: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
    add_f32_vec(&mut wr, "output_norm.weight", &out_norm);
    if !spec.tie_word_embeddings {
        add_quant_matrix(&mut wr, "output.weight", spec.vocab_size, hs, SynthQuant::Q4, &mut rng, 0.15);
    }

    let w_scale = 0.2 / (hs as f32).sqrt();
    let o_scale = 0.2 / (q_dim as f32).sqrt();
    let exp_down_scale = 0.2 / (spec.expert_intermediate as f32).sqrt();

    for l in 0..spec.num_layers {
        let p = format!("blk.{l}");
        let an: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
        let pn: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &an);
        add_f32_vec(&mut wr, &format!("{p}.post_attention_norm.weight"), &pn);
        add_quant_matrix(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, SynthQuant::Q4, &mut rng, w_scale);
        add_quant_matrix(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, SynthQuant::Q4, &mut rng, w_scale);
        add_quant_matrix(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, SynthQuant::Q4, &mut rng, w_scale);
        add_quant_matrix(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, SynthQuant::Q4, &mut rng, o_scale);
        if spec.qk_norm {
            let qn: Vec<f32> = (0..spec.head_dim).map(|_| 0.9 + rng.f32(0.2)).collect();
            let kn: Vec<f32> = (0..spec.head_dim).map(|_| 0.9 + rng.f32(0.2)).collect();
            add_f32_vec(&mut wr, &format!("{p}.attn_q_norm.weight"), &qn);
            add_f32_vec(&mut wr, &format!("{p}.attn_k_norm.weight"), &kn);
        }

        if !cfg.is_moe_layer(l) {
            let dense_down_scale = 0.2 / (spec.dense_intermediate as f32).sqrt();
            add_quant_matrix(&mut wr, &format!("{p}.ffn_gate.weight"), spec.dense_intermediate, hs, SynthQuant::Q4, &mut rng, w_scale);
            add_quant_matrix(&mut wr, &format!("{p}.ffn_up.weight"), spec.dense_intermediate, hs, SynthQuant::Q4, &mut rng, w_scale);
            add_quant_matrix(&mut wr, &format!("{p}.ffn_down.weight"), hs, spec.dense_intermediate, SynthQuant::Q4, &mut rng, dense_down_scale);
        } else {
            let router_w: Vec<f32> = if spec.zero_router_tiebreak {
                vec![0.0f32; spec.num_experts * hs]
            } else {
                (0..spec.num_experts * hs).map(|_| rng.f32(0.25)).collect()
            };
            let mut rw_bytes = Vec::with_capacity(router_w.len() * 4);
            for &x in &router_w {
                rw_bytes.extend_from_slice(&x.to_le_bytes());
            }
            wr.add_tensor(
                &format!("{p}.ffn_gate_inp.weight"),
                DType::F32,
                &[spec.num_experts as u64, hs as u64],
                &rw_bytes,
            )
            .unwrap();
            if spec.has_bias {
                let bias: Vec<f32> = if spec.zero_router_tiebreak {
                    vec![0.0f32; spec.num_experts]
                } else {
                    (0..spec.num_experts).map(|_| rng.f32(0.15)).collect()
                };
                add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);
            }
            if spec.shared_intermediate > 0 {
                let sh_down_scale = 0.2 / (spec.shared_intermediate as f32).sqrt();
                add_quant_matrix(&mut wr, &format!("{p}.ffn_gate_shexp.weight"), spec.shared_intermediate, hs, SynthQuant::Q4, &mut rng, w_scale);
                add_quant_matrix(&mut wr, &format!("{p}.ffn_up_shexp.weight"), spec.shared_intermediate, hs, SynthQuant::Q4, &mut rng, w_scale);
                add_quant_matrix(&mut wr, &format!("{p}.ffn_down_shexp.weight"), hs, spec.shared_intermediate, SynthQuant::Q4, &mut rng, sh_down_scale);
            }

            let (edt, had) = match spec.exp_fmt {
                SynthMoeExpFmt::AllQ4 => (DType::Q4G32, 0u32),
                SynthMoeExpFmt::RotatedQ2(h) => (DType::Q2G32, h),
                SynthMoeExpFmt::MixedQ4Q3 => {
                    if l == spec.first_moe_layer {
                        (DType::Q4G32, 0u32)
                    } else {
                        (DType::Q3G32, 0u32)
                    }
                }
            };
            for (suffix, rows, cols, sc) in [
                ("ffn_gate_exps.weight", spec.expert_intermediate, hs, w_scale),
                ("ffn_up_exps.weight", spec.expert_intermediate, hs, w_scale),
                ("ffn_down_exps.weight", hs, spec.expert_intermediate, exp_down_scale),
            ] {
                let stride = aegon_expert_matrix_stride(edt, rows, cols).unwrap();
                let mut blob = vec![0u8; spec.num_experts * stride];
                for e in 0..spec.num_experts {
                    let e_sc = if spec.zero_router_tiebreak && e >= spec.top_k {
                        sc * 8.0
                    } else {
                        sc
                    };
                    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(e_sc)).collect();
                    let mat = match edt {
                        DType::Q4G32 => quantize_matrix_q4_g32(&data, rows, cols),
                        DType::Q3G32 => quantize_matrix_q3_g32(&data, rows, cols),
                        DType::Q2G32 => quantize_matrix_q2_g32_rot(&data, rows, cols, had),
                        _ => unreachable!(),
                    };
                    blob[e * stride..e * stride + mat.len()].copy_from_slice(&mat);
                }
                wr.add_tensor_with_flags(
                    &format!("{p}.{suffix}"),
                    edt,
                    &[spec.num_experts as u64, rows as u64, cols as u64],
                    had,
                    &blob,
                )
                .unwrap();
            }
        }
    }

    wr.finish().unwrap();
    path
}

fn verify_synth_moe(spec: &SynthMoeSpec) {
    let path = write_synth_moe(spec);
    let max_ctx = 64usize;

    let ws_cpu = WeightSource::open(&path).unwrap();
    let cpu_model = Arc::new(Qwen35CpuModel::load(ws_cpu).unwrap());
    let ws_vk = WeightSource::open(&path).unwrap();
    let vk_model = Arc::new(Qwen35VulkanModel::load(ws_vk, max_ctx).unwrap());
    let _ = fs::remove_file(&path);

    assert!(
        vk_model.max_slab_bytes() < 128 * 1024 * 1024,
        "{}: slab {} >= 128 MiB",
        spec.name,
        vk_model.max_slab_bytes()
    );

    let prompt: Vec<u32> = (0..14).map(|i| ((i * 19 + 5) % spec.vocab_size) as u32).collect();

    let mut cpu = Qwen35CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
    for (i, &tid) in prompt.iter().enumerate() {
        cpu.forward_token(tid, i + 1 == prompt.len()).unwrap();
    }
    let mut vk_seq = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
    for (i, &tid) in prompt.iter().enumerate() {
        vk_seq.forward_token(tid, i + 1 == prompt.len()).unwrap();
    }
    let cos_cpu = cosine_sim(&vk_seq.logits, &cpu.logits);
    let diff_cpu = max_abs_diff(&vk_seq.logits, &cpu.logits);
    eprintln!(
        "[synth-moe {}] GPU seq vs CPU: cos={cos_cpu:.6} max_abs={diff_cpu:.5} argmax vk={} cpu={}",
        spec.name,
        argmax(&vk_seq.logits),
        argmax(&cpu.logits)
    );
    assert!(
        cos_cpu > 0.999,
        "{}: GPU seq vs CPU cosine too low: {cos_cpu:.6} (max_abs={diff_cpu})",
        spec.name
    );
    assert_eq!(
        argmax(&vk_seq.logits),
        argmax(&cpu.logits),
        "{}: GPU seq vs CPU argmax mismatch",
        spec.name
    );

    let mut vk_pf = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
    vk_pf.set_prefill_hidden_window(4);
    vk_pf.prefill_tokens(&prompt).unwrap();
    let cos_pf = cosine_sim(&vk_pf.logits, &vk_seq.logits);
    let diff_pf = max_abs_diff(&vk_pf.logits, &vk_seq.logits);
    eprintln!(
        "[synth-moe {}] GPU grouped prefill (14 tok) vs seq: cos={cos_pf:.6} max_abs={diff_pf:.5}",
        spec.name
    );
    assert!(
        cos_pf > 0.9999 && diff_pf < 5e-2,
        "{}: grouped prefill vs seq diverged: cos={cos_pf:.6} max_abs={diff_pf}",
        spec.name
    );
    assert_eq!(argmax(&vk_pf.logits), argmax(&vk_seq.logits));
    let (pf_first_pos, pf_hid) = vk_pf.prefill_hidden();
    assert_eq!(pf_first_pos, prompt.len() - 4);
    assert_eq!(pf_hid.len(), 4 * spec.hidden_size);
    let last_hid = &pf_hid[3 * spec.hidden_size..4 * spec.hidden_size];
    let cos_hid = cosine_sim(last_hid, vk_seq.verify_hidden(0));
    assert!(cos_hid > 0.9999, "{}: prefill_hidden vs seq verify_hidden cos={cos_hid:.6}", spec.name);

    let next_tok = argmax(&vk_seq.logits);
    let mut vk_am = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
    vk_am.prefill_tokens(&prompt).unwrap();
    let am_id = vk_am.forward_token_argmax(next_tok).unwrap();
    vk_pf.forward_token(next_tok, true).unwrap();
    assert_eq!(am_id, argmax(&vk_pf.logits), "{}: forward_token_argmax mismatch", spec.name);

    let draft: Vec<u32> = (0..4).map(|i| ((i * 23 + 11) % spec.vocab_size) as u32).collect();
    for b in 2..=4 {
        let mut s_ref = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        let mut s_ver = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        let mut s_vam = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        for &tid in &prompt {
            s_ref.forward_token(tid, false).unwrap();
            s_ver.forward_token(tid, false).unwrap();
            s_vam.forward_token(tid, false).unwrap();
        }
        let mut ref_logits = Vec::new();
        let mut ref_hids = Vec::new();
        for &tid in &draft[..b] {
            s_ref.forward_token(tid, true).unwrap();
            ref_logits.push(s_ref.logits.clone());
            ref_hids.push(s_ref.verify_hidden(0).to_vec());
        }
        let mut ver_logits = Vec::new();
        s_ver.forward_verify_batch(&draft[..b], &mut ver_logits).unwrap();
        let mut ver_ids = Vec::new();
        s_vam.forward_verify_argmax(&draft[..b], &mut ver_ids).unwrap();
        for t in 0..b {
            assert_bits_eq(&format!("{} verify B={b} row={t}", spec.name), &ver_logits[t], &ref_logits[t]);
            assert_bits_eq(
                &format!("{} verify_hidden B={b} row={t}", spec.name),
                s_ver.verify_hidden(t),
                &ref_hids[t],
            );
            assert_eq!(ver_ids[t], argmax(&ref_logits[t]), "{}: verify_argmax B={b} row={t}", spec.name);
        }

        s_ver.commit_verify(b, 1).unwrap();
        assert_eq!(s_ver.pos, prompt.len() + 1);
        let follow = ((b * 7 + 3) % spec.vocab_size) as u32;
        s_ver.forward_token(follow, true).unwrap();

        let mut s_rb = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        for &tid in &prompt {
            s_rb.forward_token(tid, false).unwrap();
        }
        s_rb.forward_token(draft[0], false).unwrap();
        s_rb.forward_token(follow, true).unwrap();
        assert_bits_eq(&format!("{} rollback B={b} keep=1", spec.name), &s_ver.logits, &s_rb.logits);
    }

    let mut state = HandoffState::default();
    vk_seq.export_state(&mut state).unwrap();
    let mut vk_can = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
    vk_can.import_state(&state).unwrap();
    let probe = (13 % spec.vocab_size) as u32;
    vk_seq.forward_token(probe, true).unwrap();
    vk_can.forward_token(probe, true).unwrap();
    let cos_can = cosine_sim(&vk_can.logits, &vk_seq.logits);
    assert!(cos_can > 0.999, "{}: canonical handoff cos={cos_can:.6}", spec.name);
    assert_eq!(argmax(&vk_can.logits), argmax(&vk_seq.logits), "{}: canonical handoff argmax", spec.name);
}

#[test]
fn synth_moe_ffn_suite() {
    let specs = [
        SynthMoeSpec {
            name: "minicpm5_mixed_q4q3",
            seed: 0xC101_0001,
            num_layers: 3,
            first_moe_layer: 1,
            hidden_size: 256,
            dense_intermediate: 512,
            num_experts: 16,
            top_k: 4,
            expert_intermediate: 128,
            shared_intermediate: 128,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            vocab_size: 256,
            qk_norm: false,
            gated_attention: true,
            tie_word_embeddings: false,
            has_bias: true,
            zero_router_tiebreak: false,
            exp_fmt: SynthMoeExpFmt::MixedQ4Q3,
        },
        SynthMoeSpec {
            name: "lfm25_noshared_q4",
            seed: 0xC102_0002,
            num_layers: 2,
            first_moe_layer: 0,
            hidden_size: 256,
            dense_intermediate: 0,
            num_experts: 32,
            top_k: 4,
            expert_intermediate: 1792,
            shared_intermediate: 0,
            routed_scaling: 1.0,
            norm_eps: 1e-20,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            vocab_size: 256,
            qk_norm: true,
            gated_attention: false,
            tie_word_embeddings: true,
            has_bias: false,
            zero_router_tiebreak: false,
            exp_fmt: SynthMoeExpFmt::AllQ4,
        },
        SynthMoeSpec {
            name: "rot_q2g32_experts",
            seed: 0xC103_0003,
            num_layers: 2,
            first_moe_layer: 0,
            hidden_size: 256,
            dense_intermediate: 0,
            num_experts: 12,
            top_k: 4,
            expert_intermediate: 128,
            shared_intermediate: 64,
            routed_scaling: 2.5,
            norm_eps: 1e-20,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            vocab_size: 256,
            qk_norm: false,
            gated_attention: true,
            tie_word_embeddings: false,
            has_bias: true,
            zero_router_tiebreak: false,
            exp_fmt: SynthMoeExpFmt::RotatedQ2(6),
        },
        SynthMoeSpec {
            name: "tiebreak_zero_router",
            seed: 0xC104_0004,
            num_layers: 1,
            first_moe_layer: 0,
            hidden_size: 128,
            dense_intermediate: 0,
            num_experts: 8,
            top_k: 3,
            expert_intermediate: 64,
            shared_intermediate: 0,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            qk_norm: false,
            gated_attention: false,
            tie_word_embeddings: true,
            has_bias: true,
            zero_router_tiebreak: true,
            exp_fmt: SynthMoeExpFmt::AllQ4,
        },
    ];
    for spec in &specs {
        verify_synth_moe(spec);
    }
}

fn read_proc_status_kb(field: &str) -> Option<usize> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            return rest.split_whitespace().next()?.parse::<usize>().ok();
        }
    }
    None
}

#[test]
fn real_minicpm5_15b_q3m() {
    aegon_core::config::with_moe_top_k(Some(16), check_real_minicpm5_15b_q3m);
}

fn check_real_minicpm5_15b_q3m() {
    let model_path = "/srv/code/aegon/.local/models/minicpm5-15b-q3m.aegon";
    let ref_prefix = "/srv/code/aegon/.local/missions/model-expansion/ref/minicpm5-15b";
    let label = "minicpm5-15b-q3m";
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
    let rss_before_kb = read_proc_status_kb("VmRSS:").unwrap_or(0);
    let hwm_before_kb = read_proc_status_kb("VmHWM:").unwrap_or(0);
    let t_load = Instant::now();
    let ws_vk = WeightSource::open(mp).expect("open vk model");
    let vk_model = Arc::new(Qwen35VulkanModel::load(ws_vk, max_ctx).expect("load vk model"));
    let load_s = t_load.elapsed().as_secs_f64();
    let rss_after_kb = read_proc_status_kb("VmRSS:").unwrap_or(0);
    let hwm_after_kb = read_proc_status_kb("VmHWM:").unwrap_or(0);

    let max_slab = vk_model.max_slab_bytes();
    let dev_bytes = vk_model.device_bytes();
    let kv_8192 = vk_model.kv_total_bytes(8192);
    assert!(
        max_slab < 128 * 1024 * 1024,
        "{label}: weight slab {:.2} MiB >= 128 MiB Adreno limit",
        max_slab as f64 / (1024.0 * 1024.0)
    );
    let moe = vk_model.cfg.moe.as_ref().expect("MiniCPM5-15B must have MoE config");
    eprintln!(
        "[{label}] loaded in {load_s:.2}s: layers={} hs={} dense_inter={} moe={}x{} top_k={} sh={} max_slab={:.2}MiB dev={:.2}MiB ({:.3}GiB) KV@8192={:.2}MiB | RSS {:.1}->{:.1}MiB HWM {:.1}->{:.1}MiB",
        vk_model.cfg.num_hidden_layers,
        vk_model.cfg.hidden_size,
        vk_model.cfg.intermediate_size,
        moe.num_experts,
        moe.expert_intermediate,
        moe.top_k,
        moe.shared_intermediate,
        max_slab as f64 / (1024.0 * 1024.0),
        dev_bytes as f64 / (1024.0 * 1024.0),
        dev_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        kv_8192 as f64 / (1024.0 * 1024.0),
        rss_before_kb as f64 / 1024.0,
        rss_after_kb as f64 / 1024.0,
        hwm_before_kb as f64 / 1024.0,
        hwm_after_kb as f64 / 1024.0,
    );

    let mut vk_sess = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).expect("vk session");
    let mut cpu_sess_slot: Option<Option<Qwen35CpuSession>> = None;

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

        vk_sess.reset();
        let t_pf = Instant::now();
        vk_sess.prefill_tokens(&ids).unwrap();
        let pf_s = t_pf.elapsed().as_secs_f64();
        let vk_logits0 = vk_sess.logits.clone();

        let mut vk_gen = Vec::with_capacity(ref_greedy.len());
        let mut next = argmax(&vk_logits0);
        vk_gen.push(next);
        let n_gen = ref_greedy.len().min(32);
        let t_dec = Instant::now();
        for _ in 1..n_gen {
            next = vk_sess.forward_token_argmax(next).unwrap();
            vk_gen.push(next);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let dec_tps = if n_gen > 1 { (n_gen - 1) as f64 / dec_s } else { 0.0 };
        let pf_tps = ids.len() as f64 / pf_s;
        let vk_text = vk_model.tokenizer.decode(&vk_gen);
        let cos_bf16 = bf16_row0.as_ref().map(|r0| cosine_sim(&vk_logits0, r0));

        let mut cos_cpu_str = String::from("n/a");
        let mut cos_cpu_bf16_str = String::from("n/a");
        if ids.len() <= 48 {
            let cpu_logits = get_or_compute_qwen35_cpu_logits(
                mp,
                label,
                case,
                max_ctx,
                &ids,
                &mut cpu_sess_slot,
                false,
            )
            .expect("minicpm5-15b cpu logits");
            let cos_cpu = cosine_sim(&vk_logits0, &cpu_logits);
            let cpu_tok0 = argmax(&cpu_logits);
            cos_cpu_str = format!("{cos_cpu:.6} (tok0 vk={} cpu={})", vk_gen[0], cpu_tok0);
            if let Some(r0) = bf16_row0.as_ref() {
                cos_cpu_bf16_str = format!("{:.6}", cosine_sim(&cpu_logits, r0));
            }
            if cos_cpu <= 0.99 {
                vk_sess.reset();
                for (i, &tid) in ids.iter().enumerate() {
                    vk_sess.forward_token(tid, i + 1 == ids.len()).unwrap();
                }
                let cos_seq_pf = cosine_sim(&vk_sess.logits, &vk_logits0);
                let cos_seq_cpu = cosine_sim(&vk_sess.logits, &cpu_logits);
                let cos_seq_bf16 = bf16_row0.as_ref().map(|r0| cosine_sim(&vk_sess.logits, r0));
                eprintln!(
                    "[{label} {case}] diag: seq_vs_pf={cos_seq_pf:.6} seq_vs_cpu={cos_seq_cpu:.6} seq_vs_bf16={:?} tok0(seq={} pf={} cpu={cpu_tok0})",
                    cos_seq_bf16.map(|c| format!("{c:.6}")),
                    argmax(&vk_sess.logits),
                    vk_gen[0],
                );
                assert!(
                    cos_seq_pf > 0.985 && cos_seq_cpu > 0.98,
                    "[{label} {case}] seq_vs_pf={cos_seq_pf:.6} seq_vs_cpu={cos_seq_cpu:.6}"
                );
            }
            assert!(
                cos_cpu > 0.98,
                "[{label} {case}] GPU vs CPU cosine too low: {cos_cpu:.6}"
            );
        }

        let match_prefix = vk_gen.iter().zip(ref_greedy.iter()).take_while(|(a, b)| a == b).count();
        eprintln!(
            "[{label} {case}] ids={} pf={pf_tps:.1}tok/s dec={dec_tps:.1}tok/s cos_vk_bf16={:?} cos_cpu_bf16={} cos_vk_cpu={} greedy_prefix={}/{} text={:?}",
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
            assert!(
                vk_text.contains("ORION-9472"),
                "[{label} needle] expected ORION-9472 in output, got {vk_text:?}"
            );
        }
    }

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

        let mut st = HandoffState::default();
        vk_sess.export_state(&mut st).unwrap();
        let mut vk_sess2 = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_sess2.import_state(&st).unwrap();
        vk_sess.forward_token(draft[3], true).unwrap();
        vk_sess2.forward_token(draft[3], true).unwrap();
        let cos_state = cosine_sim(&vk_sess2.logits, &vk_sess.logits);
        assert!(cos_state > 0.999, "{label}: state handoff cos={cos_state:.6}");
        assert_eq!(argmax(&vk_sess2.logits), argmax(&vk_sess.logits), "{label}: state handoff argmax");
        eprintln!("[{label}] state handoff PASS (cos={cos_state:.6}, argmax match)");

        let mut tok = argmax(&vk_sess.logits);
        for _ in 0..4 {
            tok = vk_sess.forward_token_argmax(tok).unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..64 {
            tok = vk_sess.forward_token_argmax(tok).unwrap();
        }
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[{label} bench] 64-tok decode: {:.2} tok/s ({:.2} ms/tok, last_tok={tok})",
            64.0 / dt,
            dt * 1e3 / 64.0
        );

        let pf_ids: Vec<u32> = (0..256).map(|i| ids[i % ids.len()]).collect();
        vk_sess.reset();
        vk_sess.prefill_tokens(&pf_ids[..64]).unwrap();
        vk_sess.reset();
        let t_pf0 = Instant::now();
        vk_sess.prefill_tokens(&pf_ids).unwrap();
        let pf_dt = t_pf0.elapsed().as_secs_f64();
        eprintln!(
            "[{label} bench] 256-tok grouped prefill: {:.2} tok/s ({:.2} ms total)",
            256.0 / pf_dt,
            pf_dt * 1e3
        );
    }
}

struct SynthConvMixSpec {
    name: &'static str,
    seed: u64,
    layer_kinds: Vec<DenseLayerKind>,
    conv_kernel: usize,
    sandwich_norm: bool,
    head_gate: bool,
    sliding_window: usize,
    sliding_rope_theta: f32,
    hidden_size: usize,
    dense_intermediate: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    vocab_size: usize,
    qk_norm: bool,
    moe: Option<MoeFfnConfig>,
}

fn write_synth_conv_mix(spec: &SynthConvMixSpec) -> PathBuf {
    let mut rng = Rng::new(spec.seed);
    let num_layers = spec.layer_kinds.len();
    let cfg = Qwen35Config {
        vocab_size: spec.vocab_size,
        hidden_size: spec.hidden_size,
        intermediate_size: spec.dense_intermediate,
        num_hidden_layers: num_layers,
        full_attention_interval: 1,
        num_attention_heads: spec.num_heads,
        num_key_value_heads: spec.num_kv_heads,
        head_dim: spec.head_dim,
        rotary_dim: spec.rotary_dim,
        mrope_sections: Qwen35Config::default_mrope_sections(spec.rotary_dim),
        rope_theta: spec.rope_theta,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: true,
        eos_token_ids: vec![2],
        qk_norm: spec.qk_norm,
        gated_attention: false,
        attention_scale: Qwen35Config::default_attention_scale(spec.head_dim),
        moe: spec.moe.clone(),
        conv_mix: Some(ConvMixConfig {
            layer_kinds: spec.layer_kinds.clone(),
            conv_kernel: spec.conv_kernel,
            sandwich_norm: spec.sandwich_norm,
            head_gate: spec.head_gate,
            sliding_window: spec.sliding_window,
            sliding_rope_theta: spec.sliding_rope_theta,
        }),
    };

    let path = std::env::temp_dir().join(format!(
        "aegon_vk_convmix_{}_{}.aegon",
        spec.name,
        std::process::id()
    ));
    let tok_bytes = make_minimal_tokenizer(spec.vocab_size);
    let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg.to_json_bytes(), &tok_bytes).unwrap();

    let hs = spec.hidden_size;
    let q_dim = spec.num_heads * spec.head_dim;
    let kv_dim = spec.num_kv_heads * spec.head_dim;

    add_embed_matrix(&mut wr, "token_embd.weight", spec.vocab_size, hs, SynthQuant::Q4, &mut rng, 0.25);
    let out_norm: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
    add_f32_vec(&mut wr, "output_norm.weight", &out_norm);

    let w_scale = 0.2 / (hs as f32).sqrt();
    let o_scale = 0.2 / (q_dim as f32).sqrt();

    for l in 0..num_layers {
        let p = format!("blk.{l}");
        let an: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
        let pn: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &an);
        add_f32_vec(&mut wr, &format!("{p}.post_attention_norm.weight"), &pn);
        if spec.sandwich_norm {
            let pon: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
            let pfn: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.2)).collect();
            add_f32_vec(&mut wr, &format!("{p}.post_op_norm.weight"), &pon);
            add_f32_vec(&mut wr, &format!("{p}.post_ffn_norm.weight"), &pfn);
        }

        match spec.layer_kinds[l] {
            DenseLayerKind::ShortConv => {
                add_quant_matrix(&mut wr, &format!("{p}.shortconv.in_proj.weight"), 3 * hs, hs, SynthQuant::Q4, &mut rng, w_scale);
                add_quant_matrix(&mut wr, &format!("{p}.shortconv.out_proj.weight"), hs, hs, SynthQuant::Q4, &mut rng, w_scale);
                let cw: Vec<f32> = (0..hs * spec.conv_kernel).map(|_| rng.f32(0.4)).collect();
                let mut cw_bytes = Vec::with_capacity(cw.len() * 4);
                for &v in &cw {
                    cw_bytes.extend_from_slice(&v.to_le_bytes());
                }
                wr.add_tensor(
                    &format!("{p}.shortconv.conv.weight"),
                    DType::F32,
                    &[hs as u64, spec.conv_kernel as u64],
                    &cw_bytes,
                )
                .unwrap();
            }
            DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                add_quant_matrix(&mut wr, &format!("{p}.attn_q.weight"), q_dim, hs, SynthQuant::Q4, &mut rng, w_scale);
                add_quant_matrix(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, SynthQuant::Q4, &mut rng, w_scale);
                add_quant_matrix(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, SynthQuant::Q4, &mut rng, w_scale);
                add_quant_matrix(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, SynthQuant::Q4, &mut rng, o_scale);
                if spec.qk_norm {
                    let qn: Vec<f32> = (0..spec.head_dim).map(|_| 0.9 + rng.f32(0.2)).collect();
                    let kn: Vec<f32> = (0..spec.head_dim).map(|_| 0.9 + rng.f32(0.2)).collect();
                    add_f32_vec(&mut wr, &format!("{p}.attn_q_norm.weight"), &qn);
                    add_f32_vec(&mut wr, &format!("{p}.attn_k_norm.weight"), &kn);
                }
                if spec.head_gate {
                    let hg: Vec<f32> = (0..spec.num_heads * hs).map(|_| rng.f32(0.25)).collect();
                    let mut hg_bytes = Vec::with_capacity(hg.len() * 4);
                    for &v in &hg {
                        hg_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    wr.add_tensor(
                        &format!("{p}.attn_head_gate.weight"),
                        DType::F32,
                        &[spec.num_heads as u64, hs as u64],
                        &hg_bytes,
                    )
                    .unwrap();
                }
            }
            DenseLayerKind::DeltaNet => unreachable!(),
        }

        if !cfg.is_moe_layer(l) {
            let down_scale = 0.2 / (spec.dense_intermediate as f32).sqrt();
            add_quant_matrix(&mut wr, &format!("{p}.ffn_gate.weight"), spec.dense_intermediate, hs, SynthQuant::Q4, &mut rng, w_scale);
            add_quant_matrix(&mut wr, &format!("{p}.ffn_up.weight"), spec.dense_intermediate, hs, SynthQuant::Q4, &mut rng, w_scale);
            add_quant_matrix(&mut wr, &format!("{p}.ffn_down.weight"), hs, spec.dense_intermediate, SynthQuant::Q4, &mut rng, down_scale);
        } else {
            let moe = spec.moe.as_ref().unwrap();
            let rw: Vec<f32> = (0..moe.num_experts * hs).map(|_| rng.f32(0.25)).collect();
            let mut rw_bytes = Vec::with_capacity(rw.len() * 4);
            for &x in &rw {
                rw_bytes.extend_from_slice(&x.to_le_bytes());
            }
            wr.add_tensor(
                &format!("{p}.ffn_gate_inp.weight"),
                DType::F32,
                &[moe.num_experts as u64, hs as u64],
                &rw_bytes,
            )
            .unwrap();
            let bias: Vec<f32> = (0..moe.num_experts).map(|_| rng.f32(0.15)).collect();
            add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);

            let edt = if l == moe.first_moe_layer { DType::Q4G32 } else { DType::Q3G32 };
            let exp_down_scale = 0.2 / (moe.expert_intermediate as f32).sqrt();
            for (suffix, rows, cols, sc) in [
                ("ffn_gate_exps.weight", moe.expert_intermediate, hs, w_scale),
                ("ffn_up_exps.weight", moe.expert_intermediate, hs, w_scale),
                ("ffn_down_exps.weight", hs, moe.expert_intermediate, exp_down_scale),
            ] {
                let stride = aegon_expert_matrix_stride(edt, rows, cols).unwrap();
                let mut blob = vec![0u8; moe.num_experts * stride];
                for e in 0..moe.num_experts {
                    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(sc)).collect();
                    let mat = match edt {
                        DType::Q4G32 => quantize_matrix_q4_g32(&data, rows, cols),
                        DType::Q3G32 => quantize_matrix_q3_g32(&data, rows, cols),
                        _ => unreachable!(),
                    };
                    blob[e * stride..e * stride + mat.len()].copy_from_slice(&mat);
                }
                wr.add_tensor_with_flags(
                    &format!("{p}.{suffix}"),
                    edt,
                    &[moe.num_experts as u64, rows as u64, cols as u64],
                    0,
                    &blob,
                )
                .unwrap();
            }
        }
    }

    wr.finish().unwrap();
    path
}

#[test]
fn synth_conv_mix_lfm_suite() {
    {
        let spec = SynthConvMixSpec {
            name: "sliding_boundary_256",
            seed: 0x2026_0001,
            layer_kinds: vec![DenseLayerKind::SlidingAttn],
            conv_kernel: 0,
            sandwich_norm: true,
            head_gate: true,
            sliding_window: 256,
            sliding_rope_theta: 10_000.0,
            hidden_size: 128,
            dense_intermediate: 256,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 1_000.0,
            vocab_size: 128,
            qk_norm: true,
            moe: None,
        };
        let path = write_synth_conv_mix(&spec);
        let max_ctx = 384usize;
        let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&path).unwrap()).unwrap());
        let vk_model = Arc::new(Qwen35VulkanModel::load(WeightSource::open(&path).unwrap(), max_ctx).unwrap());
        let _ = fs::remove_file(&path);

        let base_prompt: Vec<u32> = (0..300).map(|i| ((i * 17 + 3) % 128) as u32).collect();
        let mut mut_out_win = base_prompt.clone();
        mut_out_win[43] = (mut_out_win[43] + 1) % 128;
        let mut mut_in_win = base_prompt.clone();
        mut_in_win[44] = (mut_in_win[44] + 1) % 128;

        let mut cpu = Qwen35CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
        cpu.prefill_tokens(&base_prompt).unwrap();

        let mut vk_base = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_base.prefill_tokens(&base_prompt[..299]).unwrap();
        vk_base.forward_token(base_prompt[299], true).unwrap();
        let cos_cpu = cosine_sim(&vk_base.logits, &cpu.logits);
        assert!(cos_cpu > 0.9999, "sliding_boundary_256: GPU vs CPU cos={cos_cpu:.6}");
        assert_eq!(argmax(&vk_base.logits), argmax(&cpu.logits));

        let mut vk_out_dec = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_out_dec.prefill_tokens(&mut_out_win[..299]).unwrap();
        vk_out_dec.forward_token(mut_out_win[299], true).unwrap();
        assert_bits_eq("sliding boundary decode idx=43 masked", &vk_out_dec.logits, &vk_base.logits);

        for splits in [&[300usize][..], &[150, 150][..], &[250, 50][..], &[256, 44][..]] {
            let mut s_a = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
            let mut s_b = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
            let mut off = 0usize;
            for &len in splits {
                s_a.prefill_tokens(&base_prompt[off..off + len]).unwrap();
                s_b.prefill_tokens(&mut_out_win[off..off + len]).unwrap();
                off += len;
            }
            assert_bits_eq(
                &format!("sliding boundary prefill splits={splits:?} idx=43 masked"),
                &s_b.logits,
                &s_a.logits,
            );
            let cos_pf = cosine_sim(&s_a.logits, &cpu.logits);
            assert!(cos_pf > 0.999, "sliding boundary splits={splits:?} vs CPU cos={cos_pf:.6}");
        }

        let mut vk_in = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_in.prefill_tokens(&mut_in_win).unwrap();
        let mut vk_pf_base = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_pf_base.prefill_tokens(&base_prompt).unwrap();
        let diff_in = max_abs_diff(&vk_in.logits, &vk_pf_base.logits);
        assert!(diff_in > 1e-4, "sliding boundary idx=44 should affect pos 299, diff={diff_in}");
        eprintln!("[PASS] synth sliding_boundary_256: idx=43 BIT-EXACT masked across decode & all chunk splits, idx=44 diff={diff_in:.5}, cos_cpu={cos_cpu:.6}");
    }

    {
        let spec = SynthConvMixSpec {
            name: "lfm3_like_k7_sw256",
            seed: 0x2026_0002,
            layer_kinds: vec![
                DenseLayerKind::ShortConv,
                DenseLayerKind::FullAttn,
                DenseLayerKind::ShortConv,
                DenseLayerKind::SlidingAttn,
            ],
            conv_kernel: 7,
            sandwich_norm: true,
            head_gate: true,
            sliding_window: 256,
            sliding_rope_theta: 10_000.0,
            hidden_size: 128,
            dense_intermediate: 256,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            rotary_dim: 64,
            rope_theta: 1_000.0,
            vocab_size: 128,
            qk_norm: true,
            moe: None,
        };
        let path = write_synth_conv_mix(&spec);
        let max_ctx = 384usize;
        let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&path).unwrap()).unwrap());
        let vk_model = Arc::new(Qwen35VulkanModel::load(WeightSource::open(&path).unwrap(), max_ctx).unwrap());
        let _ = fs::remove_file(&path);
        assert!(vk_model.max_slab_bytes() < 128 * 1024 * 1024);

        let prompt: Vec<u32> = (0..300).map(|i| ((i * 29 + 7) % 128) as u32).collect();
        let draft: Vec<u32> = (0..8).map(|i| ((i * 13 + 11) % 128) as u32).collect();

        let mut cpu = Qwen35CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
        cpu.prefill_tokens(&prompt).unwrap();

        let mut vk_pf = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_pf.prefill_tokens(&prompt).unwrap();

        let mut vk_chunk = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_chunk.prefill_tokens(&prompt[..100]).unwrap();
        vk_chunk.prefill_tokens(&prompt[100..270]).unwrap();
        vk_chunk.prefill_tokens(&prompt[270..]).unwrap();

        let mut vk_seq = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        for (i, &tid) in prompt.iter().enumerate() {
            vk_seq.forward_token(tid, i + 1 == prompt.len()).unwrap();
        }

        let cos_pf_cpu = cosine_sim(&vk_pf.logits, &cpu.logits);
        let cos_chunk_cpu = cosine_sim(&vk_chunk.logits, &cpu.logits);
        let cos_seq_cpu = cosine_sim(&vk_seq.logits, &cpu.logits);
        eprintln!(
            "[synth lfm3_like_k7_sw256 (300 tok)] cos_pf_cpu={cos_pf_cpu:.6} cos_chunk_cpu={cos_chunk_cpu:.6} cos_seq_cpu={cos_seq_cpu:.6} argmax(pf={} seq={} cpu={})",
            argmax(&vk_pf.logits), argmax(&vk_seq.logits), argmax(&cpu.logits)
        );
        assert!(cos_pf_cpu > 0.999 && cos_chunk_cpu > 0.999 && cos_seq_cpu > 0.999);
        assert_eq!(argmax(&vk_pf.logits), argmax(&cpu.logits));
        assert_eq!(argmax(&vk_seq.logits), argmax(&cpu.logits));

        let mut s_ref = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        s_ref.prefill_tokens(&prompt).unwrap();
        let mut seq_logits = Vec::new();
        let mut seq_hids = Vec::new();
        for &tid in &draft {
            s_ref.forward_token(tid, true).unwrap();
            seq_logits.push(s_ref.logits.clone());
            seq_hids.push(s_ref.verify_hidden(0).to_vec());
        }

        for b in [2usize, 4, 8] {
            let mut s_ver = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
            s_ver.prefill_tokens(&prompt).unwrap();
            let mut ver_logits = Vec::new();
            s_ver.forward_verify_batch(&draft[..b], &mut ver_logits).unwrap();
            for t in 0..b {
                assert_bits_eq(&format!("lfm3 verify B={b} row={t}"), &ver_logits[t], &seq_logits[t]);
                assert_bits_eq(&format!("lfm3 verify_hidden B={b} row={t}"), s_ver.verify_hidden(t), &seq_hids[t]);
            }

            let mut s_vam = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
            s_vam.prefill_tokens(&prompt).unwrap();
            let mut ver_ids = Vec::new();
            s_vam.forward_verify_argmax(&draft[..b], &mut ver_ids).unwrap();
            for t in 0..b {
                assert_eq!(ver_ids[t], argmax(&seq_logits[t]), "lfm3 verify_argmax B={b} row={t}");
            }

            let keep = if b >= 4 { 3 } else { 1 };
            s_ver.commit_verify(b, keep).unwrap();
            assert_eq!(s_ver.pos, prompt.len() + keep);
            let follow = ((b * 19 + 5) % 128) as u32;
            s_ver.forward_token(follow, true).unwrap();

            let mut s_rb = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
            s_rb.prefill_tokens(&prompt).unwrap();
            for &tid in &draft[..keep] {
                s_rb.forward_token(tid, false).unwrap();
            }
            s_rb.forward_token(follow, true).unwrap();
            assert_bits_eq(&format!("lfm3 rollback B={b} keep={keep}"), &s_ver.logits, &s_rb.logits);
        }

        let mut st = HandoffState::default();
        vk_seq.export_state(&mut st).unwrap();
        assert_eq!(st.pos, 300);
        match &st.layers[0] {
            HandoffLayerState::Recurrent(r) => {
                assert_eq!(r.conv.len(), 6 * 128);
                assert!(r.s.is_empty());
            }
            other => panic!("expected ShortConv Recurrent at L0, got {other:?}"),
        }
        match &st.layers[3] {
            HandoffLayerState::Kv(kv) => {
                assert!(kv.sliding && kv.cap == 256);
            }
            other => panic!("expected SlidingAttn Kv at L3, got {other:?}"),
        }

        let probe = 42u32;
        let mut vk_can = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_can.import_state(&st).unwrap();
        let mut cpu_from_vk = Qwen35CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
        cpu_from_vk.import_state(&st).unwrap();
        let mut cpu_st = HandoffState::default();
        cpu.export_state(&mut cpu_st).unwrap();
        let mut vk_from_cpu = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_from_cpu.import_state(&cpu_st).unwrap();

        vk_seq.forward_token(probe, true).unwrap();
        vk_can.forward_token(probe, true).unwrap();
        cpu_from_vk.forward_token(probe, true).unwrap();
        vk_from_cpu.forward_token(probe, true).unwrap();

        let c1 = cosine_sim(&vk_can.logits, &vk_seq.logits);
        let c2 = cosine_sim(&cpu_from_vk.logits, &vk_seq.logits);
        let c3 = cosine_sim(&vk_from_cpu.logits, &vk_seq.logits);
        eprintln!("[PASS] synth lfm3_like_k7_sw256 handoff@300: vk->vk_can={c1:.6} vk->cpu={c2:.6} cpu->vk={c3:.6}");
        assert!(c1 > 0.999 && c2 > 0.999 && c3 > 0.999);
        assert_eq!(argmax(&vk_can.logits), argmax(&vk_seq.logits));
        assert_eq!(argmax(&cpu_from_vk.logits), argmax(&vk_seq.logits));
        assert_eq!(argmax(&vk_from_cpu.logits), argmax(&vk_seq.logits));
    }

    {
        let spec = SynthConvMixSpec {
            name: "lfm25_like_k3_moe",
            seed: 0x2026_0003,
            layer_kinds: vec![
                DenseLayerKind::ShortConv,
                DenseLayerKind::ShortConv,
                DenseLayerKind::FullAttn,
                DenseLayerKind::ShortConv,
            ],
            conv_kernel: 3,
            sandwich_norm: false,
            head_gate: false,
            sliding_window: 0,
            sliding_rope_theta: 0.0,
            hidden_size: 128,
            dense_intermediate: 256,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 5_000_000.0,
            vocab_size: 128,
            qk_norm: true,
            moe: Some(MoeFfnConfig {
                num_experts: 8,
                top_k: 4,
                expert_intermediate: 128,
                shared_intermediate: 0,
                first_moe_layer: 2,
                routed_scaling: 1.0,
                norm_eps: 1e-6,
            }),
        };
        let path = write_synth_conv_mix(&spec);
        let max_ctx = 64usize;
        let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&path).unwrap()).unwrap());
        let vk_model = Arc::new(Qwen35VulkanModel::load(WeightSource::open(&path).unwrap(), max_ctx).unwrap());
        let _ = fs::remove_file(&path);
        assert!(vk_model.max_slab_bytes() < 128 * 1024 * 1024);

        let prompt: Vec<u32> = (0..18).map(|i| ((i * 23 + 5) % 128) as u32).collect();
        let draft: Vec<u32> = (0..8).map(|i| ((i * 11 + 9) % 128) as u32).collect();

        let mut cpu = Qwen35CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
        cpu.prefill_tokens(&prompt).unwrap();
        let mut vk_pf = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_pf.prefill_tokens(&prompt).unwrap();
        let mut vk_seq = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        for (i, &tid) in prompt.iter().enumerate() {
            vk_seq.forward_token(tid, i + 1 == prompt.len()).unwrap();
        }
        let cos_seq_cpu = cosine_sim(&vk_seq.logits, &cpu.logits);
        let cos_pf_seq = cosine_sim(&vk_pf.logits, &vk_seq.logits);
        eprintln!(
            "[synth lfm25_like_k3_moe] cos_seq_cpu={cos_seq_cpu:.6} cos_pf_seq={cos_pf_seq:.6} argmax(pf={} seq={} cpu={})",
            argmax(&vk_pf.logits), argmax(&vk_seq.logits), argmax(&cpu.logits)
        );
        assert!(cos_seq_cpu > 0.999 && cos_pf_seq > 0.9999);
        assert_eq!(argmax(&vk_seq.logits), argmax(&cpu.logits));
        assert_eq!(argmax(&vk_pf.logits), argmax(&vk_seq.logits));

        let mut s_ref = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        s_ref.prefill_tokens(&prompt).unwrap();
        let mut seq_logits = Vec::new();
        for &tid in &draft {
            s_ref.forward_token(tid, true).unwrap();
            seq_logits.push(s_ref.logits.clone());
        }
        for (b, keep) in [(2usize, 1usize), (4, 2), (8, 5)] {
            let mut s_ver = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
            s_ver.prefill_tokens(&prompt).unwrap();
            let mut ver_logits = Vec::new();
            s_ver.forward_verify_batch(&draft[..b], &mut ver_logits).unwrap();
            for t in 0..b {
                assert_bits_eq(&format!("lfm25 verify B={b} row={t}"), &ver_logits[t], &seq_logits[t]);
            }
            s_ver.commit_verify(b, keep).unwrap();
            let follow = ((b * 7 + 1) % 128) as u32;
            s_ver.forward_token(follow, true).unwrap();
            let mut s_rb = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
            s_rb.prefill_tokens(&prompt).unwrap();
            for &tid in &draft[..keep] {
                s_rb.forward_token(tid, false).unwrap();
            }
            s_rb.forward_token(follow, true).unwrap();
            assert_bits_eq(&format!("lfm25 rollback B={b} keep={keep}"), &s_ver.logits, &s_rb.logits);
        }

        let mut st = HandoffState::default();
        vk_seq.export_state(&mut st).unwrap();
        let mut cpu_from_vk = Qwen35CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
        cpu_from_vk.import_state(&st).unwrap();
        let mut vk_can = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_can.import_state(&st).unwrap();
        let probe = 33u32;
        vk_seq.forward_token(probe, true).unwrap();
        cpu_from_vk.forward_token(probe, true).unwrap();
        vk_can.forward_token(probe, true).unwrap();
        assert!(cosine_sim(&cpu_from_vk.logits, &vk_seq.logits) > 0.999);
        assert!(cosine_sim(&vk_can.logits, &vk_seq.logits) > 0.999);
        assert_eq!(argmax(&cpu_from_vk.logits), argmax(&vk_seq.logits));
        assert_eq!(argmax(&vk_can.logits), argmax(&vk_seq.logits));
        eprintln!("[PASS] synth lfm25_like_k3_moe: verify B=2/4/8 + rollback BIT-EXACT + handoff PASS");
    }
}

fn run_real_lfm_model(model_path: &str, ref_prefix: &str, label: &str, needle_max_tokens: usize) {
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
    let rss_before_kb = read_proc_status_kb("VmRSS:").unwrap_or(0);
    let hwm_before_kb = read_proc_status_kb("VmHWM:").unwrap_or(0);
    let t_load = Instant::now();
    let ws_vk = WeightSource::open(mp).expect("open vk model");
    let vk_model = Arc::new(Qwen35VulkanModel::load(ws_vk, max_ctx).expect("load vk model"));
    let load_s = t_load.elapsed().as_secs_f64();
    let rss_after_kb = read_proc_status_kb("VmRSS:").unwrap_or(0);
    let hwm_after_kb = read_proc_status_kb("VmHWM:").unwrap_or(0);

    let max_slab = vk_model.max_slab_bytes();
    let dev_bytes = vk_model.device_bytes();
    let kv_8192 = vk_model.kv_total_bytes(8192);
    assert!(
        max_slab < 128 * 1024 * 1024,
        "{label}: weight slab {:.2} MiB >= 128 MiB Adreno limit",
        max_slab as f64 / (1024.0 * 1024.0)
    );
    eprintln!(
        "[{label}] loaded in {load_s:.2}s: layers={} hs={} inter={} heads={}/{} hd={} max_slab={:.2}MiB dev={:.2}MiB ({:.3}GiB) KV@8192={:.2}MiB | RSS {:.1}->{:.1}MiB HWM {:.1}->{:.1}MiB",
        vk_model.cfg.num_hidden_layers,
        vk_model.cfg.hidden_size,
        vk_model.cfg.intermediate_size,
        vk_model.cfg.num_attention_heads,
        vk_model.cfg.num_key_value_heads,
        vk_model.cfg.head_dim,
        max_slab as f64 / (1024.0 * 1024.0),
        dev_bytes as f64 / (1024.0 * 1024.0),
        dev_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        kv_8192 as f64 / (1024.0 * 1024.0),
        rss_before_kb as f64 / 1024.0,
        rss_after_kb as f64 / 1024.0,
        hwm_before_kb as f64 / 1024.0,
        hwm_after_kb as f64 / 1024.0,
    );

    let mut vk_sess = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).expect("vk session");
    let mut cpu_sess_slot: Option<Option<Qwen35CpuSession>> = None;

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

        vk_sess.reset();
        let t_pf = Instant::now();
        vk_sess.prefill_tokens(&ids).unwrap();
        let pf_s = t_pf.elapsed().as_secs_f64();
        let vk_logits0 = vk_sess.logits.clone();

        let n_gen = if case == "needle" {
            needle_max_tokens
        } else {
            ref_greedy.len().min(32)
        };
        let mut vk_gen = Vec::with_capacity(n_gen);
        let mut next = argmax(&vk_logits0);
        vk_gen.push(next);
        let t_dec = Instant::now();
        for _ in 1..n_gen {
            if vk_model.cfg.eos_token_ids.contains(&next) {
                break;
            }
            next = vk_sess.forward_token_argmax(next).unwrap();
            vk_gen.push(next);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let dec_tps = if vk_gen.len() > 1 { (vk_gen.len() - 1) as f64 / dec_s } else { 0.0 };
        let pf_tps = ids.len() as f64 / pf_s;
        let vk_text = vk_model.tokenizer.decode(&vk_gen);
        let cos_bf16 = bf16_row0.as_ref().map(|r0| cosine_sim(&vk_logits0, r0));

        let mut cos_cpu_str = String::from("n/a");
        let mut cos_cpu_bf16_str = String::from("n/a");
        if ids.len() <= 64 {
            let cpu_logits = get_or_compute_qwen35_cpu_logits(
                mp,
                label,
                case,
                max_ctx,
                &ids,
                &mut cpu_sess_slot,
                false,
            )
            .expect("lfm cpu logits");
            let cos_cpu = cosine_sim(&vk_logits0, &cpu_logits);
            let cpu_tok0 = argmax(&cpu_logits);
            cos_cpu_str = format!("{cos_cpu:.6} (tok0 vk={} cpu={})", vk_gen[0], cpu_tok0);
            if let Some(r0) = bf16_row0.as_ref() {
                cos_cpu_bf16_str = format!("{:.6}", cosine_sim(&cpu_logits, r0));
            }
            if cos_cpu <= 0.99 {
                vk_sess.reset();
                for (i, &tid) in ids.iter().enumerate() {
                    vk_sess.forward_token(tid, i + 1 == ids.len()).unwrap();
                }
                let cos_seq_cpu = cosine_sim(&vk_sess.logits, &cpu_logits);
                let cos_seq_pf = cosine_sim(&vk_sess.logits, &vk_logits0);
                let cos_seq_bf16 = bf16_row0.as_ref().map(|r0| cosine_sim(&vk_sess.logits, r0));
                eprintln!(
                    "[{label} {case}] diag: pf_vs_cpu={cos_cpu:.6} seq_vs_cpu={cos_seq_cpu:.6} seq_vs_pf={cos_seq_pf:.6} vk_bf16={:?} seq_bf16={:?} cpu_bf16={cos_cpu_bf16_str} tok0(seq={} pf={} cpu={cpu_tok0})",
                    cos_bf16.map(|c| format!("{c:.6}")),
                    cos_seq_bf16.map(|c| format!("{c:.6}")),
                    argmax(&vk_sess.logits),
                    vk_gen[0],
                );
                if case != "raw_france" || !label.starts_with("lfm2.5") {
                    assert!(cos_seq_cpu > 0.98, "[{label} {case}] seq_vs_cpu={cos_seq_cpu:.6}");
                }
            }
            if case != "raw_france" || !label.starts_with("lfm2.5") {
                assert!(cos_cpu > 0.98, "[{label} {case}] GPU vs CPU cosine too low: {cos_cpu:.6}");
            } else {
                assert_eq!(vk_gen[0], cpu_tok0, "[{label} {case}] tok0 mismatch");
            }
        }

        let match_prefix = vk_gen.iter().zip(ref_greedy.iter()).take_while(|(a, b)| a == b).count();
        eprintln!(
            "[{label} {case}] ids={} pf={pf_tps:.1}tok/s dec={dec_tps:.1}tok/s cos_vk_bf16={:?} cos_cpu_bf16={} cos_vk_cpu={} greedy_prefix={}/{} text={:?}",
            ids.len(),
            cos_bf16.map(|c| format!("{c:.6}")),
            cos_cpu_bf16_str,
            cos_cpu_str,
            match_prefix,
            ref_greedy.len().min(n_gen),
            vk_text
        );
        if case == "needle" {
            assert!(
                vk_text.contains("ORION-9472"),
                "[{label} needle] expected ORION-9472 in output ({} toks), got {vk_text:?}",
                vk_gen.len()
            );
        }
    }

    if let Some(obj) = ref_root.get("needle") {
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
        vk_sess.prefill_tokens(&ids).unwrap();
        let mut seq = Vec::new();
        for &tid in &draft {
            vk_sess.forward_token(tid, true).unwrap();
            seq.push(vk_sess.logits.clone());
        }

        vk_sess.reset();
        vk_sess.prefill_tokens(&ids).unwrap();
        let mut ver = Vec::new();
        vk_sess.forward_verify_batch(&draft, &mut ver).unwrap();
        for t in 0..draft.len() {
            assert_bits_eq(&format!("{label} verify B=4 row={t}"), &ver[t], &seq[t]);
        }
        vk_sess.commit_verify(draft.len(), 2).unwrap();
        vk_sess.forward_token(draft[2], true).unwrap();
        assert_bits_eq(&format!("{label} post-rollback keep=2"), &vk_sess.logits, &seq[2]);
        eprintln!("[{label}] verify B=4 + rollback (past needle len={}) BIT-EXACT PASS", ids.len());

        let mut st = HandoffState::default();
        vk_sess.export_state(&mut st).unwrap();
        let mut vk_sess2 = Qwen35VulkanSession::new(Arc::clone(&vk_model), max_ctx).unwrap();
        vk_sess2.import_state(&st).unwrap();
        vk_sess.forward_token(draft[3], true).unwrap();
        vk_sess2.forward_token(draft[3], true).unwrap();
        let cos_state = cosine_sim(&vk_sess2.logits, &vk_sess.logits);
        assert!(cos_state > 0.999, "{label}: state handoff cos={cos_state:.6}");
        assert_eq!(argmax(&vk_sess2.logits), argmax(&vk_sess.logits), "{label}: state handoff argmax");
        eprintln!("[{label}] state handoff@{pos} PASS (cos={cos_state:.6}, argmax match)", pos = vk_sess.pos - 1);

        let mut tok = argmax(&vk_sess.logits);
        for _ in 0..4 {
            tok = vk_sess.forward_token_argmax(tok).unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..64 {
            tok = vk_sess.forward_token_argmax(tok).unwrap();
        }
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[{label} bench] 64-tok decode: {:.2} tok/s ({:.2} ms/tok, last_tok={tok})",
            64.0 / dt,
            dt * 1e3 / 64.0
        );

        let pf_ids: Vec<u32> = (0..256).map(|i| ids[i % ids.len()]).collect();
        vk_sess.reset();
        vk_sess.prefill_tokens(&pf_ids[..64]).unwrap();
        vk_sess.reset();
        let t_pf0 = Instant::now();
        vk_sess.prefill_tokens(&pf_ids).unwrap();
        let pf_dt = t_pf0.elapsed().as_secs_f64();
        eprintln!(
            "[{label} bench] 256-tok prefill: {:.2} tok/s ({:.2} ms total)",
            256.0 / pf_dt,
            pf_dt * 1e3
        );
    }
}

#[test]
fn real_lfm3_1_7b_q4() {
    run_real_lfm_model(
        "/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/lfm3-1.7b",
        "lfm3-1.7b-q4",
        300,
    );
}

#[test]
fn real_lfm3_1_7b_q3m() {
    run_real_lfm_model(
        "/srv/code/aegon/.local/models/lfm3-1.7b-q3m.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/lfm3-1.7b",
        "lfm3-1.7b-q3m",
        300,
    );
}

#[test]
fn real_lfm2_5_8b_q4() {
    run_real_lfm_model(
        "/srv/code/aegon/.local/models/lfm2.5-8b-q4.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/lfm2.5-8b",
        "lfm2.5-8b-q4",
        300,
    );
}

#[test]
fn real_lfm2_5_8b_q3m() {
    run_real_lfm_model(
        "/srv/code/aegon/.local/models/lfm2.5-8b-q3m.aegon",
        "/srv/code/aegon/.local/missions/model-expansion/ref/lfm2.5-8b",
        "lfm2.5-8b-q3m",
        300,
    );
}

#[test]
fn dense_fitq_vk_parity() {
    use aegon_core::fitq::{
        FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record,
    };

    let make_sign_words = |n: usize, rng: &mut Rng| -> Vec<u32> {
        (0..n.div_ceil(32)).map(|_| rng.next_u64() as u32).collect()
    };
    let make_fitq_mat = |rows: usize,
                         cols: usize,
                         code_name: &str,
                         rot_in: usize,
                         rot_out: usize,
                         rng: &mut Rng|
     -> Vec<u8> {
        let s_row: Vec<f32> = if code_name == "plain8" {
            (0..rows).map(|r| 0.0003 + 0.000004 * (r as f32)).collect()
        } else {
            (0..rows).map(|r| 0.002 + 0.00004 * (r as f32)).collect()
        };
        let in_sw = if rot_in > 1 {
            Some(make_sign_words(cols, rng))
        } else {
            None
        };
        let out_sw = if rot_out > 1 {
            Some(make_sign_words(rows, rng))
        } else {
            None
        };
        let (code_id, unit, raw) = if code_name == "plain8" {
            let bytes: Vec<u8> = (0..rows * cols)
                .map(|_| (rng.next_u64() & 0xFF) as u8)
                .collect();
            (FITQ_PLAIN8_CODE_ID, 1.0f32, bytes)
        } else {
            let spec = fitq_code_by_name(code_name).unwrap();
            let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
            let mut bytes = Vec::with_capacity(nw * 4);
            for _ in 0..nw {
                bytes.extend_from_slice(&(rng.next_u64() as u32).to_le_bytes());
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
        rec
    };

    let hs = 128usize;
    let inter = 256usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 64usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let vocab_size = 64usize;
    let max_ctx = 64usize;

    let mut rng = Rng::new(0xF17C_D3A5_E001_0007);
    let cfg = Qwen35Config {
        vocab_size,
        hidden_size: hs,
        intermediate_size: inter,
        num_hidden_layers: 2,
        full_attention_interval: 1,
        num_attention_heads: num_heads,
        num_key_value_heads: num_kv_heads,
        head_dim,
        rotary_dim: head_dim,
        mrope_sections: Qwen35Config::default_mrope_sections(head_dim),
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: true,
        gated_attention: false,
        attention_scale: 1.0 / (head_dim as f32).sqrt(),
        moe: None,
        conv_mix: None,
    };

    let path = std::env::temp_dir().join(format!(
        "aegon_vk_dense_fitq_parity_{}.aegon",
        std::process::id()
    ));
    let mut wr = AegonWriter::create(
        &path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &make_minimal_tokenizer(vocab_size),
    )
    .unwrap();
    add_embed_matrix(&mut wr, "token_embd.weight", vocab_size, hs, SynthQuant::Q4, &mut rng, 0.2);
    add_quant_matrix(&mut wr, "output.weight", vocab_size, hs, SynthQuant::Q4, &mut rng, 0.15);
    add_f32_vec(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);

    let layer_specs: [[(&str, &str, usize, usize, usize, usize); 7]; 2] = [
        [
            ("attn_q.weight", "fq2", q_dim, hs, 64, 1),
            ("attn_k.weight", "fq2p5", kv_dim, hs, 64, 32),
            ("attn_v.weight", "fq3", kv_dim, hs, 1, 1),
            ("attn_output.weight", "plain8", hs, q_dim, 64, 32),
            ("ffn_gate.weight", "fq2", inter, hs, 64, 32),
            ("ffn_up.weight", "fq2p5", inter, hs, 64, 1),
            ("ffn_down.weight", "fq3", hs, inter, 64, 32),
        ],
        [
            ("attn_q.weight", "plain8", q_dim, hs, 64, 1),
            ("attn_k.weight", "fq3", kv_dim, hs, 64, 32),
            ("attn_v.weight", "fq2", kv_dim, hs, 64, 32),
            ("attn_output.weight", "fq2p5", hs, q_dim, 1, 1),
            ("ffn_gate.weight", "plain8", inter, hs, 64, 32),
            ("ffn_up.weight", "fq3", inter, hs, 64, 1),
            ("ffn_down.weight", "fq2", hs, inter, 1, 32),
        ],
    ];

    for (l, specs) in layer_specs.iter().enumerate() {
        let p = format!("blk.{l}");
        let attn_norm: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.1)).collect();
        let post_norm: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.1)).collect();
        let q_norm: Vec<f32> = (0..head_dim).map(|_| 0.9 + rng.f32(0.1)).collect();
        let k_norm: Vec<f32> = (0..head_dim).map(|_| 0.9 + rng.f32(0.1)).collect();
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &attn_norm);
        add_f32_vec(&mut wr, &format!("{p}.post_attention_norm.weight"), &post_norm);
        add_f32_vec(&mut wr, &format!("{p}.attn_q_norm.weight"), &q_norm);
        add_f32_vec(&mut wr, &format!("{p}.attn_k_norm.weight"), &k_norm);
        for &(suffix, code_name, rows, cols, rot_in, rot_out) in specs {
            let blob = make_fitq_mat(rows, cols, code_name, rot_in, rot_out, &mut rng);
            wr.add_tensor(
                &format!("{p}.{suffix}"),
                DType::Fitq,
                &[rows as u64, cols as u64],
                &blob,
            )
            .unwrap();
        }
    }
    wr.finish().unwrap();

    let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&path).unwrap()).unwrap());
    let vk_model = Arc::new(Qwen35VulkanModel::load(WeightSource::open(&path).unwrap(), max_ctx).unwrap());
    let mut cpu_sess = Qwen35CpuSession::new(cpu_model, max_ctx, 2);
    let mut vk_sess = Qwen35VulkanSession::new(vk_model, max_ctx).unwrap();

    let decode_ids = [1u32, 7, 13, 29, 3, 41];
    for (step, &tid) in decode_ids.iter().enumerate() {
        cpu_sess.forward_token(tid, true).unwrap();
        vk_sess.forward_token(tid, true).unwrap();
        let h_diff = max_abs_diff(vk_sess.verify_hidden(0), cpu_sess.last_hidden());
        let h_cos = cosine_sim(vk_sess.verify_hidden(0), cpu_sess.last_hidden());
        let diff = max_abs_diff(&vk_sess.logits, &cpu_sess.logits);
        let l_cos = cosine_sim(&vk_sess.logits, &cpu_sess.logits);
        assert!(
            h_cos > 0.99999 && h_diff <= 1e-2,
            "dense_fitq_vk_parity decode step={step} hidden h_cos={h_cos:.7} h_max={h_diff:.3e}"
        );
        assert!(
            l_cos > 0.9999 && diff <= 2.5e-2,
            "dense_fitq_vk_parity decode step={step} logits l_cos={l_cos:.7} l_max={diff:.3e}"
        );
        assert_eq!(
            argmax(&vk_sess.logits),
            argmax(&cpu_sess.logits),
            "dense_fitq_vk_parity decode step={step} argmax mismatch"
        );
    }

    let prompt: Vec<u32> = (0..32u32).map(|i| (i * 5 + 3) % vocab_size as u32).collect();
    cpu_sess.reset();
    vk_sess.reset();
    cpu_sess.prefill_tokens(&prompt).unwrap();
    vk_sess.prefill_tokens(&prompt).unwrap();
    let pf_diff = max_abs_diff(&vk_sess.logits, &cpu_sess.logits);
    let pf_cos = cosine_sim(&vk_sess.logits, &cpu_sess.logits);
    assert!(
        pf_cos > 0.9999 && pf_diff <= 2.5e-2,
        "dense_fitq_vk_parity prefill B=32 l_cos={pf_cos:.7} l_max={pf_diff:.3e}"
    );
    assert_eq!(
        argmax(&vk_sess.logits),
        argmax(&cpu_sess.logits),
        "dense_fitq_vk_parity prefill B=32 argmax mismatch"
    );
    let vk_pf_logits = vk_sess.logits.clone();
    let vk_pf_hidden = vk_sess.verify_hidden(0).to_vec();

    cpu_sess.forward_token(11, true).unwrap();
    vk_sess.forward_token(11, true).unwrap();
    let post_diff = max_abs_diff(&vk_sess.logits, &cpu_sess.logits);
    let post_cos = cosine_sim(&vk_sess.logits, &cpu_sess.logits);
    assert!(
        post_cos > 0.9999 && post_diff <= 2.5e-2,
        "dense_fitq_vk_parity post-prefill decode l_cos={post_cos:.7} l_max={post_diff:.3e}"
    );
    assert_eq!(
        argmax(&vk_sess.logits),
        argmax(&cpu_sess.logits),
        "dense_fitq_vk_parity post-prefill decode argmax mismatch"
    );
    let vk_post_logits = vk_sess.logits.clone();
    let vk_post_hidden = vk_sess.verify_hidden(0).to_vec();

    let mut vk_seq = Qwen35VulkanSession::new(Arc::clone(&vk_sess.model), max_ctx).unwrap();
    for (i, &tid) in prompt.iter().enumerate() {
        vk_seq.forward_token(tid, i + 1 == prompt.len()).unwrap();
    }
    assert_bits_eq("dense_fitq_vk_parity vk prefill B=32 vs vk sequential hidden", &vk_pf_hidden, vk_seq.verify_hidden(0));
    let pf_vs_seq_cos = cosine_sim(&vk_pf_logits, &vk_seq.logits);
    assert!(
        pf_vs_seq_cos > 0.9999,
        "dense_fitq_vk_parity vk prefill B=32 vs vk sequential logits l_cos={pf_vs_seq_cos:.7}"
    );
    assert_eq!(
        argmax(&vk_pf_logits),
        argmax(&vk_seq.logits),
        "dense_fitq_vk_parity vk prefill B=32 vs vk sequential argmax mismatch"
    );
    vk_seq.forward_token(11, true).unwrap();
    assert_bits_eq("dense_fitq_vk_parity vk post-prefill vs vk sequential hidden", &vk_post_hidden, vk_seq.verify_hidden(0));
    assert_bits_eq("dense_fitq_vk_parity vk post-prefill vs vk sequential logits", &vk_post_logits, &vk_seq.logits);

    let draft = [4u32, 9, 17, 25];
    let mut seq_draft_logits = Vec::with_capacity(draft.len());
    for &tid in &draft {
        vk_seq.forward_token(tid, true).unwrap();
        seq_draft_logits.push(vk_seq.logits.clone());
    }
    let mut ver_logits = Vec::new();
    vk_sess.forward_verify_batch(&draft, &mut ver_logits).unwrap();
    for t in 0..draft.len() {
        assert_bits_eq(
            &format!("dense_fitq_vk_parity vk verify B=4 row={t} vs vk sequential logits"),
            &ver_logits[t],
            &seq_draft_logits[t],
        );
    }

    let _ = fs::remove_file(&path);
}

#[test]
fn dense_fitq_vk_kernel_exact_parity() {
    use aegon_core::fitq::{
        FITQ_CODES, FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name,
        matvec_fitq_matrix_f32, pack_fitq_matrix_record, ring_word_counts,
    };
    use aegon_vulkan::ops::SlabBuilder;
    use aegon_vulkan::vk::{FitqMatMeta, MatKind, MatSlice, VkContext};

    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng::new(0xD35E_F17C_7777_0001);
    let make_signs = |n: usize, r: &mut Rng| -> Vec<u32> {
        let mut w: Vec<u32> = (0..n.div_ceil(32)).map(|_| r.next_u64() as u32).collect();
        let rem = n & 31;
        if rem != 0 {
            let last = w.len() - 1;
            w[last] &= (1u32 << rem) - 1;
        }
        w
    };
    let check_case_batches = |code_name: &str,
                              rows: usize,
                              cols: usize,
                              rot_in: usize,
                              rot_out: usize,
                              batches: &[usize],
                              r: &mut Rng| {
        let s_row: Vec<f32> = if code_name == "plain8" {
            (0..rows).map(|i| 0.0005 + 0.00001 * (i as f32)).collect()
        } else {
            (0..rows).map(|i| 0.004 + 0.00005 * (i as f32)).collect()
        };
        let in_sw: Option<Vec<u32>> = if rot_in > 1 {
            Some(make_signs(cols, r))
        } else {
            None
        };
        let out_sw: Option<Vec<u32>> = if rot_out > 1 {
            Some(make_signs(rows, r))
        } else {
            None
        };
        let (code_id, unit, raw) = if code_name == "plain8" {
            let bytes: Vec<u8> = (0..rows * cols).map(|_| (r.next_u64() & 0xFF) as u8).collect();
            (FITQ_PLAIN8_CODE_ID, 1.0f32, bytes)
        } else {
            let spec = fitq_code_by_name(code_name).unwrap();
            let n_steps = 256 / spec.vec_len;
            let (wc, _wf) = ring_word_counts(spec, n_steps).unwrap();
            let cpad = 32 * wc - n_steps * spec.ks_c;
            let cpad_mask = if cpad > 0 { !((1u32 << cpad) - 1) } else { u32::MAX };
            let n_tiles = (rows / 16) * (cols / 16);
            let mut bytes = Vec::with_capacity(n_tiles * spec.words_per_tile * 4);
            for _ in 0..n_tiles {
                for wi in 0..spec.words_per_tile {
                    let mut w = r.next_u64() as u32;
                    if wi + 1 == wc {
                        w &= cpad_mask;
                    }
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
            }
            (spec.id, spec.default_unit, bytes)
        };
        let (rec, hdr) = pack_fitq_matrix_record(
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

        let mut sb = SlabBuilder::new();
        sb.data.extend_from_slice(&rec);
        let slab = sb.upload(&vk).unwrap();
        let mat = MatSlice {
            qs_word_off: hdr.streams_off_w,
            hi1_word_off: 0,
            sc_word_off: hdr.srow_off_w,
            rows: hdr.rows,
            cols: hdr.cols,
            kind: MatKind::Fitq,
            had_log2: 0,
            fitq: FitqMatMeta {
                code_id: hdr.code_id,
                rot_in: hdr.rot_in,
                rot_out: hdr.rot_out,
                unit_bits: hdr.unit_bits,
                in_signs_word_off: if hdr.rot_in > 1 { hdr.in_signs_off_w } else { 0 },
                out_signs_word_off: if hdr.rot_out > 1 { hdr.out_signs_off_w } else { 0 },
            },
        };

        let max_batch = *batches.iter().max().unwrap();
        let x_all: Vec<f32> = (0..max_batch * cols).map(|_| r.f32(1.0)).collect();
        let mut y_ref_all = vec![0.0f32; max_batch * rows];
        for t in 0..max_batch {
            matvec_fitq_matrix_f32(
                &rec,
                &x_all[t * cols..(t + 1) * cols],
                &mut y_ref_all[t * rows..(t + 1) * rows],
            )
            .unwrap();
        }
        let x_buf = vk.alloc_buffer(max_batch * cols * 4, true).unwrap();
        let rot_buf = vk.alloc_buffer(max_batch * cols * 4, false).unwrap();
        let y_buf = vk.alloc_buffer(max_batch * rows * 4, true).unwrap();
        // SAFETY: x_buf is host-visible and sized for x_all.len() * 4 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(x_all.as_ptr() as *const u8, x_buf.mapped, max_batch * cols * 4);
        }
        for &batch in batches {
            vk.begin_batch().unwrap();
            vk.dispatch_fitq_mat(
                &slab,
                &mat,
                &x_buf,
                &rot_buf,
                &y_buf,
                0,
                0,
                0,
                batch as u32,
                rows as u32,
            )
            .unwrap();
            vk.submit_and_wait().unwrap();

            let mut y_vk = vec![0.0f32; batch * rows];
            // SAFETY: y_buf is host-visible and sized for y_vk.len() * 4 bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(y_buf.mapped, y_vk.as_mut_ptr() as *mut u8, batch * rows * 4);
            }
            let diff = max_abs_diff(&y_vk, &y_ref_all[..batch * rows]);
            assert!(
                diff <= 1e-5,
                "dense_fitq_vk_kernel_exact_parity {code_name} ({rows}x{cols} rot=({rot_in},{rot_out}) B={batch}): max_abs={diff:.3e} > 1e-5"
            );
        }
        vk.free_buffer(slab);
        vk.free_buffer(x_buf);
        vk.free_buffer(rot_buf);
        vk.free_buffer(y_buf);
    };

    let shapes: [(usize, usize, usize, usize); 16] = [
        (48, 128, 1, 1),
        (128, 128, 2, 4),
        (128, 128, 4, 8),
        (544, 256, 8, 16),
        (128, 128, 16, 32),
        (128, 256, 32, 64),
        (1024, 256, 64, 1),
        (256, 256, 128, 128),
        (256, 128, 1, 256),
        (128, 256, 256, 16),
        (544, 128, 64, 16),
        (128, 128, 8, 8),
        (48, 128, 64, 16),
        (128, 128, 4, 2),
        (1024, 256, 128, 256),
        (544, 256, 64, 32),
    ];
    let all_batches = [1usize, 3, 8, 13, 32];
    for (i, spec) in FITQ_CODES.iter().enumerate() {
        let (rows, cols, rot_in, rot_out) = shapes[i];
        check_case_batches(spec.name, rows, cols, rot_in, rot_out, &all_batches, &mut rng);
    }
    let (p_rows, p_cols, p_ri, p_ro) = shapes[15];
    check_case_batches("plain8", p_rows, p_cols, p_ri, p_ro, &all_batches, &mut rng);

    check_case_batches("fq2", 48, 128, 64, 16, &all_batches, &mut rng);
    check_case_batches("fq2", 544, 128, 64, 16, &all_batches, &mut rng);
    check_case_batches("fq2", 1024, 128, 64, 16, &all_batches, &mut rng);
    check_case_batches("fq2", 128, 2048, 2048, 1, &[2], &mut rng);
    check_case_batches("fq2", 32, 2048, 2, 2, &[65], &mut rng);
    check_case_batches("fq3", 2048, 16, 1, 2, &[65], &mut rng);

    let dummy = vk.alloc_buffer(256, true).unwrap();
    let q4_mat = MatSlice {
        rows: 16,
        cols: 16,
        kind: MatKind::Q4G32,
        ..Default::default()
    };
    assert!(
        vk.dispatch_fitq_mat(&dummy, &q4_mat, &dummy, &dummy, &dummy, 0, 0, 0, 1, 16)
            .is_err()
    );
    let zero_rot_mat = MatSlice {
        rows: 16,
        cols: 16,
        kind: MatKind::Fitq,
        fitq: FitqMatMeta {
            code_id: 6,
            rot_in: 0,
            rot_out: 1,
            unit_bits: 1.0f32.to_bits(),
            in_signs_word_off: 0,
            out_signs_word_off: 0,
        },
        ..Default::default()
    };
    assert!(
        vk.dispatch_fitq_mat(&dummy, &zero_rot_mat, &dummy, &dummy, &dummy, 0, 0, 0, 1, 16)
            .is_err()
    );
    let bad_stride_mat = MatSlice {
        rows: 16,
        cols: 16,
        kind: MatKind::Fitq,
        fitq: FitqMatMeta {
            code_id: 6,
            rot_in: 1,
            rot_out: 2,
            unit_bits: 1.0f32.to_bits(),
            in_signs_word_off: 0,
            out_signs_word_off: 0,
        },
        ..Default::default()
    };
    assert!(
        vk.dispatch_fitq_mat(&dummy, &bad_stride_mat, &dummy, &dummy, &dummy, 0, 0, 0, 2, 32)
            .is_err()
    );
    vk.free_buffer(dummy);
}

#[test]
fn dense_fitq_vk_rejects_invalid_loads() {
    use aegon_core::fitq::{FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record};
    use aegon_vulkan::ops::SlabBuilder;
    use aegon_vulkan::vk::{push_matrix_auto, push_matrix_auto_allow_fitq};

    let mut rng = Rng::new(0xBADF_17C0_0001_0002);
    let make_fitq = |rows: usize, cols: usize, r: &mut Rng| -> Vec<u8> {
        let spec = fitq_code_by_name("fq2").unwrap();
        let s_row: Vec<f32> = (0..rows).map(|i| 0.002 + 0.00004 * (i as f32)).collect();
        let in_sw: Vec<u32> = (0..cols.div_ceil(32)).map(|_| r.next_u64() as u32).collect();
        let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
        let mut raw = Vec::with_capacity(nw * 4);
        for _ in 0..nw {
            raw.extend_from_slice(&(r.next_u64() as u32).to_le_bytes());
        }
        pack_fitq_matrix_record(
            rows,
            cols,
            &FitqMatrixPackInput {
                code_id: spec.id,
                rot_in: 64,
                rot_out: 1,
                unit: spec.default_unit,
                streams_or_u8: &raw,
                s_row: &s_row,
                in_signs_words: Some(&in_sw),
                out_signs_words: None,
            },
        )
        .unwrap()
        .0
    };

    let hs = 128usize;
    let vocab_size = 64usize;
    let cfg_untied = Qwen35Config {
        vocab_size,
        hidden_size: hs,
        intermediate_size: 256,
        num_hidden_layers: 0,
        full_attention_interval: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: Qwen35Config::default_mrope_sections(64),
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: true,
        gated_attention: false,
        attention_scale: 1.0 / 8.0,
        moe: None,
        conv_mix: None,
    };

    let untied_path = std::env::temp_dir().join(format!(
        "aegon_vk_dense_fitq_invalid_untied_{}.aegon",
        std::process::id()
    ));
    let mut wr = AegonWriter::create(
        &untied_path,
        ArchId::GqaDense,
        &cfg_untied.to_json_bytes(),
        &make_minimal_tokenizer(vocab_size),
    )
    .unwrap();
    let mat_blob = make_fitq(hs, hs, &mut rng);
    wr.add_tensor("normal_fitq", DType::Fitq, &[hs as u64, hs as u64], &mat_blob)
        .unwrap();
    wr.add_tensor_with_flags(
        "had_fitq",
        DType::Fitq,
        &[hs as u64, hs as u64],
        6,
        &mat_blob,
    )
    .unwrap();
    let head_blob = make_fitq(vocab_size, hs, &mut rng);
    wr.add_tensor("output.weight", DType::Fitq, &[vocab_size as u64, hs as u64], &head_blob)
        .unwrap();
    wr.finish().unwrap();

    let ws = WeightSource::open(&untied_path).unwrap();
    let mut sb = SlabBuilder::new();
    let err_default = push_matrix_auto(&mut sb, &ws, "normal_fitq")
        .err()
        .expect("push_matrix_auto must reject FITQ by default");
    assert!(
        err_default.contains("FITQ"),
        "unexpected default FITQ error: {err_default}"
    );
    assert!(push_matrix_auto_allow_fitq(&mut sb, &ws, "normal_fitq").is_ok());
    let err_had = push_matrix_auto_allow_fitq(&mut sb, &ws, "had_fitq")
        .err()
        .expect("push_matrix_auto_allow_fitq must reject non-zero had_log2");
    assert!(
        err_had.contains("had_log2"),
        "unexpected had_log2 FITQ error: {err_had}"
    );
    let err_head = Qwen35VulkanModel::load(ws, 64)
        .err()
        .expect("Qwen35VulkanModel::load must reject FITQ output.weight early");
    assert!(
        err_head.contains("FITQ lm_head"),
        "unexpected FITQ head error: {err_head}"
    );
    let _ = fs::remove_file(&untied_path);

    let mut cfg_tied = cfg_untied;
    cfg_tied.tie_word_embeddings = true;
    let tied_path = std::env::temp_dir().join(format!(
        "aegon_vk_dense_fitq_invalid_tied_{}.aegon",
        std::process::id()
    ));
    let mut wr = AegonWriter::create(
        &tied_path,
        ArchId::GqaDense,
        &cfg_tied.to_json_bytes(),
        &make_minimal_tokenizer(vocab_size),
    )
    .unwrap();
    wr.add_tensor(
        "token_embd.weight",
        DType::Fitq,
        &[vocab_size as u64, hs as u64],
        &head_blob,
    )
    .unwrap();
    wr.finish().unwrap();

    let ws_tied = WeightSource::open(&tied_path).unwrap();
    let err_tied = Qwen35VulkanModel::load(ws_tied, 64)
        .err()
        .expect("Qwen35VulkanModel::load must reject tied FITQ token_embd.weight early");
    assert!(
        err_tied.contains("FITQ lm_head"),
        "unexpected tied FITQ head error: {err_tied}"
    );
    let _ = fs::remove_file(&tied_path);
}

#[test]
fn dense_fitq_vk_deltanet_shortconv_gated_parity() {
    use aegon_core::fitq::{
        FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record,
    };

    let make_sign_words = |n: usize, rng: &mut Rng| -> Vec<u32> {
        let mut w: Vec<u32> = (0..n.div_ceil(32)).map(|_| rng.next_u64() as u32).collect();
        let rem = n & 31;
        if rem != 0 {
            let last = w.len() - 1;
            w[last] &= (1u32 << rem) - 1;
        }
        w
    };
    let make_fitq_mat = |rows: usize,
                         cols: usize,
                         code_name: &str,
                         rot_in: usize,
                         rot_out: usize,
                         rng: &mut Rng|
     -> Vec<u8> {
        let s_row: Vec<f32> = if code_name == "plain8" {
            (0..rows).map(|r| 0.0003 + 0.000004 * (r as f32)).collect()
        } else {
            (0..rows).map(|r| 0.002 + 0.00004 * (r as f32)).collect()
        };
        let in_sw = if rot_in > 1 {
            Some(make_sign_words(cols, rng))
        } else {
            None
        };
        let out_sw = if rot_out > 1 {
            Some(make_sign_words(rows, rng))
        } else {
            None
        };
        let (code_id, unit, raw) = if code_name == "plain8" {
            let bytes: Vec<u8> = (0..rows * cols)
                .map(|_| (rng.next_u64() & 0xFF) as u8)
                .collect();
            (FITQ_PLAIN8_CODE_ID, 1.0f32, bytes)
        } else {
            let spec = fitq_code_by_name(code_name).unwrap();
            let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
            let mut bytes = Vec::with_capacity(nw * 4);
            for _ in 0..nw {
                bytes.extend_from_slice(&(rng.next_u64() as u32).to_le_bytes());
            }
            (spec.id, spec.default_unit, bytes)
        };
        pack_fitq_matrix_record(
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
        .unwrap()
        .0
    };
    let add_f32_2d = |wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, vals: &[f32]| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        wr.add_tensor(name, DType::F32, &[rows as u64, cols as u64], &bytes)
            .unwrap();
    };

    let hs = 128usize;
    let inter = 256usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 64usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let ssm_conv_kernel = 4usize;
    let ssm_state_size = 32usize;
    let ssm_num_k_heads = 2usize;
    let ssm_num_v_heads = 2usize;
    let ssm_inner_size = 128usize;
    let ssm_d_v = ssm_inner_size / ssm_num_v_heads;
    let qkv_dim = 2 * ssm_num_k_heads * ssm_state_size + ssm_inner_size;
    let conv_kernel = 3usize;
    let vocab_size = 64usize;
    let max_ctx = 64usize;

    let mut rng = Rng::new(0xF17C_D317_5C01_9A7E);
    let cfg = Qwen35Config {
        vocab_size,
        hidden_size: hs,
        intermediate_size: inter,
        num_hidden_layers: 3,
        full_attention_interval: 1,
        num_attention_heads: num_heads,
        num_key_value_heads: num_kv_heads,
        head_dim,
        rotary_dim: head_dim,
        mrope_sections: Qwen35Config::default_mrope_sections(head_dim),
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel,
        ssm_state_size,
        ssm_num_k_heads,
        ssm_num_v_heads,
        ssm_inner_size,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: true,
        gated_attention: true,
        attention_scale: 1.0 / (head_dim as f32).sqrt(),
        moe: None,
        conv_mix: Some(ConvMixConfig {
            layer_kinds: vec![
                DenseLayerKind::DeltaNet,
                DenseLayerKind::ShortConv,
                DenseLayerKind::FullAttn,
            ],
            conv_kernel,
            sandwich_norm: false,
            head_gate: false,
            sliding_window: 0,
            sliding_rope_theta: 0.0,
        }),
    };

    let path = std::env::temp_dir().join(format!(
        "aegon_vk_dense_fitq_hybrid_{}.aegon",
        std::process::id()
    ));
    let mut wr = AegonWriter::create(
        &path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &make_minimal_tokenizer(vocab_size),
    )
    .unwrap();
    add_embed_matrix(&mut wr, "token_embd.weight", vocab_size, hs, SynthQuant::Q4, &mut rng, 0.2);
    add_quant_matrix(&mut wr, "output.weight", vocab_size, hs, SynthQuant::Q4, &mut rng, 0.15);
    add_f32_vec(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);

    for l in 0..3 {
        let p = format!("blk.{l}");
        let attn_norm: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.1)).collect();
        let post_norm: Vec<f32> = (0..hs).map(|_| 0.9 + rng.f32(0.1)).collect();
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &attn_norm);
        add_f32_vec(&mut wr, &format!("{p}.post_attention_norm.weight"), &post_norm);

        match l {
            0 => {
                let qkv_b = make_fitq_mat(qkv_dim, hs, "fq2", 64, 32, &mut rng);
                let gate_b = make_fitq_mat(ssm_inner_size, hs, "fq3", 64, 1, &mut rng);
                let out_b = make_fitq_mat(hs, ssm_inner_size, "plain8", 64, 32, &mut rng);
                wr.add_tensor(&format!("{p}.attn_qkv.weight"), DType::Fitq, &[qkv_dim as u64, hs as u64], &qkv_b).unwrap();
                wr.add_tensor(&format!("{p}.attn_gate.weight"), DType::Fitq, &[ssm_inner_size as u64, hs as u64], &gate_b).unwrap();
                wr.add_tensor(&format!("{p}.ssm_out.weight"), DType::Fitq, &[hs as u64, ssm_inner_size as u64], &out_b).unwrap();
                let alpha_w: Vec<f32> = (0..ssm_num_v_heads * hs).map(|_| rng.f32(0.1)).collect();
                let beta_w: Vec<f32> = (0..ssm_num_v_heads * hs).map(|_| rng.f32(0.1)).collect();
                let conv_w: Vec<f32> = (0..ssm_conv_kernel * qkv_dim).map(|_| rng.f32(0.2)).collect();
                let ssm_a: Vec<f32> = (0..ssm_num_v_heads).map(|i| -0.4 - 0.1 * (i as f32)).collect();
                let dt_bias: Vec<f32> = (0..ssm_num_v_heads).map(|_| rng.f32(0.1)).collect();
                let ssm_norm: Vec<f32> = (0..ssm_d_v).map(|_| 0.9 + rng.f32(0.1)).collect();
                add_f32_2d(&mut wr, &format!("{p}.ssm_alpha.weight"), ssm_num_v_heads, hs, &alpha_w);
                add_f32_2d(&mut wr, &format!("{p}.ssm_beta.weight"), ssm_num_v_heads, hs, &beta_w);
                add_f32_2d(&mut wr, &format!("{p}.ssm_conv1d.weight"), qkv_dim, ssm_conv_kernel, &conv_w);
                add_f32_vec(&mut wr, &format!("{p}.ssm_a"), &ssm_a);
                add_f32_vec(&mut wr, &format!("{p}.ssm_dt.bias"), &dt_bias);
                add_f32_vec(&mut wr, &format!("{p}.ssm_norm.weight"), &ssm_norm);
            }
            1 => {
                let in_b = make_fitq_mat(3 * hs, hs, "fq2p5", 64, 32, &mut rng);
                let out_b = make_fitq_mat(hs, hs, "fq3", 64, 1, &mut rng);
                wr.add_tensor(&format!("{p}.shortconv.in_proj.weight"), DType::Fitq, &[(3 * hs) as u64, hs as u64], &in_b).unwrap();
                wr.add_tensor(&format!("{p}.shortconv.out_proj.weight"), DType::Fitq, &[hs as u64, hs as u64], &out_b).unwrap();
                let cw: Vec<f32> = (0..hs * conv_kernel).map(|_| rng.f32(0.3)).collect();
                add_f32_2d(&mut wr, &format!("{p}.shortconv.conv.weight"), hs, conv_kernel, &cw);
            }
            _ => {
                let q_b = make_fitq_mat(2 * q_dim, hs, "fq2", 64, 1, &mut rng);
                let k_b = make_fitq_mat(kv_dim, hs, "fq2p5", 64, 32, &mut rng);
                let v_b = make_fitq_mat(kv_dim, hs, "plain8", 64, 32, &mut rng);
                let o_b = make_fitq_mat(hs, q_dim, "fq3", 32, 64, &mut rng);
                wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Fitq, &[(2 * q_dim) as u64, hs as u64], &q_b).unwrap();
                wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Fitq, &[kv_dim as u64, hs as u64], &k_b).unwrap();
                wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Fitq, &[kv_dim as u64, hs as u64], &v_b).unwrap();
                wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Fitq, &[hs as u64, q_dim as u64], &o_b).unwrap();
                let q_norm: Vec<f32> = (0..head_dim).map(|_| 0.9 + rng.f32(0.1)).collect();
                let k_norm: Vec<f32> = (0..head_dim).map(|_| 0.9 + rng.f32(0.1)).collect();
                add_f32_vec(&mut wr, &format!("{p}.attn_q_norm.weight"), &q_norm);
                add_f32_vec(&mut wr, &format!("{p}.attn_k_norm.weight"), &k_norm);
            }
        }

        let g_b = make_fitq_mat(inter, hs, "fq2", 64, 1, &mut rng);
        let u_b = make_fitq_mat(inter, hs, "fq2p5", 64, 32, &mut rng);
        let d_b = make_fitq_mat(hs, inter, "plain8", 64, 32, &mut rng);
        wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::Fitq, &[inter as u64, hs as u64], &g_b).unwrap();
        wr.add_tensor(&format!("{p}.ffn_up.weight"), DType::Fitq, &[inter as u64, hs as u64], &u_b).unwrap();
        wr.add_tensor(&format!("{p}.ffn_down.weight"), DType::Fitq, &[hs as u64, inter as u64], &d_b).unwrap();
    }
    wr.finish().unwrap();

    let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&path).unwrap()).unwrap());
    let vk_model = Arc::new(Qwen35VulkanModel::load(WeightSource::open(&path).unwrap(), max_ctx).unwrap());
    let mut cpu_sess = Qwen35CpuSession::new(cpu_model, max_ctx, 2);
    let mut vk_sess = Qwen35VulkanSession::new(vk_model, max_ctx).unwrap();

    for (step, &tid) in [1u32, 7, 13, 29].iter().enumerate() {
        cpu_sess.forward_token(tid, true).unwrap();
        vk_sess.forward_token(tid, true).unwrap();
        let h_diff = max_abs_diff(vk_sess.verify_hidden(0), cpu_sess.last_hidden());
        let h_cos = cosine_sim(vk_sess.verify_hidden(0), cpu_sess.last_hidden());
        let l_diff = max_abs_diff(&vk_sess.logits, &cpu_sess.logits);
        let l_cos = cosine_sim(&vk_sess.logits, &cpu_sess.logits);
        assert!(
            h_cos > 0.9999 && h_diff <= 1e-2,
            "hybrid_fitq decode step={step} hidden h_cos={h_cos:.7} h_max={h_diff:.3e}"
        );
        assert!(
            l_cos > 0.9999 && l_diff <= 2.5e-2,
            "hybrid_fitq decode step={step} logits l_cos={l_cos:.7} l_max={l_diff:.3e}"
        );
    }

    let prompt: Vec<u32> = (0..32u32).map(|i| (i * 5 + 3) % vocab_size as u32).collect();
    cpu_sess.reset();
    vk_sess.reset();
    cpu_sess.prefill_tokens(&prompt).unwrap();
    vk_sess.prefill_tokens(&prompt).unwrap();
    let pf_diff = max_abs_diff(&vk_sess.logits, &cpu_sess.logits);
    let pf_cos = cosine_sim(&vk_sess.logits, &cpu_sess.logits);
    assert!(
        pf_cos > 0.9999 && pf_diff <= 2.5e-2,
        "hybrid_fitq prefill B=32 l_cos={pf_cos:.7} l_max={pf_diff:.3e}"
    );
    assert_eq!(
        argmax(&vk_sess.logits),
        argmax(&cpu_sess.logits),
        "hybrid_fitq prefill B=32 argmax mismatch"
    );

    let _ = fs::remove_file(&path);
}
