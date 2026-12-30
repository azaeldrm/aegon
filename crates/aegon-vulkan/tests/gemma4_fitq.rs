use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::fitq::{
    FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record,
};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::quant::{
    q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_vulkan::gemma4_vk::{Gemma4VulkanModel, Gemma4VulkanSession};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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
        assert!(x.is_finite() && y.is_finite(), "non-finite logit {x} vs {y}");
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
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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

fn f32_slice_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn make_sign_words(n: usize, rng: &mut Rng) -> Vec<u32> {
    (0..n.div_ceil(32)).map(|_| rng.next_u64() as u32).collect()
}

fn make_fitq_record(
    rows: usize,
    cols: usize,
    code_name: &str,
    rot_in: usize,
    rot_out: usize,
    rng: &mut Rng,
) -> Vec<u8> {
    let s_row: Vec<f32> = if code_name == "plain8" {
        (0..rows)
            .map(|r| 0.00025 + 0.000003 * (r as f32))
            .collect()
    } else {
        (0..rows)
            .map(|r| 0.002 + 0.00003 * (r as f32))
            .collect()
    };
    let in_sw = (rot_in > 1).then(|| make_sign_words(cols, rng));
    let out_sw = (rot_out > 1).then(|| make_sign_words(rows, rng));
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
}

fn add_q4_rowpacked(
    wr: &mut AegonWriter,
    name: &str,
    rows: usize,
    cols: usize,
    rng: &mut Rng,
    scale: f32,
) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(scale)).collect();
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

fn add_q4_soa(
    wr: &mut AegonWriter,
    name: &str,
    rows: usize,
    cols: usize,
    rng: &mut Rng,
    scale: f32,
) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(scale)).collect();
    let bytes = quantize_matrix_q4_g32(&data, rows, cols);
    wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
        .unwrap();
}

fn add_norm(wr: &mut AegonWriter, name: &str, len: usize, rng: &mut Rng) {
    let v: Vec<f32> = (0..len).map(|_| 0.9 + rng.f32(0.15)).collect();
    wr.add_tensor(name, DType::F32, &[len as u64], &f32_slice_bytes(&v))
        .unwrap();
}

struct TempPack {
    path: PathBuf,
}

impl Drop for TempPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct Gemma4FitqSpec {
    label: &'static str,
    seed: u64,
    ple_dim: usize,
    use_double_wide_mlp: bool,
    num_kv_shared_layers: usize,
    mixed_q4_overlay: bool,
    all_q4: bool,
    final_logit_softcapping: f32,
}

fn build_synth_gemma4(spec: &Gemma4FitqSpec) -> TempPack {
    let hs = 128usize;
    let inter = 256usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd_s = 64usize;
    let hd_f = 128usize;
    let vocab = 128usize;
    let layer_types = vec![
        LayerType::Sliding,
        LayerType::Full,
        LayerType::Sliding,
        LayerType::Full,
    ];
    let n_layers = layer_types.len();
    let cfg = Gemma4Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        use_double_wide_mlp: spec.use_double_wide_mlp,
        num_hidden_layers: n_layers,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd_s,
        global_head_dim: hd_f,
        sliding_window: 128,
        num_kv_shared_layers: spec.num_kv_shared_layers,
        hidden_size_per_layer_input: spec.ple_dim,
        vocab_size_per_layer_input: if spec.ple_dim > 0 { vocab } else { 0 },
        rms_norm_eps: 1e-5,
        final_logit_softcapping: spec.final_logit_softcapping,
        rope_theta_sliding: 10_000.0,
        rope_theta_full: 1_000_000.0,
        partial_rotary_factor_full: 0.5,
        tie_word_embeddings: true,
        bos_token_id: 1,
        eos_token_ids: vec![2],
        layer_types,
    };

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_vk_gemma4_fitq_{}_{}_{seq}.aegon",
        spec.label,
        std::process::id()
    ));
    let tok_bytes = make_minimal_tokenizer(vocab);
    let mut wr = AegonWriter::create(&path, ArchId::Gemma4Text, &cfg.to_json_bytes(), &tok_bytes)
        .unwrap();
    let mut rng = Rng::new(spec.seed);

    add_q4_rowpacked(&mut wr, "embed", vocab, hs, &mut rng, 0.25);
    add_norm(&mut wr, "final_norm", hs, &mut rng);

    if spec.ple_dim > 0 {
        add_q4_rowpacked(&mut wr, "ple", vocab, n_layers * spec.ple_dim, &mut rng, 0.2);
        add_norm(&mut wr, "ple_proj_norm", spec.ple_dim, &mut rng);
        add_q4_soa(
            &mut wr,
            "ple_model_proj",
            n_layers * spec.ple_dim,
            hs,
            &mut rng,
            0.2 / (hs as f32).sqrt(),
        );
    }

    let add_proj = |wr: &mut AegonWriter,
                    name: &str,
                    rows: usize,
                    cols: usize,
                    use_q4: bool,
                    code: &str,
                    rot_in: usize,
                    rot_out: usize,
                    rng: &mut Rng| {
        if use_q4 {
            add_q4_soa(wr, name, rows, cols, rng, 0.2 / (cols as f32).sqrt());
        } else {
            let rec = make_fitq_record(rows, cols, code, rot_in, rot_out, rng);
            wr.add_tensor(name, DType::Fitq, &[rows as u64, cols as u64], &rec)
                .unwrap();
        }
    };

    for l in 0..n_layers {
        let p = format!("l{l}");
        let shared = cfg.is_kv_shared(l);
        let hd = cfg.layer_head_dim(l);
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let l_inter = cfg.layer_intermediate_size(l);

        let scalar = 0.85 + 0.05 * (l as f32);
        wr.add_tensor(
            &format!("{p}.scalar"),
            DType::F32,
            &[1],
            &f32_slice_bytes(&[scalar]),
        )
        .unwrap();
        add_norm(&mut wr, &format!("{p}.in_norm"), hs, &mut rng);
        add_norm(&mut wr, &format!("{p}.post_attn_norm"), hs, &mut rng);
        add_norm(&mut wr, &format!("{p}.pre_ffn_norm"), hs, &mut rng);
        add_norm(&mut wr, &format!("{p}.post_ffn_norm"), hs, &mut rng);
        add_norm(&mut wr, &format!("{p}.q_norm"), hd, &mut rng);
        if !shared {
            add_norm(&mut wr, &format!("{p}.k_norm"), hd, &mut rng);
        }
        if spec.ple_dim > 0 {
            add_norm(&mut wr, &format!("{p}.post_ple_norm"), hs, &mut rng);
            add_q4_soa(
                &mut wr,
                &format!("{p}.ple_gate"),
                spec.ple_dim,
                hs,
                &mut rng,
                0.2 / (hs as f32).sqrt(),
            );
            add_q4_soa(
                &mut wr,
                &format!("{p}.ple_proj"),
                hs,
                spec.ple_dim,
                &mut rng,
                0.2 / (spec.ple_dim as f32).sqrt(),
            );
        }

        let (q_code, k_code, v_code, o_code, g_code, u_code, d_code) = match l {
            0 => ("fq2p5", "fq4", "fq1p5", "plain8", "fq2p5", "fq4", "fq1p5"),
            1 => ("fq4", "plain8", "fq2p5", "fq1p5", "plain8", "fq2p5", "fq4"),
            2 => ("fq1p5", "fq2p5", "fq4", "fq2p5", "fq4", "plain8", "fq2p5"),
            _ => ("plain8", "fq1p5", "fq2p5", "fq4", "fq1p5", "fq4", "plain8"),
        };
        let q4_q = spec.all_q4;
        let q4_k = spec.all_q4 || (spec.mixed_q4_overlay && l == 0);
        let q4_v = spec.all_q4;
        let q4_o = spec.all_q4 || (spec.mixed_q4_overlay && l == 1);
        let q4_g = spec.all_q4;
        let q4_up = spec.all_q4 || (spec.mixed_q4_overlay && l == 0);
        let q4_down = spec.all_q4 || (spec.mixed_q4_overlay && l == 2);

        add_proj(&mut wr, &format!("{p}.q"), q_dim, hs, q4_q, q_code, 64, 64, &mut rng);
        if !shared {
            add_proj(&mut wr, &format!("{p}.k"), kv_dim, hs, q4_k, k_code, 1, 64, &mut rng);
            add_proj(&mut wr, &format!("{p}.v"), kv_dim, hs, q4_v, v_code, 64, 1, &mut rng);
        }
        add_proj(&mut wr, &format!("{p}.o"), hs, q_dim, q4_o, o_code, 64, 64, &mut rng);
        add_proj(&mut wr, &format!("{p}.gate"), l_inter, hs, q4_g, g_code, 64, 1, &mut rng);
        add_proj(&mut wr, &format!("{p}.up"), l_inter, hs, q4_up, u_code, 1, 64, &mut rng);
        add_proj(&mut wr, &format!("{p}.down"), hs, l_inter, q4_down, d_code, 64, 64, &mut rng);
    }

    wr.finish().unwrap();
    TempPack { path }
}

fn verify_gemma4_fitq_parity(spec: &Gemma4FitqSpec) {
    let pack = build_synth_gemma4(spec);
    let max_ctx = 64usize;
    let vk_model = Arc::new(
        Gemma4VulkanModel::load(WeightSource::open(&pack.path).unwrap(), max_ctx).unwrap(),
    );
    let cpu_model = Arc::new(Gemma4CpuModel::load(WeightSource::open(&pack.path).unwrap()).unwrap());

    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 9 + 5) % 128).collect();
    let decode_toks: [u32; 4] = [17, 42, 83, 111];
    let verify_toks: [u32; 4] = [23, 55, 79, 102];

    let mut vk_t1 = Gemma4VulkanSession::new(Arc::clone(&vk_model), max_ctx, 2).unwrap();
    let mut cpu_t1 = Gemma4CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
    vk_t1.forward_token(prompt[0], true).unwrap();
    cpu_t1.forward_token(prompt[0], true).unwrap();
    let tok0_cos = cosine_sim(&vk_t1.logits, &cpu_t1.logits);
    let tok0_diff = max_abs_diff(&vk_t1.logits, &cpu_t1.logits);
    eprintln!(
        "[{}] tok0: cos={tok0_cos:.8} diff={tok0_diff:.3e} am vk={} cpu={}",
        spec.label,
        argmax(&vk_t1.logits),
        argmax(&cpu_t1.logits),
    );
    assert!(
        tok0_cos > 0.9999,
        "{} tok0 cosine {tok0_cos:.8} <= 0.9999 (diff={tok0_diff:.3e})",
        spec.label
    );
    assert_eq!(argmax(&vk_t1.logits), argmax(&cpu_t1.logits), "{} tok0 argmax mismatch", spec.label);
    let mut vk_pf = Gemma4VulkanSession::new(Arc::clone(&vk_model), max_ctx, 2).unwrap();
    let mut vk_seq = Gemma4VulkanSession::new(Arc::clone(&vk_model), max_ctx, 2).unwrap();
    let mut cpu_seq = Gemma4CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
    vk_pf.prefill_tokens(&prompt).unwrap();
    for (i, &t) in prompt.iter().enumerate() {
        let want = i + 1 == prompt.len();
        vk_seq.forward_token(t, want).unwrap();
        cpu_seq.forward_token(t, want).unwrap();
    }
    let lmax = cpu_seq.logits.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let seq_cos = cosine_sim(&vk_seq.logits, &cpu_seq.logits);
    let seq_diff = max_abs_diff(&vk_seq.logits, &cpu_seq.logits);
    let pf_vs_seq = cosine_sim(&vk_pf.logits, &vk_seq.logits);
    let pf_vs_seq_diff = max_abs_diff(&vk_pf.logits, &vk_seq.logits);
    let pf_cos = cosine_sim(&vk_pf.logits, &cpu_seq.logits);
    let pf_diff = max_abs_diff(&vk_pf.logits, &cpu_seq.logits);
    let pf_am_vk = argmax(&vk_pf.logits);
    let pf_am_cpu = argmax(&cpu_seq.logits);
    eprintln!(
        "[{}] lmax={lmax:.3} pf_vs_cpu cos={pf_cos:.8} diff={pf_diff:.3e} | seq_vs_cpu cos={seq_cos:.8} diff={seq_diff:.3e} | pf_vs_seq cos={pf_vs_seq:.8} diff={pf_vs_seq_diff:.3e} | argmax pf={pf_am_vk} seq={} cpu={pf_am_cpu}",
        spec.label,
        argmax(&vk_seq.logits)
    );
    if !spec.all_q4 && !spec.mixed_q4_overlay {
        assert!(
            pf_vs_seq > 0.99999,
            "{} prefill vs sequential GPU cosine {pf_vs_seq:.8} <= 0.99999 (diff={pf_vs_seq_diff:.3e})",
            spec.label
        );
    }
    let min_cos = 0.997;
    assert!(
        pf_cos > min_cos,
        "{} prefill cosine {pf_cos:.8} <= {min_cos} (max_diff={pf_diff:.3e})",
        spec.label
    );
    assert_eq!(pf_am_vk, pf_am_cpu, "{} prefill argmax mismatch", spec.label);

    for (step, &t) in decode_toks.iter().enumerate() {
        vk_pf.forward_token(t, true).unwrap();
        cpu_seq.forward_token(t, true).unwrap();
        let d_cos = cosine_sim(&vk_pf.logits, &cpu_seq.logits);
        let d_diff = max_abs_diff(&vk_pf.logits, &cpu_seq.logits);
        let d_am_vk = argmax(&vk_pf.logits);
        let d_am_cpu = argmax(&cpu_seq.logits);
        eprintln!(
            "[{}] decode({step}): cos={d_cos:.8} max_diff={d_diff:.3e} argmax vk={d_am_vk} cpu={d_am_cpu}",
            spec.label
        );
        assert!(
            d_cos > min_cos,
            "{} decode step {step} cosine {d_cos:.8} <= {min_cos} (max_diff={d_diff:.3e})",
            spec.label
        );
        assert_eq!(d_am_vk, d_am_cpu, "{} decode step {step} argmax mismatch", spec.label);
    }

    let mut vk_ver = Gemma4VulkanSession::new(Arc::clone(&vk_model), max_ctx, 2).unwrap();
    let mut cpu_ver = Gemma4CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
    vk_ver.prefill_tokens(&prompt).unwrap();
    for &t in &prompt {
        cpu_ver.forward_token(t, false).unwrap();
    }
    let mut vk_out = Vec::new();
    vk_ver.forward_verify_batch(&verify_toks, &mut vk_out).unwrap();
    assert_eq!(vk_out.len(), verify_toks.len());
    for (row, &t) in verify_toks.iter().enumerate() {
        cpu_ver.forward_token(t, true).unwrap();
        let v_cos = cosine_sim(&vk_out[row], &cpu_ver.logits);
        let v_diff = max_abs_diff(&vk_out[row], &cpu_ver.logits);
        let v_am_vk = argmax(&vk_out[row]);
        let v_am_cpu = argmax(&cpu_ver.logits);
        eprintln!(
            "[{}] verify(row={row}): cos={v_cos:.8} max_diff={v_diff:.3e} argmax vk={v_am_vk} cpu={v_am_cpu}",
            spec.label
        );
        assert!(
            v_cos > min_cos,
            "{} verify row {row} cosine {v_cos:.8} <= {min_cos} (max_diff={v_diff:.3e})",
            spec.label
        );
        assert_eq!(v_am_vk, v_am_cpu, "{} verify row {row} argmax mismatch", spec.label);
    }
}

#[test]
fn gemma4_fitq_e2b_vk_parity() {
    verify_gemma4_fitq_parity(&Gemma4FitqSpec {
        label: "e2b_ple_kvshare_doublewide",
        seed: 0x6E44_A400_E2B0_0001,
        ple_dim: 64,
        use_double_wide_mlp: true,
        num_kv_shared_layers: 2,
        mixed_q4_overlay: false,
        all_q4: false,
        final_logit_softcapping: 30.0,
    });
}

#[test]
fn gemma4_fitq_e4b_nople_and_mixed_vk_parity() {
    verify_gemma4_fitq_parity(&Gemma4FitqSpec {
        label: "e4b_nople_all_q4_baseline",
        seed: 0x6E44_A400_E4B0_0002,
        ple_dim: 0,
        use_double_wide_mlp: false,
        num_kv_shared_layers: 0,
        mixed_q4_overlay: false,
        all_q4: true,
        final_logit_softcapping: 30.0,
    });
    verify_gemma4_fitq_parity(&Gemma4FitqSpec {
        label: "e4b_nople_all_fitq",
        seed: 0x6E44_A400_E4B0_0002,
        ple_dim: 0,
        use_double_wide_mlp: false,
        num_kv_shared_layers: 0,
        mixed_q4_overlay: false,
        all_q4: false,
        final_logit_softcapping: 30.0,
    });
    verify_gemma4_fitq_parity(&Gemma4FitqSpec {
        label: "mixed_fitq_q4_overlay",
        seed: 0x6E44_A400_0F1A_0003,
        ple_dim: 64,
        use_double_wide_mlp: true,
        num_kv_shared_layers: 2,
        mixed_q4_overlay: true,
        all_q4: false,
        final_logit_softcapping: 0.0,
    });
}
