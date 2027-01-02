use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use aegon_core::config::{MoeFfnConfig, Qwen35Config};
use aegon_core::fitq::{
    FITQ_PLAIN8_CODE_ID, FitqExpertHeader, FitqMatrixPackInput, decode_packed_rotated_f32,
    decode_plain8_rotated_f32, decode_signs, fitq_code_by_name, fitq_matrix_payload_words,
    pack_fitq_expert_record_from_parts, run_fitq_expert_record_a8, unrotate_weight_f64_to_f32,
};
use aegon_core::format::{
    AegonWriter, ArchId, DType, EXPERT_ALIGN, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up,
    encode_fitq_layer_dir,
};
use aegon_core::mem_guard::{ScopedMemAvailableOverride, ScopedVkUmaOverride};
use aegon_core::quant::{q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32};
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_vulkan::ops::ActMulPush;
use aegon_vulkan::vk::{FitqFwhtPush, FitqGemmPush, VkContext};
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

fn gen_u32(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 32) as u32
        })
        .collect()
}

fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = 2.0 * (((s >> 33) as f32) / ((1u64 << 31) as f32)) - 1.0;
            u * scale
        })
        .collect()
}

fn gen_signs_words(n: usize, seed: u64) -> Vec<u32> {
    let mut w = gen_u32(n.div_ceil(32), seed);
    let rem = n & 31;
    if rem != 0 {
        let last = w.len() - 1;
        w[last] &= (1u32 << rem) - 1;
    }
    w
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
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

#[allow(clippy::too_many_arguments)]
fn make_fitq_expert_record(
    hs: usize,
    inter: usize,
    gu_code_name: &str,
    dn_code_name: &str,
    gu_ri: usize,
    gu_ro: usize,
    dn_ri: usize,
    dn_ro: usize,
    shared_gu_in_signs: Option<&[u32]>,
    seed: u64,
) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let make_mat = |n: usize,
                    k: usize,
                    cname: &str,
                    ri: usize,
                    ro: usize,
                    override_in_signs: Option<&[u32]>,
                    s0: u64| {
        let s_row = gen_f32(n, s0 + 1, 0.04)
            .into_iter()
            .map(|v| v.abs() + 0.01)
            .collect::<Vec<f32>>();
        let in_sw = if ri > 1 {
            match override_in_signs {
                Some(sw) => sw.to_vec(),
                None => gen_signs_words(k, s0 + 2),
            }
        } else {
            Vec::new()
        };
        let out_sw = if ro > 1 {
            gen_signs_words(n, s0 + 3)
        } else {
            Vec::new()
        };
        let in_neg = if ri > 1 {
            Some(decode_signs(&in_sw, k, ri).unwrap())
        } else {
            None
        };
        let out_neg = if ro > 1 {
            Some(decode_signs(&out_sw, n, ro).unwrap())
        } else {
            None
        };
        let (cid, unit, payload_bytes, w_tilde) = if cname == "plain8" {
            let u32_d = gen_u32((n * k) / 4, s0 + 4);
            let u8_d = words_to_le_bytes(&u32_d);
            let wt = decode_plain8_rotated_f32(n, k, &u8_d, &s_row).unwrap();
            (FITQ_PLAIN8_CODE_ID, 1.0f32, u8_d, wt)
        } else {
            let spec = fitq_code_by_name(cname).unwrap();
            let nw = fitq_matrix_payload_words(spec.id, n, k).unwrap();
            let st_w = gen_u32(nw, s0 + 4);
            let wt = decode_packed_rotated_f32(spec, n, k, &st_w, spec.default_unit, &s_row).unwrap();
            (spec.id, spec.default_unit, words_to_le_bytes(&st_w), wt)
        };
        let w_orig = unrotate_weight_f64_to_f32(
            &w_tilde,
            n,
            k,
            ri,
            in_neg.as_deref(),
            ro,
            out_neg.as_deref(),
        )
        .unwrap();
        (cid, unit, payload_bytes, s_row, out_sw, in_sw, w_orig)
    };

    let gu = make_mat(2 * inter, hs, gu_code_name, gu_ri, gu_ro, shared_gu_in_signs, seed);
    let dn = make_mat(hs, inter, dn_code_name, dn_ri, dn_ro, None, seed + 50);
    let gu_in = FitqMatrixPackInput {
        code_id: gu.0,
        rot_in: gu_ri,
        rot_out: gu_ro,
        unit: gu.1,
        streams_or_u8: &gu.2,
        s_row: &gu.3,
        out_signs_words: (gu_ro > 1).then_some(gu.4.as_slice()),
        in_signs_words: (gu_ri > 1).then_some(gu.5.as_slice()),
    };
    let dn_in = FitqMatrixPackInput {
        code_id: dn.0,
        rot_in: dn_ri,
        rot_out: dn_ro,
        unit: dn.1,
        streams_or_u8: &dn.2,
        s_row: &dn.3,
        out_signs_words: (dn_ro > 1).then_some(dn.4.as_slice()),
        in_signs_words: (dn_ri > 1).then_some(dn.5.as_slice()),
    };
    let (bytes, _) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();
    (bytes, gu.6, dn.6)
}

fn encode_fitq_layer_1d(blobs: &[Vec<u8>]) -> Vec<u8> {
    let dir_bytes = align_up(
        (aegon_core::format::FITQ_LAYER_DIR_HEADER_BYTES
            + blobs.len() * aegon_core::format::FITQ_LAYER_DIR_ENTRY_BYTES) as u64,
        EXPERT_ALIGN,
    );
    let mut entries = Vec::with_capacity(blobs.len());
    let mut cur = dir_bytes;
    for b in blobs {
        let payload_len = b.len() as u32;
        let padded_len = align_up(b.len() as u64, EXPERT_ALIGN) as u32;
        entries.push((cur, payload_len, padded_len));
        cur += padded_len as u64;
    }
    let mut out = vec![0u8; cur as usize];
    let dir = encode_fitq_layer_dir(&entries);
    out[..dir.len()].copy_from_slice(&dir);
    for (b, &(rel_off, payload_len, _)) in blobs.iter().zip(entries.iter()) {
        let s = rel_off as usize;
        out[s..s + payload_len as usize].copy_from_slice(b);
    }
    out
}

#[derive(Clone, Copy)]
struct FitqExpSpec<'a> {
    gu_code: &'a str,
    dn_code: &'a str,
    gu_ri: usize,
    gu_ro: usize,
    dn_ri: usize,
    dn_ro: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_fitq_moe_file(
    tag: &str,
    hs: usize,
    exp_inter: usize,
    shared_inter: usize,
    num_experts: usize,
    top_k: usize,
    num_moe_layers: usize,
    qk_norm: bool,
    shared_gu_in: bool,
    specs: &[FitqExpSpec<'_>],
) -> TempModelFile {
    let num_layers = 1 + num_moe_layers;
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
        qk_norm,
        gated_attention: true,
        attention_scale: 1.0 / 64.0f32.sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k,
            expert_intermediate: exp_inter,
            shared_intermediate: shared_inter,
            first_moe_layer: 1,
            routed_scaling: 1.75,
            norm_eps: 1e-20,
        }),
    };
    let mut rng = Rng::new(0xF170_515B_1234 ^ (hs as u64) ^ (top_k as u64));
    let path = std::env::temp_dir().join(format!(
        "aegon_vk_q35_fitq_{tag}_{}.aegon",
        std::process::id()
    ));
    let mut wr = AegonWriter::create(
        &path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &make_minimal_tokenizer(cfg.vocab_size),
    )
    .unwrap();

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
        add_q4_matrix(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, &mut rng);
        if qk_norm {
            add_f32_vec(&mut wr, &format!("{p}.attn_q_norm.weight"), &vec![1.0f32; 64]);
            add_f32_vec(&mut wr, &format!("{p}.attn_k_norm.weight"), &vec![1.0f32; 64]);
        }

        if l == 0 {
            add_q4_matrix(&mut wr, &format!("{p}.ffn_gate.weight"), hs, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_up.weight"), hs, hs, &mut rng);
            add_q4_matrix(&mut wr, &format!("{p}.ffn_down.weight"), hs, hs, &mut rng);
        } else {
            let router: Vec<f32> = (0..num_experts * hs).map(|_| rng.f32(0.15)).collect();
            let bias: Vec<f32> = (0..num_experts)
                .map(|e| ((e % 5) as f32) * 0.2 + rng.f32(0.03))
                .collect();
            add_f32_vec(&mut wr, &format!("{p}.ffn_gate_inp.weight"), &router);
            add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);
            if shared_inter > 0 {
                add_q4_matrix(
                    &mut wr,
                    &format!("{p}.ffn_gate_shexp.weight"),
                    shared_inter,
                    hs,
                    &mut rng,
                );
                add_q4_matrix(
                    &mut wr,
                    &format!("{p}.ffn_up_shexp.weight"),
                    shared_inter,
                    hs,
                    &mut rng,
                );
                add_q4_matrix(
                    &mut wr,
                    &format!("{p}.ffn_down_shexp.weight"),
                    hs,
                    shared_inter,
                    &mut rng,
                );
            }
            let shared_signs = shared_gu_in.then(|| gen_signs_words(hs, 700 + (l as u64) * 19));
            let mut blobs = Vec::with_capacity(num_experts);
            for eid in 0..num_experts {
                let sp = specs[(l * 7 + eid) % specs.len()];
                let (blob, _, _) = make_fitq_expert_record(
                    hs,
                    exp_inter,
                    sp.gu_code,
                    sp.dn_code,
                    sp.gu_ri,
                    sp.gu_ro,
                    sp.dn_ri,
                    sp.dn_ro,
                    shared_signs.as_deref(),
                    10_000 + (l as u64) * 1000 + (eid as u64) * 17,
                );
                blobs.push(blob);
            }
            let packed = encode_fitq_layer_1d(&blobs);
            wr.add_tensor_with_flags(
                &format!("{p}.exps_fitq"),
                DType::Fitq,
                &[packed.len() as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &packed,
            )
            .unwrap();
        }
    }
    wr.finish().unwrap();
    TempModelFile(path)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite logit: {x} vs {y}");
        m = m.max((x - y).abs());
    }
    m
}

fn rel_l2_err(got: &[f32], exp: &[f32]) -> f32 {
    assert_eq!(got.len(), exp.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in got.iter().zip(exp.iter()) {
        let d = (a as f64) - (b as f64);
        num += d * d;
        den += (b as f64) * (b as f64);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn silu_f32(x: f32) -> f32 {
    let clamped = x.clamp(-20.0, 20.0);
    x / (1.0 + (-clamped).exp())
}

fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (w[r * cols + c] as f64) * (x[c] as f64);
        }
        y[r] = acc as f32;
    }
    y
}

#[test]
fn qwen35_fitq_mixed_codes_resident_vs_bounded_decode_prefill_verify() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let specs = [
        FitqExpSpec { gu_code: "fq1p5", dn_code: "fq2", gu_ri: 64, gu_ro: 64, dn_ri: 64, dn_ro: 64 },
        FitqExpSpec { gu_code: "fq2p5", dn_code: "fq3", gu_ri: 256, gu_ro: 128, dn_ri: 1, dn_ro: 256 },
        FitqExpSpec { gu_code: "fq3p5", dn_code: "fq4", gu_ri: 1, gu_ro: 1, dn_ri: 64, dn_ro: 1 },
        FitqExpSpec { gu_code: "plain8", dn_code: "fq2", gu_ri: 128, gu_ro: 64, dn_ri: 128, dn_ro: 128 },
        FitqExpSpec { gu_code: "fq4", dn_code: "plain8", gu_ri: 256, gu_ro: 128, dn_ri: 64, dn_ro: 256 },
    ];
    let file = build_synthetic_fitq_moe_file(
        "mixed_tk12",
        256,
        128,
        64,
        24,
        12,
        2,
        true,
        false,
        &specs,
    );

    let ws_plan = WeightSource::open(&file.0).unwrap();
    let plan = plan_qwen35_vulkan_budget(&ws_plan, 128).unwrap();
    assert_eq!(plan.mode, Qwen35MoeMode::AegonResident);
    assert!(plan.planned_expert_bytes > 0);
    assert!(plan.refusal.is_none());

    let res_model = {
        let _e = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", None),
            ("AEGON_MOE_RAM_TIER_MB", None),
            ("AEGON_VK_MOE_OVERLAP", None),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&file.0).unwrap(), 128).unwrap())
    };
    assert_eq!(res_model.moe_mode(), Qwen35MoeMode::AegonResident);

    let bnd_model = {
        let _e = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", Some("1")),
            ("AEGON_MOE_RAM_TIER_MB", Some("1")),
            ("AEGON_VK_MOE_OVERLAP", Some("0")),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&file.0).unwrap(), 128).unwrap())
    };
    assert_eq!(bnd_model.moe_mode(), Qwen35MoeMode::AegonBounded);

    let bnd_ov_model = {
        let _e = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", Some("1")),
            ("AEGON_MOE_RAM_TIER_MB", Some("1")),
            ("AEGON_VK_MOE_OVERLAP", Some("1")),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&file.0).unwrap(), 128).unwrap())
    };
    assert_eq!(bnd_ov_model.moe_mode(), Qwen35MoeMode::AegonBounded);

    let mut res_s = Qwen35VulkanSession::new(Arc::clone(&res_model), 128).unwrap();
    let mut bnd_s = Qwen35VulkanSession::new(Arc::clone(&bnd_model), 128).unwrap();
    let mut ov_s = {
        let _e = EnvGuard::set(&[("AEGON_VK_MOE_OVERLAP", Some("1"))]);
        Qwen35VulkanSession::new(Arc::clone(&bnd_ov_model), 128).unwrap()
    };

    for &tok in &[1u32, 5, 11, 23, 31] {
        res_s.forward_token(tok, true).unwrap();
        bnd_s.forward_token(tok, true).unwrap();
        ov_s.forward_token(tok, true).unwrap();
        assert!(
            max_abs_diff(&res_s.logits, &bnd_s.logits) < 1e-4,
            "decode tok={tok} bounded mismatch: {}",
            max_abs_diff(&res_s.logits, &bnd_s.logits)
        );
        assert!(
            max_abs_diff(&res_s.logits, &ov_s.logits) < 1e-4,
            "decode tok={tok} overlap mismatch: {}",
            max_abs_diff(&res_s.logits, &ov_s.logits)
        );
    }

    res_s.reset();
    bnd_s.reset();
    let prompt = [2u32, 7, 13, 19, 29, 37];
    res_s.prefill_tokens(&prompt).unwrap();
    bnd_s.prefill_tokens(&prompt).unwrap();
    let pre_diff = max_abs_diff(&res_s.logits, &bnd_s.logits);
    assert!(pre_diff < 1e-4, "prefill resident vs bounded mismatch: {pre_diff}");

    let draft = [41u32, 43, 47, 53];
    let mut res_v = Vec::new();
    let mut bnd_v = Vec::new();
    res_s.forward_verify_batch(&draft, &mut res_v).unwrap();
    bnd_s.forward_verify_batch(&draft, &mut bnd_v).unwrap();
    assert_eq!(res_v.len(), draft.len());
    for i in 0..draft.len() {
        let vd = max_abs_diff(&res_v[i], &bnd_v[i]);
        assert!(vd < 1e-4, "verify row {i} mismatch: {vd}");
    }
    res_s.commit_verify(draft.len(), 2).unwrap();
    bnd_s.commit_verify(draft.len(), 2).unwrap();
    res_s.forward_token(59, true).unwrap();
    bnd_s.forward_token(59, true).unwrap();
    let post_diff = max_abs_diff(&res_s.logits, &bnd_s.logits);
    assert!(post_diff < 1e-4, "post-commit decode mismatch: {post_diff}");

    drop(ov_s);
    drop(bnd_s);
    drop(res_s);
    drop(bnd_ov_model);
    drop(bnd_model);
    drop(res_model);
}

#[test]
fn qwen35_fitq_topk16_shared_gu_in_no_shared_expert() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let specs = [
        FitqExpSpec { gu_code: "fq0p75", dn_code: "fq1p5", gu_ri: 64, gu_ro: 64, dn_ri: 64, dn_ro: 64 },
        FitqExpSpec { gu_code: "fq2", dn_code: "fq2p5", gu_ri: 64, gu_ro: 64, dn_ri: 64, dn_ro: 64 },
        FitqExpSpec { gu_code: "fq3", dn_code: "fq3p5", gu_ri: 64, gu_ro: 64, dn_ri: 64, dn_ro: 128 },
        FitqExpSpec { gu_code: "fq4", dn_code: "plain8", gu_ri: 64, gu_ro: 64, dn_ri: 64, dn_ro: 64 },
    ];
    let file = build_synthetic_fitq_moe_file(
        "shared_tk16",
        128,
        64,
        0,
        18,
        16,
        2,
        false,
        true,
        &specs,
    );

    let res_model = {
        let _e = EnvGuard::set(&[("AEGON_MOE_CACHE_MB", None), ("AEGON_MOE_RAM_TIER_MB", None)]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&file.0).unwrap(), 128).unwrap())
    };
    let bnd_model = {
        let _e = EnvGuard::set(&[("AEGON_MOE_CACHE_MB", Some("1")), ("AEGON_MOE_RAM_TIER_MB", Some("1"))]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&file.0).unwrap(), 128).unwrap())
    };
    assert_eq!(res_model.moe_mode(), Qwen35MoeMode::AegonResident);
    assert_eq!(bnd_model.moe_mode(), Qwen35MoeMode::AegonBounded);

    let mut res_s = Qwen35VulkanSession::new(Arc::clone(&res_model), 128).unwrap();
    let mut bnd_s = Qwen35VulkanSession::new(Arc::clone(&bnd_model), 128).unwrap();

    for &tok in &[3u32, 9, 17] {
        res_s.forward_token(tok, true).unwrap();
        bnd_s.forward_token(tok, true).unwrap();
        let d = max_abs_diff(&res_s.logits, &bnd_s.logits);
        assert!(d < 1e-4, "top_k=16 decode tok={tok} mismatch: {d}");
    }

    res_s.reset();
    bnd_s.reset();
    let prompt = [4u32, 8, 12, 16, 20];
    res_s.prefill_tokens(&prompt).unwrap();
    bnd_s.prefill_tokens(&prompt).unwrap();
    let pd = max_abs_diff(&res_s.logits, &bnd_s.logits);
    assert!(pd < 1e-4, "top_k=16 prefill mismatch: {pd}");

    let draft = [24u32, 28, 32];
    let mut rv = Vec::new();
    let mut bv = Vec::new();
    res_s.forward_verify_batch(&draft, &mut rv).unwrap();
    bnd_s.forward_verify_batch(&draft, &mut bv).unwrap();
    for i in 0..draft.len() {
        let vd = max_abs_diff(&rv[i], &bv[i]);
        assert!(vd < 1e-4, "top_k=16 verify row {i} mismatch: {vd}");
    }

    drop(bnd_s);
    drop(res_s);
    drop(bnd_model);
    drop(res_model);
}

fn run_vk_fitq_expert(
    vk: &VkContext,
    blob: &[u8],
    x: &[f32],
) -> Vec<f32> {
    let hdr = FitqExpertHeader::from_bytes(blob).unwrap();
    let hs = hdr.hs as usize;
    let inter = hdr.inter as usize;
    let gu_rows = 2 * inter;
    let eslab = vk.alloc_buffer(blob.len().max(256), true).unwrap();
    let act = vk.alloc_buffer((hs + hs + gu_rows + inter + hs).max(256) * 4, true).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(blob.as_ptr(), eslab.mapped, blob.len());
        std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, act.mapped, hs * 4);
    }
    let off_x = 0u32;
    let off_x_rot = hs as u32;
    let off_gu = off_x_rot + hs as u32;
    let off_mid = off_gu + gu_rows as u32;
    let off_out = off_mid + inter as u32;
    vk.begin_batch().unwrap();
    let x_gu = if hdr.gu_rot_in > 1 {
        let nb = (hs as u32) / hdr.gu_rot_in;
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[&act, &act, &eslab, &act],
            &FitqFwhtPush {
                total_blocks: nb,
                block_size: hdr.gu_rot_in,
                vec_len: hs as u32,
                x_f32_off: off_x,
                y_f32_off: off_x_rot,
                signs_word_off: hdr.gu_in_signs_off_w,
                idx_off: 0xFFFF_FFFF,
                mode: 1,
                batch: 1,
            },
            nb,
            1,
            1,
        )
        .unwrap();
        vk.barrier();
        off_x_rot
    } else {
        off_x
    };
    vk.dispatch(
        &vk.p_fitq_gemm,
        &[&eslab, &act, &act],
        &FitqGemmPush {
            rows: gu_rows as u32,
            cols: hs as u32,
            streams_word_off: hdr.gu_streams_off_w,
            srow_word_off: hdr.gu_srow_off_w,
            code_id: hdr.gu_code_id,
            unit_bits: hdr.gu_unit_bits,
            x_f32_off: x_gu,
            y_f32_off: off_gu,
            batch: 1,
            y_row_stride: gu_rows as u32,
            x_row_stride: hs as u32,
        },
        (gu_rows as u32).div_ceil(16),
        1,
        1,
    )
    .unwrap();
    vk.barrier();
    if hdr.gu_rot_out > 1 {
        let nb = (gu_rows as u32) / hdr.gu_rot_out;
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[&act, &act, &eslab, &act],
            &FitqFwhtPush {
                total_blocks: nb,
                block_size: hdr.gu_rot_out,
                vec_len: gu_rows as u32,
                x_f32_off: off_gu,
                y_f32_off: off_gu,
                signs_word_off: hdr.gu_out_signs_off_w,
                idx_off: 0xFFFF_FFFF,
                mode: 2,
                batch: 1,
            },
            nb,
            1,
            1,
        )
        .unwrap();
        vk.barrier();
    }
    vk.dispatch(
        &vk.p_act_mul,
        &[&act, &act, &act],
        &ActMulPush {
            count: inter as u32,
            a_off: off_gu,
            b_off: off_gu + inter as u32,
            d_off: off_mid,
            mode: 0,
            alpha: 1.0,
            b_stride: 0,
        },
        (inter as u32).div_ceil(64),
        1,
        1,
    )
    .unwrap();
    vk.barrier();
    if hdr.dn_rot_in > 1 {
        let nb = (inter as u32) / hdr.dn_rot_in;
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[&act, &act, &eslab, &act],
            &FitqFwhtPush {
                total_blocks: nb,
                block_size: hdr.dn_rot_in,
                vec_len: inter as u32,
                x_f32_off: off_mid,
                y_f32_off: off_mid,
                signs_word_off: hdr.dn_in_signs_off_w,
                idx_off: 0xFFFF_FFFF,
                mode: 1,
                batch: 1,
            },
            nb,
            1,
            1,
        )
        .unwrap();
        vk.barrier();
    }
    vk.dispatch(
        &vk.p_fitq_gemm,
        &[&eslab, &act, &act],
        &FitqGemmPush {
            rows: hs as u32,
            cols: inter as u32,
            streams_word_off: hdr.dn_streams_off_w,
            srow_word_off: hdr.dn_srow_off_w,
            code_id: hdr.dn_code_id,
            unit_bits: hdr.dn_unit_bits,
            x_f32_off: off_mid,
            y_f32_off: off_out,
            batch: 1,
            y_row_stride: hs as u32,
            x_row_stride: inter as u32,
        },
        (hs as u32).div_ceil(16),
        1,
        1,
    )
    .unwrap();
    if hdr.dn_rot_out > 1 {
        vk.barrier();
        let nb = (hs as u32) / hdr.dn_rot_out;
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[&act, &act, &eslab, &act],
            &FitqFwhtPush {
                total_blocks: nb,
                block_size: hdr.dn_rot_out,
                vec_len: hs as u32,
                x_f32_off: off_out,
                y_f32_off: off_out,
                signs_word_off: hdr.dn_out_signs_off_w,
                idx_off: 0xFFFF_FFFF,
                mode: 2,
                batch: 1,
            },
            nb,
            1,
            1,
        )
        .unwrap();
    }
    vk.submit_and_wait().unwrap();
    let mut out = vec![0.0f32; hs];
    unsafe {
        std::ptr::copy_nonoverlapping(
            (act.mapped as *const f32).add(off_out as usize),
            out.as_mut_ptr(),
            hs,
        );
    }
    vk.free_buffer(act);
    vk.free_buffer(eslab);
    out
}

#[test]
fn qwen35_fitq_expert_direct_parity_vs_aegon_core_a8() {
    let vk = VkContext::new().unwrap();
    let hs = 128usize;
    let inter = 64usize;
    let cases = [
        ("fq1p5", "fq2", 64, 64, 64, 64),
        ("fq2p5", "fq3", 128, 64, 64, 128),
        ("fq3p5", "fq4", 1, 1, 1, 1),
        ("plain8", "fq2", 64, 64, 64, 64),
    ];
    for (ci, &(gu_c, dn_c, gu_ri, gu_ro, dn_ri, dn_ro)) in cases.iter().enumerate() {
        let (blob, gu_w, dn_w) = make_fitq_expert_record(
            hs,
            inter,
            gu_c,
            dn_c,
            gu_ri,
            gu_ro,
            dn_ri,
            dn_ro,
            None,
            42_000 + ci as u64 * 131,
        );
        let x = gen_f32(hs, 999 + ci as u64, 0.5);
        let vk_out = run_vk_fitq_expert(&vk, &blob, &x);
        let mut a8_out = vec![0.0f32; hs];
        run_fitq_expert_record_a8(&blob, &x, &mut a8_out).unwrap();
        let gu_y = matvec_f32(&gu_w, 2 * inter, hs, &x);
        let mut act = vec![0.0f32; inter];
        for i in 0..inter {
            act[i] = silu_f32(gu_y[i]) * gu_y[inter + i];
        }
        let f32_out = matvec_f32(&dn_w, hs, inter, &act);
        let vk_f32_err = rel_l2_err(&vk_out, &f32_out);
        let vk_a8_err = rel_l2_err(&vk_out, &a8_out);
        assert!(
            vk_f32_err < 1e-4,
            "case {ci} ({gu_c}/{dn_c}) vk vs f32 ref err {vk_f32_err} too high"
        );
        assert!(
            vk_a8_err < 0.03,
            "case {ci} ({gu_c}/{dn_c}) vk vs a8 ref err {vk_a8_err} too high"
        );
    }
    drop(vk);
}

fn cosine_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb, mut mabs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite logit: {x} vs {y}");
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        mabs = mabs.max((x - y).abs());
    }
    let denom = (na * nb).sqrt().max(1e-12);
    (dot / denom, mabs)
}

#[test]
fn qwen35_fitq_cpu_vs_vulkan_full_model_parity() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let specs = [
        FitqExpSpec { gu_code: "fq1p5", dn_code: "fq2", gu_ri: 64, gu_ro: 64, dn_ri: 64, dn_ro: 64 },
        FitqExpSpec { gu_code: "fq2p5", dn_code: "fq3", gu_ri: 256, gu_ro: 128, dn_ri: 1, dn_ro: 256 },
        FitqExpSpec { gu_code: "fq3p5", dn_code: "fq4", gu_ri: 1, gu_ro: 1, dn_ri: 64, dn_ro: 1 },
        FitqExpSpec { gu_code: "plain8", dn_code: "fq2", gu_ri: 128, gu_ro: 64, dn_ri: 128, dn_ro: 128 },
        FitqExpSpec { gu_code: "fq4", dn_code: "plain8", gu_ri: 256, gu_ro: 128, dn_ri: 64, dn_ro: 256 },
    ];
    let file = build_synthetic_fitq_moe_file(
        "cpu_vk_parity",
        256,
        128,
        64,
        24,
        12,
        2,
        true,
        false,
        &specs,
    );

    let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&file.0).unwrap()).unwrap());
    let res_model = {
        let _e = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", None),
            ("AEGON_MOE_RAM_TIER_MB", None),
            ("AEGON_VK_MOE_OVERLAP", None),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&file.0).unwrap(), 128).unwrap())
    };
    let bnd_model = {
        let _e = EnvGuard::set(&[
            ("AEGON_MOE_CACHE_MB", Some("1")),
            ("AEGON_MOE_RAM_TIER_MB", Some("1")),
            ("AEGON_VK_MOE_OVERLAP", Some("0")),
        ]);
        Arc::new(Qwen35VulkanModel::load(WeightSource::open(&file.0).unwrap(), 128).unwrap())
    };
    assert_eq!(res_model.moe_mode(), Qwen35MoeMode::AegonResident);
    assert_eq!(bnd_model.moe_mode(), Qwen35MoeMode::AegonBounded);

    let mut cpu_s = Qwen35CpuSession::new(Arc::clone(&cpu_model), 128, 2);
    let mut res_s = Qwen35VulkanSession::new(Arc::clone(&res_model), 128).unwrap();
    let mut bnd_s = Qwen35VulkanSession::new(Arc::clone(&bnd_model), 128).unwrap();

    for &tok in &[1u32, 6, 15, 22] {
        cpu_s.forward_token(tok, true).unwrap();
        res_s.forward_token(tok, true).unwrap();
        bnd_s.forward_token(tok, true).unwrap();
        let rb_diff = max_abs_diff(&res_s.logits, &bnd_s.logits);
        assert!(rb_diff < 1e-4, "decode tok={tok} resident vs bounded diff {rb_diff}");
        let (cos_r, mabs_r) = cosine_and_max_abs(&cpu_s.logits, &res_s.logits);
        let (cos_b, mabs_b) = cosine_and_max_abs(&cpu_s.logits, &bnd_s.logits);
        eprintln!(
            "  fitq decode tok={tok}: cpu-vs-res cos={cos_r:.6} max_abs={mabs_r:.6} | cpu-vs-bnd cos={cos_b:.6} max_abs={mabs_b:.6}"
        );
        assert!(cos_r > 0.995, "decode tok={tok} cpu vs resident cos={cos_r:.6}");
        assert!(cos_b > 0.995, "decode tok={tok} cpu vs bounded cos={cos_b:.6}");
    }

    cpu_s.reset();
    res_s.reset();
    bnd_s.reset();
    let prompt = [2u32, 7, 13, 19, 29, 37];
    for (i, &tok) in prompt.iter().enumerate() {
        cpu_s.forward_token(tok, i + 1 == prompt.len()).unwrap();
    }
    res_s.prefill_tokens(&prompt).unwrap();
    bnd_s.prefill_tokens(&prompt).unwrap();
    let pre_rb = max_abs_diff(&res_s.logits, &bnd_s.logits);
    assert!(pre_rb < 1e-4, "prefill resident vs bounded diff {pre_rb}");
    let (pre_cos_r, pre_mabs_r) = cosine_and_max_abs(&cpu_s.logits, &res_s.logits);
    let (pre_cos_b, pre_mabs_b) = cosine_and_max_abs(&cpu_s.logits, &bnd_s.logits);
    eprintln!(
        "  fitq prefill: cpu-vs-res cos={pre_cos_r:.6} max_abs={pre_mabs_r:.6} | cpu-vs-bnd cos={pre_cos_b:.6} max_abs={pre_mabs_b:.6}"
    );
    assert!(pre_cos_r > 0.995, "prefill cpu vs resident cos={pre_cos_r:.6}");
    assert!(pre_cos_b > 0.995, "prefill cpu vs bounded cos={pre_cos_b:.6}");

    let draft = [41u32, 43, 47, 53];
    let mut cpu_v: Vec<Vec<f32>> = Vec::new();
    let mut res_v = Vec::new();
    let mut bnd_v = Vec::new();
    cpu_s.forward_verify_batch(&draft, &mut cpu_v).unwrap();
    res_s.forward_verify_batch(&draft, &mut res_v).unwrap();
    bnd_s.forward_verify_batch(&draft, &mut bnd_v).unwrap();
    assert_eq!(cpu_v.len(), draft.len());
    for i in 0..draft.len() {
        let vr = max_abs_diff(&res_v[i], &bnd_v[i]);
        assert!(vr < 1e-4, "verify row {i} resident vs bounded diff {vr}");
        let (vc_r, vm_r) = cosine_and_max_abs(&cpu_v[i], &res_v[i]);
        let (vc_b, vm_b) = cosine_and_max_abs(&cpu_v[i], &bnd_v[i]);
        eprintln!(
            "  fitq verify row {i}: cpu-vs-res cos={vc_r:.6} max_abs={vm_r:.6} | cpu-vs-bnd cos={vc_b:.6} max_abs={vm_b:.6}"
        );
        assert!(vc_r > 0.995, "verify row {i} cpu vs resident cos={vc_r:.6}");
        assert!(vc_b > 0.995, "verify row {i} cpu vs bounded cos={vc_b:.6}");
    }
    cpu_s.commit_verify(draft.len(), 2).unwrap();
    res_s.commit_verify(draft.len(), 2).unwrap();
    bnd_s.commit_verify(draft.len(), 2).unwrap();
    cpu_s.forward_token(59, true).unwrap();
    res_s.forward_token(59, true).unwrap();
    bnd_s.forward_token(59, true).unwrap();
    assert!(max_abs_diff(&res_s.logits, &bnd_s.logits) < 1e-4);
    let (pc_r, pm_r) = cosine_and_max_abs(&cpu_s.logits, &res_s.logits);
    let (pc_b, pm_b) = cosine_and_max_abs(&cpu_s.logits, &bnd_s.logits);
    eprintln!(
        "  fitq post-commit: cpu-vs-res cos={pc_r:.6} max_abs={pm_r:.6} | cpu-vs-bnd cos={pc_b:.6} max_abs={pm_b:.6}"
    );
    assert!(pc_r > 0.995, "post-commit cpu vs resident cos={pc_r:.6}");
    assert!(pc_b > 0.995, "post-commit cpu vs bounded cos={pc_b:.6}");
}

#[test]
fn qwen35_fitq_budget_planning_minicpm5_15b_tiers() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gib = 1024u64 * 1024 * 1024;
    let mib = 1024u64 * 1024;
    let trunk_and_scratch = 1400 * mib;
    let kv_and_state = 256 * mib;
    let total_experts = 31 * 128;
    let top_k = 12;

    let tiers = [
        ("S", 3_500 * mib, 1_100 * 1024),
        ("M", 4_600 * mib, 1_450 * 1024),
        ("L", 5_800 * mib, 1_850 * 1024),
    ];

    for (name, exp_bytes, max_exp) in tiers {
        let dgpu = plan_qwen35_vk_moe_budget_with(
            true,
            false,
            trunk_and_scratch,
            kv_and_state,
            exp_bytes,
            max_exp,
            total_experts,
            top_k,
            true,
            None,
            None,
            2 * gib,
            None,
        );
        assert_eq!(dgpu.mode, Qwen35MoeMode::AegonResident, "tier {name} dgpu");
        assert!(dgpu.refusal.is_none());

        let uma_big = plan_qwen35_vk_moe_budget_with(
            true,
            true,
            trunk_and_scratch,
            kv_and_state,
            exp_bytes,
            max_exp,
            total_experts,
            top_k,
            true,
            Some((24 * gib, 18 * gib)),
            None,
            2 * gib,
            None,
        );
        assert_eq!(uma_big.mode, Qwen35MoeMode::AegonResident, "tier {name} uma_big");
        assert!(uma_big.refusal.is_none());

        let uma_phone = plan_qwen35_vk_moe_budget_with(
            true,
            true,
            trunk_and_scratch,
            kv_and_state,
            exp_bytes,
            max_exp,
            total_experts,
            top_k,
            true,
            Some((12 * gib, 6 * gib)),
            None,
            2 * gib,
            None,
        );
        assert_eq!(uma_phone.mode, Qwen35MoeMode::AegonBounded, "tier {name} uma_phone");
        assert!(uma_phone.refusal.is_none());
        assert!(uma_phone.total_planned_bytes <= 4 * gib + 64 * mib);

        let uma_oom = plan_qwen35_vk_moe_budget_with(
            true,
            true,
            trunk_and_scratch,
            kv_and_state,
            exp_bytes,
            max_exp,
            total_experts,
            top_k,
            true,
            Some((4 * gib, gib)),
            None,
            gib,
            None,
        );
        assert_eq!(uma_oom.mode, Qwen35MoeMode::AegonBounded, "tier {name} uma_oom");
        assert!(
            uma_oom
                .refusal
                .as_deref()
                .is_some_and(|r| r.contains("--backend hexagon")),
            "tier {name} uma_oom expected hexagon hint, got {:?}",
            uma_oom.refusal
        );

        let explicit = plan_qwen35_vk_moe_budget_with(
            true,
            true,
            trunk_and_scratch,
            kv_and_state,
            exp_bytes,
            max_exp,
            total_experts,
            top_k,
            true,
            Some((12 * gib, 8 * gib)),
            Some(512),
            2 * gib,
            None,
        );
        assert_eq!(explicit.mode, Qwen35MoeMode::AegonBounded, "tier {name} explicit");
    }

    let _uma = ScopedVkUmaOverride::new(true);
    let _e = EnvGuard::set(&[("AEGON_MOE_CACHE_MB", None)]);
    let specs = [FitqExpSpec {
        gu_code: "fq2",
        dn_code: "fq2",
        gu_ri: 64,
        gu_ro: 64,
        dn_ri: 64,
        dn_ro: 64,
    }];
    let file = build_synthetic_fitq_moe_file("guard_oom", 128, 64, 64, 18, 12, 1, false, true, &specs);
    {
        let _mem = ScopedMemAvailableOverride::new(Some(gib));
        let plan = plan_qwen35_vulkan_budget(&WeightSource::open(&file.0).unwrap(), 128).unwrap();
        assert_eq!(plan.mode, Qwen35MoeMode::AegonBounded);
        let before = vk_alloc_count();
        let err = Qwen35VulkanModel::load(WeightSource::open(&file.0).unwrap(), 128).err().unwrap();
        assert!(
            err.contains("memory") || err.contains("hexagon"),
            "unexpected mem_guard refusal: {err}"
        );
        assert_eq!(vk_alloc_count(), before, "rejected load must not allocate Vulkan buffers");
    }
    {
        let _mem = ScopedMemAvailableOverride::new(Some(16 * gib));
        let plan = plan_qwen35_vulkan_budget(&WeightSource::open(&file.0).unwrap(), 128).unwrap();
        assert_eq!(plan.mode, Qwen35MoeMode::AegonResident);
        assert_eq!(plan.planned_expert_bytes, plan.all_resident_expert_bytes);
        assert!(plan.refusal.is_none());
    }
}
