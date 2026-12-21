use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::LayerType;
use aegon_core::handoff::{HandoffState, KvStateHandoff, LayerState};
use aegon_core::quant::f16_to_f32;
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_cpu::test_ref::{RefKeyBuilder, get_or_compute};
use aegon_vulkan::gemma4_vk::{Gemma4VulkanModel, Gemma4VulkanSession, MtpKvSlots};
use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};

const QWEN2B_Q4_PATH: &str = "/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf";
const GEMMA_E2B_PATH: &str = "/tmp/gemma-4-E2B.aegon";
const GEMMA_E4B_PATH: &str = "/srv/code/aegon/.local/models/gemma-4-e4b-q4.aegon";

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

/// Computes `lm_head @ hidden` on CPU (with optional softcap) for a sample of vocab rows
/// to prove `verify_hidden` is the exact post-final-norm vector feeding `lm_head`.
fn check_hidden_against_logits_cpu(
    weights: &WeightSource,
    lm_head_name: &str,
    hidden: &[f32],
    vk_logits: &[f32],
    cpu_logits: &[f32],
    softcap: f32,
    label: &str,
) {
    let mut sample_rows = Vec::new();
    sample_rows.push(argmax(vk_logits) as usize);
    sample_rows.push(argmax(cpu_logits) as usize);
    for r in (0..vk_logits.len()).step_by(vk_logits.len() / 64) {
        sample_rows.push(r);
    }
    sample_rows.sort_unstable();
    sample_rows.dedup();

    let mut row_buf = vec![0.0f32; hidden.len()];
    let mut recomputed = Vec::with_capacity(sample_rows.len());
    let mut vk_sub = Vec::with_capacity(sample_rows.len());
    let mut cpu_sub = Vec::with_capacity(sample_rows.len());

    for &r in &sample_rows {
        weights.lookup_row_f32(lm_head_name, r, &mut row_buf).expect("lookup lm_head row");
        let mut dot = 0.0f32;
        for (&w, &x) in row_buf.iter().zip(hidden.iter()) {
            dot += w * x;
        }
        if softcap > 0.0 {
            dot = (dot / softcap).clamp(-20.0, 20.0).tanh() * softcap;
        }
        recomputed.push(dot);
        vk_sub.push(vk_logits[r]);
        cpu_sub.push(cpu_logits[r]);
    }
    let cos_vk = cosine_sim(&recomputed, &vk_sub);
    let max_vk = max_abs_diff(&recomputed, &vk_sub);
    let cos_cpu = cosine_sim(&recomputed, &cpu_sub);
    let cos_vk_cpu = cosine_sim(&vk_sub, &cpu_sub);
    // On GGUF models, Vulkan re-quantizes every layer from GGUF Q4_K/Q6_K to Q4_G32,
    // so vk_logits vs cpu_logits naturally has ~0.983 cosine while recomputed lm_head @ verify_hidden
    // matches vk_logits to >0.995 and tracks cpu_logits within 0.01 of vk_logits itself.
    assert!(
        cos_vk > 0.995 && max_vk < 2.5,
        "{label}: hidden->lm_head vs vk_logits mismatch: cos={cos_vk:.6} max_diff={max_vk:.4}"
    );
    assert!(
        cos_cpu > 0.97 && (cos_cpu - cos_vk_cpu).abs() < 0.01,
        "{label}: hidden->lm_head vs cpu_logits mismatch: cos_cpu={cos_cpu:.6} vs cos_vk_cpu={cos_vk_cpu:.6}"
    );
}

#[test]
fn test_qwen35_mtp_hooks_vs_cpu() {
    if !Path::new(QWEN2B_Q4_PATH).exists() {
        eprintln!("skipping {QWEN2B_Q4_PATH} (missing)");
        return;
    }
    let w_vk = WeightSource::open(Path::new(QWEN2B_Q4_PATH)).unwrap();
    let w_head = WeightSource::open(Path::new(QWEN2B_Q4_PATH)).unwrap();
    let vk_model = Arc::new(Qwen35VulkanModel::load(w_vk, 256).unwrap());
    let hs = vk_model.cfg.hidden_size;

    let prompt = "<|im_start|>user\nTell me why the sky is blue.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    let ids = vk_model.tokenizer.encode(prompt, true);
    assert!(ids.len() >= 10);

    let mut vk_sess = Qwen35VulkanSession::new(Arc::clone(&vk_model), 256).unwrap();

    // 1. Default window == 0: zero-cost off, prefill_hidden returns empty
    vk_sess.prefill_tokens(&ids).unwrap();
    let (fp0, sl0) = vk_sess.prefill_hidden();
    assert_eq!(fp0, 0);
    assert!(sl0.is_empty());
    let prefill_last_h = vk_sess.verify_hidden(0).to_vec();
    let prefill_vk_logits = vk_sess.logits.clone();
    assert_eq!(prefill_last_h.len(), hs);

    let lm_name = if w_head.has_tensor("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };

    // 2. Test set_prefill_hidden_window(n) with n = 5 and compare each captured hidden state
    //    against sequential forward_token verify_hidden(0)!
    let win = 5usize;
    vk_sess.reset();
    vk_sess.set_prefill_hidden_window(win);
    let t_pf = Instant::now();
    vk_sess.prefill_tokens(&ids).unwrap();
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    let (first_pos, pf_slice) = vk_sess.prefill_hidden();
    assert_eq!(first_pos, ids.len() - win);
    assert_eq!(pf_slice.len(), win * hs);
    // Last token in prefill_hidden must be bit-identical to verify_hidden(0)!
    assert_eq!(&pf_slice[(win - 1) * hs..], vk_sess.verify_hidden(0));

    let pf_captured = pf_slice.to_vec();

    // Sequential forward_token reference on Vulkan to check every window slot
    let mut vk_seq = Qwen35VulkanSession::new(Arc::clone(&vk_model), 256).unwrap();
    for (i, &tid) in ids.iter().enumerate() {
        let in_win = i >= first_pos;
        vk_seq.forward_token(tid, in_win).unwrap();
        if in_win {
            let slot = i - first_pos;
            let got = &pf_captured[slot * hs..(slot + 1) * hs];
            let exp = vk_seq.verify_hidden(0);
            let cos = cosine_sim(got, exp);
            assert!(
                cos > 0.995,
                "qwen35 prefill_hidden slot {slot} (pos {i}) vs sequential decode: cos={cos:.6}"
            );
        }
    }

    // 3. Test verify_hidden across forward_verify_batch + partial acceptance (keep = 2 of 4)
    let mut cur = argmax(&vk_sess.logits);
    let mut draft = vec![cur];
    for k in 1..4u32 {
        draft.push((cur + k * 7) % (vk_model.cfg.vocab_size as u32));
    }
    let mut out_logits = Vec::new();
    vk_sess.forward_verify_batch(&draft, &mut out_logits).unwrap();
    let ver_h0 = vk_sess.verify_hidden(0).to_vec();
    let ver_h1 = vk_sess.verify_hidden(1).to_vec();

    // Partial accept keep=2 of 4, then run another token
    vk_sess.commit_verify(4, 2).unwrap();
    cur = argmax(&out_logits[1]);
    vk_sess.forward_token(cur, true).unwrap();
    let post_h = vk_sess.verify_hidden(0).to_vec();
    let post_vk_logits = vk_sess.logits.clone();

    // Load or compute CPU reference logits for prefill, verify[0..2], and post-partial-accept
    let mut kb = RefKeyBuilder::new("mtp_hooks::qwen35_cpu_ref");
    kb.field_path("model", Path::new(QWEN2B_Q4_PATH))
        .field_u64("max_ctx", 256)
        .field_u32_slice("ids", &ids)
        .field_u32_slice("draft_keep", &draft[..2])
        .field_u64("cur", cur as u64);
    let key = kb.finish();

    let (cpu_prefill_logits, cpu_ver0_logits, cpu_ver1_logits, cpu_post_logits) = get_or_compute(
        "mtp_hooks",
        &key,
        |(a, b, c, d): &(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), w| {
            w.write_f32_slice(a);
            w.write_f32_slice(b);
            w.write_f32_slice(c);
            w.write_f32_slice(d);
        },
        |r| Some((r.read_f32_vec()?, r.read_f32_vec()?, r.read_f32_vec()?, r.read_f32_vec()?)),
        || {
            let w_cpu = WeightSource::open(Path::new(QWEN2B_Q4_PATH)).unwrap();
            let cpu_model = Arc::new(Qwen35CpuModel::load(w_cpu).unwrap());
            let mut cpu_sess = Qwen35CpuSession::new(Arc::clone(&cpu_model), 256, 4);
            for (i, &tid) in ids.iter().enumerate() {
                cpu_sess.forward_token(tid, i + 1 == ids.len()).unwrap();
            }
            let pf_l = cpu_sess.logits.clone();
            cpu_sess.forward_token(draft[0], true).unwrap();
            let v0_l = cpu_sess.logits.clone();
            cpu_sess.forward_token(draft[1], true).unwrap();
            let v1_l = cpu_sess.logits.clone();
            cpu_sess.forward_token(cur, true).unwrap();
            let post_l = cpu_sess.logits.clone();
            (pf_l, v0_l, v1_l, post_l)
        },
    );

    check_hidden_against_logits_cpu(
        &w_head,
        lm_name,
        &prefill_last_h,
        &prefill_vk_logits,
        &cpu_prefill_logits,
        0.0,
        "qwen35 prefill last verify_hidden(0)",
    );
    check_hidden_against_logits_cpu(
        &w_head,
        lm_name,
        &ver_h0,
        &out_logits[0],
        &cpu_ver0_logits,
        0.0,
        "qwen35 verify_hidden(0)",
    );
    check_hidden_against_logits_cpu(
        &w_head,
        lm_name,
        &ver_h1,
        &out_logits[1],
        &cpu_ver1_logits,
        0.0,
        "qwen35 verify_hidden(1)",
    );
    check_hidden_against_logits_cpu(
        &w_head,
        lm_name,
        &post_h,
        &post_vk_logits,
        &cpu_post_logits,
        0.0,
        "qwen35 post-partial-accept verify_hidden(0)",
    );

    eprintln!("[MTP Qwen35-2B] prefill(window={win})={pf_ms:.2}ms, verify_hidden in-band OK");
}

fn extract_cpu_kv_slots(
    cpu_state: &HandoffState,
    layer_idx: usize,
    from: usize,
    to: usize,
) -> (Vec<f32>, Vec<f32>) {
    let LayerState::Kv(kv) = &cpu_state.layers[layer_idx] else {
        panic!("layer {layer_idx} not KV");
    };
    let n_slots = to - from;
    let kv_dim = kv.n_kv * kv.head_dim;
    let mut k_out = vec![0.0f32; n_slots * kv_dim];
    let mut v_out = vec![0.0f32; n_slots * kv_dim];
    for (s_idx, p) in (from..to).enumerate() {
        let slot = if kv.sliding { p % kv.cap } else { p };
        for h in 0..kv.n_kv {
            let src_off = (h * kv.cap + slot) * kv.head_dim;
            let dst_off = s_idx * kv_dim + h * kv.head_dim;
            for d in 0..kv.head_dim {
                k_out[dst_off + d] = f16_to_f32(kv.k[src_off + d]);
                v_out[dst_off + d] = f16_to_f32(kv.v[src_off + d]);
            }
        }
    }
    (k_out, v_out)
}

fn run_gemma4_mtp_hooks_check(path: &str, test_wrap_evict: bool) {
    if !Path::new(path).exists() {
        eprintln!("skipping {path} (missing)");
        return;
    }
    let w_vk = WeightSource::open(Path::new(path)).unwrap();
    let w_head = WeightSource::open(Path::new(path)).unwrap();
    let max_ctx = if test_wrap_evict { 640 } else { 256 };
    let vk_model = Arc::new(Gemma4VulkanModel::load(w_vk, max_ctx).unwrap());
    let cfg = &vk_model.cfg;
    let first_shared = cfg.first_kv_shared_layer();
    let last_sliding = (0..first_shared)
        .rev()
        .find(|&l| cfg.layer_types[l] == LayerType::Sliding)
        .expect("sliding layer");
    let last_full = (0..first_shared)
        .rev()
        .find(|&l| cfg.layer_types[l] == LayerType::Full)
        .expect("full layer");

    let prompt = "<|turn>user\nTell me why the sky is blue.<turn|>\n<|turn>model\n";
    let ids = vk_model.tokenizer.encode(prompt, true);

    let mut vk_sess = Gemma4VulkanSession::new(Arc::clone(&vk_model), max_ctx, 4).unwrap();

    vk_sess.prefill_tokens(&ids).unwrap();
    let pf_vk_hidden = vk_sess.verify_hidden(0).to_vec();
    let pf_vk_logits = vk_sess.logits.clone();

    let from = ids.len() - 4;
    let to = ids.len();
    let mut pf_slots = MtpKvSlots::default();
    vk_sess.read_mtp_kv(from, to, &mut pf_slots).unwrap();

    let mut vk_state = HandoffState::default();
    vk_sess.export_state(&mut vk_state).unwrap();
    let (pf_vk_sk, pf_vk_sv) = extract_cpu_kv_slots(&vk_state, last_sliding, from, to);
    let (pf_vk_fk, pf_vk_fv) = extract_cpu_kv_slots(&vk_state, last_full, from, to);

    // 3. Verify batch B=4, partial accept keep=2, then continue with 2 more tokens
    let cur = argmax(&vk_sess.logits);
    let draft = [
        cur,
        (cur + 11) % (cfg.vocab_size as u32),
        (cur + 23) % (cfg.vocab_size as u32),
        (cur + 37) % (cfg.vocab_size as u32),
    ];
    let mut out_logits = Vec::new();
    vk_sess.forward_verify_batch(&draft, &mut out_logits).unwrap();
    let ver_h0 = vk_sess.verify_hidden(0).to_vec();
    let ver_h1 = vk_sess.verify_hidden(1).to_vec();

    vk_sess.commit_verify(4, 2).unwrap();
    assert_eq!(vk_sess.pos, ids.len() + 2);

    let next0 = argmax(&out_logits[1]);
    vk_sess.forward_token(next0, true).unwrap();
    let next1 = argmax(&vk_sess.logits);
    vk_sess.forward_token(next1, true).unwrap();

    let p_end = vk_sess.pos;
    let p_start = p_end - 4;
    let mut slots = MtpKvSlots::default();
    vk_sess.read_mtp_kv(p_start, p_end, &mut slots).unwrap();
    vk_sess.export_state(&mut vk_state).unwrap();
    let (post_vk_sk, post_vk_sv) = extract_cpu_kv_slots(&vk_state, last_sliding, p_start, p_end);
    let (post_vk_fk, post_vk_fv) = extract_cpu_kv_slots(&vk_state, last_full, p_start, p_end);

    // Load or compute CPU reference outputs
    struct Gemma4HooksCpuRef {
        pf_logits: Vec<f32>,
        pf_sk: Vec<f32>,
        pf_sv: Vec<f32>,
        pf_fk: Vec<f32>,
        pf_fv: Vec<f32>,
        ver0_logits: Vec<f32>,
        ver1_logits: Vec<f32>,
        post_sk: Vec<f32>,
        post_sv: Vec<f32>,
        post_fk: Vec<f32>,
        post_fv: Vec<f32>,
    }

    let mut kb = RefKeyBuilder::new("mtp_hooks::gemma4_cpu_ref");
    kb.field_path("model", Path::new(path))
        .field_u64("max_ctx", max_ctx as u64)
        .field_u32_slice("ids", &ids)
        .field_u64("from", from as u64)
        .field_u64("to", to as u64)
        .field_u32_slice("draft_keep", &draft[..2])
        .field_u64("next0", next0 as u64)
        .field_u64("next1", next1 as u64)
        .field_u64("p_start", p_start as u64)
        .field_u64("p_end", p_end as u64);
    let key = kb.finish();

    let cpu_ref = get_or_compute(
        "mtp_hooks",
        &key,
        |v: &Gemma4HooksCpuRef, w| {
            w.write_f32_slice(&v.pf_logits);
            w.write_f32_slice(&v.pf_sk);
            w.write_f32_slice(&v.pf_sv);
            w.write_f32_slice(&v.pf_fk);
            w.write_f32_slice(&v.pf_fv);
            w.write_f32_slice(&v.ver0_logits);
            w.write_f32_slice(&v.ver1_logits);
            w.write_f32_slice(&v.post_sk);
            w.write_f32_slice(&v.post_sv);
            w.write_f32_slice(&v.post_fk);
            w.write_f32_slice(&v.post_fv);
        },
        |r| {
            Some(Gemma4HooksCpuRef {
                pf_logits: r.read_f32_vec()?,
                pf_sk: r.read_f32_vec()?,
                pf_sv: r.read_f32_vec()?,
                pf_fk: r.read_f32_vec()?,
                pf_fv: r.read_f32_vec()?,
                ver0_logits: r.read_f32_vec()?,
                ver1_logits: r.read_f32_vec()?,
                post_sk: r.read_f32_vec()?,
                post_sv: r.read_f32_vec()?,
                post_fk: r.read_f32_vec()?,
                post_fv: r.read_f32_vec()?,
            })
        },
        || {
            let w_cpu = WeightSource::open(Path::new(path)).unwrap();
            let cpu_model = Arc::new(Gemma4CpuModel::load(w_cpu).unwrap());
            let mut cpu_sess = Gemma4CpuSession::new(Arc::clone(&cpu_model), max_ctx, 4);
            for (i, &tid) in ids.iter().enumerate() {
                cpu_sess.forward_token(tid, i + 1 == ids.len()).unwrap();
            }
            let pf_logits = cpu_sess.logits.clone();
            let mut cpu_state = HandoffState::default();
            cpu_sess.export_state(&mut cpu_state).unwrap();
            let (pf_sk, pf_sv) = extract_cpu_kv_slots(&cpu_state, last_sliding, from, to);
            let (pf_fk, pf_fv) = extract_cpu_kv_slots(&cpu_state, last_full, from, to);

            cpu_sess.forward_token(draft[0], true).unwrap();
            let ver0_logits = cpu_sess.logits.clone();
            cpu_sess.forward_token(draft[1], true).unwrap();
            let ver1_logits = cpu_sess.logits.clone();
            cpu_sess.forward_token(next0, true).unwrap();
            cpu_sess.forward_token(next1, true).unwrap();
            cpu_sess.export_state(&mut cpu_state).unwrap();
            let (post_sk, post_sv) = extract_cpu_kv_slots(&cpu_state, last_sliding, p_start, p_end);
            let (post_fk, post_fv) = extract_cpu_kv_slots(&cpu_state, last_full, p_start, p_end);
            Gemma4HooksCpuRef {
                pf_logits,
                pf_sk,
                pf_sv,
                pf_fk,
                pf_fv,
                ver0_logits,
                ver1_logits,
                post_sk,
                post_sv,
                post_fk,
                post_fv,
            }
        },
    );

    // 1. Check verify_hidden(0) after prefill
    check_hidden_against_logits_cpu(
        &w_head,
        "embed",
        &pf_vk_hidden,
        &pf_vk_logits,
        &cpu_ref.pf_logits,
        cfg.final_logit_softcapping,
        &format!("gemma4 {path} prefill verify_hidden(0)"),
    );

    // 2. Check read_mtp_kv on last 4 prefill slots against Gemma4CpuSession
    let is_aegon = path.ends_with(".aegon");
    let kv_cpu_tol = if is_aegon { 0.995 } else { 0.975 };
    for (tag, vk_v, cpu_v, self_v) in [
        ("sliding_k", &pf_slots.sliding_k, &cpu_ref.pf_sk, &pf_vk_sk),
        ("sliding_v", &pf_slots.sliding_v, &cpu_ref.pf_sv, &pf_vk_sv),
        ("full_k", &pf_slots.full_k, &cpu_ref.pf_fk, &pf_vk_fk),
        ("full_v", &pf_slots.full_v, &cpu_ref.pf_fv, &pf_vk_fv),
    ] {
        let cos_self = cosine_sim(vk_v, self_v);
        assert!(
            cos_self > 0.99999,
            "gemma4 {path} prefill read_mtp_kv {tag} vs vk export: cos={cos_self:.6}"
        );
        let cos = cosine_sim(vk_v, cpu_v);
        assert!(
            cos > kv_cpu_tol,
            "gemma4 {path} prefill read_mtp_kv {tag}: cos={cos:.6} max_diff={:.4}",
            max_abs_diff(vk_v, cpu_v)
        );
    }

    // 3b. Check verify_hidden(0..2) against CPU
    check_hidden_against_logits_cpu(
        &w_head,
        "embed",
        &ver_h0,
        &out_logits[0],
        &cpu_ref.ver0_logits,
        cfg.final_logit_softcapping,
        &format!("gemma4 {path} verify_hidden(0)"),
    );
    check_hidden_against_logits_cpu(
        &w_head,
        "embed",
        &ver_h1,
        &out_logits[1],
        &cpu_ref.ver1_logits,
        cfg.final_logit_softcapping,
        &format!("gemma4 {path} verify_hidden(1)"),
    );

    // Check read_mtp_kv on the 4 newly committed slots spanning partial accept boundary!
    for (tag, vk_v, cpu_v, self_v) in [
        ("sliding_k", &slots.sliding_k, &cpu_ref.post_sk, &post_vk_sk),
        ("sliding_v", &slots.sliding_v, &cpu_ref.post_sv, &post_vk_sv),
        ("full_k", &slots.full_k, &cpu_ref.post_fk, &post_vk_fk),
        ("full_v", &slots.full_v, &cpu_ref.post_fv, &post_vk_fv),
    ] {
        let cos_self = cosine_sim(vk_v, self_v);
        assert!(
            cos_self > 0.99999,
            "gemma4 {path} post-partial-accept read_mtp_kv {tag} vs vk export: cos={cos_self:.6}"
        );
        let cos = cosine_sim(vk_v, cpu_v);
        assert!(
            cos > kv_cpu_tol,
            "gemma4 {path} post-partial-accept read_mtp_kv {tag}: cos={cos:.6} max_diff={:.4}",
            max_abs_diff(vk_v, cpu_v)
        );
    }

    // 4. Measure read_mtp_kv timings for 1..=4 slots (must be well under 1 ms!)
    let mut med_us = [0.0f64; 4];
    let mut p10_us = [0.0f64; 4];
    // Warm up staging buffer
    vk_sess.read_mtp_kv(p_end - 4, p_end, &mut slots).unwrap();
    for k in 1..=4usize {
        let iters = 20;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            vk_sess.read_mtp_kv(p_end - k, p_end, &mut slots).unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(f64::total_cmp);
        p10_us[k - 1] = samples[iters / 10];
        med_us[k - 1] = samples[iters / 2];
        assert!(
            p10_us[k - 1] < 1000.0,
            "gemma4 {path} read_mtp_kv({k} slots) p10={:.1}us (>= 1000us)",
            p10_us[k - 1]
        );
    }
    eprintln!(
        "[MTP Gemma4 {}] read_mtp_kv p10/med (us): 1-slot={:.1}/{:.1} 2-slot={:.1}/{:.1} 3-slot={:.1}/{:.1} 4-slot={:.1}/{:.1}",
        Path::new(path).file_name().unwrap().to_string_lossy(),
        p10_us[0], med_us[0], p10_us[1], med_us[1], p10_us[2], med_us[2], p10_us[3], med_us[3]
    );

    // 5. Eviction & sliding ring wrap-around test (on E2B where sliding_window = 512)
    if test_wrap_evict {
        let sw = cfg.sliding_window;
        assert!(sw < max_ctx, "need max_ctx > sliding_window for wrap/evict test");
        let need = (sw + 10) - vk_sess.pos;
        let filler = vec![ids[ids.len() - 1]; need];
        vk_sess.prefill_tokens(&filler).unwrap();
        assert_eq!(vk_sess.pos, sw + 10);

        // Position 0 is evicted (pos - sw = 10 > 0) -> MUST return Err!
        let err = vk_sess.read_mtp_kv(0, 4, &mut slots);
        assert!(err.is_err(), "expected eviction Err for pos 0 when pos={} sw={sw}", vk_sess.pos);
        let err2 = vk_sess.read_mtp_kv(9, 12, &mut slots);
        assert!(err2.is_err(), "expected eviction Err for pos 9 when pos={} sw={sw}", vk_sess.pos);

        // Boundary position `pos - sw` (10) IS valid, and reading across ring wrap boundary works!
        vk_sess.read_mtp_kv(10, 14, &mut slots).unwrap();
        assert_eq!(slots.sliding_k.len(), 4 * cfg.num_key_value_heads * cfg.head_dim);
        vk_sess.read_mtp_kv(sw - 2, sw + 2, &mut slots).unwrap();
        assert_eq!(slots.sliding_k.len(), 4 * cfg.num_key_value_heads * cfg.head_dim);
        // Also verify wrap-around slots match full KV export of vk_sess itself!
        let mut vk_st = HandoffState::default();
        vk_sess.export_state(&mut vk_st).unwrap();
        let (exp_sk, exp_sv) = extract_cpu_kv_slots(&vk_st, last_sliding, sw - 2, sw + 2);
        let (exp_fk, exp_fv) = extract_cpu_kv_slots(&vk_st, last_full, sw - 2, sw + 2);
        assert!(cosine_sim(&slots.sliding_k, &exp_sk) > 0.99999);
        assert!(cosine_sim(&slots.sliding_v, &exp_sv) > 0.99999);
        assert!(cosine_sim(&slots.full_k, &exp_fk) > 0.99999);
        assert!(cosine_sim(&slots.full_v, &exp_fv) > 0.99999);
    }
}

#[test]
fn test_gemma4_e2b_mtp_hooks_vs_cpu() {
    run_gemma4_mtp_hooks_check(GEMMA_E2B_PATH, true);
}

#[test]
fn test_gemma4_e4b_mtp_hooks_vs_cpu() {
    run_gemma4_mtp_hooks_check(GEMMA_E4B_PATH, false);
}
