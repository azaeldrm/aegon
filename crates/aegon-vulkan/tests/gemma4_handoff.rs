use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::LayerType;
use aegon_core::handoff::{
    HandoffPhaseTimings, HandoffState, KvFormat, KvLayerF16, KvStateHandoff, LayerState,
    VhfLayerRef, VhfLayerSpec, VhfTransferView, copy_kv_remap, pack_f16_to_vhf_bytes,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_vulkan::gemma4_vk::{Gemma4VulkanModel, Gemma4VulkanSession};
use aegon_vulkan::vk::VkContext;

const E2B_MODEL_PATH: &str = "/tmp/gemma-4-E2B.aegon";
const E4B_MODEL_PATH: &str = "/srv/code/aegon/.local/models/gemma-4-e4b-q4.aegon";

fn argmax(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn build_prompt_tokens(model: &Gemma4VulkanModel, min_len: usize) -> Vec<u32> {
    let seed = "The quick brown fox jumps over the lazy dog while engineers inspect sliding window attention caches, KV ring buffers, rotary position embeddings, and quantized group scales across heterogeneous mobile accelerators. ";
    let mut text = String::new();
    let mut tokens = Vec::new();
    while tokens.len() < min_len {
        text.push_str(seed);
        let mut t = vec![model.cfg.bos_token_id];
        t.extend(model.tokenizer.encode(&text, false));
        tokens = t;
    }
    tokens.truncate(min_len);
    tokens
}

/// Exact Hexagon HVX `Vhf` pack + unpack roundtrip over a Hexagon-shaped byte buffer
/// (SWA `cap = (sliding_window + 32).min(hex_max_ctx)`, full `cap = hex_max_ctx`),
/// verifying bit-exact FP16 preservation from a real Vulkan export.
fn verify_vulkan_export_through_hexagon_vhf_bytes(
    st: &HandoffState,
    model: &Gemma4VulkanModel,
    hex_max_ctx: usize,
) {
    let cfg = &model.cfg;
    let pos = st.pos;
    let first_shared = cfg.first_kv_shared_layer();
    assert_eq!(st.layers.len(), first_shared);

    for l in 0..first_shared {
        let LayerState::Kv(vk_kv) = &st.layers[l] else {
            panic!("layer {l} not Kv");
        };
        let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
        let hd = cfg.layer_head_dim(l);
        let n_kv = cfg.num_key_value_heads;
        let hex_cap = if is_sliding {
            (cfg.sliding_window + 32).min(hex_max_ctx)
        } else {
            hex_max_ctx
        };

        // 1. Remap into Hexagon capacity (mirrors Hexagon import cap/ring remap).
        let mut hex_lin = KvLayerF16::new(n_kv, hd, hex_cap, is_sliding);
        copy_kv_remap(vk_kv, &mut hex_lin, pos).expect("remap vk -> hex cap");

        // 2. Pack into HVX Vhf byte layout (even/odd halfword interleave per 64-elem vector).
        let pack_vhf = |src: &[u16]| -> Vec<u8> {
            let mut dst = vec![0u8; src.len() * 2];
            for (s64, d128) in src.chunks_exact(64).zip(dst.chunks_exact_mut(128)) {
                for k in 0..32 {
                    let e = s64[k].to_le_bytes();
                    let o = s64[32 + k].to_le_bytes();
                    let b = k * 4;
                    d128[b] = e[0];
                    d128[b + 1] = e[1];
                    d128[b + 2] = o[0];
                    d128[b + 3] = o[1];
                }
            }
            dst
        };
        let unpack_vhf = |src: &[u8]| -> Vec<u16> {
            let mut dst = vec![0u16; src.len() / 2];
            for (s128, d64) in src.chunks_exact(128).zip(dst.chunks_exact_mut(64)) {
                for k in 0..32 {
                    let b = k * 4;
                    d64[k] = u16::from_le_bytes([s128[b], s128[b + 1]]);
                    d64[32 + k] = u16::from_le_bytes([s128[b + 2], s128[b + 3]]);
                }
            }
            dst
        };

        let k_bytes = pack_vhf(&hex_lin.k);
        let v_bytes = pack_vhf(&hex_lin.v);
        let hex_back = KvLayerF16 {
            n_kv,
            head_dim: hd,
            cap: hex_cap,
            sliding: is_sliding,
            k: unpack_vhf(&k_bytes),
            v: unpack_vhf(&v_bytes),
        };

        // 3. Remap back to Vulkan capacity and assert bit-exact FP16 across Hexagon's live window.
        let mut back_vk = KvLayerF16::new(n_kv, hd, vk_kv.cap, is_sliding);
        copy_kv_remap(&hex_back, &mut back_vk, pos).expect("remap hex -> vk cap");

        let start = if is_sliding { pos.saturating_sub(hex_cap) } else { 0 };
        for p in start..pos {
            let s = vk_kv.slot(p);
            for h in 0..n_kv {
                let o = vk_kv.offset(h, s);
                assert_eq!(
                    &back_vk.k[o..o + hd],
                    &vk_kv.k[o..o + hd],
                    "layer {l} K mismatch at pos={p} head={h}"
                );
                assert_eq!(
                    &back_vk.v[o..o + hd],
                    &vk_kv.v[o..o + hd],
                    "layer {l} V mismatch at pos={p} head={h}"
                );
            }
        }
    }
}

fn run_gpu_handoff_suite(model_path: &str, label: &str, test_cpu: bool) {
    if !Path::new(model_path).exists() {
        eprintln!("[skip] {label}: model not found at {model_path}");
        return;
    }
    if VkContext::new().is_err() {
        eprintln!("[skip] {label}: no Vulkan device available");
        return;
    }

    let max_ctx = 2048usize;
    let ws = WeightSource::open(Path::new(model_path)).expect("open model weights");
    let model = Arc::new(Gemma4VulkanModel::load(ws, max_ctx).expect("load vulkan model"));
    let prompt = build_prompt_tokens(&model, 600);
    assert!(
        prompt.len() > model.cfg.sliding_window,
        "prompt ({}) must exceed sliding_window ({}) to test SWA ring wrap",
        prompt.len(),
        model.cfg.sliding_window
    );

    // Session A: reference prefill + 16 greedy decode tokens.
    let mut sess_a = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_a");
    sess_a.prefill_tokens(&prompt).expect("sess_a prefill");
    let a_step0_logits = sess_a.logits.clone();
    let mut tokens_a = Vec::with_capacity(16);
    let mut tok = argmax(&sess_a.logits);
    tokens_a.push(tok);
    let mut a_step1_logits = Vec::new();
    for step in 1..16 {
        sess_a.forward_token(tok, true).expect("sess_a decode");
        if step == 1 {
            a_step1_logits = sess_a.logits.clone();
        }
        tok = argmax(&sess_a.logits);
        tokens_a.push(tok);
    }
    drop(sess_a);

    // Session B: prefill same prompt, export state.
    let mut sess_b = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_b");
    sess_b.prefill_tokens(&prompt).expect("sess_b prefill");
    let mut state = HandoffState::default();
    sess_b.export_state(&mut state).expect("sess_b export");
    assert_eq!(state.arch, "gemma4");
    assert_eq!(state.pos, prompt.len());
    assert_eq!(state.layers.len(), model.cfg.first_kv_shared_layer());
    assert_eq!(state.logits.len(), model.cfg.vocab_size);

    // Verify Vulkan export -> Hexagon Vhf byte layout -> back reproduces FP16 bit-exactly.
    verify_vulkan_export_through_hexagon_vhf_bytes(&state, &model, 2048);

    // Verify GPU Vhf export matches CPU reference exporter + pack_f16_to_vhf_bytes BIT FOR BIT
    // (including SWA ring wrap from Vulkan cap=640 into Hexagon cap=544!), AND GPU Vhf import
    // produces exact 0.0 logit diff across 16 decode steps!
    assert!(sess_b.supports_vhf_handoff());
    let hex_specs: Vec<Option<VhfLayerSpec>> = (0..model.cfg.first_kv_shared_layer())
        .map(|l| {
            let is_sliding = model.cfg.layer_types[l] == LayerType::Sliding;
            let cap = if is_sliding {
                (model.cfg.sliding_window + 32).min(max_ctx)
            } else {
                max_ctx
            };
            Some(VhfLayerSpec {
                n_kv: model.cfg.num_key_value_heads,
                head_dim: model.cfg.layer_head_dim(l),
                cap,
                sliding: is_sliding,
                format: aegon_core::handoff::KvFormat::F16,
            })
        })
        .collect();
    let mut sess_gpu = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_gpu");
    sess_b
        .export_vhf_with(Some(&hex_specs), &mut |view| {
            assert_eq!(view.arch, "gemma4");
            assert_eq!(view.pos, prompt.len());
            assert_eq!(view.layers.len(), model.cfg.first_kv_shared_layer());
            for (l, (v_ls, c_ls)) in view.layers.iter().zip(state.layers.iter()).enumerate() {
                let VhfLayerRef::Kv {
                    n_kv,
                    head_dim,
                    cap,
                    head_stride_slots,
                    live_slots,
                    sliding,
                    k,
                    v,
                } = *v_ls
                else {
                    panic!("layer {l} not VhfLayerRef::Kv");
                };
                let LayerState::Kv(cpu_kv) = c_ls else { unreachable!() };
                let mut hex_lin = KvLayerF16::new(n_kv, head_dim, cap, sliding);
                copy_kv_remap(cpu_kv, &mut hex_lin, view.pos).expect("remap cpu->hex");
                let mut ref_row = vec![0u8; head_dim * 2];
                for h in 0..n_kv {
                    for s in 0..live_slots {
                        let co = hex_lin.offset(h, s);
                        let vo = (h * head_stride_slots + s) * head_dim * 2;
                        pack_f16_to_vhf_bytes(&hex_lin.k[co..co + head_dim], &mut ref_row);
                        assert_eq!(
                            &k[vo..vo + head_dim * 2],
                            ref_row.as_slice(),
                            "[{label}] GPU Vhf export K bit mismatch l={l} h={h} slot={s}"
                        );
                        pack_f16_to_vhf_bytes(&hex_lin.v[co..co + head_dim], &mut ref_row);
                        assert_eq!(
                            &v[vo..vo + head_dim * 2],
                            ref_row.as_slice(),
                            "[{label}] GPU Vhf export V bit mismatch l={l} h={h} slot={s}"
                        );
                    }
                }
            }
            sess_gpu.import_vhf(view)
        })
        .expect("gpu vhf export+import")
        .expect("gpu vhf path active");
    assert_eq!(sess_gpu.pos, prompt.len());
    assert_eq!(max_abs_diff(&sess_gpu.logits, &a_step0_logits), 0.0);
    let mut tokens_gpu = vec![argmax(&sess_gpu.logits)];
    let mut tok_g = tokens_gpu[0];
    let mut gpu_step1_diff = 0.0f32;
    for step in 1..16 {
        sess_gpu.forward_token(tok_g, true).expect("sess_gpu decode");
        if step == 1 {
            gpu_step1_diff = max_abs_diff(&sess_gpu.logits, &a_step1_logits);
        }
        tok_g = argmax(&sess_gpu.logits);
        tokens_gpu.push(tok_g);
    }
    assert_eq!(gpu_step1_diff, 0.0, "[{label}] GPU Vhf import step1 logit diff != 0: {gpu_step1_diff}");
    assert_eq!(tokens_gpu, tokens_a, "[{label}] GPU Vhf imported tokens diverged");
    drop(sess_gpu);

    // Verify Q8_G32 CPU export_state_q8 / import_state AND GPU Q8 view (different caps + wrapped SWA ring)
    // produce BIT-IDENTICAL live rows and 0.0 next-token logit diff!
    assert!(sess_b.accepts_q8_state());
    let mut state_q8 = HandoffState::default();
    assert!(sess_b.export_state_q8(&mut state_q8).expect("sess_b export_state_q8"));
    assert_eq!(state_q8.pos, prompt.len());
    assert_eq!(state_q8.layers.len(), model.cfg.first_kv_shared_layer());

    // 1) CPU export_state_q8 -> import_state roundtrip
    let mut sess_q8_cpu = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_q8_cpu");
    sess_q8_cpu.import_state(&state_q8).expect("sess_q8_cpu import KvQ8");
    let mut state_q8_re = HandoffState::default();
    assert!(sess_q8_cpu.export_state_q8(&mut state_q8_re).expect("sess_q8_cpu re-export"));
    for (l, (la, lb)) in state_q8.layers.iter().zip(state_q8_re.layers.iter()).enumerate() {
        let (LayerState::KvQ8(ka), LayerState::KvQ8(kb)) = (la, lb) else {
            panic!("layer {l} expected KvQ8");
        };
        let live_start = if ka.sliding { prompt.len().saturating_sub(ka.cap) } else { 0 };
        for h in 0..ka.n_kv {
            for p in live_start..prompt.len() {
                let s = if ka.sliding { p % ka.cap } else { p };
                let qo = (h * ka.cap + s) * ka.head_dim;
                let so = (h * ka.cap + s) * (ka.head_dim / 32);
                assert_eq!(&ka.k[qo..qo + ka.head_dim], &kb.k[qo..qo + ka.head_dim], "[{label}] cpu q8 K l={l} h={h} p={p}");
                assert_eq!(&ka.v[qo..qo + ka.head_dim], &kb.v[qo..qo + ka.head_dim], "[{label}] cpu q8 V l={l} h={h} p={p}");
                assert_eq!(&ka.k_sc[so..so + ka.head_dim / 32], &kb.k_sc[so..so + ka.head_dim / 32], "[{label}] cpu q8 K_sc l={l} h={h} p={p}");
                assert_eq!(&ka.v_sc[so..so + ka.head_dim / 32], &kb.v_sc[so..so + ka.head_dim / 32], "[{label}] cpu q8 V_sc l={l} h={h} p={p}");
            }
        }
    }
    assert_eq!(max_abs_diff(&sess_q8_cpu.logits, &a_step0_logits), 0.0);
    let mut tokens_q8_cpu = vec![argmax(&sess_q8_cpu.logits)];
    let mut tok_q = tokens_q8_cpu[0];
    let mut q8_cpu_step1_diff = 0.0f32;
    for step in 1..16 {
        sess_q8_cpu.forward_token(tok_q, true).expect("sess_q8_cpu decode");
        if step == 1 {
            q8_cpu_step1_diff = max_abs_diff(&sess_q8_cpu.logits, &a_step1_logits);
        }
        tok_q = argmax(&sess_q8_cpu.logits);
        tokens_q8_cpu.push(tok_q);
    }
    assert_eq!(q8_cpu_step1_diff, 0.0, "[{label}] CPU Q8 import step1 logit diff != 0: {q8_cpu_step1_diff}");
    assert_eq!(tokens_q8_cpu, tokens_a, "[{label}] CPU Q8 imported tokens diverged");
    drop(sess_q8_cpu);

    // 2) GPU Q8 view roundtrip with Hexagon SWA cap=544 != Vulkan cap=640 (wrapped ring!)
    let hex_specs_q8: Vec<Option<VhfLayerSpec>> = hex_specs
        .iter()
        .map(|s| s.map(|mut sp| { sp.format = KvFormat::Q8G32; sp }))
        .collect();
    let mut sess_gpu_q8 = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_gpu_q8");
    sess_b
        .export_vhf_with(Some(&hex_specs_q8), &mut |view| {
            assert_eq!(view.arch, "gemma4");
            assert_eq!(view.pos, prompt.len());
            for (l, (v_ls, c_ls)) in view.layers.iter().zip(state_q8.layers.iter()).enumerate() {
                let VhfLayerRef::KvQ8 {
                    n_kv,
                    head_dim,
                    cap,
                    head_stride_slots,
                    live_slots: _,
                    sliding,
                    k,
                    v,
                    k_sc,
                    v_sc,
                } = *v_ls
                else {
                    panic!("layer {l} not VhfLayerRef::KvQ8");
                };
                let LayerState::KvQ8(cpu_kv) = c_ls else { unreachable!() };
                let live_start = if sliding { view.pos.saturating_sub(cap) } else { 0 };
                let k_sc_ref_bytes = unsafe {
                    std::slice::from_raw_parts(cpu_kv.k_sc.as_ptr() as *const u8, cpu_kv.k_sc.len() * 2)
                };
                let v_sc_ref_bytes = unsafe {
                    std::slice::from_raw_parts(cpu_kv.v_sc.as_ptr() as *const u8, cpu_kv.v_sc.len() * 2)
                };
                for h in 0..n_kv {
                    for p in live_start..view.pos {
                        let cs = if cpu_kv.sliding { p % cpu_kv.cap } else { p };
                        let vs = if sliding { p % cap } else { p };
                        let cqo = (h * cpu_kv.cap + cs) * head_dim;
                        let vqo = (h * head_stride_slots + vs) * head_dim;
                        let cso = (h * cpu_kv.cap + cs) * (head_dim / 16);
                        let vso = (h * head_stride_slots + vs) * (head_dim / 16);
                        assert_eq!(&k[vqo..vqo + head_dim], &cpu_kv.k[cqo..cqo + head_dim], "[{label}] GPU Q8 K bit mismatch l={l} h={h} p={p}");
                        assert_eq!(&v[vqo..vqo + head_dim], &cpu_kv.v[cqo..cqo + head_dim], "[{label}] GPU Q8 V bit mismatch l={l} h={h} p={p}");
                        assert_eq!(&k_sc[vso..vso + head_dim / 16], &k_sc_ref_bytes[cso..cso + head_dim / 16], "[{label}] GPU Q8 K_sc bit mismatch l={l} h={h} p={p}");
                        assert_eq!(&v_sc[vso..vso + head_dim / 16], &v_sc_ref_bytes[cso..cso + head_dim / 16], "[{label}] GPU Q8 V_sc bit mismatch l={l} h={h} p={p}");
                    }
                }
            }
            sess_gpu_q8.import_vhf(view)
        })
        .expect("gpu q8 export+import")
        .expect("gpu q8 path active");
    assert_eq!(sess_gpu_q8.pos, prompt.len());
    // Re-export and check live rows within Hexagon's cap are byte-identical!
    let mut state_gpu_q8_re = HandoffState::default();
    assert!(sess_gpu_q8.export_state_q8(&mut state_gpu_q8_re).expect("sess_gpu_q8 re-export"));
    for (l, ((la, lb), sp)) in state_q8.layers.iter().zip(state_gpu_q8_re.layers.iter()).zip(hex_specs_q8.iter()).enumerate() {
        let (LayerState::KvQ8(ka), LayerState::KvQ8(kb)) = (la, lb) else { unreachable!() };
        let spec = sp.unwrap();
        let live_start = if spec.sliding { prompt.len().saturating_sub(spec.cap) } else { 0 };
        for h in 0..ka.n_kv {
            for p in live_start..prompt.len() {
                let s = if ka.sliding { p % ka.cap } else { p };
                let qo = (h * ka.cap + s) * ka.head_dim;
                let so = (h * ka.cap + s) * (ka.head_dim / 32);
                assert_eq!(&ka.k[qo..qo + ka.head_dim], &kb.k[qo..qo + ka.head_dim], "[{label}] GPU Q8 roundtrip K l={l} h={h} p={p}");
                assert_eq!(&ka.v[qo..qo + ka.head_dim], &kb.v[qo..qo + ka.head_dim], "[{label}] GPU Q8 roundtrip V l={l} h={h} p={p}");
                assert_eq!(&ka.k_sc[so..so + ka.head_dim / 32], &kb.k_sc[so..so + ka.head_dim / 32], "[{label}] GPU Q8 roundtrip K_sc l={l} h={h} p={p}");
                assert_eq!(&ka.v_sc[so..so + ka.head_dim / 32], &kb.v_sc[so..so + ka.head_dim / 32], "[{label}] GPU Q8 roundtrip V_sc l={l} h={h} p={p}");
            }
        }
    }
    assert_eq!(max_abs_diff(&sess_gpu_q8.logits, &a_step0_logits), 0.0);
    let mut tokens_gpu_q8 = vec![argmax(&sess_gpu_q8.logits)];
    let mut tok_gq = tokens_gpu_q8[0];
    let mut gpu_q8_step1_diff = 0.0f32;
    for step in 1..16 {
        sess_gpu_q8.forward_token(tok_gq, true).expect("sess_gpu_q8 decode");
        if step == 1 {
            gpu_q8_step1_diff = max_abs_diff(&sess_gpu_q8.logits, &a_step1_logits);
        }
        tok_gq = argmax(&sess_gpu_q8.logits);
        tokens_gpu_q8.push(tok_gq);
    }
    assert_eq!(gpu_q8_step1_diff, 0.0, "[{label}] GPU Q8 import step1 logit diff != 0: {gpu_q8_step1_diff}");
    assert_eq!(tokens_gpu_q8, tokens_a, "[{label}] GPU Q8 imported tokens diverged");
    drop(sess_gpu_q8);

    // 3) GPU Q8 view roundtrip with EQUAL caps (Vulkan's own vhf_layer_specs() == KvFormat::Q8G32)
    let mut sess_gpu_eq = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_gpu_eq");
    let eq_specs = sess_gpu_eq.vhf_layer_specs().expect("vk vhf_layer_specs");
    assert!(eq_specs.iter().all(|s| s.unwrap().format == KvFormat::Q8G32));
    sess_b
        .export_vhf_with(Some(&eq_specs), &mut |view| sess_gpu_eq.import_vhf(view))
        .expect("gpu q8 eq cap")
        .expect("gpu q8 eq cap active");
    sess_gpu_eq.forward_token(tokens_a[0], true).expect("sess_gpu_eq step1");
    assert_eq!(max_abs_diff(&sess_gpu_eq.logits, &a_step1_logits), 0.0);
    drop(sess_gpu_eq);

    // Fresh Session C: import state, greedy-decode 16 tokens.
    let mut sess_c = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_c");
    sess_c.import_state(&state).expect("sess_c import");
    assert_eq!(sess_c.pos, prompt.len());
    let step0_diff = max_abs_diff(&sess_c.logits, &a_step0_logits);

    let mut tokens_c = Vec::with_capacity(16);
    let mut tok_c = argmax(&sess_c.logits);
    tokens_c.push(tok_c);
    let mut c_step1_logits = Vec::new();
    for step in 1..16 {
        sess_c.forward_token(tok_c, true).expect("sess_c decode");
        if step == 1 {
            c_step1_logits = sess_c.logits.clone();
        }
        tok_c = argmax(&sess_c.logits);
        tokens_c.push(tok_c);
    }

    let step1_diff = max_abs_diff(&c_step1_logits, &a_step1_logits);
    let step1_argmax_match = argmax(&c_step1_logits) == argmax(&a_step1_logits);
    eprintln!(
        "[{label} handoff @ pos={}] step0_logits_max_diff={step0_diff:.3e} step1_logits_max_diff={step1_diff:.3e} step1_argmax_match={step1_argmax_match} tokens_match={}",
        prompt.len(),
        tokens_c == tokens_a,
    );
    assert_eq!(tokens_c, tokens_a, "{label}: imported session greedy tokens diverged: C={tokens_c:?} vs A={tokens_a:?}");
    assert!(step1_argmax_match, "{label}: step-1 argmax mismatch");
    assert!(
        step1_diff < 5e-3,
        "{label}: step-1 logits max_abs_diff exceeded 5e-3: {step1_diff}"
    );
    drop(sess_c);

    // Optional CPU cross-backend verification: import Vulkan's HandoffState into Gemma4CpuSession.
    if test_cpu {
        let cpu_ws = WeightSource::open(Path::new(model_path)).expect("open cpu weights");
        let cpu_model = Arc::new(Gemma4CpuModel::load(cpu_ws).expect("load cpu model"));
        let mut cpu_sess = Gemma4CpuSession::new(cpu_model, max_ctx, 0);
        cpu_sess.import_state(&state).expect("cpu import");
        assert_eq!(cpu_sess.pos, prompt.len());
        let mut cpu_tokens = Vec::with_capacity(4);
        let mut ct = argmax(&cpu_sess.logits);
        cpu_tokens.push(ct);
        let mut cpu_step1_logits = Vec::new();
        for step in 1..4 {
            cpu_sess.forward_token(ct, true).expect("cpu decode");
            if step == 1 {
                cpu_step1_logits = cpu_sess.logits.clone();
            }
            ct = argmax(&cpu_sess.logits);
            cpu_tokens.push(ct);
        }
        let cpu_step1_diff = max_abs_diff(&cpu_step1_logits, &a_step1_logits);
        eprintln!(
            "[{label} vk->cpu @ pos={}] cpu_tokens={cpu_tokens:?} vk_tokens={:?} step1_logits_max_diff={cpu_step1_diff:.3e}",
            prompt.len(),
            &tokens_a[..4],
        );
        assert_eq!(cpu_tokens, tokens_a[..4], "{label}: CPU decode after Vulkan import diverged");
    }

    // Measure 2K-position Vulkan export & import timings (warm, reusing staging + HandoffState).
    let extra = build_prompt_tokens(&model, max_ctx - sess_b.pos);
    sess_b.prefill_tokens(&extra).expect("sess_b prefill to 2048");
    assert_eq!(sess_b.pos, max_ctx);

    let mut st_2k = HandoffState::default();
    // Cold/warmup pass (allocates staging & HandoffState Vecs)
    sess_b.export_state(&mut st_2k).expect("warmup 2k export");
    let mut sess_d = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess_d");
    sess_d.import_state(&st_2k).expect("warmup 2k import");

    // Warm passes (steady-state multi-turn cost, zero allocs; report median of 3)
    let mut exp_runs = [0.0f64; 3];
    let mut imp_runs = [0.0f64; 3];
    let mut cpu_exp_ph = HandoffPhaseTimings::default();
    let mut cpu_imp_ph = HandoffPhaseTimings::default();
    for i in 0..3 {
        let t_exp = Instant::now();
        sess_b.export_state(&mut st_2k).expect("timed 2k export");
        exp_runs[i] = t_exp.elapsed().as_secs_f64() * 1e3;
        if i == 1 {
            cpu_exp_ph = sess_b.last_handoff_phases();
        }

        let t_imp = Instant::now();
        sess_d.import_state(&st_2k).expect("timed 2k import");
        imp_runs[i] = t_imp.elapsed().as_secs_f64() * 1e3;
        if i == 1 {
            cpu_imp_ph = sess_d.last_handoff_phases();
        }
    }
    exp_runs.sort_by(|a, b| a.total_cmp(b));
    imp_runs.sort_by(|a, b| a.total_cmp(b));
    let exp_ms = exp_runs[1];
    let imp_ms = imp_runs[1];

    // Warm GPU Vhf direct path (Vulkan -> Hexagon-shaped staging -> Vulkan, median of 3)
    let mut gpu_exp_runs = [0.0f64; 3];
    let mut gpu_imp_runs = [0.0f64; 3];
    let mut gpu_exp_ph = HandoffPhaseTimings::default();
    let mut gpu_imp_ph = HandoffPhaseTimings::default();
    // Cold warmup pass
    sess_b
        .export_vhf_with(Some(&hex_specs), &mut |view| sess_d.import_vhf(view))
        .expect("warmup gpu 2k")
        .expect("gpu active");
    for i in 0..3 {
        let mut exp_only = 0.0f64;
        let mut imp_only = 0.0f64;
        let t0 = Instant::now();
        let (comb, _) = sess_b
            .export_vhf_with(Some(&hex_specs), &mut |view| {
                exp_only = t0.elapsed().as_secs_f64() * 1e3;
                let t_i = Instant::now();
                let ph = sess_d.import_vhf(view)?;
                imp_only = t_i.elapsed().as_secs_f64() * 1e3;
                Ok(ph)
            })
            .expect("timed gpu 2k")
            .expect("gpu active");
        gpu_exp_runs[i] = exp_only;
        gpu_imp_runs[i] = imp_only;
        if i == 1 {
            gpu_imp_ph = sess_d.last_handoff_phases();
            gpu_exp_ph = HandoffPhaseTimings {
                gpu_ms: (comb.gpu_ms - gpu_imp_ph.gpu_ms).max(0.0),
                memcpy_ms: (comb.memcpy_ms - gpu_imp_ph.memcpy_ms).max(0.0),
                sync_ms: (comb.sync_ms - gpu_imp_ph.sync_ms).max(0.0),
                used_gpu: true,
            };
        }
    }
    gpu_exp_runs.sort_by(|a, b| a.total_cmp(b));
    gpu_imp_runs.sort_by(|a, b| a.total_cmp(b));

    // Warm GPU Q8 direct path (Vulkan -> Hexagon-shaped Q8 staging -> Vulkan, median of 3)
    let mut gpu_q8_exp_runs = [0.0f64; 3];
    let mut gpu_q8_imp_runs = [0.0f64; 3];
    let mut gpu_q8_exp_ph = HandoffPhaseTimings::default();
    let mut gpu_q8_imp_ph = HandoffPhaseTimings::default();
    let (_, gpu_q8_live_bytes) = sess_b
        .export_vhf_with(Some(&hex_specs_q8), &mut |view| sess_d.import_vhf(view))
        .expect("warmup gpu q8 2k")
        .expect("gpu q8 active");
    for i in 0..3 {
        let mut exp_only = 0.0f64;
        let mut imp_only = 0.0f64;
        let t0 = Instant::now();
        let (comb, _) = sess_b
            .export_vhf_with(Some(&hex_specs_q8), &mut |view| {
                exp_only = t0.elapsed().as_secs_f64() * 1e3;
                let t_i = Instant::now();
                let ph = sess_d.import_vhf(view)?;
                imp_only = t_i.elapsed().as_secs_f64() * 1e3;
                Ok(ph)
            })
            .expect("timed gpu q8 2k")
            .expect("gpu q8 active");
        gpu_q8_exp_runs[i] = exp_only;
        gpu_q8_imp_runs[i] = imp_only;
        if i == 1 {
            gpu_q8_imp_ph = sess_d.last_handoff_phases();
            gpu_q8_exp_ph = HandoffPhaseTimings {
                gpu_ms: (comb.gpu_ms - gpu_q8_imp_ph.gpu_ms).max(0.0),
                memcpy_ms: (comb.memcpy_ms - gpu_q8_imp_ph.memcpy_ms).max(0.0),
                sync_ms: (comb.sync_ms - gpu_q8_imp_ph.sync_ms).max(0.0),
                used_gpu: true,
            };
        }
    }
    gpu_q8_exp_runs.sort_by(|a, b| a.total_cmp(b));
    gpu_q8_imp_runs.sort_by(|a, b| a.total_cmp(b));

    // Warm CPU Q8 path (export_state_q8 + import_state, median of 3)
    let mut st_2k_q8 = HandoffState::default();
    sess_b.export_state_q8(&mut st_2k_q8).expect("warmup 2k q8 export");
    sess_d.import_state(&st_2k_q8).expect("warmup 2k q8 import");
    let mut cpu_q8_exp_runs = [0.0f64; 3];
    let mut cpu_q8_imp_runs = [0.0f64; 3];
    for i in 0..3 {
        let t0 = Instant::now();
        sess_b.export_state_q8(&mut st_2k_q8).expect("timed 2k q8 export");
        cpu_q8_exp_runs[i] = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        sess_d.import_state(&st_2k_q8).expect("timed 2k q8 import");
        cpu_q8_imp_runs[i] = t1.elapsed().as_secs_f64() * 1e3;
    }
    cpu_q8_exp_runs.sort_by(|a, b| a.total_cmp(b));
    cpu_q8_imp_runs.sort_by(|a, b| a.total_cmp(b));

    let payload_bytes = st_2k.payload_bytes();
    let payload_q8_bytes = st_2k_q8.payload_bytes();
    let live_f16_bytes: usize = st_2k
        .layers
        .iter()
        .map(|ls| match ls {
            LayerState::Kv(kv) => {
                let live = kv.live_range(st_2k.pos).len();
                2 * kv.n_kv * live * kv.head_dim * 2
            }
            _ => 0,
        })
        .sum();
    let q8_bytes: usize = st_2k
        .layers
        .iter()
        .map(|ls| match ls {
            LayerState::Kv(kv) => {
                let live = kv.live_range(st_2k.pos).len();
                let kv_dim = kv.n_kv * kv.head_dim;
                2 * live * (kv_dim / 4 + kv_dim / 64) * 4
            }
            _ => 0,
        })
        .sum();

    eprintln!(
        "[{label} 2K timing @ pos={max_ctx}] FP16: CPU export={exp_ms:.2}ms (gpu={:.2}, conv={:.2}, sync={:.2}) import={imp_ms:.2}ms (gpu={:.2}, conv={:.2}, sync={:.2}) | GPU-Vhf export={:.2}ms (gpu={:.2}, sync={:.2}) import={:.2}ms (gpu={:.2}, memcpy={:.2}, sync={:.2}) | payload={:.2}MiB (live_f16={:.2}MiB)\n[{label} 2K timing @ pos={max_ctx}] Q8  : CPU export={:.2}ms import={:.2}ms | GPU-Q8 export={:.2}ms (gpu={:.2}, sync={:.2}) import={:.2}ms (gpu={:.2}, memcpy={:.2}, sync={:.2}) | payload_q8={:.2}MiB (gpu_q8_view={:.2}MiB, raw_q8={:.2}MiB)",
        cpu_exp_ph.gpu_ms,
        cpu_exp_ph.memcpy_ms,
        cpu_exp_ph.sync_ms,
        cpu_imp_ph.gpu_ms,
        cpu_imp_ph.memcpy_ms,
        cpu_imp_ph.sync_ms,
        gpu_exp_runs[1],
        gpu_exp_ph.gpu_ms,
        gpu_exp_ph.sync_ms,
        gpu_imp_runs[1],
        gpu_imp_ph.gpu_ms,
        gpu_imp_ph.memcpy_ms,
        gpu_imp_ph.sync_ms,
        payload_bytes as f64 / (1024.0 * 1024.0),
        live_f16_bytes as f64 / (1024.0 * 1024.0),
        cpu_q8_exp_runs[1],
        cpu_q8_imp_runs[1],
        gpu_q8_exp_runs[1],
        gpu_q8_exp_ph.gpu_ms,
        gpu_q8_exp_ph.sync_ms,
        gpu_q8_imp_runs[1],
        gpu_q8_imp_ph.gpu_ms,
        gpu_q8_imp_ph.memcpy_ms,
        gpu_q8_imp_ph.sync_ms,
        payload_q8_bytes as f64 / (1024.0 * 1024.0),
        gpu_q8_live_bytes as f64 / (1024.0 * 1024.0),
        q8_bytes as f64 / (1024.0 * 1024.0),
    );
}

#[test]
fn gemma4_e2b_vulkan_handoff_roundtrip_and_cpu() {
    run_gpu_handoff_suite(E2B_MODEL_PATH, "Gemma4-E2B", true);
}

#[test]
fn gemma4_e4b_vulkan_handoff_and_2k_timing() {
    run_gpu_handoff_suite(E4B_MODEL_PATH, "Gemma4-E4B", false);
}

#[test]
fn gemma4_vulkan_import_validation() {
    if !Path::new(E2B_MODEL_PATH).exists() {
        eprintln!("[skip] validation: model not found at {E2B_MODEL_PATH}");
        return;
    }
    if VkContext::new().is_err() {
        eprintln!("[skip] validation: no Vulkan device available");
        return;
    }
    let max_ctx = 256usize;
    let ws = WeightSource::open(Path::new(E2B_MODEL_PATH)).expect("open E2B");
    let model = Arc::new(Gemma4VulkanModel::load(ws, max_ctx).expect("load E2B"));
    let mut sess = Gemma4VulkanSession::new(Arc::clone(&model), max_ctx, 0).expect("sess");
    sess.forward_token(model.cfg.bos_token_id, true).expect("forward bos");
    let orig_pos = sess.pos;
    let orig_logits = sess.logits.clone();

    let mut valid = HandoffState::default();
    sess.export_state(&mut valid).expect("export");

    // Wrong arch
    let mut bad = valid.clone();
    bad.arch = "qwen35".into();
    assert!(sess.import_state(&bad).is_err());
    assert_eq!(sess.pos, orig_pos);
    assert_eq!(sess.logits, orig_logits);

    // pos > max_ctx
    let mut bad = valid.clone();
    bad.pos = max_ctx + 1;
    assert!(sess.import_state(&bad).is_err());
    assert_eq!(sess.pos, orig_pos);

    // Wrong layer count (e.g. adding KV-shared layer)
    let mut bad = valid.clone();
    bad.layers.push(LayerState::None);
    assert!(sess.import_state(&bad).is_err());
    assert_eq!(sess.pos, orig_pos);

    // Wrong logits length
    let mut bad = valid.clone();
    bad.logits.pop();
    assert!(sess.import_state(&bad).is_err());
    assert_eq!(sess.pos, orig_pos);
    assert_eq!(sess.logits, orig_logits);

    // GPU import_vhf validation errors must also leave destination session completely unchanged!
    let bad_arch_view = VhfTransferView {
        arch: "qwen35",
        pos: orig_pos,
        rope_delta: 0,
        layers: &[],
        logits: &orig_logits,
    };
    assert!(sess.import_vhf(&bad_arch_view).is_err());
    assert_eq!(sess.pos, orig_pos);
    assert_eq!(sess.logits, orig_logits);

    let bad_pos_view = VhfTransferView {
        arch: "gemma4",
        pos: max_ctx + 1,
        rope_delta: 0,
        layers: &[],
        logits: &orig_logits,
    };
    assert!(sess.import_vhf(&bad_pos_view).is_err());
    assert_eq!(sess.pos, orig_pos);
    assert_eq!(sess.logits, orig_logits);

    // Mixed KV formats in dst_specs (export_vhf_with) must error!
    let mut mixed_specs = sess.vhf_layer_specs().expect("vk specs");
    if mixed_specs.len() >= 2 {
        mixed_specs[0].as_mut().unwrap().format = KvFormat::F16;
        mixed_specs[1].as_mut().unwrap().format = KvFormat::Q8G32;
        assert!(
            sess.export_vhf_with(Some(&mixed_specs), &mut |_| Ok(Some(HandoffPhaseTimings::default())))
                .is_err(),
            "mixed dst_specs formats must error"
        );
    }

    // Mixed Kv + KvQ8 in HandoffState (import_state) must error and leave session unchanged!
    let mut valid_q8 = HandoffState::default();
    assert!(sess.export_state_q8(&mut valid_q8).expect("export_state_q8"));
    if valid.layers.len() >= 2 {
        let mut mixed_st = valid.clone();
        mixed_st.layers[1] = valid_q8.layers[1].clone();
        assert!(sess.import_state(&mixed_st).is_err(), "mixed Kv/KvQ8 import_state must error");
        assert_eq!(sess.pos, orig_pos);
        assert_eq!(sess.logits, orig_logits);
    }
}
