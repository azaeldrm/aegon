use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::Qwen35Config;
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::handoff::{
    HandoffPhaseTimings, HandoffState, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState,
    VhfLayerRef, VhfTransferView, copy_kv_remap, f16_head_major_to_q8g32, f32_to_f16_fast,
    pack_f16_to_vhf_bytes, q8g32_to_f16_head_major,
};
use aegon_core::quant::f16_to_f32;
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};

const QWEN35_2B_PATH: &str = "/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf";
const QWEN35_4B_PATH: &str = "/srv/code/aegon/.local/models/unsloth/Qwen3.5-4B-Q4_K_M.gguf";

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

/// Mirror of Hexagon's exact `state_ptr` rpcmem byte layout (`aegon_hexagon::qwen35_dsp`):
/// 128B-aligned tensors, HVX zero-shuffle `Vhf` 64-element lane interleave for K/V FP16 head-major,
/// linear f32 for DeltaNet `conv` (oldest-first) and `s` (`[n_vh][d_k][d_v]`).
/// (The production Hexagon implementation itself is directly unit-tested in
/// `crates/aegon-hexagon/tests/qwen35_handoff.rs`.)
fn hexagon_byte_layout_roundtrip(
    cfg: &Qwen35Config,
    hex_cap: usize,
    src: &HandoffState,
) -> HandoffState {
    assert_eq!(src.arch, "qwen35");
    assert!(src.pos <= hex_cap);
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let kv_dim = n_kv * hd;
    let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
    let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
    let kv_bytes = n_kv * hex_cap * hd * 2;
    let conv_bytes = conv_len * 4;
    let s_bytes = s_len * 4;

    let mut cur = 0u64;
    let mut offs = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        if cfg.is_full_attention(l) {
            cur = align_up(cur, DATA_ALIGN);
            let k_off = cur as usize;
            cur += (hex_cap * kv_dim * 2) as u64;
            cur = align_up(cur, DATA_ALIGN);
            let v_off = cur as usize;
            cur += (hex_cap * kv_dim * 2) as u64;
            offs.push((true, k_off, v_off));
        } else {
            cur = align_up(cur, DATA_ALIGN);
            let c_off = cur as usize;
            cur += conv_bytes as u64;
            cur = align_up(cur, DATA_ALIGN);
            let s_off = cur as usize;
            cur += s_bytes as u64;
            offs.push((false, c_off, s_off));
        }
    }
    let total = align_up(cur, 4096) as usize;
    let mut buf = vec![0u8; total];

    let pack_vhf_row = |lin: &[u16], dst: &mut [u8]| {
        for (l64, d128) in lin.chunks_exact(64).zip(dst.chunks_exact_mut(128)) {
            for j in 0..32 {
                let e = l64[j].to_le_bytes();
                let o = l64[32 + j].to_le_bytes();
                d128[j * 4] = e[0];
                d128[j * 4 + 1] = e[1];
                d128[j * 4 + 2] = o[0];
                d128[j * 4 + 3] = o[1];
            }
        }
    };
    let unpack_vhf_row = |src_b: &[u8], lin: &mut [u16]| {
        for (s128, l64) in src_b.chunks_exact(128).zip(lin.chunks_exact_mut(64)) {
            for j in 0..32 {
                l64[j] = u16::from_le_bytes([s128[j * 4], s128[j * 4 + 1]]);
                l64[32 + j] = u16::from_le_bytes([s128[j * 4 + 2], s128[j * 4 + 3]]);
            }
        }
    };

    // Write into Hexagon byte buffer
    let row_b = hd * 2;
    for ((is_full, off0, off1), ls) in offs.iter().zip(src.layers.iter()) {
        if *is_full {
            let LayerState::Kv(kv) = ls else { panic!("expected Kv") };
            for h in 0..n_kv {
                for p in 0..src.pos {
                    let so = kv.offset(h, p);
                    let db = (h * hex_cap + p) * row_b;
                    pack_vhf_row(&kv.k[so..so + hd], &mut buf[*off0 + db..*off0 + db + row_b]);
                    pack_vhf_row(&kv.v[so..so + hd], &mut buf[*off1 + db..*off1 + db + row_b]);
                }
            }
        } else {
            let LayerState::Recurrent(r) = ls else { panic!("expected Recurrent") };
            for (i, &x) in r.conv.iter().enumerate() {
                buf[*off0 + i * 4..*off0 + (i + 1) * 4].copy_from_slice(&x.to_le_bytes());
            }
            for (i, &x) in r.s.iter().enumerate() {
                buf[*off1 + i * 4..*off1 + (i + 1) * 4].copy_from_slice(&x.to_le_bytes());
            }
        }
    }

    // Read back from Hexagon byte buffer into HandoffState (cap = hex_cap)
    let mut out_layers = Vec::with_capacity(cfg.num_hidden_layers);
    for &(is_full, off0, off1) in &offs {
        if is_full {
            let mut kv = KvLayerF16::new(n_kv, hd, hex_cap, false);
            assert!(off0 + kv_bytes <= buf.len() && off1 + kv_bytes <= buf.len());
            for h in 0..n_kv {
                for p in 0..src.pos {
                    let sb = (h * hex_cap + p) * row_b;
                    let doff = kv.offset(h, p);
                    unpack_vhf_row(&buf[off0 + sb..off0 + sb + row_b], &mut kv.k[doff..doff + hd]);
                    unpack_vhf_row(&buf[off1 + sb..off1 + sb + row_b], &mut kv.v[doff..doff + hd]);
                }
            }
            out_layers.push(LayerState::Kv(kv));
        } else {
            let mut conv = vec![0.0f32; conv_len];
            let mut s = vec![0.0f32; s_len];
            for i in 0..conv_len {
                conv[i] = f32::from_le_bytes(buf[off0 + i * 4..off0 + (i + 1) * 4].try_into().unwrap());
            }
            for i in 0..s_len {
                s[i] = f32::from_le_bytes(buf[off1 + i * 4..off1 + (i + 1) * 4].try_into().unwrap());
            }
            out_layers.push(LayerState::Recurrent(RecurrentLayerState { conv, s }));
        }
    }
    HandoffState {
        arch: src.arch.clone(),
        pos: src.pos,
        rope_delta: src.rope_delta,
        layers: out_layers,
        logits: src.logits.clone(),
    }
}

fn assert_handoff_live_bit_exact(a: &HandoffState, b: &HandoffState) {
    assert_eq!(a.arch, b.arch);
    assert_eq!(a.pos, b.pos);
    assert_eq!(a.layers.len(), b.layers.len());
    assert_eq!(a.logits.len(), b.logits.len());
    for (x, y) in a.logits.iter().zip(b.logits.iter()) {
        assert_eq!(x.to_bits(), y.to_bits(), "logits bit mismatch");
    }
    for (l, (la, lb)) in a.layers.iter().zip(b.layers.iter()).enumerate() {
        match (la, lb) {
            (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                assert_eq!(ka.n_kv, kb.n_kv);
                assert_eq!(ka.head_dim, kb.head_dim);
                assert_eq!(ka.sliding, kb.sliding);
                for h in 0..ka.n_kv {
                    for p in 0..a.pos {
                        let oa = ka.offset(h, p);
                        let ob = kb.offset(h, p);
                        assert_eq!(&ka.k[oa..oa + ka.head_dim], &kb.k[ob..ob + kb.head_dim], "K l={l} h={h} p={p}");
                        assert_eq!(&ka.v[oa..oa + ka.head_dim], &kb.v[ob..ob + kb.head_dim], "V l={l} h={h} p={p}");
                    }
                }
            }
            (LayerState::Recurrent(ra), LayerState::Recurrent(rb)) => {
                assert_eq!(ra.conv.len(), rb.conv.len());
                assert_eq!(ra.s.len(), rb.s.len());
                for (i, (x, y)) in ra.conv.iter().zip(rb.conv.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "DeltaNet conv mismatch l={l} i={i}");
                }
                for (i, (x, y)) in ra.s.iter().zip(rb.s.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "DeltaNet S mismatch l={l} i={i}");
                }
            }
            _ => panic!("layer variant mismatch at layer {l}"),
        }
    }
}

#[test]
fn qwen35_vk_q8g32_layout_and_cap_8192_vs_2048() {
    let n_kv = 2usize;
    let hd = 256usize;
    let vk_cap = 8192usize;
    let hex_cap = 2048usize;
    let pos = 305usize;
    let kv_dim = n_kv * hd;
    let kv_q8_words = vk_cap * (kv_dim / 4);
    let kv_sc_words = vk_cap * (kv_dim / 64);

    let mut rng = Lcg(99);
    let mut hex_kv = KvLayerF16::new(n_kv, hd, hex_cap, false);
    for h in 0..n_kv {
        for p in 0..pos {
            let o = hex_kv.offset(h, p);
            for d in 0..hd {
                hex_kv.k[o + d] = f32_to_f16_fast(rng.f32() * 3.0);
                hex_kv.v[o + d] = f32_to_f16_fast(rng.f32() * 3.0);
            }
        }
    }

    // Pack into Vulkan single-buffer layout [K_q8 | K_sc | V_q8 | V_sc] at cap=8192
    let mut kv_buf = vec![0u32; 2 * (kv_q8_words + kv_sc_words)];
    let (k_q8, r1) = kv_buf.split_at_mut(kv_q8_words);
    let (k_sc, r2) = r1.split_at_mut(kv_sc_words);
    let (v_q8, v_sc) = r2.split_at_mut(kv_q8_words);
    f16_head_major_to_q8g32(&hex_kv.k, n_kv, hd, hex_cap, false, vk_cap, false, 0..pos, k_q8, k_sc);
    f16_head_major_to_q8g32(&hex_kv.v, n_kv, hd, hex_cap, false, vk_cap, false, 0..pos, v_q8, v_sc);

    // Export from Vulkan cap=8192 -> canonical cap=8192 -> copy_kv_remap to Hexagon cap=2048
    let mut vk_exported = KvLayerF16::new(n_kv, hd, vk_cap, false);
    q8g32_to_f16_head_major(k_q8, k_sc, n_kv, hd, vk_cap, false, vk_cap, false, 0..pos, &mut vk_exported.k);
    q8g32_to_f16_head_major(v_q8, v_sc, n_kv, hd, vk_cap, false, vk_cap, false, 0..pos, &mut vk_exported.v);

    let mut hex_back = KvLayerF16::new(n_kv, hd, hex_cap, false);
    copy_kv_remap(&vk_exported, &mut hex_back, pos).unwrap();

    for h in 0..n_kv {
        for p in 0..pos {
            let o = hex_kv.offset(h, p);
            for g in 0..(hd / 32) {
                let amax_k = (0..32)
                    .map(|i| f16_to_f32(hex_kv.k[o + g * 32 + i]).abs())
                    .fold(0.0f32, f32::max);
                let amax_v = (0..32)
                    .map(|i| f16_to_f32(hex_kv.v[o + g * 32 + i]).abs())
                    .fold(0.0f32, f32::max);
                for i in 0..32 {
                    let dk = (f16_to_f32(hex_kv.k[o + g * 32 + i]) - f16_to_f32(hex_back.k[o + g * 32 + i])).abs();
                    let dv = (f16_to_f32(hex_kv.v[o + g * 32 + i]) - f16_to_f32(hex_back.v[o + g * 32 + i])).abs();
                    assert!(dk <= amax_k / 127.0 * 0.52 + 2e-3, "K err {dk} h={h} p={p}");
                    assert!(dv <= amax_v / 127.0 * 0.52 + 2e-3, "V err {dv} h={h} p={p}");
                }
            }
        }
    }
}

fn build_300_token_prompt(model: &Qwen35VulkanModel) -> Vec<u32> {
    let base = concat!(
        "In heterogeneous mobile inference on Snapdragon SoCs, splitting prefill and decode ",
        "across compute accelerators yields dramatic latency and efficiency improvements. ",
        "During prompt processing, the Adreno GPU executes high-throughput matrix multiplications ",
        "using packed integer dot products across batched tokens, while during autoregressive token ",
        "generation, the Hexagon v75 NPU streams quantized weights directly through its HVX vector ",
        "units and tightly coupled memory at sustained LPDDR5X bandwidth. ",
        "For hybrid sequence models like Qwen3.5 that interleave three Gated DeltaNet linear ",
        "recurrent layers with one full grouped-query attention layer, transferring session state ",
        "cleanly requires moving both the causal depthwise convolution histories, the per-head ",
        "recurrent state matrices, and the full-attention key-value caches without numerical drift. ",
        "Question: summarize the two-phase heterogeneous execution strategy and explain why ",
        "preserving exact recurrent state alongside quantized attention caches is critical.\nAnswer:"
    );
    let mut text = String::new();
    let mut toks = Vec::new();
    while toks.len() < 280 {
        text.push_str(base);
        text.push('\n');
        toks = model.tokenizer.encode(&text, true);
    }
    toks.truncate(300);
    toks
}

#[test]
fn qwen35_2b_vulkan_handoff_gpu_roundtrip_and_cpu_parity() {
    let model_path = Path::new(QWEN35_2B_PATH);
    if !model_path.exists() {
        eprintln!("[skip] model absent: {}", model_path.display());
        return;
    }

    let weights = WeightSource::open(model_path).expect("open Qwen3.5-2B GGUF");
    let model = match Qwen35VulkanModel::load(weights, 8192) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[skip] Vulkan device unavailable: {e}");
            return;
        }
    };

    let prompt = build_300_token_prompt(&model);
    assert!(
        prompt.len() >= 250 && prompt.len() <= 350,
        "unexpected prompt len {}",
        prompt.len()
    );

    // Session A: reference prefill + 16 greedy decode steps
    let mut sess_a = Qwen35VulkanSession::new(Arc::clone(&model), 8192).unwrap();
    sess_a.prefill_tokens(&prompt).unwrap();
    let tok0_a = argmax(&sess_a.logits) as u32;
    let a_prefill_logits = sess_a.logits.clone();
    let mut a_tokens = Vec::with_capacity(16);
    let mut a_step1_logits = Vec::new();
    let mut cur = tok0_a;
    for step in 0..16 {
        sess_a.forward_token(cur, true).unwrap();
        if step == 0 {
            a_step1_logits = sess_a.logits.clone();
        }
        cur = argmax(&sess_a.logits) as u32;
        a_tokens.push(cur);
    }

    // Session B: identical prefill at cap=8192 -> export_state
    let mut sess_b = Qwen35VulkanSession::new(Arc::clone(&model), 8192).unwrap();
    sess_b.prefill_tokens(&prompt).unwrap();
    let mut exported = HandoffState::default();
    sess_b.export_state(&mut exported).unwrap();
    assert_eq!(exported.arch, "qwen35");
    assert_eq!(exported.pos, prompt.len());
    assert_eq!(exported.layers.len(), model.cfg.num_hidden_layers);
    assert_eq!(exported.logits.len(), model.cfg.vocab_size);

    // Hexagon byte-layout roundtrip of the exported state (cap 8192 -> Hexagon 2048 -> back)
    let hex_roundtripped = hexagon_byte_layout_roundtrip(&model.cfg, 2048, &exported);
    assert_handoff_live_bit_exact(&exported, &hex_roundtripped);

    // Verify GPU Vhf export matches CPU reference exporter + pack_f16_to_vhf_bytes BIT FOR BIT
    // and GPU Vhf import into cap=2048 produces exact 0.0 logit diff across 16 decode steps!
    assert!(sess_b.supports_vhf_handoff());
    let mut sess_gpu = Qwen35VulkanSession::new(Arc::clone(&model), 2048).unwrap();
    let dst_specs = sess_gpu.vhf_layer_specs();
    sess_b
        .export_vhf_with(dst_specs.as_deref(), &mut |view| {
            assert_eq!(view.arch, "qwen35");
            assert_eq!(view.pos, prompt.len());
            assert_eq!(view.layers.len(), model.cfg.num_hidden_layers);
            for (l, (vl, cl)) in view.layers.iter().zip(exported.layers.iter()).enumerate() {
                match (vl, cl) {
                    (
                        VhfLayerRef::Kv {
                            n_kv,
                            head_dim,
                            head_stride_slots,
                            live_slots,
                            k,
                            v,
                            ..
                        },
                        LayerState::Kv(ckv),
                    ) => {
                        assert_eq!(*live_slots, view.pos);
                        let mut ref_row = vec![0u8; head_dim * 2];
                        for h in 0..*n_kv {
                            for p in 0..view.pos {
                                let co = ckv.offset(h, p);
                                let vo = (h * head_stride_slots + p) * head_dim * 2;
                                pack_f16_to_vhf_bytes(&ckv.k[co..co + head_dim], &mut ref_row);
                                assert_eq!(&k[vo..vo + head_dim * 2], ref_row.as_slice(), "GPU Vhf K mismatch l={l} h={h} p={p}");
                                pack_f16_to_vhf_bytes(&ckv.v[co..co + head_dim], &mut ref_row);
                                assert_eq!(&v[vo..vo + head_dim * 2], ref_row.as_slice(), "GPU Vhf V mismatch l={l} h={h} p={p}");
                            }
                        }
                    }
                    (
                        VhfLayerRef::Recurrent { conv_bytes, s_bytes },
                        LayerState::Recurrent(cr),
                    ) => {
                        let ref_cb = unsafe { std::slice::from_raw_parts(cr.conv.as_ptr() as *const u8, cr.conv.len() * 4) };
                        let ref_sb = unsafe { std::slice::from_raw_parts(cr.s.as_ptr() as *const u8, cr.s.len() * 4) };
                        assert_eq!(*conv_bytes, ref_cb, "GPU Vhf DeltaNet conv mismatch l={l}");
                        assert_eq!(*s_bytes, ref_sb, "GPU Vhf DeltaNet S mismatch l={l}");
                    }
                    _ => panic!("layer variant mismatch at {l}"),
                }
            }
            sess_gpu.import_vhf(view)
        })
        .expect("qwen35 gpu vhf export+import")
        .expect("qwen35 gpu vhf active");

    assert_eq!(sess_gpu.pos, prompt.len());
    assert_eq!(max_abs_diff(&a_prefill_logits, &sess_gpu.logits), 0.0);
    // Bad import_vhf leaves sess_gpu completely unchanged
    let bad_view = VhfTransferView {
        arch: "gemma4",
        pos: prompt.len(),
        rope_delta: 0,
        layers: &[],
        logits: &a_prefill_logits,
    };
    assert!(sess_gpu.import_vhf(&bad_view).is_err());
    assert_eq!(sess_gpu.pos, prompt.len());
    let mut gpu_tokens = Vec::with_capacity(16);
    let mut gpu_step1_diff = 0.0f32;
    let mut cur_g = argmax(&sess_gpu.logits) as u32;
    for step in 0..16 {
        sess_gpu.forward_token(cur_g, true).unwrap();
        if step == 0 {
            gpu_step1_diff = max_abs_diff(&a_step1_logits, &sess_gpu.logits);
        }
        cur_g = argmax(&sess_gpu.logits) as u32;
        gpu_tokens.push(cur_g);
    }
    assert_eq!(gpu_step1_diff, 0.0, "Qwen3.5 GPU Vhf import step1 logit diff != 0: {gpu_step1_diff}");
    assert_eq!(gpu_tokens, a_tokens, "Qwen3.5 GPU Vhf imported tokens diverged");
    drop(sess_gpu);

    // Fresh Session C (cap=2048 < 8192): import_state -> verify DeltaNet bit-exact -> greedy-decode 16
    let mut sess_c = Qwen35VulkanSession::new(Arc::clone(&model), 2048).unwrap();
    sess_c.import_state(&hex_roundtripped).unwrap();
    assert_eq!(sess_c.pos, prompt.len());
    assert_eq!(argmax(&sess_c.logits) as u32, tok0_a);
    assert_eq!(max_abs_diff(&a_prefill_logits, &sess_c.logits), 0.0);

    // Speculative snapshot guard: commit_verify immediately after import_state must fail cleanly
    assert!(sess_c.commit_verify(2, 1).is_err());

    // Immediately re-export Session C and confirm DeltaNet conv & S roundtrip BIT-EXACT (f32 copy)
    let mut reexported = HandoffState::default();
    sess_c.export_state(&mut reexported).unwrap();
    for (l, (ea, eb)) in exported.layers.iter().zip(reexported.layers.iter()).enumerate() {
        if let (LayerState::Recurrent(ra), LayerState::Recurrent(rb)) = (ea, eb) {
            for (i, (x, y)) in ra.conv.iter().zip(rb.conv.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "DeltaNet conv not bit-exact at l={l} i={i}");
            }
            for (i, (x, y)) in ra.s.iter().zip(rb.s.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "DeltaNet S not bit-exact at l={l} i={i}");
            }
        }
    }

    // Also test error handling leaves Session C completely intact
    let mut bad_state = hex_roundtripped.clone();
    bad_state.arch = "wrong".to_string();
    assert!(sess_c.import_state(&bad_state).is_err());
    assert_eq!(sess_c.pos, prompt.len());

    // Greedy-decode 16 tokens on Session C
    let mut c_tokens = Vec::with_capacity(16);
    let mut c_step1_logits = Vec::new();
    let mut cur = argmax(&sess_c.logits) as u32;
    for step in 0..16 {
        sess_c.forward_token(cur, true).unwrap();
        if step == 0 {
            c_step1_logits = sess_c.logits.clone();
        }
        cur = argmax(&sess_c.logits) as u32;
        c_tokens.push(cur);
    }

    let step1_diff = max_abs_diff(&a_step1_logits, &c_step1_logits);
    let step1_argmax_a = argmax(&a_step1_logits);
    let step1_argmax_c = argmax(&c_step1_logits);
    eprintln!(
        "[qwen35-2b VK->HexBytes->VK] prompt_toks={} step1_max_abs_diff={step1_diff:.6} step1_argmax=({step1_argmax_a},{step1_argmax_c}) tokens_match={}",
        prompt.len(),
        a_tokens == c_tokens
    );
    assert_eq!(step1_argmax_a, step1_argmax_c, "first-step argmax mismatch");
    assert!(step1_diff < 5e-3, "first-step logits max_abs_diff {step1_diff} >= 5e-3");
    assert_eq!(c_tokens, a_tokens, "16 greedy decoded tokens diverged:\n  A={a_tokens:?}\n  C={c_tokens:?}");

    // Optional cross-backend parity: import Vulkan-exported state into Qwen35CpuSession
    let cpu_weights = WeightSource::open(model_path).expect("reopen GGUF for CPU");
    let cpu_model = Arc::new(Qwen35CpuModel::load(cpu_weights).expect("load Qwen3.5-2B CPU"));
    let mut cpu_sess = Qwen35CpuSession::new(cpu_model, 2048, 0);
    cpu_sess.import_state(&hex_roundtripped).unwrap();
    let mut cpu_tokens = Vec::with_capacity(4);
    let mut cpu_step1_diff = 0.0f32;
    let mut cur = argmax(&cpu_sess.logits) as u32;
    for step in 0..4 {
        cpu_sess.forward_token(cur, true).unwrap();
        if step == 0 {
            cpu_step1_diff = max_abs_diff(&a_step1_logits, &cpu_sess.logits);
        }
        cur = argmax(&cpu_sess.logits) as u32;
        cpu_tokens.push(cur);
    }
    eprintln!(
        "[qwen35-2b VK->CPU] step1_max_abs_diff={cpu_step1_diff:.6} cpu_tokens={cpu_tokens:?} vk_tokens={:?}",
        &a_tokens[..4]
    );
    assert_eq!(cpu_tokens, a_tokens[..4], "CPU decode after Vulkan export diverged");
}

fn run_qwen35_2k_timing(model_path: &str, label: &str) {
    let path = Path::new(model_path);
    if !path.exists() {
        eprintln!("[skip] {label} absent: {}", path.display());
        return;
    }
    let weights = WeightSource::open(path).expect("open Qwen3.5 weights");
    let model = match Qwen35VulkanModel::load(weights, 2048) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[skip] {label}: Vulkan device unavailable: {e}");
            return;
        }
    };

    let base = build_300_token_prompt(&model);
    let mut prompt_2k = Vec::with_capacity(2048);
    while prompt_2k.len() < 2048 {
        let rem = 2048 - prompt_2k.len();
        prompt_2k.extend_from_slice(&base[..rem.min(base.len())]);
    }

    let mut sess_src = Qwen35VulkanSession::new(Arc::clone(&model), 2048).unwrap();
    let t_pre = Instant::now();
    sess_src.prefill_tokens(&prompt_2k).unwrap();
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1e3;

    let mut state = HandoffState::default();
    let mut sess_dst = Qwen35VulkanSession::new(Arc::clone(&model), 2048).unwrap();
    // Cold warmup
    sess_src.export_state(&mut state).unwrap();
    sess_dst.import_state(&state).unwrap();

    // Warm CPU reference path (median of 3)
    let mut cpu_exp = [0.0f64; 3];
    let mut cpu_imp = [0.0f64; 3];
    let mut cpu_exp_ph = HandoffPhaseTimings::default();
    let mut cpu_imp_ph = HandoffPhaseTimings::default();
    for i in 0..3 {
        let t0 = Instant::now();
        sess_src.export_state(&mut state).unwrap();
        cpu_exp[i] = t0.elapsed().as_secs_f64() * 1e3;
        if i == 1 {
            cpu_exp_ph = sess_src.last_handoff_phases();
        }
        let t1 = Instant::now();
        sess_dst.import_state(&state).unwrap();
        cpu_imp[i] = t1.elapsed().as_secs_f64() * 1e3;
        if i == 1 {
            cpu_imp_ph = sess_dst.last_handoff_phases();
        }
    }
    cpu_exp.sort_by(|a, b| a.total_cmp(b));
    cpu_imp.sort_by(|a, b| a.total_cmp(b));

    // Warm GPU Vhf path (median of 3)
    let dst_specs = sess_dst.vhf_layer_specs();
    sess_src
        .export_vhf_with(dst_specs.as_deref(), &mut |view| sess_dst.import_vhf(view))
        .unwrap()
        .unwrap();
    let mut gpu_exp = [0.0f64; 3];
    let mut gpu_imp = [0.0f64; 3];
    let mut gpu_exp_ph = HandoffPhaseTimings::default();
    let mut gpu_imp_ph = HandoffPhaseTimings::default();
    for i in 0..3 {
        let mut exp_only = 0.0f64;
        let mut imp_only = 0.0f64;
        let t0 = Instant::now();
        let (comb, _) = sess_src
            .export_vhf_with(dst_specs.as_deref(), &mut |view| {
                exp_only = t0.elapsed().as_secs_f64() * 1e3;
                let t_i = Instant::now();
                let ph = sess_dst.import_vhf(view)?;
                imp_only = t_i.elapsed().as_secs_f64() * 1e3;
                Ok(ph)
            })
            .unwrap()
            .unwrap();
        gpu_exp[i] = exp_only;
        gpu_imp[i] = imp_only;
        if i == 1 {
            gpu_imp_ph = sess_dst.last_handoff_phases();
            gpu_exp_ph = HandoffPhaseTimings {
                gpu_ms: (comb.gpu_ms - gpu_imp_ph.gpu_ms).max(0.0),
                memcpy_ms: (comb.memcpy_ms - gpu_imp_ph.memcpy_ms).max(0.0),
                sync_ms: (comb.sync_ms - gpu_imp_ph.sync_ms).max(0.0),
                used_gpu: true,
            };
        }
    }
    gpu_exp.sort_by(|a, b| a.total_cmp(b));
    gpu_imp.sort_by(|a, b| a.total_cmp(b));

    let n_full = (0..model.cfg.num_hidden_layers).filter(|&l| model.cfg.is_full_attention(l)).count();
    let n_dn = model.cfg.num_hidden_layers - n_full;
    let kv_f16_bytes = n_full * 2 * model.cfg.num_key_value_heads * 2048 * model.cfg.head_dim * 2;
    let dn_bytes = n_dn
        * ((model.cfg.ssm_conv_kernel - 1) * model.cfg.ssm_qkv_dim()
            + model.cfg.ssm_num_v_heads * model.cfg.ssm_state_size * model.cfg.ssm_v_head_dim())
        * 4;

    eprintln!(
        "[{label} VK 2K] prefill_2048={prefill_ms:.1}ms | CPU export={:.2}ms (conv={:.2}) import={:.2}ms (conv={:.2}) | GPU-Vhf export={:.2}ms (gpu={:.2}, sync={:.2}) import={:.2}ms (gpu={:.2}, memcpy={:.2}, sync={:.2}) | kv_f16={:.2}MiB dn={:.2}MiB payload={:.2}MiB",
        cpu_exp[1],
        cpu_exp_ph.memcpy_ms,
        cpu_imp[1],
        cpu_imp_ph.memcpy_ms,
        gpu_exp[1],
        gpu_exp_ph.gpu_ms,
        gpu_exp_ph.sync_ms,
        gpu_imp[1],
        gpu_imp_ph.gpu_ms,
        gpu_imp_ph.memcpy_ms,
        gpu_imp_ph.sync_ms,
        kv_f16_bytes as f64 / (1024.0 * 1024.0),
        dn_bytes as f64 / (1024.0 * 1024.0),
        state.payload_bytes() as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(sess_dst.pos, 2048);
}

#[test]
fn qwen35_2b_vulkan_2k_handoff_timing() {
    run_qwen35_2k_timing(QWEN35_2B_PATH, "Qwen3.5-2B");
}

#[test]
fn qwen35_4b_vulkan_2k_handoff_timing() {
    run_qwen35_2k_timing(QWEN35_4B_PATH, "Qwen3.5-4B");
}
