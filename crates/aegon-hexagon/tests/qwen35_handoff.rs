use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::Qwen35Config;
use aegon_core::format::DATA_ALIGN;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState, VhfTransferView,
    copy_kv_remap, f32_to_f16_fast,
};
use aegon_core::quant::f16_to_f32;
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_hexagon::qwen35_dsp::{
    Qwen35HexLayerOff, Qwen35HexStateLayout, build_qwen35_hexagon_vhf_layers,
    export_qwen35_state_from_bytes, import_qwen35_state_into_bytes, import_qwen35_vhf_into_bytes,
    vhf_pack_f16_row_to_le_bytes, vhf_unpack_le_bytes_to_f16_row,
};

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

fn synthetic_qwen35_config(num_layers: usize) -> Qwen35Config {
    Qwen35Config {
        vocab_size: 1024,
        hidden_size: 256,
        intermediate_size: 512,
        num_hidden_layers: num_layers,
        full_attention_interval: 4,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        mrope_sections: [11, 11, 10],
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 4,
        ssm_state_size: 128,
        ssm_num_k_heads: 4,
        ssm_num_v_heads: 8,
        ssm_inner_size: 1024,
        tie_word_embeddings: true,
        eos_token_ids: vec![],
        qk_norm: true,
        gated_attention: true,
        attention_scale: 1.0 / 16.0,
        moe: None,
        conv_mix: None,
    }
}

fn qwen35_2b_like_config() -> Qwen35Config {
    Qwen35Config {
        vocab_size: 248320,
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 24,
        full_attention_interval: 4,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        mrope_sections: [11, 11, 10],
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 4,
        ssm_state_size: 128,
        ssm_num_k_heads: 16,
        ssm_num_v_heads: 16,
        ssm_inner_size: 2048,
        tie_word_embeddings: true,
        eos_token_ids: vec![],
        qk_norm: true,
        gated_attention: true,
        attention_scale: 1.0 / 16.0,
        moe: None,
        conv_mix: None,
    }
}

fn build_patterned_state(cfg: &Qwen35Config, kv_cap: usize, pos: usize) -> HandoffState {
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
    let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
    let mut rng = Lcg(0xCAFE_BABE_1234_5678);

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        if cfg.is_full_attention(l) {
            let mut kv = KvLayerF16::new(n_kv, hd, kv_cap, false);
            for h in 0..n_kv {
                for p in 0..pos {
                    let o = kv.offset(h, p);
                    for d in 0..hd {
                        kv.k[o + d] = f32_to_f16_fast(rng.f32() * 4.0);
                        kv.v[o + d] = f32_to_f16_fast(rng.f32() * 4.0);
                    }
                }
            }
            layers.push(LayerState::Kv(kv));
        } else {
            let conv: Vec<f32> = (0..conv_len).map(|_| rng.f32() * 3.0).collect();
            let s: Vec<f32> = (0..s_len).map(|_| rng.f32() * 0.5).collect();
            layers.push(LayerState::Recurrent(RecurrentLayerState { conv, s }));
        }
    }
    let logits: Vec<f32> = (0..cfg.vocab_size).map(|_| rng.f32() * 10.0).collect();
    HandoffState {
        arch: "qwen35".to_string(),
        pos,
        rope_delta: 0,
        layers,
        logits,
    }
}

#[test]
fn vhf_pack_unpack_matches_hvx_vmpy_semantics() {
    let hd = 256usize;
    let mut rng = Lcg(42);
    let q_lin: Vec<u16> = (0..hd).map(|_| f32_to_f16_fast(rng.f32() * 2.0)).collect();
    let k_lin: Vec<u16> = (0..hd).map(|_| f32_to_f16_fast(rng.f32() * 2.0)).collect();
    let v_lin: Vec<u16> = (0..hd).map(|_| f32_to_f16_fast(rng.f32() * 2.0)).collect();

    let mut q_vhf_bytes = vec![0u8; hd * 2];
    let mut k_vhf_bytes = vec![0u8; hd * 2];
    let mut v_vhf_bytes = vec![0u8; hd * 2];
    vhf_pack_f16_row_to_le_bytes(&q_lin, &mut q_vhf_bytes);
    vhf_pack_f16_row_to_le_bytes(&k_lin, &mut k_vhf_bytes);
    vhf_pack_f16_row_to_le_bytes(&v_lin, &mut v_vhf_bytes);

    for blk in 0..(hd / 64) {
        let base_u16 = blk * 64;
        let base_b = blk * 128;
        for j in 0..32 {
            let even = u16::from_le_bytes([k_vhf_bytes[base_b + j * 4], k_vhf_bytes[base_b + j * 4 + 1]]);
            let odd = u16::from_le_bytes([k_vhf_bytes[base_b + j * 4 + 2], k_vhf_bytes[base_b + j * 4 + 3]]);
            assert_eq!(even, k_lin[base_u16 + j], "even lane mismatch blk={blk} j={j}");
            assert_eq!(odd, k_lin[base_u16 + 32 + j], "odd lane mismatch blk={blk} j={j}");
        }
    }

    let mut k_unpacked = vec![0u16; hd];
    vhf_unpack_le_bytes_to_f16_row(&k_vhf_bytes, &mut k_unpacked);
    assert_eq!(k_unpacked, k_lin);

    let mut dot_vhf = 0.0f32;
    let mut dot_lin = 0.0f32;
    let w_hf = f32_to_f16_fast(0.375);
    let w_f32 = f16_to_f32(w_hf);
    let mut out_vhf = vec![0.0f32; hd];
    for blk in 0..(hd / 64) {
        for j in 0..32 {
            let bo = blk * 128 + j * 4;
            let q_e = f16_to_f32(u16::from_le_bytes([q_vhf_bytes[bo], q_vhf_bytes[bo + 1]]));
            let q_o = f16_to_f32(u16::from_le_bytes([q_vhf_bytes[bo + 2], q_vhf_bytes[bo + 3]]));
            let k_e = f16_to_f32(u16::from_le_bytes([k_vhf_bytes[bo], k_vhf_bytes[bo + 1]]));
            let k_o = f16_to_f32(u16::from_le_bytes([k_vhf_bytes[bo + 2], k_vhf_bytes[bo + 3]]));
            let v_e = f16_to_f32(u16::from_le_bytes([v_vhf_bytes[bo], v_vhf_bytes[bo + 1]]));
            let v_o = f16_to_f32(u16::from_le_bytes([v_vhf_bytes[bo + 2], v_vhf_bytes[bo + 3]]));
            dot_vhf += q_e * k_e + q_o * k_o;
            out_vhf[blk * 64 + j] = w_f32 * v_e;
            out_vhf[blk * 64 + 32 + j] = w_f32 * v_o;
        }
    }
    for d in 0..hd {
        dot_lin += f16_to_f32(q_lin[d]) * f16_to_f32(k_lin[d]);
        assert_eq!(out_vhf[d], w_f32 * f16_to_f32(v_lin[d]), "P*V mismatch at dim {d}");
    }
    assert!((dot_vhf - dot_lin).abs() < 1e-4, "Q*K dot mismatch: {dot_vhf} vs {dot_lin}");
}

#[test]
fn hexagon_layout_caps_8192_vs_2048_and_deltanet_parity() {
    let cfg = synthetic_qwen35_config(8);
    let pos = 317usize;
    let vk_cap = 8192usize;
    let hex_cap = 2048usize;

    let src = build_patterned_state(&cfg, vk_cap, pos);
    let layout = Qwen35HexStateLayout::from_config(&cfg, hex_cap);

    assert_eq!(layout.total_bytes % 4096, 0);
    for off in &layout.layers {
        match *off {
            Qwen35HexLayerOff::FullAttn { k_off, v_off } => {
                assert_eq!(k_off % DATA_ALIGN as usize, 0);
                assert_eq!(v_off % DATA_ALIGN as usize, 0);
            }
            Qwen35HexLayerOff::DeltaNet { conv_off, s_off } => {
                assert_eq!(conv_off % DATA_ALIGN as usize, 0);
                assert_eq!(s_off % DATA_ALIGN as usize, 0);
            }
            Qwen35HexLayerOff::SlidingAttn { k_off, v_off, .. } => {
                assert_eq!(k_off % DATA_ALIGN as usize, 0);
                assert_eq!(v_off % DATA_ALIGN as usize, 0);
            }
            Qwen35HexLayerOff::ShortConv { conv_off, .. } => {
                assert_eq!(conv_off % DATA_ALIGN as usize, 0);
            }
        }
    }

    let mut hex_buf = vec![0xEEu8; layout.total_bytes];
    import_qwen35_state_into_bytes(&layout, &mut hex_buf, hex_cap, &src).unwrap();

    let qkv_dim = cfg.ssm_qkv_dim();
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    for (l, (off, ls)) in layout.layers.iter().zip(src.layers.iter()).enumerate() {
        if let (Qwen35HexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) = (off, ls) {
            for row in [0usize, 1, 2] {
                for c in [0usize, 17, qkv_dim - 1] {
                    let idx = row * qkv_dim + c;
                    let bo = conv_off + idx * 4;
                    let got = f32::from_le_bytes(hex_buf[bo..bo + 4].try_into().unwrap());
                    assert_eq!(got.to_bits(), r.conv[idx].to_bits(), "conv mismatch l={l} row={row} c={c}");
                }
            }
            for h in [0usize, cfg.ssm_num_v_heads - 1] {
                for i in [0usize, 37, d_k - 1] {
                    for j in [0usize, 63, d_v - 1] {
                        let idx = (h * d_k + i) * d_v + j;
                        let bo = s_off + idx * 4;
                        let got = f32::from_le_bytes(hex_buf[bo..bo + 4].try_into().unwrap());
                        assert_eq!(got.to_bits(), r.s[idx].to_bits(), "S mismatch l={l} h={h} i={i} j={j}");
                    }
                }
            }
        }
    }

    let mut exported = HandoffState::default();
    export_qwen35_state_from_bytes(&layout, &hex_buf, pos, &src.logits, &mut exported).unwrap();
    assert_eq!(exported.arch, "qwen35");
    assert_eq!(exported.pos, pos);
    assert_eq!(exported.logits.len(), src.logits.len());
    for (a, b) in exported.logits.iter().zip(src.logits.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    for (l, (s_ls, e_ls)) in src.layers.iter().zip(exported.layers.iter()).enumerate() {
        match (s_ls, e_ls) {
            (LayerState::Kv(skv), LayerState::Kv(ekv)) => {
                assert_eq!(skv.cap, vk_cap);
                assert_eq!(ekv.cap, hex_cap);
                assert!(!ekv.sliding);
                for h in 0..cfg.num_key_value_heads {
                    for p in 0..pos {
                        let so = skv.offset(h, p);
                        let eo = ekv.offset(h, p);
                        assert_eq!(
                            &skv.k[so..so + cfg.head_dim],
                            &ekv.k[eo..eo + cfg.head_dim],
                            "K mismatch l={l} h={h} p={p}"
                        );
                        assert_eq!(
                            &skv.v[so..so + cfg.head_dim],
                            &ekv.v[eo..eo + cfg.head_dim],
                            "V mismatch l={l} h={h} p={p}"
                        );
                    }
                }
                let mut remapped = KvLayerF16::new(cfg.num_key_value_heads, cfg.head_dim, vk_cap, false);
                copy_kv_remap(ekv, &mut remapped, pos).unwrap();
                for h in 0..cfg.num_key_value_heads {
                    for p in 0..pos {
                        let so = skv.offset(h, p);
                        assert_eq!(&skv.k[so..so + cfg.head_dim], &remapped.k[so..so + cfg.head_dim]);
                        assert_eq!(&skv.v[so..so + cfg.head_dim], &remapped.v[so..so + cfg.head_dim]);
                    }
                }
            }
            (LayerState::Recurrent(sr), LayerState::Recurrent(er)) => {
                assert_eq!(sr.conv.len(), er.conv.len());
                assert_eq!(sr.s.len(), er.s.len());
                for (a, b) in sr.conv.iter().zip(er.conv.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "conv bit mismatch l={l}");
                }
                for (a, b) in sr.s.iter().zip(er.s.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "S bit mismatch l={l}");
                }
            }
            _ => panic!("layer kind mismatch at layer {l}"),
        }
    }
}

#[test]
fn hexagon_import_errors_leave_buffer_unchanged() {
    let cfg = synthetic_qwen35_config(4);
    let layout = Qwen35HexStateLayout::from_config(&cfg, 256);
    let sentinel = 0xA5u8;
    let mut buf = vec![sentinel; layout.total_bytes];

    let good = build_patterned_state(&cfg, 512, 32);

    let mut bad = good.clone();
    bad.arch = "gemma4".to_string();
    assert!(import_qwen35_state_into_bytes(&layout, &mut buf, 256, &bad).is_err());
    assert!(buf.iter().all(|&b| b == sentinel));

    let mut bad = good.clone();
    bad.pos = 257;
    assert!(import_qwen35_state_into_bytes(&layout, &mut buf, 512, &bad).is_err());
    assert!(buf.iter().all(|&b| b == sentinel));

    assert!(import_qwen35_state_into_bytes(&layout, &mut buf, 16, &good).is_err());
    assert!(buf.iter().all(|&b| b == sentinel));

    let mut bad = good.clone();
    bad.layers.pop();
    assert!(import_qwen35_state_into_bytes(&layout, &mut buf, 256, &bad).is_err());
    assert!(buf.iter().all(|&b| b == sentinel));

    let mut bad = good.clone();
    bad.layers[0] = bad.layers[3].clone();
    assert!(import_qwen35_state_into_bytes(&layout, &mut buf, 256, &bad).is_err());
    assert!(buf.iter().all(|&b| b == sentinel));

    let mut bad = good.clone();
    if let LayerState::Kv(kv) = &mut bad.layers[3] {
        kv.sliding = true;
    }
    assert!(import_qwen35_state_into_bytes(&layout, &mut buf, 256, &bad).is_err());
    assert!(buf.iter().all(|&b| b == sentinel));

    let mut bad = good.clone();
    if let LayerState::Recurrent(r) = &mut bad.layers[0] {
        r.conv.pop();
    }
    assert!(import_qwen35_state_into_bytes(&layout, &mut buf, 256, &bad).is_err());
    assert!(buf.iter().all(|&b| b == sentinel));

    let mut bad = good.clone();
    bad.logits.pop();
    assert!(import_qwen35_state_into_bytes(&layout, &mut buf, 256, &bad).is_err());
    assert!(buf.iter().all(|&b| b == sentinel));
}

#[test]
fn hexagon_2k_positions_timing_and_roundtrip() {
    let cfg = qwen35_2b_like_config();
    let pos = 2048usize;
    let vk_cap = 8192usize;
    let hex_cap = 2048usize;

    let layout = Qwen35HexStateLayout::from_config(&cfg, hex_cap);
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
    let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        if cfg.is_full_attention(l) {
            let mut kv = KvLayerF16::new(n_kv, hd, vk_cap, false);
            for h in 0..n_kv {
                for p in 0..pos {
                    let o = kv.offset(h, p);
                    kv.k[o] = ((l * 13 + h * 7 + p) & 0x3fff) as u16;
                    kv.k[o + 32] = ((l * 17 + h * 11 + p) & 0x3fff) as u16;
                    kv.v[o + hd - 1] = ((l * 23 + h * 5 + p) & 0x3fff) as u16;
                }
            }
            layers.push(LayerState::Kv(kv));
        } else {
            let mut conv = vec![0.0f32; conv_len];
            let mut s = vec![0.0f32; s_len];
            conv[0] = (l as f32) + 0.25;
            conv[conv_len - 1] = -(l as f32) - 0.5;
            s[0] = (l as f32) * 0.125;
            s[s_len - 1] = -(l as f32) * 0.0625;
            layers.push(LayerState::Recurrent(RecurrentLayerState { conv, s }));
        }
    }
    let state = HandoffState {
        arch: "qwen35".to_string(),
        pos,
        rope_delta: 0,
        layers,
        logits: vec![0.5f32; cfg.vocab_size],
    };

    let mut hex_buf = vec![0u8; layout.total_bytes];
    import_qwen35_state_into_bytes(&layout, &mut hex_buf, hex_cap, &state).unwrap();
    let t0 = Instant::now();
    import_qwen35_state_into_bytes(&layout, &mut hex_buf, hex_cap, &state).unwrap();
    let import_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut out = HandoffState::default();
    export_qwen35_state_from_bytes(&layout, &hex_buf, pos, &state.logits, &mut out).unwrap();
    let t1 = Instant::now();
    export_qwen35_state_from_bytes(&layout, &hex_buf, pos, &state.logits, &mut out).unwrap();
    let export_ms = t1.elapsed().as_secs_f64() * 1e3;

    let live_kv_bytes = 6 * 2 * n_kv * pos * hd * 2;
    let dn_bytes = 18 * (conv_len + s_len) * 4;
    let logits_bytes = cfg.vocab_size * 4;
    eprintln!(
        "[qwen35-2b-hex 2K] import={import_ms:.2}ms export={export_ms:.2}ms state_buf={:.2}MiB live_kv={:.2}MiB deltanet={:.2}MiB logits={:.2}MiB total_live={:.2}MiB",
        layout.total_bytes as f64 / (1024.0 * 1024.0),
        live_kv_bytes as f64 / (1024.0 * 1024.0),
        dn_bytes as f64 / (1024.0 * 1024.0),
        logits_bytes as f64 / (1024.0 * 1024.0),
        (live_kv_bytes + dn_bytes + logits_bytes) as f64 / (1024.0 * 1024.0),
    );

    for (l, (a, b)) in state.layers.iter().zip(out.layers.iter()).enumerate() {
        match (a, b) {
            (LayerState::Kv(akv), LayerState::Kv(bkv)) => {
                for h in 0..n_kv {
                    for p in [0usize, 1, 511, 1024, 2047] {
                        let ao = akv.offset(h, p);
                        let bo = bkv.offset(h, p);
                        assert_eq!(&akv.k[ao..ao + hd], &bkv.k[bo..bo + hd], "K l={l} h={h} p={p}");
                        assert_eq!(&akv.v[ao..ao + hd], &bkv.v[bo..bo + hd], "V l={l} h={h} p={p}");
                    }
                }
            }
            (LayerState::Recurrent(ar), LayerState::Recurrent(br)) => {
                assert_eq!(ar.conv[0].to_bits(), br.conv[0].to_bits());
                assert_eq!(ar.conv[conv_len - 1].to_bits(), br.conv[conv_len - 1].to_bits());
                assert_eq!(ar.s[0].to_bits(), br.s[0].to_bits());
                assert_eq!(ar.s[s_len - 1].to_bits(), br.s[s_len - 1].to_bits());
            }
            _ => panic!("layer mismatch at {l}"),
        }
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
fn qwen35_cpu_hexagon_byte_roundtrip_end_to_end() {
    let model_path = Path::new("/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf");
    if !model_path.exists() {
        eprintln!("[skip] model absent: {}", model_path.display());
        return;
    }

    let weights = WeightSource::open(model_path).expect("open Qwen3.5-2B GGUF");
    let model = Arc::new(Qwen35CpuModel::load(weights).expect("load Qwen3.5-2B CPU model"));
    let prompt = "The quick brown fox jumps over the lazy dog. In computer science, state handoff";
    let prompt_tokens = model.tokenizer.encode(prompt, true);
    assert!(prompt_tokens.len() >= 10);

    let mut sess_a = Qwen35CpuSession::new(Arc::clone(&model), 256, 0);
    for (i, &t) in prompt_tokens.iter().enumerate() {
        sess_a.forward_token(t, i + 1 == prompt_tokens.len()).unwrap();
    }
    let tok0 = argmax(&sess_a.logits) as u32;
    let mut a_toks = Vec::new();
    let mut cur = tok0;
    let mut a_step1_logits = Vec::new();
    for step in 0..4 {
        sess_a.forward_token(cur, true).unwrap();
        if step == 0 {
            a_step1_logits = sess_a.logits.clone();
        }
        cur = argmax(&sess_a.logits) as u32;
        a_toks.push(cur);
    }

    let mut sess_b = Qwen35CpuSession::new(Arc::clone(&model), 256, 0);
    for (i, &t) in prompt_tokens.iter().enumerate() {
        sess_b.forward_token(t, i + 1 == prompt_tokens.len()).unwrap();
    }
    let mut exported = HandoffState::default();
    sess_b.export_state(&mut exported).unwrap();

    let hex_layout = Qwen35HexStateLayout::from_config(&model.cfg, 128);
    let mut hex_buf = vec![0u8; hex_layout.total_bytes];
    import_qwen35_state_into_bytes(&hex_layout, &mut hex_buf, 128, &exported).unwrap();

    let mut hex_exported = HandoffState::default();
    export_qwen35_state_from_bytes(&hex_layout, &hex_buf, exported.pos, &exported.logits, &mut hex_exported)
        .unwrap();

    assert_eq!(hex_exported.arch, exported.arch);
    assert_eq!(hex_exported.pos, exported.pos);
    assert_eq!(hex_exported.layers.len(), exported.layers.len());
    for (l, (ea, eb)) in exported.layers.iter().zip(hex_exported.layers.iter()).enumerate() {
        match (ea, eb) {
            (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                for h in 0..ka.n_kv {
                    for p in 0..exported.pos {
                        let oa = ka.offset(h, p);
                        let ob = kb.offset(h, p);
                        assert_eq!(&ka.k[oa..oa + ka.head_dim], &kb.k[ob..ob + kb.head_dim], "K l={l} h={h} p={p}");
                        assert_eq!(&ka.v[oa..oa + ka.head_dim], &kb.v[ob..ob + kb.head_dim], "V l={l} h={h} p={p}");
                    }
                }
            }
            (LayerState::Recurrent(ra), LayerState::Recurrent(rb)) => {
                for (a, b) in ra.conv.iter().zip(rb.conv.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "conv l={l}");
                }
                for (a, b) in ra.s.iter().zip(rb.s.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "S l={l}");
                }
            }
            _ => panic!("layer kind mismatch at {l}"),
        }
    }

    let mut sess_c = Qwen35CpuSession::new(Arc::clone(&model), 128, 0);
    sess_c.import_state(&hex_exported).unwrap();
    assert_eq!(argmax(&sess_c.logits) as u32, tok0);

    let mut c_toks = Vec::new();
    let mut cur = tok0;
    let mut max_diff = 0.0f32;
    for step in 0..4 {
        sess_c.forward_token(cur, true).unwrap();
        if step == 0 {
            for (x, y) in a_step1_logits.iter().zip(sess_c.logits.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        cur = argmax(&sess_c.logits) as u32;
        c_toks.push(cur);
    }
    eprintln!(
        "[qwen35-2b CPU<->HexBytes] prompt_toks={} step1_max_abs_diff={max_diff:.6} a_toks={a_toks:?} c_toks={c_toks:?}",
        prompt_tokens.len()
    );
    assert_eq!(c_toks, a_toks, "CPU tokens after Hexagon byte-layout roundtrip diverged");
    assert!(max_diff < 0.5, "CPU FP32->FP16 step1 logits max_abs_diff {max_diff} >= 0.5");
}

#[test]
fn qwen35_hexagon_direct_vhf_import_export_bit_exact_and_timing() {
    let cfg = qwen35_2b_like_config();
    let hex_cap = 2048usize;
    let layout = Qwen35HexStateLayout::from_config(&cfg, hex_cap);

    let pos = 317usize;
    let canon = build_patterned_state(&cfg, hex_cap, pos);
    let mut ref_buf = vec![0x99u8; layout.total_bytes];
    import_qwen35_state_into_bytes(&layout, &mut ref_buf, hex_cap, &canon).unwrap();

    let borrowed = build_qwen35_hexagon_vhf_layers(&layout, &ref_buf, pos).unwrap();
    let view = VhfTransferView {
        arch: "qwen35",
        pos,
        rope_delta: 0,
        layers: &borrowed,
        logits: &canon.logits,
    };
    let mut direct_buf = vec![0x99u8; layout.total_bytes];
    import_qwen35_vhf_into_bytes(&layout, &mut direct_buf, hex_cap, &view).unwrap();
    assert_eq!(direct_buf, ref_buf, "direct Vhf import must match canonical bit-for-bit");

    let sentinel = vec![0x33u8; layout.total_bytes];
    let mut untouched = sentinel.clone();
    let bad = VhfTransferView {
        arch: "gemma4",
        pos,
        rope_delta: 0,
        layers: &borrowed,
        logits: &canon.logits,
    };
    assert!(import_qwen35_vhf_into_bytes(&layout, &mut untouched, hex_cap, &bad).is_err());
    assert_eq!(untouched, sentinel);

    let src_2k = vec![0x42u8; layout.total_bytes];
    let mut dst_2k = vec![0u8; layout.total_bytes];
    let layers_2k = build_qwen35_hexagon_vhf_layers(&layout, &src_2k, hex_cap).unwrap();
    let view_2k = VhfTransferView {
        arch: "qwen35",
        pos: hex_cap,
        rope_delta: 0,
        layers: &layers_2k,
        logits: &[],
    };
    import_qwen35_vhf_into_bytes(&layout, &mut dst_2k, hex_cap, &view_2k).unwrap();
    let t0 = Instant::now();
    import_qwen35_vhf_into_bytes(&layout, &mut dst_2k, hex_cap, &view_2k).unwrap();
    let direct_ms = t0.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "[qwen35-2b hex 2K direct Vhf memcpy] import_vhf={direct_ms:.2} ms ({:.2} MiB)",
        view_2k.live_payload_bytes() as f64 / (1024.0 * 1024.0)
    );
}

#[test]
fn qwen35_hexagon_mrope_aux_and_rope_delta_validation() {
    use aegon_core::vision::mrope_axis;
    use aegon_hexagon::qwen35_dsp::fill_qwen35_mrope_aux;

    let rotary_dim = 64usize;
    let rope_theta = 10_000_000.0f32;
    let sections = [11usize, 11, 10];
    let inv_freq: Vec<f32> = (0..rotary_dim / 2)
        .map(|k| 1.0 / rope_theta.powf((2 * k) as f32 / rotary_dim as f32))
        .collect();

    let rope = [10u32, 13, 15];
    let mut aux = [0.0f32; 128];
    fill_qwen35_mrope_aux(&inv_freq, sections, rope, &mut aux);
    for (i, &inv_f) in inv_freq.iter().enumerate() {
        let ang = rope[mrope_axis(i, sections)] as f32 * inv_f;
        assert_eq!(aux[i].to_bits(), ang.cos().to_bits(), "cos mismatch at pair {i}");
        assert_eq!(aux[64 + i].to_bits(), ang.sin().to_bits(), "sin mismatch at pair {i}");
    }

    let cfg = synthetic_qwen35_config(4);
    let layout = Qwen35HexStateLayout::from_config(&cfg, 64);
    let mut st = build_patterned_state(&cfg, 64, 30);
    st.rope_delta = -18;
    let mut buf = vec![0u8; layout.total_bytes];
    import_qwen35_state_into_bytes(&layout, &mut buf, 64, &st).unwrap();

    let sentinel = vec![0x7Au8; layout.total_bytes];
    let mut untouched = sentinel.clone();
    st.rope_delta = -31;
    assert!(import_qwen35_state_into_bytes(&layout, &mut untouched, 64, &st).is_err());
    assert_eq!(untouched, sentinel);

    let borrowed = build_qwen35_hexagon_vhf_layers(&layout, &buf, 30).unwrap();
    let ok_view = VhfTransferView {
        arch: "qwen35",
        pos: 30,
        rope_delta: -18,
        layers: &borrowed,
        logits: &st.logits,
    };
    let mut dst_vhf = vec![0u8; layout.total_bytes];
    import_qwen35_vhf_into_bytes(&layout, &mut dst_vhf, 64, &ok_view).unwrap();
    assert_eq!(dst_vhf, buf);

    let bad_view = VhfTransferView {
        arch: "qwen35",
        pos: 30,
        rope_delta: -31,
        layers: &borrowed,
        logits: &st.logits,
    };
    assert!(import_qwen35_vhf_into_bytes(&layout, &mut untouched, 64, &bad_view).is_err());
    assert_eq!(untouched, sentinel);
}

#[test]
fn qwen35_q8_layout_handoff_remap_and_error_paths() {
    use aegon_core::config::{ConvMixConfig, DenseLayerKind};
    use aegon_core::handoff::{
        KvFormat, KvLayerQ8, VhfLayerRef, f16_head_major_to_q8g32, kv_q8_scale_offset,
        kv_q8_tensor_bytes, q8g32_to_f16_head_major,
    };
    use aegon_hexagon::qwen35_dsp::{
        export_qwen35_state_q8_from_bytes, qwen35_snap_budget_bytes_with_format,
    };

    let mut cfg = synthetic_qwen35_config(4);
    cfg.head_dim = 128;
    cfg.num_key_value_heads = 2;
    cfg.conv_mix = Some(ConvMixConfig {
        layer_kinds: vec![
            DenseLayerKind::ShortConv,
            DenseLayerKind::SlidingAttn,
            DenseLayerKind::FullAttn,
            DenseLayerKind::SlidingAttn,
        ],
        conv_kernel: 4,
        sliding_window: 16,
        sliding_rope_theta: 10_000.0,
        sandwich_norm: false,
        head_gate: false,
    });
    let max_ctx = 64usize;
    let pos = 45usize;

    let q8_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, KvFormat::Q8G32);
    let f16_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, KvFormat::F16);
    assert_eq!(q8_layout.format, KvFormat::Q8G32);
    assert_eq!(q8_layout.total_bytes % 4096, 0);
    assert!(q8_layout.total_bytes < f16_layout.total_bytes);

    let mut prev_end = 0usize;
    for off in &q8_layout.layers {
        match *off {
            Qwen35HexLayerOff::FullAttn { k_off, v_off } => {
                let b = kv_q8_tensor_bytes(cfg.num_key_value_heads, max_ctx, cfg.head_dim);
                assert_eq!(k_off as u64 % DATA_ALIGN, 0);
                assert_eq!(v_off as u64 % DATA_ALIGN, 0);
                assert!(k_off >= prev_end && v_off >= k_off + b);
                prev_end = v_off + b;
            }
            Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap } => {
                let b = kv_q8_tensor_bytes(cfg.num_key_value_heads, cap, cfg.head_dim);
                assert_eq!(k_off as u64 % DATA_ALIGN, 0);
                assert_eq!(v_off as u64 % DATA_ALIGN, 0);
                assert!(k_off >= prev_end && v_off >= k_off + b);
                prev_end = v_off + b;
            }
            Qwen35HexLayerOff::ShortConv { conv_off, conv_len } => {
                assert_eq!(conv_off as u64 % DATA_ALIGN, 0);
                assert!(conv_off >= prev_end);
                prev_end = conv_off + conv_len * 4;
            }
            Qwen35HexLayerOff::DeltaNet { .. } => unreachable!(),
        }
    }
    assert!(prev_end <= q8_layout.total_bytes);

    let (_, stride_q8, _) = qwen35_snap_budget_bytes_with_format(&cfg, max_ctx, KvFormat::Q8G32);
    let (_, stride_f16, _) = qwen35_snap_budget_bytes_with_format(&cfg, max_ctx, KvFormat::F16);
    assert!(stride_q8 > 0 && stride_f16 > 0);
    assert_eq!(stride_q8 % (DATA_ALIGN as usize), 0);

    let mut rng = Lcg(0x9e37_79b9);
    let mut layers = Vec::new();
    for off in &q8_layout.layers {
        match *off {
            Qwen35HexLayerOff::FullAttn { .. } => {
                let mut kv = KvLayerQ8::new(cfg.num_key_value_heads, cfg.head_dim, 96, false);
                for b in kv.k.iter_mut().chain(kv.v.iter_mut()) {
                    *b = (((rng.next_u32() % 255) as i32 - 127) as i8) as u8;
                }
                for s in kv.k_sc.iter_mut().chain(kv.v_sc.iter_mut()) {
                    *s = (0x3800 + (rng.next_u32() & 0x07FF)) as u16;
                }
                layers.push(LayerState::KvQ8(kv));
            }
            Qwen35HexLayerOff::SlidingAttn { .. } => {
                let mut kv = KvLayerQ8::new(cfg.num_key_value_heads, cfg.head_dim, 24, true);
                for b in kv.k.iter_mut().chain(kv.v.iter_mut()) {
                    *b = (((rng.next_u32() % 255) as i32 - 127) as i8) as u8;
                }
                for s in kv.k_sc.iter_mut().chain(kv.v_sc.iter_mut()) {
                    *s = (0x3800 + (rng.next_u32() & 0x07FF)) as u16;
                }
                layers.push(LayerState::KvQ8(kv));
            }
            Qwen35HexLayerOff::ShortConv { conv_len, .. } => {
                let conv: Vec<f32> = (0..conv_len).map(|_| rng.f32()).collect();
                layers.push(LayerState::Recurrent(RecurrentLayerState { conv, s: Vec::new() }));
            }
            Qwen35HexLayerOff::DeltaNet { .. } => unreachable!(),
        }
    }
    let logits: Vec<f32> = (0..cfg.vocab_size).map(|_| rng.f32()).collect();
    let st_q8 = HandoffState { arch: "qwen35".into(), pos, rope_delta: 0, layers, logits: logits.clone() };

    let mut q8_buf = vec![0u8; q8_layout.total_bytes];
    import_qwen35_state_into_bytes(&q8_layout, &mut q8_buf, max_ctx, &st_q8).unwrap();

    let mut out_q8 = HandoffState::default();
    export_qwen35_state_q8_from_bytes(&q8_layout, &q8_buf, pos, &logits, &mut out_q8).unwrap();
    for (l, (sa, sb)) in st_q8.layers.iter().zip(out_q8.layers.iter()).enumerate() {
        match (sa, sb) {
            (LayerState::KvQ8(a), LayerState::KvQ8(b)) => {
                let start = if b.sliding { pos.saturating_sub(b.cap) } else { 0 };
                let sc_per = b.head_dim / 32;
                for h in 0..b.n_kv {
                    for p in start..pos {
                        let ss = if a.sliding { p % a.cap } else { p };
                        let ds = if b.sliding { p % b.cap } else { p };
                        let aq = (h * a.cap + ss) * b.head_dim;
                        let bq = (h * b.cap + ds) * b.head_dim;
                        assert_eq!(&a.k[aq..aq + b.head_dim], &b.k[bq..bq + b.head_dim], "K l={l} h={h} p={p}");
                        assert_eq!(&a.v[aq..aq + b.head_dim], &b.v[bq..bq + b.head_dim], "V l={l} h={h} p={p}");
                        let aso = (h * a.cap + ss) * sc_per;
                        let bso = (h * b.cap + ds) * sc_per;
                        assert_eq!(&a.k_sc[aso..aso + sc_per], &b.k_sc[bso..bso + sc_per], "Ksc l={l} h={h} p={p}");
                        assert_eq!(&a.v_sc[aso..aso + sc_per], &b.v_sc[bso..bso + sc_per], "Vsc l={l} h={h} p={p}");
                    }
                }
            }
            (LayerState::Recurrent(a), LayerState::Recurrent(b)) => {
                assert_eq!(a.conv, b.conv);
                assert_eq!(a.s, b.s);
            }
            _ => panic!("layer variant mismatch at {l}"),
        }
    }

    let q8_vhf = build_qwen35_hexagon_vhf_layers(&q8_layout, &q8_buf, pos).unwrap();
    assert!(matches!(q8_vhf[1], VhfLayerRef::KvQ8 { .. }));
    assert!(matches!(q8_vhf[2], VhfLayerRef::KvQ8 { .. }));
    let q8_view = VhfTransferView { arch: "qwen35", pos, rope_delta: 0, layers: &q8_vhf, logits: &logits };
    let mut q8_buf2 = vec![0u8; q8_layout.total_bytes];
    import_qwen35_vhf_into_bytes(&q8_layout, &mut q8_buf2, max_ctx, &q8_view).unwrap();
    assert_eq!(q8_buf2, q8_buf);

    let mut fp16_layers = Vec::new();
    for off in &q8_layout.layers {
        match *off {
            Qwen35HexLayerOff::FullAttn { .. } => {
                let mut kv = KvLayerF16::new(cfg.num_key_value_heads, cfg.head_dim, max_ctx, false);
                for x in kv.k.iter_mut().chain(kv.v.iter_mut()) {
                    *x = f32_to_f16_fast(rng.f32() * 3.0);
                }
                fp16_layers.push(LayerState::Kv(kv));
            }
            Qwen35HexLayerOff::SlidingAttn { cap, .. } => {
                let mut kv = KvLayerF16::new(cfg.num_key_value_heads, cfg.head_dim, cap, true);
                for x in kv.k.iter_mut().chain(kv.v.iter_mut()) {
                    *x = f32_to_f16_fast(rng.f32() * 3.0);
                }
                fp16_layers.push(LayerState::Kv(kv));
            }
            Qwen35HexLayerOff::ShortConv { conv_len, .. } => {
                fp16_layers.push(LayerState::Recurrent(RecurrentLayerState {
                    conv: vec![0.25; conv_len],
                    s: Vec::new(),
                }));
            }
            Qwen35HexLayerOff::DeltaNet { .. } => unreachable!(),
        }
    }
    let st_fp16 = HandoffState { arch: "qwen35".into(), pos, rope_delta: 0, layers: fp16_layers, logits: logits.clone() };
    let mut q8_from_fp16 = vec![0u8; q8_layout.total_bytes];
    import_qwen35_state_into_bytes(&q8_layout, &mut q8_from_fp16, max_ctx, &st_fp16).unwrap();
    let mut back_fp16 = HandoffState::default();
    export_qwen35_state_from_bytes(&q8_layout, &q8_from_fp16, pos, &logits, &mut back_fp16).unwrap();
    for (l, (sa, sb)) in st_fp16.layers.iter().zip(back_fp16.layers.iter()).enumerate() {
        if let (LayerState::Kv(src), LayerState::Kv(got)) = (sa, sb) {
            let live = got.live_range(pos);
            let mut q8_r = vec![0u32; src.cap * src.n_kv * src.head_dim / 4];
            let mut sc_r = vec![0u32; src.cap * src.n_kv * src.head_dim / 64];
            f16_head_major_to_q8g32(&src.k, src.n_kv, src.head_dim, src.cap, src.sliding, src.cap, src.sliding, live.clone(), &mut q8_r, &mut sc_r);
            let mut exp_k = vec![0u16; src.k.len()];
            q8g32_to_f16_head_major(&q8_r, &sc_r, src.n_kv, src.head_dim, src.cap, src.sliding, src.cap, src.sliding, live.clone(), &mut exp_k);
            for p in live {
                let ss = src.slot(p);
                let gs = got.slot(p);
                for h in 0..src.n_kv {
                    let so = src.offset(h, ss);
                    let go = got.offset(h, gs);
                    assert_eq!(&got.k[go..go + src.head_dim], &exp_k[so..so + src.head_dim], "K dequant l={l} h={h} p={p}");
                }
            }
        }
    }

    let f16_buf = vec![0u8; f16_layout.total_bytes];
    let f16_vhf = build_qwen35_hexagon_vhf_layers(&f16_layout, &f16_buf, pos).unwrap();
    let f16_view = VhfTransferView { arch: "qwen35", pos, rope_delta: 0, layers: &f16_vhf, logits: &[] };
    let sentinel_q8 = vec![0x3Cu8; q8_layout.total_bytes];
    let mut untouched_q8 = sentinel_q8.clone();
    assert!(import_qwen35_vhf_into_bytes(&q8_layout, &mut untouched_q8, max_ctx, &f16_view).is_err());
    assert_eq!(untouched_q8, sentinel_q8);

    let sentinel_f16 = vec![0xC3u8; f16_layout.total_bytes];
    let mut untouched_f16 = sentinel_f16.clone();
    assert!(import_qwen35_vhf_into_bytes(&f16_layout, &mut untouched_f16, max_ctx, &q8_view).is_err());
    assert_eq!(untouched_f16, sentinel_f16);
    assert!(import_qwen35_state_into_bytes(&f16_layout, &mut untouched_f16, max_ctx, &st_q8).is_err());
    assert_eq!(untouched_f16, sentinel_f16);
    let _ = kv_q8_scale_offset(2, 16, 128);
}

#[test]
fn qwen35_q8_sliding_rollback_restore_entries_exact() {
    use aegon_core::handoff::{KvFormat, kv_q8_scale_offset, kv_q8_tensor_bytes};
    use aegon_hexagon::qwen35_dsp::{SlidingRestoreLayer, build_sliding_restore_entries};

    let (n_kv, hd, cap) = (2usize, 128usize, 16usize);
    let kv_b = kv_q8_tensor_bytes(n_kv, cap, hd);
    let sn_b = kv_q8_tensor_bytes(n_kv, 1, hd);
    let sl = SlidingRestoreLayer {
        kv_k_off: 0,
        kv_v_off: kv_b.next_multiple_of(128) as u32,
        snap_k_off: 0,
        snap_v_off: sn_b.next_multiple_of(128) as u32,
        cap,
    };
    let state_len = (sl.kv_v_off as usize) + kv_b;
    let snap_len = (sl.snap_v_off as usize) + sn_b;

    let abs_pos = 19usize;
    let ring_slot = abs_pos % cap;
    let mut state = vec![0u8; state_len];
    for (i, b) in state.iter_mut().enumerate() {
        *b = ((i * 7 + 13) & 0xFF) as u8;
    }
    let original_state = state.clone();

    let mut snap = vec![0u8; snap_len];
    let kv_sc_off = kv_q8_scale_offset(n_kv, cap, hd);
    let sn_sc_off = kv_q8_scale_offset(n_kv, 1, hd);
    let sc_row_b = (hd / 32) * 2;
    for (kv_base, sn_base) in [(sl.kv_k_off as usize, sl.snap_k_off as usize), (sl.kv_v_off as usize, sl.snap_v_off as usize)] {
        for h in 0..n_kv {
            let kq = kv_base + (h * cap + ring_slot) * hd;
            let sq = sn_base + h * hd;
            snap[sq..sq + hd].copy_from_slice(&state[kq..kq + hd]);
            let ks = kv_base + kv_sc_off + (h * cap + ring_slot) * sc_row_b;
            let ss = sn_base + sn_sc_off + h * sc_row_b;
            snap[ss..ss + sc_row_b].copy_from_slice(&state[ks..ks + sc_row_b]);
            state[kq..kq + hd].fill(0xEE);
            state[ks..ks + sc_row_b].fill(0xDD);
        }
    }
    assert_ne!(state, original_state);

    let mut entries = Vec::new();
    build_sliding_restore_entries(&[sl], KvFormat::Q8G32, n_kv, hd, abs_pos, &mut entries);
    assert_eq!(entries.len(), n_kv * 4, "Q8 sliding restore emits 4 entries per head (K q+sc, V q+sc)");
    for e in &entries {
        let d = e.dst_off as usize;
        let s = e.src_off as usize;
        let n = e.n_bytes as usize;
        state[d..d + n].copy_from_slice(&snap[s..s + n]);
    }
    assert_eq!(state, original_state, "Q8 sliding rollback must restore state bit-for-bit");

    build_sliding_restore_entries(&[sl], KvFormat::Q8G32, n_kv, hd, cap - 1, &mut entries);
    assert!(entries.is_empty());

    build_sliding_restore_entries(&[sl], KvFormat::F16, n_kv, hd, abs_pos, &mut entries);
    assert_eq!(entries.len(), n_kv * 2);
}

#[test]
fn qwen35_lfm3_sliding_slack_handoff_restore_and_ram_delta() {
    use aegon_core::config::{ConvMixConfig, DenseLayerKind};
    use aegon_core::handoff::{KvFormat, KvLayerF16, KvLayerQ8, kv_q8_scale_offset, kv_q8_tensor_bytes};
    use aegon_hexagon::qwen35_dsp::{
        QWEN35_SW_SLACK, SlidingRestoreLayer, build_sliding_restore_entries,
        export_qwen35_state_q8_from_bytes, qwen35_sliding_kv_cap,
    };

    let mut cfg = synthetic_qwen35_config(24);
    cfg.num_hidden_layers = 24;
    cfg.hidden_size = 2048;
    cfg.intermediate_size = 7680;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 128;
    cfg.rotary_dim = 64;
    cfg.full_attention_interval = 0;
    cfg.gated_attention = false;
    let mut layer_kinds = vec![DenseLayerKind::ShortConv; 24];
    for &l in &[2usize, 6, 10, 14, 18, 22] {
        layer_kinds[l] = DenseLayerKind::FullAttn;
    }
    for &l in &[4usize, 8, 12, 16, 20] {
        layer_kinds[l] = DenseLayerKind::SlidingAttn;
    }
    cfg.conv_mix = Some(ConvMixConfig {
        layer_kinds,
        conv_kernel: 7,
        sliding_window: 256,
        sliding_rope_theta: 10_000.0,
        sandwich_norm: true,
        head_gate: true,
    });

    assert_eq!(qwen35_sliding_kv_cap(256, 2048), 256 + QWEN35_SW_SLACK);
    assert_eq!(qwen35_sliding_kv_cap(256, 320), 320);

    let max_ctx = 2048usize;
    let q8_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, KvFormat::Q8G32);
    let f16_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, max_ctx, KvFormat::F16);
    assert_eq!(q8_layout.sliding_window, 256);
    assert_eq!(q8_layout.sliding_kv_capacity(), 384);
    assert_eq!(f16_layout.sliding_kv_capacity(), 384);

    let sw_old_q8 = 5 * 2 * kv_q8_tensor_bytes(4, 256, 128);
    let sw_new_q8 = 5 * 2 * kv_q8_tensor_bytes(4, 384, 128);
    assert_eq!(sw_new_q8 - sw_old_q8, 696_320);
    let sw_old_f16 = 5 * 2 * (4 * 256 * 128 * 2);
    let sw_new_f16 = 5 * 2 * (4 * 384 * 128 * 2);
    assert_eq!(sw_new_f16 - sw_old_f16, 1_310_720);

    let mut rng = Lcg(0x51A0_2560);
    for &pos in &[200usize, 300usize, 1000usize] {
        let mut q8_layers = Vec::with_capacity(24);
        let mut f16_layers = Vec::with_capacity(24);
        for off in &q8_layout.layers {
            match *off {
                Qwen35HexLayerOff::FullAttn { .. } => {
                    let mut q = KvLayerQ8::new(4, 128, max_ctx, false);
                    for b in q.k.iter_mut().chain(q.v.iter_mut()) {
                        *b = (((rng.next_u32() % 255) as i32 - 127) as i8) as u8;
                    }
                    for s in q.k_sc.iter_mut().chain(q.v_sc.iter_mut()) {
                        *s = (0x3800 + (rng.next_u32() & 0x07FF)) as u16;
                    }
                    q8_layers.push(LayerState::KvQ8(q));

                    let mut f = KvLayerF16::new(4, 128, max_ctx, false);
                    for x in f.k.iter_mut().chain(f.v.iter_mut()) {
                        *x = (0x3800 + (rng.next_u32() & 0x07FF)) as u16;
                    }
                    f16_layers.push(LayerState::Kv(f));
                }
                Qwen35HexLayerOff::SlidingAttn { .. } => {
                    let mut q = KvLayerQ8::new(4, 128, 256, true);
                    for b in q.k.iter_mut().chain(q.v.iter_mut()) {
                        *b = (((rng.next_u32() % 255) as i32 - 127) as i8) as u8;
                    }
                    for s in q.k_sc.iter_mut().chain(q.v_sc.iter_mut()) {
                        *s = (0x3800 + (rng.next_u32() & 0x07FF)) as u16;
                    }
                    q8_layers.push(LayerState::KvQ8(q));

                    let mut f = KvLayerF16::new(4, 128, 256, true);
                    for x in f.k.iter_mut().chain(f.v.iter_mut()) {
                        *x = (0x3800 + (rng.next_u32() & 0x07FF)) as u16;
                    }
                    f16_layers.push(LayerState::Kv(f));
                }
                Qwen35HexLayerOff::ShortConv { conv_len, .. } => {
                    let conv: Vec<f32> = (0..conv_len).map(|_| rng.f32()).collect();
                    q8_layers.push(LayerState::Recurrent(RecurrentLayerState { conv: conv.clone(), s: Vec::new() }));
                    f16_layers.push(LayerState::Recurrent(RecurrentLayerState { conv, s: Vec::new() }));
                }
                Qwen35HexLayerOff::DeltaNet { .. } => unreachable!(),
            }
        }
        let st_q8 = HandoffState { arch: "qwen35".into(), pos, rope_delta: 0, layers: q8_layers, logits: Vec::new() };
        let mut q8_buf = vec![0x5Au8; q8_layout.total_bytes];
        import_qwen35_state_into_bytes(&q8_layout, &mut q8_buf, max_ctx, &st_q8).unwrap();

        let vhf = build_qwen35_hexagon_vhf_layers(&q8_layout, &q8_buf, pos).unwrap();
        let view = VhfTransferView { arch: "qwen35", pos, rope_delta: 0, layers: &vhf, logits: &[] };
        let mut q8_buf2 = vec![0xA5u8; q8_layout.total_bytes];
        import_qwen35_vhf_into_bytes(&q8_layout, &mut q8_buf2, max_ctx, &view).unwrap();

        let mut out_q8 = HandoffState::default();
        export_qwen35_state_q8_from_bytes(&q8_layout, &q8_buf2, pos, &[], &mut out_q8).unwrap();
        for (l, (sa, sb)) in st_q8.layers.iter().zip(out_q8.layers.iter()).enumerate() {
            if let (LayerState::KvQ8(a), LayerState::KvQ8(b)) = (sa, sb) {
                assert_eq!(a.cap, b.cap, "pos={pos} layer={l} exported sliding cap must stay canonical 256");
                let start = if b.sliding { pos.saturating_sub(b.cap) } else { 0 };
                let sc_per = 128 / 32;
                for h in 0..4 {
                    for p in start..pos {
                        let s = if b.sliding { p % b.cap } else { p };
                        let qo = (h * b.cap + s) * 128;
                        let so = (h * b.cap + s) * sc_per;
                        assert_eq!(&a.k[qo..qo + 128], &b.k[qo..qo + 128], "Q8 K pos={pos} l={l} h={h} p={p}");
                        assert_eq!(&a.v[qo..qo + 128], &b.v[qo..qo + 128], "Q8 V pos={pos} l={l} h={h} p={p}");
                        assert_eq!(&a.k_sc[so..so + sc_per], &b.k_sc[so..so + sc_per]);
                        assert_eq!(&a.v_sc[so..so + sc_per], &b.v_sc[so..so + sc_per]);
                    }
                }
            }
        }

        let st_f16 = HandoffState { arch: "qwen35".into(), pos, rope_delta: 0, layers: f16_layers, logits: Vec::new() };
        let mut f16_buf = vec![0x3Cu8; f16_layout.total_bytes];
        import_qwen35_state_into_bytes(&f16_layout, &mut f16_buf, max_ctx, &st_f16).unwrap();
        let mut out_f16 = HandoffState::default();
        export_qwen35_state_from_bytes(&f16_layout, &f16_buf, pos, &[], &mut out_f16).unwrap();
        for (l, (sa, sb)) in st_f16.layers.iter().zip(out_f16.layers.iter()).enumerate() {
            if let (LayerState::Kv(a), LayerState::Kv(b)) = (sa, sb) {
                assert_eq!(a.cap, b.cap, "F16 pos={pos} layer={l} exported sliding cap must stay canonical 256");
                for p in b.live_range(pos) {
                    let s = b.slot(p);
                    for h in 0..4 {
                        let o = b.offset(h, s);
                        assert_eq!(&a.k[o..o + 128], &b.k[o..o + 128], "F16 K pos={pos} l={l} h={h} p={p}");
                        assert_eq!(&a.v[o..o + 128], &b.v[o..o + 128], "F16 V pos={pos} l={l} h={h} p={p}");
                    }
                }
            }
        }

        if pos == 300 {
            let mut bad = st_q8.clone();
            bad.layers[4] = LayerState::KvQ8(KvLayerQ8::new(4, 128, 128, true));
            let sentinel = vec![0x77u8; q8_layout.total_bytes];
            let mut untouched = sentinel.clone();
            assert!(import_qwen35_state_into_bytes(&q8_layout, &mut untouched, max_ctx, &bad).is_err());
            assert_eq!(untouched, sentinel);
        }
    }

    let (n_kv, hd, cap) = (4usize, 128usize, 384usize);
    let kv_b = kv_q8_tensor_bytes(n_kv, cap, hd);
    let sn_b = kv_q8_tensor_bytes(n_kv, 1, hd);
    let sl = SlidingRestoreLayer {
        kv_k_off: 0,
        kv_v_off: kv_b.next_multiple_of(128) as u32,
        snap_k_off: 0,
        snap_v_off: sn_b.next_multiple_of(128) as u32,
        cap,
    };
    let mut entries = Vec::new();
    build_sliding_restore_entries(&[sl], KvFormat::Q8G32, n_kv, hd, 260, &mut entries);
    assert!(entries.is_empty(), "pos=260 < cap=384 has no ring overwrite");
    for &abs_pos in &[384usize, 385usize, 1000usize] {
        let ring_slot = abs_pos % cap;
        let mut state = vec![0u8; (sl.kv_v_off as usize) + kv_b];
        for (i, b) in state.iter_mut().enumerate() {
            *b = ((i * 11 + 3) & 0xFF) as u8;
        }
        let orig = state.clone();
        let mut snap = vec![0u8; (sl.snap_v_off as usize) + sn_b];
        let kv_sc = kv_q8_scale_offset(n_kv, cap, hd);
        let sn_sc = kv_q8_scale_offset(n_kv, 1, hd);
        let sc_row = (hd / 32) * 2;
        for (kb, sb) in [(sl.kv_k_off as usize, sl.snap_k_off as usize), (sl.kv_v_off as usize, sl.snap_v_off as usize)] {
            for h in 0..n_kv {
                let kq = kb + (h * cap + ring_slot) * hd;
                let sq = sb + h * hd;
                snap[sq..sq + hd].copy_from_slice(&state[kq..kq + hd]);
                let ks = kb + kv_sc + (h * cap + ring_slot) * sc_row;
                let ss = sb + sn_sc + h * sc_row;
                snap[ss..ss + sc_row].copy_from_slice(&state[ks..ks + sc_row]);
                state[kq..kq + hd].fill(0xAA);
                state[ks..ks + sc_row].fill(0x55);
            }
        }
        build_sliding_restore_entries(&[sl], KvFormat::Q8G32, n_kv, hd, abs_pos, &mut entries);
        assert_eq!(entries.len(), n_kv * 4);
        for e in &entries {
            state[e.dst_off as usize..e.dst_off as usize + e.n_bytes as usize]
                .copy_from_slice(&snap[e.src_off as usize..e.src_off as usize + e.n_bytes as usize]);
        }
        assert_eq!(state, orig, "Q8 slack ring restore mismatch at abs_pos={abs_pos}");
    }
}

#[test]
fn qwen35_max_hexagon_ctx_boundary_checks() {
    use aegon_core::handoff::KvFormat;
    use aegon_hexagon::qwen35_dsp::{
        dsp_lm_head_max_ctx, estimate_qwen35_moe_expert_slots, max_hexagon_ctx,
        planned_qwen35_hexagon_bytes_with_format, qwen35_snap_budget_bytes_with_format,
    };
    use aegon_hexagon::{HEXAGON_MAX_CTX_FP, HEXAGON_MAX_CTX_Q8};

    for fname in [
        "granite-4.2-3b-q4.aegon",
        "granite-4.2-3b-q3m.aegon",
        "minicpm5-2b-q4.aegon",
        "lfm3-1.7b-q4.aegon",
        "minicpm5-15b-q3m.aegon",
        "lfm2.5-8b-q4.aegon",
        "unsloth/Qwen3.5-2B-Q4_K_M.gguf",
        "unsloth/Qwen3.5-4B-Q4_K_M.gguf",
    ] {
        let p = Path::new("/srv/code/aegon/.local/models").join(fname);
        if !p.exists() {
            continue;
        }
        let ws = WeightSource::open(&p).unwrap();
        let ctx_fp = max_hexagon_ctx(&ws, KvFormat::F16, 0).unwrap();
        let ctx_q8 = max_hexagon_ctx(&ws, KvFormat::Q8G32, 0).unwrap();
        let lm_fp = dsp_lm_head_max_ctx(&ws, KvFormat::F16).unwrap();
        let lm_q8 = dsp_lm_head_max_ctx(&ws, KvFormat::Q8G32).unwrap();
        assert_eq!(ctx_fp % 256, 0, "{fname} fp not multiple of 256");
        assert_eq!(ctx_q8 % 256, 0, "{fname} q8 not multiple of 256");
        assert_eq!(lm_fp % 256, 0, "{fname} lm_fp not multiple of 256");
        assert_eq!(lm_q8 % 256, 0, "{fname} lm_q8 not multiple of 256");
        assert!(lm_fp <= ctx_fp, "{fname} lm_fp ({lm_fp}) > ctx_fp ({ctx_fp})");
        assert!(lm_q8 <= ctx_q8, "{fname} lm_q8 ({lm_q8}) > ctx_q8 ({ctx_q8})");
        assert!(ctx_fp <= HEXAGON_MAX_CTX_FP, "{fname} fp exceeded 16384");
        assert!(ctx_q8 <= HEXAGON_MAX_CTX_Q8, "{fname} q8 exceeded 65536");
        assert!(ctx_q8 >= ctx_fp, "{fname} q8 ({ctx_q8}) < fp ({ctx_fp})");
        if ctx_q8 < HEXAGON_MAX_CTX_Q8 {
            let over_ctx = ctx_q8 + 256;
            let err = aegon_hexagon::qwen35_dsp::Qwen35HexagonModel::load(ws.clone(), "/nonexistent", over_ctx)
                .err()
                .expect("Qwen35 load with max_ctx > max_fit must fail before FastRPC");
            assert!(err.contains(&over_ctx.to_string()), "{fname}: err must name requested {over_ctx}: {err}");
            assert!(err.contains(&ctx_q8.to_string()), "{fname}: err must name max_fit {ctx_q8}: {err}");
        }
        if let Some((slots_2k_fp, _, _)) = estimate_qwen35_moe_expert_slots(&ws, 2048, KvFormat::F16).unwrap() {
            let (slots_2k_q8, _, _) = estimate_qwen35_moe_expert_slots(&ws, 2048, KvFormat::Q8G32).unwrap().unwrap();
            assert!(slots_2k_q8 >= slots_2k_fp, "{fname}: 2K Q8 slots ({slots_2k_q8}) < 2K FP slots ({slots_2k_fp})");
            assert_eq!(lm_fp, ctx_fp, "{fname} MoE must always try DSP lm_head in fp");
            assert_eq!(lm_q8, ctx_q8, "{fname} MoE must always try DSP lm_head in q8");
        }
    }

    let q4b_path = Path::new("/srv/code/aegon/.local/models/unsloth/Qwen3.5-4B-Q4_K_M.gguf");
    if q4b_path.exists() {
        let ws = WeightSource::open(q4b_path).unwrap();
        let cfg = ws.load_qwen35_config().unwrap();
        let lm_name = if cfg.tie_word_embeddings { "token_embd.weight" } else { "output.weight" };
        let lm_bytes = ((ws.q4_soa_size_bytes(lm_name).unwrap() as u64) + 4095) & !4095;
        let state_snap = |ctx: usize, fmt: KvFormat| -> u64 {
            let st = Qwen35HexStateLayout::from_config_with_format(&cfg, ctx, fmt);
            let (_, _, snap) = qwen35_snap_budget_bytes_with_format(&cfg, ctx, fmt);
            let st_aligned = ((st.total_bytes as u64) + 4095) & !4095;
            st_aligned + snap
        };
        assert_eq!(dsp_lm_head_max_ctx(&ws, KvFormat::F16).unwrap(), 16384);
        assert_eq!(dsp_lm_head_max_ctx(&ws, KvFormat::Q8G32).unwrap(), 32768);
        let ctx_q8 = max_hexagon_ctx(&ws, KvFormat::Q8G32, 0).unwrap();
        let p_fp_2k = planned_qwen35_hexagon_bytes_with_format(&ws, 2048, KvFormat::F16).unwrap();
        let p_q8_2k = planned_qwen35_hexagon_bytes_with_format(&ws, 2048, KvFormat::Q8G32).unwrap();
        let p_q8_32k = planned_qwen35_hexagon_bytes_with_format(&ws, 32768, KvFormat::Q8G32).unwrap();
        let p_q8_max = planned_qwen35_hexagon_bytes_with_format(&ws, ctx_q8, KvFormat::Q8G32).unwrap();
        let base_fp_2k = p_fp_2k - state_snap(2048, KvFormat::F16);
        let base_q8_2k = p_q8_2k - state_snap(2048, KvFormat::Q8G32);
        let base_q8_32k = p_q8_32k - state_snap(32768, KvFormat::Q8G32);
        let base_q8_max = p_q8_max - state_snap(ctx_q8, KvFormat::Q8G32);
        assert_eq!(base_q8_2k, base_fp_2k, "Qwen3.5-4B Q8@2048 must plan WITH lm_head");
        assert_eq!(base_q8_32k, base_fp_2k, "Qwen3.5-4B Q8@32768 must plan WITH lm_head");
        assert_eq!(
            base_fp_2k - base_q8_max,
            lm_bytes,
            "Qwen3.5-4B Q8@{ctx_q8} must drop lm_head ({lm_bytes} B)"
        );
        let ctx_res = max_hexagon_ctx(&ws, KvFormat::Q8G32, 64 * 1024 * 1024).unwrap();
        assert!(
            ctx_res > 0 && ctx_res < ctx_q8,
            "Qwen3.5-4B with 64 MiB drafter reserve must stay > 0 and < {ctx_q8}, got {ctx_res}"
        );
    }
}
