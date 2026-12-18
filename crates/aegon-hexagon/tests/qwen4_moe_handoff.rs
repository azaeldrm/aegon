use std::time::Instant;

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::format::DATA_ALIGN;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, LayerState, RecurrentLayerState, f32_to_f16_fast,
};
use aegon_core::quant::f16_to_f32;
use aegon_hexagon::qwen4_moe_dsp::{
    QWEN4_MOE_HANDOFF_ARCH, Qwen4MoeHexLayerOff, Qwen4MoeHexStateLayout, Qwen4MoePleState,
    export_qwen4_moe_state_from_bytes, import_qwen4_moe_state_into_bytes,
};

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn synthetic_qwen4_moe_cfg(num_layers: usize, with_ple: bool) -> Qwen4MoeConfig {
    // 3:1 DeltaNet : FullAttn pattern (every 4th layer is full attention)
    let recurrent_layers: Vec<bool> = (0..num_layers).map(|l| (l + 1) % 4 != 0).collect();
    Qwen4MoeConfig {
        vocab_size: 1024,
        hidden_size: 256,
        num_hidden_layers: num_layers,
        hc_count: 4,
        hc_lowrank: 64,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers,
        indexer_n_heads: 4,
        indexer_head_dim: 64,
        indexer_budget: 2048,
        indexer_compress_ratio: 16,
        ssm_conv_kernel: 4,
        ssm_state_size: 128,
        ssm_num_k_heads: 4,
        ssm_num_v_heads: 8,
        ssm_inner_size: 1024,
        num_experts: 32,
        num_experts_per_tok: 4,
        moe_intermediate_size: 256,
        shared_expert_intermediate_size: 256,
        ple_layers: if with_ple { vec![1] } else { vec![] },
        ple_ngram_size: 3,
        ple_heads_per_ngram: 8,
        ple_head_dim: 64,
        ple_conv_kernel: 4,
        ple_eos_token_id: 248_044,
        ple_layer_multipliers: vec![1, 2, 3],
        ple_head_offsets: vec![0; 16],
        ple_head_vocab_sizes: vec![1024; 16],
        tie_word_embeddings: false,
        eos_token_ids: vec![248_044],
    }
}

fn qwen4_35b_like_cfg() -> Qwen4MoeConfig {
    let recurrent_layers: Vec<bool> = (0..40).map(|l| (l + 1) % 4 != 0).collect();
    Qwen4MoeConfig {
        vocab_size: 248_320,
        hidden_size: 2048,
        num_hidden_layers: 40,
        hc_count: 4,
        hc_lowrank: 128,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers,
        indexer_n_heads: 4,
        indexer_head_dim: 64,
        indexer_budget: 2048,
        indexer_compress_ratio: 16,
        ssm_conv_kernel: 4,
        ssm_state_size: 128,
        ssm_num_k_heads: 16,
        ssm_num_v_heads: 32,
        ssm_inner_size: 4096,
        num_experts: 256,
        num_experts_per_tok: 8,
        moe_intermediate_size: 512,
        shared_expert_intermediate_size: 512,
        ple_layers: vec![1],
        ple_ngram_size: 3,
        ple_heads_per_ngram: 8,
        ple_head_dim: 128,
        ple_conv_kernel: 4,
        ple_eos_token_id: 248_044,
        ple_layer_multipliers: vec![1, 2, 3],
        ple_head_offsets: vec![0; 16],
        ple_head_vocab_sizes: vec![1024; 16],
        tie_word_embeddings: false,
        eos_token_ids: vec![248_044, 248_046],
    }
}

fn build_patterned_state(
    cfg: &Qwen4MoeConfig,
    kv_cap: usize,
    pos: usize,
    prev_tokens: [u32; 2],
) -> HandoffState {
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
    let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
    let mut rng = Lcg(0xDEAD_BEEF_9001_CAFE);

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers + usize::from(!cfg.ple_layers.is_empty()));
    for l in 0..cfg.num_hidden_layers {
        if cfg.is_recurrent(l) {
            let conv: Vec<f32> = (0..conv_len).map(|_| rng.f32() * 3.0).collect();
            let s: Vec<f32> = (0..s_len).map(|_| rng.f32() * 0.5).collect();
            layers.push(LayerState::Recurrent(RecurrentLayerState { conv, s }));
        } else {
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
        }
    }
    if !cfg.ple_layers.is_empty() {
        let state_len = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
        let ple_conv: Vec<f32> = (0..state_len * cfg.hc_hidden_size())
            .map(|_| rng.f32() * 2.0)
            .collect();
        let ple_prev_f32 = vec![
            ((prev_tokens[0] >> 16) & 0xFFFF) as f32,
            (prev_tokens[0] & 0xFFFF) as f32,
            ((prev_tokens[1] >> 16) & 0xFFFF) as f32,
            (prev_tokens[1] & 0xFFFF) as f32,
        ];
        layers.push(LayerState::Recurrent(RecurrentLayerState {
            conv: ple_conv,
            s: ple_prev_f32,
        }));
    }
    let logits: Vec<f32> = (0..cfg.vocab_size).map(|_| rng.f32() * 10.0).collect();
    HandoffState {
        arch: QWEN4_MOE_HANDOFF_ARCH.to_string(),
        pos,
        rope_delta: 0,
        layers,
        logits,
    }
}

#[test]
fn qwen4_moe_hexagon_layout_and_roundtrip_with_ple_and_ring_rotation() {
    let cfg = synthetic_qwen4_moe_cfg(8, true); // 6 DeltaNet + 2 FullAttn + PLE
    let pos = 137usize;
    let vk_cap = 512usize;
    let hex_cap = 256usize;
    let prev_tokens = [248_044u32, 0x0123_4567u32]; // verifies full 32-bit u32 preservation

    let src = build_patterned_state(&cfg, vk_cap, pos, prev_tokens);
    let layout = Qwen4MoeHexStateLayout::from_config(&cfg, hex_cap);

    // Alignment invariants matching build_state_and_snap_layout
    assert_eq!(layout.total_bytes % 4096, 0);
    assert!(layout.has_ple);
    assert_eq!(layout.expected_handoff_slots(), 9);
    for off in &layout.layers {
        match *off {
            Qwen4MoeHexLayerOff::FullAttn { k_off, v_off } => {
                assert_eq!(k_off % DATA_ALIGN as usize, 0);
                assert_eq!(v_off % DATA_ALIGN as usize, 0);
            }
            Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off } => {
                assert_eq!(conv_off % DATA_ALIGN as usize, 0);
                assert_eq!(s_off % DATA_ALIGN as usize, 0);
            }
        }
    }

    let mut hex_buf = vec![0xEEu8; layout.total_bytes];
    let mut ple = Some(Qwen4MoePleState::new(
        cfg.ple_eos_token_id,
        layout.ple_state_len,
        layout.ple_dilation,
        layout.ple_hc_hs,
    ));
    import_qwen4_moe_state_into_bytes(&layout, &mut hex_buf, &mut ple, hex_cap, &src).unwrap();

    // Verify native Hexagon FP32 slot-major KV layout: [kv_cap][n_kv][head_dim]
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let kv_dim = n_kv * hd;
    for (l, (off, ls)) in layout.layers.iter().zip(src.layers.iter()).enumerate() {
        match (off, ls) {
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                for p in [0usize, 1, 63, pos - 1] {
                    for h in 0..n_kv {
                        for d in [0usize, 31, 128, hd - 1] {
                            let bo_k = k_off + (p * kv_dim + h * hd + d) * 4;
                            let bo_v = v_off + (p * kv_dim + h * hd + d) * 4;
                            let got_k = f32::from_le_bytes(hex_buf[bo_k..bo_k + 4].try_into().unwrap());
                            let got_v = f32::from_le_bytes(hex_buf[bo_v..bo_v + 4].try_into().unwrap());
                            let exp_k = f16_to_f32(kv.k[kv.offset(h, p) + d]);
                            let exp_v = f16_to_f32(kv.v[kv.offset(h, p) + d]);
                            assert_eq!(got_k.to_bits(), exp_k.to_bits(), "K l={l} p={p} h={h} d={d}");
                            assert_eq!(got_v.to_bits(), exp_v.to_bits(), "V l={l} p={p} h={h} d={d}");
                        }
                    }
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                let bo_c = conv_off + (r.conv.len() - 1) * 4;
                let got_c = f32::from_le_bytes(hex_buf[bo_c..bo_c + 4].try_into().unwrap());
                assert_eq!(got_c.to_bits(), r.conv[r.conv.len() - 1].to_bits(), "conv l={l}");
                let bo_s = s_off + (r.s.len() - 1) * 4;
                let got_s = f32::from_le_bytes(hex_buf[bo_s..bo_s + 4].try_into().unwrap());
                assert_eq!(got_s.to_bits(), r.s[r.s.len() - 1].to_bits(), "s l={l}");
            }
            _ => panic!("layer mismatch at {l}"),
        }
    }

    // Verify PLE state & ring-buffer rotation invariance on export:
    // Rotate ple.conv_hist by shift=5 and set ring_pos=5; export must linearize back identically!
    let ple_mut = ple.as_mut().unwrap();
    assert_eq!(ple_mut.prev_tokens, prev_tokens);
    assert_eq!(ple_mut.ring_pos, 0);
    let st_len = ple_mut.state_len;
    let hc_hs = layout.ple_hc_hs;
    let orig_conv = ple_mut.conv_hist.clone();
    let shift = 5usize;
    for i in 0..st_len {
        let dst_row = (shift + i) % st_len;
        ple_mut.conv_hist[dst_row * hc_hs..(dst_row + 1) * hc_hs]
            .copy_from_slice(&orig_conv[i * hc_hs..(i + 1) * hc_hs]);
    }
    ple_mut.ring_pos = shift;

    let mut exported = HandoffState::default();
    export_qwen4_moe_state_from_bytes(
        &layout,
        &hex_buf,
        ple.as_ref(),
        pos,
        &src.logits,
        &mut exported,
    )
    .unwrap();

    assert_eq!(exported.arch, QWEN4_MOE_HANDOFF_ARCH);
    assert_eq!(exported.pos, pos);
    assert_eq!(exported.layers.len(), src.layers.len());
    for (a, b) in src.logits.iter().zip(exported.logits.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (l, (s_ls, e_ls)) in src.layers.iter().zip(exported.layers.iter()).enumerate() {
        match (s_ls, e_ls) {
            (LayerState::Kv(skv), LayerState::Kv(ekv)) => {
                assert_eq!(ekv.cap, hex_cap);
                assert!(!ekv.sliding);
                for h in 0..n_kv {
                    for p in 0..pos {
                        let so = skv.offset(h, p);
                        let eo = ekv.offset(h, p);
                        assert_eq!(
                            &skv.k[so..so + hd],
                            &ekv.k[eo..eo + hd],
                            "KV K roundtrip mismatch l={l} h={h} p={p}"
                        );
                        assert_eq!(
                            &skv.v[so..so + hd],
                            &ekv.v[eo..eo + hd],
                            "KV V roundtrip mismatch l={l} h={h} p={p}"
                        );
                    }
                }
            }
            (LayerState::Recurrent(sr), LayerState::Recurrent(er)) => {
                assert_eq!(sr.conv.len(), er.conv.len());
                assert_eq!(sr.s.len(), er.s.len());
                for (a, b) in sr.conv.iter().zip(er.conv.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "recurrent conv mismatch slot={l}");
                }
                for (a, b) in sr.s.iter().zip(er.s.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "recurrent s mismatch slot={l}");
                }
            }
            _ => panic!("layer variant mismatch slot={l}"),
        }
    }
}

#[test]
fn qwen4_moe_hexagon_import_errors_leave_buffer_and_ple_unchanged() {
    let cfg = synthetic_qwen4_moe_cfg(4, true);
    let layout = Qwen4MoeHexStateLayout::from_config(&cfg, 128);
    let sentinel = 0xA5u8;
    let mut buf = vec![sentinel; layout.total_bytes];
    let orig_ple = Qwen4MoePleState {
        prev_tokens: [7, 11],
        conv_hist: vec![42.0f32; layout.ple_state_len * layout.ple_hc_hs],
        ring_pos: 3,
        state_len: layout.ple_state_len,
        dilation: layout.ple_dilation,
    };
    let mut ple = Some(orig_ple.clone());
    let good = build_patterned_state(&cfg, 256, 20, [100, 200]);

    let check_err = |bad: &HandoffState, sess_cap: usize, buf: &mut [u8], ple: &mut Option<Qwen4MoePleState>| {
        assert!(import_qwen4_moe_state_into_bytes(&layout, buf, ple, sess_cap, bad).is_err());
        assert!(buf.iter().all(|&b| b == sentinel), "state_bytes mutated on error");
        assert_eq!(ple.as_ref().unwrap(), &orig_ple, "ple_state mutated on error");
    };

    // 1. Arch mismatch
    let mut bad = good.clone();
    bad.arch = "qwen35".into();
    check_err(&bad, 128, &mut buf, &mut ple);

    // 2. pos exceeds model kv_capacity
    let mut bad = good.clone();
    bad.pos = 129;
    check_err(&bad, 256, &mut buf, &mut ple);

    // 3. pos exceeds session_max_ctx
    check_err(&good, 10, &mut buf, &mut ple);

    // 4. Missing PLE slot
    let mut bad = good.clone();
    bad.layers.pop();
    check_err(&bad, 128, &mut buf, &mut ple);

    // 5. Wrong layer kind (DeltaNet slot given Kv)
    let mut bad = good.clone();
    bad.layers[0] = bad.layers[3].clone();
    check_err(&bad, 128, &mut buf, &mut ple);

    // 6. Sliding flag set on FullAttn
    let mut bad = good.clone();
    if let LayerState::Kv(kv) = &mut bad.layers[3] {
        kv.sliding = true;
    }
    check_err(&bad, 128, &mut buf, &mut ple);

    // 7. Invalid PLE prev_tokens encoding (NaN / out of u16 range / fractional)
    for bad_val in [f32::NAN, -1.0, 65536.0, 1.5] {
        let mut bad = good.clone();
        if let LayerState::Recurrent(r) = bad.layers.last_mut().unwrap() {
            r.s[0] = bad_val;
        }
        check_err(&bad, 128, &mut buf, &mut ple);
    }

    // 8. Wrong logits len
    let mut bad = good.clone();
    bad.logits.pop();
    check_err(&bad, 128, &mut buf, &mut ple);
}

#[test]
fn qwen4_moe_35b_scale_hexagon_roundtrip_and_timing() {
    let cfg = qwen4_35b_like_cfg();
    let pos = 731usize;
    let kv_cap = 2048usize;
    let layout = Qwen4MoeHexStateLayout::from_config(&cfg, kv_cap);

    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
    let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
    let ple_conv_len = layout.ple_state_len * layout.ple_hc_hs;

    let mut layers = Vec::with_capacity(41);
    for l in 0..cfg.num_hidden_layers {
        if cfg.is_recurrent(l) {
            let mut conv = vec![0.0f32; conv_len];
            let mut s = vec![0.0f32; s_len];
            conv[0] = (l as f32) + 0.25;
            conv[conv_len - 1] = -(l as f32) - 0.5;
            s[0] = (l as f32) * 0.125;
            s[s_len - 1] = -(l as f32) * 0.0625;
            layers.push(LayerState::Recurrent(RecurrentLayerState { conv, s }));
        } else {
            let mut kv = KvLayerF16::new(n_kv, hd, kv_cap, false);
            for h in 0..n_kv {
                for p in 0..pos {
                    let o = kv.offset(h, p);
                    kv.k[o] = ((l * 13 + h * 7 + p) & 0x3fff) as u16;
                    kv.v[o + hd - 1] = ((l * 23 + h * 5 + p) & 0x3fff) as u16;
                }
            }
            layers.push(LayerState::Kv(kv));
        }
    }
    let mut ple_conv = vec![0.0f32; ple_conv_len];
    ple_conv[0] = 1.75;
    ple_conv[ple_conv_len - 1] = -2.25;
    layers.push(LayerState::Recurrent(RecurrentLayerState {
        conv: ple_conv,
        s: vec![3.0, 51436.0, 0.0, 1234.0], // [248044, 1234]
    }));

    let state = HandoffState {
        arch: QWEN4_MOE_HANDOFF_ARCH.to_string(),
        pos,
        rope_delta: 0,
        layers,
        logits: vec![0.25f32; cfg.vocab_size],
    };

    let mut hex_buf = vec![0u8; layout.total_bytes];
    let mut ple = Some(Qwen4MoePleState::new(
        cfg.ple_eos_token_id,
        layout.ple_state_len,
        layout.ple_dilation,
        layout.ple_hc_hs,
    ));

    // Warm up + measure import
    import_qwen4_moe_state_into_bytes(&layout, &mut hex_buf, &mut ple, kv_cap, &state).unwrap();
    let t0 = Instant::now();
    import_qwen4_moe_state_into_bytes(&layout, &mut hex_buf, &mut ple, kv_cap, &state).unwrap();
    let import_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Warm up + measure export
    let mut out = HandoffState::default();
    export_qwen4_moe_state_from_bytes(&layout, &hex_buf, ple.as_ref(), pos, &state.logits, &mut out)
        .unwrap();
    let t1 = Instant::now();
    export_qwen4_moe_state_from_bytes(&layout, &hex_buf, ple.as_ref(), pos, &state.logits, &mut out)
        .unwrap();
    let export_ms = t1.elapsed().as_secs_f64() * 1e3;

    let live_kv_fp16_bytes = 10 * 2 * n_kv * pos * hd * 2;
    let live_kv_fp32_bytes = 10 * 2 * n_kv * pos * hd * 4;
    let dn_bytes = 30 * (conv_len + s_len) * 4;
    let ple_bytes = ple_conv_len * 4 + 8;
    let logits_bytes = cfg.vocab_size * 4;
    eprintln!(
        "[qwen4-35b-hex pos={pos}] host import={import_ms:.2}ms export={export_ms:.2}ms | hex_state_buf={:.2}MiB live_kv_f16={:.2}MiB (hex_f32={:.2}MiB) deltanet={:.2}MiB ple={:.2}KiB logits={:.2}MiB",
        layout.total_bytes as f64 / (1024.0 * 1024.0),
        live_kv_fp16_bytes as f64 / (1024.0 * 1024.0),
        live_kv_fp32_bytes as f64 / (1024.0 * 1024.0),
        dn_bytes as f64 / (1024.0 * 1024.0),
        ple_bytes as f64 / 1024.0,
        logits_bytes as f64 / (1024.0 * 1024.0),
    );

    assert_eq!(ple.as_ref().unwrap().prev_tokens, [248_044, 1234]);
    for (l, (a, b)) in state.layers.iter().zip(out.layers.iter()).enumerate() {
        match (a, b) {
            (LayerState::Kv(akv), LayerState::Kv(bkv)) => {
                for h in 0..n_kv {
                    for p in [0usize, 1, 255, pos - 1] {
                        let ao = akv.offset(h, p);
                        let bo = bkv.offset(h, p);
                        assert_eq!(&akv.k[ao..ao + hd], &bkv.k[bo..bo + hd], "K l={l} h={h} p={p}");
                        assert_eq!(&akv.v[ao..ao + hd], &bkv.v[bo..bo + hd], "V l={l} h={h} p={p}");
                    }
                }
            }
            (LayerState::Recurrent(ar), LayerState::Recurrent(br)) => {
                assert_eq!(ar.conv[0].to_bits(), br.conv[0].to_bits(), "conv[0] slot={l}");
                assert_eq!(
                    ar.conv[ar.conv.len() - 1].to_bits(),
                    br.conv[br.conv.len() - 1].to_bits(),
                    "conv[last] slot={l}"
                );
                assert_eq!(ar.s[0].to_bits(), br.s[0].to_bits(), "s[0] slot={l}");
                assert_eq!(
                    ar.s[ar.s.len() - 1].to_bits(),
                    br.s[br.s.len() - 1].to_bits(),
                    "s[last] slot={l}"
                );
            }
            _ => panic!("layer mismatch slot={l}"),
        }
    }
}
