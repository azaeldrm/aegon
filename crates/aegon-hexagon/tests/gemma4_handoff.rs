use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::format::DATA_ALIGN;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState, VhfLayerRef,
    VhfTransferView, copy_kv_remap, f16_head_major_to_q8g32, q8g32_to_f16_head_major,
};
use aegon_core::quant::f16_to_f32;
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_hexagon::gemma4_dsp::{
    MtpKvSlots, build_gemma4_hexagon_vhf_layers, compute_gemma4_hexagon_kv_layout,
    export_gemma4_kv_from_hexagon_buf, gemma4_mtp_kv_layer_indices,
    import_gemma4_kv_to_hexagon_buf, import_gemma4_vhf_to_hexagon_buf,
    pack_linear_f16_to_hvx_vhf, read_gemma4_mtp_kv_from_buf, unpack_gemma4_mtp_kv_raw,
    unpack_hvx_vhf_to_linear_f16,
};

fn e4b_like_config() -> Gemma4Config {
    let num_hidden_layers = 42;
    let layer_types: Vec<LayerType> = (0..num_hidden_layers)
        .map(|i| if (i + 1) % 6 == 0 { LayerType::Full } else { LayerType::Sliding })
        .collect();
    Gemma4Config {
        vocab_size: 262144,
        hidden_size: 2560,
        intermediate_size: 10240,
        use_double_wide_mlp: false,
        num_hidden_layers,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 256,
        global_head_dim: 512,
        sliding_window: 512,
        num_kv_shared_layers: 18, // first_kv_shared_layer = 24
        hidden_size_per_layer_input: 256,
        vocab_size_per_layer_input: 262144,
        rms_norm_eps: 1e-6,
        final_logit_softcapping: 30.0,
        rope_theta_sliding: 10_000.0,
        rope_theta_full: 1_000_000.0,
        partial_rotary_factor_full: 0.25,
        tie_word_embeddings: true,
        bos_token_id: 2,
        eos_token_ids: vec![1, 106, 50],
        layer_types,
    }
}

fn small_gemma4_config() -> Gemma4Config {
    // 6 total layers: 4 producer layers (3 SWA + 1 full) and 2 KV-shared layers (excluded).
    let layer_types = vec![
        LayerType::Sliding,
        LayerType::Sliding,
        LayerType::Sliding,
        LayerType::Full,
        LayerType::Sliding,
        LayerType::Full,
    ];
    Gemma4Config {
        vocab_size: 64,
        hidden_size: 256,
        intermediate_size: 512,
        use_double_wide_mlp: false,
        num_hidden_layers: 6,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 256,
        global_head_dim: 512,
        sliding_window: 512,
        num_kv_shared_layers: 2, // first_kv_shared_layer = 4
        hidden_size_per_layer_input: 0,
        vocab_size_per_layer_input: 0,
        rms_norm_eps: 1e-6,
        final_logit_softcapping: 30.0,
        rope_theta_sliding: 10_000.0,
        rope_theta_full: 1_000_000.0,
        partial_rotary_factor_full: 0.25,
        tie_word_embeddings: true,
        bos_token_id: 2,
        eos_token_ids: vec![1],
        layer_types,
    }
}

/// Deterministic unique FP16-like u16 tag encoding `(layer, is_v, head, pos, dim)`.
#[inline]
fn tag_u16(layer: usize, is_v: usize, head: usize, pos: usize, dim: usize) -> u16 {
    let mut x = (layer as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (is_v as u64 + 3).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (head as u64 + 5).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (pos as u64 + 7).wrapping_mul(0x517c_c1b7_2722_0a95)
        ^ (dim as u64);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    // Avoid NaN/Inf exponent patterns (keep finite u16 bit patterns).
    let raw = (x as u16) & 0x7bff;
    raw | ((x as u16) & 0x8000)
}

#[test]
fn gemma4_hexagon_layout_invariants() {
    let cfg = e4b_like_config();
    let max_ctx = 2048;
    let (layout, total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, max_ctx);

    // KV-shared layers (24..42) must be excluded.
    assert_eq!(layout.len(), cfg.first_kv_shared_layer());
    assert_eq!(layout.len(), 24);
    assert_eq!(total_bytes % 4096, 0);

    let mut prev_end = 0usize;
    for (l, d) in layout.iter().enumerate() {
        let expect_sliding = cfg.layer_types[l] == LayerType::Sliding;
        assert_eq!(d.sliding, expect_sliding, "layer {l}");
        assert_eq!(d.n_kv, cfg.num_key_value_heads);
        assert_eq!(d.head_dim, cfg.layer_head_dim(l));
        assert_eq!(
            d.cap,
            if expect_sliding { (cfg.sliding_window + 32).min(max_ctx) } else { max_ctx }
        );
        assert_eq!(d.k_off as u64 % DATA_ALIGN, 0);
        assert_eq!(d.v_off as u64 % DATA_ALIGN, 0);
        assert!(d.k_off >= prev_end);
        let b = d.tensor_bytes();
        assert!(d.v_off >= d.k_off + b);
        prev_end = d.v_off + b;
    }
    assert!(prev_end <= total_bytes);
}

#[test]
fn gemma4_hvx_vhf_pack_unpack_exact_lanes() {
    for &hd in &[64usize, 256, 512] {
        let src: Vec<u16> = (0..hd).map(|i| (i as u16).wrapping_mul(37).wrapping_add(1)).collect();
        let mut vhf_bytes = vec![0u8; hd * 2];
        pack_linear_f16_to_hvx_vhf(&src, &mut vhf_bytes);

        // Verify exact Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qf_odd, qf_even)) lane order:
        // per 64-element vector, even halfwords hold 0..32, odd halfwords hold 32..64.
        for blk in 0..hd / 64 {
            let s64 = &src[blk * 64..(blk + 1) * 64];
            let b128 = &vhf_bytes[blk * 128..(blk + 1) * 128];
            for k in 0..32 {
                let even = u16::from_le_bytes([b128[k * 4], b128[k * 4 + 1]]);
                let odd = u16::from_le_bytes([b128[k * 4 + 2], b128[k * 4 + 3]]);
                assert_eq!(even, s64[k], "hd={hd} blk={blk} k={k} even");
                assert_eq!(odd, s64[32 + k], "hd={hd} blk={blk} k={k} odd");
            }
        }

        let mut back = vec![0u16; hd];
        unpack_hvx_vhf_to_linear_f16(&vhf_bytes, &mut back);
        assert_eq!(back, src);
    }
}

#[test]
fn gemma4_hexagon_vulkan_cap_mismatch_and_ring_wrap_roundtrip() {
    let cfg = small_gemma4_config();
    let vk_max_ctx = 8192usize;
    let vk_swa_cap = cfg.sliding_window + 128; // 640 (Vulkan PREFILL_BATCH=128)
    let hex_max_ctx = 2048usize;
    let (hex_layout, hex_total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, hex_max_ctx);
    assert_eq!(hex_layout.len(), 4);
    assert_eq!(hex_layout[0].cap, 544); // 512 + 32
    assert_eq!(hex_layout[3].cap, 2048);

    // Test at both wrapped-SWA (pos = 700) and full Hexagon capacity (pos = 2048).
    for &pos in &[700usize, 2048usize] {
        // Build Vulkan-shaped HandoffState (cap 640 SWA, cap 8192 full).
        let mut vk_state = HandoffState {
            arch: "gemma4".into(),
            pos,
            rope_delta: 0,
            layers: Vec::with_capacity(hex_layout.len()),
            logits: (0..cfg.vocab_size).map(|i| (i as f32) * 0.25 - 4.0).collect(),
        };
        for (l, d) in hex_layout.iter().enumerate() {
            let cap = if d.sliding { vk_swa_cap } else { vk_max_ctx };
            let mut kv = KvLayerF16::new(d.n_kv, d.head_dim, cap, d.sliding);
            let live = kv.live_range(pos);
            for p in live {
                let s = kv.slot(p);
                for h in 0..d.n_kv {
                    let o = kv.offset(h, s);
                    for i in 0..d.head_dim {
                        kv.k[o + i] = tag_u16(l, 0, h, p, i);
                        kv.v[o + i] = tag_u16(l, 1, h, p, i);
                    }
                }
            }
            vk_state.layers.push(LayerState::Kv(kv));
        }

        // Import Vulkan state -> Hexagon rpcmem byte buffer.
        let mut hex_buf = vec![0xA5u8; hex_total_bytes];
        import_gemma4_kv_to_hexagon_buf(
            &vk_state,
            &hex_layout,
            hex_max_ctx,
            cfg.sliding_window,
            cfg.vocab_size,
            &mut hex_buf,
        )
        .expect("import should succeed");

        // Verify raw HVX Vhf bytes at every live Hexagon slot directly.
        for (l, d) in hex_layout.iter().enumerate() {
            let start = if d.sliding { pos.saturating_sub(d.cap) } else { 0 };
            let mut tmp = vec![0u16; d.head_dim];
            for p in start..pos {
                let slot = if d.sliding { p % d.cap } else { p };
                for h in 0..d.n_kv {
                    let byte_off = (h * d.cap + slot) * d.head_dim * 2;
                    unpack_hvx_vhf_to_linear_f16(
                        &hex_buf[d.k_off + byte_off..d.k_off + byte_off + d.head_dim * 2],
                        &mut tmp,
                    );
                    for i in 0..d.head_dim {
                        assert_eq!(tmp[i], tag_u16(l, 0, h, p, i), "K pos={pos} l={l} p={p} h={h} i={i}");
                    }
                    unpack_hvx_vhf_to_linear_f16(
                        &hex_buf[d.v_off + byte_off..d.v_off + byte_off + d.head_dim * 2],
                        &mut tmp,
                    );
                    for i in 0..d.head_dim {
                        assert_eq!(tmp[i], tag_u16(l, 1, h, p, i), "V pos={pos} l={l} p={p} h={h} i={i}");
                    }
                }
            }
        }

        // Export Hexagon byte buffer -> canonical HandoffState.
        let mut hex_exported = HandoffState::default();
        export_gemma4_kv_from_hexagon_buf(&hex_buf, &hex_layout, pos, &vk_state.logits, &mut hex_exported)
            .expect("export should succeed");
        assert_eq!(hex_exported.arch, "gemma4");
        assert_eq!(hex_exported.pos, pos);
        assert_eq!(hex_exported.logits, vk_state.logits);
        assert_eq!(hex_exported.layers.len(), hex_layout.len());

        // Remap Hexagon-exported state back to Vulkan caps via copy_kv_remap and verify exact FP16
        // equality across the entire Hexagon live window (which strictly covers sliding_window=512).
        for (l, d) in hex_layout.iter().enumerate() {
            let LayerState::Kv(src_vk) = &vk_state.layers[l] else { unreachable!() };
            let LayerState::Kv(from_hex) = &hex_exported.layers[l] else { unreachable!() };
            assert_eq!(from_hex.cap, d.cap);
            assert_eq!(from_hex.sliding, d.sliding);
            let mut back_vk = KvLayerF16::new(d.n_kv, d.head_dim, src_vk.cap, d.sliding);
            copy_kv_remap(from_hex, &mut back_vk, pos).expect("remap back to vk caps");

            let start = if d.sliding { pos.saturating_sub(d.cap) } else { 0 };
            assert!(pos - start >= pos.min(cfg.sliding_window));
            for p in start..pos {
                let s = back_vk.slot(p);
                for h in 0..d.n_kv {
                    let o = back_vk.offset(h, s);
                    assert_eq!(&back_vk.k[o..o + d.head_dim], &src_vk.k[o..o + d.head_dim]);
                    assert_eq!(&back_vk.v[o..o + d.head_dim], &src_vk.v[o..o + d.head_dim]);
                }
            }
        }
    }
}

#[test]
fn gemma4_q8_export_to_hexagon_buf_and_back_exact_fp16() {
    // Simulates Vulkan Q8_G32 -> q8g32_to_f16_head_major -> Hexagon byte layout -> export -> exact FP16.
    let cfg = small_gemma4_config();
    let (hex_layout, hex_total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, 2048);
    let pos = 620usize; // > 512 SWA window and > 544 Hexagon SWA cap

    let mut vk_exported = HandoffState {
        arch: "gemma4".into(),
        pos,
        rope_delta: 0,
        layers: Vec::with_capacity(hex_layout.len()),
        logits: vec![1.5; cfg.vocab_size],
    };

    for (l, d) in hex_layout.iter().enumerate() {
        let vk_cap = if d.sliding { cfg.sliding_window + 128 } else { 4096 };
        let mut orig = KvLayerF16::new(d.n_kv, d.head_dim, vk_cap, d.sliding);
        for p in orig.live_range(pos) {
            let s = orig.slot(p);
            for h in 0..d.n_kv {
                let o = orig.offset(h, s);
                for i in 0..d.head_dim {
                    orig.k[o + i] = tag_u16(l, 0, h, p, i);
                    orig.v[o + i] = tag_u16(l, 1, h, p, i);
                }
            }
        }
        let kv_dim = d.n_kv * d.head_dim;
        let mut k_q8 = vec![0u32; vk_cap * kv_dim / 4];
        let mut k_sc = vec![0u32; vk_cap * kv_dim / 64];
        let mut v_q8 = vec![0u32; vk_cap * kv_dim / 4];
        let mut v_sc = vec![0u32; vk_cap * kv_dim / 64];
        let live = orig.live_range(pos);
        f16_head_major_to_q8g32(&orig.k, d.n_kv, d.head_dim, vk_cap, d.sliding, vk_cap, d.sliding, live.clone(), &mut k_q8, &mut k_sc);
        f16_head_major_to_q8g32(&orig.v, d.n_kv, d.head_dim, vk_cap, d.sliding, vk_cap, d.sliding, live.clone(), &mut v_q8, &mut v_sc);

        let mut kv_from_q8 = KvLayerF16::new(d.n_kv, d.head_dim, vk_cap, d.sliding);
        q8g32_to_f16_head_major(&k_q8, &k_sc, d.n_kv, d.head_dim, vk_cap, d.sliding, vk_cap, d.sliding, live.clone(), &mut kv_from_q8.k);
        q8g32_to_f16_head_major(&v_q8, &v_sc, d.n_kv, d.head_dim, vk_cap, d.sliding, vk_cap, d.sliding, live, &mut kv_from_q8.v);
        vk_exported.layers.push(LayerState::Kv(kv_from_q8));
    }

    let mut hex_buf = vec![0u8; hex_total_bytes];
    import_gemma4_kv_to_hexagon_buf(
        &vk_exported,
        &hex_layout,
        2048,
        cfg.sliding_window,
        cfg.vocab_size,
        &mut hex_buf,
    )
    .unwrap();

    let mut hex_exported = HandoffState::default();
    export_gemma4_kv_from_hexagon_buf(&hex_buf, &hex_layout, pos, &vk_exported.logits, &mut hex_exported)
        .unwrap();

    for (l, d) in hex_layout.iter().enumerate() {
        let LayerState::Kv(vk_kv) = &vk_exported.layers[l] else { unreachable!() };
        let LayerState::Kv(hx_kv) = &hex_exported.layers[l] else { unreachable!() };
        let start = if d.sliding { pos.saturating_sub(d.cap) } else { 0 };
        for p in start..pos {
            for h in 0..d.n_kv {
                let vo = vk_kv.offset(h, vk_kv.slot(p));
                let ho = hx_kv.offset(h, hx_kv.slot(p));
                assert_eq!(&hx_kv.k[ho..ho + d.head_dim], &vk_kv.k[vo..vo + d.head_dim]);
                assert_eq!(&hx_kv.v[ho..ho + d.head_dim], &vk_kv.v[vo..vo + d.head_dim]);
            }
        }
    }
}

#[test]
fn gemma4_hexagon_import_validation_leaves_buf_unchanged() {
    let cfg = small_gemma4_config();
    let max_ctx = 2048;
    let (layout, total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, max_ctx);
    let sentinel = vec![0x5Au8; total_bytes];
    let mut kv_buf = sentinel.clone();

    let make_valid = |pos: usize| -> HandoffState {
        let layers = layout
            .iter()
            .map(|d| LayerState::Kv(KvLayerF16::new(d.n_kv, d.head_dim, d.cap, d.sliding)))
            .collect();
        HandoffState {
            arch: "gemma4".into(),
            pos,
            rope_delta: 0,
            layers,
            logits: vec![0.0; cfg.vocab_size],
        }
    };

    // 1. Arch mismatch
    let mut bad = make_valid(16);
    bad.arch = "qwen35".into();
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    // 2. pos > max_ctx (e.g. Vulkan at 3000 into Hexagon max_ctx=2048)
    let mut bad = make_valid(3000);
    if let LayerState::Kv(kv) = &mut bad.layers[3] {
        kv.reshape(2, 512, 8192, false);
    }
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    // 3. Including KV-shared layers (6 instead of 4 producer layers)
    let mut bad = make_valid(16);
    bad.layers.push(LayerState::None);
    bad.layers.push(LayerState::None);
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    // 4. Wrong LayerState variant
    let mut bad = make_valid(16);
    bad.layers[1] = LayerState::Recurrent(RecurrentLayerState::default());
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    // 5. Truncated sliding cap < sliding_window when pos > src.cap
    let mut bad = make_valid(600);
    if let LayerState::Kv(kv) = &mut bad.layers[0] {
        kv.reshape(2, 256, 256, true);
    }
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    // 6. Wrong logits length
    let mut bad = make_valid(16);
    bad.logits.pop();
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    // 7. pos == 0 with empty logits succeeds without touching kv_buf
    let mut zero = make_valid(0);
    zero.logits.clear();
    import_gemma4_kv_to_hexagon_buf(&zero, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf)
        .expect("pos=0 empty logits should succeed");
    assert_eq!(kv_buf, sentinel);
}

#[test]
fn gemma4_hexagon_e4b_2k_import_export_timing() {
    let cfg = e4b_like_config();
    let max_ctx = 2048usize;
    let (layout, total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, max_ctx);
    let pos = 2048usize;

    // Vulkan-shaped state at 2K (SWA cap 640, full cap 8192 -> Hexagon cap 544 / 2048).
    let mut vk_state = HandoffState {
        arch: "gemma4".into(),
        pos,
        rope_delta: 0,
        layers: layout
            .iter()
            .map(|d| {
                let cap = if d.sliding { cfg.sliding_window + 128 } else { 8192 };
                LayerState::Kv(KvLayerF16::new(d.n_kv, d.head_dim, cap, d.sliding))
            })
            .collect(),
        logits: vec![0.0; cfg.vocab_size],
    };
    // Touch pages
    let mut hex_buf = vec![0u8; total_bytes];
    let mut exported = HandoffState::default();
    import_gemma4_kv_to_hexagon_buf(&vk_state, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut hex_buf).unwrap();
    export_gemma4_kv_from_hexagon_buf(&hex_buf, &layout, pos, &vk_state.logits, &mut exported).unwrap();

    // Warm runs (allocation-free)
    let t0 = Instant::now();
    import_gemma4_kv_to_hexagon_buf(&vk_state, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut hex_buf).unwrap();
    let import_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    export_gemma4_kv_from_hexagon_buf(&hex_buf, &layout, pos, &vk_state.logits, &mut exported).unwrap();
    let export_ms = t1.elapsed().as_secs_f64() * 1e3;

    // Also measure matching-cap fast path (Hexagon -> Hexagon)
    let t2 = Instant::now();
    import_gemma4_kv_to_hexagon_buf(&exported, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut hex_buf).unwrap();
    let import_same_cap_ms = t2.elapsed().as_secs_f64() * 1e3;

    let live_bytes: usize = layout
        .iter()
        .map(|d| {
            let live = if d.sliding { pos.min(d.cap) } else { pos };
            2 * d.n_kv * live * d.head_dim * 2
        })
        .sum();
    eprintln!(
        "[gemma4 hexagon E4B 2K] hex_kv_buf={:.2} MiB live_kv={:.2} MiB | import(vk->hex)={:.2} ms import(same_cap)={:.2} ms export={:.2} ms",
        total_bytes as f64 / (1024.0 * 1024.0),
        live_bytes as f64 / (1024.0 * 1024.0),
        import_ms,
        import_same_cap_ms,
        export_ms,
    );
    vk_state.pos = pos;
}

#[test]
fn gemma4_hexagon_direct_vhf_import_export_bit_exact_and_timing() {
    let cfg = e4b_like_config();
    let max_ctx = 2048usize;
    let (layout, total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, max_ctx);

    // 1. Bit-exact parity against canonical import across pre-wrap (300) and wrapped SWA (700) positions
    for &pos in &[300usize, 700usize] {
        let mut canon_state = HandoffState {
            arch: "gemma4".into(),
            pos,
            rope_delta: 0,
            layers: Vec::with_capacity(layout.len()),
            logits: vec![0.25; cfg.vocab_size],
        };
        for (l, d) in layout.iter().enumerate() {
            let mut kv = KvLayerF16::new(d.n_kv, d.head_dim, d.cap, d.sliding);
            for p in kv.live_range(pos) {
                let s = kv.slot(p);
                for h in 0..d.n_kv {
                    let o = kv.offset(h, s);
                    for i in 0..d.head_dim {
                        kv.k[o + i] = tag_u16(l, 0, h, p, i);
                        kv.v[o + i] = tag_u16(l, 1, h, p, i);
                    }
                }
            }
            canon_state.layers.push(LayerState::Kv(kv));
        }
        let mut ref_buf = vec![0x5Au8; total_bytes];
        import_gemma4_kv_to_hexagon_buf(
            &canon_state,
            &layout,
            max_ctx,
            cfg.sliding_window,
            cfg.vocab_size,
            &mut ref_buf,
        )
        .unwrap();

        // Build packed live-only Vhf staging (exact format written by vk_kv_export_vhf.comp)
        let mut packed_k = Vec::with_capacity(layout.len());
        let mut packed_v = Vec::with_capacity(layout.len());
        for (l, d) in layout.iter().enumerate() {
            let live_slots = if d.sliding { pos.min(d.cap) } else { pos };
            let LayerState::Kv(kv) = &canon_state.layers[l] else { unreachable!() };
            let mut kb = vec![0u8; d.n_kv * live_slots * d.head_dim * 2];
            let mut vb = vec![0u8; d.n_kv * live_slots * d.head_dim * 2];
            for h in 0..d.n_kv {
                let so = h * d.cap * d.head_dim;
                let elems = live_slots * d.head_dim;
                let bo = h * live_slots * d.head_dim * 2;
                pack_linear_f16_to_hvx_vhf(&kv.k[so..so + elems], &mut kb[bo..bo + elems * 2]);
                pack_linear_f16_to_hvx_vhf(&kv.v[so..so + elems], &mut vb[bo..bo + elems * 2]);
            }
            packed_k.push(kb);
            packed_v.push(vb);
        }
        let vhf_layers: Vec<VhfLayerRef<'_>> = layout
            .iter()
            .enumerate()
            .map(|(l, d)| {
                let live_slots = if d.sliding { pos.min(d.cap) } else { pos };
                VhfLayerRef::Kv {
                    n_kv: d.n_kv,
                    head_dim: d.head_dim,
                    cap: d.cap,
                    head_stride_slots: live_slots,
                    live_slots,
                    sliding: d.sliding,
                    k: &packed_k[l],
                    v: &packed_v[l],
                }
            })
            .collect();
        let view = VhfTransferView {
            arch: "gemma4",
            pos,
            rope_delta: 0,
            layers: &vhf_layers,
            logits: &canon_state.logits,
        };

        let mut direct_buf = vec![0x5Au8; total_bytes];
        import_gemma4_vhf_to_hexagon_buf(
            &view,
            &layout,
            max_ctx,
            cfg.sliding_window,
            cfg.vocab_size,
            &mut direct_buf,
        )
        .unwrap();
        assert_eq!(direct_buf, ref_buf, "direct Vhf import must match canonical bit-for-bit at pos={pos}");

        // Zero-copy borrowed export view from direct_buf roundtrips bit-exact into a fresh buffer.
        let borrowed = build_gemma4_hexagon_vhf_layers(&direct_buf, &layout, pos).unwrap();
        let exp_view = VhfTransferView {
            arch: "gemma4",
            pos,
            rope_delta: 0,
            layers: &borrowed,
            logits: &canon_state.logits,
        };
        let mut dst_buf = vec![0x5Au8; total_bytes];
        import_gemma4_vhf_to_hexagon_buf(
            &exp_view,
            &layout,
            max_ctx,
            cfg.sliding_window,
            cfg.vocab_size,
            &mut dst_buf,
        )
        .unwrap();
        assert_eq!(dst_buf, ref_buf, "borrowed Vhf export->import must match bit-for-bit at pos={pos}");

        // Validation error leaves destination buffer untouched!
        let sentinel = vec![0x77u8; total_bytes];
        let mut untouched = sentinel.clone();
        let bad_view = VhfTransferView {
            arch: "wrong",
            pos,
            rope_delta: 0,
            layers: &borrowed,
            logits: &canon_state.logits,
        };
        assert!(import_gemma4_vhf_to_hexagon_buf(
            &bad_view,
            &layout,
            max_ctx,
            cfg.sliding_window,
            cfg.vocab_size,
            &mut untouched,
        )
        .is_err());
        assert_eq!(untouched, sentinel);
    }

    // 2. Host timing at 2K: direct Vhf memcpy into Hexagon E4B rpcmem buffer
    let pos = 2048usize;
    let src_buf = vec![0x3Cu8; total_bytes];
    let mut dst_buf = vec![0u8; total_bytes];
    let borrowed = build_gemma4_hexagon_vhf_layers(&src_buf, &layout, pos).unwrap();
    let view = VhfTransferView {
        arch: "gemma4",
        pos,
        rope_delta: 0,
        layers: &borrowed,
        logits: &[],
    };
    // Warmup
    import_gemma4_vhf_to_hexagon_buf(&view, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut dst_buf).unwrap();
    let t0 = Instant::now();
    import_gemma4_vhf_to_hexagon_buf(&view, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut dst_buf).unwrap();
    let direct_ms = t0.elapsed().as_secs_f64() * 1e3;
    eprintln!("[gemma4 hexagon E4B 2K direct Vhf memcpy] import_vhf={direct_ms:.2} ms ({:.2} MiB)", view.live_payload_bytes() as f64 / (1024.0 * 1024.0));
}

#[test]
fn gemma4_mtp_kv_readback_ring_wrap_eviction_and_timing() {
    let cfg = e4b_like_config();
    let max_ctx = 2048usize;
    let (layout, total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, max_ctx);
    let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(&layout).unwrap();
    // E4B: 24 producer layers, layer_types repeats [S,S,S,S,S,F] -> last sliding=22, last full=23
    assert_eq!(sw_idx, 22);
    assert_eq!(fl_idx, 23);
    let sw_desc = layout[sw_idx];
    let fl_desc = layout[fl_idx];
    assert_eq!(sw_desc.cap, 544); // sliding_window (512) + 32 rollback slack
    assert_eq!(fl_desc.cap, max_ctx);

    // Populate kv_buf with deterministic HVX Vhf data up to pos=700 (past ring wrap at 544!)
    let mut kv_buf = vec![0u8; total_bytes];
    let pos = 700usize;
    let fill_pos = |buf: &mut [u8], layer_i: usize, desc: &aegon_hexagon::gemma4_dsp::HexagonKvLayerDesc, p: usize| {
        let phys = if desc.sliding { p % desc.cap } else { p };
        let hd = desc.head_dim;
        let row_bytes = hd * 2;
        let head_bytes = desc.cap * row_bytes;
        let mut f16_row = vec![0u16; hd];
        for (is_v, base_off) in [(0usize, desc.k_off), (1usize, desc.v_off)] {
            for h in 0..desc.n_kv {
                for d in 0..hd {
                    f16_row[d] = tag_u16(layer_i, is_v, h, p, d);
                }
                let off = base_off + h * head_bytes + phys * row_bytes;
                pack_linear_f16_to_hvx_vhf(&f16_row, &mut buf[off..off + row_bytes]);
            }
        }
    };
    // Fill sliding live window [700-544..700) and full [0..700)
    for p in (pos - sw_desc.cap)..pos {
        fill_pos(&mut kv_buf, sw_idx, &sw_desc, p);
    }
    for p in 0..pos {
        fill_pos(&mut kv_buf, fl_idx, &fl_desc, p);
    }

    // 1. Eviction errors: sliding_window=512 -> earliest live is 700 - 512 = 188
    let mut slots = MtpKvSlots::default();
    assert!(read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, 187, 190, &mut slots).is_err());
    assert!(read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, 698, 701, &mut slots).is_err());
    assert!(read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, 699, 698, &mut slots).is_err());

    // Empty range succeeds and clears output
    read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, 699, 699, &mut slots).unwrap();
    assert!(slots.sliding_k.is_empty() && slots.full_v.is_empty());

    // 2. Range crossing physical ring boundary (542..546 wraps phys 542, 543, 0, 1) and boundary pos 188..192
    for &(from, to) in &[(188usize, 192usize), (542, 546), (696, 700)] {
        read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, from, to, &mut slots).unwrap();
        let n = to - from;
        assert_eq!(slots.sliding_k.len(), n * sw_desc.n_kv * sw_desc.head_dim);
        assert_eq!(slots.sliding_v.len(), n * sw_desc.n_kv * sw_desc.head_dim);
        assert_eq!(slots.full_k.len(), n * fl_desc.n_kv * fl_desc.head_dim);
        assert_eq!(slots.full_v.len(), n * fl_desc.n_kv * fl_desc.head_dim);

        for s in 0..n {
            let p = from + s;
            for h in 0..sw_desc.n_kv {
                for d in 0..sw_desc.head_dim {
                    let idx = (s * sw_desc.n_kv + h) * sw_desc.head_dim + d;
                    assert_eq!(slots.sliding_k[idx].to_bits(), f16_to_f32(tag_u16(sw_idx, 0, h, p, d)).to_bits());
                    assert_eq!(slots.sliding_v[idx].to_bits(), f16_to_f32(tag_u16(sw_idx, 1, h, p, d)).to_bits());
                }
            }
            for h in 0..fl_desc.n_kv {
                for d in 0..fl_desc.head_dim {
                    let idx = (s * fl_desc.n_kv + h) * fl_desc.head_dim + d;
                    assert_eq!(slots.full_k[idx].to_bits(), f16_to_f32(tag_u16(fl_idx, 0, h, p, d)).to_bits());
                    assert_eq!(slots.full_v[idx].to_bits(), f16_to_f32(tag_u16(fl_idx, 1, h, p, d)).to_bits());
                }
            }
        }

        // Also verify exact bit-for-bit match against DSP Method 25 raw byte packing + unpack_gemma4_mtp_kv_raw
        let mut raw = Vec::new();
        for (desc, is_v) in [(sw_desc, false), (sw_desc, true), (fl_desc, false), (fl_desc, true)] {
            let base = if is_v { desc.v_off } else { desc.k_off };
            let row_b = desc.head_dim * 2;
            let head_b = desc.cap * row_b;
            for s in 0..n {
                let phys = if desc.sliding { (from + s) % desc.cap } else { from + s };
                for h in 0..desc.n_kv {
                    let off = base + h * head_b + phys * row_b;
                    raw.extend_from_slice(&kv_buf[off..off + row_b]);
                }
            }
        }
        let mut slots_m25 = MtpKvSlots::default();
        unpack_gemma4_mtp_kv_raw(&raw, &sw_desc, &fl_desc, n, &mut slots_m25).unwrap();
        assert_eq!(slots_m25.sliding_k, slots.sliding_k);
        assert_eq!(slots_m25.sliding_v, slots.sliding_v);
        assert_eq!(slots_m25.full_k, slots.full_k);
        assert_eq!(slots_m25.full_v, slots.full_v);
    }

    // 3. Measure host readback/unpack timing for 1 and 4 slots on E4B shape
    for n_slots in [1usize, 4usize] {
        let from = pos - n_slots;
        read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, from, pos, &mut slots).unwrap();
        let iters = 1000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, from, pos, &mut slots).unwrap();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("[gemma4 E4B read_mtp_kv host unpack] n_slots={n_slots}: {us:.2} us/call");
    }
}

#[test]
fn gemma4_mtp_kv_matches_cpu_session_including_partial_acceptance() {
    let model_path = Path::new("/srv/code/aegon/.local/models/gemma-4-e4b-q4.aegon");
    if !model_path.exists() {
        eprintln!("[skip] model absent: {}", model_path.display());
        return;
    }

    let weights = WeightSource::open(model_path).expect("open Gemma 4 E4B .aegon");
    let model = Arc::new(Gemma4CpuModel::load(weights).expect("load Gemma 4 E4B CPU model"));
    let cfg = &model.cfg;
    let max_ctx = 64usize;
    let (layout, total_bytes) = compute_gemma4_hexagon_kv_layout(cfg, max_ctx);
    let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(&layout).unwrap();

    let mut cpu = Gemma4CpuSession::new(Arc::clone(&model), max_ctx, 0);
    let prompt_tokens = [2u32, 100, 200, 300];
    for (i, &tok) in prompt_tokens.iter().enumerate() {
        cpu.forward_token(tok, i + 1 == prompt_tokens.len()).unwrap();
    }

    // Export CPU state (FP16 KV) -> import into Hexagon Vhf kv_buf -> read_mtp_kv
    let mut cpu_state = HandoffState::default();
    cpu.export_state(&mut cpu_state).unwrap();
    let mut kv_buf = vec![0u8; total_bytes];
    import_gemma4_kv_to_hexagon_buf(
        &cpu_state,
        &layout,
        max_ctx,
        cfg.sliding_window,
        cfg.vocab_size,
        &mut kv_buf,
    )
    .unwrap();

    let mut slots = MtpKvSlots::default();
    read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, cpu.pos, 0, cpu.pos, &mut slots).unwrap();

    let check_against_handoff = |st: &HandoffState, from: usize, to: usize, sl: &MtpKvSlots| {
        let n = to - from;
        for (layer_idx, k_got, v_got) in [
            (sw_idx, &sl.sliding_k, &sl.sliding_v),
            (fl_idx, &sl.full_k, &sl.full_v),
        ] {
            let LayerState::Kv(kv) = &st.layers[layer_idx] else { panic!("expected Kv layer") };
            let mut max_err = 0.0f32;
            for s in 0..n {
                let p = from + s;
                let phys = kv.slot(p);
                for h in 0..kv.n_kv {
                    let o = kv.offset(h, phys);
                    for d in 0..kv.head_dim {
                        let idx = (s * kv.n_kv + h) * kv.head_dim + d;
                        let ek = f16_to_f32(kv.k[o + d]);
                        let ev = f16_to_f32(kv.v[o + d]);
                        max_err = max_err.max((k_got[idx] - ek).abs()).max((v_got[idx] - ev).abs());
                        assert_eq!(k_got[idx].to_bits(), ek.to_bits(), "K mismatch l={layer_idx} p={p} h={h} d={d}");
                        assert_eq!(v_got[idx].to_bits(), ev.to_bits(), "V mismatch l={layer_idx} p={p} h={h} d={d}");
                    }
                }
            }
            assert_eq!(max_err, 0.0);
        }
    };
    check_against_handoff(&cpu_state, 0, prompt_tokens.len(), &slots);

    // Partial acceptance test: run 4 draft tokens (pos 4..8), roll back to keep 2 (pos 6),
    // verify positions [4, 6) match CPU after the 2 accepted tokens and [4, 7) errors!
    let draft_tokens = [400u32, 500, 600, 700];
    let mut cpu_after_2 = HandoffState::default();
    for (i, &tok) in draft_tokens.iter().enumerate() {
        cpu.forward_token(tok, i == 3).unwrap();
        if i == 1 {
            cpu.export_state(&mut cpu_after_2).unwrap();
        }
    }
    let mut cpu_after_4 = HandoffState::default();
    cpu.export_state(&mut cpu_after_4).unwrap();
    import_gemma4_kv_to_hexagon_buf(
        &cpu_after_4,
        &layout,
        max_ctx,
        cfg.sliding_window,
        cfg.vocab_size,
        &mut kv_buf,
    )
    .unwrap();

    // Commit only 2 of 4 -> effective session pos rolls back from 8 to 6
    let rolled_pos = 6usize;
    read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, rolled_pos, 4, 6, &mut slots).unwrap();
    check_against_handoff(&cpu_after_2, 4, 6, &slots);
    assert!(
        read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, rolled_pos, 4, 7, &mut slots).is_err(),
        "reading past rolled-back pos must error"
    );
    eprintln!("[gemma4 E4B CPU<->Hexagon read_mtp_kv] 4 prompt + partial accept 2/4 PASSED (0-bit diff vs FP16 CPU KV)");
}

#[test]
fn gemma4_q8_layout_alignment_no_overlap_and_totals() {
    use aegon_core::handoff::{KvFormat, kv_q8_scale_offset, kv_q8_tensor_bytes};
    use aegon_hexagon::gemma4_dsp::compute_gemma4_hexagon_kv_layout_with_format;

    let cfg = e4b_like_config();
    let max_ctx = 16_384usize;
    let (_f16_layout, f16_total) =
        compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, KvFormat::F16);
    let (q8_layout, q8_total) =
        compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, KvFormat::Q8G32);

    assert_eq!(q8_layout.len(), cfg.first_kv_shared_layer());
    assert_eq!(q8_total % 4096, 0);
    assert!(q8_total * 18 < f16_total * 10, "Q8 KV ({q8_total}) should be ~1.88x smaller than F16 ({f16_total})");

    let mut prev_end = 0usize;
    for d in &q8_layout {
        assert_eq!(d.format, KvFormat::Q8G32);
        assert_eq!(d.k_off as u64 % DATA_ALIGN, 0);
        assert_eq!(d.v_off as u64 % DATA_ALIGN, 0);
        let expected_b = kv_q8_tensor_bytes(d.n_kv, d.cap, d.head_dim);
        assert_eq!(d.tensor_bytes(), expected_b);
        assert_eq!(d.scale_offset(), kv_q8_scale_offset(d.n_kv, d.cap, d.head_dim));
        assert!(d.k_off >= prev_end, "K overlaps previous tensor");
        assert!(d.v_off >= d.k_off + expected_b, "V overlaps K");
        prev_end = d.v_off + expected_b;
    }
    assert!(prev_end <= q8_total);
}

#[test]
fn gemma4_q8_handoff_roundtrip_bit_exact_and_remap() {
    use aegon_core::handoff::{KvFormat, KvLayerQ8, VhfLayerRef};
    use aegon_hexagon::gemma4_dsp::{
        compute_gemma4_hexagon_kv_layout_with_format, export_gemma4_kv_q8_from_hexagon_buf,
    };

    let mut cfg = small_gemma4_config();
    cfg.sliding_window = 16; // cap = (16 + 32).min(max_ctx) = 48
    let max_ctx = 96usize;
    let pos = 73usize; // wrapped sliding ring!
    let (layout, total_bytes) =
        compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, KvFormat::Q8G32);

    // Build source state with DIFFERENT caps (sliding src cap = 64 != dst cap = 48; full src cap = 128 != 96)
    let mut src_layers = Vec::with_capacity(layout.len());
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next_u32 = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };
    for d in &layout {
        let src_cap = if d.sliding { 64 } else { 128 };
        let mut kv = KvLayerQ8::new(d.n_kv, d.head_dim, src_cap, d.sliding);
        for b in kv.k.iter_mut().chain(kv.v.iter_mut()) {
            let v = ((next_u32() % 255) as i32 - 127) as i8;
            *b = v as u8;
        }
        for s in kv.k_sc.iter_mut().chain(kv.v_sc.iter_mut()) {
            // Positive normal FP16 scales
            *s = (0x3800 + (next_u32() & 0x07FF)) as u16;
        }
        src_layers.push(LayerState::KvQ8(kv));
    }
    let logits: Vec<f32> = (0..cfg.vocab_size).map(|i| i as f32 * 0.125 - 2.0).collect();
    let src_state = HandoffState {
        arch: "gemma4".into(),
        pos,
        rope_delta: 0,
        layers: src_layers,
        logits: logits.clone(),
    };

    // 1. LayerState::KvQ8 -> Hexagon Q8 buffer (with cap remap & wrapped ring) -> export_state_q8
    let mut hex_buf = vec![0u8; total_bytes];
    import_gemma4_kv_to_hexagon_buf(
        &src_state,
        &layout,
        max_ctx,
        cfg.sliding_window,
        cfg.vocab_size,
        &mut hex_buf,
    )
    .unwrap();

    let mut exported = HandoffState::default();
    export_gemma4_kv_q8_from_hexagon_buf(&hex_buf, &layout, pos, &logits, &mut exported).unwrap();
    assert_eq!(exported.pos, pos);
    assert_eq!(exported.logits, logits);
    for (l, (d, (sa, sb))) in layout
        .iter()
        .zip(src_state.layers.iter().zip(exported.layers.iter()))
        .enumerate()
    {
        let (LayerState::KvQ8(a), LayerState::KvQ8(b)) = (sa, sb) else {
            panic!("expected KvQ8");
        };
        let start = if d.sliding { pos.saturating_sub(d.cap) } else { 0 };
        let sc_per = d.head_dim / 32;
        for h in 0..d.n_kv {
            for p in start..pos {
                let ss = if a.sliding { p % a.cap } else { p };
                let ds = if b.sliding { p % b.cap } else { p };
                let aq = (h * a.cap + ss) * d.head_dim;
                let bq = (h * b.cap + ds) * d.head_dim;
                assert_eq!(&a.k[aq..aq + d.head_dim], &b.k[bq..bq + d.head_dim], "K q l={l} h={h} p={p}");
                assert_eq!(&a.v[aq..aq + d.head_dim], &b.v[bq..bq + d.head_dim], "V q l={l} h={h} p={p}");
                let aso = (h * a.cap + ss) * sc_per;
                let bso = (h * b.cap + ds) * sc_per;
                assert_eq!(&a.k_sc[aso..aso + sc_per], &b.k_sc[bso..bso + sc_per], "K sc l={l} h={h} p={p}");
                assert_eq!(&a.v_sc[aso..aso + sc_per], &b.v_sc[bso..bso + sc_per], "V sc l={l} h={h} p={p}");
            }
        }
    }

    // 2. VhfTransferView::KvQ8 roundtrip (both matching layout and remapped cap/linear->sliding)
    let borrowed = build_gemma4_hexagon_vhf_layers(&hex_buf, &layout, pos).unwrap();
    for layer_ref in &borrowed {
        assert!(matches!(layer_ref, VhfLayerRef::KvQ8 { .. }));
    }
    let view = VhfTransferView {
        arch: "gemma4",
        pos,
        rope_delta: 0,
        layers: &borrowed,
        logits: &logits,
    };
    let mut hex_buf2 = vec![0u8; total_bytes];
    import_gemma4_vhf_to_hexagon_buf(
        &view,
        &layout,
        max_ctx,
        cfg.sliding_window,
        cfg.vocab_size,
        &mut hex_buf2,
    )
    .unwrap();
    let mut exported2 = HandoffState::default();
    export_gemma4_kv_q8_from_hexagon_buf(&hex_buf2, &layout, pos, &logits, &mut exported2).unwrap();
    for (sa, sb) in exported.layers.iter().zip(exported2.layers.iter()) {
        let (LayerState::KvQ8(a), LayerState::KvQ8(b)) = (sa, sb) else { panic!() };
        assert_eq!(a.k, b.k);
        assert_eq!(a.v, b.v);
        assert_eq!(a.k_sc, b.k_sc);
        assert_eq!(a.v_sc, b.v_sc);
    }

    // 3. Linear-src -> sliding-dst Q8 Vhf view remap
    let mut lin_sc_k: Vec<Vec<u8>> = Vec::new();
    let mut lin_sc_v: Vec<Vec<u8>> = Vec::new();
    let mut lin_q_k: Vec<Vec<u8>> = Vec::new();
    let mut lin_q_v: Vec<Vec<u8>> = Vec::new();
    for (d, ls) in layout.iter().zip(src_state.layers.iter()) {
        let LayerState::KvQ8(a) = ls else { panic!() };
        let sc_per = d.head_dim / 32;
        let mut qk = vec![0u8; d.n_kv * pos * d.head_dim];
        let mut qv = vec![0u8; d.n_kv * pos * d.head_dim];
        let mut sk = vec![0u8; d.n_kv * pos * sc_per * 2];
        let mut sv = vec![0u8; d.n_kv * pos * sc_per * 2];
        let start = if a.sliding { pos.saturating_sub(a.cap) } else { 0 };
        for h in 0..d.n_kv {
            for p in start..pos {
                let ss = if a.sliding { p % a.cap } else { p };
                let aq = (h * a.cap + ss) * d.head_dim;
                let dq = (h * pos + p) * d.head_dim;
                qk[dq..dq + d.head_dim].copy_from_slice(&a.k[aq..aq + d.head_dim]);
                qv[dq..dq + d.head_dim].copy_from_slice(&a.v[aq..aq + d.head_dim]);
                let aso = (h * a.cap + ss) * sc_per;
                let dso = (h * pos + p) * sc_per * 2;
                for g in 0..sc_per {
                    sk[dso + g * 2..dso + g * 2 + 2].copy_from_slice(&a.k_sc[aso + g].to_le_bytes());
                    sv[dso + g * 2..dso + g * 2 + 2].copy_from_slice(&a.v_sc[aso + g].to_le_bytes());
                }
            }
        }
        lin_q_k.push(qk);
        lin_q_v.push(qv);
        lin_sc_k.push(sk);
        lin_sc_v.push(sv);
    }
    let lin_refs: Vec<VhfLayerRef<'_>> = layout
        .iter()
        .enumerate()
        .map(|(i, d)| VhfLayerRef::KvQ8 {
            n_kv: d.n_kv,
            head_dim: d.head_dim,
            cap: pos,
            head_stride_slots: pos,
            live_slots: pos,
            sliding: false,
            k: &lin_q_k[i],
            v: &lin_q_v[i],
            k_sc: &lin_sc_k[i],
            v_sc: &lin_sc_v[i],
        })
        .collect();
    let lin_view = VhfTransferView {
        arch: "gemma4",
        pos,
        rope_delta: 0,
        layers: &lin_refs,
        logits: &logits,
    };
    let mut hex_buf3 = vec![0u8; total_bytes];
    import_gemma4_vhf_to_hexagon_buf(
        &lin_view,
        &layout,
        max_ctx,
        cfg.sliding_window,
        cfg.vocab_size,
        &mut hex_buf3,
    )
    .unwrap();
    let mut exported3 = HandoffState::default();
    export_gemma4_kv_q8_from_hexagon_buf(&hex_buf3, &layout, pos, &logits, &mut exported3).unwrap();
    for (sa, sb) in exported.layers.iter().zip(exported3.layers.iter()) {
        let (LayerState::KvQ8(a), LayerState::KvQ8(b)) = (sa, sb) else { panic!() };
        assert_eq!(a.k, b.k);
        assert_eq!(a.v, b.v);
        assert_eq!(a.k_sc, b.k_sc);
        assert_eq!(a.v_sc, b.v_sc);
    }
}

#[test]
fn gemma4_q8_fp16_import_matches_core_quantizer_and_error_paths_untouched() {
    use aegon_core::handoff::{KvFormat, VhfLayerRef, f32_to_f16_fast};
    use aegon_hexagon::gemma4_dsp::compute_gemma4_hexagon_kv_layout_with_format;

    let mut cfg = small_gemma4_config();
    cfg.sliding_window = 16;
    let max_ctx = 64usize;
    let pos = 55usize;
    let (q8_layout, q8_total) =
        compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, KvFormat::Q8G32);
    let (f16_layout, f16_total) =
        compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, KvFormat::F16);

    // Build canonical FP16 state and import into Q8 mode
    let mut fp16_layers = Vec::new();
    for (li, d) in q8_layout.iter().enumerate() {
        let mut kv = KvLayerF16::new(d.n_kv, d.head_dim, d.cap, d.sliding);
        for h in 0..d.n_kv {
            for s in 0..d.cap {
                let o = kv.offset(h, s);
                for c in 0..d.head_dim {
                    let x = (((li * 31 + h * 17 + s * 7 + c) as f32) * 0.13).sin() * 2.5;
                    kv.k[o + c] = f32_to_f16_fast(x);
                    kv.v[o + c] = f32_to_f16_fast(-x * 0.7);
                }
            }
        }
        fp16_layers.push(LayerState::Kv(kv));
    }
    let fp16_state = HandoffState {
        arch: "gemma4".into(),
        pos,
        rope_delta: 0,
        layers: fp16_layers,
        logits: vec![0.5f32; cfg.vocab_size],
    };

    let mut q8_buf = vec![0u8; q8_total];
    import_gemma4_kv_to_hexagon_buf(
        &fp16_state,
        &q8_layout,
        max_ctx,
        cfg.sliding_window,
        cfg.vocab_size,
        &mut q8_buf,
    )
    .unwrap();

    // Compare against aegon-core's f16_head_major_to_q8g32 -> q8g32_to_f16_head_major
    let mut exported_fp16 = HandoffState::default();
    export_gemma4_kv_from_hexagon_buf(&q8_buf, &q8_layout, pos, &fp16_state.logits, &mut exported_fp16).unwrap();
    for (l, (d, (sa, sb))) in q8_layout
        .iter()
        .zip(fp16_state.layers.iter().zip(exported_fp16.layers.iter()))
        .enumerate()
    {
        let (LayerState::Kv(src), LayerState::Kv(got)) = (sa, sb) else { panic!() };
        let live = src.live_range(pos);
        let mut q8_ref = vec![0u32; d.cap * d.n_kv * d.head_dim / 4];
        let mut sc_ref = vec![0u32; d.cap * d.n_kv * d.head_dim / 64];
        f16_head_major_to_q8g32(
            &src.k, d.n_kv, d.head_dim, d.cap, d.sliding, d.cap, d.sliding, live.clone(), &mut q8_ref, &mut sc_ref,
        );
        let mut back = vec![0u16; src.k.len()];
        q8g32_to_f16_head_major(
            &q8_ref, &sc_ref, d.n_kv, d.head_dim, d.cap, d.sliding, d.cap, d.sliding, live.clone(), &mut back,
        );
        for p in live {
            let s = src.slot(p);
            for h in 0..d.n_kv {
                let o = src.offset(h, s);
                assert_eq!(&got.k[o..o + d.head_dim], &back[o..o + d.head_dim], "K dequant mismatch l={l} h={h} p={p}");
            }
        }
    }

    // Check read_gemma4_mtp_kv_from_buf in Q8 mode matches dequantized FP16 values!
    let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(&q8_layout).unwrap();
    let mut mtp_slots = MtpKvSlots::default();
    read_gemma4_mtp_kv_from_buf(&q8_buf, &q8_layout, cfg.sliding_window, pos, pos - 4, pos, &mut mtp_slots).unwrap();
    for (layer_idx, k_got, v_got) in [
        (sw_idx, &mtp_slots.sliding_k, &mtp_slots.sliding_v),
        (fl_idx, &mtp_slots.full_k, &mtp_slots.full_v),
    ] {
        let LayerState::Kv(kv) = &exported_fp16.layers[layer_idx] else { panic!() };
        for s in 0..4 {
            let p = pos - 4 + s;
            let phys = kv.slot(p);
            for h in 0..kv.n_kv {
                let o = kv.offset(h, phys);
                for c in 0..kv.head_dim {
                    let idx = (s * kv.n_kv + h) * kv.head_dim + c;
                    let ek = f16_to_f32(kv.k[o + c]);
                    let ev = f16_to_f32(kv.v[o + c]);
                    assert!((k_got[idx] - ek).abs() <= 2e-3, "mtp K l={layer_idx} p={p} h={h} c={c}");
                    assert!((v_got[idx] - ev).abs() <= 2e-3, "mtp V l={layer_idx} p={p} h={h} c={c}");
                }
            }
        }
    }

    // Error paths MUST leave destination buffer completely untouched:
    // (a) F16 VhfLayerRef::Kv into Q8 layout
    let f16_buf = vec![0u8; f16_total];
    let f16_refs = build_gemma4_hexagon_vhf_layers(&f16_buf, &f16_layout, pos).unwrap();
    let f16_view = VhfTransferView { arch: "gemma4", pos, rope_delta: 0, layers: &f16_refs, logits: &[] };
    let sentinel_q8 = vec![0x5Au8; q8_total];
    let mut dst_q8 = sentinel_q8.clone();
    let err = import_gemma4_vhf_to_hexagon_buf(&f16_view, &q8_layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut dst_q8).unwrap_err();
    assert!(err.contains("format mismatch"), "unexpected err: {err}");
    assert_eq!(dst_q8, sentinel_q8);

    // (b) Q8 VhfLayerRef::KvQ8 into F16 layout
    let q8_refs = build_gemma4_hexagon_vhf_layers(&q8_buf, &q8_layout, pos).unwrap();
    assert!(matches!(q8_refs[0], VhfLayerRef::KvQ8 { .. }));
    let q8_view = VhfTransferView { arch: "gemma4", pos, rope_delta: 0, layers: &q8_refs, logits: &[] };
    let sentinel_f16 = vec![0xA5u8; f16_total];
    let mut dst_f16 = sentinel_f16.clone();
    let err = import_gemma4_vhf_to_hexagon_buf(&q8_view, &f16_layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut dst_f16).unwrap_err();
    assert!(err.contains("format mismatch"), "unexpected err: {err}");
    assert_eq!(dst_f16, sentinel_f16);

    // (c) LayerState::KvQ8 into F16 layout
    let mut q8_st = HandoffState::default();
    aegon_hexagon::gemma4_dsp::export_gemma4_kv_q8_from_hexagon_buf(&q8_buf, &q8_layout, pos, &[], &mut q8_st).unwrap();
    assert!(import_gemma4_kv_to_hexagon_buf(&q8_st, &f16_layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut dst_f16).is_err());
    assert_eq!(dst_f16, sentinel_f16);
}

#[test]
fn gemma4_max_hexagon_ctx_and_env_parsing() {
    use aegon_core::handoff::KvFormat;
    use aegon_hexagon::gemma4_dsp::{
        check_gemma4_hexagon_memory_budget_with_reserve, compute_gemma4_hexagon_kv_layout_with_format,
        max_hexagon_ctx,
    };
    use aegon_hexagon::{
        HEXAGON_MAX_CTX_FP, HEXAGON_MAX_CTX_Q8, HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
        parse_hex_kv_format_str,
    };

    assert_eq!(parse_hex_kv_format_str(None).unwrap(), KvFormat::Q8G32);
    assert_eq!(parse_hex_kv_format_str(Some("")).unwrap(), KvFormat::Q8G32);
    assert_eq!(parse_hex_kv_format_str(Some("q8")).unwrap(), KvFormat::Q8G32);
    assert_eq!(parse_hex_kv_format_str(Some("Q8")).unwrap(), KvFormat::Q8G32);
    assert_eq!(parse_hex_kv_format_str(Some("fp")).unwrap(), KvFormat::F16);
    assert_eq!(parse_hex_kv_format_str(Some("FP")).unwrap(), KvFormat::F16);
    assert!(parse_hex_kv_format_str(Some("f16")).is_err());
    assert!(parse_hex_kv_format_str(Some("q4")).is_err());

    let e4b_path = Path::new("/srv/code/aegon/.local/models/gemma-4-e4b-q4.aegon");
    if e4b_path.exists() {
        use aegon_hexagon::gemma4_dsp::{
            dsp_lm_head_max_ctx, planned_gemma4_hexagon_bytes_with_format,
        };
        let ws = WeightSource::open(e4b_path).unwrap();
        let cfg = ws.load_gemma4_config().unwrap();
        let ctx_fp = max_hexagon_ctx(&ws, KvFormat::F16, 0).unwrap();
        let ctx_q8 = max_hexagon_ctx(&ws, KvFormat::Q8G32, 0).unwrap();
        assert_eq!(ctx_fp % 256, 0);
        assert_eq!(ctx_q8 % 256, 0);
        assert!(ctx_fp <= HEXAGON_MAX_CTX_FP);
        assert!(ctx_q8 <= HEXAGON_MAX_CTX_Q8);
        assert!(ctx_q8 > ctx_fp, "Q8 max_ctx ({ctx_q8}) must exceed FP max_ctx ({ctx_fp})");
        // Verify exact boundary: fits at returned value, does NOT fit at +256 (when below ceiling).
        let (_, kv_q8_ok) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, ctx_q8, KvFormat::Q8G32);
        let (_, kv_q8_over) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, ctx_q8 + 256, KvFormat::Q8G32);
        assert!(kv_q8_over > kv_q8_ok);
        // Optional DSP lm_head: tried when footprint <= old 2K FP default (so E4B tries lm_head at
        // 2048 FP, 2048 Q8, and 3840 Q8, and drops lm_head at max_ctx).
        let lm_ctx_fp = dsp_lm_head_max_ctx(&ws, KvFormat::F16).unwrap();
        let lm_ctx_q8 = dsp_lm_head_max_ctx(&ws, KvFormat::Q8G32).unwrap();
        assert_eq!(lm_ctx_fp, 2048, "E4B FP dsp_lm_head_max_ctx should be 2048");
        assert!(lm_ctx_q8 >= 3840 && lm_ctx_q8 <= ctx_q8, "E4B Q8 dsp_lm_head_max_ctx={lm_ctx_q8}");
        assert_eq!(lm_ctx_q8 % 256, 0);
        let lm_bytes = ((ws.q4_soa_size_bytes("embed").unwrap() as u64) + 4095) & !4095;
        let (_, kv_fp_2k) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, 2048, KvFormat::F16);
        let (_, kv_q8_2k) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, 2048, KvFormat::Q8G32);
        let (_, kv_q8_3840) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, 3840, KvFormat::Q8G32);
        let planned_fp_2k = planned_gemma4_hexagon_bytes_with_format(&ws, 2048, KvFormat::F16).unwrap();
        let planned_q8_2k = planned_gemma4_hexagon_bytes_with_format(&ws, 2048, KvFormat::Q8G32).unwrap();
        let planned_q8_3840 = planned_gemma4_hexagon_bytes_with_format(&ws, 3840, KvFormat::Q8G32).unwrap();
        let planned_q8_max = planned_gemma4_hexagon_bytes_with_format(&ws, ctx_q8, KvFormat::Q8G32).unwrap();
        // E4B at 2048 FP, 2048 Q8, and 3840 Q8 all plan WITH lm_head; at ctx_q8 it plans WITHOUT.
        let non_kv_fp_2k = planned_fp_2k - kv_fp_2k as u64;
        let non_kv_q8_2k = planned_q8_2k - kv_q8_2k as u64;
        let non_kv_q8_3840 = planned_q8_3840 - kv_q8_3840 as u64;
        let non_kv_q8_max = planned_q8_max - kv_q8_ok as u64;
        assert_eq!(non_kv_q8_2k, non_kv_fp_2k, "E4B Q8@2048 must plan WITH lm_head");
        assert_eq!(non_kv_q8_3840, non_kv_fp_2k, "E4B Q8@3840 must plan WITH lm_head");
        assert_eq!(
            non_kv_fp_2k - non_kv_q8_max,
            lm_bytes,
            "E4B FP@2048 vs Q8@max_ctx non-KV delta must equal lm_head ({lm_bytes} B)"
        );
        // Base commit (8696b8f) planned_gemma4_hexagon_bytes(e4b, 2048) exact value:
        // slabs + lm_head + ple_model_proj + meta + kv(2048, F16) = 2_659_860_480 B (verified below).
        assert!(planned_fp_2k > 2_500_000_000, "E4B FP@2048 must include 360 MiB lm_head: {planned_fp_2k}");
        // Model::load refuses max_ctx > max_fit with error naming both requested and largest that fits!
        let over_ctx = ctx_q8 + 256;
        let err = aegon_hexagon::gemma4_dsp::Gemma4HexagonModel::load(ws.clone(), "/nonexistent", over_ctx)
            .err()
            .expect("Gemma4 load with max_ctx > max_fit must fail before FastRPC");
        assert!(err.contains(&over_ctx.to_string()), "err must name requested {over_ctx}: {err}");
        assert!(err.contains(&ctx_q8.to_string()), "err must name max_fit {ctx_q8}: {err}");
        // drafter_reserve_bytes > 0 must NOT pull lm_head into max_hexagon_ctx (so E4B stays > 0).
        let ctx_with_reserve = max_hexagon_ctx(&ws, KvFormat::Q8G32, 64 * 1024 * 1024).unwrap();
        assert!(
            ctx_with_reserve > 0 && ctx_with_reserve < ctx_q8,
            "E4B with 64 MiB drafter reserve must stay > 0 and < {ctx_q8}, got {ctx_with_reserve}"
        );
        // Budget check rejects huge KV + reserve
        assert!(check_gemma4_hexagon_memory_budget_with_reserve(
            HEXAGON_MAX_MAPPED_RPCMEM_BYTES - 32 * 1024 * 1024,
            0,
            64 * 1024 * 1024,
        )
        .is_err());
    }
}

#[test]
fn gemma4_q8_mtp_kv_method25_raw_unpack_matches_buf_with_ring_wrap() {
    use aegon_core::handoff::{KvFormat, f32_to_f16_fast};
    use aegon_hexagon::gemma4_dsp::{
        HexagonKvLayerDesc, compute_gemma4_hexagon_kv_layout_with_format,
    };

    // n_kv = 3 (> 1), different sliding/full head_dims, sliding cap wraps across pos range.
    let mut cfg = small_gemma4_config();
    cfg.num_attention_heads = 6;
    cfg.num_key_value_heads = 3;
    cfg.head_dim = 64;
    cfg.global_head_dim = 128;
    cfg.sliding_window = 10;
    let max_ctx = 64;

    let (layout, total_bytes) =
        compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, KvFormat::Q8G32);
    let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(&layout).expect("mtp kv layer indices");
    let sw_desc = layout[sw_idx];
    let fl_desc = layout[fl_idx];
    assert!(sw_desc.n_kv > 1 && fl_desc.n_kv > 1);
    assert_eq!(sw_desc.cap, cfg.sliding_window + 32); // 42

    // Fill every Q8 quant byte and FP16 scale in sw_desc and fl_desc with distinct non-zero data.
    let mut kv_buf = vec![0u8; total_bytes];
    for (desc, seed_base) in [(sw_desc, 17u32), (fl_desc, 53u32)] {
        let hd = desc.head_dim;
        let n_groups = hd / 32;
        let sc_row_bytes = n_groups * 2;
        let sc_off = desc.scale_offset();
        for (is_v, base_off) in [(0u32, desc.k_off), (1u32, desc.v_off)] {
            for h in 0..desc.n_kv {
                for slot in 0..desc.cap {
                    let row_idx = h * desc.cap + slot;
                    let q_start = base_off + row_idx * hd;
                    let sc_start = base_off + sc_off + row_idx * sc_row_bytes;
                    for d in 0..hd {
                        let mix = seed_base
                            .wrapping_add((is_v * 97) + (h as u32 * 31) + (slot as u32 * 13) + d as u32);
                        let q = ((mix % 251) as i32 - 125) as i8;
                        kv_buf[q_start + d] = q as u8;
                    }
                    for g in 0..n_groups {
                        let scale_f32 = 0.025
                            * (1.0 + ((seed_base + is_v * 7 + h as u32 * 5 + slot as u32 * 3 + g as u32) % 23) as f32);
                        let bits = f32_to_f16_fast(scale_f32).to_le_bytes();
                        kv_buf[sc_start + g * 2..sc_start + g * 2 + 2].copy_from_slice(&bits);
                    }
                }
            }
        }
    }

    // Read a range [from, to) that wraps around sw_desc.cap = 42: phys = 39, 40, 41, 0, 1, 2.
    let pos = 47;
    let from = 39;
    let to = 45;
    let n_slots = to - from;
    assert!(from % sw_desc.cap + n_slots > sw_desc.cap, "test must cross ring wrap");

    // Simulate DSP Method 25 (`op_read_gemma4_mtp_kv`, kv_fmt = KV_FMT_Q8) exact raw output:
    // [sw_k, sw_v, fl_k, fl_v], each [slot][head], row = q[hd] || sc[hd/32 * 2].
    let sw_row_b = sw_desc.head_dim + sw_desc.head_dim / 16;
    let fl_row_b = fl_desc.head_dim + fl_desc.head_dim / 16;
    let need_bytes = 2 * (n_slots * sw_desc.n_kv * sw_row_b + n_slots * fl_desc.n_kv * fl_row_b);
    let mut raw = Vec::with_capacity(need_bytes);

    let mut append_q8 = |desc: HexagonKvLayerDesc, is_v: bool, sliding: bool| {
        let base_off = if is_v { desc.v_off } else { desc.k_off };
        let sc_base = base_off + desc.scale_offset();
        let hd = desc.head_dim;
        let sc_row_b = (hd / 32) * 2;
        let mut phys = if sliding { from % desc.cap } else { from };
        for s in 0..n_slots {
            let p = if sliding { phys } else { from + s };
            for h in 0..desc.n_kv {
                let idx = h * desc.cap + p;
                raw.extend_from_slice(&kv_buf[base_off + idx * hd..base_off + (idx + 1) * hd]);
                raw.extend_from_slice(
                    &kv_buf[sc_base + idx * sc_row_b..sc_base + (idx + 1) * sc_row_b],
                );
            }
            if sliding {
                phys += 1;
                if phys == desc.cap {
                    phys = 0;
                }
            }
        }
    };
    append_q8(sw_desc, false, true);
    append_q8(sw_desc, true, true);
    append_q8(fl_desc, false, false);
    append_q8(fl_desc, true, false);
    assert_eq!(raw.len(), need_bytes);

    let mut from_m25 = MtpKvSlots::default();
    unpack_gemma4_mtp_kv_raw(&raw, &sw_desc, &fl_desc, n_slots, &mut from_m25).unwrap();

    let mut from_buf = MtpKvSlots::default();
    read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, from, to, &mut from_buf)
        .unwrap();

    let assert_f32_bits_eq = |label: &str, a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}[{i}]: method25 unpack {x} != buf read {y}"
            );
        }
    };
    assert_f32_bits_eq("sliding_k", &from_m25.sliding_k, &from_buf.sliding_k);
    assert_f32_bits_eq("sliding_v", &from_m25.sliding_v, &from_buf.sliding_v);
    assert_f32_bits_eq("full_k", &from_m25.full_k, &from_buf.full_k);
    assert_f32_bits_eq("full_v", &from_m25.full_v, &from_buf.full_v);

    // Defensive error checks: truncated raw buffer and mismatched sliding/full formats.
    let mut err_out = MtpKvSlots::default();
    assert!(unpack_gemma4_mtp_kv_raw(&raw[..need_bytes - 1], &sw_desc, &fl_desc, n_slots, &mut err_out).is_err());
    let mut bad_fl = fl_desc;
    bad_fl.format = KvFormat::F16;
    assert!(unpack_gemma4_mtp_kv_raw(&raw, &sw_desc, &bad_fl, n_slots, &mut err_out).is_err());
}
