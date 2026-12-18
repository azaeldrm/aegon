use std::time::Instant;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::format::DATA_ALIGN;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, LayerState, RecurrentLayerState, VhfLayerRef, VhfTransferView,
    copy_kv_remap, f16_head_major_to_q8g32, q8g32_to_f16_head_major,
};
use aegon_hexagon::gemma4_dsp::{
    build_gemma4_hexagon_vhf_layers, compute_gemma4_hexagon_kv_layout,
    export_gemma4_kv_from_hexagon_buf, import_gemma4_kv_to_hexagon_buf,
    import_gemma4_vhf_to_hexagon_buf, pack_linear_f16_to_hvx_vhf, unpack_hvx_vhf_to_linear_f16,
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
