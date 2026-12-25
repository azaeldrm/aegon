use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::format::DATA_ALIGN;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState, copy_kv_remap,
    f16_head_major_to_q8g32, q8g32_to_f16_head_major,
};
use aegon_core::quant::f16_to_f32;
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_hexagon::gemma4_dsp::{
    MtpKvSlots, compute_gemma4_hexagon_kv_layout, export_gemma4_kv_from_hexagon_buf,
    gemma4_mtp_kv_layer_indices, import_gemma4_kv_to_hexagon_buf, pack_linear_f16_to_hvx_vhf,
    read_gemma4_mtp_kv_from_buf, unpack_gemma4_mtp_kv_raw, unpack_hvx_vhf_to_linear_f16,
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
        num_kv_shared_layers: 18,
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
        num_kv_shared_layers: 2,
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
    let raw = (x as u16) & 0x7bff;
    raw | ((x as u16) & 0x8000)
}

#[test]
fn gemma4_hexagon_layout_invariants() {
    let cfg = e4b_like_config();
    let max_ctx = 2048;
    let (layout, total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, max_ctx);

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
    let vk_swa_cap = cfg.sliding_window + 128;
    let hex_max_ctx = 2048usize;
    let (hex_layout, hex_total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, hex_max_ctx);
    assert_eq!(hex_layout.len(), 4);
    assert_eq!(hex_layout[0].cap, 544);
    assert_eq!(hex_layout[3].cap, 2048);

    for &pos in &[700usize, 2048usize] {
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

        let mut hex_exported = HandoffState::default();
        export_gemma4_kv_from_hexagon_buf(&hex_buf, &hex_layout, pos, &vk_state.logits, &mut hex_exported)
            .expect("export should succeed");
        assert_eq!(hex_exported.arch, "gemma4");
        assert_eq!(hex_exported.pos, pos);
        assert_eq!(hex_exported.logits, vk_state.logits);
        assert_eq!(hex_exported.layers.len(), hex_layout.len());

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
    let cfg = small_gemma4_config();
    let (hex_layout, hex_total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, 2048);
    let pos = 620usize;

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

    let mut bad = make_valid(16);
    bad.arch = "qwen35".into();
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    let mut bad = make_valid(3000);
    if let LayerState::Kv(kv) = &mut bad.layers[3] {
        kv.reshape(2, 512, 8192, false);
    }
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    let mut bad = make_valid(16);
    bad.layers.push(LayerState::None);
    bad.layers.push(LayerState::None);
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    let mut bad = make_valid(16);
    bad.layers[1] = LayerState::Recurrent(RecurrentLayerState::default());
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    let mut bad = make_valid(600);
    if let LayerState::Kv(kv) = &mut bad.layers[0] {
        kv.reshape(2, 256, 256, true);
    }
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    let mut bad = make_valid(16);
    bad.logits.pop();
    assert!(import_gemma4_kv_to_hexagon_buf(&bad, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf).is_err());
    assert_eq!(kv_buf, sentinel);

    let mut zero = make_valid(0);
    zero.logits.clear();
    import_gemma4_kv_to_hexagon_buf(&zero, &layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut kv_buf)
        .expect("pos=0 empty logits should succeed");
    assert_eq!(kv_buf, sentinel);
}

#[test]
fn gemma4_mtp_kv_readback_ring_wrap_eviction_and_timing() {
    let cfg = e4b_like_config();
    let max_ctx = 2048usize;
    let (layout, total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, max_ctx);
    let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(&layout).unwrap();
    assert_eq!(sw_idx, 22);
    assert_eq!(fl_idx, 23);
    let sw_desc = layout[sw_idx];
    let fl_desc = layout[fl_idx];
    assert_eq!(sw_desc.cap, 544);
    assert_eq!(fl_desc.cap, max_ctx);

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
    for p in (pos - sw_desc.cap)..pos {
        fill_pos(&mut kv_buf, sw_idx, &sw_desc, p);
    }
    for p in 0..pos {
        fill_pos(&mut kv_buf, fl_idx, &fl_desc, p);
    }

    let mut slots = MtpKvSlots::default();
    assert!(read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, 187, 190, &mut slots).is_err());
    assert!(read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, 698, 701, &mut slots).is_err());
    assert!(read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, 699, 698, &mut slots).is_err());

    read_gemma4_mtp_kv_from_buf(&kv_buf, &layout, cfg.sliding_window, pos, 699, 699, &mut slots).unwrap();
    assert!(slots.sliding_k.is_empty() && slots.full_v.is_empty());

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
fn gemma4_q8_fp16_import_matches_core_quantizer_and_error_paths_untouched() {
    use aegon_core::handoff::{KvFormat, f32_to_f16_fast};
    use aegon_hexagon::gemma4_dsp::compute_gemma4_hexagon_kv_layout_with_format;

    let mut cfg = small_gemma4_config();
    cfg.sliding_window = 16;
    let max_ctx = 64usize;
    let pos = 55usize;
    let (q8_layout, q8_total) =
        compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, KvFormat::Q8G32);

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

    let mut bad_st = fp16_state.clone();
    bad_st.layers[0] = LayerState::None;
    let sentinel_q8 = vec![0x5Au8; q8_total];
    let mut dst_q8 = sentinel_q8.clone();
    assert!(import_gemma4_kv_to_hexagon_buf(&bad_st, &q8_layout, max_ctx, cfg.sliding_window, cfg.vocab_size, &mut dst_q8).is_err());
    assert_eq!(dst_q8, sentinel_q8);
}

#[test]
fn gemma4_max_hexagon_ctx_and_env_parsing() {
    use aegon_core::handoff::KvFormat;
    use aegon_hexagon::gemma4_dsp::{
        check_gemma4_hexagon_memory_budget_with_reserve, compute_gemma4_hexagon_kv_layout_with_format,
        max_hexagon_ctx,
    };
    use aegon_hexagon::{
        HEXAGON_MAX_CTX_FP, HEXAGON_MAX_CTX_Q8, HEXAGON_DENSE_MAPPED_RPCMEM_BYTES,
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
        let (_, kv_q8_ok) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, ctx_q8, KvFormat::Q8G32);
        let (_, kv_q8_over) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, ctx_q8 + 256, KvFormat::Q8G32);
        assert!(kv_q8_over > kv_q8_ok);
        let lm_ctx_fp = dsp_lm_head_max_ctx(&ws, KvFormat::F16).unwrap();
        let lm_ctx_q8 = dsp_lm_head_max_ctx(&ws, KvFormat::Q8G32).unwrap();
        assert_eq!(lm_ctx_fp, ctx_fp, "E4B FP keeps DSP lm_head up to the fp cap");
        assert!(lm_ctx_q8 >= 32768 && lm_ctx_q8 < ctx_q8, "E4B Q8 dsp_lm_head_max_ctx={lm_ctx_q8}");
        assert_eq!(lm_ctx_q8 % 256, 0);
        let lm_bytes = ((ws.q4_soa_size_bytes("embed").unwrap() as u64) + 4095) & !4095;
        let (_, kv_fp_2k) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, 2048, KvFormat::F16);
        let (_, kv_q8_2k) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, 2048, KvFormat::Q8G32);
        let (_, kv_q8_32k) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, 32768, KvFormat::Q8G32);
        let planned_fp_2k = planned_gemma4_hexagon_bytes_with_format(&ws, 2048, KvFormat::F16).unwrap();
        let planned_q8_2k = planned_gemma4_hexagon_bytes_with_format(&ws, 2048, KvFormat::Q8G32).unwrap();
        let planned_q8_32k = planned_gemma4_hexagon_bytes_with_format(&ws, 32768, KvFormat::Q8G32).unwrap();
        let planned_q8_max = planned_gemma4_hexagon_bytes_with_format(&ws, ctx_q8, KvFormat::Q8G32).unwrap();
        let non_kv_fp_2k = planned_fp_2k - kv_fp_2k as u64;
        let non_kv_q8_2k = planned_q8_2k - kv_q8_2k as u64;
        let non_kv_q8_32k = planned_q8_32k - kv_q8_32k as u64;
        let non_kv_q8_max = planned_q8_max - kv_q8_ok as u64;
        assert_eq!(non_kv_q8_2k, non_kv_fp_2k, "E4B Q8@2048 must plan WITH lm_head");
        assert_eq!(non_kv_q8_32k, non_kv_fp_2k, "E4B Q8@32768 must plan WITH lm_head");
        assert_eq!(
            non_kv_fp_2k - non_kv_q8_max,
            lm_bytes,
            "E4B FP@2048 vs Q8@max_ctx non-KV delta must equal lm_head ({lm_bytes} B)"
        );
        assert!(planned_fp_2k > 2_500_000_000, "E4B FP@2048 must include 360 MiB lm_head: {planned_fp_2k}");
        let over_ctx = ctx_q8 + 256;
        let err = aegon_hexagon::gemma4_dsp::Gemma4HexagonModel::load(ws.clone(), "/nonexistent", over_ctx)
            .err()
            .expect("Gemma4 load with max_ctx > max_fit must fail before FastRPC");
        assert!(err.contains(&over_ctx.to_string()), "err must name requested {over_ctx}: {err}");
        assert!(err.contains(&ctx_q8.to_string()), "err must name max_fit {ctx_q8}: {err}");
        let ctx_with_reserve = max_hexagon_ctx(&ws, KvFormat::Q8G32, 512 * 1024 * 1024).unwrap();
        assert!(
            ctx_with_reserve > 0 && ctx_with_reserve < ctx_q8,
            "E4B with 512 MiB drafter reserve must stay > 0 and < {ctx_q8}, got {ctx_with_reserve}"
        );
        assert!(check_gemma4_hexagon_memory_budget_with_reserve(
            HEXAGON_DENSE_MAPPED_RPCMEM_BYTES - 32 * 1024 * 1024,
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
    assert_eq!(sw_desc.cap, cfg.sliding_window + 32);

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

    let pos = 47;
    let from = 39;
    let to = 45;
    let n_slots = to - from;
    assert!(from % sw_desc.cap + n_slots > sw_desc.cap, "test must cross ring wrap");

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

    let mut err_out = MtpKvSlots::default();
    assert!(unpack_gemma4_mtp_kv_raw(&raw[..need_bytes - 1], &sw_desc, &fl_desc, n_slots, &mut err_out).is_err());
    let mut bad_fl = fl_desc;
    bad_fl.format = KvFormat::F16;
    assert!(unpack_gemma4_mtp_kv_raw(&raw, &sw_desc, &bad_fl, n_slots, &mut err_out).is_err());
}
