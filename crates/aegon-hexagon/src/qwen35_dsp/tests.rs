    use super::*;

    #[test]
    fn bias_router_i8_respects_sigmoid_bias_and_batch_voting() {
        let hs = 4usize;
        let num_experts = 8usize;
        let mut router = vec![0.0f32; num_experts * hs];
        for e in 0..4 {
            router[e * hs + e] = 1.5;
        }
        let mut bias = vec![0.0f32; num_experts];
        bias[7] = 0.6;
        let r8 = BiasRouterI8::new(&router, Some(&bias), num_experts);

        let h1 = [1.0f32, 0.2, 0.0, 0.0];
        let mut out = Vec::new();
        let mut scratch = Vec::new();
        r8.predict_batch(&h1, 1, 2, 2, &mut out, &mut scratch);
        assert_eq!(out, vec![7, 0]);

        let h3 = [
            0.0f32, 1.0, 0.0, 0.0,
            0.0f32, 1.0, 0.0, 0.0,
            0.0f32, 0.0, 1.0, 0.0,
        ];
        r8.predict_batch(&h3, 3, 2, 3, &mut out, &mut scratch);
        assert_eq!(out, vec![7, 1, 2]);
    }

    #[test]
    fn q35_moe_l2_and_cache_batch_sizing_minicpm5_and_lfm25() {
        let minicpm = Qwen35Config {
            vocab_size: 130_560,
            hidden_size: 2048,
            intermediate_size: 8192,
            num_hidden_layers: 28,
            full_attention_interval: 1,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            rotary_dim: 128,
            mrope_sections: [0, 0, 0],
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: false,
            eos_token_ids: vec![2],
            qk_norm: false,
            gated_attention: true,
            attention_scale: 1.0 / 128.0f32.sqrt(),
            conv_mix: None,
            moe: Some(MoeFfnConfig {
                num_experts: 160,
                top_k: 16,
                expert_intermediate: 512,
                shared_intermediate: 512,
                first_moe_layer: 1,
                routed_scaling: 3.66,
                norm_eps: 1e-20,
            }),
        };
        let m = minicpm.moe.as_ref().unwrap();
        assert!(q35_moe_batch_fits_l2(&minicpm, m, 32));
        assert_eq!(compute_q35_moe_max_prefill_batch(&minicpm, m, 950, 32), 32);
        assert_eq!(compute_q35_moe_max_prefill_batch(&minicpm, m, 80, 32), 4);

        let lfm = Qwen35Config {
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            gated_attention: false,
            moe: Some(MoeFfnConfig {
                num_experts: 32,
                top_k: 4,
                expert_intermediate: 1792,
                shared_intermediate: 0,
                first_moe_layer: 0,
                routed_scaling: 1.0,
                norm_eps: 1e-20,
            }),
            ..minicpm
        };
        let lm = lfm.moe.as_ref().unwrap();
        assert!(q35_moe_batch_fits_l2(&lfm, lm, 32));
        assert_eq!(compute_q35_moe_max_prefill_batch(&lfm, lm, 64, 32), 32);
    }

    #[test]
    fn qwen35_deltanet_snap_and_static_budget_matches_634fa44() {
        use aegon_core::config::ConvMixConfig;

        let make_qwen35 = |hs: usize, inter: usize, layers: usize, n_h: usize, n_kv: usize, n_vh: usize| {
            Qwen35Config {
                vocab_size: 248_320,
                hidden_size: hs,
                intermediate_size: inter,
                num_hidden_layers: layers,
                full_attention_interval: 4,
                num_attention_heads: n_h,
                num_key_value_heads: n_kv,
                head_dim: 256,
                rotary_dim: 64,
                mrope_sections: [11, 11, 10],
                rope_theta: 10_000_000.0,
                rms_norm_eps: 1e-6,
                ssm_conv_kernel: 4,
                ssm_state_size: 128,
                ssm_num_k_heads: 16,
                ssm_num_v_heads: n_vh,
                ssm_inner_size: n_vh * 128,
                tie_word_embeddings: true,
                eos_token_ids: vec![248_044],
                qk_norm: true,
                gated_attention: true,
                attention_scale: 1.0 / 256.0f32.sqrt(),
                conv_mix: None,
                moe: None,
            }
        };

        let cases = [
            ("Qwen3.5-2B", make_qwen35(2048, 6144, 24, 8, 2, 16), 1_000_000_000u64, 260_000_000usize, 8192usize),
            ("Qwen3.5-4B", make_qwen35(2560, 9216, 32, 16, 4, 32), 1_800_000_000u64, 320_000_000usize, 12288usize),
            ("Qwen3.5-9B", make_qwen35(4096, 12288, 32, 16, 4, 32), 2_000_000_000u64, 512_000_000usize, 16384usize),
        ];

        let kv_cap = 4096usize;
        for (name, cfg, total_slab_bytes, lm_head_size, meta_size) in &cases {
            let (max_b, stride, snap_bytes) = qwen35_snap_budget_bytes(cfg, kv_cap);
            assert_eq!(max_b, MAX_VERIFY_BATCH_DELTANET, "{name} must keep B<=4 (3 snapshot slots)");

            let state_layout = Qwen35HexStateLayout::from_config(cfg, kv_cap);
            let mut cursor_634 = 0u64;
            for off in &state_layout.layers {
                if let Qwen35HexLayerOff::DeltaNet { .. } = *off {
                    cursor_634 = align_up(cursor_634, DATA_ALIGN);
                    cursor_634 += (state_layout.conv_len * 4) as u64;
                    cursor_634 = align_up(cursor_634, DATA_ALIGN);
                    cursor_634 += (state_layout.s_len * 4) as u64;
                }
            }
            let stride_634 = align_up(cursor_634, DATA_ALIGN) as usize;
            let snap_634 = align_up((3 * stride_634) as u64, 4096);
            let static_634 = total_slab_bytes
                + (*lm_head_size as u64)
                + (*meta_size as u64)
                + (state_layout.total_bytes as u64)
                + snap_634;

            assert_eq!(stride, stride_634, "{name} snap_step_stride diverged from 634fa44");
            assert_eq!(snap_bytes, snap_634, "{name} snap_total_bytes diverged from 634fa44");

            let static_now = qwen35_static_mapped_bytes(
                *total_slab_bytes,
                *lm_head_size,
                *meta_size,
                state_layout.total_bytes,
                snap_bytes,
                false,
            );
            assert_eq!(static_now, static_634, "{name} static_mapped_bytes diverged from 634fa44");

            let mb_per_slot = stride as f64 / (1024.0 * 1024.0);
            let saved_mb = (align_up((7 * stride) as u64, 4096) - snap_bytes) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[snap-budget] {name}: max_b={max_b} slots=3 stride={stride} B ({mb_per_slot:.2} MiB/slot) \
                 snap={:.2} MiB (saved {:.2} MiB vs 7 slots)",
                snap_bytes as f64 / (1024.0 * 1024.0),
                saved_mb
            );
        }

        let lfm3 = Qwen35Config {
            vocab_size: 65536,
            hidden_size: 2048,
            intermediate_size: 7168,
            num_hidden_layers: 20,
            full_attention_interval: 4,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            mrope_sections: [0, 0, 0],
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: true,
            eos_token_ids: vec![7],
            qk_norm: true,
            gated_attention: false,
            attention_scale: 1.0 / 8.0,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: (0..20)
                    .map(|l| match l % 4 {
                        0 | 1 => DenseLayerKind::ShortConv,
                        2 => DenseLayerKind::SlidingAttn,
                        _ => DenseLayerKind::FullAttn,
                    })
                    .collect(),
                conv_kernel: 7,
                sliding_window: 256,
                sliding_rope_theta: 10_000.0,
                sandwich_norm: true,
                head_gate: true,
            }),
            moe: None,
        };
        let (lfm3_b, lfm3_stride, lfm3_snap) = qwen35_snap_budget_bytes(&lfm3, kv_cap);
        assert_eq!(lfm3_b, MAX_VERIFY_BATCH_NO_DELTANET);
        assert!(lfm3_stride > 0 && lfm3_snap == align_up((7 * lfm3_stride) as u64, 4096));
    }

    #[test]
    fn aux_tap_owner_tracker_multi_session_and_zero_overhead() {
        let tracker = AuxTapOwnerTracker::new();
        let mut dsp_cfg = AegonAuxTapCfg::default();
        let mut rpc_calls = 0usize;

        let make_cfg = |va: u32, layers: &[u32]| -> AegonAuxTapCfg {
            let mut c = AegonAuxTapCfg::default();
            c.tap_buf_dsp_va = va;
            c.hs = 256;
            c.num_taps = layers.len() as u32;
            c.row_stride_f32 = c.num_taps * c.hs;
            for (i, &l) in layers.iter().enumerate() {
                c.tap_layers[i] = l;
            }
            c
        };

        let s_plain = tracker.alloc_session_id();
        for _ in 0..10 {
            tracker
                .ensure_active(s_plain, None, |c| {
                    rpc_calls += 1;
                    dsp_cfg = *c;
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(rpc_calls, 0);
        assert_eq!(tracker.current_owner(), 0);
        assert_eq!(dsp_cfg.num_taps, 0);

        let s_a = tracker.alloc_session_id();
        let cfg_a = make_cfg(0x1000_0000, &[0, 2, 3]);
        tracker
            .install(s_a, &cfg_a, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 1);
        assert_eq!(tracker.current_owner(), s_a);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x1000_0000);
        for _ in 0..10 {
            tracker
                .ensure_active(s_a, Some(&cfg_a), |c| {
                    rpc_calls += 1;
                    dsp_cfg = *c;
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(rpc_calls, 1, "single tapped session must incur 0 extra RPCs per step");

        tracker
            .ensure_active(s_plain, None, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 2);
        assert_eq!(tracker.current_owner(), 0);
        assert_eq!(dsp_cfg.num_taps, 0);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0);

        tracker
            .ensure_active(s_plain, None, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 2);

        tracker
            .ensure_active(s_a, Some(&cfg_a), |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 3);
        assert_eq!(tracker.current_owner(), s_a);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x1000_0000);

        let s_b = tracker.alloc_session_id();
        let cfg_b = make_cfg(0x2000_0000, &[1, 3, 5]);
        tracker
            .install(s_b, &cfg_b, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 4);
        assert_eq!(tracker.current_owner(), s_b);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x2000_0000);

        tracker
            .release_if_owner(s_a, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 4, "dropping non-owner session A must not clear B's tap");
        assert_eq!(tracker.current_owner(), s_b);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x2000_0000);

        tracker
            .ensure_active(s_b, Some(&cfg_b), |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 4);

        let s_c = tracker.alloc_session_id();
        let cfg_c = make_cfg(0x3000_0000, &[0, 1]);
        tracker
            .install(s_c, &cfg_c, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 5);
        assert_eq!(tracker.current_owner(), s_c);

        tracker
            .release_if_owner(s_c, |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 6, "dropping owner session C must clear global tap before freeing its VA");
        assert_eq!(tracker.current_owner(), 0);
        assert_eq!(dsp_cfg.num_taps, 0);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0);

        tracker
            .ensure_active(s_b, Some(&cfg_b), |c| {
                rpc_calls += 1;
                dsp_cfg = *c;
                Ok(())
            })
            .unwrap();
        assert_eq!(rpc_calls, 7);
        assert_eq!(tracker.current_owner(), s_b);
        assert_eq!(dsp_cfg.tap_buf_dsp_va, 0x2000_0000);
        assert_eq!(dsp_cfg.tap_layers[..3], [1, 3, 5]);
    }

    #[test]
    fn qwen35_hmx_prefill_l2_budget_all_six_dense_models() {
        use aegon_core::config::ConvMixConfig;
        let qwen35_2b = Qwen35Config {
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
            eos_token_ids: vec![248044],
            qk_norm: true,
            gated_attention: true,
            attention_scale: Qwen35Config::default_attention_scale(256),
            moe: None,
            conv_mix: None,
        };
        let qwen35_4b = Qwen35Config {
            hidden_size: 2560,
            intermediate_size: 9216,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            ssm_num_v_heads: 32,
            ssm_inner_size: 4096,
            ..qwen35_2b.clone()
        };
        let mut lfm_kinds = vec![DenseLayerKind::ShortConv; 13];
        lfm_kinds.extend(std::iter::repeat_n(DenseLayerKind::FullAttn, 6));
        lfm_kinds.extend(std::iter::repeat_n(DenseLayerKind::SlidingAttn, 5));
        let lfm3_1_7b = Qwen35Config {
            hidden_size: 2048,
            intermediate_size: 7680,
            num_hidden_layers: 24,
            full_attention_interval: 1,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            rotary_dim: 64,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            qk_norm: true,
            gated_attention: false,
            attention_scale: Qwen35Config::default_attention_scale(128),
            conv_mix: Some(ConvMixConfig {
                layer_kinds: lfm_kinds,
                conv_kernel: 7,
                sandwich_norm: true,
                head_gate: true,
                sliding_window: 256,
                sliding_rope_theta: 10_000.0,
            }),
            ..qwen35_2b.clone()
        };
        let minicpm5_2b = Qwen35Config {
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 42,
            full_attention_interval: 1,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            rotary_dim: 128,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            qk_norm: false,
            gated_attention: false,
            attention_scale: Qwen35Config::default_attention_scale(128),
            conv_mix: None,
            ..qwen35_2b.clone()
        };
        let granite_3b = Qwen35Config {
            hidden_size: 2560,
            intermediate_size: 8192,
            num_hidden_layers: 40,
            num_attention_heads: 40,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            attention_scale: 1.0 / 64.0,
            ..minicpm5_2b.clone()
        };
        let granite_8b = Qwen35Config {
            hidden_size: 4096,
            intermediate_size: 12800,
            num_hidden_layers: 40,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rotary_dim: 128,
            attention_scale: 1.0 / 128.0,
            ..minicpm5_2b.clone()
        };

        assert_eq!(qwen35_hmx_prefill_l2_bytes(&qwen35_2b, 128), 8192 * 1024);
        assert_eq!(qwen35_hmx_prefill_l2_bytes(&qwen35_4b, 128), 11776 * 1024);
        assert_eq!(qwen35_hmx_prefill_l2_bytes(&lfm3_1_7b, 128), 9728 * 1024);
        assert_eq!(qwen35_hmx_prefill_l2_bytes(&minicpm5_2b, 128), 8192 * 1024);
        assert_eq!(qwen35_hmx_prefill_l2_bytes(&granite_3b, 128), 10752 * 1024);
        assert_eq!(qwen35_hmx_prefill_l2_bytes(&granite_8b, 128), 16896 * 1024);
        assert_eq!(qwen35_hmx_prefill_l2_bytes(&granite_8b, 96), 12672 * 1024);
        assert_eq!(qwen35_hmx_max_prefill_batch(&qwen35_2b), 128);
        assert_eq!(qwen35_hmx_max_prefill_batch(&qwen35_4b), 128);
        assert_eq!(qwen35_hmx_max_prefill_batch(&lfm3_1_7b), 128);
        assert_eq!(qwen35_hmx_max_prefill_batch(&minicpm5_2b), 128);
        assert_eq!(qwen35_hmx_max_prefill_batch(&granite_3b), 128);
        assert_eq!(qwen35_hmx_max_prefill_batch(&granite_8b), 96);
        assert!(qwen35_hmx_prefill_l2_bytes(&granite_8b, 128) > QWEN35_PREFILL_L2_BYTES);
        assert!(qwen35_hmx_prefill_l2_bytes(&granite_8b, 96) <= QWEN35_PREFILL_L2_BYTES);
    }

    #[test]
    fn hvx_host_hmx_sim_qwen35_prefill() {
        let dsp_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dsp/aegon_dsp");
        let src = dsp_dir.join("hmx_qwen35_verify.c");
        let bin = std::env::temp_dir().join(format!(
            "aegon_hmx_qwen35_verify_{}",
            std::process::id()
        ));
        let status = std::process::Command::new("cc")
            .args([
                "-O0",
                "-pthread",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-Werror",
                "-I",
            ])
            .arg(&dsp_dir)
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .status()
            .expect("compile hmx_qwen35_verify.c");
        assert!(status.success(), "compiling hmx_qwen35_verify.c failed");

        let out = std::process::Command::new(&bin)
            .output()
            .expect("run hmx_qwen35_verify");
        let _ = std::fs::remove_file(&bin);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!("{stdout}");
        assert!(
            out.status.success(),
            "hmx_qwen35_verify failed:\n{stdout}\n{stderr}"
        );
        assert!(stdout.contains("PASS: hmx_qwen35_verify"));
    }

    #[test]
    fn qwen35_prefill_block_plan_identical_with_and_without_aux_taps() {
        let lfm3_1_7b = Qwen35Config {
            vocab_size: 65536,
            hidden_size: 2048,
            intermediate_size: 8192,
            num_hidden_layers: 24,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![7],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: true,
            gated_attention: false,
            qk_norm: true,
            attention_scale: 1.0 / 8.0,
            moe: None,
            conv_mix: Some(aegon_core::config::ConvMixConfig {
                layer_kinds: vec![DenseLayerKind::ShortConv; 24],
                conv_kernel: 3,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        };
        let granite_3b = Qwen35Config {
            hidden_size: 2560,
            intermediate_size: 8192,
            num_hidden_layers: 40,
            num_attention_heads: 40,
            num_key_value_heads: 8,
            head_dim: 64,
            rotary_dim: 64,
            conv_mix: None,
            ..lfm3_1_7b.clone()
        };
        let granite_8b = Qwen35Config {
            hidden_size: 4096,
            intermediate_size: 12800,
            num_hidden_layers: 40,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rotary_dim: 128,
            conv_mix: None,
            ..lfm3_1_7b.clone()
        };

        let lengths = [1usize, 31, 32, 33, 64, 95, 96, 97, 127, 128, 129, 200, 300];
        for (cfg, exp_hmx_b) in [(&lfm3_1_7b, 128usize), (&granite_3b, 128), (&granite_8b, 96)] {
            let b_hmx = qwen35_prefill_batch_size(cfg, true, None, None);
            assert_eq!(b_hmx, exp_hmx_b);
            let b_hvx = qwen35_prefill_batch_size(cfg, false, None, None);
            assert_eq!(b_hvx, Q4_PREFILL_MAX_B);
            let b_moe = qwen35_prefill_batch_size(cfg, true, Some(Q4_PREFILL_MAX_B), None);
            assert_eq!(b_moe, Q4_PREFILL_MAX_B);
            let b_moe16 = qwen35_prefill_batch_size(cfg, true, Some(16), None);
            assert_eq!(b_moe16, 16);

            for &len in &lengths {
                let plan_plain = qwen35_prefill_block_plan(len, b_hmx);
                let plan_tapped = qwen35_prefill_block_plan(len, b_hmx);
                assert_eq!(plan_plain, plan_tapped);
                assert_eq!(plan_plain.iter().sum::<usize>(), len);
                assert!(plan_plain.iter().all(|&b| b >= 1 && b <= b_hmx));
                let mut total_pieces_rows = 0usize;
                for &blk in &plan_tapped {
                    let mut done = 0usize;
                    while done < blk {
                        let piece = (blk - done).min(Q4_PREFILL_MAX_B);
                        assert!((1..=Q4_PREFILL_MAX_B).contains(&piece));
                        done += piece;
                        total_pieces_rows += piece;
                    }
                }
                assert_eq!(total_pieces_rows, len);
            }
        }
        assert_eq!(align_up((128 * 5 * 2048 * 4) as u64, 4096), 5 * 1024 * 1024);
        assert_eq!(align_up((128 * 5 * 2560 * 4) as u64, 4096), 6553600);
    }

    #[cfg(target_os = "linux")]
    const QWEN35_HMX_EMU_SHIM_C: &str = r#"
#define _GNU_SOURCE
#define AEGON_HMX_HOST_SIM 1
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) return NULL;
    uintptr_t u = (uintptr_t)p;
    if (u == 0u || u + sz > (uintptr_t)0xFFFFFFFFu) {
        munmap(p, sz);
        return NULL;
    }
    memset(p, 0, sz);
    return p;
}

static void xfree_low32(void *p, size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    munmap(p, sz);
}

typedef struct {
    void *ptr;
    size_t size;
} host_alloc_t;

static pthread_mutex_t g_alloc_mu = PTHREAD_MUTEX_INITIALIZER;
static host_alloc_t g_allocs[2048];
static size_t g_alloc_n = 0;

void rpcmem_init(void) {}

void *rpcmem_alloc2(int heapid, uint32_t flags, size_t size) {
    (void)heapid; (void)flags;
    size_t sz = (size + 4095u) & ~(size_t)4095u;
    if (sz == 0) sz = 4096u;
    void *p = xalloc_low32(sz);
    pthread_mutex_lock(&g_alloc_mu);
    if (g_alloc_n < 2048) {
        g_allocs[g_alloc_n].ptr = p;
        g_allocs[g_alloc_n].size = sz;
        g_alloc_n++;
    }
    pthread_mutex_unlock(&g_alloc_mu);
    return p;
}

void *rpcmem_alloc(int heapid, uint32_t flags, int size) {
    return rpcmem_alloc2(heapid, flags, (size > 0) ? (size_t)size : 4096u);
}

void rpcmem_free(void *po) {
    if (!po) return;
    size_t sz = 0;
    pthread_mutex_lock(&g_alloc_mu);
    for (size_t i = 0; i < g_alloc_n; i++) {
        if (g_allocs[i].ptr == po) {
            sz = g_allocs[i].size;
            g_allocs[i] = g_allocs[--g_alloc_n];
            break;
        }
    }
    pthread_mutex_unlock(&g_alloc_mu);
    if (sz > 0) xfree_low32(po, sz);
}

int rpcmem_to_fd(void *po) { return po ? 100 : -1; }

int remote_mem_map(int domain, int fd, int flags, uint64_t vaddrin, size_t size, uint64_t *vaddrout) {
    (void)domain; (void)flags; (void)size;
    if (fd < 0 || !vaddrout || vaddrin == 0 || vaddrin > 0xFFFFFFFFULL) return -1;
    *vaddrout = vaddrin;
    return 0;
}

int remote_mem_unmap(int domain, uint64_t vaddr, size_t size) {
    (void)domain; (void)vaddr; (void)size;
    return 0;
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    (void)req; (void)data; (void)datalen;
    return 0;
}

int remote_handle64_open(const char *uri, uint64_t *h) {
    (void)uri;
    if (!h) return -1;
    *h = 1ULL;
    return 0;
}

int remote_handle64_control(uint64_t h, uint32_t req, void *data, uint32_t datalen) {
    (void)h; (void)req; (void)data; (void)datalen;
    return 0;
}

int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    return aegon_dsp_skel_handle_invoke(h, sc, pra);
}

int remote_handle64_close(uint64_t h) {
    (void)h;
    return 0;
}
"#;

    #[cfg(target_os = "linux")]
    fn write_synth_dense_qwen35_pack(path: &std::path::Path) {
        use aegon_core::config::ConvMixConfig;
        use aegon_core::format::{AegonWriter, ArchId, DType};
        use aegon_core::quant::{
            q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
        };
        use aegon_core::tokenizer::{AegonTokenizer, PreTokenizer};

        let (hs, inter, nh, nkv, hd, vocab, conv_k) =
            (256usize, 256usize, 4usize, 2usize, 64usize, 64usize, 3usize);
        let layer_kinds = vec![
            DenseLayerKind::ShortConv,
            DenseLayerKind::FullAttn,
            DenseLayerKind::ShortConv,
            DenseLayerKind::FullAttn,
        ];
        let target_cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            num_hidden_layers: layer_kinds.len(),
            num_attention_heads: nh,
            num_key_value_heads: nkv,
            head_dim: hd,
            rotary_dim: hd,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![0],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: false,
            gated_attention: false,
            qk_norm: true,
            attention_scale: 1.0 / (hd as f32).sqrt(),
            moe: None,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: layer_kinds.clone(),
                conv_kernel: conv_k,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        };

        let mut seed = 0xA1E0_7733u64;
        let gen_f32 = |seed: &mut u64, n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    *seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((*seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale
                })
                .collect()
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let ones_bytes =
            |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
        let q4_mat = |seed: &mut u64, r: usize, c: usize| -> Vec<u8> {
            let vals = gen_f32(seed, r * c, 0.12);
            quantize_matrix_q4_g32(&vals, r, c)
        };
        let rowpacked = |seed: &mut u64, r: usize, c: usize| -> Vec<u8> {
            let vals = gen_f32(seed, r * c, 0.25);
            let rs = q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                quantize_row_packed_q4_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        };

        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 1,
            eos_id: 0,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: PreTokenizer::ByteLevelCl100kBase,
        };

        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut wr = AegonWriter::create(
            path,
            ArchId::GqaDense,
            &target_cfg.to_json_bytes(),
            &tok.to_bytes(),
        )
        .unwrap();
        wr.add_tensor(
            "token_embd.weight",
            DType::Q4G32,
            &[vocab as u64, hs as u64],
            &rowpacked(&mut seed, vocab, hs),
        )
        .unwrap();
        wr.add_tensor(
            "output.weight",
            DType::Q4G32,
            &[vocab as u64, hs as u64],
            &q4_mat(&mut seed, vocab, hs),
        )
        .unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_bytes(hs))
            .unwrap();
        for (l, &k) in layer_kinds.iter().enumerate() {
            wr.add_tensor(
                &format!("blk.{l}.attn_norm.weight"),
                DType::F32,
                &[hs as u64],
                &ones_bytes(hs),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.post_attention_norm.weight"),
                DType::F32,
                &[hs as u64],
                &ones_bytes(hs),
            )
            .unwrap();
            if k == DenseLayerKind::ShortConv {
                wr.add_tensor(
                    &format!("blk.{l}.shortconv.in_proj.weight"),
                    DType::Q4G32,
                    &[(3 * hs) as u64, hs as u64],
                    &q4_mat(&mut seed, 3 * hs, hs),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("blk.{l}.shortconv.out_proj.weight"),
                    DType::Q4G32,
                    &[hs as u64, hs as u64],
                    &q4_mat(&mut seed, hs, hs),
                )
                .unwrap();
                let conv_w = gen_f32(&mut seed, hs * conv_k, 0.15);
                wr.add_tensor(
                    &format!("blk.{l}.shortconv.conv.weight"),
                    DType::F32,
                    &[hs as u64, conv_k as u64],
                    &f32_bytes(&conv_w),
                )
                .unwrap();
            } else {
                wr.add_tensor(
                    &format!("blk.{l}.attn_q.weight"),
                    DType::Q4G32,
                    &[q_dim as u64, hs as u64],
                    &q4_mat(&mut seed, q_dim, hs),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("blk.{l}.attn_k.weight"),
                    DType::Q4G32,
                    &[kv_dim as u64, hs as u64],
                    &q4_mat(&mut seed, kv_dim, hs),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("blk.{l}.attn_v.weight"),
                    DType::Q4G32,
                    &[kv_dim as u64, hs as u64],
                    &q4_mat(&mut seed, kv_dim, hs),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("blk.{l}.attn_output.weight"),
                    DType::Q4G32,
                    &[hs as u64, q_dim as u64],
                    &q4_mat(&mut seed, hs, q_dim),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("blk.{l}.attn_q_norm.weight"),
                    DType::F32,
                    &[hd as u64],
                    &ones_bytes(hd),
                )
                .unwrap();
                wr.add_tensor(
                    &format!("blk.{l}.attn_k_norm.weight"),
                    DType::F32,
                    &[hd as u64],
                    &ones_bytes(hd),
                )
                .unwrap();
            }
            wr.add_tensor(
                &format!("blk.{l}.ffn_gate.weight"),
                DType::Q4G32,
                &[inter as u64, hs as u64],
                &q4_mat(&mut seed, inter, hs),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.ffn_up.weight"),
                DType::Q4G32,
                &[inter as u64, hs as u64],
                &q4_mat(&mut seed, inter, hs),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.ffn_down.weight"),
                DType::Q4G32,
                &[hs as u64, inter as u64],
                &q4_mat(&mut seed, hs, inter),
            )
            .unwrap();
        }
        wr.finish().unwrap();
    }

    #[cfg(target_os = "linux")]
    fn assert_handoff_bits_equal(a: &HandoffState, b: &HandoffState, label: &str) {
        use aegon_core::handoff::LayerState;
        assert_eq!(a.arch, b.arch, "{label}: arch");
        assert_eq!(a.pos, b.pos, "{label}: pos");
        assert_eq!(a.rope_delta, b.rope_delta, "{label}: rope_delta");
        assert_eq!(a.layers.len(), b.layers.len(), "{label}: layers.len");
        for (i, (la, lb)) in a.layers.iter().zip(&b.layers).enumerate() {
            match (la, lb) {
                (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                    assert_eq!(ka.n_kv, kb.n_kv, "{label}: kv[{i}] n_kv");
                    assert_eq!(ka.head_dim, kb.head_dim, "{label}: kv[{i}] head_dim");
                    assert_eq!(ka.cap, kb.cap, "{label}: kv[{i}] cap");
                    assert_eq!(ka.sliding, kb.sliding, "{label}: kv[{i}] sliding");
                    assert_eq!(ka.k, kb.k, "{label}: kv[{i}] k differs");
                    assert_eq!(ka.v, kb.v, "{label}: kv[{i}] v differs");
                }
                (LayerState::Recurrent(ra), LayerState::Recurrent(rb)) => {
                    assert_eq!(ra.conv.len(), rb.conv.len(), "{label}: rec[{i}] conv len");
                    for (j, (&xa, &xb)) in ra.conv.iter().zip(&rb.conv).enumerate() {
                        assert_eq!(
                            xa.to_bits(),
                            xb.to_bits(),
                            "{label}: rec[{i}].conv[{j}] differs ({xa} vs {xb})"
                        );
                    }
                    assert_eq!(ra.s.len(), rb.s.len(), "{label}: rec[{i}] s len");
                    for (j, (&xa, &xb)) in ra.s.iter().zip(&rb.s).enumerate() {
                        assert_eq!(
                            xa.to_bits(),
                            xb.to_bits(),
                            "{label}: rec[{i}].s[{j}] differs ({xa} vs {xb})"
                        );
                    }
                }
                (LayerState::None, LayerState::None) => {}
                _ => panic!("{label}: layer[{i}] variant mismatch"),
            }
        }
        assert_eq!(a.logits.len(), b.logits.len(), "{label}: logits.len");
        for (j, (&xa, &xb)) in a.logits.iter().zip(&b.logits).enumerate() {
            assert_eq!(
                xa.to_bits(),
                xb.to_bits(),
                "{label}: handoff logits[{j}] differs ({xa} vs {xb})"
            );
        }
    }

    #[cfg(target_os = "linux")]
    fn run_qwen35_aux_tap_emu_child(dsp_dir: &std::path::Path, model_path: &std::path::Path) {
        use aegon_core::vision::ImageEmbeds;

        struct RecordingTapSink {
            prefer_dev: bool,
            aux_dim: usize,
            expected_pos: usize,
            pieces: Vec<(usize, usize, u64)>,
            rows: Vec<f32>,
        }
        impl AuxHiddenSink for RecordingTapSink {
            fn prefers_device_buffer(&self) -> bool {
                self.prefer_dev
            }
            fn on_aux_chunk(
                &mut self,
                start_pos: usize,
                count: usize,
                chunk: AuxHiddenChunk<'_>,
            ) -> Result<(), String> {
                assert_eq!(start_pos, self.expected_pos, "non-contiguous aux chunk start_pos");
                assert!(
                    (1..=Q4_PREFILL_MAX_B).contains(&count),
                    "chunk count {count} exceeds Q4_PREFILL_MAX_B"
                );
                match chunk {
                    AuxHiddenChunk::DeviceBuffer {
                        handle,
                        byte_offset,
                        dtype,
                    } => {
                        assert_eq!(dtype, AuxHiddenDtype::F32);
                        assert_ne!(handle, 0);
                        let ptr = (handle + byte_offset) as usize as *const f32;
                        // SAFETY: host emulator maps rpcmem directly at its 32-bit host address.
                        let sl = unsafe { std::slice::from_raw_parts(ptr, count * self.aux_dim) };
                        self.rows.extend_from_slice(sl);
                        self.pieces.push((start_pos, count, byte_offset));
                    }
                    AuxHiddenChunk::HostF32(sl) => {
                        assert_eq!(sl.len(), count * self.aux_dim);
                        self.rows.extend_from_slice(sl);
                        self.pieces.push((start_pos, count, 0));
                    }
                }
                self.expected_pos += count;
                Ok(())
            }
            fn rollback(&mut self, pos: usize) {
                self.expected_pos = pos;
                self.rows.truncate(pos * self.aux_dim);
            }
        }

        let ws = WeightSource::open(model_path).unwrap();
        let model = Arc::new(Qwen35HexagonModel::load(ws, dsp_dir.to_str().unwrap(), 512).unwrap());
        assert!(model.hmx_on, "expected HMX host sim to enable model.hmx_on");
        let hmx_b = qwen35_hmx_max_prefill_batch(&model.cfg);
        assert_eq!(hmx_b, 128);

        let tap_layers = [0usize, 2, 3];
        let aux_dim = tap_layers.len() * model.cfg.hidden_size;
        let row_bytes = (aux_dim * 4) as u64;

        let mut plain_s = Qwen35HexagonSession::new(Arc::clone(&model), 512, 2).unwrap();
        let mut dev_s = Qwen35HexagonSession::new(Arc::clone(&model), 512, 2).unwrap();
        let mut host_s = Qwen35HexagonSession::new(Arc::clone(&model), 512, 2).unwrap();
        dev_s.set_aux_hidden_layers(&tap_layers).unwrap();
        host_s.set_aux_hidden_layers(&tap_layers).unwrap();
        assert_eq!(dev_s.aux_tap_max_rows, 128);
        assert_eq!(host_s.aux_tap_max_rows, 128);

        let lengths = [1usize, 31, 32, 33, 64, 95, 96, 97, 127, 128, 129, 200, 300];
        for &len in &lengths {
            let toks: Vec<u32> = (0..len).map(|i| ((i * 7 + 3) % 62 + 1) as u32).collect();
            plain_s.reset();
            dev_s.reset();
            host_s.reset();

            let mut dev_sink = RecordingTapSink {
                prefer_dev: true,
                aux_dim,
                expected_pos: 0,
                pieces: Vec::new(),
                rows: Vec::new(),
            };
            let mut host_sink = RecordingTapSink {
                prefer_dev: false,
                aux_dim,
                expected_pos: 0,
                pieces: Vec::new(),
                rows: Vec::new(),
            };

            plain_s.prefill_tokens(&toks).unwrap();
            dev_s.prefill_tokens_with_aux(&toks, Some(&mut dev_sink)).unwrap();
            host_s.prefill_tokens_with_aux(&toks, Some(&mut host_sink)).unwrap();

            assert_eq!(dev_sink.expected_pos, len);
            assert_eq!(host_sink.expected_pos, len);
            assert_eq!(dev_sink.rows.len(), len * aux_dim);
            assert_eq!(host_sink.rows.len(), len * aux_dim);

            let plan = qwen35_prefill_block_plan(len, hmx_b);
            let mut expected_pieces = Vec::new();
            let mut blk_start = 0usize;
            for blk in plan {
                let mut d = 0usize;
                while d < blk {
                    let p = (blk - d).min(Q4_PREFILL_MAX_B);
                    expected_pieces.push((blk_start + d, p, (d as u64) * row_bytes));
                    d += p;
                }
                blk_start += blk;
            }
            assert_eq!(dev_sink.pieces, expected_pieces, "device piece plan mismatch for len={len}");

            for i in 0..(len * aux_dim) {
                assert_eq!(
                    dev_sink.rows[i].to_bits(),
                    host_sink.rows[i].to_bits(),
                    "len={len}: dev vs host tap diff at flat idx {i}"
                );
            }

            let mut st_plain = HandoffState::default();
            let mut st_dev = HandoffState::default();
            let mut st_host = HandoffState::default();
            plain_s.export_state(&mut st_plain).unwrap();
            dev_s.export_state(&mut st_dev).unwrap();
            host_s.export_state(&mut st_host).unwrap();
            assert_handoff_bits_equal(&st_plain, &st_dev, &format!("len={len} plain_vs_dev"));
            assert_handoff_bits_equal(&st_plain, &st_host, &format!("len={len} plain_vs_host"));
            for v in 0..model.cfg.vocab_size {
                assert_eq!(
                    plain_s.logits[v].to_bits(),
                    dev_s.logits[v].to_bits(),
                    "len={len}: logits[{v}] plain vs dev differ"
                );
                assert_eq!(
                    plain_s.logits[v].to_bits(),
                    host_s.logits[v].to_bits(),
                    "len={len}: logits[{v}] plain vs host differ"
                );
            }
            if len == 200 {
                host_s.reset();
                let mut split_sink = RecordingTapSink {
                    prefer_dev: true,
                    aux_dim,
                    expected_pos: 0,
                    pieces: Vec::new(),
                    rows: Vec::new(),
                };
                host_s.prefill_tokens_with_aux(&toks[..128], Some(&mut split_sink)).unwrap();
                host_s.prefill_tokens_with_aux(&toks[128..], Some(&mut split_sink)).unwrap();
                assert_eq!(split_sink.rows.len(), dev_sink.rows.len());
                for p in 0..len {
                    let lo = p * aux_dim;
                    let hi = lo + aux_dim;
                    for d in lo..hi {
                        assert_eq!(
                            dev_sink.rows[d].to_bits(),
                            split_sink.rows[d].to_bits(),
                            "len=200 split vs one-shot tap diff at pos={p} col={}",
                            d - lo
                        );
                    }
                }
            }
        }

        plain_s.reset();
        dev_s.reset();
        let t1: Vec<u32> = (0..103).map(|i| ((i * 5 + 2) % 62 + 1) as u32).collect();
        let t2: Vec<u32> = (0..65).map(|i| ((i * 11 + 4) % 62 + 1) as u32).collect();
        let mut mt_sink = RecordingTapSink {
            prefer_dev: true,
            aux_dim,
            expected_pos: 0,
            pieces: Vec::new(),
            rows: Vec::new(),
        };
        plain_s.prefill_tokens(&t1).unwrap();
        dev_s.prefill_tokens_with_aux(&t1, Some(&mut mt_sink)).unwrap();
        plain_s.prefill_tokens(&t2).unwrap();
        dev_s.prefill_tokens_with_aux(&t2, Some(&mut mt_sink)).unwrap();
        assert_eq!(mt_sink.expected_pos, t1.len() + t2.len());
        let mut st_p_mt = HandoffState::default();
        let mut st_d_mt = HandoffState::default();
        plain_s.export_state(&mut st_p_mt).unwrap();
        dev_s.export_state(&mut st_d_mt).unwrap();
        assert_handoff_bits_equal(&st_p_mt, &st_d_mt, "followup_turn");
        for v in 0..model.cfg.vocab_size {
            assert_eq!(plain_s.logits[v].to_bits(), dev_s.logits[v].to_bits());
        }

        plain_s.reset();
        dev_s.reset();
        let img_data: Vec<f32> = (0..(20 * model.cfg.hidden_size))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let img = ImageEmbeds {
            dim: model.cfg.hidden_size,
            grid_h: 4,
            grid_w: 5,
            data: img_data,
        };
        let p_a: Vec<u32> = (0..35).map(|i| (i % 60 + 2) as u32).collect();
        let p_b: Vec<u32> = (0..15).map(|i| (i % 60 + 3) as u32).collect();
        let spans = [
            PrefillSpan::Tokens(&p_a),
            PrefillSpan::Image(&img),
            PrefillSpan::Tokens(&p_b),
        ];
        let mut img_sink = RecordingTapSink {
            prefer_dev: true,
            aux_dim,
            expected_pos: 0,
            pieces: Vec::new(),
            rows: Vec::new(),
        };
        plain_s.prefill_spans(&spans).unwrap();
        dev_s.prefill_spans_with_aux(&spans, Some(&mut img_sink)).unwrap();
        assert_eq!(img_sink.expected_pos, 70);
        let mut st_p_im = HandoffState::default();
        let mut st_d_im = HandoffState::default();
        plain_s.export_state(&mut st_p_im).unwrap();
        dev_s.export_state(&mut st_d_im).unwrap();
        assert_handoff_bits_equal(&st_p_im, &st_d_im, "image_spans");

        let t128: Vec<u32> = (0..128).map(|i| ((i * 5 + 2) % 62 + 1) as u32).collect();
        plain_s.reset();
        plain_s.prefill_tokens(&t1).unwrap();
        let logits_103_b128 = plain_s.logits.clone();
        plain_s.reset();
        plain_s.prefill_tokens(&t128).unwrap();
        let logits_128_b128 = plain_s.logits.clone();
        // SAFETY: isolated single-threaded child process for env override check.
        unsafe { std::env::set_var("AEGON_HEXAGON_PREFILL_B", "32") };
        plain_s.reset();
        plain_s.prefill_tokens(&t1).unwrap();
        let max_103_diff = logits_103_b128
            .iter()
            .zip(&plain_s.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let diff_103_bits = logits_103_b128
            .iter()
            .zip(&plain_s.logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        plain_s.reset();
        plain_s.prefill_tokens(&t128).unwrap();
        let max_128_diff = logits_128_b128
            .iter()
            .zip(&plain_s.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let diff_128_bits = logits_128_b128
            .iter()
            .zip(&plain_s.logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "[hmx-host-sim] B=32 vs B=128: 103tok(HMX+HVX tail) diff_bits={diff_103_bits}/{} max_abs={max_103_diff:.6e}; 128tok(pure HMX) diff_bits={diff_128_bits}/{} max_abs={max_128_diff:.6e}",
            logits_103_b128.len(),
            logits_128_b128.len()
        );
        assert!(diff_103_bits > 0, "expected B=32 vs B=128 to diverge on 103 tokens");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn qwen35_aux_tap_prefill_state_bits_and_taps_match_plain_on_host_emulator() {
        if let Ok(dsp_dir) = std::env::var("AEGON_Q35_TAP_EMU_DSP_DIR") {
            let model_path =
                std::path::PathBuf::from(std::env::var("AEGON_Q35_TAP_EMU_MODEL").unwrap());
            run_qwen35_aux_tap_emu_child(std::path::Path::new(&dsp_dir), &model_path);
            return;
        }

        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
        let pid = std::process::id();
        let tmp_dir = std::env::temp_dir().join(format!("aegon_q35_tap_emu_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let shim_c = tmp_dir.join("host_fastrpc_hmx_shim.c");
        let shim_so = tmp_dir.join("libcdsprpc.so");
        std::fs::write(&shim_c, QWEN35_HMX_EMU_SHIM_C).unwrap();
        let status = std::process::Command::new("cc")
            .args([
                "-O0",
                "-fPIC",
                "-shared",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-I",
            ])
            .arg(&dsp_dir)
            .arg(&shim_c)
            .arg("-o")
            .arg(&shim_so)
            .args(["-lpthread", "-lm"])
            .status()
            .expect("compile host FastRPC HMX shim");
        assert!(status.success(), "compiling host FastRPC HMX shim failed");

        let model_path = tmp_dir.join("synth_qwen35_dense.aegon");
        write_synth_dense_qwen35_pack(&model_path);

        let exe = std::env::current_exe().expect("current test executable");
        let out = std::process::Command::new(&exe)
            .args([
                "--exact",
                "qwen35_dsp::tests::qwen35_aux_tap_prefill_state_bits_and_taps_match_plain_on_host_emulator",
                "--nocapture",
            ])
            .env("LD_LIBRARY_PATH", &tmp_dir)
            .env("AEGON_Q35_TAP_EMU_DSP_DIR", &tmp_dir)
            .env("AEGON_Q35_TAP_EMU_MODEL", &model_path)
            .output()
            .expect("run qwen35 aux tap HMX emulator child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let _ = std::fs::remove_dir_all(&tmp_dir);
        eprintln!("{stderr}");
        assert!(
            out.status.success(),
            "qwen35 aux tap HMX emulator child failed (rc={:?}):\nstderr:\n{stderr}\nstdout:\n{stdout}",
            out.status.code()
        );
    }

    #[test]
    fn hexagon_window_bytes_for_arch_caps_legacy_cdsp_at_1_5_gib() {
        let legacy_cap = 1536 * 1024 * 1024u64;
        assert_eq!(HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES, legacy_cap);

        for arch in [0x68u32, 0x69, 0x73, 0x74] {
            assert_eq!(hexagon_window_bytes_for_arch(false, Some(arch)), legacy_cap);
            assert_eq!(hexagon_window_bytes_for_arch(true, Some(arch)), legacy_cap);
        }
        for arch in [0x75u32, 0x79, 0x81] {
            assert_eq!(
                hexagon_window_bytes_for_arch(false, Some(arch)),
                HEXAGON_DENSE_MAPPED_RPCMEM_BYTES
            );
            assert_eq!(
                hexagon_window_bytes_for_arch(true, Some(arch)),
                HEXAGON_MAX_MAPPED_RPCMEM_BYTES
            );
        }
        assert_eq!(
            hexagon_window_bytes_for_arch(false, None),
            HEXAGON_DENSE_MAPPED_RPCMEM_BYTES
        );
        assert_eq!(
            hexagon_window_bytes_for_arch(true, None),
            HEXAGON_MAX_MAPPED_RPCMEM_BYTES
        );

        let reserve = 64 * 1024 * 1024u64;
        let state = 64 * 1024 * 1024u64;
        let v68_win = hexagon_window_bytes_for_arch(false, Some(0x68));
        let v69_win = hexagon_window_bytes_for_arch(false, Some(0x69));
        let v75_win = hexagon_window_bytes_for_arch(false, Some(0x75));

        for &(name, slab_bytes) in &[
            ("LFM3-1.7B", 820 * 1024 * 1024u64),
            ("MiniCPM5-2B", 1150 * 1024 * 1024u64),
            ("Qwen3.5-2B", 1320 * 1024 * 1024u64),
            ("Gemma 4 E2B", 900 * 1024 * 1024u64),
        ] {
            assert!(
                check_qwen35_hexagon_memory_budget_with_reserve(
                    slab_bytes, state, 0, reserve, v68_win
                )
                .is_ok(),
                "{name} must fit on v68"
            );
            assert!(
                check_qwen35_hexagon_memory_budget_with_reserve(
                    slab_bytes, state, 0, reserve, v69_win
                )
                .is_ok(),
                "{name} must fit on v69"
            );
        }

        for &(name, slab_bytes) in &[
            ("Granite 4.2 3B", 1750 * 1024 * 1024u64),
            ("Qwen3.5-4B", 2200 * 1024 * 1024u64),
        ] {
            assert!(
                check_qwen35_hexagon_memory_budget_with_reserve(
                    slab_bytes, state, 0, reserve, v68_win
                )
                .is_err(),
                "{name} must be rejected on v68"
            );
            assert!(
                check_qwen35_hexagon_memory_budget_with_reserve(
                    slab_bytes, state, 0, reserve, v69_win
                )
                .is_err(),
                "{name} must be rejected on v69"
            );
            assert!(
                check_qwen35_hexagon_memory_budget_with_reserve(
                    slab_bytes, state, 0, reserve, v75_win
                )
                .is_ok(),
                "{name} must stay accepted on v75"
            );
        }

        assert!(!crate::should_try_dsp_lm_head_with_window(
            1320 * 1024 * 1024,
            286 * 1024 * 1024,
            reserve,
            state,
            state,
            v68_win,
        ));
        assert!(crate::should_try_dsp_lm_head_with_window(
            1320 * 1024 * 1024,
            286 * 1024 * 1024,
            reserve,
            state,
            state,
            v75_win,
        ));
        assert!(crate::should_try_dsp_lm_head_with_window(
            900 * 1024 * 1024,
            256 * 1024 * 1024,
            reserve,
            state,
            state,
            v68_win,
        ));

        let mib = 1024 * 1024u64;
        let qwen4b_mand = 1341 * mib;
        let qwen4b_lm = 341 * mib;
        let s21_avail = Some(2150 * mib);
        let s21_margin = 768 * mib;
        assert!(!crate::should_map_optional_dsp_lm_head(
            qwen4b_mand,
            qwen4b_lm,
            reserve,
            state,
            state,
            v75_win,
            s21_avail,
            s21_margin,
        ));
        assert!(crate::should_map_optional_dsp_lm_head(
            qwen4b_mand,
            qwen4b_lm,
            reserve,
            state,
            state,
            v75_win,
            Some(6 * 1024 * mib),
            1536 * mib,
        ));
        assert!(!crate::should_map_optional_dsp_lm_head(
            qwen4b_mand,
            qwen4b_lm,
            reserve,
            state,
            state,
            v68_win,
            Some(6 * 1024 * mib),
            1536 * mib,
        ));
        assert!(crate::should_map_optional_dsp_lm_head(
            760 * mib,
            216 * mib,
            reserve,
            state,
            state,
            v68_win,
            s21_avail,
            s21_margin,
        ));
        assert!(crate::should_map_optional_dsp_lm_head(
            qwen4b_mand,
            qwen4b_lm,
            reserve,
            state,
            state,
            v75_win,
            None,
            s21_margin,
        ));

        let moe_base = 1000 * mib;
        let moe_lm = 340 * mib;
        let moe_min_cache = 256 * mib;
        let moe_v75_win = hexagon_window_bytes_for_arch(true, Some(0x75));
        let moe_v68_win = hexagon_window_bytes_for_arch(true, Some(0x68));
        assert!(qwen35_moe_should_map_optional_dsp_lm_head(
            moe_base,
            moe_lm,
            moe_min_cache,
            reserve,
            moe_v75_win,
            Some(6 * 1024 * mib),
            1536 * mib,
        ));
        assert!(!qwen35_moe_should_map_optional_dsp_lm_head(
            moe_base,
            moe_lm,
            moe_min_cache,
            reserve,
            moe_v75_win,
            Some(2000 * mib),
            s21_margin,
        ));
        assert!(!qwen35_moe_should_map_optional_dsp_lm_head(
            moe_base,
            moe_lm,
            moe_min_cache,
            reserve,
            moe_v68_win,
            Some(6 * 1024 * mib),
            1536 * mib,
        ));
        assert!(qwen35_moe_should_map_optional_dsp_lm_head(
            moe_base,
            moe_lm,
            moe_min_cache,
            reserve,
            moe_v75_win,
            None,
            s21_margin,
        ));
        assert!(!qwen35_moe_should_map_optional_dsp_lm_head(
            moe_base,
            0,
            moe_min_cache,
            reserve,
            moe_v75_win,
            Some(6 * 1024 * mib),
            1536 * mib,
        ));
    }
