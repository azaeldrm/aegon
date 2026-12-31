    use super::*;

    fn naive_argmax_softcap(logits: &[f32], cap: f32) -> u32 {
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            let sv = if cap > 0.0 {
                softcap_logit(v, cap, inv_cap)
            } else {
                v
            };
            if sv > best_v {
                best_v = sv;
                best_i = i;
            }
        }
        best_i as u32
    }

    #[test]
    fn argmax_softcap_exact_matches_naive_on_all_edge_cases() {
        let cap = 30.0f32;
        let inv_cap = 1.0 / cap;

        let normal = vec![-10.0, 2.5, 14.2, 14.1, -0.5, 8.0];
        assert_eq!(argmax_softcap_exact(&normal, cap), naive_argmax_softcap(&normal, cap));
        assert_eq!(argmax_softcap_exact(&normal, 0.0), naive_argmax_softcap(&normal, 0.0));

        let sat_tie = vec![10.0, 150.0, 200.0, 500.0];
        assert_eq!(argmax_softcap_exact(&sat_tie, cap), 1);
        assert_eq!(argmax_softcap_exact(&sat_tie, cap), naive_argmax_softcap(&sat_tie, cap));

        let neg_sat = vec![-200.0, -160.0, -150.0];
        assert_eq!(argmax_softcap_exact(&neg_sat, cap), 0);
        assert_eq!(argmax_softcap_exact(&neg_sat, cap), naive_argmax_softcap(&neg_sat, cap));

        let raw_tie = vec![-1.0, 12.0, 5.0, 12.0];
        assert_eq!(argmax_softcap_exact(&raw_tie, cap), 1);
        assert_eq!(argmax_softcap_exact(&raw_tie, cap), naive_argmax_softcap(&raw_tie, cap));

        let all_eq = vec![3.25; 16];
        assert_eq!(argmax_softcap_exact(&all_eq, cap), 0);
        assert_eq!(argmax_softcap_exact(&all_eq, cap), naive_argmax_softcap(&all_eq, cap));

        let v1 = -4.485_349_7_f32 * cap;
        let v2 = -4.485_336_f32 * cap;
        assert!(v1 < v2);
        assert!(softcap_logit(v1, cap, inv_cap) > softcap_logit(v2, cap, inv_cap));
        let pade_inv = vec![-200.0, v2, v1];
        assert_eq!(
            argmax_softcap_exact(&pade_inv, cap),
            naive_argmax_softcap(&pade_inv, cap),
            "must trigger exact fallback on Padé f32 rounding inversion"
        );
        assert_eq!(argmax_softcap_exact(&pade_inv, cap), 2);

        let with_nan = vec![f32::NAN, -5.0, 3.0, f32::NAN];
        assert_eq!(argmax_softcap_exact(&with_nan, cap), naive_argmax_softcap(&with_nan, cap));
        let with_inf = vec![150.0, f32::INFINITY, 300.0];
        assert_eq!(argmax_softcap_exact(&with_inf, cap), naive_argmax_softcap(&with_inf, cap));
        let all_nan = vec![f32::NAN, f32::NAN];
        assert_eq!(argmax_softcap_exact(&all_nan, cap), naive_argmax_softcap(&all_nan, cap));

        assert_eq!(argmax_softcap_exact(&[], cap), 0);
    }

    #[test]
    fn gemma4_session_exports_empty_logits_unless_logits_valid() {
        use crate::fastrpc::test_va_rpc::TestVaGuard;
        use aegon_core::config::LayerType;
        use aegon_core::format::{AegonWriter, ArchId};

        let va = TestVaGuard::new(64 * 1024 * 1024);
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_gemma4_logits_valid_{}.aegon",
            std::process::id()
        ));
        let cfg = Gemma4Config {
            vocab_size: 32,
            hidden_size: 256,
            intermediate_size: 512,
            use_double_wide_mlp: false,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            global_head_dim: 64,
            sliding_window: 16,
            num_kv_shared_layers: 0,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 0,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 1.0,
            tie_word_embeddings: true,
            bos_token_id: 2,
            eos_token_ids: vec![1],
            layer_types: vec![LayerType::Sliding, LayerType::Full],
        };
        {
            let wr = AegonWriter::create(&tmp_path, ArchId::Gemma4Text, b"{}", b"").unwrap();
            wr.finish().unwrap();
        }
        let weights = WeightSource::open(&tmp_path).unwrap();
        let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
        let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
        let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();
        let (kv_layout, kv_total_bytes) = compute_gemma4_hexagon_kv_layout(&cfg, 32);
        let model = Arc::new(Gemma4HexagonModel {
            weights,
            cfg: cfg.clone(),
            tokenizer,
            rpc: Arc::clone(&va.rpc),
            dsp_handle: 1,
            vtcm_bytes: 0,
            dsp_threads: 4,
            power_vote_mask: 0,
            hmx_on: false,
            dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, false, true),
            slabs: Vec::new(),
            lm_head_ptr: std::ptr::null_mut(),
            lm_head_size: 0,
            lm_head_dsp_va: 0,
            lm_head_sc_off: 0,
            lm_head_hi_off: 0,
            lm_head_is_q3: false,
            lm_head_striped: false,
            ple_mp_ptr: std::ptr::null_mut(),
            ple_mp_size: 0,
            ple_mp_dsp_va: 0,
            ple_mp_sc_off: 0,
            ple_mp_hi_off: 0,
            ple_mp_is_q3: false,
            ple_mp_striped: false,
            meta_ptr: std::ptr::null_mut(),
            meta_size: 0,
            meta_dsp_va: 0,
            meta_final_norm_off: 0,
            meta_ple_norm_off: 0,
            kv_layout,
            kv_total_bytes,
            kv_format: KvFormat::F16,
            max_ctx: 32,
            final_norm: vec![1.0; cfg.hidden_size],
            ple_proj_norm: Vec::new(),
            inv_freq_sliding: vec![1.0; cfg.head_dim / 2],
            inv_freq_full: vec![1.0; cfg.global_head_dim / 2],
            ple_random: false,
        });

        let mut sess = Gemma4HexagonSession::new(model, 32, 1).unwrap();
        sess.logits.fill(7.5);
        let mut exported = HandoffState::default();
        sess.export_state(&mut exported).unwrap();
        assert!(exported.logits.is_empty(), "fresh session must export empty logits");

        let mut st_with_logits = HandoffState::default();
        sess.export_state(&mut st_with_logits).unwrap();
        st_with_logits.logits = (0..cfg.vocab_size).map(|i| i as f32 * 0.25).collect();
        sess.import_state(&st_with_logits).unwrap();
        let mut exported2 = HandoffState::default();
        sess.export_state(&mut exported2).unwrap();
        assert_eq!(exported2.logits, st_with_logits.logits);

        sess.reset();
        let mut exported3 = HandoffState::default();
        sess.export_state(&mut exported3).unwrap();
        assert!(exported3.logits.is_empty(), "reset() must clear logits_valid");

        sess.import_state(&st_with_logits).unwrap();
        sess.pos = 4;
        sess.commit_verify(2, 1).unwrap();
        let mut exported4 = HandoffState::default();
        sess.export_state(&mut exported4).unwrap();
        assert!(exported4.logits.is_empty(), "commit_verify() must clear logits_valid");

        sess.import_state(&st_with_logits).unwrap();
        let mut st_no_logits = st_with_logits.clone();
        st_no_logits.logits.clear();
        sess.import_state(&st_no_logits).unwrap();
        let mut exported5 = HandoffState::default();
        sess.export_state(&mut exported5).unwrap();
        assert!(exported5.logits.is_empty(), "empty-logit import must clear logits_valid");

        drop(sess);
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn gemma4_session_q8_f16_state_roundtrip() {
        use crate::fastrpc::test_va_rpc::TestVaGuard;
        use aegon_core::format::{AegonWriter, ArchId};
        use aegon_core::handoff::{LayerState, f32_to_f16_fast};

        let va = TestVaGuard::new(64 * 1024 * 1024);
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_gemma4_q8_session_{}.aegon",
            std::process::id()
        ));
        let cfg = Gemma4Config {
            vocab_size: 32,
            hidden_size: 256,
            intermediate_size: 512,
            use_double_wide_mlp: false,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            global_head_dim: 64,
            sliding_window: 16,
            num_kv_shared_layers: 0,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 0,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 1.0,
            tie_word_embeddings: true,
            bos_token_id: 2,
            eos_token_ids: vec![1],
            layer_types: vec![LayerType::Sliding, LayerType::Full],
        };
        {
            let wr = AegonWriter::create(&tmp_path, ArchId::Gemma4Text, b"{}", b"").unwrap();
            wr.finish().unwrap();
        }
        let tok_json = r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
        let tok_bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
        let make_model = |fmt: KvFormat| {
            let weights = WeightSource::open(&tmp_path).unwrap();
            let tokenizer = AegonTokenizer::from_bytes(&tok_bin).unwrap();
            let (kv_layout, kv_total_bytes) =
                compute_gemma4_hexagon_kv_layout_with_format(&cfg, 32, fmt);
            Arc::new(Gemma4HexagonModel {
                weights,
                cfg: cfg.clone(),
                tokenizer,
                rpc: Arc::clone(&va.rpc),
                dsp_handle: 1,
                vtcm_bytes: 0,
                dsp_threads: 4,
                power_vote_mask: 0,
                hmx_on: false,
                dsp_lease: DspResourceLease::new(4, 8 * 1024 * 1024, false, false, true),
                slabs: Vec::new(),
                lm_head_ptr: std::ptr::null_mut(),
                lm_head_size: 0,
                lm_head_dsp_va: 0,
                lm_head_sc_off: 0,
                lm_head_hi_off: 0,
                lm_head_is_q3: false,
                lm_head_striped: false,
                ple_mp_ptr: std::ptr::null_mut(),
                ple_mp_size: 0,
                ple_mp_dsp_va: 0,
                ple_mp_sc_off: 0,
                ple_mp_hi_off: 0,
                ple_mp_is_q3: false,
                ple_mp_striped: false,
                meta_ptr: std::ptr::null_mut(),
                meta_size: 0,
                meta_dsp_va: 0,
                meta_final_norm_off: 0,
                meta_ple_norm_off: 0,
                kv_layout,
                kv_total_bytes,
                kv_format: fmt,
                max_ctx: 32,
                final_norm: vec![1.0; cfg.hidden_size],
                ple_proj_norm: Vec::new(),
                inv_freq_sliding: vec![1.0; cfg.head_dim / 2],
                inv_freq_full: vec![1.0; cfg.global_head_dim / 2],
                ple_random: false,
            })
        };

        let mut fp_sess = Gemma4HexagonSession::new(make_model(KvFormat::F16), 32, 1).unwrap();
        let mut q8_sess = Gemma4HexagonSession::new(make_model(KvFormat::Q8G32), 32, 1).unwrap();

        let mut st_fp = HandoffState::default();
        fp_sess.export_state(&mut st_fp).unwrap();
        st_fp.pos = 5;
        st_fp.logits = (0..cfg.vocab_size).map(|i| i as f32 * 0.5).collect();
        for layer in &mut st_fp.layers {
            if let LayerState::Kv(kv) = layer {
                for (i, w) in kv.k.iter_mut().enumerate() {
                    *w = f32_to_f16_fast(((i % 37) as f32 - 18.0) * 0.125);
                }
                for (i, w) in kv.v.iter_mut().enumerate() {
                    *w = f32_to_f16_fast(((i % 29) as f32 - 14.0) * 0.125);
                }
            }
        }
        q8_sess.import_state(&st_fp).unwrap();
        assert_eq!(q8_sess.pos, 5);

        let mut st_out = HandoffState::default();
        q8_sess.export_state(&mut st_out).unwrap();
        assert_eq!(st_out.pos, 5);
        assert_eq!(st_out.logits, st_fp.logits);
        assert!(st_out.layers.iter().all(|l| matches!(l, LayerState::Kv(_))));

        drop(q8_sess);
        drop(fp_sess);
        let _ = std::fs::remove_file(&tmp_path);
    }
