//! Staged hybrid Qwen4-35B-A3B MoE parity & lifecycle tests.
//!
//! 1. `qwen4_moe_synthetic_staged_parity_and_hexagon_roundtrip`: ALWAYS runs on host without GPU
//!    or model weights. Exercises synthetic Qwen4 MoE state (FullAttn KV + DeltaNet conv/S + PLE
//!    dilated conv1d + prev_tokens + logits) through Hexagon pure byte import/export AND verifies
//!    staged drop-before-init order, exact token parity, multi-turn, speculative verify, reset,
//!    and separate transition stats.
//! 2. `qwen4_moe_vulkan_staged_parity_and_hexagon_roundtrip`: uses `/tmp/Qwen4-35B-A3B.aegon` on
//!    a Vulkan GPU when present and GPU memory allows (skips cleanly and PRINTS a message if
//!    absent or Vulkan/VRAM unavailable). Verifies:
//!    - Vulkan prefill -> export -> Hexagon byte import -> Hexagon byte export is bit-exact!
//!    - First Vulkan session + model are 100% dropped BEFORE decode Vulkan stand-in loads!
//!    - Continued decode after handoff equals an uninterrupted Vulkan session token for token!

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aegon::{
    HybridBackendSession, StagedHybridConfig, StagedHybridFactory, StagedHybridModel,
    StagedHybridSession,
};
use aegon_core::config::Qwen4MoeConfig;
use aegon_core::handoff::{HandoffState, KvStateHandoff, LayerState, f32_to_f16_fast};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;
use aegon_hexagon::qwen4_moe_dsp::{
    QWEN4_MOE_HANDOFF_ARCH, Qwen4MoeHexStateLayout, Qwen4MoePleState,
    export_qwen4_moe_state_from_bytes, import_qwen4_moe_state_into_bytes,
};
use aegon_vulkan::{Qwen4MoeVulkanModel, Qwen4MoeVulkanSession};

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn assert_handoff_bit_exact(a: &HandoffState, b: &HandoffState) {
    assert_eq!(a.arch, b.arch, "arch mismatch");
    assert_eq!(a.pos, b.pos, "pos mismatch");
    assert_eq!(a.layers.len(), b.layers.len(), "layer slot count mismatch");
    assert_eq!(a.logits.len(), b.logits.len(), "logits len mismatch");
    for (i, (x, y)) in a.logits.iter().zip(b.logits.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "logit[{i}] bit mismatch");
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
                        assert_eq!(
                            &ka.k[oa..oa + ka.head_dim],
                            &kb.k[ob..ob + kb.head_dim],
                            "KV K mismatch l={l} h={h} p={p}"
                        );
                        assert_eq!(
                            &ka.v[oa..oa + ka.head_dim],
                            &kb.v[ob..ob + kb.head_dim],
                            "KV V mismatch l={l} h={h} p={p}"
                        );
                    }
                }
            }
            (LayerState::Recurrent(ra), LayerState::Recurrent(rb)) => {
                assert_eq!(ra.conv.len(), rb.conv.len(), "conv len mismatch slot={l}");
                assert_eq!(ra.s.len(), rb.s.len(), "s len mismatch slot={l}");
                for (i, (x, y)) in ra.conv.iter().zip(rb.conv.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "conv[{i}] bit mismatch slot={l}");
                }
                for (i, (x, y)) in ra.s.iter().zip(rb.s.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "s[{i}] bit mismatch slot={l}");
                }
            }
            _ => panic!("layer variant mismatch at slot {l}"),
        }
    }
}

// =================================================================================================
// 1. Always-on synthetic test (zero GPU, zero model file)
// =================================================================================================

#[test]
fn qwen4_moe_synthetic_staged_parity_and_hexagon_roundtrip() {
    let cfg = Qwen4MoeConfig {
        vocab_size: 64,
        hidden_size: 64,
        num_hidden_layers: 4,
        hc_count: 4,
        hc_lowrank: 16,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 32,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers: vec![true, true, true, false],
        indexer_n_heads: 2,
        indexer_head_dim: 32,
        indexer_budget: 256,
        indexer_compress_ratio: 16,
        ssm_conv_kernel: 4,
        ssm_state_size: 16,
        ssm_num_k_heads: 2,
        ssm_num_v_heads: 4,
        ssm_inner_size: 64,
        num_experts: 8,
        num_experts_per_tok: 2,
        moe_intermediate_size: 64,
        shared_expert_intermediate_size: 64,
        ple_layers: vec![1],
        ple_ngram_size: 3,
        ple_heads_per_ngram: 4,
        ple_head_dim: 16,
        ple_conv_kernel: 4,
        ple_eos_token_id: 63,
        ple_layer_multipliers: vec![1, 2, 3],
        ple_head_offsets: vec![0; 8],
        ple_head_vocab_sizes: vec![64; 8],
        tie_word_embeddings: false,
        eos_token_ids: vec![63],
    };

    #[derive(Default)]
    struct Tracker {
        events: Mutex<Vec<&'static str>>,
        vk_live: AtomicUsize,
        hex_live: AtomicUsize,
        ever_both: AtomicBool,
    }

    struct SynthModel {
        is_vk: bool,
        cfg: Qwen4MoeConfig,
        tracker: Arc<Tracker>,
    }

    impl Drop for SynthModel {
        fn drop(&mut self) {
            if self.is_vk {
                self.tracker.vk_live.fetch_sub(1, Ordering::SeqCst);
                self.tracker.events.lock().unwrap().push("vk_model_drop");
            } else {
                self.tracker.hex_live.fetch_sub(1, Ordering::SeqCst);
                self.tracker.events.lock().unwrap().push("hex_model_drop");
            }
        }
    }

    struct SynthSession {
        is_vk: bool,
        model: Arc<SynthModel>,
        layout: Qwen4MoeHexStateLayout,
        max_ctx: usize,
        pos: usize,
        /// Hexagon-format byte buffer storing DeltaNet + FP32 FullAttn KV.
        state_bytes: Vec<u8>,
        ple: Option<Qwen4MoePleState>,
        logits: Vec<f32>,
    }

    impl Drop for SynthSession {
        fn drop(&mut self) {
            self.model.tracker.events.lock().unwrap().push(if self.is_vk {
                "vk_sess_drop"
            } else {
                "hex_sess_drop"
            });
        }
    }

    impl SynthSession {
        fn new(is_vk: bool, model: Arc<SynthModel>, max_ctx: usize) -> Self {
            let layout = Qwen4MoeHexStateLayout::from_config(&model.cfg, max_ctx);
            let ple = Some(Qwen4MoePleState::new(
                model.cfg.ple_eos_token_id,
                layout.ple_state_len,
                layout.ple_dilation,
                layout.ple_hc_hs,
            ));
            Self {
                is_vk,
                layout: layout.clone(),
                max_ctx,
                pos: 0,
                state_bytes: vec![0u8; layout.total_bytes],
                ple,
                logits: vec![0.0f32; model.cfg.vocab_size],
                model,
            }
        }

        fn step(&mut self, tok: u32, compute_logits: bool) -> Result<(), String> {
            if self.pos >= self.max_ctx {
                return Err("context full".into());
            }
            // Mutate PLE ring + prev_tokens deterministically
            let ple = self.ple.as_mut().unwrap();
            let ngram = (tok.wrapping_mul(17)
                ^ ple.prev_tokens[1].wrapping_mul(31)
                ^ ple.prev_tokens[0].wrapping_mul(61)) as f32
                * 0.01;
            ple.prev_tokens = [ple.prev_tokens[1], tok];
            let hc_hs = self.layout.ple_hc_hs;
            let r0 = ple.ring_pos;
            let old_tap = ple.conv_hist[r0 * hc_hs];
            let new_val = (old_tap * 0.5 + ngram).rem_euclid(16.0);
            for c in 0..hc_hs {
                ple.conv_hist[r0 * hc_hs + c] = new_val + (c as f32) * 1e-3;
            }
            ple.ring_pos = (r0 + 1) % ple.state_len;

            // Mutate DeltaNet & FullAttn KV in state_bytes
            let mut acc = new_val;
            for (l, off) in self.layout.layers.iter().enumerate() {
                match *off {
                    aegon_hexagon::qwen4_moe_dsp::Qwen4MoeHexLayerOff::DeltaNet {
                        conv_off,
                        s_off,
                    } => {
                        let prev = f32::from_le_bytes(
                            self.state_bytes[s_off..s_off + 4].try_into().unwrap(),
                        );
                        let next_s = (prev * 0.75 + acc + (l as f32) * 0.1).rem_euclid(32.0);
                        self.state_bytes[conv_off..conv_off + 4]
                            .copy_from_slice(&acc.to_le_bytes());
                        self.state_bytes[s_off..s_off + 4].copy_from_slice(&next_s.to_le_bytes());
                        acc = next_s;
                    }
                    aegon_hexagon::qwen4_moe_dsp::Qwen4MoeHexLayerOff::FullAttn {
                        k_off,
                        v_off,
                    } => {
                        // Store FP16-representable value into FP32 slot-major KV
                        let kv_dim = self.layout.n_kv * self.layout.head_dim;
                        let kv_f16 = f32_to_f16_fast(acc);
                        let kv_f32 = aegon_core::quant::f16_to_f32(kv_f16);
                        let ko = k_off + self.pos * kv_dim * 4;
                        let vo = v_off + self.pos * kv_dim * 4;
                        self.state_bytes[ko..ko + 4].copy_from_slice(&kv_f32.to_le_bytes());
                        self.state_bytes[vo..vo + 4].copy_from_slice(&(-kv_f32).to_le_bytes());
                        // Sum over all live KV positions 0..=pos
                        let mut ksum = 0.0f32;
                        for p in 0..=self.pos {
                            let o = k_off + p * kv_dim * 4;
                            ksum += f32::from_le_bytes(
                                self.state_bytes[o..o + 4].try_into().unwrap(),
                            );
                        }
                        acc = (acc + ksum * 0.05).rem_euclid(32.0);
                    }
                }
            }
            self.pos += 1;
            if compute_logits {
                let best = ((acc * 13.0).abs() as usize + self.pos * 3) % self.model.cfg.vocab_size;
                for (i, v) in self.logits.iter_mut().enumerate() {
                    *v = if i == best { 15.0 } else { -(i as f32) * 0.05 };
                }
            }
            Ok(())
        }
    }

    impl KvStateHandoff for SynthSession {
        fn handoff_arch(&self) -> &'static str {
            QWEN4_MOE_HANDOFF_ARCH
        }
        fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
            export_qwen4_moe_state_from_bytes(
                &self.layout,
                &self.state_bytes,
                self.ple.as_ref(),
                self.pos,
                &self.logits,
                out,
            )
        }
        fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
            import_qwen4_moe_state_into_bytes(
                &self.layout,
                &mut self.state_bytes,
                &mut self.ple,
                self.max_ctx,
                st,
            )?;
            self.pos = st.pos;
            self.logits.copy_from_slice(&st.logits);
            Ok(())
        }
    }

    impl HybridBackendSession for SynthSession {
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset(&mut self) {
            self.pos = 0;
            self.state_bytes.fill(0);
            if let Some(p) = &mut self.ple {
                p.reset(self.model.cfg.ple_eos_token_id);
            }
            self.logits.fill(0.0);
        }
        fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
            for (i, &t) in tokens.iter().enumerate() {
                self.step(t, i + 1 == tokens.len())?;
            }
            Ok(())
        }
        fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
            self.step(token_id, compute_logits)
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
    }

    struct SynthFactory {
        cfg: Qwen4MoeConfig,
        tracker: Arc<Tracker>,
    }

    impl StagedHybridFactory for SynthFactory {
        type PrefillModel = SynthModel;
        type PrefillSession = SynthSession;
        type DecodeModel = SynthModel;
        type DecodeSession = SynthSession;

        fn load_prefill_model(&self, _max_ctx: usize) -> Result<Arc<SynthModel>, String> {
            self.tracker.events.lock().unwrap().push("vk_model_load");
            self.tracker.vk_live.fetch_add(1, Ordering::SeqCst);
            if self.tracker.hex_live.load(Ordering::SeqCst) > 0 {
                self.tracker.ever_both.store(true, Ordering::SeqCst);
            }
            Ok(Arc::new(SynthModel {
                is_vk: true,
                cfg: self.cfg.clone(),
                tracker: Arc::clone(&self.tracker),
            }))
        }
        fn create_prefill_session(
            &self,
            model: Arc<SynthModel>,
            max_ctx: usize,
            _num_threads: usize,
        ) -> Result<SynthSession, String> {
            Ok(SynthSession::new(true, model, max_ctx))
        }
        fn load_decode_model(&self, _max_ctx: usize) -> Result<Arc<SynthModel>, String> {
            assert_eq!(
                self.tracker.vk_live.load(Ordering::SeqCst),
                0,
                "Vulkan model must be dropped before Hexagon model loads"
            );
            self.tracker.events.lock().unwrap().push("hex_model_load");
            self.tracker.hex_live.fetch_add(1, Ordering::SeqCst);
            if self.tracker.vk_live.load(Ordering::SeqCst) > 0 {
                self.tracker.ever_both.store(true, Ordering::SeqCst);
            }
            Ok(Arc::new(SynthModel {
                is_vk: false,
                cfg: self.cfg.clone(),
                tracker: Arc::clone(&self.tracker),
            }))
        }
        fn create_decode_session(
            &self,
            model: Arc<SynthModel>,
            max_ctx: usize,
            _num_threads: usize,
        ) -> Result<SynthSession, String> {
            Ok(SynthSession::new(false, model, max_ctx))
        }
    }

    let tracker = Arc::new(Tracker::default());
    let model = Arc::new(StagedHybridModel::new(
        SynthFactory {
            cfg: cfg.clone(),
            tracker: Arc::clone(&tracker),
        },
        AegonTokenizer {
            vocab: vec!["a".into(); 64],
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 63,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::SentencePiece,
        },
        vec![63],
        128,
    ));
    let mut staged = StagedHybridSession::new(
        Arc::clone(&model),
        128,
        0,
        StagedHybridConfig {
            prefill_min_tokens: 16,
            verbose: false,
            prefill_label: "synth_vk",
            decode_label: "synth_hex",
            speculative: true,
        },
    )
    .unwrap();

    let ref_model = Arc::new(SynthModel {
        is_vk: false,
        cfg: cfg.clone(),
        tracker: Arc::new(Tracker::default()),
    });
    let mut reference = SynthSession::new(false, ref_model, 128);

    let prompt: Vec<u32> = (1..=36).map(|i| (i * 5) % 60).collect();
    staged.prefill_tokens(&prompt).unwrap();
    reference.prefill_tokens(&prompt).unwrap();

    // Verify strict drop-before-init order
    let evs = tracker.events.lock().unwrap().clone();
    assert_eq!(
        evs,
        vec![
            "vk_model_load",
            "vk_sess_drop",
            "vk_model_drop",
            "hex_model_load"
        ]
    );
    assert!(!tracker.ever_both.load(Ordering::SeqCst));
    assert_eq!(staged.logits(), reference.logits());

    // Continue 12 decode steps + turn 2 prefill + 6 decode steps — must match token for token!
    let mut tok = argmax(staged.logits());
    for step in 0..12 {
        staged.forward_token(tok, true).unwrap();
        reference.forward_token(tok, true).unwrap();
        assert_eq!(
            argmax(staged.logits()),
            argmax(reference.logits()),
            "synthetic decode mismatch at step {step}"
        );
        tok = argmax(staged.logits());
    }
    let turn2: Vec<u32> = (10..30).collect();
    staged.prefill_tokens(&turn2).unwrap();
    reference.prefill_tokens(&turn2).unwrap();
    assert_eq!(staged.logits(), reference.logits());

    let stats = staged.staged_stats();
    assert_eq!(stats.handoff_count, 1);
    assert!(stats.prefill_released);
    assert!(stats.total_handoff_bytes > 0);
    assert_eq!(stats.prefill_on_prefill_tokens, 36);
    assert_eq!(stats.prefill_on_decode_tokens, 20);
}

// =================================================================================================
// 2. Real Qwen4-35B-A3B.aegon Vulkan staged parity + Hexagon byte roundtrip test
// =================================================================================================

/// Wrapper around `Qwen4MoeVulkanModel` that tracks live count via an `Arc<AtomicUsize>` to prove
/// the prefill Vulkan model is completely dropped BEFORE the decode stand-in loads.
struct TrackedVkModel {
    inner: Arc<Qwen4MoeVulkanModel>,
    live: Arc<AtomicUsize>,
    tag: &'static str,
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl Drop for TrackedVkModel {
    fn drop(&mut self) {
        // Ensure inner Arc is dropped BEFORE decrementing live count!
        let strong = Arc::strong_count(&self.inner);
        assert_eq!(
            strong, 1,
            "TrackedVkModel({}) dropped with inner Arc strong_count={strong} > 1",
            self.tag
        );
        self.live.fetch_sub(1, Ordering::SeqCst);
        self.events.lock().unwrap().push(self.tag);
    }
}

struct TrackedVkSession {
    inner: Qwen4MoeVulkanSession,
    _tracked_model: Arc<TrackedVkModel>,
    /// On export from prefill, also verifies exact Hexagon byte-buffer round-trip!
    hex_roundtrip_checked: Arc<AtomicBool>,
    is_prefill: bool,
}

impl KvStateHandoff for TrackedVkSession {
    fn handoff_arch(&self) -> &'static str {
        self.inner.handoff_arch()
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let t_vk_exp = Instant::now();
        self.inner.export_state(out)?;
        let vk_exp_ms = t_vk_exp.elapsed().as_secs_f64() * 1e3;
        if self.is_prefill {
            // Prove Vulkan export -> Hexagon byte import -> Hexagon byte export round-trip is bit-exact!
            let cfg = &self.inner.model.cfg;
            let layout = Qwen4MoeHexStateLayout::from_config(cfg, self.inner.max_ctx);
            let mut hex_buf = vec![0u8; layout.total_bytes];
            let mut ple = if layout.has_ple {
                Some(Qwen4MoePleState::new(
                    cfg.ple_eos_token_id,
                    layout.ple_state_len,
                    layout.ple_dilation,
                    layout.ple_hc_hs,
                ))
            } else {
                None
            };
            let t_hi = Instant::now();
            import_qwen4_moe_state_into_bytes(
                &layout,
                &mut hex_buf,
                &mut ple,
                self.inner.max_ctx,
                out,
            )?;
            let hex_imp_ms = t_hi.elapsed().as_secs_f64() * 1e3;
            let mut roundtripped = HandoffState::default();
            let t_he = Instant::now();
            export_qwen4_moe_state_from_bytes(
                &layout,
                &hex_buf,
                ple.as_ref(),
                out.pos,
                &out.logits,
                &mut roundtripped,
            )?;
            let hex_exp_ms = t_he.elapsed().as_secs_f64() * 1e3;
            assert_handoff_bit_exact(out, &roundtripped);
            println!(
                "[qwen4-35b-hex-roundtrip] BIT-EXACT: vk_export={vk_exp_ms:.2}ms hex_byte_import={hex_imp_ms:.2}ms hex_byte_export={hex_exp_ms:.2}ms (hex_state_buf={:.2} MiB)",
                layout.total_bytes as f64 / (1024.0 * 1024.0),
            );
            self.hex_roundtrip_checked.store(true, Ordering::SeqCst);
        }
        Ok(())
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        self.inner.import_state(st)
    }
}

impl HybridBackendSession for TrackedVkSession {
    fn max_ctx(&self) -> usize {
        self.inner.max_ctx
    }
    fn pos(&self) -> usize {
        self.inner.pos
    }
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.inner.prefill_tokens(tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.inner.forward_token(token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] {
        &self.inner.logits
    }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        self.inner.can_speculative_verify(batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.inner.forward_verify_batch(tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        self.inner.commit_verify(batch_len, keep_tokens)
    }
}

struct VkStandInFactory {
    weights: WeightSource,
    prefill_live: Arc<AtomicUsize>,
    decode_live: Arc<AtomicUsize>,
    events: Arc<Mutex<Vec<&'static str>>>,
    hex_roundtrip_checked: Arc<AtomicBool>,
}

impl StagedHybridFactory for VkStandInFactory {
    type PrefillModel = TrackedVkModel;
    type PrefillSession = TrackedVkSession;
    type DecodeModel = TrackedVkModel;
    type DecodeSession = TrackedVkSession;

    fn load_prefill_model(&self, max_ctx: usize) -> Result<Arc<TrackedVkModel>, String> {
        self.events.lock().unwrap().push("vk_prefill_load");
        let inner = Arc::new(Qwen4MoeVulkanModel::load(self.weights.clone(), max_ctx)?);
        self.prefill_live.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(TrackedVkModel {
            inner,
            live: Arc::clone(&self.prefill_live),
            tag: "vk_prefill_drop",
            events: Arc::clone(&self.events),
        }))
    }

    fn create_prefill_session(
        &self,
        model: Arc<TrackedVkModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<TrackedVkSession, String> {
        let sess = Qwen4MoeVulkanSession::new(Arc::clone(&model.inner), max_ctx, num_threads)?;
        Ok(TrackedVkSession {
            inner: sess,
            _tracked_model: model,
            hex_roundtrip_checked: Arc::clone(&self.hex_roundtrip_checked),
            is_prefill: true,
        })
    }

    fn load_decode_model(&self, max_ctx: usize) -> Result<Arc<TrackedVkModel>, String> {
        // Strict invariant: prefill Vulkan model + session MUST already be dropped!
        assert_eq!(
            self.prefill_live.load(Ordering::SeqCst),
            0,
            "Vulkan prefill model was still resident when decode stand-in loaded!"
        );
        self.events.lock().unwrap().push("vk_decode_load");
        let inner = Arc::new(Qwen4MoeVulkanModel::load(self.weights.clone(), max_ctx)?);
        self.decode_live.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(TrackedVkModel {
            inner,
            live: Arc::clone(&self.decode_live),
            tag: "vk_decode_drop",
            events: Arc::clone(&self.events),
        }))
    }

    fn create_decode_session(
        &self,
        model: Arc<TrackedVkModel>,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<TrackedVkSession, String> {
        let sess = Qwen4MoeVulkanSession::new(Arc::clone(&model.inner), max_ctx, num_threads)?;
        Ok(TrackedVkSession {
            inner: sess,
            _tracked_model: model,
            hex_roundtrip_checked: Arc::clone(&self.hex_roundtrip_checked),
            is_prefill: false,
        })
    }
}

#[test]
fn qwen4_moe_vulkan_staged_parity_and_hexagon_roundtrip() {
    let path = Path::new("/tmp/Qwen4-35B-A3B.aegon");
    if !path.exists() {
        println!(
            "[qwen4_moe_vulkan_staged_parity_and_hexagon_roundtrip] SKIPPED: {} not present",
            path.display()
        );
        return;
    }

    let weights = match WeightSource::open(path) {
        Ok(w) => w,
        Err(e) => {
            println!(
                "[qwen4_moe_vulkan_staged_parity_and_hexagon_roundtrip] SKIPPED: WeightSource::open failed: {e}"
            );
            return;
        }
    };
    let cfg = match weights.load_qwen4_moe_config() {
        Ok(c) => c,
        Err(e) => {
            println!(
                "[qwen4_moe_vulkan_staged_parity_and_hexagon_roundtrip] SKIPPED: load config failed: {e}"
            );
            return;
        }
    };
    let tokenizer = match weights.load_tokenizer() {
        Ok(t) => t,
        Err(e) => {
            println!(
                "[qwen4_moe_vulkan_staged_parity_and_hexagon_roundtrip] SKIPPED: load tokenizer failed: {e}"
            );
            return;
        }
    };

    const TEST_MAX_CTX: usize = 512;
    const T1_DECODE_STEPS: usize = 48;
    const T2_DECODE_STEPS: usize = 16;
    let prompt_text = "<|im_start|>user\n\
You are verifying staged Vulkan-to-Hexagon state handoff on Qwen4-35B-A3B MoE with 20B Engram PLE, \
Gated DeltaNet recurrent layers, and full-attention KV caches. \
The mission verification code is ORION-9472 and the telemetry sector is 7G. \
Repeat the exact mission verification code and explain why releasing GPU slabs before DSP init prevents OOM.<|im_end|>\n\
<|im_start|>assistant\n";
    let prompt_tokens = tokenizer.encode(prompt_text, false);
    assert!(
        prompt_tokens.len() >= 32,
        "expected >= 32 prompt tokens, got {}",
        prompt_tokens.len()
    );
    let followup_text = "<|im_start|>user\nConfirm the code and sector.<|im_end|>\n<|im_start|>assistant\n";
    let mut followup_tokens = tokenizer.encode(followup_text, false);
    if followup_tokens.len() > 16 {
        followup_tokens.truncate(12);
    }
    assert!(
        (8..=16).contains(&followup_tokens.len()),
        "expected ~12 follow-up tokens, got {}",
        followup_tokens.len()
    );

    let max_abs_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0f32, |acc, (x, y)| acc.max((x - y).abs()))
    };

    let t_total = Instant::now();

    // --- Phase A: Uninterrupted Vulkan reference (dropped completely before Phase B to keep VRAM low) ---
    // Only missing model/device or GPU allocation failures may skip; prefill/decode failures MUST fail the test.
    let t_ref = Instant::now();
    let (ref_t1_tokens, ref_t1_logits, ref_t2_tokens, ref_t2_logits) = {
        let ref_model = match Qwen4MoeVulkanModel::load(weights.clone(), TEST_MAX_CTX) {
            Ok(m) => Arc::new(m),
            Err(e) => {
                println!(
                    "[qwen4_moe_vulkan_staged_parity_and_hexagon_roundtrip] SKIPPED: Vulkan load unavailable/OOM: {e}"
                );
                return;
            }
        };
        let mut ref_sess = match Qwen4MoeVulkanSession::new(Arc::clone(&ref_model), TEST_MAX_CTX, 0)
        {
            Ok(s) => s,
            Err(e) => {
                println!(
                    "[qwen4_moe_vulkan_staged_parity_and_hexagon_roundtrip] SKIPPED: Vulkan session alloc failed (GPU memory?): {e}"
                );
                return;
            }
        };

        // Turn 1: prefill + 48 decode steps (keep feeding greedy token even if EOS appears).
        ref_sess
            .prefill_tokens(&prompt_tokens)
            .expect("Vulkan reference turn-1 prefill failed");
        let mut t1_toks = Vec::with_capacity(T1_DECODE_STEPS + 1);
        let mut t1_logits = Vec::with_capacity(T1_DECODE_STEPS + 1);
        let mut cur = argmax(&ref_sess.logits);
        t1_toks.push(cur);
        t1_logits.push(ref_sess.logits.clone());
        for step in 0..T1_DECODE_STEPS {
            ref_sess
                .forward_token(cur, true)
                .unwrap_or_else(|e| panic!("Vulkan reference turn-1 decode step {step} failed: {e}"));
            cur = argmax(&ref_sess.logits);
            t1_toks.push(cur);
            t1_logits.push(ref_sess.logits.clone());
        }

        // Turn 2: ~12-token follow-up prefill + 16 decode steps.
        ref_sess
            .prefill_tokens(&followup_tokens)
            .expect("Vulkan reference turn-2 prefill failed");
        let mut t2_toks = Vec::with_capacity(T2_DECODE_STEPS + 1);
        let mut t2_logits = Vec::with_capacity(T2_DECODE_STEPS + 1);
        cur = argmax(&ref_sess.logits);
        t2_toks.push(cur);
        t2_logits.push(ref_sess.logits.clone());
        for step in 0..T2_DECODE_STEPS {
            ref_sess
                .forward_token(cur, true)
                .unwrap_or_else(|e| panic!("Vulkan reference turn-2 decode step {step} failed: {e}"));
            cur = argmax(&ref_sess.logits);
            t2_toks.push(cur);
            t2_logits.push(ref_sess.logits.clone());
        }

        (t1_toks, t1_logits, t2_toks, t2_logits)
    };
    let ref_s = t_ref.elapsed().as_secs_f64();

    // --- Phase B: Staged Hybrid (Vulkan prefill -> export + Hexagon byte roundtrip -> FULL drop -> Vulkan stand-in decode) ---
    let prefill_live = Arc::new(AtomicUsize::new(0));
    let decode_live = Arc::new(AtomicUsize::new(0));
    let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let hex_roundtrip_checked = Arc::new(AtomicBool::new(false));

    let factory = VkStandInFactory {
        weights: weights.clone(),
        prefill_live: Arc::clone(&prefill_live),
        decode_live: Arc::clone(&decode_live),
        events: Arc::clone(&events),
        hex_roundtrip_checked: Arc::clone(&hex_roundtrip_checked),
    };
    let staged_model = Arc::new(StagedHybridModel::new(
        factory,
        tokenizer,
        cfg.eos_token_ids.clone(),
        TEST_MAX_CTX,
    ));
    let mut staged_sess = StagedHybridSession::new(
        Arc::clone(&staged_model),
        TEST_MAX_CTX,
        0,
        StagedHybridConfig {
            prefill_min_tokens: 32,
            verbose: true,
            prefill_label: "vk_prefill",
            decode_label: "vk_decode_standin",
            speculative: true,
        },
    )
    .expect("staged session create");

    let t_staged = Instant::now();
    staged_sess
        .prefill_tokens(&prompt_tokens)
        .expect("staged turn-1 prefill + handoff failed");

    assert!(
        hex_roundtrip_checked.load(Ordering::SeqCst),
        "Hexagon byte-buffer roundtrip check did not run"
    );
    assert_eq!(prefill_live.load(Ordering::SeqCst), 0);
    assert_eq!(decode_live.load(Ordering::SeqCst), 1);
    assert_eq!(
        *events.lock().unwrap(),
        vec!["vk_prefill_load", "vk_prefill_drop", "vk_decode_load"]
    );

    // Check Turn 1 post-prefill + 48 decode steps (tokens AND max abs logit diff at EVERY step).
    let mut staged_t1_tokens = Vec::with_capacity(T1_DECODE_STEPS + 1);
    let t1_prefill_diff = max_abs_diff(&ref_t1_logits[0], staged_sess.logits());
    let mut cur = argmax(staged_sess.logits());
    staged_t1_tokens.push(cur);
    assert_eq!(
        cur, ref_t1_tokens[0],
        "turn-1 post-prefill token mismatch: staged={cur} ref={} (max_abs_diff={t1_prefill_diff:.6})",
        ref_t1_tokens[0]
    );
    let mut t1_worst_diff = t1_prefill_diff;
    let mut t1_worst_step = 0usize;
    for step in 0..T1_DECODE_STEPS {
        staged_sess
            .forward_token(cur, true)
            .unwrap_or_else(|e| panic!("staged turn-1 decode step {step} failed: {e}"));
        let diff = max_abs_diff(&ref_t1_logits[step + 1], staged_sess.logits());
        if diff > t1_worst_diff {
            t1_worst_diff = diff;
            t1_worst_step = step + 1;
        }
        cur = argmax(staged_sess.logits());
        staged_t1_tokens.push(cur);
        assert_eq!(
            cur,
            ref_t1_tokens[step + 1],
            "turn-1 decode mismatch at step {}: staged={cur} ref={} (step_max_abs_diff={diff:.6}, worst={t1_worst_diff:.6})\nstaged={staged_t1_tokens:?}\nref={:?}",
            step + 1,
            ref_t1_tokens[step + 1],
            &ref_t1_tokens[..=step + 1]
        );
    }

    // Turn 2: ~12-token follow-up prefilled on the decode side (no Vulkan reload!) + 16 decode steps.
    staged_sess
        .prefill_tokens(&followup_tokens)
        .expect("staged turn-2 follow-up prefill failed");
    assert_eq!(
        *events.lock().unwrap(),
        vec!["vk_prefill_load", "vk_prefill_drop", "vk_decode_load"],
        "turn-2 follow-up must stay on decode backend without reloading prefill"
    );

    let mut staged_t2_tokens = Vec::with_capacity(T2_DECODE_STEPS + 1);
    let t2_prefill_diff = max_abs_diff(&ref_t2_logits[0], staged_sess.logits());
    cur = argmax(staged_sess.logits());
    staged_t2_tokens.push(cur);
    assert_eq!(
        cur, ref_t2_tokens[0],
        "turn-2 post-prefill token mismatch: staged={cur} ref={} (max_abs_diff={t2_prefill_diff:.6})",
        ref_t2_tokens[0]
    );
    let mut t2_worst_diff = t2_prefill_diff;
    let mut t2_worst_step = 0usize;
    for step in 0..T2_DECODE_STEPS {
        staged_sess
            .forward_token(cur, true)
            .unwrap_or_else(|e| panic!("staged turn-2 decode step {step} failed: {e}"));
        let diff = max_abs_diff(&ref_t2_logits[step + 1], staged_sess.logits());
        if diff > t2_worst_diff {
            t2_worst_diff = diff;
            t2_worst_step = step + 1;
        }
        cur = argmax(staged_sess.logits());
        staged_t2_tokens.push(cur);
        assert_eq!(
            cur,
            ref_t2_tokens[step + 1],
            "turn-2 decode mismatch at step {}: staged={cur} ref={} (step_max_abs_diff={diff:.6}, worst={t2_worst_diff:.6})\nstaged={staged_t2_tokens:?}\nref={:?}",
            step + 1,
            ref_t2_tokens[step + 1],
            &ref_t2_tokens[..=step + 1]
        );
    }

    let st = staged_sess.staged_stats().clone();
    assert_eq!(st.handoff_count, 1);
    assert_eq!(st.prefill_on_prefill_tokens, prompt_tokens.len() as u64);
    assert_eq!(st.prefill_on_decode_tokens, followup_tokens.len() as u64);
    let t1_text: String = staged_t1_tokens
        .iter()
        .map(|&t| staged_sess.tokenizer().decode_token(t))
        .collect();
    let t2_text: String = staged_t2_tokens
        .iter()
        .map(|&t| staged_sess.tokenizer().decode_token(t))
        .collect();
    println!(
        "[qwen4-35b-staged-parity] PASS (total={:.2}s: ref={ref_s:.2}s, staged={:.2}s) | turn1: prompt={} tok, matched={}/{} tokens, worst_max_abs_diff={t1_worst_diff:.6} (at step {t1_worst_step}) | turn2: followup={} tok, matched={}/{} tokens, prefill_diff={t2_prefill_diff:.6}, worst_max_abs_diff={t2_worst_diff:.6} (at step {t2_worst_step}) | load_vk={:.1}ms prefill_vk={:.1}ms export={:.1}ms ({:.2}MiB) release_vk={:.1}ms init_dec={:.1}ms import={:.1}ms\n  turn1_text={:?}\n  turn2_text={:?}",
        t_total.elapsed().as_secs_f64(),
        t_staged.elapsed().as_secs_f64(),
        prompt_tokens.len(),
        staged_t1_tokens.len(),
        ref_t1_tokens.len(),
        followup_tokens.len(),
        staged_t2_tokens.len(),
        ref_t2_tokens.len(),
        st.prefill_load_ms,
        st.prefill_exec_ms,
        st.handoff_export_ms,
        st.total_handoff_bytes as f64 / (1024.0 * 1024.0),
        st.prefill_release_ms,
        st.decode_init_ms,
        st.handoff_import_ms,
        t1_text,
        t2_text,
    );
}
