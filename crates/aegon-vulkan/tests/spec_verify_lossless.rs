use std::path::Path;
use std::sync::Arc;

use aegon_core::handoff::{HandoffState, KvStateHandoff, LayerState};
use aegon_core::weights::WeightSource;
use aegon_vulkan::gemma4_vk::{Gemma4VulkanModel, Gemma4VulkanSession};
use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};
use aegon_vulkan::vk::{MatKind, MatSlice, VkContext};

const QWEN2B_Q4_PATH: &str = "/srv/code/aegon/.local/models/unsloth/Qwen3.5-2B-Q4_K_M.gguf";
const QWEN4B_Q4_PATH: &str = "/srv/code/aegon/.local/models/unsloth/Qwen3.5-4B-Q4_K_M.gguf";
const QWEN2B_Q3_PATH: &str = "/tmp/aegon-w3-vk/Qwen3.5-2B-q3_m.aegon";
const GEMMA_E2B_PATH: &str = "/tmp/gemma-4-E2B.aegon";
const GEMMA_E4B_PATH: &str = "/srv/code/aegon/.local/models/unsloth/gemma-4-E4B-it-Q4_K_M.gguf";

/// Looks for the model in `AEGON_TEST_MODEL_DIR` when set (for runs on a phone).
fn locate(path: &str) -> std::path::PathBuf {
    match std::env::var_os("AEGON_TEST_MODEL_DIR") {
        Some(dir) => Path::new(&dir).join(Path::new(path).file_name().unwrap()),
        None => path.into(),
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn cpu_argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

fn assert_bits_eq(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch {} vs {}", a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x.to_bits() != y.to_bits() {
            panic!(
                "{label}: bit mismatch at index {i}: {x} (0x{:08x}) vs {y} (0x{:08x}), diff={}",
                x.to_bits(),
                y.to_bits(),
                (x - y).abs()
            );
        }
    }
}

fn assert_handoff_state_bits_eq(label: &str, a: &HandoffState, b: &HandoffState) {
    assert_eq!(a.arch, b.arch, "{label}: arch mismatch");
    assert_eq!(a.pos, b.pos, "{label}: pos mismatch");
    assert_eq!(a.layers.len(), b.layers.len(), "{label}: layers len mismatch");
    for (l, (la, lb)) in a.layers.iter().zip(b.layers.iter()).enumerate() {
        match (la, lb) {
            (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                assert_eq!(ka.n_kv, kb.n_kv, "{label} layer {l}: n_kv");
                assert_eq!(ka.head_dim, kb.head_dim, "{label} layer {l}: head_dim");
                assert_eq!(ka.cap, kb.cap, "{label} layer {l}: cap");
                assert_eq!(ka.sliding, kb.sliding, "{label} layer {l}: sliding");
                let live = ka.live_range(a.pos);
                for p in live {
                    let s = if ka.sliding { p % ka.cap } else { p };
                    for h in 0..ka.n_kv {
                        let off = (h * ka.cap + s) * ka.head_dim;
                        let end = off + ka.head_dim;
                        assert_eq!(
                            &ka.k[off..end],
                            &kb.k[off..end],
                            "{label} layer {l} pos {p} head {h}: K mismatch"
                        );
                        assert_eq!(
                            &ka.v[off..end],
                            &kb.v[off..end],
                            "{label} layer {l} pos {p} head {h}: V mismatch"
                        );
                    }
                }
            }
            (LayerState::Recurrent(da), LayerState::Recurrent(db)) => {
                assert_eq!(da.conv.len(), db.conv.len(), "{label} layer {l}: conv len");
                assert_eq!(da.s.len(), db.s.len(), "{label} layer {l}: s_state len");
                assert_bits_eq(&format!("{label} layer {l} conv"), &da.conv, &db.conv);
                assert_bits_eq(&format!("{label} layer {l} s"), &da.s, &db.s);
            }
            (LayerState::None, LayerState::None) => {}
            _ => panic!("{label} layer {l}: mismatched LayerState variants"),
        }
    }
}

/// Synthetic unit test proving bit-exactness across B=1..5 for ALL verify GEMM/GLU kernels
/// (Q4_G32, Q4_G32 flat8, Q3_G32, Q2_G32, Q2_G64) and proving GPU `cmd_argmax` matches CPU
/// `argmax` even when `tanh` softcapping saturates and creates ties.
#[test]
fn test_verify_kernels_and_argmax_ties_bit_exact() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng::new(0xDEADBEEF_CAFEBABE);

    // Build a synthetic weight slab with valid random packed Q4/Q3/Q2 data & FP16 scales
    let slab_words = 128 * 1024usize;
    let mut slab_u32 = vec![0u32; slab_words];
    for (i, w) in slab_u32.iter_mut().enumerate() {
        let r = rng.next_u64();
        // Make half-precision scale words safe finite small floats in upper region too
        if i % 3 == 0 {
            let s0 = aegon_core::quant::f32_to_f16(0.05 + (r & 0xFF) as f32 * 0.001);
            let s1 = aegon_core::quant::f32_to_f16(0.05 + ((r >> 8) & 0xFF) as f32 * 0.001);
            *w = (s0 as u32) | ((s1 as u32) << 16);
        } else {
            *w = r as u32;
        }
    }
    let slab_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(slab_u32.as_ptr() as *const u8, slab_words * 4)
    };
    let slab = vk.upload_device_buffer(slab_bytes).expect("upload_slab");

    // 5 random input rows of length max_cols = 512
    let max_b = 5usize;
    let max_cols = 512usize;
    let max_rows = 96usize;
    let x_host: Vec<f32> = (0..max_b * max_cols).map(|_| rng.next_f32() * 0.5).collect();
    let ple_host: Vec<f32> = (0..max_b * max_rows).map(|_| rng.next_f32()).collect();

    let x_buf = vk.alloc_buffer(max_b * max_cols * 4, true).expect("x_buf");
    let y_buf = vk.alloc_buffer((max_b * max_rows * 3 + 256) * 4, true).expect("y_buf");
    let y_single_buf = vk.alloc_buffer((max_rows * 3 + 256) * 4, true).expect("y_single_buf");

    unsafe {
        std::ptr::copy_nonoverlapping(x_host.as_ptr() as *const u8, x_buf.mapped, x_host.len() * 4);
    }

    let make_mat = |kind: MatKind, rows: u32, cols: u32, base_w: u32| -> MatSlice {
        let ng32 = cols / 32;
        let ng64 = cols / 64;
        let (qs_w, hi1_w, sc_w) = match kind {
            MatKind::Q4G32 => (base_w, 0, base_w + rows * ng32 * 4),
            MatKind::Q3G32 => (base_w, base_w + rows * ng32 * 2, base_w + rows * ng32 * 3),
            MatKind::Q2G32 => (base_w, 0, base_w + rows * ng32 * 2),
            MatKind::Q2G64 => (base_w, 0, base_w + rows * ng64 * 4),
        };
        // Ensure scale words are valid FP16
        MatSlice {
            kind,
            qs_word_off: qs_w,
            hi1_word_off: hi1_w,
            sc_word_off: sc_w,
            rows,
            cols,
            had_log2: 0,
        }
    };

    // Overwrite scale regions of all test matrices with clean finite FP16 values in slab
    let configs = [
        ("Q4_G32", MatKind::Q4G32, 64u32, 512u32, 0u32, 24000u32),
        ("Q4_FLAT8", MatKind::Q4G32, 64u32, 256u32, 48000u32, 56000u32),
        ("Q3_G32", MatKind::Q3G32, 64u32, 512u32, 64000u32, 76000u32),
        ("Q2_G32", MatKind::Q2G32, 64u32, 512u32, 88000u32, 96000u32),
        ("Q2_G64", MatKind::Q2G64, 64u32, 512u32, 104000u32, 112000u32),
    ];

    // Re-upload slab with clean FP16 scales in every scale region
    for &(_name, kind, rows, cols, b0, b1) in &configs {
        for base in [b0, b1] {
            let m = make_mat(kind, rows, cols, base);
            let n_sc_words = match kind {
                MatKind::Q4G32 | MatKind::Q3G32 | MatKind::Q2G32 => (rows * (cols / 32) + 1) / 2,
                MatKind::Q2G64 => (rows * (cols / 64) + 1) / 2,
            } as usize;
            let sc_start = m.sc_word_off as usize;
            for w in &mut slab_u32[sc_start..sc_start + n_sc_words] {
                let s0 = aegon_core::quant::f32_to_f16(0.02 + (rng.next_u64() & 0xFF) as f32 * 0.001);
                let s1 = aegon_core::quant::f32_to_f16(0.02 + (rng.next_u64() & 0xFF) as f32 * 0.001);
                *w = (s0 as u32) | ((s1 as u32) << 16);
            }
        }
    }
    vk.free_buffer(slab);
    let slab_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(slab_u32.as_ptr() as *const u8, slab_words * 4)
    };
    let slab = vk.upload_device_buffer(slab_bytes).expect("upload_slab2");

    for &(name, kind, rows, cols, b0, b1) in &configs {
        let m_gate = make_mat(kind, rows, cols, b0);
        let m_up = make_mat(kind, rows, cols, b1);
        let r_usize = rows as usize;
        let c_usize = cols as usize;
        let ple_off = (max_b * max_rows + 16) as u32;
        unsafe {
            let dst = (y_buf.mapped as *mut f32).add(ple_off as usize);
            std::ptr::copy_nonoverlapping(ple_host.as_ptr(), dst, max_b * r_usize);
        }

        // Compute B=1 reference for each of the 5 tokens (plain GEMV + PLE epilogue + GLU modes 0 & 1)
        let mut ref_plain = vec![vec![0.0f32; r_usize]; max_b];
        let mut ref_ple = vec![vec![0.0f32; r_usize]; max_b];
        let mut ref_glu0 = vec![vec![0.0f32; r_usize]; max_b];
        let mut ref_glu1 = vec![vec![0.0f32; r_usize]; max_b];

        for t in 0..max_b {
            let x_off_v4 = (t * c_usize / 4) as u32;
            let ple_single_off = (max_rows + 16) as u32;
            unsafe {
                let dst = (y_single_buf.mapped as *mut f32).add(ple_single_off as usize);
                std::ptr::copy_nonoverlapping(ple_host[t * r_usize..].as_ptr(), dst, r_usize);
            }
            vk.begin_batch().unwrap();
            vk.dispatch_mat_verify(&slab, &m_gate, None, &x_buf, &y_single_buf, x_off_v4, 0, 1, rows, 0.75, 0, 0).unwrap();
            vk.submit_and_wait().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(y_single_buf.mapped as *const f32, ref_plain[t].as_mut_ptr(), r_usize);
            }

            vk.begin_batch().unwrap();
            vk.dispatch_mat_verify(&slab, &m_gate, None, &x_buf, &y_single_buf, x_off_v4, 0, 1, rows, 1.0, ple_single_off, rows).unwrap();
            vk.submit_and_wait().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(y_single_buf.mapped as *const f32, ref_ple[t].as_mut_ptr(), r_usize);
            }

            for (mode, dst_ref) in [(0u32, &mut ref_glu0[t]), (1u32, &mut ref_glu1[t])] {
                vk.begin_batch().unwrap();
                vk.dispatch_mat_verify_glu(&slab, &m_gate, &m_up, &x_buf, &y_single_buf, x_off_v4, 0, max_rows as u32 * 2, 1, rows, mode).unwrap();
                vk.submit_and_wait().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(y_single_buf.mapped as *const f32, dst_ref.as_mut_ptr(), r_usize);
                }
            }
        }

        // Verify B=2, 3, 4, 5 are bit-identical to B=1 on every row!
        for b in 2..=max_b {
            let b_u = b as u32;
            vk.begin_batch().unwrap();
            vk.dispatch_mat_verify(&slab, &m_gate, None, &x_buf, &y_buf, 0, 0, b_u, rows, 0.75, 0, 0).unwrap();
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, b * r_usize) };
            for t in 0..b {
                assert_bits_eq(&format!("{name} plain B={b} row={t}"), &got[t * r_usize..(t + 1) * r_usize], &ref_plain[t]);
            }

            vk.begin_batch().unwrap();
            vk.dispatch_mat_verify(&slab, &m_gate, None, &x_buf, &y_buf, 0, 0, b_u, rows, 1.0, ple_off, rows).unwrap();
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, b * r_usize) };
            for t in 0..b {
                assert_bits_eq(&format!("{name} ple B={b} row={t}"), &got[t * r_usize..(t + 1) * r_usize], &ref_ple[t]);
            }

            for (mode, refs) in [(0u32, &ref_glu0), (1u32, &ref_glu1)] {
                vk.begin_batch().unwrap();
                vk.dispatch_mat_verify_glu(&slab, &m_gate, &m_up, &x_buf, &y_buf, 0, 0, (max_b * max_rows * 2) as u32, b_u, rows, mode).unwrap();
                vk.submit_and_wait().unwrap();
                let got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, b * r_usize) };
                for t in 0..b {
                    assert_bits_eq(&format!("{name} glu(mode={mode}) B={b} row={t}"), &got[t * r_usize..(t + 1) * r_usize], &refs[t]);
                }
            }
        }
    }

    // Test GPU cmd_argmax + cmd_softcap with saturated tanh ties & multi-block first-index-wins ties!
    let vocab = 131072usize;
    let b_am = 4usize;
    let raw_buf = vk.alloc_buffer(b_am * vocab * 4, true).unwrap();
    let soft_buf = vk.alloc_buffer(b_am * vocab * 4, true).unwrap();
    let val_buf = vk.alloc_buffer(b_am * 256 * 4, false).unwrap();
    let idx_buf = vk.alloc_buffer(b_am * 256 * 4, false).unwrap();
    let out_ids = vk.alloc_buffer(b_am * 4, true).unwrap();

    let raw_slice = unsafe { std::slice::from_raw_parts_mut(raw_buf.mapped as *mut f32, b_am * vocab) };
    for v in raw_slice.iter_mut() {
        *v = rng.next_f32() * 5.0 - 10.0;
    }
    // Row 0: saturated tanh tie! raw[17] = 1200.0, raw[99999] = 5000.0 -> both softcap to 30.0f32! First index 17 must win!
    raw_slice[0 * vocab + 17] = 1200.0;
    raw_slice[0 * vocab + 99999] = 5000.0;
    // Row 1: exact non-saturated tie across different blocks (index 500 and index 70000)
    raw_slice[1 * vocab + 500] = 12.5;
    raw_slice[1 * vocab + 70000] = 12.5;
    // Row 2: all negative values with tie at index 3 and index 130000
    for v in &mut raw_slice[2 * vocab..3 * vocab] {
        *v = -100.0;
    }
    raw_slice[2 * vocab + 3] = -5.0;
    raw_slice[2 * vocab + 130000] = -5.0;
    // Row 3: winner at very last index (vocab - 1)
    raw_slice[3 * vocab + (vocab - 1)] = 42.0;

    let cap = 30.0f32;
    vk.begin_batch().unwrap();
    vk.cmd_softcap(&raw_buf, &soft_buf, 0, 0, (b_am * vocab) as u32, cap).unwrap();
    vk.cmd_argmax(&raw_buf, &val_buf, &idx_buf, &out_ids, 0, vocab as u32, vocab as u32, b_am as u32, 0, cap).unwrap();
    vk.submit_and_wait().unwrap();

    let gpu_ids = unsafe { std::slice::from_raw_parts(out_ids.mapped as *const u32, b_am) };
    let soft_slice = unsafe { std::slice::from_raw_parts(soft_buf.mapped as *const f32, b_am * vocab) };
    for t in 0..b_am {
        let cpu_id = cpu_argmax(&soft_slice[t * vocab..(t + 1) * vocab]);
        assert_eq!(gpu_ids[t], cpu_id, "argmax tie mismatch on row {t}");
    }
    assert_eq!(gpu_ids, &[17, 500, 3, (vocab - 1) as u32]);

    vk.free_buffer(slab);
    vk.free_buffer(x_buf);
    vk.free_buffer(y_buf);
    vk.free_buffer(y_single_buf);
    vk.free_buffer(raw_buf);
    vk.free_buffer(soft_buf);
    vk.free_buffer(val_buf);
    vk.free_buffer(idx_buf);
    vk.free_buffer(out_ids);
}

fn run_qwen35_lossless_check(path: &str) {
    let file = locate(path);
    if !file.exists() {
        eprintln!("skipping {path} (missing)");
        return;
    }
    let w = WeightSource::open(&file).expect("open weights");
    let model = Arc::new(Qwen35VulkanModel::load(w, 512).expect("load model"));
    let prompt = "<|im_start|>user\nExplain how a sailing boat travels upwind.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
    let prompt_ids = model.tokenizer.encode(prompt, true);

    let mut plain = Qwen35VulkanSession::new(Arc::clone(&model), 512).expect("plain sess");
    let mut verify = Qwen35VulkanSession::new(Arc::clone(&model), 512).expect("verify sess");
    let mut am_sess = Qwen35VulkanSession::new(Arc::clone(&model), 512).expect("am sess");

    plain.prefill_tokens(&prompt_ids).unwrap();
    verify.prefill_tokens(&prompt_ids).unwrap();
    am_sess.prefill_tokens(&prompt_ids).unwrap();

    assert_bits_eq("qwen prefill logits", &plain.logits, &verify.logits);
    assert_bits_eq("qwen prefill verify_hidden(0)", plain.verify_hidden(0), verify.verify_hidden(0));

    let mut cur_tok = cpu_argmax(&plain.logits);
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    let mut out_logits: Vec<Vec<f32>> = Vec::new();
    let mut out_ids: Vec<u32> = Vec::new();
    let mut committed = 0usize;
    let target_tokens = 68usize;
    let mut checked_mid_partial = false;

    while committed < target_tokens {
        let b = (rng.next_u64() % 4 + 1) as usize; // 1..=4
        // Pick accept count keep in 1..=b; force all partial cases (keep=1, 2, 3 < b) frequently!
        let keep = (rng.next_u64() % b as u64 + 1) as usize;

        // Build draft tokens: row 0 is cur_tok, rows 1..b are random valid tokens (simulating accepted & rejected drafts)
        let mut batch_toks = Vec::with_capacity(b);
        batch_toks.push(cur_tok);
        for _ in 1..b {
            batch_toks.push((rng.next_u64() as u32) % (model.cfg.vocab_size as u32));
        }

        verify.forward_verify_batch(&batch_toks, &mut out_logits).unwrap();
        am_sess.forward_verify_argmax(&batch_toks, &mut out_ids).unwrap();
        assert_eq!(out_logits.len(), b);
        assert_eq!(out_ids.len(), b);

        // Compare every row 0..keep bit-for-bit against plain decode!
        for t in 0..keep {
            plain.forward_token(batch_toks[t], true).unwrap();
            assert_bits_eq(
                &format!("qwen {path} committed={committed} B={b} keep={keep} row={t} logits"),
                &out_logits[t],
                &plain.logits,
            );
            assert_bits_eq(
                &format!("qwen {path} committed={committed} B={b} keep={keep} row={t} hidden"),
                verify.verify_hidden(t),
                plain.verify_hidden(0),
            );
            assert_eq!(
                out_ids[t],
                cpu_argmax(&plain.logits),
                "qwen {path} argmax mismatch committed={committed} B={b} row={t}"
            );
            assert_bits_eq(
                &format!("qwen {path} argmax hidden committed={committed} B={b} row={t}"),
                am_sess.verify_hidden(t),
                plain.verify_hidden(0),
            );
        }

        verify.commit_verify(b, keep).unwrap();
        am_sess.commit_verify(b, keep).unwrap();
        cur_tok = cpu_argmax(&plain.logits);
        committed += keep;

        // Mid-run full state check right after a partial accept (1 < keep < b or keep == 1 < b)
        if !checked_mid_partial && keep < b && committed >= 24 {
            let mut st_p = HandoffState::default();
            let mut st_v = HandoffState::default();
            plain.export_state(&mut st_p).unwrap();
            verify.export_state(&mut st_v).unwrap();
            assert_handoff_state_bits_eq(&format!("qwen {path} mid-run partial (keep={keep} < B={b})"), &st_p, &st_v);
            checked_mid_partial = true;
        }
    }

    // End-of-run bit-identical state check (KV + DeltaNet + conv) for both full-logits and argmax sessions
    let mut st_p = HandoffState::default();
    let mut st_v = HandoffState::default();
    let mut st_a = HandoffState::default();
    plain.export_state(&mut st_p).unwrap();
    verify.export_state(&mut st_v).unwrap();
    am_sess.export_state(&mut st_a).unwrap();
    assert_handoff_state_bits_eq(&format!("qwen {path} final verify state"), &st_p, &st_v);
    assert_handoff_state_bits_eq(&format!("qwen {path} final argmax state"), &st_p, &st_a);

    // Also test forward_token_argmax directly
    let next_am = am_sess.forward_token_argmax(cur_tok).unwrap();
    plain.forward_token(cur_tok, true).unwrap();
    assert_eq!(next_am, cpu_argmax(&plain.logits));
    assert_bits_eq(&format!("qwen {path} forward_token_argmax hidden"), am_sess.verify_hidden(0), plain.verify_hidden(0));
}

/// Compares batched checking with plain decode for 68 tokens. `prompt_len` 0 uses the short prompt
/// as is; otherwise it is repeated to that many tokens, to start near a sliding-window boundary.
fn run_gemma4_lossless_check(path: &str, prompt_len: usize) {
    let file = locate(path);
    if !file.exists() {
        eprintln!("skipping {path} (missing)");
        return;
    }
    let w = WeightSource::open(&file).expect("open weights");
    let model = Arc::new(Gemma4VulkanModel::load(w, 1024).expect("load model"));
    let prompt = "<|turn>user\nExplain how a sailing boat travels upwind.<turn|>\n<|turn>model\n";
    let mut prompt_ids = model.tokenizer.encode(prompt, true);
    if prompt_len > 0 {
        prompt_ids = prompt_ids.iter().copied().cycle().take(prompt_len).collect();
    }

    let mut plain = Gemma4VulkanSession::new(Arc::clone(&model), 1024, 4).expect("plain sess");
    let mut verify = Gemma4VulkanSession::new(Arc::clone(&model), 1024, 4).expect("verify sess");
    let mut am_sess = Gemma4VulkanSession::new(Arc::clone(&model), 1024, 4).expect("am sess");

    plain.prefill_tokens(&prompt_ids).unwrap();
    verify.prefill_tokens(&prompt_ids).unwrap();
    am_sess.prefill_tokens(&prompt_ids).unwrap();

    assert_bits_eq("gemma prefill logits", &plain.logits, &verify.logits);
    assert_bits_eq("gemma prefill verify_hidden(0)", plain.verify_hidden(0), verify.verify_hidden(0));

    let mut cur_tok = cpu_argmax(&plain.logits);
    let mut rng = Rng::new(0xFEDC_BA98_7654_3210);
    let mut out_logits: Vec<Vec<f32>> = Vec::new();
    let mut out_ids: Vec<u32> = Vec::new();
    let mut committed = 0usize;
    let target_tokens = 68usize;
    let mut checked_mid_partial = false;

    while committed < target_tokens {
        let b = (rng.next_u64() % 4 + 1) as usize;
        let keep = (rng.next_u64() % b as u64 + 1) as usize;

        let mut batch_toks = Vec::with_capacity(b);
        batch_toks.push(cur_tok);
        for _ in 1..b {
            batch_toks.push((rng.next_u64() as u32) % (model.cfg.vocab_size as u32));
        }

        assert!(verify.can_speculative_verify(b), "drafting off at pos {}", verify.pos);
        verify.forward_verify_batch(&batch_toks, &mut out_logits).unwrap();
        am_sess.forward_verify_argmax(&batch_toks, &mut out_ids).unwrap();
        assert_eq!(out_logits.len(), b);
        assert_eq!(out_ids.len(), b);

        for t in 0..keep {
            plain.forward_token(batch_toks[t], true).unwrap();
            assert_bits_eq(
                &format!("gemma {path} committed={committed} B={b} keep={keep} row={t} logits"),
                &out_logits[t],
                &plain.logits,
            );
            assert_bits_eq(
                &format!("gemma {path} committed={committed} B={b} keep={keep} row={t} hidden"),
                verify.verify_hidden(t),
                plain.verify_hidden(0),
            );
            assert_eq!(
                out_ids[t],
                cpu_argmax(&plain.logits),
                "gemma {path} argmax mismatch committed={committed} B={b} row={t}"
            );
            assert_bits_eq(
                &format!("gemma {path} argmax hidden committed={committed} B={b} row={t}"),
                am_sess.verify_hidden(t),
                plain.verify_hidden(0),
            );
        }

        verify.commit_verify(b, keep).unwrap();
        am_sess.commit_verify(b, keep).unwrap();
        cur_tok = cpu_argmax(&plain.logits);
        committed += keep;

        if !checked_mid_partial && keep < b && committed >= 24 {
            let mut st_p = HandoffState::default();
            let mut st_v = HandoffState::default();
            plain.export_state(&mut st_p).unwrap();
            verify.export_state(&mut st_v).unwrap();
            assert_handoff_state_bits_eq(&format!("gemma {path} mid-run partial (keep={keep} < B={b})"), &st_p, &st_v);
            checked_mid_partial = true;
        }
    }

    let mut st_p = HandoffState::default();
    let mut st_v = HandoffState::default();
    let mut st_a = HandoffState::default();
    plain.export_state(&mut st_p).unwrap();
    verify.export_state(&mut st_v).unwrap();
    am_sess.export_state(&mut st_a).unwrap();
    assert_handoff_state_bits_eq(&format!("gemma {path} final verify state"), &st_p, &st_v);
    assert_handoff_state_bits_eq(&format!("gemma {path} final argmax state"), &st_p, &st_a);

    let next_am = am_sess.forward_token_argmax(cur_tok).unwrap();
    plain.forward_token(cur_tok, true).unwrap();
    assert_eq!(next_am, cpu_argmax(&plain.logits));
    assert_bits_eq(&format!("gemma {path} forward_token_argmax hidden"), am_sess.verify_hidden(0), plain.verify_hidden(0));
}

#[test]
fn test_qwen35_2b_q4_verify_bit_exact() {
    run_qwen35_lossless_check(QWEN2B_Q4_PATH);
}

#[test]
fn test_qwen35_4b_q4_verify_bit_exact() {
    run_qwen35_lossless_check(QWEN4B_Q4_PATH);
}

#[test]
fn test_qwen35_2b_q3_verify_bit_exact() {
    run_qwen35_lossless_check(QWEN2B_Q3_PATH);
}

#[test]
fn test_gemma4_e2b_verify_bit_exact() {
    run_gemma4_lossless_check(GEMMA_E2B_PATH, 0);
}

#[test]
fn test_gemma4_e4b_q4_verify_bit_exact() {
    run_gemma4_lossless_check(GEMMA_E4B_PATH, 0);
}

#[test]
fn test_gemma4_e2b_verify_bit_exact_past_sliding_window() {
    run_gemma4_lossless_check(GEMMA_E2B_PATH, 480); // crosses the 512-token window
    run_gemma4_lossless_check(GEMMA_E2B_PATH, 610); // crosses the 640-slot ring wrap
}

#[test]
fn test_gemma4_e4b_q4_verify_bit_exact_past_sliding_window() {
    run_gemma4_lossless_check(GEMMA_E4B_PATH, 610);
}

/// One process must be able to open the GPU many times (one context per loaded model).
#[test]
fn test_repeated_contexts_keep_the_same_gpu() {
    let first = VkContext::new().expect("first context").device_name.clone();
    for i in 1..16 {
        let vk = VkContext::new().unwrap_or_else(|e| panic!("context {i}: {e}"));
        assert_eq!(vk.device_name, first, "context {i} landed on another device");
    }
}
